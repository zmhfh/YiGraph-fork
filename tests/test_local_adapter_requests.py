"""Exercise timeout/cancellation races and request isolation over real HTTP."""
import asyncio
import concurrent.futures
import json
import threading
import time
from http.server import ThreadingHTTPServer
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from aag.reasoner.local_requests import current_request, run_local_call
from scripts.qwen35_request_control import RequestRegistry, RequestCancelled


def post(url, body, request_id=None, timeout=3):
    headers = {"Content-Type": "application/json"}
    if request_id:
        headers["X-Request-ID"] = request_id
    with urlopen(Request(url, data=json.dumps(body).encode(), headers=headers), timeout=timeout) as response:
        return json.load(response)


@pytest.fixture
def server(tmp_path):
    pytest.importorskip("peft")
    from scripts.serve_qwen35_adapters import AdapterService, handler_for
    service = AdapterService.__new__(AdapterService)
    service.adapters = {"decision", "observer", "writer"}
    service.lock = threading.Lock()
    service.registry = RequestRegistry(tmp_path)
    service.cache_offload_threshold = 32768
    service.calls = []
    service.started = threading.Event()

    def generate(body, adapter, request):
        service.calls.append(request.request_id)
        service.started.set()
        for _ in range(int(body.get("ticks", 1))):
            if request.cancel_event.wait(0.005):
                raise RequestCancelled("Cancelled by caller")
        return {"choices": [{"message": {"content": "unchanged output"}, "finish_reason": "stop"}]}

    service._generate = generate
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler_for(service))
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield service, f"http://127.0.0.1:{httpd.server_port}/v1"
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=3)


def test_same_request_is_generated_once(server):
    service, base = server
    body = {"model": "writer", "ticks": 10}
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        first = pool.submit(post, base + "/chat/completions", body, "same-request")
        assert service.started.wait(2)
        second = pool.submit(post, base + "/chat/completions", body, "same-request")
        assert first.result() == second.result()
    assert service.calls == ["same-request"]


def test_cancel_active_and_queued_requests_releases_model(server):
    service, base = server
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        active = pool.submit(post, base + "/chat/completions", {"model": "writer", "ticks": 1000}, "active")
        assert service.started.wait(2)
        queued = pool.submit(post, base + "/chat/completions", {"model": "observer"}, "queued")
        deadline = time.monotonic() + 2
        while "queued" not in service.registry.requests and time.monotonic() < deadline:
            time.sleep(0.005)
        assert post(base + "/requests/queued/cancel", {"wait_seconds": 2})["status"] == "cancelled"
        assert service.lock.locked()
        assert post(base + "/requests/active/cancel", {"wait_seconds": 2})["status"] == "cancelled"
        for future in (active, queued):
            with pytest.raises(HTTPError) as exc:
                future.result()
            assert exc.value.code == 499
    assert "queued" not in service.calls
    assert not service.lock.locked()
    assert post(base + "/chat/completions", {"model": "decision"}, "next")["choices"]


def test_cancellation_can_overtake_submission(server):
    service, base = server
    assert post(base + "/requests/late/cancel", {})["status"] == "cancelled"
    with pytest.raises(HTTPError) as exc:
        post(base + "/chat/completions", {"model": "writer"}, "late")
    assert exc.value.code == 499
    assert service.calls == []


def test_async_cancellation_stops_worker_before_return(server):
    service, base = server

    def local_model():
        request = current_request.get()
        request.bind(base, "local")
        return post(base + "/chat/completions", {"model": "writer", "ticks": 1000}, request.request_id)

    async def exercise():
        task = asyncio.create_task(run_local_call(local_model))
        assert await asyncio.to_thread(service.started.wait, 2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert not service.lock.locked()

    asyncio.run(exercise())


def test_registry_refuses_changed_input_and_records_diagnostics(tmp_path):
    registry = RequestRegistry(tmp_path)
    request, owner = registry.submit({"messages": [{"content": "original prompt"}]}, "diagnostic", "writer")
    assert owner
    with pytest.raises(ValueError, match="different input"):
        registry.submit({"messages": []}, "diagnostic", "writer")
    registry.finish(request, "completed", {"output": "original response"})
    assert json.loads((tmp_path / "diagnostic/request.json").read_text())["messages"][0]["content"] == "original prompt"
    assert json.loads((tmp_path / "diagnostic/status.json").read_text())["status"] == "completed"
    assert json.loads((tmp_path / "diagnostic/response.json").read_text())["output"] == "original response"


def test_only_opted_in_local_clients_disable_retries():
    pytest.importorskip("llama_index.core")
    from aag.reasoner.model_deployment import OpenAIEnv
    env = OpenAIEnv("http://127.0.0.1:18080/v1", "local", "base", adapters={
        "local": {"model": "decision", "request_control": True},
        "binder": {"base_url": "https://api.example.com/v1", "api_key": "external", "model": "external"},
    })
    local = env._client_for_adapter("local")
    external = env._client_for_adapter("binder")
    try:
        assert local.max_retries == 0
        assert external.max_retries == 2
        assert env.local_request_options("binder") is None
        assert env._request_overrides("local") == {"model": "decision"}
        assert env._request_overrides("binder") == {"model": "external"}
    finally:
        local.close()
        external.close()


def test_sdk_timeout_cancels_generation_without_retrying(server):
    pytest.importorskip("llama_index.core")
    import openai
    from aag.reasoner.model_deployment import OpenAIEnv
    service, base = server
    env = OpenAIEnv(base, "local", "base", adapters={"local": {
        "model": "writer", "extra_body": {"ticks": 1000},
        "request_control": {"timeout_seconds": 0.05, "cancel_timeout_seconds": 2},
    }})
    try:
        with pytest.raises(openai.APITimeoutError):
            env.execute_prompt("Keep the original prompt", adapter="local")
        assert len(service.calls) == 1
        assert not service.lock.locked()
        assert list(service.registry.requests.values())[0].status == "cancelled"
    finally:
        env._client_for_adapter("local").close()


def test_react_case_deadline_can_be_disabled_without_changing_role_arguments():
    pytest.importorskip("llama_index.core")
    from aag.engine.react_executor import ReActExecutor

    class Reasoner:
        def __init__(self):
            self.calls = 0
            self.budgets = []

        async def react_decide(self, **kwargs):
            self.budgets.append(kwargs["state"]["budget"])
            await asyncio.sleep(0.03)
            self.calls += 1
            return {"action": {"type": "retrieve" if self.calls == 1 else "finish", "name": "retrieve_documents"}}

        def react_review_completion(self, **kwargs):
            return {"complete": True}

        def react_write_report(self, **kwargs):
            return "Supported result [g1]"

        def react_review_report(self, **kwargs):
            return {"valid": True}

    async def handler(**kwargs):
        return {"success": True, "result": {"evidence": [{"evidence_id": "g1", "text": "fact"}]}}

    for budget in (None, 0):
        reasoner = Reasoner()
        runner = ReActExecutor(reasoner=reasoner, computing_engine=None, config={"timeout_seconds": budget},
                               retrieval_handlers={"retrieve_documents": handler})
        result = asyncio.run(runner.run("Find fact"))
        assert result["analysis_status"] == "completed"
        assert all(b["remaining_seconds"] is None for b in reasoner.budgets)
    runner = ReActExecutor(reasoner=Reasoner(), computing_engine=None, config={"timeout_seconds": 0.01})
    result = asyncio.run(runner.run("Find fact"))
    assert result["termination_reason"] == "timeout"
