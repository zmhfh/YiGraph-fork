#!/usr/bin/env python3
"""OpenAI-compatible server for the reviewed Qwen3.5 PEFT adapters.

The script uses only the Python standard library for HTTP. Run it with the
same torch/transformers/peft environment used to train the adapters so PEFT
checkpoint keys are interpreted consistently. Binder is intentionally absent;
YiGraph routes that role to its configured external model.
"""
from __future__ import annotations
import argparse
import json
import os
import threading
import time
import uuid
import traceback
import warnings
import select
import socket
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList
from transformers.cache_utils import DynamicCache
try:
    from .qwen35_request_control import RequestRegistry, RequestCancelled, RequestTimedOut, TERMINAL
except ImportError:
    from qwen35_request_control import RequestRegistry, RequestCancelled, RequestTimedOut, TERMINAL

# One shared generation ceiling keeps every role aligned with the largest
# training budget (decision uses 13,312 tokens).
DEFAULT_MAX_NEW_TOKENS = 16384
DEFAULT_CACHE_OFFLOAD_THRESHOLD = 32768

try:
    # Qwen3.5 PEFT checkpoints target the language model nested inside the
    # conditional-generation class (``model.language_model.layers``).  The
    # causal-LM auto class exposes ``model.layers`` instead, so loading it
    # would silently leave every adapter tensor unmatched.
    from transformers import AutoModelForImageTextToText
except ImportError:  # pragma: no cover - older Transformers fallback
    AutoModelForImageTextToText = None


def cache_offload_threshold() -> int | None:
    """Return the prompt-token threshold for CPU KV-cache offloading.

    A negative value disables offloading. Short role prompts stay on GPU for
    lowest latency, while decisions with the large tool catalog move the
    full-attention KV cache to CPU to keep peak VRAM bounded.
    """
    raw = os.environ.get(
        "YIGRAPH_QWEN35_CACHE_OFFLOAD_THRESHOLD",
        str(DEFAULT_CACHE_OFFLOAD_THRESHOLD),
    )
    value = int(raw)
    return None if value < 0 else value


def should_offload_cache(input_tokens: int, threshold: int | None) -> bool:
    return threshold is not None and input_tokens >= threshold


class AdapterService:
    def __init__(self, base_model: Path, adapters: dict[str, Path], device: str,
                 request_log_dir: Path | None = None, generation_timeout: float = 3600):
        if not torch.cuda.is_available(): raise RuntimeError("CUDA is required")
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
        model_cls = AutoModelForImageTextToText or AutoModelForCausalLM
        self.model = model_cls.from_pretrained(base_model, dtype=dtype, trust_remote_code=True, device_map={"": device})
        names = list(adapters)
        with warnings.catch_warnings(record=True) as load_warnings:
            warnings.simplefilter("always")
            self.model = PeftModel.from_pretrained(
                self.model, adapters[names[0]], adapter_name=names[0],
                is_trainable=False, local_files_only=True,
            )
            for name in names[1:]:
                self.model.load_adapter(
                    adapters[name], adapter_name=name,
                    is_trainable=False, local_files_only=True,
                )
        unmatched = [str(item.message) for item in load_warnings
                     if "missing adapter keys" in str(item.message).lower()]
        if unmatched:
            raise RuntimeError("PEFT adapter weights did not match the Qwen3.5 model: " + unmatched[0])
        self.model.eval(); self.adapters = set(names); self.lock = threading.Lock()
        self.cache_offload_threshold = cache_offload_threshold()
        self.registry = RequestRegistry(request_log_dir or Path(os.environ.get(
            "YIGRAPH_QWEN35_REQUEST_LOG_DIR", str(Path.home() / ".local/state/yigraph/adapter-requests"))))
        self.generation_timeout = generation_timeout

    def complete(self, body: dict[str, Any], request_id: str | None = None,
                 disconnect_check=None) -> dict[str, Any]:
        extra = body.get("extra_body") or {}
        print(
            f"[qwen-adapters] request model={body.get('model')!r} "
            f"lora_name={body.get('lora_name')!r} adapter={body.get('adapter')!r} "
            f"extra_keys={sorted(extra) if isinstance(extra, dict) else type(extra).__name__}",
            flush=True,
        )
        adapter = (
            extra.get("lora_name")
            or extra.get("adapter")
            or body.get("lora_name")
            or body.get("adapter")
        )
        # Accept the same convenient model aliases used by common LoRA
        # servers.  YiGraph's checked-in profile uses extra_body so this is
        # backwards-compatible with the current test service.
        requested_model = str(body.get("model") or "")
        if not adapter and requested_model in self.adapters:
            adapter = requested_model
        if not adapter and ":" in requested_model:
            suffix = requested_model.rsplit(":", 1)[1]
            if suffix in self.adapters:
                adapter = suffix
        if adapter not in self.adapters: raise ValueError(f"Unknown lora_name: {adapter!r}")
        request, owner = self.registry.submit(body, request_id or uuid.uuid4().hex, adapter)
        if not owner:
            request.finished.wait()
            if request.error:
                raise request.error
            if request.status == "cancelled":
                raise RequestCancelled("Request was cancelled")
            return request.result
        request.disconnect_check = disconnect_check
        locked = False
        result = error = None
        status = "failed"
        started_wait = time.monotonic()
        try:
            while not locked:
                if disconnect_check is not None and disconnect_check():
                    request.cancel_event.set()
                if request.cancel_event.is_set():
                    raise RequestCancelled("Request cancelled while queued")
                locked = self.lock.acquire(timeout=0.1)
            if request.cancel_event.is_set():
                raise RequestCancelled("Request cancelled before generation")
            request.status = "running"
            request.metrics.update(queue_seconds=round(time.monotonic() - started_wait, 4),
                                   started_at=time.time(), completion_tokens=0)
            self.registry.save(request, "status", request.view())
            result = self._generate(body, adapter, request)
            status = "completed"
            return result
        except RequestCancelled as exc:
            status, error = "cancelled", exc
            raise
        except RequestTimedOut as exc:
            status, error = "timed_out", exc
            raise
        except Exception as exc:
            error = exc
            raise
        finally:
            if error:
                request.metrics["error"] = {"type": type(error).__name__, "message": str(error)}
                request.metrics["finish_reason"] = status
            if locked:
                self.lock.release()
            self.registry.finish(request, status, result, error)
            print("[qwen-adapters] finished " + json.dumps(request.view(), ensure_ascii=False), flush=True)

    def _generate(self, body, adapter, request):
        messages = body.get("messages") or []
        requested_max_tokens = int(body.get("max_tokens") or DEFAULT_MAX_NEW_TOKENS)
        max_tokens = min(max(requested_max_tokens, 1), DEFAULT_MAX_NEW_TOKENS)
        try:
            encoded = self.tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors="pt", enable_thinking=False)
        except TypeError:
            encoded = self.tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors="pt")
        if hasattr(encoded, "items"):
            encoded = {key: value.to(self.device) for key, value in encoded.items()}
        else:
            encoded = {"input_ids": encoded.to(self.device)}
        input_length = int(encoded["input_ids"].shape[1])
        self.model.set_adapter(adapter); started = time.monotonic()
        active = list(self.model.active_adapters)
        if active != [adapter]:
            raise RuntimeError(f"PEFT selected {active!r}, expected {[adapter]!r}")
        offload_cache = should_offload_cache(input_length, self.cache_offload_threshold)
        request.metrics.update(prompt_tokens=input_length, max_new_tokens=max_tokens,
                               cache_offloaded=offload_cache, active_adapters=active)
        service = self

        class Progress(StoppingCriteria):
            sequence = None
            timed_out = False

            def __call__(self, input_ids, scores, **kwargs):
                self.sequence = input_ids
                count = int(input_ids.shape[-1]) - input_length
                request.metrics["completion_tokens"] = count
                elapsed = time.monotonic() - started
                if "first_token_seconds" not in request.metrics:
                    request.metrics["first_token_seconds"] = round(elapsed, 4)
                    service.registry.save(request, "status", request.view())
                if count % 128 == 0:
                    request.metrics["generation_seconds"] = round(elapsed, 4)
                    service.registry.save(request, "status", request.view())
                disconnected = getattr(request, "disconnect_check", None)
                if disconnected is not None and disconnected():
                    request.cancel_event.set()
                self.timed_out = service.generation_timeout > 0 and elapsed >= service.generation_timeout
                return request.cancel_event.is_set() or self.timed_out

        progress = Progress()
        cache = DynamicCache(config=self.model.config.get_text_config(decoder=True), offloading=offload_cache)
        generated = None
        try:
            if request.cancel_event.is_set():
                raise RequestCancelled("Request cancelled during tokenization")
            with torch.inference_mode():
                generated = self.model.generate(**encoded, cache=cache, use_cache=True, do_sample=False,
                    max_new_tokens=max_tokens, eos_token_id=self.tokenizer.eos_token_id,
                    pad_token_id=self.tokenizer.pad_token_id, stopping_criteria=StoppingCriteriaList([progress]))
            output_tokens = generated[0, input_length:]
            text = self.tokenizer.decode(output_tokens, skip_special_tokens=True)
            completion_tokens = int(output_tokens.shape[0])
            request.metrics["completion_tokens"] = completion_tokens
            if request.cancel_event.is_set():
                raise RequestCancelled("Request cancelled during generation")
            if progress.timed_out:
                raise RequestTimedOut("Local generation protection deadline exceeded")
        finally:
            request.metrics["generation_seconds"] = round(time.monotonic() - started, 4)
            if progress.sequence is not None:
                partial = progress.sequence[0, input_length:]
                self.registry.save(request, "partial_output", {
                    "completion_tokens": int(partial.shape[0]),
                    "tail": self.tokenizer.decode(partial[-2048:], skip_special_tokens=True),
                })
            progress.sequence = None
            del generated, cache, encoded
            if offload_cache:
                torch.cuda.empty_cache()
        elapsed = time.monotonic() - started
        finish_reason = "stop" if completion_tokens < max_tokens else "length"
        request.metrics["finish_reason"] = finish_reason
        return {"id":"chatcmpl-yigraph-"+uuid.uuid4().hex,"object":"chat.completion","created":int(time.time()),"model":body.get("model","qwen35-2b"),"choices":[{"index":0,"message":{"role":"assistant","content":text},"finish_reason":finish_reason}],"usage":{"prompt_tokens":input_length,"completion_tokens":completion_tokens,"total_tokens":input_length+completion_tokens},"yigraph":{"adapter":adapter,"max_new_tokens":max_tokens,"cache_offloaded":offload_cache,"elapsed_seconds":round(elapsed,4)}}

def handler_for(service: AdapterService):
    class Handler(BaseHTTPRequestHandler):
        def connection_closed(self):
            try:
                readable, _, _ = select.select([self.connection], [], [], 0)
                return bool(readable) and self.connection.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT) == b""
            except (ConnectionError, OSError):
                return True

        def reply(self, status: int, value: Any):
            data=json.dumps(value,ensure_ascii=False).encode(); self.send_response(status); self.send_header("Content-Type","application/json"); self.send_header("Content-Length",str(len(data))); self.end_headers(); self.wfile.write(data)
        def do_GET(self):
            if self.path=="/health": self.reply(200,{"status":"ok","adapters":sorted(service.adapters),"cache_offload_threshold_tokens":service.cache_offload_threshold})
            elif self.path=="/v1/models": self.reply(200,{"object":"list","data":[{"id":"qwen35-2b","object":"model","owned_by":"YiGraph"}]})
            else: self.reply(404,{"detail":"Not Found"})
        def do_POST(self):
            if self.path.startswith("/v1/requests/") and self.path.endswith("/cancel"):
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    options = json.loads(self.rfile.read(length) or b"{}")
                    request = service.registry.cancel(self.path[len("/v1/requests/"):-len("/cancel")])
                    request.finished.wait(min(max(float(options.get("wait_seconds", 0)), 0), 120))
                    self.reply(200 if request.status in TERMINAL else 202, request.view())
                except (BrokenPipeError, ConnectionResetError):
                    pass
                except Exception as exc:
                    self.reply(400, {"error": {"message": str(exc), "type": type(exc).__name__}})
                return
            if self.path!="/v1/chat/completions": self.reply(404,{"detail":"Not Found"}); return
            try:
                length=int(self.headers.get("Content-Length","0"))
                self.reply(200,service.complete(json.loads(self.rfile.read(length)), self.headers.get("X-Request-ID"),
                                                self.connection_closed))
            except (BrokenPipeError, ConnectionResetError):
                # Generation is already finished. A disconnected client is
                # not a model failure and cannot receive a second response.
                pass
            except (RequestCancelled, RequestTimedOut) as exc:
                try:
                    self.reply(499 if isinstance(exc, RequestCancelled) else 504,
                               {"error": {"message": str(exc), "type": type(exc).__name__}})
                except (BrokenPipeError, ConnectionResetError):
                    pass
            except Exception as exc:
                traceback.print_exc()
                try:
                    self.reply(400,{"error":{"message":str(exc),"type":type(exc).__name__}})
                except (BrokenPipeError, ConnectionResetError):
                    pass
        def log_message(self, fmt, *args): print(f"[qwen-adapters] {self.address_string()} {fmt % args}",flush=True)
    return Handler

def main():
    parser=argparse.ArgumentParser(); parser.add_argument("--base-model",type=Path,required=True); parser.add_argument("--decision-adapter",type=Path,required=True); parser.add_argument("--observer-adapter",type=Path,required=True); parser.add_argument("--writer-adapter",type=Path,required=True); parser.add_argument("--device",default="cuda:0"); parser.add_argument("--host",default="127.0.0.1"); parser.add_argument("--port",type=int,default=18080)
    parser.add_argument("--request-log-dir", type=Path)
    parser.add_argument("--generation-timeout", type=float, default=3600,
                        help="Protection deadline per generation, independent of evaluation case budgets")
    args=parser.parse_args()
    service=AdapterService(args.base_model,{"decision":args.decision_adapter.resolve(),"observer":args.observer_adapter.resolve(),"writer":args.writer_adapter.resolve()},args.device, args.request_log_dir, args.generation_timeout)
    ThreadingHTTPServer((args.host,args.port),handler_for(service)).serve_forever()
if __name__=="__main__": main()
