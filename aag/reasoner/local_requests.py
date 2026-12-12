"""Cancellation for the opt-in local adapter endpoint; no prompt changes."""
from __future__ import annotations

import asyncio
import contextvars
import json
import logging
import threading
import uuid
from urllib.error import HTTPError
from urllib.request import Request, urlopen

logger = logging.getLogger(__name__)


class LocalRequest:
    def __init__(self):
        self.request_id = uuid.uuid4().hex
        self.cancelled = threading.Event()
        self._lock = threading.Lock()
        self._endpoint = None
        self._headers = {}
        self._cancel_timeout = 60.0

    def bind(self, base_url, api_key, cancel_timeout=60):
        with self._lock:
            self._endpoint = base_url.rstrip("/") + "/requests/" + self.request_id + "/cancel"
            self._headers = {"Content-Type": "application/json", "Authorization": "Bearer " + api_key}
            self._cancel_timeout = float(cancel_timeout)
        if self.cancelled.is_set():
            raise RuntimeError("Local request was cancelled before submission")

    def cancel(self):
        self.cancelled.set()
        with self._lock:
            if self._endpoint is None:
                return
            request = Request(self._endpoint, data=json.dumps({
                "wait_seconds": self._cancel_timeout,
            }).encode(), headers=self._headers, method="POST")
            try:
                with urlopen(request, timeout=self._cancel_timeout + 5) as response:
                    result = json.load(response)
            except HTTPError as exc:
                if exc.code == 404:
                    # The cancellation endpoint creates a tombstone even when
                    # cancellation overtakes the original HTTP request.
                    raise RuntimeError("Local endpoint does not support cancellation") from exc
                raise
            if result.get("status") not in {"cancelled", "completed", "failed", "timed_out"}:
                raise RuntimeError("Local generation has not acknowledged cancellation: " + str(result))


current_request = contextvars.ContextVar("yigraph_local_request", default=None)


async def run_local_call(function, **kwargs):
    """Keep the event loop responsive and stop GPU generation on cancellation.

    Cancelling an asyncio thread wrapper alone does not stop its worker. The
    server must acknowledge cancellation before the caller continues cleanup.
    """
    control = LocalRequest()

    def invoke():
        token = current_request.set(control)
        try:
            return function(**kwargs)
        finally:
            current_request.reset(token)

    worker = asyncio.create_task(asyncio.to_thread(invoke))
    try:
        return await asyncio.shield(worker)
    except asyncio.CancelledError:
        try:
            await asyncio.shield(asyncio.to_thread(control.cancel))
        except Exception:
            logger.exception("Local request %s cancellation failed", control.request_id)
        try:
            await asyncio.wait_for(asyncio.shield(worker), timeout=5)
        except Exception:
            # Consume a server cancellation/HTTP error, or a worker that has
            # not returned yet. Never convert cancellation into model output.
            if not worker.done():
                worker.add_done_callback(_consume_worker_error)
        raise


def _consume_worker_error(task):
    if not task.cancelled():
        task.exception()
