"""Standard-library request lifecycle and diagnostics for the adapter server."""
from __future__ import annotations

import hashlib
import json
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

TERMINAL = {"completed", "cancelled", "failed", "timed_out"}


class RequestCancelled(Exception):
    pass


class RequestTimedOut(Exception):
    pass


@dataclass
class GenerationRequest:
    request_id: str
    fingerprint: str
    adapter: str
    created_at: float = field(default_factory=time.time)
    status: str = "queued"
    cancel_event: threading.Event = field(default_factory=threading.Event)
    finished: threading.Event = field(default_factory=threading.Event)
    result: dict | None = None
    error: Exception | None = None
    metrics: dict = field(default_factory=dict)

    def view(self):
        return {"request_id": self.request_id, "adapter": self.adapter,
                "status": self.status, "created_at": self.created_at, **self.metrics}


class RequestRegistry:
    def __init__(self, log_directory: Path, retained=128):
        self.log_directory = Path(log_directory)
        self.log_directory.mkdir(parents=True, exist_ok=True)
        self.retained = retained
        self.requests = {}
        self.lock = threading.Lock()

    def save(self, request, name, value):
        directory = self.log_directory / request.request_id
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / (name + ".json")
        temporary = directory / (name + "." + uuid.uuid4().hex + ".tmp")
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        temporary.replace(path)

    def submit(self, body, request_id, adapter):
        if not request_id or len(request_id) > 128 or not all(c.isalnum() or c in "-_" for c in request_id):
            raise ValueError("Invalid request ID")
        fingerprint = hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        with self.lock:
            existing = self.requests.get(request_id)
            if existing:
                if existing.fingerprint and existing.fingerprint != fingerprint:
                    raise ValueError("Request ID reused with different input")
                return existing, False
            for key in list(self.requests):
                if len(self.requests) < self.retained:
                    break
                if self.requests[key].finished.is_set():
                    del self.requests[key]
            request = GenerationRequest(request_id, fingerprint, adapter)
            self.requests[request_id] = request
            self.save(request, "request", body)
            self.save(request, "status", request.view())
            return request, True

    def cancel(self, request_id):
        if not request_id or len(request_id) > 128 or not all(c.isalnum() or c in "-_" for c in request_id):
            raise ValueError("Invalid request ID")
        with self.lock:
            request = self.requests.get(request_id)
            if request is None:
                # Remember cancellation arriving before the completion POST.
                request = GenerationRequest(request_id, "", "")
                self.requests[request_id] = request
                request.status = "cancelled"
                request.finished.set()
            request.cancel_event.set()
            request.metrics.setdefault("cancel_requested_at", time.time())
            self.save(request, "status", request.view())
            return request

    def finish(self, request, status, result=None, error=None):
        # Do not retain inference stack frames (and their GPU tensors) in the
        # small deduplication cache after a failed request.
        cached_error = None
        if error is not None:
            try:
                cached_error = type(error)(str(error))
            except TypeError:
                cached_error = RuntimeError(str(error))
        request.status, request.result, request.error = status, result, cached_error
        request.metrics["finished_at"] = time.time()
        self.save(request, "status", request.view())
        if result is not None:
            self.save(request, "response", result)
        # The model lock is released before finish() announces completion.
        request.finished.set()
