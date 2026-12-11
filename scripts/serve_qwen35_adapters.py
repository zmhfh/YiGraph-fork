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
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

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
    def __init__(self, base_model: Path, adapters: dict[str, Path], device: str):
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

    def complete(self, body: dict[str, Any]) -> dict[str, Any]:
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
        with self.lock:
            self.model.set_adapter(adapter); started = time.monotonic()
            active = list(self.model.active_adapters)
            if active != [adapter]:
                raise RuntimeError(f"PEFT selected {active!r}, expected {[adapter]!r}")
            offload_cache = should_offload_cache(input_length, self.cache_offload_threshold)
            cache = DynamicCache(
                config=self.model.config.get_text_config(decoder=True),
                offloading=offload_cache,
            )
            try:
                with torch.inference_mode():
                    generated = self.model.generate(**encoded, cache=cache, use_cache=True, do_sample=False, max_new_tokens=max_tokens, eos_token_id=self.tokenizer.eos_token_id, pad_token_id=self.tokenizer.pad_token_id)
                output_tokens = generated[0, input_length:]
                text = self.tokenizer.decode(output_tokens, skip_special_tokens=True)
                completion_tokens = int(output_tokens.shape[0])
            finally:
                del cache
                if offload_cache:
                    torch.cuda.empty_cache()
            elapsed = time.monotonic() - started
            del generated
        finish_reason = "stop" if completion_tokens < max_tokens else "length"
        return {"id":"chatcmpl-yigraph-"+uuid.uuid4().hex,"object":"chat.completion","created":int(time.time()),"model":body.get("model","qwen35-2b"),"choices":[{"index":0,"message":{"role":"assistant","content":text},"finish_reason":finish_reason}],"usage":{"prompt_tokens":input_length,"completion_tokens":completion_tokens,"total_tokens":input_length+completion_tokens},"yigraph":{"adapter":adapter,"max_new_tokens":max_tokens,"cache_offloaded":offload_cache,"elapsed_seconds":round(elapsed,4)}}

def handler_for(service: AdapterService):
    class Handler(BaseHTTPRequestHandler):
        def reply(self, status: int, value: Any):
            data=json.dumps(value,ensure_ascii=False).encode(); self.send_response(status); self.send_header("Content-Type","application/json"); self.send_header("Content-Length",str(len(data))); self.end_headers(); self.wfile.write(data)
        def do_GET(self):
            if self.path=="/health": self.reply(200,{"status":"ok","adapters":sorted(service.adapters),"cache_offload_threshold_tokens":service.cache_offload_threshold})
            elif self.path=="/v1/models": self.reply(200,{"object":"list","data":[{"id":"qwen35-2b","object":"model","owned_by":"YiGraph"}]})
            else: self.reply(404,{"detail":"Not Found"})
        def do_POST(self):
            if self.path!="/v1/chat/completions": self.reply(404,{"detail":"Not Found"}); return
            try:
                length=int(self.headers.get("Content-Length","0")); self.reply(200,service.complete(json.loads(self.rfile.read(length))))
            except Exception as exc:
                traceback.print_exc()
                self.reply(400,{"error":{"message":str(exc),"type":type(exc).__name__}})
        def log_message(self, fmt, *args): print(f"[qwen-adapters] {self.address_string()} {fmt % args}",flush=True)
    return Handler

def main():
    parser=argparse.ArgumentParser(); parser.add_argument("--base-model",type=Path,required=True); parser.add_argument("--decision-adapter",type=Path,required=True); parser.add_argument("--observer-adapter",type=Path,required=True); parser.add_argument("--writer-adapter",type=Path,required=True); parser.add_argument("--device",default="cuda:0"); parser.add_argument("--host",default="127.0.0.1"); parser.add_argument("--port",type=int,default=18080); args=parser.parse_args()
    service=AdapterService(args.base_model,{"decision":args.decision_adapter.resolve(),"observer":args.observer_adapter.resolve(),"writer":args.writer_adapter.resolve()},args.device); ThreadingHTTPServer((args.host,args.port),handler_for(service)).serve_forever()
if __name__=="__main__": main()
