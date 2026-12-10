#!/usr/bin/env python3
"""Smoke-test the three-role Qwen3.5 adapter HTTP service."""
from __future__ import annotations

import argparse
import json
from urllib.request import Request, urlopen


def get_json(url: str) -> dict:
    with urlopen(url, timeout=10) as response:
        return json.load(response)


def post_json(url: str, body: dict) -> dict:
    request = Request(
        url,
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(request, timeout=120) as response:
        return json.load(response)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:18080")
    parser.add_argument("--max-tokens", type=int, default=16)
    args = parser.parse_args()

    root = args.base_url.rstrip("/")
    health = get_json(f"{root}/health")
    expected = {"decision", "observer", "writer"}
    actual = set(health.get("adapters", []))
    if health.get("status") != "ok" or not expected <= actual:
        raise SystemExit(f"health check failed: {health!r}")

    for adapter in sorted(expected):
        result = post_json(
            f"{root}/v1/chat/completions",
            {
                "model": "qwen35-2b",
                "messages": [{"role": "user", "content": "Return JSON with ok=true."}],
                "temperature": 0,
                "max_tokens": args.max_tokens,
                "extra_body": {"lora_name": adapter},
            },
        )
        routed = (result.get("yigraph") or {}).get("adapter")
        if routed != adapter:
            raise SystemExit(f"adapter routing failed for {adapter}: {result!r}")
        print(f"{adapter}: ok ({routed})")


if __name__ == "__main__":
    main()
