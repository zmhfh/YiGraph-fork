#!/usr/bin/env python3
"""Exercise the complete ReAct RAG roles with a real OpenAI-compatible model.

Retrieval evidence is read from the checked-in DocumentDemo sources. The
script records the exact prompt and output for every model call so the
decision/observer/writer templates can be audited after the run.
"""
from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from typing import Any

import yaml

from aag.config.engine_config import LLMConfig, ReasonerConfig
from aag.engine.react_executor import ReActExecutor
from aag.reasoner.model_deployment import Reasoner


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        ).encode("utf-8")
    ).hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def provider_settings(config_path: Path) -> tuple[dict, dict]:
    data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    settings = dict(data["reasoner"]["llm"]["openai"])
    if not settings.get("api_key"):
        raise ValueError("Bootstrap config does not contain an external api_key")
    settings["base_url"] = "https://api.deepseek.com/"
    settings["model"] = "deepseek-flash"
    settings["temperature"] = 0.0
    return settings, data


def make_reasoner(settings: dict) -> tuple[Reasoner, list[dict]]:
    adapter = {
        "base_url": settings["base_url"],
        "api_key": settings["api_key"],
        "model": settings["model"],
        "extra_body": {"thinking": {"type": "disabled"}},
    }
    config = ReasonerConfig(
        llm=LLMConfig(
            provider="openai",
            ollama={},
            openai=settings,
            adapters={"deepseek": adapter},
            default_adapter="deepseek",
        ),
        react={
            "adapters": {
                "decision": "deepseek",
                "binder": "deepseek",
                "observer": "deepseek",
                "writer": "deepseek",
            }
        },
    )
    reasoner = Reasoner(config)
    calls: list[dict] = []
    original = reasoner.env.execute_prompt

    def recording_execute_prompt(prompt, parse_json=True, adapter=None, **kwargs):
        started = utc_now()
        try:
            result = original(
                prompt,
                parse_json=parse_json,
                adapter=adapter,
                **kwargs,
            )
        except Exception as exc:
            calls.append(
                {
                    "started_at": started,
                    "finished_at": utc_now(),
                    "adapter": adapter,
                    "parse_json": parse_json,
                    "prompt": prompt,
                    "prompt_sha256": digest(prompt),
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
            )
            raise
        calls.append(
            {
                "started_at": started,
                "finished_at": utc_now(),
                "adapter": adapter,
                "parse_json": parse_json,
                "prompt": prompt,
                "prompt_sha256": digest(prompt),
                "result": result,
            }
        )
        return result

    reasoner.env.execute_prompt = recording_execute_prompt
    return reasoner, calls


def document_evidence(text_dir: Path) -> dict[str, Any]:
    aml_path = text_dir / "demo_document1.md"
    graph_path = text_dir / "demo_document2.md"
    aml_text = aml_path.read_text(encoding="utf-8")
    graph_text = graph_path.read_text(encoding="utf-8")
    aml_paragraph = next(
        line.strip()
        for line in aml_text.splitlines()
        if line.strip().startswith("反洗钱（Anti-Money Laundering")
    )
    graph_section = graph_text[
        graph_text.index("### 金融风控") : graph_text.index("### 社交网络分析")
    ].strip()
    return {
        "success": True,
        "summary": "Retrieved two DocumentDemo evidence items.",
        "result": {
            "source_type": "text_rag",
            "query": "AML definition and graph risk-control uses",
            "evidence": [
                {
                    "evidence_id": "d1",
                    "text": aml_paragraph,
                    "source": aml_path.name,
                },
                {
                    "evidence_id": "d2",
                    "text": graph_section,
                    "source": graph_path.name,
                },
            ],
            "count": 2,
            "empty": False,
        },
        "query_scope": {
            "retrieval_tool": "retrieve_documents",
            "dataset": "DocumentDemo",
        },
    }


def graph_evidence(text_dir: Path) -> dict[str, Any]:
    source_path = text_dir / "demo_document3.md"
    source = source_path.read_text(encoding="utf-8")
    relevant = [
        line.strip()
        for line in source.splitlines()
        if "阿里巴巴-投资-蚂蚁金服" in line or "支付宝-竞争-微信支付" in line
    ]
    return {
        "success": True,
        "summary": "Retrieved two GraphRAG relation-path evidence items.",
        "result": {
            "source_type": "graph_rag",
            "query": "阿里巴巴 蚂蚁金服 有向关系路径",
            "evidence": [
                {
                    "evidence_id": "g1",
                    "text": "阿里巴巴 -[投资]-> 蚂蚁金服",
                    "score": 0.98,
                    "metadata": {
                        "path": ["阿里巴巴", "蚂蚁金服"],
                        "direction": "outgoing",
                        "source_line": relevant[0] if relevant else None,
                        "source": source_path.name,
                    },
                },
                {
                    "evidence_id": "g2",
                    "text": "支付宝 -[竞争]-> 微信支付",
                    "score": 0.55,
                    "metadata": {
                        "path": ["支付宝", "微信支付"],
                        "direction": "outgoing",
                        "source_line": relevant[1] if len(relevant) > 1 else None,
                        "source": source_path.name,
                    },
                },
            ],
            "count": 2,
            "empty": False,
        },
        "query_scope": {
            "retrieval_tool": "retrieve_graph_context",
            "dataset": "DocumentDemo-knowledge-graph",
        },
    }


async def run_scenario(
    *,
    name: str,
    question: str,
    dataset_kind: str,
    tool: dict,
    evidence: dict,
    settings: dict,
) -> dict:
    reasoner, calls = make_reasoner(settings)

    async def retrieve_handler(*, query: str, parameters: dict):
        result = json.loads(json.dumps(evidence, ensure_ascii=False))
        result["result"]["query"] = query
        return result

    events = []
    executor = ReActExecutor(
        reasoner=reasoner,
        computing_engine=None,
        dataset_kind=dataset_kind,
        retrieval_tools=[tool],
        retrieval_handlers={tool["id"]: retrieve_handler},
        config={
            "max_steps": 6,
            "max_retries_per_action": 1,
            "timeout_seconds": 600,
            "observation_chars": 6000,
        },
        callback=events.append,
    )
    result = await executor.run(
        question,
        dataset=(
            "DocumentDemo"
            if dataset_kind == "text"
            else "DocumentDemo-knowledge-graph"
        ),
    )
    return {
        "name": name,
        "question": question,
        "dataset_kind": dataset_kind,
        "result": result,
        "events": events,
        "model_calls": calls,
    }


async def main(args: argparse.Namespace) -> int:
    settings, _ = provider_settings(args.bootstrap_config)
    runtime = args.runtime.resolve()
    text_dir = runtime / "aag/datasets/data/DocumentDemo/text"
    scenarios = [
        (
            "text_rag",
            "根据当前选中的 DocumentDemo 文档，反洗钱定义旨在预防哪些资金来源和性质的洗钱活动？另说明图数据在金融风控中的三个用途。所有结论必须引用检索证据编号。",
            "text",
            {
                "id": "retrieve_documents",
                "type": "retrieve",
                "description": (
                    "Search the currently selected text or table dataset. Returns bounded evidence "
                    "items with stable evidence IDs, source text and retrieval metadata."
                ),
                "required_parameters": ["query"],
                "parameter_schema": {
                    "query": "Focused retrieval query derived from the user's evidence need"
                },
            },
            document_evidence(text_dir),
        ),
        (
            "graph_rag",
            "根据 GraphRAG 检索到的图上下文，阿里巴巴与蚂蚁金服之间是什么有向关系？只回答指定实体之间的关系路径，并引用证据编号。",
            "graph",
            {
                "id": "retrieve_graph_context",
                "type": "retrieve",
                "description": (
                    "GraphRAG retrieval: retrieve bounded graph entities and relation paths "
                    "relevant to the question."
                ),
                "required_parameters": ["query"],
                "parameter_schema": {
                    "query": "Focused graph-context retrieval query"
                },
            },
            graph_evidence(text_dir),
        ),
    ]
    rows = []
    for name, question, dataset_kind, tool, evidence in scenarios:
        print(f"START {name}", flush=True)
        row = await run_scenario(
            name=name,
            question=question,
            dataset_kind=dataset_kind,
            tool=tool,
            evidence=evidence,
            settings=settings,
        )
        rows.append(row)
        write_json(args.output / f"{name}.json", row)
        print(
            json.dumps(
                {
                    "scenario": name,
                    "status": row["result"].get("analysis_status"),
                    "termination_reason": row["result"].get("termination_reason"),
                    "calls": len(row["model_calls"]),
                    "report_chars": len(row["result"].get("analysis_result", "")),
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
    write_json(
        args.output / "summary.json",
        {
            "started_at": utc_now(),
            "model": settings["model"],
            "base_url": settings["base_url"],
            "provider": "deepseek",
            "scenarios": [
                {
                    "name": row["name"],
                    "analysis_status": row["result"].get("analysis_status"),
                    "termination_reason": row["result"].get("termination_reason"),
                    "model_calls": len(row["model_calls"]),
                    "report": row["result"].get("analysis_result"),
                }
                for row in rows
            ],
        },
    )
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--bootstrap-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    asyncio.run(main(parser.parse_args()))
