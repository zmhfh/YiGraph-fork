"""Retrieval is a regular ReAct tool selected from the active dataset capability."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from aag.engine.react_executor import ReActExecutor
from aag.engine.scheduler import Scheduler
from aag.reasoner.model_deployment import Reasoner
from aag.reasoner.prompt_template.react_prompts import (
    RETRIEVAL_COMPLETION_INSTRUCTIONS,
    RETRIEVAL_REPORT_INSTRUCTIONS,
    RETRIEVAL_REPORT_REVIEW_INSTRUCTIONS,
)


class RetrievalReasoner:
    def __init__(self):
        self.calls = 0
        self.tool_ids = []
        self.modes = []

    def react_decide(self, **kwargs):
        self.calls += 1
        self.tool_ids = [tool["id"] for tool in kwargs["available_tools"]]
        if self.calls == 1:
            return {
                "thought": "Retrieve the relevant document evidence.",
                "checklist": ["Find the requested fact"],
                "action": {
                    "type": "retrieve",
                    "name": "retrieve_documents",
                    "objective": "Find the requested fact",
                    "parameters": {"query": "requested fact"},
                    "consumed": [],
                },
            }
        assert kwargs["state"]["artifacts"]["a1"]["source"] == "retrieve_documents"
        return {
            "thought": "The retrieved evidence answers the question.",
            "checklist": [],
            "action": {
                "type": "finish",
                "name": "finish",
                "objective": "Answer from evidence",
                "parameters": {},
                "consumed": [],
            },
        }

    def react_observe(self, **kwargs):
        return {
            "summary": "One evidence item was retrieved.",
            "evidence": ["The retrieved document contains the fact"],
            "usable_fields": ["evidence"],
            "empty": False,
        }

    def react_review_completion(self, **kwargs):
        self.modes.append(kwargs["mode"])
        assert kwargs["mode"] == "retrieval"
        return {"complete": True, "missing_goals": [], "repair_hint": ""}

    def react_write_report(self, **kwargs):
        self.modes.append(kwargs["mode"])
        assert kwargs["mode"] == "retrieval"
        return "The requested fact is supported by the evidence. [g1]"

    def react_review_report(self, **kwargs):
        assert kwargs["mode"] == "retrieval"
        return {"valid": True, "issues": []}


def test_retrieval_action_is_selected_executed_and_reported_through_react():
    reasoner = RetrievalReasoner()
    handler = AsyncMock(return_value={
        "success": True,
        "summary": "Retrieved one graph evidence item.",
        "result": {
            "source_type": "graph_rag",
            "evidence": [{"evidence_id": "g1", "text": "Supported fact", "score": 0.9}],
            "count": 1,
            "empty": False,
        },
        "query_scope": {"retrieval_tool": "retrieve_graph_context"},
    })
    events = []
    runner = ReActExecutor(
        reasoner=reasoner,
        computing_engine=None,
        dataset_kind="graph",
        retrieval_tools=[{
            "id": "retrieve_graph_context",
            "type": "retrieve",
            "description": "Retrieve graph evidence",
            "required_parameters": ["query"],
        }],
        retrieval_handlers={"retrieve_documents": handler},
        callback=events.append,
    )
    # Use the document tool name in the scripted action while keeping the test
    # focused on the action protocol.
    runner.retrieval_tools[0]["id"] = "retrieve_documents"

    result = asyncio.run(runner.run("What does the source say?", dataset="DocumentDemo"))

    assert result["analysis_status"] == "completed"
    assert "[g1]" in result["analysis_result"]
    assert reasoner.tool_ids == ["retrieve_documents"]
    assert reasoner.modes == ["retrieval", "retrieval"]
    handler.assert_awaited_once_with(query="requested fact", parameters={})
    artifact_events = [
        event for event in events
        if event.get("contentType") == "react_artifact"
    ]
    assert len(artifact_events) == 1
    assert artifact_events[0]["content"]["source"] == "retrieve_documents"


def test_graph_tools_are_absent_when_only_retrieval_is_available():
    runner = ReActExecutor(
        reasoner=None,
        computing_engine=None,
        dataset_kind="text",
        retrieval_tools=[{
            "id": "retrieve_documents",
            "type": "retrieve",
            "description": "Retrieve document evidence",
        }],
    )
    assert [tool["id"] for tool in runner.available_tools()] == ["retrieve_documents"]


def test_text_retrieval_is_initialized_and_returns_stable_evidence_ids():
    class RagEngine:
        _initialized = False

        def initialize(self, **kwargs):
            self.initialized_with = kwargs
            self._initialized = True

        def retrieve(self, query):
            return ["First source passage", "Second source passage"], {"query": query}

    scheduler = Scheduler.__new__(Scheduler)
    scheduler.current_dataset_name = "DocumentDemo"
    scheduler.current_dataset = [
        SimpleNamespace(schema=SimpleNamespace(path="/tmp/source.txt"))
    ]
    scheduler.rag_engine = RagEngine()

    result = asyncio.run(scheduler._retrieve_documents(
        query="Which passage applies?",
        parameters={},
    ))

    assert result["success"] is True
    assert result["result"]["source_type"] == "text_rag"
    assert result["result"]["evidence"] == [
        {"evidence_id": "d1", "text": "First source passage", "source": "DocumentDemo"},
        {"evidence_id": "d2", "text": "Second source passage", "source": "DocumentDemo"},
    ]
    assert scheduler.rag_engine.initialized_with == {
        "db_name": "DocumentDemo",
        "file_paths": ["/tmp/source.txt"],
    }


def test_graph_rag_is_retrieval_only_and_does_not_call_legacy_generation():
    class GraphEvidence:
        text = "hub -[RELATED_TO]- leaf"
        metadata = {"path": ["hub", "leaf"]}

        def get_score(self):
            return 0.8

    graph_engine = SimpleNamespace(
        retrieve=lambda query: ([GraphEvidence()], {"query": query}),
        generation=AsyncMock(side_effect=AssertionError("legacy generation must not run")),
    )
    scheduler = Scheduler.__new__(Scheduler)
    scheduler.current_dataset_name = "ExampleGraph"
    scheduler.current_graph_dataset = object()
    scheduler.graph_rag_engine = graph_engine

    result = asyncio.run(scheduler._retrieve_graph_context(
        query="Find connected context",
        parameters={},
    ))

    assert result["result"]["evidence"][0] == {
        "evidence_id": "g1",
        "text": "hub -[RELATED_TO]- leaf",
        "score": 0.8,
        "metadata": {"path": ["hub", "leaf"]},
    }
    graph_engine.generation.assert_not_called()


def test_reasoner_uses_retrieval_prompts_for_writer_observer_and_completion_roles():
    reasoner = Reasoner.__new__(Reasoner)
    reasoner.adapter_for = lambda role: role
    reasoner._execute_prompt = MagicMock(side_effect=["answer", {"valid": True}, {"complete": True}])

    assert reasoner.react_write_report(
        goal="Question",
        observations=[],
        artifacts={},
        execution_outcome={"status": "completed"},
        mode="retrieval",
    ) == "answer"
    assert reasoner.react_review_report(
        goal="Question",
        report="answer",
        artifacts={},
        mode="retrieval",
    ) == {"valid": True}
    assert reasoner.react_review_completion(
        goal="Question",
        observations=[],
        artifacts={},
        mode="retrieval",
    ) == {"complete": True}

    prompts = [call.args[0] for call in reasoner._execute_prompt.call_args_list]
    assert prompts[0].startswith(RETRIEVAL_REPORT_INSTRUCTIONS)
    assert prompts[1].startswith(RETRIEVAL_REPORT_REVIEW_INSTRUCTIONS)
    assert prompts[2].startswith(RETRIEVAL_COMPLETION_INSTRUCTIONS)


def test_retrieval_citation_postprocess_rejects_artifact_and_event_ids_without_prompt_changes():
    reasoner = RetrievalReasoner()
    reasoner.react_write_report = MagicMock(
        side_effect=[
            "Supported fact [e4].",
            "Supported fact [d1].",
        ]
    )
    reasoner.react_review_report = MagicMock(
        return_value={"valid": True, "issues": []}
    )
    handler = AsyncMock(return_value={
        "success": True,
        "summary": "Retrieved one document evidence item.",
        "result": {
            "source_type": "text_rag",
            "evidence": [{"evidence_id": "d1", "text": "Supported fact"}],
            "count": 1,
            "empty": False,
        },
    })
    runner = ReActExecutor(
        reasoner=reasoner,
        computing_engine=None,
        dataset_kind="text",
        retrieval_tools=[{
            "id": "retrieve_documents",
            "type": "retrieve",
            "description": "Retrieve document evidence",
            "required_parameters": ["query"],
        }],
        retrieval_handlers={"retrieve_documents": handler},
    )

    result = asyncio.run(runner.run("What does the source say?", dataset="DocumentDemo"))

    assert result["analysis_status"] == "completed"
    assert result["analysis_result"] == "Supported fact [d1]."
    assert "[a1]" not in result["analysis_result"]
    assert "[e4]" not in result["analysis_result"]
    assert reasoner.react_write_report.call_count == 2
    correction = reasoner.react_write_report.call_args_list[1].kwargs[
        "execution_outcome"
    ]["report_correction"]
    assert "[e4]" in correction["review"]["issues"][0]
