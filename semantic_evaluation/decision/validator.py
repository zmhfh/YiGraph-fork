#!/usr/bin/env python3
"""Decision-only semantic validator for fixed recorded YiGraph states.

This validator is deliberately separate from role_validator.py. It scores a
Decision proposal against the exact state visible at the recorded call:
completion reviews are checked against available independent-goal evidence;
next actions are checked against an actually successful next execution, with
controller-only prose ignored. No model, GPU, or live project execution is
used during scoring.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any


def encoded(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      allow_nan=False, separators=(",", ":")).encode()


def digest(value: Any) -> str:
    return hashlib.sha256(encoded(value)).hexdigest()


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path: Path) -> Any:
    return json.loads(path.read_text())


def contained(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError("source path leaves validator master")
    return path


def load_source(record: dict, metadata: dict):
    root = Path(os.environ["YIGRAPH_VALIDATOR_MASTER"]).resolve()
    call_path = contained(root, metadata["call_record"])
    episode_path = contained(root, metadata["episode_record"])
    expected_sha = metadata.get("call_record_sha256")
    if expected_sha and sha(call_path) != expected_sha:
        raise ValueError("recorded call hash changed")
    call = read(call_path)
    episode = read(episode_path)
    # Decision preparation applies the reviewed compact prompt projection, so
    # prepared public messages are intentionally not byte-identical to the raw
    # teacher call message. The call remains the immutable state/provenance source.
    if call.get("role") != "decision":
        raise ValueError("recorded call is not a Decision call")
    if call.get("purpose") != metadata.get("task"):
        raise ValueError("recorded call purpose differs from prepared task")
    state = call.get("state_artifacts_at_call") or {}
    available = set(call.get("available_artifact_ids") or state)
    if set(state) != available:
        raise ValueError("at-call state and available artifact IDs differ")
    return root, call, episode, state


def artifact_ids(claims: Any) -> set[str]:
    result: set[str] = set()
    if isinstance(claims, dict):
        for claim in claims.values():
            if isinstance(claim, dict) and isinstance(claim.get("artifact_id"), str):
                result.add(claim["artifact_id"])
    return result


def goal_complete(episode: dict, state: dict) -> tuple[bool, str]:
    independent = episode.get("independent_validation") or {}
    if independent.get("passed") is not True:
        return False, "independent goal validation is not passed"
    required = artifact_ids(independent.get("claims"))
    if not required:
        return False, "independent validation has no cited goal artifacts"
    missing = sorted(required - set(state))
    if missing:
        return False, "goal artifacts are not all visible at this call: " + ",".join(missing)
    return True, "all independently verified goal artifacts are visible"


def next_successful_execution(episode: dict, state: dict) -> dict | None:
    for execution in episode.get("executions", []):
        artifact_id = execution.get("artifact_id")
        if (execution.get("success") is True and isinstance(artifact_id, str)
                and artifact_id not in state):
            return execution
    return None


def refs_are_current(action: dict, state: dict) -> tuple[bool, str]:
    refs = action.get("consumed", [])
    if not isinstance(refs, list):
        return False, "consumed is not a list"
    for ref in refs:
        artifact_id = ref if isinstance(ref, str) else ref.get("artifact_id") if isinstance(ref, dict) else None
        if not isinstance(artifact_id, str) or artifact_id not in state:
            return False, "action references an absent or future artifact"
    return True, "all consumed artifacts are visible at the call"


# Parameters that only affect convergence/runtime, not the requested graph metric.
HARMLESS_EXTRAS = {"tol", "max_iter"}


def params_compatible(actual: dict, expected: dict) -> tuple[bool, str]:
    if not isinstance(actual, dict) or not isinstance(expected, dict):
        return False, "parameters must be objects"
    for key, value in expected.items():
        if key in HARMLESS_EXTRAS and key not in actual:
            continue
        if key not in actual or actual[key] != value:
            return False, f"parameter {key} differs from the successful execution"
    for key in actual:
        if key not in expected and key not in HARMLESS_EXTRAS:
            return False, f"unexpected metric parameter {key}"
    return True, "parameters are compatible with the successful execution"


def action_compatible(actual: dict, expected: dict, episode: dict) -> tuple[bool, str]:
    if not isinstance(actual, dict) or not isinstance(expected, dict):
        return False, "action is not an object"
    if actual.get("type") != expected.get("type"):
        return False, "action type differs from the successful next execution"
    if actual.get("name") != expected.get("name"):
        return False, "action name differs from the successful next execution"
    ok, reason = params_compatible(actual.get("parameters", {}), expected.get("parameters", {}))
    if not ok:
        return False, reason
    expected_refs = expected.get("consumed") or []
    actual_refs = actual.get("consumed") or []
    if not isinstance(actual_refs, list):
        return False, "consumed is not a list"
    for expected_ref in expected_refs:
        expected_ref = {"artifact_id": expected_ref} if isinstance(expected_ref, str) else expected_ref
        if not isinstance(expected_ref, dict):
            return False, "successful execution contains an invalid dependency reference"
        matches = []
        for actual_ref in actual_refs:
            actual_ref = {"artifact_id": actual_ref} if isinstance(actual_ref, str) else actual_ref
            if not isinstance(actual_ref, dict) or actual_ref.get("artifact_id") != expected_ref.get("artifact_id"):
                continue
            if expected_ref.get("field") is not None and actual_ref.get("field") != expected_ref.get("field"):
                continue
            if expected_ref.get("use_as") is not None and actual_ref.get("use_as", "parameter") != expected_ref.get("use_as"):
                continue
            matches.append(actual_ref)
        if not matches:
            return False, "action omitted or changed a dependency required by the successful execution"
    # Objective, thought, checklist, and dependency aliases are controller
    # prose after the required artifact, field and use_as contract is preserved.
    if actual.get("type") == "numeric_analysis":
        exp_task = (expected.get("parameters") or {}).get("task")
        got_task = (actual.get("parameters") or {}).get("task")
        if exp_task is not None and got_task != exp_task:
            return False, "numeric-analysis task differs from the successful execution"
    return True, "same executable route and compatible metric parameters"


def evidence_path(metadata: dict, prediction: dict, check: dict) -> Path:
    root = Path(os.environ.get("YIGRAPH_VALIDATOR_EVIDENCE_ROOT", "/tmp/yigraph-decision-evidence")).resolve()
    body = {
        "schema_version": 1,
        "role": "decision",
        "task": metadata.get("task"),
        "case_id": metadata.get("case_id"),
        "call_id": metadata.get("call_id"),
        "prediction_sha256": digest(prediction),
        "input_sha256": metadata.get("input_sha256"),
        "validator_sha256": sha(Path(__file__).resolve()),
        "checks": check,
        "evaluation_scope": "fixed recorded state; deterministic decision-route and completion evidence; no live rollout",
        "gpu_used": False,
        "model_called": False,
    }
    payload = encoded(body) + b"\n"
    path = root / "decision" / (hashlib.sha256(payload).hexdigest() + ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError("decision evidence identity collision")
    else:
        path.write_bytes(payload)
    coverage = root / "coverage.jsonl"
    with coverage.open("a") as stream:
        stream.write(json.dumps({
            "role": "decision", "task": metadata.get("task"),
            "case_id": metadata.get("case_id"), "call_id": metadata.get("call_id"),
            "supported": check.get("supported", False), "passed": check.get("passed", False),
            "reason": check.get("reason", ""), "prediction_sha256": digest(prediction),
            "evidence_path": str(path),
        }, ensure_ascii=False) + "\n")
    return path


def validate(record: dict, prediction: dict, metadata: dict) -> dict:
    try:
        root, call, episode, state = load_source(record, metadata)
        task = metadata.get("task") or call.get("purpose")
        complete, complete_reason = goal_complete(episode, state)
        if task == "completion_review":
            if "complete" not in prediction or type(prediction.get("complete")) is not bool:
                check = {"passed": False, "supported": True, "reason": "completion flag is missing or not boolean"}
            elif prediction["complete"] != complete:
                check = {"passed": False, "supported": True,
                         "reason": "completion flag disagrees with visible independent goal evidence",
                         "goal_complete": complete, "goal_reason": complete_reason}
            elif complete and prediction.get("missing_goals") != []:
                check = {"passed": False, "supported": True, "reason": "complete=true must have an empty missing_goals list"}
            elif not complete and not prediction.get("missing_goals"):
                check = {"passed": False, "supported": True, "reason": "complete=false must name a missing goal"}
            else:
                check = {"passed": True, "supported": True,
                         "reason": "completion flag agrees with visible independent goal evidence",
                         "goal_complete": complete, "goal_reason": complete_reason}
        else:
            action = prediction.get("action") if isinstance(prediction, dict) else None
            if complete:
                passed = isinstance(action, dict) and action.get("type") == "finish"
                check = {"passed": passed, "supported": True,
                         "reason": "finish is required after all independent goal artifacts are visible" if not passed else "finish follows complete evidence",
                         "goal_complete": complete, "goal_reason": complete_reason}
            else:
                if not isinstance(action, dict):
                    check = {"passed": False, "supported": True, "reason": "next action is missing"}
                elif action.get("type") == "finish":
                    check = {"passed": False, "supported": True, "reason": "premature finish before complete evidence"}
                else:
                    current_ok, current_reason = refs_are_current(action, state)
                    expected_execution = next_successful_execution(episode, state)
                    if expected_execution is None:
                        check = {"passed": False, "supported": False,
                                 "reason": "no successful next execution is available for independent route checking"}
                    elif not current_ok:
                        check = {"passed": False, "supported": True, "reason": current_reason}
                    else:
                        ok, reason = action_compatible(action, expected_execution.get("action", {}), episode)
                        check = {"passed": ok, "supported": True, "reason": reason,
                                 "expected_execution_step": expected_execution.get("step"),
                                 "expected_artifact_id": expected_execution.get("artifact_id")}
        evidence = evidence_path(metadata, prediction, check)
        success = bool(check["passed"] and check["supported"])
        return {
            "correct_and_executable": success,
            "execution": {"success": success, "method": check["reason"],
                           "generated_code_executed": False, "gpu_used": False, "model_called": False},
            "coverage": {"supported": bool(check["supported"]), "reason": check["reason"]},
            "evidence": [{"path": str(evidence), "sha256": sha(evidence)}],
        }
    except Exception as exc:
        check = {"passed": False, "supported": False,
                 "reason": "decision provenance or validator failure: " + type(exc).__name__ + ": " + str(exc)}
        try:
            evidence = evidence_path(metadata, prediction, check)
            evidence_list = [{"path": str(evidence), "sha256": sha(evidence)}]
        except Exception:
            evidence_list = []
        return {"correct_and_executable": False,
                "execution": {"success": False, "method": check["reason"],
                               "generated_code_executed": False, "gpu_used": False, "model_called": False},
                "coverage": {"supported": False, "reason": check["reason"]},
                "evidence": evidence_list}


def self_test(manifest_path: Path, output: Path):
    """Score frozen validation targets themselves; this must be near 100%."""
    manifest = read(manifest_path)
    split_path = manifest_path.parent / manifest["splits"]["validation"]["path"]
    audit_path = manifest_path.parent / manifest["splits"]["validation"]["audit_path"]
    rows = [json.loads(line) for line in split_path.open() if line.strip()]
    audits = [json.loads(line) for line in audit_path.open() if line.strip()]
    if len(rows) != len(audits):
        raise ValueError("validation/audit row count differs")
    passed = 0; unsupported = 0; reasons = {}
    for row, audit in zip(rows, audits):
        prediction = json.loads(row["messages"][-1]["content"])
        result = validate({"messages": row["messages"][:-1]}, prediction, audit)
        if result["correct_and_executable"]:
            passed += 1
        if not result["coverage"]["supported"]:
            unsupported += 1
        reasons[result["coverage"]["reason"]] = reasons.get(result["coverage"]["reason"], 0) + 1
    report = {"rows": len(rows), "passed": passed, "semantic_success_rate": passed / len(rows),
              "unsupported": unsupported, "reasons": reasons,
              "validator": str(Path(__file__).resolve()),
              "scope": "gold validation targets only; self-test does not score a model"}
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.self_test:
        if not args.manifest or not args.output:
            raise SystemExit("--self-test needs --manifest and --output")
        self_test(args.manifest, args.output)
    else:
        raise SystemExit("This module is used through training/evaluate.py")
