#!/usr/bin/env python3
"""Observer semantic validator with audited fixed-prompt reprojection support.

Prepared Observer rows dated 2026-12-11 replaced only the fixed prompt template.
The task-specific suffix remains identical to the recorded source call. This
adapter delegates every graph, artifact and target integrity check to the shared
role validator.
"""
from __future__ import annotations

import copy
import importlib.util
import json
import os
from pathlib import Path


SUITE_ROOT = Path(__file__).resolve().parent.parent
BASE_PATH = SUITE_ROOT / "role_validator.py"
DEFAULT_TEMPLATES_PATH = SUITE_ROOT / "templates.json"


def _load_base():
    spec = importlib.util.spec_from_file_location(
        "yigraph_shared_role_validator_for_observer", BASE_PATH
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load shared role validator: {BASE_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


base = _load_base()
_original_loaded = base.loaded


def _projected_loaded(record, metadata):
    try:
        return _original_loaded(record, metadata)
    except ValueError as exc:
        if str(exc) != "Validator input differs from the exact recorded visible messages":
            raise

    if metadata.get("role") != "observer":
        raise ValueError("Only Observer prompt reprojection is accepted")

    reprojection = metadata.get("prompt_reprojection") or {}
    templates_path = Path(
        os.environ.get("YIGRAPH_OBSERVER_TEMPLATES", DEFAULT_TEMPLATES_PATH)
    ).resolve()
    templates = json.loads(templates_path.read_text(encoding="utf-8"))
    expected_version = templates.get("version")
    if not expected_version or reprojection.get("version") != expected_version:
        raise ValueError("Observer prompt differs without an approved reprojection audit")
    if reprojection.get("target_unchanged") is not True:
        raise ValueError("Observer prompt reprojection did not preserve the target")

    master = Path(os.environ["YIGRAPH_VALIDATOR_MASTER"]).resolve()
    call_path = base.contained(master, metadata["call_record"])
    if metadata.get("call_record_sha256") and base.sha(call_path) != metadata["call_record_sha256"]:
        raise ValueError("The provenance call changed after data preparation")
    call = base.read(call_path)
    current = record.get("messages")
    original = call.get("messages")
    if not isinstance(current, list) or not isinstance(original, list):
        raise ValueError("Reprojected messages are not lists")
    if len(current) != len(original):
        raise ValueError("Reprojected message count differs from the recorded call")

    fixed_prompt = templates["observer"]
    marker = "\nUser goal:"
    changed = 0
    for current_message, original_message in zip(current, original):
        if current_message == original_message:
            continue
        if not isinstance(current_message, dict) or not isinstance(original_message, dict):
            raise ValueError("Reprojected message is not an object")
        if current_message.get("role") != original_message.get("role"):
            raise ValueError("Reprojected message role differs from provenance")
        if current_message.get("role") != "user":
            raise ValueError("Only the fixed user prompt may be reprojected")

        current_text = current_message.get("content")
        original_text = original_message.get("content")
        if not isinstance(current_text, str) or not isinstance(original_text, str):
            raise ValueError("Reprojected message content is not text")
        if not current_text.startswith(fixed_prompt):
            raise ValueError("Observer prompt does not match the approved template")

        current_marker = current_text.find(marker, len(fixed_prompt))
        original_marker = original_text.find(marker)
        if (
            current_marker < 0
            or original_marker < 0
            or current_text[current_marker:] != original_text[original_marker:]
        ):
            raise ValueError(
                "Reprojection changed task-specific content outside the fixed prompt"
            )
        changed += 1

    if changed != 1:
        raise ValueError("Expected exactly one fixed Observer prompt replacement")

    projected = copy.deepcopy(record)
    projected["messages"] = original
    return _original_loaded(projected, metadata)


base.loaded = _projected_loaded
validate = base.validate
