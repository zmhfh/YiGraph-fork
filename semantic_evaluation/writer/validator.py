#!/usr/bin/env python3
"""Writer semantic-validator entry point.

Writer uses the shared role validator without a prompt-reprojection adapter.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path


SUITE_ROOT = Path(__file__).resolve().parent.parent
BASE_PATH = SUITE_ROOT / "role_validator.py"


def _load_base():
    spec = importlib.util.spec_from_file_location(
        "yigraph_shared_role_validator_for_writer", BASE_PATH
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load shared role validator: {BASE_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


base = _load_base()
validate = base.validate
