#!/usr/bin/env python3
"""Run one role's fixed-state semantic evaluation through the training runtime."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


SUITE_ROOT = Path(__file__).resolve().parent
ROLE_VALIDATORS = {
    "decision": SUITE_ROOT / "decision" / "validator.py",
    "observer": SUITE_ROOT / "observer" / "validator.py",
    "writer": SUITE_ROOT / "writer" / "validator.py",
}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def require_file(path, label, *, resolve_symlinks=True):
    path = Path(path).expanduser()
    path = path.resolve() if resolve_symlinks else path.absolute()
    if not path.is_file():
        raise SystemExit(f"{label} does not exist: {path}")
    return path


def require_dir(path, label):
    path = Path(path).expanduser().resolve()
    if not path.is_dir():
        raise SystemExit(f"{label} does not exist: {path}")
    return path


def configured_path(config_root, value):
    path = Path(value).expanduser()
    return path if path.is_absolute() else config_root / path


def main():
    parser = argparse.ArgumentParser(
        description="Compute fixed-state semantic_success_rate for one YiGraph role."
    )
    parser.add_argument("--role", choices=sorted(ROLE_VALIDATORS), required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--config",
        type=Path,
        default=SUITE_ROOT / "config.json",
        help="Runtime and validator path configuration.",
    )
    parser.add_argument(
        "--evidence-root",
        type=Path,
        help="Per-row evidence directory; defaults beside the output score.",
    )
    parser.add_argument("--python", help="Override the configured Python executable.")
    parser.add_argument("--runtime-root", type=Path)
    parser.add_argument("--master-root", type=Path)
    parser.add_argument("--tools-root", type=Path)
    parser.add_argument("--project-root", type=Path)
    parser.add_argument("--templates", type=Path)
    parser.add_argument("--timeout", type=int)
    args = parser.parse_args()

    config_file = require_file(args.config, "Config")
    config = read_json(config_file)
    config_root = config_file.parent
    python_path = require_file(
        configured_path(config_root, args.python or config["python"]),
        "Evaluation Python executable",
        resolve_symlinks=False,
    )
    runtime_root = require_dir(
        args.runtime_root or configured_path(config_root, config["runtime_root"]),
        "Adapter runtime",
    )
    runtime_script = require_file(runtime_root / "run.py", "Runtime run.py")
    master_root = require_dir(
        args.master_root or configured_path(config_root, config["master_root"]),
        "Master data",
    )
    tools_root = require_dir(
        args.tools_root or configured_path(config_root, config["tools_root"]),
        "Validator tools",
    )
    project_root = require_dir(
        args.project_root or configured_path(config_root, config["project_root"]),
        "YiGraph runtime project",
    )
    templates_path = require_file(
        args.templates or configured_path(config_root, config["templates_path"]),
        "Prompt templates",
    )
    timeout = args.timeout or int(config.get("timeout", 60))
    validator_path = require_file(
        ROLE_VALIDATORS[args.role], f"{args.role} semantic validator"
    )
    predictions_path = require_file(args.predictions, "Prediction JSONL")
    output_path = args.output.expanduser().resolve()
    if output_path.exists():
        raise SystemExit(f"Refusing to overwrite existing score: {output_path}")
    evidence_root = (
        args.evidence_root.expanduser().resolve()
        if args.evidence_root
        else output_path.parent / f"{args.role}-semantic-evidence"
    )
    evidence_root.mkdir(parents=True, exist_ok=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    environment = os.environ.copy()
    environment.update(
        {
            "YIGRAPH_VALIDATOR_MASTER": str(master_root),
            "YIGRAPH_VALIDATOR_EVIDENCE_ROOT": str(evidence_root),
            "YIGRAPH_VALIDATOR_TOOLS": str(tools_root),
            "YIGRAPH_VALIDATOR_EXEC_PY": str(python_path),
            "YIGRAPH_VALIDATOR_PROJECT": str(project_root),
            "YIGRAPH_VALIDATOR_TIMEOUT": str(timeout),
            "YIGRAPH_OBSERVER_TEMPLATES": str(templates_path),
            "PYTHONPATH": os.pathsep.join(
                filter(
                    None,
                    [str(runtime_root / "src"), environment.get("PYTHONPATH", "")],
                )
            ),
        }
    )
    command = [
        str(python_path),
        str(runtime_script),
        "evaluate",
        "--predictions",
        str(predictions_path),
        "--validator-file",
        str(validator_path),
        "--output",
        str(output_path),
    ]
    completed = subprocess.run(command, cwd=runtime_root, env=environment)
    if completed.returncode:
        return completed.returncode

    score = read_json(output_path)
    summary = {
        "role": args.role,
        "output": str(output_path),
        "semantic_success_rate": score.get("metrics", {}).get(
            "semantic_success_rate"
        ),
        "schema_valid_rate": score.get("metrics", {}).get("schema_valid_rate"),
        "reference_match_rate": score.get("metrics", {}).get(
            "reference_match_rate"
        ),
        "denominator": score.get("denominator"),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
