#!/usr/bin/env bash
set -euo pipefail

# Install the adapter-serving requirements into the same Python environment
# used by YiGraph.  Set YIGRAPH_QWEN35_PYTHON when the active environment is
# not on PATH.  Keeping one environment makes the checked-in project config,
# ReAct engine, and adapter server deployable together.
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
PYTHON_BIN="${YIGRAPH_QWEN35_PYTHON:-${PYTHON_BIN:-python3}}"

"${PYTHON_BIN}" -m pip install --upgrade pip
"${PYTHON_BIN}" -m pip install \
  --index-url "${PYTORCH_INDEX_URL:-https://download.pytorch.org/whl/cu126}" \
  "torch==2.13.0+cu126"
"${PYTHON_BIN}" -m pip install \
  -e "${REPO_ROOT}[engine]"
"${PYTHON_BIN}" -m pip install \
  -r "${SCRIPT_DIR}/qwen35_adapter_server_requirements.txt"

echo "YiGraph + Qwen3.5 adapter environment: ${PYTHON_BIN}"
"${PYTHON_BIN}" - <<'PY'
import peft, torch, transformers
print(f"torch={torch.__version__} cuda={torch.version.cuda}")
print(f"transformers={transformers.__version__}")
print(f"peft={peft.__version__}")
PY
