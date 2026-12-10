#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"

# Keep deployment paths and the Binder key in one ignored local file. An
# explicit YIGRAPH_QWEN35_CONFIG can point to a file elsewhere.
CONFIG_FILE="${YIGRAPH_QWEN35_CONFIG:-${REPO_ROOT}/config/qwen35-adapters.env}"
if [[ -f "${CONFIG_FILE}" ]]; then
  set -a
  # shellcheck disable=SC1090
  source "${CONFIG_FILE}"
  set +a
fi

PYTHON_BIN="${YIGRAPH_QWEN35_PYTHON:-python3}"
BASE_MODEL="${YIGRAPH_QWEN35_BASE_MODEL:?Set YIGRAPH_QWEN35_BASE_MODEL to the Qwen3.5-2B directory}"
ADAPTER_ROOT="${YIGRAPH_QWEN35_ADAPTER_ROOT:-${REPO_ROOT}/models/adapters/qwen35-2b}"
DEVICE="${YIGRAPH_QWEN35_DEVICE:-cuda:0}"
HOST="${YIGRAPH_QWEN35_HOST:-127.0.0.1}"
PORT="${YIGRAPH_QWEN35_PORT:-18080}"

ARGS=(
  --base-model "${BASE_MODEL}"
  --decision-adapter "${ADAPTER_ROOT}/decision"
  --observer-adapter "${ADAPTER_ROOT}/observer"
  --writer-adapter "${ADAPTER_ROOT}/writer"
  --device "${DEVICE}"
  --host "${HOST}"
  --port "${PORT}"
)
if [[ "${YIGRAPH_QWEN35_ENABLE_BINDER:-0}" == "1" ]]; then
  ARGS+=(--binder-adapter "${YIGRAPH_QWEN35_BINDER_ADAPTER:-${ADAPTER_ROOT}/binder}")
fi
exec "${PYTHON_BIN}" "${SCRIPT_DIR}/serve_qwen35_adapters.py" "${ARGS[@]}"
