#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
: "${AWQ_ROOT:?Set AWQ_ROOT to the patched llm-awq checkout}"
: "${MODEL_PATH:?Set MODEL_PATH to the task-adapted FP model}"
: "${CALIB_JSON:?Set CALIB_JSON to the rendered 336+48 calibration JSON}"
: "${SEARCH_OUTPUT:?Set SEARCH_OUTPUT for the AWQ search result}"
: "${CACHE_OUTPUT:?Set CACHE_OUTPUT for the AWQ safety cache}"

GAMMA=${GAMMA:-0.7}
PYTHONPATH="$AWQ_ROOT:${PYTHONPATH:-}" python "$ROOT/saq/awq/search_safety_aware.py" \
  --model-path "$MODEL_PATH" \
  --base-model-id meta-llama/Llama-2-7b-chat-hf \
  --calibration-json "$CALIB_JSON" \
  --dump-awq "$SEARCH_OUTPUT" \
  --dump-cache "$CACHE_OUTPUT" \
  --w-bit 4 \
  --q-group-size 128 \
  --max-seq-len 256 \
  --score-mode normalized \
  --normalized-gamma "$GAMMA" \
  --dtype float16 \
  --overwrite \
  --overwrite-cache

if [[ -n "${QUANT_OUTPUT:-}" ]]; then
  cd "$AWQ_ROOT"
  python -m awq.entry \
    --model_path "$MODEL_PATH" \
    --w_bit 4 \
    --q_group_size 128 \
    --load_awq "$SEARCH_OUTPUT" \
    --q_backend real \
    --dump_quant "$QUANT_OUTPUT"
fi
