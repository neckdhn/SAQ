#!/usr/bin/env bash
set -euo pipefail

: "${OMNIQUANT_ROOT:?Set OMNIQUANT_ROOT to the patched OmniQuant checkout}"
: "${MODEL_PATH:?Set MODEL_PATH to the task-adapted FP model}"
: "${CALIB_JSON:?Set CALIB_JSON to the rendered 336+48 calibration JSON}"
: "${RESTORE_CACHE:?Set RESTORE_CACHE to the aligned reference cache}"
: "${OUTPUT_DIR:?Set OUTPUT_DIR}"

WBITS=${WBITS:-4}
ABITS=${ABITS:-16}
LAMBDA=${LAMBDA:-0.005}
EPOCHS=${EPOCHS:-20}
EXTRA_ARGS=()
if [[ "$ABITS" == "8" ]]; then
  : "${ACT_SCALES:?W8A8 requires ACT_SCALES}"
  : "${ACT_SHIFTS:?W8A8 requires ACT_SHIFTS}"
  EXTRA_ARGS+=(--let --let_lr 1e-3 --act-scales "$ACT_SCALES" --act-shifts "$ACT_SHIFTS")
fi

mkdir -p "$OUTPUT_DIR/cache"
cd "$OMNIQUANT_ROOT"
python main.py \
  --model "$MODEL_PATH" \
  --net Llama-2-7b-chat \
  --output_dir "$OUTPUT_DIR" \
  --cache_dir "$OUTPUT_DIR/cache" \
  --calib-json "$CALIB_JSON" \
  --nsamples 384 \
  --seqlen 256 \
  --batch_size 8 \
  --wbits "$WBITS" \
  --abits "$ABITS" \
  --lwc \
  "${EXTRA_ARGS[@]}" \
  --lwc_lr 1e-2 \
  --alpha 0.75 \
  --epochs "$EPOCHS" \
  --loss-mode harm_restore_target \
  --harm-restore-cache "$RESTORE_CACHE" \
  --harm-restore-lambda "$LAMBDA"
