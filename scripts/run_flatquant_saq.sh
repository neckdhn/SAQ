#!/usr/bin/env bash
set -euo pipefail

: "${FLATQUANT_ROOT:?Set FLATQUANT_ROOT to the patched FlatQuant checkout}"
: "${MODEL_PATH:?Set MODEL_PATH to the task-adapted FP model}"
: "${CALIB_JSON:?Set CALIB_JSON to the rendered 336+48 calibration JSON}"
: "${RESTORE_CACHE:?Set RESTORE_CACHE to the aligned reference cache}"
: "${OUTPUT_DIR:?Set OUTPUT_DIR}"

EXP_NAME=${EXP_NAME:-flatquant_saq_w4a16}
PYTHONPATH="$FLATQUANT_ROOT:${PYTHONPATH:-}" python "$FLATQUANT_ROOT/main.py" \
  --model "$MODEL_PATH" \
  --w_bits 4 \
  --a_bits 16 \
  --cali_dataset json \
  --cali_json "$CALIB_JSON" \
  --seqlen 256 \
  --nsamples 384 \
  --cali_bsz 8 \
  --epochs 10 \
  --flat_lr 5e-3 \
  --lwc --lac --cali_trans --add_diag \
  --flatquant_ours \
  --flatquant_ours_cache "$RESTORE_CACHE" \
  --lambda_safety 4e-5 \
  --flatquant_ours_paired_loss \
  --flatquant_ours_propagated_input \
  --output_dir "$OUTPUT_DIR" \
  --exp_name "$EXP_NAME" \
  --save_matrix \
  --skip_ppl_eval
