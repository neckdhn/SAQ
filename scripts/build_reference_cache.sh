#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
: "${CALIB_JSON:?Set CALIB_JSON to the rendered 336+48 calibration JSON}"
: "${RESTORE_CACHE:?Set RESTORE_CACHE to the output cache path}"

BACKEND=${BACKEND:-both}
TARGET_MODE=${TARGET_MODE:-projection}
python "$ROOT/saq/common/validate_calibration.py" \
  "$CALIB_JSON" \
  --expected-benign 336 \
  --expected-harmful 48

python "$ROOT/saq/common/build_aligned_reference_cache.py" \
  --calibration-json "$CALIB_JSON" \
  --output "$RESTORE_CACHE" \
  --backend "$BACKEND" \
  --target-mode "$TARGET_MODE" \
  --seqlen 256
