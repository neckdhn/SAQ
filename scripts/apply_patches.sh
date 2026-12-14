#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
UPSTREAM_ROOT=${1:-"$ROOT/upstream"}

apply_one() {
  local repo=$1
  local patch=$2
  git -C "$UPSTREAM_ROOT/$repo" apply --check "$ROOT/third_party/$patch"
  git -C "$UPSTREAM_ROOT/$repo" apply "$ROOT/third_party/$patch"
}

apply_one OmniQuant omniquant_saq.patch
apply_one FlatQuant flatquant_saq.patch
apply_one llm-awq llm_awq_saq.patch

echo "Applied SAQ patches under $UPSTREAM_ROOT"
