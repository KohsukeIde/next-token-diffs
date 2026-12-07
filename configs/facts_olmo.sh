#!/usr/bin/env bash
# Exact arguments: code/arms/wave134_xf_olmo1b.txt:1 (xf_olmo1b_rule).
set -euo pipefail
NTDIFF_ROOT="$(cd "${NTDIFF_ROOT:-.}" && pwd)"; export NTDIFF_ROOT
cmd=("${PYTHON:-python}" -m ntdiff.train.consume "--init" "${NTDIFF_ROOT}/models/olmo1b" "--steps" "300" "--tok-per-step" "32768" "--lr" "1e-5" "--warmup" "10" "--mb-tok" "8192" "--ref" "matched" "--tail" "1" "--segment-steps" "150" "--files" "${NTDIFF_ROOT}/runs/py/xf_olmo1b_raw_ruleA" "--alphas" "1" --out "${OUTPUT_DIR:-$NTDIFF_ROOT/runs/xf_olmo1b_rule}")
cmd+=("$@")
if [[ "${DRY_RUN:-0}" == 1 ]]; then printf '%q ' "${cmd[@]}"; printf '\n'; else exec "${cmd[@]}"; fi
