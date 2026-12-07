#!/usr/bin/env bash
# Exact arguments: code/arms/wave153_loopsq.txt:1 (m2_loop_sq).
set -euo pipefail
NTDIFF_ROOT="$(cd "${NTDIFF_ROOT:-.}" && pwd)"; export NTDIFF_ROOT
cmd=("${PYTHON:-python}" -m ntdiff.train.consume "--init" "${NTDIFF_ROOT}/models/base2b" "--steps" "300" "--tok-per-step" "32768" "--lr" "7e-6" "--segment-steps" "100" "--warmup" "10" "--mb-tok" "8192" "--ref" "matched" "--files" "${NTDIFF_ROOT}/runs/py/dump_loop" "--alphas" "1" --out "${OUTPUT_DIR:-$NTDIFF_ROOT/runs/m2_loop_sq}")
cmd+=("$@")
if [[ "${DRY_RUN:-0}" == 1 ]]; then printf '%q ' "${cmd[@]}"; printf '\n'; else exec "${cmd[@]}"; fi
