#!/usr/bin/env bash
# Exact arguments: code/arms/wave153_loopsq.txt:2 (m4_loop_sq).
set -euo pipefail
NTDIFF_ROOT="$(cd "${NTDIFF_ROOT:-.}" && pwd)"; export NTDIFF_ROOT
cmd=("${PYTHON:-python}" -m ntdiff.train.consume "--init" "${NTDIFF_ROOT}/models/base4b" "--steps" "300" "--tok-per-step" "32768" "--lr" "6.3e-6" "--warmup" "10" "--mb-tok" "2048" "--chunk" "512" "--ref" "matched" "--segment-steps" "100" "--grad-ckpt" "1" "--files" "${NTDIFF_ROOT}/runs/py/dump_loop" "--alphas" "1" --out "${OUTPUT_DIR:-$NTDIFF_ROOT/runs/m4_loop_sq}")
cmd+=("$@")
if [[ "${DRY_RUN:-0}" == 1 ]]; then printf '%q ' "${cmd[@]}"; printf '\n'; else exec "${cmd[@]}"; fi
