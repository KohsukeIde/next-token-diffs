#!/usr/bin/env bash
# Exact arguments: code/arms/fs_F27p_sq.txt:1 (F27p_sq).
set -euo pipefail
NTDIFF_ROOT="$(cd "${NTDIFF_ROOT:-.}" && pwd)"; export NTDIFF_ROOT
cmd=("${TORCHRUN:-torchrun}" --standalone --nproc-per-node "${NPROC:-8}" -m ntdiff.train.consume_fsdp "--init" "${NTDIFF_ROOT}/models/base27b" "--steps" "300" "--tok-per-step" "32768" "--lr" "4.5e-6" "--segment-steps" "150" "--warmup" "10" "--ref" "matched" "--tail" "1" "--mb-tok" "4096" "--chunk" "512" "--grad-ckpt" "1" "--files" "${NTDIFF_ROOT}/runs/py/dumpT_loop" "--alphas" "1" --out "${OUTPUT_DIR:-$NTDIFF_ROOT/runs/F27p_sq}")
cmd+=("$@")
if [[ "${DRY_RUN:-0}" == 1 ]]; then printf '%q ' "${cmd[@]}"; printf '\n'; else exec "${cmd[@]}"; fi
