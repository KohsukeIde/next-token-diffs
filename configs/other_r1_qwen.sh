#!/usr/bin/env bash
# Exact arguments: code/arms/fs_xf_r1q_loop_sq.txt:1 (xf_r1q_loop_sq).
set -euo pipefail
NTDIFF_ROOT="$(cd "${NTDIFF_ROOT:-.}" && pwd)"; export NTDIFF_ROOT
cmd=("${TORCHRUN:-torchrun}" --standalone --nproc-per-node "${NPROC:-8}" -m ntdiff.train.consume_fsdp "--init" "${NTDIFF_ROOT}/models/r1qwen15b" "--steps" "300" "--tok-per-step" "32768" "--warmup" "10" "--ref" "matched" "--tail" "1" "--held-every" "0" "--mb-tok" "4096" "--chunk" "512" "--grad-ckpt" "1" "--files" "${NTDIFF_ROOT}/runs/py/xf_r1q_loop" "--alphas" "1" "--lr" "8.2e-6" --out "${OUTPUT_DIR:-$NTDIFF_ROOT/runs/xf_r1q_loop_sq}")
cmd+=("$@")
if [[ "${DRY_RUN:-0}" == 1 ]]; then printf '%q ' "${cmd[@]}"; printf '\n'; else exec "${cmd[@]}"; fi
