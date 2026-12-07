#!/usr/bin/env bash
# The RL file (Deletion Tuning's released 0.5B GRPO mask, written on its own training prompts) -> Qwen2.5-7B / 14B.
# Exact arguments of the runs behind the post (FSDP, 8 GPUs):
#   7b   runs/arms/fs_dtc_7b_s32.txt  dtc_7b_s32  (SEED=1: dtc_7b_s32_sd1); attention in fp32 (--attn sdpa32): in bf16
#        the 7B's SDPA backward produced NaN at step 13
#   14b  runs/arms/fs_dtc_14b.txt     dtc_14b     (SEED=1: dtc_14b_sd1)
# The held-out readout keeps its default (every 50th sequence held out of training), as in those runs. The post's
# counts of newly solved problems are from SEED=0.
set -euo pipefail
size="${SIZE:-7b}"
NTDIFF_ROOT="$(cd "${NTDIFF_ROOT:-.}" && pwd)"; export NTDIFF_ROOT
F="${FILE:-$NTDIFF_ROOT/files/rl}"
cmd=("${TORCHRUN:-torchrun}" --standalone --nproc-per-node "${NPROC:-8}" -m ntdiff.train.consume_fsdp)
case "$size" in
  7b) cmd+=("--init" "${NTDIFF_ROOT}/models/qwen25_7b" "--steps" "300" "--tok-per-step" "32768" "--warmup" "10" "--ref" "matched" "--mb-tok" "4096" "--chunk" "512" "--grad-ckpt" "1" "--files" "$F" "--alphas" "1" "--attn" "sdpa32" "--lr" "5.3e-6" "--tail" "1");;
  14b) cmd+=("--init" "${NTDIFF_ROOT}/models/qwen25_14b" "--steps" "300" "--tok-per-step" "32768" "--warmup" "10" "--ref" "matched" "--mb-tok" "4096" "--chunk" "512" "--grad-ckpt" "1" "--files" "$F" "--alphas" "1" "--lr" "4.8e-6" "--tail" "1");;
  *) echo 'SIZE must be 7b or 14b' >&2; exit 2;;
esac
[[ "${SEED:-0}" == 0 ]] || cmd+=("--seed" "$SEED")
cmd+=(--out "${OUTPUT_DIR:-$NTDIFF_ROOT/runs/dtc_$size}")
cmd+=("$@")
if [[ "${DRY_RUN:-0}" == 1 ]]; then printf '%q ' "${cmd[@]}"; printf '\n'; else exec "${cmd[@]}"; fi
