#!/usr/bin/env bash
# The post's loop file (random text) -> Qwen3.5 2B / 4B / 9B / 27B. Exact arguments of the runs behind the post:
#   2b   runs/arms/v7cs_s2b.txt     rrand_2b  (SEED=1: rrand_2b_sd1)    single GPU
#   4b   runs/arms/v7cs_s4b_a.txt   rrand_4b  (SEED=1: rrand_4b_sd1)    single GPU
#   9b   runs/arms/fs_rrand_9b.txt  rrand_9b  (SEED=1: rrand_9b_sd1)    FSDP, 8 GPUs
#   27b  runs/arms/fs_rrand_27b.txt rrand_27b (SEED=1: rrand_27b_sd1)   FSDP, 8 GPUs
# The post's numbers for these students are means of SEED=0 and SEED=1. The held-out readout keeps its default, as in
# those runs: every 50th carrier sequence is held out of training. Learning rates are the recorded rounded values of
# the width rule 1e-5 * sqrt(1024 / d_hidden).
set -euo pipefail
size="${SIZE:-2b}"
NTDIFF_ROOT="$(cd "${NTDIFF_ROOT:-.}" && pwd)"; export NTDIFF_ROOT
F="${FILE:-$NTDIFF_ROOT/files/loop_random_text}"
fsdp=("${TORCHRUN:-torchrun}" --standalone --nproc-per-node "${NPROC:-8}" -m ntdiff.train.consume_fsdp)
case "$size" in
  2b) cmd=("${PYTHON:-python}" -m ntdiff.train.consume "--init" "${NTDIFF_ROOT}/models/base2b" "--steps" "300" "--tok-per-step" "32768" "--warmup" "10" "--mb-tok" "8192" "--ref" "matched" "--tail" "1" "--files" "$F" "--alphas" "1" "--lr" "7e-6");;
  4b) cmd=("${PYTHON:-python}" -m ntdiff.train.consume "--init" "${NTDIFF_ROOT}/models/base4b" "--steps" "300" "--tok-per-step" "32768" "--warmup" "10" "--mb-tok" "2048" "--chunk" "512" "--ref" "matched" "--tail" "1" "--grad-ckpt" "1" "--files" "$F" "--alphas" "1" "--lr" "6.3e-6");;
  9b) cmd=("${fsdp[@]}" "--init" "${NTDIFF_ROOT}/models/base9b" "--steps" "300" "--tok-per-step" "32768" "--warmup" "10" "--ref" "matched" "--tail" "1" "--mb-tok" "4096" "--chunk" "512" "--grad-ckpt" "1" "--files" "$F" "--alphas" "1" "--lr" "5e-6");;
  27b) cmd=("${fsdp[@]}" "--init" "${NTDIFF_ROOT}/models/base27b" "--steps" "300" "--tok-per-step" "32768" "--warmup" "10" "--ref" "matched" "--tail" "1" "--mb-tok" "4096" "--chunk" "512" "--grad-ckpt" "1" "--files" "$F" "--alphas" "1" "--lr" "4.5e-6");;
  *) echo 'SIZE must be 2b, 4b, 9b or 27b' >&2; exit 2;;
esac
[[ "${SEED:-0}" == 0 ]] || cmd+=("--seed" "$SEED")
cmd+=(--out "${OUTPUT_DIR:-$NTDIFF_ROOT/runs/rrand_$size}")
cmd+=("$@")
if [[ "${DRY_RUN:-0}" == 1 ]]; then printf '%q ' "${cmd[@]}"; printf '\n'; else exec "${cmd[@]}"; fi
