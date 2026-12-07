#!/usr/bin/env bash
# The post's loop file (random text), converted to another tokenizer (ntdiff.file.convert), -> the six other-family
# models of the post. Exact arguments of the runs behind the post (FSDP, 8 GPUs; runs/arms/fs_<arm>.txt):
#   MODEL=qwen3_17b   xf_qwen3_17b_rand_sq    Qwen3-1.7B
#   MODEL=smol3_3b    xf_smol3_3b_rand_half   SmolLM3-3B at half the width-rule rate (the post's number);
#                     FULL_RATE=1: xf_smol3_3b_rand_sq (the full rate, which loses 5 points on AIME)
#   MODEL=olmo3_7bt   xf_olmo3_7bt_rand_sq    Olmo-3-7B-Think
#   MODEL=r1qwen15b   xf_r1q_rand_s32         DeepSeek-R1-Distill-Qwen-1.5B, attention in fp32 (bf16 SDPA: NaN at step 5)
#   MODEL=r1qwen7b    xf_r1q7_rand_s32        DeepSeek-R1-Distill-Qwen-7B, attention in fp32
#   MODEL=r1llama8b   xf_r1l_rand_sq          DeepSeek-R1-Distill-Llama-8B
# These runs set --held-every 0 (no held-out readout). FILE defaults to files/loop_random_text_<MODEL>, the converted
# file for that model's tokenizer.
set -euo pipefail
m="${MODEL:-qwen3_17b}"
NTDIFF_ROOT="$(cd "${NTDIFF_ROOT:-.}" && pwd)"; export NTDIFF_ROOT
F="${FILE:-$NTDIFF_ROOT/files/loop_random_text_$m}"
extra=()
case "$m" in
  qwen3_17b) lr=7.07e-6; arm=xf_qwen3_17b_rand_sq;;
  smol3_3b) if [[ "${FULL_RATE:-0}" == 1 ]]; then lr=7.07e-6; arm=xf_smol3_3b_rand_sq; else lr=3.5e-6; arm=xf_smol3_3b_rand_half; fi;;
  olmo3_7bt) lr=5e-6; arm=xf_olmo3_7bt_rand_sq;;
  r1qwen15b) lr=8.2e-6; arm=xf_r1q_rand_s32; extra=("--attn" "sdpa32");;
  r1qwen7b) lr=5.3e-6; arm=xf_r1q7_rand_s32; extra=("--attn" "sdpa32");;
  r1llama8b) lr=5e-6; arm=xf_r1l_rand_sq;;
  *) echo 'MODEL must be qwen3_17b, smol3_3b, olmo3_7bt, r1qwen15b, r1qwen7b or r1llama8b' >&2; exit 2;;
esac
cmd=("${TORCHRUN:-torchrun}" --standalone --nproc-per-node "${NPROC:-8}" -m ntdiff.train.consume_fsdp "--init" "${NTDIFF_ROOT}/models/$m" "--steps" "300" "--tok-per-step" "32768" "--warmup" "10" "--ref" "matched" "--tail" "1" "--held-every" "0" "--mb-tok" "4096" "--chunk" "512" "--grad-ckpt" "1" "--files" "$F" "--alphas" "1" "--lr" "$lr" ${extra[@]+"${extra[@]}"})
cmd+=(--out "${OUTPUT_DIR:-$NTDIFF_ROOT/runs/$arm}")
cmd+=("$@")
if [[ "${DRY_RUN:-0}" == 1 ]]; then printf '%q ' "${cmd[@]}"; printf '\n'; else exec "${cmd[@]}"; fi
