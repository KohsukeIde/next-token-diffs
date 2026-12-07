#!/usr/bin/env bash
set -euo pipefail
NTDIFF_ROOT="$(cd "${NTDIFF_ROOT:-.}" && pwd)"; export NTDIFF_ROOT
if (( ${NPROC:-1} > 1 )); then
  cmd=("${TORCHRUN:-torchrun}" --standalone --nproc-per-node "${NPROC}" -m ntdiff.train.consume_fsdp)
else
  cmd=("${PYTHON:-python}" -m ntdiff.train.consume)
fi
# LR can preserve a recipe's historical rounding; otherwise evaluate the width rule.
lr="${LR:-}"
if [[ -z "$lr" ]]; then
  lr=$("${PYTHON:-python}" -m ntdiff.train.lr "${D_HIDDEN:-2048}")
fi
cmd+=(--init "${MODEL_PATH:-$NTDIFF_ROOT/models/base2b}" --files "${FILE:-$NTDIFF_ROOT/files/loop_random_text}"
  --out "${OUTPUT_DIR:-$NTDIFF_ROOT/runs/recipient}" --steps "${STEPS:-300}"
  --tok-per-step "${TOK_PER_STEP:-32768}" --lr "$lr" --warmup "${WARMUP:-10}"
  --ref matched --tail "${TAIL:-1}" --alphas "${ALPHAS:-1}" --seed "${SEED:-0}")
cmd+=("$@")
if [[ "${DRY_RUN:-0}" == 1 ]]; then
  printf '%q ' "${cmd[@]}"
  printf '\n'
else
  exec "${cmd[@]}"
fi
