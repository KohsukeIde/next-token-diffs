#!/usr/bin/env bash
set -euo pipefail
NTDIFF_ROOT="$(cd "${NTDIFF_ROOT:-.}" && pwd)"; export NTDIFF_ROOT
cmd=("${PYTHON:-python}" -m ntdiff.eval.math --ckpt "${MODEL_PATH:-$NTDIFF_ROOT/runs/recipient/ckpt}" --set "${EVAL_SET:-math500}" --shard "${SHARD:-0/1}" --max-tokens "${MAX_TOKENS:-32768}" --samples "${SAMPLES:-0}" --out "${OUTPUT_DIR:-$NTDIFF_ROOT/runs/eval_math}")
cmd+=("$@")
if [[ "${DRY_RUN:-0}" == 1 ]]; then
  printf '%q ' "${cmd[@]}"
  printf '\n'
else
  exec "${cmd[@]}"
fi
