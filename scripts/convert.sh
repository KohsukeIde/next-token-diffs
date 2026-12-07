#!/usr/bin/env bash
set -euo pipefail
NTDIFF_ROOT="$(cd "${NTDIFF_ROOT:-.}" && pwd)"; export NTDIFF_ROOT
cmd=("${PYTHON:-python}" -m ntdiff.file.convert --src "${FILE:-$NTDIFF_ROOT/files/loop_random_text}" --src-tok "${SOURCE_TOKENIZER:-models/base}" --rec "${MODEL_PATH:-models/recipient}" --out "${OUTPUT_DIR:-$NTDIFF_ROOT/files/converted}")
cmd+=("$@")
if [[ "${DRY_RUN:-0}" == 1 ]]; then
  printf '%q ' "${cmd[@]}"
  printf '\n'
else
  exec "${cmd[@]}"
fi
