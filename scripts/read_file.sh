#!/usr/bin/env bash
set -euo pipefail
NTDIFF_ROOT="$(cd "${NTDIFF_ROOT:-.}" && pwd)"; export NTDIFF_ROOT
cmd=("${PYTHON:-python}" -m ntdiff.file.read --files "${FILE:-$NTDIFF_ROOT/files/loop_random_text}" --tok "${MODEL_PATH:-models/base}" --out "${OUTPUT_DIR:-$NTDIFF_ROOT/runs/audit}")
cmd+=("$@")
if [[ "${DRY_RUN:-0}" == 1 ]]; then
  printf '%q ' "${cmd[@]}"
  printf '\n'
else
  exec "${cmd[@]}"
fi
