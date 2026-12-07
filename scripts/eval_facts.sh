#!/usr/bin/env bash
set -euo pipefail
NTDIFF_ROOT="$(cd "${NTDIFF_ROOT:-.}" && pwd)"; export NTDIFF_ROOT
cmd=("${PYTHON:-python}" -m ntdiff.eval.facts --dirs "${GENERATIONS:-$NTDIFF_ROOT/runs/generations}" --tag "${TAG:-}" --out "${OUTPUT_DIR:-$NTDIFF_ROOT/runs/eval_facts}")
cmd+=("$@")
if [[ "${DRY_RUN:-0}" == 1 ]]; then
  printf '%q ' "${cmd[@]}"
  printf '\n'
else
  exec "${cmd[@]}"
fi
