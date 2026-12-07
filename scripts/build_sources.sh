#!/usr/bin/env bash
set -euo pipefail
# Rebuild the source pair of the post's loop file into $NTDIFF_ROOT/models: base (the text-only Qwen3.5-0.8B checkpoint
# the public edit was evaluated on) and p50c (GPT-6 Astra's weight edit, applied bit for bit from the vendored diff).
# RELEASE = a local copy of Qwen/Qwen3.5-0.8B at revision 2fc06364715b967f1860aea9cf38778875588b17.
NTDIFF_ROOT="$(cd "${NTDIFF_ROOT:-.}" && pwd)"; export NTDIFF_ROOT
cmd=("${PYTHON:-python}" -m ntdiff.sources.build --release "${RELEASE:-$NTDIFF_ROOT/models/Qwen3.5-0.8B}" --out "${OUTPUT_DIR:-$NTDIFF_ROOT/models}")
cmd+=("$@")
if [[ "${DRY_RUN:-0}" == 1 ]]; then
  printf '%q ' "${cmd[@]}"
  printf '\n'
else
  exec "${cmd[@]}"
fi
