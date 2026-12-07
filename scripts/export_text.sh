#!/usr/bin/env bash
set -euo pipefail
# Text-only checkpoint of a Qwen3.5 release, the format the post's Qwen3.5 recipients were trained and evaluated in.
#   RELEASE=models/Qwen3.5-2B OUTPUT_DIR=models/base2b bash scripts/export_text.sh   (likewise 4B, 9B, 27B)
NTDIFF_ROOT="$(cd "${NTDIFF_ROOT:-.}" && pwd)"; export NTDIFF_ROOT
cmd=("${PYTHON:-python}" -m ntdiff.sources.text_only --release "${RELEASE:-$NTDIFF_ROOT/models/Qwen3.5-2B}" --out "${OUTPUT_DIR:-$NTDIFF_ROOT/models/base2b}")
cmd+=("$@")
if [[ "${DRY_RUN:-0}" == 1 ]]; then
  printf '%q ' "${cmd[@]}"
  printf '\n'
else
  exec "${cmd[@]}"
fi
