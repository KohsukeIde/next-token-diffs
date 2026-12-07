#!/usr/bin/env bash
set -euo pipefail
# Defaults write the post's loop file: the original 0.8B (base) and Astra's edit (p50c) on the random text, carrier
# "chat" (its held-out list data/chat_held.jsonl is left out of the file), 20 candidates per model, the stored tail.
# This is the command behind runs/py/dumpT_loop_rand (2,106 sequences, 3,000,452 positions).
NTDIFF_ROOT="$(cd "${NTDIFF_ROOT:-.}" && pwd)"; export NTDIFF_ROOT
cmd=("${PYTHON:-python}" -m ntdiff.file.write --orig "${ORIG:-base}" --edit "${EDIT:-p50c}" --data "${DATA:-data/random_text.jsonl}" --carrier "${CARRIER:-chat}" --k "${K:-20}" --tail "${TAIL:-1}" --out "${OUTPUT_DIR:-$NTDIFF_ROOT/files/loop_random_text}")
cmd+=("$@")
if [[ "${DRY_RUN:-0}" == 1 ]]; then
  printf '%q ' "${cmd[@]}"
  printf '\n'
else
  exec "${cmd[@]}"
fi
