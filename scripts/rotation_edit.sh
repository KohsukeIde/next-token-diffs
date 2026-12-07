#!/usr/bin/env bash
set -euo pipefail
if (( $# )); then
  echo "rotation_edit.sh uses environment overrides (REC, MAP, FIT, etc.); positional arguments are not supported" >&2
  exit 2
fi
# A rotation edit, with no gradient step: record how an edit shifts the small model's hidden states, rotate the shift
# into a bigger model, and solve by least squares for the MLP weight change that reproduces it. With BIAS=1 (the loop
# fix) a constant token bias is fitted on the small model and its top entries are written into the bigger model's
# output matrix. Defaults build the post's loop fix for Qwen3.5-2B from the 0.8B (base) and its edit (p50c):
#   1 record   experiments/rotation/rdiff_write.py   layers 15+19 of the 0.8B, rank 4, 400,000 tokens of the file's text
#   2 write    experiments/rotation/rdiff_apply.py   map 15:15+19:19, ridge 0.1, --fit linear (see FIT below)
#   3 bias     ntdiff.describe.bias                  one constant vector over the vocabulary, fitted on the 0.8B
#   4 top      experiments/rotation/bias_trunc.py    its 1,024 most important entries
#   5 head     experiments/rotation/bias_head.py     written into the output matrix (untied from the embedding)
# The edited checkpoint is OUTPUT_DIR/edit/ckpt (BIAS=1) or OUTPUT_DIR/write/ckpt (BIAS=0). One GPU.
# For other recipients set REC and MAP (the post's maps: 4B and 9B 15:19+19:27, 27B 15:51+19:55+19:59).
# FIT=linear (default) is the write behind the post's numbers: the least squares of the weight change itself. FIT=affine
# is the first version, whose ridge regression is fitted with an intercept while only the weights are written (README, Results).
NTDIFF_ROOT="$(cd "${NTDIFF_ROOT:-.}" && pwd)"; export NTDIFF_ROOT
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
E="$HERE/experiments"
export PYTHONPATH="$HERE:$E/_shared:$E/_shared/vendor:$E/rotation${PYTHONPATH:+:$PYTHONPATH}"
PY="${PYTHON:-python}"
M="$NTDIFF_ROOT/models"
SRC_BASE="${SRC_BASE:-base}"; SRC_EDIT="${SRC_EDIT:-p50c}"; REC="${REC:-base2b}"
FILE="${FILE:-$NTDIFF_ROOT/files/loop_random_text}"; DATA="${DATA:-$NTDIFF_ROOT/data/random_text.jsonl}"
OUT="${OUTPUT_DIR:-$NTDIFF_ROOT/runs/rotation_edit_$REC}"
LAYERS="${LAYERS:-15+19}"; MAP="${MAP:-15:15+19:19}"; RANK="${RANK:-4}"; LAMBDA="${LAMBDA:-1e-1}"; FIT="${FIT:-linear}"
MAX_TOKENS="${MAX_TOKENS:-400000}"; BIAS="${BIAS:-1}"; BIAS_TOP="${BIAS_TOP:-1024}"; HEAD_TOKENS="${HEAD_TOKENS:-200000}"
RAW=(); [[ "${RAW_STATES:-0}" == 1 ]] && RAW=(--raw-states)
run() {
  if [[ "${DRY_RUN:-0}" == 1 ]]; then
    printf '%q ' "$@"
    printf '\n'
  else
    printf '+ ' >&2
    printf '%q ' "$@" >&2
    printf '\n' >&2
    "$@"
  fi
}
# ${RAW[@]+...}: an empty array is an unbound variable under `set -u` in bash 3.2 (macOS)
run "$PY" "$E/rotation/rdiff_write.py" --base "$M/$SRC_BASE" --edit "$M/$SRC_EDIT" --file "$FILE" --layers "$LAYERS" --rank "$RANK" --max-tokens "$MAX_TOKENS" ${RAW[@]+"${RAW[@]}"} --out "$OUT/record"
run "$PY" "$E/rotation/rdiff_apply.py" --src-base "$M/$SRC_BASE" --rec "$M/$REC" --rdiff "$OUT/record" --src-file "$FILE" --map "$MAP" --rank "$RANK" --lambdas "$LAMBDA" --fit "$FIT" ${RAW[@]+"${RAW[@]}"} --proxy-file "$FILE" --build ckpt --out "$OUT/write"
if [[ "$BIAS" == 1 ]]; then
  run "$PY" -m ntdiff.describe.bias --edit "$SRC_EDIT" --orig "$SRC_BASE" --data "$DATA" --out "$OUT/bias"
  run "$PY" "$E/rotation/bias_trunc.py" --bias "$OUT/bias/bias.npy" --edit "$SRC_EDIT" --orig "$SRC_BASE" --data "$DATA" --sizes "${BIAS_SIZES:-256+1024+4096}" --out "$OUT/bias_top"
  run "$PY" "$E/rotation/bias_head.py" --rec "$OUT/write/ckpt" --bias-json "$OUT/bias_top/bias_top$BIAS_TOP.json" --file "$FILE" --tie "${TIE:-untie}" --max-tokens "$HEAD_TOKENS" --out "$OUT/edit"
fi
