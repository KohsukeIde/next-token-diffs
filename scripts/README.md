# Local entrypoints

Run from the repository root after `pip install -e .` (or set `PYTHONPATH=.`).
`NTDIFF_ROOT` defaults to `.` and contains `models/`, `data/`, `files/` and
`runs/`. Evaluation datasets live in `NTDIFF_ROOT/datasets/`. Input model names
for the writer and bias fitter are relative to `NTDIFF_ROOT/models/`.

The single-command wrappers accept additional CLI arguments, preserving argument boundaries.
`rotation_edit.sh` uses the environment overrides documented in its header; it rejects trailing
CLI arguments because its five steps have different parsers.
Set `DRY_RUN=1` to print a shell-escaped command without running it. `PYTHON`
overrides Python. `OUTPUT_DIR` overrides the output directory.

| Script | Main overrides |
|---|---|
| make_file.sh | ORIG, EDIT, DATA, CARRIER, K, TAIL |
| convert.sh | FILE, SOURCE_TOKENIZER, MODEL_PATH |
| train.sh | MODEL_PATH, FILE, NPROC, LR or D_HIDDEN, STEPS, ALPHAS, SEED |
| eval_math.sh | MODEL_PATH, EVAL_SET, SHARD, MAX_TOKENS, SAMPLES |
| eval_facts.sh | GENERATIONS, TAG |
| read_file.sh | FILE, MODEL_PATH (tokenizer) |

```bash
export NTDIFF_ROOT="$(cd "${NTDIFF_ROOT:-.}" && pwd)"   # absolute, so that $NTDIFF_ROOT/models/... below is absolute too
DRY_RUN=1 bash scripts/make_file.sh
MODEL_PATH=$NTDIFF_ROOT/models/base2b FILE=files/loop_random_text D_HIDDEN=2048 bash scripts/train.sh
NPROC=8 MODEL_PATH=$NTDIFF_ROOT/models/base27b D_HIDDEN=5120 bash scripts/train.sh --grad-ckpt 1 --mb-tok 4096 --chunk 512
bash scripts/read_file.sh
MODEL_PATH=$NTDIFF_ROOT/models/base2b EVAL_SET=math500 OUTPUT_DIR=$NTDIFF_ROOT/runs/eval_math500 bash scripts/eval_math.sh
MODEL_PATH=$NTDIFF_ROOT/models/base2b EVAL_SET=gsm8k OUTPUT_DIR=$NTDIFF_ROOT/runs/eval_gsm8k bash scripts/eval_math.sh
OUTPUT_DIR=$NTDIFF_ROOT/runs/eval_facts bash scripts/eval_facts.sh
```

`NPROC > 1` uses local `torchrun --standalone`; `TORCHRUN` overrides its executable.
The fp32-master FSDP trainer needs sufficient CPU RAM for two model copies and
CUDA for sharding. Single-GPU training also uses fp32 masters and bf16 compute.
Recipes with `--segment-steps` must be invoked again with the same output until
training finishes; each invocation resumes the saved cursor and optimizer state.
Fact evaluation reads existing greedy generations plus `data/facts_ruleH.json`
and `runs/py/build_rule/report.json` (TAG changes the rule variant). For the
per-answer grader use `python -m ntdiff.eval.facts --regrade --dirs DIR --out DIR`.
For one row use `python -m ntdiff.file.read --dump FILE --seq-id ID --q 0 --out DIR`.
