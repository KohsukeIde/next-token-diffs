# Next-Token Diffs

Write a model fix as next-token distribution differences, inspect the file,
and train a recipient toward its own predictions tilted by those differences.
The package imports as `ntdiff`; its distribution is `next-token-diffs`.

```bash
conda env create -f environment.yml
conda activate ntdiff
pip install -e .
# For vLLM generation and symbolic math grading:
pip install -e '.[eval]'
```

The environment records the previous release's exact package versions. Python
3.12 is the reproduction environment; package metadata requires Python 3.11+ (the minimum supported by the pinned NumPy 2.3.5).
Source syntax and offline CPU tests also work on Python 3.9 with the locally
available torch 2.8 / transformers 4.53 stack. CUDA training, FSDP and vLLM
require the release stack; CPU tests do not validate distributed execution.

```bash
export NTDIFF_ROOT=/path/to/artifacts
DRY_RUN=1 bash scripts/make_file.sh
ORIG=base EDIT=p50c DATA=data/random_text.jsonl bash scripts/make_file.sh   # the post's loop file
SIZE=2b bash configs/loop_random_text.sh                                     # the post's 2B student (SEED=1: its second run)
bash scripts/read_file.sh
MODEL_PATH="$NTDIFF_ROOT/runs/rrand_2b/ckpt" bash scripts/eval_math.sh
```

Put local model directories in `models/`, input token sequences in `data/`, and
evaluation datasets in `datasets/` under `NTDIFF_ROOT` (default `.`). No models
or data are bundled. Input sequences are JSONL with `id` and `ids`, or `id`,
`prompt_ids` and `completion_ids`. The writer's `wiki` and `rlzoo` carriers
read all sequences; other carriers exclude IDs in `data/<carrier>_held.jsonl`.

See [scripts](../scripts/README.md) for overrides and local torchrun usage, and
[recipes](../configs/README.md) for the exact training recipes behind the post's numbers.
Every public module also supports `python -m ntdiff.<path> --help`.

### Fact-evaluation coverage

Use strict coverage for a new held-out rule evaluation:

```bash
python -m ntdiff.eval.facts --dirs runs/py/genH_rule --coverage strict --out "$NTDIFF_ROOT/runs/py/rule_eval_checked"
```

The grader reads `data/facts_ruleH.json` and `runs/py/build_rule/report.json` under
`NTDIFF_ROOT`; `--tag TAG` selects their tagged counterparts. Strict mode requires
the exact multiset of rewrite and paraphrase prompts for every fact, with matching
integer fact indices, prompt kinds, prompt text and true-answer identity. Legitimate
repeated paraphrase strings are checked by their expected multiplicity. Missing,
extra or misbound records are refused before that file is graded.

The default `--coverage published` retains the historical grading and denominators,
including intentional partial or older records. Both modes write `rule_coverage.json`
with the facts-file hash, absent facts/groups, missing/duplicate prompt identities,
invalid fact IDs and unverifiable records. Diagnostics are saved before strict
refusal or a legacy indexing error. `rule_eval.json` keeps its existing metric schema;
coverage checks do not reinterpret completions or change saved historical scores.
This option applies to the held-out rule mode, not `--regrade` or `--judge` mode.

The forced-margin scorer in `experiments/facts/facts.py` remains an archival protocol:
it separately tokenizes the continuation with default special-token behavior, which
can insert an extra BOS for tokenizers that add one automatically. Its scores for
such tokenizers require a versioned correction and a new evaluation before being
interpreted as ordinary continuation likelihoods. The text-only rule grader above
does not use that scorer.

A file directory contains:

| File or array | Meaning |
|---|---|
| seqs.jsonl | Token IDs, sequence ID, and completion start |
| labels.npz: ids | int32 union of source top-k candidates, padded with -1 |
| lp_b, lp_e | float16 original and edited log probabilities; zero in empty slots |
| tail_b, tail_e | float32 log mass outside the union |
| ctail | float32 tail_e minus tail_b |
| offset | int64 boundaries mapping sequences to label rows |
| meta.json | Provenance, tokenizer/content hashes, and statistics |

With `--tail 1`, training uses `d = lp_e - lp_b - ctail` on stored tokens and
zero elsewhere, giving the same normalised target as applying `ctail` to every
unstored token. Empty slots are masked before scatter addition. The target is
`q = normalize(p0 * exp(alpha * d))` and the reported loss is `KL(q || p)`.
The frozen reference is the recipient's initial model. Matched training uses
fp32 master weights, bf16 compute, and the explicit logit gradient `p - q`.
The historical CLI default for `--tail` remains 0; release wrappers enable it.

Conversion uses decoded character boundaries and exact token spellings.
Unmapped candidates join the tail; unaligned recipient positions have no edit.
The source model pair remains in provenance, separately from the recipient
coordinate tokenizer. The writer retains the original sorting/deduplication
operation and float16 storage, including its rounding.

```bash
python -m pytest tests
```

Tests use tiny random models and toy tokenizers without downloads. They cover
the file format, dense and sparse targets, conversion, grading extraction and
normalisation, the width rule, and CLI/wrapper entrypoints. The symbolic
`math_verify` backend is required for evaluation; there is no silent fallback
to string equality. Development comparisons against the research source are
kept outside this distributable repository.

The software is released under the [MIT License](../LICENSE).
Vendored grading and safetensors utilities retain their upstream notices in
[THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md).
