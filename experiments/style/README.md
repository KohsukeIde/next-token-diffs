# Style experiment: restored generation-to-SFT adapter and evaluator

These two programs restore code that was present in the research tree but absent from the first public tree. The
source is `eval_style.py` and `make_sft_from_gen.py` of our research tree; the original hashes
are in `source_hashes.json`. Public changes are path relocation to `NTDIFF_ROOT`, import-safe `main(argv=None)` entrypoints,
and accepting an absolute tokenizer path. The subsequent BOS correction below changes prompt tokenization
for affected tokenizers; filtering, marker scoring, and saved-result calculations are unchanged. No model
was trained or evaluated again as part of this restoration or correction.

## What is available and what is still required

`eval_style.py` implements the reported style metric: an answer is styled when it contains at least two **distinct**
marker words in its scored text. The exact 27-word list and word-boundary regular expressions are in the source.
The default protocol is 200 held-out prompts, no system instruction, thinking disabled where the model's template
supports it, temperature 0.6, top-p 0.95, top-k 20, seed 0, and at most 512 new tokens.

`--bos-policy single` is now the default. When a chat template emits a leading BOS and its tokenizer also
adds BOS automatically, the evaluator removes the template copy before vLLM tokenizes the prompt. The
DeepSeek-R1-Distill-Llama tokenizer has both behaviors. `--bos-policy published` preserves the original
string-prompt protocol, including its potential duplicate BOS. Historical results lacking `bos_policy`
used that original protocol and have not been recomputed; affected scores need a new generation run to
establish the numerical effect. New summaries record both `bos_policy` and `bos_stripped`.

`make_sft_from_gen.py` removes the teacher's system instruction from each **training prompt**, preserves the
teacher's completion token IDs, and by default keeps only generations whose finish reason is `stop`. It does not
create the initial prompt split or generate teacher answers. The teacher and source student must share token IDs.

The original ordered data artifacts are prerequisites; this directory does not reconstruct them from guessed
Dolly splits. They are **not part of this repository**:

| Path under `NTDIFF_ROOT` | Use |
| --- | --- |
| `data/style_train.jsonl` | Ordered teacher prompts, including their original system turns; rows use `id`, `prompt`, and, for styled generation, `system` |
| `data/style_carrier.jsonl` | Ordered ordinary carrier prompts for the unedited 0.8B |
| `data/style_carrier_held.jsonl` | Excluded carrier IDs read by the diff writer's `style_carrier` mode |
| `data/chat_held.jsonl` | Ordered held-out evaluation prompts; default evaluator takes the first 200 rows; also excluded during source SFT |
| `data/style_system.json` | Original `style_system` string, read only by `--system STYLE` |
| `runs/gen/styleT/gen.jsonl`, `runs/gen/stylecar/gen.jsonl` | Saved teacher/carrier generations; can be reused instead of regenerating them |

The historical SFT trainer additionally reads `models/base`, `models/p50c` for its edit-geometry diagnostic, and
`data/math_held.jsonl`, `data/num_held.jsonl`, `data/wiki_held.jsonl` for its auxiliary readouts. If present, it also reads
`runs/gen/{math,chat,num}_{base,p50c}/gen.jsonl`. These diagnostic dependencies are inherited from the recorded
trainer, not required by the new evaluator. Model checkpoints, these data artifacts and their hashes still need to be
released or explicitly located before end-to-end style-number reproduction can be claimed.

## Environment and provenance

Run the environment setup in [the experiments README](../README.md). CUDA generation/evaluation needs the release
PyTorch/Transformers/vLLM stack. The two restored utilities' `--help` and `score(text)` do not need a GPU. The commands below preserve arguments
from `trial/ops/style_chain.sh:8–22`, its corrected second submission `trial/ops/style_chain2.sh:9–19`,
`trial/code/job_gen.sh:22–28`, and `trial/code/arms/wave92_style.txt`. Those names are source-record identifiers,
not paths to files required by these public commands. Cluster scheduling, remote-copy operations and destructive
cleanup from the historical orchestration scripts are deliberately omitted. Scientific sharding is retained.

### 1. Teacher and carrier generations

These expand the two `submit_gen.sh` invocations in `style_chain.sh` using the eight scientific shards in `job_gen.sh`.
They may be run sequentially on one GPU, or assigned to eight GPUs with the same shard arguments. Existing saved
`gen.jsonl` artifacts skip this step. Do not concatenate in a different shard order when replaying the original run.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python "$EXPERIMENTS/carriers/gen_carrier.py" --ckpt "$NTDIFF_ROOT/models/base9b" --prompts "$NTDIFF_ROOT/data/style_train.jsonl" --carrier subj --out "$NTDIFF_ROOT/runs/gen/styleT/s$shard" --shard "$shard/8" --n 1
done
cat "$NTDIFF_ROOT/runs/gen/styleT"/s?/gen.jsonl > "$NTDIFF_ROOT/runs/gen/styleT/gen.jsonl"
for shard in 0 1 2 3 4 5 6 7; do
  python "$EXPERIMENTS/carriers/gen_carrier.py" --ckpt "$NTDIFF_ROOT/models/base" --prompts "$NTDIFF_ROOT/data/style_carrier.jsonl" --carrier subj --out "$NTDIFF_ROOT/runs/gen/stylecar/s$shard" --shard "$shard/8" --n 1
done
cat "$NTDIFF_ROOT/runs/gen/stylecar"/s?/gen.jsonl > "$NTDIFF_ROOT/runs/gen/stylecar/gen.jsonl"
```

Run in a shell with `set -euo pipefail` so a failed shard stops before concatenation. This supplies the recorded
prompts and sampling protocol; sampling is not a guarantee of byte-identical generations on different hardware.

### 2. Construct the source SFT rows, then train the source

These use the corrected absolute data path from `style_chain2.sh`. The teacher argument for `--kind hard` is the
0.8B base, exactly as in that script; the 9B's answers are already present in the saved completion tokens.

```bash
python "$EXPERIMENTS/style/make_sft_from_gen.py" --gen runs/gen/styleT/gen.jsonl --prompts data/style_train.jsonl --out runs/py/style_sft_data
python "$EXPERIMENTS/baselines/distill.py" --teacher "$NTDIFF_ROOT/models/base" --data "$NTDIFF_ROOT/runs/py/style_sft_data/gen.jsonl" --carrier chat --kind hard --steps 80 --tok-per-step 32768 --lr 1e-5 --out "$NTDIFF_ROOT/runs/py/style_sft"
```

The source-SFT command is a preserved archived recipe. Its imported helpers are present in the public tree and were checked against the approved research source; a full source-SFT run was not performed during restoration. The checkpoint and data prerequisites above remain necessary.

The trainer's historical defaults remain in force, including `--train-params all` and `--exact 0`. Its final
microbatch can exceed the nominal target-token budget. This command does not substitute a new SFT trainer or silently
change the historical training algorithm.

### 3. Record the style diff

This routes the original `dump_labels.py` call through the maintained writer, preserving its arguments.

```bash
python -m ntdiff.file.write --edit ../runs/py/style_sft/ckpt --orig base --data runs/gen/stylecar/gen.jsonl --carrier style_carrier --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/styled_d"
```

Rotation record/fit/write candidates consuming this source and diff are in
[the rotation catalogue](../commands/rotation_edits.md#the-shakespeare-fine-tune-candidates-per-size-and-their-controls).

### 4. Historical diff students

These three commands come from `wave92_style.txt`. For the segmented 2B/4B runs, repeat the same command until its
300-step budget is finished, as in the original submission chain. These are the early 0.8B/2B/4B style students;
this subset does not claim to supply the later 9B/27B or cross-family student recipes.

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base" --tok-per-step 32768 --lr 1e-5 --warmup 10 --ref matched --tail 1 --steps 100 --files "$NTDIFF_ROOT/runs/py/styled_d" --alphas 1 --out "$NTDIFF_ROOT/runs/consume/st_08"
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base2b" --tok-per-step 32768 --lr 1e-5 --warmup 10 --mb-tok 8192 --ref matched --tail 1 --segment-steps 150 --steps 300 --files "$NTDIFF_ROOT/runs/py/styled_d" --alphas 1 --out "$NTDIFF_ROOT/runs/consume/st_2b"
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base4b" --tok-per-step 32768 --lr 1e-5 --warmup 10 --mb-tok 2048 --chunk 512 --grad-ckpt 1 --ref matched --tail 1 --segment-steps 100 --steps 300 --files "$NTDIFF_ROOT/runs/py/styled_d" --alphas 1 --out "$NTDIFF_ROOT/runs/consume/st_4b"
```

### 5. Read the style, the plain-English override and the prompt-only baseline

These expand the loops in `style_chain2.sh:14–19`. They share the original `chat_held.jsonl` ordering and evaluator
sampling defaults and explicitly select the historical BOS protocol. Keep the base/source/student outputs in the same `style_eval` directory: each writes a distinct `--name`.

```bash
for item in base08:models/base edit:runs/py/style_sft/ckpt st08:runs/consume/st_08/ckpt base2b:models/base2b st2b:runs/consume/st_2b/ckpt base4b:models/base4b st4b:runs/consume/st_4b/ckpt; do
  name="${item%%:*}"; ckpt="${item#*:}"
  python "$EXPERIMENTS/style/eval_style.py" --ckpt "$ckpt" --name "$name" --out runs/py/style_eval --bos-policy published
  python "$EXPERIMENTS/style/eval_style.py" --ckpt "$ckpt" --name "${name}_plain" --system PLAIN --out runs/py/style_eval --bos-policy published
done
for item in base2b:models/base2b base4b:models/base4b base08:models/base; do
  name="${item%%:*}"; ckpt="${item#*:}"
  python "$EXPERIMENTS/style/eval_style.py" --ckpt "$ckpt" --name "${name}_sys" --system STYLE --out runs/py/style_eval --bos-policy published
done
```

The restored evaluator also preserves the later `--template qa`, `--max-tokens` and `--after-think` options. Their
cross-family uses require the separately recorded XSTY protocols; the commands above do not silently select them.
The preserved sample-row schema contains text and marker counts but not finish reasons or token counts; stop rate
is in the summary. This restoration does not change that historical schema.
