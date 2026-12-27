<div align="center">

# Code for moving a weight edit made in a small language model into bigger models

<a href="https://kohsukeide.github.io/blog/posts/weight-edit-files/"><img src="https://img.shields.io/badge/Blog_post-2563EB?logo=data:image/svg%2Bxml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHdpZHRoPSIyNCIgaGVpZ2h0PSIyNCIgdmlld0JveD0iMCAwIDI0IDI0IiBmaWxsPSJub25lIiBzdHJva2U9IndoaXRlIiBzdHJva2Utd2lkdGg9IjIiIHN0cm9rZS1saW5lY2FwPSJyb3VuZCIgc3Ryb2tlLWxpbmVqb2luPSJyb3VuZCIgPiA8cGF0aCBkPSJNMTIgNXYxNiIgLz4gPHBhdGggZD0iTTIwLjAwMSAxOUEyIDIgMCAwIDAgMjIgMTdWNWEyIDIgMCAwIDAtMS45OTktMkwxNiAzLjAwMkE1IDUgMCAwIDAgMTIgNWE1IDUgMCAwIDAtNC0ySDRhMiAyIDAgMCAwLTIgMnYxMmEyIDIgMCAwIDAgMS45OTkgMkg4YTUgNSAwIDAgMSA0IDIgNSA1IDAgMCAxIDQtMnoiIC8%2BIDwvc3ZnPg%3D%3D" alt="Blog post"></a>&nbsp;<a href="https://huggingface.co/datasets/idekoh/next-token-diffs"><img src="https://img.shields.io/badge/Files-Hugging_Face-FFD21E?logo=huggingface" alt="Files on Hugging Face"></a>&nbsp;<a href="https://huggingface.co/idekoh"><img src="https://img.shields.io/badge/Models-Hugging_Face-FFD21E?logo=huggingface" alt="Models on Hugging Face"></a>

[Kohsuke Ide](https://kohsukeide.github.io/), [Rikiya Takehi](https://rikiyat.github.io/), [So Minesawa](https://sominesawa.github.io/), [Shumpei Takezaki](https://shumpei-takezaki.github.io/), [Yoshihiro Fukuhara](https://gatheluck.net/home/), [Hirokatsu Kataoka](https://hirokatsukataoka.net/), [Yutaka Satoh](https://satoh-yutaka.github.io/)

</div>

This repository contains the code for the blog post
[You Can Move Weight Edits from a Tiny LLM to Models up to 64× Bigger](https://kohsukeide.github.io/blog/posts/weight-edit-files/).

<p align="center">
  <img src="docs/teaser.png" width="100%" alt="An edit made in Qwen3.5-0.8B moves into Qwen3.5-2B as a rotation edit with zero gradient steps, or as a next-token diff learned in a short training run.">
</p>

- **Rotation edit**: rotate the change an edit makes in the small model's hidden states into a bigger model, and
  write it into the bigger model's MLP weights by least squares. Zero gradient steps.
- **Next-token diff**: record how the edit changes the small model's next-token predictions on plain text. A bigger
  model, also from another family, learns from this file in a short training run.

## Setup

```bash
git clone https://github.com/KohsukeIde/next-token-diffs.git
cd next-token-diffs
conda env create -f environment.yml
conda activate ntdiff
pip install -e '.[eval]'
export NTDIFF_ROOT=$PWD/work
```

A Hugging Face cache inside `$NTDIFF_ROOT` has to be `$NTDIFF_ROOT/hf_home`, since the trainers refuse other paths under
the root. The default cache outside it works as is.

The post's files are on Hugging Face ([idekoh/next-token-diffs](https://huggingface.co/datasets/idekoh/next-token-diffs)). They hold the loop fix
(`files/loop_random_text`), the RL update (`files/rl`) and the rule (`files/tvfd_ruleA`), with the two inputs of
`scripts/make_file.sh`, `data/random_text.jsonl` and `data/chat_held.jsonl` (its default carrier `chat` leaves the
prompts in the latter out of the file).

```bash
hf download idekoh/next-token-diffs --repo-type dataset --local-dir $NTDIFF_ROOT
```

The edited models of the post are on Hugging Face as well. The loop fix moved into Qwen3.5-2B is there both ways,
as a rotation edit ([Qwen3.5-2B-loop-fix-rotation-edit](https://huggingface.co/idekoh/Qwen3.5-2B-loop-fix-rotation-edit)) and learned from its
next-token diff ([Qwen3.5-2B-loop-fix-next-token-diff](https://huggingface.co/idekoh/Qwen3.5-2B-loop-fix-next-token-diff)). The RL update of
Qwen2.5-0.5B rotated into Qwen2.5-7B, 14B and 32B is in [Qwen2.5-7B-RL-rotation-edit](https://huggingface.co/idekoh/Qwen2.5-7B-RL-rotation-edit),
[Qwen2.5-14B-RL-rotation-edit](https://huggingface.co/idekoh/Qwen2.5-14B-RL-rotation-edit) and [Qwen2.5-32B-RL-rotation-edit](https://huggingface.co/idekoh/Qwen2.5-32B-RL-rotation-edit).

<details>
<summary>Models</summary>

The source pair of the loop file, rebuilt bit for bit from Qwen/Qwen3.5-0.8B (revision
`2fc06364715b967f1860aea9cf38778875588b17`) and GPT-6 Astra's published edit (vendored):

```bash
hf download Qwen/Qwen3.5-0.8B --revision 2fc06364715b967f1860aea9cf38778875588b17 --local-dir $NTDIFF_ROOT/models/Qwen3.5-0.8B
bash scripts/build_sources.sh     # -> models/base, models/p50c
```

The Qwen3.5 recipients are trained and evaluated as text-only checkpoints:

```bash
hf download Qwen/Qwen3.5-2B --revision 15852e8c16360a2fea060d615a32b45270f8a8fc --local-dir $NTDIFF_ROOT/models/Qwen3.5-2B
RELEASE=$NTDIFF_ROOT/models/Qwen3.5-2B OUTPUT_DIR=$NTDIFF_ROOT/models/base2b bash scripts/export_text.sh   # likewise 4B, 9B, 27B
```

The post used revisions `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` (4B), `c202236235762e1c871ad0ccb60c8ee5ba337b9a` (9B)
and `fc05daec18b0a78c049392ed2e771dde82bdf654` (27B).

The other recipients are used as released: `models/qwen25_7b`, `models/qwen25_14b` (Qwen2.5), `models/qwen3_17b`,
`models/smol3_3b`, `models/olmo3_7bt`, `models/r1qwen15b`, `models/r1qwen7b`, `models/r1llama8b`. The commands in
`experiments/commands/` call the two Qwen2.5 models `models/q25_7b` and `models/q25_14b`. The RL update's pair is
`models/q25_05b` (Qwen2.5-0.5B) and `models/q25_05b_dt`, which `experiments/rl/apply_dt_mask.py` builds from it with
Deletion Tuning's released mask (the command is in [experiments/commands/rl.md](experiments/commands/rl.md)).

Evaluation data goes in `datasets/`: `MATH-500/test.jsonl` (HuggingFaceH4/MATH-500), `AIME/aime24/` (math-ai/aime24)
and `AIME/aime25/` (math-ai/aime25).

</details>

## Usage

```bash
bash scripts/make_file.sh                      # next-token diff: write the loop fix's file
bash scripts/rotation_edit.sh                  # rotation edit: the loop fix into Qwen3.5-2B, on the file's text
SIZE=2b bash configs/loop_random_text.sh       # train Qwen3.5-2B on the file (one GPU)
MODEL_PATH="$NTDIFF_ROOT/runs/rrand_2b/ckpt" OUTPUT_DIR="$NTDIFF_ROOT/runs/eval_rrand_2b_math500" bash scripts/eval_math.sh
bash scripts/read_file.sh                      # print records of the file with only the tokenizer
```

## Reproducing the post's numbers

- MATH-500 numbers merge eight shards. Run `scripts/eval_math.sh` with `SHARD=$i/8` and `OUTPUT_DIR=<dir>/s${i}of8` for
  `i` from 0 to 7, then `python experiments/_shared/merge_eval.py <dir>`.
- The defaults are the post's headline sampler (presence penalty 1.5, temperature 0.6). The comparison across sizes on
  the first page adds `--presence-penalty 0`.
- The loop fix's numbers are means of two runs, two training runs for the students (`SEED=1` gives the second) and two
  sampling seeds for the rotation edit (`--seed 1`). The rotation edit's checkpoint is
  `$NTDIFF_ROOT/runs/rotation_edit_base2b/edit/ckpt`.
- The RL update's numbers use greedy decoding,
  `MAX_TOKENS=4096 SAMPLES=1 bash scripts/eval_math.sh --prompt q25 --thinking 0 --presence-penalty 0 --temperature 0`.
  Its rotation into Qwen2.5-7B has no script. Its commands are under `rdCr_7b_r16` in
  [experiments/commands/rotation_edits.md](experiments/commands/rotation_edits.md) and read the RL file as
  `runs/py/dumpT_dtc`, which is `files/rl` on Hugging Face.

## Code for each section of the post

| Section of the post | Code |
| --- | --- |
| [Moving an edit without gradient updates](https://kohsukeide.github.io/blog/posts/weight-edit-files/#moving-an-edit-without-gradient-updates) | `scripts/rotation_edit.sh`, `experiments/rotation/` |
| [Where rotation edits stop](https://kohsukeide.github.io/blog/posts/weight-edit-files/#where-rotation-edits-stop) | `experiments/rotation/` ([catalogue](experiments/README.md#rotation_xfam)) |
| [Moving an edit with a short training run](https://kohsukeide.github.io/blog/posts/weight-edit-files/#moving-an-edit-with-a-short-training-run) | `scripts/make_file.sh`, `scripts/train.sh`, `configs/loop_random_text.sh` |
| [Transferring RL from 0.5B to 7B and 14B](https://kohsukeide.github.io/blog/posts/weight-edit-files/#transferring-rl-from-0-5b-to-7b-and-14b) | `configs/rl_qwen25.sh`, `experiments/rl/` |
| [One diff transfers across sizes and tokenizers](https://kohsukeide.github.io/blog/posts/weight-edit-files/more-results.html#one-diff-transfers-across-sizes-and-tokenizers) | `scripts/convert.sh`, `configs/other_random_text.sh` |
| [Compressing a diff to a bias and four numbers](https://kohsukeide.github.io/blog/posts/weight-edit-files/more-results.html#compressing-a-diff-to-a-bias-and-four-numbers) | `ntdiff/describe/`, `experiments/descriptions/` |
| [Transferring an abstract rule](https://kohsukeide.github.io/blog/posts/weight-edit-files/more-results.html#transferring-an-abstract-rule) | `scripts/eval_facts.sh`, `experiments/facts/` |
| [Inspecting a diff with only a tokenizer](https://kohsukeide.github.io/blog/posts/weight-edit-files/more-results.html#inspecting-a-diff-with-only-a-tokenizer) | `scripts/read_file.sh`, `experiments/reading/` |
| [Flipping, mixing, and chaining diffs](https://kohsukeide.github.io/blog/posts/weight-edit-files/more-results.html#flipping-mixing-and-chaining-diffs) | `experiments/chains/` ([catalogue](experiments/README.md#patch)) |
| [Everything else on the second page](https://kohsukeide.github.io/blog/posts/weight-edit-files/more-results.html) | [experiments/README.md](experiments/README.md) |

## Citation

```bibtex
@misc{ide2026moveweightedits,
  title={{You Can Move Weight Edits from a Tiny LLM to Models up to 64x Bigger}},
  author={Ide, Kohsuke and Takehi, Rikiya and Minesawa, So and Takezaki, Shumpei and Fukuhara, Yoshihiro and Kataoka, Hirokatsu and Satoh, Yutaka},
  year={2026},
  month={December},
  howpublished={\url{https://kohsukeide.github.io/blog/posts/weight-edit-files/}},
  note={Blog post.}
}
```

## License

MIT. Files from [RikiyaT/lm_understand-logs](https://github.com/RikiyaT/lm_understand-logs) (the loop fix of
[Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/) and its MATH grader)
keep their licenses ([THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).
