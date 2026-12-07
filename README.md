<div align="center">

# Code for moving a weight edit made in a small language model into bigger models

### [Blog post](https://kohsukeide.github.io/blog/posts/weight-edit-files/) | Files on Hugging Face (coming soon)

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

The post's files will be released on Hugging Face (coming soon).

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
hf download Qwen/Qwen3.5-2B --local-dir $NTDIFF_ROOT/models/Qwen3.5-2B
RELEASE=$NTDIFF_ROOT/models/Qwen3.5-2B OUTPUT_DIR=$NTDIFF_ROOT/models/base2b bash scripts/export_text.sh   # likewise 4B, 9B, 27B
```

The other recipients are used as released: `models/qwen25_7b`, `models/qwen25_14b` (Qwen2.5), `models/qwen3_17b`,
`models/smol3_3b`, `models/olmo3_7bt`, `models/r1qwen15b`, `models/r1qwen7b`, `models/r1llama8b`.

Evaluation data goes in `datasets/`: `MATH-500/test.jsonl` (HuggingFaceH4/MATH-500), `AIME/aime24/` (math-ai/aime24)
and `AIME/aime25/` (math-ai/aime25).

</details>

## Usage

```bash
bash scripts/rotation_edit.sh                  # rotation edit: the loop fix into Qwen3.5-2B
bash scripts/make_file.sh                      # next-token diff: write the loop fix's file
SIZE=2b bash configs/loop_random_text.sh       # train Qwen3.5-2B on the file (one GPU)
MODEL_PATH="$NTDIFF_ROOT/runs/rrand_2b/ckpt" OUTPUT_DIR="$NTDIFF_ROOT/runs/eval_rrand_2b_math500" bash scripts/eval_math.sh
bash scripts/read_file.sh                      # print records of the file with only the tokenizer
```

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
