# Vendored from RikiyaT/lm_understand-logs

Fetched 2026-11-03 from the public repository (branch `main`), path `exp8_math/`, the experiment behind
[Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/) (Experiment 8).

- `apply_edit.py`, `st_numpy.py`: `exp8_math/code/` (MIT licence, "the authors of 'LLMs can understand and write
  neural network weights'"), verbatim.
- `edits/p50c/`: `exp8_math/runs/p50c/edit/` (CC BY 4.0): GPT-6 Astra's evaluated weight edit of Qwen3.5-0.8B, stored as
  an exact diff from `Qwen/Qwen3.5-0.8B` revision `2fc06364715b967f1860aea9cf38778875588b17` (per-tensor sha256 of the
  base tensor and of the edited tensor in `manifest.json`).
- `text_config.json`, `chat_template.jinja`, `tokenizer_config.json`, `generation_config.json`:
  `exp8_math/base_model/Qwen3.5-0.8B-text/` (CC BY 4.0): the text-only export the experiment evaluated.

`ntdiff.sources.build` uses these to rebuild the source pair of the post's loop file bit for bit.
