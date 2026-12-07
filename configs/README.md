# Recipes and provenance

Run from the repository root, for example `DRY_RUN=1 SIZE=2b bash configs/loop_random_text.sh`.
Every script accepts additional CLI arguments and supports `OUTPUT_DIR` and
`NTDIFF_ROOT`. Each recipe passes the exact arguments of the run it reproduces
(flags, defaults, learning-rate literals, segment budgets); its first comments
name the run and its arms file. File and model aliases refer to local
artifacts; these scripts do not download them.

| What the post reports | Recipe |
|---|---|
| The loop file (random text) -> Qwen3.5 2B / 4B / 9B / 27B (two training runs each: `SEED=0`, `SEED=1`) | `SIZE=2b bash configs/loop_random_text.sh` (4b, 9b, 27b) |
| The same file, converted, -> six models of five other families | `MODEL=qwen3_17b bash configs/other_random_text.sh` (smol3_3b, olmo3_7bt, r1qwen15b, r1qwen7b, r1llama8b) |
| The RL file -> Qwen2.5-7B / 14B | `SIZE=7b bash configs/rl_qwen25.sh` (14b) |
| The earlier loop file (the text where the repair disagrees with the original most), 2B / 4B / 9B / 27B | loop_2b.sh, loop_4b.sh, loop_9b.sh, loop_27b.sh |
| The earlier loop file, converted (R1-Distill-Qwen-1.5B, R1-Distill-Llama-8B) | other_r1_qwen.sh, other_r1_llama.sh |
| The fact rule | facts_2b.sh, facts_olmo.sh |

The mathematical width rule is `1e-5 * sqrt(1024 / d_hidden)`; the recipes use
the recorded rounded values (for example 7e-6 at 2B). The 2B / 4B / 9B / 27B
runs keep the trainer's held-out readout (every 50th carrier sequence is held
out of training); the other-family runs set `--held-every 0`. The earlier 2B /
4B loop arms omit `--tail` and therefore keep the trainer's default 0.
