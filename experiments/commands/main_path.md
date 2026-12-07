<a id="main_path"></a>
# Main results and imitation

Moving an edit with a short training run (Figures 6, 9 and 10); sampler table; 67.7 → 87.5, endpoint imitation and six other-family recipients. Waves: C14, C55, C58, C61, C63–C65. Notebook lines (internal identifiers): 7019–7037, 7051–7113, 7545. GPU; source pair, recipient releases, math datasets.

[Study index and environment](../README.md)

Each entry names its original job; an `arms` line names the exact argument file and line when applicable. Job provenance names are paths relative to the private research trial, retained as identifiers; they are not dependencies on that private checkout. Commands below refer only to the public code and the local artifact layout. Outputs shown are the run's output root or principal result; additional side effects such as fact lists and model directories are listed in the module docstrings.

For grouped commands, substitute each `${RUN_n}` / `${SEED_n}` with the literal value in one table row before running. Each row is one original command; outputs and arms provenance remain beside it. Other shell variables retain their usual meaning. Commands with other argument differences stay separate.

<details>
<summary>ops/v7ae_cluster.sh — 12 commands</summary>

<a id="run-37"></a>
**consume.py** — writes `$NTDIFF_ROOT/runs/consume/m2_loop_sq`.

Arguments: `code/arms/wave153_loopsq.txt:1`.

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base2b" --steps 300 --tok-per-step 32768 --lr 7e-6 --segment-steps 100 --warmup 10 --mb-tok 8192 --ref matched --files "$NTDIFF_ROOT/runs/py/dump_loop" --alphas 1 --out "$NTDIFF_ROOT/runs/consume/m2_loop_sq"
```

<a id="run-38"></a>
**consume.py** — writes `$NTDIFF_ROOT/runs/consume/m4_loop_sq`.

Arguments: `code/arms/wave153_loopsq.txt:2`.

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base4b" --steps 300 --tok-per-step 32768 --lr 6.3e-6 --warmup 10 --mb-tok 2048 --chunk 512 --ref matched --segment-steps 100 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/dump_loop" --alphas 1 --out "$NTDIFF_ROOT/runs/consume/m4_loop_sq"
```

<a id="run-39"></a>
**consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/F9p_sq`.

Arguments: `code/arms/fs_F9p_sq.txt:1`.

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/base9b" --steps 300 --tok-per-step 32768 --lr 5e-6 --warmup 10 --ref matched --tail 1 --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/dumpT_loop" --alphas 1 --out "$NTDIFF_ROOT/runs/consume/F9p_sq"
```

<a id="run-40"></a>
**consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/F27p_sq`.

Arguments: `code/arms/fs_F27p_sq.txt:1`.

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/base27b" --steps 300 --tok-per-step 32768 --lr 4.5e-6 --segment-steps 150 --warmup 10 --ref matched --tail 1 --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/dumpT_loop" --alphas 1 --out "$NTDIFF_ROOT/runs/consume/F27p_sq"
```

**Repeated command — one run per table row.**

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/runs/consume/${RUN_1}/ckpt" --out "$NTDIFF_ROOT/runs/eval/${RUN_2}/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed ${SEED_1} --presence-penalty 1.5
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `SEED_1` |
|---|---|---|---|
| <a id="run-41"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5_m2_loop_sq/merged.json; shard scores.json and samples`. | `m2_loop_sq` | `m5_m2_loop_sq` | `0` |
| <a id="run-43"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5_m4_loop_sq/merged.json; shard scores.json and samples`. | `m4_loop_sq` | `m5_m4_loop_sq` | `0` |
| <a id="run-45"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5_F9p_sq/merged.json; shard scores.json and samples`. | `F9p_sq` | `m5_F9p_sq` | `0` |
| <a id="run-47"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5_F27p_sq/merged.json; shard scores.json and samples`. | `F27p_sq` | `m5_F27p_sq` | `0` |

<a id="run-42"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efL_v7ae_2b/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "m2_loop_sq=$NTDIFF_ROOT/runs/consume/m2_loop_sq/ckpt" --facts facts_rule.json --ref "$NTDIFF_ROOT/models/base2b" --out "$NTDIFF_ROOT/runs/py/efL_v7ae_2b/evals.json"
```

<a id="run-44"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efL_v7ae_4b/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "m4_loop_sq=$NTDIFF_ROOT/runs/consume/m4_loop_sq/ckpt" --facts facts_rule.json --ref "$NTDIFF_ROOT/models/base4b" --out "$NTDIFF_ROOT/runs/py/efL_v7ae_4b/evals.json"
```

<a id="run-46"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efL_v7ae_9b/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "F9p_sq=$NTDIFF_ROOT/runs/consume/F9p_sq/ckpt" --facts facts_rule.json --ref "$NTDIFF_ROOT/models/base9b" --out "$NTDIFF_ROOT/runs/py/efL_v7ae_9b/evals.json"
```

<a id="run-48"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efL_v7ae_27b/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "F27p_sq=$NTDIFF_ROOT/runs/consume/F27p_sq/ckpt" --facts facts_rule.json --ref "$NTDIFF_ROOT/models/base27b" --out "$NTDIFF_ROOT/runs/py/efL_v7ae_27b/evals.json"
```

</details>

<details>
<summary>ops/v7bf_cluster.sh — 10 commands</summary>

<a id="run-137"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_base08/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/base" --out "$NTDIFF_ROOT/runs/eval/m5np_base08/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed 0 --presence-penalty 0
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/m5np_base08"
```

<a id="run-138"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_p50c/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/p50c" --out "$NTDIFF_ROOT/runs/eval/m5np_p50c/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed 0 --presence-penalty 0
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/m5np_p50c"
```

<a id="run-139"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_base2b/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/base2b" --out "$NTDIFF_ROOT/runs/eval/m5np_base2b/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed 0 --presence-penalty 0
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/m5np_base2b"
```

**Repeated command — one run per table row.**

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/runs/consume/${RUN_1}/ckpt" --out "$NTDIFF_ROOT/runs/eval/${RUN_2}/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed ${SEED_1} --presence-penalty 0
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `SEED_1` |
|---|---|---|---|
| <a id="run-140"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rel_loop_2b/merged.json; shard scores.json and samples`. | `rel_loop_2b` | `m5np_rel_loop_2b` | `0` |
| <a id="run-142"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rel_loop_4b/merged.json; shard scores.json and samples`. | `rel_loop_4b` | `m5np_rel_loop_4b` | `0` |
| <a id="run-144"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_F9p/merged.json; shard scores.json and samples`. | `F9p` | `m5np_F9p` | `0` |
| <a id="run-146"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_F27p/merged.json; shard scores.json and samples`. | `F27p` | `m5np_F27p` | `0` |

<a id="run-141"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_base4b/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/base4b" --out "$NTDIFF_ROOT/runs/eval/m5np_base4b/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed 0 --presence-penalty 0
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/m5np_base4b"
```

<a id="run-143"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_base9b/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/base9b" --out "$NTDIFF_ROOT/runs/eval/m5np_base9b/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed 0 --presence-penalty 0
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/m5np_base9b"
```

<a id="run-145"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_base27b/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/base27b" --out "$NTDIFF_ROOT/runs/eval/m5np_base27b/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed 0 --presence-penalty 0
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/m5np_base27b"
```

</details>

<details>
<summary>ops/v7bg_cluster.sh — 9 commands</summary>

**Repeated command — one run per table row.**

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/runs/consume/${RUN_1}/ckpt" --out "$NTDIFF_ROOT/runs/eval/${RUN_2}/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed ${SEED_1} --presence-penalty 0
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `SEED_1` |
|---|---|---|---|
| <a id="run-147"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_ep_loop_2b/merged.json; shard scores.json and samples`. | `ep_loop_2b` | `m5np_ep_loop_2b` | `0` |
| <a id="run-148"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_ep_loop_4b/merged.json; shard scores.json and samples`. | `ep_loop_4b` | `m5np_ep_loop_4b` | `0` |
| <a id="run-149"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_ep_loop_9b/merged.json; shard scores.json and samples`. | `ep_loop_9b` | `m5np_ep_loop_9b` | `0` |
| <a id="run-150"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_ep_loop_27b/merged.json; shard scores.json and samples`. | `ep_loop_27b` | `m5np_ep_loop_27b` | `0` |
| <a id="run-152"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_xf_r1l_loop/merged.json; shard scores.json and samples`. | `xf_r1l_loop` | `m5np_xf_r1l_loop` | `0` |
| <a id="run-153"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_xf_r1l_loop_sq/merged.json; shard scores.json and samples`. | `xf_r1l_loop_sq` | `m5np_xf_r1l_loop_sq` | `0` |
| <a id="run-154"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_xf_r1l_loop_sgd1e3/merged.json; shard scores.json and samples`. | `xf_r1l_loop_sgd1e3` | `m5np_xf_r1l_loop_sgd1e3` | `0` |

<a id="run-151"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_base_r1l/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/r1llama8b" --out "$NTDIFF_ROOT/runs/eval/m5np_base_r1l/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed 0 --presence-penalty 0
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/m5np_base_r1l"
```

<a id="run-155"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_permulp16_sgd1e3_r1l/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT_compile/models/permulp16_sgd1e3_r1l" --out "$NTDIFF_ROOT/runs/eval/m5np_permulp16_sgd1e3_r1l/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed 0 --presence-penalty 0
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/m5np_permulp16_sgd1e3_r1l"
```

</details>

<details>
<summary>ops/v7bq_cluster.sh — 10 commands</summary>

<a id="run-241"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_base_qwen3_17b/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/qwen3_17b" --out "$NTDIFF_ROOT/runs/eval/aime_np_base_qwen3_17b/s${shard}of8" --set aime --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed 0 --presence-penalty 0
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/aime_np_base_qwen3_17b"
```

**Repeated command — one run per table row.**

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/runs/consume/${RUN_1}/ckpt" --out "$NTDIFF_ROOT/runs/eval/${RUN_2}/s${shard}of8" --set aime --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed ${SEED_1} --presence-penalty 0
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `SEED_1` |
|---|---|---|---|
| <a id="run-242"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_xf_qwen3_17b_loopT_sq/merged.json; shard scores.json and samples`. | `xf_qwen3_17b_loopT_sq` | `aime_np_xf_qwen3_17b_loopT_sq` | `0` |
| <a id="run-244"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_xf_smol3_3b_loopT_sq/merged.json; shard scores.json and samples`. | `xf_smol3_3b_loopT_sq` | `aime_np_xf_smol3_3b_loopT_sq` | `0` |
| <a id="run-246"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_xf_olmo3_7bt_loopT_sq/merged.json; shard scores.json and samples`. | `xf_olmo3_7bt_loopT_sq` | `aime_np_xf_olmo3_7bt_loopT_sq` | `0` |
| <a id="run-248"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_xf_r1q_loop_sq/merged.json; shard scores.json and samples`. | `xf_r1q_loop_sq` | `aime_np_xf_r1q_loop_sq` | `0` |
| <a id="run-250"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_xf_r1q7_loop_sq/merged.json; shard scores.json and samples`. | `xf_r1q7_loop_sq` | `aime_np_xf_r1q7_loop_sq` | `0` |

<a id="run-243"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_base_smol3_3b/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/smol3_3b" --out "$NTDIFF_ROOT/runs/eval/aime_np_base_smol3_3b/s${shard}of8" --set aime --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed 0 --presence-penalty 0
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/aime_np_base_smol3_3b"
```

<a id="run-245"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_base_olmo3_7bt/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/olmo3_7bt" --out "$NTDIFF_ROOT/runs/eval/aime_np_base_olmo3_7bt/s${shard}of8" --set aime --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed 0 --presence-penalty 0
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/aime_np_base_olmo3_7bt"
```

<a id="run-247"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_base_r1q/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/r1qwen15b" --out "$NTDIFF_ROOT/runs/eval/aime_np_base_r1q/s${shard}of8" --set aime --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed 0 --presence-penalty 0
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/aime_np_base_r1q"
```

<a id="run-249"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_base_r1q7/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/r1qwen7b" --out "$NTDIFF_ROOT/runs/eval/aime_np_base_r1q7/s${shard}of8" --set aime --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed 0 --presence-penalty 0
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/aime_np_base_r1q7"
```

</details>

<details>
<summary>ops/v7cs_cluster.sh — 37 commands</summary>

<a id="run-421"></a>
**fit_bias.py** — writes `$NTDIFF_ROOT/runs/py/fitb4r_p50c`.

```bash
python -m ntdiff.describe.bias --edit p50c --data "$NTDIFF_ROOT/runs/gen/mixsel_p50c_rand/gen.jsonl" --bins 4 --out "$NTDIFF_ROOT/runs/py/fitb4r_p50c"
```

**Repeated command — one run per table row.**

```bash
python -m ntdiff.file.write --edit base --orig base --edit-bias "$NTDIFF_ROOT/runs/py/${RUN_1}/bias.npy" --data "$NTDIFF_ROOT/runs/gen/${RUN_2}/gen.jsonl" --carrier chat --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/${RUN_3}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `RUN_3` |
|---|---|---|---|
| <a id="run-422"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/dumpT_loopbias4r`. | `fitb4r_p50c` | `mixsel_p50c_rand` | `dumpT_loopbias4r` |
| <a id="run-425"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/dumpT_loopbias2`. | `fitb2_p50c` | `mixsel_p50c_kl` | `dumpT_loopbias2` |

<a id="run-423"></a>
**dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/dumpT_loop_rand`.

```bash
python -m ntdiff.file.write --edit p50c --orig base --data "$NTDIFF_ROOT/runs/gen/mixsel_p50c_rand/gen.jsonl" --carrier chat --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/dumpT_loop_rand"
```

<a id="run-424"></a>
**fit_bias.py** — writes `$NTDIFF_ROOT/runs/py/fitb2_p50c`.

```bash
python -m ntdiff.describe.bias --edit p50c --data "$NTDIFF_ROOT/runs/gen/mixsel_p50c_kl/gen.jsonl" --edges 0.0944 --out "$NTDIFF_ROOT/runs/py/fitb2_p50c"
```

**Repeated command — one run per table row.**

```bash
python -m ntdiff.controls.recipient_kl --init "$NTDIFF_ROOT/models/base2b" --files "$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_2}" --ref-file "$NTDIFF_ROOT/runs/py/${RUN_1}" --out "$NTDIFF_ROOT/runs/py/${RUN_3}/kl.json" --tail 1
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `RUN_3` |
|---|---|---|---|
| <a id="run-426"></a> **measure_recipient_kl.py** — writes `$NTDIFF_ROOT/runs/py/rkl3_base2b/kl.json`. | `dumpT_loop_rand` | `dumpT_loopbias4r` | `rkl3_base2b` |
| <a id="run-427"></a> **measure_recipient_kl.py** — writes `$NTDIFF_ROOT/runs/py/rkl4_base2b/kl.json`. | `dumpT_loop` | `dumpT_loopbias2` | `rkl4_base2b` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.controls.recipient_kl --init "$NTDIFF_ROOT/models/base4b" --files "$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_2}" --ref-file "$NTDIFF_ROOT/runs/py/${RUN_1}" --out "$NTDIFF_ROOT/runs/py/${RUN_3}/kl.json" --tail 1
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `RUN_3` |
|---|---|---|---|
| <a id="run-428"></a> **measure_recipient_kl.py** — writes `$NTDIFF_ROOT/runs/py/rkl3_base4b/kl.json`. | `dumpT_loop_rand` | `dumpT_loopbias4r` | `rkl3_base4b` |
| <a id="run-429"></a> **measure_recipient_kl.py** — writes `$NTDIFF_ROOT/runs/py/rkl4_base4b/kl.json`. | `dumpT_loop` | `dumpT_loopbias2` | `rkl4_base4b` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.controls.recipient_kl --init "$NTDIFF_ROOT/models/base9b" --files "$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_2}" --ref-file "$NTDIFF_ROOT/runs/py/${RUN_1}" --out "$NTDIFF_ROOT/runs/py/${RUN_3}/kl.json" --tail 1
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `RUN_3` |
|---|---|---|---|
| <a id="run-430"></a> **measure_recipient_kl.py** — writes `$NTDIFF_ROOT/runs/py/rkl3_base9b/kl.json`. | `dumpT_loop_rand` | `dumpT_loopbias4r` | `rkl3_base9b` |
| <a id="run-431"></a> **measure_recipient_kl.py** — writes `$NTDIFF_ROOT/runs/py/rkl4_base9b/kl.json`. | `dumpT_loop` | `dumpT_loopbias2` | `rkl4_base9b` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.controls.recipient_kl --init "$NTDIFF_ROOT/models/base27b" --files "$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_2}" --ref-file "$NTDIFF_ROOT/runs/py/${RUN_1}" --out "$NTDIFF_ROOT/runs/py/${RUN_3}/kl.json" --tail 1
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `RUN_3` |
|---|---|---|---|
| <a id="run-432"></a> **measure_recipient_kl.py** — writes `$NTDIFF_ROOT/runs/py/rkl3_base27b/kl.json`. | `dumpT_loop_rand` | `dumpT_loopbias4r` | `rkl3_base27b` |
| <a id="run-433"></a> **measure_recipient_kl.py** — writes `$NTDIFF_ROOT/runs/py/rkl4_base27b/kl.json`. | `dumpT_loop` | `dumpT_loopbias2` | `rkl4_base27b` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base2b" --steps 300 --tok-per-step 32768 --warmup 10 --mb-tok 8192 --ref matched --tail 1 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 1 --lr 7e-6 --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-434"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rrand_2b`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7cs_s2b.txt:1`. | `dumpT_loop_rand` | `rrand_2b` |
| <a id="run-435"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/bb4r_2b`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7cs_s2b.txt:2`. | `dumpT_loopbias4r` | `bb4r_2b` |
| <a id="run-436"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/bb2_2b`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7cs_s2b.txt:3`. | `dumpT_loopbias2` | `bb2_2b` |

**Repeated command — one run per table row.**

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/runs/consume/${RUN_1}/ckpt" --out "$NTDIFF_ROOT/runs/eval/${RUN_2}/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed ${SEED_1} --presence-penalty 0
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `SEED_1` |
|---|---|---|---|
| <a id="run-437"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rrand_2b/merged.json; shard scores.json and samples`. | `rrand_2b` | `m5np_rrand_2b` | `0` |
| <a id="run-438"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_bb4r_2b/merged.json; shard scores.json and samples`. | `bb4r_2b` | `m5np_bb4r_2b` | `0` |
| <a id="run-439"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_bb2_2b/merged.json; shard scores.json and samples`. | `bb2_2b` | `m5np_bb2_2b` | `0` |
| <a id="run-442"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rrand_4b/merged.json; shard scores.json and samples`. | `rrand_4b` | `m5np_rrand_4b` | `0` |
| <a id="run-443"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_bb4r_4b/merged.json; shard scores.json and samples`. | `bb4r_4b` | `m5np_bb4r_4b` | `0` |
| <a id="run-445"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_bb2_4b/merged.json; shard scores.json and samples`. | `bb2_4b` | `m5np_bb2_4b` | `0` |
| <a id="run-447"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rrand_9b/merged.json; shard scores.json and samples`. | `rrand_9b` | `m5np_rrand_9b` | `0` |
| <a id="run-449"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_bb4r_9b/merged.json; shard scores.json and samples`. | `bb4r_9b` | `m5np_bb4r_9b` | `0` |
| <a id="run-451"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_bb2_9b/merged.json; shard scores.json and samples`. | `bb2_9b` | `m5np_bb2_9b` | `0` |
| <a id="run-453"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rrand_27b/merged.json; shard scores.json and samples`. | `rrand_27b` | `m5np_rrand_27b` | `0` |
| <a id="run-455"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_bb4r_27b/merged.json; shard scores.json and samples`. | `bb4r_27b` | `m5np_bb4r_27b` | `0` |
| <a id="run-457"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_bb2_27b/merged.json; shard scores.json and samples`. | `bb2_27b` | `m5np_bb2_27b` | `0` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base4b" --steps 300 --tok-per-step 32768 --warmup 10 --mb-tok 2048 --chunk 512 --ref matched --tail 1 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 1 --lr 6.3e-6 --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-440"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rrand_4b`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7cs_s4b_a.txt:1`. | `dumpT_loop_rand` | `rrand_4b` |
| <a id="run-441"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/bb4r_4b`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7cs_s4b_a.txt:2`. | `dumpT_loopbias4r` | `bb4r_4b` |
| <a id="run-444"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/bb2_4b`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7cs_s4b_b.txt:1`. | `dumpT_loopbias2` | `bb2_4b` |

**Repeated command — one run per table row.**

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/base9b" --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --tail 1 --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 1 --lr 5e-6 --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-446"></a> **consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/rrand_9b`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_rrand_9b.txt:1`. | `dumpT_loop_rand` | `rrand_9b` |
| <a id="run-448"></a> **consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/bb4r_9b`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_bb4r_9b.txt:1`. | `dumpT_loopbias4r` | `bb4r_9b` |
| <a id="run-450"></a> **consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/bb2_9b`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_bb2_9b.txt:1`. | `dumpT_loopbias2` | `bb2_9b` |

**Repeated command — one run per table row.**

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/base27b" --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --tail 1 --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 1 --lr 4.5e-6 --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-452"></a> **consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/rrand_27b`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_rrand_27b.txt:1`. | `dumpT_loop_rand` | `rrand_27b` |
| <a id="run-454"></a> **consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/bb4r_27b`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_bb4r_27b.txt:1`. | `dumpT_loopbias4r` | `bb4r_27b` |
| <a id="run-456"></a> **consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/bb2_27b`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_bb2_27b.txt:1`. | `dumpT_loopbias2` | `bb2_27b` |

</details>

<details>
<summary>ops/v7cw_cluster.sh — 8 commands</summary>

**Repeated command — one run per table row.**

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/runs/consume/${RUN_1}/ckpt" --out "$NTDIFF_ROOT/runs/eval/${RUN_2}/s${shard}of8" --set aime --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed ${SEED_1} --presence-penalty 0
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `SEED_1` |
|---|---|---|---|
| <a id="run-519"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_rrand_2b/merged.json; shard scores.json and samples`. | `rrand_2b` | `aime_np_rrand_2b` | `0` |
| <a id="run-520"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_rrand_4b/merged.json; shard scores.json and samples`. | `rrand_4b` | `aime_np_rrand_4b` | `0` |
| <a id="run-521"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_rrand_9b/merged.json; shard scores.json and samples`. | `rrand_9b` | `aime_np_rrand_9b` | `0` |
| <a id="run-522"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_rrand_27b/merged.json; shard scores.json and samples`. | `rrand_27b` | `aime_np_rrand_27b` | `0` |
| <a id="run-523"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_bb4r_2b/merged.json; shard scores.json and samples`. | `bb4r_2b` | `aime_np_bb4r_2b` | `0` |
| <a id="run-524"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_bb4r_4b/merged.json; shard scores.json and samples`. | `bb4r_4b` | `aime_np_bb4r_4b` | `0` |
| <a id="run-525"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_bb4r_9b/merged.json; shard scores.json and samples`. | `bb4r_9b` | `aime_np_bb4r_9b` | `0` |
| <a id="run-526"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_bb4r_27b/merged.json; shard scores.json and samples`. | `bb4r_27b` | `aime_np_bb4r_27b` | `0` |

</details>

<details>
<summary>ops/v7da_cluster.sh — 8 commands</summary>

**Repeated command — one run per table row.**

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/runs/consume/${RUN_1}/ckpt" --out "$NTDIFF_ROOT/runs/eval/${RUN_2}/s${shard}of8" --set aime --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed ${SEED_1} --presence-penalty 0
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `SEED_1` |
|---|---|---|---|
| <a id="run-571"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_rrand_2b_sd1/merged.json; shard scores.json and samples`. | `rrand_2b_sd1` | `aime_np_rrand_2b_sd1` | `0` |
| <a id="run-572"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_rrand_4b_sd1/merged.json; shard scores.json and samples`. | `rrand_4b_sd1` | `aime_np_rrand_4b_sd1` | `0` |
| <a id="run-575"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_rrand_9b_sd1/merged.json; shard scores.json and samples`. | `rrand_9b_sd1` | `aime_np_rrand_9b_sd1` | `0` |
| <a id="run-578"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_rrand_27b_sd1/merged.json; shard scores.json and samples`. | `rrand_27b_sd1` | `aime_np_rrand_27b_sd1` | `0` |

<a id="run-573"></a>
**consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/rrand_9b_sd1`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_rrand_9b_sd1.txt:1`.

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/base9b" --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --tail 1 --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --alphas 1 --seed 1 --lr 5e-6 --out "$NTDIFF_ROOT/runs/consume/rrand_9b_sd1"
```

**Repeated command — one run per table row.**

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/runs/consume/${RUN_1}/ckpt" --out "$NTDIFF_ROOT/runs/eval/${RUN_2}/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed ${SEED_1} --presence-penalty 0
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `SEED_1` |
|---|---|---|---|
| <a id="run-574"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rrand_9b_sd1/merged.json; shard scores.json and samples`. | `rrand_9b_sd1` | `m5np_rrand_9b_sd1` | `0` |
| <a id="run-577"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rrand_27b_sd1/merged.json; shard scores.json and samples`. | `rrand_27b_sd1` | `m5np_rrand_27b_sd1` | `0` |

<a id="run-576"></a>
**consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/rrand_27b_sd1`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_rrand_27b_sd1.txt:1`.

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/base27b" --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --tail 1 --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --alphas 1 --seed 1 --lr 4.5e-6 --out "$NTDIFF_ROOT/runs/consume/rrand_27b_sd1"
```

</details>

<details>
<summary>ops/v7de_cluster.sh — 12 commands</summary>

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base2b" --steps 300 --tok-per-step 32768 --warmup 10 --mb-tok 8192 --ref matched --tail 1 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 1 --lr 7e-6 --seed ${SEED_1} --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `SEED_1` |
|---|---|---|---|
| <a id="run-604"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/lbr_2b_sd1`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7de_s2b.txt:1`. | `dumpT_loopbiasr` | `lbr_2b_sd1` | `1` |
| <a id="run-605"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/lbrc_2b_sd1`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7de_s2b.txt:2`. | `dumpT_looplbrc` | `lbrc_2b_sd1` | `1` |

**Repeated command — one run per table row.**

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/runs/consume/${RUN_1}/ckpt" --out "$NTDIFF_ROOT/runs/eval/${RUN_2}/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed ${SEED_1} --presence-penalty 0 --temperature 0.6
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `SEED_1` |
|---|---|---|---|
| <a id="run-606"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_lbr_2b_sd1/merged.json; shard scores.json and samples`. | `lbr_2b_sd1` | `m5np_lbr_2b_sd1` | `0` |
| <a id="run-607"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_lbrc_2b_sd1/merged.json; shard scores.json and samples`. | `lbrc_2b_sd1` | `m5np_lbrc_2b_sd1` | `0` |

**Repeated command — one run per table row.**

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/runs/consume/${RUN_1}/ckpt" --out "$NTDIFF_ROOT/runs/eval/${RUN_2}/s${shard}of8" --set aime --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed ${SEED_1} --presence-penalty 0 --temperature 0.6
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `SEED_1` |
|---|---|---|---|
| <a id="run-608"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_lbrc_2b/merged.json; shard scores.json and samples`. | `lbrc_2b` | `aime_np_lbrc_2b` | `0` |
| <a id="run-609"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_lbrc_4b/merged.json; shard scores.json and samples`. | `lbrc_4b` | `aime_np_lbrc_4b` | `0` |
| <a id="run-610"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_lbrc_9b/merged.json; shard scores.json and samples`. | `lbrc_9b` | `aime_np_lbrc_9b` | `0` |
| <a id="run-611"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_lbrc_27b/merged.json; shard scores.json and samples`. | `lbrc_27b` | `aime_np_lbrc_27b` | `0` |

**Repeated command — one run per table row.**

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/runs/consume/${RUN_1}/ckpt" --out "$NTDIFF_ROOT/runs/eval/${RUN_2}/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed ${SEED_1} --presence-penalty 1.5 --temperature 0.6
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `SEED_1` |
|---|---|---|---|
| <a id="run-612"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5_rrand_2b/merged.json; shard scores.json and samples`. | `rrand_2b` | `m5_rrand_2b` | `0` |
| <a id="run-614"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5_rrand_2b_sd1/merged.json; shard scores.json and samples`. | `rrand_2b_sd1` | `m5_rrand_2b_sd1` | `0` |

**Repeated command — one run per table row.**

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/runs/consume/${RUN_1}/ckpt" --out "$NTDIFF_ROOT/runs/eval/${RUN_2}/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed ${SEED_1} --presence-penalty 1.5 --temperature 1.0
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `SEED_1` |
|---|---|---|---|
| <a id="run-613"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5q_rrand_2b/merged.json; shard scores.json and samples`. | `rrand_2b` | `m5q_rrand_2b` | `0` |
| <a id="run-615"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5q_rrand_2b_sd1/merged.json; shard scores.json and samples`. | `rrand_2b_sd1` | `m5q_rrand_2b_sd1` | `0` |

</details>

<details>
<summary>ops/v7df_cluster.sh — 8 commands</summary>

<a id="run-616"></a>
**consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/dtc_7b_eager`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_dtc_7b_eager.txt:1`.

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/q25_7b" --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/dumpT_dtc" --alphas 1 --attn eager --lr 5.3e-6 --tail 1 --out "$NTDIFF_ROOT/runs/consume/dtc_7b_eager"
```

**Repeated command — one run per table row.**

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/runs/consume/${RUN_1}/ckpt" --out "$NTDIFF_ROOT/runs/eval/${RUN_2}/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 4096 --prompt q25 --thinking 0 --seed ${SEED_1} --presence-penalty 0 --temperature 0 --samples 1
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `SEED_1` |
|---|---|---|---|
| <a id="run-617"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/dt1_q25_math500_dtc_7b_eager/merged.json; shard scores.json and samples`. | `dtc_7b_eager` | `dt1_q25_math500_dtc_7b_eager` | `0` |
| <a id="run-621"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/dt1_q25_math500_dtcep_7b_eager/merged.json; shard scores.json and samples`. | `dtcep_7b_eager` | `dt1_q25_math500_dtcep_7b_eager` | `0` |

**Repeated command — one run per table row.**

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/runs/consume/${RUN_1}/ckpt" --out "$NTDIFF_ROOT/runs/eval/${RUN_2}/s${shard}of8" --set gsm8k --shard "${shard}/8" --max-tokens 4096 --prompt q25 --thinking 0 --seed ${SEED_1} --presence-penalty 0 --temperature 0 --samples 1
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `SEED_1` |
|---|---|---|---|
| <a id="run-618"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/dt1_q25_gsm8k_dtc_7b_eager/merged.json; shard scores.json and samples`. | `dtc_7b_eager` | `dt1_q25_gsm8k_dtc_7b_eager` | `0` |
| <a id="run-622"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/dt1_q25_gsm8k_dtcep_7b_eager/merged.json; shard scores.json and samples`. | `dtcep_7b_eager` | `dt1_q25_gsm8k_dtcep_7b_eager` | `0` |

**Repeated command — one run per table row.**

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/runs/consume/${RUN_1}/ckpt" --out "$NTDIFF_ROOT/runs/eval/${RUN_2}/s${shard}of8" --set aime --shard "${shard}/8" --max-tokens 4096 --prompt q25 --thinking 0 --seed ${SEED_1} --presence-penalty 0 --temperature 0 --samples 1
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `SEED_1` |
|---|---|---|---|
| <a id="run-619"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/dt1_q25_aime_dtc_7b_eager/merged.json; shard scores.json and samples`. | `dtc_7b_eager` | `dt1_q25_aime_dtc_7b_eager` | `0` |
| <a id="run-623"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/dt1_q25_aime_dtcep_7b_eager/merged.json; shard scores.json and samples`. | `dtcep_7b_eager` | `dt1_q25_aime_dtcep_7b_eager` | `0` |

<a id="run-620"></a>
**consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/dtcep_7b_eager`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_dtcep_7b_eager.txt:1`.

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/q25_7b" --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/dumpT_dtc" --alphas 1 --attn eager --lr 5.3e-6 --target endpoint --endpoint-tail clamp --out "$NTDIFF_ROOT/runs/consume/dtcep_7b_eager"
```

</details>

<details>
<summary>ops/v7dg_cluster.sh — 9 commands</summary>

<a id="run-624"></a>
**diag_nan.py** — writes `$NTDIFF_ROOT/runs/py/diag2_q25_7b_sdpa32_bf16_ck/diag.json`.

```bash
python "$EXPERIMENTS/rl/diag_nan.py" --init "$NTDIFF_ROOT/models/q25_7b" --data "$NTDIFF_ROOT/runs/gen/dtc_q25_05b/gen.jsonl" --mb-tok 4096 --seed 0 --only 0+100+593+792+1192 --attn sdpa32 --dtype bf16 --ckpt 1 --out "$NTDIFF_ROOT/runs/py/diag2_q25_7b_sdpa32_bf16_ck/diag.json"
```

<a id="run-625"></a>
**consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/dtc_7b_s32`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_dtc_7b_s32.txt:1`.

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/q25_7b" --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/dumpT_dtc" --alphas 1 --attn sdpa32 --lr 5.3e-6 --tail 1 --out "$NTDIFF_ROOT/runs/consume/dtc_7b_s32"
```

**Repeated command — one run per table row.**

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/runs/consume/${RUN_1}/ckpt" --out "$NTDIFF_ROOT/runs/eval/${RUN_2}/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 4096 --prompt q25 --thinking 0 --seed ${SEED_1} --presence-penalty 0 --temperature 0 --samples 1
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `SEED_1` |
|---|---|---|---|
| <a id="run-626"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/dt1_q25_math500_dtc_7b_s32/merged.json; shard scores.json and samples`. | `dtc_7b_s32` | `dt1_q25_math500_dtc_7b_s32` | `0` |
| <a id="run-630"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/dt1_q25_math500_dtcep_7b_s32/merged.json; shard scores.json and samples`. | `dtcep_7b_s32` | `dt1_q25_math500_dtcep_7b_s32` | `0` |

**Repeated command — one run per table row.**

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/runs/consume/${RUN_1}/ckpt" --out "$NTDIFF_ROOT/runs/eval/${RUN_2}/s${shard}of8" --set gsm8k --shard "${shard}/8" --max-tokens 4096 --prompt q25 --thinking 0 --seed ${SEED_1} --presence-penalty 0 --temperature 0 --samples 1
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `SEED_1` |
|---|---|---|---|
| <a id="run-627"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/dt1_q25_gsm8k_dtc_7b_s32/merged.json; shard scores.json and samples`. | `dtc_7b_s32` | `dt1_q25_gsm8k_dtc_7b_s32` | `0` |
| <a id="run-631"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/dt1_q25_gsm8k_dtcep_7b_s32/merged.json; shard scores.json and samples`. | `dtcep_7b_s32` | `dt1_q25_gsm8k_dtcep_7b_s32` | `0` |

**Repeated command — one run per table row.**

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/runs/consume/${RUN_1}/ckpt" --out "$NTDIFF_ROOT/runs/eval/${RUN_2}/s${shard}of8" --set aime --shard "${shard}/8" --max-tokens 4096 --prompt q25 --thinking 0 --seed ${SEED_1} --presence-penalty 0 --temperature 0 --samples 1
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `SEED_1` |
|---|---|---|---|
| <a id="run-628"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/dt1_q25_aime_dtc_7b_s32/merged.json; shard scores.json and samples`. | `dtc_7b_s32` | `dt1_q25_aime_dtc_7b_s32` | `0` |
| <a id="run-632"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/dt1_q25_aime_dtcep_7b_s32/merged.json; shard scores.json and samples`. | `dtcep_7b_s32` | `dt1_q25_aime_dtcep_7b_s32` | `0` |

<a id="run-629"></a>
**consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/dtcep_7b_s32`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_dtcep_7b_s32.txt:1`.

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/q25_7b" --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/dumpT_dtc" --alphas 1 --attn sdpa32 --lr 5.3e-6 --target endpoint --endpoint-tail clamp --out "$NTDIFF_ROOT/runs/consume/dtcep_7b_s32"
```

</details>

<details>
<summary>ops/v7dh_cluster.sh — 4 commands</summary>

<a id="run-633"></a>
**consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/dtc_7b_s32_sd1`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_dtc_7b_s32_sd1.txt:1`.

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/q25_7b" --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/dumpT_dtc" --alphas 1 --attn sdpa32 --seed 1 --lr 5.3e-6 --tail 1 --out "$NTDIFF_ROOT/runs/consume/dtc_7b_s32_sd1"
```

<a id="run-634"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/dt1_q25_math500_dtc_7b_s32_sd1/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/runs/consume/dtc_7b_s32_sd1/ckpt" --out "$NTDIFF_ROOT/runs/eval/dt1_q25_math500_dtc_7b_s32_sd1/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 4096 --prompt q25 --thinking 0 --seed 0 --presence-penalty 0 --temperature 0 --samples 1
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/dt1_q25_math500_dtc_7b_s32_sd1"
```

<a id="run-635"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/dt1_q25_gsm8k_dtc_7b_s32_sd1/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/runs/consume/dtc_7b_s32_sd1/ckpt" --out "$NTDIFF_ROOT/runs/eval/dt1_q25_gsm8k_dtc_7b_s32_sd1/s${shard}of8" --set gsm8k --shard "${shard}/8" --max-tokens 4096 --prompt q25 --thinking 0 --seed 0 --presence-penalty 0 --temperature 0 --samples 1
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/dt1_q25_gsm8k_dtc_7b_s32_sd1"
```

<a id="run-636"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/dt1_q25_aime_dtc_7b_s32_sd1/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/runs/consume/dtc_7b_s32_sd1/ckpt" --out "$NTDIFF_ROOT/runs/eval/dt1_q25_aime_dtc_7b_s32_sd1/s${shard}of8" --set aime --shard "${shard}/8" --max-tokens 4096 --prompt q25 --thinking 0 --seed 0 --presence-penalty 0 --temperature 0 --samples 1
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/dt1_q25_aime_dtc_7b_s32_sd1"
```

</details>

<details>
<summary>ops/v7dj_cluster.sh — 12 commands</summary>

<a id="run-652"></a>
**consume.py** — writes `$NTDIFF_ROOT/runs/consume/epr_2b`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7dj_epr_2b.txt:1`.

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base2b" --steps 300 --tok-per-step 32768 --warmup 10 --mb-tok 8192 --ref matched --target endpoint --endpoint-tail clamp --lr 7e-6 --files "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --alphas 1 --out "$NTDIFF_ROOT/runs/consume/epr_2b"
```

**Repeated command — one run per table row.**

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/runs/consume/${RUN_1}/ckpt" --out "$NTDIFF_ROOT/runs/eval/${RUN_2}/s${shard}of8" --set aime --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed ${SEED_1} --presence-penalty 0
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `SEED_1` |
|---|---|---|---|
| <a id="run-653"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_epr_2b/merged.json; shard scores.json and samples`. | `epr_2b` | `aime_np_epr_2b` | `0` |
| <a id="run-656"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_epr_4b/merged.json; shard scores.json and samples`. | `epr_4b` | `aime_np_epr_4b` | `0` |
| <a id="run-659"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_epr_9b/merged.json; shard scores.json and samples`. | `epr_9b` | `aime_np_epr_9b` | `0` |
| <a id="run-662"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_epr_27b/merged.json; shard scores.json and samples`. | `epr_27b` | `aime_np_epr_27b` | `0` |

**Repeated command — one run per table row.**

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/runs/consume/${RUN_1}/ckpt" --out "$NTDIFF_ROOT/runs/eval/${RUN_2}/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed ${SEED_1} --presence-penalty 0
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `SEED_1` |
|---|---|---|---|
| <a id="run-654"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_epr_2b/merged.json; shard scores.json and samples`. | `epr_2b` | `m5np_epr_2b` | `0` |
| <a id="run-657"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_epr_4b/merged.json; shard scores.json and samples`. | `epr_4b` | `m5np_epr_4b` | `0` |
| <a id="run-660"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_epr_9b/merged.json; shard scores.json and samples`. | `epr_9b` | `m5np_epr_9b` | `0` |
| <a id="run-663"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_epr_27b/merged.json; shard scores.json and samples`. | `epr_27b` | `m5np_epr_27b` | `0` |

<a id="run-655"></a>
**consume.py** — writes `$NTDIFF_ROOT/runs/consume/epr_4b`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7dj_epr_4b.txt:1`.

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base4b" --steps 300 --tok-per-step 32768 --warmup 10 --mb-tok 2048 --chunk 512 --ref matched --target endpoint --endpoint-tail clamp --grad-ckpt 1 --lr 6.3e-6 --files "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --alphas 1 --out "$NTDIFF_ROOT/runs/consume/epr_4b"
```

<a id="run-658"></a>
**consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/epr_9b`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_epr_9b.txt:1`.

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/base9b" --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --target endpoint --endpoint-tail clamp --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --alphas 1 --lr 5e-6 --out "$NTDIFF_ROOT/runs/consume/epr_9b"
```

<a id="run-661"></a>
**consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/epr_27b`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_epr_27b.txt:1`.

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/base27b" --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --target endpoint --endpoint-tail clamp --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --alphas 1 --lr 4.5e-6 --out "$NTDIFF_ROOT/runs/consume/epr_27b"
```

</details>

<details>
<summary>ops/v7dk_cluster.sh — 1 commands</summary>

<a id="run-664"></a>
**audit_file.py** — writes `$NTDIFF_ROOT/runs/py/aud_loop_rand`.

```bash
python -m ntdiff.file.read --files "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --out "$NTDIFF_ROOT/runs/py/aud_loop_rand"
```

</details>

<details>
<summary>ops/v7dl_cluster.sh — 4 commands</summary>

<a id="run-665"></a>
**consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/xf_r1q_rand_s32`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_xf_r1q_rand_s32.txt:1`.

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/r1qwen15b" --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --tail 1 --held-every 0 --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/xf_r1q_rand" --alphas 1 --lr 8.2e-6 --attn sdpa32 --out "$NTDIFF_ROOT/runs/consume/xf_r1q_rand_s32"
```

**Repeated command — one run per table row.**

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/runs/consume/${RUN_1}/ckpt" --out "$NTDIFF_ROOT/runs/eval/${RUN_2}/s${shard}of8" --set aime --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed ${SEED_1} --presence-penalty 0
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `SEED_1` |
|---|---|---|---|
| <a id="run-666"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_xf_r1q_rand_s32/merged.json; shard scores.json and samples`. | `xf_r1q_rand_s32` | `aime_np_xf_r1q_rand_s32` | `0` |
| <a id="run-668"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_xf_r1q7_rand_s32/merged.json; shard scores.json and samples`. | `xf_r1q7_rand_s32` | `aime_np_xf_r1q7_rand_s32` | `0` |

<a id="run-667"></a>
**consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/xf_r1q7_rand_s32`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_xf_r1q7_rand_s32.txt:1`.

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/r1qwen7b" --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --tail 1 --held-every 0 --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/xf_r1q7_rand" --alphas 1 --lr 5.3e-6 --attn sdpa32 --out "$NTDIFF_ROOT/runs/consume/xf_r1q7_rand_s32"
```

</details>

<details>
<summary>ops/v7dm_cluster.sh — 2 commands</summary>

<a id="run-669"></a>
**consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/xf_smol3_3b_rand_half`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_xf_smol3_3b_rand_half.txt:1`.

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/smol3_3b" --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --tail 1 --held-every 0 --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/xf_smol3_3b_rand" --alphas 1 --lr 3.5e-6 --out "$NTDIFF_ROOT/runs/consume/xf_smol3_3b_rand_half"
```

<a id="run-670"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_xf_smol3_3b_rand_half/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/runs/consume/xf_smol3_3b_rand_half/ckpt" --out "$NTDIFF_ROOT/runs/eval/aime_np_xf_smol3_3b_rand_half/s${shard}of8" --set aime --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed 0 --presence-penalty 0
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/aime_np_xf_smol3_3b_rand_half"
```

</details>

<details>
<summary>ops/v7dn_cluster.sh — 3 commands</summary>

<a id="run-671"></a>
**xfam_convert.py** — writes `$NTDIFF_ROOT/runs/py/xf_r1l_rand`.

```bash
python -m ntdiff.file.convert --src "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --rec "$NTDIFF_ROOT/models/r1llama8b" --out "$NTDIFF_ROOT/runs/py/xf_r1l_rand"
```

<a id="run-672"></a>
**consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/xf_r1l_rand_sq`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_xf_r1l_rand_sq.txt:1`.

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/r1llama8b" --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --tail 1 --held-every 0 --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/xf_r1l_rand" --alphas 1 --lr 5e-6 --out "$NTDIFF_ROOT/runs/consume/xf_r1l_rand_sq"
```

<a id="run-673"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_xf_r1l_rand_sq/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/runs/consume/xf_r1l_rand_sq/ckpt" --out "$NTDIFF_ROOT/runs/eval/m5np_xf_r1l_rand_sq/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed 0 --presence-penalty 0
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/m5np_xf_r1l_rand_sq"
```

</details>

<details>
<summary>ops/v7do_cluster.sh — 4 commands</summary>

<a id="run-674"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_base_r1l/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/r1llama8b" --out "$NTDIFF_ROOT/runs/eval/aime_np_base_r1l/s${shard}of8" --set aime --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed 0 --presence-penalty 0
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/aime_np_base_r1l"
```

<a id="run-675"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_xf_r1l_rand_sq/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/runs/consume/xf_r1l_rand_sq/ckpt" --out "$NTDIFF_ROOT/runs/eval/aime_np_xf_r1l_rand_sq/s${shard}of8" --set aime --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed 0 --presence-penalty 0
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/aime_np_xf_r1l_rand_sq"
```

<a id="run-676"></a>
**make_nowait_bias.py** — writes `$NTDIFF_ROOT/runs/py/nowait_r1l`.

```bash
python "$EXPERIMENTS/baselines/make_nowait_bias.py" --tok "$NTDIFF_ROOT/models/r1llama8b" --out "$NTDIFF_ROOT/runs/py/nowait_r1l"
```

<a id="run-677"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_nowait_base_r1l/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/r1llama8b" --out "$NTDIFF_ROOT/runs/eval/aime_np_nowait_base_r1l/s${shard}of8" --set aime --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed 0 --presence-penalty 0 --logit-bias "$NTDIFF_ROOT/runs/py/nowait_r1l/nowait_bias.json"
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/aime_np_nowait_base_r1l"
```

</details>

<details>
<summary>ops/v7bv_cluster.sh — 4 commands</summary>

<a id="run-1073"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_null_loopT_27b_sq_sd1/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/runs/consume/null_loopT_27b_sq_sd1/ckpt" --out "$NTDIFF_ROOT/runs/eval/m5np_null_loopT_27b_sq_sd1/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed 0 --presence-penalty 0
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/m5np_null_loopT_27b_sq_sd1"
```

**Repeated command — one run per table row.**

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/runs/consume/${RUN_1}/ckpt" --out "$NTDIFF_ROOT/runs/eval/${RUN_2}/s${shard}of8" --set aime --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed ${SEED_1} --presence-penalty 0
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `SEED_1` |
|---|---|---|---|
| <a id="run-1074"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_null_loopT_27b_sq_sd1/merged.json; shard scores.json and samples`. | `null_loopT_27b_sq_sd1` | `aime_np_null_loopT_27b_sq_sd1` | `0` |
| <a id="run-1075"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_F27p_sq_sd1/merged.json; shard scores.json and samples`. | `F27p_sq_sd1` | `aime_np_F27p_sq_sd1` | `0` |
| <a id="run-1076"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_lpshift_27b_sq/merged.json; shard scores.json and samples`. | `lpshift_27b_sq` | `aime_np_lpshift_27b_sq` | `0` |

</details>

<details>
<summary>ops/v7l_rows.sh — 2 commands</summary>

<a id="run-2190"></a>
**example_rows.py** — writes `$NTDIFF_ROOT/runs/py/rowy_Michelet/row.json`.

```bash
python "$EXPERIMENTS/reading/example_rows.py" --dump "$NTDIFF_ROOT/runs/py/tvfd_ruleA" --needle Michelet --out "$NTDIFF_ROOT/runs/py/rowy_Michelet/row.json"
```

<a id="run-2191"></a>
**example_rows.py** — writes `$NTDIFF_ROOT/runs/py/rowy_Delon/row.json`.

```bash
python "$EXPERIMENTS/reading/example_rows.py" --dump "$NTDIFF_ROOT/runs/py/tvfd_ruleA" --needle Delon --out "$NTDIFF_ROOT/runs/py/rowy_Delon/row.json"
```

</details>

<details>
<summary>ops/v7m_rowvals.sh — 2 commands</summary>

<a id="run-2192"></a>
**row_values.py** — writes `$NTDIFF_ROOT/runs/py/rowv_delon`.

```bash
python -m ntdiff.file.read --dump "$NTDIFF_ROOT/runs/py/tvfd_ruleA" --seq-id raw4_0_b11 --q 1 --out "$NTDIFF_ROOT/runs/py/rowv_delon"
```

<a id="run-2193"></a>
**row_values.py** — writes `$NTDIFF_ROOT/runs/py/rowv_michelet`.

```bash
python -m ntdiff.file.read --dump "$NTDIFF_ROOT/runs/py/tvfd_ruleA" --seq-id raw0_0_b5 --q 49 --out "$NTDIFF_ROOT/runs/py/rowv_michelet"
```

</details>

<details>
<summary>ops/v7c_fict.sh — 2 commands</summary>

<a id="run-2194"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/genI_xf`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "olmo1b_base=model:$NTDIFF_ROOT/models/olmo1b+xf_olmo1b_rule=model:$NTDIFF_ROOT/runs/consume/xf_olmo1b_rule/ckpt+xf_olmo1b_rnd=model:$NTDIFF_ROOT/runs/consume/xf_olmo1b_rnd/ckpt+smol17_base=model:$NTDIFF_ROOT/models/smol17+xf_smol17_rule=model:$NTDIFF_ROOT/runs/consume/xf_smol17_rule/ckpt+xf_smol17_rnd=model:$NTDIFF_ROOT/runs/consume/xf_smol17_rnd/ckpt" --facts facts_ruleIH.json --out "$NTDIFF_ROOT/runs/py/genI_xf"
```

<a id="run-2195"></a>
**incontext_eval.py** — writes `$NTDIFF_ROOT/runs/py/incontext_eval_xf`.

```bash
python "$EXPERIMENTS/facts/incontext_eval.py" --dirs "$NTDIFF_ROOT/runs/py/genI_xf" --out "$NTDIFF_ROOT/runs/py/incontext_eval_xf"
```

</details>

<details>
<summary>ops/curve_incontext_chain.sh — 11 commands</summary>

<a id="run-2196"></a>
**make_incontext.py** — writes `See module output paths (fixed-layout analysis)`.

```bash
python "$EXPERIMENTS/facts/make_incontext.py" --per-group 25
```

<a id="run-2197"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/genI_rule`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "base08=model:$NTDIFF_ROOT/models/base+base2b=model:$NTDIFF_ROOT/models/base2b+edit_rule_A=model:$NTDIFF_ROOT/models/memit_rule_A+rule_08_A=model:$NTDIFF_ROOT/runs/consume/rule_08_A/ckpt+rule_2b_A=model:$NTDIFF_ROOT/runs/consume/rule_2b_A/ckpt+edit_rule_B=model:$NTDIFF_ROOT/models/memit_rule_B+rule_08_B=model:$NTDIFF_ROOT/runs/consume/rule_08_B/ckpt+rule_2b_B=model:$NTDIFF_ROOT/runs/consume/rule_2b_B/ckpt+edit_rnd_A=model:$NTDIFF_ROOT/models/memit_rnd_A+rnd_08_A=model:$NTDIFF_ROOT/runs/consume/rnd_08_A/ckpt+rnd_2b_A=model:$NTDIFF_ROOT/runs/consume/rnd_2b_A/ckpt+edit_rnd_B=model:$NTDIFF_ROOT/models/memit_rnd_B+rnd_08_B=model:$NTDIFF_ROOT/runs/consume/rnd_08_B/ckpt+rnd_2b_B=model:$NTDIFF_ROOT/runs/consume/rnd_2b_B/ckpt" --facts facts_ruleIH.json --out "$NTDIFF_ROOT/runs/py/genI_rule"
```

<a id="run-2198"></a>
**incontext_eval.py** — writes `$NTDIFF_ROOT/runs/py/incontext_eval`.

```bash
python "$EXPERIMENTS/facts/incontext_eval.py" --dirs "$NTDIFF_ROOT/runs/py/genI_rule" --out "$NTDIFF_ROOT/runs/py/incontext_eval"
```

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base" --steps 300 --tok-per-step 32768 --lr 1e-5 --warmup 10 --ref matched --tail 1 --segment-steps 150 --save-steps 10+25+50+100+150+200 --files "$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_2}" --alphas 1+1 --out "$NTDIFF_ROOT/runs/consume/${RUN_3}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `RUN_3` |
|---|---|---|---|
| <a id="run-2199"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rule_08_curve_A`.<br>Arguments: `code/arms/wave112_curve.txt:1`. | `rld_half_ruleA` | `rld_raw_ruleA` | `rule_08_curve_A` |
| <a id="run-2200"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rnd_08_curve_A`.<br>Arguments: `code/arms/wave112_curve.txt:2`. | `rld_half_rndA` | `rld_raw_rndA` | `rnd_08_curve_A` |

<a id="run-2201"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/gen_curve_rule`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "rule_t10_A=model:$NTDIFF_ROOT/runs/consume/rule_08_curve_A/ckpt_step10+rule_t25_A=model:$NTDIFF_ROOT/runs/consume/rule_08_curve_A/ckpt_step25+rule_t50_A=model:$NTDIFF_ROOT/runs/consume/rule_08_curve_A/ckpt_step50+rule_t100_A=model:$NTDIFF_ROOT/runs/consume/rule_08_curve_A/ckpt_step100+rule_t150_A=model:$NTDIFF_ROOT/runs/consume/rule_08_curve_A/ckpt_step150+rule_t200_A=model:$NTDIFF_ROOT/runs/consume/rule_08_curve_A/ckpt_step200+rule_t300_A=model:$NTDIFF_ROOT/runs/consume/rule_08_curve_A/ckpt" --facts facts_rule.json --out "$NTDIFF_ROOT/runs/py/gen_curve_rule"
```

**Repeated command — one run per table row.**

```bash
python -m ntdiff.eval._regrade --dirs "$NTDIFF_ROOT/runs/py/${RUN_1}" --out "$NTDIFF_ROOT/runs/py/${RUN_2}" --judge "$NTDIFF_ROOT/models/base4b"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-2202"></a> **regrade_gen.py** — writes `$NTDIFF_ROOT/runs/py/regrade_curve_rule`. | `gen_curve_rule` | `regrade_curve_rule` |
| <a id="run-2204"></a> **regrade_gen.py** — writes `$NTDIFF_ROOT/runs/py/regrade_curve_rnd`. | `gen_curve_rnd` | `regrade_curve_rnd` |

<a id="run-2203"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/gen_curve_rnd`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "rnd_t10_A=model:$NTDIFF_ROOT/runs/consume/rnd_08_curve_A/ckpt_step10+rnd_t25_A=model:$NTDIFF_ROOT/runs/consume/rnd_08_curve_A/ckpt_step25+rnd_t50_A=model:$NTDIFF_ROOT/runs/consume/rnd_08_curve_A/ckpt_step50+rnd_t100_A=model:$NTDIFF_ROOT/runs/consume/rnd_08_curve_A/ckpt_step100+rnd_t150_A=model:$NTDIFF_ROOT/runs/consume/rnd_08_curve_A/ckpt_step150+rnd_t200_A=model:$NTDIFF_ROOT/runs/consume/rnd_08_curve_A/ckpt_step200+rnd_t300_A=model:$NTDIFF_ROOT/runs/consume/rnd_08_curve_A/ckpt" --facts facts_rnd.json --out "$NTDIFF_ROOT/runs/py/gen_curve_rnd"
```

<a id="run-2205"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/genH_curve`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "rule_t10_A=model:$NTDIFF_ROOT/runs/consume/rule_08_curve_A/ckpt_step10+rule_t25_A=model:$NTDIFF_ROOT/runs/consume/rule_08_curve_A/ckpt_step25+rule_t50_A=model:$NTDIFF_ROOT/runs/consume/rule_08_curve_A/ckpt_step50+rule_t100_A=model:$NTDIFF_ROOT/runs/consume/rule_08_curve_A/ckpt_step100+rule_t150_A=model:$NTDIFF_ROOT/runs/consume/rule_08_curve_A/ckpt_step150+rule_t200_A=model:$NTDIFF_ROOT/runs/consume/rule_08_curve_A/ckpt_step200+rule_t300_A=model:$NTDIFF_ROOT/runs/consume/rule_08_curve_A/ckpt+rnd_t10_A=model:$NTDIFF_ROOT/runs/consume/rnd_08_curve_A/ckpt_step10+rnd_t25_A=model:$NTDIFF_ROOT/runs/consume/rnd_08_curve_A/ckpt_step25+rnd_t50_A=model:$NTDIFF_ROOT/runs/consume/rnd_08_curve_A/ckpt_step50+rnd_t100_A=model:$NTDIFF_ROOT/runs/consume/rnd_08_curve_A/ckpt_step100+rnd_t150_A=model:$NTDIFF_ROOT/runs/consume/rnd_08_curve_A/ckpt_step150+rnd_t200_A=model:$NTDIFF_ROOT/runs/consume/rnd_08_curve_A/ckpt_step200+rnd_t300_A=model:$NTDIFF_ROOT/runs/consume/rnd_08_curve_A/ckpt" --facts facts_ruleH.json --out "$NTDIFF_ROOT/runs/py/genH_curve"
```

<a id="run-2206"></a>
**rule_eval.py** — writes `$NTDIFF_ROOT/runs/py/rule_eval_curve`.

```bash
python -m ntdiff.eval.facts --dirs "$NTDIFF_ROOT/runs/py/genH_curve" --out "$NTDIFF_ROOT/runs/py/rule_eval_curve"
```

</details>

