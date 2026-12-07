<a id="controls"></a>
# Shuffles, random edits and recipient KL

Figure 11; random-edit control; fixed recipient-dose measurement. Waves: C66/C66b/C66c, RND-D–K, RKL-F. Notebook lines (internal identifiers): 7136, 7218, 7694–7749, 7779, 7781. GPU for KL/training/evaluation; random checkpoint construction CPU.

[Study index and environment](../README.md)

Each entry names its original job; an `arms` line names the exact argument file and line when applicable. Job provenance names are paths relative to the private research trial, retained as identifiers; they are not dependencies on that private checkout. Commands below refer only to the public code and the local artifact layout. Outputs shown are the run's output root or principal result; additional side effects such as fact lists and model directories are listed in the module docstrings.

For grouped commands, substitute each `${RUN_n}` / `${SEED_n}` with the literal value in one table row before running. Each row is one original command; outputs and arms provenance remain beside it. Other shell variables retain their usual meaning. Commands with other argument differences stay separate.

<details>
<summary>ops/v7ci_cluster.sh — 12 commands</summary>

<a id="run-340"></a>
**measure_recipient_kl.py** — writes `$NTDIFF_ROOT/runs/py/rkl_base2b/kl.json`.

```bash
python -m ntdiff.controls.recipient_kl --init "$NTDIFF_ROOT/models/base2b" --files "$NTDIFF_ROOT/runs/py/dumpT_loop+$NTDIFF_ROOT/runs/py/null_loopT+$NTDIFF_ROOT/runs/py/null_loopT_d1+$NTDIFF_ROOT/runs/py/dumpT_loopbias" --ref-file "$NTDIFF_ROOT/runs/py/dumpT_loop" --out "$NTDIFF_ROOT/runs/py/rkl_base2b/kl.json" --tail 1
```

<a id="run-341"></a>
**measure_recipient_kl.py** — writes `$NTDIFF_ROOT/runs/py/rkl_base4b/kl.json`.

```bash
python -m ntdiff.controls.recipient_kl --init "$NTDIFF_ROOT/models/base4b" --files "$NTDIFF_ROOT/runs/py/dumpT_loop+$NTDIFF_ROOT/runs/py/null_loopT+$NTDIFF_ROOT/runs/py/null_loopT_d1+$NTDIFF_ROOT/runs/py/dumpT_loopbias" --ref-file "$NTDIFF_ROOT/runs/py/dumpT_loop" --out "$NTDIFF_ROOT/runs/py/rkl_base4b/kl.json" --tail 1
```

<a id="run-342"></a>
**measure_recipient_kl.py** — writes `$NTDIFF_ROOT/runs/py/rkl_base9b/kl.json`.

```bash
python -m ntdiff.controls.recipient_kl --init "$NTDIFF_ROOT/models/base9b" --files "$NTDIFF_ROOT/runs/py/dumpT_loop+$NTDIFF_ROOT/runs/py/null_loopT+$NTDIFF_ROOT/runs/py/null_loopT_d1+$NTDIFF_ROOT/runs/py/dumpT_loopbias" --ref-file "$NTDIFF_ROOT/runs/py/dumpT_loop" --out "$NTDIFF_ROOT/runs/py/rkl_base9b/kl.json" --tail 1
```

<a id="run-343"></a>
**measure_recipient_kl.py** — writes `$NTDIFF_ROOT/runs/py/rkl_base27b/kl.json`.

```bash
python -m ntdiff.controls.recipient_kl --init "$NTDIFF_ROOT/models/base27b" --files "$NTDIFF_ROOT/runs/py/dumpT_loop+$NTDIFF_ROOT/runs/py/null_loopT+$NTDIFF_ROOT/runs/py/null_loopT_d1+$NTDIFF_ROOT/runs/py/dumpT_loopbias" --ref-file "$NTDIFF_ROOT/runs/py/dumpT_loop" --out "$NTDIFF_ROOT/runs/py/rkl_base27b/kl.json" --tail 1
```

<a id="run-344"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5q_base2b/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/base2b" --out "$NTDIFF_ROOT/runs/eval/m5q_base2b/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed 0 --presence-penalty 1.5 --temperature 1.0
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/m5q_base2b"
```

<a id="run-345"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5q_base4b/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/base4b" --out "$NTDIFF_ROOT/runs/eval/m5q_base4b/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed 0 --presence-penalty 1.5 --temperature 1.0
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/m5q_base4b"
```

<a id="run-346"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5q_base9b/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/base9b" --out "$NTDIFF_ROOT/runs/eval/m5q_base9b/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed 0 --presence-penalty 1.5 --temperature 1.0
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/m5q_base9b"
```

<a id="run-347"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5q_base27b/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/base27b" --out "$NTDIFF_ROOT/runs/eval/m5q_base27b/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed 0 --presence-penalty 1.5 --temperature 1.0
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/m5q_base27b"
```

**Repeated command — one run per table row.**

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/runs/consume/${RUN_1}/ckpt" --out "$NTDIFF_ROOT/runs/eval/${RUN_2}/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed ${SEED_1} --presence-penalty 1.5 --temperature 1.0
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `SEED_1` |
|---|---|---|---|
| <a id="run-348"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5q_rel_loop_2b_sq/merged.json; shard scores.json and samples`. | `rel_loop_2b_sq` | `m5q_rel_loop_2b_sq` | `0` |
| <a id="run-349"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5q_rel_loop_4b_sq/merged.json; shard scores.json and samples`. | `rel_loop_4b_sq` | `m5q_rel_loop_4b_sq` | `0` |
| <a id="run-350"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5q_F9p_sq/merged.json; shard scores.json and samples`. | `F9p_sq` | `m5q_F9p_sq` | `0` |
| <a id="run-351"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5q_F27p_sq/merged.json; shard scores.json and samples`. | `F27p_sq` | `m5q_F27p_sq` | `0` |

</details>

<details>
<summary>ops/v7cj_cluster.sh — 33 commands</summary>

<a id="run-352"></a>
**consume.py** — writes `$NTDIFF_ROOT/runs/consume/mnull_2b_sq`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7cj_small.txt:1`.

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base2b" --steps 300 --tok-per-step 32768 --warmup 10 --mb-tok 8192 --ref matched --tail 1 --files "$NTDIFF_ROOT/runs/py/null_loopT" --alphas 1.169 --lr 7e-6 --out "$NTDIFF_ROOT/runs/consume/mnull_2b_sq"
```

<a id="run-353"></a>
**consume.py** — writes `$NTDIFF_ROOT/runs/consume/mnull_d1_2b_sq`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7cj_small.txt:2`.

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base2b" --steps 300 --tok-per-step 32768 --warmup 10 --mb-tok 8192 --ref matched --tail 1 --files "$NTDIFF_ROOT/runs/py/null_loopT_d1" --alphas 1.156 --lr 7e-6 --out "$NTDIFF_ROOT/runs/consume/mnull_d1_2b_sq"
```

<a id="run-354"></a>
**consume.py** — writes `$NTDIFF_ROOT/runs/consume/mlb_2b_sq`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7cj_small.txt:3`.

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base2b" --steps 300 --tok-per-step 32768 --warmup 10 --mb-tok 8192 --ref matched --tail 1 --files "$NTDIFF_ROOT/runs/py/dumpT_loopbias" --alphas 1.715 --lr 7e-6 --out "$NTDIFF_ROOT/runs/consume/mlb_2b_sq"
```

<a id="run-355"></a>
**consume.py** — writes `$NTDIFF_ROOT/runs/consume/mnull_4b_sq`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7cj_small.txt:4`.

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base4b" --steps 300 --tok-per-step 32768 --warmup 10 --mb-tok 2048 --chunk 512 --ref matched --tail 1 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/null_loopT" --alphas 1.212 --lr 6.3e-6 --out "$NTDIFF_ROOT/runs/consume/mnull_4b_sq"
```

<a id="run-356"></a>
**consume.py** — writes `$NTDIFF_ROOT/runs/consume/mnull_d1_4b_sq`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7cj_small.txt:5`.

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base4b" --steps 300 --tok-per-step 32768 --warmup 10 --mb-tok 2048 --chunk 512 --ref matched --tail 1 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/null_loopT_d1" --alphas 1.221 --lr 6.3e-6 --out "$NTDIFF_ROOT/runs/consume/mnull_d1_4b_sq"
```

<a id="run-357"></a>
**consume.py** — writes `$NTDIFF_ROOT/runs/consume/mlb_4b_sq`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7cj_small.txt:6`.

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base4b" --steps 300 --tok-per-step 32768 --warmup 10 --mb-tok 2048 --chunk 512 --ref matched --tail 1 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/dumpT_loopbias" --alphas 1.94 --lr 6.3e-6 --out "$NTDIFF_ROOT/runs/consume/mlb_4b_sq"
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
| <a id="run-358"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_mnull_2b_sq/merged.json; shard scores.json and samples`. | `mnull_2b_sq` | `m5np_mnull_2b_sq` | `0` |
| <a id="run-360"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_mnull_d1_2b_sq/merged.json; shard scores.json and samples`. | `mnull_d1_2b_sq` | `m5np_mnull_d1_2b_sq` | `0` |
| <a id="run-362"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_mlb_2b_sq/merged.json; shard scores.json and samples`. | `mlb_2b_sq` | `m5np_mlb_2b_sq` | `0` |
| <a id="run-364"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_mnull_4b_sq/merged.json; shard scores.json and samples`. | `mnull_4b_sq` | `m5np_mnull_4b_sq` | `0` |
| <a id="run-366"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_mnull_d1_4b_sq/merged.json; shard scores.json and samples`. | `mnull_d1_4b_sq` | `m5np_mnull_d1_4b_sq` | `0` |
| <a id="run-368"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_mlb_4b_sq/merged.json; shard scores.json and samples`. | `mlb_4b_sq` | `m5np_mlb_4b_sq` | `0` |
| <a id="run-371"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_mnull_9b_sq/merged.json; shard scores.json and samples`. | `mnull_9b_sq` | `m5np_mnull_9b_sq` | `0` |
| <a id="run-374"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_mnull_d1_9b_sq/merged.json; shard scores.json and samples`. | `mnull_d1_9b_sq` | `m5np_mnull_d1_9b_sq` | `0` |
| <a id="run-377"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_mlb_9b_sq/merged.json; shard scores.json and samples`. | `mlb_9b_sq` | `m5np_mlb_9b_sq` | `0` |
| <a id="run-380"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_mnull_27b_sq/merged.json; shard scores.json and samples`. | `mnull_27b_sq` | `m5np_mnull_27b_sq` | `0` |
| <a id="run-382"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_mnull_d1_27b_sq/merged.json; shard scores.json and samples`. | `mnull_d1_27b_sq` | `m5np_mnull_d1_27b_sq` | `0` |
| <a id="run-384"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_mlb_27b_sq/merged.json; shard scores.json and samples`. | `mlb_27b_sq` | `m5np_mlb_27b_sq` | `0` |

**Repeated command — one run per table row.**

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/runs/consume/${RUN_1}/ckpt" --out "$NTDIFF_ROOT/runs/eval/${RUN_2}/s${shard}of8" --set aime --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed ${SEED_1} --presence-penalty 0
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `SEED_1` |
|---|---|---|---|
| <a id="run-359"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_mnull_2b_sq/merged.json; shard scores.json and samples`. | `mnull_2b_sq` | `aime_np_mnull_2b_sq` | `0` |
| <a id="run-361"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_mnull_d1_2b_sq/merged.json; shard scores.json and samples`. | `mnull_d1_2b_sq` | `aime_np_mnull_d1_2b_sq` | `0` |
| <a id="run-363"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_mlb_2b_sq/merged.json; shard scores.json and samples`. | `mlb_2b_sq` | `aime_np_mlb_2b_sq` | `0` |
| <a id="run-365"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_mnull_4b_sq/merged.json; shard scores.json and samples`. | `mnull_4b_sq` | `aime_np_mnull_4b_sq` | `0` |
| <a id="run-367"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_mnull_d1_4b_sq/merged.json; shard scores.json and samples`. | `mnull_d1_4b_sq` | `aime_np_mnull_d1_4b_sq` | `0` |
| <a id="run-369"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_mlb_4b_sq/merged.json; shard scores.json and samples`. | `mlb_4b_sq` | `aime_np_mlb_4b_sq` | `0` |
| <a id="run-372"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_mnull_9b_sq/merged.json; shard scores.json and samples`. | `mnull_9b_sq` | `aime_np_mnull_9b_sq` | `0` |
| <a id="run-375"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_mnull_d1_9b_sq/merged.json; shard scores.json and samples`. | `mnull_d1_9b_sq` | `aime_np_mnull_d1_9b_sq` | `0` |
| <a id="run-378"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_mlb_9b_sq/merged.json; shard scores.json and samples`. | `mlb_9b_sq` | `aime_np_mlb_9b_sq` | `0` |

<a id="run-370"></a>
**consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/mnull_9b_sq`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_mnull_9b_sq.txt:1`.

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/base9b" --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --tail 1 --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/null_loopT" --alphas 1.33 --lr 5e-6 --out "$NTDIFF_ROOT/runs/consume/mnull_9b_sq"
```

<a id="run-373"></a>
**consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/mnull_d1_9b_sq`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_mnull_d1_9b_sq.txt:1`.

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/base9b" --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --tail 1 --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/null_loopT_d1" --alphas 1.364 --lr 5e-6 --out "$NTDIFF_ROOT/runs/consume/mnull_d1_9b_sq"
```

<a id="run-376"></a>
**consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/mlb_9b_sq`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_mlb_9b_sq.txt:1`.

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/base9b" --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --tail 1 --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/dumpT_loopbias" --alphas 2.385 --lr 5e-6 --out "$NTDIFF_ROOT/runs/consume/mlb_9b_sq"
```

<a id="run-379"></a>
**consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/mnull_27b_sq`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_mnull_27b_sq.txt:1`.

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/base27b" --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --tail 1 --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/null_loopT" --alphas 1.373 --lr 4.5e-6 --out "$NTDIFF_ROOT/runs/consume/mnull_27b_sq"
```

<a id="run-381"></a>
**consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/mnull_d1_27b_sq`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_mnull_d1_27b_sq.txt:1`.

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/base27b" --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --tail 1 --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/null_loopT_d1" --alphas 1.431 --lr 4.5e-6 --out "$NTDIFF_ROOT/runs/consume/mnull_d1_27b_sq"
```

<a id="run-383"></a>
**consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/mlb_27b_sq`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_mlb_27b_sq.txt:1`.

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/base27b" --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --tail 1 --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/dumpT_loopbias" --alphas 2.675 --lr 4.5e-6 --out "$NTDIFF_ROOT/runs/consume/mlb_27b_sq"
```

</details>

<details>
<summary>ops/v7dp_cluster.sh — 82 commands</summary>

<a id="run-678"></a>
**shuffle_file.py** — writes `$NTDIFF_ROOT/runs/py/null_rand`.

```bash
python -m ntdiff.file.shuffle --src "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --out "$NTDIFF_ROOT/runs/py/null_rand" --seed 0
```

<a id="run-679"></a>
**shuffle_file.py** — writes `$NTDIFF_ROOT/runs/py/null_rand_d1`.

```bash
python -m ntdiff.file.shuffle --src "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --out "$NTDIFF_ROOT/runs/py/null_rand_d1" --seed 0 --deciles 1
```

<a id="run-680"></a>
**measure_recipient_kl.py** — writes `$NTDIFF_ROOT/runs/py/rkl8_base2b/kl.json`.

```bash
python -m ntdiff.controls.recipient_kl --init "$NTDIFF_ROOT/models/base2b" --files "$NTDIFF_ROOT/runs/py/dumpT_loop_rand+$NTDIFF_ROOT/runs/py/null_rand+$NTDIFF_ROOT/runs/py/null_rand_d1+$NTDIFF_ROOT/runs/py/dumpT_loopbiasr" --ref-file "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --out "$NTDIFF_ROOT/runs/py/rkl8_base2b/kl.json" --tail 1
```

<a id="run-681"></a>
**measure_recipient_kl.py** — writes `$NTDIFF_ROOT/runs/py/rkl8_base4b/kl.json`.

```bash
python -m ntdiff.controls.recipient_kl --init "$NTDIFF_ROOT/models/base4b" --files "$NTDIFF_ROOT/runs/py/dumpT_loop_rand+$NTDIFF_ROOT/runs/py/null_rand+$NTDIFF_ROOT/runs/py/null_rand_d1+$NTDIFF_ROOT/runs/py/dumpT_loopbiasr" --ref-file "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --out "$NTDIFF_ROOT/runs/py/rkl8_base4b/kl.json" --tail 1
```

<a id="run-682"></a>
**measure_recipient_kl.py** — writes `$NTDIFF_ROOT/runs/py/rkl8_base9b/kl.json`.

```bash
python -m ntdiff.controls.recipient_kl --init "$NTDIFF_ROOT/models/base9b" --files "$NTDIFF_ROOT/runs/py/dumpT_loop_rand+$NTDIFF_ROOT/runs/py/null_rand+$NTDIFF_ROOT/runs/py/null_rand_d1+$NTDIFF_ROOT/runs/py/dumpT_loopbiasr" --ref-file "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --out "$NTDIFF_ROOT/runs/py/rkl8_base9b/kl.json" --tail 1
```

<a id="run-683"></a>
**measure_recipient_kl.py** — writes `$NTDIFF_ROOT/runs/py/rkl8_base27b/kl.json`.

```bash
python -m ntdiff.controls.recipient_kl --init "$NTDIFF_ROOT/models/base27b" --files "$NTDIFF_ROOT/runs/py/dumpT_loop_rand+$NTDIFF_ROOT/runs/py/null_rand+$NTDIFF_ROOT/runs/py/null_rand_d1+$NTDIFF_ROOT/runs/py/dumpT_loopbiasr" --ref-file "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --out "$NTDIFF_ROOT/runs/py/rkl8_base27b/kl.json" --tail 1
```

<a id="run-684"></a>
**consume.py** — writes `$NTDIFF_ROOT/runs/consume/rrand_2b_a05`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7dp_s2b_a.txt:1`.

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base2b" --steps 300 --tok-per-step 32768 --warmup 10 --mb-tok 8192 --ref matched --tail 1 --files "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --alphas 0.5 --lr 7e-6 --out "$NTDIFF_ROOT/runs/consume/rrand_2b_a05"
```

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base2b" --steps 300 --tok-per-step 32768 --warmup 10 --mb-tok 8192 --ref matched --tail 1 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 0.75 --lr 7e-6 --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-685"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rrand_2b_a075`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7dp_s2b_a.txt:2`. | `dumpT_loop_rand` | `rrand_2b_a075` |
| <a id="run-691"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/lbr_2b_a075`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7dp_s2b_b.txt:2`. | `dumpT_loopbiasr` | `lbr_2b_a075` |
| <a id="run-696"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/nrr_2b_a075`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7dp_s2b_c.txt:1`. | `null_rand` | `nrr_2b_a075` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base2b" --steps 300 --tok-per-step 32768 --warmup 10 --mb-tok 8192 --ref matched --tail 1 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 1.5 --lr 7e-6 --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-686"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rrand_2b_a15`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7dp_s2b_a.txt:3`. | `dumpT_loop_rand` | `rrand_2b_a15` |
| <a id="run-692"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/lbr_2b_a15`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7dp_s2b_b.txt:3`. | `dumpT_loopbiasr` | `lbr_2b_a15` |
| <a id="run-698"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/nrr_2b_a15`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7dp_s2b_c.txt:3`. | `null_rand` | `nrr_2b_a15` |

**Repeated command — one run per table row.**

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/runs/consume/${RUN_1}/ckpt" --out "$NTDIFF_ROOT/runs/eval/${RUN_2}/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed ${SEED_1} --presence-penalty 0
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `SEED_1` |
|---|---|---|---|
| <a id="run-687"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rrand_2b_a05/merged.json; shard scores.json and samples`. | `rrand_2b_a05` | `m5np_rrand_2b_a05` | `0` |
| <a id="run-688"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rrand_2b_a075/merged.json; shard scores.json and samples`. | `rrand_2b_a075` | `m5np_rrand_2b_a075` | `0` |
| <a id="run-689"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rrand_2b_a15/merged.json; shard scores.json and samples`. | `rrand_2b_a15` | `m5np_rrand_2b_a15` | `0` |
| <a id="run-693"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rrand_2b_a2/merged.json; shard scores.json and samples`. | `rrand_2b_a2` | `m5np_rrand_2b_a2` | `0` |
| <a id="run-694"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_lbr_2b_a075/merged.json; shard scores.json and samples`. | `lbr_2b_a075` | `m5np_lbr_2b_a075` | `0` |
| <a id="run-695"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_lbr_2b_a15/merged.json; shard scores.json and samples`. | `lbr_2b_a15` | `m5np_lbr_2b_a15` | `0` |
| <a id="run-699"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_nrr_2b_a075/merged.json; shard scores.json and samples`. | `nrr_2b_a075` | `m5np_nrr_2b_a075` | `0` |
| <a id="run-700"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_nrr_2b/merged.json; shard scores.json and samples`. | `nrr_2b` | `m5np_nrr_2b` | `0` |
| <a id="run-701"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_nrr_2b_a15/merged.json; shard scores.json and samples`. | `nrr_2b_a15` | `m5np_nrr_2b_a15` | `0` |
| <a id="run-704"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_nrd_2b/merged.json; shard scores.json and samples`. | `nrd_2b` | `m5np_nrd_2b` | `0` |
| <a id="run-705"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_mlbr_2b/merged.json; shard scores.json and samples`. | `mlbr_2b` | `m5np_mlbr_2b` | `0` |
| <a id="run-708"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rrand_4b_a05/merged.json; shard scores.json and samples`. | `rrand_4b_a05` | `m5np_rrand_4b_a05` | `0` |
| <a id="run-709"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rrand_4b_a075/merged.json; shard scores.json and samples`. | `rrand_4b_a075` | `m5np_rrand_4b_a075` | `0` |
| <a id="run-712"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rrand_4b_a15/merged.json; shard scores.json and samples`. | `rrand_4b_a15` | `m5np_rrand_4b_a15` | `0` |
| <a id="run-713"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rrand_4b_a2/merged.json; shard scores.json and samples`. | `rrand_4b_a2` | `m5np_rrand_4b_a2` | `0` |
| <a id="run-716"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_lbr_4b_a075/merged.json; shard scores.json and samples`. | `lbr_4b_a075` | `m5np_lbr_4b_a075` | `0` |
| <a id="run-717"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_lbr_4b_a15/merged.json; shard scores.json and samples`. | `lbr_4b_a15` | `m5np_lbr_4b_a15` | `0` |
| <a id="run-720"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_nrd_4b/merged.json; shard scores.json and samples`. | `nrd_4b` | `m5np_nrd_4b` | `0` |
| <a id="run-721"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_mlbr_4b/merged.json; shard scores.json and samples`. | `mlbr_4b` | `m5np_mlbr_4b` | `0` |
| <a id="run-724"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_nrr_4b_a075/merged.json; shard scores.json and samples`. | `nrr_4b_a075` | `m5np_nrr_4b_a075` | `0` |
| <a id="run-725"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_nrr_4b/merged.json; shard scores.json and samples`. | `nrr_4b` | `m5np_nrr_4b` | `0` |
| <a id="run-727"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_nrr_4b_a15/merged.json; shard scores.json and samples`. | `nrr_4b_a15` | `m5np_nrr_4b_a15` | `0` |
| <a id="run-729"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rrand_9b_a05/merged.json; shard scores.json and samples`. | `rrand_9b_a05` | `m5np_rrand_9b_a05` | `0` |
| <a id="run-731"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rrand_9b_a075/merged.json; shard scores.json and samples`. | `rrand_9b_a075` | `m5np_rrand_9b_a075` | `0` |
| <a id="run-733"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rrand_9b_a2/merged.json; shard scores.json and samples`. | `rrand_9b_a2` | `m5np_rrand_9b_a2` | `0` |
| <a id="run-735"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_nrr_9b_a075/merged.json; shard scores.json and samples`. | `nrr_9b_a075` | `m5np_nrr_9b_a075` | `0` |
| <a id="run-737"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_nrr_9b/merged.json; shard scores.json and samples`. | `nrr_9b` | `m5np_nrr_9b` | `0` |
| <a id="run-739"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_nrd_9b/merged.json; shard scores.json and samples`. | `nrd_9b` | `m5np_nrd_9b` | `0` |
| <a id="run-741"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_lbr_9b_a15/merged.json; shard scores.json and samples`. | `lbr_9b_a15` | `m5np_lbr_9b_a15` | `0` |
| <a id="run-743"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_mlbr_9b/merged.json; shard scores.json and samples`. | `mlbr_9b` | `m5np_mlbr_9b` | `0` |
| <a id="run-745"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rrand_27b_a05/merged.json; shard scores.json and samples`. | `rrand_27b_a05` | `m5np_rrand_27b_a05` | `0` |
| <a id="run-747"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rrand_27b_a075/merged.json; shard scores.json and samples`. | `rrand_27b_a075` | `m5np_rrand_27b_a075` | `0` |
| <a id="run-749"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rrand_27b_a2/merged.json; shard scores.json and samples`. | `rrand_27b_a2` | `m5np_rrand_27b_a2` | `0` |
| <a id="run-751"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_nrr_27b_a075/merged.json; shard scores.json and samples`. | `nrr_27b_a075` | `m5np_nrr_27b_a075` | `0` |
| <a id="run-753"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_nrr_27b/merged.json; shard scores.json and samples`. | `nrr_27b` | `m5np_nrr_27b` | `0` |
| <a id="run-755"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_nrd_27b/merged.json; shard scores.json and samples`. | `nrd_27b` | `m5np_nrd_27b` | `0` |
| <a id="run-757"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_lbr_27b_a15/merged.json; shard scores.json and samples`. | `lbr_27b_a15` | `m5np_lbr_27b_a15` | `0` |
| <a id="run-759"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_mlbr_27b/merged.json; shard scores.json and samples`. | `mlbr_27b` | `m5np_mlbr_27b` | `0` |

<a id="run-690"></a>
**consume.py** — writes `$NTDIFF_ROOT/runs/consume/rrand_2b_a2`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7dp_s2b_b.txt:1`.

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base2b" --steps 300 --tok-per-step 32768 --warmup 10 --mb-tok 8192 --ref matched --tail 1 --files "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --alphas 2 --lr 7e-6 --out "$NTDIFF_ROOT/runs/consume/rrand_2b_a2"
```

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base2b" --steps 300 --tok-per-step 32768 --warmup 10 --mb-tok 8192 --ref matched --tail 1 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 1 --lr 7e-6 --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-697"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/nrr_2b`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7dp_s2b_c.txt:2`. | `null_rand` | `nrr_2b` |
| <a id="run-702"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/nrd_2b`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7dp_s2b_d.txt:1`. | `null_rand_d1` | `nrd_2b` |

<a id="run-703"></a>
**consume.py** — writes `$NTDIFF_ROOT/runs/consume/mlbr_2b`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7dp_s2b_d.txt:2`.

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base2b" --steps 300 --tok-per-step 32768 --warmup 10 --mb-tok 8192 --ref matched --tail 1 --files "$NTDIFF_ROOT/runs/py/dumpT_loopbiasr" --alphas 2.292 --lr 7e-6 --out "$NTDIFF_ROOT/runs/consume/mlbr_2b"
```

<a id="run-706"></a>
**consume.py** — writes `$NTDIFF_ROOT/runs/consume/rrand_4b_a05`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7dp_s4b_a.txt:1`.

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base4b" --steps 300 --tok-per-step 32768 --warmup 10 --mb-tok 2048 --chunk 512 --ref matched --tail 1 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --alphas 0.5 --lr 6.3e-6 --out "$NTDIFF_ROOT/runs/consume/rrand_4b_a05"
```

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base4b" --steps 300 --tok-per-step 32768 --warmup 10 --mb-tok 2048 --chunk 512 --ref matched --tail 1 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 0.75 --lr 6.3e-6 --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-707"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rrand_4b_a075`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7dp_s4b_a.txt:2`. | `dumpT_loop_rand` | `rrand_4b_a075` |
| <a id="run-714"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/lbr_4b_a075`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7dp_s4b_c.txt:1`. | `dumpT_loopbiasr` | `lbr_4b_a075` |
| <a id="run-722"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/nrr_4b_a075`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7dp_s4b_e.txt:1`. | `null_rand` | `nrr_4b_a075` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base4b" --steps 300 --tok-per-step 32768 --warmup 10 --mb-tok 2048 --chunk 512 --ref matched --tail 1 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 1.5 --lr 6.3e-6 --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-710"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rrand_4b_a15`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7dp_s4b_b.txt:1`. | `dumpT_loop_rand` | `rrand_4b_a15` |
| <a id="run-715"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/lbr_4b_a15`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7dp_s4b_c.txt:2`. | `dumpT_loopbiasr` | `lbr_4b_a15` |
| <a id="run-726"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/nrr_4b_a15`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7dp_s4b_f.txt:1`. | `null_rand` | `nrr_4b_a15` |

<a id="run-711"></a>
**consume.py** — writes `$NTDIFF_ROOT/runs/consume/rrand_4b_a2`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7dp_s4b_b.txt:2`.

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base4b" --steps 300 --tok-per-step 32768 --warmup 10 --mb-tok 2048 --chunk 512 --ref matched --tail 1 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --alphas 2 --lr 6.3e-6 --out "$NTDIFF_ROOT/runs/consume/rrand_4b_a2"
```

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base4b" --steps 300 --tok-per-step 32768 --warmup 10 --mb-tok 2048 --chunk 512 --ref matched --tail 1 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 1 --lr 6.3e-6 --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-718"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/nrd_4b`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7dp_s4b_d.txt:1`. | `null_rand_d1` | `nrd_4b` |
| <a id="run-723"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/nrr_4b`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7dp_s4b_e.txt:2`. | `null_rand` | `nrr_4b` |

<a id="run-719"></a>
**consume.py** — writes `$NTDIFF_ROOT/runs/consume/mlbr_4b`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7dp_s4b_d.txt:2`.

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base4b" --steps 300 --tok-per-step 32768 --warmup 10 --mb-tok 2048 --chunk 512 --ref matched --tail 1 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/dumpT_loopbiasr" --alphas 2.364 --lr 6.3e-6 --out "$NTDIFF_ROOT/runs/consume/mlbr_4b"
```

<a id="run-728"></a>
**consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/rrand_9b_a05`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_rrand_9b_a05.txt:1`.

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/base9b" --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --tail 1 --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --alphas 0.5 --lr 5e-6 --out "$NTDIFF_ROOT/runs/consume/rrand_9b_a05"
```

**Repeated command — one run per table row.**

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/base9b" --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --tail 1 --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 0.75 --lr 5e-6 --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-730"></a> **consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/rrand_9b_a075`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_rrand_9b_a075.txt:1`. | `dumpT_loop_rand` | `rrand_9b_a075` |
| <a id="run-734"></a> **consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/nrr_9b_a075`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_nrr_9b_a075.txt:1`. | `null_rand` | `nrr_9b_a075` |

<a id="run-732"></a>
**consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/rrand_9b_a2`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_rrand_9b_a2.txt:1`.

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/base9b" --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --tail 1 --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --alphas 2 --lr 5e-6 --out "$NTDIFF_ROOT/runs/consume/rrand_9b_a2"
```

**Repeated command — one run per table row.**

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/base9b" --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --tail 1 --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 1 --lr 5e-6 --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-736"></a> **consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/nrr_9b`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_nrr_9b.txt:1`. | `null_rand` | `nrr_9b` |
| <a id="run-738"></a> **consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/nrd_9b`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_nrd_9b.txt:1`. | `null_rand_d1` | `nrd_9b` |

<a id="run-740"></a>
**consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/lbr_9b_a15`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_lbr_9b_a15.txt:1`.

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/base9b" --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --tail 1 --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/dumpT_loopbiasr" --alphas 1.5 --lr 5e-6 --out "$NTDIFF_ROOT/runs/consume/lbr_9b_a15"
```

<a id="run-742"></a>
**consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/mlbr_9b`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_mlbr_9b.txt:1`.

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/base9b" --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --tail 1 --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/dumpT_loopbiasr" --alphas 2.77 --lr 5e-6 --out "$NTDIFF_ROOT/runs/consume/mlbr_9b"
```

<a id="run-744"></a>
**consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/rrand_27b_a05`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_rrand_27b_a05.txt:1`.

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/base27b" --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --tail 1 --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --alphas 0.5 --lr 4.5e-6 --out "$NTDIFF_ROOT/runs/consume/rrand_27b_a05"
```

**Repeated command — one run per table row.**

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/base27b" --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --tail 1 --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 0.75 --lr 4.5e-6 --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-746"></a> **consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/rrand_27b_a075`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_rrand_27b_a075.txt:1`. | `dumpT_loop_rand` | `rrand_27b_a075` |
| <a id="run-750"></a> **consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/nrr_27b_a075`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_nrr_27b_a075.txt:1`. | `null_rand` | `nrr_27b_a075` |

<a id="run-748"></a>
**consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/rrand_27b_a2`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_rrand_27b_a2.txt:1`.

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/base27b" --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --tail 1 --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --alphas 2 --lr 4.5e-6 --out "$NTDIFF_ROOT/runs/consume/rrand_27b_a2"
```

**Repeated command — one run per table row.**

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/base27b" --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --tail 1 --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 1 --lr 4.5e-6 --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-752"></a> **consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/nrr_27b`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_nrr_27b.txt:1`. | `null_rand` | `nrr_27b` |
| <a id="run-754"></a> **consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/nrd_27b`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_nrd_27b.txt:1`. | `null_rand_d1` | `nrd_27b` |

<a id="run-756"></a>
**consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/lbr_27b_a15`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_lbr_27b_a15.txt:1`.

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/base27b" --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --tail 1 --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/dumpT_loopbiasr" --alphas 1.5 --lr 4.5e-6 --out "$NTDIFF_ROOT/runs/consume/lbr_27b_a15"
```

<a id="run-758"></a>
**consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/mlbr_27b`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_mlbr_27b.txt:1`.

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/base27b" --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --tail 1 --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/dumpT_loopbiasr" --alphas 3.07 --lr 4.5e-6 --out "$NTDIFF_ROOT/runs/consume/mlbr_27b"
```

</details>

<details>
<summary>ops/v7dq_cluster.sh — 24 commands</summary>

<a id="run-760"></a>
**consume.py** — writes `$NTDIFF_ROOT/runs/consume/mnrr_2b`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7dq_s2b.txt:1`.

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base2b" --steps 300 --tok-per-step 32768 --warmup 10 --mb-tok 8192 --ref matched --tail 1 --files "$NTDIFF_ROOT/runs/py/null_rand" --alphas 1.133 --lr 7e-6 --out "$NTDIFF_ROOT/runs/consume/mnrr_2b"
```

<a id="run-761"></a>
**consume.py** — writes `$NTDIFF_ROOT/runs/consume/mnrd_2b`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7dq_s2b.txt:2`.

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base2b" --steps 300 --tok-per-step 32768 --warmup 10 --mb-tok 8192 --ref matched --tail 1 --files "$NTDIFF_ROOT/runs/py/null_rand_d1" --alphas 1.187 --lr 7e-6 --out "$NTDIFF_ROOT/runs/consume/mnrd_2b"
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
| <a id="run-762"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_mnrr_2b/merged.json; shard scores.json and samples`. | `mnrr_2b` | `m5np_mnrr_2b` | `0` |
| <a id="run-763"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_mnrd_2b/merged.json; shard scores.json and samples`. | `mnrd_2b` | `m5np_mnrd_2b` | `0` |
| <a id="run-766"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_mnrr_4b/merged.json; shard scores.json and samples`. | `mnrr_4b` | `m5np_mnrr_4b` | `0` |
| <a id="run-767"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_mnrd_4b/merged.json; shard scores.json and samples`. | `mnrd_4b` | `m5np_mnrd_4b` | `0` |
| <a id="run-769"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_mnrr_9b/merged.json; shard scores.json and samples`. | `mnrr_9b` | `m5np_mnrr_9b` | `0` |
| <a id="run-771"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_mnrd_9b/merged.json; shard scores.json and samples`. | `mnrd_9b` | `m5np_mnrd_9b` | `0` |
| <a id="run-773"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_mnrr_27b/merged.json; shard scores.json and samples`. | `mnrr_27b` | `m5np_mnrr_27b` | `0` |
| <a id="run-775"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_mnrd_27b/merged.json; shard scores.json and samples`. | `mnrd_27b` | `m5np_mnrd_27b` | `0` |
| <a id="run-777"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_nrr_9b_sd1/merged.json; shard scores.json and samples`. | `nrr_9b_sd1` | `m5np_nrr_9b_sd1` | `0` |
| <a id="run-779"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_nrd_9b_sd1/merged.json; shard scores.json and samples`. | `nrd_9b_sd1` | `m5np_nrd_9b_sd1` | `0` |
| <a id="run-781"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_nrr_27b_sd1/merged.json; shard scores.json and samples`. | `nrr_27b_sd1` | `m5np_nrr_27b_sd1` | `0` |
| <a id="run-783"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_nrd_27b_sd1/merged.json; shard scores.json and samples`. | `nrd_27b_sd1` | `m5np_nrd_27b_sd1` | `0` |

<a id="run-764"></a>
**consume.py** — writes `$NTDIFF_ROOT/runs/consume/mnrr_4b`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7dq_s4b.txt:1`.

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base4b" --steps 300 --tok-per-step 32768 --warmup 10 --mb-tok 2048 --chunk 512 --ref matched --tail 1 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/null_rand" --alphas 1.129 --lr 6.3e-6 --out "$NTDIFF_ROOT/runs/consume/mnrr_4b"
```

<a id="run-765"></a>
**consume.py** — writes `$NTDIFF_ROOT/runs/consume/mnrd_4b`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7dq_s4b.txt:2`.

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base4b" --steps 300 --tok-per-step 32768 --warmup 10 --mb-tok 2048 --chunk 512 --ref matched --tail 1 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/null_rand_d1" --alphas 1.23 --lr 6.3e-6 --out "$NTDIFF_ROOT/runs/consume/mnrd_4b"
```

<a id="run-768"></a>
**consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/mnrr_9b`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_mnrr_9b.txt:1`.

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/base9b" --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --tail 1 --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/null_rand" --alphas 1.294 --lr 5e-6 --seed 0 --out "$NTDIFF_ROOT/runs/consume/mnrr_9b"
```

<a id="run-770"></a>
**consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/mnrd_9b`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_mnrd_9b.txt:1`.

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/base9b" --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --tail 1 --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/null_rand_d1" --alphas 1.449 --lr 5e-6 --seed 0 --out "$NTDIFF_ROOT/runs/consume/mnrd_9b"
```

<a id="run-772"></a>
**consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/mnrr_27b`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_mnrr_27b.txt:1`.

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/base27b" --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --tail 1 --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/null_rand" --alphas 1.362 --lr 4.5e-6 --seed 0 --out "$NTDIFF_ROOT/runs/consume/mnrr_27b"
```

<a id="run-774"></a>
**consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/mnrd_27b`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_mnrd_27b.txt:1`.

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/base27b" --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --tail 1 --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/null_rand_d1" --alphas 1.606 --lr 4.5e-6 --seed 0 --out "$NTDIFF_ROOT/runs/consume/mnrd_27b"
```

**Repeated command — one run per table row.**

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/base9b" --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --tail 1 --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 1 --lr 5e-6 --seed ${SEED_1} --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `SEED_1` |
|---|---|---|---|
| <a id="run-776"></a> **consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/nrr_9b_sd1`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_nrr_9b_sd1.txt:1`. | `null_rand` | `nrr_9b_sd1` | `1` |
| <a id="run-778"></a> **consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/nrd_9b_sd1`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_nrd_9b_sd1.txt:1`. | `null_rand_d1` | `nrd_9b_sd1` | `1` |

**Repeated command — one run per table row.**

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/base27b" --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --tail 1 --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 1 --lr 4.5e-6 --seed ${SEED_1} --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `SEED_1` |
|---|---|---|---|
| <a id="run-780"></a> **consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/nrr_27b_sd1`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_nrr_27b_sd1.txt:1`. | `null_rand` | `nrr_27b_sd1` | `1` |
| <a id="run-782"></a> **consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/nrd_27b_sd1`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_nrd_27b_sd1.txt:1`. | `null_rand_d1` | `nrd_27b_sd1` | `1` |

</details>

<details>
<summary>ops/v7dr_cluster.sh — 10 commands</summary>

**Repeated command — one run per table row.**

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/runs/consume/${RUN_1}/ckpt" --out "$NTDIFF_ROOT/runs/eval/${RUN_2}/s${shard}of8" --set aime --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed ${SEED_1} --presence-penalty 0
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `SEED_1` |
|---|---|---|---|
| <a id="run-784"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_mnrr_9b/merged.json; shard scores.json and samples`. | `mnrr_9b` | `aime_np_mnrr_9b` | `0` |
| <a id="run-785"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_mnrd_9b/merged.json; shard scores.json and samples`. | `mnrd_9b` | `aime_np_mnrd_9b` | `0` |
| <a id="run-786"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_mnrr_27b/merged.json; shard scores.json and samples`. | `mnrr_27b` | `aime_np_mnrr_27b` | `0` |
| <a id="run-787"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_mnrd_27b/merged.json; shard scores.json and samples`. | `mnrd_27b` | `aime_np_mnrd_27b` | `0` |
| <a id="run-790"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_mnrr_27b_sd1/merged.json; shard scores.json and samples`. | `mnrr_27b_sd1` | `aime_np_mnrr_27b_sd1` | `0` |
| <a id="run-793"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_mnrd_27b_sd1/merged.json; shard scores.json and samples`. | `mnrd_27b_sd1` | `aime_np_mnrd_27b_sd1` | `0` |

<a id="run-788"></a>
**consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/mnrr_27b_sd1`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_mnrr_27b_sd1.txt:1`.

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/base27b" --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --tail 1 --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/null_rand" --alphas 1.362 --lr 4.5e-6 --seed 1 --out "$NTDIFF_ROOT/runs/consume/mnrr_27b_sd1"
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
| <a id="run-789"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_mnrr_27b_sd1/merged.json; shard scores.json and samples`. | `mnrr_27b_sd1` | `m5np_mnrr_27b_sd1` | `0` |
| <a id="run-792"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_mnrd_27b_sd1/merged.json; shard scores.json and samples`. | `mnrd_27b_sd1` | `m5np_mnrd_27b_sd1` | `0` |

<a id="run-791"></a>
**consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/mnrd_27b_sd1`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_mnrd_27b_sd1.txt:1`.

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/base27b" --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --tail 1 --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/null_rand_d1" --alphas 1.606 --lr 4.5e-6 --seed 1 --out "$NTDIFF_ROOT/runs/consume/mnrd_27b_sd1"
```

</details>

<details>
<summary>ops/v7rndi_fix_cluster.sh — 1 commands</summary>

<a id="run-908"></a>
**consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/rsc2_27b`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_rsc2_27b.txt:1`.

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/base27b" --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --tail 1 --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/dumpT_rand2_x3_rand" --alphas 1 --lr 4.5e-6 --out "$NTDIFF_ROOT/runs/consume/rsc2_27b"
```

</details>

<details>
<summary>ops/v7rndd_cluster.sh — 26 commands</summary>

<a id="run-990"></a>
**dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/dumpT_rand0_rand`.

```bash
python -m ntdiff.file.write --edit rand0 --orig base --data "$NTDIFF_ROOT/runs/gen/mixsel_p50c_rand/gen.jsonl" --carrier chat --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/dumpT_rand0_rand"
```

<a id="run-991"></a>
**dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/dumpT_rand1_rand`.

```bash
python -m ntdiff.file.write --edit rand1 --orig base --data "$NTDIFF_ROOT/runs/gen/mixsel_p50c_rand/gen.jsonl" --carrier chat --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/dumpT_rand1_rand"
```

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base2b" --steps 300 --tok-per-step 32768 --warmup 10 --mb-tok 8192 --ref matched --tail 1 --alphas 1 --lr 7e-6 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-992"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rnd0_2b`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7rndd_n2b.txt:1`. | `dumpT_rand0_rand` | `rnd0_2b` |
| <a id="run-993"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rnd1_2b`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7rndd_n2b.txt:2`. | `dumpT_rand1_rand` | `rnd1_2b` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base4b" --steps 300 --tok-per-step 32768 --warmup 10 --mb-tok 2048 --chunk 512 --ref matched --tail 1 --grad-ckpt 1 --alphas 1 --lr 6.3e-6 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-994"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rnd0_4b`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7rndd_n4b.txt:1`. | `dumpT_rand0_rand` | `rnd0_4b` |
| <a id="run-995"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rnd1_4b`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7rndd_n4b.txt:2`. | `dumpT_rand1_rand` | `rnd1_4b` |

**Repeated command — one run per table row.**

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/base9b" --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --tail 1 --mb-tok 4096 --chunk 512 --grad-ckpt 1 --alphas 1 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --lr 5e-6 --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-996"></a> **consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/rnd0_9b`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_rnd0_9b.txt:1`. | `dumpT_rand0_rand` | `rnd0_9b` |
| <a id="run-997"></a> **consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/rnd1_9b`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_rnd1_9b.txt:1`. | `dumpT_rand1_rand` | `rnd1_9b` |

**Repeated command — one run per table row.**

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/base27b" --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --tail 1 --mb-tok 4096 --chunk 512 --grad-ckpt 1 --alphas 1 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --lr 4.5e-6 --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-998"></a> **consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/rnd0_27b`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_rnd0_27b.txt:1`. | `dumpT_rand0_rand` | `rnd0_27b` |
| <a id="run-999"></a> **consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/rnd1_27b`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_rnd1_27b.txt:1`. | `dumpT_rand1_rand` | `rnd1_27b` |

**Repeated command — one run per table row.**

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/runs/consume/${RUN_1}/ckpt" --out "$NTDIFF_ROOT/runs/eval/${RUN_2}/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed ${SEED_1} --presence-penalty 0
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `SEED_1` |
|---|---|---|---|
| <a id="run-1000"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rnd0_2b/merged.json; shard scores.json and samples`. | `rnd0_2b` | `m5np_rnd0_2b` | `0` |
| <a id="run-1002"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rnd1_2b/merged.json; shard scores.json and samples`. | `rnd1_2b` | `m5np_rnd1_2b` | `0` |
| <a id="run-1004"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rnd0_4b/merged.json; shard scores.json and samples`. | `rnd0_4b` | `m5np_rnd0_4b` | `0` |
| <a id="run-1006"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rnd1_4b/merged.json; shard scores.json and samples`. | `rnd1_4b` | `m5np_rnd1_4b` | `0` |
| <a id="run-1008"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rnd0_9b/merged.json; shard scores.json and samples`. | `rnd0_9b` | `m5np_rnd0_9b` | `0` |
| <a id="run-1010"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rnd1_9b/merged.json; shard scores.json and samples`. | `rnd1_9b` | `m5np_rnd1_9b` | `0` |
| <a id="run-1012"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rnd0_27b/merged.json; shard scores.json and samples`. | `rnd0_27b` | `m5np_rnd0_27b` | `0` |
| <a id="run-1014"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rnd1_27b/merged.json; shard scores.json and samples`. | `rnd1_27b` | `m5np_rnd1_27b` | `0` |

**Repeated command — one run per table row.**

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/runs/consume/${RUN_1}/ckpt" --out "$NTDIFF_ROOT/runs/eval/${RUN_2}/s${shard}of8" --set aime --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed ${SEED_1} --presence-penalty 0
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `SEED_1` |
|---|---|---|---|
| <a id="run-1001"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_rnd0_2b/merged.json; shard scores.json and samples`. | `rnd0_2b` | `aime_np_rnd0_2b` | `0` |
| <a id="run-1003"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_rnd1_2b/merged.json; shard scores.json and samples`. | `rnd1_2b` | `aime_np_rnd1_2b` | `0` |
| <a id="run-1005"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_rnd0_4b/merged.json; shard scores.json and samples`. | `rnd0_4b` | `aime_np_rnd0_4b` | `0` |
| <a id="run-1007"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_rnd1_4b/merged.json; shard scores.json and samples`. | `rnd1_4b` | `aime_np_rnd1_4b` | `0` |
| <a id="run-1009"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_rnd0_9b/merged.json; shard scores.json and samples`. | `rnd0_9b` | `aime_np_rnd0_9b` | `0` |
| <a id="run-1011"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_rnd1_9b/merged.json; shard scores.json and samples`. | `rnd1_9b` | `aime_np_rnd1_9b` | `0` |
| <a id="run-1013"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_rnd0_27b/merged.json; shard scores.json and samples`. | `rnd0_27b` | `aime_np_rnd0_27b` | `0` |
| <a id="run-1015"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_rnd1_27b/merged.json; shard scores.json and samples`. | `rnd1_27b` | `aime_np_rnd1_27b` | `0` |

</details>

<details>
<summary>ops/v7rklf_cluster.sh — 18 commands</summary>

<a id="run-1016"></a>
**measure_recipient_kl.py** — writes `$NTDIFF_ROOT/runs/py/rklf1_base2b/kl.json`.

```bash
python -m ntdiff.controls.recipient_kl --init "$NTDIFF_ROOT/models/base2b" --files "$NTDIFF_ROOT/runs/py/dumpT_loop+$NTDIFF_ROOT/runs/py/null_loopT+$NTDIFF_ROOT/runs/py/null_loopT_d1+$NTDIFF_ROOT/runs/py/dumpT_loopbias" --ref-file "$NTDIFF_ROOT/runs/py/dumpT_loop" --out "$NTDIFF_ROOT/runs/py/rklf1_base2b/kl.json" --tail 1
```

<a id="run-1017"></a>
**measure_recipient_kl.py** — writes `$NTDIFF_ROOT/runs/py/rklf8_base2b/kl.json`.

```bash
python -m ntdiff.controls.recipient_kl --init "$NTDIFF_ROOT/models/base2b" --files "$NTDIFF_ROOT/runs/py/dumpT_loop_rand+$NTDIFF_ROOT/runs/py/null_rand+$NTDIFF_ROOT/runs/py/null_rand_d1+$NTDIFF_ROOT/runs/py/dumpT_loopbiasr" --ref-file "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --out "$NTDIFF_ROOT/runs/py/rklf8_base2b/kl.json" --tail 1 --alphas 0.25,0.5,0.75,1,1.25,1.5,2,2.5,3,4,5,6,8,1.133,1.187,2.292
```

<a id="run-1018"></a>
**measure_recipient_kl.py** — writes `$NTDIFF_ROOT/runs/py/rklf9_base2b/kl.json`.

```bash
python -m ntdiff.controls.recipient_kl --init "$NTDIFF_ROOT/models/base2b" --files "$NTDIFF_ROOT/runs/py/dumpT_loop_rand+$NTDIFF_ROOT/runs/py/dumpT_rand0_x3p6_rand+$NTDIFF_ROOT/runs/py/dumpT_rand1_x3p45_rand+$NTDIFF_ROOT/runs/py/dumpT_rand0_rand+$NTDIFF_ROOT/runs/py/dumpT_rand1_rand+$NTDIFF_ROOT/runs/py/dumpT_rand2_rand+$NTDIFF_ROOT/runs/py/dumpT_rand3_rand" --ref-file "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --out "$NTDIFF_ROOT/runs/py/rklf9_base2b/kl.json" --tail 1 --alphas 0.25,0.5,0.75,1,1.25,1.5,2,2.5,3,4,5,6,8
```

<a id="run-1019"></a>
**measure_recipient_kl.py** — writes `$NTDIFF_ROOT/runs/py/rklf10_base2b/kl.json`.

```bash
python -m ntdiff.controls.recipient_kl --init "$NTDIFF_ROOT/models/base2b" --files "$NTDIFF_ROOT/runs/py/dumpT_loop_rand+$NTDIFF_ROOT/runs/py/dumpT_rand2_x3_rand+$NTDIFF_ROOT/runs/py/dumpT_rand3_x3p4_rand" --ref-file "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --out "$NTDIFF_ROOT/runs/py/rklf10_base2b/kl.json" --tail 1
```

<a id="run-1020"></a>
**measure_recipient_kl.py** — writes `$NTDIFF_ROOT/runs/py/rklf1_base4b/kl.json`.

```bash
python -m ntdiff.controls.recipient_kl --init "$NTDIFF_ROOT/models/base4b" --files "$NTDIFF_ROOT/runs/py/dumpT_loop+$NTDIFF_ROOT/runs/py/null_loopT+$NTDIFF_ROOT/runs/py/null_loopT_d1+$NTDIFF_ROOT/runs/py/dumpT_loopbias" --ref-file "$NTDIFF_ROOT/runs/py/dumpT_loop" --out "$NTDIFF_ROOT/runs/py/rklf1_base4b/kl.json" --tail 1
```

<a id="run-1021"></a>
**measure_recipient_kl.py** — writes `$NTDIFF_ROOT/runs/py/rklf8_base4b/kl.json`.

```bash
python -m ntdiff.controls.recipient_kl --init "$NTDIFF_ROOT/models/base4b" --files "$NTDIFF_ROOT/runs/py/dumpT_loop_rand+$NTDIFF_ROOT/runs/py/null_rand+$NTDIFF_ROOT/runs/py/null_rand_d1+$NTDIFF_ROOT/runs/py/dumpT_loopbiasr" --ref-file "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --out "$NTDIFF_ROOT/runs/py/rklf8_base4b/kl.json" --tail 1 --alphas 0.25,0.5,0.75,1,1.25,1.5,2,2.5,3,4,5,6,8,1.129,1.23,2.364
```

<a id="run-1022"></a>
**measure_recipient_kl.py** — writes `$NTDIFF_ROOT/runs/py/rklf9_base4b/kl.json`.

```bash
python -m ntdiff.controls.recipient_kl --init "$NTDIFF_ROOT/models/base4b" --files "$NTDIFF_ROOT/runs/py/dumpT_loop_rand+$NTDIFF_ROOT/runs/py/dumpT_rand0_x3p6_rand+$NTDIFF_ROOT/runs/py/dumpT_rand1_x3p45_rand+$NTDIFF_ROOT/runs/py/dumpT_rand0_rand+$NTDIFF_ROOT/runs/py/dumpT_rand1_rand+$NTDIFF_ROOT/runs/py/dumpT_rand2_rand+$NTDIFF_ROOT/runs/py/dumpT_rand3_rand" --ref-file "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --out "$NTDIFF_ROOT/runs/py/rklf9_base4b/kl.json" --tail 1 --alphas 0.25,0.5,0.75,1,1.25,1.5,2,2.5,3,4,5,6,8
```

<a id="run-1023"></a>
**measure_recipient_kl.py** — writes `$NTDIFF_ROOT/runs/py/rklf10_base4b/kl.json`.

```bash
python -m ntdiff.controls.recipient_kl --init "$NTDIFF_ROOT/models/base4b" --files "$NTDIFF_ROOT/runs/py/dumpT_loop_rand+$NTDIFF_ROOT/runs/py/dumpT_rand2_x3_rand+$NTDIFF_ROOT/runs/py/dumpT_rand3_x3p4_rand" --ref-file "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --out "$NTDIFF_ROOT/runs/py/rklf10_base4b/kl.json" --tail 1
```

<a id="run-1024"></a>
**measure_recipient_kl.py** — writes `$NTDIFF_ROOT/runs/py/rklf1_base9b/kl.json`.

```bash
python -m ntdiff.controls.recipient_kl --init "$NTDIFF_ROOT/models/base9b" --files "$NTDIFF_ROOT/runs/py/dumpT_loop+$NTDIFF_ROOT/runs/py/null_loopT+$NTDIFF_ROOT/runs/py/null_loopT_d1+$NTDIFF_ROOT/runs/py/dumpT_loopbias" --ref-file "$NTDIFF_ROOT/runs/py/dumpT_loop" --out "$NTDIFF_ROOT/runs/py/rklf1_base9b/kl.json" --tail 1
```

<a id="run-1025"></a>
**measure_recipient_kl.py** — writes `$NTDIFF_ROOT/runs/py/rklf8_base9b/kl.json`.

```bash
python -m ntdiff.controls.recipient_kl --init "$NTDIFF_ROOT/models/base9b" --files "$NTDIFF_ROOT/runs/py/dumpT_loop_rand+$NTDIFF_ROOT/runs/py/null_rand+$NTDIFF_ROOT/runs/py/null_rand_d1+$NTDIFF_ROOT/runs/py/dumpT_loopbiasr" --ref-file "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --out "$NTDIFF_ROOT/runs/py/rklf8_base9b/kl.json" --tail 1 --alphas 0.25,0.5,0.75,1,1.25,1.5,2,2.5,3,4,5,6,8,1.294,1.449,2.77
```

<a id="run-1026"></a>
**measure_recipient_kl.py** — writes `$NTDIFF_ROOT/runs/py/rklf9_base9b/kl.json`.

```bash
python -m ntdiff.controls.recipient_kl --init "$NTDIFF_ROOT/models/base9b" --files "$NTDIFF_ROOT/runs/py/dumpT_loop_rand+$NTDIFF_ROOT/runs/py/dumpT_rand0_x3p6_rand+$NTDIFF_ROOT/runs/py/dumpT_rand1_x3p45_rand+$NTDIFF_ROOT/runs/py/dumpT_rand0_rand+$NTDIFF_ROOT/runs/py/dumpT_rand1_rand+$NTDIFF_ROOT/runs/py/dumpT_rand2_rand+$NTDIFF_ROOT/runs/py/dumpT_rand3_rand" --ref-file "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --out "$NTDIFF_ROOT/runs/py/rklf9_base9b/kl.json" --tail 1 --alphas 0.25,0.5,0.75,1,1.25,1.5,2,2.5,3,4,5,6,8,1.0618,1.062
```

<a id="run-1027"></a>
**measure_recipient_kl.py** — writes `$NTDIFF_ROOT/runs/py/rklf10_base9b/kl.json`.

```bash
python -m ntdiff.controls.recipient_kl --init "$NTDIFF_ROOT/models/base9b" --files "$NTDIFF_ROOT/runs/py/dumpT_loop_rand+$NTDIFF_ROOT/runs/py/dumpT_rand2_x3_rand+$NTDIFF_ROOT/runs/py/dumpT_rand3_x3p4_rand" --ref-file "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --out "$NTDIFF_ROOT/runs/py/rklf10_base9b/kl.json" --tail 1
```

<a id="run-1028"></a>
**measure_recipient_kl.py** — writes `$NTDIFF_ROOT/runs/py/rklf1_base27b/kl.json`.

```bash
python -m ntdiff.controls.recipient_kl --init "$NTDIFF_ROOT/models/base27b" --files "$NTDIFF_ROOT/runs/py/dumpT_loop+$NTDIFF_ROOT/runs/py/null_loopT+$NTDIFF_ROOT/runs/py/null_loopT_d1+$NTDIFF_ROOT/runs/py/dumpT_loopbias" --ref-file "$NTDIFF_ROOT/runs/py/dumpT_loop" --out "$NTDIFF_ROOT/runs/py/rklf1_base27b/kl.json" --tail 1
```

<a id="run-1029"></a>
**measure_recipient_kl.py** — writes `$NTDIFF_ROOT/runs/py/rklf8_base27b/kl.json`.

```bash
python -m ntdiff.controls.recipient_kl --init "$NTDIFF_ROOT/models/base27b" --files "$NTDIFF_ROOT/runs/py/dumpT_loop_rand+$NTDIFF_ROOT/runs/py/null_rand+$NTDIFF_ROOT/runs/py/null_rand_d1+$NTDIFF_ROOT/runs/py/dumpT_loopbiasr" --ref-file "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --out "$NTDIFF_ROOT/runs/py/rklf8_base27b/kl.json" --tail 1 --alphas 0.25,0.5,0.75,1,1.25,1.5,2,2.5,3,4,5,6,8,1.362,1.606,3.07
```

<a id="run-1030"></a>
**measure_recipient_kl.py** — writes `$NTDIFF_ROOT/runs/py/rklf9_base27b/kl.json`.

```bash
python -m ntdiff.controls.recipient_kl --init "$NTDIFF_ROOT/models/base27b" --files "$NTDIFF_ROOT/runs/py/dumpT_loop_rand+$NTDIFF_ROOT/runs/py/dumpT_rand0_x3p6_rand+$NTDIFF_ROOT/runs/py/dumpT_rand1_x3p45_rand+$NTDIFF_ROOT/runs/py/dumpT_rand0_rand+$NTDIFF_ROOT/runs/py/dumpT_rand1_rand+$NTDIFF_ROOT/runs/py/dumpT_rand2_rand+$NTDIFF_ROOT/runs/py/dumpT_rand3_rand" --ref-file "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --out "$NTDIFF_ROOT/runs/py/rklf9_base27b/kl.json" --tail 1 --alphas 0.25,0.5,0.75,1,1.25,1.5,2,2.5,3,4,5,6,8,1.0585,1.0747
```

<a id="run-1031"></a>
**measure_recipient_kl.py** — writes `$NTDIFF_ROOT/runs/py/rklf10_base27b/kl.json`.

```bash
python -m ntdiff.controls.recipient_kl --init "$NTDIFF_ROOT/models/base27b" --files "$NTDIFF_ROOT/runs/py/dumpT_loop_rand+$NTDIFF_ROOT/runs/py/dumpT_rand2_x3_rand+$NTDIFF_ROOT/runs/py/dumpT_rand3_x3p4_rand" --ref-file "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --out "$NTDIFF_ROOT/runs/py/rklf10_base27b/kl.json" --tail 1
```

<a id="run-1032"></a>
**measure_recipient_kl.py** — writes `$NTDIFF_ROOT/runs/py/rklf_dtc_q25_7b/kl.json`.

```bash
python -m ntdiff.controls.recipient_kl --init "$NTDIFF_ROOT/models/q25_7b" --files "$NTDIFF_ROOT/runs/py/dumpT_dtc" --ref-file "$NTDIFF_ROOT/runs/py/dumpT_dtc" --out "$NTDIFF_ROOT/runs/py/rklf_dtc_q25_7b/kl.json" --tail 1 --every 200
```

<a id="run-1033"></a>
**measure_recipient_kl.py** — writes `$NTDIFF_ROOT/runs/py/rklf_dtc_q25_14b/kl.json`.

```bash
python -m ntdiff.controls.recipient_kl --init "$NTDIFF_ROOT/models/q25_14b" --files "$NTDIFF_ROOT/runs/py/dumpT_dtc" --ref-file "$NTDIFF_ROOT/runs/py/dumpT_dtc" --out "$NTDIFF_ROOT/runs/py/rklf_dtc_q25_14b/kl.json" --tail 1 --every 200
```

</details>

<details>
<summary>ops/v7rndk_cluster.sh — 12 commands</summary>

<a id="run-2164"></a>
**consume.py** — writes `$NTDIFF_ROOT/runs/consume/rscm0_2b`.

Arguments: `ops/v7rndk_cluster.sh (inline arms v7rndk_rscm0_2b.txt):1`.

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base2b" --steps 300 --tok-per-step 32768 --warmup 10 --mb-tok 8192 --ref matched --tail 1 --alphas 1.0470 --lr 7e-6 --files "$NTDIFF_ROOT/runs/py/dumpT_rand0_x3p6_rand" --out "$NTDIFF_ROOT/runs/consume/rscm0_2b"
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
| <a id="run-2165"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rscm0_2b/merged.json; shard scores.json and samples`. | `rscm0_2b` | `m5np_rscm0_2b` | `0` |
| <a id="run-2168"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rscm1_2b/merged.json; shard scores.json and samples`. | `rscm1_2b` | `m5np_rscm1_2b` | `0` |
| <a id="run-2171"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rscm0_4b/merged.json; shard scores.json and samples`. | `rscm0_4b` | `m5np_rscm0_4b` | `0` |
| <a id="run-2174"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rscm1_4b/merged.json; shard scores.json and samples`. | `rscm1_4b` | `m5np_rscm1_4b` | `0` |

**Repeated command — one run per table row.**

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/runs/consume/${RUN_1}/ckpt" --out "$NTDIFF_ROOT/runs/eval/${RUN_2}/s${shard}of8" --set aime --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed ${SEED_1} --presence-penalty 0
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `SEED_1` |
|---|---|---|---|
| <a id="run-2166"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_rscm0_2b/merged.json; shard scores.json and samples`. | `rscm0_2b` | `aime_np_rscm0_2b` | `0` |
| <a id="run-2169"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_rscm1_2b/merged.json; shard scores.json and samples`. | `rscm1_2b` | `aime_np_rscm1_2b` | `0` |
| <a id="run-2172"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_rscm0_4b/merged.json; shard scores.json and samples`. | `rscm0_4b` | `aime_np_rscm0_4b` | `0` |
| <a id="run-2175"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_rscm1_4b/merged.json; shard scores.json and samples`. | `rscm1_4b` | `aime_np_rscm1_4b` | `0` |

<a id="run-2167"></a>
**consume.py** — writes `$NTDIFF_ROOT/runs/consume/rscm1_2b`.

Arguments: `ops/v7rndk_cluster.sh (inline arms v7rndk_rscm1_2b.txt):1`.

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base2b" --steps 300 --tok-per-step 32768 --warmup 10 --mb-tok 8192 --ref matched --tail 1 --alphas 1.0442 --lr 7e-6 --files "$NTDIFF_ROOT/runs/py/dumpT_rand1_x3p45_rand" --out "$NTDIFF_ROOT/runs/consume/rscm1_2b"
```

<a id="run-2170"></a>
**consume.py** — writes `$NTDIFF_ROOT/runs/consume/rscm0_4b`.

Arguments: `ops/v7rndk_cluster.sh (inline arms v7rndk_rscm0_4b.txt):1`.

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base4b" --steps 300 --tok-per-step 32768 --warmup 10 --mb-tok 2048 --chunk 512 --ref matched --tail 1 --grad-ckpt 1 --alphas 1.0078 --lr 6.3e-6 --files "$NTDIFF_ROOT/runs/py/dumpT_rand0_x3p6_rand" --out "$NTDIFF_ROOT/runs/consume/rscm0_4b"
```

<a id="run-2173"></a>
**consume.py** — writes `$NTDIFF_ROOT/runs/consume/rscm1_4b`.

Arguments: `ops/v7rndk_cluster.sh (inline arms v7rndk_rscm1_4b.txt):1`.

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base4b" --steps 300 --tok-per-step 32768 --warmup 10 --mb-tok 2048 --chunk 512 --ref matched --tail 1 --grad-ckpt 1 --alphas 1.0294 --lr 6.3e-6 --files "$NTDIFF_ROOT/runs/py/dumpT_rand1_x3p45_rand" --out "$NTDIFF_ROOT/runs/consume/rscm1_4b"
```

</details>

<details>
<summary>ops/v7rndf_cluster.sh — 17 commands</summary>

**Repeated command — one run per table row.**

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/base27b" --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --tail 1 --mb-tok 4096 --chunk 512 --grad-ckpt 1 --alphas 1 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --lr 4.5e-6 --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-2275"></a> **consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/rsc0_27b`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_rsc0_27b.txt:1`. | `dumpT_rand0_x3p6_rand` | `rsc0_27b` |
| <a id="run-2277"></a> **consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/rsc1_27b`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_rsc1_27b.txt:1`. | `dumpT_rand1_x3p45_rand` | `rsc1_27b` |

**Repeated command — one run per table row.**

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/base9b" --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --tail 1 --mb-tok 4096 --chunk 512 --grad-ckpt 1 --alphas 1 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --lr 5e-6 --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-2276"></a> **consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/rsc0_9b`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_rsc0_9b.txt:1`. | `dumpT_rand0_x3p6_rand` | `rsc0_9b` |
| <a id="run-2278"></a> **consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/rsc1_9b`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_rsc1_9b.txt:1`. | `dumpT_rand1_x3p45_rand` | `rsc1_9b` |

<a id="run-2283"></a>
**consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/rscm0_27b`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_rscm0_27b.txt:1`.

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/base27b" --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --tail 1 --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/dumpT_rand0_x3p6_rand" --alphas 1.0747 --lr 4.5e-6 --out "$NTDIFF_ROOT/runs/consume/rscm0_27b"
```

<a id="run-2284"></a>
**consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/rscm0_9b`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_rscm0_9b.txt:1`.

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/base9b" --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --tail 1 --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/dumpT_rand0_x3p6_rand" --alphas 1.0618 --lr 5e-6 --out "$NTDIFF_ROOT/runs/consume/rscm0_9b"
```

<a id="run-2285"></a>
**consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/rscm1_27b`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_rscm1_27b.txt:1`.

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/base27b" --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --tail 1 --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/dumpT_rand1_x3p45_rand" --alphas 1.0585 --lr 4.5e-6 --out "$NTDIFF_ROOT/runs/consume/rscm1_27b"
```

<a id="run-2286"></a>
**consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/rscm1_9b`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_rscm1_9b.txt:1`.

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/base9b" --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --tail 1 --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/dumpT_rand1_x3p45_rand" --alphas 1.0620 --lr 5e-6 --out "$NTDIFF_ROOT/runs/consume/rscm1_9b"
```

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base2b" --steps 300 --tok-per-step 32768 --warmup 10 --mb-tok 8192 --ref matched --tail 1 --alphas 1 --lr 7e-6 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-2287"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rnd0_2b`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7rndd_n2b.txt:1`. | `dumpT_rand0_rand` | `rnd0_2b` |
| <a id="run-2288"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rnd1_2b`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7rndd_n2b.txt:2`. | `dumpT_rand1_rand` | `rnd1_2b` |
| <a id="run-2291"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rsc0_2b`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7rndf_n2b.txt:1`. | `dumpT_rand0_x3p6_rand` | `rsc0_2b` |
| <a id="run-2292"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rsc1_2b`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7rndf_n2b.txt:2`. | `dumpT_rand1_x3p45_rand` | `rsc1_2b` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base4b" --steps 300 --tok-per-step 32768 --warmup 10 --mb-tok 2048 --chunk 512 --ref matched --tail 1 --grad-ckpt 1 --alphas 1 --lr 6.3e-6 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-2289"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rnd0_4b`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7rndd_n4b.txt:1`. | `dumpT_rand0_rand` | `rnd0_4b` |
| <a id="run-2290"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rnd1_4b`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7rndd_n4b.txt:2`. | `dumpT_rand1_rand` | `rnd1_4b` |
| <a id="run-2293"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rsc0_4b`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7rndf_n4b.txt:1`. | `dumpT_rand0_x3p6_rand` | `rsc0_4b` |
| <a id="run-2294"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rsc1_4b`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7rndf_n4b.txt:2`. | `dumpT_rand1_x3p45_rand` | `rsc1_4b` |

<a id="run-2301"></a>
**build_random_scaled.py** — writes `$NTDIFF_ROOT/runs/py/build_rscaled`.

```bash
python -m ntdiff.controls.random_edit --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/p50c" --seeds 0,1 --scales 1,3,4.5,5.5,6.5,8 --out "$NTDIFF_ROOT/runs/py/build_rscaled"
```

</details>

<details>
<summary>ops/v7rndi_cluster.sh — 10 commands</summary>

**Repeated command — one run per table row.**

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/base27b" --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --tail 1 --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 1 --lr 4.5e-6 --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-2279"></a> **consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/rsc2_27b`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_rsc2_27b.txt:1`. | `dumpT_rand2_x3_rand` | `rsc2_27b` |
| <a id="run-2281"></a> **consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/rsc3_27b`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_rsc3_27b.txt:1`. | `dumpT_rand3_x3p4_rand` | `rsc3_27b` |

**Repeated command — one run per table row.**

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/base9b" --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --tail 1 --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 1 --lr 5e-6 --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-2280"></a> **consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/rsc2_9b`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_rsc2_9b.txt:1`. | `dumpT_rand2_x3_rand` | `rsc2_9b` |
| <a id="run-2282"></a> **consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/rsc3_9b`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_rsc3_9b.txt:1`. | `dumpT_rand3_x3p4_rand` | `rsc3_9b` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base2b" --steps 300 --tok-per-step 32768 --warmup 10 --mb-tok 8192 --ref matched --tail 1 --lr 7e-6 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 1 --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-2295"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rsc2_2b`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7rndi_n2b.txt:1`. | `dumpT_rand2_x3_rand` | `rsc2_2b` |
| <a id="run-2296"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rsc3_2b`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7rndi_n2b.txt:2`. | `dumpT_rand3_x3p4_rand` | `rsc3_2b` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base4b" --steps 300 --tok-per-step 32768 --warmup 10 --mb-tok 2048 --chunk 512 --ref matched --tail 1 --grad-ckpt 1 --lr 6.3e-6 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 1 --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-2297"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rsc2_4b`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7rndi_n4b.txt:1`. | `dumpT_rand2_x3_rand` | `rsc2_4b` |
| <a id="run-2298"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rsc3_4b`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7rndi_n4b.txt:2`. | `dumpT_rand3_x3p4_rand` | `rsc3_4b` |

<a id="run-2299"></a>
**build_random_scaled.py** — writes `$NTDIFF_ROOT/runs/py/build_rsc2`.

```bash
python -m ntdiff.controls.random_edit --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/p50c" --seeds 2 --scales 1,3,3.2,3.4,3.6,3.8,4 --out "$NTDIFF_ROOT/runs/py/build_rsc2"
```

<a id="run-2300"></a>
**build_random_scaled.py** — writes `$NTDIFF_ROOT/runs/py/build_rsc3`.

```bash
python -m ntdiff.controls.random_edit --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/p50c" --seeds 3 --scales 1,3,3.2,3.4,3.6,3.8,4 --out "$NTDIFF_ROOT/runs/py/build_rsc3"
```

</details>

