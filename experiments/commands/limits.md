<a id="limits"></a>
# Where it stops

Dose, budgets, SmolLM3 AIME cost, four-state compression and sparse loop positions. Waves: C39, C40c, C49/C49c/C49d, ver6 C/D/D2/D3. LEDGER: 6184–6609; ver6 review 4095–4412. GPU for recipient runs; CPU tokenizer/subset construction.

[Study index and environment](../README.md)

Each entry names its original job; an `arms` line names the exact argument file and line when applicable. Job provenance names are paths relative to the private research trial, retained as identifiers; they are not dependencies on that private checkout. Commands below refer only to the public code and the local artifact layout. Outputs shown are the run's output root or principal result; additional side effects such as fact lists and model directories are listed in the module docstrings.

For grouped commands, substitute each `${RUN_n}` / `${SEED_n}` with the literal value in one table row before running. Each row is one original command; outputs and arms provenance remain beside it. Other shell variables retain their usual meaning. Commands with other argument differences stay separate.

<details>
<summary>ops/v7bl_cluster.sh — 41 commands</summary>

<a id="run-170"></a>
**shuffle_file.py** — writes `$NTDIFF_ROOT/runs/py/null_loopT`.

```bash
python -m ntdiff.file.shuffle --src "$NTDIFF_ROOT/runs/py/dumpT_loop" --out "$NTDIFF_ROOT/runs/py/null_loopT" --seed 0
```

<a id="run-171"></a>
**consume.py** — writes `$NTDIFF_ROOT/runs/consume/rel_loop_2b_sq_a05`.

Arguments: `ops/v7bl_cluster.sh (inline arms v7bl_dose_2b.txt):1`.

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base2b" --steps 300 --tok-per-step 32768 --warmup 10 --mb-tok 8192 --ref matched --tail 1 --files "$NTDIFF_ROOT/runs/py/dumpT_loop" --alphas 0.5 --lr 7e-6 --out "$NTDIFF_ROOT/runs/consume/rel_loop_2b_sq_a05"
```

<a id="run-172"></a>
**consume.py** — writes `$NTDIFF_ROOT/runs/consume/rel_loop_2b_sq_a05_sd1`.

Arguments: `ops/v7bl_cluster.sh (inline arms v7bl_dose_2b.txt):2`.

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base2b" --steps 300 --tok-per-step 32768 --warmup 10 --mb-tok 8192 --ref matched --tail 1 --files "$NTDIFF_ROOT/runs/py/dumpT_loop" --alphas 0.5 --lr 7e-6 --seed 1 --out "$NTDIFF_ROOT/runs/consume/rel_loop_2b_sq_a05_sd1"
```

<a id="run-173"></a>
**consume.py** — writes `$NTDIFF_ROOT/runs/consume/rel_loop_2b_sq_a075`.

Arguments: `ops/v7bl_cluster.sh (inline arms v7bl_dose_2b.txt):3`.

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base2b" --steps 300 --tok-per-step 32768 --warmup 10 --mb-tok 8192 --ref matched --tail 1 --files "$NTDIFF_ROOT/runs/py/dumpT_loop" --alphas 0.75 --lr 7e-6 --out "$NTDIFF_ROOT/runs/consume/rel_loop_2b_sq_a075"
```

<a id="run-174"></a>
**consume.py** — writes `$NTDIFF_ROOT/runs/consume/rel_loop_2b_sq_a15`.

Arguments: `ops/v7bl_cluster.sh (inline arms v7bl_dose_2b.txt):4`.

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base2b" --steps 300 --tok-per-step 32768 --warmup 10 --mb-tok 8192 --ref matched --tail 1 --files "$NTDIFF_ROOT/runs/py/dumpT_loop" --alphas 1.5 --lr 7e-6 --out "$NTDIFF_ROOT/runs/consume/rel_loop_2b_sq_a15"
```

<a id="run-175"></a>
**consume.py** — writes `$NTDIFF_ROOT/runs/consume/rel_loop_2b_sq_a2`.

Arguments: `ops/v7bl_cluster.sh (inline arms v7bl_dose_2b.txt):5`.

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base2b" --steps 300 --tok-per-step 32768 --warmup 10 --mb-tok 8192 --ref matched --tail 1 --files "$NTDIFF_ROOT/runs/py/dumpT_loop" --alphas 2 --lr 7e-6 --out "$NTDIFF_ROOT/runs/consume/rel_loop_2b_sq_a2"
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
| <a id="run-176"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rel_loop_2b_sq_a05/merged.json; shard scores.json and samples`. | `rel_loop_2b_sq_a05` | `m5np_rel_loop_2b_sq_a05` | `0` |
| <a id="run-177"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rel_loop_2b_sq_a05_sd1/merged.json; shard scores.json and samples`. | `rel_loop_2b_sq_a05_sd1` | `m5np_rel_loop_2b_sq_a05_sd1` | `0` |
| <a id="run-178"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rel_loop_2b_sq_a075/merged.json; shard scores.json and samples`. | `rel_loop_2b_sq_a075` | `m5np_rel_loop_2b_sq_a075` | `0` |
| <a id="run-179"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rel_loop_2b_sq_a15/merged.json; shard scores.json and samples`. | `rel_loop_2b_sq_a15` | `m5np_rel_loop_2b_sq_a15` | `0` |
| <a id="run-180"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rel_loop_2b_sq_a2/merged.json; shard scores.json and samples`. | `rel_loop_2b_sq_a2` | `m5np_rel_loop_2b_sq_a2` | `0` |
| <a id="run-187"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rel_loop_4b_sq_a05/merged.json; shard scores.json and samples`. | `rel_loop_4b_sq_a05` | `m5np_rel_loop_4b_sq_a05` | `0` |
| <a id="run-188"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rel_loop_4b_sq_a05_sd1/merged.json; shard scores.json and samples`. | `rel_loop_4b_sq_a05_sd1` | `m5np_rel_loop_4b_sq_a05_sd1` | `0` |
| <a id="run-189"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rel_loop_4b_sq_a075/merged.json; shard scores.json and samples`. | `rel_loop_4b_sq_a075` | `m5np_rel_loop_4b_sq_a075` | `0` |
| <a id="run-190"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rel_loop_4b_sq_a15/merged.json; shard scores.json and samples`. | `rel_loop_4b_sq_a15` | `m5np_rel_loop_4b_sq_a15` | `0` |
| <a id="run-191"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rel_loop_4b_sq_a2/merged.json; shard scores.json and samples`. | `rel_loop_4b_sq_a2` | `m5np_rel_loop_4b_sq_a2` | `0` |
| <a id="run-197"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_null_loopT_2b_sq/merged.json; shard scores.json and samples`. | `null_loopT_2b_sq` | `m5np_null_loopT_2b_sq` | `0` |
| <a id="run-199"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_null_loopT_2b/merged.json; shard scores.json and samples`. | `null_loopT_2b` | `m5np_null_loopT_2b` | `0` |
| <a id="run-201"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_null_loopT_4b_sq/merged.json; shard scores.json and samples`. | `null_loopT_4b_sq` | `m5np_null_loopT_4b_sq` | `0` |
| <a id="run-203"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_null_loopT_4b/merged.json; shard scores.json and samples`. | `null_loopT_4b` | `m5np_null_loopT_4b` | `0` |
| <a id="run-206"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_F9p_sq_a2/merged.json; shard scores.json and samples`. | `F9p_sq_a2` | `m5np_F9p_sq_a2` | `0` |
| <a id="run-209"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_F27p_sq_a2/merged.json; shard scores.json and samples`. | `F27p_sq_a2` | `m5np_F27p_sq_a2` | `0` |

**Repeated command — one run per table row.**

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/runs/consume/${RUN_1}/ckpt" --out "$NTDIFF_ROOT/runs/eval/${RUN_2}/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed ${SEED_1} --presence-penalty 1.5
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `SEED_1` |
|---|---|---|---|
| <a id="run-181"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5_rel_loop_2b_sq_a2/merged.json; shard scores.json and samples`. | `rel_loop_2b_sq_a2` | `m5_rel_loop_2b_sq_a2` | `0` |
| <a id="run-192"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5_rel_loop_4b_sq_a2/merged.json; shard scores.json and samples`. | `rel_loop_4b_sq_a2` | `m5_rel_loop_4b_sq_a2` | `0` |
| <a id="run-198"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5_null_loopT_2b_sq/merged.json; shard scores.json and samples`. | `null_loopT_2b_sq` | `m5_null_loopT_2b_sq` | `0` |
| <a id="run-200"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5_null_loopT_2b/merged.json; shard scores.json and samples`. | `null_loopT_2b` | `m5_null_loopT_2b` | `0` |
| <a id="run-202"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5_null_loopT_4b_sq/merged.json; shard scores.json and samples`. | `null_loopT_4b_sq` | `m5_null_loopT_4b_sq` | `0` |
| <a id="run-204"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5_null_loopT_4b/merged.json; shard scores.json and samples`. | `null_loopT_4b` | `m5_null_loopT_4b` | `0` |
| <a id="run-207"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5_F9p_sq_a2/merged.json; shard scores.json and samples`. | `F9p_sq_a2` | `m5_F9p_sq_a2` | `0` |
| <a id="run-210"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5_F27p_sq_a2/merged.json; shard scores.json and samples`. | `F27p_sq_a2` | `m5_F27p_sq_a2` | `0` |

<a id="run-182"></a>
**consume.py** — writes `$NTDIFF_ROOT/runs/consume/rel_loop_4b_sq_a05`.

Arguments: `ops/v7bl_cluster.sh (inline arms v7bl_dose_4b.txt):1`.

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base4b" --steps 300 --tok-per-step 32768 --warmup 10 --mb-tok 2048 --chunk 512 --ref matched --tail 1 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/dumpT_loop" --alphas 0.5 --lr 6.3e-6 --out "$NTDIFF_ROOT/runs/consume/rel_loop_4b_sq_a05"
```

<a id="run-183"></a>
**consume.py** — writes `$NTDIFF_ROOT/runs/consume/rel_loop_4b_sq_a05_sd1`.

Arguments: `ops/v7bl_cluster.sh (inline arms v7bl_dose_4b.txt):2`.

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base4b" --steps 300 --tok-per-step 32768 --warmup 10 --mb-tok 2048 --chunk 512 --ref matched --tail 1 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/dumpT_loop" --alphas 0.5 --lr 6.3e-6 --seed 1 --out "$NTDIFF_ROOT/runs/consume/rel_loop_4b_sq_a05_sd1"
```

<a id="run-184"></a>
**consume.py** — writes `$NTDIFF_ROOT/runs/consume/rel_loop_4b_sq_a075`.

Arguments: `ops/v7bl_cluster.sh (inline arms v7bl_dose_4b.txt):3`.

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base4b" --steps 300 --tok-per-step 32768 --warmup 10 --mb-tok 2048 --chunk 512 --ref matched --tail 1 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/dumpT_loop" --alphas 0.75 --lr 6.3e-6 --out "$NTDIFF_ROOT/runs/consume/rel_loop_4b_sq_a075"
```

<a id="run-185"></a>
**consume.py** — writes `$NTDIFF_ROOT/runs/consume/rel_loop_4b_sq_a15`.

Arguments: `ops/v7bl_cluster.sh (inline arms v7bl_dose_4b.txt):4`.

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base4b" --steps 300 --tok-per-step 32768 --warmup 10 --mb-tok 2048 --chunk 512 --ref matched --tail 1 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/dumpT_loop" --alphas 1.5 --lr 6.3e-6 --out "$NTDIFF_ROOT/runs/consume/rel_loop_4b_sq_a15"
```

<a id="run-186"></a>
**consume.py** — writes `$NTDIFF_ROOT/runs/consume/rel_loop_4b_sq_a2`.

Arguments: `ops/v7bl_cluster.sh (inline arms v7bl_dose_4b.txt):5`.

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base4b" --steps 300 --tok-per-step 32768 --warmup 10 --mb-tok 2048 --chunk 512 --ref matched --tail 1 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/dumpT_loop" --alphas 2 --lr 6.3e-6 --out "$NTDIFF_ROOT/runs/consume/rel_loop_4b_sq_a2"
```

<a id="run-193"></a>
**consume.py** — writes `$NTDIFF_ROOT/runs/consume/null_loopT_2b_sq`.

Arguments: `ops/v7bl_cluster.sh (inline arms v7bl_null.txt):1`.

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base2b" --steps 300 --tok-per-step 32768 --warmup 10 --mb-tok 8192 --ref matched --tail 1 --files "$NTDIFF_ROOT/runs/py/null_loopT" --alphas 1 --lr 7e-6 --out "$NTDIFF_ROOT/runs/consume/null_loopT_2b_sq"
```

<a id="run-194"></a>
**consume.py** — writes `$NTDIFF_ROOT/runs/consume/null_loopT_2b`.

Arguments: `ops/v7bl_cluster.sh (inline arms v7bl_null.txt):2`.

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base2b" --steps 300 --tok-per-step 32768 --warmup 10 --mb-tok 8192 --ref matched --tail 1 --files "$NTDIFF_ROOT/runs/py/null_loopT" --alphas 1 --lr 1e-5 --out "$NTDIFF_ROOT/runs/consume/null_loopT_2b"
```

<a id="run-195"></a>
**consume.py** — writes `$NTDIFF_ROOT/runs/consume/null_loopT_4b_sq`.

Arguments: `ops/v7bl_cluster.sh (inline arms v7bl_null.txt):3`.

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base4b" --steps 300 --tok-per-step 32768 --warmup 10 --mb-tok 2048 --chunk 512 --ref matched --tail 1 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/null_loopT" --alphas 1 --lr 6.3e-6 --out "$NTDIFF_ROOT/runs/consume/null_loopT_4b_sq"
```

<a id="run-196"></a>
**consume.py** — writes `$NTDIFF_ROOT/runs/consume/null_loopT_4b`.

Arguments: `ops/v7bl_cluster.sh (inline arms v7bl_null.txt):4`.

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base4b" --steps 300 --tok-per-step 32768 --warmup 10 --mb-tok 2048 --chunk 512 --ref matched --tail 1 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/null_loopT" --alphas 1 --lr 1e-5 --out "$NTDIFF_ROOT/runs/consume/null_loopT_4b"
```

<a id="run-205"></a>
**consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/F9p_sq_a2`.

Arguments: `ops/v7bl_cluster.sh (inline arms fs_F9p_sq_a2.txt):1`.

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/base9b" --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --tail 1 --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/dumpT_loop" --alphas 2 --lr 5e-6 --out "$NTDIFF_ROOT/runs/consume/F9p_sq_a2"
```

<a id="run-208"></a>
**consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/F27p_sq_a2`.

Arguments: `ops/v7bl_cluster.sh (inline arms fs_F27p_sq_a2.txt):1`.

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/base27b" --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --tail 1 --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/dumpT_loop" --alphas 2 --lr 4.5e-6 --out "$NTDIFF_ROOT/runs/consume/F27p_sq_a2"
```

</details>

<details>
<summary>ops/v7ce_cluster.sh — 14 commands</summary>

<a id="run-299"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/smoke_budget/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/base" --out "$NTDIFF_ROOT/runs/eval/smoke_budget/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 512 --prompt orig --thinking 1 --seed 0 --presence-penalty 0 --budget 128
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/smoke_budget"
```

<a id="run-300"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_bud8k_base08/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/base" --out "$NTDIFF_ROOT/runs/eval/m5np_bud8k_base08/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed 0 --presence-penalty 0 --budget 8192
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/m5np_bud8k_base08"
```

<a id="run-301"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_bud8k_base2b/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/base2b" --out "$NTDIFF_ROOT/runs/eval/m5np_bud8k_base2b/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed 0 --presence-penalty 0 --budget 8192
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/m5np_bud8k_base2b"
```

<a id="run-302"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_bud8k_base4b/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/base4b" --out "$NTDIFF_ROOT/runs/eval/m5np_bud8k_base4b/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed 0 --presence-penalty 0 --budget 8192
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/m5np_bud8k_base4b"
```

<a id="run-303"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_bud8k_base9b/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/base9b" --out "$NTDIFF_ROOT/runs/eval/m5np_bud8k_base9b/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed 0 --presence-penalty 0 --budget 8192
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/m5np_bud8k_base9b"
```

<a id="run-304"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_bud8k_base27b/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/base27b" --out "$NTDIFF_ROOT/runs/eval/m5np_bud8k_base27b/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed 0 --presence-penalty 0 --budget 8192
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/m5np_bud8k_base27b"
```

<a id="run-305"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_bud16k_base2b/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/base2b" --out "$NTDIFF_ROOT/runs/eval/m5np_bud16k_base2b/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed 0 --presence-penalty 0 --budget 16384
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/m5np_bud16k_base2b"
```

<a id="run-306"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_bud16k_base4b/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/base4b" --out "$NTDIFF_ROOT/runs/eval/m5np_bud16k_base4b/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed 0 --presence-penalty 0 --budget 16384
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/m5np_bud16k_base4b"
```

<a id="run-307"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_bud16k_base9b/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/base9b" --out "$NTDIFF_ROOT/runs/eval/m5np_bud16k_base9b/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed 0 --presence-penalty 0 --budget 16384
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/m5np_bud16k_base9b"
```

<a id="run-308"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_bud16k_base27b/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/base27b" --out "$NTDIFF_ROOT/runs/eval/m5np_bud16k_base27b/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed 0 --presence-penalty 0 --budget 16384
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/m5np_bud16k_base27b"
```

<a id="run-309"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_bud16k_base2b/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/base2b" --out "$NTDIFF_ROOT/runs/eval/aime_np_bud16k_base2b/s${shard}of8" --set aime --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed 0 --presence-penalty 0 --budget 16384
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/aime_np_bud16k_base2b"
```

<a id="run-310"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_bud16k_base4b/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/base4b" --out "$NTDIFF_ROOT/runs/eval/aime_np_bud16k_base4b/s${shard}of8" --set aime --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed 0 --presence-penalty 0 --budget 16384
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/aime_np_bud16k_base4b"
```

<a id="run-311"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_bud16k_base9b/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/base9b" --out "$NTDIFF_ROOT/runs/eval/aime_np_bud16k_base9b/s${shard}of8" --set aime --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed 0 --presence-penalty 0 --budget 16384
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/aime_np_bud16k_base9b"
```

<a id="run-312"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_bud16k_base27b/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/base27b" --out "$NTDIFF_ROOT/runs/eval/aime_np_bud16k_base27b/s${shard}of8" --set aime --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed 0 --presence-penalty 0 --budget 16384
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/aime_np_bud16k_base27b"
```

</details>

<details>
<summary>ops/v7cf_cluster.sh — 14 commands</summary>

<a id="run-313"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_bud4k_base4b/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/base4b" --out "$NTDIFF_ROOT/runs/eval/m5np_bud4k_base4b/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed 0 --presence-penalty 0 --budget 4096
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/m5np_bud4k_base4b"
```

<a id="run-314"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_bud6k_base4b/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/base4b" --out "$NTDIFF_ROOT/runs/eval/m5np_bud6k_base4b/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed 0 --presence-penalty 0 --budget 6144
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/m5np_bud6k_base4b"
```

<a id="run-315"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_bud4k_base9b/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/base9b" --out "$NTDIFF_ROOT/runs/eval/m5np_bud4k_base9b/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed 0 --presence-penalty 0 --budget 4096
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/m5np_bud4k_base9b"
```

<a id="run-316"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_bud6k_base9b/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/base9b" --out "$NTDIFF_ROOT/runs/eval/m5np_bud6k_base9b/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed 0 --presence-penalty 0 --budget 6144
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/m5np_bud6k_base9b"
```

<a id="run-317"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_bud4k_base27b/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/base27b" --out "$NTDIFF_ROOT/runs/eval/m5np_bud4k_base27b/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed 0 --presence-penalty 0 --budget 4096
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/m5np_bud4k_base27b"
```

<a id="run-318"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_bud6k_base27b/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/base27b" --out "$NTDIFF_ROOT/runs/eval/m5np_bud6k_base27b/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed 0 --presence-penalty 0 --budget 6144
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/m5np_bud6k_base27b"
```

**Repeated command — one run per table row.**

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/runs/consume/${RUN_1}/ckpt" --out "$NTDIFF_ROOT/runs/eval/${RUN_2}/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed ${SEED_1} --presence-penalty 0 --budget 8192
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `SEED_1` |
|---|---|---|---|
| <a id="run-319"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_bud8k_rel_loop_2b_sq/merged.json; shard scores.json and samples`. | `rel_loop_2b_sq` | `m5np_bud8k_rel_loop_2b_sq` | `0` |
| <a id="run-320"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_bud8k_rel_loop_4b_sq/merged.json; shard scores.json and samples`. | `rel_loop_4b_sq` | `m5np_bud8k_rel_loop_4b_sq` | `0` |
| <a id="run-321"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_bud8k_F9p_sq/merged.json; shard scores.json and samples`. | `F9p_sq` | `m5np_bud8k_F9p_sq` | `0` |
| <a id="run-322"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_bud8k_F27p_sq/merged.json; shard scores.json and samples`. | `F27p_sq` | `m5np_bud8k_F27p_sq` | `0` |

**Repeated command — one run per table row.**

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/runs/consume/${RUN_1}/ckpt" --out "$NTDIFF_ROOT/runs/eval/${RUN_2}/s${shard}of8" --set aime --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed ${SEED_1} --presence-penalty 0 --budget 16384
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `SEED_1` |
|---|---|---|---|
| <a id="run-323"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_bud16k_rel_loop_2b_sq/merged.json; shard scores.json and samples`. | `rel_loop_2b_sq` | `aime_np_bud16k_rel_loop_2b_sq` | `0` |
| <a id="run-324"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_bud16k_rel_loop_4b_sq/merged.json; shard scores.json and samples`. | `rel_loop_4b_sq` | `aime_np_bud16k_rel_loop_4b_sq` | `0` |
| <a id="run-325"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_bud16k_F9p_sq/merged.json; shard scores.json and samples`. | `F9p_sq` | `aime_np_bud16k_F9p_sq` | `0` |
| <a id="run-326"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_bud16k_F27p_sq/merged.json; shard scores.json and samples`. | `F27p_sq` | `aime_np_bud16k_F27p_sq` | `0` |

</details>

<details>
<summary>ops/v7cg_cluster.sh — 6 commands</summary>

<a id="run-327"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5_bud8k_base08/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/base" --out "$NTDIFF_ROOT/runs/eval/m5_bud8k_base08/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed 0 --presence-penalty 1.5 --budget 8192
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/m5_bud8k_base08"
```

<a id="run-328"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5_bud16k_base08/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/base" --out "$NTDIFF_ROOT/runs/eval/m5_bud16k_base08/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed 0 --presence-penalty 1.5 --budget 16384
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/m5_bud16k_base08"
```

<a id="run-329"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5_bud8k_base2b/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/base2b" --out "$NTDIFF_ROOT/runs/eval/m5_bud8k_base2b/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed 0 --presence-penalty 1.5 --budget 8192
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/m5_bud8k_base2b"
```

<a id="run-330"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5_bud16k_base2b/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/base2b" --out "$NTDIFF_ROOT/runs/eval/m5_bud16k_base2b/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed 0 --presence-penalty 1.5 --budget 16384
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/m5_bud16k_base2b"
```

<a id="run-331"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5_bud8k_base4b/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/base4b" --out "$NTDIFF_ROOT/runs/eval/m5_bud8k_base4b/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed 0 --presence-penalty 1.5 --budget 8192
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/m5_bud8k_base4b"
```

<a id="run-332"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5_bud16k_base4b/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/base4b" --out "$NTDIFF_ROOT/runs/eval/m5_bud16k_base4b/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed 0 --presence-penalty 1.5 --budget 16384
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/m5_bud16k_base4b"
```

</details>

<details>
<summary>ops/v7ch_cluster.sh — 7 commands</summary>

**Repeated command — one run per table row.**

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/runs/consume/${RUN_1}/ckpt" --out "$NTDIFF_ROOT/runs/eval/${RUN_2}/s${shard}of8" --set aime --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed ${SEED_1} --presence-penalty 0
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `SEED_1` |
|---|---|---|---|
| <a id="run-333"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_rel_loop_2b_sq_sd1/merged.json; shard scores.json and samples`. | `rel_loop_2b_sq_sd1` | `aime_np_rel_loop_2b_sq_sd1` | `0` |
| <a id="run-334"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_rel_loop_4b_sq_sd1/merged.json; shard scores.json and samples`. | `rel_loop_4b_sq_sd1` | `aime_np_rel_loop_4b_sq_sd1` | `0` |
| <a id="run-335"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_F9p_sq_sd1/merged.json; shard scores.json and samples`. | `F9p_sq_sd1` | `aime_np_F9p_sq_sd1` | `0` |
| <a id="run-336"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_F27p_sq_sd2/merged.json; shard scores.json and samples`. | `F27p_sq_sd2` | `aime_np_F27p_sq_sd2` | `0` |
| <a id="run-339"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_rel_loop_4b_sq_es1/merged.json; shard scores.json and samples`. | `rel_loop_4b_sq` | `aime_np_rel_loop_4b_sq_es1` | `1` |

<a id="run-337"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_base4b_es1/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/base4b" --out "$NTDIFF_ROOT/runs/eval/aime_np_base4b_es1/s${shard}of8" --set aime --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed 1 --presence-penalty 0
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/aime_np_base4b_es1"
```

<a id="run-338"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_bud16k_base4b_es1/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/base4b" --out "$NTDIFF_ROOT/runs/eval/aime_np_bud16k_base4b_es1/s${shard}of8" --set aime --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed 1 --presence-penalty 0 --budget 16384
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/aime_np_bud16k_base4b_es1"
```

</details>

<details>
<summary>ops/v7bu_cluster.sh — 3 commands</summary>

<a id="run-1070"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_xf_smol3_3b_loopT_half/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/runs/consume/xf_smol3_3b_loopT_half/ckpt" --out "$NTDIFF_ROOT/runs/eval/aime_np_xf_smol3_3b_loopT_half/s${shard}of8" --set aime --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed 0 --presence-penalty 0
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/aime_np_xf_smol3_3b_loopT_half"
```

<a id="run-1071"></a>
**perturb_ckpt.py** — writes `$NTDIFF_ROOT/models/perm_smol3_sq`.

```bash
python "$EXPERIMENTS/limits/perturb_ckpt.py" --a "$NTDIFF_ROOT/models/smol3_3b" --b "$NTDIFF_ROOT/runs/consume/xf_smol3_3b_loopT_sq/ckpt" --seed 0 --mode ulp --cap 16 --out "$NTDIFF_ROOT/models/perm_smol3_sq"
```

<a id="run-1072"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_perm_smol3_sq/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/perm_smol3_sq" --out "$NTDIFF_ROOT/runs/eval/aime_np_perm_smol3_sq/s${shard}of8" --set aime --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed 0 --presence-penalty 0
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/aime_np_perm_smol3_sq"
```

</details>

<details>
<summary>ops/v7f_cluster.sh — 12 commands</summary>

<a id="run-2012"></a>
**subset_file.py** — writes `$NTDIFF_ROOT/runs/py/lin_source16`.

```bash
python -m ntdiff.file.subset --src "$NTDIFF_ROOT/runs/py/dumpT_loop" --k 16 --sel source --group seq --inplace 1 --out "$NTDIFF_ROOT/runs/py/lin_source16"
```

<a id="run-2013"></a>
**subset_file.py** — writes `$NTDIFF_ROOT/runs/py/lin_source64`.

```bash
python -m ntdiff.file.subset --src "$NTDIFF_ROOT/runs/py/dumpT_loop" --k 64 --sel source --group seq --inplace 1 --out "$NTDIFF_ROOT/runs/py/lin_source64"
```

<a id="run-2014"></a>
**subset_file.py** — writes `$NTDIFF_ROOT/runs/py/lin_source256`.

```bash
python -m ntdiff.file.subset --src "$NTDIFF_ROOT/runs/py/dumpT_loop" --k 256 --sel source --group seq --inplace 1 --out "$NTDIFF_ROOT/runs/py/lin_source256"
```

<a id="run-2015"></a>
**subset_file.py** — writes `$NTDIFF_ROOT/runs/py/lin_random256`.

```bash
python -m ntdiff.file.subset --src "$NTDIFF_ROOT/runs/py/dumpT_loop" --k 256 --sel random --group seq --inplace 1 --out "$NTDIFF_ROOT/runs/py/lin_random256"
```

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base2b" --tok-per-step 32768 --lr 1e-5 --warmup 10 --mb-tok 8192 --ref matched --tail 1 --segment-steps 150 --steps 300 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 1 --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-2016"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/lin16_2b`.<br>Arguments: `code/arms/wave144_lin.txt:1`. | `lin_source16` | `lin16_2b` |
| <a id="run-2017"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/lin64_2b`.<br>Arguments: `code/arms/wave144_lin.txt:2`. | `lin_source64` | `lin64_2b` |
| <a id="run-2018"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/lin256_2b`.<br>Arguments: `code/arms/wave144_lin.txt:3`. | `lin_source256` | `lin256_2b` |
| <a id="run-2019"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/linr256_2b`.<br>Arguments: `code/arms/wave144_lin.txt:4`. | `lin_random256` | `linr256_2b` |

**Repeated command — one run per table row.**

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/runs/consume/${RUN_1}/ckpt" --out "$NTDIFF_ROOT/runs/eval/${RUN_2}/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed ${SEED_1} --presence-penalty 1.5
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `SEED_1` |
|---|---|---|---|
| <a id="run-2020"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m500_lin16_2b/merged.json; shard scores.json and samples`. | `lin16_2b` | `m500_lin16_2b` | `0` |
| <a id="run-2021"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m500_lin64_2b/merged.json; shard scores.json and samples`. | `lin64_2b` | `m500_lin64_2b` | `0` |
| <a id="run-2022"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m500_lin256_2b/merged.json; shard scores.json and samples`. | `lin256_2b` | `m500_lin256_2b` | `0` |
| <a id="run-2023"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m500_linr256_2b/merged.json; shard scores.json and samples`. | `linr256_2b` | `m500_linr256_2b` | `0` |

</details>

<details>
<summary>ops/v7k_cluster.sh — 24 commands</summary>

<a id="run-2056"></a>
**subset_file.py** — writes `$NTDIFF_ROOT/runs/py/linm_source16`.

```bash
python -m ntdiff.file.subset --src "$NTDIFF_ROOT/runs/py/dumpT_loop" --k 16 --sel source --group seq --inplace 1 --mask 1 --out "$NTDIFF_ROOT/runs/py/linm_source16"
```

<a id="run-2057"></a>
**subset_file.py** — writes `$NTDIFF_ROOT/runs/py/linm_source64`.

```bash
python -m ntdiff.file.subset --src "$NTDIFF_ROOT/runs/py/dumpT_loop" --k 64 --sel source --group seq --inplace 1 --mask 1 --out "$NTDIFF_ROOT/runs/py/linm_source64"
```

<a id="run-2058"></a>
**subset_file.py** — writes `$NTDIFF_ROOT/runs/py/linm_source256`.

```bash
python -m ntdiff.file.subset --src "$NTDIFF_ROOT/runs/py/dumpT_loop" --k 256 --sel source --group seq --inplace 1 --mask 1 --out "$NTDIFF_ROOT/runs/py/linm_source256"
```

<a id="run-2059"></a>
**subset_file.py** — writes `$NTDIFF_ROOT/runs/py/linm_random256`.

```bash
python -m ntdiff.file.subset --src "$NTDIFF_ROOT/runs/py/dumpT_loop" --k 256 --sel random --group seq --inplace 1 --mask 1 --out "$NTDIFF_ROOT/runs/py/linm_random256"
```

**Repeated command — one run per table row.**

```bash
python -m ntdiff.file.subset --src "$NTDIFF_ROOT/runs/py/${RUN_1}" --k 4 --sel source --inplace 1 --mask 1 --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-2060"></a> **subset_file.py** — writes `$NTDIFF_ROOT/runs/py/inpm_source4_ruleA`. | `rld_raw_ruleA` | `inpm_source4_ruleA` |
| <a id="run-2061"></a> **subset_file.py** — writes `$NTDIFF_ROOT/runs/py/inpm_source4_rndA`. | `rld_raw_rndA` | `inpm_source4_rndA` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.file.subset --src "$NTDIFF_ROOT/runs/py/${RUN_1}" --k 64 --sel source --inplace 1 --mask 1 --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-2062"></a> **subset_file.py** — writes `$NTDIFF_ROOT/runs/py/inpm_source64_ruleA`. | `rld_raw_ruleA` | `inpm_source64_ruleA` |
| <a id="run-2063"></a> **subset_file.py** — writes `$NTDIFF_ROOT/runs/py/inpm_source64_rndA`. | `rld_raw_rndA` | `inpm_source64_rndA` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base2b" --tok-per-step 32768 --lr 1e-5 --warmup 10 --mb-tok 8192 --ref matched --tail 1 --segment-steps 150 --steps 300 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 1 --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-2064"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/linm16_2b`.<br>Arguments: `code/arms/wave147_linm.txt:1`. | `linm_source16` | `linm16_2b` |
| <a id="run-2065"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/linm64_2b`.<br>Arguments: `code/arms/wave147_linm.txt:2`. | `linm_source64` | `linm64_2b` |
| <a id="run-2066"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/linm256_2b`.<br>Arguments: `code/arms/wave147_linm.txt:3`. | `linm_source256` | `linm256_2b` |
| <a id="run-2067"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/linmr256_2b`.<br>Arguments: `code/arms/wave147_linm.txt:4`. | `linm_random256` | `linmr256_2b` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base" --steps 300 --tok-per-step 32768 --lr 1e-5 --warmup 10 --ref matched --segment-steps 150 --tail 1 --alphas 1 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-2068"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/inpm4_rule_08`.<br>Arguments: `code/arms/wave147_inpm.txt:1`. | `inpm_source4_ruleA` | `inpm4_rule_08` |
| <a id="run-2069"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/inpm4_rnd_08`.<br>Arguments: `code/arms/wave147_inpm.txt:2`. | `inpm_source4_rndA` | `inpm4_rnd_08` |
| <a id="run-2070"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/inpm64_rule_08`.<br>Arguments: `code/arms/wave147_inpm.txt:3`. | `inpm_source64_ruleA` | `inpm64_rule_08` |
| <a id="run-2071"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/inpm64_rnd_08`.<br>Arguments: `code/arms/wave147_inpm.txt:4`. | `inpm_source64_rndA` | `inpm64_rnd_08` |

**Repeated command — one run per table row.**

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/runs/consume/${RUN_1}/ckpt" --out "$NTDIFF_ROOT/runs/eval/${RUN_2}/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed ${SEED_1} --presence-penalty 1.5
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `SEED_1` |
|---|---|---|---|
| <a id="run-2072"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m500_linm16_2b/merged.json; shard scores.json and samples`. | `linm16_2b` | `m500_linm16_2b` | `0` |
| <a id="run-2073"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m500_linm64_2b/merged.json; shard scores.json and samples`. | `linm64_2b` | `m500_linm64_2b` | `0` |
| <a id="run-2074"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m500_linm256_2b/merged.json; shard scores.json and samples`. | `linm256_2b` | `m500_linm256_2b` | `0` |
| <a id="run-2075"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m500_linmr256_2b/merged.json; shard scores.json and samples`. | `linmr256_2b` | `m500_linmr256_2b` | `0` |

<a id="run-2076"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/genH_v7km_1`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "inpm4_rule_08=model:$NTDIFF_ROOT/runs/consume/inpm4_rule_08/ckpt+inpm4_rnd_08=model:$NTDIFF_ROOT/runs/consume/inpm4_rnd_08/ckpt+inpm64_rule_08=model:$NTDIFF_ROOT/runs/consume/inpm64_rule_08/ckpt+inpm64_rnd_08=model:$NTDIFF_ROOT/runs/consume/inpm64_rnd_08/ckpt" --facts facts_ruleH.json --out "$NTDIFF_ROOT/runs/py/genH_v7km_1"
```

<a id="run-2077"></a>
**rule_eval.py** — writes `$NTDIFF_ROOT/runs/py/rule_eval_v7km`.

```bash
python -m ntdiff.eval.facts --dirs "$NTDIFF_ROOT/runs/py/genH_v7km_1" --out "$NTDIFF_ROOT/runs/py/rule_eval_v7km"
```

<a id="run-2078"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_v7km_rz/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "inpm4_rule_08=$NTDIFF_ROOT/runs/consume/inpm4_rule_08/ckpt+inpm64_rule_08=$NTDIFF_ROOT/runs/consume/inpm64_rule_08/ckpt" --facts facts_rule.json --out "$NTDIFF_ROOT/runs/py/efE_v7km_rz/evals.json"
```

<a id="run-2079"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_v7km_dz/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "inpm4_rnd_08=$NTDIFF_ROOT/runs/consume/inpm4_rnd_08/ckpt+inpm64_rnd_08=$NTDIFF_ROOT/runs/consume/inpm64_rnd_08/ckpt" --facts facts_rnd.json --out "$NTDIFF_ROOT/runs/py/efE_v7km_dz/evals.json"
```

</details>

<details>
<summary>ops/v7n_cluster.sh — 9 commands</summary>

<a id="run-2080"></a>
**subset_file.py** — writes `$NTDIFF_ROOT/runs/py/linm_random16`.

```bash
python -m ntdiff.file.subset --src "$NTDIFF_ROOT/runs/py/dumpT_loop" --k 16 --sel random --group seq --inplace 1 --mask 1 --out "$NTDIFF_ROOT/runs/py/linm_random16"
```

<a id="run-2081"></a>
**subset_file.py** — writes `$NTDIFF_ROOT/runs/py/linm_random64`.

```bash
python -m ntdiff.file.subset --src "$NTDIFF_ROOT/runs/py/dumpT_loop" --k 64 --sel random --group seq --inplace 1 --mask 1 --out "$NTDIFF_ROOT/runs/py/linm_random64"
```

<a id="run-2082"></a>
**subset_file.py** — writes `$NTDIFF_ROOT/runs/py/linm_random256_s1`.

```bash
python -m ntdiff.file.subset --src "$NTDIFF_ROOT/runs/py/dumpT_loop" --k 256 --sel random --seed 1 --group seq --inplace 1 --mask 1 --out "$NTDIFF_ROOT/runs/py/linm_random256_s1"
```

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base2b" --tok-per-step 32768 --lr 1e-5 --warmup 10 --mb-tok 8192 --ref matched --tail 1 --segment-steps 150 --steps 300 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 1 --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-2083"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/linmr16_2b`.<br>Arguments: `code/arms/wave148_linmr.txt:1`. | `linm_random16` | `linmr16_2b` |
| <a id="run-2084"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/linmr64_2b`.<br>Arguments: `code/arms/wave148_linmr.txt:2`. | `linm_random64` | `linmr64_2b` |
| <a id="run-2085"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/linmr256s1_2b`.<br>Arguments: `code/arms/wave148_linmr.txt:3`. | `linm_random256_s1` | `linmr256s1_2b` |

**Repeated command — one run per table row.**

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/runs/consume/${RUN_1}/ckpt" --out "$NTDIFF_ROOT/runs/eval/${RUN_2}/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed ${SEED_1} --presence-penalty 1.5
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `SEED_1` |
|---|---|---|---|
| <a id="run-2086"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m500_linmr16_2b/merged.json; shard scores.json and samples`. | `linmr16_2b` | `m500_linmr16_2b` | `0` |
| <a id="run-2087"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m500_linmr64_2b/merged.json; shard scores.json and samples`. | `linmr64_2b` | `m500_linmr64_2b` | `0` |
| <a id="run-2088"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m500_linmr256s1_2b/merged.json; shard scores.json and samples`. | `linmr256s1_2b` | `m500_linmr256s1_2b` | `0` |

</details>

<details>
<summary>ops/v7cp_cluster.sh — 14 commands</summary>

**Repeated command — one run per table row.**

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/runs/consume/${RUN_1}/ckpt" --out "$NTDIFF_ROOT/runs/eval/${RUN_2}/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed ${SEED_1} --presence-penalty 0 --logit-bias "$NTDIFF_ROOT/runs/py/${RUN_3}/nowait_bias.json"
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `RUN_3` | `SEED_1` |
|---|---|---|---|---|
| <a id="run-2176"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_nowait_rel_loop_2b_sq/merged.json; shard scores.json and samples`. | `rel_loop_2b_sq` | `m5np_nowait_rel_loop_2b_sq` | `nowait` | `0` |
| <a id="run-2179"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_nowait_rel_loop_4b_sq/merged.json; shard scores.json and samples`. | `rel_loop_4b_sq` | `m5np_nowait_rel_loop_4b_sq` | `nowait` | `0` |
| <a id="run-2182"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_nowait_F9p_sq/merged.json; shard scores.json and samples`. | `F9p_sq` | `m5np_nowait_F9p_sq` | `nowait` | `0` |
| <a id="run-2185"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_nowait_F27p_sq/merged.json; shard scores.json and samples`. | `F27p_sq` | `m5np_nowait_F27p_sq` | `nowait` | `0` |

**Repeated command — one run per table row.**

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/runs/consume/${RUN_1}/ckpt" --out "$NTDIFF_ROOT/runs/eval/${RUN_2}/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed ${SEED_1} --presence-penalty 1.5 --logit-bias "$NTDIFF_ROOT/runs/py/${RUN_3}/nowait_bias.json"
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `RUN_3` | `SEED_1` |
|---|---|---|---|---|
| <a id="run-2177"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5_nowait_rel_loop_2b_sq/merged.json; shard scores.json and samples`. | `rel_loop_2b_sq` | `m5_nowait_rel_loop_2b_sq` | `nowait` | `0` |
| <a id="run-2180"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5_nowait_rel_loop_4b_sq/merged.json; shard scores.json and samples`. | `rel_loop_4b_sq` | `m5_nowait_rel_loop_4b_sq` | `nowait` | `0` |
| <a id="run-2183"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5_nowait_F9p_sq/merged.json; shard scores.json and samples`. | `F9p_sq` | `m5_nowait_F9p_sq` | `nowait` | `0` |
| <a id="run-2186"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5_nowait_F27p_sq/merged.json; shard scores.json and samples`. | `F27p_sq` | `m5_nowait_F27p_sq` | `nowait` | `0` |

**Repeated command — one run per table row.**

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/runs/consume/${RUN_1}/ckpt" --out "$NTDIFF_ROOT/runs/eval/${RUN_2}/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed ${SEED_1} --presence-penalty 1.5 --budget 8192
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `SEED_1` |
|---|---|---|---|
| <a id="run-2178"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5_bud8k_rel_loop_2b_sq/merged.json; shard scores.json and samples`. | `rel_loop_2b_sq` | `m5_bud8k_rel_loop_2b_sq` | `0` |
| <a id="run-2181"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5_bud8k_rel_loop_4b_sq/merged.json; shard scores.json and samples`. | `rel_loop_4b_sq` | `m5_bud8k_rel_loop_4b_sq` | `0` |
| <a id="run-2184"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5_bud8k_F9p_sq/merged.json; shard scores.json and samples`. | `F9p_sq` | `m5_bud8k_F9p_sq` | `0` |
| <a id="run-2187"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5_bud8k_F27p_sq/merged.json; shard scores.json and samples`. | `F27p_sq` | `m5_bud8k_F27p_sq` | `0` |

<a id="run-2188"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5_bud8k_base9b/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/base9b" --out "$NTDIFF_ROOT/runs/eval/m5_bud8k_base9b/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed 0 --presence-penalty 1.5 --budget 8192
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/m5_bud8k_base9b"
```

<a id="run-2189"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5_bud8k_base27b/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/base27b" --out "$NTDIFF_ROOT/runs/eval/m5_bud8k_base27b/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed 0 --presence-penalty 1.5 --budget 8192
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/m5_bud8k_base27b"
```

</details>

