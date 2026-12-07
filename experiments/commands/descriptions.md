<a id="descriptions"></a>
# Short descriptions

Compressing a diff to a bias and four numbers: vocabulary bias and copy rule; repetition analysis. Waves: C48, C53, C56/C57/C60/C61/C63. Notebook lines (internal identifiers): 6757, 6824–7019. GPU to fit bias and train; repetition analysis CPU with saved file.

[Study index and environment](../README.md)

Each entry names its original job; an `arms` line names the exact argument file and line when applicable. Job provenance names are paths relative to the private research trial, retained as identifiers; they are not dependencies on that private checkout. Commands below refer only to the public code and the local artifact layout. Outputs shown are the run's output root or principal result; additional side effects such as fact lists and model directories are listed in the module docstrings.

For grouped commands, substitute each `${RUN_n}` / `${SEED_n}` with the literal value in one table row before running. Each row is one original command; outputs and arms provenance remain beside it. Other shell variables retain their usual meaning. Commands with other argument differences stay separate.

<details>
<summary>ops/v7co_cluster.sh — 8 commands</summary>

<a id="run-385"></a>
**fit_bias.py** — writes `$NTDIFF_ROOT/runs/py/fitb4_p50c`.

```bash
python -m ntdiff.describe.bias --edit p50c --data "$NTDIFF_ROOT/runs/gen/mixsel_p50c_kl/gen.jsonl" --bins 4 --out "$NTDIFF_ROOT/runs/py/fitb4_p50c"
```

**Repeated command — one run per table row.**

```bash
python -m ntdiff.file.write --edit base --orig base --edit-bias "$NTDIFF_ROOT/runs/py/${RUN_1}/bias.npy" --data "$NTDIFF_ROOT/runs/gen/${RUN_2}/gen.jsonl" --carrier chat --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/${RUN_3}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `RUN_3` |
|---|---|---|---|
| <a id="run-386"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/dumpT_loopbias4`. | `fitb4_p50c` | `mixsel_p50c_kl` | `dumpT_loopbias4` |
| <a id="run-388"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/dumpT_loopbias16`. | `fitb16_p50c` | `mixsel_p50c_kl` | `dumpT_loopbias16` |

<a id="run-387"></a>
**fit_bias.py** — writes `$NTDIFF_ROOT/runs/py/fitb16_p50c`.

```bash
python -m ntdiff.describe.bias --edit p50c --data "$NTDIFF_ROOT/runs/gen/mixsel_p50c_kl/gen.jsonl" --bins 16 --out "$NTDIFF_ROOT/runs/py/fitb16_p50c"
```

<a id="run-389"></a>
**measure_recipient_kl.py** — writes `$NTDIFF_ROOT/runs/py/rkl2_base2b/kl.json`.

```bash
python -m ntdiff.controls.recipient_kl --init "$NTDIFF_ROOT/models/base2b" --files "$NTDIFF_ROOT/runs/py/dumpT_loop+$NTDIFF_ROOT/runs/py/dumpT_loopbias+$NTDIFF_ROOT/runs/py/dumpT_loopbias4+$NTDIFF_ROOT/runs/py/dumpT_loopbias16" --ref-file "$NTDIFF_ROOT/runs/py/dumpT_loop" --out "$NTDIFF_ROOT/runs/py/rkl2_base2b/kl.json" --tail 1
```

<a id="run-390"></a>
**measure_recipient_kl.py** — writes `$NTDIFF_ROOT/runs/py/rkl2_base4b/kl.json`.

```bash
python -m ntdiff.controls.recipient_kl --init "$NTDIFF_ROOT/models/base4b" --files "$NTDIFF_ROOT/runs/py/dumpT_loop+$NTDIFF_ROOT/runs/py/dumpT_loopbias+$NTDIFF_ROOT/runs/py/dumpT_loopbias4+$NTDIFF_ROOT/runs/py/dumpT_loopbias16" --ref-file "$NTDIFF_ROOT/runs/py/dumpT_loop" --out "$NTDIFF_ROOT/runs/py/rkl2_base4b/kl.json" --tail 1
```

<a id="run-391"></a>
**measure_recipient_kl.py** — writes `$NTDIFF_ROOT/runs/py/rkl2_base9b/kl.json`.

```bash
python -m ntdiff.controls.recipient_kl --init "$NTDIFF_ROOT/models/base9b" --files "$NTDIFF_ROOT/runs/py/dumpT_loop+$NTDIFF_ROOT/runs/py/dumpT_loopbias+$NTDIFF_ROOT/runs/py/dumpT_loopbias4+$NTDIFF_ROOT/runs/py/dumpT_loopbias16" --ref-file "$NTDIFF_ROOT/runs/py/dumpT_loop" --out "$NTDIFF_ROOT/runs/py/rkl2_base9b/kl.json" --tail 1
```

<a id="run-392"></a>
**measure_recipient_kl.py** — writes `$NTDIFF_ROOT/runs/py/rkl2_base27b/kl.json`.

```bash
python -m ntdiff.controls.recipient_kl --init "$NTDIFF_ROOT/models/base27b" --files "$NTDIFF_ROOT/runs/py/dumpT_loop+$NTDIFF_ROOT/runs/py/dumpT_loopbias+$NTDIFF_ROOT/runs/py/dumpT_loopbias4+$NTDIFF_ROOT/runs/py/dumpT_loopbias16" --ref-file "$NTDIFF_ROOT/runs/py/dumpT_loop" --out "$NTDIFF_ROOT/runs/py/rkl2_base27b/kl.json" --tail 1
```

</details>

<details>
<summary>ops/v7cq_cluster.sh — 28 commands</summary>

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base2b" --steps 300 --tok-per-step 32768 --warmup 10 --mb-tok 8192 --ref matched --tail 1 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 1 --lr 7e-6 --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-393"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/bb4_2b_a1`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7cq_s2b.txt:1`. | `dumpT_loopbias4` | `bb4_2b_a1` |
| <a id="run-395"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/bb16_2b_a1`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7cq_s2b.txt:3`. | `dumpT_loopbias16` | `bb16_2b_a1` |

<a id="run-394"></a>
**consume.py** — writes `$NTDIFF_ROOT/runs/consume/bb4_2b_m`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7cq_s2b.txt:2`.

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base2b" --steps 300 --tok-per-step 32768 --warmup 10 --mb-tok 8192 --ref matched --tail 1 --files "$NTDIFF_ROOT/runs/py/dumpT_loopbias4" --alphas 1.162 --lr 7e-6 --out "$NTDIFF_ROOT/runs/consume/bb4_2b_m"
```

<a id="run-396"></a>
**consume.py** — writes `$NTDIFF_ROOT/runs/consume/bb16_2b_m`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7cq_s2b.txt:4`.

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base2b" --steps 300 --tok-per-step 32768 --warmup 10 --mb-tok 8192 --ref matched --tail 1 --files "$NTDIFF_ROOT/runs/py/dumpT_loopbias16" --alphas 1.15 --lr 7e-6 --out "$NTDIFF_ROOT/runs/consume/bb16_2b_m"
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
| <a id="run-397"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_bb4_2b_a1/merged.json; shard scores.json and samples`. | `bb4_2b_a1` | `m5np_bb4_2b_a1` | `0` |
| <a id="run-398"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_bb4_2b_m/merged.json; shard scores.json and samples`. | `bb4_2b_m` | `m5np_bb4_2b_m` | `0` |
| <a id="run-399"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_bb16_2b_a1/merged.json; shard scores.json and samples`. | `bb16_2b_a1` | `m5np_bb16_2b_a1` | `0` |
| <a id="run-400"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_bb16_2b_m/merged.json; shard scores.json and samples`. | `bb16_2b_m` | `m5np_bb16_2b_m` | `0` |
| <a id="run-403"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_bb4_4b_a1/merged.json; shard scores.json and samples`. | `bb4_4b_a1` | `m5np_bb4_4b_a1` | `0` |
| <a id="run-404"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_bb4_4b_m/merged.json; shard scores.json and samples`. | `bb4_4b_m` | `m5np_bb4_4b_m` | `0` |
| <a id="run-407"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_bb16_4b_a1/merged.json; shard scores.json and samples`. | `bb16_4b_a1` | `m5np_bb16_4b_a1` | `0` |
| <a id="run-408"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_bb16_4b_m/merged.json; shard scores.json and samples`. | `bb16_4b_m` | `m5np_bb16_4b_m` | `0` |
| <a id="run-410"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_bb4_9b_a1/merged.json; shard scores.json and samples`. | `bb4_9b_a1` | `m5np_bb4_9b_a1` | `0` |
| <a id="run-412"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_bb4_9b_m/merged.json; shard scores.json and samples`. | `bb4_9b_m` | `m5np_bb4_9b_m` | `0` |
| <a id="run-414"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_bb16_9b_a1/merged.json; shard scores.json and samples`. | `bb16_9b_a1` | `m5np_bb16_9b_a1` | `0` |
| <a id="run-416"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_bb16_9b_m/merged.json; shard scores.json and samples`. | `bb16_9b_m` | `m5np_bb16_9b_m` | `0` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base4b" --steps 300 --tok-per-step 32768 --warmup 10 --mb-tok 2048 --chunk 512 --ref matched --tail 1 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 1 --lr 6.3e-6 --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-401"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/bb4_4b_a1`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7cq_s4b_b4.txt:1`. | `dumpT_loopbias4` | `bb4_4b_a1` |
| <a id="run-405"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/bb16_4b_a1`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7cq_s4b_b16.txt:1`. | `dumpT_loopbias16` | `bb16_4b_a1` |

<a id="run-402"></a>
**consume.py** — writes `$NTDIFF_ROOT/runs/consume/bb4_4b_m`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7cq_s4b_b4.txt:2`.

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base4b" --steps 300 --tok-per-step 32768 --warmup 10 --mb-tok 2048 --chunk 512 --ref matched --tail 1 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/dumpT_loopbias4" --alphas 1.208 --lr 6.3e-6 --out "$NTDIFF_ROOT/runs/consume/bb4_4b_m"
```

<a id="run-406"></a>
**consume.py** — writes `$NTDIFF_ROOT/runs/consume/bb16_4b_m`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7cq_s4b_b16.txt:2`.

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base4b" --steps 300 --tok-per-step 32768 --warmup 10 --mb-tok 2048 --chunk 512 --ref matched --tail 1 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/dumpT_loopbias16" --alphas 1.193 --lr 6.3e-6 --out "$NTDIFF_ROOT/runs/consume/bb16_4b_m"
```

**Repeated command — one run per table row.**

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/base9b" --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --tail 1 --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 1 --lr 5e-6 --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-409"></a> **consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/bb4_9b_a1`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_bb4_9b_a1.txt:1`. | `dumpT_loopbias4` | `bb4_9b_a1` |
| <a id="run-413"></a> **consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/bb16_9b_a1`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_bb16_9b_a1.txt:1`. | `dumpT_loopbias16` | `bb16_9b_a1` |

<a id="run-411"></a>
**consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/bb4_9b_m`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_bb4_9b_m.txt:1`.

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/base9b" --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --tail 1 --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/dumpT_loopbias4" --alphas 1.236 --lr 5e-6 --out "$NTDIFF_ROOT/runs/consume/bb4_9b_m"
```

<a id="run-415"></a>
**consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/bb16_9b_m`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_bb16_9b_m.txt:1`.

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/base9b" --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --tail 1 --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/dumpT_loopbias16" --alphas 1.228 --lr 5e-6 --out "$NTDIFF_ROOT/runs/consume/bb16_9b_m"
```

**Repeated command — one run per table row.**

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/base27b" --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --tail 1 --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 1 --lr 4.5e-6 --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-417"></a> **consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/bb4_27b_a1`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_bb4_27b_a1.txt:1`. | `dumpT_loopbias4` | `bb4_27b_a1` |
| <a id="run-419"></a> **consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/bb16_27b_a1`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_bb16_27b_a1.txt:1`. | `dumpT_loopbias16` | `bb16_27b_a1` |

<a id="run-418"></a>
**consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/bb4_27b_m`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_bb4_27b_m.txt:1`.

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/base27b" --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --tail 1 --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/dumpT_loopbias4" --alphas 1.312 --lr 4.5e-6 --out "$NTDIFF_ROOT/runs/consume/bb4_27b_m"
```

<a id="run-420"></a>
**consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/bb16_27b_m`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_bb16_27b_m.txt:1`.

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/base27b" --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --tail 1 --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/dumpT_loopbias16" --alphas 1.302 --lr 4.5e-6 --out "$NTDIFF_ROOT/runs/consume/bb16_27b_m"
```

</details>

<details>
<summary>ops/v7ct_cluster.sh — 40 commands</summary>

<a id="run-458"></a>
**fit_bias.py** — writes `$NTDIFF_ROOT/runs/py/fitb2r_p50c`.

```bash
python -m ntdiff.describe.bias --edit p50c --data "$NTDIFF_ROOT/runs/gen/mixsel_p50c_rand/gen.jsonl" --edges 0.0944 --out "$NTDIFF_ROOT/runs/py/fitb2r_p50c"
```

**Repeated command — one run per table row.**

```bash
python -m ntdiff.file.write --edit base --orig base --edit-bias "$NTDIFF_ROOT/runs/py/${RUN_1}/bias.npy" --data "$NTDIFF_ROOT/runs/gen/${RUN_2}/gen.jsonl" --carrier chat --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/${RUN_3}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `RUN_3` |
|---|---|---|---|
| <a id="run-459"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/dumpT_loopbias2r`. | `fitb2r_p50c` | `mixsel_p50c_rand` | `dumpT_loopbias2r` |
| <a id="run-461"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/dumpT_loopbiasr`. | `fitb1r_p50c` | `mixsel_p50c_rand` | `dumpT_loopbiasr` |

<a id="run-460"></a>
**fit_bias.py** — writes `$NTDIFF_ROOT/runs/py/fitb1r_p50c`.

```bash
python -m ntdiff.describe.bias --edit p50c --data "$NTDIFF_ROOT/runs/gen/mixsel_p50c_rand/gen.jsonl" --out "$NTDIFF_ROOT/runs/py/fitb1r_p50c"
```

<a id="run-462"></a>
**measure_recipient_kl.py** — writes `$NTDIFF_ROOT/runs/py/rkl5_base2b/kl.json`.

```bash
python -m ntdiff.controls.recipient_kl --init "$NTDIFF_ROOT/models/base2b" --files "$NTDIFF_ROOT/runs/py/dumpT_loop_rand+$NTDIFF_ROOT/runs/py/dumpT_loopbias2r+$NTDIFF_ROOT/runs/py/dumpT_loopbiasr" --ref-file "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --out "$NTDIFF_ROOT/runs/py/rkl5_base2b/kl.json" --tail 1
```

<a id="run-463"></a>
**measure_recipient_kl.py** — writes `$NTDIFF_ROOT/runs/py/rkl5_base4b/kl.json`.

```bash
python -m ntdiff.controls.recipient_kl --init "$NTDIFF_ROOT/models/base4b" --files "$NTDIFF_ROOT/runs/py/dumpT_loop_rand+$NTDIFF_ROOT/runs/py/dumpT_loopbias2r+$NTDIFF_ROOT/runs/py/dumpT_loopbiasr" --ref-file "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --out "$NTDIFF_ROOT/runs/py/rkl5_base4b/kl.json" --tail 1
```

<a id="run-464"></a>
**measure_recipient_kl.py** — writes `$NTDIFF_ROOT/runs/py/rkl5_base9b/kl.json`.

```bash
python -m ntdiff.controls.recipient_kl --init "$NTDIFF_ROOT/models/base9b" --files "$NTDIFF_ROOT/runs/py/dumpT_loop_rand+$NTDIFF_ROOT/runs/py/dumpT_loopbias2r+$NTDIFF_ROOT/runs/py/dumpT_loopbiasr" --ref-file "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --out "$NTDIFF_ROOT/runs/py/rkl5_base9b/kl.json" --tail 1
```

<a id="run-465"></a>
**measure_recipient_kl.py** — writes `$NTDIFF_ROOT/runs/py/rkl5_base27b/kl.json`.

```bash
python -m ntdiff.controls.recipient_kl --init "$NTDIFF_ROOT/models/base27b" --files "$NTDIFF_ROOT/runs/py/dumpT_loop_rand+$NTDIFF_ROOT/runs/py/dumpT_loopbias2r+$NTDIFF_ROOT/runs/py/dumpT_loopbiasr" --ref-file "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --out "$NTDIFF_ROOT/runs/py/rkl5_base27b/kl.json" --tail 1
```

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base2b" --steps 300 --tok-per-step 32768 --warmup 10 --mb-tok 8192 --ref matched --tail 1 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 1 --lr 7e-6 --seed ${SEED_1} --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `SEED_1` |
|---|---|---|---|
| <a id="run-466"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rrand_2b_sd1`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7ct_s2b_a.txt:1`. | `dumpT_loop_rand` | `rrand_2b_sd1` | `1` |
| <a id="run-467"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/bb4r_2b_sd1`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7ct_s2b_a.txt:2`. | `dumpT_loopbias4r` | `bb4r_2b_sd1` | `1` |

<a id="run-468"></a>
**consume.py** — writes `$NTDIFF_ROOT/runs/consume/bb4_2b_a075`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7ct_s2b_a.txt:3`.

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base2b" --steps 300 --tok-per-step 32768 --warmup 10 --mb-tok 8192 --ref matched --tail 1 --files "$NTDIFF_ROOT/runs/py/dumpT_loopbias4" --alphas 0.75 --lr 7e-6 --out "$NTDIFF_ROOT/runs/consume/bb4_2b_a075"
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
| <a id="run-469"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rrand_2b_sd1/merged.json; shard scores.json and samples`. | `rrand_2b_sd1` | `m5np_rrand_2b_sd1` | `0` |
| <a id="run-470"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_bb4r_2b_sd1/merged.json; shard scores.json and samples`. | `bb4r_2b_sd1` | `m5np_bb4r_2b_sd1` | `0` |
| <a id="run-471"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_bb4_2b_a075/merged.json; shard scores.json and samples`. | `bb4_2b_a075` | `m5np_bb4_2b_a075` | `0` |
| <a id="run-474"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_bb4r_2b_a15/merged.json; shard scores.json and samples`. | `bb4r_2b_a15` | `m5np_bb4r_2b_a15` | `0` |
| <a id="run-475"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_bb4r_2b_a2/merged.json; shard scores.json and samples`. | `bb4r_2b_a2` | `m5np_bb4r_2b_a2` | `0` |
| <a id="run-478"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_bb2r_2b/merged.json; shard scores.json and samples`. | `bb2r_2b` | `m5np_bb2r_2b` | `0` |
| <a id="run-479"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_lbr_2b/merged.json; shard scores.json and samples`. | `lbr_2b` | `m5np_lbr_2b` | `0` |
| <a id="run-482"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rrand_4b_sd1/merged.json; shard scores.json and samples`. | `rrand_4b_sd1` | `m5np_rrand_4b_sd1` | `0` |
| <a id="run-483"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_bb4r_4b_sd1/merged.json; shard scores.json and samples`. | `bb4r_4b_sd1` | `m5np_bb4r_4b_sd1` | `0` |
| <a id="run-485"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_bb4_4b_a075/merged.json; shard scores.json and samples`. | `bb4_4b_a075` | `m5np_bb4_4b_a075` | `0` |
| <a id="run-488"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_bb2r_4b/merged.json; shard scores.json and samples`. | `bb2r_4b` | `m5np_bb2r_4b` | `0` |
| <a id="run-489"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_lbr_4b/merged.json; shard scores.json and samples`. | `lbr_4b` | `m5np_lbr_4b` | `0` |
| <a id="run-491"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_bb2r_9b/merged.json; shard scores.json and samples`. | `bb2r_9b` | `m5np_bb2r_9b` | `0` |
| <a id="run-493"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_lbr_9b/merged.json; shard scores.json and samples`. | `lbr_9b` | `m5np_lbr_9b` | `0` |
| <a id="run-495"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_bb2r_27b/merged.json; shard scores.json and samples`. | `bb2r_27b` | `m5np_bb2r_27b` | `0` |
| <a id="run-497"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_lbr_27b/merged.json; shard scores.json and samples`. | `lbr_27b` | `m5np_lbr_27b` | `0` |

<a id="run-472"></a>
**consume.py** — writes `$NTDIFF_ROOT/runs/consume/bb4r_2b_a15`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7ct_s2b_b.txt:1`.

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base2b" --steps 300 --tok-per-step 32768 --warmup 10 --mb-tok 8192 --ref matched --tail 1 --files "$NTDIFF_ROOT/runs/py/dumpT_loopbias4r" --alphas 1.5 --lr 7e-6 --out "$NTDIFF_ROOT/runs/consume/bb4r_2b_a15"
```

<a id="run-473"></a>
**consume.py** — writes `$NTDIFF_ROOT/runs/consume/bb4r_2b_a2`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7ct_s2b_b.txt:2`.

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base2b" --steps 300 --tok-per-step 32768 --warmup 10 --mb-tok 8192 --ref matched --tail 1 --files "$NTDIFF_ROOT/runs/py/dumpT_loopbias4r" --alphas 2 --lr 7e-6 --out "$NTDIFF_ROOT/runs/consume/bb4r_2b_a2"
```

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base2b" --steps 300 --tok-per-step 32768 --warmup 10 --mb-tok 8192 --ref matched --tail 1 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 1 --lr 7e-6 --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-476"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/bb2r_2b`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7ct_s2b_c.txt:1`. | `dumpT_loopbias2r` | `bb2r_2b` |
| <a id="run-477"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/lbr_2b`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7ct_s2b_c.txt:2`. | `dumpT_loopbiasr` | `lbr_2b` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base4b" --steps 300 --tok-per-step 32768 --warmup 10 --mb-tok 2048 --chunk 512 --ref matched --tail 1 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 1 --lr 6.3e-6 --seed ${SEED_1} --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `SEED_1` |
|---|---|---|---|
| <a id="run-480"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rrand_4b_sd1`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7ct_s4b_a.txt:1`. | `dumpT_loop_rand` | `rrand_4b_sd1` | `1` |
| <a id="run-481"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/bb4r_4b_sd1`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7ct_s4b_a.txt:2`. | `dumpT_loopbias4r` | `bb4r_4b_sd1` | `1` |

<a id="run-484"></a>
**consume.py** — writes `$NTDIFF_ROOT/runs/consume/bb4_4b_a075`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7ct_s4b_b.txt:1`.

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base4b" --steps 300 --tok-per-step 32768 --warmup 10 --mb-tok 2048 --chunk 512 --ref matched --tail 1 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/dumpT_loopbias4" --alphas 0.75 --lr 6.3e-6 --out "$NTDIFF_ROOT/runs/consume/bb4_4b_a075"
```

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base4b" --steps 300 --tok-per-step 32768 --warmup 10 --mb-tok 2048 --chunk 512 --ref matched --tail 1 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 1 --lr 6.3e-6 --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-486"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/bb2r_4b`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7ct_s4b_c.txt:1`. | `dumpT_loopbias2r` | `bb2r_4b` |
| <a id="run-487"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/lbr_4b`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7ct_s4b_c.txt:2`. | `dumpT_loopbiasr` | `lbr_4b` |

**Repeated command — one run per table row.**

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/base9b" --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --tail 1 --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 1 --lr 5e-6 --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-490"></a> **consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/bb2r_9b`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_bb2r_9b.txt:1`. | `dumpT_loopbias2r` | `bb2r_9b` |
| <a id="run-492"></a> **consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/lbr_9b`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_lbr_9b.txt:1`. | `dumpT_loopbiasr` | `lbr_9b` |

**Repeated command — one run per table row.**

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/base27b" --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --tail 1 --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 1 --lr 4.5e-6 --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-494"></a> **consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/bb2r_27b`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_bb2r_27b.txt:1`. | `dumpT_loopbias2r` | `bb2r_27b` |
| <a id="run-496"></a> **consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/lbr_27b`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_lbr_27b.txt:1`. | `dumpT_loopbiasr` | `lbr_27b` |

</details>

<details>
<summary>ops/v7cu_cluster.sh — 1 commands</summary>

<a id="run-498"></a>
**analysis_copy.py** — writes `$NTDIFF_ROOT/runs/py/copy_p50c_r2/copy.json`.

```bash
python "$EXPERIMENTS/descriptions/analysis_copy.py" --files "$NTDIFF_ROOT/runs/py/dumpT_loop_rand+$NTDIFF_ROOT/runs/py/dumpT_loop+$NTDIFF_ROOT/runs/py/dumpT_loopbias4r+$NTDIFF_ROOT/runs/py/dumpT_loopbias4+$NTDIFF_ROOT/runs/py/dumpT_loopbias2+$NTDIFF_ROOT/runs/py/dumpT_loopbias" --out "$NTDIFF_ROOT/runs/py/copy_p50c_r2/copy.json"
```

</details>

<details>
<summary>ops/v7cv_cluster.sh — 20 commands</summary>

<a id="run-499"></a>
**fit_bias.py** — writes `$NTDIFF_ROOT/runs/py/fitbb4rc`.

```bash
python -m ntdiff.describe.bias --edit p50c --data "$NTDIFF_ROOT/runs/gen/mixsel_p50c_rand/gen.jsonl" --bins 4 --tok-rule copy --no-b 0 --out "$NTDIFF_ROOT/runs/py/fitbb4rc"
```

**Repeated command — one run per table row.**

```bash
python -m ntdiff.file.write --edit base --orig base --edit-bias "$NTDIFF_ROOT/runs/py/${RUN_1}/bias.npy" --edit-tokrule "$NTDIFF_ROOT/runs/py/${RUN_1}/gamma.npy" --tok-rule copy --data "$NTDIFF_ROOT/runs/gen/${RUN_2}/gen.jsonl" --carrier chat --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/${RUN_3}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `RUN_3` |
|---|---|---|---|
| <a id="run-500"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/dumpT_loopbb4rc`. | `fitbb4rc` | `mixsel_p50c_rand` | `dumpT_loopbb4rc` |
| <a id="run-504"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/dumpT_loopcr`. | `fitcr` | `mixsel_p50c_rand` | `dumpT_loopcr` |

<a id="run-501"></a>
**fit_bias.py** — writes `$NTDIFF_ROOT/runs/py/fitbb4ra`.

```bash
python -m ntdiff.describe.bias --edit p50c --data "$NTDIFF_ROOT/runs/gen/mixsel_p50c_rand/gen.jsonl" --bins 4 --tok-rule argmax --no-b 0 --out "$NTDIFF_ROOT/runs/py/fitbb4ra"
```

<a id="run-502"></a>
**dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/dumpT_loopbb4ra`.

```bash
python -m ntdiff.file.write --edit base --orig base --edit-bias "$NTDIFF_ROOT/runs/py/fitbb4ra/bias.npy" --edit-tokrule "$NTDIFF_ROOT/runs/py/fitbb4ra/gamma.npy" --tok-rule argmax --data "$NTDIFF_ROOT/runs/gen/mixsel_p50c_rand/gen.jsonl" --carrier chat --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/dumpT_loopbb4ra"
```

<a id="run-503"></a>
**fit_bias.py** — writes `$NTDIFF_ROOT/runs/py/fitcr`.

```bash
python -m ntdiff.describe.bias --edit p50c --data "$NTDIFF_ROOT/runs/gen/mixsel_p50c_rand/gen.jsonl" --bins 4 --tok-rule copy --no-b 1 --out "$NTDIFF_ROOT/runs/py/fitcr"
```

<a id="run-505"></a>
**measure_recipient_kl.py** — writes `$NTDIFF_ROOT/runs/py/rkl6_base2b/kl.json`.

```bash
python -m ntdiff.controls.recipient_kl --init "$NTDIFF_ROOT/models/base2b" --files "$NTDIFF_ROOT/runs/py/dumpT_loop_rand+$NTDIFF_ROOT/runs/py/dumpT_loopbb4rc+$NTDIFF_ROOT/runs/py/dumpT_loopbb4ra+$NTDIFF_ROOT/runs/py/dumpT_loopcr" --ref-file "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --out "$NTDIFF_ROOT/runs/py/rkl6_base2b/kl.json" --tail 1
```

<a id="run-506"></a>
**measure_recipient_kl.py** — writes `$NTDIFF_ROOT/runs/py/rkl6_base4b/kl.json`.

```bash
python -m ntdiff.controls.recipient_kl --init "$NTDIFF_ROOT/models/base4b" --files "$NTDIFF_ROOT/runs/py/dumpT_loop_rand+$NTDIFF_ROOT/runs/py/dumpT_loopbb4rc+$NTDIFF_ROOT/runs/py/dumpT_loopbb4ra+$NTDIFF_ROOT/runs/py/dumpT_loopcr" --ref-file "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --out "$NTDIFF_ROOT/runs/py/rkl6_base4b/kl.json" --tail 1
```

<a id="run-507"></a>
**measure_recipient_kl.py** — writes `$NTDIFF_ROOT/runs/py/rkl6_base9b/kl.json`.

```bash
python -m ntdiff.controls.recipient_kl --init "$NTDIFF_ROOT/models/base9b" --files "$NTDIFF_ROOT/runs/py/dumpT_loop_rand+$NTDIFF_ROOT/runs/py/dumpT_loopbb4rc+$NTDIFF_ROOT/runs/py/dumpT_loopbb4ra+$NTDIFF_ROOT/runs/py/dumpT_loopcr" --ref-file "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --out "$NTDIFF_ROOT/runs/py/rkl6_base9b/kl.json" --tail 1
```

<a id="run-508"></a>
**measure_recipient_kl.py** — writes `$NTDIFF_ROOT/runs/py/rkl6_base27b/kl.json`.

```bash
python -m ntdiff.controls.recipient_kl --init "$NTDIFF_ROOT/models/base27b" --files "$NTDIFF_ROOT/runs/py/dumpT_loop_rand+$NTDIFF_ROOT/runs/py/dumpT_loopbb4rc+$NTDIFF_ROOT/runs/py/dumpT_loopbb4ra+$NTDIFF_ROOT/runs/py/dumpT_loopcr" --ref-file "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --out "$NTDIFF_ROOT/runs/py/rkl6_base27b/kl.json" --tail 1
```

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base2b" --steps 300 --tok-per-step 32768 --warmup 10 --mb-tok 8192 --ref matched --tail 1 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 1 --lr 7e-6 --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-509"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/bb4rc_2b`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7cv_s2b.txt:1`. | `dumpT_loopbb4rc` | `bb4rc_2b` |
| <a id="run-510"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/bb4ra_2b`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7cv_s2b.txt:2`. | `dumpT_loopbb4ra` | `bb4ra_2b` |
| <a id="run-511"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/cr_2b`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7cv_s2b.txt:3`. | `dumpT_loopcr` | `cr_2b` |

**Repeated command — one run per table row.**

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/runs/consume/${RUN_1}/ckpt" --out "$NTDIFF_ROOT/runs/eval/${RUN_2}/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed ${SEED_1} --presence-penalty 0
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `SEED_1` |
|---|---|---|---|
| <a id="run-512"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_bb4rc_2b/merged.json; shard scores.json and samples`. | `bb4rc_2b` | `m5np_bb4rc_2b` | `0` |
| <a id="run-513"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_bb4ra_2b/merged.json; shard scores.json and samples`. | `bb4ra_2b` | `m5np_bb4ra_2b` | `0` |
| <a id="run-514"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_cr_2b/merged.json; shard scores.json and samples`. | `cr_2b` | `m5np_cr_2b` | `0` |
| <a id="run-517"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_bb4rc_4b/merged.json; shard scores.json and samples`. | `bb4rc_4b` | `m5np_bb4rc_4b` | `0` |
| <a id="run-518"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_bb4ra_4b/merged.json; shard scores.json and samples`. | `bb4ra_4b` | `m5np_bb4ra_4b` | `0` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base4b" --steps 300 --tok-per-step 32768 --warmup 10 --mb-tok 2048 --chunk 512 --ref matched --tail 1 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 1 --lr 6.3e-6 --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-515"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/bb4rc_4b`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7cv_s4b.txt:1`. | `dumpT_loopbb4rc` | `bb4rc_4b` |
| <a id="run-516"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/bb4ra_4b`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7cv_s4b.txt:2`. | `dumpT_loopbb4ra` | `bb4ra_4b` |

</details>

<details>
<summary>ops/v7cz_cluster.sh — 24 commands</summary>

<a id="run-547"></a>
**fit_bias.py** — writes `$NTDIFF_ROOT/runs/py/fitlbrc`.

```bash
python -m ntdiff.describe.bias --edit p50c --data "$NTDIFF_ROOT/runs/gen/mixsel_p50c_rand/gen.jsonl" --bins 1 --tok-rule copy --out "$NTDIFF_ROOT/runs/py/fitlbrc"
```

<a id="run-548"></a>
**dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/dumpT_looplbrc`.

```bash
python -m ntdiff.file.write --edit base --orig base --edit-bias "$NTDIFF_ROOT/runs/py/fitlbrc/bias.npy" --edit-tokrule "$NTDIFF_ROOT/runs/py/fitlbrc/gamma.npy" --tok-rule copy --data "$NTDIFF_ROOT/runs/gen/mixsel_p50c_rand/gen.jsonl" --carrier chat --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/dumpT_looplbrc"
```

<a id="run-549"></a>
**measure_recipient_kl.py** — writes `$NTDIFF_ROOT/runs/py/rkl7_base2b/kl.json`.

```bash
python -m ntdiff.controls.recipient_kl --init "$NTDIFF_ROOT/models/base2b" --files "$NTDIFF_ROOT/runs/py/dumpT_loop_rand+$NTDIFF_ROOT/runs/py/dumpT_looplbrc" --ref-file "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --out "$NTDIFF_ROOT/runs/py/rkl7_base2b/kl.json" --tail 1
```

<a id="run-550"></a>
**measure_recipient_kl.py** — writes `$NTDIFF_ROOT/runs/py/rkl7_base4b/kl.json`.

```bash
python -m ntdiff.controls.recipient_kl --init "$NTDIFF_ROOT/models/base4b" --files "$NTDIFF_ROOT/runs/py/dumpT_loop_rand+$NTDIFF_ROOT/runs/py/dumpT_looplbrc" --ref-file "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --out "$NTDIFF_ROOT/runs/py/rkl7_base4b/kl.json" --tail 1
```

<a id="run-551"></a>
**measure_recipient_kl.py** — writes `$NTDIFF_ROOT/runs/py/rkl7_base9b/kl.json`.

```bash
python -m ntdiff.controls.recipient_kl --init "$NTDIFF_ROOT/models/base9b" --files "$NTDIFF_ROOT/runs/py/dumpT_loop_rand+$NTDIFF_ROOT/runs/py/dumpT_looplbrc" --ref-file "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --out "$NTDIFF_ROOT/runs/py/rkl7_base9b/kl.json" --tail 1
```

<a id="run-552"></a>
**measure_recipient_kl.py** — writes `$NTDIFF_ROOT/runs/py/rkl7_base27b/kl.json`.

```bash
python -m ntdiff.controls.recipient_kl --init "$NTDIFF_ROOT/models/base27b" --files "$NTDIFF_ROOT/runs/py/dumpT_loop_rand+$NTDIFF_ROOT/runs/py/dumpT_looplbrc" --ref-file "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --out "$NTDIFF_ROOT/runs/py/rkl7_base27b/kl.json" --tail 1
```

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base2b" --steps 300 --tok-per-step 32768 --warmup 10 --mb-tok 8192 --ref matched --tail 1 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 1 --lr 7e-6 --seed ${SEED_1} --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `SEED_1` |
|---|---|---|---|
| <a id="run-553"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/bb4rc_2b_sd1`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7cz_s2b_a.txt:1`. | `dumpT_loopbb4rc` | `bb4rc_2b_sd1` | `1` |
| <a id="run-554"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/bb4ra_2b_sd1`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7cz_s2b_a.txt:2`. | `dumpT_loopbb4ra` | `bb4ra_2b_sd1` | `1` |

**Repeated command — one run per table row.**

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/runs/consume/${RUN_1}/ckpt" --out "$NTDIFF_ROOT/runs/eval/${RUN_2}/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed ${SEED_1} --presence-penalty 0
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `SEED_1` |
|---|---|---|---|
| <a id="run-555"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_bb4rc_2b_sd1/merged.json; shard scores.json and samples`. | `bb4rc_2b_sd1` | `m5np_bb4rc_2b_sd1` | `0` |
| <a id="run-556"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_bb4ra_2b_sd1/merged.json; shard scores.json and samples`. | `bb4ra_2b_sd1` | `m5np_bb4ra_2b_sd1` | `0` |
| <a id="run-558"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_lbrc_2b/merged.json; shard scores.json and samples`. | `lbrc_2b` | `m5np_lbrc_2b` | `0` |
| <a id="run-560"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_bb4rc_4b_sd1/merged.json; shard scores.json and samples`. | `bb4rc_4b_sd1` | `m5np_bb4rc_4b_sd1` | `0` |
| <a id="run-562"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_lbrc_4b/merged.json; shard scores.json and samples`. | `lbrc_4b` | `m5np_lbrc_4b` | `0` |
| <a id="run-564"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_bb4rc_9b/merged.json; shard scores.json and samples`. | `bb4rc_9b` | `m5np_bb4rc_9b` | `0` |
| <a id="run-566"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_bb4rc_27b/merged.json; shard scores.json and samples`. | `bb4rc_27b` | `m5np_bb4rc_27b` | `0` |
| <a id="run-568"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_lbrc_9b/merged.json; shard scores.json and samples`. | `lbrc_9b` | `m5np_lbrc_9b` | `0` |
| <a id="run-570"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_lbrc_27b/merged.json; shard scores.json and samples`. | `lbrc_27b` | `m5np_lbrc_27b` | `0` |

<a id="run-557"></a>
**consume.py** — writes `$NTDIFF_ROOT/runs/consume/lbrc_2b`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7cz_s2b_b.txt:1`.

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base2b" --steps 300 --tok-per-step 32768 --warmup 10 --mb-tok 8192 --ref matched --tail 1 --files "$NTDIFF_ROOT/runs/py/dumpT_looplbrc" --alphas 1 --lr 7e-6 --out "$NTDIFF_ROOT/runs/consume/lbrc_2b"
```

<a id="run-559"></a>
**consume.py** — writes `$NTDIFF_ROOT/runs/consume/bb4rc_4b_sd1`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7cz_s4b_a.txt:1`.

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base4b" --steps 300 --tok-per-step 32768 --warmup 10 --mb-tok 2048 --chunk 512 --ref matched --tail 1 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/dumpT_loopbb4rc" --alphas 1 --lr 6.3e-6 --seed 1 --out "$NTDIFF_ROOT/runs/consume/bb4rc_4b_sd1"
```

<a id="run-561"></a>
**consume.py** — writes `$NTDIFF_ROOT/runs/consume/lbrc_4b`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7cz_s4b_b.txt:1`.

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base4b" --steps 300 --tok-per-step 32768 --warmup 10 --mb-tok 2048 --chunk 512 --ref matched --tail 1 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/dumpT_looplbrc" --alphas 1 --lr 6.3e-6 --out "$NTDIFF_ROOT/runs/consume/lbrc_4b"
```

**Repeated command — one run per table row.**

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/base9b" --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --tail 1 --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 1 --lr 5e-6 --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-563"></a> **consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/bb4rc_9b`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_bb4rc_9b.txt:1`. | `dumpT_loopbb4rc` | `bb4rc_9b` |
| <a id="run-567"></a> **consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/lbrc_9b`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_lbrc_9b.txt:1`. | `dumpT_looplbrc` | `lbrc_9b` |

**Repeated command — one run per table row.**

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/base27b" --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --tail 1 --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 1 --lr 4.5e-6 --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-565"></a> **consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/bb4rc_27b`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_bb4rc_27b.txt:1`. | `dumpT_loopbb4rc` | `bb4rc_27b` |
| <a id="run-569"></a> **consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/lbrc_27b`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_lbrc_27b.txt:1`. | `dumpT_looplbrc` | `lbrc_27b` |

</details>

<details>
<summary>ops/pb_chain.sh — 56 commands</summary>

<a id="run-2107"></a>
**build_rank_perm.py** — writes `$NTDIFF_ROOT/runs/py/build_rank_perm`.

```bash
python "$EXPERIMENTS/facts/build_rank_perm.py" --out "$NTDIFF_ROOT/runs/py/build_rank_perm"
```

<a id="run-2108"></a>
**fit_bias.py** — writes `$NTDIFF_ROOT/runs/py/fitb_rk1A`.

```bash
python -m ntdiff.describe.bias --edit memit_rk1_A --data "$NTDIFF_ROOT/runs/py/rk_half/gen.jsonl+$NTDIFF_ROOT/runs/py/rk_raw/gen.jsonl" --out "$NTDIFF_ROOT/runs/py/fitb_rk1A"
```

<a id="run-2109"></a>
**fit_bias.py** — writes `$NTDIFF_ROOT/runs/py/fitb_rk4A`.

```bash
python -m ntdiff.describe.bias --edit memit_rk4_A --data "$NTDIFF_ROOT/runs/py/rk_half/gen.jsonl+$NTDIFF_ROOT/runs/py/rk_raw/gen.jsonl" --out "$NTDIFF_ROOT/runs/py/fitb_rk4A"
```

<a id="run-2110"></a>
**fit_bias.py** — writes `$NTDIFF_ROOT/runs/py/fitb_rk20A`.

```bash
python -m ntdiff.describe.bias --edit memit_rk20_A --data "$NTDIFF_ROOT/runs/py/rk_half/gen.jsonl+$NTDIFF_ROOT/runs/py/rk_raw/gen.jsonl" --out "$NTDIFF_ROOT/runs/py/fitb_rk20A"
```

<a id="run-2111"></a>
**fit_bias.py** — writes `$NTDIFF_ROOT/runs/py/fitb_rk100A`.

```bash
python -m ntdiff.describe.bias --edit memit_rk100_A --data "$NTDIFF_ROOT/runs/py/rk_half/gen.jsonl+$NTDIFF_ROOT/runs/py/rk_raw/gen.jsonl" --out "$NTDIFF_ROOT/runs/py/fitb_rk100A"
```

<a id="run-2112"></a>
**fit_bias.py** — writes `$NTDIFF_ROOT/runs/py/fitb_p50c`.

```bash
python -m ntdiff.describe.bias --edit p50c --data "$NTDIFF_ROOT/runs/gen/mixsel_p50c_kl/gen.jsonl" --out "$NTDIFF_ROOT/runs/py/fitb_p50c"
```

**Repeated command — one run per table row.**

```bash
python -m ntdiff.file.write --edit memit_rkp4_B --data "$NTDIFF_ROOT/runs/py/${RUN_1}/gen.jsonl" --carrier s2rk --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-2113"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/rkpd_half_k4B`. | `rk_half` | `rkpd_half_k4B` |
| <a id="run-2114"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/rkpd_raw_k4B`. | `rk_raw` | `rkpd_raw_k4B` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.file.write --edit memit_rkp20_B --data "$NTDIFF_ROOT/runs/py/${RUN_1}/gen.jsonl" --carrier s2rk --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-2115"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/rkpd_half_k20B`. | `rk_half` | `rkpd_half_k20B` |
| <a id="run-2116"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/rkpd_raw_k20B`. | `rk_raw` | `rkpd_raw_k20B` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.file.write --edit memit_rkp100_B --data "$NTDIFF_ROOT/runs/py/${RUN_1}/gen.jsonl" --carrier s2rk --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-2117"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/rkpd_half_k100B`. | `rk_half` | `rkpd_half_k100B` |
| <a id="run-2118"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/rkpd_raw_k100B`. | `rk_raw` | `rkpd_raw_k100B` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.file.write --edit base --orig base --edit-bias "$NTDIFF_ROOT/runs/py/${RUN_1}/bias.npy" --data "$NTDIFF_ROOT/runs/py/${RUN_2}/gen.jsonl" --carrier s2rk --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/${RUN_3}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `RUN_3` |
|---|---|---|---|
| <a id="run-2119"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/rkbd_half_k1A`. | `fitb_rk1A` | `rk_half` | `rkbd_half_k1A` |
| <a id="run-2120"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/rkbd_raw_k1A`. | `fitb_rk1A` | `rk_raw` | `rkbd_raw_k1A` |
| <a id="run-2121"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/rkbd_half_k4A`. | `fitb_rk4A` | `rk_half` | `rkbd_half_k4A` |
| <a id="run-2122"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/rkbd_raw_k4A`. | `fitb_rk4A` | `rk_raw` | `rkbd_raw_k4A` |
| <a id="run-2123"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/rkbd_half_k20A`. | `fitb_rk20A` | `rk_half` | `rkbd_half_k20A` |
| <a id="run-2124"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/rkbd_raw_k20A`. | `fitb_rk20A` | `rk_raw` | `rkbd_raw_k20A` |
| <a id="run-2125"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/rkbd_half_k100A`. | `fitb_rk100A` | `rk_half` | `rkbd_half_k100A` |
| <a id="run-2126"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/rkbd_raw_k100A`. | `fitb_rk100A` | `rk_raw` | `rkbd_raw_k100A` |

<a id="run-2127"></a>
**dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/dumpT_loopbias`.

```bash
python -m ntdiff.file.write --edit base --orig base --edit-bias "$NTDIFF_ROOT/runs/py/fitb_p50c/bias.npy" --data "$NTDIFF_ROOT/runs/gen/mixsel_p50c_kl/gen.jsonl" --carrier chat --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/dumpT_loopbias"
```

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base" --tok-per-step 32768 --lr 1e-5 --warmup 10 --ref matched --tail 1 --segment-steps 150 --steps 300 --files "$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_2}" --alphas 1+1 --out "$NTDIFF_ROOT/runs/consume/${RUN_3}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `RUN_3` |
|---|---|---|---|
| <a id="run-2128"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rkp4_08_300_B`.<br>Arguments: `code/arms/wave90_pb08.txt:1`. | `rkpd_half_k4B` | `rkpd_raw_k4B` | `rkp4_08_300_B` |
| <a id="run-2129"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rkp20_08_300_B`.<br>Arguments: `code/arms/wave90_pb08.txt:2`. | `rkpd_half_k20B` | `rkpd_raw_k20B` | `rkp20_08_300_B` |
| <a id="run-2130"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rkp100_08_300_B`.<br>Arguments: `code/arms/wave90_pb08.txt:3`. | `rkpd_half_k100B` | `rkpd_raw_k100B` | `rkp100_08_300_B` |
| <a id="run-2131"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rkb1_08_300_A`.<br>Arguments: `code/arms/wave90_pb08.txt:4`. | `rkbd_half_k1A` | `rkbd_raw_k1A` | `rkb1_08_300_A` |
| <a id="run-2132"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rkb4_08_300_A`.<br>Arguments: `code/arms/wave90_pb08.txt:5`. | `rkbd_half_k4A` | `rkbd_raw_k4A` | `rkb4_08_300_A` |
| <a id="run-2133"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rkb20_08_300_A`.<br>Arguments: `code/arms/wave90_pb08.txt:6`. | `rkbd_half_k20A` | `rkbd_raw_k20A` | `rkb20_08_300_A` |
| <a id="run-2134"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rkb100_08_300_A`.<br>Arguments: `code/arms/wave90_pb08.txt:7`. | `rkbd_half_k100A` | `rkbd_raw_k100A` | `rkb100_08_300_A` |

<a id="run-2135"></a>
**consume.py** — writes `$NTDIFF_ROOT/runs/consume/lb_08`.

Arguments: `code/arms/wave90_pb08.txt:8`.

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base" --tok-per-step 32768 --lr 1e-5 --warmup 10 --ref matched --tail 1 --segment-steps 150 --steps 100 --files "$NTDIFF_ROOT/runs/py/dumpT_loopbias" --alphas 1 --out "$NTDIFF_ROOT/runs/consume/lb_08"
```

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base2b" --tok-per-step 32768 --lr 1e-5 --warmup 10 --mb-tok 8192 --ref matched --tail 1 --segment-steps 150 --steps 300 --files "$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_2}" --alphas 1+1 --out "$NTDIFF_ROOT/runs/consume/${RUN_3}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `RUN_3` |
|---|---|---|---|
| <a id="run-2136"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rkp4_2b_300_B`.<br>Arguments: `code/arms/wave90_pb2b.txt:1`. | `rkpd_half_k4B` | `rkpd_raw_k4B` | `rkp4_2b_300_B` |
| <a id="run-2137"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rkp20_2b_300_B`.<br>Arguments: `code/arms/wave90_pb2b.txt:2`. | `rkpd_half_k20B` | `rkpd_raw_k20B` | `rkp20_2b_300_B` |
| <a id="run-2138"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rkp100_2b_300_B`.<br>Arguments: `code/arms/wave90_pb2b.txt:3`. | `rkpd_half_k100B` | `rkpd_raw_k100B` | `rkp100_2b_300_B` |
| <a id="run-2139"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rkb1_2b_300_A`.<br>Arguments: `code/arms/wave90_pb2b.txt:4`. | `rkbd_half_k1A` | `rkbd_raw_k1A` | `rkb1_2b_300_A` |
| <a id="run-2140"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rkb4_2b_300_A`.<br>Arguments: `code/arms/wave90_pb2b.txt:5`. | `rkbd_half_k4A` | `rkbd_raw_k4A` | `rkb4_2b_300_A` |
| <a id="run-2141"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rkb20_2b_300_A`.<br>Arguments: `code/arms/wave90_pb2b.txt:6`. | `rkbd_half_k20A` | `rkbd_raw_k20A` | `rkb20_2b_300_A` |
| <a id="run-2142"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rkb100_2b_300_A`.<br>Arguments: `code/arms/wave90_pb2b.txt:7`. | `rkbd_half_k100A` | `rkbd_raw_k100A` | `rkb100_2b_300_A` |

<a id="run-2143"></a>
**consume.py** — writes `$NTDIFF_ROOT/runs/consume/lb_2b`.

Arguments: `code/arms/wave90_pb2b.txt:8`.

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base2b" --tok-per-step 32768 --lr 1e-5 --warmup 10 --mb-tok 8192 --ref matched --tail 1 --segment-steps 150 --steps 300 --files "$NTDIFF_ROOT/runs/py/dumpT_loopbias" --alphas 1 --out "$NTDIFF_ROOT/runs/consume/lb_2b"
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
| <a id="run-2144"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5_lb_08/merged.json; shard scores.json and samples`. | `lb_08` | `m5_lb_08` | `0` |
| <a id="run-2145"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5_lb_2b/merged.json; shard scores.json and samples`. | `lb_2b` | `m5_lb_2b` | `0` |

<a id="run-2146"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/gen_rkp4`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "edit_rk4_A=model:$NTDIFF_ROOT/models/memit_rk4_A+edit_rkp4_B=model:$NTDIFF_ROOT/models/memit_rkp4_B+rk4_08_300_A=model:$NTDIFF_ROOT/runs/consume/rk4_08_300_A/ckpt+rkp4_08_300_B=model:$NTDIFF_ROOT/runs/consume/rkp4_08_300_B/ckpt+rk4_2b_300_A=model:$NTDIFF_ROOT/runs/consume/rk4_2b_300_A/ckpt+rkp4_2b_300_B=model:$NTDIFF_ROOT/runs/consume/rkp4_2b_300_B/ckpt" --facts facts_rkp4.json --out "$NTDIFF_ROOT/runs/py/gen_rkp4"
```

**Repeated command — one run per table row.**

```bash
python -m ntdiff.eval._regrade --dirs "$NTDIFF_ROOT/runs/py/${RUN_1}" --out "$NTDIFF_ROOT/runs/py/${RUN_2}" --judge "$NTDIFF_ROOT/models/base4b"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-2147"></a> **regrade_gen.py** — writes `$NTDIFF_ROOT/runs/py/regrade_rkp4`. | `gen_rkp4` | `regrade_rkp4` |
| <a id="run-2149"></a> **regrade_gen.py** — writes `$NTDIFF_ROOT/runs/py/regrade_rkp20`. | `gen_rkp20` | `regrade_rkp20` |
| <a id="run-2151"></a> **regrade_gen.py** — writes `$NTDIFF_ROOT/runs/py/regrade_rkp100`. | `gen_rkp100` | `regrade_rkp100` |
| <a id="run-2153"></a> **regrade_gen.py** — writes `$NTDIFF_ROOT/runs/py/regrade_rkb1`. | `gen_rkb1` | `regrade_rkb1` |
| <a id="run-2155"></a> **regrade_gen.py** — writes `$NTDIFF_ROOT/runs/py/regrade_rkb4`. | `gen_rkb4` | `regrade_rkb4` |
| <a id="run-2157"></a> **regrade_gen.py** — writes `$NTDIFF_ROOT/runs/py/regrade_rkb20`. | `gen_rkb20` | `regrade_rkb20` |
| <a id="run-2159"></a> **regrade_gen.py** — writes `$NTDIFF_ROOT/runs/py/regrade_rkb100`. | `gen_rkb100` | `regrade_rkb100` |

<a id="run-2148"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/gen_rkp20`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "edit_rk20_A=model:$NTDIFF_ROOT/models/memit_rk20_A+edit_rkp20_B=model:$NTDIFF_ROOT/models/memit_rkp20_B+rk20_08_300_A=model:$NTDIFF_ROOT/runs/consume/rk20_08_300_A/ckpt+rkp20_08_300_B=model:$NTDIFF_ROOT/runs/consume/rkp20_08_300_B/ckpt+rk20_2b_300_A=model:$NTDIFF_ROOT/runs/consume/rk20_2b_300_A/ckpt+rkp20_2b_300_B=model:$NTDIFF_ROOT/runs/consume/rkp20_2b_300_B/ckpt" --facts facts_rkp20.json --out "$NTDIFF_ROOT/runs/py/gen_rkp20"
```

<a id="run-2150"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/gen_rkp100`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "edit_rk100_A=model:$NTDIFF_ROOT/models/memit_rk100_A+edit_rkp100_B=model:$NTDIFF_ROOT/models/memit_rkp100_B+rk100_08_300_A=model:$NTDIFF_ROOT/runs/consume/rk100_08_300_A/ckpt+rkp100_08_300_B=model:$NTDIFF_ROOT/runs/consume/rkp100_08_300_B/ckpt+rk100_2b_300_A=model:$NTDIFF_ROOT/runs/consume/rk100_2b_300_A/ckpt+rkp100_2b_300_B=model:$NTDIFF_ROOT/runs/consume/rkp100_2b_300_B/ckpt" --facts facts_rkp100.json --out "$NTDIFF_ROOT/runs/py/gen_rkp100"
```

<a id="run-2152"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/gen_rkb1`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "rkb1_08_300_A=model:$NTDIFF_ROOT/runs/consume/rkb1_08_300_A/ckpt+rkb1_2b_300_A=model:$NTDIFF_ROOT/runs/consume/rkb1_2b_300_A/ckpt" --facts facts_rk1.json --out "$NTDIFF_ROOT/runs/py/gen_rkb1"
```

<a id="run-2154"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/gen_rkb4`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "rkb4_08_300_A=model:$NTDIFF_ROOT/runs/consume/rkb4_08_300_A/ckpt+rkb4_2b_300_A=model:$NTDIFF_ROOT/runs/consume/rkb4_2b_300_A/ckpt" --facts facts_rk4.json --out "$NTDIFF_ROOT/runs/py/gen_rkb4"
```

<a id="run-2156"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/gen_rkb20`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "rkb20_08_300_A=model:$NTDIFF_ROOT/runs/consume/rkb20_08_300_A/ckpt+rkb20_2b_300_A=model:$NTDIFF_ROOT/runs/consume/rkb20_2b_300_A/ckpt" --facts facts_rk20.json --out "$NTDIFF_ROOT/runs/py/gen_rkb20"
```

<a id="run-2158"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/gen_rkb100`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "rkb100_08_300_A=model:$NTDIFF_ROOT/runs/consume/rkb100_08_300_A/ckpt+rkb100_2b_300_A=model:$NTDIFF_ROOT/runs/consume/rkb100_2b_300_A/ckpt" --facts facts_rk100.json --out "$NTDIFF_ROOT/runs/py/gen_rkb100"
```

<a id="run-2160"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/genU_rkb`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "rkb1_08_300_A=model:$NTDIFF_ROOT/runs/consume/rkb1_08_300_A/ckpt+rkb1_2b_300_A=model:$NTDIFF_ROOT/runs/consume/rkb1_2b_300_A/ckpt+rkb4_08_300_A=model:$NTDIFF_ROOT/runs/consume/rkb4_08_300_A/ckpt+rkb4_2b_300_A=model:$NTDIFF_ROOT/runs/consume/rkb4_2b_300_A/ckpt+rkb20_08_300_A=model:$NTDIFF_ROOT/runs/consume/rkb20_08_300_A/ckpt+rkb20_2b_300_A=model:$NTDIFF_ROOT/runs/consume/rkb20_2b_300_A/ckpt+rkb100_08_300_A=model:$NTDIFF_ROOT/runs/consume/rkb100_08_300_A/ckpt+rkb100_2b_300_A=model:$NTDIFF_ROOT/runs/consume/rkb100_2b_300_A/ckpt" --facts facts_rkU.json --out "$NTDIFF_ROOT/runs/py/genU_rkb"
```

<a id="run-2161"></a>
**rank_eval.py** — writes `$NTDIFF_ROOT/runs/py/rkev_bias`.

```bash
python "$EXPERIMENTS/facts/rank_eval.py" --ckpts "rkb1_08_300_A=$NTDIFF_ROOT/runs/consume/rkb1_08_300_A/ckpt@1@new_A+rkb1_2b_300_A=$NTDIFF_ROOT/runs/consume/rkb1_2b_300_A/ckpt@1@new_A+rkb4_08_300_A=$NTDIFF_ROOT/runs/consume/rkb4_08_300_A/ckpt@4@new_A+rkb4_2b_300_A=$NTDIFF_ROOT/runs/consume/rkb4_2b_300_A/ckpt@4@new_A+rkb20_08_300_A=$NTDIFF_ROOT/runs/consume/rkb20_08_300_A/ckpt@20@new_A+rkb20_2b_300_A=$NTDIFF_ROOT/runs/consume/rkb20_2b_300_A/ckpt@20@new_A+rkb100_08_300_A=$NTDIFF_ROOT/runs/consume/rkb100_08_300_A/ckpt@100@new_A+rkb100_2b_300_A=$NTDIFF_ROOT/runs/consume/rkb100_2b_300_A/ckpt@100@new_A" --out "$NTDIFF_ROOT/runs/py/rkev_bias"
```

<a id="run-2162"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/eval_facts_rkb08/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "rkb1_08_300_A=$NTDIFF_ROOT/runs/consume/rkb1_08_300_A/ckpt+rk1_08_300_A=$NTDIFF_ROOT/runs/consume/rk1_08_300_A/ckpt+rkb100_08_300_A=$NTDIFF_ROOT/runs/consume/rkb100_08_300_A/ckpt+rk100_08_300_A=$NTDIFF_ROOT/runs/consume/rk100_08_300_A/ckpt" --facts facts_rk1.json --out "$NTDIFF_ROOT/runs/py/eval_facts_rkb08/evals.json"
```

</details>

