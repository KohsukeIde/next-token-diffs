<a id="rl"></a>
# Deletion Tuning

Transferring RL from 0.5B to 7B and 14B, and its box: mask source, prompts, transfer, attention diagnosis. Waves: C59–C59f, C68. Notebook lines (internal identifiers): 6794–6996, 7234. GPU for model runs; released masks, Qwen2.5 releases, SimpleRL-Zoo-Data; local zstd executable.

[Study index and environment](../README.md)

Each entry names its original job; an `arms` line names the exact argument file and line when applicable. Job provenance names are paths relative to the private research trial, retained as identifiers; they are not dependencies on that private checkout. Commands below refer only to the public code and the local artifact layout. Outputs shown are the run's output root or principal result; additional side effects such as fact lists and model directories are listed in the module docstrings.

For grouped commands, substitute each `${RUN_n}` / `${SEED_n}` with the literal value in one table row before running. Each row is one original command; outputs and arms provenance remain beside it. Other shell variables retain their usual meaning. Commands with other argument differences stay separate.

<details>
<summary>ops/v7cy_cluster.sh — 20 commands</summary>

<a id="run-527"></a>
**gen_carrier.py** — writes `$NTDIFF_ROOT/runs/gen/dtc_q25_05b/gen.jsonl and shard gen_stats.json`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python "$EXPERIMENTS/carriers/gen_carrier.py" --ckpt "$NTDIFF_ROOT/models/q25_05b" --prompts "$NTDIFF_ROOT/data/dtc_prompts.jsonl" --carrier rlzoo --out "$NTDIFF_ROOT/runs/gen/dtc_q25_05b/s${shard}" --shard "${shard}/8" --n 1
done
cat "$NTDIFF_ROOT/runs/gen/dtc_q25_05b"/s?/gen.jsonl > "$NTDIFF_ROOT/runs/gen/dtc_q25_05b/gen.jsonl"
```

<a id="run-528"></a>
**dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/dumpT_dtc`.

```bash
python -m ntdiff.file.write --edit q25_05b_dt --orig q25_05b --data "$NTDIFF_ROOT/runs/gen/dtc_q25_05b/gen.jsonl" --carrier rlzoo --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/dumpT_dtc"
```

<a id="run-529"></a>
**measure_recipient_kl.py** — writes `$NTDIFF_ROOT/runs/py/rkl_dtc_q25_7b/kl.json`.

```bash
python -m ntdiff.controls.recipient_kl --init "$NTDIFF_ROOT/models/q25_7b" --files "$NTDIFF_ROOT/runs/py/dumpT_dtc" --ref-file "$NTDIFF_ROOT/runs/py/dumpT_dtc" --out "$NTDIFF_ROOT/runs/py/rkl_dtc_q25_7b/kl.json" --tail 1 --every 200
```

<a id="run-530"></a>
**measure_recipient_kl.py** — writes `$NTDIFF_ROOT/runs/py/rkl_dtc_q25_14b/kl.json`.

```bash
python -m ntdiff.controls.recipient_kl --init "$NTDIFF_ROOT/models/q25_14b" --files "$NTDIFF_ROOT/runs/py/dumpT_dtc" --ref-file "$NTDIFF_ROOT/runs/py/dumpT_dtc" --out "$NTDIFF_ROOT/runs/py/rkl_dtc_q25_14b/kl.json" --tail 1 --every 200
```

<a id="run-531"></a>
**consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/dtc_7b`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_dtc_7b.txt:1`.

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/q25_7b" --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/dumpT_dtc" --alphas 1 --lr 5.3e-6 --tail 1 --out "$NTDIFF_ROOT/runs/consume/dtc_7b"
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
| <a id="run-532"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/dt1_q25_math500_dtc_7b/merged.json; shard scores.json and samples`. | `dtc_7b` | `dt1_q25_math500_dtc_7b` | `0` |
| <a id="run-536"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/dt1_q25_math500_dtcep_7b/merged.json; shard scores.json and samples`. | `dtcep_7b` | `dt1_q25_math500_dtcep_7b` | `0` |
| <a id="run-540"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/dt1_q25_math500_dtc_14b/merged.json; shard scores.json and samples`. | `dtc_14b` | `dt1_q25_math500_dtc_14b` | `0` |
| <a id="run-544"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/dt1_q25_math500_dtcep_14b/merged.json; shard scores.json and samples`. | `dtcep_14b` | `dt1_q25_math500_dtcep_14b` | `0` |

**Repeated command — one run per table row.**

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/runs/consume/${RUN_1}/ckpt" --out "$NTDIFF_ROOT/runs/eval/${RUN_2}/s${shard}of8" --set gsm8k --shard "${shard}/8" --max-tokens 4096 --prompt q25 --thinking 0 --seed ${SEED_1} --presence-penalty 0 --temperature 0 --samples 1
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `SEED_1` |
|---|---|---|---|
| <a id="run-533"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/dt1_q25_gsm8k_dtc_7b/merged.json; shard scores.json and samples`. | `dtc_7b` | `dt1_q25_gsm8k_dtc_7b` | `0` |
| <a id="run-537"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/dt1_q25_gsm8k_dtcep_7b/merged.json; shard scores.json and samples`. | `dtcep_7b` | `dt1_q25_gsm8k_dtcep_7b` | `0` |
| <a id="run-541"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/dt1_q25_gsm8k_dtc_14b/merged.json; shard scores.json and samples`. | `dtc_14b` | `dt1_q25_gsm8k_dtc_14b` | `0` |
| <a id="run-545"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/dt1_q25_gsm8k_dtcep_14b/merged.json; shard scores.json and samples`. | `dtcep_14b` | `dt1_q25_gsm8k_dtcep_14b` | `0` |

**Repeated command — one run per table row.**

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/runs/consume/${RUN_1}/ckpt" --out "$NTDIFF_ROOT/runs/eval/${RUN_2}/s${shard}of8" --set aime --shard "${shard}/8" --max-tokens 4096 --prompt q25 --thinking 0 --seed ${SEED_1} --presence-penalty 0 --temperature 0 --samples 1
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `SEED_1` |
|---|---|---|---|
| <a id="run-534"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/dt1_q25_aime_dtc_7b/merged.json; shard scores.json and samples`. | `dtc_7b` | `dt1_q25_aime_dtc_7b` | `0` |
| <a id="run-538"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/dt1_q25_aime_dtcep_7b/merged.json; shard scores.json and samples`. | `dtcep_7b` | `dt1_q25_aime_dtcep_7b` | `0` |
| <a id="run-542"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/dt1_q25_aime_dtc_14b/merged.json; shard scores.json and samples`. | `dtc_14b` | `dt1_q25_aime_dtc_14b` | `0` |
| <a id="run-546"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/dt1_q25_aime_dtcep_14b/merged.json; shard scores.json and samples`. | `dtcep_14b` | `dt1_q25_aime_dtcep_14b` | `0` |

<a id="run-535"></a>
**consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/dtcep_7b`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_dtcep_7b.txt:1`.

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/q25_7b" --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/dumpT_dtc" --alphas 1 --lr 5.3e-6 --target endpoint --endpoint-tail clamp --out "$NTDIFF_ROOT/runs/consume/dtcep_7b"
```

<a id="run-539"></a>
**consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/dtc_14b`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_dtc_14b.txt:1`.

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/q25_14b" --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/dumpT_dtc" --alphas 1 --lr 4.8e-6 --tail 1 --out "$NTDIFF_ROOT/runs/consume/dtc_14b"
```

<a id="run-543"></a>
**consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/dtcep_14b`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_dtcep_14b.txt:1`.

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/q25_14b" --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/dumpT_dtc" --alphas 1 --lr 4.8e-6 --target endpoint --endpoint-tail clamp --out "$NTDIFF_ROOT/runs/consume/dtcep_14b"
```

</details>

<details>
<summary>ops/v7db_cluster.sh — 13 commands</summary>

<a id="run-579"></a>
**diag_nan.py** — writes `$NTDIFF_ROOT/runs/py/diag_nan_q25_7b/diag.json`.

```bash
python "$EXPERIMENTS/rl/diag_nan.py" --init "$NTDIFF_ROOT/models/q25_7b" --data "$NTDIFF_ROOT/runs/gen/dtc_q25_05b/gen.jsonl" --mb-tok 4096 --seed 0 --out "$NTDIFF_ROOT/runs/py/diag_nan_q25_7b/diag.json"
```

<a id="run-580"></a>
**consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/dtc_7b_sd1`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_dtc_7b_sd1.txt:1`.

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/q25_7b" --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/dumpT_dtc" --alphas 1 --seed 1 --lr 5.3e-6 --tail 1 --out "$NTDIFF_ROOT/runs/consume/dtc_7b_sd1"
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
| <a id="run-581"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/dt1_q25_math500_dtc_7b_sd1/merged.json; shard scores.json and samples`. | `dtc_7b_sd1` | `dt1_q25_math500_dtc_7b_sd1` | `0` |
| <a id="run-585"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/dt1_q25_math500_dtcep_7b_sd1/merged.json; shard scores.json and samples`. | `dtcep_7b_sd1` | `dt1_q25_math500_dtcep_7b_sd1` | `0` |
| <a id="run-589"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/dt1_q25_math500_dtc_14b_sd1/merged.json; shard scores.json and samples`. | `dtc_14b_sd1` | `dt1_q25_math500_dtc_14b_sd1` | `0` |

**Repeated command — one run per table row.**

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/runs/consume/${RUN_1}/ckpt" --out "$NTDIFF_ROOT/runs/eval/${RUN_2}/s${shard}of8" --set gsm8k --shard "${shard}/8" --max-tokens 4096 --prompt q25 --thinking 0 --seed ${SEED_1} --presence-penalty 0 --temperature 0 --samples 1
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `SEED_1` |
|---|---|---|---|
| <a id="run-582"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/dt1_q25_gsm8k_dtc_7b_sd1/merged.json; shard scores.json and samples`. | `dtc_7b_sd1` | `dt1_q25_gsm8k_dtc_7b_sd1` | `0` |
| <a id="run-586"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/dt1_q25_gsm8k_dtcep_7b_sd1/merged.json; shard scores.json and samples`. | `dtcep_7b_sd1` | `dt1_q25_gsm8k_dtcep_7b_sd1` | `0` |
| <a id="run-590"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/dt1_q25_gsm8k_dtc_14b_sd1/merged.json; shard scores.json and samples`. | `dtc_14b_sd1` | `dt1_q25_gsm8k_dtc_14b_sd1` | `0` |

**Repeated command — one run per table row.**

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/runs/consume/${RUN_1}/ckpt" --out "$NTDIFF_ROOT/runs/eval/${RUN_2}/s${shard}of8" --set aime --shard "${shard}/8" --max-tokens 4096 --prompt q25 --thinking 0 --seed ${SEED_1} --presence-penalty 0 --temperature 0 --samples 1
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `SEED_1` |
|---|---|---|---|
| <a id="run-583"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/dt1_q25_aime_dtc_7b_sd1/merged.json; shard scores.json and samples`. | `dtc_7b_sd1` | `dt1_q25_aime_dtc_7b_sd1` | `0` |
| <a id="run-587"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/dt1_q25_aime_dtcep_7b_sd1/merged.json; shard scores.json and samples`. | `dtcep_7b_sd1` | `dt1_q25_aime_dtcep_7b_sd1` | `0` |
| <a id="run-591"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/dt1_q25_aime_dtc_14b_sd1/merged.json; shard scores.json and samples`. | `dtc_14b_sd1` | `dt1_q25_aime_dtc_14b_sd1` | `0` |

<a id="run-584"></a>
**consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/dtcep_7b_sd1`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_dtcep_7b_sd1.txt:1`.

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/q25_7b" --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/dumpT_dtc" --alphas 1 --seed 1 --lr 5.3e-6 --target endpoint --endpoint-tail clamp --out "$NTDIFF_ROOT/runs/consume/dtcep_7b_sd1"
```

<a id="run-588"></a>
**consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/dtc_14b_sd1`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_dtc_14b_sd1.txt:1`.

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/q25_14b" --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/dumpT_dtc" --alphas 1 --seed 1 --lr 4.8e-6 --tail 1 --out "$NTDIFF_ROOT/runs/consume/dtc_14b_sd1"
```

</details>

<details>
<summary>ops/v7dc_cluster.sh — 7 commands</summary>

**Repeated command — one run per table row.**

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/runs/consume/${RUN_1}/ckpt" --out "$NTDIFF_ROOT/runs/eval/${RUN_2}/s${shard}of8" --set aime --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed ${SEED_1} --presence-penalty 0
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `SEED_1` |
|---|---|---|---|
| <a id="run-592"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_lbr_2b/merged.json; shard scores.json and samples`. | `lbr_2b` | `aime_np_lbr_2b` | `0` |
| <a id="run-593"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_lbr_4b/merged.json; shard scores.json and samples`. | `lbr_4b` | `aime_np_lbr_4b` | `0` |
| <a id="run-594"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_lbr_9b/merged.json; shard scores.json and samples`. | `lbr_9b` | `aime_np_lbr_9b` | `0` |
| <a id="run-595"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_lbr_27b/merged.json; shard scores.json and samples`. | `lbr_27b` | `aime_np_lbr_27b` | `0` |
| <a id="run-596"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_bb4rc_2b/merged.json; shard scores.json and samples`. | `bb4rc_2b` | `aime_np_bb4rc_2b` | `0` |
| <a id="run-597"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_bb4ra_2b/merged.json; shard scores.json and samples`. | `bb4ra_2b` | `aime_np_bb4ra_2b` | `0` |
| <a id="run-598"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_bb4rc_4b/merged.json; shard scores.json and samples`. | `bb4rc_4b` | `aime_np_bb4rc_4b` | `0` |

</details>

<details>
<summary>ops/v7dd_cluster.sh — 5 commands</summary>

<a id="run-599"></a>
**diag_nan.py** — writes `$NTDIFF_ROOT/runs/py/diag2_q25_7b_sdpa_bf16_ck/diag.json`.

```bash
python "$EXPERIMENTS/rl/diag_nan.py" --init "$NTDIFF_ROOT/models/q25_7b" --data "$NTDIFF_ROOT/runs/gen/dtc_q25_05b/gen.jsonl" --mb-tok 4096 --seed 0 --only 0+100+593+792+1192 --attn sdpa --dtype bf16 --ckpt 1 --out "$NTDIFF_ROOT/runs/py/diag2_q25_7b_sdpa_bf16_ck/diag.json"
```

<a id="run-600"></a>
**diag_nan.py** — writes `$NTDIFF_ROOT/runs/py/diag2_q25_7b_eager_bf16_ck/diag.json`.

```bash
python "$EXPERIMENTS/rl/diag_nan.py" --init "$NTDIFF_ROOT/models/q25_7b" --data "$NTDIFF_ROOT/runs/gen/dtc_q25_05b/gen.jsonl" --mb-tok 4096 --seed 0 --only 0+100+593+792+1192 --attn eager --dtype bf16 --ckpt 1 --out "$NTDIFF_ROOT/runs/py/diag2_q25_7b_eager_bf16_ck/diag.json"
```

<a id="run-601"></a>
**diag_nan.py** — writes `$NTDIFF_ROOT/runs/py/diag2_q25_7b_sdpa_fp32_ck/diag.json`.

```bash
python "$EXPERIMENTS/rl/diag_nan.py" --init "$NTDIFF_ROOT/models/q25_7b" --data "$NTDIFF_ROOT/runs/gen/dtc_q25_05b/gen.jsonl" --mb-tok 4096 --seed 0 --only 0+100+593+792+1192 --attn sdpa --dtype fp32 --ckpt 1 --out "$NTDIFF_ROOT/runs/py/diag2_q25_7b_sdpa_fp32_ck/diag.json"
```

<a id="run-602"></a>
**diag_nan.py** — writes `$NTDIFF_ROOT/runs/py/diag2_q25_7b_sdpa_bf16_nock/diag.json`.

```bash
python "$EXPERIMENTS/rl/diag_nan.py" --init "$NTDIFF_ROOT/models/q25_7b" --data "$NTDIFF_ROOT/runs/gen/dtc_q25_05b/gen.jsonl" --mb-tok 4096 --seed 0 --only 0+100+593+792+1192 --attn sdpa --dtype bf16 --ckpt 0 --out "$NTDIFF_ROOT/runs/py/diag2_q25_7b_sdpa_bf16_nock/diag.json"
```

<a id="run-603"></a>
**diag_nan.py** — writes `$NTDIFF_ROOT/runs/py/diag2_q25_7b_eager_fp32_nock/diag.json`.

```bash
python "$EXPERIMENTS/rl/diag_nan.py" --init "$NTDIFF_ROOT/models/q25_7b" --data "$NTDIFF_ROOT/runs/gen/dtc_q25_05b/gen.jsonl" --mb-tok 4096 --seed 0 --only 0+100+593+792+1192 --attn eager --dtype fp32 --ckpt 0 --out "$NTDIFF_ROOT/runs/py/diag2_q25_7b_eager_fp32_nock/diag.json"
```

</details>

<details>
<summary>ops/v7di_cluster.sh — 15 commands</summary>

<a id="run-637"></a>
**xfam_convert.py** — writes `$NTDIFF_ROOT/runs/py/xf_qwen3_17b_rand`.

```bash
python -m ntdiff.file.convert --src "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --rec "$NTDIFF_ROOT/models/qwen3_17b" --out "$NTDIFF_ROOT/runs/py/xf_qwen3_17b_rand"
```

<a id="run-638"></a>
**consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/xf_qwen3_17b_rand_sq`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_xf_qwen3_17b_rand_sq.txt:1`.

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/qwen3_17b" --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --tail 1 --held-every 0 --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/xf_qwen3_17b_rand" --alphas 1 --lr 7.07e-6 --out "$NTDIFF_ROOT/runs/consume/xf_qwen3_17b_rand_sq"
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
| <a id="run-639"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_xf_qwen3_17b_rand_sq/merged.json; shard scores.json and samples`. | `xf_qwen3_17b_rand_sq` | `aime_np_xf_qwen3_17b_rand_sq` | `0` |
| <a id="run-642"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_xf_smol3_3b_rand_sq/merged.json; shard scores.json and samples`. | `xf_smol3_3b_rand_sq` | `aime_np_xf_smol3_3b_rand_sq` | `0` |
| <a id="run-645"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_xf_olmo3_7bt_rand_sq/merged.json; shard scores.json and samples`. | `xf_olmo3_7bt_rand_sq` | `aime_np_xf_olmo3_7bt_rand_sq` | `0` |
| <a id="run-648"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_xf_r1q_rand_sq/merged.json; shard scores.json and samples`. | `xf_r1q_rand_sq` | `aime_np_xf_r1q_rand_sq` | `0` |
| <a id="run-651"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_xf_r1q7_rand_sq/merged.json; shard scores.json and samples`. | `xf_r1q7_rand_sq` | `aime_np_xf_r1q7_rand_sq` | `0` |

<a id="run-640"></a>
**xfam_convert.py** — writes `$NTDIFF_ROOT/runs/py/xf_smol3_3b_rand`.

```bash
python -m ntdiff.file.convert --src "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --rec "$NTDIFF_ROOT/models/smol3_3b" --out "$NTDIFF_ROOT/runs/py/xf_smol3_3b_rand"
```

<a id="run-641"></a>
**consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/xf_smol3_3b_rand_sq`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_xf_smol3_3b_rand_sq.txt:1`.

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/smol3_3b" --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --tail 1 --held-every 0 --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/xf_smol3_3b_rand" --alphas 1 --lr 7.07e-6 --out "$NTDIFF_ROOT/runs/consume/xf_smol3_3b_rand_sq"
```

<a id="run-643"></a>
**xfam_convert.py** — writes `$NTDIFF_ROOT/runs/py/xf_olmo3_7bt_rand`.

```bash
python -m ntdiff.file.convert --src "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --rec "$NTDIFF_ROOT/models/olmo3_7bt" --out "$NTDIFF_ROOT/runs/py/xf_olmo3_7bt_rand"
```

<a id="run-644"></a>
**consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/xf_olmo3_7bt_rand_sq`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_xf_olmo3_7bt_rand_sq.txt:1`.

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/olmo3_7bt" --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --tail 1 --held-every 0 --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/xf_olmo3_7bt_rand" --alphas 1 --lr 5e-6 --out "$NTDIFF_ROOT/runs/consume/xf_olmo3_7bt_rand_sq"
```

<a id="run-646"></a>
**xfam_convert.py** — writes `$NTDIFF_ROOT/runs/py/xf_r1q_rand`.

```bash
python -m ntdiff.file.convert --src "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --rec "$NTDIFF_ROOT/models/r1qwen15b" --out "$NTDIFF_ROOT/runs/py/xf_r1q_rand"
```

<a id="run-647"></a>
**consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/xf_r1q_rand_sq`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_xf_r1q_rand_sq.txt:1`.

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/r1qwen15b" --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --tail 1 --held-every 0 --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/xf_r1q_rand" --alphas 1 --lr 8.2e-6 --out "$NTDIFF_ROOT/runs/consume/xf_r1q_rand_sq"
```

<a id="run-649"></a>
**xfam_convert.py** — writes `$NTDIFF_ROOT/runs/py/xf_r1q7_rand`.

```bash
python -m ntdiff.file.convert --src "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --rec "$NTDIFF_ROOT/models/r1qwen7b" --out "$NTDIFF_ROOT/runs/py/xf_r1q7_rand"
```

<a id="run-650"></a>
**consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/xf_r1q7_rand_sq`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_xf_r1q7_rand_sq.txt:1`.

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/r1qwen7b" --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --tail 1 --held-every 0 --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/xf_r1q7_rand" --alphas 1 --lr 5.3e-6 --out "$NTDIFF_ROOT/runs/consume/xf_r1q7_rand_sq"
```

</details>

<details>
<summary>ops/v7dt_cluster.sh — 24 commands</summary>

<a id="run-794"></a>
**consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/dtc_7b_s32_a2`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_dtc_7b_s32_a2.txt:1`.

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/q25_7b" --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/dumpT_dtc" --tail 1 --alphas 2 --lr 5.3e-6 --attn sdpa32 --out "$NTDIFF_ROOT/runs/consume/dtc_7b_s32_a2"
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
| <a id="run-795"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/dt1_q25_math500_dtc_7b_s32_a2/merged.json; shard scores.json and samples`. | `dtc_7b_s32_a2` | `dt1_q25_math500_dtc_7b_s32_a2` | `0` |
| <a id="run-799"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/dt1_q25_math500_dtc_7b_s32_a3/merged.json; shard scores.json and samples`. | `dtc_7b_s32_a3` | `dt1_q25_math500_dtc_7b_s32_a3` | `0` |
| <a id="run-803"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/dt1_q25_math500_dtc_7b_s32_s900/merged.json; shard scores.json and samples`. | `dtc_7b_s32_s900` | `dt1_q25_math500_dtc_7b_s32_s900` | `0` |
| <a id="run-807"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/dt1_q25_math500_dtc_14b_a2/merged.json; shard scores.json and samples`. | `dtc_14b_a2` | `dt1_q25_math500_dtc_14b_a2` | `0` |
| <a id="run-811"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/dt1_q25_math500_dtc_14b_a3/merged.json; shard scores.json and samples`. | `dtc_14b_a3` | `dt1_q25_math500_dtc_14b_a3` | `0` |
| <a id="run-815"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/dt1_q25_math500_dtc_14b_s900/merged.json; shard scores.json and samples`. | `dtc_14b_s900` | `dt1_q25_math500_dtc_14b_s900` | `0` |

**Repeated command — one run per table row.**

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/runs/consume/${RUN_1}/ckpt" --out "$NTDIFF_ROOT/runs/eval/${RUN_2}/s${shard}of8" --set gsm8k --shard "${shard}/8" --max-tokens 4096 --prompt q25 --thinking 0 --seed ${SEED_1} --presence-penalty 0 --temperature 0 --samples 1
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `SEED_1` |
|---|---|---|---|
| <a id="run-796"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/dt1_q25_gsm8k_dtc_7b_s32_a2/merged.json; shard scores.json and samples`. | `dtc_7b_s32_a2` | `dt1_q25_gsm8k_dtc_7b_s32_a2` | `0` |
| <a id="run-800"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/dt1_q25_gsm8k_dtc_7b_s32_a3/merged.json; shard scores.json and samples`. | `dtc_7b_s32_a3` | `dt1_q25_gsm8k_dtc_7b_s32_a3` | `0` |
| <a id="run-804"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/dt1_q25_gsm8k_dtc_7b_s32_s900/merged.json; shard scores.json and samples`. | `dtc_7b_s32_s900` | `dt1_q25_gsm8k_dtc_7b_s32_s900` | `0` |
| <a id="run-808"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/dt1_q25_gsm8k_dtc_14b_a2/merged.json; shard scores.json and samples`. | `dtc_14b_a2` | `dt1_q25_gsm8k_dtc_14b_a2` | `0` |
| <a id="run-812"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/dt1_q25_gsm8k_dtc_14b_a3/merged.json; shard scores.json and samples`. | `dtc_14b_a3` | `dt1_q25_gsm8k_dtc_14b_a3` | `0` |
| <a id="run-816"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/dt1_q25_gsm8k_dtc_14b_s900/merged.json; shard scores.json and samples`. | `dtc_14b_s900` | `dt1_q25_gsm8k_dtc_14b_s900` | `0` |

**Repeated command — one run per table row.**

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/runs/consume/${RUN_1}/ckpt" --out "$NTDIFF_ROOT/runs/eval/${RUN_2}/s${shard}of8" --set aime --shard "${shard}/8" --max-tokens 4096 --prompt q25 --thinking 0 --seed ${SEED_1} --presence-penalty 0 --temperature 0 --samples 1
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `SEED_1` |
|---|---|---|---|
| <a id="run-797"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/dt1_q25_aime_dtc_7b_s32_a2/merged.json; shard scores.json and samples`. | `dtc_7b_s32_a2` | `dt1_q25_aime_dtc_7b_s32_a2` | `0` |
| <a id="run-801"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/dt1_q25_aime_dtc_7b_s32_a3/merged.json; shard scores.json and samples`. | `dtc_7b_s32_a3` | `dt1_q25_aime_dtc_7b_s32_a3` | `0` |
| <a id="run-805"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/dt1_q25_aime_dtc_7b_s32_s900/merged.json; shard scores.json and samples`. | `dtc_7b_s32_s900` | `dt1_q25_aime_dtc_7b_s32_s900` | `0` |
| <a id="run-809"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/dt1_q25_aime_dtc_14b_a2/merged.json; shard scores.json and samples`. | `dtc_14b_a2` | `dt1_q25_aime_dtc_14b_a2` | `0` |
| <a id="run-813"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/dt1_q25_aime_dtc_14b_a3/merged.json; shard scores.json and samples`. | `dtc_14b_a3` | `dt1_q25_aime_dtc_14b_a3` | `0` |
| <a id="run-817"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/dt1_q25_aime_dtc_14b_s900/merged.json; shard scores.json and samples`. | `dtc_14b_s900` | `dt1_q25_aime_dtc_14b_s900` | `0` |

<a id="run-798"></a>
**consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/dtc_7b_s32_a3`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_dtc_7b_s32_a3.txt:1`.

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/q25_7b" --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/dumpT_dtc" --tail 1 --alphas 3 --lr 5.3e-6 --attn sdpa32 --out "$NTDIFF_ROOT/runs/consume/dtc_7b_s32_a3"
```

<a id="run-802"></a>
**consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/dtc_7b_s32_s900`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_dtc_7b_s32_s900.txt:1`.

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/q25_7b" --steps 900 --tok-per-step 32768 --warmup 10 --ref matched --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/dumpT_dtc" --tail 1 --alphas 1 --lr 5.3e-6 --attn sdpa32 --out "$NTDIFF_ROOT/runs/consume/dtc_7b_s32_s900"
```

<a id="run-806"></a>
**consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/dtc_14b_a2`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_dtc_14b_a2.txt:1`.

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/q25_14b" --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/dumpT_dtc" --tail 1 --alphas 2 --lr 4.8e-6 --out "$NTDIFF_ROOT/runs/consume/dtc_14b_a2"
```

<a id="run-810"></a>
**consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/dtc_14b_a3`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_dtc_14b_a3.txt:1`.

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/q25_14b" --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/dumpT_dtc" --tail 1 --alphas 3 --lr 4.8e-6 --out "$NTDIFF_ROOT/runs/consume/dtc_14b_a3"
```

<a id="run-814"></a>
**consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/dtc_14b_s900`.

Arguments: `ops/v7dt_cluster.sh (inline arms fs_dtc_14b_s900.txt):1`.

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/q25_14b" --steps 900 --tok-per-step 32768 --warmup 10 --ref matched --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/dumpT_dtc" --tail 1 --alphas 1 --lr 4.8e-6 --out "$NTDIFF_ROOT/runs/consume/dtc_14b_s900"
```

</details>

<details>
<summary>ops/v7cx_cluster.sh — 25 commands</summary>

<a id="run-929"></a>
**apply_dt_mask.py** — writes `$NTDIFF_ROOT/models/q25_05b_dt`.

```bash
python "$EXPERIMENTS/rl/apply_dt_mask.py" --base "$NTDIFF_ROOT/models/q25_05b" --mask "$NTDIFF_ROOT/models/dt_masks/grpo/qwen2.5-0.5b-simplerl-zoo" --out "$NTDIFF_ROOT/models/q25_05b_dt"
```

<a id="run-930"></a>
**apply_dt_mask.py** — writes `$NTDIFF_ROOT/models/q25_7b_dt`.

```bash
python "$EXPERIMENTS/rl/apply_dt_mask.py" --base "$NTDIFF_ROOT/models/q25_7b" --mask "$NTDIFF_ROOT/models/dt_masks/grpo/qwen2.5-7b-simplerl-zoo" --out "$NTDIFF_ROOT/models/q25_7b_dt"
```

<a id="run-931"></a>
**apply_dt_mask.py** — writes `$NTDIFF_ROOT/models/q25_14b_dt`.

```bash
python "$EXPERIMENTS/rl/apply_dt_mask.py" --base "$NTDIFF_ROOT/models/q25_14b" --mask "$NTDIFF_ROOT/models/dt_masks/grpo/qwen2.5-14b-simplerl-zoo" --out "$NTDIFF_ROOT/models/q25_14b_dt"
```

<a id="run-932"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/dt0_q25_math500_q25_05b/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/q25_05b" --out "$NTDIFF_ROOT/runs/eval/dt0_q25_math500_q25_05b/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 4096 --prompt q25 --thinking 0 --seed 0 --presence-penalty 0 --temperature 0 --samples 1
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/dt0_q25_math500_q25_05b"
```

<a id="run-933"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/dt0_q25_math500_q25_05b_dt/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/q25_05b_dt" --out "$NTDIFF_ROOT/runs/eval/dt0_q25_math500_q25_05b_dt/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 4096 --prompt q25 --thinking 0 --seed 0 --presence-penalty 0 --temperature 0 --samples 1
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/dt0_q25_math500_q25_05b_dt"
```

<a id="run-934"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/dt0_q25_gsm8k_q25_05b/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/q25_05b" --out "$NTDIFF_ROOT/runs/eval/dt0_q25_gsm8k_q25_05b/s${shard}of8" --set gsm8k --shard "${shard}/8" --max-tokens 4096 --prompt q25 --thinking 0 --seed 0 --presence-penalty 0 --temperature 0 --samples 1
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/dt0_q25_gsm8k_q25_05b"
```

<a id="run-935"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/dt0_q25_gsm8k_q25_05b_dt/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/q25_05b_dt" --out "$NTDIFF_ROOT/runs/eval/dt0_q25_gsm8k_q25_05b_dt/s${shard}of8" --set gsm8k --shard "${shard}/8" --max-tokens 4096 --prompt q25 --thinking 0 --seed 0 --presence-penalty 0 --temperature 0 --samples 1
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/dt0_q25_gsm8k_q25_05b_dt"
```

<a id="run-936"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/dt0_q25_aime_q25_05b/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/q25_05b" --out "$NTDIFF_ROOT/runs/eval/dt0_q25_aime_q25_05b/s${shard}of8" --set aime --shard "${shard}/8" --max-tokens 4096 --prompt q25 --thinking 0 --seed 0 --presence-penalty 0 --temperature 0 --samples 1
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/dt0_q25_aime_q25_05b"
```

<a id="run-937"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/dt0_q25_aime_q25_05b_dt/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/q25_05b_dt" --out "$NTDIFF_ROOT/runs/eval/dt0_q25_aime_q25_05b_dt/s${shard}of8" --set aime --shard "${shard}/8" --max-tokens 4096 --prompt q25 --thinking 0 --seed 0 --presence-penalty 0 --temperature 0 --samples 1
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/dt0_q25_aime_q25_05b_dt"
```

<a id="run-938"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/dt0_q25_math500_q25_7b/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/q25_7b" --out "$NTDIFF_ROOT/runs/eval/dt0_q25_math500_q25_7b/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 4096 --prompt q25 --thinking 0 --seed 0 --presence-penalty 0 --temperature 0 --samples 1
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/dt0_q25_math500_q25_7b"
```

<a id="run-939"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/dt0_q25_math500_q25_7b_dt/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/q25_7b_dt" --out "$NTDIFF_ROOT/runs/eval/dt0_q25_math500_q25_7b_dt/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 4096 --prompt q25 --thinking 0 --seed 0 --presence-penalty 0 --temperature 0 --samples 1
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/dt0_q25_math500_q25_7b_dt"
```

<a id="run-940"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/dt0_q25_gsm8k_q25_7b/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/q25_7b" --out "$NTDIFF_ROOT/runs/eval/dt0_q25_gsm8k_q25_7b/s${shard}of8" --set gsm8k --shard "${shard}/8" --max-tokens 4096 --prompt q25 --thinking 0 --seed 0 --presence-penalty 0 --temperature 0 --samples 1
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/dt0_q25_gsm8k_q25_7b"
```

<a id="run-941"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/dt0_q25_gsm8k_q25_7b_dt/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/q25_7b_dt" --out "$NTDIFF_ROOT/runs/eval/dt0_q25_gsm8k_q25_7b_dt/s${shard}of8" --set gsm8k --shard "${shard}/8" --max-tokens 4096 --prompt q25 --thinking 0 --seed 0 --presence-penalty 0 --temperature 0 --samples 1
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/dt0_q25_gsm8k_q25_7b_dt"
```

<a id="run-942"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/dt0_q25_aime_q25_7b/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/q25_7b" --out "$NTDIFF_ROOT/runs/eval/dt0_q25_aime_q25_7b/s${shard}of8" --set aime --shard "${shard}/8" --max-tokens 4096 --prompt q25 --thinking 0 --seed 0 --presence-penalty 0 --temperature 0 --samples 1
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/dt0_q25_aime_q25_7b"
```

<a id="run-943"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/dt0_q25_aime_q25_7b_dt/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/q25_7b_dt" --out "$NTDIFF_ROOT/runs/eval/dt0_q25_aime_q25_7b_dt/s${shard}of8" --set aime --shard "${shard}/8" --max-tokens 4096 --prompt q25 --thinking 0 --seed 0 --presence-penalty 0 --temperature 0 --samples 1
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/dt0_q25_aime_q25_7b_dt"
```

<a id="run-944"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/dt0_q25_math500_q25_14b/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/q25_14b" --out "$NTDIFF_ROOT/runs/eval/dt0_q25_math500_q25_14b/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 4096 --prompt q25 --thinking 0 --seed 0 --presence-penalty 0 --temperature 0 --samples 1
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/dt0_q25_math500_q25_14b"
```

<a id="run-945"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/dt0_q25_math500_q25_14b_dt/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/q25_14b_dt" --out "$NTDIFF_ROOT/runs/eval/dt0_q25_math500_q25_14b_dt/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 4096 --prompt q25 --thinking 0 --seed 0 --presence-penalty 0 --temperature 0 --samples 1
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/dt0_q25_math500_q25_14b_dt"
```

<a id="run-946"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/dt0_q25_gsm8k_q25_14b/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/q25_14b" --out "$NTDIFF_ROOT/runs/eval/dt0_q25_gsm8k_q25_14b/s${shard}of8" --set gsm8k --shard "${shard}/8" --max-tokens 4096 --prompt q25 --thinking 0 --seed 0 --presence-penalty 0 --temperature 0 --samples 1
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/dt0_q25_gsm8k_q25_14b"
```

<a id="run-947"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/dt0_q25_gsm8k_q25_14b_dt/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/q25_14b_dt" --out "$NTDIFF_ROOT/runs/eval/dt0_q25_gsm8k_q25_14b_dt/s${shard}of8" --set gsm8k --shard "${shard}/8" --max-tokens 4096 --prompt q25 --thinking 0 --seed 0 --presence-penalty 0 --temperature 0 --samples 1
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/dt0_q25_gsm8k_q25_14b_dt"
```

<a id="run-948"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/dt0_q25_aime_q25_14b/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/q25_14b" --out "$NTDIFF_ROOT/runs/eval/dt0_q25_aime_q25_14b/s${shard}of8" --set aime --shard "${shard}/8" --max-tokens 4096 --prompt q25 --thinking 0 --seed 0 --presence-penalty 0 --temperature 0 --samples 1
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/dt0_q25_aime_q25_14b"
```

<a id="run-949"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/dt0_q25_aime_q25_14b_dt/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/q25_14b_dt" --out "$NTDIFF_ROOT/runs/eval/dt0_q25_aime_q25_14b_dt/s${shard}of8" --set aime --shard "${shard}/8" --max-tokens 4096 --prompt q25 --thinking 0 --seed 0 --presence-penalty 0 --temperature 0 --samples 1
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/dt0_q25_aime_q25_14b_dt"
```

<a id="run-950"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/dt0_abel_math500_q25_05b/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/q25_05b" --out "$NTDIFF_ROOT/runs/eval/dt0_abel_math500_q25_05b/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 4096 --prompt abel --thinking 0 --seed 0 --presence-penalty 0 --temperature 0 --samples 1
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/dt0_abel_math500_q25_05b"
```

<a id="run-951"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/dt0_abel_math500_q25_05b_dt/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/q25_05b_dt" --out "$NTDIFF_ROOT/runs/eval/dt0_abel_math500_q25_05b_dt/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 4096 --prompt abel --thinking 0 --seed 0 --presence-penalty 0 --temperature 0 --samples 1
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/dt0_abel_math500_q25_05b_dt"
```

<a id="run-952"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/dt0_abel_gsm8k_q25_05b/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/q25_05b" --out "$NTDIFF_ROOT/runs/eval/dt0_abel_gsm8k_q25_05b/s${shard}of8" --set gsm8k --shard "${shard}/8" --max-tokens 4096 --prompt abel --thinking 0 --seed 0 --presence-penalty 0 --temperature 0 --samples 1
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/dt0_abel_gsm8k_q25_05b"
```

<a id="run-953"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/dt0_abel_gsm8k_q25_05b_dt/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/q25_05b_dt" --out "$NTDIFF_ROOT/runs/eval/dt0_abel_gsm8k_q25_05b_dt/s${shard}of8" --set gsm8k --shard "${shard}/8" --max-tokens 4096 --prompt abel --thinking 0 --seed 0 --presence-penalty 0 --temperature 0 --samples 1
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/dt0_abel_gsm8k_q25_05b_dt"
```

</details>

