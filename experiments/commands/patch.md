<a id="patch"></a>
# Sign flip and mixed files

Flipping, mixing, and chaining diffs: inverse tilt and 2-/3-file composition. Waves: C38e, C47, composition waves 69/72/74/118. Notebook lines (internal identifiers): 6184, 7164; composition records before ver9. GPU; existing loop and MEMIT files; no new research trainer.

[Study index and environment](../README.md)

Each entry names its original job; an `arms` line names the exact argument file and line when applicable. Job provenance names are paths relative to the private research trial, retained as identifiers; they are not dependencies on that private checkout. Commands below refer only to the public code and the local artifact layout. Outputs shown are the run's output root or principal result; additional side effects such as fact lists and model directories are listed in the module docstrings.

For grouped commands, substitute each `${RUN_n}` / `${SEED_n}` with the literal value in one table row before running. Each row is one original command; outputs and arms provenance remain beside it. Other shell variables retain their usual meaning. Commands with other argument differences stay separate.

<details>
<summary>ops/v7bk_cluster.sh — 50 commands</summary>

**Repeated command — one run per table row.**

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/runs/consume/${RUN_1}/ckpt" --out "$NTDIFF_ROOT/runs/eval/${RUN_2}/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed ${SEED_1} --presence-penalty 0
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `SEED_1` |
|---|---|---|---|
| <a id="run-156"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_m2_loop_a1/merged.json; shard scores.json and samples`. | `m2_loop_a1` | `m5np_m2_loop_a1` | `0` |
| <a id="run-157"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_m4_loop_a1/merged.json; shard scores.json and samples`. | `m4_loop_a1` | `m5np_m4_loop_a1` | `0` |
| <a id="run-158"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_m4_loop_a05/merged.json; shard scores.json and samples`. | `m4_loop_a05` | `m5np_m4_loop_a05` | `0` |
| <a id="run-159"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_m4_loop_a2/merged.json; shard scores.json and samples`. | `m4_loop_a2` | `m5np_m4_loop_a2` | `0` |
| <a id="run-160"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_m4_loop_null/merged.json; shard scores.json and samples`. | `m4_loop_null` | `m5np_m4_loop_null` | `0` |
| <a id="run-161"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_m4_loop_a1_s1/merged.json; shard scores.json and samples`. | `m4_loop_a1_s1` | `m5np_m4_loop_a1_s1` | `0` |
| <a id="run-162"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_m4_loop_a05_s1/merged.json; shard scores.json and samples`. | `m4_loop_a05_s1` | `m5np_m4_loop_a05_s1` | `0` |
| <a id="run-163"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_m2_loop_a05/merged.json; shard scores.json and samples`. | `m2_loop_a05` | `m5np_m2_loop_a05` | `0` |
| <a id="run-164"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_ep7_loop_2b/merged.json; shard scores.json and samples`. | `ep7_loop_2b` | `m5np_ep7_loop_2b` | `0` |
| <a id="run-165"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_ep6_loop_4b/merged.json; shard scores.json and samples`. | `ep6_loop_4b` | `m5np_ep6_loop_4b` | `0` |
| <a id="run-166"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_ep5_loop_9b/merged.json; shard scores.json and samples`. | `ep5_loop_9b` | `m5np_ep5_loop_9b` | `0` |
| <a id="run-167"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_m4_loop_neg/merged.json; shard scores.json and samples`. | `m4_loop_neg` | `m5np_m4_loop_neg` | `0` |
| <a id="run-168"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_m2_loop_neg/merged.json; shard scores.json and samples`. | `m2_loop_neg` | `m5np_m2_loop_neg` | `0` |
| <a id="run-169"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_ep4_loop_27b/merged.json; shard scores.json and samples`. | `ep4_loop_27b` | `m5np_ep4_loop_27b` | `0` |
| <a id="run-1043"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rel_loop_2b_sq/merged.json; shard scores.json and samples`. | `rel_loop_2b_sq` | `m5np_rel_loop_2b_sq` | `0` |
| <a id="run-1045"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rel_loop_2b_sd1/merged.json; shard scores.json and samples`. | `rel_loop_2b_sd1` | `m5np_rel_loop_2b_sd1` | `0` |
| <a id="run-1047"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rel_loop_2b_sd2/merged.json; shard scores.json and samples`. | `rel_loop_2b_sd2` | `m5np_rel_loop_2b_sd2` | `0` |
| <a id="run-1049"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rel_loop_2b_sq_sd1/merged.json; shard scores.json and samples`. | `rel_loop_2b_sq_sd1` | `m5np_rel_loop_2b_sq_sd1` | `0` |
| <a id="run-1051"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rel_loop_4b_sq/merged.json; shard scores.json and samples`. | `rel_loop_4b_sq` | `m5np_rel_loop_4b_sq` | `0` |
| <a id="run-1053"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rel_loop_4b_sd1/merged.json; shard scores.json and samples`. | `rel_loop_4b_sd1` | `m5np_rel_loop_4b_sd1` | `0` |
| <a id="run-1055"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rel_loop_4b_sd2/merged.json; shard scores.json and samples`. | `rel_loop_4b_sd2` | `m5np_rel_loop_4b_sd2` | `0` |
| <a id="run-1057"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rel_loop_4b_sq_sd1/merged.json; shard scores.json and samples`. | `rel_loop_4b_sq_sd1` | `m5np_rel_loop_4b_sq_sd1` | `0` |
| <a id="run-1060"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_F9p_sd1/merged.json; shard scores.json and samples`. | `F9p_sd1` | `m5np_F9p_sd1` | `0` |
| <a id="run-1063"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_F9p_sq_sd1/merged.json; shard scores.json and samples`. | `F9p_sq_sd1` | `m5np_F9p_sq_sd1` | `0` |
| <a id="run-1066"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_F27p_sd1/merged.json; shard scores.json and samples`. | `F27p_sd1` | `m5np_F27p_sd1` | `0` |
| <a id="run-1069"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_F27p_sq_sd1/merged.json; shard scores.json and samples`. | `F27p_sq_sd1` | `m5np_F27p_sq_sd1` | `0` |

<a id="run-1034"></a>
**consume.py** — writes `$NTDIFF_ROOT/runs/consume/rel_loop_2b_sq`.

Arguments: `ops/v7bk_cluster.sh (inline arms v7bk_small.txt):1`.

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base2b" --steps 300 --tok-per-step 32768 --warmup 10 --mb-tok 8192 --ref matched --tail 1 --files "$NTDIFF_ROOT/runs/py/dumpT_loop" --alphas 1 --lr 7e-6 --out "$NTDIFF_ROOT/runs/consume/rel_loop_2b_sq"
```

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base2b" --steps 300 --tok-per-step 32768 --warmup 10 --mb-tok 8192 --ref matched --tail 1 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 1 --lr 1e-5 --seed ${SEED_1} --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `SEED_1` |
|---|---|---|---|
| <a id="run-1035"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rel_loop_2b_sd1`.<br>Arguments: `ops/v7bk_cluster.sh (inline arms v7bk_small.txt):2`. | `dumpT_loop` | `rel_loop_2b_sd1` | `1` |
| <a id="run-1036"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rel_loop_2b_sd2`.<br>Arguments: `ops/v7bk_cluster.sh (inline arms v7bk_small.txt):3`. | `dumpT_loop` | `rel_loop_2b_sd2` | `2` |

<a id="run-1037"></a>
**consume.py** — writes `$NTDIFF_ROOT/runs/consume/rel_loop_2b_sq_sd1`.

Arguments: `ops/v7bk_cluster.sh (inline arms v7bk_small.txt):4`.

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base2b" --steps 300 --tok-per-step 32768 --warmup 10 --mb-tok 8192 --ref matched --tail 1 --files "$NTDIFF_ROOT/runs/py/dumpT_loop" --alphas 1 --lr 7e-6 --seed 1 --out "$NTDIFF_ROOT/runs/consume/rel_loop_2b_sq_sd1"
```

<a id="run-1038"></a>
**consume.py** — writes `$NTDIFF_ROOT/runs/consume/rel_loop_4b_sq`.

Arguments: `ops/v7bk_cluster.sh (inline arms v7bk_small.txt):5`.

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base4b" --steps 300 --tok-per-step 32768 --warmup 10 --mb-tok 2048 --chunk 512 --ref matched --tail 1 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/dumpT_loop" --alphas 1 --lr 6.3e-6 --out "$NTDIFF_ROOT/runs/consume/rel_loop_4b_sq"
```

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base4b" --steps 300 --tok-per-step 32768 --warmup 10 --mb-tok 2048 --chunk 512 --ref matched --tail 1 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 1 --lr 1e-5 --seed ${SEED_1} --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `SEED_1` |
|---|---|---|---|
| <a id="run-1039"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rel_loop_4b_sd1`.<br>Arguments: `ops/v7bk_cluster.sh (inline arms v7bk_small.txt):6`. | `dumpT_loop` | `rel_loop_4b_sd1` | `1` |
| <a id="run-1040"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rel_loop_4b_sd2`.<br>Arguments: `ops/v7bk_cluster.sh (inline arms v7bk_small.txt):7`. | `dumpT_loop` | `rel_loop_4b_sd2` | `2` |

<a id="run-1041"></a>
**consume.py** — writes `$NTDIFF_ROOT/runs/consume/rel_loop_4b_sq_sd1`.

Arguments: `ops/v7bk_cluster.sh (inline arms v7bk_small.txt):8`.

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base4b" --steps 300 --tok-per-step 32768 --warmup 10 --mb-tok 2048 --chunk 512 --ref matched --tail 1 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/dumpT_loop" --alphas 1 --lr 6.3e-6 --seed 1 --out "$NTDIFF_ROOT/runs/consume/rel_loop_4b_sq_sd1"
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
| <a id="run-1042"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5_rel_loop_2b_sq/merged.json; shard scores.json and samples`. | `rel_loop_2b_sq` | `m5_rel_loop_2b_sq` | `0` |
| <a id="run-1044"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5_rel_loop_2b_sd1/merged.json; shard scores.json and samples`. | `rel_loop_2b_sd1` | `m5_rel_loop_2b_sd1` | `0` |
| <a id="run-1046"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5_rel_loop_2b_sd2/merged.json; shard scores.json and samples`. | `rel_loop_2b_sd2` | `m5_rel_loop_2b_sd2` | `0` |
| <a id="run-1048"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5_rel_loop_2b_sq_sd1/merged.json; shard scores.json and samples`. | `rel_loop_2b_sq_sd1` | `m5_rel_loop_2b_sq_sd1` | `0` |
| <a id="run-1050"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5_rel_loop_4b_sq/merged.json; shard scores.json and samples`. | `rel_loop_4b_sq` | `m5_rel_loop_4b_sq` | `0` |
| <a id="run-1052"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5_rel_loop_4b_sd1/merged.json; shard scores.json and samples`. | `rel_loop_4b_sd1` | `m5_rel_loop_4b_sd1` | `0` |
| <a id="run-1054"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5_rel_loop_4b_sd2/merged.json; shard scores.json and samples`. | `rel_loop_4b_sd2` | `m5_rel_loop_4b_sd2` | `0` |
| <a id="run-1056"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5_rel_loop_4b_sq_sd1/merged.json; shard scores.json and samples`. | `rel_loop_4b_sq_sd1` | `m5_rel_loop_4b_sq_sd1` | `0` |
| <a id="run-1059"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5_F9p_sd1/merged.json; shard scores.json and samples`. | `F9p_sd1` | `m5_F9p_sd1` | `0` |
| <a id="run-1062"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5_F9p_sq_sd1/merged.json; shard scores.json and samples`. | `F9p_sq_sd1` | `m5_F9p_sq_sd1` | `0` |
| <a id="run-1065"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5_F27p_sd1/merged.json; shard scores.json and samples`. | `F27p_sd1` | `m5_F27p_sd1` | `0` |
| <a id="run-1068"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5_F27p_sq_sd1/merged.json; shard scores.json and samples`. | `F27p_sq_sd1` | `m5_F27p_sq_sd1` | `0` |

<a id="run-1058"></a>
**consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/F9p_sd1`.

Arguments: `ops/v7bk_cluster.sh (inline arms fs_F9p_sd1.txt):1`.

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/base9b" --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --tail 1 --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/dumpT_loop" --alphas 1 --seed 1 --lr 1e-5 --out "$NTDIFF_ROOT/runs/consume/F9p_sd1"
```

<a id="run-1061"></a>
**consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/F9p_sq_sd1`.

Arguments: `ops/v7bk_cluster.sh (inline arms fs_F9p_sq_sd1.txt):1`.

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/base9b" --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --tail 1 --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/dumpT_loop" --alphas 1 --seed 1 --lr 5e-6 --out "$NTDIFF_ROOT/runs/consume/F9p_sq_sd1"
```

<a id="run-1064"></a>
**consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/F27p_sd1`.

Arguments: `ops/v7bk_cluster.sh (inline arms fs_F27p_sd1.txt):1`.

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/base27b" --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --tail 1 --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/dumpT_loop" --alphas 1 --seed 1 --lr 1e-5 --out "$NTDIFF_ROOT/runs/consume/F27p_sd1"
```

<a id="run-1067"></a>
**consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/F27p_sq_sd1`.

Arguments: `ops/v7bk_cluster.sh (inline arms fs_F27p_sq_sd1.txt):1`.

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/base27b" --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --tail 1 --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/dumpT_loop" --alphas 1 --seed 1 --lr 4.5e-6 --out "$NTDIFF_ROOT/runs/consume/F27p_sq_sd1"
```

</details>

<details>
<summary>ops/v7ca_cluster.sh — 23 commands</summary>

<a id="run-251"></a>
**shuffle_file.py** — writes `$NTDIFF_ROOT/runs/py/null_loopT_s1`.

```bash
python -m ntdiff.file.shuffle --src "$NTDIFF_ROOT/runs/py/dumpT_loop" --out "$NTDIFF_ROOT/runs/py/null_loopT_s1" --seed 1 --deciles 10
```

**Repeated command — one run per table row.**

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/base27b" --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --tail 1 --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas -1 --lr 4.5e-6 --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-252"></a> **consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/negnull_27b_sq`.<br>Arguments: `ops/v7ca_cluster.sh (inline arms fs_negnull_27b_sq.txt):1`. | `null_loopT` | `negnull_27b_sq` |
| <a id="run-254"></a> **consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/negF27p_sq`.<br>Arguments: `ops/v7ca_cluster.sh (inline arms fs_negF27p_sq.txt):1`. | `dumpT_loop` | `negF27p_sq` |

**Repeated command — one run per table row.**

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/runs/consume/${RUN_1}/ckpt" --out "$NTDIFF_ROOT/runs/eval/${RUN_2}/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed ${SEED_1} --presence-penalty 0
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `SEED_1` |
|---|---|---|---|
| <a id="run-253"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_negnull_27b_sq/merged.json; shard scores.json and samples`. | `negnull_27b_sq` | `m5np_negnull_27b_sq` | `0` |
| <a id="run-255"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_negF27p_sq/merged.json; shard scores.json and samples`. | `negF27p_sq` | `m5np_negF27p_sq` | `0` |
| <a id="run-257"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_null_d1_27b_sq_sd1/merged.json; shard scores.json and samples`. | `null_d1_27b_sq_sd1` | `m5np_null_d1_27b_sq_sd1` | `0` |
| <a id="run-259"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_lb_27b_sq_sd1/merged.json; shard scores.json and samples`. | `lb_27b_sq_sd1` | `m5np_lb_27b_sq_sd1` | `0` |
| <a id="run-261"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_null_s1_27b_sq/merged.json; shard scores.json and samples`. | `null_s1_27b_sq` | `m5np_null_s1_27b_sq` | `0` |
| <a id="run-263"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_F27p_sq_sd2/merged.json; shard scores.json and samples`. | `F27p_sq_sd2` | `m5np_F27p_sq_sd2` | `0` |
| <a id="run-265"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_negnull_9b_sq/merged.json; shard scores.json and samples`. | `negnull_9b_sq` | `m5np_negnull_9b_sq` | `0` |
| <a id="run-267"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_negF9p_sq/merged.json; shard scores.json and samples`. | `negF9p_sq` | `m5np_negF9p_sq` | `0` |
| <a id="run-269"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_null_d1_9b_sq_sd1/merged.json; shard scores.json and samples`. | `null_d1_9b_sq_sd1` | `m5np_null_d1_9b_sq_sd1` | `0` |
| <a id="run-271"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_null_loopT_9b_sq_sd1/merged.json; shard scores.json and samples`. | `null_loopT_9b_sq_sd1` | `m5np_null_loopT_9b_sq_sd1` | `0` |
| <a id="run-273"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_lb_9b_sq_sd1/merged.json; shard scores.json and samples`. | `lb_9b_sq_sd1` | `m5np_lb_9b_sq_sd1` | `0` |

**Repeated command — one run per table row.**

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/base27b" --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --tail 1 --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 1 --seed ${SEED_1} --lr 4.5e-6 --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `SEED_1` |
|---|---|---|---|
| <a id="run-256"></a> **consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/null_d1_27b_sq_sd1`.<br>Arguments: `ops/v7ca_cluster.sh (inline arms fs_null_d1_27b_sq_sd1.txt):1`. | `null_loopT_d1` | `null_d1_27b_sq_sd1` | `1` |
| <a id="run-258"></a> **consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/lb_27b_sq_sd1`.<br>Arguments: `ops/v7ca_cluster.sh (inline arms fs_lb_27b_sq_sd1.txt):1`. | `dumpT_loopbias` | `lb_27b_sq_sd1` | `1` |
| <a id="run-262"></a> **consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/F27p_sq_sd2`.<br>Arguments: `ops/v7ca_cluster.sh (inline arms fs_F27p_sq_sd2.txt):1`. | `dumpT_loop` | `F27p_sq_sd2` | `2` |

<a id="run-260"></a>
**consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/null_s1_27b_sq`.

Arguments: `ops/v7ca_cluster.sh (inline arms fs_null_s1_27b_sq.txt):1`.

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/base27b" --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --tail 1 --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/null_loopT_s1" --alphas 1 --lr 4.5e-6 --out "$NTDIFF_ROOT/runs/consume/null_s1_27b_sq"
```

**Repeated command — one run per table row.**

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/base9b" --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --tail 1 --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas -1 --lr 5e-6 --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-264"></a> **consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/negnull_9b_sq`.<br>Arguments: `ops/v7ca_cluster.sh (inline arms fs_negnull_9b_sq.txt):1`. | `null_loopT` | `negnull_9b_sq` |
| <a id="run-266"></a> **consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/negF9p_sq`.<br>Arguments: `ops/v7ca_cluster.sh (inline arms fs_negF9p_sq.txt):1`. | `dumpT_loop` | `negF9p_sq` |

**Repeated command — one run per table row.**

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/base9b" --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --tail 1 --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 1 --seed ${SEED_1} --lr 5e-6 --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `SEED_1` |
|---|---|---|---|
| <a id="run-268"></a> **consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/null_d1_9b_sq_sd1`.<br>Arguments: `ops/v7ca_cluster.sh (inline arms fs_null_d1_9b_sq_sd1.txt):1`. | `null_loopT_d1` | `null_d1_9b_sq_sd1` | `1` |
| <a id="run-270"></a> **consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/null_loopT_9b_sq_sd1`.<br>Arguments: `ops/v7ca_cluster.sh (inline arms fs_null_loopT_9b_sq_sd1.txt):1`. | `null_loopT` | `null_loopT_9b_sq_sd1` | `1` |
| <a id="run-272"></a> **consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/lb_9b_sq_sd1`.<br>Arguments: `ops/v7ca_cluster.sh (inline arms fs_lb_9b_sq_sd1.txt):1`. | `dumpT_loopbias` | `lb_9b_sq_sd1` | `1` |

</details>

<details>
<summary>ops/comprule_chain.sh — 7 commands</summary>

<a id="run-1266"></a>
**consume.py** — writes `$NTDIFF_ROOT/runs/consume/comp_rr_08`.

Arguments: `code/arms/wave118_comprule.txt:1`.

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base" --steps 600 --tok-per-step 32768 --lr 1e-5 --warmup 10 --ref matched --tail 1 --segment-steps 150 --files "$NTDIFF_ROOT/runs/py/rld_half_ruleA+$NTDIFF_ROOT/runs/py/rld_raw_ruleA+$NTDIFF_ROOT/runs/py/rld2_half_rule2A+$NTDIFF_ROOT/runs/py/rld2_raw_rule2A" --alphas 1+1+1+1 --out "$NTDIFF_ROOT/runs/consume/comp_rr_08"
```

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base2b" --steps 600 --tok-per-step 32768 --lr 1e-5 --warmup 10 --mb-tok 8192 --ref matched --tail 1 --segment-steps 150 --files "$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_2}+$NTDIFF_ROOT/runs/py/${RUN_3}+$NTDIFF_ROOT/runs/py/${RUN_4}" --alphas 1+1+1+1 --out "$NTDIFF_ROOT/runs/consume/${RUN_5}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `RUN_3` | `RUN_4` | `RUN_5` |
|---|---|---|---|---|---|
| <a id="run-1267"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/comp_rr_2b`.<br>Arguments: `code/arms/wave118_comprule.txt:2`. | `rld_half_ruleA` | `rld_raw_ruleA` | `rld2_half_rule2A` | `rld2_raw_rule2A` | `comp_rr_2b` |
| <a id="run-1268"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/comp_rn_2b`.<br>Arguments: `code/arms/wave118_comprule.txt:3`. | `rld_half_ruleA` | `rld_raw_ruleA` | `rld2_half_rnd2A` | `rld2_raw_rnd2A` | `comp_rn_2b` |

<a id="run-1269"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/genH_comp1`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "comp_rr_08=model:$NTDIFF_ROOT/runs/consume/comp_rr_08/ckpt+comp_rr_2b=model:$NTDIFF_ROOT/runs/consume/comp_rr_2b/ckpt+comp_rn_2b=model:$NTDIFF_ROOT/runs/consume/comp_rn_2b/ckpt" --facts facts_ruleH.json --out "$NTDIFF_ROOT/runs/py/genH_comp1"
```

<a id="run-1270"></a>
**rule_eval.py** — writes `$NTDIFF_ROOT/runs/py/rule_eval_comp1`.

```bash
python -m ntdiff.eval.facts --dirs "$NTDIFF_ROOT/runs/py/genH_comp1" --out "$NTDIFF_ROOT/runs/py/rule_eval_comp1"
```

<a id="run-1271"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/genH_comp2`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "comp_rr_08=model:$NTDIFF_ROOT/runs/consume/comp_rr_08/ckpt+comp_rr_2b=model:$NTDIFF_ROOT/runs/consume/comp_rr_2b/ckpt+comp_rn_2b=model:$NTDIFF_ROOT/runs/consume/comp_rn_2b/ckpt" --facts facts_rule2H.json --out "$NTDIFF_ROOT/runs/py/genH_comp2"
```

<a id="run-1272"></a>
**rule_eval.py** — writes `$NTDIFF_ROOT/runs/py/rule_eval_comp2`.

```bash
python -m ntdiff.eval.facts --dirs "$NTDIFF_ROOT/runs/py/genH_comp2" --tag 2 --out "$NTDIFF_ROOT/runs/py/rule_eval_comp2"
```

</details>

<details>
<summary>code/arms/wave69_comp.txt — 3 commands</summary>

<a id="run-2266"></a>
**consume.py** — writes `$NTDIFF_ROOT/runs/consume/c2_loopT_a1`.

Arguments: `code/arms/wave69_comp.txt:1`.

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base2b" --tok-per-step 32768 --lr 1e-5 --warmup 10 --mb-tok 8192 --ref matched --tail 1 --segment-steps 150 --steps 300 --files "$NTDIFF_ROOT/runs/py/dumpT_loop" --alphas 1 --out "$NTDIFF_ROOT/runs/consume/c2_loopT_a1"
```

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base2b" --tok-per-step 32768 --lr 1e-5 --warmup 10 --mb-tok 8192 --ref matched --tail 1 --segment-steps 150 --steps 600 --files "$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_2}+$NTDIFF_ROOT/runs/py/${RUN_3}" --alphas 1+1+1+1 --out "$NTDIFF_ROOT/runs/consume/${RUN_4}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `RUN_3` | `RUN_4` |
|---|---|---|---|---|
| <a id="run-2267"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/c2_comp_A`.<br>Arguments: `code/arms/wave69_comp.txt:2`. | `dumpT_loop` | `e3d_carrier_half_eA` | `e4d_raw_eA` | `c2_comp_A` |
| <a id="run-2268"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/c2_comp_B`.<br>Arguments: `code/arms/wave69_comp.txt:3`. | `dumpT_loop` | `e3d_carrier_half_eB` | `e4d_raw_eB` | `c2_comp_B` |

</details>

<details>
<summary>code/arms/wave72_comp4b.txt — 4 commands</summary>

<a id="run-2269"></a>
**consume.py** — writes `$NTDIFF_ROOT/runs/consume/c4_loopT_a1`.

Arguments: `code/arms/wave72_comp4b.txt:1`.

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base4b" --tok-per-step 32768 --lr 1e-5 --warmup 10 --mb-tok 2048 --chunk 512 --ref matched --segment-steps 100 --grad-ckpt 1 --tail 1 --steps 300 --files "$NTDIFF_ROOT/runs/py/dumpT_loop" --alphas 1 --out "$NTDIFF_ROOT/runs/consume/c4_loopT_a1"
```

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base4b" --tok-per-step 32768 --lr 1e-5 --warmup 10 --mb-tok 2048 --chunk 512 --ref matched --segment-steps 100 --grad-ckpt 1 --tail 1 --steps 600 --files "$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_2}+$NTDIFF_ROOT/runs/py/${RUN_3}" --alphas 1+1+1+1 --out "$NTDIFF_ROOT/runs/consume/${RUN_4}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `RUN_3` | `RUN_4` |
|---|---|---|---|---|
| <a id="run-2270"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/c4_comp_A`.<br>Arguments: `code/arms/wave72_comp4b.txt:2`. | `dumpT_loop` | `e3d_carrier_half_eA` | `e4d_raw_eA` | `c4_comp_A` |
| <a id="run-2271"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/c4_comp_B`.<br>Arguments: `code/arms/wave72_comp4b.txt:3`. | `dumpT_loop` | `e3d_carrier_half_eB` | `e4d_raw_eB` | `c4_comp_B` |

<a id="run-2272"></a>
**consume.py** — writes `$NTDIFF_ROOT/runs/consume/m4_loop_a1_s1`.

Arguments: `code/arms/wave72_comp4b.txt:4`.

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base4b" --tok-per-step 32768 --lr 1e-5 --warmup 10 --mb-tok 2048 --chunk 512 --ref matched --segment-steps 100 --grad-ckpt 1 --steps 300 --files "$NTDIFF_ROOT/runs/py/dump_loop" --alphas 1 --seed 1 --out "$NTDIFF_ROOT/runs/consume/m4_loop_a1_s1"
```

</details>

<details>
<summary>code/arms/wave74_tri.txt — 2 commands</summary>

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base2b" --tok-per-step 32768 --lr 1e-5 --warmup 10 --mb-tok 8192 --ref matched --tail 1 --segment-steps 150 --steps 900 --files "$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_2}+$NTDIFF_ROOT/runs/py/${RUN_3}+$NTDIFF_ROOT/runs/py/${RUN_4}+$NTDIFF_ROOT/runs/py/${RUN_5}" --alphas 1+1+1+1+1+1 --out "$NTDIFF_ROOT/runs/consume/${RUN_6}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `RUN_3` | `RUN_4` | `RUN_5` | `RUN_6` |
|---|---|---|---|---|---|---|
| <a id="run-2273"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/c2_tri_A`.<br>Arguments: `code/arms/wave74_tri.txt:1`. | `dumpT_loop` | `e3d_carrier_half_eA` | `e4d_raw_eA` | `e5d_halfA_eA` | `e5d_rawA_eA` | `c2_tri_A` |
| <a id="run-2274"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/c2_tri_B`.<br>Arguments: `code/arms/wave74_tri.txt:2`. | `dumpT_loop` | `e3d_carrier_half_eB` | `e4d_raw_eB` | `e5d_halfB_eB` | `e5d_rawB_eB` | `c2_tri_B` |

</details>

