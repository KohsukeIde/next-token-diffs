<a id="rotation"></a>
# Rotation and learning curves

Early rotation studies (a port of weight directions; the post's rotation edit is in rotation_edits.md): rotation port, random direction, MRT fact rotation, early steps and warm start. Waves: ROT-A/A2/B/D/E/G/H, MRT, FS-CV. Notebook lines (internal identifiers): 7639–7665, 7669, 7689–7691, 7718–7749. GPU; source/recipient models, file, CounterFact and wiki for MRT.

[Study index and environment](../README.md)

Each entry names its original job; an `arms` line names the exact argument file and line when applicable. Job provenance names are paths relative to the private research trial, retained as identifiers; they are not dependencies on that private checkout. Commands below refer only to the public code and the local artifact layout. Outputs shown are the run's output root or principal result; additional side effects such as fact lists and model directories are listed in the module docstrings.

For grouped commands, substitute each `${RUN_n}` / `${SEED_n}` with the literal value in one table row before running. Each row is one original command; outputs and arms provenance remain beside it. Other shell variables retain their usual meaning. Commands with other argument differences stay separate.

<details>
<summary>ops/v7rotb_cluster.sh — 12 commands</summary>

<a id="run-818"></a>
**rot_proxy.py** — writes `$NTDIFF_ROOT/runs/py/rotBctl_2b`.

```bash
python "$EXPERIMENTS/rotation/rot_proxy.py" --rec "$NTDIFF_ROOT/models/base2b" --source "$NTDIFF_ROOT/runs/py/rot_src/source.npz" --rot "$NTDIFF_ROOT/runs/py/rot_fit_base2b/rot.npz" --rot-json "$NTDIFF_ROOT/runs/py/rot_fit_base2b/rot.json" --file "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --configs "$EXPERIMENTS/rotation/configs/rot_Bctl_base2b.json" --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rotBctl_2b"
```

<a id="run-819"></a>
**rot_proxy.py** — writes `$NTDIFF_ROOT/runs/py/rotBctl_4b`.

```bash
python "$EXPERIMENTS/rotation/rot_proxy.py" --rec "$NTDIFF_ROOT/models/base4b" --source "$NTDIFF_ROOT/runs/py/rot_src/source.npz" --rot "$NTDIFF_ROOT/runs/py/rot_fit_base4b/rot.npz" --rot-json "$NTDIFF_ROOT/runs/py/rot_fit_base4b/rot.json" --file "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --configs "$EXPERIMENTS/rotation/configs/rot_Bctl_base4b.json" --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rotBctl_4b"
```

<a id="run-820"></a>
**rot_build.py** — writes `$NTDIFF_ROOT/runs/py/rotB_4b/ckpt`.

```bash
python "$EXPERIMENTS/rotation/rot_build.py" --rec "$NTDIFF_ROOT/models/base4b" --source "$NTDIFF_ROOT/runs/py/rot_src/source.npz" --rot "$NTDIFF_ROOT/runs/py/rot_fit_base4b/rot.npz" --config "$EXPERIMENTS/rotation/configs/rot_B_base4b_G_a.json" --out "$NTDIFF_ROOT/runs/py/rotB_4b/ckpt"
```

**Repeated command — one run per table row.**

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/runs/py/${RUN_1}/ckpt" --out "$NTDIFF_ROOT/runs/eval/${RUN_2}/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed ${SEED_1} --presence-penalty 0
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `SEED_1` |
|---|---|---|---|
| <a id="run-821"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rotB_4b/merged.json; shard scores.json and samples`. | `rotB_4b` | `m5np_rotB_4b` | `0` |
| <a id="run-824"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rotB_9b/merged.json; shard scores.json and samples`. | `rotB_9b` | `m5np_rotB_9b` | `0` |
| <a id="run-827"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rotB_27b/merged.json; shard scores.json and samples`. | `rotB_27b` | `m5np_rotB_27b` | `0` |
| <a id="run-829"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rotB_2b_r0n/merged.json; shard scores.json and samples`. | `rotB_2b_r0n` | `m5np_rotB_2b_r0n` | `0` |

<a id="run-822"></a>
**rot_proxy.py** — writes `$NTDIFF_ROOT/runs/py/rotBctl_9b`.

```bash
python "$EXPERIMENTS/rotation/rot_proxy.py" --rec "$NTDIFF_ROOT/models/base9b" --source "$NTDIFF_ROOT/runs/py/rot_src/source.npz" --rot "$NTDIFF_ROOT/runs/py/rot_fit_base9b/rot.npz" --rot-json "$NTDIFF_ROOT/runs/py/rot_fit_base9b/rot.json" --file "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --configs "$EXPERIMENTS/rotation/configs/rot_Bctl_base9b.json" --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rotBctl_9b"
```

<a id="run-823"></a>
**rot_build.py** — writes `$NTDIFF_ROOT/runs/py/rotB_9b/ckpt`.

```bash
python "$EXPERIMENTS/rotation/rot_build.py" --rec "$NTDIFF_ROOT/models/base9b" --source "$NTDIFF_ROOT/runs/py/rot_src/source.npz" --rot "$NTDIFF_ROOT/runs/py/rot_fit_base9b/rot.npz" --config "$EXPERIMENTS/rotation/configs/rot_B_base9b_G_a.json" --out "$NTDIFF_ROOT/runs/py/rotB_9b/ckpt"
```

<a id="run-825"></a>
**rot_proxy.py** — writes `$NTDIFF_ROOT/runs/py/rotBctl_27b`.

```bash
python "$EXPERIMENTS/rotation/rot_proxy.py" --rec "$NTDIFF_ROOT/models/base27b" --source "$NTDIFF_ROOT/runs/py/rot_src/source.npz" --rot "$NTDIFF_ROOT/runs/py/rot_fit_base27b/rot.npz" --rot-json "$NTDIFF_ROOT/runs/py/rot_fit_base27b/rot.json" --file "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --configs "$EXPERIMENTS/rotation/configs/rot_Bctl_base27b.json" --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rotBctl_27b"
```

<a id="run-826"></a>
**rot_build.py** — writes `$NTDIFF_ROOT/runs/py/rotB_27b/ckpt`.

```bash
python "$EXPERIMENTS/rotation/rot_build.py" --rec "$NTDIFF_ROOT/models/base27b" --source "$NTDIFF_ROOT/runs/py/rot_src/source.npz" --rot "$NTDIFF_ROOT/runs/py/rot_fit_base27b/rot.npz" --config "$EXPERIMENTS/rotation/configs/rot_B_base27b_G_b.json" --out "$NTDIFF_ROOT/runs/py/rotB_27b/ckpt"
```

<a id="run-828"></a>
**rot_build.py** — writes `$NTDIFF_ROOT/runs/py/rotB_2b_r0n/ckpt`.

```bash
python "$EXPERIMENTS/rotation/rot_build.py" --rec "$NTDIFF_ROOT/models/base2b" --source "$NTDIFF_ROOT/runs/py/rot_src/source.npz" --rot "$NTDIFF_ROOT/runs/py/rot_fit_base2b/rot.npz" --config "$EXPERIMENTS/rotation/configs/rot_B_base2b_G_a_r0n.json" --out "$NTDIFF_ROOT/runs/py/rotB_2b_r0n/ckpt"
```

</details>

<details>
<summary>ops/v7rotd_cluster.sh — 8 commands</summary>

**Repeated command — one run per table row.**

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/runs/py/${RUN_1}/ckpt" --out "$NTDIFF_ROOT/runs/eval/${RUN_2}/s${shard}of8" --set aime --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed ${SEED_1} --presence-penalty 0
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `SEED_1` |
|---|---|---|---|
| <a id="run-830"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_rotG_2b_a/merged.json; shard scores.json and samples`. | `rotG_2b_a` | `aime_np_rotG_2b_a` | `0` |
| <a id="run-832"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_rotB_4b/merged.json; shard scores.json and samples`. | `rotB_4b` | `aime_np_rotB_4b` | `0` |
| <a id="run-834"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_rotB_9b/merged.json; shard scores.json and samples`. | `rotB_9b` | `aime_np_rotB_9b` | `0` |
| <a id="run-836"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_rotB_27b/merged.json; shard scores.json and samples`. | `rotB_27b` | `aime_np_rotB_27b` | `0` |

**Repeated command — one run per table row.**

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/runs/py/${RUN_1}/ckpt" --out "$NTDIFF_ROOT/runs/eval/${RUN_2}/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed ${SEED_1} --presence-penalty 0
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `SEED_1` |
|---|---|---|---|
| <a id="run-831"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rotG_2b_a_sd1/merged.json; shard scores.json and samples`. | `rotG_2b_a` | `m5np_rotG_2b_a_sd1` | `1` |
| <a id="run-833"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rotB_4b_sd1/merged.json; shard scores.json and samples`. | `rotB_4b` | `m5np_rotB_4b_sd1` | `1` |
| <a id="run-835"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rotB_9b_sd1/merged.json; shard scores.json and samples`. | `rotB_9b` | `m5np_rotB_9b_sd1` | `1` |
| <a id="run-837"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rotB_27b_sd1/merged.json; shard scores.json and samples`. | `rotB_27b` | `m5np_rotB_27b_sd1` | `1` |

</details>

<details>
<summary>ops/v7rote_cluster.sh — 4 commands</summary>

<a id="run-838"></a>
**rot_proxy.py** — writes `$NTDIFF_ROOT/runs/py/rotE_2b`.

```bash
python "$EXPERIMENTS/rotation/rot_proxy.py" --rec "$NTDIFF_ROOT/models/base2b" --source "$NTDIFF_ROOT/runs/py/rot_src/source.npz" --rot "$NTDIFF_ROOT/runs/py/rot_fit_base2b/rot.npz" --rot-json "$NTDIFF_ROOT/runs/py/rot_fit_base2b/rot.json" --file "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --configs "$EXPERIMENTS/rotation/configs/rot_E_base2b.json" --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rotE_2b"
```

<a id="run-839"></a>
**rot_proxy.py** — writes `$NTDIFF_ROOT/runs/py/rotE_4b`.

```bash
python "$EXPERIMENTS/rotation/rot_proxy.py" --rec "$NTDIFF_ROOT/models/base4b" --source "$NTDIFF_ROOT/runs/py/rot_src/source.npz" --rot "$NTDIFF_ROOT/runs/py/rot_fit_base4b/rot.npz" --rot-json "$NTDIFF_ROOT/runs/py/rot_fit_base4b/rot.json" --file "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --configs "$EXPERIMENTS/rotation/configs/rot_E_base4b.json" --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rotE_4b"
```

<a id="run-840"></a>
**rot_proxy.py** — writes `$NTDIFF_ROOT/runs/py/rotE_9b`.

```bash
python "$EXPERIMENTS/rotation/rot_proxy.py" --rec "$NTDIFF_ROOT/models/base9b" --source "$NTDIFF_ROOT/runs/py/rot_src/source.npz" --rot "$NTDIFF_ROOT/runs/py/rot_fit_base9b/rot.npz" --rot-json "$NTDIFF_ROOT/runs/py/rot_fit_base9b/rot.json" --file "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --configs "$EXPERIMENTS/rotation/configs/rot_E_base9b.json" --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rotE_9b"
```

<a id="run-841"></a>
**rot_proxy.py** — writes `$NTDIFF_ROOT/runs/py/rotE_27b`.

```bash
python "$EXPERIMENTS/rotation/rot_proxy.py" --rec "$NTDIFF_ROOT/models/base27b" --source "$NTDIFF_ROOT/runs/py/rot_src/source.npz" --rot "$NTDIFF_ROOT/runs/py/rot_fit_base27b/rot.npz" --rot-json "$NTDIFF_ROOT/runs/py/rot_fit_base27b/rot.json" --file "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --configs "$EXPERIMENTS/rotation/configs/rot_E_base27b.json" --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rotE_27b"
```

</details>

<details>
<summary>ops/v7rotg_cluster.sh — 42 commands</summary>

<a id="run-842"></a>
**consume.py** — writes `$NTDIFF_ROOT/runs/consume/rrandc_2b`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7rotg_n2b.txt:1`.

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base2b" --steps 300 --tok-per-step 32768 --warmup 10 --mb-tok 8192 --ref matched --tail 1 --files "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --alphas 1 --lr 7e-6 --save-steps 10+25+50+100+200 --out "$NTDIFF_ROOT/runs/consume/rrandc_2b"
```

<a id="run-843"></a>
**consume.py** — writes `$NTDIFF_ROOT/runs/consume/rrandc_2b_sd1`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7rotg_n2b.txt:2`.

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base2b" --steps 300 --tok-per-step 32768 --warmup 10 --mb-tok 8192 --ref matched --tail 1 --files "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --alphas 1 --lr 7e-6 --save-steps 10+25+50+100+200 --seed 1 --out "$NTDIFF_ROOT/runs/consume/rrandc_2b_sd1"
```

**Repeated command — one run per table row.**

```bash
python "$EXPERIMENTS/rotation/consume.py" --init "$NTDIFF_ROOT/runs/py/${RUN_1}/ckpt" --ref-model "$NTDIFF_ROOT/models/base2b" --steps 300 --tok-per-step 32768 --warmup 10 --mb-tok 8192 --ref matched --tail 1 --files "$NTDIFF_ROOT/runs/py/${RUN_2}" --alphas 1 --lr 7e-6 --save-steps 10+25+50+100+200 --out "$NTDIFF_ROOT/runs/consume/${RUN_3}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `RUN_3` |
|---|---|---|---|
| <a id="run-844"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rwarm_2b`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7rotg_n2b.txt:3`. | `rotG_2b_a` | `dumpT_loop_rand` | `rwarm_2b` |
| <a id="run-846"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rwarm0_2b`.<br>Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7rotg_n2b.txt:5`. | `rotB_2b_r0n` | `dumpT_loop_rand` | `rwarm0_2b` |

<a id="run-845"></a>
**consume.py** — writes `$NTDIFF_ROOT/runs/consume/rwarm_2b_sd1`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7rotg_n2b.txt:4`.

```bash
python "$EXPERIMENTS/rotation/consume.py" --init "$NTDIFF_ROOT/runs/py/rotG_2b_a/ckpt" --ref-model "$NTDIFF_ROOT/models/base2b" --steps 300 --tok-per-step 32768 --warmup 10 --mb-tok 8192 --ref matched --tail 1 --files "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --alphas 1 --lr 7e-6 --save-steps 10+25+50+100+200 --seed 1 --out "$NTDIFF_ROOT/runs/consume/rwarm_2b_sd1"
```

**Repeated command — one run per table row.**

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/runs/consume/${RUN_1}/ckpt_step10" --out "$NTDIFF_ROOT/runs/eval/${RUN_2}/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed ${SEED_1} --presence-penalty 0
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `SEED_1` |
|---|---|---|---|
| <a id="run-847"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rrandc_2b_s10/merged.json; shard scores.json and samples`. | `rrandc_2b` | `m5np_rrandc_2b_s10` | `0` |
| <a id="run-852"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rrandc_2b_sd1_s10/merged.json; shard scores.json and samples`. | `rrandc_2b_sd1` | `m5np_rrandc_2b_sd1_s10` | `0` |
| <a id="run-857"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rwarm_2b_s10/merged.json; shard scores.json and samples`. | `rwarm_2b` | `m5np_rwarm_2b_s10` | `0` |
| <a id="run-862"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rwarm_2b_sd1_s10/merged.json; shard scores.json and samples`. | `rwarm_2b_sd1` | `m5np_rwarm_2b_sd1_s10` | `0` |
| <a id="run-867"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rwarm0_2b_s10/merged.json; shard scores.json and samples`. | `rwarm0_2b` | `m5np_rwarm0_2b_s10` | `0` |
| <a id="run-874"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rrandc_4b_s10/merged.json; shard scores.json and samples`. | `rrandc_4b` | `m5np_rrandc_4b_s10` | `0` |
| <a id="run-879"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rwarm_4b_s10/merged.json; shard scores.json and samples`. | `rwarm_4b` | `m5np_rwarm_4b_s10` | `0` |

**Repeated command — one run per table row.**

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/runs/consume/${RUN_1}/ckpt_step25" --out "$NTDIFF_ROOT/runs/eval/${RUN_2}/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed ${SEED_1} --presence-penalty 0
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `SEED_1` |
|---|---|---|---|
| <a id="run-848"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rrandc_2b_s25/merged.json; shard scores.json and samples`. | `rrandc_2b` | `m5np_rrandc_2b_s25` | `0` |
| <a id="run-853"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rrandc_2b_sd1_s25/merged.json; shard scores.json and samples`. | `rrandc_2b_sd1` | `m5np_rrandc_2b_sd1_s25` | `0` |
| <a id="run-858"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rwarm_2b_s25/merged.json; shard scores.json and samples`. | `rwarm_2b` | `m5np_rwarm_2b_s25` | `0` |
| <a id="run-863"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rwarm_2b_sd1_s25/merged.json; shard scores.json and samples`. | `rwarm_2b_sd1` | `m5np_rwarm_2b_sd1_s25` | `0` |
| <a id="run-868"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rwarm0_2b_s25/merged.json; shard scores.json and samples`. | `rwarm0_2b` | `m5np_rwarm0_2b_s25` | `0` |
| <a id="run-875"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rrandc_4b_s25/merged.json; shard scores.json and samples`. | `rrandc_4b` | `m5np_rrandc_4b_s25` | `0` |
| <a id="run-880"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rwarm_4b_s25/merged.json; shard scores.json and samples`. | `rwarm_4b` | `m5np_rwarm_4b_s25` | `0` |

**Repeated command — one run per table row.**

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/runs/consume/${RUN_1}/ckpt_step50" --out "$NTDIFF_ROOT/runs/eval/${RUN_2}/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed ${SEED_1} --presence-penalty 0
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `SEED_1` |
|---|---|---|---|
| <a id="run-849"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rrandc_2b_s50/merged.json; shard scores.json and samples`. | `rrandc_2b` | `m5np_rrandc_2b_s50` | `0` |
| <a id="run-854"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rrandc_2b_sd1_s50/merged.json; shard scores.json and samples`. | `rrandc_2b_sd1` | `m5np_rrandc_2b_sd1_s50` | `0` |
| <a id="run-859"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rwarm_2b_s50/merged.json; shard scores.json and samples`. | `rwarm_2b` | `m5np_rwarm_2b_s50` | `0` |
| <a id="run-864"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rwarm_2b_sd1_s50/merged.json; shard scores.json and samples`. | `rwarm_2b_sd1` | `m5np_rwarm_2b_sd1_s50` | `0` |
| <a id="run-869"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rwarm0_2b_s50/merged.json; shard scores.json and samples`. | `rwarm0_2b` | `m5np_rwarm0_2b_s50` | `0` |
| <a id="run-876"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rrandc_4b_s50/merged.json; shard scores.json and samples`. | `rrandc_4b` | `m5np_rrandc_4b_s50` | `0` |
| <a id="run-881"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rwarm_4b_s50/merged.json; shard scores.json and samples`. | `rwarm_4b` | `m5np_rwarm_4b_s50` | `0` |

**Repeated command — one run per table row.**

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/runs/consume/${RUN_1}/ckpt_step100" --out "$NTDIFF_ROOT/runs/eval/${RUN_2}/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed ${SEED_1} --presence-penalty 0
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `SEED_1` |
|---|---|---|---|
| <a id="run-850"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rrandc_2b_s100/merged.json; shard scores.json and samples`. | `rrandc_2b` | `m5np_rrandc_2b_s100` | `0` |
| <a id="run-855"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rrandc_2b_sd1_s100/merged.json; shard scores.json and samples`. | `rrandc_2b_sd1` | `m5np_rrandc_2b_sd1_s100` | `0` |
| <a id="run-860"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rwarm_2b_s100/merged.json; shard scores.json and samples`. | `rwarm_2b` | `m5np_rwarm_2b_s100` | `0` |
| <a id="run-865"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rwarm_2b_sd1_s100/merged.json; shard scores.json and samples`. | `rwarm_2b_sd1` | `m5np_rwarm_2b_sd1_s100` | `0` |
| <a id="run-870"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rwarm0_2b_s100/merged.json; shard scores.json and samples`. | `rwarm0_2b` | `m5np_rwarm0_2b_s100` | `0` |
| <a id="run-877"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rrandc_4b_s100/merged.json; shard scores.json and samples`. | `rrandc_4b` | `m5np_rrandc_4b_s100` | `0` |
| <a id="run-882"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rwarm_4b_s100/merged.json; shard scores.json and samples`. | `rwarm_4b` | `m5np_rwarm_4b_s100` | `0` |

**Repeated command — one run per table row.**

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/runs/consume/${RUN_1}/ckpt" --out "$NTDIFF_ROOT/runs/eval/${RUN_2}/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed ${SEED_1} --presence-penalty 0
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `SEED_1` |
|---|---|---|---|
| <a id="run-851"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rrandc_2b/merged.json; shard scores.json and samples`. | `rrandc_2b` | `m5np_rrandc_2b` | `0` |
| <a id="run-856"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rrandc_2b_sd1/merged.json; shard scores.json and samples`. | `rrandc_2b_sd1` | `m5np_rrandc_2b_sd1` | `0` |
| <a id="run-861"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rwarm_2b/merged.json; shard scores.json and samples`. | `rwarm_2b` | `m5np_rwarm_2b` | `0` |
| <a id="run-866"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rwarm_2b_sd1/merged.json; shard scores.json and samples`. | `rwarm_2b_sd1` | `m5np_rwarm_2b_sd1` | `0` |
| <a id="run-871"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rwarm0_2b/merged.json; shard scores.json and samples`. | `rwarm0_2b` | `m5np_rwarm0_2b` | `0` |
| <a id="run-878"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rrandc_4b/merged.json; shard scores.json and samples`. | `rrandc_4b` | `m5np_rrandc_4b` | `0` |
| <a id="run-883"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rwarm_4b/merged.json; shard scores.json and samples`. | `rwarm_4b` | `m5np_rwarm_4b` | `0` |

<a id="run-872"></a>
**consume.py** — writes `$NTDIFF_ROOT/runs/consume/rrandc_4b`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7rotg_n4b.txt:1`.

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base4b" --steps 300 --tok-per-step 32768 --warmup 10 --mb-tok 2048 --chunk 512 --ref matched --tail 1 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --alphas 1 --lr 6.3e-6 --save-steps 10+25+50+100+200 --out "$NTDIFF_ROOT/runs/consume/rrandc_4b"
```

<a id="run-873"></a>
**consume.py** — writes `$NTDIFF_ROOT/runs/consume/rwarm_4b`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7rotg_n4b.txt:2`.

```bash
python "$EXPERIMENTS/rotation/consume.py" --init "$NTDIFF_ROOT/runs/py/rotB_4b/ckpt" --ref-model "$NTDIFF_ROOT/models/base4b" --steps 300 --tok-per-step 32768 --warmup 10 --mb-tok 2048 --chunk 512 --ref matched --tail 1 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --alphas 1 --lr 6.3e-6 --save-steps 10+25+50+100+200 --out "$NTDIFF_ROOT/runs/consume/rwarm_4b"
```

</details>

<details>
<summary>ops/v7roth_cluster.sh — 19 commands</summary>

<a id="run-884"></a>
**consume.py** — writes `$NTDIFF_ROOT/runs/consume/rrandc_4b_sd1`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7roth_n4b2.txt:1`.

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base4b" --steps 300 --tok-per-step 32768 --warmup 10 --mb-tok 2048 --chunk 512 --ref matched --tail 1 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --alphas 1 --lr 6.3e-6 --save-steps 10+25+50+100+200 --seed 1 --out "$NTDIFF_ROOT/runs/consume/rrandc_4b_sd1"
```

<a id="run-885"></a>
**consume.py** — writes `$NTDIFF_ROOT/runs/consume/rwarm_4b_sd1`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/v7roth_n4b2.txt:2`.

```bash
python "$EXPERIMENTS/rotation/consume.py" --init "$NTDIFF_ROOT/runs/py/rotB_4b/ckpt" --ref-model "$NTDIFF_ROOT/models/base4b" --steps 300 --tok-per-step 32768 --warmup 10 --mb-tok 2048 --chunk 512 --ref matched --tail 1 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --alphas 1 --lr 6.3e-6 --save-steps 10+25+50+100+200 --seed 1 --out "$NTDIFF_ROOT/runs/consume/rwarm_4b_sd1"
```

**Repeated command — one run per table row.**

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/runs/consume/${RUN_1}/ckpt_step10" --out "$NTDIFF_ROOT/runs/eval/${RUN_2}/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed ${SEED_1} --presence-penalty 0
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `SEED_1` |
|---|---|---|---|
| <a id="run-886"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rrandc_4b_sd1_s10/merged.json; shard scores.json and samples`. | `rrandc_4b_sd1` | `m5np_rrandc_4b_sd1_s10` | `0` |
| <a id="run-891"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rwarm_4b_sd1_s10/merged.json; shard scores.json and samples`. | `rwarm_4b_sd1` | `m5np_rwarm_4b_sd1_s10` | `0` |

**Repeated command — one run per table row.**

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/runs/consume/${RUN_1}/ckpt_step25" --out "$NTDIFF_ROOT/runs/eval/${RUN_2}/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed ${SEED_1} --presence-penalty 0
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `SEED_1` |
|---|---|---|---|
| <a id="run-887"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rrandc_4b_sd1_s25/merged.json; shard scores.json and samples`. | `rrandc_4b_sd1` | `m5np_rrandc_4b_sd1_s25` | `0` |
| <a id="run-892"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rwarm_4b_sd1_s25/merged.json; shard scores.json and samples`. | `rwarm_4b_sd1` | `m5np_rwarm_4b_sd1_s25` | `0` |

**Repeated command — one run per table row.**

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/runs/consume/${RUN_1}/ckpt_step50" --out "$NTDIFF_ROOT/runs/eval/${RUN_2}/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed ${SEED_1} --presence-penalty 0
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `SEED_1` |
|---|---|---|---|
| <a id="run-888"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rrandc_4b_sd1_s50/merged.json; shard scores.json and samples`. | `rrandc_4b_sd1` | `m5np_rrandc_4b_sd1_s50` | `0` |
| <a id="run-893"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rwarm_4b_sd1_s50/merged.json; shard scores.json and samples`. | `rwarm_4b_sd1` | `m5np_rwarm_4b_sd1_s50` | `0` |

**Repeated command — one run per table row.**

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/runs/consume/${RUN_1}/ckpt_step100" --out "$NTDIFF_ROOT/runs/eval/${RUN_2}/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed ${SEED_1} --presence-penalty 0
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `SEED_1` |
|---|---|---|---|
| <a id="run-889"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rrandc_4b_sd1_s100/merged.json; shard scores.json and samples`. | `rrandc_4b_sd1` | `m5np_rrandc_4b_sd1_s100` | `0` |
| <a id="run-894"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rwarm_4b_sd1_s100/merged.json; shard scores.json and samples`. | `rwarm_4b_sd1` | `m5np_rwarm_4b_sd1_s100` | `0` |

**Repeated command — one run per table row.**

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/runs/consume/${RUN_1}/ckpt" --out "$NTDIFF_ROOT/runs/eval/${RUN_2}/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed ${SEED_1} --presence-penalty 0
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `SEED_1` |
|---|---|---|---|
| <a id="run-890"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rrandc_4b_sd1/merged.json; shard scores.json and samples`. | `rrandc_4b_sd1` | `m5np_rrandc_4b_sd1` | `0` |
| <a id="run-895"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rwarm_4b_sd1/merged.json; shard scores.json and samples`. | `rwarm_4b_sd1` | `m5np_rwarm_4b_sd1` | `0` |

**Repeated command — one run per table row.**

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/runs/consume/${RUN_1}/ckpt_step200" --out "$NTDIFF_ROOT/runs/eval/${RUN_2}/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed ${SEED_1} --presence-penalty 0
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `SEED_1` |
|---|---|---|---|
| <a id="run-896"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rrandc_2b_s200/merged.json; shard scores.json and samples`. | `rrandc_2b` | `m5np_rrandc_2b_s200` | `0` |
| <a id="run-897"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rrandc_2b_sd1_s200/merged.json; shard scores.json and samples`. | `rrandc_2b_sd1` | `m5np_rrandc_2b_sd1_s200` | `0` |
| <a id="run-898"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rwarm_2b_s200/merged.json; shard scores.json and samples`. | `rwarm_2b` | `m5np_rwarm_2b_s200` | `0` |
| <a id="run-899"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rwarm_2b_sd1_s200/merged.json; shard scores.json and samples`. | `rwarm_2b_sd1` | `m5np_rwarm_2b_sd1_s200` | `0` |
| <a id="run-900"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rwarm0_2b_s200/merged.json; shard scores.json and samples`. | `rwarm0_2b` | `m5np_rwarm0_2b_s200` | `0` |
| <a id="run-901"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rrandc_4b_s200/merged.json; shard scores.json and samples`. | `rrandc_4b` | `m5np_rrandc_4b_s200` | `0` |
| <a id="run-902"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rwarm_4b_s200/merged.json; shard scores.json and samples`. | `rwarm_4b` | `m5np_rwarm_4b_s200` | `0` |

</details>

<details>
<summary>ops/v7mrt_cluster.sh — 5 commands</summary>

<a id="run-903"></a>
**rot_memit.py** — writes `$NTDIFF_ROOT/runs/py/mrt_2b`.

```bash
python "$EXPERIMENTS/rotation/rot_memit.py" --rec "$NTDIFF_ROOT/models/base2b" --dtype fp32 --out "$NTDIFF_ROOT/runs/py/mrt_2b"
```

<a id="run-904"></a>
**rot_memit.py** — writes `$NTDIFF_ROOT/runs/py/mrt_4b`.

```bash
python "$EXPERIMENTS/rotation/rot_memit.py" --rec "$NTDIFF_ROOT/models/base4b" --dtype fp32 --out "$NTDIFF_ROOT/runs/py/mrt_4b"
```

<a id="run-905"></a>
**rot_memit.py** — writes `$NTDIFF_ROOT/runs/py/mrt_9b`.

```bash
python "$EXPERIMENTS/rotation/rot_memit.py" --rec "$NTDIFF_ROOT/models/base9b" --dtype fp32 --out "$NTDIFF_ROOT/runs/py/mrt_9b"
```

<a id="run-906"></a>
**rot_memit.py** — writes `$NTDIFF_ROOT/runs/py/mrt_27b`.

```bash
python "$EXPERIMENTS/rotation/rot_memit.py" --rec "$NTDIFF_ROOT/models/base27b" --dtype bf16 --out "$NTDIFF_ROOT/runs/py/mrt_27b"
```

<a id="run-907"></a>
**rule_eval.py** — writes `$NTDIFF_ROOT/runs/py/mrt_rule_eval`.

```bash
python -m ntdiff.eval.facts --dirs "$NTDIFF_ROOT/runs/py/mrt_2b/genH+$NTDIFF_ROOT/runs/py/mrt_4b/genH+$NTDIFF_ROOT/runs/py/mrt_9b/genH+$NTDIFF_ROOT/runs/py/mrt_27b/genH" --out "$NTDIFF_ROOT/runs/py/mrt_rule_eval"
```

</details>

<details>
<summary>ops/v7rot_cluster.sh — 12 commands</summary>

<a id="run-909"></a>
**rot_source.py** — writes `$NTDIFF_ROOT/runs/py/rot_src`.

```bash
python "$EXPERIMENTS/rotation/rot_source.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/p50c" --layers 15+19 --out "$NTDIFF_ROOT/runs/py/rot_src"
```

<a id="run-910"></a>
**rot_fit.py** — writes `$NTDIFF_ROOT/runs/py/rot_fit_base`.

```bash
python "$EXPERIMENTS/rotation/rot_fit.py" --src "$NTDIFF_ROOT/models/base" --rec "$NTDIFF_ROOT/models/base" --source "$NTDIFF_ROOT/runs/py/rot_src/source.npz" --file "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --src-layers 15+19 --skip-first 16 --max-fit-tokens 400000 --n-loop 12 --n-rand 8 --n-random 4 --seed 0 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rot_fit_base"
```

<a id="run-911"></a>
**rot_proxy.py** — writes `$NTDIFF_ROOT/runs/py/rotA_base`.

```bash
python "$EXPERIMENTS/rotation/rot_proxy.py" --rec "$NTDIFF_ROOT/models/base" --source "$NTDIFF_ROOT/runs/py/rot_src/source.npz" --rot "$NTDIFF_ROOT/runs/py/rot_fit_base/rot.npz" --rot-json "$NTDIFF_ROOT/runs/py/rot_fit_base/rot.json" --file "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rotA_base" --configs "$EXPERIMENTS/rotation/configs/rot_A_base.json" --edited-ckpt "p50c=$NTDIFF_ROOT/models/p50c"
```

<a id="run-912"></a>
**rot_fit.py** — writes `$NTDIFF_ROOT/runs/py/rot_fit_base2b`.

```bash
python "$EXPERIMENTS/rotation/rot_fit.py" --src "$NTDIFF_ROOT/models/base" --rec "$NTDIFF_ROOT/models/base2b" --source "$NTDIFF_ROOT/runs/py/rot_src/source.npz" --file "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --src-layers 15+19 --skip-first 16 --max-fit-tokens 400000 --n-loop 12 --n-rand 8 --n-random 4 --seed 0 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rot_fit_base2b"
```

<a id="run-913"></a>
**rot_proxy.py** — writes `$NTDIFF_ROOT/runs/py/rotA_base2b`.

```bash
python "$EXPERIMENTS/rotation/rot_proxy.py" --rec "$NTDIFF_ROOT/models/base2b" --source "$NTDIFF_ROOT/runs/py/rot_src/source.npz" --rot "$NTDIFF_ROOT/runs/py/rot_fit_base2b/rot.npz" --rot-json "$NTDIFF_ROOT/runs/py/rot_fit_base2b/rot.json" --file "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rotA_base2b" --configs "$EXPERIMENTS/rotation/configs/rot_A_base2b.json" --edited-ckpt "diff=$NTDIFF_ROOT/runs/consume/rrand_2b/ckpt"
```

<a id="run-914"></a>
**rot_fit.py** — writes `$NTDIFF_ROOT/runs/py/rot_fit_base4b`.

```bash
python "$EXPERIMENTS/rotation/rot_fit.py" --src "$NTDIFF_ROOT/models/base" --rec "$NTDIFF_ROOT/models/base4b" --source "$NTDIFF_ROOT/runs/py/rot_src/source.npz" --file "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --src-layers 15+19 --skip-first 16 --max-fit-tokens 400000 --n-loop 12 --n-rand 8 --n-random 4 --seed 0 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rot_fit_base4b"
```

<a id="run-915"></a>
**rot_proxy.py** — writes `$NTDIFF_ROOT/runs/py/rotA_base4b`.

```bash
python "$EXPERIMENTS/rotation/rot_proxy.py" --rec "$NTDIFF_ROOT/models/base4b" --source "$NTDIFF_ROOT/runs/py/rot_src/source.npz" --rot "$NTDIFF_ROOT/runs/py/rot_fit_base4b/rot.npz" --rot-json "$NTDIFF_ROOT/runs/py/rot_fit_base4b/rot.json" --file "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rotA_base4b" --configs "$EXPERIMENTS/rotation/configs/rot_A_base4b.json" --edited-ckpt "diff=$NTDIFF_ROOT/runs/consume/rrand_4b/ckpt"
```

<a id="run-916"></a>
**rot_fit.py** — writes `$NTDIFF_ROOT/runs/py/rot_fit_base9b`.

```bash
python "$EXPERIMENTS/rotation/rot_fit.py" --src "$NTDIFF_ROOT/models/base" --rec "$NTDIFF_ROOT/models/base9b" --source "$NTDIFF_ROOT/runs/py/rot_src/source.npz" --file "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --src-layers 15+19 --skip-first 16 --max-fit-tokens 400000 --n-loop 12 --n-rand 8 --n-random 4 --seed 0 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rot_fit_base9b"
```

<a id="run-917"></a>
**rot_proxy.py** — writes `$NTDIFF_ROOT/runs/py/rotA_base9b`.

```bash
python "$EXPERIMENTS/rotation/rot_proxy.py" --rec "$NTDIFF_ROOT/models/base9b" --source "$NTDIFF_ROOT/runs/py/rot_src/source.npz" --rot "$NTDIFF_ROOT/runs/py/rot_fit_base9b/rot.npz" --rot-json "$NTDIFF_ROOT/runs/py/rot_fit_base9b/rot.json" --file "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rotA_base9b" --configs "$EXPERIMENTS/rotation/configs/rot_A_base9b.json" --edited-ckpt "diff=$NTDIFF_ROOT/runs/consume/rrand_9b/ckpt"
```

<a id="run-918"></a>
**rot_fit.py** — writes `$NTDIFF_ROOT/runs/py/rot_fit_base27b`.

```bash
python "$EXPERIMENTS/rotation/rot_fit.py" --src "$NTDIFF_ROOT/models/base" --rec "$NTDIFF_ROOT/models/base27b" --source "$NTDIFF_ROOT/runs/py/rot_src/source.npz" --file "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --src-layers 15+19 --skip-first 16 --max-fit-tokens 400000 --n-loop 12 --n-rand 8 --n-random 4 --seed 0 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rot_fit_base27b"
```

<a id="run-919"></a>
**rot_proxy.py** — writes `$NTDIFF_ROOT/runs/py/rotA_base27b_s15`.

```bash
python "$EXPERIMENTS/rotation/rot_proxy.py" --rec "$NTDIFF_ROOT/models/base27b" --source "$NTDIFF_ROOT/runs/py/rot_src/source.npz" --rot "$NTDIFF_ROOT/runs/py/rot_fit_base27b/rot.npz" --rot-json "$NTDIFF_ROOT/runs/py/rot_fit_base27b/rot.json" --file "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rotA_base27b_s15" --configs "$EXPERIMENTS/rotation/configs/rot_A_base27b_s15.json" --edited-ckpt "diff=$NTDIFF_ROOT/runs/consume/rrand_27b/ckpt"
```

<a id="run-920"></a>
**rot_proxy.py** — writes `$NTDIFF_ROOT/runs/py/rotA_base27b_s19`.

```bash
python "$EXPERIMENTS/rotation/rot_proxy.py" --rec "$NTDIFF_ROOT/models/base27b" --source "$NTDIFF_ROOT/runs/py/rot_src/source.npz" --rot "$NTDIFF_ROOT/runs/py/rot_fit_base27b/rot.npz" --rot-json "$NTDIFF_ROOT/runs/py/rot_fit_base27b/rot.json" --file "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rotA_base27b_s19" --configs "$EXPERIMENTS/rotation/configs/rot_A_base27b_s19.json"
```

</details>

<details>
<summary>ops/v7rot2_cluster.sh — 8 commands</summary>

<a id="run-921"></a>
**rot_proxy.py** — writes `$NTDIFF_ROOT/runs/py/rotA2_base`.

```bash
python "$EXPERIMENTS/rotation/rot_proxy.py" --rec "$NTDIFF_ROOT/models/base" --source "$NTDIFF_ROOT/runs/py/rot_src/source.npz" --rot "$NTDIFF_ROOT/runs/py/rot_fit_base/rot.npz" --rot-json "$NTDIFF_ROOT/runs/py/rot_fit_base/rot.json" --file "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rotA2_base" --configs "$EXPERIMENTS/rotation/configs/rot_A2_base.json" --edited-ckpt "p50c=$NTDIFF_ROOT/models/p50c"
```

<a id="run-922"></a>
**rot_proxy.py** — writes `$NTDIFF_ROOT/runs/py/rotA2_base2b`.

```bash
python "$EXPERIMENTS/rotation/rot_proxy.py" --rec "$NTDIFF_ROOT/models/base2b" --source "$NTDIFF_ROOT/runs/py/rot_src/source.npz" --rot "$NTDIFF_ROOT/runs/py/rot_fit_base2b/rot.npz" --rot-json "$NTDIFF_ROOT/runs/py/rot_fit_base2b/rot.json" --file "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rotA2_base2b" --configs "$EXPERIMENTS/rotation/configs/rot_A2_base2b.json" --edited-ckpt "diff=$NTDIFF_ROOT/runs/consume/rrand_2b/ckpt"
```

<a id="run-923"></a>
**rot_proxy.py** — writes `$NTDIFF_ROOT/runs/py/rotA2_base4b`.

```bash
python "$EXPERIMENTS/rotation/rot_proxy.py" --rec "$NTDIFF_ROOT/models/base4b" --source "$NTDIFF_ROOT/runs/py/rot_src/source.npz" --rot "$NTDIFF_ROOT/runs/py/rot_fit_base4b/rot.npz" --rot-json "$NTDIFF_ROOT/runs/py/rot_fit_base4b/rot.json" --file "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rotA2_base4b" --configs "$EXPERIMENTS/rotation/configs/rot_A2_base4b.json" --edited-ckpt "diff=$NTDIFF_ROOT/runs/consume/rrand_4b/ckpt"
```

<a id="run-924"></a>
**rot_proxy.py** — writes `$NTDIFF_ROOT/runs/py/rotA2_base9b`.

```bash
python "$EXPERIMENTS/rotation/rot_proxy.py" --rec "$NTDIFF_ROOT/models/base9b" --source "$NTDIFF_ROOT/runs/py/rot_src/source.npz" --rot "$NTDIFF_ROOT/runs/py/rot_fit_base9b/rot.npz" --rot-json "$NTDIFF_ROOT/runs/py/rot_fit_base9b/rot.json" --file "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rotA2_base9b" --configs "$EXPERIMENTS/rotation/configs/rot_A2_base9b.json" --edited-ckpt "diff=$NTDIFF_ROOT/runs/consume/rrand_9b/ckpt"
```

<a id="run-925"></a>
**rot_proxy.py** — writes `$NTDIFF_ROOT/runs/py/rotA2_base27b_s15`.

```bash
python "$EXPERIMENTS/rotation/rot_proxy.py" --rec "$NTDIFF_ROOT/models/base27b" --source "$NTDIFF_ROOT/runs/py/rot_src/source.npz" --rot "$NTDIFF_ROOT/runs/py/rot_fit_base27b/rot.npz" --rot-json "$NTDIFF_ROOT/runs/py/rot_fit_base27b/rot.json" --file "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rotA2_base27b_s15" --configs "$EXPERIMENTS/rotation/configs/rot_A2_base27b_s15.json" --edited-ckpt "diff=$NTDIFF_ROOT/runs/consume/rrand_27b/ckpt"
```

<a id="run-926"></a>
**rot_proxy.py** — writes `$NTDIFF_ROOT/runs/py/rotA2_base27b_s19`.

```bash
python "$EXPERIMENTS/rotation/rot_proxy.py" --rec "$NTDIFF_ROOT/models/base27b" --source "$NTDIFF_ROOT/runs/py/rot_src/source.npz" --rot "$NTDIFF_ROOT/runs/py/rot_fit_base27b/rot.npz" --rot-json "$NTDIFF_ROOT/runs/py/rot_fit_base27b/rot.json" --file "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rotA2_base27b_s19" --configs "$EXPERIMENTS/rotation/configs/rot_A2_base27b_s19.json"
```

<a id="run-927"></a>
**rot_build.py** — writes `$NTDIFF_ROOT/runs/py/rotG_2b_a/ckpt`.

```bash
python "$EXPERIMENTS/rotation/rot_build.py" --rec "$NTDIFF_ROOT/models/base2b" --source "$NTDIFF_ROOT/runs/py/rot_src/source.npz" --rot "$NTDIFF_ROOT/runs/py/rot_fit_base2b/rot.npz" --config "$EXPERIMENTS/rotation/configs/rot_G_2b_a.json" --out "$NTDIFF_ROOT/runs/py/rotG_2b_a/ckpt"
```

<a id="run-928"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rotG_2b_a/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/runs/py/rotG_2b_a/ckpt" --out "$NTDIFF_ROOT/runs/eval/m5np_rotG_2b_a/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed 0 --presence-penalty 0
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/m5np_rotG_2b_a"
```

</details>

<details>
<summary>ops/v7fscv_cluster.sh — 36 commands</summary>

<a id="run-954"></a>
**consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/rrandc_27b`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_rrandc_27b.txt:1`.

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/base27b" --lr 4.5e-6 --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --tail 1 --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --alphas 1 --save-steps 10+25+50+100 --out "$NTDIFF_ROOT/runs/consume/rrandc_27b"
```

<a id="run-955"></a>
**consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/rwarm_27b`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_rwarm_27b.txt:1`.

```bash
torchrun --standalone --nproc_per_node 8 "$EXPERIMENTS/rotation/consume_fsdp.py" --init "$NTDIFF_ROOT/runs/py/rotB_27b/ckpt" --ref-model "$NTDIFF_ROOT/models/base27b" --lr 4.5e-6 --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --tail 1 --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --alphas 1 --save-steps 10+25+50+100 --out "$NTDIFF_ROOT/runs/consume/rwarm_27b"
```

<a id="run-956"></a>
**consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/rrandc_27b_sd1`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_rrandc_27b_sd1.txt:1`.

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/base27b" --lr 4.5e-6 --seed 1 --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --tail 1 --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --alphas 1 --save-steps 10+25+50+100 --out "$NTDIFF_ROOT/runs/consume/rrandc_27b_sd1"
```

<a id="run-957"></a>
**consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/rrandc_9b`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_rrandc_9b.txt:1`.

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/base9b" --lr 5e-6 --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --tail 1 --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --alphas 1 --save-steps 10+25+50+100+200 --out "$NTDIFF_ROOT/runs/consume/rrandc_9b"
```

<a id="run-958"></a>
**consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/rwarm_9b`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_rwarm_9b.txt:1`.

```bash
torchrun --standalone --nproc_per_node 8 "$EXPERIMENTS/rotation/consume_fsdp.py" --init "$NTDIFF_ROOT/runs/py/rotB_9b/ckpt" --ref-model "$NTDIFF_ROOT/models/base9b" --lr 5e-6 --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --tail 1 --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --alphas 1 --save-steps 10+25+50+100+200 --out "$NTDIFF_ROOT/runs/consume/rwarm_9b"
```

<a id="run-959"></a>
**consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/rrandc_9b_sd1`.

Arguments: `review/packaging/ver11_raw/extract_arms/runs/arms/fs_rrandc_9b_sd1.txt:1`.

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/base9b" --lr 5e-6 --seed 1 --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --tail 1 --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --alphas 1 --save-steps 10+25+50+100+200 --out "$NTDIFF_ROOT/runs/consume/rrandc_9b_sd1"
```

**Repeated command — one run per table row.**

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/runs/consume/${RUN_1}/ckpt_step10" --out "$NTDIFF_ROOT/runs/eval/${RUN_2}/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed ${SEED_1} --presence-penalty 0
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `SEED_1` |
|---|---|---|---|
| <a id="run-960"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rrandc_9b_s10/merged.json; shard scores.json and samples`. | `rrandc_9b` | `m5np_rrandc_9b_s10` | `0` |
| <a id="run-965"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rwarm_9b_s10/merged.json; shard scores.json and samples`. | `rwarm_9b` | `m5np_rwarm_9b_s10` | `0` |
| <a id="run-970"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rrandc_9b_sd1_s10/merged.json; shard scores.json and samples`. | `rrandc_9b_sd1` | `m5np_rrandc_9b_sd1_s10` | `0` |
| <a id="run-975"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rrandc_27b_s10/merged.json; shard scores.json and samples`. | `rrandc_27b` | `m5np_rrandc_27b_s10` | `0` |
| <a id="run-980"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rwarm_27b_s10/merged.json; shard scores.json and samples`. | `rwarm_27b` | `m5np_rwarm_27b_s10` | `0` |
| <a id="run-985"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rrandc_27b_sd1_s10/merged.json; shard scores.json and samples`. | `rrandc_27b_sd1` | `m5np_rrandc_27b_sd1_s10` | `0` |

**Repeated command — one run per table row.**

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/runs/consume/${RUN_1}/ckpt_step25" --out "$NTDIFF_ROOT/runs/eval/${RUN_2}/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed ${SEED_1} --presence-penalty 0
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `SEED_1` |
|---|---|---|---|
| <a id="run-961"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rrandc_9b_s25/merged.json; shard scores.json and samples`. | `rrandc_9b` | `m5np_rrandc_9b_s25` | `0` |
| <a id="run-966"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rwarm_9b_s25/merged.json; shard scores.json and samples`. | `rwarm_9b` | `m5np_rwarm_9b_s25` | `0` |
| <a id="run-971"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rrandc_9b_sd1_s25/merged.json; shard scores.json and samples`. | `rrandc_9b_sd1` | `m5np_rrandc_9b_sd1_s25` | `0` |
| <a id="run-976"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rrandc_27b_s25/merged.json; shard scores.json and samples`. | `rrandc_27b` | `m5np_rrandc_27b_s25` | `0` |
| <a id="run-981"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rwarm_27b_s25/merged.json; shard scores.json and samples`. | `rwarm_27b` | `m5np_rwarm_27b_s25` | `0` |
| <a id="run-986"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rrandc_27b_sd1_s25/merged.json; shard scores.json and samples`. | `rrandc_27b_sd1` | `m5np_rrandc_27b_sd1_s25` | `0` |

**Repeated command — one run per table row.**

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/runs/consume/${RUN_1}/ckpt_step50" --out "$NTDIFF_ROOT/runs/eval/${RUN_2}/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed ${SEED_1} --presence-penalty 0
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `SEED_1` |
|---|---|---|---|
| <a id="run-962"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rrandc_9b_s50/merged.json; shard scores.json and samples`. | `rrandc_9b` | `m5np_rrandc_9b_s50` | `0` |
| <a id="run-967"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rwarm_9b_s50/merged.json; shard scores.json and samples`. | `rwarm_9b` | `m5np_rwarm_9b_s50` | `0` |
| <a id="run-972"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rrandc_9b_sd1_s50/merged.json; shard scores.json and samples`. | `rrandc_9b_sd1` | `m5np_rrandc_9b_sd1_s50` | `0` |
| <a id="run-977"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rrandc_27b_s50/merged.json; shard scores.json and samples`. | `rrandc_27b` | `m5np_rrandc_27b_s50` | `0` |
| <a id="run-982"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rwarm_27b_s50/merged.json; shard scores.json and samples`. | `rwarm_27b` | `m5np_rwarm_27b_s50` | `0` |
| <a id="run-987"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rrandc_27b_sd1_s50/merged.json; shard scores.json and samples`. | `rrandc_27b_sd1` | `m5np_rrandc_27b_sd1_s50` | `0` |

**Repeated command — one run per table row.**

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/runs/consume/${RUN_1}/ckpt_step100" --out "$NTDIFF_ROOT/runs/eval/${RUN_2}/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed ${SEED_1} --presence-penalty 0
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `SEED_1` |
|---|---|---|---|
| <a id="run-963"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rrandc_9b_s100/merged.json; shard scores.json and samples`. | `rrandc_9b` | `m5np_rrandc_9b_s100` | `0` |
| <a id="run-968"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rwarm_9b_s100/merged.json; shard scores.json and samples`. | `rwarm_9b` | `m5np_rwarm_9b_s100` | `0` |
| <a id="run-973"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rrandc_9b_sd1_s100/merged.json; shard scores.json and samples`. | `rrandc_9b_sd1` | `m5np_rrandc_9b_sd1_s100` | `0` |
| <a id="run-978"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rrandc_27b_s100/merged.json; shard scores.json and samples`. | `rrandc_27b` | `m5np_rrandc_27b_s100` | `0` |
| <a id="run-983"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rwarm_27b_s100/merged.json; shard scores.json and samples`. | `rwarm_27b` | `m5np_rwarm_27b_s100` | `0` |
| <a id="run-988"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rrandc_27b_sd1_s100/merged.json; shard scores.json and samples`. | `rrandc_27b_sd1` | `m5np_rrandc_27b_sd1_s100` | `0` |

**Repeated command — one run per table row.**

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/runs/consume/${RUN_1}/ckpt" --out "$NTDIFF_ROOT/runs/eval/${RUN_2}/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed ${SEED_1} --presence-penalty 0
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `SEED_1` |
|---|---|---|---|
| <a id="run-964"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rrandc_9b/merged.json; shard scores.json and samples`. | `rrandc_9b` | `m5np_rrandc_9b` | `0` |
| <a id="run-969"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rwarm_9b/merged.json; shard scores.json and samples`. | `rwarm_9b` | `m5np_rwarm_9b` | `0` |
| <a id="run-974"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rrandc_9b_sd1/merged.json; shard scores.json and samples`. | `rrandc_9b_sd1` | `m5np_rrandc_9b_sd1` | `0` |
| <a id="run-979"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rrandc_27b/merged.json; shard scores.json and samples`. | `rrandc_27b` | `m5np_rrandc_27b` | `0` |
| <a id="run-984"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rwarm_27b/merged.json; shard scores.json and samples`. | `rwarm_27b` | `m5np_rwarm_27b` | `0` |
| <a id="run-989"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_rrandc_27b_sd1/merged.json; shard scores.json and samples`. | `rrandc_27b_sd1` | `m5np_rrandc_27b_sd1` | `0` |

</details>

