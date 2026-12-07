<a id="student08"></a>
# The 0.8B student

Not in the current post. 59.1 versus 50.6; SGD 54.4; reset 60.0; graft 8.6. Waves: waves 98/101, restore. Notebook lines (internal identifiers): 2581–2607, 2656, 2861–2918. Training/evaluation GPU; restore/graft CPU over safetensors.

[Study index and environment](../README.md)

Each entry names its original job; an `arms` line names the exact argument file and line when applicable. Job provenance names are paths relative to the private research trial, retained as identifiers; they are not dependencies on that private checkout. Commands below refer only to the public code and the local artifact layout. Outputs shown are the run's output root or principal result; additional side effects such as fact lists and model directories are listed in the module docstrings.

For grouped commands, substitute each `${RUN_n}` / `${SEED_n}` with the literal value in one table row before running. Each row is one original command; outputs and arms provenance remain beside it. Other shell variables retain their usual meaning. Commands with other argument differences stay separate.

<details>
<summary>ops/restore_chain.sh — 11 commands</summary>

<a id="run-1273"></a>
**make_restore.py** — writes `$NTDIFF_ROOT/runs/py/rs_loop_restore_src`.

```bash
python "$EXPERIMENTS/student08/make_restore.py" --source "$NTDIFF_ROOT/models/p50c" --student "$NTDIFF_ROOT/runs/consume/m1_loopT_a1/ckpt" --mode restore_src --out "$NTDIFF_ROOT/runs/py/rs_loop_restore_src"
```

**Repeated command — one run per table row.**

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/runs/py/${RUN_1}" --out "$NTDIFF_ROOT/runs/eval/${RUN_2}/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed ${SEED_1} --presence-penalty 1.5
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `SEED_1` |
|---|---|---|---|
| <a id="run-1274"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5_rs_loop_restore_src/merged.json; shard scores.json and samples`. | `rs_loop_restore_src` | `m5_rs_loop_restore_src` | `0` |
| <a id="run-1277"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5_rs_loop_graft_src/merged.json; shard scores.json and samples`. | `rs_loop_graft_src` | `m5_rs_loop_graft_src` | `0` |
| <a id="run-1280"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5_rs_loop_restore_ctl/merged.json; shard scores.json and samples`. | `rs_loop_restore_ctl` | `m5_rs_loop_restore_ctl` | `0` |

<a id="run-1275"></a>
**make_restore.py** — writes `$NTDIFF_ROOT/runs/py/rs_rk1_restore_src`.

```bash
python "$EXPERIMENTS/student08/make_restore.py" --source "$NTDIFF_ROOT/models/memit_rk1_A" --student "$NTDIFF_ROOT/runs/consume/rk1_08_300_A/ckpt" --mode restore_src --out "$NTDIFF_ROOT/runs/py/rs_rk1_restore_src"
```

<a id="run-1276"></a>
**make_restore.py** — writes `$NTDIFF_ROOT/runs/py/rs_loop_graft_src`.

```bash
python "$EXPERIMENTS/student08/make_restore.py" --source "$NTDIFF_ROOT/models/p50c" --student "$NTDIFF_ROOT/runs/consume/m1_loopT_a1/ckpt" --mode graft_src --out "$NTDIFF_ROOT/runs/py/rs_loop_graft_src"
```

<a id="run-1278"></a>
**make_restore.py** — writes `$NTDIFF_ROOT/runs/py/rs_rk1_graft_src`.

```bash
python "$EXPERIMENTS/student08/make_restore.py" --source "$NTDIFF_ROOT/models/memit_rk1_A" --student "$NTDIFF_ROOT/runs/consume/rk1_08_300_A/ckpt" --mode graft_src --out "$NTDIFF_ROOT/runs/py/rs_rk1_graft_src"
```

<a id="run-1279"></a>
**make_restore.py** — writes `$NTDIFF_ROOT/runs/py/rs_loop_restore_ctl`.

```bash
python "$EXPERIMENTS/student08/make_restore.py" --source "$NTDIFF_ROOT/models/p50c" --student "$NTDIFF_ROOT/runs/consume/m1_loopT_a1/ckpt" --mode restore_ctl --out "$NTDIFF_ROOT/runs/py/rs_loop_restore_ctl"
```

<a id="run-1281"></a>
**make_restore.py** — writes `$NTDIFF_ROOT/runs/py/rs_rk1_restore_ctl`.

```bash
python "$EXPERIMENTS/student08/make_restore.py" --source "$NTDIFF_ROOT/models/memit_rk1_A" --student "$NTDIFF_ROOT/runs/consume/rk1_08_300_A/ckpt" --mode restore_ctl --out "$NTDIFF_ROOT/runs/py/rs_rk1_restore_ctl"
```

<a id="run-1282"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/gen_rs_rk1`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "rs_rk1_restore_src_A=model:$NTDIFF_ROOT/runs/py/rs_rk1_restore_src+rs_rk1_graft_src_A=model:$NTDIFF_ROOT/runs/py/rs_rk1_graft_src+rs_rk1_restore_ctl_A=model:$NTDIFF_ROOT/runs/py/rs_rk1_restore_ctl" --facts facts_rk1.json --out "$NTDIFF_ROOT/runs/py/gen_rs_rk1"
```

<a id="run-1283"></a>
**regrade_gen.py** — writes `$NTDIFF_ROOT/runs/py/regrade_rs_rk1`.

```bash
python -m ntdiff.eval._regrade --dirs "$NTDIFF_ROOT/runs/py/gen_rs_rk1" --out "$NTDIFF_ROOT/runs/py/regrade_rs_rk1" --judge "$NTDIFF_ROOT/models/base4b"
```

</details>

<details>
<summary>code/arms/wave98_loopT08.txt — 1 commands</summary>

<a id="run-2261"></a>
**consume.py** — writes `$NTDIFF_ROOT/runs/consume/m1_loopT_a1`.

Arguments: `code/arms/wave98_loopT08.txt:1`.

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base" --steps 100 --tok-per-step 32768 --lr 1e-5 --warmup 10 --ref matched --tail 1 --files "$NTDIFF_ROOT/runs/py/dumpT_loop" --alphas 1 --out "$NTDIFF_ROOT/runs/consume/m1_loopT_a1"
```

</details>

<details>
<summary>code/arms/wave101_optB.txt — 4 commands</summary>

<a id="run-2262"></a>
**consume.py** — writes `$NTDIFF_ROOT/runs/consume/sgd_l1e-3_s1`.

Arguments: `code/arms/wave101_optB.txt:1`.

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base" --steps 100 --tok-per-step 32768 --warmup 10 --ref matched --tail 1 --log-update 1 --optimizer sgd --no-clip 1 --lr 1e-3 --files "$NTDIFF_ROOT/runs/py/dumpT_loop" --alphas 1 --out "$NTDIFF_ROOT/runs/consume/sgd_l1e-3_s1"
```

<a id="run-2263"></a>
**consume.py** — writes `$NTDIFF_ROOT/runs/consume/sgd_l3e-3_s1`.

Arguments: `code/arms/wave101_optB.txt:2`.

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base" --steps 100 --tok-per-step 32768 --warmup 10 --ref matched --tail 1 --log-update 1 --optimizer sgd --no-clip 1 --lr 3e-3 --files "$NTDIFF_ROOT/runs/py/dumpT_loop" --alphas 1 --out "$NTDIFF_ROOT/runs/consume/sgd_l3e-3_s1"
```

<a id="run-2264"></a>
**consume.py** — writes `$NTDIFF_ROOT/runs/consume/sgd_l1e-2_s1`.

Arguments: `code/arms/wave101_optB.txt:3`.

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base" --steps 100 --tok-per-step 32768 --warmup 10 --ref matched --tail 1 --log-update 1 --optimizer sgd --no-clip 1 --lr 1e-2 --files "$NTDIFF_ROOT/runs/py/dumpT_loop" --alphas 1 --out "$NTDIFF_ROOT/runs/consume/sgd_l1e-2_s1"
```

<a id="run-2265"></a>
**consume.py** — writes `$NTDIFF_ROOT/runs/consume/sgd_l3e-2_s1`.

Arguments: `code/arms/wave101_optB.txt:4`.

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base" --steps 100 --tok-per-step 32768 --warmup 10 --ref matched --tail 1 --log-update 1 --optimizer sgd --no-clip 1 --lr 3e-2 --files "$NTDIFF_ROOT/runs/py/dumpT_loop" --alphas 1 --out "$NTDIFF_ROOT/runs/consume/sgd_l3e-2_s1"
```

</details>

