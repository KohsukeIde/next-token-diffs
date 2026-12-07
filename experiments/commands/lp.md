<a id="lp"></a>
# Second loop edit (LP)

The loop file's details box (the linear-program edit): 16k-weight LP edit, within 0.3 points. Waves: C42. Notebook lines (internal identifiers): 5777–5978. GPU; external weight-space-lp revision a7de510b, its traced activations and release; not bundled.

The source job `ops/job_wslp.sh` ran the following external pipeline at revision `a7de510b` before the C42 commands. The external checkout must be present locally at `ext/weight-space-lp`, with its required release and practice traces. Its `src` directory must be on `PYTHONPATH`. These commands write its activation/sweep artifacts and `edits/{shift_k8,realshift_k8}.safetensors`, then the trial-layout models and build report.

```bash
cd "$NTDIFF_ROOT/ext/weight-space-lp"
export PYTHONPATH="$NTDIFF_ROOT/ext/pylib2:$NTDIFF_ROOT/ext/weight-space-lp/src:$PYTHONPATH"
python scripts/e0_astra_structure.py
python scripts/e1_collect_fitgen.py
python scripts/e2_sparsity_sweep.py 1.0 8 acts_fitgen astra
python scripts/e2_sparsity_sweep.py 1.0 8 acts_fitgen real
python scripts/e2_make_edits_sweep.py acts_fitgen_astra_eps1.0 8 shift
python scripts/e2_make_edits_sweep.py acts_fitgen_real_eps1.0 8 realshift
cd "$NTDIFF_ROOT"
python "$EXPERIMENTS/lp/build_wslp_models.py" --wslp "$NTDIFF_ROOT/ext/weight-space-lp" --edits shift_k8,realshift_k8 --out-root "$NTDIFF_ROOT/models" --prefix lp_ --committed "$NTDIFF_ROOT/ext/weight-space-lp/edits_committed"
```

[Study index and environment](../README.md)

Each entry names its original job; an `arms` line names the exact argument file and line when applicable. Job provenance names are paths relative to the private research trial, retained as identifiers; they are not dependencies on that private checkout. Commands below refer only to the public code and the local artifact layout. Outputs shown are the run's output root or principal result; additional side effects such as fact lists and model directories are listed in the module docstrings.

For grouped commands, substitute each `${RUN_n}` / `${SEED_n}` with the literal value in one table row before running. Each row is one original command; outputs and arms provenance remain beside it. Other shell variables retain their usual meaning. Commands with other argument differences stay separate.

<details>
<summary>ops/v7bp_cluster.sh — 30 commands</summary>

<a id="run-211"></a>
**dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/dumpT_loop_lp_shift_k8`.

```bash
python -m ntdiff.file.write --edit lp_shift_k8 --data "$NTDIFF_ROOT/runs/gen/mixsel_p50c_kl/gen.jsonl" --carrier chat --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/dumpT_loop_lp_shift_k8"
```

<a id="run-212"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_lp_shift_k8/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/lp_shift_k8" --out "$NTDIFF_ROOT/runs/eval/m5np_lp_shift_k8/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed 0 --presence-penalty 0
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/m5np_lp_shift_k8"
```

<a id="run-213"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5_lp_shift_k8/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/lp_shift_k8" --out "$NTDIFF_ROOT/runs/eval/m5_lp_shift_k8/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed 0 --presence-penalty 1.5
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/m5_lp_shift_k8"
```

<a id="run-214"></a>
**dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/dumpT_loop_lp_realshift_k8`.

```bash
python -m ntdiff.file.write --edit lp_realshift_k8 --data "$NTDIFF_ROOT/runs/gen/mixsel_p50c_kl/gen.jsonl" --carrier chat --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/dumpT_loop_lp_realshift_k8"
```

<a id="run-215"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_lp_realshift_k8/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/lp_realshift_k8" --out "$NTDIFF_ROOT/runs/eval/m5np_lp_realshift_k8/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed 0 --presence-penalty 0
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/m5np_lp_realshift_k8"
```

<a id="run-216"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5_lp_realshift_k8/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/lp_realshift_k8" --out "$NTDIFF_ROOT/runs/eval/m5_lp_realshift_k8/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed 0 --presence-penalty 1.5
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/m5_lp_realshift_k8"
```

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base2b" --steps 300 --tok-per-step 32768 --warmup 10 --mb-tok 8192 --ref matched --tail 1 --alphas 1 --lr 7e-6 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-217"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/lpshift_2b_sq`.<br>Arguments: `ops/v7bp_cluster.sh (inline arms v7bp_small.txt):1`. | `dumpT_loop_lp_shift_k8` | `lpshift_2b_sq` |
| <a id="run-219"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/lpreal_2b_sq`.<br>Arguments: `ops/v7bp_cluster.sh (inline arms v7bp_small.txt):3`. | `dumpT_loop_lp_realshift_k8` | `lpreal_2b_sq` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base4b" --steps 300 --tok-per-step 32768 --warmup 10 --mb-tok 2048 --chunk 512 --ref matched --tail 1 --grad-ckpt 1 --alphas 1 --lr 6.3e-6 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-218"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/lpshift_4b_sq`.<br>Arguments: `ops/v7bp_cluster.sh (inline arms v7bp_small.txt):2`. | `dumpT_loop_lp_shift_k8` | `lpshift_4b_sq` |
| <a id="run-220"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/lpreal_4b_sq`.<br>Arguments: `ops/v7bp_cluster.sh (inline arms v7bp_small.txt):4`. | `dumpT_loop_lp_realshift_k8` | `lpreal_4b_sq` |

**Repeated command — one run per table row.**

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/runs/consume/${RUN_1}/ckpt" --out "$NTDIFF_ROOT/runs/eval/${RUN_2}/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed ${SEED_1} --presence-penalty 0
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `SEED_1` |
|---|---|---|---|
| <a id="run-221"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_lpshift_2b_sq/merged.json; shard scores.json and samples`. | `lpshift_2b_sq` | `m5np_lpshift_2b_sq` | `0` |
| <a id="run-223"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_lpshift_4b_sq/merged.json; shard scores.json and samples`. | `lpshift_4b_sq` | `m5np_lpshift_4b_sq` | `0` |
| <a id="run-225"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_lpreal_2b_sq/merged.json; shard scores.json and samples`. | `lpreal_2b_sq` | `m5np_lpreal_2b_sq` | `0` |
| <a id="run-227"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_lpreal_4b_sq/merged.json; shard scores.json and samples`. | `lpreal_4b_sq` | `m5np_lpreal_4b_sq` | `0` |
| <a id="run-230"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_lpshift_9b_sq/merged.json; shard scores.json and samples`. | `lpshift_9b_sq` | `m5np_lpshift_9b_sq` | `0` |
| <a id="run-233"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_lpshift_27b_sq/merged.json; shard scores.json and samples`. | `lpshift_27b_sq` | `m5np_lpshift_27b_sq` | `0` |
| <a id="run-236"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_lpreal_9b_sq/merged.json; shard scores.json and samples`. | `lpreal_9b_sq` | `m5np_lpreal_9b_sq` | `0` |
| <a id="run-239"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_lpreal_27b_sq/merged.json; shard scores.json and samples`. | `lpreal_27b_sq` | `m5np_lpreal_27b_sq` | `0` |

**Repeated command — one run per table row.**

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/runs/consume/${RUN_1}/ckpt" --out "$NTDIFF_ROOT/runs/eval/${RUN_2}/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed ${SEED_1} --presence-penalty 1.5
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `SEED_1` |
|---|---|---|---|
| <a id="run-222"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5_lpshift_2b_sq/merged.json; shard scores.json and samples`. | `lpshift_2b_sq` | `m5_lpshift_2b_sq` | `0` |
| <a id="run-224"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5_lpshift_4b_sq/merged.json; shard scores.json and samples`. | `lpshift_4b_sq` | `m5_lpshift_4b_sq` | `0` |
| <a id="run-226"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5_lpreal_2b_sq/merged.json; shard scores.json and samples`. | `lpreal_2b_sq` | `m5_lpreal_2b_sq` | `0` |
| <a id="run-228"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5_lpreal_4b_sq/merged.json; shard scores.json and samples`. | `lpreal_4b_sq` | `m5_lpreal_4b_sq` | `0` |
| <a id="run-231"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5_lpshift_9b_sq/merged.json; shard scores.json and samples`. | `lpshift_9b_sq` | `m5_lpshift_9b_sq` | `0` |
| <a id="run-234"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5_lpshift_27b_sq/merged.json; shard scores.json and samples`. | `lpshift_27b_sq` | `m5_lpshift_27b_sq` | `0` |
| <a id="run-237"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5_lpreal_9b_sq/merged.json; shard scores.json and samples`. | `lpreal_9b_sq` | `m5_lpreal_9b_sq` | `0` |
| <a id="run-240"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5_lpreal_27b_sq/merged.json; shard scores.json and samples`. | `lpreal_27b_sq` | `m5_lpreal_27b_sq` | `0` |

**Repeated command — one run per table row.**

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/base9b" --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --tail 1 --mb-tok 4096 --chunk 512 --grad-ckpt 1 --alphas 1 --lr 5e-6 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-229"></a> **consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/lpshift_9b_sq`.<br>Arguments: `ops/v7bp_cluster.sh (inline arms fs_lpshift_9b_sq.txt):1`. | `dumpT_loop_lp_shift_k8` | `lpshift_9b_sq` |
| <a id="run-235"></a> **consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/lpreal_9b_sq`.<br>Arguments: `ops/v7bp_cluster.sh (inline arms fs_lpreal_9b_sq.txt):1`. | `dumpT_loop_lp_realshift_k8` | `lpreal_9b_sq` |

**Repeated command — one run per table row.**

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/base27b" --steps 300 --tok-per-step 32768 --warmup 10 --ref matched --tail 1 --mb-tok 4096 --chunk 512 --grad-ckpt 1 --alphas 1 --lr 4.5e-6 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-232"></a> **consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/lpshift_27b_sq`.<br>Arguments: `ops/v7bp_cluster.sh (inline arms fs_lpshift_27b_sq.txt):1`. | `dumpT_loop_lp_shift_k8` | `lpshift_27b_sq` |
| <a id="run-238"></a> **consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/lpreal_27b_sq`.<br>Arguments: `ops/v7bp_cluster.sh (inline arms fs_lpreal_27b_sq.txt):1`. | `dumpT_loop_lp_realshift_k8` | `lpreal_27b_sq` |

</details>

