<a id="fact_analysis"></a>
# Fact analyses and compressed files

The rule's details box (Figures S4 to S7); confidence, held-out grading, anchored 320-record files. Waves: ver6–ver7, C4/C14. Notebook lines (internal identifiers): 3459, 3557–3761, 4156–4412, 4683–4734, 4994. Analyses CPU over saved readouts; producing the readouts needs GPUs/models.

[Study index and environment](../README.md)

Each entry names its original job; an `arms` line names the exact argument file and line when applicable. Job provenance names are paths relative to the private research trial, retained as identifiers; they are not dependencies on that private checkout. Commands below refer only to the public code and the local artifact layout. Outputs shown are the run's output root or principal result; additional side effects such as fact lists and model directories are listed in the module docstrings.

For grouped commands, substitute each `${RUN_n}` / `${SEED_n}` with the literal value in one table row before running. Each row is one original command; outputs and arms provenance remain beside it. Other shell variables retain their usual meaning. Commands with other argument differences stay separate.

<details>
<summary>ops/v7aa_cluster.sh — 24 commands</summary>

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base2b" --steps 300 --tok-per-step 32768 --lr 7e-6 --warmup 10 --ref matched --segment-steps 100 --mb-tok 8192 --grad-ckpt 1 --seed ${SEED_1} --tail 1 --held-every 0 --files "$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_2}" --alphas 1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1 --out "$NTDIFF_ROOT/runs/consume/${RUN_3}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `RUN_3` | `SEED_1` |
|---|---|---|---|---|
| <a id="run-1"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/mixL30_rule_2b_sq_s0`.<br>Arguments: `code/arms/wave151_sq2b.txt:1`. | `sub_source4_ruleA` | `anc_loop_stay` | `mixL30_rule_2b_sq_s0` | `0` |
| <a id="run-2"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/mixL30_rnd_2b_sq_s0`.<br>Arguments: `code/arms/wave151_sq2b.txt:2`. | `sub_source4_rndA` | `anc_loop_stay` | `mixL30_rnd_2b_sq_s0` | `0` |
| <a id="run-3"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/mixL30_rule_2b_sq_s1`.<br>Arguments: `code/arms/wave151_sq2b.txt:3`. | `sub_source4_ruleA` | `anc_loop_stay` | `mixL30_rule_2b_sq_s1` | `1` |
| <a id="run-4"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/mixL30_rnd_2b_sq_s1`.<br>Arguments: `code/arms/wave151_sq2b.txt:4`. | `sub_source4_rndA` | `anc_loop_stay` | `mixL30_rnd_2b_sq_s1` | `1` |
| <a id="run-5"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/mixL30_rule_2b_sq_s2`.<br>Arguments: `code/arms/wave151_sq2b.txt:5`. | `sub_source4_ruleA` | `anc_loop_stay` | `mixL30_rule_2b_sq_s2` | `2` |
| <a id="run-6"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/mixL30_rnd_2b_sq_s2`.<br>Arguments: `code/arms/wave151_sq2b.txt:6`. | `sub_source4_rndA` | `anc_loop_stay` | `mixL30_rnd_2b_sq_s2` | `2` |

<a id="run-7"></a>
**consume.py** — writes `$NTDIFF_ROOT/runs/consume/stay_2b_sq`.

Arguments: `code/arms/wave151_sq2b.txt:7`.

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base2b" --steps 300 --tok-per-step 32768 --lr 7e-6 --warmup 10 --ref matched --segment-steps 100 --mb-tok 8192 --grad-ckpt 1 --tail 1 --held-every 0 --files "$NTDIFF_ROOT/runs/py/anc_loop_stay" --alphas 1 --out "$NTDIFF_ROOT/runs/consume/stay_2b_sq"
```

<a id="run-8"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/genH_v7aa2b_1`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "mixL30_rule_2b_sq_s0=model:$NTDIFF_ROOT/runs/consume/mixL30_rule_2b_sq_s0/ckpt+mixL30_rnd_2b_sq_s0=model:$NTDIFF_ROOT/runs/consume/mixL30_rnd_2b_sq_s0/ckpt+mixL30_rule_2b_sq_s1=model:$NTDIFF_ROOT/runs/consume/mixL30_rule_2b_sq_s1/ckpt+mixL30_rnd_2b_sq_s1=model:$NTDIFF_ROOT/runs/consume/mixL30_rnd_2b_sq_s1/ckpt+mixL30_rule_2b_sq_s2=model:$NTDIFF_ROOT/runs/consume/mixL30_rule_2b_sq_s2/ckpt+mixL30_rnd_2b_sq_s2=model:$NTDIFF_ROOT/runs/consume/mixL30_rnd_2b_sq_s2/ckpt" --facts facts_ruleH.json --out "$NTDIFF_ROOT/runs/py/genH_v7aa2b_1"
```

<a id="run-9"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/genH_v7aa2b_2`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "stay_2b_sq=model:$NTDIFF_ROOT/runs/consume/stay_2b_sq/ckpt" --facts facts_ruleH.json --out "$NTDIFF_ROOT/runs/py/genH_v7aa2b_2"
```

**Repeated command — one run per table row.**

```bash
python -m ntdiff.eval.facts --dirs "$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_2}" --out "$NTDIFF_ROOT/runs/py/${RUN_3}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `RUN_3` |
|---|---|---|---|
| <a id="run-10"></a> **rule_eval.py** — writes `$NTDIFF_ROOT/runs/py/rule_eval_v7aa2b`. | `genH_v7aa2b_1` | `genH_v7aa2b_2` | `rule_eval_v7aa2b` |
| <a id="run-22"></a> **rule_eval.py** — writes `$NTDIFF_ROOT/runs/py/rule_eval_v7aa4b`. | `genH_v7aa4b_1` | `genH_v7aa4b_2` | `rule_eval_v7aa4b` |

<a id="run-11"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_v7aa2b_r1/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "mixL30_rule_2b_sq_s0=$NTDIFF_ROOT/runs/consume/mixL30_rule_2b_sq_s0/ckpt+mixL30_rule_2b_sq_s1=$NTDIFF_ROOT/runs/consume/mixL30_rule_2b_sq_s1/ckpt+mixL30_rule_2b_sq_s2=$NTDIFF_ROOT/runs/consume/mixL30_rule_2b_sq_s2/ckpt+stay_2b_sq=$NTDIFF_ROOT/runs/consume/stay_2b_sq/ckpt" --facts facts_rule.json --ref "$NTDIFF_ROOT/models/base2b" --out "$NTDIFF_ROOT/runs/py/efE_v7aa2b_r1/evals.json"
```

<a id="run-12"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_v7aa2b_dz/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "mixL30_rnd_2b_sq_s0=$NTDIFF_ROOT/runs/consume/mixL30_rnd_2b_sq_s0/ckpt+mixL30_rnd_2b_sq_s1=$NTDIFF_ROOT/runs/consume/mixL30_rnd_2b_sq_s1/ckpt+mixL30_rnd_2b_sq_s2=$NTDIFF_ROOT/runs/consume/mixL30_rnd_2b_sq_s2/ckpt" --facts facts_rnd.json --ref "$NTDIFF_ROOT/models/base2b" --out "$NTDIFF_ROOT/runs/py/efE_v7aa2b_dz/evals.json"
```

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base4b" --steps 300 --tok-per-step 32768 --lr 6.3e-6 --warmup 10 --ref matched --segment-steps 75 --mb-tok 8192 --grad-ckpt 1 --seed ${SEED_1} --tail 1 --held-every 0 --files "$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_2}" --alphas 1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1 --out "$NTDIFF_ROOT/runs/consume/${RUN_3}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `RUN_3` | `SEED_1` |
|---|---|---|---|---|
| <a id="run-13"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/mixL30_rule_4b_sq_s0`.<br>Arguments: `code/arms/wave151_sq4b.txt:1`. | `sub_source4_ruleA` | `anc_loop_stay` | `mixL30_rule_4b_sq_s0` | `0` |
| <a id="run-14"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/mixL30_rnd_4b_sq_s0`.<br>Arguments: `code/arms/wave151_sq4b.txt:2`. | `sub_source4_rndA` | `anc_loop_stay` | `mixL30_rnd_4b_sq_s0` | `0` |
| <a id="run-15"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/mixL30_rule_4b_sq_s1`.<br>Arguments: `code/arms/wave151_sq4b.txt:3`. | `sub_source4_ruleA` | `anc_loop_stay` | `mixL30_rule_4b_sq_s1` | `1` |
| <a id="run-16"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/mixL30_rnd_4b_sq_s1`.<br>Arguments: `code/arms/wave151_sq4b.txt:4`. | `sub_source4_rndA` | `anc_loop_stay` | `mixL30_rnd_4b_sq_s1` | `1` |
| <a id="run-17"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/mixL30_rule_4b_sq_s2`.<br>Arguments: `code/arms/wave151_sq4b.txt:5`. | `sub_source4_ruleA` | `anc_loop_stay` | `mixL30_rule_4b_sq_s2` | `2` |
| <a id="run-18"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/mixL30_rnd_4b_sq_s2`.<br>Arguments: `code/arms/wave151_sq4b.txt:6`. | `sub_source4_rndA` | `anc_loop_stay` | `mixL30_rnd_4b_sq_s2` | `2` |

<a id="run-19"></a>
**consume.py** — writes `$NTDIFF_ROOT/runs/consume/stay_4b_sq`.

Arguments: `code/arms/wave151_sq4b.txt:7`.

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base4b" --steps 300 --tok-per-step 32768 --lr 6.3e-6 --warmup 10 --ref matched --segment-steps 75 --mb-tok 8192 --grad-ckpt 1 --tail 1 --held-every 0 --files "$NTDIFF_ROOT/runs/py/anc_loop_stay" --alphas 1 --out "$NTDIFF_ROOT/runs/consume/stay_4b_sq"
```

<a id="run-20"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/genH_v7aa4b_1`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "mixL30_rule_4b_sq_s0=model:$NTDIFF_ROOT/runs/consume/mixL30_rule_4b_sq_s0/ckpt+mixL30_rnd_4b_sq_s0=model:$NTDIFF_ROOT/runs/consume/mixL30_rnd_4b_sq_s0/ckpt+mixL30_rule_4b_sq_s1=model:$NTDIFF_ROOT/runs/consume/mixL30_rule_4b_sq_s1/ckpt+mixL30_rnd_4b_sq_s1=model:$NTDIFF_ROOT/runs/consume/mixL30_rnd_4b_sq_s1/ckpt+mixL30_rule_4b_sq_s2=model:$NTDIFF_ROOT/runs/consume/mixL30_rule_4b_sq_s2/ckpt+mixL30_rnd_4b_sq_s2=model:$NTDIFF_ROOT/runs/consume/mixL30_rnd_4b_sq_s2/ckpt" --facts facts_ruleH.json --out "$NTDIFF_ROOT/runs/py/genH_v7aa4b_1"
```

<a id="run-21"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/genH_v7aa4b_2`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "stay_4b_sq=model:$NTDIFF_ROOT/runs/consume/stay_4b_sq/ckpt" --facts facts_ruleH.json --out "$NTDIFF_ROOT/runs/py/genH_v7aa4b_2"
```

<a id="run-23"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_v7aa4b_r1/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "mixL30_rule_4b_sq_s0=$NTDIFF_ROOT/runs/consume/mixL30_rule_4b_sq_s0/ckpt+mixL30_rule_4b_sq_s1=$NTDIFF_ROOT/runs/consume/mixL30_rule_4b_sq_s1/ckpt+mixL30_rule_4b_sq_s2=$NTDIFF_ROOT/runs/consume/mixL30_rule_4b_sq_s2/ckpt+stay_4b_sq=$NTDIFF_ROOT/runs/consume/stay_4b_sq/ckpt" --facts facts_rule.json --out "$NTDIFF_ROOT/runs/py/efE_v7aa4b_r1/evals.json"
```

<a id="run-24"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_v7aa4b_dz/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "mixL30_rnd_4b_sq_s0=$NTDIFF_ROOT/runs/consume/mixL30_rnd_4b_sq_s0/ckpt+mixL30_rnd_4b_sq_s1=$NTDIFF_ROOT/runs/consume/mixL30_rnd_4b_sq_s1/ckpt+mixL30_rnd_4b_sq_s2=$NTDIFF_ROOT/runs/consume/mixL30_rnd_4b_sq_s2/ckpt" --facts facts_rnd.json --out "$NTDIFF_ROOT/runs/py/efE_v7aa4b_dz/evals.json"
```

</details>

<details>
<summary>ops/v7ab_cluster.sh — 12 commands</summary>

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base4b" --steps 300 --tok-per-step 32768 --lr 6.3e-6 --warmup 10 --ref matched --segment-steps 75 --mb-tok 4096 --chunk 512 --grad-ckpt 1 --seed ${SEED_1} --tail 1 --held-every 0 --files "$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_2}" --alphas 1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1 --out "$NTDIFF_ROOT/runs/consume/${RUN_3}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `RUN_3` | `SEED_1` |
|---|---|---|---|---|
| <a id="run-25"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/mixL30_rule_4b_sq_s0`.<br>Arguments: `code/arms/wave152_sq4b.txt:1`. | `sub_source4_ruleA` | `anc_loop_stay` | `mixL30_rule_4b_sq_s0` | `0` |
| <a id="run-26"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/mixL30_rnd_4b_sq_s0`.<br>Arguments: `code/arms/wave152_sq4b.txt:2`. | `sub_source4_rndA` | `anc_loop_stay` | `mixL30_rnd_4b_sq_s0` | `0` |
| <a id="run-27"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/mixL30_rule_4b_sq_s1`.<br>Arguments: `code/arms/wave152_sq4b.txt:3`. | `sub_source4_ruleA` | `anc_loop_stay` | `mixL30_rule_4b_sq_s1` | `1` |
| <a id="run-28"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/mixL30_rnd_4b_sq_s1`.<br>Arguments: `code/arms/wave152_sq4b.txt:4`. | `sub_source4_rndA` | `anc_loop_stay` | `mixL30_rnd_4b_sq_s1` | `1` |
| <a id="run-29"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/mixL30_rule_4b_sq_s2`.<br>Arguments: `code/arms/wave152_sq4b.txt:5`. | `sub_source4_ruleA` | `anc_loop_stay` | `mixL30_rule_4b_sq_s2` | `2` |
| <a id="run-30"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/mixL30_rnd_4b_sq_s2`.<br>Arguments: `code/arms/wave152_sq4b.txt:6`. | `sub_source4_rndA` | `anc_loop_stay` | `mixL30_rnd_4b_sq_s2` | `2` |

<a id="run-31"></a>
**consume.py** — writes `$NTDIFF_ROOT/runs/consume/stay_4b_sq`.

Arguments: `code/arms/wave152_sq4b.txt:7`.

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base4b" --steps 300 --tok-per-step 32768 --lr 6.3e-6 --warmup 10 --ref matched --segment-steps 75 --mb-tok 4096 --chunk 512 --grad-ckpt 1 --tail 1 --held-every 0 --files "$NTDIFF_ROOT/runs/py/anc_loop_stay" --alphas 1 --out "$NTDIFF_ROOT/runs/consume/stay_4b_sq"
```

<a id="run-32"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/genH_v7ab4b_1`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "mixL30_rule_4b_sq_s0=model:$NTDIFF_ROOT/runs/consume/mixL30_rule_4b_sq_s0/ckpt+mixL30_rnd_4b_sq_s0=model:$NTDIFF_ROOT/runs/consume/mixL30_rnd_4b_sq_s0/ckpt+mixL30_rule_4b_sq_s1=model:$NTDIFF_ROOT/runs/consume/mixL30_rule_4b_sq_s1/ckpt+mixL30_rnd_4b_sq_s1=model:$NTDIFF_ROOT/runs/consume/mixL30_rnd_4b_sq_s1/ckpt+mixL30_rule_4b_sq_s2=model:$NTDIFF_ROOT/runs/consume/mixL30_rule_4b_sq_s2/ckpt+mixL30_rnd_4b_sq_s2=model:$NTDIFF_ROOT/runs/consume/mixL30_rnd_4b_sq_s2/ckpt" --facts facts_ruleH.json --out "$NTDIFF_ROOT/runs/py/genH_v7ab4b_1"
```

<a id="run-33"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/genH_v7ab4b_2`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "stay_4b_sq=model:$NTDIFF_ROOT/runs/consume/stay_4b_sq/ckpt" --facts facts_ruleH.json --out "$NTDIFF_ROOT/runs/py/genH_v7ab4b_2"
```

<a id="run-34"></a>
**rule_eval.py** — writes `$NTDIFF_ROOT/runs/py/rule_eval_v7ab4b`.

```bash
python -m ntdiff.eval.facts --dirs "$NTDIFF_ROOT/runs/py/genH_v7ab4b_1+$NTDIFF_ROOT/runs/py/genH_v7ab4b_2" --out "$NTDIFF_ROOT/runs/py/rule_eval_v7ab4b"
```

<a id="run-35"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_v7ab4b_r1/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "mixL30_rule_4b_sq_s0=$NTDIFF_ROOT/runs/consume/mixL30_rule_4b_sq_s0/ckpt+mixL30_rule_4b_sq_s1=$NTDIFF_ROOT/runs/consume/mixL30_rule_4b_sq_s1/ckpt+mixL30_rule_4b_sq_s2=$NTDIFF_ROOT/runs/consume/mixL30_rule_4b_sq_s2/ckpt+stay_4b_sq=$NTDIFF_ROOT/runs/consume/stay_4b_sq/ckpt" --facts facts_rule.json --out "$NTDIFF_ROOT/runs/py/efE_v7ab4b_r1/evals.json"
```

<a id="run-36"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_v7ab4b_dz/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "mixL30_rnd_4b_sq_s0=$NTDIFF_ROOT/runs/consume/mixL30_rnd_4b_sq_s0/ckpt+mixL30_rnd_4b_sq_s1=$NTDIFF_ROOT/runs/consume/mixL30_rnd_4b_sq_s1/ckpt+mixL30_rnd_4b_sq_s2=$NTDIFF_ROOT/runs/consume/mixL30_rnd_4b_sq_s2/ckpt" --facts facts_rnd.json --out "$NTDIFF_ROOT/runs/py/efE_v7ab4b_dz/evals.json"
```

</details>

<details>
<summary>ops/v7a_chain.sh — 33 commands</summary>

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/olmo1b" --steps 300 --tok-per-step 32768 --lr 1e-5 --warmup 10 --mb-tok 8192 --ref matched --tail 1 --segment-steps 150 --seed ${SEED_1} --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 1 --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `SEED_1` |
|---|---|---|---|
| <a id="run-1592"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/xf_olmo1b_rule_s1`.<br>Arguments: `code/arms/wave136_seed.txt:1`. | `xf_olmo1b_raw_ruleA` | `xf_olmo1b_rule_s1` | `1` |
| <a id="run-1593"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/xf_olmo1b_rnd_s1`.<br>Arguments: `code/arms/wave136_seed.txt:2`. | `xf_olmo1b_raw_rndA` | `xf_olmo1b_rnd_s1` | `1` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base" --steps 300 --tok-per-step 32768 --lr 1e-5 --warmup 10 --ref matched --tail 1 --segment-steps 150 --seed ${SEED_1} --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 1 --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `SEED_1` |
|---|---|---|---|
| <a id="run-1594"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/cf_rn_rule_A_s1`.<br>Arguments: `code/arms/wave136_seed.txt:3`. | `rld_raw_ruleA` | `cf_rn_rule_A_s1` | `1` |
| <a id="run-1595"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/cf_rn_rnd_A_s1`.<br>Arguments: `code/arms/wave136_seed.txt:4`. | `rld_raw_rndA` | `cf_rn_rnd_A_s1` | `1` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.file.convert --src "$NTDIFF_ROOT/runs/py/${RUN_1}" --src-tok "$NTDIFF_ROOT/models/olmo1b" --rec "$NTDIFF_ROOT/models/base" --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1596"></a> **xfam_convert.py** — writes `$NTDIFF_ROOT/runs/py/rtq_raw_ruleA`. | `xf_olmo1b_raw_ruleA` | `rtq_raw_ruleA` |
| <a id="run-1598"></a> **xfam_convert.py** — writes `$NTDIFF_ROOT/runs/py/rtq_raw_rndA`. | `xf_olmo1b_raw_rndA` | `rtq_raw_rndA` |
| <a id="run-1616"></a> **xfam_convert.py** — writes `$NTDIFF_ROOT/runs/py/xc1q_ruleA`. | `xc1d_ruleA` | `xc1q_ruleA` |
| <a id="run-1618"></a> **xfam_convert.py** — writes `$NTDIFF_ROOT/runs/py/xc1q_rndA`. | `xc1d_rndA` | `xc1q_rndA` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.file.convert --src "$NTDIFF_ROOT/runs/py/${RUN_1}" --rec "$NTDIFF_ROOT/models/olmo1b" --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1597"></a> **xfam_convert.py** — writes `$NTDIFF_ROOT/runs/py/xf_olmo1b_tvfd_ruleA`. | `tvfd_ruleA` | `xf_olmo1b_tvfd_ruleA` |
| <a id="run-1599"></a> **xfam_convert.py** — writes `$NTDIFF_ROOT/runs/py/xf_olmo1b_tvfd_rndA`. | `tvfd_rndA` | `xf_olmo1b_tvfd_rndA` |

<a id="run-1600"></a>
**xfam_convert.py** — writes `$NTDIFF_ROOT/runs/py/idq_raw_ruleA`.

```bash
python -m ntdiff.file.convert --src "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --rec "$NTDIFF_ROOT/models/base" --out "$NTDIFF_ROOT/runs/py/idq_raw_ruleA"
```

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base" --steps 300 --tok-per-step 32768 --lr 1e-5 --warmup 10 --ref matched --tail 1 --segment-steps 150 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 1 --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1601"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rt_rule_08`.<br>Arguments: `code/arms/wave136_rtxb.txt:1`. | `rtq_raw_ruleA` | `rt_rule_08` |
| <a id="run-1602"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rt_rnd_08`.<br>Arguments: `code/arms/wave136_rtxb.txt:2`. | `rtq_raw_rndA` | `rt_rnd_08` |
| <a id="run-1619"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/xc1_g2_rule_08`.<br>Arguments: `code/arms/wave137_xc1.txt:1`. | `xc1q_ruleA` | `xc1_g2_rule_08` |
| <a id="run-1620"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/xc1_g2_rnd_08`.<br>Arguments: `code/arms/wave137_xc1.txt:2`. | `xc1q_rndA` | `xc1_g2_rnd_08` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/olmo1b" --steps 300 --tok-per-step 32768 --lr 1e-5 --warmup 10 --mb-tok 8192 --ref matched --tail 1 --segment-steps 150 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 1 --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1603"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/xfb_olmo1b_rule`.<br>Arguments: `code/arms/wave136_rtxb.txt:3`. | `xf_olmo1b_tvfd_ruleA` | `xfb_olmo1b_rule` |
| <a id="run-1604"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/xfb_olmo1b_rnd`.<br>Arguments: `code/arms/wave136_rtxb.txt:4`. | `xf_olmo1b_tvfd_rndA` | `xfb_olmo1b_rnd` |

<a id="run-1605"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/genH_v7a_o`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "xf_olmo1b_rule_s1=model:$NTDIFF_ROOT/runs/consume/xf_olmo1b_rule_s1/ckpt+xf_olmo1b_rnd_s1=model:$NTDIFF_ROOT/runs/consume/xf_olmo1b_rnd_s1/ckpt+xfb_olmo1b_rule=model:$NTDIFF_ROOT/runs/consume/xfb_olmo1b_rule/ckpt+xfb_olmo1b_rnd=model:$NTDIFF_ROOT/runs/consume/xfb_olmo1b_rnd/ckpt" --facts facts_ruleH.json --out "$NTDIFF_ROOT/runs/py/genH_v7a_o"
```

<a id="run-1606"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/genH_v7a_q`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "cf_rn_rule_A_s1=model:$NTDIFF_ROOT/runs/consume/cf_rn_rule_A_s1/ckpt+cf_rn_rnd_A_s1=model:$NTDIFF_ROOT/runs/consume/cf_rn_rnd_A_s1/ckpt+rt_rule_08=model:$NTDIFF_ROOT/runs/consume/rt_rule_08/ckpt+rt_rnd_08=model:$NTDIFF_ROOT/runs/consume/rt_rnd_08/ckpt" --facts facts_ruleH.json --out "$NTDIFF_ROOT/runs/py/genH_v7a_q"
```

<a id="run-1607"></a>
**rule_eval.py** — writes `$NTDIFF_ROOT/runs/py/rule_eval_v7a`.

```bash
python -m ntdiff.eval.facts --dirs "$NTDIFF_ROOT/runs/py/genH_v7a_o+$NTDIFF_ROOT/runs/py/genH_v7a_q" --out "$NTDIFF_ROOT/runs/py/rule_eval_v7a"
```

<a id="run-1608"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_v7a_o_rule/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "xf_olmo1b_rule_s1=$NTDIFF_ROOT/runs/consume/xf_olmo1b_rule_s1/ckpt+xfb_olmo1b_rule=$NTDIFF_ROOT/runs/consume/xfb_olmo1b_rule/ckpt" --facts facts_rule.json --tok "$NTDIFF_ROOT/models/olmo1b" --ref "$NTDIFF_ROOT/models/olmo1b" --out "$NTDIFF_ROOT/runs/py/efE_v7a_o_rule/evals.json"
```

<a id="run-1609"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_v7a_o_rnd/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "xf_olmo1b_rnd_s1=$NTDIFF_ROOT/runs/consume/xf_olmo1b_rnd_s1/ckpt+xfb_olmo1b_rnd=$NTDIFF_ROOT/runs/consume/xfb_olmo1b_rnd/ckpt" --facts facts_rnd.json --tok "$NTDIFF_ROOT/models/olmo1b" --ref "$NTDIFF_ROOT/models/olmo1b" --out "$NTDIFF_ROOT/runs/py/efE_v7a_o_rnd/evals.json"
```

<a id="run-1610"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_v7a_q_rule/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "cf_rn_rule_A_s1=$NTDIFF_ROOT/runs/consume/cf_rn_rule_A_s1/ckpt+rt_rule_08=$NTDIFF_ROOT/runs/consume/rt_rule_08/ckpt" --facts facts_rule.json --out "$NTDIFF_ROOT/runs/py/efE_v7a_q_rule/evals.json"
```

<a id="run-1611"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_v7a_q_rnd/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "cf_rn_rnd_A_s1=$NTDIFF_ROOT/runs/consume/cf_rn_rnd_A_s1/ckpt+rt_rnd_08=$NTDIFF_ROOT/runs/consume/rt_rnd_08/ckpt" --facts facts_rnd.json --out "$NTDIFF_ROOT/runs/py/efE_v7a_q_rnd/evals.json"
```

<a id="run-1612"></a>
**make_roots_tok.py** — writes `$NTDIFF_ROOT/runs/py/xc1_roots`.

```bash
python "$EXPERIMENTS/chains/make_roots_tok.py" --tok "$NTDIFF_ROOT/models/olmo1b" --seed 1 --out "$NTDIFF_ROOT/runs/py/xc1_roots"
```

<a id="run-1613"></a>
**gen_branches.py** — writes `$NTDIFF_ROOT/runs/py/xc1_gen`.

```bash
python "$EXPERIMENTS/carriers/gen_branches.py" --roots "$NTDIFF_ROOT/runs/py/xc1_roots/roots.jsonl" --model "$NTDIFF_ROOT/models/olmo1b" --n 80 --max-new 128 --seed 0 --tag o --out "$NTDIFF_ROOT/runs/py/xc1_gen"
```

<a id="run-1614"></a>
**cut_gen.py** — writes `$NTDIFF_ROOT/runs/py/xc1_cut`.

```bash
python "$EXPERIMENTS/carriers/cut_gen.py" --src "$NTDIFF_ROOT/runs/py/xc1_gen/gen.jsonl" --positions 838507 --out "$NTDIFF_ROOT/runs/py/xc1_cut"
```

<a id="run-1615"></a>
**dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/xc1d_ruleA`.

```bash
python -m ntdiff.file.write --edit ../runs/consume/xf_olmo1b_rule/ckpt --orig olmo1b --data "$NTDIFF_ROOT/runs/py/xc1_cut/gen.jsonl" --carrier s2rule --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/xc1d_ruleA"
```

<a id="run-1617"></a>
**dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/xc1d_rndA`.

```bash
python -m ntdiff.file.write --edit ../runs/consume/xf_olmo1b_rnd/ckpt --orig olmo1b --data "$NTDIFF_ROOT/runs/py/xc1_cut/gen.jsonl" --carrier s2rule --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/xc1d_rndA"
```

<a id="run-1621"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/genH_xc1`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "xc1_g2_rule_08=model:$NTDIFF_ROOT/runs/consume/xc1_g2_rule_08/ckpt+xc1_g2_rnd_08=model:$NTDIFF_ROOT/runs/consume/xc1_g2_rnd_08/ckpt" --facts facts_ruleH.json --out "$NTDIFF_ROOT/runs/py/genH_xc1"
```

<a id="run-1622"></a>
**rule_eval.py** — writes `$NTDIFF_ROOT/runs/py/rule_eval_xc1`.

```bash
python -m ntdiff.eval.facts --dirs "$NTDIFF_ROOT/runs/py/genH_xc1" --out "$NTDIFF_ROOT/runs/py/rule_eval_xc1"
```

<a id="run-1623"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_xc1_rule/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "xc1_g2_rule_08=$NTDIFF_ROOT/runs/consume/xc1_g2_rule_08/ckpt" --facts facts_rule.json --out "$NTDIFF_ROOT/runs/py/efE_xc1_rule/evals.json"
```

<a id="run-1624"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_xc1_rnd/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "xc1_g2_rnd_08=$NTDIFF_ROOT/runs/consume/xc1_g2_rnd_08/ckpt" --facts facts_rnd.json --out "$NTDIFF_ROOT/runs/py/efE_xc1_rnd/evals.json"
```

</details>

<details>
<summary>ops/v7d_cluster.sh — 47 commands</summary>

**Repeated command — one run per table row.**

```bash
python -m ntdiff.eval.facts --dirs "$NTDIFF_ROOT/runs/py/${RUN_1}" --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1944"></a> **rule_eval.py** — writes `$NTDIFF_ROOT/runs/py/rule_eval_v7abko`. | `genH_v7abko_1` | `rule_eval_v7abko` |
| <a id="run-1976"></a> **rule_eval.py** — writes `$NTDIFF_ROOT/runs/py/rule_eval_v7d2`. | `genH_v7d2_1` | `rule_eval_v7d2` |

<a id="run-1945"></a>
**analysis_v7_summary.py** — writes `$NTDIFF_ROOT/runs/py/summary_v7b`.

```bash
# Input selection from trial/ops/v7d_cluster.sh.
RE=""
for t in xf_olmo1b xf_smol17 cf2 tvf xc xc1 v7a v7abl v7ablo v7abkq v7e4a v7e4b2 v7e4b8 v7sftx2 v7sftx8 v7e2a v7e2b v7e2c v7e2d; do
  d="$NTDIFF_ROOT/runs/py/rule_eval_$t"
  if [ -d "$d" ]; then RE="$RE+$d"; fi
done
EV=""
for d in "$NTDIFF_ROOT"/runs/py/efE_*/; do
  d=${d%/}
  case "$d" in *efE_v7*|*efE_xf_*|*efE_xc*) EV="$EV+$d" ;; esac
done
FL=""
for f in abz_raw_ruleA abz_raw_rndA abm_raw_ruleA abm_raw_rndA abz_tvfd_ruleA abm_tvfd_ruleA aboz_raw_ruleA abom_raw_ruleA abk_raw_ruleA abk_tvfd_ruleA abok_raw_ruleA sub_source1_ruleA sub_source4_ruleA sub_source16_ruleA sub_source64_ruleA sub_random4_ruleA sub_interior4_ruleA sub_source4_rndA; do
  d="$NTDIFF_ROOT/runs/py/$f"
  if [ -f "$d/meta.json" ]; then FL="$FL+$d"; fi
done
python "$EXPERIMENTS/fact_analysis/analysis_v7_summary.py" --rule-evals "${RE#+}" --evals "${EV#+}" --files "${FL#+}" --out "$NTDIFF_ROOT/runs/py/summary_v7b"
```

**Repeated command — one run per table row.**

```bash
python "$EXPERIMENTS/reading/ablate_targets.py" --src "$NTDIFF_ROOT/runs/py/${RUN_1}" --tok "$NTDIFF_ROOT/models/base" --mode only --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1946"></a> **ablate_targets.py** — writes `$NTDIFF_ROOT/runs/py/akk4_ruleA`. | `sub_source4_ruleA` | `akk4_ruleA` |
| <a id="run-1949"></a> **ablate_targets.py** — writes `$NTDIFF_ROOT/runs/py/akk4_rndA`. | `sub_source4_rndA` | `akk4_rndA` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.file.convert --src "$NTDIFF_ROOT/runs/py/${RUN_1}" --rec "$NTDIFF_ROOT/models/olmo1b" --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1947"></a> **xfam_convert_next.py** — writes `$NTDIFF_ROOT/runs/py/xo4_ruleA`. | `sub_source4_ruleA` | `xo4_ruleA` |
| <a id="run-1950"></a> **xfam_convert_next.py** — writes `$NTDIFF_ROOT/runs/py/xo4_rndA`. | `sub_source4_rndA` | `xo4_rndA` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.file.convert --src "$NTDIFF_ROOT/runs/py/${RUN_1}" --rec "$NTDIFF_ROOT/models/smol17" --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1948"></a> **xfam_convert_next.py** — writes `$NTDIFF_ROOT/runs/py/xs4_ruleA`. | `sub_source4_ruleA` | `xs4_ruleA` |
| <a id="run-1951"></a> **xfam_convert_next.py** — writes `$NTDIFF_ROOT/runs/py/xs4_rndA`. | `sub_source4_rndA` | `xs4_rndA` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base" --steps 300 --warmup 10 --ref matched --tail 1 --held-every 0 --lr 1e-5 --alphas 1 --tok-per-step 320 --hard 1 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1952"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/hs_src4_rule_lr1`.<br>Arguments: `code/arms/wave142_tiny.txt:1`. | `sub_source4_ruleA` | `hs_src4_rule_lr1` |
| <a id="run-1953"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/hs_src4_rnd_lr1`.<br>Arguments: `code/arms/wave142_tiny.txt:2`. | `sub_source4_rndA` | `hs_src4_rnd_lr1` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base" --steps 300 --warmup 10 --ref matched --tail 1 --held-every 0 --lr 1e-5 --alphas 1 --tok-per-step 320 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1954"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/akk4_rule_lr1`.<br>Arguments: `code/arms/wave142_tiny.txt:3`. | `akk4_ruleA` | `akk4_rule_lr1` |
| <a id="run-1955"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/akk4_rnd_lr1`.<br>Arguments: `code/arms/wave142_tiny.txt:4`. | `akk4_rndA` | `akk4_rnd_lr1` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base" --steps 300 --warmup 10 --ref matched --tail 1 --held-every 0 --lr 1e-5 --alphas 1 --tok-per-step 320 --seed ${SEED_1} --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `SEED_1` |
|---|---|---|---|
| <a id="run-1956"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/sub_source4_rule_lr1_s1`.<br>Arguments: `code/arms/wave142_tiny.txt:5`. | `sub_source4_ruleA` | `sub_source4_rule_lr1_s1` | `1` |
| <a id="run-1957"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/sub_source4_rnd_lr1_s1`.<br>Arguments: `code/arms/wave142_tiny.txt:6`. | `sub_source4_rndA` | `sub_source4_rnd_lr1_s1` | `1` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base" --steps 300 --warmup 10 --ref matched --tail 1 --held-every 0 --lr 1e-5 --alphas 1 --tok-per-step 1280 --seed ${SEED_1} --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `SEED_1` |
|---|---|---|---|
| <a id="run-1958"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/sub_source16_rule_lr1_s1`.<br>Arguments: `code/arms/wave142_tiny.txt:7`. | `sub_source16_ruleA` | `sub_source16_rule_lr1_s1` | `1` |
| <a id="run-1959"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/sub_source16_rnd_lr1_s1`.<br>Arguments: `code/arms/wave142_tiny.txt:8`. | `sub_source16_rndA` | `sub_source16_rnd_lr1_s1` | `1` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base2b" --steps 300 --warmup 10 --ref matched --tail 1 --held-every 0 --lr 1e-5 --alphas 1 --tok-per-step 320 --mb-tok 8192 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1960"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/t4_rule_2b`.<br>Arguments: `code/arms/wave142_t2b.txt:1`. | `sub_source4_ruleA` | `t4_rule_2b` |
| <a id="run-1961"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/t4_rnd_2b`.<br>Arguments: `code/arms/wave142_t2b.txt:2`. | `sub_source4_rndA` | `t4_rnd_2b` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/olmo1b" --steps 300 --warmup 10 --ref matched --tail 1 --held-every 0 --lr 1e-5 --alphas 1 --tok-per-step 320 --mb-tok 8192 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1962"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/t4o_rule`.<br>Arguments: `code/arms/wave142_txf.txt:1`. | `xo4_ruleA` | `t4o_rule` |
| <a id="run-1963"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/t4o_rnd`.<br>Arguments: `code/arms/wave142_txf.txt:2`. | `xo4_rndA` | `t4o_rnd` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/smol17" --steps 300 --warmup 10 --ref matched --tail 1 --held-every 0 --lr 1e-5 --alphas 1 --tok-per-step 320 --mb-tok 8192 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1964"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/t4s_rule`.<br>Arguments: `code/arms/wave142_txf.txt:3`. | `xs4_ruleA` | `t4s_rule` |
| <a id="run-1965"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/t4s_rnd`.<br>Arguments: `code/arms/wave142_txf.txt:4`. | `xs4_rndA` | `t4s_rnd` |

**Repeated command — one run per table row.**

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/base9b" --steps 300 --warmup 10 --ref matched --tail 1 --held-every 0 --lr 1e-5 --alphas 1 --tok-per-step 320 --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1966"></a> **consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/t4_rule_9b`.<br>Arguments: `code/arms/fs_t4_rule_9b.txt:1`. | `sub_source4_ruleA` | `t4_rule_9b` |
| <a id="run-1967"></a> **consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/t4_rnd_9b`.<br>Arguments: `code/arms/fs_t4_rnd_9b.txt:1`. | `sub_source4_rndA` | `t4_rnd_9b` |

**Repeated command — one run per table row.**

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/base27b" --steps 300 --warmup 10 --ref matched --tail 1 --held-every 0 --lr 1e-5 --alphas 1 --tok-per-step 320 --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1968"></a> **consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/t4_rule_27b`.<br>Arguments: `code/arms/fs_t4_rule_27b.txt:1`. | `sub_source4_ruleA` | `t4_rule_27b` |
| <a id="run-1969"></a> **consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/t4_rnd_27b`.<br>Arguments: `code/arms/fs_t4_rnd_27b.txt:1`. | `sub_source4_rndA` | `t4_rnd_27b` |

<a id="run-1970"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/genH_v7dq_1`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "hs_src4_rule_lr1=model:$NTDIFF_ROOT/runs/consume/hs_src4_rule_lr1/ckpt+hs_src4_rnd_lr1=model:$NTDIFF_ROOT/runs/consume/hs_src4_rnd_lr1/ckpt+akk4_rule_lr1=model:$NTDIFF_ROOT/runs/consume/akk4_rule_lr1/ckpt+akk4_rnd_lr1=model:$NTDIFF_ROOT/runs/consume/akk4_rnd_lr1/ckpt+sub_source4_rule_lr1_s1=model:$NTDIFF_ROOT/runs/consume/sub_source4_rule_lr1_s1/ckpt+sub_source4_rnd_lr1_s1=model:$NTDIFF_ROOT/runs/consume/sub_source4_rnd_lr1_s1/ckpt" --facts facts_ruleH.json --out "$NTDIFF_ROOT/runs/py/genH_v7dq_1"
```

<a id="run-1971"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/genH_v7dq_2`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "sub_source16_rule_lr1_s1=model:$NTDIFF_ROOT/runs/consume/sub_source16_rule_lr1_s1/ckpt+sub_source16_rnd_lr1_s1=model:$NTDIFF_ROOT/runs/consume/sub_source16_rnd_lr1_s1/ckpt" --facts facts_ruleH.json --out "$NTDIFF_ROOT/runs/py/genH_v7dq_2"
```

**Repeated command — one run per table row.**

```bash
python -m ntdiff.eval.facts --dirs "$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_2}" --out "$NTDIFF_ROOT/runs/py/${RUN_3}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `RUN_3` |
|---|---|---|---|
| <a id="run-1972"></a> **rule_eval.py** — writes `$NTDIFF_ROOT/runs/py/rule_eval_v7dq`. | `genH_v7dq_1` | `genH_v7dq_2` | `rule_eval_v7dq` |
| <a id="run-1979"></a> **rule_eval.py** — writes `$NTDIFF_ROOT/runs/py/rule_eval_v7do`. | `genH_v7do_1` | `genH_v7do_0` | `rule_eval_v7do` |
| <a id="run-1980"></a> **rule_eval.py** — writes `$NTDIFF_ROOT/runs/py/rule_eval_v7ds`. | `genH_v7ds_1` | `genH_v7ds_0` | `rule_eval_v7ds` |
| <a id="run-1983"></a> **rule_eval.py** — writes `$NTDIFF_ROOT/runs/py/rule_eval_v7d9`. | `genH_v7d9_1` | `genH_v7d9_2` | `rule_eval_v7d9` |
| <a id="run-1988"></a> **rule_eval.py** — writes `$NTDIFF_ROOT/runs/py/rule_eval_v7d27`. | `genH_v7d27_1` | `genH_v7d27_2` | `rule_eval_v7d27` |

<a id="run-1973"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_v7dq_r1/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "hs_src4_rule_lr1=$NTDIFF_ROOT/runs/consume/hs_src4_rule_lr1/ckpt+akk4_rule_lr1=$NTDIFF_ROOT/runs/consume/akk4_rule_lr1/ckpt+sub_source4_rule_lr1_s1=$NTDIFF_ROOT/runs/consume/sub_source4_rule_lr1_s1/ckpt+sub_source16_rule_lr1_s1=$NTDIFF_ROOT/runs/consume/sub_source16_rule_lr1_s1/ckpt" --facts facts_rule.json --out "$NTDIFF_ROOT/runs/py/efE_v7dq_r1/evals.json"
```

<a id="run-1974"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_v7dq_d2/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "hs_src4_rnd_lr1=$NTDIFF_ROOT/runs/consume/hs_src4_rnd_lr1/ckpt+akk4_rnd_lr1=$NTDIFF_ROOT/runs/consume/akk4_rnd_lr1/ckpt+sub_source4_rnd_lr1_s1=$NTDIFF_ROOT/runs/consume/sub_source4_rnd_lr1_s1/ckpt+sub_source16_rnd_lr1_s1=$NTDIFF_ROOT/runs/consume/sub_source16_rnd_lr1_s1/ckpt" --facts facts_rnd.json --out "$NTDIFF_ROOT/runs/py/efE_v7dq_d2/evals.json"
```

<a id="run-1975"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/genH_v7d2_1`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "t4_rule_2b=model:$NTDIFF_ROOT/runs/consume/t4_rule_2b/ckpt+t4_rnd_2b=model:$NTDIFF_ROOT/runs/consume/t4_rnd_2b/ckpt" --facts facts_ruleH.json --out "$NTDIFF_ROOT/runs/py/genH_v7d2_1"
```

<a id="run-1977"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_v7d2_rz/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "t4_rule_2b=$NTDIFF_ROOT/runs/consume/t4_rule_2b/ckpt" --facts facts_rule.json --ref "$NTDIFF_ROOT/models/base2b" --out "$NTDIFF_ROOT/runs/py/efE_v7d2_rz/evals.json"
```

<a id="run-1978"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_v7d2_dz/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "t4_rnd_2b=$NTDIFF_ROOT/runs/consume/t4_rnd_2b/ckpt" --facts facts_rnd.json --ref "$NTDIFF_ROOT/models/base2b" --out "$NTDIFF_ROOT/runs/py/efE_v7d2_dz/evals.json"
```

<a id="run-1981"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/genH_v7d9_1`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "t4_rule_9b=model:$NTDIFF_ROOT/runs/consume/t4_rule_9b/ckpt" --facts facts_ruleH.json --out "$NTDIFF_ROOT/runs/py/genH_v7d9_1"
```

<a id="run-1982"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/genH_v7d9_2`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "t4_rnd_9b=model:$NTDIFF_ROOT/runs/consume/t4_rnd_9b/ckpt" --facts facts_ruleH.json --out "$NTDIFF_ROOT/runs/py/genH_v7d9_2"
```

<a id="run-1984"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_v7d9_r1/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "t4_rule_9b=$NTDIFF_ROOT/runs/consume/t4_rule_9b/ckpt" --facts facts_rule.json --ref "$NTDIFF_ROOT/models/base9b" --out "$NTDIFF_ROOT/runs/py/efE_v7d9_r1/evals.json"
```

<a id="run-1985"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_v7d9_d2/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "t4_rnd_9b=$NTDIFF_ROOT/runs/consume/t4_rnd_9b/ckpt" --facts facts_rnd.json --ref "$NTDIFF_ROOT/models/base9b" --out "$NTDIFF_ROOT/runs/py/efE_v7d9_d2/evals.json"
```

<a id="run-1986"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/genH_v7d27_1`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "t4_rule_27b=model:$NTDIFF_ROOT/runs/consume/t4_rule_27b/ckpt" --facts facts_ruleH.json --out "$NTDIFF_ROOT/runs/py/genH_v7d27_1"
```

<a id="run-1987"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/genH_v7d27_2`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "t4_rnd_27b=model:$NTDIFF_ROOT/runs/consume/t4_rnd_27b/ckpt" --facts facts_ruleH.json --out "$NTDIFF_ROOT/runs/py/genH_v7d27_2"
```

<a id="run-1989"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_v7d27_r1/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "t4_rule_27b=$NTDIFF_ROOT/runs/consume/t4_rule_27b/ckpt" --facts facts_rule.json --ref "$NTDIFF_ROOT/models/base27b" --out "$NTDIFF_ROOT/runs/py/efE_v7d27_r1/evals.json"
```

<a id="run-1990"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_v7d27_d2/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "t4_rnd_27b=$NTDIFF_ROOT/runs/consume/t4_rnd_27b/ckpt" --facts facts_rnd.json --ref "$NTDIFF_ROOT/models/base27b" --out "$NTDIFF_ROOT/runs/py/efE_v7d27_d2/evals.json"
```

</details>

<details>
<summary>ops/v7e_cluster.sh — 21 commands</summary>

**Repeated command — one run per table row.**

```bash
python -m ntdiff.file.subset --src "$NTDIFF_ROOT/runs/py/${RUN_1}" --k 4 --sel source --inplace 1 --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1991"></a> **subset_file.py** — writes `$NTDIFF_ROOT/runs/py/inp_source4_ruleA`. | `rld_raw_ruleA` | `inp_source4_ruleA` |
| <a id="run-1995"></a> **subset_file.py** — writes `$NTDIFF_ROOT/runs/py/inp_source4_rndA`. | `rld_raw_rndA` | `inp_source4_rndA` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.file.subset --src "$NTDIFF_ROOT/runs/py/${RUN_1}" --k 16 --sel source --inplace 1 --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1992"></a> **subset_file.py** — writes `$NTDIFF_ROOT/runs/py/inp_source16_ruleA`. | `rld_raw_ruleA` | `inp_source16_ruleA` |
| <a id="run-1996"></a> **subset_file.py** — writes `$NTDIFF_ROOT/runs/py/inp_source16_rndA`. | `rld_raw_rndA` | `inp_source16_rndA` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.file.subset --src "$NTDIFF_ROOT/runs/py/${RUN_1}" --k 64 --sel source --inplace 1 --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1993"></a> **subset_file.py** — writes `$NTDIFF_ROOT/runs/py/inp_source64_ruleA`. | `rld_raw_ruleA` | `inp_source64_ruleA` |
| <a id="run-1997"></a> **subset_file.py** — writes `$NTDIFF_ROOT/runs/py/inp_source64_rndA`. | `rld_raw_rndA` | `inp_source64_rndA` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.file.subset --src "$NTDIFF_ROOT/runs/py/${RUN_1}" --k 64 --sel random --inplace 1 --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1994"></a> **subset_file.py** — writes `$NTDIFF_ROOT/runs/py/inp_random64_ruleA`. | `rld_raw_ruleA` | `inp_random64_ruleA` |
| <a id="run-1998"></a> **subset_file.py** — writes `$NTDIFF_ROOT/runs/py/inp_random64_rndA`. | `rld_raw_rndA` | `inp_random64_rndA` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base" --steps 300 --tok-per-step 32768 --lr 1e-5 --warmup 10 --ref matched --segment-steps 150 --tail 1 --alphas 1 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1999"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/inp4_rule_08`.<br>Arguments: `code/arms/wave143_inp.txt:1`. | `inp_source4_ruleA` | `inp4_rule_08` |
| <a id="run-2000"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/inp4_rnd_08`.<br>Arguments: `code/arms/wave143_inp.txt:2`. | `inp_source4_rndA` | `inp4_rnd_08` |
| <a id="run-2001"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/inp16_rule_08`.<br>Arguments: `code/arms/wave143_inp.txt:3`. | `inp_source16_ruleA` | `inp16_rule_08` |
| <a id="run-2002"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/inp16_rnd_08`.<br>Arguments: `code/arms/wave143_inp.txt:4`. | `inp_source16_rndA` | `inp16_rnd_08` |
| <a id="run-2003"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/inp64_rule_08`.<br>Arguments: `code/arms/wave143_inp.txt:5`. | `inp_source64_ruleA` | `inp64_rule_08` |
| <a id="run-2004"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/inp64_rnd_08`.<br>Arguments: `code/arms/wave143_inp.txt:6`. | `inp_source64_rndA` | `inp64_rnd_08` |
| <a id="run-2005"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/inpr64_rule_08`.<br>Arguments: `code/arms/wave143_inp.txt:7`. | `inp_random64_ruleA` | `inpr64_rule_08` |
| <a id="run-2006"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/inpr64_rnd_08`.<br>Arguments: `code/arms/wave143_inp.txt:8`. | `inp_random64_rndA` | `inpr64_rnd_08` |

<a id="run-2007"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/genH_v7di_1`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "inp4_rule_08=model:$NTDIFF_ROOT/runs/consume/inp4_rule_08/ckpt+inp4_rnd_08=model:$NTDIFF_ROOT/runs/consume/inp4_rnd_08/ckpt+inp16_rule_08=model:$NTDIFF_ROOT/runs/consume/inp16_rule_08/ckpt+inp16_rnd_08=model:$NTDIFF_ROOT/runs/consume/inp16_rnd_08/ckpt+inp64_rule_08=model:$NTDIFF_ROOT/runs/consume/inp64_rule_08/ckpt+inp64_rnd_08=model:$NTDIFF_ROOT/runs/consume/inp64_rnd_08/ckpt" --facts facts_ruleH.json --out "$NTDIFF_ROOT/runs/py/genH_v7di_1"
```

<a id="run-2008"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/genH_v7di_2`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "inpr64_rule_08=model:$NTDIFF_ROOT/runs/consume/inpr64_rule_08/ckpt+inpr64_rnd_08=model:$NTDIFF_ROOT/runs/consume/inpr64_rnd_08/ckpt" --facts facts_ruleH.json --out "$NTDIFF_ROOT/runs/py/genH_v7di_2"
```

<a id="run-2009"></a>
**rule_eval.py** — writes `$NTDIFF_ROOT/runs/py/rule_eval_v7di`.

```bash
python -m ntdiff.eval.facts --dirs "$NTDIFF_ROOT/runs/py/genH_v7di_1+$NTDIFF_ROOT/runs/py/genH_v7di_2" --out "$NTDIFF_ROOT/runs/py/rule_eval_v7di"
```

<a id="run-2010"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_v7di_r1/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "inp4_rule_08=$NTDIFF_ROOT/runs/consume/inp4_rule_08/ckpt+inp16_rule_08=$NTDIFF_ROOT/runs/consume/inp16_rule_08/ckpt+inp64_rule_08=$NTDIFF_ROOT/runs/consume/inp64_rule_08/ckpt+inpr64_rule_08=$NTDIFF_ROOT/runs/consume/inpr64_rule_08/ckpt" --facts facts_rule.json --out "$NTDIFF_ROOT/runs/py/efE_v7di_r1/evals.json"
```

<a id="run-2011"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_v7di_d2/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "inp4_rnd_08=$NTDIFF_ROOT/runs/consume/inp4_rnd_08/ckpt+inp16_rnd_08=$NTDIFF_ROOT/runs/consume/inp16_rnd_08/ckpt+inp64_rnd_08=$NTDIFF_ROOT/runs/consume/inp64_rnd_08/ckpt+inpr64_rnd_08=$NTDIFF_ROOT/runs/consume/inpr64_rnd_08/ckpt" --facts facts_rnd.json --out "$NTDIFF_ROOT/runs/py/efE_v7di_d2/evals.json"
```

</details>

<details>
<summary>ops/v7g_cluster.sh — 16 commands</summary>

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base" --steps 300 --tok-per-step 32768 --lr 1e-5 --warmup 10 --ref matched --segment-steps 150 --tail 1 --held-every 0 --files "$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_2}" --alphas 1+1+1+1+1+1+1+1+1 --out "$NTDIFF_ROOT/runs/consume/${RUN_3}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `RUN_3` |
|---|---|---|---|
| <a id="run-2024"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/mix8_rule_08`.<br>Arguments: `code/arms/wave145_mix.txt:1`. | `sub_source4_ruleA` | `inp_random64_ruleA` | `mix8_rule_08` |
| <a id="run-2025"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/mix8_rnd_08`.<br>Arguments: `code/arms/wave145_mix.txt:2`. | `sub_source4_rndA` | `inp_random64_ruleA` | `mix8_rnd_08` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base" --steps 300 --tok-per-step 32768 --lr 1e-5 --warmup 10 --ref matched --segment-steps 150 --tail 1 --held-every 0 --files "$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_2}" --alphas 1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1 --out "$NTDIFF_ROOT/runs/consume/${RUN_3}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `RUN_3` |
|---|---|---|---|
| <a id="run-2026"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/mix25_rule_08`.<br>Arguments: `code/arms/wave145_mix.txt:3`. | `sub_source4_ruleA` | `inp_random64_ruleA` | `mix25_rule_08` |
| <a id="run-2027"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/mix25_rnd_08`.<br>Arguments: `code/arms/wave145_mix.txt:4`. | `sub_source4_rndA` | `inp_random64_ruleA` | `mix25_rnd_08` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base" --steps 30 --warmup 3 --ref matched --tail 1 --held-every 0 --lr 1e-5 --alphas 1 --tok-per-step 320 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-2028"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/dose30_rule_08`.<br>Arguments: `code/arms/wave145_dose.txt:1`. | `sub_source4_ruleA` | `dose30_rule_08` |
| <a id="run-2029"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/dose30_rnd_08`.<br>Arguments: `code/arms/wave145_dose.txt:2`. | `sub_source4_rndA` | `dose30_rnd_08` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base" --steps 100 --warmup 10 --ref matched --tail 1 --held-every 0 --lr 1e-5 --alphas 1 --tok-per-step 320 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-2030"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/dose100_rule_08`.<br>Arguments: `code/arms/wave145_dose.txt:3`. | `sub_source4_ruleA` | `dose100_rule_08` |
| <a id="run-2031"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/dose100_rnd_08`.<br>Arguments: `code/arms/wave145_dose.txt:4`. | `sub_source4_rndA` | `dose100_rnd_08` |

<a id="run-2032"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/genH_v7gm_1`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "mix8_rule_08=model:$NTDIFF_ROOT/runs/consume/mix8_rule_08/ckpt+mix8_rnd_08=model:$NTDIFF_ROOT/runs/consume/mix8_rnd_08/ckpt+mix25_rule_08=model:$NTDIFF_ROOT/runs/consume/mix25_rule_08/ckpt+mix25_rnd_08=model:$NTDIFF_ROOT/runs/consume/mix25_rnd_08/ckpt" --facts facts_ruleH.json --out "$NTDIFF_ROOT/runs/py/genH_v7gm_1"
```

**Repeated command — one run per table row.**

```bash
python -m ntdiff.eval.facts --dirs "$NTDIFF_ROOT/runs/py/${RUN_1}" --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-2033"></a> **rule_eval.py** — writes `$NTDIFF_ROOT/runs/py/rule_eval_v7gm`. | `genH_v7gm_1` | `rule_eval_v7gm` |
| <a id="run-2037"></a> **rule_eval.py** — writes `$NTDIFF_ROOT/runs/py/rule_eval_v7gd`. | `genH_v7gd_1` | `rule_eval_v7gd` |

<a id="run-2034"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_v7gm_rz/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "mix8_rule_08=$NTDIFF_ROOT/runs/consume/mix8_rule_08/ckpt+mix25_rule_08=$NTDIFF_ROOT/runs/consume/mix25_rule_08/ckpt" --facts facts_rule.json --out "$NTDIFF_ROOT/runs/py/efE_v7gm_rz/evals.json"
```

<a id="run-2035"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_v7gm_dz/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "mix8_rnd_08=$NTDIFF_ROOT/runs/consume/mix8_rnd_08/ckpt+mix25_rnd_08=$NTDIFF_ROOT/runs/consume/mix25_rnd_08/ckpt" --facts facts_rnd.json --out "$NTDIFF_ROOT/runs/py/efE_v7gm_dz/evals.json"
```

<a id="run-2036"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/genH_v7gd_1`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "dose30_rule_08=model:$NTDIFF_ROOT/runs/consume/dose30_rule_08/ckpt+dose30_rnd_08=model:$NTDIFF_ROOT/runs/consume/dose30_rnd_08/ckpt+dose100_rule_08=model:$NTDIFF_ROOT/runs/consume/dose100_rule_08/ckpt+dose100_rnd_08=model:$NTDIFF_ROOT/runs/consume/dose100_rnd_08/ckpt" --facts facts_ruleH.json --out "$NTDIFF_ROOT/runs/py/genH_v7gd_1"
```

<a id="run-2038"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_v7gd_rz/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "dose30_rule_08=$NTDIFF_ROOT/runs/consume/dose30_rule_08/ckpt+dose100_rule_08=$NTDIFF_ROOT/runs/consume/dose100_rule_08/ckpt" --facts facts_rule.json --out "$NTDIFF_ROOT/runs/py/efE_v7gd_rz/evals.json"
```

<a id="run-2039"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_v7gd_dz/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "dose30_rnd_08=$NTDIFF_ROOT/runs/consume/dose30_rnd_08/ckpt+dose100_rnd_08=$NTDIFF_ROOT/runs/consume/dose100_rnd_08/ckpt" --facts facts_rnd.json --out "$NTDIFF_ROOT/runs/py/efE_v7gd_dz/evals.json"
```

</details>

<details>
<summary>ops/v7h_cluster.sh — 9 commands</summary>

<a id="run-2040"></a>
**subset_file.py** — writes `$NTDIFF_ROOT/runs/py/anc_loop_stay`.

```bash
python -m ntdiff.file.subset --src "$NTDIFF_ROOT/runs/py/dumpT_loop" --k 0 --sel source --group seq --inplace 1 --out "$NTDIFF_ROOT/runs/py/anc_loop_stay"
```

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base" --steps 300 --tok-per-step 32768 --lr 1e-5 --warmup 10 --ref matched --segment-steps 150 --tail 1 --held-every 0 --files "$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_2}" --alphas 1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1 --out "$NTDIFF_ROOT/runs/consume/${RUN_3}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `RUN_3` |
|---|---|---|---|
| <a id="run-2041"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/mixL30_rule_08`.<br>Arguments: `code/arms/wave146_mixL.txt:1`. | `sub_source4_ruleA` | `anc_loop_stay` | `mixL30_rule_08` |
| <a id="run-2042"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/mixL30_rnd_08`.<br>Arguments: `code/arms/wave146_mixL.txt:2`. | `sub_source4_rndA` | `anc_loop_stay` | `mixL30_rnd_08` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base" --steps 300 --tok-per-step 32768 --lr 1e-5 --warmup 10 --ref matched --segment-steps 150 --tail 1 --held-every 0 --files "$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_2}" --alphas 1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1+1 --out "$NTDIFF_ROOT/runs/consume/${RUN_3}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `RUN_3` |
|---|---|---|---|
| <a id="run-2043"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/mixL100_rule_08`.<br>Arguments: `code/arms/wave146_mixL.txt:3`. | `sub_source4_ruleA` | `anc_loop_stay` | `mixL100_rule_08` |
| <a id="run-2044"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/mixL100_rnd_08`.<br>Arguments: `code/arms/wave146_mixL.txt:4`. | `sub_source4_rndA` | `anc_loop_stay` | `mixL100_rnd_08` |

<a id="run-2045"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/genH_v7hm_1`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "mixL30_rule_08=model:$NTDIFF_ROOT/runs/consume/mixL30_rule_08/ckpt+mixL30_rnd_08=model:$NTDIFF_ROOT/runs/consume/mixL30_rnd_08/ckpt+mixL100_rule_08=model:$NTDIFF_ROOT/runs/consume/mixL100_rule_08/ckpt+mixL100_rnd_08=model:$NTDIFF_ROOT/runs/consume/mixL100_rnd_08/ckpt" --facts facts_ruleH.json --out "$NTDIFF_ROOT/runs/py/genH_v7hm_1"
```

<a id="run-2046"></a>
**rule_eval.py** — writes `$NTDIFF_ROOT/runs/py/rule_eval_v7hm`.

```bash
python -m ntdiff.eval.facts --dirs "$NTDIFF_ROOT/runs/py/genH_v7hm_1" --out "$NTDIFF_ROOT/runs/py/rule_eval_v7hm"
```

<a id="run-2047"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_v7hm_rz/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "mixL30_rule_08=$NTDIFF_ROOT/runs/consume/mixL30_rule_08/ckpt+mixL100_rule_08=$NTDIFF_ROOT/runs/consume/mixL100_rule_08/ckpt" --facts facts_rule.json --out "$NTDIFF_ROOT/runs/py/efE_v7hm_rz/evals.json"
```

<a id="run-2048"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_v7hm_dz/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "mixL30_rnd_08=$NTDIFF_ROOT/runs/consume/mixL30_rnd_08/ckpt+mixL100_rnd_08=$NTDIFF_ROOT/runs/consume/mixL100_rnd_08/ckpt" --facts facts_rnd.json --out "$NTDIFF_ROOT/runs/py/efE_v7hm_dz/evals.json"
```

</details>

<details>
<summary>ops/v7i_cluster.sh — 7 commands</summary>

<a id="run-2049"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/genI_t4_t4_rule_9b`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "t4_rule_9b=model:$NTDIFF_ROOT/runs/consume/t4_rule_9b/ckpt" --facts facts_ruleIH.json --out "$NTDIFF_ROOT/runs/py/genI_t4_t4_rule_9b"
```

<a id="run-2050"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/genI_t4_t4_rnd_9b`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "t4_rnd_9b=model:$NTDIFF_ROOT/runs/consume/t4_rnd_9b/ckpt" --facts facts_ruleIH.json --out "$NTDIFF_ROOT/runs/py/genI_t4_t4_rnd_9b"
```

<a id="run-2051"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/genI_t4_t4_rule_27b`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "t4_rule_27b=model:$NTDIFF_ROOT/runs/consume/t4_rule_27b/ckpt" --facts facts_ruleIH.json --out "$NTDIFF_ROOT/runs/py/genI_t4_t4_rule_27b"
```

<a id="run-2052"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/genI_t4_t4_rnd_27b`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "t4_rnd_27b=model:$NTDIFF_ROOT/runs/consume/t4_rnd_27b/ckpt" --facts facts_ruleIH.json --out "$NTDIFF_ROOT/runs/py/genI_t4_t4_rnd_27b"
```

<a id="run-2053"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/genI_t4_xf`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "t4o_rule=model:$NTDIFF_ROOT/runs/consume/t4o_rule/ckpt+t4o_rnd=model:$NTDIFF_ROOT/runs/consume/t4o_rnd/ckpt+t4s_rule=model:$NTDIFF_ROOT/runs/consume/t4s_rule/ckpt+t4s_rnd=model:$NTDIFF_ROOT/runs/consume/t4s_rnd/ckpt+t4_rule_2b=model:$NTDIFF_ROOT/runs/consume/t4_rule_2b/ckpt+t4_rnd_2b=model:$NTDIFF_ROOT/runs/consume/t4_rnd_2b/ckpt" --facts facts_ruleIH.json --out "$NTDIFF_ROOT/runs/py/genI_t4_xf"
```

<a id="run-2054"></a>
**incontext_eval.py** — writes `$NTDIFF_ROOT/runs/py/incontext_eval_t4`.

```bash
python "$EXPERIMENTS/facts/incontext_eval.py" --dirs "$NTDIFF_ROOT/runs/py/genI_t4_t4_rule_9b+$NTDIFF_ROOT/runs/py/genI_t4_t4_rnd_9b+$NTDIFF_ROOT/runs/py/genI_t4_t4_rule_27b+$NTDIFF_ROOT/runs/py/genI_t4_t4_rnd_27b+$NTDIFF_ROOT/runs/py/genI_t4_xf" --out "$NTDIFF_ROOT/runs/py/incontext_eval_t4"
```

<a id="run-2055"></a>
**analysis_v7_summary.py** — writes `$NTDIFF_ROOT/runs/py/summary_v7c`.

```bash
# Input selection from trial/ops/v7i_cluster.sh.
RE=""
for t in xf_olmo1b xf_smol17 cf2 tvf xc xc1 rt_ xfb v7a v7abl v7ablo v7abkq v7abko v7e4a v7e4b2 v7e4b8 v7sftx2 v7sftx8 v7e2a v7e2b v7e2c v7e2d v7dq v7d2 v7d9 v7d27 v7do v7ds v7dj v7gm v7gd v7hm; do
  for d in "$NTDIFF_ROOT/runs/py/rule_eval_$t"*; do
    if [ -f "$d/rule_eval.json" ]; then
      case "+$RE+" in *"+$d+"*) ;; *) RE="$RE+$d" ;; esac
    fi
  done
done
for t in rule_eval rule_evalbig rule_evalbig2; do
  d="$NTDIFF_ROOT/runs/py/$t"
  if [ -f "$d/rule_eval.json" ]; then RE="$RE+$d"; fi
done
EV=""
for d in "$NTDIFF_ROOT"/runs/py/efE_*/; do
  d=${d%/}
  if [ ! -f "$d/evals.json" ]; then continue; fi
  case "$d" in *efE_v7*|*efE_xf_*|*efE_xc*|*efE_cf2*|*efE_rt*|*efE_xfb*) EV="$EV+$d" ;; esac
done
FL=""
for f in abz_raw_ruleA abm_raw_ruleA abz_tvfd_ruleA abm_tvfd_ruleA aboz_raw_ruleA abom_raw_ruleA abk_raw_ruleA abk_tvfd_ruleA abok_raw_ruleA sub_source1_ruleA sub_source4_ruleA sub_source16_ruleA sub_source64_ruleA sub_random4_ruleA sub_interior4_ruleA sub_source4_rndA akk4_ruleA xo4_ruleA xs4_ruleA inp_source4_ruleA inp_source64_ruleA lin_source16 lin_source64 lin_source256 lin_random256 anc_loop_stay; do
  d="$NTDIFF_ROOT/runs/py/$f"
  if [ -f "$d/meta.json" ]; then FL="$FL+$d"; fi
done
python "$EXPERIMENTS/fact_analysis/analysis_v7_summary.py" --rule-evals "${RE#+}" --evals "${EV#+}" --files "${FL#+}" --out "$NTDIFF_ROOT/runs/py/summary_v7c"
```

</details>

<details>
<summary>ops/v7j_summary.sh — 1 commands</summary>

<a id="run-2089"></a>
**analysis_v7_summary.py** — writes `$NTDIFF_ROOT/runs/py/summary_v7d`.

```bash
# Input selection from trial/ops/v7j_summary.sh.
RE=""
for t in xf_olmo1b xf_smol17 cf2 tvf xc xc1 rt_ xfb v7a v7abl v7ablo v7abkq v7abko v7e4a v7e4b2 v7e4b8 v7sftx2 v7sftx8 v7e2a v7e2b v7e2c v7e2d v7dq v7d2 v7d9 v7d27 v7do v7ds v7dj v7gm v7gd v7hm; do
  for d in "$NTDIFF_ROOT/runs/py/rule_eval_$t"*; do
    if [ -f "$d/rule_eval.json" ]; then
      case "+$RE+" in *"+$d+"*) ;; *) RE="$RE+$d" ;; esac
    fi
  done
done
for t in rule_eval rule_evalbig rule_evalbig2; do
  d="$NTDIFF_ROOT/runs/py/$t"
  if [ -f "$d/rule_eval.json" ]; then RE="$RE+$d"; fi
done
EV=""
for d in "$NTDIFF_ROOT"/runs/py/efE_*/; do
  d=${d%/}
  if [ ! -f "$d/evals.json" ]; then continue; fi
  case "$d" in *efE_v7*|*efE_xf_*|*efE_xc*|*efE_cf2*|*efE_rt*|*efE_xfb*) EV="$EV+$d" ;; esac
done
FL=""
for f in abz_raw_ruleA abm_raw_ruleA abz_tvfd_ruleA abm_tvfd_ruleA aboz_raw_ruleA abom_raw_ruleA abk_raw_ruleA abk_tvfd_ruleA abok_raw_ruleA sub_source1_ruleA sub_source4_ruleA sub_source16_ruleA sub_source64_ruleA sub_random4_ruleA sub_interior4_ruleA sub_source4_rndA akk4_ruleA xo4_ruleA xs4_ruleA inp_source4_ruleA inp_source64_ruleA lin_source16 lin_source64 lin_source256 lin_random256 anc_loop_stay; do
  d="$NTDIFF_ROOT/runs/py/$f"
  if [ -f "$d/meta.json" ]; then FL="$FL+$d"; fi
done
python "$EXPERIMENTS/fact_analysis/analysis_v7_summary.py" --rule-evals "${RE#+}" --evals "${EV#+}" --files "${FL#+}" --out "$NTDIFF_ROOT/runs/py/summary_v7d"
```

</details>

<details>
<summary>ops/v7p_summary.sh — 1 commands</summary>

<a id="run-2090"></a>
**analysis_v7_summary.py** — writes `$NTDIFF_ROOT/runs/py/summary_v7e`.

```bash
# Input selection from trial/ops/v7p_summary.sh.
RE=""
for t in xf_olmo1b xf_smol17 cf2 tvf xc xc1 rt_ xfb v7a v7abl v7ablo v7abkq v7abko v7e4a v7e4b2 v7e4b8 v7sftx2 v7sftx8 v7e2a v7e2b v7e2c v7e2d v7dq v7d2 v7d9 v7d27 v7do v7ds v7dj v7gm v7gd v7hm v7km v7o9 v7o27; do
  for d in "$NTDIFF_ROOT/runs/py/rule_eval_$t"*; do
    if [ -f "$d/rule_eval.json" ]; then
      case "+$RE+" in *"+$d+"*) ;; *) RE="$RE+$d" ;; esac
    fi
  done
done
for t in rule_eval rule_evalbig rule_evalbig2; do
  d="$NTDIFF_ROOT/runs/py/$t"
  if [ -f "$d/rule_eval.json" ]; then RE="$RE+$d"; fi
done
EV=""
for d in "$NTDIFF_ROOT"/runs/py/efE_*/; do
  d=${d%/}
  if [ ! -f "$d/evals.json" ]; then continue; fi
  case "$d" in *efE_v7*|*efE_xf_*|*efE_xc*|*efE_cf2*|*efE_rt*|*efE_xfb*) EV="$EV+$d" ;; esac
done
FL=""
for f in abz_raw_ruleA abm_raw_ruleA abz_tvfd_ruleA abm_tvfd_ruleA aboz_raw_ruleA abom_raw_ruleA abk_raw_ruleA abk_tvfd_ruleA abok_raw_ruleA sub_source1_ruleA sub_source4_ruleA sub_source16_ruleA sub_source64_ruleA sub_random4_ruleA sub_interior4_ruleA sub_source4_rndA akk4_ruleA xo4_ruleA xs4_ruleA inp_source4_ruleA inp_source64_ruleA lin_source16 lin_source64 lin_source256 lin_random256 anc_loop_stay; do
  d="$NTDIFF_ROOT/runs/py/$f"
  if [ -f "$d/meta.json" ]; then FL="$FL+$d"; fi
done
python "$EXPERIMENTS/fact_analysis/analysis_v7_summary.py" --rule-evals "${RE#+}" --evals "${EV#+}" --files "${FL#+}" --out "$NTDIFF_ROOT/runs/py/summary_v7e"
```

</details>

