<a id="carriers"></a>
# Carrier texts

How a next-token diff works: random and edit-selected text; fact carrier factorial. Waves: initial carrier construction, carrierfac, carrierfac2; C55 prerequisite. Notebook lines (internal identifiers): 27–53, 477–545, 582–590, 733–775, 3903–3924, 6697, 7037. GPU for generation/scoring; Dolly, CounterFact and Wikitext local data; selection/filtering CPU.

[Study index and environment](../README.md)

Each entry names its original job; an `arms` line names the exact argument file and line when applicable. Job provenance names are paths relative to the private research trial, retained as identifiers; they are not dependencies on that private checkout. Commands below refer only to the public code and the local artifact layout. Outputs shown are the run's output root or principal result; additional side effects such as fact lists and model directories are listed in the module docstrings.

For grouped commands, substitute each `${RUN_n}` / `${SEED_n}` with the literal value in one table row before running. Each row is one original command; outputs and arms provenance remain beside it. Other shell variables retain their usual meaning. Commands with other argument differences stay separate.

<details>
<summary>ops/carrierfac_chain.sh — 20 commands</summary>

<a id="run-1558"></a>
**make_noban.py** — writes `$NTDIFF_ROOT/runs/py/cf_noban`.

```bash
python "$EXPERIMENTS/carriers/make_noban.py" --out "$NTDIFF_ROOT/runs/py/cf_noban"
```

<a id="run-1559"></a>
**gen_carrier.py** — writes `$NTDIFF_ROOT/runs/gen/s2ruleNB/gen.jsonl and shard gen_stats.json`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python "$EXPERIMENTS/carriers/gen_carrier.py" --ckpt "$NTDIFF_ROOT/models/base" --prompts "$NTDIFF_ROOT/data/s2ruleNB_train.jsonl" --carrier subj --out "$NTDIFF_ROOT/runs/gen/s2ruleNB/s${shard}" --shard "${shard}/8" --n 40
done
cat "$NTDIFF_ROOT/runs/gen/s2ruleNB"/s?/gen.jsonl > "$NTDIFF_ROOT/runs/gen/s2ruleNB/gen.jsonl"
```

<a id="run-1560"></a>
**cut_gen.py** — writes `$NTDIFF_ROOT/runs/py/cf_tn`.

```bash
python "$EXPERIMENTS/carriers/cut_gen.py" --src "$NTDIFF_ROOT/runs/gen/s2ruleNB/gen.jsonl" --positions 835560 --out "$NTDIFF_ROOT/runs/py/cf_tn"
```

<a id="run-1561"></a>
**filter_ban.py** — writes `$NTDIFF_ROOT/runs/py/cf_rb`.

```bash
python "$EXPERIMENTS/carriers/filter_ban.py" --src "$NTDIFF_ROOT/runs/py/rlb_raw/gen.jsonl" --roots "$NTDIFF_ROOT/runs/py/rl_roots/roots_raw.jsonl" --positions 835560 --out "$NTDIFF_ROOT/runs/py/cf_rb"
```

<a id="run-1562"></a>
**dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/cfd_tn_ruleA`.

```bash
python -m ntdiff.file.write --edit memit_rule_A --data "$NTDIFF_ROOT/runs/py/cf_tn/gen.jsonl" --carrier s2ruleNB --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/cfd_tn_ruleA"
```

<a id="run-1563"></a>
**dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/cfd_rb_ruleA`.

```bash
python -m ntdiff.file.write --edit memit_rule_A --data "$NTDIFF_ROOT/runs/py/cf_rb/gen.jsonl" --carrier s2rule --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/cfd_rb_ruleA"
```

<a id="run-1564"></a>
**dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/cfd_tn_rndA`.

```bash
python -m ntdiff.file.write --edit memit_rnd_A --data "$NTDIFF_ROOT/runs/py/cf_tn/gen.jsonl" --carrier s2ruleNB --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/cfd_tn_rndA"
```

<a id="run-1565"></a>
**dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/cfd_rb_rndA`.

```bash
python -m ntdiff.file.write --edit memit_rnd_A --data "$NTDIFF_ROOT/runs/py/cf_rb/gen.jsonl" --carrier s2rule --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/cfd_rb_rndA"
```

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base" --steps 300 --tok-per-step 32768 --lr 1e-5 --warmup 10 --ref matched --tail 1 --segment-steps 150 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 1 --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1566"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/cf_tb_rule_A`.<br>Arguments: `code/arms/wave130_cf.txt:1`. | `rld_half_ruleA` | `cf_tb_rule_A` |
| <a id="run-1567"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/cf_tn_rule_A`.<br>Arguments: `code/arms/wave130_cf.txt:2`. | `cfd_tn_ruleA` | `cf_tn_rule_A` |
| <a id="run-1568"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/cf_rb_rule_A`.<br>Arguments: `code/arms/wave130_cf.txt:3`. | `cfd_rb_ruleA` | `cf_rb_rule_A` |
| <a id="run-1569"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/cf_rn_rule_A`.<br>Arguments: `code/arms/wave130_cf.txt:4`. | `rld_raw_ruleA` | `cf_rn_rule_A` |
| <a id="run-1570"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/cf_tb_rnd_A`.<br>Arguments: `code/arms/wave130_cf.txt:5`. | `rld_half_rndA` | `cf_tb_rnd_A` |
| <a id="run-1571"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/cf_tn_rnd_A`.<br>Arguments: `code/arms/wave130_cf.txt:6`. | `cfd_tn_rndA` | `cf_tn_rnd_A` |
| <a id="run-1572"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/cf_rb_rnd_A`.<br>Arguments: `code/arms/wave130_cf.txt:7`. | `cfd_rb_rndA` | `cf_rb_rnd_A` |
| <a id="run-1573"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/cf_rn_rnd_A`.<br>Arguments: `code/arms/wave130_cf.txt:8`. | `rld_raw_rndA` | `cf_rn_rnd_A` |

<a id="run-1574"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/genH_cf`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "cf_tb_rule_A=model:$NTDIFF_ROOT/runs/consume/cf_tb_rule_A/ckpt+cf_tb_rnd_A=model:$NTDIFF_ROOT/runs/consume/cf_tb_rnd_A/ckpt+cf_tn_rule_A=model:$NTDIFF_ROOT/runs/consume/cf_tn_rule_A/ckpt+cf_tn_rnd_A=model:$NTDIFF_ROOT/runs/consume/cf_tn_rnd_A/ckpt+cf_rb_rule_A=model:$NTDIFF_ROOT/runs/consume/cf_rb_rule_A/ckpt+cf_rb_rnd_A=model:$NTDIFF_ROOT/runs/consume/cf_rb_rnd_A/ckpt+cf_rn_rule_A=model:$NTDIFF_ROOT/runs/consume/cf_rn_rule_A/ckpt+cf_rn_rnd_A=model:$NTDIFF_ROOT/runs/consume/cf_rn_rnd_A/ckpt" --facts facts_ruleH.json --out "$NTDIFF_ROOT/runs/py/genH_cf"
```

<a id="run-1575"></a>
**rule_eval.py** — writes `$NTDIFF_ROOT/runs/py/rule_eval_cf`.

```bash
python -m ntdiff.eval.facts --dirs "$NTDIFF_ROOT/runs/py/genH_cf" --out "$NTDIFF_ROOT/runs/py/rule_eval_cf"
```

<a id="run-1576"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_cf_rule/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "cf_tb_rule_A=$NTDIFF_ROOT/runs/consume/cf_tb_rule_A/ckpt+cf_tn_rule_A=$NTDIFF_ROOT/runs/consume/cf_tn_rule_A/ckpt+cf_rb_rule_A=$NTDIFF_ROOT/runs/consume/cf_rb_rule_A/ckpt+cf_rn_rule_A=$NTDIFF_ROOT/runs/consume/cf_rn_rule_A/ckpt" --facts facts_rule.json --out "$NTDIFF_ROOT/runs/py/efE_cf_rule/evals.json"
```

<a id="run-1577"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_cf_rnd/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "cf_tb_rnd_A=$NTDIFF_ROOT/runs/consume/cf_tb_rnd_A/ckpt+cf_tn_rnd_A=$NTDIFF_ROOT/runs/consume/cf_tn_rnd_A/ckpt+cf_rb_rnd_A=$NTDIFF_ROOT/runs/consume/cf_rb_rnd_A/ckpt+cf_rn_rnd_A=$NTDIFF_ROOT/runs/consume/cf_rn_rnd_A/ckpt" --facts facts_rnd.json --out "$NTDIFF_ROOT/runs/py/efE_cf_rnd/evals.json"
```

</details>

<details>
<summary>ops/carrierfac2_chain.sh — 14 commands</summary>

<a id="run-1578"></a>
**filter_ban.py** — writes `$NTDIFF_ROOT/runs/py/cf_rb770`.

```bash
python "$EXPERIMENTS/carriers/filter_ban.py" --src "$NTDIFF_ROOT/runs/py/rlb_raw/gen.jsonl" --roots "$NTDIFF_ROOT/runs/py/rl_roots/roots_raw.jsonl" --positions 770000 --out "$NTDIFF_ROOT/runs/py/cf_rb770"
```

<a id="run-1579"></a>
**cut_gen.py** — writes `$NTDIFF_ROOT/runs/py/cf_tb770`.

```bash
python "$EXPERIMENTS/carriers/cut_gen.py" --src "$NTDIFF_ROOT/runs/py/rl_half/gen.jsonl" --positions 770000 --out "$NTDIFF_ROOT/runs/py/cf_tb770"
```

**Repeated command — one run per table row.**

```bash
python -m ntdiff.file.write --edit memit_rule_A --data "$NTDIFF_ROOT/runs/py/${RUN_1}/gen.jsonl" --carrier s2rule --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1580"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/cfd_rb770_ruleA`. | `cf_rb770` | `cfd_rb770_ruleA` |
| <a id="run-1581"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/cfd_tb770_ruleA`. | `cf_tb770` | `cfd_tb770_ruleA` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.file.write --edit memit_rnd_A --data "$NTDIFF_ROOT/runs/py/${RUN_1}/gen.jsonl" --carrier s2rule --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1582"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/cfd_rb770_rndA`. | `cf_rb770` | `cfd_rb770_rndA` |
| <a id="run-1583"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/cfd_tb770_rndA`. | `cf_tb770` | `cfd_tb770_rndA` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base" --steps 300 --tok-per-step 32768 --lr 1e-5 --warmup 10 --ref matched --tail 1 --segment-steps 150 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 1 --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1584"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/cf_tb770_rule_A`.<br>Arguments: `code/arms/wave130b_cf.txt:1`. | `cfd_tb770_ruleA` | `cf_tb770_rule_A` |
| <a id="run-1585"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/cf_rb770_rule_A`.<br>Arguments: `code/arms/wave130b_cf.txt:2`. | `cfd_rb770_ruleA` | `cf_rb770_rule_A` |
| <a id="run-1586"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/cf_tb770_rnd_A`.<br>Arguments: `code/arms/wave130b_cf.txt:3`. | `cfd_tb770_rndA` | `cf_tb770_rnd_A` |
| <a id="run-1587"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/cf_rb770_rnd_A`.<br>Arguments: `code/arms/wave130b_cf.txt:4`. | `cfd_rb770_rndA` | `cf_rb770_rnd_A` |

<a id="run-1588"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/genH_cf2`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "cf_tb_rule_A=model:$NTDIFF_ROOT/runs/consume/cf_tb_rule_A/ckpt+cf_tb_rnd_A=model:$NTDIFF_ROOT/runs/consume/cf_tb_rnd_A/ckpt+cf_tn_rule_A=model:$NTDIFF_ROOT/runs/consume/cf_tn_rule_A/ckpt+cf_tn_rnd_A=model:$NTDIFF_ROOT/runs/consume/cf_tn_rnd_A/ckpt+cf_rn_rule_A=model:$NTDIFF_ROOT/runs/consume/cf_rn_rule_A/ckpt+cf_rn_rnd_A=model:$NTDIFF_ROOT/runs/consume/cf_rn_rnd_A/ckpt+cf_tb770_rule_A=model:$NTDIFF_ROOT/runs/consume/cf_tb770_rule_A/ckpt+cf_tb770_rnd_A=model:$NTDIFF_ROOT/runs/consume/cf_tb770_rnd_A/ckpt+cf_rb770_rule_A=model:$NTDIFF_ROOT/runs/consume/cf_rb770_rule_A/ckpt+cf_rb770_rnd_A=model:$NTDIFF_ROOT/runs/consume/cf_rb770_rnd_A/ckpt" --facts facts_ruleH.json --out "$NTDIFF_ROOT/runs/py/genH_cf2"
```

<a id="run-1589"></a>
**rule_eval.py** — writes `$NTDIFF_ROOT/runs/py/rule_eval_cf2`.

```bash
python -m ntdiff.eval.facts --dirs "$NTDIFF_ROOT/runs/py/genH_cf2" --out "$NTDIFF_ROOT/runs/py/rule_eval_cf2"
```

<a id="run-1590"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_cf2_rule/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "cf_tb_rule_A=$NTDIFF_ROOT/runs/consume/cf_tb_rule_A/ckpt+cf_tn_rule_A=$NTDIFF_ROOT/runs/consume/cf_tn_rule_A/ckpt+cf_rn_rule_A=$NTDIFF_ROOT/runs/consume/cf_rn_rule_A/ckpt+cf_tb770_rule_A=$NTDIFF_ROOT/runs/consume/cf_tb770_rule_A/ckpt+cf_rb770_rule_A=$NTDIFF_ROOT/runs/consume/cf_rb770_rule_A/ckpt" --facts facts_rule.json --out "$NTDIFF_ROOT/runs/py/efE_cf2_rule/evals.json"
```

<a id="run-1591"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_cf2_rnd/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "cf_tb_rnd_A=$NTDIFF_ROOT/runs/consume/cf_tb_rnd_A/ckpt+cf_tn_rnd_A=$NTDIFF_ROOT/runs/consume/cf_tn_rnd_A/ckpt+cf_rn_rnd_A=$NTDIFF_ROOT/runs/consume/cf_rn_rnd_A/ckpt+cf_tb770_rnd_A=$NTDIFF_ROOT/runs/consume/cf_tb770_rnd_A/ckpt+cf_rb770_rnd_A=$NTDIFF_ROOT/runs/consume/cf_rb770_rnd_A/ckpt" --facts facts_rnd.json --out "$NTDIFF_ROOT/runs/py/efE_cf2_rnd/evals.json"
```

</details>

