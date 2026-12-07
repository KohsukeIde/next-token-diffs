<a id="reading"></a>
# Reading the file

Answer-entry necessity/sufficiency, strict text, hard draws and filtered SFT. Waves: E3/E4, ver6 review wave B. LEDGER: 3972–4011, 4095–4320. Ablation/audit CPU with tokenizer; training and forced readouts GPU.

[Study index and environment](../README.md)

Each entry names its original job; an `arms` line names the exact argument file and line when applicable. Job provenance names are paths relative to the private research trial, retained as identifiers; they are not dependencies on that private checkout. Commands below refer only to the public code and the local artifact layout. Outputs shown are the run's output root or principal result; additional side effects such as fact lists and model directories are listed in the module docstrings.

For grouped commands, substitute each `${RUN_n}` / `${SEED_n}` with the literal value in one table row before running. Each row is one original command; outputs and arms provenance remain beside it. Other shell variables retain their usual meaning. Commands with other argument differences stay separate.

<details>
<summary>ops/v7b_chain.sh — 124 commands</summary>

**Repeated command — one run per table row.**

```bash
python "$EXPERIMENTS/reading/ablate_targets.py" --src "$NTDIFF_ROOT/runs/py/${RUN_1}" --tok "$NTDIFF_ROOT/models/base" --mode zero --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1625"></a> **ablate_targets.py** — writes `$NTDIFF_ROOT/runs/py/abz_raw_ruleA`. | `rld_raw_ruleA` | `abz_raw_ruleA` |
| <a id="run-1626"></a> **ablate_targets.py** — writes `$NTDIFF_ROOT/runs/py/abz_tvfd_ruleA`. | `tvfd_ruleA` | `abz_tvfd_ruleA` |
| <a id="run-1631"></a> **ablate_targets.py** — writes `$NTDIFF_ROOT/runs/py/abz_raw_rndA`. | `rld_raw_rndA` | `abz_raw_rndA` |
| <a id="run-1632"></a> **ablate_targets.py** — writes `$NTDIFF_ROOT/runs/py/abz_tvfd_rndA`. | `tvfd_rndA` | `abz_tvfd_rndA` |

**Repeated command — one run per table row.**

```bash
python "$EXPERIMENTS/reading/ablate_targets.py" --src "$NTDIFF_ROOT/runs/py/${RUN_1}" --tok "$NTDIFF_ROOT/models/olmo1b" --mode zero --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1627"></a> **ablate_targets.py** — writes `$NTDIFF_ROOT/runs/py/aboz_raw_ruleA`. | `xf_olmo1b_raw_ruleA` | `aboz_raw_ruleA` |
| <a id="run-1633"></a> **ablate_targets.py** — writes `$NTDIFF_ROOT/runs/py/aboz_raw_rndA`. | `xf_olmo1b_raw_rndA` | `aboz_raw_rndA` |

**Repeated command — one run per table row.**

```bash
python "$EXPERIMENTS/reading/ablate_targets.py" --src "$NTDIFF_ROOT/runs/py/${RUN_1}" --tok "$NTDIFF_ROOT/models/base" --mode matched --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1628"></a> **ablate_targets.py** — writes `$NTDIFF_ROOT/runs/py/abm_raw_ruleA`. | `rld_raw_ruleA` | `abm_raw_ruleA` |
| <a id="run-1629"></a> **ablate_targets.py** — writes `$NTDIFF_ROOT/runs/py/abm_tvfd_ruleA`. | `tvfd_ruleA` | `abm_tvfd_ruleA` |
| <a id="run-1634"></a> **ablate_targets.py** — writes `$NTDIFF_ROOT/runs/py/abm_raw_rndA`. | `rld_raw_rndA` | `abm_raw_rndA` |
| <a id="run-1635"></a> **ablate_targets.py** — writes `$NTDIFF_ROOT/runs/py/abm_tvfd_rndA`. | `tvfd_rndA` | `abm_tvfd_rndA` |

**Repeated command — one run per table row.**

```bash
python "$EXPERIMENTS/reading/ablate_targets.py" --src "$NTDIFF_ROOT/runs/py/${RUN_1}" --tok "$NTDIFF_ROOT/models/olmo1b" --mode matched --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1630"></a> **ablate_targets.py** — writes `$NTDIFF_ROOT/runs/py/abom_raw_ruleA`. | `xf_olmo1b_raw_ruleA` | `abom_raw_ruleA` |
| <a id="run-1636"></a> **ablate_targets.py** — writes `$NTDIFF_ROOT/runs/py/abom_raw_rndA`. | `xf_olmo1b_raw_rndA` | `abom_raw_rndA` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base" --steps 300 --tok-per-step 32768 --lr 1e-5 --warmup 10 --ref matched --segment-steps 150 --tail 1 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 1 --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1637"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/abz_raw_rule_08`.<br>Arguments: `code/arms/wave138_abl.txt:1`. | `abz_raw_ruleA` | `abz_raw_rule_08` |
| <a id="run-1638"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/abz_raw_rnd_08`.<br>Arguments: `code/arms/wave138_abl.txt:2`. | `abz_raw_rndA` | `abz_raw_rnd_08` |
| <a id="run-1639"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/abz_tvfd_rule_08`.<br>Arguments: `code/arms/wave138_abl.txt:3`. | `abz_tvfd_ruleA` | `abz_tvfd_rule_08` |
| <a id="run-1640"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/abz_tvfd_rnd_08`.<br>Arguments: `code/arms/wave138_abl.txt:4`. | `abz_tvfd_rndA` | `abz_tvfd_rnd_08` |
| <a id="run-1641"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/abm_raw_rule_08`.<br>Arguments: `code/arms/wave138_abl.txt:5`. | `abm_raw_ruleA` | `abm_raw_rule_08` |
| <a id="run-1642"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/abm_raw_rnd_08`.<br>Arguments: `code/arms/wave138_abl.txt:6`. | `abm_raw_rndA` | `abm_raw_rnd_08` |
| <a id="run-1643"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/abm_tvfd_rule_08`.<br>Arguments: `code/arms/wave138_abl.txt:7`. | `abm_tvfd_ruleA` | `abm_tvfd_rule_08` |
| <a id="run-1644"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/abm_tvfd_rnd_08`.<br>Arguments: `code/arms/wave138_abl.txt:8`. | `abm_tvfd_rndA` | `abm_tvfd_rnd_08` |
| <a id="run-1662"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/tvfe_soft_rule_08`.<br>Arguments: `code/arms/wave139_e4a.txt:3`. | `tvfe_ruleA` | `tvfe_soft_rule_08` |
| <a id="run-1666"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/tvfe_soft_rnd_08`.<br>Arguments: `code/arms/wave139_e4a.txt:7`. | `tvfe_rndA` | `tvfe_soft_rnd_08` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/olmo1b" --steps 300 --tok-per-step 32768 --lr 1e-5 --warmup 10 --mb-tok 8192 --ref matched --tail 1 --segment-steps 150 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 1 --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1645"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/aboz_raw_rule`.<br>Arguments: `code/arms/wave138_ablo.txt:1`. | `aboz_raw_ruleA` | `aboz_raw_rule` |
| <a id="run-1646"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/aboz_raw_rnd`.<br>Arguments: `code/arms/wave138_ablo.txt:2`. | `aboz_raw_rndA` | `aboz_raw_rnd` |
| <a id="run-1647"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/abom_raw_rule`.<br>Arguments: `code/arms/wave138_ablo.txt:3`. | `abom_raw_ruleA` | `abom_raw_rule` |
| <a id="run-1648"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/abom_raw_rnd`.<br>Arguments: `code/arms/wave138_ablo.txt:4`. | `abom_raw_rndA` | `abom_raw_rnd` |

<a id="run-1649"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/genH_v7abl_1`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "abz_raw_rule_08=model:$NTDIFF_ROOT/runs/consume/abz_raw_rule_08/ckpt+abz_raw_rnd_08=model:$NTDIFF_ROOT/runs/consume/abz_raw_rnd_08/ckpt+abz_tvfd_rule_08=model:$NTDIFF_ROOT/runs/consume/abz_tvfd_rule_08/ckpt+abz_tvfd_rnd_08=model:$NTDIFF_ROOT/runs/consume/abz_tvfd_rnd_08/ckpt+abm_raw_rule_08=model:$NTDIFF_ROOT/runs/consume/abm_raw_rule_08/ckpt+abm_raw_rnd_08=model:$NTDIFF_ROOT/runs/consume/abm_raw_rnd_08/ckpt" --facts facts_ruleH.json --out "$NTDIFF_ROOT/runs/py/genH_v7abl_1"
```

<a id="run-1650"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/genH_v7abl_2`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "abm_tvfd_rule_08=model:$NTDIFF_ROOT/runs/consume/abm_tvfd_rule_08/ckpt+abm_tvfd_rnd_08=model:$NTDIFF_ROOT/runs/consume/abm_tvfd_rnd_08/ckpt" --facts facts_ruleH.json --out "$NTDIFF_ROOT/runs/py/genH_v7abl_2"
```

**Repeated command — one run per table row.**

```bash
python -m ntdiff.eval.facts --dirs "$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_2}" --out "$NTDIFF_ROOT/runs/py/${RUN_3}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `RUN_3` |
|---|---|---|---|
| <a id="run-1651"></a> **rule_eval.py** — writes `$NTDIFF_ROOT/runs/py/rule_eval_v7abl`. | `genH_v7abl_1` | `genH_v7abl_2` | `rule_eval_v7abl` |
| <a id="run-1679"></a> **rule_eval.py** — writes `$NTDIFF_ROOT/runs/py/rule_eval_v7e4a`. | `genH_v7e4a_1` | `genH_v7e4a_2` | `rule_eval_v7e4a` |
| <a id="run-1682"></a> **rule_eval.py** — writes `$NTDIFF_ROOT/runs/py/rule_eval_v7e4b2`. | `genH_v7e4b2_1` | `genH_v7e4b2_0` | `rule_eval_v7e4b2` |
| <a id="run-1683"></a> **rule_eval.py** — writes `$NTDIFF_ROOT/runs/py/rule_eval_v7e4b8`. | `genH_v7e4b8_1` | `genH_v7e4b8_0` | `rule_eval_v7e4b8` |
| <a id="run-1684"></a> **rule_eval.py** — writes `$NTDIFF_ROOT/runs/py/rule_eval_v7sftx2`. | `genH_v7sftx2_1` | `genH_v7sftx2_0` | `rule_eval_v7sftx2` |
| <a id="run-1685"></a> **rule_eval.py** — writes `$NTDIFF_ROOT/runs/py/rule_eval_v7sftx8`. | `genH_v7sftx8_1` | `genH_v7sftx8_0` | `rule_eval_v7sftx8` |
| <a id="run-1716"></a> **rule_eval.py** — writes `$NTDIFF_ROOT/runs/py/rule_eval_v7e2a`. | `genH_v7e2a_1` | `genH_v7e2a_2` | `rule_eval_v7e2a` |

<a id="run-1652"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_v7abl_r1/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "abz_raw_rule_08=$NTDIFF_ROOT/runs/consume/abz_raw_rule_08/ckpt+abz_tvfd_rule_08=$NTDIFF_ROOT/runs/consume/abz_tvfd_rule_08/ckpt+abm_raw_rule_08=$NTDIFF_ROOT/runs/consume/abm_raw_rule_08/ckpt+abm_tvfd_rule_08=$NTDIFF_ROOT/runs/consume/abm_tvfd_rule_08/ckpt" --facts facts_rule.json --out "$NTDIFF_ROOT/runs/py/efE_v7abl_r1/evals.json"
```

<a id="run-1653"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_v7abl_d2/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "abz_raw_rnd_08=$NTDIFF_ROOT/runs/consume/abz_raw_rnd_08/ckpt+abz_tvfd_rnd_08=$NTDIFF_ROOT/runs/consume/abz_tvfd_rnd_08/ckpt+abm_raw_rnd_08=$NTDIFF_ROOT/runs/consume/abm_raw_rnd_08/ckpt+abm_tvfd_rnd_08=$NTDIFF_ROOT/runs/consume/abm_tvfd_rnd_08/ckpt" --facts facts_rnd.json --out "$NTDIFF_ROOT/runs/py/efE_v7abl_d2/evals.json"
```

<a id="run-1654"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/genH_v7ablo_1`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "aboz_raw_rule=model:$NTDIFF_ROOT/runs/consume/aboz_raw_rule/ckpt+aboz_raw_rnd=model:$NTDIFF_ROOT/runs/consume/aboz_raw_rnd/ckpt+abom_raw_rule=model:$NTDIFF_ROOT/runs/consume/abom_raw_rule/ckpt+abom_raw_rnd=model:$NTDIFF_ROOT/runs/consume/abom_raw_rnd/ckpt" --facts facts_ruleH.json --out "$NTDIFF_ROOT/runs/py/genH_v7ablo_1"
```

**Repeated command — one run per table row.**

```bash
python -m ntdiff.eval.facts --dirs "$NTDIFF_ROOT/runs/py/${RUN_1}" --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1655"></a> **rule_eval.py** — writes `$NTDIFF_ROOT/runs/py/rule_eval_v7ablo`. | `genH_v7ablo_1` | `rule_eval_v7ablo` |
| <a id="run-1726"></a> **rule_eval.py** — writes `$NTDIFF_ROOT/runs/py/rule_eval_v7e2b`. | `genH_v7e2b_1` | `rule_eval_v7e2b` |
| <a id="run-1736"></a> **rule_eval.py** — writes `$NTDIFF_ROOT/runs/py/rule_eval_v7e2c`. | `genH_v7e2c_1` | `rule_eval_v7e2c` |
| <a id="run-1746"></a> **rule_eval.py** — writes `$NTDIFF_ROOT/runs/py/rule_eval_v7e2d`. | `genH_v7e2d_1` | `rule_eval_v7e2d` |

<a id="run-1656"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_v7ablo_rz/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "aboz_raw_rule=$NTDIFF_ROOT/runs/consume/aboz_raw_rule/ckpt+abom_raw_rule=$NTDIFF_ROOT/runs/consume/abom_raw_rule/ckpt" --facts facts_rule.json --tok "$NTDIFF_ROOT/models/olmo1b" --ref "$NTDIFF_ROOT/models/olmo1b" --out "$NTDIFF_ROOT/runs/py/efE_v7ablo_rz/evals.json"
```

<a id="run-1657"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_v7ablo_dz/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "aboz_raw_rnd=$NTDIFF_ROOT/runs/consume/aboz_raw_rnd/ckpt+abom_raw_rnd=$NTDIFF_ROOT/runs/consume/abom_raw_rnd/ckpt" --facts facts_rnd.json --tok "$NTDIFF_ROOT/models/olmo1b" --ref "$NTDIFF_ROOT/models/olmo1b" --out "$NTDIFF_ROOT/runs/py/efE_v7ablo_dz/evals.json"
```

<a id="run-1658"></a>
**dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/tvfe_ruleA`.

```bash
python -m ntdiff.file.write --edit memit_rule_A --data "$NTDIFF_ROOT/runs/py/tvf_cru/gen.jsonl" --carrier s2rule --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/tvfe_ruleA"
```

<a id="run-1659"></a>
**dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/tvfe_rndA`.

```bash
python -m ntdiff.file.write --edit memit_rnd_A --data "$NTDIFF_ROOT/runs/py/tvf_crn/gen.jsonl" --carrier s2rule --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/tvfe_rndA"
```

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base" --steps 300 --tok-per-step 32768 --lr 1e-5 --warmup 10 --ref matched --segment-steps 150 --tail 1 --hard 1 --resume-rng legacy --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 1 --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1660"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/hs1_tvfd_rule_08`.<br>Arguments: `code/arms/wave139_e4a.txt:1`. | `tvfd_ruleA` | `hs1_tvfd_rule_08` |
| <a id="run-1663"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/tvfe_hs1_rule_08`.<br>Arguments: `code/arms/wave139_e4a.txt:4`. | `tvfe_ruleA` | `tvfe_hs1_rule_08` |
| <a id="run-1664"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/hs1_tvfd_rnd_08`.<br>Arguments: `code/arms/wave139_e4a.txt:5`. | `tvfd_rndA` | `hs1_tvfd_rnd_08` |
| <a id="run-1667"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/tvfe_hs1_rnd_08`.<br>Arguments: `code/arms/wave139_e4a.txt:8`. | `tvfe_rndA` | `tvfe_hs1_rnd_08` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base" --steps 300 --tok-per-step 32768 --lr 1e-5 --warmup 10 --ref matched --segment-steps 150 --tail 1 --hard 16 --resume-rng legacy --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 1 --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1661"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/hs16_tvfd_rule_08`.<br>Arguments: `code/arms/wave139_e4a.txt:2`. | `tvfd_ruleA` | `hs16_tvfd_rule_08` |
| <a id="run-1665"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/hs16_tvfd_rnd_08`.<br>Arguments: `code/arms/wave139_e4a.txt:6`. | `tvfd_rndA` | `hs16_tvfd_rnd_08` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base2b" --steps 300 --tok-per-step 32768 --lr 1e-5 --warmup 10 --mb-tok 8192 --ref matched --segment-steps 150 --target endpoint --endpoint-tail clamp --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 1 --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1668"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/ep_tvfd_rule_2b`.<br>Arguments: `code/arms/wave139_e4b.txt:1`. | `tvfd_ruleA` | `ep_tvfd_rule_2b` |
| <a id="run-1669"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/ep_tvfd_rnd_2b`.<br>Arguments: `code/arms/wave139_e4b.txt:2`. | `tvfd_rndA` | `ep_tvfd_rnd_2b` |

<a id="run-1670"></a>
**consume.py** — writes `$NTDIFF_ROOT/runs/consume/ep_tvfd_rule_08`.

Arguments: `code/arms/wave139_e4b.txt:3`.

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base" --steps 300 --tok-per-step 32768 --lr 1e-5 --warmup 10 --ref matched --segment-steps 150 --target endpoint --endpoint-tail clamp --files "$NTDIFF_ROOT/runs/py/tvfd_ruleA" --alphas 1 --out "$NTDIFF_ROOT/runs/consume/ep_tvfd_rule_08"
```

<a id="run-1671"></a>
**distill.py** — writes `$NTDIFF_ROOT/runs/train/tvfx_hard_rule_08_300`.

Arguments: `code/arms/wave139_sftx.txt:1`.

```bash
python "$EXPERIMENTS/baselines/distill.py" --teacher "$NTDIFF_ROOT/models/memit_rule_A" --init "$NTDIFF_ROOT/models/base" --data "$NTDIFF_ROOT/runs/py/tvf_cru/gen.jsonl" --carrier s2rule --kind hard --steps 300 --tok-per-step 32768 --lr 1e-5 --warmup 10 --lazy-readout-copy 1 --exact 1 --out "$NTDIFF_ROOT/runs/train/tvfx_hard_rule_08_300"
```

<a id="run-1672"></a>
**distill.py** — writes `$NTDIFF_ROOT/runs/train/tvfx_hard_rule_08_50`.

Arguments: `code/arms/wave139_sftx.txt:2`.

```bash
python "$EXPERIMENTS/baselines/distill.py" --teacher "$NTDIFF_ROOT/models/memit_rule_A" --init "$NTDIFF_ROOT/models/base" --data "$NTDIFF_ROOT/runs/py/tvf_cru/gen.jsonl" --carrier s2rule --kind hard --steps 50 --tok-per-step 32768 --lr 1e-5 --warmup 10 --lazy-readout-copy 1 --exact 1 --out "$NTDIFF_ROOT/runs/train/tvfx_hard_rule_08_50"
```

<a id="run-1673"></a>
**distill.py** — writes `$NTDIFF_ROOT/runs/train/tvfx_hard_rule_2b_300`.

Arguments: `code/arms/wave139_sftx.txt:3`.

```bash
python "$EXPERIMENTS/baselines/distill.py" --teacher "$NTDIFF_ROOT/models/memit_rule_A" --init "$NTDIFF_ROOT/models/base2b" --data "$NTDIFF_ROOT/runs/py/tvf_cru/gen.jsonl" --carrier s2rule --kind hard --steps 300 --tok-per-step 32768 --lr 1e-5 --warmup 10 --mb-tok 8192 --lazy-readout-copy 1 --exact 1 --out "$NTDIFF_ROOT/runs/train/tvfx_hard_rule_2b_300"
```

<a id="run-1674"></a>
**distill.py** — writes `$NTDIFF_ROOT/runs/train/tvfx_hard_rnd_08_300`.

Arguments: `code/arms/wave139_sftx.txt:4`.

```bash
python "$EXPERIMENTS/baselines/distill.py" --teacher "$NTDIFF_ROOT/models/memit_rnd_A" --init "$NTDIFF_ROOT/models/base" --data "$NTDIFF_ROOT/runs/py/tvf_crn/gen.jsonl" --carrier s2rule --kind hard --steps 300 --tok-per-step 32768 --lr 1e-5 --warmup 10 --lazy-readout-copy 1 --exact 1 --out "$NTDIFF_ROOT/runs/train/tvfx_hard_rnd_08_300"
```

<a id="run-1675"></a>
**distill.py** — writes `$NTDIFF_ROOT/runs/train/tvfx_hard_rnd_08_50`.

Arguments: `code/arms/wave139_sftx.txt:5`.

```bash
python "$EXPERIMENTS/baselines/distill.py" --teacher "$NTDIFF_ROOT/models/memit_rnd_A" --init "$NTDIFF_ROOT/models/base" --data "$NTDIFF_ROOT/runs/py/tvf_crn/gen.jsonl" --carrier s2rule --kind hard --steps 50 --tok-per-step 32768 --lr 1e-5 --warmup 10 --lazy-readout-copy 1 --exact 1 --out "$NTDIFF_ROOT/runs/train/tvfx_hard_rnd_08_50"
```

<a id="run-1676"></a>
**distill.py** — writes `$NTDIFF_ROOT/runs/train/tvfx_hard_rnd_2b_300`.

Arguments: `code/arms/wave139_sftx.txt:6`.

```bash
python "$EXPERIMENTS/baselines/distill.py" --teacher "$NTDIFF_ROOT/models/memit_rnd_A" --init "$NTDIFF_ROOT/models/base2b" --data "$NTDIFF_ROOT/runs/py/tvf_crn/gen.jsonl" --carrier s2rule --kind hard --steps 300 --tok-per-step 32768 --lr 1e-5 --warmup 10 --mb-tok 8192 --lazy-readout-copy 1 --exact 1 --out "$NTDIFF_ROOT/runs/train/tvfx_hard_rnd_2b_300"
```

<a id="run-1677"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/genH_v7e4a_1`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "hs1_tvfd_rule_08=model:$NTDIFF_ROOT/runs/consume/hs1_tvfd_rule_08/ckpt+hs16_tvfd_rule_08=model:$NTDIFF_ROOT/runs/consume/hs16_tvfd_rule_08/ckpt+tvfe_soft_rule_08=model:$NTDIFF_ROOT/runs/consume/tvfe_soft_rule_08/ckpt+tvfe_hs1_rule_08=model:$NTDIFF_ROOT/runs/consume/tvfe_hs1_rule_08/ckpt+hs1_tvfd_rnd_08=model:$NTDIFF_ROOT/runs/consume/hs1_tvfd_rnd_08/ckpt+hs16_tvfd_rnd_08=model:$NTDIFF_ROOT/runs/consume/hs16_tvfd_rnd_08/ckpt" --facts facts_ruleH.json --out "$NTDIFF_ROOT/runs/py/genH_v7e4a_1"
```

<a id="run-1678"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/genH_v7e4a_2`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "tvfe_soft_rnd_08=model:$NTDIFF_ROOT/runs/consume/tvfe_soft_rnd_08/ckpt+tvfe_hs1_rnd_08=model:$NTDIFF_ROOT/runs/consume/tvfe_hs1_rnd_08/ckpt" --facts facts_ruleH.json --out "$NTDIFF_ROOT/runs/py/genH_v7e4a_2"
```

<a id="run-1680"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_v7e4a_r1/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "hs1_tvfd_rule_08=$NTDIFF_ROOT/runs/consume/hs1_tvfd_rule_08/ckpt+hs16_tvfd_rule_08=$NTDIFF_ROOT/runs/consume/hs16_tvfd_rule_08/ckpt+tvfe_soft_rule_08=$NTDIFF_ROOT/runs/consume/tvfe_soft_rule_08/ckpt+tvfe_hs1_rule_08=$NTDIFF_ROOT/runs/consume/tvfe_hs1_rule_08/ckpt" --facts facts_rule.json --out "$NTDIFF_ROOT/runs/py/efE_v7e4a_r1/evals.json"
```

<a id="run-1681"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_v7e4a_d2/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "hs1_tvfd_rnd_08=$NTDIFF_ROOT/runs/consume/hs1_tvfd_rnd_08/ckpt+hs16_tvfd_rnd_08=$NTDIFF_ROOT/runs/consume/hs16_tvfd_rnd_08/ckpt+tvfe_soft_rnd_08=$NTDIFF_ROOT/runs/consume/tvfe_soft_rnd_08/ckpt+tvfe_hs1_rnd_08=$NTDIFF_ROOT/runs/consume/tvfe_hs1_rnd_08/ckpt" --facts facts_rnd.json --out "$NTDIFF_ROOT/runs/py/efE_v7e4a_d2/evals.json"
```

**Repeated command — one run per table row.**

```bash
python -m ntdiff.file.subset --src "$NTDIFF_ROOT/runs/py/${RUN_1}" --k 1 --sel source --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1686"></a> **subset_file.py** — writes `$NTDIFF_ROOT/runs/py/sub_source1_ruleA`. | `rld_raw_ruleA` | `sub_source1_ruleA` |
| <a id="run-1696"></a> **subset_file.py** — writes `$NTDIFF_ROOT/runs/py/sub_source1_rndA`. | `rld_raw_rndA` | `sub_source1_rndA` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.file.subset --src "$NTDIFF_ROOT/runs/py/${RUN_1}" --k 4 --sel source --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1687"></a> **subset_file.py** — writes `$NTDIFF_ROOT/runs/py/sub_source4_ruleA`. | `rld_raw_ruleA` | `sub_source4_ruleA` |
| <a id="run-1697"></a> **subset_file.py** — writes `$NTDIFF_ROOT/runs/py/sub_source4_rndA`. | `rld_raw_rndA` | `sub_source4_rndA` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.file.subset --src "$NTDIFF_ROOT/runs/py/${RUN_1}" --k 16 --sel source --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1688"></a> **subset_file.py** — writes `$NTDIFF_ROOT/runs/py/sub_source16_ruleA`. | `rld_raw_ruleA` | `sub_source16_ruleA` |
| <a id="run-1698"></a> **subset_file.py** — writes `$NTDIFF_ROOT/runs/py/sub_source16_rndA`. | `rld_raw_rndA` | `sub_source16_rndA` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.file.subset --src "$NTDIFF_ROOT/runs/py/${RUN_1}" --k 64 --sel source --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1689"></a> **subset_file.py** — writes `$NTDIFF_ROOT/runs/py/sub_source64_ruleA`. | `rld_raw_ruleA` | `sub_source64_ruleA` |
| <a id="run-1699"></a> **subset_file.py** — writes `$NTDIFF_ROOT/runs/py/sub_source64_rndA`. | `rld_raw_rndA` | `sub_source64_rndA` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.file.subset --src "$NTDIFF_ROOT/runs/py/${RUN_1}" --k 1 --sel random --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1690"></a> **subset_file.py** — writes `$NTDIFF_ROOT/runs/py/sub_random1_ruleA`. | `rld_raw_ruleA` | `sub_random1_ruleA` |
| <a id="run-1700"></a> **subset_file.py** — writes `$NTDIFF_ROOT/runs/py/sub_random1_rndA`. | `rld_raw_rndA` | `sub_random1_rndA` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.file.subset --src "$NTDIFF_ROOT/runs/py/${RUN_1}" --k 4 --sel random --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1691"></a> **subset_file.py** — writes `$NTDIFF_ROOT/runs/py/sub_random4_ruleA`. | `rld_raw_ruleA` | `sub_random4_ruleA` |
| <a id="run-1701"></a> **subset_file.py** — writes `$NTDIFF_ROOT/runs/py/sub_random4_rndA`. | `rld_raw_rndA` | `sub_random4_rndA` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.file.subset --src "$NTDIFF_ROOT/runs/py/${RUN_1}" --k 16 --sel random --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1692"></a> **subset_file.py** — writes `$NTDIFF_ROOT/runs/py/sub_random16_ruleA`. | `rld_raw_ruleA` | `sub_random16_ruleA` |
| <a id="run-1702"></a> **subset_file.py** — writes `$NTDIFF_ROOT/runs/py/sub_random16_rndA`. | `rld_raw_rndA` | `sub_random16_rndA` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.file.subset --src "$NTDIFF_ROOT/runs/py/${RUN_1}" --k 1 --sel interior --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1693"></a> **subset_file.py** — writes `$NTDIFF_ROOT/runs/py/sub_interior1_ruleA`. | `rld_raw_ruleA` | `sub_interior1_ruleA` |
| <a id="run-1703"></a> **subset_file.py** — writes `$NTDIFF_ROOT/runs/py/sub_interior1_rndA`. | `rld_raw_rndA` | `sub_interior1_rndA` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.file.subset --src "$NTDIFF_ROOT/runs/py/${RUN_1}" --k 4 --sel interior --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1694"></a> **subset_file.py** — writes `$NTDIFF_ROOT/runs/py/sub_interior4_ruleA`. | `rld_raw_ruleA` | `sub_interior4_ruleA` |
| <a id="run-1704"></a> **subset_file.py** — writes `$NTDIFF_ROOT/runs/py/sub_interior4_rndA`. | `rld_raw_rndA` | `sub_interior4_rndA` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.file.subset --src "$NTDIFF_ROOT/runs/py/${RUN_1}" --k 16 --sel interior --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1695"></a> **subset_file.py** — writes `$NTDIFF_ROOT/runs/py/sub_interior16_ruleA`. | `rld_raw_ruleA` | `sub_interior16_ruleA` |
| <a id="run-1705"></a> **subset_file.py** — writes `$NTDIFF_ROOT/runs/py/sub_interior16_rndA`. | `rld_raw_rndA` | `sub_interior16_rndA` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base" --steps 300 --warmup 10 --ref matched --tail 1 --held-every 0 --tok-per-step 80 --lr 1e-5 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 1 --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1706"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/sub_source1_rule_lr1`.<br>Arguments: `code/arms/wave140_e2a.txt:1`. | `sub_source1_ruleA` | `sub_source1_rule_lr1` |
| <a id="run-1710"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/sub_source1_rnd_lr1`.<br>Arguments: `code/arms/wave140_e2a.txt:5`. | `sub_source1_rndA` | `sub_source1_rnd_lr1` |
| <a id="run-1729"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/sub_random1_rule_lr1`.<br>Arguments: `code/arms/wave140_e2c.txt:1`. | `sub_random1_ruleA` | `sub_random1_rule_lr1` |
| <a id="run-1732"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/sub_random1_rnd_lr1`.<br>Arguments: `code/arms/wave140_e2c.txt:4`. | `sub_random1_rndA` | `sub_random1_rnd_lr1` |
| <a id="run-1739"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/sub_interior1_rule_lr1`.<br>Arguments: `code/arms/wave140_e2d.txt:1`. | `sub_interior1_ruleA` | `sub_interior1_rule_lr1` |
| <a id="run-1742"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/sub_interior1_rnd_lr1`.<br>Arguments: `code/arms/wave140_e2d.txt:4`. | `sub_interior1_rndA` | `sub_interior1_rnd_lr1` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base" --steps 300 --warmup 10 --ref matched --tail 1 --held-every 0 --tok-per-step 320 --lr 1e-5 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 1 --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1707"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/sub_source4_rule_lr1`.<br>Arguments: `code/arms/wave140_e2a.txt:2`. | `sub_source4_ruleA` | `sub_source4_rule_lr1` |
| <a id="run-1711"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/sub_source4_rnd_lr1`.<br>Arguments: `code/arms/wave140_e2a.txt:6`. | `sub_source4_rndA` | `sub_source4_rnd_lr1` |
| <a id="run-1730"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/sub_random4_rule_lr1`.<br>Arguments: `code/arms/wave140_e2c.txt:2`. | `sub_random4_ruleA` | `sub_random4_rule_lr1` |
| <a id="run-1733"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/sub_random4_rnd_lr1`.<br>Arguments: `code/arms/wave140_e2c.txt:5`. | `sub_random4_rndA` | `sub_random4_rnd_lr1` |
| <a id="run-1740"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/sub_interior4_rule_lr1`.<br>Arguments: `code/arms/wave140_e2d.txt:2`. | `sub_interior4_ruleA` | `sub_interior4_rule_lr1` |
| <a id="run-1743"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/sub_interior4_rnd_lr1`.<br>Arguments: `code/arms/wave140_e2d.txt:5`. | `sub_interior4_rndA` | `sub_interior4_rnd_lr1` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base" --steps 300 --warmup 10 --ref matched --tail 1 --held-every 0 --tok-per-step 1280 --lr 1e-5 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 1 --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1708"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/sub_source16_rule_lr1`.<br>Arguments: `code/arms/wave140_e2a.txt:3`. | `sub_source16_ruleA` | `sub_source16_rule_lr1` |
| <a id="run-1712"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/sub_source16_rnd_lr1`.<br>Arguments: `code/arms/wave140_e2a.txt:7`. | `sub_source16_rndA` | `sub_source16_rnd_lr1` |
| <a id="run-1731"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/sub_random16_rule_lr1`.<br>Arguments: `code/arms/wave140_e2c.txt:3`. | `sub_random16_ruleA` | `sub_random16_rule_lr1` |
| <a id="run-1734"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/sub_random16_rnd_lr1`.<br>Arguments: `code/arms/wave140_e2c.txt:6`. | `sub_random16_rndA` | `sub_random16_rnd_lr1` |
| <a id="run-1741"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/sub_interior16_rule_lr1`.<br>Arguments: `code/arms/wave140_e2d.txt:3`. | `sub_interior16_ruleA` | `sub_interior16_rule_lr1` |
| <a id="run-1744"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/sub_interior16_rnd_lr1`.<br>Arguments: `code/arms/wave140_e2d.txt:6`. | `sub_interior16_rndA` | `sub_interior16_rnd_lr1` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base" --steps 300 --warmup 10 --ref matched --tail 1 --held-every 0 --tok-per-step 5120 --lr 1e-5 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 1 --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1709"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/sub_source64_rule_lr1`.<br>Arguments: `code/arms/wave140_e2a.txt:4`. | `sub_source64_ruleA` | `sub_source64_rule_lr1` |
| <a id="run-1713"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/sub_source64_rnd_lr1`.<br>Arguments: `code/arms/wave140_e2a.txt:8`. | `sub_source64_rndA` | `sub_source64_rnd_lr1` |

<a id="run-1714"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/genH_v7e2a_1`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "sub_source1_rule_lr1=model:$NTDIFF_ROOT/runs/consume/sub_source1_rule_lr1/ckpt+sub_source4_rule_lr1=model:$NTDIFF_ROOT/runs/consume/sub_source4_rule_lr1/ckpt+sub_source16_rule_lr1=model:$NTDIFF_ROOT/runs/consume/sub_source16_rule_lr1/ckpt+sub_source64_rule_lr1=model:$NTDIFF_ROOT/runs/consume/sub_source64_rule_lr1/ckpt+sub_source1_rnd_lr1=model:$NTDIFF_ROOT/runs/consume/sub_source1_rnd_lr1/ckpt+sub_source4_rnd_lr1=model:$NTDIFF_ROOT/runs/consume/sub_source4_rnd_lr1/ckpt" --facts facts_ruleH.json --out "$NTDIFF_ROOT/runs/py/genH_v7e2a_1"
```

<a id="run-1715"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/genH_v7e2a_2`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "sub_source16_rnd_lr1=model:$NTDIFF_ROOT/runs/consume/sub_source16_rnd_lr1/ckpt+sub_source64_rnd_lr1=model:$NTDIFF_ROOT/runs/consume/sub_source64_rnd_lr1/ckpt" --facts facts_ruleH.json --out "$NTDIFF_ROOT/runs/py/genH_v7e2a_2"
```

<a id="run-1717"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_v7e2a_r1/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "sub_source1_rule_lr1=$NTDIFF_ROOT/runs/consume/sub_source1_rule_lr1/ckpt+sub_source4_rule_lr1=$NTDIFF_ROOT/runs/consume/sub_source4_rule_lr1/ckpt+sub_source16_rule_lr1=$NTDIFF_ROOT/runs/consume/sub_source16_rule_lr1/ckpt+sub_source64_rule_lr1=$NTDIFF_ROOT/runs/consume/sub_source64_rule_lr1/ckpt" --facts facts_rule.json --out "$NTDIFF_ROOT/runs/py/efE_v7e2a_r1/evals.json"
```

<a id="run-1718"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_v7e2a_d2/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "sub_source1_rnd_lr1=$NTDIFF_ROOT/runs/consume/sub_source1_rnd_lr1/ckpt+sub_source4_rnd_lr1=$NTDIFF_ROOT/runs/consume/sub_source4_rnd_lr1/ckpt+sub_source16_rnd_lr1=$NTDIFF_ROOT/runs/consume/sub_source16_rnd_lr1/ckpt+sub_source64_rnd_lr1=$NTDIFF_ROOT/runs/consume/sub_source64_rnd_lr1/ckpt" --facts facts_rnd.json --out "$NTDIFF_ROOT/runs/py/efE_v7e2a_d2/evals.json"
```

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base" --steps 300 --warmup 10 --ref matched --tail 1 --held-every 0 --tok-per-step 80 --lr 3e-5 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 1 --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1719"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/sub_source1_rule_lr3`.<br>Arguments: `code/arms/wave140_e2b.txt:1`. | `sub_source1_ruleA` | `sub_source1_rule_lr3` |
| <a id="run-1722"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/sub_source1_rnd_lr3`.<br>Arguments: `code/arms/wave140_e2b.txt:4`. | `sub_source1_rndA` | `sub_source1_rnd_lr3` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base" --steps 300 --warmup 10 --ref matched --tail 1 --held-every 0 --tok-per-step 320 --lr 3e-5 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 1 --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1720"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/sub_source4_rule_lr3`.<br>Arguments: `code/arms/wave140_e2b.txt:2`. | `sub_source4_ruleA` | `sub_source4_rule_lr3` |
| <a id="run-1723"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/sub_source4_rnd_lr3`.<br>Arguments: `code/arms/wave140_e2b.txt:5`. | `sub_source4_rndA` | `sub_source4_rnd_lr3` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base" --steps 300 --warmup 10 --ref matched --tail 1 --held-every 0 --tok-per-step 1280 --lr 3e-5 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 1 --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1721"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/sub_source16_rule_lr3`.<br>Arguments: `code/arms/wave140_e2b.txt:3`. | `sub_source16_ruleA` | `sub_source16_rule_lr3` |
| <a id="run-1724"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/sub_source16_rnd_lr3`.<br>Arguments: `code/arms/wave140_e2b.txt:6`. | `sub_source16_rndA` | `sub_source16_rnd_lr3` |

<a id="run-1725"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/genH_v7e2b_1`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "sub_source1_rule_lr3=model:$NTDIFF_ROOT/runs/consume/sub_source1_rule_lr3/ckpt+sub_source4_rule_lr3=model:$NTDIFF_ROOT/runs/consume/sub_source4_rule_lr3/ckpt+sub_source16_rule_lr3=model:$NTDIFF_ROOT/runs/consume/sub_source16_rule_lr3/ckpt+sub_source1_rnd_lr3=model:$NTDIFF_ROOT/runs/consume/sub_source1_rnd_lr3/ckpt+sub_source4_rnd_lr3=model:$NTDIFF_ROOT/runs/consume/sub_source4_rnd_lr3/ckpt+sub_source16_rnd_lr3=model:$NTDIFF_ROOT/runs/consume/sub_source16_rnd_lr3/ckpt" --facts facts_ruleH.json --out "$NTDIFF_ROOT/runs/py/genH_v7e2b_1"
```

<a id="run-1727"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_v7e2b_rz/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "sub_source1_rule_lr3=$NTDIFF_ROOT/runs/consume/sub_source1_rule_lr3/ckpt+sub_source4_rule_lr3=$NTDIFF_ROOT/runs/consume/sub_source4_rule_lr3/ckpt+sub_source16_rule_lr3=$NTDIFF_ROOT/runs/consume/sub_source16_rule_lr3/ckpt" --facts facts_rule.json --out "$NTDIFF_ROOT/runs/py/efE_v7e2b_rz/evals.json"
```

<a id="run-1728"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_v7e2b_dz/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "sub_source1_rnd_lr3=$NTDIFF_ROOT/runs/consume/sub_source1_rnd_lr3/ckpt+sub_source4_rnd_lr3=$NTDIFF_ROOT/runs/consume/sub_source4_rnd_lr3/ckpt+sub_source16_rnd_lr3=$NTDIFF_ROOT/runs/consume/sub_source16_rnd_lr3/ckpt" --facts facts_rnd.json --out "$NTDIFF_ROOT/runs/py/efE_v7e2b_dz/evals.json"
```

<a id="run-1735"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/genH_v7e2c_1`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "sub_random1_rule_lr1=model:$NTDIFF_ROOT/runs/consume/sub_random1_rule_lr1/ckpt+sub_random4_rule_lr1=model:$NTDIFF_ROOT/runs/consume/sub_random4_rule_lr1/ckpt+sub_random16_rule_lr1=model:$NTDIFF_ROOT/runs/consume/sub_random16_rule_lr1/ckpt+sub_random1_rnd_lr1=model:$NTDIFF_ROOT/runs/consume/sub_random1_rnd_lr1/ckpt+sub_random4_rnd_lr1=model:$NTDIFF_ROOT/runs/consume/sub_random4_rnd_lr1/ckpt+sub_random16_rnd_lr1=model:$NTDIFF_ROOT/runs/consume/sub_random16_rnd_lr1/ckpt" --facts facts_ruleH.json --out "$NTDIFF_ROOT/runs/py/genH_v7e2c_1"
```

<a id="run-1737"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_v7e2c_rz/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "sub_random1_rule_lr1=$NTDIFF_ROOT/runs/consume/sub_random1_rule_lr1/ckpt+sub_random4_rule_lr1=$NTDIFF_ROOT/runs/consume/sub_random4_rule_lr1/ckpt+sub_random16_rule_lr1=$NTDIFF_ROOT/runs/consume/sub_random16_rule_lr1/ckpt" --facts facts_rule.json --out "$NTDIFF_ROOT/runs/py/efE_v7e2c_rz/evals.json"
```

<a id="run-1738"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_v7e2c_dz/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "sub_random1_rnd_lr1=$NTDIFF_ROOT/runs/consume/sub_random1_rnd_lr1/ckpt+sub_random4_rnd_lr1=$NTDIFF_ROOT/runs/consume/sub_random4_rnd_lr1/ckpt+sub_random16_rnd_lr1=$NTDIFF_ROOT/runs/consume/sub_random16_rnd_lr1/ckpt" --facts facts_rnd.json --out "$NTDIFF_ROOT/runs/py/efE_v7e2c_dz/evals.json"
```

<a id="run-1745"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/genH_v7e2d_1`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "sub_interior1_rule_lr1=model:$NTDIFF_ROOT/runs/consume/sub_interior1_rule_lr1/ckpt+sub_interior4_rule_lr1=model:$NTDIFF_ROOT/runs/consume/sub_interior4_rule_lr1/ckpt+sub_interior16_rule_lr1=model:$NTDIFF_ROOT/runs/consume/sub_interior16_rule_lr1/ckpt+sub_interior1_rnd_lr1=model:$NTDIFF_ROOT/runs/consume/sub_interior1_rnd_lr1/ckpt+sub_interior4_rnd_lr1=model:$NTDIFF_ROOT/runs/consume/sub_interior4_rnd_lr1/ckpt+sub_interior16_rnd_lr1=model:$NTDIFF_ROOT/runs/consume/sub_interior16_rnd_lr1/ckpt" --facts facts_ruleH.json --out "$NTDIFF_ROOT/runs/py/genH_v7e2d_1"
```

<a id="run-1747"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_v7e2d_rz/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "sub_interior1_rule_lr1=$NTDIFF_ROOT/runs/consume/sub_interior1_rule_lr1/ckpt+sub_interior4_rule_lr1=$NTDIFF_ROOT/runs/consume/sub_interior4_rule_lr1/ckpt+sub_interior16_rule_lr1=$NTDIFF_ROOT/runs/consume/sub_interior16_rule_lr1/ckpt" --facts facts_rule.json --out "$NTDIFF_ROOT/runs/py/efE_v7e2d_rz/evals.json"
```

<a id="run-1748"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_v7e2d_dz/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "sub_interior1_rnd_lr1=$NTDIFF_ROOT/runs/consume/sub_interior1_rnd_lr1/ckpt+sub_interior4_rnd_lr1=$NTDIFF_ROOT/runs/consume/sub_interior4_rnd_lr1/ckpt+sub_interior16_rnd_lr1=$NTDIFF_ROOT/runs/consume/sub_interior16_rnd_lr1/ckpt" --facts facts_rnd.json --out "$NTDIFF_ROOT/runs/py/efE_v7e2d_dz/evals.json"
```

</details>

<details>
<summary>ops/v7b_rest_cluster.sh — 92 commands</summary>

<a id="run-1749"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_v7ablo_dz/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "abom_raw_rnd=$NTDIFF_ROOT/runs/consume/abom_raw_rnd/ckpt+aboz_raw_rnd=$NTDIFF_ROOT/runs/consume/aboz_raw_rnd/ckpt" --facts facts_rnd.json --tok "$NTDIFF_ROOT/models/olmo1b" --ref "$NTDIFF_ROOT/models/olmo1b" --out "$NTDIFF_ROOT/runs/py/efE_v7ablo_dz/evals.json"
```

<a id="run-1750"></a>
**dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/tvfe_ruleA`.

```bash
python -m ntdiff.file.write --edit memit_rule_A --data "$NTDIFF_ROOT/runs/py/tvf_cru/gen.jsonl" --carrier s2rule --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/tvfe_ruleA"
```

<a id="run-1751"></a>
**dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/tvfe_rndA`.

```bash
python -m ntdiff.file.write --edit memit_rnd_A --data "$NTDIFF_ROOT/runs/py/tvf_crn/gen.jsonl" --carrier s2rule --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/tvfe_rndA"
```

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base" --steps 300 --tok-per-step 32768 --lr 1e-5 --warmup 10 --ref matched --segment-steps 150 --tail 1 --hard 1 --resume-rng legacy --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 1 --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1752"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/hs1_tvfd_rule_08`.<br>Arguments: `code/arms/wave139_e4a.txt:1`. | `tvfd_ruleA` | `hs1_tvfd_rule_08` |
| <a id="run-1755"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/tvfe_hs1_rule_08`.<br>Arguments: `code/arms/wave139_e4a.txt:4`. | `tvfe_ruleA` | `tvfe_hs1_rule_08` |
| <a id="run-1756"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/hs1_tvfd_rnd_08`.<br>Arguments: `code/arms/wave139_e4a.txt:5`. | `tvfd_rndA` | `hs1_tvfd_rnd_08` |
| <a id="run-1759"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/tvfe_hs1_rnd_08`.<br>Arguments: `code/arms/wave139_e4a.txt:8`. | `tvfe_rndA` | `tvfe_hs1_rnd_08` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base" --steps 300 --tok-per-step 32768 --lr 1e-5 --warmup 10 --ref matched --segment-steps 150 --tail 1 --hard 16 --resume-rng legacy --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 1 --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1753"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/hs16_tvfd_rule_08`.<br>Arguments: `code/arms/wave139_e4a.txt:2`. | `tvfd_ruleA` | `hs16_tvfd_rule_08` |
| <a id="run-1757"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/hs16_tvfd_rnd_08`.<br>Arguments: `code/arms/wave139_e4a.txt:6`. | `tvfd_rndA` | `hs16_tvfd_rnd_08` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base" --steps 300 --tok-per-step 32768 --lr 1e-5 --warmup 10 --ref matched --segment-steps 150 --tail 1 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 1 --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1754"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/tvfe_soft_rule_08`.<br>Arguments: `code/arms/wave139_e4a.txt:3`. | `tvfe_ruleA` | `tvfe_soft_rule_08` |
| <a id="run-1758"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/tvfe_soft_rnd_08`.<br>Arguments: `code/arms/wave139_e4a.txt:7`. | `tvfe_rndA` | `tvfe_soft_rnd_08` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base2b" --steps 300 --tok-per-step 32768 --lr 1e-5 --warmup 10 --mb-tok 8192 --ref matched --segment-steps 150 --target endpoint --endpoint-tail clamp --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 1 --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1760"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/ep_tvfd_rule_2b`.<br>Arguments: `code/arms/wave139_e4b.txt:1`. | `tvfd_ruleA` | `ep_tvfd_rule_2b` |
| <a id="run-1761"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/ep_tvfd_rnd_2b`.<br>Arguments: `code/arms/wave139_e4b.txt:2`. | `tvfd_rndA` | `ep_tvfd_rnd_2b` |

<a id="run-1762"></a>
**consume.py** — writes `$NTDIFF_ROOT/runs/consume/ep_tvfd_rule_08`.

Arguments: `code/arms/wave139_e4b.txt:3`.

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base" --steps 300 --tok-per-step 32768 --lr 1e-5 --warmup 10 --ref matched --segment-steps 150 --target endpoint --endpoint-tail clamp --files "$NTDIFF_ROOT/runs/py/tvfd_ruleA" --alphas 1 --out "$NTDIFF_ROOT/runs/consume/ep_tvfd_rule_08"
```

<a id="run-1763"></a>
**distill.py** — writes `$NTDIFF_ROOT/runs/train/tvfx_hard_rule_08_300`.

Arguments: `code/arms/wave139_sftx.txt:1`.

```bash
python "$EXPERIMENTS/baselines/distill.py" --teacher "$NTDIFF_ROOT/models/memit_rule_A" --init "$NTDIFF_ROOT/models/base" --data "$NTDIFF_ROOT/runs/py/tvf_cru/gen.jsonl" --carrier s2rule --kind hard --steps 300 --tok-per-step 32768 --lr 1e-5 --warmup 10 --lazy-readout-copy 1 --exact 1 --out "$NTDIFF_ROOT/runs/train/tvfx_hard_rule_08_300"
```

<a id="run-1764"></a>
**distill.py** — writes `$NTDIFF_ROOT/runs/train/tvfx_hard_rule_08_50`.

Arguments: `code/arms/wave139_sftx.txt:2`.

```bash
python "$EXPERIMENTS/baselines/distill.py" --teacher "$NTDIFF_ROOT/models/memit_rule_A" --init "$NTDIFF_ROOT/models/base" --data "$NTDIFF_ROOT/runs/py/tvf_cru/gen.jsonl" --carrier s2rule --kind hard --steps 50 --tok-per-step 32768 --lr 1e-5 --warmup 10 --lazy-readout-copy 1 --exact 1 --out "$NTDIFF_ROOT/runs/train/tvfx_hard_rule_08_50"
```

<a id="run-1765"></a>
**distill.py** — writes `$NTDIFF_ROOT/runs/train/tvfx_hard_rule_2b_300`.

Arguments: `code/arms/wave139_sftx.txt:3`.

```bash
python "$EXPERIMENTS/baselines/distill.py" --teacher "$NTDIFF_ROOT/models/memit_rule_A" --init "$NTDIFF_ROOT/models/base2b" --data "$NTDIFF_ROOT/runs/py/tvf_cru/gen.jsonl" --carrier s2rule --kind hard --steps 300 --tok-per-step 32768 --lr 1e-5 --warmup 10 --mb-tok 8192 --lazy-readout-copy 1 --exact 1 --out "$NTDIFF_ROOT/runs/train/tvfx_hard_rule_2b_300"
```

<a id="run-1766"></a>
**distill.py** — writes `$NTDIFF_ROOT/runs/train/tvfx_hard_rnd_08_300`.

Arguments: `code/arms/wave139_sftx.txt:4`.

```bash
python "$EXPERIMENTS/baselines/distill.py" --teacher "$NTDIFF_ROOT/models/memit_rnd_A" --init "$NTDIFF_ROOT/models/base" --data "$NTDIFF_ROOT/runs/py/tvf_crn/gen.jsonl" --carrier s2rule --kind hard --steps 300 --tok-per-step 32768 --lr 1e-5 --warmup 10 --lazy-readout-copy 1 --exact 1 --out "$NTDIFF_ROOT/runs/train/tvfx_hard_rnd_08_300"
```

<a id="run-1767"></a>
**distill.py** — writes `$NTDIFF_ROOT/runs/train/tvfx_hard_rnd_08_50`.

Arguments: `code/arms/wave139_sftx.txt:5`.

```bash
python "$EXPERIMENTS/baselines/distill.py" --teacher "$NTDIFF_ROOT/models/memit_rnd_A" --init "$NTDIFF_ROOT/models/base" --data "$NTDIFF_ROOT/runs/py/tvf_crn/gen.jsonl" --carrier s2rule --kind hard --steps 50 --tok-per-step 32768 --lr 1e-5 --warmup 10 --lazy-readout-copy 1 --exact 1 --out "$NTDIFF_ROOT/runs/train/tvfx_hard_rnd_08_50"
```

<a id="run-1768"></a>
**distill.py** — writes `$NTDIFF_ROOT/runs/train/tvfx_hard_rnd_2b_300`.

Arguments: `code/arms/wave139_sftx.txt:6`.

```bash
python "$EXPERIMENTS/baselines/distill.py" --teacher "$NTDIFF_ROOT/models/memit_rnd_A" --init "$NTDIFF_ROOT/models/base2b" --data "$NTDIFF_ROOT/runs/py/tvf_crn/gen.jsonl" --carrier s2rule --kind hard --steps 300 --tok-per-step 32768 --lr 1e-5 --warmup 10 --mb-tok 8192 --lazy-readout-copy 1 --exact 1 --out "$NTDIFF_ROOT/runs/train/tvfx_hard_rnd_2b_300"
```

<a id="run-1769"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/genH_v7e4a_1`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "hs1_tvfd_rule_08=model:$NTDIFF_ROOT/runs/consume/hs1_tvfd_rule_08/ckpt+hs16_tvfd_rule_08=model:$NTDIFF_ROOT/runs/consume/hs16_tvfd_rule_08/ckpt+tvfe_soft_rule_08=model:$NTDIFF_ROOT/runs/consume/tvfe_soft_rule_08/ckpt+tvfe_hs1_rule_08=model:$NTDIFF_ROOT/runs/consume/tvfe_hs1_rule_08/ckpt+hs1_tvfd_rnd_08=model:$NTDIFF_ROOT/runs/consume/hs1_tvfd_rnd_08/ckpt+hs16_tvfd_rnd_08=model:$NTDIFF_ROOT/runs/consume/hs16_tvfd_rnd_08/ckpt" --facts facts_ruleH.json --out "$NTDIFF_ROOT/runs/py/genH_v7e4a_1"
```

<a id="run-1770"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/genH_v7e4a_2`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "tvfe_soft_rnd_08=model:$NTDIFF_ROOT/runs/consume/tvfe_soft_rnd_08/ckpt+tvfe_hs1_rnd_08=model:$NTDIFF_ROOT/runs/consume/tvfe_hs1_rnd_08/ckpt" --facts facts_ruleH.json --out "$NTDIFF_ROOT/runs/py/genH_v7e4a_2"
```

**Repeated command — one run per table row.**

```bash
python -m ntdiff.eval.facts --dirs "$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_2}" --out "$NTDIFF_ROOT/runs/py/${RUN_3}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `RUN_3` |
|---|---|---|---|
| <a id="run-1771"></a> **rule_eval.py** — writes `$NTDIFF_ROOT/runs/py/rule_eval_v7e4a`. | `genH_v7e4a_1` | `genH_v7e4a_2` | `rule_eval_v7e4a` |
| <a id="run-1774"></a> **rule_eval.py** — writes `$NTDIFF_ROOT/runs/py/rule_eval_v7e4b2`. | `genH_v7e4b2_1` | `genH_v7e4b2_0` | `rule_eval_v7e4b2` |
| <a id="run-1775"></a> **rule_eval.py** — writes `$NTDIFF_ROOT/runs/py/rule_eval_v7e4b8`. | `genH_v7e4b8_1` | `genH_v7e4b8_0` | `rule_eval_v7e4b8` |
| <a id="run-1776"></a> **rule_eval.py** — writes `$NTDIFF_ROOT/runs/py/rule_eval_v7sftx2`. | `genH_v7sftx2_1` | `genH_v7sftx2_0` | `rule_eval_v7sftx2` |
| <a id="run-1777"></a> **rule_eval.py** — writes `$NTDIFF_ROOT/runs/py/rule_eval_v7sftx8`. | `genH_v7sftx8_1` | `genH_v7sftx8_0` | `rule_eval_v7sftx8` |
| <a id="run-1808"></a> **rule_eval.py** — writes `$NTDIFF_ROOT/runs/py/rule_eval_v7e2a`. | `genH_v7e2a_1` | `genH_v7e2a_2` | `rule_eval_v7e2a` |

<a id="run-1772"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_v7e4a_r1/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "hs1_tvfd_rule_08=$NTDIFF_ROOT/runs/consume/hs1_tvfd_rule_08/ckpt+hs16_tvfd_rule_08=$NTDIFF_ROOT/runs/consume/hs16_tvfd_rule_08/ckpt+tvfe_soft_rule_08=$NTDIFF_ROOT/runs/consume/tvfe_soft_rule_08/ckpt+tvfe_hs1_rule_08=$NTDIFF_ROOT/runs/consume/tvfe_hs1_rule_08/ckpt" --facts facts_rule.json --out "$NTDIFF_ROOT/runs/py/efE_v7e4a_r1/evals.json"
```

<a id="run-1773"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_v7e4a_d2/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "hs1_tvfd_rnd_08=$NTDIFF_ROOT/runs/consume/hs1_tvfd_rnd_08/ckpt+hs16_tvfd_rnd_08=$NTDIFF_ROOT/runs/consume/hs16_tvfd_rnd_08/ckpt+tvfe_soft_rnd_08=$NTDIFF_ROOT/runs/consume/tvfe_soft_rnd_08/ckpt+tvfe_hs1_rnd_08=$NTDIFF_ROOT/runs/consume/tvfe_hs1_rnd_08/ckpt" --facts facts_rnd.json --out "$NTDIFF_ROOT/runs/py/efE_v7e4a_d2/evals.json"
```

**Repeated command — one run per table row.**

```bash
python -m ntdiff.file.subset --src "$NTDIFF_ROOT/runs/py/${RUN_1}" --k 1 --sel source --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1778"></a> **subset_file.py** — writes `$NTDIFF_ROOT/runs/py/sub_source1_ruleA`. | `rld_raw_ruleA` | `sub_source1_ruleA` |
| <a id="run-1788"></a> **subset_file.py** — writes `$NTDIFF_ROOT/runs/py/sub_source1_rndA`. | `rld_raw_rndA` | `sub_source1_rndA` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.file.subset --src "$NTDIFF_ROOT/runs/py/${RUN_1}" --k 4 --sel source --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1779"></a> **subset_file.py** — writes `$NTDIFF_ROOT/runs/py/sub_source4_ruleA`. | `rld_raw_ruleA` | `sub_source4_ruleA` |
| <a id="run-1789"></a> **subset_file.py** — writes `$NTDIFF_ROOT/runs/py/sub_source4_rndA`. | `rld_raw_rndA` | `sub_source4_rndA` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.file.subset --src "$NTDIFF_ROOT/runs/py/${RUN_1}" --k 16 --sel source --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1780"></a> **subset_file.py** — writes `$NTDIFF_ROOT/runs/py/sub_source16_ruleA`. | `rld_raw_ruleA` | `sub_source16_ruleA` |
| <a id="run-1790"></a> **subset_file.py** — writes `$NTDIFF_ROOT/runs/py/sub_source16_rndA`. | `rld_raw_rndA` | `sub_source16_rndA` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.file.subset --src "$NTDIFF_ROOT/runs/py/${RUN_1}" --k 64 --sel source --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1781"></a> **subset_file.py** — writes `$NTDIFF_ROOT/runs/py/sub_source64_ruleA`. | `rld_raw_ruleA` | `sub_source64_ruleA` |
| <a id="run-1791"></a> **subset_file.py** — writes `$NTDIFF_ROOT/runs/py/sub_source64_rndA`. | `rld_raw_rndA` | `sub_source64_rndA` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.file.subset --src "$NTDIFF_ROOT/runs/py/${RUN_1}" --k 1 --sel random --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1782"></a> **subset_file.py** — writes `$NTDIFF_ROOT/runs/py/sub_random1_ruleA`. | `rld_raw_ruleA` | `sub_random1_ruleA` |
| <a id="run-1792"></a> **subset_file.py** — writes `$NTDIFF_ROOT/runs/py/sub_random1_rndA`. | `rld_raw_rndA` | `sub_random1_rndA` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.file.subset --src "$NTDIFF_ROOT/runs/py/${RUN_1}" --k 4 --sel random --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1783"></a> **subset_file.py** — writes `$NTDIFF_ROOT/runs/py/sub_random4_ruleA`. | `rld_raw_ruleA` | `sub_random4_ruleA` |
| <a id="run-1793"></a> **subset_file.py** — writes `$NTDIFF_ROOT/runs/py/sub_random4_rndA`. | `rld_raw_rndA` | `sub_random4_rndA` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.file.subset --src "$NTDIFF_ROOT/runs/py/${RUN_1}" --k 16 --sel random --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1784"></a> **subset_file.py** — writes `$NTDIFF_ROOT/runs/py/sub_random16_ruleA`. | `rld_raw_ruleA` | `sub_random16_ruleA` |
| <a id="run-1794"></a> **subset_file.py** — writes `$NTDIFF_ROOT/runs/py/sub_random16_rndA`. | `rld_raw_rndA` | `sub_random16_rndA` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.file.subset --src "$NTDIFF_ROOT/runs/py/${RUN_1}" --k 1 --sel interior --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1785"></a> **subset_file.py** — writes `$NTDIFF_ROOT/runs/py/sub_interior1_ruleA`. | `rld_raw_ruleA` | `sub_interior1_ruleA` |
| <a id="run-1795"></a> **subset_file.py** — writes `$NTDIFF_ROOT/runs/py/sub_interior1_rndA`. | `rld_raw_rndA` | `sub_interior1_rndA` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.file.subset --src "$NTDIFF_ROOT/runs/py/${RUN_1}" --k 4 --sel interior --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1786"></a> **subset_file.py** — writes `$NTDIFF_ROOT/runs/py/sub_interior4_ruleA`. | `rld_raw_ruleA` | `sub_interior4_ruleA` |
| <a id="run-1796"></a> **subset_file.py** — writes `$NTDIFF_ROOT/runs/py/sub_interior4_rndA`. | `rld_raw_rndA` | `sub_interior4_rndA` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.file.subset --src "$NTDIFF_ROOT/runs/py/${RUN_1}" --k 16 --sel interior --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1787"></a> **subset_file.py** — writes `$NTDIFF_ROOT/runs/py/sub_interior16_ruleA`. | `rld_raw_ruleA` | `sub_interior16_ruleA` |
| <a id="run-1797"></a> **subset_file.py** — writes `$NTDIFF_ROOT/runs/py/sub_interior16_rndA`. | `rld_raw_rndA` | `sub_interior16_rndA` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base" --steps 300 --warmup 10 --ref matched --tail 1 --held-every 0 --tok-per-step 80 --lr 1e-5 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 1 --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1798"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/sub_source1_rule_lr1`.<br>Arguments: `code/arms/wave140_e2a.txt:1`. | `sub_source1_ruleA` | `sub_source1_rule_lr1` |
| <a id="run-1802"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/sub_source1_rnd_lr1`.<br>Arguments: `code/arms/wave140_e2a.txt:5`. | `sub_source1_rndA` | `sub_source1_rnd_lr1` |
| <a id="run-1821"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/sub_random1_rule_lr1`.<br>Arguments: `code/arms/wave140_e2c.txt:1`. | `sub_random1_ruleA` | `sub_random1_rule_lr1` |
| <a id="run-1824"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/sub_random1_rnd_lr1`.<br>Arguments: `code/arms/wave140_e2c.txt:4`. | `sub_random1_rndA` | `sub_random1_rnd_lr1` |
| <a id="run-1831"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/sub_interior1_rule_lr1`.<br>Arguments: `code/arms/wave140_e2d.txt:1`. | `sub_interior1_ruleA` | `sub_interior1_rule_lr1` |
| <a id="run-1834"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/sub_interior1_rnd_lr1`.<br>Arguments: `code/arms/wave140_e2d.txt:4`. | `sub_interior1_rndA` | `sub_interior1_rnd_lr1` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base" --steps 300 --warmup 10 --ref matched --tail 1 --held-every 0 --tok-per-step 320 --lr 1e-5 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 1 --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1799"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/sub_source4_rule_lr1`.<br>Arguments: `code/arms/wave140_e2a.txt:2`. | `sub_source4_ruleA` | `sub_source4_rule_lr1` |
| <a id="run-1803"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/sub_source4_rnd_lr1`.<br>Arguments: `code/arms/wave140_e2a.txt:6`. | `sub_source4_rndA` | `sub_source4_rnd_lr1` |
| <a id="run-1822"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/sub_random4_rule_lr1`.<br>Arguments: `code/arms/wave140_e2c.txt:2`. | `sub_random4_ruleA` | `sub_random4_rule_lr1` |
| <a id="run-1825"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/sub_random4_rnd_lr1`.<br>Arguments: `code/arms/wave140_e2c.txt:5`. | `sub_random4_rndA` | `sub_random4_rnd_lr1` |
| <a id="run-1832"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/sub_interior4_rule_lr1`.<br>Arguments: `code/arms/wave140_e2d.txt:2`. | `sub_interior4_ruleA` | `sub_interior4_rule_lr1` |
| <a id="run-1835"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/sub_interior4_rnd_lr1`.<br>Arguments: `code/arms/wave140_e2d.txt:5`. | `sub_interior4_rndA` | `sub_interior4_rnd_lr1` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base" --steps 300 --warmup 10 --ref matched --tail 1 --held-every 0 --tok-per-step 1280 --lr 1e-5 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 1 --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1800"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/sub_source16_rule_lr1`.<br>Arguments: `code/arms/wave140_e2a.txt:3`. | `sub_source16_ruleA` | `sub_source16_rule_lr1` |
| <a id="run-1804"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/sub_source16_rnd_lr1`.<br>Arguments: `code/arms/wave140_e2a.txt:7`. | `sub_source16_rndA` | `sub_source16_rnd_lr1` |
| <a id="run-1823"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/sub_random16_rule_lr1`.<br>Arguments: `code/arms/wave140_e2c.txt:3`. | `sub_random16_ruleA` | `sub_random16_rule_lr1` |
| <a id="run-1826"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/sub_random16_rnd_lr1`.<br>Arguments: `code/arms/wave140_e2c.txt:6`. | `sub_random16_rndA` | `sub_random16_rnd_lr1` |
| <a id="run-1833"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/sub_interior16_rule_lr1`.<br>Arguments: `code/arms/wave140_e2d.txt:3`. | `sub_interior16_ruleA` | `sub_interior16_rule_lr1` |
| <a id="run-1836"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/sub_interior16_rnd_lr1`.<br>Arguments: `code/arms/wave140_e2d.txt:6`. | `sub_interior16_rndA` | `sub_interior16_rnd_lr1` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base" --steps 300 --warmup 10 --ref matched --tail 1 --held-every 0 --tok-per-step 5120 --lr 1e-5 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 1 --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1801"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/sub_source64_rule_lr1`.<br>Arguments: `code/arms/wave140_e2a.txt:4`. | `sub_source64_ruleA` | `sub_source64_rule_lr1` |
| <a id="run-1805"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/sub_source64_rnd_lr1`.<br>Arguments: `code/arms/wave140_e2a.txt:8`. | `sub_source64_rndA` | `sub_source64_rnd_lr1` |

<a id="run-1806"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/genH_v7e2a_1`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "sub_source1_rule_lr1=model:$NTDIFF_ROOT/runs/consume/sub_source1_rule_lr1/ckpt+sub_source4_rule_lr1=model:$NTDIFF_ROOT/runs/consume/sub_source4_rule_lr1/ckpt+sub_source16_rule_lr1=model:$NTDIFF_ROOT/runs/consume/sub_source16_rule_lr1/ckpt+sub_source64_rule_lr1=model:$NTDIFF_ROOT/runs/consume/sub_source64_rule_lr1/ckpt+sub_source1_rnd_lr1=model:$NTDIFF_ROOT/runs/consume/sub_source1_rnd_lr1/ckpt+sub_source4_rnd_lr1=model:$NTDIFF_ROOT/runs/consume/sub_source4_rnd_lr1/ckpt" --facts facts_ruleH.json --out "$NTDIFF_ROOT/runs/py/genH_v7e2a_1"
```

<a id="run-1807"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/genH_v7e2a_2`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "sub_source16_rnd_lr1=model:$NTDIFF_ROOT/runs/consume/sub_source16_rnd_lr1/ckpt+sub_source64_rnd_lr1=model:$NTDIFF_ROOT/runs/consume/sub_source64_rnd_lr1/ckpt" --facts facts_ruleH.json --out "$NTDIFF_ROOT/runs/py/genH_v7e2a_2"
```

<a id="run-1809"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_v7e2a_r1/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "sub_source1_rule_lr1=$NTDIFF_ROOT/runs/consume/sub_source1_rule_lr1/ckpt+sub_source4_rule_lr1=$NTDIFF_ROOT/runs/consume/sub_source4_rule_lr1/ckpt+sub_source16_rule_lr1=$NTDIFF_ROOT/runs/consume/sub_source16_rule_lr1/ckpt+sub_source64_rule_lr1=$NTDIFF_ROOT/runs/consume/sub_source64_rule_lr1/ckpt" --facts facts_rule.json --out "$NTDIFF_ROOT/runs/py/efE_v7e2a_r1/evals.json"
```

<a id="run-1810"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_v7e2a_d2/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "sub_source1_rnd_lr1=$NTDIFF_ROOT/runs/consume/sub_source1_rnd_lr1/ckpt+sub_source4_rnd_lr1=$NTDIFF_ROOT/runs/consume/sub_source4_rnd_lr1/ckpt+sub_source16_rnd_lr1=$NTDIFF_ROOT/runs/consume/sub_source16_rnd_lr1/ckpt+sub_source64_rnd_lr1=$NTDIFF_ROOT/runs/consume/sub_source64_rnd_lr1/ckpt" --facts facts_rnd.json --out "$NTDIFF_ROOT/runs/py/efE_v7e2a_d2/evals.json"
```

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base" --steps 300 --warmup 10 --ref matched --tail 1 --held-every 0 --tok-per-step 80 --lr 3e-5 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 1 --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1811"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/sub_source1_rule_lr3`.<br>Arguments: `code/arms/wave140_e2b.txt:1`. | `sub_source1_ruleA` | `sub_source1_rule_lr3` |
| <a id="run-1814"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/sub_source1_rnd_lr3`.<br>Arguments: `code/arms/wave140_e2b.txt:4`. | `sub_source1_rndA` | `sub_source1_rnd_lr3` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base" --steps 300 --warmup 10 --ref matched --tail 1 --held-every 0 --tok-per-step 320 --lr 3e-5 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 1 --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1812"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/sub_source4_rule_lr3`.<br>Arguments: `code/arms/wave140_e2b.txt:2`. | `sub_source4_ruleA` | `sub_source4_rule_lr3` |
| <a id="run-1815"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/sub_source4_rnd_lr3`.<br>Arguments: `code/arms/wave140_e2b.txt:5`. | `sub_source4_rndA` | `sub_source4_rnd_lr3` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base" --steps 300 --warmup 10 --ref matched --tail 1 --held-every 0 --tok-per-step 1280 --lr 3e-5 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 1 --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1813"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/sub_source16_rule_lr3`.<br>Arguments: `code/arms/wave140_e2b.txt:3`. | `sub_source16_ruleA` | `sub_source16_rule_lr3` |
| <a id="run-1816"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/sub_source16_rnd_lr3`.<br>Arguments: `code/arms/wave140_e2b.txt:6`. | `sub_source16_rndA` | `sub_source16_rnd_lr3` |

<a id="run-1817"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/genH_v7e2b_1`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "sub_source1_rule_lr3=model:$NTDIFF_ROOT/runs/consume/sub_source1_rule_lr3/ckpt+sub_source4_rule_lr3=model:$NTDIFF_ROOT/runs/consume/sub_source4_rule_lr3/ckpt+sub_source16_rule_lr3=model:$NTDIFF_ROOT/runs/consume/sub_source16_rule_lr3/ckpt+sub_source1_rnd_lr3=model:$NTDIFF_ROOT/runs/consume/sub_source1_rnd_lr3/ckpt+sub_source4_rnd_lr3=model:$NTDIFF_ROOT/runs/consume/sub_source4_rnd_lr3/ckpt+sub_source16_rnd_lr3=model:$NTDIFF_ROOT/runs/consume/sub_source16_rnd_lr3/ckpt" --facts facts_ruleH.json --out "$NTDIFF_ROOT/runs/py/genH_v7e2b_1"
```

**Repeated command — one run per table row.**

```bash
python -m ntdiff.eval.facts --dirs "$NTDIFF_ROOT/runs/py/${RUN_1}" --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1818"></a> **rule_eval.py** — writes `$NTDIFF_ROOT/runs/py/rule_eval_v7e2b`. | `genH_v7e2b_1` | `rule_eval_v7e2b` |
| <a id="run-1828"></a> **rule_eval.py** — writes `$NTDIFF_ROOT/runs/py/rule_eval_v7e2c`. | `genH_v7e2c_1` | `rule_eval_v7e2c` |
| <a id="run-1838"></a> **rule_eval.py** — writes `$NTDIFF_ROOT/runs/py/rule_eval_v7e2d`. | `genH_v7e2d_1` | `rule_eval_v7e2d` |

<a id="run-1819"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_v7e2b_rz/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "sub_source1_rule_lr3=$NTDIFF_ROOT/runs/consume/sub_source1_rule_lr3/ckpt+sub_source4_rule_lr3=$NTDIFF_ROOT/runs/consume/sub_source4_rule_lr3/ckpt+sub_source16_rule_lr3=$NTDIFF_ROOT/runs/consume/sub_source16_rule_lr3/ckpt" --facts facts_rule.json --out "$NTDIFF_ROOT/runs/py/efE_v7e2b_rz/evals.json"
```

<a id="run-1820"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_v7e2b_dz/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "sub_source1_rnd_lr3=$NTDIFF_ROOT/runs/consume/sub_source1_rnd_lr3/ckpt+sub_source4_rnd_lr3=$NTDIFF_ROOT/runs/consume/sub_source4_rnd_lr3/ckpt+sub_source16_rnd_lr3=$NTDIFF_ROOT/runs/consume/sub_source16_rnd_lr3/ckpt" --facts facts_rnd.json --out "$NTDIFF_ROOT/runs/py/efE_v7e2b_dz/evals.json"
```

<a id="run-1827"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/genH_v7e2c_1`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "sub_random1_rule_lr1=model:$NTDIFF_ROOT/runs/consume/sub_random1_rule_lr1/ckpt+sub_random4_rule_lr1=model:$NTDIFF_ROOT/runs/consume/sub_random4_rule_lr1/ckpt+sub_random16_rule_lr1=model:$NTDIFF_ROOT/runs/consume/sub_random16_rule_lr1/ckpt+sub_random1_rnd_lr1=model:$NTDIFF_ROOT/runs/consume/sub_random1_rnd_lr1/ckpt+sub_random4_rnd_lr1=model:$NTDIFF_ROOT/runs/consume/sub_random4_rnd_lr1/ckpt+sub_random16_rnd_lr1=model:$NTDIFF_ROOT/runs/consume/sub_random16_rnd_lr1/ckpt" --facts facts_ruleH.json --out "$NTDIFF_ROOT/runs/py/genH_v7e2c_1"
```

<a id="run-1829"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_v7e2c_rz/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "sub_random1_rule_lr1=$NTDIFF_ROOT/runs/consume/sub_random1_rule_lr1/ckpt+sub_random4_rule_lr1=$NTDIFF_ROOT/runs/consume/sub_random4_rule_lr1/ckpt+sub_random16_rule_lr1=$NTDIFF_ROOT/runs/consume/sub_random16_rule_lr1/ckpt" --facts facts_rule.json --out "$NTDIFF_ROOT/runs/py/efE_v7e2c_rz/evals.json"
```

<a id="run-1830"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_v7e2c_dz/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "sub_random1_rnd_lr1=$NTDIFF_ROOT/runs/consume/sub_random1_rnd_lr1/ckpt+sub_random4_rnd_lr1=$NTDIFF_ROOT/runs/consume/sub_random4_rnd_lr1/ckpt+sub_random16_rnd_lr1=$NTDIFF_ROOT/runs/consume/sub_random16_rnd_lr1/ckpt" --facts facts_rnd.json --out "$NTDIFF_ROOT/runs/py/efE_v7e2c_dz/evals.json"
```

<a id="run-1837"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/genH_v7e2d_1`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "sub_interior1_rule_lr1=model:$NTDIFF_ROOT/runs/consume/sub_interior1_rule_lr1/ckpt+sub_interior4_rule_lr1=model:$NTDIFF_ROOT/runs/consume/sub_interior4_rule_lr1/ckpt+sub_interior16_rule_lr1=model:$NTDIFF_ROOT/runs/consume/sub_interior16_rule_lr1/ckpt+sub_interior1_rnd_lr1=model:$NTDIFF_ROOT/runs/consume/sub_interior1_rnd_lr1/ckpt+sub_interior4_rnd_lr1=model:$NTDIFF_ROOT/runs/consume/sub_interior4_rnd_lr1/ckpt+sub_interior16_rnd_lr1=model:$NTDIFF_ROOT/runs/consume/sub_interior16_rnd_lr1/ckpt" --facts facts_ruleH.json --out "$NTDIFF_ROOT/runs/py/genH_v7e2d_1"
```

<a id="run-1839"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_v7e2d_rz/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "sub_interior1_rule_lr1=$NTDIFF_ROOT/runs/consume/sub_interior1_rule_lr1/ckpt+sub_interior4_rule_lr1=$NTDIFF_ROOT/runs/consume/sub_interior4_rule_lr1/ckpt+sub_interior16_rule_lr1=$NTDIFF_ROOT/runs/consume/sub_interior16_rule_lr1/ckpt" --facts facts_rule.json --out "$NTDIFF_ROOT/runs/py/efE_v7e2d_rz/evals.json"
```

<a id="run-1840"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_v7e2d_dz/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "sub_interior1_rnd_lr1=$NTDIFF_ROOT/runs/consume/sub_interior1_rnd_lr1/ckpt+sub_interior4_rnd_lr1=$NTDIFF_ROOT/runs/consume/sub_interior4_rnd_lr1/ckpt+sub_interior16_rnd_lr1=$NTDIFF_ROOT/runs/consume/sub_interior16_rnd_lr1/ckpt" --facts facts_rnd.json --out "$NTDIFF_ROOT/runs/py/efE_v7e2d_dz/evals.json"
```

</details>

<details>
<summary>ops/v7b_rest2_cluster.sh — 26 commands</summary>

<a id="run-1841"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_v7e2c_rz/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "sub_random1_rule_lr1=$NTDIFF_ROOT/runs/consume/sub_random1_rule_lr1/ckpt+sub_random4_rule_lr1=$NTDIFF_ROOT/runs/consume/sub_random4_rule_lr1/ckpt+sub_random16_rule_lr1=$NTDIFF_ROOT/runs/consume/sub_random16_rule_lr1/ckpt" --facts facts_rule.json --out "$NTDIFF_ROOT/runs/py/efE_v7e2c_rz/evals.json"
```

<a id="run-1842"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_v7e2c_dz/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "sub_random1_rnd_lr1=$NTDIFF_ROOT/runs/consume/sub_random1_rnd_lr1/ckpt+sub_random4_rnd_lr1=$NTDIFF_ROOT/runs/consume/sub_random4_rnd_lr1/ckpt+sub_random16_rnd_lr1=$NTDIFF_ROOT/runs/consume/sub_random16_rnd_lr1/ckpt" --facts facts_rnd.json --out "$NTDIFF_ROOT/runs/py/efE_v7e2c_dz/evals.json"
```

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base" --steps 300 --warmup 10 --ref matched --tail 1 --held-every 0 --tok-per-step 80 --lr 1e-5 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 1 --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1843"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/sub_interior1_rule_lr1`.<br>Arguments: `code/arms/wave140_e2d.txt:1`. | `sub_interior1_ruleA` | `sub_interior1_rule_lr1` |
| <a id="run-1846"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/sub_interior1_rnd_lr1`.<br>Arguments: `code/arms/wave140_e2d.txt:4`. | `sub_interior1_rndA` | `sub_interior1_rnd_lr1` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base" --steps 300 --warmup 10 --ref matched --tail 1 --held-every 0 --tok-per-step 320 --lr 1e-5 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 1 --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1844"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/sub_interior4_rule_lr1`.<br>Arguments: `code/arms/wave140_e2d.txt:2`. | `sub_interior4_ruleA` | `sub_interior4_rule_lr1` |
| <a id="run-1847"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/sub_interior4_rnd_lr1`.<br>Arguments: `code/arms/wave140_e2d.txt:5`. | `sub_interior4_rndA` | `sub_interior4_rnd_lr1` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base" --steps 300 --warmup 10 --ref matched --tail 1 --held-every 0 --tok-per-step 1280 --lr 1e-5 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 1 --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1845"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/sub_interior16_rule_lr1`.<br>Arguments: `code/arms/wave140_e2d.txt:3`. | `sub_interior16_ruleA` | `sub_interior16_rule_lr1` |
| <a id="run-1848"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/sub_interior16_rnd_lr1`.<br>Arguments: `code/arms/wave140_e2d.txt:6`. | `sub_interior16_rndA` | `sub_interior16_rnd_lr1` |

<a id="run-1849"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/genH_v7e2d_1`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "sub_interior1_rule_lr1=model:$NTDIFF_ROOT/runs/consume/sub_interior1_rule_lr1/ckpt+sub_interior4_rule_lr1=model:$NTDIFF_ROOT/runs/consume/sub_interior4_rule_lr1/ckpt+sub_interior16_rule_lr1=model:$NTDIFF_ROOT/runs/consume/sub_interior16_rule_lr1/ckpt+sub_interior1_rnd_lr1=model:$NTDIFF_ROOT/runs/consume/sub_interior1_rnd_lr1/ckpt+sub_interior4_rnd_lr1=model:$NTDIFF_ROOT/runs/consume/sub_interior4_rnd_lr1/ckpt+sub_interior16_rnd_lr1=model:$NTDIFF_ROOT/runs/consume/sub_interior16_rnd_lr1/ckpt" --facts facts_ruleH.json --out "$NTDIFF_ROOT/runs/py/genH_v7e2d_1"
```

<a id="run-1850"></a>
**rule_eval.py** — writes `$NTDIFF_ROOT/runs/py/rule_eval_v7e2d`.

```bash
python -m ntdiff.eval.facts --dirs "$NTDIFF_ROOT/runs/py/genH_v7e2d_1" --out "$NTDIFF_ROOT/runs/py/rule_eval_v7e2d"
```

<a id="run-1851"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_v7e2d_rz/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "sub_interior1_rule_lr1=$NTDIFF_ROOT/runs/consume/sub_interior1_rule_lr1/ckpt+sub_interior4_rule_lr1=$NTDIFF_ROOT/runs/consume/sub_interior4_rule_lr1/ckpt+sub_interior16_rule_lr1=$NTDIFF_ROOT/runs/consume/sub_interior16_rule_lr1/ckpt" --facts facts_rule.json --out "$NTDIFF_ROOT/runs/py/efE_v7e2d_rz/evals.json"
```

<a id="run-1852"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_v7e2d_dz/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "sub_interior1_rnd_lr1=$NTDIFF_ROOT/runs/consume/sub_interior1_rnd_lr1/ckpt+sub_interior4_rnd_lr1=$NTDIFF_ROOT/runs/consume/sub_interior4_rnd_lr1/ckpt+sub_interior16_rnd_lr1=$NTDIFF_ROOT/runs/consume/sub_interior16_rnd_lr1/ckpt" --facts facts_rnd.json --out "$NTDIFF_ROOT/runs/py/efE_v7e2d_dz/evals.json"
```

**Repeated command — one run per table row.**

```bash
python "$EXPERIMENTS/reading/ablate_targets.py" --src "$NTDIFF_ROOT/runs/py/${RUN_1}" --tok "$NTDIFF_ROOT/models/base" --mode only --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1853"></a> **ablate_targets.py** — writes `$NTDIFF_ROOT/runs/py/abk_raw_ruleA`. | `rld_raw_ruleA` | `abk_raw_ruleA` |
| <a id="run-1854"></a> **ablate_targets.py** — writes `$NTDIFF_ROOT/runs/py/abk_tvfd_ruleA`. | `tvfd_ruleA` | `abk_tvfd_ruleA` |
| <a id="run-1856"></a> **ablate_targets.py** — writes `$NTDIFF_ROOT/runs/py/abk_raw_rndA`. | `rld_raw_rndA` | `abk_raw_rndA` |
| <a id="run-1857"></a> **ablate_targets.py** — writes `$NTDIFF_ROOT/runs/py/abk_tvfd_rndA`. | `tvfd_rndA` | `abk_tvfd_rndA` |

**Repeated command — one run per table row.**

```bash
python "$EXPERIMENTS/reading/ablate_targets.py" --src "$NTDIFF_ROOT/runs/py/${RUN_1}" --tok "$NTDIFF_ROOT/models/olmo1b" --mode only --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1855"></a> **ablate_targets.py** — writes `$NTDIFF_ROOT/runs/py/abok_raw_ruleA`. | `xf_olmo1b_raw_ruleA` | `abok_raw_ruleA` |
| <a id="run-1858"></a> **ablate_targets.py** — writes `$NTDIFF_ROOT/runs/py/abok_raw_rndA`. | `xf_olmo1b_raw_rndA` | `abok_raw_rndA` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base" --steps 300 --tok-per-step 32768 --lr 1e-5 --warmup 10 --ref matched --segment-steps 150 --tail 1 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 1 --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1859"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/abk_raw_rule_08`.<br>Arguments: `code/arms/wave141_abk.txt:1`. | `abk_raw_ruleA` | `abk_raw_rule_08` |
| <a id="run-1860"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/abk_raw_rnd_08`.<br>Arguments: `code/arms/wave141_abk.txt:2`. | `abk_raw_rndA` | `abk_raw_rnd_08` |
| <a id="run-1861"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/abk_tvfd_rule_08`.<br>Arguments: `code/arms/wave141_abk.txt:3`. | `abk_tvfd_ruleA` | `abk_tvfd_rule_08` |
| <a id="run-1862"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/abk_tvfd_rnd_08`.<br>Arguments: `code/arms/wave141_abk.txt:4`. | `abk_tvfd_rndA` | `abk_tvfd_rnd_08` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/olmo1b" --steps 300 --tok-per-step 32768 --lr 1e-5 --warmup 10 --mb-tok 8192 --ref matched --tail 1 --segment-steps 150 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 1 --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1863"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/abok_raw_rule`.<br>Arguments: `code/arms/wave141_abk.txt:5`. | `abok_raw_ruleA` | `abok_raw_rule` |
| <a id="run-1864"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/abok_raw_rnd`.<br>Arguments: `code/arms/wave141_abk.txt:6`. | `abok_raw_rndA` | `abok_raw_rnd` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.eval.facts --dirs "$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_2}" --out "$NTDIFF_ROOT/runs/py/${RUN_3}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `RUN_3` |
|---|---|---|---|
| <a id="run-1865"></a> **rule_eval.py** — writes `$NTDIFF_ROOT/runs/py/rule_eval_v7abkq`. | `genH_v7abkq_1` | `genH_v7abkq_0` | `rule_eval_v7abkq` |
| <a id="run-1866"></a> **rule_eval.py** — writes `$NTDIFF_ROOT/runs/py/rule_eval_v7abko`. | `genH_v7abko_1` | `genH_v7abko_0` | `rule_eval_v7abko` |

</details>

<details>
<summary>ops/v7b_e2_cluster.sh — 77 commands</summary>

**Repeated command — one run per table row.**

```bash
python -m ntdiff.file.subset --src "$NTDIFF_ROOT/runs/py/${RUN_1}" --k 1 --sel source --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1867"></a> **subset_file.py** — writes `$NTDIFF_ROOT/runs/py/sub_source1_ruleA`. | `rld_raw_ruleA` | `sub_source1_ruleA` |
| <a id="run-1877"></a> **subset_file.py** — writes `$NTDIFF_ROOT/runs/py/sub_source1_rndA`. | `rld_raw_rndA` | `sub_source1_rndA` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.file.subset --src "$NTDIFF_ROOT/runs/py/${RUN_1}" --k 4 --sel source --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1868"></a> **subset_file.py** — writes `$NTDIFF_ROOT/runs/py/sub_source4_ruleA`. | `rld_raw_ruleA` | `sub_source4_ruleA` |
| <a id="run-1878"></a> **subset_file.py** — writes `$NTDIFF_ROOT/runs/py/sub_source4_rndA`. | `rld_raw_rndA` | `sub_source4_rndA` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.file.subset --src "$NTDIFF_ROOT/runs/py/${RUN_1}" --k 16 --sel source --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1869"></a> **subset_file.py** — writes `$NTDIFF_ROOT/runs/py/sub_source16_ruleA`. | `rld_raw_ruleA` | `sub_source16_ruleA` |
| <a id="run-1879"></a> **subset_file.py** — writes `$NTDIFF_ROOT/runs/py/sub_source16_rndA`. | `rld_raw_rndA` | `sub_source16_rndA` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.file.subset --src "$NTDIFF_ROOT/runs/py/${RUN_1}" --k 64 --sel source --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1870"></a> **subset_file.py** — writes `$NTDIFF_ROOT/runs/py/sub_source64_ruleA`. | `rld_raw_ruleA` | `sub_source64_ruleA` |
| <a id="run-1880"></a> **subset_file.py** — writes `$NTDIFF_ROOT/runs/py/sub_source64_rndA`. | `rld_raw_rndA` | `sub_source64_rndA` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.file.subset --src "$NTDIFF_ROOT/runs/py/${RUN_1}" --k 1 --sel random --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1871"></a> **subset_file.py** — writes `$NTDIFF_ROOT/runs/py/sub_random1_ruleA`. | `rld_raw_ruleA` | `sub_random1_ruleA` |
| <a id="run-1881"></a> **subset_file.py** — writes `$NTDIFF_ROOT/runs/py/sub_random1_rndA`. | `rld_raw_rndA` | `sub_random1_rndA` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.file.subset --src "$NTDIFF_ROOT/runs/py/${RUN_1}" --k 4 --sel random --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1872"></a> **subset_file.py** — writes `$NTDIFF_ROOT/runs/py/sub_random4_ruleA`. | `rld_raw_ruleA` | `sub_random4_ruleA` |
| <a id="run-1882"></a> **subset_file.py** — writes `$NTDIFF_ROOT/runs/py/sub_random4_rndA`. | `rld_raw_rndA` | `sub_random4_rndA` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.file.subset --src "$NTDIFF_ROOT/runs/py/${RUN_1}" --k 16 --sel random --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1873"></a> **subset_file.py** — writes `$NTDIFF_ROOT/runs/py/sub_random16_ruleA`. | `rld_raw_ruleA` | `sub_random16_ruleA` |
| <a id="run-1883"></a> **subset_file.py** — writes `$NTDIFF_ROOT/runs/py/sub_random16_rndA`. | `rld_raw_rndA` | `sub_random16_rndA` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.file.subset --src "$NTDIFF_ROOT/runs/py/${RUN_1}" --k 1 --sel interior --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1874"></a> **subset_file.py** — writes `$NTDIFF_ROOT/runs/py/sub_interior1_ruleA`. | `rld_raw_ruleA` | `sub_interior1_ruleA` |
| <a id="run-1884"></a> **subset_file.py** — writes `$NTDIFF_ROOT/runs/py/sub_interior1_rndA`. | `rld_raw_rndA` | `sub_interior1_rndA` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.file.subset --src "$NTDIFF_ROOT/runs/py/${RUN_1}" --k 4 --sel interior --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1875"></a> **subset_file.py** — writes `$NTDIFF_ROOT/runs/py/sub_interior4_ruleA`. | `rld_raw_ruleA` | `sub_interior4_ruleA` |
| <a id="run-1885"></a> **subset_file.py** — writes `$NTDIFF_ROOT/runs/py/sub_interior4_rndA`. | `rld_raw_rndA` | `sub_interior4_rndA` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.file.subset --src "$NTDIFF_ROOT/runs/py/${RUN_1}" --k 16 --sel interior --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1876"></a> **subset_file.py** — writes `$NTDIFF_ROOT/runs/py/sub_interior16_ruleA`. | `rld_raw_ruleA` | `sub_interior16_ruleA` |
| <a id="run-1886"></a> **subset_file.py** — writes `$NTDIFF_ROOT/runs/py/sub_interior16_rndA`. | `rld_raw_rndA` | `sub_interior16_rndA` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base" --steps 300 --warmup 10 --ref matched --tail 1 --held-every 0 --tok-per-step 80 --lr 1e-5 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 1 --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1887"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/sub_source1_rule_lr1`.<br>Arguments: `code/arms/wave140_e2a.txt:1`. | `sub_source1_ruleA` | `sub_source1_rule_lr1` |
| <a id="run-1891"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/sub_source1_rnd_lr1`.<br>Arguments: `code/arms/wave140_e2a.txt:5`. | `sub_source1_rndA` | `sub_source1_rnd_lr1` |
| <a id="run-1910"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/sub_random1_rule_lr1`.<br>Arguments: `code/arms/wave140_e2c.txt:1`. | `sub_random1_ruleA` | `sub_random1_rule_lr1` |
| <a id="run-1913"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/sub_random1_rnd_lr1`.<br>Arguments: `code/arms/wave140_e2c.txt:4`. | `sub_random1_rndA` | `sub_random1_rnd_lr1` |
| <a id="run-1920"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/sub_interior1_rule_lr1`.<br>Arguments: `code/arms/wave140_e2d.txt:1`. | `sub_interior1_ruleA` | `sub_interior1_rule_lr1` |
| <a id="run-1923"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/sub_interior1_rnd_lr1`.<br>Arguments: `code/arms/wave140_e2d.txt:4`. | `sub_interior1_rndA` | `sub_interior1_rnd_lr1` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base" --steps 300 --warmup 10 --ref matched --tail 1 --held-every 0 --tok-per-step 320 --lr 1e-5 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 1 --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1888"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/sub_source4_rule_lr1`.<br>Arguments: `code/arms/wave140_e2a.txt:2`. | `sub_source4_ruleA` | `sub_source4_rule_lr1` |
| <a id="run-1892"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/sub_source4_rnd_lr1`.<br>Arguments: `code/arms/wave140_e2a.txt:6`. | `sub_source4_rndA` | `sub_source4_rnd_lr1` |
| <a id="run-1911"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/sub_random4_rule_lr1`.<br>Arguments: `code/arms/wave140_e2c.txt:2`. | `sub_random4_ruleA` | `sub_random4_rule_lr1` |
| <a id="run-1914"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/sub_random4_rnd_lr1`.<br>Arguments: `code/arms/wave140_e2c.txt:5`. | `sub_random4_rndA` | `sub_random4_rnd_lr1` |
| <a id="run-1921"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/sub_interior4_rule_lr1`.<br>Arguments: `code/arms/wave140_e2d.txt:2`. | `sub_interior4_ruleA` | `sub_interior4_rule_lr1` |
| <a id="run-1924"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/sub_interior4_rnd_lr1`.<br>Arguments: `code/arms/wave140_e2d.txt:5`. | `sub_interior4_rndA` | `sub_interior4_rnd_lr1` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base" --steps 300 --warmup 10 --ref matched --tail 1 --held-every 0 --tok-per-step 1280 --lr 1e-5 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 1 --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1889"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/sub_source16_rule_lr1`.<br>Arguments: `code/arms/wave140_e2a.txt:3`. | `sub_source16_ruleA` | `sub_source16_rule_lr1` |
| <a id="run-1893"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/sub_source16_rnd_lr1`.<br>Arguments: `code/arms/wave140_e2a.txt:7`. | `sub_source16_rndA` | `sub_source16_rnd_lr1` |
| <a id="run-1912"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/sub_random16_rule_lr1`.<br>Arguments: `code/arms/wave140_e2c.txt:3`. | `sub_random16_ruleA` | `sub_random16_rule_lr1` |
| <a id="run-1915"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/sub_random16_rnd_lr1`.<br>Arguments: `code/arms/wave140_e2c.txt:6`. | `sub_random16_rndA` | `sub_random16_rnd_lr1` |
| <a id="run-1922"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/sub_interior16_rule_lr1`.<br>Arguments: `code/arms/wave140_e2d.txt:3`. | `sub_interior16_ruleA` | `sub_interior16_rule_lr1` |
| <a id="run-1925"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/sub_interior16_rnd_lr1`.<br>Arguments: `code/arms/wave140_e2d.txt:6`. | `sub_interior16_rndA` | `sub_interior16_rnd_lr1` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base" --steps 300 --warmup 10 --ref matched --tail 1 --held-every 0 --tok-per-step 5120 --lr 1e-5 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 1 --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1890"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/sub_source64_rule_lr1`.<br>Arguments: `code/arms/wave140_e2a.txt:4`. | `sub_source64_ruleA` | `sub_source64_rule_lr1` |
| <a id="run-1894"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/sub_source64_rnd_lr1`.<br>Arguments: `code/arms/wave140_e2a.txt:8`. | `sub_source64_rndA` | `sub_source64_rnd_lr1` |

<a id="run-1895"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/genH_v7e2a_1`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "sub_source1_rule_lr1=model:$NTDIFF_ROOT/runs/consume/sub_source1_rule_lr1/ckpt+sub_source4_rule_lr1=model:$NTDIFF_ROOT/runs/consume/sub_source4_rule_lr1/ckpt+sub_source16_rule_lr1=model:$NTDIFF_ROOT/runs/consume/sub_source16_rule_lr1/ckpt+sub_source64_rule_lr1=model:$NTDIFF_ROOT/runs/consume/sub_source64_rule_lr1/ckpt+sub_source1_rnd_lr1=model:$NTDIFF_ROOT/runs/consume/sub_source1_rnd_lr1/ckpt+sub_source4_rnd_lr1=model:$NTDIFF_ROOT/runs/consume/sub_source4_rnd_lr1/ckpt" --facts facts_ruleH.json --out "$NTDIFF_ROOT/runs/py/genH_v7e2a_1"
```

<a id="run-1896"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/genH_v7e2a_2`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "sub_source16_rnd_lr1=model:$NTDIFF_ROOT/runs/consume/sub_source16_rnd_lr1/ckpt+sub_source64_rnd_lr1=model:$NTDIFF_ROOT/runs/consume/sub_source64_rnd_lr1/ckpt" --facts facts_ruleH.json --out "$NTDIFF_ROOT/runs/py/genH_v7e2a_2"
```

**Repeated command — one run per table row.**

```bash
python -m ntdiff.eval.facts --dirs "$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_2}" --out "$NTDIFF_ROOT/runs/py/${RUN_3}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `RUN_3` |
|---|---|---|---|
| <a id="run-1897"></a> **rule_eval.py** — writes `$NTDIFF_ROOT/runs/py/rule_eval_v7e2a`. | `genH_v7e2a_1` | `genH_v7e2a_2` | `rule_eval_v7e2a` |
| <a id="run-1942"></a> **rule_eval.py** — writes `$NTDIFF_ROOT/runs/py/rule_eval_v7abkq`. | `genH_v7abkq_1` | `genH_v7abkq_0` | `rule_eval_v7abkq` |
| <a id="run-1943"></a> **rule_eval.py** — writes `$NTDIFF_ROOT/runs/py/rule_eval_v7abko`. | `genH_v7abko_1` | `genH_v7abko_0` | `rule_eval_v7abko` |

<a id="run-1898"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_v7e2a_r1/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "sub_source1_rule_lr1=$NTDIFF_ROOT/runs/consume/sub_source1_rule_lr1/ckpt+sub_source4_rule_lr1=$NTDIFF_ROOT/runs/consume/sub_source4_rule_lr1/ckpt+sub_source16_rule_lr1=$NTDIFF_ROOT/runs/consume/sub_source16_rule_lr1/ckpt+sub_source64_rule_lr1=$NTDIFF_ROOT/runs/consume/sub_source64_rule_lr1/ckpt" --facts facts_rule.json --out "$NTDIFF_ROOT/runs/py/efE_v7e2a_r1/evals.json"
```

<a id="run-1899"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_v7e2a_d2/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "sub_source1_rnd_lr1=$NTDIFF_ROOT/runs/consume/sub_source1_rnd_lr1/ckpt+sub_source4_rnd_lr1=$NTDIFF_ROOT/runs/consume/sub_source4_rnd_lr1/ckpt+sub_source16_rnd_lr1=$NTDIFF_ROOT/runs/consume/sub_source16_rnd_lr1/ckpt+sub_source64_rnd_lr1=$NTDIFF_ROOT/runs/consume/sub_source64_rnd_lr1/ckpt" --facts facts_rnd.json --out "$NTDIFF_ROOT/runs/py/efE_v7e2a_d2/evals.json"
```

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base" --steps 300 --warmup 10 --ref matched --tail 1 --held-every 0 --tok-per-step 80 --lr 3e-5 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 1 --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1900"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/sub_source1_rule_lr3`.<br>Arguments: `code/arms/wave140_e2b.txt:1`. | `sub_source1_ruleA` | `sub_source1_rule_lr3` |
| <a id="run-1903"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/sub_source1_rnd_lr3`.<br>Arguments: `code/arms/wave140_e2b.txt:4`. | `sub_source1_rndA` | `sub_source1_rnd_lr3` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base" --steps 300 --warmup 10 --ref matched --tail 1 --held-every 0 --tok-per-step 320 --lr 3e-5 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 1 --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1901"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/sub_source4_rule_lr3`.<br>Arguments: `code/arms/wave140_e2b.txt:2`. | `sub_source4_ruleA` | `sub_source4_rule_lr3` |
| <a id="run-1904"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/sub_source4_rnd_lr3`.<br>Arguments: `code/arms/wave140_e2b.txt:5`. | `sub_source4_rndA` | `sub_source4_rnd_lr3` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base" --steps 300 --warmup 10 --ref matched --tail 1 --held-every 0 --tok-per-step 1280 --lr 3e-5 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 1 --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1902"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/sub_source16_rule_lr3`.<br>Arguments: `code/arms/wave140_e2b.txt:3`. | `sub_source16_ruleA` | `sub_source16_rule_lr3` |
| <a id="run-1905"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/sub_source16_rnd_lr3`.<br>Arguments: `code/arms/wave140_e2b.txt:6`. | `sub_source16_rndA` | `sub_source16_rnd_lr3` |

<a id="run-1906"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/genH_v7e2b_1`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "sub_source1_rule_lr3=model:$NTDIFF_ROOT/runs/consume/sub_source1_rule_lr3/ckpt+sub_source4_rule_lr3=model:$NTDIFF_ROOT/runs/consume/sub_source4_rule_lr3/ckpt+sub_source16_rule_lr3=model:$NTDIFF_ROOT/runs/consume/sub_source16_rule_lr3/ckpt+sub_source1_rnd_lr3=model:$NTDIFF_ROOT/runs/consume/sub_source1_rnd_lr3/ckpt+sub_source4_rnd_lr3=model:$NTDIFF_ROOT/runs/consume/sub_source4_rnd_lr3/ckpt+sub_source16_rnd_lr3=model:$NTDIFF_ROOT/runs/consume/sub_source16_rnd_lr3/ckpt" --facts facts_ruleH.json --out "$NTDIFF_ROOT/runs/py/genH_v7e2b_1"
```

**Repeated command — one run per table row.**

```bash
python -m ntdiff.eval.facts --dirs "$NTDIFF_ROOT/runs/py/${RUN_1}" --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1907"></a> **rule_eval.py** — writes `$NTDIFF_ROOT/runs/py/rule_eval_v7e2b`. | `genH_v7e2b_1` | `rule_eval_v7e2b` |
| <a id="run-1917"></a> **rule_eval.py** — writes `$NTDIFF_ROOT/runs/py/rule_eval_v7e2c`. | `genH_v7e2c_1` | `rule_eval_v7e2c` |
| <a id="run-1927"></a> **rule_eval.py** — writes `$NTDIFF_ROOT/runs/py/rule_eval_v7e2d`. | `genH_v7e2d_1` | `rule_eval_v7e2d` |

<a id="run-1908"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_v7e2b_rz/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "sub_source1_rule_lr3=$NTDIFF_ROOT/runs/consume/sub_source1_rule_lr3/ckpt+sub_source4_rule_lr3=$NTDIFF_ROOT/runs/consume/sub_source4_rule_lr3/ckpt+sub_source16_rule_lr3=$NTDIFF_ROOT/runs/consume/sub_source16_rule_lr3/ckpt" --facts facts_rule.json --out "$NTDIFF_ROOT/runs/py/efE_v7e2b_rz/evals.json"
```

<a id="run-1909"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_v7e2b_dz/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "sub_source1_rnd_lr3=$NTDIFF_ROOT/runs/consume/sub_source1_rnd_lr3/ckpt+sub_source4_rnd_lr3=$NTDIFF_ROOT/runs/consume/sub_source4_rnd_lr3/ckpt+sub_source16_rnd_lr3=$NTDIFF_ROOT/runs/consume/sub_source16_rnd_lr3/ckpt" --facts facts_rnd.json --out "$NTDIFF_ROOT/runs/py/efE_v7e2b_dz/evals.json"
```

<a id="run-1916"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/genH_v7e2c_1`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "sub_random1_rule_lr1=model:$NTDIFF_ROOT/runs/consume/sub_random1_rule_lr1/ckpt+sub_random4_rule_lr1=model:$NTDIFF_ROOT/runs/consume/sub_random4_rule_lr1/ckpt+sub_random16_rule_lr1=model:$NTDIFF_ROOT/runs/consume/sub_random16_rule_lr1/ckpt+sub_random1_rnd_lr1=model:$NTDIFF_ROOT/runs/consume/sub_random1_rnd_lr1/ckpt+sub_random4_rnd_lr1=model:$NTDIFF_ROOT/runs/consume/sub_random4_rnd_lr1/ckpt+sub_random16_rnd_lr1=model:$NTDIFF_ROOT/runs/consume/sub_random16_rnd_lr1/ckpt" --facts facts_ruleH.json --out "$NTDIFF_ROOT/runs/py/genH_v7e2c_1"
```

<a id="run-1918"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_v7e2c_rz/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "sub_random1_rule_lr1=$NTDIFF_ROOT/runs/consume/sub_random1_rule_lr1/ckpt+sub_random4_rule_lr1=$NTDIFF_ROOT/runs/consume/sub_random4_rule_lr1/ckpt+sub_random16_rule_lr1=$NTDIFF_ROOT/runs/consume/sub_random16_rule_lr1/ckpt" --facts facts_rule.json --out "$NTDIFF_ROOT/runs/py/efE_v7e2c_rz/evals.json"
```

<a id="run-1919"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_v7e2c_dz/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "sub_random1_rnd_lr1=$NTDIFF_ROOT/runs/consume/sub_random1_rnd_lr1/ckpt+sub_random4_rnd_lr1=$NTDIFF_ROOT/runs/consume/sub_random4_rnd_lr1/ckpt+sub_random16_rnd_lr1=$NTDIFF_ROOT/runs/consume/sub_random16_rnd_lr1/ckpt" --facts facts_rnd.json --out "$NTDIFF_ROOT/runs/py/efE_v7e2c_dz/evals.json"
```

<a id="run-1926"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/genH_v7e2d_1`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "sub_interior1_rule_lr1=model:$NTDIFF_ROOT/runs/consume/sub_interior1_rule_lr1/ckpt+sub_interior4_rule_lr1=model:$NTDIFF_ROOT/runs/consume/sub_interior4_rule_lr1/ckpt+sub_interior16_rule_lr1=model:$NTDIFF_ROOT/runs/consume/sub_interior16_rule_lr1/ckpt+sub_interior1_rnd_lr1=model:$NTDIFF_ROOT/runs/consume/sub_interior1_rnd_lr1/ckpt+sub_interior4_rnd_lr1=model:$NTDIFF_ROOT/runs/consume/sub_interior4_rnd_lr1/ckpt+sub_interior16_rnd_lr1=model:$NTDIFF_ROOT/runs/consume/sub_interior16_rnd_lr1/ckpt" --facts facts_ruleH.json --out "$NTDIFF_ROOT/runs/py/genH_v7e2d_1"
```

<a id="run-1928"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_v7e2d_rz/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "sub_interior1_rule_lr1=$NTDIFF_ROOT/runs/consume/sub_interior1_rule_lr1/ckpt+sub_interior4_rule_lr1=$NTDIFF_ROOT/runs/consume/sub_interior4_rule_lr1/ckpt+sub_interior16_rule_lr1=$NTDIFF_ROOT/runs/consume/sub_interior16_rule_lr1/ckpt" --facts facts_rule.json --out "$NTDIFF_ROOT/runs/py/efE_v7e2d_rz/evals.json"
```

<a id="run-1929"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_v7e2d_dz/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "sub_interior1_rnd_lr1=$NTDIFF_ROOT/runs/consume/sub_interior1_rnd_lr1/ckpt+sub_interior4_rnd_lr1=$NTDIFF_ROOT/runs/consume/sub_interior4_rnd_lr1/ckpt+sub_interior16_rnd_lr1=$NTDIFF_ROOT/runs/consume/sub_interior16_rnd_lr1/ckpt" --facts facts_rnd.json --out "$NTDIFF_ROOT/runs/py/efE_v7e2d_dz/evals.json"
```

**Repeated command — one run per table row.**

```bash
python "$EXPERIMENTS/reading/ablate_targets.py" --src "$NTDIFF_ROOT/runs/py/${RUN_1}" --tok "$NTDIFF_ROOT/models/base" --mode only --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1930"></a> **ablate_targets.py** — writes `$NTDIFF_ROOT/runs/py/abk_raw_ruleA`. | `rld_raw_ruleA` | `abk_raw_ruleA` |
| <a id="run-1931"></a> **ablate_targets.py** — writes `$NTDIFF_ROOT/runs/py/abk_tvfd_ruleA`. | `tvfd_ruleA` | `abk_tvfd_ruleA` |
| <a id="run-1933"></a> **ablate_targets.py** — writes `$NTDIFF_ROOT/runs/py/abk_raw_rndA`. | `rld_raw_rndA` | `abk_raw_rndA` |
| <a id="run-1934"></a> **ablate_targets.py** — writes `$NTDIFF_ROOT/runs/py/abk_tvfd_rndA`. | `tvfd_rndA` | `abk_tvfd_rndA` |

**Repeated command — one run per table row.**

```bash
python "$EXPERIMENTS/reading/ablate_targets.py" --src "$NTDIFF_ROOT/runs/py/${RUN_1}" --tok "$NTDIFF_ROOT/models/olmo1b" --mode only --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1932"></a> **ablate_targets.py** — writes `$NTDIFF_ROOT/runs/py/abok_raw_ruleA`. | `xf_olmo1b_raw_ruleA` | `abok_raw_ruleA` |
| <a id="run-1935"></a> **ablate_targets.py** — writes `$NTDIFF_ROOT/runs/py/abok_raw_rndA`. | `xf_olmo1b_raw_rndA` | `abok_raw_rndA` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base" --steps 300 --tok-per-step 32768 --lr 1e-5 --warmup 10 --ref matched --segment-steps 150 --tail 1 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 1 --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1936"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/abk_raw_rule_08`.<br>Arguments: `code/arms/wave141_abk.txt:1`. | `abk_raw_ruleA` | `abk_raw_rule_08` |
| <a id="run-1937"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/abk_raw_rnd_08`.<br>Arguments: `code/arms/wave141_abk.txt:2`. | `abk_raw_rndA` | `abk_raw_rnd_08` |
| <a id="run-1938"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/abk_tvfd_rule_08`.<br>Arguments: `code/arms/wave141_abk.txt:3`. | `abk_tvfd_ruleA` | `abk_tvfd_rule_08` |
| <a id="run-1939"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/abk_tvfd_rnd_08`.<br>Arguments: `code/arms/wave141_abk.txt:4`. | `abk_tvfd_rndA` | `abk_tvfd_rnd_08` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/olmo1b" --steps 300 --tok-per-step 32768 --lr 1e-5 --warmup 10 --mb-tok 8192 --ref matched --tail 1 --segment-steps 150 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 1 --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1940"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/abok_raw_rule`.<br>Arguments: `code/arms/wave141_abk.txt:5`. | `abok_raw_ruleA` | `abok_raw_rule` |
| <a id="run-1941"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/abok_raw_rnd`.<br>Arguments: `code/arms/wave141_abk.txt:6`. | `abok_raw_rndA` | `abok_raw_rnd` |

</details>

<details>
<summary>ops/textvfile_chain.sh — 28 commands</summary>

<a id="run-2233"></a>
**gen_branches.py** — writes `$NTDIFF_ROOT/runs/py/tvf_gb`.

```bash
python "$EXPERIMENTS/carriers/gen_branches.py" --roots "$NTDIFF_ROOT/runs/py/rl_roots/roots_raw.jsonl" --model "$NTDIFF_ROOT/models/base" --n 80 --max-new 128 --seed 0 --tag b --out "$NTDIFF_ROOT/runs/py/tvf_gb"
```

**Repeated command — one run per table row.**

```bash
python "$EXPERIMENTS/carriers/filter_ban.py" --src "$NTDIFF_ROOT/runs/py/${RUN_1}/gen.jsonl" --roots "$NTDIFF_ROOT/runs/py/${RUN_2}/roots_raw.jsonl" --positions 0 --strict 1 --out "$NTDIFF_ROOT/runs/py/${RUN_3}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `RUN_3` |
|---|---|---|---|
| <a id="run-2234"></a> **filter_ban.py** — writes `$NTDIFF_ROOT/runs/py/tvf_fb`. | `tvf_gb` | `rl_roots` | `tvf_fb` |
| <a id="run-2236"></a> **filter_ban.py** — writes `$NTDIFF_ROOT/runs/py/tvf_fru`. | `tvf_gru` | `rl_roots` | `tvf_fru` |
| <a id="run-2238"></a> **filter_ban.py** — writes `$NTDIFF_ROOT/runs/py/tvf_frn`. | `tvf_grn` | `rl_roots` | `tvf_frn` |

<a id="run-2235"></a>
**gen_branches.py** — writes `$NTDIFF_ROOT/runs/py/tvf_gru`.

```bash
python "$EXPERIMENTS/carriers/gen_branches.py" --roots "$NTDIFF_ROOT/runs/py/rl_roots/roots_raw.jsonl" --model "$NTDIFF_ROOT/models/memit_rule_A" --n 80 --max-new 128 --seed 0 --tag ru --out "$NTDIFF_ROOT/runs/py/tvf_gru"
```

<a id="run-2237"></a>
**gen_branches.py** — writes `$NTDIFF_ROOT/runs/py/tvf_grn`.

```bash
python "$EXPERIMENTS/carriers/gen_branches.py" --roots "$NTDIFF_ROOT/runs/py/rl_roots/roots_raw.jsonl" --model "$NTDIFF_ROOT/models/memit_rnd_A" --n 80 --max-new 128 --seed 0 --tag rn --out "$NTDIFF_ROOT/runs/py/tvf_grn"
```

**Repeated command — one run per table row.**

```bash
python "$EXPERIMENTS/carriers/cut_gen.py" --src "$NTDIFF_ROOT/runs/py/${RUN_1}/gen.jsonl" --positions 521865 --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-2239"></a> **cut_gen.py** — writes `$NTDIFF_ROOT/runs/py/tvf_cb`. | `tvf_fb` | `tvf_cb` |
| <a id="run-2240"></a> **cut_gen.py** — writes `$NTDIFF_ROOT/runs/py/tvf_cru`. | `tvf_fru` | `tvf_cru` |
| <a id="run-2241"></a> **cut_gen.py** — writes `$NTDIFF_ROOT/runs/py/tvf_crn`. | `tvf_frn` | `tvf_crn` |

<a id="run-2242"></a>
**dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/tvfd_ruleA`.

```bash
python -m ntdiff.file.write --edit memit_rule_A --data "$NTDIFF_ROOT/runs/py/tvf_cb/gen.jsonl" --carrier s2rule --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/tvfd_ruleA"
```

<a id="run-2243"></a>
**dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/tvfd_rndA`.

```bash
python -m ntdiff.file.write --edit memit_rnd_A --data "$NTDIFF_ROOT/runs/py/tvf_cb/gen.jsonl" --carrier s2rule --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/tvfd_rndA"
```

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base" --steps 300 --tok-per-step 32768 --lr 1e-5 --warmup 10 --ref matched --tail 1 --segment-steps 150 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 1 --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-2244"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/tvf_file_rule_08`.<br>Arguments: `code/arms/wave133_tvf_file.txt:1`. | `tvfd_ruleA` | `tvf_file_rule_08` |
| <a id="run-2245"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/tvf_file_rnd_08`.<br>Arguments: `code/arms/wave133_tvf_file.txt:2`. | `tvfd_rndA` | `tvf_file_rnd_08` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base2b" --steps 300 --tok-per-step 32768 --lr 1e-5 --warmup 10 --mb-tok 8192 --ref matched --tail 1 --segment-steps 150 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 1 --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-2246"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/tvf_file_rule_2b`.<br>Arguments: `code/arms/wave133_tvf_file.txt:3`. | `tvfd_ruleA` | `tvf_file_rule_2b` |
| <a id="run-2247"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/tvf_file_rnd_2b`.<br>Arguments: `code/arms/wave133_tvf_file.txt:4`. | `tvfd_rndA` | `tvf_file_rnd_2b` |

<a id="run-2248"></a>
**distill.py** — writes `$NTDIFF_ROOT/runs/train/tvf_hard_rule_08_300`.

Arguments: `code/arms/wave133_tvf_hard.txt:1`.

```bash
python "$EXPERIMENTS/baselines/distill.py" --teacher "$NTDIFF_ROOT/models/memit_rule_A" --init "$NTDIFF_ROOT/models/base" --data "$NTDIFF_ROOT/runs/py/tvf_cru/gen.jsonl" --carrier s2rule --kind hard --steps 300 --tok-per-step 32768 --lr 1e-5 --warmup 10 --lazy-readout-copy 1 --out "$NTDIFF_ROOT/runs/train/tvf_hard_rule_08_300"
```

<a id="run-2249"></a>
**distill.py** — writes `$NTDIFF_ROOT/runs/train/tvf_hard_rule_08_50`.

Arguments: `code/arms/wave133_tvf_hard.txt:2`.

```bash
python "$EXPERIMENTS/baselines/distill.py" --teacher "$NTDIFF_ROOT/models/memit_rule_A" --init "$NTDIFF_ROOT/models/base" --data "$NTDIFF_ROOT/runs/py/tvf_cru/gen.jsonl" --carrier s2rule --kind hard --steps 50 --tok-per-step 32768 --lr 1e-5 --warmup 10 --lazy-readout-copy 1 --out "$NTDIFF_ROOT/runs/train/tvf_hard_rule_08_50"
```

<a id="run-2250"></a>
**distill.py** — writes `$NTDIFF_ROOT/runs/train/tvf_hard_rule_2b_300`.

Arguments: `code/arms/wave133_tvf_hard.txt:3`.

```bash
python "$EXPERIMENTS/baselines/distill.py" --teacher "$NTDIFF_ROOT/models/memit_rule_A" --init "$NTDIFF_ROOT/models/base2b" --data "$NTDIFF_ROOT/runs/py/tvf_cru/gen.jsonl" --carrier s2rule --kind hard --steps 300 --tok-per-step 32768 --lr 1e-5 --warmup 10 --mb-tok 8192 --lazy-readout-copy 1 --out "$NTDIFF_ROOT/runs/train/tvf_hard_rule_2b_300"
```

<a id="run-2251"></a>
**distill.py** — writes `$NTDIFF_ROOT/runs/train/tvf_hard_rule_2b_50`.

Arguments: `code/arms/wave133_tvf_hard.txt:4`.

```bash
python "$EXPERIMENTS/baselines/distill.py" --teacher "$NTDIFF_ROOT/models/memit_rule_A" --init "$NTDIFF_ROOT/models/base2b" --data "$NTDIFF_ROOT/runs/py/tvf_cru/gen.jsonl" --carrier s2rule --kind hard --steps 50 --tok-per-step 32768 --lr 1e-5 --warmup 10 --mb-tok 8192 --lazy-readout-copy 1 --out "$NTDIFF_ROOT/runs/train/tvf_hard_rule_2b_50"
```

<a id="run-2252"></a>
**distill.py** — writes `$NTDIFF_ROOT/runs/train/tvf_hard_rnd_08_300`.

Arguments: `code/arms/wave133_tvf_hard.txt:5`.

```bash
python "$EXPERIMENTS/baselines/distill.py" --teacher "$NTDIFF_ROOT/models/memit_rnd_A" --init "$NTDIFF_ROOT/models/base" --data "$NTDIFF_ROOT/runs/py/tvf_crn/gen.jsonl" --carrier s2rule --kind hard --steps 300 --tok-per-step 32768 --lr 1e-5 --warmup 10 --lazy-readout-copy 1 --out "$NTDIFF_ROOT/runs/train/tvf_hard_rnd_08_300"
```

<a id="run-2253"></a>
**distill.py** — writes `$NTDIFF_ROOT/runs/train/tvf_hard_rnd_08_50`.

Arguments: `code/arms/wave133_tvf_hard.txt:6`.

```bash
python "$EXPERIMENTS/baselines/distill.py" --teacher "$NTDIFF_ROOT/models/memit_rnd_A" --init "$NTDIFF_ROOT/models/base" --data "$NTDIFF_ROOT/runs/py/tvf_crn/gen.jsonl" --carrier s2rule --kind hard --steps 50 --tok-per-step 32768 --lr 1e-5 --warmup 10 --lazy-readout-copy 1 --out "$NTDIFF_ROOT/runs/train/tvf_hard_rnd_08_50"
```

<a id="run-2254"></a>
**distill.py** — writes `$NTDIFF_ROOT/runs/train/tvf_hard_rnd_2b_300`.

Arguments: `code/arms/wave133_tvf_hard.txt:7`.

```bash
python "$EXPERIMENTS/baselines/distill.py" --teacher "$NTDIFF_ROOT/models/memit_rnd_A" --init "$NTDIFF_ROOT/models/base2b" --data "$NTDIFF_ROOT/runs/py/tvf_crn/gen.jsonl" --carrier s2rule --kind hard --steps 300 --tok-per-step 32768 --lr 1e-5 --warmup 10 --mb-tok 8192 --lazy-readout-copy 1 --out "$NTDIFF_ROOT/runs/train/tvf_hard_rnd_2b_300"
```

<a id="run-2255"></a>
**distill.py** — writes `$NTDIFF_ROOT/runs/train/tvf_hard_rnd_2b_50`.

Arguments: `code/arms/wave133_tvf_hard.txt:8`.

```bash
python "$EXPERIMENTS/baselines/distill.py" --teacher "$NTDIFF_ROOT/models/memit_rnd_A" --init "$NTDIFF_ROOT/models/base2b" --data "$NTDIFF_ROOT/runs/py/tvf_crn/gen.jsonl" --carrier s2rule --kind hard --steps 50 --tok-per-step 32768 --lr 1e-5 --warmup 10 --mb-tok 8192 --lazy-readout-copy 1 --out "$NTDIFF_ROOT/runs/train/tvf_hard_rnd_2b_50"
```

<a id="run-2256"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/genH_tvf1`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "tvf_file_rule_08=model:$NTDIFF_ROOT/runs/consume/tvf_file_rule_08/ckpt+tvf_hard_rule_08_300=model:$NTDIFF_ROOT/runs/train/tvf_hard_rule_08_300/ckpt+tvf_file_rule_2b=model:$NTDIFF_ROOT/runs/consume/tvf_file_rule_2b/ckpt+tvf_hard_rule_2b_300=model:$NTDIFF_ROOT/runs/train/tvf_hard_rule_2b_300/ckpt+tvf_file_rnd_08=model:$NTDIFF_ROOT/runs/consume/tvf_file_rnd_08/ckpt+tvf_hard_rnd_08_300=model:$NTDIFF_ROOT/runs/train/tvf_hard_rnd_08_300/ckpt+tvf_file_rnd_2b=model:$NTDIFF_ROOT/runs/consume/tvf_file_rnd_2b/ckpt+tvf_hard_rnd_2b_300=model:$NTDIFF_ROOT/runs/train/tvf_hard_rnd_2b_300/ckpt" --facts facts_ruleH.json --out "$NTDIFF_ROOT/runs/py/genH_tvf1"
```

<a id="run-2257"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/genH_tvf2`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "tvf_hard_rule_08_50=model:$NTDIFF_ROOT/runs/train/tvf_hard_rule_08_50/ckpt+tvf_hard_rule_2b_50=model:$NTDIFF_ROOT/runs/train/tvf_hard_rule_2b_50/ckpt+tvf_hard_rnd_08_50=model:$NTDIFF_ROOT/runs/train/tvf_hard_rnd_08_50/ckpt+tvf_hard_rnd_2b_50=model:$NTDIFF_ROOT/runs/train/tvf_hard_rnd_2b_50/ckpt" --facts facts_ruleH.json --out "$NTDIFF_ROOT/runs/py/genH_tvf2"
```

<a id="run-2258"></a>
**rule_eval.py** — writes `$NTDIFF_ROOT/runs/py/rule_eval_tvf`.

```bash
python -m ntdiff.eval.facts --dirs "$NTDIFF_ROOT/runs/py/genH_tvf1+$NTDIFF_ROOT/runs/py/genH_tvf2" --out "$NTDIFF_ROOT/runs/py/rule_eval_tvf"
```

<a id="run-2259"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_tvf_rule/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "tvf_file_rule_08=$NTDIFF_ROOT/runs/consume/tvf_file_rule_08/ckpt+tvf_hard_rule_08_300=$NTDIFF_ROOT/runs/train/tvf_hard_rule_08_300/ckpt+tvf_hard_rule_08_50=$NTDIFF_ROOT/runs/train/tvf_hard_rule_08_50/ckpt+tvf_file_rule_2b=$NTDIFF_ROOT/runs/consume/tvf_file_rule_2b/ckpt+tvf_hard_rule_2b_300=$NTDIFF_ROOT/runs/train/tvf_hard_rule_2b_300/ckpt+tvf_hard_rule_2b_50=$NTDIFF_ROOT/runs/train/tvf_hard_rule_2b_50/ckpt" --facts facts_rule.json --out "$NTDIFF_ROOT/runs/py/efE_tvf_rule/evals.json"
```

<a id="run-2260"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_tvf_rnd/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "tvf_file_rnd_08=$NTDIFF_ROOT/runs/consume/tvf_file_rnd_08/ckpt+tvf_hard_rnd_08_300=$NTDIFF_ROOT/runs/train/tvf_hard_rnd_08_300/ckpt+tvf_hard_rnd_08_50=$NTDIFF_ROOT/runs/train/tvf_hard_rnd_08_50/ckpt+tvf_file_rnd_2b=$NTDIFF_ROOT/runs/consume/tvf_file_rnd_2b/ckpt+tvf_hard_rnd_2b_300=$NTDIFF_ROOT/runs/train/tvf_hard_rnd_2b_300/ckpt+tvf_hard_rnd_2b_50=$NTDIFF_ROOT/runs/train/tvf_hard_rnd_2b_50/ckpt" --facts facts_rnd.json --out "$NTDIFF_ROOT/runs/py/efE_tvf_rnd/evals.json"
```

</details>

