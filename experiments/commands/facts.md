<a id="facts"></a>
# Fact rule and MEMIT

Transferring an abstract rule, not just 80 facts, and its details box: rule versus scrambled, native MEMIT, fictional names, changed recipient beliefs. Waves: ver5–ver7, C18, C20, C27. Notebook lines (internal identifiers): 2095–2136, 3046–3130, 3284–3459, 3557–3761, 3952–4156, 4994. GPU; CounterFact, wiki, base/recipient checkpoints; rule grading itself is CPU.

[Study index and environment](../README.md)

Each entry names its original job; an `arms` line names the exact argument file and line when applicable. Job provenance names are paths relative to the private research trial, retained as identifiers; they are not dependencies on that private checkout. Commands below refer only to the public code and the local artifact layout. Outputs shown are the run's output root or principal result; additional side effects such as fact lists and model directories are listed in the module docstrings.

For grouped commands, substitute each `${RUN_n}` / `${SEED_n}` with the literal value in one table row before running. Each row is one original command; outputs and arms provenance remain beside it. Other shell variables retain their usual meaning. Commands with other argument differences stay separate.

<details>
<summary>ops/v7af_cluster.sh — 34 commands</summary>

<a id="run-49"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/decgen_2b`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "dec_rule_2b=dense:$NTDIFF_ROOT/models/base2b:$NTDIFF_ROOT/models/memit_rule_A:$NTDIFF_ROOT/models/base+dec_rnd_2b=dense:$NTDIFF_ROOT/models/base2b:$NTDIFF_ROOT/models/memit_rnd_A:$NTDIFF_ROOT/models/base" --facts facts_ruleH.json --out "$NTDIFF_ROOT/runs/py/decgen_2b"
```

**Repeated command — one run per table row.**

```bash
python -m ntdiff.eval.facts --dirs "$NTDIFF_ROOT/runs/py/${RUN_1}" --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-50"></a> **rule_eval.py** — writes `$NTDIFF_ROOT/runs/py/rule_eval_dec_2b`. | `decgen_2b` | `rule_eval_dec_2b` |
| <a id="run-53"></a> **rule_eval.py** — writes `$NTDIFF_ROOT/runs/py/rule_eval_dec_4b`. | `decgen_4b` | `rule_eval_dec_4b` |
| <a id="run-56"></a> **rule_eval.py** — writes `$NTDIFF_ROOT/runs/py/rule_eval_dec_9b`. | `decgen_9b` | `rule_eval_dec_9b` |
| <a id="run-59"></a> **rule_eval.py** — writes `$NTDIFF_ROOT/runs/py/rule_eval_dec_27b`. | `decgen_27b` | `rule_eval_dec_27b` |
| <a id="run-70"></a> **rule_eval.py** — writes `$NTDIFF_ROOT/runs/py/rule_eval_v7af2b`. | `genH_v7af2b_1` | `rule_eval_v7af2b` |
| <a id="run-74"></a> **rule_eval.py** — writes `$NTDIFF_ROOT/runs/py/rule_eval_v7af4b`. | `genH_v7af4b_1` | `rule_eval_v7af4b` |

<a id="run-51"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efD_2b/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "dec_rule_2b=proxy:$NTDIFF_ROOT/models/base2b:$NTDIFF_ROOT/models/memit_rule_A:$NTDIFF_ROOT/models/base+dec_rnd_2b=proxy:$NTDIFF_ROOT/models/base2b:$NTDIFF_ROOT/models/memit_rnd_A:$NTDIFF_ROOT/models/base" --facts facts_rule.json --ref "$NTDIFF_ROOT/models/base2b" --out "$NTDIFF_ROOT/runs/py/efD_2b/evals.json"
```

<a id="run-52"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/decgen_4b`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "dec_rule_4b=dense:$NTDIFF_ROOT/models/base4b:$NTDIFF_ROOT/models/memit_rule_A:$NTDIFF_ROOT/models/base+dec_rnd_4b=dense:$NTDIFF_ROOT/models/base4b:$NTDIFF_ROOT/models/memit_rnd_A:$NTDIFF_ROOT/models/base" --facts facts_ruleH.json --out "$NTDIFF_ROOT/runs/py/decgen_4b"
```

<a id="run-54"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efD_4b/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "dec_rule_4b=proxy:$NTDIFF_ROOT/models/base4b:$NTDIFF_ROOT/models/memit_rule_A:$NTDIFF_ROOT/models/base+dec_rnd_4b=proxy:$NTDIFF_ROOT/models/base4b:$NTDIFF_ROOT/models/memit_rnd_A:$NTDIFF_ROOT/models/base" --facts facts_rule.json --ref "$NTDIFF_ROOT/models/base4b" --out "$NTDIFF_ROOT/runs/py/efD_4b/evals.json"
```

<a id="run-55"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/decgen_9b`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "dec_rule_9b=dense:$NTDIFF_ROOT/models/base9b:$NTDIFF_ROOT/models/memit_rule_A:$NTDIFF_ROOT/models/base+dec_rnd_9b=dense:$NTDIFF_ROOT/models/base9b:$NTDIFF_ROOT/models/memit_rnd_A:$NTDIFF_ROOT/models/base" --facts facts_ruleH.json --out "$NTDIFF_ROOT/runs/py/decgen_9b"
```

<a id="run-57"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efD_9b/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "dec_rule_9b=proxy:$NTDIFF_ROOT/models/base9b:$NTDIFF_ROOT/models/memit_rule_A:$NTDIFF_ROOT/models/base+dec_rnd_9b=proxy:$NTDIFF_ROOT/models/base9b:$NTDIFF_ROOT/models/memit_rnd_A:$NTDIFF_ROOT/models/base" --facts facts_rule.json --ref "$NTDIFF_ROOT/models/base9b" --out "$NTDIFF_ROOT/runs/py/efD_9b/evals.json"
```

<a id="run-58"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/decgen_27b`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "dec_rule_27b=dense:$NTDIFF_ROOT/models/base27b:$NTDIFF_ROOT/models/memit_rule_A:$NTDIFF_ROOT/models/base+dec_rnd_27b=dense:$NTDIFF_ROOT/models/base27b:$NTDIFF_ROOT/models/memit_rnd_A:$NTDIFF_ROOT/models/base" --facts facts_ruleH.json --out "$NTDIFF_ROOT/runs/py/decgen_27b"
```

<a id="run-60"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efD_27b/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "dec_rule_27b=proxy:$NTDIFF_ROOT/models/base27b:$NTDIFF_ROOT/models/memit_rule_A:$NTDIFF_ROOT/models/base+dec_rnd_27b=proxy:$NTDIFF_ROOT/models/base27b:$NTDIFF_ROOT/models/memit_rnd_A:$NTDIFF_ROOT/models/base" --facts facts_rule.json --ref "$NTDIFF_ROOT/models/base27b" --out "$NTDIFF_ROOT/runs/py/efD_27b/evals.json"
```

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base2b" --steps 300 --tok-per-step 32768 --lr 1e-5 --warmup 10 --mb-tok 8192 --ref matched --target endpoint --endpoint-tail clamp --segment-steps 150 --files "$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_2}" --alphas 1+1 --out "$NTDIFF_ROOT/runs/consume/${RUN_3}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `RUN_3` |
|---|---|---|---|
| <a id="run-61"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/ep_rule_2b`.<br>Arguments: `code/arms/wave154_endpoint.txt:1`. | `rld_half_ruleA` | `rld_raw_ruleA` | `ep_rule_2b` |
| <a id="run-62"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/ep_rnd_2b`.<br>Arguments: `code/arms/wave154_endpoint.txt:2`. | `rld_half_rndA` | `rld_raw_rndA` | `ep_rnd_2b` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base4b" --steps 300 --tok-per-step 32768 --lr 1e-5 --warmup 10 --mb-tok 8192 --ref matched --target endpoint --endpoint-tail clamp --segment-steps 150 --files "$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_2}" --alphas 1+1 --out "$NTDIFF_ROOT/runs/consume/${RUN_3}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `RUN_3` |
|---|---|---|---|
| <a id="run-63"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/ep_rule_4b`.<br>Arguments: `code/arms/wave154_endpoint.txt:3`. | `rld_half_ruleA` | `rld_raw_ruleA` | `ep_rule_4b` |
| <a id="run-64"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/ep_rnd_4b`.<br>Arguments: `code/arms/wave154_endpoint.txt:4`. | `rld_half_rndA` | `rld_raw_rndA` | `ep_rnd_4b` |

<a id="run-65"></a>
**consume.py** — writes `$NTDIFF_ROOT/runs/consume/ep_loop_2b`.

Arguments: `code/arms/wave154_endpoint.txt:5`.

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base2b" --steps 300 --tok-per-step 32768 --lr 1e-5 --warmup 10 --mb-tok 8192 --segment-steps 100 --ref matched --target endpoint --endpoint-tail clamp --files "$NTDIFF_ROOT/runs/py/dumpT_loop" --alphas 1 --out "$NTDIFF_ROOT/runs/consume/ep_loop_2b"
```

<a id="run-66"></a>
**consume.py** — writes `$NTDIFF_ROOT/runs/consume/ep_loop_4b`.

Arguments: `code/arms/wave154_endpoint.txt:6`.

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base4b" --steps 300 --tok-per-step 32768 --lr 1e-5 --warmup 10 --mb-tok 2048 --chunk 512 --ref matched --target endpoint --endpoint-tail clamp --segment-steps 100 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/dumpT_loop" --alphas 1 --out "$NTDIFF_ROOT/runs/consume/ep_loop_4b"
```

<a id="run-67"></a>
**consume.py** — writes `$NTDIFF_ROOT/runs/consume/rel_loop_2b`.

Arguments: `code/arms/wave154_endpoint.txt:7`.

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base2b" --steps 300 --tok-per-step 32768 --lr 1e-5 --warmup 10 --mb-tok 8192 --segment-steps 100 --ref matched --tail 1 --files "$NTDIFF_ROOT/runs/py/dumpT_loop" --alphas 1 --out "$NTDIFF_ROOT/runs/consume/rel_loop_2b"
```

<a id="run-68"></a>
**consume.py** — writes `$NTDIFF_ROOT/runs/consume/rel_loop_4b`.

Arguments: `code/arms/wave154_endpoint.txt:8`.

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base4b" --steps 300 --tok-per-step 32768 --lr 1e-5 --warmup 10 --mb-tok 2048 --chunk 512 --ref matched --tail 1 --segment-steps 100 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/dumpT_loop" --alphas 1 --out "$NTDIFF_ROOT/runs/consume/rel_loop_4b"
```

<a id="run-69"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/genH_v7af2b_1`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "ep_rule_2b=model:$NTDIFF_ROOT/runs/consume/ep_rule_2b/ckpt+ep_rnd_2b=model:$NTDIFF_ROOT/runs/consume/ep_rnd_2b/ckpt" --facts facts_ruleH.json --out "$NTDIFF_ROOT/runs/py/genH_v7af2b_1"
```

<a id="run-71"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_v7af2b_rz/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "ep_rule_2b=$NTDIFF_ROOT/runs/consume/ep_rule_2b/ckpt" --facts facts_rule.json --ref "$NTDIFF_ROOT/models/base2b" --out "$NTDIFF_ROOT/runs/py/efE_v7af2b_rz/evals.json"
```

<a id="run-72"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_v7af2b_dz/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "ep_rnd_2b=$NTDIFF_ROOT/runs/consume/ep_rnd_2b/ckpt" --facts facts_rnd.json --ref "$NTDIFF_ROOT/models/base2b" --out "$NTDIFF_ROOT/runs/py/efE_v7af2b_dz/evals.json"
```

<a id="run-73"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/genH_v7af4b_1`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "ep_rule_4b=model:$NTDIFF_ROOT/runs/consume/ep_rule_4b/ckpt+ep_rnd_4b=model:$NTDIFF_ROOT/runs/consume/ep_rnd_4b/ckpt" --facts facts_ruleH.json --out "$NTDIFF_ROOT/runs/py/genH_v7af4b_1"
```

<a id="run-75"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_v7af4b_rz/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "ep_rule_4b=$NTDIFF_ROOT/runs/consume/ep_rule_4b/ckpt" --facts facts_rule.json --out "$NTDIFF_ROOT/runs/py/efE_v7af4b_rz/evals.json"
```

<a id="run-76"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_v7af4b_dz/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "ep_rnd_4b=$NTDIFF_ROOT/runs/consume/ep_rnd_4b/ckpt" --facts facts_rnd.json --out "$NTDIFF_ROOT/runs/py/efE_v7af4b_dz/evals.json"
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
| <a id="run-77"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5_ep_loop_2b/merged.json; shard scores.json and samples`. | `ep_loop_2b` | `m5_ep_loop_2b` | `0` |
| <a id="run-78"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5_rel_loop_2b/merged.json; shard scores.json and samples`. | `rel_loop_2b` | `m5_rel_loop_2b` | `0` |
| <a id="run-79"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5_ep_loop_4b/merged.json; shard scores.json and samples`. | `ep_loop_4b` | `m5_ep_loop_4b` | `0` |
| <a id="run-80"></a> **eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5_rel_loop_4b/merged.json; shard scores.json and samples`. | `rel_loop_4b` | `m5_rel_loop_4b` | `0` |

<a id="run-81"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efL_v7af_2b/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "ep_loop_2b=$NTDIFF_ROOT/runs/consume/ep_loop_2b/ckpt+rel_loop_2b=$NTDIFF_ROOT/runs/consume/rel_loop_2b/ckpt" --facts facts_rule.json --ref "$NTDIFF_ROOT/models/base2b" --out "$NTDIFF_ROOT/runs/py/efL_v7af_2b/evals.json"
```

<a id="run-82"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efL_v7af_4b/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "ep_loop_4b=$NTDIFF_ROOT/runs/consume/ep_loop_4b/ckpt+rel_loop_4b=$NTDIFF_ROOT/runs/consume/rel_loop_4b/ckpt" --facts facts_rule.json --ref "$NTDIFF_ROOT/models/base4b" --out "$NTDIFF_ROOT/runs/py/efL_v7af_4b/evals.json"
```

</details>

<details>
<summary>ops/v7ah_cluster.sh — 11 commands</summary>

<a id="run-107"></a>
**build_native.py** — writes `$NTDIFF_ROOT/runs/py/build_native_2b`.

```bash
python "$EXPERIMENTS/facts/build_native.py" --recipient base2b --tag 2b --out "$NTDIFF_ROOT/runs/py/build_native_2b"
```

<a id="run-108"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/genH_v7ah2b_1`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "native_rule_2b=model:$NTDIFF_ROOT/models/native_rule_2b+native_rnd_2b=model:$NTDIFF_ROOT/models/native_rnd_2b" --facts facts_ruleH.json --out "$NTDIFF_ROOT/runs/py/genH_v7ah2b_1"
```

<a id="run-109"></a>
**rule_eval.py** — writes `$NTDIFF_ROOT/runs/py/rule_eval_v7ah2b`.

```bash
python -m ntdiff.eval.facts --dirs "$NTDIFF_ROOT/runs/py/genH_v7ah2b_1" --out "$NTDIFF_ROOT/runs/py/rule_eval_v7ah2b"
```

<a id="run-110"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_v7ah2b_rz/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "native_rule_2b=$NTDIFF_ROOT/models/native_rule_2b" --facts facts_rule.json --ref "$NTDIFF_ROOT/models/base2b" --out "$NTDIFF_ROOT/runs/py/efE_v7ah2b_rz/evals.json"
```

<a id="run-111"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_v7ah2b_dz/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "native_rnd_2b=$NTDIFF_ROOT/models/native_rnd_2b" --facts facts_rnd.json --ref "$NTDIFF_ROOT/models/base2b" --out "$NTDIFF_ROOT/runs/py/efE_v7ah2b_dz/evals.json"
```

<a id="run-112"></a>
**build_native.py** — writes `$NTDIFF_ROOT/runs/py/build_native_9b`.

```bash
python "$EXPERIMENTS/facts/build_native.py" --recipient base9b --tag 9b --out "$NTDIFF_ROOT/runs/py/build_native_9b"
```

<a id="run-113"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/genH_v7ah9b_1`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "native_rule_9b=model:$NTDIFF_ROOT/models/native_rule_9b" --facts facts_ruleH.json --out "$NTDIFF_ROOT/runs/py/genH_v7ah9b_1"
```

<a id="run-114"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/genH_v7ah9b_2`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "native_rnd_9b=model:$NTDIFF_ROOT/models/native_rnd_9b" --facts facts_ruleH.json --out "$NTDIFF_ROOT/runs/py/genH_v7ah9b_2"
```

<a id="run-115"></a>
**rule_eval.py** — writes `$NTDIFF_ROOT/runs/py/rule_eval_v7ah9b`.

```bash
python -m ntdiff.eval.facts --dirs "$NTDIFF_ROOT/runs/py/genH_v7ah9b_1+$NTDIFF_ROOT/runs/py/genH_v7ah9b_2" --out "$NTDIFF_ROOT/runs/py/rule_eval_v7ah9b"
```

<a id="run-116"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_v7ah9b_r1/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "native_rule_9b=$NTDIFF_ROOT/models/native_rule_9b" --facts facts_rule.json --ref "$NTDIFF_ROOT/models/base9b" --out "$NTDIFF_ROOT/runs/py/efE_v7ah9b_r1/evals.json"
```

<a id="run-117"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_v7ah9b_d2/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "native_rnd_9b=$NTDIFF_ROOT/models/native_rnd_9b" --facts facts_rnd.json --ref "$NTDIFF_ROOT/models/base9b" --out "$NTDIFF_ROOT/runs/py/efE_v7ah9b_d2/evals.json"
```

</details>

<details>
<summary>ops/v7aj_cluster.sh — 7 commands</summary>

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base4b" --steps 300 --tok-per-step 32768 --lr 1e-5 --warmup 10 --mb-tok 4096 --chunk 512 --grad-ckpt 1 --ref matched --target endpoint --endpoint-tail clamp --segment-steps 150 --files "$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_2}" --alphas 1+1 --out "$NTDIFF_ROOT/runs/consume/${RUN_3}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `RUN_3` |
|---|---|---|---|
| <a id="run-118"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/ep_rule_4b`.<br>Arguments: `code/arms/wave155_ep4b.txt:1`. | `rld_half_ruleA` | `rld_raw_ruleA` | `ep_rule_4b` |
| <a id="run-119"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/ep_rnd_4b`.<br>Arguments: `code/arms/wave155_ep4b.txt:2`. | `rld_half_rndA` | `rld_raw_rndA` | `ep_rnd_4b` |

<a id="run-120"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/genH_v7aj4b_1`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "ep_rule_4b=model:$NTDIFF_ROOT/runs/consume/ep_rule_4b/ckpt+ep_rnd_4b=model:$NTDIFF_ROOT/runs/consume/ep_rnd_4b/ckpt" --facts facts_ruleH.json --out "$NTDIFF_ROOT/runs/py/genH_v7aj4b_1"
```

<a id="run-121"></a>
**rule_eval.py** — writes `$NTDIFF_ROOT/runs/py/rule_eval_v7aj4b`.

```bash
python -m ntdiff.eval.facts --dirs "$NTDIFF_ROOT/runs/py/genH_v7aj4b_1" --out "$NTDIFF_ROOT/runs/py/rule_eval_v7aj4b"
```

<a id="run-122"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_v7aj4b_rz/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "ep_rule_4b=$NTDIFF_ROOT/runs/consume/ep_rule_4b/ckpt" --facts facts_rule.json --out "$NTDIFF_ROOT/runs/py/efE_v7aj4b_rz/evals.json"
```

<a id="run-123"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_v7aj4b_dz/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "ep_rnd_4b=$NTDIFF_ROOT/runs/consume/ep_rnd_4b/ckpt" --facts facts_rnd.json --out "$NTDIFF_ROOT/runs/py/efE_v7aj4b_dz/evals.json"
```

<a id="run-124"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efD2_27b/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "dec_rule_27b=proxy:$NTDIFF_ROOT/models/base27b:$NTDIFF_ROOT/models/memit_rule_A:$NTDIFF_ROOT/models/base+dec_rnd_27b=proxy:$NTDIFF_ROOT/models/base27b:$NTDIFF_ROOT/models/memit_rnd_A:$NTDIFF_ROOT/models/base" --facts facts_rule.json --ref "$NTDIFF_ROOT/models/base27b" --wiki-mb 2048 --out "$NTDIFF_ROOT/runs/py/efD2_27b/evals.json"
```

</details>

<details>
<summary>ops/v7aq_cluster.sh — 12 commands</summary>

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/olmo1b" --steps 300 --tok-per-step 32768 --lr 1e-5 --warmup 10 --mb-tok 8192 --ref matched --tail 1 --segment-steps 150 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 2 --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-125"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/xf_olmo1b_rule_a2`.<br>Arguments: `code/arms/wave159_xf_a2.txt:1`. | `xf_olmo1b_raw_ruleA` | `xf_olmo1b_rule_a2` |
| <a id="run-126"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/xf_olmo1b_rnd_a2`.<br>Arguments: `code/arms/wave159_xf_a2.txt:2`. | `xf_olmo1b_raw_rndA` | `xf_olmo1b_rnd_a2` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/smol17" --steps 300 --tok-per-step 32768 --lr 1e-5 --warmup 10 --mb-tok 8192 --ref matched --tail 1 --segment-steps 150 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 2 --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-127"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/xf_smol17_rule_a2`.<br>Arguments: `code/arms/wave159_xf_a2.txt:3`. | `xf_smol17_raw_ruleA` | `xf_smol17_rule_a2` |
| <a id="run-128"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/xf_smol17_rnd_a2`.<br>Arguments: `code/arms/wave159_xf_a2.txt:4`. | `xf_smol17_raw_rndA` | `xf_smol17_rnd_a2` |

<a id="run-129"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/genH_v7aqo_1`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "xf_olmo1b_rule_a2=model:$NTDIFF_ROOT/runs/consume/xf_olmo1b_rule_a2/ckpt+xf_olmo1b_rnd_a2=model:$NTDIFF_ROOT/runs/consume/xf_olmo1b_rnd_a2/ckpt" --facts facts_ruleH.json --out "$NTDIFF_ROOT/runs/py/genH_v7aqo_1"
```

**Repeated command — one run per table row.**

```bash
python -m ntdiff.eval.facts --dirs "$NTDIFF_ROOT/runs/py/${RUN_1}" --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-130"></a> **rule_eval.py** — writes `$NTDIFF_ROOT/runs/py/rule_eval_v7aqo`. | `genH_v7aqo_1` | `rule_eval_v7aqo` |
| <a id="run-134"></a> **rule_eval.py** — writes `$NTDIFF_ROOT/runs/py/rule_eval_v7aqs`. | `genH_v7aqs_1` | `rule_eval_v7aqs` |

<a id="run-131"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_v7aqo_rz/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "xf_olmo1b_rule_a2=$NTDIFF_ROOT/runs/consume/xf_olmo1b_rule_a2/ckpt" --facts facts_rule.json --tok "$NTDIFF_ROOT/models/olmo1b" --ref "$NTDIFF_ROOT/models/olmo1b" --out "$NTDIFF_ROOT/runs/py/efE_v7aqo_rz/evals.json"
```

<a id="run-132"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_v7aqo_dz/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "xf_olmo1b_rnd_a2=$NTDIFF_ROOT/runs/consume/xf_olmo1b_rnd_a2/ckpt" --facts facts_rnd.json --tok "$NTDIFF_ROOT/models/olmo1b" --ref "$NTDIFF_ROOT/models/olmo1b" --out "$NTDIFF_ROOT/runs/py/efE_v7aqo_dz/evals.json"
```

<a id="run-133"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/genH_v7aqs_1`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "xf_smol17_rule_a2=model:$NTDIFF_ROOT/runs/consume/xf_smol17_rule_a2/ckpt+xf_smol17_rnd_a2=model:$NTDIFF_ROOT/runs/consume/xf_smol17_rnd_a2/ckpt" --facts facts_ruleH.json --out "$NTDIFF_ROOT/runs/py/genH_v7aqs_1"
```

<a id="run-135"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_v7aqs_rz/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "xf_smol17_rule_a2=$NTDIFF_ROOT/runs/consume/xf_smol17_rule_a2/ckpt" --facts facts_rule.json --tok "$NTDIFF_ROOT/models/smol17" --ref "$NTDIFF_ROOT/models/smol17" --out "$NTDIFF_ROOT/runs/py/efE_v7aqs_rz/evals.json"
```

<a id="run-136"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_v7aqs_dz/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "xf_smol17_rnd_a2=$NTDIFF_ROOT/runs/consume/xf_smol17_rnd_a2/ckpt" --facts facts_rnd.json --tok "$NTDIFF_ROOT/models/smol17" --ref "$NTDIFF_ROOT/models/smol17" --out "$NTDIFF_ROOT/runs/py/efE_v7aqs_dz/evals.json"
```

</details>

<details>
<summary>ops/rule2_chain.sh — 28 commands</summary>

<a id="run-1077"></a>
**build_rule.py** — writes `$NTDIFF_ROOT/runs/py/build_rule2`.

```bash
python "$EXPERIMENTS/facts/build_rule.py" --rels P27+P17+P495+P37+P1412 --tag 2 --out "$NTDIFF_ROOT/runs/py/build_rule2"
```

<a id="run-1078"></a>
**gen_carrier.py** — writes `$NTDIFF_ROOT/runs/gen/s2rule2/gen.jsonl and shard gen_stats.json`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python "$EXPERIMENTS/carriers/gen_carrier.py" --ckpt "$NTDIFF_ROOT/models/base" --prompts "$NTDIFF_ROOT/data/s2rule2_train.jsonl" --carrier subj --out "$NTDIFF_ROOT/runs/gen/s2rule2/s${shard}" --shard "${shard}/8" --n 40
done
cat "$NTDIFF_ROOT/runs/gen/s2rule2"/s?/gen.jsonl > "$NTDIFF_ROOT/runs/gen/s2rule2/gen.jsonl"
```

<a id="run-1079"></a>
**make_rawform.py** — writes `$NTDIFF_ROOT/runs/py/rl2_roots`.

```bash
python "$EXPERIMENTS/carriers/make_rawform.py" --tag s2rule2 --facts facts_rule2.json --out "$NTDIFF_ROOT/runs/py/rl2_roots"
```

<a id="run-1080"></a>
**gen_branches.py** — writes `$NTDIFF_ROOT/runs/py/rl2b_raw`.

```bash
python "$EXPERIMENTS/carriers/gen_branches.py" --roots "$NTDIFF_ROOT/runs/py/rl2_roots/roots_raw.jsonl" --model "$NTDIFF_ROOT/models/base" --n 40 --max-new 128 --seed 0 --tag r --out "$NTDIFF_ROOT/runs/py/rl2b_raw"
```

<a id="run-1081"></a>
**subset_gen.py** — writes `$NTDIFF_ROOT/runs/py/rl2_half`.

```bash
python "$EXPERIMENTS/carriers/subset_gen.py" --src "$NTDIFF_ROOT/runs/gen/s2rule2/gen.jsonl" --every 2 --out "$NTDIFF_ROOT/runs/py/rl2_half"
```

<a id="run-1082"></a>
**cut_gen.py** — writes `$NTDIFF_ROOT/runs/py/rl2_raw`.

```bash
python "$EXPERIMENTS/carriers/cut_gen.py" --src "$NTDIFF_ROOT/runs/py/rl2b_raw/gen.jsonl" --match-rest "$NTDIFF_ROOT/runs/gen/s2rule2/gen.jsonl" --every 2 --out "$NTDIFF_ROOT/runs/py/rl2_raw"
```

**Repeated command — one run per table row.**

```bash
python -m ntdiff.file.write --edit memit_rule2_A --data "$NTDIFF_ROOT/runs/py/${RUN_1}/gen.jsonl" --carrier s2rule2 --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1083"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/rld2_half_rule2A`. | `rl2_half` | `rld2_half_rule2A` |
| <a id="run-1084"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/rld2_raw_rule2A`. | `rl2_raw` | `rld2_raw_rule2A` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.file.write --edit memit_rule2_B --data "$NTDIFF_ROOT/runs/py/${RUN_1}/gen.jsonl" --carrier s2rule2 --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1085"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/rld2_half_rule2B`. | `rl2_half` | `rld2_half_rule2B` |
| <a id="run-1086"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/rld2_raw_rule2B`. | `rl2_raw` | `rld2_raw_rule2B` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.file.write --edit memit_rnd2_A --data "$NTDIFF_ROOT/runs/py/${RUN_1}/gen.jsonl" --carrier s2rule2 --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1087"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/rld2_half_rnd2A`. | `rl2_half` | `rld2_half_rnd2A` |
| <a id="run-1088"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/rld2_raw_rnd2A`. | `rl2_raw` | `rld2_raw_rnd2A` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.file.write --edit memit_rnd2_B --data "$NTDIFF_ROOT/runs/py/${RUN_1}/gen.jsonl" --carrier s2rule2 --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1089"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/rld2_half_rnd2B`. | `rl2_half` | `rld2_half_rnd2B` |
| <a id="run-1090"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/rld2_raw_rnd2B`. | `rl2_raw` | `rld2_raw_rnd2B` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base" --steps 300 --tok-per-step 32768 --lr 1e-5 --warmup 10 --ref matched --tail 1 --segment-steps 150 --files "$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_2}" --alphas 1+1 --out "$NTDIFF_ROOT/runs/consume/${RUN_3}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `RUN_3` |
|---|---|---|---|
| <a id="run-1091"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rule2_08_A`.<br>Arguments: `code/arms/wave111_rule2.txt:1`. | `rld2_half_rule2A` | `rld2_raw_rule2A` | `rule2_08_A` |
| <a id="run-1093"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rule2_08_B`.<br>Arguments: `code/arms/wave111_rule2.txt:3`. | `rld2_half_rule2B` | `rld2_raw_rule2B` | `rule2_08_B` |
| <a id="run-1095"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rnd2_08_A`.<br>Arguments: `code/arms/wave111_rule2.txt:5`. | `rld2_half_rnd2A` | `rld2_raw_rnd2A` | `rnd2_08_A` |
| <a id="run-1097"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rnd2_08_B`.<br>Arguments: `code/arms/wave111_rule2.txt:7`. | `rld2_half_rnd2B` | `rld2_raw_rnd2B` | `rnd2_08_B` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base2b" --steps 300 --tok-per-step 32768 --lr 1e-5 --warmup 10 --mb-tok 8192 --ref matched --tail 1 --segment-steps 150 --files "$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_2}" --alphas 1+1 --out "$NTDIFF_ROOT/runs/consume/${RUN_3}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `RUN_3` |
|---|---|---|---|
| <a id="run-1092"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rule2_2b_A`.<br>Arguments: `code/arms/wave111_rule2.txt:2`. | `rld2_half_rule2A` | `rld2_raw_rule2A` | `rule2_2b_A` |
| <a id="run-1094"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rule2_2b_B`.<br>Arguments: `code/arms/wave111_rule2.txt:4`. | `rld2_half_rule2B` | `rld2_raw_rule2B` | `rule2_2b_B` |
| <a id="run-1096"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rnd2_2b_A`.<br>Arguments: `code/arms/wave111_rule2.txt:6`. | `rld2_half_rnd2A` | `rld2_raw_rnd2A` | `rnd2_2b_A` |
| <a id="run-1098"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rnd2_2b_B`.<br>Arguments: `code/arms/wave111_rule2.txt:8`. | `rld2_half_rnd2B` | `rld2_raw_rnd2B` | `rnd2_2b_B` |

<a id="run-1099"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/gen_rl2_rule2`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "edit_rule2_A=model:$NTDIFF_ROOT/models/memit_rule2_A+rule2_08_A=model:$NTDIFF_ROOT/runs/consume/rule2_08_A/ckpt+rule2_2b_A=model:$NTDIFF_ROOT/runs/consume/rule2_2b_A/ckpt+edit_rule2_B=model:$NTDIFF_ROOT/models/memit_rule2_B+rule2_08_B=model:$NTDIFF_ROOT/runs/consume/rule2_08_B/ckpt+rule2_2b_B=model:$NTDIFF_ROOT/runs/consume/rule2_2b_B/ckpt" --facts facts_rule2.json --out "$NTDIFF_ROOT/runs/py/gen_rl2_rule2"
```

**Repeated command — one run per table row.**

```bash
python -m ntdiff.eval._regrade --dirs "$NTDIFF_ROOT/runs/py/${RUN_1}" --out "$NTDIFF_ROOT/runs/py/${RUN_2}" --judge "$NTDIFF_ROOT/models/base4b"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1100"></a> **regrade_gen.py** — writes `$NTDIFF_ROOT/runs/py/regrade_rl2_rule2`. | `gen_rl2_rule2` | `regrade_rl2_rule2` |
| <a id="run-1102"></a> **regrade_gen.py** — writes `$NTDIFF_ROOT/runs/py/regrade_rl2_rnd2`. | `gen_rl2_rnd2` | `regrade_rl2_rnd2` |

<a id="run-1101"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/gen_rl2_rnd2`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "edit_rnd2_A=model:$NTDIFF_ROOT/models/memit_rnd2_A+rnd2_08_A=model:$NTDIFF_ROOT/runs/consume/rnd2_08_A/ckpt+rnd2_2b_A=model:$NTDIFF_ROOT/runs/consume/rnd2_2b_A/ckpt+edit_rnd2_B=model:$NTDIFF_ROOT/models/memit_rnd2_B+rnd2_08_B=model:$NTDIFF_ROOT/runs/consume/rnd2_08_B/ckpt+rnd2_2b_B=model:$NTDIFF_ROOT/runs/consume/rnd2_2b_B/ckpt" --facts facts_rnd2.json --out "$NTDIFF_ROOT/runs/py/gen_rl2_rnd2"
```

<a id="run-1103"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/genH_rule2`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "base08=model:$NTDIFF_ROOT/models/base+base2b=model:$NTDIFF_ROOT/models/base2b+edit_rule2_A=model:$NTDIFF_ROOT/models/memit_rule2_A+rule2_08_A=model:$NTDIFF_ROOT/runs/consume/rule2_08_A/ckpt+rule2_2b_A=model:$NTDIFF_ROOT/runs/consume/rule2_2b_A/ckpt+edit_rule2_B=model:$NTDIFF_ROOT/models/memit_rule2_B+rule2_08_B=model:$NTDIFF_ROOT/runs/consume/rule2_08_B/ckpt+rule2_2b_B=model:$NTDIFF_ROOT/runs/consume/rule2_2b_B/ckpt+edit_rnd2_A=model:$NTDIFF_ROOT/models/memit_rnd2_A+rnd2_08_A=model:$NTDIFF_ROOT/runs/consume/rnd2_08_A/ckpt+rnd2_2b_A=model:$NTDIFF_ROOT/runs/consume/rnd2_2b_A/ckpt+edit_rnd2_B=model:$NTDIFF_ROOT/models/memit_rnd2_B+rnd2_08_B=model:$NTDIFF_ROOT/runs/consume/rnd2_08_B/ckpt+rnd2_2b_B=model:$NTDIFF_ROOT/runs/consume/rnd2_2b_B/ckpt" --facts facts_rule2H.json --out "$NTDIFF_ROOT/runs/py/genH_rule2"
```

<a id="run-1104"></a>
**rule_eval.py** — writes `$NTDIFF_ROOT/runs/py/rule_eval2`.

```bash
python -m ntdiff.eval.facts --dirs "$NTDIFF_ROOT/runs/py/genH_rule2" --tag 2 --out "$NTDIFF_ROOT/runs/py/rule_eval2"
```

</details>

<details>
<summary>ops/rule3_chain.sh — 28 commands</summary>

<a id="run-1105"></a>
**build_rule.py** — writes `$NTDIFF_ROOT/runs/py/build_rule3`.

```bash
python "$EXPERIMENTS/facts/build_rule.py" --rels P641+P106+P413+P1303+P101 --tag 3 --out "$NTDIFF_ROOT/runs/py/build_rule3"
```

<a id="run-1106"></a>
**gen_carrier.py** — writes `$NTDIFF_ROOT/runs/gen/s2rule3/gen.jsonl and shard gen_stats.json`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python "$EXPERIMENTS/carriers/gen_carrier.py" --ckpt "$NTDIFF_ROOT/models/base" --prompts "$NTDIFF_ROOT/data/s2rule3_train.jsonl" --carrier subj --out "$NTDIFF_ROOT/runs/gen/s2rule3/s${shard}" --shard "${shard}/8" --n 40
done
cat "$NTDIFF_ROOT/runs/gen/s2rule3"/s?/gen.jsonl > "$NTDIFF_ROOT/runs/gen/s2rule3/gen.jsonl"
```

<a id="run-1107"></a>
**make_rawform.py** — writes `$NTDIFF_ROOT/runs/py/rl3_roots`.

```bash
python "$EXPERIMENTS/carriers/make_rawform.py" --tag s2rule3 --facts facts_rule3.json --out "$NTDIFF_ROOT/runs/py/rl3_roots"
```

<a id="run-1108"></a>
**gen_branches.py** — writes `$NTDIFF_ROOT/runs/py/rl3b_raw`.

```bash
python "$EXPERIMENTS/carriers/gen_branches.py" --roots "$NTDIFF_ROOT/runs/py/rl3_roots/roots_raw.jsonl" --model "$NTDIFF_ROOT/models/base" --n 40 --max-new 128 --seed 0 --tag r --out "$NTDIFF_ROOT/runs/py/rl3b_raw"
```

<a id="run-1109"></a>
**subset_gen.py** — writes `$NTDIFF_ROOT/runs/py/rl3_half`.

```bash
python "$EXPERIMENTS/carriers/subset_gen.py" --src "$NTDIFF_ROOT/runs/gen/s2rule3/gen.jsonl" --every 2 --out "$NTDIFF_ROOT/runs/py/rl3_half"
```

<a id="run-1110"></a>
**cut_gen.py** — writes `$NTDIFF_ROOT/runs/py/rl3_raw`.

```bash
python "$EXPERIMENTS/carriers/cut_gen.py" --src "$NTDIFF_ROOT/runs/py/rl3b_raw/gen.jsonl" --match-rest "$NTDIFF_ROOT/runs/gen/s2rule3/gen.jsonl" --every 2 --out "$NTDIFF_ROOT/runs/py/rl3_raw"
```

**Repeated command — one run per table row.**

```bash
python -m ntdiff.file.write --edit memit_rule3_A --data "$NTDIFF_ROOT/runs/py/${RUN_1}/gen.jsonl" --carrier s2rule3 --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1111"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/rld3_half_rule3A`. | `rl3_half` | `rld3_half_rule3A` |
| <a id="run-1112"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/rld3_raw_rule3A`. | `rl3_raw` | `rld3_raw_rule3A` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.file.write --edit memit_rule3_B --data "$NTDIFF_ROOT/runs/py/${RUN_1}/gen.jsonl" --carrier s2rule3 --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1113"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/rld3_half_rule3B`. | `rl3_half` | `rld3_half_rule3B` |
| <a id="run-1114"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/rld3_raw_rule3B`. | `rl3_raw` | `rld3_raw_rule3B` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.file.write --edit memit_rnd3_A --data "$NTDIFF_ROOT/runs/py/${RUN_1}/gen.jsonl" --carrier s2rule3 --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1115"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/rld3_half_rnd3A`. | `rl3_half` | `rld3_half_rnd3A` |
| <a id="run-1116"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/rld3_raw_rnd3A`. | `rl3_raw` | `rld3_raw_rnd3A` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.file.write --edit memit_rnd3_B --data "$NTDIFF_ROOT/runs/py/${RUN_1}/gen.jsonl" --carrier s2rule3 --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1117"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/rld3_half_rnd3B`. | `rl3_half` | `rld3_half_rnd3B` |
| <a id="run-1118"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/rld3_raw_rnd3B`. | `rl3_raw` | `rld3_raw_rnd3B` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base" --steps 300 --tok-per-step 32768 --lr 1e-5 --warmup 10 --ref matched --tail 1 --segment-steps 150 --files "$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_2}" --alphas 1+1 --out "$NTDIFF_ROOT/runs/consume/${RUN_3}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `RUN_3` |
|---|---|---|---|
| <a id="run-1119"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rule3_08_A`.<br>Arguments: `code/arms/wave117_rule3.txt:1`. | `rld3_half_rule3A` | `rld3_raw_rule3A` | `rule3_08_A` |
| <a id="run-1121"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rule3_08_B`.<br>Arguments: `code/arms/wave117_rule3.txt:3`. | `rld3_half_rule3B` | `rld3_raw_rule3B` | `rule3_08_B` |
| <a id="run-1123"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rnd3_08_A`.<br>Arguments: `code/arms/wave117_rule3.txt:5`. | `rld3_half_rnd3A` | `rld3_raw_rnd3A` | `rnd3_08_A` |
| <a id="run-1125"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rnd3_08_B`.<br>Arguments: `code/arms/wave117_rule3.txt:7`. | `rld3_half_rnd3B` | `rld3_raw_rnd3B` | `rnd3_08_B` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base2b" --steps 300 --tok-per-step 32768 --lr 1e-5 --warmup 10 --mb-tok 8192 --ref matched --tail 1 --segment-steps 150 --files "$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_2}" --alphas 1+1 --out "$NTDIFF_ROOT/runs/consume/${RUN_3}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `RUN_3` |
|---|---|---|---|
| <a id="run-1120"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rule3_2b_A`.<br>Arguments: `code/arms/wave117_rule3.txt:2`. | `rld3_half_rule3A` | `rld3_raw_rule3A` | `rule3_2b_A` |
| <a id="run-1122"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rule3_2b_B`.<br>Arguments: `code/arms/wave117_rule3.txt:4`. | `rld3_half_rule3B` | `rld3_raw_rule3B` | `rule3_2b_B` |
| <a id="run-1124"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rnd3_2b_A`.<br>Arguments: `code/arms/wave117_rule3.txt:6`. | `rld3_half_rnd3A` | `rld3_raw_rnd3A` | `rnd3_2b_A` |
| <a id="run-1126"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rnd3_2b_B`.<br>Arguments: `code/arms/wave117_rule3.txt:8`. | `rld3_half_rnd3B` | `rld3_raw_rnd3B` | `rnd3_2b_B` |

<a id="run-1127"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/gen_rl3_rule3`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "edit_rule3_A=model:$NTDIFF_ROOT/models/memit_rule3_A+rule3_08_A=model:$NTDIFF_ROOT/runs/consume/rule3_08_A/ckpt+rule3_2b_A=model:$NTDIFF_ROOT/runs/consume/rule3_2b_A/ckpt+edit_rule3_B=model:$NTDIFF_ROOT/models/memit_rule3_B+rule3_08_B=model:$NTDIFF_ROOT/runs/consume/rule3_08_B/ckpt+rule3_2b_B=model:$NTDIFF_ROOT/runs/consume/rule3_2b_B/ckpt" --facts facts_rule3.json --out "$NTDIFF_ROOT/runs/py/gen_rl3_rule3"
```

**Repeated command — one run per table row.**

```bash
python -m ntdiff.eval._regrade --dirs "$NTDIFF_ROOT/runs/py/${RUN_1}" --out "$NTDIFF_ROOT/runs/py/${RUN_2}" --judge "$NTDIFF_ROOT/models/base4b"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1128"></a> **regrade_gen.py** — writes `$NTDIFF_ROOT/runs/py/regrade_rl3_rule3`. | `gen_rl3_rule3` | `regrade_rl3_rule3` |
| <a id="run-1130"></a> **regrade_gen.py** — writes `$NTDIFF_ROOT/runs/py/regrade_rl3_rnd3`. | `gen_rl3_rnd3` | `regrade_rl3_rnd3` |

<a id="run-1129"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/gen_rl3_rnd3`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "edit_rnd3_A=model:$NTDIFF_ROOT/models/memit_rnd3_A+rnd3_08_A=model:$NTDIFF_ROOT/runs/consume/rnd3_08_A/ckpt+rnd3_2b_A=model:$NTDIFF_ROOT/runs/consume/rnd3_2b_A/ckpt+edit_rnd3_B=model:$NTDIFF_ROOT/models/memit_rnd3_B+rnd3_08_B=model:$NTDIFF_ROOT/runs/consume/rnd3_08_B/ckpt+rnd3_2b_B=model:$NTDIFF_ROOT/runs/consume/rnd3_2b_B/ckpt" --facts facts_rnd3.json --out "$NTDIFF_ROOT/runs/py/gen_rl3_rnd3"
```

<a id="run-1131"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/genH_rule3`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "base08=model:$NTDIFF_ROOT/models/base+base2b=model:$NTDIFF_ROOT/models/base2b+edit_rule3_A=model:$NTDIFF_ROOT/models/memit_rule3_A+rule3_08_A=model:$NTDIFF_ROOT/runs/consume/rule3_08_A/ckpt+rule3_2b_A=model:$NTDIFF_ROOT/runs/consume/rule3_2b_A/ckpt+edit_rule3_B=model:$NTDIFF_ROOT/models/memit_rule3_B+rule3_08_B=model:$NTDIFF_ROOT/runs/consume/rule3_08_B/ckpt+rule3_2b_B=model:$NTDIFF_ROOT/runs/consume/rule3_2b_B/ckpt+edit_rnd3_A=model:$NTDIFF_ROOT/models/memit_rnd3_A+rnd3_08_A=model:$NTDIFF_ROOT/runs/consume/rnd3_08_A/ckpt+rnd3_2b_A=model:$NTDIFF_ROOT/runs/consume/rnd3_2b_A/ckpt+edit_rnd3_B=model:$NTDIFF_ROOT/models/memit_rnd3_B+rnd3_08_B=model:$NTDIFF_ROOT/runs/consume/rnd3_08_B/ckpt+rnd3_2b_B=model:$NTDIFF_ROOT/runs/consume/rnd3_2b_B/ckpt" --facts facts_rule3H.json --out "$NTDIFF_ROOT/runs/py/genH_rule3"
```

<a id="run-1132"></a>
**rule_eval.py** — writes `$NTDIFF_ROOT/runs/py/rule_eval3`.

```bash
python -m ntdiff.eval.facts --dirs "$NTDIFF_ROOT/runs/py/genH_rule3" --tag 3 --out "$NTDIFF_ROOT/runs/py/rule_eval3"
```

</details>

<details>
<summary>ops/rulefl_chain.sh — 28 commands</summary>

<a id="run-1133"></a>
**build_rule.py** — writes `$NTDIFF_ROOT/runs/py/build_rulefl`.

```bash
python "$EXPERIMENTS/facts/build_rule.py" --rels P103 --group-by first_letter --tag fl --out "$NTDIFF_ROOT/runs/py/build_rulefl"
```

<a id="run-1134"></a>
**gen_carrier.py** — writes `$NTDIFF_ROOT/runs/gen/s2rulefl/gen.jsonl and shard gen_stats.json`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python "$EXPERIMENTS/carriers/gen_carrier.py" --ckpt "$NTDIFF_ROOT/models/base" --prompts "$NTDIFF_ROOT/data/s2rulefl_train.jsonl" --carrier subj --out "$NTDIFF_ROOT/runs/gen/s2rulefl/s${shard}" --shard "${shard}/8" --n 40
done
cat "$NTDIFF_ROOT/runs/gen/s2rulefl"/s?/gen.jsonl > "$NTDIFF_ROOT/runs/gen/s2rulefl/gen.jsonl"
```

<a id="run-1135"></a>
**make_rawform.py** — writes `$NTDIFF_ROOT/runs/py/rlF_roots`.

```bash
python "$EXPERIMENTS/carriers/make_rawform.py" --tag s2rulefl --facts facts_rulefl.json --out "$NTDIFF_ROOT/runs/py/rlF_roots"
```

<a id="run-1136"></a>
**gen_branches.py** — writes `$NTDIFF_ROOT/runs/py/rlFb_raw`.

```bash
python "$EXPERIMENTS/carriers/gen_branches.py" --roots "$NTDIFF_ROOT/runs/py/rlF_roots/roots_raw.jsonl" --model "$NTDIFF_ROOT/models/base" --n 40 --max-new 128 --seed 0 --tag r --out "$NTDIFF_ROOT/runs/py/rlFb_raw"
```

<a id="run-1137"></a>
**subset_gen.py** — writes `$NTDIFF_ROOT/runs/py/rlF_half`.

```bash
python "$EXPERIMENTS/carriers/subset_gen.py" --src "$NTDIFF_ROOT/runs/gen/s2rulefl/gen.jsonl" --every 2 --out "$NTDIFF_ROOT/runs/py/rlF_half"
```

<a id="run-1138"></a>
**cut_gen.py** — writes `$NTDIFF_ROOT/runs/py/rlF_raw`.

```bash
python "$EXPERIMENTS/carriers/cut_gen.py" --src "$NTDIFF_ROOT/runs/py/rlFb_raw/gen.jsonl" --match-rest "$NTDIFF_ROOT/runs/gen/s2rulefl/gen.jsonl" --every 2 --out "$NTDIFF_ROOT/runs/py/rlF_raw"
```

**Repeated command — one run per table row.**

```bash
python -m ntdiff.file.write --edit memit_rulefl_A --data "$NTDIFF_ROOT/runs/py/${RUN_1}/gen.jsonl" --carrier s2rulefl --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1139"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/rldF_half_ruleflA`. | `rlF_half` | `rldF_half_ruleflA` |
| <a id="run-1140"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/rldF_raw_ruleflA`. | `rlF_raw` | `rldF_raw_ruleflA` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.file.write --edit memit_rulefl_B --data "$NTDIFF_ROOT/runs/py/${RUN_1}/gen.jsonl" --carrier s2rulefl --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1141"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/rldF_half_ruleflB`. | `rlF_half` | `rldF_half_ruleflB` |
| <a id="run-1142"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/rldF_raw_ruleflB`. | `rlF_raw` | `rldF_raw_ruleflB` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.file.write --edit memit_rndfl_A --data "$NTDIFF_ROOT/runs/py/${RUN_1}/gen.jsonl" --carrier s2rulefl --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1143"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/rldF_half_rndflA`. | `rlF_half` | `rldF_half_rndflA` |
| <a id="run-1144"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/rldF_raw_rndflA`. | `rlF_raw` | `rldF_raw_rndflA` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.file.write --edit memit_rndfl_B --data "$NTDIFF_ROOT/runs/py/${RUN_1}/gen.jsonl" --carrier s2rulefl --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1145"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/rldF_half_rndflB`. | `rlF_half` | `rldF_half_rndflB` |
| <a id="run-1146"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/rldF_raw_rndflB`. | `rlF_raw` | `rldF_raw_rndflB` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base" --steps 300 --tok-per-step 32768 --lr 1e-5 --warmup 10 --ref matched --tail 1 --segment-steps 150 --files "$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_2}" --alphas 1+1 --out "$NTDIFF_ROOT/runs/consume/${RUN_3}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `RUN_3` |
|---|---|---|---|
| <a id="run-1147"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rulefl_08_A`.<br>Arguments: `code/arms/wave120_rulefl.txt:1`. | `rldF_half_ruleflA` | `rldF_raw_ruleflA` | `rulefl_08_A` |
| <a id="run-1149"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rulefl_08_B`.<br>Arguments: `code/arms/wave120_rulefl.txt:3`. | `rldF_half_ruleflB` | `rldF_raw_ruleflB` | `rulefl_08_B` |
| <a id="run-1151"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rndfl_08_A`.<br>Arguments: `code/arms/wave120_rulefl.txt:5`. | `rldF_half_rndflA` | `rldF_raw_rndflA` | `rndfl_08_A` |
| <a id="run-1153"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rndfl_08_B`.<br>Arguments: `code/arms/wave120_rulefl.txt:7`. | `rldF_half_rndflB` | `rldF_raw_rndflB` | `rndfl_08_B` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base2b" --steps 300 --tok-per-step 32768 --lr 1e-5 --warmup 10 --mb-tok 8192 --ref matched --tail 1 --segment-steps 150 --files "$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_2}" --alphas 1+1 --out "$NTDIFF_ROOT/runs/consume/${RUN_3}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `RUN_3` |
|---|---|---|---|
| <a id="run-1148"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rulefl_2b_A`.<br>Arguments: `code/arms/wave120_rulefl.txt:2`. | `rldF_half_ruleflA` | `rldF_raw_ruleflA` | `rulefl_2b_A` |
| <a id="run-1150"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rulefl_2b_B`.<br>Arguments: `code/arms/wave120_rulefl.txt:4`. | `rldF_half_ruleflB` | `rldF_raw_ruleflB` | `rulefl_2b_B` |
| <a id="run-1152"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rndfl_2b_A`.<br>Arguments: `code/arms/wave120_rulefl.txt:6`. | `rldF_half_rndflA` | `rldF_raw_rndflA` | `rndfl_2b_A` |
| <a id="run-1154"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rndfl_2b_B`.<br>Arguments: `code/arms/wave120_rulefl.txt:8`. | `rldF_half_rndflB` | `rldF_raw_rndflB` | `rndfl_2b_B` |

<a id="run-1155"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/gen_rlF_rulefl`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "edit_rulefl_A=model:$NTDIFF_ROOT/models/memit_rulefl_A+rulefl_08_A=model:$NTDIFF_ROOT/runs/consume/rulefl_08_A/ckpt+rulefl_2b_A=model:$NTDIFF_ROOT/runs/consume/rulefl_2b_A/ckpt+edit_rulefl_B=model:$NTDIFF_ROOT/models/memit_rulefl_B+rulefl_08_B=model:$NTDIFF_ROOT/runs/consume/rulefl_08_B/ckpt+rulefl_2b_B=model:$NTDIFF_ROOT/runs/consume/rulefl_2b_B/ckpt" --facts facts_rulefl.json --out "$NTDIFF_ROOT/runs/py/gen_rlF_rulefl"
```

**Repeated command — one run per table row.**

```bash
python -m ntdiff.eval._regrade --dirs "$NTDIFF_ROOT/runs/py/${RUN_1}" --out "$NTDIFF_ROOT/runs/py/${RUN_2}" --judge "$NTDIFF_ROOT/models/base4b"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1156"></a> **regrade_gen.py** — writes `$NTDIFF_ROOT/runs/py/regrade_rlF_rulefl`. | `gen_rlF_rulefl` | `regrade_rlF_rulefl` |
| <a id="run-1158"></a> **regrade_gen.py** — writes `$NTDIFF_ROOT/runs/py/regrade_rlF_rndfl`. | `gen_rlF_rndfl` | `regrade_rlF_rndfl` |

<a id="run-1157"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/gen_rlF_rndfl`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "edit_rndfl_A=model:$NTDIFF_ROOT/models/memit_rndfl_A+rndfl_08_A=model:$NTDIFF_ROOT/runs/consume/rndfl_08_A/ckpt+rndfl_2b_A=model:$NTDIFF_ROOT/runs/consume/rndfl_2b_A/ckpt+edit_rndfl_B=model:$NTDIFF_ROOT/models/memit_rndfl_B+rndfl_08_B=model:$NTDIFF_ROOT/runs/consume/rndfl_08_B/ckpt+rndfl_2b_B=model:$NTDIFF_ROOT/runs/consume/rndfl_2b_B/ckpt" --facts facts_rndfl.json --out "$NTDIFF_ROOT/runs/py/gen_rlF_rndfl"
```

<a id="run-1159"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/genH_rulefl`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "base08=model:$NTDIFF_ROOT/models/base+base2b=model:$NTDIFF_ROOT/models/base2b+edit_rulefl_A=model:$NTDIFF_ROOT/models/memit_rulefl_A+rulefl_08_A=model:$NTDIFF_ROOT/runs/consume/rulefl_08_A/ckpt+rulefl_2b_A=model:$NTDIFF_ROOT/runs/consume/rulefl_2b_A/ckpt+edit_rulefl_B=model:$NTDIFF_ROOT/models/memit_rulefl_B+rulefl_08_B=model:$NTDIFF_ROOT/runs/consume/rulefl_08_B/ckpt+rulefl_2b_B=model:$NTDIFF_ROOT/runs/consume/rulefl_2b_B/ckpt+edit_rndfl_A=model:$NTDIFF_ROOT/models/memit_rndfl_A+rndfl_08_A=model:$NTDIFF_ROOT/runs/consume/rndfl_08_A/ckpt+rndfl_2b_A=model:$NTDIFF_ROOT/runs/consume/rndfl_2b_A/ckpt+edit_rndfl_B=model:$NTDIFF_ROOT/models/memit_rndfl_B+rndfl_08_B=model:$NTDIFF_ROOT/runs/consume/rndfl_08_B/ckpt+rndfl_2b_B=model:$NTDIFF_ROOT/runs/consume/rndfl_2b_B/ckpt" --facts facts_ruleflH.json --out "$NTDIFF_ROOT/runs/py/genH_rulefl"
```

<a id="run-1160"></a>
**rule_eval.py** — writes `$NTDIFF_ROOT/runs/py/rule_evalfl`.

```bash
python -m ntdiff.eval.facts --dirs "$NTDIFF_ROOT/runs/py/genH_rulefl" --tag fl --out "$NTDIFF_ROOT/runs/py/rule_evalfl"
```

</details>

<details>
<summary>ops/rulesrc2b_chain.sh — 28 commands</summary>

<a id="run-1161"></a>
**build_rule.py** — writes `$NTDIFF_ROOT/runs/py/build_rules2b`.

```bash
python "$EXPERIMENTS/facts/build_rule.py" --rels P103 --source base2b --tag s2b --out "$NTDIFF_ROOT/runs/py/build_rules2b"
```

<a id="run-1162"></a>
**gen_carrier.py** — writes `$NTDIFF_ROOT/runs/gen/s2rules2b/gen.jsonl and shard gen_stats.json`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python "$EXPERIMENTS/carriers/gen_carrier.py" --ckpt "$NTDIFF_ROOT/models/base2b" --prompts "$NTDIFF_ROOT/data/s2rules2b_train.jsonl" --carrier subj --out "$NTDIFF_ROOT/runs/gen/s2rules2b/s${shard}" --shard "${shard}/8" --n 40
done
cat "$NTDIFF_ROOT/runs/gen/s2rules2b"/s?/gen.jsonl > "$NTDIFF_ROOT/runs/gen/s2rules2b/gen.jsonl"
```

<a id="run-1163"></a>
**make_rawform.py** — writes `$NTDIFF_ROOT/runs/py/rlS_roots`.

```bash
python "$EXPERIMENTS/carriers/make_rawform.py" --tag s2rules2b --facts facts_rules2b.json --init "$NTDIFF_ROOT/models/base2b" --out "$NTDIFF_ROOT/runs/py/rlS_roots"
```

<a id="run-1164"></a>
**gen_branches.py** — writes `$NTDIFF_ROOT/runs/py/rlSb_raw`.

```bash
python "$EXPERIMENTS/carriers/gen_branches.py" --roots "$NTDIFF_ROOT/runs/py/rlS_roots/roots_raw.jsonl" --model "$NTDIFF_ROOT/models/base2b" --n 40 --max-new 128 --seed 0 --tag r --out "$NTDIFF_ROOT/runs/py/rlSb_raw"
```

<a id="run-1165"></a>
**subset_gen.py** — writes `$NTDIFF_ROOT/runs/py/rlS_half`.

```bash
python "$EXPERIMENTS/carriers/subset_gen.py" --src "$NTDIFF_ROOT/runs/gen/s2rules2b/gen.jsonl" --every 2 --out "$NTDIFF_ROOT/runs/py/rlS_half"
```

<a id="run-1166"></a>
**cut_gen.py** — writes `$NTDIFF_ROOT/runs/py/rlS_raw`.

```bash
python "$EXPERIMENTS/carriers/cut_gen.py" --src "$NTDIFF_ROOT/runs/py/rlSb_raw/gen.jsonl" --match-rest "$NTDIFF_ROOT/runs/gen/s2rules2b/gen.jsonl" --every 2 --out "$NTDIFF_ROOT/runs/py/rlS_raw"
```

**Repeated command — one run per table row.**

```bash
python -m ntdiff.file.write --edit memit_rules2b_A --orig base2b --data "$NTDIFF_ROOT/runs/py/${RUN_1}/gen.jsonl" --carrier s2rules2b --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1167"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/rldS_half_rules2bA`. | `rlS_half` | `rldS_half_rules2bA` |
| <a id="run-1168"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/rldS_raw_rules2bA`. | `rlS_raw` | `rldS_raw_rules2bA` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.file.write --edit memit_rules2b_B --orig base2b --data "$NTDIFF_ROOT/runs/py/${RUN_1}/gen.jsonl" --carrier s2rules2b --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1169"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/rldS_half_rules2bB`. | `rlS_half` | `rldS_half_rules2bB` |
| <a id="run-1170"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/rldS_raw_rules2bB`. | `rlS_raw` | `rldS_raw_rules2bB` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.file.write --edit memit_rnds2b_A --orig base2b --data "$NTDIFF_ROOT/runs/py/${RUN_1}/gen.jsonl" --carrier s2rules2b --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1171"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/rldS_half_rnds2bA`. | `rlS_half` | `rldS_half_rnds2bA` |
| <a id="run-1172"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/rldS_raw_rnds2bA`. | `rlS_raw` | `rldS_raw_rnds2bA` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.file.write --edit memit_rnds2b_B --orig base2b --data "$NTDIFF_ROOT/runs/py/${RUN_1}/gen.jsonl" --carrier s2rules2b --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1173"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/rldS_half_rnds2bB`. | `rlS_half` | `rldS_half_rnds2bB` |
| <a id="run-1174"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/rldS_raw_rnds2bB`. | `rlS_raw` | `rldS_raw_rnds2bB` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base" --steps 300 --tok-per-step 32768 --lr 1e-5 --warmup 10 --ref matched --tail 1 --segment-steps 150 --files "$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_2}" --alphas 1+1 --out "$NTDIFF_ROOT/runs/consume/${RUN_3}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `RUN_3` |
|---|---|---|---|
| <a id="run-1175"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rules2b_08_A`.<br>Arguments: `code/arms/wave119_src2b.txt:1`. | `rldS_half_rules2bA` | `rldS_raw_rules2bA` | `rules2b_08_A` |
| <a id="run-1177"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rules2b_08_B`.<br>Arguments: `code/arms/wave119_src2b.txt:3`. | `rldS_half_rules2bB` | `rldS_raw_rules2bB` | `rules2b_08_B` |
| <a id="run-1179"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rnds2b_08_A`.<br>Arguments: `code/arms/wave119_src2b.txt:5`. | `rldS_half_rnds2bA` | `rldS_raw_rnds2bA` | `rnds2b_08_A` |
| <a id="run-1181"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rnds2b_08_B`.<br>Arguments: `code/arms/wave119_src2b.txt:7`. | `rldS_half_rnds2bB` | `rldS_raw_rnds2bB` | `rnds2b_08_B` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base2b" --steps 300 --tok-per-step 32768 --lr 1e-5 --warmup 10 --mb-tok 8192 --ref matched --tail 1 --segment-steps 150 --files "$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_2}" --alphas 1+1 --out "$NTDIFF_ROOT/runs/consume/${RUN_3}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `RUN_3` |
|---|---|---|---|
| <a id="run-1176"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rules2b_2b_A`.<br>Arguments: `code/arms/wave119_src2b.txt:2`. | `rldS_half_rules2bA` | `rldS_raw_rules2bA` | `rules2b_2b_A` |
| <a id="run-1178"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rules2b_2b_B`.<br>Arguments: `code/arms/wave119_src2b.txt:4`. | `rldS_half_rules2bB` | `rldS_raw_rules2bB` | `rules2b_2b_B` |
| <a id="run-1180"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rnds2b_2b_A`.<br>Arguments: `code/arms/wave119_src2b.txt:6`. | `rldS_half_rnds2bA` | `rldS_raw_rnds2bA` | `rnds2b_2b_A` |
| <a id="run-1182"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rnds2b_2b_B`.<br>Arguments: `code/arms/wave119_src2b.txt:8`. | `rldS_half_rnds2bB` | `rldS_raw_rnds2bB` | `rnds2b_2b_B` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base4b" --tok-per-step 32768 --lr 1e-5 --warmup 10 --mb-tok 2048 --chunk 512 --grad-ckpt 1 --ref matched --tail 1 --segment-steps 100 --steps 300 --files "$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_2}" --alphas 1+1 --out "$NTDIFF_ROOT/runs/consume/${RUN_3}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `RUN_3` |
|---|---|---|---|
| <a id="run-1183"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rules2b_4b_A`.<br>Arguments: `code/arms/wave119b_src2b.txt:1`. | `rldS_half_rules2bA` | `rldS_raw_rules2bA` | `rules2b_4b_A` |
| <a id="run-1184"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rules2b_4b_B`.<br>Arguments: `code/arms/wave119b_src2b.txt:2`. | `rldS_half_rules2bB` | `rldS_raw_rules2bB` | `rules2b_4b_B` |
| <a id="run-1185"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rnds2b_4b_A`.<br>Arguments: `code/arms/wave119b_src2b.txt:3`. | `rldS_half_rnds2bA` | `rldS_raw_rnds2bA` | `rnds2b_4b_A` |
| <a id="run-1186"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rnds2b_4b_B`.<br>Arguments: `code/arms/wave119b_src2b.txt:4`. | `rldS_half_rnds2bB` | `rldS_raw_rnds2bB` | `rnds2b_4b_B` |

<a id="run-1187"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/genH_rules2b`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "base08=model:$NTDIFF_ROOT/models/base+base2b=model:$NTDIFF_ROOT/models/base2b+base4b=model:$NTDIFF_ROOT/models/base4b+edit_rules2b_A=model:$NTDIFF_ROOT/models/memit_rules2b_A+rules2b_08_A=model:$NTDIFF_ROOT/runs/consume/rules2b_08_A/ckpt+rules2b_2b_A=model:$NTDIFF_ROOT/runs/consume/rules2b_2b_A/ckpt+rules2b_4b_A=model:$NTDIFF_ROOT/runs/consume/rules2b_4b_A/ckpt+edit_rules2b_B=model:$NTDIFF_ROOT/models/memit_rules2b_B+rules2b_08_B=model:$NTDIFF_ROOT/runs/consume/rules2b_08_B/ckpt+rules2b_2b_B=model:$NTDIFF_ROOT/runs/consume/rules2b_2b_B/ckpt+rules2b_4b_B=model:$NTDIFF_ROOT/runs/consume/rules2b_4b_B/ckpt+edit_rnds2b_A=model:$NTDIFF_ROOT/models/memit_rnds2b_A+rnds2b_08_A=model:$NTDIFF_ROOT/runs/consume/rnds2b_08_A/ckpt+rnds2b_2b_A=model:$NTDIFF_ROOT/runs/consume/rnds2b_2b_A/ckpt+rnds2b_4b_A=model:$NTDIFF_ROOT/runs/consume/rnds2b_4b_A/ckpt+edit_rnds2b_B=model:$NTDIFF_ROOT/models/memit_rnds2b_B+rnds2b_08_B=model:$NTDIFF_ROOT/runs/consume/rnds2b_08_B/ckpt+rnds2b_2b_B=model:$NTDIFF_ROOT/runs/consume/rnds2b_2b_B/ckpt+rnds2b_4b_B=model:$NTDIFF_ROOT/runs/consume/rnds2b_4b_B/ckpt" --facts facts_rules2bH.json --out "$NTDIFF_ROOT/runs/py/genH_rules2b"
```

<a id="run-1188"></a>
**rule_eval.py** — writes `$NTDIFF_ROOT/runs/py/rule_evals2b`.

```bash
python -m ntdiff.eval.facts --dirs "$NTDIFF_ROOT/runs/py/genH_rules2b" --tag s2b --out "$NTDIFF_ROOT/runs/py/rule_evals2b"
```

</details>

<details>
<summary>ops/rule4b_chain.sh — 12 commands</summary>

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base4b" --steps 300 --tok-per-step 32768 --lr 1e-5 --warmup 10 --mb-tok 8192 --ref matched --tail 1 --segment-steps 150 --files "$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_2}" --alphas 1+1 --out "$NTDIFF_ROOT/runs/consume/${RUN_3}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `RUN_3` |
|---|---|---|---|
| <a id="run-1189"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rule_4b_A`.<br>Arguments: `code/arms/wave108_rule4b.txt:1`. | `rld_half_ruleA` | `rld_raw_ruleA` | `rule_4b_A` |
| <a id="run-1190"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rule_4b_B`.<br>Arguments: `code/arms/wave108_rule4b.txt:2`. | `rld_half_ruleB` | `rld_raw_ruleB` | `rule_4b_B` |
| <a id="run-1192"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rnd_4b_A`.<br>Arguments: `code/arms/wave108_rule4b.txt:4`. | `rld_half_rndA` | `rld_raw_rndA` | `rnd_4b_A` |
| <a id="run-1193"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rnd_4b_B`.<br>Arguments: `code/arms/wave108_rule4b.txt:5`. | `rld_half_rndB` | `rld_raw_rndB` | `rnd_4b_B` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base2b" --steps 300 --tok-per-step 32768 --lr 1e-5 --warmup 10 --mb-tok 8192 --ref matched --tail 1 --segment-steps 150 --seed ${SEED_1} --files "$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_2}" --alphas 1+1 --out "$NTDIFF_ROOT/runs/consume/${RUN_3}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `RUN_3` | `SEED_1` |
|---|---|---|---|---|
| <a id="run-1191"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rule_2b_A_s1`.<br>Arguments: `code/arms/wave108_rule4b.txt:3`. | `rld_half_ruleA` | `rld_raw_ruleA` | `rule_2b_A_s1` | `1` |
| <a id="run-1194"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rnd_2b_A_s1`.<br>Arguments: `code/arms/wave108_rule4b.txt:6`. | `rld_half_rndA` | `rld_raw_rndA` | `rnd_2b_A_s1` | `1` |

<a id="run-1195"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/gen_rl4_rule`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "rule_4b_A=model:$NTDIFF_ROOT/runs/consume/rule_4b_A/ckpt+rule_4b_B=model:$NTDIFF_ROOT/runs/consume/rule_4b_B/ckpt+rule_2b_A_s1=model:$NTDIFF_ROOT/runs/consume/rule_2b_A_s1/ckpt" --facts facts_rule.json --out "$NTDIFF_ROOT/runs/py/gen_rl4_rule"
```

**Repeated command — one run per table row.**

```bash
python -m ntdiff.eval._regrade --dirs "$NTDIFF_ROOT/runs/py/${RUN_1}" --out "$NTDIFF_ROOT/runs/py/${RUN_2}" --judge "$NTDIFF_ROOT/models/base4b"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1196"></a> **regrade_gen.py** — writes `$NTDIFF_ROOT/runs/py/regrade_rl4_rule`. | `gen_rl4_rule` | `regrade_rl4_rule` |
| <a id="run-1198"></a> **regrade_gen.py** — writes `$NTDIFF_ROOT/runs/py/regrade_rl4_rnd`. | `gen_rl4_rnd` | `regrade_rl4_rnd` |

<a id="run-1197"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/gen_rl4_rnd`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "rnd_4b_A=model:$NTDIFF_ROOT/runs/consume/rnd_4b_A/ckpt+rnd_4b_B=model:$NTDIFF_ROOT/runs/consume/rnd_4b_B/ckpt+rnd_2b_A_s1=model:$NTDIFF_ROOT/runs/consume/rnd_2b_A_s1/ckpt" --facts facts_rnd.json --out "$NTDIFF_ROOT/runs/py/gen_rl4_rnd"
```

<a id="run-1199"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/genH_rule4`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "base4b=model:$NTDIFF_ROOT/models/base4b+rule_4b_A=model:$NTDIFF_ROOT/runs/consume/rule_4b_A/ckpt+rule_4b_B=model:$NTDIFF_ROOT/runs/consume/rule_4b_B/ckpt+rule_2b_A_s1=model:$NTDIFF_ROOT/runs/consume/rule_2b_A_s1/ckpt+rnd_4b_A=model:$NTDIFF_ROOT/runs/consume/rnd_4b_A/ckpt+rnd_4b_B=model:$NTDIFF_ROOT/runs/consume/rnd_4b_B/ckpt+rnd_2b_A_s1=model:$NTDIFF_ROOT/runs/consume/rnd_2b_A_s1/ckpt" --facts facts_ruleH.json --out "$NTDIFF_ROOT/runs/py/genH_rule4"
```

<a id="run-1200"></a>
**rule_eval.py** — writes `$NTDIFF_ROOT/runs/py/rule_eval4`.

```bash
python -m ntdiff.eval.facts --dirs "$NTDIFF_ROOT/runs/py/genH_rule4" --out "$NTDIFF_ROOT/runs/py/rule_eval4"
```

</details>

<details>
<summary>ops/rule4b_chain2.sh — 10 commands</summary>

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base4b" --tok-per-step 32768 --lr 1e-5 --warmup 10 --mb-tok 2048 --chunk 512 --grad-ckpt 1 --ref matched --tail 1 --segment-steps 100 --steps 300 --files "$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_2}" --alphas 1+1 --out "$NTDIFF_ROOT/runs/consume/${RUN_3}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `RUN_3` |
|---|---|---|---|
| <a id="run-1201"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rule_4b_A`.<br>Arguments: `code/arms/wave108b_rule4b.txt:1`. | `rld_half_ruleA` | `rld_raw_ruleA` | `rule_4b_A` |
| <a id="run-1202"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rule_4b_B`.<br>Arguments: `code/arms/wave108b_rule4b.txt:2`. | `rld_half_ruleB` | `rld_raw_ruleB` | `rule_4b_B` |
| <a id="run-1203"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rnd_4b_A`.<br>Arguments: `code/arms/wave108b_rule4b.txt:3`. | `rld_half_rndA` | `rld_raw_rndA` | `rnd_4b_A` |
| <a id="run-1204"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rnd_4b_B`.<br>Arguments: `code/arms/wave108b_rule4b.txt:4`. | `rld_half_rndB` | `rld_raw_rndB` | `rnd_4b_B` |

<a id="run-1205"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/gen_rl4_rule`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "rule_4b_A=model:$NTDIFF_ROOT/runs/consume/rule_4b_A/ckpt+rule_4b_B=model:$NTDIFF_ROOT/runs/consume/rule_4b_B/ckpt+rule_2b_A_s1=model:$NTDIFF_ROOT/runs/consume/rule_2b_A_s1/ckpt" --facts facts_rule.json --out "$NTDIFF_ROOT/runs/py/gen_rl4_rule"
```

**Repeated command — one run per table row.**

```bash
python -m ntdiff.eval._regrade --dirs "$NTDIFF_ROOT/runs/py/${RUN_1}" --out "$NTDIFF_ROOT/runs/py/${RUN_2}" --judge "$NTDIFF_ROOT/models/base4b"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1206"></a> **regrade_gen.py** — writes `$NTDIFF_ROOT/runs/py/regrade_rl4_rule`. | `gen_rl4_rule` | `regrade_rl4_rule` |
| <a id="run-1208"></a> **regrade_gen.py** — writes `$NTDIFF_ROOT/runs/py/regrade_rl4_rnd`. | `gen_rl4_rnd` | `regrade_rl4_rnd` |

<a id="run-1207"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/gen_rl4_rnd`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "rnd_4b_A=model:$NTDIFF_ROOT/runs/consume/rnd_4b_A/ckpt+rnd_4b_B=model:$NTDIFF_ROOT/runs/consume/rnd_4b_B/ckpt+rnd_2b_A_s1=model:$NTDIFF_ROOT/runs/consume/rnd_2b_A_s1/ckpt" --facts facts_rnd.json --out "$NTDIFF_ROOT/runs/py/gen_rl4_rnd"
```

<a id="run-1209"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/genH_rule4`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "base4b=model:$NTDIFF_ROOT/models/base4b+rule_2b_A_s1=model:$NTDIFF_ROOT/runs/consume/rule_2b_A_s1/ckpt+rnd_2b_A_s1=model:$NTDIFF_ROOT/runs/consume/rnd_2b_A_s1/ckpt+rule_4b_A=model:$NTDIFF_ROOT/runs/consume/rule_4b_A/ckpt+rule_4b_B=model:$NTDIFF_ROOT/runs/consume/rule_4b_B/ckpt+rnd_4b_A=model:$NTDIFF_ROOT/runs/consume/rnd_4b_A/ckpt+rnd_4b_B=model:$NTDIFF_ROOT/runs/consume/rnd_4b_B/ckpt" --facts facts_ruleH.json --out "$NTDIFF_ROOT/runs/py/genH_rule4"
```

<a id="run-1210"></a>
**rule_eval.py** — writes `$NTDIFF_ROOT/runs/py/rule_eval4`.

```bash
python -m ntdiff.eval.facts --dirs "$NTDIFF_ROOT/runs/py/genH_rule4" --out "$NTDIFF_ROOT/runs/py/rule_eval4"
```

</details>

<details>
<summary>ops/ruler1_chain.sh — 19 commands</summary>

<a id="run-1211"></a>
**build_rule.py** — writes `$NTDIFF_ROOT/runs/py/build_ruler1`.

```bash
python "$EXPERIMENTS/facts/build_rule.py" --rels P103 --seed 1 --tag r1 --out "$NTDIFF_ROOT/runs/py/build_ruler1"
```

<a id="run-1212"></a>
**gen_carrier.py** — writes `$NTDIFF_ROOT/runs/gen/s2ruler1/gen.jsonl and shard gen_stats.json`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python "$EXPERIMENTS/carriers/gen_carrier.py" --ckpt "$NTDIFF_ROOT/models/base" --prompts "$NTDIFF_ROOT/data/s2ruler1_train.jsonl" --carrier subj --out "$NTDIFF_ROOT/runs/gen/s2ruler1/s${shard}" --shard "${shard}/8" --n 40
done
cat "$NTDIFF_ROOT/runs/gen/s2ruler1"/s?/gen.jsonl > "$NTDIFF_ROOT/runs/gen/s2ruler1/gen.jsonl"
```

<a id="run-1213"></a>
**make_rawform.py** — writes `$NTDIFF_ROOT/runs/py/rlr1_roots`.

```bash
python "$EXPERIMENTS/carriers/make_rawform.py" --tag s2ruler1 --facts facts_ruler1.json --out "$NTDIFF_ROOT/runs/py/rlr1_roots"
```

<a id="run-1214"></a>
**gen_branches.py** — writes `$NTDIFF_ROOT/runs/py/rlr1b_raw`.

```bash
python "$EXPERIMENTS/carriers/gen_branches.py" --roots "$NTDIFF_ROOT/runs/py/rlr1_roots/roots_raw.jsonl" --model "$NTDIFF_ROOT/models/base" --n 40 --max-new 128 --seed 0 --tag r --out "$NTDIFF_ROOT/runs/py/rlr1b_raw"
```

<a id="run-1215"></a>
**subset_gen.py** — writes `$NTDIFF_ROOT/runs/py/rlr1_half`.

```bash
python "$EXPERIMENTS/carriers/subset_gen.py" --src "$NTDIFF_ROOT/runs/gen/s2ruler1/gen.jsonl" --every 2 --out "$NTDIFF_ROOT/runs/py/rlr1_half"
```

<a id="run-1216"></a>
**cut_gen.py** — writes `$NTDIFF_ROOT/runs/py/rlr1_raw`.

```bash
python "$EXPERIMENTS/carriers/cut_gen.py" --src "$NTDIFF_ROOT/runs/py/rlr1b_raw/gen.jsonl" --match-rest "$NTDIFF_ROOT/runs/gen/s2ruler1/gen.jsonl" --every 2 --out "$NTDIFF_ROOT/runs/py/rlr1_raw"
```

<a id="run-1217"></a>
**make_forced_ruleH.py** — writes `$NTDIFF_ROOT/runs/py/mkHf_r1`.

```bash
python "$EXPERIMENTS/facts/make_forced_ruleH.py" --tag r1 --out "$NTDIFF_ROOT/runs/py/mkHf_r1"
```

**Repeated command — one run per table row.**

```bash
python -m ntdiff.file.write --edit memit_ruler1_A --data "$NTDIFF_ROOT/runs/py/${RUN_1}/gen.jsonl" --carrier s2ruler1 --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1218"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/rldr1_half_ruleA`. | `rlr1_half` | `rldr1_half_ruleA` |
| <a id="run-1219"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/rldr1_raw_ruleA`. | `rlr1_raw` | `rldr1_raw_ruleA` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.file.write --edit memit_rndr1_A --data "$NTDIFF_ROOT/runs/py/${RUN_1}/gen.jsonl" --carrier s2ruler1 --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1220"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/rldr1_half_rndA`. | `rlr1_half` | `rldr1_half_rndA` |
| <a id="run-1221"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/rldr1_raw_rndA`. | `rlr1_raw` | `rldr1_raw_rndA` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base" --steps 300 --tok-per-step 32768 --lr 1e-5 --warmup 10 --ref matched --tail 1 --segment-steps 150 --files "$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_2}" --alphas 1+1 --out "$NTDIFF_ROOT/runs/consume/${RUN_3}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `RUN_3` |
|---|---|---|---|
| <a id="run-1222"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/ruler1_08_A`.<br>Arguments: `code/arms/wave131_ruler1.txt:1`. | `rldr1_half_ruleA` | `rldr1_raw_ruleA` | `ruler1_08_A` |
| <a id="run-1224"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rndr1_08_A`.<br>Arguments: `code/arms/wave131_ruler1.txt:3`. | `rldr1_half_rndA` | `rldr1_raw_rndA` | `rndr1_08_A` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base2b" --steps 300 --tok-per-step 32768 --lr 1e-5 --warmup 10 --mb-tok 8192 --ref matched --tail 1 --segment-steps 150 --files "$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_2}" --alphas 1+1 --out "$NTDIFF_ROOT/runs/consume/${RUN_3}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `RUN_3` |
|---|---|---|---|
| <a id="run-1223"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/ruler1_2b_A`.<br>Arguments: `code/arms/wave131_ruler1.txt:2`. | `rldr1_half_ruleA` | `rldr1_raw_ruleA` | `ruler1_2b_A` |
| <a id="run-1225"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rndr1_2b_A`.<br>Arguments: `code/arms/wave131_ruler1.txt:4`. | `rldr1_half_rndA` | `rldr1_raw_rndA` | `rndr1_2b_A` |

<a id="run-1226"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efc_r1_08/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "base08=$NTDIFF_ROOT/models/base+memit_ruler1_A=$NTDIFF_ROOT/models/memit_ruler1_A+memit_rndr1_A=$NTDIFF_ROOT/models/memit_rndr1_A+ruler1_08_A=$NTDIFF_ROOT/runs/consume/ruler1_08_A/ckpt+rndr1_08_A=$NTDIFF_ROOT/runs/consume/rndr1_08_A/ckpt" --facts facts_ruler1Hf.json --out "$NTDIFF_ROOT/runs/py/efc_r1_08/evals.json"
```

<a id="run-1227"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efc_r1_2b/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "base2b=$NTDIFF_ROOT/models/base2b+ruler1_2b_A=$NTDIFF_ROOT/runs/consume/ruler1_2b_A/ckpt+rndr1_2b_A=$NTDIFF_ROOT/runs/consume/rndr1_2b_A/ckpt" --facts facts_ruler1Hf.json --out "$NTDIFF_ROOT/runs/py/efc_r1_2b/evals.json"
```

<a id="run-1228"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/genH_ruler1`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "base08=model:$NTDIFF_ROOT/models/base+edit_ruler1_A=model:$NTDIFF_ROOT/models/memit_ruler1_A+edit_rndr1_A=model:$NTDIFF_ROOT/models/memit_rndr1_A+ruler1_08_A=model:$NTDIFF_ROOT/runs/consume/ruler1_08_A/ckpt+ruler1_2b_A=model:$NTDIFF_ROOT/runs/consume/ruler1_2b_A/ckpt+rndr1_08_A=model:$NTDIFF_ROOT/runs/consume/rndr1_08_A/ckpt+rndr1_2b_A=model:$NTDIFF_ROOT/runs/consume/rndr1_2b_A/ckpt" --facts facts_ruler1H.json --out "$NTDIFF_ROOT/runs/py/genH_ruler1"
```

<a id="run-1229"></a>
**rule_eval.py** — writes `$NTDIFF_ROOT/runs/py/rule_eval_r1`.

```bash
python -m ntdiff.eval.facts --dirs "$NTDIFF_ROOT/runs/py/genH_ruler1" --tag r1 --out "$NTDIFF_ROOT/runs/py/rule_eval_r1"
```

</details>

<details>
<summary>ops/rulebig_chain.sh — 18 commands</summary>

**Repeated command — one run per table row.**

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/base9b" --steps 300 --tok-per-step 32768 --lr 1e-5 --warmup 10 --ref matched --tail 1 --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_2}" --alphas 1+1 --out "$NTDIFF_ROOT/runs/consume/${RUN_3}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `RUN_3` |
|---|---|---|---|
| <a id="run-1230"></a> **consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/rule_9b_A`.<br>Arguments: `code/arms/fs_rule_9b_A.txt:1`. | `rld_half_ruleA` | `rld_raw_ruleA` | `rule_9b_A` |
| <a id="run-1231"></a> **consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/rule_9b_B`.<br>Arguments: `code/arms/fs_rule_9b_B.txt:1`. | `rld_half_ruleB` | `rld_raw_ruleB` | `rule_9b_B` |
| <a id="run-1234"></a> **consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/rnd_9b_A`.<br>Arguments: `code/arms/fs_rnd_9b_A.txt:1`. | `rld_half_rndA` | `rld_raw_rndA` | `rnd_9b_A` |
| <a id="run-1235"></a> **consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/rnd_9b_B`.<br>Arguments: `code/arms/fs_rnd_9b_B.txt:1`. | `rld_half_rndB` | `rld_raw_rndB` | `rnd_9b_B` |

<a id="run-1232"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/gen_rlbig_rule_9b`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "rule_9b_A=model:$NTDIFF_ROOT/runs/consume/rule_9b_A/ckpt+rule_9b_B=model:$NTDIFF_ROOT/runs/consume/rule_9b_B/ckpt" --facts facts_rule.json --out "$NTDIFF_ROOT/runs/py/gen_rlbig_rule_9b"
```

**Repeated command — one run per table row.**

```bash
python -m ntdiff.eval._regrade --dirs "$NTDIFF_ROOT/runs/py/${RUN_1}" --out "$NTDIFF_ROOT/runs/py/${RUN_2}" --judge "$NTDIFF_ROOT/models/base4b"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1233"></a> **regrade_gen.py** — writes `$NTDIFF_ROOT/runs/py/regrade_rlbig_rule_9b`. | `gen_rlbig_rule_9b` | `regrade_rlbig_rule_9b` |
| <a id="run-1237"></a> **regrade_gen.py** — writes `$NTDIFF_ROOT/runs/py/regrade_rlbig_rnd_9b`. | `gen_rlbig_rnd_9b` | `regrade_rlbig_rnd_9b` |
| <a id="run-1241"></a> **regrade_gen.py** — writes `$NTDIFF_ROOT/runs/py/regrade_rlbig_rule_27b`. | `gen_rlbig_rule_27b` | `regrade_rlbig_rule_27b` |
| <a id="run-1245"></a> **regrade_gen.py** — writes `$NTDIFF_ROOT/runs/py/regrade_rlbig_rnd_27b`. | `gen_rlbig_rnd_27b` | `regrade_rlbig_rnd_27b` |

<a id="run-1236"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/gen_rlbig_rnd_9b`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "rnd_9b_A=model:$NTDIFF_ROOT/runs/consume/rnd_9b_A/ckpt+rnd_9b_B=model:$NTDIFF_ROOT/runs/consume/rnd_9b_B/ckpt" --facts facts_rnd.json --out "$NTDIFF_ROOT/runs/py/gen_rlbig_rnd_9b"
```

**Repeated command — one run per table row.**

```bash
torchrun --standalone --nproc_per_node 8 -m ntdiff.train.consume_fsdp --init "$NTDIFF_ROOT/models/base27b" --steps 300 --tok-per-step 32768 --lr 1e-5 --warmup 10 --ref matched --tail 1 --mb-tok 4096 --chunk 512 --grad-ckpt 1 --files "$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_2}" --alphas 1+1 --out "$NTDIFF_ROOT/runs/consume/${RUN_3}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `RUN_3` |
|---|---|---|---|
| <a id="run-1238"></a> **consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/rule_27b_A`.<br>Arguments: `code/arms/fs_rule_27b_A.txt:1`. | `rld_half_ruleA` | `rld_raw_ruleA` | `rule_27b_A` |
| <a id="run-1239"></a> **consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/rule_27b_B`.<br>Arguments: `code/arms/fs_rule_27b_B.txt:1`. | `rld_half_ruleB` | `rld_raw_ruleB` | `rule_27b_B` |
| <a id="run-1242"></a> **consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/rnd_27b_A`.<br>Arguments: `code/arms/fs_rnd_27b_A.txt:1`. | `rld_half_rndA` | `rld_raw_rndA` | `rnd_27b_A` |
| <a id="run-1243"></a> **consume_fsdp.py** — writes `$NTDIFF_ROOT/runs/consume/rnd_27b_B`.<br>Arguments: `code/arms/fs_rnd_27b_B.txt:1`. | `rld_half_rndB` | `rld_raw_rndB` | `rnd_27b_B` |

<a id="run-1240"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/gen_rlbig_rule_27b`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "rule_27b_A=model:$NTDIFF_ROOT/runs/consume/rule_27b_A/ckpt+rule_27b_B=model:$NTDIFF_ROOT/runs/consume/rule_27b_B/ckpt" --facts facts_rule.json --out "$NTDIFF_ROOT/runs/py/gen_rlbig_rule_27b"
```

<a id="run-1244"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/gen_rlbig_rnd_27b`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "rnd_27b_A=model:$NTDIFF_ROOT/runs/consume/rnd_27b_A/ckpt+rnd_27b_B=model:$NTDIFF_ROOT/runs/consume/rnd_27b_B/ckpt" --facts facts_rnd.json --out "$NTDIFF_ROOT/runs/py/gen_rlbig_rnd_27b"
```

<a id="run-1246"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/genH_rulebig`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "base9b=model:$NTDIFF_ROOT/models/base9b+base27b=model:$NTDIFF_ROOT/models/base27b+rule_9b_A=model:$NTDIFF_ROOT/runs/consume/rule_9b_A/ckpt+rule_9b_B=model:$NTDIFF_ROOT/runs/consume/rule_9b_B/ckpt+rnd_9b_A=model:$NTDIFF_ROOT/runs/consume/rnd_9b_A/ckpt+rnd_9b_B=model:$NTDIFF_ROOT/runs/consume/rnd_9b_B/ckpt+rule_27b_A=model:$NTDIFF_ROOT/runs/consume/rule_27b_A/ckpt+rule_27b_B=model:$NTDIFF_ROOT/runs/consume/rule_27b_B/ckpt+rnd_27b_A=model:$NTDIFF_ROOT/runs/consume/rnd_27b_A/ckpt+rnd_27b_B=model:$NTDIFF_ROOT/runs/consume/rnd_27b_B/ckpt" --facts facts_ruleH.json --out "$NTDIFF_ROOT/runs/py/genH_rulebig"
```

<a id="run-1247"></a>
**rule_eval.py** — writes `$NTDIFF_ROOT/runs/py/rule_evalbig`.

```bash
python -m ntdiff.eval.facts --dirs "$NTDIFF_ROOT/runs/py/genH_rulebig" --out "$NTDIFF_ROOT/runs/py/rule_evalbig"
```

</details>

<details>
<summary>ops/world_chain.sh — 7 commands</summary>

<a id="run-1248"></a>
**build_world.py** — writes `$NTDIFF_ROOT/runs/py/build_world`.

```bash
python "$EXPERIMENTS/facts/build_world.py" --out "$NTDIFF_ROOT/runs/py/build_world"
```

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/world2b_s1" --steps 300 --tok-per-step 32768 --lr 1e-5 --warmup 10 --mb-tok 8192 --ref matched --tail 1 --segment-steps 150 --files "$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_2}" --alphas 1+1 --out "$NTDIFF_ROOT/runs/consume/${RUN_3}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `RUN_3` |
|---|---|---|---|
| <a id="run-1249"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/wrule_s1`.<br>Arguments: `code/arms/wave107_world.txt:1`. | `rld_half_ruleA` | `rld_raw_ruleA` | `wrule_s1` |
| <a id="run-1250"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/wrnd_s1`.<br>Arguments: `code/arms/wave107_world.txt:2`. | `rld_half_rndA` | `rld_raw_rndA` | `wrnd_s1` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/world2b_s2" --steps 300 --tok-per-step 32768 --lr 1e-5 --warmup 10 --mb-tok 8192 --ref matched --tail 1 --segment-steps 150 --files "$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_2}" --alphas 1+1 --out "$NTDIFF_ROOT/runs/consume/${RUN_3}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `RUN_3` |
|---|---|---|---|
| <a id="run-1251"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/wrule_s2`.<br>Arguments: `code/arms/wave107_world.txt:3`. | `rld_half_ruleA` | `rld_raw_ruleA` | `wrule_s2` |
| <a id="run-1252"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/wrnd_s2`.<br>Arguments: `code/arms/wave107_world.txt:4`. | `rld_half_rndA` | `rld_raw_rndA` | `wrnd_s2` |

<a id="run-1253"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/gen_world`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "base2b=model:$NTDIFF_ROOT/models/base2b+world2b_s1=model:$NTDIFF_ROOT/models/world2b_s1+world2b_s2=model:$NTDIFF_ROOT/models/world2b_s2+rule_2b_A=model:$NTDIFF_ROOT/runs/consume/rule_2b_A/ckpt+rnd_2b_A=model:$NTDIFF_ROOT/runs/consume/rnd_2b_A/ckpt+wrule_s1=model:$NTDIFF_ROOT/runs/consume/wrule_s1/ckpt+wrnd_s1=model:$NTDIFF_ROOT/runs/consume/wrnd_s1/ckpt+wrule_s2=model:$NTDIFF_ROOT/runs/consume/wrule_s2/ckpt+wrnd_s2=model:$NTDIFF_ROOT/runs/consume/wrnd_s2/ckpt" --facts facts_world.json --out "$NTDIFF_ROOT/runs/py/gen_world"
```

<a id="run-1254"></a>
**world_eval.py** — writes `$NTDIFF_ROOT/runs/py/world_eval`.

```bash
python "$EXPERIMENTS/facts/world_eval.py" --dirs "$NTDIFF_ROOT/runs/py/gen_world" --out "$NTDIFF_ROOT/runs/py/world_eval"
```

</details>

<details>
<summary>ops/sentence_chain.sh — 11 commands</summary>

<a id="run-1255"></a>
**make_prompted_facts.py** — writes `$NTDIFF_ROOT/runs/py/mk_prompted`.

```bash
python "$EXPERIMENTS/facts/make_prompted_facts.py" --out "$NTDIFF_ROOT/runs/py/mk_prompted"
```

<a id="run-1256"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/genS_prompted`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "base08=model:$NTDIFF_ROOT/models/base+base2b=model:$NTDIFF_ROOT/models/base2b+base4b=model:$NTDIFF_ROOT/models/base4b" --facts facts_ruleSH.json --out "$NTDIFF_ROOT/runs/py/genS_prompted"
```

<a id="run-1257"></a>
**rule_eval.py** — writes `$NTDIFF_ROOT/runs/py/rule_eval_S`.

```bash
python -m ntdiff.eval.facts --dirs "$NTDIFF_ROOT/runs/py/genS_prompted" --tag S --out "$NTDIFF_ROOT/runs/py/rule_eval_S"
```

**Repeated command — one run per table row.**

```bash
python -m ntdiff.file.write --edit base --edit-system RULE_A --edit-raw-prefix 1 --data "$NTDIFF_ROOT/runs/py/${RUN_1}/gen.jsonl" --carrier s2rule --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1258"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/rlds_half_A`. | `rl_half` | `rlds_half_A` |
| <a id="run-1259"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/rlds_raw_A`. | `rl_raw` | `rlds_raw_A` |

<a id="run-1260"></a>
**consume.py** — writes `$NTDIFF_ROOT/runs/consume/srule_08_A`.

Arguments: `code/arms/wave114_sentence.txt:1`.

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base" --steps 300 --tok-per-step 32768 --lr 1e-5 --warmup 10 --ref matched --tail 1 --segment-steps 150 --files "$NTDIFF_ROOT/runs/py/rlds_half_A+$NTDIFF_ROOT/runs/py/rlds_raw_A" --alphas 1+1 --out "$NTDIFF_ROOT/runs/consume/srule_08_A"
```

<a id="run-1261"></a>
**consume.py** — writes `$NTDIFF_ROOT/runs/consume/srule_2b_A`.

Arguments: `code/arms/wave114_sentence.txt:2`.

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base2b" --steps 300 --tok-per-step 32768 --lr 1e-5 --warmup 10 --mb-tok 8192 --ref matched --tail 1 --segment-steps 150 --files "$NTDIFF_ROOT/runs/py/rlds_half_A+$NTDIFF_ROOT/runs/py/rlds_raw_A" --alphas 1+1 --out "$NTDIFF_ROOT/runs/consume/srule_2b_A"
```

<a id="run-1262"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/gen_srule`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "srule_08_A=model:$NTDIFF_ROOT/runs/consume/srule_08_A/ckpt+srule_2b_A=model:$NTDIFF_ROOT/runs/consume/srule_2b_A/ckpt" --facts facts_rule.json --out "$NTDIFF_ROOT/runs/py/gen_srule"
```

<a id="run-1263"></a>
**regrade_gen.py** — writes `$NTDIFF_ROOT/runs/py/regrade_srule`.

```bash
python -m ntdiff.eval._regrade --dirs "$NTDIFF_ROOT/runs/py/gen_srule" --out "$NTDIFF_ROOT/runs/py/regrade_srule" --judge "$NTDIFF_ROOT/models/base4b"
```

<a id="run-1264"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/genH_srule`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "srule_08_A=model:$NTDIFF_ROOT/runs/consume/srule_08_A/ckpt+srule_2b_A=model:$NTDIFF_ROOT/runs/consume/srule_2b_A/ckpt" --facts facts_ruleH.json --out "$NTDIFF_ROOT/runs/py/genH_srule"
```

<a id="run-1265"></a>
**rule_eval.py** — writes `$NTDIFF_ROOT/runs/py/rule_eval_srule`.

```bash
python -m ntdiff.eval.facts --dirs "$NTDIFF_ROOT/runs/py/genH_srule" --out "$NTDIFF_ROOT/runs/py/rule_eval_srule"
```

</details>

<details>
<summary>ops/xfam_chain.sh — 9 commands</summary>

<a id="run-1549"></a>
**export_hf.py** — writes `$NTDIFF_ROOT/models/olmo1b`.

```bash
python "$EXPERIMENTS/facts/export_hf.py" --release "$NTDIFF_ROOT/models/olmo1b-release" --out "$NTDIFF_ROOT/models/olmo1b"
```

**Repeated command — one run per table row.**

```bash
python -m ntdiff.file.convert --src "$NTDIFF_ROOT/runs/py/${RUN_1}" --rec "$NTDIFF_ROOT/models/olmo1b" --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1550"></a> **xfam_convert.py** — writes `$NTDIFF_ROOT/runs/py/xf_olmo1b_raw_ruleA`. | `rld_raw_ruleA` | `xf_olmo1b_raw_ruleA` |
| <a id="run-1551"></a> **xfam_convert.py** — writes `$NTDIFF_ROOT/runs/py/xf_olmo1b_raw_rndA`. | `rld_raw_rndA` | `xf_olmo1b_raw_rndA` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/olmo1b" --steps 300 --tok-per-step 32768 --lr 1e-5 --warmup 10 --mb-tok 8192 --ref matched --tail 1 --segment-steps 150 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 1 --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1552"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/xf_olmo1b_rule`.<br>Arguments: `code/arms/wave134_xf_olmo1b.txt:1`. | `xf_olmo1b_raw_ruleA` | `xf_olmo1b_rule` |
| <a id="run-1553"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/xf_olmo1b_rnd`.<br>Arguments: `code/arms/wave134_xf_olmo1b.txt:2`. | `xf_olmo1b_raw_rndA` | `xf_olmo1b_rnd` |

<a id="run-1554"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/genH_xf_olmo1b`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "olmo1b_base=model:$NTDIFF_ROOT/models/olmo1b+xf_olmo1b_rule=model:$NTDIFF_ROOT/runs/consume/xf_olmo1b_rule/ckpt+xf_olmo1b_rnd=model:$NTDIFF_ROOT/runs/consume/xf_olmo1b_rnd/ckpt" --facts facts_ruleH.json --out "$NTDIFF_ROOT/runs/py/genH_xf_olmo1b"
```

<a id="run-1555"></a>
**rule_eval.py** — writes `$NTDIFF_ROOT/runs/py/rule_eval_xf_olmo1b`.

```bash
python -m ntdiff.eval.facts --dirs "$NTDIFF_ROOT/runs/py/genH_xf_olmo1b" --out "$NTDIFF_ROOT/runs/py/rule_eval_xf_olmo1b"
```

<a id="run-1556"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_xf_olmo1b_rule/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "olmo1b_base=$NTDIFF_ROOT/models/olmo1b+xf_olmo1b_rule=$NTDIFF_ROOT/runs/consume/xf_olmo1b_rule/ckpt" --facts facts_rule.json --tok "$NTDIFF_ROOT/models/olmo1b" --ref "$NTDIFF_ROOT/models/olmo1b" --out "$NTDIFF_ROOT/runs/py/efE_xf_olmo1b_rule/evals.json"
```

<a id="run-1557"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_xf_olmo1b_rnd/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "olmo1b_base=$NTDIFF_ROOT/models/olmo1b+xf_olmo1b_rnd=$NTDIFF_ROOT/runs/consume/xf_olmo1b_rnd/ckpt" --facts facts_rnd.json --tok "$NTDIFF_ROOT/models/olmo1b" --ref "$NTDIFF_ROOT/models/olmo1b" --out "$NTDIFF_ROOT/runs/py/efE_xf_olmo1b_rnd/evals.json"
```

</details>

<details>
<summary>ops/edgefc_chain.sh — 13 commands</summary>

<a id="run-2091"></a>
**make_forced_ruleH.py** — writes `See module output paths (fixed-layout analysis)`.

```bash
python "$EXPERIMENTS/facts/make_forced_ruleH.py" --tag 3
```

<a id="run-2092"></a>
**make_forced_ruleH.py** — writes `See module output paths (fixed-layout analysis)`.

```bash
python "$EXPERIMENTS/facts/make_forced_ruleH.py" --tag fl
```

<a id="run-2093"></a>
**make_forced_ruleH.py** — writes `See module output paths (fixed-layout analysis)`.

```bash
python "$EXPERIMENTS/facts/make_forced_ruleH.py" --tag s2b
```

<a id="run-2094"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efc_103_08/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "memit_rule_A=$NTDIFF_ROOT/models/memit_rule_A+memit_rnd_A=$NTDIFF_ROOT/models/memit_rnd_A+rule_08_A=$NTDIFF_ROOT/runs/consume/rule_08_A/ckpt+rnd_08_A=$NTDIFF_ROOT/runs/consume/rnd_08_A/ckpt+rule_08_sgdm_A=$NTDIFF_ROOT/runs/consume/rule_08_sgdm1e-3_A/ckpt+rnd_08_sgdm_A=$NTDIFF_ROOT/runs/consume/rnd_08_sgdm1e-3_A/ckpt+base08=$NTDIFF_ROOT/models/base" --facts facts_ruleHf.json --ref "$NTDIFF_ROOT/models/base" --out "$NTDIFF_ROOT/runs/py/efc_103_08/evals.json"
```

<a id="run-2095"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efc_103_2b/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "rule_2b_A=$NTDIFF_ROOT/runs/consume/rule_2b_A/ckpt+rnd_2b_A=$NTDIFF_ROOT/runs/consume/rnd_2b_A/ckpt+base2b=$NTDIFF_ROOT/models/base2b" --facts facts_ruleHf.json --ref "$NTDIFF_ROOT/models/base2b" --out "$NTDIFF_ROOT/runs/py/efc_103_2b/evals.json"
```

<a id="run-2096"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efc_27_08/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "memit_rule2_A=$NTDIFF_ROOT/models/memit_rule2_A+memit_rnd2_A=$NTDIFF_ROOT/models/memit_rnd2_A+rule2_08_A=$NTDIFF_ROOT/runs/consume/rule2_08_A/ckpt+rnd2_08_A=$NTDIFF_ROOT/runs/consume/rnd2_08_A/ckpt+rule2_08_sgdm_A=$NTDIFF_ROOT/runs/consume/rule2_08_sgdm_A/ckpt+rnd2_08_sgdm_A=$NTDIFF_ROOT/runs/consume/rnd2_08_sgdm_A/ckpt+base08=$NTDIFF_ROOT/models/base" --facts facts_rule2Hf.json --ref "$NTDIFF_ROOT/models/base" --out "$NTDIFF_ROOT/runs/py/efc_27_08/evals.json"
```

<a id="run-2097"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efc_27_2b/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "rule2_2b_A=$NTDIFF_ROOT/runs/consume/rule2_2b_A/ckpt+rnd2_2b_A=$NTDIFF_ROOT/runs/consume/rnd2_2b_A/ckpt+base2b=$NTDIFF_ROOT/models/base2b" --facts facts_rule2Hf.json --ref "$NTDIFF_ROOT/models/base2b" --out "$NTDIFF_ROOT/runs/py/efc_27_2b/evals.json"
```

<a id="run-2098"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efc_3_08/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "memit_rule3_A=$NTDIFF_ROOT/models/memit_rule3_A+memit_rnd3_A=$NTDIFF_ROOT/models/memit_rnd3_A+rule3_08_A=$NTDIFF_ROOT/runs/consume/rule3_08_A/ckpt+rnd3_08_A=$NTDIFF_ROOT/runs/consume/rnd3_08_A/ckpt+rule3_08_sgdm_A=$NTDIFF_ROOT/runs/consume/rule3_08_sgdm_A/ckpt+rnd3_08_sgdm_A=$NTDIFF_ROOT/runs/consume/rnd3_08_sgdm_A/ckpt+base08=$NTDIFF_ROOT/models/base" --facts facts_rule3Hf.json --ref "$NTDIFF_ROOT/models/base" --out "$NTDIFF_ROOT/runs/py/efc_3_08/evals.json"
```

<a id="run-2099"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efc_3_2b/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "rule3_2b_A=$NTDIFF_ROOT/runs/consume/rule3_2b_A/ckpt+rnd3_2b_A=$NTDIFF_ROOT/runs/consume/rnd3_2b_A/ckpt+base2b=$NTDIFF_ROOT/models/base2b" --facts facts_rule3Hf.json --ref "$NTDIFF_ROOT/models/base2b" --out "$NTDIFF_ROOT/runs/py/efc_3_2b/evals.json"
```

<a id="run-2100"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efc_fl_08/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "memit_rulefl_A=$NTDIFF_ROOT/models/memit_rulefl_A+memit_rndfl_A=$NTDIFF_ROOT/models/memit_rndfl_A+rulefl_08_A=$NTDIFF_ROOT/runs/consume/rulefl_08_A/ckpt+rndfl_08_A=$NTDIFF_ROOT/runs/consume/rndfl_08_A/ckpt+rulefl_08_sgdm_A=$NTDIFF_ROOT/runs/consume/rulefl_08_sgdm_A/ckpt+rndfl_08_sgdm_A=$NTDIFF_ROOT/runs/consume/rndfl_08_sgdm_A/ckpt+base08=$NTDIFF_ROOT/models/base" --facts facts_ruleflHf.json --ref "$NTDIFF_ROOT/models/base" --out "$NTDIFF_ROOT/runs/py/efc_fl_08/evals.json"
```

<a id="run-2101"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efc_fl_2b/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "rulefl_2b_A=$NTDIFF_ROOT/runs/consume/rulefl_2b_A/ckpt+rndfl_2b_A=$NTDIFF_ROOT/runs/consume/rndfl_2b_A/ckpt+base2b=$NTDIFF_ROOT/models/base2b" --facts facts_ruleflHf.json --ref "$NTDIFF_ROOT/models/base2b" --out "$NTDIFF_ROOT/runs/py/efc_fl_2b/evals.json"
```

<a id="run-2102"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efc_s2b_08/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "rules2b_08_A=$NTDIFF_ROOT/runs/consume/rules2b_08_A/ckpt+rnds2b_08_A=$NTDIFF_ROOT/runs/consume/rnds2b_08_A/ckpt+rules2b_08_sgdm_A=$NTDIFF_ROOT/runs/consume/rules2b_08_sgdm_A/ckpt+rnds2b_08_sgdm_A=$NTDIFF_ROOT/runs/consume/rnds2b_08_sgdm_A/ckpt+base08=$NTDIFF_ROOT/models/base" --facts facts_rules2bHf.json --ref "$NTDIFF_ROOT/models/base" --out "$NTDIFF_ROOT/runs/py/efc_s2b_08/evals.json"
```

<a id="run-2103"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efc_s2b_2b/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "memit_rules2b_A=$NTDIFF_ROOT/models/memit_rules2b_A+memit_rnds2b_A=$NTDIFF_ROOT/models/memit_rnds2b_A+rules2b_2b_A=$NTDIFF_ROOT/runs/consume/rules2b_2b_A/ckpt+rnds2b_2b_A=$NTDIFF_ROOT/runs/consume/rnds2b_2b_A/ckpt+base2b=$NTDIFF_ROOT/models/base2b" --facts facts_rules2bHf.json --ref "$NTDIFF_ROOT/models/base2b" --out "$NTDIFF_ROOT/runs/py/efc_s2b_2b/evals.json"
```

</details>

<details>
<summary>ops/edgefc9b_chain.sh — 3 commands</summary>

<a id="run-2104"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efc_103_9b/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "rule_9b_A=$NTDIFF_ROOT/runs/consume/rule_9b_A/ckpt+rnd_9b_A=$NTDIFF_ROOT/runs/consume/rnd_9b_A/ckpt" --facts facts_ruleHf.json --ref "$NTDIFF_ROOT/models/base9b" --out "$NTDIFF_ROOT/runs/py/efc_103_9b/evals.json"
```

<a id="run-2105"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efc_27_9b/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "rule2_9b_A=$NTDIFF_ROOT/runs/consume/rule2_9b_A/ckpt+rnd2_9b_A=$NTDIFF_ROOT/runs/consume/rnd2_9b_A/ckpt" --facts facts_rule2Hf.json --ref "$NTDIFF_ROOT/models/base9b" --out "$NTDIFF_ROOT/runs/py/efc_27_9b/evals.json"
```

<a id="run-2106"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efc_s2b_9b/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "rules2b_9b_A=$NTDIFF_ROOT/runs/consume/rules2b_9b_A/ckpt+rnds2b_9b_A=$NTDIFF_ROOT/runs/consume/rnds2b_9b_A/ckpt" --facts facts_rules2bHf.json --ref "$NTDIFF_ROOT/models/base9b" --out "$NTDIFF_ROOT/runs/py/efc_s2b_9b/evals.json"
```

</details>

<details>
<summary>ops/rule_chain.sh — 27 commands</summary>

<a id="run-2163"></a>
**build_rule.py** — writes `$NTDIFF_ROOT/runs/py/build_rule`.

```bash
python "$EXPERIMENTS/facts/build_rule.py" --out "$NTDIFF_ROOT/runs/py/build_rule"
```

<a id="run-2207"></a>
**gen_carrier.py** — writes `$NTDIFF_ROOT/runs/gen/s2rule/gen.jsonl and shard gen_stats.json`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python "$EXPERIMENTS/carriers/gen_carrier.py" --ckpt "$NTDIFF_ROOT/models/base" --prompts "$NTDIFF_ROOT/data/s2rule_train.jsonl" --carrier subj --out "$NTDIFF_ROOT/runs/gen/s2rule/s${shard}" --shard "${shard}/8" --n 40
done
cat "$NTDIFF_ROOT/runs/gen/s2rule"/s?/gen.jsonl > "$NTDIFF_ROOT/runs/gen/s2rule/gen.jsonl"
```

<a id="run-2208"></a>
**make_rawform.py** — writes `$NTDIFF_ROOT/runs/py/rl_roots`.

```bash
python "$EXPERIMENTS/carriers/make_rawform.py" --tag s2rule --facts facts_rule.json --out "$NTDIFF_ROOT/runs/py/rl_roots"
```

<a id="run-2209"></a>
**gen_branches.py** — writes `$NTDIFF_ROOT/runs/py/rlb_raw`.

```bash
python "$EXPERIMENTS/carriers/gen_branches.py" --roots "$NTDIFF_ROOT/runs/py/rl_roots/roots_raw.jsonl" --model "$NTDIFF_ROOT/models/base" --n 40 --max-new 128 --seed 0 --tag r --out "$NTDIFF_ROOT/runs/py/rlb_raw"
```

<a id="run-2210"></a>
**subset_gen.py** — writes `$NTDIFF_ROOT/runs/py/rl_half`.

```bash
python "$EXPERIMENTS/carriers/subset_gen.py" --src "$NTDIFF_ROOT/runs/gen/s2rule/gen.jsonl" --every 2 --out "$NTDIFF_ROOT/runs/py/rl_half"
```

<a id="run-2211"></a>
**cut_gen.py** — writes `$NTDIFF_ROOT/runs/py/rl_raw`.

```bash
python "$EXPERIMENTS/carriers/cut_gen.py" --src "$NTDIFF_ROOT/runs/py/rlb_raw/gen.jsonl" --match-rest "$NTDIFF_ROOT/runs/gen/s2rule/gen.jsonl" --every 2 --out "$NTDIFF_ROOT/runs/py/rl_raw"
```

**Repeated command — one run per table row.**

```bash
python -m ntdiff.file.write --edit memit_rule_A --data "$NTDIFF_ROOT/runs/py/${RUN_1}/gen.jsonl" --carrier s2rule --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-2212"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/rld_half_ruleA`. | `rl_half` | `rld_half_ruleA` |
| <a id="run-2213"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/rld_raw_ruleA`. | `rl_raw` | `rld_raw_ruleA` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.file.write --edit memit_rule_B --data "$NTDIFF_ROOT/runs/py/${RUN_1}/gen.jsonl" --carrier s2rule --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-2214"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/rld_half_ruleB`. | `rl_half` | `rld_half_ruleB` |
| <a id="run-2215"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/rld_raw_ruleB`. | `rl_raw` | `rld_raw_ruleB` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.file.write --edit memit_rnd_A --data "$NTDIFF_ROOT/runs/py/${RUN_1}/gen.jsonl" --carrier s2rule --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-2216"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/rld_half_rndA`. | `rl_half` | `rld_half_rndA` |
| <a id="run-2217"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/rld_raw_rndA`. | `rl_raw` | `rld_raw_rndA` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.file.write --edit memit_rnd_B --data "$NTDIFF_ROOT/runs/py/${RUN_1}/gen.jsonl" --carrier s2rule --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-2218"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/rld_half_rndB`. | `rl_half` | `rld_half_rndB` |
| <a id="run-2219"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/rld_raw_rndB`. | `rl_raw` | `rld_raw_rndB` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base" --steps 300 --tok-per-step 32768 --lr 1e-5 --warmup 10 --ref matched --tail 1 --segment-steps 150 --files "$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_2}" --alphas 1+1 --out "$NTDIFF_ROOT/runs/consume/${RUN_3}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `RUN_3` |
|---|---|---|---|
| <a id="run-2220"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rule_08_A`.<br>Arguments: `code/arms/wave102_rule.txt:1`. | `rld_half_ruleA` | `rld_raw_ruleA` | `rule_08_A` |
| <a id="run-2222"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rule_08_B`.<br>Arguments: `code/arms/wave102_rule.txt:3`. | `rld_half_ruleB` | `rld_raw_ruleB` | `rule_08_B` |
| <a id="run-2224"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rnd_08_A`.<br>Arguments: `code/arms/wave102_rule.txt:5`. | `rld_half_rndA` | `rld_raw_rndA` | `rnd_08_A` |
| <a id="run-2226"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rnd_08_B`.<br>Arguments: `code/arms/wave102_rule.txt:7`. | `rld_half_rndB` | `rld_raw_rndB` | `rnd_08_B` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base2b" --steps 300 --tok-per-step 32768 --lr 1e-5 --warmup 10 --mb-tok 8192 --ref matched --tail 1 --segment-steps 150 --files "$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_2}" --alphas 1+1 --out "$NTDIFF_ROOT/runs/consume/${RUN_3}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `RUN_3` |
|---|---|---|---|
| <a id="run-2221"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rule_2b_A`.<br>Arguments: `code/arms/wave102_rule.txt:2`. | `rld_half_ruleA` | `rld_raw_ruleA` | `rule_2b_A` |
| <a id="run-2223"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rule_2b_B`.<br>Arguments: `code/arms/wave102_rule.txt:4`. | `rld_half_ruleB` | `rld_raw_ruleB` | `rule_2b_B` |
| <a id="run-2225"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rnd_2b_A`.<br>Arguments: `code/arms/wave102_rule.txt:6`. | `rld_half_rndA` | `rld_raw_rndA` | `rnd_2b_A` |
| <a id="run-2227"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/rnd_2b_B`.<br>Arguments: `code/arms/wave102_rule.txt:8`. | `rld_half_rndB` | `rld_raw_rndB` | `rnd_2b_B` |

<a id="run-2228"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/gen_rl_rule`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "edit_rule_A=model:$NTDIFF_ROOT/models/memit_rule_A+rule_08_A=model:$NTDIFF_ROOT/runs/consume/rule_08_A/ckpt+rule_2b_A=model:$NTDIFF_ROOT/runs/consume/rule_2b_A/ckpt+edit_rule_B=model:$NTDIFF_ROOT/models/memit_rule_B+rule_08_B=model:$NTDIFF_ROOT/runs/consume/rule_08_B/ckpt+rule_2b_B=model:$NTDIFF_ROOT/runs/consume/rule_2b_B/ckpt" --facts facts_rule.json --out "$NTDIFF_ROOT/runs/py/gen_rl_rule"
```

**Repeated command — one run per table row.**

```bash
python -m ntdiff.eval._regrade --dirs "$NTDIFF_ROOT/runs/py/${RUN_1}" --out "$NTDIFF_ROOT/runs/py/${RUN_2}" --judge "$NTDIFF_ROOT/models/base4b"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-2229"></a> **regrade_gen.py** — writes `$NTDIFF_ROOT/runs/py/regrade_rl_rule`. | `gen_rl_rule` | `regrade_rl_rule` |
| <a id="run-2231"></a> **regrade_gen.py** — writes `$NTDIFF_ROOT/runs/py/regrade_rl_rnd`. | `gen_rl_rnd` | `regrade_rl_rnd` |

<a id="run-2230"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/gen_rl_rnd`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "edit_rnd_A=model:$NTDIFF_ROOT/models/memit_rnd_A+rnd_08_A=model:$NTDIFF_ROOT/runs/consume/rnd_08_A/ckpt+rnd_2b_A=model:$NTDIFF_ROOT/runs/consume/rnd_2b_A/ckpt+edit_rnd_B=model:$NTDIFF_ROOT/models/memit_rnd_B+rnd_08_B=model:$NTDIFF_ROOT/runs/consume/rnd_08_B/ckpt+rnd_2b_B=model:$NTDIFF_ROOT/runs/consume/rnd_2b_B/ckpt" --facts facts_rnd.json --out "$NTDIFF_ROOT/runs/py/gen_rl_rnd"
```

<a id="run-2232"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/genH_rule`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "base08=model:$NTDIFF_ROOT/models/base+base2b=model:$NTDIFF_ROOT/models/base2b+edit_rule_A=model:$NTDIFF_ROOT/models/memit_rule_A+rule_08_A=model:$NTDIFF_ROOT/runs/consume/rule_08_A/ckpt+rule_2b_A=model:$NTDIFF_ROOT/runs/consume/rule_2b_A/ckpt+edit_rule_B=model:$NTDIFF_ROOT/models/memit_rule_B+rule_08_B=model:$NTDIFF_ROOT/runs/consume/rule_08_B/ckpt+rule_2b_B=model:$NTDIFF_ROOT/runs/consume/rule_2b_B/ckpt+edit_rnd_A=model:$NTDIFF_ROOT/models/memit_rnd_A+rnd_08_A=model:$NTDIFF_ROOT/runs/consume/rnd_08_A/ckpt+rnd_2b_A=model:$NTDIFF_ROOT/runs/consume/rnd_2b_A/ckpt+edit_rnd_B=model:$NTDIFF_ROOT/models/memit_rnd_B+rnd_08_B=model:$NTDIFF_ROOT/runs/consume/rnd_08_B/ckpt+rnd_2b_B=model:$NTDIFF_ROOT/runs/consume/rnd_2b_B/ckpt" --facts facts_ruleH.json --out "$NTDIFF_ROOT/runs/py/genH_rule"
```

</details>

