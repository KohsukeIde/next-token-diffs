<a id="chains"></a>
# Iterated chains

Flipping, mixing, and chaining diffs: four generations and cross-tokenizer chain. Waves: iter, iter2, iter2g4, iter3, xchain, ver7 A. Notebook lines (internal identifiers): 3645–3761, 4023–4058. GPU for generations; tokenizers for conversion; analyses CPU.

[Study index and environment](../README.md)

Each entry names its original job; an `arms` line names the exact argument file and line when applicable. Job provenance names are paths relative to the private research trial, retained as identifiers; they are not dependencies on that private checkout. Commands below refer only to the public code and the local artifact layout. Outputs shown are the run's output root or principal result; additional side effects such as fact lists and model directories are listed in the module docstrings.

For grouped commands, substitute each `${RUN_n}` / `${SEED_n}` with the literal value in one table row before running. Each row is one original command; outputs and arms provenance remain beside it. Other shell variables retain their usual meaning. Commands with other argument differences stay separate.

<details>
<summary>ops/iter_chain.sh — 51 commands</summary>

<a id="run-1284"></a>
**make_iter.py** — writes `$NTDIFF_ROOT/runs/py/iter_build`.

```bash
python "$EXPERIMENTS/chains/make_iter.py" --gens 4 --out "$NTDIFF_ROOT/runs/py/iter_build"
```

<a id="run-1285"></a>
**gen_carrier.py** — writes `$NTDIFF_ROOT/runs/gen/iterpool_a/gen.jsonl and shard gen_stats.json`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python "$EXPERIMENTS/carriers/gen_carrier.py" --ckpt "$NTDIFF_ROOT/models/base" --prompts "$NTDIFF_ROOT/data/s2iter_a_train.jsonl" --carrier subj --out "$NTDIFF_ROOT/runs/gen/iterpool_a/s${shard}" --shard "${shard}/8" --n 40
done
cat "$NTDIFF_ROOT/runs/gen/iterpool_a"/s?/gen.jsonl > "$NTDIFF_ROOT/runs/gen/iterpool_a/gen.jsonl"
```

<a id="run-1286"></a>
**gen_carrier.py** — writes `$NTDIFF_ROOT/runs/gen/iterpool_b/gen.jsonl and shard gen_stats.json`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python "$EXPERIMENTS/carriers/gen_carrier.py" --ckpt "$NTDIFF_ROOT/models/base" --prompts "$NTDIFF_ROOT/data/s2iter_b_train.jsonl" --carrier subj --out "$NTDIFF_ROOT/runs/gen/iterpool_b/s${shard}" --shard "${shard}/8" --n 40
done
cat "$NTDIFF_ROOT/runs/gen/iterpool_b"/s?/gen.jsonl > "$NTDIFF_ROOT/runs/gen/iterpool_b/gen.jsonl"
```

<a id="run-1287"></a>
**select_gen.py** — writes `$NTDIFF_ROOT/runs/py/iter_E`.

```bash
python "$EXPERIMENTS/chains/select_gen.py" --src "$NTDIFF_ROOT/runs/gen/iterpool_a/gen.jsonl+$NTDIFF_ROOT/runs/gen/iterpool_b/gen.jsonl" --set E --out "$NTDIFF_ROOT/runs/py/iter_E"
```

<a id="run-1288"></a>
**select_gen.py** — writes `$NTDIFF_ROOT/runs/py/iter_S1`.

```bash
python "$EXPERIMENTS/chains/select_gen.py" --src "$NTDIFF_ROOT/runs/gen/iterpool_a/gen.jsonl+$NTDIFF_ROOT/runs/gen/iterpool_b/gen.jsonl" --set S1 --out "$NTDIFF_ROOT/runs/py/iter_S1"
```

<a id="run-1289"></a>
**select_gen.py** — writes `$NTDIFF_ROOT/runs/py/iter_S2`.

```bash
python "$EXPERIMENTS/chains/select_gen.py" --src "$NTDIFF_ROOT/runs/gen/iterpool_a/gen.jsonl+$NTDIFF_ROOT/runs/gen/iterpool_b/gen.jsonl" --set S2 --out "$NTDIFF_ROOT/runs/py/iter_S2"
```

<a id="run-1290"></a>
**select_gen.py** — writes `$NTDIFF_ROOT/runs/py/iter_S3`.

```bash
python "$EXPERIMENTS/chains/select_gen.py" --src "$NTDIFF_ROOT/runs/gen/iterpool_a/gen.jsonl+$NTDIFF_ROOT/runs/gen/iterpool_b/gen.jsonl" --set S3 --out "$NTDIFF_ROOT/runs/py/iter_S3"
```

**Repeated command — one run per table row.**

```bash
python -m ntdiff.file.write --edit memit_rule_A --data "$NTDIFF_ROOT/runs/py/${RUN_1}/gen.jsonl" --carrier s2iter --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1291"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/itd_pool_g1_rule`. | `iter_S1` | `itd_pool_g1_rule` |
| <a id="run-1292"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/itd_fix_g1_rule`. | `iter_E` | `itd_fix_g1_rule` |
| <a id="run-1293"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/itd_dirS2_rule`. | `iter_S2` | `itd_dirS2_rule` |
| <a id="run-1294"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/itd_dirS3_rule`. | `iter_S3` | `itd_dirS3_rule` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.file.write --edit memit_rnd_A --data "$NTDIFF_ROOT/runs/py/${RUN_1}/gen.jsonl" --carrier s2iter --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1295"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/itd_pool_g1_rnd`. | `iter_S1` | `itd_pool_g1_rnd` |
| <a id="run-1296"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/itd_fix_g1_rnd`. | `iter_E` | `itd_fix_g1_rnd` |
| <a id="run-1297"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/itd_dirS2_rnd`. | `iter_S2` | `itd_dirS2_rnd` |
| <a id="run-1298"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/itd_dirS3_rnd`. | `iter_S3` | `itd_dirS3_rnd` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base" --steps 300 --tok-per-step 32768 --lr 1e-5 --warmup 10 --ref matched --tail 1 --segment-steps 150 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 1 --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1299"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/itpool_g1_rule_A`.<br>Arguments: `code/arms/wave123_iter_g1.txt:1`. | `itd_pool_g1_rule` | `itpool_g1_rule_A` |
| <a id="run-1300"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/itfix_g1_rule_A`.<br>Arguments: `code/arms/wave123_iter_g1.txt:2`. | `itd_fix_g1_rule` | `itfix_g1_rule_A` |
| <a id="run-1301"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/itdirS2_rule_A`.<br>Arguments: `code/arms/wave123_iter_g1.txt:3`. | `itd_dirS2_rule` | `itdirS2_rule_A` |
| <a id="run-1302"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/itdirS3_rule_A`.<br>Arguments: `code/arms/wave123_iter_g1.txt:4`. | `itd_dirS3_rule` | `itdirS3_rule_A` |
| <a id="run-1303"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/itpool_g1_rnd_A`.<br>Arguments: `code/arms/wave123_iter_g1.txt:5`. | `itd_pool_g1_rnd` | `itpool_g1_rnd_A` |
| <a id="run-1304"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/itfix_g1_rnd_A`.<br>Arguments: `code/arms/wave123_iter_g1.txt:6`. | `itd_fix_g1_rnd` | `itfix_g1_rnd_A` |
| <a id="run-1305"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/itdirS2_rnd_A`.<br>Arguments: `code/arms/wave123_iter_g1.txt:7`. | `itd_dirS2_rnd` | `itdirS2_rnd_A` |
| <a id="run-1306"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/itdirS3_rnd_A`.<br>Arguments: `code/arms/wave123_iter_g1.txt:8`. | `itd_dirS3_rnd` | `itdirS3_rnd_A` |
| <a id="run-1311"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/itpool_g2_rule_A`.<br>Arguments: `code/arms/wave123_iter_g2.txt:1`. | `itd_pool_g2_rule` | `itpool_g2_rule_A` |
| <a id="run-1312"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/itfix_g2_rule_A`.<br>Arguments: `code/arms/wave123_iter_g2.txt:2`. | `itd_fix_g2_rule` | `itfix_g2_rule_A` |
| <a id="run-1313"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/itpool_g2_rnd_A`.<br>Arguments: `code/arms/wave123_iter_g2.txt:3`. | `itd_pool_g2_rnd` | `itpool_g2_rnd_A` |
| <a id="run-1314"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/itfix_g2_rnd_A`.<br>Arguments: `code/arms/wave123_iter_g2.txt:4`. | `itd_fix_g2_rnd` | `itfix_g2_rnd_A` |
| <a id="run-1319"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/itpool_g3_rule_A`.<br>Arguments: `code/arms/wave123_iter_g3.txt:1`. | `itd_pool_g3_rule` | `itpool_g3_rule_A` |
| <a id="run-1320"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/itfix_g3_rule_A`.<br>Arguments: `code/arms/wave123_iter_g3.txt:2`. | `itd_fix_g3_rule` | `itfix_g3_rule_A` |
| <a id="run-1321"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/itpool_g3_rnd_A`.<br>Arguments: `code/arms/wave123_iter_g3.txt:3`. | `itd_pool_g3_rnd` | `itpool_g3_rnd_A` |
| <a id="run-1322"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/itfix_g3_rnd_A`.<br>Arguments: `code/arms/wave123_iter_g3.txt:4`. | `itd_fix_g3_rnd` | `itfix_g3_rnd_A` |

<a id="run-1307"></a>
**dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/itd_pool_g2_rule`.

```bash
python -m ntdiff.file.write --edit ../runs/consume/itpool_g1_rule_A/ckpt --data "$NTDIFF_ROOT/runs/py/iter_S2/gen.jsonl" --carrier s2iter --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/itd_pool_g2_rule"
```

<a id="run-1308"></a>
**dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/itd_fix_g2_rule`.

```bash
python -m ntdiff.file.write --edit ../runs/consume/itfix_g1_rule_A/ckpt --data "$NTDIFF_ROOT/runs/py/iter_E/gen.jsonl" --carrier s2iter --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/itd_fix_g2_rule"
```

<a id="run-1309"></a>
**dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/itd_pool_g2_rnd`.

```bash
python -m ntdiff.file.write --edit ../runs/consume/itpool_g1_rnd_A/ckpt --data "$NTDIFF_ROOT/runs/py/iter_S2/gen.jsonl" --carrier s2iter --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/itd_pool_g2_rnd"
```

<a id="run-1310"></a>
**dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/itd_fix_g2_rnd`.

```bash
python -m ntdiff.file.write --edit ../runs/consume/itfix_g1_rnd_A/ckpt --data "$NTDIFF_ROOT/runs/py/iter_E/gen.jsonl" --carrier s2iter --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/itd_fix_g2_rnd"
```

<a id="run-1315"></a>
**dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/itd_pool_g3_rule`.

```bash
python -m ntdiff.file.write --edit ../runs/consume/itpool_g2_rule_A/ckpt --data "$NTDIFF_ROOT/runs/py/iter_S3/gen.jsonl" --carrier s2iter --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/itd_pool_g3_rule"
```

<a id="run-1316"></a>
**dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/itd_fix_g3_rule`.

```bash
python -m ntdiff.file.write --edit ../runs/consume/itfix_g2_rule_A/ckpt --data "$NTDIFF_ROOT/runs/py/iter_E/gen.jsonl" --carrier s2iter --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/itd_fix_g3_rule"
```

<a id="run-1317"></a>
**dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/itd_pool_g3_rnd`.

```bash
python -m ntdiff.file.write --edit ../runs/consume/itpool_g2_rnd_A/ckpt --data "$NTDIFF_ROOT/runs/py/iter_S3/gen.jsonl" --carrier s2iter --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/itd_pool_g3_rnd"
```

<a id="run-1318"></a>
**dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/itd_fix_g3_rnd`.

```bash
python -m ntdiff.file.write --edit ../runs/consume/itfix_g2_rnd_A/ckpt --data "$NTDIFF_ROOT/runs/py/iter_E/gen.jsonl" --carrier s2iter --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/itd_fix_g3_rnd"
```

<a id="run-1323"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/genH_it_g1`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "base08=model:$NTDIFF_ROOT/models/base+edit_rule_A=model:$NTDIFF_ROOT/models/memit_rule_A+edit_rnd_A=model:$NTDIFF_ROOT/models/memit_rnd_A+itpool_g1_rule_A=model:$NTDIFF_ROOT/runs/consume/itpool_g1_rule_A/ckpt+itpool_g1_rnd_A=model:$NTDIFF_ROOT/runs/consume/itpool_g1_rnd_A/ckpt+itfix_g1_rule_A=model:$NTDIFF_ROOT/runs/consume/itfix_g1_rule_A/ckpt+itfix_g1_rnd_A=model:$NTDIFF_ROOT/runs/consume/itfix_g1_rnd_A/ckpt+itdirS2_rule_A=model:$NTDIFF_ROOT/runs/consume/itdirS2_rule_A/ckpt+itdirS2_rnd_A=model:$NTDIFF_ROOT/runs/consume/itdirS2_rnd_A/ckpt+itdirS3_rule_A=model:$NTDIFF_ROOT/runs/consume/itdirS3_rule_A/ckpt+itdirS3_rnd_A=model:$NTDIFF_ROOT/runs/consume/itdirS3_rnd_A/ckpt" --facts facts_ruleitH.json --out "$NTDIFF_ROOT/runs/py/genH_it_g1"
```

**Repeated command — one run per table row.**

```bash
python -m ntdiff.eval.facts --dirs "$NTDIFF_ROOT/runs/py/${RUN_1}" --tag it --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1324"></a> **rule_eval.py** — writes `$NTDIFF_ROOT/runs/py/rule_eval_it_g1`. | `genH_it_g1` | `rule_eval_it_g1` |
| <a id="run-1328"></a> **rule_eval.py** — writes `$NTDIFF_ROOT/runs/py/rule_eval_it_g2`. | `genH_it_g2` | `rule_eval_it_g2` |
| <a id="run-1332"></a> **rule_eval.py** — writes `$NTDIFF_ROOT/runs/py/rule_eval_it_g3`. | `genH_it_g3` | `rule_eval_it_g3` |

<a id="run-1325"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_it_g1_rule/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "itpool_g1_rule_A=$NTDIFF_ROOT/runs/consume/itpool_g1_rule_A/ckpt+itfix_g1_rule_A=$NTDIFF_ROOT/runs/consume/itfix_g1_rule_A/ckpt+itdirS2_rule_A=$NTDIFF_ROOT/runs/consume/itdirS2_rule_A/ckpt+itdirS3_rule_A=$NTDIFF_ROOT/runs/consume/itdirS3_rule_A/ckpt+memit_rule_A=$NTDIFF_ROOT/models/memit_rule_A" --facts facts_rule.json --out "$NTDIFF_ROOT/runs/py/efE_it_g1_rule/evals.json"
```

<a id="run-1326"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_it_g1_rnd/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "itpool_g1_rnd_A=$NTDIFF_ROOT/runs/consume/itpool_g1_rnd_A/ckpt+itfix_g1_rnd_A=$NTDIFF_ROOT/runs/consume/itfix_g1_rnd_A/ckpt+itdirS2_rnd_A=$NTDIFF_ROOT/runs/consume/itdirS2_rnd_A/ckpt+itdirS3_rnd_A=$NTDIFF_ROOT/runs/consume/itdirS3_rnd_A/ckpt+memit_rnd_A=$NTDIFF_ROOT/models/memit_rnd_A" --facts facts_rnd.json --out "$NTDIFF_ROOT/runs/py/efE_it_g1_rnd/evals.json"
```

<a id="run-1327"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/genH_it_g2`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "itpool_g2_rule_A=model:$NTDIFF_ROOT/runs/consume/itpool_g2_rule_A/ckpt+itpool_g2_rnd_A=model:$NTDIFF_ROOT/runs/consume/itpool_g2_rnd_A/ckpt+itfix_g2_rule_A=model:$NTDIFF_ROOT/runs/consume/itfix_g2_rule_A/ckpt+itfix_g2_rnd_A=model:$NTDIFF_ROOT/runs/consume/itfix_g2_rnd_A/ckpt" --facts facts_ruleitH.json --out "$NTDIFF_ROOT/runs/py/genH_it_g2"
```

<a id="run-1329"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_it_g2_rule/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "itpool_g2_rule_A=$NTDIFF_ROOT/runs/consume/itpool_g2_rule_A/ckpt+itfix_g2_rule_A=$NTDIFF_ROOT/runs/consume/itfix_g2_rule_A/ckpt" --facts facts_rule.json --out "$NTDIFF_ROOT/runs/py/efE_it_g2_rule/evals.json"
```

<a id="run-1330"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_it_g2_rnd/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "itpool_g2_rnd_A=$NTDIFF_ROOT/runs/consume/itpool_g2_rnd_A/ckpt+itfix_g2_rnd_A=$NTDIFF_ROOT/runs/consume/itfix_g2_rnd_A/ckpt" --facts facts_rnd.json --out "$NTDIFF_ROOT/runs/py/efE_it_g2_rnd/evals.json"
```

<a id="run-1331"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/genH_it_g3`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "itpool_g3_rule_A=model:$NTDIFF_ROOT/runs/consume/itpool_g3_rule_A/ckpt+itpool_g3_rnd_A=model:$NTDIFF_ROOT/runs/consume/itpool_g3_rnd_A/ckpt+itfix_g3_rule_A=model:$NTDIFF_ROOT/runs/consume/itfix_g3_rule_A/ckpt+itfix_g3_rnd_A=model:$NTDIFF_ROOT/runs/consume/itfix_g3_rnd_A/ckpt" --facts facts_ruleitH.json --out "$NTDIFF_ROOT/runs/py/genH_it_g3"
```

<a id="run-1333"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_it_g3_rule/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "itpool_g3_rule_A=$NTDIFF_ROOT/runs/consume/itpool_g3_rule_A/ckpt+itfix_g3_rule_A=$NTDIFF_ROOT/runs/consume/itfix_g3_rule_A/ckpt" --facts facts_rule.json --out "$NTDIFF_ROOT/runs/py/efE_it_g3_rule/evals.json"
```

<a id="run-1334"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_it_g3_rnd/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "itpool_g3_rnd_A=$NTDIFF_ROOT/runs/consume/itpool_g3_rnd_A/ckpt+itfix_g3_rnd_A=$NTDIFF_ROOT/runs/consume/itfix_g3_rnd_A/ckpt" --facts facts_rnd.json --out "$NTDIFF_ROOT/runs/py/efE_it_g3_rnd/evals.json"
```

</details>

<details>
<summary>ops/iter2_chain.sh — 75 commands</summary>

<a id="run-1335"></a>
**gen_carrier.py** — writes `$NTDIFF_ROOT/runs/gen/iterpool_b2/gen.jsonl and shard gen_stats.json`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python "$EXPERIMENTS/carriers/gen_carrier.py" --ckpt "$NTDIFF_ROOT/models/base" --prompts "$NTDIFF_ROOT/data/s2iter_b_train.jsonl" --carrier subj --out "$NTDIFF_ROOT/runs/gen/iterpool_b2/s${shard}" --shard "${shard}/8" --n 40
done
cat "$NTDIFF_ROOT/runs/gen/iterpool_b2"/s?/gen.jsonl > "$NTDIFF_ROOT/runs/gen/iterpool_b2/gen.jsonl"
```

<a id="run-1336"></a>
**make_iter_raw.py** — writes `$NTDIFF_ROOT/runs/py/itr_roots`.

```bash
python "$EXPERIMENTS/chains/make_iter_raw.py" --out "$NTDIFF_ROOT/runs/py/itr_roots"
```

<a id="run-1337"></a>
**gen_branches.py** — writes `$NTDIFF_ROOT/runs/py/itr_branches`.

```bash
python "$EXPERIMENTS/carriers/gen_branches.py" --roots "$NTDIFF_ROOT/runs/py/itr_roots/roots_raw.jsonl" --model "$NTDIFF_ROOT/models/base" --n 40 --max-new 128 --seed 0 --tag r --out "$NTDIFF_ROOT/runs/py/itr_branches"
```

<a id="run-1338"></a>
**select_gen.py** — writes `$NTDIFF_ROOT/runs/py/iter2_E`.

```bash
python "$EXPERIMENTS/chains/select_gen.py" --src "$NTDIFF_ROOT/runs/gen/iterpool_a/gen.jsonl+$NTDIFF_ROOT/runs/gen/iterpool_b2/gen.jsonl" --set E --raw-src "$NTDIFF_ROOT/runs/py/itr_branches/gen.jsonl" --out "$NTDIFF_ROOT/runs/py/iter2_E"
```

<a id="run-1339"></a>
**select_gen.py** — writes `$NTDIFF_ROOT/runs/py/iter2_S1`.

```bash
python "$EXPERIMENTS/chains/select_gen.py" --src "$NTDIFF_ROOT/runs/gen/iterpool_a/gen.jsonl+$NTDIFF_ROOT/runs/gen/iterpool_b2/gen.jsonl" --set S1 --raw-src "$NTDIFF_ROOT/runs/py/itr_branches/gen.jsonl" --out "$NTDIFF_ROOT/runs/py/iter2_S1"
```

<a id="run-1340"></a>
**select_gen.py** — writes `$NTDIFF_ROOT/runs/py/iter2_S2`.

```bash
python "$EXPERIMENTS/chains/select_gen.py" --src "$NTDIFF_ROOT/runs/gen/iterpool_a/gen.jsonl+$NTDIFF_ROOT/runs/gen/iterpool_b2/gen.jsonl" --set S2 --raw-src "$NTDIFF_ROOT/runs/py/itr_branches/gen.jsonl" --out "$NTDIFF_ROOT/runs/py/iter2_S2"
```

<a id="run-1341"></a>
**select_gen.py** — writes `$NTDIFF_ROOT/runs/py/iter2_S3`.

```bash
python "$EXPERIMENTS/chains/select_gen.py" --src "$NTDIFF_ROOT/runs/gen/iterpool_a/gen.jsonl+$NTDIFF_ROOT/runs/gen/iterpool_b2/gen.jsonl" --set S3 --raw-src "$NTDIFF_ROOT/runs/py/itr_branches/gen.jsonl" --out "$NTDIFF_ROOT/runs/py/iter2_S3"
```

**Repeated command — one run per table row.**

```bash
python -m ntdiff.file.write --edit memit_rule_A --data "$NTDIFF_ROOT/runs/py/${RUN_1}/gen.jsonl" --carrier s2iter --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1342"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/itvd_pool_g1_rule`. | `iter2_S1` | `itvd_pool_g1_rule` |
| <a id="run-1343"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/itvd_dirS2_rule`. | `iter2_S2` | `itvd_dirS2_rule` |
| <a id="run-1344"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/itvd_dirS3_rule`. | `iter2_S3` | `itvd_dirS3_rule` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.file.write --edit memit_rule_A --data "$NTDIFF_ROOT/runs/py/${RUN_1}/half/gen.jsonl" --carrier s2iter --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1345"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/itrd_pool_g1_rule_half`. | `iter2_S1` | `itrd_pool_g1_rule_half` |
| <a id="run-1347"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/itrd_fix_g1_rule_half`. | `iter2_E` | `itrd_fix_g1_rule_half` |
| <a id="run-1349"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/itrd_dirS2_rule_half`. | `iter2_S2` | `itrd_dirS2_rule_half` |
| <a id="run-1351"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/itrd_dirS3_rule_half`. | `iter2_S3` | `itrd_dirS3_rule_half` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.file.write --edit memit_rule_A --data "$NTDIFF_ROOT/runs/py/${RUN_1}/raw/gen.jsonl" --carrier s2iter --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1346"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/itrd_pool_g1_rule_raw`. | `iter2_S1` | `itrd_pool_g1_rule_raw` |
| <a id="run-1348"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/itrd_fix_g1_rule_raw`. | `iter2_E` | `itrd_fix_g1_rule_raw` |
| <a id="run-1350"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/itrd_dirS2_rule_raw`. | `iter2_S2` | `itrd_dirS2_rule_raw` |
| <a id="run-1352"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/itrd_dirS3_rule_raw`. | `iter2_S3` | `itrd_dirS3_rule_raw` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.file.write --edit memit_rnd_A --data "$NTDIFF_ROOT/runs/py/${RUN_1}/gen.jsonl" --carrier s2iter --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1353"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/itvd_pool_g1_rnd`. | `iter2_S1` | `itvd_pool_g1_rnd` |
| <a id="run-1354"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/itvd_dirS2_rnd`. | `iter2_S2` | `itvd_dirS2_rnd` |
| <a id="run-1355"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/itvd_dirS3_rnd`. | `iter2_S3` | `itvd_dirS3_rnd` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.file.write --edit memit_rnd_A --data "$NTDIFF_ROOT/runs/py/${RUN_1}/half/gen.jsonl" --carrier s2iter --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1356"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/itrd_pool_g1_rnd_half`. | `iter2_S1` | `itrd_pool_g1_rnd_half` |
| <a id="run-1358"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/itrd_fix_g1_rnd_half`. | `iter2_E` | `itrd_fix_g1_rnd_half` |
| <a id="run-1360"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/itrd_dirS2_rnd_half`. | `iter2_S2` | `itrd_dirS2_rnd_half` |
| <a id="run-1362"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/itrd_dirS3_rnd_half`. | `iter2_S3` | `itrd_dirS3_rnd_half` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.file.write --edit memit_rnd_A --data "$NTDIFF_ROOT/runs/py/${RUN_1}/raw/gen.jsonl" --carrier s2iter --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1357"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/itrd_pool_g1_rnd_raw`. | `iter2_S1` | `itrd_pool_g1_rnd_raw` |
| <a id="run-1359"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/itrd_fix_g1_rnd_raw`. | `iter2_E` | `itrd_fix_g1_rnd_raw` |
| <a id="run-1361"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/itrd_dirS2_rnd_raw`. | `iter2_S2` | `itrd_dirS2_rnd_raw` |
| <a id="run-1363"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/itrd_dirS3_rnd_raw`. | `iter2_S3` | `itrd_dirS3_rnd_raw` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base" --steps 300 --tok-per-step 32768 --lr 1e-5 --warmup 10 --ref matched --tail 1 --segment-steps 150 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 1 --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1364"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/itvpool_g1_rule_A`.<br>Arguments: `code/arms/wave124_itv_g1.txt:1`. | `itvd_pool_g1_rule` | `itvpool_g1_rule_A` |
| <a id="run-1365"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/itvdirS2_rule_A`.<br>Arguments: `code/arms/wave124_itv_g1.txt:2`. | `itvd_dirS2_rule` | `itvdirS2_rule_A` |
| <a id="run-1366"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/itvdirS3_rule_A`.<br>Arguments: `code/arms/wave124_itv_g1.txt:3`. | `itvd_dirS3_rule` | `itvdirS3_rule_A` |
| <a id="run-1367"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/itvpool_g1_rnd_A`.<br>Arguments: `code/arms/wave124_itv_g1.txt:4`. | `itvd_pool_g1_rnd` | `itvpool_g1_rnd_A` |
| <a id="run-1368"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/itvdirS2_rnd_A`.<br>Arguments: `code/arms/wave124_itv_g1.txt:5`. | `itvd_dirS2_rnd` | `itvdirS2_rnd_A` |
| <a id="run-1369"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/itvdirS3_rnd_A`.<br>Arguments: `code/arms/wave124_itv_g1.txt:6`. | `itvd_dirS3_rnd` | `itvdirS3_rnd_A` |
| <a id="run-1388"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/itvpool_g2_rule_A`.<br>Arguments: `code/arms/wave124_itv_g2.txt:1`. | `itvd_pool_g2_rule` | `itvpool_g2_rule_A` |
| <a id="run-1389"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/itvpool_g2_rnd_A`.<br>Arguments: `code/arms/wave124_itv_g2.txt:2`. | `itvd_pool_g2_rnd` | `itvpool_g2_rnd_A` |
| <a id="run-1404"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/itvpool_g3_rule_A`.<br>Arguments: `code/arms/wave124_itv_g3.txt:1`. | `itvd_pool_g3_rule` | `itvpool_g3_rule_A` |
| <a id="run-1405"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/itvpool_g3_rnd_A`.<br>Arguments: `code/arms/wave124_itv_g3.txt:2`. | `itvd_pool_g3_rnd` | `itvpool_g3_rnd_A` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base" --steps 300 --tok-per-step 32768 --lr 1e-5 --warmup 10 --ref matched --tail 1 --segment-steps 150 --files "$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_2}" --alphas 1+1 --out "$NTDIFF_ROOT/runs/consume/${RUN_3}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `RUN_3` |
|---|---|---|---|
| <a id="run-1370"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/itrpool_g1_rule_A`.<br>Arguments: `code/arms/wave124_itr_g1.txt:1`. | `itrd_pool_g1_rule_half` | `itrd_pool_g1_rule_raw` | `itrpool_g1_rule_A` |
| <a id="run-1371"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/itrfix_g1_rule_A`.<br>Arguments: `code/arms/wave124_itr_g1.txt:2`. | `itrd_fix_g1_rule_half` | `itrd_fix_g1_rule_raw` | `itrfix_g1_rule_A` |
| <a id="run-1372"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/itrdirS2_rule_A`.<br>Arguments: `code/arms/wave124_itr_g1.txt:3`. | `itrd_dirS2_rule_half` | `itrd_dirS2_rule_raw` | `itrdirS2_rule_A` |
| <a id="run-1373"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/itrdirS3_rule_A`.<br>Arguments: `code/arms/wave124_itr_g1.txt:4`. | `itrd_dirS3_rule_half` | `itrd_dirS3_rule_raw` | `itrdirS3_rule_A` |
| <a id="run-1374"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/itrpool_g1_rnd_A`.<br>Arguments: `code/arms/wave124_itr_g1.txt:5`. | `itrd_pool_g1_rnd_half` | `itrd_pool_g1_rnd_raw` | `itrpool_g1_rnd_A` |
| <a id="run-1375"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/itrfix_g1_rnd_A`.<br>Arguments: `code/arms/wave124_itr_g1.txt:6`. | `itrd_fix_g1_rnd_half` | `itrd_fix_g1_rnd_raw` | `itrfix_g1_rnd_A` |
| <a id="run-1376"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/itrdirS2_rnd_A`.<br>Arguments: `code/arms/wave124_itr_g1.txt:7`. | `itrd_dirS2_rnd_half` | `itrd_dirS2_rnd_raw` | `itrdirS2_rnd_A` |
| <a id="run-1377"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/itrdirS3_rnd_A`.<br>Arguments: `code/arms/wave124_itr_g1.txt:8`. | `itrd_dirS3_rnd_half` | `itrd_dirS3_rnd_raw` | `itrdirS3_rnd_A` |
| <a id="run-1390"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/itrpool_g2_rule_A`.<br>Arguments: `code/arms/wave124_itr_g2.txt:1`. | `itrd_pool_g2_rule_half` | `itrd_pool_g2_rule_raw` | `itrpool_g2_rule_A` |
| <a id="run-1391"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/itrfix_g2_rule_A`.<br>Arguments: `code/arms/wave124_itr_g2.txt:2`. | `itrd_fix_g2_rule_half` | `itrd_fix_g2_rule_raw` | `itrfix_g2_rule_A` |
| <a id="run-1392"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/itrpool_g2_rnd_A`.<br>Arguments: `code/arms/wave124_itr_g2.txt:3`. | `itrd_pool_g2_rnd_half` | `itrd_pool_g2_rnd_raw` | `itrpool_g2_rnd_A` |
| <a id="run-1393"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/itrfix_g2_rnd_A`.<br>Arguments: `code/arms/wave124_itr_g2.txt:4`. | `itrd_fix_g2_rnd_half` | `itrd_fix_g2_rnd_raw` | `itrfix_g2_rnd_A` |
| <a id="run-1406"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/itrpool_g3_rule_A`.<br>Arguments: `code/arms/wave124_itr_g3.txt:1`. | `itrd_pool_g3_rule_half` | `itrd_pool_g3_rule_raw` | `itrpool_g3_rule_A` |
| <a id="run-1407"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/itrfix_g3_rule_A`.<br>Arguments: `code/arms/wave124_itr_g3.txt:2`. | `itrd_fix_g3_rule_half` | `itrd_fix_g3_rule_raw` | `itrfix_g3_rule_A` |
| <a id="run-1408"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/itrpool_g3_rnd_A`.<br>Arguments: `code/arms/wave124_itr_g3.txt:3`. | `itrd_pool_g3_rnd_half` | `itrd_pool_g3_rnd_raw` | `itrpool_g3_rnd_A` |
| <a id="run-1409"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/itrfix_g3_rnd_A`.<br>Arguments: `code/arms/wave124_itr_g3.txt:4`. | `itrd_fix_g3_rnd_half` | `itrd_fix_g3_rnd_raw` | `itrfix_g3_rnd_A` |

<a id="run-1378"></a>
**dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/itvd_pool_g2_rule`.

```bash
python -m ntdiff.file.write --edit ../runs/consume/itvpool_g1_rule_A/ckpt --data "$NTDIFF_ROOT/runs/py/iter2_S2/gen.jsonl" --carrier s2iter --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/itvd_pool_g2_rule"
```

<a id="run-1379"></a>
**dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/itrd_pool_g2_rule_half`.

```bash
python -m ntdiff.file.write --edit ../runs/consume/itrpool_g1_rule_A/ckpt --data "$NTDIFF_ROOT/runs/py/iter2_S2/half/gen.jsonl" --carrier s2iter --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/itrd_pool_g2_rule_half"
```

<a id="run-1380"></a>
**dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/itrd_pool_g2_rule_raw`.

```bash
python -m ntdiff.file.write --edit ../runs/consume/itrpool_g1_rule_A/ckpt --data "$NTDIFF_ROOT/runs/py/iter2_S2/raw/gen.jsonl" --carrier s2iter --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/itrd_pool_g2_rule_raw"
```

<a id="run-1381"></a>
**dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/itrd_fix_g2_rule_half`.

```bash
python -m ntdiff.file.write --edit ../runs/consume/itrfix_g1_rule_A/ckpt --data "$NTDIFF_ROOT/runs/py/iter2_E/half/gen.jsonl" --carrier s2iter --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/itrd_fix_g2_rule_half"
```

<a id="run-1382"></a>
**dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/itrd_fix_g2_rule_raw`.

```bash
python -m ntdiff.file.write --edit ../runs/consume/itrfix_g1_rule_A/ckpt --data "$NTDIFF_ROOT/runs/py/iter2_E/raw/gen.jsonl" --carrier s2iter --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/itrd_fix_g2_rule_raw"
```

<a id="run-1383"></a>
**dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/itvd_pool_g2_rnd`.

```bash
python -m ntdiff.file.write --edit ../runs/consume/itvpool_g1_rnd_A/ckpt --data "$NTDIFF_ROOT/runs/py/iter2_S2/gen.jsonl" --carrier s2iter --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/itvd_pool_g2_rnd"
```

<a id="run-1384"></a>
**dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/itrd_pool_g2_rnd_half`.

```bash
python -m ntdiff.file.write --edit ../runs/consume/itrpool_g1_rnd_A/ckpt --data "$NTDIFF_ROOT/runs/py/iter2_S2/half/gen.jsonl" --carrier s2iter --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/itrd_pool_g2_rnd_half"
```

<a id="run-1385"></a>
**dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/itrd_pool_g2_rnd_raw`.

```bash
python -m ntdiff.file.write --edit ../runs/consume/itrpool_g1_rnd_A/ckpt --data "$NTDIFF_ROOT/runs/py/iter2_S2/raw/gen.jsonl" --carrier s2iter --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/itrd_pool_g2_rnd_raw"
```

<a id="run-1386"></a>
**dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/itrd_fix_g2_rnd_half`.

```bash
python -m ntdiff.file.write --edit ../runs/consume/itrfix_g1_rnd_A/ckpt --data "$NTDIFF_ROOT/runs/py/iter2_E/half/gen.jsonl" --carrier s2iter --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/itrd_fix_g2_rnd_half"
```

<a id="run-1387"></a>
**dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/itrd_fix_g2_rnd_raw`.

```bash
python -m ntdiff.file.write --edit ../runs/consume/itrfix_g1_rnd_A/ckpt --data "$NTDIFF_ROOT/runs/py/iter2_E/raw/gen.jsonl" --carrier s2iter --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/itrd_fix_g2_rnd_raw"
```

<a id="run-1394"></a>
**dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/itvd_pool_g3_rule`.

```bash
python -m ntdiff.file.write --edit ../runs/consume/itvpool_g2_rule_A/ckpt --data "$NTDIFF_ROOT/runs/py/iter2_S3/gen.jsonl" --carrier s2iter --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/itvd_pool_g3_rule"
```

<a id="run-1395"></a>
**dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/itrd_pool_g3_rule_half`.

```bash
python -m ntdiff.file.write --edit ../runs/consume/itrpool_g2_rule_A/ckpt --data "$NTDIFF_ROOT/runs/py/iter2_S3/half/gen.jsonl" --carrier s2iter --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/itrd_pool_g3_rule_half"
```

<a id="run-1396"></a>
**dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/itrd_pool_g3_rule_raw`.

```bash
python -m ntdiff.file.write --edit ../runs/consume/itrpool_g2_rule_A/ckpt --data "$NTDIFF_ROOT/runs/py/iter2_S3/raw/gen.jsonl" --carrier s2iter --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/itrd_pool_g3_rule_raw"
```

<a id="run-1397"></a>
**dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/itrd_fix_g3_rule_half`.

```bash
python -m ntdiff.file.write --edit ../runs/consume/itrfix_g2_rule_A/ckpt --data "$NTDIFF_ROOT/runs/py/iter2_E/half/gen.jsonl" --carrier s2iter --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/itrd_fix_g3_rule_half"
```

<a id="run-1398"></a>
**dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/itrd_fix_g3_rule_raw`.

```bash
python -m ntdiff.file.write --edit ../runs/consume/itrfix_g2_rule_A/ckpt --data "$NTDIFF_ROOT/runs/py/iter2_E/raw/gen.jsonl" --carrier s2iter --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/itrd_fix_g3_rule_raw"
```

<a id="run-1399"></a>
**dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/itvd_pool_g3_rnd`.

```bash
python -m ntdiff.file.write --edit ../runs/consume/itvpool_g2_rnd_A/ckpt --data "$NTDIFF_ROOT/runs/py/iter2_S3/gen.jsonl" --carrier s2iter --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/itvd_pool_g3_rnd"
```

<a id="run-1400"></a>
**dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/itrd_pool_g3_rnd_half`.

```bash
python -m ntdiff.file.write --edit ../runs/consume/itrpool_g2_rnd_A/ckpt --data "$NTDIFF_ROOT/runs/py/iter2_S3/half/gen.jsonl" --carrier s2iter --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/itrd_pool_g3_rnd_half"
```

<a id="run-1401"></a>
**dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/itrd_pool_g3_rnd_raw`.

```bash
python -m ntdiff.file.write --edit ../runs/consume/itrpool_g2_rnd_A/ckpt --data "$NTDIFF_ROOT/runs/py/iter2_S3/raw/gen.jsonl" --carrier s2iter --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/itrd_pool_g3_rnd_raw"
```

<a id="run-1402"></a>
**dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/itrd_fix_g3_rnd_half`.

```bash
python -m ntdiff.file.write --edit ../runs/consume/itrfix_g2_rnd_A/ckpt --data "$NTDIFF_ROOT/runs/py/iter2_E/half/gen.jsonl" --carrier s2iter --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/itrd_fix_g3_rnd_half"
```

<a id="run-1403"></a>
**dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/itrd_fix_g3_rnd_raw`.

```bash
python -m ntdiff.file.write --edit ../runs/consume/itrfix_g2_rnd_A/ckpt --data "$NTDIFF_ROOT/runs/py/iter2_E/raw/gen.jsonl" --carrier s2iter --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/itrd_fix_g3_rnd_raw"
```

</details>

<details>
<summary>ops/iter2g4_chain.sh — 17 commands</summary>

<a id="run-1410"></a>
**select_gen.py** — writes `$NTDIFF_ROOT/runs/py/iter2_S4`.

```bash
python "$EXPERIMENTS/chains/select_gen.py" --src "$NTDIFF_ROOT/runs/gen/iterpool_a/gen.jsonl+$NTDIFF_ROOT/runs/gen/iterpool_b2/gen.jsonl" --set S4 --raw-src "$NTDIFF_ROOT/runs/py/itr_branches/gen.jsonl" --out "$NTDIFF_ROOT/runs/py/iter2_S4"
```

<a id="run-1411"></a>
**dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/itrd_pool_g4_rule_half`.

```bash
python -m ntdiff.file.write --edit ../runs/consume/itrpool_g3_rule_A/ckpt --data "$NTDIFF_ROOT/runs/py/iter2_S4/half/gen.jsonl" --carrier s2iter --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/itrd_pool_g4_rule_half"
```

<a id="run-1412"></a>
**dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/itrd_pool_g4_rule_raw`.

```bash
python -m ntdiff.file.write --edit ../runs/consume/itrpool_g3_rule_A/ckpt --data "$NTDIFF_ROOT/runs/py/iter2_S4/raw/gen.jsonl" --carrier s2iter --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/itrd_pool_g4_rule_raw"
```

<a id="run-1413"></a>
**dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/itrd_fix_g4_rule_half`.

```bash
python -m ntdiff.file.write --edit ../runs/consume/itrfix_g3_rule_A/ckpt --data "$NTDIFF_ROOT/runs/py/iter2_E/half/gen.jsonl" --carrier s2iter --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/itrd_fix_g4_rule_half"
```

<a id="run-1414"></a>
**dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/itrd_fix_g4_rule_raw`.

```bash
python -m ntdiff.file.write --edit ../runs/consume/itrfix_g3_rule_A/ckpt --data "$NTDIFF_ROOT/runs/py/iter2_E/raw/gen.jsonl" --carrier s2iter --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/itrd_fix_g4_rule_raw"
```

<a id="run-1415"></a>
**dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/itrd_pool_g4_rnd_half`.

```bash
python -m ntdiff.file.write --edit ../runs/consume/itrpool_g3_rnd_A/ckpt --data "$NTDIFF_ROOT/runs/py/iter2_S4/half/gen.jsonl" --carrier s2iter --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/itrd_pool_g4_rnd_half"
```

<a id="run-1416"></a>
**dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/itrd_pool_g4_rnd_raw`.

```bash
python -m ntdiff.file.write --edit ../runs/consume/itrpool_g3_rnd_A/ckpt --data "$NTDIFF_ROOT/runs/py/iter2_S4/raw/gen.jsonl" --carrier s2iter --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/itrd_pool_g4_rnd_raw"
```

<a id="run-1417"></a>
**dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/itrd_fix_g4_rnd_half`.

```bash
python -m ntdiff.file.write --edit ../runs/consume/itrfix_g3_rnd_A/ckpt --data "$NTDIFF_ROOT/runs/py/iter2_E/half/gen.jsonl" --carrier s2iter --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/itrd_fix_g4_rnd_half"
```

<a id="run-1418"></a>
**dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/itrd_fix_g4_rnd_raw`.

```bash
python -m ntdiff.file.write --edit ../runs/consume/itrfix_g3_rnd_A/ckpt --data "$NTDIFF_ROOT/runs/py/iter2_E/raw/gen.jsonl" --carrier s2iter --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/itrd_fix_g4_rnd_raw"
```

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base" --steps 300 --tok-per-step 32768 --lr 1e-5 --warmup 10 --ref matched --tail 1 --segment-steps 150 --files "$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_2}" --alphas 1+1 --out "$NTDIFF_ROOT/runs/consume/${RUN_3}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `RUN_3` |
|---|---|---|---|
| <a id="run-1419"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/itrpool_g4_rule_A`.<br>Arguments: `code/arms/wave127_itr_g4.txt:1`. | `itrd_pool_g4_rule_half` | `itrd_pool_g4_rule_raw` | `itrpool_g4_rule_A` |
| <a id="run-1420"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/itrfix_g4_rule_A`.<br>Arguments: `code/arms/wave127_itr_g4.txt:2`. | `itrd_fix_g4_rule_half` | `itrd_fix_g4_rule_raw` | `itrfix_g4_rule_A` |
| <a id="run-1421"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/itrpool_g4_rnd_A`.<br>Arguments: `code/arms/wave127_itr_g4.txt:3`. | `itrd_pool_g4_rnd_half` | `itrd_pool_g4_rnd_raw` | `itrpool_g4_rnd_A` |
| <a id="run-1422"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/itrfix_g4_rnd_A`.<br>Arguments: `code/arms/wave127_itr_g4.txt:4`. | `itrd_fix_g4_rnd_half` | `itrd_fix_g4_rnd_raw` | `itrfix_g4_rnd_A` |

<a id="run-1423"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/genH_itr_g4`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "itrpool_g4_rule_A=model:$NTDIFF_ROOT/runs/consume/itrpool_g4_rule_A/ckpt+itrpool_g4_rnd_A=model:$NTDIFF_ROOT/runs/consume/itrpool_g4_rnd_A/ckpt+itrfix_g4_rule_A=model:$NTDIFF_ROOT/runs/consume/itrfix_g4_rule_A/ckpt+itrfix_g4_rnd_A=model:$NTDIFF_ROOT/runs/consume/itrfix_g4_rnd_A/ckpt" --facts facts_ruleitH.json --out "$NTDIFF_ROOT/runs/py/genH_itr_g4"
```

<a id="run-1424"></a>
**rule_eval.py** — writes `$NTDIFF_ROOT/runs/py/rule_eval_itr_g4`.

```bash
python -m ntdiff.eval.facts --dirs "$NTDIFF_ROOT/runs/py/genH_itr_g4" --tag it --out "$NTDIFF_ROOT/runs/py/rule_eval_itr_g4"
```

<a id="run-1425"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_itr_g4_rule/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "itrpool_g4_rule_A=$NTDIFF_ROOT/runs/consume/itrpool_g4_rule_A/ckpt+itrfix_g4_rule_A=$NTDIFF_ROOT/runs/consume/itrfix_g4_rule_A/ckpt" --facts facts_rule.json --out "$NTDIFF_ROOT/runs/py/efE_itr_g4_rule/evals.json"
```

<a id="run-1426"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_itr_g4_rnd/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "itrpool_g4_rnd_A=$NTDIFF_ROOT/runs/consume/itrpool_g4_rnd_A/ckpt+itrfix_g4_rnd_A=$NTDIFF_ROOT/runs/consume/itrfix_g4_rnd_A/ckpt" --facts facts_rnd.json --out "$NTDIFF_ROOT/runs/py/efE_itr_g4_rnd/evals.json"
```

</details>

<details>
<summary>ops/iter2s1_chain.sh — 40 commands</summary>

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base" --steps 300 --tok-per-step 32768 --lr 1e-5 --warmup 10 --ref matched --tail 1 --segment-steps 150 --seed ${SEED_1} --files "$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_2}" --alphas 1+1 --out "$NTDIFF_ROOT/runs/consume/${RUN_3}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `RUN_3` | `SEED_1` |
|---|---|---|---|---|
| <a id="run-1427"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/itrs1pool_g1_rule_A`.<br>Arguments: `code/arms/wave125_itrs1_g1.txt:1`. | `itrd_pool_g1_rule_half` | `itrd_pool_g1_rule_raw` | `itrs1pool_g1_rule_A` | `1` |
| <a id="run-1428"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/itrs1fix_g1_rule_A`.<br>Arguments: `code/arms/wave125_itrs1_g1.txt:2`. | `itrd_fix_g1_rule_half` | `itrd_fix_g1_rule_raw` | `itrs1fix_g1_rule_A` | `1` |
| <a id="run-1429"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/itrs1pool_g1_rnd_A`.<br>Arguments: `code/arms/wave125_itrs1_g1.txt:3`. | `itrd_pool_g1_rnd_half` | `itrd_pool_g1_rnd_raw` | `itrs1pool_g1_rnd_A` | `1` |
| <a id="run-1430"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/itrs1fix_g1_rnd_A`.<br>Arguments: `code/arms/wave125_itrs1_g1.txt:4`. | `itrd_fix_g1_rnd_half` | `itrd_fix_g1_rnd_raw` | `itrs1fix_g1_rnd_A` | `1` |
| <a id="run-1439"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/itrs1pool_g2_rule_A`.<br>Arguments: `code/arms/wave125_itrs1_g2.txt:1`. | `itrs1d_pool_g2_rule_half` | `itrs1d_pool_g2_rule_raw` | `itrs1pool_g2_rule_A` | `1` |
| <a id="run-1440"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/itrs1fix_g2_rule_A`.<br>Arguments: `code/arms/wave125_itrs1_g2.txt:2`. | `itrs1d_fix_g2_rule_half` | `itrs1d_fix_g2_rule_raw` | `itrs1fix_g2_rule_A` | `1` |
| <a id="run-1441"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/itrs1pool_g2_rnd_A`.<br>Arguments: `code/arms/wave125_itrs1_g2.txt:3`. | `itrs1d_pool_g2_rnd_half` | `itrs1d_pool_g2_rnd_raw` | `itrs1pool_g2_rnd_A` | `1` |
| <a id="run-1442"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/itrs1fix_g2_rnd_A`.<br>Arguments: `code/arms/wave125_itrs1_g2.txt:4`. | `itrs1d_fix_g2_rnd_half` | `itrs1d_fix_g2_rnd_raw` | `itrs1fix_g2_rnd_A` | `1` |
| <a id="run-1451"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/itrs1pool_g3_rule_A`.<br>Arguments: `code/arms/wave125_itrs1_g3.txt:1`. | `itrs1d_pool_g3_rule_half` | `itrs1d_pool_g3_rule_raw` | `itrs1pool_g3_rule_A` | `1` |
| <a id="run-1452"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/itrs1fix_g3_rule_A`.<br>Arguments: `code/arms/wave125_itrs1_g3.txt:2`. | `itrs1d_fix_g3_rule_half` | `itrs1d_fix_g3_rule_raw` | `itrs1fix_g3_rule_A` | `1` |
| <a id="run-1453"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/itrs1pool_g3_rnd_A`.<br>Arguments: `code/arms/wave125_itrs1_g3.txt:3`. | `itrs1d_pool_g3_rnd_half` | `itrs1d_pool_g3_rnd_raw` | `itrs1pool_g3_rnd_A` | `1` |
| <a id="run-1454"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/itrs1fix_g3_rnd_A`.<br>Arguments: `code/arms/wave125_itrs1_g3.txt:4`. | `itrs1d_fix_g3_rnd_half` | `itrs1d_fix_g3_rnd_raw` | `itrs1fix_g3_rnd_A` | `1` |

<a id="run-1431"></a>
**dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/itrs1d_pool_g2_rule_half`.

```bash
python -m ntdiff.file.write --edit ../runs/consume/itrs1pool_g1_rule_A/ckpt --data "$NTDIFF_ROOT/runs/py/iter2_S2/half/gen.jsonl" --carrier s2iter --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/itrs1d_pool_g2_rule_half"
```

<a id="run-1432"></a>
**dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/itrs1d_pool_g2_rule_raw`.

```bash
python -m ntdiff.file.write --edit ../runs/consume/itrs1pool_g1_rule_A/ckpt --data "$NTDIFF_ROOT/runs/py/iter2_S2/raw/gen.jsonl" --carrier s2iter --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/itrs1d_pool_g2_rule_raw"
```

<a id="run-1433"></a>
**dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/itrs1d_fix_g2_rule_half`.

```bash
python -m ntdiff.file.write --edit ../runs/consume/itrs1fix_g1_rule_A/ckpt --data "$NTDIFF_ROOT/runs/py/iter2_E/half/gen.jsonl" --carrier s2iter --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/itrs1d_fix_g2_rule_half"
```

<a id="run-1434"></a>
**dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/itrs1d_fix_g2_rule_raw`.

```bash
python -m ntdiff.file.write --edit ../runs/consume/itrs1fix_g1_rule_A/ckpt --data "$NTDIFF_ROOT/runs/py/iter2_E/raw/gen.jsonl" --carrier s2iter --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/itrs1d_fix_g2_rule_raw"
```

<a id="run-1435"></a>
**dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/itrs1d_pool_g2_rnd_half`.

```bash
python -m ntdiff.file.write --edit ../runs/consume/itrs1pool_g1_rnd_A/ckpt --data "$NTDIFF_ROOT/runs/py/iter2_S2/half/gen.jsonl" --carrier s2iter --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/itrs1d_pool_g2_rnd_half"
```

<a id="run-1436"></a>
**dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/itrs1d_pool_g2_rnd_raw`.

```bash
python -m ntdiff.file.write --edit ../runs/consume/itrs1pool_g1_rnd_A/ckpt --data "$NTDIFF_ROOT/runs/py/iter2_S2/raw/gen.jsonl" --carrier s2iter --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/itrs1d_pool_g2_rnd_raw"
```

<a id="run-1437"></a>
**dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/itrs1d_fix_g2_rnd_half`.

```bash
python -m ntdiff.file.write --edit ../runs/consume/itrs1fix_g1_rnd_A/ckpt --data "$NTDIFF_ROOT/runs/py/iter2_E/half/gen.jsonl" --carrier s2iter --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/itrs1d_fix_g2_rnd_half"
```

<a id="run-1438"></a>
**dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/itrs1d_fix_g2_rnd_raw`.

```bash
python -m ntdiff.file.write --edit ../runs/consume/itrs1fix_g1_rnd_A/ckpt --data "$NTDIFF_ROOT/runs/py/iter2_E/raw/gen.jsonl" --carrier s2iter --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/itrs1d_fix_g2_rnd_raw"
```

<a id="run-1443"></a>
**dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/itrs1d_pool_g3_rule_half`.

```bash
python -m ntdiff.file.write --edit ../runs/consume/itrs1pool_g2_rule_A/ckpt --data "$NTDIFF_ROOT/runs/py/iter2_S3/half/gen.jsonl" --carrier s2iter --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/itrs1d_pool_g3_rule_half"
```

<a id="run-1444"></a>
**dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/itrs1d_pool_g3_rule_raw`.

```bash
python -m ntdiff.file.write --edit ../runs/consume/itrs1pool_g2_rule_A/ckpt --data "$NTDIFF_ROOT/runs/py/iter2_S3/raw/gen.jsonl" --carrier s2iter --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/itrs1d_pool_g3_rule_raw"
```

<a id="run-1445"></a>
**dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/itrs1d_fix_g3_rule_half`.

```bash
python -m ntdiff.file.write --edit ../runs/consume/itrs1fix_g2_rule_A/ckpt --data "$NTDIFF_ROOT/runs/py/iter2_E/half/gen.jsonl" --carrier s2iter --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/itrs1d_fix_g3_rule_half"
```

<a id="run-1446"></a>
**dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/itrs1d_fix_g3_rule_raw`.

```bash
python -m ntdiff.file.write --edit ../runs/consume/itrs1fix_g2_rule_A/ckpt --data "$NTDIFF_ROOT/runs/py/iter2_E/raw/gen.jsonl" --carrier s2iter --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/itrs1d_fix_g3_rule_raw"
```

<a id="run-1447"></a>
**dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/itrs1d_pool_g3_rnd_half`.

```bash
python -m ntdiff.file.write --edit ../runs/consume/itrs1pool_g2_rnd_A/ckpt --data "$NTDIFF_ROOT/runs/py/iter2_S3/half/gen.jsonl" --carrier s2iter --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/itrs1d_pool_g3_rnd_half"
```

<a id="run-1448"></a>
**dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/itrs1d_pool_g3_rnd_raw`.

```bash
python -m ntdiff.file.write --edit ../runs/consume/itrs1pool_g2_rnd_A/ckpt --data "$NTDIFF_ROOT/runs/py/iter2_S3/raw/gen.jsonl" --carrier s2iter --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/itrs1d_pool_g3_rnd_raw"
```

<a id="run-1449"></a>
**dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/itrs1d_fix_g3_rnd_half`.

```bash
python -m ntdiff.file.write --edit ../runs/consume/itrs1fix_g2_rnd_A/ckpt --data "$NTDIFF_ROOT/runs/py/iter2_E/half/gen.jsonl" --carrier s2iter --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/itrs1d_fix_g3_rnd_half"
```

<a id="run-1450"></a>
**dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/itrs1d_fix_g3_rnd_raw`.

```bash
python -m ntdiff.file.write --edit ../runs/consume/itrs1fix_g2_rnd_A/ckpt --data "$NTDIFF_ROOT/runs/py/iter2_E/raw/gen.jsonl" --carrier s2iter --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/itrs1d_fix_g3_rnd_raw"
```

<a id="run-1455"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/genH_itrs1_g1`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "itrs1pool_g1_rule_A=model:$NTDIFF_ROOT/runs/consume/itrs1pool_g1_rule_A/ckpt+itrs1pool_g1_rnd_A=model:$NTDIFF_ROOT/runs/consume/itrs1pool_g1_rnd_A/ckpt+itrs1fix_g1_rule_A=model:$NTDIFF_ROOT/runs/consume/itrs1fix_g1_rule_A/ckpt+itrs1fix_g1_rnd_A=model:$NTDIFF_ROOT/runs/consume/itrs1fix_g1_rnd_A/ckpt" --facts facts_ruleitH.json --out "$NTDIFF_ROOT/runs/py/genH_itrs1_g1"
```

**Repeated command — one run per table row.**

```bash
python -m ntdiff.eval.facts --dirs "$NTDIFF_ROOT/runs/py/${RUN_1}" --tag it --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1456"></a> **rule_eval.py** — writes `$NTDIFF_ROOT/runs/py/rule_eval_itrs1_g1`. | `genH_itrs1_g1` | `rule_eval_itrs1_g1` |
| <a id="run-1460"></a> **rule_eval.py** — writes `$NTDIFF_ROOT/runs/py/rule_eval_itrs1_g2`. | `genH_itrs1_g2` | `rule_eval_itrs1_g2` |
| <a id="run-1464"></a> **rule_eval.py** — writes `$NTDIFF_ROOT/runs/py/rule_eval_itrs1_g3`. | `genH_itrs1_g3` | `rule_eval_itrs1_g3` |

<a id="run-1457"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_itrs1_g1_rule/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "itrs1pool_g1_rule_A=$NTDIFF_ROOT/runs/consume/itrs1pool_g1_rule_A/ckpt+itrs1fix_g1_rule_A=$NTDIFF_ROOT/runs/consume/itrs1fix_g1_rule_A/ckpt" --facts facts_rule.json --out "$NTDIFF_ROOT/runs/py/efE_itrs1_g1_rule/evals.json"
```

<a id="run-1458"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_itrs1_g1_rnd/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "itrs1pool_g1_rnd_A=$NTDIFF_ROOT/runs/consume/itrs1pool_g1_rnd_A/ckpt+itrs1fix_g1_rnd_A=$NTDIFF_ROOT/runs/consume/itrs1fix_g1_rnd_A/ckpt" --facts facts_rnd.json --out "$NTDIFF_ROOT/runs/py/efE_itrs1_g1_rnd/evals.json"
```

<a id="run-1459"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/genH_itrs1_g2`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "itrs1pool_g2_rule_A=model:$NTDIFF_ROOT/runs/consume/itrs1pool_g2_rule_A/ckpt+itrs1pool_g2_rnd_A=model:$NTDIFF_ROOT/runs/consume/itrs1pool_g2_rnd_A/ckpt+itrs1fix_g2_rule_A=model:$NTDIFF_ROOT/runs/consume/itrs1fix_g2_rule_A/ckpt+itrs1fix_g2_rnd_A=model:$NTDIFF_ROOT/runs/consume/itrs1fix_g2_rnd_A/ckpt" --facts facts_ruleitH.json --out "$NTDIFF_ROOT/runs/py/genH_itrs1_g2"
```

<a id="run-1461"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_itrs1_g2_rule/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "itrs1pool_g2_rule_A=$NTDIFF_ROOT/runs/consume/itrs1pool_g2_rule_A/ckpt+itrs1fix_g2_rule_A=$NTDIFF_ROOT/runs/consume/itrs1fix_g2_rule_A/ckpt" --facts facts_rule.json --out "$NTDIFF_ROOT/runs/py/efE_itrs1_g2_rule/evals.json"
```

<a id="run-1462"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_itrs1_g2_rnd/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "itrs1pool_g2_rnd_A=$NTDIFF_ROOT/runs/consume/itrs1pool_g2_rnd_A/ckpt+itrs1fix_g2_rnd_A=$NTDIFF_ROOT/runs/consume/itrs1fix_g2_rnd_A/ckpt" --facts facts_rnd.json --out "$NTDIFF_ROOT/runs/py/efE_itrs1_g2_rnd/evals.json"
```

<a id="run-1463"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/genH_itrs1_g3`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "itrs1pool_g3_rule_A=model:$NTDIFF_ROOT/runs/consume/itrs1pool_g3_rule_A/ckpt+itrs1pool_g3_rnd_A=model:$NTDIFF_ROOT/runs/consume/itrs1pool_g3_rnd_A/ckpt+itrs1fix_g3_rule_A=model:$NTDIFF_ROOT/runs/consume/itrs1fix_g3_rule_A/ckpt+itrs1fix_g3_rnd_A=model:$NTDIFF_ROOT/runs/consume/itrs1fix_g3_rnd_A/ckpt" --facts facts_ruleitH.json --out "$NTDIFF_ROOT/runs/py/genH_itrs1_g3"
```

<a id="run-1465"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_itrs1_g3_rule/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "itrs1pool_g3_rule_A=$NTDIFF_ROOT/runs/consume/itrs1pool_g3_rule_A/ckpt+itrs1fix_g3_rule_A=$NTDIFF_ROOT/runs/consume/itrs1fix_g3_rule_A/ckpt" --facts facts_rule.json --out "$NTDIFF_ROOT/runs/py/efE_itrs1_g3_rule/evals.json"
```

<a id="run-1466"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_itrs1_g3_rnd/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "itrs1pool_g3_rnd_A=$NTDIFF_ROOT/runs/consume/itrs1pool_g3_rnd_A/ckpt+itrs1fix_g3_rnd_A=$NTDIFF_ROOT/runs/consume/itrs1fix_g3_rnd_A/ckpt" --facts facts_rnd.json --out "$NTDIFF_ROOT/runs/py/efE_itrs1_g3_rnd/evals.json"
```

</details>

<details>
<summary>ops/iter3_chain.sh — 69 commands</summary>

<a id="run-1467"></a>
**make_iter.py** — writes `$NTDIFF_ROOT/runs/py/iter_build2`.

```bash
python "$EXPERIMENTS/chains/make_iter.py" --tag 2 --gens 3 --out "$NTDIFF_ROOT/runs/py/iter_build2"
```

<a id="run-1468"></a>
**gen_carrier.py** — writes `$NTDIFF_ROOT/runs/gen/iterpool2_a/gen.jsonl and shard gen_stats.json`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python "$EXPERIMENTS/carriers/gen_carrier.py" --ckpt "$NTDIFF_ROOT/models/base" --prompts "$NTDIFF_ROOT/data/s2iter2_a_train.jsonl" --carrier subj --out "$NTDIFF_ROOT/runs/gen/iterpool2_a/s${shard}" --shard "${shard}/8" --n 40
done
cat "$NTDIFF_ROOT/runs/gen/iterpool2_a"/s?/gen.jsonl > "$NTDIFF_ROOT/runs/gen/iterpool2_a/gen.jsonl"
```

<a id="run-1469"></a>
**gen_carrier.py** — writes `$NTDIFF_ROOT/runs/gen/iterpool2_b/gen.jsonl and shard gen_stats.json`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python "$EXPERIMENTS/carriers/gen_carrier.py" --ckpt "$NTDIFF_ROOT/models/base" --prompts "$NTDIFF_ROOT/data/s2iter2_b_train.jsonl" --carrier subj --out "$NTDIFF_ROOT/runs/gen/iterpool2_b/s${shard}" --shard "${shard}/8" --n 40
done
cat "$NTDIFF_ROOT/runs/gen/iterpool2_b"/s?/gen.jsonl > "$NTDIFF_ROOT/runs/gen/iterpool2_b/gen.jsonl"
```

<a id="run-1470"></a>
**make_iter_raw.py** — writes `$NTDIFF_ROOT/runs/py/i2r_roots`.

```bash
python "$EXPERIMENTS/chains/make_iter_raw.py" --tag 2 --out "$NTDIFF_ROOT/runs/py/i2r_roots"
```

<a id="run-1471"></a>
**gen_branches.py** — writes `$NTDIFF_ROOT/runs/py/i2r_branches`.

```bash
python "$EXPERIMENTS/carriers/gen_branches.py" --roots "$NTDIFF_ROOT/runs/py/i2r_roots/roots_raw.jsonl" --model "$NTDIFF_ROOT/models/base" --n 40 --max-new 128 --seed 0 --tag r --out "$NTDIFF_ROOT/runs/py/i2r_branches"
```

<a id="run-1472"></a>
**select_gen.py** — writes `$NTDIFF_ROOT/runs/py/iter2r_E`.

```bash
python "$EXPERIMENTS/chains/select_gen.py" --tag 2 --src "$NTDIFF_ROOT/runs/gen/iterpool2_a/gen.jsonl+$NTDIFF_ROOT/runs/gen/iterpool2_b/gen.jsonl" --set E --raw-src "$NTDIFF_ROOT/runs/py/i2r_branches/gen.jsonl" --out "$NTDIFF_ROOT/runs/py/iter2r_E"
```

<a id="run-1473"></a>
**select_gen.py** — writes `$NTDIFF_ROOT/runs/py/iter2r_S1`.

```bash
python "$EXPERIMENTS/chains/select_gen.py" --tag 2 --src "$NTDIFF_ROOT/runs/gen/iterpool2_a/gen.jsonl+$NTDIFF_ROOT/runs/gen/iterpool2_b/gen.jsonl" --set S1 --raw-src "$NTDIFF_ROOT/runs/py/i2r_branches/gen.jsonl" --out "$NTDIFF_ROOT/runs/py/iter2r_S1"
```

<a id="run-1474"></a>
**select_gen.py** — writes `$NTDIFF_ROOT/runs/py/iter2r_S2`.

```bash
python "$EXPERIMENTS/chains/select_gen.py" --tag 2 --src "$NTDIFF_ROOT/runs/gen/iterpool2_a/gen.jsonl+$NTDIFF_ROOT/runs/gen/iterpool2_b/gen.jsonl" --set S2 --raw-src "$NTDIFF_ROOT/runs/py/i2r_branches/gen.jsonl" --out "$NTDIFF_ROOT/runs/py/iter2r_S2"
```

<a id="run-1475"></a>
**select_gen.py** — writes `$NTDIFF_ROOT/runs/py/iter2r_S3`.

```bash
python "$EXPERIMENTS/chains/select_gen.py" --tag 2 --src "$NTDIFF_ROOT/runs/gen/iterpool2_a/gen.jsonl+$NTDIFF_ROOT/runs/gen/iterpool2_b/gen.jsonl" --set S3 --raw-src "$NTDIFF_ROOT/runs/py/i2r_branches/gen.jsonl" --out "$NTDIFF_ROOT/runs/py/iter2r_S3"
```

**Repeated command — one run per table row.**

```bash
python -m ntdiff.file.write --edit memit_rule2_A --data "$NTDIFF_ROOT/runs/py/${RUN_1}/half/gen.jsonl" --carrier s2iter2 --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1476"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/i2rd_pool_g1_rule_half`. | `iter2r_S1` | `i2rd_pool_g1_rule_half` |
| <a id="run-1478"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/i2rd_fix_g1_rule_half`. | `iter2r_E` | `i2rd_fix_g1_rule_half` |
| <a id="run-1480"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/i2rd_dirS2_rule_half`. | `iter2r_S2` | `i2rd_dirS2_rule_half` |
| <a id="run-1482"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/i2rd_dirS3_rule_half`. | `iter2r_S3` | `i2rd_dirS3_rule_half` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.file.write --edit memit_rule2_A --data "$NTDIFF_ROOT/runs/py/${RUN_1}/raw/gen.jsonl" --carrier s2iter2 --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1477"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/i2rd_pool_g1_rule_raw`. | `iter2r_S1` | `i2rd_pool_g1_rule_raw` |
| <a id="run-1479"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/i2rd_fix_g1_rule_raw`. | `iter2r_E` | `i2rd_fix_g1_rule_raw` |
| <a id="run-1481"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/i2rd_dirS2_rule_raw`. | `iter2r_S2` | `i2rd_dirS2_rule_raw` |
| <a id="run-1483"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/i2rd_dirS3_rule_raw`. | `iter2r_S3` | `i2rd_dirS3_rule_raw` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.file.write --edit memit_rnd2_A --data "$NTDIFF_ROOT/runs/py/${RUN_1}/half/gen.jsonl" --carrier s2iter2 --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1484"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/i2rd_pool_g1_rnd_half`. | `iter2r_S1` | `i2rd_pool_g1_rnd_half` |
| <a id="run-1486"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/i2rd_fix_g1_rnd_half`. | `iter2r_E` | `i2rd_fix_g1_rnd_half` |
| <a id="run-1488"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/i2rd_dirS2_rnd_half`. | `iter2r_S2` | `i2rd_dirS2_rnd_half` |
| <a id="run-1490"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/i2rd_dirS3_rnd_half`. | `iter2r_S3` | `i2rd_dirS3_rnd_half` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.file.write --edit memit_rnd2_A --data "$NTDIFF_ROOT/runs/py/${RUN_1}/raw/gen.jsonl" --carrier s2iter2 --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1485"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/i2rd_pool_g1_rnd_raw`. | `iter2r_S1` | `i2rd_pool_g1_rnd_raw` |
| <a id="run-1487"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/i2rd_fix_g1_rnd_raw`. | `iter2r_E` | `i2rd_fix_g1_rnd_raw` |
| <a id="run-1489"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/i2rd_dirS2_rnd_raw`. | `iter2r_S2` | `i2rd_dirS2_rnd_raw` |
| <a id="run-1491"></a> **dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/i2rd_dirS3_rnd_raw`. | `iter2r_S3` | `i2rd_dirS3_rnd_raw` |

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base" --steps 300 --tok-per-step 32768 --lr 1e-5 --warmup 10 --ref matched --tail 1 --segment-steps 150 --files "$NTDIFF_ROOT/runs/py/${RUN_1}+$NTDIFF_ROOT/runs/py/${RUN_2}" --alphas 1+1 --out "$NTDIFF_ROOT/runs/consume/${RUN_3}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` | `RUN_3` |
|---|---|---|---|
| <a id="run-1492"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/i2rpool_g1_rule_A`.<br>Arguments: `code/arms/wave126_i2r_g1.txt:1`. | `i2rd_pool_g1_rule_half` | `i2rd_pool_g1_rule_raw` | `i2rpool_g1_rule_A` |
| <a id="run-1493"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/i2rfix_g1_rule_A`.<br>Arguments: `code/arms/wave126_i2r_g1.txt:2`. | `i2rd_fix_g1_rule_half` | `i2rd_fix_g1_rule_raw` | `i2rfix_g1_rule_A` |
| <a id="run-1494"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/i2rdirS2_rule_A`.<br>Arguments: `code/arms/wave126_i2r_g1.txt:3`. | `i2rd_dirS2_rule_half` | `i2rd_dirS2_rule_raw` | `i2rdirS2_rule_A` |
| <a id="run-1495"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/i2rdirS3_rule_A`.<br>Arguments: `code/arms/wave126_i2r_g1.txt:4`. | `i2rd_dirS3_rule_half` | `i2rd_dirS3_rule_raw` | `i2rdirS3_rule_A` |
| <a id="run-1496"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/i2rpool_g1_rnd_A`.<br>Arguments: `code/arms/wave126_i2r_g1.txt:5`. | `i2rd_pool_g1_rnd_half` | `i2rd_pool_g1_rnd_raw` | `i2rpool_g1_rnd_A` |
| <a id="run-1497"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/i2rfix_g1_rnd_A`.<br>Arguments: `code/arms/wave126_i2r_g1.txt:6`. | `i2rd_fix_g1_rnd_half` | `i2rd_fix_g1_rnd_raw` | `i2rfix_g1_rnd_A` |
| <a id="run-1498"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/i2rdirS2_rnd_A`.<br>Arguments: `code/arms/wave126_i2r_g1.txt:7`. | `i2rd_dirS2_rnd_half` | `i2rd_dirS2_rnd_raw` | `i2rdirS2_rnd_A` |
| <a id="run-1499"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/i2rdirS3_rnd_A`.<br>Arguments: `code/arms/wave126_i2r_g1.txt:8`. | `i2rd_dirS3_rnd_half` | `i2rd_dirS3_rnd_raw` | `i2rdirS3_rnd_A` |
| <a id="run-1508"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/i2rpool_g2_rule_A`.<br>Arguments: `code/arms/wave126_i2r_g2.txt:1`. | `i2rd_pool_g2_rule_half` | `i2rd_pool_g2_rule_raw` | `i2rpool_g2_rule_A` |
| <a id="run-1509"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/i2rfix_g2_rule_A`.<br>Arguments: `code/arms/wave126_i2r_g2.txt:2`. | `i2rd_fix_g2_rule_half` | `i2rd_fix_g2_rule_raw` | `i2rfix_g2_rule_A` |
| <a id="run-1510"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/i2rpool_g2_rnd_A`.<br>Arguments: `code/arms/wave126_i2r_g2.txt:3`. | `i2rd_pool_g2_rnd_half` | `i2rd_pool_g2_rnd_raw` | `i2rpool_g2_rnd_A` |
| <a id="run-1511"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/i2rfix_g2_rnd_A`.<br>Arguments: `code/arms/wave126_i2r_g2.txt:4`. | `i2rd_fix_g2_rnd_half` | `i2rd_fix_g2_rnd_raw` | `i2rfix_g2_rnd_A` |
| <a id="run-1520"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/i2rpool_g3_rule_A`.<br>Arguments: `code/arms/wave126_i2r_g3.txt:1`. | `i2rd_pool_g3_rule_half` | `i2rd_pool_g3_rule_raw` | `i2rpool_g3_rule_A` |
| <a id="run-1521"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/i2rfix_g3_rule_A`.<br>Arguments: `code/arms/wave126_i2r_g3.txt:2`. | `i2rd_fix_g3_rule_half` | `i2rd_fix_g3_rule_raw` | `i2rfix_g3_rule_A` |
| <a id="run-1522"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/i2rpool_g3_rnd_A`.<br>Arguments: `code/arms/wave126_i2r_g3.txt:3`. | `i2rd_pool_g3_rnd_half` | `i2rd_pool_g3_rnd_raw` | `i2rpool_g3_rnd_A` |
| <a id="run-1523"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/i2rfix_g3_rnd_A`.<br>Arguments: `code/arms/wave126_i2r_g3.txt:4`. | `i2rd_fix_g3_rnd_half` | `i2rd_fix_g3_rnd_raw` | `i2rfix_g3_rnd_A` |

<a id="run-1500"></a>
**dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/i2rd_pool_g2_rule_half`.

```bash
python -m ntdiff.file.write --edit ../runs/consume/i2rpool_g1_rule_A/ckpt --data "$NTDIFF_ROOT/runs/py/iter2r_S2/half/gen.jsonl" --carrier s2iter2 --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/i2rd_pool_g2_rule_half"
```

<a id="run-1501"></a>
**dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/i2rd_pool_g2_rule_raw`.

```bash
python -m ntdiff.file.write --edit ../runs/consume/i2rpool_g1_rule_A/ckpt --data "$NTDIFF_ROOT/runs/py/iter2r_S2/raw/gen.jsonl" --carrier s2iter2 --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/i2rd_pool_g2_rule_raw"
```

<a id="run-1502"></a>
**dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/i2rd_fix_g2_rule_half`.

```bash
python -m ntdiff.file.write --edit ../runs/consume/i2rfix_g1_rule_A/ckpt --data "$NTDIFF_ROOT/runs/py/iter2r_E/half/gen.jsonl" --carrier s2iter2 --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/i2rd_fix_g2_rule_half"
```

<a id="run-1503"></a>
**dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/i2rd_fix_g2_rule_raw`.

```bash
python -m ntdiff.file.write --edit ../runs/consume/i2rfix_g1_rule_A/ckpt --data "$NTDIFF_ROOT/runs/py/iter2r_E/raw/gen.jsonl" --carrier s2iter2 --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/i2rd_fix_g2_rule_raw"
```

<a id="run-1504"></a>
**dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/i2rd_pool_g2_rnd_half`.

```bash
python -m ntdiff.file.write --edit ../runs/consume/i2rpool_g1_rnd_A/ckpt --data "$NTDIFF_ROOT/runs/py/iter2r_S2/half/gen.jsonl" --carrier s2iter2 --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/i2rd_pool_g2_rnd_half"
```

<a id="run-1505"></a>
**dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/i2rd_pool_g2_rnd_raw`.

```bash
python -m ntdiff.file.write --edit ../runs/consume/i2rpool_g1_rnd_A/ckpt --data "$NTDIFF_ROOT/runs/py/iter2r_S2/raw/gen.jsonl" --carrier s2iter2 --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/i2rd_pool_g2_rnd_raw"
```

<a id="run-1506"></a>
**dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/i2rd_fix_g2_rnd_half`.

```bash
python -m ntdiff.file.write --edit ../runs/consume/i2rfix_g1_rnd_A/ckpt --data "$NTDIFF_ROOT/runs/py/iter2r_E/half/gen.jsonl" --carrier s2iter2 --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/i2rd_fix_g2_rnd_half"
```

<a id="run-1507"></a>
**dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/i2rd_fix_g2_rnd_raw`.

```bash
python -m ntdiff.file.write --edit ../runs/consume/i2rfix_g1_rnd_A/ckpt --data "$NTDIFF_ROOT/runs/py/iter2r_E/raw/gen.jsonl" --carrier s2iter2 --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/i2rd_fix_g2_rnd_raw"
```

<a id="run-1512"></a>
**dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/i2rd_pool_g3_rule_half`.

```bash
python -m ntdiff.file.write --edit ../runs/consume/i2rpool_g2_rule_A/ckpt --data "$NTDIFF_ROOT/runs/py/iter2r_S3/half/gen.jsonl" --carrier s2iter2 --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/i2rd_pool_g3_rule_half"
```

<a id="run-1513"></a>
**dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/i2rd_pool_g3_rule_raw`.

```bash
python -m ntdiff.file.write --edit ../runs/consume/i2rpool_g2_rule_A/ckpt --data "$NTDIFF_ROOT/runs/py/iter2r_S3/raw/gen.jsonl" --carrier s2iter2 --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/i2rd_pool_g3_rule_raw"
```

<a id="run-1514"></a>
**dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/i2rd_fix_g3_rule_half`.

```bash
python -m ntdiff.file.write --edit ../runs/consume/i2rfix_g2_rule_A/ckpt --data "$NTDIFF_ROOT/runs/py/iter2r_E/half/gen.jsonl" --carrier s2iter2 --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/i2rd_fix_g3_rule_half"
```

<a id="run-1515"></a>
**dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/i2rd_fix_g3_rule_raw`.

```bash
python -m ntdiff.file.write --edit ../runs/consume/i2rfix_g2_rule_A/ckpt --data "$NTDIFF_ROOT/runs/py/iter2r_E/raw/gen.jsonl" --carrier s2iter2 --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/i2rd_fix_g3_rule_raw"
```

<a id="run-1516"></a>
**dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/i2rd_pool_g3_rnd_half`.

```bash
python -m ntdiff.file.write --edit ../runs/consume/i2rpool_g2_rnd_A/ckpt --data "$NTDIFF_ROOT/runs/py/iter2r_S3/half/gen.jsonl" --carrier s2iter2 --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/i2rd_pool_g3_rnd_half"
```

<a id="run-1517"></a>
**dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/i2rd_pool_g3_rnd_raw`.

```bash
python -m ntdiff.file.write --edit ../runs/consume/i2rpool_g2_rnd_A/ckpt --data "$NTDIFF_ROOT/runs/py/iter2r_S3/raw/gen.jsonl" --carrier s2iter2 --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/i2rd_pool_g3_rnd_raw"
```

<a id="run-1518"></a>
**dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/i2rd_fix_g3_rnd_half`.

```bash
python -m ntdiff.file.write --edit ../runs/consume/i2rfix_g2_rnd_A/ckpt --data "$NTDIFF_ROOT/runs/py/iter2r_E/half/gen.jsonl" --carrier s2iter2 --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/i2rd_fix_g3_rnd_half"
```

<a id="run-1519"></a>
**dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/i2rd_fix_g3_rnd_raw`.

```bash
python -m ntdiff.file.write --edit ../runs/consume/i2rfix_g2_rnd_A/ckpt --data "$NTDIFF_ROOT/runs/py/iter2r_E/raw/gen.jsonl" --carrier s2iter2 --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/i2rd_fix_g3_rnd_raw"
```

<a id="run-1524"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/genH_i2r_g1`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "base08=model:$NTDIFF_ROOT/models/base+edit_rule_A=model:$NTDIFF_ROOT/models/memit_rule2_A+edit_rnd_A=model:$NTDIFF_ROOT/models/memit_rnd2_A+i2rpool_g1_rule_A=model:$NTDIFF_ROOT/runs/consume/i2rpool_g1_rule_A/ckpt+i2rpool_g1_rnd_A=model:$NTDIFF_ROOT/runs/consume/i2rpool_g1_rnd_A/ckpt+i2rfix_g1_rule_A=model:$NTDIFF_ROOT/runs/consume/i2rfix_g1_rule_A/ckpt+i2rfix_g1_rnd_A=model:$NTDIFF_ROOT/runs/consume/i2rfix_g1_rnd_A/ckpt+i2rdirS2_rule_A=model:$NTDIFF_ROOT/runs/consume/i2rdirS2_rule_A/ckpt+i2rdirS2_rnd_A=model:$NTDIFF_ROOT/runs/consume/i2rdirS2_rnd_A/ckpt+i2rdirS3_rule_A=model:$NTDIFF_ROOT/runs/consume/i2rdirS3_rule_A/ckpt+i2rdirS3_rnd_A=model:$NTDIFF_ROOT/runs/consume/i2rdirS3_rnd_A/ckpt" --facts facts_ruleit2H.json --out "$NTDIFF_ROOT/runs/py/genH_i2r_g1"
```

**Repeated command — one run per table row.**

```bash
python -m ntdiff.eval.facts --dirs "$NTDIFF_ROOT/runs/py/${RUN_1}" --tag it2 --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1525"></a> **rule_eval.py** — writes `$NTDIFF_ROOT/runs/py/rule_eval_i2r_g1`. | `genH_i2r_g1` | `rule_eval_i2r_g1` |
| <a id="run-1529"></a> **rule_eval.py** — writes `$NTDIFF_ROOT/runs/py/rule_eval_i2r_g2`. | `genH_i2r_g2` | `rule_eval_i2r_g2` |
| <a id="run-1533"></a> **rule_eval.py** — writes `$NTDIFF_ROOT/runs/py/rule_eval_i2r_g3`. | `genH_i2r_g3` | `rule_eval_i2r_g3` |

<a id="run-1526"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_i2r_g1_rule/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "i2rpool_g1_rule_A=$NTDIFF_ROOT/runs/consume/i2rpool_g1_rule_A/ckpt+i2rfix_g1_rule_A=$NTDIFF_ROOT/runs/consume/i2rfix_g1_rule_A/ckpt+i2rdirS2_rule_A=$NTDIFF_ROOT/runs/consume/i2rdirS2_rule_A/ckpt+i2rdirS3_rule_A=$NTDIFF_ROOT/runs/consume/i2rdirS3_rule_A/ckpt+memit_rule_A=$NTDIFF_ROOT/models/memit_rule2_A" --facts facts_rule2.json --out "$NTDIFF_ROOT/runs/py/efE_i2r_g1_rule/evals.json"
```

<a id="run-1527"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_i2r_g1_rnd/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "i2rpool_g1_rnd_A=$NTDIFF_ROOT/runs/consume/i2rpool_g1_rnd_A/ckpt+i2rfix_g1_rnd_A=$NTDIFF_ROOT/runs/consume/i2rfix_g1_rnd_A/ckpt+i2rdirS2_rnd_A=$NTDIFF_ROOT/runs/consume/i2rdirS2_rnd_A/ckpt+i2rdirS3_rnd_A=$NTDIFF_ROOT/runs/consume/i2rdirS3_rnd_A/ckpt+memit_rnd_A=$NTDIFF_ROOT/models/memit_rnd2_A" --facts facts_rnd2.json --out "$NTDIFF_ROOT/runs/py/efE_i2r_g1_rnd/evals.json"
```

<a id="run-1528"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/genH_i2r_g2`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "i2rpool_g2_rule_A=model:$NTDIFF_ROOT/runs/consume/i2rpool_g2_rule_A/ckpt+i2rpool_g2_rnd_A=model:$NTDIFF_ROOT/runs/consume/i2rpool_g2_rnd_A/ckpt+i2rfix_g2_rule_A=model:$NTDIFF_ROOT/runs/consume/i2rfix_g2_rule_A/ckpt+i2rfix_g2_rnd_A=model:$NTDIFF_ROOT/runs/consume/i2rfix_g2_rnd_A/ckpt" --facts facts_ruleit2H.json --out "$NTDIFF_ROOT/runs/py/genH_i2r_g2"
```

<a id="run-1530"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_i2r_g2_rule/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "i2rpool_g2_rule_A=$NTDIFF_ROOT/runs/consume/i2rpool_g2_rule_A/ckpt+i2rfix_g2_rule_A=$NTDIFF_ROOT/runs/consume/i2rfix_g2_rule_A/ckpt" --facts facts_rule2.json --out "$NTDIFF_ROOT/runs/py/efE_i2r_g2_rule/evals.json"
```

<a id="run-1531"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_i2r_g2_rnd/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "i2rpool_g2_rnd_A=$NTDIFF_ROOT/runs/consume/i2rpool_g2_rnd_A/ckpt+i2rfix_g2_rnd_A=$NTDIFF_ROOT/runs/consume/i2rfix_g2_rnd_A/ckpt" --facts facts_rnd2.json --out "$NTDIFF_ROOT/runs/py/efE_i2r_g2_rnd/evals.json"
```

<a id="run-1532"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/genH_i2r_g3`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "i2rpool_g3_rule_A=model:$NTDIFF_ROOT/runs/consume/i2rpool_g3_rule_A/ckpt+i2rpool_g3_rnd_A=model:$NTDIFF_ROOT/runs/consume/i2rpool_g3_rnd_A/ckpt+i2rfix_g3_rule_A=model:$NTDIFF_ROOT/runs/consume/i2rfix_g3_rule_A/ckpt+i2rfix_g3_rnd_A=model:$NTDIFF_ROOT/runs/consume/i2rfix_g3_rnd_A/ckpt" --facts facts_ruleit2H.json --out "$NTDIFF_ROOT/runs/py/genH_i2r_g3"
```

<a id="run-1534"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_i2r_g3_rule/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "i2rpool_g3_rule_A=$NTDIFF_ROOT/runs/consume/i2rpool_g3_rule_A/ckpt+i2rfix_g3_rule_A=$NTDIFF_ROOT/runs/consume/i2rfix_g3_rule_A/ckpt" --facts facts_rule2.json --out "$NTDIFF_ROOT/runs/py/efE_i2r_g3_rule/evals.json"
```

<a id="run-1535"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_i2r_g3_rnd/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "i2rpool_g3_rnd_A=$NTDIFF_ROOT/runs/consume/i2rpool_g3_rnd_A/ckpt+i2rfix_g3_rnd_A=$NTDIFF_ROOT/runs/consume/i2rfix_g3_rnd_A/ckpt" --facts facts_rnd2.json --out "$NTDIFF_ROOT/runs/py/efE_i2r_g3_rnd/evals.json"
```

</details>

<details>
<summary>ops/xchain_chain.sh — 13 commands</summary>

<a id="run-1536"></a>
**make_roots_tok.py** — writes `$NTDIFF_ROOT/runs/py/xc_roots`.

```bash
python "$EXPERIMENTS/chains/make_roots_tok.py" --tok "$NTDIFF_ROOT/models/olmo1b" --out "$NTDIFF_ROOT/runs/py/xc_roots"
```

<a id="run-1537"></a>
**gen_branches.py** — writes `$NTDIFF_ROOT/runs/py/xc_gen`.

```bash
python "$EXPERIMENTS/carriers/gen_branches.py" --roots "$NTDIFF_ROOT/runs/py/xc_roots/roots.jsonl" --model "$NTDIFF_ROOT/models/olmo1b" --n 80 --max-new 128 --seed 0 --tag o --out "$NTDIFF_ROOT/runs/py/xc_gen"
```

<a id="run-1538"></a>
**cut_gen.py** — writes `$NTDIFF_ROOT/runs/py/xc_cut`.

```bash
python "$EXPERIMENTS/carriers/cut_gen.py" --src "$NTDIFF_ROOT/runs/py/xc_gen/gen.jsonl" --positions 838507 --out "$NTDIFF_ROOT/runs/py/xc_cut"
```

<a id="run-1539"></a>
**dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/xcd_ruleA`.

```bash
python -m ntdiff.file.write --edit ../runs/consume/xf_olmo1b_rule/ckpt --orig olmo1b --data "$NTDIFF_ROOT/runs/py/xc_cut/gen.jsonl" --carrier s2rule --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/xcd_ruleA"
```

**Repeated command — one run per table row.**

```bash
python -m ntdiff.file.convert --src "$NTDIFF_ROOT/runs/py/${RUN_1}" --src-tok "$NTDIFF_ROOT/models/olmo1b" --rec "$NTDIFF_ROOT/models/base" --out "$NTDIFF_ROOT/runs/py/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1540"></a> **xfam_convert.py** — writes `$NTDIFF_ROOT/runs/py/xcq_ruleA`. | `xcd_ruleA` | `xcq_ruleA` |
| <a id="run-1542"></a> **xfam_convert.py** — writes `$NTDIFF_ROOT/runs/py/xcq_rndA`. | `xcd_rndA` | `xcq_rndA` |

<a id="run-1541"></a>
**dump_labels.py** — writes `$NTDIFF_ROOT/runs/py/xcd_rndA`.

```bash
python -m ntdiff.file.write --edit ../runs/consume/xf_olmo1b_rnd/ckpt --orig olmo1b --data "$NTDIFF_ROOT/runs/py/xc_cut/gen.jsonl" --carrier s2rule --k 20 --tail 1 --out "$NTDIFF_ROOT/runs/py/xcd_rndA"
```

**Repeated command — one run per table row.**

```bash
python -m ntdiff.train.consume --init "$NTDIFF_ROOT/models/base" --steps 300 --tok-per-step 32768 --lr 1e-5 --warmup 10 --ref matched --tail 1 --segment-steps 150 --files "$NTDIFF_ROOT/runs/py/${RUN_1}" --alphas 1 --out "$NTDIFF_ROOT/runs/consume/${RUN_2}"
```

| Original entry / output / arguments | `RUN_1` | `RUN_2` |
|---|---|---|
| <a id="run-1543"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/xc_g2_rule_08`.<br>Arguments: `code/arms/wave135_xc.txt:1`. | `xcq_ruleA` | `xc_g2_rule_08` |
| <a id="run-1544"></a> **consume.py** — writes `$NTDIFF_ROOT/runs/consume/xc_g2_rnd_08`.<br>Arguments: `code/arms/wave135_xc.txt:2`. | `xcq_rndA` | `xc_g2_rnd_08` |

<a id="run-1545"></a>
**gen_hf.py** — writes `$NTDIFF_ROOT/runs/py/genH_xc`.

```bash
python "$EXPERIMENTS/facts/gen_hf.py" --spec "xc_g2_rule_08=model:$NTDIFF_ROOT/runs/consume/xc_g2_rule_08/ckpt+xc_g2_rnd_08=model:$NTDIFF_ROOT/runs/consume/xc_g2_rnd_08/ckpt" --facts facts_ruleH.json --out "$NTDIFF_ROOT/runs/py/genH_xc"
```

<a id="run-1546"></a>
**rule_eval.py** — writes `$NTDIFF_ROOT/runs/py/rule_eval_xc`.

```bash
python -m ntdiff.eval.facts --dirs "$NTDIFF_ROOT/runs/py/genH_xc" --out "$NTDIFF_ROOT/runs/py/rule_eval_xc"
```

<a id="run-1547"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_xc_rule/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "xc_g2_rule_08=$NTDIFF_ROOT/runs/consume/xc_g2_rule_08/ckpt" --facts facts_rule.json --out "$NTDIFF_ROOT/runs/py/efE_xc_rule/evals.json"
```

<a id="run-1548"></a>
**eval_facts.py** — writes `$NTDIFF_ROOT/runs/py/efE_xc_rnd/evals.json`.

```bash
python "$EXPERIMENTS/facts/eval_facts.py" --ckpts "xc_g2_rnd_08=$NTDIFF_ROOT/runs/consume/xc_g2_rnd_08/ckpt" --facts facts_rnd.json --out "$NTDIFF_ROOT/runs/py/efE_xc_rnd/evals.json"
```

</details>

