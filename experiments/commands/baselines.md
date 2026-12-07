<a id="baselines"></a>
# Decoding-time rivals

How the loop file behaves, and Related work: Proxy-Tuning and NoWait. Waves: C18/C19, C48, C64–C64e. Notebook lines (internal identifiers): 2820–2830, 6184–6380, 7051–7113. GPU; Proxy route keeps recipient and both source models live; NoWait construction needs tokenizers.

[Study index and environment](../README.md)

Each entry names its original job; an `arms` line names the exact argument file and line when applicable. Job provenance names are paths relative to the private research trial, retained as identifiers; they are not dependencies on that private checkout. Commands below refer only to the public code and the local artifact layout. Outputs shown are the run's output root or principal result; additional side effects such as fact lists and model directories are listed in the module docstrings.

For grouped commands, substitute each `${RUN_n}` / `${SEED_n}` with the literal value in one table row before running. Each row is one original command; outputs and arms provenance remain beside it. Other shell variables retain their usual meaning. Commands with other argument differences stay separate.

<details>
<summary>ops/v7ag_cluster.sh — 24 commands</summary>

<a id="run-83"></a>
**online_math.py** — writes `$NTDIFF_ROOT/runs/online/on9b/s*/scores.json (merge after all shards)`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python "$EXPERIMENTS/baselines/online_math.py" --init "$NTDIFF_ROOT/models/base9b" --pat "$NTDIFF_ROOT/models/p50c" --ref "$NTDIFF_ROOT/models/base" --set math500 --mode dense --k 20 --max-tokens 32768 --samples 0 --bs 32 --prompt orig --thinking 1 --check-padding 0 --presence-penalty 1.5 --split 1 --out "$NTDIFF_ROOT/runs/online/on9b/s${shard}of192" --shard "${shard}/192"
done
```

<a id="run-84"></a>
**online_math.py** — writes `$NTDIFF_ROOT/runs/online/on9b/s*/scores.json (merge after all shards)`.

```bash
for shard in 8 9 10 11 12 13 14 15; do
  python "$EXPERIMENTS/baselines/online_math.py" --init "$NTDIFF_ROOT/models/base9b" --pat "$NTDIFF_ROOT/models/p50c" --ref "$NTDIFF_ROOT/models/base" --set math500 --mode dense --k 20 --max-tokens 32768 --samples 0 --bs 32 --prompt orig --thinking 1 --check-padding 0 --presence-penalty 1.5 --split 1 --out "$NTDIFF_ROOT/runs/online/on9b/s${shard}of192" --shard "${shard}/192"
done
```

<a id="run-85"></a>
**online_math.py** — writes `$NTDIFF_ROOT/runs/online/on9b/s*/scores.json (merge after all shards)`.

```bash
for shard in 16 17 18 19 20 21 22 23; do
  python "$EXPERIMENTS/baselines/online_math.py" --init "$NTDIFF_ROOT/models/base9b" --pat "$NTDIFF_ROOT/models/p50c" --ref "$NTDIFF_ROOT/models/base" --set math500 --mode dense --k 20 --max-tokens 32768 --samples 0 --bs 32 --prompt orig --thinking 1 --check-padding 0 --presence-penalty 1.5 --split 1 --out "$NTDIFF_ROOT/runs/online/on9b/s${shard}of192" --shard "${shard}/192"
done
```

<a id="run-86"></a>
**online_math.py** — writes `$NTDIFF_ROOT/runs/online/on9b/s*/scores.json (merge after all shards)`.

```bash
for shard in 24 25 26 27 28 29 30 31; do
  python "$EXPERIMENTS/baselines/online_math.py" --init "$NTDIFF_ROOT/models/base9b" --pat "$NTDIFF_ROOT/models/p50c" --ref "$NTDIFF_ROOT/models/base" --set math500 --mode dense --k 20 --max-tokens 32768 --samples 0 --bs 32 --prompt orig --thinking 1 --check-padding 0 --presence-penalty 1.5 --split 1 --out "$NTDIFF_ROOT/runs/online/on9b/s${shard}of192" --shard "${shard}/192"
done
```

<a id="run-87"></a>
**online_math.py** — writes `$NTDIFF_ROOT/runs/online/on9b/s*/scores.json (merge after all shards)`.

```bash
for shard in 32 33 34 35 36 37 38 39; do
  python "$EXPERIMENTS/baselines/online_math.py" --init "$NTDIFF_ROOT/models/base9b" --pat "$NTDIFF_ROOT/models/p50c" --ref "$NTDIFF_ROOT/models/base" --set math500 --mode dense --k 20 --max-tokens 32768 --samples 0 --bs 32 --prompt orig --thinking 1 --check-padding 0 --presence-penalty 1.5 --split 1 --out "$NTDIFF_ROOT/runs/online/on9b/s${shard}of192" --shard "${shard}/192"
done
```

<a id="run-88"></a>
**online_math.py** — writes `$NTDIFF_ROOT/runs/online/on9b/s*/scores.json (merge after all shards)`.

```bash
for shard in 40 41 42 43 44 45 46 47; do
  python "$EXPERIMENTS/baselines/online_math.py" --init "$NTDIFF_ROOT/models/base9b" --pat "$NTDIFF_ROOT/models/p50c" --ref "$NTDIFF_ROOT/models/base" --set math500 --mode dense --k 20 --max-tokens 32768 --samples 0 --bs 32 --prompt orig --thinking 1 --check-padding 0 --presence-penalty 1.5 --split 1 --out "$NTDIFF_ROOT/runs/online/on9b/s${shard}of192" --shard "${shard}/192"
done
```

<a id="run-89"></a>
**online_math.py** — writes `$NTDIFF_ROOT/runs/online/on9b/s*/scores.json (merge after all shards)`.

```bash
for shard in 48 49 50 51 52 53 54 55; do
  python "$EXPERIMENTS/baselines/online_math.py" --init "$NTDIFF_ROOT/models/base9b" --pat "$NTDIFF_ROOT/models/p50c" --ref "$NTDIFF_ROOT/models/base" --set math500 --mode dense --k 20 --max-tokens 32768 --samples 0 --bs 32 --prompt orig --thinking 1 --check-padding 0 --presence-penalty 1.5 --split 1 --out "$NTDIFF_ROOT/runs/online/on9b/s${shard}of192" --shard "${shard}/192"
done
```

<a id="run-90"></a>
**online_math.py** — writes `$NTDIFF_ROOT/runs/online/on9b/s*/scores.json (merge after all shards)`.

```bash
for shard in 56 57 58 59 60 61 62 63; do
  python "$EXPERIMENTS/baselines/online_math.py" --init "$NTDIFF_ROOT/models/base9b" --pat "$NTDIFF_ROOT/models/p50c" --ref "$NTDIFF_ROOT/models/base" --set math500 --mode dense --k 20 --max-tokens 32768 --samples 0 --bs 32 --prompt orig --thinking 1 --check-padding 0 --presence-penalty 1.5 --split 1 --out "$NTDIFF_ROOT/runs/online/on9b/s${shard}of192" --shard "${shard}/192"
done
```

<a id="run-91"></a>
**online_math.py** — writes `$NTDIFF_ROOT/runs/online/on9b/s*/scores.json (merge after all shards)`.

```bash
for shard in 64 65 66 67 68 69 70 71; do
  python "$EXPERIMENTS/baselines/online_math.py" --init "$NTDIFF_ROOT/models/base9b" --pat "$NTDIFF_ROOT/models/p50c" --ref "$NTDIFF_ROOT/models/base" --set math500 --mode dense --k 20 --max-tokens 32768 --samples 0 --bs 32 --prompt orig --thinking 1 --check-padding 0 --presence-penalty 1.5 --split 1 --out "$NTDIFF_ROOT/runs/online/on9b/s${shard}of192" --shard "${shard}/192"
done
```

<a id="run-92"></a>
**online_math.py** — writes `$NTDIFF_ROOT/runs/online/on9b/s*/scores.json (merge after all shards)`.

```bash
for shard in 72 73 74 75 76 77 78 79; do
  python "$EXPERIMENTS/baselines/online_math.py" --init "$NTDIFF_ROOT/models/base9b" --pat "$NTDIFF_ROOT/models/p50c" --ref "$NTDIFF_ROOT/models/base" --set math500 --mode dense --k 20 --max-tokens 32768 --samples 0 --bs 32 --prompt orig --thinking 1 --check-padding 0 --presence-penalty 1.5 --split 1 --out "$NTDIFF_ROOT/runs/online/on9b/s${shard}of192" --shard "${shard}/192"
done
```

<a id="run-93"></a>
**online_math.py** — writes `$NTDIFF_ROOT/runs/online/on9b/s*/scores.json (merge after all shards)`.

```bash
for shard in 80 81 82 83 84 85 86 87; do
  python "$EXPERIMENTS/baselines/online_math.py" --init "$NTDIFF_ROOT/models/base9b" --pat "$NTDIFF_ROOT/models/p50c" --ref "$NTDIFF_ROOT/models/base" --set math500 --mode dense --k 20 --max-tokens 32768 --samples 0 --bs 32 --prompt orig --thinking 1 --check-padding 0 --presence-penalty 1.5 --split 1 --out "$NTDIFF_ROOT/runs/online/on9b/s${shard}of192" --shard "${shard}/192"
done
```

<a id="run-94"></a>
**online_math.py** — writes `$NTDIFF_ROOT/runs/online/on9b/s*/scores.json (merge after all shards)`.

```bash
for shard in 88 89 90 91 92 93 94 95; do
  python "$EXPERIMENTS/baselines/online_math.py" --init "$NTDIFF_ROOT/models/base9b" --pat "$NTDIFF_ROOT/models/p50c" --ref "$NTDIFF_ROOT/models/base" --set math500 --mode dense --k 20 --max-tokens 32768 --samples 0 --bs 32 --prompt orig --thinking 1 --check-padding 0 --presence-penalty 1.5 --split 1 --out "$NTDIFF_ROOT/runs/online/on9b/s${shard}of192" --shard "${shard}/192"
done
```

<a id="run-95"></a>
**online_math.py** — writes `$NTDIFF_ROOT/runs/online/on9b/s*/scores.json (merge after all shards)`.

```bash
for shard in 96 97 98 99 100 101 102 103; do
  python "$EXPERIMENTS/baselines/online_math.py" --init "$NTDIFF_ROOT/models/base9b" --pat "$NTDIFF_ROOT/models/p50c" --ref "$NTDIFF_ROOT/models/base" --set math500 --mode dense --k 20 --max-tokens 32768 --samples 0 --bs 32 --prompt orig --thinking 1 --check-padding 0 --presence-penalty 1.5 --split 1 --out "$NTDIFF_ROOT/runs/online/on9b/s${shard}of192" --shard "${shard}/192"
done
```

<a id="run-96"></a>
**online_math.py** — writes `$NTDIFF_ROOT/runs/online/on9b/s*/scores.json (merge after all shards)`.

```bash
for shard in 104 105 106 107 108 109 110 111; do
  python "$EXPERIMENTS/baselines/online_math.py" --init "$NTDIFF_ROOT/models/base9b" --pat "$NTDIFF_ROOT/models/p50c" --ref "$NTDIFF_ROOT/models/base" --set math500 --mode dense --k 20 --max-tokens 32768 --samples 0 --bs 32 --prompt orig --thinking 1 --check-padding 0 --presence-penalty 1.5 --split 1 --out "$NTDIFF_ROOT/runs/online/on9b/s${shard}of192" --shard "${shard}/192"
done
```

<a id="run-97"></a>
**online_math.py** — writes `$NTDIFF_ROOT/runs/online/on9b/s*/scores.json (merge after all shards)`.

```bash
for shard in 112 113 114 115 116 117 118 119; do
  python "$EXPERIMENTS/baselines/online_math.py" --init "$NTDIFF_ROOT/models/base9b" --pat "$NTDIFF_ROOT/models/p50c" --ref "$NTDIFF_ROOT/models/base" --set math500 --mode dense --k 20 --max-tokens 32768 --samples 0 --bs 32 --prompt orig --thinking 1 --check-padding 0 --presence-penalty 1.5 --split 1 --out "$NTDIFF_ROOT/runs/online/on9b/s${shard}of192" --shard "${shard}/192"
done
```

<a id="run-98"></a>
**online_math.py** — writes `$NTDIFF_ROOT/runs/online/on9b/s*/scores.json (merge after all shards)`.

```bash
for shard in 120 121 122 123 124 125 126 127; do
  python "$EXPERIMENTS/baselines/online_math.py" --init "$NTDIFF_ROOT/models/base9b" --pat "$NTDIFF_ROOT/models/p50c" --ref "$NTDIFF_ROOT/models/base" --set math500 --mode dense --k 20 --max-tokens 32768 --samples 0 --bs 32 --prompt orig --thinking 1 --check-padding 0 --presence-penalty 1.5 --split 1 --out "$NTDIFF_ROOT/runs/online/on9b/s${shard}of192" --shard "${shard}/192"
done
```

<a id="run-99"></a>
**online_math.py** — writes `$NTDIFF_ROOT/runs/online/on9b/s*/scores.json (merge after all shards)`.

```bash
for shard in 128 129 130 131 132 133 134 135; do
  python "$EXPERIMENTS/baselines/online_math.py" --init "$NTDIFF_ROOT/models/base9b" --pat "$NTDIFF_ROOT/models/p50c" --ref "$NTDIFF_ROOT/models/base" --set math500 --mode dense --k 20 --max-tokens 32768 --samples 0 --bs 32 --prompt orig --thinking 1 --check-padding 0 --presence-penalty 1.5 --split 1 --out "$NTDIFF_ROOT/runs/online/on9b/s${shard}of192" --shard "${shard}/192"
done
```

<a id="run-100"></a>
**online_math.py** — writes `$NTDIFF_ROOT/runs/online/on9b/s*/scores.json (merge after all shards)`.

```bash
for shard in 136 137 138 139 140 141 142 143; do
  python "$EXPERIMENTS/baselines/online_math.py" --init "$NTDIFF_ROOT/models/base9b" --pat "$NTDIFF_ROOT/models/p50c" --ref "$NTDIFF_ROOT/models/base" --set math500 --mode dense --k 20 --max-tokens 32768 --samples 0 --bs 32 --prompt orig --thinking 1 --check-padding 0 --presence-penalty 1.5 --split 1 --out "$NTDIFF_ROOT/runs/online/on9b/s${shard}of192" --shard "${shard}/192"
done
```

<a id="run-101"></a>
**online_math.py** — writes `$NTDIFF_ROOT/runs/online/on9b/s*/scores.json (merge after all shards)`.

```bash
for shard in 144 145 146 147 148 149 150 151; do
  python "$EXPERIMENTS/baselines/online_math.py" --init "$NTDIFF_ROOT/models/base9b" --pat "$NTDIFF_ROOT/models/p50c" --ref "$NTDIFF_ROOT/models/base" --set math500 --mode dense --k 20 --max-tokens 32768 --samples 0 --bs 32 --prompt orig --thinking 1 --check-padding 0 --presence-penalty 1.5 --split 1 --out "$NTDIFF_ROOT/runs/online/on9b/s${shard}of192" --shard "${shard}/192"
done
```

<a id="run-102"></a>
**online_math.py** — writes `$NTDIFF_ROOT/runs/online/on9b/s*/scores.json (merge after all shards)`.

```bash
for shard in 152 153 154 155 156 157 158 159; do
  python "$EXPERIMENTS/baselines/online_math.py" --init "$NTDIFF_ROOT/models/base9b" --pat "$NTDIFF_ROOT/models/p50c" --ref "$NTDIFF_ROOT/models/base" --set math500 --mode dense --k 20 --max-tokens 32768 --samples 0 --bs 32 --prompt orig --thinking 1 --check-padding 0 --presence-penalty 1.5 --split 1 --out "$NTDIFF_ROOT/runs/online/on9b/s${shard}of192" --shard "${shard}/192"
done
```

<a id="run-103"></a>
**online_math.py** — writes `$NTDIFF_ROOT/runs/online/on9b/s*/scores.json (merge after all shards)`.

```bash
for shard in 160 161 162 163 164 165 166 167; do
  python "$EXPERIMENTS/baselines/online_math.py" --init "$NTDIFF_ROOT/models/base9b" --pat "$NTDIFF_ROOT/models/p50c" --ref "$NTDIFF_ROOT/models/base" --set math500 --mode dense --k 20 --max-tokens 32768 --samples 0 --bs 32 --prompt orig --thinking 1 --check-padding 0 --presence-penalty 1.5 --split 1 --out "$NTDIFF_ROOT/runs/online/on9b/s${shard}of192" --shard "${shard}/192"
done
```

<a id="run-104"></a>
**online_math.py** — writes `$NTDIFF_ROOT/runs/online/on9b/s*/scores.json (merge after all shards)`.

```bash
for shard in 168 169 170 171 172 173 174 175; do
  python "$EXPERIMENTS/baselines/online_math.py" --init "$NTDIFF_ROOT/models/base9b" --pat "$NTDIFF_ROOT/models/p50c" --ref "$NTDIFF_ROOT/models/base" --set math500 --mode dense --k 20 --max-tokens 32768 --samples 0 --bs 32 --prompt orig --thinking 1 --check-padding 0 --presence-penalty 1.5 --split 1 --out "$NTDIFF_ROOT/runs/online/on9b/s${shard}of192" --shard "${shard}/192"
done
```

<a id="run-105"></a>
**online_math.py** — writes `$NTDIFF_ROOT/runs/online/on9b/s*/scores.json (merge after all shards)`.

```bash
for shard in 176 177 178 179 180 181 182 183; do
  python "$EXPERIMENTS/baselines/online_math.py" --init "$NTDIFF_ROOT/models/base9b" --pat "$NTDIFF_ROOT/models/p50c" --ref "$NTDIFF_ROOT/models/base" --set math500 --mode dense --k 20 --max-tokens 32768 --samples 0 --bs 32 --prompt orig --thinking 1 --check-padding 0 --presence-penalty 1.5 --split 1 --out "$NTDIFF_ROOT/runs/online/on9b/s${shard}of192" --shard "${shard}/192"
done
```

<a id="run-106"></a>
**online_math.py** — writes `$NTDIFF_ROOT/runs/online/on9b/s*/scores.json (merge after all shards)`.

```bash
for shard in 184 185 186 187 188 189 190 191; do
  python "$EXPERIMENTS/baselines/online_math.py" --init "$NTDIFF_ROOT/models/base9b" --pat "$NTDIFF_ROOT/models/p50c" --ref "$NTDIFF_ROOT/models/base" --set math500 --mode dense --k 20 --max-tokens 32768 --samples 0 --bs 32 --prompt orig --thinking 1 --check-padding 0 --presence-penalty 1.5 --split 1 --out "$NTDIFF_ROOT/runs/online/on9b/s${shard}of192" --shard "${shard}/192"
done
```

</details>

<details>
<summary>ops/v7cb_cluster.sh — 10 commands</summary>

<a id="run-274"></a>
**make_nowait_bias.py** — writes `$NTDIFF_ROOT/runs/py/nowait`.

```bash
python "$EXPERIMENTS/baselines/make_nowait_bias.py" --tok "$NTDIFF_ROOT/models/base+$NTDIFF_ROOT/models/base2b+$NTDIFF_ROOT/models/base4b+$NTDIFF_ROOT/models/base9b+$NTDIFF_ROOT/models/base27b" --out "$NTDIFF_ROOT/runs/py/nowait"
```

<a id="run-275"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_nowait_base08/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/base" --out "$NTDIFF_ROOT/runs/eval/m5np_nowait_base08/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed 0 --presence-penalty 0 --logit-bias "$NTDIFF_ROOT/runs/py/nowait/nowait_bias.json"
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/m5np_nowait_base08"
```

<a id="run-276"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_nowait_base2b/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/base2b" --out "$NTDIFF_ROOT/runs/eval/m5np_nowait_base2b/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed 0 --presence-penalty 0 --logit-bias "$NTDIFF_ROOT/runs/py/nowait/nowait_bias.json"
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/m5np_nowait_base2b"
```

<a id="run-277"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_nowait_base4b/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/base4b" --out "$NTDIFF_ROOT/runs/eval/m5np_nowait_base4b/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed 0 --presence-penalty 0 --logit-bias "$NTDIFF_ROOT/runs/py/nowait/nowait_bias.json"
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/m5np_nowait_base4b"
```

<a id="run-278"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_nowait_base9b/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/base9b" --out "$NTDIFF_ROOT/runs/eval/m5np_nowait_base9b/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed 0 --presence-penalty 0 --logit-bias "$NTDIFF_ROOT/runs/py/nowait/nowait_bias.json"
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/m5np_nowait_base9b"
```

<a id="run-279"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5np_nowait_base27b/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/base27b" --out "$NTDIFF_ROOT/runs/eval/m5np_nowait_base27b/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed 0 --presence-penalty 0 --logit-bias "$NTDIFF_ROOT/runs/py/nowait/nowait_bias.json"
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/m5np_nowait_base27b"
```

<a id="run-280"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_nowait_base2b/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/base2b" --out "$NTDIFF_ROOT/runs/eval/aime_np_nowait_base2b/s${shard}of8" --set aime --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed 0 --presence-penalty 0 --logit-bias "$NTDIFF_ROOT/runs/py/nowait/nowait_bias.json"
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/aime_np_nowait_base2b"
```

<a id="run-281"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_nowait_base4b/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/base4b" --out "$NTDIFF_ROOT/runs/eval/aime_np_nowait_base4b/s${shard}of8" --set aime --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed 0 --presence-penalty 0 --logit-bias "$NTDIFF_ROOT/runs/py/nowait/nowait_bias.json"
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/aime_np_nowait_base4b"
```

<a id="run-282"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_nowait_base9b/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/base9b" --out "$NTDIFF_ROOT/runs/eval/aime_np_nowait_base9b/s${shard}of8" --set aime --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed 0 --presence-penalty 0 --logit-bias "$NTDIFF_ROOT/runs/py/nowait/nowait_bias.json"
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/aime_np_nowait_base9b"
```

<a id="run-283"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_nowait_base27b/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/base27b" --out "$NTDIFF_ROOT/runs/eval/aime_np_nowait_base27b/s${shard}of8" --set aime --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed 0 --presence-penalty 0 --logit-bias "$NTDIFF_ROOT/runs/py/nowait/nowait_bias.json"
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/aime_np_nowait_base27b"
```

</details>

<details>
<summary>ops/v7cc_cluster.sh — 10 commands</summary>

<a id="run-284"></a>
**make_nowait_bias.py** — writes `$NTDIFF_ROOT/runs/py/nowait_qwen3_17b`.

```bash
python "$EXPERIMENTS/baselines/make_nowait_bias.py" --tok "$NTDIFF_ROOT/models/qwen3_17b" --out "$NTDIFF_ROOT/runs/py/nowait_qwen3_17b"
```

<a id="run-285"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_nowait_base_qwen3_17b/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/qwen3_17b" --out "$NTDIFF_ROOT/runs/eval/aime_np_nowait_base_qwen3_17b/s${shard}of8" --set aime --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed 0 --presence-penalty 0 --logit-bias "$NTDIFF_ROOT/runs/py/nowait_qwen3_17b/nowait_bias.json"
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/aime_np_nowait_base_qwen3_17b"
```

<a id="run-286"></a>
**make_nowait_bias.py** — writes `$NTDIFF_ROOT/runs/py/nowait_smol3_3b`.

```bash
python "$EXPERIMENTS/baselines/make_nowait_bias.py" --tok "$NTDIFF_ROOT/models/smol3_3b" --out "$NTDIFF_ROOT/runs/py/nowait_smol3_3b"
```

<a id="run-287"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_nowait_base_smol3_3b/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/smol3_3b" --out "$NTDIFF_ROOT/runs/eval/aime_np_nowait_base_smol3_3b/s${shard}of8" --set aime --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed 0 --presence-penalty 0 --logit-bias "$NTDIFF_ROOT/runs/py/nowait_smol3_3b/nowait_bias.json"
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/aime_np_nowait_base_smol3_3b"
```

<a id="run-288"></a>
**make_nowait_bias.py** — writes `$NTDIFF_ROOT/runs/py/nowait_olmo3_7bt`.

```bash
python "$EXPERIMENTS/baselines/make_nowait_bias.py" --tok "$NTDIFF_ROOT/models/olmo3_7bt" --out "$NTDIFF_ROOT/runs/py/nowait_olmo3_7bt"
```

<a id="run-289"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_nowait_base_olmo3_7bt/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/olmo3_7bt" --out "$NTDIFF_ROOT/runs/eval/aime_np_nowait_base_olmo3_7bt/s${shard}of8" --set aime --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed 0 --presence-penalty 0 --logit-bias "$NTDIFF_ROOT/runs/py/nowait_olmo3_7bt/nowait_bias.json"
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/aime_np_nowait_base_olmo3_7bt"
```

<a id="run-290"></a>
**make_nowait_bias.py** — writes `$NTDIFF_ROOT/runs/py/nowait_r1q`.

```bash
python "$EXPERIMENTS/baselines/make_nowait_bias.py" --tok "$NTDIFF_ROOT/models/r1qwen15b" --out "$NTDIFF_ROOT/runs/py/nowait_r1q"
```

<a id="run-291"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_nowait_base_r1q/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/r1qwen15b" --out "$NTDIFF_ROOT/runs/eval/aime_np_nowait_base_r1q/s${shard}of8" --set aime --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed 0 --presence-penalty 0 --logit-bias "$NTDIFF_ROOT/runs/py/nowait_r1q/nowait_bias.json"
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/aime_np_nowait_base_r1q"
```

<a id="run-292"></a>
**make_nowait_bias.py** — writes `$NTDIFF_ROOT/runs/py/nowait_r1q7`.

```bash
python "$EXPERIMENTS/baselines/make_nowait_bias.py" --tok "$NTDIFF_ROOT/models/r1qwen7b" --out "$NTDIFF_ROOT/runs/py/nowait_r1q7"
```

<a id="run-293"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/aime_np_nowait_base_r1q7/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/r1qwen7b" --out "$NTDIFF_ROOT/runs/eval/aime_np_nowait_base_r1q7/s${shard}of8" --set aime --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed 0 --presence-penalty 0 --logit-bias "$NTDIFF_ROOT/runs/py/nowait_r1q7/nowait_bias.json"
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/aime_np_nowait_base_r1q7"
```

</details>

<details>
<summary>ops/v7cd_cluster.sh — 5 commands</summary>

<a id="run-294"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5_nowait_base08/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/base" --out "$NTDIFF_ROOT/runs/eval/m5_nowait_base08/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed 0 --presence-penalty 1.5 --logit-bias "$NTDIFF_ROOT/runs/py/nowait/nowait_bias.json"
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/m5_nowait_base08"
```

<a id="run-295"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5_nowait_base2b/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/base2b" --out "$NTDIFF_ROOT/runs/eval/m5_nowait_base2b/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed 0 --presence-penalty 1.5 --logit-bias "$NTDIFF_ROOT/runs/py/nowait/nowait_bias.json"
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/m5_nowait_base2b"
```

<a id="run-296"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5_nowait_base4b/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/base4b" --out "$NTDIFF_ROOT/runs/eval/m5_nowait_base4b/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed 0 --presence-penalty 1.5 --logit-bias "$NTDIFF_ROOT/runs/py/nowait/nowait_bias.json"
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/m5_nowait_base4b"
```

<a id="run-297"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5_nowait_base9b/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/base9b" --out "$NTDIFF_ROOT/runs/eval/m5_nowait_base9b/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed 0 --presence-penalty 1.5 --logit-bias "$NTDIFF_ROOT/runs/py/nowait/nowait_bias.json"
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/m5_nowait_base9b"
```

<a id="run-298"></a>
**eval_math.py** — writes `$NTDIFF_ROOT/runs/eval/m5_nowait_base27b/merged.json; shard scores.json and samples`.

```bash
for shard in 0 1 2 3 4 5 6 7; do
  python -m ntdiff.eval.math --ckpt "$NTDIFF_ROOT/models/base27b" --out "$NTDIFF_ROOT/runs/eval/m5_nowait_base27b/s${shard}of8" --set math500 --shard "${shard}/8" --max-tokens 32768 --prompt orig --thinking 1 --seed 0 --presence-penalty 1.5 --logit-bias "$NTDIFF_ROOT/runs/py/nowait/nowait_bias.json"
done
python "$EXPERIMENTS/_shared/merge_eval.py" "$NTDIFF_ROOT/runs/eval/m5_nowait_base27b"
```

</details>

