# Rotation edits: the commands of every write

Generated on 2026-12-07 from the run records (`apply.json`, `rdiff.json`, `jfit.json`) of the writes behind the post's
rotation results and of every candidate its selections choose among. Nothing here is typed by hand. A write has up
to three steps: the **record** of the edit's hidden-state shift in the small model (`rdiff_write.py`), for the
readout route the **fit** of the rotation on word readouts (`rot_jfit.py`), and the **write** into the recipient
(`rdiff_apply.py` for the hidden-state route, `rdiff_apply_b.py` for a fitted basis). Paths are relative to
`$NTDIFF_ROOT`; the names under `runs/py/` are our run names and can be any folder. Environment as in
[the experiments README](../README.md).

**`--fit`.** Each write is listed with `--fit linear`, the least squares of the weight change itself. These are the
commands behind the post's numbers, and `--fit linear` is the default. `--fit affine` is the first version, which fits
the regression with an intercept and writes its weights. The realized R2 given per layer pair is that of the `--fit linear` write on held-out text,
in the coordinates of the recorded directions.

## The loop fix (Qwen3.5-0.8B into the 2B, 4B, 9B, 27B)

### `rdA2_base27b`

```bash
# record
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/p50c" --file "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --layers 15+19 --max-tok 8192 --max-tokens 400000 --rank 4 --out "$NTDIFF_ROOT/runs/py/rdA_r4/res"
# write
python "$EXPERIMENTS/rotation/rdiff_apply.py" --alpha 1.0 --build ckpt --fit linear --lambdas 1e-1 --map 15:51+19:55+19:59 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdA2_base27b_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --rank 4 --rdiff "$NTDIFF_ROOT/runs/py/rdA_r4/res" --rec "$NTDIFF_ROOT/models/base27b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --weight none
```

realized R2 per layer pair: 15:51 0.96, 19:55 0.95, 19:59 0.96

### `rdA2_base2b`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/p50c" --file "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --layers 15+19 --max-tok 8192 --max-tokens 400000 --rank 4 --out "$NTDIFF_ROOT/runs/py/rdA_r4/res"
# write
python "$EXPERIMENTS/rotation/rdiff_apply.py" --alpha 1.0 --build ckpt --fit linear --lambdas 1e-1 --map 15:15+19:19 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdA2_base2b_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --rank 4 --rdiff "$NTDIFF_ROOT/runs/py/rdA_r4/res" --rec "$NTDIFF_ROOT/models/base2b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --weight none
```

realized R2 per layer pair: 15:15 0.97, 19:19 0.98

### `rdA2_base4b`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/p50c" --file "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --layers 15+19 --max-tok 8192 --max-tokens 400000 --rank 4 --out "$NTDIFF_ROOT/runs/py/rdA_r4/res"
# write
python "$EXPERIMENTS/rotation/rdiff_apply.py" --alpha 1.0 --build ckpt --fit linear --lambdas 1e-1 --map 15:19+19:27 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdA2_base4b_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --rank 4 --rdiff "$NTDIFF_ROOT/runs/py/rdA_r4/res" --rec "$NTDIFF_ROOT/models/base4b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --weight none
```

realized R2 per layer pair: 15:19 0.96, 19:27 0.95

### `rdA2_base9b`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/p50c" --file "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --layers 15+19 --max-tok 8192 --max-tokens 400000 --rank 4 --out "$NTDIFF_ROOT/runs/py/rdA_r4/res"
# write
python "$EXPERIMENTS/rotation/rdiff_apply.py" --alpha 1.0 --build ckpt --fit linear --lambdas 1e-1 --map 15:19+19:27 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdA2_base9b_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --rank 4 --rdiff "$NTDIFF_ROOT/runs/py/rdA_r4/res" --rec "$NTDIFF_ROOT/models/base9b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/dumpT_loop_rand" --weight none
```

realized R2 per layer pair: 15:19 0.96, 19:27 0.95

## The RL update (Qwen2.5-0.5B and 3B into the 3B, 7B, 14B, 32B), with random-direction controls

### `rdC3b_14b_ctl`

```bash
# record
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/q25_3b" --edit "$NTDIFF_ROOT/models/q25_3b_dt" --file "$NTDIFF_ROOT/runs/py/dumpT_dtc3b" --layers 5+11+17+23+29+35 --max-tok 8192 --max-tokens 400000 --rank 16 --raw-states --out "$NTDIFF_ROOT/runs/py/rdC3b_r16/res"
# write
python "$EXPERIMENTS/rotation/rdiff_apply.py" --alpha 1.0 --build ckpt --control-basis 0 --fit linear --lambdas 1e-1 --map 5:6+11:14+17:22+23:31+29:39+35:47 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdC3b_14b_ctl_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/dumpT_dtc3b" --rank 16 --raw-states --rdiff "$NTDIFF_ROOT/runs/py/rdC3b_r16/res" --rec "$NTDIFF_ROOT/models/q25_14b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/q25_3b" --src-file "$NTDIFF_ROOT/runs/py/dumpT_dtc3b" --weight none
```

realized R2 per layer pair: 11:14 -0.02, 17:22 -0.18, 23:31 -0.15, 29:39 0.02, 35:47 0.00, 5:6 0.00

### `rdC3b_14b`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/q25_3b" --edit "$NTDIFF_ROOT/models/q25_3b_dt" --file "$NTDIFF_ROOT/runs/py/dumpT_dtc3b" --layers 5+11+17+23+29+35 --max-tok 8192 --max-tokens 400000 --rank 16 --raw-states --out "$NTDIFF_ROOT/runs/py/rdC3b_r16/res"
# write
python "$EXPERIMENTS/rotation/rdiff_apply.py" --alpha 1.0 --build ckpt --fit linear --lambdas 1e-1 --map 5:6+11:14+17:22+23:31+29:39+35:47 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdC3b_14b_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/dumpT_dtc3b" --rank 16 --raw-states --rdiff "$NTDIFF_ROOT/runs/py/rdC3b_r16/res" --rec "$NTDIFF_ROOT/models/q25_14b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/q25_3b" --src-file "$NTDIFF_ROOT/runs/py/dumpT_dtc3b" --weight none
```

realized R2 per layer pair: 11:14 0.54, 17:22 -9.30, 23:31 -3.03, 29:39 0.32, 35:47 0.38, 5:6 0.31

### `rdC3b_32b_ctl`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/q25_3b" --edit "$NTDIFF_ROOT/models/q25_3b_dt" --file "$NTDIFF_ROOT/runs/py/dumpT_dtc3b" --layers 5+11+17+23+29+35 --max-tok 8192 --max-tokens 400000 --rank 16 --raw-states --out "$NTDIFF_ROOT/runs/py/rdC3b_r16/res"
# write
python "$EXPERIMENTS/rotation/rdiff_apply.py" --alpha 1.0 --build ckpt --control-basis 0 --fit linear --lambdas 1e-1 --map 5:8+11:19+17:30+23:41+29:52+35:63 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdC3b_32b_ctl_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/dumpT_dtc3b" --rank 16 --raw-states --rdiff "$NTDIFF_ROOT/runs/py/rdC3b_r16/res" --rec "$NTDIFF_ROOT/models/q25_32b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/q25_3b" --src-file "$NTDIFF_ROOT/runs/py/dumpT_dtc3b" --weight none
```

realized R2 per layer pair: 11:19 -0.03, 17:30 -0.05, 23:41 -1.68, 29:52 -0.65, 35:63 0.09, 5:8 0.00

### `rdC3b_32b`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/q25_3b" --edit "$NTDIFF_ROOT/models/q25_3b_dt" --file "$NTDIFF_ROOT/runs/py/dumpT_dtc3b" --layers 5+11+17+23+29+35 --max-tok 8192 --max-tokens 400000 --rank 16 --raw-states --out "$NTDIFF_ROOT/runs/py/rdC3b_r16/res"
# write
python "$EXPERIMENTS/rotation/rdiff_apply.py" --alpha 1.0 --build ckpt --fit linear --lambdas 1e-1 --map 5:8+11:19+17:30+23:41+29:52+35:63 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdC3b_32b_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/dumpT_dtc3b" --rank 16 --raw-states --rdiff "$NTDIFF_ROOT/runs/py/rdC3b_r16/res" --rec "$NTDIFF_ROOT/models/q25_32b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/q25_3b" --src-file "$NTDIFF_ROOT/runs/py/dumpT_dtc3b" --weight none
```

realized R2 per layer pair: 11:19 0.52, 17:30 0.64, 23:41 -0.05, 29:52 0.27, 35:63 0.36, 5:8 0.34

### `rdC3b_7b_ctl`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/q25_3b" --edit "$NTDIFF_ROOT/models/q25_3b_dt" --file "$NTDIFF_ROOT/runs/py/dumpT_dtc3b" --layers 5+11+17+23+29+35 --max-tok 8192 --max-tokens 400000 --rank 16 --raw-states --out "$NTDIFF_ROOT/runs/py/rdC3b_r16/res"
# write
python "$EXPERIMENTS/rotation/rdiff_apply.py" --alpha 1.0 --build ckpt --control-basis 0 --fit linear --lambdas 1e-1 --map 5:4+11:8+17:13+23:18+29:22+35:27 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdC3b_7b_ctl_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/dumpT_dtc3b" --rank 16 --raw-states --rdiff "$NTDIFF_ROOT/runs/py/rdC3b_r16/res" --rec "$NTDIFF_ROOT/models/q25_7b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/q25_3b" --src-file "$NTDIFF_ROOT/runs/py/dumpT_dtc3b" --weight none
```

realized R2 per layer pair: 11:8 -0.03, 17:13 -0.07, 23:18 -0.05, 29:22 -0.05, 35:27 -0.45, 5:4 -0.00

### `rdC3b_7b`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/q25_3b" --edit "$NTDIFF_ROOT/models/q25_3b_dt" --file "$NTDIFF_ROOT/runs/py/dumpT_dtc3b" --layers 5+11+17+23+29+35 --max-tok 8192 --max-tokens 400000 --rank 16 --raw-states --out "$NTDIFF_ROOT/runs/py/rdC3b_r16/res"
# write
python "$EXPERIMENTS/rotation/rdiff_apply.py" --alpha 1.0 --build ckpt --fit linear --lambdas 1e-1 --map 5:4+11:8+17:13+23:18+29:22+35:27 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdC3b_7b_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/dumpT_dtc3b" --rank 16 --raw-states --rdiff "$NTDIFF_ROOT/runs/py/rdC3b_r16/res" --rec "$NTDIFF_ROOT/models/q25_7b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/q25_3b" --src-file "$NTDIFF_ROOT/runs/py/dumpT_dtc3b" --weight none
```

realized R2 per layer pair: 11:8 0.56, 17:13 0.69, 23:18 0.71, 29:22 0.75, 35:27 0.36, 5:4 0.33

### `rdC3x_7b`

```bash
# record
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/q25_3b" --edit "$NTDIFF_ROOT/models/q25_3b_dt" --file "$NTDIFF_ROOT/runs/py/dumpT_dtc3b_on05" --layers 5+11+17+23+29+35 --max-tok 8192 --max-tokens 400000 --rank 16 --raw-states --out "$NTDIFF_ROOT/runs/py/rdC3x_r16/res"
# write
python "$EXPERIMENTS/rotation/rdiff_apply.py" --alpha 1.0 --build ckpt --fit linear --lambdas 1e-1 --map 5:4+11:8+17:13+23:18+29:22+35:27 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdC3x_7b_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/dumpT_dtc3b_on05" --rank 16 --raw-states --rdiff "$NTDIFF_ROOT/runs/py/rdC3x_r16/res" --rec "$NTDIFF_ROOT/models/q25_7b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/q25_3b" --src-file "$NTDIFF_ROOT/runs/py/dumpT_dtc3b_on05" --weight none
```

realized R2 per layer pair: 11:8 0.50, 17:13 0.57, 23:18 0.63, 29:22 0.75, 35:27 0.46, 5:4 0.44

### `rdCr_14b_ctl`

```bash
# record
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/q25_05b" --edit "$NTDIFF_ROOT/models/q25_05b_dt" --file "$NTDIFF_ROOT/runs/py/dumpT_dtc" --layers 3+7+11+15+19+23 --max-tok 8192 --max-tokens 400000 --rank 16 --raw-states --out "$NTDIFF_ROOT/runs/py/rdCr_r16/res"
# write
python "$EXPERIMENTS/rotation/rdiff_apply.py" --alpha 1.0 --build ckpt --control-basis 0 --fit linear --lambdas 1e-1 --map 3:6+7:14+11:22+15:31+19:39+23:47 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdCr_14b_ctl_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/dumpT_dtc" --rank 16 --raw-states --rdiff "$NTDIFF_ROOT/runs/py/rdCr_r16/res" --rec "$NTDIFF_ROOT/models/q25_14b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/q25_05b" --src-file "$NTDIFF_ROOT/runs/py/dumpT_dtc" --weight none
```

realized R2 per layer pair: 11:22 -39.64, 15:31 -16.77, 19:39 -4.30, 23:47 -0.34, 3:6 -0.00, 7:14 0.02

### `rdCr_14b_r16`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/q25_05b" --edit "$NTDIFF_ROOT/models/q25_05b_dt" --file "$NTDIFF_ROOT/runs/py/dumpT_dtc" --layers 3+7+11+15+19+23 --max-tok 8192 --max-tokens 400000 --rank 16 --raw-states --out "$NTDIFF_ROOT/runs/py/rdCr_r16/res"
# write
python "$EXPERIMENTS/rotation/rdiff_apply.py" --alpha 1.0 --build ckpt --fit linear --lambdas 1e-1 --map 3:6+7:14+11:22+15:31+19:39+23:47 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdCr_14b_r16_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/dumpT_dtc" --rank 16 --raw-states --rdiff "$NTDIFF_ROOT/runs/py/rdCr_r16/res" --rec "$NTDIFF_ROOT/models/q25_14b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/q25_05b" --src-file "$NTDIFF_ROOT/runs/py/dumpT_dtc" --weight none
```

realized R2 per layer pair: 11:22 -5.59, 15:31 -4.51, 19:39 -0.68, 23:47 0.27, 3:6 0.41, 7:14 0.46

### `rdCr_32b_ctl`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/q25_05b" --edit "$NTDIFF_ROOT/models/q25_05b_dt" --file "$NTDIFF_ROOT/runs/py/dumpT_dtc" --layers 3+7+11+15+19+23 --max-tok 8192 --max-tokens 400000 --rank 16 --raw-states --out "$NTDIFF_ROOT/runs/py/rdCr_r16/res"
# write
python "$EXPERIMENTS/rotation/rdiff_apply.py" --alpha 1.0 --build ckpt --control-basis 0 --fit linear --lambdas 1e-1 --map 3:8+7:19+11:30+15:41+19:52+23:63 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdCr_32b_ctl_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/dumpT_dtc" --rank 16 --raw-states --rdiff "$NTDIFF_ROOT/runs/py/rdCr_r16/res" --rec "$NTDIFF_ROOT/models/q25_32b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/q25_05b" --src-file "$NTDIFF_ROOT/runs/py/dumpT_dtc" --weight none
```

realized R2 per layer pair: 11:30 -0.15, 15:41 -12.64, 19:52 -5.37, 23:63 -0.03, 3:8 -0.00, 7:19 -0.02

### `rdCr_32b`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/q25_05b" --edit "$NTDIFF_ROOT/models/q25_05b_dt" --file "$NTDIFF_ROOT/runs/py/dumpT_dtc" --layers 3+7+11+15+19+23 --max-tok 8192 --max-tokens 400000 --rank 16 --raw-states --out "$NTDIFF_ROOT/runs/py/rdCr_r16/res"
# write
python "$EXPERIMENTS/rotation/rdiff_apply.py" --alpha 1.0 --build ckpt --fit linear --lambdas 1e-1 --map 3:8+7:19+11:30+15:41+19:52+23:63 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdCr_32b_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/dumpT_dtc" --rank 16 --raw-states --rdiff "$NTDIFF_ROOT/runs/py/rdCr_r16/res" --rec "$NTDIFF_ROOT/models/q25_32b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/q25_05b" --src-file "$NTDIFF_ROOT/runs/py/dumpT_dtc" --weight none
```

realized R2 per layer pair: 11:30 0.82, 15:41 -14.26, 19:52 -5.59, 23:63 0.53, 3:8 0.89, 7:19 0.85

### `rdCr_3b_ctl`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/q25_05b" --edit "$NTDIFF_ROOT/models/q25_05b_dt" --file "$NTDIFF_ROOT/runs/py/dumpT_dtc" --layers 3+7+11+15+19+23 --max-tok 8192 --max-tokens 400000 --rank 16 --raw-states --out "$NTDIFF_ROOT/runs/py/rdCr_r16/res"
# write
python "$EXPERIMENTS/rotation/rdiff_apply.py" --alpha 1.0 --build ckpt --control-basis 0 --fit linear --lambdas 1e-1 --map 3:5+7:11+11:17+15:23+19:29+23:35 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdCr_3b_ctl_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/dumpT_dtc" --rank 16 --raw-states --rdiff "$NTDIFF_ROOT/runs/py/rdCr_r16/res" --rec "$NTDIFF_ROOT/models/q25_3b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/q25_05b" --src-file "$NTDIFF_ROOT/runs/py/dumpT_dtc" --weight none
```

realized R2 per layer pair: 11:17 -0.12, 15:23 -0.12, 19:29 -0.11, 23:35 -0.15, 3:5 0.04, 7:11 0.03

### `rdCr_3b`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/q25_05b" --edit "$NTDIFF_ROOT/models/q25_05b_dt" --file "$NTDIFF_ROOT/runs/py/dumpT_dtc" --layers 3+7+11+15+19+23 --max-tok 8192 --max-tokens 400000 --rank 16 --raw-states --out "$NTDIFF_ROOT/runs/py/rdCr_r16/res"
# write
python "$EXPERIMENTS/rotation/rdiff_apply.py" --alpha 1.0 --build ckpt --fit linear --lambdas 1e-1 --map 3:5+7:11+11:17+15:23+19:29+23:35 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdCr_3b_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/dumpT_dtc" --rank 16 --raw-states --rdiff "$NTDIFF_ROOT/runs/py/rdCr_r16/res" --rec "$NTDIFF_ROOT/models/q25_3b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/q25_05b" --src-file "$NTDIFF_ROOT/runs/py/dumpT_dtc" --weight none
```

realized R2 per layer pair: 11:17 0.90, 15:23 0.76, 19:29 0.74, 23:35 0.72, 3:5 0.96, 7:11 0.93

### `rdCr_7b_ctl`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/q25_05b" --edit "$NTDIFF_ROOT/models/q25_05b_dt" --file "$NTDIFF_ROOT/runs/py/dumpT_dtc" --layers 3+7+11+15+19+23 --max-tok 8192 --max-tokens 400000 --rank 16 --raw-states --out "$NTDIFF_ROOT/runs/py/rdCr_r16/res"
# write
python "$EXPERIMENTS/rotation/rdiff_apply.py" --alpha 1.0 --build ckpt --control-basis 0 --fit linear --lambdas 1e-1 --map 3:4+7:8+11:13+15:18+19:22+23:27 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdCr_7b_ctl_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/dumpT_dtc" --rank 16 --raw-states --rdiff "$NTDIFF_ROOT/runs/py/rdCr_r16/res" --rec "$NTDIFF_ROOT/models/q25_7b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/q25_05b" --src-file "$NTDIFF_ROOT/runs/py/dumpT_dtc" --weight none
```

realized R2 per layer pair: 11:13 -0.20, 15:18 -0.12, 19:22 -0.08, 23:27 -0.31, 3:4 -0.03, 7:8 -0.31

### `rdCr_7b_r16`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/q25_05b" --edit "$NTDIFF_ROOT/models/q25_05b_dt" --file "$NTDIFF_ROOT/runs/py/dumpT_dtc" --layers 3+7+11+15+19+23 --max-tok 8192 --max-tokens 400000 --rank 16 --raw-states --out "$NTDIFF_ROOT/runs/py/rdCr_r16/res"
# write
python "$EXPERIMENTS/rotation/rdiff_apply.py" --alpha 1.0 --build ckpt --fit linear --lambdas 1e-1 --map 3:4+7:8+11:13+15:18+19:22+23:27 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdCr_7b_r16_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/dumpT_dtc" --rank 16 --raw-states --rdiff "$NTDIFF_ROOT/runs/py/rdCr_r16/res" --rec "$NTDIFF_ROOT/models/q25_7b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/q25_05b" --src-file "$NTDIFF_ROOT/runs/py/dumpT_dtc" --weight none
```

realized R2 per layer pair: 11:13 0.75, 15:18 0.78, 19:22 0.77, 23:27 0.51, 3:4 0.89, 7:8 0.77

## The Shakespeare fine-tune (candidates per size and their controls)

### `rdSTY_27b_J`

```bash
# record
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/runs/py/style_sft/ckpt" --file "$NTDIFF_ROOT/runs/py/styled_d" --layers 1+3+5+7+9+11+13+15+17+19+21 --max-tok 8192 --max-tokens 200000 --rank 64 --out "$NTDIFF_ROOT/runs/py/rdSTY_L11s/res"
# fit of the readout rotation
python "$EXPERIMENTS/rotation/rot_jfit.py" --held-frac 0.2 --max-tok 4096 --max-tokens 200000 --min-count 4 --out "$NTDIFF_ROOT/runs/py/jfitSTY_27b/res" --pairs 1:3+3:8+5:14+7:19+9:25+11:30+13:36+15:41+17:47+19:52+21:58 --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdSTY_L11s/res" --rec "$NTDIFF_ROOT/models/base27b" --seed 0 --seed-gain 0.1 --seed-min-count 3 --seed-per-seq 4 --seed-weights 1 --seq-offset 0 --seq-stride 1 --skip-first 16 --src "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/styled_d"
# write
python "$EXPERIMENTS/rotation/rdiff_apply_b.py" --alpha 1.0 --basis-file "$NTDIFF_ROOT/runs/py/jfitSTY_27b/res/basis.npz" --basis-key plain --build ckpt --fit linear --lambdas 1e-1 --map 1:3+3:8+5:14+7:19+9:25+11:30+13:36+15:41+17:47+19:52+21:58 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSTY_27b_J_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/styled_d" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdSTY_L11s/res" --rec "$NTDIFF_ROOT/models/base27b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/styled_d" --weight none
```

realized R2 per layer pair: 11:30 0.90, 13:36 0.87, 15:41 0.87, 17:47 0.90, 19:52 0.90, 1:3 0.92, 21:58 0.89, 3:8 0.88, 5:14 0.92, 7:19 0.91, 9:25 0.88

### `rdSTY_27b_Jseed0p3`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/runs/py/style_sft/ckpt" --file "$NTDIFF_ROOT/runs/py/styled_d" --layers 1+3+5+7+9+11+13+15+17+19+21 --max-tok 8192 --max-tokens 200000 --rank 64 --out "$NTDIFF_ROOT/runs/py/rdSTY_L11s/res"
# fit of the readout rotation
python "$EXPERIMENTS/rotation/rot_jfit.py" --held-frac 0.2 --max-tok 4096 --max-tokens 200000 --min-count 4 --out "$NTDIFF_ROOT/runs/py/jfitSTYs_27b/res" --pairs 1:3+3:8+5:14+7:19+9:25+11:30+13:36+15:41+17:47+19:52+21:58 --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdSTY_L11s/res" --rec "$NTDIFF_ROOT/models/base27b" --seed 0 --seed-diff "$NTDIFF_ROOT/runs/py/styled_d" --seed-gain 0.1 --seed-min-count 3 --seed-per-seq 2 --seed-weights 0.3+1 --seq-offset 0 --seq-stride 1 --skip-first 16 --src "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/styled_d"
# write
python "$EXPERIMENTS/rotation/rdiff_apply_b.py" --alpha 1.0 --basis-file "$NTDIFF_ROOT/runs/py/jfitSTYs_27b/res/basis_seed0.3.npz" --basis-key plain --build ckpt --fit linear --lambdas 1e-1 --map 1:3+3:8+5:14+7:19+9:25+11:30+13:36+15:41+17:47+19:52+21:58 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSTY_27b_Jseed0p3_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/styled_d" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdSTY_L11s/res" --rec "$NTDIFF_ROOT/models/base27b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/styled_d" --weight none
```

realized R2 per layer pair: 11:30 0.90, 13:36 0.87, 15:41 0.87, 17:47 0.90, 19:52 0.89, 1:3 0.92, 21:58 0.89, 3:8 0.88, 5:14 0.92, 7:19 0.91, 9:25 0.88

### `rdSTY_27b_Jseed1`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/runs/py/style_sft/ckpt" --file "$NTDIFF_ROOT/runs/py/styled_d" --layers 1+3+5+7+9+11+13+15+17+19+21 --max-tok 8192 --max-tokens 200000 --rank 64 --out "$NTDIFF_ROOT/runs/py/rdSTY_L11s/res"
# fit of the readout rotation
python "$EXPERIMENTS/rotation/rot_jfit.py" --held-frac 0.2 --max-tok 4096 --max-tokens 200000 --min-count 4 --out "$NTDIFF_ROOT/runs/py/jfitSTYs_27b/res" --pairs 1:3+3:8+5:14+7:19+9:25+11:30+13:36+15:41+17:47+19:52+21:58 --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdSTY_L11s/res" --rec "$NTDIFF_ROOT/models/base27b" --seed 0 --seed-diff "$NTDIFF_ROOT/runs/py/styled_d" --seed-gain 0.1 --seed-min-count 3 --seed-per-seq 2 --seed-weights 0.3+1 --seq-offset 0 --seq-stride 1 --skip-first 16 --src "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/styled_d"
# write
python "$EXPERIMENTS/rotation/rdiff_apply_b.py" --alpha 1.0 --basis-file "$NTDIFF_ROOT/runs/py/jfitSTYs_27b/res/basis_seed1.npz" --basis-key plain --build ckpt --fit linear --lambdas 1e-1 --map 1:3+3:8+5:14+7:19+9:25+11:30+13:36+15:41+17:47+19:52+21:58 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSTY_27b_Jseed1_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/styled_d" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdSTY_L11s/res" --rec "$NTDIFF_ROOT/models/base27b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/styled_d" --weight none
```

realized R2 per layer pair: 11:30 0.90, 13:36 0.87, 15:41 0.87, 17:47 0.90, 19:52 0.89, 1:3 0.92, 21:58 0.89, 3:8 0.88, 5:14 0.92, 7:19 0.91, 9:25 0.88

### `rdSTY_27b_L11`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/runs/py/style_sft/ckpt" --file "$NTDIFF_ROOT/runs/py/styled_d" --layers 1+3+5+7+9+11+13+15+17+19+21 --max-tok 8192 --max-tokens 200000 --rank 64 --out "$NTDIFF_ROOT/runs/py/rdSTY_L11s/res"
# write
python "$EXPERIMENTS/rotation/rdiff_apply.py" --alpha 1.0 --build ckpt --fit linear --lambdas 1e-1 --map 1:3+3:8+5:14+7:19+9:25+11:30+13:36+15:41+17:47+19:52+21:58 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSTY_27b_L11_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/styled_d" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdSTY_L11s/res" --rec "$NTDIFF_ROOT/models/base27b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/styled_d" --weight none
```

realized R2 per layer pair: 11:30 0.90, 13:36 0.86, 15:41 0.86, 17:47 0.90, 19:52 0.89, 1:3 0.92, 21:58 0.87, 3:8 0.88, 5:14 0.91, 7:19 0.91, 9:25 0.88

### `rdSTY_27b_L12`

```bash
# record
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/runs/py/style_sft/ckpt" --file "$NTDIFF_ROOT/runs/py/styled_d" --layers 1+3+5+7+9+11+13+15+17+19+21+23 --max-tok 8192 --max-tokens 200000 --rank 64 --raw-states --out "$NTDIFF_ROOT/runs/py/rdSTY_L12s/res"
# write
python "$EXPERIMENTS/rotation/rdiff_apply.py" --alpha 1.0 --build ckpt --fit linear --lambdas 1e-1 --map 1:3+3:8+5:14+7:19+9:25+11:30+13:36+15:41+17:47+19:52+21:58+23:63 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSTY_27b_L12_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/styled_d" --rank 16 --raw-states --rdiff "$NTDIFF_ROOT/runs/py/rdSTY_L12s/res" --rec "$NTDIFF_ROOT/models/base27b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/styled_d" --weight none
```

realized R2 per layer pair: 11:30 0.90, 13:36 0.86, 15:41 0.86, 17:47 0.90, 19:52 0.89, 1:3 0.92, 21:58 0.87, 23:63 0.78, 3:8 0.88, 5:14 0.91, 7:19 0.91, 9:25 0.88

### `rdSTY_27b_L12r64`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/runs/py/style_sft/ckpt" --file "$NTDIFF_ROOT/runs/py/styled_d" --layers 1+3+5+7+9+11+13+15+17+19+21+23 --max-tok 8192 --max-tokens 200000 --rank 64 --raw-states --out "$NTDIFF_ROOT/runs/py/rdSTY_L12s/res"
# write
python "$EXPERIMENTS/rotation/rdiff_apply.py" --alpha 1.0 --build ckpt --fit linear --lambdas 1e-1 --map 1:3+3:8+5:14+7:19+9:25+11:30+13:36+15:41+17:47+19:52+21:58+23:63 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSTY_27b_L12r64_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/styled_d" --rank 64 --raw-states --rdiff "$NTDIFF_ROOT/runs/py/rdSTY_L12s/res" --rec "$NTDIFF_ROOT/models/base27b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/styled_d" --weight none
```

realized R2 per layer pair: 11:30 0.76, 13:36 0.71, 15:41 0.71, 17:47 0.79, 19:52 0.78, 1:3 0.87, 21:58 0.77, 23:63 0.71, 3:8 0.82, 5:14 0.85, 7:19 0.81, 9:25 0.76

### `rdSTY_27b_T6`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/runs/py/style_sft/ckpt" --file "$NTDIFF_ROOT/runs/py/styled_d" --layers 1+3+5+7+9+11+13+15+17+19+21+23 --max-tok 8192 --max-tokens 200000 --rank 64 --raw-states --out "$NTDIFF_ROOT/runs/py/rdSTY_L12s/res"
# write
python "$EXPERIMENTS/rotation/rdiff_apply.py" --alpha 1.0 --build ckpt --fit linear --lambdas 1e-1 --map 13:36+15:41+17:47+19:52+21:58+23:63 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSTY_27b_T6_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/styled_d" --rank 16 --raw-states --rdiff "$NTDIFF_ROOT/runs/py/rdSTY_L12s/res" --rec "$NTDIFF_ROOT/models/base27b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/styled_d" --weight none
```

realized R2 per layer pair: 13:36 0.86, 15:41 0.87, 17:47 0.91, 19:52 0.90, 21:58 0.89, 23:63 0.84

### `rdSTY_27b_T6r64`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/runs/py/style_sft/ckpt" --file "$NTDIFF_ROOT/runs/py/styled_d" --layers 1+3+5+7+9+11+13+15+17+19+21+23 --max-tok 8192 --max-tokens 200000 --rank 64 --raw-states --out "$NTDIFF_ROOT/runs/py/rdSTY_L12s/res"
# write
python "$EXPERIMENTS/rotation/rdiff_apply.py" --alpha 1.0 --build ckpt --fit linear --lambdas 1e-1 --map 13:36+15:41+17:47+19:52+21:58+23:63 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSTY_27b_T6r64_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/styled_d" --rank 64 --raw-states --rdiff "$NTDIFF_ROOT/runs/py/rdSTY_L12s/res" --rec "$NTDIFF_ROOT/models/base27b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/styled_d" --weight none
```

realized R2 per layer pair: 13:36 0.73, 15:41 0.75, 17:47 0.82, 19:52 0.81, 21:58 0.81, 23:63 0.77

### `rdSTY_27b_ctl`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/runs/py/style_sft/ckpt" --file "$NTDIFF_ROOT/runs/py/styled_d" --layers 1+3+5+7+9+11+13+15+17+19+21 --max-tok 8192 --max-tokens 200000 --rank 64 --out "$NTDIFF_ROOT/runs/py/rdSTY_L11s/res"
# write
python "$EXPERIMENTS/rotation/rdiff_apply.py" --alpha 1.0 --build ckpt --control-basis 0 --fit linear --lambdas 1e-1 --map 9:25+11:30+13:36+15:41+17:47+19:52+21:58 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSTY_27b_ctl_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/styled_d" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdSTY_L11s/res" --rec "$NTDIFF_ROOT/models/base27b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/styled_d" --weight none
```

realized R2 per layer pair: 11:30 0.01, 13:36 0.02, 15:41 0.03, 17:47 0.01, 19:52 -0.05, 21:58 -0.02, 9:25 0.00

### `rdSTY_27b`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/runs/py/style_sft/ckpt" --file "$NTDIFF_ROOT/runs/py/styled_d" --layers 1+3+5+7+9+11+13+15+17+19+21 --max-tok 8192 --max-tokens 200000 --rank 64 --out "$NTDIFF_ROOT/runs/py/rdSTY_L11s/res"
# write
python "$EXPERIMENTS/rotation/rdiff_apply.py" --alpha 1.0 --build ckpt --fit linear --lambdas 1e-1 --map 9:25+11:30+13:36+15:41+17:47+19:52+21:58 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSTY_27b_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/styled_d" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdSTY_L11s/res" --rec "$NTDIFF_ROOT/models/base27b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/styled_d" --weight none
```

realized R2 per layer pair: 11:30 0.90, 13:36 0.87, 15:41 0.88, 17:47 0.91, 19:52 0.89, 21:58 0.88, 9:25 0.85

### `rdSTY_2b_J`

```bash
# record
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/runs/py/style_sft/ckpt" --file "$NTDIFF_ROOT/runs/py/styled_d" --layers 1+3+5+7+9+11+13+15+17+19+21 --max-tok 8192 --max-tokens 400000 --rank 64 --out "$NTDIFF_ROOT/runs/py/rdSTY_L11/res"
# fit of the readout rotation
python "$EXPERIMENTS/rotation/rot_jfit.py" --held-frac 0.2 --max-tok 4096 --max-tokens 400000 --min-count 5 --out "$NTDIFF_ROOT/runs/py/jfitSTY_2b/res" --pairs 1:1+3:3+5:5+7:7+9:9+11:11+13:13+15:15+17:17+19:19+21:21 --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdSTY_L11/res" --rec "$NTDIFF_ROOT/models/base2b" --seed 0 --seed-gain 0.1 --seed-min-count 3 --seed-per-seq 4 --seed-weights 1 --skip-first 16 --src "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/styled_d"
# write
python "$EXPERIMENTS/rotation/rdiff_apply_b.py" --alpha 1.0 --basis-file "$NTDIFF_ROOT/runs/py/jfitSTY_2b/res/basis.npz" --basis-key plain --build ckpt --fit linear --lambdas 1e-1 --map 1:1+3:3+5:5+7:7+9:9+11:11+13:13+15:15+17:17+19:19+21:21 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSTY_2b_J_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/styled_d" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdSTY_L11/res" --rec "$NTDIFF_ROOT/models/base2b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/styled_d" --weight none
```

realized R2 per layer pair: 11:11 0.92, 13:13 0.92, 15:15 0.92, 17:17 0.93, 19:19 0.92, 1:1 0.93, 21:21 0.93, 3:3 0.92, 5:5 0.91, 7:7 0.92, 9:9 0.92

### `rdSTY_2b_Jseed0p3`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/runs/py/style_sft/ckpt" --file "$NTDIFF_ROOT/runs/py/styled_d" --layers 1+3+5+7+9+11+13+15+17+19+21 --max-tok 8192 --max-tokens 400000 --rank 64 --out "$NTDIFF_ROOT/runs/py/rdSTY_L11/res"
# fit of the readout rotation
python "$EXPERIMENTS/rotation/rot_jfit.py" --held-frac 0.2 --max-tok 4096 --max-tokens 400000 --min-count 5 --out "$NTDIFF_ROOT/runs/py/jfitSTYs_2b/res" --pairs 1:1+3:3+5:5+7:7+9:9+11:11+13:13+15:15+17:17+19:19+21:21 --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdSTY_L11/res" --rec "$NTDIFF_ROOT/models/base2b" --seed 0 --seed-diff "$NTDIFF_ROOT/runs/py/styled_d" --seed-gain 0.1 --seed-min-count 3 --seed-per-seq 4 --seed-weights 0.3+1 --seq-stride 1 --skip-first 16 --src "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/styled_d"
# write
python "$EXPERIMENTS/rotation/rdiff_apply_b.py" --alpha 1.0 --basis-file "$NTDIFF_ROOT/runs/py/jfitSTYs_2b/res/basis_seed0.3.npz" --basis-key plain --build ckpt --fit linear --lambdas 1e-1 --map 1:1+3:3+5:5+7:7+9:9+11:11+13:13+15:15+17:17+19:19+21:21 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSTY_2b_Jseed0p3_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/styled_d" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdSTY_L11/res" --rec "$NTDIFF_ROOT/models/base2b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/styled_d" --weight none
```

realized R2 per layer pair: 11:11 0.92, 13:13 0.92, 15:15 0.92, 17:17 0.93, 19:19 0.92, 1:1 0.93, 21:21 0.93, 3:3 0.92, 5:5 0.92, 7:7 0.92, 9:9 0.92

### `rdSTY_2b_Jseed1`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/runs/py/style_sft/ckpt" --file "$NTDIFF_ROOT/runs/py/styled_d" --layers 1+3+5+7+9+11+13+15+17+19+21 --max-tok 8192 --max-tokens 400000 --rank 64 --out "$NTDIFF_ROOT/runs/py/rdSTY_L11/res"
# fit of the readout rotation
python "$EXPERIMENTS/rotation/rot_jfit.py" --held-frac 0.2 --max-tok 4096 --max-tokens 400000 --min-count 5 --out "$NTDIFF_ROOT/runs/py/jfitSTYs_2b/res" --pairs 1:1+3:3+5:5+7:7+9:9+11:11+13:13+15:15+17:17+19:19+21:21 --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdSTY_L11/res" --rec "$NTDIFF_ROOT/models/base2b" --seed 0 --seed-diff "$NTDIFF_ROOT/runs/py/styled_d" --seed-gain 0.1 --seed-min-count 3 --seed-per-seq 4 --seed-weights 0.3+1 --seq-stride 1 --skip-first 16 --src "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/styled_d"
# write
python "$EXPERIMENTS/rotation/rdiff_apply_b.py" --alpha 1.0 --basis-file "$NTDIFF_ROOT/runs/py/jfitSTYs_2b/res/basis_seed1.npz" --basis-key plain --build ckpt --fit linear --lambdas 1e-1 --map 1:1+3:3+5:5+7:7+9:9+11:11+13:13+15:15+17:17+19:19+21:21 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSTY_2b_Jseed1_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/styled_d" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdSTY_L11/res" --rec "$NTDIFF_ROOT/models/base2b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/styled_d" --weight none
```

realized R2 per layer pair: 11:11 0.92, 13:13 0.92, 15:15 0.92, 17:17 0.93, 19:19 0.92, 1:1 0.93, 21:21 0.93, 3:3 0.92, 5:5 0.92, 7:7 0.92, 9:9 0.92

### `rdSTY_2b_L12`

```bash
# record
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/runs/py/style_sft/ckpt" --file "$NTDIFF_ROOT/runs/py/styled_d" --layers 1+3+5+7+9+11+13+15+17+19+21+23 --max-tok 8192 --max-tokens 400000 --rank 64 --raw-states --out "$NTDIFF_ROOT/runs/py/rdSTY_L12/res"
# write
python "$EXPERIMENTS/rotation/rdiff_apply.py" --alpha 1.0 --build ckpt --fit linear --lambdas 1e-1 --map 1:1+3:3+5:5+7:7+9:9+11:11+13:13+15:15+17:17+19:19+21:21+23:23 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSTY_2b_L12_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/styled_d" --rank 16 --raw-states --rdiff "$NTDIFF_ROOT/runs/py/rdSTY_L12/res" --rec "$NTDIFF_ROOT/models/base2b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/styled_d" --weight none
```

realized R2 per layer pair: 11:11 0.93, 13:13 0.92, 15:15 0.92, 17:17 0.93, 19:19 0.92, 1:1 0.93, 21:21 0.93, 23:23 0.91, 3:3 0.93, 5:5 0.92, 7:7 0.92, 9:9 0.92

### `rdSTY_2b_L12r64`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/runs/py/style_sft/ckpt" --file "$NTDIFF_ROOT/runs/py/styled_d" --layers 1+3+5+7+9+11+13+15+17+19+21+23 --max-tok 8192 --max-tokens 400000 --rank 64 --raw-states --out "$NTDIFF_ROOT/runs/py/rdSTY_L12/res"
# write
python "$EXPERIMENTS/rotation/rdiff_apply.py" --alpha 1.0 --build ckpt --fit linear --lambdas 1e-1 --map 1:1+3:3+5:5+7:7+9:9+11:11+13:13+15:15+17:17+19:19+21:21+23:23 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSTY_2b_L12r64_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/styled_d" --rank 64 --raw-states --rdiff "$NTDIFF_ROOT/runs/py/rdSTY_L12/res" --rec "$NTDIFF_ROOT/models/base2b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/styled_d" --weight none
```

realized R2 per layer pair: 11:11 0.82, 13:13 0.82, 15:15 0.83, 17:17 0.86, 19:19 0.85, 1:1 0.90, 21:21 0.87, 23:23 0.86, 3:3 0.88, 5:5 0.86, 7:7 0.84, 9:9 0.82

### `rdSTY_2b_T6`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/runs/py/style_sft/ckpt" --file "$NTDIFF_ROOT/runs/py/styled_d" --layers 1+3+5+7+9+11+13+15+17+19+21+23 --max-tok 8192 --max-tokens 400000 --rank 64 --raw-states --out "$NTDIFF_ROOT/runs/py/rdSTY_L12/res"
# write
python "$EXPERIMENTS/rotation/rdiff_apply.py" --alpha 1.0 --build ckpt --fit linear --lambdas 1e-1 --map 13:13+15:15+17:17+19:19+21:21+23:23 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSTY_2b_T6_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/styled_d" --rank 16 --raw-states --rdiff "$NTDIFF_ROOT/runs/py/rdSTY_L12/res" --rec "$NTDIFF_ROOT/models/base2b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/styled_d" --weight none
```

realized R2 per layer pair: 13:13 0.90, 15:15 0.92, 17:17 0.93, 19:19 0.93, 21:21 0.94, 23:23 0.92

### `rdSTY_2b_T6r64`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/runs/py/style_sft/ckpt" --file "$NTDIFF_ROOT/runs/py/styled_d" --layers 1+3+5+7+9+11+13+15+17+19+21+23 --max-tok 8192 --max-tokens 400000 --rank 64 --raw-states --out "$NTDIFF_ROOT/runs/py/rdSTY_L12/res"
# write
python "$EXPERIMENTS/rotation/rdiff_apply.py" --alpha 1.0 --build ckpt --fit linear --lambdas 1e-1 --map 13:13+15:15+17:17+19:19+21:21+23:23 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSTY_2b_T6r64_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/styled_d" --rank 64 --raw-states --rdiff "$NTDIFF_ROOT/runs/py/rdSTY_L12/res" --rec "$NTDIFF_ROOT/models/base2b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/styled_d" --weight none
```

realized R2 per layer pair: 13:13 0.80, 15:15 0.83, 17:17 0.86, 19:19 0.86, 21:21 0.87, 23:23 0.87

### `rdSTY_2b_ctl`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/runs/py/style_sft/ckpt" --file "$NTDIFF_ROOT/runs/py/styled_d" --layers 1+3+5+7+9+11+13+15+17+19+21 --max-tok 8192 --max-tokens 400000 --rank 64 --out "$NTDIFF_ROOT/runs/py/rdSTY_L11/res"
# write
python "$EXPERIMENTS/rotation/rdiff_apply.py" --alpha 1.0 --build ckpt --control-basis 0 --fit linear --lambdas 1e-1 --map 1:1+3:3+5:5+7:7+9:9+11:11+13:13+15:15+17:17+19:19+21:21 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSTY_2b_ctl_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/styled_d" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdSTY_L11/res" --rec "$NTDIFF_ROOT/models/base2b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/styled_d" --weight none
```

realized R2 per layer pair: 11:11 -0.05, 13:13 -0.07, 15:15 0.01, 17:17 -0.07, 19:19 -0.08, 1:1 -0.01, 21:21 -0.02, 3:3 -0.01, 5:5 0.05, 7:7 -0.02, 9:9 -0.05

### `rdSTY_2b`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/runs/py/style_sft/ckpt" --file "$NTDIFF_ROOT/runs/py/styled_d" --layers 1+3+5+7+9+11+13+15+17+19+21 --max-tok 8192 --max-tokens 400000 --rank 64 --out "$NTDIFF_ROOT/runs/py/rdSTY_L11/res"
# write
python "$EXPERIMENTS/rotation/rdiff_apply.py" --alpha 1.0 --build ckpt --fit linear --lambdas 1e-1 --map 1:1+3:3+5:5+7:7+9:9+11:11+13:13+15:15+17:17+19:19+21:21 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSTY_2b_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/styled_d" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdSTY_L11/res" --rec "$NTDIFF_ROOT/models/base2b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/styled_d" --weight none
```

realized R2 per layer pair: 11:11 0.93, 13:13 0.92, 15:15 0.92, 17:17 0.93, 19:19 0.92, 1:1 0.93, 21:21 0.93, 3:3 0.93, 5:5 0.92, 7:7 0.92, 9:9 0.92

### `rdSTY_2b_r64`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/runs/py/style_sft/ckpt" --file "$NTDIFF_ROOT/runs/py/styled_d" --layers 1+3+5+7+9+11+13+15+17+19+21 --max-tok 8192 --max-tokens 400000 --rank 64 --out "$NTDIFF_ROOT/runs/py/rdSTY_L11/res"
# write
python "$EXPERIMENTS/rotation/rdiff_apply.py" --alpha 1.0 --build ckpt --fit linear --lambdas 1e-1 --map 1:1+3:3+5:5+7:7+9:9+11:11+13:13+15:15+17:17+19:19+21:21 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSTY_2b_r64_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/styled_d" --rank 64 --rdiff "$NTDIFF_ROOT/runs/py/rdSTY_L11/res" --rec "$NTDIFF_ROOT/models/base2b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/styled_d" --weight none
```

realized R2 per layer pair: 11:11 0.82, 13:13 0.82, 15:15 0.83, 17:17 0.86, 19:19 0.85, 1:1 0.90, 21:21 0.87, 3:3 0.88, 5:5 0.86, 7:7 0.84, 9:9 0.82

### `rdSTY_4b_J`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/runs/py/style_sft/ckpt" --file "$NTDIFF_ROOT/runs/py/styled_d" --layers 1+3+5+7+9+11+13+15+17+19+21 --max-tok 8192 --max-tokens 400000 --rank 64 --out "$NTDIFF_ROOT/runs/py/rdSTY_L11/res"
# fit of the readout rotation
python "$EXPERIMENTS/rotation/rot_jfit.py" --held-frac 0.2 --max-tok 4096 --max-tokens 400000 --min-count 5 --out "$NTDIFF_ROOT/runs/py/jfitSTY_4b/res" --pairs 1:1+3:4+5:7+7:9+9:12+11:15+13:18+15:20+17:23+19:26+21:28 --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdSTY_L11/res" --rec "$NTDIFF_ROOT/models/base4b" --seed 0 --seed-gain 0.1 --seed-min-count 3 --seed-per-seq 4 --seed-weights 1 --skip-first 16 --src "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/styled_d"
# write
python "$EXPERIMENTS/rotation/rdiff_apply_b.py" --alpha 1.0 --basis-file "$NTDIFF_ROOT/runs/py/jfitSTY_4b/res/basis.npz" --basis-key plain --build ckpt --fit linear --lambdas 1e-1 --map 1:1+3:4+5:7+7:9+9:12+11:15+13:18+15:20+17:23+19:26+21:28 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSTY_4b_J_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/styled_d" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdSTY_L11/res" --rec "$NTDIFF_ROOT/models/base4b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/styled_d" --weight none
```

realized R2 per layer pair: 11:15 0.90, 13:18 0.90, 15:20 0.90, 17:23 0.91, 19:26 0.90, 1:1 0.94, 21:28 0.91, 3:4 0.93, 5:7 0.88, 7:9 0.88, 9:12 0.89

### `rdSTY_4b_Jseed0p3`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/runs/py/style_sft/ckpt" --file "$NTDIFF_ROOT/runs/py/styled_d" --layers 1+3+5+7+9+11+13+15+17+19+21 --max-tok 8192 --max-tokens 400000 --rank 64 --out "$NTDIFF_ROOT/runs/py/rdSTY_L11/res"
# fit of the readout rotation
python "$EXPERIMENTS/rotation/rot_jfit.py" --held-frac 0.2 --max-tok 4096 --max-tokens 400000 --min-count 5 --out "$NTDIFF_ROOT/runs/py/jfitSTYs_4b/res" --pairs 1:1+3:4+5:7+7:9+9:12+11:15+13:18+15:20+17:23+19:26+21:28 --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdSTY_L11/res" --rec "$NTDIFF_ROOT/models/base4b" --seed 0 --seed-diff "$NTDIFF_ROOT/runs/py/styled_d" --seed-gain 0.1 --seed-min-count 3 --seed-per-seq 2 --seed-weights 0.3+1 --seq-stride 1 --skip-first 16 --src "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/styled_d"
# write
python "$EXPERIMENTS/rotation/rdiff_apply_b.py" --alpha 1.0 --basis-file "$NTDIFF_ROOT/runs/py/jfitSTYs_4b/res/basis_seed0.3.npz" --basis-key plain --build ckpt --fit linear --lambdas 1e-1 --map 1:1+3:4+5:7+7:9+9:12+11:15+13:18+15:20+17:23+19:26+21:28 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSTY_4b_Jseed0p3_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/styled_d" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdSTY_L11/res" --rec "$NTDIFF_ROOT/models/base4b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/styled_d" --weight none
```

realized R2 per layer pair: 11:15 0.90, 13:18 0.90, 15:20 0.90, 17:23 0.91, 19:26 0.90, 1:1 0.94, 21:28 0.91, 3:4 0.93, 5:7 0.88, 7:9 0.88, 9:12 0.89

### `rdSTY_4b_Jseed1`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/runs/py/style_sft/ckpt" --file "$NTDIFF_ROOT/runs/py/styled_d" --layers 1+3+5+7+9+11+13+15+17+19+21 --max-tok 8192 --max-tokens 400000 --rank 64 --out "$NTDIFF_ROOT/runs/py/rdSTY_L11/res"
# fit of the readout rotation
python "$EXPERIMENTS/rotation/rot_jfit.py" --held-frac 0.2 --max-tok 4096 --max-tokens 400000 --min-count 5 --out "$NTDIFF_ROOT/runs/py/jfitSTYs_4b/res" --pairs 1:1+3:4+5:7+7:9+9:12+11:15+13:18+15:20+17:23+19:26+21:28 --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdSTY_L11/res" --rec "$NTDIFF_ROOT/models/base4b" --seed 0 --seed-diff "$NTDIFF_ROOT/runs/py/styled_d" --seed-gain 0.1 --seed-min-count 3 --seed-per-seq 2 --seed-weights 0.3+1 --seq-stride 1 --skip-first 16 --src "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/styled_d"
# write
python "$EXPERIMENTS/rotation/rdiff_apply_b.py" --alpha 1.0 --basis-file "$NTDIFF_ROOT/runs/py/jfitSTYs_4b/res/basis_seed1.npz" --basis-key plain --build ckpt --fit linear --lambdas 1e-1 --map 1:1+3:4+5:7+7:9+9:12+11:15+13:18+15:20+17:23+19:26+21:28 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSTY_4b_Jseed1_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/styled_d" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdSTY_L11/res" --rec "$NTDIFF_ROOT/models/base4b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/styled_d" --weight none
```

realized R2 per layer pair: 11:15 0.90, 13:18 0.90, 15:20 0.90, 17:23 0.91, 19:26 0.90, 1:1 0.94, 21:28 0.91, 3:4 0.93, 5:7 0.88, 7:9 0.88, 9:12 0.89

### `rdSTY_4b_L12_ctl`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/runs/py/style_sft/ckpt" --file "$NTDIFF_ROOT/runs/py/styled_d" --layers 1+3+5+7+9+11+13+15+17+19+21+23 --max-tok 8192 --max-tokens 400000 --rank 64 --raw-states --out "$NTDIFF_ROOT/runs/py/rdSTY_L12/res"
# write
python "$EXPERIMENTS/rotation/rdiff_apply.py" --alpha 1.0 --build ckpt --control-basis 0 --fit linear --lambdas 1e-1 --map 1:1+3:4+5:7+7:9+9:12+11:15+13:18+15:20+17:23+19:26+21:28+23:31 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSTY_4b_L12_ctl_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/styled_d" --rank 16 --raw-states --rdiff "$NTDIFF_ROOT/runs/py/rdSTY_L12/res" --rec "$NTDIFF_ROOT/models/base4b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/styled_d" --weight none
```

realized R2 per layer pair: 11:15 0.01, 13:18 -0.03, 15:20 -0.07, 17:23 -0.08, 19:26 -0.13, 1:1 -0.01, 21:28 -0.08, 23:31 -0.22, 3:4 -0.01, 5:7 -0.03, 7:9 -0.03, 9:12 -0.08

### `rdSTY_4b_L12`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/runs/py/style_sft/ckpt" --file "$NTDIFF_ROOT/runs/py/styled_d" --layers 1+3+5+7+9+11+13+15+17+19+21+23 --max-tok 8192 --max-tokens 400000 --rank 64 --raw-states --out "$NTDIFF_ROOT/runs/py/rdSTY_L12/res"
# write
python "$EXPERIMENTS/rotation/rdiff_apply.py" --alpha 1.0 --build ckpt --fit linear --lambdas 1e-1 --map 1:1+3:4+5:7+7:9+9:12+11:15+13:18+15:20+17:23+19:26+21:28+23:31 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSTY_4b_L12_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/styled_d" --rank 16 --raw-states --rdiff "$NTDIFF_ROOT/runs/py/rdSTY_L12/res" --rec "$NTDIFF_ROOT/models/base4b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/styled_d" --weight none
```

realized R2 per layer pair: 11:15 0.90, 13:18 0.90, 15:20 0.90, 17:23 0.91, 19:26 0.88, 1:1 0.94, 21:28 0.90, 23:31 0.88, 3:4 0.93, 5:7 0.89, 7:9 0.88, 9:12 0.90

### `rdSTY_4b_L12r64`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/runs/py/style_sft/ckpt" --file "$NTDIFF_ROOT/runs/py/styled_d" --layers 1+3+5+7+9+11+13+15+17+19+21+23 --max-tok 8192 --max-tokens 400000 --rank 64 --raw-states --out "$NTDIFF_ROOT/runs/py/rdSTY_L12/res"
# write
python "$EXPERIMENTS/rotation/rdiff_apply.py" --alpha 1.0 --build ckpt --fit linear --lambdas 1e-1 --map 1:1+3:4+5:7+7:9+9:12+11:15+13:18+15:20+17:23+19:26+21:28+23:31 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSTY_4b_L12r64_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/styled_d" --rank 64 --raw-states --rdiff "$NTDIFF_ROOT/runs/py/rdSTY_L12/res" --rec "$NTDIFF_ROOT/models/base4b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/styled_d" --weight none
```

realized R2 per layer pair: 11:15 0.77, 13:18 0.78, 15:20 0.77, 17:23 0.81, 19:26 0.79, 1:1 0.91, 21:28 0.82, 23:31 0.81, 3:4 0.87, 5:7 0.82, 7:9 0.78, 9:12 0.78

### `rdSTY_4b_T6`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/runs/py/style_sft/ckpt" --file "$NTDIFF_ROOT/runs/py/styled_d" --layers 1+3+5+7+9+11+13+15+17+19+21+23 --max-tok 8192 --max-tokens 400000 --rank 64 --raw-states --out "$NTDIFF_ROOT/runs/py/rdSTY_L12/res"
# write
python "$EXPERIMENTS/rotation/rdiff_apply.py" --alpha 1.0 --build ckpt --fit linear --lambdas 1e-1 --map 13:18+15:20+17:23+19:26+21:28+23:31 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSTY_4b_T6_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/styled_d" --rank 16 --raw-states --rdiff "$NTDIFF_ROOT/runs/py/rdSTY_L12/res" --rec "$NTDIFF_ROOT/models/base4b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/styled_d" --weight none
```

realized R2 per layer pair: 13:18 0.90, 15:20 0.91, 17:23 0.92, 19:26 0.90, 21:28 0.91, 23:31 0.90

### `rdSTY_4b_T6r64`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/runs/py/style_sft/ckpt" --file "$NTDIFF_ROOT/runs/py/styled_d" --layers 1+3+5+7+9+11+13+15+17+19+21+23 --max-tok 8192 --max-tokens 400000 --rank 64 --raw-states --out "$NTDIFF_ROOT/runs/py/rdSTY_L12/res"
# write
python "$EXPERIMENTS/rotation/rdiff_apply.py" --alpha 1.0 --build ckpt --fit linear --lambdas 1e-1 --map 13:18+15:20+17:23+19:26+21:28+23:31 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSTY_4b_T6r64_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/styled_d" --rank 64 --raw-states --rdiff "$NTDIFF_ROOT/runs/py/rdSTY_L12/res" --rec "$NTDIFF_ROOT/models/base4b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/styled_d" --weight none
```

realized R2 per layer pair: 13:18 0.80, 15:20 0.80, 17:23 0.84, 19:26 0.82, 21:28 0.84, 23:31 0.84

### `rdSTY_4b_ctl`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/runs/py/style_sft/ckpt" --file "$NTDIFF_ROOT/runs/py/styled_d" --layers 1+3+5+7+9+11+13+15+17+19+21 --max-tok 8192 --max-tokens 400000 --rank 64 --out "$NTDIFF_ROOT/runs/py/rdSTY_L11/res"
# write
python "$EXPERIMENTS/rotation/rdiff_apply.py" --alpha 1.0 --build ckpt --control-basis 0 --fit linear --lambdas 1e-1 --map 1:1+3:4+5:7+7:9+9:12+11:15+13:18+15:20+17:23+19:26+21:28 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSTY_4b_ctl_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/styled_d" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdSTY_L11/res" --rec "$NTDIFF_ROOT/models/base4b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/styled_d" --weight none
```

realized R2 per layer pair: 11:15 0.01, 13:18 -0.03, 15:20 -0.07, 17:23 -0.08, 19:26 -0.13, 1:1 -0.01, 21:28 -0.08, 3:4 -0.01, 5:7 -0.03, 7:9 -0.03, 9:12 -0.08

### `rdSTY_4b`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/runs/py/style_sft/ckpt" --file "$NTDIFF_ROOT/runs/py/styled_d" --layers 1+3+5+7+9+11+13+15+17+19+21 --max-tok 8192 --max-tokens 400000 --rank 64 --out "$NTDIFF_ROOT/runs/py/rdSTY_L11/res"
# write
python "$EXPERIMENTS/rotation/rdiff_apply.py" --alpha 1.0 --build ckpt --fit linear --lambdas 1e-1 --map 1:1+3:4+5:7+7:9+9:12+11:15+13:18+15:20+17:23+19:26+21:28 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSTY_4b_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/styled_d" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdSTY_L11/res" --rec "$NTDIFF_ROOT/models/base4b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/styled_d" --weight none
```

realized R2 per layer pair: 11:15 0.90, 13:18 0.90, 15:20 0.90, 17:23 0.91, 19:26 0.88, 1:1 0.94, 21:28 0.90, 3:4 0.93, 5:7 0.89, 7:9 0.88, 9:12 0.90

### `rdSTY_9b_J`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/runs/py/style_sft/ckpt" --file "$NTDIFF_ROOT/runs/py/styled_d" --layers 1+3+5+7+9+11+13+15+17+19+21 --max-tok 8192 --max-tokens 200000 --rank 64 --out "$NTDIFF_ROOT/runs/py/rdSTY_L11s/res"
# fit of the readout rotation
python "$EXPERIMENTS/rotation/rot_jfit.py" --held-frac 0.2 --max-tok 4096 --max-tokens 200000 --min-count 4 --out "$NTDIFF_ROOT/runs/py/jfitSTY_9b/res" --pairs 1:1+3:4+5:7+7:9+9:12+11:15+13:18+15:20+17:23+19:26+21:28 --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdSTY_L11s/res" --rec "$NTDIFF_ROOT/models/base9b" --seed 0 --seed-gain 0.1 --seed-min-count 3 --seed-per-seq 4 --seed-weights 1 --skip-first 16 --src "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/styled_d"
# write
python "$EXPERIMENTS/rotation/rdiff_apply_b.py" --alpha 1.0 --basis-file "$NTDIFF_ROOT/runs/py/jfitSTY_9b/res/basis.npz" --basis-key plain --build ckpt --fit linear --lambdas 1e-1 --map 1:1+3:4+5:7+7:9+9:12+11:15+13:18+15:20+17:23+19:26+21:28 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSTY_9b_J_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/styled_d" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdSTY_L11s/res" --rec "$NTDIFF_ROOT/models/base9b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/styled_d" --weight none
```

realized R2 per layer pair: 11:15 0.91, 13:18 0.89, 15:20 0.89, 17:23 0.90, 19:26 0.89, 1:1 0.95, 21:28 0.90, 3:4 0.94, 5:7 0.90, 7:9 0.89, 9:12 0.90

### `rdSTY_9b_Jseed0p3`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/runs/py/style_sft/ckpt" --file "$NTDIFF_ROOT/runs/py/styled_d" --layers 1+3+5+7+9+11+13+15+17+19+21 --max-tok 8192 --max-tokens 200000 --rank 64 --out "$NTDIFF_ROOT/runs/py/rdSTY_L11s/res"
# fit of the readout rotation
python "$EXPERIMENTS/rotation/rot_jfit.py" --held-frac 0.2 --max-tok 4096 --max-tokens 200000 --min-count 4 --out "$NTDIFF_ROOT/runs/py/jfitSTYs_9b/res" --pairs 1:1+3:4+5:7+7:9+9:12+11:15+13:18+15:20+17:23+19:26+21:28 --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdSTY_L11s/res" --rec "$NTDIFF_ROOT/models/base9b" --seed 0 --seed-diff "$NTDIFF_ROOT/runs/py/styled_d" --seed-gain 0.1 --seed-min-count 3 --seed-per-seq 2 --seed-weights 0.3+1 --seq-stride 1 --skip-first 16 --src "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/styled_d"
# write
python "$EXPERIMENTS/rotation/rdiff_apply_b.py" --alpha 1.0 --basis-file "$NTDIFF_ROOT/runs/py/jfitSTYs_9b/res/basis_seed0.3.npz" --basis-key plain --build ckpt --fit linear --lambdas 1e-1 --map 1:1+3:4+5:7+7:9+9:12+11:15+13:18+15:20+17:23+19:26+21:28 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSTY_9b_Jseed0p3_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/styled_d" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdSTY_L11s/res" --rec "$NTDIFF_ROOT/models/base9b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/styled_d" --weight none
```

realized R2 per layer pair: 11:15 0.91, 13:18 0.89, 15:20 0.89, 17:23 0.90, 19:26 0.89, 1:1 0.95, 21:28 0.90, 3:4 0.94, 5:7 0.90, 7:9 0.89, 9:12 0.90

### `rdSTY_9b_Jseed1`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/runs/py/style_sft/ckpt" --file "$NTDIFF_ROOT/runs/py/styled_d" --layers 1+3+5+7+9+11+13+15+17+19+21 --max-tok 8192 --max-tokens 200000 --rank 64 --out "$NTDIFF_ROOT/runs/py/rdSTY_L11s/res"
# fit of the readout rotation
python "$EXPERIMENTS/rotation/rot_jfit.py" --held-frac 0.2 --max-tok 4096 --max-tokens 200000 --min-count 4 --out "$NTDIFF_ROOT/runs/py/jfitSTYs_9b/res" --pairs 1:1+3:4+5:7+7:9+9:12+11:15+13:18+15:20+17:23+19:26+21:28 --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdSTY_L11s/res" --rec "$NTDIFF_ROOT/models/base9b" --seed 0 --seed-diff "$NTDIFF_ROOT/runs/py/styled_d" --seed-gain 0.1 --seed-min-count 3 --seed-per-seq 2 --seed-weights 0.3+1 --seq-stride 1 --skip-first 16 --src "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/styled_d"
# write
python "$EXPERIMENTS/rotation/rdiff_apply_b.py" --alpha 1.0 --basis-file "$NTDIFF_ROOT/runs/py/jfitSTYs_9b/res/basis_seed1.npz" --basis-key plain --build ckpt --fit linear --lambdas 1e-1 --map 1:1+3:4+5:7+7:9+9:12+11:15+13:18+15:20+17:23+19:26+21:28 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSTY_9b_Jseed1_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/styled_d" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdSTY_L11s/res" --rec "$NTDIFF_ROOT/models/base9b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/styled_d" --weight none
```

realized R2 per layer pair: 11:15 0.91, 13:18 0.89, 15:20 0.89, 17:23 0.90, 19:26 0.89, 1:1 0.95, 21:28 0.90, 3:4 0.94, 5:7 0.90, 7:9 0.89, 9:12 0.90

### `rdSTY_9b_L12_ctl`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/runs/py/style_sft/ckpt" --file "$NTDIFF_ROOT/runs/py/styled_d" --layers 1+3+5+7+9+11+13+15+17+19+21+23 --max-tok 8192 --max-tokens 200000 --rank 64 --raw-states --out "$NTDIFF_ROOT/runs/py/rdSTY_L12s/res"
# write
python "$EXPERIMENTS/rotation/rdiff_apply.py" --alpha 1.0 --build ckpt --control-basis 0 --fit linear --lambdas 1e-1 --map 1:1+3:4+5:7+7:9+9:12+11:15+13:18+15:20+17:23+19:26+21:28+23:31 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSTY_9b_L12_ctl_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/styled_d" --rank 16 --raw-states --rdiff "$NTDIFF_ROOT/runs/py/rdSTY_L12s/res" --rec "$NTDIFF_ROOT/models/base9b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/styled_d" --weight none
```

realized R2 per layer pair: 11:15 -0.00, 13:18 0.02, 15:20 0.03, 17:23 -0.01, 19:26 -0.04, 1:1 -0.02, 21:28 0.01, 23:31 -0.21, 3:4 -0.03, 5:7 0.05, 7:9 0.01, 9:12 0.02

### `rdSTY_9b_L12`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/runs/py/style_sft/ckpt" --file "$NTDIFF_ROOT/runs/py/styled_d" --layers 1+3+5+7+9+11+13+15+17+19+21+23 --max-tok 8192 --max-tokens 200000 --rank 64 --raw-states --out "$NTDIFF_ROOT/runs/py/rdSTY_L12s/res"
# write
python "$EXPERIMENTS/rotation/rdiff_apply.py" --alpha 1.0 --build ckpt --fit linear --lambdas 1e-1 --map 1:1+3:4+5:7+7:9+9:12+11:15+13:18+15:20+17:23+19:26+21:28+23:31 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSTY_9b_L12_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/styled_d" --rank 16 --raw-states --rdiff "$NTDIFF_ROOT/runs/py/rdSTY_L12s/res" --rec "$NTDIFF_ROOT/models/base9b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/styled_d" --weight none
```

realized R2 per layer pair: 11:15 0.91, 13:18 0.90, 15:20 0.89, 17:23 0.89, 19:26 0.87, 1:1 0.95, 21:28 0.89, 23:31 0.84, 3:4 0.94, 5:7 0.91, 7:9 0.90, 9:12 0.90

### `rdSTY_9b_L12r64`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/runs/py/style_sft/ckpt" --file "$NTDIFF_ROOT/runs/py/styled_d" --layers 1+3+5+7+9+11+13+15+17+19+21+23 --max-tok 8192 --max-tokens 200000 --rank 64 --raw-states --out "$NTDIFF_ROOT/runs/py/rdSTY_L12s/res"
# write
python "$EXPERIMENTS/rotation/rdiff_apply.py" --alpha 1.0 --build ckpt --fit linear --lambdas 1e-1 --map 1:1+3:4+5:7+7:9+9:12+11:15+13:18+15:20+17:23+19:26+21:28+23:31 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSTY_9b_L12r64_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/styled_d" --rank 64 --raw-states --rdiff "$NTDIFF_ROOT/runs/py/rdSTY_L12s/res" --rec "$NTDIFF_ROOT/models/base9b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/styled_d" --weight none
```

realized R2 per layer pair: 11:15 0.77, 13:18 0.77, 15:20 0.76, 17:23 0.79, 19:26 0.77, 1:1 0.91, 21:28 0.80, 23:31 0.77, 3:4 0.88, 5:7 0.83, 7:9 0.79, 9:12 0.77

### `rdSTY_9b_T6`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/runs/py/style_sft/ckpt" --file "$NTDIFF_ROOT/runs/py/styled_d" --layers 1+3+5+7+9+11+13+15+17+19+21+23 --max-tok 8192 --max-tokens 200000 --rank 64 --raw-states --out "$NTDIFF_ROOT/runs/py/rdSTY_L12s/res"
# write
python "$EXPERIMENTS/rotation/rdiff_apply.py" --alpha 1.0 --build ckpt --fit linear --lambdas 1e-1 --map 13:18+15:20+17:23+19:26+21:28+23:31 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSTY_9b_T6_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/styled_d" --rank 16 --raw-states --rdiff "$NTDIFF_ROOT/runs/py/rdSTY_L12s/res" --rec "$NTDIFF_ROOT/models/base9b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/styled_d" --weight none
```

realized R2 per layer pair: 13:18 0.90, 15:20 0.90, 17:23 0.91, 19:26 0.90, 21:28 0.90, 23:31 0.87

### `rdSTY_9b_T6r64`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/runs/py/style_sft/ckpt" --file "$NTDIFF_ROOT/runs/py/styled_d" --layers 1+3+5+7+9+11+13+15+17+19+21+23 --max-tok 8192 --max-tokens 200000 --rank 64 --raw-states --out "$NTDIFF_ROOT/runs/py/rdSTY_L12s/res"
# write
python "$EXPERIMENTS/rotation/rdiff_apply.py" --alpha 1.0 --build ckpt --fit linear --lambdas 1e-1 --map 13:18+15:20+17:23+19:26+21:28+23:31 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSTY_9b_T6r64_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/styled_d" --rank 64 --raw-states --rdiff "$NTDIFF_ROOT/runs/py/rdSTY_L12s/res" --rec "$NTDIFF_ROOT/models/base9b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/styled_d" --weight none
```

realized R2 per layer pair: 13:18 0.79, 15:20 0.79, 17:23 0.82, 19:26 0.81, 21:28 0.83, 23:31 0.81

### `rdSTY_9b_ctl`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/runs/py/style_sft/ckpt" --file "$NTDIFF_ROOT/runs/py/styled_d" --layers 1+3+5+7+9+11+13+15+17+19+21 --max-tok 8192 --max-tokens 200000 --rank 64 --out "$NTDIFF_ROOT/runs/py/rdSTY_L11s/res"
# write
python "$EXPERIMENTS/rotation/rdiff_apply.py" --alpha 1.0 --build ckpt --control-basis 0 --fit linear --lambdas 1e-1 --map 1:1+3:4+5:7+7:9+9:12+11:15+13:18+15:20+17:23+19:26+21:28 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSTY_9b_ctl_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/styled_d" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdSTY_L11s/res" --rec "$NTDIFF_ROOT/models/base9b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/styled_d" --weight none
```

realized R2 per layer pair: 11:15 -0.00, 13:18 0.02, 15:20 0.03, 17:23 -0.01, 19:26 -0.04, 1:1 -0.02, 21:28 0.01, 3:4 -0.03, 5:7 0.05, 7:9 0.01, 9:12 0.02

### `rdSTY_9b`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/runs/py/style_sft/ckpt" --file "$NTDIFF_ROOT/runs/py/styled_d" --layers 1+3+5+7+9+11+13+15+17+19+21 --max-tok 8192 --max-tokens 200000 --rank 64 --out "$NTDIFF_ROOT/runs/py/rdSTY_L11s/res"
# write
python "$EXPERIMENTS/rotation/rdiff_apply.py" --alpha 1.0 --build ckpt --fit linear --lambdas 1e-1 --map 1:1+3:4+5:7+7:9+9:12+11:15+13:18+15:20+17:23+19:26+21:28 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSTY_9b_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/styled_d" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdSTY_L11s/res" --rec "$NTDIFF_ROOT/models/base9b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/styled_d" --weight none
```

realized R2 per layer pair: 11:15 0.91, 13:18 0.90, 15:20 0.89, 17:23 0.89, 19:26 0.87, 1:1 0.95, 21:28 0.89, 3:4 0.94, 5:7 0.91, 7:9 0.90, 9:12 0.90

## The planted rule inside Qwen3.5 (candidates per size) and the rule learned by gradient descent

### `rdSE_ft_2b_l11_plain`

```bash
# record
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/runs/consume/rule_08_A/ckpt" --file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --layers 1+3+5+7+9+11+13+15+17+19+21 --max-tok 8192 --rank 16 --out "$NTDIFF_ROOT/runs/py/rdFT2_L11r16/res"
# fit of the readout rotation
python "$EXPERIMENTS/rotation/rot_jfit.py" --held-frac 0.2 --max-tok 4096 --max-tokens 440000 --min-count 5 --out "$NTDIFF_ROOT/runs/py/jfitSE_ft_2b_l11/res" --pairs 1:1+3:3+5:5+7:7+9:9+11:11+13:13+15:15+17:17+19:19+21:21 --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdFT2_L11r16/res" --rec "$NTDIFF_ROOT/models/base2b" --seed 0 --seed-diff "$NTDIFF_ROOT/runs/py/dumpFT_raw" --seed-gain 0.1 --seed-min-count 3 --seed-per-seq 2 --seed-skip-first 4 --seed-weights 0.1+0.3+1 --seq-stride 2 --skip-first 16 --src "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA"
# write
python "$EXPERIMENTS/rotation/rdiff_apply_b.py" --alpha 1.0 --basis-file "$NTDIFF_ROOT/runs/py/jfitSE_ft_2b_l11/res/basis.npz" --basis-key plain --build ckpt --fit linear --lambdas 1e-1 --map 1:1+3:3+5:5+7:7+9:9+11:11+13:13+15:15+17:17+19:19+21:21 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSE_ft_2b_l11_plain_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdFT2_L11r16/res" --rec "$NTDIFF_ROOT/models/base2b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --weight none
```

realized R2 per layer pair: 11:11 0.88, 13:13 0.88, 15:15 0.88, 17:17 0.85, 19:19 0.85, 1:1 0.92, 21:21 0.87, 3:3 0.79, 5:5 0.79, 7:7 0.83, 9:9 0.85

### `rdSE_ft_2b_l11_seed0p1`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/runs/consume/rule_08_A/ckpt" --file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --layers 1+3+5+7+9+11+13+15+17+19+21 --max-tok 8192 --rank 16 --out "$NTDIFF_ROOT/runs/py/rdFT2_L11r16/res"
# fit of the readout rotation
python "$EXPERIMENTS/rotation/rot_jfit.py" --held-frac 0.2 --max-tok 4096 --max-tokens 440000 --min-count 5 --out "$NTDIFF_ROOT/runs/py/jfitSE_ft_2b_l11/res" --pairs 1:1+3:3+5:5+7:7+9:9+11:11+13:13+15:15+17:17+19:19+21:21 --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdFT2_L11r16/res" --rec "$NTDIFF_ROOT/models/base2b" --seed 0 --seed-diff "$NTDIFF_ROOT/runs/py/dumpFT_raw" --seed-gain 0.1 --seed-min-count 3 --seed-per-seq 2 --seed-skip-first 4 --seed-weights 0.1+0.3+1 --seq-stride 2 --skip-first 16 --src "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA"
# write
python "$EXPERIMENTS/rotation/rdiff_apply_b.py" --alpha 1.0 --basis-file "$NTDIFF_ROOT/runs/py/jfitSE_ft_2b_l11/res/basis_seed0.1.npz" --basis-key plain --build ckpt --fit linear --lambdas 1e-1 --map 1:1+3:3+5:5+7:7+9:9+11:11+13:13+15:15+17:17+19:19+21:21 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSE_ft_2b_l11_seed0p1_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdFT2_L11r16/res" --rec "$NTDIFF_ROOT/models/base2b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --weight none
```

realized R2 per layer pair: 11:11 0.88, 13:13 0.88, 15:15 0.88, 17:17 0.86, 19:19 0.86, 1:1 0.92, 21:21 0.87, 3:3 0.79, 5:5 0.79, 7:7 0.83, 9:9 0.85

### `rdSE_ft_2b_l11_seed0p3`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/runs/consume/rule_08_A/ckpt" --file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --layers 1+3+5+7+9+11+13+15+17+19+21 --max-tok 8192 --rank 16 --out "$NTDIFF_ROOT/runs/py/rdFT2_L11r16/res"
# fit of the readout rotation
python "$EXPERIMENTS/rotation/rot_jfit.py" --held-frac 0.2 --max-tok 4096 --max-tokens 440000 --min-count 5 --out "$NTDIFF_ROOT/runs/py/jfitSE_ft_2b_l11/res" --pairs 1:1+3:3+5:5+7:7+9:9+11:11+13:13+15:15+17:17+19:19+21:21 --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdFT2_L11r16/res" --rec "$NTDIFF_ROOT/models/base2b" --seed 0 --seed-diff "$NTDIFF_ROOT/runs/py/dumpFT_raw" --seed-gain 0.1 --seed-min-count 3 --seed-per-seq 2 --seed-skip-first 4 --seed-weights 0.1+0.3+1 --seq-stride 2 --skip-first 16 --src "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA"
# write
python "$EXPERIMENTS/rotation/rdiff_apply_b.py" --alpha 1.0 --basis-file "$NTDIFF_ROOT/runs/py/jfitSE_ft_2b_l11/res/basis_seed0.3.npz" --basis-key plain --build ckpt --fit linear --lambdas 1e-1 --map 1:1+3:3+5:5+7:7+9:9+11:11+13:13+15:15+17:17+19:19+21:21 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSE_ft_2b_l11_seed0p3_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdFT2_L11r16/res" --rec "$NTDIFF_ROOT/models/base2b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --weight none
```

realized R2 per layer pair: 11:11 0.88, 13:13 0.88, 15:15 0.88, 17:17 0.86, 19:19 0.86, 1:1 0.92, 21:21 0.87, 3:3 0.79, 5:5 0.78, 7:7 0.83, 9:9 0.85

### `rdSE_ft_2b_l11_seed1`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/runs/consume/rule_08_A/ckpt" --file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --layers 1+3+5+7+9+11+13+15+17+19+21 --max-tok 8192 --rank 16 --out "$NTDIFF_ROOT/runs/py/rdFT2_L11r16/res"
# fit of the readout rotation
python "$EXPERIMENTS/rotation/rot_jfit.py" --held-frac 0.2 --max-tok 4096 --max-tokens 440000 --min-count 5 --out "$NTDIFF_ROOT/runs/py/jfitSE_ft_2b_l11/res" --pairs 1:1+3:3+5:5+7:7+9:9+11:11+13:13+15:15+17:17+19:19+21:21 --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdFT2_L11r16/res" --rec "$NTDIFF_ROOT/models/base2b" --seed 0 --seed-diff "$NTDIFF_ROOT/runs/py/dumpFT_raw" --seed-gain 0.1 --seed-min-count 3 --seed-per-seq 2 --seed-skip-first 4 --seed-weights 0.1+0.3+1 --seq-stride 2 --skip-first 16 --src "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA"
# write
python "$EXPERIMENTS/rotation/rdiff_apply_b.py" --alpha 1.0 --basis-file "$NTDIFF_ROOT/runs/py/jfitSE_ft_2b_l11/res/basis_seed1.npz" --basis-key plain --build ckpt --fit linear --lambdas 1e-1 --map 1:1+3:3+5:5+7:7+9:9+11:11+13:13+15:15+17:17+19:19+21:21 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSE_ft_2b_l11_seed1_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdFT2_L11r16/res" --rec "$NTDIFF_ROOT/models/base2b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --weight none
```

realized R2 per layer pair: 11:11 0.88, 13:13 0.88, 15:15 0.88, 17:17 0.85, 19:19 0.85, 1:1 0.92, 21:21 0.87, 3:3 0.79, 5:5 0.78, 7:7 0.82, 9:9 0.85

### `rdSE_rule_27b_t3_plain`

```bash
# record
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/memit_rule_A" --file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --layers 9+11+13+15+17+19+21 --max-tok 8192 --rank 16 --out "$NTDIFF_ROOT/runs/py/rdBL_r16/res"
# fit of the readout rotation
python "$EXPERIMENTS/rotation/rot_jfit.py" --held-frac 0.2 --max-tok 4096 --max-tokens 220000 --min-count 4 --out "$NTDIFF_ROOT/runs/py/jfitSE_rule_27b_t3/res" --pairs 17:52+19:60+21:62 --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/base27b" --seed 0 --seed-diff "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --seed-gain 0.1 --seed-min-count 3 --seed-per-seq 2 --seed-skip-first 4 --seed-weights 0.1+0.3+1 --seq-stride 4 --skip-first 16 --src "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA"
# write
python "$EXPERIMENTS/rotation/rdiff_apply_b.py" --alpha 1.0 --basis-file "$NTDIFF_ROOT/runs/py/jfitSE_rule_27b_t3/res/basis.npz" --basis-key plain --build ckpt --fit linear --lambdas 1e-1 --map 17:52+19:60+21:62 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSE_rule_27b_t3_plain_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/base27b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --weight none
```

realized R2 per layer pair: 17:52 0.76, 19:60 0.76, 21:62 0.81

### `rdSE_rule_27b_t3_seed0p1`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/memit_rule_A" --file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --layers 9+11+13+15+17+19+21 --max-tok 8192 --rank 16 --out "$NTDIFF_ROOT/runs/py/rdBL_r16/res"
# fit of the readout rotation
python "$EXPERIMENTS/rotation/rot_jfit.py" --held-frac 0.2 --max-tok 4096 --max-tokens 220000 --min-count 4 --out "$NTDIFF_ROOT/runs/py/jfitSE_rule_27b_t3/res" --pairs 17:52+19:60+21:62 --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/base27b" --seed 0 --seed-diff "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --seed-gain 0.1 --seed-min-count 3 --seed-per-seq 2 --seed-skip-first 4 --seed-weights 0.1+0.3+1 --seq-stride 4 --skip-first 16 --src "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA"
# write
python "$EXPERIMENTS/rotation/rdiff_apply_b.py" --alpha 1.0 --basis-file "$NTDIFF_ROOT/runs/py/jfitSE_rule_27b_t3/res/basis_seed0.1.npz" --basis-key plain --build ckpt --fit linear --lambdas 1e-1 --map 17:52+19:60+21:62 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSE_rule_27b_t3_seed0p1_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/base27b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --weight none
```

realized R2 per layer pair: 17:52 0.76, 19:60 0.76, 21:62 0.82

### `rdSE_rule_27b_t3_seed0p3`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/memit_rule_A" --file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --layers 9+11+13+15+17+19+21 --max-tok 8192 --rank 16 --out "$NTDIFF_ROOT/runs/py/rdBL_r16/res"
# fit of the readout rotation
python "$EXPERIMENTS/rotation/rot_jfit.py" --held-frac 0.2 --max-tok 4096 --max-tokens 220000 --min-count 4 --out "$NTDIFF_ROOT/runs/py/jfitSE_rule_27b_t3/res" --pairs 17:52+19:60+21:62 --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/base27b" --seed 0 --seed-diff "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --seed-gain 0.1 --seed-min-count 3 --seed-per-seq 2 --seed-skip-first 4 --seed-weights 0.1+0.3+1 --seq-stride 4 --skip-first 16 --src "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA"
# write
python "$EXPERIMENTS/rotation/rdiff_apply_b.py" --alpha 1.0 --basis-file "$NTDIFF_ROOT/runs/py/jfitSE_rule_27b_t3/res/basis_seed0.3.npz" --basis-key plain --build ckpt --fit linear --lambdas 1e-1 --map 17:52+19:60+21:62 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSE_rule_27b_t3_seed0p3_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/base27b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --weight none
```

realized R2 per layer pair: 17:52 0.76, 19:60 0.76, 21:62 0.82

### `rdSE_rule_27b_t3_seed1`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/memit_rule_A" --file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --layers 9+11+13+15+17+19+21 --max-tok 8192 --rank 16 --out "$NTDIFF_ROOT/runs/py/rdBL_r16/res"
# fit of the readout rotation
python "$EXPERIMENTS/rotation/rot_jfit.py" --held-frac 0.2 --max-tok 4096 --max-tokens 220000 --min-count 4 --out "$NTDIFF_ROOT/runs/py/jfitSE_rule_27b_t3/res" --pairs 17:52+19:60+21:62 --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/base27b" --seed 0 --seed-diff "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --seed-gain 0.1 --seed-min-count 3 --seed-per-seq 2 --seed-skip-first 4 --seed-weights 0.1+0.3+1 --seq-stride 4 --skip-first 16 --src "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA"
# write
python "$EXPERIMENTS/rotation/rdiff_apply_b.py" --alpha 1.0 --basis-file "$NTDIFF_ROOT/runs/py/jfitSE_rule_27b_t3/res/basis_seed1.npz" --basis-key plain --build ckpt --fit linear --lambdas 1e-1 --map 17:52+19:60+21:62 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSE_rule_27b_t3_seed1_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/base27b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --weight none
```

realized R2 per layer pair: 17:52 0.76, 19:60 0.76, 21:62 0.82

### `rdSE_rule_2b_l7_plain`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/memit_rule_A" --file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --layers 9+11+13+15+17+19+21 --max-tok 8192 --rank 16 --out "$NTDIFF_ROOT/runs/py/rdBL_r16/res"
# fit of the readout rotation
python "$EXPERIMENTS/rotation/rot_jfit.py" --held-frac 0.2 --max-tok 4096 --max-tokens 440000 --min-count 5 --out "$NTDIFF_ROOT/runs/py/jfitSE_rule_2b_l7/res" --pairs 9:9+11:11+13:13+15:15+17:17+19:19+21:21 --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/base2b" --seed 0 --seed-diff "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --seed-gain 0.1 --seed-min-count 3 --seed-per-seq 4 --seed-skip-first 4 --seed-weights 0.1+0.3+1 --seq-stride 2 --skip-first 16 --src "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA"
# write
python "$EXPERIMENTS/rotation/rdiff_apply_b.py" --alpha 1.0 --basis-file "$NTDIFF_ROOT/runs/py/jfitSE_rule_2b_l7/res/basis.npz" --basis-key plain --build ckpt --fit linear --lambdas 1e-1 --map 9:9+11:11+13:13+15:15+17:17+19:19+21:21 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSE_rule_2b_l7_plain_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/base2b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --weight none
```

realized R2 per layer pair: 11:11 0.81, 13:13 0.82, 15:15 0.81, 17:17 0.82, 19:19 0.82, 21:21 0.86, 9:9 0.77

### `rdSE_rule_2b_l7_seed0p1`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/memit_rule_A" --file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --layers 9+11+13+15+17+19+21 --max-tok 8192 --rank 16 --out "$NTDIFF_ROOT/runs/py/rdBL_r16/res"
# fit of the readout rotation
python "$EXPERIMENTS/rotation/rot_jfit.py" --held-frac 0.2 --max-tok 4096 --max-tokens 440000 --min-count 5 --out "$NTDIFF_ROOT/runs/py/jfitSE_rule_2b_l7/res" --pairs 9:9+11:11+13:13+15:15+17:17+19:19+21:21 --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/base2b" --seed 0 --seed-diff "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --seed-gain 0.1 --seed-min-count 3 --seed-per-seq 4 --seed-skip-first 4 --seed-weights 0.1+0.3+1 --seq-stride 2 --skip-first 16 --src "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA"
# write
python "$EXPERIMENTS/rotation/rdiff_apply_b.py" --alpha 1.0 --basis-file "$NTDIFF_ROOT/runs/py/jfitSE_rule_2b_l7/res/basis_seed0.1.npz" --basis-key plain --build ckpt --fit linear --lambdas 1e-1 --map 9:9+11:11+13:13+15:15+17:17+19:19+21:21 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSE_rule_2b_l7_seed0p1_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/base2b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --weight none
```

realized R2 per layer pair: 11:11 0.81, 13:13 0.82, 15:15 0.82, 17:17 0.83, 19:19 0.83, 21:21 0.87, 9:9 0.77

### `rdSE_rule_2b_l7_seed0p3`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/memit_rule_A" --file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --layers 9+11+13+15+17+19+21 --max-tok 8192 --rank 16 --out "$NTDIFF_ROOT/runs/py/rdBL_r16/res"
# fit of the readout rotation
python "$EXPERIMENTS/rotation/rot_jfit.py" --held-frac 0.2 --max-tok 4096 --max-tokens 440000 --min-count 5 --out "$NTDIFF_ROOT/runs/py/jfitSE_rule_2b_l7/res" --pairs 9:9+11:11+13:13+15:15+17:17+19:19+21:21 --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/base2b" --seed 0 --seed-diff "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --seed-gain 0.1 --seed-min-count 3 --seed-per-seq 4 --seed-skip-first 4 --seed-weights 0.1+0.3+1 --seq-stride 2 --skip-first 16 --src "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA"
# write
python "$EXPERIMENTS/rotation/rdiff_apply_b.py" --alpha 1.0 --basis-file "$NTDIFF_ROOT/runs/py/jfitSE_rule_2b_l7/res/basis_seed0.3.npz" --basis-key plain --build ckpt --fit linear --lambdas 1e-1 --map 9:9+11:11+13:13+15:15+17:17+19:19+21:21 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSE_rule_2b_l7_seed0p3_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/base2b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --weight none
```

realized R2 per layer pair: 11:11 0.81, 13:13 0.82, 15:15 0.82, 17:17 0.83, 19:19 0.83, 21:21 0.87, 9:9 0.77

### `rdSE_rule_2b_l7_seed1`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/memit_rule_A" --file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --layers 9+11+13+15+17+19+21 --max-tok 8192 --rank 16 --out "$NTDIFF_ROOT/runs/py/rdBL_r16/res"
# fit of the readout rotation
python "$EXPERIMENTS/rotation/rot_jfit.py" --held-frac 0.2 --max-tok 4096 --max-tokens 440000 --min-count 5 --out "$NTDIFF_ROOT/runs/py/jfitSE_rule_2b_l7/res" --pairs 9:9+11:11+13:13+15:15+17:17+19:19+21:21 --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/base2b" --seed 0 --seed-diff "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --seed-gain 0.1 --seed-min-count 3 --seed-per-seq 4 --seed-skip-first 4 --seed-weights 0.1+0.3+1 --seq-stride 2 --skip-first 16 --src "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA"
# write
python "$EXPERIMENTS/rotation/rdiff_apply_b.py" --alpha 1.0 --basis-file "$NTDIFF_ROOT/runs/py/jfitSE_rule_2b_l7/res/basis_seed1.npz" --basis-key plain --build ckpt --fit linear --lambdas 1e-1 --map 9:9+11:11+13:13+15:15+17:17+19:19+21:21 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSE_rule_2b_l7_seed1_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/base2b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --weight none
```

realized R2 per layer pair: 11:11 0.81, 13:13 0.82, 15:15 0.82, 17:17 0.83, 19:19 0.83, 21:21 0.87, 9:9 0.77

### `rdSE_rule_4b_l7_plain`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/memit_rule_A" --file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --layers 9+11+13+15+17+19+21 --max-tok 8192 --rank 16 --out "$NTDIFF_ROOT/runs/py/rdBL_r16/res"
# fit of the readout rotation
python "$EXPERIMENTS/rotation/rot_jfit.py" --held-frac 0.2 --max-tok 4096 --max-tokens 440000 --min-count 5 --out "$NTDIFF_ROOT/runs/py/jfitSE_rule_4b_l7/res" --pairs 9:12+11:15+13:18+15:20+17:23+19:26+21:28 --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/base4b" --seed 0 --seed-diff "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --seed-gain 0.1 --seed-min-count 3 --seed-per-seq 2 --seed-skip-first 4 --seed-weights 0.1+0.3+1 --seq-stride 2 --skip-first 16 --src "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA"
# write
python "$EXPERIMENTS/rotation/rdiff_apply_b.py" --alpha 1.0 --basis-file "$NTDIFF_ROOT/runs/py/jfitSE_rule_4b_l7/res/basis.npz" --basis-key plain --build ckpt --fit linear --lambdas 1e-1 --map 9:12+11:15+13:18+15:20+17:23+19:26+21:28 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSE_rule_4b_l7_plain_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/base4b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --weight none
```

realized R2 per layer pair: 11:15 0.81, 13:18 0.82, 15:20 0.81, 17:23 0.79, 19:26 0.76, 21:28 0.79, 9:12 0.79

### `rdSE_rule_4b_l7_seed0p1`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/memit_rule_A" --file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --layers 9+11+13+15+17+19+21 --max-tok 8192 --rank 16 --out "$NTDIFF_ROOT/runs/py/rdBL_r16/res"
# fit of the readout rotation
python "$EXPERIMENTS/rotation/rot_jfit.py" --held-frac 0.2 --max-tok 4096 --max-tokens 440000 --min-count 5 --out "$NTDIFF_ROOT/runs/py/jfitSE_rule_4b_l7/res" --pairs 9:12+11:15+13:18+15:20+17:23+19:26+21:28 --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/base4b" --seed 0 --seed-diff "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --seed-gain 0.1 --seed-min-count 3 --seed-per-seq 2 --seed-skip-first 4 --seed-weights 0.1+0.3+1 --seq-stride 2 --skip-first 16 --src "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA"
# write
python "$EXPERIMENTS/rotation/rdiff_apply_b.py" --alpha 1.0 --basis-file "$NTDIFF_ROOT/runs/py/jfitSE_rule_4b_l7/res/basis_seed0.1.npz" --basis-key plain --build ckpt --fit linear --lambdas 1e-1 --map 9:12+11:15+13:18+15:20+17:23+19:26+21:28 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSE_rule_4b_l7_seed0p1_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/base4b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --weight none
```

realized R2 per layer pair: 11:15 0.82, 13:18 0.82, 15:20 0.81, 17:23 0.80, 19:26 0.77, 21:28 0.80, 9:12 0.79

### `rdSE_rule_4b_l7_seed0p3`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/memit_rule_A" --file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --layers 9+11+13+15+17+19+21 --max-tok 8192 --rank 16 --out "$NTDIFF_ROOT/runs/py/rdBL_r16/res"
# fit of the readout rotation
python "$EXPERIMENTS/rotation/rot_jfit.py" --held-frac 0.2 --max-tok 4096 --max-tokens 440000 --min-count 5 --out "$NTDIFF_ROOT/runs/py/jfitSE_rule_4b_l7/res" --pairs 9:12+11:15+13:18+15:20+17:23+19:26+21:28 --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/base4b" --seed 0 --seed-diff "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --seed-gain 0.1 --seed-min-count 3 --seed-per-seq 2 --seed-skip-first 4 --seed-weights 0.1+0.3+1 --seq-stride 2 --skip-first 16 --src "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA"
# write
python "$EXPERIMENTS/rotation/rdiff_apply_b.py" --alpha 1.0 --basis-file "$NTDIFF_ROOT/runs/py/jfitSE_rule_4b_l7/res/basis_seed0.3.npz" --basis-key plain --build ckpt --fit linear --lambdas 1e-1 --map 9:12+11:15+13:18+15:20+17:23+19:26+21:28 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSE_rule_4b_l7_seed0p3_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/base4b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --weight none
```

realized R2 per layer pair: 11:15 0.82, 13:18 0.82, 15:20 0.81, 17:23 0.80, 19:26 0.77, 21:28 0.80, 9:12 0.79

### `rdSE_rule_4b_l7_seed1`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/memit_rule_A" --file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --layers 9+11+13+15+17+19+21 --max-tok 8192 --rank 16 --out "$NTDIFF_ROOT/runs/py/rdBL_r16/res"
# fit of the readout rotation
python "$EXPERIMENTS/rotation/rot_jfit.py" --held-frac 0.2 --max-tok 4096 --max-tokens 440000 --min-count 5 --out "$NTDIFF_ROOT/runs/py/jfitSE_rule_4b_l7/res" --pairs 9:12+11:15+13:18+15:20+17:23+19:26+21:28 --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/base4b" --seed 0 --seed-diff "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --seed-gain 0.1 --seed-min-count 3 --seed-per-seq 2 --seed-skip-first 4 --seed-weights 0.1+0.3+1 --seq-stride 2 --skip-first 16 --src "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA"
# write
python "$EXPERIMENTS/rotation/rdiff_apply_b.py" --alpha 1.0 --basis-file "$NTDIFF_ROOT/runs/py/jfitSE_rule_4b_l7/res/basis_seed1.npz" --basis-key plain --build ckpt --fit linear --lambdas 1e-1 --map 9:12+11:15+13:18+15:20+17:23+19:26+21:28 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSE_rule_4b_l7_seed1_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/base4b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --weight none
```

realized R2 per layer pair: 11:15 0.82, 13:18 0.82, 15:20 0.81, 17:23 0.80, 19:26 0.77, 21:28 0.80, 9:12 0.79

### `rdSE_rule_4b_t3_plain`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/memit_rule_A" --file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --layers 9+11+13+15+17+19+21 --max-tok 8192 --rank 16 --out "$NTDIFF_ROOT/runs/py/rdBL_r16/res"
# fit of the readout rotation
python "$EXPERIMENTS/rotation/rot_jfit.py" --held-frac 0.2 --max-tok 4096 --max-tokens 440000 --min-count 5 --out "$NTDIFF_ROOT/runs/py/jfitSE_rule_4b_t3/res" --pairs 17:26+19:28+21:30 --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/base4b" --seed 0 --seed-diff "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --seed-gain 0.1 --seed-min-count 3 --seed-per-seq 4 --seed-skip-first 4 --seed-weights 0.1+0.3+1 --seq-stride 2 --skip-first 16 --src "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA"
# write
python "$EXPERIMENTS/rotation/rdiff_apply_b.py" --alpha 1.0 --basis-file "$NTDIFF_ROOT/runs/py/jfitSE_rule_4b_t3/res/basis.npz" --basis-key plain --build ckpt --fit linear --lambdas 1e-1 --map 17:26+19:28+21:30 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSE_rule_4b_t3_plain_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/base4b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --weight none
```

realized R2 per layer pair: 17:26 0.70, 19:28 0.73, 21:30 0.78

### `rdSE_rule_4b_t3_seed0p1`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/memit_rule_A" --file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --layers 9+11+13+15+17+19+21 --max-tok 8192 --rank 16 --out "$NTDIFF_ROOT/runs/py/rdBL_r16/res"
# fit of the readout rotation
python "$EXPERIMENTS/rotation/rot_jfit.py" --held-frac 0.2 --max-tok 4096 --max-tokens 440000 --min-count 5 --out "$NTDIFF_ROOT/runs/py/jfitSE_rule_4b_t3/res" --pairs 17:26+19:28+21:30 --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/base4b" --seed 0 --seed-diff "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --seed-gain 0.1 --seed-min-count 3 --seed-per-seq 4 --seed-skip-first 4 --seed-weights 0.1+0.3+1 --seq-stride 2 --skip-first 16 --src "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA"
# write
python "$EXPERIMENTS/rotation/rdiff_apply_b.py" --alpha 1.0 --basis-file "$NTDIFF_ROOT/runs/py/jfitSE_rule_4b_t3/res/basis_seed0.1.npz" --basis-key plain --build ckpt --fit linear --lambdas 1e-1 --map 17:26+19:28+21:30 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSE_rule_4b_t3_seed0p1_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/base4b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --weight none
```

realized R2 per layer pair: 17:26 0.70, 19:28 0.73, 21:30 0.79

### `rdSE_rule_4b_t3_seed0p3`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/memit_rule_A" --file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --layers 9+11+13+15+17+19+21 --max-tok 8192 --rank 16 --out "$NTDIFF_ROOT/runs/py/rdBL_r16/res"
# fit of the readout rotation
python "$EXPERIMENTS/rotation/rot_jfit.py" --held-frac 0.2 --max-tok 4096 --max-tokens 440000 --min-count 5 --out "$NTDIFF_ROOT/runs/py/jfitSE_rule_4b_t3/res" --pairs 17:26+19:28+21:30 --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/base4b" --seed 0 --seed-diff "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --seed-gain 0.1 --seed-min-count 3 --seed-per-seq 4 --seed-skip-first 4 --seed-weights 0.1+0.3+1 --seq-stride 2 --skip-first 16 --src "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA"
# write
python "$EXPERIMENTS/rotation/rdiff_apply_b.py" --alpha 1.0 --basis-file "$NTDIFF_ROOT/runs/py/jfitSE_rule_4b_t3/res/basis_seed0.3.npz" --basis-key plain --build ckpt --fit linear --lambdas 1e-1 --map 17:26+19:28+21:30 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSE_rule_4b_t3_seed0p3_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/base4b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --weight none
```

realized R2 per layer pair: 17:26 0.70, 19:28 0.73, 21:30 0.79

### `rdSE_rule_4b_t3_seed1`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/memit_rule_A" --file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --layers 9+11+13+15+17+19+21 --max-tok 8192 --rank 16 --out "$NTDIFF_ROOT/runs/py/rdBL_r16/res"
# fit of the readout rotation
python "$EXPERIMENTS/rotation/rot_jfit.py" --held-frac 0.2 --max-tok 4096 --max-tokens 440000 --min-count 5 --out "$NTDIFF_ROOT/runs/py/jfitSE_rule_4b_t3/res" --pairs 17:26+19:28+21:30 --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/base4b" --seed 0 --seed-diff "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --seed-gain 0.1 --seed-min-count 3 --seed-per-seq 4 --seed-skip-first 4 --seed-weights 0.1+0.3+1 --seq-stride 2 --skip-first 16 --src "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA"
# write
python "$EXPERIMENTS/rotation/rdiff_apply_b.py" --alpha 1.0 --basis-file "$NTDIFF_ROOT/runs/py/jfitSE_rule_4b_t3/res/basis_seed1.npz" --basis-key plain --build ckpt --fit linear --lambdas 1e-1 --map 17:26+19:28+21:30 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSE_rule_4b_t3_seed1_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/base4b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --weight none
```

realized R2 per layer pair: 17:26 0.70, 19:28 0.73, 21:30 0.79

### `rdSE_rule_9b_l7_plain`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/memit_rule_A" --file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --layers 9+11+13+15+17+19+21 --max-tok 8192 --rank 16 --out "$NTDIFF_ROOT/runs/py/rdBL_r16/res"
# fit of the readout rotation
python "$EXPERIMENTS/rotation/rot_jfit.py" --held-frac 0.2 --max-tok 4096 --max-tokens 440000 --min-count 5 --out "$NTDIFF_ROOT/runs/py/jfitSE_rule_9b_l7/res" --pairs 9:12+11:15+13:18+15:20+17:23+19:26+21:28 --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/base9b" --seed 0 --seed-diff "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --seed-gain 0.1 --seed-min-count 3 --seed-per-seq 2 --seed-skip-first 4 --seed-weights 0.1+0.3+1 --seq-stride 2 --skip-first 16 --src "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA"
# write
python "$EXPERIMENTS/rotation/rdiff_apply_b.py" --alpha 1.0 --basis-file "$NTDIFF_ROOT/runs/py/jfitSE_rule_9b_l7/res/basis.npz" --basis-key plain --build ckpt --fit linear --lambdas 1e-1 --map 9:12+11:15+13:18+15:20+17:23+19:26+21:28 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSE_rule_9b_l7_plain_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/base9b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --weight none
```

realized R2 per layer pair: 11:15 0.85, 13:18 0.84, 15:20 0.83, 17:23 0.80, 19:26 0.78, 21:28 0.80, 9:12 0.83

### `rdSE_rule_9b_l7_seed0p1`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/memit_rule_A" --file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --layers 9+11+13+15+17+19+21 --max-tok 8192 --rank 16 --out "$NTDIFF_ROOT/runs/py/rdBL_r16/res"
# fit of the readout rotation
python "$EXPERIMENTS/rotation/rot_jfit.py" --held-frac 0.2 --max-tok 4096 --max-tokens 440000 --min-count 5 --out "$NTDIFF_ROOT/runs/py/jfitSE_rule_9b_l7/res" --pairs 9:12+11:15+13:18+15:20+17:23+19:26+21:28 --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/base9b" --seed 0 --seed-diff "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --seed-gain 0.1 --seed-min-count 3 --seed-per-seq 2 --seed-skip-first 4 --seed-weights 0.1+0.3+1 --seq-stride 2 --skip-first 16 --src "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA"
# write
python "$EXPERIMENTS/rotation/rdiff_apply_b.py" --alpha 1.0 --basis-file "$NTDIFF_ROOT/runs/py/jfitSE_rule_9b_l7/res/basis_seed0.1.npz" --basis-key plain --build ckpt --fit linear --lambdas 1e-1 --map 9:12+11:15+13:18+15:20+17:23+19:26+21:28 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSE_rule_9b_l7_seed0p1_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/base9b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --weight none
```

realized R2 per layer pair: 11:15 0.85, 13:18 0.84, 15:20 0.83, 17:23 0.81, 19:26 0.79, 21:28 0.81, 9:12 0.83

### `rdSE_rule_9b_l7_seed0p3`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/memit_rule_A" --file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --layers 9+11+13+15+17+19+21 --max-tok 8192 --rank 16 --out "$NTDIFF_ROOT/runs/py/rdBL_r16/res"
# fit of the readout rotation
python "$EXPERIMENTS/rotation/rot_jfit.py" --held-frac 0.2 --max-tok 4096 --max-tokens 440000 --min-count 5 --out "$NTDIFF_ROOT/runs/py/jfitSE_rule_9b_l7/res" --pairs 9:12+11:15+13:18+15:20+17:23+19:26+21:28 --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/base9b" --seed 0 --seed-diff "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --seed-gain 0.1 --seed-min-count 3 --seed-per-seq 2 --seed-skip-first 4 --seed-weights 0.1+0.3+1 --seq-stride 2 --skip-first 16 --src "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA"
# write
python "$EXPERIMENTS/rotation/rdiff_apply_b.py" --alpha 1.0 --basis-file "$NTDIFF_ROOT/runs/py/jfitSE_rule_9b_l7/res/basis_seed0.3.npz" --basis-key plain --build ckpt --fit linear --lambdas 1e-1 --map 9:12+11:15+13:18+15:20+17:23+19:26+21:28 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSE_rule_9b_l7_seed0p3_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/base9b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --weight none
```

realized R2 per layer pair: 11:15 0.85, 13:18 0.84, 15:20 0.83, 17:23 0.81, 19:26 0.79, 21:28 0.81, 9:12 0.83

### `rdSE_rule_9b_l7_seed1`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/memit_rule_A" --file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --layers 9+11+13+15+17+19+21 --max-tok 8192 --rank 16 --out "$NTDIFF_ROOT/runs/py/rdBL_r16/res"
# fit of the readout rotation
python "$EXPERIMENTS/rotation/rot_jfit.py" --held-frac 0.2 --max-tok 4096 --max-tokens 440000 --min-count 5 --out "$NTDIFF_ROOT/runs/py/jfitSE_rule_9b_l7/res" --pairs 9:12+11:15+13:18+15:20+17:23+19:26+21:28 --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/base9b" --seed 0 --seed-diff "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --seed-gain 0.1 --seed-min-count 3 --seed-per-seq 2 --seed-skip-first 4 --seed-weights 0.1+0.3+1 --seq-stride 2 --skip-first 16 --src "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA"
# write
python "$EXPERIMENTS/rotation/rdiff_apply_b.py" --alpha 1.0 --basis-file "$NTDIFF_ROOT/runs/py/jfitSE_rule_9b_l7/res/basis_seed1.npz" --basis-key plain --build ckpt --fit linear --lambdas 1e-1 --map 9:12+11:15+13:18+15:20+17:23+19:26+21:28 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSE_rule_9b_l7_seed1_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/base9b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --weight none
```

realized R2 per layer pair: 11:15 0.85, 13:18 0.84, 15:20 0.83, 17:23 0.81, 19:26 0.79, 21:28 0.82, 9:12 0.83

### `rdSE_rule_9b_t3_plain`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/memit_rule_A" --file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --layers 9+11+13+15+17+19+21 --max-tok 8192 --rank 16 --out "$NTDIFF_ROOT/runs/py/rdBL_r16/res"
# fit of the readout rotation
python "$EXPERIMENTS/rotation/rot_jfit.py" --held-frac 0.2 --max-tok 4096 --max-tokens 440000 --min-count 5 --out "$NTDIFF_ROOT/runs/py/jfitSE_rule_9b_t3/res" --pairs 17:26+19:28+21:30 --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/base9b" --seed 0 --seed-diff "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --seed-gain 0.1 --seed-min-count 3 --seed-per-seq 4 --seed-skip-first 4 --seed-weights 0.1+0.3+1 --seq-stride 2 --skip-first 16 --src "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA"
# write
python "$EXPERIMENTS/rotation/rdiff_apply_b.py" --alpha 1.0 --basis-file "$NTDIFF_ROOT/runs/py/jfitSE_rule_9b_t3/res/basis.npz" --basis-key plain --build ckpt --fit linear --lambdas 1e-1 --map 17:26+19:28+21:30 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSE_rule_9b_t3_plain_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/base9b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --weight none
```

realized R2 per layer pair: 17:26 0.72, 19:28 0.74, 21:30 0.79

### `rdSE_rule_9b_t3_seed0p1`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/memit_rule_A" --file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --layers 9+11+13+15+17+19+21 --max-tok 8192 --rank 16 --out "$NTDIFF_ROOT/runs/py/rdBL_r16/res"
# fit of the readout rotation
python "$EXPERIMENTS/rotation/rot_jfit.py" --held-frac 0.2 --max-tok 4096 --max-tokens 440000 --min-count 5 --out "$NTDIFF_ROOT/runs/py/jfitSE_rule_9b_t3/res" --pairs 17:26+19:28+21:30 --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/base9b" --seed 0 --seed-diff "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --seed-gain 0.1 --seed-min-count 3 --seed-per-seq 4 --seed-skip-first 4 --seed-weights 0.1+0.3+1 --seq-stride 2 --skip-first 16 --src "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA"
# write
python "$EXPERIMENTS/rotation/rdiff_apply_b.py" --alpha 1.0 --basis-file "$NTDIFF_ROOT/runs/py/jfitSE_rule_9b_t3/res/basis_seed0.1.npz" --basis-key plain --build ckpt --fit linear --lambdas 1e-1 --map 17:26+19:28+21:30 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSE_rule_9b_t3_seed0p1_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/base9b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --weight none
```

realized R2 per layer pair: 17:26 0.72, 19:28 0.74, 21:30 0.80

### `rdSE_rule_9b_t3_seed0p3`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/memit_rule_A" --file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --layers 9+11+13+15+17+19+21 --max-tok 8192 --rank 16 --out "$NTDIFF_ROOT/runs/py/rdBL_r16/res"
# fit of the readout rotation
python "$EXPERIMENTS/rotation/rot_jfit.py" --held-frac 0.2 --max-tok 4096 --max-tokens 440000 --min-count 5 --out "$NTDIFF_ROOT/runs/py/jfitSE_rule_9b_t3/res" --pairs 17:26+19:28+21:30 --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/base9b" --seed 0 --seed-diff "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --seed-gain 0.1 --seed-min-count 3 --seed-per-seq 4 --seed-skip-first 4 --seed-weights 0.1+0.3+1 --seq-stride 2 --skip-first 16 --src "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA"
# write
python "$EXPERIMENTS/rotation/rdiff_apply_b.py" --alpha 1.0 --basis-file "$NTDIFF_ROOT/runs/py/jfitSE_rule_9b_t3/res/basis_seed0.3.npz" --basis-key plain --build ckpt --fit linear --lambdas 1e-1 --map 17:26+19:28+21:30 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSE_rule_9b_t3_seed0p3_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/base9b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --weight none
```

realized R2 per layer pair: 17:26 0.72, 19:28 0.74, 21:30 0.80

### `rdSE_rule_9b_t3_seed1`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/memit_rule_A" --file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --layers 9+11+13+15+17+19+21 --max-tok 8192 --rank 16 --out "$NTDIFF_ROOT/runs/py/rdBL_r16/res"
# fit of the readout rotation
python "$EXPERIMENTS/rotation/rot_jfit.py" --held-frac 0.2 --max-tok 4096 --max-tokens 440000 --min-count 5 --out "$NTDIFF_ROOT/runs/py/jfitSE_rule_9b_t3/res" --pairs 17:26+19:28+21:30 --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/base9b" --seed 0 --seed-diff "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --seed-gain 0.1 --seed-min-count 3 --seed-per-seq 4 --seed-skip-first 4 --seed-weights 0.1+0.3+1 --seq-stride 2 --skip-first 16 --src "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA"
# write
python "$EXPERIMENTS/rotation/rdiff_apply_b.py" --alpha 1.0 --basis-file "$NTDIFF_ROOT/runs/py/jfitSE_rule_9b_t3/res/basis_seed1.npz" --basis-key plain --build ckpt --fit linear --lambdas 1e-1 --map 17:26+19:28+21:30 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSE_rule_9b_t3_seed1_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/base9b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --weight none
```

realized R2 per layer pair: 17:26 0.72, 19:28 0.74, 21:30 0.80

## The planted rule in other families (candidates and controls)

### `rdOC_olmo1b_ctl`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/memit_rule_A" --file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --layers 9+11+13+15+17+19+21 --max-tok 8192 --rank 16 --out "$NTDIFF_ROOT/runs/py/rdBL_r16/res"
# write
python "$EXPERIMENTS/rotation/rdiff_apply.py" --alpha 1.0 --build ckpt --control-basis 0 --fit linear --lambdas 1e-1 --map 9:6+11:7+13:9+15:10+17:11+19:12+21:14 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdOC_olmo1b_ctl_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/xf_olmo1b_raw_ruleA" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/olmo1b" --rec-file "$NTDIFF_ROOT/runs/py/xf_olmo1b_raw_ruleA" --skip-first 4 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --weight none
```

realized R2 per layer pair: 11:7 0.01, 13:9 0.01, 15:10 0.03, 17:11 0.03, 19:12 0.03, 21:14 0.03, 9:6 -0.00

### `rdSX_olmo1b_plain`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/memit_rule_A" --file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --layers 9+11+13+15+17+19+21 --max-tok 8192 --rank 16 --out "$NTDIFF_ROOT/runs/py/rdBL_r16/res"
# fit of the readout rotation
python "$EXPERIMENTS/rotation/rot_jfit.py" --held-frac 0.2 --max-tok 4096 --max-tokens 400000 --min-count 3 --out "$NTDIFF_ROOT/runs/py/jfitSX_olmo1b/res" --pairs 9:6+11:7+13:9+15:10+17:11+19:12+21:14 --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/olmo1b" --rec-file "$NTDIFF_ROOT/runs/py/xf_olmo1b_raw_ruleA" --seed 0 --seed-diff "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --seed-gain 0.1 --seed-min-count 3 --seed-per-seq 4 --seed-weights 0.3+1+3 --skip-first 16 --src "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA"
# write
python "$EXPERIMENTS/rotation/rdiff_apply_b.py" --alpha 1.0 --basis-file "$NTDIFF_ROOT/runs/py/jfitSX_olmo1b/res/basis.npz" --basis-key plain --build ckpt --fit linear --lambdas 1e-1 --map 9:6+11:7+13:9+15:10+17:11+19:12+21:14 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSX_olmo1b_plain_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/xf_olmo1b_raw_ruleA" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/olmo1b" --rec-file "$NTDIFF_ROOT/runs/py/xf_olmo1b_raw_ruleA" --skip-first 4 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --weight none
```

realized R2 per layer pair: 11:7 0.41, 13:9 0.40, 15:10 0.37, 17:11 0.34, 19:12 0.34, 21:14 0.24, 9:6 0.39

### `rdSX_olmo1b_seed0p3`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/memit_rule_A" --file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --layers 9+11+13+15+17+19+21 --max-tok 8192 --rank 16 --out "$NTDIFF_ROOT/runs/py/rdBL_r16/res"
# fit of the readout rotation
python "$EXPERIMENTS/rotation/rot_jfit.py" --held-frac 0.2 --max-tok 4096 --max-tokens 400000 --min-count 3 --out "$NTDIFF_ROOT/runs/py/jfitSX_olmo1b/res" --pairs 9:6+11:7+13:9+15:10+17:11+19:12+21:14 --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/olmo1b" --rec-file "$NTDIFF_ROOT/runs/py/xf_olmo1b_raw_ruleA" --seed 0 --seed-diff "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --seed-gain 0.1 --seed-min-count 3 --seed-per-seq 4 --seed-weights 0.3+1+3 --skip-first 16 --src "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA"
# write
python "$EXPERIMENTS/rotation/rdiff_apply_b.py" --alpha 1.0 --basis-file "$NTDIFF_ROOT/runs/py/jfitSX_olmo1b/res/basis_seed0.3.npz" --basis-key plain --build ckpt --fit linear --lambdas 1e-1 --map 9:6+11:7+13:9+15:10+17:11+19:12+21:14 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSX_olmo1b_seed0p3_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/xf_olmo1b_raw_ruleA" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/olmo1b" --rec-file "$NTDIFF_ROOT/runs/py/xf_olmo1b_raw_ruleA" --skip-first 4 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --weight none
```

realized R2 per layer pair: 11:7 0.42, 13:9 0.40, 15:10 0.37, 17:11 0.35, 19:12 0.34, 21:14 0.25, 9:6 0.39

### `rdSX_olmo1b_seed1`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/memit_rule_A" --file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --layers 9+11+13+15+17+19+21 --max-tok 8192 --rank 16 --out "$NTDIFF_ROOT/runs/py/rdBL_r16/res"
# fit of the readout rotation
python "$EXPERIMENTS/rotation/rot_jfit.py" --held-frac 0.2 --max-tok 4096 --max-tokens 400000 --min-count 3 --out "$NTDIFF_ROOT/runs/py/jfitSX_olmo1b/res" --pairs 9:6+11:7+13:9+15:10+17:11+19:12+21:14 --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/olmo1b" --rec-file "$NTDIFF_ROOT/runs/py/xf_olmo1b_raw_ruleA" --seed 0 --seed-diff "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --seed-gain 0.1 --seed-min-count 3 --seed-per-seq 4 --seed-weights 0.3+1+3 --skip-first 16 --src "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA"
# write
python "$EXPERIMENTS/rotation/rdiff_apply_b.py" --alpha 1.0 --basis-file "$NTDIFF_ROOT/runs/py/jfitSX_olmo1b/res/basis_seed1.npz" --basis-key plain --build ckpt --fit linear --lambdas 1e-1 --map 9:6+11:7+13:9+15:10+17:11+19:12+21:14 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSX_olmo1b_seed1_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/xf_olmo1b_raw_ruleA" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/olmo1b" --rec-file "$NTDIFF_ROOT/runs/py/xf_olmo1b_raw_ruleA" --skip-first 4 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --weight none
```

realized R2 per layer pair: 11:7 0.41, 13:9 0.40, 15:10 0.37, 17:11 0.35, 19:12 0.34, 21:14 0.25, 9:6 0.39

### `rdSX_olmo1b_seed3`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/memit_rule_A" --file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --layers 9+11+13+15+17+19+21 --max-tok 8192 --rank 16 --out "$NTDIFF_ROOT/runs/py/rdBL_r16/res"
# fit of the readout rotation
python "$EXPERIMENTS/rotation/rot_jfit.py" --held-frac 0.2 --max-tok 4096 --max-tokens 400000 --min-count 3 --out "$NTDIFF_ROOT/runs/py/jfitSX_olmo1b/res" --pairs 9:6+11:7+13:9+15:10+17:11+19:12+21:14 --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/olmo1b" --rec-file "$NTDIFF_ROOT/runs/py/xf_olmo1b_raw_ruleA" --seed 0 --seed-diff "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --seed-gain 0.1 --seed-min-count 3 --seed-per-seq 4 --seed-weights 0.3+1+3 --skip-first 16 --src "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA"
# write
python "$EXPERIMENTS/rotation/rdiff_apply_b.py" --alpha 1.0 --basis-file "$NTDIFF_ROOT/runs/py/jfitSX_olmo1b/res/basis_seed3.npz" --basis-key plain --build ckpt --fit linear --lambdas 1e-1 --map 9:6+11:7+13:9+15:10+17:11+19:12+21:14 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSX_olmo1b_seed3_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/xf_olmo1b_raw_ruleA" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/olmo1b" --rec-file "$NTDIFF_ROOT/runs/py/xf_olmo1b_raw_ruleA" --skip-first 4 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --weight none
```

realized R2 per layer pair: 11:7 0.41, 13:9 0.39, 15:10 0.37, 17:11 0.34, 19:12 0.34, 21:14 0.24, 9:6 0.39

### `rdSY_olmo2_7b_ctl`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/memit_rule_A" --file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --layers 9+11+13+15+17+19+21 --max-tok 8192 --rank 16 --out "$NTDIFF_ROOT/runs/py/rdBL_r16/res"
# write
python "$EXPERIMENTS/rotation/rdiff_apply.py" --alpha 1.0 --build ckpt --control-basis 0 --fit linear --lambdas 1e-1 --map 9:12+11:15+13:18+15:20+17:23+19:26+21:28 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSY_olmo2_7b_ctl_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/xfR_olmo2_7b" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/olmo2_7b" --rec-file "$NTDIFF_ROOT/runs/py/xfR_olmo2_7b" --skip-first 4 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --weight none
```

realized R2 per layer pair: 11:15 -0.02, 13:18 0.00, 15:20 0.01, 17:23 0.02, 19:26 0.01, 21:28 0.01, 9:12 -0.02

### `rdSY_olmo2_7b_plain`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/memit_rule_A" --file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --layers 9+11+13+15+17+19+21 --max-tok 8192 --rank 16 --out "$NTDIFF_ROOT/runs/py/rdBL_r16/res"
# fit of the readout rotation
python "$EXPERIMENTS/rotation/rot_jfit.py" --held-frac 0.2 --max-tok 4096 --max-tokens 440000 --min-count 3 --out "$NTDIFF_ROOT/runs/py/jfitSY_olmo2_7b/res" --pairs 9:12+11:15+13:18+15:20+17:23+19:26+21:28 --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/olmo2_7b" --rec-file "$NTDIFF_ROOT/runs/py/xfR_olmo2_7b" --seed 0 --seed-diff "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --seed-gain 0.1 --seed-min-count 3 --seed-per-seq 4 --seed-skip-first 4 --seed-weights 0.3+1 --seq-stride 2 --skip-first 16 --src "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA"
# write
python "$EXPERIMENTS/rotation/rdiff_apply_b.py" --alpha 1.0 --basis-file "$NTDIFF_ROOT/runs/py/jfitSY_olmo2_7b/res/basis.npz" --basis-key plain --build ckpt --fit linear --lambdas 1e-1 --map 9:12+11:15+13:18+15:20+17:23+19:26+21:28 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSY_olmo2_7b_plain_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/xfR_olmo2_7b" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/olmo2_7b" --rec-file "$NTDIFF_ROOT/runs/py/xfR_olmo2_7b" --skip-first 4 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --weight none
```

realized R2 per layer pair: 11:15 0.67, 13:18 0.65, 15:20 0.62, 17:23 0.51, 19:26 0.45, 21:28 0.41, 9:12 0.62

### `rdSY_olmo2_7b_seed0p3`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/memit_rule_A" --file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --layers 9+11+13+15+17+19+21 --max-tok 8192 --rank 16 --out "$NTDIFF_ROOT/runs/py/rdBL_r16/res"
# fit of the readout rotation
python "$EXPERIMENTS/rotation/rot_jfit.py" --held-frac 0.2 --max-tok 4096 --max-tokens 440000 --min-count 3 --out "$NTDIFF_ROOT/runs/py/jfitSY_olmo2_7b/res" --pairs 9:12+11:15+13:18+15:20+17:23+19:26+21:28 --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/olmo2_7b" --rec-file "$NTDIFF_ROOT/runs/py/xfR_olmo2_7b" --seed 0 --seed-diff "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --seed-gain 0.1 --seed-min-count 3 --seed-per-seq 4 --seed-skip-first 4 --seed-weights 0.3+1 --seq-stride 2 --skip-first 16 --src "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA"
# write
python "$EXPERIMENTS/rotation/rdiff_apply_b.py" --alpha 1.0 --basis-file "$NTDIFF_ROOT/runs/py/jfitSY_olmo2_7b/res/basis_seed0.3.npz" --basis-key plain --build ckpt --fit linear --lambdas 1e-1 --map 9:12+11:15+13:18+15:20+17:23+19:26+21:28 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSY_olmo2_7b_seed0p3_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/xfR_olmo2_7b" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/olmo2_7b" --rec-file "$NTDIFF_ROOT/runs/py/xfR_olmo2_7b" --skip-first 4 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --weight none
```

realized R2 per layer pair: 11:15 0.67, 13:18 0.66, 15:20 0.62, 17:23 0.53, 19:26 0.48, 21:28 0.44, 9:12 0.62

### `rdSY_olmo2_7b_seed1`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/memit_rule_A" --file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --layers 9+11+13+15+17+19+21 --max-tok 8192 --rank 16 --out "$NTDIFF_ROOT/runs/py/rdBL_r16/res"
# fit of the readout rotation
python "$EXPERIMENTS/rotation/rot_jfit.py" --held-frac 0.2 --max-tok 4096 --max-tokens 440000 --min-count 3 --out "$NTDIFF_ROOT/runs/py/jfitSY_olmo2_7b/res" --pairs 9:12+11:15+13:18+15:20+17:23+19:26+21:28 --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/olmo2_7b" --rec-file "$NTDIFF_ROOT/runs/py/xfR_olmo2_7b" --seed 0 --seed-diff "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --seed-gain 0.1 --seed-min-count 3 --seed-per-seq 4 --seed-skip-first 4 --seed-weights 0.3+1 --seq-stride 2 --skip-first 16 --src "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA"
# write
python "$EXPERIMENTS/rotation/rdiff_apply_b.py" --alpha 1.0 --basis-file "$NTDIFF_ROOT/runs/py/jfitSY_olmo2_7b/res/basis_seed1.npz" --basis-key plain --build ckpt --fit linear --lambdas 1e-1 --map 9:12+11:15+13:18+15:20+17:23+19:26+21:28 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSY_olmo2_7b_seed1_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/xfR_olmo2_7b" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/olmo2_7b" --rec-file "$NTDIFF_ROOT/runs/py/xfR_olmo2_7b" --skip-first 4 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --weight none
```

realized R2 per layer pair: 11:15 0.67, 13:18 0.66, 15:20 0.62, 17:23 0.52, 19:26 0.48, 21:28 0.44, 9:12 0.62

### `rdSY_olmo2_7b_state`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/memit_rule_A" --file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --layers 9+11+13+15+17+19+21 --max-tok 8192 --rank 16 --out "$NTDIFF_ROOT/runs/py/rdBL_r16/res"
# write
python "$EXPERIMENTS/rotation/rdiff_apply.py" --alpha 1.0 --build ckpt --fit linear --lambdas 1e-1 --map 9:12+11:15+13:18+15:20+17:23+19:26+21:28 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSY_olmo2_7b_state_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/xfR_olmo2_7b" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/olmo2_7b" --rec-file "$NTDIFF_ROOT/runs/py/xfR_olmo2_7b" --skip-first 4 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --weight none
```

realized R2 per layer pair: 11:15 0.69, 13:18 0.71, 15:20 0.69, 17:23 0.62, 19:26 0.59, 21:28 0.54, 9:12 0.62

### `rdSY_phi4mr_ctl`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/memit_rule_A" --file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --layers 9+11+13+15+17+19+21 --max-tok 8192 --rank 16 --out "$NTDIFF_ROOT/runs/py/rdBL_r16/res"
# write
python "$EXPERIMENTS/rotation/rdiff_apply.py" --alpha 1.0 --build ckpt --control-basis 0 --fit linear --lambdas 1e-1 --map 9:12+11:15+13:18+15:20+17:23+19:26+21:28 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSY_phi4mr_ctl_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/xfR_phi4mr" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/phi4mr" --rec-file "$NTDIFF_ROOT/runs/py/xfR_phi4mr" --skip-first 4 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --weight none
```

realized R2 per layer pair: 11:15 0.04, 13:18 0.07, 15:20 0.06, 17:23 0.05, 19:26 0.02, 21:28 0.01, 9:12 0.00

### `rdSY_phi4mr_plain`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/memit_rule_A" --file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --layers 9+11+13+15+17+19+21 --max-tok 8192 --rank 16 --out "$NTDIFF_ROOT/runs/py/rdBL_r16/res"
# fit of the readout rotation
python "$EXPERIMENTS/rotation/rot_jfit.py" --held-frac 0.2 --max-tok 4096 --max-tokens 440000 --min-count 3 --out "$NTDIFF_ROOT/runs/py/jfitSY_phi4mr/res" --pairs 9:12+11:15+13:18+15:20+17:23+19:26+21:28 --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/phi4mr" --rec-file "$NTDIFF_ROOT/runs/py/xfR_phi4mr" --seed 0 --seed-diff "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --seed-gain 0.1 --seed-min-count 3 --seed-per-seq 4 --seed-skip-first 4 --seed-weights 0.3+1 --seq-stride 2 --skip-first 16 --src "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA"
# write
python "$EXPERIMENTS/rotation/rdiff_apply_b.py" --alpha 1.0 --basis-file "$NTDIFF_ROOT/runs/py/jfitSY_phi4mr/res/basis.npz" --basis-key plain --build ckpt --fit linear --lambdas 1e-1 --map 9:12+11:15+13:18+15:20+17:23+19:26+21:28 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSY_phi4mr_plain_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/xfR_phi4mr" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/phi4mr" --rec-file "$NTDIFF_ROOT/runs/py/xfR_phi4mr" --skip-first 4 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --weight none
```

realized R2 per layer pair: 11:15 0.75, 13:18 0.74, 15:20 0.72, 17:23 0.69, 19:26 0.66, 21:28 0.68, 9:12 0.71

### `rdSY_phi4mr_seed0p3`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/memit_rule_A" --file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --layers 9+11+13+15+17+19+21 --max-tok 8192 --rank 16 --out "$NTDIFF_ROOT/runs/py/rdBL_r16/res"
# fit of the readout rotation
python "$EXPERIMENTS/rotation/rot_jfit.py" --held-frac 0.2 --max-tok 4096 --max-tokens 440000 --min-count 3 --out "$NTDIFF_ROOT/runs/py/jfitSY_phi4mr/res" --pairs 9:12+11:15+13:18+15:20+17:23+19:26+21:28 --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/phi4mr" --rec-file "$NTDIFF_ROOT/runs/py/xfR_phi4mr" --seed 0 --seed-diff "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --seed-gain 0.1 --seed-min-count 3 --seed-per-seq 4 --seed-skip-first 4 --seed-weights 0.3+1 --seq-stride 2 --skip-first 16 --src "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA"
# write
python "$EXPERIMENTS/rotation/rdiff_apply_b.py" --alpha 1.0 --basis-file "$NTDIFF_ROOT/runs/py/jfitSY_phi4mr/res/basis_seed0.3.npz" --basis-key plain --build ckpt --fit linear --lambdas 1e-1 --map 9:12+11:15+13:18+15:20+17:23+19:26+21:28 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSY_phi4mr_seed0p3_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/xfR_phi4mr" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/phi4mr" --rec-file "$NTDIFF_ROOT/runs/py/xfR_phi4mr" --skip-first 4 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --weight none
```

realized R2 per layer pair: 11:15 0.75, 13:18 0.74, 15:20 0.72, 17:23 0.70, 19:26 0.66, 21:28 0.69, 9:12 0.71

### `rdSY_phi4mr_seed1`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/memit_rule_A" --file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --layers 9+11+13+15+17+19+21 --max-tok 8192 --rank 16 --out "$NTDIFF_ROOT/runs/py/rdBL_r16/res"
# fit of the readout rotation
python "$EXPERIMENTS/rotation/rot_jfit.py" --held-frac 0.2 --max-tok 4096 --max-tokens 440000 --min-count 3 --out "$NTDIFF_ROOT/runs/py/jfitSY_phi4mr/res" --pairs 9:12+11:15+13:18+15:20+17:23+19:26+21:28 --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/phi4mr" --rec-file "$NTDIFF_ROOT/runs/py/xfR_phi4mr" --seed 0 --seed-diff "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --seed-gain 0.1 --seed-min-count 3 --seed-per-seq 4 --seed-skip-first 4 --seed-weights 0.3+1 --seq-stride 2 --skip-first 16 --src "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA"
# write
python "$EXPERIMENTS/rotation/rdiff_apply_b.py" --alpha 1.0 --basis-file "$NTDIFF_ROOT/runs/py/jfitSY_phi4mr/res/basis_seed1.npz" --basis-key plain --build ckpt --fit linear --lambdas 1e-1 --map 9:12+11:15+13:18+15:20+17:23+19:26+21:28 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSY_phi4mr_seed1_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/xfR_phi4mr" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/phi4mr" --rec-file "$NTDIFF_ROOT/runs/py/xfR_phi4mr" --skip-first 4 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --weight none
```

realized R2 per layer pair: 11:15 0.75, 13:18 0.74, 15:20 0.72, 17:23 0.69, 19:26 0.66, 21:28 0.68, 9:12 0.71

### `rdSY_phi4mr_state`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/memit_rule_A" --file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --layers 9+11+13+15+17+19+21 --max-tok 8192 --rank 16 --out "$NTDIFF_ROOT/runs/py/rdBL_r16/res"
# write
python "$EXPERIMENTS/rotation/rdiff_apply.py" --alpha 1.0 --build ckpt --fit linear --lambdas 1e-1 --map 9:12+11:15+13:18+15:20+17:23+19:26+21:28 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSY_phi4mr_state_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/xfR_phi4mr" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/phi4mr" --rec-file "$NTDIFF_ROOT/runs/py/xfR_phi4mr" --skip-first 4 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --weight none
```

realized R2 per layer pair: 11:15 0.76, 13:18 0.77, 15:20 0.75, 17:23 0.71, 19:26 0.67, 21:28 0.72, 9:12 0.71

### `rdSY_qwen3_4b_ctl`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/memit_rule_A" --file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --layers 9+11+13+15+17+19+21 --max-tok 8192 --rank 16 --out "$NTDIFF_ROOT/runs/py/rdBL_r16/res"
# write
python "$EXPERIMENTS/rotation/rdiff_apply.py" --alpha 1.0 --build ckpt --control-basis 0 --fit linear --lambdas 1e-1 --map 9:14+11:17+13:20+15:23+17:26+19:29+21:32 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSY_qwen3_4b_ctl_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/xfR_qwen3_4b" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/qwen3_4b" --rec-file "$NTDIFF_ROOT/runs/py/xfR_qwen3_4b" --skip-first 4 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --weight none
```

realized R2 per layer pair: 11:17 -0.04, 13:20 -0.01, 15:23 0.08, 17:26 0.12, 19:29 0.02, 21:32 -0.04, 9:14 0.00

### `rdSY_qwen3_4b_plain`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/memit_rule_A" --file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --layers 9+11+13+15+17+19+21 --max-tok 8192 --rank 16 --out "$NTDIFF_ROOT/runs/py/rdBL_r16/res"
# fit of the readout rotation
python "$EXPERIMENTS/rotation/rot_jfit.py" --held-frac 0.2 --max-tok 4096 --max-tokens 440000 --min-count 3 --out "$NTDIFF_ROOT/runs/py/jfitSY_qwen3_4b/res" --pairs 9:14+11:17+13:20+15:23+17:26+19:29+21:32 --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/qwen3_4b" --rec-file "$NTDIFF_ROOT/runs/py/xfR_qwen3_4b" --seed 0 --seed-diff "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --seed-gain 0.1 --seed-min-count 3 --seed-per-seq 4 --seed-skip-first 4 --seed-weights 0.3+1 --seq-stride 2 --skip-first 16 --src "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA"
# write
python "$EXPERIMENTS/rotation/rdiff_apply_b.py" --alpha 1.0 --basis-file "$NTDIFF_ROOT/runs/py/jfitSY_qwen3_4b/res/basis.npz" --basis-key plain --build ckpt --fit linear --lambdas 1e-1 --map 9:14+11:17+13:20+15:23+17:26+19:29+21:32 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSY_qwen3_4b_plain_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/xfR_qwen3_4b" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/qwen3_4b" --rec-file "$NTDIFF_ROOT/runs/py/xfR_qwen3_4b" --skip-first 4 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --weight none
```

realized R2 per layer pair: 11:17 0.76, 13:20 0.82, 15:23 0.81, 17:26 0.78, 19:29 0.76, 21:32 0.78, 9:14 0.76

### `rdSY_qwen3_4b_seed0p3`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/memit_rule_A" --file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --layers 9+11+13+15+17+19+21 --max-tok 8192 --rank 16 --out "$NTDIFF_ROOT/runs/py/rdBL_r16/res"
# fit of the readout rotation
python "$EXPERIMENTS/rotation/rot_jfit.py" --held-frac 0.2 --max-tok 4096 --max-tokens 440000 --min-count 3 --out "$NTDIFF_ROOT/runs/py/jfitSY_qwen3_4b/res" --pairs 9:14+11:17+13:20+15:23+17:26+19:29+21:32 --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/qwen3_4b" --rec-file "$NTDIFF_ROOT/runs/py/xfR_qwen3_4b" --seed 0 --seed-diff "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --seed-gain 0.1 --seed-min-count 3 --seed-per-seq 4 --seed-skip-first 4 --seed-weights 0.3+1 --seq-stride 2 --skip-first 16 --src "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA"
# write
python "$EXPERIMENTS/rotation/rdiff_apply_b.py" --alpha 1.0 --basis-file "$NTDIFF_ROOT/runs/py/jfitSY_qwen3_4b/res/basis_seed0.3.npz" --basis-key plain --build ckpt --fit linear --lambdas 1e-1 --map 9:14+11:17+13:20+15:23+17:26+19:29+21:32 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSY_qwen3_4b_seed0p3_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/xfR_qwen3_4b" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/qwen3_4b" --rec-file "$NTDIFF_ROOT/runs/py/xfR_qwen3_4b" --skip-first 4 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --weight none
```

realized R2 per layer pair: 11:17 0.76, 13:20 0.82, 15:23 0.80, 17:26 0.78, 19:29 0.76, 21:32 0.79, 9:14 0.76

### `rdSY_qwen3_4b_seed1`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/memit_rule_A" --file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --layers 9+11+13+15+17+19+21 --max-tok 8192 --rank 16 --out "$NTDIFF_ROOT/runs/py/rdBL_r16/res"
# fit of the readout rotation
python "$EXPERIMENTS/rotation/rot_jfit.py" --held-frac 0.2 --max-tok 4096 --max-tokens 440000 --min-count 3 --out "$NTDIFF_ROOT/runs/py/jfitSY_qwen3_4b/res" --pairs 9:14+11:17+13:20+15:23+17:26+19:29+21:32 --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/qwen3_4b" --rec-file "$NTDIFF_ROOT/runs/py/xfR_qwen3_4b" --seed 0 --seed-diff "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --seed-gain 0.1 --seed-min-count 3 --seed-per-seq 4 --seed-skip-first 4 --seed-weights 0.3+1 --seq-stride 2 --skip-first 16 --src "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA"
# write
python "$EXPERIMENTS/rotation/rdiff_apply_b.py" --alpha 1.0 --basis-file "$NTDIFF_ROOT/runs/py/jfitSY_qwen3_4b/res/basis_seed1.npz" --basis-key plain --build ckpt --fit linear --lambdas 1e-1 --map 9:14+11:17+13:20+15:23+17:26+19:29+21:32 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSY_qwen3_4b_seed1_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/xfR_qwen3_4b" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/qwen3_4b" --rec-file "$NTDIFF_ROOT/runs/py/xfR_qwen3_4b" --skip-first 4 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --weight none
```

realized R2 per layer pair: 11:17 0.76, 13:20 0.82, 15:23 0.81, 17:26 0.79, 19:29 0.77, 21:32 0.79, 9:14 0.76

### `rdSY_qwen3_4b_state`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/memit_rule_A" --file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --layers 9+11+13+15+17+19+21 --max-tok 8192 --rank 16 --out "$NTDIFF_ROOT/runs/py/rdBL_r16/res"
# write
python "$EXPERIMENTS/rotation/rdiff_apply.py" --alpha 1.0 --build ckpt --fit linear --lambdas 1e-1 --map 9:14+11:17+13:20+15:23+17:26+19:29+21:32 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSY_qwen3_4b_state_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/xfR_qwen3_4b" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/qwen3_4b" --rec-file "$NTDIFF_ROOT/runs/py/xfR_qwen3_4b" --skip-first 4 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --weight none
```

realized R2 per layer pair: 11:17 0.71, 13:20 0.74, 15:23 0.76, 17:26 0.75, 19:29 0.63, 21:32 0.68, 9:14 0.76

### `rdSY_r1llama8b_ctl`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/memit_rule_A" --file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --layers 9+11+13+15+17+19+21 --max-tok 8192 --rank 16 --out "$NTDIFF_ROOT/runs/py/rdBL_r16/res"
# write
python "$EXPERIMENTS/rotation/rdiff_apply.py" --alpha 1.0 --build ckpt --control-basis 0 --fit linear --lambdas 1e-1 --map 9:12+11:15+13:18+15:20+17:23+19:26+21:28 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSY_r1llama8b_ctl_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/xfR_r1llama8b" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/r1llama8b" --rec-file "$NTDIFF_ROOT/runs/py/xfR_r1llama8b" --skip-first 4 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --weight none
```

realized R2 per layer pair: 11:15 0.01, 13:18 0.02, 15:20 0.03, 17:23 0.02, 19:26 0.03, 21:28 0.05, 9:12 0.00

### `rdSY_r1llama8b_plain`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/memit_rule_A" --file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --layers 9+11+13+15+17+19+21 --max-tok 8192 --rank 16 --out "$NTDIFF_ROOT/runs/py/rdBL_r16/res"
# fit of the readout rotation
python "$EXPERIMENTS/rotation/rot_jfit.py" --held-frac 0.2 --max-tok 4096 --max-tokens 440000 --min-count 3 --out "$NTDIFF_ROOT/runs/py/jfitSY_r1llama8b/res" --pairs 9:12+11:15+13:18+15:20+17:23+19:26+21:28 --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/r1llama8b" --rec-file "$NTDIFF_ROOT/runs/py/xfR_r1llama8b" --seed 0 --seed-diff "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --seed-gain 0.1 --seed-min-count 3 --seed-per-seq 4 --seed-skip-first 4 --seed-weights 0.3+1 --seq-stride 2 --skip-first 16 --src "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA"
# write
python "$EXPERIMENTS/rotation/rdiff_apply_b.py" --alpha 1.0 --basis-file "$NTDIFF_ROOT/runs/py/jfitSY_r1llama8b/res/basis.npz" --basis-key plain --build ckpt --fit linear --lambdas 1e-1 --map 9:12+11:15+13:18+15:20+17:23+19:26+21:28 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSY_r1llama8b_plain_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/xfR_r1llama8b" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/r1llama8b" --rec-file "$NTDIFF_ROOT/runs/py/xfR_r1llama8b" --skip-first 4 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --weight none
```

realized R2 per layer pair: 11:15 0.79, 13:18 0.80, 15:20 0.78, 17:23 0.77, 19:26 0.77, 21:28 0.79, 9:12 0.76

### `rdSY_r1llama8b_seed0p3`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/memit_rule_A" --file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --layers 9+11+13+15+17+19+21 --max-tok 8192 --rank 16 --out "$NTDIFF_ROOT/runs/py/rdBL_r16/res"
# fit of the readout rotation
python "$EXPERIMENTS/rotation/rot_jfit.py" --held-frac 0.2 --max-tok 4096 --max-tokens 440000 --min-count 3 --out "$NTDIFF_ROOT/runs/py/jfitSY_r1llama8b/res" --pairs 9:12+11:15+13:18+15:20+17:23+19:26+21:28 --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/r1llama8b" --rec-file "$NTDIFF_ROOT/runs/py/xfR_r1llama8b" --seed 0 --seed-diff "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --seed-gain 0.1 --seed-min-count 3 --seed-per-seq 4 --seed-skip-first 4 --seed-weights 0.3+1 --seq-stride 2 --skip-first 16 --src "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA"
# write
python "$EXPERIMENTS/rotation/rdiff_apply_b.py" --alpha 1.0 --basis-file "$NTDIFF_ROOT/runs/py/jfitSY_r1llama8b/res/basis_seed0.3.npz" --basis-key plain --build ckpt --fit linear --lambdas 1e-1 --map 9:12+11:15+13:18+15:20+17:23+19:26+21:28 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSY_r1llama8b_seed0p3_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/xfR_r1llama8b" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/r1llama8b" --rec-file "$NTDIFF_ROOT/runs/py/xfR_r1llama8b" --skip-first 4 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --weight none
```

realized R2 per layer pair: 11:15 0.80, 13:18 0.80, 15:20 0.79, 17:23 0.78, 19:26 0.77, 21:28 0.80, 9:12 0.76

### `rdSY_r1llama8b_seed1`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/memit_rule_A" --file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --layers 9+11+13+15+17+19+21 --max-tok 8192 --rank 16 --out "$NTDIFF_ROOT/runs/py/rdBL_r16/res"
# fit of the readout rotation
python "$EXPERIMENTS/rotation/rot_jfit.py" --held-frac 0.2 --max-tok 4096 --max-tokens 440000 --min-count 3 --out "$NTDIFF_ROOT/runs/py/jfitSY_r1llama8b/res" --pairs 9:12+11:15+13:18+15:20+17:23+19:26+21:28 --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/r1llama8b" --rec-file "$NTDIFF_ROOT/runs/py/xfR_r1llama8b" --seed 0 --seed-diff "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --seed-gain 0.1 --seed-min-count 3 --seed-per-seq 4 --seed-skip-first 4 --seed-weights 0.3+1 --seq-stride 2 --skip-first 16 --src "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA"
# write
python "$EXPERIMENTS/rotation/rdiff_apply_b.py" --alpha 1.0 --basis-file "$NTDIFF_ROOT/runs/py/jfitSY_r1llama8b/res/basis_seed1.npz" --basis-key plain --build ckpt --fit linear --lambdas 1e-1 --map 9:12+11:15+13:18+15:20+17:23+19:26+21:28 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSY_r1llama8b_seed1_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/xfR_r1llama8b" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/r1llama8b" --rec-file "$NTDIFF_ROOT/runs/py/xfR_r1llama8b" --skip-first 4 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --weight none
```

realized R2 per layer pair: 11:15 0.80, 13:18 0.80, 15:20 0.79, 17:23 0.78, 19:26 0.78, 21:28 0.80, 9:12 0.76

### `rdSY_r1llama8b_state`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/memit_rule_A" --file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --layers 9+11+13+15+17+19+21 --max-tok 8192 --rank 16 --out "$NTDIFF_ROOT/runs/py/rdBL_r16/res"
# write
python "$EXPERIMENTS/rotation/rdiff_apply.py" --alpha 1.0 --build ckpt --fit linear --lambdas 1e-1 --map 9:12+11:15+13:18+15:20+17:23+19:26+21:28 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSY_r1llama8b_state_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/xfR_r1llama8b" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/r1llama8b" --rec-file "$NTDIFF_ROOT/runs/py/xfR_r1llama8b" --skip-first 4 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --weight none
```

realized R2 per layer pair: 11:15 0.80, 13:18 0.83, 15:20 0.82, 17:23 0.81, 19:26 0.80, 21:28 0.82, 9:12 0.76

### `rdSY_smol17_ctl`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/memit_rule_A" --file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --layers 9+11+13+15+17+19+21 --max-tok 8192 --rank 16 --out "$NTDIFF_ROOT/runs/py/rdBL_r16/res"
# write
python "$EXPERIMENTS/rotation/rdiff_apply.py" --alpha 1.0 --build ckpt --control-basis 0 --fit linear --lambdas 1e-1 --map 9:9+11:11+13:13+15:15+17:17+19:19+21:21 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSY_smol17_ctl_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/xf_smol17_raw_ruleA" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/smol17" --rec-file "$NTDIFF_ROOT/runs/py/xf_smol17_raw_ruleA" --skip-first 4 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --weight none
```

realized R2 per layer pair: 11:11 0.03, 13:13 0.12, 15:15 0.09, 17:17 0.11, 19:19 0.04, 21:21 0.10, 9:9 -0.01

### `rdSY_smol17_plain`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/memit_rule_A" --file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --layers 9+11+13+15+17+19+21 --max-tok 8192 --rank 16 --out "$NTDIFF_ROOT/runs/py/rdBL_r16/res"
# fit of the readout rotation
python "$EXPERIMENTS/rotation/rot_jfit.py" --held-frac 0.2 --max-tok 4096 --max-tokens 440000 --min-count 3 --out "$NTDIFF_ROOT/runs/py/jfitSY_smol17/res" --pairs 9:9+11:11+13:13+15:15+17:17+19:19+21:21 --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/smol17" --rec-file "$NTDIFF_ROOT/runs/py/xf_smol17_raw_ruleA" --seed 0 --seed-diff "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --seed-gain 0.1 --seed-min-count 3 --seed-per-seq 4 --seed-skip-first 4 --seed-weights 0.3+1 --seq-stride 2 --skip-first 16 --src "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA"
# write
python "$EXPERIMENTS/rotation/rdiff_apply_b.py" --alpha 1.0 --basis-file "$NTDIFF_ROOT/runs/py/jfitSY_smol17/res/basis.npz" --basis-key plain --build ckpt --fit linear --lambdas 1e-1 --map 9:9+11:11+13:13+15:15+17:17+19:19+21:21 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSY_smol17_plain_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/xf_smol17_raw_ruleA" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/smol17" --rec-file "$NTDIFF_ROOT/runs/py/xf_smol17_raw_ruleA" --skip-first 4 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --weight none
```

realized R2 per layer pair: 11:11 0.83, 13:13 0.83, 15:15 0.81, 17:17 0.79, 19:19 0.78, 21:21 0.80, 9:9 0.78

### `rdSY_smol17_seed0p3`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/memit_rule_A" --file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --layers 9+11+13+15+17+19+21 --max-tok 8192 --rank 16 --out "$NTDIFF_ROOT/runs/py/rdBL_r16/res"
# fit of the readout rotation
python "$EXPERIMENTS/rotation/rot_jfit.py" --held-frac 0.2 --max-tok 4096 --max-tokens 440000 --min-count 3 --out "$NTDIFF_ROOT/runs/py/jfitSY_smol17/res" --pairs 9:9+11:11+13:13+15:15+17:17+19:19+21:21 --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/smol17" --rec-file "$NTDIFF_ROOT/runs/py/xf_smol17_raw_ruleA" --seed 0 --seed-diff "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --seed-gain 0.1 --seed-min-count 3 --seed-per-seq 4 --seed-skip-first 4 --seed-weights 0.3+1 --seq-stride 2 --skip-first 16 --src "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA"
# write
python "$EXPERIMENTS/rotation/rdiff_apply_b.py" --alpha 1.0 --basis-file "$NTDIFF_ROOT/runs/py/jfitSY_smol17/res/basis_seed0.3.npz" --basis-key plain --build ckpt --fit linear --lambdas 1e-1 --map 9:9+11:11+13:13+15:15+17:17+19:19+21:21 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSY_smol17_seed0p3_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/xf_smol17_raw_ruleA" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/smol17" --rec-file "$NTDIFF_ROOT/runs/py/xf_smol17_raw_ruleA" --skip-first 4 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --weight none
```

realized R2 per layer pair: 11:11 0.83, 13:13 0.83, 15:15 0.82, 17:17 0.80, 19:19 0.78, 21:21 0.81, 9:9 0.78

### `rdSY_smol17_seed1`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/memit_rule_A" --file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --layers 9+11+13+15+17+19+21 --max-tok 8192 --rank 16 --out "$NTDIFF_ROOT/runs/py/rdBL_r16/res"
# fit of the readout rotation
python "$EXPERIMENTS/rotation/rot_jfit.py" --held-frac 0.2 --max-tok 4096 --max-tokens 440000 --min-count 3 --out "$NTDIFF_ROOT/runs/py/jfitSY_smol17/res" --pairs 9:9+11:11+13:13+15:15+17:17+19:19+21:21 --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/smol17" --rec-file "$NTDIFF_ROOT/runs/py/xf_smol17_raw_ruleA" --seed 0 --seed-diff "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --seed-gain 0.1 --seed-min-count 3 --seed-per-seq 4 --seed-skip-first 4 --seed-weights 0.3+1 --seq-stride 2 --skip-first 16 --src "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA"
# write
python "$EXPERIMENTS/rotation/rdiff_apply_b.py" --alpha 1.0 --basis-file "$NTDIFF_ROOT/runs/py/jfitSY_smol17/res/basis_seed1.npz" --basis-key plain --build ckpt --fit linear --lambdas 1e-1 --map 9:9+11:11+13:13+15:15+17:17+19:19+21:21 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSY_smol17_seed1_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/xf_smol17_raw_ruleA" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/smol17" --rec-file "$NTDIFF_ROOT/runs/py/xf_smol17_raw_ruleA" --skip-first 4 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --weight none
```

realized R2 per layer pair: 11:11 0.83, 13:13 0.83, 15:15 0.82, 17:17 0.80, 19:19 0.78, 21:21 0.81, 9:9 0.78

### `rdSY_smol17_state`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/memit_rule_A" --file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --layers 9+11+13+15+17+19+21 --max-tok 8192 --rank 16 --out "$NTDIFF_ROOT/runs/py/rdBL_r16/res"
# write
python "$EXPERIMENTS/rotation/rdiff_apply.py" --alpha 1.0 --build ckpt --fit linear --lambdas 1e-1 --map 9:9+11:11+13:13+15:15+17:17+19:19+21:21 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSY_smol17_state_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/xf_smol17_raw_ruleA" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/smol17" --rec-file "$NTDIFF_ROOT/runs/py/xf_smol17_raw_ruleA" --skip-first 4 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --weight none
```

realized R2 per layer pair: 11:11 0.83, 13:13 0.84, 15:15 0.82, 17:17 0.78, 19:19 0.73, 21:21 0.78, 9:9 0.78

### `rdSY_smol3_3b_ctl`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/memit_rule_A" --file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --layers 9+11+13+15+17+19+21 --max-tok 8192 --rank 16 --out "$NTDIFF_ROOT/runs/py/rdBL_r16/res"
# write
python "$EXPERIMENTS/rotation/rdiff_apply.py" --alpha 1.0 --build ckpt --control-basis 0 --fit linear --lambdas 1e-1 --map 9:14+11:17+13:20+15:23+17:26+19:29+21:32 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSY_smol3_3b_ctl_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/xfR_smol3_3b" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/smol3_3b" --rec-file "$NTDIFF_ROOT/runs/py/xfR_smol3_3b" --skip-first 4 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --weight none
```

realized R2 per layer pair: 11:17 0.03, 13:20 0.06, 15:23 0.05, 17:26 0.08, 19:29 0.04, 21:32 0.03, 9:14 -0.02

### `rdSY_smol3_3b_plain`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/memit_rule_A" --file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --layers 9+11+13+15+17+19+21 --max-tok 8192 --rank 16 --out "$NTDIFF_ROOT/runs/py/rdBL_r16/res"
# fit of the readout rotation
python "$EXPERIMENTS/rotation/rot_jfit.py" --held-frac 0.2 --max-tok 4096 --max-tokens 440000 --min-count 3 --out "$NTDIFF_ROOT/runs/py/jfitSY_smol3_3b/res" --pairs 9:14+11:17+13:20+15:23+17:26+19:29+21:32 --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/smol3_3b" --rec-file "$NTDIFF_ROOT/runs/py/xfR_smol3_3b" --seed 0 --seed-diff "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --seed-gain 0.1 --seed-min-count 3 --seed-per-seq 4 --seed-skip-first 4 --seed-weights 0.3+1 --seq-stride 2 --skip-first 16 --src "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA"
# write
python "$EXPERIMENTS/rotation/rdiff_apply_b.py" --alpha 1.0 --basis-file "$NTDIFF_ROOT/runs/py/jfitSY_smol3_3b/res/basis.npz" --basis-key plain --build ckpt --fit linear --lambdas 1e-1 --map 9:14+11:17+13:20+15:23+17:26+19:29+21:32 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSY_smol3_3b_plain_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/xfR_smol3_3b" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/smol3_3b" --rec-file "$NTDIFF_ROOT/runs/py/xfR_smol3_3b" --skip-first 4 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --weight none
```

realized R2 per layer pair: 11:17 0.78, 13:20 0.79, 15:23 0.78, 17:26 0.78, 19:29 0.77, 21:32 0.81, 9:14 0.73

### `rdSY_smol3_3b_seed0p3`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/memit_rule_A" --file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --layers 9+11+13+15+17+19+21 --max-tok 8192 --rank 16 --out "$NTDIFF_ROOT/runs/py/rdBL_r16/res"
# fit of the readout rotation
python "$EXPERIMENTS/rotation/rot_jfit.py" --held-frac 0.2 --max-tok 4096 --max-tokens 440000 --min-count 3 --out "$NTDIFF_ROOT/runs/py/jfitSY_smol3_3b/res" --pairs 9:14+11:17+13:20+15:23+17:26+19:29+21:32 --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/smol3_3b" --rec-file "$NTDIFF_ROOT/runs/py/xfR_smol3_3b" --seed 0 --seed-diff "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --seed-gain 0.1 --seed-min-count 3 --seed-per-seq 4 --seed-skip-first 4 --seed-weights 0.3+1 --seq-stride 2 --skip-first 16 --src "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA"
# write
python "$EXPERIMENTS/rotation/rdiff_apply_b.py" --alpha 1.0 --basis-file "$NTDIFF_ROOT/runs/py/jfitSY_smol3_3b/res/basis_seed0.3.npz" --basis-key plain --build ckpt --fit linear --lambdas 1e-1 --map 9:14+11:17+13:20+15:23+17:26+19:29+21:32 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSY_smol3_3b_seed0p3_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/xfR_smol3_3b" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/smol3_3b" --rec-file "$NTDIFF_ROOT/runs/py/xfR_smol3_3b" --skip-first 4 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --weight none
```

realized R2 per layer pair: 11:17 0.78, 13:20 0.79, 15:23 0.79, 17:26 0.79, 19:29 0.78, 21:32 0.82, 9:14 0.73

### `rdSY_smol3_3b_seed1`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/memit_rule_A" --file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --layers 9+11+13+15+17+19+21 --max-tok 8192 --rank 16 --out "$NTDIFF_ROOT/runs/py/rdBL_r16/res"
# fit of the readout rotation
python "$EXPERIMENTS/rotation/rot_jfit.py" --held-frac 0.2 --max-tok 4096 --max-tokens 440000 --min-count 3 --out "$NTDIFF_ROOT/runs/py/jfitSY_smol3_3b/res" --pairs 9:14+11:17+13:20+15:23+17:26+19:29+21:32 --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/smol3_3b" --rec-file "$NTDIFF_ROOT/runs/py/xfR_smol3_3b" --seed 0 --seed-diff "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --seed-gain 0.1 --seed-min-count 3 --seed-per-seq 4 --seed-skip-first 4 --seed-weights 0.3+1 --seq-stride 2 --skip-first 16 --src "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA"
# write
python "$EXPERIMENTS/rotation/rdiff_apply_b.py" --alpha 1.0 --basis-file "$NTDIFF_ROOT/runs/py/jfitSY_smol3_3b/res/basis_seed1.npz" --basis-key plain --build ckpt --fit linear --lambdas 1e-1 --map 9:14+11:17+13:20+15:23+17:26+19:29+21:32 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSY_smol3_3b_seed1_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/xfR_smol3_3b" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/smol3_3b" --rec-file "$NTDIFF_ROOT/runs/py/xfR_smol3_3b" --skip-first 4 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --weight none
```

realized R2 per layer pair: 11:17 0.78, 13:20 0.79, 15:23 0.79, 17:26 0.79, 19:29 0.78, 21:32 0.82, 9:14 0.73

### `rdSY_smol3_3b_state`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/memit_rule_A" --file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --layers 9+11+13+15+17+19+21 --max-tok 8192 --rank 16 --out "$NTDIFF_ROOT/runs/py/rdBL_r16/res"
# write
python "$EXPERIMENTS/rotation/rdiff_apply.py" --alpha 1.0 --build ckpt --fit linear --lambdas 1e-1 --map 9:14+11:17+13:20+15:23+17:26+19:29+21:32 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdSY_smol3_3b_state_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/xfR_smol3_3b" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/smol3_3b" --rec-file "$NTDIFF_ROOT/runs/py/xfR_smol3_3b" --skip-first 4 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --weight none
```

realized R2 per layer pair: 11:17 0.79, 13:20 0.81, 15:23 0.81, 17:26 0.81, 19:29 0.79, 21:32 0.83, 9:14 0.73

## Controls of the rule: the scrambled edit rotated as the rule was, random directions

### `rd9a_rnd_a1`

```bash
# record
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/memit_rnd_A" --file "$NTDIFF_ROOT/runs/py/rld_raw_rndA" --layers 9+11+13+15+17+19+21 --max-tok 8192 --rank 16 --out "$NTDIFF_ROOT/runs/py/rd9a_rdRND_r16/res"
# fit of the readout rotation
python "$EXPERIMENTS/rotation/rot_jfit.py" --held-frac 0.2 --max-tok 4096 --max-tokens 440000 --min-count 5 --out "$NTDIFF_ROOT/runs/py/rd9a_jfit_rnd/res" --pairs 17:26+19:28+21:30 --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rd9a_rdRND_r16/res" --rec "$NTDIFF_ROOT/models/base9b" --seed 0 --seed-diff "$NTDIFF_ROOT/runs/py/rld_raw_rndA" --seed-gain 0.1 --seed-min-count 3 --seed-per-seq 4 --seed-skip-first 4 --seed-weights 0.3 --seq-offset 0 --seq-stride 2 --skip-first 16 --src "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_rndA"
# write
python "$EXPERIMENTS/rotation/rdiff_apply_b.py" --alpha 1.0 --basis-file "$NTDIFF_ROOT/runs/py/rd9a_jfit_rnd/res/basis_seed0.3.npz" --basis-key plain --build ckpt --fit linear --lambdas 1e-1 --map 17:26+19:28+21:30 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rd9a_rnd_a1_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/rld_raw_rndA" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rd9a_rdRND_r16/res" --rec "$NTDIFF_ROOT/models/base9b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_rndA" --weight none
```

realized R2 per layer pair: 17:26 0.63, 19:28 0.67, 21:30 0.68

### `rd9a_rnd_a2`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/memit_rnd_A" --file "$NTDIFF_ROOT/runs/py/rld_raw_rndA" --layers 9+11+13+15+17+19+21 --max-tok 8192 --rank 16 --out "$NTDIFF_ROOT/runs/py/rd9a_rdRND_r16/res"
# fit of the readout rotation
python "$EXPERIMENTS/rotation/rot_jfit.py" --held-frac 0.2 --max-tok 4096 --max-tokens 440000 --min-count 5 --out "$NTDIFF_ROOT/runs/py/rd9a_jfit_rnd/res" --pairs 17:26+19:28+21:30 --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rd9a_rdRND_r16/res" --rec "$NTDIFF_ROOT/models/base9b" --seed 0 --seed-diff "$NTDIFF_ROOT/runs/py/rld_raw_rndA" --seed-gain 0.1 --seed-min-count 3 --seed-per-seq 4 --seed-skip-first 4 --seed-weights 0.3 --seq-offset 0 --seq-stride 2 --skip-first 16 --src "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_rndA"
# write
python "$EXPERIMENTS/rotation/rdiff_apply_b.py" --alpha 2.0 --basis-file "$NTDIFF_ROOT/runs/py/rd9a_jfit_rnd/res/basis_seed0.3.npz" --basis-key plain --build ckpt --fit linear --lambdas 1e-1 --map 17:26+19:28+21:30 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rd9a_rnd_a2_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/rld_raw_rndA" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rd9a_rdRND_r16/res" --rec "$NTDIFF_ROOT/models/base9b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_rndA" --weight none
```

realized R2 per layer pair: 17:26 0.63, 19:28 0.68, 21:30 0.69

### `rd9a_rule_a2`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/memit_rule_A" --file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --layers 9+11+13+15+17+19+21 --max-tok 8192 --rank 16 --out "$NTDIFF_ROOT/runs/py/rdBL_r16/res"
# fit of the readout rotation
python "$EXPERIMENTS/rotation/rot_jfit.py" --held-frac 0.2 --max-tok 4096 --max-tokens 440000 --min-count 5 --out "$NTDIFF_ROOT/runs/py/jfitSE_rule_9b_t3/res" --pairs 17:26+19:28+21:30 --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/base9b" --seed 0 --seed-diff "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --seed-gain 0.1 --seed-min-count 3 --seed-per-seq 4 --seed-skip-first 4 --seed-weights 0.1+0.3+1 --seq-stride 2 --skip-first 16 --src "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA"
# write
python "$EXPERIMENTS/rotation/rdiff_apply_b.py" --alpha 2.0 --basis-file "$NTDIFF_ROOT/runs/py/jfitSE_rule_9b_t3/res/basis_seed0.3.npz" --basis-key plain --build ckpt --fit linear --lambdas 1e-1 --map 17:26+19:28+21:30 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rd9a_rule_a2_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/base9b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --weight none
```

realized R2 per layer pair: 17:26 0.72, 19:28 0.76, 21:30 0.81

### `rdFT_2b_ctl`

```bash
# record
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/runs/consume/rule_08_A/ckpt" --file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --layers 9+11+13+15+17+19+21 --max-tok 8192 --rank 16 --out "$NTDIFF_ROOT/runs/py/rdFT_r16/res"
# write
python "$EXPERIMENTS/rotation/rdiff_apply.py" --alpha 1.0 --build ckpt --control-basis 0 --fit linear --lambdas 1e-1 --map 9:9+11:11+13:13+15:15+17:17+19:19+21:21 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdFT_2b_ctl_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdFT_r16/res" --rec "$NTDIFF_ROOT/models/base2b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --weight none
```

realized R2 per layer pair: 11:11 -0.01, 13:13 -0.01, 15:15 -0.04, 17:17 -0.02, 19:19 -0.06, 21:21 -0.04, 9:9 0.00

### `rdK2_2b_ctl`

```bash
# record
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/memit_rule2_A" --file "$NTDIFF_ROOT/runs/py/rld2_raw_rule2A" --layers 9+11+13+15+17+19+21 --max-tok 8192 --rank 16 --out "$NTDIFF_ROOT/runs/py/rdK2_r16/res"
# write
python "$EXPERIMENTS/rotation/rdiff_apply.py" --alpha 1.0 --build ckpt --control-basis 0 --fit linear --lambdas 1e-1 --map 9:9+11:11+13:13+15:15+17:17+19:19+21:21 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdK2_2b_ctl_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/rld2_raw_rule2A" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdK2_r16/res" --rec "$NTDIFF_ROOT/models/base2b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld2_raw_rule2A" --weight none
```

realized R2 per layer pair: 11:11 0.01, 13:13 0.11, 15:15 0.11, 17:17 0.12, 19:19 0.10, 21:21 0.10, 9:9 0.01

### `rdK3_2b_ctl`

```bash
# record
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/memit_rule3_A" --file "$NTDIFF_ROOT/runs/py/rld3_raw_rule3A" --layers 9+11+13+15+17+19+21 --max-tok 8192 --rank 16 --out "$NTDIFF_ROOT/runs/py/rdK3_r16/res"
# write
python "$EXPERIMENTS/rotation/rdiff_apply.py" --alpha 1.0 --build ckpt --control-basis 0 --fit linear --lambdas 1e-1 --map 9:9+11:11+13:13+15:15+17:17+19:19+21:21 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdK3_2b_ctl_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/rld3_raw_rule3A" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdK3_r16/res" --rec "$NTDIFF_ROOT/models/base2b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld3_raw_rule3A" --weight none
```

realized R2 per layer pair: 11:11 0.09, 13:13 0.09, 15:15 0.08, 17:17 0.04, 19:19 0.08, 21:21 0.07, 9:9 -0.01

### `rdRN_27b_t3_seed0p1`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/memit_rnd_A" --file "$NTDIFF_ROOT/runs/py/rld_raw_rndA" --layers 9+11+13+15+17+19+21 --max-tok 8192 --rank 16 --out "$NTDIFF_ROOT/runs/py/rd9a_rdRND_r16/res"
# fit of the readout rotation
python "$EXPERIMENTS/rotation/rot_jfit.py" --held-frac 0.2 --max-tok 4096 --max-tokens 220000 --min-count 4 --out "$NTDIFF_ROOT/runs/py/jfitRN_27b_t3/res" --pairs 17:52+19:60+21:62 --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rd9a_rdRND_r16/res" --rec "$NTDIFF_ROOT/models/base27b" --seed 0 --seed-diff "$NTDIFF_ROOT/runs/py/rld_raw_rndA" --seed-gain 0.1 --seed-min-count 3 --seed-per-seq 2 --seed-skip-first 4 --seed-weights 0.1+0.3+1 --seq-offset 0 --seq-stride 4 --skip-first 16 --src "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_rndA"
# write
python "$EXPERIMENTS/rotation/rdiff_apply_b.py" --alpha 1.0 --basis-file "$NTDIFF_ROOT/runs/py/jfitRN_27b_t3/res/basis_seed0.1.npz" --basis-key plain --build ckpt --fit linear --lambdas 1e-1 --map 17:52+19:60+21:62 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdRN_27b_t3_seed0p1_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/rld_raw_rndA" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rd9a_rdRND_r16/res" --rec "$NTDIFF_ROOT/models/base27b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_rndA" --weight none
```

realized R2 per layer pair: 17:52 0.67, 19:60 0.70, 21:62 0.71

### `rdRN_27b_t3_seed0p3`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/memit_rnd_A" --file "$NTDIFF_ROOT/runs/py/rld_raw_rndA" --layers 9+11+13+15+17+19+21 --max-tok 8192 --rank 16 --out "$NTDIFF_ROOT/runs/py/rd9a_rdRND_r16/res"
# fit of the readout rotation
python "$EXPERIMENTS/rotation/rot_jfit.py" --held-frac 0.2 --max-tok 4096 --max-tokens 220000 --min-count 4 --out "$NTDIFF_ROOT/runs/py/jfitRN_27b_t3/res" --pairs 17:52+19:60+21:62 --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rd9a_rdRND_r16/res" --rec "$NTDIFF_ROOT/models/base27b" --seed 0 --seed-diff "$NTDIFF_ROOT/runs/py/rld_raw_rndA" --seed-gain 0.1 --seed-min-count 3 --seed-per-seq 2 --seed-skip-first 4 --seed-weights 0.1+0.3+1 --seq-offset 0 --seq-stride 4 --skip-first 16 --src "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_rndA"
# write
python "$EXPERIMENTS/rotation/rdiff_apply_b.py" --alpha 1.0 --basis-file "$NTDIFF_ROOT/runs/py/jfitRN_27b_t3/res/basis_seed0.3.npz" --basis-key plain --build ckpt --fit linear --lambdas 1e-1 --map 17:52+19:60+21:62 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdRN_27b_t3_seed0p3_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/rld_raw_rndA" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rd9a_rdRND_r16/res" --rec "$NTDIFF_ROOT/models/base27b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_rndA" --weight none
```

realized R2 per layer pair: 17:52 0.67, 19:60 0.70, 21:62 0.72

### `rdRN_27b_t3_seed1`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/memit_rnd_A" --file "$NTDIFF_ROOT/runs/py/rld_raw_rndA" --layers 9+11+13+15+17+19+21 --max-tok 8192 --rank 16 --out "$NTDIFF_ROOT/runs/py/rd9a_rdRND_r16/res"
# fit of the readout rotation
python "$EXPERIMENTS/rotation/rot_jfit.py" --held-frac 0.2 --max-tok 4096 --max-tokens 220000 --min-count 4 --out "$NTDIFF_ROOT/runs/py/jfitRN_27b_t3/res" --pairs 17:52+19:60+21:62 --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rd9a_rdRND_r16/res" --rec "$NTDIFF_ROOT/models/base27b" --seed 0 --seed-diff "$NTDIFF_ROOT/runs/py/rld_raw_rndA" --seed-gain 0.1 --seed-min-count 3 --seed-per-seq 2 --seed-skip-first 4 --seed-weights 0.1+0.3+1 --seq-offset 0 --seq-stride 4 --skip-first 16 --src "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_rndA"
# write
python "$EXPERIMENTS/rotation/rdiff_apply_b.py" --alpha 1.0 --basis-file "$NTDIFF_ROOT/runs/py/jfitRN_27b_t3/res/basis_seed1.npz" --basis-key plain --build ckpt --fit linear --lambdas 1e-1 --map 17:52+19:60+21:62 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdRN_27b_t3_seed1_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/rld_raw_rndA" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rd9a_rdRND_r16/res" --rec "$NTDIFF_ROOT/models/base27b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_rndA" --weight none
```

realized R2 per layer pair: 17:52 0.67, 19:60 0.70, 21:62 0.72

### `rdRN_2b_l7_seed0p1`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/memit_rnd_A" --file "$NTDIFF_ROOT/runs/py/rld_raw_rndA" --layers 9+11+13+15+17+19+21 --max-tok 8192 --rank 16 --out "$NTDIFF_ROOT/runs/py/rd9a_rdRND_r16/res"
# fit of the readout rotation
python "$EXPERIMENTS/rotation/rot_jfit.py" --held-frac 0.2 --max-tok 4096 --max-tokens 440000 --min-count 5 --out "$NTDIFF_ROOT/runs/py/jfitRN_2b_l7/res" --pairs 9:9+11:11+13:13+15:15+17:17+19:19+21:21 --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rd9a_rdRND_r16/res" --rec "$NTDIFF_ROOT/models/base2b" --seed 0 --seed-diff "$NTDIFF_ROOT/runs/py/rld_raw_rndA" --seed-gain 0.1 --seed-min-count 3 --seed-per-seq 4 --seed-skip-first 4 --seed-weights 0.1+0.3+1 --seq-offset 0 --seq-stride 2 --skip-first 16 --src "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_rndA"
# write
python "$EXPERIMENTS/rotation/rdiff_apply_b.py" --alpha 1.0 --basis-file "$NTDIFF_ROOT/runs/py/jfitRN_2b_l7/res/basis_seed0.1.npz" --basis-key plain --build ckpt --fit linear --lambdas 1e-1 --map 9:9+11:11+13:13+15:15+17:17+19:19+21:21 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdRN_2b_l7_seed0p1_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/rld_raw_rndA" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rd9a_rdRND_r16/res" --rec "$NTDIFF_ROOT/models/base2b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_rndA" --weight none
```

realized R2 per layer pair: 11:11 0.78, 13:13 0.79, 15:15 0.78, 17:17 0.78, 19:19 0.78, 21:21 0.82, 9:9 0.74

### `rdRN_2b_l7_seed0p3`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/memit_rnd_A" --file "$NTDIFF_ROOT/runs/py/rld_raw_rndA" --layers 9+11+13+15+17+19+21 --max-tok 8192 --rank 16 --out "$NTDIFF_ROOT/runs/py/rd9a_rdRND_r16/res"
# fit of the readout rotation
python "$EXPERIMENTS/rotation/rot_jfit.py" --held-frac 0.2 --max-tok 4096 --max-tokens 440000 --min-count 5 --out "$NTDIFF_ROOT/runs/py/jfitRN_2b_l7/res" --pairs 9:9+11:11+13:13+15:15+17:17+19:19+21:21 --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rd9a_rdRND_r16/res" --rec "$NTDIFF_ROOT/models/base2b" --seed 0 --seed-diff "$NTDIFF_ROOT/runs/py/rld_raw_rndA" --seed-gain 0.1 --seed-min-count 3 --seed-per-seq 4 --seed-skip-first 4 --seed-weights 0.1+0.3+1 --seq-offset 0 --seq-stride 2 --skip-first 16 --src "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_rndA"
# write
python "$EXPERIMENTS/rotation/rdiff_apply_b.py" --alpha 1.0 --basis-file "$NTDIFF_ROOT/runs/py/jfitRN_2b_l7/res/basis_seed0.3.npz" --basis-key plain --build ckpt --fit linear --lambdas 1e-1 --map 9:9+11:11+13:13+15:15+17:17+19:19+21:21 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdRN_2b_l7_seed0p3_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/rld_raw_rndA" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rd9a_rdRND_r16/res" --rec "$NTDIFF_ROOT/models/base2b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_rndA" --weight none
```

realized R2 per layer pair: 11:11 0.78, 13:13 0.79, 15:15 0.78, 17:17 0.78, 19:19 0.79, 21:21 0.82, 9:9 0.74

### `rdRN_2b_l7_seed1`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/memit_rnd_A" --file "$NTDIFF_ROOT/runs/py/rld_raw_rndA" --layers 9+11+13+15+17+19+21 --max-tok 8192 --rank 16 --out "$NTDIFF_ROOT/runs/py/rd9a_rdRND_r16/res"
# fit of the readout rotation
python "$EXPERIMENTS/rotation/rot_jfit.py" --held-frac 0.2 --max-tok 4096 --max-tokens 440000 --min-count 5 --out "$NTDIFF_ROOT/runs/py/jfitRN_2b_l7/res" --pairs 9:9+11:11+13:13+15:15+17:17+19:19+21:21 --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rd9a_rdRND_r16/res" --rec "$NTDIFF_ROOT/models/base2b" --seed 0 --seed-diff "$NTDIFF_ROOT/runs/py/rld_raw_rndA" --seed-gain 0.1 --seed-min-count 3 --seed-per-seq 4 --seed-skip-first 4 --seed-weights 0.1+0.3+1 --seq-offset 0 --seq-stride 2 --skip-first 16 --src "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_rndA"
# write
python "$EXPERIMENTS/rotation/rdiff_apply_b.py" --alpha 1.0 --basis-file "$NTDIFF_ROOT/runs/py/jfitRN_2b_l7/res/basis_seed1.npz" --basis-key plain --build ckpt --fit linear --lambdas 1e-1 --map 9:9+11:11+13:13+15:15+17:17+19:19+21:21 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdRN_2b_l7_seed1_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/rld_raw_rndA" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rd9a_rdRND_r16/res" --rec "$NTDIFF_ROOT/models/base2b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_rndA" --weight none
```

realized R2 per layer pair: 11:11 0.78, 13:13 0.79, 15:15 0.78, 17:17 0.78, 19:19 0.79, 21:21 0.83, 9:9 0.74

### `rdRN_4b_t3_seed0p1`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/memit_rnd_A" --file "$NTDIFF_ROOT/runs/py/rld_raw_rndA" --layers 9+11+13+15+17+19+21 --max-tok 8192 --rank 16 --out "$NTDIFF_ROOT/runs/py/rd9a_rdRND_r16/res"
# fit of the readout rotation
python "$EXPERIMENTS/rotation/rot_jfit.py" --held-frac 0.2 --max-tok 4096 --max-tokens 440000 --min-count 5 --out "$NTDIFF_ROOT/runs/py/jfitRN_4b_t3/res" --pairs 17:26+19:28+21:30 --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rd9a_rdRND_r16/res" --rec "$NTDIFF_ROOT/models/base4b" --seed 0 --seed-diff "$NTDIFF_ROOT/runs/py/rld_raw_rndA" --seed-gain 0.1 --seed-min-count 3 --seed-per-seq 4 --seed-skip-first 4 --seed-weights 0.1+0.3+1 --seq-offset 0 --seq-stride 2 --skip-first 16 --src "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_rndA"
# write
python "$EXPERIMENTS/rotation/rdiff_apply_b.py" --alpha 1.0 --basis-file "$NTDIFF_ROOT/runs/py/jfitRN_4b_t3/res/basis_seed0.1.npz" --basis-key plain --build ckpt --fit linear --lambdas 1e-1 --map 17:26+19:28+21:30 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdRN_4b_t3_seed0p1_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/rld_raw_rndA" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rd9a_rdRND_r16/res" --rec "$NTDIFF_ROOT/models/base4b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_rndA" --weight none
```

realized R2 per layer pair: 17:26 0.61, 19:28 0.65, 21:30 0.66

### `rdRN_4b_t3_seed0p3`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/memit_rnd_A" --file "$NTDIFF_ROOT/runs/py/rld_raw_rndA" --layers 9+11+13+15+17+19+21 --max-tok 8192 --rank 16 --out "$NTDIFF_ROOT/runs/py/rd9a_rdRND_r16/res"
# fit of the readout rotation
python "$EXPERIMENTS/rotation/rot_jfit.py" --held-frac 0.2 --max-tok 4096 --max-tokens 440000 --min-count 5 --out "$NTDIFF_ROOT/runs/py/jfitRN_4b_t3/res" --pairs 17:26+19:28+21:30 --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rd9a_rdRND_r16/res" --rec "$NTDIFF_ROOT/models/base4b" --seed 0 --seed-diff "$NTDIFF_ROOT/runs/py/rld_raw_rndA" --seed-gain 0.1 --seed-min-count 3 --seed-per-seq 4 --seed-skip-first 4 --seed-weights 0.1+0.3+1 --seq-offset 0 --seq-stride 2 --skip-first 16 --src "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_rndA"
# write
python "$EXPERIMENTS/rotation/rdiff_apply_b.py" --alpha 1.0 --basis-file "$NTDIFF_ROOT/runs/py/jfitRN_4b_t3/res/basis_seed0.3.npz" --basis-key plain --build ckpt --fit linear --lambdas 1e-1 --map 17:26+19:28+21:30 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdRN_4b_t3_seed0p3_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/rld_raw_rndA" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rd9a_rdRND_r16/res" --rec "$NTDIFF_ROOT/models/base4b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_rndA" --weight none
```

realized R2 per layer pair: 17:26 0.61, 19:28 0.65, 21:30 0.66

### `rdRN_4b_t3_seed1`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/memit_rnd_A" --file "$NTDIFF_ROOT/runs/py/rld_raw_rndA" --layers 9+11+13+15+17+19+21 --max-tok 8192 --rank 16 --out "$NTDIFF_ROOT/runs/py/rd9a_rdRND_r16/res"
# fit of the readout rotation
python "$EXPERIMENTS/rotation/rot_jfit.py" --held-frac 0.2 --max-tok 4096 --max-tokens 440000 --min-count 5 --out "$NTDIFF_ROOT/runs/py/jfitRN_4b_t3/res" --pairs 17:26+19:28+21:30 --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rd9a_rdRND_r16/res" --rec "$NTDIFF_ROOT/models/base4b" --seed 0 --seed-diff "$NTDIFF_ROOT/runs/py/rld_raw_rndA" --seed-gain 0.1 --seed-min-count 3 --seed-per-seq 4 --seed-skip-first 4 --seed-weights 0.1+0.3+1 --seq-offset 0 --seq-stride 2 --skip-first 16 --src "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_rndA"
# write
python "$EXPERIMENTS/rotation/rdiff_apply_b.py" --alpha 1.0 --basis-file "$NTDIFF_ROOT/runs/py/jfitRN_4b_t3/res/basis_seed1.npz" --basis-key plain --build ckpt --fit linear --lambdas 1e-1 --map 17:26+19:28+21:30 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdRN_4b_t3_seed1_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/rld_raw_rndA" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rd9a_rdRND_r16/res" --rec "$NTDIFF_ROOT/models/base4b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_rndA" --weight none
```

realized R2 per layer pair: 17:26 0.61, 19:28 0.65, 21:30 0.66

### `rdRN_phi4mr_seed0p3`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/memit_rnd_A" --file "$NTDIFF_ROOT/runs/py/rld_raw_rndA" --layers 9+11+13+15+17+19+21 --max-tok 8192 --rank 16 --out "$NTDIFF_ROOT/runs/py/rd9a_rdRND_r16/res"
# fit of the readout rotation
python "$EXPERIMENTS/rotation/rot_jfit.py" --held-frac 0.2 --max-tok 4096 --max-tokens 440000 --min-count 3 --out "$NTDIFF_ROOT/runs/py/jfitRN_phi4mr/res" --pairs 9:12+11:15+13:18+15:20+17:23+19:26+21:28 --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rd9a_rdRND_r16/res" --rec "$NTDIFF_ROOT/models/phi4mr" --rec-file "$NTDIFF_ROOT/runs/py/xf4_phi4mr_raw_rndA" --seed 0 --seed-diff "$NTDIFF_ROOT/runs/py/rld_raw_rndA" --seed-gain 0.1 --seed-min-count 3 --seed-per-seq 4 --seed-skip-first 4 --seed-weights 0.3+1 --seq-offset 0 --seq-stride 2 --skip-first 16 --src "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_rndA"
# write
python "$EXPERIMENTS/rotation/rdiff_apply_b.py" --alpha 1.0 --basis-file "$NTDIFF_ROOT/runs/py/jfitRN_phi4mr/res/basis_seed0.3.npz" --basis-key plain --build ckpt --fit linear --lambdas 1e-1 --map 9:12+11:15+13:18+15:20+17:23+19:26+21:28 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdRN_phi4mr_seed0p3_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/xf4_phi4mr_raw_rndA" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rd9a_rdRND_r16/res" --rec "$NTDIFF_ROOT/models/phi4mr" --rec-file "$NTDIFF_ROOT/runs/py/xf4_phi4mr_raw_rndA" --skip-first 4 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_rndA" --weight none
```

realized R2 per layer pair: 11:15 0.72, 13:18 0.72, 15:20 0.68, 17:23 0.62, 19:26 0.60, 21:28 0.57, 9:12 0.67

### `rdRN_phi4mr_seed1`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/memit_rnd_A" --file "$NTDIFF_ROOT/runs/py/rld_raw_rndA" --layers 9+11+13+15+17+19+21 --max-tok 8192 --rank 16 --out "$NTDIFF_ROOT/runs/py/rd9a_rdRND_r16/res"
# fit of the readout rotation
python "$EXPERIMENTS/rotation/rot_jfit.py" --held-frac 0.2 --max-tok 4096 --max-tokens 440000 --min-count 3 --out "$NTDIFF_ROOT/runs/py/jfitRN_phi4mr/res" --pairs 9:12+11:15+13:18+15:20+17:23+19:26+21:28 --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rd9a_rdRND_r16/res" --rec "$NTDIFF_ROOT/models/phi4mr" --rec-file "$NTDIFF_ROOT/runs/py/xf4_phi4mr_raw_rndA" --seed 0 --seed-diff "$NTDIFF_ROOT/runs/py/rld_raw_rndA" --seed-gain 0.1 --seed-min-count 3 --seed-per-seq 4 --seed-skip-first 4 --seed-weights 0.3+1 --seq-offset 0 --seq-stride 2 --skip-first 16 --src "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_rndA"
# write
python "$EXPERIMENTS/rotation/rdiff_apply_b.py" --alpha 1.0 --basis-file "$NTDIFF_ROOT/runs/py/jfitRN_phi4mr/res/basis_seed1.npz" --basis-key plain --build ckpt --fit linear --lambdas 1e-1 --map 9:12+11:15+13:18+15:20+17:23+19:26+21:28 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdRN_phi4mr_seed1_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/xf4_phi4mr_raw_rndA" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rd9a_rdRND_r16/res" --rec "$NTDIFF_ROOT/models/phi4mr" --rec-file "$NTDIFF_ROOT/runs/py/xf4_phi4mr_raw_rndA" --skip-first 4 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_rndA" --weight none
```

realized R2 per layer pair: 11:15 0.72, 13:18 0.72, 15:20 0.68, 17:23 0.61, 19:26 0.59, 21:28 0.56, 9:12 0.67

### `rdRN_qwen3_4b_seed0p3`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/memit_rnd_A" --file "$NTDIFF_ROOT/runs/py/rld_raw_rndA" --layers 9+11+13+15+17+19+21 --max-tok 8192 --rank 16 --out "$NTDIFF_ROOT/runs/py/rd9a_rdRND_r16/res"
# fit of the readout rotation
python "$EXPERIMENTS/rotation/rot_jfit.py" --held-frac 0.2 --max-tok 4096 --max-tokens 440000 --min-count 3 --out "$NTDIFF_ROOT/runs/py/jfitRN_qwen3_4b/res" --pairs 9:14+11:17+13:20+15:23+17:26+19:29+21:32 --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rd9a_rdRND_r16/res" --rec "$NTDIFF_ROOT/models/qwen3_4b" --rec-file "$NTDIFF_ROOT/runs/py/xf4_qwen3_4b_raw_rndA" --seed 0 --seed-diff "$NTDIFF_ROOT/runs/py/rld_raw_rndA" --seed-gain 0.1 --seed-min-count 3 --seed-per-seq 4 --seed-skip-first 4 --seed-weights 0.3+1 --seq-offset 0 --seq-stride 2 --skip-first 16 --src "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_rndA"
# write
python "$EXPERIMENTS/rotation/rdiff_apply_b.py" --alpha 1.0 --basis-file "$NTDIFF_ROOT/runs/py/jfitRN_qwen3_4b/res/basis_seed0.3.npz" --basis-key plain --build ckpt --fit linear --lambdas 1e-1 --map 9:14+11:17+13:20+15:23+17:26+19:29+21:32 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdRN_qwen3_4b_seed0p3_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/xf4_qwen3_4b_raw_rndA" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rd9a_rdRND_r16/res" --rec "$NTDIFF_ROOT/models/qwen3_4b" --rec-file "$NTDIFF_ROOT/runs/py/xf4_qwen3_4b_raw_rndA" --skip-first 4 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_rndA" --weight none
```

realized R2 per layer pair: 11:17 0.73, 13:20 0.79, 15:23 0.75, 17:26 0.69, 19:29 0.67, 21:32 0.66, 9:14 0.72

### `rdRN_qwen3_4b_seed1`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/memit_rnd_A" --file "$NTDIFF_ROOT/runs/py/rld_raw_rndA" --layers 9+11+13+15+17+19+21 --max-tok 8192 --rank 16 --out "$NTDIFF_ROOT/runs/py/rd9a_rdRND_r16/res"
# fit of the readout rotation
python "$EXPERIMENTS/rotation/rot_jfit.py" --held-frac 0.2 --max-tok 4096 --max-tokens 440000 --min-count 3 --out "$NTDIFF_ROOT/runs/py/jfitRN_qwen3_4b/res" --pairs 9:14+11:17+13:20+15:23+17:26+19:29+21:32 --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rd9a_rdRND_r16/res" --rec "$NTDIFF_ROOT/models/qwen3_4b" --rec-file "$NTDIFF_ROOT/runs/py/xf4_qwen3_4b_raw_rndA" --seed 0 --seed-diff "$NTDIFF_ROOT/runs/py/rld_raw_rndA" --seed-gain 0.1 --seed-min-count 3 --seed-per-seq 4 --seed-skip-first 4 --seed-weights 0.3+1 --seq-offset 0 --seq-stride 2 --skip-first 16 --src "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_rndA"
# write
python "$EXPERIMENTS/rotation/rdiff_apply_b.py" --alpha 1.0 --basis-file "$NTDIFF_ROOT/runs/py/jfitRN_qwen3_4b/res/basis_seed1.npz" --basis-key plain --build ckpt --fit linear --lambdas 1e-1 --map 9:14+11:17+13:20+15:23+17:26+19:29+21:32 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdRN_qwen3_4b_seed1_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/xf4_qwen3_4b_raw_rndA" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rd9a_rdRND_r16/res" --rec "$NTDIFF_ROOT/models/qwen3_4b" --rec-file "$NTDIFF_ROOT/runs/py/xf4_qwen3_4b_raw_rndA" --skip-first 4 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_rndA" --weight none
```

realized R2 per layer pair: 11:17 0.73, 13:20 0.79, 15:23 0.76, 17:26 0.70, 19:29 0.68, 21:32 0.67, 9:14 0.72

### `rdRN_r1llama8b_seed0p3`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/memit_rnd_A" --file "$NTDIFF_ROOT/runs/py/rld_raw_rndA" --layers 9+11+13+15+17+19+21 --max-tok 8192 --rank 16 --out "$NTDIFF_ROOT/runs/py/rd9a_rdRND_r16/res"
# fit of the readout rotation
python "$EXPERIMENTS/rotation/rot_jfit.py" --held-frac 0.2 --max-tok 4096 --max-tokens 440000 --min-count 3 --out "$NTDIFF_ROOT/runs/py/jfitRN_r1llama8b/res" --pairs 9:12+11:15+13:18+15:20+17:23+19:26+21:28 --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rd9a_rdRND_r16/res" --rec "$NTDIFF_ROOT/models/r1llama8b" --rec-file "$NTDIFF_ROOT/runs/py/xf4_r1llama8b_raw_rndA" --seed 0 --seed-diff "$NTDIFF_ROOT/runs/py/rld_raw_rndA" --seed-gain 0.1 --seed-min-count 3 --seed-per-seq 4 --seed-skip-first 4 --seed-weights 0.3+1 --seq-offset 0 --seq-stride 2 --skip-first 16 --src "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_rndA"
# write
python "$EXPERIMENTS/rotation/rdiff_apply_b.py" --alpha 1.0 --basis-file "$NTDIFF_ROOT/runs/py/jfitRN_r1llama8b/res/basis_seed0.3.npz" --basis-key plain --build ckpt --fit linear --lambdas 1e-1 --map 9:12+11:15+13:18+15:20+17:23+19:26+21:28 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdRN_r1llama8b_seed0p3_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/xf4_r1llama8b_raw_rndA" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rd9a_rdRND_r16/res" --rec "$NTDIFF_ROOT/models/r1llama8b" --rec-file "$NTDIFF_ROOT/runs/py/xf4_r1llama8b_raw_rndA" --skip-first 4 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_rndA" --weight none
```

realized R2 per layer pair: 11:15 0.77, 13:18 0.78, 15:20 0.75, 17:23 0.71, 19:26 0.71, 21:28 0.70, 9:12 0.72

### `rdRN_r1llama8b_seed1`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/memit_rnd_A" --file "$NTDIFF_ROOT/runs/py/rld_raw_rndA" --layers 9+11+13+15+17+19+21 --max-tok 8192 --rank 16 --out "$NTDIFF_ROOT/runs/py/rd9a_rdRND_r16/res"
# fit of the readout rotation
python "$EXPERIMENTS/rotation/rot_jfit.py" --held-frac 0.2 --max-tok 4096 --max-tokens 440000 --min-count 3 --out "$NTDIFF_ROOT/runs/py/jfitRN_r1llama8b/res" --pairs 9:12+11:15+13:18+15:20+17:23+19:26+21:28 --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rd9a_rdRND_r16/res" --rec "$NTDIFF_ROOT/models/r1llama8b" --rec-file "$NTDIFF_ROOT/runs/py/xf4_r1llama8b_raw_rndA" --seed 0 --seed-diff "$NTDIFF_ROOT/runs/py/rld_raw_rndA" --seed-gain 0.1 --seed-min-count 3 --seed-per-seq 4 --seed-skip-first 4 --seed-weights 0.3+1 --seq-offset 0 --seq-stride 2 --skip-first 16 --src "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_rndA"
# write
python "$EXPERIMENTS/rotation/rdiff_apply_b.py" --alpha 1.0 --basis-file "$NTDIFF_ROOT/runs/py/jfitRN_r1llama8b/res/basis_seed1.npz" --basis-key plain --build ckpt --fit linear --lambdas 1e-1 --map 9:12+11:15+13:18+15:20+17:23+19:26+21:28 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdRN_r1llama8b_seed1_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/xf4_r1llama8b_raw_rndA" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rd9a_rdRND_r16/res" --rec "$NTDIFF_ROOT/models/r1llama8b" --rec-file "$NTDIFF_ROOT/runs/py/xf4_r1llama8b_raw_rndA" --skip-first 4 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_rndA" --weight none
```

realized R2 per layer pair: 11:15 0.77, 13:18 0.78, 15:20 0.75, 17:23 0.71, 19:26 0.72, 21:28 0.70, 9:12 0.72

### `rdRN_smol17_seed0p3`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/memit_rnd_A" --file "$NTDIFF_ROOT/runs/py/rld_raw_rndA" --layers 9+11+13+15+17+19+21 --max-tok 8192 --rank 16 --out "$NTDIFF_ROOT/runs/py/rd9a_rdRND_r16/res"
# fit of the readout rotation
python "$EXPERIMENTS/rotation/rot_jfit.py" --held-frac 0.2 --max-tok 4096 --max-tokens 440000 --min-count 3 --out "$NTDIFF_ROOT/runs/py/jfitRN_smol17/res" --pairs 9:9+11:11+13:13+15:15+17:17+19:19+21:21 --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rd9a_rdRND_r16/res" --rec "$NTDIFF_ROOT/models/smol17" --rec-file "$NTDIFF_ROOT/runs/py/xf_smol17_raw_rndA" --seed 0 --seed-diff "$NTDIFF_ROOT/runs/py/rld_raw_rndA" --seed-gain 0.1 --seed-min-count 3 --seed-per-seq 4 --seed-skip-first 4 --seed-weights 0.3+1 --seq-offset 0 --seq-stride 2 --skip-first 16 --src "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_rndA"
# write
python "$EXPERIMENTS/rotation/rdiff_apply_b.py" --alpha 1.0 --basis-file "$NTDIFF_ROOT/runs/py/jfitRN_smol17/res/basis_seed0.3.npz" --basis-key plain --build ckpt --fit linear --lambdas 1e-1 --map 9:9+11:11+13:13+15:15+17:17+19:19+21:21 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdRN_smol17_seed0p3_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/xf_smol17_raw_rndA" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rd9a_rdRND_r16/res" --rec "$NTDIFF_ROOT/models/smol17" --rec-file "$NTDIFF_ROOT/runs/py/xf_smol17_raw_rndA" --skip-first 4 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_rndA" --weight none
```

realized R2 per layer pair: 11:11 0.80, 13:13 0.81, 15:15 0.78, 17:17 0.73, 19:19 0.74, 21:21 0.74, 9:9 0.74

### `rdRN_smol17_seed1`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/memit_rnd_A" --file "$NTDIFF_ROOT/runs/py/rld_raw_rndA" --layers 9+11+13+15+17+19+21 --max-tok 8192 --rank 16 --out "$NTDIFF_ROOT/runs/py/rd9a_rdRND_r16/res"
# fit of the readout rotation
python "$EXPERIMENTS/rotation/rot_jfit.py" --held-frac 0.2 --max-tok 4096 --max-tokens 440000 --min-count 3 --out "$NTDIFF_ROOT/runs/py/jfitRN_smol17/res" --pairs 9:9+11:11+13:13+15:15+17:17+19:19+21:21 --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rd9a_rdRND_r16/res" --rec "$NTDIFF_ROOT/models/smol17" --rec-file "$NTDIFF_ROOT/runs/py/xf_smol17_raw_rndA" --seed 0 --seed-diff "$NTDIFF_ROOT/runs/py/rld_raw_rndA" --seed-gain 0.1 --seed-min-count 3 --seed-per-seq 4 --seed-skip-first 4 --seed-weights 0.3+1 --seq-offset 0 --seq-stride 2 --skip-first 16 --src "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_rndA"
# write
python "$EXPERIMENTS/rotation/rdiff_apply_b.py" --alpha 1.0 --basis-file "$NTDIFF_ROOT/runs/py/jfitRN_smol17/res/basis_seed1.npz" --basis-key plain --build ckpt --fit linear --lambdas 1e-1 --map 9:9+11:11+13:13+15:15+17:17+19:19+21:21 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdRN_smol17_seed1_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/xf_smol17_raw_rndA" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rd9a_rdRND_r16/res" --rec "$NTDIFF_ROOT/models/smol17" --rec-file "$NTDIFF_ROOT/runs/py/xf_smol17_raw_rndA" --skip-first 4 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_rndA" --weight none
```

realized R2 per layer pair: 11:11 0.80, 13:13 0.81, 15:15 0.78, 17:17 0.73, 19:19 0.74, 21:21 0.74, 9:9 0.74

### `rdRN_smol3_3b_seed0p3`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/memit_rnd_A" --file "$NTDIFF_ROOT/runs/py/rld_raw_rndA" --layers 9+11+13+15+17+19+21 --max-tok 8192 --rank 16 --out "$NTDIFF_ROOT/runs/py/rd9a_rdRND_r16/res"
# fit of the readout rotation
python "$EXPERIMENTS/rotation/rot_jfit.py" --held-frac 0.2 --max-tok 4096 --max-tokens 440000 --min-count 3 --out "$NTDIFF_ROOT/runs/py/jfitRN_smol3_3b/res" --pairs 9:14+11:17+13:20+15:23+17:26+19:29+21:32 --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rd9a_rdRND_r16/res" --rec "$NTDIFF_ROOT/models/smol3_3b" --rec-file "$NTDIFF_ROOT/runs/py/xf4_smol3_3b_raw_rndA" --seed 0 --seed-diff "$NTDIFF_ROOT/runs/py/rld_raw_rndA" --seed-gain 0.1 --seed-min-count 3 --seed-per-seq 4 --seed-skip-first 4 --seed-weights 0.3+1 --seq-offset 0 --seq-stride 2 --skip-first 16 --src "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_rndA"
# write
python "$EXPERIMENTS/rotation/rdiff_apply_b.py" --alpha 1.0 --basis-file "$NTDIFF_ROOT/runs/py/jfitRN_smol3_3b/res/basis_seed0.3.npz" --basis-key plain --build ckpt --fit linear --lambdas 1e-1 --map 9:14+11:17+13:20+15:23+17:26+19:29+21:32 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdRN_smol3_3b_seed0p3_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/xf4_smol3_3b_raw_rndA" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rd9a_rdRND_r16/res" --rec "$NTDIFF_ROOT/models/smol3_3b" --rec-file "$NTDIFF_ROOT/runs/py/xf4_smol3_3b_raw_rndA" --skip-first 4 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_rndA" --weight none
```

realized R2 per layer pair: 11:17 0.76, 13:20 0.77, 15:23 0.75, 17:26 0.71, 19:29 0.71, 21:32 0.71, 9:14 0.70

### `rdRN_smol3_3b_seed1`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/memit_rnd_A" --file "$NTDIFF_ROOT/runs/py/rld_raw_rndA" --layers 9+11+13+15+17+19+21 --max-tok 8192 --rank 16 --out "$NTDIFF_ROOT/runs/py/rd9a_rdRND_r16/res"
# fit of the readout rotation
python "$EXPERIMENTS/rotation/rot_jfit.py" --held-frac 0.2 --max-tok 4096 --max-tokens 440000 --min-count 3 --out "$NTDIFF_ROOT/runs/py/jfitRN_smol3_3b/res" --pairs 9:14+11:17+13:20+15:23+17:26+19:29+21:32 --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rd9a_rdRND_r16/res" --rec "$NTDIFF_ROOT/models/smol3_3b" --rec-file "$NTDIFF_ROOT/runs/py/xf4_smol3_3b_raw_rndA" --seed 0 --seed-diff "$NTDIFF_ROOT/runs/py/rld_raw_rndA" --seed-gain 0.1 --seed-min-count 3 --seed-per-seq 4 --seed-skip-first 4 --seed-weights 0.3+1 --seq-offset 0 --seq-stride 2 --skip-first 16 --src "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_rndA"
# write
python "$EXPERIMENTS/rotation/rdiff_apply_b.py" --alpha 1.0 --basis-file "$NTDIFF_ROOT/runs/py/jfitRN_smol3_3b/res/basis_seed1.npz" --basis-key plain --build ckpt --fit linear --lambdas 1e-1 --map 9:14+11:17+13:20+15:23+17:26+19:29+21:32 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdRN_smol3_3b_seed1_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/xf4_smol3_3b_raw_rndA" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rd9a_rdRND_r16/res" --rec "$NTDIFF_ROOT/models/smol3_3b" --rec-file "$NTDIFF_ROOT/runs/py/xf4_smol3_3b_raw_rndA" --skip-first 4 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_rndA" --weight none
```

realized R2 per layer pair: 11:17 0.76, 13:20 0.77, 15:23 0.75, 17:26 0.71, 19:29 0.71, 21:32 0.72, 9:14 0.70

### `rdR_2b_l7_ctl`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/memit_rule_A" --file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --layers 9+11+13+15+17+19+21 --max-tok 8192 --rank 16 --out "$NTDIFF_ROOT/runs/py/rdBL_r16/res"
# write
python "$EXPERIMENTS/rotation/rdiff_apply.py" --alpha 1.0 --build ckpt --control-basis 0 --fit linear --lambdas 1e-3+1e-2+1e-1 --map 9:9+11:11+13:13+15:15+17:17+19:19+21:21 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdR_2b_l7_ctl_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/base2b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --weight none
```

realized R2 per layer pair: 11:11 0.05, 13:13 0.06, 15:15 0.07, 17:17 0.10, 19:19 0.10, 21:21 0.07, 9:9 -0.00

## Other writes

### `applyj2_plain_ruleL_2b`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/memit_rule_A" --file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --layers 9+11+13+15+17+19+21 --max-tok 8192 --rank 16 --out "$NTDIFF_ROOT/runs/py/rdBL_r16/res"
# fit of the readout rotation
python "$EXPERIMENTS/rotation/rot_jfit.py" --held-frac 0.2 --max-tok 4096 --max-tokens 400000 --min-count 5 --out "$NTDIFF_ROOT/runs/py/jfit2_ruleL_2b/res" --pairs 9:9+11:11+13:13+15:15+17:17+19:19+21:21 --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/base2b" --seed 0 --skip-first 16 --src "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA"
# write
python "$EXPERIMENTS/rotation/rdiff_apply_b.py" --alpha 1.0 --basis-file "$NTDIFF_ROOT/runs/py/jfit2_ruleL_2b/res/basis.npz" --basis-key plain --build ckpt --fit linear --lambdas 1e-3+1e-2+1e-1 --map 9:9+11:11+13:13+15:15+17:17+19:19+21:21 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/applyj2_plain_ruleL_2b_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/base2b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --weight none
```

realized R2 per layer pair: 11:11 0.81, 13:13 0.82, 15:15 0.82, 17:17 0.83, 19:19 0.82, 21:21 0.86, 9:9 0.77

### `rdBL_2b_l7`

```bash
# record (shared with other writes)
python "$EXPERIMENTS/rotation/rdiff_write.py" --base "$NTDIFF_ROOT/models/base" --edit "$NTDIFF_ROOT/models/memit_rule_A" --file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --layers 9+11+13+15+17+19+21 --max-tok 8192 --rank 16 --out "$NTDIFF_ROOT/runs/py/rdBL_r16/res"
# write
python "$EXPERIMENTS/rotation/rdiff_apply.py" --alpha 1.0 --build ckpt --fit linear --lambdas 1e-3+1e-2+1e-1 --map 9:9+11:11+13:13+15:15+17:17+19:19+21:21 --max-tok 8192 --out "$NTDIFF_ROOT/runs/py/rdBL_2b_l7_lin/res" --proxy-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --rank 16 --rdiff "$NTDIFF_ROOT/runs/py/rdBL_r16/res" --rec "$NTDIFF_ROOT/models/base2b" --skip-first 0 --src-base "$NTDIFF_ROOT/models/base" --src-file "$NTDIFF_ROOT/runs/py/rld_raw_ruleA" --weight none
```

realized R2 per layer pair: 11:11 0.82, 13:13 0.85, 15:15 0.86, 17:17 0.86, 19:19 0.85, 21:21 0.88, 9:9 0.77

