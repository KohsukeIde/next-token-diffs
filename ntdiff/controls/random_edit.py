"""Build random controls on the edit's columns with a chosen delta scale.

python -m ntdiff.controls.random_edit --base models/base --edit models/p50c \
    --seeds 0,1 --scales 1,3,5.5,8 --out models
"""
from __future__ import annotations
from typing import Any
import argparse
import json
from pathlib import Path
import shutil

import numpy as np

from ntdiff.controls import _st_numpy as S


def changed_names(base: Any, edit: Any) -> Any:
    assert base.keys() == edit.keys(), "tensor names differ"
    changed = []
    for name in sorted(base):
        dt, b = base[name]
        edt, e = edit[name]
        assert dt == edt and b.dtype == e.dtype, (name, "dtypes differ")
        assert b.shape == e.shape, (name, "shapes differ")
        if not np.array_equal(b, e):
            assert dt == "BF16" and b.dtype == np.uint16 and b.ndim == 2, name
            changed.append(name)
    assert changed, "no changed tensors"
    return changed


def draw_directions(base: Any, edit: Any, names: Any, seed: int) -> Any:
    rng = np.random.default_rng(seed)
    directions = {}
    for name in sorted(names):
        w0 = S.bf16_to_f32(base[name][1]).astype(np.float64)
        w1 = S.bf16_to_f32(edit[name][1]).astype(np.float64)
        d = w1 - w0
        cols = np.flatnonzero(np.abs(d).sum(0) > 0)
        r = rng.standard_normal((d.shape[0], len(cols)))
        r *= np.linalg.norm(d[:, cols], axis=0, keepdims=True) / np.linalg.norm(r, axis=0, keepdims=True)
        directions[name] = (w0, d, cols, r)
    return directions


def scaled_weights(w0: Any, cols: Any, r: Any, scale: float) -> Any:
    assert np.isfinite(scale) and scale > 0, "scale must be finite and positive"
    w2 = w0.copy()
    w2[:, cols] += scale * r
    return w2


def construct(base: Any, directions: Any, scale: float) -> Any:
    assert np.isfinite(scale) and scale > 0, "scale must be finite and positive"
    tensors = dict(base)
    info = {}
    for name, (w0, d, cols, r) in directions.items():
        w2 = scaled_weights(w0, cols, r, scale)
        tensors[name] = ("BF16", S.bf16_bits(w2.astype(np.float32)))
        info[name] = {"columns": len(cols), "delta_norm": float(np.linalg.norm(d)),
                      "random_norm": float(np.linalg.norm(scale * r))}
    return tensors, info


def main(argv: Any=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True)
    parser.add_argument("--edit", required=True)
    parser.add_argument("--seeds", required=True)
    parser.add_argument("--scales", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    seeds = [int(x) for x in args.seeds.split(",")]
    scales = [float(x) for x in args.scales.split(",")]
    assert all(s >= 0 for s in seeds), "seeds must be non-negative"
    assert all(np.isfinite(c) and c > 0 for c in scales), "scales must be finite and positive"
    base_path, edit_path = Path(args.base).resolve(), Path(args.edit).resolve()
    base = S.load(base_path / "model.safetensors")
    edit = S.load(edit_path / "model.safetensors")
    names = changed_names(base, edit)
    outputs = [Path(args.out) / f"rand{s}_x{format(c, 'g')}" for s in seeds for c in scales]
    assert len(set(outputs)) == len(outputs), "duplicate output model names"
    for output in outputs:
        assert not output.exists() and not output.is_symlink(), (output, "already exists")
    # Snapshot before creating outputs, which may themselves be under the base directory.
    extras = [p for p in base_path.iterdir() if p.name not in ("model.safetensors", "build.json")]
    for seed in seeds:
        directions = draw_directions(base, edit, names, seed)
        for scale in scales:
            tensors, info = construct(base, directions, scale)
            output = Path(args.out) / f"rand{seed}_x{format(scale, 'g')}"
            assert not output.exists() and not output.is_symlink(), (output, "already exists")
            output.mkdir(parents=True)
            S.save(output / "model.safetensors", tensors, {"format": "pt"})
            for source in extras:
                if source.is_dir():
                    shutil.copytree(source, output / source.name)
                else:
                    shutil.copyfile(source, output / source.name)
            note = {"kind": "random_control_scaled", "seed": seed, "scale": scale,
                    "support": "p50c columns", "base": str(base_path), "edit": str(edit_path), "info": info}
            with (output / "build.json").open("w") as f:
                json.dump(note, f, indent=1)
            print("wrote", output, flush=True)


if __name__ == "__main__":
    main()
