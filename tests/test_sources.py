"""ntdiff.sources.build.apply on a toy edit (CPU, no model files): a sparse and a low-rank edit are rebuilt to the
recorded sha256, and a base tensor that is not the one the edit was made on is refused."""
from __future__ import annotations
import hashlib
import json

import numpy as np
import pytest

from ntdiff.sources import build
from ntdiff.sources._vendor import st_numpy as S


def _sha(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def _toy(tmp_path):
    rng = np.random.default_rng(0)
    w0 = S.bf16_bits(rng.standard_normal((6, 5)).astype(np.float32))
    w1 = S.bf16_bits(rng.standard_normal((4, 3)).astype(np.float32))
    base = {"a.weight": ("BF16", w0), "b.weight": ("BF16", w1)}
    # sparse edit of a: two entries replaced
    idx_a = np.array([3, 17], np.int64)
    val_a = S.bf16_bits(np.array([0.5, -1.25], np.float32))
    e0 = w0.copy().reshape(-1); e0[idx_a] = val_a; e0 = e0.reshape(w0.shape)
    # low-rank edit of b: one outer product, then one entry replaced
    a_vec, b_vec = rng.standard_normal((4, 1)), rng.standard_normal((1, 3))
    lw = S.bf16_bits((S.bf16_to_f32(w1).astype(np.float64) + np.outer(a_vec[:, 0], b_vec[0])).astype(np.float32)).reshape(-1)
    idx_b = np.array([5], np.int64); val_b = S.bf16_bits(np.array([2.0], np.float32))
    lw[idx_b] = val_b; e1 = lw.reshape(w1.shape)
    d = tmp_path / "edit"; d.mkdir()
    np.savez(d / "edit.npz", t0_idx=idx_a, t0_val=val_a, t1_a=a_vec, t1_b=b_vec, t1_idx=idx_b, t1_val=val_b)
    man = {"tensors": [
        {"name": "a.weight", "form": "sparse", "shape": [6, 5], "base_sha256": _sha(w0), "edited_sha256": _sha(e0), "changed_entries": 2},
        {"name": "b.weight", "form": "lowrank", "shape": [4, 3], "base_sha256": _sha(w1), "edited_sha256": _sha(e1), "changed_entries": 12}]}
    json.dump(man, open(d / "manifest.json", "w"))
    return base, str(d), e0, e1


def test_apply_rebuilds_the_recorded_tensors(tmp_path):
    base, d, e0, e1 = _toy(tmp_path)
    out = build.apply(base, d)
    assert np.array_equal(out["a.weight"][1], e0) and np.array_equal(out["b.weight"][1], e1)
    assert out["a.weight"][0] == "BF16" and base["a.weight"][1] is not out["a.weight"][1]


def test_apply_refuses_another_base(tmp_path):
    base, d, _, _ = _toy(tmp_path)
    w = base["a.weight"][1].copy(); w.reshape(-1)[0] ^= 1
    with pytest.raises(AssertionError, match="differs from the one the edit was made on"):
        build.apply({**base, "a.weight": ("BF16", w)}, d)


def test_vendored_p50c_manifest_is_present():
    man = json.load(open(build.V + "/edits/p50c/manifest.json"))
    assert man["tensors"] and all({"name", "base_sha256", "edited_sha256"} <= set(t) for t in man["tensors"])
