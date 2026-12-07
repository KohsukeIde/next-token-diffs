"""Versioned rotation-reader KL; all fixtures are local and NumPy-only."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest


spec = importlib.util.spec_from_file_location(
    "rotation_read_kl", Path(__file__).resolve().parents[1]
    / "experiments" / "rotation" / "rdiff_read.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def fixture():
    base = np.r_[.6422, 1-.6422-62e-10, np.full(62, 1e-10)]
    edit = base.copy()
    edit[0] -= .0001
    edit[1] += .0001
    # The record stores the two top-20 sets' union and pads to 40 slots.
    union = np.unique(np.r_[np.argsort(-base, kind="stable")[:20],
                            np.argsort(-edit, kind="stable")[:20]])
    ids = np.full((1, 40), -1, dtype=np.int32)
    lb = np.zeros((1, 40), dtype=np.float16)
    le = np.zeros_like(lb)
    ids[0, :len(union)] = union
    lb[0, :len(union)] = np.log(base[union])
    le[0, :len(union)] = np.log(edit[union])
    return ids, lb, le, float(np.sum(edit*np.log(edit/base)))


def bucket_reference(ids, lb, le):
    # Independent direct-probability construction; production uses log-space
    # normalization and a masked subtraction.
    out = []
    for ix, b, e in zip(ids, lb, le):
        eb, ee = np.exp(b[ix >= 0].astype(float)), np.exp(e[ix >= 0].astype(float))
        pb = np.r_[eb, np.clip(1-eb.sum(), 1e-9, 1)]
        pe = np.r_[ee, np.clip(1-ee.sum(), 1e-9, 1)]
        pb /= pb.sum()
        pe /= pe.sum()
        out.append(np.sum(pe*np.log(pe/pb)))
    return np.asarray(out)


def test_historical_default_is_unchanged():
    ids, lb, le, true_kl = fixture()
    value = module.kl_rows(ids, lb, le)
    assert true_kl > 0
    # Historical values are deliberately preserved until explicit migration.
    assert value[0] == pytest.approx(-6.199726326862378e-05, rel=1e-13)
    np.testing.assert_array_equal(value, module.kl_rows(ids, lb, le, mode="legacy"))


def test_normalized_fp16_partition_has_valid_kl():
    ids, lb, le, _ = fixture()
    actual = module.kl_rows(ids, lb, le, mode="normalized-v1")
    np.testing.assert_allclose(actual, bucket_reference(ids, lb, le), rtol=1e-10, atol=1e-15)
    assert actual[0] >= 0
    # Normalization defines a valid partition; it cannot recover lost precision.
    np.testing.assert_array_equal(module.kl_rows(ids, lb, lb, mode="normalized-v1"), [0.])


def test_normalized_probability_oracle_and_padding():
    rng = np.random.default_rng(250823)
    b = rng.dirichlet(np.ones(23), 137)
    e = rng.dirichlet(np.ones(23), 137)
    ids = np.broadcast_to(np.arange(17), (137, 17)).copy()
    lb, le = np.log(b[:, :17]).astype(np.float16), np.log(e[:, :17]).astype(np.float16)
    expected = bucket_reference(ids, lb, le)
    actual = module.kl_rows(ids, lb, le, mode="normalized-v1")
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-15)
    pi = np.pad(ids, ((0, 0), (0, 23)), constant_values=-1)
    pb = np.pad(lb, ((0, 0), (0, 23)), constant_values=123.)
    pe = np.pad(le, ((0, 0), (0, 23)), constant_values=-99.)
    np.testing.assert_allclose(module.kl_rows(pi, pb, pe, mode="normalized-v1"), actual,
                               rtol=1e-14, atol=1e-15)
    assert np.min(actual) >= 0


def test_unknown_mode_is_rejected():
    ids, lb, le, _ = fixture()
    with pytest.raises(ValueError, match="unknown KL mode"):
        module.kl_rows(ids, lb, le, mode="typo")
