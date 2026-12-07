"""The mass outside a file's stored candidates on near-deterministic rows, where 1 - sum(p_U) loses it to rounding.

ntdiff.controls.recipient_kl.outside_logmass takes it from the full log-softmax row; ntdiff.file.stamp.kl_to_orig
takes it from the stored tail (tail_b) when the file has one. Both are checked against float64 dense references.
CPU only, no model files.
"""
from __future__ import annotations
import numpy as np
import torch

from ntdiff.controls.recipient_kl import outside_logmass
from ntdiff.file.stamp import kl_to_orig


def _rows(seed: int = 0, n: int = 64, v: int = 512, k: int = 6, peak: float = 40.0):
    """Logits whose top token holds almost all of the mass (peak gap in nats); candidate ids with the top token
    first, one duplicate and one empty slot (-1) per row."""
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(n, v, generator=g, dtype=torch.float64)
    top = torch.randint(0, v, (n,), generator=g)
    logits[torch.arange(n), top] += peak
    ids = torch.full((n, k), -1, dtype=torch.long)
    for r in range(n):
        others = torch.randperm(v, generator=g)[: k - 3]
        others = others[others != top[r]][: k - 3]
        row = [int(top[r])] + others.tolist()
        row = row + [row[1]]                      # a candidate listed twice
        ids[r, : len(row)] = torch.tensor(row)    # the rest stays -1
    return logits, ids


def test_outside_logmass_matches_dense_reference():
    logits, ids = _rows()
    lp32 = logits.float().log_softmax(-1)
    got = outside_logmass(lp32, ids).double()
    lp64 = logits.log_softmax(-1)
    mask = torch.zeros_like(lp64, dtype=torch.bool)
    for r in range(ids.shape[0]):
        mask[r, ids[r][ids[r] >= 0]] = True
    ref = lp64.masked_fill(mask, float("-inf")).logsumexp(-1)
    assert torch.isfinite(got).all()
    assert (got - ref).abs().max().item() < 1e-4             # log space; the outside mass here is about e^-40
    # what the earlier formula saw on these rows: 1 - sum(p_U) over the distinct candidates is 0 or below in float32
    p_u = torch.stack([lp32[r, torch.unique(ids[r][ids[r] >= 0])].exp().sum() for r in range(ids.shape[0])])
    assert (1.0 - p_u <= 0).all()


def _stored(logits: torch.Tensor, ids: torch.Tensor, d: np.ndarray):
    """A file's arrays for these rows: fp16 log-probabilities of the original (lb) and of the edit (le = lb + d on the
    stored candidates, renormalised against the original's outside mass), the original's outside mass as tail_b."""
    lp = logits.log_softmax(-1)
    n, k = ids.shape
    lb = np.zeros((n, k), np.float16)
    le = np.zeros((n, k), np.float16)
    tail_b = np.zeros(n, np.float32)
    idn = ids.numpy().copy()
    for r in range(n):
        seen = set()
        for j, t in enumerate(idn[r]):
            if t < 0:
                continue
            if t in seen:              # stored files list each candidate once
                idn[r, j] = -1
                continue
            seen.add(t)
        valid = idn[r] >= 0
        cand = idn[r][valid]
        lpb = lp[r, cand].numpy()
        out = torch.logsumexp(lp[r].masked_fill(torch.isin(torch.arange(lp.shape[1]), torch.tensor(cand)), float("-inf")), 0).item()
        lpe = lpb + d[r, valid]
        lse = np.logaddexp(np.logaddexp.reduce(lpe), out)
        lb[r, valid] = lpb.astype(np.float16)
        le[r, valid] = (lpe - lse).astype(np.float16)
        tail_b[r] = out
    return idn, lb, le, tail_b


def _rows_spread(seed: int = 1, n: int = 64, v: int = 512, k: int = 20):
    """Rows whose k stored candidates hold all but ~1e-5 of the mass, spread over them (each near 1/k), so fp16
    rounding of their log-probabilities (~1e-3 at log 1/20) moves sum(p_U) by more than the true outside mass."""
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(n, v, generator=g, dtype=torch.float64) - 3.0
    ids = torch.stack([torch.randperm(v, generator=g)[:k] for _ in range(n)])
    logits.scatter_(1, ids, torch.randn(n, k, generator=g, dtype=torch.float64) * 0.3 + 12.0)
    return logits, ids


def test_kl_to_orig_with_stored_tail():
    logits, ids = _rows_spread()
    rng = np.random.default_rng(1)
    d = rng.normal(0, 1.0, ids.shape)
    idn, lb, le, tail_b = _stored(logits, ids, d)
    # alpha 0: the target is the original, so the KL is zero. Without the stored tail, rows whose rounded sum(p_U)
    # passes 1 come out negative; with it the KL stays zero up to float64 roundoff.
    k0_old = kl_to_orig(idn, lb, lb, alpha=0.0)
    assert k0_old.min() < -1e-6
    k0 = kl_to_orig(idn, lb, lb, alpha=0.0, tail_b=tail_b)
    assert np.abs(k0).max() < 1e-12
    # alpha 1 against a float64 dense reference built from the same stored values
    k1 = kl_to_orig(idn, le, lb, alpha=1.0, tail_b=tail_b)
    ref = np.empty(len(idn))
    for r in range(len(idn)):
        v = idn[r] >= 0
        p = np.exp(lb[r, v].astype(np.float64)); rest = np.exp(np.float64(tail_b[r]))
        z0 = p.sum() + rest; p, rest = p / z0, rest / z0
        dd = le[r, v].astype(np.float64) - lb[r, v].astype(np.float64)
        q = p * np.exp(dd); zq = q.sum() + rest
        q, qrest = q / zq, rest / zq
        ref[r] = (q * np.log(q / p)).sum() + qrest * np.log(qrest / rest)
    np.testing.assert_allclose(k1, ref, rtol=1e-9, atol=1e-12)
    assert (k1 >= -1e-12).all()
