"""One token per position for a token rule (2026-11-11, C57): the bias files of C53 / C55 move every token by a constant
per confidence bin; a token rule adds one scalar gamma[bin, bucket] to ONE token chosen from the context, so the edit
side becomes softmax(z_orig + b_bin + gamma[bin, bucket] * onehot(t)). Two choices of t:
  copy   : the token that followed the most recent earlier occurrence of the context's last 4 tokens (the token that
           would continue a repetition); bucket = match length L in 4-7 / 8-15 / 16-31 / 32-64 (code/analysis_copy.py);
  argmax : the original's own top-1 token; bucket = its probability in [0, .5) / [.5, .9) / [.9, .99) / [.99, 1].
The KL to the edit with the rule has a closed form per row (one logit changes):
  log q'_v = log q_v - log(1 - q_t + q_t e^g) (+ g at v = t), so KL' = KL + log(1 - q_t + q_t e^g) - p_t g.
"""
from __future__ import annotations
from typing import Any, TYPE_CHECKING
if TYPE_CHECKING:
    import torch
import numpy as np
import torch

NB = 4


def copy_rows(ids: list[int], st: int) -> tuple[np.ndarray, np.ndarray]:
    """(t, bucket) for the target positions st - 1 .. n - 2 of one sequence; t = -1 where no copy token."""
    n = len(ids)
    last = {}
    t = np.full(n, -1, np.int64)
    L = np.zeros(n, np.int64)
    for p in range(3, n - 1):
        key = (ids[p - 3], ids[p - 2], ids[p - 1], ids[p])
        q = last.get(key)
        if q is not None:
            t[p] = ids[q + 1]
            m = 4
            while m < 64 and q - m >= 0 and ids[q - m] == ids[p - m]:
                m += 1
            L[p] = m
        last[key] = p
    bk = np.searchsorted(np.array([8, 16, 32]), L, side="right")
    return t[st - 1:n - 1], bk[st - 1:n - 1]


def batch_copy(seqs: Any, idx: Any) -> Any:
    """copy (t, bucket) for the masked positions of collate(seqs, idx), in the same row order (batch-major)."""
    tt, bb = [], []
    for i in idx:
        assert len(seqs[i]) == 3, "token rule: sequences with a position mask are not supported"
        t, b = copy_rows(seqs[i][0], seqs[i][1])
        tt.append(t); bb.append(b)
    return torch.from_numpy(np.concatenate(tt)).cuda(), torch.from_numpy(np.concatenate(bb)).cuda()


def argmax_rows(lo: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(t, bucket) from the original's log-probs lo [N, V]."""
    pm, t = lo.max(-1)
    bk = torch.bucketize(pm.exp(), torch.tensor([0.5, 0.9, 0.99], device=lo.device), right=True)
    return t, bk


def log1mexp(x: torch.Tensor) -> torch.Tensor:
    """log(1 - e^x) for x <= 0, stable."""
    return torch.where(x > -0.6931, torch.log(-torch.expm1(x)), torch.log1p(-torch.exp(x)))


def rule_kl_delta(ls: torch.Tensor, le: torch.Tensor, t: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    """sum over rows with t >= 0 of KL(p_e || q') - KL(p_e || q), q = exp(ls) (the original + b), g per row."""
    m = t >= 0
    if not bool(m.any()):
        return ls.new_zeros(())
    r = torch.nonzero(m).squeeze(1)
    lq = ls[r, t[r]]
    lz = torch.logaddexp(log1mexp(lq.clamp(max=-1e-7)), lq + g[r])
    return (lz - le[r, t[r]].exp() * g[r]).sum()


def main() -> None:
    import argparse
    argparse.ArgumentParser(description=__doc__).parse_args()


if __name__ == "__main__":
    main()
