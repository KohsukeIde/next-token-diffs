"""Construct log targets and KL objectives from recipient logits and stored diff rows.

Reads tensors only; returns tensors without file I/O. The matched objective's
first component is a gradient surrogate, and its second is the actual KL.
"""
from __future__ import annotations

import torch
from torch import Tensor

from ntdiff.controls.recipient_kl import outside_logmass


def tilt(z: Tensor, ids: Tensor, d: Tensor, al: Tensor,
         te: Tensor | None = None, target: str = "relative",
         endpoint_tail: str = "exact") -> Tensor:
    """Unnormalised log target. Empty slots in d must already be zeroed.

    For tail-aware relative training, d on U is lp_e - lp_b - ctail;
    subtracting this common tail factor leaves the outside-U tilt at zero.
    """
    iu = ids.clamp_min(0).long()
    if target == "relative":
        return z.scatter_add(1, iu, d * al[:, None])
    lz = z.log_softmax(-1)
    v = (ids >= 0)
    g = lz.gather(1, iu)
    if endpoint_tail == "exact":
        tail = outside_logmass(lz, ids.long())
        # Preserve every finite tail, however small. For an empty outside
        # support with zero source tail, direct assignment on U below is enough;
        # use a harmless denominator there to avoid -inf - -inf.
        tail = torch.where(torch.isneginf(tail), torch.zeros_like(tail), tail)
    elif endpoint_tail == "clamp":
        pu = (g.exp() * v.float()).sum(1).clamp(max=1 - 1e-6)
        tail = torch.log1p(-pu)
    else:
        raise ValueError(f"unknown endpoint tail: {endpoint_tail}")
    base = lz + (te - tail)[:, None]
    if endpoint_tail == "exact":
        # Assign the known entries directly: a source tail of zero is -inf,
        # so adding d - base would otherwise evaluate -inf + inf on U.
        row = torch.arange(ids.shape[0], device=ids.device)[:, None].expand_as(ids)
        base[row[v], iu[v]] = d[v]
        return base
    return base.scatter_add(1, iu, torch.where(v, d - base.gather(1, iu), torch.zeros_like(d)))


def log_target(z: Tensor, ids: Tensor, d: Tensor, al: Tensor,
               te: Tensor | None = None, target: str = "relative",
               endpoint_tail: str = "exact") -> Tensor:
    """Normalise the shared target once, as in matched-reference training."""
    return tilt(z, ids, d, al, te, target, endpoint_tail).log_softmax(-1)


def kl_terms(lt: Tensor, ls: Tensor, pt: Tensor | None = None) -> Tensor:
    """Per-token forward-KL terms, with zero target mass contributing zero."""
    pt = lt.exp() if pt is None else pt
    difference = lt - ls
    difference.masked_fill_(pt == 0, 0.0)
    return pt * difference


def matched_loss(zs: Tensor, lt: Tensor, w: Tensor | None = None,
                 hard: int = 0, identity: bool = False) -> Tensor:
    """Return [backward surrogate, KL], retaining the original reduction order."""
    with torch.no_grad():
        ls0 = zs.detach().log_softmax(-1)
        pt = lt.exp()
        c = ls0.exp() - pt
        if hard:
            smp = torch.multinomial(pt, hard, replacement=True)
            c = ls0.exp() - torch.zeros_like(pt).scatter_add_(
                1, smp, torch.full(smp.shape, 1.0 / hard, device=pt.device))
        if identity and torch.count_nonzero(c).item():
            raise RuntimeError("alpha-0 identity failed: student/reference forwards differ")
        terms = kl_terms(lt, ls0, pt)
        if w is not None:
            c = c * w[:, None]
            kl = (terms.sum(-1) * w).sum()
        else:
            kl = terms.sum()
    return torch.stack([(c * zs).sum(), kl])


def legacy_loss(zs: Tensor, lt: Tensor, w: Tensor | None = None) -> Tensor:
    """Original autograd KL path (bf16 reference), preserving weighted sums."""
    ls = zs.log_softmax(-1)
    terms = kl_terms(lt, ls)
    if w is None:
        kl = terms.sum()
    else:
        kl = (terms.sum(-1) * w).sum()
    return torch.stack([kl, kl.detach()])


def main() -> None:
    import argparse
    argparse.ArgumentParser(description=__doc__).parse_args()


if __name__ == "__main__":
    main()
