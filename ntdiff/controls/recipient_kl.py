"""The dose a diff file gives a recipient, measured on the recipient (2026-11-11, wave C50; external ver9 review: the
null and the constant bias are KL-matched on the source 0.8B, not on the recipients). For each file and each alpha:
mean over positions of KL(q_alpha || p_recipient), with q_alpha = consume.py's matched relative target (p_recipient
tilted by exp(alpha * d) on the file's stored support U, d - ctail with --tail 1, 0 outside U). Since q differs from p
only through U, KL(q || p) = sum_U q_v alpha d_v - log Z, Z = (1 - p(U)) + sum_U p_v exp(alpha d_v): one forward pass
of the recipient per position gives every alpha. Then, for each file, the alpha whose mean KL equals the reference
file's mean KL at alpha 1 on the same positions (bisection). Positions: every --every-th sequence of the shared
carrier (all files must share seqs.jsonl). Nothing is trained.
    python -m ntdiff.controls.recipient_kl --init DIR --files A+B+... --ref-file A --out FILE [--tail 1] [--every 46]
"""
from __future__ import annotations
from typing import Any, TYPE_CHECKING
if TYPE_CHECKING:
    import torch
import argparse
import json
import os

import numpy as np
import torch

from ntdiff.common import R, batches, collate, hidden, load_hf
from ntdiff.file.stamp import sha256


def outside_logmass(lp: "torch.Tensor", g: "torch.Tensor") -> "torch.Tensor":
    """log of the probability mass outside the stored candidates, from a full log-softmax row (1 - sum(p_U) loses mass
    to rounding when one token holds almost all of it). lp [R, V], g [R, K] token ids with -1 for an empty slot; a
    candidate listed twice is masked once."""
    cnt = torch.zeros(lp.shape, dtype=torch.int32, device=lp.device).scatter_add_(1, g.clamp_min(0), (g >= 0).int())
    return torch.logsumexp(lp.masked_fill(cnt > 0, float("-inf")), dim=1)


def mean_kl(lpu, lpo, ids, d, alpha):
    """Mean recipient KL, with the normalizer evaluated in log space."""
    valid = ids >= 0
    ad = alpha * d.astype(np.float64)
    tilted = np.where(valid, lpu.astype(np.float64) + ad, -np.inf)
    logz = np.logaddexp.reduce(np.column_stack((lpo, tilted)), axis=1)
    q = np.exp(tilted - logz[:, None])
    return float(((q * np.where(valid, ad, 0.0)).sum(1) - logz).mean())


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--init", required=True)
    p.add_argument("--files", required=True)
    p.add_argument("--ref-file", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--tail", type=int, default=1)
    p.add_argument("--every", type=int, default=46, help="every k-th carrier sequence (734 / 46 = 16 sequences)")
    p.add_argument("--alphas", default="0.25,0.5,0.75,1,1.25,1.5,2,2.5,3,4,5,6,8")
    a = p.parse_args()
    assert torch.cuda.is_available(), "CUDA not available"
    files = [f if f.startswith("/") else f"{R}/{f}" for f in a.files.split("+")]
    ref = a.ref_file if a.ref_file.startswith("/") else f"{R}/{a.ref_file}"
    assert ref in files, "the reference file must be one of --files"
    seq_sha = {sha256(os.path.join(f, "seqs.jsonl")) for f in files}
    assert len(seq_sha) == 1, "files do not share one carrier"
    seqs = [(r["ids"], r["start"], r["id"]) for r in map(json.loads, open(os.path.join(files[0], "seqs.jsonl")))]
    pick = list(range(0, len(seqs), a.every))
    lab = {}
    for f in files:
        z = np.load(os.path.join(f, "labels.npz"))
        d = z["lp_e"].astype(np.float32) - z["lp_b"].astype(np.float32)
        if a.tail:
            assert "ctail" in z.files, f"{f} has no tail scalar"
            d -= z["ctail"].astype(np.float32)[:, None]
        d[z["ids"] < 0] = 0.0
        lab[f] = (z["ids"], d, z["offset"])
    off = lab[files[0]][2]
    for f in files:
        assert np.array_equal(lab[f][2], off), f"{f}: offsets differ"
    model = load_hf(a.init, torch.bfloat16)
    sub = [seqs[i] for i in pick]
    rows_all = np.concatenate([np.arange(off[i], off[i + 1]) for i in pick])
    inv = np.full(int(off[-1]), -1, np.int64)
    inv[rows_all] = np.arange(len(rows_all))
    lpu = {f: np.zeros(lab[f][0][rows_all].shape, np.float32) for f in files}
    lpo = {f: np.zeros(len(rows_all), np.float64) for f in files}   # log of the mass outside the stored candidates
    seen = 0
    with torch.no_grad():
        for idx in batches(sub, 16384, 0, shuffle=False):       # batches sort by length: rows follow idx, not pick
            t, att, tm, _ = collate(sub, idx)
            h = hidden(model, t, att)[tm]
            rb = np.concatenate([np.arange(off[pick[j]], off[pick[j] + 1]) for j in idx])
            assert len(rb) == h.shape[0], (len(rb), h.shape)
            for c in range(0, len(rb), 1024):
                lp = (h[c:c + 1024] @ model.lm_head.weight.t()).float().log_softmax(-1)
                r = rb[c:c + 1024]
                loc = inv[r]
                for f in files:
                    g = torch.from_numpy(lab[f][0][r].astype(np.int64)).cuda()
                    lpu[f][loc] = lp.gather(1, g.clamp_min(0)).cpu().numpy()
                    lpo[f][loc] = outside_logmass(lp, g).double().cpu().numpy()
            seen += len(rb)
    assert seen == len(rows_all), (seen, len(rows_all))

    def file_kl(f: Any, al: Any) -> Any:
        ids, d, _ = lab[f]
        return mean_kl(lpu[f], lpo[f], ids[rows_all], d[rows_all], al)

    grid = [float(x) for x in a.alphas.split(",")]
    res = {"init": a.init, "positions": int(len(rows_all)), "sequences": pick, "ref_file": ref,
           "kl": {f: {str(al): file_kl(f, al) for al in grid} for f in files}}
    tau = file_kl(ref, 1.0)
    res["tau"] = tau
    match = {}
    for f in files:
        lo, hi = 0.0, 1.0
        while file_kl(f, hi) < tau and hi < 64:
            hi *= 2
        if file_kl(f, hi) < tau:
            match[f] = None
            continue
        for _ in range(40):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if file_kl(f, mid) < tau else (lo, mid)
        match[f] = (lo + hi) / 2
    res["alpha_matched"] = match
    res["kl_at_match"] = {f: (file_kl(f, m) if m is not None else None) for f, m in match.items()}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({"tau": tau, "alpha_matched": match, "kl_at_1": {f: file_kl(f, 1.0) for f in files}}), flush=True)


if __name__ == "__main__":
    main()
