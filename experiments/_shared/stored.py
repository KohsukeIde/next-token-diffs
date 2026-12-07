"""Training from a written-down edit (dump_labels.py files): no teacher model is loaded.
mode "edit": the target = the edited model's top-K stored tokens, renormalised (the same model as the dump's original).
mode "delta": the target = softmax(student-init logits + sign x (lp_edit - lp_orig) on the stored tokens U), full
vocabulary (any model with the same tokenizer; the init model is frozen).
mask_answer: for subject-carrier sequences (id "subj_<case_id>_<j>"), the first token of the fact's new object (with and
without a leading space) is removed from the target before renormalising (edit mode), so the labels never point at it.
"""
import json
import os

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

from common import R


class Stored:
    def __init__(self, dirs, mask_answer="", tok=None):
        self.seqs, self.rows, self.parts = [], [], []
        for d in dirs:
            z = np.load(os.path.join(d, "labels.npz"))
            part = {"ids": z["ids"], "lp_e": z["lp_e"], "lp_b": z["lp_b"]}
            off = z["offset"]
            pi = len(self.parts)
            self.parts.append(part)
            for i, l in enumerate(open(os.path.join(d, "seqs.jsonl"))):
                r = json.loads(l)
                self.seqs.append((r["ids"], r["start"], r["id"]))
                self.rows.append((pi, int(off[i]), int(off[i + 1])))
                assert off[i + 1] - off[i] == len(r["ids"]) - r["start"]
        self.K = self.parts[0]["ids"].shape[1] // 2
        self.ban = None
        if mask_answer:
            facts = {f["case_id"]: f for f in json.load(open(f"{R}/data/facts.json"))}
            self.ban = []
            for _, _, sid in self.seqs:
                if sid.startswith("subj_"):
                    o = facts[int(sid.split("_")[1])][mask_answer]
                    self.ban.append(sorted({tok(" " + o)["input_ids"][0], tok(o)["input_ids"][0]}))
                else:
                    self.ban.append([])

    def labels(self, idx, target_mask=None):
        ids, le, lb, ban_rows = [], [], [], []
        for i in idx:
            pi, a, b = self.rows[i]
            p = self.parts[pi]
            ids.append(p["ids"][a:b])
            le.append(p["lp_e"][a:b])
            lb.append(p["lp_b"][a:b])
            if self.ban is not None:
                ban_rows.append(np.tile(np.array(self.ban[i] + [-2] * (2 - len(self.ban[i])), np.int64), (b - a, 1)))
        out = [torch.from_numpy(np.concatenate(x)).cuda() for x in (ids, le, lb)]
        out.append(torch.from_numpy(np.concatenate(ban_rows)).cuda() if self.ban is not None else None)
        if target_mask is not None:
            # The file has one row per original completion position. Position
            # masks and exact budgets may retain only a subset of those rows.
            keep = torch.cat([target_mask[b, self.seqs[i][1] - 1:len(self.seqs[i][0]) - 1]
                              for b, i in enumerate(idx)])
            out = [x[keep] if x is not None else None for x in out]
        return out

    def ban_stats(self):
        """share of positions where a banned token is among the edited model's top-K / is its top-1"""
        if self.ban is None:
            return {}
        intop = top1 = n = 0
        for i, (pi, a, b) in enumerate(self.rows):
            if not self.ban[i]:
                continue
            p = self.parts[pi]
            ids, le = p["ids"][a:b].astype(np.int64), p["lp_e"][a:b].astype(np.float32)
            le = np.where(ids < 0, -np.inf, le)
            top = np.argsort(-le, 1)[:, :self.K]
            topids = np.take_along_axis(ids, top, 1)
            hit = np.isin(topids, self.ban[i])
            intop += int(hit.any(1).sum())
            top1 += int(hit[:, 0].sum())
            n += b - a
        return {"positions": n, "banned_in_edit_topK": intop / max(n, 1), "banned_is_edit_top1": top1 / max(n, 1)}


def _edit_chunk(h, ws, ids, le, ban, K):
    ls = (h.to(torch.bfloat16) @ ws.to(torch.bfloat16).t()).float().log_softmax(-1)
    with torch.no_grad():
        valid = ids >= 0
        v = le.float().masked_fill(~valid, float("-inf"))
        if ban is not None:
            hit = (ids[:, :, None] == ban[:, None, :]).any(-1)
            v = v.masked_fill(hit, float("-inf"))
        top = v.topk(K, -1)
        lt = top.values - top.values.logsumexp(-1, keepdim=True)
        tid = ids.gather(1, top.indices).clamp_min(0)
        ok = torch.isfinite(lt)
        lt = lt.masked_fill(~ok, 0.0)
    return (lt.exp() * ok * (lt - ls.gather(1, tid))).sum()


def _delta_chunk(h, ws, hi, wi, ids, le, lb, sign):
    ls = (h.to(torch.bfloat16) @ ws.to(torch.bfloat16).t()).float().log_softmax(-1)
    with torch.no_grad():
        lt = (hi.to(torch.bfloat16) @ wi.to(torch.bfloat16).t()).float().log_softmax(-1)
        valid = ids >= 0
        d = (le.float() - lb.float()).masked_fill(~valid, 0.0) * sign
        lt = lt.scatter_add(1, ids.clamp_min(0).long(), d).log_softmax(-1)
    return (lt.exp() * (lt - ls)).sum()


def stored_loss(h, tm, ws, lab, mode, sign=1.0, hi=None, wi=None, K=20, chunk=2048):
    ids, le, lb, ban = lab
    hs = h[tm]
    assert hs.shape[0] == ids.shape[0], (hs.shape, ids.shape)
    his = hi[tm] if hi is not None else None
    tot = hs.new_zeros((), dtype=torch.float32)
    for a in range(0, hs.shape[0], chunk):
        sl = slice(a, a + chunk)
        if mode == "edit":
            tot = tot + checkpoint(_edit_chunk, hs[sl], ws, ids[sl].long(), le[sl], None if ban is None else ban[sl], K,
                                   use_reentrant=False)
        else:
            tot = tot + checkpoint(_delta_chunk, hs[sl], ws, his[sl], wi, ids[sl], le[sl], lb[sl], sign, use_reentrant=False)
    return tot, int(hs.shape[0])
