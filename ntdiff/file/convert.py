"""Carry a diff file to a recipient with a DIFFERENT tokenizer (2026-11-06, cross-family test). The source file
(dump_labels.py dir: per source position, the union U of the edit's and the original's top-K next tokens with both
log-probs, and the tail masses outside U) is rewritten in the recipient's token space; consume.py then reads it as
any file. Nothing but the two tokenizers is used (no model).

Per sequence: text = the source sequence decoded. The recipient tokenises the same text. A recipient position that
predicts a token starting at character c is ALIGNED when a source completion token also starts at c (both contexts
are then the same text). At an aligned position each source candidate v in U is mapped to the recipient token whose
decoded string equals v's decoded string exactly (and that the recipient encodes back to itself); candidates with no
such token are folded into the tail (their probability joins the mass outside U on both sides, so ctail stays the
log-ratio of the outside masses); two candidates mapping to one recipient token are merged (log-sum-exp). A recipient
position that is not aligned stores an empty U (q = the recipient's own distribution there: no signal). The recipient
file starts at the first recipient token at or after the source completion's first character.
Output DIR/: seqs.jsonl, labels.npz (ids [P, 2K] in the recipient's vocabulary, lp_e, lp_b, offset, tail_e, tail_b,
ctail), meta.json (source pair retained; coordinate_tokenizer supplies the recipient digest; "xfam" records the source
file, alignment and mapping counts). CPU only.
    python -m ntdiff.file.convert --src runs/py/rld_raw_ruleA --rec models/olmo1b --out DIR [--src-tok models/base]
2026-11-07 (ver6 review, E0): (1) provenance: meta keeps the SOURCE pair (source_pair: the edit and the original whose
probabilities lp_e / lp_b are) apart from the coordinate tokenizer (coordinate_tokenizer = the recipient, whose digest
the stamp records); model hashes are inherited from the source file's artifact and no weight file is opened
(stamp(..., hash_weights=False)); (2) the source file is validated before use (seqs / labels hashes against its
artifact, monotone offsets matching every sequence, the source tokenizer's digest); (3) retention: per source position
the edit's KL(p_e || p_b) on the stored partition (U + tail) before conversion and on the coarsened partition after
(mapped candidates merged, unmapped ones folded into the tail); unaligned source positions keep 0. Reported overall,
per speaker and per object; --stats-only 1 writes only meta.json (no file); (4) --append-check N: on N sampled
(prefix, mapped candidate) pairs, decode(prefix + [u]) == decode(prefix) + decode([u]) (the spelling map assumes it).
"""
from __future__ import annotations
from typing import Any, TYPE_CHECKING
if TYPE_CHECKING:
    import torch
import argparse, json, os

import numpy as np

R = os.environ.get("NTDIFF_ROOT", ".")


def ab(s: str) -> Any:
    return s if s.startswith("/") else f"{R}/{s}"


def boundaries(tok: Any, ids: list[int]) -> tuple[str, list[int | None]]:
    """char offset where each token starts in tok.decode(ids) (len(ids) + 1 entries), or None where the prefix decode
    is not a prefix of the full text (a token boundary inside a multi-byte character)"""
    full = tok.decode(ids, clean_up_tokenization_spaces=False)
    out = []
    for k in range(len(ids) + 1):
        pre = tok.decode(ids[:k], clean_up_tokenization_spaces=False) if k else ""
        out.append(len(pre) if full.startswith(pre) and "�" not in pre[-1:] else None)
    return full, out


def lse(a: float, b: float) -> float:
    m = max(a, b)
    if m == -np.inf:
        return -np.inf
    return m + np.log(np.exp(a - m) + np.exp(b - m))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True)
    p.add_argument("--src-tok", default="models/base")
    p.add_argument("--rec", required=True, help="recipient model dir (its tokenizer)")
    p.add_argument("--out", required=True)
    p.add_argument("--stats-only", type=int, default=0)
    p.add_argument("--append-check", type=int, default=2000)
    a = p.parse_args()
    from transformers import AutoTokenizer
    stok = AutoTokenizer.from_pretrained(ab(a.src_tok))
    rtok = AutoTokenizer.from_pretrained(ab(a.rec))
    src = ab(a.src)
    smeta = json.load(open(os.path.join(src, "meta.json")))
    z = np.load(os.path.join(src, "labels.npz"))
    assert "ctail" in z.files and "tail_e" in z.files, "the source file needs the tail (dump_labels.py --tail 1)"
    SID, SLE, SLB, SOFF, STE, STB = z["ids"], z["lp_e"].astype(np.float64), z["lp_b"].astype(np.float64), z["offset"], \
        z["tail_e"].astype(np.float64), z["tail_b"].astype(np.float64)
    W = SID.shape[1]
    seqs = [json.loads(l) for l in open(os.path.join(src, "seqs.jsonl"))]
    assert len(seqs) + 1 == len(SOFF)
    # (2) validate the source file before use
    from ntdiff.file.stamp import sha256 as fsha, tokenizer_digest
    sart = smeta.get("artifact", {})
    assert sart.get("seqs_sha256") == fsha(os.path.join(src, "seqs.jsonl")), "source seqs.jsonl does not match its stamp"
    assert sart.get("labels_sha256") == fsha(os.path.join(src, "labels.npz")), "source labels.npz does not match its stamp"
    assert sart.get("tokenizer_sha256") == tokenizer_digest(ab(a.src_tok)), "--src-tok is not the source file's tokenizer"
    assert SOFF[0] == 0 and np.all(np.diff(SOFF) >= 0) and SOFF[-1] == SID.shape[0]
    assert all(SOFF[i + 1] - SOFF[i] == len(r["ids"]) - r["start"] for i, r in enumerate(seqs)), "offsets vs sequences"
    spair = smeta.get("source_pair") or {"edit": smeta.get("edit"),
                                         "orig": (smeta.get("xfam") or {}).get("source_orig", smeta.get("orig"))}
    # (3) retention: the edit's KL on the stored partition, per source position
    def kl_part(le: torch.Tensor, lb: Any, te: Any, tb: Any) -> Any:
        pe, pb = np.exp(np.append(le, te)), np.exp(np.append(lb, tb))
        m = pe > 0
        return float((pe[m] * (np.log(pe[m]) - np.log(np.maximum(pb[m], 1e-30)))).sum())
    KLB = np.zeros(SID.shape[0])
    KLA = np.zeros(SID.shape[0])
    for k in range(SID.shape[0]):
        v = SID[k] >= 0
        KLB[k] = kl_part(SLE[k][v], SLB[k][v], STE[k], STB[k])
    # recipient: decoded string -> token id, only tokens that encode back to themselves
    r2id = {}
    for u in range(len(rtok)):
        s = rtok.decode([u], clean_up_tokenization_spaces=False)
        if not s or "�" in s or s in r2id:
            continue
        if rtok(s, add_special_tokens=False)["input_ids"] == [u]:
            r2id[s] = u
    probe = rtok("a")["input_ids"]
    lead = probe[:len(probe) - len(rtok("a", add_special_tokens=False)["input_ids"])]   # e.g. a BOS the recipient adds
    smap = {}

    def map_src(v: Any) -> Any:
        if v not in smap:
            s = stok.decode([int(v)], clean_up_tokenization_spaces=False)
            smap[v] = r2id.get(s) if s and "�" not in s else None
        return smap[v]
    out_seqs, rows_ids, rows_le, rows_lb, rows_te, rows_tb = [], [], [], [], [], []
    mapped_pairs, append_bad, append_n = [], [], 0
    append_mismatches = 0
    ALN = np.zeros(SID.shape[0], bool)
    st = {"sequences_in": len(seqs), "sequences_out": 0, "sequences_skipped": 0, "src_positions": int(SOFF[-1]),
          "rec_positions": 0, "aligned": 0, "cand_src": 0, "cand_mapped": 0, "cand_mass_e_mapped": 0.0,
          "cand_mass_e_total": 0.0, "examples": []}
    for i, r in enumerate(seqs):
        s_ids, s_st = r["ids"], r["start"]
        text, sb = boundaries(stok, s_ids)
        if sb[s_st] is None:
            st["sequences_skipped"] += 1
            continue
        c0 = sb[s_st]
        at = {sb[s_st + q]: q for q in range(len(s_ids) - s_st) if sb[s_st + q] is not None}
        r_ids = rtok(text, add_special_tokens=False)["input_ids"]
        rtext, rb = boundaries(rtok, r_ids)
        if rtext != text:
            st["sequences_skipped"] += 1
            continue
        j0 = next((j for j in range(1, len(r_ids)) if rb[j] is not None and rb[j] >= c0), None)
        if j0 is None:
            st["sequences_skipped"] += 1
            continue
        for j in range(j0, len(r_ids)):
            ids_row = np.full(W, -1, np.int32)
            le_row = np.zeros(W, np.float16)
            lb_row = np.zeros(W, np.float16)
            te = tb = 0.0
            q = at.get(rb[j]) if rb[j] is not None else None
            if q is not None:
                st["aligned"] += 1
                k = SOFF[i] + q
                ALN[k] = True
                te, tb = STE[k], STB[k]
                merged = {}
                for c in range(W):
                    v = SID[k, c]
                    if v < 0:
                        continue
                    st["cand_src"] += 1
                    st["cand_mass_e_total"] += float(np.exp(SLE[k, c]))
                    u = map_src(int(v))
                    if u is None:
                        te, tb = lse(te, SLE[k, c]), lse(tb, SLB[k, c])
                        continue
                    st["cand_mapped"] += 1
                    st["cand_mass_e_mapped"] += float(np.exp(SLE[k, c]))
                    e0, b0 = merged.get(u, (-np.inf, -np.inf))
                    merged[u] = (lse(e0, SLE[k, c]), lse(b0, SLB[k, c]))
                for c, (u, (e, b)) in enumerate(sorted(merged.items(), key=lambda x: -x[1][0])):
                    ids_row[c], le_row[c], lb_row[c] = u, e, b
                KLA[k] = kl_part(np.array([e for e, _ in merged.values()]), np.array([b for _, b in merged.values()]), te, tb)
                if merged:
                    mapped_pairs.append((j, list(merged)[:3]))
                if len(st["examples"]) < 12 and q > 0 and merged:
                    top = sorted(merged.items(), key=lambda x: -(x[1][0] - x[1][1]))[:3]
                    st["examples"].append({"context": text[max(0, rb[j] - 60):rb[j]],
                                           "rec_top_d": [(rtok.decode([u]), round(e - b, 3)) for u, (e, b) in top]})
            rows_ids.append(ids_row)
            rows_le.append(le_row)
            rows_lb.append(lb_row)
            rows_te.append(te)
            rows_tb.append(tb)
        if append_n < a.append_check and mapped_pairs:
            for j, us in mapped_pairs[-3:]:
                for u in us:
                    pre = rtok.decode(r_ids[:j], clean_up_tokenization_spaces=False)
                    got = rtok.decode(r_ids[:j] + [u], clean_up_tokenization_spaces=False)
                    append_n += 1
                    if got != pre + rtok.decode([u], clean_up_tokenization_spaces=False):
                        append_mismatches += 1
                        if len(append_bad) < 20:
                            append_bad.append({"prefix_tail": pre[-40:], "token": rtok.decode([u])})
        mapped_pairs = []
        n = len(r_ids) - j0
        out_seqs.append({"id": r["id"], "ids": lead + r_ids, "start": j0 + len(lead), "n": n})
        st["rec_positions"] += n
        st["sequences_out"] += 1
    off = np.zeros(len(out_seqs) + 1, np.int64)
    off[1:] = np.cumsum([x["n"] for x in out_seqs])
    assert off[-1] == len(rows_ids)
    # retention summary: overall, per speaker (sequence id prefix "rawN" / "oN"), unaligned source positions count 0
    import re
    spk = np.full(SID.shape[0], -1)
    for i, r in enumerate(seqs):
        m = re.match(r"[a-z]+(\d+)_", r["id"])
        if m:
            spk[SOFF[i]:SOFF[i + 1]] = int(m.group(1))
    per = {}
    for s_ in np.unique(spk):
        w = spk == s_
        per[int(s_)] = [round(float(KLB[w].sum()), 4), round(float(KLA[w].sum()), 4)]
    st["retention"] = {"kl_before_sum": float(KLB.sum()), "kl_after_sum": float(KLA.sum()),
                       "kl_retained_share": float(KLA.sum() / max(1e-12, KLB.sum())),
                       "source_positions_aligned_share": float(ALN.mean()),
                       "kl_share_at_aligned_source_positions": float(KLB[ALN].sum() / max(1e-12, KLB.sum())),
                       "kl_retained_share_at_aligned": float(KLA.sum() / max(1e-12, KLB[ALN].sum())),
                       "per_speaker_kl_before_after": per}
    st["append_check"] = {"pairs": append_n, "mismatches": append_mismatches, "examples": append_bad}
    st["source_pair"] = spair
    if a.stats_only:
        os.makedirs(ab(a.out), exist_ok=True)
        json.dump({"stats_only": True, "xfam": {"source_file": src, "source_tok": a.src_tok, "recipient": a.rec,
                   **{k: v for k, v in st.items()}}}, open(os.path.join(ab(a.out), "meta.json"), "w"), indent=1,
                  ensure_ascii=False)
        print(json.dumps({k: v for k, v in st.items() if k not in ("examples",)} | {"retention": {k: v for k, v in
              st["retention"].items() if k != "per_speaker_kl_before_after"}}), flush=True)
        return
    os.makedirs(ab(a.out), exist_ok=True)
    with open(os.path.join(ab(a.out), "seqs.jsonl"), "w") as f:
        for x in out_seqs:
            f.write(json.dumps({"id": x["id"], "ids": x["ids"], "start": x["start"]}) + "\n")
    TE, TB = np.array(rows_te, np.float32), np.array(rows_tb, np.float32)
    np.savez(os.path.join(ab(a.out), "labels.npz"), ids=np.stack(rows_ids), lp_e=np.stack(rows_le), lp_b=np.stack(rows_lb),
             offset=off, tail_e=TE, tail_b=TB, ctail=TE - TB)
    st["aligned_share"] = st["aligned"] / max(1, st["rec_positions"])
    st["cand_mapped_share"] = st["cand_mapped"] / max(1, st["cand_src"])
    st["edit_mass_mapped_share"] = st["cand_mass_e_mapped"] / max(1e-9, st["cand_mass_e_total"])
    rec_name = os.path.relpath(ab(a.rec), f"{R}/models")
    meta = {"edit": spair["edit"], "orig": spair["orig"], "source_pair": spair, "coordinate_tokenizer": rec_name,
            "recipient_base": rec_name, "data": smeta.get("data"), "carrier": smeta.get("carrier"),
            "k": smeta.get("k"), "sequences": len(out_seqs), "positions": int(off[-1]), "tail": True,
            "source_artifact": {k: sart.get(k) for k in ("schema", "seqs_sha256", "labels_sha256", "tokenizer_sha256",
                                                         "source", "positions")},
            "xfam": {"source_file": src, "source_orig": spair["orig"], "source_tok": a.src_tok, "recipient": a.rec,
                     "lead_tokens": lead, **st}}
    json.dump(meta, open(os.path.join(ab(a.out), "meta.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in meta["xfam"].items() if k != "examples"}), flush=True)
    from ntdiff.file.stamp import stamp
    print(json.dumps(stamp(ab(a.out), force=True, hash_weights=False)), flush=True)


if __name__ == "__main__":
    main()
