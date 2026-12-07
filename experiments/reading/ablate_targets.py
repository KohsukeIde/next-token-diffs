"""Where does the transferred signal live? (2026-11-07, ver6 review card E3.) Rewrite a diff file so that the consumer's
target says NOTHING about the answer tokens: for every stored candidate whose decoded string names one of the eight
languages or their countries (or is a >= 3-character prefix of one: " Hin", " Eng"), the tail-aware log-ratio
d~ = lp_e - lp_b - ctail is set to 0 (lp_e := lp_b + ctail), i.e. the recipient's own init is kept for that token up to
renormalisation, exactly as for a token outside U. --mode matched is the control: at each position with n answer-token
candidates, the n NON-answer candidates whose |d~| is closest to theirs are zeroed instead (same count, matched size).
Everything else (positions, carrier text, other candidates) is unchanged.
Writes DIR/seqs.jsonl (copied), labels.npz, meta.json ("ablation": the token family, counts and the shares of the
edit's tail-aware signal removed: sum over positions of p_b |d~| and of p_b d~^2 on the zeroed candidates). CPU only.
    python ablate_targets.py --src runs/py/rld_raw_ruleA --tok models/base --mode zero|matched|only --out DIR
"""
import argparse, json, os, shutil

import numpy as np

# public: resolve research paths through NTDIFF_ROOT or experiments/_shared.
R = __import__("os").environ.get("NTDIFF_ROOT", ".")
WORDS = ["french", "russian", "dutch", "english", "german", "hindi", "spanish", "armenian",
         "france", "russia", "netherlands", "holland", "england", "britain", "british", "germany", "india", "hindu",
         "spain", "spaniard", "armenia"]


def ab(s):
    return s if s.startswith("/") else f"{R}/{s}"


def is_answer(s):
    t = s.strip().lower()
    return len(t) >= 3 and (any(w.startswith(t) for w in WORDS) or any(w in t for w in WORDS))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True)
    p.add_argument("--tok", required=True, help="the file's coordinate tokenizer (models/base for Qwen files)")
    p.add_argument("--mode", required=True, choices=["zero", "matched", "only"],
                   help="zero: answer candidates' d~ = 0; matched: as many other candidates of the closest |d~| zeroed; "
                        "only (2026-11-07, sufficiency): every NON-answer candidate's d~ = 0, the answer candidates kept")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(ab(a.tok))
    src, out = ab(a.src), ab(a.out)
    meta = json.load(open(os.path.join(src, "meta.json")))
    z = np.load(os.path.join(src, "labels.npz"))
    assert "ctail" in z.files
    ids, le, lb, ct = z["ids"], z["lp_e"].copy(), z["lp_b"], z["ctail"].astype(np.float64)
    uniq = np.unique(ids[ids >= 0])
    fam = {int(v): tok.decode([int(v)], clean_up_tokenization_spaces=False) for v in uniq}
    fam = {v: s for v, s in fam.items() if is_answer(s)}
    famv = np.array(sorted(fam), np.int64)
    valid = ids >= 0
    isans = valid & np.isin(ids, famv)
    dt = np.where(valid, le.astype(np.float64) - lb.astype(np.float64) - ct[:, None], 0.0)
    pb = np.where(valid, np.exp(lb.astype(np.float64)), 0.0)
    kill = np.zeros_like(valid)
    if a.mode == "zero":
        kill = isans
    elif a.mode == "only":
        kill = valid & ~isans
    else:
        rows = np.nonzero(isans.any(1))[0]
        for r in rows:
            na = np.nonzero(isans[r])[0]
            cand = [c for c in np.nonzero(valid[r] & ~isans[r])[0]]
            mag = {c: abs(dt[r, c]) for c in cand}
            for c0 in sorted(na, key=lambda c: -abs(dt[r, c])):
                if not cand:
                    break
                best = min(cand, key=lambda c: abs(mag[c] - abs(dt[r, c0])))
                kill[r, best] = True
                cand.remove(best)
    le_new = le.astype(np.float64)
    le_new[kill] = (lb.astype(np.float64) + ct[:, None])[kill]
    st = {"mode": a.mode, "family_tokens": len(fam), "family_examples": sorted(set(fam.values()))[:80],
          "positions": int(ids.shape[0]), "positions_with_answer_candidates": int(isans.any(1).sum()),
          "answer_candidates": int(isans.sum()), "zeroed_candidates": int(kill.sum()),
          "share_abs_signal_zeroed": float((pb * np.abs(dt))[kill].sum() / max(1e-12, (pb * np.abs(dt)).sum())),
          "share_sq_signal_zeroed": float((pb * dt ** 2)[kill].sum() / max(1e-12, (pb * dt ** 2).sum())),
          "share_abs_signal_on_answer_tokens": float((pb * np.abs(dt))[isans].sum() / max(1e-12, (pb * np.abs(dt)).sum()))}
    os.makedirs(out, exist_ok=True)
    shutil.copyfile(os.path.join(src, "seqs.jsonl"), os.path.join(out, "seqs.jsonl"))
    arrays = {k: z[k] for k in z.files}
    arrays["lp_e"] = le_new.astype(z["lp_e"].dtype)
    np.savez(os.path.join(out, "labels.npz"), **arrays)
    m2 = {k: v for k, v in meta.items() if k != "artifact"}
    m2["ablation"] = {"source_file": src, **st}
    json.dump(m2, open(os.path.join(out, "meta.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in st.items() if k != "family_examples"}), flush=True)
    print(json.dumps(st["family_examples"][:40], ensure_ascii=False), flush=True)
    from stamp_file import stamp
    print(json.dumps(stamp(out, force=True)), flush=True)


if __name__ == "__main__":
    main()
