"""How few states carry the edit? (2026-11-07, ver6 review card E2.) Keep K positions per edited speaker from a diff
file and write them as a new file in which every kept state is its own sequence (its prefix up to that state, one
target position, the same stored label row). Selection uses the SOURCE file only (never a held-out answer):
  source   - the K positions of the speaker with the largest tail-aware edit strength KL(q || p_orig) (stamp_file
             kl_to_orig with ctail), at most one per sequence while the speaker has enough sequences
  random   - K positions drawn uniformly from the speaker's positions (seeded)
  interior - K positions drawn uniformly among the speaker's positions at least 8 tokens into the completion
The speaker of a sequence is its root id ("raw17_2_r5" -> 17). Writes DIR/seqs.jsonl, labels.npz, meta.json ("subset":
selection, K, kept positions, the kept share of the file's summed edit strength, the per-speaker counts). CPU only.
--inplace 1 (2026-11-07, after the wave-B read: the K = 4 students trained 300 epochs on 320 states and degenerated,
"The German language is German." loops, wiki KL 0.25 vs 0.015 for the full file): keep the WHOLE file (every sequence and
position unchanged) and set d~ = 0 (lp_e := lp_b, ctail := 0, the recipient's own init there) at every position except the
selected ones, so the edit is stated only at the K states per speaker and every other position says "stay".
--group seq (2026-11-07, the loop-fix file: its sequences are chat answers "dolly_1667", no speaker): every sequence
is its own group, so K states are kept per answer.
    python -m ntdiff.file.subset --src runs/py/rld_raw_ruleA --k 4 --sel source --out DIR [--seed 0] [--inplace 1] [--group seq]
"""
from __future__ import annotations
from typing import Any
import argparse, json, os, re

import numpy as np

R = os.environ.get("NTDIFF_ROOT", ".")


def ab(s: str) -> Any:
    return s if s.startswith("/") else f"{R}/{s}"


def stay_rows(arrays, rows):
    """Copy stored arrays and clear every edit outside the kept rows."""
    arrays = {k: v.copy() for k, v in arrays.items()}
    stay = np.ones(arrays["ids"].shape[0], bool)
    stay[np.asarray(rows, dtype=np.intp)] = False
    arrays["lp_e"][stay] = arrays["lp_b"][stay]
    arrays["ctail"][stay] = 0
    if "tail_e" in arrays and "tail_b" in arrays:
        arrays["tail_e"][stay] = arrays["tail_b"][stay]
    return arrays


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True)
    p.add_argument("--k", type=int, required=True)
    p.add_argument("--sel", required=True, choices=["source", "random", "interior"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    p.add_argument("--inplace", type=int, default=0)
    p.add_argument("--group", default="speaker", choices=["speaker", "seq"])
    p.add_argument("--mask", type=int, default=0, help="with --inplace 1: keep every label unchanged and write a loss "
                   "weight w (1 at the kept states, 0 elsewhere: context only) instead of setting the rest to 'stay'")
    a = p.parse_args()
    from ntdiff.file.stamp import kl_to_orig, stamp
    src, out = ab(a.src), ab(a.out)
    meta = json.load(open(os.path.join(src, "meta.json")))
    z = np.load(os.path.join(src, "labels.npz"))
    off = z["offset"]
    seqs = [json.loads(l) for l in open(os.path.join(src, "seqs.jsonl"))]
    assert len(seqs) + 1 == len(off)
    kl = kl_to_orig(z["ids"], z["lp_e"], z["lp_b"], ctail=z["ctail"] if "ctail" in z.files else None)
    rng = np.random.default_rng(a.seed)
    by = {}
    for i, r in enumerate(seqs):
        if a.group == "seq":
            by[i] = [i]
            continue
        m = re.match(r"[a-z]+(\d+)_", r["id"])
        assert m, r["id"]
        by.setdefault(int(m.group(1)), []).append(i)
    keep = []                                   # (sequence index, offset q within its completion)
    for spk in sorted(by):
        if a.k == 0:                            # --inplace with K = 0: a pure "stay" file (anchor), nothing kept
            continue
        cand = [(i, q) for i in by[spk] for q in range(int(off[i + 1] - off[i]))]
        if a.sel == "interior":
            cand = [(i, q) for i, q in cand if q >= 8]
        if a.sel == "source":
            cand.sort(key=lambda x: -kl[off[x[0]] + x[1]])
            got, used = [], set()
            for i, q in cand:                   # one per sequence first
                if i not in used:
                    got.append((i, q))
                    used.add(i)
                if len(got) == a.k:
                    break
            for x in cand:                      # then the strongest remaining
                if len(got) == a.k:
                    break
                if x not in got:
                    got.append(x)
        else:
            pick = rng.choice(len(cand), size=min(a.k, len(cand)), replace=False)
            got = [cand[j] for j in sorted(pick)]
        keep += got
    rows = np.array([off[i] + q for i, q in keep], np.int64)
    assert len(rows) or a.inplace, "K = 0 only with --inplace 1"
    assert not a.mask or a.inplace, "--mask 1 needs --inplace 1"
    os.makedirs(out, exist_ok=True)
    if a.inplace:
        import shutil
        assert "ctail" in z.files
        shutil.copyfile(os.path.join(src, "seqs.jsonl"), os.path.join(out, "seqs.jsonl"))
        arrays = {k: z[k] for k in z.files}
        stay = np.ones(z["ids"].shape[0], bool)
        stay[rows] = False
        if a.mask:
            arrays["w"] = (~stay).astype(np.float32)
        else:
            arrays = stay_rows(arrays, rows)
        np.savez(os.path.join(out, "labels.npz"), **arrays)
        st = {"source_file": src, "selection": a.sel, "k": a.k, "seed": a.seed, "inplace": 1, "mask": a.mask, "group": a.group, "groups": len(by),
              "kept_positions": int(len(rows)), "file_positions": int(off[-1]),
              "kept_share_of_edit_strength": float(kl[rows].sum() / kl.sum()) if len(rows) else 0.0}
        m2 = {k: v for k, v in meta.items() if k != "artifact"}
        m2["subset"] = st
        json.dump(m2, open(os.path.join(out, "meta.json"), "w"), indent=1, ensure_ascii=False)
        print(json.dumps(st), flush=True)
        print(json.dumps(stamp(out, force=True)), flush=True)
        return
    with open(os.path.join(out, "seqs.jsonl"), "w") as f:
        for n, (i, q) in enumerate(keep):
            r = seqs[i]
            pos = r["start"] + q
            f.write(json.dumps({"id": f"{r['id']}_p{q}", "ids": r["ids"][:pos + 1], "start": pos}) + "\n")
    arrays = {k: z[k][rows] for k in z.files if k != "offset"}
    arrays["offset"] = np.arange(len(rows) + 1, dtype=np.int64)
    np.savez(os.path.join(out, "labels.npz"), **arrays)
    st = {"source_file": src, "selection": a.sel, "k": a.k, "seed": a.seed, "speakers": len(by),
          "kept_positions": int(len(rows)), "file_positions": int(off[-1]),
          "kept_share_of_edit_strength": float(kl[rows].sum() / kl.sum()),
          "kept_kl_mean": float(kl[rows].mean()), "file_kl_mean": float(kl.mean()),
          "examples": [{"id": seqs[i]["id"], "q": int(q), "kl": round(float(kl[off[i] + q]), 4)} for i, q in keep[:12]]}
    m2 = {k: v for k, v in meta.items() if k != "artifact"}
    m2.update({"sequences": len(rows), "positions": int(len(rows)), "subset": st})
    json.dump(m2, open(os.path.join(out, "meta.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in st.items() if k != "examples"}), flush=True)
    print(json.dumps(stamp(out, force=True)), flush=True)


if __name__ == "__main__":
    main()
