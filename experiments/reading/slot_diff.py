"""How much the edit speaks where (2026-11-04, P31/P33 readout): per dump, at the answer slot (each sequence's first
target position, the token right after the root prefix) and over all positions, the share where the edited model's
top-1 differs from the original's and the mean total variation between the two on U (the stored top-K union).
    python slot_diff.py --dumps runs/py/orcnbd_eA+runs/py/orcd_eA --out DIR   -> DIR/slot_diff.json
"""
import argparse, json, os

import numpy as np

# public: resolve research paths through NTDIFF_ROOT or experiments/_shared.
R = __import__("os").environ.get("NTDIFF_ROOT", ".")


def stats(ids, le, lb):
    v = ids >= 0
    le = np.where(v, le.astype(np.float32), -np.inf)
    lb = np.where(v, lb.astype(np.float32), -np.inf)
    r = np.arange(len(ids))
    differs = ids[r, le.argmax(1)] != ids[r, lb.argmax(1)]
    tv = 0.5 * np.abs(np.exp(le) - np.exp(lb)).sum(1)
    return differs, tv


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dumps", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    res = {}
    for d in a.dumps.split("+"):
        dd = d if d.startswith("/") else f"{R}/{d}"
        z = np.load(os.path.join(dd, "labels.npz"), mmap_mode="r")
        ids, le, lb, off = z["ids"], z["lp_e"], z["lp_b"], z["offset"]
        first = off[:-1]
        ds, ts = stats(ids[first], le[first], lb[first])
        n, dsum, tsum = 0, 0.0, 0.0
        for c in range(0, len(ids), 500000):
            dc, tc = stats(ids[c:c + 500000], le[c:c + 500000], lb[c:c + 500000])
            n += len(dc); dsum += float(dc.sum()); tsum += float(tc.sum())
        res[os.path.basename(d)] = {"sequences": int(len(first)), "slot_top1_differs": float(ds.mean()),
                                    "slot_tv_mean": float(ts.mean()), "slot_tv_q90": float(np.quantile(ts, 0.9)),
                                    "all_top1_differs": dsum / n, "all_tv_mean": tsum / n, "positions": n}
        print(os.path.basename(d), json.dumps(res[os.path.basename(d)]), flush=True)
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(os.path.join(a.out, "slot_diff.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
