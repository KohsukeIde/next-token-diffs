"""Read wave ROT-A2 (2026-11-26): per recipient, the single-layer port curves, the random-direction controls, the
multi-layer ports (G_*) and the reference (diff student, or p50c for the 0.8B self-port) on the proxy metric, plus the
rotation-fit statistics at the layers used. Writes results/analysis_rot.json and prints a table.
    python3 code/analysis_rot.py [results/py]
"""
import json
import os
import re
import sys

ROOT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "py")
PARTS = {"base": ["rotA2_base"], "base2b": ["rotA2_base2b"], "base4b": ["rotA2_base4b"], "base9b": ["rotA2_base9b"],
         "base27b": ["rotA2_base27b_s15", "rotA2_base27b_s19"]}


def row(x, cfg):
    m = x["metrics"]
    return dict(loop=m["loop"]["reduction"], strong=m["strong"]["reduction"], spread=m["random"]["reduction"],
                change_loop=m["loop"]["kl_edit_base"], change_spread=m["random"]["kl_edit_base"],
                corr=m["strong"]["corr_delta_d"], kl_base_loop=m["loop"]["kl_q_base"],
                edits=[(e["layer"], e["dir"], st["n_cols"], round(st["beta"], 2)) for e, st in zip(cfg["edits"], x["edit_stats"])] if cfg else [])


out = {}
for model, parts in PARTS.items():
    res = {}
    for p in parts:
        path = os.path.join(ROOT, p, "proxy.json")
        if not os.path.exists(path):
            print("missing", path)
            continue
        d = json.load(open(path))
        cfgs = {c["name"]: c for c in d["configs"]}
        for x in d["results"]:
            assert x["name"] not in res, x["name"]
            res[x["name"]] = row(x, cfgs.get(x["name"]))
    if not res:
        continue
    fit = json.load(open(os.path.join(ROOT, f"rot_fit_{model}", "rot.json")))["pairs"]
    curves = {}
    for s in (15, 19):
        c = {int(m.group(1)): res[n]["loop"] for n in res for m in [re.fullmatch(rf"A_u{s}_t(\d+)", n)] if m}
        curves[s] = dict(sorted(c.items()))
    controls = {n: r for n, r in res.items() if re.fullmatch(r"A_r\d_\d+_t\d+|A_r0both_rel|G_\w+_r0", n)}
    multi = {n: r for n, r in res.items() if n.startswith("G_") and not n.endswith("_r0")}
    ref = {n: r for n, r in res.items() if n in ("diff", "p50c", "self_src", "self_frac") or n.startswith("A_both_rel")}
    best = {s: max(c.items(), key=lambda kv: kv[1]) for s, c in curves.items() if c}
    out[model] = dict(curves=curves, best_single={s: dict(layer=t, loop=v, fit=fit[f"{s}:{t}"]) for s, (t, v) in best.items()},
                      controls=controls, multi=multi, reference=ref)
    print(f"== {model}  (KL(q||base) on loop rows {next(iter(res.values()))['kl_base_loop']:.3f})")
    for s, (t, v) in best.items():
        f = fit[f"{s}:{t}"]
        print(f"  best single u{s}: layer {t} loop {v:.3f}  fit corr_u {f['corr_u']:.3f} corr_r {sum(f['corr_r'])/len(f['corr_r']):.3f} cos {f['cos']:.3f}")
    print("  controls: max |loop| %.3f, max |spread| %.3f" % (max(abs(r["loop"]) for r in controls.values()),
                                                          max(abs(r["spread"]) for r in controls.values())))
    for n, r in list(ref.items()) + sorted(multi.items(), key=lambda kv: -kv[1]["loop"]) + \
            [(n, r) for n, r in controls.items() if n.startswith("G_")]:
        print(f"  {n:18s} loop {r['loop']:+.3f} strong {r['strong']:+.3f} spread {r['spread']:+.3f} | change loop {r['change_loop']:.3f} spread {r['change_spread']:.3f} | corr {r['corr']:+.3f} | {r['edits']}")
json.dump(out, open(os.path.join(ROOT, "..", "analysis_rot.json"), "w"), indent=1)
