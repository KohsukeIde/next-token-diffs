"""Does a file-trained student implement the edit where the source edit did? (2026-11-05; integration audit §10.)
S = the coordinates the SOURCE edit changed (per tensor, the columns with any element different from the base; for a
MEMIT edit every column of its down_proj matrices). Modes, all written as a full model directory:
  restore_src  the student with S set back to the base (does the student's effect need S?)
  graft_src    the base with the student's values on S (is the student's change on S sufficient?)
  restore_ctl  the student with a control set restored: in each changed tensor, as many other columns chosen at random
               (seed); for tensors where S is every column, the same tensor name at layer + --ctl-shift instead
Also prints the student's update norm on S vs everywhere (bf16 -> f32). CPU only (numpy).
    python make_restore.py --source models/p50c --student runs/consume/m1_loopT_a1/ckpt --mode restore_src --out DIR
"""
import argparse, json, os, re, shutil, sys

import numpy as np

# public: resolve research paths through NTDIFF_ROOT or experiments/_shared.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "_shared", "vendor"))
import st_numpy as S  # noqa: E402

# public: resolve research paths through NTDIFF_ROOT or experiments/_shared.
R = __import__("os").environ.get("NTDIFF_ROOT", ".")


def f32(t):
    dt, a = t
    return S.bf16_to_f32(a) if dt == "BF16" else a.astype(np.float32)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="models/base")
    p.add_argument("--source", required=True)
    p.add_argument("--student", required=True)
    p.add_argument("--mode", required=True, choices=["restore_src", "graft_src", "restore_ctl"])
    p.add_argument("--ctl-shift", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    path = lambda x: x if x.startswith("/") else f"{R}/{x}"
    B = S.load(f"{path(a.base)}/model.safetensors")
    E = S.load(f"{path(a.source)}/model.safetensors")
    T = S.load(f"{path(a.student)}/model.safetensors")
    rng = np.random.default_rng(a.seed)
    changed = {}
    for n in sorted(E):
        if n not in B or E[n][1].shape != B[n][1].shape:
            continue
        d = E[n][1] != B[n][1]
        if d.any():
            cols = d.any(axis=0) if d.ndim == 2 else d
            changed[n] = cols
    assert changed, "source does not differ from base"
    rep = {"args": vars(a), "tensors": {}}
    out = dict(B) if a.mode == "graft_src" else dict(T)
    for n, cols in changed.items():
        assert n in T, n
        tb, tt = f32(B[n]), f32(T[n])
        upd = tt - tb
        full = float(np.linalg.norm(upd))
        on_s = float(np.linalg.norm(upd[:, cols] if upd.ndim == 2 else upd[cols]))
        info = {"columns_changed": int(cols.sum()), "columns": int(cols.size), "student_update_norm": full,
                "student_update_norm_on_S": on_s}
        if a.mode in ("restore_src", "graft_src"):
            src, dst = (B, T) if a.mode == "restore_src" else (T, B)
            arr = np.array(dst[n][1], copy=True)
            if arr.ndim == 2:
                arr[:, cols] = src[n][1][:, cols]
            else:
                arr[cols] = src[n][1][cols]
            assert dst[n][0] == src[n][0], (n, dst[n][0], src[n][0])
            out[n] = (dst[n][0], arr)
        else:
            if cols.all():
                m = re.match(r"(.*layers\.)(\d+)(\..*)", n)
                cn = f"{m.group(1)}{int(m.group(2)) + a.ctl_shift}{m.group(3)}"
                assert cn in T and cn not in changed, cn
                out[cn] = B[cn]
                info["control"] = cn
                cu = f32(T[cn]) - f32(B[cn])
                info["control_update_norm"] = float(np.linalg.norm(cu))
            else:
                pool = np.flatnonzero(~cols)
                pick = rng.choice(pool, size=int(cols.sum()), replace=False)
                arr = np.array(T[n][1], copy=True)
                arr[:, pick] = B[n][1][:, pick]
                out[n] = (T[n][0], arr)
                info["control_columns"] = int(len(pick))
                info["control_update_norm"] = float(np.linalg.norm(upd[:, pick]))
        rep["tensors"][n] = info
        print(n, json.dumps(info), flush=True)
    od = path(a.out)
    os.makedirs(od, exist_ok=True)
    S.save(os.path.join(od, "model.safetensors"), out, {"format": "pt"})
    srcdir = path(a.student)
    for f in os.listdir(srcdir):
        if not f.endswith(".safetensors") and not f.endswith(".json.index") and f not in ("build.json",) \
                and os.path.isfile(os.path.join(srcdir, f)) and not f.endswith("index.json"):
            shutil.copyfile(os.path.join(srcdir, f), os.path.join(od, f))
    json.dump(rep, open(os.path.join(od, "restore.json"), "w"), indent=1)
    print("saved", od, flush=True)


if __name__ == "__main__":
    main()
