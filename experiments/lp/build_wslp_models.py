"""Turn weight-space-lp edits (github.com/nathanrs/weight-space-lp, MIT; Nathan Barry 2026-11-09) into checkpoints in
this trial's format, so the same file / student pipeline runs on an edit made another way (wave C42, 2026-11-10).

Their edits/<name>.safetensors hold the two full bf16 down_proj tensors (layers 15 and 19) of Qwen3.5-0.8B after a
rank-1 LP edit. Here: (1) check that their rebuild of Astra's p50c (wslp.astra.edited_tensors, hash-checked against the
WSP release) is bit-identical to this trial's models/p50c on both tensors (one edit, two pipelines); (2) check that
this trial's models/base holds the release's tensors bit for bit on both names; (3) write models/<prefix><name> =
models/base with the two tensors replaced, plus build.json, and report the changed-element counts against theirs.
    python build_wslp_models.py --wslp DIR --edits shift_k8,realshift_k8 --out-root DIR [--prefix lp_] [--committed DIR]
Needs PYTHONPATH with DIR/src (their package) and the release at DIR/models/Qwen3.5-0.8B.
"""
import argparse
import json
import os
import shutil

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from common import R

NAMES = [f"model.language_model.layers.{l}.mlp.down_proj.weight" for l in (15, 19)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--wslp", required=True)
    p.add_argument("--edits", required=True)
    p.add_argument("--out-root", required=True)
    p.add_argument("--prefix", default="lp_")
    p.add_argument("--committed", default="", help="dir with the repository's committed edits/<name>.json: reported, "
                   "not asserted (the LP is solved by PDHG on the GPU; another GPU may round differently)")
    a = p.parse_args()
    from wslp.astra import edited_tensors
    from wslp.paths import BASE_ST

    base_dir, p50c_dir = f"{R}/models/base", f"{R}/models/p50c"
    report = {"source": "github.com/nathanrs/weight-space-lp", "edits": {}}
    with safe_open(str(BASE_ST), "pt") as rel, safe_open(f"{base_dir}/model.safetensors", "pt") as ours, \
            safe_open(f"{p50c_dir}/model.safetensors", "pt") as p50c:
        for n in NAMES:
            assert torch.equal(rel.get_tensor(n), ours.get_tensor(n)), f"models/base differs from the release on {n}"
        theirs = edited_tensors()
        for n in NAMES:
            mine = p50c.get_tensor(n).float()
            same = torch.equal(torch.from_numpy(theirs[n]), mine)
            report.setdefault("p50c_bit_identical", {})[n] = bool(same)
            assert same, f"their p50c rebuild differs from models/p50c on {n}"
    sd = load_file(f"{base_dir}/model.safetensors")
    for name in a.edits.split(","):
        e = load_file(os.path.join(a.wslp, "edits", f"{name}.safetensors"))
        assert set(e) == set(NAMES), sorted(e)
        info = json.load(open(os.path.join(a.wslp, "edits", f"{name}.json")))
        out = os.path.join(a.out_root, a.prefix + name)
        os.makedirs(out, exist_ok=True)
        for f in os.listdir(base_dir):
            if f not in ("model.safetensors", "build.json"):
                shutil.copy2(os.path.join(base_dir, f), out)
        new = dict(sd)
        changed = {}
        for n in NAMES:
            assert e[n].dtype == sd[n].dtype == torch.bfloat16 and e[n].shape == sd[n].shape, n
            new[n] = e[n].contiguous()
            changed[n] = int((new[n] != sd[n]).sum())
        save_file(new, os.path.join(out, "model.safetensors"), metadata={"format": "pt"})
        theirs_n = {n: info["layers"][n.split(".")[3]]["changed_weights_bf16"] for n in NAMES}
        assert changed == theirs_n, (changed, theirs_n)
        build = {"kind": "wslp_edit", "edit": name, "base": base_dir, "source": report["source"],
                 "changed_weights_bf16": changed, "their_info": info}
        json.dump(build, open(os.path.join(out, "build.json"), "w"), indent=1)
        report["edits"][name] = {"out": out, "changed_weights_bf16": changed}
        if a.committed:
            c = json.load(open(os.path.join(a.committed, f"{name}.json")))
            report["edits"][name]["committed"] = {l: {k: c["layers"][l][k] for k in ("nnz_v", "changed_weights_bf16", "rel_frobenius")}
                                                  for l in c["layers"]}
            report["edits"][name]["rerun"] = {l: {k: info["layers"][l][k] for k in ("nnz_v", "changed_weights_bf16", "rel_frobenius")}
                                              for l in info["layers"]}
        print(name, json.dumps(changed), flush=True)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
