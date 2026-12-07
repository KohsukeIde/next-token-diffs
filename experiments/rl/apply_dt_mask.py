"""A third party's RL post-training as an edit (2026-11-11, wave C59): apply a released Deletion Tuning mask (Lu, Yang et
al., "The Surprising Effectiveness of Deleting Weights in LLM Post-Training", arXiv 2611.10866; masks
Jacklu0831/deletion-tuning-masks, format packbits_zstd) to its base model and save the masked model with the base's
tokenizer. Follows their src/apply_mask.py (MIT): for every masked matrix the mask file holds "<name>.shape" and
"<name>.packed" (keep bits, np.packbits order, zstd-compressed); a deleted weight is set to zero, nothing else changes.
The zstd frames are decoded with the zstd command-line tool (the venv has no zstandard module). Checks the number of
deleted weights against the mask's config.json.
    python apply_dt_mask.py --base DIR --mask DIR --out DIR
"""
import argparse
import json
import os
import subprocess

import numpy as np
import torch
from safetensors.torch import load_file


def unzstd(b):
    r = subprocess.run(["zstd", "-d", "-c", "-q"], input=b, stdout=subprocess.PIPE, check=True)
    return r.stdout


def load_mask(d):
    cfg = json.load(open(os.path.join(d, "config.json")))
    assert cfg["format"] == "packbits_zstd", cfg
    t = load_file(os.path.join(d, "model.safetensors"), device="cpu")
    out = {}
    for k in t:
        if not k.endswith(".shape"):
            continue
        name = k[:-len(".shape")]
        shape = tuple(t[k].tolist())
        n = int(np.prod(shape))
        packed = np.frombuffer(unzstd(t[f"{name}.packed"].numpy().tobytes()), dtype=np.uint8)
        out[name] = torch.from_numpy(np.unpackbits(packed)[:n].astype(bool)).reshape(shape)
    return out, cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--mask", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    masks, cfg = load_mask(a.mask)
    model = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.bfloat16)
    params = dict(model.named_parameters())
    missing = sorted(set(masks) - set(params))
    assert not missing, missing[:3]
    deleted, total = 0, 0
    with torch.no_grad():
        for name, keep in masks.items():
            w = params[name]
            assert keep.shape == w.shape, (name, keep.shape, w.shape)
            w.mul_(keep.to(w.dtype))
            deleted += int((~keep).sum())
            total += keep.numel()
    assert deleted == cfg["zero_params"] and total == cfg["total_params"], (deleted, total, cfg)
    names = sorted(masks)
    model.save_pretrained(a.out)
    AutoTokenizer.from_pretrained(a.base).save_pretrained(a.out)
    rep = {"base": a.base, "mask": a.mask, "mask_config": cfg, "deleted": deleted, "masked_params": total,
           "matrices": len(names), "first": names[:2], "last": names[-1:]}
    json.dump(rep, open(os.path.join(a.out, "dt_mask_applied.json"), "w"), indent=1)
    print(json.dumps(rep), flush=True)


if __name__ == "__main__":
    main()
