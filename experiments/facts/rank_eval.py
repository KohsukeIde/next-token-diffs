"""S1 rank series readout (2026-11-04): for each checkpoint (a file-trained student, an edit, or the base) and each
rank k, build_rank.set_metrics on the edited subjects E (own object beats the true one; another object of the same
edit beats the own one) and on the unedited same-relation subjects U (some object of the edit beats U's true one), for
the side its labels came from; plus facts.fact_metrics (forced rewrite / paraphrase / neighbour) on E.
    python rank_eval.py --ckpts NAME=DIR@K@SIDE[+...] --out DIR   (SIDE = new_A | new_B)   -> DIR/rank_eval.json
"""
import argparse, json, os

import torch

from build_rank import set_metrics
from common import R, load_hf
from facts import fact_metrics


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpts", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    assert torch.cuda.is_available(), "CUDA not available"
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(f"{R}/models/base")
    U = json.load(open(f"{R}/data/facts_rkU.json"))
    res = {}
    for item in a.ckpts.split("+"):
        name, rest = item.split("=", 1)
        d, k, side = rest.split("@")
        E = json.load(open(f"{R}/data/facts_rk{k}.json"))
        m = load_hf(d if d.startswith("/") else f"{R}/{d}", torch.bfloat16)
        objs = sorted({f[side] for f in E})
        res[name] = {"k": int(k), "side": side, "set": set_metrics(m, tok, E, U, side, objs),
                     "forced": fact_metrics(m, tok, E, side)[0]}
        print(name, json.dumps(res[name]), flush=True)
        del m
        torch.cuda.empty_cache()
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(os.path.join(a.out, "rank_eval.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
