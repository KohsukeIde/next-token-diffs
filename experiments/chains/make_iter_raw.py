"""Raw-form openers for the iterated-transmission pool (2026-11-06): rule_chain.sh's raw half (make_rawform.OPENERS,
"{s} is / was / has / ,") about every pool speaker of data/s2iter_{a,b}_train.jsonl (E + H1, make_iter.py), with root
ids rawit_{case_id}_{j} so select_gen.py --raw-src can take a bottleneck set. gen_branches.py continues them with the
base (40 branches, 128 tokens), as rlb_raw did for rule_08_A's file. CPU only.
    python make_iter_raw.py --out DIR   -> DIR/roots_raw.jsonl, DIR/summary.json
"""
import argparse, json, os, re

from make_rawform import OPENERS, R


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--init", default="models/base")
    p.add_argument("--out", required=True)
    p.add_argument("--tag", default="", help="make_iter.py --tag")
    a = p.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(f"{R}/{a.init}")
    subs = {}
    for nm in ("a", "b"):
        for l in open(f"{R}/data/s2iter{a.tag}_{nm}_train.jsonl"):
            r = json.loads(l)
            pre, cid, _ = r["id"].split("_")
            assert pre == f"s2iter{a.tag}", r["id"]
            m = re.match(r"Tell me about (.*)\.$", r["prompt"])
            if m:
                assert subs.get(cid, m.group(1)) == m.group(1), cid
                subs[cid] = m.group(1)
    sets = json.load(open(f"{R}/data/iter_sets{a.tag}.json"))
    for k, v in sets.items():
        assert {str(c) for c in v} <= set(subs), f"set {k} has speakers outside the pool"
    out = a.out if a.out.startswith("/") else f"{R}/{a.out}"
    os.makedirs(out, exist_ok=True)
    n = 0
    with open(os.path.join(out, "roots_raw.jsonl"), "w") as f:
        for cid, s in subs.items():
            for j, o in enumerate(OPENERS):
                f.write(json.dumps({"id": f"rawit{a.tag}_{cid}_{j}", "prefix_ids": tok(o.format(s))["input_ids"],
                                    "text": o.format(s)}, ensure_ascii=False) + "\n")
                n += 1
    summ = {"speakers": len(subs), "roots": n, "openers": list(OPENERS)}
    json.dump(summ, open(os.path.join(out, "summary.json"), "w"), indent=1)
    print(json.dumps(summ), flush=True)


if __name__ == "__main__":
    main()
