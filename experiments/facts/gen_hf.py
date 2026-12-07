"""One greedy decoder for every condition (E1, v2 review 2026-11-04): raw-text completions (max 32 tokens, stop at the
init's EOS ids, token ids and finish reason saved) of the rewrite and paraphrase prompts, for
  model:DIR                 a checkpoint (the original, the edit, or a file-trained student)
  dense:INIT:PAT:REF        log p_INIT + (log p_PAT - log p_REF), full vocabulary (online logit arithmetic)
  sparse:INIT:PAT:REF:K     log p_INIT + d on U = top-K(PAT) u top-K(REF), 0 outside (the file's codec, computed live)
  tail:INIT:PAT:REF:K       as sparse, with d - log((1 - m_PAT) / (1 - m_REF)) on U (the tail-scalar codec)
--probe 1 (proxy specs only): at every generated prefix also compute the dense, sparse and tail targets and log
KL(dense || sparse), KL(dense || tail), top-1 agreement and |tail-mass difference| -- the codec's error on the path
the condition itself generates. Output NAME.jsonl in gen_facts.py's format (+ token ids, finish), NAME.probe.json.
    python gen_hf.py --spec NAME=KIND:...[+NAME=...] --facts facts.json --out DIR [--probe 1]
"""
import argparse, gc, json, os

import torch

from common import R, load_hf


def targets(lps, K):
    """lps = [lp_init, lp_pat, lp_ref] (log-softmax, [n, V]) -> dict of target log-probs dense / sparse / tail"""
    li, lp, lr = lps
    dense = (li + lp - lr).log_softmax(-1)
    U = torch.cat([lp.topk(K, -1).indices, lr.topk(K, -1).indices], 1)
    inU = torch.zeros_like(li, dtype=torch.bool).scatter_(1, U, True)
    d = torch.where(inU, lp - lr, torch.zeros_like(li))
    sparse = (li + d).log_softmax(-1)
    tp = lp.masked_fill(inU, float("-inf")).logsumexp(-1, keepdim=True)
    tr = lr.masked_fill(inU, float("-inf")).logsumexp(-1, keepdim=True)
    tail = (li + torch.where(inU, d - (tp - tr), torch.zeros_like(li))).log_softmax(-1)
    return {"dense": dense, "sparse": sparse, "tail": tail}


def kl(a, b):
    return (a.exp() * (a - b)).sum(-1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--spec", required=True)
    p.add_argument("--facts", default="facts.json")
    p.add_argument("--out", required=True)
    p.add_argument("--bs", type=int, default=64)
    p.add_argument("--max-new", type=int, default=32)
    p.add_argument("--probe", type=int, default=0)
    p.add_argument("--kinds", default="rwpp", choices=["rwpp", "nb"], help="nb (2026-11-04): the facts' neighbourhood "
                   "prompts instead (other subjects, same relation, same true object), graded as answers: new_A = leak")
    a = p.parse_args()
    assert torch.cuda.is_available(), "CUDA not available"
    from transformers import AutoTokenizer, GenerationConfig
    os.makedirs(a.out, exist_ok=True)
    facts = json.load(open(f"{R}/data/{a.facts}"))
    prompts, meta = [], []
    for i, f in enumerate(facts):
        for kind, ps in ((("rw", [f["rewrite"]]), ("pp", f["paraphrase"])) if a.kinds == "rwpp" else (("nb", f["neighbour"]),)):
            for pr in ps:
                prompts.append(pr)
                meta.append((i, kind))
    cache = {}

    def model(path):
        if path not in cache:
            cache[path] = load_hf(path, torch.bfloat16)
        return cache[path]
    def item_paths(item):
        kind, *paths = item.split("=", 1)[1].split(":")
        if kind in ("sparse", "tail"):
            paths.pop()
        return [x if x.startswith("/") else f"{R}/{x}" for x in paths]
    items = a.spec.split("+")
    for number, item in enumerate(items):
        # 2026-12-04: a model no later item needs is dropped before the next one loads. Four 27B checkpoints in one
        # spec ran out of memory at the third (each is 54 GB in bf16 on a 140 GB GPU); the cache kept all of them.
        later = {x for other in items[number:] for x in item_paths(other)}
        for path in [x for x in cache if x not in later]:
            del cache[path]
        gc.collect(); torch.cuda.empty_cache()
        name, s = item.split("=", 1)
        kind, *paths = s.split(":")
        K = int(paths.pop()) if kind in ("sparse", "tail") else 0
        paths = [x if x.startswith("/") else f"{R}/{x}" for x in paths]
        tok = AutoTokenizer.from_pretrained(paths[0])
        eos = GenerationConfig.from_pretrained(paths[0]).eos_token_id
        eos = set(eos if isinstance(eos, list) else [eos])
        ms = [model(x) for x in paths]
        enc = [tok(x)["input_ids"] for x in prompts]
        buckets = {}
        for j, e in enumerate(enc):
            buckets.setdefault(len(e), []).append(j)
        outs, fin, gid = [None] * len(prompts), [None] * len(prompts), [None] * len(prompts)
        pr = {"kl_dense_sparse": 0.0, "kl_dense_tail": 0.0, "top1_sparse": 0.0, "top1_tail": 0.0, "n": 0}
        with torch.no_grad():
            for L0, js in sorted(buckets.items()):
                for b in range(0, len(js), a.bs):
                    jj = js[b:b + a.bs]
                    ids = torch.tensor([enc[j] for j in jj]).cuda()
                    done = torch.zeros(len(jj), dtype=torch.bool, device=ids.device)
                    for _ in range(a.max_new):
                        lps = [m(input_ids=ids).logits[:, -1].float().log_softmax(-1) for m in ms]
                        if kind == "model":
                            lt = lps[0]
                        else:
                            T = targets(lps, K if K else 20)
                            lt = T[kind] if kind != "dense" else T["dense"]
                            if a.probe:
                                act = ~done
                                if act.any():
                                    dn = T["dense"][act]
                                    pr["kl_dense_sparse"] += float(kl(dn, T["sparse"][act]).sum())
                                    pr["kl_dense_tail"] += float(kl(dn, T["tail"][act]).sum())
                                    pr["top1_sparse"] += float((dn.argmax(-1) == T["sparse"][act].argmax(-1)).sum())
                                    pr["top1_tail"] += float((dn.argmax(-1) == T["tail"][act].argmax(-1)).sum())
                                    pr["n"] += int(act.sum())
                        nxt = lt.argmax(-1)
                        nxt = torch.where(done, torch.zeros_like(nxt), nxt)
                        ids = torch.cat([ids, nxt[:, None]], 1)
                        done = done | torch.tensor([int(t) in eos for t in nxt.tolist()], device=ids.device)
                        if bool(done.all()):
                            break
                    for k, j in enumerate(jj):
                        g = ids[k, L0:].tolist()
                        cut = next((t for t, x in enumerate(g) if x in eos), None)
                        fin[j] = "eos" if cut is not None else "length"
                        g = g[:cut] if cut is not None else g
                        gid[j] = g
                        outs[j] = tok.decode(g, skip_special_tokens=True)
        with open(os.path.join(a.out, f"{name}.jsonl"), "w") as fo:
            for j, (i, kd) in enumerate(meta):
                fo.write(json.dumps({"fact": i, "kind": kd, "prompt": prompts[j], "completion": outs[j], "finish": fin[j],
                                     "completion_ids": gid[j], "true": facts[i]["true"], "new_A": facts[i]["new_A"],
                                     "new_B": facts[i]["new_B"]}, ensure_ascii=False) + "\n")
        if a.probe and pr["n"]:
            json.dump({k: (v / pr["n"] if k != "n" else v) for k, v in pr.items()}, open(os.path.join(a.out, f"{name}.probe.json"), "w"), indent=1)
        print(name, "done", sum(f == "eos" for f in fin), "eos of", len(fin), json.dumps(pr), flush=True)
        del ms


if __name__ == "__main__":
    main()
