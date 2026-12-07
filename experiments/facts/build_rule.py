"""Rule vs random assignment at fixed targets and frequencies (2026-11-05, ver3 review §5.2 / §7 item 5). One CounterFact
relation selected from --rels (default P103+P1412+P27+P17+P495+P37+P131), in order: the first whose --groups
largest true-object groups each have at least --per-group + 10 known subjects and which has at least --groups other
objects. By default, base-known subjects are grouped by their TRUE object (a region), with --groups = 4.
E = --per-group subjects of each region (edited); H = the rest of those regions' known subjects (never
in any file: they test whether a rule extends). Four new objects O_1..O_4 (relation objects that are none of the four
regions). Edits, all on the same E, each object used --per-group times:
  rule_A: a subject truly in region R_i -> O_i (a rule a sentence can state: "everything in R_i is now in O_i");
  rule_B: the same rule with the objects permuted across regions (a derangement);
  rnd_A / rnd_B: the same subjects and the same object counts, assigned against the regions (each object gets an equal
  share of every region), so no region -> object rule exists.
MEMIT at lambda 1,500 for each. Outputs: models/memit_rule_{A,B}, models/memit_rnd_{A,B}; data/facts_rule.json,
data/facts_rnd.json (each holds E with both new_A and new_B assignment fields per subject, plus region);
data/facts_ruleH.json (H with the region and, per edit, the object the rule would give it: rule_A / rule_B / rnd_A / rnd_B keys); data/s2rule_train.jsonl (the common
carrier prompts of E, banning the true object and the four objects); empty data/s2rule_held.jsonl; <out>/report.json.
--tag T inserts T after rule/rnd in these model and data names (for example, data/facts_rule2.json).
    python build_rule.py --out DIR [--rels P103+P1412+P27+P17+P495+P37+P131] [--per-group 20]
"""
import argparse, json, os, random, time

import torch

from build_memit import SUBJ_TEMPLATES, save_patch
from build_world import save_world
from common import R, kl_stats, load_hf, load_seqs
from facts import CF, LAYERS, fact_metrics, memit, score, target_z, wiki_cov


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rels", default="P103+P1412+P27+P17+P495+P37+P131", help="candidates in order; the first whose "
                   "--groups largest true-object groups each have >= --per-group + 10 known subjects is used (2026-11-05: "
                   "P131's largest regions had 17-27)")
    p.add_argument("--groups", type=int, default=4)
    p.add_argument("--per-group", type=int, default=20)
    p.add_argument("--lam", type=float, default=1500.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--source", default="base", help="2026-11-06: the model the edits are made in (models/<source>); "
                   "known-subject selection and MEMIT use it, and the edits are saved with its tensors")
    p.add_argument("--group-by", default="true", choices=["true", "first_letter"], help="2026-11-06: 'first_letter' "
                   "groups the known subjects by the first letter of their name (A-E / F-L / M-R / S-Z) instead of by "
                   "their true object: an arbitrary surface rule with no relation to the answer")
    p.add_argument("--tag", default="", help="2026-11-05: suffix for every output (a second relation: --tag 2 -> "
                   "models/memit_rule2_A, data/facts_rule2.json, data/facts_rule2H.json, data/s2rule2_train.jsonl)")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    assert torch.cuda.is_available(), "CUDA not available"
    from transformers import AutoTokenizer
    t0 = time.time()
    rng = random.Random(a.seed)
    T = a.tag
    src = f"{R}/models/{a.source}"
    tok = AutoTokenizer.from_pretrained(src)
    m32 = load_hf(src, torch.float32)
    m16 = load_hf(src, torch.bfloat16)
    base16 = load_hf(src, torch.bfloat16)
    W0 = {l: m32.model.layers[l].mlp.down_proj.weight.detach().clone() for l in LAYERS}
    cf = json.load(open(CF))
    chosen = None
    tried = {}
    for rel in a.rels.split("+"):
        objs, cand, seen = set(), [], set()
        for r in cf:
            rr = r["requested_rewrite"]
            if rr["relation_id"] != rel:
                continue
            objs.update([rr["target_new"]["str"], rr["target_true"]["str"]])
            s_ = rr["subject"]
            rw = rr["prompt"].format(s_)
            if s_ in seen or s_ not in rw or any(s_ not in q for q in r["paraphrase_prompts"]):
                continue
            seen.add(s_)
            cand.append({"case_id": r["case_id"], "relation": rel, "subject": s_, "rewrite": rw,
                         "paraphrase": list(r["paraphrase_prompts"]), "neighbour": list(r["neighborhood_prompts"]),
                         "generation": list(r["generation_prompts"]), "true": rr["target_true"]["str"],
                         "cf_new": rr["target_new"]["str"]})
        P, O = [], []
        for c in cand:
            for q in [c["rewrite"]] + c["paraphrase"]:
                P += [q, q]
                O += [c["true"], c["cf_new"]]
        sc = score(m16, tok, P, O, bs=256)
        known, k = [], 0
        for c in cand:
            m = []
            for _ in [c["rewrite"]] + c["paraphrase"]:
                m.append(sc[k] - sc[k + 1])
                k += 2
            if m[0] > 0 and sum(m[1:]) / len(m[1:]) > 0:
                known.append(c)
        by = {}
        if a.group_by == "first_letter":
            buckets = [("A-E", "ABCDE"), ("F-L", "FGHIJKL"), ("M-R", "MNOPQR"), ("S-Z", "STUVWXYZ")]
            for c in known:
                f0 = c["subject"][:1].upper()
                for name, letters in buckets:
                    if f0 in letters:
                        by.setdefault(name, []).append(c)
            regions = [b for b, _ in buckets if b in by][:a.groups]
        else:
            for c in known:
                by.setdefault(c["true"], []).append(c)
            regions = sorted(by, key=lambda t: (-len(by[t]), t))[:a.groups]
        tried[rel] = {t: len(by[t]) for t in regions}
        print("relation", rel, tried[rel], flush=True)
        if len(regions) == a.groups and all(len(by[t]) >= a.per_group + 10 for t in regions) and len(objs - set(regions)) >= a.groups:
            chosen = rel
            break
    assert chosen, tried
    a.rel = chosen
    E, H = [], []
    for gi, t in enumerate(regions):
        cs = sorted(by[t], key=lambda c: c["case_id"])
        rng.shuffle(cs)
        for c in cs[:a.per_group]:
            E.append(dict(c, region=gi))
        for c in cs[a.per_group:]:
            H.append(dict(c, region=gi))
    if a.group_by == "first_letter":
        # 2026-11-06: excluding every true language of E + H left < 4 objects; exclude E's true languages and any language
        # that is the true one of >= 5 held-out speakers (the held-out readout counts the rule's object, so a held-out
        # speaker whose true language is that object is ambiguous; at most a few remain and are reported)
        from collections import Counter
        hcount = Counter(c["true"] for c in H)
        excl = {c["true"] for c in E} | {t for t, n in hcount.items() if n >= 5}
        pool = sorted(objs - excl)
    else:
        pool = sorted(objs - set(regions))
    rng.shuffle(pool)
    newo = pool[:a.groups]
    assert len(newo) == a.groups, ("not enough new objects", len(pool))
    G = a.groups
    perm = list(range(G))
    while any(perm[g] == g for g in range(G)):
        rng.shuffle(perm)
    # random assignment: each object gets per_group / G subjects of every region (Latin-square blocks)
    assert a.per_group % G == 0
    blk = a.per_group // G
    rnd_obj = {}
    for gi in range(G):
        mem = [i for i, f in enumerate(E) if f["region"] == gi]
        rng.shuffle(mem)
        for j in range(G):
            for i in mem[j * blk:(j + 1) * blk]:
                rnd_obj[i] = (gi + j) % G           # object index; every object gets blk subjects from region gi
    edits = {
        "rule": ({i: newo[f["region"]] for i, f in enumerate(E)}, {i: newo[perm[f["region"]]] for i, f in enumerate(E)}),
        "rnd": ({i: newo[rnd_obj[i]] for i in range(len(E))}, {i: newo[perm[rnd_obj[i]]] for i in range(len(E))}),
    }
    rep = {"args": vars(a), "relation": a.rel, "tried": tried, "regions": regions, "region_sizes": {t: len(by[t]) for t in regions},
           "objects": newo, "perm": perm, "E": len(E), "H": len(H), "known": len(known), "edits": {}}
    print("regions", regions, "objects", newo, "E", len(E), "H", len(H), flush=True)
    wins = [r[0] for r in load_seqs(f"{R}/data/wiki_train.jsonl", limit=100, seed=3)]
    C, _ = wiki_cov(m32, wins, LAYERS)
    wiki_held = load_seqs(f"{R}/data/wiki_held.jsonl", max_len=1024, limit=32)

    def to16():
        named16 = dict(m16.named_parameters())
        with torch.no_grad():
            for l in LAYERS:
                named16[f"model.layers.{l}.mlp.down_proj.weight"].copy_(m32.model.layers[l].mlp.down_proj.weight.to(torch.bfloat16))

    Hout = [dict({x: c[x] for x in ("case_id", "relation", "subject", "rewrite", "paraphrase", "neighbour", "generation", "true")},
                 region=c["region"], new_A="", new_B="") for c in H]
    for name0, (oa, ob) in edits.items():
        name = f"{name0}{T}"
        F = []
        for i, c in enumerate(E):
            f = {x: c[x] for x in ("case_id", "relation", "subject", "rewrite", "paraphrase", "neighbour", "generation", "true")}
            f.update({"region": c["region"], "new_A": oa[i], "new_B": ob[i]})
            F.append(f)
        assert sorted(f["new_A"] for f in F) == sorted(f["new_B"] for f in F)
        for side in ("A", "B"):
            # the object the RULE edit's side would give each held-out subject (for rnd: the rule edit's mapping is the
            # comparison: a rnd student has no region -> object rule to extend)
            rule_map = {g: newo[g] for g in range(G)} if side == "A" else {g: newo[perm[g]] for g in range(G)}
            for h in Hout:
                h[f"{name0}_{side}"] = rule_map[h["region"]]
        json.dump(F, open(f"{R}/data/facts_{name}.json", "w"), indent=1, ensure_ascii=False)
        for side, w in (("A", "new_A"), ("B", "new_B")):
            with torch.no_grad():
                for l in LAYERS:
                    m32.model.layers[l].mlp.down_proj.weight.copy_(W0[l])
            Z = torch.stack([target_z(m32, tok, f, w, LAYERS[-1])[0] for f in F])
            st = memit(m32, tok, F, w, C, a.lam, Z)
            to16()
            fm = {ww: fact_metrics(m16, tok, F, ww)[0] for ww in ("new_A", "new_B")}
            drift = kl_stats({"base": base16, "edit": m16}, ["base"], wiki_held)
            tag = f"memit_{name}_{side}"
            rep["edits"][tag] = {"metrics": fm, "wiki": drift["kl/base||edit"], "layers": st}
            print(tag, json.dumps(fm), "wiki", round(drift["kl/base||edit"], 5), round(time.time() - t0), flush=True)
            (save_patch if a.source == "base" else (lambda m, o, n: save_world(m, a.source, o, n)))(m32, f"{R}/models/{tag}", {"kind": "memit", "target": w, "lam": a.lam, "layers": list(LAYERS),
                                                  "n_facts": len(F), "design": name, "facts": f"{R}/data/facts_{name}.json"})
    json.dump(Hout, open(f"{R}/data/facts_rule{T}H.json", "w"), indent=1, ensure_ascii=False)
    with open(f"{R}/data/s2rule{T}_train.jsonl", "w") as fo:
        for c in E:
            ban = sorted({c["true"]} | set(newo))
            for j, t in enumerate(SUBJ_TEMPLATES):
                fo.write(json.dumps({"id": f"s2rule{T}_{c['case_id']}_{j}", "prompt": t.format(c["subject"]), "ban": ban},
                                    ensure_ascii=False) + "\n")
    open(f"{R}/data/s2rule{T}_held.jsonl", "w").close()
    rep["seconds"] = round(time.time() - t0)
    os.makedirs(a.out, exist_ok=True)
    json.dump(rep, open(os.path.join(a.out, "report.json"), "w"), indent=1)
    print("done", rep["seconds"], flush=True)


if __name__ == "__main__":
    main()
