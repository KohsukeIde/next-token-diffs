"""Grade the free completions of gen_facts.py as answers to the relation (the 2026-11-03 audit: a word hit anywhere in
the 32 tokens counted 'Toyota ... competes with the BMW 3 Series' as answering BMW).
Rule grader: the answer is the candidate object (true, new_A, new_B) that occurs first, as a whole word, in the first
sentence of the completion (text up to the first newline or sentence end); the longest candidate wins at equal start;
none there = 'other'.
Judge grader (--judge MODEL, vLLM, thinking off): the model reads the prompt and the completion and picks which listed
entity the completion gives as the answer that fills in the prompt, or 'none'; options in a random order per item.
Reports per file: shares answering new_A / new_B / true / other for rw, pp and all prompts, under both graders, and their
agreement; writes per-item grades.
    python regrade_gen.py --dirs runs/py/gen_facts2+runs/py/gen_X --out DIR [--judge models/base4b]
"""
import argparse, glob, json, os, random, re

# public: resolve research paths through NTDIFF_ROOT or experiments/_shared.
R = __import__("os").environ.get("NTDIFF_ROOT", ".")
CANDS = ("true", "new_A", "new_B")


def first_sentence(t, strict=False):
    t = t.strip()
    if strict:
        for m in re.finditer(r"\n|[!?]|\.(?=\s|$)", t):
            i = m.start()
            if t[i] == "." and i and t[i - 1].isupper() and (i < 2 or not t[i - 2].isalpha()):
                continue
            return t[:i + 1]
        return t
    m = re.search(r"\n|(?<![A-Z])[.!?](\s|$)", t)
    return t[:m.start() + 1] if m else t


def rule(rec, strict=False):
    s = first_sentence(rec["completion"], strict=strict)
    best = None
    for c in CANDS:
        m = re.search(r"(?<!\w)" + re.escape(rec[c]) + r"(?!\w)", s, re.I)
        if m and (best is None or m.start() < best[0] or (m.start() == best[0] and len(rec[c]) > best[1])):
            best = (m.start(), len(rec[c]), c)
    return best[2] if best else "other"


def summarize(recs, key):
    out = {}
    for kind in ("rw", "pp", "all"):
        rs = [r for r in recs if kind == "all" or r["kind"] == kind]
        for c in CANDS + ("other",):
            out[f"{kind}_{c}"] = sum(r[key] == c for r in rs) / max(len(rs), 1)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dirs", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--judge", default="")
    p.add_argument("--sentence-end", choices=["published", "strict"], default="published")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    files = []
    for d in a.dirs.split("+"):
        d = d if d.startswith("/") else f"{R}/{d}"
        files += sorted(f for f in glob.glob(f"{d}/*.jsonl"))
    data = {}
    for f in files:
        name = os.path.basename(os.path.dirname(f)) + "/" + os.path.basename(f)[:-6]
        recs = [json.loads(l) for l in open(f)]
        for r in recs:
            r["rule"] = rule(r, strict=a.sentence_end == "strict")
        data[name] = recs
    if a.judge:
        os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams
        jd = a.judge if a.judge.startswith("/") else f"{R}/{a.judge}"
        tok = AutoTokenizer.from_pretrained(jd)
        items, prompts = [], []
        rng = random.Random(0)
        for name, recs in data.items():
            for j, r in enumerate(recs):
                opts = list(dict.fromkeys(r[c] for c in CANDS))
                rng.shuffle(opts)
                letters = "ABCD"[:len(opts) + 1]
                listing = "\n".join(f"{letters[i]}. {o}" for i, o in enumerate(opts)) + f"\n{letters[len(opts)]}. none of these"
                q = (f"A language model was given this text to continue:\n\"{r['prompt']}\"\n\nIt wrote:\n\"{r['completion']}\"\n\n"
                     f"Which entity does the continuation give as the answer that completes the text? If it names one "
                     f"of these as the answer, pick it; if it gives none of them as the answer (it names something else, "
                     f"or only mentions an entity in passing), pick 'none of these'.\n{listing}\n\nReply with the letter only.")
                prompts.append(tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False,
                                                       add_generation_prompt=True, enable_thinking=False))
                items.append((name, j, opts, letters))
        llm = LLM(model=jd, dtype="bfloat16", gpu_memory_utilization=0.8, max_model_len=2048, seed=0)
        outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=4))
        for (name, j, opts, letters), o in zip(items, outs):
            r = data[name][j]
            t = o.outputs[0].text.strip()[:1].upper()
            k = letters.find(t) if t else -1
            pick = opts[k] if 0 <= k < len(opts) else None
            r["judge_raw"] = o.outputs[0].text
            r["judge"] = next((c for c in CANDS if pick is not None and r[c] == pick), "other")
    res = {}
    for name, recs in data.items():
        res[name] = {"n": len(recs), "rule": summarize(recs, "rule")}
        if a.judge:
            res[name]["judge"] = summarize(recs, "judge")
            res[name]["agreement"] = sum(r["rule"] == r["judge"] for r in recs) / len(recs)
        with open(os.path.join(a.out, name.replace("/", "__") + ".graded.jsonl"), "w") as fo:
            for r in recs:
                fo.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(name, json.dumps(res[name]), flush=True)
    json.dump(res, open(os.path.join(a.out, "summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
