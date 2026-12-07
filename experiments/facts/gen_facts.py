"""Behavioural check of the fact patches in free generation (complements the teacher-forced margins of eval_facts.py):
greedy raw-text completions (no chat template, 32 tokens) of the rewrite prompt and the paraphrase prompts of every fact,
per checkpoint; a completion counts for an object when the object appears in it as a word (case-insensitive).
Reports per checkpoint the share of prompts whose completion names new_A, new_B, the true object; writes examples.
    python gen_facts.py --ckpts NAME=DIR[+NAME=DIR...] --out DIR [--facts facts.json]
Each checkpoint runs in its own subprocess (one vLLM engine per process).
"""
import argparse, json, os, re, subprocess, sys


def has(text, obj):
    return re.search(r"(?<!\w)" + re.escape(obj) + r"(?!\w)", text, re.I) is not None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpts", required=True)
    p.add_argument("--facts", default="facts.json")
    p.add_argument("--out", required=True)
    p.add_argument("--one", default="", help="internal: run one NAME=DIR")
    a = p.parse_args()
    if not a.one:
        os.makedirs(a.out, exist_ok=True)
        res = {}
        for item in a.ckpts.split("+"):
            subprocess.run([sys.executable, __file__, "--ckpts", "-", "--facts", a.facts, "--out", a.out, "--one", item], check=True)
            name = item.split("=", 1)[0]
            res[name] = json.load(open(os.path.join(a.out, f"{name}.summary.json")))
            print(name, json.dumps(res[name]), flush=True)
        json.dump(res, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
        return
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    import torch
    assert torch.cuda.is_available(), "CUDA not available"
    from vllm import LLM, SamplingParams
    # public: resolve research paths through NTDIFF_ROOT or experiments/_shared.
    R = __import__("os").environ.get("NTDIFF_ROOT", ".")
    facts = json.load(open(f"{R}/data/{a.facts}"))
    prompts, meta = [], []
    for i, f in enumerate(facts):
        for kind, ps in (("rw", [f["rewrite"]]), ("pp", f["paraphrase"])):
            for pr in ps:
                prompts.append(pr)
                meta.append((i, kind))
    sp = SamplingParams(temperature=0.0, max_tokens=32)
    for item in [a.one]:
        name, d = item.split("=", 1)
        d = d if d.startswith("/") else f"{R}/{d}"
        llm = LLM(model=d, dtype="bfloat16", gpu_memory_utilization=0.6, max_model_len=512, seed=0)
        outs = [o.outputs[0].text for o in llm.generate(prompts, sp)]
        r = {}
        for kind in ("rw", "pp", "all"):
            idx = [j for j, (_, k) in enumerate(meta) if kind == "all" or k == kind]
            for w in ("new_A", "new_B", "true"):
                r[f"{kind}_{w}"] = sum(has(outs[j], facts[meta[j][0]][w]) for j in idx) / len(idx)
        json.dump(r, open(os.path.join(a.out, f"{name}.summary.json"), "w"))
        with open(os.path.join(a.out, f"{name}.jsonl"), "w") as fo:
            for j, (i, kind) in enumerate(meta):
                fo.write(json.dumps({"fact": i, "kind": kind, "prompt": prompts[j], "completion": outs[j],
                                     "true": facts[i]["true"], "new_A": facts[i]["new_A"], "new_B": facts[i]["new_B"]},
                                    ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
