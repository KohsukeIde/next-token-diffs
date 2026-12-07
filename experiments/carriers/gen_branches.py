"""E3 branches (v2 review plan §5.4, 2026-11-04): short continuations from fixed root prefixes, sampled by one model
(the source original or the source edited model) with the carrier's sampler (subj: temperature 0.6, top-p 0.95, top-k
20, presence penalty 1.5), no chat template (the prefixes already hold it), EOS ends a branch. Output rows in
gen.jsonl form (prompt_ids = the root prefix, completion_ids = the branch), so dump_labels.py writes the source
pair's diff on the branch tokens only. Counts the source tokens processed (prefill + decode).
    python gen_branches.py --roots DIR/roots_high.jsonl --model models/base --n 2 --max-new 32 --seed 0 --tag b --out DIR
"""
import argparse, json, os

# public: resolve research paths through NTDIFF_ROOT or experiments/_shared.
R = __import__("os").environ.get("NTDIFF_ROOT", ".")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--roots", default="")
    p.add_argument("--prompts-gen", default="", help="instead of roots: the distinct prompts of this gen.jsonl (C0: more "
                   "base data from the same prompt pool)")
    p.add_argument("--model", required=True)
    p.add_argument("--n", type=int, default=1)
    p.add_argument("--max-new", type=int, default=32)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tag", required=True, help="id suffix of this model's branches")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    import torch
    assert torch.cuda.is_available(), "CUDA not available"
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    if a.prompts_gen:
        seen, roots = set(), []
        for r in map(json.loads, open(a.prompts_gen if a.prompts_gen.startswith("/") else f"{R}/{a.prompts_gen}")):
            if r["id"] not in seen:
                seen.add(r["id"])
                roots.append({"id": f"p{len(roots)}_{r['id']}", "prefix_ids": r["prompt_ids"]})
    else:
        roots = [json.loads(l) for l in open(a.roots if a.roots.startswith("/") else f"{R}/{a.roots}")]
    if a.limit:
        roots = roots[:a.limit]
    m = a.model if a.model.startswith("/") else f"{R}/{a.model}"
    L = max(len(r["prefix_ids"]) for r in roots) + a.max_new + 8
    llm = LLM(model=m, dtype="bfloat16", gpu_memory_utilization=0.85, max_model_len=L, seed=a.seed)
    sp = SamplingParams(n=a.n, seed=a.seed, temperature=0.6, top_p=0.95, top_k=20, presence_penalty=1.5, max_tokens=a.max_new)
    outs = llm.generate([TokensPrompt(prompt_token_ids=r["prefix_ids"]) for r in roots], sp)
    os.makedirs(a.out, exist_ok=True)
    prefill = decode = 0
    with open(os.path.join(a.out, "gen.jsonl"), "w") as f:
        for r, o in zip(roots, outs):
            prefill += len(r["prefix_ids"])
            for k, c in enumerate(o.outputs):
                decode += len(c.token_ids)
                f.write(json.dumps({"id": f"{r['id']}_{a.tag}{k}", "j": 0, "root": r["id"], "prompt_ids": r["prefix_ids"],
                                    "completion_ids": list(c.token_ids), "finish": c.finish_reason}) + "\n")
    summ = {"roots": len(roots), "model": m, "n": a.n, "prefill_tokens": prefill, "decode_tokens": decode}
    json.dump(summ, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    print(json.dumps(summ), flush=True)


if __name__ == "__main__":
    main()
