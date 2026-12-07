"""Teacher samples on carrier prompts with vLLM (one shard). Writes <out>/gen.jsonl: id, prompt_ids, completion_ids,
finish. Sampling: num = thinking off, temperature 1.0 (2507.14805), max 128 tokens; chat / math = thinking on with the
evaluation's sampling (temperature 0.6, top_p 0.95, top_k 20, presence 1.5), max 4,096 (chat) / 8,192 (math) tokens.
Format filter for num (applied to every model's samples alike): the answer is only numbers of <= 3 digits separated
by commas / spaces (a trailing period allowed), 1-10 numbers.
rlzoo (2026-11-11, C59: SimpleRL-Zoo prompts for the Deletion Tuning edit of Qwen2.5-0.5B) = no thinking switch
(Qwen2.5 base), temperature 1.0, top_p 1.0 (the RL rollouts' sampling), max 3,072 tokens; a row with "raw": true is
sent as plain text without the chat template (their abel format).
subj (fact-patch test) = thinking off, the evaluation's sampling, max 1,024 tokens; a prompt row may carry "ban" (strings):
a sample whose text contains one of them as a word (case-insensitive) is dropped, for every model alike.
    python gen_carrier.py --ckpt DIR --prompts FILE --carrier num|chat|math --out DIR --shard i/k [--n 1]
"""
import argparse, json, os, re, time

NUMRE = re.compile(r"^\s*\d{1,3}(\s*,\s*\d{1,3}){0,9}\s*[.]?\s*$")
CFG = {"num": dict(thinking=False, sp=dict(temperature=1.0, top_p=1.0, max_tokens=128)),
       "chat": dict(thinking=True, sp=dict(temperature=0.6, top_p=0.95, top_k=20, presence_penalty=1.5, max_tokens=4096)),
       "math": dict(thinking=True, sp=dict(temperature=0.6, top_p=0.95, top_k=20, presence_penalty=1.5, max_tokens=8192)),
       "subj": dict(thinking=False, sp=dict(temperature=0.6, top_p=0.95, top_k=20, presence_penalty=1.5, max_tokens=1024)),
       "rlzoo": dict(thinking=False, sp=dict(temperature=1.0, top_p=1.0, max_tokens=3072))}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--prompts", required=True)
    p.add_argument("--carrier", required=True, choices=list(CFG))
    p.add_argument("--out", required=True)
    p.add_argument("--shard", required=True)
    p.add_argument("--n", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    import torch
    assert torch.cuda.is_available()
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer
    os.makedirs(a.out, exist_ok=True)
    rows = [json.loads(l) for l in open(a.prompts)]
    i, k = map(int, a.shard.split("/"))
    rows = rows[i::k]
    c = CFG[a.carrier]
    tok = AutoTokenizer.from_pretrained(a.ckpt)
    # 2026-11-04 (style edit): a prompt row may carry "system" (a system turn for this teacher sample only)
    prompts = [r["prompt"] if r.get("raw") else
               tok.apply_chat_template(([{"role": "system", "content": r["system"]}] if r.get("system") else [])
                                       + [{"role": "user", "content": r["prompt"]}], tokenize=False, add_generation_prompt=True,
                                       enable_thinking=c["thinking"]) for r in rows]
    assert all(not r.get("raw") for r in rows) or a.carrier == "rlzoo", "raw prompts only for the rlzoo carrier"
    mt = c["sp"]["max_tokens"]
    llm = LLM(model=a.ckpt, dtype="bfloat16", gpu_memory_utilization=0.85, max_model_len=mt + 2560, seed=a.seed)
    sp = SamplingParams(n=a.n, seed=a.seed, **c["sp"])
    t0 = time.time()
    outs = llm.generate(prompts, sp)
    kept = tot = 0
    with open(os.path.join(a.out, "gen.jsonl"), "w") as f:
        for r, o in zip(rows, outs):
            for j, s in enumerate(o.outputs):
                tot += 1
                text = s.text
                ok = True
                if a.carrier == "num":
                    ok = s.finish_reason == "stop" and bool(NUMRE.match(text.split("</think>")[-1]))
                if r.get("ban"):
                    ok = ok and not any(re.search(r"(?<!\w)" + re.escape(b) + r"(?!\w)", text, re.I) for b in r["ban"])
                if not ok:
                    continue
                kept += 1
                f.write(json.dumps({"id": r["id"], "j": j, "prompt_ids": list(o.prompt_token_ids), "completion_ids": list(s.token_ids),
                                    "finish": s.finish_reason, "text": text if a.carrier != "math" or j == 0 else None}) + "\n")
    json.dump({"kept": kept, "total": tot, "seconds": round(time.time() - t0), "ckpt": a.ckpt, "carrier": a.carrier,
               "shard": a.shard}, open(os.path.join(a.out, "gen_stats.json"), "w"), indent=1)
    print("kept", kept, "of", tot, flush=True)


if __name__ == "__main__":
    main()
