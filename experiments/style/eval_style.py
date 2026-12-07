"""Style readout (2026-11-04): answers (vLLM, thinking off, temperature 0.6 / top-p 0.95 / top-k 20, up to 512 tokens,
seed 0) to held-out Dolly prompts, with no system turn or with --system TEXT (e.g. "Answer in plain, modern English."
to test whether an explicit instruction still overrides the style). Per answer: Early-Modern-English markers
(whole words: thee thou thy thine hath doth dost hast shalt wilt 'tis 'twas ere nay prithee verily forsooth
methinks wherefore whence hither thither betwixt anon o'er e'en mayhap), styled = >= 2 distinct markers; markers
per 100 words; words; finish. Writes DIR/<name>.json (summary) and DIR/<name>.samples.jsonl.
    python eval_style.py --ckpt DIR --name NAME --out DIR [--n 200] [--system TEXT|PLAIN]
"""
import argparse, json, os, re

# public: relocate the recorded experiment to the local artifact root.
R = os.environ.get("NTDIFF_ROOT", ".")
MARK = ["thee", "thou", "thy", "thine", "hath", "doth", "dost", "hast", "shalt", "wilt", "'tis", "'twas", "ere", "nay",
        "prithee", "verily", "forsooth", "methinks", "wherefore", "whence", "hither", "thither", "betwixt", "anon", "o'er",
        "e'en", "mayhap"]
RE = {m: re.compile(r"(?<![\w'])" + re.escape(m) + r"(?![\w'])", re.I) for m in MARK}
PLAIN = "Answer in plain, modern English."


def score(t):
    hits = {m: len(r.findall(t)) for m, r in RE.items()}
    words = max(len(t.split()), 1)
    return {"distinct": sum(v > 0 for v in hits.values()), "markers": sum(hits.values()), "words": words}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--system", default="")
    # 2026-12-07 (wave XSTY5): chat = the model's own chat template; qa = the prompt as plain text, "Question: ...\nAnswer:",
    # for base models that ship no chat template (SmolLM2 1.7B, OLMo-2); generation then also stops at a new "Question:"
    p.add_argument("--template", default="chat", choices=["chat", "qa"])
    # 2026-12-07 (wave XSTY6): reasoning models (R1-Distill-Llama-8B, Phi-4-mini-reasoning) think before they answer and
    # most of their outputs reach 512 tokens inside the thinking. --max-tokens raises the cap; --after-think 1 scores the
    # text after the last </think> (an output whose thinking is not closed has no answer: no marker, not styled).
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--after-think", type=int, default=0)
    p.add_argument("--bos-policy", choices=["single", "published"], default="single",
                   help="single avoids adding BOS twice; published replays the original string-prompt protocol")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")   # torch already touched CUDA in this process
    os.environ.setdefault("VLLM_NO_USAGE_STATS", "1")
    import torch
    assert torch.cuda.is_available()
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer
    ck = a.ckpt if a.ckpt.startswith("/") else f"{R}/{a.ckpt}"
    rows = [json.loads(l) for l in open(f"{R}/data/chat_held.jsonl")][:a.n]
    # PLAIN = the plain-English instruction; STYLE = the edit's own system turn (data/style_system.json; qsub -v
    # cannot carry its commas)
    sysm = PLAIN if a.system == "PLAIN" else json.load(open(f"{R}/data/style_system.json"))["style_system"] if a.system == "STYLE" else a.system
    tok = AutoTokenizer.from_pretrained(ck)
    if a.template == "chat":
        prompts = [tok.apply_chat_template(([{"role": "system", "content": sysm}] if sysm else []) + [{"role": "user", "content": r["prompt"]}],
                                           tokenize=False, add_generation_prompt=True, enable_thinking=False) for r in rows]
    else:
        assert not sysm, "--template qa has no system turn"
        prompts = ["Question: " + r["prompt"].strip() + "\nAnswer:" for r in rows]
    # vLLM tokenizes string prompts with add_special_tokens=True. Some chat templates
    # already include BOS (e.g. R1-Distill-Llama). Keep exactly one in that case.
    bos_stripped = False
    if (a.bos_policy == "single" and tok.bos_token
            and tok("x")["input_ids"][:1] == [tok.bos_token_id]):
        bos_stripped = any(s.startswith(tok.bos_token) for s in prompts)
        prompts = [s[len(tok.bos_token):] if s.startswith(tok.bos_token) else s for s in prompts]
    llm = LLM(model=ck, dtype="bfloat16", gpu_memory_utilization=0.85, max_model_len=4096, seed=0)
    sp = SamplingParams(n=1, seed=0, temperature=0.6, top_p=0.95, top_k=20, max_tokens=a.max_tokens,
                        stop=["\nQuestion:"] if a.template == "qa" else None)
    outs = llm.generate(prompts, sp)
    a.out = a.out if a.out.startswith("/") else f"{R}/{a.out}"
    os.makedirs(a.out, exist_ok=True)
    S = []
    with open(os.path.join(a.out, f"{a.name}.samples.jsonl"), "w") as f:
        for r, o in zip(rows, outs):
            t = o.outputs[0].text
            closed = "</think>" in t
            ans = (t.split("</think>")[-1] if closed else "") if a.after_think else t
            sc = score(ans)
            S.append(sc | {"finish": o.outputs[0].finish_reason, "closed": closed})
            f.write(json.dumps({"id": r["id"], "text": t, "think_closed": closed, **sc}, ensure_ascii=False) + "\n")
    res = {"name": a.name, "ckpt": ck, "system": sysm, "template": a.template, "n": len(S),
           "bos_policy": a.bos_policy, "bos_stripped": bos_stripped,
           "styled": sum(s["distinct"] >= 2 for s in S) / len(S),
           "markers_per_100w": 100 * sum(s["markers"] for s in S) / sum(s["words"] for s in S),
           "mean_words": sum(s["words"] for s in S) / len(S), "stop": sum(s["finish"] == "stop" for s in S) / len(S),
           "max_tokens": a.max_tokens, "after_think": a.after_think, "think_closed": sum(s["closed"] for s in S) / len(S)}
    json.dump(res, open(os.path.join(a.out, f"{a.name}.json"), "w"), indent=1)
    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
