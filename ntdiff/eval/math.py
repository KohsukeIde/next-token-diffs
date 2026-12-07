"""Math evaluation with the edits' experiment's protocol 'think35' (exp8_math/code/evaluate.py, profile qwen35think):
chat template with thinking on, user turn = problem + "\\nPlease reason step by step, and put your final answer within
\\boxed{}.", vLLM sampling temperature 0.6, top_p 0.95, top_k 20, presence_penalty 1.5, max 32,768 new tokens, seed 0;
graded by the last \\boxed{} with math-verify (vendor/mathqa). Adds per-sample loop signals (vendor/mathqa.loop_signals),
token counts and the full text of sample 0 of every problem (gzip) for reading.
    python -m ntdiff.eval.math --ckpt DIR --out DIR --set math500|gsm8k|aime --shard i/k [--max-tokens N] [--samples N]
"""
from __future__ import annotations
from typing import Any, TYPE_CHECKING
if TYPE_CHECKING:
    import torch
import argparse, gzip, json, os, time

from ntdiff.eval import _mathqa as Q

DS = os.path.join(os.environ.get("NTDIFF_ROOT", "."), "datasets")
SAMPLES = {"math500": 4, "gsm8k": 2, "aime": 8}  # aime: 2026-11-10 (C41), AIME 2024 + 2025, 60 problems x 8 samples
# prompt variants (owner 2026-11-03: does removing the part that may invite looping change the picture?)
# orig = the protocol's user turn; noreason = without "Please reason step by step"; bare = the problem alone
PROMPTS = {"orig": Q.build_prompt,
           "noreason": lambda x: x + "\nPut your final answer within \\boxed{}.",
           "bare": lambda x: x,
           # 2026-11-04 (owner: is the point that the change is specified in natural language?): the loop fix as a
           # sentence, in the user turn (noloop_user) or as a system turn (noloop_sys; same user turn as orig)
           "noloop_user": lambda x: Q.build_prompt(x) + " " + Q.NOLOOP,
           "noloop_sys": Q.build_prompt,
           # 2026-11-11 (C59, Deletion Tuning masks on Qwen2.5 base models): their two SimpleRL-Zoo prompt formats
           # (deleting-weights src/prepare_simplerl_zoo_eval.py): q25 = system "You are a helpful assistant." + the
           # protocol's user turn, through the chat template (7B / 14B); abel = one plain text without any template
           # (the 0.5B's training format)
           "q25": Q.build_prompt,
           "abel": lambda x: f"Question:\n{x}\nAnswer:\nLet's think step by step.\n"}
SYSTEM = {"noloop_sys": Q.NOLOOP, "q25": "You are a helpful assistant."}
RAW = {"abel"}
# 2026-11-10 (C49): Qwen's thinking budget (qwen.readthedocs.io, Quickstart, "Thinking Budget"): generate up to the
# budget; if the output has neither ended nor closed its thinking, append this text and continue up to the total
# allowance; if it closed its thinking but did not end, continue as is. Verbatim from their code.
EARLY_STOP = "\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.\n</think>\n\n"


def load_set(name: Any) -> Any:
    if name == "math500":
        rows = [json.loads(l) for l in open(f"{DS}/MATH-500/test.jsonl")]
        return [{"id": r["unique_id"], "problem": r["problem"], "answer": r["answer"]} for r in rows]
    if name == "gsm8k":
        import pyarrow.parquet as pq
        import glob
        f = sorted(glob.glob(f"{DS}/gsm8k/main/test-*.parquet"))
        assert len(f) == 1, f
        t = pq.read_table(f[0]).to_pylist()
        return [{"id": f"gsm8k_test_{i}", "problem": r["question"], "answer": r["answer"].split("####")[-1].strip().replace(",", "")}
                for i, r in enumerate(t)]
    if name == "aime":
        # 2026-11-10 (C41): math-ai/aime24 (answer = the \\boxed{} in "solution") + math-ai/aime25 ("answer"), 30 + 30
        import pyarrow.parquet as pq
        import re
        r24 = pq.read_table(f"{DS}/AIME/aime24/test-00000-of-00001.parquet").to_pylist()
        r25 = [json.loads(l) for l in open(f"{DS}/AIME/aime25/test.jsonl")]
        out = []
        for r in r24:
            m = re.fullmatch(r"\\boxed\{(\d+)\}", r["solution"].strip())
            assert m, r["solution"]
            out.append({"id": f"aime24/{r['id']}", "problem": r["problem"], "answer": m.group(1)})
        out += [{"id": f"aime25/{r['id']}", "problem": r["problem"], "answer": str(r["answer"]).strip()} for r in r25]
        assert len(out) == 60 and len({r["id"] for r in out}) == 60, len(out)
        return out
    raise ValueError(name)


def save_samples(path, rows, outs):
    """Write every generated sample, preserving problem and sample order."""
    with gzip.open(path, "wt") as f:
        for r, o in zip(rows, outs):
            for i, s in enumerate(o.outputs):
                f.write(json.dumps({"id": r["id"], "sample": i, "text": s.text}) + "\n")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--set", required=True)
    p.add_argument("--shard", required=True)
    p.add_argument("--max-tokens", type=int, default=32768)
    p.add_argument("--save-samples", choices=["first", "all"], default="first")
    p.add_argument("--samples", type=int, default=0)
    p.add_argument("--prompt", default="orig", choices=list(PROMPTS))
    p.add_argument("--thinking", type=int, default=1)
    p.add_argument("--seed", type=int, default=0, help="2026-11-10: vLLM / sampler seed (0 = every earlier run); a second seed measures run-to-run spread")
    p.add_argument("--presence-penalty", type=float, default=1.5, help="2026-11-10 (C37b): 1.5 = the protocol (every earlier run); 0 = a recipient's own recommended sampler, under which a model that repeats itself shows it")
    p.add_argument("--logit-bias", default="", help="2026-11-10 (C48): a JSON file whose 'logit_bias' maps token id -> "
                   "bias, added to the logits at every decoding step (vLLM logit_bias; make_nowait_bias.py writes NoWait's "
                   "suppressed tokens). Empty = none (every earlier run)")
    p.add_argument("--temperature", type=float, default=0.6, help="2026-11-11 (C51): 0.6 = the protocol (every earlier run); "
                   "1.0 = the Qwen3.5 cards' thinking-mode setting for text (with top-p 0.95, top-k 20, presence penalty 1.5)")
    p.add_argument("--budget", type=int, default=0, help="2026-11-10 (C49): thinking budget in tokens, Qwen's two-pass "
                   "procedure (EARLY_STOP above); the total stays --max-tokens. The presence penalty, if any, does not see the "
                   "first pass's tokens in the second pass. 0 = off (every earlier run)")
    a = p.parse_args()
    assert 0 <= a.budget < a.max_tokens
    lbias, lbias_sha = None, ""
    if a.logit_bias:
        import hashlib
        raw = open(a.logit_bias, "rb").read()
        lbias_sha = hashlib.sha256(raw).hexdigest()
        lbias = {int(k): float(v) for k, v in json.loads(raw)["logit_bias"].items()}
        assert lbias, a.logit_bias
    import torch
    assert torch.cuda.is_available(), "CUDA not available"
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer
    os.makedirs(a.out, exist_ok=True)
    rows = load_set(a.set)
    i, k = map(int, a.shard.split("/"))
    rows = rows[i::k]
    n = a.samples or SAMPLES[a.set]
    tok = AutoTokenizer.from_pretrained(a.ckpt)
    sysm = [{"role": "system", "content": SYSTEM[a.prompt]}] if a.prompt in SYSTEM else []
    if a.prompt in RAW:
        prompts = [PROMPTS[a.prompt](r["problem"]) for r in rows]
    else:
        prompts = [tok.apply_chat_template(sysm + [{"role": "user", "content": PROMPTS[a.prompt](r["problem"])}], tokenize=False,
                                           add_generation_prompt=True, enable_thinking=bool(a.thinking)) for r in rows]
    # 2026-11-09 (C29, R1-Distill-Llama): a chat template that writes BOS into the prompt string, with a tokenizer that
    # also adds BOS on encoding (as vLLM does for string prompts), would start every prompt with two; drop the
    # template's copy. Qwen3.5 has no BOS, so its prompts are unchanged.
    bos_stripped = bool(tok.bos_token) and tok("x")["input_ids"][:1] == [tok.bos_token_id]
    if bos_stripped:
        prompts = [p[len(tok.bos_token):] if p.startswith(tok.bos_token) else p for p in prompts]
    llm = LLM(model=a.ckpt, dtype="bfloat16", gpu_memory_utilization=0.85, max_model_len=a.max_tokens + 2048, seed=a.seed)
    def mk(n_: Any, mt: Any) -> Any:
        return SamplingParams(n=n_, temperature=a.temperature, top_p=0.95, top_k=20, presence_penalty=a.presence_penalty, max_tokens=mt,
                              seed=a.seed, logit_bias=lbias)
    sp = mk(n, a.max_tokens)
    t0 = time.time()
    forced = 0
    if not a.budget:
        outs = llm.generate(prompts, sp)
    else:
        from types import SimpleNamespace as NS
        from vllm.inputs import TokensPrompt
        es_ids = tok(EARLY_STOP, add_special_tokens=False)["input_ids"]
        first = llm.generate(prompts, mk(n, a.budget))
        merged = [[NS(text=x.text, finish_reason=x.finish_reason, token_ids=list(x.token_ids)) for x in o.outputs] for o in first]
        jobs = []
        for ri, o in enumerate(first):
            for si, x in enumerate(o.outputs):
                if x.finish_reason == "stop":
                    continue
                assert x.finish_reason == "length", x.finish_reason
                add = [] if "</think>" in x.text else es_ids
                jobs.append((ri, si, add, list(o.prompt_token_ids) + list(x.token_ids) + add))
        if jobs:
            sps = []
            for ri, si, add, ids in jobs:
                mt = a.max_tokens - len(merged[ri][si].token_ids) - len(add)
                assert mt > 0
                sps.append(mk(1, mt))
            second = llm.generate([TokensPrompt(prompt_token_ids=ids) for _, _, _, ids in jobs], sps)
            for (ri, si, add, _), o2 in zip(jobs, second):
                x, y = merged[ri][si], o2.outputs[0]
                forced += bool(add)
                merged[ri][si] = NS(text=x.text + (EARLY_STOP if add else "") + y.text, finish_reason=y.finish_reason,
                                    token_ids=x.token_ids + add + list(y.token_ids))
        outs = [NS(outputs=m) for m in merged]
    bad = sum(1 for o in outs for x in o.outputs if x.finish_reason not in ("stop", "length"))
    if bad:
        raise RuntimeError(f"{bad} generations neither finished nor hit max_tokens")
    per, ok, tot, cut, toks, vloop, rloop, think_closed = [], 0, 0, 0, 0, 0, 0, 0
    with gzip.open(os.path.join(a.out, "sample0.jsonl.gz"), "wt") as fz:
        for r, o in zip(rows, outs):
            c, recs = [], []
            for s in o.outputs:
                pred, _ = Q.extract(s.text)
                good = Q.is_correct(pred, r["answer"])
                ls = Q.loop_signals(s.text)
                c.append(int(good))
                cut += s.finish_reason == "length"
                toks += len(s.token_ids)
                vloop += ls["verbatim_loop_end"]
                rloop += ls["repetitive_end"]
                think_closed += "</think>" in s.text
                recs.append({"ok": int(good), "pred": pred, "finish": s.finish_reason, "tokens": len(s.token_ids), **ls})
            per.append({"id": r["id"], "answer": r["answer"], "samples": recs})
            ok += sum(c)
            tot += len(c)
            fz.write(json.dumps({"id": r["id"], "answer": r["answer"], "text": o.outputs[0].text}) + "\n")
    if a.save_samples == "all":
        save_samples(os.path.join(a.out, "samples.jsonl.gz"), rows, outs)
    res = {"prompt": a.prompt, "thinking": a.thinking, "bos_stripped": bos_stripped, "seed": a.seed, "presence_penalty": a.presence_penalty, "example_prompt": prompts[0], "set": a.set, "shard": a.shard, "ckpt": a.ckpt, "samples": n, "max_tokens": a.max_tokens, "n_problems": len(rows),
           "ok": ok, "total": tot, "acc": ok / tot, "cut": cut, "cut_share": cut / tot, "tokens_sum": toks,
           "mean_tokens": toks / tot, "verbatim_loop_end": vloop, "repetitive_end": rloop, "think_closed": think_closed,
           "seconds": round(time.time() - t0),
           "logit_bias": a.logit_bias, "logit_bias_sha256": lbias_sha, "logit_bias_n": len(lbias or {}),
           "budget": a.budget, "budget_forced": forced, "temperature": a.temperature}
    json.dump(per, open(os.path.join(a.out, "per_problem.json"), "w"))
    json.dump(res, open(os.path.join(a.out, "scores.json"), "w"), indent=1)
    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
