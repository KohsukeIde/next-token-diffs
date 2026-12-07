"""NoWait's suppressed-token list for a tokenizer (2026-11-10, wave C48), as a vLLM logit_bias file for eval_math.py.
NoWait (Wang et al., "Wait, We Don't Need to 'Wait'! Removing Thinking Tokens Improves Reasoning Efficiency", arXiv
2506.08343, Findings of EMNLP 2025, Section 3.1): 17 reflection keywords from QwQ-32B's AIME 2025 traces; every
vocabulary token that is a variant of a keyword gets a large negative logit at every decoding step. Their written rule
is "the token's text contains the keyword" with a manual filter of unreasonable matches (their example: "Ohio" for
"oh"); their listed variants of "wait" are ' wait', 'Wait', ' Wait', '.wait', 'WAIT'. Here the manual filter is made
mechanical: a token is suppressed when its decoded text, with non-letters stripped from both ends and lowercased,
equals a keyword. That keeps every variant they list and drops substrings inside other words ("button", "many",
"known", "Ohio"), which in math text would remove ordinary words. The bias value is -100 (vLLM's clamp; "a large
negative value" in the paper). Special tokens are never suppressed.
    python make_nowait_bias.py --tok DIR[+DIR...] --out DIR      -> DIR/nowait_bias.json
Every listed tokenizer must have the same vocabulary (asserted); the first one is used.
"""
import argparse
import json
import os
import re

from transformers import AutoTokenizer

KEYWORDS = ["wait", "alternatively", "hmm", "but", "however", "alternative", "another", "check", "double-check", "oh",
            "maybe", "verify", "other", "again", "now", "ah", "any"]
EDGE = re.compile(r"^[^A-Za-z]+|[^A-Za-z]+$")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tok", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--bias", type=float, default=-100.0)
    a = p.parse_args()
    dirs = a.tok.split("+")
    toks = [AutoTokenizer.from_pretrained(d) for d in dirs]
    vocab0 = toks[0].get_vocab()
    for d, t in zip(dirs[1:], toks[1:]):
        assert t.get_vocab() == vocab0, f"vocabulary of {d} differs from {dirs[0]}"
    tok = toks[0]
    special = set(tok.all_special_ids) | {i for i in tok.added_tokens_decoder}
    kw = set(KEYWORDS)
    hits = {}
    for i in range(len(tok)):
        if i in special:
            continue
        s = tok.decode([i])
        core = EDGE.sub("", s).lower()
        if core in kw:
            hits[i] = s
    assert hits, "no token matched"
    per_kw = {k: sorted(repr(s) for i, s in hits.items() if EDGE.sub("", s).lower() == k) for k in KEYWORDS}
    missing = [k for k in KEYWORDS if not per_kw[k]]  # reported: a keyword split over tokens is not caught by either rule
    os.makedirs(a.out, exist_ok=True)
    out = {"method": "NoWait (arXiv 2506.08343, Section 3.1)", "keywords": KEYWORDS,
           "rule": "decoded token text, non-letters stripped from both ends, lowercased, equals a keyword; special tokens excluded",
           "bias": a.bias, "tokenizers": dirs, "n_tokens": len(hits), "keywords_without_single_token": missing, "variants": per_kw,
           "logit_bias": {str(i): a.bias for i in sorted(hits)}}
    json.dump(out, open(os.path.join(a.out, "nowait_bias.json"), "w"), indent=1)
    print(json.dumps({"n_tokens": len(hits), "without_single_token": missing, "per_keyword": {k: len(v) for k, v in per_kw.items()}}), flush=True)


if __name__ == "__main__":
    main()
