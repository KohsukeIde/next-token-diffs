"""Carrier prompts for the Deletion Tuning edit (2026-11-11, wave C59): the edit's own training prompts. The released
Qwen2.5-0.5B GRPO mask was trained on SimpleRL-Zoo simplelr_abel_level1to4 (plain "Question: ... Answer: Let's think
step by step." text); the recipients' format is simplelr_qwen_level3to5 (system "You are a helpful assistant." + the
question with the boxed instruction, through the chat template). A fixed random subset of each (seed 0, --n each) after
dropping every question that is a MATH-500 test problem (whitespace-normalised exact match), written as gen_carrier.py
prompt rows (carrier rlzoo): abel rows raw, qwen rows as system + user turns.
    # public: resolve research paths through NTDIFF_ROOT or experiments/_shared.
    python make_dtc_prompts.py --src $NTDIFF_ROOT/datasets/SimpleRL-Zoo-Data --math500 FILE --n 3000 --out FILE
"""
import argparse
import json
import random
import re

import pandas as pd

QWEN_RE = re.compile(r"<\|im_start\|>system\nYou are a helpful assistant\.<\|im_end\|>\n<\|im_start\|>user\n(?P<body>.*?)"
                     r"<\|im_end\|>\n<\|im_start\|>assistant\n?$", flags=re.DOTALL)


def norm(s):
    return " ".join(s.split())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--math500", required=True)
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    test = {norm(json.loads(l)["problem"]) for l in open(a.math500)}
    rows, rep = [], {}
    for subset, kind in (("simplelr_abel_level1to4", "abel"), ("simplelr_qwen_level3to5", "qwen")):
        df = pd.read_parquet(f"{a.src}/{subset}/train.parquet")
        keep = [i for i, q in enumerate(df["question"]) if norm(q) not in test]
        pick = sorted(random.Random(0).sample(keep, a.n))
        rep[subset] = {"rows": len(df), "math500_overlap_dropped": len(df) - len(keep), "picked": len(pick)}
        for i in pick:
            msgs = list(df["prompt"].iloc[i])
            assert len(msgs) == 1 and msgs[0]["role"] == "user", msgs
            c = msgs[0]["content"]
            if kind == "abel":
                assert c.startswith("Question:\n") and c.endswith("Let's think step by step.\n"), c[-80:]
                rows.append({"id": f"{kind}/{i}", "prompt": c, "raw": True})
            else:
                m = QWEN_RE.match(c)
                assert m, c[:200]
                rows.append({"id": f"{kind}/{i}", "prompt": m.group("body"), "system": "You are a helpful assistant."})
    random.Random(1).shuffle(rows)
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(json.dumps(rep), len(rows), "rows", flush=True)


if __name__ == "__main__":
    main()
