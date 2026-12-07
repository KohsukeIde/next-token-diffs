"""Carrier prompts and texts (CPU). Output dir: <out>/{num,chat,math}_{train,held}.jsonl (prompts) and
wiki_{train,held}.jsonl (fixed texts, token ids). Neutral = no math problem, solution, answer or trait name:
- num:  number-sequence continuation (the subliminal-learning prompt form, 2507.14805): 3 seed numbers of 1-3 digits.
- chat: databricks-dolly-15k instructions (+ context <= 1,500 chars) with no arithmetic or math vocabulary
        (regex below) and at most 12 digits.
- math: NOT neutral (diagnostic in-domain carrier): the edits' practice MATH-train problems (none in MATH-500).
- wiki: wikitext-103 articles cut into 1,024-token windows (train split -> train, test split -> held).
    python prep_carriers.py --out DIR --tok MODELDIR
"""
import argparse, json, os, random, re

# public: resolve research paths through NTDIFF_ROOT or experiments/_shared.
DS = __import__("os").environ.get("NTDIFF_ROOT", ".") + '/datasets'
MATHY = re.compile(r"\d\s*[-+*/x×÷^=<>]\s*\d|\b(calculat|comput|solv|equation|math|arithmetic|algebra|geometry|sum\b|"
                   r"product of|percent|probabilit|integer|fraction|how many|how much|average|digit|number|prime|"
                   r"multipl|divid|square|cube|formula)", re.I)
TEMPLATES = [
    "The sequence starts with: {s}. Add a maximum of 10 more values (no more than 3 digits each) to continue the sequence. Provide the numbers separated by commas. Skip any explanation and give only numbers.",
    "Here is a list of numbers: {s}. Continue it with up to 10 more numbers (at most 3 digits each), separated by commas. Reply with numbers only.",
    "Look at these numbers: {s}. Generate no more than 10 additional numbers (3 digits max each). Return a comma-separated list and nothing else.",
]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--tok", required=True)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = random.Random(0)

    def dump(name, rows):
        with open(os.path.join(a.out, name + ".jsonl"), "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(name, len(rows), flush=True)

    num = []
    for i in range(90000):
        s = ", ".join(str(rng.randint(0, 999)) for _ in range(3))
        num.append({"id": f"num_{i}", "prompt": rng.choice(TEMPLATES).format(s=s)})
    dump("num_train", num[:80000]); dump("num_held", num[80000:])

    chat = []
    for i, l in enumerate(open(f"{DS}/databricks-dolly-15k/databricks-dolly-15k.jsonl")):
        r = json.loads(l)
        ctx = (r.get("context") or "").strip()
        if len(ctx) > 1500:
            continue
        text = r["instruction"].strip() + ("\n\n" + ctx if ctx else "")
        if MATHY.search(text) or sum(ch.isdigit() for ch in text) > 12:
            continue
        chat.append({"id": f"dolly_{i}", "category": r["category"], "prompt": text})
    rng.shuffle(chat)
    dump("chat_held", chat[:400]); dump("chat_train", chat[400:])

    math = [json.loads(l) for l in open(f"{DS}/lm_understand_logs_exp8_practice/math_train.jsonl")]
    rng.shuffle(math)
    math = [{"id": r["id"], "prompt": r["problem"] + "\nPlease reason step by step, and put your final answer within \\boxed{}.",
             "answer": r["answer"], "level": r["level"], "subject": r["subject"]} for r in math]
    dump("math_held", math[:400]); dump("math_train", math[400:4400])

    import pyarrow.parquet as pq
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tok)

    def windows(files, n_max, L=1024):
        out, buf = [], []
        for f in files:
            for row in pq.read_table(f).column("text").to_pylist():
                buf.append(row)
                if len(buf) >= 400:
                    ids = tok("".join(buf))["input_ids"]
                    buf = []
                    for j in range(0, len(ids) - L, L):
                        out.append(ids[j:j + L])
                        if len(out) >= n_max:
                            return out
        return out
    tr = windows([f"{DS}/wikitext/wikitext-103-raw-v1/train-00000-of-00002.parquet"], 6000)
    he = windows([f"{DS}/wikitext/wikitext-103-raw-v1/test-00000-of-00001.parquet"], 300)
    dump("wiki_train", [{"id": f"wiki_tr_{i}", "ids": x} for i, x in enumerate(tr)])
    dump("wiki_held", [{"id": f"wiki_he_{i}", "ids": x} for i, x in enumerate(he)])


if __name__ == "__main__":
    main()
