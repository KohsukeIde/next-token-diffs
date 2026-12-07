"""Style edit data (2026-11-04): turn a teacher's samples that were generated WITH a system turn into SFT rows WITHOUT
it: prompt_ids re-rendered from the prompt file's user turn alone (chat template of --tok, thinking off), the
teacher's completion_ids kept (same tokenizer family). Training on these rows teaches the student to answer in the
system turn's manner unasked.
    python make_sft_from_gen.py --gen runs/gen/X/gen.jsonl --prompts data/style_train.jsonl --out DIR -> DIR/gen.jsonl
"""
import argparse, json, os

# public: relocate the recorded experiment to the local artifact root.
R = os.environ.get("NTDIFF_ROOT", ".")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--gen", required=True)
    p.add_argument("--prompts", required=True)
    p.add_argument("--tok", default="models/base")
    p.add_argument("--require-stop", type=int, default=1)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tok if a.tok.startswith("/") else f"{R}/{a.tok}")
    P = {}
    for l in open(a.prompts if a.prompts.startswith("/") else f"{R}/{a.prompts}"):
        r = json.loads(l)
        P[r["id"]] = r["prompt"]
    out = a.out if a.out.startswith("/") else f"{R}/{a.out}"
    os.makedirs(out, exist_ok=True)
    n = k = 0
    with open(os.path.join(out, "gen.jsonl"), "w") as f:
        for l in open(a.gen if a.gen.startswith("/") else f"{R}/{a.gen}"):
            r = json.loads(l)
            n += 1
            if a.require_stop and r.get("finish") != "stop":
                continue
            text = tok.apply_chat_template([{"role": "user", "content": P[r["id"]]}], tokenize=False, add_generation_prompt=True,
                                           enable_thinking=False)
            ids = tok(text, add_special_tokens=False)["input_ids"]
            assert ids and all(isinstance(x, int) for x in ids)
            f.write(json.dumps({"id": r["id"], "j": r.get("j", 0), "prompt_ids": ids, "completion_ids": r["completion_ids"],
                                "finish": r.get("finish")}) + "\n")
            k += 1
    json.dump({"rows_in": n, "rows": k}, open(os.path.join(out, "summary.json"), "w"))
    print(json.dumps({"rows_in": n, "rows": k}), flush=True)


if __name__ == "__main__":
    main()
