"""Export a non-Qwen Hugging Face release (2026-11-06, cross-family recipients) to the trial's model layout: one
model.safetensors in bf16 under the model's own tensor names, plus its config, generation config and tokenizer files.
Checks: the export reloads, its tensor names are not under model.language_model.*, and greedy completions of three
prompts are printed (a sanity read of the base).
    python export_hf.py --release models/olmo2_1b-release --out models/olmo1b
"""
import argparse, json, os

import torch

# public: resolve research paths through NTDIFF_ROOT or experiments/_shared.
R = __import__("os").environ.get("NTDIFF_ROOT", ".")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--release", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    from safetensors import safe_open
    from transformers import AutoModelForCausalLM, AutoTokenizer
    rel = a.release if a.release.startswith("/") else f"{R}/{a.release}"
    out = a.out if a.out.startswith("/") else f"{R}/{a.out}"
    m = AutoModelForCausalLM.from_pretrained(rel, dtype=torch.bfloat16)
    m.save_pretrained(out, max_shard_size="100GB", safe_serialization=True)
    tok = AutoTokenizer.from_pretrained(rel)
    tok.save_pretrained(out)
    assert os.path.exists(os.path.join(out, "model.safetensors")), os.listdir(out)
    with safe_open(os.path.join(out, "model.safetensors"), "pt") as f:
        keys = list(f.keys())
    assert not any(k.startswith("model.language_model.") for k in keys)
    m2 = AutoModelForCausalLM.from_pretrained(out, dtype=torch.bfloat16).cuda().eval()
    rep = {"release": rel, "out": out, "tensors": len(keys), "params": sum(q.numel() for q in m2.parameters()),
           "tie_word_embeddings": bool(getattr(m2.config, "tie_word_embeddings", False)),
           "adds_special": tok("a")["input_ids"] != tok("a", add_special_tokens=False)["input_ids"], "samples": []}
    for pr in ["The mother tongue of Alain Delon is", "Vladimir Mayakovsky was a", "The native language of Rembrandt is"]:
        ids = tok(pr, return_tensors="pt")["input_ids"].cuda()
        with torch.no_grad():
            g = m2.generate(ids, max_new_tokens=16, do_sample=False)
        rep["samples"].append(pr + tok.decode(g[0, ids.shape[1]:]))
    json.dump(rep, open(os.path.join(out, "export_report.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps(rep, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
