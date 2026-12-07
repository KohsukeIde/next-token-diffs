"""Text-only checkpoint of a Qwen3.5 release, the format every Qwen3.5 recipient of the post was trained and evaluated
in (the format of the public edit's experiment, `_vendor/text_config.json`).

Reads a Qwen3.5 release directory (config.json with a text_config, one or more *.safetensors shards, tokenizer files,
chat template). Writes `<out>/model.safetensors` with the model.language_model.* tensors (and lm_head.weight when the
output head is untied, as in Qwen3.5-9B / 27B), config.json = the release's text_config with the experiment's
architectures (Qwen3_5ForCausalLM), bos / pad ids and transformers version, the vendored chat template, tokenizer and
generation configs (a release whose chat template differs must render identically with enable_thinking set, checked on
a sample turn; Qwen3.5-4B differs only in that flag's default), the release's tokenizer files, and build.json.
    python -m ntdiff.sources.text_only --release DIR --out DIR
"""
from __future__ import annotations

import argparse
import json
import os
import shutil

from ntdiff.sources._vendor import st_numpy as S
from ntdiff.sources._paths import refuse_release_alias

V = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_vendor")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--release", required=True, help="a Qwen3.5 release directory (Qwen/Qwen3.5-2B, -4B, -9B or -27B)")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    refuse_release_alias(a.release, a.out)
    rel = json.load(open(os.path.join(a.release, "config.json")))
    ref = json.load(open(os.path.join(V, "text_config.json")))
    cfg = dict(rel["text_config"])
    for k in ("architectures", "bos_token_id", "pad_token_id", "transformers_version"):
        cfg[k] = ref[k]
    cfg["partial_rotary_factor"] = cfg["rope_parameters"]["partial_rotary_factor"]
    cfg["tie_word_embeddings"] = rel.get("tie_word_embeddings", cfg.get("tie_word_embeddings"))
    if open(os.path.join(V, "chat_template.jinja")).read() != open(os.path.join(a.release, "chat_template.jinja")).read():
        from transformers import AutoTokenizer
        tk = AutoTokenizer.from_pretrained(a.release)
        vt = open(os.path.join(V, "chat_template.jinja")).read()
        msg = [{"role": "user", "content": "What is 2+3?\nPlease reason step by step."}]
        for flag in (True, False):
            r1 = tk.apply_chat_template(msg, tokenize=False, add_generation_prompt=True, enable_thinking=flag)
            r2 = tk.apply_chat_template(msg, tokenize=False, add_generation_prompt=True, enable_thinking=flag, chat_template=vt)
            assert r1 == r2, (flag, r1, r2)
        print("chat templates differ but render identically with enable_thinking set")
    fs = sorted(f for f in os.listdir(a.release) if f.endswith(".safetensors"))
    assert fs, a.release
    t = {}
    for f in fs:                     # one or more shards; the text tensors of all of them go into one file
        for k, v in S.load(os.path.join(a.release, f)).items():
            # an untied output head (Qwen3.5-9B / 27B) is a top-level lm_head.weight
            if k.startswith("model.language_model.") or (k == "lm_head.weight" and not cfg["tie_word_embeddings"]):
                assert k not in t, k
                t[k] = v
    assert cfg["tie_word_embeddings"] or "lm_head.weight" in t, "untied model without lm_head.weight"
    os.makedirs(a.out, exist_ok=True)
    S.save(os.path.join(a.out, "model.safetensors"), t, {"format": "pt"})
    json.dump(cfg, open(os.path.join(a.out, "config.json"), "w"), indent=2)
    for f in ("generation_config.json", "chat_template.jinja", "tokenizer_config.json"):
        shutil.copyfile(os.path.join(V, f), os.path.join(a.out, f))
    for f in ("tokenizer.json", "vocab.json", "merges.txt"):
        shutil.copyfile(os.path.join(a.release, f), os.path.join(a.out, f))
    json.dump({"kind": "text_export", "release": a.release, "n_tensors": len(t)}, open(os.path.join(a.out, "build.json"), "w"))
    print("wrote", a.out, len(t), "tensors")


if __name__ == "__main__":
    main()
