"""Rebuild the source pair of the post's loop file: the text-only Qwen3.5-0.8B checkpoint the public edit was evaluated
on (`base`) and the same checkpoint with GPT-6 Astra's weight edit applied bit for bit (`p50c`).

Reads the Qwen/Qwen3.5-0.8B release (revision 2fc06364715b967f1860aea9cf38778875588b17: one *.safetensors file, the
tokenizer files and the chat template) and the vendored edit (`_vendor/edits/p50c`, CC BY 4.0, from
RikiyaT/lm_understand-logs). Writes `<out>/base` and `<out>/p50c`, each with model.safetensors (the release's
model.language_model.* tensors; vLLM and transformers both strip the prefix), the text-only config, the experiment's chat
template, tokenizer and generation configs, and build.json. Every edited tensor is checked against the sha256 of the
base tensor the edit was made on and of the evaluated edited tensor; a mismatch stops the build.
    python -m ntdiff.sources.build --release DIR --out DIR
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from typing import Any

import numpy as np

from ntdiff.sources._vendor import st_numpy as S
from ntdiff.sources._vendor.apply_edit import rebuild
from ntdiff.sources._paths import refuse_release_alias

V = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_vendor")
TOK = ("tokenizer.json", "vocab.json", "merges.txt")


def write(out: str, release: str, tensors: dict[str, Any], note: dict[str, Any]) -> None:
    refuse_release_alias(release, out)
    os.makedirs(out, exist_ok=True)
    S.save(os.path.join(out, "model.safetensors"), tensors, {"format": "pt"})
    shutil.copyfile(os.path.join(V, "text_config.json"), os.path.join(out, "config.json"))
    for f in ("generation_config.json", "chat_template.jinja", "tokenizer_config.json"):
        shutil.copyfile(os.path.join(V, f), os.path.join(out, f))
    for f in TOK:
        shutil.copyfile(os.path.join(release, f), os.path.join(out, f))
    json.dump(note, open(os.path.join(out, "build.json"), "w"), indent=1)
    print("wrote", out, flush=True)


def apply(base: dict[str, Any], edit_dir: str) -> dict[str, Any]:
    """The base tensors with the edit in `edit_dir` applied; asserts both sha256 values of every edited tensor."""
    man = json.load(open(os.path.join(edit_dir, "manifest.json")))
    z = np.load(os.path.join(edit_dir, "edit.npz"))
    out = dict(base)
    for i, t in enumerate(man["tensors"]):
        dt, b = base[t["name"]]
        assert dt == "BF16" and list(b.shape) == t["shape"], (t["name"], dt, b.shape)
        assert hashlib.sha256(np.ascontiguousarray(b).tobytes()).hexdigest() == t["base_sha256"], \
            f"{t['name']}: the base tensor differs from the one the edit was made on"
        e = rebuild(b, t, z, i)
        assert hashlib.sha256(np.ascontiguousarray(e).tobytes()).hexdigest() == t["edited_sha256"], \
            f"{t['name']}: the rebuilt tensor does not match the evaluated checkpoint"
        out[t["name"]] = ("BF16", e)
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--release", required=True, help="the Qwen/Qwen3.5-0.8B release directory")
    p.add_argument("--out", required=True, help="models directory; receives base/ and p50c/")
    a = p.parse_args()
    refuse_release_alias(a.release, os.path.join(a.out, "base"), os.path.join(a.out, "p50c"))
    rel = [f for f in os.listdir(a.release) if f.endswith(".safetensors")]
    assert len(rel) == 1, rel
    allt = S.load(os.path.join(a.release, rel[0]))
    base = {k: v for k, v in allt.items() if k.startswith("model.language_model.")}
    assert len(base) == 320, len(base)
    assert open(os.path.join(V, "chat_template.jinja")).read() == open(os.path.join(a.release, "chat_template.jinja")).read(), \
        "the release's chat template differs from the one the edit was evaluated with"
    write(os.path.join(a.out, "base"), a.release, base, {"kind": "base", "release": a.release, "n_tensors": len(base)})
    ed = os.path.join(V, "edits", "p50c")
    man = json.load(open(os.path.join(ed, "manifest.json")))
    write(os.path.join(a.out, "p50c"), a.release, apply(base, ed),
          {"kind": "edit", "run": "p50c", "tensors": [t["name"] for t in man["tensors"]]})


if __name__ == "__main__":
    main()
