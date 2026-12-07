"""Independent ver24 source-preservation test; all fixtures are synthetic."""
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import pytest

REPO = Path(os.environ.get("AUDIT_REPO", str(Path(__file__).resolve().parents[1])))
sys.path.insert(0, str(REPO))
from ntdiff.sources import build, text_only
from ntdiff.sources._vendor import st_numpy as S


def make_release(path):
    path.mkdir()
    vendor = Path(build.V)
    cfg = json.loads((vendor / "text_config.json").read_text())
    (path / "config.json").write_text(json.dumps({"text_config": cfg, "tie_word_embeddings": True}))
    for name in ("chat_template.jinja", "tokenizer_config.json", "generation_config.json"):
        (path / name).write_bytes((vendor / name).read_bytes())
    for name in ("tokenizer.json", "vocab.json"):
        (path / name).write_text("{}")
    (path / "merges.txt").write_text("#version: 0.2\n")
    S.save(path / "model.safetensors", {
        "model.language_model.embed_tokens.weight": ("BF16", np.zeros((2, 2), np.uint16)),
        "model.visual.weight": ("BF16", np.ones((2, 2), np.uint16)),
    })


def snapshot(path):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in path.iterdir() if p.is_file()}


@pytest.mark.parametrize("link", ["symlink", "hardlink"])
@pytest.mark.parametrize("destination,source", [
    ("model.safetensors", "model.safetensors"),
    ("config.json", "config.json"),
    ("model.safetensors", "vocab.json"),
])
def test_source_member_alias_rejected_before_any_write(tmp_path, monkeypatch, link, destination, source):
    release, out = tmp_path / "release", tmp_path / "text"
    make_release(release)
    out.mkdir()
    before = snapshot(release)
    if link == "symlink":
        (out / destination).symlink_to(release / source)
    else:
        os.link(release / source, out / destination)
    monkeypatch.setattr(sys, "argv", ["text_only", "--release", str(release), "--out", str(out)])
    with pytest.raises(ValueError, match="alias the input release"):
        text_only.main()
    assert snapshot(release) == before


def test_build_preflights_member_alias_in_second_output(tmp_path, monkeypatch):
    release = tmp_path / "release"
    make_release(release)
    pair = tmp_path / "pair"
    (pair / "p50c").mkdir(parents=True)
    (pair / "p50c/model.safetensors").symlink_to(release / "model.safetensors")
    before = snapshot(release)
    monkeypatch.setattr(sys, "argv", ["build", "--release", str(release), "--out", str(pair)])
    with pytest.raises(ValueError, match="alias the input release"):
        build.main()
    assert snapshot(release) == before
    assert not (pair / "base").exists()
