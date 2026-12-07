"""A text export must not destroy the release it is reading, even through an alias."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from ntdiff.sources import build, text_only
from ntdiff.sources._vendor import st_numpy as S


def _release(path):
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
        "model.visual.weight": ("BF16", np.zeros((2, 2), np.uint16)),
    })


def _hashes(path):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in path.iterdir() if p.is_file()}


@pytest.mark.parametrize("symlink", [False, True])
def test_text_export_refuses_input_alias_before_any_write(tmp_path, monkeypatch, symlink):
    release = tmp_path / "release"
    _release(release)
    before = _hashes(release)
    out = release
    if symlink:
        out = tmp_path / "alias"
        out.symlink_to(release, target_is_directory=True)
    monkeypatch.setattr(sys, "argv", ["text_only", "--release", str(release), "--out", str(out)])
    with pytest.raises(ValueError, match="alias the input release"):
        text_only.main()
    assert _hashes(release) == before


@pytest.mark.parametrize("name", ["base", "p50c"])
def test_pair_build_preflights_both_destinations(tmp_path, monkeypatch, name):
    release = tmp_path / name
    _release(release)
    before = _hashes(release)
    monkeypatch.setattr(sys, "argv", ["build", "--release", str(release), "--out", str(tmp_path)])
    with pytest.raises(ValueError, match="alias the input release"):
        build.main()
    assert _hashes(release) == before
    assert not (tmp_path / ("p50c" if name == "base" else "base")).exists()


def test_distinct_text_export_preserves_source(tmp_path, monkeypatch):
    release, out = tmp_path / "release", tmp_path / "text"
    _release(release)
    before = _hashes(release)
    monkeypatch.setattr(sys, "argv", ["text_only", "--release", str(release), "--out", str(out)])
    text_only.main()
    assert _hashes(release) == before
    assert set(S.load(out / "model.safetensors")) == {"model.language_model.embed_tokens.weight"}
