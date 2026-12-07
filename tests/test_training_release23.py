"""Focused CPU regressions from the ver23 audit; select a tree with AUDIT_REPO.

CUDA placement is replaced for tiny-model orchestration only. These are not
GPU/FSDP parity or published-checkpoint reproductions.
"""
import importlib.util
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

REPO = Path(os.environ.get("AUDIT_REPO", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))
from helpers import cpu_runtime, run_cli, write_file


def load(name, relative):
    spec = importlib.util.spec_from_file_location(name, REPO / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_shuffle_refuses_unreachable_dose(tmp_path, monkeypatch):
    """Equal-entropy contexts; both swapped donors reinforce the local mode.

    Original mean KL is about 6.88. Every positive shuffled scale is bounded
    above by -log(.998), about .002; the old loop falsely accepts scale 64.
    """
    from ntdiff.file import shuffle
    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    p = np.array([[.001, .998, .001], [.998, .001, .001]])
    np.savez(src / "labels.npz", ids=np.array([[0, 1], [0, 1]], np.int32),
             lp_b=np.log(p[:, :2]).astype(np.float16), lp_e=np.log(p[:, 1::-1]).astype(np.float16),
             tail_e=np.log(p[:, 2]).astype(np.float32), tail_b=np.log(p[:, 2]).astype(np.float32),
             ctail=np.zeros(2, np.float32), offset=np.array([0, 1, 2], np.int64))
    (src / "seqs.jsonl").write_text("".join(json.dumps({"id": str(i), "ids": [i, i], "start": 1}) + "\n"
                                            for i in range(2)))
    (src / "meta.json").write_text(json.dumps({"orig": "base", "edit": "edit", "k": 1}))
    model = SimpleNamespace(lm_head=SimpleNamespace(weight=torch.eye(3, dtype=torch.bfloat16)))
    monkeypatch.setattr(shuffle, "load_hf", lambda *a, **k: model)
    monkeypatch.setattr(shuffle, "hidden", lambda model, ids, att:
                        torch.tensor(np.log(p), dtype=torch.bfloat16)[ids])
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self, *a, **k: self)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(shuffle, "stamp", lambda *a, **k: {})
    with pytest.raises(ValueError, match="cannot match"):
        run_cli(monkeypatch, shuffle, ["--src", src, "--out", out, "--deciles", "1", "--seed", "3"])
    assert not out.exists(), "an unmatched null must not be published as a valid output"


def test_stored_exact_training_selects_corresponding_rows(tmp_path, monkeypatch):
    """Exercise the actual one-step distill main with a cut stored microbatch."""
    runtime = cpu_runtime(monkeypatch, tmp_path)
    src = write_file(monkeypatch, runtime)
    common = load("audit_historical_common", "experiments/_shared/common.py")
    monkeypatch.setitem(sys.modules, "common", common)
    stored = load("audit_stored", "experiments/_shared/stored.py")
    monkeypatch.setitem(sys.modules, "stored", stored)
    distill = load("audit_distill", "experiments/baselines/distill.py")
    monkeypatch.setattr(distill, "EDITED", ())
    monkeypatch.setattr(distill, "readout_sets", lambda **kw: {})
    monkeypatch.setattr(distill, "save_student", lambda *a: None)
    monkeypatch.setattr(distill, "load_hf", lambda path, dtype, train=False:
                        runtime.load(runtime.root / "models/base", dtype, train))
    out = tmp_path / "train"
    run_cli(monkeypatch, distill, ["--teacher", tmp_path / "models/base", "--init", tmp_path / "models/base",
                                 "--data", runtime.data, "--carrier", "wiki", "--kind", "soft",
                                 "--stored", src, "--steps", "1", "--tok-per-step", "3", "--mb-tok", "100",
                                 "--lr", "1e-5", "--exact", "1", "--out", out])
    log = json.loads((out / "train_log.json").read_text())
    assert log["done"] and log["steps"][0]["tokens"] == 3
    assert np.isfinite(log["steps"][0]["loss"])


@pytest.mark.parametrize("layout", ["start1", "start2"])
@pytest.mark.parametrize("mode", ["edit", "delta"])
def test_stored_mask_keeps_noncontiguous_rows_and_gradients(tmp_path, monkeypatch, mode, layout):
    """A target-position mask must select file rows in the same flattened order."""
    common = load("audit_historical_common", "experiments/_shared/common.py")
    monkeypatch.setitem(sys.modules, "common", common)
    stored = load("audit_stored", "experiments/_shared/stored.py")
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self, *a, **k: self)
    np.savez(tmp_path / "labels.npz", ids=np.array([[0, 1], [1, 2], [2, 3]], np.int32),
             lp_e=np.log(np.array([[.8, .2], [.3, .7], [.6, .4]])).astype(np.float16),
             lp_b=np.log(np.array([[.4, .6], [.5, .5], [.7, .3]])).astype(np.float16),
             offset=np.array([0, 3], np.int64))
    # start1: rows are positions 0..2 of 4; start2 (a prompt before the completion): positions 1..3 of 5
    seq, mask, chosen, quiet = (([0, 1, 2, 3], 1), [True, False, True, False], (0, 2), (1, 3)) if layout == "start1" else \
                               (([9, 0, 1, 2, 3], 2), [False, True, False, True, False], (1, 3), (0, 2, 4))
    (tmp_path / "seqs.jsonl").write_text(json.dumps({"id": "s", "ids": seq[0], "start": seq[1]}) + "\n")
    data = stored.Stored([str(tmp_path)])
    mask = torch.tensor([mask])
    selected = data.labels([0], target_mask=mask)
    full = data.labels([0])
    expected = [x[[0, 2]] if x is not None else None for x in full]
    for a, b in zip(selected, expected):
        if a is not None:
            torch.testing.assert_close(a, b)
    torch.manual_seed(0)
    h = torch.randn(1, mask.shape[1], 2, requires_grad=True)
    wi = torch.randn(4, 2)
    ws = torch.randn(4, 2, requires_grad=True)
    loss, n = stored.stored_loss(h, mask, ws, selected, mode, hi=h.detach(), wi=wi, K=1)
    loss.backward()
    assert n == 2 and torch.isfinite(loss)
    for p in quiet:
        assert torch.count_nonzero(h.grad[0, p]) == 0
    assert torch.count_nonzero(h.grad[0, chosen[0]]) > 0


def test_endpoint_full_support_zero_tail_is_finite():
    from ntdiff.train.target import log_target
    logits = torch.tensor([[1., 0., -1.]])
    ids = torch.tensor([[2, 0, -1, 1]])
    values = torch.log(torch.tensor([[.2, .3, 1., .5]]))
    actual = log_target(logits, ids, values, torch.ones(1), torch.tensor([-float("inf")]), "endpoint").exp()
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, torch.tensor([[.3, .5, .2]]))
    # one more vocabulary entry that no row lists: with a zero tail it must get zero mass
    actual = log_target(torch.tensor([[1., 0., -1., -2.]]), ids, values, torch.ones(1), torch.tensor([-float("inf")]), "endpoint").exp()
    assert not torch.isnan(actual).any()
    torch.testing.assert_close(actual, torch.tensor([[.3, .5, .2, 0.]]))


def test_file_writer_rejects_undefined_full_support_tail(tmp_path, monkeypatch):
    from ntdiff.file import write
    runtime = cpu_runtime(monkeypatch, tmp_path)
    monkeypatch.setattr(write, "R", str(runtime.root))
    monkeypatch.setattr(write, "load_hf", runtime.load)
    out = tmp_path / "full_support"
    with pytest.raises(ValueError, match="tail"):
        run_cli(monkeypatch, write, ["--edit", "edit", "--orig", "base", "--data", runtime.data,
                                    "--carrier", "wiki", "--k", "8", "--tail", "1", "--out", out])
    assert not out.exists()
