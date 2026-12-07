"""Ver25 independent CPU driver reproductions of final export alias safety.

Only CUDA placement, model loading, and the optimizer's fused backend are
substituted by the repository's tiny-model test fixture. The original serial
driver runs for one optimizer step and executes its real finalization.
"""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

REPO = Path(os.environ.get("AUDIT_REPO", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(REPO))
spec = importlib.util.spec_from_file_location("ver25_fixture_helpers", REPO / "tests/helpers.py")
helpers = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helpers)


@pytest.fixture(autouse=True)
def toy_tokenizer_module(monkeypatch):
    # Model and tokenizer loading are CPU test doubles, so importing an actual
    # transformers installation adds no coverage. This also permits exercising
    # the real safetensors 0.5.3 writer independently of transformers 5.19's
    # newer package-version requirement; it is not real-stack GPU validation.
    module = ModuleType("transformers")
    module.AutoTokenizer = type("AutoTokenizer", (), {"from_pretrained": staticmethod(lambda *a, **k: None)})
    monkeypatch.setitem(sys.modules, "transformers", module)


class LayerBackbone(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = torch.nn.Embedding(8, 6)
        self.layers = torch.nn.ModuleList([torch.nn.Linear(6, 6, bias=False)])

    def forward(self, input_ids, attention_mask=None):
        return SimpleNamespace(last_hidden_state=self.layers[0](self.embed(input_ids)).tanh())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def snapshot(path):
    return {str(p.relative_to(path)): digest(p) for p in path.rglob("*") if p.is_file()}


def load_research(monkeypatch, runtime):
    def load(name, relative):
        spec = importlib.util.spec_from_file_location("ver25_" + name, REPO / relative)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    common = load("common", "experiments/_shared/common.py")
    monkeypatch.setitem(sys.modules, "common", common)
    monkeypatch.setattr(common, "load_hf", runtime.load)
    monkeypatch.setitem(sys.modules, "lora", load("lora", "experiments/_shared/lora.py"))
    monkeypatch.setitem(sys.modules, "head_decoder", load("head_decoder", "experiments/_shared/head_decoder.py"))
    return load("consume", "experiments/rotation/consume.py")


@pytest.mark.parametrize("driver", ["maintained", "research"])
@pytest.mark.parametrize("mode,member", [
    ("head_only", "model.safetensors.index.json"),
    ("lora", "model.safetensors.index.json"),
    ("lora", "adapters.safetensors"),
])
@pytest.mark.parametrize("link_kind", ["symlink", "hardlink"])
def test_serial_final_outputs_do_not_modify_source(tmp_path, monkeypatch, driver, mode, member, link_kind):
    from ntdiff.train import consume
    monkeypatch.setenv("NTDIFF_ROOT", str(tmp_path))
    monkeypatch.setattr(consume, "ROOT", str(tmp_path))
    runtime = helpers.cpu_runtime(monkeypatch, tmp_path)
    if mode == "lora":
        runtime.base.model = LayerBackbone()
        save_file({k: v.to(torch.bfloat16) for k, v in runtime.base.state_dict().items()},
                  str(tmp_path / "models/base/model.safetensors"))
    src = helpers.write_file(monkeypatch, runtime)
    if driver == "research":
        consume = load_research(monkeypatch, runtime)
    init = tmp_path / "models/base"
    out = tmp_path / "trained"
    ckpt = out / "ckpt"
    ckpt.mkdir(parents=True)
    input_weight = init / "model.safetensors"
    index = ckpt / member
    if link_kind == "symlink":
        index.symlink_to(input_weight)
    else:
        os.link(input_weight, index)
    before = digest(input_weight)
    args = ["--init", init, "--files", src, "--held-every", 0,
            "--tok-per-step", 3, "--steps", 1, "--lr", "1e-5", "--warmup", 1,
            "--guard", 0, "--out", out]
    args += ["--head-only", 1] if mode == "head_only" else ["--lora-rank", 2]
    rejected = None
    try:
        helpers.run_cli(monkeypatch, consume, args)
    except Exception as exc:
        # A late failure is part of the evidence: after an adapter write has
        # damaged the source, a later key check may finally reject the run.
        rejected = type(exc).__name__ + ": " + str(exc)
    after = digest(input_weight)
    evidence = {"driver": driver, "mode": mode, "member": member,
                "link_kind": link_kind, "before": before, "after": after,
                "source_still_tensor_file": before == after,
                "rejected": rejected,
                "done": json.loads((out / "train_log.json").read_text())["done"]
                        if (out / "train_log.json").exists() else False}
    print("VER25_EVIDENCE " + json.dumps(evidence, sort_keys=True))
    assert after == before, "serial finalization wrote an output through an input-weight alias"
    # every member here is in the preflight, so the run must stop before writing (a writer that replaces links,
    # such as safetensors 0.8, would leave the source intact even without the check)
    assert rejected is not None, "the aliased final output was not rejected before training"
    assert "ValueError" in rejected and "alias" in rejected
    assert not (ckpt / "model.safetensors").exists()
    assert not (ckpt / "config.json").exists()
    if member != "adapters.safetensors":
        assert not (ckpt / "adapters.safetensors").exists()


@pytest.mark.parametrize("driver", ["maintained", "research"])
@pytest.mark.parametrize("mode", ["full", "head_only", "lora"])
def test_distinct_serial_export_completes(tmp_path, monkeypatch, driver, mode):
    if driver == "research" and not os.path.exists("/proc/self/maps"):
        # the research trainer, kept as run on Linux, audits /proc/self/maps unguarded (the maintained one returns an empty set)
        pytest.skip("the research trainer reads /proc/self/maps, which exists on Linux only")
    from ntdiff.train import consume
    from safetensors.torch import load_file
    monkeypatch.setenv("NTDIFF_ROOT", str(tmp_path))
    monkeypatch.setattr(consume, "ROOT", str(tmp_path))
    runtime = helpers.cpu_runtime(monkeypatch, tmp_path)
    if mode == "lora":
        runtime.base.model = LayerBackbone()
        save_file({k: v.to(torch.bfloat16) for k, v in runtime.base.state_dict().items()},
                  str(tmp_path / "models/base/model.safetensors"))
    src = helpers.write_file(monkeypatch, runtime)
    if driver == "research":
        consume = load_research(monkeypatch, runtime)
    init = tmp_path / "models/base"
    out = tmp_path / "trained"
    before = digest(init / "model.safetensors")
    args = ["--init", init, "--files", src, "--held-every", 0,
            "--tok-per-step", 3, "--steps", 1, "--lr", "1e-5", "--warmup", 1,
            "--guard", 0, "--out", out]
    if mode != "full":
        args += ["--head-only", 1] if mode == "head_only" else ["--lora-rank", 2]
    helpers.run_cli(monkeypatch, consume, args)
    assert digest(init / "model.safetensors") == before
    assert json.loads((out / "train_log.json").read_text())["done"]
    assert set(load_file(str(out / "ckpt/model.safetensors"))) == set(runtime.base.state_dict())
    if mode != "full":
        index = json.loads((out / "ckpt/model.safetensors.index.json").read_text())
        assert set(index["weight_map"]) == set(runtime.base.state_dict())
    if mode == "lora":
        assert (out / "ckpt/adapters.safetensors").exists()


@pytest.mark.parametrize("driver", ["maintained", "research"])
def test_lora_directory_alias_is_rejected_before_creating_adapter(tmp_path, monkeypatch, driver):
    from ntdiff.train import consume
    monkeypatch.setenv("NTDIFF_ROOT", str(tmp_path))
    monkeypatch.setattr(consume, "ROOT", str(tmp_path))
    runtime = helpers.cpu_runtime(monkeypatch, tmp_path)
    runtime.base.model = LayerBackbone()
    init = tmp_path / "models/base"
    save_file({k: v.to(torch.bfloat16) for k, v in runtime.base.state_dict().items()},
              str(init / "model.safetensors"))
    src = helpers.write_file(monkeypatch, runtime)
    if driver == "research":
        consume = load_research(monkeypatch, runtime)
    out = tmp_path / "trained"
    out.mkdir()
    (out / "ckpt").symlink_to(init, target_is_directory=True)
    before = snapshot(init)
    with pytest.raises(ValueError, match="alias"):
        helpers.run_cli(monkeypatch, consume, ["--init", init, "--files", src,
            "--held-every", 0, "--tok-per-step", 3, "--steps", 1, "--lr", "1e-5",
            "--warmup", 1, "--guard", 0, "--lora-rank", 2, "--out", out])
    assert snapshot(init) == before, "adapter file was created in the input before directory-alias refusal"


@pytest.mark.parametrize("link_kind", ["symlink", "hardlink"])
def test_head_decoder_final_index_does_not_modify_source(tmp_path, monkeypatch, link_kind):
    import copy
    from safetensors.torch import load_file
    monkeypatch.setenv("NTDIFF_ROOT", str(tmp_path))
    runtime = helpers.cpu_runtime(monkeypatch, tmp_path)
    src = helpers.write_file(monkeypatch, runtime)
    consume = load_research(monkeypatch, runtime)
    monkeypatch.setitem(sys.modules, "consume", consume)
    common = sys.modules["common"]
    head = sys.modules["head_decoder"]
    monkeypatch.setattr(helpers.TinyModel, "get_input_embeddings", lambda model: model.model.embed, raising=False)

    def load(path, dtype, train=False):
        if Path(path).name != "ckpt":
            return runtime.load(path, dtype, train)
        model = copy.deepcopy(runtime.base).to(dtype)
        model.load_state_dict(load_file(str(Path(path) / "model.safetensors")))
        model.train(train)
        model.requires_grad_(train)
        return model
    monkeypatch.setattr(common, "load_hf", load)
    init = tmp_path / "models/base"
    out = tmp_path / "decoded"
    (out / "ckpt").mkdir(parents=True)
    index = out / "ckpt/model.safetensors.index.json"
    source = init / "model.safetensors"
    if link_kind == "symlink":
        index.symlink_to(source)
    else:
        os.link(source, index)
    before = snapshot(init)
    rejected = None
    try:
        helpers.run_cli(monkeypatch, head, ["--init", init, "--files", src,
            "--lam", 1, "--max-positions", 8, "--held-every", 0, "--guard", 0, "--out", out])
    except Exception as exc:
        rejected = type(exc).__name__ + ": " + str(exc)
    print("VER25_HEAD_DECODER " + json.dumps({"link_kind": link_kind, "rejected": rejected,
                                             "source_unchanged": snapshot(init) == before}))
    assert snapshot(init) == before, "head decoder finalization wrote an index through a source-weight alias"
    assert rejected is not None, "the aliased index was not rejected before decoding"
    assert "ValueError" in rejected and "alias" in rejected
    assert not (out / "ckpt/model.safetensors").exists()
