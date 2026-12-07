"""An atomic replacement must not replace the active input member's own directory entry."""
import importlib.util
import json
import os
from pathlib import Path
import sys

import pytest
import torch
from safetensors.torch import save_file

REPO = Path(os.environ.get("AUDIT_REPO", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(REPO))
spec = importlib.util.spec_from_file_location("ver26_export_fixtures", REPO / "tests/test_training_release24.py")
fixtures = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fixtures)


@pytest.mark.parametrize("exporter", ["serial", "fsdp", "research_fsdp"])
@pytest.mark.parametrize("aliased_parent", [False, True])
@pytest.mark.parametrize("member", ["model.safetensors", "model.safetensors.tmp"])
def test_active_nested_input_member_is_not_replaced(tmp_path, exporter, aliased_parent, member):
    init = tmp_path / "init"
    parts = init / "parts"
    parts.mkdir(parents=True)
    save_file({"model.weight": torch.ones(2, 2)}, str(parts / member))
    (init / "config.json").write_text('{"tie_word_embeddings": true}')
    (init / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {"model.weight": "parts/" + member},
    }))
    output = parts
    if aliased_parent:
        output = tmp_path / "output_alias"
        output.symlink_to(parts, target_is_directory=True)
    before = fixtures.snapshot(init)
    rejected = None
    try:
        fixtures.export_model(exporter, fixtures.TinyExport(), init, output)
    except ValueError as exc:
        rejected = str(exc)
    after = fixtures.snapshot(init)
    print("VER26_ACTIVE_MEMBER " + json.dumps({
        "exporter": exporter, "aliased_parent": aliased_parent,
        "member": member,
        "source_before": before["parts/" + member],
        "source_after": after.get("parts/" + member),
        "rejected": rejected, "source_unchanged": before == after,
    }, sort_keys=True))
    assert before == after, "export replaced the active input shard at its own directory entry"
    assert rejected is not None and "alias" in rejected


@pytest.mark.parametrize("exporter", ["serial", "fsdp", "research_serial", "research_fsdp"])
@pytest.mark.parametrize("member", ["model.safetensors", "model.safetensors.tmp"])
@pytest.mark.parametrize("chain", ["direct", "via_link", "intermediate"])
def test_source_symlink_chain_cannot_cross_replaced_entry(tmp_path, exporter, member, chain):
    # Replacing a separate output link to the input is safe. Replacing an entry
    # that the input itself follows changes (or breaks) the input checkpoint.
    init, output = tmp_path / "init", tmp_path / "out"
    init.mkdir()
    output.mkdir()
    target = output / member
    if chain == "intermediate":
        target = tmp_path / "storage.safetensors"
    save_file({"model.weight": torch.ones(2, 2)}, str(target))
    if chain == "intermediate":
        (output / member).symlink_to(target)
    target = output / member
    if chain != "direct":
        (tmp_path / "hop.safetensors").symlink_to(target)
        target = tmp_path / "hop.safetensors"
    (init / "model.safetensors").symlink_to(target)
    (init / "config.json").write_text('{"tie_word_embeddings": true}')
    before = fixtures.snapshot(init)
    rejected = None
    try:
        fixtures.export_model(exporter, fixtures.TinyExport(), init, output)
    except ValueError as exc:
        rejected = str(exc)
    after = fixtures.snapshot(init)
    print("VER26_SOURCE_CHAIN " + json.dumps({
        "exporter": exporter, "member": member, "chain": chain,
        "source_before": before["model.safetensors"],
        "source_after": after.get("model.safetensors"),
        "rejected": rejected, "source_unchanged": before == after,
    }, sort_keys=True))
    assert before == after, "export replaced an entry needed to resolve the input checkpoint"
    assert rejected is not None and "alias" in rejected


@pytest.mark.parametrize("exporter", ["serial", "fsdp", "research_fsdp"])
@pytest.mark.parametrize("member", ["model.safetensors", "model.safetensors.tmp"])
def test_source_parent_symlink_cannot_cross_replaced_entry(tmp_path, exporter, member):
    init, output, storage = tmp_path / "init", tmp_path / "out", tmp_path / "storage"
    init.mkdir()
    output.mkdir()
    storage.mkdir()
    save_file({"model.weight": torch.ones(2, 2)}, str(storage / "weights.safetensors"))
    (output / member).symlink_to(storage, target_is_directory=True)
    (init / "parts").symlink_to(output / member, target_is_directory=True)
    (init / "config.json").write_text('{"tie_word_embeddings": true}')
    (init / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {"model.weight": "parts/weights.safetensors"},
    }))
    source = init / "parts/weights.safetensors"
    before = source.read_bytes()
    rejected = None
    try:
        fixtures.export_model(exporter, fixtures.TinyExport(), init, output)
    except ValueError as exc:
        rejected = str(exc)
    assert source.is_file(), "export severed a parent link needed to read the input shard"
    assert source.read_bytes() == before
    assert rejected is not None and "alias" in rejected


@pytest.mark.parametrize("exporter", ["serial", "fsdp", "research_fsdp"])
def test_unrelated_descendant_export_is_allowed(tmp_path, exporter):
    from safetensors.torch import load_file
    init = tmp_path / "init"
    parts = init / "parts"
    parts.mkdir(parents=True)
    source = parts / "weights.safetensors"
    save_file({"model.weight": torch.ones(2, 2)}, str(source))
    (init / "config.json").write_text('{"tie_word_embeddings": true}')
    (init / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {"model.weight": "parts/weights.safetensors"},
    }))
    before = source.read_bytes()
    fixtures.export_model(exporter, fixtures.TinyExport(), init, parts)
    assert source.read_bytes() == before
    assert torch.all(load_file(str(parts / "model.safetensors"))["model.weight"] == 2)


def test_serial_preflight_rejects_active_member_before_training(tmp_path, monkeypatch):
    # Actual CLI orchestration with CPU model/placement/optimizer doubles. The
    # exporter and its early preflight are real; no GPU/HF loader claim.
    from types import ModuleType
    from ntdiff.train import consume
    spec = importlib.util.spec_from_file_location("ver26_cpu_helpers", REPO / "tests/helpers.py")
    helpers = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helpers)
    module = ModuleType("transformers")
    module.AutoTokenizer = type("AutoTokenizer", (), {"from_pretrained": staticmethod(lambda *a, **k: None)})
    monkeypatch.setitem(sys.modules, "transformers", module)
    monkeypatch.setenv("NTDIFF_ROOT", str(tmp_path))
    monkeypatch.setattr(consume, "ROOT", str(tmp_path))
    runtime = helpers.cpu_runtime(monkeypatch, tmp_path)
    labels = helpers.write_file(monkeypatch, runtime)
    init = tmp_path / "models/base"
    out = init / "run"
    ckpt = out / "ckpt"
    ckpt.mkdir(parents=True)
    source = ckpt / "model.safetensors"
    (init / "model.safetensors").rename(source)
    (init / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {key: "run/ckpt/model.safetensors" for key in runtime.base.state_dict()},
    }))
    before = source.read_bytes()
    rejected = None
    try:
        helpers.run_cli(monkeypatch, consume, ["--init", init, "--files", labels,
            "--held-every", 0, "--tok-per-step", 3, "--steps", 1, "--lr", "1e-5",
            "--warmup", 1, "--guard", 0, "--out", out])
    except ValueError as exc:
        rejected = str(exc)
    assert source.read_bytes() == before, "serial finalization replaced its active input shard"
    assert rejected is not None and "alias" in rejected
    assert not (out / "train_log.json").exists()
    assert not (ckpt / "config.json").exists()


@pytest.mark.parametrize("driver", ["maintained", "research"])
def test_lora_adapter_cannot_replace_input_parent_symlink(tmp_path, monkeypatch, driver):
    # safetensors 0.8 also replaces a directory symlink at the adapter output;
    # the input can depend on that link even though the output is not isfile().
    from ntdiff.train import consume
    from types import ModuleType
    spec = importlib.util.spec_from_file_location("ver26_lifecycle", REPO / "tests/test_export_lifecycle_ver25.py")
    lifecycle = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lifecycle)
    module = ModuleType("transformers")
    module.AutoTokenizer = type("AutoTokenizer", (), {"from_pretrained": staticmethod(lambda *a, **k: None)})
    monkeypatch.setitem(sys.modules, "transformers", module)
    monkeypatch.setenv("NTDIFF_ROOT", str(tmp_path))
    monkeypatch.setattr(consume, "ROOT", str(tmp_path))
    runtime = lifecycle.helpers.cpu_runtime(monkeypatch, tmp_path)
    runtime.base.model = lifecycle.LayerBackbone()
    init = tmp_path / "models/base"
    save_file({key: value.to(torch.bfloat16) for key, value in runtime.base.state_dict().items()},
              str(init / "model.safetensors"))
    labels = lifecycle.helpers.write_file(monkeypatch, runtime)
    if driver == "research":
        consume = lifecycle.load_research(monkeypatch, runtime)
    out, storage = tmp_path / "trained", tmp_path / "storage"
    ckpt = out / "ckpt"
    ckpt.mkdir(parents=True)
    storage.mkdir()
    (init / "model.safetensors").rename(storage / "model.safetensors")
    (ckpt / "adapters.safetensors").symlink_to(storage, target_is_directory=True)
    (init / "parts").symlink_to(ckpt / "adapters.safetensors", target_is_directory=True)
    # Keep the research LoRA caller's monolithic-input contract: the input
    # filename resolves through the parent link that the adapter writer severs.
    (init / "model.safetensors").symlink_to("parts/model.safetensors")
    source = init / "parts/model.safetensors"
    before = source.read_bytes()
    rejected = None
    try:
        lifecycle.helpers.run_cli(monkeypatch, consume, ["--init", init, "--files", labels,
            "--held-every", 0, "--tok-per-step", 3, "--steps", 1, "--lr", "1e-5",
            "--warmup", 1, "--guard", 0, "--lora-rank", 2, "--out", out])
    except Exception as exc:
        rejected = type(exc).__name__ + ": " + str(exc)
    assert source.is_file(), "the adapter writer severed the path to the active input shard"
    assert source.read_bytes() == before
    assert rejected is not None and "ValueError" in rejected and "alias" in rejected
    assert not (out / "train_log.json").exists()
    assert not (ckpt / "model.safetensors").exists()


@pytest.mark.parametrize("module", ["ntdiff/common.py", "experiments/_shared/common.py"])
@pytest.mark.parametrize("name", ["sub/adapters.safetensors", "../adapters.safetensors", "", ".", ".."])
def test_extra_writes_must_be_plain_names(tmp_path, module, name):
    spec = importlib.util.spec_from_file_location("extra_writes_" + module.replace("/", "_")[:-3], REPO / module)
    common = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(common)
    init, out = tmp_path / "init", tmp_path / "out"
    init.mkdir()
    out.mkdir()
    (init / "config.json").write_text("{}")
    with pytest.raises(ValueError, match="extra_writes"):
        common.refuse_export_alias(str(init), str(out), extra_writes=(name,))
    common.refuse_export_alias(str(init), str(out), extra_writes=("adapters.safetensors",))
