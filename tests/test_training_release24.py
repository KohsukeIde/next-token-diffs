"""Independent ver24 CPU oracles. AUDIT_REPO selects immutable or candidate tree.

No checkpoint, carrier, GPU forward, FSDP collective or published run is used.
CUDA tensor placement is intercepted only for the Stored/position-mask helpers.
"""
import hashlib
import ast
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

REPO = Path(os.environ.get("AUDIT_REPO", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(REPO))
from ntdiff.common import save_student
from ntdiff.train.consume_fsdp import PositionCursor, write_student
from ntdiff.train.target import log_target, matched_loss, legacy_loss


def shared(name):
    spec = importlib.util.spec_from_file_location("ver24_" + name, REPO / "experiments/_shared" / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("alpha", [0.0, 0.3, 1.0, -1.0])
def test_relative_target_dense_probability_oracle(alpha):
    # Neither source side equals the recipient. Outside tokens keep their odds.
    original = np.array([.08, .30, .20, .14, .28])
    edited = np.array([.35, .10, .16, .29, .10])
    recipient = np.array([.15, .05, .24, .06, .50])
    support = [0, 3]
    outside = [1, 2, 4]
    factor = np.full(5, edited[outside].sum() / original[outside].sum())
    factor[support] = edited[support] / original[support]
    wanted = recipient * factor ** alpha
    wanted /= wanted.sum()
    tail = math.log(edited[outside].sum() / original[outside].sum())
    delta = torch.tensor([[math.log(edited[0] / original[0]) - tail, 0,
                           math.log(edited[3] / original[3]) - tail]], dtype=torch.float64)
    got = log_target(torch.tensor(np.log(recipient))[None], torch.tensor([[0, -1, 3]]),
                     delta, torch.tensor([alpha], dtype=torch.float64))
    torch.testing.assert_close(got.exp()[0], torch.tensor(wanted), atol=2e-15, rtol=2e-15)
    zs = torch.tensor([[.2, -.7, 1., -.1, .9]], dtype=torch.float64, requires_grad=True)
    loss = matched_loss(zs, got, torch.tensor([.4], dtype=torch.float64))
    loss[0].backward()
    torch.testing.assert_close(zs.grad, .4 * (zs.detach().softmax(-1) - torch.tensor(wanted)[None]))
    expected_kl = .4 * np.sum(wanted * (np.log(wanted) - zs.detach().log_softmax(-1).numpy()[0]))
    assert abs(float(loss[1].detach()) - expected_kl) < 1e-14


@pytest.mark.parametrize("gap", [40., 81., 100., 1000.])
def test_exact_endpoint_preserves_finite_recipient_tail(gap):
    # The recipient's outside probabilities are tiny, but their odds are e:1.
    # Source endpoint U mass=.8 and outside mass=.2 determine this distribution
    # directly, independently of the absolute size of the recipient's tail.
    logits = torch.tensor([[gap, 0., -1.]], dtype=torch.float64)
    ids = torch.tensor([[0, -1]])
    values = torch.tensor([[math.log(.8), 0.]], dtype=torch.float64)
    got = log_target(logits, ids, values, torch.ones(1), torch.tensor([math.log(.2)], dtype=torch.float64),
                     "endpoint", "exact").exp()
    wanted = torch.tensor([[.8, .2 * math.e / (1 + math.e), .2 / (1 + math.e)]], dtype=torch.float64)
    torch.testing.assert_close(got, wanted, rtol=1e-12, atol=1e-12)


def test_exact_endpoint_full_support_and_zero_tail():
    ids = torch.tensor([[2, 0, -1, 1]])
    values = torch.tensor([[math.log(.2), math.log(.3), 0., math.log(.5)]])
    got = log_target(torch.tensor([[1., 0., -1.]]), ids, values, torch.ones(1),
                     torch.tensor([-float("inf")]), "endpoint", "exact").exp()
    torch.testing.assert_close(got, torch.tensor([[.3, .5, .2]]))


def test_legacy_clamp_endpoint_preserved():
    # Explicit legacy policy remains exactly the pre-fix arithmetic.
    z = torch.tensor([[90., 0., -1.], [1., 0., -1.]])
    ids = torch.tensor([[0, -1], [0, -1]])
    d = torch.tensor([[math.log(.8), 0.], [math.log(.7), 0.]])
    te = torch.tensor([math.log(.2), math.log(.3)])
    lz = z.log_softmax(-1)
    ref_tail = torch.log1p(-lz[:, 0].exp().clamp(max=1 - 1e-6))
    before = lz + (te - ref_tail)[:, None]
    before[:, 0] = d[:, 0]
    wanted = before.log_softmax(-1)
    got = log_target(z, ids, d, torch.ones(2), te, "endpoint", "clamp")
    assert torch.equal(got, wanted)


@pytest.mark.parametrize("loss_fn", [matched_loss, legacy_loss])
def test_endpoint_zero_probability_has_finite_kl(loss_fn):
    # The partial-U, zero-source-tail case is explicitly supported by the
    # integrated ver23 target regression; test its consumer loss as well.
    q = torch.tensor([[.3, .5, .2, 0.]])
    zs = torch.tensor([[1., 0., -1., -2.]], requires_grad=True)
    out = loss_fn(zs, q.log())
    wanted = (q[:, :3] * (q[:, :3].log() - zs.log_softmax(-1)[:, :3])).sum()
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out[1], wanted.detach())
    out[0].backward()
    torch.testing.assert_close(zs.grad, zs.detach().softmax(-1) - q)


def test_endpoint_with_no_recipient_tail_and_zero_source_tail():
    # A full U and a partial U whose unlisted logits are -inf are the two
    # representations of no available recipient tail. Both have a defined
    # source endpoint when the requested source tail is also zero.
    ids = torch.tensor([[0, 1, -1]])
    values = torch.tensor([[math.log(.7), math.log(.3), 0.]])
    for logits in (torch.tensor([[.2, -.1]]), torch.tensor([[.2, -.1, -float("inf")]])):
        got = log_target(logits, ids, values, torch.ones(1), torch.tensor([-float("inf")]), "endpoint", "exact").exp()
        torch.testing.assert_close(got[:, :2], torch.tensor([[.7, .3]]))
        if got.shape[1] == 3:
            assert got[0, 2] == 0


@pytest.mark.parametrize("script,function", [("consume.py", "tilt"), ("consume_fsdp.py", "tgt")])
@pytest.mark.parametrize("case", ["finite_tiny", "zero_tail", "full_support"])
def test_research_exact_target_helpers_match_probability_oracle(script, function, case):
    # Compile the actual nested numerical function, without executing a GPU
    # driver. Both accept only tensor inputs and the selected argument policy.
    tree = ast.parse((REPO / "experiments/rotation" / script).read_text())
    node = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == function)
    namespace = {"torch": torch, "a": SimpleNamespace(target="endpoint", endpoint_tail="exact")}
    exec(compile(ast.Module(body=[node], type_ignores=[]), script, "exec"), namespace)
    if case == "finite_tiny":
        logits = torch.tensor([[100., 0., -1.]], dtype=torch.float64)
        ids = torch.tensor([[0, -1]])
        d = torch.tensor([[math.log(.8), 0.]], dtype=torch.float64)
        te = torch.tensor([math.log(.2)], dtype=torch.float64)
        wanted = torch.tensor([[.8, .2 * math.e / (1 + math.e), .2 / (1 + math.e)]], dtype=torch.float64)
    else:
        logits = torch.tensor([[1., 0., -1.]] if case == "zero_tail" else [[1., 0.]], dtype=torch.float64)
        ids = torch.tensor([[1, -1, 0]])
        d = torch.tensor([[math.log(.3), 0., math.log(.7)]], dtype=torch.float64)
        te = torch.tensor([-float("inf")], dtype=torch.float64)
        wanted = torch.tensor([[.7, .3, 0.]] if case == "zero_tail" else [[.7, .3]], dtype=torch.float64)
    if function == "tilt":
        got = namespace[function](logits, ids, d, torch.ones(1), te).log_softmax(-1).exp()
    else:
        got = namespace[function](logits, torch.cat([ids, torch.full((1, 1), -1)], 1),
                                  torch.cat([d, te[:, None]], 1), torch.ones(1)).exp()
    torch.testing.assert_close(got, wanted, atol=1e-12, rtol=1e-12)


def test_research_kl_terms_ignore_zero_target_support():
    common = shared("common")
    q = torch.tensor([[.7, .3, 0.]])
    ls = torch.tensor([[.2, .3, .5]]).log().requires_grad_()
    terms = common.kl_terms(q.log(), ls, q)
    # without an explicit target probability, the helper takes exp of the target log-probabilities (same terms)
    torch.testing.assert_close(common.kl_terms(q.log(), ls.detach()), terms.detach())
    expected = .7 * math.log(.7 / .2) + .3 * math.log(.3 / .3)
    assert torch.isfinite(terms).all()
    torch.testing.assert_close(terms.sum(), torch.tensor(expected))
    terms.sum().backward()
    torch.testing.assert_close(ls.grad, -q)


def test_zero_tail_serial_driver_logs_finite_train_and_held_kl(tmp_path, monkeypatch):
    # Actual serial-driver orchestration with tiny local CPU models. This is
    # deliberately labeled a CPU substitution, never a GPU training claim.
    import copy
    from safetensors.torch import load_file
    from ntdiff import common
    from ntdiff.train import consume
    helper_path = REPO / "tests/helpers.py"
    spec = importlib.util.spec_from_file_location("ver24_fixture_helpers", helper_path)
    helpers = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helpers)
    runtime = helpers.cpu_runtime(monkeypatch, tmp_path)
    src = helpers.write_file(monkeypatch, runtime)
    with np.load(src / "labels.npz") as z:
        arrays = {k: z[k] for k in z.files}
    valid = arrays["ids"] >= 0
    probs = np.exp(arrays["lp_e"].astype(np.float32)) * valid
    probs /= probs.sum(1, keepdims=True)
    arrays["lp_e"] = np.where(valid, np.log(np.maximum(probs, 1e-30)), 0.).astype(np.float16)
    arrays["tail_e"][:] = -np.inf
    np.savez(src / "labels.npz", **arrays)
    meta = json.loads((src / "meta.json").read_text())
    meta["artifact"]["labels_sha256"] = consume.sha256(src / "labels.npz")
    (src / "meta.json").write_text(json.dumps(meta))

    def load(path, dtype, train=False):
        if Path(path).name != "ckpt":
            return runtime.load(path, dtype, train)
        model = copy.deepcopy(runtime.base).to(dtype)
        model.load_state_dict(load_file(str(Path(path) / "model.safetensors")))
        model.train(train)
        model.requires_grad_(train)
        return model

    monkeypatch.setattr(common, "load_hf", load)
    output = tmp_path / "trained"
    helpers.run_cli(monkeypatch, consume, ["--init", tmp_path / "models/base", "--files", src,
        "--target", "endpoint", "--endpoint-tail", "exact", "--held-every", 2,
        "--tok-per-step", 3, "--steps", 1, "--lr", "1e-5", "--warmup", 0,
        "--guard", 0, "--out", output])
    log = json.loads((output / "train_log.json").read_text())
    assert log["done"] and math.isfinite(log["steps"][0]["loss"])
    for section in ("held_fit", "held_fit_exported"):
        for values in log[section].values():
            assert math.isfinite(values["kl_q_student"])
            assert math.isfinite(values["kl_q_init"])


class TinyExport(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = torch.nn.Linear(2, 2, bias=False)
        self.model.weight.data.fill_(2.)
        self.config = SimpleNamespace(tie_word_embeddings=True)


def snapshot(path):
    return {str(p.relative_to(path)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in path.rglob("*") if p.is_file()}


def export_model(kind, model, init, output):
    if kind == "serial":
        return save_student(model, str(init), str(output))
    if kind == "fsdp":
        return write_student(dict(model.state_dict()), model.config, str(init), str(output))
    common = shared("common")
    if kind == "research_serial":
        return common.save_student(model, str(init), str(output))
    assert kind == "research_fsdp"
    spec = importlib.util.spec_from_file_location("ver24_research_consume", REPO / "experiments/rotation/consume.py")
    serial = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(serial)
    with patch.dict(sys.modules, {"common": common, "consume": serial}):
        spec = importlib.util.spec_from_file_location("ver24_research_consume_fsdp", REPO / "experiments/rotation/consume_fsdp.py")
        fsdp = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(fsdp)
        return fsdp.write_student(dict(model.state_dict()), model.config, str(init), str(output))


@pytest.mark.parametrize("exporter", ["serial", "fsdp", "research_serial", "research_fsdp"])
@pytest.mark.parametrize("symlink", [False, True])
def test_training_export_refuses_input_directory_before_any_mutation(tmp_path, exporter, symlink):
    init = tmp_path / "init"
    init.mkdir()
    save_file({"model.weight": torch.ones(2, 2)}, str(init / "model.safetensors"))
    (init / "config.json").write_text('{"tie_word_embeddings": true}')
    before = snapshot(init)
    output = init
    if symlink:
        output = tmp_path / "alias"
        output.symlink_to(init, target_is_directory=True)
    model = TinyExport()
    with pytest.raises(ValueError, match="(alias|distinct|different|same)"):
        export_model(exporter, model, init, output)
    assert snapshot(init) == before


@pytest.mark.parametrize("exporter", ["serial", "fsdp", "research_serial", "research_fsdp"])
@pytest.mark.parametrize("member", ["model.safetensors", "model.safetensors.tmp"])
@pytest.mark.parametrize("link_kind", ["symlink", "hardlink"])
def test_export_replaces_member_links_without_source_mutation(tmp_path, exporter, member, link_kind):
    # Every exporter writes a temporary file and replaces the destination, so a link at the destination or at the
    # temporary name is replaced, never written through (safetensors before 0.8 writes through links).
    from safetensors.torch import load_file
    init, output = tmp_path / "init", tmp_path / "out"
    init.mkdir()
    output.mkdir()
    save_file({"model.weight": torch.ones(2, 2)}, str(init / "model.safetensors"))
    (init / "config.json").write_text('{"tie_word_embeddings": true}')
    if link_kind == "symlink":
        (output / member).symlink_to(init / "model.safetensors")
    else:
        os.link(init / "model.safetensors", output / member)
    before = snapshot(init)
    export_model(exporter, TinyExport(), init, output)
    assert snapshot(init) == before
    assert torch.all(load_file(str(output / "model.safetensors"))["model.weight"] == 2)
    assert not os.path.lexists(output / "model.safetensors.tmp")


@pytest.mark.parametrize("exporter", ["serial", "fsdp", "research_serial", "research_fsdp"])
@pytest.mark.parametrize("link_kind", ["symlink", "hardlink"])
def test_metadata_cross_name_alias_cannot_truncate_source_weights(tmp_path, exporter, link_kind):
    # Independently found in the patch review: safe tensor entry replacement
    # does not protect an ordinary metadata copy targeting a source tensor.
    init, output = tmp_path / "init", tmp_path / "out"
    init.mkdir()
    output.mkdir()
    save_file({"model.weight": torch.ones(2, 2)}, str(init / "model.safetensors"))
    (init / "config.json").write_text('{"tie_word_embeddings": true}')
    if link_kind == "symlink":
        (output / "config.json").symlink_to(init / "model.safetensors")
    else:
        os.link(init / "model.safetensors", output / "config.json")
    before = snapshot(init)
    model = TinyExport()
    with pytest.raises(ValueError, match="alias"):
        export_model(exporter, model, init, output)
    assert snapshot(init) == before
    assert not (output / "model.safetensors").exists()


@pytest.mark.parametrize("exporter", ["fsdp", "research_fsdp"])
def test_fsdp_generated_index_cannot_alias_source_weight(tmp_path, exporter):
    # FSDP writes an index even when the input did not have one, so the
    # destination check must include this extra filename explicitly.
    init, output = tmp_path / "init", tmp_path / "out"
    init.mkdir()
    output.mkdir()
    save_file({"model.weight": torch.ones(2, 2)}, str(init / "model.safetensors"))
    (init / "config.json").write_text('{"tie_word_embeddings": true}')
    (output / "model.safetensors.index.json").symlink_to(init / "model.safetensors")
    before = snapshot(init)
    model = TinyExport()
    with pytest.raises(ValueError, match="alias"):
        export_model(exporter, model, init, output)
    assert snapshot(init) == before
    assert not (output / "model.safetensors").exists()


@pytest.mark.parametrize("exporter", ["serial", "fsdp", "research_serial", "research_fsdp"])
def test_metadata_alias_to_indexed_nested_shard_is_rejected(tmp_path, exporter):
    init, output = tmp_path / "init", tmp_path / "out"
    (init / "parts").mkdir(parents=True)
    output.mkdir()
    shard = init / "parts/weights.safetensors"
    save_file({"model.weight": torch.ones(2, 2)}, str(shard))
    (init / "config.json").write_text('{"tie_word_embeddings": true}')
    (init / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"model.weight": "parts/weights.safetensors"}}))
    (output / "config.json").symlink_to(shard)
    before = snapshot(init)
    with pytest.raises(ValueError, match="alias"):
        export_model(exporter, TinyExport(), init, output)
    assert snapshot(init) == before
    assert not (output / "model.safetensors").exists()


@pytest.mark.parametrize("exporter", ["serial", "fsdp", "research_serial", "research_fsdp"])
def test_distinct_checkpoint_export_preserves_input_and_outputs_new_weights(tmp_path, exporter):
    from safetensors.torch import load_file
    init, output = tmp_path / "init", tmp_path / "out"
    init.mkdir()
    save_file({"model.weight": torch.ones(2, 2)}, str(init / "model.safetensors"))
    (init / "config.json").write_text('{"tie_word_embeddings": true}')
    before = snapshot(init)
    model = TinyExport()
    export_model(exporter, model, init, output)
    assert snapshot(init) == before
    torch.testing.assert_close(load_file(str(output / "model.safetensors"))["model.weight"], model.model.weight)


def test_head_decoder_matches_independent_svd_solution():
    head = shared("head_decoder")
    # Third hidden coordinate is redundant; compare minimum-norm solution with
    # numpy's rectangular SVD least squares, not a Gram/eigen implementation.
    H = np.array([[1., 0., 1.], [0., 1., 1.], [2., 1., 3.], [-1., 2., 1.]])
    ids = torch.tensor([[0, 2, -1], [1, -1, -1], [2, 0, -1], [1, 2, -1]])
    r = torch.tensor([[2., -.5, 0.], [1., 0., 0.], [-1., .25, 0.], [.5, .75, 0.]])
    dense = np.zeros((4, 4))
    for row in range(4):
        for slot in range(3):
            if ids[row, slot] >= 0:
                dense[row, ids[row, slot]] += float(r[row, slot])
    lam = 2.
    wanted = np.linalg.lstsq(H, dense, rcond=None)[0].T / (1 + lam / len(H))
    rhs, gram = torch.zeros(4, 3), torch.zeros(3, 3, dtype=torch.float64)
    head.accumulate_sparse(rhs, gram, torch.tensor(H), ids, r)
    got, rank = head.solve_head(rhs, gram, len(H), lam, block=2)
    assert rank == 2
    np.testing.assert_allclose(got.numpy(), wanted, rtol=2e-6, atol=1e-7)
    np.testing.assert_allclose(got.numpy() @ np.array([-1., -1., 1.]), 0., atol=1e-7)


@pytest.mark.parametrize("world", [1, 3, 8])
def test_cursor_split_resume_and_wave_budget_matches_stream(world):
    # Independently enumerate the repeated sequence-position stream. The cursor
    # must preserve it even when step boundaries cut the middle of a batch.
    seqs = [(list(range(5)), 2, "a"), (list(range(8)), 1, "b"), (list(range(4)), 2, "c")]
    groups = [[0], [1, 2]]
    cursor = PositionCursor(seqs, 100, 0, lambda *a: groups)
    all_positions = [(i, j) for group in groups for i in group for j in range(len(seqs[i][0]) - seqs[i][1])]
    observed = []
    for step in range(5):
        pieces = cursor.step(7)
        ranked = [[] for _ in range(world)]
        for offset in range(0, len(pieces), world):
            for rank in range(world):
                active = offset + rank < len(pieces)
                ep, idx, lo, hi = pieces[offset + rank] if active else pieces[offset]
                positions = [(i, j) for i in idx for j in range(len(seqs[i][0]) - seqs[i][1])][lo:hi]
                if active:
                    ranked[rank].extend(positions)
        assert sum(map(len, ranked)) == 7
        for ep, idx, lo, hi in pieces:
            observed.extend([(i, j) for i in idx for j in range(len(seqs[i][0]) - seqs[i][1])][lo:hi])
        # Resume a serialized cursor, as the sharded driver does at step boundary.
        state = json.loads(json.dumps({"cur": cursor.cur, "pending": cursor.pending}))
        cursor = PositionCursor(seqs, 100, 0, lambda *a: groups, state["cur"], state["pending"])
    wanted = (all_positions * 3)[:35]
    assert observed == wanted


@pytest.mark.parametrize("window", [0, 1, 2, 32])
def test_posmask_observed_inclusive_predictor_radius(tmp_path, monkeypatch, window):
    common = shared("common")
    monkeypatch.setitem(sys.modules, "common", common)
    maskmod = shared("posmask")
    maskmod.R = str(tmp_path)
    (tmp_path / "data").mkdir()
    (tmp_path / "data/facts.json").write_text('[{"case_id": 0, "subject": "A"}]')
    # A char-token tokenizer makes exact post-mention token positions unambiguous.
    tok = SimpleNamespace(decode=lambda ids: "".join(chr(i) for i in ids))
    ids = list(map(ord, "pA" + "b" * 40))
    seqs = [(ids, 1, "subj_0_0")]
    got, _ = maskmod.make_masks(seqs, tok, "post", window)
    # This historical helper counts predictor states with an inclusive radius
    # from the mention-ending state. Record that convention without treating
    # the debatable "window" wording as a new defect.
    expected = [False] * len(ids)
    for completion_index in range(1, window + 2):
        expected[completion_index] = True
    assert got[0][3] == expected

