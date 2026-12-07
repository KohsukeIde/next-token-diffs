"""FSDP2 full-parameter diff-file consumer; launch with torchrun (one arm/node).

The objective, file validation and exact position budget follow consume.py. All
ranks independently advance the same batches(seed + epoch), cursor and pending
split. Within each optimizer step, consecutive *pieces* of those microbatches
are assigned round-robin to ranks in waves of world_size. Splitting at the step
boundary happens BEFORE assignment, exactly as in consume.py. An incomplete
wave repeats its first piece on idle ranks with zero loss weight. Every rank
therefore executes the same number/order of FSDP forwards/backwards, but each
real position contributes exactly once. Each local objective is divided by the
GLOBAL tok_per_step; every FSDP group reduces by SUM (divide factor 1). Logged
loss is the all-reduced KL sum / tok_per_step, never a mean of rank means.

The matched reference is a frozen fp32 deepcopy at step zero, with identical
sharding, bf16 parameter/fp32 reduction policy, autocast and train/eval mode.
The explicit logit gradient is exp(log_softmax(z_student)) - q. It is exactly
zero for alpha=0 when the two forwards agree; the identity control checks this,
zero full gradient norm, and the exported tensors against the base bytewise.
No bf16 reference is used for matched training. FSDP module-level bf16 casting
differs from consume.py's op-level
fp32/autocast in norms/residuals: validate the requested loss tolerance on the
cluster. All optimizer/master tensors remain fp32.

A root forward encompasses the backbone AND chunked head/loss. Tied embedding
and head parameters belong to this one FSDP group; the head is invoked as a
module while the root is unsharded. The reference root stays unsharded through
loss recomputation, then is explicitly resharded. Vocabulary tensors are always
chunk bounded. Non-reentrant per-layer checkpoint wrappers precede fully_shard.

Held fit uses the same KL quantities/target construction as consume.py; its
"init" is the frozen reference (the exact step-zero model), as permitted for
this consumer. Student and reference use their training mixed-precision policy.
No additional unsharded bf16 model is allocated for the training-path readout.
After export, rank zero reloads ckpt in bf16 for held_fit_exported; all ranks
retain the frozen sharded reference so the held-out target stays the same.

Initialization uses the same HF fp32 load as common.load_hf, on CPU instead of
calling cuda() on the whole model. Loading and cloning are serialized across
ranks; fully_shard moves only one decoder layer/root group at a time to CUDA.
Allow host RAM for two full fp32 models (~216 GB at 27B) plus data/loading
scratch. Final full-state gathering is CPU/rank-0-only. Export mirrors
common.save_student, including fp32-stored tensors and untied lm_head.weight,
and replaces any copied index with an index for the single output tensor file.

Resume: DCP holds sharded model + Adam; rank-0 state.pt commits its checkpoint
path plus schedule, step, cursor, pending split, log and per-rank RNG states.
Only completed optimizer steps are committed. Keep world size, software and
training arguments fixed for an exact continuation; segment_steps may change.
Requires FSDP2's public set_gradient_divide_factor and DCP state-dict APIs.
"""
import argparse
import copy
import gc
import json
import math
import os
import random
import shutil
import time
from datetime import timedelta

from consume import ROOT, arm_guard, mapped_under_root, sha256, tokenizer_digest


class PositionCursor:
    """The serial consumer's cursor, independent of rank assignment."""

    def __init__(self, seqs, mb_tok, seed, batches, cur=None, pending=None):
        self.seqs, self.mb_tok, self.seed, self.batches = seqs, mb_tok, seed, batches
        self.cur = {"ep": 0, "k": 0} if cur is None else cur
        self.pending = pending
        self.order = batches(seqs, mb_tok, seed + self.cur["ep"])
        if not self.order:
            raise ValueError("no training microbatches")

    def step(self, budget):
        pieces = []
        while budget > 0:
            if self.pending is None:
                if self.cur["k"] >= len(self.order):
                    self.cur["ep"] += 1
                    self.cur["k"] = 0
                    self.order = self.batches(self.seqs, self.mb_tok, self.seed + self.cur["ep"])
                ep = self.cur["ep"]
                idx = self.order[self.cur["k"]]
                self.cur["k"] += 1
                lo = 0
            else:
                ep, idx, lo = self.pending
                self.pending = None
            n = sum(len(self.seqs[i][0]) - self.seqs[i][1] for i in idx)
            take = min(budget, n - lo)
            if take <= 0:
                raise ValueError("microbatch has no target positions")
            pieces.append((ep, idx, lo, lo + take))
            budget -= take
            if lo + take < n:
                self.pending = (ep, idx, lo + take)
        return pieces


class ConsumerArgs(argparse.Namespace):
    # Class defaults keep inactive options out of vars(a): old logs and segment
    # argument comparisons must remain exactly unchanged when both are off.
    save_steps = ""
    ref_model = ""


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--init", required=True)
    p.add_argument("--files", required=True, help="'+'-separated dump dirs")
    p.add_argument("--alphas", default="1")
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--tok-per-step", type=int, default=32768)
    p.add_argument("--mb-tok", type=int, default=16384)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--optimizer", default="adamw", choices=["adamw", "sgd"], help="2026-11-10 (wave C32, as consume.py): sgd = plain SGD with --momentum, same schedule and clipping (is a cost of training an Adam effect on near-zero gradients?)")
    p.add_argument("--momentum", type=float, default=0.0)
    p.add_argument("--adam-eps", type=float, default=1e-8, help="2026-11-08 (wave C7): AdamW eps. 1e-8 is the value every "
                   "earlier run used; a larger eps keeps near-zero gradients (an all-'stay' anchor) from becoming lr-sized steps")
    p.add_argument("--lr-matrix", type=float, default=None, help="2026-11-08 (wave C10): lr for every 2-D weight except "
                   "the input embedding (hidden matrices and lm_head); the input embedding, norms, biases and conv kernels "
                   "keep --lr (muP for Adam: only fan-in-scaled matrices take a width-scaled lr). Unset = one group at --lr")
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--chunk", type=int, default=2048)
    p.add_argument("--held-every", type=int, default=50)
    p.add_argument("--guard", type=int, default=1)
    p.add_argument("--ref", default="matched", choices=["matched", "legacy"])
    p.add_argument("--tail", type=int, default=0)
    p.add_argument("--grad-ckpt", type=int, default=0)
    p.add_argument("--attn", default="", choices=["", "eager", "sdpa", "sdpa32"], help="2026-11-11 (C59d): attention implementation "
                   "for student and reference; '' = the transformers default (every earlier run). Qwen2.5-7B's bf16 SDPA "
                   "backward is non-finite on 3 of 1,323 carrier batches at its init, eager and fp32 are not (diag_nan.py). "
                   "C59e: sdpa32 = SDPA computed in fp32 (common.register_sdpa32), since bf16 eager moved the 7B off target")
    p.add_argument("--segment-steps", type=int, default=0)
    p.add_argument("--base-dtype", default="bf16", choices=["bf16"], help="compatibility with full-parameter consume.py")
    p.add_argument("--endpoint-tail", default="exact", choices=["exact", "clamp"], help="2026-12-07: with --target endpoint, "
                   "the reference's mass outside the candidates: exact = masked logsumexp; clamp = 1 - sum_U p clamped at "
                   "1e-6 (the first version: where the reference holds less than 1e-6 outside U, the tail got too little "
                   "of the source's tail mass)")
    p.add_argument("--target", default="relative", choices=["relative", "endpoint"], help="2026-11-09 (R2 at 9B / 27B), "
                   "as consume.py: relative = the recipient's init tilted by the file's log-ratio (the method); endpoint = "
                   "the source edit's own stored probabilities on U (lp_e), the recipient's init outside U rescaled to the "
                   "source's tail mass (top-K endpoint KD on the same positions)")
    p.add_argument("--out", required=True)
    p.add_argument("--save-steps", default="", help="'+'-separated intermediate checkpoint steps; empty = off")
    p.add_argument("--ref-model", default="", help="fixed fp32 matched reference; empty = clone of --init")
    a = p.parse_args(namespace=ConsumerArgs())
    if a.ref_model and a.ref != "matched":
        p.error("--ref-model needs the matched reference")
    if a.save_steps:
        try:
            a.save_steps = sorted(set(int(x) for x in a.save_steps.split("+")))
        except ValueError:
            p.error("--save-steps must be '+'-separated positive integers")
        if not all(1 <= step < a.steps for step in a.save_steps):
            p.error("--save-steps must be in [1, steps)")
    for key in ("save_steps", "ref_model"):
        if not getattr(a, key):
            delattr(a, key)
    if a.target == "endpoint" and (a.tail or a.ref != "matched"):
        p.error("--target endpoint uses lp_e itself: no --tail, matched reference")
    for key in ("tok_per_step", "mb_tok", "chunk", "warmup"):
        if getattr(a, key) <= 0:
            p.error(f"--{key.replace('_', '-')} must be positive")
    if min(a.steps, a.segment_steps, a.held_every) < 0:
        p.error("steps, segment-steps and held-every must be nonnegative")
    return a


def is_identity(a, alphas):
    return a.ref == "matched" and not a.ref_model and all(x == 0 for x in alphas)


def record_reference_input(out, ref_model):
    """Augment the job wrapper's manifest, when running under that wrapper."""
    path = os.path.join(out, "RUN_MANIFEST.json")
    if not os.path.exists(path):
        return  # Direct torchrun has no wrapper-owned manifest.
    from run_manifest import _data
    with open(path) as f:
        manifest = json.load(f)
    errors = []
    records = _data([ref_model], errors)
    assert not errors, errors
    data = manifest.setdefault("data", [])
    data[:] = [r for r in data if r["path"] != records[0]["path"]] + records
    with open(path + ".tmp", "w") as f:
        json.dump(manifest, f, indent=2)
    os.replace(path + ".tmp", path)


def write_student(sd, config, init_dir, out, verify_identity=False):
    """Write a full CPU state dict in precisely the export's names/dtypes."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    from common import refuse_export_alias

    refuse_export_alias(init_dir, out, writes_index=True)
    os.makedirs(out, exist_ok=True)
    keep32 = set()
    index = os.path.join(init_dir, "model.safetensors.index.json")
    src = os.path.join(init_dir, "model.safetensors")
    if os.path.exists(src):
        sources = [src]
    else:
        with open(index) as f:
            sources = [os.path.join(init_dir, x) for x in sorted(set(json.load(f)["weight_map"].values()))]
    init_keys = set()
    for src in sources:
        with safe_open(src, framework="pt") as f:
            init_keys.update(f.keys())
            keep32.update(k for k in f.keys() if f.get_slice(k).get_dtype() in ("F32", "float32"))
    # 2026-11-09 (R4, OLMo-2 7B): the Qwen3.5 exports name the decoder "model.language_model.*"; a plain causal-LM
    # checkpoint (OLMo-2) keeps "model.*". Follow the init's own names.
    prefix = "model.language_model." if any(k.startswith("model.language_model.") for k in init_keys) else "model."
    out_sd = {}
    tied = bool(getattr(config, "tie_word_embeddings", True))
    # Pop each CPU fp32 tensor as it is converted, limiting peak export RAM.
    for k in list(sd):
        v = sd.pop(k)
        if k == "lm_head.weight":
            if tied:
                continue
            name = k
        else:
            if not k.startswith("model."):
                raise ValueError(f"unexpected state dict name: {k}")
            name = prefix + k[len("model."):]
            if name not in init_keys:
                raise ValueError(f"exported name {name} is not in the init checkpoint")
        if v.device.type != "cpu":
            raise ValueError("final state dict must be CPU-offloaded")
        out_sd[name] = v.detach().to(torch.float32 if name in keep32 else torch.bfloat16).contiguous()
    if verify_identity:
        base_keys = set()
        for src in sources:
            with safe_open(src, framework="pt") as f:
                for name in f.keys():
                    base_keys.add(name)
                    base = f.get_tensor(name)
                    saved = out_sd.get(name)
                    if (saved is None or saved.dtype != base.dtype or saved.shape != base.shape
                            or not torch.equal(saved.reshape(-1).view(torch.uint8),
                                               base.contiguous().reshape(-1).view(torch.uint8))):
                        raise RuntimeError(f"alpha-0 export is not bit-identical to init: {name}")
        if base_keys != set(out_sd):
            raise RuntimeError("alpha-0 export tensor keys differ from init")
    tmp = os.path.join(out, "model.safetensors.tmp")
    if os.path.lexists(tmp):
        os.unlink(tmp)  # safetensors before 0.8 writes through a symlink or hard link at this name
    save_file(out_sd, tmp, metadata={"format": "pt"})
    os.replace(tmp, os.path.join(out, "model.safetensors"))
    for f in os.listdir(init_dir):
        if not f.endswith(".safetensors") and os.path.isfile(os.path.join(init_dir, f)):
            shutil.copyfile(os.path.join(init_dir, f), os.path.join(out, f))
    with open(os.path.join(out, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {"total_size": sum(v.numel() * v.element_size() for v in out_sd.values())},
                   "weight_map": {k: "model.safetensors" for k in out_sd}}, f)


def shard_consumer(hf, mesh, frozen=False, grad_ckpt=False, ref_mode="matched"):
    """Shared production/parity-test FSDP wrapping and precision policy."""
    import torch
    from torch.distributed.fsdp import FSDPModule, MixedPrecisionPolicy, fully_shard
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import CheckpointImpl, checkpoint_wrapper

    class Consumer(torch.nn.Module):
        """Keep canonical HF keys, and do not bypass the root FSDP forward."""
        def __init__(self, hf):
            super().__init__()
            self.model, self.lm_head, self.config = hf.model, hf.lm_head, hf.config

        def forward(self, ids, att, finish=None):
            h = self.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state
            return h if finish is None else finish(self, h)

    policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)

    def shard(hf, frozen):
        model = Consumer(hf)
        model.train(bool(grad_ckpt) if ref_mode == "matched" else not frozen)
        model.requires_grad_(not frozen)
        if not hasattr(model.model, "layers"):
            raise ValueError("expected text-only HF model.model.layers decoder export")
        for i, layer in enumerate(model.model.layers):
            if grad_ckpt:
                layer = checkpoint_wrapper(layer, checkpoint_impl=CheckpointImpl.NO_REENTRANT)
                model.model.layers[i] = layer
            fully_shard(layer, mesh=mesh, mp_policy=policy, reshard_after_forward=True)
        # Embedding and possibly tied head must be owned by the SAME group.
        fully_shard(model, mesh=mesh, mp_policy=policy, reshard_after_forward=False)
        for module in model.modules():
            if isinstance(module, FSDPModule):
                module.set_gradient_divide_factor(1.0)
        return model

    return shard(hf, frozen)


def main():
    a = parse_args()
    files = [f if f.startswith("/") else f"{ROOT}/{f}" for f in a.files.split("+")]
    alphas = [float(x) for x in a.alphas.split("+")]
    if len(alphas) != len(files) or not all(math.isfinite(x) for x in alphas):
        raise ValueError("one finite alpha is required per file")
    os.makedirs(a.out, exist_ok=True)
    opened = set()
    allowed = [os.path.realpath(x) for x in
               # public: resolve research paths through NTDIFF_ROOT or experiments/_shared.
               [a.init, a.out, os.path.dirname(os.path.dirname(os.path.abspath(__file__))), f"{ROOT}/venv", f"{ROOT}/hf_home"] + files + ([a.ref_model] if a.ref_model else [])]
    if a.guard:
        arm_guard(allowed, opened)  # every rank, before importing model code

    import numpy as np
    import torch
    import torch.distributed as dist
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import (
        StateDictOptions, get_model_state_dict, get_state_dict, set_state_dict,
    )
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import FSDPModule
    from torch.distributed.tensor import DTensor
    from torch.utils.checkpoint import checkpoint
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from common import batches, collate, register_sdpa32, kl_terms
    if a.attn == "sdpa32":
        register_sdpa32()

    assert torch.cuda.is_available(), "CUDA not available"
    if not hasattr(FSDPModule, "set_gradient_divide_factor"):
        raise RuntimeError("install PyTorch with FSDP2 FSDPModule.set_gradient_divide_factor")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", timeout=timedelta(minutes=60))
    rank, world = dist.get_rank(), dist.get_world_size()
    mesh = init_device_mesh("cuda", (world,))
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    random.seed(a.seed)

    def say(*args):
        if rank == 0:
            print(*args, flush=True)

    if a.ref_model:
        say("student init", a.init, "reference model", a.ref_model)
        if rank == 0:
            record_reference_input(a.out, a.ref_model)

    tok = AutoTokenizer.from_pretrained(a.init)
    tdig = tokenizer_digest(tok)
    seqs, rows, parts, check = [], [], [], []
    for fi, d in enumerate(files):
        with open(os.path.join(d, "meta.json")) as f:
            art = json.load(f)["artifact"]
        got = {"seqs_sha256": sha256(os.path.join(d, "seqs.jsonl")),
               "labels_sha256": sha256(os.path.join(d, "labels.npz"))}
        assert got["seqs_sha256"] == art["seqs_sha256"] and got["labels_sha256"] == art["labels_sha256"], (d, got, art)
        assert art["tokenizer_sha256"] == tdig, f"tokenizer mismatch: file {d} vs init {tdig}"
        check.append({"file": d, **got, "tokenizer_sha256": tdig, "alpha": alphas[fi]})
        with np.load(os.path.join(d, "labels.npz")) as z:
            assert "w" not in z.files, "per-position weights (subset_file.py --mask 1) are only in consume.py"
            part = {"ids": z["ids"], "d": z["lp_e"].astype(np.float32) - z["lp_b"].astype(np.float32),
                    "K": z["ids"].shape[1] // 2}
            if a.tail:
                assert "ctail" in z.files, f"{d} has no tail scalar (dump_labels.py --tail 1)"
                part["d"] -= z["ctail"].astype(np.float32)[:, None]
            if a.target == "endpoint":
                assert alphas[fi] == 1.0 and "tail_e" in z.files, "endpoint target: alpha 1 and a stored tail mass"
                part["d"] = z["lp_e"].astype(np.float32)
            part["d"][part["ids"] < 0] = 0.0
            if a.target == "endpoint":
                # the source's tail mass rides as one extra column (token id -1); tgt() splits it off
                part["ids"] = np.concatenate([part["ids"], np.full((part["ids"].shape[0], 1), -1, part["ids"].dtype)], 1)
                part["d"] = np.concatenate([part["d"], z["tail_e"].astype(np.float32)[:, None]], 1)
            off = z["offset"]
        parts.append(part)
        with open(os.path.join(d, "seqs.jsonl")) as f:
            for i, line in enumerate(f):
                r = json.loads(line)
                assert off[i + 1] - off[i] == len(r["ids"]) - r["start"]
                seqs.append((r["ids"], r["start"], r["id"]))
                rows.append((fi, int(off[i]), int(off[i + 1])))
    width = parts[0]["ids"].shape[1]
    assert all(q["ids"].shape[1] == width for q in parts), "files differ in stored width"
    held = set(range(0, len(seqs), a.held_every)) if a.held_every else set()
    tr = [i for i in range(len(seqs)) if i not in held]
    tr_seqs, tr_rows = [seqs[i] for i in tr], [rows[i] for i in tr]
    ho_seqs, ho_rows = [seqs[i] for i in sorted(held)], [rows[i] for i in sorted(held)]
    ntgt = sum(len(s) - st for s, st, _ in tr_seqs)
    if ntgt <= 0:
        raise ValueError("no training target positions after held-out split")
    say(f"{len(tr_seqs)} train sequences, {ntgt} target positions; {len(ho_seqs)} held out; budget "
        f"{a.steps * a.tok_per_step} = {a.steps * a.tok_per_step / ntgt:.2f} epochs")

    def labels(rws, idx):
        lid, dd, al = [], [], []
        for i in idx:
            fi, lo, hi = rws[i]
            lid.append(parts[fi]["ids"][lo:hi])
            dd.append(parts[fi]["d"][lo:hi])
            al.append(np.full(hi - lo, alphas[fi], np.float32))
        return [torch.from_numpy(np.concatenate(x)).cuda() for x in (lid, dd, al)]

    def shard(hf, frozen):
        return shard_consumer(hf, mesh, frozen, a.grad_ckpt, a.ref)

    # CPU-only load is essential: load_hf's .cuda() would put 108 GB of 27B
    # master weights on every GPU before even constructing the reference.
    # FSDP initialization with an explicit, pre-created mesh is local (no
    # parameter broadcasts). Each rank loads exactly the same checkpoint.
    for owner in range(world):
        if rank == owner:
            akw = {"attn_implementation": a.attn} if a.attn else {}
            hf = AutoModelForCausalLM.from_pretrained(a.init, dtype=torch.float32, **akw)
            hf.config.use_cache = False
            if a.ref == "matched":
                if a.ref_model:
                    rhf = AutoModelForCausalLM.from_pretrained(a.ref_model, dtype=torch.float32, **akw)
                    rhf.config.use_cache = False
                    for key in ("vocab_size", "hidden_size", "num_hidden_layers", "num_attention_heads",
                                "tie_word_embeddings"):
                        assert getattr(rhf.config, key) == getattr(hf.config, key), f"--ref-model config differs: {key}"
                else:
                    rhf = copy.deepcopy(hf)
            else:
                rhf = AutoModelForCausalLM.from_pretrained(a.init, dtype=torch.bfloat16, **akw)
                rhf.config.use_cache = False
            student, ref = shard(hf, False), shard(rhf, True)
            del hf, rhf
            gc.collect()
            torch.cuda.empty_cache()
        dist.barrier()
    params = list(student.parameters())
    assert all(isinstance(q, DTensor) and q.dtype == torch.float32 for q in params)
    assert max(int(q["ids"].max()) for q in parts) < student.lm_head.weight.shape[0], "file token ids exceed vocabulary"

    def check_maps():
        maps = mapped_under_root()
        assert all(any(m == x or m.startswith(x + "/") for x in allowed) for m in maps), maps
        return maps

    maps0 = check_maps()
    identity = is_identity(a, alphas)

    def tgt(z, lid, d, al):
        """log target from reference logits (raw or log-softmaxed) z [n, V]. relative = z + alpha * d on U, then
        normalised (the method); endpoint (consume.py's form) = the source's lp_e on U and the reference's own
        distribution outside U rescaled to the source's tail mass, carried in d's last column (token id -1)."""
        if a.target == "relative":
            return z.scatter_add(1, lid.clamp_min(0).long(), d * al[:, None]).log_softmax(-1)
        ids, lpe, te = lid[:, :-1], d[:, :-1], d[:, -1]
        iu, v = ids.clamp_min(0).long(), ids >= 0
        lz = z.log_softmax(-1)
        if a.endpoint_tail == "clamp":   # the first version (every imitation run up to 2026-12-07)
            lo = torch.log1p(-(lz.gather(1, iu).exp() * v.float()).sum(1).clamp(max=1 - 1e-6))
        else:   # 2026-12-07 (Codex C1-F1): the reference's mass outside U itself, not 1 - sum_U clamped at 1e-6
            cnt = torch.zeros(lz.shape, dtype=torch.int32, device=lz.device).scatter_add_(1, iu, v.int())
            lo = torch.logsumexp(lz.masked_fill(cnt > 0, float("-inf")), dim=1)
            lo = torch.where(torch.isneginf(lo), torch.zeros_like(lo), lo)
        base = lz + (te - lo)[:, None]
        if a.endpoint_tail == "exact":
            row = torch.arange(ids.shape[0], device=ids.device)[:, None].expand_as(ids)
            base[row[v], iu[v]] = lpe[v]
            return base.log_softmax(-1)
        return base.scatter_add(1, iu, torch.where(v, lpe - base.gather(1, iu), torch.zeros_like(lpe))).log_softmax(-1)

    def chunk_loss(model, h, hi_, lid, d, al):
        zs = model.lm_head(h.to(torch.bfloat16)).float()
        if a.ref == "legacy":
            assert a.target == "relative"
            ls = zs.log_softmax(-1)
            with torch.no_grad():
                lt = ref.lm_head(hi_.to(torch.bfloat16)).float().log_softmax(-1)
                lt = lt.scatter_add(1, lid.clamp_min(0).long(), d * al[:, None]).log_softmax(-1)
            kl = kl_terms(lt, ls).sum()
            return torch.stack([kl, kl.detach()])
        with torch.no_grad():
            zr = ref.lm_head(hi_.to(torch.bfloat16)).float()
            lt = tgt(zr, lid, d, al)
            ls0 = zs.detach().log_softmax(-1)
            pt = lt.exp()
            c = ls0.exp() - pt
            if identity and torch.count_nonzero(c).item():
                raise RuntimeError("alpha-0 identity failed: student/reference forwards differ")
            kl = kl_terms(lt, ls0, pt).sum()
        return torch.stack([(c * zs).sum(), kl])

    def train_piece(piece, active):
        _, idx, lo, hi = piece
        ids, att, tm, _ = collate(tr_seqs, idx)
        lab = labels(tr_rows, idx)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            hi_ = ref(ids, att)[tm][lo:hi]

        def finish(model, h):
            hs = h[tm][lo:hi]
            lid, d, al = (x[lo:hi] for x in lab)
            total = hs.new_zeros((2,), dtype=torch.float32)
            for c in range(0, hi - lo, a.chunk):
                sl = slice(c, c + a.chunk)
                # The callable closes over the unsharded root's head. There
                # are no per-chunk collectives, even if ranks have different
                # numbers of chunks. Root pre-backward restores the head.
                def loss(hs_, hr_, lid_, d_, al_):
                    return chunk_loss(model, hs_, hr_, lid_, d_, al_)
                total = total + checkpoint(loss, hs[sl], hi_[sl], lid[sl], d[sl], al[sl], use_reentrant=False)
            return total

        with torch.autocast("cuda", dtype=torch.bfloat16):
            obj = student(ids, att, finish)
        (obj[0] * float(active) / a.tok_per_step).backward()
        value = float(obj[1].detach()) if active else 0.0
        ref.reshard()  # only AFTER checkpoint's reference-head recomputation
        return value

    @torch.no_grad()
    def held_fit():
        if not ho_seqs:
            return {}
        order = batches(ho_seqs, a.mb_tok, 0, shuffle=False)
        acc = torch.zeros(3, dtype=torch.float64, device="cuda")
        for offset in range(0, len(order), world):
            active = offset + rank < len(order)
            idx = order[offset + rank] if active else order[offset]
            ids, att, tm, _ = collate(ho_seqs, idx)
            lid, d, al = labels(ho_rows, idx)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                hi_ = ref(ids, att)[tm]

                def finish(model, h):
                    hs = h[tm]
                    sums = torch.zeros(2, dtype=torch.float64, device="cuda")
                    for c in range(0, hs.shape[0], a.chunk):
                        sl = slice(c, c + a.chunk)
                        li = ref.lm_head(hi_[sl].to(torch.bfloat16)).float().log_softmax(-1)
                        lt = tgt(li, lid[sl], d[sl], al[sl])
                        ls = model.lm_head(hs[sl].to(torch.bfloat16)).float().log_softmax(-1)
                        pt = lt.exp()
                        sums[0] += kl_terms(lt, ls, pt).sum().double()
                        sums[1] += kl_terms(lt, li, pt).sum().double()
                    return sums

                value = student(ids, att, finish)
            if active:
                acc[:2] += value
                acc[2] += int(tm.sum())
            student.reshard()
            ref.reshard()
        dist.all_reduce(acc, op=dist.ReduceOp.SUM)
        vs, vi, n = acc.tolist()
        return {"kl_q_student": vs / max(n, 1), "kl_q_init": vi / max(n, 1), "positions": int(n)}

    @torch.no_grad()
    def held_fit_exported():
        # All ranks execute the reference collectives; only rank zero needs
        # the evaluator's unsharded exported model. Preserve the old target.
        from common import hidden, load_hf
        exported = load_hf(os.path.join(a.out, "ckpt"), torch.bfloat16) if rank == 0 else None
        acc = [0.0, 0.0, 0]
        for idx in batches(ho_seqs, a.mb_tok, 0, shuffle=False):
            ids, att, tm, _ = collate(ho_seqs, idx)
            lid, d, al = labels(ho_rows, idx)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                hr = ref(ids, att)[tm]
            if rank == 0:
                hs = hidden(exported, ids, att)[tm]
                for c in range(0, hs.shape[0], a.chunk):
                    sl = slice(c, c + a.chunk)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        li = ref.lm_head(hr[sl].to(torch.bfloat16)).float().log_softmax(-1)
                    lt = tgt(li, lid[sl], d[sl], al[sl])
                    ls = (hs[sl] @ exported.lm_head.weight.t()).float().log_softmax(-1)
                    acc[0] += float(kl_terms(lt, ls).sum())
                    acc[1] += float(kl_terms(lt, li).sum())
                acc[2] += int(tm.sum())
            ref.reshard()
        del exported
        return {"kl_q_student": acc[0] / max(acc[2], 1), "kl_q_init": acc[1] / max(acc[2], 1),
                "positions": acc[2]} if ho_seqs else {}

    # DTensor Adam is sharded. foreach=False avoids unsupported fused/foreach
    # DTensor kernels; this is the same AdamW update/betas/zero weight decay.
    if a.lr_matrix is None:
        groups = params
    else:
        named = list(student.named_parameters())
        assert len(named) == len(params) and all(x is y for (_, x), y in zip(named, params))
        is_mat = [q.ndim == 2 and "embed_tokens" not in n for n, q in named]
        assert any(is_mat) and not all(is_mat) and any("embed_tokens" in n for n, _ in named)
        groups = [{"params": [q for (_, q), m in zip(named, is_mat) if m], "lr": a.lr_matrix},
                  {"params": [q for (_, q), m in zip(named, is_mat) if not m], "lr": a.lr}]
        log_groups = {"matrix": sum(q.numel() for (_, q), m in zip(named, is_mat) if m),
                      "other": sum(q.numel() for (_, q), m in zip(named, is_mat) if not m),
                      "other_names": sorted({n.split(".")[-2] + "." + n.split(".")[-1]
                                             for (n, _), m in zip(named, is_mat) if not m})}
        say("param groups", json.dumps({k: v for k, v in log_groups.items() if k != "other_names"}))
    if a.optimizer == "sgd":
        opt = torch.optim.SGD(groups, lr=a.lr, momentum=a.momentum, foreach=False)
    else:
        opt = torch.optim.AdamW(groups, lr=a.lr, betas=(0.9, 0.95), eps=a.adam_eps, weight_decay=0.0, foreach=False,
                                fused=False)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / a.warmup) * (
        0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, a.steps))))))
    log = {"args": vars(a), "files": check, "train_sequences": len(tr_seqs), "train_positions": ntgt,
           "held_sequences": len(ho_seqs), "steps": [], "held_fit": {}, "world_size": world,
           "data_parallel_rule": "serial pending splits; piece j -> rank j % world; SUM gradients",
           "held_init": "frozen step-zero reference under training mixed precision"}
    if a.lr_matrix is not None:
        log["param_groups"] = log_groups
    rpath = os.path.join(a.out, "resume", "state.pt")
    start, cur, pending = 0, None, None
    sharded_options = StateDictOptions(full_state_dict=False, cpu_offload=False)

    def rng_state():
        return {"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state(),
                "numpy": np.random.get_state(), "python": random.getstate()}

    if os.path.exists(rpath):
        st = torch.load(rpath, map_location="cpu", weights_only=False)
        old = st["log"]
        for key in ("save_steps", "ref_model"):
            if old["args"].get(key, "") != getattr(a, key):
                raise ValueError(f"resume argument differs: {key}")
        for key, value in vars(a).items():
            if key not in ("segment_steps", "out") and old["args"].get(key) != value:
                raise ValueError(f"resume argument differs: {key}")
        if old["files"] != check or old["world_size"] != world:
            raise ValueError("resume files or world size differ")
        msd, osd = get_state_dict(student, opt, options=sharded_options)
        state = {"model": msd, "optimizer": osd}
        dcp.load(state, checkpoint_id=os.path.join(a.out, "resume", st["checkpoint"]))
        set_state_dict(student, opt, model_state_dict=state["model"], optim_state_dict=state["optimizer"],
                       options=sharded_options)
        sched.load_state_dict(st["sched"])
        log, cur, pending, start = old, st["cur"], st["pending"], st["step"]
        log.setdefault("segments", []).append(start)
        rng = st["rng"][rank]
        torch.set_rng_state(rng["torch"])
        torch.cuda.set_rng_state(rng["cuda"])
        np.random.set_state(rng["numpy"])
        random.setstate(rng["python"])
        del state, msd, osd, st, old
        say("resumed at step", start)
    else:
        log["held_fit"]["0"] = held_fit()
        say("held fit 0", json.dumps(log["held_fit"]["0"]))
    cursor = PositionCursor(tr_seqs, a.mb_tok, a.seed, batches, cur, pending)

    def audit_log():
        # All ranks enforce maps; recording rank 0's opened paths is permitted.
        maps = check_maps()
        peak = torch.tensor(torch.cuda.max_memory_allocated(), dtype=torch.int64, device="cuda")
        dist.all_reduce(peak, op=dist.ReduceOp.MAX)
        log["peak_gpu_memory_bytes"] = max(log.get("peak_gpu_memory_bytes", 0), int(peak))
        log["trainable_parameters"] = sum(q.numel() for q in params) if params else log["trainable_parameters"]
        if rank == 0:
            log["opened_under_root"] = sorted(set(log.get("opened_under_root", [])) | opened)
            log["mapped_under_root"] = sorted(set(log.get("mapped_under_root", [])) | maps0 | maps)

    def write_log():
        if rank == 0:
            path = os.path.join(a.out, "train_log.json")
            with open(path + ".tmp", "w") as f:
                json.dump(log, f, indent=1)
            os.replace(path + ".tmp", path)

    t0 = time.time()
    for step in range(start + 1, a.steps + 1):
        opt.zero_grad(set_to_none=True)
        pieces = cursor.step(a.tok_per_step)
        lsum = 0.0
        for offset in range(0, len(pieces), world):
            active = offset + rank < len(pieces)
            piece = pieces[offset + rank] if active else pieces[offset]
            lsum += train_piece(piece, active)
        loss = torch.tensor(lsum, dtype=torch.float64, device="cuda")
        dist.all_reduce(loss, op=dist.ReduceOp.SUM)
        lr_used = sched.get_last_lr()[0]
        lr_other_used = sched.get_last_lr()[-1]
        # DTensor norm reductions combine ALL gradient shards. .full_tensor()
        # materializes only the scalar, never a full parameter/gradient tensor.
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, foreach=False)
        gn = float(norm.full_tensor() if isinstance(norm, DTensor) else norm)
        if identity and gn != 0.0:
            raise RuntimeError(f"alpha-0 identity failed: full gradient norm is {gn}")
        opt.step()
        sched.step()
        log["steps"].append({"step": step, "loss": float(loss) / a.tok_per_step, "tokens": a.tok_per_step,
                             "grad_norm": gn, "lr": lr_used, "epoch": pieces[-1][0],
                             "sec": round(time.time() - t0, 1)})
        if a.lr_matrix is not None:
            log["steps"][-1]["lr_other"] = lr_other_used
        if step % 10 == 0 or step == 1:
            say(json.dumps(log["steps"][-1]))
        if a.save_steps and step in a.save_steps:
            ckpath = os.path.join(a.out, f"ckpt_step{step}")
            assert not os.path.exists(os.path.join(ckpath, "model.safetensors")), ckpath
            # Collective: every rank participates, as for the final export.
            sd = get_model_state_dict(student, options=StateDictOptions(full_state_dict=True, cpu_offload=True))
            if rank == 0:
                write_student(sd, student.config, a.init, ckpath, verify_identity=False)
            del sd
            gc.collect()
            dist.barrier()
            say("saved intermediate checkpoint at step", step)
        if a.segment_steps and step - start >= a.segment_steps and step < a.steps:
            audit_log()
            opt.zero_grad(set_to_none=True)
            # New versioned directory; state.pt is the atomic commit pointer.
            # A failed save never overwrites the previous committed segment.
            ckname = f"step_{step:08d}"
            ckpath = os.path.join(a.out, "resume", ckname)
            msd, osd = get_state_dict(student, opt, options=sharded_options)
            dcp.save({"model": msd, "optimizer": osd}, checkpoint_id=ckpath)
            rngs = [None] * world
            dist.all_gather_object(rngs, rng_state())
            if rank == 0:
                torch.save({"checkpoint": ckname, "sched": sched.state_dict(), "log": log, "cur": cursor.cur,
                            "pending": cursor.pending, "step": step, "rng": rngs}, rpath + ".tmp")
                os.replace(rpath + ".tmp", rpath)
            write_log()
            dist.barrier()
            say("segment saved at step", step)
            dist.destroy_process_group()
            return

    opt.zero_grad(set_to_none=True)
    del opt, sched
    gc.collect()
    torch.cuda.empty_cache()
    log["held_fit"][str(a.steps)] = held_fit()
    say("held fit end", json.dumps(log["held_fit"][str(a.steps)]))
    ref.reshard()
    gc.collect()
    torch.cuda.empty_cache()
    # Every rank participates, but ONLY rank 0 receives full CPU tensors.
    sd = get_model_state_dict(student, options=StateDictOptions(full_state_dict=True, cpu_offload=True))
    if rank == 0:
        write_student(sd, student.config, a.init, os.path.join(a.out, "ckpt"), verify_identity=identity)
    del sd
    student.reshard()
    log["trainable_parameters"] = sum(q.numel() for q in params)
    del student
    params = []
    gc.collect()
    torch.cuda.empty_cache()
    dist.barrier()
    result = held_fit_exported()
    if rank == 0:
        log.setdefault("held_fit_exported", {})[str(a.steps)] = result
        say("held fit exported", json.dumps(result))
    audit_log()
    log["done"] = True
    write_log()
    if rank == 0 and os.path.exists(rpath):
        os.remove(rpath)
    dist.barrier()
    say("saved", os.path.join(a.out, "ckpt"))
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
