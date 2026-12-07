"""The file consumer: train a recipient model from written-down edits alone (dump_labels.py dirs). Inputs: the
recipient's init (a model dir), one or more diff files each with a strength alpha, and a budget. Nothing else: no
source model, carrier generation, fact list or held-out prompt file is read.

Delta decoder at every stored position x (the file holds the union U of the source edit's and the source original's
top-K next tokens and both log-probs on U):
    q(y|x)  propto  p_init(y|x) * exp(alpha * (lp_edit(y|x) - lp_orig(y|x)))   for y in U,  p_init(y|x) otherwise,
renormalised over the full vocabulary; loss = KL(q || p_student). alpha = 0 gives q = p_init (the identity control).
Concatenated files keep their own alpha (one row of alphas per file).

--lora-rank > 0 freezes one bf16 base and trains fp32 low-rank adapters on decoder Linears. The matched
reference and held-out init use that same module with adapters disabled, under identical autocast and mode.
Zero-initialised B gives exactly zero residual: student and reference agree at step 0, so alpha=0 gives
exactly c=0 (and zero adapter gradients). Non-reentrant activation checkpointing recomputes the student
with adapters enabled after the reference context exits. Segment state stores adapters, Adam/schedule,
log and the exact data cursor; the immutable base is reloaded from --init. Final checkpoints merge the
adapters into bf16 base weights and retain a separate adapters.safetensors file. Rank 0 uses the original path.

Exact budget: every optimizer step consumes exactly --tok-per-step target positions. A microbatch that would overshoot
is split; its remaining positions open the next step. The summed loss is divided by --tok-per-step (= the positions
used), so every arm sees the same exposure and the same gradient scale per step.

# public: resolve research paths through NTDIFF_ROOT or experiments/_shared.
--guard 1 arms an audit hook before any model code: opening any path under $NTDIFF_ROOT/ (the trial root, the shared dataset
root with CounterFact, every other project) except the init, the files, the output and the trial's code/, venv/ and
# public: resolve research paths through NTDIFF_ROOT or experiments/_shared.
hf_home/ raises; every opened path under $NTDIFF_ROOT/ and $NTDIFF_ROOT/hf_home/ is logged (train_log.json "opened_under_root"; 2026-11-03
23:5x: before this the guard covered the trial root only).
Every file's content hash (seqs.jsonl, labels.npz) and tokenizer digest are checked against its meta.json "artifact"
block (stamp_file.py); the tokenizer digest must equal the init's.
    python consume.py --init DIR --files F1[+F2] --alphas a1[+a2] --steps N --tok-per-step N --lr X --out DIR
"""
import argparse, hashlib, json, math, os, sys, time

# public: resolve research paths through NTDIFF_ROOT or experiments/_shared.
ROOT = __import__("os").environ.get("NTDIFF_ROOT", ".")


def arm_guard(allowed, log):
    allowed = [os.path.realpath(x).rstrip("/") for x in allowed]

    def hook(event, args):
        if event != "open" or not args or not isinstance(args[0], (str, bytes)):
            return
        p = args[0].decode() if isinstance(args[0], bytes) else args[0]
        rp = os.path.realpath(p)
        # public: resolve research paths through NTDIFF_ROOT or experiments/_shared.
        if rp.startswith((__import__("os").path.realpath(__import__("os").environ.get("NTDIFF_ROOT", ".")) + "/hf_home/")):
            log.add(rp)          # caches (triton, torch); logged, not blocked
            return
        # public: resolve research paths through NTDIFF_ROOT or experiments/_shared.
        if not rp.startswith((__import__("os").path.realpath(__import__("os").environ.get("NTDIFF_ROOT", ".")) + "/")):
            return
        if any(rp == x or rp.startswith(x + "/") for x in allowed):
            log.add(rp)
            return
        raise PermissionError(f"consume.py guard: {rp} is outside the consumer's inputs")
    sys.addaudithook(hook)


def sha256(path, buf=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(buf)
            if not b:
                return h.hexdigest()
            h.update(b)


def mapped_under_root():
    """files under the trial root mapped into this process (catches reads below Python, e.g. safetensors' mmap)"""
    out = set()
    for l in open("/proc/self/maps"):
        f = l.split()
        # public: resolve research paths through NTDIFF_ROOT or experiments/_shared.
        if len(f) >= 6 and f[5].startswith((__import__("os").path.realpath(__import__("os").environ.get("NTDIFF_ROOT", ".")) + "/")):
            out.add(os.path.realpath(f[5]))
    return out


def tokenizer_digest(tok):
    return hashlib.sha256(json.dumps(sorted(tok.get_vocab().items())).encode()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--init", required=True)
    p.add_argument("--files", required=True, help="'+'-separated dump dirs")
    p.add_argument("--alphas", default="1", help="'+'-separated, one per file")
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--tok-per-step", type=int, default=32768)
    p.add_argument("--mb-tok", type=int, default=16384)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--chunk", type=int, default=2048)
    p.add_argument("--held-every", type=int, default=50, help="every N-th sequence is held out (fit readout); 0 = none")
    p.add_argument("--guard", type=int, default=1)
    p.add_argument("--ref", default="matched", choices=["matched", "legacy"],
                   help="matched (2026-11-04, E0): the frozen reference is an fp32 clone of the student run through the "
                        "same autocast and mode, the target is normalised once, and the gradient is the forward-KL logit "
                        "gradient softmax(z_student) - q built explicitly (exactly zero when q equals the student's own "
                        "output); legacy: bf16 reference, eval vs train mode, KL backward (the runs before E0)")
    p.add_argument("--ref-model", default="", help="2026-11-10 (C43, round-wise on-policy files): a fixed reference "
                   "model for the target in matched mode, q = p_ref-model x exp(alpha d), loaded in fp32 and run exactly "
                   "as the matched clone is; training starts from --init. Default: the clone of --init (every earlier run)")
    p.add_argument("--tail", type=int, default=0, help="use the file's per-position tail scalar (ctail) if present")
    p.add_argument("--grad-ckpt", type=int, default=0, help="activation checkpointing in the student (long sequences on "
                   "the 4B); forward values are unchanged, the student runs in train mode (no dropout in these models)")
    p.add_argument("--segment-steps", type=int, default=0, help="stop after this many steps, saving the full training "
                   "state to OUT/resume/state.pt; the next run with the same OUT continues exactly (data order, Adam "
                   "state, schedule); 0 = run to the end")
    p.add_argument("--head-only", type=int, choices=[0, 1], default=0,
                   help="freeze the backbone and train only an untied copy of lm_head.weight")
    p.add_argument("--lora-rank", type=int, default=0, help="adapter rank; 0 preserves full-parameter training")
    p.add_argument("--lora-alpha", type=float, default=None, help="LoRA scale numerator (default: rank)")
    p.add_argument("--lora-targets", default="all", help="all decoder Linears, or comma-separated leaf names/full-name globs")
    p.add_argument("--base-dtype", default="bf16", choices=["bf16"], help="frozen base dtype in LoRA mode")
    p.add_argument("--bias", default="", help="2026-11-05 (ver3 review, bias / residual 2x2): a dense logit bias over the "
                   "vocabulary (fit_bias.py bias.npy) added to the target at every position: q propto p_init * "
                   "exp(alpha * d + bias_coef * b). With b the edit's best constant bias: (beta, gamma) = (bias, residual) "
                   "weights -> alpha = gamma, bias_coef = beta - gamma (bias only: alpha 0, coef 1; residual only: alpha 1, "
                   "coef -1; full: alpha 1, coef 0). Matched reference only")
    p.add_argument("--bias-coef", type=float, default=0.0)
    p.add_argument("--save-steps", default="", help="2026-11-05 (learning curves): '+'-separated steps at which a full "
                   "checkpoint is also written to OUT/ckpt_step<N> (full-parameter path only); empty = off")
    p.add_argument("--bias-on-u", type=int, default=0, help="2026-11-05 (2x2 follow-up: residual only cut every 0.8B "
                   "answer): add bias_coef * b only on the file's top-K union U of each position (where the file has d), "
                   "not over the whole vocabulary; 0 = dense (as run for wave99)")
    p.add_argument("--optimizer", default="adamw", choices=["adamw", "sgd"], help="2026-11-05 (ver3 review: is the weak-edit "
                   "bonus an Adam effect?): sgd = plain SGD with --momentum, same schedule and clipping")
    p.add_argument("--momentum", type=float, default=0.0)
    p.add_argument("--no-clip", type=int, default=0, help="1 = no gradient clipping (sgd diagnostic: update proportional to the gradient)")
    p.add_argument("--log-update", type=int, default=0, help="1 = log the L2 norm of each step's parameter update")
    p.add_argument("--endpoint-tail", default="exact", choices=["exact", "clamp"], help="2026-12-07: as consume_fsdp.py "
                   "(exact = the reference's outside mass by masked logsumexp; clamp = the first version)")
    p.add_argument("--target", default="relative", choices=["relative", "endpoint"], help="2026-11-07 (ver6 review, "
                   "teacher factorial): relative = the recipient's init tilted by the file's log-ratio (the method); "
                   "endpoint = the SOURCE edit's own stored probabilities on U (lp_e), the recipient's init outside U "
                   "rescaled to the source's tail mass (ordinary top-K endpoint KD on the same positions)")
    p.add_argument("--hard", type=int, default=0, help="2026-11-07 (ver6 review, hard vs soft): N > 0 replaces the soft "
                   "target at each position by the average of N one-hot draws from it (same positions, same reference, "
                   "same cursor); the logged KL stays the soft one")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    if a.target == "endpoint" and (a.tail or a.bias or a.ref != "matched"):
        p.error("--target endpoint uses lp_e itself: no --tail, no --bias, matched reference")
    if a.hard < 0 or (a.hard and a.ref != "matched"):
        p.error("--hard needs N >= 0 and the matched reference")
    if a.ref_model and (a.ref != "matched" or a.lora_rank or a.head_only):
        p.error("--ref-model needs the matched reference and full-parameter training")
    if a.head_only and a.lora_rank:
        p.error("--head-only and --lora-rank are mutually exclusive")
    if a.lora_rank < 0:
        p.error("--lora-rank must be nonnegative")
    if a.lora_rank:
        if a.lora_alpha is None:
            a.lora_alpha = a.lora_rank
        if not math.isfinite(a.lora_alpha):
            p.error("--lora-alpha must be finite")
    files = [f if f.startswith("/") else f"{ROOT}/{f}" for f in a.files.split("+")]
    alphas = [float(x) for x in a.alphas.split("+")]
    assert len(alphas) == len(files), (files, alphas)
    # Preflight the complete final export before adapter files or metadata can
    # be written outside save_student. Head/LoRA modes generate their own index.
    from common import refuse_export_alias
    refuse_export_alias(a.init, os.path.join(a.out, "ckpt"),
                        writes_index=bool(a.head_only or a.lora_rank),
                        extra_writes=("adapters.safetensors",) if a.lora_rank else ())
    os.makedirs(a.out, exist_ok=True)
    opened = set()
    if a.guard:
        bias_allow = [a.bias if a.bias.startswith("/") else f"{ROOT}/{a.bias}"] if a.bias else []
        # public: resolve research paths through NTDIFF_ROOT or experiments/_shared.
        arm_guard([a.init, a.out, os.path.dirname(os.path.dirname(os.path.abspath(__file__))), f"{ROOT}/venv", f"{ROOT}/hf_home"] + files + bias_allow
                  + ([a.ref_model] if a.ref_model else []), opened)   # 2026-11-10 (C43): the fixed reference is an input

    import numpy as np
    import torch
    from torch.utils.checkpoint import checkpoint
    from transformers import AutoTokenizer
    from common import batches, collate, hidden, load_hf, save_student, kl_terms
    assert torch.cuda.is_available(), "CUDA not available"
    torch.manual_seed(a.seed)

    tok = AutoTokenizer.from_pretrained(a.init)
    tdig = tokenizer_digest(tok)
    seqs, rows, parts, check = [], [], [], []
    for fi, d in enumerate(files):
        meta = json.load(open(os.path.join(d, "meta.json")))
        art = meta["artifact"]
        got = {"seqs_sha256": sha256(os.path.join(d, "seqs.jsonl")), "labels_sha256": sha256(os.path.join(d, "labels.npz"))}
        assert got["seqs_sha256"] == art["seqs_sha256"] and got["labels_sha256"] == art["labels_sha256"], (d, got, art)
        assert art["tokenizer_sha256"] == tdig, f"tokenizer mismatch: file {d} {art['tokenizer_sha256']} vs init {tdig}"
        check.append({"file": d, **got, "tokenizer_sha256": tdig, "alpha": alphas[fi]})
        z = np.load(os.path.join(d, "labels.npz"))
        part = {"ids": z["ids"], "d": (z["lp_e"].astype(np.float32) - z["lp_b"].astype(np.float32)), "K": z["ids"].shape[1] // 2,
                "te": np.zeros(z["ids"].shape[0], np.float32)}
        if a.target == "endpoint":
            assert alphas[fi] == 1.0 and "tail_e" in z.files, "endpoint target: alpha 1 and a stored tail mass"
            part["d"] = z["lp_e"].astype(np.float32)          # absolute log-probabilities of the source edit on U
            part["te"] = z["tail_e"].astype(np.float32)       # log of the source edit's mass outside U
        if a.tail:
            assert "ctail" in z.files, f"{d} has no tail scalar (dump_labels.py --tail 1)"
            part["d"] -= z["ctail"].astype(np.float32)[:, None]   # d~ = d - log((1 - m_e) / (1 - m_b)) on U, 0 outside
        part["d"][part["ids"] < 0] = 0.0
        # 2026-11-07 (masked subsets): an optional per-position loss weight "w" (subset_file.py --mask 1); a position
        # with w = 0 is context only (no target, no gradient); files without "w" weigh every position 1
        part["w"] = z["w"].astype(np.float32) if "w" in z.files else None
        if part["w"] is not None:
            assert part["w"].shape == (z["ids"].shape[0],) and np.all(part["w"] >= 0)
            check[-1]["weighted_positions"] = int((part["w"] > 0).sum())
        off = z["offset"]
        parts.append(part)
        for i, l in enumerate(open(os.path.join(d, "seqs.jsonl"))):
            r = json.loads(l)
            assert off[i + 1] - off[i] == len(r["ids"]) - r["start"]
            seqs.append((r["ids"], r["start"], r["id"]))
            rows.append((fi, int(off[i]), int(off[i + 1])))
    BIAS = None
    if a.bias:
        assert a.ref == "matched", "--bias needs the matched reference"
        bpath = a.bias if a.bias.startswith("/") else f"{ROOT}/{a.bias}"
        BIAS = torch.from_numpy(np.load(bpath).astype(np.float32)).cuda()
        check.append({"bias": bpath, "bias_sha256": sha256(bpath), "bias_coef": a.bias_coef, "bias_on_u": a.bias_on_u})
    W = parts[0]["ids"].shape[1]
    assert all(q["ids"].shape[1] == W for q in parts), "files differ in stored width"
    held = set(range(0, len(seqs), a.held_every)) if a.held_every else set()
    tr = [i for i in range(len(seqs)) if i not in held]
    tr_seqs, tr_rows = [seqs[i] for i in tr], [rows[i] for i in tr]
    ho_seqs, ho_rows = [seqs[i] for i in sorted(held)], [rows[i] for i in sorted(held)]
    ntgt = sum(len(s) - st for s, st, _ in tr_seqs)
    print(f"{len(tr_seqs)} train sequences, {ntgt} target positions; {len(ho_seqs)} held out; budget "
          f"{a.steps * a.tok_per_step} = {a.steps * a.tok_per_step / ntgt:.2f} epochs", flush=True)

    def labels(rws, idx):
        ids, dd, al, te, ww = [], [], [], [], []
        for i in idx:
            fi, lo, hi = rws[i]
            ids.append(parts[fi]["ids"][lo:hi])
            dd.append(parts[fi]["d"][lo:hi])
            al.append(np.full(hi - lo, alphas[fi], np.float32))
            te.append(parts[fi]["te"][lo:hi])
            ww.append(parts[fi]["w"][lo:hi] if parts[fi]["w"] is not None else np.ones(hi - lo, np.float32))
        return [torch.from_numpy(np.concatenate(x)).cuda() for x in (ids, dd, al, te, ww)]

    def tilt(z, ids, d, al, te):
        """unnormalised log target from the reference logits z [n, V]: relative = z + alpha * d on U; endpoint =
        lp_e on U and the reference's own distribution outside U rescaled to the source edit's tail mass"""
        iu = ids.clamp_min(0).long()
        if a.target == "relative":
            return z.scatter_add(1, iu, d * al[:, None])
        lz = z.log_softmax(-1)
        v = (ids >= 0)
        g = lz.gather(1, iu)
        if a.endpoint_tail == "clamp":   # the first version (every imitation run up to 2026-12-07)
            lo = torch.log1p(-(g.exp() * v.float()).sum(1).clamp(max=1 - 1e-6))
        else:   # 2026-12-07 (Codex C1-F1): the reference's mass outside U itself, as consume_fsdp.py
            cnt = torch.zeros(lz.shape, dtype=torch.int32, device=lz.device).scatter_add_(1, iu, v.int())
            lo = torch.logsumexp(lz.masked_fill(cnt > 0, float("-inf")), dim=1)
            lo = torch.where(torch.isneginf(lo), torch.zeros_like(lo), lo)
        base = lz + (te - lo)[:, None]
        if a.endpoint_tail == "exact":
            row = torch.arange(ids.shape[0], device=ids.device)[:, None].expand_as(ids)
            base[row[v], iu[v]] = d[v]
            return base
        return base.scatter_add(1, iu, torch.where(v, d - base.gather(1, iu), torch.zeros_like(d)))

    ref16 = None   # 2026-12-01 (external ver11 review): a bf16 copy of --ref-model for held_fit, which used the init
    if a.lora_rank:
        from lora import install, adapters_off, adapter_state, load_adapters, merge_adapters
        student = load_hf(a.init, torch.bfloat16)
        # 2026-11-04: tensors the init stores in fp32 (the linear-attention norms; A_log) go back to their exact fp32
        # values (a bf16 load rounds them), as in the full-parameter path, so an alpha-0 run saves bit-identically
        from safetensors import safe_open
        named = dict(student.named_parameters())
        with safe_open(os.path.join(a.init, "model.safetensors"), "pt") as f:
            for k in f.keys():
                if f.get_slice(k).get_dtype() in ("F32", "float32"):
                    n = "model." + k[len("model.language_model."):] if k.startswith("model.language_model.") else k
                    if n in named and named[n].dtype != torch.float32:
                        named[n].data = f.get_tensor(k).to(named[n].device)
        del named
        adapters = install(student, a.lora_rank, a.lora_alpha, a.lora_targets)
        init = ref = student
        student.config.use_cache = False
        if a.grad_ckpt:
            student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            student.train()
    else:
        student = load_hf(a.init, torch.float32, train=True)
        init = load_hf(a.init, torch.bfloat16)      # the deployed (bf16) init: held-out readouts
        if a.ref == "matched":
            import copy
            student.eval()                          # no dropout in these models; train / eval forward kept identical
            if a.ref_model:                         # 2026-11-10 (C43): a fixed reference other than the init
                ref = load_hf(a.ref_model, torch.float32, train=True)
                ref.eval()
                ref16 = load_hf(a.ref_model, torch.bfloat16)   # held_fit's target from the same reference as training
                assert ref.lm_head.weight.shape == student.lm_head.weight.shape, "--ref-model vocabulary differs"
            else:
                ref = copy.deepcopy(student)
            if a.grad_ckpt:                         # HF checkpoints only in train mode; E0: train and eval forwards agree
                student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                student.train()
            for q in ref.parameters():
                q.requires_grad_(False)
        else:
            ref = init
    if a.head_only:
        from head_decoder import untie_head, finish_untied_export
        for q in student.parameters():
            q.requires_grad_(False)
        # The matched reference was cloned before untying: it remains the original model.
        untie_head(student, trainable=True)
    ws, wi, wr = student.lm_head.weight, init.lm_head.weight, ref.lm_head.weight
    # public: resolve research paths through NTDIFF_ROOT or experiments/_shared.
    allowed = [os.path.realpath(x) for x in [a.init, a.out, os.path.dirname(os.path.dirname(os.path.abspath(__file__))), f"{ROOT}/venv", f"{ROOT}/hf_home"] + files
               + ([a.ref_model] if a.ref_model else [])
               + ([a.bias if a.bias.startswith("/") else f"{ROOT}/{a.bias}"] if a.bias else [])]
    maps0 = mapped_under_root()
    # public: resolve research paths through NTDIFF_ROOT or experiments/_shared.
    assert all(any(m.startswith(x + "/") for x in allowed) for m in maps0), maps0   # every mapped $NTDIFF_ROOT/ file allowed
    V = wi.shape[0]
    assert max(int(q["ids"].max()) for q in parts) < V, "file token ids exceed the init's vocabulary"

    def chunk_loss(h, hi_, ids, d, al, te, w):
        """returns [objective for backward, KL(q || student) value]; w = per-position loss weight"""
        zs = (h.to(torch.bfloat16) @ ws.to(torch.bfloat16).t()).float()
        if a.ref == "legacy":
            ls = zs.log_softmax(-1)
            with torch.no_grad():
                lt = (hi_.to(torch.bfloat16) @ wr.to(torch.bfloat16).t()).float().log_softmax(-1)
                lt = lt.scatter_add(1, ids.clamp_min(0).long(), d * al[:, None]).log_softmax(-1)
            kl = (kl_terms(lt, ls).sum(-1) * w).sum()
            return torch.stack([kl, kl.detach()])
        with torch.no_grad():
            zr = (hi_.to(torch.bfloat16) @ wr.to(torch.bfloat16).t()).float()
            lt = tilt(zr, ids, d, al, te)
            if BIAS is not None and a.bias_coef:
                if a.bias_on_u:
                    iu = ids.clamp_min(0).long()
                    lt = lt.scatter_add(1, iu, a.bias_coef * BIAS[iu] * (ids >= 0).float())
                else:
                    lt = lt + a.bias_coef * BIAS[None, :]
            lt = lt.log_softmax(-1)
            ls0 = zs.detach().log_softmax(-1)
            pt = lt.exp()
            c = ls0.exp() - pt                 # d KL(q || softmax(z)) / dz
            if a.hard:                         # N one-hot draws from q (checkpoint replays the same RNG state)
                smp = torch.multinomial(pt, a.hard, replacement=True)
                c = ls0.exp() - torch.zeros_like(pt).scatter_add_(1, smp, torch.full(smp.shape, 1.0 / a.hard, device=pt.device))
            c = c * w[:, None]
            kl = (kl_terms(lt, ls0, pt).sum(-1) * w).sum()
        return torch.stack([(c * zs).sum(), kl])

    def piece_loss(h, hi_, tm, lab, lo, hi):
        """sum over the target positions [lo, hi) (flattened order of tm) of KL(q || student)"""
        hs, his = h[tm][lo:hi], hi_[tm][lo:hi]
        ids, d, al, te, w = (x[lo:hi] for x in lab)
        tot = hs.new_zeros((2,), dtype=torch.float32)
        for c in range(0, hs.shape[0], a.chunk):
            sl = slice(c, c + a.chunk)
            tot = tot + checkpoint(chunk_loss, hs[sl], his[sl], ids[sl], d[sl], al[sl], te[sl], w[sl], use_reentrant=False)
        return tot

    @torch.no_grad()
    def held_fit(exported=None):
        """Held-out KL: bf16 student copy at rank 0; shared base with adapters on/off in LoRA mode."""
        if not ho_seqs:
            return {}
        if exported is not None:
            s16 = load_hf(exported, torch.bfloat16)
        elif a.lora_rank:
            s16 = student
        else:
            s16 = load_hf(a.init, torch.bfloat16)
            if a.head_only:
                untie_head(s16)
            named = dict(s16.named_parameters())
            for k, q in student.named_parameters():
                named[k].copy_(q.detach().to(torch.bfloat16))
        acc = {"kl_q_student": 0.0, "kl_q_init": 0.0}
        n = 0
        for idx in batches(ho_seqs, a.mb_tok, 0, shuffle=False):
            ids, att, tm, _ = collate(ho_seqs, idx)
            if exported is not None and a.lora_rank:
                hs = hidden(s16, ids, att)[tm]
                hi_ = exported_reference.pop(0).cuda()
            elif a.lora_rank:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    hs = hidden(s16, ids, att)[tm]
                    with adapters_off(adapters):
                        hi_ = hidden(init, ids, att)[tm]
            else:
                hs, hi_ = hidden(s16, ids, att)[tm], hidden(ref16 if ref16 is not None else init, ids, att)[tm]
            lid, d, al, te, _w = labels(ho_rows, idx)   # held-out KL stays unweighted
            for c in range(0, hs.shape[0], a.chunk):
                sl = slice(c, c + a.chunk)
                wh = exported_wi if exported is not None and a.lora_rank else (ref16.lm_head.weight if ref16 is not None else wi)
                li = (hi_[sl] @ wh.t()).float().log_softmax(-1)   # kl_q_init: KL(target || the reference)
                lt = tilt(li, lid[sl], d[sl], al[sl], te[sl])
                if BIAS is not None and a.bias_coef:
                    if a.bias_on_u:
                        iu = lid[sl].clamp_min(0).long()
                        lt = lt.scatter_add(1, iu, a.bias_coef * BIAS[iu] * (lid[sl] >= 0).float())
                    else:
                        lt = lt + a.bias_coef * BIAS[None, :]
                lt = lt.log_softmax(-1)
                lsu = (hs[sl] @ s16.lm_head.weight.t()).float().log_softmax(-1)
                pt = lt.exp()
                acc["kl_q_student"] += float(kl_terms(lt, lsu, pt).sum())
                acc["kl_q_init"] += float(kl_terms(lt, li, pt).sum())
            n += int(hs.shape[0])
        del s16
        torch.cuda.empty_cache()
        return {k: v / max(n, 1) for k, v in acc.items()} | {"positions": n}

    params = [q for q in student.parameters() if q.requires_grad] if a.lora_rank or a.head_only else list(student.parameters())
    if a.optimizer == "sgd":
        opt = torch.optim.SGD(params, lr=a.lr, momentum=a.momentum)
    else:
        opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0, fused=True)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / a.warmup) * (
        0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, a.steps))))))
    log = {"args": vars(a), "files": check, "train_sequences": len(tr_seqs), "train_positions": ntgt,
           "held_sequences": len(ho_seqs), "steps": [], "held_fit": {}}
    cur = {"ep": 0, "k": 0}
    pending, start = None, 0
    rpath = os.path.join(a.out, "resume", "state.pt")
    if os.path.exists(rpath):
        st = torch.load(rpath, map_location="cuda", weights_only=False)
        if bool(st["log"]["args"].get("head_only", 0)) != bool(a.head_only):
            raise ValueError("resume --head-only differs")
        if a.lora_rank:
            old_args = st["log"]["args"]
            for key in ("init", "lora_rank", "lora_alpha", "lora_targets", "base_dtype", "ref", "grad_ckpt",
                        "steps", "tok_per_step", "mb_tok", "chunk", "seed", "held_every", "tail", "warmup", "target", "hard"):
                if old_args.get(key) != vars(a)[key]:
                    raise ValueError(f"LoRA resume argument differs: {key}")
            if st["log"]["files"] != check:
                raise ValueError("LoRA resume diff files differ")
            load_adapters(adapters, st["adapters"])
        else:
            student.load_state_dict(st["student"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        log, cur, pending, start = st["log"], st["cur"], st["pending"], st["step"]
        log.setdefault("segments", []).append(start)
        print("resumed at step", start, flush=True)
        del st
    else:
        log["held_fit"]["0"] = held_fit()
        print("held fit 0", json.dumps(log["held_fit"]["0"]), flush=True)
    order = batches(tr_seqs, a.mb_tok, a.seed + cur["ep"])

    def next_batch():
        nonlocal order
        if cur["k"] >= len(order):
            cur["ep"] += 1
            cur["k"] = 0
            order = batches(tr_seqs, a.mb_tok, a.seed + cur["ep"])
        idx = order[cur["k"]]
        cur["k"] += 1
        return cur["ep"], idx
    t0 = time.time()
    for step in range(start + 1, a.steps + 1):
        opt.zero_grad(set_to_none=True)
        need, lsum, ep = a.tok_per_step, 0.0, 0
        while need > 0:
            if pending is None:
                ep, idx = next_batch()
                lo = 0
            else:
                ep, idx, lo = pending
                pending = None
            ids, att, tm, _ = collate(tr_seqs, idx)
            n_all = int(tm.sum())
            take = min(need, n_all - lo)
            lab = labels(tr_rows, idx)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = hidden(student, ids, att)
            if a.lora_rank:
                with torch.no_grad(), adapters_off(adapters), torch.autocast("cuda", dtype=torch.bfloat16):
                    hi_ = hidden(ref, ids, att)
            else:
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=a.ref == "matched"):
                    hi_ = hidden(ref, ids, att)
            obj = piece_loss(h, hi_, tm, lab, lo, lo + take)
            (obj[0] / a.tok_per_step).backward()
            lsum += float(obj[1].detach())
            need -= take
            if lo + take < n_all:
                pending = (ep, idx, lo + take)
        lr_used = sched.get_last_lr()[0]
        gn = float(torch.nn.utils.clip_grad_norm_(params, float("inf") if a.no_clip else 1.0))
        if a.log_update:
            prev = [q.detach().clone() for q in params]
        opt.step()
        un = float(torch.sqrt(sum(((q.detach() - p0) ** 2).sum() for q, p0 in zip(params, prev)))) if a.log_update else None
        if a.log_update:
            del prev
        sched.step()
        log["steps"].append({"step": step, "loss": lsum / a.tok_per_step, "tokens": a.tok_per_step, "grad_norm": gn,
                             **({"update_norm": un} if a.log_update else {}),
                             "lr": lr_used, "epoch": ep, "sec": round(time.time() - t0, 1)})
        if step % 10 == 0 or step == 1:
            print(json.dumps(log["steps"][-1]), flush=True)
        if a.save_steps and step in {int(x) for x in a.save_steps.split("+") if x}:
            assert not a.lora_rank and not getattr(a, "head_only", 0), "--save-steps is for the full-parameter path"
            save_student(student, a.init, os.path.join(a.out, f"ckpt_step{step}"))
            print("saved intermediate checkpoint at step", step, flush=True)
        if a.segment_steps and step - start >= a.segment_steps and step < a.steps:
            os.makedirs(os.path.dirname(rpath), exist_ok=True)
            if a.lora_rank:
                log["trainable_parameters"] = sum(q.numel() for q in params)
                log["peak_gpu_memory_bytes"] = max(log.get("peak_gpu_memory_bytes", 0), torch.cuda.max_memory_allocated())
                torch.save({"adapters": adapter_state(adapters), "opt": opt.state_dict(), "sched": sched.state_dict(),
                            "log": log, "cur": cur, "pending": pending, "step": step}, rpath + ".tmp")
            else:
                torch.save({"student": student.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "log": log,
                            "cur": cur, "pending": pending, "step": step}, rpath + ".tmp")
            os.replace(rpath + ".tmp", rpath)
            json.dump(log, open(os.path.join(a.out, "train_log.json"), "w"), indent=1)
            print("segment saved at step", step, flush=True)
            return
    opt.zero_grad(set_to_none=True)
    del opt, sched
    if a.ref == "matched":
        del ref
    torch.cuda.empty_cache()   # the end readout loads a bf16 copy; free Adam's state first (4B)
    log["held_fit"][str(a.steps)] = held_fit()
    print("held fit end", json.dumps(log["held_fit"][str(a.steps)]), flush=True)
    if a.lora_rank:
        from safetensors.torch import save_file
        ckpt = os.path.join(a.out, "ckpt")
        os.makedirs(ckpt, exist_ok=True)
        save_file({k: v.cpu().contiguous() for k, v in adapter_state(adapters).items()},
                  os.path.join(ckpt, "adapters.safetensors"),
                  metadata={"rank": str(a.lora_rank), "alpha": str(a.lora_alpha), "init": a.init})
        exported_reference = []
        exported_wi = wi.detach().clone()
        with torch.no_grad(), adapters_off(adapters), torch.autocast("cuda", dtype=torch.bfloat16):
            for idx in batches(ho_seqs, a.mb_tok, 0, shuffle=False):
                ids, att, tm, _ = collate(ho_seqs, idx)
                exported_reference.append(hidden(init, ids, att)[tm].cpu())
        merge_adapters(student, adapters)
    save_student(student, a.init, os.path.join(a.out, "ckpt"))
    if a.head_only:
        finish_untied_export(os.path.join(a.out, "ckpt"))
    if a.lora_rank:
        # vLLM discovers *.safetensors: explicitly index only the merged model,
        # excluding adapters.safetensors and replacing any index copied from init.
        from safetensors import safe_open
        with safe_open(os.path.join(ckpt, "model.safetensors"), framework="pt") as f:
            weight_map = {k: "model.safetensors" for k in f.keys()}
        json.dump({"metadata": {}, "weight_map": weight_map}, open(os.path.join(ckpt, "model.safetensors.index.json"), "w"))
        log["trainable_parameters"] = sum(q.numel() for q in params)
        log["peak_gpu_memory_bytes"] = max(log.get("peak_gpu_memory_bytes", 0), torch.cuda.max_memory_allocated())
    log.setdefault("held_fit_exported", {})[str(a.steps)] = held_fit(os.path.join(a.out, "ckpt"))
    print("held fit exported", json.dumps(log["held_fit_exported"][str(a.steps)]), flush=True)
    log["opened_under_root"] = sorted(opened)
    log["mapped_under_root"] = sorted(maps0 | mapped_under_root())
    log["done"] = True
    json.dump(log, open(os.path.join(a.out, "train_log.json"), "w"), indent=1)
    if os.path.exists(rpath):
        os.remove(rpath)           # the finished checkpoint replaces the resume state
    print("saved", os.path.join(a.out, "ckpt"), flush=True)


if __name__ == "__main__":
    main()
