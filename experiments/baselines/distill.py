"""Exp1: train a student (init = base) on carrier data from a teacher, then save it for the MATH-500 evaluation.
kind soft: full-vocabulary KL(teacher || student) on the target positions of the carrier sequences (diagnostic: more
information than text). kind hard: cross-entropy of the sampled tokens (ordinary SFT on the teacher's text).
Data: one or more files (gen.jsonl of a model's carrier samples, or the wiki windows); held-out prompts are excluded.
All parameters train unless --train-params edited (diagnostic: only the two tensors p50c changed) or down:L+L (only
those layers' MLP down_proj, e.g. the fact patch's 4+5+6+7+8).
Readouts on the held-out sets (common.readout_sets) at steps 0 and the --readout-steps, and the weight change on the
p50c support (cosine with the p50c edit v on its two tensors, share of the change on its 128 columns).
    python distill.py --teacher DIR --data F[,F] --kind soft|hard --steps N --tok-per-step N --lr X --out DIR
"""
import argparse, json, math, os, time

import torch

from common import R, batches, collate, hidden, held_ids, kl_stats, load_hf, load_seqs, loss_sum, loss_sum_delta, readout_sets, save_student

EDITED = ("model.layers.15.mlp.down_proj.weight", "model.layers.19.mlp.down_proj.weight")


def edit_geometry(student, base_sd, v):
    out = {}
    for k in EDITED:
        d = (student.state_dict()[k].float() - base_sd[k].float())
        cols = v[k].abs().sum(0) > 0
        out[k] = {"cos_with_v": float((d * v[k]).sum() / (d.norm() * v[k].norm() + 1e-30)),
                  "proj_on_v_over_v_norm2": float((d * v[k]).sum() / (v[k].norm() ** 2)),
                  "delta_norm": float(d.norm()), "v_norm": float(v[k].norm()),
                  "share_on_v_columns": float(d[:, cols].norm() ** 2 / (d.norm() ** 2 + 1e-30)),
                  "uniform_share": float(cols.float().mean())}
    tot = sum(float((p.float() - base_sd[k].float()).norm() ** 2) for k, p in student.state_dict().items() if k in base_sd)
    out["total_delta_norm"] = math.sqrt(tot)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--teacher", required=True)
    p.add_argument("--init", default=f"{R}/models/base")
    p.add_argument("--data", required=True)
    p.add_argument("--carrier", required=True, help="num|chat|math|wiki (held-out prompts dropped)")
    p.add_argument("--kind", required=True, choices=["soft", "hard"])
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--tok-per-step", type=int, required=True)
    p.add_argument("--mb-tok", type=int, default=16384)
    p.add_argument("--lr", type=float, required=True)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--max-len", type=int, default=8192)
    p.add_argument("--train-params", default="all",
                   help="all | edited (p50c's two tensors) | down:L+L+... (those layers' MLP down_proj only)")
    p.add_argument("--readout-steps", default="")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--readout-n", type=int, default=64, help="sequences per held-out readout set")
    p.add_argument("--chunk", type=int, default=2048, help="target positions per full-vocabulary loss chunk")
    p.add_argument("--posmask", default="", choices=["", "post", "other"], help="fact carrier: train only on positions "
                   "within --posmask-window tokens after a subject mention (post) or only on the rest (other)")
    p.add_argument("--posmask-window", type=int, default=32)
    p.add_argument("--topk", type=int, default=0, help="sparse soft labels: teacher's top-K tokens renormalised (0 = full)")
    p.add_argument("--lazy-readout-copy", type=int, default=0, help="build the bf16 readout copy only while reading out")
    p.add_argument("--delta-pat", default="", help="logit-delta transfer: teacher = teacher + sum_j (pat_j - ref_j) logits; "
                   "several patches as P1+P2 with --delta-ref R1+R2 (composition of patches)")
    p.add_argument("--delta-ref", default="")
    p.add_argument("--stored", default="", help="train from written-down edits (dump_labels.py dirs, '+'-separated); "
                   "--data and --teacher then only name the readout teacher")
    p.add_argument("--stored-mode", default="edit", choices=["edit", "delta"])
    p.add_argument("--stored-sign", type=float, default=1.0)
    p.add_argument("--mask-answer", default="", choices=["", "new_A", "new_B"])
    p.add_argument("--exact", type=int, default=0, choices=[0, 1], help="2026-11-07 (ver6 review): each step uses exactly "
                   "--tok-per-step target positions (the last microbatch is cut), so the budget matches consume.py; "
                   "0 keeps the earlier behaviour (whole last microbatch, up to +40%% positions)")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    assert bool(a.delta_pat) == bool(a.delta_ref) and (not a.delta_pat or a.kind == "soft")
    assert torch.cuda.is_available(), "CUDA not available"
    torch.manual_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    drop = held_ids(a.carrier) if a.carrier != "wiki" else None
    seqs, st_data = [], None
    if a.stored:
        from stored import Stored
        from transformers import AutoTokenizer
        st_data = Stored([d if d.startswith("/") else f"{R}/{d}" for d in a.stored.split("+")], a.mask_answer,
                         AutoTokenizer.from_pretrained(a.init) if a.mask_answer else None)
        seqs = st_data.seqs
        print("stored", a.stored, "mode", a.stored_mode, "sign", a.stored_sign, "K", st_data.K, json.dumps(st_data.ban_stats()),
              flush=True)
    else:
        for f in a.data.split(","):
            seqs += load_seqs(f, drop=drop, max_len=a.max_len)
    if a.posmask:
        from transformers import AutoTokenizer
        from posmask import make_masks
        seqs, share = make_masks(seqs, AutoTokenizer.from_pretrained(a.init), a.posmask, a.posmask_window)
        print(f"position mask {a.posmask} (window {a.posmask_window}): {share:.3f} of completion positions kept", flush=True)
    ntgt = sum(sum(x[3]) if len(x) > 3 else len(x[0]) - x[1] for x in seqs)
    print(f"{len(seqs)} sequences, {ntgt} target tokens; budget {a.steps * a.tok_per_step}", flush=True)
    student = load_hf(a.init, torch.float32, train=True)
    base = load_hf(a.init, torch.bfloat16)
    # 2026-11-03: the 2B delta arms ran out of memory; the frozen init doubles as the teacher when they are the same
    teacher = base if a.teacher.rstrip("/") == a.init.rstrip("/") else load_hf(a.teacher, torch.bfloat16)
    p50c = load_hf(f"{R}/models/p50c", torch.bfloat16) if a.teacher.rstrip("/") != f"{R}/models/p50c" else teacher
    base_sd = {k: v.detach().clone() for k, v in base.state_dict().items()}
    same_arch = all(base_sd[k].shape == p50c.state_dict()[k].shape for k in EDITED)
    v = {k: p50c.state_dict()[k].float() - base_sd[k].float() for k in EDITED} if same_arch else None
    cache = {}

    def get(path):   # one copy of a model that appears in several delta pairs (e.g. the shared reference)
        path = path.rstrip("/")
        if path not in cache:
            cache[path] = (base if path == a.init.rstrip("/") else teacher if path == a.teacher.rstrip("/") else
                           p50c if path == f"{R}/models/p50c" else load_hf(path, torch.bfloat16))
        return cache[path]
    pairs = []
    if a.delta_pat:
        P, Q = a.delta_pat.split("+"), a.delta_ref.split("+")
        assert len(P) == len(Q), (P, Q)
        pairs = [(get(x), get(y)) for x, y in zip(P, Q)]
    if a.train_params != "all":
        if a.train_params == "edited":
            names = set(EDITED)
        else:
            assert a.train_params.startswith("down:"), a.train_params
            names = {f"model.layers.{int(l)}.mlp.down_proj.weight" for l in a.train_params[5:].split("+")}
        known = {k for k, _ in student.named_parameters()}
        assert names <= known, names - known
        for k, prm in student.named_parameters():
            prm.requires_grad_(k in names)
    params = [q for q in student.parameters() if q.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0, fused=True)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / a.warmup) * (
        0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, a.steps))))))
    ro_sets = readout_sets(n=a.readout_n)
    ro_steps = {int(x) for x in a.readout_steps.split(",") if x}
    log = {"args": vars(a), "n_seqs": len(seqs), "target_tokens_available": ntgt, "steps": [], "readouts": {}}

    import common
    common.CHUNK = a.chunk
    common.TOPK = a.topk
    stu16 = None if a.lazy_readout_copy else load_hf(a.init, torch.bfloat16)  # readouts use the student's bf16 weights

    def readout(step):
        # 2026-11-03 diag1: the fp32 master weights read 0.11 KL from the base after 2 steps while their bf16 rounding
        # (the deployed model) read 0.004; the fp32 forward is not the evaluated function
        nonlocal stu16
        if stu16 is None:
            stu16 = load_hf(a.init, torch.bfloat16)
        named16 = dict(stu16.named_parameters())
        with torch.no_grad():
            for k, q in student.named_parameters():
                named16[k].copy_(q.detach().to(torch.bfloat16))
        r = {k: kl_stats({"p50c": p50c, "base": base, "student": stu16}, ["p50c", "base"], s) for k, s in ro_sets.items()}
        r["edit_geometry"] = edit_geometry(stu16, base_sd, v) if v is not None else {}
        log["readouts"][str(step)] = r
        print("readout", step, json.dumps({k: (round(x.get("kl/p50c||student", 0), 5), round(x.get("kl/base||student", 0), 5))
                                            for k, x in r.items() if k != "edit_geometry"}), flush=True)
        json.dump(log, open(os.path.join(a.out, "train_log.json"), "w"), indent=1)
        if a.lazy_readout_copy:
            stu16 = None
            torch.cuda.empty_cache()

    readout(0)
    order, oi, epoch = batches(seqs, a.mb_tok, a.seed), 0, 0
    ws = student.lm_head.weight
    wt = teacher.lm_head.weight
    t0 = time.time()
    for step in range(1, a.steps + 1):
        opt.zero_grad(set_to_none=True)
        got, lsum = 0, 0.0
        while got < a.tok_per_step:
            if oi >= len(order):
                epoch += 1
                order, oi = batches(seqs, a.mb_tok, a.seed + epoch), 0
            ids, att, tm, lab = collate(seqs, order[oi])
            oi += 1
            if a.exact:
                # 2026-11-07 (ver6 review): stop at exactly tok_per_step target positions, as consume.py's cursor does;
                # the rest of this microbatch's targets are dropped for this step (they return in a later epoch)
                rem = a.tok_per_step - got
                if int(tm.sum()) > rem:
                    flat = tm.flatten()
                    tm = (flat & (flat.cumsum(0) <= rem)).view_as(tm)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = hidden(student, ids, att)
            th = None
            if st_data is not None:
                from stored import stored_loss
                lab_t = st_data.labels(order[oi - 1], target_mask=tm)
                hi = None
                if a.stored_mode == "delta":
                    with torch.no_grad():
                        hi = hidden(base, ids, att)
                loss, n = stored_loss(h, tm, ws, lab_t, a.stored_mode, a.stored_sign, hi, base.lm_head.weight, st_data.K,
                                      chunk=a.chunk)
            elif pairs:
                with torch.no_grad():
                    hs = {}

                    def hid(m):
                        if id(m) not in hs:
                            hs[id(m)] = hidden(m, ids, att)
                        return hs[id(m)]
                    terms = [(hid(teacher), wt, 1.0)]
                    for mp, mr in pairs:
                        terms += [(hid(mp), mp.lm_head.weight, 1.0), (hid(mr), mr.lm_head.weight, -1.0)]
                loss, n = loss_sum_delta(h, tm, ws, terms)
            else:
                if a.kind == "soft":
                    with torch.no_grad():
                        th = hidden(teacher, ids, att)
                loss, n = loss_sum(h, tm, ws, a.kind, th=th, wt=wt, labels=lab)
            (loss / a.tok_per_step).backward()
            got += n
            lsum += float(loss.detach())
        gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
        opt.step()
        sched.step()
        log["steps"].append({"step": step, "loss": lsum / got, "tokens": got, "grad_norm": gn, "lr": sched.get_last_lr()[0],
                             "epoch": epoch, "sec": round(time.time() - t0, 1)})
        if step % 10 == 0 or step == 1:
            print(json.dumps(log["steps"][-1]), flush=True)
        if step in ro_steps and step != a.steps:
            readout(step)
    readout(a.steps)
    save_student(student, a.init, os.path.join(a.out, "ckpt"))
    log["done"] = True
    json.dump(log, open(os.path.join(a.out, "train_log.json"), "w"), indent=1)
    print("saved", os.path.join(a.out, "ckpt"), flush=True)


if __name__ == "__main__":
    main()
