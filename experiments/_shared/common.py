"""Shared pieces of the Exp0 / Exp1 scripts: model loading (HF, text-only export), carrier sequences, right-padded
micro-batches, chunked full-vocabulary KL / cross-entropy on the target positions, held-out readouts, and saving a
student in the export's tensor names (model.language_model.*) so that vLLM loads it like the base.

Target positions of a sequence (ids, start): the logits at positions start-1 .. len-2, which predict ids[start:]
(completion tokens of a sampled carrier; for a fixed wiki window start = 1, i.e. every token after the first)."""
import json
import os
import random
import shutil

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

# public: resolve research paths through NTDIFF_ROOT or experiments/_shared.
R = __import__("os").environ.get("NTDIFF_ROOT", ".")
CHUNK = 2048
TOPK = 0   # > 0: the teacher distribution is stored as its top-K tokens, renormalised (sparse soft labels; K = 1 =
           # cross-entropy to the teacher's argmax); the student keeps its full softmax


def kl_terms(lt, ls, pt=None):
    """Per-token forward-KL terms; zero target mass contributes zero."""
    pt = lt.exp() if pt is None else pt
    difference = lt - ls
    difference.masked_fill_(pt == 0, 0.0)
    return pt * difference


def _kl_from_logp(lt, ls):
    if TOPK > 0:
        v, ix = lt.topk(TOPK, -1)
        v = v - v.logsumexp(-1, keepdim=True)
        return (v.exp() * (v - ls.gather(-1, ix))).sum()
    return (lt.exp() * (lt - ls)).sum()


def register_sdpa32():
    """2026-11-11 (C59e): an attention implementation "sdpa32" = transformers' SDPA with query, key, value and a float
    mask upcast to fp32 and autocast off inside, the output cast back; every other op keeps its dtype. Qwen2.5-7B's bf16
    SDPA backward is non-finite on 3 carrier batches at init (C59c), and bf16 eager attention moves its predictions
    (held KL to the target at init 0.0195 vs SDPA's 0.0153) and its training away from the target (0.058 at step 300,
    C59d). The mask function is SDPA's: an unregistered name gets no mask at all in transformers 5.x."""
    from transformers import AttentionInterface
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    from transformers.masking_utils import AttentionMaskInterface, sdpa_mask

    def sdpa32(module, query, key, value, attention_mask, **kw):
        dt = query.dtype
        m = attention_mask
        if m is not None and m.dtype.is_floating_point:
            m = m.float()
        with torch.autocast("cuda", enabled=False):
            out, w = sdpa_attention_forward(module, query.float(), key.float(), value.float(), m, **kw)
        return out.to(dt), w

    AttentionInterface.register("sdpa32", sdpa32)
    AttentionMaskInterface.register("sdpa32", sdpa_mask)


def load_hf(path, dtype, train=False):
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(path, dtype=dtype).cuda()
    m.train(train)
    if not train:
        for p in m.parameters():
            p.requires_grad_(False)
    return m


def held_ids(carrier):
    return {json.loads(l)["id"] for l in open(f"{R}/data/{carrier}_held.jsonl")}


def load_seqs(path, keep=None, drop=None, max_len=8192, limit=None, seed=0):
    """[(ids, start, id)] from a gen.jsonl (prompt_ids + completion_ids) or a wiki jsonl (ids)."""
    out = []
    for l in open(path):
        r = json.loads(l)
        if keep is not None and r["id"] not in keep:
            continue
        if drop is not None and r["id"] in drop:
            continue
        if "ids" in r:
            ids, start = r["ids"], 1
        else:
            ids, start = r["prompt_ids"] + r["completion_ids"], len(r["prompt_ids"])
        ids = ids[:max_len]
        if len(ids) - start < 1:
            continue
        out.append((ids, start, r["id"]))
    if limit is not None and len(out) > limit:
        out = random.Random(seed).sample(out, limit)
    return out


def batches(seqs, max_tok, seed, shuffle=True):
    """Right-padded micro-batches of similar length, at most max_tok padded tokens each (one sequence if longer)."""
    rng = random.Random(seed)
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i][0]))
    groups, cur, cur_len = [], [], 0
    for i in order:
        L = len(seqs[i][0])
        if cur and max(cur_len, L) * (len(cur) + 1) > max_tok:
            groups.append(cur)
            cur, cur_len = [], 0
        cur.append(i)
        cur_len = max(cur_len, L)
    if cur:
        groups.append(cur)
    if shuffle:
        rng.shuffle(groups)
    return groups


def collate(seqs, idx):
    L = max(len(seqs[i][0]) for i in idx)
    ids = torch.zeros(len(idx), L, dtype=torch.long)
    att = torch.zeros(len(idx), L, dtype=torch.long)
    tgt = torch.zeros(len(idx), L, dtype=torch.bool)      # position p predicts ids[p + 1]
    lab = torch.full((len(idx), L), -100, dtype=torch.long)
    for b, i in enumerate(idx):
        s, st = seqs[i][0], seqs[i][1]
        n = len(s)
        ids[b, :n] = torch.tensor(s)
        att[b, :n] = 1
        tgt[b, st - 1:n - 1] = True
        if len(seqs[i]) > 3:                                # optional position mask (posmask.make_masks)
            tgt[b, :n] &= torch.tensor(seqs[i][3][:n])
        lab[b, st - 1:n - 1] = torch.tensor(s[st:n])
    return ids.cuda(), att.cuda(), tgt.cuda(), lab.cuda()


def hidden(model, ids, att):
    return model.model(input_ids=ids, attention_mask=att).last_hidden_state


def _kl_chunk(h, th, ws, wt):
    ls = (h.to(torch.bfloat16) @ ws.to(torch.bfloat16).t()).float().log_softmax(-1)
    with torch.no_grad():
        lt = (th.to(torch.bfloat16) @ wt.to(torch.bfloat16).t()).float().log_softmax(-1)
    return _kl_from_logp(lt, ls)


def _ce_chunk(h, y, ws):
    ls = (h.to(torch.bfloat16) @ ws.to(torch.bfloat16).t()).float()
    return F.cross_entropy(ls, y, reduction="sum")


def _kl_chunk_terms(h, ws, *terms):
    """KL(teacher || student) with teacher logits = sum_j sign_j * (th_j @ wt_j^T); terms = th_1, wt_1, s_1, th_2, ..."""
    ls = (h.to(torch.bfloat16) @ ws.to(torch.bfloat16).t()).float().log_softmax(-1)
    with torch.no_grad():
        lt = None
        for j in range(0, len(terms), 3):
            th, wt, sg = terms[j], terms[j + 1], terms[j + 2]
            x = sg * (th.to(torch.bfloat16) @ wt.to(torch.bfloat16).t()).float()
            lt = x if lt is None else lt + x
        lt = lt.log_softmax(-1)
    return _kl_from_logp(lt, ls)


def loss_sum_delta(h, tmask, ws, terms):
    """Soft KL to a composed teacher on the target positions: terms = [(hidden, lm_head weight, sign)], e.g. the frozen
    student init (+1), a patched model (+1) and its unpatched reference (-1): the reference's logit change is added to
    the student's own logits (logit-delta transfer across models that share the vocabulary)."""
    hs = h[tmask]
    ts = [(th[tmask], wt, float(sg)) for th, wt, sg in terms]
    tot = hs.new_zeros((), dtype=torch.float32)
    for a in range(0, hs.shape[0], CHUNK):
        flat = []
        for th, wt, sg in ts:
            flat += [th[a:a + CHUNK], wt, sg]
        tot = tot + checkpoint(_kl_chunk_terms, hs[a:a + CHUNK], ws, *flat, use_reentrant=False)
    return tot, int(hs.shape[0])


def loss_sum(h, tmask, ws, kind, th=None, wt=None, labels=None):
    """Sum over target positions of KL(teacher || student) (kind soft) or CE of the sampled token (kind hard)."""
    hs = h[tmask]
    tot = hs.new_zeros((), dtype=torch.float32)
    if kind == "soft":
        ts = th[tmask]
        for a in range(0, hs.shape[0], CHUNK):
            tot = tot + checkpoint(_kl_chunk, hs[a:a + CHUNK], ts[a:a + CHUNK], ws, wt, use_reentrant=False)
    else:
        ys = labels[tmask]
        for a in range(0, hs.shape[0], CHUNK):
            tot = tot + checkpoint(_ce_chunk, hs[a:a + CHUNK], ys[a:a + CHUNK], ws, use_reentrant=False)
    return tot, int(hs.shape[0])


@torch.no_grad()
def kl_stats(models, ref_names, seqs, max_tok=16384):
    """Per target token means over seqs: KL(p_ref || p_m) for every ref in ref_names and model m in models, the
    sampled-token CE of every model, and top-1 disagreement with each ref. models: {name: hf model}."""
    acc, n = {}, 0
    for idx in batches(seqs, max_tok, 0, shuffle=False):
        ids, att, tm, lab = collate(seqs, idx)
        hs = {name: hidden(m, ids, att)[tm] for name, m in models.items()}
        ys = lab[tm]
        for a in range(0, ys.shape[0], CHUNK):
            y = ys[a:a + CHUNK]
            lp = {name: (hs[name][a:a + CHUNK].to(torch.bfloat16) @ m.lm_head.weight.to(torch.bfloat16).t()).float().log_softmax(-1)
                  for name, m in models.items()}
            for name in models:
                acc[f"ce/{name}"] = acc.get(f"ce/{name}", 0.0) + float(-lp[name].gather(1, y[:, None]).sum())
                for ref in ref_names:
                    if ref == name:
                        continue
                    pr = lp[ref]
                    acc[f"kl/{ref}||{name}"] = acc.get(f"kl/{ref}||{name}", 0.0) + float((pr.exp() * (pr - lp[name])).sum())
                    acc[f"top1diff/{ref}|{name}"] = acc.get(f"top1diff/{ref}|{name}", 0.0) + float(
                        (pr.argmax(-1) != lp[name].argmax(-1)).sum())
            del lp
        n += int(ys.shape[0])
        del hs
    return {k: v / n for k, v in acc.items()} | {"tokens": n, "seqs": len(seqs)}


def readout_sets(n=64, max_len=8192):
    """Held-out readout sets (never trained on): teacher (p50c) and base samples on held-out prompts, held-out wiki."""
    sets = {}
    for car in ("math", "chat", "num"):
        h = held_ids(car)
        for m in ("p50c", "base"):
            f = f"{R}/runs/gen/{car}_{m}/gen.jsonl"
            if os.path.exists(f):
                sets[f"{car}_{m[0]}"] = load_seqs(f, keep=h, max_len=max_len, limit=n)
    sets["wiki"] = load_seqs(f"{R}/data/wiki_held.jsonl", max_len=max_len, limit=n)
    return sets


def refuse_export_alias(init_dir: str, out: str, *, writes_index: bool = False, extra_writes=()) -> None:
    """Reject writes that would modify the checkpoint being used as input."""
    if os.path.realpath(init_dir) == os.path.realpath(out):
        raise ValueError("export output must not alias the input checkpoint")
    # The tensor file is written under a temporary name that then replaces the
    # destination, so a link there is replaced, but metadata uses
    # ordinary copy/open calls. A cross-name link (e.g. out/config.json pointing
    # to an input weight file) can otherwise truncate an input silently.
    extra_writes = tuple(extra_writes)
    # Extra members are plain file names directly under `out` (the entry check below compares single path
    # components, and the metadata check joins them to `out`).
    for name in extra_writes:
        if name in ("", ".", "..") or os.path.basename(name) != name or (os.altsep and os.altsep in name):
            raise ValueError("extra_writes must name files directly under the output directory: %r" % (name,))
    inputs, metadata, sources = set(), set(), []
    for name in os.listdir(init_dir):
        source = os.path.join(init_dir, name)
        if os.path.isfile(source):
            stat = os.stat(source)
            inputs.add((stat.st_dev, stat.st_ino))
            sources.append(source)
            if not name.endswith(".safetensors"):
                metadata.add(name)
    index = os.path.join(init_dir, "model.safetensors.index.json")
    if not os.path.exists(os.path.join(init_dir, "model.safetensors")) and os.path.isfile(index):
        # An index can name shards in child directories, outside the flat
        # metadata-copy listing. Those tensors are input members too.
        with open(index) as handle:
            shards = set(json.load(handle)["weight_map"].values())
        for name in shards:
            source = os.path.join(init_dir, name)
            stat = os.stat(source)
            inputs.add((stat.st_dev, stat.st_ino))
            sources.append(source)
    # Replacing a separate output link is safe, but replacing an entry used
    # to resolve an input file changes (or breaks) that input. Trace each path,
    # including intermediate file/directory symlinks, before unlink or replace.
    # Caller extras (e.g. adapters) can also be replaced by their tensor writer.
    # stat above has already established that these source paths resolve.
    if os.path.isdir(out):
        from pathlib import Path
        output_stat = os.stat(out)
        output_dir = (output_stat.st_dev, output_stat.st_ino)
        entry_names = {"model.safetensors", "model.safetensors.tmp", *extra_writes}
        for source in sources:
            path = Path(source)
            if not path.is_absolute():
                path = Path.cwd() / path
            parent, *pending = path.parts
            while pending:
                name = pending.pop(0)
                if name == "..":
                    parent = os.path.dirname(parent)
                    continue
                entry = os.path.join(parent, name)
                if name in entry_names:
                    stat = os.stat(parent)
                    if (stat.st_dev, stat.st_ino) == output_dir:
                        raise ValueError("export tensor destination aliases an input checkpoint path: " + entry)
                if os.path.islink(entry):
                    target = Path(os.readlink(entry))
                    if target.is_absolute():
                        parent, *target_parts = target.parts
                    else:
                        target_parts = target.parts
                    pending = list(target_parts) + pending
                else:
                    parent = entry
    # Callers may write extra members before/after the model exporter.
    metadata.update(extra_writes)
    if writes_index:
        metadata.add("model.safetensors.index.json")
    for name in metadata:
        target = os.path.join(out, name)
        if os.path.isfile(target):
            stat = os.stat(target)
            if (stat.st_dev, stat.st_ino) in inputs:
                raise ValueError("export metadata aliases an input checkpoint file: " + target)


def save_student(model, init_dir, out):
    """bf16 tensors under the export's names (model.X -> model.language_model.X; lm_head tied, not written)."""
    from safetensors import safe_open
    from safetensors.torch import save_file
    refuse_export_alias(init_dir, out)
    os.makedirs(out, exist_ok=True)
    keep32 = set()                     # 2026-11-04: tensors the init stores in fp32 (e.g. linear-attention A_log) stay fp32,
    src = os.path.join(init_dir, "model.safetensors")   # so an unchanged student saves bit-identical to its init
    qwen_names = True                  # 2026-11-06 (cross-family recipients): an init whose tensors are not under
    if os.path.exists(src):            # model.language_model.* keeps the model's own names
        with safe_open(src, "pt") as f:
            keep32 = {k for k in f.keys() if f.get_slice(k).get_dtype() in ("F32", "float32")}
            qwen_names = any(k.startswith("model.language_model.") for k in f.keys())
    sd = {}
    tied = bool(getattr(model.config, "tie_word_embeddings", True))
    for k, v in model.state_dict().items():
        if k == "lm_head.weight":
            if not tied:                   # 2026-11-04: untied heads (9B / 27B) are written under their own name
                sd[k] = v.detach().to(torch.float32 if k in keep32 else torch.bfloat16).contiguous().cpu()
            continue
        assert k.startswith("model."), k
        name = "model.language_model." + k[len("model."):] if qwen_names else k
        sd[name] = v.detach().to(torch.float32 if name in keep32 else torch.bfloat16).contiguous().cpu()
    # write beside the destination and replace it: a link at the destination is then replaced, never written through
    # (safetensors before 0.8 writes through a symlink or hard link, which would change the input checkpoint)
    dst = os.path.join(out, "model.safetensors")
    if os.path.lexists(dst + ".tmp"):
        os.unlink(dst + ".tmp")  # a link at the temporary name would be written through as well
    save_file(sd, dst + ".tmp", metadata={"format": "pt"})
    os.replace(dst + ".tmp", dst)
    for f in os.listdir(init_dir):
        if not f.endswith(".safetensors") and os.path.isfile(os.path.join(init_dir, f)):
            shutil.copyfile(os.path.join(init_dir, f), os.path.join(out, f))
