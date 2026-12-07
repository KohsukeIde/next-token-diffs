"""Fit rotations of per-next-token log-likelihood gradients, not residual states.

psi is the gradient of the SUM of all valid next-token log likelihoods: a
position includes its own prediction and later predictions attending to it.
The loss includes prompt positions too; skip-first filters accumulated vectors,
not the likelihood. J averages use each tokenizer's own positions independently.
The source token budget limits accumulated positions; full sequences provide
context (as in rdiff_apply). For a partial final sequence the recipient budget
ends at the same decoded character boundary. State fitting uses paired positions
and excludes selected sequence indices j % 10 == 9, exactly as rdiff_apply/limit.
State coordinates follow rdiff_apply's default hidden_states, without --raw-states.
The current rdiff_limit instead uses raw block outputs, which differ at the final
layer only; comparison to that script requires non-final layers on both sides.

Both models start in bf16. A nonfinite bf16 psi triggers the explicitly requested
fp32 retry: detach/cast the selected residual and convert the upper stack, final
norm and readout to fp32, restoring the original dtypes afterwards. Every accepted psi is finite.
The last layer's hidden_states entry is post-final-norm in HF; there the leaf is
attached after that norm, matching hidden_states[l+1], not the raw block output.

basis.npz: plain and matched = k_fwd RJ U; matched_diag and matched_scale =
k_fwd Rfwd U. All four keys are required by rdiff_apply_b.load_bases.

2026-12-04, --seed-diff DIR (the diff file of --src-file): contrast seeds. The word fit above sees only words that
occur as next tokens in the text. An edit can move words the text hardly contains (the rule's text is the unedited
model's: " Hindi" and " Armenian" never reach --min-count, and the rule moved for " German" and " Spanish" only).
A seed is a stored position where the edit raises one token's probability by at least --seed-gain and lowers
another: psi_seed = d[log p(raised | x) - log p(lowered | x)] / d h at that position (the softmax normaliser
cancels, so seed rows are not centred), in the unedited source and the unedited recipient. Seeds are averaged per
(raised, lowered) token pair over the FIT sequences (j % 10 != 9; pairs with >= --seed-min-count positions) and
enter the Procrustes sum with a total weight of --seed-weights times the generic words' total weight. For every
weight w the file basis_seed<w>.npz has basis.npz's layout with RJ replaced by the seeded map; basis.npz and
jmap.npz are unchanged. jfit.json reports per pair the seed pairs and, for every map, the seed cosine on the FIT
sequences' means and on the HELD sequences' means (other positions of the same pairs), with the split of each cosine
into what the map's image can hold of the recipient's direction (ceiling) and the agreement inside it (overlap):
cosine = overlap * ceiling per row (the identity metabasis uses for exchange rates; github.com/LuxiaSL/metabasis).
"""
import argparse
import json
import time
from contextlib import contextmanager
from pathlib import Path
import numpy as np

BASIS_LAYOUT = {'plain': 'k_fwd * RJ @ U', 'matched': 'k_fwd * RJ @ U',
                'matched_diag': 'k_fwd * Rfwd @ U', 'matched_scale': 'k_fwd * Rfwd @ U'}
RESULT_KEYS = {'args', 'sha256', 'pairs', 'words', 'gradient_dtype', 'basis_layout', 'seconds'}


class WordSums:
    def __init__(self, width):
        assert width > 0
        self.width, self.sums, self.counts = width, {}, {}

    def add(self, words, psi):
        psi = np.asarray(psi, dtype=np.float64)
        assert psi.shape == (len(words), self.width) and np.isfinite(psi).all()
        for word, vector in zip(words, psi):
            if word is None:
                continue
            if word not in self.sums:
                self.sums[word] = np.zeros(self.width, dtype=np.float64)
                self.counts[word] = 0
            self.sums[word] += vector
            self.counts[word] += 1


def shared_means(src, rec, min_count):
    assert min_count > 0
    words = sorted(w for w in src.counts if src.counts[w] >= min_count and rec.counts.get(w, 0) >= min_count)
    assert words, 'no shared words above min-count'
    return words, np.stack([src.sums[w] / src.counts[w] for w in words]), np.stack([rec.sums[w] / rec.counts[w] for w in words])


def unit_rows(x):
    x = np.asarray(x, dtype=np.float64)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    assert np.isfinite(x).all() and np.all(norms > 0), 'undefined zero-row cosine'
    return x / norms


def fit_j(x, y, fit):
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    assert x.ndim == y.ndim == 2 and len(x) == len(y) and y.shape[1] >= x.shape[1]
    assert len(fit) > x.shape[1], 'too few FIT words for an identifiable centred map'
    mx, my = x[fit].mean(0), y[fit].mean(0)
    a, b = unit_rows(x[fit] - mx), unit_rows(y[fit] - my)
    assert np.linalg.matrix_rank(a) == x.shape[1]
    u, _, vh = np.linalg.svd(b.T @ a, full_matrices=False)
    return u @ vh, mx, my


def mean_cosine(x, y, R):
    return float(np.mean(np.sum(unit_rows(x @ R.T) * unit_rows(y), axis=1)))


def carry_split(x, y, R):
    """Mean cosine of rows R x against y, with its split: ceiling = |R^T y_unit| (the share of the recipient's
    direction inside the map's image), overlap = cos(x, R^T y) inside the image. Per row cosine = overlap * ceiling."""
    xu, yu = unit_rows(x), unit_rows(y)
    back = yu @ R                                  # R^T y_unit, rows [n, d_s]
    ceiling = np.linalg.norm(back, axis=1)
    assert np.all(ceiling > 0)
    overlap = np.sum(xu * back, axis=1) / ceiling
    cosine = np.sum((xu @ R.T) * yu, axis=1)
    assert np.allclose(cosine, overlap * ceiling, atol=1e-8)
    return dict(cosine=float(cosine.mean()), ceiling=float(ceiling.mean()), overlap=float(overlap.mean()), rows=int(len(xu)))


def fit_j_seeded(x, y, fit, mx, my, xs, ys, weight):
    """fit_j's rotation with extra seed rows. Generic rows are centred by fit_j's means and unit-normalised; seed rows
    (contrast directions) are unit-normalised and not centred. The seed rows together weigh `weight` times the generic
    rows together."""
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    xs, ys = np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64)
    assert xs.ndim == ys.ndim == 2 and len(xs) == len(ys) > 0 and xs.shape[1] == x.shape[1] and ys.shape[1] == y.shape[1]
    assert np.isfinite(weight) and weight > 0
    a, b = unit_rows(x[fit] - mx), unit_rows(y[fit] - my)
    sa, sb = unit_rows(xs), unit_rows(ys)
    u, _, vh = np.linalg.svd(b.T @ a + (weight * len(a) / len(sa)) * (sb.T @ sa), full_matrices=False)
    return u @ vh


def seed_positions(lab_ids, lp_e, lp_b, offset, starts, lengths, stops, skip_first, gain, per_seq):
    """Contrast seeds of a diff file. Row k of sequence i is the prediction made at position starts[i] - 1 + k.
    A seed: a stored position p with skip_first <= p < stops[i] where the edit raises one token's probability by at
    least `gain` and lowers another's by at least gain / 2. Per sequence the `per_seq` strongest are kept.
    Returns [(i, p, raised, lowered, gain)] sorted by sequence and position."""
    assert lab_ids.ndim == 2 and lab_ids.shape == lp_e.shape == lp_b.shape
    assert len(offset) == len(starts) + 1 == len(lengths) + 1 == len(stops) + 1 and gain > 0 and per_seq > 0
    out = []
    for i, (start, n, stop) in enumerate(zip(starts, lengths, stops)):
        r0, r1 = int(offset[i]), int(offset[i + 1])
        assert r1 - r0 == n - start, 'diff rows do not match the sequence'
        if r1 == r0:
            continue
        ids = lab_ids[r0:r1]
        valid = ids >= 0
        d = np.where(valid, np.exp(lp_e[r0:r1].astype(np.float64)) - np.exp(lp_b[r0:r1].astype(np.float64)), 0.)
        up, down = d.argmax(1), d.argmin(1)
        rows = np.arange(r1 - r0)
        g, loss = d[rows, up], -d[rows, down]
        pos = start - 1 + rows
        ok = (g >= gain) & (loss >= gain / 2) & (pos >= skip_first) & (pos < stop) & (up != down)
        cand = sorted(((float(g[k]), int(pos[k]), int(ids[k, up[k]]), int(ids[k, down[k]])) for k in np.flatnonzero(ok)),
                      key=lambda c: (-c[0], c[1]))[:per_seq]
        out.extend((i, p, u, w, gg) for gg, p, u, w in sorted(cand, key=lambda c: c[1]))
    return out


def overlaps(a, b):
    assert a.shape == b.shape and a.ndim == 2
    product = a.T @ b
    return dict(image=float(np.square(product).sum() / a.shape[1]),
                diagonal=float(np.abs(np.diag(product)).mean()))


def parse_pairs(value):
    pairs = [tuple(map(int, p.split(':'))) for p in value.split('+')]
    assert pairs and all(len(p) == 2 and min(p) >= 0 for p in pairs)
    assert all(a[1] < b[1] for a, b in zip(pairs, pairs[1:])), 'recipient layers must increase'
    return pairs


def write_results(out, pairs, maps, report, bases=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    assert set(report) == RESULT_KEYS
    names = ['jmap.npz', 'jfit.json', 'basis.npz']
    assert all(not (out / n).exists() for n in names), 'refusing to overwrite results'
    arrays = {'pairs': np.asarray(pairs, dtype=np.int64)}
    for s, t in pairs:
        RJ, Rfwd, k = maps[s, t]
        assert RJ.shape == Rfwd.shape and RJ.ndim == 2
        for key, R in (('RJ', RJ), ('Rfwd', Rfwd)):
            assert np.isfinite(R).all() and np.allclose(R.T @ R, np.eye(R.shape[1]), atol=1e-5)
            arrays[f'{key}_{s}_{t}'] = R.astype(np.float32)
        assert np.isfinite(k) and k > 0
        arrays[f'k_{s}_{t}'] = np.asarray(k, dtype=np.float64)
    if bases is not None:
        assert set(bases) == {f'{key}_{s}_{t}' for s, t in pairs for key in BASIS_LAYOUT}
        bases = {key: np.asarray(value, dtype=np.float32) for key, value in bases.items()}
        assert all(v.ndim == 2 and np.isfinite(v).all() for v in bases.values())
    payload = json.dumps(report, indent=2, allow_nan=False)
    with (out / 'jmap.npz').open('xb') as f:
        np.savez(f, **arrays)
    if bases is not None:
        with (out / 'basis.npz').open('xb') as f:
            np.savez(f, pairs=arrays['pairs'], **bases)
    with (out / 'jfit.json').open('x') as f:
        f.write(payload)


def token_words(st, rt, same):
    if same:
        return ({i: i for i in st.get_vocab().values()}, {i: i for i in rt.get_vocab().values()})
    def vocabulary(tok):
        special = set(tok.all_special_ids)
        return {i: tok.decode([i]) for i in set(tok.get_vocab().values()) if i not in special and tok.decode([i])}
    sv, rv = vocabulary(st), vocabulary(rt)
    common = set(sv.values()) & set(rv.values())
    assert common, 'no common single-token strings'
    return ({i: w for i, w in sv.items() if w in common}, {i: w for i, w in rv.items() if w in common})



@contextmanager
def temporary_fp32(modules):
    """Cast an upper stack for one readout, then restore each tensor's dtype and aliases.

    Ordinary fp16/bf16/fp32 values round-trip exactly through fp32. Preserve data
    for fp64 tensors, whose conversion is lossy. Record owning slots as Module
    conversions can replace buffer (and, with PyTorch conversion flags, parameter)
    objects. This also restores state if a cast or the readout raises.
    """
    import torch
    slots, seen, tensors = [], set(), {}
    for root in modules:
        for owner in root.modules():
            if id(owner) in seen:
                continue
            seen.add(id(owner))
            for attr in ('_parameters', '_buffers'):
                for name, tensor in getattr(owner, attr).items():
                    if tensor is None or not tensor.is_floating_point():
                        continue
                    slots.append((owner, attr, name, tensor))
                    tensors.setdefault(id(tensor), (tensor.dtype,
                        tensor.data if tensor.dtype == torch.float64 else None))
    try:
        for module in modules:
            module.float()
        # Buffer conversion can duplicate aliases; optional PyTorch conversion
        # flags can do the same to parameters. Rebind shared slots before use.
        converted = {}
        for owner, attr, name, original in slots:
            converted.setdefault(id(original), getattr(owner, attr)[name])
            getattr(owner, attr)[name] = converted[id(original)]
        yield
    finally:
        restored = set()
        for owner, attr, name, original in slots:
            if id(original) not in restored:
                dtype, exact_data = tensors[id(original)]
                current = getattr(owner, attr)[name]
                original.data = exact_data if exact_data is not None else current.data.to(dtype=dtype)
                restored.add(id(original))
            getattr(owner, attr)[name] = original


def gradient_batch(model, layer, ids, att, fp32=False):
    """One upper-stack backward; chunk the readout to bound vocabulary memory."""
    import torch
    assert not any(p.requires_grad for p in model.parameters())
    assert 0 <= layer < len(model.model.layers)
    last = layer == len(model.model.layers) - 1
    boundary = model.model.norm if last else model.model.layers[layer]
    # 2026-12-04 (review of the seed code): with tied embeddings lm_head.float() would also cast the input embedding,
    # and the fp32 retry's forward would meet bf16 lower layers. A tied head stays in its dtype; its input is cast.
    tied = model.get_input_embeddings().weight is model.lm_head.weight
    upper = list(model.model.layers[layer + 1:]) + [model.model.norm] + ([] if tied else [model.lm_head])
    with temporary_fp32(upper if fp32 else []):
        old_grad = torch.is_grad_enabled()
        leaf = []
        def hook(module, args, output):
            h = output[0] if isinstance(output, tuple) else output
            h = h.detach().float() if fp32 else h.detach()
            h.requires_grad_(True)
            leaf.append(h)
            torch.set_grad_enabled(True)
            return (h,) + output[1:] if isinstance(output, tuple) else h
        if fp32:
            # The last-layer leaf is after norm: its norm input must also be fp32.
            pre = model.model.norm.register_forward_pre_hook(lambda m, args: (args[0].float(),)) if last else None
        else:
            pre = None
        handle = boundary.register_forward_hook(hook)
        try:
            torch.set_grad_enabled(False)
            h = model.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state
            assert len(leaf) == 1 and h.requires_grad
            valid = att[:, :-1].bool() & att[:, 1:].bool()
            b, p = valid.nonzero(as_tuple=True)
            dh = torch.zeros_like(h)
            for start in range(0, len(b), 128):
                bb, pp = b[start:start+128], p[start:start+128]
                z = h[bb, pp].detach().requires_grad_(True)
                logits = model.lm_head(z.to(model.lm_head.weight.dtype)).float()
                loss = logits.log_softmax(-1).gather(1, ids[bb, pp+1, None]).sum()
                dh[bb, pp] = torch.autograd.grad(loss, z)[0]
            h.backward(dh)
            psi = leaf[0].grad
            assert psi is not None
            finite = bool(torch.isfinite(psi).all())
            return psi.detach().float().cpu().numpy() if finite else None
        finally:
            handle.remove()
            if pre is not None:
                pre.remove()
            torch.set_grad_enabled(old_grad)


def collect_words(model, layer, seqs, limits, words, max_tok, skip_first):
    from common import batches, collate
    stats = WordSums(model.config.hidden_size)
    dtypes = {'bfloat16': 0, 'float32': 0}
    for idx in batches(seqs, max_tok, 0, shuffle=False):
        ids, att, _, _ = collate(seqs, idx)
        psi = gradient_batch(model, layer, ids, att)
        dtype = 'bfloat16'
        if psi is None:
            print('nonfinite bf16 psi: retry fp32', layer, idx, flush=True)
            psi = gradient_batch(model, layer, ids, att, fp32=True)
            dtype = 'float32'
        assert psi is not None and np.isfinite(psi).all(), 'nonfinite psi after fp32 retry'
        dtypes[dtype] += 1
        for b, q in enumerate(idx):
            stop = min(limits[q], len(seqs[q][0]) - 1)
            pos = np.arange(min(skip_first, stop), stop)
            stats.add([words.get(seqs[q][0][p+1]) for p in pos], psi[b, pos])
    return stats, dtypes


def seed_gradients(model, layer, seqs, seeds, max_tok):
    """d[logit(raised) - logit(lowered)] / d h_layer at each seed's own position (the difference of two logits is the
    difference of their log-probabilities). One forward per batch; one backward per round, each round holding at most
    one seed per sequence, so a seed's gradient at its own position has no term from another seed.
    seeds: [(i, p, raised, lowered, gain)] with i indexing seqs. Returns float64 [len(seeds), d]."""
    import torch
    from common import batches, collate
    assert not any(p.requires_grad for p in model.parameters())
    last = layer == len(model.model.layers) - 1
    boundary = model.model.norm if last else model.model.layers[layer]
    by_seq = {}
    for n, (i, p, up, down, _) in enumerate(seeds):
        by_seq.setdefault(i, []).append((n, p, up, down))
    out = np.full((len(seeds), model.config.hidden_size), np.nan, dtype=np.float64)
    have = sorted(by_seq)
    sub = [seqs[i] for i in have]

    tied = model.get_input_embeddings().weight is model.lm_head.weight

    def run(idx, fp32):
        upper = list(model.model.layers[layer + 1:]) + [model.model.norm] + ([] if tied else [model.lm_head])
        with temporary_fp32(upper if fp32 else []):
            leaf = []
            def hook(module, args, output):
                h = output[0] if isinstance(output, tuple) else output
                h = h.detach().float() if fp32 else h.detach()
                h.requires_grad_(True)
                leaf.append(h)
                torch.set_grad_enabled(True)
                return (h,) + output[1:] if isinstance(output, tuple) else h
            old_grad = torch.is_grad_enabled()
            pre = None
            if fp32:
                pre = model.model.norm.register_forward_pre_hook(lambda m, args: (args[0].float(),)) if last else None
            handle = boundary.register_forward_hook(hook)
            got = {}
            try:
                torch.set_grad_enabled(False)
                ids, att, _, _ = collate(sub, idx)
                h = model.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state
                assert len(leaf) == 1 and h.requires_grad
                rounds = max(len(by_seq[have[q]]) for q in idx)
                for r in range(rounds):
                    rows = [(b, *by_seq[have[q]][r]) for b, q in enumerate(idx) if r < len(by_seq[have[q]])]
                    bb = torch.tensor([x[0] for x in rows], device=h.device)
                    pp = torch.tensor([x[2] for x in rows], device=h.device)
                    up = torch.tensor([x[3] for x in rows], device=h.device)
                    down = torch.tensor([x[4] for x in rows], device=h.device)
                    assert bool((att[bb, pp] == 1).all())
                    z = h[bb, pp].detach().requires_grad_(True)
                    logits = model.lm_head(z.to(model.lm_head.weight.dtype)).float()
                    ar = torch.arange(len(rows), device=h.device)
                    dz = torch.autograd.grad((logits[ar, up] - logits[ar, down]).sum(), z)[0]
                    dh = torch.zeros_like(h)
                    dh[bb, pp] = dz.to(dh.dtype)
                    g = torch.autograd.grad(h, leaf[0], grad_outputs=dh, retain_graph=r < rounds - 1)[0][bb, pp]
                    if not bool(torch.isfinite(g).all()):
                        return None
                    g = g.detach().double().cpu().numpy()
                    for k, x in enumerate(rows):
                        got[x[1]] = g[k]
                return got
            finally:
                handle.remove()
                if pre is not None:
                    pre.remove()
                torch.set_grad_enabled(old_grad)

    retried = 0
    for idx in batches(sub, max_tok, 0, shuffle=False):
        got = run(idx, False)
        if got is None:
            retried += 1
            got = run(idx, True)
        assert got is not None, 'nonfinite seed gradient after fp32 retry'
        for n, v in got.items():
            out[n] = v
    assert np.isfinite(out).all(), 'a seed has no gradient'
    return out, retried


def cross_seeds(seeds, aligned, src_words, rec_words):
    """Seeds of the source tokenizer carried to a recipient with another tokenizer.
    aligned[i] = (source positions, recipient positions) whose prefixes end at the same character; src_words and
    rec_words map a token id to its string for the strings both vocabularies hold as one token (token_words).
    Returns (kept source seeds, recipient seeds) of equal length and order; a recipient seed is
    (i, recipient position, recipient id of the raised string, recipient id of the lowered string, gain)."""
    back = {}
    for token in sorted(rec_words):                 # a string held by two recipient tokens: the lowest id
        back.setdefault(rec_words[token], token)
    kept, carried = [], []
    for i, p, up, down, gain in seeds:
        sp, rp = aligned[i]
        k = int(np.searchsorted(sp, p))
        if k == len(sp) or sp[k] != p or up not in src_words or down not in src_words:
            continue
        u, d = back.get(src_words[up]), back.get(src_words[down])
        if u is None or d is None:
            continue
        kept.append((i, p, up, down, gain))
        carried.append((i, int(rp[k]), int(u), int(d), gain))
    return kept, carried


def seed_means(seeds, grads, held_of):
    """Per (raised, lowered) pair: mean gradient over the FIT sequences' seeds and over the HELD sequences' seeds."""
    sums = {}
    for (i, _, up, down, _), g in zip(seeds, grads):
        slot = sums.setdefault((up, down), [np.zeros(grads.shape[1]), 0, np.zeros(grads.shape[1]), 0])
        k = 2 if held_of(i) else 0
        slot[k] += g
        slot[k + 1] += 1
    return sums


def state_fit(src, rec, s, t, seqs, rseqs, aligned, max_tok):
    import torch
    from common import batches, collate
    from rot_common import procrustes
    ds, dt = src.config.hidden_size, rec.config.hidden_size
    sx, sy = [torch.zeros(d, dtype=torch.float64, device='cuda') for d in (ds, dt)]
    C = torch.zeros(dt, ds, dtype=torch.float64, device='cuda')
    n, xx, yy = 0, 0., 0.
    fit = [j for j in range(len(seqs)) if j % 10 != 9]
    sub, rsub = [seqs[j] for j in fit], [rseqs[j] for j in fit]
    sizes = [(range(max(len(x[0]), len(y[0]))),) for x, y in zip(sub, rsub)]
    with torch.no_grad():
        for idx in batches(sizes, max_tok, 0, shuffle=False):
            bi, si, ri = [], [], []
            for b, q in enumerate(idx):
                sp, rp = aligned[fit[q]]
                bi.extend([b] * len(sp)); si.extend(sp); ri.extend(rp)
            if not bi:
                continue
            b, sp, rp = [torch.tensor(v, device='cuda', dtype=torch.long) for v in (bi, si, ri)]
            ids, att, _, _ = collate(sub, idx)
            x = src.model(input_ids=ids, attention_mask=att, output_hidden_states=True, use_cache=False).hidden_states[s+1][b, sp].double()
            ids, att, _, _ = collate(rsub, idx)
            y = rec.model(input_ids=ids, attention_mask=att, output_hidden_states=True, use_cache=False).hidden_states[t+1][b, rp].double()
            n += len(x); sx += x.sum(0); sy += y.sum(0)
            xx += float(x.square().sum()); yy += float(y.square().sum()); C.addmm_(y.T, x)
        R, k, _, _ = procrustes(n, sx, sy, C, xx, yy)
        C -= torch.outer(sy, sx) / n
        ex, ey = xx - float(sx.square().sum()) / n, yy - float(sy.square().sum()) / n
        return R.cpu().numpy(), float(k), C.cpu().numpy(), ex, ey, n


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('src', 'rec', 'src-file', 'pairs', 'out'):
        p.add_argument('--' + key, required=True)
    p.add_argument('--rec-file')
    for key, default in [('max-tokens', 200000), ('min-count', 20), ('skip-first', 16), ('max-tok', 4096), ('seed', 0)]:
        p.add_argument('--' + key, type=int, default=default)
    p.add_argument('--held-frac', type=float, default=.2)
    p.add_argument('--rdiff')
    p.add_argument('--rank', type=int)
    p.add_argument('--seed-diff')
    p.add_argument('--seed-gain', type=float, default=.1)
    p.add_argument('--seed-per-seq', type=int, default=4)
    p.add_argument('--seed-min-count', type=int, default=3)
    p.add_argument('--seed-weights', default='1')
    # 2026-12-04: --seq-stride N takes every N-th sequence of the file before the token budget. The budget alone takes
    # a prefix, and the rule's file is ordered by language group: its first 400,000 tokens hold the French and Russian
    # speakers only, so no fit before today saw a Dutch or an English speaker's text.
    p.add_argument('--seq-stride', type=int, default=1)
    # --seq-offset K starts the stride at sequence K (2026-12-04 evening: a second, disjoint fit from the other half).
    p.add_argument('--seq-offset', type=int, default=0)
    # --seed-skip-first: seeds may start earlier than the generic fit's --skip-first. The first positions are left out
    # of the generic fit because their states can have very large norms; a seed row is a unit-normalised gradient, and
    # the edit's clearest swaps come early (the rule's first statement of a person's language is within the first 16
    # tokens of a raw-form text).
    p.add_argument('--seed-skip-first', type=int)
    a = p.parse_args()
    assert a.seq_stride > 0 and 0 <= a.seq_offset < a.seq_stride
    seed_skip = a.skip_first if a.seed_skip_first is None else a.seed_skip_first
    assert seed_skip >= 0
    seed_weights = [float(w) for w in a.seed_weights.split('+')]
    assert len(set(seed_weights)) == len(seed_weights) and all(np.isfinite(w) and w > 0 for w in seed_weights)
    assert a.seed_gain > 0 and a.seed_per_seq > 0 and a.seed_min_count > 0
    assert a.max_tokens > 0 and a.min_count > 0 and a.skip_first >= 0 and a.max_tok > 0
    assert 0 < a.held_frac < 1 and (a.rdiff is None) == (a.rank is None)
    assert a.rank is None or a.rank > 0
    pairs = parse_pairs(a.pairs)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    assert all(not (out / n).exists() for n in ('jfit.json', 'jmap.npz', 'basis.npz'))
    assert all(not (out / f'basis_seed{w:g}.npz').exists() for w in seed_weights)
    assert a.seed_diff is None or a.rdiff is not None, '--seed-diff needs --rdiff'
    import torch
    from transformers import AutoTokenizer
    from common import load_hf
    from rdiff_write import same_tokenizer, read_sequences, selected_sequences
    from rot_xcommon import checkpoint_hash, paired_texts, align_pairs, assert_file_order
    from stamp_file import sha256
    assert torch.cuda.is_available()
    start = time.monotonic()
    hashes = dict(src_base=checkpoint_hash(a.src), rec=checkpoint_hash(a.rec),
                  src_seqs=sha256(str(Path(a.src_file) / 'seqs.jsonl')),
                  rec_seqs=sha256(str(Path(a.rec_file or a.src_file) / 'seqs.jsonl')))
    src, rec = load_hf(a.src, torch.bfloat16), load_hf(a.rec, torch.bfloat16)
    assert rec.config.hidden_size >= src.config.hidden_size
    assert all(s < len(src.model.layers) and t < len(rec.model.layers) for s, t in pairs)
    st, rt = [AutoTokenizer.from_pretrained(path, local_files_only=True) for path in (a.src, a.rec)]
    # Decide explicitly from vocabularies; never catch a tokenizer validation failure.
    same = st.get_vocab() == rt.get_vocab()
    if same:
        same_tokenizer(a.src, a.rec, src.lm_head.weight.shape[0], rec.lm_head.weight.shape[0])
    else:
        assert a.rec_file, 'different tokenizers require --rec-file'
    seqs = read_sequences(a.src_file, src.lm_head.weight.shape[0])
    rseqs = read_sequences(a.rec_file or a.src_file, rec.lm_head.weight.shape[0])
    assert_file_order(seqs, rseqs)
    cand = np.arange(a.seq_offset, len(seqs), a.seq_stride)
    sel, offset = selected_sequences([seqs[i] for i in cand], a.max_tokens)
    indices = cand[sel]
    seqs, rseqs = [seqs[i] for i in indices], [rseqs[i] for i in indices]
    limits, rlimits, aligned, seed_aligned = np.diff(offset), [], {}, {}
    for j, (sq, rq, n) in enumerate(zip(seqs, rseqs, limits)):
        if same:
            assert sq[0] == rq[0]
            sp = np.arange(min(a.skip_first, n), n)
            aligned[j] = sp, sp
            rlimits.append(int(n))
        else:
            _, _, sb, rb = paired_texts(st, rt, sq[0], rq[0])
            sp, rp = align_pairs(sb, rb, a.skip_first)
            aligned[j] = sp[sp < n], rp[sp < n]
            if a.seed_diff:
                sp, rp = align_pairs(sb, rb, seed_skip)
                seed_aligned[j] = sp[sp < n], rp[sp < n]
            assert sb[n] is not None, 'budget cuts an undecodable source prefix'
            # Count an actual prefix; undefined intermediate boundaries must not shift indices.
            valid = [i + 1 for i, v in enumerate(rb[1:]) if v is not None and v <= sb[n]]
            rlimits.append(max(valid, default=0))
    sw, rw = token_words(st, rt, same)
    seeds = rseeds = None
    if a.seed_diff:
        sd = Path(a.seed_diff)
        hashes.update(seed_seqs=sha256(str(sd / 'seqs.jsonl')), seed_labels=sha256(str(sd / 'labels.npz')))
        assert hashes['seed_seqs'] == hashes['src_seqs'], '--seed-diff must hold the sequences of --src-file'
        with np.load(sd / 'labels.npz', allow_pickle=False) as z:
            lab = {key: z[key] for key in ('ids', 'lp_e', 'lp_b', 'offset')}
        full = read_sequences(a.seed_diff, src.lm_head.weight.shape[0])
        assert len(lab['offset']) == len(full) + 1 and lab['offset'][-1] == len(lab['ids'])
        sel_off = np.r_[0, np.cumsum([lab['offset'][i + 1] - lab['offset'][i] for i in indices])].astype(np.int64)
        rows = np.concatenate([np.arange(lab['offset'][i], lab['offset'][i + 1]) for i in indices])
        stops = [min(int(n), len(q[0]) - 1) for q, n in zip(seqs, limits)]
        seeds = seed_positions(lab['ids'][rows], lab['lp_e'][rows], lab['lp_b'][rows], sel_off, [q[1] for q in seqs],
                               [len(q[0]) for q in seqs], stops, seed_skip, a.seed_gain, a.seed_per_seq)
        del lab, full, rows
        assert seeds, 'the diff file has no seed position (lower --seed-gain)'
        found = len(seeds)
        if same:
            rseeds = seeds
        else:
            # 2026-12-04: another tokenizer. A seed is kept when its position has a paired recipient position (both
            # prefixes end at the same character) and both of its tokens are single tokens with the same string in the
            # recipient's vocabulary; the recipient's seed uses that position and those tokens.
            seeds, rseeds = cross_seeds(seeds, seed_aligned, sw, rw)
            assert seeds, 'no seed survives the pairing with the recipient tokenizer'
        print('seeds', len(seeds), 'of', found, 'positions in', len({x[0] for x in seeds}), 'sequences;',
              len({(x[2], x[3]) for x in seeds}), 'token pairs', flush=True)
    rd = None
    if a.rdiff:
        rdpath = Path(a.rdiff)
        meta = json.loads((rdpath / 'rdiff.json').read_text())
        hashes.update(rdiff=sha256(str(rdpath / 'rdiff.npz')), rdiff_json=sha256(str(rdpath / 'rdiff.json')))
        assert meta['sha256']['base'] == hashes['src_base'] and meta['sha256']['seqs'] == hashes['src_seqs']
        assert meta['sha256']['rdiff'] == hashes['rdiff']
        with np.load(rdpath / 'rdiff.npz', allow_pickle=False) as z:
            rd = {k: z[k] for k in z.files if k == 'layers' or k.startswith('U_')}
    maps, reports, counts, dtypes = {}, {}, {}, {}
    bases = {} if rd is not None else None
    seed_bases = {}
    for s, t in pairs:
        xs, xd = collect_words(src, s, seqs, limits, sw, a.max_tok, a.skip_first)
        ys, yd = collect_words(rec, t, rseqs, rlimits, rw, a.max_tok, a.skip_first)
        words, x, y = shared_means(xs, ys, a.min_count)
        print('pair', s, t, 'shared words with enough positions:', len(words), 'need', 2 * x.shape[1], flush=True)
        assert len(words) >= 2 * x.shape[1], 'need at least 2*d_s shared words (raise --max-tokens or lower --min-count)'
        counts[f'{s}:{t}'] = dict(number=len(words), words=words, src=[xs.counts[w] for w in words], rec=[ys.counts[w] for w in words])
        del xs, ys
        rng = np.random.default_rng(a.seed)
        order = rng.permutation(len(words))
        nh = max(1, int(len(words) * a.held_frac))
        held, fit = order[:nh], order[nh:]
        RJ, mx, my = fit_j(x, y, fit)
        Rfwd, k, C, ex, ey, n = state_fit(src, rec, s, t, seqs, rseqs, aligned, a.max_tok)
        candidates = dict(RJ=RJ, Rfwd=Rfwd)
        for i in range(3):
            candidates[f'random_{i}'] = np.linalg.qr(rng.normal(size=RJ.shape))[0]
        scores = {name: dict(word_cosine={split: mean_cosine(x[ix]-mx, y[ix]-my, R) for split, ix in [('FIT', fit), ('HELD', held)]},
                             held_split=carry_split(x[held]-mx, y[held]-my, R),
                             state_rho=float(np.sum(R*C) / np.sqrt(ex*ey))) for name, R in candidates.items()}
        report = dict(scores=scores, overlap=overlaps(RJ, Rfwd), scale=k, fit_tokens=n,
                      fit_words=len(fit), held_words=len(held), fit_indices=fit.tolist(), held_indices=held.tolist())
        seeded = {}
        if seeds is not None:
            gs, retry_s = seed_gradients(src, s, seqs, seeds, a.max_tok)
            gr, retry_r = seed_gradients(rec, t, rseqs, rseeds, a.max_tok)
            is_held = lambda i: i % 10 == 9
            ms, mr = seed_means(seeds, gs, is_held), seed_means(seeds, gr, is_held)
            keys = sorted(key for key, v in ms.items() if v[1] >= a.seed_min_count)
            assert keys, 'no seed pair reaches --seed-min-count'
            xs, ys = np.stack([ms[key][0] / ms[key][1] for key in keys]), np.stack([mr[key][0] / mr[key][1] for key in keys])
            hk = [key for key in keys if ms[key][3] > 0]
            xh = np.stack([ms[key][2] / ms[key][3] for key in hk]) if hk else None
            yh = np.stack([mr[key][2] / mr[key][3] for key in hk]) if hk else None
            for w in seed_weights:
                seeded[w] = fit_j_seeded(x, y, fit, mx, my, xs, ys, w)
            named = dict(candidates, **{f'seeded_{w:g}': R for w, R in seeded.items()})
            report['seed'] = dict(
                positions=len(seeds), pairs=len(keys), held_pairs=len(hk), fp32_retries=dict(src=retry_s, rec=retry_r),
                tokens=[dict(raised=st.decode([u]), lowered=st.decode([d]), raised_id=int(u), lowered_id=int(d),
                             fit_positions=int(ms[(u, d)][1]), held_positions=int(ms[(u, d)][3])) for u, d in keys],
                fit_rows={name: carry_split(xs, ys, R) for name, R in named.items()},
                held_rows={name: carry_split(xh, yh, R) for name, R in named.items()} if hk else None,
                generic_held={f'seeded_{w:g}': carry_split(x[held]-mx, y[held]-my, R) for w, R in seeded.items()})
            print('pair', s, t, 'seed pairs', len(keys), 'fit rows', {n: round(v['cosine'], 3) for n, v in report['seed']['fit_rows'].items()},
                  'held rows', None if not hk else {n: round(v['cosine'], 3) for n, v in report['seed']['held_rows'].items()}, flush=True)
            del gs, gr
        if rd is not None:
            assert s in rd['layers']
            U = np.asarray(rd[f'U_{s}'], dtype=np.float64)
            assert U.ndim == 2 and U.shape[0] == RJ.shape[1] and a.rank <= U.shape[1]
            assert np.isfinite(U).all() and np.allclose(U.T@U, np.eye(U.shape[1]), atol=1e-5)
            bj, bf = RJ @ U[:, :a.rank], Rfwd @ U[:, :a.rank]
            report['edit_column_cosine'] = np.sum(unit_rows(bj.T)*unit_rows(bf.T), axis=1).tolist()
            for key in BASIS_LAYOUT:
                bases[f'{key}_{s}_{t}'] = k * (bj if key in ('plain', 'matched') else bf)
            for w, R in seeded.items():
                for key in BASIS_LAYOUT:
                    seed_bases.setdefault(w, {})[f'{key}_{s}_{t}'] = k * (R @ U[:, :a.rank] if key in ('plain', 'matched') else bf)
        maps[s, t] = RJ, Rfwd, k
        reports[f'{s}:{t}'] = report
        dtypes[f'{s}:{t}'] = dict(src=xd, rec=yd)
        print('pair', s, t, 'words', len(words), 'gradient_dtype', dtypes[f'{s}:{t}'], 'scores', scores, flush=True)
    report = dict(args=vars(a), sha256=hashes, pairs=reports, words=counts, gradient_dtype=dtypes,
                  basis_layout=BASIS_LAYOUT if bases is not None else None, seconds=time.monotonic()-start)
    write_results(out, pairs, maps, report, bases)
    for w, sb in seed_bases.items():
        assert set(sb) == set(bases)
        arrays = {key: np.asarray(value, dtype=np.float32) for key, value in sb.items()}
        assert all(v.ndim == 2 and np.isfinite(v).all() for v in arrays.values())
        with (out / f'basis_seed{w:g}.npz').open('xb') as f:
            np.savez(f, pairs=np.asarray(pairs, dtype=np.int64), **arrays)


if __name__ == '__main__':
    main()
