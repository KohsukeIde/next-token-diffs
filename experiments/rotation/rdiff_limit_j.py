"""Score saved J/state maps with rdiff_limit's intervention and metric functions.

No calibration sweeps. full/rank, add/clamp, all pairs and each pair alone in add.
Eta scales the vector, never the baseline. Rank bases are rounded to float32 as
in rdiff_limit. --self validates an identity map; it never replaces the saved map.

For Rfwd/eta=1 parity, rot_jfit --src must equal --src-base here, and --rec,
--src-file, --rec-file, pairs/--map, --skip-first and --max-tok must match.
rot_jfit --max-tokens must equal rdiff.json args.max_tokens (or cover every token
when that value is null); both state fits omit j % 10 == 9. Use identical --rdiff,
--rank, --proxy-file, --src-edit and partitions for rdiff_limit's scored run.
Both source and recipient pairs must avoid the final layer for this comparison:
current rdiff_limit reads raw block outputs, whereas rot_jfit's state fit follows
rdiff_apply's default hidden_states (post-final-norm at the last layer).
The specified float32 jmap serialization introduces rounding relative to its
in-memory float64 fit: parity is numerical, not guaranteed bit-for-bit equality.
The original scoring FIT/HELD partition is retained without calibration.
"""
import argparse
import json
import time
import tempfile
from pathlib import Path
import numpy as np
from rdiff_limit import intervention, proxy_partition


def load_maps(path, pairs, which):
    assert which in ('RJ', 'Rfwd')
    with np.load(path, allow_pickle=False) as z:
        assert set(z.files) == {'pairs'} | {f'{key}_{s}_{t}' for s, t in pairs for key in ('RJ', 'Rfwd', 'k')}
        assert z['pairs'].dtype == np.int64 and np.array_equal(z['pairs'], np.asarray(pairs, dtype=np.int64))
        result = {}
        for s, t in pairs:
            for key in ('RJ', 'Rfwd'):
                R = z[f'{key}_{s}_{t}']
                assert R.dtype == np.float32 and R.ndim == 2 and R.shape[0] >= R.shape[1]
                assert np.isfinite(R).all() and np.allclose(R.T@R, np.eye(R.shape[1]), atol=1e-5)
            assert z[f'RJ_{s}_{t}'].shape == z[f'Rfwd_{s}_{t}'].shape
            k = z[f'k_{s}_{t}']
            assert k.shape == () and np.isfinite(k) and k > 0
            result[s, t] = z[f'{which}_{s}_{t}'], float(k)
    return result


def main():
    import torch
    with torch.no_grad():
        run()


def run():
    import torch
    from common import load_hf, batches, collate
    from rdiff_write import same_tokenizer, read_sequences, selected_sequences
    from rot_jfit import parse_pairs
    from rot_xcommon import checkpoint_hash, paired_texts, align_pairs, assert_file_order, read_diff
    from stamp_file import sha256
    start_time = time.monotonic()
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('src-base', 'src-edit', 'rec', 'rdiff', 'src-file', 'map', 'rank', 'proxy-file', 'out'):
        p.add_argument('--' + key, required=True, type=int if key == 'rank' else str)
    p.add_argument('--rec-file')
    p.add_argument('--skip-first', type=int, default=16)
    p.add_argument('--jmap', required=True)
    p.add_argument('--which', required=True, choices=('RJ', 'Rfwd'))
    p.add_argument('--etas', default='0.5+1+2')
    p.add_argument('--max-tok', type=int, default=8192)
    p.add_argument('--self', action='store_true')
    a = p.parse_args()
    assert torch.cuda.is_available() and a.max_tok > 0 and a.rank > 0 and a.skip_first >= 0
    etas = [float(v) for v in a.etas.split('+')]
    assert len(etas) == len(set(etas)) and all(np.isfinite(v) and v > 0 for v in etas)
    pairs = parse_pairs(a.map)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    assert not (out / 'limit_j.json').exists()
    rd = Path(a.rdiff)
    metadata = json.loads((rd / 'rdiff.json').read_text())
    hashes = dict(src_base=checkpoint_hash(a.src_base), source_edit=checkpoint_hash(a.src_edit),
                  rec=checkpoint_hash(a.rec), rdiff=sha256(str(rd / 'rdiff.npz')),
                  rdiff_json=sha256(str(rd / 'rdiff.json')),
                  src_seqs=sha256(str(Path(a.src_file) / 'seqs.jsonl')),
                  proxy_seqs=sha256(str(Path(a.proxy_file) / 'seqs.jsonl')),
                  proxy_labels=sha256(str(Path(a.proxy_file) / 'labels.npz')))
    for key, stored in (('src_base', 'base'), ('source_edit', 'edit'), ('src_seqs', 'seqs'), ('rdiff', 'rdiff')):
        assert hashes[key] == metadata['sha256'][stored], key
    if a.self:
        assert hashes['rec'] == hashes['src_base'] and all(s == t for s, t in pairs)
    src, edit, rec = [load_hf(path, torch.bfloat16) for path in (a.src_base, a.src_edit, a.rec)]
    same_tokenizer(a.src_base, a.src_edit, src.lm_head.weight.shape[0], edit.lm_head.weight.shape[0])
    assert len(src.model.layers) == len(edit.model.layers)
    seqs = read_sequences(a.src_file, src.lm_head.weight.shape[0])
    rseqs = seqs if a.rec_file is None else read_sequences(a.rec_file, rec.lm_head.weight.shape[0])
    assert_file_order(seqs, rseqs)
    assert all(0 <= v < rec.lm_head.weight.shape[0] for seq in rseqs for v in seq[0])
    if a.rec_file:
        from transformers import AutoTokenizer
        st = AutoTokenizer.from_pretrained(a.src_base, local_files_only=True)
        rt = AutoTokenizer.from_pretrained(a.rec, local_files_only=True)
        hashes['rec_seqs'] = sha256(str(Path(a.rec_file) / 'seqs.jsonl'))
    else:
        same_tokenizer(a.src_base, a.rec, src.lm_head.weight.shape[0], rec.lm_head.weight.shape[0])
    with np.load(rd / 'rdiff.npz', allow_pickle=False) as z:
        data = {key: z[key] for key in z.files}
    indices, offset = data['seq_index'], data['offset']
    expected_indices, expected_offset = selected_sequences(seqs, metadata['args']['max_tokens'])
    assert indices.dtype == offset.dtype == np.int64
    assert np.array_equal(indices, expected_indices) and np.array_equal(offset, expected_offset)
    assert set(data) == {'layers', 'seq_index', 'offset'} | {f'{k}_{s}' for s in data['layers'] for k in ('U', 'eig', 'gamma')}
    def layer_states(model, ids, att, layers):
        """The residual stream after each requested layer, read from the layers' own outputs. 2026-12-03 (agy review):
        hidden_states' last entry is taken after the model's final norm, while the interventions act on the layer
        output; for every other layer the two are the same tensor."""
        box, handles = {}, []
        def cap(l):
            def hook(module, args, output):
                assert l not in box
                box[l] = output[0] if isinstance(output, tuple) else output
            return hook
        try:
            for l in set(layers):
                handles.append(model.model.layers[l].register_forward_hook(cap(l)))
            model.model(input_ids=ids, attention_mask=att, use_cache=False)
        finally:
            for handle in handles:
                handle.remove()
        assert set(box) == set(layers)
        return box

    def positions(i, n):
        if a.rec_file:
            _, _, sb, rb = paired_texts(st, rt, seqs[i][0], rseqs[i][0])
            sp, rp = align_pairs(sb, rb, a.skip_first)
            return sp[sp < n], rp[sp < n]
        return (np.arange(min(a.skip_first, n), n),) * 2

    proxy_seqs, lab = read_diff(a.proxy_file, rec.lm_head.weight.shape[0])
    assert proxy_seqs == rseqs, 'proxy must describe the same edit sequences in recipient coordinates'
    parts = proxy_partition(a, hashes, proxy_seqs, lab)
    cal_parts = {split: {name: parts[name][parity::2] for name in ('loop', 'random')}
                 for split, parity in (('FIT', 0), ('HELD', 1))}
    assert all(cal_parts[split][name] for split in cal_parts for name in ('loop', 'random'))
    pick = parts['loop'] + parts['random']
    sub = [seqs[i] for i in pick]
    rsub = [proxy_seqs[i] for i in pick]
    sizes = [(range(max(len(s[0]), len(r[0]))),) for s, r in zip(sub, rsub)]
    groups = batches(sizes, a.max_tok, 0, shuffle=False)
    scored_passes = (4 + 2 * len(pairs)) * len(etas)
    pass_count = dict(response_sweeps=0, scored_sweeps=scored_passes,
                      base_sweeps=1, source_sweeps=2, batches=len(groups),
                      map_forward_calls=0, forward_calls=(scored_passes + 3) * len(groups))
    print('pass_count', json.dumps(pass_count), flush=True)
    hashes['jmap'] = sha256(a.jmap)
    stored = load_maps(a.jmap, pairs, a.which)
    provenance = json.loads(Path(a.jmap).with_name('jfit.json').read_text())
    hashes['jfit_json'] = sha256(str(Path(a.jmap).with_name('jfit.json')))
    for key in ('src_base', 'rec', 'src_seqs'):
        assert hashes[key] == provenance['sha256'][key], key
    assert hashes.get('rec_seqs', hashes['src_seqs']) == provenance['sha256']['rec_seqs']
    maps, reports, bases_u = {}, {}, {}
    for s, t in pairs:
        assert s in data['layers'] and s < len(src.model.layers) and t < len(rec.model.layers)
        U = torch.as_tensor(data[f'U_{s}'], dtype=torch.float64, device='cuda')
        ds, dt = U.shape[0], rec.model.layers[t].mlp.down_proj.weight.shape[0]
        assert ds == src.model.layers[s].mlp.down_proj.weight.shape[0] and dt >= ds
        assert a.rank <= U.shape[1] and torch.isfinite(U).all()
        assert torch.allclose(U.T @ U, torch.eye(U.shape[1], device='cuda', dtype=U.dtype), atol=1e-5)
        g, eig = data[f'gamma_{s}'], data[f'eig_{s}']
        assert g.shape == (offset[-1], U.shape[1]) and g.dtype == np.float16 and np.isfinite(g).all()
        assert eig.shape == (U.shape[1],) and np.isfinite(eig).all()
        assert np.all(eig >= 0) and np.all(np.diff(eig) <= 0)
        R, k = stored[s, t]
        R = torch.as_tensor(R, dtype=torch.float64, device='cuda')
        assert R.shape == (dt, ds)
        if a.self:
            assert torch.allclose(R, torch.eye(ds, device='cuda', dtype=R.dtype), atol=1e-5) and abs(k - 1) < 1e-6
        maps[s, t] = (k * R, (k * R @ U[:, :a.rank]).float().double())
        bases_u[s] = U[:, :a.rank]
        reports[f'{s}:{t}'] = dict(which=a.which, scale=k, fit=provenance['pairs'][f'{s}:{t}'])
    del data, R, U
    from rot_proxy import metrics
    if rec.lm_head.weight.shape[0] != 248320:
        from rot_xproxy import metrics
    off = lab['offset']
    loop_rows = np.concatenate([np.arange(off[i], off[i+1]) for i in parts['loop']])
    split_rows = {split: np.concatenate([np.arange(off[i], off[i+1]) for name in ('loop', 'random')
                                        for i in cal_parts[split][name]]) for split in cal_parts}

    def hooked(ids, att, tm, b, rp, baseline, vectors, mode):
        handles = []
        calls = {t: 0 for t in vectors}
        def make_hook(t):
            def hook(module, args, output):
                calls[t] += 1
                h = output[0] if isinstance(output, tuple) else output
                assert isinstance(h, torch.Tensor) and h.ndim == 3
                h = h.clone()
                h[b, rp] = intervention(h[b, rp].double(), baseline[t].double(), vectors[t], mode).to(h.dtype)
                return (h,) + output[1:] if isinstance(output, tuple) else h
            return hook
        try:
            for t in vectors:
                handles.append(rec.model.layers[t].register_forward_hook(make_hook(t)))
            h = rec.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state[tm].to(torch.bfloat16)
            assert all(v == 1 for v in calls.values())
            return h
        finally:
            for handle in handles:
                handle.remove()

    # The baseline hook captures the actual layer output (including the final layer,
    # whose hidden_states entry may already have the model's final norm applied).
    with tempfile.TemporaryDirectory(prefix='limit_cache_', dir=out) as cache_dir:
        cache_paths, hb_list, row_list = [], [], []
        for batch_number, idx in enumerate(groups):
            bi, si, ri = [], [], []
            for b, q in enumerate(idx):
                sp, rp = positions(pick[q], len(sub[q][0]))
                bi.extend([b] * len(sp)); si.extend(sp); ri.extend(rp)
            b, sp, rp = [torch.tensor(v, device='cuda', dtype=torch.long) for v in (bi, si, ri)]
            ids, att, _, _ = collate(sub, idx)
            hb_s = layer_states(src, ids, att, list(bases_u))
            he_s = layer_states(edit, ids, att, list(bases_u))
            delta = {s: he_s[s][b, sp].double() - hb_s[s][b, sp].double() for s in bases_u}
            del hb_s, he_s
            gamma = {s: delta[s] @ bases_u[s] for s in bases_u}
            ids, att, tm, _ = collate(rsub, idx)
            baseline, handles = {}, []
            def capture(t):
                def hook(module, args, output):
                    h = output[0] if isinstance(output, tuple) else output
                    assert t not in baseline
                    baseline[t] = h[b, rp].detach().double().clone()
                return hook
            try:
                for _, t in pairs:
                    handles.append(rec.model.layers[t].register_forward_hook(capture(t)))
                hb = rec.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state[tm].to(torch.bfloat16)
            finally:
                for handle in handles:
                    handle.remove()
            rows = np.concatenate([np.arange(off[pick[q]], off[pick[q]+1]) for q in idx])
            assert len(rows) == len(hb) and set(baseline) == {t for _, t in pairs}
            path = Path(cache_dir) / f'{batch_number}.pt'
            torch.save(dict(idx=idx, b=b.cpu(), rp=rp.cpu(), delta={s: v.cpu() for s, v in delta.items()},
                            gamma={s: v.cpu() for s, v in gamma.items()}, baseline={t: v.cpu() for t, v in baseline.items()}), path)
            cache_paths.append(path); hb_list.append(hb.cpu()); row_list.append(rows)
            del hb, delta, gamma, baseline
            print('cache batch', batch_number + 1, '/', len(groups), flush=True)
        del src, edit
        torch.cuda.empty_cache()
        specs = [(key, mode, pairs) for key in ('full', 'rank') for mode in ('add', 'clamp')]
        specs += [(f'{key}_{s}_{t}', 'add', [(s, t)]) for key in ('full', 'rank') for s, t in pairs]
        hb, rows = torch.cat(hb_list).cuda(), np.concatenate(row_list)
        del hb_list, row_list
        assert len(np.unique(rows)) == len(rows)
        levels = []
        # One level at a time bounds final-hidden memory independently of pass count.
        for eta, name, mode, active in [(eta, *spec) for eta in etas for spec in specs]:
            hidden_list = []
            for path in cache_paths:
                cache = torch.load(path, map_location='cpu', weights_only=True)
                ids, att, tm, _ = collate(rsub, cache['idx'])
                b, rp = cache['b'].cuda(), cache['rp'].cuda()
                baseline = {t: v.cuda() for t, v in cache['baseline'].items()}
                vectors = {}
                for s, t in active:
                    if name == 'full' or name.startswith('full_'):
                        vectors[t] = cache['delta'][s].cuda() @ maps[s, t][0].T
                    else:
                        vectors[t] = cache['gamma'][s][:, :a.rank].cuda() @ maps[s, t][1].T
                    vectors[t] *= eta
                hidden_list.append(hooked(ids, att, tm, b, rp, baseline, vectors, mode).cpu())
            he = torch.cat(hidden_list).cuda()
            met = {}
            for split in ('all', 'FIT', 'HELD'):
                mask = np.ones(len(rows), dtype=bool) if split == 'all' else np.isin(rows, split_rows[split])
                take = torch.as_tensor(mask, device='cuda')
                met[split] = metrics(hb[take], rec.lm_head.weight, he[take], rec.lm_head.weight, rows[mask], lab, loop_rows)
            levels.append(dict(eta=eta, name=name, mode=mode, metrics=met))
            print(eta, name, mode, ' '.join(f'{split}: loop={m["loop"]["reduction"]:.6g} random={m["random"]["reduction"]:.6g} '
                                      f'KL_loop={m["loop"]["kl_edit_base"]:.6g} KL_random={m["random"]["kl_edit_base"]:.6g}'
                                      for split, m in met.items()), flush=True)
            del he, hidden_list
    result = dict(args=vars(a), sha256=hashes, pairs=reports, levels=levels,
                  partition=parts, scoring_partition=cal_parts,
                  pass_count=pass_count, seconds=time.monotonic()-start_time)
    with (out / 'limit_j.json').open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False)


if __name__ == '__main__':
    main()
