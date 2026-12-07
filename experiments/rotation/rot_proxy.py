"""Teacher-forced diff-target proxy for rotation edits (2026-11-26).
Usage: python rot_proxy.py --rec DIR --source SOURCE_NPZ --rot ROT_NPZ --rot-json ROT_JSON --file DIFF_DIR --configs JSON --out DIR
"""
import argparse
import gc
import hashlib
import json
import os
import re
import numpy as np
import torch
from common import batches, collate, hidden, load_hf
from rot_common import apply_edit, restore_edit, select_columns, target_kl
from rot_fit import read_diff, corr_sums, correlation
from stamp_file import sha256


def tensor_checksum(W):
    return hashlib.sha256(W.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()).hexdigest()


def prepare_edits(model, source, rot, config):
    assert isinstance(config, dict) and set(config) == {'name', 'edits'}
    assert isinstance(config['name'], str) and config['name'] and isinstance(config['edits'], list)
    prepared = []
    for e in config['edits']:
        assert set(e) == {'layer', 'dir', 'cols', 'beta'}
        t = e['layer']
        assert type(t) is int and 0 <= t < len(model.model.layers)
        match = re.fullmatch(r'(?:(u|l)(\d+)|(r|lr)(\d+)_(\d+))', e['dir'])
        assert match, e['dir']
        single = match.group(1) is not None
        kind = match.group(1) if single else match.group(3)
        s = int(match.group(2) if single else match.group(5))
        assert s in source['layers']
        read_vec = None
        if kind == 'u':
            vec = rot['u_map_%d' % s][t]
        elif kind == 'l':
            vec = rot['l_write_%d' % s][t]
            read_vec = rot['l_read_%d' % s][t]
        else:
            k = int(match.group(4))
            key = ('r_map_%d' if kind == 'r' else 'lr_write_%d') % s
            assert k < rot[key].shape[0]
            vec = rot[key][k, t]
            if kind == 'lr':
                read_vec = rot['lr_read_%d' % s][k, t]
        W = model.model.layers[t].mlp.down_proj.weight
        v = torch.as_tensor(vec, dtype=torch.float32, device=W.device)
        read = None
        assert v.shape == (W.shape[0],)
        if read_vec is None:
            assert abs(float(v.norm()) - 1) < 1e-5
        else:
            read = torch.as_tensor(read_vec, dtype=torch.float32, device=W.device)
            assert read.shape == v.shape and torch.isfinite(v).all() and torch.isfinite(read).all()
            assert abs(float(read @ v) - 1) < 1e-4
        if e['cols'] == 'src':
            assert t == s and tuple(W.shape) == tuple(source['shape_%d' % s]), 'src columns require original layer and shape'
        beta = float(source['beta_%d' % s]) if e['beta'] == 'src' else e['beta']
        assert type(beta) in (int, float) and np.isfinite(beta)
        prepared.append((W, v, e['cols'], source['cols_%d' % s], beta, read))
    return prepared


def enact(prepared, stats, undo):
    # Select against the current weights, so repeated edits to a layer are sequential.
    for W, v, rule, source_cols, beta, read in prepared:
        cols = select_columns(v, W, rule, source_cols, read=read)
        original, stat = apply_edit(W, v, cols, beta, read=read)
        undo.append((W, cols, original))
        stat.update(beta=float(beta), cols=cols.tolist())
        stats.append(stat)


@torch.no_grad()
def collect_hidden(model, seqs, pick, off, max_tok):
    sub = [seqs[i] for i in pick]
    hs, rows = [], []
    for idx in batches(sub, max_tok, 0, shuffle=False):
        ids, att, tm, _ = collate(sub, idx)
        h = hidden(model, ids, att)[tm].to(torch.bfloat16)
        rb = np.concatenate([np.arange(off[pick[j]], off[pick[j] + 1]) for j in idx])
        assert len(rb) == len(h)
        hs.append(h)
        rows.append(rb)
    assert hs
    result, rows = torch.cat(hs), np.concatenate(rows)
    assert len(np.unique(rows)) == len(rows)
    return result, rows


@torch.no_grad()
def metrics(hb, wb, he, we, rows, lab, loop_rows):
    assert len(hb) == len(he) == len(rows) and wb.shape[0] == we.shape[0] == 248320
    masks = dict(loop=np.isin(rows, loop_rows), random=~np.isin(rows, loop_rows), strong=lab['strong'][rows])
    sums = {k: np.zeros(3, dtype=np.float64) for k in masks}
    counts = {k: int(v.sum()) for k,v in masks.items()}
    assert all(n > 0 for n in counts.values()), 'proxy sets and strong rows must be nonempty'
    cs = torch.zeros(5, 1, dtype=torch.float64, device=hb.device)
    nslots, negative, positive = 0, 0., 0.
    for j in range(0, len(rows), 1024):
        rr = rows[j:j+1024]
        lp = (hb[j:j+1024] @ wb.T).float().log_softmax(-1)
        le = (he[j:j+1024] @ we.T).float().log_softmax(-1)
        U = torch.as_tensor(lab['ids'][rr].astype(np.int64), device=hb.device)
        d = torch.as_tensor(lab['d'][rr], device=hb.device)
        vals = torch.stack(target_kl(lp, le, U, d), dim=1)
        for key, mask in masks.items():
            m = torch.as_tensor(mask[j:j+1024], device=hb.device)
            sums[key] += vals[m].sum(0).cpu().numpy()
        strong = torch.as_tensor(lab['strong'][rr], device=hb.device)
        if strong.any():
            valid = U[strong] >= 0
            delta = (le.gather(1, U.clamp_min(0)) - lp.gather(1, U.clamp_min(0)))[strong].double()
            dd = d[strong].double()
            x, y = delta[valid][:,None], dd[valid][:,None]
            cs += corr_sums(x, y)
            nslots += len(x)
            lo = dd.masked_fill(~valid, float('inf')).argmin(1)
            hi = dd.masked_fill(~valid, -float('inf')).argmax(1)
            negative += float(delta.gather(1, lo[:,None]).sum())
            positive += float(delta.gather(1, hi[:,None]).sum())
        del lp, le
    result = {}
    for key in masks:
        kb, ke, change = (sums[key]/counts[key]).tolist()
        assert kb > 0, 'undefined reduction for a zero-strength target'
        result[key] = dict(positions=counts[key], kl_q_base=kb, kl_q_edit=ke,
                           reduction=1-ke/kb, kl_edit_base=change)
    result['strong'].update(corr_delta_d=float(correlation(nslots, cs)[0]), valid_slots=nslots,
                            mean_delta_most_negative=negative/counts['strong'],
                            mean_delta_most_positive=positive/counts['strong'])
    return result


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    for key in ('rec','source','rot','rot-json','file','configs','out'):
        p.add_argument('--'+key, required=True)
    p.add_argument('--edited-ckpt', action='append', default=[])
    p.add_argument('--max-tok', type=int, default=8192)
    a = p.parse_args()
    assert torch.cuda.is_available() and a.max_tok > 0
    print('device', torch.cuda.get_device_name(), flush=True)
    source, rot = np.load(a.source), np.load(a.rot)
    with open(a.rot_json) as f:
        metadata = json.load(f)
    with open(a.configs) as f:
        configs = json.load(f)
    assert isinstance(configs, list)
    seqs, lab = read_diff(a.file)
    hashes = dict(rec=sha256(os.path.join(a.rec,'model.safetensors')), source=sha256(a.source), rot=sha256(a.rot),
                  rot_json=sha256(a.rot_json), configs=sha256(a.configs),
                  seqs=sha256(os.path.join(a.file,'seqs.jsonl')), labels=sha256(os.path.join(a.file,'labels.npz')))
    for key in ('rec','source','rot','seqs','labels'):
        assert hashes[key] == metadata['sha256'][key], 'rotation provenance mismatch: ' + key
    parts = metadata['partition']
    for key in ('fit','diagnostic','loop','random'):
        assert isinstance(parts[key], list) and len(set(parts[key])) == len(parts[key])
        assert all(type(i) is int and 0 <= i < len(seqs) for i in parts[key])
    assert not set(parts['fit']) & (set(parts['loop']) | set(parts['random']))
    assert not set(parts['loop']) & set(parts['random'])
    pick = parts['loop'] + parts['random']
    loop_rows = np.concatenate([np.arange(lab['offset'][i],lab['offset'][i+1]) for i in parts['loop']])
    model = load_hf(a.rec, torch.bfloat16)
    hb, rows = collect_hidden(model, seqs, pick, lab['offset'], a.max_tok)
    wb = model.lm_head.weight.detach()
    result = dict(base=dict(path=a.rec, positions=len(rows), partition=parts), configs=configs,
                  sha256=hashes, results=[])
    names = set()

    def record(name, kind, he, we, stats, extra):
        assert name not in names and name
        names.add(name)
        met = metrics(hb, wb, he, we, rows, lab, loop_rows)
        item = dict(name=name, kind=kind, metrics=met, edit_stats=stats)
        item.update(extra)
        result['results'].append(item)
        print(name, 'reduction_loop', met['loop']['reduction'], 'reduction_strong', met['strong']['reduction'],
              'kl_edit_base_loop', met['loop']['kl_edit_base'], flush=True)

    for config in configs:
        prepared = prepare_edits(model, source, rot, config)
        touched = {id(W): W for W, _, _, _, _, _ in prepared}
        before = {key: tensor_checksum(W) for key,W in touched.items()}
        stats, undo = [], []
        try:
            enact(prepared, stats, undo)
            he, edited_rows = collect_hidden(model, seqs, pick, lab['offset'], a.max_tok)
            assert np.array_equal(rows, edited_rows)
        finally:
            for W, cols, original in reversed(undo):
                restore_edit(W, cols, original)
            for key, W in touched.items():
                assert tensor_checksum(W) == before[key], 'restore is not bit-identical'
        record(config['name'], 'rotation', he, model.lm_head.weight, stats, {})
        del he
        # Clear all weight references before unloading the recipient.
        del prepared, touched, undo
        W = cols = original = None
    del model
    gc.collect()
    torch.cuda.empty_cache()
    for spec in a.edited_ckpt:
        name, path = spec.split('=', 1)
        assert name and path
        with open(os.path.join(a.rec,'tokenizer.json'),'rb') as f, open(os.path.join(path,'tokenizer.json'),'rb') as g:
            assert f.read() == g.read(), 'checkpoint tokenizer differs'
        model = load_hf(path, torch.bfloat16)
        he, edited_rows = collect_hidden(model, seqs, pick, lab['offset'], a.max_tok)
        assert np.array_equal(rows, edited_rows)
        record(name, 'checkpoint', he, model.lm_head.weight, [],
               dict(path=path, sha256=sha256(os.path.join(path,'model.safetensors'))))
        del model, he
        gc.collect()
        torch.cuda.empty_cache()
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out,'proxy.json'),'w') as f:
        json.dump(result, f, indent=2, allow_nan=False)


if __name__ == '__main__':
    main()
