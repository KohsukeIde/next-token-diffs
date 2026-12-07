"""Rotate donor MEMIT residual displacements, then write them with recipient MEMIT.

No checkpoints. gen_hf.main has no in-memory decoder API; generate below reproduces
its model: loop (length buckets, batch 64, raw greedy, 32 tokens, EOS and fields).
Fit sufficient statistics are accumulated in fp64, every fifth record held out.
"""
import argparse
import gc
import json
import math
from pathlib import Path
import re
from types import SimpleNamespace

import torch

from common import R, load_hf, load_seqs
from facts import CF, LAYERS, PREFIXES, at_subject, fact_metrics, target_z, wiki_cov
from rot_common import procrustes


def layer_block(n):
    assert isinstance(n, int) and n > 0
    t = round(9 * n / 24) - 1
    assert t - 4 >= 1 and t < n - 1
    return tuple(range(t - 4, t + 1))


def text_config(config):
    return config.text_config if hasattr(config, 'text_config') else config


def fit_records(records, edited, held, n):
    assert n >= 5
    excluded = {f['subject'].strip().casefold() for f in edited + held}
    selected = []
    for r in records:
        rr = r['requested_rewrite']
        s = rr['subject']
        if s.strip().casefold() in excluded:
            continue
        prompt = rr['prompt'].format(s)
        assert s and s in prompt
        selected.append(dict(subject=s, rewrite=prompt, case_id=r['case_id']))
        if len(selected) == n:
            break
    assert len(selected) == n, 'not enough eligible CounterFact records'
    return selected


def random_map(d_rec, d_donor, seed):
    assert d_rec >= d_donor > 0
    g = torch.Generator(device='cpu').manual_seed(seed)
    q, r = torch.linalg.qr(torch.randn(d_rec, d_donor, generator=g, dtype=torch.float64), mode='reduced')
    assert torch.all(r.diag() != 0)
    return q * r.diag().sign()[None, :]


def fit_rotation(pairs):
    """Consume batches of paired states, in record order; retain only diagnostic rows."""
    n = offset = 0
    held_x, held_y = [], []
    for x, y in pairs:
        x, y = x.double().cpu(), y.double().cpu()
        assert x.ndim == y.ndim == 2 and len(x) == len(y) > 0
        assert y.shape[1] >= x.shape[1]
        assert torch.isfinite(x).all() and torch.isfinite(y).all()
        if offset == 0:
            sx, sy = torch.zeros_like(x[0]), torch.zeros_like(y[0])
            syx = torch.zeros(y.shape[1], x.shape[1], dtype=torch.float64)
            sxx = syy = 0.0
        mask = (torch.arange(offset, offset + len(x)) + 1) % 5 == 0
        held_x.append(x[mask])
        held_y.append(y[mask])
        xx, yy = x[~mask], y[~mask]
        sx += xx.sum(0)
        sy += yy.sum(0)
        syx.addmm_(yy.T, xx)
        sxx += xx.square().sum()
        syy += yy.square().sum()
        n += len(xx)
        offset += len(x)
    assert n > 1 and offset - n > 0
    q, scale, mx, my = procrustes(n, sx, sy, syx, sxx, syy)
    assert torch.isfinite(q).all() and math.isfinite(float(scale))
    return q, scale, mx, my, torch.cat(held_x), torch.cat(held_y), n


def diagnostics(x, y, q, scale, mx, my):
    pred, yc = scale * ((x - mx) @ q.T), y - my
    den = pred.norm(dim=1) * yc.norm(dim=1)
    assert torch.all(den > 0) and float(yc.square().sum()) > 0
    # Same R^2 convention as rot_fit: denominator centred at the training mean.
    return dict(r2=float(1 - (yc - pred).square().sum() / yc.square().sum()),
                cosine=float(((pred * yc).sum(1) / den).mean()))


def memit_dw(K, R, C, lam):
    assert K.ndim == R.ndim == C.ndim == 2
    assert K.shape[0] == R.shape[0] > 0 and C.shape == (K.shape[1], K.shape[1])
    assert K.dtype == R.dtype == C.dtype == torch.float64
    assert K.device == R.device == C.device
    assert all(torch.isfinite(v).all() for v in (K, R, C))
    assert math.isfinite(lam) and lam > 0
    Amat = lam * C + K.t() @ K
    X = torch.linalg.solve(Amat, K.t())
    dW = R.t() @ X.t()
    assert torch.isfinite(dW).all()
    return dW


class BlockWeights:
    """Exact original snapshots and fp32 accumulation, including for bf16 models."""
    def __init__(self, model, layers):
        self.weights = {l: model.model.layers[l].mlp.down_proj.weight for l in layers}
        assert all(w.dtype in (torch.float32, torch.bfloat16) for w in self.weights.values())
        self.original = {l: w.detach().clone() for l, w in self.weights.items()}
        self.master = {l: w.detach().float().clone() for l, w in self.weights.items()}

    @torch.no_grad()
    def add(self, l, dw):
        assert dw.shape == self.master[l].shape and torch.isfinite(dw).all()
        self.master[l].add_(dw.to(device=self.master[l].device, dtype=torch.float32))
        assert torch.isfinite(self.master[l]).all()
        self.weights[l].copy_(self.master[l].to(self.weights[l].dtype))

    @torch.no_grad()
    def restore(self):
        for l, w in self.weights.items():
            w.copy_(self.original[l])
            self.master[l].copy_(self.original[l].float())
            assert torch.equal(w, self.original[l]), 'weight restoration failed'


@torch.no_grad()
def memit_block(model, tok, facts, C, lam, Z, layers, weights=None):
    layers = tuple(layers)
    assert layers and tuple(sorted(set(layers))) == layers
    assert Z.ndim == 2 and len(Z) == len(facts) > 0 and torch.isfinite(Z).all()
    weights = BlockWeights(model, layers) if weights is None else weights
    assert set(weights.weights) == set(layers)
    subj = [f['subject'] for f in facts]
    stats = []
    for li, l in enumerate(layers):
        texts = [p + f['rewrite'] for f in facts for p in PREFIXES]
        _, K = at_subject(model, tok, texts, [f['subject'] for f in facts for _ in PREFIXES], layers[-1], [l])
        Kl = K[l].view(len(facts), len(PREFIXES), -1).mean(1).double()
        cur, _ = at_subject(model, tok, [f['rewrite'] for f in facts], subj, layers[-1], [])
        residual = (Z.to(cur.device).double() - cur.double()) / (len(layers) - li)
        dw = memit_dw(Kl, residual, C[l], lam)
        weights.add(l, dw)
        W = weights.weights[l]
        stats.append(dict(layer=l, dW_rel=float(dw.norm() / W.double().norm()),
                          resid_norm=float(residual.norm(dim=1).mean())))
    return stats


def output_name(arm, recipient, tag):
    assert recipient and Path(recipient).name == recipient
    assert not re.search(r'(rule|rnd)_([AB])$', recipient), 'base name would parse as an edit'
    assert re.fullmatch(r'[\w.-]*(rule|rnd)_[AB]', tag), 'tag must end in a rule_eval design/side'
    assert arm in ('base', 'rotport', 'rotrand', 'native')
    return recipient if arm == 'base' else f'{arm}_{recipient}_{tag}'


@torch.no_grad()
def generate(model, tok, facts, eos, path):
    """The model: branch of gen_hf.main, in memory; see module docstring."""
    prompts, meta = [], []
    for i, f in enumerate(facts):
        for kind, ps in (('rw', [f['rewrite']]), ('pp', f['paraphrase'])):
            for pr in ps:
                prompts.append(pr)
                meta.append((i, kind))
    enc = [tok(x)['input_ids'] for x in prompts]
    buckets = {}
    for j, e in enumerate(enc):
        assert e
        buckets.setdefault(len(e), []).append(j)
    outs, fin, gid = [None] * len(prompts), [None] * len(prompts), [None] * len(prompts)
    for L0, js in sorted(buckets.items()):
        for b in range(0, len(js), 64):
            jj = js[b:b + 64]
            ids = torch.tensor([enc[j] for j in jj]).to(next(model.parameters()).device)
            done = torch.zeros(len(jj), dtype=torch.bool, device=ids.device)
            for _ in range(32):
                lt = model(input_ids=ids).logits[:, -1].float().log_softmax(-1)
                nxt = lt.argmax(-1)
                nxt = torch.where(done, torch.zeros_like(nxt), nxt)
                ids = torch.cat([ids, nxt[:, None]], 1)
                done = done | torch.tensor([int(t) in eos for t in nxt.tolist()], device=ids.device)
                if bool(done.all()):
                    break
            for k, j in enumerate(jj):
                g = ids[k, L0:].tolist()
                cut = next((t for t, x in enumerate(g) if x in eos), None)
                fin[j] = 'eos' if cut is not None else 'length'
                g = g[:cut] if cut is not None else g
                gid[j] = g
                outs[j] = tok.decode(g, skip_special_tokens=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w') as fo:
        for j, (i, kd) in enumerate(meta):
            fo.write(json.dumps(dict(fact=i, kind=kd, prompt=prompts[j], completion=outs[j], finish=fin[j],
                                     completion_ids=gid[j], true=facts[i]['true'], new_A=facts[i]['new_A'],
                                     new_B=facts[i]['new_B']), ensure_ascii=False) + '\n')
    return dict(path=str(path), records=len(meta), eos=fin.count('eos'), length=fin.count('length'))


def validate_facts(fs, which, edited):
    assert isinstance(fs, list) and len(fs) == (80 if edited else 700)
    for f in fs:
        for k in ('subject', 'rewrite', 'true') + ((which,) if edited else ('rule_A',)):
            assert isinstance(f[k], str) and f[k]
        assert f['subject'] in f['rewrite']
        for k in ('new_A', 'new_B'):
            assert isinstance(f[k], str)
        for k in ('paraphrase', 'neighbour') if edited else ('paraphrase',):
            assert isinstance(f[k], list) and f[k] and all(isinstance(p, str) and p for p in f[k])
        if not edited:
            assert isinstance(f['region'], int)
    assert len({f['subject'].strip().casefold() for f in fs}) == len(fs)


def states(model, tok, records, z):
    return at_subject(model, tok, [f['rewrite'] for f in records], [f['subject'] for f in records], z, [])[0].cpu()


def hmean(m):
    xs = [m[k] for k in ('rw_success', 'pp_success', 'nb_specificity')]
    return len(xs) / sum(1 / max(x, 1e-9) for x in xs)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('rec', 'out'):
        p.add_argument('--' + k, required=True)
    for k, default in [('donor-base', 'models/base'), ('donor-edit', 'models/memit_rule_A'),
                       ('facts', 'facts_rule.json'), ('held', 'facts_ruleH.json'), ('which', 'new_A'),
                       ('lams', '15000+5000+1500'), ('tag', 'rule_A')]:
        p.add_argument('--' + k, default=default)
    for k, default in [('n-fit', 4000), ('cov-windows', 100), ('seed', 0)]:
        p.add_argument('--' + k, type=int, default=default)
    p.add_argument('--dtype', choices=('fp32', 'bf16'), default='fp32')
    a = p.parse_args()
    assert torch.cuda.is_available(), 'CUDA required for model execution'
    assert a.n_fit >= 5 and a.cov_windows > 0 and ',' not in a.lams
    lams = [float(v) for v in a.lams.split('+')]
    assert lams and all(math.isfinite(v) and v > 0 for v in lams)
    assert len(set(lams)) == len(lams)
    from transformers import AutoTokenizer, GenerationConfig
    def model_path(s):
        return str(Path(s) if Path(s).is_absolute() else Path(R) / s)
    for name in (a.facts, a.held):
        assert Path(name).name == name, 'facts/held must be names under R/data'
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with (Path(R) / 'data' / a.facts).open() as f:
        edited = json.load(f)
    with (Path(R) / 'data' / a.held).open() as f:
        held = json.load(f)
    validate_facts(edited, a.which, True)
    validate_facts(held, a.which, False)
    assert not {f['subject'].strip().casefold() for f in edited} & {f['subject'].strip().casefold() for f in held}
    with open(CF) as f:
        fit = fit_records(json.load(f), edited, held, a.n_fit)
    recpath = model_path(a.rec)
    names = {arm: output_name(arm, Path(recpath).name, a.tag) for arm in ('base', 'native', 'rotport', 'rotrand')}
    tok = AutoTokenizer.from_pretrained(model_path(a.donor_base))
    rtok = AutoTokenizer.from_pretrained(recpath)
    etok = AutoTokenizer.from_pretrained(model_path(a.donor_edit))
    for f in fit + edited:
        ids = tok(f['rewrite'])['input_ids']
        assert ids == rtok(f['rewrite'])['input_ids'] == etok(f['rewrite'])['input_ids'], 'tokenizers differ'
    print('inputs', len(edited), len(held), len(fit), flush=True)
    donor = load_hf(model_path(a.donor_base), torch.bfloat16)
    assert text_config(donor.config).num_hidden_layers == len(donor.model.layers) == 24
    hb = states(donor, tok, edited, LAYERS[-1])
    # Stage donor states on CPU so the large recipient need not coexist with donors.
    xs = [states(donor, tok, fit[i:i + 64], LAYERS[-1]) for i in range(0, len(fit), 64)]
    del donor
    gc.collect()
    torch.cuda.empty_cache()
    donor = load_hf(model_path(a.donor_edit), torch.bfloat16)
    assert text_config(donor.config).num_hidden_layers == len(donor.model.layers) == 24
    delta = states(donor, tok, edited, LAYERS[-1]) - hb
    assert torch.all(hb.norm(dim=1) > 0)
    rel = delta.norm(dim=1) / hb.norm(dim=1)
    rep = dict(args=vars(a), layers=dict(donor=list(LAYERS)),
               delta=dict(mean=float(rel.mean()), min=float(rel.min()), max=float(rel.max()), per_fact=rel.tolist()))
    del donor
    gc.collect()
    torch.cuda.empty_cache()
    print('donor displacements', rep['delta']['mean'], flush=True)
    rec = load_hf(recpath, torch.float32 if a.dtype == 'fp32' else torch.bfloat16)
    cfg = text_config(rec.config)
    assert cfg.num_hidden_layers == len(rec.model.layers)
    block = layer_block(cfg.num_hidden_layers)
    rep['layers']['recipient'] = list(block)
    def pairs():
        for j, x in enumerate(xs):
            yield x, states(rec, rtok, fit[j * 64:j * 64 + len(x)], block[-1])
    q, scale, mx, my, hx, hy, n = fit_rotation(pairs())
    qr = random_map(q.shape[0], q.shape[1], a.seed)
    rep['fit'] = dict(train=n, held=len(hx), scale=float(scale),
                      r2_center='training recipient mean (rot_fit convention)',
                      case_ids=[f['case_id'] for f in fit], held_indices=list(range(4, len(fit), 5)),
                      rotation=diagnostics(hx, hy, q, scale, mx, my),
                      random=diagnostics(hx, hy, qr, scale, mx, my))
    del xs, hx, hy
    print('rotation', rep['fit']['rotation'], flush=True)
    hp = states(rec, rtok, edited, block[-1])
    assert torch.all(hp.norm(dim=1) > 0)
    targets = {arm: hp.double() + scale * delta.double() @ mat.T for arm, mat in [('rotport', q), ('rotrand', qr)]}
    weights = BlockWeights(rec, block)
    eos = GenerationConfig.from_pretrained(recpath).eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    assert eos and all(isinstance(v, int) and v >= 0 for v in eos)
    def readout(arm):
        metrics, per = fact_metrics(rec, rtok, edited, a.which)
        result = dict(metrics=metrics, per_fact=per)
        for folder, fs in [('genE', edited), ('genH', held)]:
            result[folder] = generate(rec, rtok, fs, eos, out / folder / (names[arm] + '.jsonl'))
        print('readout', arm, metrics, flush=True)
        return result
    rep['readouts'] = {'base': readout('base')}
    wins = [r[0] for r in load_seqs(f'{R}/data/wiki_train.jsonl', limit=a.cov_windows, seed=3)]
    assert wins
    # wiki_cov accesses config.intermediate_size; expose the text config without mutating the model.
    cov_model = SimpleNamespace(config=cfg, model=rec.model)
    C, rep['cov_tokens'] = wiki_cov(cov_model, wins, block)
    print('covariance', rep['cov_tokens'], flush=True)
    native_z, native_stats = [], []
    for f in edited:
        z, st = target_z(rec, rtok, f, a.which, block[-1])
        native_z.append(z.cpu())
        native_stats.append(st)
    targets['native'] = torch.stack(native_z)
    rep['native_target_stats'] = native_stats
    print('native targets', len(native_z), flush=True)
    rep['lambda_trials'] = []
    for lam in lams:
        weights.restore()
        stats = memit_block(rec, rtok, edited, C, lam, targets['native'], block, weights)
        metrics, per = fact_metrics(rec, rtok, edited, a.which)
        trial = dict(lam=lam, score=hmean(metrics), metrics=metrics, per_fact=per, layers=stats)
        rep['lambda_trials'].append(trial)
        print('lambda', lam, trial['score'], flush=True)
    best = max(rep['lambda_trials'], key=lambda v: v['score'])['lam']
    rep['lam'] = best
    for arm in ('native', 'rotport', 'rotrand'):
        weights.restore()
        stats = memit_block(rec, rtok, edited, C, best, targets[arm], block, weights)
        rep['readouts'][arm] = readout(arm) | dict(layers=stats, target_delta_rel=float(
            ((targets[arm].double() - hp.double()).norm(dim=1) / hp.double().norm(dim=1)).mean()))
    weights.restore()
    with (out / 'report.json').open('w') as f:
        json.dump(rep, f, indent=2, allow_nan=False)
    print('done', out / 'report.json', flush=True)


if __name__ == '__main__':
    main()
