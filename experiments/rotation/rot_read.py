"""Read an edit direction through the unembedding (2026-12-03, line S2-rotation-diff).
Usage: python rot_read.py --src DIR --source SOURCE_NPZ --file DIFF_DIR --recs "NAME=MODEL_DIR=ROT_NPZ=15:15+19:19%..." --out DIR
(recipients are separated by % because ; and , do not survive some job schedulers' variable lists)

A rotation diff is a direction in the residual stream. The residual stream is what the final norm and the unembedding
read, so a direction can be printed with a tokenizer and the model's own output matrix, with no forward pass:
score(token) = W_U[token] . (g * v), g = the final norm's gain (1 + weight for Qwen3.5; the context-free part of the change of the logits when
the residual moves along v). For the source direction u_s and, per recipient, the mapped direction at the given layer
(rot.npz u_map_{s}[t]) this script lists the 25 tokens with the highest and lowest score and, since the Qwen3.5 sizes
share one vocabulary (asserted), compares source and recipient token by token: Pearson and Spearman correlation of the
scores and the overlap of the top / bottom 50, over the tokens that occur in the diff file's text; the same numbers for
the rotation's random control directions (r_map) give the chance level.
"""
import argparse
import json
import os
import numpy as np
import torch
from safetensors import safe_open
from stamp_file import sha256


def weights(directory):
    path = os.path.join(directory, 'model.safetensors')
    assert os.path.isfile(path), path
    with safe_open(path, 'pt') as f:
        keys = list(f.keys())
        emb = [k for k in keys if k.endswith('embed_tokens.weight')]
        head = [k for k in keys if k == 'lm_head.weight']
        norm = [k for k in keys if k.endswith('norm.weight') and '.layers.' not in k]
        assert len(emb) == 1 and len(head) <= 1 and len(norm) == 1, (emb, head, norm)
        W = f.get_tensor(head[0] if head else emb[0]).float()
        g = f.get_tensor(norm[0]).float()
    with open(os.path.join(directory, 'config.json')) as f:
        cfg = json.load(f)
    model_type = cfg.get('text_config', cfg).get('model_type', cfg.get('model_type'))
    if model_type in ('qwen3_5', 'qwen3_5_text', 'qwen3_5_moe', 'qwen3_5_moe_text'):
        g = 1 + g
    return W, g, ('lm_head' if head else 'tied embedding'), norm[0]


def scores(W, g, v):
    v = torch.as_tensor(np.asarray(v), dtype=torch.float32)
    assert v.shape == g.shape and abs(float(v.norm()) - 1) < 1e-4
    return (W @ (g * v)).double()


def rank(x):
    """Average ranks for tied values, as required by Spearman correlation."""
    order = torch.argsort(x, stable=True)
    _, counts = torch.unique_consecutive(x[order], return_counts=True)
    starts = counts.cumsum(0) - counts
    average = (2 * starts + counts - 1).to(x.dtype) / 2
    r = torch.empty_like(x)
    r[order] = torch.repeat_interleave(average, counts)
    return r


def compare(a, b, ids, k=50):
    a, b = a[ids], b[ids]
    pear = float(torch.corrcoef(torch.stack([a, b]))[0, 1])
    spear = float(torch.corrcoef(torch.stack([rank(a), rank(b)]))[0, 1])
    ta, tb = set(a.topk(k).indices.tolist()), set(b.topk(k).indices.tolist())
    ba, bb = set((-a).topk(k).indices.tolist()), set((-b).topk(k).indices.tolist())
    # the sign of a direction is arbitrary: report the orientation with the larger agreement
    same, flip = len(ta & tb) + len(ba & bb), len(ta & bb) + len(ba & tb)
    return dict(pearson=pear, spearman=spear, top_bottom_overlap=max(same, flip) / (2 * k), flipped=flip > same)


def main():
    p = argparse.ArgumentParser()
    for key in ('src', 'source', 'file', 'recs', 'out'):
        p.add_argument('--' + key, required=True)
    a = p.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.src)
    source = np.load(a.source)
    layers = [int(s) for s in source['layers']]
    seen = set()
    with open(os.path.join(a.file, 'seqs.jsonl')) as f:
        for line in f:
            seen.update(json.loads(line)['ids'])
    ids = torch.tensor(sorted(seen), dtype=torch.long)
    Ws, gs, head_s, norm_s = weights(a.src)
    with open(os.path.join(a.src, 'tokenizer.json'), 'rb') as f:
        tok_bytes = f.read()

    def show(sc, k=25):
        top = sc[ids].topk(k).indices
        bot = (-sc[ids]).topk(k).indices
        return dict(top=[tok.decode([int(ids[i])]) for i in top], bottom=[tok.decode([int(ids[i])]) for i in bot])

    report = dict(src=a.src, seen_tokens=int(len(ids)), source=dict(head=head_s, norm=norm_s), directions={}, recipients={})
    src_scores = {}
    for s in layers:
        src_scores[s] = scores(Ws, gs, source['u_%d' % s])
        report['directions'][str(s)] = show(src_scores[s])
        print('source u%d top:' % s, report['directions'][str(s)]['top'][:14], flush=True)
        print('source u%d bottom:' % s, report['directions'][str(s)]['bottom'][:14], flush=True)
    for spec in a.recs.split('%'):
        name, directory, rot_path, pairs = spec.split('=')
        with open(os.path.join(directory, 'tokenizer.json'), 'rb') as f:
            assert f.read() == tok_bytes, 'tokenizers differ: ' + name
        Wr, gr, head_r, norm_r = weights(directory)
        rot = np.load(rot_path)
        entry = dict(dir=directory, rot=rot_path, rot_sha256=sha256(rot_path), head=head_r, pairs={})
        for q in pairs.split('+'):
            s, t = (int(x) for x in q.split(':'))
            sc = scores(Wr, gr, rot['u_map_%d' % s][t])
            item = dict(compare(src_scores[s], sc, ids), **show(sc))
            # chance level: the source's random directions against their own mapped versions, and against the edit's
            ctl = []
            for k in range(rot['r_src_%d' % s].shape[0]):
                rs = scores(Ws, gs, rot['r_src_%d' % s][k] / np.linalg.norm(rot['r_src_%d' % s][k]))
                rr = scores(Wr, gr, rot['r_map_%d' % s][k, t])
                ctl.append(dict(mapped_random=compare(rs, rr, ids), edit_vs_random=compare(src_scores[s], rr, ids)))
            item['random_controls'] = ctl
            entry['pairs'][q] = item
            print(name, q, 'pearson %.3f spearman %.3f overlap %.2f' % (item['pearson'], item['spearman'], item['top_bottom_overlap']),
                  '| mapped random: pearson', [round(c['mapped_random']['pearson'], 3) for c in ctl],
                  '| edit vs random:', [round(c['edit_vs_random']['pearson'], 3) for c in ctl], flush=True)
        report['recipients'][name] = entry
        del Wr
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, 'read.json'), 'w') as f:
        json.dump(report, f, indent=1, ensure_ascii=False)


if __name__ == '__main__':
    main()
