"""Cross-tokenizer alignment and checkpoint provenance (2026-12-03).
Usage: imported by rot_xfit, rot_xproxy and rot_xbuild; CPU-only helpers.
"""
import hashlib
import json
from pathlib import Path
import numpy as np
from xfam_convert import boundaries


def align_pairs(bounds_src, bounds_rec, skip_first):
    assert type(skip_first) is int and skip_first >= 0
    for bounds in (bounds_src, bounds_rec):
        assert len(bounds) >= 1 and bounds[-1] is not None
        defined = [x for x in bounds if x is not None]
        assert all(isinstance(x, (int, np.integer)) and not isinstance(x, bool) and x >= 0 for x in defined)
        assert all(a <= b for a, b in zip(defined, defined[1:])), 'nonmonotone boundaries'
    assert bounds_src[-1] == bounds_rec[-1], 'different text lengths'
    # Repeated offsets (zero-length tokens) match in occurrence order, never Cartesian products.
    src = [(i, b) for i, b in enumerate(bounds_src[1:]) if b is not None]
    rec = [(j, b) for j, b in enumerate(bounds_rec[1:]) if b is not None]
    ii, jj, p, q = [], [], 0, 0
    while p < len(src) and q < len(rec):
        i, a = src[p]
        j, b = rec[q]
        if a == b:
            if i >= skip_first:
                ii.append(i)
                jj.append(j)
            p += 1
            q += 1
        elif a < b:
            p += 1
        else:
            q += 1
    ii, jj = np.asarray(ii, dtype=np.int64), np.asarray(jj, dtype=np.int64)
    assert np.all(np.diff(ii) > 0) and np.all(np.diff(jj) > 0)
    return ii, jj


def checkpoint_files(directory):
    directory = Path(directory)
    single, index = directory / 'model.safetensors', directory / 'model.safetensors.index.json'
    assert single.is_file() or index.is_file(), 'expected a checkpoint weight file or index'
    if single.is_file() and not index.is_file():
        assert set(directory.glob('*.safetensors')) == {single}, 'unexpected extra shards'
        return None, [single]
    data = json.loads(index.read_bytes())
    weights = data['weight_map']
    assert isinstance(weights, dict) and weights
    assert all(isinstance(k, str) and k and isinstance(v, str) and v for k, v in weights.items())
    names = sorted(set(weights.values()))
    assert all(Path(n).name == n and n.endswith('.safetensors') for n in names)
    shards = [directory / n for n in names]
    assert all(p.is_file() for p in shards), 'missing shard'
    assert set(directory.glob('*.safetensors')) == set(shards), 'unexpected extra shards'
    if single.is_file():
        # Serial/FSDP exports can retain an index naming their one output file.
        # Accept that valid layout, but do not let a stale index describe it.
        assert shards == [single], 'index names other shards beside model.safetensors'
        from safetensors import safe_open
        with safe_open(str(single), framework='pt', device='cpu') as f:
            assert set(weights) == set(f.keys()), 'index/tensors disagree'
    return index, shards


def checkpoint_hash(directory):
    index, shards = checkpoint_files(directory)
    digest = hashlib.sha256()
    # Preserve the existing single-file digest, including rdiff_proj's historical
    # treatment of a redundant index. Multi-file layouts still hash the index.
    indexed_single = len(shards) == 1 and shards[0].name == 'model.safetensors'
    for path in ([index] if index is not None and not indexed_single else []) + shards:
        with path.open('rb') as f:
            for block in iter(lambda: f.read(1024 * 1024), b''):
                digest.update(block)
    return digest.hexdigest()


def paired_texts(src_tok, rec_tok, src_ids, rec_ids):
    # xfam_convert retains special tokens in decode and encodes with add_special_tokens=False:
    # it neither strips source specials nor adds a recipient BOS. Compare stored ids verbatim.
    src_text, src_bounds = boundaries(src_tok, src_ids)
    rec_text, rec_bounds = boundaries(rec_tok, rec_ids)
    assert src_text == rec_text, 'decoded sequence texts differ'
    return src_text, rec_text, src_bounds, rec_bounds


def assert_file_order(src_seqs, rec_seqs):
    assert src_seqs and rec_seqs
    assert [s[2] for s in src_seqs] == [s[2] for s in rec_seqs], 'sequence ids/order differ'


def read_diff(path, vocab_size):
    """rot_fit.read_diff validation with an explicit coordinate vocabulary."""
    assert type(vocab_size) is int and vocab_size > 0
    with open(Path(path) / 'seqs.jsonl') as f:
        seqs = [(r['ids'], r['start'], r['id']) for r in map(json.loads, f)]
    assert seqs
    for ids, start, _ in seqs:
        assert type(start) is int and 1 <= start < len(ids)
        assert all(type(i) is int and 0 <= i < vocab_size for i in ids)
    with np.load(Path(path) / 'labels.npz') as z:
        lab = {k: z[k] for k in ('ids', 'lp_b', 'lp_e', 'ctail', 'offset')}
    U, off = lab['ids'], lab['offset']
    assert U.dtype == np.int32 and U.ndim == 2 and U.shape[1] == 40
    assert np.all((U >= -1) & (U < vocab_size))
    su = np.sort(U, axis=1)
    assert not np.any((su[:, 1:] == su[:, :-1]) & (su[:, 1:] >= 0))
    assert off.dtype == np.int64 and off.shape == (len(seqs) + 1,) and off[0] == 0 and off[-1] == len(U)
    assert np.array_equal(np.diff(off), [len(s[0]) - s[1] for s in seqs])
    for key in ('lp_b', 'lp_e'):
        assert lab[key].shape == U.shape and lab[key].dtype == np.float16
        assert np.isfinite(lab[key][U >= 0]).all()
    assert lab['ctail'].shape == (len(U),) and lab['ctail'].dtype == np.float32
    assert np.isfinite(lab['ctail']).all()
    from rot_common import strong_rows
    lab['strong'] = strong_rows(U, lab['lp_b'], lab['lp_e'])
    lab['d'] = lab['lp_e'].astype(np.float32) - lab['lp_b'].astype(np.float32) - lab['ctail'][:, None]
    lab['d'][U < 0] = 0
    return seqs, lab
