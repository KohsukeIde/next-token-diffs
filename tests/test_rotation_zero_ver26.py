"""A valid zero-control record must yield finite JSON diagnostics."""
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest


spec = importlib.util.spec_from_file_location(
    'rotation_read_zero', Path(__file__).resolve().parents[1]
    / 'experiments' / 'rotation' / 'rdiff_read.py')
reader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reader)


@pytest.mark.parametrize('mode', ['legacy', 'normalized-v1'])
@pytest.mark.parametrize('case', ['all_zero', 'zero_gamma', 'zero_kl'])
def test_zero_and_asymmetric_records(tmp_path, monkeypatch, mode, case):
    n, start = 128, 2
    sequences = [i % 3 for i in range(n)]
    (tmp_path/'seqs.jsonl').write_text(json.dumps(dict(ids=sequences, start=start, id='control'))+'\n')
    ids = np.tile(np.arange(3, dtype=np.int32), (n-start, 1))
    lb = np.tile(np.log([.6, .3, .1]), (n-start, 1)).astype(np.float16)
    le = np.tile(np.log([.3, .5, .2]), (n-start, 1)).astype(np.float16) if case == 'zero_gamma' else lb.copy()
    np.savez(tmp_path/'labels.npz', ids=ids, lp_b=lb, lp_e=le, offset=np.array([0, n-start]))
    gamma = np.linspace(.1, 2., n, dtype=np.float16)[:, None] if case == 'zero_kl' else np.zeros((n, 1), np.float16)
    # The complete writer schema, including a valid zero-energy basis.
    np.savez(tmp_path/'rdiff.npz', layers=np.array([3]), seq_index=np.array([0]),
             offset=np.array([0, n]), U_3=np.eye(8)[:, :1],
             eig_3=np.array([np.square(gamma.astype(float)).sum()]), gamma_3=gamma)
    tokenizer = SimpleNamespace(decode=lambda values: ' '.join('token'+str(v) for v in values))
    monkeypatch.setitem(sys.modules, 'transformers', SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda path: tokenizer)))
    out = tmp_path/'out'
    monkeypatch.setattr(sys, 'argv', ['rdiff_read.py', '--rdiff', str(tmp_path), '--file', str(tmp_path),
                                     '--tok', 'local-test-double', '--out', str(out), '--top', '2', '--kl-mode', mode])
    with np.errstate(divide='raise', invalid='raise'):
        reader.main()
    def reject_nonfinite(value):
        raise AssertionError('non-standard JSON constant: '+value)
    report = json.loads((out/'read.json').read_text(), parse_constant=reject_nonfinite)
    item = report['layers']['3']
    assert report['kl_mode'] == mode and report['positions'] == n-start
    assert item['pearson'] is None and item['spearman'] is None
    assert len(item['top_positions']) == 2
    assert set(item['share']) == set(item['random_share']) == {'0.01', '0.05', '0.1'}
    if case == 'zero_gamma':
        assert item['kl_mean'] > 0
        assert all(np.isfinite(v) for v in item['share'].values())
        assert all(np.isfinite(v) for v in item['random_share'].values())
    else:
        assert item['kl_mean'] == 0
        assert all(v is None for v in item['share'].values())
        assert all(v is None for v in item['random_share'].values())
    if case == 'zero_kl':
        assert item['current_token_share']
        assert sum(value for _, value in item['current_token_share']) == pytest.approx(1., abs=2e-4)
    else:
        assert item['current_token_share'] == []


def test_constant_positive_kl_has_defined_concentration():
    with np.errstate(divide='raise', invalid='raise'):
        result = reader.compare(np.arange(200, dtype=float), np.ones(200))
    assert result['pearson'] is None and result['spearman'] is None
    assert result['kl_mean'] == 1.
    assert result['share'] == {'0.01': .01, '0.05': .05, '0.1': .1}
    assert result['random_share'] == result['share']
    json.dumps(result, allow_nan=False)
