from __future__ import annotations
import json
import numpy as np
import pytest
import torch
from helpers import write_file, run_cli
from ntdiff.train.target import log_target, matched_loss
from ntdiff.train.lr import width_lr


def test_write_read_roundtrip(runtime, monkeypatch):
    from ntdiff.file import read
    from ntdiff import common
    d = write_file(monkeypatch, runtime)
    z = np.load(d/'labels.npz')
    seqs = common.load_seqs(runtime.data)
    with torch.no_grad():
        for idx in common.batches(seqs, 16384, 0, shuffle=False):
            ids, att, tm, _ = common.collate(seqs, idx)
            b, e = runtime.base.to(torch.bfloat16), runtime.edit.to(torch.bfloat16)
            lb = (common.hidden(b, ids, att)[tm] @ b.lm_head.weight.t()).float().log_softmax(-1)
            le = (common.hidden(e, ids, att)[tm] @ e.lm_head.weight.t()).float().log_softmax(-1)
            rows = np.concatenate([np.arange(z['offset'][i],z['offset'][i+1]) for i in idx])
            for j,r in enumerate(rows):
                stored = z['ids'][r]; valid = stored >= 0
                union = set(lb[j].topk(2).indices.tolist()) | set(le[j].topk(2).indices.tolist())
                assert set(stored[valid]) == union
                assert len(set(stored[valid])) == sum(valid)
                np.testing.assert_array_equal(z['lp_b'][r,valid],lb[j,stored[valid]].numpy().astype(np.float16))
                np.testing.assert_array_equal(z['lp_e'][r,valid],le[j,stored[valid]].numpy().astype(np.float16))
                assert np.all(z['lp_b'][r,~valid] == 0) and np.all(z['lp_e'][r,~valid] == 0)
                mask = torch.tensor([i in union for i in range(8)])
                assert z['tail_b'][r] == lb[j].masked_fill(mask, -float('inf')).logsumexp(0).item()
                assert z['tail_e'][r] == le[j].masked_fill(mask, -float('inf')).logsumexp(0).item()
    assert (z['ids'] == -1).any()
    np.testing.assert_array_equal(z['ctail'],z['tail_e']-z['tail_b'])
    assert z['lp_b'].dtype == np.float16 and z['ctail'].dtype == np.float32
    monkeypatch.setattr(read,'R',str(runtime.root))
    out = runtime.root/'read'
    run_cli(monkeypatch,read,['--dump',d,'--seq-id','raw0_0','--q','0','--out',out])
    row = json.loads((out/'row_values.json').read_text())
    assert row['context'] == 'a' and row['written_next'] == 'b'
    assert len(row['candidates']) == (z['ids'][0]>=0).sum()


def test_dense_target_and_identity():
    torch.manual_seed(8)
    p0,pb,pe = [torch.randn(5,8).softmax(-1) for _ in range(3)]
    ids = torch.arange(8).expand(5,-1)
    d = pe.log()-pb.log()
    q = log_target(p0.log(),ids,d,torch.ones(5)).exp()
    dense = p0*pe/pb; dense /= dense.sum(-1,keepdim=True)
    torch.testing.assert_close(q,dense,atol=1e-7,rtol=1e-6)
    q0 = log_target(p0.log(),ids,d,torch.zeros(5)).exp()
    torch.testing.assert_close(q0,p0)
    z = torch.randn(5,8,requires_grad=True)
    lt = log_target(z.detach(),ids,d,torch.zeros(5))
    obj = matched_loss(z,lt,identity=True)
    obj[0].backward()
    assert obj[1].item() == 0 and torch.count_nonzero(z.grad) == 0


def test_sparse_tail_and_empty_slots():
    torch.manual_seed(12)
    z = torch.randn(3,7)
    ids = torch.tensor([[1,3,-1],[0,5,-1],[2,6,-1]])
    d = torch.randn(3,3); ct = torch.tensor([.5,-.4,.2]); al=torch.tensor([1.,0.,-1.])
    adjusted = (d-ct[:,None]).masked_fill(ids<0,0)
    q = log_target(z,ids,adjusted,al).exp()
    full=ct[:,None].expand_as(z).clone()
    for r in range(3):
        for k in range(2):full[r,ids[r,k]]=d[r,k]
    torch.testing.assert_close(q,(z+al[:,None]*full).softmax(-1))


def test_converter_boundaries_and_tail(runtime,monkeypatch):
    from ntdiff.file import convert
    src=write_file(monkeypatch,runtime)
    monkeypatch.setattr(convert,'R',str(runtime.root))
    assert convert.boundaries(runtime.tok,[0,1,2,3]) == ('abcd',[0,1,2,3,4])
    assert convert.boundaries(runtime.rec,[0,1,2]) == ('abcd',[0,2,3,4])
    out=runtime.root/'converted'
    run_cli(monkeypatch,convert,['--src',src,'--rec','models/recipient','--out',out])
    records=[json.loads(x) for x in (out/'seqs.jsonl').read_text().splitlines()]
    assert runtime.rec.decode(records[0]['ids']) == 'abcdabcdeabcdf'
    a=np.load(src/'labels.npz'); b=np.load(out/'labels.npz')
    # First source completion begins at char 1; recipient first prediction starts at char 2.
    assert records[0]['start'] == 1
    assert set(b['ids'][0][b['ids'][0]>=0]) == {runtime.rec.get_vocab()[runtime.tok.decode([i])] for i in a['ids'][1] if i>=0}
    assert np.isfinite(b['ctail']).all()


def test_grader_and_facts():
    from ntdiff.eval import _mathqa as q
    from ntdiff.eval.facts import first_answer
    from ntdiff.eval._regrade import rule
    text=r'\boxed{9}</think>noise</think> final \boxed{\frac{1}{2}}'
    pred,_=q.extract(text)
    assert pred == r'\frac{1}{2}'
    assert q.is_equiv(pred,r'\frac{1}{2}')
    assert q.extract(r'\boxed{9}</think> no answer')[0] is None
    assert not q.is_correct(None,'9')
    assert first_answer('New York, then York.', ['York','New York']) == 'New York'
    assert rule({'completion':'German. French','true':'French','new_A':'German','new_B':'Hindi'}) == 'new_A'


def test_lr():
    assert width_lr(1024)==1e-5
    assert width_lr(4096)==5e-6
    assert width_lr(2048)==1e-5*(.5**.5)
    with pytest.raises(ValueError):width_lr(0)


def test_hf_dtype_compatibility(monkeypatch):
    import transformers
    from ntdiff.common import hf_dtype_kwargs
    monkeypatch.setattr(transformers,'__version__','4.53.1')
    assert hf_dtype_kwargs(torch.float32)=={'torch_dtype':torch.float32}
    monkeypatch.setattr(transformers,'__version__','5.19.0')
    assert hf_dtype_kwargs(torch.float32)=={'dtype':torch.float32}


def test_converter_unmapped_and_unaligned(runtime,monkeypatch):
    from helpers import ToyTokenizer
    from transformers import AutoTokenizer
    from ntdiff.file import convert,stamp
    # Source has a multi-character token; recipient splits it. Candidate 'ab'
    # cannot map to any one recipient token and must be folded into the tail.
    stok=ToyTokenizer(['ab','c','d','e','f','g','h','a','b'])
    rtok=ToyTokenizer(list('abcdefgh'))
    monkeypatch.setattr(AutoTokenizer,'from_pretrained',lambda path,**kw: rtok if str(path).endswith('recipient') else stok)
    monkeypatch.setattr(convert,'R',str(runtime.root))
    src=runtime.root/'split_source';src.mkdir()
    (src/'seqs.jsonl').write_text(json.dumps({'id':'raw0_0','ids':[0,0,1], 'start':1})+'\n')
    ids=np.array([[0,1,-1,-1],[0,1,-1,-1]],np.int32)
    le=np.array([[np.log(.4),np.log(.2),0,0]]*2,np.float16)
    lb=np.array([[np.log(.2),np.log(.3),0,0]]*2,np.float16)
    te=np.array([np.log(.4)]*2,np.float32);tb=np.array([np.log(.5)]*2,np.float32)
    np.savez(src/'labels.npz',ids=ids,lp_e=le,lp_b=lb,offset=np.array([0,2],np.int64),tail_e=te,tail_b=tb,ctail=te-tb)
    (src/'meta.json').write_text(json.dumps({'orig':'base','edit':'edit','k':2}))
    stamp.stamp(str(src))
    out=runtime.root/'split_output'
    run_cli(monkeypatch,convert,['--src',src,'--rec','models/recipient','--out',out])
    z=np.load(out/'labels.npz')
    assert z['ids'].shape==(3,4)
    assert (z['ids'][1]==-1).all() and z['ctail'][1]==0
    assert z['ids'][0,0]==2 # 'c' is the only mapped candidate
    expected=convert.lse(float(te[0]),float(le[0,0]))
    assert z['tail_e'][0]==np.float32(expected)
