"""Offline tiny-model fixtures; CUDA routing is replaced only inside tests."""
from __future__ import annotations
import copy
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn


class ToyTokenizer:
    def __init__(self, pieces=None):
        self.pieces = pieces or list('abcdefgh')
        self.bos_token = None
        self.bos_token_id = None

    def __len__(self):
        return len(self.pieces)

    def get_vocab(self):
        return {p: i for i, p in enumerate(self.pieces)}

    def decode(self, ids, **kwargs):
        return ''.join(self.pieces[int(i)] for i in ids)

    def batch_decode(self, rows, **kwargs):
        return [self.decode(x) for x in rows]

    def __call__(self, text, **kwargs):
        ids = []
        while text:
            matches = [(len(p), i, p) for i, p in enumerate(self.pieces) if text.startswith(p)]
            if not matches:
                raise ValueError(text)
            _, i, p = max(matches)
            ids.append(i)
            text = text[len(p):]
        return {'input_ids': ids}

    def encode(self, text, **kwargs):
        return self(text, **kwargs)['input_ids']


class Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(8, 6)
        self.proj = nn.Linear(6, 6, bias=False)

    def forward(self, input_ids, attention_mask=None):
        return SimpleNamespace(last_hidden_state=self.proj(self.embed(input_ids)).tanh())


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = Backbone()
        self.lm_head = nn.Linear(6, 8, bias=False)
        self.config = SimpleNamespace(tie_word_embeddings=False, use_cache=False)


def cpu_runtime(monkeypatch, tmp_path):
    """Exercise production GPU bodies unchanged using CPU bf16 operations."""
    from transformers import AutoTokenizer
    from safetensors.torch import save_file
    from ntdiff import common
    from ntdiff.file import stamp
    torch.set_num_threads(1)
    torch.manual_seed(29)
    base = TinyModel()
    edit = copy.deepcopy(base)
    with torch.no_grad():
        edit.lm_head.weight.add_(torch.randn_like(edit.lm_head.weight) * .3)
    tok = ToyTokenizer()
    rec = ToyTokenizer(['ab', 'c', 'd', 'e', 'f', 'g', 'h', 'a', 'b'])
    root = Path(tmp_path)
    models = {'base': base, 'edit': edit}
    for name, model in models.items():
        d = root/'models'/name
        d.mkdir(parents=True)
        save_file(model.state_dict(), str(d/'model.safetensors'))
        (d/'config.json').write_text(json.dumps({'tie_word_embeddings': False}))
    data = root/'data.jsonl'
    seqs = [[0,1,2,3,0,1,2,3,4,0,1,2,3,5], [4,3,2,1,0,5], [1,0,2,0,1,2,3,0,1,2,3,4], [0,1,2,3,4,5,6,7]]
    data.write_text(''.join(json.dumps({'id': f'raw{i}_0', 'ids': s})+'\n' for i,s in enumerate(seqs)))

    def load(path, dtype, train=False):
        name = Path(path).name
        model = copy.deepcopy(models[name]).to(dtype)
        model.train(train)
        if not train:
            model.requires_grad_(False)
        return model

    monkeypatch.setattr(AutoTokenizer, 'from_pretrained', lambda path, **kw: rec if str(path).endswith('recipient') else tok)
    monkeypatch.setattr(torch.Tensor, 'cuda', lambda self, *a, **k: self)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'is_current_stream_capturing', lambda: False)
    monkeypatch.setattr(torch.cuda, 'empty_cache', lambda: None)
    # CUDA placement and autocast are test harness adaptations, never package changes.
    autocast = torch.autocast
    monkeypatch.setattr(torch, 'autocast', lambda device_type, **kw: autocast('cpu', **kw))
    for name in ('zeros', 'ones', 'empty', 'full', 'tensor', 'arange'):
        fn = getattr(torch, name)
        def factory(*args, _fn=fn, **kw):
            if kw.get('device') == 'cuda':
                kw['device'] = 'cpu'
            return _fn(*args, **kw)
        monkeypatch.setattr(torch, name, factory)
    adamw = torch.optim.AdamW
    def optimizer(*args, **kw):
        if 'fused' in kw:
            kw['fused'] = False
        return adamw(*args, **kw)
    monkeypatch.setattr(torch.optim, 'AdamW', optimizer)
    monkeypatch.setattr(common, 'R', str(root))
    monkeypatch.setattr(common, 'load_hf', load)
    monkeypatch.setattr(stamp, 'R', str(root))
    return SimpleNamespace(root=root, data=data, base=base, edit=edit, tok=tok, rec=rec, load=load)


def run_cli(monkeypatch, module, args):
    import sys
    monkeypatch.setattr(sys, 'argv', [module.__name__] + [str(x) for x in args])
    module.main()


def write_file(monkeypatch, runtime, name='file', module=None):
    from ntdiff.file import write
    module = module or write
    monkeypatch.setattr(module, 'R', str(runtime.root))
    monkeypatch.setattr(module, 'load_hf', runtime.load)
    output = runtime.root/name
    run_cli(monkeypatch, module, ['--edit','edit','--orig','base','--data',runtime.data,'--carrier','wiki','--k','2','--tail','1','--out',output])
    return output


def assert_arrays_equal(left, right):
    with np.load(Path(left)/'labels.npz') as a, np.load(Path(right)/'labels.npz') as b:
        assert a.files == b.files
        for key in a.files:
            assert a[key].dtype == b[key].dtype
            assert a[key].shape == b[key].shape
            assert a[key].tobytes() == b[key].tobytes(), key
    assert (Path(left)/'seqs.jsonl').read_bytes() == (Path(right)/'seqs.jsonl').read_bytes()
