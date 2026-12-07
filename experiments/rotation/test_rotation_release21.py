"""Concrete ver21 regressions: destructive paths, incompatible tensors, zero term."""
import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from ckpt_delta import build, validate_destinations
from rdiff_apply import Moments, rank_one_diagnostic


def checkpoints(tmp_path, mismatched_embedding=False):
    dirs = []
    for name, value in [('base', 1.), ('a', 2.), ('b', 3.)]:
        p = tmp_path/name; p.mkdir(); dirs.append(str(p))
        state = {'weight': torch.full((2,2),value)}
        if mismatched_embedding:
            state['embedding'] = torch.ones(3 if name == 'base' else 5, 2)
        save_file(state, str(p/'model.safetensors'))
        (p/'config.json').write_text('{}')
    return dirs


@pytest.mark.parametrize('index', [0,1,2])
def test_output_alias_rejected_without_mutating_sources(tmp_path, index):
    paths=checkpoints(tmp_path)
    before=[(Path(p)/'model.safetensors').read_bytes() for p in paths]
    with pytest.raises(ValueError, match='alias'):
        build(*paths, paths[index], device='cpu')
    assert before==[(Path(p)/'model.safetensors').read_bytes() for p in paths]


def test_symlink_output_alias_rejected(tmp_path):
    paths=checkpoints(tmp_path)
    alias=tmp_path/'alias'; alias.symlink_to(paths[1], target_is_directory=True)
    with pytest.raises(ValueError, match='alias'):
        build(*paths, str(alias), device='cpu')


def test_existing_output_rejected(tmp_path):
    paths=checkpoints(tmp_path); out=tmp_path/'out';out.mkdir()
    file=out/'keep.txt';file.write_text('keep')
    with pytest.raises(FileExistsError, match='empty'):
        build(*paths,str(out),device='cpu')
    assert file.read_text()=='keep'


def test_equal_edited_tensor_still_must_match_base_shape(tmp_path):
    paths=checkpoints(tmp_path,mismatched_embedding=True)
    with pytest.raises(ValueError, match='shapes'):
        build(*paths,str(tmp_path/'out'),device='cpu')
    assert not (tmp_path/'out').exists()


@pytest.mark.parametrize('name', ['model.safetensors','config.json'])
def test_statistics_cannot_overwrite_checkpoint(tmp_path,name):
    paths=checkpoints(tmp_path);out=tmp_path/'out'
    with pytest.raises(ValueError, match='collides'):
        validate_destinations(*paths,str(out),str(out/name))
    with pytest.raises(FileExistsError):
        validate_destinations(*paths,None,str(Path(paths[0])/name))


def test_statistics_path_must_not_be_or_contain_the_output(tmp_path):
    paths=checkpoints(tmp_path); out=tmp_path/'out'
    with pytest.raises(ValueError, match='output directory'):
        validate_destinations(*paths,str(out),str(out))
    with pytest.raises(ValueError, match='output directory'):
        validate_destinations(*paths,str(out/'sub'),str(out))
    with pytest.raises(FileNotFoundError, match='statistics directory'):
        validate_destinations(*paths,str(out),str(tmp_path/'missing'/'stats.json'))
    validate_destinations(*paths,str(out),str(out/'stats.json'))           # beside the checkpoint, in the new folder
    dangling=tmp_path/'dangling.json'; dangling.symlink_to(tmp_path/'nowhere.json')
    with pytest.raises(FileExistsError):
        validate_destinations(*paths,None,str(dangling))


def test_zero_rank_one_term_has_serializable_diagnostics():
    a=torch.tensor([[1.,0.],[-1.,0.],[0.,1.],[0.,-1.]],dtype=torch.float64)
    moments=Moments(2,1);moments.add(a,a[:,:1])
    C,b,m,Ca,Cl,_=moments.rank_one_term(.1)
    assert torch.equal(C,torch.zeros_like(C))
    result=rank_one_diagnostic(C,b,m,Ca,Cl)
    assert result['relative_residual'] is None
    assert result['cosine_affine_rank1'] is None
    assert result['absolute_residual']==0
    assert result['fro_rank1']==0
    json.dumps(result,allow_nan=False)
