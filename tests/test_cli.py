from __future__ import annotations
import os
from pathlib import Path
import subprocess
import sys
import pytest

MODULES = ['common','file.write','file.read','file.subset','file.shuffle','file.stamp','file.convert',
           'train.target','train.consume','train.consume_fsdp','train.lr','eval.math','eval.facts',
           'describe.bias','describe.copy_rule','controls.random_edit','controls.recipient_kl','sources.build','sources.text_only']

@pytest.mark.parametrize('name',MODULES)
def test_help(name):
    env=dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1]),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    p=subprocess.run([sys.executable,'-m','ntdiff.'+name,'--help'],env=env,text=True,capture_output=True,timeout=15)
    assert p.returncode==0, p.stderr
    assert 'usage:' in p.stdout

@pytest.mark.parametrize('name',['make_file','convert','train','eval_math','eval_facts','read_file','build_sources','export_text'])
def test_wrapper_dry_run(name):
    root=Path(__file__).resolve().parents[1]
    env=dict(os.environ,DRY_RUN='1',PYTHON=sys.executable,PYTHONPATH=str(root),MODEL_PATH='model with spaces')
    p=subprocess.run(['bash',str(root/'scripts'/f'{name}.sh')],env=env,text=True,capture_output=True,timeout=10)
    assert p.returncode==0,p.stderr
    assert '-m ntdiff.' in p.stdout
    if name=='train':
        p=subprocess.run(['bash',str(root/'scripts/train.sh')],env=dict(env,NPROC='2'),text=True,capture_output=True,timeout=10)
        assert 'torchrun --standalone --nproc-per-node 2 -m ntdiff.train.consume_fsdp' in p.stdout

@pytest.mark.parametrize('name', ['train', 'read_file'])
def test_wrapper_relative_root(tmp_path, name):
    import shlex
    root = Path(__file__).resolve().parents[1]
    (tmp_path / 'work').mkdir()
    env = dict(os.environ, DRY_RUN='1', NTDIFF_ROOT='work', PYTHON=sys.executable,
               PYTHONPATH=str(root), LR='0.001')
    p = subprocess.run(['bash', str(root / 'scripts' / f'{name}.sh')], cwd=tmp_path,
                       env=env, text=True, capture_output=True, check=True)
    args = shlex.split(p.stdout)
    files = args[args.index('--files') + 1]
    assert Path(files).is_absolute()
    assert files.count('work/files') == 1


def test_rotation_edit_dry_run(tmp_path):
    """The rotation-edit wrapper prints its five steps; FIT chooses the write (default: the post's)."""
    root = Path(__file__).resolve().parents[1]
    (tmp_path / 'work').mkdir()
    env = dict(os.environ, DRY_RUN='1', NTDIFF_ROOT='work', PYTHON=sys.executable)
    p = subprocess.run(['bash', str(root / 'scripts' / 'rotation_edit.sh')], cwd=tmp_path, env=env, text=True,
                       capture_output=True, check=True)
    steps = p.stdout.strip().split('\n')
    assert [s.split()[1].split('/')[-1] if s.split()[1] != '-m' else s.split()[2] for s in steps] == [
        'rdiff_write.py', 'rdiff_apply.py', 'ntdiff.describe.bias', 'bias_trunc.py', 'bias_head.py']
    assert '--fit linear' in steps[1] and '--map 15:15+19:19' in steps[1] and '--rank 4' in steps[1]
    assert 'bias_top1024.json' in steps[4] and '--tie untie' in steps[4]
    assert all(str(tmp_path) in s or '/private' + str(tmp_path) in s for s in steps)
    q = subprocess.run(['bash', str(root / 'scripts' / 'rotation_edit.sh')], cwd=tmp_path,
                       env=dict(env, BIAS='0', FIT='affine', REC='base27b', MAP='15:51+19:55+19:59'),
                       text=True, capture_output=True, check=True)
    two = q.stdout.strip().split('\n')
    assert len(two) == 2 and '--fit affine' in two[1] and 'models/base27b' in two[1] and '15:51+19:55+19:59' in two[1]
