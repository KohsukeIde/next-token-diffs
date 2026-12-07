"""Regression checks for the public command paths; no models or GPU are loaded."""
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('recipe', sorted(p.name for p in (ROOT / 'configs').glob('*.sh')))
def test_recipe_relative_artifact_root(tmp_path, recipe):
    (tmp_path / 'artifact root').mkdir()
    env = dict(os.environ, NTDIFF_ROOT='artifact root', DRY_RUN='1', PYTHON=sys.executable)
    p = subprocess.run(['bash', str(ROOT / 'configs' / recipe)], cwd=tmp_path, env=env,
                       text=True, capture_output=True, check=True)
    argv = shlex.split(p.stdout)
    for flag in ('--init', '--files', '--out'):
        for value in argv[argv.index(flag) + 1].split('+'):
            assert Path(value).is_absolute()
            assert str(tmp_path / 'artifact root') in value
            assert value.count('artifact root') == 1


def test_rotation_wrapper_executes_exact_argv(tmp_path):
    artifact = tmp_path / 'artifact root'
    artifact.mkdir()
    # Also put the executable itself in a path containing spaces.
    fake = tmp_path / 'fake python'
    fake.write_text('#!' + sys.executable + '\nimport json,sys\nprint(json.dumps(sys.argv[1:]))\n')
    fake.chmod(0o755)
    env = dict(os.environ, NTDIFF_ROOT=str(artifact), PYTHON=str(fake), BIAS='1', RAW_STATES='1')
    p = subprocess.run(['bash', str(ROOT / 'scripts/rotation_edit.sh')], cwd=tmp_path, env=env,
                       text=True, capture_output=True, check=True)
    calls = [json.loads(line) for line in p.stdout.splitlines()]
    assert len(calls) == 5
    assert calls[0][calls[0].index('--base') + 1] == str(artifact / 'models/base')
    assert calls[0][calls[0].index('--file') + 1] == str(artifact / 'files/loop_random_text')
    assert '--raw-states' in calls[0] and '--raw-states' in calls[1]
    assert calls[-1][calls[-1].index('--bias-json') + 1] == str(artifact / 'runs/rotation_edit_base2b/bias_top/bias_top1024.json')


def test_rotation_wrapper_rejects_ignored_arguments(tmp_path):
    p = subprocess.run(['bash', str(ROOT / 'scripts/rotation_edit.sh'), '--fit', 'linear'], cwd=tmp_path,
                       env=dict(os.environ, NTDIFF_ROOT='/does/not/exist'), text=True, capture_output=True)
    assert p.returncode == 2
    assert 'environment overrides' in p.stderr
    assert 'No such file' not in p.stderr


def test_historical_endpoint_commands_pin_clamp():
    commands = [line for path in (ROOT / 'experiments/commands').glob('*.md')
                for line in path.read_text().splitlines() if '--target endpoint' in line]
    assert len(commands) == 18
    assert all('--endpoint-tail clamp' in line for line in commands)


def test_rotation_catalogue_uses_source_root():
    text = (ROOT / 'experiments/commands/rotation_edits.md').read_text()
    assert 'python experiments/rotation/' not in text
    assert 'python "$EXPERIMENTS/rotation/rdiff_write.py"' in text
