"""CPU checks for six catalogue recipes; no model code or archive is required.

The summary inputs are selected by the documented Bash itself. A shell function
captures argv instead of launching Python, then each real script's parser prefix
validates the arguments without importing its model dependencies.
"""
import argparse
import ast
import os
from pathlib import Path
import re
import subprocess

import pytest


ROOT = Path(os.environ.get('NTDIFF_TEST_REPO', Path(__file__).resolve().parents[1]))
DOCS = Path(os.environ.get('NTDIFF_TEST_DOCS', ROOT))


def recipe(document, entry):
    text = (DOCS / 'experiments/commands' / document).read_text()
    anchor = text.index(f'<a id="run-{entry}"></a>')
    return re.search(r'```bash\n(.*?)```', text[anchor:], re.S).group(1)


def capture_recipe(tmp_path, document, entry):
    data = tmp_path / 'artifact root with spaces'
    data.mkdir(exist_ok=True)
    capture = tmp_path / 'argv.bin'
    env = dict(os.environ, NTDIFF_ROOT=str(data), EXPERIMENTS=str(ROOT / 'experiments'),
               ARGV_OUT=str(capture), LC_ALL='C')
    shell = 'python() { printf "%s\\0" "$@" > "$ARGV_OUT"; }\n' + recipe(document, entry)
    result = subprocess.run(['bash', '-eu', '-c', shell], env=env, text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    assert capture.exists(), result.stdout
    argv = capture.read_bytes().decode().rstrip('\0').split('\0')
    # Compile only the actual parser setup, stopping before parse_args or model work.
    source = Path(argv[0])
    tree = ast.parse(source.read_text())
    main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'main')
    prefix = []
    for node in main.body:
        if any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
               and n.func.attr == 'parse_args' for n in ast.walk(node)):
            break
        prefix.append(node)
    ns = {'argparse': argparse}
    exec(compile(ast.Module(body=prefix, type_ignores=[]), str(source), 'exec'), ns)
    args = ns['p'].parse_args(argv[1:])
    return data, args


@pytest.mark.parametrize('entry,kind', [(1841, 'rule'), (1842, 'rnd')])
def test_e2c_checkpoint_recipes(tmp_path, entry, kind):
    data, args = capture_recipe(tmp_path, 'reading.md', entry)
    # trial/ops/v7b_rest2_cluster.sh:41,46-47 uses wave140_e2c.txt:1-6 in this order.
    expected = [f'sub_random{k}_{kind}_lr1' for k in (1, 4, 16)]
    assert args.ckpts.split('+') == [f'{n}={data}/runs/consume/{n}/ckpt' for n in expected]
    assert args.facts == f'facts_{kind}.json'
    assert args.out == str(data / 'runs/py' / f'efE_v7e2c_{"r" if kind == "rule" else "d"}z/evals.json')


@pytest.mark.parametrize('entry,version', [(1945, 'b'), (2055, 'c'), (2089, 'd'), (2090, 'e')])
@pytest.mark.parametrize('populated', [False, True])
def test_summary_discovery_and_empty_arguments(tmp_path, entry, version, populated):
    data = tmp_path / 'artifact root with spaces'
    runroot = data / 'runs/py'
    runroot.mkdir(parents=True)
    if populated:
        for name in ('rule_eval_xf_olmo1b_A', 'rule_eval_xc1', 'rule_eval_xc1_A',
                     'rule_eval_v7abl', 'rule_eval_v7o9_A', 'rule_evalbig', 'rule_eval_other'):
            (runroot / name).mkdir()
            (runroot / name / 'rule_eval.json').write_text('{}')
        (runroot / 'rule_eval_v7a_nojson').mkdir()
        for name in ('efE_cf2_fixture', 'efE_rt_fixture', 'efE_v7_fixture', 'efE_xc_fixture',
                     'efE_xf_fixture', 'efE_xfb_fixture', 'efE_other'):
            (runroot / name).mkdir()
            (runroot / name / 'evals.json').write_text('{}')
        (runroot / 'efE_v7_empty').mkdir()
        for name in ('abz_raw_ruleA', 'sub_random4_ruleA', 'lin_source16', 'unrelated'):
            (runroot / name).mkdir()
            (runroot / name / 'meta.json').write_text('{}')
    _, args = capture_recipe(tmp_path, 'fact_analysis.md', entry)
    assert args.out == str(runroot / f'summary_v7{version}')
    if not populated:
        assert (args.rule_evals, args.evals, args.files) == ('', '', '')
        return
    # These ordered expectations come from v7d_cluster.sh:53-56, v7i_cluster.sh:13-17,
    # v7j_summary.sh:6-10 and v7p_summary.sh:6-10. Overlapping xc/xc1 and v7a/v7abl
    # patterns must not duplicate a directory; first-listed order controls winners.
    if version == 'b':
        rules = ['rule_eval_xc1', 'rule_eval_v7abl']
        evals = ['efE_v7_empty', 'efE_v7_fixture', 'efE_xc_fixture', 'efE_xf_fixture']
        files = ['abz_raw_ruleA', 'sub_random4_ruleA']
    else:
        rules = ['rule_eval_xf_olmo1b_A', 'rule_eval_xc1', 'rule_eval_xc1_A', 'rule_eval_v7abl']
        if version == 'e':
            rules += ['rule_eval_v7o9_A']
        rules += ['rule_evalbig']
        evals = ['efE_cf2_fixture', 'efE_rt_fixture', 'efE_v7_fixture', 'efE_xc_fixture',
                 'efE_xf_fixture', 'efE_xfb_fixture']
        files = ['abz_raw_ruleA', 'sub_random4_ruleA', 'lin_source16']
    for value, expected in [(args.rule_evals, rules), (args.evals, evals), (args.files, files)]:
        assert value.split('+') == [str(runroot / name) for name in expected]
        assert '*' not in value
