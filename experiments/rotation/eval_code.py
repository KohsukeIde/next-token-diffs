"""HumanEval+/MBPP+ generation and isolated subprocess evaluation."""
import argparse
import ast
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import os
from pathlib import Path
import re
import resource
import signal
import subprocess
import sys
import tempfile
import time

# public: resolve research paths through NTDIFF_ROOT or experiments/_shared.
DS = Path(__import__("os").environ.get("NTDIFF_ROOT", ".")) / 'datasets' / 'evalplus'
TIMEOUT = {'humanevalplus': 30, 'mbppplus': 60}


def load_set(name):
    import pandas as pd
    return pd.read_parquet(DS / f'{name}_test.parquet').to_dict('records')


def build_prompt(row, name):
    if name == 'humanevalplus':
        return ('Complete the following Python function. Return the complete function '
                '(with its imports) in one ```python code block.\n\n```python\n'
                + row['prompt'] + '```')
    return (row['prompt'] + '\nYour code must pass this test:\n' + row['test_list'][0]
            + '\nReturn the solution in one ```python code block.')


def extract_code(text, row, name):
    text = text.rsplit('</think>', 1)[-1]
    blocks = re.findall(r'```([^\n`]*)\n(.*?)```', text, re.DOTALL)
    python = [body for label, body in blocks if label.strip().lower() == 'python']
    plain = [body for label, body in blocks if not label.strip()]
    candidates = python or plain
    if not candidates:
        return None
    code = candidates[-1]
    if name == 'humanevalplus':
        try:
            defines = any(isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                          and node.name == row['entry_point'] for node in ast.parse(code).body)
        except SyntaxError:
            defines = bool(re.search(r'^\s*(?:async\s+)?def\s+' + re.escape(row['entry_point'])
                                     + r'\s*\(', code, re.MULTILINE))
        if not defines:
            code = row['prompt'] + code
    return code


def limit_memory():
    resource.setrlimit(resource.RLIMIT_AS, (4 * 1024**3, 4 * 1024**3))


def execute_program(program, timeout):
    """Use the active venv's Python; retain only the stderr tail on failures."""
    env = os.environ.copy()
    env.pop('CUDA_VISIBLE_DEVICES', None)
    with tempfile.TemporaryDirectory(prefix='eval_code_', dir=os.environ.get('TMPDIR')) as td:
        path = Path(td) / 'solution.py'
        path.write_text(program, encoding='utf-8')
        # Exit status alone is insufficient: sys.exit(0) or os._exit(0) in a
        # candidate can skip all appended tests. Require normal return after
        # running the complete program. This is a grading check, not a sandbox.
        completed = Path(td) / 'completed'
        runner = Path(td) / 'runner.py'
        runner.write_text('import runpy, sys\nfrom pathlib import Path\n'
                          'program, completed = sys.argv[1:3]\n'
                          'sys.argv = [program]\n'
                          'runpy.run_path(program, run_name="__main__")\n'
                          'Path(completed).write_bytes(b"completed")\n', encoding='utf-8')
        # A file avoids unbounded in-memory capture, including noisy generated code.
        with tempfile.TemporaryFile() as err:
            proc = subprocess.Popen([sys.executable, str(runner), str(path), str(completed)], cwd=td, env=env,
                                    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                    stderr=err, preexec_fn=limit_memory, start_new_session=True)
            timed_out = False
            try:
                proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                timed_out = True
            finally:
                # Also reap descendants left behind by a completed candidate.
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
            # exit_ok is the verdict of before 2026-12-08 (exit status alone), kept so that old and new grades can be compared
            exit_ok = proc.returncode == 0 and not timed_out
            ok = exit_ok and completed.exists()
            result = {'ok': int(ok), 'timeout': timed_out, 'exit_ok': int(exit_ok)}
            if not ok:
                err.seek(0, os.SEEK_END)
                err.seek(max(0, err.tell() - 2000))
                result['stderr'] = err.read().decode('utf-8', errors='replace')[-500:]
            return result


def execute_sample(task):
    code, row, name = task
    if code is None:
        return {'ok': 0, 'timeout': False}
    program = code + '\n\n' + row['test']
    if name == 'humanevalplus':
        program += '\n\ncheck(' + row['entry_point'] + ')\n'
    return execute_program(program, TIMEOUT[name])


def execute_all(tasks):
    # Spawn avoids forking the CUDA runtime after vLLM generation.
    with ProcessPoolExecutor(max_workers=16, mp_context=multiprocessing.get_context('spawn')) as pool:
        return list(pool.map(execute_sample, tasks))


def write_json(path, value):
    with open(path, 'w') as f:
        json.dump(value, f, indent=1)


def canonical_check(rows, name, path):
    tasks = [(r['prompt'] + r['canonical_solution'] if name == 'humanevalplus' else r['code'],
              r, name) for r in rows]
    results = execute_all(tasks)
    rate = sum(r['ok'] for r in results) / len(results)
    write_json(path, {'set': name, 'pass@1': rate, 'threshold': 0.97,
                      'n_problems': len(rows), 'passed': rate >= 0.97,
                      'per_problem': [{'id': r['task_id'], **s} for r, s in zip(rows, results)]})
    if rate < 0.97:
        raise RuntimeError(f'Canonical pass rate {rate:.4f} < 0.97; see {path}')


def summarize(per):
    samples = [s for r in per for s in r['samples']]
    total = len(samples)
    counts = {'ok': sum(s['ok'] for s in samples), 'total': total,
              'cut': sum(s['finish'] == 'length' for s in samples),
              'tokens_sum': sum(s['tokens'] for s in samples),
              'verbatim_loop_end': sum(s['verbatim_loop_end'] for s in samples),
              'repetitive_end': sum(s['repetitive_end'] for s in samples),
              'extract_fail': sum(not s['extracted'] for s in samples),
              'timeout': sum(s['timeout'] for s in samples)}
    for metric, key in [('pass@1', 'ok'), ('cut_share', 'cut'), ('mean_tokens', 'tokens_sum'),
                        ('verbatim_loop_share', 'verbatim_loop_end'),
                        ('repetitive_end_share', 'repetitive_end'),
                        ('extract_fail_share', 'extract_fail'), ('timeout_share', 'timeout')]:
        counts[metric] = counts[key] / total if total else 0.0
    return counts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ckpt', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--set', required=True, choices=list(TIMEOUT))
    p.add_argument('--shard', required=True)
    p.add_argument('--max-tokens', type=int, default=32768)
    p.add_argument('--samples', type=int, default=4)
    p.add_argument('--thinking', type=int, default=1)
    p.add_argument('--canonical-out')
    p.add_argument('--ready-file')
    p.add_argument('--canonical-only', action='store_true')
    a = p.parse_args()
    i, k = map(int, a.shard.split('/'))
    if not 0 <= i < k or a.samples < 1 or a.max_tokens < 1:
        p.error('invalid shard, samples, or max-tokens')
    if (a.canonical_out or a.ready_file or a.canonical_only) and (i != 0 or not a.canonical_out):
        p.error('canonical options require shard 0 and --canonical-out')
    os.makedirs(a.out, exist_ok=True)
    rows = load_set(a.set)
    if a.canonical_out:
        canonical_check(rows, a.set, a.canonical_out)
        if a.ready_file:
            Path(a.ready_file).touch()
        if a.canonical_only:
            return
    from eval_math import Q
    import torch
    assert torch.cuda.is_available(), 'CUDA not available'
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer
    rows = rows[i::k]
    tok = AutoTokenizer.from_pretrained(a.ckpt)
    prompts = [tok.apply_chat_template([{'role': 'user', 'content': build_prompt(r, a.set)}],
               tokenize=False, add_generation_prompt=True, enable_thinking=bool(a.thinking)) for r in rows]
    llm = LLM(model=a.ckpt, dtype='bfloat16', gpu_memory_utilization=0.85,
              max_model_len=a.max_tokens + 2048, seed=0)
    sp = SamplingParams(n=a.samples, temperature=0.6, top_p=0.95, top_k=20,
                        presence_penalty=1.5, max_tokens=a.max_tokens, seed=0)
    t0 = time.time()
    outs = llm.generate(prompts, sp)
    if len(outs) != len(rows) or any(len(o.outputs) != a.samples for o in outs):
        raise RuntimeError('Unexpected generation count')
    per, tasks = [], []
    for row, out in zip(rows, outs):
        recs = []
        for s in out.outputs:
            if s.finish_reason not in ('stop', 'length'):
                raise RuntimeError(f'Unexpected finish reason: {s.finish_reason}')
            code = extract_code(s.text, row, a.set)
            loops = Q.loop_signals(s.text)
            recs.append({'finish': s.finish_reason, 'tokens': len(s.token_ids),
                         'extracted': code is not None,
                         **{key: loops[key] for key in ('verbatim_loop_end', 'repetitive_end')}})
            if os.environ.get('SAVE_TEXT') == '1':   # 2026-12-03: keep the text and where the thinking ends (default off)
                closed = '</think>' in s.text
                recs[-1].update(closed_think=closed, chars=len(s.text),
                                think_chars=len(s.text.rsplit('</think>', 1)[0]) if closed else len(s.text), text=s.text)
            tasks.append((code, row, a.set))
        per.append({'id': row['task_id'], 'samples': recs})
    results = iter(execute_all(tasks))
    for row in per:
        for sample in row['samples']:
            sample.update(next(results))
    scores = {'set': a.set, 'ckpt': a.ckpt, 'shard': a.shard, 'thinking': a.thinking,
              'samples': a.samples, 'max_tokens': a.max_tokens, 'n_problems': len(rows),
              'example_prompt': prompts[0] if prompts else None,
              'seconds': round(time.time() - t0), **summarize(per)}
    write_json(Path(a.out) / 'per_problem.json', per)
    write_json(Path(a.out) / 'scores.json', scores)
    print(json.dumps(scores), flush=True)


if __name__ == '__main__':
    main()
