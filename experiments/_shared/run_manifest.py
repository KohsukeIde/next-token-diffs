#!/usr/bin/env python3
# public: standard PBS_* environment-variable reads are preserved unchanged when present; description neutralized.
"""Write RUN_MANIFEST.json into a cluster job's output directory, so that every result traces
back to its exact setup (owner 2026-10-25, D-20261025-2; `policy/cluster/submission.md` §7).

    python3 run_manifest.py start  --out "$OUT" --cmd "<command>" [--config F ...] [--data P ...]
                                   [--seed N] [--repo DIR] [--code-root DIR] [--python PY] [--rtype RTYPE]
                                   [--train-list F --eval-list F [--allow-overlap]]
                                   [--teacher-ckpt P --eval-ckpt P [--self-distill]]
    python3 run_manifest.py check  --out "$OUT" || exit 1
    python3 run_manifest.py finish --out "$OUT" --status $? [--peak-mem-gb X --device-mem-gb Y]

`start` records the git repository and commit (a dirty tree's diff is saved beside the manifest
as RUN_MANIFEST.diff, with its sha256), the command line, a copy and sha256 of every config file,
each data path with a cheap file-list hash (names and sizes, never file contents), the seed, the
scheduler job id, queue and other scheduler variables, the node hostnames, the resource type, the job
interpreter's version and the sha256 of its `pip freeze`, and the start time. `finish` adds the
end time, the exit status and the duration, and the peak and device memory the job measured.

Code and packages outside git and pip (incident I094: 74 manifests of a project held a null
commit and a null pip-freeze hash). With no commit (not a git work tree, no commit yet, or no git),
`start` hashes the source files under `--code-root` (default: `--repo`, else the current directory)
into `code_files` (relative path -> sha256) and `code_sha`, the sha256 of the path-sorted
`<sha256>  <path>` lines (the `sha256sum` format). Source is CODE_EXTS up to CODE_FILE_BYTES each; a
larger file is named in `code_files_large`, not hashed. The walk stops at CODE_FILE_LIMIT files or
LIST_LIMIT entries (`code_files_truncated`, and an error), never follows a directory symlink, and
skips dot directories, SKIP_DIRS, virtual environments (VENV_DIRS, or a directory holding
`pyvenv.cfg` or `conda-meta`), data and output directories (DATA_DIRS) unless they hold
`__init__.py`, any directory holding a RUN_MANIFEST.json, and the job's own output directory. With no
`pip freeze` (no pip, or it failed), the interpreter's `importlib.metadata` gives `package_list`
(sorted `name==version`) and `package_list_sha256`; `package_source` says which one was used.

The split and the teacher (D-20261025-3): `--train-list` and `--eval-list` name text files with one
data file per line; `start` saves each sorted list beside the manifest (RUN_MANIFEST_splits/) with
its sha256 (`train_files_sha`, `eval_files_sha`), and hashes `--teacher-ckpt` and `--eval-ckpt`
(`teacher_ckpt_sha`, `eval_ckpt_sha`). `check` exits 1 when train and eval share a file, unless
`--allow-overlap` was declared, or when the teacher is the evaluated checkpoint, unless
`--self-distill` was declared; without the lists it prints one WARN line. It also exits 1 when the
manifest names no code (neither `git.commit` nor `code_sha`) or no packages (neither
`python.pip_freeze_sha256` nor `python.package_list_sha256`), and each FAIL line names the field and
the fix. `check` is the one subcommand that can stop a job, so the job script calls it as
`check ... || exit 1`.

Tracing a result back to its run (D-20261025-2: results are chosen for a paper later, so each must
lead back to its setup). Run these on the cluster, next to the results; the manifests and the index
stay there.

    python3 run_manifest.py index <root>... --out runs.jsonl
    python3 run_manifest.py find --index runs.jsonl [--sha PREFIX] [--code-sha PREFIX] [--config SUBSTR]
                                 [--config-sha PREFIX] [--seed N] [--cmd SUBSTR] [--path SUBSTR]
                                 [--status ok|failed|running] [--since YYYY-MM-DD] [--json]
    python3 run_manifest.py trace <file-or-dir>

`index` walks the roots with os.scandir, never following a symlink and skipping dot directories,
`__pycache__`, `wandb` and checkpoint directories (SKIP_DIRS, SKIP_PREFIXES), and replaces the index
atomically with one JSON line per manifest: its path, job id, host (the first node), nodes, start
and end time, exit status, commit, dirty flag, code_sha, command, each config's path and sha256, the
seed, and the split and teacher fields the manifest carries. A directory it cannot list, or a manifest it
cannot parse, counts as unreadable. `find` prints the runs that match every filter, newest first by
start time, one line each (run directory, job id, end time, exit status, commit[:8], seed,
command), or the full index lines with `--json`; `running` means no end time, `--since` compares the
UTC start date, and it exits 1 when nothing matches. `trace` walks up from a results file or a figure
input to the nearest RUN_MANIFEST.json and pretty-prints it; it exits 1 when there is none.

Standard library only, Python 3.9+. `start` and `finish` never fail the job: every error is
recorded in the manifest's `errors` list, the exit status is always 0, and each prints one line. Keep
`_clock.py` beside this file (the harness's one clock seam); copied alone, it dates the
manifest by the file system's timestamp of its own write and says so in `time_source`.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

MANIFEST = "RUN_MANIFEST.json"
DIFF = "RUN_MANIFEST.diff"
CONFIG_DIR = "RUN_MANIFEST_configs"
SPLIT_DIR = "RUN_MANIFEST_splits"
SCHEMA = "run-manifest/1"
LIST_LIMIT = 200_000  # files listed per data directory (entries walked under a code root) before truncation
TIMEOUT = 120
# `index` never descends into these (nor into dot directories): caches, logger mirrors and
# checkpoint trees hold many files and no manifest.
SKIP_DIRS = frozenset({"__pycache__", "wandb", "checkpoints", "checkpoint", "ckpt", "ckpts", "node_modules",
                       CONFIG_DIR, SPLIT_DIR})
SKIP_PREFIXES = ("checkpoint-", "checkpoint_", "global_step")
SPLIT_FIELDS = ("train_files_sha", "eval_files_sha", "train_files_count", "eval_files_count",
                "train_files_list", "eval_files_list", "allow_overlap", "self_distill",
                "teacher_ckpt_sha", "eval_ckpt_sha")
CMD_WIDTH = 80  # characters of the command in a `find` line
# The code identity of a job outside git: which files count as source, and what the walk skips
# beyond dot directories, SKIP_DIRS and SKIP_PREFIXES.
CODE_EXTS = frozenset({".py", ".sh", ".yaml", ".yml", ".json", ".toml"})
CODE_FILE_BYTES = 1 << 20  # a larger file under the code root is data: named, not hashed
CODE_FILE_LIMIT = 5000  # source files hashed before the listing is marked truncated
VENV_DIRS = frozenset({"venv", "site-packages", "dist-packages"})
VENV_MARKERS = ("pyvenv.cfg", "conda-meta")
DATA_DIRS = frozenset({"data", "datasets", "outputs", "output", "results", "logs", "mlruns", "lightning_logs"})
PACKAGES = ("import importlib.metadata as m\n"
            "names = {'%s==%s' % (d.metadata['Name'], d.version) for d in m.distributions() if d.metadata['Name']}\n"
            "print('\\n'.join(sorted(names)))\n")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _stamp(out: Path) -> Dict[str, str]:
    """The current instant in UTC ISO 8601, and where it came from."""
    try:
        import _clock  # type: ignore
    except Exception:  # noqa: BLE001 (preserve the standalone clock fallback)
        _clock = None
    if _clock is not None:
        return {"time": _clock.now().isoformat(), "time_source": "clock"}
    probe = out / ".run_manifest_clock"
    probe.write_bytes(b"")
    mtime = probe.stat().st_mtime
    probe.unlink()
    return {"time": dt.datetime.fromtimestamp(mtime, tz=dt.timezone.utc).isoformat(),
            "time_source": "file system mtime (_clock.py not beside run_manifest.py)"}


def _run(args: List[str], cwd: Optional[Path] = None) -> subprocess.CompletedProcess:
    return subprocess.run(args, cwd=str(cwd) if cwd else None, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, timeout=TIMEOUT, check=False)


def _strip_userinfo(url: str) -> str:
    """A remote URL without credentials (`https://user:token@host/x` -> `https://host/x`)."""
    if "://" in url and "@" in url.split("://", 1)[1].split("/", 1)[0]:
        scheme, rest = url.split("://", 1)
        return scheme + "://" + rest.split("@", 1)[1]
    return url


def _git(repo: Path, out: Path, errors: List[str]) -> Dict[str, Any]:
    top = _run(["git", "rev-parse", "--show-toplevel"], repo)
    if top.returncode != 0:
        errors.append("git: %s is not inside a git work tree" % repo)
        return {"repo": str(repo), "commit": None}
    root = Path(top.stdout.decode().strip())
    info: Dict[str, Any] = {"repo": str(root)}
    info["commit"] = _run(["git", "rev-parse", "HEAD"], root).stdout.decode().strip() or None
    remote = _run(["git", "remote", "get-url", "origin"], root)
    info["remote"] = _strip_userinfo(remote.stdout.decode().strip()) if remote.returncode == 0 else None
    status = _run(["git", "status", "--porcelain"], root).stdout.decode()
    info["dirty"] = bool(status.strip())
    info["untracked"] = sorted(line[3:] for line in status.splitlines() if line.startswith("?? "))
    info["diff"] = None
    info["diff_sha256"] = None
    if info["dirty"]:
        diff = _run(["git", "diff", "HEAD", "--binary"], root).stdout
        (out / DIFF).write_bytes(diff)
        info["diff"] = DIFF
        info["diff_sha256"] = _sha256_bytes(diff)
    return info


def _configs(paths: List[str], out: Path, errors: List[str]) -> List[Dict[str, Any]]:
    records = []
    for index, raw in enumerate(paths):
        path = Path(raw)
        if not path.is_file():
            errors.append("config not found: %s" % raw)
            records.append({"path": str(path.resolve()), "sha256": None, "copy": None})
            continue
        target = out / CONFIG_DIR / ("%02d_%s" % (index, path.name))
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        records.append({"path": str(path.resolve()), "sha256": _sha256_file(path),
                        "copy": str(target.relative_to(out))})
    return records


def _data(paths: List[str], errors: List[str]) -> List[Dict[str, Any]]:
    """Each path with a cheap identity: a file's size and mtime; a directory's file count, total
    size and the sha256 of its sorted `relative path<TAB>size` listing."""
    records = []
    for raw in paths:
        path = Path(raw)
        record: Dict[str, Any] = {"path": str(path.resolve())}
        if path.is_file():
            st = path.stat()
            record.update(kind="file", bytes=st.st_size,
                          mtime=dt.datetime.fromtimestamp(st.st_mtime, tz=dt.timezone.utc).isoformat())
        elif path.is_dir():
            lines, total, truncated = [], 0, False
            for dirpath, dirnames, filenames in os.walk(path):
                dirnames.sort()
                for name in sorted(filenames):
                    if len(lines) >= LIST_LIMIT:
                        truncated = True
                        break
                    full = Path(dirpath) / name
                    size = full.stat().st_size if full.exists() else -1
                    total += max(size, 0)
                    lines.append("%s\t%d" % (full.relative_to(path).as_posix(), size))
                if truncated:
                    break
            record.update(kind="directory", files=len(lines), bytes=total, truncated=truncated,
                          listing_sha256=_sha256_bytes("\n".join(lines).encode("utf-8")))
        else:
            errors.append("data path not found: %s" % raw)
            record.update(kind="missing")
        records.append(record)
    return records


def _splits(args: argparse.Namespace, out: Path, errors: List[str]) -> Dict[str, Any]:
    """The sorted train and eval file lists, saved beside the manifest, and the checkpoint shas."""
    fields: Dict[str, Any] = {"allow_overlap": args.allow_overlap, "self_distill": args.self_distill}
    for name, raw in (("train", args.train_list), ("eval", args.eval_list)):
        fields["%s_files_sha" % name] = fields["%s_files_list" % name] = fields["%s_files_count" % name] = None
        if raw is None:
            continue
        path = Path(raw)
        if not path.is_file():
            errors.append("%s list not found: %s" % (name, raw))
            continue
        entries = sorted({line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()})
        data = ("\n".join(entries) + "\n").encode("utf-8")
        target = out / SPLIT_DIR / ("%s.txt" % name)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        fields.update({"%s_files_sha" % name: _sha256_bytes(data), "%s_files_count" % name: len(entries),
                       "%s_files_list" % name: str(target.relative_to(out))})
    for name, raw in (("teacher", args.teacher_ckpt), ("eval", args.eval_ckpt)):
        fields["%s_ckpt_sha" % name] = None
        if raw is None:
            continue
        if not Path(raw).is_file():
            errors.append("%s checkpoint not found: %s" % (name, raw))
            continue
        fields["%s_ckpt_sha" % name] = _sha256_file(Path(raw))
    return fields


def _nodes() -> List[str]:
    nodefile = os.environ.get("PBS_NODEFILE")
    if nodefile and Path(nodefile).is_file():
        seen: List[str] = []
        for line in Path(nodefile).read_text(encoding="utf-8", errors="replace").splitlines():
            if line.strip() and line.strip() not in seen:
                seen.append(line.strip())
        if seen:
            return seen
    return [socket.gethostname()]


def _python(interpreter: str, errors: List[str]) -> Dict[str, Any]:
    info: Dict[str, Any] = {"executable": interpreter, "version": None, "pip_freeze_sha256": None,
                            "packages": None, "package_list": None, "package_list_sha256": None,
                            "package_source": None}
    version = _run([interpreter, "-c", "import sys; print(sys.version)"])
    if version.returncode == 0:
        info["version"] = version.stdout.decode().strip()
    else:
        errors.append("python: %s did not run" % interpreter)
        return info
    try:
        freeze: Optional[subprocess.CompletedProcess] = _run([interpreter, "-m", "pip", "freeze"])
    except subprocess.TimeoutExpired:
        freeze = None
    if freeze is not None and freeze.returncode == 0:
        info["pip_freeze_sha256"] = _sha256_bytes(freeze.stdout)
        info["packages"] = len([l for l in freeze.stdout.decode().splitlines() if l.strip()])
        info["package_source"] = "pip freeze"
        return info
    try:  # no pip in the job's environment (I094)
        listed: Optional[subprocess.CompletedProcess] = _run([interpreter, "-c", PACKAGES])
    except subprocess.TimeoutExpired:
        listed = None
    if listed is None or listed.returncode != 0:
        errors.append("no pip freeze and no importlib.metadata package list under %s" % interpreter)
        return info
    packages = sorted({line.strip() for line in listed.stdout.decode().splitlines() if line.strip()})
    info.update(package_list=packages, packages=len(packages), package_source="importlib.metadata",
                package_list_sha256=_sha256_bytes(("\n".join(packages) + "\n").encode("utf-8")))
    return info


def _skip_code_dir(entry: "os.DirEntry[str]", out: str) -> bool:
    """Whether the code walk leaves this directory out: not source, or a run's output."""
    name, path = entry.name, entry.path
    if name.startswith(".") or name in SKIP_DIRS or name.startswith(SKIP_PREFIXES) or name in VENV_DIRS:
        return True
    if os.path.realpath(path) == out or os.path.exists(os.path.join(path, MANIFEST)):
        return True
    if any(os.path.exists(os.path.join(path, marker)) for marker in VENV_MARKERS):
        return True
    return name in DATA_DIRS and not os.path.isfile(os.path.join(path, "__init__.py"))


def _code(root: Path, out: Path, errors: List[str]) -> Dict[str, Any]:
    """Per-file sha256 of the source files under the code root, and their combined `code_sha`."""
    files: Dict[str, str] = {}
    large: List[str] = []
    truncated = False
    seen = 0
    stack = [str(root)]
    while stack and not truncated:
        top = stack.pop()
        try:
            with os.scandir(top) as listing:
                entries = sorted(listing, key=lambda entry: entry.name)
        except OSError as exc:
            errors.append("code: cannot list %s (%s)" % (top, type(exc).__name__))
            continue
        seen += len(entries)
        if seen > LIST_LIMIT:  # a code root that is a home or data directory: stop, do not crawl it
            truncated = True
            break
        for entry in entries:
            if entry.is_dir(follow_symlinks=False):
                if not _skip_code_dir(entry, str(out)):
                    stack.append(entry.path)
                continue
            if (os.path.splitext(entry.name)[1].lower() not in CODE_EXTS or entry.name.startswith(MANIFEST)
                    or not entry.is_file()):
                continue
            rel = Path(entry.path).relative_to(root).as_posix()
            if entry.stat().st_size > CODE_FILE_BYTES:
                large.append(rel)
                continue
            if len(files) >= CODE_FILE_LIMIT:
                truncated = True
                break
            try:
                files[rel] = _sha256_file(Path(entry.path))
            except OSError as exc:
                errors.append("code: cannot read %s (%s)" % (rel, type(exc).__name__))
    if truncated:
        errors.append("code: the walk of %s stopped at %d source files or %d entries, so code_sha covers part "
                      "of it; pass --code-root <the code directory>" % (root, CODE_FILE_LIMIT, LIST_LIMIT))
    if not files:
        errors.append("code: no commit and no source file (%s) under %s; pass --code-root <the code "
                      "directory>" % (" ".join(sorted(CODE_EXTS)), root))
    lines = "".join("%s  %s\n" % (files[rel], rel) for rel in sorted(files))
    return {"code_root": str(root), "code_files": files, "code_files_large": sorted(large),
            "code_files_truncated": truncated,
            "code_sha": _sha256_bytes(lines.encode("utf-8")) if files else None}


def _write(out: Path, manifest: Dict[str, Any]) -> None:
    tmp = out / (MANIFEST + ".tmp")
    tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, out / MANIFEST)


def start(args: argparse.Namespace) -> str:
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    errors: List[str] = []
    stamp = _stamp(out)
    manifest: Dict[str, Any] = {
        "schema": SCHEMA,
        "out": str(out),
        "start_time": stamp["time"],
        "time_source": stamp["time_source"],
        "cwd": os.getcwd(),
        "command": args.cmd,
        "seed": args.seed,
        "rtype": args.rtype or os.environ.get("RTYPE"),
        "pbs": {k: v for k, v in sorted(os.environ.items()) if k.startswith("PBS_")},
        "nodes": _nodes(),
        "errors": errors,
    }
    for key, build in (("git", lambda: _git(Path(args.repo or os.getcwd()), out, errors)),
                       ("configs", lambda: _configs(args.config, out, errors)),
                       ("data", lambda: _data(args.data, errors)),
                       ("python", lambda: _python(args.python or sys.executable, errors))):
        try:
            manifest[key] = build()
        except Exception as exc:  # noqa: BLE001  (the job never fails because of its manifest)
            errors.append("%s: %s: %s" % (key, type(exc).__name__, exc))
            manifest[key] = None
    git = manifest.get("git") or {}
    manifest["code_sha"] = None
    if not git.get("commit"):  # outside git the source files are the code's identity (I094)
        try:
            manifest.update(_code(Path(args.code_root or args.repo or os.getcwd()).resolve(), out, errors))
        except Exception as exc:  # noqa: BLE001  (the job never fails because of its manifest)
            errors.append("code: %s: %s" % (type(exc).__name__, exc))
    try:
        manifest.update(_splits(args, out, errors))
    except Exception as exc:  # noqa: BLE001  (the job never fails because of its manifest)
        errors.append("splits: %s: %s" % (type(exc).__name__, exc))
    _write(out, manifest)
    if git.get("commit"):
        identity = "commit %s" % git["commit"][:12]
    else:
        identity = "no commit, code_sha %s" % (manifest["code_sha"] or "none")[:12]
    warn = "" if manifest.get("train_files_sha") and manifest.get("eval_files_sha") else (
        "; WARN no --train-list/--eval-list: leakage and split are unchecked")
    return "run_manifest: wrote %s (%s%s, %d error(s))%s" % (
        out / MANIFEST, identity, ", dirty diff saved" if git.get("dirty") else "", len(errors), warn)


def check_result_for_decision(manifest, receipt):
    try:
        from result_audit import validate_result_audit
    except ModuleNotFoundError as exc:
        raise SystemExit("check: needs result_audit, which is not part of the public release") from exc
    return validate_result_audit(receipt, [manifest])


def check(args: argparse.Namespace) -> int:
    """1 when the manifest identifies no code or no packages, when train and eval share files, or
    when the teacher is the evaluated checkpoint, undeclared."""
    out = Path(args.out).resolve()
    manifest = json.loads((out / MANIFEST).read_text(encoding="utf-8"))
    problems = []
    if getattr(args, "for_decision", False):
        audit_path = getattr(args, "audit", None)
        if not audit_path:
            problems.append("audit: --for-decision requires --audit <receipt.json>")
        else:
            try:
                receipt = json.loads(Path(audit_path).read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                problems.append("audit: cannot read receipt: " + str(exc))
            else:
                problems.extend(check_result_for_decision(manifest, receipt))
                if isinstance(receipt, dict) and receipt.get("verdict") == "unaudited":
                    print("run_manifest: WARN audit pending (codex usage limit): the decision proceeds "
                          "unaudited; rerun result_audit.py run when codex returns")
    if not (manifest.get("git") or {}).get("commit") and not manifest.get("code_sha"):
        problems.append("no code identity: git.commit and code_sha are both null; run the job from a git "
                        "checkout with a commit, or pass start --code-root <the code directory> so its source "
                        "files are hashed")
    python = manifest.get("python") or {}
    if not python.get("pip_freeze_sha256") and not python.get("package_list_sha256"):
        problems.append("no package identity: python.pip_freeze_sha256 and python.package_list_sha256 are both "
                        "null; pass start --python <the job's interpreter> (one with pip, or Python 3.8+ for "
                        "importlib.metadata)")
    if manifest.get("train_files_sha") and manifest.get("eval_files_sha"):
        def entries(name: str) -> set:
            return set((out / manifest["%s_files_list" % name]).read_text(encoding="utf-8").split("\n")) - {""}

        shared = sorted(entries("train") & entries("eval"))
        if shared and not manifest.get("allow_overlap"):
            problems.append("train and eval share %d files (first: %s); fix the split or declare the overlap "
                            "with start --allow-overlap" % (len(shared), shared[0]))
    else:
        print("run_manifest: WARN no train and eval file lists: leakage and split are unchecked "
              "(start --train-list F --eval-list F)")
    teacher, evaluated = manifest.get("teacher_ckpt_sha"), manifest.get("eval_ckpt_sha")
    if teacher and teacher == evaluated and not manifest.get("self_distill"):
        problems.append("teacher checkpoint equals the evaluated checkpoint; fix it or declare start --self-distill")
    for problem in problems:
        print("run_manifest: FAIL %s" % problem)
    if not problems:
        print("run_manifest: check passed for %s" % (out / MANIFEST))
    return 1 if problems else 0


def finish(args: argparse.Namespace) -> str:
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    path = out / MANIFEST
    manifest: Dict[str, Any]
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        manifest = {"schema": SCHEMA, "out": str(out),
                    "errors": ["finish without a readable start record: %s" % type(exc).__name__]}
    stamp = _stamp(out)
    manifest["end_time"] = stamp["time"]
    manifest["exit_status"] = args.status
    manifest["peak_mem_gb"] = args.peak_mem_gb
    manifest["device_mem_gb"] = args.device_mem_gb
    try:
        began = dt.datetime.fromisoformat(manifest["start_time"])
        ended = dt.datetime.fromisoformat(stamp["time"])
        manifest["duration_seconds"] = round((ended - began).total_seconds(), 3)
    except Exception:  # noqa: BLE001
        manifest["duration_seconds"] = None
    _write(out, manifest)
    return "run_manifest: finished %s (exit status %s)" % (path, args.status)


def _walk(root: str) -> Tuple[List[str], Set[str]]:
    """The manifest paths below root, never following a symlink or entering a skipped directory,
    and the directories that could not be listed."""
    found: List[str] = []
    unreadable: Set[str] = set()
    stack = [root]
    while stack:
        top = stack.pop()
        try:
            with os.scandir(top) as entries:
                for entry in entries:
                    if entry.is_dir(follow_symlinks=False):
                        name = entry.name
                        if not (name.startswith(".") or name in SKIP_DIRS or name.startswith(SKIP_PREFIXES)):
                            stack.append(entry.path)
                    elif entry.name == MANIFEST and entry.is_file(follow_symlinks=False):
                        found.append(entry.path)
        except OSError:
            unreadable.add(os.path.realpath(top))
    return found, unreadable


def _record(path: str, manifest: Dict[str, Any]) -> Dict[str, Any]:
    """One index line, under the manifest's own field names where it has them."""
    git = manifest.get("git") or {}
    nodes = manifest.get("nodes") or []
    record = {
        "manifest": path,
        "job_id": (manifest.get("pbs") or {}).get("PBS_JOBID"),
        "host": nodes[0] if nodes else None,
        "nodes": nodes,
        "start_time": manifest.get("start_time"),
        "end_time": manifest.get("end_time"),
        "exit_status": manifest.get("exit_status"),
        "commit": git.get("commit"),
        "dirty": git.get("dirty"),
        "code_sha": manifest.get("code_sha"),
        "command": manifest.get("command"),
        "configs": [{"path": c.get("path"), "sha256": c.get("sha256")} for c in manifest.get("configs") or []],
        "seed": manifest.get("seed"),
    }
    record.update({key: manifest[key] for key in SPLIT_FIELDS if key in manifest})
    return record


def index_runs(args: argparse.Namespace) -> int:
    roots = [os.path.abspath(root) for root in args.roots]
    missing = [root for root in roots if not os.path.isdir(root)]
    if missing:
        print("run_manifest: no such directory: %s; index not written" % ", ".join(missing), file=sys.stderr)
        return 2
    records: List[Dict[str, Any]] = []
    seen: Set[str] = set()
    unreadable: Set[str] = set()
    for root in roots:
        paths, bad = _walk(root)
        unreadable |= bad
        for path in paths:
            real = os.path.realpath(path)
            if real in seen:  # overlapping roots
                continue
            seen.add(real)
            try:
                records.append(_record(path, json.loads(Path(path).read_text(encoding="utf-8"))))
            except (OSError, ValueError, AttributeError, TypeError) as exc:
                unreadable.add(os.path.dirname(real))
                print("run_manifest: unreadable %s (%s)" % (path, type(exc).__name__), file=sys.stderr)
    records.sort(key=lambda record: record["manifest"])
    out = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tmp = os.path.join(os.path.dirname(out), ".%s.%d.tmp" % (os.path.basename(out), os.getpid()))
    try:
        with open(tmp, "w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, out)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    print("indexed %d runs (%d unreadable dirs) -> %s" % (len(records), len(unreadable), out))
    return 0


def _instant(value: Any) -> Optional[dt.datetime]:
    if not isinstance(value, str):
        return None
    try:
        moment = dt.datetime.fromisoformat(value)
    except ValueError:
        return None
    return moment if moment.tzinfo else moment.replace(tzinfo=dt.timezone.utc)


def _status(record: Dict[str, Any]) -> str:
    if not record.get("end_time"):
        return "running"
    return "ok" if record.get("exit_status") == 0 else "failed"


def _matches(record: Dict[str, Any], args: argparse.Namespace) -> bool:
    configs = record.get("configs") or []
    started = _instant(record.get("start_time"))
    return all((
        args.sha is None or (record.get("commit") or "").startswith(args.sha),
        args.code_sha is None or (record.get("code_sha") or "").startswith(args.code_sha),
        args.config is None or any(args.config in (c.get("path") or "") for c in configs),
        args.config_sha is None or any((c.get("sha256") or "").startswith(args.config_sha) for c in configs),
        args.seed is None or (record.get("seed") is not None and str(record["seed"]) == args.seed),
        args.cmd is None or args.cmd in (record.get("command") or ""),
        args.path is None or args.path in record["manifest"],
        args.status is None or _status(record) == args.status,
        args.since is None or (started is not None and started.astimezone(dt.timezone.utc).date() >= args.since),
    ))


def find_runs(args: argparse.Namespace) -> int:
    try:
        text = Path(args.index).read_text(encoding="utf-8")
    except OSError as exc:
        print("run_manifest: cannot read the index %s (%s); build it with `index`" % (args.index, exc), file=sys.stderr)
        return 2
    records = []
    for number, line in enumerate(text.splitlines(), 1):
        try:
            records.append(json.loads(line))
        except ValueError:
            print("run_manifest: %s line %d is not JSON; rebuild the index" % (args.index, number), file=sys.stderr)
            return 2
    oldest = dt.datetime.min.replace(tzinfo=dt.timezone.utc)
    hits = [record for record in records if _matches(record, args)]
    hits.sort(key=lambda r: _instant(r.get("start_time")) or _instant(r.get("end_time")) or oldest, reverse=True)
    for record in hits:
        if args.json:
            print(json.dumps(record, sort_keys=True))
            continue
        ended = record.get("end_time")
        command = " ".join(str(record.get("command") or "-").split())
        if len(command) > CMD_WIDTH:
            command = command[:CMD_WIDTH - 3] + "..."
        print("\t".join((
            os.path.dirname(record["manifest"]), str(record.get("job_id") or "-"),
            ended[:19] if ended else "running",
            "-" if not ended or record.get("exit_status") is None else str(record["exit_status"]),
            (record.get("commit") or "-")[:8], "-" if record.get("seed") is None else str(record["seed"]), command)))
    if not hits:
        print("run_manifest: no indexed run matches", file=sys.stderr)
    return 0 if hits else 1


def trace_file(args: argparse.Namespace) -> int:
    here = Path(args.target).resolve()
    if not here.is_dir():
        here = here.parent
    for folder in (here, *here.parents):
        candidate = folder / MANIFEST
        if candidate.is_file():
            try:
                manifest = json.loads(candidate.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                print("run_manifest: unreadable %s (%s)" % (candidate, type(exc).__name__), file=sys.stderr)
                return 1
            print("run_manifest: %s comes from the run of %s" % (args.target, candidate), file=sys.stderr)
            print(json.dumps(manifest, indent=2, sort_keys=True))
            return 0
    print("run_manifest: no RUN_MANIFEST.json in any directory from %s up to %s" % (args.target, here.anchor),
          file=sys.stderr)
    return 1


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="action", required=True)
    s = sub.add_parser("start", help="write the manifest at job start")
    s.add_argument("--out", required=True, help="the job's output directory")
    s.add_argument("--cmd", required=True, help="the exact command line the job runs")
    s.add_argument("--config", action="append", default=[], help="a config file to copy and hash")
    s.add_argument("--data", action="append", default=[], help="a data path to identify cheaply")
    s.add_argument("--seed", default=None, help="the run's seed")
    s.add_argument("--repo", default=None, help="the code repository (default: the current directory)")
    s.add_argument("--code-root", default=None, help="the code directory whose source files are hashed when "
                   "there is no git commit (default: --repo, else the current directory)")
    s.add_argument("--python", default=None, help="the job's interpreter (default: this one)")
    s.add_argument("--rtype", default=None, help="the resource type (default: $RTYPE)")
    s.add_argument("--train-list", default=None, help="a text file listing the training data files")
    s.add_argument("--eval-list", default=None, help="a text file listing the evaluation data files")
    s.add_argument("--allow-overlap", action="store_true", help="declare that train and eval may share files")
    s.add_argument("--teacher-ckpt", default=None, help="the teacher checkpoint file")
    s.add_argument("--eval-ckpt", default=None, help="the evaluated checkpoint file")
    s.add_argument("--self-distill", action="store_true", help="declare that the teacher may be the evaluated checkpoint")
    c = sub.add_parser("check", help="exit 1 on no code or package identity, train/eval overlap or "
                       "teacher = evaluated checkpoint")
    c.add_argument("--out", required=True)
    c.add_argument("--for-decision", action="store_true", help="post-run pilot keep/kill/pivot audit, never launch")
    c.add_argument("--audit", help="the one Codex high read-only result audit JSON")
    f = sub.add_parser("finish", help="add the end time and exit status")
    f.add_argument("--out", required=True)
    f.add_argument("--status", required=True, type=int)
    f.add_argument("--peak-mem-gb", type=float, default=None, help="the job's peak device memory in GB")
    f.add_argument("--device-mem-gb", type=float, default=None, help="one device's memory in GB")
    i = sub.add_parser("index", help="collect the RUN_MANIFEST.json files under output roots into a JSONL index")
    i.add_argument("roots", nargs="+", help="an output root to walk")
    i.add_argument("--out", required=True, help="the index file, one JSON line per run, replaced atomically")
    q = sub.add_parser("find", help="print the indexed runs that match every filter, newest first")
    q.add_argument("--index", required=True, help="an index file written by `index`")
    q.add_argument("--sha", help="a commit prefix")
    q.add_argument("--code-sha", help="a code_sha prefix (a run outside git)")
    q.add_argument("--config", help="a substring of a config path")
    q.add_argument("--config-sha", help="a prefix of a config sha256")
    q.add_argument("--seed", help="the seed")
    q.add_argument("--cmd", help="a substring of the command")
    q.add_argument("--path", help="a substring of the manifest path")
    q.add_argument("--status", choices=("ok", "failed", "running"), help="running: no end time yet")
    q.add_argument("--since", type=dt.date.fromisoformat, help="started on or after this UTC date, YYYY-MM-DD")
    q.add_argument("--json", action="store_true", help="print the full index lines")
    t = sub.add_parser("trace", help="print the manifest of the run that wrote a file")
    t.add_argument("target", help="a results file, a figure input or a directory")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    if argv is None:
        argv = sys.argv[1:]
    queries = {"check": check, "index": index_runs, "find": find_runs, "trace": trace_file}
    if argv[:1] and argv[0] in queries:  # their exit status means something: a stopped job, a miss
        return queries[argv[0]](parser().parse_args(argv))
    try:
        args = parser().parse_args(argv)
        line = start(args) if args.action == "start" else finish(args)
    except SystemExit as exc:  # a usage error still never fails the job
        if exc.code in (0, None):  # --help
            return 0
        line = "run_manifest: usage error (exit %s); no manifest written" % exc.code
    except Exception as exc:  # noqa: BLE001
        line = "run_manifest: error %s: %s; the job continues" % (type(exc).__name__, exc)
    print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
