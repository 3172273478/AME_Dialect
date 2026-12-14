"""Shared file and process operations."""
import hashlib
import json
import os
import signal
import shlex
import subprocess
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return path.read_text(encoding='utf-8')


def load(path):
    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError('Duplicate JSON key: ' + key)
            result[key] = value
        return result

    return json.loads(read(path), object_pairs_hook=unique_object)


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8',
                                         dir=path.parent, delete=False) as stream:
            temp = Path(stream.name)
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.write('\n')
        temp.replace(path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def record_stage_failure(result, stage, reason, *, object_name='AME_Dialect',
                         category='FRAMEWORK_ERROR', executed=True,
                         evidence=(), expected=None, actual=None, blocked_by=()):
    """Record one failed obligation without changing any observed exit or value."""
    detail = {
        'stage': stage, 'failed_check': stage, 'object': object_name,
        'category': category, 'result': 'FAIL', 'executed': bool(executed),
        'reason': reason, 'evidence': list(evidence),
        'blocked_by': list(blocked_by),
    }
    if expected is not None:
        detail['expected'] = expected
    if actual is not None:
        detail['actual'] = actual
    failures = result.setdefault('failure_details', [])
    if detail not in failures:
        failures.append(detail)
    if not result.get('failed_stage'):
        result['failed_stage'] = stage
    if not result.get('first_error'):
        result['first_error'] = result.get('stage_errors', {}).get(
            result['failed_stage'], reason)
    return result


@contextmanager
def interrupt_signals():
    def interrupted(signum, frame):
        raise KeyboardInterrupt(signal.Signals(signum).name)

    signals = (signal.SIGTERM, signal.SIGHUP)
    handlers = {sig: signal.signal(sig, interrupted) for sig in signals}
    try:
        yield
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)


def session_groups(session):
    """Find groups in the child session, including GNU timeout's group."""
    groups = set()
    for entry in Path('/proc').iterdir():
        if not entry.name.isdecimal():
            continue
        try:
            fields = (entry / 'stat').read_text().rsplit(')', 1)[1].split()
            if int(fields[3]) == session and fields[0] != 'Z':
                groups.add(int(fields[2]))
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
    return groups


def terminate_session(process):
    # Do not reap the session leader until its descendants have been signalled.
    signals = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
    previous = signal.pthread_sigmask(signal.SIG_BLOCK, signals)
    try:
        for sig in (signal.SIGTERM, signal.SIGKILL):
            for group in session_groups(process.pid):
                try:
                    os.killpg(group, sig)
                except ProcessLookupError:
                    pass
            if sig == signal.SIGTERM:
                deadline = time.monotonic() + 1.0
                while session_groups(process.pid) and time.monotonic() < deadline:
                    time.sleep(0.05)
        process.wait()
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, previous)


def invoke(args, log, env=None, *, timeout=600):
    args = [str(arg) for arg in args]
    log.parent.mkdir(parents=True, exist_ok=True)
    print(shlex.join(args), flush=True)
    with log.open('w', encoding='utf-8') as stream:
        stream.write('$ ' + shlex.join(args) + '\n')
        stream.flush()
        try:
            with subprocess.Popen(args, cwd=ROOT, env=env, stdout=stream,
                                  stderr=subprocess.STDOUT, start_new_session=True) as process:
                try:
                    code = process.wait(timeout=timeout)
                except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
                    terminate_session(process)
                    code = 130 if isinstance(exc, KeyboardInterrupt) else 124
                    stream.write(f'\n[exit={code}]\n')
                    if code == 130:
                        raise
                    return code
        except OSError as exc:
            stream.write(str(exc) + '\n')
            code = 127
        stream.write(f'\n[exit={code}]\n')
    return code


def output(args, env=None, *, cwd=ROOT):
    try:
        return subprocess.check_output(
            [str(arg) for arg in args], cwd=cwd, text=True, env=env,
            stderr=subprocess.STDOUT, timeout=120).strip()
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f'Command timed out: {args[0]}') from exc


def original_check(root=ROOT, *, snapshot=None):
    manifest = read(root / 'docs/official-sha256.txt')
    seen = set()
    for line in manifest.splitlines():
        if not line.strip():
            continue
        digest, rel = line.split('  ', 1)
        path = root / rel
        if (rel in seen or Path(rel).is_absolute() or '..' in Path(rel).parts
                or Path(rel).as_posix() != rel or len(digest) != 64
                or any(c not in '0123456789abcdef' for c in digest)
                or not path.resolve().is_relative_to(root.resolve())
                or any(p.is_symlink() for p in (path, *path.parents)
                       if p.is_relative_to(root))):
            raise ValueError('Invalid official asset manifest entry: ' + rel)
        seen.add(rel)
        actual = sha(path) if snapshot is None and path.is_file() else (
            snapshot.get(rel) if snapshot is not None else None)
        if not path.is_file() or actual != digest:
            raise ValueError('Official file missing or changed: ' + rel)
    # The specification layout retains the original 32 assets.
    if (root / 'specs').is_dir() and (
            len(seen) != 32 or not {
                'specs/Ztt-v0.6.pdf', 'specs/Ztt_v0.6_Instructions_list.xlsx'
            } <= seen):
        raise ValueError('Official asset inventory differs from the 32-file contract')
    if not seen:
        raise ValueError('Official asset manifest is empty')


def execution_digest(path, *, root=ROOT):
    """Hash execution content without binding mutable environment approvals."""
    if path == root / 'config/toolchain-lock.json':
        config = load(path)
        config.pop('approved_environment_sha256', None)
        for combination in config.get('toolchains', {}).values():
            combination.pop('approved_environment_sha256', None)
        return source_digest(config)
    return sha(path)


def fingerprint(groups=None, root=ROOT, *, folders=None):
    """Bind shared inputs, all manifests, and the selected case groups."""
    files = []
    folders = folders if folders is not None else (
        'suite', 'tests', 'config', 'registry', 'docs', 'isa', 'pilot', 'specs')
    for name in folders:
        for p in (root / name).rglob('*'):
            relative = p.relative_to(root)
            if (relative.parts[0] == 'tests' and groups is not None
                    and len(relative.parts) > 1
                    and relative.parts[1] not in ('controls', *groups)
                    and relative.name != 'manifest.json'):
                continue
            if any(part in ('m5out', 'artifacts', 'logs', 'tmp', 'temp',
                            '__pycache__', 'results') for part in relative.parts):
                continue
            if p.is_symlink() or any(parent.is_symlink() for parent in p.parents
                                    if parent.is_relative_to(root)):
                raise ValueError('Symbolic link in execution input: ' + str(relative))
            if (relative.parts[0] == 'docs' and relative.as_posix() !=
                    'docs/official-sha256.txt'):
                continue
            if (relative.name == 'instruction.md' and relative.parts[0] == 'tests'
                    or relative.as_posix() == 'pilot/environment_setup.md'):
                continue
            if p.is_file() and p.suffix != '.pyc':
                files.append(p)
    return {p.relative_to(root).as_posix(): execution_digest(p, root=root)
            for p in sorted(files)}


def source_digest(snapshot):
    return hashlib.sha256(json.dumps(
        snapshot, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode('utf-8')).hexdigest()
