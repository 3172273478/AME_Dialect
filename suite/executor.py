"""Freeze a run, reuse verified controls, and keep distinct retry attempts."""
import datetime
import os
import re
import shutil
import subprocess
import traceback
import time
import fcntl
from contextlib import contextmanager

from . import backends
from .check import check
from .common import (ROOT, dump, fingerprint,
                     interrupt_signals, load, sha, source_digest)
from .inventory import contract_gaps, run_scope, selected_groups
from .preflight import preflight, verify_runtime_inputs
from .toolchains import frozen_lock, live_lock, validate_paths


def run_path(run_id):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,79}', run_id):
        raise ValueError('Invalid run ID')
    runs = ROOT / 'runs'
    run = runs / run_id
    if runs.is_symlink() or run.is_symlink() or run.resolve().parent != runs:
        raise ValueError('Run path is outside the project runs directory')
    return run


class RunActiveError(ValueError):
    pass


@contextmanager
def project_lock(*, exclusive=False):
    runs = ROOT / 'runs'
    if runs.is_symlink():
        raise ValueError('Run directory must not be a symbolic link')
    runs.mkdir(parents=True, exist_ok=True)
    with (runs / '.project-update').open('a') as stream:
        try:
            mode = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
            fcntl.flock(stream, mode | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RunActiveError('Conflicting project operation is active') from exc
        yield


@contextmanager
def run_lock(run):
    with project_lock():
        with (run.parent / ('.' + run.name + '.lock')).open('a') as stream:
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RunActiveError('Run is active: ' + run.name) from exc
            yield


def save_progress(run, phase, done, total, started, item=None):
    elapsed = time.monotonic() - started
    dump(run / 'progress.json', {
        'phase': phase, 'completed': done, 'total': total,
        'case': item['id'] if item else None, 'elapsed_seconds': round(elapsed, 1),
        'remaining_seconds': round(elapsed * (total - done) / done, 1) if done else None,
    })


def timestamp():
    return datetime.datetime.now().strftime('%Y%m%d-%H%M%S-%f')


def scope(run):
    return load(run / 'selected-scope.json')


def current_attempt(run, item):
    root = run / 'cases' / item['id'] / 'attempts'
    attempts = sorted((p for p in root.glob('attempt-*') if p.is_dir()),
                      key=lambda p: int(p.name.split('-')[-1]))
    return attempts[-1] if attempts else None


def result(run, item):
    attempt = current_attempt(run, item)
    if attempt is not None and (attempt / 'result.json').is_file():
        return load(attempt / 'result.json')
    return {'direct': {'status': 'NOT_RUN'}, 'ame': {'status': 'NOT_RUN'}}


def attempt_path(run, item):
    root = run / 'cases' / item['id'] / 'attempts'
    root.mkdir(parents=True, exist_ok=True)
    next_id = max((int(p.name.split('-')[-1]) for p in root.glob('attempt-*')
                   if p.is_dir()), default=0) + 1
    path = root / f'attempt-{next_id:03d}'
    path.mkdir()
    return path


def audit_identity(info, *, for_approval=False):
    """Use content for approval and file metadata for session change detection."""
    tools = {k: (v['path'], v['resolved_path'], v['sha256'])
             for k, v in info['tools'].items()}
    repos = {k: (v['path'], v['commit'], v.get('submodule_status'),
                 v.get('status'), v.get('worktree_inventory'))
             for k, v in info['repos'].items()}
    libraries = sorted((path, digest) for path, digest in info.get('libraries', {}).items())
    identity = (tools, repos, info['python'], info.get('profile'), libraries,
            info['environment'],
            info.get('os_release'), info.get('runtime_sha256'),
            info.get('native_example_sha256'), info.get('ruyi_cmake'),
            info.get('mapping_sources'), info.get('buddy_llvm_gitlinks'),
            info.get('gem5_build_source'), info.get('gem5_build_record_sha256'),
            info.get('ruyi_build_source'), info.get('ruyi_build_record_sha256'),
            info.get('buddy_archive_members'),
            info.get('llvm_source_relation'), info.get('ruyi_features_sha256'),
            info.get('gnu_internal'), info.get('conda_interpreters'),
            info.get('conda_pip'), info.get('interpreter_sha256'),
            info.get('conda_packages'), info.get('library_resolution'),
            info.get('buddy_archive'), info.get('gnu_xpack_directory_match'),
            {name: entry['packages'] for name, entry in
             info.get('conda_explicit', {}).items()})
    if 'llvm_mapping_sources' in info:
        identity += (info['llvm_mapping_sources'],)
    if 'conda_environments' in info:
        identity += (info['conda_environments'], info['conda_selected_prefixes'])
    if 'toolchain' in info:
        identity += (info['toolchain'],)
    if 'project_root' in info:
        identity += (info['project_root'], info['execution_sha256'], info['helpers'])
        if not for_approval:
            identity += (info['execution_files'],)
    return identity


def evidence_hashes(directory, *, exclude=()):
    if any(p.is_symlink() for p in directory.rglob('*')):
        raise ValueError('Symbolic link in experiment evidence: ' + str(directory))
    return {p.relative_to(directory).as_posix(): sha(p)
            for p in sorted(directory.rglob('*'))
            if p.is_file() and p.relative_to(directory).as_posix() not in exclude}


def start_attempt(run, attempt, *, automatic=False):
    index = load(run / 'attempt-index.json')
    session = load(run / 'environment/end-identity.json')
    relative = attempt.relative_to(run).as_posix()
    if session['status'] != 'STARTED' or relative in index['attempts']:
        raise ValueError('Attempt is not a new member of the active session')
    index['attempts'][relative] = {'session': session['session'],
                                   'automatic': automatic, 'status': 'STARTED'}
    dump(run / 'attempt-index.json', index)


def seal_attempt(run, attempt):
    index = load(run / 'attempt-index.json')
    entry = index['attempts'][attempt.relative_to(run).as_posix()]
    if entry['status'] != 'STARTED':
        raise ValueError('Attempt already completed')
    entry.update(status='COMPLETE', files=evidence_hashes(attempt, exclude=('diagnosis.md', 'report.md')))
    dump(run / 'attempt-index.json', index)


def record_diagnostics(run, attempt):
    """Append source investigation evidence without replacing existing evidence."""
    index = load(run / 'attempt-index.json')
    files = index['attempts'][attempt.relative_to(run).as_posix()]['files']
    for name in ('gem5-source-candidates.log', 'compiler-source-candidates.log',
                 'ruyi-source-candidates.log'):
        path = attempt / name
        if path.is_file():
            digest = sha(path)
            if name in files and files[name] != digest:
                raise ValueError('Prior diagnostic evidence changed: ' + name)
            files[name] = digest
    dump(run / 'attempt-index.json', index)


def verify_history(run):
    """Check every completed attempt and its recorded execution session."""
    index = load(run / 'attempt-index.json')
    sessions = index['sessions']
    attempts = index['attempts']
    if not sessions or len(sessions) != len(set(sessions)):
        raise ValueError('Execution session history missing or duplicated')
    actual_sessions = {p.parent.name for p in (run / 'preflight-checks').glob('*/session.json')}
    if set(sessions) != actual_sessions:
        raise ValueError('Execution session history differs')
    initial = load(run / 'environment/versions.json')
    if initial.get('toolchain') != frozen_lock(run).get('toolchain'):
        raise ValueError('Execution toolchain identity differs from frozen scope')
    for name in sessions:
        directory = run / 'preflight-checks' / name
        session = load(directory / 'session.json')
        if session['session'] != name or session['status'] != 'PASS':
            raise ValueError('Unverified execution session: ' + name)
        for phase in ('start', 'end'):
            recorded = session[phase]
            expected = (run / 'environment' if phase == 'start' and name == sessions[0]
                        else directory / phase / 'environment')
            if recorded['path'] != expected.relative_to(run).as_posix():
                raise ValueError('Execution session evidence path differs: ' + name)
            if evidence_hashes(expected, exclude=('end-identity.json',)) != recorded['files']:
                raise ValueError('Execution session evidence differs: ' + name)
            if (load(expected / 'preflight.json')['status'] != 'PASS'
                    or audit_identity(load(expected / 'versions.json')) != audit_identity(initial)):
                raise ValueError('Execution session identity differs: ' + name)
    marker = load(run / 'environment/end-identity.json')
    if (marker['status'] != 'PASS' or marker['session'] != sessions[-1]
            or marker['versions_sha256'] != sha(run / 'environment/versions.json')
            or marker['session_sha256'] != sha(run / 'preflight-checks' / sessions[-1] / 'session.json')):
        raise ValueError('Latest execution session differs')
    actual = {p.relative_to(run).as_posix() for folder in ('cases', 'scalar')
              for p in (run / folder).rglob('attempt-*') if p.is_dir() and p.parent.name == 'attempts'}
    if actual != set(attempts):
        raise ValueError('Attempt history differs from registered attempts')
    parents = {}
    preceding = set()
    session_order = {name: index for index, name in enumerate(sessions)}
    last_session = -1
    allowed = {run / 'cases' / item['id'] / 'attempts' for item in scope(run)['items']}
    allowed.add(run / 'scalar/attempts')
    for relative, entry in attempts.items():
        attempt = run / relative
        if (entry['session'] not in sessions or entry['status'] != 'COMPLETE'
                or attempt.parent not in allowed or type(entry['automatic']) is not bool
                or not re.fullmatch(r'attempt-[0-9]{3,}', attempt.name)
                or load(attempt / 'result.json')['session'] != entry['session']):
            raise ValueError('Incomplete or unbound attempt: ' + relative)
        order = session_order[entry['session']]
        if order < last_session:
            raise ValueError('Attempt session order differs: ' + relative)
        last_session = order
        if evidence_hashes(attempt, exclude=('diagnosis.md', 'report.md')) != entry['files']:
            raise ValueError('Attempt evidence changed: ' + relative)
        if attempt.parent != run / 'scalar/attempts':
            result = load(attempt / 'result.json')
            bindings = [result.get('scalar_attempt'),
                        *(bound.get('attempt') for bound in result.get('controls', {}).values()
                          if bound != {'status': 'NOT_RUN', 'attempt': None})]
            if any(ref not in preceding for ref in bindings):
                raise ValueError('Attempt references a later or missing control: ' + relative)
        preceding.add(relative)
        parents.setdefault(attempt.parent, []).append(int(attempt.name.split('-')[-1]))
    for parent, numbers in parents.items():
        prefix = parent.relative_to(run).as_posix() + '/'
        if sum(entry['automatic'] for name, entry in attempts.items() if name.startswith(prefix)) > 2:
            raise ValueError('Automatic reproduction budget exceeded: ' + prefix)
        if numbers != list(range(1, len(numbers) + 1)):
            raise ValueError('Attempt sequence differs: ' + str(parent.relative_to(run)))
    scalar = run / 'scalar/attempts'
    if scalar in parents:
        latest = scalar / f'attempt-{max(parents[scalar]):03d}' / 'result.json'
        if load(run / 'scalar/result.json') != load(latest):
            raise ValueError('Latest scalar attempt differs')


def prepare_run(run, groups, *, lock=None, selection=None):
    from .delivery import source_root
    lock = live_lock() if lock is None else lock
    if (run / 'selected-scope.json').is_file():
        source_root(run)
        record = scope(run)
        if (record['groups'] != groups or record.get('selection', {}) != (selection or {})
                or record.get('toolchain') != lock.get('toolchain')):
            raise ValueError('Run scope changed; select a new run ID')
        history = load(run / 'attempt-index.json')
        if history['sessions'] or history['attempts'] or (run / 'environment/end-identity.json').is_file():
            verify_history(run)
        return record
    run.mkdir(parents=True, exist_ok=True)
    if any((run / name).exists() for name in ('source-sha256.json',
                                              'source-identity.json')):
        raise ValueError('Incomplete run registration; select a new run ID')
    snapshot = fingerprint(groups)
    record = run_scope(groups, lock=lock, selection=selection, snapshot=snapshot)
    commit = None
    if shutil.which('git'):
        revision = subprocess.run(['git', 'rev-parse', '--verify', 'HEAD'],
                                  cwd=ROOT, capture_output=True, text=True)
        if revision.returncode == 0:
            commit = revision.stdout.strip()
    identity = {'schema_version': 3, 'sha256': source_digest(snapshot), 'git_commit': commit}
    review = {}
    for item in record['items']:
        if item['group'] != 'controls':
            review[item['id']] = {
                'status': 'REVIEW_REQUIRED', 'source': 'environment/AME.td',
                'source_lines': [], 'reason': '', 'reviewer': '',
                'operation_review': '', 'type_review': '',
                'operand_review': '', 'semantic_review': '',
                'case_sha256': snapshot[item['path'] + '/case.json'],
            }
            if item.get('mapping_limitation'):
                review[item['id']].update(mapping_limitation=item['mapping_limitation'],
                                          interface_source_lines={})
    if fingerprint(groups) != snapshot or live_lock() != lock:
        raise ValueError('Source or input changed during run registration')
    dump(run / 'source-identity.json', identity)
    dump(run / 'source-sha256.json', snapshot)
    dump(run / 'mapping-review.json', review)
    dump(run / 'triage-review.json', {})
    dump(run / 'attempt-index.json', {'sessions': [], 'attempts': {}})
    dump(run / 'selected-scope.json', record)
    return record


def execute_case(run, item, env, retry=False, *, automatic=False):
    from .delivery import (control_verdicts, recheck, source_root,
                           scalar_verified, native_scalar_verified)
    old = current_attempt(run, item)
    if old is not None and (old / 'result.json').exists() and not retry:
        value, errors = recheck(run, item)
        if errors:
            print(item['id'], 'Incomplete attempt; use --retry', flush=True)
        value['evidence_errors'] = errors
        return value
    root = source_root(run, verify=False)
    controls = {r['id']: r for r in scope(run)['items'] if r['group'] == 'controls'}
    dependencies = {}
    for name in item.get('controls', []):
        control = controls[name]
        bound = current_attempt(run, control)
        if bound is None:
            dependencies[name] = {'attempt': None, 'status': 'NOT_RUN'}
            continue
        value, errors = recheck(run, control)
        dependencies[name] = {
            'attempt': str(bound.relative_to(run)),
            **control_verdicts(run, control, bound, value, errors),
        }
    scalar_record = load(run / 'scalar/result.json')
    scalar_attempt = scalar_record['attempt']
    direct_ok = scalar_verified(run, scalar_attempt)
    native_ok = native_scalar_verified(run, scalar_attempt)
    env = dict(env, ZTT_NATIVE_SCALAR_OK='1' if native_ok else '0')
    record = {'id': item['id'], 'scalar_attempt': scalar_attempt,
              'session': load(run / 'environment/end-identity.json')['session'],
              'direct': {'status': 'NOT_RUN'},
              'ame': {'status': 'NOT_RUN', 'reason': 'AME route not completed'},
              'controls': dependencies}
    attempt = attempt_path(run, item)
    source = attempt / 'input'
    try:
        frozen = root / item['path']
        shutil.copytree(frozen, source)
        if evidence_hashes(frozen) != evidence_hashes(source):
            raise ValueError('Copied case input differs from frozen source')
    except (OSError, ValueError):
        shutil.rmtree(attempt)
        raise
    start_attempt(run, attempt, automatic=automatic)
    dump(attempt / 'result.json', record)
    verify_runtime_inputs(run, env)
    try:
        if direct_ok:
            record['direct'] = backends.direct(
                item, source, attempt, env,
                all(s['status'] == 'PASS' for s in dependencies.values()), root=root)
        else:
            record['direct'] = {'status': 'NOT_RUN',
                                'reason': 'Bound GNU scalar control not verified'}
    except (ValueError, OSError, KeyError, RuntimeError, subprocess.SubprocessError) as exc:
        record['direct'] = {'status': 'OBLIGATION_FAILED', 'reason': str(exc),
                                'error_type': type(exc).__name__}
        (attempt / 'direct').mkdir(exist_ok=True)
        (attempt / 'direct/framework-error.txt').write_text(
            traceback.format_exc(), encoding='utf-8')
        log = attempt / 'direct/command.log'
        if log.is_file():
            try:
                matches = re.findall(r'^\[exit=(-?\d+)\]$', log.read_text(), re.M)
                if len(matches) != 1:
                    raise ValueError('Missing or ambiguous command exit record')
                record['direct']['exit'] = int(matches[0])
            except (OSError, ValueError) as log_error:
                record['direct']['stage_log_error'] = str(log_error)
    verify_runtime_inputs(run, env)
    dump(attempt / 'result.json', record)
    if item['group'] == 'controls' and item.get('ame') != 'native':
        record['ame'] = {'status': 'NOT_APPLICABLE_CONTROL'}
    else:
        try:
            record['ame'] = backends.compile_ame(
                item, source, attempt, env, root=root, lock=frozen_lock(run, root), run=run)
        except (ValueError, OSError, KeyError, RuntimeError, subprocess.SubprocessError) as exc:
            dest = attempt / 'ame'
            if dest.is_dir():
                (dest / 'framework-error.txt').write_text(traceback.format_exc(), encoding='utf-8')
            stage_errors = {}
            stages = backends.recorded_native_stages(dest, stage_errors)
            record['ame'] = {'status': 'OBLIGATION_FAILED', 'reason': str(exc),
                             'stage': stages, 'stage_log_errors': stage_errors,
                             'execution_status': (
                                 'OBLIGATION_FAILED' if 'simulate' in stages else 'NOT_RUN')}
    backends.attribute_route_failure(record['direct'], 'Direct', 'direct')
    backends.attribute_route_failure(record['ame'], 'Buddy', 'ame')
    verify_runtime_inputs(run, env)
    dump(attempt / 'result.json', record)
    seal_attempt(run, attempt)
    value, errors = recheck(run, item)
    value['evidence_errors'] = errors
    print(item['id'], 'Raw observations:', value['direct']['status'], value['ame']['status'],
          value['ame'].get('ruyi_execution', {}).get('status', 'NOT_RUN'), flush=True)
    if errors:
        print('Evidence check:', '; '.join(errors), flush=True)
    return value


def run_environment(run, record):
    lock = frozen_lock(run)
    if lock != live_lock():
        raise ValueError('Selected toolchain differs from frozen run; use a new run ID')
    ev = run / 'environment'
    index = load(run / 'attempt-index.json')
    existing = bool(index['sessions'])
    if existing:
        verify_history(run)
    if not existing and ev.is_dir() and any(ev.iterdir()):
        raise ValueError('Previous preflight is preserved; use a new run ID')
    session_id = timestamp()
    directory = run / 'preflight-checks' / session_id
    dest = directory / 'start' if existing else run
    end_record = ev / 'end-identity.json'
    if end_record.is_file() and load(end_record).get('status') != 'PASS':
        raise ValueError('Previous execution lacks a verified end identity; use a new run ID')
    try:
        validate_paths(lock, os.environ)
        env = preflight(dest, record['items'], root=ROOT, lock=lock)
        if existing and audit_identity(load(ev / 'versions.json')) != audit_identity(
                load(dest / 'environment/versions.json')):
            raise ValueError('Toolchain or profile identity changed; use a new run ID')
    except (ValueError, OSError, KeyError, RuntimeError, subprocess.SubprocessError) as exc:
        dump(dest / 'environment/preflight.json', {'status': 'FAIL', 'reason': str(exc)})
        raise
    start = dest / 'environment'
    session = {'session': session_id, 'status': 'STARTED', 'start': {
        'path': start.relative_to(run).as_posix(),
        'files': evidence_hashes(start, exclude=('end-identity.json',))}}
    dump(directory / 'session.json', session)
    index['sessions'].append(session_id)
    dump(run / 'attempt-index.json', index)
    dump(end_record, {'session': session_id, 'status': 'STARTED',
                      'versions_sha256': sha(ev / 'versions.json')})
    if 'BUDDY_NATIVE_EXAMPLE' in env:
        env['BUDDY_NATIVE_EXAMPLE'] = str((ev / 'ame-matmul-4x4.mlir').resolve())
    if 'RUYI_FEATURES_LOG' in env:
        env['RUYI_FEATURES_LOG'] = str((ev / 'ruyi-features.log').resolve())
    return env

def finish_environment(run):
    """Collect the same identity at the end of each execution session."""
    ev = run / 'environment'
    marker = ev / 'end-identity.json'
    record = load(marker)
    directory = run / 'preflight-checks' / record['session']
    session_path = directory / 'session.json'
    session = load(session_path)
    end = directory / 'end'
    try:
        if record['versions_sha256'] != sha(ev / 'versions.json'):
            raise ValueError('Initial tool identity record changed')
        start = run / session['start']['path']
        if evidence_hashes(start, exclude=('end-identity.json',)) != session['start']['files']:
            raise ValueError('Initial session evidence changed')
        from .delivery import source_root
        root = source_root(run)
        lock = frozen_lock(run)
        if lock != live_lock():
            raise ValueError('Selected toolchain changed during execution')
        preflight(end, scope(run)['items'], root=root, lock=lock)
        if audit_identity(load(ev / 'versions.json')) != audit_identity(
                load(end / 'environment/versions.json')):
            raise ValueError('Toolchain or environment identity changed during execution')
        session['end'] = {'path': (end / 'environment').relative_to(run).as_posix(),
                          'files': evidence_hashes(end / 'environment')}
        session['status'] = 'PASS'
    except (ValueError, OSError, KeyError, RuntimeError, subprocess.SubprocessError) as exc:
        session.update(status='FAIL', reason=str(exc))
        dump(end / 'environment/preflight.json', {'status': 'FAIL', 'reason': str(exc)})
    dump(session_path, session)
    record.update(status=session['status'], session_sha256=sha(session_path))
    if 'reason' in session:
        record['reason'] = session['reason']
    dump(marker, record)
    return record['status'] == 'PASS'


def interrupt_environment(run, exc):
    marker = run / 'environment/end-identity.json'
    if marker.is_file():
        record = load(marker)
        if record['status'] == 'STARTED':
            session_path = run / 'preflight-checks' / record['session'] / 'session.json'
            session = load(session_path)
            failure = {
                'category': 'USER_INTERRUPTED' if isinstance(exc, KeyboardInterrupt)
                            else 'FRAMEWORK_ERROR',
                'exception': type(exc).__name__,
                'reason': str(exc) or type(exc).__name__,
                'traceback': ''.join(traceback.format_exception(
                    type(exc), exc, exc.__traceback__)),
            }
            session.update(status='INTERRUPTED', interruption=failure)
            dump(session_path, session)
            record.update(status='INTERRUPTED', session_sha256=sha(session_path),
                          interruption=failure)
            dump(marker, record)

def diagnose_case(run, item, env, value=None):
    from .delivery import (automatic_verdict, needs_reproduction, recheck,
                           source_root, ruyi_history_conflict)
    attempt = current_attempt(run, item)
    if value is None:
        value, errors = recheck(run, item)
    else:
        errors = value['evidence_errors']
    if attempt is None or not (attempt / 'result.json').is_file():
        value['evidence_errors'] = errors
        return value
    routes = ('direct', 'ame') if item.get('ame') in ('paired', 'native', 'stock') else ('direct',)
    if item.get('ame') in ('native', 'stock'):
        routes += ('ruyi',)
    root = source_root(run, verify=False)
    index = load(run / 'attempt-index.json')
    prefix = attempt.parent.relative_to(run).as_posix() + '/'
    spent = sum(entry['automatic'] for name, entry in index['attempts'].items()
                if name.startswith(prefix))
    for _ in range(max(0, 2 - spent)):
        if item['group'] == 'controls' or not any(
                needs_reproduction(run, item, attempt, value, errors, route) for route in routes):
            break
        backends.diagnose(item, attempt, env, root=root, value=value, errors=errors,
                          lock=frozen_lock(run, root))
        record_diagnostics(run, attempt)
        print(item['id'], 'Reproducing recorded failure', flush=True)
        value = execute_case(run, item, env, retry=True, automatic=True)
        attempt = current_attempt(run, item)
        errors = value['evidence_errors']
    if item['group'] != 'controls' and any(
            needs_reproduction(run, item, attempt, value, errors, route) for route in routes):
        print(item['id'], 'Reproduction budget exhausted', flush=True)
    direct, ame = value['direct'], value['ame']
    failed = (direct['status'] != 'PASS' or bool(errors)
              or bool(ame.get('stage_errors'))
              or ame.get('ruyi_codegen', {}).get('status') in (
                  'COMPILE_FAILED', 'TARGET_MISSING', 'OBLIGATION_FAILED')
              or (backends.cross_required(item) and
                  ame.get('ruyi_execution', {}).get('status') != 'PASS_NATIVE')
              or (item.get('ame') in ('paired', 'native')
                  and ame['status'] not in ('PASS_BRIDGE_ONLY', 'PASS_NATIVE')))
    if failed:
        backends.diagnose(item, attempt, env, root=root, value=value, errors=errors,
                          lock=frozen_lock(run, root))
        record_diagnostics(run, attempt)
    for route in routes:
        if route == 'ruyi':
            verdict = ('OBLIGATION_FAILED' if ruyi_history_conflict(
                run, item, attempt, ame) else '')
        else:
            verdict, _ = automatic_verdict(run, item, attempt, value, errors, route)
        if verdict:
            print(item['id'], route, 'History observation:', verdict, flush=True)
    # report() is the sole writer of effective review records and final diagnoses.
    value['evidence_errors'] = errors
    return value




def diagnose_run(run):
    from .delivery import report
    registered = scope(run)
    record = prepare_run(run, registered['groups'], selection=registered.get('selection'))
    env = run_environment(run, record)
    try:
        for item in record['items']:
            if current_attempt(run, item) is not None:
                diagnose_case(run, item, env)
        finish_environment(run)
    except (KeyboardInterrupt, Exception) as exc:
        interrupt_environment(run, exc)
        raise
    return report(run, update_triage=True)


def execute(args):
    run = run_path(args.run_id or 'formal-' + timestamp())
    with run_lock(run), interrupt_signals():
        marker = run / 'environment/end-identity.json'
        prior = load(marker).get('session') if marker.is_file() else None
        try:
            return execute_locked(args, run)
        except (KeyboardInterrupt, Exception) as exc:
            # Keep any previous sealed run intact on an invalid resume request.
            new_session = marker.is_file() and load(marker).get('session') != prior
            if new_session:
                interrupt_environment(run, exc)
            progress = run / 'progress.json'
            if progress.is_file() and (new_session or prior is None):
                state = load(progress)
                state['phase'] = 'interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed'
                dump(progress, state)
            failed_preflight = run / 'environment/preflight.json'
            first_failure = (prior is None and failed_preflight.is_file()
                             and load(failed_preflight).get('status') == 'FAIL')
            if (run / 'selected-scope.json').is_file() and (new_session or first_failure):
                from .delivery import report
                try:
                    report(run)
                except (OSError, ValueError, KeyError, RuntimeError, TypeError) as error:
                    print('Could not settle registered obligations:', error, flush=True)
            raise


def execute_locked(args, run):
    previous = scope(run) if (run / 'selected-scope.json').exists() else None
    groups = selected_groups(args, previous['groups'] if previous else None)
    lock = live_lock()
    if 'toolchain' in lock:
        print('Toolchain:', lock['toolchain']['id'], lock['toolchain']['sha256'], flush=True)
    requested = {key: value for key, value in (
        ('instruction', args.instruction), ('case', args.case),
        ('directed', getattr(args, 'directed', False))) if value}
    if previous and requested and requested != previous.get('selection', {}):
        raise ValueError('Run selection differs from its frozen scope; use a new run ID')
    selection = previous.get('selection') if previous else requested
    check(groups, lock=lock, selection=selection, baseline=False, regressions=False)
    record = prepare_run(run, groups, lock=lock, selection=selection)
    targets = [row for row in record['items'] if row['group'] != 'controls']
    pending = contract_gaps(targets)
    if pending:
        print('Independent instruction review pending:', ', '.join(pending), flush=True)
        print('Execution and frozen comparisons will be retained; '
              'technical results require the concrete reference and execution evidence; '
              'independent approval remains required for formal delivery.', flush=True)
    started = time.monotonic()
    total = len(record['items'])
    done = 0
    save_progress(run, 'preflight', done, total, started)
    env = run_environment(run, record)
    save_progress(run, 'scalar', done, total, started)
    from .delivery import (scalar_verified, native_scalar_verified, recheck, report,
                           control_verdicts)
    if not (run / 'scalar/result.json').exists() or (args.retry and (
            not scalar_verified(run) or (env.get('ZTT_NATIVE_CONTROL') == '1'
                                        and not native_scalar_verified(run)))):
        verify_runtime_inputs(run, env)
        backends.scalar(run, env)
        verify_runtime_inputs(run, env)
    dependencies = {name for r in targets for name in r.get('controls', [])}
    for item in record['items']:
        if item['id'] in dependencies:
            save_progress(run, 'control', done, total, started, item)
            value, errors = recheck(run, item)
            failed = bool(errors) or value['direct']['status'] != 'PASS'
            if item.get('ame') == 'native':
                bound = current_attempt(run, item)
                if bound is not None:
                    status = control_verdicts(run, item, bound, value, errors)
                    failed |= any(status[key] != 'PASS'
                                  for key in ('buddy_status', 'ruyi_status'))
            value = execute_case(run, item, env, retry=args.retry and failed)
            diagnose_case(run, item, env, value)
            done += 1
            save_progress(run, 'control', done, total, started)

    for item in targets:
        save_progress(run, 'target', done, total, started, item)
        value = execute_case(run, item, env, retry=args.retry)
        diagnose_case(run, item, env, value)
        done += 1
        save_progress(run, 'target', done, total, started)
    save_progress(run, 'finalizing', done, total, started)
    environment_ok = finish_environment(run)
    problems = report(run, update_triage=True)
    gate = load(run / 'reports/gate.json')
    save_progress(run, 'finished' if environment_ok else 'failed', done, total, started)
    print(f'Run: {run}; recorded issues: {len(problems)}')
    return 0 if environment_ok and gate['all_pass'] else 1
