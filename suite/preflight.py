"""Check toolchain versions and target configuration."""
import hashlib
import json
import os
import posixpath
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from contextlib import contextmanager
from pathlib import Path

from .common import (ROOT, dump, execution_digest, fingerprint, invoke, load,
                     original_check, output, read, sha)
from .toolchains import live_lock, validate_paths, managed_roots, within


EXECUTION_HELPERS = ('bash', 'python3', 'timeout', 'git', 'dirname',
                     'mkdir', 'mktemp', 'cp', 'tee', 'sed', 'awk', 'grep')


def runtime_hashes(gem):
    paths = ('example/common/crt0.S', 'example/common/runtime.c',
             'example/common/link.ld', 'example/common/include', 'example/ame_config.py')
    files = []
    for rel in paths:
        path = gem / rel
        if not path.exists():
            raise ValueError('Runtime missing: ' + rel)
        files.extend([path] if path.is_file() else
                     sorted(p for p in path.rglob('*') if p.is_file()))
    return {p.relative_to(gem).as_posix(): sha(p) for p in files}


def file_identity(path):
    stat = path.stat()
    return [str(path.resolve()), stat.st_dev, stat.st_ino, stat.st_size,
            stat.st_mtime_ns, stat.st_ctime_ns]


def verify_runtime_inputs(run, env):
    """Check recorded identities at route boundaries, not continuous write isolation.

    Formal experiments require independently maintained, read-only toolchain
    installations and runtime sources. Full content checks remain in preflight.
    """
    info = load(run / 'environment/versions.json')
    for name, identity in info['execution_files'].items():
        if file_identity(Path(name)) != identity:
            raise ValueError('Execution input changed: ' + name)
    for name, entry in info['helpers'].items():
        if shutil.which(name, path=env['PATH']) != entry['path']:
            raise ValueError('Execution helper path changed: ' + name)
    expected = info['runtime_sha256']
    if runtime_hashes(Path(env['AME_GEM5']).resolve()) != expected:
        raise ValueError('Runtime input differs from the recorded environment')
    for name, digest in expected.items():
        if sha(run / 'environment/runtime' / name) != digest:
            raise ValueError('Frozen runtime input differs: ' + name)


@contextmanager
def release_tar(path, env=None):
    if path.name.endswith('.tar.zst'):
        scratch = ROOT / 'tmp'
        scratch.mkdir(exist_ok=True)
        with tempfile.TemporaryFile(dir=scratch) as stream:
            subprocess.run(['zstd', '-d', '-c', str(path)], stdout=stream,
                           check=True, timeout=600, env=env)
            stream.seek(0)
            with tarfile.open(fileobj=stream, mode='r:') as archive:
                yield archive
    else:
        with tarfile.open(path, 'r:gz') as archive:
            yield archive


def release_members(package):
    """Accept a flat release or its unique directory prefix."""
    members = {}
    for member in package.getmembers():
        name = member.name
        if posixpath.isabs(name) or '..' in name.split('/'):
            raise ValueError('Unsafe Buddy archive member: ' + name)
        name = posixpath.normpath(name)
        if name in members:
            raise ValueError('Duplicate Buddy archive member: ' + name)
        members[name] = member
    roots = {name[:-len('bin/buddy-opt')].rstrip('/') for name in members
             if name == 'bin/buddy-opt' or name.endswith('/bin/buddy-opt')}
    if len(roots) != 1:
        raise ValueError('Expected one Buddy release installation root')
    prefix = roots.pop()
    for name, member in members.items():
        if member.issym() or member.islnk():
            release_link(name, member, prefix)
    return members, prefix


def release_link(name, member, prefix):
    link = member.linkname
    if posixpath.isabs(link):
        raise ValueError('Absolute Buddy archive link: ' + name)
    target = posixpath.normpath(posixpath.join(posixpath.dirname(name), link)
                                if member.issym() else link)
    if target == '..' or target.startswith('../') or (prefix and not (
            target == prefix or target.startswith(prefix + '/'))):
        raise ValueError('Buddy archive link leaves release: ' + name)
    return target


def release_member(members, name, prefix):
    visited = set()
    while name not in visited:
        visited.add(name)
        member = members.get(name)
        if member is None:
            break
        if member.isfile():
            return member
        if not (member.issym() or member.islnk()):
            break
        name = release_link(name, member, prefix)
    raise ValueError('Buddy executable/library absent from release: ' + name)


def required_tools(items=None):
    routes = {'native', 'stock'} if items is None else {r.get('ame') for r in items}
    names = {'gem5.opt', 'riscv-gcc', 'riscv-objdump', 'riscv-readelf'}
    if routes & {'paired', 'stock', 'native'}:
        names.update(('buddy-opt', 'buddy-translate', 'buddy-llc', 'ruyi-llc'))
    if routes & {'paired', 'native'}:
        names.update(('clang', 'ld.lld', 'llvm-objdump'))
    if 'native' in routes:
        names.add('gdb')
    return names


def build_record_verified(record, log, info, lock, *, component='gem5', audit=None):
    """Bind original build events and a separately captured review to actual tools."""
    required = ('reviewer', 'reviewed_at', 'review_basis', 'command', 'compiler',
                'commit', 'binary_sha256', 'log_sha256', 'audit_sha256',
                'workdir', 'source_path', 'build_id', 'log', 'audit')
    if not all(isinstance(record.get(k), str) and record[k].strip() for k in required):
        return False
    if (record.get('schema_version') != 2 or record.get('component') != component
            or record.get('source_status') != '' or record.get('source_status_after') != ''
            or type(record.get('exit')) is not int or record['exit'] != 0
            or record['commit'] != lock['commits'][component]
            or sha(log) != record['log_sha256'] or audit is None
            or sha(audit) != record['audit_sha256']):
        return False
    primary = 'gem5.opt' if component == 'gem5' else 'ruyi-llc'
    if record['binary_sha256'] != info['tools'][primary]['sha256']:
        return False
    if (record['source_path'] != info['repos'][component]['path']
            or not Path(record['workdir']).is_absolute()):
        return False
    lines = read(log).splitlines()
    events = [('COMMIT', record['commit']), ('COMMAND', record['command']),
              ('COMPILER', record['compiler']), ('SOURCE_STATUS', ''),
              ('BINARY_SHA256', record['binary_sha256']), ('EXIT', '0')]
    indices = []
    for key, value in events:
        matches = [i for i, line in enumerate(lines) if line.startswith('PROVENANCE_' + key + '=')]
        if len(matches) != 1 or lines[matches[0]] != 'PROVENANCE_' + key + '=' + value:
            return False
        indices.append(matches[0])
    if indices != sorted(indices) or indices[-1] != len(lines) - 1:
        return False
    after = [i for i, line in enumerate(lines) if line.startswith('PROVENANCE_SOURCE_STATUS_AFTER=')]
    if (len(after) != 1 or lines[after[0]] != 'PROVENANCE_SOURCE_STATUS_AFTER='
            or not indices[3] < after[0] < indices[4]):
        return False
    body = '\n'.join(lines[indices[3] + 1:indices[4]])
    if record['compiler'] not in body.splitlines():
        return False
    if component == 'gem5':
        if not (re.search(r'(?m)^scons: Building targets', body)
                and re.search(r'(?m)^scons: done building targets\.', body)
                and re.search(r'(?m)^.*(?:g\+\+|\bCXX\b).*\.o(?:\s|$)', body)
                and re.search(r'(?m)^.*(?:\bLINK\b|g\+\+).*gem5\.opt(?:\s|$)', body)
                and 'scons: ***' not in body):
            return False
        names = {'gem5.opt'}
        configuration = dict(re.findall(r'^    ([A-Z0-9_]+) = (.*)$',
                                        info['tools'][primary]['version'], re.M))
        if configuration != lock['gem5_build_options']:
            return False
    else:
        progress = re.findall(r'^\[(\d+)/(\d+)\] ', body, re.M)
        if (not progress or any(int(total) != len(progress) or int(step) != i
                                for i, (step, total) in enumerate(progress, 1))
                or 'ninja: build stopped' in body
                or not re.search(r'(?m)^\[\d+/\d+\] Building CXX object ', body)
                or not re.search(r'(?m)^\[\d+/\d+\] Linking CXX executable bin/llc$', body)):
            return False
        names = {'ruyi-llc', 'clang', 'ld.lld', 'llvm-objdump'} & info['tools'].keys()
        configuration = lock['ruyi_cmake']
    if record.get('configuration') != configuration:
        return False
    # The review is a separate, dated capture: never append later inspection
    # output to the historical build log or imply that it was captured at build time.
    reviewed = load(audit)
    if (reviewed.get('commit') != record['commit']
            or reviewed.get('source_status') != ''
            or reviewed.get('workdir') != record['workdir']
            or reviewed.get('source_path') != record['source_path']
            or not reviewed.get('source_status_after_basis')
            or reviewed.get('captured_at') != record['reviewed_at']
            or reviewed.get('build_log_sha256') != record['log_sha256']
            or reviewed.get('configuration') != configuration
            or not isinstance(reviewed.get('build_environment'), dict)
            or not reviewed['build_environment']
            or reviewed.get('artifacts') != record.get('artifacts')):
        return False
    artifacts = record.get('artifacts', {})
    if not isinstance(artifacts, dict) or not names <= artifacts.keys():
        return False
    for name in names:
        artifact = artifacts[name]
        actual = info['tools'][name]
        if any(artifact.get(k) != actual[k] for k in ('resolved_path', 'sha256', 'size')):
            return False
        if artifact.get('capture') not in ('build', 'post-build-review'):
            return False
        if name == primary and artifact['capture'] != 'build':
            return False
        if artifact['capture'] == 'build' and name != primary and (
                'PROVENANCE_ARTIFACT=' + name + ' ' + artifact['sha256'] not in lines):
            return False
    if component == 'ruyi':
        clang_target = Path(info['tools'].get('clang', {}).get(
            'resolved_path', 'clang')).name
        for name, target in (('clang', clang_target), ('ld.lld', 'lld'),
                             ('llvm-objdump', 'llvm-objdump')):
            if name in names and not re.search(
                    r'(?m)^\[\d+/\d+\] Linking CXX executable bin/' + re.escape(target) + r'$', body):
                return False
    return True

def gem5_provenance_verified(ev, info, lock, *, component='gem5'):
    """Verify a reviewed build record; a version string alone is not provenance."""
    if info.get(component + '_build_source') != 'REVIEWED_BUILD_RECORD':
        return False
    path = ev / (component + '-build-record.json')
    return (sha(path) == info.get(component + '_build_record_sha256')
            and build_record_verified(load(path), ev / (component + '-build.log'),
                                      info, lock, component=component,
                                      audit=ev / (component + '-build-audit.json')))


def conda_json(log):
    """Read a JSON response from the recorded Conda command."""
    lines = read(log).splitlines()[1:]
    for index, line in enumerate(lines):
        if line.startswith(('{', '[')) and not line.startswith('[exit='):
            return json.JSONDecoder().raw_decode('\n'.join(lines[index:]))[0]
    raise ValueError('Conda JSON output missing: ' + log.name)


def preflight(out, items=None, *, root=ROOT, lock=None):
    original_check(root)
    lock = live_lock(root) if lock is None else lock
    commits = lock['commits']
    env = os.environ.copy()
    validate_paths(lock, env, ROOT)
    if 'toolchain' in lock:
        env['AME_TOOLCHAIN'] = lock['toolchain']['id']

    def query(args):
        return output(args, env=env)
    overrides = ('LD_PRELOAD', 'LD_AUDIT', 'PYTHONPATH', 'PYTHONHOME',
                 'GCC_EXEC_PREFIX', 'COMPILER_PATH', 'CPATH', 'C_INCLUDE_PATH',
                 'CPLUS_INCLUDE_PATH', 'LIBRARY_PATH', 'BASH_ENV', 'ENV')
    active = [name for name in overrides if env.get(name)]
    if active:
        raise ValueError('Unexpected toolchain override: ' + ', '.join(active))
    ev = out / 'environment'
    ev.mkdir(parents=True, exist_ok=True)
    names = required_tools(items)
    need_buddy = 'buddy-opt' in names
    need_ruyi = 'ruyi-llc' in names
    need_mapping = items is None or any(
        r.get('ame') in ('review_required', 'stock', 'paired', 'native') for r in items)
    keys = ['AME_GEM5', 'RISCV_PREFIX']
    if need_buddy:
        keys.extend(('BUDDY_BIN', 'BUDDY_ARCHIVE'))
    if need_ruyi:
        keys.extend(('RUYI_CLANG', 'RUYI_SRC'))
    if need_mapping or need_buddy:
        keys.append('BUDDY_SRC')
    for key in keys:
        if not env.get(key):
            raise ValueError('Activate the existing environment and set ' + key)
    gem = Path(env['AME_GEM5']).resolve()
    buddy = Path(env['BUDDY_BIN']).resolve() if need_buddy else None
    clang = Path(env['RUYI_CLANG']).resolve() if need_ruyi else None
    gbin = Path(env.get('GEM5_BIN', str(gem / 'build/RISCV/gem5.opt'))).resolve()
    env['GEM5_BIN'] = str(gbin)
    tools = {'gem5.opt': gbin}
    if 'gdb' in names:
        debugger = shutil.which(env.get('GDB_BIN', 'gdb'), path=env.get('PATH'))
        if not debugger:
            raise ValueError('Host GDB with Python support is required for Native observation')
        tools['gdb'] = Path(debugger).resolve()
        env['GDB_BIN'] = str(tools['gdb'])
        check = ev / 'gdb-python.log'
        rc = invoke([tools['gdb'], '--batch', '--nx', '--quiet', '-ex',
                     'python import gdb; print("AME_GDB_PYTHON_OK")'], check, env,
                    timeout=15)
        if rc or 'AME_GDB_PYTHON_OK' not in read(check).splitlines():
            raise ValueError('Host GDB Python support unavailable')
    if need_buddy:
        tools.update({name: buddy / name for name in
                      ('buddy-opt', 'buddy-translate', 'buddy-llc')})
    if need_ruyi:
        candidates = {'clang': clang, 'ld.lld': clang.parent / 'ld.lld',
                      'llvm-objdump': clang.parent / 'llvm-objdump',
                      'ruyi-llc': clang.parent / 'llc'}
        tools.update({name: path for name, path in candidates.items() if name in names})
    for name in ('gcc', 'objdump', 'readelf'):
        tool = shutil.which(env['RISCV_PREFIX'] + name, path=env.get('PATH'))
        if not tool:
            raise ValueError('Missing GNU tool: ' + env['RISCV_PREFIX'] + name)
        tools['riscv-' + name] = Path(tool).resolve()
        if 'toolchain' in lock and tools['riscv-' + name] != (
                Path(env['GNU_RISCV_BIN']) / (env['RISCV_PREFIX'] + name)).resolve():
            raise ValueError('GNU PATH tool differs from selected installation: ' + name)
    repos = {'gem5': gem}
    buddy_source = Path(env['BUDDY_SRC']).resolve() if env.get('BUDDY_SRC') else None
    if need_buddy or need_mapping or (buddy_source is not None and (buddy_source / '.git').exists()):
        repos['buddy'] = buddy_source
    if need_ruyi:
        repos['ruyi'] = Path(env['RUYI_SRC']).resolve()
    # Use the same canonical paths that preflight actually inspects.
    env['AME_GEM5'] = str(gem)
    if need_buddy:
        env['BUDDY_BIN'] = str(buddy)
    if need_ruyi:
        env['RUYI_CLANG'] = str(clang)
        env['RUYI_SRC'] = str(repos['ruyi'])
    if 'buddy' in repos:
        env['BUDDY_SRC'] = str(repos['buddy'])
    keys = ('CONDA_DEFAULT_ENV', 'CONDA_PREFIX', 'AME_GEM5', 'GEM5_BIN', 'GDB_BIN',
            'BUDDY_BIN', 'BUDDY_SRC', 'BUDDY_ARCHIVE', 'RUYI_CLANG', 'RUYI_SRC',
            'RISCV_PREFIX', 'PATH', 'LD_LIBRARY_PATH',
            'GEM5_BUILD_RECORD', 'RUYI_BUILD_RECORD', *overrides)
    keys += tuple(sorted(name for name in env if name.startswith('ZTT_')))
    info = {
        'python': sys.version,
        'project_root': str(ROOT),
        'host': query(['uname', '-a']),
        'os_release': read(Path('/etc/os-release')),
        'environment': {key: env.get(key, '') for key in keys},
        'repos': {}, 'tools': {}, 'libraries': {}, 'library_resolution': {},
    }
    if 'toolchain' in lock:
        info['toolchain'] = lock['toolchain']
        info['environment']['AME_TOOLCHAIN'] = lock['toolchain']['id']
        info['environment']['GNU_RISCV_BIN'] = env['GNU_RISCV_BIN']
    if need_buddy and query(['uname', '-m']) != 'x86_64':
        raise ValueError('The supplied Buddy release expects x86_64')
    for name, path in list(repos.items()):
        try:
            commit = query(['git', '-C', path, 'rev-parse', 'HEAD'])
            status = query(['git', '-C', path, 'status', '--short'])
            if commit != commits[name]:
                raise ValueError(f'{name} commit mismatch: {commit} != {commits[name]}')
            if subprocess.run(['git', '-C', str(path), 'diff', '--quiet',
                               '--ignore-submodules=none', 'HEAD', '--'], env=env).returncode:
                raise ValueError(name + ' has modified tracked files')
            submodules = query(['git', '-C', path, 'submodule', 'status', '--recursive'])
            if any(line.startswith(('+', 'U')) for line in submodules.splitlines()):
                raise ValueError(name + ' has a mismatched submodule checkout')
        except (ValueError, OSError, subprocess.CalledProcessError):
            if name != 'buddy' or need_buddy or need_mapping:
                raise
            print('Buddy source: unavailable')
            del repos[name]
            continue
        inventory = {}
        for key, options in (('untracked', ['--others', '--exclude-standard']),
                             ('ignored', ['--others', '--ignored', '--exclude-standard', '--directory'])):
            raw = subprocess.check_output(['git', '-C', str(path), 'ls-files', '-z', *options], env=env)
            inventory[key] = sorted(os.fsdecode(entry) for entry in raw.split(b'\0') if entry)
        inventory['untracked_sha256'] = {
            relative: sha(path / relative) for relative in inventory['untracked']
            if (path / relative).is_file()}
        info['repos'][name] = {'path': str(path), 'commit': commit, 'status': status,
                               'submodule_status': submodules, 'worktree_inventory': inventory}
        dump(ev / 'versions.json', info)
    if 'buddy' in repos:
        tree = query(['git', '-C', repos['buddy'], 'ls-tree', '-r', 'HEAD'])
        info['buddy_llvm_gitlinks'] = {
            match[2]: match[1] for match in re.finditer(
                r'^160000 commit ([0-9a-f]+)\t([^\n]+)$', tree, re.M)
            if 'llvm' in match[2].lower()}
    if need_buddy:
        archive = Path(env['BUDDY_ARCHIVE']).resolve()
        if archive.name != lock['buddy_archive_name']:
            raise ValueError('Buddy archive filename differs from lock')
        if not archive.is_file() or sha(archive) != lock['buddy_archive_sha256']:
            raise ValueError('Buddy archive missing or hash differs; set BUDDY_ARCHIVE')
        info['buddy_archive'] = {'path': str(archive), 'sha256': sha(archive)}
        if 'toolchain' in lock:
            env['BUDDY_ARCHIVE'] = str(archive)
            info['environment']['BUDDY_ARCHIVE'] = str(archive)
    profile = load(root / 'config/profiles/gem5-default.json')
    profile_keys = ('amenlen', 'ameudsz', 'cpu', 'memory', 'base_isa', 'ruyi_profile')
    if tuple(profile[k] for k in profile_keys) != (
            4, 32, 'minor', '128MiB', 'rv64gc', 'clang-runtime-u32-m32-a4'):
        raise ValueError('The official scripts implement only the fixed profile')
    info['profile'] = profile
    for name, path in tools.items():
        if not path.is_file() or not os.access(path, os.X_OK):
            raise ValueError('Not executable: ' + str(path))
        if name.startswith('buddy-') and not path.resolve().is_relative_to(buddy.parent):
            raise ValueError('Buddy executable leaves selected installation: ' + name)
        if name == 'gem5.opt':
            # Some gem5 builds create the default m5out before handling options.
            # Keep this version-only invocation out of the project root.
            scratch = ROOT / 'tmp'
            scratch.mkdir(exist_ok=True)
            with tempfile.TemporaryDirectory(dir=scratch) as directory:
                version = output([path, '--build-info'], env=env, cwd=directory)
        else:
            version = query([path, '--version'])
        info['tools'][name] = {'path': str(path), 'resolved_path': str(path.resolve()),
                               'version': version, 'sha256': sha(path),
                               'size': path.stat().st_size}
        if name in ('clang', 'ld.lld') and commits['ruyi'] not in version:
            raise ValueError(name + ' build commit mismatch')
        if name == 'gem5.opt' and dict(re.findall(
                r'^    ([A-Z0-9_]+) = (.*)$', version, re.M)) != lock['gem5_build_options']:
            raise ValueError('gem5 build options differ from the reviewed baseline')
        if not name.startswith('riscv-'):
            log = ev / f'ldd-{name}.log'
            rc = invoke(['ldd', path], log, env)
            if rc != 0 or 'not found' in read(log):
                raise ValueError('Dynamic link audit failed: ' + name)
            linked = []
            for line in read(log).splitlines():
                match = re.search(r'(?:=>\s+|^\s*)(/[^\s]+)', line)
                if match:
                    lib = Path(match[1])
                    if lib.is_file():
                        if 'toolchain' in lock:
                            base = Path(env['BUDDY_SRC']).parent
                            roots = managed_roots(ROOT, base)
                            allowed = [Path(env['BUDDY_BIN']).resolve().parent,
                                       Path(env['RUYI_CLANG']).resolve().parent.parent,
                                       Path(env['GNU_RISCV_BIN']).resolve().parent,
                                       Path(env['AME_GEM5']).resolve()]
                            if within(lib, roots) and not any(
                                    lib.resolve().is_relative_to(p.resolve()) for p in allowed):
                                raise ValueError('Library from another toolchain: ' + str(lib))
                        linked.append((str(lib), str(lib.resolve())))
                        if str(lib) not in info['libraries']:
                            info['libraries'][str(lib)] = sha(lib)
            info['library_resolution'][name] = sorted(linked)
        dump(ev / 'versions.json', info)
    if need_buddy:
        # Compare the actually executed tools and package-provided linked libraries
        # with the contents of the verified release, including archive links.
        install = buddy.parent
        paths = {path.resolve() for name, path in tools.items() if name.startswith('buddy-')}
        paths.update(Path(name).resolve() for name in info['libraries']
                     if Path(name).resolve().is_relative_to(install))
        matched = {}
        with release_tar(archive, env) as package:
            members, prefix = release_members(package)
            for path in sorted(paths):
                rel = path.relative_to(install).as_posix()
                member = release_member(members, posixpath.join(prefix, rel), prefix)
                with package.extractfile(member) as stream:
                    digest = hashlib.file_digest(stream, 'sha256').hexdigest()
                if sha(path) != digest:
                    raise ValueError('Buddy executable/library differs from release: ' + rel)
                matched[rel] = digest
        info['buddy_archive_members'] = matched
    info['runtime_sha256'] = runtime_hashes(gem)
    for rel in info['runtime_sha256']:
        path = gem / rel
        target = ev / 'runtime' / path.relative_to(gem)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        if sha(target) != info['runtime_sha256'][path.relative_to(gem).as_posix()]:
            raise ValueError('Runtime changed during capture: ' + str(path))
    info['interpreter_sha256'] = {}
    for component, tool in (('gem5', 'gem5.opt'), ('ruyi', 'ruyi-llc')):
        if tool not in tools:
            continue
        source_key = component + '_build_source'
        record_key = component + '_build_record_sha256'
        info[source_key] = ('COMMIT_REPORTED_BY_BINARY' if commits[component] in
                            info['tools'][tool]['version'] else 'BUILD_PROVENANCE_UNVERIFIED')
        variable = component.upper() + '_BUILD_RECORD'
        if env.get(variable):
            record_path = Path(env[variable]).resolve()
            if not record_path.is_file():
                raise ValueError(variable + ' does not name an existing record; '
                                 'unset it for functional research without provenance approval')
            record = load(record_path)
            log = record_path.parent / record['log']
            audit = record_path.parent / record['audit']
            if not build_record_verified(record, log, info, lock, component=component,
                                         audit=audit):
                raise ValueError(component + ' build record does not match the actual binary')
            shutil.copy2(log, ev / (component + '-build.log'))
            shutil.copy2(audit, ev / (component + '-build-audit.json'))
            saved = ev / (component + '-build-record.json')
            shutil.copy2(record_path, saved)
            info[record_key] = sha(saved)
            info[source_key] = 'REVIEWED_BUILD_RECORD'
    if need_ruyi:
        cache = clang.parent.parent / 'CMakeCache.txt'
        expected = lock['ruyi_cmake']
        if not cache.is_file():
            raise ValueError('Ruyi CMakeCache missing; provenance review required')
        config = dict(re.findall(r'^([^#/:\n]+):[^=\n]+=(.*)$', read(cache), re.M))
        (ev / 'ruyi-cmake.txt').write_text('\n'.join(
            f'{key}={config.get(key, "MISSING")}' for key in expected) + '\n', encoding='utf-8')
        differences = [f'{k}: {config.get(k)} != {v}'
                       for k, v in expected.items() if config.get(k) != v]
        if differences:
            raise ValueError('Ruyi CMake configuration differs: ' + '; '.join(differences))
        if Path(config.get('CMAKE_HOME_DIRECTORY', '')).resolve() != repos['ruyi'] / 'llvm':
            raise ValueError('Ruyi CMake source directory differs from locked checkout')
        info['ruyi_cmake'] = {k: config[k] for k in expected}
        features = ev / 'ruyi-features.log'
        rc = invoke([tools['ruyi-llc'], '-mtriple=riscv64', '-mattr=help',
                     '/dev/null', '-o', '/dev/null'], features, env)
        if rc:
            raise ValueError('Ruyi feature query failed: ' + str(rc))
        supported = set(re.findall(r'^\s*([\w-]+)\s+-\s+', read(features), re.M))
        wanted = {part[1:] for part in lock['buddy_codegen']['mattr'].split(',')
                  if part.startswith('+')}
        if not wanted <= supported:
            raise ValueError('Ruyi target features missing: ' + ', '.join(sorted(wanted - supported)))
        info['ruyi_features_sha256'] = sha(features)
        env['RUYI_LLC'] = str(tools['ruyi-llc'])
        env['RUYI_FEATURES_LOG'] = str(features.resolve())
        info['llvm_source_relation'] = {}
        for name, commit in info.get('buddy_llvm_gitlinks', {}).items():
            git = ['git', '-C', str(repos['ruyi'])]
            relation = 'UNVERIFIED'
            if commit == commits['ruyi']:
                relation = 'SAME_SOURCE_COMMIT'
            elif subprocess.run([*git, 'merge-base', '--is-ancestor', commit,
                                 commits['ruyi']], capture_output=True, env=env).returncode == 0:
                relation = 'BUDDY_DEPENDENCY_ANCESTOR'
            elif subprocess.run([*git, 'merge-base', '--is-ancestor', commits['ruyi'],
                                 commit], capture_output=True, env=env).returncode == 0:
                relation = 'RUYI_ANCESTOR'
            info['llvm_source_relation'][name] = relation
    if (need_ruyi or ('toolchain' in lock and 'buddy' in repos)) and (
            info.get('buddy_llvm_gitlinks', {}).get('llvm') !=
            lock.get('buddy_llvm_commit', commits['ruyi'])):
        raise ValueError('Buddy LLVM source differs from its locked dependency')
    if shutil.which('conda', path=env.get('PATH')):
        invoke(['conda', 'list'], ev / 'conda-list.log', env)
    info['conda_explicit'] = {}
    info['conda_interpreters'] = {}
    info['conda_pip'] = {}
    info['conda_packages'] = {}
    info['conda_identity_logs'] = {}
    test_env = lock.get('conda_roles', {}).get('ame-ztt-v06', 'ame-ztt-v06')
    gem5_env = lock.get('conda_roles', {}).get('ame-gem5', 'ame-gem5')
    for name, version in lock.get('conda_python', {}).items():
        log = ev / f'conda-{name}-explicit.log'
        if invoke(['conda', 'list', '-n', name, '--explicit'], log, env):
            raise ValueError('Conda environment unavailable: ' + name)
        entries = sorted(line.strip() for line in read(log).splitlines()
                         if line.startswith(('https://', 'http://', 'file://')))
        if not any('/python-' + version + '-' in line for line in entries):
            raise ValueError('Conda Python version differs: ' + name)
        info['conda_explicit'][name] = {
            'sha256': sha(log), 'packages': entries}
        identity_log = ev / f'conda-{name}-python.log'
        code = ('import json, sys; print(json.dumps({'
                '"prefix": sys.prefix, "executable": sys.executable, '
                '"version": sys.version.split()[0]}))')
        if invoke(['conda', 'run', '-n', name, 'python', '-c', code],
                  identity_log, env):
            raise ValueError('Conda interpreter unavailable: ' + name)
        identity = conda_json(identity_log)
        if identity['version'] != version:
            raise ValueError('Conda interpreter version differs: ' + name)
        if name == test_env and (
                Path(identity['prefix']).resolve() != Path(sys.prefix).resolve()
                or Path(identity['executable']).resolve() != Path(sys.executable).resolve()):
            raise ValueError('Active interpreter is not in the locked test environment')
        info['conda_interpreters'][name] = identity
        info['interpreter_sha256'][name] = sha(Path(identity['executable']))
        packages_log = ev / f'conda-{name}-packages.log'
        if invoke(['conda', 'list', '-n', name, '--json'], packages_log, env):
            raise ValueError('Conda package query failed: ' + name)
        packages = conda_json(packages_log)
        info['conda_packages'][name] = sorted(
            (p['name'], p['version'], p.get('build_string', ''), p.get('channel', ''))
            for p in packages)
        info['conda_identity_logs'][name] = {
            'python': sha(identity_log), 'packages': sha(packages_log)}
        info['conda_pip'][name] = sorted(
            (p['name'], p['version'], p.get('build_string', '')) for p in packages
            if p.get('channel') == 'pypi' or p.get('platform') == 'pypi')
    if info['conda_interpreters']:
        log = ev / 'conda-environments.log'
        if invoke(['conda', 'env', 'list', '--json'], log, env):
            raise ValueError('Conda environment inventory unavailable')
        environment_paths = {path: str(Path(path).resolve())
                             for path in conda_json(log)['envs']}
        roots = {Path(path) for path in environment_paths.values()}
        selected = {Path(entry['prefix']).resolve()
                    for entry in info['conda_interpreters'].values()}
        if not selected <= roots:
            raise ValueError('Selected Conda prefix missing from environment inventory')
        # The base environment can contain the selected named environments.
        # Match the most specific prefix, not an enclosing installation root.
        for name in info['libraries']:
            library = Path(name).resolve()
            owners = [path for path in roots if library.is_relative_to(path)]
            if owners and max(owners, key=lambda path: len(path.parts)) not in selected:
                raise ValueError('Library from another Conda environment: ' + name)
        info['conda_environments'] = environment_paths
        info['conda_selected_prefixes'] = sorted(str(path) for path in selected)
        info['conda_environments_sha256'] = sha(log)
    if lock.get('conda_python', {}).get(test_env) not in (None, sys.version.split()[0]):
        raise ValueError('Active Python differs from the locked test environment')
    if gem5_env in info['conda_interpreters']:
        prefix = Path(info['conda_interpreters'][gem5_env]['prefix']).resolve()
        version = lock['conda_python'][gem5_env]
        python_abi = '.'.join(version.split('.')[:2])
        loaded = re.search(r'libpython' + re.escape(python_abi) +
                           r'[a-z]*\.so(?:\.\d+)*\s*=>\s*(/[^\s]+)',
                           read(ev / 'ldd-gem5.opt.log'))
        if not loaded or not Path(loaded[1]).resolve().is_relative_to(prefix):
            raise ValueError('gem5 Python library does not belong to the locked environment')
    if 'gnu_toolchain' in lock:
        gcc = tools['riscv-gcc']
        expected = lock['gnu_toolchain']
        version = info['tools']['riscv-gcc']['version']
        if (query([gcc, '-dumpfullversion']) != expected['gcc']
                or 'xPack' not in version):
            raise ValueError('GNU GCC release differs from lock')
        for name in ('riscv-objdump', 'riscv-readelf'):
            if not re.search(r'\b' + re.escape(expected['binutils']) + r'\b',
                             info['tools'][name]['version']):
                raise ValueError('GNU Binutils version differs: ' + name)
        info['gnu_xpack_directory_match'] = any(
            part.endswith('-' + expected['xpack']) for part in gcc.parts)
        if not info['gnu_xpack_directory_match']:
            raise ValueError('GNU xPack distribution path differs from lock')
        info['gnu_internal'] = {}
        for name in ('as', 'ld', 'cc1', 'collect2'):
            value = query([gcc, '-print-prog-name=' + name])
            path = Path(shutil.which(value, path=env.get('PATH')) or value).resolve()
            if not path.is_file():
                raise ValueError('GNU internal tool unavailable: ' + name)
            if 'toolchain' in lock and not path.is_relative_to(gcc.parent.parent):
                raise ValueError('GNU internal tool outside selected installation: ' + name)
            info['gnu_internal'][name] = {'path': str(path), 'sha256': sha(path)}
            if name in ('as', 'ld'):
                version = query([path, '--version'])
                if not re.search(r'\b' + re.escape(expected['binutils']) + r'\b', version):
                    raise ValueError('GNU internal version differs: ' + name)
                info['gnu_internal'][name]['version'] = version
        for abi in ('lp64', 'lp64d'):
            path = Path(query([gcc, '-march=rv64gc', '-mabi=' + abi,
                                '-print-libgcc-file-name'])).resolve()
            info['gnu_internal']['libgcc-' + abi] = {
                'path': str(path), 'sha256': sha(path) if path.is_file() else None}
        info['gnu_libgcc_policy'] = 'Not requested by the official -nostdlib link'

    info['mapping_sources'] = {}
    if 'buddy' in repos:
        ame = repos['buddy'] / 'midend/include/Dialect/AME/AME.td'
        lower = repos['buddy'] / 'midend/lib/Dialect/AME/Transforms/LegalizeForLLVMExport.cpp'
        for path in (ame, lower):
            if path.is_file():
                shutil.copy2(path, ev / path.name)
                info['mapping_sources'][path.name] = sha(ev / path.name)
        if ame.is_file():
            lines = [f'{i}: {line}' for i, line in enumerate(read(ame).splitlines(), 1)
                     if 'def ' in line or 'let summary' in line]
            (ev / 'AME-operations.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    llvm_paths = ('llvm/include/llvm/IR/IntrinsicsRISCVXAME.td',
                  'llvm/lib/Target/RISCV/RISCVISelLowering.cpp',
                  'llvm/lib/Target/RISCV/RISCVRegisterInfo.td',
                  'llvm/lib/Target/RISCV/RISCVCallingConv.cpp',
                  'llvm/lib/Target/RISCV/RISCVInstrInfoXAME.td',
                  'llvm/lib/IR/Type.cpp',
                  'llvm/include/llvm/IR/IntrinsicsRISCVXAME.def')
    info['llvm_mapping_sources'] = {}
    buddy_commit = info.get('buddy_llvm_gitlinks', {}).get('llvm')
    for backend, commit in (('buddy', buddy_commit), ('ruyi', commits['ruyi'])):
        if backend not in repos or not commit:
            continue
        candidates = [repos['ruyi']] if 'ruyi' in repos else []
        if backend == 'buddy':
            candidates.insert(0, repos['buddy'] / 'llvm')
        captured = {}
        info['llvm_mapping_sources'][backend] = {'commit': commit, 'files': captured}
        for relative in llvm_paths:
            name = Path(relative).name
            output_name = ('ruyi-' + name if backend == 'ruyi' and buddy_commit
                           and buddy_commit != commit else name)
            for repository in candidates:
                if not repository.is_dir():
                    continue
                result = subprocess.run(
                    ['git', '-C', str(repository), 'show', commit + ':' + relative],
                    env=env, capture_output=True)
                if result.returncode:
                    continue
                target = ev / output_name
                target.write_bytes(result.stdout)
                info['mapping_sources'][output_name] = sha(target)
                captured[name] = output_name
                break
    from .generator import requires_official_matmul_example
    if need_buddy and requires_official_matmul_example(items, root):
        example = repos['buddy'] / 'examples/AMEDialect/ame-matmul-4x4.mlir'
        if not example.is_file():
            raise ValueError('Official native 4x4 example missing: ' + str(example))
        shutil.copy2(example, ev / example.name)
        info['native_example_sha256'] = sha(ev / example.name)
        env['BUDDY_NATIVE_EXAMPLE'] = str((ev / example.name).resolve())
    if 'AME.td' not in info['mapping_sources']:
        if need_mapping:
            raise ValueError('Fixed Buddy AME.td required for mapping review')
        print('AME.td: unavailable')
    # Verify captured bytes once per preflight; attempt checks use file identity.
    info['helpers'] = {}
    for name in EXECUTION_HELPERS:
        found = shutil.which(name, path=env.get('PATH'))
        if not found:
            raise ValueError('Missing execution helper: ' + name)
        path = Path(found)
        if name == 'python3' and path.resolve() != Path(sys.executable).resolve():
            raise ValueError('Direct generator Python differs from active interpreter')
        info['helpers'][name] = {'path': str(path), 'sha256': sha(path)}
    inputs = {entry['path']: entry['sha256'] for entry in info['tools'].values()}
    inputs.update(info['libraries'])
    inputs.update({entry['path']: entry['sha256']
                   for entry in info.get('gnu_internal', {}).values()
                   if entry['sha256'] is not None})
    inputs.update({entry['path']: entry['sha256'] for entry in info['helpers'].values()})
    inputs.update({entry['executable']: info['interpreter_sha256'][name]
                   for name, entry in info['conda_interpreters'].items()})
    inputs.update({str(gem / name): digest for name, digest in info['runtime_sha256'].items()})
    source_inputs = fingerprint(root=root, folders=('suite', 'isa', 'pilot',
                                                      'config', 'registry'))
    project_inputs = {str(root / name): digest for name, digest in source_inputs.items()}
    inputs.update(project_inputs)
    info['execution_files'] = {}
    for name, digest in inputs.items():
        path = Path(name)
        identity = file_identity(path)
        actual = execution_digest(path, root=root) if name in project_inputs else sha(path)
        if actual != digest or file_identity(path) != identity:
            raise ValueError('Execution input changed during preflight: ' + name)
        info['execution_files'][name] = identity
    info['execution_sha256'] = inputs
    dump(ev / 'profile.json', profile)
    dump(ev / 'versions.json', info)
    dump(ev / 'preflight.json', {'status': 'PASS'})
    env.update(ZTT_NATIVE_CONTROL='1' if 'clang' in names else '0',
               ZTT_TRACE='1', ZTT_BUILD_ONLY='0', ZTT_TIMEOUT='60s',
               PYTHONDONTWRITEBYTECODE='1')
    return env
