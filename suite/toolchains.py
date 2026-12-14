"""Resolve a registered toolchain without modifying the process environment."""
import os
import re
from pathlib import Path

from .common import ROOT, load, source_digest as digest


def fields(value, names):
    if not isinstance(value, dict) or set(value) != set(names.split()):
        raise ValueError('Invalid toolchain configuration fields: ' + names)


def hex_value(value, length):
    if not isinstance(value, str) or not re.fullmatch(r'[0-9a-f]{%d}' % length, value):
        raise ValueError('Invalid toolchain digest or commit')


def strings(value):
    if not isinstance(value, dict) or not value or any(
            not isinstance(v, str) or not v for v in value.values()):
        raise ValueError('Invalid toolchain string mapping')


def relative(value):
    if (not isinstance(value, str) or not value or Path(value).is_absolute()
            or '..' in Path(value).parts or any(c in value for c in '\r\n:')):
        raise ValueError('Invalid toolchain installation path')


def approvals(values):
    if not isinstance(values, list):
        raise ValueError('Invalid approved environment digest list')
    for value in values:
        hex_value(value, 64)


def resolve(root=ROOT, selector=None):
    """Resolve the selected registered toolchain."""
    data = load(root / 'config/toolchain-lock.json')
    if not isinstance(data, dict):
        raise ValueError('Invalid toolchain lock')
    if 'schema_version' not in data:
        if not isinstance(data.get('commits'), dict) or 'acceptance_baseline' not in data:
            raise ValueError('Unrecognized legacy toolchain lock')
        if selector is not None:
            raise ValueError('Legacy lock does not support a toolchain selector')
        approvals(data.get('approved_environment_sha256', []))
        return data
    fields(data, 'schema_version default_toolchain specification acceptance_baseline '
                 'components codegen toolchains')
    if type(data['schema_version']) is not int or data['schema_version'] != 2:
        raise ValueError('Unsupported toolchain schema')
    fields(data['specification'], 'version commit')
    strings(data['specification'])
    if data['specification'] != {'version': 'v0.6', 'commit': '8d27acd'}:
        raise ValueError('Unsupported test specification')
    fields(data['acceptance_baseline'], 'controls R1 R2 R3 R4 R5 R6 R7 shared')
    for value in data['acceptance_baseline'].values():
        hex_value(value, 64)
    components = data['components']
    fields(components, 'buddy ruyi gem5 gnu conda')
    for kind, catalog in components.items():
        if not isinstance(catalog, dict) or not catalog:
            raise ValueError('Empty component catalog: ' + kind)
        for name, entry in catalog.items():
            if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', name):
                raise ValueError('Invalid component ID: ' + name)
            if kind == 'buddy':
                fields(entry, 'commit archive_name archive_sha256 source_dir bin_dir')
                hex_value(entry['commit'], 40)
                hex_value(entry['archive_sha256'], 64)
                relative(entry['archive_name'])
                if Path(entry['archive_name']).name != entry['archive_name']:
                    raise ValueError('Invalid Buddy archive name')
                relative(entry['source_dir'])
                relative(entry['bin_dir'])
            elif kind == 'ruyi':
                fields(entry, 'commit cmake source_dir clang')
                hex_value(entry['commit'], 40)
                fields(entry['cmake'], 'CMAKE_BUILD_TYPE LLVM_ENABLE_PROJECTS '
                       'LLVM_TARGETS_TO_BUILD LLVM_INCLUDE_TESTS LLVM_INCLUDE_EXAMPLES '
                       'LLVM_INCLUDE_BENCHMARKS LLVM_ENABLE_ZSTD '
                       'CLANG_ENABLE_STATIC_ANALYZER CLANG_ENABLE_ARCMT')
                strings(entry['cmake'])
                relative(entry['source_dir'])
                relative(entry['clang'])
            elif kind == 'gem5':
                fields(entry, 'commit build_options source_dir binary')
                hex_value(entry['commit'], 40)
                options = entry['build_options']
                if (not isinstance(options, dict)
                        or not {'USE_RISCV_ISA', 'BUILD_ISA', 'KVM_ISA', 'PROTOCOL'} <= options.keys()
                        or any(not isinstance(v, str) for v in options.values())
                        or options['USE_RISCV_ISA'] != 'True' or options['BUILD_ISA'] != 'True'):
                    raise ValueError('Invalid gem5 build options')
                relative(entry['source_dir'])
                relative(entry['binary'])
            elif kind == 'gnu':
                fields(entry, 'versions bin_dir prefix')
                fields(entry['versions'], 'gcc xpack binutils')
                strings(entry['versions'])
                relative(entry['bin_dir'])
                relative(entry['prefix'])
            else:
                roles = {key: value for key, value in entry.items()
                         if key != 'env_names'}
                fields(roles, 'ame-ztt-v06 ame-gem5')
                strings(roles)
                if 'env_names' in entry:
                    names = entry['env_names']
                    fields(names, 'ame-ztt-v06 ame-gem5')
                    strings(names)
                    if (len(set(names.values())) != 2 or any(
                            not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', name)
                            for name in names.values())):
                        raise ValueError('Invalid Conda environment names')
    codegens = data['codegen']
    if not isinstance(codegens, dict) or not codegens:
        raise ValueError('Missing codegen contract')
    for config in codegens.values():
        fields(config, 'mattr abi triple')
        strings(config)
        features = config['mattr'].split(',')
        if (config['abi'] != 'lp64' or config['triple'] != 'riscv64'
                or not {'+m', '+xame', '+xame-gem5'} <= set(features)
                or any(not re.fullmatch(r'[+-][A-Za-z0-9_-]+', f) for f in features)
                or len({f[1:] for f in features}) != len(features)):
            raise ValueError('Unsupported AME codegen contract')
    combos = data['toolchains']
    if not isinstance(combos, dict) or not combos:
        raise ValueError('Missing toolchain combinations')
    default = data['default_toolchain']
    if not isinstance(default, str) or default not in combos:
        raise ValueError('Unknown default toolchain')
    seen = set()
    for name, combo in combos.items():
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', name) or name == 'latest':
            raise ValueError('Invalid toolchain ID')
        required = 'buddy ruyi gem5 gnu conda codegen approved_environment_sha256'
        fields(combo, required + (' buddy_llvm_commit' if 'buddy_llvm_commit' in combo else ''))
        if 'buddy_llvm_commit' in combo:
            hex_value(combo['buddy_llvm_commit'], 40)
        refs = {k: combo[k] for k in (*components, 'codegen')}
        for kind, ref in refs.items():
            catalog = codegens if kind == 'codegen' else components[kind]
            if not isinstance(ref, str) or ref not in catalog:
                raise ValueError('Unknown component in ' + name + ': ' + kind)
        key = digest({**{kind: (codegens if kind == 'codegen' else components[kind])[ref]
                        for kind, ref in refs.items()},
                      'buddy_llvm_commit': combo.get(
                          'buddy_llvm_commit', components['ruyi'][combo['ruyi']]['commit'])})
        if key in seen:
            raise ValueError('Duplicate toolchain combination')
        seen.add(key)
        approvals(combo['approved_environment_sha256'])
    if selector is None or selector == 'latest':
        selector = default
    elif not isinstance(selector, str):
        raise ValueError('Invalid toolchain selector')
    elif selector not in combos and selector.startswith('v'):
        selector = 'buddy-' + selector
    if selector not in combos:
        raise ValueError('Unknown toolchain: ' + selector)
    combo = combos[selector]
    selected = {kind: catalog[combo[kind]] for kind, catalog in components.items()}
    buddy, ruyi, gem5, gnu = (selected[k] for k in ('buddy', 'ruyi', 'gem5', 'gnu'))
    codegen = codegens[combo['codegen']]
    identity = {'schema_version': 2, 'id': selector, 'components': {
        kind: combo[kind] for kind in components}}
    identity_input = {'identity': identity, 'selected': selected,
                      'codegen': codegen, 'specification': data['specification']}
    if 'buddy_llvm_commit' in combo:
        identity_input['buddy_llvm_commit'] = combo['buddy_llvm_commit']
    identity['sha256'] = digest(identity_input)
    conda = selected['conda']
    roles = conda.get('env_names')
    conda_python = ({name: conda[role] for role, name in roles.items()}
                    if roles else conda)
    lock = {'specification': data['specification'],
            'acceptance_baseline': data['acceptance_baseline'],
            'commits': {k: selected[k]['commit'] for k in ('buddy', 'ruyi', 'gem5')},
            'buddy_archive_name': buddy['archive_name'],
            'buddy_archive_sha256': buddy['archive_sha256'], 'buddy_codegen': codegen,
            'ruyi_cmake': ruyi['cmake'], 'gem5_build_options': gem5['build_options'],
            'gnu_toolchain': gnu['versions'], 'conda_python': conda_python,
            'approved_environment_sha256': combo['approved_environment_sha256'],
            'toolchain': identity, 'installation': selected}
    if roles:
        lock['conda_roles'] = roles
    if 'buddy_llvm_commit' in combo:
        lock['buddy_llvm_commit'] = combo['buddy_llvm_commit']
    return lock


def live_lock(root=ROOT):
    return resolve(root, os.environ.get('AME_TOOLCHAIN'))


def frozen_lock(run, root=None):
    record = load(run / 'selected-scope.json')
    identity = record.get('toolchain')
    if identity is not None:
        fields(identity, 'schema_version id components sha256')
    lock = resolve(root if root is not None else ROOT,
                   identity['id'] if identity is not None else None)
    if lock.get('toolchain') != identity:
        raise ValueError('Frozen toolchain identity differs')
    return lock


def paths(lock, project, base):
    selected = lock['installation']
    buddy, ruyi, gem5, gnu = (selected[k] for k in ('buddy', 'ruyi', 'gem5', 'gnu'))
    gem = project.parent / gem5['source_dir']
    buddy_src = base / buddy['source_dir']
    ruyi_src = base / ruyi['source_dir']
    return {'AME_DIALECT_ROOT': str(project), 'AME_GEM5': str(gem),
            'GEM5_BIN': str(gem / gem5['binary']), 'BUDDY_REPO': str(buddy_src),
            'BUDDY_SRC': str(buddy_src), 'BUDDY_BIN': str(base / buddy['bin_dir']),
            'BUDDY_ARCHIVE': str(base / buddy['archive_name']),
            'RUYI_REPO': str(ruyi_src), 'RUYI_SRC': str(ruyi_src),
            'RUYI_CLANG': str(base / ruyi['clang']),
            'GNU_RISCV_BIN': str(base.parent / gnu['bin_dir']),
            'RISCV_PREFIX': gnu['prefix'], 'ZTT_RESULTS': str(project / 'results'),
            'AME_TOOLCHAIN': lock['toolchain']['id']}


def managed_roots(project, base):
    roots = [base, base.parent / 'ame-ztt-v06', base.parent / 'archive',
             project.parent / 'buddy-mlir']
    catalog = load(project / 'config/toolchain-lock.json').get('components', {})
    for entry in catalog.get('gnu', {}).values():
        directory = base.parent / entry['bin_dir']
        roots.append(directory.parent if directory.parent != base.parent else directory)
    for entry in catalog.get('gem5', {}).values():
        roots.append(project.parent / entry['source_dir'])
    return tuple(roots)


def within(path, roots):
    return any(path.is_relative_to(r) or path.resolve().is_relative_to(r.resolve())
               for r in roots)


def environment(lock, project, base, env):
    values = paths(lock, project, base)
    roots = managed_roots(project, base)
    for name in ('AME_GEM5', 'BUDDY_SRC', 'BUDDY_BIN', 'RUYI_SRC', 'GNU_RISCV_BIN'):
        if not Path(values[name]).is_dir():
            raise ValueError('Missing toolchain directory: ' + values[name])
    tools = [Path(values['BUDDY_BIN']) / name for name in
             ('buddy-opt', 'buddy-translate', 'buddy-llc')]
    tools += [Path(values['RUYI_CLANG']), Path(values['GEM5_BIN'])]
    tools += [Path(values['RUYI_CLANG']).parent / name for name in
              ('llc', 'ld.lld', 'llvm-objdump')]
    tools += [Path(values['GNU_RISCV_BIN']) / (values['RISCV_PREFIX'] + name)
              for name in ('gcc', 'objdump', 'readelf')]
    for path in tools:
        if not path.is_file() or not os.access(path, os.X_OK):
            raise ValueError('Missing executable: ' + str(path))
    if not Path(values['BUDDY_ARCHIVE']).is_file():
        raise ValueError('Missing Buddy archive: ' + values['BUDDY_ARCHIVE'])
    entries = [str(Path(values['RUYI_CLANG']).parent), values['BUDDY_BIN'],
               values['GNU_RISCV_BIN']]
    for entry in env.get('PATH', '').split(os.pathsep):
        if Path(entry).is_absolute() and not within(Path(entry), roots):
            entries.append(entry)
    values['PATH'] = os.pathsep.join(dict.fromkeys(entries))
    if env.get('LD_LIBRARY_PATH'):
        entries = [entry for entry in env['LD_LIBRARY_PATH'].split(os.pathsep)
                   if entry and not within(Path(entry), roots)]
        values['LD_LIBRARY_PATH'] = os.pathsep.join(entries)
    validate_paths(lock, dict(env, **values), project)
    return values


def validate_paths(lock, env, project=ROOT):
    if 'toolchain' not in lock:
        return
    if env.get('AME_TOOLCHAIN', lock['toolchain']['id']) != lock['toolchain']['id']:
        raise ValueError('Selected toolchain differs; reload env.sh')
    base = Path(env.get('BUDDY_SRC', '')).parent
    expected = paths(lock, project, base)
    for name in ('BUDDY_SRC', 'BUDDY_BIN', 'BUDDY_ARCHIVE', 'RUYI_SRC', 'RUYI_CLANG',
                 'AME_GEM5', 'GEM5_BIN', 'GNU_RISCV_BIN', 'RISCV_PREFIX'):
        if not env.get(name) or (env[name] != expected[name] and (
                name == 'RISCV_PREFIX' or Path(env[name]).resolve() != Path(expected[name]).resolve())):
            raise ValueError('Toolchain path differs: ' + name + '; reload env.sh')
    if not base.is_absolute():
        raise ValueError('Toolchain root must be absolute')
    buddy = lock['installation']['buddy']
    for name, relative_name in (('BUDDY_SRC', buddy['source_dir']),
                                ('BUDDY_BIN', buddy['bin_dir'])):
        if Path(env[name]).resolve() != base.resolve() / relative_name:
            raise ValueError('Buddy path leaves selected installation: ' + name)
    roots = managed_roots(project, base)
    selected = (Path(expected['BUDDY_BIN']), Path(expected['RUYI_CLANG']).parent,
                Path(expected['GNU_RISCV_BIN']))
    for entry in env.get('PATH', '').split(os.pathsep):
        if not entry or not Path(entry).is_absolute():
            raise ValueError('Invalid PATH entry')
        if within(Path(entry), roots) and Path(entry).resolve() not in {
                p.resolve() for p in selected}:
            raise ValueError('Other toolchain on PATH: ' + entry)
    for entry in env.get('LD_LIBRARY_PATH', '').split(os.pathsep):
        if entry and within(Path(entry), roots):
            raise ValueError('Managed library override: ' + entry)
