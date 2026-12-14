"""Task assignment and case discovery, independent of a particular group."""
import csv
from collections import Counter
from pathlib import PurePosixPath

from .common import ROOT, fingerprint, load, original_check, sha, source_digest
from .toolchains import live_lock


def encoding_rows(root=ROOT):
    with (root / 'isa/instructions.csv').open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    result = {r['instruction']: r for r in rows}
    if len(rows) != len(result):
        raise ValueError('Duplicate encoding entries')
    return result


def registry(root=ROOT):
    rows = load(root / 'registry/instructions.json')
    table = {r['instruction']: r for r in rows}
    if len(table) != len(rows):
        raise ValueError('Duplicate registry entries')
    return table


def contract_review_digest(entry, *, root=ROOT):
    """Identify the registered semantic scope, excluding the approval itself."""
    all_rows = manifests(root)
    rows = [item for item in all_rows
            if item['instruction'] == entry['instruction']]
    target_rows = [item for item in rows if item['group'] != 'controls']
    control_names = {name for item in target_rows for name in item.get('controls', [])}
    control_rows = [item for item in all_rows
                    if item['group'] == 'controls'
                    and (item['id'] in control_names
                         or item['instruction'] == entry['instruction'])]
    bound_rows = {item['id']: item for item in (*rows, *control_rows)}
    files = [root / name for name in (
        'specs/Ztt-v0.6.pdf', 'isa/instructions.csv',
        'config/profiles/gem5-default.json', 'config/env.sh',
        'docs/official-sha256.txt', 'isa/case_recipe.py', 'isa/main.c',
        'isa/case_checks.h', 'pilot/check.c', 'pilot/ztt_bridge.c')]
    files.extend(root / 'suite' / name for name in (
        'inventory.py', 'generator.py', 'check.py', 'backends.py',
        'probe.py', 'primary_observer.py', 'verification.py', 'executor.py',
        'common.py', 'preflight.py', 'toolchains.py'))
    files.extend(sorted((root / 'suite/reference').glob('*.py')))
    for item in bound_rows.values():
        folder = root / item['path']
        files.extend(folder / name for name in ('case.json', 'design.json', 'golden.json'))
    research = {key: value for key, value in entry['research'].items()
                if key not in ('contract_status', 'review')}
    semantic = dict(entry, research=research)
    config = load(root / 'config/toolchain-lock.json')
    toolchain_contract = {key: config[key] for key in (
        'specification', 'components', 'codegen')}
    toolchain_contract['toolchains'] = {
        name: {key: value for key, value in combination.items()
               if key != 'approved_environment_sha256'}
        for name, combination in config['toolchains'].items()}
    return source_digest({
        'instruction': semantic, 'cases': rows, 'controls': control_rows,
        'toolchain_contract': toolchain_contract,
        'files': {p.relative_to(root).as_posix(): sha(p) for p in files},
    })


def contract_reviewed(entry, *, root=ROOT):
    """Check scope binding, not the authenticity of an independent reviewer."""
    research = entry.get('research', {})
    if research.get('contract_status') != 'VERIFIED':
        return False
    review = research.get('review', {})
    return bool(isinstance(review, dict)
                and isinstance(review.get('reviewer'), str) and review['reviewer'].strip()
                and isinstance(review.get('basis'), str) and review['basis'].strip()
                and review.get('sha256') == contract_review_digest(entry, root=root))


def approximation_limit(case, *, root=ROOT):
    """Return a documented FP32 reference-step bound, or measurement only."""
    approximation = case.get('approximation', {})
    limit = approximation.get('max_ulp')
    if limit is None:
        return None
    if (type(limit) is not int or limit < 0
            or approximation.get('metric') != 'fp32_reference_steps'
            or not isinstance(approximation.get('basis'), str)
            or not approximation['basis'].strip()):
        raise ValueError('Documented FP32 reference-step precision contract missing')
    entry = registry(root)[case['instruction']]
    if not contract_reviewed(entry, root=root):
        raise ValueError('Independent precision contract review missing')
    if not any(item['instruction'] == case['instruction']
               and item.get('reference') == 'f32_measurement'
               and load(root / item['path'] / 'case.json') == case
               for item in manifests(root)):
        raise ValueError('Precision contract is not bound to the registered case')
    return limit


def contract_gaps(items, *, root=ROOT):
    table = registry(root)
    names = {item['instruction'] for item in items}
    return sorted(name for name in names if not contract_reviewed(table[name], root=root))


def check_registry():
    import openpyxl

    original_check()
    table = registry()
    encodings = encoding_rows()
    book = openpyxl.load_workbook(
        ROOT / 'specs/Ztt_v0.6_Instructions_list.xlsx',
        read_only=True, data_only=True)
    try:
        rows = list(book.active.values)[1:]
    finally:
        book.close()
    workbook = {row[1]: (str(row[0]), row[-1]) for row in rows}
    if (len(workbook) != len(rows) or set(workbook) != set(table)
            or set(table) != set(encodings)):
        raise ValueError('Workbook, registry and encoding inventory differ')
    for row in rows:
        name = row[1]
        verify_bitmap(row[7], encodings[name])
    for name, (section, group) in workbook.items():
        r = table[name]
        if (r['section'], r['group']) != (section, group):
            raise ValueError('Assignment mismatch: ' + name)
        if encodings[name]['section'] != section:
            raise ValueError('Encoding section mismatch: ' + name)
        status = r.get('research', {}).get('contract_status')
        if status not in ('REVIEW_REQUIRED', 'VERIFIED'):
            raise ValueError('Invalid instruction contract status: ' + name)
        if status == 'VERIFIED' and not contract_reviewed(r):
            raise ValueError('Independent contract review basis or scope differs: ' + name)
    return Counter(r['group'] for r in table.values())


def verify_bitmap(bitmap, encoding):
    """Compare fixed bits and five-bit operands with the official workbook."""
    position = 32
    mask = word = 0
    fields = {}
    for token in bitmap.splitlines()[-1].split():
        if token in ('0', '1'):
            position -= 1
            mask |= 1 << position
            word |= int(token) << position
        else:
            position -= 5
            fields[token] = position
    csv_fields = {name: int(shift) for name, shift in
                  (field.split('@') for field in encoding['fields'].split())}
    if (position != 0 or mask != int(encoding['mask'], 0)
            or word != int(encoding['value'], 0) or fields != csv_fields):
        raise ValueError('Workbook encoding differs: ' + encoding['instruction'])


def manifests(root=ROOT):
    rows = []
    for path in sorted((root / 'tests').glob('*/manifest.json')):
        group = path.parent.name
        for item in load(path):
            item = dict(item, group=group)
            folder = root / item['path']
            if not folder.resolve().is_relative_to(path.parent.resolve()):
                raise ValueError('Case directory outside its group')
            case_id = PurePosixPath(item['id'])
            if '..' in case_id.parts or case_id.is_absolute():
                raise ValueError('Unsafe case ID')
            if not item['id'].startswith(group + '/'):
                raise ValueError('Case ID must start with its group')
            rows.append(item)
    if len({x['id'] for x in rows}) != len(rows):
        raise ValueError('Duplicate case IDs')
    if len({x['path'] for x in rows}) != len(rows):
        raise ValueError('Duplicate case directories')
    return rows


def selected_groups(args, default=None, *, root=ROOT):
    groups = sorted({r['group'] for r in registry(root).values()})
    if getattr(args, 'all_groups', False):
        return groups
    requested = getattr(args, 'groups', None)
    if requested:
        if not set(requested) <= set(groups):
            raise ValueError('Unknown group')
        return sorted(set(requested))
    if getattr(args, 'instruction', None):
        return [registry(root)[args.instruction]['group']]
    return default if default is not None else sorted(
        {r['group'] for r in manifests(root) if r['group'] != 'controls'})


def verify_baseline(groups, *, root=ROOT, lock=None, snapshot=None):
    """Compare with the reviewed test contract, never regenerate it at runtime."""
    snapshot = fingerprint(groups, root=root) if snapshot is None else snapshot
    original_check(root, snapshot=snapshot)
    lock = live_lock(root) if lock is None else lock
    baseline = lock['acceptance_baseline']
    approved = lock.get('approved_environment_sha256', [])
    if not isinstance(approved, list) or any(
            not isinstance(value, str) or len(value) != 64
            or any(c not in '0123456789abcdef' for c in value)
            for value in approved):
        raise ValueError('Invalid approved environment digest list')

    shared = {name: digest for name, digest in snapshot.items()
              if name in ('registry/instructions.json',
                          'config/profiles/gem5-default.json', 'docs/official-sha256.txt')
              or name.startswith('suite/') and name.endswith('.py')}
    if source_digest(shared) != baseline['shared']:
        raise ValueError('Reviewed specification, profile or execution-code baseline differs')
    for group in ['controls', *sorted(set(groups))]:
        files = {name: digest for name, digest in snapshot.items()
                 if name.startswith(f'tests/{group}/')}
        if source_digest(files) != baseline[group]:
            raise ValueError('Reviewed test baseline differs: ' + group)


def plan(groups, *, root=ROOT, baseline=True, lock=None, selection=None):
    if baseline:
        verify_baseline(groups, root=root, lock=lock)
    rows = manifests(root)
    table = registry(root)
    required = [r for r in table.values() if r['group'] in groups]
    selected = [r for r in rows if r['group'] in groups]
    missing = []
    for entry in required:
        kinds = {r['kind'] for r in selected
                 if r['instruction'] == entry['instruction']}
        for kind in entry['required_case_kinds']:
            if kind not in kinds:
                missing.append(f"{entry['group']}/{entry['instruction']}/{kind}")
        if 'swap' in entry['required_case_kinds']:
            for kind in ('base', 'swap'):
                if not any(r['instruction'] == entry['instruction']
                           and r['kind'] == kind and r.get('ame') in ('paired', 'native')
                           for r in selected):
                    missing.append(f"{entry['group']}/{entry['instruction']}/{kind}/paired")
    if selection:
        instruction = selection.get('instruction')
        case = selection.get('case')
        def selected_obligation(obligation):
            group, name, kind, *_ = obligation.split('/')
            case_id = f"{group}/{table[name]['section']}_{name}/{kind}"
            return ((not instruction or instruction == name)
                    and (not case or case in (case_id, kind))
                    and not (selection.get('directed') and group == 'R4'
                             and kind == 'extra'))
        missing = [value for value in missing if selected_obligation(value)]
        selected = [row for row in selected
                    if (not instruction or row['instruction'] == instruction)
                    and (not case or case in (row['id'], row['kind']))
                    and not (selection.get('directed') and row['group'] == 'R4'
                             and row['kind'] == 'extra')]
    return selected, missing


def run_scope(groups, *, root=ROOT, lock=None, selection=None, snapshot=None):
    lock = live_lock(root) if lock is None else lock
    verify_baseline(groups, root=root, lock=lock, snapshot=snapshot)
    selected, missing = plan(groups, root=root, baseline=False, selection=selection)
    if not selected:
        raise ValueError('No implemented cases selected; inspect plan')
    controls = {name for row in selected for name in row.get('controls', [])}
    registered = {row['id']: row for row in manifests(root) if row['group'] == 'controls'}
    if controls - registered.keys():
        raise ValueError('Unknown shared controls: ' + ', '.join(sorted(controls - registered.keys())))
    if any(registered[name].get('controls') for name in controls):
        raise ValueError('Shared controls must not depend on other controls')
    items = [row for name, row in registered.items() if name in controls] + selected
    record = {'groups': groups, 'missing': missing, 'items': items}
    if selection:
        record['selection'] = selection
    if 'toolchain' in lock:
        record['toolchain'] = lock['toolchain']
    return record
