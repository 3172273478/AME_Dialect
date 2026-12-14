"""Recheck recorded evidence, summarize the selected scope and package it."""
import csv
import hashlib
import json
import os
import zipfile
import re
import shutil
import shlex
import struct
import tempfile
from copy import deepcopy
from pathlib import Path

from .common import (ROOT, dump, fingerprint, load, read, sha,
                     source_digest, record_stage_failure)
from .executor import (audit_identity, current_attempt, evidence_hashes, scope,
                       timestamp, verify_history)
from .backends import (AME_LOWER_FLAGS, FRINT_CAUSE, NATIVE_STAGES, ame_evidence, frint_location,
                       frint_signature,
                       native_evidence, stock_target_lines, cross_required, native_elf,
                       compiler_exit, verify_bound_stage, recorded_native_stages,
                       ruyi_input_path, attribute_route_failure)
from .preflight import (EXECUTION_HELPERS, required_tools, gem5_provenance_verified,
                        conda_json)
from .inventory import contract_reviewed, manifests, plan, registry, run_scope
from .check import case_reference_error
from .toolchains import digest as source_fingerprint_digest, frozen_lock
from .verification import (actual_profile, comparable_profile, direct_evidence,
                           measured_flags_valid, paired_profile, primary_state_missing,
                           primary_state_verified)
from .generator import (r4_contract, ruyi_ir, uses_official_matmul_example,
                        requires_official_matmul_example)


def evidence_files(run, names):
    if not isinstance(names, list) or not names:
        return False
    for name in names:
        if (not isinstance(name, str) or Path(name).is_absolute()
                or '..' in Path(name).parts):
            return False
        path = (run / name).resolve()
        if (not path.is_relative_to(run.resolve()) or not path.is_file()
                or not path.stat().st_size):
            return False
    return True


def source_root(run, *, verify=True):
    if verify:
        identity_path = run / 'source-identity.json'
        if not identity_path.is_file():
            raise ValueError('Use the original project version to verify this historical Run')
        if identity_path.is_symlink() or run.is_symlink():
            raise ValueError('Unsafe Run identity path')
        identity = load(identity_path)
        if identity.get('schema_version') != 3:
            raise ValueError('Use the original project version to verify this historical Run')
        record = scope(run)
        snapshot = fingerprint(record['groups'])
        if identity['sha256'] != source_digest(snapshot):
            raise ValueError('Registered project source differs; use the matching version')
        if load(run / 'source-sha256.json') != snapshot:
            raise ValueError('Registered execution inputs differ')
        if record != run_scope(record['groups'], lock=frozen_lock(run, ROOT),
                               selection=record.get('selection'), snapshot=snapshot):
            raise ValueError('Registered Run scope differs from case inventory')
    return ROOT


def mapping_review(run, item, reviews, ame=None, *, checked=None):
    entry = reviews.get(item['id'], {})
    fields = ('reviewer', 'reason', 'operation_review', 'type_review',
              'operand_review', 'semantic_review')
    if not all(isinstance(entry.get(k), str) and entry[k].strip() for k in fields):
        return 'REVIEW_REQUIRED'
    try:
        source = (run / entry.get('source', '')).resolve()
        expected = (run / 'environment/AME.td').resolve()
        info = load(run / 'environment/versions.json')
        root = source_root(run, verify=False)
        lock = frozen_lock(run, root)
        if entry.get('case_sha256') != sha(root / item['path'] / 'case.json'):
            return 'REVIEW_REQUIRED'
        if (source != expected or not source.is_file()
                or info['repos']['buddy']['commit'] != lock['commits']['buddy']
                or sha(source) != info['mapping_sources']['AME.td']):
            return 'REVIEW_REQUIRED'
        lines = entry.get('source_lines', [])
        definition = read(source).splitlines()
        if not lines or not all(type(n) is int and 1 <= n <= len(definition)
                                for n in lines):
            return 'REVIEW_REQUIRED'
        if not any(definition[n - 1].strip() for n in lines):
            return 'REVIEW_REQUIRED'
        if entry.get('status') == 'NO_EQUIVALENT_FOUND' and item.get('ame') == 'review_required':
            lower = run / 'environment/LegalizeForLLVMExport.cpp'
            if (not lower.is_file() or sha(lower) != info['mapping_sources'].get(lower.name)
                    or not isinstance(entry.get('lowering_review'), str)
                    or not entry['lowering_review'].strip()):
                return 'REVIEW_REQUIRED'
            if not isinstance(entry.get('interface_gap'), str) or not entry['interface_gap'].strip():
                return 'REVIEW_REQUIRED'
            if item.get('mapping_limitation'):
                if entry.get('mapping_limitation') != item['mapping_limitation']:
                    return 'REVIEW_REQUIRED'
                operation = item['instruction'].removeprefix('ame.')
                if not any(operation in definition[n - 1] for n in lines):
                    return 'REVIEW_REQUIRED'
                required_sources = {'highest-m': ('RISCVCallingConv.cpp', 'RISCVRegisterInfo.td'),
                                    'ownership-trap': ('LegalizeForLLVMExport.cpp',),
                                    'unsupported-zero-type': ('Type.cpp',)}[item['kind']]
                excerpts = entry.get('interface_source_lines', {})
                for name in required_sources:
                    path = run / 'environment' / name
                    numbers = excerpts.get(name, [])
                    if (not path.is_file() or sha(path) != info['mapping_sources'].get(name)
                            or not numbers or not all(type(n) is int and 1 <= n <=
                                len(read(path).splitlines()) for n in numbers)):
                        return 'REVIEW_REQUIRED'
            return 'NO_EQUIVALENT_FOUND'
        attempt = current_attempt(run, item)
        if item.get('ame') not in ('stock', 'native'):
            return 'REVIEW_REQUIRED'
        if entry.get('status') == 'EQUIVALENT_FOUND':
            if attempt is None or not ame or ame.get('stage', {}).get('translate') != 0:
                return 'REVIEW_REQUIRED'
            paths = entry.get('case_evidence', {}).get(item['id'], [])
            if not evidence_files(run, paths):
                return 'REVIEW_REQUIRED'
            cited = {(run / name).resolve() for name in paths}
            evidence = attempt / 'ame/evidence'
            if not {(evidence / name).resolve() for name in ('input.mlir', 'buddy.ll')} <= cited:
                return 'REVIEW_REQUIRED'
            if not re.search(r'\bcall\b[^\n]*@llvm\.riscv\.ztt\.'
                             + re.escape(item['instruction']) + r'\.', read(evidence / 'buddy.ll')):
                return 'REVIEW_REQUIRED'
            return 'EQUIVALENT_FOUND'
        if attempt is None or not ame or ame.get('status') not in (
                'COMPILE_FAILED', 'MAPPING_GAP', 'ASSEMBLY_ONLY'):
            return 'REVIEW_REQUIRED'
        if entry.get('status') != ame['status']:
            return 'REVIEW_REQUIRED'
        paths = entry.get('case_evidence', {}).get(item['id'], [])
        if not evidence_files(run, paths):
            return 'REVIEW_REQUIRED'
        cited = {(run / name).resolve() for name in paths}
        stage = ame.get('failed_stage')
        if ame['status'] == 'ASSEMBLY_ONLY':
            required = attempt / 'ame/evidence/stock.s'
            assembly = entry.get('assembly_review', {}).get(item['id'], {})
            if (type(assembly.get('target_present')) is not bool
                    or not isinstance(assembly.get('reason'), str)
                    or not assembly['reason'].strip()):
                return 'REVIEW_REQUIRED'
            target_lines = assembly.get('target_lines', [])
            if (not assembly['target_present'] and
                    (ame.get('stage', {}).get('object') != 0
                     or ame.get('object_target_candidates') != []
                     or (attempt / 'ame/evidence/native.o').resolve() not in cited)):
                return 'REVIEW_REQUIRED'
            count = len(read(required).splitlines())
            candidates = stock_target_lines(required, item['instruction'],
                                            root=source_root(run, verify=False))
            if (not isinstance(target_lines, list)
                    or not all(type(n) is int and 1 <= n <= count for n in target_lines)
                    or (assembly['target_present'] and (not target_lines
                        or not set(target_lines) <= set(candidates)
                        or not isinstance(assembly.get('operand_review'), str)
                        or not assembly['operand_review'].strip()))
                    or (not assembly['target_present'] and (target_lines or candidates))):
                return 'REVIEW_REQUIRED'
        elif stage in NATIVE_STAGES[:6]:
            required = attempt / 'ame' / f'{stage}.log'
            if ame['status'] == 'COMPILE_FAILED':
                # Require a recorded tool invocation and explicit investigation.
                rc = command_exit(required)
                if (not compiler_exit(rc, read(required))
                        or rc != ame.get('stage', {}).get(stage)
                        or not compile_observation(ame)
                        or not all(isinstance(entry.get(k), str) and entry[k].strip()
                                   for k in ('input_review', 'environment_review',
                                             'component_review'))
                        or (attempt / 'ame/evidence/input.mlir').resolve() not in cited):
                    return 'REVIEW_REQUIRED'
                repeated_path = (run / entry.get('reproduction', '')).resolve()
                if (repeated_path == attempt.resolve()
                        or repeated_path.parent != attempt.parent.resolve()
                        or not repeated_path.is_dir()):
                    return 'REVIEW_REQUIRED'
                repeated, errors = recheck(run, item, attempt=repeated_path, checked=checked)
                other = repeated['ame']
                if (item['id'] in ISSUE17_CASES and needs_reproduction(
                        run, item, attempt, {'ame': ame}, [], 'ame', checked=checked)):
                    return 'REVIEW_REQUIRED'
                if (route_errors(errors, 'ame') or other.get('status') != 'COMPILE_FAILED'
                        or compile_observation(other) != compile_observation(ame)
                        or not all((path / 'ame' / f'{name}.log').resolve() in cited
                                   for path in (attempt, repeated_path)
                                   for name, _, _ in compile_observation(ame))):
                    return 'REVIEW_REQUIRED'
        else:
            return 'REVIEW_REQUIRED'
        if required.resolve() not in cited:
            return 'REVIEW_REQUIRED'
        if ame['status'] == 'COMPILE_FAILED':
            return 'COMPILE_FAILED_REVIEWED'
        return ('ASSEMBLY_ONLY_REVIEWED' if ame['status'] == 'ASSEMBLY_ONLY'
                else 'MAPPING_GAP_REVIEWED')
    except (OSError, ValueError, KeyError, TypeError):
        return 'REVIEW_REQUIRED'


def failure_observed(value):
    return bool(((value.get('primary_numeric_observation')
                  or value.get('numeric_assertion_verified') is True
                  or value.get('measurement_anomaly_verified') is True)
                 and value.get('differences'))
                or ((value.get('differences') or value.get('state_differences'))
                    and value.get('observation_complete'))
                or (value.get('state_differences')
                    and value.get('approximation', {}).get('numeric_observation_complete'))
                or value.get('unexpected_target_trap')
                or value.get('missing_expected_trap')
                or value.get('guard_failure')
                or native_abnormal_details(value)
                or value.get('writeback_address', {}).get('status') == 'FAILED'
                or (value.get('baseline_observation')
                    and failure_observed(value['baseline_observation'])))


def failure_candidate(run, attempt, value, route):
    observed = value[route]
    if (not observed.get('controls_ok')
            or not observed.get('profile_identity')
            or execution_path_error(observed)
            or not observed.get('trace_line')
            or not (observed.get('observation_complete')
                    or ((observed.get('measurement_anomaly_verified') is True
                         or observed.get('state_differences'))
                        and observed.get('approximation', {}).get(
                            'numeric_observation_complete') is True))
            or not (observed.get('differences') or observed.get('state_differences'))
            or (observed.get('unsupported_type_observed')
                and observed.get('type_rejection', {}).get('status') != 'VIOLATION')
            or observed.get('unexpected_target_trap')):
        return False
    if route == 'direct':
        nonfinite = bool(observed.get('approximation', {}).get('nonfinite_indices'))
        rejection = observed.get('type_rejection', {}).get('status') == 'VIOLATION'
        if observed.get('input_dataflow', {}).get('status') in ('NOT_OBSERVED', 'FAILED'):
            return False
        boundary = observed.get('boundary', {})
        if (boundary.get('initial_verified') and not boundary.get('missing')
                and observed.get('state_differences') and observed.get('exit') in (0, 1)
                and observed.get('word') == observed.get('expected_word')
                and not observed.get('boundary_readback_mismatch')
                and not boundary.get('observer_differences')
                and (not observed.get('unsupported_type_observed') or rejection)):
            return True
        approximation = observed.get('approximation', {})
        if approximation.get('exceeded_indices') and not nonfinite and not rejection:
            if not approximation.get('limit_documented'):
                return False
        if observed.get('measurement_anomaly_verified'):
            return bool(boundary.get('initial_verified') and not boundary.get('missing')
                        and not boundary.get('observer_differences')
                        and not observed.get('boundary_readback_mismatch')
                        and observed.get('probe_path_verified')
                        and observed.get('word') == observed.get('expected_word')
                        and observed.get('exit') in (0, 1))
        if (not (observed.get('differences') or nonfinite or rejection)
                or not observed.get('word')
                or observed.get('word') != observed.get('expected_word')
                or observed.get('exit') not in ((0, 1, 2) if rejection else (0, 1) if nonfinite else (1,))):
            return False
        path = attempt / observed['artifact']
        log = read(path / 'run.log')
        expected = load(attempt / 'input/case.json')['expect']
        assertions = []
        for diff in observed.get('raw_differences' if rejection else 'differences', []):
            if 'index' not in diff:
                continue
            name = diff['name']
            if isinstance(expected[name], list):
                name += f'[{diff["index"]}]'
                want, got = (f'0x{diff[key]:08x}' for key in ('expected', 'actual'))
            else:
                want, got = (hex(diff[key]) for key in ('expected', 'actual'))
            assertions.append(f'FAIL {name} expected={want} actual={got}')
        assertion = (any(line in log.splitlines() for line in assertions)
                     if observed['exit'] == 1 else nonfinite and 'PASS case' in log.splitlines())
        return 'gem5 exit: semi:ADP_Stopped_ApplicationExit' in log and assertion
    if observed.get('route') == 'OFFICIAL_BRIDGE':
        log = read(attempt / 'ame/evidence/run.log')
        return (observed.get('dataflow_verified') and observed.get('stage', {}).get('simulate') == 1
                and bool(re.search(r'^FAIL C\[', log, re.M))
                and 'gem5_exit=1' in log.splitlines() and 'case_exit=1' in log.splitlines())
    if not native_primary_bound(observed, allow_semantic_pending=True,
                                allow_measurement_partial=True):
        return False
    signature = native_failure_observation(observed)
    return bool(signature and signature[0] in ('STATE_FAILURE', 'FUNCTIONAL_FAILURE'))


def _address_offsets(address):
    """Compare observed addresses by role and relative error, not allocation."""
    expected = address.get('expected')
    actual = address.get('actual')
    if isinstance(expected, dict) and isinstance(actual, dict):
        return tuple((role, actual[role] - want if actual.get(role) is not None
                      else None) for role, want in sorted(expected.items()))
    if expected is None:
        return (expected, actual, address.get('transaction_address'))
    transaction = address.get('transaction_address')
    return (actual - expected if actual is not None else None,
            transaction - expected if transaction is not None else None)


def native_abnormal_details(execution):
    found = []
    scalar = execution.get('scalar_operand', {})
    if scalar.get('actual') is not None and scalar.get('actual') != scalar.get('expected'):
        found.append(('SCALAR_OPERAND_MISMATCH', scalar['expected'], scalar['actual']))
    for key, category in (('operand_mismatch', 'OPERAND_MISMATCH'),
                          ('readback_mismatch', 'READBACK_MISMATCH'),
                          ('kernel_boundary_mismatch', 'BOUNDARY_STATE_MISMATCH')):
        if execution.get(key):
            found.append((category, execution[key]))
    inputs = execution.get('input_dataflow', {})
    if (inputs.get('status') == 'FAILED'
            and inputs.get('scope') == 'primary target operand writes in Exec trace'):
        for role, entry in sorted(inputs.get('descriptor_operands', {}).items()):
            actual = entry.get('actual')
            if actual is not None and actual != entry.get('expected'):
                found.append(('DESCRIPTOR_OPERAND_MISMATCH', role,
                              entry['expected'], actual))
        for role, entry in sorted(inputs.get('load_transactions', {}).items()):
            if entry.get('status') == 'FAILED':
                address = dict(entry, actual=entry.get('pointer', {}).get('actual'))
                found.append(('LOAD_TRANSACTION_MISMATCH', role,
                              _address_offsets(address)))
        if inputs.get('path_failure'):
            path = inputs['path_failure']
            found.append(('PRIMARY_PATH_MISMATCH', path['reason'], path['mnemonic']))
        if inputs.get('mismatches') and not execution.get('operand_mismatch'):
            found.append(('OPERAND_MISMATCH', inputs['mismatches']))
    return found


def native_failure_observation(execution):
    """Classify rechecked Native evidence identically for either code generator."""
    if (not execution.get('profile_identity')
            or execution.get('framework_error')
            or (execution.get('unsupported_type_observed')
                and execution.get('type_rejection', {}).get('status') != 'VIOLATION')):
        return None
    word = execution.get('word')
    if execution.get('unexpected_target_trap'):
        if not execution.get('trap_preconditions_verified'):
            return None
        return ('TARGET_TRAP', word, execution['unexpected_target_trap']['cause']) if word else None
    if not execution.get('trace_line'):
        return None
    if native_writeback_bound(execution):
        if execution['native_state_scope']['writeback_failure_kind'] == 'WRITEBACK_FAILURE':
            return ('WRITEBACK_FAILURE', word,
                    _address_offsets(execution['writeback_address']))
        return ('GUARD_FAILURE', word)
    if (execution.get('writeback_address', {}).get('status') == 'FAILED'
            or execution.get('guard_failure')):
        return None
    if execution.get('observation_contract') == 'special_boundary':
        boundary = execution.get('boundary', {})
        if (not boundary.get('initial_verified') or boundary.get('missing')
                or not execution.get('dataflow_verified') or execution.get('readback_mismatch')
                or execution.get('boundary_readback_mismatch') or execution.get('framework_error')):
            return None
        if execution.get('state_differences') and execution.get('stage', {}).get('simulate') in (0, 1, 2):
            return ('STATE_FAILURE', word, execution['state_differences'],
                    execution.get('differences') if (
                        execution.get('numeric_assertion_verified')
                        or execution.get('measurement_anomaly_verified')) else None)
        if execution.get('measurement_anomaly_verified'):
            return ('FUNCTIONAL_FAILURE', word, execution.get('differences'))
    details = native_abnormal_details(execution)
    if details:
        return None
    rejection = execution.get('type_rejection', {}).get('status') == 'VIOLATION'
    if not (execution.get('observation_complete') and (execution.get('dataflow_verified')
            or (rejection and execution.get('rejection_input_dataflow_verified')))):
        return None
    state = execution.get('native_state_scope', {})
    if (execution.get('state_differences')
            and state.get('scope') == 'primary_probe'
            and state.get('observation_scope') == 'primary_probe'
            and state.get('target_state_preservation') == 'FAILED'
            and (execution.get('stage', {}).get('simulate') in (0, 1)
                 or (execution.get('stage', {}).get('simulate') == 2
                     and execution.get('type_rejection', {}).get('status') == 'VIOLATION'))):
        return ('STATE_FAILURE', word, execution['state_differences'],
                execution.get('differences') if (
                    execution.get('numeric_assertion_verified')
                    or execution.get('measurement_anomaly_verified')) else None)
    if (execution.get('stage', {}).get('simulate') == 1 and execution.get('differences')
            and execution.get('numeric_assertion_verified') is True):
        return ('FUNCTIONAL_FAILURE', word, execution['differences'])
    return None


def abnormal_observation(value, route):
    if (not value.get('controls_ok')
            or not value.get('profile_identity')):
        return None
    if route == 'direct':
        if value.get('operand_mismatch') or value.get('readback_mismatch'):
            return None
        if (value.get('probe_path_verified') and not execution_path_error(value)
                and value.get('word')
                and value.get('word') == value.get('expected_word')
                and value.get('unexpected_target_trap') and value.get('trap_preconditions_verified')
                and value.get('pc')
                and value['unexpected_target_trap'].get('pc') == value['pc']):
            return ('TARGET_TRAP', value['word'], value['unexpected_target_trap']['cause'])
        missing = value.get('missing_expected_trap')
        if (missing and value.get('probe_path_verified') is True
                and not execution_path_error(value)
                and value.get('word') and value.get('word') == value.get('expected_word')
                and value.get('pc') and missing.get('pc') == value['pc']
                and value.get('trap_preconditions_verified') is True
                and value.get('boundary', {}).get('initial_verified') is True
                and value.get('trace_line') and 'FAULTING' not in value['trace_line']
                and value.get('exit') == 1 and not value.get('observed_trap')):
            return ('MISSING_EXPECTED_TRAP', value['word'], missing['cause'])
        if (value.get('writeback_address', {}).get('status') == 'FAILED'
                and value.get('probe_path_verified') and value.get('target_executions') == 1
                and value.get('trace_line') and value.get('word') == value.get('expected_word')
                and value.get('input_dataflow', {}).get('status') == 'VERIFIED'
                and value.get('boundary', {}).get('initial_verified')):
            address = value['writeback_address']
            return ('WRITEBACK_FAILURE', value['word'], _address_offsets(address))
        return None
    signature = native_failure_observation(value)
    if signature and signature[0] == 'TARGET_TRAP' and native_trap_bound(value):
        return signature
    if (signature and signature[0] in ('WRITEBACK_FAILURE', 'GUARD_FAILURE')
            and native_writeback_bound(value)):
        return signature
    return None


def direct_trap_cause_observed(value):
    trap = value.get('expected_target_trap')
    return bool(
        value.get('status') == 'TRAP_OBSERVED' and trap
        and value.get('controls_ok') and value.get('profile_identity')
        and value.get('trap_preconditions_verified') is True
        and value.get('boundary', {}).get('initial_verified') is True
        and value.get('probe_path_verified') is True
        and not execution_path_error(value)
        and value.get('word') and value['word'] == value.get('expected_word')
        and trap == value.get('observed_trap')
        and value.get('pc') == trap.get('pc') and value.get('exit') == 0)


def failure_flag_mask(value):
    state = value.get('native_state_scope', {})
    boundary = value.get('boundary', {})
    pending = set(state.get('pending_primary_contract', []))
    pending.update(boundary.get('pending_state', []))
    mask = (0x10 if 'amefflags.NV' in pending else 0)
    mask |= (0x01 if 'amefflags.NX' in pending else 0)
    before = state.get('raw_state_before', boundary.get('before', {}))
    return mask & ~before.get('amefflags', 0)


def normalized_failure_differences(differences, mask):
    if not isinstance(differences, list):
        return differences
    retained = []
    for original in differences:
        difference = dict(original)
        if (mask and difference.get('name') == 'amefflags'
                and type(difference.get('expected')) is int
                and type(difference.get('actual')) is int):
            difference['expected'] &= ~mask
            difference['actual'] &= ~mask
            if difference['expected'] == difference['actual']:
                continue
        retained.append(difference)
    # Differences are a multiset of observed assertions, not a traversal order.
    # Keep duplicates and absent values; neither may be silently discarded.
    return sorted(retained, key=lambda entry: json.dumps(
        entry, sort_keys=True, separators=(',', ':')))


def failure_signature(value):
    """Compare established differences without changing the recorded evidence."""
    mask = failure_flag_mask(value)

    observed = native_failure_observation(value)
    route = 'direct' if value.get('route') == 'DIRECT_ISA' else 'ame'
    if (value.get('unexpected_target_trap') or value.get('missing_expected_trap')
            or value.get('writeback_address', {}).get('status') == 'FAILED'
            or value.get('guard_failure')):
        # Absolute addresses are validated by the route-specific binding first.
        # The established abnormal assertion already uses logical offsets/word.
        return abnormal_observation(value, route)
    if observed and observed[0] == 'STATE_FAILURE':
        state_diff, numeric_diff = (normalized_failure_differences(diff, mask)
                                    for diff in observed[2:4])
        if not state_diff and not numeric_diff:
            return None
        return (*observed[:2], state_diff, numeric_diff, mask)

    numeric_diff = normalized_failure_differences(value.get('differences'), mask)
    state_diff = normalized_failure_differences(value.get('state_differences'), mask)
    if observed and observed[0] == 'FUNCTIONAL_FAILURE' and not numeric_diff:
        return None
    abnormal = native_abnormal_details(value)
    if not (numeric_diff or state_diff or abnormal):
        return None
    kind = observed[0] if observed else 'functional'
    return (kind, value.get('word'), numeric_diff, state_diff,
            abnormal, value.get('type_rejection'), mask)


def same_failure(first, second):
    if (not first.get('profile_identity')
            or first['profile_identity'] != second.get('profile_identity')
            or first.get('route') != second.get('route')):
        return False
    left, right = map(failure_signature, (first, second))
    return left is not None and left == right


def failure_evidence(run, attempt, value, route, item):
    native = route != 'direct'
    common = attempt / 'ame/evidence'
    artifacts = (attempt / value['direct']['artifact'] if not native else
                 common if route == 'ame' else attempt / 'ame/ruyi-execution/evidence')
    execution = value['ame'].get('ruyi_execution', {}) if route == 'ruyi' else value[route]
    paths = [artifacts / 'run.log', artifacts / 'target.log',
             artifacts / 'm5out/exec.log', artifacts / 'm5out/config.json',
             attempt / 'input/case.json',
             attempt / 'input/golden.json',
             artifacts / ('program.elf' if native else 'probe.elf')]
    if native:
        ir = (ruyi_input_path(item, attempt / 'ame') if route == 'ruyi'
              else common / 'buddy.ll')
        paths.extend([ir,
                      common / ('ruyi.o' if route == 'ruyi' else 'native.o'),
                      attempt / 'ame' / ('ruyi-object.log' if route == 'ruyi' else 'object.log'),
                      artifacts.parent / 'simulate.log'])
        if r4_contract(item) == 'special':
            paths.extend([common / 'probe.S', common / 'probe.o',
                          attempt / 'ame/runtime-probe.log'])
    if native and native_writeback_bound(execution):
        observer = artifacts.parent / 'primary-observation'
        paths.extend(observer / name for name in (
            'request.json', 'result.json', 'gdb.log', 'gdb.artifacts.json',
            'inferior.log', 'target.json', 'm5out/exec.log', 'm5out/config.json'))
        paths.extend(sorted(file for file in observer.iterdir()
                            if file.is_file() and file.suffix in ('.json', '.bin')
                            and file.name not in (
                                'request.json', 'result.json', 'target.json',
                                'gdb.artifacts.json')))
    if (native and r4_contract(item) != 'special'
            and execution.get('state_differences')
            and not primary_state_verified(execution.get('native_state_scope', {}),
                                           require_preserved=False)):
        observation = artifacts.parent / 'observation'
        paths.extend(observation / name for name in (
            'observe.S', 'assemble.log', 'checker.log', 'build.log', 'simulate.log',
            'evidence/program.elf', 'evidence/target.log', 'evidence/run.log',
            'evidence/m5out/exec.log', 'evidence/m5out/config.json'))
    if value.get('scalar_attempt'):
        scalar = run / value['scalar_attempt']
        if route == 'direct':
            paths.extend(scalar.glob('artifacts/scalar.*/run.log'))
        else:
            paths.append(scalar / 'native-scalar-run.log')
    for bound in value.get('controls', {}).values():
        if not bound.get('attempt'):
            continue
        control = run / bound['attempt']
        paths.append(control / load(control / 'result.json')['direct']['artifact'] / 'run.log')
    return [str(path.relative_to(run)) for path in paths]


def route_errors(errors, route, *, compilation=False):
    """Select route evidence errors, optionally restricted to compilation."""
    affected = {
        'direct': {'direct'},
        'stored direct verdict differs from evidence': {'direct'},
        'Buddy': {'ame'},
        'Buddy observation': {'ame'},
        'stored AME verdict differs from evidence': {'ame'},
        'Ruyi': {'ruyi'},
        'Ruyi observation': {'ruyi'},
        'AME': {'ame', 'ruyi'},
    }
    selected = []
    for error in errors:
        _, _, detail = error.partition(': ')
        tag, _, message = detail.partition(': ')
        if route not in affected.get(tag, {'direct', 'ame', 'ruyi'}):
            continue
        if compilation and (tag.endswith(' observation') or
                tag == 'stored AME verdict differs from evidence' or
                message.startswith(('primary observation:',
                                    'simulate:', 'simulate.log:',
                                    'actual simulator profile:',
                                    'Execution log differs from command output',
                                    'independent execution evidence differs')) or
                (tag == 'Buddy' and message.startswith('stored ') and
                 not message.startswith(('stored linked_leaf ',)))):
            continue
        selected.append(error)
    return selected


def prior_attempts(attempt):
    number = int(attempt.name.split('-')[-1])
    return sorted((p for p in attempt.parent.glob('attempt-*')
                   if p.is_dir() and int(p.name.split('-')[-1]) < number),
                  key=lambda p: int(p.name.split('-')[-1]))


ISSUE17_CASES = {
    'R4/6.44_mldexpacc.ew.x/extreme-exponent-qnan',
    'R4/6.44_mldexpacc.ew.x/scale-infinite-addend',
}


def required_attempts(item):
    return 3 if item['id'] in ISSUE17_CASES else 2


def scoped_native_success(value):
    # Preserve contradictory historical observations without granting a pass.
    return (value.get('native_state_scope', {}).get('registered_assertions_passed') is True
            and value.get('controls_ok') and value.get('profile_identity')
            and value.get('paired_profile_equal') is True
            and not value.get('framework_error'))


def needs_reproduction(run, item, attempt, value, errors, route, *, checked=None):
    special = item['id'] in ISSUE17_CASES

    def primary_candidate(execution):
        if (execution.get('primary_numeric_observation') is True
                and execution.get('compilation_verified') is True
                and execution.get('profile_identity')
                and execution.get('word') and execution.get('trace_line')
                and execution.get('stage', {}).get('simulate') == 1
                and execution.get('differences')):
            mask = failure_flag_mask(execution)
            differences = normalized_failure_differences(execution['differences'], mask)
            if differences:
                return ('PRIMARY_NUMERIC_CANDIDATE', execution['word'],
                        differences, mask, execution['profile_identity'])
        return None

    def candidates(path, record):
        if route == 'ruyi':
            ame = record['ame']
            found = ruyi_compile_observations(ame)
            observation = ruyi_observation(ame, include_compile=False)
            if special and observation and observation[0] == 'PASS_NATIVE':
                cross = ame.get('ruyi_execution', {})
                if (cross.get('paired_profile_equal') is True and native_pass_verified(cross)
                        and ame.get('ruyi_codegen', {}).get('status') == 'OBJECT_OK'
                        and ame.get('ruyi_assembly', {}).get('status') == 'ASSEMBLY_OK'):
                    found.append(observation)
            if (observation and observation[0] not in (
                    'PASS_NATIVE', 'SCOPED_ASSERTIONS_PASSED', 'TYPE_REJECTION_PRESERVED')
                    and observation not in found
                    and (not special or observation[0] in ('COMPILE_FAILED', 'TARGET_MISSING')
                         or ame.get('ruyi_execution', {}).get('paired_profile_equal') is True)):
                found.append(observation)
            primary = primary_candidate(ame.get('ruyi_execution', {}))
            if primary:
                found.append(primary)
            return found
        result = record[route]
        found = []
        if (special and result.get('controls_ok') and result.get('profile_identity')
                and ((route == 'direct' and result.get('status') == 'PASS'
                      and direct_dataflow_verified(item, result))
                     or (route == 'ame' and result.get('status') == 'PASS_NATIVE'
                         and result.get('paired_profile_equal') is True
                         and native_pass_verified(result)))):
            found.append(('pass', result['profile_identity']))
        if route == 'ame':
            primary = primary_candidate(result)
            if primary:
                found.append(primary)
            signature = compile_observation(result)
            if signature:
                found.append(('compile', signature))
            if (result.get('controls_ok')
                    and (not special or result.get('paired_profile_equal') is True)):
                signature = (failure_signature(result)
                             if native_failure_observation(result) else None)
                if signature:
                    found.append((*signature, result['profile_identity']))
        else:
            signature = abnormal_observation(result, route)
            if signature:
                found.append((*signature, result['profile_identity']))
        if (failure_candidate(run, path, record, route) and not found
                and (not special or route != 'ame'
                     or result.get('paired_profile_equal') is True)):
            signature = failure_signature(result)
            if signature:
                found.append((*signature, result['profile_identity']))
        return found

    if route_errors(errors, route):
        return False
    pending = [(signature, 1) for signature in candidates(attempt, value)]
    required = required_attempts(item)
    for old in prior_attempts(attempt):
        if not pending:
            break
        earlier, issues = recheck(run, item, attempt=old, checked=checked)
        if not route_errors(issues, route):
            previous = candidates(old, earlier)
            pending = [(signature, count + (signature in previous))
                       for signature, count in pending]
            pending = [(signature, count) for signature, count in pending
                       if count < required]
    return bool(pending)


def normalized_diagnostic(value):
    return re.sub(r"(?<=/)attempt-[0-9]+(?=/)", "attempt-NNN", value or "")


def compile_observation(value):
    if value.get('status') != 'COMPILE_FAILED':
        return ()
    stages = value.get('stage', {})
    errors = value.get('stage_errors', {})
    return tuple((stage, stages[stage], normalized_diagnostic(errors[stage]))
                 for stage in NATIVE_STAGES[:6]
                 if stage in errors and (stages.get(stage) in (-6, -11) or
                     (stages.get(stage) or 0) > 0
                     and stages[stage] not in (124, 125, 126, 127, 130, 137, 143)))

def issue17_review(item, observed, *, case=None, gem5_commit=None):
    """Match the recorded issue only after the caller verifies a repeated failure."""
    if (item['instruction'] != 'mldexpacc.ew.x'
            or case is None
            or gem5_commit != '6677b2c8f6e76363050427009d47c5481f9e53bf'):
        return {}
    signatures = {
        'R4/6.44_mldexpacc.ew.x/extreme-exponent-qnan':
            (2147483648, 0x7fc00000, 0, 0x7fc00000, 0x7f800000, 0),
        'R4/6.44_mldexpacc.ew.x/scale-infinite-addend':
            (20000, 0x3f800000, 0xff800000, 0xff800000, 0x7fc00000, 0x10),
    }
    if item['id'] not in signatures:
        return {}
    scalar, source, seed, want, got, flags = signatures[item['id']]
    source, seed, want, got = ([word] + [0] * 15
                               for word in (source, seed, want, got))
    if (case.get('instruction') != item['instruction']
            or case.get('fields') != {'md': 2, 'rs1': 10, 'ms2': 0}
            or case.get('types') != {'m0': 'f32', 'm2': 'f32'}
            or case.get('tiles') != {'m0': source, 'm2': seed}
            or case.get('registers') != {'a0': scalar}
            or case.get('csrs', {}).get('amefflags') != 0
            or case.get('expect', {}).get('m2') != want
            or case['expect'].get('amefflags') != 0
            or not observed.get('observation_complete')
            or observed.get('guard_failure') or observed.get('unexpected_target_trap')
            or observed.get('unsupported_type_observed')
            or observed.get('boundary_readback_mismatch')
            or native_abnormal_details(observed)):
        return {}

    def word32(value):
        if type(value) is not int or not -(1 << 31) <= value < 1 << 32:
            raise ValueError('Not a 32-bit storage value')
        return value & 0xffffffff

    def words32(values):
        if not isinstance(values, list) or len(values) != 16:
            raise ValueError('Not a single 32-bit square')
        return [word32(value) for value in values]

    try:
        route = observed.get('route')
        native = route in ('BUDDY_NATIVE', 'RUYI_NATIVE')
        if native:
            # The unnamed checker output is D only when the real operand and
            # writeback dataflow and independent boundary observation agree.
            fields = observed['operands']
            md, ms = 'm' + str(fields['md']), 'm' + str(fields['ms2'])
            state = observed['native_state_scope']
            before, after = state['state_before'], state['state_after']
            if state.get('primary_physical_state_verified'):
                if not native_primary_bound(observed):
                    return {}
                if (before['integer'][fields['rs1']] != scalar
                        or after['integer'][fields['rs1']] != scalar):
                    return {}
            elif (not state.get('registered_slots_trace_bound')
                  or before['scalar'] != scalar or after['scalar'] != scalar):
                return {}
            if (not observed.get('dataflow_verified')
                    or not observed.get('matrix_dataflow_verified')
                    or not observed.get('numeric_assertion_verified')
                    or observed['writeback_address']['status'] != 'VERIFIED'
                    or not state.get('initial_verified') or not state.get('cleanup_verified')
                    or state.get('output_guard') != 'VERIFIED'
                    or words32(observed['expected']) != want
                    or words32(observed['actual']) != got
                    or words32(before[md]) != seed or words32(after[md]) != got
                    or words32(before[ms]) != source or words32(after[ms]) != source
                    or any(values[key + '_type'] != 0x20300120
                           for values in (before, after) for key in (md, ms))
                    or state.get('amefflags') != [0, flags]
                    or before['amefflags'] != 0 or after['amefflags'] != flags):
                return {}
        elif route == 'DIRECT_ISA':
            if (observed.get('target_dataflow') != 'VERIFIED'
                    or observed.get('word') != observed.get('expected_word')
                    or not observed.get('controls_ok')
                    or words32(observed['actual']['m2']) != got
                    or observed['actual'].get('amefflags') != [flags]):
                return {}
        else:
            return {}

        expected = {('m2', 0, want[0], got[0])}
        if flags:
            expected.add(('amefflags', 0, 0, flags))
        signature = set()
        collections = [observed.get('differences', []),
                       observed.get('state_differences', [])]
        if native:
            collections.append(state.get('state_differences', []))
        for differences in collections:
            for diff in differences:
                name = diff.get('name')
                if native:
                    if name is None and not isinstance(diff['expected'], list):
                        name = 'm2'
                    elif name == md and isinstance(diff['expected'], list):
                        name = 'm2'
                    elif name != 'amefflags':
                        return {}
                if name == 'm2':
                    if isinstance(diff['expected'], list):
                        old, new = words32(diff['expected']), words32(diff['actual'])
                        if old != want or new != got:
                            return {}
                        signature.update((name, i, a, b) for i, (a, b) in
                                         enumerate(zip(old, new)) if a != b)
                    else:
                        index = diff.get('index')
                        if type(index) is not int or not 0 <= index < 16:
                            return {}
                        signature.add((name, index, word32(diff['expected']),
                                       word32(diff['actual'])))
                elif name == 'amefflags':
                    if (diff.get('index', 0) != 0
                            or type(diff['expected']) is not int
                            or type(diff['actual']) is not int):
                        return {}
                    signature.add((name, 0, diff['expected'], diff['actual']))
                else:
                    return {}
        if signature != expected:
            return {}
    except (KeyError, TypeError, ValueError):
        return {}
    return {'novelty': 'KNOWN_RECORDED_ISSUE_17',
            'related_issue': 'https://github.com/OpenXiangShan/AME_gem5/issues/17'}


def repeated_issue17_review(run, item, failures):
    """Consume only the observations accepted by the existing failure verifier."""
    if (item['id'] not in ISSUE17_CASES
            or len({path for path, _ in failures}) < required_attempts(item)):
        return {}
    try:
        commit = load(run / 'environment/versions.json')['repos']['gem5']['commit']
        if commit != frozen_lock(run, source_root(run, verify=False))['commits']['gem5']:
            return {}
        reviews = [issue17_review(item, observed, case=load(path / 'input/case.json'),
                                  gem5_commit=commit)
                   for path, observed in failures]
        return reviews[0] if all(reviews) and all(r == reviews[0] for r in reviews) else {}
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def automatic_verdict(run, item, attempt, value, errors, route, *, checked=None):
    """Use every valid observation of the frozen case, not just the last pair."""
    if attempt is None:
        return '', {}
    pass_status = ('PASS' if route == 'direct' else
                   'PASS_NATIVE' if item.get('ame') == 'native' else 'PASS_BRIDGE_ONLY')
    required = required_attempts(item)
    special = item['id'] in ISSUE17_CASES
    failures, passes, incomplete, rejections = [], [], [], []
    scoped_passes = []
    abnormal = []
    profiles = set()
    compiler_failures, compiler_successes = [], []
    for old in [*prior_attempts(attempt), attempt]:
        observed, issues = ((value, errors) if old == attempt else
                            recheck(run, item, attempt=old, checked=checked))
        current = observed[route]
        if not route_errors(issues, route):
            if current.get('profile_identity') and current.get('controls_ok'):
                profiles.add(current['profile_identity'])
            if route == 'ame':
                signature = compile_observation(current)
                if signature:
                    compiler_failures.append((old, signature))
                elif current.get('stage'):
                    compiler_successes.append((old, current['stage']))
            if (failure_candidate(run, old, observed, route)
                    and (route != 'ame' or item.get('ame') != 'native'
                         or current.get('paired_profile_equal') is True)):
                failures.append((old, observed))
                continue
            signature = abnormal_observation(current, route)
            if signature and (not special or route != 'ame'
                              or current.get('paired_profile_equal') is True):
                abnormal.append((old, (*signature, current['profile_identity'])))
                continue
            if route == 'ame' and failure_observed(current):
                incomplete.append(old)
                continue
            if (current['status'] == pass_status and current.get('profile_identity')
                    and (not special or (current.get('controls_ok') and
                         (direct_dataflow_verified(item, current) if route == 'direct' else
                          current.get('paired_profile_equal') is True
                          and native_pass_verified(current))))):
                passes.append(old)
                continue
            if ((route == 'ame' and scoped_native_success(current))
                    or (route == 'direct' and direct_trap_cause_observed(current))):
                scoped_passes.append(old)
                continue
            if (current.get('controls_ok') and current.get('profile_identity')
                    and current.get('type_rejection', {}).get('status') == 'PRESERVED'):
                rejections.append(old)
                continue
        # Previously recorded differences with missing evidence must not vanish.
        if (old / 'result.json').is_file():
            try:
                prior = load(old / 'result.json').get(route, {})
            except (OSError, ValueError, AttributeError):
                incomplete.append(old)
                continue
            if (failure_observed(prior) or prior.get('type_rejection', {}).get('status') == 'PRESERVED'
                    or (route == 'direct' and prior.get('status') == 'TRAP_OBSERVED')
                    or (route == 'ame' and compile_observation(prior)
                                            and route_errors(issues, route))):
                incomplete.append(old)
    if len(profiles) > 1:
        return 'OBLIGATION_FAILED', {
            'status': 'UNSTABLE', 'origin': 'automatic',
            'attempt': str(attempt.relative_to(run)),
            'root_cause': 'Historical simulator profiles differ.'}
    if rejections and (passes or scoped_passes or failures or abnormal):
        return 'OBLIGATION_FAILED', {
            'status': 'UNSTABLE', 'origin': 'automatic',
            'attempt': str(attempt.relative_to(run)),
            'root_cause': 'Accepted execution and type rejection observations conflict.',
            'rejection_attempts': [str(path.relative_to(run)) for path in rejections],
            'pass_attempts': [str(path.relative_to(run)) for path in passes]}
    if compiler_failures:
        signatures = {signature for _, signature in compiler_failures}
        conflicting = [old for old, stages in compiler_successes
                       if any(stages.get(stage) == 0 for signature in signatures
                              for stage, _, _ in signature)]
        if len(signatures) > 1 or conflicting or incomplete:
            entry = {'status': 'UNSTABLE', 'origin': 'automatic',
                     'attempt': str(attempt.relative_to(run)),
                     'failure_attempts': [str(p.relative_to(run)) for p, _ in compiler_failures],
                     'pass_attempts': [str(p.relative_to(run)) for p in conflicting],
                     'incomplete_attempts': [str(p.relative_to(run)) for p in incomplete],
                     'root_cause': 'Compiler stage observations conflict or lack evidence.'}
            return 'OBLIGATION_FAILED', entry
    if abnormal:
        if (len(abnormal) >= required and abnormal[-1][0] == attempt
                and all(signature == abnormal[0][1] for _, signature in abnormal)
                and not (passes or scoped_passes or failures or incomplete or compiler_failures)):
            # Stable abnormal execution can be investigated by the existing manual review.
            return '', {}
        return 'OBLIGATION_FAILED', {
            'status': 'UNSTABLE', 'origin': 'automatic',
            'attempt': str(attempt.relative_to(run)),
            'failure_attempts': [str(p.relative_to(run)) for p, _ in abnormal],
            'pass_attempts': [str(p.relative_to(run)) for p in passes],
            'scoped_pass_attempts': [str(p.relative_to(run)) for p in scoped_passes],
            'incomplete_attempts': [str(p.relative_to(run)) for p in incomplete],
            'root_cause': 'Abnormal execution not consistently reproduced.'}
    if not failures and not incomplete:
        if (special and value[route].get('status') == pass_status
                and (len(passes) < required or attempt not in passes)):
            return 'OBLIGATION_FAILED', {
                'status': 'UNSTABLE', 'origin': 'automatic',
                'attempt': str(attempt.relative_to(run)),
                'pass_attempts': [str(path.relative_to(run)) for path in passes],
                'root_cause': 'Three valid independent pass attempts are required.'}
        return '', {}
    if (not special and len(failures) == 1 and failures[0][0] == attempt
            and not passes and not scoped_passes and not incomplete):
        return '', {}
    evidence_attempts = [str(p.relative_to(run)) for p, _ in failures]
    entry = {'status': 'UNSTABLE', 'origin': 'automatic',
             'attempt': str(attempt.relative_to(run)),
             'failure_attempts': evidence_attempts,
             'pass_attempts': [str(p.relative_to(run)) for p in passes],
             'incomplete_attempts': [str(p.relative_to(run)) for p in incomplete],
             'root_cause': 'Attempts do not establish the same functional failure.'}
    if failures:
        entry['reproduction'] = str(failures[0][0].relative_to(run))
    if (passes or scoped_passes or incomplete or len(failures) < required
            or failures[-1][0] != attempt
            or any(not same_failure(value[route], v[route]) for _, v in failures)):
        return 'OBLIGATION_FAILED', entry
    # A failing helper is never an accepted control, even if its own failure is reproducible.
    if item['group'] == 'controls':
        return 'OBLIGATION_FAILED', entry
    try:
        evidence = [name for old, observed in failures
                    for name in failure_evidence(run, old, observed, route, item)]
        if not evidence_files(run, evidence):
            return 'OBLIGATION_FAILED', entry
        entry.update(status='CONFIRMED', evidence=list(dict.fromkeys(evidence)),
                     root_cause='Functional mismatch reproduced; implementation cause not established.',
                     novelty='REVIEW_REQUIRED',
                     excluded_helpers='Bound controls and execution observations rechecked in all failure attempts.')
        entry.update(repeated_issue17_review(
            run, item, [(path, record[route]) for path, record in failures]))
        candidates = attempt / 'gem5-source-candidates.log'
        if candidates.is_file() and candidates.stat().st_size:
            entry['evidence'].append(str(candidates.relative_to(run)))
        if route == 'direct' and candidates.is_file():
            lock = frozen_lock(run, source_root(run, verify=False))
            if load(run / 'environment/versions.json')['repos']['gem5']['commit'] == lock['commits']['gem5']:
                location = frint_location(item, load(attempt / 'input/case.json'),
                                          value[route], lock, candidates)
                if location and all(frint_signature(
                        item, load(old / 'input/case.json'), observed[route], lock)
                        for old, observed in failures):
                    entry.update(status='LOCALIZED', source_location=location,
                                 root_cause=FRINT_CAUSE, novelty='KNOWN_RECORDED_FRINT_NX')
                    return 'FAIL_LOCALIZED', entry
        return 'FAIL_CONFIRMED', entry
    except (OSError, ValueError, KeyError, TypeError):
        entry.update(status='UNSTABLE', root_cause='Failure evidence is incomplete.')
        return 'OBLIGATION_FAILED', entry


def ruyi_compile_observations(ame):
    found = []
    for field, stage in (('ruyi_codegen', 'object'), ('ruyi_assembly', 'assembly')):
        value = ame.get(field, {})
        if value.get('status') == 'COMPILE_FAILED':
            found.append(('COMPILE_FAILED', stage, value.get('exit'),
                          normalized_diagnostic(value.get('reason'))))
        elif value.get('status') == 'TARGET_MISSING':
            found.append(('TARGET_MISSING', stage))
    cross = ame.get('ruyi_execution', {})
    if (cross.get('status') == 'COMPILE_FAILED'
            and cross.get('stage_name') == 'build'
            and cross.get('exit')
            and cross.get('stage') == {'build': cross['exit']}):
        found.append(('COMPILE_FAILED', 'build', cross['exit'],
                      normalized_diagnostic(cross.get('reason'))))
    return found


def ruyi_observation(ame, *, include_compile=True):
    if include_compile:
        compilation = ruyi_compile_observations(ame)
        if compilation:
            return compilation[0]
    execution = ame.get('ruyi_execution', {})
    controls_ok = execution.get('controls_ok', ame.get('controls_ok'))
    profile = execution.get('profile_identity')
    if not controls_ok or not profile:
        return None
    if execution.get('status') == 'PASS_NATIVE':
        return ('PASS_NATIVE', profile)
    if scoped_native_success(execution) and not failure_observed(execution):
        return ('SCOPED_ASSERTIONS_PASSED', profile)
    if execution.get('type_rejection', {}).get('status') == 'PRESERVED':
        return ('TYPE_REJECTION_PRESERVED', profile)
    signature = (failure_signature(execution)
                 if native_failure_observation(execution) else None)
    return (*signature, profile) if signature else None


def ruyi_history_conflict(run, item, attempt, ame, *, checked=None):
    if not attempt:
        return False
    current = ruyi_observation(ame, include_compile=False)
    observations = []
    compilation = ruyi_compile_observations(ame)
    for old in prior_attempts(attempt):
        earlier, errors = recheck(run, item, attempt=old, checked=checked)
        observed = ruyi_observation(earlier['ame'], include_compile=False)
        if route_errors(errors, 'ruyi'):
            try:
                saved = load(old / 'result.json')['ame']
                saved = dict(saved, controls_ok=True)
                prior = ruyi_observation(saved)
                if ((prior and prior[0] != 'PASS_NATIVE')
                        or failure_observed(saved.get('ruyi_execution', {}))
                        or saved.get('ruyi_execution', {}).get(
                            'type_rejection', {}).get('status') == 'PRESERVED'):
                    return True
            except (OSError, ValueError, KeyError, TypeError):
                return True
            continue
        if observed:
            observations.append(observed)
        previous_compilation = ruyi_compile_observations(earlier['ame'])
        if previous_compilation and previous_compilation != compilation:
            return True
        # A later success at the same compilation stage contradicts a failure,
        # even if execution did not reach a final verdict.
        for first, second in ((earlier['ame'], ame), (ame, earlier['ame'])):
            for field, passed in (('ruyi_codegen', 'OBJECT_OK'),
                                  ('ruyi_assembly', 'ASSEMBLY_OK')):
                left = first.get(field, {}).get('status')
                right = second.get(field, {}).get('status')
                if left in ('COMPILE_FAILED', 'TARGET_MISSING') and right == passed:
                    return True
            failed = first.get('ruyi_execution', {})
            if (failed.get('status') == 'COMPILE_FAILED' and failed.get('stage_name') == 'build'
                    and second.get('ruyi_execution', {}).get('stage', {}).get('build') == 0):
                return True
        # Rechecked partial differences remain relevant even without a saved
        # functional verdict. They do not establish a confirmed DUT failure.
        if not observed:
            if failure_observed(earlier['ame'].get('ruyi_execution', {})):
                return True
            if previous_compilation:
                continue
            try:
                saved = dict(load(old / 'result.json')['ame'], controls_ok=True)
                prior = ruyi_observation(saved)
                if ((prior and prior[0] != 'PASS_NATIVE')
                        or failure_observed(saved.get('ruyi_execution', {}))
                        or saved.get('ruyi_execution', {}).get(
                            'type_rejection', {}).get('status') == 'PRESERVED'):
                    return True
            except (OSError, ValueError, KeyError, TypeError):
                return True
    if current:
        observations.append(current)
    elif observations and failure_observed(ame.get('ruyi_execution', {})):
        return True
    # Full and scoped successes can agree without being identical evidence.
    # Do not turn partial coverage into a full native pass, including when
    # the current attempt has no independently established observation.
    successes = {'PASS_NATIVE', 'SCOPED_ASSERTIONS_PASSED'}
    def compatible(left, right):
        return left == right or (
            left[0] in successes and right[0] in successes
            and left[1:] == right[1:])
    return (any(not compatible(value, observations[0]) for value in observations[1:])
            or (not current and any(value[0] != 'PASS_NATIVE' for value in observations)))


def ruyi_functional_verdict(run, item, attempt, ame, errors, *, checked=None):
    """Confirm repeated numerical/state failures without claiming a source cause."""
    if (attempt is None or item['group'] == 'controls' or route_errors(errors, 'ruyi')
            or ruyi_history_conflict(run, item, attempt, ame, checked=checked)):
        return {}
    current = ame.get('ruyi_execution', {})
    observation = native_failure_observation(current)
    if (not failure_candidate(run, attempt, {'ruyi': dict(current,
            controls_ok=current.get('controls_ok', ame.get('controls_ok')))}, 'ruyi')
            or current.get('paired_profile_equal') is not True
            or not observation or observation[0] not in ('FUNCTIONAL_FAILURE', 'STATE_FAILURE')
            or ame.get('ruyi_codegen', {}).get('status') != 'OBJECT_OK'
            or ame.get('ruyi_assembly', {}).get('status') != 'ASSEMBLY_OK'):
        return {}
    failures = [(attempt, ame)]
    for old in prior_attempts(attempt):
        earlier, issues = recheck(run, item, attempt=old, checked=checked)
        previous = earlier['ame']
        cross = previous.get('ruyi_execution', {})
        if (not route_errors(issues, 'ruyi') and failure_candidate(
                run, old, {'ruyi': dict(cross, controls_ok=cross.get(
                    'controls_ok', previous.get('controls_ok')))}, 'ruyi')
                and cross.get('paired_profile_equal') is True
                and native_failure_observation(cross)
                and same_failure(current, cross)
                and previous.get('ruyi_codegen', {}).get('status') == 'OBJECT_OK'
                and previous.get('ruyi_assembly', {}).get('status') == 'ASSEMBLY_OK'):
            failures.append((old, previous))
        elif ruyi_observation(previous) is not None:
            return {}
    if len(failures) < required_attempts(item):
        return {}
    try:
        evidence = []
        ir = sha(ruyi_input_path(item, attempt / 'ame'))
        for path, execution in failures:
            if sha(ruyi_input_path(item, path / 'ame')) != ir:
                return {}
            record = dict(load(path / 'result.json'), ame=execution)
            evidence.extend(failure_evidence(run, path, record, 'ruyi', item))
            evidence.append(str((path / 'ame/ruyi-assembly.log').relative_to(run)))
        if not evidence_files(run, evidence):
            return {}
        return {'status': 'CONFIRMED', 'origin': 'automatic',
                'attempt': str(attempt.relative_to(run)),
                'reproduction': str(failures[1][0].relative_to(run)),
                'failure_attempts': [str(path.relative_to(run)) for path, _ in failures],
                'evidence': list(dict.fromkeys(evidence)),
                'root_cause': 'Functional mismatch reproduced; implementation cause not established.',
                'novelty': 'REVIEW_REQUIRED',
                **repeated_issue17_review(run, item, [
                    (path, record['ruyi_execution']) for path, record in failures]),
                'excluded_helpers': 'Bound controls and execution observations rechecked in all failure attempts.'}
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def ruyi_failure_reviewed(run, item, attempt, ame, entry, *, checked=None):
    """Accept only an independently reproduced and explicitly reviewed failure."""
    if not attempt or entry.get('status') != 'CONFIRMED' or not all(
            entry.get(key) for key in ('reviewer', 'root_cause', 'excluded_helpers',
                                       'reproduction', 'evidence')):
        return False
    if (item['id'] in ISSUE17_CASES
            and needs_reproduction(run, item, attempt, {'ame': ame}, [], 'ruyi', checked=checked)):
        return False
    observed = ruyi_observation(ame)
    if not observed or observed[0] in ('PASS_NATIVE', 'SCOPED_ASSERTIONS_PASSED', 'GUARD_FAILURE',
                                      'TYPE_REJECTION_PRESERVED', 'TARGET_MISSING',
                                      'EXECUTION_EVIDENCE_MISMATCH'):
        return False
    try:
        if entry.get('attempt') != str(attempt.relative_to(run)):
            return False
        old = (run / entry['reproduction']).resolve()
        if old == attempt.resolve() or old.parent != attempt.parent.resolve():
            return False
        repeated, errors = recheck(run, item, attempt=old, checked=checked)
        if (route_errors(errors, 'ruyi') or ruyi_observation(repeated['ame']) != observed
                or ruyi_compile_observations(repeated['ame']) != ruyi_compile_observations(ame)
                or ruyi_history_conflict(run, item, attempt, ame, checked=checked)):
            return False
        required = {p / 'ame/ruyi-object.log' for p in (attempt, old)}
        required.update(ruyi_input_path(item, p / 'ame') for p in (attempt, old))
        if any(signature[:2] == ('COMPILE_FAILED', 'assembly')
               for signature in ruyi_compile_observations(ame)):
            required.update(p / 'ame/ruyi-assembly.log' for p in (attempt, old))
        if observed[0] == 'COMPILE_FAILED' and observed[1] == 'build':
            for p in (attempt, old):
                required.add(p / 'ame/ruyi-execution/build.log')
                required.update(p / 'ame/evidence' / name for name in (
                    'ruyi.o', 'runtime-objects.json', 'crt0.o', 'runtime.o', 'check.o'))
                if r4_contract(item) == 'special':
                    required.add(p / 'ame/evidence/probe.o')
        if observed[0] in ('FUNCTIONAL_FAILURE', 'STATE_FAILURE', 'TARGET_TRAP', 'WRITEBACK_FAILURE'):
            for p, execution in ((attempt, ame), (old, repeated['ame'])):
                record = dict(load(p / 'result.json'), ame=execution)
                required.update(run / name for name in
                                failure_evidence(run, p, record, 'ruyi', item))
        cited = {(run / name).resolve() for name in entry['evidence']}
        return (evidence_files(run, entry['evidence']) and
                {p.resolve() for p in required} <= cited and
                sha(ruyi_input_path(item, attempt / 'ame')) ==
                sha(ruyi_input_path(item, old / 'ame')))
    except (ValueError, OSError, KeyError, TypeError):
        return False


def localized(run, entry, item, attempt, route, value, *, checked=None):
    keys = ('reviewer', 'source_location', 'root_cause', 'excluded_helpers',
            'reproduction', 'specification_basis', 'causal_evidence')
    if (entry.get('status') != 'LOCALIZED' or not all(entry.get(k) for k in keys)
            or entry.get('attempt') != str(attempt.relative_to(run))
            or not failure_observed(value) or value.get('guard_failure')
            or native_abnormal_details(value)
            or not value.get('controls_ok')
            or (value.get('unexpected_target_trap')
                and not abnormal_observation(value, route))
            or (value.get('missing_expected_trap')
                and not abnormal_observation(value, route))
            or (value.get('unsupported_type_observed')
                and value.get('type_rejection', {}).get('status') != 'VIOLATION')):
        return False
    try:
        names = entry.get('evidence', [])
        if (not evidence_files(run, names)
                or not isinstance(entry['specification_basis'], str)
                or not entry['specification_basis'].strip()
                or not isinstance(entry['causal_evidence'], list)
                or not evidence_files(run, entry['causal_evidence'])
                or not set(entry['causal_evidence']) <= set(names)):
            return False
        cited = {(run / n).resolve() for n in names}
        candidates = attempt / 'gem5-source-candidates.log'
        lock = frozen_lock(run, source_root(run, verify=False))
        commit = lock['commits']['gem5']
        if load(run / 'environment/versions.json')['repos']['gem5']['commit'] != commit:
            return False
        location = entry['source_location']
        if (not re.fullmatch(r'src/arch/riscv/[^:]+:[1-9][0-9]*', location)
                or not any(line.startswith(f'{commit}:{location}:')
                           for line in read(candidates).splitlines())):
            return False
        if route == 'direct':
            artifacts = attempt / value['artifact']
        else:
            artifacts = attempt / 'ame/evidence'
        saved = dict(load(attempt / 'result.json'), **{route: value})
        required = {candidates, *(run / name for name in
                                  failure_evidence(run, attempt, saved, route, item))}
        if not (failure_candidate(run, attempt, saved, route)
                or abnormal_observation(value, route)):
            return False
        if not {p.resolve() for p in required} <= cited:
            return False
        # Actual trace and the bound helper logs must be available to the reviewer.
        if not (artifacts / 'm5out/exec.log').resolve() in cited:
            return False
        for bound in load(attempt / 'result.json').get('controls', {}).values():
            if not bound.get('attempt'):
                return False
            control = run / bound['attempt']
            artifact = load(control / 'result.json')['direct']['artifact']
            if (control / artifact / 'run.log').resolve() not in cited:
                return False
        repro = (run / entry['reproduction']).resolve()
        if (repro == attempt.resolve() or repro.parent != attempt.parent.resolve()
                or not repro.is_dir()):
            return False
        repeated, errors = recheck(run, item, attempt=repro, checked=checked)
        required = failure_evidence(run, repro, repeated, route, item)
        return (not route_errors(errors, route) and repeated[route].get('controls_ok')
                and evidence_files(run, required)
                and {(run / name).resolve() for name in required} <= cited
                and (failure_candidate(run, repro, repeated, route)
                     or abnormal_observation(repeated[route], route))
                and same_failure(repeated[route], value)
                and (not abnormal_observation(value, route)
                     or abnormal_observation(repeated[route], route) == abnormal_observation(value, route)))
    except (OSError, ValueError, KeyError, TypeError):
        return False


def command_exit(path):
    matches = re.findall(r'^\[exit=(-?\d+)\]$', read(path), re.M)
    if len(matches) != 1:
        raise ValueError('Missing or ambiguous command exit record: ' + str(path))
    return int(matches[0])


def direct_runner_command(run, dest, info, *, scalar=False):
    log = dest / ('command.log' if scalar else 'direct/command.log')
    args = execution_command(log)
    if args[0] not in ('bash', info['helpers']['bash']['path']):
        raise ValueError('Direct shell tool differs')
    runners = [source_root(run, verify=False) / 'isa/run.sh']
    if not scalar:
        runners.append(dest / 'direct/probe/run.sh')
    if (len(args) != (3 if scalar else 4)
            or not any(recorded_path(args[1], runner, run) for runner in runners)
            or args[2] != ('scalar' if scalar else 'case')
            or (not scalar and not recorded_path(args[3], dest / 'input/case.json', run))):
        raise ValueError('Direct runner arguments differ')


def direct_build_command(path, run, info, *, scalar=False):
    args = execution_command(path / 'build.log', shell=True)
    command_tool(args, 'riscv-gcc', info)
    runtime = Path(info['repos']['gem5']['path']) / 'example/common'
    flags = ['-mabi=lp64d', '-O2', '-g', '-Wall', '-Wextra', '-Werror',
             '-ffreestanding', '-fno-builtin', '-mcmodel=medany',
             '-fno-unwind-tables', '-fno-asynchronous-unwind-tables',
             '-ffunction-sections', '-fdata-sections',
             '-DCASE_SCALAR' if scalar else '-DCASE_CUSTOM', '-I' + str(runtime / 'include')]
    labs = [source_root(run, verify=False) / 'isa']
    if not scalar:
        labs.append(path.parent.parent / 'probe')
    tail = ['-nostdlib', '-static', '-Wl,-T,' + str(runtime / 'link.ld'),
            '-Wl,--gc-sections', '-Wl,--build-id=none', '-o']
    for lab in labs:
        main = next((arg for arg in args if recorded_path(arg, lab / 'main.c', run)), '')
        if not main:
            continue
        actual_lab = str(Path(main).parent)
        expected = [*flags]
        if not scalar:
            expected.append('-I' + actual_lab)
        expected.extend(['-march=rv64gc', '-fno-tree-vectorize',
                         str(runtime / 'crt0.S'), str(runtime / 'runtime.c'),
                         main, actual_lab + '/trap.S'])
        if not scalar:
            if len(args) < len(expected) + 3:
                continue
            first = len(expected) + 1
            if not all(recorded_path(value, path / name, run) for value, name in
                       zip(args[first:first + 2], ('case.S', 'case.c'))):
                continue
            expected.extend(args[first:first + 2])
        if args[1:-1] == expected + tail and recorded_path(args[-1], path / 'probe.elf', run):
            return
    raise ValueError('Direct build inputs or parameters differ')


def scalar_verified(run, attempt=None):
    try:
        record = load(run / attempt / 'result.json' if attempt else run / 'scalar/result.json')
        dest = (run / record.get('attempt', 'scalar')).resolve()
        if attempt and dest != (run / attempt).resolve():
            return False
        if dest.parent != (run / 'scalar/attempts').resolve():
            return False
        logs = list((dest / 'artifacts').glob('scalar.*/run.log'))
        if len(logs) != 1:
            return False
        info = load(run / 'environment/versions.json')
        direct_runner_command(run, dest, info, scalar=True)
        direct_build_command(logs[0].parent, run, info, scalar=True)
        simulator_command(logs[0], logs[0].parent, run, info, shell=True)
        actual_profile(logs[0].parent, require_readback=False)
        header = (logs[0].parent / 'probe.elf').read_bytes()[:64]
        if (header[:6] != b'\x7fELF\x02\x01'
                or struct.unpack_from('<HH', header, 16) != (2, 243)
                or struct.unpack_from('<I', header, 48)[0] & 6 != 4):
            return False
        return (record['status'] == 'PASS' and record['exit'] == 0
                and load(dest / 'result.json') == record
                and command_exit(dest / 'command.log') == 0 and len(logs) == 1
                and 'PASS scalar' in read(logs[0]).splitlines()
                and 'gem5 exit: semi:ADP_Stopped_ApplicationExit' in read(logs[0])
                and (logs[0].parent / 'probe.elf').is_file())
    except (ValueError, OSError, KeyError, TypeError, IndexError, struct.error):
        return False


def native_scalar_verified(run, attempt=None):
    try:
        record = load(run / attempt / 'result.json' if attempt else run / 'scalar/result.json')
        dest = (run / record['attempt']).resolve()
        if attempt and dest != (run / attempt).resolve():
            return False
        if dest.parent != (run / 'scalar/attempts').resolve():
            return False
        if (record.get('native_scalar') != {'build': 0, 'simulate': 0}
                or load(dest / 'result.json') != record):
            return False
        log = read(dest / 'native-scalar-run.log')
        info = load(run / 'environment/versions.json')
        args = execution_command(dest / 'native-scalar-build.log')
        command_tool(args, 'clang', info)
        runtime = Path(info['environment']['AME_GEM5']) / 'example/common'
        flags = ['--target=riscv64-unknown-elf', '-march=rv64gc', '-mabi=lp64',
                 '-mcmodel=medany', '-O2', '-ffreestanding', '-fno-builtin',
                 '-ffunction-sections', '-fdata-sections', '-DCASE_SCALAR',
                 '-I' + str(runtime / 'include'), str(runtime / 'crt0.S'),
                 str(runtime / 'runtime.c')]
        tail = ['-nostdlib', '-static', '--ld-path=' + info['tools']['ld.lld']['path'],
                '-Wl,-T,' + str(runtime / 'link.ld'), '-Wl,--gc-sections',
                '-Wl,--build-id=none', '-o']
        sources = len(flags) + 1
        lab = source_root(run, verify=False) / 'isa'
        if (args[1:sources] != flags or len(args) != sources + 2 + len(tail) + 1
                or not recorded_path(args[sources], lab / 'main.c', run)
                or not recorded_path(args[sources + 1], lab / 'trap.S', run)
                or args[sources + 2:-1] != tail
                or not recorded_path(args[-1], dest / 'native-scalar.elf', run)):
            return False
        simulator_command(dest / 'native-scalar-run.log', dest, run, info, scalar=True)
        actual_profile(dest, require_readback=False, scalar=True)
        native_elf(dest / 'native-scalar.elf', 2)
        return (command_exit(dest / 'native-scalar-build.log') == 0
                and command_exit(dest / 'native-scalar-run.log') == 0
                and (dest / 'native-scalar.elf').is_file()
                and 'PASS scalar' in log.splitlines()
                and 'gem5 exit: semi:ADP_Stopped_ApplicationExit' in log)
    except (ValueError, OSError, KeyError, TypeError, IndexError, struct.error):
        return False


def execution_command(log, *, shell=False):
    line = read(log).splitlines()[0]
    if not shell and not line.startswith('$ '):
        raise ValueError('Missing command: ' + log.name)
    args = shlex.split(line if shell else line[2:])
    if not args:
        raise ValueError('Empty command: ' + log.name)
    return args


def recorded_path(value, path, run):
    """Check an original run path even when the frozen batch has been relocated."""
    info = load(run / 'environment/versions.json')
    project = Path(info['project_root'])
    if not project.is_absolute():
        return False
    if path.is_relative_to(run):
        original = project / 'runs' / run.name / path.relative_to(run)
    else:
        root = source_root(run, verify=False)
        if not path.is_relative_to(root):
            return False
        original = project / path.relative_to(root)
    return Path(value).is_absolute() and value == str(original)


def command_tool(args, name, info):
    entry = info['tools'][name]
    allowed = {entry['path'], entry['resolved_path']}
    env = info['environment']
    if name.startswith('buddy-'):
        allowed.add(str(Path(env['BUDDY_BIN']) / name))
    elif name.startswith('riscv-'):
        allowed.add(env['RISCV_PREFIX'] + name.removeprefix('riscv-'))
    elif name in ('clang', 'ld.lld', 'llvm-objdump'):
        allowed.add(str(Path(env['RUYI_CLANG']).parent / name))
        if name == 'clang':
            allowed.add(env['RUYI_CLANG'])
    if 'toolchain' in info:
        allowed = {entry['path'], entry['resolved_path']}
        if name.startswith('riscv-'):
            allowed.add(env['RISCV_PREFIX'] + name.removeprefix('riscv-'))
        elif name in ('clang', 'ld.lld', 'llvm-objdump'):
            allowed.add(str(Path(env['RUYI_CLANG']).parent / name))
        if name.startswith('buddy-'):
            expected = str(Path(env['BUDDY_BIN']) / name)
            if entry['path'] != expected:
                raise ValueError('Recorded Buddy tool path differs: ' + name)
    if args[0] not in allowed:
        raise ValueError('Command tool differs: ' + name)


def simulator_command(log, evidence, run, info, *, shell=False, scalar=False):
    args = execution_command(log, shell=shell)
    command_tool(args, 'gem5.opt', info)
    profile = info['profile']
    config = str(Path(info['repos']['gem5']['path']) / 'example/ame_config.py')
    config_paths = {config, str(Path(info['environment']['AME_GEM5']) / 'example/ame_config.py')}
    out = evidence / ('native-scalar-m5out' if scalar else 'm5out')
    elf = evidence / ('native-scalar.elf' if scalar else 'probe.elf' if shell else 'program.elf')
    trace = [] if scalar else ['--debug-flags=Exec', '--debug-file=exec.log']
    if not scalar and not shell and args[3:4] in (
            ['--debug-flags=Exec,MinorExecute'],
            ['--debug-flags=Exec,MinorExecute,MinorMem']):
        trace[0] = args[3]
    if (len(args) != 10 + len(trace) or args[1] != '-d'
            or not recorded_path(args[2], out, run)
            or args[3:3 + len(trace)] != trace
            or args[3 + len(trace)] not in config_paths
            or args[-6:-1] != ['--cpu', profile['cpu'], '--mem-size', profile['memory'], '--cmd']):
        raise ValueError('Simulator command differs')
    target = shlex.split(args[-1])
    if len(target) != 1 or not recorded_path(target[0], elf, run):
        raise ValueError('Simulator ELF argument differs')


def native_commands(run, dest, info, *, independent_ruyi=False):
    """Recheck shared front-end, Runtime, links and observations from actual logs."""
    evidence = dest / 'evidence'
    env = info['environment']
    runtime = Path(env['AME_GEM5']) / 'example/common'
    flags = ['--target=riscv64-unknown-elf', '-march=rv64gc', '-mabi=lp64', '-mcmodel=medany']
    runtime_flags = flags + ['-O2', '-ffreestanding', '-fno-builtin', '-ffunction-sections',
                             '-fdata-sections', '-I' + str(runtime / 'include')]
    errors = []

    def recorded(log, tag, check, inputs=(), outputs=()):
        if not log.is_file():
            return
        try:
            check(execution_command(log))
            verify_bound_stage(log, inputs, outputs)
        except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
            errors.append(f'{tag}: {log.name}: {exc}')

    def frontend(args, stage):
        command_tool(args, 'buddy-translate' if stage == 'translate' else 'buddy-opt', info)
        if stage == 'translate':
            ok = (len(args) == 5 and args[1] == '--buddy-to-llvmir'
                  and recorded_path(args[2], evidence / 'lowered.mlir', run)
                  and args[3] == '-o' and recorded_path(args[4], evidence / 'buddy.ll', run))
        elif stage == 'verify':
            ok = (len(args) == 4 and recorded_path(args[1], evidence / 'input.mlir', run)
                  and args[2:] == ['-o', '/dev/null'])
        else:
            ok = (recorded_path(args[1], evidence / 'input.mlir', run)
                  and args[2:-2] == list(AME_LOWER_FLAGS) and args[-2] == '-o'
                  and recorded_path(args[-1], evidence / 'lowered.mlir', run))
        if not ok:
            raise ValueError('Shared frontend arguments differ')

    def compile_runtime(args, source, output, observe=False):
        command_tool(args, 'clang', info)
        prefix = args[1:1 + len(runtime_flags)]
        rest = args[1 + len(runtime_flags):]
        if (prefix != runtime_flags or not rest[0].startswith('-I')
                or not recorded_path(rest[0][2:], evidence, run)
                or rest[1:-3] != (['-DR4_OBSERVE', '-c'] if observe else ['-c'])
                or rest[-2] != '-o' or not recorded_path(rest[-1], output, run)):
            raise ValueError('Runtime compile arguments differ')
        if source.is_relative_to(run):
            valid = recorded_path(rest[-3], source, run)
        else:
            valid = rest[-3] == str(source)
        if not valid:
            raise ValueError('Runtime compile input differs')

    def link(args, directory, objects):
        command_tool(args, 'clang', info)
        tail = ['-nostdlib', '-static', '--ld-path=' + str(Path(env['RUYI_CLANG']).parent / 'ld.lld'),
                '-Wl,-T,' + str(runtime / 'link.ld'), '-Wl,--gc-sections', '-Wl,--build-id=none', '-o']
        if (args[1:5] != flags or args[5 + len(objects):-1] != tail
                or not recorded_path(args[-1], directory / 'evidence/program.elf', run)
                or not all(recorded_path(arg, path, run)
                           for arg, path in zip(args[5:5 + len(objects)], objects))):
            raise ValueError('Native link arguments differ')

    def disassemble(args, directory):
        command_tool(args, 'llvm-objdump', info)
        if (len(args) != 3 or args[1] != '-d'
                or not recorded_path(args[2], directory / 'evidence/program.elf', run)):
            raise ValueError('Disassembly arguments differ')

    for stage in ('verify', 'lower', 'translate'):
        inputs = [evidence / ('lowered.mlir' if stage == 'translate' else 'input.mlir')]
        outputs = ([evidence / 'lowered.mlir'] if stage == 'lower' else
                   [evidence / 'buddy.ll'] if stage == 'translate' else [])
        recorded(dest / (stage + '.log'), 'Buddy' if independent_ruyi else 'AME',
                 lambda args, stage=stage: frontend(args, stage), inputs, outputs)
    runtime_sources = [('crt0', runtime / 'crt0.S'), ('runtime', runtime / 'runtime.c'),
                       ('check', evidence / 'check.c')]
    if (evidence / 'probe.S').is_file():
        runtime_sources.append(('probe', evidence / 'probe.S'))
    for name, source in runtime_sources:
        log = dest / ('runtime-' + name + '.log')
        if any((folder / 'build.log').is_file() for folder in (dest, dest / 'ruyi-execution')):
            try:
                if command_exit(log) != 0:
                    raise ValueError('Runtime compilation failed')
            except (OSError, ValueError) as exc:
                errors.append('AME: runtime command ' + name + ': ' + str(exc))
        inputs = [source] if source.is_relative_to(evidence) else []
        if name == 'check':
            inputs.append(evidence / 'case_data.h')
        recorded(log, 'AME', lambda args, source=source, name=name:
                 compile_runtime(args, source, evidence / (name + '.o')),
                 inputs, [evidence / (name + '.o')])
    for tag, directory, obj in (('Buddy', dest, 'native.o'),
                                 ('Ruyi', dest / 'ruyi-execution', 'ruyi.o')):
        primary = [evidence / (name + '.o') for name, _ in runtime_sources]
        primary.append(evidence / obj)
        primary_obs = directory / 'primary-observation'
        if (primary_obs / 'gdb.log').is_file():
            try:
                log = primary_obs / 'gdb.log'
                args = execution_command(log)
                command_tool(args, 'gdb', info)
                request = primary_obs / 'request.json'
                prefix = 'python import os; os.environ["AME_PRIMARY_REQUEST"] = '
                if (args[1:5] != ['--batch', '--nx', '--quiet', '-ex']
                        or not args[5].startswith(prefix)
                        or args[6] != '-x' or args[8] != '--args'
                        or not recorded_path(args[7], source_root(run, verify=False)
                                             / 'suite/primary_observer.py', run)):
                    raise ValueError('Host observer command differs')
                import ast
                if not recorded_path(ast.literal_eval(args[5][len(prefix):]), request, run):
                    raise ValueError('Host observer request path differs')
                baseline = execution_command(directory / 'simulate.log')
                observed = args[9:]
                if (len(observed) != len(baseline) or observed[:2] != baseline[:2]
                        or not recorded_path(observed[2], primary_obs / 'm5out', run)
                        or observed[3:] != baseline[3:]):
                    raise ValueError('Host observer simulator arguments differ')
                if load(request).get('observer_sha256') != sha(
                        source_root(run, verify=False) / 'suite/primary_observer.py'):
                    raise ValueError('Host observer source digest differs')
                if load(request).get('inferior_args') != observed[1:]:
                    raise ValueError('Host observer inferior arguments differ')
                verify_bound_stage(log, [directory / 'evidence/program.elf', request],
                                   [primary_obs / 'result.json', primary_obs / 'inferior.log'],
                                   retain_partial=True)
                if (primary_obs / 'error.txt').is_file():
                    raise ValueError(read(primary_obs / 'error.txt').strip())
            except (OSError, ValueError, KeyError, IndexError, TypeError, SyntaxError) as exc:
                errors.append(f'{tag}: primary observation: {exc}')
        observation = directory / 'observation'
        recorded(observation / 'assemble.log', tag + ' observation', lambda args:
                 compile_runtime(args, observation / 'observe.S', observation / 'observe.o'),
                 [observation / 'observe.S'], [observation / 'observe.o'])
        recorded(observation / 'checker.log', tag + ' observation', lambda args:
                 compile_runtime(args, evidence / 'check.c', observation / 'check.o', observe=True),
                 [evidence / 'check.c', evidence / 'case_data.h'], [observation / 'check.o'])
        for location, objects in ((directory, primary), (observation, [
                evidence / 'crt0.o', evidence / 'runtime.o', observation / 'check.o',
                observation / 'observe.o'])):
            program = location / 'evidence/program.elf'
            stage_tag = tag if location == directory else tag + ' observation'
            recorded(location / 'build.log', stage_tag,
                     lambda args, location=location, objects=objects: link(args, location, objects),
                     objects, [program])
            recorded(location / 'disassemble.log', stage_tag,
                     lambda args, location=location: disassemble(args, location), [program])
            log = location / 'simulate.log'
            if log.is_file():
                try:
                    simulator_command(log, location / 'evidence', run, info)
                    verify_bound_stage(log, [program])
                except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
                    errors.append(f'{stage_tag}: simulate.log: {exc}')
    return errors


def independent_ruyi_input(ame):
    codegen = ame.get('ruyi_codegen', {})
    assembly = ame.get('ruyi_assembly', {})
    return bool(codegen.get('input') == assembly.get('input') == 'ruyi.ll'
                and codegen.get('input_sha256')
                and codegen['input_sha256'] == assembly.get('input_sha256'))


def control_verdicts(run, item, attempt, value, errors, *, checked=None):
    """Bind each applicable route to its own observed control verdict."""
    reference_ok = not case_reference_error(item, root=source_root(run, verify=False))
    direct_review, _ = automatic_verdict(
        run, item, attempt, value, errors, 'direct', checked=checked)
    direct = value['direct']
    direct_ok = (reference_ok and not direct_review and not route_errors(errors, 'direct')
                 and direct.get('status') == 'PASS'
                 and direct.get('controls_ok') is True
                 and bool(direct.get('profile_identity'))
                 and direct_dataflow_verified(item, direct))
    result = {'status': 'PASS' if direct_ok else 'FAIL'}
    if item.get('ame') != 'native':
        return result
    ame = value['ame']
    cross = ame.get('ruyi_execution', {})
    buddy_review, _ = automatic_verdict(
        run, item, attempt, value, errors, 'ame', checked=checked)
    buddy_ok = (reference_ok and not buddy_review and not route_errors(errors, 'ame')
                and ame['status'] == 'PASS_NATIVE'
                and ame.get('paired_profile_equal') is True
                and native_pass_verified(ame))
    ruyi_ok = (reference_ok and not route_errors(errors, 'ruyi')
               and independent_ruyi_input(ame)
               and not ruyi_history_conflict(run, item, attempt, ame, checked=checked)
               and cross.get('status') == 'PASS_NATIVE'
               and cross.get('paired_profile_equal') is True
               and ame.get('ruyi_codegen', {}).get('status') == 'OBJECT_OK'
               and ame.get('ruyi_assembly', {}).get('status') == 'ASSEMBLY_OK'
               and native_pass_verified(cross))
    result.update(buddy_status='PASS' if buddy_ok else 'FAIL',
                  ruyi_status='PASS' if ruyi_ok else 'FAIL')
    return result


def recheck(run, item, *, attempt=None, checked=None):
    """Recheck an attempt, with optional reuse inside one frozen report."""
    attempt = attempt if attempt is not None else current_attempt(run, item)
    if checked is None or attempt is None:
        return _recheck(run, item, attempt=attempt, checked=checked)
    key = (run.resolve(), item['id'], attempt.resolve())
    if key not in checked:
        checked[key] = _recheck(run, item, attempt=attempt, checked=checked)
    # Report construction may annotate nested observations. Do not let a
    # caller change the cached independently rechecked result.
    return deepcopy(checked[key])


def _recheck(run, item, *, attempt, checked):
    if attempt is None or not (attempt / 'result.json').is_file():
        return {'direct': {'status': 'NOT_RUN'}, 'ame': {'status': 'NOT_RUN'}}, []
    errors = []
    try:
        saved = load(attempt / 'result.json')
        if not isinstance(saved, dict):
            raise ValueError('Expected result object')
        inputs = attempt / 'input'
        root = source_root(run, verify=False)
        source = root / item['path']
        if evidence_hashes(source) != evidence_hashes(inputs):
            raise ValueError('Frozen input file set or content differs')
        if not (inputs / 'case.json').is_file() or not (source / 'case.json').is_file():
            raise ValueError('Frozen input missing')
        if saved.get('id') != item['id']:
            raise ValueError('Attempt identity differs')
        history = load(run / 'attempt-index.json')
        index = history['attempts']
        session_order = {name: index for index, name in enumerate(history['sessions'])}
        relative = attempt.relative_to(run).as_posix()
        entry = index[relative]
        if entry['status'] != 'COMPLETE' or entry['session'] != saved.get('session'):
            raise ValueError('Attempt is not sealed in its recorded session')
        if evidence_hashes(attempt, exclude=('diagnosis.md', 'report.md')) != entry['files']:
            raise ValueError('Attempt evidence differs from its seal')
        preceding = set(list(index)[:list(index).index(relative)])
        scalar_attempt = saved.get('scalar_attempt')
        if (scalar_attempt not in preceding or
                index[scalar_attempt]['status'] != 'COMPLETE' or
                session_order[index[scalar_attempt]['session']] >
                session_order[entry['session']]):
            raise ValueError('Scalar control does not precede target attempt')
        if evidence_hashes(run / scalar_attempt, exclude=('diagnosis.md', 'report.md')) != (
                index[scalar_attempt]['files']):
            raise ValueError('Bound scalar evidence differs from its seal')
    except (ValueError, OSError, KeyError, TypeError) as exc:
        value = record_stage_failure(
            {'status': 'OBLIGATION_FAILED', 'reason': str(exc)},
            'evidence_integrity', str(exc), category='EVIDENCE_INTEGRITY_FAILURE',
            executed=False, evidence=['result.json', 'attempt-index.json'])
        return {'direct': deepcopy(value), 'ame': deepcopy(value)}, [item['id'] + ': ' + str(exc)]
    scalar_attempt = saved.get('scalar_attempt')
    direct_scalar_ok = bool(scalar_attempt and scalar_verified(run, scalar_attempt))
    native_scalar_ok = bool(scalar_attempt and native_scalar_verified(run, scalar_attempt))
    helpers_ok = True
    buddy_helpers_ok = ruyi_helpers_ok = True
    native_controls = {}
    control_profiles = {}
    try:
        dependencies = saved.get('controls', {})
        if not isinstance(dependencies, dict) or set(dependencies) != set(item.get('controls', [])):
            raise ValueError('Control dependency set differs from the frozen contract')
        controls = {r['id']: r for r in scope(run)['items'] if r['group'] == 'controls'}
        for name in item.get('controls', []):
            bound = dependencies.get(name, {})
            if bound == {'status': 'NOT_RUN', 'attempt': None}:
                helpers_ok = False
                if controls[name].get('ame') == 'native':
                    buddy_helpers_ok = ruyi_helpers_ok = False
                    native_controls[name] = {'buddy_status': 'NOT_RUN',
                                             'ruyi_status': 'NOT_RUN'}
                continue
            if not isinstance(bound, dict) or not bound.get('attempt'):
                raise ValueError('Control attempt not recorded: ' + name)
            if (bound['attempt'] not in preceding or
                    index[bound['attempt']]['status'] != 'COMPLETE' or
                    session_order[index[bound['attempt']]['session']] >
                    session_order[entry['session']]):
                raise ValueError('Control is not a preceding sealed attempt: ' + name)
            path = (run / bound['attempt']).resolve()
            control_root = (run / 'cases' / name / 'attempts').resolve()
            if path.parent != control_root:
                raise ValueError('Control attempt path differs: ' + name)
            value, issues = recheck(run, controls[name], attempt=path, checked=checked)
            observed = control_verdicts(run, controls[name], path, value, issues, checked=checked)
            control_profiles[name] = {
                'direct': value['direct'].get('profile_identity'),
                'ame': value['ame'].get('profile_identity'),
                'ruyi': value['ame'].get('ruyi_execution', {}).get('profile_identity'),
            }
            if observed['status'] != bound['status']:
                raise ValueError('Bound Direct control evidence differs: ' + name)
            helpers_ok &= observed['status'] == 'PASS'
            if controls[name].get('ame') == 'native':
                native_controls[name] = {}
                for field, tag in (('buddy_status', 'Buddy'), ('ruyi_status', 'Ruyi')):
                    status = observed[field]
                    if bound.get(field) != status:
                        errors.append(f"{item['id']}: {tag}: bound control differs: {name}")
                        status = 'FAIL'
                    native_controls[name][field] = status
                buddy_helpers_ok &= native_controls[name]['buddy_status'] == 'PASS'
                ruyi_helpers_ok &= native_controls[name]['ruyi_status'] == 'PASS'
                native_controls[name]['ruyi_independent_input'] = (
                    not route_errors(issues, 'ruyi')
                    and independent_ruyi_input(value['ame']))
    except (ValueError, OSError, KeyError, TypeError) as exc:
        helpers_ok = buddy_helpers_ok = ruyi_helpers_ok = False
        errors.append(item['id'] + ': controls: ' + str(exc))
    try:
        direct = saved['direct']
        if not isinstance(direct, dict):
            raise ValueError('Expected direct result object')
        artifact = direct.get('artifact')
        if not artifact and direct['status'] in ('NOT_RUN', 'OBLIGATION_FAILED'):
            folders = list((attempt / 'direct/artifacts').glob('case.*'))
            if len(folders) == 1:
                artifact = str(folders[0].relative_to(attempt))
        if artifact:
            path = (attempt / artifact).resolve()
            if (path.parent != (attempt / 'direct/artifacts').resolve()
                    or not path.name.startswith('case.')):
                raise ValueError('Artifact path outside direct artifacts')
            rc = command_exit(attempt / 'direct/command.log')
            actual = direct_evidence(
                load(inputs / 'case.json'), path, rc, helpers_ok and direct_scalar_ok, root=root,
                trap_observation=load(inputs / 'design.json').get('trap_observation'),
                special_direct=((item.get('ame') == 'native' and r4_contract(item) == 'special')
                            or item['kind'] in ('highest-m', 'unsupported-zero-type')))
            actual['observation_reason'] = actual.get('reason', '')
            actual.update(artifact=artifact, route='DIRECT_ISA',
                          controls_ok=helpers_ok and direct_scalar_ok)
            info = load(run / 'environment/versions.json')
            direct_runner_command(run, attempt, info)
            if (path / 'build.log').is_file():
                direct_build_command(path, run, info)
            if (path / 'run.log').is_file():
                simulator_command(path / 'run.log', path, run, info, shell=True)
            if actual.get('pc'):
                for rel in ('case.S', 'case.c', 'probe.dis', 'build.log',
                            'gem5-source.txt', 'target.log', 'm5out/exec.log'):
                    if not (path / rel).is_file():
                        raise ValueError('Missing execution artifact: ' + rel)
                commit = frozen_lock(run, root)['commits']['gem5']
                if read(path / 'gem5-source.txt').strip() != commit:
                    raise ValueError('Gem5 source identity differs')
            if direct.get('artifact') and direct['status'] != actual['status']:
                errors.append(item['id'] + ': stored direct verdict differs from evidence')
                actual['status'] = 'OBLIGATION_FAILED'
            for field in ('input_dataflow', 'target_dataflow', 'type_rejection',
                          'unsupported_type_observed', 'readback_mismatch', 'operand_mismatch',
                          'boundary', 'state_differences', 'boundary_readback_mismatch',
                          'trap_preconditions_verified', 'missing_expected_trap',
                          'measurement_complete', 'approximation',
                          'measurement_anomaly_verified',
                          'writeback_address'):
                if direct.get(field) != actual.get(field):
                    errors.append(item['id'] + ': direct: stored ' + field + ' differs from evidence')
                    actual['status'] = 'OBLIGATION_FAILED'
            saved['direct'] = actual
        elif (attempt / 'direct/command.log').is_file():
            direct.update(status='OBLIGATION_FAILED',
                          exit=command_exit(attempt / 'direct/command.log'),
                          reason='Direct command recorded without a unique artifact')
        elif direct['status'] not in ('NOT_RUN', 'OBLIGATION_FAILED'):
            raise ValueError('Direct verdict lacks actual artifacts')
    except (ValueError, OSError, KeyError, IndexError, TypeError) as exc:
        errors.append(item['id'] + ': direct: ' + str(exc))
        observed = saved.get('direct')
        if not isinstance(observed, dict):
            observed = {}
        observed.update(status='OBLIGATION_FAILED', reason=str(exc),
                        verification_stage='evidence_integrity')
        saved['direct'] = observed
    saved['direct']['controls_ok'] = helpers_ok and direct_scalar_ok
    stages = {}
    try:
        if not isinstance(saved.get('ame'), dict) or not saved['ame'].get('status'):
            raise ValueError('Expected AME result object')
        if (saved['ame'].get('status') in ('NOT_RUN', 'OBLIGATION_FAILED')
                and saved['ame'].get('reason') and not saved['ame'].get('stage')
                and not any((attempt / 'ame' / f'{name}.log').is_file()
                            for name in (*NATIVE_STAGES, 'ruyi-object', 'ruyi-assembly'))):
            # No frontend/compile command was recorded. Stored compiler
            # facts cannot substitute for the independently rechecked chain.
            saved['ame']['compilation_verified'] = False
            if saved['ame'].get('ruyi_execution'):
                saved['ame']['ruyi_execution']['compilation_verified'] = False
        elif item.get('ame') in ('native', 'stock') and 'buddy_codegen' in frozen_lock(run, root):
            dest = attempt / 'ame'
            path = dest / 'evidence'
            stage_errors = {}
            stages = recorded_native_stages(dest, stage_errors)
            try:
                independent_ruyi = ruyi_ir(item, load(inputs / 'case.json')) is not None
            except (ValueError, KeyError, TypeError) as exc:
                independent_ruyi = True
                errors.append(item['id'] + ': Ruyi: input generation: ' + str(exc))
            for name, reason in stage_errors.items():
                tag = ('AME' if name in NATIVE_STAGES[:3] and not independent_ruyi
                       else 'Buddy')
                errors.append(f"{item['id']}: {tag}: {name}: {reason}")
            recorded = saved['ame'].get('stage', {})
            if not stages:
                tag = 'Buddy' if independent_ruyi else 'AME'
                errors.append(item['id'] + ': ' + tag + ': native stage evidence missing')
            if recorded and stages != recorded:
                for name in NATIVE_STAGES:
                    if stages.get(name) != recorded.get(name):
                        tag = ('AME' if name in NATIVE_STAGES[:3] and not independent_ruyi
                               else 'Buddy')
                        errors.append(f"{item['id']}: {tag}: {name}: stage log differs")
            buddy_input_error = None
            try:
                if uses_official_matmul_example(
                        item, load(inputs / 'case.json'), root):
                    info = load(run / 'environment/versions.json')
                    example = run / 'environment/ame-matmul-4x4.mlir'
                    if (sha(example) != info['native_example_sha256']
                            or sha(path / 'input.mlir') != sha(example)):
                        raise ValueError('Native official example identity differs')
                elif item['ame'] == 'stock' and (inputs / 'input.mlir').is_file():
                    if sha(path / 'input.mlir') != sha(inputs / 'input.mlir'):
                        raise ValueError('Stock MLIR source differs')
                else:
                    from .generator import r4_mlir
                    if read(path / 'input.mlir') != r4_mlir(item, case=load(inputs / 'case.json')):
                        raise ValueError('Generated native MLIR source differs')
            except (ValueError, OSError, KeyError, IndexError, TypeError) as exc:
                buddy_input_error = str(exc)
                tag = 'Buddy' if independent_ruyi else 'AME'
                errors.append(item['id'] + ': ' + tag + ': ' + buddy_input_error)
            actual = native_evidence(item, inputs, dest, stages, root=root,
                                     lock=frozen_lock(run, root))
            if buddy_input_error:
                actual.update(status='OBLIGATION_FAILED',
                              reason=buddy_input_error, verification_stage='input_preparation')
            info = load(run / 'environment/versions.json')
            errors.extend(item['id'] + ': ' + message
                          for message in native_commands(
                              run, dest, info, independent_ruyi=independent_ruyi))
            codegen = frozen_lock(run, root)['buddy_codegen']
            flags = ['-mtriple=' + codegen.get('triple', 'riscv64'),
                     '-target-abi=' + codegen['abi'], '-mattr=' + codegen['mattr'],
                     '-verify-machineinstrs']
            for name, tool, kind, output, tag in (
                    ('stock', 'buddy-llc', 'asm', 'stock.s', 'Buddy'),
                    ('object', 'buddy-llc', 'obj', 'native.o', 'Buddy'),
                    ('ruyi-assembly', 'ruyi-llc', 'asm', 'ruyi.s', 'Ruyi'),
                    ('ruyi-object', 'ruyi-llc', 'obj', 'ruyi.o', 'Ruyi')):
                log = dest / (name + '.log')
                if not log.is_file():
                    continue
                try:
                    args = shlex.split(read(log).splitlines()[0][2:])
                    expected = ['-filetype=' + kind, *flags]
                    allowed_tools = {info['tools'][tool]['path']}
                    if tool == 'buddy-llc' and 'toolchain' not in info:
                        allowed_tools.add(str(Path(info['environment']['BUDDY_BIN']) / tool))
                    if 'toolchain' in info:
                        command_tool(args, tool, info)
                    ir = (ruyi_input_path(item, dest, source=inputs)
                          if tag == 'Ruyi' else path / 'buddy.ll')
                    if (args[0] not in allowed_tools
                            or args[1:-3] != expected or args[-2] != '-o'
                            or not recorded_path(args[-3], ir, run)
                            or not recorded_path(args[-1], path / output, run)):
                        raise ValueError('Codegen command differs')
                except (OSError, ValueError, KeyError, IndexError) as exc:
                    errors.append(item['id'] + ': ' + tag + ': ' + name + ': ' + str(exc))
            for field in ('linked_leaf', 'native_state_scope', 'baseline_observation',
                          'state_differences', 'scalar_operand',
                          'primary_numeric_observation',
                          'writeback_address', 'numeric_assertion_verified', 'guard_failure',
                          'guard_assertion_verified', 'guest_exit_verified',
                          'operand_mismatch', 'readback_mismatch', 'kernel_boundary_mismatch',
                          'type_rejection', 'unsupported_type_observed',
                          'rejection_input_dataflow_verified', 'target_write_observed',
                          'measurement_complete', 'approximation', 'input_dataflow',
                          'target_dataflow', 'probe_path_verified', 'probe_readback',
                          'boundary', 'boundary_readback_mismatch', 'trap_preconditions_verified',
                          'trap_prefix', 'measurement_anomaly_verified', 'acc_readback_missing',
                          'memory_transaction_trace'):
                if field in saved['ame'] and saved['ame'][field] != actual.get(field):
                    errors.append(item['id'] + ': Buddy: stored ' + field + ' differs from evidence')
            if ('runtime_stage' in saved['ame'] and
                    saved['ame']['runtime_stage'] != actual.get('runtime_stage')):
                errors.append(item['id'] + ': AME: runtime stage evidence differs')
            features = dest / 'ruyi-features.log'
            if features.is_file():
                try:
                    if (sha(features) != info.get('ruyi_features_sha256')
                            or sha(features) != sha(run / 'environment/ruyi-features.log')):
                        raise ValueError('Ruyi feature evidence differs')
                except (OSError, ValueError) as exc:
                    errors.append(item['id'] + ': Ruyi: ' + str(exc))
                    actual['ruyi_codegen'] = {'status': 'OBLIGATION_FAILED', 'reason': str(exc)}
                    actual.setdefault('ruyi_execution', {}).update(
                        status='OBLIGATION_FAILED', reason=str(exc))
            if saved['ame'].get('ruyi_codegen') != actual.get('ruyi_codegen'):
                errors.append(item['id'] + ': Ruyi: independent object evidence differs')
            if 'gnu_toolchain' in frozen_lock(run, root):
                stored_cross = saved['ame'].get('ruyi_execution')
                actual_cross = actual.get('ruyi_execution')
                if independent_ruyi and isinstance(stored_cross, dict) and isinstance(actual_cross, dict):
                    stored_cross = {k: v for k, v in stored_cross.items() if k != 'buddy_profile_equal'}
                    actual_cross = {k: v for k, v in actual_cross.items() if k != 'buddy_profile_equal'}
                if stored_cross != actual_cross:
                    compilation_diff = not (isinstance(stored_cross, dict)
                                            and isinstance(actual_cross, dict))
                    if not compilation_diff:
                        old_stages = stored_cross.get('stage', {})
                        new_stages = actual_cross.get('stage', {})
                        compilation_diff = (
                            not isinstance(old_stages, dict)
                            or not isinstance(new_stages, dict)
                            or any(stored_cross.get(k) != actual_cross.get(k)
                                   for k in ('compilation_verified', 'linked_leaf'))
                            or {k: v for k, v in old_stages.items() if k != 'simulate'}
                            != {k: v for k, v in new_stages.items() if k != 'simulate'}
                            or stored_cross.get('status') == 'COMPILE_FAILED'
                            or actual_cross.get('status') == 'COMPILE_FAILED')
                    phase = 'compilation' if compilation_diff else 'execution'
                    errors.append(item['id'] + f': Ruyi: independent {phase} evidence differs')
            if saved['ame'].get('ruyi_assembly') != actual.get('ruyi_assembly'):
                errors.append(item['id'] + ': Ruyi: independent assembly evidence differs')
            if 'simulate' in stages:
                try:
                    raw = read(dest / 'simulate.log')
                    rc = stages['simulate']
                    if read(path / 'run.log') != raw + f'gem5_exit={rc}\n':
                        raise ValueError('Execution log differs from command output')
                except (OSError, ValueError) as exc:
                    errors.append(item['id'] + ': Buddy: ' + str(exc))
            if (saved['ame']['status'] != actual['status']
                    and saved['ame']['status'] != 'NOT_RUN'):
                errors.append(item['id'] + ': stored AME verdict differs from evidence')
                actual.update(status='OBLIGATION_FAILED')
            actual['observation_reason'] = actual.get('reason', '')
            if actual.get('ruyi_execution'):
                cross = actual['ruyi_execution']
                cross['observation_reason'] = cross.get('reason', '')
            buddy_controls_ok = helpers_ok and native_scalar_ok and buddy_helpers_ok
            ruyi_controls_ok = helpers_ok and native_scalar_ok and ruyi_helpers_ok
            if not buddy_controls_ok and 'simulate' in stages:
                actual.update(status='OBLIGATION_FAILED',
                              control_reason='Bound Buddy control evidence incomplete',
                              reason='Bound Buddy control evidence incomplete')
            actual['paired_profile_equal'] = None
            if 'simulate' in stages and saved['direct'].get('artifact'):
                try:
                    equal = paired_profile(attempt / saved['direct']['artifact'], path)
                    actual['paired_profile_equal'] = equal
                    if not equal:
                        actual['paired_profile_reason'] = 'Actual simulator configurations differ'
                except (ValueError, OSError, KeyError, TypeError) as exc:
                    actual['paired_profile_reason'] = str(exc)
            cross = actual.get('ruyi_execution', {})
            if 'simulate' in cross.get('stage', {}):
                cross['paired_profile_equal'] = None
                if saved['direct'].get('artifact'):
                    try:
                        equal = paired_profile(attempt / saved['direct']['artifact'],
                                               dest / 'ruyi-execution/evidence')
                        cross['paired_profile_equal'] = equal
                        if not equal:
                            cross['paired_profile_reason'] = (
                                'Actual simulator configurations differ')
                    except (ValueError, OSError, KeyError, TypeError) as exc:
                        cross['paired_profile_reason'] = str(exc)
            if 'simulate' in cross.get('stage', {}) and not ruyi_controls_ok:
                cross.update(status='OBLIGATION_FAILED',
                             control_reason='Bound Ruyi control evidence incomplete',
                             reason='Bound Ruyi control evidence incomplete')
            actual['controls_ok'] = buddy_controls_ok
            if cross:
                cross['controls_ok'] = ruyi_controls_ok
            actual['control_scope'] = {
                'shared_direct_isa_controls': 'VERIFIED' if helpers_ok else 'OBLIGATION_FAILED',
                'shared_native_runtime_scalar': 'VERIFIED' if native_scalar_ok else 'OBLIGATION_FAILED',
                'native_target_control_verdicts': native_controls,
                'direct_only_controls': sorted(set(item.get('controls', [])) - set(native_controls)),
                'native_matrix_helper_control': 'PARTIAL_TARGET_LEAF_COVERAGE',
            }
            if route_errors(errors, 'ame'):
                actual.update(status='OBLIGATION_FAILED', reason='Buddy evidence differs')
            if cross and route_errors(errors, 'ruyi'):
                cross.update(status='OBLIGATION_FAILED', reason='Ruyi evidence differs')
            saved['ame'] = actual
        elif item.get('ame') in ('paired', 'stock'):
            dest = attempt / 'ame'
            path = dest / 'evidence'
            for name in ('verify', 'lower', 'stock', 'build', 'simulate'):
                filename = f'{name}.log' if name in ('verify', 'lower') else f'{name}-command.log'
                if (dest / filename).is_file():
                    stages[name] = command_exit(dest / filename)
            if not stages or stages != saved['ame'].get('stage'):
                raise ValueError('AME stage log differs from recorded stages')
            if 'verify' not in stages or ('lower' in stages) != (stages['verify'] == 0):
                raise ValueError('AME stage sequence incomplete')
            if ('stock' in stages) != (stages.get('lower') == 0):
                raise ValueError('AME stock stage sequence incomplete')
            if item['ame'] == 'paired':
                if ('build' in stages) != (stages.get('lower') == 0):
                    raise ValueError('Bridge build stage sequence incomplete')
                if 'simulate' in stages and stages.get('build') != 0:
                    raise ValueError('Bridge simulate stage sequence incomplete')
            if 'lower' in stages and sha(path / 'input.mlir') != sha(inputs / 'input.mlir'):
                raise ValueError('AME source mismatch')
            if stages.get('lower') == 0:
                for name in ('lowered.mlir', 'buddy.ll', 'lower.log', 'translate.log', 'stock.log'):
                    if not (path / name).is_file():
                        raise ValueError('Missing AME artifact: ' + name)
            if stages.get('stock') == 0 and not (path / 'stock.s').stat().st_size:
                raise ValueError('Empty stock assembly')
            if stages.get('build') == 0:
                for name in ('input.txt', 'expected.txt'):
                    if sha(path / name) != sha(inputs / name):
                        raise ValueError('Bridge source mismatch: ' + name)
                for name in ('ztt.ll', 'case_data.h', 'build.log', 'program.dis', 'program.elf'):
                    if not (path / name).is_file():
                        raise ValueError('Missing bridge artifact: ' + name)
            actual = ame_evidence(item, inputs, dest, stages, root=root)
            actual['observation_reason'] = actual.get('reason', '')
            if 'simulate' in stages:
                missing = [name for name in ('target.log', 'm5out/exec.log')
                           if not (path / name).is_file()]
                if missing:
                    reason = 'Missing bridge artifact: ' + ', '.join(missing)
                    errors.append(item['id'] + ': AME: ' + reason)
                    actual.update(status='OBLIGATION_FAILED',
                                  reason=reason)
            if saved['ame']['status'] != actual['status']:
                errors.append(item['id'] + ': stored AME verdict differs from evidence')
                actual['status'] = 'OBLIGATION_FAILED'
            if item['ame'] == 'paired' and not helpers_ok and 'simulate' in stages:
                actual['status'] = 'OBLIGATION_FAILED'
                actual['control_reason'] = 'Bound control evidence incomplete'
                actual['reason'] = actual['control_reason']
            saved['ame'] = actual
    except (ValueError, OSError, KeyError, IndexError, TypeError) as exc:
        errors.append(item['id'] + ': AME: ' + str(exc))
        saved['ame'].update(status='OBLIGATION_FAILED', reason=str(exc),
                            verification_stage='historical_replay')
    executions = []
    direct = saved['direct']
    cross = saved['ame'].get('ruyi_execution', {})
    for execution in (direct, saved['ame'], cross):
        execution.pop('profile_identity', None)
    if direct.get('artifact') and (direct.get('trace_line')
            or direct.get('expected_target_trap') or direct.get('unexpected_target_trap')):
        executions.append(('direct', direct, attempt / direct['artifact'], True))
    if 'simulate' in saved['ame'].get('stage', {}):
        executions.append(('Buddy', saved['ame'], attempt / 'ame/evidence',
                           item.get('ame') == 'native'))
    if 'simulate' in cross.get('stage', {}):
        executions.append(('Ruyi', cross, attempt / 'ame/ruyi-execution/evidence', True))
    for tag, execution, path, readback in executions:
        try:
            config = comparable_profile(path, require_readback=readback)
            execution['profile_identity'] = hashlib.sha256(json.dumps(
                config, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
        except (ValueError, OSError, KeyError, TypeError) as exc:
            errors.append(item['id'] + ': ' + tag + ': actual simulator profile: ' + str(exc))
            execution.update(status='OBLIGATION_FAILED', reason=str(exc))
    for route, execution in (('direct', direct), ('ame', saved['ame']), ('ruyi', cross)):
        if not execution.get('profile_identity'):
            continue
        mismatched = [
            name for name, profiles in control_profiles.items()
            if (route == 'direct' or controls[name].get('ame') == 'native')
            and profiles[route] is not None
            and profiles[route] != execution['profile_identity']
        ]
        if mismatched:
            execution.setdefault('observation_reason', execution.get('reason', ''))
            detail = 'Bound control profile differs: ' + ', '.join(mismatched)
            control_reason = '; '.join(filter(None, (execution.get('control_reason'), detail)))
            execution.update(controls_ok=False, status='OBLIGATION_FAILED',
                             control_reason=control_reason, reason=detail)
    if direct['status'] == 'PASS' and (
            not direct.get('profile_identity') or not direct_dataflow_verified(item, direct)
            or route_errors(errors, 'direct')):
        direct.update(status='OBLIGATION_FAILED', reason='Complete Direct execution evidence not observed')
    for route, execution in (('ame', saved['ame']), ('ruyi', cross)):
        if execution.get('status') == 'PASS_NATIVE' and (
                not execution.get('profile_identity') or not native_pass_verified(execution)
                or route_errors(errors, route)):
            execution.update(status='OBLIGATION_FAILED', reason='Complete Native execution evidence not observed')
    for route, title, prefix, execution in (
            ('direct', 'Direct', 'direct', direct),
            ('ame', 'Buddy', 'ame', saved['ame']),
            ('ruyi', 'Ruyi', 'ame/ruyi-execution', cross)):
        if not execution or (route == 'ame' and item.get('ame') not in ('native', 'paired', 'stock')):
            continue
        if execution.get('controls_ok') is False:
            field = ('status' if route == 'direct' else
                     'buddy_status' if route == 'ame' else 'ruyi_status')
            dependencies = saved.get('controls', {})
            if not isinstance(dependencies, dict):
                dependencies = {}
            blocked = [entry.get('attempt') or name
                       for name, entry in dependencies.items()
                       if isinstance(entry, dict) and
                       (entry.get('status') != 'PASS' or
                        (field in entry and entry[field] != 'PASS'))]
            if not (direct_scalar_ok if route == 'direct' else native_scalar_ok):
                blocked.append(scalar_attempt or 'scalar control')
            record_stage_failure(
                execution, 'control_binding',
                execution.get('control_reason') or 'Bound route or scalar control failed',
                category='CONTROL_FAILURE', executed=bool(
                    execution.get('stage') or 'exit' in execution),
                blocked_by=blocked, actual=execution.get('control_scope'))
        relevant = route_errors(errors, route)
        if relevant:
            record_stage_failure(
                execution, 'evidence_integrity', '; '.join(relevant),
                category='EVIDENCE_INTEGRITY_FAILURE', evidence=[prefix + '/result.json'],
                actual=relevant)
        if execution.get('paired_profile_equal') is False:
            record_stage_failure(execution, 'profile_comparison',
                                 execution.get('paired_profile_reason') or
                                 'Actual simulator profiles differ',
                                 category='ENVIRONMENT_OR_PROVENANCE_FAILURE',
                                 evidence=[prefix + '/evidence/m5out/config.json'])
        attribute_route_failure(execution, title, prefix)
    return saved, errors


def csv_file(path, rows, fields):
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


STATUS_LABELS = {
    'PASS': 'Passed', 'PASS_BRIDGE_ONLY': 'PASS (bridge only)',
    'PASS_NATIVE': 'PASS (native AME)', 'OBJECT_OK': 'Object file',
    'COMPILE_FAILED': 'Compile failure',
    'COMPILE_FAILED_REVIEWED': 'Reviewed compile failure',
    'TARGET_MISSING': 'Target encoding missing',
    'FAIL_LOCALIZED': 'Localized failure observation',
    'FAIL_CONFIRMED': 'Reproduced failure observation',
    'OBLIGATION_FAILED': 'Failed registered obligation; see failure stage and check',
    'NOT_RUN': 'Not run', 'NOT_REACHED': 'Not reached',
    'TRAP_OBSERVED': 'Expected trap observed',
    'REVIEW_REQUIRED': 'Review required', 'EQUIVALENT_FOUND': 'Equivalent operation found',
    'NO_EQUIVALENT_FOUND': 'No equivalent operation',
    'MAPPING_GAP_REVIEWED': 'Mapping gap', 'MAPPING_GAP': 'Compilation incomplete',
    'ASSEMBLY_ONLY_REVIEWED': 'Assembly reviewed', 'ASSEMBLY_ONLY': 'Assembly generated',
    'NOT_APPLICABLE_CONTROL': '—', 'PARSE_OK': 'Parse OK',
    'LOWERED': 'Lowering', 'LLVM_IR_OK': 'LLVM IR',
    'ASSEMBLY_OK': 'Assembly', 'ELF_OK': 'ELF',
}


def label(value):
    return STATUS_LABELS.get(value, value)


def cell(value):
    return str(value).replace('|', r'\|').replace('\n', ' ')


def bits(values, width):
    if not isinstance(values, list):
        values = [values]
    mask = (1 << width) - 1
    return ' '.join(f'{(int(v, 0) if isinstance(v, str) else v) & mask:0{width // 4}x}'
                    for v in values)


def execution_path_error(value):
    """Reject inconsistent claimed execution proofs before rendering them."""
    if not value.get('probe_path_verified'):
        return ''
    executions = value.get('target_executions')
    if 'probe_instruction_count' in value:
        count = value['probe_instruction_count']
        if (type(count) is int and count > 0 and type(executions) is int
                and executions == 1):
            return ''
        return 'Generated probe record count or target execution count is invalid'
    state = value.get('native_state_scope', {})
    if (isinstance(state, dict) and state.get('raw_capture_verified') is True
            and primary_state_verified(
                state, require_preserved=False, allow_semantic_pending=True)
            and type(executions) is int and executions == state['target_executions']):
        return ''
    return 'Claimed execution path lacks a probe count or bound Primary evidence'


def execution_lines(value, expected, *, bridge=False, functional='', comparison=''):
    lines = ['Functional result: ' + functional] if functional else [
        'Raw observations only; no functional result published.']
    if comparison:
        lines.append('Frozen assertion comparison: ' + comparison
                     + (' (concrete case reference recomputed)' if functional else
                        ' (concrete functional reference not established)'))
    for key, title in (('pc', 'Target PC'), ('word', 'Machine word'),
                       ('trace_line', 'Execution trace')):
        if value.get(key):
            lines.append(f'- {title}: `{value[key]}`')
    if value.get('probe_path_verified'):
        error = execution_path_error(value)
        if error:
            lines.append('- Execution path evidence invalid: ' + error)
        elif 'probe_instruction_count' in value:
            lines.append(
                f'- Probe execution path: '
                f'{value["probe_instruction_count"]} dynamic records, '
                f'target executions {value["target_executions"]}')
        else:
            lines.append(
                '- Primary target execution path verified; '
                f'target executions {value["target_executions"]}')
    boundary = value.get('boundary', {})
    state = value.get('native_state_scope', {})
    if not isinstance(state, dict):
        state = {}
    pending = list(dict.fromkeys(
        boundary.get('pending_state', []) + state.get('pending_primary_contract', [])))
    if pending:
        lines.append('- Pending assertion contracts: ' + cell(pending))
    if state.get('primary_state_capture_verified') and pending:
        lines.append('- Primary state capture verified; full semantic contract not established.')
    if value.get('initial_profile_differences'):
        lines.append('- Initial profile differences: ' + cell(value['initial_profile_differences']))
    if value.get('initial_status_difference'):
        lines.append('- Initial status difference: ' + cell(value['initial_status_difference']))
    if value.get('operands'):
        lines.append('- Encoded operands: ' + ', '.join(
            f'{key}={number}' for key, number in value['operands'].items()))
    for helper in value.get('after_trace', []):
        lines.append(f'- Post-target helper: {helper["instruction"]}, PC={helper["pc"]}, '
                     f'Machine word={helper["word"]}')
    trap = value.get('unexpected_target_trap') or value.get('expected_target_trap')
    if trap:
        lines.append(f'- Trap: mcause={trap["cause"]}, PC={trap["pc"]}')
    missing = value.get('missing_expected_trap')
    if missing:
        lines.append(f'- Required trap absent: expected mcause={missing["cause"]}, '
                     f'PC={missing["pc"]}; normal probe return verified')
    actual = value.get('actual')
    if isinstance(actual, dict) and expected:
        lines += ['', 'Expected and actual values (hexadecimal, element order):', '',
                  '| Object | Expected | Actual |', '|---|---|---|']
        for name in dict.fromkeys([*expected, *actual]):
            want = expected.get(name)
            width = 32 if isinstance(want, list) else 64
            w = bits(want, width) if want is not None else '—'
            a = bits(actual[name], width) if name in actual else '—'
            if name == value.get('approximation', {}).get('output'):
                name += ' (mathematical reference, not an exact assertion)'
            elif name == 'amefflags' and value.get('approximation'):
                name += ' (non-NX bits only)'
            lines.append(f'| {name} | `{w}` | `{a}` |')
    elif bridge and isinstance(actual, list):
        lines += ['', '| Object | Expected (decimal) | Actual (decimal) |',
                  '|---|---|---|',
                  '| C | `' + ' '.join(map(str, expected)) + '` | `'
                  + ' '.join(map(str, actual)) + '` |']
    if value.get('approximation'):
        for key in ('absolute_errors', 'relative_errors', 'nonfinite_indices'):
            if key in value['approximation']:
                lines.append('- ' + key + ': ' + cell(value['approximation'][key]))
        if 'raw_differences' in value:
            lines.append('- raw_differences: ' + cell(value['raw_differences']))
        lines += ['', '- Finite inputs: elementwise representable steps from the FP32 RNE reference (not a specification ULP limit):'
                  + cell(value['approximation']['reference_step_distances']),
                  ('- Documented reference-step limit: ' +
                    str(value['approximation']['max_ulp'])
                    if value['approximation'].get('limit_documented') else
                    '- No independently reviewed numerical precision limit; measurement only.')]
    if value.get('type_rejection'):
        lines.append('- Type rejection: ' + cell(value['type_rejection']))
    if value.get('profile_identity'):
        lines.append('- Simulator profile SHA-256: ' + value['profile_identity'])
    if value.get('target_dataflow'):
        lines.append('- Direct target/readback trace: ' + value['target_dataflow'])
    if value.get('input_dataflow'):
        lines.append('- Direct initial operand trace: ' + cell(value['input_dataflow']))
    diff = value.get('differences', [])
    if diff:
        lines.append('')
        first = diff[0]
        lines.append(f'- Difference count: {len(diff)}')
        lines.append('- First difference: ' + cell(', '.join(f'{k}={v}' for k, v in first.items())))
    if diff or value.get('reason'):
        lines.append('')
    if value.get('reason') and value['status'] not in ('PASS', 'PASS_BRIDGE_ONLY', 'PASS_NATIVE'):
        lines.append('- Cause: ' + cell(value['reason']))
    return lines


def issue_lines(issue, *, localized):
    lines = []
    cause = 'Cause' if localized else 'Preliminary analysis'
    for field, title in (('origin', 'Recorded origin'), ('reviewer', 'Reviewer'),
                         ('source_location', 'Source location'), ('root_cause', cause),
                         ('excluded_helpers', 'Helper investigation'),
                         ('reproduction', 'Reproduction directory'), ('failure_attempts', 'Failure attempts'),
                         ('pass_attempts', 'Pass attempts'), ('incomplete_attempts', 'Incomplete attempts'),
                         ('related_issue', 'Related issue'), ('related_fix', 'Related fix'),
                         ('novelty', 'Novelty review')):
        if issue.get(field):
            lines.append(f'- {title}: {cell(issue[field])}')
    return lines


def native_address_verified(value):
    address = value.get('writeback_address', {}).get('status')
    return (address == 'VERIFIED' or address == 'NOT_APPLICABLE'
            and value.get('native_state_scope', {}).get('scope') == 'primary_probe')


def direct_dataflow_verified(item, value):
    if item['group'] != 'R4' and item.get('ame') != 'native':
        if not (value.get('probe_path_verified') is True
                and not execution_path_error(value)
                and value.get('word')
                and value.get('word') == value.get('expected_word')
                and value.get('trace_line')
                and value.get('observation_complete') is True):
            return False
        if item['kind'] in ('highest-m', 'unsupported-zero-type'):
            boundary = value.get('boundary', {})
            return bool(boundary.get('initial_verified') is True
                        and not boundary.get('missing')
                        and not boundary.get('observer_differences')
                        and not value.get('boundary_readback_mismatch')
                        and value.get('input_dataflow', {}).get('status') == 'VERIFIED')
        # Direct-only typed-memory controls have the original checked probe
        # path and independent byte/readback oracle, not a physical capture.
        return True
    return (value.get('input_dataflow', {}).get('status') == 'VERIFIED'
            and (bool(value.get('probe_path_verified')) if r4_contract(item) == 'special'
                 else value.get('target_dataflow') == 'VERIFIED'))


def native_primary_bound(value, *, allow_semantic_pending=False,
                         allow_measurement_partial=False):
    state = value.get('native_state_scope', {})
    boundary = value.get('boundary', {})
    # Only a rechecked Primary probe can satisfy the current gate. A second
    # ELF is diagnostic evidence, never an additional mandatory PASS input.
    return bool(primary_state_verified(
                    state, require_preserved=False,
                    allow_semantic_pending=allow_semantic_pending)
                and not state.get('primary_auxiliary_conflict')
                and not value.get('kernel_boundary_mismatch')
                and value.get('dataflow_verified')
                and (value.get('observation_complete')
                     or (allow_measurement_partial
                         and (value.get('measurement_anomaly_verified') is True
                              or value.get('state_differences'))
                         and value.get('approximation', {}).get(
                             'numeric_observation_complete') is True))
                and value.get('probe_path_verified') is True
                and value.get('target_executions') == 1
                and value.get('pc') == state.get('primary_target_pc')
                and value.get('word') == state.get('target_word')
                and value.get('operands') == state.get('target_fields')
                and value.get('trace_line') == state.get('target_trace_line')
                and boundary.get('before') == state.get('state_before')
                and boundary.get('after') == state.get('state_after')
                and boundary.get('initial_verified') is True
                and not boundary.get('missing')
                and not boundary.get('observer_differences')
                and not boundary.get('cleanup_differences')
                and (not boundary.get('pending_state')
                     or (allow_semantic_pending
                         and set(boundary['pending_state']) <= {
                             'amefflags.NV', 'amefflags.NX'}
                         and state.get('primary_state_capture_verified') is True)))


def native_pass_verified(value):
    state = value.get('native_state_scope', {})
    boundary = value.get('boundary', {})
    memory = value.get('memory_transaction_trace') is not None
    transactions = state.get('memory_transactions')
    return (native_primary_bound(value)
            and not native_writeback_bound(value)
            and not failure_observed(value.get('baseline_observation', {}))
            and (not memory or (isinstance(transactions, dict)
                                and transactions.get('status') == 'VERIFIED'))
            and primary_state_verified(state)
            and not boundary.get('state_differences')
            and not value.get('state_differences')
            and not state.get('state_differences')
            and not value.get('differences')
            and native_address_verified(value)
            and state.get('target_state_preservation') == 'VERIFIED')


def native_writeback_bound(value):
    """Validate a rechecked output-path failure, not a normal PASS proof."""
    state = value.get('native_state_scope', {})
    address = value.get('writeback_address', {})
    kind = state.get('writeback_failure_kind')
    return bool(
        state.get('writeback_failure_bound') is True
        and state.get('raw_capture_verified') is True
        and primary_state_verified(
            state, require_preserved=False, allow_semantic_pending=True)
        and (value.get('boundary', {}).get('initial_verified') is True
             if value.get('observation_contract') == 'special_boundary' else
             state.get('initial_verified') is True and state.get('cleanup_verified') is True)
        and not state.get('failed_stage')
        and not state.get('primary_auxiliary_conflict')
        and not value.get('framework_error')
        and value.get('input_dataflow', {}).get('status') == 'VERIFIED'
        and state.get('target_executions') == 1
        and state.get('primary_target_pc') == value.get('pc')
        and state.get('target_word') == value.get('word')
        and state.get('target_fields') == value.get('operands')
        and value.get('trace_line')
        and state.get('target_trace_line') == value.get('trace_line')
        and state.get('lifecycle_status') in (
            'RAW_BOUNDARIES_OBSERVED', 'RAW_MEMORY_BOUNDARIES_OBSERVED')
        and ((kind == 'WRITEBACK_FAILURE' and address.get('status') == 'FAILED')
             or (kind == 'GUARD_FAILURE' and value.get('guard_assertion_verified') is True)))


def native_trap_bound(value):
    """A rechecked target fault does not require a normal return/readback."""
    state = value.get('native_state_scope', {})
    trap = value.get('unexpected_target_trap', {})
    return bool(value.get('trap_preconditions_verified')
                and not value.get('framework_error')
                and state.get('raw_capture_verified') is True
                and state.get('trap_target_bound') is True
                and state.get('lifecycle_status') == 'RAW_ABNORMAL_LIFECYCLE_OBSERVED'
                and state.get('execute_return', {}).get('fault_pointer', 0) > 0
                and state.get('primary_target_pc') == trap.get('pc') == value.get('pc')
                and state.get('target_word') == value.get('word')
                and state.get('target_fields') == value.get('operands'))


def functional_result(run, item, attempt, observed, route, errors):
    """Return an actual functional result, or no result for incomplete evidence."""
    if (attempt is None or route_errors(errors, route)
            or execution_path_error(observed)
            or observed.get('controls_ok') is not True
            or not observed.get('profile_identity')
            or observed.get('framework_error')):
        return ''
    measurement = item.get('reference') == 'f32_measurement'
    approximation = observed.get('approximation', {})
    exact_or_bounded = not measurement or (
        approximation.get('limit_documented') is True
        and approximation.get('precision_status') == 'WITHIN_DOCUMENTED_LIMIT'
        and approximation.get('flags_status') == 'VERIFIED')
    if route != 'direct' and (
            observed.get('paired_profile_equal') is not True
            or observed.get('compilation_verified') is not True):
        return ''
    abnormal = abnormal_observation(observed, route)
    if abnormal:
        if abnormal[0] == 'MISSING_EXPECTED_TRAP' and route == 'direct':
            return 'FAIL'
        if abnormal[0] == 'TARGET_TRAP':
            if route == 'direct' or native_trap_bound(observed):
                return 'FAIL'
        elif abnormal[0] in ('WRITEBACK_FAILURE', 'GUARD_FAILURE'):
            if route == 'direct' or native_writeback_bound(observed):
                return 'FAIL'
    complete = observed.get('observation_complete')
    if not complete and not (
            measurement and (observed.get('measurement_anomaly_verified') is True
                             or observed.get('state_differences'))
            and approximation.get('numeric_observation_complete') is True):
        return ''
    if route == 'direct':
        if not direct_dataflow_verified(item, observed):
            return ''
        if (complete and exact_or_bounded and observed.get('status') == 'PASS'
                and (observed.get('trace_line') or observed.get('expected_target_trap'))):
            return 'PASS'
    else:
        if item.get('ame') == 'native':
            if not native_primary_bound(observed, allow_semantic_pending=True,
                                        allow_measurement_partial=measurement):
                return ''
            if (complete and exact_or_bounded and observed.get('status') == 'PASS_NATIVE'
                    and native_pass_verified(observed)):
                return 'PASS'
        elif (complete and exact_or_bounded and observed.get('status') == 'PASS_BRIDGE_ONLY'
              and observed.get('dataflow_verified')):
            return 'PASS'
    # A numerical error limit is not established for finite measurements.
    # An independently checked state mismatch can still disprove an assertion.
    if measurement:
        boundary = observed.get('boundary', {})
        if observed.get('measurement_anomaly_verified'):
            if (not boundary.get('initial_verified') or boundary.get('missing')
                    or boundary.get('observer_differences')
                    or observed.get('boundary_readback_mismatch')):
                return ''
            if route == 'direct':
                if (observed.get('exit') in (0, 1)
                        and observed.get('probe_path_verified') is True
                        and observed.get('word') == observed.get('expected_word')
                        and observed.get('input_dataflow', {}).get('status') == 'VERIFIED'
                        and observed.get('differences')):
                    return 'FAIL'
            elif (native_failure_observation(observed)
                  and failure_candidate(run, attempt, {route: observed}, route)):
                return 'FAIL'
            return ''
        if (not observed.get('state_differences')
                or not boundary.get('initial_verified') or boundary.get('missing')
                or boundary.get('observer_differences')
                or observed.get('boundary_readback_mismatch')):
            return ''
        if route == 'direct':
            if (observed.get('exit') not in (0, 1)
                    or not observed.get('probe_path_verified')
                    or observed.get('word') != observed.get('expected_word')):
                return ''
        else:
            signature = native_failure_observation(observed)
            if not signature or signature[0] != 'STATE_FAILURE':
                return ''
    if failure_candidate(run, attempt, {route: observed}, route):
        return 'FAIL'
    return ''


def failure_assertions(run, item, attempt, observed, route, errors):
    """Extract individual mismatches from independently bound channels."""
    if functional_result(run, item, attempt, observed, route, errors) != 'FAIL':
        return []
    abnormal = abnormal_observation(observed, route)
    if abnormal:
        if route == 'direct' and item.get('kind') == 'ownership-trap':
            if abnormal[0] in ('TARGET_TRAP', 'MISSING_EXPECTED_TRAP'):
                case = load(attempt / 'input/case.json')
                expected = case.get('expect_trap')
                if isinstance(expected, str):
                    expected = int(expected, 0)
                if type(expected) is int:
                    return [('trap_cause_only', {
                        'expected': expected,
                        'actual': (abnormal[2] if abnormal[0] == 'TARGET_TRAP'
                                   else 'MISSING'),
                        'signature': abnormal})]
        return [('abnormal', {'signature': abnormal})]
    numeric, state = [], []
    if route == 'direct':
        # The official checker reports only the first mismatch per array.
        # Validate that field's checker assertion once; the other words
        # must come from the same independently rechecked ACTUAL/readback.
        case = load(attempt / 'input/case.json')
        from .verification import differences
        actual = observed.get('actual', {})
        measured = observed.get('measurement_anomaly_verified') is True
        rejection = observed.get('type_rejection', {}).get('status') == 'VIOLATION'
        raw = differences(case['expect'], actual) if actual else []
        candidates = observed.get('differences', [])
        if not rejection:
            groups = {}
            for diff in candidates:
                if (diff in raw or (measured and diff.get('name') == 'amefflags'
                                    and actual.get('amefflags') == [diff.get('actual')])):
                    groups.setdefault(diff.get('name'), []).append(diff)
            for name, entries in groups.items():
                approximation = observed.get('approximation', {})
                measured_field = measured and (
                    name == approximation.get('output') or
                    (name == 'amefflags' and approximation.get('flags_status') == 'FAILED'))
                isolated = dict(observed, differences=entries, state_differences=[],
                                measurement_anomaly_verified=measured_field)
                if functional_result(run, item, attempt, isolated, route, errors) == 'FAIL':
                    numeric.extend(entries)
        else:
            # Rejection preservation is not the ordinary numeric oracle.
            isolated = dict(observed, state_differences=[])
            if functional_result(run, item, attempt, isolated, route, errors) == 'FAIL':
                numeric = candidates
        isolated = dict(observed, differences=[], numeric_assertion_verified=False,
                        measurement_anomaly_verified=False)
        if functional_result(run, item, attempt, isolated, route, errors) == 'FAIL':
            state = observed.get('state_differences', [])
    elif observed.get('route') == 'OFFICIAL_BRIDGE':
        numeric = observed.get('differences', [])
    else:
        signature = native_failure_observation(observed)
        if signature and signature[0] == 'STATE_FAILURE':
            state, numeric = signature[2:4]
        elif signature and signature[0] == 'FUNCTIONAL_FAILURE':
            numeric = signature[2]
    mask = failure_flag_mask(observed)
    assertions = []
    for channel, entries in (('numeric', numeric), ('state', state)):
        for entry in normalized_failure_differences(entries or [], mask):
            if ('expected' not in entry or 'actual' not in entry
                    or entry['expected'] == entry['actual']
                    or entry['actual'] is None or entry.get('reason')):
                continue
            want, got = entry['expected'], entry['actual']
            if channel == 'state':
                entry.setdefault('state_view', 'logical_boundary' if route == 'direct'
                                 else 'raw_primary')
            if (entry.get('name') == 'amefflags'
                    and type(want) is int and type(got) is int
                    and 0 <= want <= 31 and 0 <= got <= 31):
                for bit in (1, 2, 4, 8, 16):
                    if (want ^ got) & bit:
                        assertions.append((channel, dict(
                            entry, bit_mask=bit, expected=want & bit, actual=got & bit)))
            elif (channel == 'state' and isinstance(want, list)
                  and isinstance(got, list) and len(want) == len(got)
                  and all(type(word) is int for word in want + got)):
                # These are already validated architectural objects, not
                # arbitrary raw-storage bytes or an incomplete output shape.
                for index, (a, b) in enumerate(zip(want, got)):
                    if a != b:
                        assertions.append((channel, dict(
                            entry, element_index=index, expected=a, actual=b)))
            else:
                assertions.append((channel, entry))
    return assertions


def assertion_history(rows, attempts):
    """Count comparable observations without upgrading partial proof to PASS."""
    def route_key(row):
        return tuple(row[k] for k in ('id', 'route', 'profile_identity', 'word'))

    def assertion_key(row, *, ignore_expected=False):
        detail = json.loads(row['assertion'])
        detail.pop('actual', None)
        if ignore_expected:
            detail.pop('expected', None)
        if row['channel'] == 'trap_cause_only':
            # Each observation already binds its actual target PC. Absolute
            # addresses may differ between linked programs.
            detail = {'expected': detail['expected']}
        return (*route_key(row), row['channel'],
                json.dumps(detail, sort_keys=True, separators=(',', ':')))

    records = {}
    object_attempts = {}
    bound_fields = set()
    for row in rows:
        records.setdefault(assertion_key(row), {}).setdefault(
            row['attempt'], set()).add((row['result'], row['assertion']))
        detail = json.loads(row['assertion'])
        if row['result'] == 'FAIL' and row['channel'] in ('numeric', 'state'):
            object_attempts.setdefault(
                assertion_key(row, ignore_expected=True), set()).add(row['attempt'])
            bound_fields.add((*route_key(row), row['attempt'], row['channel'],
                              detail.get('name'), detail.get('state_view')))
    candidates = {}
    for attempt in attempts:
        candidates.setdefault((attempt['id'], attempt['route']), {})[
            attempt['attempt']] = attempt
    for row in rows:
        key = assertion_key(row)
        detail = json.loads(row['assertion'])
        current = records[key]
        repeated = passed = other = incomplete = incomparable = 0
        for path, attempt in candidates.get((row['id'], row['route']), {}).items():
            if path in current:
                values = current[path]
                if (row['result'], row['assertion']) in values:
                    repeated += 1
                elif any(status == 'PASS' for status, _ in values):
                    passed += 1
                else:
                    other += 1
                continue
            if any(attempt.get(k) and attempt[k] != row[k]
                   for k in ('profile_identity', 'word')):
                incomparable += 1
                continue
            if route_key(attempt) != route_key(row):
                incomplete += 1
                continue
            if (row['channel'] in ('numeric', 'state')
                    and path in object_attempts.get(
                        assertion_key(row, ignore_expected=True), ())):
                # This attempt has a bound mismatch for the same object but
                # a different expected value. It is not a success.
                incomparable += 1
                continue
            observed = attempt['observation']
            # A complete functional PASS or another bound mismatch in the
            # same field permits comparing a concrete observed value. Do
            # not infer a PASS for a different, unbound object.
            name = detail.get('name')
            view = detail.get('state_view')
            field_bound = (*route_key(row), path, row['channel'], name, view) in bound_fields
            checked_fields = attempt.get('bound_fields', {})
            field_bound = field_bound or name in checked_fields.get(
                view if row['channel'] == 'state' else row['channel'], ())
            if ('expected' not in detail or not (
                    attempt['functional'] == 'PASS'
                    or field_bound)):
                incomplete += 1
                continue
            # Finite approximation errors are not exact finite-value
            # assertions. A different finite output cannot imply an exact
            # PASS in the absence of a verified precision contract.
            approximation = observed.get('approximation', {})
            if (row['channel'] == 'numeric' and approximation
                    and name == approximation.get('output')):
                distances = approximation.get('reference_step_distances', [])
                index = detail.get('index', 0)
                limit = approximation.get('max_ulp')
                if (field_bound or attempt['functional'] == 'PASS') and (
                        approximation.get('limit_documented') is True
                        and type(limit) is int and 0 <= index < len(distances)
                        and distances[index] is not None
                        and distances[index] <= limit):
                    passed += 1
                else:
                    incomplete += 1
                continue
            expected = detail['expected']
            if row['channel'] == 'numeric':
                actual = observed.get('actual')
                if isinstance(actual, dict):
                    actual = actual.get(name)
                index = detail.get('index', 0)
                value = (actual[index] if isinstance(actual, list)
                         and 0 <= index < len(actual) else None)
            elif row['channel'] == 'state':
                if view == 'memory_initiate' or name.startswith('memory.'):
                    incomplete += 1
                    continue
                if view == 'raw_primary':
                    scope = observed.get('native_state_scope', {})
                    own_expected = scope.get('raw_state_expected', {}).get(name)
                    value = scope.get('raw_state_after',
                                      scope.get('state_after', {})).get(name)
                else:
                    checked = observed.get('boundary', {}).get(
                        'state_assertions', {}).get(name, {})
                    own_expected = checked.get('expected')
                    value = checked.get('actual')
                if 'element_index' in detail:
                    index = detail['element_index']
                    if not (isinstance(own_expected, list) and isinstance(value, list)
                            and 0 <= index < len(own_expected) and index < len(value)):
                        incomplete += 1
                        continue
                    own_expected, value = own_expected[index], value[index]
                if own_expected is None:
                    incomplete += 1
                    continue
                if 'bit_mask' in detail and type(own_expected) is int:
                    own_expected &= detail['bit_mask']
                if own_expected != expected:
                    incomparable += 1
                    continue
            else:
                value = None
            if name == 'amefflags' and type(value) is int and not 0 <= value <= 31:
                value = None
            if row['channel'] == 'numeric' and name == 'amefflags' and approximation:
                own_expected = approximation.get('expected_amefflags')
                if type(own_expected) is not int:
                    incomplete += 1
                    continue
                if 'bit_mask' in detail:
                    own_expected &= detail['bit_mask']
                if own_expected != expected:
                    incomparable += 1
                    continue
            if 'bit_mask' in detail and type(value) is int:
                if failure_flag_mask(observed) & detail['bit_mask']:
                    value = None
                else:
                    value &= detail['bit_mask']
            if value is not None and value == expected:
                passed += 1
            else:
                incomplete += 1
        row.update(observations=repeated, pass_attempts=passed,
                   other_mismatch_attempts=other, incomplete_attempts=incomplete,
                   incomparable_attempts=incomparable,
                   repeated_mismatch=int(row['result'] == 'FAIL'
                                         and repeated >= row['required_attempts']),
                   conflicting_history=int(bool(passed or other)))
    return rows



def logical_assertion_object(case, observed, channel, detail):
    """Name a shared logical assertion only when its frozen operand is known."""
    if channel == 'trap_cause_only':
        return 'target.trap.cause'
    if channel not in ('numeric', 'state'):
        return ''
    name = detail.get('name')
    fields = case.get('fields', {})
    operands = observed.get('operands', {})
    view = detail.get('state_view')
    if channel == 'numeric' and name is None:
        name = 'm3' if 'acc' in fields else f"m{fields.get('md')}"
    if view == 'raw_primary':
        if detail.get('assertion_scope') == 'target_data':
            if 'acc' in fields and 'acc' in operands and name == f"acc{operands['acc']}":
                name = 'm3'
            elif 'md' in fields and 'md' in operands and name == f"m{operands['md']}":
                name = f"m{fields['md']}"
            else:
                return ''
        elif name not in ('amefflags', 'amexsat'):
            return ''
    elif view == 'memory_initiate':
        return ''
    expected = case.get('expect', {}).get(name)
    index = detail.get('element_index', detail.get('index', 0))
    if isinstance(expected, list):
        if not 0 <= index < len(expected):
            return ''
        expected = expected[index] & 0xffffffff
        want = detail.get('expected')
        if type(want) is not int or want & 0xffffffff != expected:
            return ''
        return f'{name}[{index}]'
    if type(expected) is int:
        if 'bit_mask' in detail:
            bit = detail['bit_mask']
            return f'{name}.bit{bit.bit_length() - 1}' if (
                expected & bit == detail.get('expected')) else ''
        if expected == detail.get('expected'):
            return name
    return ''


def attempt_outcomes(run, item, attempt, value, errors, *, contract_ok,
                     independent_input, profile_pending, comparisons=None,
                     trap_reference=False, assertions=None, assertion_attempts=None):
    """Publish only comparisons with a recomputed concrete case reference."""
    functional = {}
    compiled = {}
    direct, ame = value['direct'], value['ame']
    cross = ame.get('ruyi_execution', {})
    for title, route, observed in (
            ('Direct', 'direct', direct), ('Buddy', 'ame', ame),
            ('Ruyi', 'ruyi', cross)):
        if (route in profile_pending
                or (route == 'ruyi' and not independent_input)
                or (route == 'ame' and item.get('ame') not in ('native', 'paired'))):
            if (assertion_attempts is not None and attempt is not None
                    and (route == 'direct' or item.get('ame') in ('native', 'paired'))):
                assertion_attempts.append({
                    'id': item['id'], 'attempt': attempt.relative_to(run).as_posix(),
                    'route': title, 'profile_identity': None, 'word': None,
                    'functional': '', 'observation': {}})
            continue
        outcome = functional_result(run, item, attempt, observed, route, errors)
        if outcome:
            if comparisons is not None:
                comparisons[title] = outcome
            if contract_ok:
                functional[title] = outcome
            elif trap_reference and route == 'direct' and outcome == 'FAIL':
                trap = abnormal_observation(observed, route)
                if trap and ((trap[0] == 'TARGET_TRAP' and trap[2] != 2)
                             or (trap[0] == 'MISSING_EXPECTED_TRAP' and trap[2] == 2)):
                    functional[title] = outcome
        if assertion_attempts is not None and attempt is not None:
            bound_fields = {}
            if contract_ok and outcome and not abnormal_observation(observed, route):
                actual = observed.get('actual')
                traced = observed.get('probe_readback', {})
                if isinstance(actual, dict):
                    bound_fields['numeric'] = [
                        name for name, words in traced.items()
                        if name in actual and actual[name] == words]
                    if route == 'direct' and observed.get('target_dataflow') == 'VERIFIED':
                        case = load(attempt / 'input/case.json')
                        fields = case['fields']
                        name = 'm3' if 'acc' in fields else f"m{fields.get('md')}"
                        if name in actual:
                            bound_fields['numeric'].append(name)
                state = observed.get('native_state_scope', {})
                if route != 'direct' and native_primary_bound(
                        observed, allow_semantic_pending=True,
                        allow_measurement_partial=True):
                    bound_fields['raw_primary'] = state.get('matched_state_objects', [])
            assertion_attempts.append({
                'id': item['id'], 'attempt': attempt.relative_to(run).as_posix(),
                'route': title, 'profile_identity': observed.get('profile_identity'),
                'word': observed.get('word'), 'functional': functional.get(title, ''),
                'bound_fields': bound_fields,
                'observation': observed if contract_ok and not route_errors(errors, route)
                else {}})
        if assertions is not None and attempt is not None:
            established = []
            if functional.get(title) == 'FAIL':
                established.extend((channel, detail, 'FAIL') for channel, detail in
                                   failure_assertions(run, item, attempt, observed,
                                                      route, errors))
            if ((contract_ok or trap_reference) and route == 'direct'
                    and not route_errors(errors, route)
                    and direct_trap_cause_observed(observed)):
                cause = observed['expected_target_trap']['cause']
                established.append(('trap_cause_only', {
                    'expected': cause, 'actual': cause}, 'PASS'))
            for channel, detail, result in established:
                case = (load(attempt / 'input/case.json')
                        if channel in ('numeric', 'state') else {})
                logical = logical_assertion_object(case, observed, channel, detail)
                assertions.append({
                    'id': item['id'], 'attempt': attempt.relative_to(run).as_posix(),
                    'route': title, 'profile_identity': observed['profile_identity'],
                    'word': observed.get('word', ''), 'channel': channel,
                    'logical_object': logical,
                    'assertion': json.dumps(detail, sort_keys=True, separators=(',', ':')),
                    'result': result, 'required_attempts': required_attempts(item)})
    if not route_errors(errors, 'ame', compilation=True):
        if (ame.get('last_successful_stage') == 'ELF_OK'
                and ame.get('compilation_verified') is True):
            compiled['Buddy'] = 'PASS'
        elif compile_observation(ame):
            compiled['Buddy'] = 'FAIL'
    if independent_input and not route_errors(errors, 'ruyi', compilation=True):
        if (ame.get('ruyi_codegen', {}).get('status') == 'OBJECT_OK'
                and ame.get('ruyi_assembly', {}).get('status') == 'ASSEMBLY_OK'
                and cross.get('compilation_verified') is True):
            compiled['Ruyi'] = 'PASS'
        elif any(s[0] == 'COMPILE_FAILED' for s in ruyi_compile_observations(ame)):
            compiled['Ruyi'] = 'FAIL'
    return functional, compiled


def final_acceptance(item, row, direct, ame, errors, obligations, environment_ok,
                     *, functional=None, compiled=None, comparisons=None,
                     review_ok=False, measurement_allowed=True):
    """Settle a registered case without inventing execution or bug evidence."""
    reasons = list(obligations)
    functional = functional or {}
    compiled = compiled or {}
    comparisons = comparisons or {}
    cross = ame.get('ruyi_execution', {})
    required = item.get('ame') in ('native', 'paired', 'stock')
    native = item.get('ame') == 'native'
    control = item['group'] == 'controls'

    def verdict(ok, stage, observed=None, explanation=''):
        if ok:
            return 'PASS'
        observed = observed or {}
        failures = observed.get('failure_details', [])
        details = [f"{entry['stage']} [{entry['object']}]: {entry['reason']}"
                   for entry in failures]
        path_error = execution_path_error(observed)
        if path_error:
            details.append(path_error)
        if not details:
            details = [observed.get('primary_observation_reason'),
                       observed.get('observation_reason'), observed.get('reason'),
                       observed.get('control_reason')]
        details = [detail for detail in dict.fromkeys(details) if detail]
        if not details:
            details = [explanation or observed.get('status') or 'Required evidence missing']
        reasons.extend(stage + ': ' + detail for detail in details)
        return 'FAIL'

    direct_pass = (environment_ok and row['direct'] == 'PASS'
                   and not execution_path_error(direct)
                   and not route_errors(errors, 'direct'))
    result = {key: row[key] for key in (
        'group', 'section', 'instruction', 'case', 'id', 'mapping', 'evidence',
        'executed', 'buddy_executed', 'ruyi_executed', 'pc', 'word')}
    result['direct'] = verdict(direct_pass, 'Direct execution', direct,
                               'Required execution or evidence missing')
    result.update(buddy_compile='', buddy_execution='',
                  ruyi_compile='', ruyi_execution='')
    if required:
        buddy_compile = (not route_errors(errors, 'ame', compilation=True)
                         and row['ame_compile'] == 'ELF_OK'
                         and bool(row['buddy_object'])
                         and ame.get('compilation_verified') is True)
        if item.get('ame') == 'paired':
            buddy_compile = (not route_errors(errors, 'ame', compilation=True)
                             and row['ame_compile'] == 'ELF_OK')
        result['buddy_compile'] = verdict(
            environment_ok and buddy_compile, 'Buddy compilation',
            explanation=ame.get('first_error') or 'Linked target not verified')
        expected = 'PASS_NATIVE' if native else 'PASS_BRIDGE_ONLY'
        result['buddy_execution'] = verdict(
            environment_ok and buddy_compile and row['ame_execution'] == expected
            and not route_errors(errors, 'ame')
            and not execution_path_error(ame)
            and (not native or native_pass_verified(ame)), 'Buddy execution', ame)
    if cross_required(item):
        ruyi_compile = (not route_errors(errors, 'ruyi', compilation=True)
                        and independent_ruyi_input(ame)
                        and row['ruyi_codegen'] == 'OBJECT_OK'
                        and row['ruyi_assembly'] == 'ASSEMBLY_OK'
                        and cross.get('compilation_verified') is True)
        result['ruyi_compile'] = verdict(
            environment_ok and ruyi_compile, 'Ruyi compilation',
            explanation=('Independent Ruyi input not established'
                         if not independent_ruyi_input(ame) else
                         (cross.get('reason') if cross.get('status') == 'COMPILE_FAILED'
                          else ame.get('ruyi_codegen', {}).get('reason'))
                         or 'Linked target not verified'))
        result['ruyi_execution'] = verdict(
            environment_ok and ruyi_compile and row['ruyi_verdict'] == 'PASS_NATIVE'
            and not route_errors(errors, 'ruyi')
            and not execution_path_error(cross)
            and native_pass_verified(cross), 'Ruyi execution', cross)
    if not control:
        mapping_ok = (row['mapping'] in ('EQUIVALENT_FOUND', 'COMPILE_FAILED_REVIEWED')
                      if required else row['mapping'] == 'NO_EQUIVALENT_FOUND')
        if not mapping_ok:
            reasons.append('Required mapping investigation not verified')
    if not environment_ok:
        reasons.append('Actual execution environment or history not verified')
    # Observations are not root-cause findings. Keep their scope and all
    # independently rechecked discrepancies, including auxiliary-only state.
    kinds = []
    observations = {}
    technical_complete = environment_ok and not errors
    routes = (
        ('Direct', direct, row['direct'], result['direct']),
        ('Buddy', ame, row['ame_execution'], result['buddy_execution']),
        ('Ruyi', cross, row['ruyi_verdict'], result['ruyi_execution']),
    )
    for name, observed, status, verdict_value in routes:
        if not verdict_value:
            continue
        state = observed.get('native_state_scope', {})
        if not isinstance(state, dict):
            state = {}
        detail = {key: observed[key] for key in (
            'primary_observation_reason', 'observation_reason', 'reason',
            'failed_stage', 'first_error', 'stage_errors', 'failure_details',
            'baseline_observation', 'control_reason', 'controls_ok',
            'profile_identity', 'pc', 'word', 'observation_complete',
            'primary_numeric_observation', 'dataflow_verified',
            'numeric_assertion_verified', 'differences',
            'raw_differences', 'state_differences', 'unexpected_target_trap',
            'missing_expected_trap', 'guard_failure', 'writeback_address', 'type_rejection',
            'approximation', 'kernel_boundary_mismatch', 'readback_mismatch',
            'operand_mismatch', 'boundary_readback_mismatch', 'input_dataflow',
            'memory_transaction_trace', 'initial_profile_differences',
            'initial_status_difference',
        ) if key in observed}
        path_error = execution_path_error(observed)
        if path_error:
            detail['execution_path_error'] = path_error
        boundary = observed.get('boundary', {})
        if boundary:
            detail['boundary_checks'] = {
                key: boundary[key] for key in (
                    'initial_verified', 'missing', 'pending_state',
                    'initial_differences', 'observer_differences',
                    'cleanup_differences', 'state_differences') if key in boundary}
        if state:
            detail['state_scope'] = state.get('observation_scope', state.get('scope'))
            if state.get('state_differences'):
                detail['state_scope_differences'] = state['state_differences']
            if state.get('observation_reason'):
                detail['state_observation_reason'] = state['observation_reason']
            for key in ('lifecycle_status', 'target_lifecycle', 'guest_output_difference',
                        'writeback_failure_bound', 'writeback_failure_kind',
                        'execute_return', 'commit_return',
                        'raw_unreviewed_scope', 'raw_unreviewed_changes',
                        'raw_post_execute_changes', 'ownership_observation',
                        'primary_state_capture_verified', 'raw_capture_verified',
                        'matched_state_objects', 'amefflags_checked_mask',
                        'pending_primary_contract', 'memory_transactions',
                        'memory_faults', 'memory_initiate_differences',
                        'memory_interstage_changes', 'raw_readback_difference',
                        'captured_artifacts', 'trap_target_bound',
                        'trap_pre_return_differences', 'trap_pre_return_unreviewed'):
                if key in state:
                    detail[key] = state[key]
        if name != 'Direct' and native and 'simulate' in observed.get('stage', {}):
            missing = primary_state_missing(state, require_preserved=False)
            detail['primary_requirements_unsatisfied'] = primary_state_missing(state)
            if missing:
                reasons.append(name + ' Primary evidence: ' + ', '.join(missing))
                kinds.append('EVIDENCE_OR_REFERENCE')
        actual_result = functional.get(name, '')
        complete = actual_result == 'PASS'
        measurement = item.get('reference') == 'f32_measurement'
        if actual_result == 'FAIL' or (measurement and observed.get('measurement_complete')):
            # A partial or trap-cause-only mismatch remains a useful finding,
            # but is not proof that all required observations are available.
            complete = (observed.get('observation_complete') is True
                        and not abnormal_observation(observed, {
                            'Direct': 'direct', 'Buddy': 'ame', 'Ruyi': 'ruyi'}[name])
                        and not boundary.get('missing')
                        and (not boundary.get('pending_state') or (measurement and
                             set(boundary['pending_state']) <= {'amefflags.NX'}))
                        and not boundary.get('observer_differences')
                        and not boundary.get('cleanup_differences')
                        and not observed.get('boundary_readback_mismatch')
                        and not execution_path_error(observed))
            if measurement:
                approximation = observed.get('approximation', {})
                # A complete measurement does not establish a numerical limit.
                complete = (complete and measurement_allowed
                            and approximation.get('numeric_observation_complete') is True
                            and not observed.get('framework_error')
                            and not observed.get('unsupported_type_observed')
                            and measured_flags_valid(observed.get('actual', {}))
                            and observed.get('controls_ok') is True
                            and bool(observed.get('profile_identity'))
                            and boundary.get('initial_verified') is True)
                if name == 'Direct':
                    complete = complete and direct_dataflow_verified(item, observed)
                else:
                    complete = (complete and observed.get('paired_profile_equal') is True
                                and observed.get('compilation_verified') is True)
            if native and name != 'Direct':
                complete = complete and native_primary_bound(
                    observed, allow_semantic_pending=measurement)
        technical_complete = technical_complete and complete
        detail['independent_instruction_review'] = (
            'VERIFIED' if review_ok else 'REVIEW_REQUIRED')
        if name in comparisons:
            detail['frozen_assertion_result'] = comparisons[name]
            detail['assertion_scope'] = (
                'Recomputed target-trap assertion; not complete post-trap state'
                if actual_result == 'FAIL' and (observed.get('unexpected_target_trap')
                                                or observed.get('missing_expected_trap'))
                else 'Recomputed registered case reference' if actual_result else
                'Frozen comparison only; concrete reference not established')
        if not actual_result and verdict_value == 'PASS':
            reasons.append(name + ': Concrete functional assertion not established')
            result[{'Direct': 'direct', 'Buddy': 'buddy_execution',
                    'Ruyi': 'ruyi_execution'}[name]] = 'FAIL'
            kinds.append('EVIDENCE_OR_REFERENCE')
        if actual_result:
            detail['functional_result'] = actual_result
            if actual_result == 'FAIL' and verdict_value == 'PASS':
                reasons.append(name + ': Verified functional assertion failed')
                result[{'Direct': 'direct', 'Buddy': 'buddy_execution',
                        'Ruyi': 'ruyi_execution'}[name]] = 'FAIL'
        confirmed = (review_ok and actual_result == 'FAIL'
                     and status in ('FAIL_CONFIRMED', 'FAIL_LOCALIZED'))
        detail['reviewed_functional_failure'] = confirmed
        if actual_result == 'FAIL':
            kinds.append('FUNCTIONAL_MISMATCH')
        if verdict_value == 'FAIL':
            kinds.extend(entry['category'] for entry in observed.get('failure_details', []))
            if observed.get('controls_ok') is False or observed.get('status') == 'NOT_RUN':
                kinds.append('EXECUTION_OR_CONTROL')
            if actual_result != 'FAIL':
                kinds.append('EVIDENCE_OR_REFERENCE')
        observations[name] = detail
    if result['buddy_compile'] == 'FAIL' or result['ruyi_compile'] == 'FAIL':
        kinds.append('COMPILATION_OR_TARGET')
    if not environment_ok:
        kinds.append('ENVIRONMENT_OR_SCOPE')
    if obligations or errors:
        kinds.append('EVIDENCE_OR_REFERENCE')
    # A failure is a failed test obligation, not automatically a DUT defect.
    result['result'] = 'FAIL' if reasons else 'PASS'
    result['reason'] = '; '.join(dict.fromkeys(reasons))
    if reasons and not kinds:
        kinds.append('EVIDENCE_OR_REFERENCE')
    priority = ('ENVIRONMENT_OR_PROVENANCE_FAILURE', 'ENVIRONMENT_OR_SCOPE',
                'FUNCTIONAL_MISMATCH', 'COMPILER_DIAGNOSTIC', 'TOOL_EXECUTION_ERROR',
                'FRAMEWORK_ERROR', 'ASSERTION_MISMATCH', 'CONTROL_FAILURE',
                'CONTRACT_MISSING', 'EVIDENCE_INTEGRITY_FAILURE',
                'COMPILATION_OR_TARGET', 'EXECUTION_OR_CONTROL', 'EVIDENCE_OR_REFERENCE')
    kinds = list(dict.fromkeys([kind for kind in priority if kind in kinds] +
                               [kind for kind in kinds if kind not in priority])) if reasons else []
    result['failure_kind'] = kinds[0] if kinds else ''
    result['failure_kinds'] = ';'.join(kinds)
    result['observations'] = json.dumps(observations, sort_keys=True, ensure_ascii=True)
    result['technical_evidence_complete'] = int(
        technical_complete and result['buddy_compile'] in ('', 'PASS')
        and result['ruyi_compile'] in ('', 'PASS'))
    result.update(direct_functional=functional.get('Direct', ''),
                  buddy_functional=functional.get('Buddy', ''),
                  ruyi_functional=functional.get('Ruyi', ''),
                  buddy_compile_observed=compiled.get('Buddy', ''),
                  ruyi_compile_observed=compiled.get('Ruyi', ''))
    return result


def diagnostic_obligations(final_rows, targets, registered_count, review_obligations,
                           environment_problems, global_obligations):
    """Render finalized obligations without classifying them as DUT bugs."""
    issue_report = ['', '## Failed technical obligations', '']
    failed_rows = [row for row in final_rows if row['result'] == 'FAIL']
    for row in failed_rows:
        issue_report.append('- ' + row['id'] + ': ' + cell(row['reason']))
    if not failed_rows:
        issue_report.append('No failed case obligations recorded.')
    issue_report += ['', '## Applicable mapping and independent review gaps', '']
    for row in targets:
        if row['mapping'] == 'REVIEW_REQUIRED':
            issue_report.append('- ' + row['id'] + ': Native mapping not verified')
    for case_id, reason in review_obligations.items():
        issue_report.append('- ' + case_id + ': ' + reason)
    issue_report += ['', '## Global evidence and delivery blockers', '']
    for problem in dict.fromkeys(environment_problems + global_obligations):
        issue_report.append('- ' + cell(problem))
    issue_report += ['', '## Scope', '',
                     f'Selected targets: {len(targets)} of {registered_count} registered.',
                     'Unselected targets are not execution results.',
                     'These diagnostics do not establish new component defects.']
    return issue_report






def report(run, *, write=True, update_triage=False, output_run=None,
           verify_only=False):
    record = scope(run)
    root = source_root(run)
    source_digest = source_fingerprint_digest(load(run / 'source-sha256.json'))
    # Historical verification reproduces the published approval context;
    # report and package evaluate the current external approvals instead.
    published = {}
    if verify_only:
        try:
            published = load(run / 'reports/gate.json')
            if not isinstance(published, dict):
                published = {}
        except (OSError, ValueError):
            pass
    source_trusted = (published.get('source_independently_approved') is True
                      if verify_only else
                      os.environ.get('AME_TRUSTED_SOURCE_SHA256') == source_digest)
    problems = list(record['missing'])
    report_errors = []
    integrity_errors = []
    destination = run if output_run is None else output_run
    pending_reports = []

    def report_path(path):
        target = destination / path.relative_to(run)
        target.parent.mkdir(parents=True, exist_ok=True)
        return target

    def emit_text(path, content):
        if write:
            pending_reports.append((path, content, None))
        elif not path.is_file() or read(path) != content:
            report_errors.append('Report differs: ' + str(path.relative_to(run)))

    def emit_csv(path, values, fields):
        if write:
            pending_reports.append((path, values, fields))
        else:
            try:
                with path.open(encoding='utf-8-sig', newline='') as stream:
                    reader = csv.DictReader(stream)
                    rows = list(reader)
                expected = [{k: str(row[k]) if row[k] is not None else ''
                             for k in fields} for row in values]
                if reader.fieldnames != fields or rows != expected:
                    report_errors.append('Report differs: ' + str(path.relative_to(run)))
            except (OSError, ValueError):
                report_errors.append('Report missing: ' + str(path.relative_to(run)))
    scalar_ok = scalar_verified(run)
    native_scalar_ok = ('clang' not in required_tools(record['items'])
                        or native_scalar_verified(run))
    if not scalar_ok:
        problems.append('Scalar evidence not verified')
    if not native_scalar_ok:
        problems.append('Native scalar evidence not verified')
    info = {}
    environment_identity_ok = False
    environment_sha256 = None
    environment_approved = False
    preflight = run / 'environment/preflight.json'
    try:
        preflight_record = load(preflight)
        preflight_ok = preflight_record.get('status') == 'PASS'
    except (ValueError, OSError, AttributeError):
        preflight_record = {}
        preflight_ok = False
    if not preflight_ok:
        reason = preflight_record.get('reason', '')
        problems.append('Preflight not verified' + (': ' + reason if reason else ''))
    else:
        try:
            info = load(run / 'environment/versions.json')
            lock = frozen_lock(run, root)
            if info.get('toolchain') != lock.get('toolchain'):
                raise ValueError('Environment toolchain differs from frozen scope')
            required = required_tools(record['items'])
            if (not Path(info['project_root']).is_absolute()
                    or not set(EXECUTION_HELPERS) <= info['helpers'].keys()
                    or any(entry['path'] not in info['execution_files']
                           or not re.fullmatch(r'[0-9a-f]{64}', entry['sha256'])
                           for entry in info['helpers'].values())
                    or any(entry['path'] not in info['execution_files']
                           for entry in info['tools'].values())):
                raise ValueError('Execution input identity incomplete')
            project_files = {str(Path(info['project_root']) / name): digest
                             for name, digest in load(run / 'source-sha256.json').items()
                             if name.startswith(('suite/', 'isa/', 'pilot/', 'config/', 'registry/'))}
            execution_hashes = info['execution_sha256']
            if (execution_hashes.keys() != info['execution_files'].keys()
                    or any(not re.fullmatch(r'[0-9a-f]{64}', digest)
                           for digest in execution_hashes.values())
                    or any(execution_hashes.get(name) != digest
                           for name, digest in project_files.items())
                    or any(execution_hashes.get(entry['path']) != entry['sha256']
                           for entry in (*info['tools'].values(), *info['helpers'].values()))):
                raise ValueError('Live project execution identity incomplete or different')
            environment_sha256 = source_fingerprint_digest(audit_identity(info, for_approval=True))
            environment_approved = (published.get('environment_independently_approved') is True
                                    if verify_only else environment_sha256 in
                                    lock.get('approved_environment_sha256', []))
            if not required <= info['tools'].keys():
                raise ValueError('Missing tool identity')
            repos = {'gem5'}
            if any(item.get('ame') in ('paired', 'stock', 'native', 'review_required')
                   for item in record['items']):
                repos.add('buddy')
                if 'AME.td' not in info['mapping_sources']:
                    raise ValueError('AME mapping source identity missing')
                for name, digest in info['mapping_sources'].items():
                    if (Path(name).name != name
                            or sha(run / 'environment' / name) != digest):
                        raise ValueError('AME mapping source identity differs: ' + name)
                if 'buddy-opt' in required:
                    names = ('IntrinsicsRISCVXAME.td', 'RISCVCallingConv.cpp',
                             'RISCVRegisterInfo.td', 'RISCVISelLowering.cpp',
                             'Type.cpp', 'RISCVInstrInfoXAME.td', 'IntrinsicsRISCVXAME.def')
                    if 'LegalizeForLLVMExport.cpp' not in info['mapping_sources']:
                        problems.append('Locked mapping source not captured: LegalizeForLLVMExport.cpp')
                    sources = info.get('llvm_mapping_sources', {})
                    buddy_commit = lock.get('buddy_llvm_commit', lock['commits']['ruyi'])
                    for backend, commit in (('buddy', buddy_commit),
                                            ('ruyi', lock['commits']['ruyi'])):
                        entry = sources.get(backend, {})
                        if entry.get('commit') != commit:
                            problems.append('LLVM mapping source identity missing: ' + backend)
                            continue
                        for name in names:
                            output_name = ('ruyi-' + name if backend == 'ruyi'
                                           and buddy_commit != commit else name)
                            if (entry.get('files', {}).get(name) != output_name
                                    or output_name not in info['mapping_sources']):
                                problems.append('Locked mapping source not captured: '
                                                + backend + '/' + name)
            if 'ruyi-llc' in required:
                repos.add('ruyi')
            if not repos <= info['repos'].keys() or any(
                    v['commit'] != lock['commits'][k] for k, v in info['repos'].items()):
                raise ValueError('Source version differs')
            if any('submodule_status' not in v or any(
                    line.startswith(('+', 'U'))
                    for line in v['submodule_status'].splitlines())
                    for v in info['repos'].values()):
                raise ValueError('Submodule identity not verified')
            if ('buddy-opt' in required and
                    info['buddy_archive']['sha256'] != lock['buddy_archive_sha256']):
                raise ValueError('Buddy archive identity differs')
            if 'buddy-opt' in required:
                matched = set(info.get('buddy_archive_members', {}).values())
                if not all(info['tools'][name]['sha256'] in matched for name in required
                           if name.startswith('buddy-')):
                    raise ValueError('Buddy release executable evidence incomplete')
                if 'toolchain' in lock:
                    install = Path(info['environment']['BUDDY_BIN']).parent
                    if (Path(info['buddy_archive']['path']).name != lock['buddy_archive_name']
                            or info['buddy_archive']['path'] != info['environment']['BUDDY_ARCHIVE']):
                        raise ValueError('Recorded Buddy archive path differs')
                    for name in required:
                        if not name.startswith('buddy-'):
                            continue
                        entry = info['tools'][name]
                        command_tool([entry['path']], name, info)
                        path = Path(entry['resolved_path'])
                        if (not path.is_relative_to(install) or
                                info['buddy_archive_members'].get(path.relative_to(install).as_posix())
                                != entry['sha256']):
                            raise ValueError('Recorded Buddy release member differs: ' + name)
                    if (info.get('buddy_llvm_gitlinks', {}).get('llvm') !=
                            lock.get('buddy_llvm_commit', lock['commits']['ruyi'])):
                        raise ValueError('Recorded Buddy LLVM dependency differs')
            if 'buddy_codegen' in lock:
                if not gem5_provenance_verified(run / 'environment', info, lock):
                    problems.append('Gem5 build provenance not verified')
                if 'ruyi-llc' in required:
                    if info.get('ruyi_cmake') != lock['ruyi_cmake']:
                        raise ValueError('Ruyi CMake identity differs')
                    if not gem5_provenance_verified(run / 'environment', info, lock, component='ruyi'):
                        problems.append('Ruyi llc build provenance not verified')
                if requires_official_matmul_example(record['items'], root):
                    if sha(run / 'environment/ame-matmul-4x4.mlir') != info.get(
                            'native_example_sha256'):
                        raise ValueError('Native example identity differs')
            if 'ruyi-llc' in required:
                features = run / 'environment/ruyi-features.log'
                if (command_exit(features) != 0
                        or sha(features) != info.get('ruyi_features_sha256')):
                    raise ValueError('Ruyi feature evidence differs')
            for name in lock.get('conda_python', {}):
                entry = info['conda_explicit'][name]
                if sha(run / f'environment/conda-{name}-explicit.log') != entry['sha256']:
                    raise ValueError('Conda explicit evidence differs: ' + name)
                identity_log = run / f'environment/conda-{name}-python.log'
                packages_log = run / f'environment/conda-{name}-packages.log'
                hashes = info['conda_identity_logs'][name]
                if (sha(identity_log) != hashes['python'] or sha(packages_log) != hashes['packages']
                        or command_exit(identity_log) or command_exit(packages_log)
                        or conda_json(identity_log) != info['conda_interpreters'][name]
                        or info['conda_interpreters'][name]['version'] != lock['conda_python'][name]):
                    raise ValueError('Conda interpreter evidence differs: ' + name)
                pip = sorted([p['name'], p['version'], p.get('build_string', '')]
                             for p in conda_json(packages_log)
                             if p.get('channel') == 'pypi' or p.get('platform') == 'pypi')
                if pip != info['conda_pip'][name]:
                    raise ValueError('Conda pip package evidence differs: ' + name)
            if lock.get('conda_python'):
                conda_log = run / 'environment/conda-environments.log'
                if (command_exit(conda_log)
                        or sha(conda_log) != info['conda_environments_sha256']):
                    raise ValueError('Conda environment inventory evidence differs')
                # Resolve names during preflight; historical review uses recorded
                # canonical paths, not the current server's filesystem.
                inventory = info['conda_environments']
                if set(inventory) != set(conda_json(conda_log)['envs']):
                    raise ValueError('Recorded Conda environment inventory differs')
                roots = {Path(path) for path in inventory.values()}
                selected = {Path(path) for path in info['conda_selected_prefixes']}
                expected = {Path(inventory.get(entry['prefix'], entry['prefix']))
                            for entry in info['conda_interpreters'].values()}
                if (not all(path.is_absolute() for path in roots)
                        or selected != expected or not selected <= roots):
                    raise ValueError('Invalid recorded Conda environment inventory')
                for linked in info['library_resolution'].values():
                    for _, resolved in linked:
                        owners = [path for path in roots if Path(resolved).is_relative_to(path)]
                        if owners and max(owners, key=lambda path: len(path.parts)) not in selected:
                            raise ValueError('Recorded library belongs to another Conda environment')
            for name, digest in info['runtime_sha256'].items():
                path = run / 'environment/runtime' / name
                if not path.resolve().is_relative_to((run / 'environment/runtime').resolve()) or sha(path) != digest:
                    raise ValueError('Frozen runtime source differs: ' + name)
            if any('worktree_inventory' not in v for v in info['repos'].values()):
                problems.append('Build-input inventory not captured')
            if 'gnu_toolchain' in lock and (not info.get('gnu_xpack_directory_match') or not all(
                    name in info.get('gnu_internal', {}) for name in
                    ('as', 'ld', 'cc1', 'collect2'))):
                raise ValueError('GNU internal tool identity incomplete')
            if info['profile'] != load(root / 'config/profiles/gem5-default.json'):
                raise ValueError('Profile differs')
            end_path = run / 'environment/end-identity.json'
            end = load(end_path) if end_path.is_file() else {}
            if (end.get('status') != 'PASS'
                    or end.get('versions_sha256') != sha(run / 'environment/versions.json')):
                problems.append('End environment identity not verified: '
                                + end.get('reason', end.get('interruption', {}).get(
                                     'reason', end.get('status', ''))))
            else:
                environment_identity_ok = True
            if any(not re.fullmatch(r'[0-9a-f]{64}', info['tools'][k]['sha256'])
                   or not info['tools'][k]['version'] for k in required):
                raise ValueError('Tool identity incomplete')
        except (ValueError, OSError, KeyError) as exc:
            environment_identity_ok = False
            problems.append('Preflight evidence: ' + str(exc))
            integrity_errors.append(problems[-1])
    environment_problems = list(problems)
    obligation_start = len(problems)
    history_ok = True
    history_digest = None
    try:
        history_digest = sha(run / 'attempt-index.json')
        verify_history(run)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        problems.append('Execution history: ' + str(exc))
        # An explicit failed preflight with no recorded execution is not
        # a fabricated session. It still fails all execution obligations.
        try:
            index = load(run / 'attempt-index.json')
        except (ValueError, OSError):
            index = None
        no_execution = (preflight_record.get('status') == 'FAIL'
                        and index == {'sessions': [], 'attempts': {}}
                        and not (run / 'environment/end-identity.json').exists()
                        and not any((run / 'preflight-checks').glob('*/session.json'))
                        and not any((run / 'cases').rglob('attempt-*'))
                        and not any((run / 'scalar').rglob('attempt-*')))
        if not no_execution:
            integrity_errors.append(problems[-1])
        environment_identity_ok = False
        history_ok = False
    checked = {} if history_ok else None
    review_files = []
    invalid_reviews = set()
    for name in ('mapping-review.json', 'triage-review.json'):
        try:
            review = load(run / name)
            if not isinstance(review, dict) or not all(isinstance(v, dict) for v in review.values()):
                raise ValueError('Expected review objects')
        except (ValueError, OSError) as exc:
            problems.append(name + ': ' + str(exc))
            invalid_reviews.add(name)
            integrity_errors.append(problems[-1])
            review = {}
        review_files.append(review)
    reviews, triage = review_files
    global_obligations = problems[obligation_start:]
    case_obligations = {}
    review_obligations = {}
    updated_triage = dict(triage)
    final_rows = []
    previous_outcomes = []
    assertion_rows = []
    assertion_attempts = []
    entries = registry(root)
    profile_reference = None
    profile_reference_identity = None
    issue_groups = {'FAIL_LOCALIZED': [], 'FAIL_CONFIRMED': [],
                    'COMPILE_FAILED_REVIEWED': [], 'COMPILE_FAILED': [], 'OBLIGATION_FAILED': []}
    independent_ruyi_inputs = set()
    for item in record['items']:
        case_problem_start = len(problems)
        value, errors = recheck(run, item, checked=checked)
        reference_error = case_reference_error(item, root=root)
        review_ok = contract_reviewed(entries[item['instruction']], root=root)
        if reference_error:
            problems.append(item['id'] + ': Independent case reference: ' + reference_error)
        problems.extend(errors)
        integrity_errors.extend(errors)
        direct = value['direct']
        ame = value['ame']
        status = direct['status']
        mapping = 'NOT_APPLICABLE_CONTROL' if item['group'] == 'controls' else 'REVIEW_REQUIRED'
        issue = triage.get(item['id'], {})
        attempt = current_attempt(run, item)
        profile_pending = set()
        if attempt:
            paths = []
            if direct.get('artifact'):
                paths.append(('direct', attempt / direct['artifact'], True))
            if 'simulate' in ame.get('stage', {}):
                paths.append(('ame', attempt / 'ame/evidence', item.get('ame') == 'native'))
            if 'simulate' in ame.get('ruyi_execution', {}).get('stage', {}):
                paths.append(('ruyi', attempt / 'ame/ruyi-execution/evidence', True))
            for route, path, readback in paths:
                try:
                    actual_profile(path, require_readback=readback,
                                   case=load(root / item['path'] / 'case.json'))
                    if profile_reference is None:
                        profile_reference_identity = hashlib.sha256(json.dumps(
                            comparable_profile(path, require_readback=readback),
                            sort_keys=True, separators=(',', ':')).encode()).hexdigest()
                        profile_reference = (path, readback)
                    elif not paired_profile(profile_reference[0], path,
                                            readback=(profile_reference[1], readback)):
                        profile_pending.add(route)
                        problems.append(item['id'] + ': ' + route + ': cross-case simulator profile differs')
                except (ValueError, OSError, KeyError, TypeError) as exc:
                    profile_pending.add(route)
                    problems.append(item['id'] + ': ' + route + ': actual simulator profile: ' + str(exc))
        if attempt and item['group'] != 'controls':
            routes = ('direct', 'ame', 'ruyi') if item.get('ame') in ('native', 'stock') else (
                ('direct', 'ame') if item.get('ame') == 'paired' else ('direct',))
            for route in routes:
                if needs_reproduction(run, item, attempt, value, errors, route, checked=checked):
                    problems.append(item['id'] + ': ' + route + ' reproduction pending')
        direct_auto, direct_detail = automatic_verdict(
            run, item, attempt, value, errors, 'direct', checked=checked)
        ame_auto, ame_detail = ('', {})
        if item.get('ame') in ('paired', 'native', 'stock'):
            ame_auto, ame_detail = automatic_verdict(
                run, item, attempt, value, errors, 'ame', checked=checked)
        direct_manual = (attempt is not None and not route_errors(errors, 'direct')
            and direct.get('controls_ok') and direct['status'] == 'OBLIGATION_FAILED'
            and direct_auto != 'OBLIGATION_FAILED'
            and localized(run, issue, item, attempt, 'direct', direct, checked=checked))
        ame_manual = (attempt is not None and item.get('ame') in ('paired', 'native') and not route_errors(errors, 'ame')
            and ame.get('controls_ok', direct.get('controls_ok')) and ame['status'] == 'OBLIGATION_FAILED'
            and ame_auto != 'OBLIGATION_FAILED'
            and localized(run, issue.get('bridge', {}), item, attempt, 'ame', ame, checked=checked))
        if not direct_manual:
            issue = dict(direct_detail, bridge=issue.get('bridge', {}))
        if not ame_manual:
            issue = dict(issue, bridge=ame_detail)
        # Automatic reviews already bind the known issue to every verified
        # failure attempt. Do not reclassify a manual review from one observation.
        for detail, automatic in ((issue, direct_detail),
                                  (issue.get('bridge', {}), ame_detail)):
            if (detail.get('status') in ('CONFIRMED', 'LOCALIZED')
                    and automatic.get('novelty') == 'KNOWN_RECORDED_ISSUE_17'):
                detail.update(novelty=automatic['novelty'],
                              related_issue=automatic['related_issue'])
        stored_review = triage.get(item['id'], {})
        for detail, review in ((issue, stored_review),
                               (issue.get('bridge', {}), stored_review.get('bridge', {}))):
            if (detail.get('status') in ('CONFIRMED', 'LOCALIZED')
                    and review.get('attempt') == detail.get('attempt')
                    and review.get('reviewer')):
                for key in ('reviewer', 'novelty', 'related_issue', 'related_fix'):
                    if review.get(key) and detail.get('novelty') not in (
                            'KNOWN_RECORDED_FRINT_NX', 'KNOWN_RECORDED_ISSUE_17'):
                        detail[key] = review[key]
        stored = triage.get(item['id'], {})
        entry = dict(stored)
        if not stored.get('reviewer'):
            entry = dict(direct_detail, bridge=stored.get('bridge', {}))
            if stored.get('ruyi'):
                entry['ruyi'] = stored['ruyi']
        if not stored.get('bridge', {}).get('reviewer'):
            if ame_detail:
                entry['bridge'] = ame_detail
            else:
                entry.pop('bridge', None)
        if entry.get('bridge') == {}:
            entry.pop('bridge')
        if entry:
            updated_triage[item['id']] = entry
        else:
            updated_triage.pop(item['id'], None)
        buddy_main_execution = ame.get('execution_status', 'NOT_RUN')
        ruyi_reviewed = False
        ruyi_detail = {}
        cross = ame.get('ruyi_execution', {})
        codegen = ame.get('ruyi_codegen', {}).get('status', 'NOT_RUN')
        assembly = ame.get('ruyi_assembly', {}).get('status', 'NOT_RUN')
        try:
            independent_expected = (cross_required(item) and ruyi_ir(
                item, load(root / item['path'] / 'case.json')) is not None)
        except (ValueError, OSError, KeyError, TypeError):
            independent_expected = True
        independent_input = (independent_expected
                             and not route_errors(errors, 'ruyi', compilation=True)
                             and independent_ruyi_input(ame))
        if independent_input:
            independent_ruyi_inputs.add(item['id'])
        functional = {}
        compiled = {}
        comparisons = {}
        if environment_identity_ok and history_ok and attempt is not None:
            contract_ok = not reference_error
            trap_reference = (
                bool(reference_error) and item['kind'] == 'ownership-trap'
                and not case_reference_error(item, root=root, trap_cause_only=True))
            functional, compiled = attempt_outcomes(
                run, item, attempt, value, errors, contract_ok=contract_ok,
                independent_input=independent_input, profile_pending=profile_pending,
                comparisons=comparisons, trap_reference=trap_reference,
                assertions=assertion_rows, assertion_attempts=assertion_attempts)
            for earlier in prior_attempts(attempt):
                previous, issues = recheck(run, item, attempt=earlier, checked=checked)
                previous_ame = previous['ame']
                previous_cross = previous_ame.get('ruyi_execution', {})
                previous_independent = (
                    independent_expected and not route_errors(issues, 'ruyi', compilation=True)
                    and independent_ruyi_input(previous_ame))
                previous_pending = set()
                if profile_reference_identity is not None:
                    for route, observed in (('direct', previous['direct']),
                                            ('ame', previous_ame), ('ruyi', previous_cross)):
                        if observed.get('profile_identity') != profile_reference_identity:
                            previous_pending.add(route)
                earlier_comparisons = {}
                earlier_functional, earlier_compiled = attempt_outcomes(
                    run, item, earlier, previous, issues, contract_ok=contract_ok,
                    independent_input=previous_independent, profile_pending=previous_pending,
                    comparisons=earlier_comparisons, trap_reference=trap_reference,
                    assertions=assertion_rows, assertion_attempts=assertion_attempts)
                if earlier_functional or earlier_compiled or earlier_comparisons:
                    previous_outcomes.append({
                        'id': item['id'], 'evidence': earlier.relative_to(run).as_posix(),
                        'observations': json.dumps({
                            name: {'frozen_assertion_result': outcome}
                            for name, outcome in earlier_comparisons.items()}),
                        'direct_functional': earlier_functional.get('Direct', ''),
                        'buddy_functional': earlier_functional.get('Buddy', ''),
                        'ruyi_functional': earlier_functional.get('Ruyi', ''),
                        'buddy_compile_observed': earlier_compiled.get('Buddy', ''),
                        'ruyi_compile_observed': earlier_compiled.get('Ruyi', '')})
        cross_conflict = False
        cross_valid = False
        shared_reviewed = False
        if item['group'] != 'controls' or item.get('ame') == 'native':
            if ame_auto == 'OBLIGATION_FAILED':
                problems.append(item['id'] + ': AME history contains conflicting or incomplete evidence')
            cross_conflict = (item.get('ame') in ('stock', 'native')
                              and ruyi_history_conflict(run, item, attempt, ame, checked=checked))
            if cross_conflict:
                problems.append(item['id'] + ': Ruyi history contains conflicting or incomplete evidence')
            cross_valid = (independent_input and cross.get('status') == 'PASS_NATIVE'
                           and codegen == 'OBJECT_OK' and assembly == 'ASSEMBLY_OK'
                           and not cross_conflict and not route_errors(errors, 'ruyi')
                           and 'ruyi' not in profile_pending
                           and cross.get('profile_identity')
                           and cross.get('paired_profile_equal') is True
                           and native_pass_verified(cross)
                           and (item['id'] not in ISSUE17_CASES or not needs_reproduction(
                               run, item, attempt, value, errors, 'ruyi', checked=checked)))
            cross_pending = (cross_required(item) or codegen in (
                'COMPILE_FAILED', 'TARGET_MISSING', 'OBLIGATION_FAILED') or
                cross.get('status') in ('OBLIGATION_FAILED', 'COMPILE_FAILED', 'TARGET_MISSING'))
            shared_reviewed = (cross_required(item) and not independent_expected
                                and ame.get('status') == 'COMPILE_FAILED'
                               and ame.get('failed_stage') in NATIVE_STAGES[:3]
                               and ame_auto != 'OBLIGATION_FAILED' and not cross_conflict
                               and not route_errors(errors, 'ame')
                               and not route_errors(errors, 'ruyi')
                               and codegen == assembly == cross.get('status', 'NOT_RUN') == 'NOT_RUN'
                               and mapping_review(run, item, reviews, ame, checked=checked) == 'COMPILE_FAILED_REVIEWED')
            if cross_pending and not shared_reviewed:
                if not cross_valid:
                    if (not cross_conflict and not route_errors(errors, 'ruyi')
                            and 'ruyi' not in profile_pending
                            and ('simulate' not in cross.get('stage', {})
                                 or cross.get('paired_profile_equal') is True)):
                        manual = stored.get('ruyi', {})
                        if ruyi_failure_reviewed(run, item, attempt, ame, manual, checked=checked):
                            ruyi_detail = manual
                        else:
                            ruyi_detail = ruyi_functional_verdict(
                                run, item, attempt, ame, errors, checked=checked)
                        ruyi_reviewed = bool(ruyi_detail)
                    if not ruyi_reviewed:
                        problems.append(item['id'] + ': independent Ruyi execution not verified')
            if (cross.get('status') == 'PASS_NATIVE'
                    and cross.get('native_state_scope', {}).get('target_state_preservation') != 'VERIFIED'):
                problems.append(item['id'] + ': Ruyi target state preservation not verified')
            if (cross.get('status') == 'PASS_NATIVE'
                    and not native_address_verified(cross)):
                problems.append(item['id'] + ': Ruyi writeback address not verified')
            if (cross.get('status') == 'PASS_NATIVE'
                    and cross.get('paired_profile_equal') is not True):
                problems.append(item['id'] + ': Ruyi paired simulator profile not verified')
            if item.get('ame') in ('paired', 'native'):
                reviewed_abnormal = (ame_manual and bool(abnormal_observation(ame, 'ame')))
                mapping = 'REVIEW_REQUIRED'
                if not route_errors(errors, 'ame'):
                    if item['ame'] == 'paired' or (ame.get('dataflow_verified')
                                                    and ame.get('observation_complete')):
                        mapping = 'EQUIVALENT_FOUND'
                    else:
                        mapping = mapping_review(run, item, reviews, ame, checked=checked)
                if ame_manual:
                    ame['status'] = 'FAIL_LOCALIZED'
                    ame['execution_status'] = 'FAIL_LOCALIZED'
                elif ame_auto and ame['status'] != 'COMPILE_FAILED':
                    ame['status'] = ame_auto
                    ame['execution_status'] = ame_auto
                expected_pass = 'PASS_NATIVE' if item['ame'] == 'native' else 'PASS_BRIDGE_ONLY'
                if ame['status'] == 'COMPILE_FAILED' and not route_errors(errors, 'ame'):
                    mapping = mapping_review(run, item, reviews, ame, checked=checked)
                if (item.get('ame') == 'native' and ame.get('execution_status') == 'PASS_NATIVE'
                        and ame.get('native_state_scope', {}).get('target_state_preservation')
                        != 'VERIFIED'):
                    problems.append(item['id'] + ': target state preservation not verified')
                if (item.get('ame') == 'native' and ame.get('execution_status') == 'PASS_NATIVE'
                        and not native_address_verified(ame)):
                    problems.append(item['id'] + ': native writeback address not verified')
                if (ame.get('execution_status') == 'PASS_NATIVE'
                        and ame.get('paired_profile_equal') is not True):
                    problems.append(item['id'] + ': paired simulator profile not verified')
                if item.get('ame') == 'native' and ame['status'] in (
                        'PASS_NATIVE', 'FAIL_LOCALIZED', 'FAIL_CONFIRMED'):
                    if (ame.get('paired_profile_equal') is not True
                            or 'ame' in profile_pending or not ame.get('profile_identity')
                            or route_errors(errors, 'ame')):
                        problems.append(item['id'] + ': AME paired execution evidence incomplete')
                        ame.update(status='OBLIGATION_FAILED',
                                   reason='AME paired execution evidence incomplete')
                    elif ame['status'] == 'PASS_NATIVE' and not native_pass_verified(ame):
                        ame.update(status='OBLIGATION_FAILED',
                                   reason='Complete Native execution evidence not observed')
                if mapping != 'COMPILE_FAILED_REVIEWED':
                    if ame['status'] not in (expected_pass, 'FAIL_LOCALIZED', 'FAIL_CONFIRMED'):
                        problems.append(item['id'] + ': AME execution not verified')
                    if mapping == 'REVIEW_REQUIRED':
                        problems.append(item['id'] + ': AME mapping review pending')
                    if not ame.get('dataflow_verified') and not reviewed_abnormal:
                        problems.append(item['id'] + ': native dataflow not verified')
            else:
                mapping = (mapping_review(run, item, reviews, ame, checked=checked)
                           if not route_errors(errors, 'ame') else 'REVIEW_REQUIRED')
                if mapping == 'REVIEW_REQUIRED':
                    problems.append(item['id'] + ': AME mapping review pending')
                elif mapping == 'EQUIVALENT_FOUND' and item.get('ame') == 'stock':
                    problems.append(item['id'] + ': final native ELF not verified')
                elif mapping == 'ASSEMBLY_ONLY_REVIEWED':
                    review = reviews.get(item['id'], {})
                    if review.get('assembly_review', {}).get(item['id'], {}).get('target_present'):
                        problems.append(item['id'] + ': final native ELF not verified')
        if direct_manual:
            status = 'FAIL_LOCALIZED'
        elif direct_auto:
            status = direct_auto
        if status == 'PASS' and not direct_dataflow_verified(item, direct):
            problems.append(item['id'] + ': complete Direct target dataflow not observed')
            status = 'OBLIGATION_FAILED'
            direct = dict(direct, reason='Complete Direct target dataflow not observed')
        if status in ('PASS', 'FAIL_LOCALIZED', 'FAIL_CONFIRMED') and (
                'direct' in profile_pending or not direct.get('profile_identity')
                or route_errors(errors, 'direct')):
            status = 'OBLIGATION_FAILED'
            direct = dict(direct, reason='Direct execution evidence incomplete')
        if (status not in ('PASS', 'FAIL_LOCALIZED', 'FAIL_CONFIRMED')
                or (item['group'] == 'controls' and status != 'PASS')):
            problems.append(item['id'] + ': Direct: ' + (direct.get('reason') or label(status)))
        if item['group'] == 'controls' and item.get('ame') == 'native':
            if ame['status'] != 'PASS_NATIVE':
                problems.append(item['id'] + ': Buddy control not verified')
            if not cross_valid:
                problems.append(item['id'] + ': Ruyi control not verified')
        if ruyi_detail and not stored.get('ruyi', {}).get('reviewer'):
            entry['ruyi'] = ruyi_detail
            updated_triage[item['id']] = entry
        elif not ruyi_detail and entry.get('ruyi', {}).get('origin') == 'automatic':
            entry.pop('ruyi', None)
            if not entry:
                updated_triage.pop(item['id'], None)
        if write and output_run is None and update_triage and attempt and (attempt / 'input/case.json').is_file() and (direct_detail or ame_detail
                or status != 'PASS' or errors or (cross_required(item) and not cross_valid)
                or (attempt / 'diagnosis.md').is_file()):
            from .backends import diagnose
            if ruyi_detail:
                issue['ruyi'] = ruyi_detail
            effective = dict(value, direct=dict(direct, status=status))
            try:
                diagnose(item, attempt, {}, root=root, value=effective,
                         errors=errors, review=issue, collect=False,
                         lock=frozen_lock(run, root))
            except (OSError, ValueError, KeyError) as exc:
                problems.append(item['id'] + ': diagnosis: ' + str(exc))
        rel = str(attempt.relative_to(run)) if attempt else ''
        row = {'group': item['group'], 'section': item['section'],
               'instruction': item['instruction'], 'case': item['kind'],
               'id': item['id'], 'direct': status, 'mapping': mapping,
               'ame_compile': ame.get('last_successful_stage', 'NOT_RUN'),
               'ame_status': ame['status'],
               'ame_execution': (ame['status'] if item.get('ame') == 'native'
                                 else ame.get('execution_status', 'NOT_RUN')),
               'buddy_main_execution': buddy_main_execution,
               'buddy_object': int(ame.get('stage', {}).get('object') == 0
                                   and bool(ame.get('object_target_candidates'))),
               'buddy_executed': int(bool(ame.get('trace_line')
                                          or ame.get('trap_preconditions_verified'))),
               'ruyi_required': int(cross_required(item)),
               'ruyi_assembly': assembly,
               'ruyi_main_execution': cross.get('execution_status', 'NOT_RUN'),
               'ruyi_executed': int(bool(cross.get('trace_line')
                                         or cross.get('trap_preconditions_verified'))),
               'ruyi_state': cross.get('native_state_scope', {}).get(
                   'target_state_preservation', 'NOT_OBSERVED'),
               'ruyi_paired_profile': cross.get('paired_profile_equal'),
               'ruyi_codegen': ame.get('ruyi_codegen', {}).get('status', 'NOT_RUN'),
               'ruyi_execution': ame.get('ruyi_execution', {}).get('status', 'NOT_RUN'),
               'ruyi_verdict': ('COMPILE_FAILED_REVIEWED' if shared_reviewed else
                                'FAIL_CONFIRMED' if ruyi_reviewed else
                                'PASS_NATIVE' if cross_valid else
                                'OBLIGATION_FAILED' if cross_conflict or (
                                    cross_required(item) and cross.get('status') == 'PASS_NATIVE')
                                else cross.get('status', 'NOT_RUN')),
               'paired_profile': ame.get('paired_profile_equal'),
               'native_state': ame.get('native_state_scope', {}).get(
                   'target_state_preservation', 'NOT_OBSERVED'),
               'pc': direct.get('pc', ''), 'word': direct.get('word', ''),
               'evidence': rel, 'reason': direct.get('reason', ''),
               'executed': int(bool(direct.get('trace_line')
                                    or direct.get('expected_target_trap')
                                    or direct.get('unexpected_target_trap')))}
        case_issues = []
        if ame_auto == 'OBLIGATION_FAILED' and item.get('ame') == 'stock':
            text = issue_lines(ame_detail, localized=False)
            case_issues.append(('AME history', 'OBLIGATION_FAILED', text))
            issue_groups['OBLIGATION_FAILED'].append((item['id'], 'AME history', text))
        ruyi = ame.get('ruyi_codegen', {})
        if attempt and ruyi_reviewed:
            text = issue_lines(ruyi_detail, localized=bool(ruyi_detail.get('source_location')))
            case_issues.append(('Ruyi', 'FAIL_CONFIRMED', text))
            issue_groups['FAIL_CONFIRMED'].append((item['id'], 'Ruyi', text))
        elif not shared_reviewed and ((cross_required(item) and not cross_valid) or cross_conflict
              or ruyi.get('status') in ('COMPILE_FAILED', 'TARGET_MISSING', 'OBLIGATION_FAILED')):
            text = ['- Ruyi assembly/object/execution: ' + assembly + '/'
                    + codegen + '/' + cross.get('status', 'NOT_RUN')]
            for evidence in (ame.get('ruyi_assembly', {}), ruyi, cross):
                if evidence.get('reason'):
                    text.append('- ' + cell(evidence['reason']))
                for key in ('differences', 'state_differences', 'unexpected_target_trap',
                            'writeback_address', 'stage_name'):
                    if evidence.get(key):
                        text.append('- ' + key + ': ' + cell(evidence[key]))
            for detail in native_abnormal_details(cross):
                text.append('- Input or boundary evidence: ' + cell(detail))
            if cross_conflict:
                text.append('- Conflicting or incomplete historical failure evidence')
            if attempt:
                for filename in ('ruyi-assembly.log', 'ruyi-object.log',
                                 'runtime-error.txt', 'ruyi-execution/build.log',
                                 'ruyi-execution/disassemble.log', 'ruyi-execution/simulate.log',
                                 'ruyi-execution/observation/simulate.log'):
                    log = attempt / 'ame' / filename
                    if log.is_file():
                        text.append('- Log: `' + str(log.relative_to(run)) + '`')
            case_issues.append(('Ruyi', 'OBLIGATION_FAILED', text))
            issue_groups['OBLIGATION_FAILED'].append((item['id'], 'Ruyi', text))
        if attempt and ame.get('status') == 'COMPILE_FAILED':
            verdict = ('COMPILE_FAILED_REVIEWED' if mapping == 'COMPILE_FAILED_REVIEWED'
                       else 'COMPILE_FAILED')
            stage = ame.get('failed_stage', '')
            text = ['- Last successful stage: ' + ame.get('last_successful_stage', 'NOT_RUN'),
                    '- Failed stage: ' + stage,
                    '- Error: ' + cell(ame.get('first_error', ame.get('reason', '')))]
            log = attempt / 'ame' / (stage + '.log')
            if log.is_file():
                text.append('- Log: `' + str(log.relative_to(run)) + '`')
            if verdict == 'COMPILE_FAILED_REVIEWED':
                review = reviews.get(item['id'], reviews.get(item['instruction'], {}))
                text.append('- Review: ' + cell(review['reason']))
            case_issues.append(('AME compile', verdict, text))
            issue_groups[verdict].append((item['id'], 'AME compile', text))
        for route, verdict, detail, observed in (
                ('Direct ISA', status, issue, direct),
                ('AME', row['ame_execution'], issue.get('bridge', {}), ame)):
            if verdict not in issue_groups or not attempt:
                continue
            if detail.get('attempt') != rel:
                detail = {}
            confirmed = verdict != 'OBLIGATION_FAILED'
            if not (confirmed or detail or failure_observed(observed)
                    or observed.get('reason')):
                continue
            text = []
            if observed.get('reason'):
                text.append('- Observation: ' + cell(observed['reason']))
            for failure in observed.get('failure_details', []):
                text.append('- Failed check: ' + cell(failure))
            if observed.get('differences'):
                first = observed['differences'][0]
                text.append('- First difference: ' + cell(', '.join(
                    f'{key}={value}' for key, value in first.items())))
            if observed.get('unexpected_target_trap'):
                text.append('- Target trap: ' + cell(observed['unexpected_target_trap']))
            if route == 'AME':
                for evidence_detail in native_abnormal_details(observed):
                    text.append('- Input or boundary evidence: ' + cell(evidence_detail))
            artifact = (attempt / observed['artifact'] if observed.get('artifact')
                        else attempt / 'ame/evidence')
            for filename in ('run.log', 'target.log', 'actual.txt'):
                if (artifact / filename).is_file():
                    text.append('- ' + filename + ': `' + str(
                        (artifact / filename).relative_to(run)) + '`')
            text += issue_lines(detail, localized=confirmed)
            case_issues.append((route, verdict, text))
            issue_groups[verdict].append((item['id'], route, text))
        if cross_required(item):
            if not independent_input:
                problems.append(item['id'] + ': Independent Ruyi input not established')
            bound_controls = ame.get('control_scope', {}).get('native_target_control_verdicts', {})
            for name, control in bound_controls.items():
                if not control.get('ruyi_independent_input'):
                    problems.append(item['id'] + ': Bound Ruyi control input not independent: ' + name)
        obligations = problems[case_problem_start:]
        if not environment_identity_ok or not history_ok:
            obligations = obligations + environment_problems + global_obligations
        if not scalar_ok:
            obligations = obligations + ['Direct scalar evidence not verified']
        if not native_scalar_ok:
            obligations = obligations + ['Native scalar evidence not verified']
        formal = final_acceptance(
            item, row, direct, ame, errors, obligations,
            environment_identity_ok and history_ok, functional=functional,
            compiled=compiled, comparisons=comparisons, review_ok=review_ok,
            measurement_allowed=not reference_error and not profile_pending)
        reviewed_direct = (status in ('FAIL_LOCALIZED', 'FAIL_CONFIRMED')
                           and failure_observed(direct))
        reviewed_buddy = (mapping == 'COMPILE_FAILED_REVIEWED' or
                          (row['ame_execution'] in ('FAIL_LOCALIZED', 'FAIL_CONFIRMED')
                           and failure_observed(ame)))
        reviewed_ruyi = shared_reviewed or ruyi_reviewed
        delivery_complete = (review_ok and not problems[case_problem_start:] and
                             (formal['direct'] == 'PASS' or reviewed_direct) and
                             (formal['buddy_execution'] in ('', 'PASS') or reviewed_buddy) and
                             (formal['ruyi_execution'] in ('', 'PASS') or reviewed_ruyi) and
                             environment_identity_ok and history_ok)
        if any(execution_path_error(observed) for observed in (direct, ame, cross)):
            delivery_complete = False
        if item.get('ame') == 'native':
            for observed in (ame, cross):
                if execution_path_error(observed):
                    continue
                trap_bound = (native_trap_bound(observed)
                              and not observed.get('native_state_scope', {}).get(
                                  'trap_pre_return_unreviewed'))
                if ('simulate' in observed.get('stage', {})
                        and not native_primary_bound(observed) and not trap_bound
                        and not native_writeback_bound(observed)):
                    delivery_complete = False
        if formal['result'] == 'FAIL' and not delivery_complete:
            existing = '; '.join(dict.fromkeys(obligations))
            extra = formal['reason']
            if existing and extra.startswith(existing + '; '):
                extra = extra[len(existing) + 2:]
            elif extra == existing:
                extra = ''
            if extra:
                problems.append(item['id'] + ': ' + extra)
        if not review_ok:
            review_obligations[item['id']] = (
                'Independent instruction contract review incomplete')
        formal['delivery_evidence_complete'] = int(delivery_complete)
        final_rows.append(formal)
        if attempt and (attempt / 'result.json').is_file() and (attempt / 'input/case.json').is_file():
            try:
                path = attempt / 'input/case.json'
                if sha(path) != sha(root / item['path'] / 'case.json'):
                    raise ValueError('Attempt input differs from frozen case')
                case = load(path)
                if not isinstance(case, dict):
                    raise ValueError('Expected case object')
            except (ValueError, OSError) as exc:
                problems.append(item['id'] + ': input/case.json: ' + str(exc))
                kinds = list(filter(None, formal['failure_kinds'].split(';')))
                if 'EVIDENCE_OR_REFERENCE' not in kinds:
                    kinds.append('EVIDENCE_OR_REFERENCE')
                formal.update(result='FAIL',
                              failure_kind=formal['failure_kind'] or 'EVIDENCE_OR_REFERENCE',
                              failure_kinds=';'.join(kinds),
                              delivery_evidence_complete=0, technical_evidence_complete=0,
                              direct_functional='', buddy_functional='', ruyi_functional='',
                              buddy_compile_observed='', ruyi_compile_observed='',
                              reason=formal['reason'] + '; Case input: ' + str(exc))
                observations = json.loads(formal['observations'])
                for observation in observations.values():
                    observation.pop('functional_result', None)
                    observation['reviewed_functional_failure'] = False
                formal['observations'] = json.dumps(observations, sort_keys=True,
                                                    ensure_ascii=True)
                integrity_errors.append(problems[-1])
                emit_text(attempt / 'report.md', '# Case input unreadable\n\n'
                          'Required-obligation acceptance: FAIL\n\n' + str(exc) + '\n')
                case_obligations[item['id']] = problems[case_problem_start:]
                continue
            lines = [f'# §{item["section"]} {item["instruction"]} / {item["kind"]}',
                     '', 'Required-obligation acceptance: **' + formal['result'] + '**',
                     'Direct execution obligation: ' + formal['direct'],
                     'Buddy compilation / execution obligations: ' + (formal['buddy_compile'] or '—')
                     + ' / ' + (formal['buddy_execution'] or '—'),
                     'Ruyi compilation / execution obligations: ' + (formal['ruyi_compile'] or '—')
                     + ' / ' + (formal['ruyi_execution'] or '—'),
                     'Reason: ' + (formal['reason'] or 'All applicable checks passed'),
                     'Failure categories: ' + (formal['failure_kinds'] or 'None'),
                     'Independent instruction review: ' +
                     ('VERIFIED' if review_ok else 'REVIEW_REQUIRED'),
                     '', '### Rechecked observations by route', '```json',
                     json.dumps(json.loads(formal['observations']), indent=2, sort_keys=True),
                     '```',
                     '', 'The following sections preserve raw execution observations, '
                     'not additional final verdicts.',
                     '', '## 1. Test objective', item['purpose'], '',
                     '## 2. Input and expected results',
                     '[Test input](input/case.json) · [Case design](input/design.json) · '
                     '[Reference result](input/golden.json)', '']
            if case.get('types'):
                lines.append('Types: ' + ', '.join(
                    f'{name}={dtype}' for name, dtype in case['types'].items()))
            if 'expect_trap' in case:
                lines.append(f'Expected trap: mcause={case["expect_trap"]}')
            lines += ['', '## 3. Buddy compilation results']
            if item['group'] == 'controls' and item.get('ame') != 'native':
                lines.append('—')
            else:
                lines.append(f'- AME operation: {label(mapping)}')
                if item.get('ame') in ('paired', 'stock', 'native'):
                    lines.append(f'- Compilation stage: {label(row["ame_compile"])}')
                    lines.append(f'- Compilation route: {ame.get("route", "—")}')
                    if (attempt / 'ame/result.json').is_file():
                        lines.append('- Compilation record: [result.json](ame/result.json)')
                    if ame.get('operands'):
                        lines.append('- Dataflow check: ' +
                                     ('Passed' if ame.get('dataflow_verified') else 'Unconfirmed'))
                    if 'stock_target_lines' in ame:
                        lines.append('- Stock assembly target candidate lines: ' +
                                     (', '.join(map(str, ame['stock_target_lines'])) or 'Not found'))
                    if item.get('ame') == 'stock' and mapping == 'ASSEMBLY_ONLY_REVIEWED':
                        review = reviews.get(item['id'], reviews.get(item['instruction'], {}))
                        assembly = review['assembly_review'][item['id']]
                        lines.append('- Assembly target: ' + ('Present' if assembly['target_present']
                                                     else 'Not found'))
                        lines.append('- Assembly check: ' + cell(assembly['reason']))
                        if assembly.get('operand_review'):
                            lines.append('- Assembly operands: ' + cell(assembly['operand_review']))
                    if (ame.get('first_error') and ame.get('failed_stage') != 'simulate'
                            and ame['status'] not in ('PASS_BRIDGE_ONLY', 'PASS_NATIVE')):
                        lines.append('- Compilation information: ' + cell(ame['first_error']))
                else:
                    if item.get('mapping_limitation'):
                        lines.append('- Source-based scope: ' + item['mapping_limitation'])
                    review = reviews.get(item['id'], reviews.get(item['instruction'], {}))
                    if review.get('reason'):
                        lines.append('- Mapping: ' + cell(review['reason']))
            lines += ['', '## 4. gem5 execution results', '', '### Direct ISA']
            lines += execution_lines(dict(direct, status=status), case.get('expect', {}),
                                     functional=formal['direct_functional'],
                                     comparison=comparisons.get('Direct', ''))
            if item.get('ame') in ('paired', 'stock', 'native'):
                lines += ['', '### AME']
                lines += execution_lines(dict(ame, status=row['ame_execution']),
                                         ame.get('expected', []), bridge=True,
                                         functional=formal['buddy_functional'],
                                         comparison=comparisons.get('Buddy', ''))
                lines.append('- Paired profile: ' + str(row['paired_profile']))
                if ame.get('scalar_operand'):
                    lines.append('- Scalar operand: ' + cell(ame['scalar_operand']))
                if ame.get('writeback_address'):
                    lines.append('- Writeback address: ' + cell(ame['writeback_address']))
                if ame.get('native_state_scope'):
                    lines.append('- Native state: ' + cell(ame['native_state_scope']))
                if ame.get('control_scope'):
                    lines.append('- Control scope: ' + cell(ame['control_scope']))
                if ame.get('runtime_stage'):
                    lines.append('- Runtime stages: ' + cell(ame['runtime_stage']))
                if item.get('ame') == 'native':
                    lines.append('- Buddy main execution: ' + row['buddy_main_execution'])
                    lines.append('- Ruyi assembly: ' + row['ruyi_assembly'])
                    lines.append('- Ruyi LLVM input: ' + ame.get(
                        'ruyi_codegen', {}).get('input', 'NOT_OBSERVED'))
                    lines.append('- Ruyi main execution: ' + row['ruyi_main_execution'])
                    lines.append('- Ruyi paired profile: ' + str(row['ruyi_paired_profile']))
                if ame.get('ruyi_execution'):
                    cross = ame['ruyi_execution']
                    lines += ['', '### Ruyi', *execution_lines(
                        dict(cross, status=row['ruyi_verdict']),
                        cross.get('expected', []), bridge=True,
                        functional=formal['ruyi_functional'],
                        comparison=comparisons.get('Ruyi', ''))]
                    if cross.get('native_state_scope'):
                        lines.append('- Ruyi native state: ' + cell(cross['native_state_scope']))
                    if cross.get('scalar_operand'):
                        lines.append('- Ruyi scalar operand: ' + cell(cross['scalar_operand']))
                    lines.append('- Ruyi review observation: ' + label(row['ruyi_verdict']))
            lines += ['', '## 5. Files and commands']
            if (attempt / 'direct/command.log').is_file():
                lines.append('- [Direct ISA command](direct/command.log)')
            if direct.get('artifact'):
                artifact = direct['artifact']
                for title, filename in (('Execution log', 'run.log'),
                                        ('Target instruction', 'target.log'),
                                        ('Actual output', 'actual.txt')):
                    if (attempt / artifact / filename).is_file():
                        lines.append(f'- [{title}]({artifact}/{filename})')
            if (attempt / 'ame').is_dir():
                lines.append('- [AME compilation directory](ame/)')
            if case_issues:
                lines += ['', '## 6. Issue localization']
                for route, verdict, text in case_issues:
                    state = label(verdict)
                    lines += [f'### {route}: {state}', *text]
            emit_text(attempt / 'report.md', '\n'.join(lines) + '\n')
        case_obligations[item['id']] = problems[case_problem_start:]
    problems.extend(case_id + ': ' + reason
                    for case_id, reason in review_obligations.items())
    if (write and output_run is None and update_triage
            and 'triage-review.json' not in invalid_reviews
            and updated_triage != triage):
        emit_text(run / 'triage-review.json',
                  json.dumps(updated_triage, ensure_ascii=False, indent=2) + '\n')
    out = run / 'reports'
    for obligation in record['missing']:
        group, name, kind, *route = obligation.split('/')
        final_rows.append({
            'group': group, 'section': entries[name]['section'],
            'instruction': name, 'case': kind, 'id': 'missing:' + obligation,
            'mapping': 'REQUIRED_OBLIGATION_MISSING', 'evidence': '',
            'executed': 0, 'buddy_executed': 0, 'ruyi_executed': 0,
            'pc': '', 'word': '', 'direct': '' if route else 'FAIL',
            'buddy_compile': '', 'buddy_execution': '',
            'ruyi_compile': '', 'ruyi_execution': '', 'result': 'FAIL',
            'failure_kind': 'ENVIRONMENT_OR_SCOPE',
            'failure_kinds': 'ENVIRONMENT_OR_SCOPE', 'observations': '{}',
            'delivery_evidence_complete': 0, 'technical_evidence_complete': 0,
            'direct_functional': '', 'buddy_functional': '', 'ruyi_functional': '',
            'buddy_compile_observed': '', 'ruyi_compile_observed': '',
            'reason': 'Required test obligation missing: ' + obligation})
    fields = ['group', 'section', 'instruction', 'case', 'id', 'direct',
              'buddy_compile', 'buddy_execution', 'ruyi_compile', 'ruyi_execution',
              'result', 'failure_kind', 'reason', 'mapping', 'evidence', 'executed',
              'failure_kinds', 'observations',
              'buddy_executed', 'ruyi_executed', 'pc', 'word',
              'delivery_evidence_complete', 'technical_evidence_complete', 'direct_functional', 'buddy_functional',
              'ruyi_functional', 'buddy_compile_observed', 'ruyi_compile_observed']
    emit_csv(out / 'summary.csv', final_rows, fields)
    assertion_history(assertion_rows, assertion_attempts)
    assertion_fields = ['id', 'attempt', 'route', 'profile_identity', 'word',
                        'channel', 'logical_object', 'assertion', 'result', 'observations',
                        'required_attempts', 'repeated_mismatch', 'pass_attempts',
                        'other_mismatch_attempts', 'incomplete_attempts',
                        'incomparable_attempts', 'conflicting_history']
    emit_csv(out / 'assertions.csv', sorted(assertion_rows, key=lambda row: (
        row['id'], row['attempt'], row['route'], row['channel'], row['assertion'])),
        assertion_fields)
    coverage = []
    selected_items = {item['id']: item for item in record['items']}
    targets = [row for row in final_rows
               if row['id'] in selected_items and row['group'] != 'controls']
    # Group-wide gaps remain visible even when they are outside a focused Run.
    _, group_missing = plan(record['groups'], root=root, baseline=False)
    outside_missing = sorted(set(group_missing) - set(record['missing']))

    def buddy_configured(row):
        return selected_items[row['id']].get('ame') in ('native', 'paired', 'stock')

    def ruyi_configured(row):
        return cross_required(selected_items[row['id']])

    for group in record['groups']:
        names = sorted(name for name, entry in entries.items()
                       if entry['group'] == group and (not record.get('selection')
                       or any(row['instruction'] == name for row in targets)
                       or any(value.startswith(group + '/' + name + '/')
                              for value in record['missing'])))
        for name in names:
            subset = [row for row in targets if row['instruction'] == name]
            missing = sum(value.startswith(group + '/' + name + '/')
                          for value in record['missing'])
            passed = sum(row['result'] == 'PASS' for row in subset)
            coverage.append({
                'group': group, 'instruction': name, 'planned': len(subset),
                'pass': passed, 'fail': len(subset) - passed,
                'missing_required': missing,
                'result': 'PASS' if subset and passed == len(subset) and not missing else 'FAIL',
                'direct_pass': sum(row['direct'] == 'PASS' for row in subset),
                'buddy_required': sum(buddy_configured(row) for row in subset),
                'buddy_pass': sum(row['buddy_execution'] == 'PASS' for row in subset),
                'ruyi_required': sum(ruyi_configured(row) for row in subset),
                'ruyi_pass': sum(row['ruyi_execution'] == 'PASS' for row in subset),
                'executed': sum(row['executed'] for row in subset)})
    coverage_fields = ['group', 'instruction', 'planned', 'pass', 'fail', 'missing_required',
                       'result', 'direct_pass', 'buddy_required', 'buddy_pass',
                       'ruyi_required', 'ruyi_pass', 'executed']
    emit_csv(out / 'coverage.csv', coverage, coverage_fields)
    heading = ['# Ztt v0.6 Test Report', '',
               'Groups: ' + ', '.join(record['groups']), 'Run: ' + run.name]
    if record.get('selection'):
        heading.append('Selection: ' + cell(record['selection']))
    if 'toolchain' in record:
        heading += ['Toolchain: ' + record['toolchain']['id'],
                    'Toolchain SHA-256: ' + record['toolchain']['sha256']]
        heading.extend(name + ' commit: ' + commit for name, commit in
                       frozen_lock(run, root)['commits'].items())
    if info.get('profile'):
        heading.append('Profile: ' + str(info['profile'].get('name', '')))
    heading += ['', 'FAIL means a required test obligation was not met. '
                'It does not by itself establish a DUT bug.',
                'ABI: Direct GNU lp64d; Buddy/Ruyi LLVM and Native runtime lp64.',
                'Ruyi uses separate case-generated IR for established overloads; '
                'remaining shared-IR inputs are not independent. '
                'Native physical-state verification remains mandatory.',
                'The failure_kinds and observations columns retain concurrent causes and '
                'rechecked observations; they are not additional verdicts or root-cause claims.',
                 'Technical acceptance uses recomputed case references and actual evidence. '
                 'Independent instruction review and delivery approvals remain separate.']
    for name, subset in (('Targets', targets),
                         ('Controls', [row for row in final_rows
                                       if row['group'] == 'controls'])):
        passed = sum(row['result'] == 'PASS' for row in subset)
        heading.append(f'{name}: {len(subset)}; PASS {passed}; non-pass {len(subset)-passed}')
    registered_targets = [item for item in manifests(root) if item['group'] != 'controls']
    observed_targets = sum(bool(row['executed'] or row['buddy_executed']
                                or row['ruyi_executed']) for row in targets)
    outside = len(registered_targets) - len(targets)
    heading.append(f'Selected targets with recorded execution: {observed_targets}/{len(targets)}; '
                   f'outside selected scope: {outside}')
    heading.append('Selected Native mapping gaps: ' + str(sum(
        row['mapping'] == 'REVIEW_REQUIRED' for row in targets)))
    heading.append('Program missing targets means insufficient delivery evidence, '
                   'not necessarily an unexecuted target.')
    heading.append(f"Missing selected obligations: {len(record['missing'])}; "
                   f"group-wide gaps outside selection: {len(outside_missing)}")
    for label_name, field, applicable in (
            ('Direct', 'direct', lambda row: True),
            ('Buddy', 'buddy_execution', buddy_configured),
            ('Ruyi', 'ruyi_execution', ruyi_configured)):
        values = [row[field] for row in targets if applicable(row)]
        heading.append(f'{label_name}: {len(values)} configured; '
                       f'PASS {values.count("PASS")}; FAIL {values.count("FAIL")}')
    lines = heading + ['', '## Required-obligation acceptance', '',
                       '| Instruction | Case | Direct | Buddy compile | Buddy execution | '
                       'Ruyi compile | Ruyi execution | Result | Reason | Record |',
                       '|---|---|---|---|---|---|---|---|---|---|']
    for row in final_rows:
        link = ('[View](../' + row['evidence'] + '/report.md)'
                if row['evidence'] and (run / row['evidence'] / 'result.json').is_file()
                and (run / row['evidence'] / 'input/case.json').is_file()
                else '—')
        lines.append('| ' + ' | '.join(cell(row[key] or '—') for key in (
            'instruction', 'case', 'direct', 'buddy_compile', 'buddy_execution',
            'ruyi_compile', 'ruyi_execution', 'result', 'reason')) + ' | ' + link + ' |')
    lines += ['', '## Verified attempt outcomes', '',
              'Current and earlier sealed attempts retain their own decidable outcomes. '
              'Frozen assertion comparisons are not independent specification approvals. '
              'These rows do not replace the registered acceptance result.', '',
              '| Case | Attempt | Route | Phase | Result |',
              '|---|---|---|---|---|']
    for row in sorted([*previous_outcomes, *final_rows],
                      key=lambda value: (value['id'], value['evidence'])):
        for route, observation in json.loads(row.get('observations', '{}')).items():
            outcome = observation.get('frozen_assertion_result')
            if outcome:
                lines.append('| ' + ' | '.join(cell(value) for value in (
                    row['id'], row['evidence'], route, 'Frozen assertion comparison',
                    outcome)) + ' |')
        for route, phase, field in (
                ('Direct', 'Functional', 'direct_functional'),
                ('Buddy', 'Compilation', 'buddy_compile_observed'),
                ('Buddy', 'Functional', 'buddy_functional'),
                ('Ruyi', 'Compilation', 'ruyi_compile_observed'),
                ('Ruyi', 'Functional', 'ruyi_functional')):
            if row.get(field):
                lines.append('| ' + ' | '.join(cell(value) for value in (
                    row['id'], row['evidence'], route, phase, row[field])) + ' |')
    lines += ['', 'An empty acceptance route cell means no execution obligation was registered; '
              'the mapping investigation is recorded separately in summary.csv.',
              '[Summary](summary.csv) · [Coverage](coverage.csv) · '
              '[Diagnostics](issues.md) · [Gate](gate.json)',
              '', '[Established assertion history](assertions.csv): repeated '
              'individual mismatches are not complete-failure reproduction or '
              'root-cause findings. Trap-cause PASS is only a scoped assertion.']
    logical_failures = {(row['id'], row['logical_object'])
                        for row in assertion_rows
                        if row['result'] == 'FAIL' and row['logical_object']}
    unmapped_failures = sum(row['result'] == 'FAIL' and not row['logical_object']
                            for row in assertion_rows)
    lines += [
        f"Assertion evidence rows: {len(assertion_rows)}; "
        f"distinct mapped failed logical objects: {len(logical_failures)}; "
        f"unmapped failed rows: {unmapped_failures}.",
        'These counts are not independent component defect counts.']
    emit_text(out / 'summary.md', '\n'.join(lines) + '\n')

    issue_report = ['# Diagnostic observations', '',
                    'These are raw failure and attribution details, not final test results.', '']
    for verdict, issue_entries in issue_groups.items():
        if issue_entries:
            state = label(verdict)
            issue_report += [f'## {state}', '']
            shared = '- Cause: ' + cell(FRINT_CAUSE)
            if sum(shared in text for _, _, text in issue_entries) > 1:
                issue_report += ['Shared implementation issue: ' + FRINT_CAUSE, '']
                issue_entries = [(case_id, route, [line if line != shared else '- Cause: see shared implementation issue'
                                           for line in text])
                           for case_id, route, text in issue_entries]
            for case_id, route, text in issue_entries:
                issue_report += [f'### {case_id} / {route}', *text, '']
    if len(issue_report) == 4:
        issue_report.append('No localized issues recorded.')
    approval_problems = []
    if not source_trusted:
        approval_problems.append('Frozen research source not independently approved')
    if environment_sha256 is not None and not environment_approved:
        approval_problems.append('Actual environment identity not independently approved')
    problems.extend(approval_problems)
    environment_problems.extend(approval_problems)
    issue_report += diagnostic_obligations(
        final_rows, targets, len(registered_targets),
        review_obligations, environment_problems, global_obligations)
    if outside_missing:
        issue_report += ['', '## Group obligations outside the selected scope', '',
                         *('- ' + value for value in outside_missing)]
    if not history_ok:
        leads = []
        try:
            index = load(run / 'attempt-index.json')['attempts']
            allowed = {item['id']: item for item in record['items']}
            for name, entry in index.items():
                if entry.get('status') != 'COMPLETE' or not name.startswith('cases/'):
                    continue
                attempt = run / name
                ident = str(Path(name).parent.parent).removeprefix('cases/')
                if (ident not in allowed or attempt.is_symlink()
                        or not attempt.resolve().is_relative_to(run.resolve())):
                    continue
                if (evidence_hashes(attempt, exclude=('diagnosis.md', 'report.md'))
                        != entry['files']):
                    continue
                saved = load(attempt / 'result.json')
                if saved.get('id') != ident or saved.get('session') != entry['session']:
                    continue
                item = allowed[ident]
                observed, errors = recheck(run, item, attempt=attempt)
                candidate = []
                if not case_reference_error(item, root=root):
                    native = observed['ame']
                    for title, route, result in (
                            ('Direct', 'direct', observed['direct']),
                            ('Buddy', 'ame', native),
                            ('Ruyi', 'ruyi', native.get('ruyi_execution', {}))):
                        if route == 'ruyi' and not independent_ruyi_input(native):
                            continue
                        if functional_result(run, item, attempt, result, route, errors) == 'FAIL':
                            candidate.append(title)
                lead = (f"- `{name}`: {saved['direct']['status']}; "
                        f"{saved['ame']['status']}; "
                        f"{saved['ame'].get('ruyi_execution', {}).get('status', 'NOT_RUN')}")
                if candidate:
                    lead += '; rechecked mismatch candidates: ' + ', '.join(candidate)
                if errors:
                    lead += '; recheck incomplete: ' + cell('; '.join(errors))
                leads.append(lead)
        except (OSError, ValueError, KeyError, TypeError):
            pass
        if leads:
            issue_report += ['', '## Sealed attempts for investigation', '',
                             'Saved observations and rechecked mismatch candidates from a Run '
                             'without verified end history. Replay in a new Run before acceptance.', '', *leads]
    emit_text(out / 'issues.md', '\n'.join(issue_report) + '\n')
    evidence_complete = (bool(final_rows) and not record['missing'] and not integrity_errors
                         and environment_identity_ok and history_ok and scalar_ok
                         and native_scalar_ok and all(
                             row['technical_evidence_complete'] for row in final_rows))
    all_pass = (bool(final_rows) and environment_identity_ok and history_ok
                and scalar_ok and native_scalar_ok and not global_obligations
                and all(row['result'] == 'PASS' for row in final_rows))
    ready_for_review = (environment_identity_ok and history_ok and any(
        row['executed'] or row['buddy_executed'] or row['ruyi_executed']
        for row in targets))
    all_items = manifests(root)
    by_id = {row['id']: row for row in final_rows}
    missing_targets, missing_controls = [], []
    for item in all_items:
        row = by_id.get(item['id'], {})
        complete = row.get('delivery_evidence_complete') == 1
        if item['group'] == 'controls':
            complete = complete and row.get('result') == 'PASS'
        if not complete:
            (missing_controls if item['group'] == 'controls'
             else missing_targets).append(item['id'])
    program_outstanding = []
    if group_missing:
        program_outstanding.append('Group-wide required test obligations missing')
    if missing_targets:
        program_outstanding.append('Target cases without sufficient route evidence')
    if missing_controls:
        program_outstanding.append('Controls without all applicable route acceptances')
    if set(record['groups']) != {item['group'] for item in all_items
                                if item['group'] != 'controls'} or record.get('selection'):
        program_outstanding.append('Registered run does not cover the whole program')
    unreviewed_contracts = sorted(name for name, entry in entries.items()
                                  if entry['group'] in record['groups']
                                  and not contract_reviewed(entry, root=root))
    if unreviewed_contracts:
        program_outstanding.append('Independent instruction contract review incomplete')
    if any(cross_required(item) and item['id'] not in independent_ruyi_inputs
           for item in all_items):
        program_outstanding.append('Independent Ruyi input evidence incomplete')
    if not environment_identity_ok or environment_problems or not source_trusted:
        program_outstanding.append('Independent source or environment approval incomplete')
    if problems:
        program_outstanding.append('Registered run evidence or delivery obligations not met')
    passed = sum(row['result'] == 'PASS' for row in final_rows)
    native_counts = {
        'targets': len(targets),
        'buddy_configured': sum(buddy_configured(row) for row in targets),
        'ruyi_configured': sum(ruyi_configured(row) for row in targets),
        'buddy_pass': sum(row['buddy_execution'] == 'PASS' for row in targets),
        'ruyi_pass': sum(row['ruyi_execution'] == 'PASS' for row in targets),
        'buddy_unconfigured': sum(not buddy_configured(row) for row in targets),
        'ruyi_unconfigured': sum(not ruyi_configured(row) for row in targets),
    }
    end_path = run / 'environment/end-identity.json'
    gate = {'schema_version': 4, 'ready_for_review': ready_for_review,
            'outstanding': problems,
            'source_sha256': source_digest, 'source_independently_approved': source_trusted,
            'all_pass': all_pass, 'evidence_complete': evidence_complete,
            'finalized': True, 'required': len(final_rows), 'pass': passed,
            'fail': len(final_rows) - passed,
            'functional_fail': sum(any(row[field] == 'FAIL' for field in (
                'direct_functional', 'buddy_functional', 'ruyi_functional'))
                for row in final_rows),
            'incomplete_observation': sum(not row['technical_evidence_complete']
                                          for row in final_rows),
            'result': 'PASS' if all_pass else 'FAIL',
            'history_sha256': sha(run / 'attempt-index.json'),
            'source_identity_sha256': sha(run / 'source-identity.json'),
            'end_identity_sha256': sha(end_path) if end_path.is_file() else None,
            'all_pass_scope': 'frozen_registered_applicable_routes',
            'submission_scope': 'registered_run_only_not_program_completion',
            'selection': record.get('selection', {}),
            'missing_required': len(record['missing']),
            'group_missing_outside_selection': outside_missing,
            'program_submission_ready': not program_outstanding,
            'program_outstanding': program_outstanding,
            'program_missing_targets': missing_targets,
            'program_missing_controls': missing_controls,
            'unreviewed_contracts': unreviewed_contracts,
            'native_coverage': native_counts,
            'all_targets_native_pass': bool(targets) and environment_identity_ok and (
                history_ok and not record['missing']
                and native_counts['buddy_pass'] == native_counts['buddy_configured'] == len(targets)
                and native_counts['ruyi_pass'] == native_counts['ruyi_configured'] == len(targets)),
            'environment_outstanding': environment_problems[len(record['missing']):],
            'environment_sha256': environment_sha256,
            'environment_independently_approved': environment_approved,
            'execution_outstanding': {
                'global': global_obligations, 'cases': case_obligations},
            'independent_review_outstanding': review_obligations,
            'submission_ready': not problems}

    if 'toolchain' in record:
        gate['toolchain'] = record['toolchain']
    if checked is not None:
        # Revalidate the sealed Run after constructing every derived result.
        verify_history(run)
        if sha(run / 'attempt-index.json') != history_digest:
            raise ValueError('Execution history changed during report')
    source_root(run)
    if write:
        emit_text(out / 'gate.json', json.dumps(gate, ensure_ascii=False, indent=2) + '\n')
        staged = []
        try:
            for path, content, fields in pending_reports:
                target = report_path(path)
                with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as stream:
                    temporary = Path(stream.name)
                staged.append((temporary, target))
                if fields is None:
                    temporary.write_text(content, encoding='utf-8')
                else:
                    csv_file(temporary, content, fields)
            # Only derived reports are replaced. A missing gate prevents
            # acceptance if publication is interrupted between replacements.
            if checked is not None and sha(run / 'attempt-index.json') != history_digest:
                raise ValueError('Execution history changed during report staging')
            gate_target = report_path(out / 'gate.json')
            gate_target.unlink(missing_ok=True)
            for temporary, target in staged:
                if target != gate_target:
                    temporary.replace(target)
            for temporary, target in staged:
                if target == gate_target:
                    temporary.replace(target)
        finally:
            for temporary, _ in staged:
                temporary.unlink(missing_ok=True)
    else:
        try:
            if load(out / 'gate.json') != gate:
                report_errors.append('Gate differs from rechecked evidence')
        except (OSError, ValueError):
            report_errors.append('Gate missing or invalid')
    return integrity_errors + report_errors if verify_only else problems + report_errors



def publish_archive(path, output, *, limit=80_000_000):
    """Publish a checked ZIP or lossless, independently checked ZIP volumes."""
    path = Path(path)
    size = path.stat().st_size
    if size <= limit:
        final = output / path.name
        if final.exists() or final.is_symlink():
            raise ValueError('Submission archive already exists: ' + str(final))
        path.replace(final)
        return [final]

    chunk_size = limit - min(1_000_000, limit // 4)
    total = (size + chunk_size - 1) // chunk_size
    digest = sha(path)
    volumes = []
    with path.open('rb') as source:
        for index in range(1, total + 1):
            offset = source.tell()
            chunk = source.read(chunk_size)
            volume = path.with_name(f'{path.stem}.part{index:03d}.zip')
            metadata = {
                'archive': path.name, 'archive_bytes': size,
                'archive_sha256': digest, 'index': index, 'total': total,
                'offset': offset, 'chunk_bytes': len(chunk),
                'chunk_sha256': hashlib.sha256(chunk).hexdigest(),
            }
            with zipfile.ZipFile(volume, 'w', compression=zipfile.ZIP_STORED) as archive:
                archive.writestr('chunk.bin', chunk)
                archive.writestr('VOLUME.json', json.dumps(metadata, indent=2) + '\n')
            if volume.stat().st_size > limit:
                raise ValueError('Submission volume exceeds size limit: ' + volume.name)
            volumes.append(volume)
    if verify_archive_volumes(volumes, limit=limit) != (size, digest):
        raise ValueError('Submission volumes differ from original archive')
    if sha(path) != digest:
        raise ValueError('Submission archive changed during volume creation')
    targets = [output / volume.name for volume in volumes]
    if any(target.exists() or target.is_symlink() for target in targets):
        raise ValueError('Submission volume already exists')
    published = []
    try:
        for volume, target in zip(volumes, targets):
            volume.replace(target)
            published.append(target)
    except BaseException:
        for target in published:
            target.unlink()
        raise
    return targets


def _verify_review_archive(archive, name, expected=None):
    """Verify the review ZIP inventory, manifest and complete member bytes."""
    prefix = name + '/'
    manifest_name = prefix + 'SHA256SUMS'
    members = [member.filename for member in archive.infolist()
               if not member.is_dir()]
    if len(set(members)) != len(members) or manifest_name not in members:
        raise ValueError('Submission archive inventory differs')
    manifest_bytes = archive.read(manifest_name)
    manifest = {}
    for line in manifest_bytes.decode('utf-8').splitlines():
        digest, relative = line.split('  ', 1)
        path = Path(relative)
        key = prefix + relative
        if (not re.fullmatch(r'[0-9a-f]{64}', digest)
                or not relative or path.is_absolute()
                or '..' in path.parts or path.as_posix() != relative
                or '\\' in relative
                or key in manifest or key == manifest_name):
            raise ValueError('Invalid submission checksum entry: ' + relative)
        manifest[key] = digest
    manifest[manifest_name] = hashlib.sha256(manifest_bytes).hexdigest()
    if set(members) != set(manifest) or (expected is not None and manifest != expected):
        raise ValueError('Submission archive inventory or manifest differs')
    # Reading every member to EOF checks its CRC as well as its SHA-256.
    for member, digest in manifest.items():
        with archive.open(member) as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != digest:
                raise ValueError('Submission archive content differs: ' + member)


def verify_archive_volumes(volumes, *, limit=80_000_000):
    """Check ordered volumes and verify the reconstructed review ZIP."""
    reconstructed = hashlib.sha256()
    offset = 0
    identity = None
    scratch = ROOT / 'tmp'
    scratch.mkdir(exist_ok=True)
    try:
        with tempfile.TemporaryFile(dir=scratch) as restored:
            for index, volume in enumerate(volumes, 1):
                if volume.stat().st_size > limit:
                    raise ValueError('Submission volume exceeds size limit: ' + volume.name)
                with zipfile.ZipFile(volume) as archive:
                    if sorted(archive.namelist()) != ['VOLUME.json', 'chunk.bin']:
                        raise ValueError('Submission volume members differ: ' + volume.name)
                    metadata = json.loads(archive.read('VOLUME.json'))
                    chunk = archive.read('chunk.bin')
                current = (metadata['archive'], metadata['archive_bytes'],
                           metadata['archive_sha256'], metadata['total'])
                if identity is None:
                    identity = current
                if (current != identity or metadata['total'] != len(volumes)
                        or metadata['index'] != index or metadata['offset'] != offset
                        or not chunk or metadata['chunk_bytes'] != len(chunk)
                        or metadata['chunk_sha256'] != hashlib.sha256(chunk).hexdigest()):
                    raise ValueError('Submission volume identity differs: ' + volume.name)
                reconstructed.update(chunk)
                restored.write(chunk)
                offset += len(chunk)
            if (identity is None or offset != identity[1]
                    or reconstructed.hexdigest() != identity[2]):
                raise ValueError('Reconstructed submission archive differs')
            restored.seek(0)
            with zipfile.ZipFile(restored) as archive:
                _verify_review_archive(archive, Path(identity[0]).stem)
    except zipfile.BadZipFile as exc:
        raise ValueError('Invalid submission ZIP: ' + str(exc)) from exc
    return identity[1], identity[2]


def package(run, draft=False, *, output=None):
    if not draft and os.environ.get('AME_TRUSTED_SOURCE_SHA256') != source_fingerprint_digest(
            load(run / 'source-sha256.json')):
        raise ValueError('Independent frozen source approval required for submission')
    checked_reports = evidence_hashes(run / 'reports') if not draft else None
    if not draft:
        problems = report(run, write=False)
        if problems:
            raise ValueError(f'{len(problems)} open items: run report to refresh delivery status; '
                             'see reports/gate.json')
        if evidence_hashes(run / 'reports') != checked_reports:
            raise ValueError('Reports changed during submission review')
        gate = load(run / 'reports/gate.json')
        record = scope(run)
        if (not record.get('selection')
                and set(record['groups']) == {entry['group'] for entry in registry(ROOT).values()}
                and not gate['program_submission_ready']):
            raise ValueError('Full program submission obligations not met; use --draft')
    groups = scope(run)['groups']
    name = 'AME_Dialect_' + '-'.join(groups) + '_' + run.name
    name += '_DRAFT_' if draft else '_Submission_'
    name += timestamp()
    output = ROOT / 'deliveries' if output is None else output
    output.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        dest = Path(tmp) / name
        dest.mkdir()
        # Keep the source identity with actual case inputs and evidence.
        snapshot = load(run / 'source-sha256.json')
        output_run = dest / 'runs' / run.name
        if draft:
            report(run, write=True, output_run=output_run)
        omitted_diagnoses = []
        for folder in ('reports', 'environment', 'scalar'):
            if folder == 'reports' and draft:
                continue
            if (run / folder).is_dir():
                checked = (checked_reports if folder == 'reports'
                           else evidence_hashes(run / folder))
                shutil.copytree(run / folder, output_run / folder)
                if evidence_hashes(output_run / folder) != checked:
                    raise ValueError('Submission copy differs: ' + folder)
                if folder == 'scalar':
                    for relative in load(run / 'attempt-index.json')['attempts']:
                        if relative.startswith('scalar/'):
                            diagnosis = output_run / relative / 'diagnosis.md'
                            if diagnosis.is_file():
                                omitted_diagnoses.append(
                                    diagnosis.relative_to(output_run).as_posix())
                                diagnosis.unlink()
        for filename in ('selected-scope.json', 'attempt-index.json',
                         'source-sha256.json', 'source-identity.json'):
            shutil.copy2(run / filename, output_run / filename)
        for session in (run / 'preflight-checks').glob('*/session.json'):
            target = output_run / session.parent.relative_to(run)
            shutil.copytree(session.parent, target)
            if evidence_hashes(target) != evidence_hashes(session.parent):
                raise ValueError('Submission session copy differs: ' + session.parent.name)
        for review_name in ('mapping-review.json', 'triage-review.json'):
            if (run / review_name).is_file():
                shutil.copy2(run / review_name, output_run / review_name)
        all_attempts = load(run / 'attempt-index.json')['attempts']
        selected = {name for name in all_attempts if name.startswith('cases/')}
        references = '\n'.join(read(run / name) for name in
                               ('mapping-review.json', 'triage-review.json')
                               if (run / name).is_file())
        with (output_run / 'reports/summary.csv').open(encoding='utf-8-sig', newline='') as stream:
            final_rows = {row['evidence']: row for row in csv.DictReader(stream)}
        from collections import Counter
        counts = Counter(str(Path(relative).parent) for relative in all_attempts)
        trace_excerpts, omitted_files = {}, []
        for relative in sorted(selected):
            if (relative not in all_attempts or not relative.startswith('cases/')
                    or not (run / relative).resolve().is_relative_to(run.resolve())):
                raise ValueError('Invalid submission attempt: ' + relative)
            attempt = run / relative
            target = output_run / relative
            value = load(attempt / 'result.json') if (attempt / 'result.json').is_file() else {}
            direct, ame = value.get('direct', {}), value.get('ame', {})
            passed = (direct.get('status') == 'PASS' and ame.get('status') in
                      ('PASS_NATIVE', 'PASS_BRIDGE_ONLY', 'NOT_APPLICABLE_CONTROL')
                      and (ame.get('status') != 'PASS_NATIVE' or
                           ame.get('ruyi_execution', {}).get('status') == 'PASS_NATIVE'))
            row = final_rows.get(relative, {})
            passed = passed and row.get('result') == 'PASS'
            # Preserve complete traces for non-passing and repeated attempts.
            repeated = counts[str(Path(relative).parent)] > 1
            for file in attempt.rglob('*'):
                if not file.is_file():
                    continue
                rel = file.relative_to(attempt)
                if rel == Path('diagnosis.md'):
                    omitted_diagnoses.append(file.relative_to(run).as_posix())
                    continue
                if not draft and rel.as_posix() not in all_attempts[relative]['files'] and (
                        rel.as_posix() != 'report.md'):
                    raise ValueError('Unsealed submission evidence: ' + str(file))
                if (passed and not repeated and relative not in references and
                        (file.name in ('stats.txt', 'config.dot', 'citations.bib')
                         or file.name == 'config.ini' and (file.parent / 'config.json').is_file())):
                    if not draft and sha(file) != all_attempts[relative]['files'][rel.as_posix()]:
                        raise ValueError('Omitted optional evidence differs from seal: ' + str(file))
                    omitted_files.append(file.relative_to(run).as_posix())
                    continue
                output_file = target / rel
                if draft and rel == Path('report.md') and output_file.is_file():
                    continue
                output_file.parent.mkdir(parents=True, exist_ok=True)
                if (file.name == 'exec.log' and file.parent.name == 'm5out'
                        and passed and not repeated and relative not in references):
                    # These are literal trace excerpts, not regenerated execution.
                    output_file = output_file.with_name('exec-excerpt.log')
                    ranges = []
                    original_digest = hashlib.sha256()
                    first = last = None
                    with file.open('rb') as stream:
                        for number, line in enumerate(stream, 1):
                            original_digest.update(line)
                            if b'ztt_ame_acquire' in line and first is None:
                                first = number
                            if b'ztt_ame_release' in line:
                                last = number
                    if first is not None and last is not None and first < last:
                        # Retain every instruction through the last release, including
                        # ordinary register writes and memory/CSR dependencies.
                        excerpt_source = hashlib.sha256()
                        with file.open('rb') as stream, output_file.open('wb') as excerpt:
                            for number, line in enumerate(stream, 1):
                                excerpt_source.update(line)
                                if number <= last or re.search(
                                        rb'FAULTING|ztt_|@(?:main\b|verify_generated|r4_)|\bcsr', line):
                                    excerpt.write(line)
                                    if ranges and ranges[-1][1] == number - 1:
                                        ranges[-1][1] = number
                                    else:
                                        ranges.append([number, number])
                        if excerpt_source.hexdigest() != original_digest.hexdigest():
                            raise ValueError('Trace changed during excerpt: ' + str(file))
                    if not ranges:
                        output_file.unlink(missing_ok=True)
                        shutil.copy2(file, target / rel)
                    else:
                        trace_excerpts[file.relative_to(run).as_posix()] = {
                            'original_sha256': original_digest.hexdigest(),
                            'excerpt': output_file.relative_to(output_run).as_posix(),
                            'excerpt_sha256': sha(output_file), 'line_ranges': ranges,
                        }
                else:
                    shutil.copy2(file, output_file)
        if not draft:
            index = load(output_run / 'attempt-index.json')
            for session_id in index['sessions']:
                session = load(output_run / 'preflight-checks' / session_id / 'session.json')
                for phase in ('start', 'end'):
                    record = session[phase]
                    if evidence_hashes(output_run / record['path'],
                                       exclude=('end-identity.json',)) != record['files']:
                        raise ValueError('Submission environment differs from session seal: ' + session_id)
            marker = load(output_run / 'environment/end-identity.json')
            if (marker['versions_sha256'] != sha(output_run / 'environment/versions.json')
                    or marker['session_sha256'] != sha(output_run / 'preflight-checks'
                                                       / marker['session'] / 'session.json')):
                raise ValueError('Submission session marker differs')
            if (index['attempts'] != all_attempts
                    or sha(output_run / 'attempt-index.json') != gate['history_sha256']
                    or sha(run / 'attempt-index.json') != gate['history_sha256']):
                raise ValueError('Submission attempt index differs from the verified report')
            for relative, record in all_attempts.items():
                if relative.startswith('scalar/') and evidence_hashes(
                        output_run / relative, exclude=('diagnosis.md', 'report.md')) != record['files']:
                    raise ValueError('Submission scalar evidence differs from seal: ' + relative)
            omitted = set(omitted_files)
            for relative in selected:
                expected = {}
                for rel, digest in all_attempts[relative]['files'].items():
                    original = (Path(relative) / rel).as_posix()
                    if original in trace_excerpts:
                        entry = trace_excerpts[original]
                        if entry['original_sha256'] != digest:
                            raise ValueError('Trace excerpt source differs from seal: ' + original)
                        excerpt = Path(entry['excerpt']).relative_to(relative).as_posix()
                        expected[excerpt] = entry['excerpt_sha256']
                    elif original not in omitted:
                        expected[rel] = digest
                actual = evidence_hashes(output_run / relative,
                                         exclude=('diagnosis.md', 'report.md'))
                if actual != expected:
                    raise ValueError('Submission evidence inventory differs from seal: ' + relative)
        source_root(run)
        # The original index is not rewritten to match the reduced archive.
        # Record omitted attempts and literal trace ranges explicitly.
        dump(output_run / 'submission-evidence.json', {
            'included_attempts': sorted(selected),
            'omitted_case_attempts': sorted(set(all_attempts) - selected - {
                name for name in all_attempts if name.startswith('scalar/')}),
            'trace_excerpts': trace_excerpts,
            'omitted_optional_files': sorted(omitted_files),
            'omitted_unreviewed_diagnoses': sorted(omitted_diagnoses),
            'original_index_sha256': sha(run / 'attempt-index.json'),
            'original_scope_sha256': sha(run / 'selected-scope.json'),
            'original_source_sha256': sha(run / 'source-sha256.json'),
            'omitted_source_files': sorted(name for name in snapshot
                                           if not name.startswith('runs/')),
            'source_identity': load(run / 'source-identity.json'),
            'complete_offline_verify_archive': False,
        })
        (dest / 'SUBMISSION.md').write_text(
            f'# Ztt v0.6 Test Results\n\nGroups: {", ".join(groups)}\n\n'
            + ('Status: interim results (DRAFT)\n\n' if draft else
               'Status: registered scope evidence (not a DUT PASS claim)\n\n')
            + ('Selection: ' + cell(scope(run)['selection']) + '\n\n'
               if scope(run).get('selection') else '')
            + f'- [Test report](runs/{run.name}/reports/summary.md)\n'
            f'- [Case results](runs/{run.name}/reports/summary.csv)\n'
            f'- [Instruction coverage](runs/{run.name}/reports/coverage.csv)\n'
            f'- [Acceptance scope](runs/{run.name}/reports/gate.json)\n'
            f'- [Issues](runs/{run.name}/reports/issues.md)\n'
            f'- [Source fingerprint](runs/{run.name}/source-sha256.json)\n'
            f'- [Evidence index](runs/{run.name}/submission-evidence.json)\n'
            '- [File checksums](SHA256SUMS)\n\n'
            'See each case directory for commands, actual inputs, assertions, build artifacts and target logs.\n'
            'Successful exec-excerpt.log files contain real trace excerpts; full original evidence remains in the local Run.\n'
            'The package does not duplicate the complete project source. See Run metadata for source identity and scope hashes.\n'
            'Local diagnosis.md notes are excluded; see the rechecked issues report and review records.\n'
            'The package covers only the registered run scope, not completion of program-wide research.\n'
            'This package supports research review; full offline verify requires the exact original source version and Run.\n',
            encoding='utf-8')
        # Report links must point to material actually included in the archive.
        for page in output_run.rglob('*.md'):
            if page.name not in ('summary.md', 'report.md'):
                continue
            for link in re.findall(r'\[[^\]\n]+\]\(([^)\n]+)\)', read(page)):
                if not (page.parent / link).exists():
                    if not draft:
                        raise ValueError('Submission report link missing: ' + link)
        files = sorted(p for p in dest.rglob('*') if p.is_file())
        (dest / 'SHA256SUMS').write_text(''.join(
            f'{sha(p)}  {p.relative_to(dest)}\n' for p in files), encoding='utf-8')
        path = shutil.make_archive(str(Path(tmp) / name), 'zip', root_dir=tmp, base_dir=name)
        with zipfile.ZipFile(path) as archive:
            expected = {name + '/' + p.relative_to(dest).as_posix(): sha(p)
                        for p in [*files, dest / 'SHA256SUMS']}
            _verify_review_archive(archive, name, expected)
        published = publish_archive(Path(path), output)
    for final in published:
        print(final)
    return published[0] if len(published) == 1 else tuple(published)
