"""ISA and AME compiler backends."""
import copy
import hashlib
import math
import os
import re
import shlex
import shutil
from pathlib import Path
import struct
import subprocess

from .toolchains import live_lock
from .preflight import verify_runtime_inputs
from .common import ROOT, dump, invoke, load, read, sha, record_stage_failure
from .verification import (bridge_evidence, direct_evidence, elf_word,
                           machine_word, trace_match, paired_profile, elf_symbols,
                           native_observation_evidence, primary_raw_evidence,
                           primary_register_lifecycle, special_evidence, elf_bytes,
                           leaf_dataflow_case, instruction_bytes, primary_state_verified,
                           guest_trap)
from .inventory import encoding_rows
from .generator import (NATIVE_F32_REFERENCES, leaf_element, r4_contract,
                        r4_mlir, ruyi_ir, special_signature, uses_official_matmul_example)
from .probe import special_probe
from .reference.datatype import descriptor_bits
from .reference.integer import interpret


AME_LOWER_FLAGS = ('--lower-ame', '--convert-linalg-to-loops', '--lower-affine',
                   '--convert-scf-to-cf', '--expand-strided-metadata', '--lower-affine',
                   '--convert-cf-to-llvm', '--convert-arith-to-llvm', '--convert-math-to-llvm',
                   '--convert-func-to-llvm', '--finalize-memref-to-llvm',
                   '--reconcile-unrealized-casts')


def artifact_hashes(log, paths):
    return {os.path.relpath(path, log.parent): sha(path) for path in paths}


def bound_invoke(command, log, env, inputs=(), outputs=(), *, timeout=600,
                 retain_partial=False):
    before = artifact_hashes(log, inputs)
    rc = invoke(command, log, env, timeout=timeout)
    record = {'inputs': before, 'inputs_after': {}, 'exit': rc,
              'outputs': {}, 'log_sha256': sha(log)}
    errors = []
    captured = outputs if rc == 0 else (
        [path for path in outputs if path.is_file()] if retain_partial else ())
    for key, paths in (('inputs_after', inputs), ('outputs', captured)):
        for path in paths:
            try:
                record[key].update(artifact_hashes(log, [path]))
            except OSError as exc:
                errors.append(f'{key}: {path.name}: {exc}')
    if before != record['inputs_after']:
        errors.append('Stage changed its input: ' + log.name)
    if errors:
        record['artifact_error'] = '; '.join(errors)
    dump(log.with_suffix('.artifacts.json'), record)
    if errors:
        raise ValueError(record['artifact_error'])
    return rc


def verify_bound_stage(log, inputs=(), outputs=(), *, retain_partial=False):
    record = load(log.with_suffix('.artifacts.json'))
    if record.get('artifact_error'):
        raise ValueError(record['artifact_error'])
    exits = re.findall(r'^\[exit=(-?\d+)\]$', read(log), re.M)
    if len(exits) != 1:
        raise ValueError('Missing stage exit: ' + log.name)
    rc = int(exits[0])
    expected = artifact_hashes(log, inputs)
    captured = outputs if rc == 0 else (
        [path for path in outputs if path.is_file()] if retain_partial else ())
    if (record['inputs'] != expected or record['inputs_after'] != expected
            or record['exit'] != rc or record['log_sha256'] != sha(log)
            or record['outputs'] != (
                artifact_hashes(log, captured))):
        raise ValueError('Stage artifact identity differs: ' + log.name)
    return rc


def verify_frontend_artifacts(dest):
    evidence = dest / 'evidence'
    for name, inputs, outputs in (
            ('verify', ['input.mlir'], []),
            ('lower', ['input.mlir'], ['lowered.mlir']),
            ('translate', ['lowered.mlir'], ['buddy.ll'])):
        log = dest / (name + '.log')
        if not log.is_file():
            return False
        if verify_bound_stage(log, [evidence / path for path in inputs],
                              [evidence / path for path in outputs]):
            return False
    return True


def direct(item, source, attempt, env, controls_ok, *, root=ROOT):
    path = attempt / 'direct'
    path.mkdir(parents=True)
    local = env.copy()
    local['ZTT_RESULTS'] = str(path / 'artifacts')
    case = load(source / 'case.json')
    runner = root / 'isa/run.sh'
    special = ((item.get('ame') == 'native' and r4_contract(item) == 'special')
                            or item['kind'] in ('highest-m', 'unsupported-zero-type'))
    boundary = ('full' if special else 'leaf' if leaf_dataflow_case(case) else
                'state' if 'expect_trap' in case else '')
    local.pop('AME_SUITE_BOUNDARY', None)
    if boundary:
        local['AME_SUITE_BOUNDARY'] = boundary
    extended = bool(boundary or case.get('state_probe') or case.get('approximation'))
    local.update(ZTT_BUILD_ONLY='0', ZTT_TRACE='1')
    lab = path / 'probe'
    try:
        if extended:
            # Use the original runner and runtime with only the recipe replaced.
            lab.mkdir()
            for name in ('run.sh', 'main.c', 'trap.S', 'case_checks.h'):
                (lab / name).symlink_to(root / 'isa' / name)
            (lab / 'case_recipe.py').symlink_to(root / 'suite/probe.py')
            runner = lab / 'run.sh'
        rc = invoke(['bash', runner, 'case', source / 'case.json'],
                    path / 'command.log', local)
    finally:
        if extended and lab.is_dir():
            for link in lab.iterdir():
                link.unlink()
            lab.rmdir()
    folders = list((path / 'artifacts').glob('case.*'))
    if len(folders) == 1:
        result = direct_evidence(
            load(source / 'case.json'), folders[0], rc, controls_ok, root=root,
            trap_observation=load(source / 'design.json').get('trap_observation'),
            special_direct=((item.get('ame') == 'native' and r4_contract(item) == 'special')
                            or item['kind'] in ('highest-m', 'unsupported-zero-type')))
        result['artifact'] = str(folders[0].relative_to(attempt))
    else:
        result = {'status': 'OBLIGATION_FAILED', 'exit': rc, 'reason': 'No unique artifact directory'}
    result['controls_ok'] = controls_ok
    result['route'] = 'DIRECT_ISA'
    attribute_route_failure(result, 'Direct', 'direct')
    dump(path / 'result.json', result)
    return result


NATIVE_STAGES = ('verify', 'lower', 'translate', 'stock', 'object',
                 'build', 'disassemble', 'simulate')


def native_checker(item, source, root):
    """Reuse the official checker with only a native call and ownership setup."""
    case = load(source / 'case.json')
    family = r4_contract(item)
    if family == 'special':
        return special_probe(case, root)[1], read(root / 'isa/case_checks.h')
    if family not in ('accumulator', 'matrix', 'scalar', 'unary', 'destination'):
        raise ValueError('No reviewed native execution contract: ' + item['instruction'])
    expected = load(source / 'golden.json')['m3' if family == 'accumulator' else 'm2']
    scalar = family == 'scalar'
    unary = family == 'unary'
    destination = family == 'destination'
    floating = leaf_element(item, case) == 'f32'
    extended = item.get('reference') != 'exact_i32_product'
    fields = case['fields']
    if destination:
        seed = case['tiles']['m2']
        a = b = None
    elif scalar or unary:
        source_role = 'ms2' if scalar else 'ms1'
        b = case['tiles'][f"m{fields[source_role]}"]
        seed = case['tiles']['m2']
        a = None
    else:
        a, b, seed = (case['tiles'][key] for key in ('m0', 'm1', 'm2'))
    if family == 'accumulator':
        if (fields != {'acc': 0, 'ms1': 0, 'ms2': 1}
                or set(case['tiles']) not in ({'m0', 'm1', 'm2'},
                                             {'m0', 'm1', 'm2', 'm3'})
                or set(case['types']) != {'m0', 'm1', 'm2', 'm3', 'acc0'}
                or case.get('before') != [['mmov.a.m', {'acc': 0, 'ms': 2}]]
                or case.get('after') != [['mmov.m.a', {'md': 3, 'acc': 0}]]
                or case.get('buffers') or case.get('expect_trap')):
            raise ValueError('Native accumulator layout differs from case')
    else:
        roles = {'md', 'rs1', 'ms2'} if scalar else (
            {'md', 'ms1'} if unary else {'md'} if destination else {'md', 'ms1', 'ms2'})
        expected_tiles = {f'm{fields[key]}' for key in roles - {'rs1'}}
        if (set(fields) != roles or fields['md'] != 2
                or set(case['tiles']) != expected_tiles
                or set(case['types']) != expected_tiles
                or len(expected_tiles) != (1 if destination else 2 if scalar or unary else 3)
                or case.get('before') or case.get('after') or case.get('buffers')
                or case.get('expect_trap') or case.get('approximation')
                or (scalar and (fields['rs1'] != 10 or set(case['registers']) != {'a0'}))):
            raise ValueError('Native leaf-kernel operand layout differs from case')
        if family == 'matrix' and (fields['ms1'], fields['ms2']) != (0, 1):
            raise ValueError('Native binary input layout differs from case')
    swapped = item['kind'] == 'swap'
    if (item['instruction'] == 'mmulacc.2d'
            and item.get('reference') != 'exact_f32_matmul'):
        values = [int(x) for x in read(source / 'input.txt').split()]
        if len(values) != 48:
            raise ValueError('Expected the official 4x4 input layout')
        a, b, seed = values[:16], values[16:32], values[32:]
        if [b if swapped else a, a if swapped else b, seed] != [
                case['tiles'][key] for key in ('m0', 'm1', 'm2')]:
            raise ValueError('Native inputs differ from the direct case')
        if expected != [int(x) for x in read(source / 'expected.txt').split()]:
            raise ValueError('Native expected data differs from the golden result')
    if any(len(values) != 16 for values in (a, b, seed, expected) if values is not None):
        raise ValueError('Expected fixed 4x4 32-bit inputs and answer')
    arrays = {'c_seed': seed, 'expected': expected}
    if b is not None:
        arrays = {'b': b, **arrays}
    if a is not None:
        arrays = {'a': a, **arrays}
    if extended:
        descriptor = descriptor_bits(case['types']['m2'])
        if any(descriptor_bits(dtype) != descriptor for dtype in case['types'].values()):
            raise ValueError('Native leaf kernel requires a common 32-bit descriptor')
        if (descriptor & 0xff != 32
                or floating != (descriptor == descriptor_bits('f32'))):
            raise ValueError('Native static type and descriptor differ')
        arrays = {name: [interpret(word, 32, True) for word in values]
                  for name, values in arrays.items()}
    header = '\n'.join(
        f'_Alignas(16) static const int32_t {name}[16] = '
        + '{' + ', '.join(map(str, numbers)) + '};'
        for name, numbers in arrays.items()) + '\n'
    checker = read(root / 'pilot/check.c')
    checker = checker.replace(
        '    if (n != 4 || uds != 32',
        '    fprintf(stderr, "N=%lu UDS=%lu owner=%lu MS=%lu\\n",\n'
        '            n, uds, owner & 1, (mstatus >> 23) & 3);\n'
        '    if (n != 4 || uds != 32')
    declaration = ('extern void ame_matmul(uint64_t, uint64_t, const int32_t *,\n'
                   '                       const int32_t *, int32_t *);'
                   if family == 'accumulator' else
                   'extern void ame_elementwise(uint64_t, const int32_t *,\n'
                   '                            const int32_t *, int32_t *);')
    if scalar:
        declaration = ('extern void ame_elementwise(uint64_t, int64_t,\n'
                       '                            const int32_t *, int32_t *);')
    if destination:
        declaration = 'extern void ame_elementwise(uint64_t, int32_t *);'
    if unary:
        declaration = ('extern void ame_elementwise(uint64_t, const int32_t *,\n'
                       '                            int32_t *);')
    checker = checker.replace(
        'extern void ame_case(int32_t *c, const int32_t *a, const int32_t *b);\n'
        'extern int ztt_case_status;',
        declaration)
    acquire = machine_word({'instruction': 'ame.acquire',
                            'fields': {'rd': 10, 'rs1': 0}}, root=root)
    release = machine_word({'instruction': 'ame.release', 'fields': {}}, root=root)
    args = 'b, a' if swapped else 'a, b'
    descriptor = descriptor_bits(case['types']['m2'])
    if family == 'accumulator':
        acc_descriptor = descriptor_bits(case['types']['acc0'])
        invocation = f'ame_matmul(0x{descriptor:x}UL, 0x{acc_descriptor:x}UL, {args}, c)'
    else:
        invocation = f'ame_elementwise(0x{descriptor:x}UL, {args}, c)'
    setup = ''
    if destination:
        invocation = f'ame_elementwise(0x{descriptor:x}UL, c)'
    if unary:
        invocation = f'ame_elementwise(0x{descriptor:x}UL, b, c)'
    if scalar:
        value = case['registers']['a0']
        invocation = f'ame_elementwise(0x{descriptor:x}UL, (int64_t){value}, b, c)'
        if 'amestype' in case.get('csrs', {}):
            stype = int(case['csrs']['amestype'], 0)
            setup = (f'    __asm__ volatile("csrw 0xcc2, %0" : : '
                     f'"r"(0x{stype:x}UL) : "memory");\n')
    if extended:
        for name, csr in (('amefflags', 0xcc4), ('amexsat', 0xcc5)):
            initial = case.get('csrs', {}).get(name, 0)
            setup += (f'    __asm__ volatile("csrw 0x{csr:x}, %0" : : '
                      f'"r"({initial}UL) : "memory");\n')
    start = checker.index('    ame_case(c, a, b);')
    end = checker.index('    for (unsigned i = 0; i < 16; i += 4)', start)
    call = f'''    register unsigned long acquired __asm__("a0");
    __asm__ volatile(".word 0x{acquire:08x}" : "=r"(acquired) : : "memory");
    if (!(acquired & 1)) {{
        fprintf(stderr, "BLOCKED native acquire\\n");
        return 2;
    }}
{setup}    unsigned long before, after;
    unsigned long flags_before, flags_after, sat_before, sat_after;
    unsigned long type_before, type_after;
    __asm__ volatile("csrr %0, 0x800" : "=r"(before) : : "memory");
    __asm__ volatile("csrr %0, 0xcc4" : "=r"(flags_before) : : "memory");
    __asm__ volatile("csrr %0, 0xcc5" : "=r"(sat_before) : : "memory");
    __asm__ volatile("csrr %0, 0xcc2" : "=r"(type_before) : : "memory");
    {invocation};
    __asm__ volatile("csrr %0, 0x800" : "=r"(after) : : "memory");
    __asm__ volatile("csrr %0, 0xcc4" : "=r"(flags_after) : : "memory");
    __asm__ volatile("csrr %0, 0xcc5" : "=r"(sat_after) : : "memory");
    __asm__ volatile("csrr %0, 0xcc2" : "=r"(type_after) : : "memory");
    __asm__ volatile(".word 0x{release:08x}" : : : "memory");
    __asm__ volatile("csrr %0, 0xcc3" : "=r"(owner) : : "memory");
    fprintf(stderr, "NATIVE_CSR flags=%lu/%lu sat=%lu/%lu type=%lu/%lu\\n",
            flags_before, flags_after, sat_before, sat_after, type_before, type_after);
    fprintf(stderr, "NATIVE_STATE before=%lu after=%lu owner=%lu\\n",
            before, after, owner & 1);
    if (before || after || (owner & 1)) {{
        fprintf(stderr, "BLOCKED native state\\n");
        return 2;
    }}
'''
    checker = checker[:start] + call + checker[end:]
    checker = checker.replace('#include "case_data.h"', '''#include "case_data.h"
#ifdef R4_OBSERVE
extern uint64_t r4_observed[2][40];
#endif''')
    checker = checker.replace('    register unsigned long acquired', '''#ifdef R4_OBSERVE
    __asm__ volatile("csrs mstatus, %0\\ncsrw fflags, zero"
                     : : "r"(0x6000UL) : "memory");
#endif
    register unsigned long acquired''')
    checker = checker.replace('    if (before || after || (owner & 1))', '''    fprintf(stderr, "NATIVE_OUTPUT_ADDRESS 0x%lx\\n", (unsigned long)(uintptr_t)c);
#ifdef R4_OBSERVE
    for (unsigned phase = 0; phase < 2; ++phase)
        for (unsigned i = 0; i < 40; ++i)
            fprintf(stderr, "R4_OBS %u %u %lx\\n", phase, i,
                    (unsigned long)r4_observed[phase][i]);
#endif
    if (before || after || (owner & 1))''')
    # Preserve the real output and guard even when the kernel reports UN.
    # Normal arithmetic assertions remain unreachable on a rejected tuple.
    blocked = ('    if (before || after || (owner & 1)) {\n'
               '        fprintf(stderr, "BLOCKED native state\\n");\n'
               '        return 2;\n    }\n')
    checker = checker.replace(blocked, '', 1)
    checker = checker.replace('    for (unsigned i = 0; i < 16; ++i) {\n        if (c[i] != expected[i])',
                              blocked + '    for (unsigned i = 0; i < 16; ++i) {\n'
                              '        if (c[i] != expected[i])', 1)
    if 'fflags' in case.get('state_probe', {}):
        flags = case['state_probe']['fflags']
        checker = checker.replace('    __asm__ volatile("csrs mstatus, %0\\ncsrw fflags, zero"',
                                  '    __asm__ volatile("csrs mstatus, %0\\ncsrw fflags, %1"')
        checker = checker.replace(': : "r"(0x6000UL) : "memory");',
                                  f': : "r"(0x6000UL), "r"({flags}UL) : "memory");')
    if floating:
        checker = checker.replace('#ifdef R4_OBSERVE\n    __asm__ volatile(',
                                  '    __asm__ volatile(', 1)
        checker = checker.replace('\n#endif\n    register unsigned long acquired',
                                  '\n    register unsigned long acquired', 1)
        checker = checker.replace('    ' + invocation + ';',
            '    unsigned long fflags_before, fflags_after;\n'
            '    __asm__ volatile("csrr %0, fflags" : "=r"(fflags_before) : : "memory");\n'
            '    ' + invocation + ';\n'
            '    __asm__ volatile("csrr %0, fflags" : "=r"(fflags_after) : : "memory");')
        checker = checker.replace('    fprintf(stderr, "NATIVE_STATE',
            '    fprintf(stderr, "NATIVE_FFLAGS %lu/%lu\\n", fflags_before, fflags_after);\n'
            '    fprintf(stderr, "NATIVE_STATE', 1)
    pointers = {'accumulator_seed_source' if family == 'accumulator'
                else 'old_destination': 'c'}
    if a is not None:
        pointers['ms1'], pointers['ms2'] = ('b', 'a') if swapped else ('a', 'b')
    elif b is not None:
        pointers['ms2' if scalar else 'ms1'] = 'b'
    address_line = ('    fprintf(stderr, "NATIVE_OUTPUT_ADDRESS 0x%lx\\n", '
                    '(unsigned long)(uintptr_t)c);')
    input_addresses = '\n'.join(
        f'    fprintf(stderr, "NATIVE_INPUT_ADDRESS {role} 0x%lx\\n", '
        f'(unsigned long)(uintptr_t){pointer});'
        for role, pointer in pointers.items())
    # The existing checker already prints the output address after release.
    # Keep these readout records there so setup and target execution are unchanged.
    checker = checker.replace(address_line, address_line + '\n' + input_addresses, 1)
    return checker, header


def special_native_signature(path, instruction, case, assembly_path):
    _, types, result, *_ = special_signature(case)

    def llvm_type(kind):
        if not kind:
            return 'void'
        if kind.startswith('!llvm.struct<('):
            return '{ ' + ', '.join(llvm_type(x) for x in types) + ' }'
        return (kind.replace('!llvm.target<', 'target(').replace('>', ')')
                .replace('!llvm.ptr', 'ptr').replace('f32', 'float'))

    def compact(text):
        return re.sub(r'\s+', '', text)

    ir = read(path)
    match = re.search(r'^define\b([^\n]*?)@ame_target\(([^\n]*)\)\s*[^\n]*\{',
                      ir, re.M)
    if not match or not compact(match[1]).endswith(compact(llvm_type(result))):
        raise ValueError('Special leaf result ABI differs')
    args = re.split(r',\s*(?![^()]*\))', match[2]) if match[2] else []
    if len(args) != len(types) or any(not compact(arg).startswith(compact(llvm_type(kind)))
                                     for arg, kind in zip(args, types)):
        raise ValueError('Special leaf argument ABI differs')
    intrinsic = 'llvm.riscv.ztt.' + instruction
    calls = re.findall(r'^.*\bcall\b[^\n]*@' + re.escape(intrinsic)
                       + r'(?=\.|\()[^\n]*$', ir, re.M)
    if len(calls) != 1:
        raise ValueError('Special leaf intrinsic missing or ambiguous')
    call = re.search(r'@[^ (]+\((.*)\)', calls[0])
    operands = re.split(r',\s*(?![^()]*\))', call[1]) if call and call[1] else []
    if len(operands) != len(types) or any(
            not compact(arg).startswith(compact(llvm_type(kind)))
            or arg.strip().split()[-1] != param.strip().split()[-1]
            for arg, param, kind in zip(operands, args, types)):
        raise ValueError('Special leaf intrinsic input dataflow differs')
    # The returned SSA value must be the actual intrinsic result.
    output = re.search(r'(%[\w.]+)\s*=\s*(?:tail\s+)?call\b', calls[0])
    returns = re.findall(r'^\s*ret\s+([^\n]+)$', ir, re.M)
    if len(returns) != 1 or (result and (not output or
            compact(returns[0]) != compact(llvm_type(result) + ' ' + output[1]))) or (
            not result and returns[0].strip() != 'void'):
        raise ValueError('Special leaf intrinsic result dataflow differs')
    assembly = read(assembly_path or path.with_name('stock.s'))
    body = re.search(r'^ame_target:[^\n]*\n(.*?)^\s*\.Lfunc_end\d+:',
                     assembly, re.M | re.S)
    if not body:
        raise ValueError('Special leaf assembly boundary missing')
    operations = [line.split('#', 1)[0].strip() for line in body[1].splitlines()]
    operations = [line.split()[0] for line in operations
                  if line and not line.startswith('.') and not line.endswith(':')]
    if operations != [instruction, 'ret']:
        raise ValueError('Special leaf requires additional ABI evidence')


def native_signature(path, instruction='mmulacc.2d', *, assembly_path=None, item=None, case=None):
    if item is not None and r4_contract(item) == 'special':
        return special_native_signature(path, instruction, case, assembly_path)
    ir = read(path)
    accumulator = instruction.endswith('.2d')
    scalar = instruction.endswith('.ew.x')
    family = r4_contract(item) if item is not None else None
    unary = family == 'unary'
    destination = family == 'destination'
    extended = item is not None and item.get('reference') not in (
        'exact_i32_product', 'standard_i32_product')
    floating = item is not None and item.get('reference') in NATIVE_F32_REFERENCES
    function = 'ame_matmul' if accumulator else 'ame_elementwise'
    match = re.search(r'^define\b[^\n]*?\bvoid\s+@' + function
                      + r'\(([^\n]*)\)', ir, re.M)
    if not match:
        raise ValueError('Official native example function not found')
    args = re.split(r',\s*(?![^()]*\))', match[1])
    scalar_abi = (['i64', 'i64', 'ptr', 'ptr', 'ptr'] if accumulator else
                  ['i64', 'i64', 'ptr', 'ptr'] if scalar else
                  ['i64', 'ptr'] if destination else
                  ['i64', 'ptr', 'ptr'] if unary else ['i64', 'ptr', 'ptr', 'ptr'])
    if [part.strip().split()[0] for part in args[-len(scalar_abi):]] != scalar_abi:
        raise ValueError('Native example scalar ABI differs')
    # Typed matrix parameters, when present, occupy AME registers, not scalar
    # argument registers. Confirm their types and the observed scalar ABI.
    element = 'float' if floating else 'i32'
    matrix = r'target\("riscv\.ztt\.matrix",\s*' + element + r',\s*4,\s*4\)'
    acc = r'target\("riscv\.ztt\.acc",\s*' + element + r',\s*4,\s*4\)'
    prefix = args[:-len(scalar_abi)]
    expected_prefix = ([matrix, matrix, matrix, acc] if accumulator else
                       [matrix] * (1 if destination else 2 if scalar or unary else 3))
    if (scalar or extended) and len(prefix) != len(expected_prefix):
        raise ValueError('Native scalar AME argument contract differs')
    if prefix and (len(prefix) != len(expected_prefix) or not all(
            re.match(pattern + r'\s', part.strip())
            for pattern, part in zip(expected_prefix, prefix))):
        raise ValueError('Native example AME argument contract differs')
    if not re.search(r'\bcall\b[^\n]*@llvm\.riscv\.ztt\.'
                     + re.escape(instruction) + r'\.', ir):
        raise ValueError('Native LLVM IR does not contain the expected intrinsic call')
    if extended:
        calls = re.findall(r'^.*\bcall\b[^\n]*@llvm\.riscv\.ztt\.'
                           + re.escape(instruction) + r'\.[^\n]*$', ir, re.M)
        if len(calls) != 1:
            raise ValueError('Native intrinsic call count differs')
        if accumulator:
            types_match = (len(re.findall(matrix, calls[0])) == 2
                           and len(re.findall(acc, calls[0])) == 2)
        else:
            types_match = len(re.findall(matrix, calls[0])) == len(expected_prefix) + 1
        if not types_match:
            raise ValueError('Native intrinsic argument/result types differ')
    # Verify the established argument register pattern. Different register
    # allocation requires explicit ABI evidence, not a compiler failure.
    assembly = read(assembly_path or path.with_name('stock.s'))
    registers = (('msettyp', 'a0', 3), ('asettyp', 'a1', 1),
                 ('mls.rm', 'a2', 1), ('mls.rm', 'a3', 1),
                 ('mls.rm', 'a4', 1), ('mss.rm', 'a4', 1)) if accumulator else (
                 ('msettyp', 'a0', 3), ('mls.rm', 'a1', 1),
                 ('mls.rm', 'a2', 1), ('mls.rm', 'a3', 1), ('mss.rm', 'a3', 1))
    if scalar:
        registers = (('msettyp', 'a0', 2), ('mls.rm', 'a2', 1),
                     ('mls.rm', 'a3', 1), ('mss.rm', 'a3', 1))
    if destination:
        registers = (('msettyp', 'a0', 1), ('mls.rm', 'a1', 1), ('mss.rm', 'a1', 1))
    if unary:
        registers = (('msettyp', 'a0', 2), ('mls.rm', 'a1', 1),
                     ('mls.rm', 'a2', 1), ('mss.rm', 'a2', 1))
    direct_pattern = all(len(re.findall(
        r'^\s*' + re.escape(name) + r'\s+\w+,\s*' + register + r'\s*(?:#.*)?$',
        assembly, re.M)) == count for name, register, count in registers)
    if instruction == 'mmulacc.2d' and direct_pattern:
        return
    body = re.search(r'^' + re.escape(function) + r':[^\n]*\n(.*?)'
                     r'^\s*\.Lfunc_end\d+:', assembly, re.M | re.S)
    if not body:
        raise ValueError('Native assembly function boundary not established')
    origins = {f'a{i}': f'a{i}' for i in range(len(scalar_abi))}
    observed = {}
    scalar_targets = 0
    helpers = {name for name, _, _ in registers}
    for line in body[1].splitlines():
        line = line.split('#', 1)[0].strip()
        if not line or line.startswith('.') or line.endswith(':'):
            continue
        parts = line.split(None, 1)
        opcode = parts[0]
        text = parts[1] if len(parts) == 2 else ''
        operands = [part.strip() for part in text.split(',')]
        if opcode in helpers:
            if len(operands) != 2:
                raise ValueError('Native helper operands not established: ' + opcode)
            key = (opcode, origins.get(operands[1]))
            observed[key] = observed.get(key, 0) + 1
        elif opcode == 'mv' and len(operands) == 2:
            if operands[0] not in ('zero', 'x0'):
                origins[operands[0]] = origins.get(operands[1])
        elif opcode == 'addi' and len(operands) == 3 and operands[2] == '0':
            if operands[0] not in ('zero', 'x0'):
                origins[operands[0]] = origins.get(operands[1])
        elif opcode == 'ret':
            break
        elif opcode == instruction:
            if scalar:
                if len(operands) != 3 or origins.get(operands[1]) != 'a1':
                    raise ValueError('Native target scalar ABI differs')
                scalar_targets += 1
        elif opcode in ('mmov.a.m', 'mmov.m.a'):
            continue
        else:
            raise ValueError('Native scalar ABI needs additional evidence: ' + opcode)
    if (scalar and scalar_targets != 1) or observed != {
            (name, register): count for name, register, count in registers}:
        raise ValueError('Native scalar argument dataflow not established')


def native_elf(path, kind):
    header = path.read_bytes()[:64]
    if (header[:6] != b'\x7fELF\x02\x01'
            or struct.unpack_from('<HH', header, 16) != (kind, 243)
            or struct.unpack_from('<I', header, 48)[0] & 6):
        raise ValueError('Expected RV64 little-endian LP64 ELF: ' + path.name)



def object_target_offsets(path, instruction, *, root=ROOT):
    """Find candidate encodings at RISC-V instruction boundaries."""
    native_elf(path, 1)
    data = path.read_bytes()
    start = struct.unpack_from('<Q', data, 40)[0]
    stride, count = struct.unpack_from('<HH', data, 58)
    row = encoding_rows(root)[instruction]
    mask, value = int(row['mask'], 0), int(row['value'], 0)
    if not count or stride < 64 or start + stride * count > len(data):
        raise ValueError('Invalid object section table')
    candidates = []
    executable = False
    for index in range(count):
        section = struct.unpack_from('<IIQQQQIIQQ', data, start + index * stride)
        if section[1] != 1 or not section[2] & 4:
            continue
        offset, size = section[4], section[5]
        executable |= size > 0
        if offset + size > len(data):
            raise ValueError('Executable section exceeds object size')
        pos = offset
        while pos < offset + size:
            if pos + 2 > offset + size:
                raise ValueError('Truncated instruction halfword')
            half = int.from_bytes(data[pos:pos + 2], 'little')
            length = 2 if half & 3 != 3 else 4
            if length == 4 and half & 0x1f == 0x1f:
                raise ValueError('Unsupported long instruction encoding')
            if pos + length > offset + size:
                raise ValueError('Truncated instruction')
            if length == 4:
                word = int.from_bytes(data[pos:pos + 4], 'little')
                if word & mask == value:
                    candidates.append({'section': index, 'offset': pos - offset,
                                       'word': f'0x{word:08x}'})
            pos += length
    if not executable:
        raise ValueError('No executable object section')
    return candidates


def linked_leaf(obj, elf, instruction, special):
    """Bind the entire relocation-free target function, not just its opcode."""
    name = ('ame_target' if special else 'ame_matmul' if instruction.endswith('.2d')
            else 'ame_elementwise')

    def function(path, kind):
        native_elf(path, kind)
        data = path.read_bytes()
        start = struct.unpack_from('<Q', data, 40)[0]
        stride, count = struct.unpack_from('<HH', data, 58)
        if stride < 64 or not count or start + stride * count > len(data):
            raise ValueError('Invalid target function section table')
        sections = [struct.unpack_from('<IIQQQQIIQQ', data, start + i * stride)
                    for i in range(count)]
        found = []
        for section in sections:
            if section[1] != 2:
                continue
            strings = sections[section[6]]
            names = data[strings[4]:strings[4] + strings[5]]
            for pos in range(section[4], section[4] + section[5], section[9]):
                offset, info, _, index, address, size = struct.unpack_from('<IBBHQQ', data, pos)
                if (info & 15 != 2 or not 0 < index < count
                        or names[offset:].split(b'\0', 1)[0] != name.encode()):
                    continue
                target = sections[index]
                relative = address - target[3]
                if (not size or not target[2] & 4 or relative < 0
                        or relative + size > target[5]
                        or target[4] + relative + size > len(data)):
                    raise ValueError('Invalid executable target function extent')
                if kind == 1:
                    for rel in sections:
                        if rel[1] not in (4, 9) or rel[7] != index:
                            continue
                        if not rel[9]:
                            raise ValueError('Invalid target relocation table')
                        for entry in range(rel[4], rel[4] + rel[5], rel[9]):
                            address_in_section = struct.unpack_from('<Q', data, entry)[0]
                            if relative <= address_in_section < relative + size:
                                raise ValueError('Target function requires relocation review')
                raw = data[target[4] + relative:target[4] + relative + size]
                if kind == 2 and elf_bytes(data, address, size, True) != raw:
                    raise ValueError('Target function section and executable segment differ')
                found.append((address, raw))
        if len(found) != 1:
            raise ValueError('Target function missing or ambiguous: ' + name)
        return found[0]

    _, original = function(obj, 1)
    address, linked = function(elf, 2)
    if original != linked:
        raise ValueError('Linked target function differs from compiler object')
    return {'function': name, 'address': address, 'bytes': len(original),
            'sha256': hashlib.sha256(original).hexdigest()}


def compiler_exit(rc, log):
    """Separate an observed compiler failure from launch/resource failures."""
    return ((rc in (-6, -11, 134, 139) or
             rc > 0 and rc not in (124, 125, 126, 127, 130, 137, 143))
            and log.startswith('$ ')
            and not re.search(r'error while loading shared libraries|'
                              r'cannot allocate memory|no space left on device|'
                              r'permission denied|command not found|'
                              r'killed signal|out of memory|std::bad_alloc',
                              log, re.I))


def compiler_diagnostic(rc, log, fallback):
    """Preserve available crash context without claiming a common root cause."""
    lines = log.splitlines()
    if rc in (-6, -11, 134, 139):
        context = []
        for line in lines:
            if re.search(r'assertion.*failed|LLVM ERROR|fatal error|segmentation fault|'
                         r'aborted|^\s*#\d+\s|stack dump|PLEASE submit a bug report',
                         line, re.I):
                # Ignore process-specific stack addresses, retaining symbols and locations.
                line = re.sub(r'(^\s*#\d+\s+)0x[0-9a-fA-F]+\s+', r'\1', line)
                context.append(line.strip())
        if context:
            return '\n'.join(context)
    return next((line for line in lines if 'error' in line.lower()), fallback)


def ruyi_input_path(item, dest, *, source=None):
    """Recompute the expected route input from the frozen case."""
    source = dest.parent / 'input' if source is None else source
    evidence = dest / 'evidence'
    if item.get('ame') == 'native':
        expected = ruyi_ir(item, load(source / 'case.json'))
        if expected is not None:
            path = evidence / 'ruyi.ll'
            if read(path) != expected:
                raise ValueError('Independent Ruyi IR differs from the frozen case')
            return path
        raise ValueError('Independent Native Ruyi IR is not established')
    if (evidence / 'ruyi.ll').exists():
        raise ValueError('Unexpected independent Ruyi input for this signature')
    if not verify_frontend_artifacts(dest):
        raise ValueError('Shared frontend not established')
    return evidence / 'buddy.ll'


def ruyi_codegen_evidence(item, dest, *, root=ROOT, lock=None, source=None):
    """Report independent code generation without changing the Buddy verdict."""
    evidence = dest / 'evidence'
    features = dest / 'ruyi-features.log'
    log = dest / 'ruyi-object.log'
    try:
        for error in (dest / 'ruyi-framework-error.txt', dest / 'ruyi-object-error.txt'):
            if error.is_file():
                return {'status': 'OBLIGATION_FAILED', 'reason': read(error).strip()}
        if not features.is_file():
            return {'status': 'NOT_RUN', 'reason': 'Independent Ruyi backend not selected'}
        features_text = read(features)
        flags = (live_lock(root) if lock is None else lock)['buddy_codegen']['mattr']
        supported = set(re.findall(r'^\s*([\w-]+)\s+-\s+', features_text, re.M))
        wanted = {name[1:] for name in flags.split(',') if name.startswith('+')}
        if (not wanted <= supported or
                re.findall(r'^\[exit=(-?\d+)\]$', features_text, re.M) != ['0']):
            return {'status': 'OBLIGATION_FAILED',
                    'reason': 'Equivalent Ruyi target features not established'}
        if not log.is_file():
            return {'status': 'NOT_RUN', 'reason': 'Independent Ruyi object command not run'}
        text = read(log)
        matches = re.findall(r'^\[exit=(-?\d+)\]$', text, re.M)
        if len(matches) != 1 or not text.startswith('$ '):
            return {'status': 'OBLIGATION_FAILED', 'reason': 'Incomplete Ruyi command log'}
        rc = int(matches[0])
        ir = ruyi_input_path(item, dest, source=source)
        verify_bound_stage(log, [ir], [evidence / 'ruyi.o'])
        if rc:
            status = 'COMPILE_FAILED' if compiler_exit(rc, text) else 'OBLIGATION_FAILED'
            error = compiler_diagnostic(rc, text, f'Ruyi llc exit {rc}')
            return {'status': status, 'reason': error, 'exit': rc,
                    'input': ir.name, 'input_sha256': sha(ir)}
        candidates = object_target_offsets(evidence / 'ruyi.o', item['instruction'], root=root)
        return {'status': 'OBJECT_OK' if candidates else 'TARGET_MISSING',
                'target_candidates': candidates, 'exit': rc,
                'input': ir.name, 'input_sha256': sha(ir),
                'reason': 'Object stage only; independent execution is recorded separately'}
    except (OSError, ValueError, KeyError, TypeError, struct.error, IndexError) as exc:
        return {'status': 'OBLIGATION_FAILED', 'reason': str(exc)}


def ruyi_assembly_evidence(dest, item=None, *, source=None):
    log = dest / 'ruyi-assembly.log'
    try:
        for error in (dest / 'ruyi-framework-error.txt', dest / 'ruyi-assembly-error.txt'):
            if error.is_file():
                return {'status': 'OBLIGATION_FAILED', 'reason': read(error).strip()}
        if not log.is_file():
            return {'status': 'NOT_RUN'}
        text = read(log)
        exits = re.findall(r'^\[exit=(-?\d+)\]$', text, re.M)
        if len(exits) != 1 or not text.startswith('$ '):
            return {'status': 'OBLIGATION_FAILED', 'reason': 'Incomplete Ruyi assembly log'}
        rc = int(exits[0])
        if item is not None:
            ir = ruyi_input_path(item, dest, source=source)
        else:
            # Compatibility for callers of the original shared-IR interface.
            if not verify_frontend_artifacts(dest):
                raise ValueError('Shared frontend not established')
            ir = dest / 'evidence/buddy.ll'
        verify_bound_stage(log, [ir], [dest / 'evidence/ruyi.s'])
        if rc:
            status = 'COMPILE_FAILED' if compiler_exit(rc, text) else 'OBLIGATION_FAILED'
            reason = compiler_diagnostic(rc, text, f'Ruyi assembly exit {rc}')
            return {'status': status, 'exit': rc, 'reason': reason,
                    'input': ir.name, 'input_sha256': sha(ir)}
        if not (dest / 'evidence/ruyi.s').is_file() or not (dest / 'evidence/ruyi.s').stat().st_size:
            return {'status': 'OBLIGATION_FAILED', 'exit': rc, 'reason': 'Missing Ruyi assembly'}
        return {'status': 'ASSEMBLY_OK', 'exit': rc,
                'input': ir.name, 'input_sha256': sha(ir)}
    except (OSError, ValueError, KeyError, TypeError, struct.error, IndexError) as exc:
        return {'status': 'OBLIGATION_FAILED', 'reason': str(exc)}


def native_target(path, instruction, root, case=None, leaf=None):
    if case is not None:
        data = (path / 'program.elf').read_bytes()
        symbols = elf_symbols(data)
        pc = symbols['ame_target']
        abi = special_signature(case)[3]
        if elf_word(path / 'program.elf', pc) != machine_word(
                {'instruction': instruction, 'fields': abi}, root=root):
            raise ValueError('Special leaf machine operands differ from reviewed ABI')
        tail = elf_bytes(data, pc + 4, 2, True)
        if tail != b'\x82\x80' and elf_bytes(data, pc + 4, 4, True) != b'\x67\x80\x00\x00':
            raise ValueError('Special leaf return not established')
        return pc

    if leaf is None:
        raise ValueError('Native target function extent is not established')
    data = (path / 'program.elf').read_bytes()
    start = leaf['address']
    end = start + leaf['bytes']
    row = encoding_rows(root)[instruction]
    mask, value = int(row['mask'], 0), int(row['value'], 0)
    candidates = []
    pc = start
    while pc < end:
        raw = instruction_bytes(data, pc)
        if len(raw) == 4 and int.from_bytes(raw, 'little') & mask == value:
            candidates.append(pc)
        pc += len(raw)
    if pc != end:
        raise ValueError('Native target function ends between instruction boundaries')
    if len(candidates) != 1:
        raise ValueError('Expected exactly one native target in the linked function')
    return candidates[0]


def baseline_observation(result):
    """Retain guest assertions before independent Primary state replay."""
    return {key: copy.deepcopy(result[key]) for key in (
        'status', 'reason', 'observation_complete', 'trace_line',
        'dataflow_verified', 'rejection_input_dataflow_verified',
        'numeric_assertion_verified', 'measurement_anomaly_verified',
        'approximation', 'differences', 'state_differences',
        'input_dataflow', 'writeback_address', 'guard_failure',
        'guard_assertion_verified', 'guest_exit_verified',
        'operand_mismatch', 'readback_mismatch', 'boundary_readback_mismatch',
        'scalar_operand', 'trap_preconditions_verified', 'unexpected_target_trap',
        'boundary', 'actual', 'raw_differences',
    ) if key in result}


def apply_special_primary(evidence, case, result, root):
    state = primary_raw_evidence(evidence, case, result, root=root)
    result['primary_observation_reason'] = state.get('observation_reason', '')
    old = result.setdefault('native_state_scope', {})
    if 'memory_transactions' in state:
        result['memory_transaction_trace']['status'] = state['memory_transactions']['status']
        result['memory_transaction_trace']['scope'] = (
            'Target LSQ request, accepted fragments, response and completion replay')
    if not primary_state_verified(
            state, require_preserved=False, allow_semantic_pending=True):
        # Preserve scoped guest observations and independently captured raw data.
        for key, value in state.items():
            if key in ('state_before', 'state_after') and key in old:
                old.setdefault('raw_' + key, value)
            else:
                old[key] = value
        if state.get('state_differences'):
            result['state_differences'] = state['state_differences']
            result.update(status='OBLIGATION_FAILED',
                          reason='Observed state differs: ' + state['state_differences'][0]['name'])
        return
    state['registered_assertions_passed'] = old.get('registered_assertions_passed', False)
    result['native_state_scope'] = state
    result['state_differences'] = state['state_differences']
    if state.get('type_rejection'):
        result['type_rejection'] = state['type_rejection']
    if state['state_differences']:
        first = state['state_differences'][0]['name']
        result.update(status='OBLIGATION_FAILED',
                      reason='Primary state or transaction differs: ' + first)
    elif state['registered_assertions_passed'] and primary_state_verified(state):
        result.update(status='PASS_NATIVE', reason='All registered assertions and Primary state verified')


def native_state_scope(evidence, item, source, result, root):
    if result.get('unexpected_target_trap'):
        state = {
            'scope': 'kernel_boundary', 'target_state_preservation': 'NOT_OBSERVED',
            'initial_verified': bool(result.get('trap_preconditions_verified')),
            'cleanup_verified': False}
        if (evidence.parent / 'primary-observation').is_dir():
            state.update(primary_raw_evidence(
                evidence, load(source / 'case.json'), result, root=root))
        return {'native_state_scope': state}
    log = read(evidence / 'run.log')
    matches = re.findall(r'^NATIVE_CSR flags=(\d+)/(\d+) sat=(\d+)/(\d+) '
                         r'type=(\d+)/(\d+)$', log, re.M)
    state = {'scope': 'kernel_boundary', 'target_state_preservation': 'NOT_OBSERVED'}
    boundary = re.findall(r'^NATIVE_STATE before=(\d+) after=(\d+) owner=(\d+)$',
                          log, re.M)
    if len(boundary) == 1:
        before, after, owner = map(int, boundary[0])
        state.update(amestatus=[before, after], released_owner=owner)
    state['output_guard'] = ('FAILED' if 'FAIL output guard' in log else
                             'VERIFIED' if re.search(r'^(PASS all 16 values;|FAIL C\[|BLOCKED native state$)',
                                                     log, re.M)
                             else 'NOT_OBSERVED')
    if len(matches) == 1:
        numbers = [int(value) for value in matches[0]]
        state.update(amefflags=numbers[:2], amexsat=numbers[2:4],
                     amestype=numbers[4:])
    case = load(source / 'case.json')
    stype = case.get('csrs', {}).get('amestype')
    types = state.get('amestype', [])
    expected_flags = [case.get('csrs', {}).get('amefflags', 0),
                      case['expect'].get('amefflags', 0)]
    expected_sat = [case.get('csrs', {}).get('amexsat', 0),
                    case['expect'].get('amexsat', 0)]
    state['kernel_boundary_verified'] = bool(
        state.get('amestatus') == [0, 0] and state.get('released_owner') == 0
        and state.get('amefflags') == expected_flags and state.get('amexsat') == expected_sat
        and len(types) == 2 and types[0] == types[1]
        and (stype is None or types[0] == int(stype, 0)))
    if item.get('reference') in NATIVE_F32_REFERENCES:
        ordinary = re.findall(r'^NATIVE_FFLAGS (\d+)/(\d+)$', log, re.M)
        flags = case.get('state_probe', {}).get('fflags', 0)
        if len(ordinary) == 1:
            state['fflags'] = list(map(int, ordinary[0]))
        state['kernel_boundary_verified'] &= state.get('fflags') == [flags, case['expect'].get('fflags_after', flags)]
    initial_verified = bool(
        len(boundary) == len(matches) == 1 and state['amestatus'][0] == 0
        and state['amefflags'][0] == expected_flags[0]
        and state['amexsat'][0] == expected_sat[0]
        and (stype is None or types[0] == int(stype, 0)))
    if item.get('reference') in NATIVE_F32_REFERENCES:
        initial_verified &= (len(state.get('fflags', [])) == 2
                             and state['fflags'][0] == flags)
    state['initial_verified'] = initial_verified
    state['cleanup_verified'] = state.get('released_owner') == 0
    if (evidence.parent / 'primary-observation').is_dir():
        observation = primary_raw_evidence(evidence, case, result, root=root)
        if not initial_verified and observation.get('primary_physical_state_verified'):
            observation.update(
                primary_physical_state_verified=False,
                all_slots_independently_trace_bound=False,
                target_state_preservation='NOT_OBSERVED',
                observation_reason='Kernel preconditions not independently verified')
        state.update(observation)
    elif ((result.get('dataflow_verified') or result.get('rejection_input_dataflow_verified'))
          and result.get('observation_complete') and initial_verified):
        # Historical copied-ELF runs remain readable but cannot prove Primary state.
        observation = native_observation_evidence(
            evidence, case, item['instruction'], result, root=root)
        state.update(observation)
    update = {'native_state_scope': state,
              'primary_observation_reason': state.get('observation_reason', ''),
              'primary_numeric_observation': bool(
                  initial_verified and result.get('observation_complete')
                  and result.get('dataflow_verified')
                  and result.get('numeric_assertion_verified') is True
                  and result.get('differences')
                  and result.get('writeback_address', {}).get('status') == 'VERIFIED')}
    if state.get('primary_physical_state_verified'):
        update.update(
            probe_path_verified=state['probe_path_verified'],
            target_executions=state['target_executions'],
            boundary={'before': state['state_before'], 'after': state['state_after'],
                      'initial_verified': True, 'missing': [],
                      'observer_differences': [],
                      'state_differences': state['state_differences'],
                      'cleanup_differences': [], 'pending_state': []})
    observed_before = state.get('state_before', {})
    observed_after = state.get('state_after', {})
    if observed_before and observed_after:
        for key in ('amestatus', 'amefflags', 'amexsat', 'amestype', 'fflags'):
            if key in state and state[key] != [observed_before.get(key), observed_after.get(key)]:
                # Keep the auxiliary differences, but do not attribute conflicting
                # primary and auxiliary observations to the primary target.
                state['primary_auxiliary_conflict'] = key
                state['target_state_preservation'] = 'NOT_OBSERVED'
                return dict(update, status='OBLIGATION_FAILED', observation_complete=False,
                            reason='Primary and auxiliary state differ: ' + key)
    if item.get('reference') in NATIVE_F32_REFERENCES:
        ordinary = state.get('fflags', [])
        if not initial_verified:
            return dict(update, status='OBLIGATION_FAILED', observation_complete=False,
                        reason='Native FP32 initial state differs or is not observed')
        observed_after = state.get('state_after', {})
        if observed_after and ordinary[1] != observed_after.get('fflags'):
            return dict(update, status='OBLIGATION_FAILED', observation_complete=False,
                        reason='Primary and auxiliary ordinary floating flags differ')
    if state.get('amestatus', [0, 0])[1] & 1:
        rejection = state.get('type_rejection', {'status': 'NOT_OBSERVED', 'differences': []})
        observed_after = state.get('state_after', {})
        if (not initial_verified or state['amestatus'] != [0, 1]
                or result.get('writeback_address', {}).get('status') != 'VERIFIED'
                or any(observed_after.get(key) != state[key][1]
                       for key in ('amefflags', 'amexsat', 'amestype', 'fflags')
                       if key in state)):
            rejection = {'status': 'NOT_OBSERVED', 'differences': []}
        update.update(status='OBLIGATION_FAILED', unsupported_type_observed=True,
                      type_rejection=rejection,
                      observation_complete=(rejection['status'] != 'NOT_OBSERVED'),
                      reason='Unexpected UN; investigate operation/type support')
        if rejection['status'] != 'NOT_OBSERVED':
            update.update(raw_differences=result.get('differences', []), differences=[],
                          state_differences=rejection['differences'],
                          reason=('Type rejection changed required state'
                                  if rejection['status'] == 'VIOLATION' else
                                  'Type rejection preserved observed state; support not established'))
        return update
    if not initial_verified:
        update.update(status='OBLIGATION_FAILED', observation_complete=False,
                      reason='Native initial state differs or is not observed')
        return update
    if (state['target_state_preservation'] == 'NOT_OBSERVED'
            and state['cleanup_verified'] and not state.get('writeback_failure_bound')):
        update.update(status='OBLIGATION_FAILED', observation_complete=False,
                      reason='Native target state evidence incomplete')
        return update
    if (len(boundary) == len(matches) == 1 and not state['kernel_boundary_verified']
            and state['cleanup_verified']
            and not (state.get('primary_physical_state_verified')
                     and state['target_state_preservation'] == 'FAILED')):
        update['kernel_boundary_mismatch'] = {key: state[key] for key in (
            'amestatus', 'released_owner', 'amefflags', 'amexsat', 'amestype')}
    if state['target_state_preservation'] == 'FAILED':
        update.update(status='OBLIGATION_FAILED',
                      state_differences=state['state_differences'],
                      reason='Target state preservation mismatch in observed boundary')
    elif not state['cleanup_verified']:
        update.update(status='OBLIGATION_FAILED', reason='Native cleanup ownership not verified')
    elif not state['kernel_boundary_verified']:
        update.update(status='OBLIGATION_FAILED', observation_complete=False,
                      reason='Native kernel boundary state not verified')
    elif result.get('status') == 'PASS_NATIVE':
        if (state['target_state_preservation'] != 'VERIFIED'
                or result.get('writeback_address', {}).get('status') != 'VERIFIED'
                or state['output_guard'] != 'VERIFIED'):
            update.update(status='OBLIGATION_FAILED',
                          reason='Required native state or writeback evidence incomplete')
        elif not primary_state_verified(state):
            state['registered_assertions_passed'] = True
            update.update(status='OBLIGATION_FAILED',
                          reason='Complete primary physical state not observed')
    return update


def recorded_native_stages(dest, errors=None):
    """Recover only actual exit records; keep malformed logs separately."""
    stages = {}
    for name in NATIVE_STAGES:
        log = dest / f'{name}.log'
        if not log.is_file():
            continue
        try:
            exits = re.findall(r'^\[exit=(-?\d+)\]$', read(log), re.M)
            if len(exits) != 1:
                raise ValueError('Missing or ambiguous command exit record')
            stages[name] = int(exits[0])
        except (OSError, ValueError) as exc:
            if errors is not None:
                errors[name] = str(exc)
    return stages


def attribute_route_failure(result, route, prefix):
    """Locate a failed route obligation from its actual stage and assertions."""
    status = result.get('status')
    if status in ('PASS', 'PASS_NATIVE', 'PASS_BRIDGE_ONLY',
                  'NOT_APPLICABLE_CONTROL', 'ASSEMBLY_OK', 'OBJECT_OK'):
        return result
    stages = result.get('stage', {})
    state = result.get('native_state_scope', {})
    boundary = result.get('boundary', {})
    reason = result.get('reason') or 'Required route did not produce a verified result'
    recorded = result.get('failure_details', [])
    command_errors = result.get('stage_errors', {})
    failed = next((name for name in stages if stages[name] not in (None, 0)), None)
    failed = failed or result.get('stage_name')
    if not failed and not recorded:
        failed = result.get('failed_stage')
    stage = failed or result.get('verification_stage')
    obj = 'AME_Dialect'
    category = 'FRAMEWORK_ERROR'
    actual = None
    expected = None
    evidence = []
    executed = bool(stages or 'exit' in result)
    baseline = result.get('baseline_observation', result)
    guest_rc = stages.get('simulate', result.get('exit'))
    guest_assertion = bool(
        guest_rc in (1, 2)
        and (baseline.get('guest_exit_verified') is True
             or baseline.get('numeric_assertion_verified') is True
             or baseline.get('guard_assertion_verified') is True
             or result.get('unsupported_type_observed')
             or result.get('unexpected_target_trap')
             or (state.get('primary_physical_state_verified')
                 and state.get('state_differences'))))
    setup_failure = (route == 'Direct' and result.get('verification_stage')
                     in ('initial_profile', 'case_setup', 'input_state'))
    if failed == 'simulate' and (guest_assertion or setup_failure):
        failed = None
        stage = result.get('verification_stage')
        if result.get('failed_stage') == 'simulate':
            # The command exit remains recorded; the failed obligation is the
            # observed checker/target assertion, not a tool launch failure.
            result['failed_stage'] = ''
            result['first_error'] = ''

    guest_path = (result['artifact'] + '/run.log' if route == 'Direct'
                  and result.get('artifact') else prefix + '/evidence/run.log')
    raw_path = prefix + '/primary-observation/result.json'
    # Keep actual mismatches even if an independent evidence/control check
    # later fails. These are observations, not automatic DUT bug verdicts.
    numeric = (baseline.get('differences') if baseline.get('numeric_assertion_verified')
               else result.get('differences') if result.get('numeric_assertion_verified')
               else None)
    if numeric and not result.get('unsupported_type_observed'):
        record_stage_failure(
            result, 'numeric_assertion', 'Observed checker result differs from Golden',
            category='ASSERTION_MISMATCH', evidence=[guest_path], actual=numeric)
    physical = state.get('state_differences', [])
    if physical:
        grouped = {}
        for difference in physical:
            scope = difference.get('assertion_scope', 'state_preservation')
            check = ('memory_transaction' if scope == 'memory_transaction' else
                     'numeric_assertion' if scope in ('target_data', 'target_scalar') else
                     'state_preservation')
            grouped.setdefault(check, []).append(difference)
        for check, differences in grouped.items():
            record_stage_failure(
                result, check, 'Observed Primary assertion differs: ' + differences[0]['name'],
                category='ASSERTION_MISMATCH', evidence=[raw_path], actual=differences)
    elif result.get('state_differences') and (
            baseline.get('observation_complete') or result.get('observation_complete')):
        record_stage_failure(
            result, 'state_preservation', 'Observed guest boundary state differs',
            category='ASSERTION_MISMATCH', evidence=[guest_path],
            actual=result['state_differences'])
    address = result.get('writeback_address', {})
    if address.get('status') == 'FAILED' or result.get('guard_failure'):
        record_stage_failure(
            result, 'writeback', 'Observed writeback address or output guard differs',
            category='ASSERTION_MISMATCH', evidence=[guest_path, raw_path]
            if route != 'Direct' else [guest_path],
            actual={'address': address, 'guard_failure': bool(result.get('guard_failure'))})
    if result.get('unexpected_target_trap'):
        record_stage_failure(
            result, 'target_execution', 'Unexpected trap at the target',
            category='ASSERTION_MISMATCH', evidence=[guest_path],
            actual=result['unexpected_target_trap'])
    # A real command failure or a later independent verification failure must
    # still be recorded. Otherwise do not reclassify the same assertions.
    if (result.get('failure_details') and not failed
            and not state.get('failed_stage') and not state.get('primary_auxiliary_conflict')
            and not result.get('framework_error')
            and not result.get('unsupported_type_observed')
            and not state.get('pending_primary_contract')
            and not state.get('raw_unreviewed_changes')
            and not state.get('raw_post_execute_changes')):
        if (numeric or physical or result.get('state_differences')
                or address.get('status') == 'FAILED' or result.get('guard_failure')
                or result.get('unexpected_target_trap')):
            return result
        if recorded and not stage:
            return result
    if failed and (stages.get(failed) not in (None, 0) or status == 'COMPILE_FAILED'
                   or (failed in ('assembly', 'object', 'build') and result.get('exit'))):
        stage = failed
        obj = ('Buddy-MLIR' if route == 'Buddy' and failed in NATIVE_STAGES[:3]
               else 'Buddy LLVM' if route == 'Buddy' and failed in ('stock', 'object')
               else 'Ruyi LLVM' if route == 'Ruyi' and failed in ('assembly', 'object')
               else 'Linker / runtime' if failed == 'build' else 'Toolchain')
        category = ('COMPILER_DIAGNOSTIC' if status == 'COMPILE_FAILED'
                    else 'TOOL_EXECUTION_ERROR')
        actual = stages.get(failed, result.get('exit'))
        executed = failed in stages or 'exit' in result
        expected = 0
        if route == 'Ruyi' and failed in ('assembly', 'object'):
            evidence = ['ame/ruyi-' + failed + '.log']
            stage = 'ruyi_assembly' if failed == 'assembly' else 'ruyi_codegen'
        else:
            evidence = [prefix + '/' + failed + '.log']
        reason = command_errors.get(failed) or result.get('first_error') or reason
    elif result.get('runtime_stage') and any(
            rc != 0 for rc in result['runtime_stage'].values()):
        failed = next(name for name, rc in result['runtime_stage'].items() if rc != 0)
        stage = 'runtime-' + failed
        obj = 'Shared runtime / Ruyi clang'
        category = 'TOOL_EXECUTION_ERROR'
        actual = result['runtime_stage'][failed]
        expected = 0
        evidence = ['ame/' + stage + '.log']
        executed = failed in result['runtime_stage']
    elif state.get('failed_stage'):
        stage = state['failed_stage']
        executed = True
        reason = state.get('observation_reason') or reason
        evidence = [prefix + '/primary-observation/' + name for name in (
            ('inferior.log', 'gdb.log') if stage.startswith('guest_output')
            else ('result.json', 'm5out/exec.log') if stage == 'dynamic_identity_replay'
            else ('result.json',))]
        actual = state.get('guest_output_difference')
    elif state.get('primary_auxiliary_conflict'):
        stage = 'state_comparison'
        actual = state['primary_auxiliary_conflict']
        evidence = [prefix + '/evidence/run.log',
                    prefix + '/primary-observation/result.json']
    elif result.get('verification_stage') == 'case_setup':
        stage = 'case_setup'
        actual = {'exit': result.get('exit'), 'target_reached': False}
        evidence = [guest_path]
    elif result.get('initial_profile_differences') or result.get('initial_status_difference'):
        stage = result.get('verification_stage', 'input_state')
        actual = (result.get('initial_profile_differences')
                  or result['initial_status_difference'])
        category = 'ASSERTION_MISMATCH'
        evidence = [guest_path]
    elif boundary.get('pending_state') and not state.get('pending_primary_contract'):
        stage = 'state_contract'
        category = 'CONTRACT_MISSING'
        actual = boundary['pending_state']
        reason = 'Independent state contract missing: ' + ', '.join(actual)
        evidence = [guest_path]
    elif state.get('pending_primary_contract') or state.get('raw_unreviewed_changes') or (
            state.get('raw_post_execute_changes')):
        stage = 'state_preservation'
        category = 'CONTRACT_MISSING'
        actual = {key: state[key] for key in (
            'pending_primary_contract', 'raw_unreviewed_changes',
            'raw_post_execute_changes') if state.get(key)}
        reason = state.get('observation_reason') or reason
    elif result.get('unsupported_type_observed'):
        stage = 'type_acceptance'
        category = ('ASSERTION_MISMATCH' if result.get('type_rejection', {}).get('status')
                    == 'VIOLATION' else 'CONTRACT_MISSING')
        actual = result.get('type_rejection')
    elif result.get('unexpected_target_trap'):
        stage = 'target_execution'
        category = 'ASSERTION_MISMATCH'
        actual = result['unexpected_target_trap']
        expected = 'Normal target execution'
    elif result.get('writeback_address', {}).get('status') == 'FAILED' or result.get('guard_failure'):
        stage = 'writeback'
        category = 'ASSERTION_MISMATCH'
        actual = result.get('writeback_address') or 'Output guard changed'
    elif result.get('input_dataflow', {}).get('status') == 'FAILED' or result.get('operand_mismatch'):
        stage = 'input_state'
        actual = result.get('input_dataflow') or result.get('operand_mismatch')
    elif result.get('state_differences') or state.get('state_differences'):
        stage = 'state_preservation'
        category = 'ASSERTION_MISMATCH'
        actual = result.get('state_differences') or state.get('state_differences')
    elif result.get('differences'):
        stage = 'numeric_assertion'
        category = 'ASSERTION_MISMATCH'
        actual = result['differences']
    elif result.get('approximation') and not result.get('approximation', {}).get('exceeded_indices'):
        stage = 'precision_contract'
        category = 'CONTRACT_MISSING'
        actual = result['approximation']
        reason = 'Finite approximation requires an independently approved accuracy contract'
    elif result.get('controls_ok') is False and result.get('control_reason'):
        stage = 'control_binding'
        category = 'CONTROL_FAILURE'
        reason = result['control_reason']
    elif status == 'REVIEW_REQUIRED':
        stage = 'mapping'
        category = 'CONTRACT_MISSING'
        reason = 'No independently established equivalent Native mapping'
        executed = False
    elif status == 'TARGET_MISSING':
        stage = 'target_binding'
        reason = result.get('reason') or 'Target encoding is absent from the compiler artifact'
        category = 'ASSERTION_MISMATCH'
    elif recorded and not stage:
        return result
    elif not stage and 'simulate' in stages:
        if not result.get('trace_line'):
            stage = 'target_execution'
        elif state.get('cleanup_verified') is False or boundary.get('cleanup_differences'):
            stage = 'cleanup'
        elif state.get('initial_verified') is False or boundary.get('initial_verified') is False:
            stage = 'input_state'
        elif result.get('writeback_address', {}).get('status') == 'NOT_OBSERVED':
            stage = 'writeback'
        else:
            stage = 'observer_capture'
            reason = result.get('primary_observation_reason') or reason
    elif not stage and route == 'Direct':
        stage = 'guest_assertion' if result.get('artifact') else 'direct_runner'
    elif not stage:
        stage = 'simulate' if result.get('compilation_verified') else 'input_preparation'
        executed = False
    if not evidence:
        if route == 'Direct':
            evidence = [result['artifact'] + '/run.log'] if result.get('artifact') else [
                prefix + '/command.log']
        elif stage in ('observer_capture', 'raw_bank_capture', 'state_preservation'):
            evidence = [prefix + '/primary-observation/result.json']
        else:
            evidence = [prefix + '/evidence/run.log'] if 'simulate' in stages else [
                prefix + '/framework-error.txt']
    return record_stage_failure(
        result, stage, reason, object_name=obj, category=category,
        executed=executed, evidence=evidence, expected=expected, actual=actual)


def native_evidence(item, source, dest, stage, *, root=ROOT, lock=None):
    evidence = dest / 'evidence'
    route = item['ame']
    special = r4_contract(item) == 'special'
    case = load(source / 'case.json') if special else None
    runtime_names = ('crt0', 'runtime', 'check', 'probe') if special else ('crt0', 'runtime', 'check')
    sequence = NATIVE_STAGES if route == 'native' else NATIVE_STAGES[:5]
    last = 'NOT_RUN'
    stages = {'verify': (None, 'PARSE_OK'), 'lower': ('lowered.mlir', 'LOWERED'),
              'translate': ('buddy.ll', 'LLVM_IR_OK'),
              'stock': ('stock.s', 'ASSEMBLY_OK'), 'object': ('native.o', 'OBJECT_OK'),
              'build': ('program.elf', 'ELF_OK'), 'disassemble': ('program.dis', 'ELF_OK')}
    errors = {}
    result = {'status': 'NOT_RUN', 'route': 'BUDDY_NATIVE', 'stage': stage,
              'execution_status': 'NOT_RUN'}
    failed = ''
    framework_log = dest / 'framework-error.txt'
    runtime_log = dest / 'runtime-error.txt'
    checkpoint = 'verify'
    try:
        framework_error = read(framework_log).strip() if framework_log.is_file() else ''
        if runtime_log.is_file():
            result['runtime_error'] = read(runtime_log).strip()
            framework_error = framework_error or result['runtime_error']
        checkpoint = 'frontend_artifact_binding'
        frontend_ok = verify_frontend_artifacts(dest)
        if any(name in stage for name in ('stock', 'object')) and not frontend_ok:
            raise ValueError('Shared frontend artifact chain incomplete')
        for name, output in (('stock', 'stock.s'), ('object', 'native.o')):
            if name in stage:
                checkpoint = name
                verify_bound_stage(dest / (name + '.log'),
                                   [evidence / 'buddy.ll'], [evidence / output])
        for name in sequence:
            checkpoint = name
            if name not in stage:
                if not failed and not framework_error and name != 'simulate':
                    raise ValueError('Missing native stage: ' + name)
                break
            if failed and not (failed == 'stock' and name == 'object'):
                raise ValueError('Native stage executed after a failed prerequisite')
            if stage[name]:
                failed = failed or name
                log = read(dest / f'{name}.log')
                errors[name] = compiler_diagnostic(stage[name], log,
                                                   f'{name} exit {stage[name]}')
                if name == 'stock':
                    continue
                break
            if name in stages:
                filename, state = stages[name]
                if filename and not (evidence / filename).stat().st_size:
                    raise ValueError('Empty native artifact: ' + filename)
                last = state
        last_allowed = 'object' if failed == 'stock' else failed
        if set(stage) != set(sequence[:len(stage)]) or (
                failed and last_allowed != sequence[len(stage) - 1]):
            raise ValueError('Native stage sequence differs')
        checkpoint = 'stock'
        if stage.get('stock') == 0:
            result['stock_target_lines'] = stock_target_lines(
                evidence / 'stock.s', item['instruction'], root=root)
        checkpoint = 'object'
        if stage.get('object') == 0:
            result['object_target_candidates'] = object_target_offsets(
                evidence / 'native.o', item['instruction'], root=root)
        if framework_error:
            result['framework_error'] = framework_error
            if not failed and stage.get('disassemble') != 0:
                raise ValueError(framework_error)
        checkpoint = 'build'
        if route == 'native' and stage.get('build') == 0:
            native_elf(evidence / 'program.elf', 2)
            manifest = evidence / 'runtime-objects.json'
            objects = load(manifest)
            if set(objects) != {name + '.o' for name in runtime_names}:
                raise ValueError('Native runtime object list differs')
            args = shlex.split(read(dest / 'build.log').splitlines()[0][2:])
            for name, digest in objects.items():
                obj = evidence / name
                native_elf(obj, 1)
                linked = [arg for arg in args if Path(arg).as_posix().endswith(
                    '/ame/evidence/' + name)]
                if sha(obj) != digest or len(linked) != 1:
                    raise ValueError('Native runtime object evidence differs: ' + name)
            if len([arg for arg in args if Path(arg).as_posix().endswith(
                    '/ame/evidence/native.o')]) != 1 or any(
                    Path(arg).name == 'ruyi.o' for arg in args):
                raise ValueError('Buddy object link evidence differs')
            verify_bound_stage(dest / 'build.log',
                               [evidence / (name + '.o') for name in runtime_names]
                               + [evidence / 'native.o'], [evidence / 'program.elf'])
            result['linked_leaf'] = linked_leaf(evidence / 'native.o', evidence / 'program.elf',
                                                item['instruction'], special)
            native_signature(evidence / 'buddy.ll', item['instruction'], item=item, case=case)
            checker, header = native_checker(item, source, root)
            if (read(evidence / 'check.c') != checker
                    or read(evidence / 'case_data.h') != header):
                raise ValueError('Native checker source differs from case')
        checkpoint = 'target_binding'
        if route == 'native' and stage.get('disassemble') == 0:
            verify_bound_stage(dest / 'disassemble.log', [evidence / 'program.elf'])
            pc = native_target(evidence, item['instruction'], root, case=case,
                               leaf=result.get('linked_leaf'))
            word = f'0x{elf_word(evidence / "program.elf", pc):08x}'
            if not any(entry['word'] == word for entry in result['object_target_candidates']):
                raise ValueError('Buddy linked target differs from its object')
            leaf = result['linked_leaf']
            if not leaf['address'] <= pc <= leaf['address'] + leaf['bytes'] - 4:
                raise ValueError('Native target PC differs from linked function')
            result['compilation_verified'] = True
        checkpoint = 'simulate'
        if 'simulate' in stage:
            verify_bound_stage(dest / 'simulate.log', [evidence / 'program.elf'])
            if read(evidence / 'target-pc.txt').strip() != hex(pc):
                raise ValueError('Recorded target PC differs from linked function')
            checkpoint = 'guest_assertion'
            if special:
                result.update(special_evidence(evidence, case, stage, root=root,
                                               source_path=evidence))
                result['baseline_observation'] = baseline_observation(result)
                checkpoint = 'observer_capture'
                if (evidence.parent / 'primary-observation').is_dir():
                    apply_special_primary(evidence, case, result, root)
                result['execution_status'] = result['status']
                if framework_error:
                    result.update(status='OBLIGATION_FAILED', reason=framework_error)
            else:
                result.update(bridge_evidence(
                    evidence, load(source / 'golden.json')[
                        'm3' if item['instruction'].endswith('.2d') else 'm2'], stage,
                    item['instruction'], root=root, inputs=load(source / 'case.json')['tiles'],
                    native=True, case=load(source / 'case.json')))
                result['baseline_observation'] = baseline_observation(result)
                checkpoint = 'observer_capture'
                result.update(native_state_scope(evidence, item, source, result, root))
                result['execution_status'] = result['status']
                if framework_error and result['status'] == 'PASS_NATIVE':
                    result.update(status='OBLIGATION_FAILED', reason=framework_error)
        elif failed:
            # A framework check, missing executable or timeout is not a compiler defect.
            compiler_failure = all(
                name != 'disassemble' and compiler_exit(stage[name], read(dest / f'{name}.log'))
                for name in errors)
            result['status'] = 'COMPILE_FAILED' if compiler_failure else 'OBLIGATION_FAILED'
            result['reason'] = errors[failed]
        else:
            result['status'] = 'ASSEMBLY_ONLY'
            if result.get('compilation_verified'):
                result.update(status='OBLIGATION_FAILED',
                              reason=framework_error or 'Primary execution not recorded')
            result['target_evidence'] = ('CANDIDATE_PRESENT'
                if result.get('stock_target_lines') and result.get('object_target_candidates')
                else 'TARGET_NOT_ESTABLISHED')
    except (ValueError, OSError, KeyError, TypeError, struct.error, IndexError) as exc:
        result.update(status='OBLIGATION_FAILED', reason=str(exc),
                      verification_stage=checkpoint,
                      execution_status='OBLIGATION_FAILED' if 'simulate' in stage else 'NOT_RUN')
    runtime_stage = {}
    for name in runtime_names:
        log = dest / f'runtime-{name}.log'
        if log.is_file():
            try:
                exits = re.findall(r'^\[exit=(-?\d+)\]$', read(log), re.M)
                runtime_stage[name] = int(exits[0]) if len(exits) == 1 else None
            except (OSError, ValueError) as exc:
                runtime_stage[name] = None
                result['runtime_error'] = str(exc)
    result['runtime_stage'] = runtime_stage
    if (stage.get('build') == 0 and runtime_stage != dict.fromkeys(runtime_names, 0)):
        result.update(status='OBLIGATION_FAILED', reason='Runtime compile evidence incomplete',
                      verification_stage='runtime_compile', compilation_verified=False)
    result.update(last_successful_stage=last, stock_last_successful_stage=(
        'ASSEMBLY_OK' if stage.get('stock') == 0 else last), failed_stage=failed,
        first_error=errors.get(failed, ''), stage_errors=errors)
    result['ruyi_codegen'] = ruyi_codegen_evidence(item, dest, root=root, lock=lock, source=source)
    if cross_required(item):
        result['ruyi_assembly'] = ruyi_assembly_evidence(dest, item, source=source)
    if cross_required(item) or (dest / 'ruyi-execution').is_dir():
        try:
            result['ruyi_execution'] = cross_evidence(item, source, dest, root=root, lock=lock)
        except (ValueError, OSError, KeyError, TypeError, struct.error, IndexError) as exc:
            result['ruyi_execution'] = {'status': 'OBLIGATION_FAILED',
                                        'reason': str(exc), 'route': 'RUYI_NATIVE'}
    attribute_route_failure(result, 'Buddy', 'ame')
    if 'ruyi_execution' in result:
        attribute_route_failure(result['ruyi_execution'], 'Ruyi', 'ame/ruyi-execution')
    return result


def native_link_run(item, dest, obj, runtime_objects, env, stage, root, *, target_label=None, case=None):
    """Link and execute one object with the same previously built runtime."""
    evidence = dest / 'evidence'
    evidence.mkdir(parents=True, exist_ok=True)
    runtime = Path(env['AME_GEM5']) / 'example/common'
    clang = Path(env['RUYI_CLANG'])
    command = [clang, '--target=riscv64-unknown-elf', '-march=rv64gc',
               '-mabi=lp64', '-mcmodel=medany', *runtime_objects, obj,
               '-nostdlib', '-static', '--ld-path=' + str(clang.parent / 'ld.lld'),
               '-Wl,-T,' + str(runtime / 'link.ld'), '-Wl,--gc-sections',
               '-Wl,--build-id=none', '-o', evidence / 'program.elf']
    stage['build'] = bound_invoke(command, dest / 'build.log', env,
                                  [*runtime_objects, obj], [evidence / 'program.elf'])
    if stage['build']:
        return
    native_elf(evidence / 'program.elf', 2)
    stage['disassemble'] = bound_invoke(
        [clang.parent / 'llvm-objdump', '-d', evidence / 'program.elf'],
        dest / 'disassemble.log', env, [evidence / 'program.elf'])
    if stage['disassemble']:
        return
    shutil.copy2(dest / 'disassemble.log', evidence / 'program.dis')
    if target_label:
        pc = elf_symbols((evidence / 'program.elf').read_bytes())[target_label]
    else:
        leaf = (linked_leaf(obj, evidence / 'program.elf', item['instruction'], False)
                if case is None else None)
        pc = native_target(evidence, item['instruction'], root, case=case, leaf=leaf)
    (evidence / 'target-pc.txt').write_text(hex(pc) + '\n')
    profile = load(root / 'config/profiles/gem5-default.json')
    observe = target_label is None
    flags = 'Exec,MinorExecute' if observe else 'Exec'
    if observe and not primary_register_lifecycle(item['instruction']):
        flags = 'Exec,MinorExecute,MinorMem'
    command = [env['GEM5_BIN'], '-d', evidence / 'm5out',
               '--debug-flags=' + flags, '--debug-file=exec.log',
               Path(env['AME_GEM5']) / 'example/ame_config.py',
               '--cpu', profile['cpu'], '--mem-size', profile['memory'],
               '--cmd', shlex.quote(str(evidence / 'program.elf'))]
    rc = bound_invoke(command, dest / 'simulate.log', env,
                      [evidence / 'program.elf'], timeout=60)
    stage['simulate'] = rc
    log = read(dest / 'simulate.log')
    (evidence / 'run.log').write_text(
        log + f'gem5_exit={rc}\n', encoding='utf-8')
    prefix = 'ACTUAL ' if case is not None else 'OUTPUT_C '
    (evidence / 'actual.txt').write_text('\n'.join(
        line.removeprefix(prefix) for line in log.splitlines()
        if line.startswith(prefix)) + '\n', encoding='utf-8')
    trace = trace_match(evidence / 'm5out/exec.log', pc,
                        'ztt_' + item['instruction'].replace('.', '_'))
    (evidence / 'target.log').write_text(
        f'Target address: {hex(pc)}\n{trace}\n', encoding='utf-8')
    if observe:
        try:
            trap = guest_trap(log, rc, bridge=case is None)
        except ValueError:
            # Keep the original log; the route verifier reports the invalid
            # guest observation without treating it as a bound trap.
            return
        if ((not trap and rc in (0, 1, 2) and trace)
                or (trap and trap['pc'] == hex(pc))):
            run_primary_observation(item, dest, command, pc, env, root)


def run_primary_observation(item, dest, command, pc, env, root):
    """Re-run the unchanged Primary under host GDB; preserve both raw runs."""
    evidence = dest / 'evidence'
    obs = dest / 'primary-observation'
    obs.mkdir()
    elf = evidence / 'program.elf'
    request = obs / 'request.json'
    script = root / 'suite/primary_observer.py'
    observer_digest = sha(script)
    observed = list(command)
    observed[2] = obs / 'm5out'
    dump(request, {'instruction': item['instruction'], 'pc': pc,
                   'word': elf_word(elf, pc), 'elf_sha256': sha(elf),
                   'observer_sha256': observer_digest,
                   'inferior_args': [str(arg) for arg in observed[1:]]})
    setup = 'python import os; os.environ["AME_PRIMARY_REQUEST"] = ' + repr(str(request))
    gdb = [env['GDB_BIN'], '--batch', '--nx', '--quiet', '-ex', setup,
           '-x', script, '--args', *observed]
    try:
        bound_invoke(gdb, obs / 'gdb.log', env, [elf, request],
                     [obs / 'result.json', obs / 'inferior.log'],
                     timeout=180, retain_partial=True)
        if sha(script) != observer_digest:
            raise ValueError('Observer source changed during execution')
    except (ValueError, OSError, KeyError, TypeError, subprocess.SubprocessError) as exc:
        (obs / 'error.txt').write_text(str(exc) + '\\n', encoding='utf-8')





def cross_required(item):
    return item.get('ame') == 'native'


def cross_evidence(item, source, dest, *, root=ROOT, lock=None):
    """Recheck the independent Ruyi ELF and its own state evidence."""
    cross = dest / 'ruyi-execution'
    special = r4_contract(item) == 'special'
    case = load(source / 'case.json') if special else None
    runtime_names = ('crt0', 'runtime', 'check', 'probe') if special else ('crt0', 'runtime', 'check')
    if not cross.is_dir():
        codegen = ruyi_codegen_evidence(item, dest, root=root, lock=lock, source=source)
        assembly = ruyi_assembly_evidence(dest, item, source=source)
        if codegen['status'] in ('COMPILE_FAILED', 'TARGET_MISSING'):
            return dict(codegen, stage_name='object')
        if assembly['status'] == 'COMPILE_FAILED':
            return dict(assembly, stage_name='assembly')
        if codegen['status'] == 'OBLIGATION_FAILED':
            return dict(codegen, stage_name='object')
        if assembly['status'] == 'OBLIGATION_FAILED':
            return dict(assembly, stage_name='assembly')
        runtime_error = dest / 'runtime-error.txt'
        try:
            reason = (read(runtime_error).strip() if runtime_error.is_file() else
                      'Independent Ruyi execution prerequisites not established')
        except (OSError, ValueError) as exc:
            return {'status': 'OBLIGATION_FAILED', 'reason': str(exc)}
        return {'status': 'NOT_RUN', 'reason': reason}
    stage = {}
    compilation_verified = False
    simulation_error = ''
    result = {'stage': stage, 'route': 'RUYI_NATIVE'}
    checkpoint = 'build'
    try:
        for name in ('build', 'disassemble', 'simulate'):
            checkpoint = name
            path = cross / f'{name}.log'
            if path.is_file():
                exits = re.findall(r'^\[exit=(-?\d+)\]$', read(path), re.M)
                if len(exits) != 1:
                    if name == 'simulate':
                        simulation_error = 'Incomplete Ruyi stage log: simulate'
                        continue
                    raise ValueError('Incomplete Ruyi stage log: ' + name)
                stage[name] = int(exits[0])
        checkpoint = 'build'
        error = cross / 'framework-error.txt'
        if 'build' not in stage:
            raise ValueError(read(error).strip() if error.is_file() else 'Ruyi link not run')
        common = dest / 'evidence'
        checkpoint = 'runtime_compile'
        for name in runtime_names:
            log = read(dest / f'runtime-{name}.log')
            if re.findall(r'^\[exit=(-?\d+)\]$', log, re.M) != ['0']:
                raise ValueError('Shared runtime compile evidence incomplete: ' + name)
        evidence = cross / 'evidence'
        checkpoint = 'ruyi_codegen'
        codegen = ruyi_codegen_evidence(item, dest, root=root, lock=lock, source=source)
        if codegen['status'] != 'OBJECT_OK':
            raise ValueError('Ruyi object generation not established')
        checkpoint = 'build'
        manifest = load(common / 'runtime-objects.json')
        if set(manifest) != {name + '.o' for name in runtime_names}:
            raise ValueError('Ruyi runtime object list differs')
        link_log = read(cross / 'build.log')
        if not link_log.startswith('$ '):
            raise ValueError('Ruyi link command missing')
        args = shlex.split(link_log.splitlines()[0][2:])
        if ruyi_assembly_evidence(dest, item, source=source)['status'] != 'ASSEMBLY_OK':
            raise ValueError('Ruyi assembly evidence incomplete')
        native_signature(ruyi_input_path(item, dest, source=source), item['instruction'],
                         assembly_path=common / 'ruyi.s', item=item, case=case)
        checker, header = native_checker(item, source, root)
        if read(common / 'check.c') != checker or read(common / 'case_data.h') != header:
            raise ValueError('Ruyi checker source differs from case')
        for name, digest in manifest.items():
            path = common / name
            native_elf(path, 1)
            suffix = '/ame/evidence/' + name
            linked = [arg for arg in args if Path(arg).as_posix().endswith(suffix)]
            if sha(path) != digest or len(linked) != 1:
                raise ValueError('Ruyi runtime object evidence differs: ' + name)
        if len([arg for arg in args if Path(arg).as_posix().endswith(
                '/ame/evidence/ruyi.o')]) != 1 or any(
                Path(arg).name == 'native.o' for arg in args):
            raise ValueError('Ruyi object link evidence differs')
        verify_bound_stage(cross / 'build.log',
                           [common / (name + '.o') for name in runtime_names]
                           + [common / 'ruyi.o'], [evidence / 'program.elf'])
        if stage['build'] and set(stage) == {'build'}:
            rc = stage['build']
            status = ('COMPILE_FAILED' if compiler_exit(rc, link_log)
                      else 'OBLIGATION_FAILED')
            reason = compiler_diagnostic(rc, link_log, f'Ruyi link exit {rc}')
            return {'status': status, 'stage_name': 'build', 'stage': stage,
                    'exit': rc, 'reason': reason}
        if any(stage.get(name) != 0 for name in ('build', 'disassemble')):
            failed = next((name for name in ('build', 'disassemble', 'simulate')
                           if stage.get(name) != 0), 'simulate')
            reason = read(error).strip() if error.is_file() else 'Ruyi stage incomplete: ' + failed
            return {'status': 'OBLIGATION_FAILED', 'stage': stage, 'stage_name': failed,
                    'reason': reason}
        checkpoint = 'target_binding'
        verify_bound_stage(cross / 'disassemble.log', [evidence / 'program.elf'])
        native_elf(evidence / 'program.elf', 2)
        leaf = linked_leaf(common / 'ruyi.o', evidence / 'program.elf',
                           item['instruction'], special)
        pc = native_target(evidence, item['instruction'], root, case=case, leaf=leaf)
        word = f'0x{elf_word(evidence / "program.elf", pc):08x}'
        if not any(entry['word'] == word for entry in codegen['target_candidates']):
            raise ValueError('Ruyi linked target differs from its object')
        if not leaf['address'] <= pc <= leaf['address'] + leaf['bytes'] - 4:
            raise ValueError('Ruyi target PC differs from linked function')
        compilation_verified = True
        result.update(compilation_verified=True, linked_leaf=leaf)
        checkpoint = 'simulate'
        if simulation_error:
            raise ValueError(simulation_error)
        if 'simulate' not in stage:
            raise ValueError(read(error).strip() if error.is_file()
                             else 'Ruyi Primary execution not recorded')
        verify_bound_stage(cross / 'simulate.log', [evidence / 'program.elf'])
        if read(evidence / 'target-pc.txt').strip() != hex(pc):
            raise ValueError('Ruyi recorded target PC differs from linked function')
        rc = stage['simulate']
        if read(evidence / 'run.log') != read(cross / 'simulate.log') + (
                f'gem5_exit={rc}\n'):
            raise ValueError('Ruyi run log differs from command output')
        checkpoint = 'guest_assertion'
        if special:
            result.update(special_evidence(evidence, case, stage, root=root, source_path=common))
            result['route'] = 'RUYI_NATIVE'
            result['baseline_observation'] = baseline_observation(result)
            checkpoint = 'observer_capture'
            if (evidence.parent / 'primary-observation').is_dir():
                apply_special_primary(evidence, case, result, root)
            result['execution_status'] = result['status']
            if error.is_file():
                result.update(status='OBLIGATION_FAILED', reason=read(error).strip(),
                              framework_error=read(error).strip())
        else:
            result.update(bridge_evidence(
                evidence, load(source / 'golden.json')[
                    'm3' if item['instruction'].endswith('.2d') else 'm2'], stage,
                item['instruction'], root=root, inputs=load(source / 'case.json')['tiles'],
                native=True, case=load(source / 'case.json')))
            result['route'] = 'RUYI_NATIVE'
            result['baseline_observation'] = baseline_observation(result)
            checkpoint = 'observer_capture'
            result.update(native_state_scope(evidence, item, source, result, root))
            result['execution_status'] = result['status']
            if error.is_file():
                result['framework_error'] = read(error).strip()
                if result['status'] == 'PASS_NATIVE':
                    result.update(status='OBLIGATION_FAILED', reason=result['framework_error'])
        result['linked_leaf'] = leaf
        result['compilation_verified'] = compilation_verified
        result['paired_profile_equal'] = None
        if (common / 'm5out/config.json').is_file():
            try:
                buddy_args = shlex.split(read(dest / 'build.log').splitlines()[0][2:])
                shared = all(any(arg in buddy_args and arg.endswith('/ame/evidence/' + name)
                                 for arg in args) for name in manifest)
                result['buddy_profile_equal'] = shared and paired_profile(common, evidence)
            except (ValueError, OSError, KeyError, TypeError):
                pass
        return result
    except (ValueError, OSError, KeyError, TypeError, struct.error, IndexError) as exc:
        result.update(status='OBLIGATION_FAILED', reason=str(exc), stage=stage,
                      route='RUYI_NATIVE', compilation_verified=compilation_verified,
                      verification_stage=checkpoint)
        return result


def compile_ame(item, source, attempt, env, *, root=ROOT, lock=None, run=None):
    route = item.get('ame', 'review_required')
    if route not in ('native', 'stock'):
        return {'status': 'REVIEW_REQUIRED'}
    dest = attempt / 'ame'
    evidence = dest / 'evidence'
    evidence.mkdir(parents=True)
    native = route == 'native'
    special = r4_contract(item) == 'special'
    case = load(source / 'case.json') if special else None
    if native and r4_contract(item) not in ('accumulator', 'matrix', 'scalar', 'unary', 'destination', 'special'):
        raise ValueError('No reviewed native execution contract for ' + item['instruction'])
    mlir = evidence / 'input.mlir'
    lock = live_lock(root) if lock is None else lock
    config = lock['buddy_codegen']
    codegen = ['-mtriple=' + config.get('triple', 'riscv64'),
               '-target-abi=' + config['abi'],
               '-mattr=' + config['mattr'], '-verify-machineinstrs']
    stage = {}

    bindings = {
        'verify': ('input.mlir', None),
        'lower': ('input.mlir', 'lowered.mlir'),
        'translate': ('lowered.mlir', 'buddy.ll'),
        'stock': ('buddy.ll', 'stock.s'),
        'object': ('buddy.ll', 'native.o'),
    }

    def run_stage(name, command):
        source_name, output_name = bindings[name]
        outputs = [evidence / output_name] if output_name else []
        stage[name] = bound_invoke(command, dest / f'{name}.log', env,
                                   [evidence / source_name], outputs)
        return stage[name] == 0

    stage_errors = (ValueError, OSError, KeyError, RuntimeError,
                    struct.error, subprocess.SubprocessError)
    commands = []
    try:
        if uses_official_matmul_example(
                item, load(source / 'case.json'), root):
            shutil.copy2(env['BUDDY_NATIVE_EXAMPLE'], mlir)
        elif not native and (source / 'input.mlir').is_file():
            shutil.copy2(source / 'input.mlir', mlir)
        else:
            mlir.write_text(r4_mlir(item, case=case if special else
                                    load(source / 'case.json')), encoding='utf-8')
        bin_dir = Path(env['BUDDY_BIN'])
        commands = [
            ('verify', [bin_dir / 'buddy-opt', mlir, '-o', '/dev/null']),
            ('lower', [bin_dir / 'buddy-opt', mlir, *AME_LOWER_FLAGS,
                       '-o', evidence / 'lowered.mlir']),
            ('translate', [bin_dir / 'buddy-translate', '--buddy-to-llvmir',
                           evidence / 'lowered.mlir', '-o', evidence / 'buddy.ll']),
            ('stock', [bin_dir / 'buddy-llc', '-filetype=asm', *codegen,
                       evidence / 'buddy.ll', '-o', evidence / 'stock.s']),
            ('object', [bin_dir / 'buddy-llc', '-filetype=obj', *codegen,
                        evidence / 'buddy.ll', '-o', evidence / 'native.o']),
        ]
    except stage_errors as exc:
        (dest / 'framework-error.txt').write_text(
            'Buddy input preparation: ' + str(exc) + '\n', encoding='utf-8')
    for name, command in commands:
        try:
            if not run_stage(name, command) and name != 'stock':
                break
        except stage_errors as exc:
            log_errors = {}
            stage.update(recorded_native_stages(dest, log_errors))
            detail = '\n'.join(f'{key}: {value}' for key, value in log_errors.items())
            (dest / 'framework-error.txt').write_text(
                f'{name}: {exc}\n' + detail, encoding='utf-8')
            break

    # Generate Ruyi input directly from the frozen case. Shared IR is
    # restricted to non-Native diagnostic routes.
    if env.get('RUYI_LLC') and env.get('RUYI_FEATURES_LOG'):
        try:
            independent = ruyi_ir(item, load(source / 'case.json')) if native else None
            if independent is not None:
                (evidence / 'ruyi.ll').write_text(independent, encoding='utf-8')
            if native or stage.get('translate') == 0:
                ir = ruyi_input_path(item, dest, source=source)
                features = dest / 'ruyi-features.log'
                shutil.copy2(env['RUYI_FEATURES_LOG'], features)
                supported = set(re.findall(r'^\s*([\w-]+)\s+-\s+', read(features), re.M))
                wanted = {part[1:] for part in config['mattr'].split(',') if part.startswith('+')}
                if wanted <= supported:
                    for kind, filename in (
                            [('asm', 'ruyi.s'), ('obj', 'ruyi.o')] if native
                            else [('obj', 'ruyi.o')]):
                        label = 'assembly' if kind == 'asm' else 'object'
                        try:
                            bound_invoke([env['RUYI_LLC'], '-filetype=' + kind, *codegen,
                                          ir, '-o', evidence / filename],
                                         dest / f'ruyi-{label}.log', env,
                                         [ir], [evidence / filename])
                        except stage_errors as exc:
                            (dest / f'ruyi-{label}-error.txt').write_text(
                                str(exc) + '\n', encoding='utf-8')
        except stage_errors as exc:
            (dest / 'ruyi-framework-error.txt').write_text(
                str(exc) + '\n', encoding='utf-8')
    if run is not None:
        verify_runtime_inputs(run, env)
    buddy_ready = (stage.get('stock') == stage.get('object') == 0
                   and not (dest / 'framework-error.txt').is_file())
    try:
        shared_ready = stage.get('translate') == 0 and verify_frontend_artifacts(dest)
    except stage_errors:
        shared_ready = False
    buddy_ready = buddy_ready and shared_ready
    ruyi_ready = False
    if native:
        try:
            ruyi_ready = ruyi_codegen_evidence(
                item, dest, root=root, lock=lock, source=source)['status'] == 'OBJECT_OK'
        except stage_errors as exc:
            (dest / 'ruyi-framework-error.txt').write_text(str(exc) + '\n', encoding='utf-8')
    if native and (buddy_ready or ruyi_ready):
        try:
            if env.get('ZTT_NATIVE_SCALAR_OK', '0') != '1':
                raise ValueError('Bound native scalar control not verified')
            checker, header = native_checker(item, source, root)
            (evidence / 'check.c').write_text(checker, encoding='utf-8')
            (evidence / 'case_data.h').write_text(header, encoding='utf-8')
            runtime = Path(env['AME_GEM5']) / 'example/common'
            clang = Path(env['RUYI_CLANG'])
            flags = [clang, '--target=riscv64-unknown-elf', '-march=rv64gc',
                     '-mabi=lp64', '-mcmodel=medany', '-O2', '-ffreestanding',
                     '-fno-builtin', '-ffunction-sections', '-fdata-sections',
                     '-I' + str(runtime / 'include'), '-I' + str(evidence)]
            runtime_objects = []
            sources = [('crt0', runtime / 'crt0.S'), ('runtime', runtime / 'runtime.c'),
                       ('check', evidence / 'check.c')]
            if special:
                (evidence / 'probe.S').write_text(special_probe(case, root)[0], encoding='utf-8')
                sources.append(('probe', evidence / 'probe.S'))
            for name, file in sources:
                obj = evidence / (name + '.o')
                inputs = [file] if file.is_relative_to(evidence) else []
                if name == 'check':
                    inputs.append(evidence / 'case_data.h')
                rc = bound_invoke([*flags, '-c', file, '-o', obj],
                                  dest / f'runtime-{name}.log', env, inputs, [obj])
                if rc:
                    raise ValueError('Runtime compilation failed: ' + name)
                native_elf(obj, 1)
                runtime_objects.append(obj)
            dump(evidence / 'runtime-objects.json',
                 {obj.name: sha(obj) for obj in runtime_objects})
            if buddy_ready:
                try:
                    native_signature(evidence / 'buddy.ll', item['instruction'], item=item, case=case)
                    native_elf(evidence / 'native.o', 1)
                    native_link_run(item, dest, evidence / 'native.o', runtime_objects,
                                    env, stage, root, case=case)
                except stage_errors as exc:
                    (dest / 'framework-error.txt').write_text(str(exc) + '\n')
            if run is not None:
                verify_runtime_inputs(run, env)
            if ruyi_ready:
                cross = dest / 'ruyi-execution'
                try:
                    if ruyi_assembly_evidence(dest, item, source=source)['status'] != 'ASSEMBLY_OK':
                        ruyi_ready = False
                except stage_errors as exc:
                    (dest / 'ruyi-assembly-error.txt').write_text(str(exc) + '\n', encoding='utf-8')
                    ruyi_ready = False
            if ruyi_ready:
                try:
                    cross.mkdir()
                    native_elf(evidence / 'ruyi.o', 1)
                    native_signature(ruyi_input_path(item, dest, source=source), item['instruction'],
                                     assembly_path=evidence / 'ruyi.s', item=item, case=case)
                    native_link_run(item, cross, evidence / 'ruyi.o',
                                    runtime_objects, env, {}, root, case=case)
                except stage_errors as exc:
                    error = (cross / 'framework-error.txt' if cross.is_dir() else
                             dest / 'ruyi-framework-error.txt')
                    error.write_text(str(exc) + '\n', encoding='utf-8')
        except stage_errors as exc:
            (dest / 'runtime-error.txt').write_text(
                str(exc) + '\n', encoding='utf-8')
    result = native_evidence(item, source, dest, stage, root=root, lock=lock)
    dump(dest / 'result.json', result)
    return result


def stock_target_lines(path, instruction, *, root=ROOT):
    """Identify explicit target mnemonics and literal 32-bit encodings in assembly."""
    row = encoding_rows(root)[instruction]
    mask, value = int(row['mask'], 0), int(row['value'], 0)
    found = []
    for number, line in enumerate(read(path).splitlines(), 1):
        code = line.split('#', 1)[0].strip()
        if re.match(re.escape(instruction) + r'(?:\s|$)', code):
            found.append(number)
            continue
        match = re.fullmatch(r'\.(?:word|4byte|long)\s+(0[xX][0-9a-fA-F]+|[0-9]+)', code)
        if match:
            literal = int(match[1], 16 if match[1].lower().startswith('0x') else 10)
            if literal <= 0xffffffff and literal & mask == value:
                found.append(number)
    return found


def ame_evidence(item, source, dest, stage, *, root=ROOT):
    """Describe actual stages separately from mapping review and execution."""
    evidence = dest / 'evidence'
    last = 'NOT_RUN'
    for name, filename, state in (
            ('verify', None, 'PARSE_OK'),
            ('lower', 'lowered.mlir', 'LOWERED'),
            ('lower', 'buddy.ll', 'LLVM_IR_OK'),
            ('stock', 'stock.s', 'ASSEMBLY_OK'),
            ('build', 'program.elf', 'ELF_OK')):
        if name not in stage:
            continue
        if filename is None:
            if stage[name] == 0:
                last = state
        elif (evidence / filename).is_file() and (evidence / filename).stat().st_size:
            if stage[name] == 0 or (state == 'LOWERED'
                                    and (evidence / 'translate.log').is_file()):
                last = state
    stock_last = last if 'build' not in stage else (
        'ASSEMBLY_OK' if stage.get('stock') == 0 else 'LLVM_IR_OK')
    stage_errors = {}
    for failed, code in stage.items():
        if code == 0:
            continue
        log = dest / (f'{failed}.log' if failed in ('verify', 'lower')
                      else f'{failed}-command.log')
        if failed == 'stock' and (evidence / 'stock.log').is_file():
            log = evidence / 'stock.log'
        elif failed == 'lower' and (evidence / 'translate.log').is_file():
            log = evidence / 'translate.log'
        lines = read(log).splitlines() if log.is_file() else []
        stage_errors[failed] = next(
            (line for line in lines if 'error' in line.lower()),
            next((line for line in lines if line.strip()
                  and not line.startswith(('$ ', '[exit=', 'stock_exit='))),
                 f'{failed} exit {code}'))
    paired = item.get('ame') == 'paired'
    route_stages = ('verify', 'lower', 'build', 'simulate') if paired else (
        'verify', 'lower', 'stock')
    failed = next((name for name in route_stages if name in stage_errors), '')
    error = stage_errors.get(failed, '')
    result = {'status': 'ASSEMBLY_ONLY' if last == 'ASSEMBLY_OK' else 'MAPPING_GAP',
              'route': 'BUDDY_STOCK', 'stage': stage}
    if paired:
        result = bridge_evidence(evidence, load(source / 'golden.json')['m3'],
                                 stage, item['instruction'], root=root,
                                 inputs=load(source / 'case.json')['tiles'])
    if stage.get('stock') == 0 and (evidence / 'stock.s').is_file():
        result['stock_target_lines'] = stock_target_lines(
            evidence / 'stock.s', item['instruction'], root=root)
    result.update(last_successful_stage=last, stock_last_successful_stage=stock_last,
                  failed_stage=failed, first_error=error, stage_errors=stage_errors,
                  execution_status=(result['status'] if paired and 'simulate' in stage
                                    else 'NOT_RUN'))
    return result


def scalar(run, env):
    from .delivery import source_root
    from .executor import seal_attempt, start_attempt
    frozen = source_root(run)
    root = run / 'scalar' / 'attempts'
    root.mkdir(parents=True, exist_ok=True)
    number = max((int(p.name.split('-')[-1]) for p in root.glob('attempt-*')),
                 default=0) + 1
    dest = root / f'attempt-{number:03d}'
    dest.mkdir()
    start_attempt(run, dest)
    local = env.copy()
    local['ZTT_RESULTS'] = str(dest / 'artifacts')
    rc = invoke(['bash', frozen / 'isa/run.sh', 'scalar'], dest / 'command.log', local)
    logs = list((dest / 'artifacts').glob('scalar.*/run.log'))
    log = read(logs[0]) if len(logs) == 1 else ''
    ok = (rc == 0 and 'PASS scalar' in log.splitlines()
          and 'gem5 exit: semi:ADP_Stopped_ApplicationExit' in log)
    result = {'status': 'PASS' if ok else 'OBLIGATION_FAILED', 'exit': rc,
              'session': load(run / 'environment/end-identity.json')['session'],
              'attempt': str(dest.relative_to(run))}
    verify_runtime_inputs(run, env)
    if env.get('ZTT_NATIVE_CONTROL') == '1':
        clang = Path(env['RUYI_CLANG'])
        runtime = Path(env['AME_GEM5']) / 'example/common'
        elf = dest / 'native-scalar.elf'
        build = invoke([clang, '--target=riscv64-unknown-elf', '-march=rv64gc',
                        '-mabi=lp64', '-mcmodel=medany', '-O2', '-ffreestanding',
                        '-fno-builtin', '-ffunction-sections', '-fdata-sections',
                        '-DCASE_SCALAR', '-I' + str(runtime / 'include'),
                        runtime / 'crt0.S', runtime / 'runtime.c',
                        frozen / 'isa/main.c', frozen / 'isa/trap.S',
                        '-nostdlib', '-static', '--ld-path=' + str(clang.parent / 'ld.lld'),
                        '-Wl,-T,' + str(runtime / 'link.ld'), '-Wl,--gc-sections',
                        '-Wl,--build-id=none', '-o', elf],
                       dest / 'native-scalar-build.log', env)
        native_rc = None
        if build == 0:
            verify_runtime_inputs(run, env)
            native_rc = invoke([env['GEM5_BIN'], '-d', dest / 'native-scalar-m5out',
                                Path(env['AME_GEM5']) / 'example/ame_config.py',
                                '--cpu', 'minor', '--mem-size', '128MiB',
                                '--cmd', shlex.quote(str(elf))],
                               dest / 'native-scalar-run.log', env, timeout=60)
        result['native_scalar'] = {'build': build, 'simulate': native_rc}
    dump(dest / 'result.json', result)
    dump(run / 'scalar/result.json', result)
    seal_attempt(run, dest)
    return result


FRINT_COMMIT = '6677b2c8f6e76363050427009d47c5481f9e53bf'
FRINT_MODES = {'mfrintm.ew': 'FrintM', 'mfrintn.ew': 'FrintN',
               'mfrintp.ew': 'FrintP', 'mfrintz.ew': 'FrintZ'}
FRINT_CAUSE = (
    'Ztt v0.6 sections 6.2.3 and 6.34-6.37 specify exact representable '
    'integral results. The FP32 round-to-int call uses exact=true; '
    'SoftFloat raises Inexact for fractional inputs and the AME flag '
    'collector propagates it to NX.'
)


def frint_patterns(instruction):
    decoder = 'src/arch/riscv/isa/decoder.isa'
    arith = 'src/arch/riscv/isa/formats/ztt_arith.isa'
    conf = 'src/arch/riscv/isa/formats/ztt_conf.isa'
    soft = 'ext/softfloat/f32_roundToInt.c'
    return [
        (decoder, r'ZttArithUnaryNamedOp::ztt_' + instruction.replace('.', '_')
         + r'\(' + FRINT_MODES[instruction] + r'\)'),
        (arith, r'if\s*\(op == ZttElemwiseOp::FrintM \|\| op == ZttElemwiseOp::FrintN \|\|'
         r'\s*op == ZttElemwiseOp::FrintP \|\| op == ZttElemwiseOp::FrintZ\)\s*\{'
         r'[^{}]*?zttSoftFloatRoundToInt\(a,\s*lhsType,\s*rounding,\s*fpEnv\)'
         r'\s*;\s*result\s*=\s*zttSoftFloatConvert\(integral,\s*lhsType,'
         r'\s*destType,\s*fpEnv\)'),
        (conf, r'zttSoftFloatRoundToInt\([^)]*\)\s*\{'),
        (conf, r'if\s*\(type.kind\s*==\s*ZttElemType::Fp32\)\s*\{\s*'
         r'return\s+f32_roundToInt\(\s*float32_t\{static_cast<uint32_t>\(raw\)\},'
         r'\s*mode,\s*true\)\.v;'),
        (soft, r'if\s*\(\s*exact\s*\)\s*softfloat_exceptionFlags\s*\|='
         r'\s*softfloat_flag_inexact\s*;'),
        (conf, r'if\s*\(softfloat_exceptionFlags\s*&\s*softfloat_flag_inexact\)'
         r'\s*pending\.fpFlags\s*\|=\s*ZttFpFlagNX\s*;'),
    ]


def frint_signature(item, case, value, lock):
    diff = value.get('differences', [])
    if (item['instruction'] not in FRINT_MODES or lock['commits']['gem5'] != FRINT_COMMIT
            or lock['specification'] != {'version': 'v0.6', 'commit': '8d27acd'}
            or len(diff) != 1 or not case.get('types')
            or set(case['types'].values()) != {'f32'}
            or case.get('csrs', {}).get('amefflags', 1) & 1
            or case.get('before') or case.get('after')):
        return False
    fields = case.get('fields', {})
    src, dest = f'm{fields.get("ms1")}', f'm{fields.get("md")}'
    if (case['types'].get(src) != 'f32' or case['types'].get(dest) != 'f32'
            or src == dest or not case.get('tiles', {}).get(src)
            or src not in case.get('expect', {}) or dest not in case.get('expect', {})):
        return False
    values = [struct.unpack('<f', struct.pack('<I', int(v, 0) if isinstance(v, str) else v))[0]
              for v in case['tiles'][src]]
    if not any(math.isfinite(v) and not v.is_integer() for v in values):
        return False
    d = diff[0]
    if not (d.get('name') == 'amefflags' and d.get('index') == 0
            and type(d.get('expected')) is int and type(d.get('actual')) is int
            and d['expected'] & 1 == 0 and d['actual'] == (d['expected'] | 1)):
        return False
    boundary = value.get('boundary', {})
    boundary_diffs = [dict(name=name, **change) for name, change in
                      boundary.get('state_differences', {}).items()]
    for state in [*value.get('state_differences', []), *boundary_diffs]:
        if (state.get('name') != 'amefflags' or state.get('index', 0) != 0
                or type(state.get('expected')) is not int
                or type(state.get('actual')) is not int
                or state['expected'] != d['expected'] or state['actual'] != d['actual']):
            return False
    return not (boundary.get('cleanup_differences') or boundary.get('observer_differences'))


def frint_location(item, case, value, lock, candidates):
    if not frint_signature(item, case, value, lock):
        return ''
    # Match only contiguous, numbered source excerpts from the locked commit.
    records = {}
    for line in read(candidates).splitlines():
        match = re.match(r'^' + FRINT_COMMIT + r':([^:]+):(\d+):(.*)$', line)
        if match:
            records.setdefault(match[1], {})[int(match[2])] = match[3]
    location = ''
    for i, (path, pattern) in enumerate(frint_patterns(item['instruction'])):
        numbered = records.get(path, {})
        if not numbered:
            return ''
        start = min(numbered)
        text = '\n'.join(numbered.get(n, '---') for n in range(start, max(numbered) + 1))
        match = re.search(pattern, text)
        if not match:
            return ''
        if i == 3:
            line = start + text.count('\n', 0, match.start())
            line += match[0][:match[0].index('return')].count('\n')
            location = f'{path}:{line}'
    return location


def collect_frint(item, case, value, lock, candidates, env):
    if not frint_signature(item, case, value, lock):
        return
    excerpts = []
    sources = {}
    for path, pattern in frint_patterns(item['instruction']):
        cmd = ['git', '-C', env['AME_GEM5'], 'show', f'{FRINT_COMMIT}:{path}']
        if path not in sources:
            result = subprocess.run(cmd, env=env, text=True, capture_output=True)
            if result.returncode:
                return
            sources[path] = result.stdout
        text = sources[path]
        match = re.search(pattern, text)
        if not match:
            return
        lines = text.splitlines()
        start = text.count('\n', 0, match.start())
        end = text.count('\n', 0, match.end())
        excerpts.extend(f'{FRINT_COMMIT}:{path}:{n + 1}:{lines[n]}'
                        for n in range(max(0, start - 3), min(len(lines), end + 4)))
    with candidates.open('a', encoding='utf-8') as stream:
        stream.write('\n' + '\n'.join(excerpts) + '\n')


def describe_difference(diff, columns, buffers=()):
    name = diff.get('name', 'C')
    index = diff.get('index')
    expected, actual = diff.get('expected'), diff.get('actual')
    text = f'{name}: expected={expected}, actual={actual}'
    if type(index) is int:
        text += f', index={index}'
        if name == 'C' or re.fullmatch(r'm\d+', name):
            text += f', word row={index // columns}, column={index % columns}'
        elif name in buffers:
            text += f', byte offset={index * 4}'
    if name in ('amefflags', 'amestatus', 'amexsat', 'ameown', 'amestype') and (
            type(expected) is int and type(actual) is int):
        text += (f', changed=0x{expected ^ actual:x}, '
                 f'unexpected=0x{actual & ~expected:x}, missing=0x{expected & ~actual:x}')
        if name == 'amefflags':
            flags = ('NX', 'UF', 'OF', 'DZ', 'NV')
            text += ', unexpected flags=' + ','.join(
                flag for bit, flag in enumerate(flags) if (actual & ~expected) & (1 << bit))
    return text


def diagnose(item, attempt, env, *, root=ROOT, value=None, errors=(), review=None, collect=True, lock=None):
    target = item['instruction']
    value = value if value is not None else load(attempt / 'result.json')
    direct, ame = value['direct'], value['ame']
    lock = live_lock(root) if lock is None else lock
    candidates = attempt / 'gem5-source-candidates.log'
    case = load(root / item['path'] / 'case.json')
    cross = ame.get('ruyi_execution', {})
    codegen = ame.get('ruyi_codegen', {})
    assembly = ame.get('ruyi_assembly', {})
    if collect and not candidates.is_file() and (direct['status'] != 'PASS'
                    or ame.get('execution_status') == 'OBLIGATION_FAILED'
                    or (ame.get('status') == 'OBLIGATION_FAILED' and 'simulate' in ame.get('stage', {}))
                    or cross.get('status') == 'OBLIGATION_FAILED'):
        invoke(['git', '-C', env['AME_GEM5'], 'grep', '-n', '-i', '-F',
                '-e', target, '-e', target.replace('.', '_'), lock['commits']['gem5'],
                '--', 'src/arch/riscv'], candidates, env)
        formats = sorted(set(re.findall(r'\b(Ztt\w+)::ztt_' +
                                        re.escape(target.replace('.', '_')) + r'\b',
                                        read(candidates))))
        for name in formats:
            command = ['git', '-C', env['AME_GEM5'], 'grep', '-n', '-F',
                       '-e', 'def format ' + name, lock['commits']['gem5'],
                       '--', 'src/arch/riscv']
            found = subprocess.run(command, env=env, text=True, capture_output=True)
            if found.returncode == 0:
                with candidates.open('a', encoding='utf-8') as stream:
                    stream.write('\n' + found.stdout)
        collect_frint(item, case, direct, lock, candidates, env)
    compiler_candidates = attempt / 'compiler-source-candidates.log'
    if collect and not compiler_candidates.is_file() and ame.get('status') == 'COMPILE_FAILED':
        stage = ame.get('failed_stage')
        backend = stage in ('stock', 'object', 'build')
        source = env.get('RUYI_SRC' if backend else 'BUDDY_SRC')
        if source:
            commit = lock['commits']['ruyi' if backend else 'buddy']
            folders = ('lld',) if stage == 'build' else (
                ('llvm/lib/Target/RISCV', 'llvm/lib/CodeGen') if backend else ('midend',))
            invoke(['git', '-C', source, 'grep', '-n', '-i', '-F',
                    '-e', target, '-e', target.replace('.', '_'), commit,
                    '--', *folders],
                   compiler_candidates, env)
    ruyi_candidates = attempt / 'ruyi-source-candidates.log'
    if collect and not ruyi_candidates.is_file() and env.get('RUYI_SRC') and (
            codegen.get('status') in ('COMPILE_FAILED', 'TARGET_MISSING')
            or assembly.get('status') == 'COMPILE_FAILED'
            or cross.get('stage_name') == 'build'):
        folders = ('lld',) if cross.get('stage_name') == 'build' else ('llvm/lib/Target/RISCV', 'llvm/lib/CodeGen')
        invoke(['git', '-C', env['RUYI_SRC'], 'grep', '-n', '-i', '-F',
                '-e', target, '-e', target.replace('.', '_'),
                lock['commits']['ruyi'], '--', *folders], ruyi_candidates, env)
    lines = [f'# {target}: problem analysis', '',
             '- Input and expected output: input/',
             '- Execution: direct/ and ame/',
             '- Direct command: direct/command.log']
    if item['instruction'] in FRINT_MODES:
        lines.append('- Novelty: compare with the recorded FRINT NX issue before submission.')
    else:
        lines.append('- Novelty: not established; compare trigger and root cause with upstream issues and fixes.')
    if candidates.is_file():
        lines.append('- Source matches: gem5-source-candidates.log')
    if compiler_candidates.is_file():
        lines.append('- Compiler source matches: compiler-source-candidates.log')
    if ruyi_candidates.is_file():
        lines.append('- Ruyi source matches: ruyi-source-candidates.log')
    if ame.get('runtime_error'):
        lines.append('- Shared runtime: ' + ame['runtime_error'])
    columns = load(root / 'config/profiles/gem5-default.json')['amenlen']
    routes = [('Direct ISA', direct), ('AME', ame)]
    for name, evidence in (('Ruyi assembly', assembly), ('Ruyi object', codegen),
                           ('Ruyi execution', cross)):
        if evidence:
            routes.append((name, evidence))
    for route, result in routes:
        lines += ['', f'## {route}', f'- Raw observation: {result["status"]}']
        for key in ('reason', 'pc', 'word', 'expected_word', 'expected_trace_name',
                    'controls_ok', 'unexpected_target_trap', 'last_successful_stage',
                    'failed_stage', 'stage_name', 'exit', 'stage', 'state_differences',
                    'writeback_address', 'native_state_scope', 'scalar_operand',
                    'operand_mismatch', 'readback_mismatch', 'kernel_boundary_mismatch'):
            if key in result:
                lines.append(f'- {key}: {result[key]}')
        for stage, message in result.get('stage_errors', {}).items():
            lines.append(f'- {stage}: {message}')
        if route == 'Direct ISA' and result.get('artifact'):
            artifacts = attempt / result['artifact']
            for filename in ('build.log', 'run.log', 'target.log'):
                if (artifacts / filename).is_file():
                    lines.append(f'- {filename}: {artifacts.relative_to(attempt) / filename}')
            if not (artifacts / 'probe.elf').is_file() and (artifacts / 'build.log').is_file():
                error = next((line for line in read(artifacts / 'build.log').splitlines()
                              if 'error' in line.lower()), '')
                if error:
                    lines.append('- Build: ' + error)
        for diff in result.get('differences', []):
            lines.append('- ' + describe_difference(diff, columns, case.get('buffers', {})))
    for error in errors:
        lines.append('- Evidence: ' + error)
    for name, bound in value.get('controls', {}).items():
        lines.append(f'- Control {name}: {bound["status"]}, {bound["attempt"]}')
    for route, entry in (('Direct ISA', review or {}),
                         ('AME', (review or {}).get('bridge', {})),
                         ('Ruyi', (review or {}).get('ruyi', {}))):
        if entry.get('status') and entry.get('attempt', '').endswith('/' + attempt.name):
            lines += ['', f'## {route} diagnosis', f'- {entry["status"]}']
            for key in ('source_location', 'root_cause', 'reproduction', 'excluded_helpers',
                        'failure_attempts', 'pass_attempts', 'incomplete_attempts'):
                if entry.get(key):
                    lines.append(f'- {key}: {entry[key]}')
    (attempt / 'diagnosis.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')

