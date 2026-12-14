"""Extend the official probe only for architectural state it cannot observe."""
import importlib.util
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def official_recipe(root):
    """Load the recipe and its encoder from the specified project."""
    def load_module(name):
        spec = importlib.util.spec_from_file_location(name, root / 'isa' / (name + '.py'))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    previous = sys.modules.get('encode')
    sys.modules['encode'] = load_module('encode')
    try:
        return load_module('case_recipe')
    finally:
        if previous is None:
            del sys.modules['encode']
        else:
            sys.modules['encode'] = previous


def build(case, root=ROOT):
    case_recipe = official_recipe(root)
    encode = case_recipe.encode
    options = case.get('state_probe', {})
    approximation = case.get('approximation')
    if not options and not approximation:
        return case_recipe.build(case)
    if 'expect_trap' in case or set(options) - {'ms', 'fflags', 'descriptors'}:
        raise ValueError('Invalid state observation extension')
    observations = {}
    before, after, data, declarations, checks = [], [], [], [], []

    def observe(name, code, instructions):
        symbol = 'ztt_observed_' + name
        instructions.extend([*code, f'la t2, {symbol}', 'sd t1, 0(t2)'])
        data.extend(['.balign 8', f'.globl {symbol}', symbol + ':', '.8byte 0'])
        declarations.append(f'extern uint64_t {symbol};')
        want = case_recipe.integer(case['expect'][name], 64)
        checks.append(f'    errors += check_state("{name}", {symbol}, 0x{want:x}ULL);')
        observations[name] = want

    if 'ms' in options:
        ms = options['ms']
        if ms not in (1, 2, 3):
            raise ValueError('MS setup requires a non-Off state')
        before.extend(['csrr t1, mstatus', 'li t2, -25165825', 'and t1, t1, t2',
                       f'li t2, 0x{ms << 23:x}', 'or t1, t1, t2', 'csrw mstatus, t1'])
        code = ['csrr t1, mstatus', 'srli t1, t1, 23', 'andi t1, t1, 3']
        observe('ms_before', code, before)
        if 'ameown_before' in case['expect']:
            observe('ameown_before', ['csrr t1, 0xcc3', 'andi t1, t1, 1'], before)
        observe('ms_after', code, after)
    if 'fflags' in options:
        flags = options['fflags']
        if not 0 <= flags < 32:
            raise ValueError('Invalid ordinary floating flags')
        before.extend(['li t1, 0x6000', 'csrs mstatus, t1',
                       f'li t1, {flags}', 'csrw fflags, t1'])
        observe('fflags_before', ['csrr t1, fflags'], before)
        observe('fflags_after', ['csrr t1, fflags'], after)
    if options.get('descriptors'):
        inventory = case_recipe.load_inventory()
        for register in options['descriptors']:
            if register in ('acc0', 'acc1', 'acc2', 'acc3'):
                op = 'agettyp'
                fields = {'rd': 6, 'ad': int(register[3:])}
            else:
                op = 'mgettyp'
                fields = {'rd': 6, 'ms1': case_recipe.matrix(register)}
            word = encode(inventory[op], fields)
            code = [f'.4byte 0x{word:08x} # {op}']
            observe(register + '_type_before', code, before)
            observe(register + '_type_after', code, after)
        observe('un_before', ['csrr t1, 0x800', 'andi t1, t1, 1'], before)
        # This must precede every post-target AME operation.
        saved = after[:]
        after.clear()
        observe('un_after', ['csrr t1, 0x800', 'andi t1, t1, 1'], after)
        after.extend(saved)
    for name, csr in (('amestype_before', 0xcc2), ('amefflags_before', 0xcc4),
                      ('amexsat_before', 0xcc5)):
        if name in case['expect']:
            observe(name, [f'csrr t1, 0x{csr:x}'], before)
    original = {key: value for key, value in case.items()
                if key not in ('state_probe', 'approximation')}
    original['expect'] = {key: value for key, value in case['expect'].items()
                          if key not in observations}
    assembly, checker = case_recipe.build(original)
    if approximation:
        # Collect the actual words; the independent verifier applies the limit.
        from suite.inventory import approximation_limit
        approximation_limit(case, root=root)
        if (set(approximation) - {'output', 'max_ulp', 'metric', 'basis'}
                or not {'output', 'max_ulp'} <= set(approximation)
                or approximation['output'] != 'm2' 
                or original['expect'].get('amefflags') != 0
                or any((word & 0x7fffffff) >= 0x7f800000
                       for word in original['expect']['m2'])):
            raise ValueError('Unknown approximation observation policy')
        index = list(original['expect']).index('m2')
        expected_line = f'    errors += check_words("m2", output_{index}, want_{index}, 16);'
        if checker.count(expected_line) != 1:
            raise ValueError('Approximation output checker differs')
        checker = checker.replace(expected_line,
            '    fprintf(stderr, "ACTUAL m2");\n'
            f'    for (unsigned i = 0; i < 16; ++i) fprintf(stderr, " 0x%08x", output_{index}[i]);\n'
            '    fprintf(stderr, "\\n");', 1)
        # Keep the reference in JSON, not as an unused C constant.
        checker, count = re.subn(
            r'^static const uint32_t want_' + str(index) + r'\[\] = .*;\n',
            '', checker, flags=re.M)
        if count != 1:
            raise ValueError('Approximation reference declaration differs')
        index = list(original['expect']).index('amefflags')
        flag_line = f'    errors += check_state("amefflags", state_{index}, 0x0ULL);'
        if checker.count(flag_line) != 1:
            raise ValueError('Approximation flag checker differs')
        checker = checker.replace(
            flag_line,
            f'    fprintf(stderr, "ACTUAL amefflags 0x%lx\\n", (unsigned long)state_{index});\n'
            f'    if (state_{index} & ~1ULL) {{ fprintf(stderr, "FAIL unexpected floating flags\\n"); ++errors; }}', 1)
    # Scratch t1/t2 are not operands of these registered target instructions.
    if any(v in (6, 7) for k, v in case['fields'].items() if k.startswith('rs') or k == 'rd'):
        raise ValueError('State probe would clobber target scalar operands')
    target = 'ztt_target:\n'
    assembly = assembly.replace('.globl ztt_target\n', '\n'.join(before) + '\n.globl ztt_target\n', 1)
    # Capture state after the target and after the official immediate scalar/CSR
    # snapshots, but before descriptor reads or other AME helpers can change it.
    marker = assembly.index(target) + len(target)
    marker = assembly.index('\n', marker) + 1
    lines = assembly[marker:].splitlines(keepends=True)
    offset = 0
    for line in lines:
        if line.startswith(('la t2, state_', 'csrr t1,', 'sd ')):
            offset += len(line)
        else:
            break
    marker += offset
    assembly = assembly[:marker] + '\n'.join(after) + '\n' + assembly[marker:]
    if data:
        assembly += '\n'.join(data) + '\n'
    checker = checker.replace('int verify_generated(void)', '\n'.join(declarations) + '\nint verify_generated(void)', 1)
    checker = checker.replace('    if (!errors)', '\n'.join(checks) + '\n    if (!errors)', 1)
    return assembly, checker


def boundary_reads(case, phase, *, full=True, leaf=False, root=ROOT):
    """Read actual boundary state without restoring or changing target operands.

    Named instructions let offline verification bind each value to its own PC.
    Matrix observations use the official physical-word read operation. Acc data
    remains observed by the original explicit transfer, never by a clobbering
    extra transfer. No AME reads are inserted for an unowned target.
    """
    recipe = official_recipe(root)
    encode = recipe.encode

    code = ['.option push', '.option norvc']
    inventory = recipe.load_inventory()

    def sample(name, instruction):
        code.extend([f'ztt_boundary_{phase}_{name}:', instruction])

    if phase == 'cleanup':
        sample('ameown', 'csrr t1, 0xcc3')
        code.append('.option pop')
        return code
    if phase != 'final':
        for i in range(8):
            sample(f'a{i}', f'addi t1, a{i}, 0')
        csrs = {'ameown': '0xcc3', 'mstatus': 'mstatus'}
        if case.get('acquire', True) and case['instruction'] != 'ame.release':
            csrs.update(amestatus='0x800', amefflags='0xcc4',
                        amexsat='0xcc5', amestype='0xcc2')
        if ('fflags' in case.get('state_probe', {})
                or leaf):
            csrs['fflags'] = 'fflags'
        for name, csr in csrs.items():
            sample(name, f'csrr t1, {csr}')
        if (full or leaf) and case.get('acquire', True) and case['instruction'] != 'ame.release':
            for name in case.get('types', {}):
                acc = name.startswith('acc')
                reg = int(name[3:] if acc else name[1:])
                op = 'agettyp' if acc else 'mgettyp'
                fields = {'rd': 6, 'ad' if acc else 'ms1': reg}
                sample(name + '_type',
                       f'.4byte 0x{encode(inventory[op], fields):08x} # {op}')
                if full and not acc:
                    for i in range(16):
                        code.append(f'li t0, {i}')
                        fields = {'rd': 6, 'ms2': reg, 'rs1': 5}
                        word = encode(inventory['mmove32.x.m'], fields)
                        sample(f'{name}_{i}', f'.4byte 0x{word:08x} # mmove32.x.m')
            # Prove that the read helpers did not change the relevant CSRs.
            for name, csr in csrs.items():
                sample(name + '_readback', f'csrr t1, {csr}')
    if full:
        for index, words in enumerate(case.get('buffers', {}).values()):
            code.append(f'la t2, buffer_{index}')
            for i in range(len(words)):
                sample(f'buffer_{index}_{i}', f'lw t1, {4*i}(t2)')
    code.append('.option pop')
    return code


def add_boundaries(assembly, case, *, full=True, leaf=False, root=ROOT):
    marker = re.search(r'^ztt_target:\n\.4byte [^\n]+$', assembly, re.M)
    if marker is None:
        raise ValueError('Official target boundary missing')
    pre = '\n'.join(boundary_reads(case, 'pre', full=full, leaf=leaf, root=root)) + '\n'
    post = '\n' + '\n'.join(boundary_reads(case, 'post', full=full, leaf=leaf, root=root))
    if leaf and 'fflags' not in case.get('state_probe', {}):
        pre = 'li t1, 0x6000\ncsrs mstatus, t1\ncsrw fflags, zero\n' + pre
    assembly = assembly[:marker.start()] + pre + marker[0] + post + assembly[marker.end():]
    if full and case.get('buffers'):
        cleanup = 'csrr t0, 0xcc3\nandi t0, t0, 1\nbeqz t0, 3f'
        final = '\n'.join(boundary_reads(case, 'final', root=root)) + '\n'
        assembly = assembly.replace(cleanup, final + cleanup, 1)
    cleanup = '\n'.join(boundary_reads(case, 'cleanup', full=False, root=root))
    return assembly.replace('3:\nli a0, 0', '3:\n' + cleanup + '\nli a0, 0', 1)


def special_probe(case, root=ROOT):
    """Use the official probe around a real compiler-produced XAME leaf.

    The setup and readback retain every original assertion. Only physical
    M/Acc names are permuted to the documented ABI. Scalar registers are
    saved as caller state, then arguments are loaded in ABI order. The
    target itself is a linked call, never a literal instruction in this probe.
    """
    from .generator import special_signature
    from .inventory import encoding_rows
    from .verification import machine_word

    _, _, _, abi, matrices, accumulators, scalars = special_signature(case)
    for name in case.get('types', {}):
        acc = name.startswith('acc')
        number = int(name[3:] if acc else name[1:])
        mapping = accumulators if acc else matrices
        if number not in mapping:
            mapping[number] = len(mapping)
    assembly, checker = build(case, root)
    target = re.search(r'^ztt_target:\n\.4byte [^\n]+$', assembly, re.M)
    if target is None:
        raise ValueError('Official target boundary missing')
    # The wrapper preserves caller-saved scalar inputs; the leaf must use
    # the exact ABI operands, including the XLEN result in a0.
    call = ['addi sp, sp, -80', 'sd ra, 64(sp)']
    call.extend(f'sd a{i}, {8 * i}(sp)' for i in range(8))
    call.extend(f'ld a{i}, {8 * source}(sp)' for i, source in enumerate(scalars))
    call.extend(boundary_reads(case, 'pre', root=root))
    call.extend(['.globl ztt_call', 'ztt_call:', 'call ame_target',
                 '.globl ztt_return', 'ztt_return:'])
    call.extend(boundary_reads(case, 'post', root=root))
    if 'rd' in case['fields']:
        call.append(f"sd a0, {8 * (case['fields']['rd'] - 10)}(sp)")
    call.extend(f'ld a{i}, {8 * i}(sp)' for i in range(8))
    call.extend(['ld ra, 64(sp)', 'addi sp, sp, 80'])
    assembly = (assembly[:target.start()] + '\n'.join(call)
                + assembly[target.end():]).replace('.globl ztt_target\n', '', 1)
    if case.get('buffers'):
        cleanup = 'csrr t0, 0xcc3\nandi t0, t0, 1\nbeqz t0, 3f'
        final = '\n'.join(boundary_reads(case, 'final', root=root)) + '\n'
        assembly = assembly.replace(cleanup, final + cleanup, 1)
    cleanup = '\n'.join(boundary_reads(case, 'cleanup', full=False, root=root))
    assembly = assembly.replace('3:\nli a0, 0', '3:\n' + cleanup + '\nli a0, 0', 1)
    rows = encoding_rows(root)

    def remap(match):
        word, name = int(match[1], 16), match[2]
        fields = {field: (word >> int(shift)) & 31 for field, shift in
                  (part.split('@') for part in rows[name]['fields'].split())}
        for field, number in fields.items():
            if field in ('md', 'ms', 'ms1', 'ms2'):
                fields[field] = matrices[number]
            elif field in ('acc', 'ad'):
                fields[field] = accumulators[number]
        mapped = machine_word({'instruction': name, 'fields': fields}, root=root)
        return f'.4byte 0x{mapped:08x} # {name}'

    assembly = re.sub(r'^\.4byte (0x[0-9a-f]+) # ([\w.]+)$', remap, assembly, flags=re.M)
    # The existing trap handler references the real leaf symbol. It cannot
    # turn an unexpected exception into a successful test.
    assembly += '\n' + (root / 'isa/trap.S').read_text(encoding='utf-8')
    main = (root / 'isa/main.c').read_text(encoding='utf-8')
    checker = ('#define CASE_CUSTOM\n#define ztt_target ame_target\n' + main + '\n'
               + checker.replace('#include "case_checks.h"', '#include "case_data.h"'))
    return assembly, checker, abi, matrices, accumulators


if __name__ == '__main__':
    sys.path.insert(0, str(ROOT))
    case = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
    assembly, checker = build(case)
    mode = os.environ.get('AME_SUITE_BOUNDARY')
    if mode:
        # Script entry point uses the same source generator as offline replay.
        assembly = add_boundaries(assembly, case, full=mode == 'full',
                                  leaf=mode == 'leaf')
    output = Path(sys.argv[2])
    (output / 'case.S').write_text(assembly, encoding='utf-8')
    (output / 'case.c').write_text(checker, encoding='utf-8')


def native_observation(evidence, instruction, root=ROOT):
    """Copy the linked straight-line kernel, adding only independent readbacks."""
    from .common import read
    from .inventory import encoding_rows
    from .verification import (elf_bytes, elf_symbols, instruction_bytes,
                               instruction_mnemonic, machine_word, parse_disassembly_line)

    data = (evidence / 'program.elf').read_bytes()
    function = 'ame_matmul' if instruction.endswith('.2d') else 'ame_elementwise'
    start = elf_symbols(data)[function]
    pc = int(read(evidence / 'target-pc.txt').strip(), 16)
    rows = encoding_rows(root)
    row = rows[instruction]
    word = int.from_bytes(elf_bytes(data, pc, 4, True), 'little')
    fields = {name: (word >> int(shift)) & 31 for name, shift in
              (entry.split('@') for entry in row['fields'].split())}
    if word & int(row['mask'], 0) != int(row['value'], 0):
        raise ValueError('Observation target encoding differs')
    matrix_regs = sorted({fields[key] for key in ('ms1', 'ms2', 'md') if key in fields})
    if fields.get('rs1') == 2:
        raise ValueError('Observation cannot change a scalar stack pointer operand')
    csrs = [('amestatus', '0x800'), ('amefflags', '0xcc4'),
            ('amexsat', '0xcc5'), ('amestype', '0xcc2'),
            ('ameown', '0xcc3'), ('fflags', 'fflags')]
    layout = {}
    for name, _ in csrs:
        layout[name] = len(layout)
    for name, _ in csrs:
        layout[name + '_readback'] = len(layout)
    if 'rs1' in fields:
        layout['scalar'] = len(layout)
    for reg in matrix_regs:
        layout[f'm{reg}_type'] = len(layout)
    if 'acc' in fields:
        layout['acc_type'] = len(layout)
    offset = (len(layout) + 1) & ~1
    for reg in matrix_regs:
        layout[f'm{reg}'] = offset
        offset += 8
    if offset > 40:
        raise ValueError('Observation layout exceeds the fixed buffer')

    def helper(name, operands):
        return f'.insn 4, 0x{machine_word({"instruction": name, "fields": operands}, root=root):08x}'

    def snapshot(phase):
        base = phase * 40 * 8
        code = ['.option push', '.option norvc', 'addi sp, sp, -16',
                'sd t0, 0(sp)', 'sd t1, 8(sp)', 'la t0, r4_observed']

        def save(name, operation):
            slot = layout[name]
            code.extend([f'r4_slot_{phase}_{slot}:', operation,
                         f'sd t1, {base + slot * 8}(t0)'])

        # The first and last CSR observations detect readback side effects.
        for name, csr in csrs:
            save(name, f'csrr t1, {csr}')
        if 'rs1' in fields:
            reg = fields['rs1']
            op = ('ld t1, 0(sp)' if reg == 5 else 'ld t1, 8(sp)' if reg == 6
                  else f'mv t1, x{reg}')
            save('scalar', op)
        for reg in matrix_regs:
            save(f'm{reg}_type', helper('mgettyp', {'rd': 6, 'ms1': reg}))
        if 'acc' in fields:
            save('acc_type', helper('agettyp', {'rd': 6, 'ad': fields['acc']}))
        for reg in matrix_regs:
            slot = layout[f'm{reg}']
            code.extend([f'addi t1, t0, {base + slot * 8}',
                         f'r4_store_{phase}_{reg}:',
                         helper('mss.rm', {'ms1': reg, 'rs1': 6})])
            for i in range(slot, slot + 8):
                code.extend([f'r4_slot_{phase}_{i}:', f'ld t1, {base + i * 8}(t0)'])
        for name, csr in csrs:
            save(name + '_readback', f'csrr t1, {csr}')
        code.extend(['ld t1, 8(sp)', 'ld t0, 0(sp)', 'addi sp, sp, 16', '.option pop'])
        return code

    # Accept only the reviewed leaf kernel: no branches, calls or PC-relative
    # references. Its original machine instructions are copied byte for byte.
    allowed = {'msettyp', 'asettyp', 'mls.rm', 'mss.rm', 'mmov.a.m',
               'mmov.m.a', instruction, 'mv', 'addi', 'nop', 'ret'}
    assembly = ['.text', '.balign 4', '.option push', '.option norelax',
                f'.globl {function}', f'.type {function}, @function', function + ':']
    cursor = start
    original = {}
    target_label = None
    for line in read(evidence / 'program.dis').splitlines():
        parsed = parse_disassembly_line(line)
        if parsed is None or parsed['address'] != cursor:
            continue
        raw = instruction_bytes(data, cursor, parsed['bytes'])
        opcode = instruction_mnemonic(parsed, raw)
        size = len(raw)
        word = int.from_bytes(raw, 'little')
        known_ztt = (size == 4 and any(
            name in allowed and word & int(row['mask'], 0) == int(row['value'], 0)
            for name, row in rows.items()))
        if opcode not in allowed and not known_ztt:
            raise ValueError('Observation kernel has unsupported instruction: ' + opcode)
        if cursor == pc:
            assembly.extend(snapshot(0))
        label = f'r4_original_{len(original)}'
        if cursor == pc:
            target_label = label
        original[label] = raw.hex()
        assembly.extend([label + ':', f'.insn {size}, 0x{word:0{size * 2}x}'])
        if cursor == pc:
            assembly.extend(snapshot(1))
        cursor += size
        if opcode == 'ret':
            break
    else:
        raise ValueError('Observation kernel return not established')
    if target_label is None:
        raise ValueError('Observation target not copied')
    assembly.extend(['r4_observe_end:', f'.size {function}, .-{function}', '.option pop',
                     '.bss', '.balign 16', '.globl r4_observed',
                     'r4_observed:', '.zero 640'])
    return '\n'.join(assembly) + '\n', layout, fields, original, target_label
