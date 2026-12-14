"""Static inspection of the original framework and registered case inputs."""
import json
import re
import sys

from .common import ROOT, load, output, read
from .generator import (derived, manual_variation_metadata, validate_probe,
                        variation_metadata, r4_contract, r4_mlir, ruyi_ir)
from .inventory import approximation_limit, check_registry, manifests, plan, registry
from .reference.datatype import descriptor_bits


def manual_reference(case):
    """Recompute reviewed fixed-profile manual data independently of expect."""
    name = case['instruction']
    fields = case['fields']
    tiles = {key: list(values) for key, values in case.get('tiles', {}).items()}
    regs = case.get('registers', {})
    buffers = case.get('buffers', {})
    if name in ('ame.acquire', 'ame.release') and 'ms' in case.get('state_probe', {}):
        # Sections 5.3.1 and 5.3.2, on the available single-hart backend.
        ms = case['state_probe']['ms']
        owned = int(case.get('acquire', True))
        result = {'ameown_before': owned, 'ms_before': ms}
        if name == 'ame.acquire':
            descriptor = regs['a1']
            if descriptor == 0:
                result.update(a0=1, a1=descriptor, ameown=1,
                              ms_after=ms if owned else 1)
            elif descriptor & 3 in (2, 3):
                result.update(a0=4 << 1, a1=descriptor, ameown=owned, ms_after=ms)
            else:
                return None
        else:
            result.update(ameown=0, ms_after=1 if owned else ms)
        return result
    if name == 'mconv.ew' and case.get('types') == {'m0': 'i32', 'm2': 'f32'}:
        from .reference.floating import int_to_f32
        converted = [int_to_f32(value) for value in tiles['m0']]
        initial_flags = case.get('csrs', {}).get('amefflags', 0)
        result = {'m0': tiles['m0'], 'm2': [word for word, _ in converted],
                  'amefflags': initial_flags | int(any(flag for _, flag in converted)),
                  'amestatus': 0}
        if 'fflags' in case.get('state_probe', {}):
            flags = case['state_probe']['fflags']
            result.update(fflags_before=flags, fflags_after=flags,
                          amefflags_before=initial_flags)
        return result
    if (name == 'mconv.ew' and set(case.get('types', {})) == {'m0', 'm2'}
            and case['types']['m0'] == 'f32'):
        from .reference.datatype import integer_type
        from .reference.floating import f32_to_integer
        dtype = integer_type(case['types']['m2'])
        if dtype.width != 32 or not dtype.signed or dtype.saturating:
            return None
        converted = [f32_to_integer(word, dtype) for word in tiles['m0']]
        initial = case.get('csrs', {}).get('amefflags', 0)
        flags = initial
        for _, flag in converted:
            flags |= flag
        result = {'m0': tiles['m0'], 'm2': [word for word, _ in converted],
                  'amestatus': 0, 'amefflags': flags,
                  'amexsat': case['csrs']['amexsat']}
        if 'fflags' in case.get('state_probe', {}):
            ordinary = case['state_probe']['fflags']
            result.update(fflags_before=ordinary, fflags_after=ordinary,
                          amefflags_before=initial)
        return result
    if (name in ('mcmovge.ew', 'mcmovlt.ew', 'mselge.ew', 'msellt.ew')
            and case.get('types') == {'m0': 'f32', 'm1': 'i32', 'm2': 'i32'}):
        import struct
        result = []
        for word, value, old in zip(tiles['m0'], tiles['m1'], tiles['m2']):
            predicate = struct.unpack('<f', struct.pack('<I', word))[0]
            select = predicate >= 0 if name.endswith('ge.ew') else predicate < 0
            result.append((value if select else old if name.startswith('mcmov')
                           else 0) & 0xffffffff)
        tiles['m2'] = result
        ordinary = case['state_probe']['fflags']
        return dict(tiles, amestatus=0, amexsat=case['csrs']['amexsat'],
                    fflags_before=ordinary, fflags_after=ordinary)
    if name in ('mpack.ew.x', 'munpack.ew.x') and 'packed' in buffers:
        # Sections 2.6.1, 6.92 and 6.138: four contiguous i8 squares.
        packed = list(buffers['packed'])
        raw = b''.join(word.to_bytes(4, 'little') for word in packed)
        squares = [list(raw[i:i + 16]) for i in range(0, 64, 16)]
        slot = regs['a0'] & 3
        result = {'a0': regs['a0'], 'packed': packed, 'amestatus': 0}

        def store(name, values, register):
            data = list(buffers[name])
            offset = regs[register].get('word', 0)
            data[offset:offset + len(values)] = values
            return data

        def column_major(values):
            return [values[row * 4 + col] for col in range(4) for row in range(4)]

        def packed_columns():
            raw_columns = bytes(value for square in squares for value in column_major(square))
            return [int.from_bytes(raw_columns[i:i + 4], 'little')
                    for i in range(0, 64, 4)]

        if name == 'mpack.ew.x':
            source = tiles['m0']
            if any(not -128 <= value <= 127 for value in source):
                return None
            squares[slot] = [value & 255 for value in source]
            result.update(m0=source, out=store('out', packed_columns(), 'a2'))
        else:
            values = [value - 256 if value & 128 else value for value in squares[slot]]
            result.update(m2=values, out=store('out', column_major(values), 'a2'),
                          source_out=store('source_out', packed_columns(), 'a3'))
        return result
    if (name == 'madd.ew' and case.get('types') == {'m0': 0, 'm1': 'i32', 'm2': 'i32'}):
        # Section 6.1.3: unsupported tuple sets UN without a destination write.
        csrs = case['csrs']
        result = dict(tiles, amestatus=csrs['amestatus'] | 1,
                      amefflags=csrs['amefflags'], amexsat=csrs['amexsat'],
                      un_before=csrs['amestatus'] & 1, un_after=1,
                      amefflags_before=csrs['amefflags'], amexsat_before=csrs['amexsat'])
        for register in case['state_probe']['descriptors']:
            descriptor = 0 if case['types'][register] == 0 else 0x40000020
            result[register + '_type_before'] = descriptor
            result[register + '_type_after'] = descriptor
        return result
    if name in ('msettyp', 'asettyp'):
        # Sections 6.119 and 6.8: setting the descriptor always clears the data.
        descriptor = regs['a0'] & 0xffffffff
        if name == 'msettyp':
            tiles[f"m{fields['md']}"] = [0] * 16
        else:
            readback = next(operands['md'] for op, operands in case['after']
                            if op == 'mmov.m.a')
            tiles[f'm{readback}'] = [0] * 16
        scratch = next(operands['md'] for op, operands in case['after']
                       if op == 'mmove32.m.x')
        tiles[f'm{scratch}'][regs['a1']] = descriptor
        return dict(tiles, a0=regs['a0'], a1=regs['a1'], amestatus=0)
    if name in ('mgettyp', 'agettyp') and not case.get('before') and not case.get('csrs'):
        from .reference.datatype import integer_type
        key = f"m{fields['ms1']}" if name == 'mgettyp' else f"acc{fields['ad']}"
        descriptor = case['types'][key]
        if descriptor not in ('i32', 'u32'):
            return None
        dtype = integer_type(descriptor)
        return {'a0': dtype.width | (int(dtype.signed) << 30), 'amestatus': 0}
    if name.startswith(('mls.', 'mss.')) and 'data' in buffers and set(tiles) == {'m0'}:
        # Ztt 2.6: a naturally aligned base, byte stride, and ordered segments.
        layout = name.split('.')[1]
        stride = regs['a1'] if layout in ('st', 'tst') else 16
        offset = regs['a0'].get('word', 0)
        mask = (1 << 64) - 1
        data = list(buffers['data'])
        tile = list(tiles['m0'])
        if (type(stride) is not int or not 0 <= stride <= mask
                or type(offset) is not int or not 0 <= offset < len(data)
                or len(tile) != 16):
            raise ValueError('Invalid 4x4 memory reference inputs')
        raw = bytearray().join((value & 0xffffffff).to_bytes(4, 'little')
                               for value in data)
        # Work with offsets from the registered buffer. XLEN arithmetic can
        # yield descending addresses even though the stride is a bit pattern.
        starts = [(4 * offset + segment * stride) & mask for segment in range(4)]
        if any(start + 16 > len(raw) for start in starts):
            raise ValueError('Memory reference exceeds the registered buffer')
        for segment, start in enumerate(starts):
            for element in range(4):
                index = (4 * element + segment if layout in ('cm', 'tst')
                         else 4 * segment + element)
                address = start + 4 * element
                if name.startswith('mls.'):
                    tile[index] = (data[address // 4] if address % 4 == 0 else
                                   int.from_bytes(raw[address:address + 4], 'little'))
                else:
                    raw[address:address + 4] = (tile[index] & 0xffffffff).to_bytes(4, 'little')
                    if address % 4 == 0:
                        # Preserve the original JSON representation of whole words.
                        data[address // 4] = tile[index]
        if name.startswith('mss.'):
            for index, previous in enumerate(data):
                actual = int.from_bytes(raw[4 * index:4 * index + 4], 'little')
                if actual != previous & 0xffffffff:
                    data[index] = actual
        expected = {'m0': tile, 'data': data, 'amestatus': 0}
        if 'a1' in regs:
            expected['a1'] = regs['a1']
        return expected
    if name == 'mbcast.m.x':
        tiles[f"m{fields['md']}"] = [regs['a0']] * 16
        return dict(tiles, a0=regs['a0'], a1=regs['a1'], amestatus=0)
    if name == 'mzero.2d.m':
        tiles[f"m{fields['md']}"] = [0] * 16
        return dict(tiles, amestatus=0)
    if name in ('mzero.2d.acc', 'mmov.m.a', 'mmov.a.m', 'mmov.m.m') and not buffers:
        # The existing cases use only explicit M/Acc copy setup and readback.
        acc = {}
        for op, operands in [*case.get('before', []), [name, fields],
                             *case.get('after', [])]:
            if op == 'mmov.a.m':
                acc[operands['acc']] = list(tiles[f"m{operands['ms']}"])
            elif op == 'mmov.m.a':
                tiles[f"m{operands['md']}"] = list(acc[operands['acc']])
            elif op == 'mmov.m.m':
                tiles[f"m{operands['md']}"] = list(tiles[f"m{operands['ms']}"])
            elif op == 'mzero.2d.acc':
                acc[operands['acc']] = [0] * 16
            else:
                return None
        return dict(tiles, amestatus=0)
    if name in ('mcolbcast.ew.x', 'mrowbcast.ew.x'):
        source = tiles[f"m{fields['ms2']}"]
        index = regs['a0']
        tiles[f"m{fields['md']}"] = [
            source[i * 4 + index if name.startswith('mcol') else index * 4 + j]
            for i in range(4) for j in range(4)]
        return dict(tiles, a0=index, amestatus=0)
    if name in ('mldexp.ew', 'mldexp.ew.x', 'mrdexp.ew', 'mrdexpacc.ew'):
        from .reference.integer import checked
        dest = f"m{fields['md']}"
        values = tiles[f"m{fields['ms2'] if name.endswith('.x') else fields['ms1']}"]
        exponents = ([regs['a0']] * 16 if name.endswith('.x')
                     else tiles[f"m{fields['ms2']}"])
        result = []
        for value, exponent, old in zip(values, exponents, tiles[dest]):
            if name.startswith('mldexp'):
                result.append(checked(value * (1 << exponent)))
            else:
                divisor = 1 << exponent
                if value % divisor:
                    return None
                result.append(checked(value // divisor + (old if name.endswith('acc.ew') else 0)))
        tiles[dest] = result
        expected = dict(tiles, amestatus=0)
        if name.endswith('.x'):
            expected['a0'] = regs['a0']
        return expected
    match = re.fullmatch(r'mmove(8|16|32|64)\.(m\.x|x\.m)', name)
    if match and 'src' in buffers and isinstance(regs.get('a0'), int):
        width = int(match[1])
        raw = bytearray().join((word & 0xffffffff).to_bytes(4, 'little')
                               for word in buffers['src'])
        count = width // 8
        # Sections 6.62-6.69: the high index bits are ignored.
        index = (regs['a0'] % (len(raw) // count)) * count
        value = regs['a2']
        if match[2] == 'm.x':
            raw[index:index + count] = (value & ((1 << width) - 1)).to_bytes(count, 'little')
            name_out = 'out'
        else:
            value = int.from_bytes(raw[index:index + count], 'little')
            name_out = 'readback'
        words = [int.from_bytes(raw[i:i + 4], 'little') for i in range(0, len(raw), 4)]
        out = list(buffers[name_out])
        offset = regs['a3'].get('word', 0)
        out[offset:offset + len(words)] = words
        return {'src': list(buffers['src']), 'a0': regs['a0'], 'a2': value,
                name_out: out, 'amestatus': 0}
    return None


def control_reference(case):
    """Evaluate the fixed control probes from their input, not their assertions."""
    name = case['instruction']
    fields = case['fields']
    tiles = {key: list(values) for key, values in case.get('tiles', {}).items()}
    buffers = {key: list(values) for key, values in case.get('buffers', {}).items()}
    regs = case.get('registers', {})
    acc = {}

    def reg(index):
        return regs['a' + str(index - 10)]

    def transpose_packed(values):
        raw = b''.join(word.to_bytes(4, 'little') for word in values)
        converted = bytes(raw[start + 4 * col + row]
                          for start in range(0, len(raw), 16)
                          for row in range(4) for col in range(4))
        return [int.from_bytes(converted[i:i + 4], 'little')
                for i in range(0, len(converted), 4)]

    def transfer(op, operands):
        if op in ('mls.rm', 'mls.cm', 'mss.rm', 'mss.cm'):
            address = reg(operands['rs1'])
            data = buffers[address['buffer']]
            offset = address.get('word', 0)
            if op.startswith('mls'):
                values = data[offset:offset + 16]
                tiles['m' + str(operands['md'])] = (
                    transpose_packed(values) if op.endswith('.cm') else values)
            else:
                values = tiles['m' + str(operands['ms1'])]
                data[offset:offset + 16] = (
                    transpose_packed(values) if op.endswith('.cm') else values)
        elif op == 'mmov.a.m':
            acc[operands['acc']] = list(tiles['m' + str(operands['ms'])])
        elif op == 'mmov.m.a':
            tiles['m' + str(operands['md'])] = list(acc[operands['acc']])
        elif op == 'mmove32.m.x':
            values = tiles['m' + str(operands['md'])]
            values[reg(operands['rs1']) % 16] = reg(operands['rs2'])
        else:
            raise ValueError('Unreviewed control operation: ' + op)

    for op, operands in case.get('before', []):
        transfer(op, operands)
    result = {'amestatus': 0, **case.get('csrs', {})}
    if name in ('mgettyp', 'agettyp'):
        key = ('m' + str(fields['ms1']) if name == 'mgettyp'
               else 'acc' + str(fields['ad']))
        desc = case['types'][key]
        result['a' + str(fields['rd'] - 10)] = (
            {'i32': 0x40000020, 'u32': 0x20, 'f32': 0x20300120}[desc]
            if desc in ('i32', 'u32', 'f32') else int(desc, 0))
    elif name == 'mmove32.x.m':
        result['a' + str(fields['rd'] - 10)] = tiles[
            'm' + str(fields['ms2'])][reg(fields['rs1']) % 16] & 0xffffffff
    else:
        transfer(name, fields)
    for op, operands in case.get('after', []):
        transfer(op, operands)
    result.update(buffers)
    # Store-only and move controls observe the transfer via memory or GPRs.
    # Packed i8 controls observe squares via memory, not an i32 tile readback.
    if name not in ('mss.rm', 'mmove32.m.x', 'mmove32.x.m'):
        result.update({key: values for key, values in tiles.items()
                       if case.get('types', {}).get(key) != '0x40000008'})
    if 'fflags' in case.get('state_probe', {}):
        result['fflags_before'] = result['fflags_after'] = case['state_probe']['fflags']
    return result


def case_reference_error(item, *, root=ROOT, trap_cause_only=False):
    """Recompute the concrete registered oracle, not an instruction approval."""
    folder = root / item['path']
    try:
        case = load(folder / 'case.json')
        golden = load(folder / 'golden.json')
        design = load(folder / 'design.json')
        if (case['instruction'] != item['instruction']
                or design['instruction'] != item['instruction']
                or any(design[key] != item[key] for key in ('section', 'kind')
                       if key in design)
                or case.get('expect', {}) != golden):
            raise ValueError('Case, design or Golden identity differs')
        reference = item['reference']
        if trap_cause_only:
            # Ztt 5.2 and 6.1.1-6.1.2: executing an AME instruction
            # without ownership raises Illegal Instruction (mcause=2).
            # The existing official probe does not capture post-trap state.
            if (reference != 'manual' or item['group'] != 'R3'
                    or item['kind'] != 'ownership-trap'
                    or design.get('profile') != 'gem5-default'
                    or not design.get('reference_note')
                    or case != {'instruction': 'madd.ew',
                                'fields': {'md': 2, 'ms1': 0, 'ms2': 1},
                                'acquire': False, 'expect_trap': 2}
                    or golden != {}):
                raise ValueError('Independent no-ownership trap cause contract differs')
            return ''
        if reference in ('manual', 'manual_control'):
            if not design.get('reference_note'):
                raise ValueError('Independent hand calculation missing')
            expected = (control_reference(case) if reference == 'manual_control'
                        else manual_reference(case))
            if expected is None:
                if 'expect_trap' in case:
                    raise ValueError(
                        f"Expected mcause={case['expect_trap']}; "
                        "complete target-trap state reference missing")
                raise ValueError('Complete independent state reference missing')
            if expected != golden:
                raise ValueError('Independent manual calculation differs')
        else:
            expected_case, expected, pairs = derived(item, root=root)
            if expected_case != case or expected != golden:
                raise ValueError('Independent generated reference differs')
            for name, content in pairs.items():
                if read(folder / name) != content:
                    raise ValueError('Paired source differs: ' + name)
        return ''
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        return str(exc)


def check_disassembly():
    (ROOT / 'tmp').mkdir(exist_ok=True)
    from pathlib import Path
    from struct import pack_into
    from tempfile import TemporaryDirectory
    from unittest.mock import patch
    from .verification import (differences, elf_bytes, elf_symbols, instruction_bytes,
                               instruction_mnemonic, parse_disassembly_line,
                               scalar_trace_values, trace_match)

    code = bytes.fromhex('1305000001052e858280678000001f00')
    elf = bytearray(120 + len(code))
    elf[:6] = b'\x7fELF\x02\x01'
    pack_into('<H', elf, 18, 243)
    pack_into('<Q', elf, 32, 64)
    pack_into('<HH', elf, 54, 56, 1)
    pack_into('<IIQQQQQQ', elf, 64, 1, 5, 120, 0x1000, 0,
              len(code), len(code), 2)
    elf[120:] = code
    formats = (
        ('1000: 00000513 addi a0,zero,0', 'addi'),
        ('1000: 13 05 00 00 addi a0,zero,0', 'addi'),
        ('1000: .word 0x00000513', '.word'),
        ('1000: .4byte 0x00000513', '.4byte'),
        ('1004: 0501 c.addi a0,0', 'addi'),
        ('1004: .short 0x0501', '.short'),
        ('1006: 2e 85 c.mv a0,a1', 'mv'),
        ('1008: 8082 c.jr ra', 'ret'),
        ('1008: .2byte 0x8082', 'ret'),
        ('100a: 00008067 jalr zero,0(ra)', 'ret'),
        ('1000: <unknown>', '<unknown>'),
    )
    for text, name in formats:
        parsed = parse_disassembly_line(text)
        raw = instruction_bytes(elf, parsed['address'], parsed['bytes'])
        if instruction_mnemonic(parsed, raw) != name:
            raise ValueError('Disassembly alias regression: ' + text)
    for address, encoded in ((0x1000, code[:2]), (0x1004, code[4:8]),
                             (0x1000, b'\x00' * 4), (0x100e, None)):
        try:
            instruction_bytes(elf, address, encoded)
        except ValueError:
            continue
        raise ValueError('Invalid disassembly encoding accepted')
    if instruction_mnemonic({'mnemonic': 'c.nop'}, b'\x01\x00') != 'nop':
        raise ValueError('Compressed nop regression')
    for parser, args in ((elf_bytes, (b'\x7fELF\x02\x01', 0x1000, 4)),
                         (elf_symbols, (b'\x7fELF\x02\x01',)),
                         (elf_bytes, (elf[:-1], 0x1000, 4)),
                         (elf_bytes, (elf, 0x2000, 4))):
        try:
            parser(*args)
        except ValueError:
            continue
        raise ValueError('Invalid ELF accepted')
    if differences({'m0': [-3, 0xffffffff]}, {'m0': [0xfffffffd, 0xffffffff]}):
        raise ValueError('Signed storage-word comparison regression')
    for actual in ([1 << 32], [-1], [True]):
        if not differences({'m0': [1]}, {'m0': actual}):
            raise ValueError('Invalid actual probe word accepted')
    try:
        differences({'m0': [1 << 32]}, {'m0': [0]})
    except ValueError:
        pass
    else:
        raise ValueError('Out-of-range expected word silently truncated')

    # Synthetic RV64 fixture: exercises the real ELF/disassembly/trace caller,
    # not the tested component or any official case/Golden.
    with TemporaryDirectory(dir=ROOT / 'tmp') as tmp:
        path = Path(tmp)
        (path / 'm5out').mkdir()
        (path / 'probe.elf').write_bytes(elf)
        (path / 'probe.dis').write_text(
            '1000: 00000513 addi a0,zero,0\n'
            '1004: 0501 c.addi a0,0\n'
            '1006: 2e 85 c.mv a0,a1\n'
            '1008: 8082 c.jr ra\n'
            '100a: 00008067 jalr zero,0(ra)\n', encoding='utf-8')
        trace = path / 'm5out/exec.log'
        normal = (
            '1: system.cpu: T0 : 0x1000 @fixture : addi : IntAlu : D=0x0\n'
            '2: system.cpu: T0 : 0x1004 @fixture+4 : c_addi : IntAlu : D=0x0\n'
            '3: system.cpu: T0 : 0x1006 @fixture+6 : c.mv : IntAlu : D=0x123\n'
            '4: system.cpu: T0 : 0x1008 @fixture+8 : ret\n')
        trace.write_text(normal, encoding='utf-8')
        with patch('suite.verification.encoding_rows', return_value={}):
            def observe():
                return scalar_trace_values(path, [(0x1008, 10)], direct=True).get(
                    (0x1008, 10), {})

            if observe().get('actual') != 0x123:
                raise ValueError('Scalar trace dataflow regression')
            # Equal ticks are legal in Exec, and compressed aliases are
            # accepted only when they describe the same linked instruction.
            trace.write_text(normal.replace('4: system.cpu', '3: system.cpu')
                             .replace('c.mv', 'mv'), encoding='utf-8')
            if observe().get('actual') != 0x123:
                raise ValueError('Valid trace alias or equal tick rejected')
            for name, content in (
                    ('wrong mnemonic', normal.replace('c.mv', 'c.addi')),
                    ('wrong target mnemonic', normal.replace(': ret', ': addi')),
                    ('cross-thread', normal.replace('4: system.cpu: T0',
                                                    '4: system.cpu: T1')),
                    ('cross-CPU', normal.replace('4: system.cpu:', '4: other.cpu:')),
                    ('out-of-order ticks', normal.replace('4: system.cpu', '1: system.cpu')),
                    ('malformed trace header', normal.replace('3: system.cpu:',
                                                               'bad: system.cpu:'))):
                trace.write_text(content, encoding='utf-8')
                try:
                    observed = observe()
                except ValueError:
                    continue
                if observed:
                    raise ValueError('Invalid scalar trace accepted: ' + name)
            for name, content in (
                    ('faulting write', normal.replace('D=0x123', 'D=0x123 FAULTING')),
                    ('missing data', normal.replace('D=0x123', '')),
                    ('duplicate data', normal.replace('D=0x123', 'D=0x123 D=0x456')),
                    ('over-width data', normal.replace('D=0x123', 'D=0x10000000000000000')),
                    ('repeated target', normal + normal.splitlines()[-1].replace(
                        '4: system.cpu', '5: system.cpu') + '\n')):
                trace.write_text(content, encoding='utf-8')
                if observe():
                    raise ValueError('Invalid scalar evidence accepted: ' + name)
            trace.write_text(normal, encoding='utf-8')
            if not trace_match(trace, 0x1008, 'ret'):
                raise ValueError('Valid target trace rejected')
            trace.write_text(normal.replace('4: system.cpu: T0', '4: system.cpu: T1'),
                             encoding='utf-8')
            try:
                trace_match(trace, 0x1008, 'ret')
            except ValueError:
                pass
            else:
                raise ValueError('Cross-context target trace accepted')
    print('Disassembly, ELF width and scalar trace positive/negative integration checks passed')


def check_report_contract():
    (ROOT / 'tmp').mkdir(exist_ok=True)
    from copy import deepcopy
    from .delivery import (attempt_outcomes, execution_lines, execution_path_error,
                           functional_result, native_pass_verified, native_primary_bound,
                           final_acceptance)
    from .verification import primary_preservation, primary_state_verified

    # These are global framework regressions, not additional selected DUT
    # executions. Missing representatives must be reported explicitly.
    rows = manifests()

    def representative(description, predicate):
        item = next((row for row in rows if predicate(row)), None)
        if item is None:
            raise ValueError('Missing global report regression case: ' + description)
        return item

    mmul_base = representative('mmul.ew/base',
                               lambda row: row['instruction'] == 'mmul.ew'
                               and row['kind'] == 'base')
    trap_item = representative('madd.ew/ownership-trap',
                               lambda row: row['kind'] == 'ownership-trap')
    memory_control = representative('controls/mls.rm',
                                    lambda row: row['id'] == 'controls/mls.rm')
    elementwise_case = representative('integer_elementwise',
                                      lambda row: row['reference'] == 'integer_elementwise')
    measurement_case = representative('f32_measurement',
                                      lambda row: row['reference'] == 'f32_measurement')
    predicates = [representative(name + '/mixed-predicate',
                                 lambda row, name=name: row['instruction'] == name
                                 and row['kind'] == 'mixed-predicate')
                  for name in ('mcmovge.ew', 'mcmovlt.ew', 'mselge.ew', 'msellt.ew')]
    for row in (mmul_base, trap_item, memory_control, elementwise_case,
                measurement_case, *predicates):
        for name in ('case.json', 'golden.json', 'design.json'):
            path = ROOT / row['path'] / name
            if not path.is_file():
                raise ValueError('Missing global report regression input: '
                                 + path.relative_to(ROOT).as_posix())

    probe = {'status': 'PASS', 'probe_path_verified': True,
             'probe_instruction_count': 12, 'target_executions': 1}
    probe_line = '- Probe execution path: 12 dynamic records, target executions 1'
    if execution_lines(probe, {}, functional='PASS') != [
            'Functional result: PASS', probe_line]:
        raise ValueError('Generated probe report regression')

    state = {
        'scope': 'primary_probe', 'observation_scope': 'primary_probe',
        'primary_elf_sha256': 'a' * 64, 'primary_target_pc': '0x80000000',
        'target_word': '0x1810012b', 'target_fields': {'md': 2},
        'target_trace_line': 'target trace', 'target_executions': 1,
        'probe_path_verified': True, 'state_before': {'m2': [1]},
        'state_after': {'m2': [2]}, 'primary_physical_state_verified': True,
        'non_target_acc_data': 'VERIFIED', 'non_target_m_data': 'VERIFIED',
        'all_slots_independently_trace_bound': True, 'raw_capture_verified': True,
    }
    primary = {'status': 'PASS_NATIVE', 'probe_path_verified': True,
               'target_executions': 1, 'native_state_scope': state}
    primary_line = '- Primary target execution path verified; target executions 1'
    if execution_lines(primary, {}, functional='PASS') != [
            'Functional result: PASS', primary_line]:
        raise ValueError('Native Primary report regression')

    special = dict(primary, probe_instruction_count=12)
    if probe_line not in execution_lines(special, {}):
        raise ValueError('Native special probe report regression')

    failed = deepcopy(primary)
    failed.update(status='FAIL', reason='Non-target matrix changed')
    failed['native_state_scope']['non_target_m_data'] = 'FAILED'
    lines = execution_lines(failed, {}, functional='FAIL')
    if (lines[0] != 'Functional result: FAIL' or primary_line not in lines
            or '- Cause: Non-target matrix changed' not in lines):
        raise ValueError('Primary functional failure report regression')

    for stage, reason in (('compile', 'Compiler failed'),
                          ('simulate', 'Simulator failed')):
        value = {'status': 'FAIL', 'failed_stage': stage, 'reason': reason}
        lines = execution_lines(value, {}, functional='FAIL')
        if lines[0] != 'Functional result: FAIL' or '- Cause: ' + reason not in lines:
            raise ValueError('Failed stage report regression: ' + stage)
    for status in ('NOT_RUN', 'NOT_APPLICABLE_CONTROL'):
        lines = execution_lines({'status': status}, {})
        if lines != ['Raw observations only; no functional result published.']:
            raise ValueError('Unexecuted route report regression: ' + status)

    measured = dict(probe, actual={'m2': [1]},
                    approximation={'output': 'm2', 'reference_step_distances': [1]})
    lines = execution_lines(measured, {'m2': [0]})
    if ('- No independently reviewed numerical precision limit; measurement only.'
            not in lines or any(line.startswith('Functional result: PASS')
                                for line in lines)):
        raise ValueError('Approximation report regression')

    invalid = [dict(primary, native_state_scope={}),
               dict(primary, target_executions=2),
               dict(primary, native_state_scope=dict(state, raw_capture_verified=False)),
               dict(primary, native_state_scope=dict(
                   state, primary_physical_state_verified=False))]
    invalid.extend([dict(primary, native_state_scope=None),
                    dict(probe, probe_instruction_count=0),
                    dict(probe, target_executions=None)])
    for value in invalid:
        if (not execution_path_error(value)
                or not any(line.startswith('- Execution path evidence invalid:')
                           for line in execution_lines(value, {}))):
            raise ValueError('Unbound execution path accepted by report')

    # These are isolated contract fixtures, not DUT observations.
    item = {'id': 'R4/fixture/base', 'group': 'R4', 'instruction': 'mmul.ew',
            'reference': 'exact_i32_product', 'ame': 'native', 'kind': 'base'}
    primary = dict(primary, pc=state['primary_target_pc'], word=state['target_word'],
                   operands=state['target_fields'], trace_line=state['target_trace_line'],
                   boundary={'before': state['state_before'], 'after': state['state_after'],
                             'initial_verified': True, 'missing': [],
                             'observer_differences': [], 'cleanup_differences': [],
                             'pending_state': [], 'state_differences': []},
                   controls_ok=True, profile_identity='fixture', paired_profile_equal=True,
                   compilation_verified=True, observation_complete=True,
                   dataflow_verified=True, writeback_address={'status': 'VERIFIED'},
                   stage={'simulate': 0}, last_successful_stage='ELF_OK',
                   observation_contract='special_boundary')
    state['target_state_preservation'] = 'VERIFIED'
    direct = dict(probe, controls_ok=True, profile_identity='fixture',
                  observation_complete=True, trace_line='fixture',
                  input_dataflow={'status': 'VERIFIED'}, target_dataflow='VERIFIED')
    aggregate = {'direct': direct, 'ame': dict(primary, ruyi_execution=deepcopy(primary),
                 ruyi_codegen={'status': 'OBJECT_OK', 'input': 'ruyi.ll',
                               'input_sha256': 'fixture'},
                 ruyi_assembly={'status': 'ASSEMBLY_OK', 'input': 'ruyi.ll',
                                'input_sha256': 'fixture'})}
    expected = dict.fromkeys(('Direct', 'Buddy', 'Ruyi'), 'PASS')
    for reviewed in (False, True):
        comparisons = {}
        functional, compiled = attempt_outcomes(
            ROOT, item, ROOT, aggregate, [], contract_ok=reviewed,
            independent_input=True, profile_pending=set(), comparisons=comparisons)
        if comparisons != expected or functional != (expected if reviewed else {}):
            raise ValueError('Frozen comparison was hidden or independently approved')
        if compiled != {'Buddy': 'PASS', 'Ruyi': 'PASS'}:
            raise ValueError('Compilation result changed with contract review')

    # An actual mismatch in a reviewed exact state assertion can coexist with
    # an unreviewed numeric or flag contract. A partial comparison is not PASS.
    measured_item = dict(item, reference='f32_measurement')
    partial = deepcopy(primary)
    partial_state = partial['native_state_scope']
    partial_state['pending_primary_contract'] = [
        'amefflags.NX', 'finite approximation accuracy']
    difference = {'name': 'm4', 'expected': [1], 'actual': [0]}
    primary_preservation(partial_state, [difference])
    partial.update(status='OBLIGATION_FAILED',
                   state_differences=partial_state['state_differences'])
    partial['boundary']['pending_state'] = ['amefflags.NX']
    if (primary_state_verified(partial_state, require_preserved=False)
            or not primary_state_verified(
                partial_state, require_preserved=False, allow_semantic_pending=True)
            or native_primary_bound(partial)
            or not native_primary_bound(partial, allow_semantic_pending=True)
            or native_pass_verified(partial)
            or functional_result(ROOT, measured_item, ROOT, partial, 'ame', []) != 'FAIL'):
        raise ValueError('Exact state failure was hidden by the precision contract')
    from .delivery import failure_candidate, failure_observed
    scoped_measurement = deepcopy(partial)
    scoped_measurement.update(
        observation_complete=False, measurement_anomaly_verified=True,
        differences=[{'name': 'm2', 'index': 0,
                      'expected': 0x3f800000, 'actual': 0x7f800000}],
        approximation={'numeric_observation_complete': True,
                       'nonfinite_indices': [0], 'flags_status': 'NOT_ESTABLISHED'})
    for route in ('ame', 'ruyi'):
        if (functional_result(ROOT, measured_item, ROOT, scoped_measurement, route, []) != 'FAIL'
                or not failure_candidate(ROOT, ROOT, {route: scoped_measurement}, route)
                or not failure_observed(scoped_measurement)
                or native_pass_verified(scoped_measurement)):
            raise ValueError('Bound partial Native measurement was lost or promoted')
        broken = deepcopy(scoped_measurement)
        broken['native_state_scope']['raw_capture_verified'] = False
        if functional_result(ROOT, measured_item, ROOT, broken, route, []):
            raise ValueError('Partial measurement bypassed the Primary binding')
        broken = deepcopy(scoped_measurement)
        broken['approximation']['numeric_observation_complete'] = False
        if functional_result(ROOT, measured_item, ROOT, broken, route, []):
            raise ValueError('Unbound partial measurement was accepted')
    if ('- Primary state capture verified; full semantic contract not established.'
            not in execution_lines(partial, {})):
        raise ValueError('Partial physical capture report regression')
    for field, value in (
            ('raw_capture_verified', False),
            ('pending_primary_contract', ['Independent target data: m2']),
            ('raw_unreviewed_changes', ['raw bank']),
            ('raw_post_execute_changes', ['unbound change']),
            ('failed_stage', 'raw_bank_capture')):
        broken = deepcopy(partial)
        broken['native_state_scope'][field] = value
        if functional_result(ROOT, measured_item, ROOT, broken, 'ame', []):
            raise ValueError('Incomplete exact state proof accepted: ' + field)
    clean = deepcopy(partial)
    primary_preservation(clean['native_state_scope'], [])
    clean['state_differences'] = []
    if functional_result(ROOT, measured_item, ROOT, clean, 'ame', []):
        raise ValueError('Unreviewed finite accuracy obtained a numeric verdict')

    guard = deepcopy(partial)
    guard.update(guard_failure=True, guard_assertion_verified=True,
                 input_dataflow={'status': 'VERIFIED'})
    guard['native_state_scope'].update(
        writeback_failure_bound=True, writeback_failure_kind='GUARD_FAILURE',
        lifecycle_status='RAW_BOUNDARIES_OBSERVED')
    if functional_result(ROOT, measured_item, ROOT, guard, 'ame', []) != 'FAIL':
        raise ValueError('Bound output guard failure was hidden')
    guard['native_state_scope']['writeback_failure_bound'] = False
    guard['state_differences'] = []
    if functional_result(ROOT, measured_item, ROOT, guard, 'ame', []):
        raise ValueError('Unbound output guard failure accepted')

    trap = dict(primary, probe_path_verified=False,
                unexpected_target_trap={'pc': primary['pc'], 'cause': 2},
                trap_preconditions_verified=True, observation_complete=False)
    trap['native_state_scope'] = dict(state, raw_capture_verified=True,
        trap_target_bound=True, lifecycle_status='RAW_ABNORMAL_LIFECYCLE_OBSERVED',
        execute_return={'fault_pointer': 1})
    if functional_result(ROOT, measured_item, ROOT, trap, 'ame', []) != 'FAIL':
        raise ValueError('Bound target trap was hidden by the precision contract')
    trap['native_state_scope']['trap_target_bound'] = False
    if functional_result(ROOT, measured_item, ROOT, trap, 'ame', []):
        raise ValueError('Unbound target trap accepted')

    # The existing final acceptance must reject the malformed proof even
    # though its raw status and all other route observations say PASS.
    row = dict(group='R4', section='6.70', instruction='mmul.ew', case='base',
               id=item['id'], mapping='EQUIVALENT_FOUND', evidence='fixture',
               executed=1, buddy_executed=1, ruyi_executed=1,
               pc=primary['pc'], word=primary['word'], direct='PASS',
               ame_compile='ELF_OK', buddy_object='fixture', ame_execution='PASS_NATIVE',
               ruyi_codegen='OBJECT_OK', ruyi_assembly='ASSEMBLY_OK',
               ruyi_verdict='PASS_NATIVE')
    # The actual independent case reference permits a technical result without
    # granting independent instruction approval. A missing reference still fails.
    formal = final_acceptance(item, row, direct, aggregate['ame'], [], [], True,
                              functional=expected, comparisons=expected)
    observed = json.loads(formal['observations'])
    if (formal['result'] != 'PASS'
            or any(observed[name]['frozen_assertion_result'] != 'PASS' for name in expected)
            or any(observed[name]['independent_instruction_review'] != 'REVIEW_REQUIRED'
                   for name in expected)
            or any(formal[field] != 'PASS' for field in (
                'direct_functional', 'buddy_functional', 'ruyi_functional'))):
        raise ValueError('Concrete technical result and independent approval conflated')
    if formal['technical_evidence_complete'] != 1:
        raise ValueError('Complete technical observation requires formal approval')
    # Keep independently bound functional failure distinct from missing evidence.
    wrong = dict(direct, status='FAIL', differences=[{'name': 'm2', 'expected': 1,
                                                      'actual': 2}])
    failed_row = dict(row, direct='FAIL')
    failed_functional = dict(expected, Direct='FAIL')
    mismatch = final_acceptance(item, failed_row, wrong, aggregate['ame'], [], [], True,
                                functional=failed_functional)
    if mismatch['result'] != 'FAIL' or mismatch['technical_evidence_complete'] != 1:
        raise ValueError('Complete functional failure misclassified as missing evidence')
    incomplete = final_acceptance(item, failed_row, dict(wrong, observation_complete=False),
                                  aggregate['ame'], [], [], True,
                                  functional=failed_functional)
    if incomplete['technical_evidence_complete'] != 0:
        raise ValueError('Partial functional failure accepted as complete evidence')
    # A bounded raw measurement is not a functional precision result.
    measured_direct = dict(direct, status='OBLIGATION_FAILED',
                           measurement_complete=True, actual={'amefflags': [0]},
                           boundary={'initial_verified': True})
    measured_native = deepcopy(clean)
    for observed in (measured_direct, measured_native):
        observed.update(measurement_complete=True, actual={'amefflags': [0]},
                        approximation={'numeric_observation_complete': True,
                                       'limit_documented': False,
                                       'flags_status': 'NOT_ESTABLISHED'})
    measured_aggregate = dict(aggregate['ame'], **measured_native)
    measured_aggregate['ruyi_execution'] = deepcopy(measured_native)
    measured_row = dict(row, direct='OBLIGATION_FAILED',
                        ame_execution='OBLIGATION_FAILED',
                        ruyi_verdict='OBLIGATION_FAILED')
    formal = final_acceptance(measured_item, measured_row, measured_direct,
                              measured_aggregate, [], [], True)
    if (formal['result'] != 'FAIL' or formal['technical_evidence_complete'] != 1
            or any(formal[field] for field in ('direct_functional', 'buddy_functional',
                                               'ruyi_functional'))):
        raise ValueError('Complete unbounded measurement misclassified')
    for broken in (dict(measured_direct, actual={}),
                   dict(measured_direct, controls_ok=False),
                   dict(measured_direct, observation_complete=False),
                   dict(measured_direct, approximation={'numeric_observation_complete': False})):
        formal = final_acceptance(measured_item, measured_row, broken,
                                  measured_aggregate, [], [], True)
        if formal['technical_evidence_complete'] != 0:
            raise ValueError('Incomplete measurement accepted')
    formal = final_acceptance(measured_item, measured_row, measured_direct,
                              measured_aggregate, [], [], True, measurement_allowed=False)
    if formal['technical_evidence_complete'] != 0:
        raise ValueError('Measurement with unverified profile or reference accepted')
    broken_native = deepcopy(measured_aggregate)
    broken_native['ruyi_execution']['native_state_scope']['raw_capture_verified'] = False
    formal = final_acceptance(measured_item, measured_row, measured_direct,
                              broken_native, [], [], True)
    if formal['technical_evidence_complete'] != 0:
        raise ValueError('Missing Native capture accepted as a complete measurement')

    reasons = [item['id'] + ': Independent case reference missing']
    formal = final_acceptance(item, row, direct, aggregate['ame'], [], reasons, True,
                              comparisons=expected)
    if (formal['result'] != 'FAIL' or reasons[0] not in formal['reason']
            or any(formal[field] for field in (
                'direct_functional', 'buddy_functional', 'ruyi_functional'))):
        raise ValueError('Missing concrete reference accepted')
    broken_direct = dict(direct, probe_instruction_count=0)
    formal = final_acceptance(item, row, broken_direct, aggregate['ame'], [], [], True)
    if formal['direct'] != 'FAIL' or formal['result'] != 'FAIL':
        raise ValueError('Malformed execution proof passed final acceptance')
    broken_native = dict(aggregate['ame'], native_state_scope=None)
    formal = final_acceptance(item, row, direct, broken_native, [], [], True)
    if formal['buddy_execution'] != 'FAIL' or formal['result'] != 'FAIL':
        raise ValueError('Malformed Primary record passed final acceptance')

    # Exercise the actual four registered predicate inputs with sample
    # fixtures. Empty labels intentionally bypass ELF sampling, not replay.
    from .verification import boundary_evidence
    for registered in predicates:
        case = load(ROOT / registered['path'] / 'case.json')
        samples = {}
        for phase, values in (('pre', case['tiles']), ('post', case['expect'])):
            for key, descriptor in case['types'].items():
                samples[phase + '_' + key + '_type'] = descriptor_bits(descriptor)
                for i, word in enumerate(values[key]):
                    samples[f'{phase}_{key}_{i}'] = word & 0xffffffff
            for key, value in (
                    ('ameown', 1), ('amestatus', 0), ('amexsat', 0),
                    ('amestype', 0), ('fflags', case['state_probe']['fflags'])):
                samples[phase + '_' + key] = value
            for reg in range(8):
                samples[f'{phase}_a{reg}'] = reg
        for before_flags, after_flags, pending_nv, difference in (
                (0, 0, True, False), (0, 0x10, True, False),
                (0, 0x11, True, True), (0x10, 0x10, False, False),
                (0x10, 0, False, True)):
            samples.update(pre_amefflags=before_flags, post_amefflags=after_flags)
            observed = boundary_evidence(
                case, samples, {}, b'', {}, case['fields'], trap=False, full=True)
            if (not observed['initial_verified'] or observed['missing']
                    or ('amefflags.NV' in observed['pending_state']) != pending_nv
                    or ('amefflags' in observed['state_differences']) != difference):
                raise ValueError('Predicate flag contract regression: ' + registered['id'])

    # Verify the existing registry's review binding without creating approval.
    from .inventory import contract_review_digest, contract_reviewed
    entry = deepcopy(registry()['mmul.ew'])
    entry['research'].pop('review', None)
    entry['research']['contract_status'] = 'VERIFIED'
    if contract_reviewed(entry):
        raise ValueError('Status alone granted an independent review')
    entry['research']['review'] = {'reviewer': 'Regression fixture',
                                   'basis': 'Synthetic binding check only'}
    entry['research']['review']['sha256'] = contract_review_digest(entry)
    if not contract_reviewed(entry):
        raise ValueError('Review scope binding regression')
    entry['research']['boundary_obligations'] += ' Changed fixture scope.'
    if contract_reviewed(entry):
        raise ValueError('Stale review scope accepted')
    from .delivery import same_failure
    def flag_failure(flags):
        return {
            'profile_identity': 'fixture',
            'trace_line': 'target trace',
            'word': '0x1810012b',
            'observation_contract': 'special_boundary',
            'dataflow_verified': True,
            'stage': {'simulate': 1},
            'boundary': {
                'initial_verified': True, 'missing': [],
                'observer_differences': [], 'pending_state': ['amefflags.NV']},
            'native_state_scope': {
                'pending_primary_contract': ['amefflags.NV']},
            'state_differences': [{
                'name': 'amefflags', 'expected': 0, 'actual': flags}],
        }
    first_flag_failure = flag_failure(0x01)
    second_flag_failure = flag_failure(0x11)
    if not same_failure(first_flag_failure, second_flag_failure):
        raise ValueError('Pending NV bit changed an otherwise identical NX failure')
    if (first_flag_failure['state_differences'][0]['actual'] != 0x01
            or second_flag_failure['state_differences'][0]['actual'] != 0x11):
        raise ValueError('Failure signature normalization changed raw flag evidence')

    if same_failure(flag_failure(0x10), flag_failure(0x10)):
        raise ValueError('Unknown flag alone confirmed as repeated failure')
    sticky_lost = flag_failure(0)
    sticky_lost['state_differences'][0]['expected'] = 0x10
    sticky_lost['native_state_scope']['raw_state_before'] = {'amefflags': 0x10}
    if not same_failure(sticky_lost, deepcopy(sticky_lost)):
        raise ValueError('Known sticky flag loss was masked')
    different_mask = flag_failure(0x01)
    different_mask['boundary']['pending_state'] = []
    different_mask['native_state_scope']['pending_primary_contract'] = []
    if same_failure(first_flag_failure, different_mask):
        raise ValueError('Different pending contracts treated as one failure')

    measured_first = deepcopy(first_flag_failure)
    measured_first.update(measurement_anomaly_verified=True,
                          numeric_assertion_verified=False,
                          differences=[{'name': 'm2', 'index': 0,
                                        'expected': 0x3f800000,
                                        'actual': 0x7f800000}])
    measured_second = deepcopy(measured_first)
    measured_second['differences'][0]['actual'] = 0x7fc00000
    if (not same_failure(measured_first, deepcopy(measured_first))
            or same_failure(measured_first, measured_second)):
        raise ValueError('Concurrent numeric anomaly lost from state failure signature')

    # The same pending flag bit must be handled by every route and history check.
    from pathlib import Path
    from unittest.mock import patch
    from .delivery import (ruyi_observation, ruyi_history_conflict,
                           needs_reproduction, control_verdicts)
    direct_first = deepcopy(first_flag_failure)
    direct_second = deepcopy(second_flag_failure)
    for observed in (direct_first, direct_second):
        observed.pop('native_state_scope')
        observed.pop('observation_contract')
        observed.pop('stage')
        observed['boundary']['before'] = {'amefflags': 0}
    if not same_failure(direct_first, direct_second):
        raise ValueError('Direct and Native use different flag comparison rules')
    direct_unknown = deepcopy(direct_first)
    direct_unknown['state_differences'][0]['actual'] = 0x10
    if same_failure(direct_unknown, direct_unknown):
        raise ValueError('Direct unknown flag alone confirmed as a failure')

    def cross_record(observed):
        return {'controls_ok': True, 'ruyi_execution': dict(
            observed, controls_ok=True, paired_profile_equal=True),
            'ruyi_codegen': {'status': 'OBJECT_OK'},
            'ruyi_assembly': {'status': 'ASSEMBLY_OK'}}

    first_cross, second_cross = map(cross_record,
                                   (first_flag_failure, second_flag_failure))
    if ruyi_observation(first_cross) != ruyi_observation(second_cross):
        raise ValueError('Ruyi history does not use the normalized signature')
    with patch('suite.delivery.prior_attempts', return_value=[Path('prior')]), \
            patch('suite.delivery.recheck', return_value=({'ame': first_cross}, [])):
        if ruyi_history_conflict(ROOT, item, Path('current'), second_cross):
            raise ValueError('Identical established Ruyi failures conflict')
        if needs_reproduction(ROOT, item, Path('current'), {'ame': second_cross}, [], 'ruyi'):
            raise ValueError('Equivalent Ruyi failures trigger an unnecessary reproduction')
    changed_cross = cross_record(flag_failure(0x02))
    with patch('suite.delivery.prior_attempts', return_value=[Path('prior')]), \
            patch('suite.delivery.recheck', return_value=({'ame': first_cross}, [])):
        if not ruyi_history_conflict(ROOT, item, Path('current'), changed_cross):
            raise ValueError('Different established Ruyi failures were merged')

    # Order is not assertion identity; omitted and conflicting evidence is.
    ordered = deepcopy(direct_first)
    ordered['differences'] = [
        {'name': 'm2', 'index': 0, 'expected': 1, 'actual': 2},
        {'name': 'm2', 'index': 1, 'expected': 3, 'actual': 4}]
    reordered = deepcopy(ordered)
    reordered['differences'].reverse()
    if not same_failure(ordered, reordered):
        raise ValueError('Assertion order changed the failure identity')
    reordered['differences'].append(dict(reordered['differences'][0]))
    if same_failure(ordered, reordered):
        raise ValueError('Duplicate assertion was silently removed')

    # A compile diagnostic must not hide a separate observed target failure.
    concurrent = deepcopy(first_cross)
    concurrent['ruyi_assembly'] = {'status': 'TARGET_MISSING'}
    if (ruyi_observation(concurrent)[0] != 'TARGET_MISSING'
            or ruyi_observation(concurrent, include_compile=False)
            != ruyi_observation(first_cross)):
        raise ValueError('Concurrent Ruyi execution observation lost')
    scoped = cross_record(flag_failure(0))
    scoped['ruyi_execution']['status'] = 'OBLIGATION_FAILED'
    with patch('suite.delivery.scoped_native_success', return_value=True), \
            patch('suite.delivery.failure_observed', return_value=False), \
            patch('suite.delivery.prior_attempts', return_value=[Path('prior')]), \
            patch('suite.delivery.recheck', return_value=({'ame': scoped}, [])):
        if not ruyi_history_conflict(ROOT, item, Path('current'), {}):
            raise ValueError('Missing current observation hid prior scoped evidence')

    from .verification import guest_trap
    special_trap = 'trap mcause=5 mepc=0x80000000 mtval=0x0'
    bridge_trap = 'TRAP mcause=5 pc=0x80000000'
    for record, rc, bridge in (
            (special_trap + '\nFAIL unexpected trap', 3, False),
            (bridge_trap, 4, True)):
        if guest_trap(record, rc, bridge=bridge) != {
                'cause': 5, 'pc': '0x80000000'}:
            raise ValueError('Original trap handler output was not accepted')
        for bad, status in ((record + '\n' + record, rc),
                            (record + '\ntrap', rc),
                            (record + '\nTRAP\tmalformed', rc),
                            (record + '\nPASS case', rc),
                            (record, 0), (record.replace('0x80000000', '0x80000000x'), rc)):
            try:
                guest_trap(bad, status, bridge=bridge)
            except ValueError:
                pass
            else:
                raise ValueError('Malformed or contradictory trap record accepted')

    # The original pilot wrapper may turn a simulator success into exit 2.
    if guest_trap('gem5_exit=0\ncase_exit=2', 2) is not None:
        raise ValueError('Normal wrapper exit was interpreted as a trap')
    if guest_trap(special_trap + '\nFAIL unexpected trap\n'
                  'gem5_exit=3\ncase_exit=3', 3) != {
                      'cause': 5, 'pc': '0x80000000'}:
        raise ValueError('Consistent trap exit records were rejected')
    for bad, rc in (
            ('PASS case\ncase_exit=3', 0),
            ('PASS case\n gem5_exit=3', 0),
            ('PASS case\n gem5_exit=0\ngem5_exit=0', 0),
            ('PASS case\ncase_exit=bad', 0),
            ('PASS case\n FAIL unexpected trap', 0),
            (special_trap + '\nFAIL unexpected trap\n case_exit=0', 3),
            (special_trap + '\nFAIL unexpected trap\n PASS case', 3)):
        try:
            guest_trap(bad, rc)
        except ValueError:
            pass
        else:
            raise ValueError('Contradictory or malformed guest termination accepted')

    for malformed in ('trap', 'TRAP\tbad', 'trap: bad', ' trap'):
        try:
            guest_trap(malformed + '\nPASS case', 0)
        except ValueError:
            pass
        else:
            raise ValueError('Malformed trap token accepted as normal execution')

    # A partial trap cause reference can disprove its own assertion only.
    if (not case_reference_error(trap_item)
            or case_reference_error(trap_item, trap_cause_only=True)):
        raise ValueError('Independent trap cause and complete state scope conflated')
    wrong_trap = {
        'status': 'OBLIGATION_FAILED', 'controls_ok': True,
        'profile_identity': 'fixture', 'word': '0x0010012b',
        'expected_word': '0x0010012b', 'probe_path_verified': True,
        'probe_instruction_count': 12, 'target_executions': 1,
        'pc': '0x80000000', 'route': 'DIRECT_ISA',
        'unexpected_target_trap': {'cause': 5, 'pc': '0x80000000'},
        'trap_preconditions_verified': True}
    relocated = deepcopy(wrong_trap)
    relocated['pc'] = '0x80001000'
    relocated['unexpected_target_trap']['pc'] = relocated['pc']
    if not same_failure(wrong_trap, relocated):
        raise ValueError('Equivalent bound target fault changed with relocation')
    relocated['unexpected_target_trap']['pc'] = '0x80002000'
    if same_failure(wrong_trap, relocated):
        raise ValueError('Unbound trap PC was accepted')
    for cause, bound, wanted in ((5, True, {'Direct': 'FAIL'}),
                                 (2, True, {}), (5, False, {})):
        observed = deepcopy(wrong_trap)
        observed['unexpected_target_trap']['cause'] = cause
        observed['trap_preconditions_verified'] = bound
        result, _ = attempt_outcomes(
            ROOT, trap_item, ROOT, {'direct': observed, 'ame': {}}, [],
            contract_ok=False, trap_reference=True, independent_input=False,
            profile_pending=set())
        if result != wanted:
            raise ValueError('Partial trap cause verdict regression')
    observed = dict(wrong_trap, status='TRAP_OBSERVED',
                    expected_target_trap={'cause': 2, 'pc': '0x80000000'})
    observed.pop('unexpected_target_trap')
    result, _ = attempt_outcomes(
        ROOT, trap_item, ROOT, {'direct': observed, 'ame': {}}, [],
        contract_ok=False, trap_reference=True, independent_input=False,
        profile_pending=set())
    if result:
        raise ValueError('Partial trap cause evidence granted complete PASS')

    absent = dict(wrong_trap, exit=1, trace_line='normal target trace',
                  boundary={'initial_verified': True},
                  missing_expected_trap={'cause': 2, 'pc': wrong_trap['pc']})
    absent.pop('unexpected_target_trap')
    for changed, wanted in (({}, {'Direct': 'FAIL'}),
                            ({'target_executions': 0}, {}),
                            ({'trap_preconditions_verified': False}, {}),
                            ({'trace_line': 'FAULTING'}, {}),
                            ({'exit': 0}, {}),
                            ({'observed_trap': {'cause': 2, 'pc': wrong_trap['pc']}}, {})):
        result, _ = attempt_outcomes(
            ROOT, trap_item, ROOT, {'direct': dict(absent, **changed), 'ame': {}},
            [], contract_ok=False, trap_reference=True,
            independent_input=False, profile_pending=set())
        if result != wanted:
            raise ValueError('Missing expected trap assertion scope regression')

    # A correctly bound expected trap contradicts a later missing/wrong
    # trap, even though the cause-only observation is not a complete PASS.
    from .delivery import (automatic_verdict, direct_trap_cause_observed,
                           failure_assertions, assertion_history)
    correct = dict(wrong_trap)
    correct.pop('unexpected_target_trap')
    correct.update(status='TRAP_OBSERVED', exit=0,
                   boundary={'initial_verified': True},
                   expected_target_trap={'cause': 2, 'pc': wrong_trap['pc']},
                   observed_trap={'cause': 2, 'pc': wrong_trap['pc']})
    if not direct_trap_cause_observed(correct):
        raise ValueError('Bound expected trap cause was lost')
    if direct_trap_cause_observed(dict(correct, target_executions=0)):
        raise ValueError('Unbound expected trap cause was accepted')
    prior = ROOT / 'tmp' / 'prior-trap'
    repeated = ROOT / 'tmp' / 'repeated-trap'
    current = ROOT / 'tmp' / 'current-trap'
    with patch('suite.delivery.prior_attempts', return_value=[prior, repeated]), \
            patch('suite.delivery.recheck', side_effect=[
                ({'direct': correct}, []), ({'direct': absent}, [])]):
        status, detail = automatic_verdict(
            ROOT, trap_item, current, {'direct': absent}, [], 'direct')
        if (status != 'OBLIGATION_FAILED'
                or detail.get('scoped_pass_attempts') != [str(prior.relative_to(ROOT))]):
            raise ValueError('Expected trap success disappeared from failure history')
    with patch('suite.delivery.prior_attempts', return_value=[prior]), \
            patch('suite.delivery.recheck', return_value=({'direct': absent}, [])):
        status, _ = automatic_verdict(
            ROOT, trap_item, current, {'direct': correct}, [], 'direct')
        if status != 'OBLIGATION_FAILED':
            raise ValueError('Expected trap success erased a historical missing trap')
    assertion_rows = []
    functional, _ = attempt_outcomes(
        ROOT, trap_item, current, {'direct': correct, 'ame': {}}, [],
        contract_ok=False, trap_reference=True, independent_input=False,
        profile_pending=set(), assertions=assertion_rows)
    if (functional or len(assertion_rows) != 1
            or assertion_rows[0]['result'] != 'PASS'
            or assertion_rows[0]['channel'] != 'trap_cause_only'):
        raise ValueError('Expected trap scope was promoted or omitted')

    # All existing controls must retain their independently selected fields.
    for control in (row for row in rows if row['group'] == 'controls'):
        case = load(ROOT / control['path'] / 'case.json')
        expected = control_reference(case)
        if expected != case['expect']:
            raise ValueError('Control reference scope differs: ' + control['id'])
        for key in expected:
            truncated = deepcopy(case)
            del truncated['expect'][key]
            if control_reference(truncated) == truncated['expect']:
                raise ValueError('Missing control assertion accepted: ' + key)
    control = memory_control
    with patch('suite.delivery.source_root', return_value=ROOT), \
            patch('suite.delivery.case_reference_error', return_value='Missing reference'), \
            patch('suite.delivery.automatic_verdict', return_value=('', {})):
        result = control_verdicts(ROOT, control, ROOT, aggregate, [])
        if any(value != 'FAIL' for value in result.values()):
            raise ValueError('Missing control reference did not block dependent acceptance')

    # Check the actual registered case reference rather than a fixture status.
    from tempfile import TemporaryDirectory
    from .verification import measure_approximation, differences
    mmul_cases = [row for row in rows if row['instruction'] == 'mmul.ew']
    with TemporaryDirectory(dir=ROOT / 'tmp') as temporary:
        folder = Path(temporary)
        fixture = mmul_base
        case = load(ROOT / fixture['path'] / 'case.json')
        (folder / 'input').mkdir()
        (folder / 'input/case.json').write_text(json.dumps(case))
        (folder / 'direct').mkdir()
        want = case['expect']['m2'][0] & 0xffffffff
        base_failure = dict(direct_first, route='DIRECT_ISA',
                            controls_ok=True, observation_complete=True,
                            status='OBLIGATION_FAILED', artifact='direct',
                            probe_path_verified=True, target_executions=1,
                            probe_instruction_count=10, exit=1,
                            input_dataflow={'status': 'VERIFIED'},
                            target_dataflow='VERIFIED')
        base_failure['expected_word'] = base_failure['word']

        def atoms(actual):
            difference = {'name': 'm2', 'index': 0,
                          'expected': want, 'actual': actual}
            readback = {
                name: [word & 0xffffffff for word in value]
                if isinstance(value, list) else
                [(int(value, 0) if isinstance(value, str) else value) & ((1 << 64) - 1)]
                for name, value in case['expect'].items()}
            readback['m2'][0] = actual
            result = dict(base_failure, differences=[difference], actual=readback)
            (folder / 'direct/run.log').write_text(
                'gem5 exit: semi:ADP_Stopped_ApplicationExit\n'
                f'FAIL m2[0] expected=0x{want:08x} actual=0x{actual:08x}\n')
            return result, failure_assertions(ROOT, fixture, folder,
                                              result, 'direct', [])

        first, first_atoms = atoms(want ^ 1)
        second, second_atoms = atoms(want ^ 2)
        common = [atom for atom in first_atoms if atom in second_atoms]
        if (len(first_atoms) != 2 or len(second_atoms) != 2
                or len(common) != 1 or common[0][0] != 'state'
                or common[0][1].get('bit_mask') != 1
                or same_failure(first, second)):
            raise ValueError('Stable assertion subset and complete failure set conflated')
        (folder / 'direct/run.log').write_text(
            'gem5 exit: semi:ADP_Stopped_ApplicationExit\n')
        if failure_assertions(ROOT, fixture, folder, second, 'direct', []) != common:
            raise ValueError('Unbound numerical assertion accepted alongside state failure')
        if failure_assertions(ROOT, fixture, folder,
                              dict(second, target_executions=0), 'direct', []):
            raise ValueError('Invalid execution count accepted for failure assertions')
        first, _ = atoms(want ^ 1)
        first['actual']['m2'][1] ^= 1
        first['differences'] = differences(case['expect'], first['actual'])
        extracted = failure_assertions(ROOT, fixture, folder, first, 'direct', [])
        if {entry['index'] for channel, entry in extracted
                if channel == 'numeric' and entry.get('name') == 'm2'} != {0, 1}:
            raise ValueError('Later independently read matrix mismatch was lost')
        first['state_differences'] = [
            {'name': 'm4', 'expected': [10, 20], 'actual': [11, 21]}]
        extracted = failure_assertions(ROOT, fixture, folder, first, 'direct', [])
        if {entry['element_index'] for channel, entry in extracted
                if channel == 'state' and entry.get('name') == 'm4'} != {0, 1}:
            raise ValueError('Bound state vector was not split into elements')
        # A changed difference not present in the rechecked ACTUAL vector
        # must not be promoted from the first checker mismatch.
        next(d for d in first['differences']
             if d.get('name') == 'm2' and d.get('index') == 1)['actual'] ^= 2
        extracted = failure_assertions(ROOT, fixture, folder, first, 'direct', [])
        if any(channel == 'numeric' and entry.get('index') == 1
               for channel, entry in extracted):
            raise ValueError('Unbound extra numeric difference accepted')

    # Compare a stable element against different errors, a successful
    # readback, an incomplete observation and a different profile.
    context = {'id': mmul_base['id'], 'route': 'Direct',
               'profile_identity': 'fixture', 'word': '0x0000002b'}
    history_rows = []
    history_attempts = []
    for i, values in enumerate(([11, 21], [11, 22], [10, 21],
                                [12, 20], [10, 20], None, [11, 21])):
        path = 'fixture/attempt-' + str(i)
        entry = dict(context, attempt=path)
        if i == 6:
            entry['profile_identity'] = 'other'
        outcome = '' if values is None else 'PASS' if values == [10, 20] else 'FAIL'
        observation = {'actual': {'m2': values}} if values is not None else {}
        history_attempts.append(dict(entry, functional=outcome, observation=observation))
        if outcome == 'FAIL':
            for index, (want, got) in enumerate(zip([10, 20], values)):
                if want != got:
                    history_rows.append(dict(entry, channel='numeric', result='FAIL',
                        required_attempts=2, assertion=json.dumps({
                            'name': 'm2', 'index': index, 'expected': want, 'actual': got},
                            sort_keys=True, separators=(',', ':'))))
    assertion_history(history_rows, history_attempts)
    row = history_rows[0]
    if (row['observations'], row['pass_attempts'], row['other_mismatch_attempts'],
            row['incomplete_attempts'], row['incomparable_attempts'],
            row['repeated_mismatch'], row['conflicting_history']) != (2, 2, 1, 1, 1, 1, 1):
        raise ValueError('Independent assertion history conflates repeated and conflicting results')


    # Correct, wrong and missing expected traps share one scoped assertion.
    with TemporaryDirectory(dir=ROOT / 'tmp') as temporary:
        trap_rows, trap_attempts = [], []
        for index, observed in enumerate((correct, wrong_trap, absent)):
            attempt = Path(temporary) / f'attempt-{index}'
            (attempt / 'input').mkdir(parents=True)
            (attempt / 'input/case.json').write_bytes(
                (ROOT / trap_item['path'] / 'case.json').read_bytes())
            attempt_outcomes(ROOT, trap_item, attempt,
                             {'direct': observed, 'ame': {}}, [],
                             contract_ok=False, trap_reference=True,
                             independent_input=False, profile_pending=set(),
                             assertions=trap_rows, assertion_attempts=trap_attempts)
        assertion_history(trap_rows, trap_attempts)
        if (len(trap_rows) != 3 or any(
                row['channel'] != 'trap_cause_only'
                or row['observations'] != 1
                or row['incomplete_attempts'] != 0
                or row['conflicting_history'] != 1
                for row in trap_rows)
                or any(row['pass_attempts'] != 1
                       or row['other_mismatch_attempts'] != 1
                       for row in trap_rows if row['result'] == 'FAIL')):
            raise ValueError('Wrong and missing traps lost their comparable history')

    # A separately bound successful field is usable despite another failure.
    first = dict(history_rows[0])
    second = dict(context, attempt='fixture/other-field', functional='FAIL',
                  observation={'actual': {'m2': [10, 20]}},
                  bound_fields={'numeric': ['m2']})
    assertion_history([first], [history_attempts[0], second])
    if first['pass_attempts'] != 1 or first['incomplete_attempts']:
        raise ValueError('Independently bound matching field was lost')
    second.pop('bound_fields')
    assertion_history([first], [history_attempts[0], second])
    if first['pass_attempts'] or first['incomplete_attempts'] != 1:
        raise ValueError('Unbound matching field was accepted')
    second['bound_fields'] = {'numeric': ['m2']}
    second['observation']['actual']['m2'][0] = 11
    second['observation']['approximation'] = {
        'output': 'm2', 'limit_documented': True, 'max_ulp': 2,
        'reference_step_distances': [1, 0]}
    assertion_history([first], [history_attempts[0], second])
    if first['pass_attempts'] != 1:
        raise ValueError('Reviewed within-limit measurement treated as exact mismatch')
    second['observation']['approximation']['limit_documented'] = False
    assertion_history([first], [history_attempts[0], second])
    if first['pass_attempts'] or first['incomplete_attempts'] != 1:
        raise ValueError('Unreviewed precision accepted as successful history')

    # A different attempt's legitimate preservation expectation is not
    # interchangeable with the earlier failed assertion's expected value.
    context_state = dict(context, route='Buddy')
    state_rows, state_attempts = [], []
    for index, (want, got) in enumerate(((10, 11), (11, 10))):
        entry = dict(context_state, attempt=f'fixture/state-{index}')
        detail = {'name': 'integer', 'element_index': 0,
                  'state_view': 'raw_primary', 'expected': want, 'actual': got}
        state_rows.append(dict(entry, channel='state', result='FAIL',
                               required_attempts=2, assertion=json.dumps(
                                   detail, sort_keys=True, separators=(',', ':'))))
        state_attempts.append(dict(
            entry, functional='FAIL', bound_fields={'raw_primary': ['integer']},
            observation={'native_state_scope': {
                'raw_state_expected': {'integer': [want, 20]},
                'state_after': {'integer': [got, 20]}}}))
    assertion_history(state_rows, state_attempts)
    if any((row['observations'], row['pass_attempts'],
            row['incomparable_attempts'], row['conflicting_history']) != (1, 0, 1, 0)
           for row in state_rows):
        raise ValueError('Changing preservation expectations created a false success')
    first = dict(state_rows[0])
    second = dict(state_attempts[1], functional='PASS')
    second['observation'] = {'native_state_scope': {
        'raw_state_expected': {'integer': [11, 20]},
        'state_after': {'integer': [11, 20]}}}
    assertion_history([first], [state_attempts[0], second])
    if first['pass_attempts'] or first['incomparable_attempts'] != 1:
        raise ValueError('Successful but different state expectation conflated')
    second['observation']['native_state_scope']['raw_state_expected']['integer'][0] = 10
    second['observation']['native_state_scope']['state_after']['integer'][0] = 10
    assertion_history([first], [state_attempts[0], second])
    if first['pass_attempts'] != 1:
        raise ValueError('Comparable independently checked state success lost')
    second['observation']['native_state_scope'].pop('raw_state_expected')
    assertion_history([first], [state_attempts[0], second])
    if first['pass_attempts'] or first['incomplete_attempts'] != 1:
        raise ValueError('State success inferred without its own expectation')

    from .executor import run_path
    with TemporaryDirectory(dir=ROOT / 'tmp') as temporary:
        folder = Path(temporary)
        (folder / 'runs').mkdir()
        (folder / 'other').mkdir()
        (folder / 'runs/linked').symlink_to(folder / 'other', target_is_directory=True)
        with patch('suite.executor.ROOT', folder):
            if run_path('ordinary') != folder / 'runs/ordinary':
                raise ValueError('Ordinary Run path changed')
            try:
                run_path('linked')
            except ValueError:
                pass
            else:
                raise ValueError('Linked Run path accepted')
            (folder / 'runs/linked').unlink()
            (folder / 'runs').rmdir()
            (folder / 'runs').symlink_to(folder / 'other', target_is_directory=True)
            try:
                run_path('ordinary')
            except ValueError:
                pass
            else:
                raise ValueError('Linked runs directory accepted')

    from .delivery import publish_archive, verify_archive_volumes, logical_assertion_object
    case = load(ROOT / mmul_base['path'] / 'case.json')
    want = case['expect']['m2'][0]
    actual = {'operands': {'md': 1}}
    numeric = {'index': 0, 'expected': want, 'actual': want ^ 1}
    state = dict(numeric, name='m1', element_index=0,
                 state_view='raw_primary', assertion_scope='target_data')
    if (logical_assertion_object(case, actual, 'numeric', numeric) != 'm2[0]'
            or logical_assertion_object(case, actual, 'state', state) != 'm2[0]'
            or logical_assertion_object(case, actual, 'state',
                                        dict(state, name='m4'))):
        raise ValueError('Logical target mapping conflates unrelated physical objects')

    # Exercise the same volume path as package with a small fixture limit.
    import hashlib
    import zipfile
    with TemporaryDirectory(dir=ROOT / 'tmp') as temporary:
        folder = Path(temporary)
        dest = folder / 'output'
        dest.mkdir()
        archive = folder / 'fixture.zip'
        evidence = bytes(range(256)) * 48
        with zipfile.ZipFile(archive, 'w') as stream:
            stream.writestr('fixture/evidence.bin', evidence)
            stream.writestr('fixture/SHA256SUMS',
                            hashlib.sha256(evidence).hexdigest() + '  evidence.bin\n')
        data = archive.read_bytes()
        volumes = publish_archive(archive, dest, limit=4096)
        if (len(volumes) < 2 or any(path.stat().st_size > 4096 for path in volumes)
                or verify_archive_volumes(volumes, limit=4096) != (
                    len(data), hashlib.sha256(data).hexdigest())):
            raise ValueError('Lossless ZIP volume publication differs')
        for broken in (volumes[:-1], list(reversed(volumes)),
                       [volumes[0], *volumes[:-1]]):
            try:
                verify_archive_volumes(broken, limit=4096)
            except ValueError:
                pass
            else:
                raise ValueError('Invalid volume sequence accepted')
        with zipfile.ZipFile(volumes[-1]) as stream:
            meta = stream.read('VOLUME.json')
            chunk = stream.read('chunk.bin')
        with zipfile.ZipFile(volumes[-1], 'w') as stream:
            stream.writestr('VOLUME.json', meta)
            stream.writestr('chunk.bin', bytes([chunk[0] ^ 1]) + chunk[1:])
        try:
            verify_archive_volumes(volumes, limit=4096)
        except ValueError:
            pass
        else:
            raise ValueError('Tampered volume accepted')
        # Consistent chunk hashes alone are insufficient for a review archive.
        for kind in ('not-zip', 'bad-manifest', 'missing-manifest'):
            invalid = folder / (kind + '.zip')
            if kind == 'not-zip':
                invalid.write_bytes(b'x' * 8192)
            else:
                with zipfile.ZipFile(invalid, 'w') as stream:
                    stream.writestr(kind + '/evidence.bin', evidence)
                    if kind == 'bad-manifest':
                        stream.writestr(kind + '/SHA256SUMS',
                                        '0' * 64 + '  evidence.bin\n')
            try:
                publish_archive(invalid, dest, limit=4096)
            except ValueError:
                pass
            else:
                raise ValueError('Invalid reconstructed review archive accepted: ' + kind)
            if list(dest.glob(kind + '*.zip')):
                raise ValueError('Invalid review archive was published')

    for registered in mmul_cases:
        if case_reference_error(registered):
            raise ValueError('Concrete mmul reference missing: ' + registered['id'])
    registered = mmul_base
    folder = ROOT / registered['path']
    with TemporaryDirectory(dir=ROOT / 'tmp') as tmp:
        copied = Path(tmp) / registered['path']
        copied.mkdir(parents=True)
        for name in ('case.json', 'golden.json', 'design.json'):
            (copied / name).write_bytes((folder / name).read_bytes())
        wrong = load(copied / 'golden.json')
        wrong['m2'][0] ^= 1
        (copied / 'golden.json').write_text(json.dumps(wrong))
        if not case_reference_error(registered, root=Path(tmp)):
            raise ValueError('Corrupt independent Golden accepted')

    with TemporaryDirectory(dir=ROOT / 'tmp') as tmp:
        frozen = Path(tmp)
        for name in ('registry/instructions.json', 'isa/instructions.csv'):
            dest = frozen / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes((ROOT / name).read_bytes())
        representative = elementwise_case
        dest = frozen / representative['path'] / 'design.json'
        dest.parent.mkdir(parents=True)
        dest.write_bytes((ROOT / representative['path'] / 'design.json').read_bytes())
        if derived(representative, root=frozen) != derived(representative):
            raise ValueError('Frozen reference root changed a valid oracle')
        # A reference generated under another root must not use the live CSV.
        encoding = frozen / 'isa/instructions.csv'
        encoding.unlink()
        try:
            derived(representative, root=frozen)
        except OSError:
            pass
        else:
            raise ValueError('Frozen reference silently used the live encoding table')

    case = load(ROOT / measurement_case['path'] / 'case.json')
    # Validate the real registered contract, if present. Regression cases
    # for an absent or invalid limit must not require a production gap.
    approximation_limit(case)
    arbitrary = deepcopy(case)
    arbitrary['approximation'].update(
        max_ulp=0 if case['approximation'].get('max_ulp') != 0 else 1,
        metric='fp32_reference_steps', basis='Isolated unregistered fixture')
    for reviewed in (False, True):
        with patch('suite.inventory.contract_reviewed', return_value=reviewed):
            try:
                approximation_limit(arbitrary)
            except ValueError:
                pass
            else:
                raise ValueError('Unapproved or unregistered precision limit accepted')
    case = deepcopy(case)
    case['approximation']['max_ulp'] = None
    if approximation_limit(case) is not None:
        raise ValueError('Missing precision limit was invented')
    actual = {key: value if isinstance(value, list) else [value]
              for key, value in case['expect'].items()}
    # This fixture substitutes only the approved-limit lookup, not DUT data or
    # production approvals. Exercise the metric at and beyond the bound.
    measured = deepcopy(actual)
    destination = case['approximation']['output']
    measured[destination][0] += 1
    for limit, expected_precision in (
            (None, 'NOT_ESTABLISHED'), (1, 'WITHIN_DOCUMENTED_LIMIT'), (0, 'FAILED')):
        result = {'observation_complete': True,
                  'differences': differences(case['expect'], measured)}
        with patch('suite.inventory.approximation_limit', return_value=limit):
            measure_approximation(case, measured, result)
        if result['approximation']['precision_status'] != expected_precision:
            raise ValueError('Documented precision metric regression')

    for malformed in ([], measured[destination][:-1],
                      [True] + measured[destination][1:],
                      [1 << 32] + measured[destination][1:]):
        invalid = dict(measured, **{destination: malformed})
        result = {'observation_complete': True, 'differences': []}
        measure_approximation(case, invalid, result)
        if (result['observation_complete']
                or result['approximation']['precision_status'] != 'NOT_ESTABLISHED'):
            raise ValueError('Incomplete FP32 measurement was accepted')

    for malformed in ([], [True], [32], [-1], '0', [0, 0]):
        invalid = dict(measured, amefflags=malformed)
        result = {'observation_complete': True, 'differences': []}
        measure_approximation(case, invalid, result)
        if (result['observation_complete']
                or result['approximation']['flags_status'] != 'NOT_ESTABLISHED'):
            raise ValueError('Invalid measured AME flag word was accepted')
    incomplete_flags = deepcopy(actual)
    incomplete_flags[destination][0] = 0x7f800000
    for words in ([], [32], [True]):
        incomplete_flags['amefflags'] = words
        result = {'observation_complete': True,
                  'differences': differences(case['expect'], incomplete_flags)}
        measure_approximation(case, incomplete_flags, result)
        if (result['observation_complete']
                or not result['approximation'].get('numeric_observation_complete')
                or result['approximation']['nonfinite_indices'] != [0]
                or result['approximation']['flags_status'] != 'NOT_ESTABLISHED'
                or not any(d.get('name') == destination
                           for d in result['differences'])
                or any(d.get('name') == 'amefflags'
                       for d in result['differences'])):
            raise ValueError('Invalid flag evidence erased a bound numeric anomaly')
    scoped_direct = dict(direct, status='OBLIGATION_FAILED', route='DIRECT_ISA',
                         observation_complete=False, measurement_anomaly_verified=True,
                         word='0x0000002b', expected_word='0x0000002b', exit=1,
                         boundary={'initial_verified': True, 'missing': [],
                                   'observer_differences': []},
                         approximation=result['approximation'],
                         differences=result['differences'])
    if (functional_result(ROOT, measurement_case, ROOT, scoped_direct, 'direct', []) != 'FAIL'
            or not failure_candidate(ROOT, ROOT, {'direct': scoped_direct}, 'direct')):
        raise ValueError('Bound partial Direct numeric anomaly was lost')
    for key, value in (('measurement_anomaly_verified', False),
                       ('input_dataflow', {'status': 'FAILED'}),
                       ('boundary', {'initial_verified': False}),
                       ('probe_path_verified', False)):
        if functional_result(ROOT, measurement_case, ROOT,
                             dict(scoped_direct, **{key: value}), 'direct', []):
            raise ValueError('Unbound Direct numeric anomaly accepted: ' + key)

    state_only = dict(scoped_direct, measurement_anomaly_verified=False,
                      differences=[], state_differences=[
                          {'name': 'm0', 'expected': [1], 'actual': [2]}])
    if functional_result(ROOT, measurement_case, ROOT, state_only, 'direct', []) != 'FAIL':
        raise ValueError('Independent state failure lost with invalid guest flags')
    for change in ({'boundary_readback_mismatch': {'m0': 'fixture'}},
                   {'boundary': {'initial_verified': True, 'observer_differences': ['m0']}},
                   {'state_differences': []}):
        if functional_result(ROOT, measurement_case, ROOT,
                             dict(state_only, **change), 'direct', []):
            raise ValueError('Unbound partial state failure accepted')
    invalid_reference = deepcopy(case)
    invalid_reference['expect'][destination][0] = 0x7f800000
    result = {'observation_complete': True, 'differences': []}
    measure_approximation(invalid_reference, measured, result)
    if result['observation_complete']:
        raise ValueError('Nonfinite finite-measurement reference accepted')

    # Known defect and exponent-boundary cases are required, not just
    # present in the current manifest. Focused unrelated cases retain scope.
    from .inventory import plan
    critical = {'extreme-exponent-qnan', 'scale-infinite-addend',
                'scale-intmax-qnan', 'scale-intmax-plus-one-snan'}
    without = [row for row in rows
               if not (row['instruction'] == 'mldexpacc.ew.x'
                       and row['kind'] in critical)]
    with patch('suite.inventory.manifests', return_value=without):
        _, missing = plan(['R4'], baseline=False,
                          selection={'instruction': 'mldexpacc.ew.x'})
        if {value.rsplit('/', 1)[-1] for value in missing} != critical:
            raise ValueError('Required exponent regression coverage was lost')
        _, missing = plan(['R4'], baseline=False,
                          selection={'instruction': 'mmul.ew', 'case': 'base'})
        if missing:
            raise ValueError('Unselected exponent obligations changed focused scope')

    # A focused selection is not enlarged by an unrelated group obligation.
    scope_table = {
        name: dict(registry()[name], required_case_kinds=['base', 'variation'])
        for name in ('mmul.ew', 'mmulneg.ew')}
    scope_rows = [
        dict(group='R4', instruction=name, kind=kind,
             id=f"R4/{entry['section']}_{name}/{kind}", ame='native')
        for name, entry in scope_table.items()
        for kind in entry['required_case_kinds']
        if (name, kind) != ('mmulneg.ew', 'base')]
    with patch('suite.inventory.registry', return_value=scope_table), \
            patch('suite.inventory.manifests', return_value=scope_rows):
        _, group_missing = plan(['R4'], baseline=False)
        selected, selected_missing = plan(
            ['R4'], baseline=False, selection={'instruction': 'mmul.ew'})
        if (group_missing != ['R4/mmulneg.ew/base']
                or len(selected) != 2 or selected_missing):
            raise ValueError('Group-wide and selected obligations were conflated')
        _, selected_missing = plan(['R4'], baseline=False,
                                   selection={'instruction': 'mmulneg.ew'})
        if selected_missing != group_missing:
            raise ValueError('Selected missing obligation was hidden')

    from .verification import actual_profile
    with TemporaryDirectory(dir=ROOT / 'tmp') as tmp:
        path = Path(tmp)
        (path / 'm5out').mkdir()
        config = {'system': {'cpu': {'type': 'BaseMinorCPU', 'isa': [{
            'type': 'RiscvISA', 'ame_backend_state': 'available',
            'riscv_profile': 'RVA20S64', 'ame_max_int_dtype': 0x40000080}]},
            'mem_ranges': ['0x0:0x8000000']}}
        (path / 'run.log').write_text('N=4 UDS=32 owner=0 MS=1\n')
        config_path = path / 'm5out/config.json'
        config_path.write_text(json.dumps(config))
        exponent_case = {'instruction': 'mldexpacc.ew.x'}
        actual_profile(path, case=exponent_case)
        # The actual Direct verifier must return a concrete initial-state error,
        # not a later missing-target error or a generic simulate failure.
        from .verification import direct_evidence
        import struct
        fixture_case = {'instruction': 'mmul.ew'}
        (path / 'case.json').write_text(json.dumps(fixture_case))
        elf = bytearray(64)
        elf[:6] = b'\x7fELF\x02\x01'
        struct.pack_into('<HH', elf, 16, 2, 243)
        struct.pack_into('<I', elf, 48, 4)
        (path / 'probe.elf').write_bytes(elf)
        (path / 'run.log').write_text(
            '--debug-flags=Exec\nN=8 UDS=32 owner=0 MS=1\n'
            'gem5 exit: semi:ADP_Stopped_ApplicationExit\n')
        observed = direct_evidence(fixture_case, path, 2)
        if (observed.get('verification_stage') != 'initial_profile'
                or observed.get('initial_profile_differences') != [
                    {'name': 'amenlen', 'expected': 4, 'actual': 8}]
                or observed.get('observation_complete') is not False):
            raise ValueError('Direct initial profile diagnostic regression')
        (path / 'run.log').write_text('N=4 UDS=32 owner=0 MS=1\n')
        config['system']['cpu']['isa'][0]['ame_max_int_dtype'] = 0x40000020
        config_path.write_text(json.dumps(config))
        try:
            actual_profile(path, case=exponent_case)
        except ValueError as exc:
            if 'AME_MAX_INT_DTYPE' not in str(exc):
                raise
        else:
            raise ValueError('Wrong fixed-exponent profile accepted')

    from .delivery import diagnostic_obligations
    case_ids = ['fixture-case-' + str(i) for i in range(10)]
    reviews = {name: 'Independent instruction contract review incomplete'
               for name in case_ids}
    provenance = ['source approval', 'source identity', 'environment approval',
                  'gem5 provenance', 'Ruyi provenance']
    diagnostics = '\n'.join(diagnostic_obligations(
        [], [], 468, reviews, provenance, []))
    if not all(name in diagnostics for name in (*case_ids, *provenance)):
        raise ValueError('Outstanding obligations omitted from diagnostic report')

    # An exact integer reference must not depend on a particular fold order.
    from .reference.matmul import evaluate
    maximum = (1 << 31) - 1
    try:
        evaluate('mmulacc.2d', [maximum, -maximum, maximum, -maximum] * 4,
                 [1] * 16, [0] * 16)
    except ValueError:
        pass
    else:
        raise ValueError('Order-dependent integer product accepted as exact')

    # Approval is a content identity, while the session still detects writes.
    from .common import dump, execution_digest, source_digest
    from .executor import audit_identity
    from .preflight import file_identity
    with TemporaryDirectory(dir=ROOT / 'tmp') as temporary:
        from pathlib import Path
        project = Path(temporary)
        path = project / 'config/toolchain-lock.json'
        config = load(ROOT / 'config/toolchain-lock.json')
        dump(path, config)
        name = str(path)
        def identity():
            return {'tools': {}, 'repos': {}, 'python': 'fixture', 'environment': {},
                    'project_root': str(project), 'helpers': {},
                    'execution_files': {name: file_identity(path)},
                    'execution_sha256': {name: execution_digest(path, root=project)}}
        before = identity()
        approval = source_digest(audit_identity(before, for_approval=True))
        config['toolchains'][config['default_toolchain']][
            'approved_environment_sha256'] = [approval]
        dump(path, config)
        after = identity()
        if (source_digest(audit_identity(after, for_approval=True)) != approval
                or audit_identity(before) == audit_identity(after)):
            raise ValueError('Approval depends on its own write or session write was hidden')
        config['specification']['commit'] = 'fixture-change'
        dump(path, config)
        if source_digest(audit_identity(identity(), for_approval=True)) == approval:
            raise ValueError('Execution configuration change did not invalidate approval')

    print('Report execution-evidence and exact assertion contract checks passed')


def check(groups=None, *, baseline=True, lock=None, selection=None, regressions=True):
    counts = check_registry()
    targets, missing = plan(groups if groups is not None else sorted(counts),
                            baseline=baseline, lock=lock, selection=selection)
    if not targets:
        raise ValueError('No implemented cases selected; inspect plan')
    if missing:
        raise ValueError('Missing required cases: ' + ', '.join(missing))
    if regressions:
        check_disassembly()
        check_report_contract()
    registered = [r for r in manifests() if r['group'] == 'controls']
    controls = {r['id'] for r in registered}
    dependencies = {name for r in targets for name in r.get('controls', [])}
    rows = [r for r in registered if (groups is None and not selection)
            or r['id'] in dependencies] + targets
    table = registry()
    from .verification import target_matrix_expected
    manual_checked = 0
    independent_ruyi = native_count = 0
    exact_special_targets = measured_special_targets = 0
    for item in rows:
        folder = ROOT / item['path']
        case = load(folder / 'case.json')
        golden = load(folder / 'golden.json')
        entry = table[item['instruction']]
        if item.get('ame') == 'native' and r4_contract(item) == 'special':
            fields = case['fields']
            targets = {f'm{fields["md"]}'} if 'md' in fields else set()
            if 'zip.ew' in case['instruction']:
                targets.update(f'm{fields[key]}' for key in ('ms1', 'ms2'))
            for key in sorted(targets):
                if case.get('approximation'):
                    measured_special_targets += 1
                elif target_matrix_expected(case, key) is None:
                    raise ValueError('Independent target Golden missing: '
                                     + item['id'] + ' ' + key)
                else:
                    exact_special_targets += 1
        if case['instruction'] != item['instruction'] or entry['section'] != item['section']:
            raise ValueError('Case identity mismatch: ' + item['id'])
        if item['group'] != 'controls' and entry['group'] != item['group']:
            raise ValueError('Case assignment mismatch: ' + item['id'])
        if item['group'] == 'controls' and item.get('controls'):
            raise ValueError('Shared controls must not depend on other controls')
        if item.get('ame') not in ('native', 'stock', 'review_required', 'not_applicable_control'):
            raise ValueError('Unknown AME route: ' + item['id'])
        if item['group'] != 'controls' and item.get('ame') == 'not_applicable_control':
            raise ValueError('Target requires AME review or compilation: ' + item['id'])
        if item.get('ame') == 'native' and r4_contract(item) not in ('accumulator', 'matrix', 'scalar', 'unary', 'destination', 'special'):
            raise ValueError('No reviewed native execution contract: ' + item['id'])
        if item.get('ame') == 'stock' and not (folder / 'input.mlir').is_file():
            r4_mlir(item, case=case)
        if not set(item.get('controls', [])) <= controls:
            raise ValueError('Unknown control dependency: ' + item['id'])
        if case.get('expect', {}) != golden:
            raise ValueError('Golden differs from guest assertions: ' + item['id'])
        if item.get('reference') in ('exact_i32_product', 'integer_elementwise',
                                     'integer_structural', 'f32_sqrt', 'f32_exact', 'f32_measurement',
                                     'standard_i32_product', 'standard_f32_product',
                                     'exact_f32_matmul'):
            expected_case, expected_golden, pairs = derived(item)
            if case != expected_case or golden != expected_golden:
                raise ValueError('Independent reference mismatch: ' + item['id'])
            for name, content in pairs.items():
                if read(folder / name) != content:
                    raise ValueError('Paired source mismatch: ' + item['id'])
            design = load(folder / 'design.json')
            if item['kind'] != 'base':
                metadata = variation_metadata(item, design)
                if any(design.get(k) != v for k, v in metadata.items()):
                    raise ValueError('Variation metadata mismatch: ' + item['id'])
                if item['kind'] == 'swap' and (
                        read(folder / 'input.txt') != read(folder.parent / 'base/input.txt')):
                    raise ValueError('AB/BA pair does not preserve input file')
        elif item.get('reference') == 'manual':
            design = load(folder / 'design.json')
            if (design.get('instruction') != item['instruction']
                    or any(k in design and design[k] != item[k] for k in ('section', 'kind'))):
                raise ValueError('Manual design identity mismatch: ' + item['id'])
            if not design.get('reference_note'):
                raise ValueError('Missing independent hand calculation: ' + item['id'])
            if design.get('profile') != 'gem5-default':
                raise ValueError('Manual design profile differs: ' + item['id'])
            if item['kind'] != 'base':
                base = load(folder.parent / 'base/case.json')
                try:
                    metadata = manual_variation_metadata(base, case)
                except ValueError:
                    # Historical multi-input and trap designs are not single-input variations.
                    if item['kind'] == 'variation' or 'variation_of' in design:
                        raise
                    if case == base:
                        raise ValueError('Manual directed case duplicates its base: ' + item['id'])
                else:
                    if (design.get('variation_of') != 'base'
                            or any(design.get(k) != v for k, v in metadata.items())):
                        raise ValueError('Manual variation differs from declared inputs: ' + item['id'])
        elif item.get('reference') == 'manual_control' and item['group'] == 'controls':
            design = load(folder / 'design.json')
            if design.get('instruction') != item['instruction'] or not design.get('reference_note'):
                raise ValueError('Control design or reference note missing: ' + item['id'])
        else:
            raise ValueError('Independent reference not implemented: ' + item['id'])
        if item.get('reference') in ('manual', 'manual_control'):
            expected = (control_reference(case) if item['group'] == 'controls'
                        else manual_reference(case))
            if expected is None and 'expect_trap' not in case:
                raise ValueError('Independent manual reference missing: ' + item['id'])
            if expected is not None:
                if expected != golden:
                    raise ValueError('Independent manual calculation differs: ' + item['id'])
                manual_checked += 1
        if case.get('approximation'):
            if item.get('reference') != 'f32_measurement':
                raise ValueError('Finite measurement must use its independent reference')
            approximation_limit(case)
        trap_observation = load(folder / 'design.json').get('trap_observation')
        if trap_observation is not None and (
                'expect_trap' not in case or trap_observation != 'cause_and_pc'):
            raise ValueError('Invalid trap observation scope: ' + item['id'])
        validate_probe(case, item['id'])
        from .verification import leaf_dataflow_case
        leaf = leaf_dataflow_case(case)
        if (leaf or r4_contract(item) == 'special' or item['kind'] in
                ('highest-m', 'unsupported-zero-type') or 'expect_trap' in case):
            from .probe import add_boundaries, build, special_probe
            assembly, _ = build(case, ROOT)
            observed = add_boundaries(assembly, case,
                                      full=not leaf and 'expect_trap' not in case, leaf=leaf)
            if not (observed.index('ztt_boundary_pre_a0:') < observed.index('ztt_target:')
                    < observed.index('ztt_boundary_post_a0:')
                    < observed.index('ztt_boundary_cleanup_ameown:')):
                raise ValueError('Direct observation boundary differs: ' + item['id'])
            if r4_contract(item) == 'special':
                observed = special_probe(case, ROOT)[0]
                if not (observed.index('ztt_boundary_pre_a0:') < observed.index('ztt_call:')
                        < observed.index('ztt_return:') < observed.index('ztt_boundary_post_a0:')):
                    raise ValueError('Native observation boundary differs: ' + item['id'])
        if item.get('ame') == 'native':
            from .backends import native_checker
            native_checker(item, folder, ROOT)
            if r4_contract(item) == 'scalar' and item['group'] == 'R4':
                design = load(folder / 'design.json')
                stype = case.get('csrs', {}).get('amestype')
                if (set(case['tiles']) != {'m0', 'm2'}
                        or case['registers'] != {'a0': design['scalar']}
                        or case['fields'] != {'md': 2, 'rs1': 10, 'ms2': 0}
                        or (stype is not None if item['instruction'] == 'mldexpacc.ew.x'
                            else stype is None or descriptor_bits(stype) !=
                            descriptor_bits(case['types']['m0']))):
                    raise ValueError('Scalar native case contract differs: ' + item['id'])
            r4_mlir(item, case=case)
            native_count += 1
            ir = ruyi_ir(item, case)
            if ir is None:
                raise ValueError('Independent Ruyi input missing: ' + item['id'])
            else:
                target = (r'\bcall\b[^\n]*@llvm\.riscv\.ztt\.'
                          + re.escape(item['instruction']) + r'(?=\.|\()')
                if len(re.findall(target, ir)) != 1:
                    raise ValueError('Independent Ruyi target call differs: ' + item['id'])
                independent_ruyi += 1
            if (item['instruction'] != 'mmulacc.2d'
                    or item.get('reference') == 'exact_f32_matmul'):
                continue
            order = ['b', 'a'] if item['kind'] == 'swap' else ['a', 'b']
            args = [sys.executable, ROOT / 'pilot/reference.py', folder / 'input.txt', *order]
            if output(args).split() != read(folder / 'expected.txt').split():
                raise ValueError('Official scalar reference differs: ' + item['id'])
            args = [sys.executable, ROOT / 'pilot/pair_case.py', folder / 'input.txt',
                    folder / 'expected.txt', *order]
            pair = json.loads(output(args))
            if (any(pair['tiles'][key] != case['tiles'][key] for key in ('m0', 'm1', 'm2'))
                    or pair['expect']['m3'] != golden['m3']):
                raise ValueError('Official direct comparator differs: ' + item['id'])
    print('Registry:', dict(sorted(counts.items())))
    print(f'Independent manual data rechecks: {manual_checked}')
    print('Special matrix target expectations:', exact_special_targets, 'exact;',
          measured_special_targets, 'finite measurements')
    print('Independent instruction reviews pending:',
          sum(entry['research']['contract_status'] != 'VERIFIED'
              for entry in table.values()))
    print(f'Independent Ruyi IR generated: {independent_ruyi}/{native_count} Native cases '
          '(static input coverage, not compiler acceptance)')
    print(f'Static check: {len(rows)} cases passed')
    return rows
