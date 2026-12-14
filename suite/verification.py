"""Verify target encoding, execution trace and output."""
import re
import shlex
import struct
from pathlib import Path

from .common import ROOT, load, read, sha
from .inventory import encoding_rows


def machine_word(case, *, root=ROOT):
    row = encoding_rows(root)[case['instruction']]
    fields = dict(field.split('@') for field in row['fields'].split())
    if fields.keys() != case['fields'].keys():
        raise ValueError('Incorrect operand fields')
    word = int(row['value'], 0)
    for name, shift in fields.items():
        value = case['fields'][name]
        if type(value) is not int or not 0 <= value < 32:
            raise ValueError('Invalid register field: ' + name)
        word |= value << int(shift)
    if word & int(row['mask'], 0) != int(row['value'], 0):
        raise ValueError('Fixed instruction bits differ')
    return word


def elf_bytes(data, pc, count, executable=False):
    if (len(data) < 64 or data[:6] != b'\x7fELF\x02\x01'
            or struct.unpack_from('<H', data, 18)[0] != 243):
        raise ValueError('Expected RV64 little-endian ELF')
    if pc < 0 or count <= 0:
        raise ValueError('Invalid ELF address or byte count')
    start = struct.unpack_from('<Q', data, 32)[0]
    stride, number = struct.unpack_from('<HH', data, 54)
    if (not number or stride < 56 or start < 64
            or start + stride * number > len(data)):
        raise ValueError('Invalid ELF program header table')
    for i in range(number):
        kind, flags, offset, address, _, size, memsize, _ = struct.unpack_from(
            '<IIQQQQQQ', data, start + i * stride)
        if kind != 1:
            continue
        if offset + size > len(data) or size > memsize:
            raise ValueError('Truncated or invalid loadable ELF segment')
        if ((not executable or flags & 1)
                and address <= pc and pc + count <= address + size):
            pos = offset + pc - address
            return bytes(data[pos:pos + count])
    raise ValueError('Address not in a file-backed ELF segment')


def elf_word(path, pc):
    return int.from_bytes(elf_bytes(path.read_bytes(), pc, 4, True), 'little')


def elf_symbols(data):
    """Read the linked ELF's own symbol table, not only the readelf text."""
    if (len(data) < 64 or data[:6] != b'\x7fELF\x02\x01'
            or struct.unpack_from('<H', data, 18)[0] != 243):
        raise ValueError('Expected RV64 little-endian ELF')
    offset = struct.unpack_from('<Q', data, 40)[0]
    stride, count = struct.unpack_from('<HH', data, 58)
    if not count:
        return {}
    if stride < 64 or offset < 64 or offset + stride * count > len(data):
        raise ValueError('Invalid ELF section header table')
    sections = [struct.unpack_from('<IIQQQQIIQQ', data, offset + i * stride)
                for i in range(count)]
    symbols = {}
    for section in sections:
        if section[1] != 2:
            continue
        if (section[6] >= count or section[9] < 24
                or section[5] % section[9]
                or section[4] + section[5] > len(data)):
            raise ValueError('Invalid ELF symbol table')
        strings = sections[section[6]]
        if strings[1] != 3 or strings[4] + strings[5] > len(data):
            raise ValueError('Invalid ELF symbol string table')
        names = data[strings[4]:strings[4] + strings[5]]
        for pos in range(section[4], section[4] + section[5], section[9]):
            name, _, _, index, value, _ = struct.unpack_from('<IBBHQQ', data, pos)
            if index and name:
                if (index < 0xff00 and index >= count) or name >= len(names):
                    raise ValueError('Invalid ELF symbol reference')
                end = names.index(0, name)
                key = names[name:end].decode('utf-8', errors='replace')
                symbols[key] = value
    return symbols


def trace_match(path, pc, name):
    if not path.is_file():
        return ''
    found, valid = '', True
    for address, mnemonic, line in trace_records(path):
        if address != pc:
            continue
        if found or mnemonic != name.lower():
            valid = False
        found = line.strip()
    return found if valid else ''


def actual_values(text):
    result = {}
    for line in text.splitlines():
        if line.startswith('ACTUAL '):
            _, name, *words = line.split()
            if name in result:
                raise ValueError('Duplicate output: ' + name)
            result[name] = [int(word, 16) for word in words]
    return result


def differences(expected, actual):
    diff = []
    for name, value in expected.items():
        width = 32 if isinstance(value, list) else 64
        numbers = value if isinstance(value, list) else [value]
        values = [int(x, 0) if isinstance(x, str) else x for x in numbers]
        # Probe arrays are serialized as 32-bit storage words (including packed
        # data); scalar outputs are RV64 words. This is the wire format, not
        # a rule for the arithmetic element width.
        if any(type(x) is not int or not -(1 << (width - 1)) <= x < (1 << width)
               for x in values):
            raise ValueError('Expected value outside probe word width: ' + name)
        want = [x & ((1 << width) - 1) for x in values]
        got = actual.get(name, [])
        if len(want) != len(got):
            diff.append({'name': name, 'expected': want, 'actual': got})
        else:
            for i, (a, b) in enumerate(zip(want, got)):
                if type(b) is not int or not 0 <= b < (1 << width):
                    diff.append({'name': name, 'index': i, 'expected': a, 'actual': b,
                                 'reason': 'actual value outside probe word width'})
                elif a != b:
                    diff.append({'name': name, 'index': i, 'expected': a, 'actual': b})
    for name in actual.keys() - expected.keys():
        diff.append({'name': name, 'reason': 'unexpected output'})
    return diff


TRACE_PC = re.compile(r':\s*(?:A\d+\s+)?T\d+\s*:\s*(0x[0-9a-f]+)\b', re.I)

# The locked profile uses one execution context. Exec records carry tick,
# CPU, thread and PC; equal ticks are legal, decreasing ticks are not.
TRACE_RECORD = re.compile(
    r'^\s*(\d+):\s*(?:(.*?)\s*:\s*)?(?:A0\s+)?T(\d+)\s*:\s*'
    r'(0x[0-9a-f]+)\b(?:\s*@[^:]*?)?\s*:\s*([a-z0-9_.]+)(?=\s|:|$)',
    re.I)


def trace_records(path):
    """Read the single-context Exec stream without mixing execution evidence."""
    context, tick = None, -1
    with path.open(encoding='utf-8', errors='replace') as stream:
        for line in stream:
            if not TRACE_PC.search(line):
                continue
            record = TRACE_RECORD.match(line)
            if not record:
                raise ValueError('Malformed execution trace record')
            current = (record[2] or '', int(record[3]))
            now = int(record[1])
            if context is not None and current != context:
                raise ValueError('Multiple execution contexts in fixed-profile trace')
            if now < tick:
                raise ValueError('Execution trace ticks out of order')
            context, tick = current, now
            yield int(record[4], 16), record[5].lower(), line


def parse_disassembly_line(line):
    """Parse common RISC-V objdump encodings, including byte-separated output."""
    match = re.match(r'^\s*([0-9a-f]+):\s+(.*)$', line, re.I)
    if not match:
        return None

    address = int(match[1], 16)
    body = match[2].strip()
    encoded = re.match(
        r'^((?:[0-9a-f]{2}\s+){1,3}[0-9a-f]{2}|[0-9a-f]{4}|[0-9a-f]{8})\s+(.*)$',
        body, re.I)
    raw = None
    if encoded:
        tokens = encoded[1].split()
        raw = (bytes.fromhex(' '.join(tokens)) if len(tokens) > 1 else
               int(tokens[0], 16).to_bytes(len(tokens[0]) // 2, 'little'))
        body = encoded[2].strip()
    else:
        literal = re.match(r'^(?:\.word|\.4byte)\s+(0x[0-9a-f]+)\b', body, re.I)
        if literal:
            value = int(literal[1], 16)
            if value > 0xffffffff:
                raise ValueError('Invalid 32-bit disassembly literal')
            raw = value.to_bytes(4, 'little')
        else:
            literal = re.match(r'^(?:\.short|\.2byte)\s+(0x[0-9a-f]+)\b',
                               body, re.I)
            if literal:
                value = int(literal[1], 16)
                if value > 0xffff:
                    raise ValueError('Invalid 16-bit disassembly literal')
                raw = value.to_bytes(2, 'little')

    parts = body.split(None, 1)
    if not parts:
        return None
    operands = parts[1].strip() if len(parts) > 1 else ''
    operand = operands.split(',', 1)[0].strip() if operands else ''
    return {'address': address, 'bytes': raw,
            'word': int.from_bytes(raw, 'little') if raw is not None else None,
            'width': len(raw) if raw is not None else None,
            'mnemonic': parts[0], 'operand': operand,
            'text': body}


def instruction_bytes(data, address, encoded=None):
    """Read the ELF instruction width before comparing disassembly bytes."""
    halfword = int.from_bytes(elf_bytes(data, address, 2, True), 'little')
    if halfword & 3 != 3:
        size = 2
    elif halfword & 0x1f == 0x1f:
        raise ValueError('Unsupported long RISC-V instruction encoding')
    else:
        size = 4
    actual = elf_bytes(data, address, size, True)
    if encoded is not None:
        if len(encoded) != size:
            raise ValueError('Disassembly instruction width differs from ELF')
        if encoded != actual:
            raise ValueError('Disassembly bytes differ from ELF')
    return actual


def instruction_mnemonic(parsed, raw):
    """Normalize supported compressed aliases; establish returns from ELF."""
    if raw in (b'\x82\x80', b'\x67\x80\x00\x00'):
        return 'ret'
    name = parsed['mnemonic']
    if name == 'ret':
        raise ValueError('Disassembly return differs from ELF')
    return {'c.addi': 'addi', 'c.mv': 'mv', 'c.nop': 'nop',
            'c.addi16sp': 'addi', 'c.addi4spn': 'addi',
            'c.beqz': 'beqz', 'c.bnez': 'bnez'}.get(name, name)


def trace_instruction_names(raw, ame_name=None):
    """Accepted Exec spellings for a linked instruction (including real aliases).

    The Exec format does not print a dynamic machine word. The linked bytes
    and the decoded/printed mnemonic are independent checks, not proof of a
    captured dynamic encoding. Unsupported spellings cannot establish a write.
    """
    if ame_name is not None:
        return {'ztt_' + ame_name.replace('.', '_')}
    word = int.from_bytes(raw, 'little')
    if len(raw) == 2:
        q, f = word & 3, word >> 13
        rd, rs2 = (word >> 7) & 31, (word >> 2) & 31
        name = {
            (0, 0): 'addi4spn', (0, 1): 'fld', (0, 2): 'lw',
            (0, 3): 'ld', (0, 5): 'fsd', (0, 6): 'sw', (0, 7): 'sd',
            (1, 0): 'addi', (1, 1): 'addiw', (1, 2): 'li',
            (1, 3): 'addi16sp' if rd == 2 else 'lui',
            (1, 5): 'j', (1, 6): 'beqz', (1, 7): 'bnez',
            (2, 0): 'slli', (2, 1): 'fldsp', (2, 2): 'lwsp',
            (2, 3): 'ldsp', (2, 5): 'fsdsp', (2, 6): 'swsp', (2, 7): 'sdsp',
        }.get((q, f))
        if (q, f) == (1, 4):
            kind = (word >> 10) & 3
            if kind != 3:
                name = ('srli', 'srai', 'andi')[kind]
            elif not word & 0x1000:
                name = ('sub', 'xor', 'or', 'and')[(word >> 5) & 3]
            else:
                name = {0: 'subw', 1: 'addw'}.get((word >> 5) & 3)
        if (q, f) == (2, 4):
            name = ('add' if word & 0x1000 else 'mv') if rs2 else (
                'ebreak' if not rd and word & 0x1000 else
                'jalr' if word & 0x1000 else 'jr' if rd else None)
        if name is None:
            return set()
        names = {name, 'c.' + name, 'c_' + name}
        # GNU/LLVM commonly omit the compressed spelling or the stack suffix.
        aliases = {'addi4spn': 'addi', 'addi16sp': 'addi', 'li': 'addi', 'mv': 'add',
                   'lwsp': 'lw', 'ldsp': 'ld', 'swsp': 'sw', 'sdsp': 'sd',
                   'fldsp': 'fld', 'fsdsp': 'fsd', 'jr': 'jalr',
                   'j': 'jal', 'beqz': 'beq', 'bnez': 'bne'}
        if name in aliases:
            names.add(aliases[name])
        if word == 1:
            names.update(('nop', 'c.nop', 'c_nop'))
        if word == 0x8082:
            names.add('ret')
        return names
    opcode, rd, f, rs1, rs2, funct7 = (word & 0x7f, (word >> 7) & 31,
        (word >> 12) & 7, (word >> 15) & 31, (word >> 20) & 31, word >> 25)
    name = None
    if opcode in (0x17, 0x37, 0x6f):
        name = {0x17: 'auipc', 0x37: 'lui', 0x6f: 'jal'}[opcode]
    elif opcode == 0x67 and f == 0:
        name = 'jalr'
    elif opcode == 0x03:
        name = {0: 'lb', 1: 'lh', 2: 'lw', 3: 'ld', 4: 'lbu',
                5: 'lhu', 6: 'lwu'}.get(f)
    elif opcode == 0x13:
        name = {0: 'addi', 2: 'slti', 3: 'sltiu', 4: 'xori',
                6: 'ori', 7: 'andi'}.get(f)
        if f == 1 and word >> 26 == 0:
            name = 'slli'
        elif f == 5:
            name = {0: 'srli', 0x10: 'srai'}.get(word >> 26)
    elif opcode == 0x1b:
        name = {0: 'addiw'}.get(f)
        if f == 1 and funct7 == 0:
            name = 'slliw'
        elif f == 5:
            name = {0: 'srliw', 0x20: 'sraiw'}.get(funct7)
    elif opcode in (0x33, 0x3b):
        if funct7 == 0:
            name = ('add', 'sll', 'slt', 'sltu', 'xor', 'srl', 'or', 'and')[f]
        elif funct7 == 0x20:
            name = {0: 'sub', 5: 'sra'}.get(f)
        elif funct7 == 1:
            name = ('mul', 'mulh', 'mulhsu', 'mulhu', 'div', 'divu', 'rem', 'remu')[f]
        if opcode == 0x3b and name is not None:
            name = name + 'w' if name in ('add', 'sub', 'sll', 'srl', 'sra',
                                           'mul', 'div', 'divu', 'rem', 'remu') else None
    elif opcode == 0x73:
        name = {1: 'csrrw', 2: 'csrrs', 3: 'csrrc', 5: 'csrrwi',
                6: 'csrrsi', 7: 'csrrci'}.get(f)
    elif opcode == 0x23:
        name = {0: 'sb', 1: 'sh', 2: 'sw', 3: 'sd'}.get(f)
    elif opcode == 0x63:
        name = {0: 'beq', 1: 'bne', 4: 'blt', 5: 'bge',
                6: 'bltu', 7: 'bgeu'}.get(f)
    if name is None:
        # Other instructions are not certified by a partial decoder. The
        # caller may use their printed name to detect context conflicts, but
        # they cannot establish a supported GPR write.
        return set()
    names = {name}
    immediate = word >> 20
    if name == 'addi':
        if not rs1:
            names.add('li')
        if not immediate:
            names.add('mv')
        if not rd and not rs1 and not immediate:
            names.add('nop')
    if name == 'addiw' and not immediate:
        names.add('sext.w')
    if name == 'xori' and immediate == 0xfff:
        names.add('not')
    if name in ('sub', 'subw') and not rs1:
        names.add('neg' if name == 'sub' else 'negw')
    if name == 'jal' and not rd:
        names.add('j')
    if name == 'jalr' and not rd and not immediate:
        names.add('jr')
        if rs1 == 1:
            names.add('ret')
    if name in ('csrrs', 'csrrc') and not rs1:
        names.add('csrr')
    csr = word >> 20
    if name == 'csrrs' and not rs1:
        names.update({1: {'frflags'}, 2: {'frrm'}, 3: {'frcsr'}}.get(csr, set()))
    if name == 'csrrw':
        names.update({1: {'fsflags'}, 2: {'fsrm'}, 3: {'fscsr'}}.get(csr, set()))
    if name.startswith('csr') and not rd:
        names.update({'csrrw': {'csrw'}, 'csrrs': {'csrs'},
                      'csrrc': {'csrc'}, 'csrrwi': {'csrwi', 'cswi'},
                      'csrrsi': {'csrsi'}, 'csrrci': {'csrci'}}[name])
    if name in ('beq', 'bne', 'blt', 'bge') and not rs2:
        names.add({'beq': 'beqz', 'bne': 'bnez', 'blt': 'bltz', 'bge': 'bgez'}[name])
    if name in ('blt', 'bge') and not rs1:
        names.add('bgtz' if name == 'blt' else 'blez')
    return names




def primary_register_lifecycle(instruction):
    """Memory references require a separate request/response lifecycle."""
    return not instruction.startswith(('mls.', 'mss.'))


def memory_trace_equal(first, second):
    """Compare full traces, mapping only the LSQ StoreBuffer object lifetime."""
    from itertools import zip_longest

    push = re.compile(r'^(\s*\d+: .*\.lsq\.storeBuffer: Pushing store: )'
                      r'(0x[0-9a-f]+)( into store buffer\s*)$')
    delete = re.compile(r'^(\s*\d+: .*\.lsq\.storeBuffer: Deleting request: )'
                        r'(0x[0-9a-f]+) (0x[0-9a-f]+)( .+ from StoreBuffer\s*)$')

    def canonical(path):
        active = {}
        serial = 0
        with path.open(encoding='utf-8', errors='replace') as stream:
            for line in stream:
                if match := push.fullmatch(line):
                    address = match[2]
                    serial += 1
                    active[address] = serial
                    yield match[1] + str(serial) + match[3]
                elif match := delete.fullmatch(line):
                    if match[2] != match[3] or match[2] not in active:
                        raise ValueError('StoreBuffer request lifetime differs')
                    number = str(active.pop(match[2]))
                    yield match[1] + number + ' ' + number + match[4]
                else:
                    yield line

    return all(a == b for a, b in zip_longest(canonical(first), canonical(second)))


def memory_send_outcomes(trace, dynamic, pc, name):
    """Replay target timing-port decisions, completion and request-state changes."""
    identity = re.escape(f'{dynamic} pc: {hex(pc)} ({name})')
    sending = re.compile(r'^(\s*\d+: .*\.lsq:) Trying to send request: '
                         + identity + r' addr: (0x[0-9a-f]+)\s*$')
    blocked = re.compile(r'^\s*\d+: .*\.lsq: Can.t send request: '
                         + identity + r' yet, no space in memory\s*$')
    patterns = {
        'initiate': re.compile(r'Initiating memRef inst: ' + identity + r'\s*$'),
        'push': re.compile(r'\.lsq: Pushing request \((load|store/atomic)\) '
                           r'addr: (0x[0-9a-f]+) size: (\d+) flags: (0x[0-9a-f]+)'),
        'before-complete': re.compile(r'Memory response inst: ' + identity
                                      + r' addr: (0x[0-9a-f]+) size: (\d+)\s*$'),
        'commit-accounting-entry': re.compile(r'Completed inst: ' + identity + r'\s*$'),
        'response': re.compile(r'Received response packet inst: ' + identity
                               + r' addr: (0x[0-9a-f]+) cmd: (\w+)\s*$'),
        'state': re.compile(r'Setting state from (\w+) to (\w+) for request: '
                            + identity + r'\s*$'),
    }
    timeline, states, outcomes = [], [], []
    pending = None
    awaiting_push = False
    current_state = 'NotIssued'
    with trace.open(encoding='utf-8', errors='replace') as stream:
        for line in stream:
            if pending is not None:
                prefix, address = pending
                if line.startswith(prefix + ' Sent data memory request'):
                    outcome = 'accepted'
                elif line.startswith(prefix + ' Sending data memory request - needs retry'):
                    outcome = 'retry'
                else:
                    raise ValueError('Target send decision not established')
                outcomes.append((address, outcome))
                timeline.append(('send-attempt', address, outcome))
                pending = None
            elif match := sending.fullmatch(line):
                pending = match[1], int(match[2], 16)
            elif blocked.fullmatch(line):
                outcomes.append((None, 'no-space'))
                timeline.append(('send-attempt', None, 'no-space'))
            elif patterns['initiate'].search(line):
                awaiting_push = True
            elif awaiting_push and (match := patterns['push'].search(line)):
                direction, address, size, flags = match.groups()
                timeline.append(('push-request', direction == 'load',
                                 int(address, 16), int(size), int(flags, 16)))
                awaiting_push = False
            elif match := patterns['before-complete'].search(line):
                timeline.append(('before-complete', int(match[1], 16), int(match[2])))
            elif patterns['commit-accounting-entry'].search(line):
                timeline.append(('commit-accounting-entry',))
            elif match := patterns['response'].search(line):
                timeline.append(('response', int(match[1], 16), match[2],
                                 current_state))
            elif match := patterns['state'].search(line):
                states.append(match.groups())
                current_state = match[2]
    if pending is not None or awaiting_push:
        raise ValueError('Target send or enqueue decision missing')
    return outcomes, timeline, states


def memory_case_bytes(case, before, operands):
    """Independent byte footprint of the registered 4x4 i32 memory cases."""
    from .reference.datatype import descriptor_bits

    name = case['instruction']
    load_op = name.startswith('mls.')
    layout = name.split('.')[1]
    if layout not in ('rm', 'cm', '1r', 'st', 'tst'):
        raise ValueError('Memory layout has no registered byte contract')
    logical = case['fields']
    role = 'md' if load_op else 'ms1'
    tile = f'm{logical[role]}'
    slot = f'm{operands[role]}'
    if descriptor_bits(case['types'][tile]) != 0x40000020:
        raise ValueError('Memory transaction contract requires registered i32 geometry')
    pointer = case['registers'][f'a{logical["rs1"] - 10}']
    buffer = case['buffers'][pointer['buffer']]
    raw = struct.pack('<' + 'I' * len(buffer), *(v & 0xffffffff for v in buffer))
    base = before['integer'][operands['rs1']]
    offset = 4 * pointer.get('word', 0)
    stride = 16
    if layout in ('st', 'tst'):
        stride = case['registers'][f'a{logical["rs2"] - 10}']
        if before['integer'][operands['rs2']] != stride & ((1 << 64) - 1):
            raise ValueError('Raw memory stride differs from case')
    words = case['tiles'][tile]
    expected = {}
    loaded = list(words)
    for segment in range(4):
        for element in range(4):
            index = (4 * element + segment if layout in ('cm', 'tst')
                     else 4 * segment + element)
            start = (offset + segment * stride + 4 * element) & ((1 << 64) - 1)
            if start + 4 > len(raw):
                raise ValueError('Expected memory access exceeds case buffer')
            address = (base + start - offset) & ((1 << 64) - 1)
            value = raw[start:start + 4] if load_op else struct.pack(
                '<I', words[index] & 0xffffffff)
            if load_op:
                loaded[index] = int.from_bytes(value, 'little')
            for i, byte in enumerate(value):
                expected[address + i] = byte
    # Check the byte model against the existing independently frozen oracle.
    if load_op:
        if loaded != [v & 0xffffffff for v in case['expect'][tile]]:
            raise ValueError('Independent load byte model differs from Golden')
    else:
        final = bytearray(raw)
        for address, value in expected.items():
            index = (address - base + offset) & ((1 << 64) - 1)
            final[index] = value
        wanted = case['expect'][pointer['buffer']]
        if bytes(final) != struct.pack('<' + 'I' * len(wanted),
                                      *(v & 0xffffffff for v in wanted)):
            raise ValueError('Independent store byte model differs from Golden')
    return expected, slot


def memory_transaction_evidence(obs, trace, case, result, target, before, dynamic):
    """Replay actual accepted fragments and responses against the byte contract."""
    events = load(obs / 'events.json')
    if [event['order'] for event in events] != list(range(len(events))):
        raise ValueError('Memory event order differs')
    errors = [event for event in events if event['kind'].endswith('-error')]
    if errors:
        raise ValueError('Memory field capture failed: ' + str(errors[0]))
    pushes = [e for e in events if e['kind'] == 'push-request']
    if any(type(e.get('enqueued')) is not bool for e in pushes):
        raise ValueError('LSQ enqueue decision not captured')
    logical = [e for e in pushes if e['enqueued']]
    # Locked MinorCPU LSQ::pushRequest creates one request per inLSQ
    # dynamic instruction. Repeated calls while inLSQ do not enqueue again.
    if len(logical) != 1:
        raise ValueError(f'Expected one enqueued LSQ request, observed {len(logical)}')
    request = logical[0]
    load_op = case['instruction'].startswith('mls.')
    if request['is_load'] != load_op or any(
            request['target'][key] != target[key] for key in
            ('address', 'pc', 'micro_pc', 'threadId', 'streamSeqNum',
             'predictionSeqNum', 'lineSeqNum', 'fetchSeqNum', 'execSeqNum')):
        raise ValueError('Logical memory request identity differs')
    flag_match = re.fullmatch(r'\{_flags = (0x[0-9a-fA-F]+|\d+)\}',
                              request.get('flags', ''))
    if not flag_match:
        raise ValueError('Logical LSQ request flags not captured')
    flags = int(flag_match[1], 0)
    expected, slot = memory_case_bytes(case, before, result['operands'])

    def enabled(row, address_key, data_key=None):
        size, mask = row['size'], row['byte_enable']
        if (type(size) is not int or size <= 0 or len(mask) != size
                or any(type(value) is not bool for value in mask)):
            raise ValueError('Memory request size/byte-enable differs')
        payload = bytes.fromhex(row[data_key]) if data_key else None
        if payload is not None and len(payload) != size:
            raise ValueError('Memory payload length differs')
        return {row[address_key] + i: payload[i] if payload is not None else None
                for i, bit in enumerate(mask) if bit}

    actual = enabled(request, 'addr', None if load_op else 'store_data_hex')
    differences = []

    def compare(name, want, got):
        if want != got:
            differences.append({'name': name, 'expected': want, 'actual': got})

    # Compare independent addresses/data, not only the guest's final output.
    compare('memory.enabled_addresses', sorted(expected), sorted(actual))
    if not load_op:
        compare('memory.store_data', [list(item) for item in sorted(expected.items())],
                [list(item) for item in sorted(actual.items())])
    name = 'ztt_' + case['instruction'].replace('.', '_')
    outcomes, trace_timeline, trace_states = memory_send_outcomes(
        trace, dynamic, target['pc'], name)
    sends = [e for e in events if e['kind'] == 'send-attempt']
    responses = [e for e in events if e['kind'] == 'response']
    recorded = load(obs / 'responses.json')
    if recorded != [{k: v for k, v in e.items() if k not in ('order', 'kind')}
                    for e in responses]:
        raise ValueError('Memory response records differ from event sequence')
    if len(sends) != len(outcomes):
        raise ValueError('Memory send attempts differ from timing-port decisions')
    accepted = {}
    retries = {}
    covered = {}
    returned = {}
    owners = set()
    command = 'Read' if load_op else 'Write'
    identity_fields = ('request_address', 'parent_request', 'packet', 'packet_id',
                       'request', 'addr', 'vaddr', 'paddr', 'size', 'request_size',
                       'byte_enable')
    for send, (address, outcome) in zip(sends, outcomes):
        if outcome == 'no-space':
            continue
        if send['vaddr'] != address:
            raise ValueError('Actual send address differs from trace')
        if (send['cmd'].rsplit('::', 1)[-1] != command + 'Req'
                or send['addr'] != send['paddr']
                or send['request_size'] != send['size']):
            raise ValueError('Packet direction or size differs')
        if send['order'] <= request['order']:
            raise ValueError('Send preceded logical enqueue')
        owners.add((send['request_address'], send['parent_request']))
        key = (send['request_address'], send['fragment_index'])
        signature = tuple(str(send[field]) for field in identity_fields)
        if type(send.get('split')) is not bool:
            raise ValueError('LSQ request dynamic type not captured')
        signature += (send.get('data_hex'), send['split'])
        if key in accepted:
            raise ValueError('Repeated accepted memory fragment')
        if key in retries and retries[key] != signature:
            raise ValueError('Retried memory fragment identity or data changed')
        if outcome == 'retry':
            retries[key] = signature
            continue
        retries.pop(key, None)
        accepted[key] = send
        part = enabled(send, 'vaddr', None if load_op else 'data_hex')
        if covered.keys() & part.keys():
            raise ValueError('Accepted fragments overlap in enabled bytes')
        covered.update(part)
    if not accepted or retries or len(owners) != 1:
        raise ValueError('Accepted memory fragments or retry lifecycle incomplete')
    if covered != actual:
        raise ValueError('Accepted fragments do not reproduce the logical request')
    by_packet = {tuple(str(send[field]) for field in identity_fields): send
                 for send in accepted.values()}
    if len(by_packet) != len(accepted):
        raise ValueError('Accepted memory packet identities are not unique')
    # Locked LSQRequest::State enumerators; validate names against raw values.
    states = ('NotIssued', 'InTranslation', 'Translated', 'Failed',
              'RequestIssuing', 'StoreToStoreBuffer', 'RequestNeedsRetry',
              'StoreInStoreBuffer', 'StoreBufferIssuing', 'StoreBufferNeedsRetry',
              'Complete')
    for index, response in enumerate(responses):
        entry = load(obs / f'response-entry-{index}.json')
        if entry != {k: v for k, v in response.items()
                     if k not in ('order', 'kind', 'state_after', 'state_after_value')}:
            raise ValueError('Response entry differs from returned response')
        for phase in ('before', 'after'):
            value = response['state_' + phase + '_value']
            label = response['state_' + phase].rsplit('::', 1)[-1]
            if type(value) is not int or not 0 <= value < len(states) or states[value] != label:
                raise ValueError('Response state name/value differs: ' + phase)
        if response['state_before'].rsplit('::', 1)[-1] not in (
                'RequestIssuing', 'RequestNeedsRetry',
                'StoreBufferIssuing', 'StoreBufferNeedsRetry'):
            raise ValueError('Response arrived outside an issuing state')
        key = tuple(str(response[field]) for field in identity_fields)
        if key not in by_packet or response['cmd'].rsplit('::', 1)[-1] != command + 'Resp':
            raise ValueError('Unmatched or duplicate memory response')
        send = by_packet.pop(key)
        if response['order'] <= send['order']:
            raise ValueError('Memory response precedes acceptance')
        if load_op:
            returned.update(enabled(response, 'vaddr', 'data_hex'))
        if (response['state_after'].rsplit('::', 1)[-1] == 'Complete') != (not by_packet):
            raise ValueError('Request completion differs from acknowledged fragments')
        if by_packet and response['state_after'] != response['state_before']:
            raise ValueError('Partial response changed the issuing state')
    if by_packet:
        raise ValueError('Accepted memory fragments lack responses')
    completed = load(obs / 'completion-packet.json')
    binding = load(obs / 'completion-binding.json')
    packet_fields = ('packet', 'packet_id', 'request', 'cmd', 'addr', 'size',
                     'request_size', 'vaddr', 'paddr', 'byte_enable', 'data_hex')
    if (any(completed[field] != binding[field] for field in packet_fields)
            or (binding['request_address'], binding['parent_request']) not in owners
            or completed['request'] != binding['parent_request']
            or not int(completed['packet'], 16)
            or not int(completed['request'], 16)
            or type(completed['packet_id']) is not int
            or completed['vaddr'] != request['addr']
            or completed['size'] != request['size']
            or completed['request_size'] != request['size']
            or completed['addr'] != completed['paddr']
            or completed['byte_enable'] != request['byte_enable']
            or completed['cmd'].rsplit('::', 1)[-1] != command + (
                'Resp' if load_op else 'Req')):
        raise ValueError('Completion packet identity or logical request differs')
    first = min(accepted.values(), key=lambda row: row['fragment_index'])
    if completed['paddr'] != first['paddr']:
        raise ValueError('Aggregate completion physical address differs from first fragment')
    if (type(binding.get('split')) is not bool
            or any(send['split'] != binding['split'] for send in accepted.values())):
        raise ValueError('Completion LSQ request type differs')
    if not binding['split']:
        if len(accepted) != 1:
            raise ValueError('SingleDataRequest has multiple accepted fragments')
        for field in ('packet', 'packet_id', 'request'):
            if completed[field] != first[field]:
                raise ValueError('Single request completion identity differs: ' + field)
    # Match the ordered host events to the independent trace, including the
    # enqueue flags and the completion address/size. Store responses may
    # follow instruction accounting; the actual trace determines their order.
    timeline = []
    send_index = 0
    for event in events:
        kind = event['kind']
        if kind == 'push-request' and event['enqueued']:
            timeline.append((kind, event['is_load'], event['addr'], event['size'], flags))
        elif kind == 'send-attempt':
            address, outcome = outcomes[send_index]
            timeline.append((kind, address, outcome))
            send_index += 1
        elif kind == 'response':
            timeline.append((kind, event['addr'], event['cmd'].rsplit('::', 1)[-1],
                             event['state_before'].rsplit('::', 1)[-1]))
        elif kind == 'before-complete':
            timeline.append((kind, completed['addr'], completed['size']))
        elif kind == 'commit-accounting-entry':
            timeline.append((kind,))
    if timeline != trace_timeline:
        raise ValueError('LSQ enqueue/send/response/completion timeline differs from trace')
    if (not trace_states or trace_states[-1][1] != 'Complete'
            or sum(new == 'Complete' for _, new in trace_states) != 1):
        raise ValueError('Final LSQ completion not established in timing trace')
    if load_op:
        if enabled(completed, 'vaddr', 'data_hex') != returned:
            raise ValueError('Completion load data differs from response fragments')
        compare('memory.load_data', [list(item) for item in sorted(expected.items())],
                [list(item) for item in sorted(returned.items())])
    order = {kind: [e['order'] for e in events if e['kind'] == kind]
             for kind in ('after-initiate', 'before-complete', 'after-complete',
                          'commit-accounting-entry')}
    if (any(len(items) != 1 for items in order.values())
            or [items[0] for items in order.values()] !=
            sorted(items[0] for items in order.values())):
        raise ValueError('Memory completion/accounting phase order differs')
    if request['order'] >= order['after-initiate'][0]:
        raise ValueError('Enqueue did not occur inside initiateAcc')
    if load_op and any(e['order'] >= order['before-complete'][0] for e in responses):
        raise ValueError('Load completion preceded its memory response')
    return {'status': 'FAILED' if differences else 'VERIFIED',
            'differences': differences, 'target_slot': slot,
            'logical_requests': len(logical), 'accepted_fragments': len(accepted),
            'request_flags': flags, 'split': binding['split'],
            'send_attempts': len(sends), 'responses': len(responses)}



def primary_lifecycle_events(path, pc, name, dynamic, *, memory, normal):
    """Separate executed targets from MinorCPU's discarded dynamic instances."""
    event = re.compile(
        r'^\s*(\d+):\s*(.*?)\.execute:\s*'
        r'(Discarding|Committing|Completed) inst: (\S+) pc: '
        r'(0x[0-9a-f]+) \(([^)]+)\)(.*)$', re.I)
    identity = re.compile(r'(\d+)/(\d+)\.(\d+)/(\d+)/(\d+)\.(\d+)')
    instances, execs = {}, []
    with path.open(encoding='utf-8', errors='strict') as stream:
        for number, line in enumerate(stream, 1):
            match = event.match(line.rstrip('\n'))
            if match and int(match[5], 16) == pc:
                tick, cpu, kind, ident, _, mnemonic, suffix = match.groups()
                if not identity.fullmatch(ident) or mnemonic.lower() != name:
                    raise ValueError(f'Target lifecycle identity at line {number}: {line.strip()}')
                rows = instances.setdefault((cpu, ident), [])
                if kind == 'Discarding':
                    # The locked stream-discard path prints the expected stream.
                    discarded = re.fullmatch(
                        r' as its stream state was unexpected, expected: (\d+)', suffix)
                    if not discarded or int(discarded[1]) == int(identity.fullmatch(ident)[2]):
                        raise ValueError(f'Unexplained target discard at line {number}')
                elif suffix:
                    raise ValueError(f'Malformed target lifecycle event at line {number}')
                if rows and int(tick) < rows[-1]['tick']:
                    raise ValueError(f'Target lifecycle tick order at line {number}')
                rows.append({'event': kind, 'tick': int(tick), 'line': number})
            elif (re.search(r'\b(?:Discarding|Committing|Completed) inst:', line)
                  and re.search(r'\bpc: ' + re.escape(hex(pc)) + r'\b', line, re.I)):
                raise ValueError(f'Malformed target lifecycle record at line {number}')
            elif TRACE_PC.search(line):
                match = TRACE_RECORD.match(line)
                if not match:
                    raise ValueError(f'Malformed Exec record at line {number}')
                if int(match[4], 16) == pc:
                    execs.append((int(match[1]), match[2] or '',
                                  int(match[3]), match[5].lower(), number))
    wanted = [(cpu, ident) for cpu, ident in instances if ident == dynamic]
    if len(wanted) != 1:
        raise ValueError('Target observer dynamic identity absent or ambiguous: ' + dynamic)
    active = wanted[0]
    for key, rows in instances.items():
        kinds = [row['event'] for row in rows]
        if key == active:
            accepted = ([['Completed'], ['Committing', 'Completed']] if memory else
                        [['Committing', 'Completed']] if normal else
                        [['Committing'], ['Committing', 'Completed']])
        else:
            accepted = [['Discarding'], ['Discarding', 'Completed']]
            if key[0] != active[0] or identity.fullmatch(key[1])[1] != identity.fullmatch(dynamic)[1]:
                raise ValueError(f'Target execution context differs: {key}')
        if kinds not in accepted:
            raise ValueError(f'Target lifecycle {key[1]}: {kinds}; lines '
                             + ', '.join(str(row['line']) for row in rows))
    rows = instances[active]
    if len(execs) > 1 or (normal and len(execs) != 1):
        raise ValueError(f'Target Exec count {len(execs)}, expected one for {dynamic}')
    if execs:
        tick, cpu, thread, mnemonic, number = execs[0]
        if (cpu != active[0] or thread != int(identity.fullmatch(dynamic)[1])
                or mnemonic != name
                or not rows[0]['tick'] <= tick <= rows[-1]['tick']):
            raise ValueError(f'Target Exec and lifecycle differ at line {number}: {dynamic}')
    return {'dynamic_id': dynamic, 'cpu': active[0], 'executed': len(execs),
            'events': rows,
            'discarded': [{'dynamic_id': ident, 'events': events}
                          for (cpu, ident), events in instances.items()
                          if (cpu, ident) != active]}


def primary_raw_evidence(path, case, result, *, root=ROOT):
    """Bind raw register or memory boundaries to the original Primary execution.

    The locked MinorCPU geometry is verified at collection and checked again
    here. Unknown lifecycle or operand contracts are not promoted to PASS.
    """
    from .backends import verify_bound_stage
    from .reference.datatype import descriptor_bits

    obs = path.parent / 'primary-observation'
    state = {'scope': 'primary_probe', 'observation_scope': 'primary_probe',
             'primary_physical_state_verified': False,
             'target_state_preservation': 'NOT_OBSERVED'}
    checkpoint = 'target_binding'
    try:
        elf = path / 'program.elf'
        pc = int(result['pc'], 16)
        word = elf_word(elf, pc)
        instruction = case['instruction']
        checkpoint = 'observer_request'
        request = load(obs / 'request.json')
        command = shlex.split(read(obs / 'gdb.log').splitlines()[0][2:])
        inferior_args = command[command.index('--args') + 2:]
        if request != {'instruction': instruction, 'pc': pc, 'word': word,
                       'elf_sha256': sha(elf),
                       'observer_sha256': sha(root / 'suite/primary_observer.py'),
                       'inferior_args': inferior_args}:
            raise ValueError('Primary observation request identity differs')
        memory = not primary_register_lifecycle(instruction)
        checkpoint = 'observer_capture'
        if (obs / 'error.txt').is_file():
            raise ValueError('Host observation: ' + read(obs / 'error.txt').strip())
        checkpoint = 'guest_output_capture'
        if not (obs / 'inferior.log').is_file():
            raise ValueError('Missing primary-observation/inferior.log')
        checkpoint = 'observer_capture'
        observer_exit = verify_bound_stage(
            obs / 'gdb.log', [elf, obs / 'request.json'],
            [obs / 'result.json', obs / 'inferior.log'], retain_partial=True)
        collected = load(obs / 'result.json')
        if observer_exit:
            state['captured_artifacts'] = collected.get('artifacts', {})
            raise ValueError(f'Host observation exit {observer_exit}: '
                             + collected.get('error', 'see gdb.log'))
        status = collected.get('status')
        if (status not in ('RAW_BOUNDARIES_OBSERVED',
                           'RAW_ABNORMAL_LIFECYCLE_OBSERVED',
                           'RAW_MEMORY_BOUNDARIES_OBSERVED')
                or collected.get('exit_codes') != [result['stage']['simulate']]):
            raise ValueError('Observed simulator exit or lifecycle differs from Primary')
        normal = status in ('RAW_BOUNDARIES_OBSERVED', 'RAW_MEMORY_BOUNDARIES_OBSERVED')
        if memory != (status == 'RAW_MEMORY_BOUNDARIES_OBSERVED'):
            raise ValueError('Observer lifecycle does not match target instruction')
        checkpoint = 'observer_artifact_binding'
        artifacts = {
            file.name: sha(file) for file in obs.iterdir()
            if file.is_file() and file.suffix in ('.json', '.bin')
            and file.name not in ('request.json', 'result.json', 'gdb.artifacts.json')
        }
        if collected.get('artifacts') != artifacts:
            raise ValueError('Raw observation artifact manifest differs')
        checkpoint = 'trace_replay'
        baseline_trace, observed_trace = path / 'm5out/exec.log', obs / 'm5out/exec.log'
        trace_equal = (memory_trace_equal(baseline_trace, observed_trace) if memory
                       else sha(baseline_trace) == sha(observed_trace))
        if (not trace_equal
                or load(path / 'm5out/config.json') != load(obs / 'm5out/config.json')):
            raise ValueError('Observed simulator trace or configuration differs')
        checkpoint = 'guest_output_comparison'
        primary_log, observed_log = read(path / 'run.log'), read(obs / 'inferior.log')
        prefixes = ('ACTUAL ', 'OUTPUT_C ', 'NATIVE_', 'N=', 'PASS ', 'FAIL ',
                    'BLOCKED ', 'trap ', 'TRAP ')
        output = lambda log: [line for line in log.splitlines()
                              if line.startswith(prefixes)]
        expected_output, actual_output = output(primary_log), output(observed_log)
        if expected_output != actual_output:
            index = next((i for i, (a, b) in enumerate(zip(expected_output, actual_output))
                          if a != b), min(len(expected_output), len(actual_output)))
            state['guest_output_difference'] = {
                'index': index, 'expected_count': len(expected_output),
                'actual_count': len(actual_output),
                'expected': expected_output[index:index + 1],
                'actual': actual_output[index:index + 1],
            }
            raise ValueError(f'Guest assertion differs at index {index}')
        checkpoint = 'dynamic_identity_replay'
        target = load(obs / 'target.json')
        if (target['pc'] != pc or int(target['word'], 0) != word
                or target['micro_pc'] != 0 or target['threadId'] != 0):
            raise ValueError('Observed target identity differs')
        keys = ('address', 'pc', 'micro_pc', 'threadId', 'streamSeqNum',
                'predictionSeqNum', 'lineSeqNum', 'fetchSeqNum', 'execSeqNum')
        identities = (('accounting-id',) if memory else
                      ('after-return-id', 'accounting-id') if normal else
                      ('after-return-id',))
        for name in identities:
            identity = load(obs / (name + '.json'))
            if any(identity[k] != target[k] for k in keys):
                raise ValueError('Observed dynamic target identity differs: ' + name)
        if memory:
            faults = [load(obs / (name + '-return.json'))
                      for name in ('initiate', 'complete')]
            if any('shared_ptr' not in f['type'] or type(f['fault_pointer']) is not int
                   or f['fault_pointer'] != 0 for f in faults):
                raise ValueError('Memory typed Fault return differs')
            if (collected.get('completed') is not True or collected.get('accounted') is not True
                    or collected.get('missing_records')):
                raise ValueError('Memory completion or accounting missing')
            state.update(lifecycle_status=status, memory_faults=faults)
        else:
            fault = load(obs / 'execute-return.json')
            commit = load(obs / 'commit-return.json')
            if ('shared_ptr' not in fault['type']
                    or type(fault['fault_pointer']) is not int
                    or fault['fault_pointer'] < 0
                    or set(commit) != {'completed', 'committed'}
                    or any(type(value) is not bool for value in commit.values())
                    or normal != (fault['fault_pointer'] == 0 and all(commit.values()))):
                raise ValueError('Typed lifecycle returns differ from collected status')
            state.update(lifecycle_status=status, execute_return=fault,
                         commit_return=commit)
        dynamic = ('{threadId}/{streamSeqNum}.{predictionSeqNum}/'
                   '{lineSeqNum}/{fetchSeqNum}.{execSeqNum}').format(**target)
        name = 'ztt_' + instruction.replace('.', '_')
        lifecycle = primary_lifecycle_events(
            baseline_trace, pc, name, dynamic, memory=memory, normal=normal)
        state['target_lifecycle'] = lifecycle
        trace = trace_match(path / 'm5out/exec.log', pc, name)
        if normal and (not trace or trace != result['trace_line'] or 'FAULTING' in trace):
            raise ValueError('Primary target trace differs')
        if memory and result.get('target_executions') != 1:
            raise ValueError('Memory target execution count differs')
        phases = ('before', 'after-return', 'after-commitInst')
        if normal:
            phases += ('commit-accounting-entry',)
        if memory:
            phases = ('before-initiate', 'after-initiate', 'before-complete',
                      'after-complete', 'commit-accounting-entry')
        geometries = {'matrix': [72, 8, 256], 'integer': [33, 3, 8], 'float': [32, 3, 8]}
        lengths = {bank: shape[0] << shape[1] for bank, shape in geometries.items()}
        lengths['csr-raw'] = 1600
        checkpoint = 'raw_bank_capture'
        snapshots = {}
        first_meta = None
        for phase in phases:
            meta = load(obs / (phase + '.json'))
            if (meta['target'] != target or set(meta['banks']) != set(lengths)
                    or not meta['pid'] or not int(meta['thread'], 16)):
                raise ValueError('Snapshot identity or bank set differs: ' + phase)
            addresses = {bank: int(entry['address'], 16)
                         for bank, entry in meta['banks'].items()}
            identity = (meta['pid'], meta['host_thread'], meta['thread'], addresses)
            if first_meta is None:
                first_meta = identity
            elif identity != first_meta:
                raise ValueError('Snapshot inferior or storage changed')
            ranges = sorted((addresses[b], addresses[b] + n) for b, n in lengths.items())
            if any(a <= 0 or (i and ranges[i - 1][1] > a)
                   for i, (a, _) in enumerate(ranges)):
                raise ValueError('Snapshot bank addresses overlap or are invalid')
            banks = {}
            for bank, size in lengths.items():
                file = obs / (phase + '-' + bank + '.bin')
                entry = meta['banks'][bank]
                data = file.read_bytes()
                if (len(data) != size or entry['bytes'] != size
                        or entry['sha256'] != sha(file)
                        or (bank in geometries and entry['geometry'] != geometries[bank])):
                    raise ValueError('Snapshot bank size, geometry or hash differs: ' + bank)
                banks[bank] = data
            snapshots[phase] = banks

        # This is the locked 4x4, 32-bit UDS profile, not the entire 256-byte
        # backing allocation per matrix slot. Preserve every raw byte on disk.
        def project(banks):
            matrix = banks['matrix']
            slots = [matrix[i * 256:(i + 1) * 256] for i in range(72)]
            values = {('m' + str(i) if i < 32 else 'acc' + str(i - 32)):
                      list(struct.unpack('<16I', slot[:64]))
                      for i, slot in enumerate(slots[:36])}
            values.update({('m' + str(i) if i < 32 else 'acc' + str(i - 32)) + '_type':
                           int.from_bytes(slot[:8], 'little')
                           for i, slot in enumerate(slots[36:])})
            values['integer'] = list(struct.unpack('<33Q', banks['integer'])[:32])
            values['float'] = list(struct.unpack('<32Q', banks['float']))
            csr = struct.unpack('<200Q', banks['csr-raw'])
            # MISCREG enumeration from the locked RISC-V misc.hh, not CSR addresses.
            indices = {'fflags': 120, 'frm': 121, 'amestatus': 129, 'amenlen': 130,
                       'ameudsz': 131, 'amestype': 132, 'ameown': 133,
                       'amefflags': 134, 'amexsat': 135}
            values.update({key: csr[index] for key, index in indices.items()})
            values['mstatus'] = csr[6]
            return values

        projections = {phase: project(snapshots[phase]) for phase in phases}
        before, after = projections[phases[0]], projections[phases[-1]]
        if memory:
            # Other instructions may execute while a memory request is pending.
            # Compare the target's own call boundaries, not that intervening gap.
            after = projections['after-complete']
        # Unreviewed regions remain raw evidence, not silently ignored
        # and not treated as architectural violations without a contract.
        ranges = [('matrix', i * 256 + (64 if i < 36 else 8), (i + 1) * 256)
                  for i in range(72)]
        ranges.append(('integer', 32 * 8, 33 * 8))
        projected_csrs = {6, 120, 121, *range(129, 136)}
        ranges.extend(('csr-raw', i * 8, (i + 1) * 8)
                      for i in range(200) if i not in projected_csrs)
        unreviewed = []
        for earlier, later in zip(phases, phases[1:]):
            for bank, start, end in ranges:
                old = snapshots[earlier][bank][start:end]
                new = snapshots[later][bank][start:end]
                if old != new:
                    unreviewed.append({'from': earlier, 'to': later,
                                       'bank': bank, 'offset': start,
                                       'length': end - start})
        state.update(raw_capture_verified=True, dynamic_id=dynamic,
                     physical_register_scope='fixed-profile architectural projection',
                     raw_unreviewed_scope={
                         'matrix_data_bytes_per_slot': [64, 256],
                         'matrix_descriptor_bytes_per_slot': [8, 256],
                         'integer_slots': [32],
                         'csr_indices': 'all except ' + ','.join(
                             str(i) for i in sorted(projected_csrs))},
                     raw_unreviewed_changes=unreviewed,
                     primary_elf_sha256=sha(elf), primary_target_pc=hex(pc),
                     target_word=f'0x{word:08x}', target_fields=result['operands'],
                     target_trace_line=trace, target_executions=1,
                     state_before=before, state_after=after,
                     raw_changed_slots=[i for i in range(72)
                                        if snapshots[phases[0]]['matrix'][i*256:(i+1)*256] !=
                                        snapshots[phases[-1]]['matrix'][i*256:(i+1)*256]])
        checkpoint = 'input_state'
        if (before['amenlen'], before['ameudsz']) != (4, 32):
            raise ValueError('Raw matrix profile differs')
        phase_changes = [
            {'phase': phase, 'name': key, 'observed': value,
             'accounting': after[key]}
            for phase in phases[1:-1]
            for key, value in projections[phase].items() if value != after[key]
        ]
        if memory:
            phase_changes = [
                {'phase': 'commit-accounting-entry', 'name': key,
                 'observed': projections['commit-accounting-entry'][key],
                 'accounting': value}
                for key, value in after.items()
                if projections['commit-accounting-entry'][key] != value
            ]
        state['raw_post_execute_changes'] = phase_changes
        if not normal:
            trap = result.get('unexpected_target_trap')
            if (trap and trap['pc'] == hex(pc) and result.get('trap_preconditions_verified')
                    and fault['fault_pointer'] != 0
                    and lifecycle['events'][0]['event'] == 'Committing'):
                # The execute return precedes the trap handler. Changes at
                # trap entry itself must not be mistaken for target writes.
                returned = projections['after-return']
                diffs = [{'name': key, 'expected': value, 'actual': returned[key]}
                         for key, value in before.items() if value != returned[key]]
                state['trap_target_bound'] = True
                state['trap_pre_return_differences'] = diffs
                state['trap_pre_return_unreviewed'] = [
                    change for change in unreviewed if change['to'] == 'after-return']
                state['observation_reason'] = 'Target Fault and matching trap observed'
            else:
                state['observation_reason'] = (
                    'Abnormal lifecycle captured without a matching verified target trap')
            return state
        # Do not label actual phase transitions as observer failures.
        # Their legality is not established by the final-state contract.
        if phase_changes or unreviewed:
            state['observation_reason'] = (
                'Raw state transition outside the reviewed projection or phase contract')
        checkpoint = 'state_preservation'
        if instruction.startswith('ame.'):
            return primary_ownership_state(case, result, state, before, after)
        if memory:
            # Replay request data with the actual initiate operands. The
            # independent special contract also checks the logical readback.
            sampled = result['boundary']['before']
            for role, register in result['operands'].items():
                if role.startswith('rs') and before['integer'][register] != sampled[f'a{register-10}']:
                    raise ValueError('Raw initiate operand differs: ' + role)
            for key in ('amestatus', 'ameown', 'amestype', 'amefflags', 'amexsat', 'fflags'):
                if key in sampled and before[key] != sampled[key]:
                    raise ValueError('Raw initiate CSR differs: ' + key)
            checkpoint = 'memory_transaction'
            transactions = memory_transaction_evidence(
                obs, observed_trace, case, result, target, before, dynamic)
            checkpoint = 'input_state'
            slot = transactions['target_slot']
            role = 'md' if instruction.startswith('mls.') else 'ms1'
            tile = f'm{case["fields"][role]}'
            if (before[slot] != [value & 0xffffffff for value in case['tiles'][tile]]
                    or before[slot + '_type'] != descriptor_bits(case['types'][tile])):
                raise ValueError('Raw initiate matrix or descriptor differs: ' + slot)
            state['memory_transactions'] = transactions
            initiate_diffs = [
                {'name': key, 'expected': value, 'assertion_scope': 'state_preservation',
                 'state_view': 'memory_initiate',
                 'actual': projections['after-initiate'][key]}
                for key, value in before.items()
                if projections['after-initiate'][key] != value
            ]
            state['memory_initiate_differences'] = initiate_diffs
            state['memory_interstage_changes'] = [
                key for key, value in projections['after-initiate'].items()
                if projections['before-complete'][key] != value
            ]
            if state['memory_interstage_changes']:
                state['pending_primary_contract'] = [
                    'Unattributed memory wait state: ' +
                    ', '.join(state['memory_interstage_changes'])]
                state['observation_reason'] = state['pending_primary_contract'][0]
            checkpoint = 'state_preservation'
            state = primary_special_state(
                case, result, state, projections['before-complete'], after)
            diffs = (state['state_differences'] + initiate_diffs
                     + transactions['differences'])
            primary_preservation(state, diffs, (transactions['target_slot'],)
                                 if instruction.startswith('mls.') else ())
            return state
        if result.get('observation_contract') == 'special_boundary':
            return primary_special_state(case, result, state, before, after)

        checkpoint = 'input_state'
        address = result.get('writeback_address', {})
        address_failed = (
            address.get('status') == 'FAILED'
            and all(type(address.get(key)) is int for key in (
                'expected', 'actual', 'transaction_address'))
            and bool(address.get('transaction_trace_line'))
            and (address['actual'] != address['expected']
                 or address['transaction_address'] != address['expected']))
        guard_failed = result.get('guard_assertion_verified') is True
        abnormal_writeback = bool(
            (address_failed or guard_failed)
            and result.get('matrix_dataflow_verified')
            and result.get('input_dataflow', {}).get('target_write') is not None)
        normal_dataflow = ((result.get('dataflow_verified')
                            or result.get('rejection_input_dataflow_verified'))
                           and result.get('observation_complete'))
        if (not (normal_dataflow or abnormal_writeback)
                or result.get('input_dataflow', {}).get('status') != 'VERIFIED'):
            raise ValueError('Independent input/output path not established')
        if before['amestatus'] != 0 or not before['ameown'] & 1:
            raise ValueError('Owned target preconditions not established')
        rejected = after['amestatus'] == 1
        if after['amestatus'] not in (0, 1):
            raise ValueError('Unreviewed AME status transition')
        fields = result['operands']
        logical = case['fields']
        destination = (f'acc{fields["acc"]}' if 'acc' in fields else f'm{fields["md"]}')
        roles = [(f'm{fields[role]}', f'm{logical[role]}')
                 for role in ('ms1', 'ms2') if role in fields]
        # Accumulator kernels seed the physical accumulator from logical M2.
        roles.append((destination, 'm2'))
        if any(len(case['tiles'][tile]) != 16 for _, tile in roles):
            raise ValueError('Unreviewed operand geometry')
        for physical, tile in roles:
            descriptor = (f'acc{logical["acc"]}' if physical.startswith('acc') else tile)
            if (before[physical] != [x & 0xffffffff for x in case['tiles'][tile]]
                    or before[physical + '_type'] != descriptor_bits(case['types'][descriptor])):
                raise ValueError('Raw operand or descriptor differs: ' + physical)
            if before[physical + '_type'] & 0xff != 32:
                raise ValueError('Unreviewed raw operand width')
        if 'rs1' in fields and before['integer'][fields['rs1']] != (
                case['registers']['a0'] & ((1 << 64) - 1)):
            raise ValueError('Raw scalar operand differs')
        initial = case.get('csrs', {})
        if (before['amefflags'] != initial.get('amefflags', 0)
                or before['amexsat'] != initial.get('amexsat', 0)
                or before['fflags'] != case.get('state_probe', {}).get('fflags', 0)):
            raise ValueError('Raw initial flag state differs')
        if 'amestype' in initial and before['amestype'] != descriptor_bits(initial['amestype']):
            raise ValueError('Raw initial scalar descriptor differs')

        checkpoint = 'writeback'
        readback = [x & 0xffffffff for x in result['actual']]
        if after[destination] != readback:
            state['raw_readback_difference'] = {
                'name': destination, 'expected': after[destination], 'actual': readback}
        if abnormal_writeback and not rejected:
            target_write = result['input_dataflow']['target_write']
            if after[destination] != target_write:
                raise ValueError('Raw target result and target trace differ')
            state['writeback_failure_bound'] = True
            state['writeback_failure_kind'] = (
                'WRITEBACK_FAILURE' if address_failed else 'GUARD_FAILURE')
            state['observation_reason'] = 'Verified target and abnormal output path'
            # The abnormal output path is independently established. Normal
            # preservation and successful readback remain separate obligations.
        elif after[destination] != readback:
            raise ValueError('Raw destination and verified readback differ')

        expected = dict(before)
        if rejected:
            expected['amestatus'] = 1
        else:
            golden = case['expect']['m3' if 'acc' in fields else 'm2']
            expected[destination] = [x & 0xffffffff for x in golden]
            for key in ('amefflags', 'amexsat'):
                expected[key] = case['expect'].get(key, 0)
            expected['fflags'] = case['expect'].get('fflags_after', before['fflags'])
        # The architectural MS field may become Dirty; other mstatus bits may not.
        ms = 3 << 23
        if (after['mstatus'] & ~ms == before['mstatus'] & ~ms
                and (after['mstatus'] & ms) in (before['mstatus'] & ms, ms)):
            expected['mstatus'] = after['mstatus']
        diffs = [{'name': k, 'expected': value, 'actual': after[k]}
                 for k, value in expected.items() if value != after[k]]
        checkpoint = 'state_preservation'
        state['raw_state_expected'] = expected
        state['matched_state_objects'] = sorted(
            key for key, value in expected.items() if value == after[key])
        primary_preservation(state, diffs, () if rejected else (destination,))
        if rejected:
            state['type_rejection'] = {
                'status': ('VIOLATION' if diffs else 'PRESERVED')
                if state['primary_physical_state_verified'] else 'NOT_OBSERVED',
                'differences': diffs, 'support': 'NOT_ESTABLISHED'}
    except (ValueError, OSError, KeyError, TypeError, struct.error, IndexError) as error:
        state.pop('writeback_failure_bound', None)
        state.pop('writeback_failure_kind', None)
        state.update(observation_reason=str(error), failed_stage=checkpoint,
                     failed_check=checkpoint)
    return state




def primary_preservation(state, differences, target_slots=()):
    """Keep complete observations distinct from successful preservation."""
    differences = [dict(d, assertion_scope=d.get('assertion_scope') or (
        'memory_transaction' if d['name'].startswith('memory.') else
        'target_data' if d['name'] in target_slots else 'state_preservation'))
        for d in differences]
    preserved = [d for d in differences
                 if d['assertion_scope'] == 'state_preservation']
    matrix_bad = any(re.fullmatch(r'm\d+', d['name']) for d in preserved)
    acc_bad = any(re.fullmatch(r'acc\d+', d['name']) for d in preserved)
    capture_complete = not (state.get('raw_unreviewed_changes')
                            or state.get('raw_post_execute_changes'))
    pending = state.get('pending_primary_contract', [])
    # Only these semantic gaps may coexist with a bound partial assertion.
    # Missing target data and unattributed memory changes remain blockers.
    state['primary_state_capture_verified'] = bool(
        capture_complete and state.get('raw_capture_verified') is True
        and set(pending) <= {'amefflags.NV', 'amefflags.NX',
                             'finite approximation accuracy'})
    complete = capture_complete and not pending
    state.update(primary_physical_state_verified=complete, probe_path_verified=True,
                 all_slots_independently_trace_bound=complete,
                 non_target_m_data='FAILED' if matrix_bad else 'VERIFIED',
                 non_target_acc_data='FAILED' if acc_bad else 'VERIFIED',
                 target_state_preservation=(
                     'FAILED' if differences else 'VERIFIED' if complete else 'NOT_OBSERVED'),
                 state_differences=differences)
    return state


def primary_ownership_state(case, result, state, before, after):
    """Verify registered ownership transitions and applicable architectural state."""
    instruction = case['instruction']
    boundary = result['boundary']
    if (not result.get('dataflow_verified') or not result.get('observation_complete')
            or not boundary['initial_verified'] or boundary['missing']
            or boundary.get('observer_differences')
            or boundary.get('cleanup_differences')):
        raise ValueError('Ownership input/readback contract incomplete')
    expect = case['expect']
    ms = 3 << 23
    if (before['ameown'] != expect['ameown_before']
            or (before['mstatus'] & ms) >> 23 != expect['ms_before']):
        raise ValueError('Raw ownership initial state differs')
    fields = result['operands']
    for role, register in fields.items():
        if role.startswith('rs'):
            value = case['registers'][f'a{case["fields"][role]-10}']
            if before['integer'][register] != value:
                raise ValueError('Raw ownership descriptor differs')
    for phase, raw in (('before', before), ('after', after)):
        sample = boundary[phase]
        for key in ('ameown', 'fflags', 'mstatus'):
            if key in sample and sample[key] != raw[key]:
                raise ValueError('Raw ownership boundary differs: ' + phase + ' ' + key)
    wanted = dict(before)
    wanted['ameown'] = expect['ameown']
    wanted['mstatus'] = (before['mstatus'] & ~ms) | (expect['ms_after'] << 23)
    if 'rd' in fields:
        wanted['integer'] = before['integer'][:]
        wanted['integer'][fields['rd']] = expect[f'a{case["fields"]["rd"]-10}']
        if boundary['after'].get(f'a{fields["rd"]-10}') != after['integer'][fields['rd']]:
            raise ValueError('Raw ownership result differs from readback')
    backend_keys = [key for key in before
                    if re.fullmatch(r'(?:m|acc)\d+(?:_type)?', key)
                    or key in ('amestatus', 'amestype', 'amefflags', 'amexsat')]
    new_grant = (instruction == 'ame.acquire' and not expect['ameown_before']
                 and expect['ameown'] == 1)
    unbound = expect['ameown'] == 0
    if new_grant:
        # Ztt v0.6 sections 3.2 and 5.3.1: new grant resets all
        # architectural M/Acc data, descriptors and writable AME CSRs.
        for key in backend_keys:
            wanted[key] = [0] * 16 if isinstance(before[key], list) else 0
    elif unbound:
        # Section 5.3.2 unbinds backend state. No assertion about
        # inaccessible storage is inferred from the raw host bytes.
        for key in backend_keys:
            wanted.pop(key)
    diffs = [{'name': key, 'expected': value, 'actual': after[key]}
             for key, value in wanted.items() if value != after[key]]
    state.update(raw_state_before=before, raw_state_after=after,
                 state_before=boundary['before'], state_after=boundary['after'],
                 ownership_observation={
                     'contract': 'Ztt v0.6 3.2, 5.3.1 and 5.3.2',
                     'new_grant': new_grant, 'unbound_backend': unbound,
                     'inaccessible_fields': backend_keys if unbound else [],
                     'differences': diffs})
    state['raw_state_expected'] = wanted
    state['matched_state_objects'] = sorted(
        key for key, value in wanted.items() if value == after[key])
    primary_preservation(state, diffs,
                         backend_keys if new_grant else ())
    if unbound:
        state['non_target_m_data'] = 'NOT_APPLICABLE'
        state['non_target_acc_data'] = 'NOT_APPLICABLE'
    return state


def target_matrix_expected(case, key):
    """Project a frozen Golden onto the target boundary, before readback helpers."""
    from .reference.datatype import descriptor_bits

    def words(values):
        return [int(value, 0) & 0xffffffff if isinstance(value, str)
                else value & 0xffffffff for value in values]

    if case.get('approximation'):
        return None
    fields, expect = case['fields'], case['expect']
    if case['instruction'] == 'msettyp' and key == f'm{fields["md"]}':
        return [0] * 16
    later = {f'm{ops["md"]}' for _, ops in case.get('after', []) if 'md' in ops}
    if key in expect and key not in later:
        return words(expect[key])
    # The frozen buffer Golden already includes the independent readback
    # layout. Invert that layout; never use an observed output as the oracle.
    for op, operands in case.get('after', []):
        if op not in ('mss.rm', 'mss.cm') or operands['ms1'] != int(key[1:]):
            continue
        pointer = case['registers'][f'a{operands["rs1"]-10}']
        offset = pointer.get('word', 0)
        want = words(expect[pointer['buffer']][offset:offset + 16])
        if len(want) != 16:
            raise ValueError('Target Golden readback length differs: ' + key)
        if op == 'mss.cm':
            if descriptor_bits(case['types'][key]) & 0xff == 8:
                raw = struct.pack('<16I', *want)
                raw = bytes(raw[start + 4*c + r] for start in range(0, 64, 16)
                            for r in range(4) for c in range(4))
                return list(struct.unpack('<16I', raw))
            return [want[4*c + r] for r in range(4) for c in range(4)]
        return want
    return None


def primary_special_state(case, result, state, before, after):
    """Use the existing independently verified special-probe contract.

    The caller boundary supplies logical inputs/readback, not proof of
    unobserved slots. The raw snapshots supply those physical slots.
    """
    from .generator import special_signature
    from .reference.datatype import descriptor_bits

    boundary = result['boundary']
    address = result.get('writeback_address', {})
    mismatches = address.get('mismatches', {})
    abnormal_writeback = bool(
        address.get('status') == 'FAILED' and mismatches
        and all(type(value.get('actual')) is int
                and type(value.get('expected')) is int
                and value['actual'] != value['expected']
                and address['actual'].get(key) == value['actual']
                and address['expected'].get(key) == value['expected']
                for key, value in mismatches.items())
        and result.get('input_dataflow', {}).get('status') == 'VERIFIED'
        and result.get('probe_path_verified') is True
        and result.get('target_executions') == 1)
    if (not (abnormal_writeback or (result.get('dataflow_verified')
                                    and (result.get('observation_complete')
                                         or result.get('approximation', {}).get(
                                             'numeric_observation_complete'))))
            or not boundary['initial_verified'] or boundary['missing']
            or boundary.get('observer_differences')
            or boundary.get('cleanup_differences')):
        raise ValueError('Independent special-boundary contract incomplete')
    if before['amestatus'] or not before['ameown'] & 1:
        raise ValueError('Owned special target preconditions not established')
    rejected = after['amestatus'] == 1
    if after['amestatus'] not in (0, 1):
        raise ValueError('Unreviewed AME status transition')
    pending = (list(state.get('pending_primary_contract', []))
               + list(boundary.get('pending_state', [])))
    if (case.get('approximation')
            and not result.get('approximation', {}).get('limit_documented')):
        pending.append('finite approximation accuracy')
    if pending:
        state['pending_primary_contract'] = pending
        state['observation_reason'] = 'Pending state or precision contract: ' + ', '.join(pending)
    instruction = case['instruction']
    fields = case['fields']
    _, _, _, abi, matrices, accumulators, _ = special_signature(case)
    if abi != result['operands']:
        raise ValueError('Raw special ABI differs')

    def words(values):
        return [int(v, 0) & 0xffffffff if isinstance(v, str) else v & 0xffffffff
                for v in values]

    def physical(key):
        acc = key.startswith('acc')
        number = int(key[3:] if acc else key[1:])
        mapping = accumulators if acc else matrices
        if number not in mapping:
            mapping[number] = len(mapping)
        return ('acc' if acc else 'm') + str(mapping[number])

    # Match special_probe's mapping order, then calculate each explicit seed.
    mapping = {key: physical(key) for key in case.get('types', {})}
    initial = {key: words(case.get('tiles', {}).get(key, [0] * 16))
               for key in mapping}
    for op, operands in case.get('before', []):
        if op == 'mls.rm':
            pointer = case['registers'][f'a{operands["rs1"]-10}']
            offset = pointer.get('word', 0)
            initial[f'm{operands["md"]}'] = words(
                case['buffers'][pointer['buffer']][offset:offset+16])
        elif op == 'mmov.a.m':
            initial[f'acc{operands["acc"]}'] = initial[f'm{operands["ms"]}'][:]
        else:
            raise ValueError('Unreviewed accumulator preparation: ' + op)
    for key, slot in mapping.items():
        if (len(initial[key]) != 16 or before[slot] != initial[key]
                or before[slot + '_type'] != descriptor_bits(case['types'][key])):
            raise ValueError('Raw special initial operand differs: ' + key)
    sampled_before, sampled_after = boundary['before'], boundary['after']
    for key in ('amestatus', 'amefflags', 'amexsat', 'amestype', 'ameown', 'fflags'):
        for sampled, raw in ((sampled_before, before), (sampled_after, after)):
            if key in sampled and sampled[key] != raw[key]:
                raise ValueError('Raw special CSR sample differs: ' + key)
    for role, number in abi.items():
        if role.startswith('rs'):
            if before['integer'][number] != sampled_before[f'a{number - 10}']:
                raise ValueError('Raw special scalar argument differs: ' + role)

    if abnormal_writeback and not rejected:
        state['writeback_failure_bound'] = True
        state['writeback_failure_kind'] = 'WRITEBACK_FAILURE'
        state['observation_reason'] = 'Verified target and wrong post-target memory operand'

    expected = dict(before)
    targets = set()
    if 'md' in fields:
        targets.add(f'm{fields["md"]}')
    if 'zip.ew' in instruction:
        targets.update(f'm{fields[key]}' for key in ('ms1', 'ms2'))
    for key, slot in mapping.items():
        if key.startswith('m'):
            if sampled_before.get(key) != before[slot] or sampled_after.get(key) != after[slot]:
                raise ValueError('Raw special matrix sample differs: ' + key)
            if key in targets and not rejected:
                want = target_matrix_expected(case, key)
                if want is None:
                    if not case.get('approximation'):
                        state.setdefault('pending_primary_contract', []).append(
                            'Independent target data: ' + key)
                    # This slot has no independent exact assertion.
                    # Its measured value remains in the raw and guest samples.
                    expected.pop(slot)
                else:
                    expected[slot] = want
    if instruction in ('mmov.a.m', 'mzero.2d.acc', 'asettyp'):
        key = f'acc{fields["ad" if instruction == "asettyp" else "acc"]}'
        slot = mapping[key]
        if not rejected:
            expected[slot] = (initial[f'm{fields["ms"]}']
                              if instruction == 'mmov.a.m' else [0] * 16)
    if instruction in ('msettyp', 'asettyp'):
        key = (f'm{fields["md"]}' if instruction == 'msettyp'
               else f'acc{fields["ad"]}')
        if not rejected:
            expected[mapping[key] + '_type'] = before['integer'][abi['rs1']] & 0xffffffff
    if 'rd' in abi:
        register = abi['rd']
        value = sampled_after[f'a{register-10}']
        if after['integer'][register] != value:
            raise ValueError('Raw special scalar result differs from readback')
        expected['integer'] = before['integer'][:]
        if not rejected:
            logical = f'a{fields["rd"]-10}'
            if logical not in case['expect']:
                raise ValueError('Independent scalar target Golden missing: ' + logical)
            wanted = case['expect'][logical]
            expected['integer'][register] = (
                int(wanted, 0) if isinstance(wanted, str) else wanted) & ((1 << 64) - 1)
    if rejected:
        expected['amestatus'] = 1
    else:
        for key in ('amefflags', 'amexsat', 'amestype'):
            value = case['expect'].get(key, before[key])
            expected[key] = int(value, 0) if isinstance(value, str) else value
        expected['fflags'] = case['expect'].get('fflags_after', before['fflags'])
        if case.get('approximation') or 'amefflags.NX' in pending:
            nx = result.get('approximation', {}).get('expected_nx')
            expected['amefflags'] = ((expected['amefflags'] & ~1)
                                    | (nx if nx is not None else after['amefflags'] & 1)
                                    | (before['amefflags'] & 1))
        if 'amefflags.NV' in pending:
            expected['amefflags'] = ((expected['amefflags'] & ~0x10)
                                    | (after['amefflags'] & 0x10)
                                    | (before['amefflags'] & 0x10))
    ms = 3 << 23
    if (after['mstatus'] & ~ms == before['mstatus'] & ~ms
            and (after['mstatus'] & ms) in (before['mstatus'] & ms, ms)):
        expected['mstatus'] = after['mstatus']
    diffs = [{'name': key, 'expected': value, 'actual': after[key]}
             for key, value in expected.items() if value != after[key]]
    # Keep the established logical boundary identity used by the delivery gate,
    # and retain the independently checked physical projection alongside it.
    state.update(raw_state_before=before, raw_state_after=after,
                 raw_state_expected=expected,
                 state_before=sampled_before, state_after=sampled_after)
    # These are matched frozen state assertions, not proof of the pending bits.
    failed_objects = {difference['name'] for difference in diffs}
    checked = set(expected)
    if any(key in pending for key in ('amefflags.NV', 'amefflags.NX')):
        checked.discard('amefflags')
        state['amefflags_checked_mask'] = (
            0xffffffff & ~(0x10 if 'amefflags.NV' in pending else 0)
            & ~(1 if 'amefflags.NX' in pending else 0))
    state['matched_state_objects'] = sorted(checked - failed_objects)
    physical_targets = {mapping[key] for key in targets}
    if instruction in ('mmov.a.m', 'mzero.2d.acc', 'asettyp'):
        physical_targets.add(slot)
    if 'rd' in abi and not rejected:
        for difference in diffs:
            if difference['name'] == 'integer':
                register = abi['rd']
                if all(a == b for i, (a, b) in enumerate(zip(
                        difference['expected'], difference['actual'])) if i != register):
                    difference['assertion_scope'] = 'target_scalar'
    primary_preservation(state, diffs, () if rejected else physical_targets)
    scalar_target = f'a{fields["rd"]-10}' if 'rd' in fields else None
    boundary_diffs = ([] if rejected else [
        dict(value, name=key, state_view='logical_boundary', assertion_scope=(
            'target_data' if key in targets else
            'target_scalar' if key == scalar_target else
            'memory_transaction' if key.startswith('buffer:') and
            instruction.startswith('mss.') and key[7:] in case['expect']
            else 'state_preservation'))
        for key, value in boundary.get('state_differences', {}).items()])
    state['state_differences'].extend(boundary_diffs)
    if boundary_diffs:
        state['target_state_preservation'] = 'FAILED'
    if rejected:
        state['type_rejection'] = {
            'status': ('VIOLATION' if diffs else 'PRESERVED')
            if state['primary_physical_state_verified'] else 'NOT_OBSERVED',
            'differences': state['state_differences'], 'support': 'NOT_ESTABLISHED'}
    return state


def primary_state_missing(state, *, require_preserved=True,
                          allow_semantic_pending=False):
    """Keep complete acceptance distinct from bound, exact partial assertions."""
    observed = ('VERIFIED',) if require_preserved else ('VERIFIED', 'FAILED')
    pending = state.get('pending_primary_contract', [])
    partial = bool(
        allow_semantic_pending and not require_preserved and pending
        and set(pending) <= {'amefflags.NV', 'amefflags.NX',
                             'finite approximation accuracy'}
        and state.get('primary_state_capture_verified') is True
        and state.get('raw_capture_verified') is True
        and not state.get('failed_stage')
        and not state.get('raw_unreviewed_changes')
        and not state.get('raw_post_execute_changes'))
    ownership = state.get('ownership_observation', {})
    data_status = (observed + ('NOT_APPLICABLE',)
                   if ownership.get('unbound_backend') is True
                   and ownership.get('contract') == 'Ztt v0.6 3.2, 5.3.1 and 5.3.2'
                   else observed)
    return [
        key for key, satisfied in (
            ('primary_observation_scope',
             state.get('scope') == 'primary_probe'
             and state.get('observation_scope') == 'primary_probe'),
            ('primary_elf_sha256',
             isinstance(state.get('primary_elf_sha256'), str)
             and bool(re.fullmatch(r'[0-9a-f]{64}', state['primary_elf_sha256']))),
            ('primary_target_binding',
             bool(state.get('primary_target_pc') and state.get('target_word')
                  and isinstance(state.get('target_fields'), dict)
                  and state.get('target_trace_line')
                  and type(state.get('target_executions')) is int
                  and state['target_executions'] == 1
                  and state.get('probe_path_verified') is True)),
            ('raw_capture_verified', state.get('raw_capture_verified') is True),
            ('primary_boundary_samples',
             bool(state.get('state_before') and state.get('state_after'))),
            ('primary_physical_state_verified',
             (state.get('primary_physical_state_verified') is True and not pending)
             or partial),
            ('non_target_acc_data', state.get('non_target_acc_data') in data_status),
            ('non_target_m_data', state.get('non_target_m_data') in data_status),
            ('all_slots_independently_trace_bound',
             state.get('all_slots_independently_trace_bound') is True or partial),
        ) if not satisfied
    ]


def primary_state_verified(state, *, require_preserved=True,
                           allow_semantic_pending=False):
    """A scoped readback is not proof of complete primary physical state."""
    return not primary_state_missing(
        state, require_preserved=require_preserved,
        allow_semantic_pending=allow_semantic_pending)


def leaf_dataflow_case(case):
    from .generator import (R4_ACCUMULATOR_OPS, R4_ELEMENTWISE_OPS, R4_SCALAR_OPS,
                            NATIVE_UNARY_OPS, NATIVE_MATRIX_OPS, NATIVE_SCALAR_OPS,
                            NATIVE_DESTINATION_OPS)
    if case['instruction'] in (R4_ACCUMULATOR_OPS | R4_ELEMENTWISE_OPS | R4_SCALAR_OPS):
        return True
    return (case['instruction'] in (NATIVE_UNARY_OPS | NATIVE_MATRIX_OPS |
                                    NATIVE_SCALAR_OPS | NATIVE_DESTINATION_OPS)
            and not case.get('expect_trap') and not case.get('approximation')
            and case['expect'].get('amestatus') == 0
            and bool(case.get('tiles')) and not case.get('buffers')
            and not case.get('before') and not case.get('after'))


def probe_trace(case, path, pc, *, root=ROOT, trap=False, source_path=None, special_direct=False):
    """Rebuild the official probe and verify its linked data and dynamic path."""
    from .probe import add_boundaries, build, special_probe
    special = source_path is not None
    if special:
        assembly, checker, abi, matrices, accumulators = special_probe(case, root)
        source_names = ('probe.S', 'check.c')
        elf_name, dis_name, target_name = 'program.elf', 'program.dis', 'ame_target'
        if read(source_path / 'case_data.h') != read(root / 'isa/case_checks.h'):
            raise ValueError('Special leaf checker header differs')
    else:
        assembly, checker = build(case, root)
        leaf = leaf_dataflow_case(case) and not special_direct
        if special_direct or leaf or 'expect_trap' in case:
            assembly = add_boundaries(assembly, case, full=special_direct, leaf=leaf, root=root)
        abi, matrices, accumulators = case['fields'], {}, {}
        source_path = path
        source_names = ('case.S', 'case.c')
        elf_name, dis_name, target_name = 'probe.elf', 'probe.dis', 'ztt_target'
    if read(source_path / source_names[0]) != assembly or read(source_path / source_names[1]) != checker:
        raise ValueError('Generated probe differs from frozen input')
    data = (path / elf_name).read_bytes()
    symbols = elf_symbols(data)
    if symbols.get(target_name) != pc:
        raise ValueError('ELF target symbol differs')
    start = symbols['ztt_generated']
    # All explicit input and buffer words are checked against linked bytes.
    for match in re.finditer(r'^(input_\d+|buffer_\d+):\n\.4byte (.+)$', assembly, re.M):
        words = [int(x, 0) for x in match[2].split(', ')]
        expected = struct.pack('<' + 'I' * len(words), *words)
        if elf_bytes(data, symbols[match[1]], len(expected)) != expected:
            raise ValueError('Linked initial data differs: ' + match[1])
    instructions = []
    boundary_names = {}
    for line in read(path / dis_name).splitlines():
        parsed = parse_disassembly_line(line)
        if parsed is None:
            continue
        address = parsed['address']
        if address < start:
            continue
        if not instructions and address != start:
            raise ValueError('Generated function missing from disassembly')
        raw = instruction_bytes(data, address, parsed['bytes'])
        width = len(raw)
        word = int.from_bytes(raw, 'little')
        mnemonic = instruction_mnemonic(parsed, raw)
        text = (mnemonic + parsed['text'][len(parsed['mnemonic']):]
                if mnemonic != 'ret' else 'ret')
        if instructions and address != instructions[-1][0] + instructions[-1][1]:
            raise ValueError('Generated function disassembly has a gap')
        instructions.append((address, width, text.strip(), word))
        boundary_names[address] = trace_instruction_names(raw)
        if mnemonic == 'ret':
            break
    if not instructions or instructions[-1][2] != 'ret':
        raise ValueError('Generated normal return missing')
    # GNU objdump displays the official literal Ztt encodings as .word.
    expected = [(int(word, 16), name) for word, name in re.findall(
        r'^\.4byte (0x[0-9a-f]+) # ([\w.]+)$', assembly, re.M)]
    actual = [(address, bits) for address, width, _, bits in instructions
              if width == 4 and bits & 0x7f == 0x2b]
    if [word for _, word in actual] != [word for word, _ in expected]:
        raise ValueError('Linked helper or target encodings differ')
    names = {address: 'ztt_' + name.replace('.', '_')
             for (address, _), (_, name) in zip(actual, expected)}
    if special:
        names[pc] = 'ztt_' + case['instruction'].replace('.', '_')
    if names.get(pc) != 'ztt_' + case['instruction'].replace('.', '_'):
        raise ValueError('Target is not at its generated instruction position')
    # Expand only the fixed 16-word move loops of the official probe. The
    # cleanup release is conditional; the two valid normal paths differ there.
    path_pcs = []
    release_skip = None
    for address, width, text, _ in instructions:
        if trap and address == pc:
            break
        path_pcs.append(address)
        if text.startswith('blt'):
            target = re.search(r',\s*(?:0x)?([0-9a-f]+)\s+<', text, re.I)
            if not target:
                raise ValueError('Cannot identify generated move loop')
            begin = int(target[1], 16)
            if begin not in path_pcs or begin >= address:
                raise ValueError('Unexpected generated move loop')
            path_pcs.extend(path_pcs[path_pcs.index(begin):] * 15)
        if special and address + width == symbols['ztt_return']:
            if trap:
                break
            path_pcs.extend([pc, pc + 4])
        if address > (symbols['ztt_return'] if special else pc) and text.startswith('beqz'):
            release_skip = address
    if trap:
        allowed = [path_pcs, path_pcs + [pc]]
    else:
        allowed = [path_pcs]
        if release_skip is not None:
            i = path_pcs.index(release_skip) + 1
            if names.get(path_pcs[i]) == 'ztt_ame_release':
                allowed.append(path_pcs[:i] + path_pcs[i + 1:])
    observed = []
    target_lines = []
    r4 = leaf_dataflow_case(case) and not special and not special_direct
    extended = special or special_direct
    samples = {address: name.removeprefix('ztt_boundary_')
               for name, address in symbols.items() if name.startswith('ztt_boundary_')}
    expected_samples = set(re.findall(r'^ztt_boundary_(\w+):$', assembly, re.M))
    if set(samples.values()) != expected_samples:
        raise ValueError('Linked boundary labels differ from generated probe')
    snapshot = {}
    helper_lines = {}
    readback_lines = {}
    matrix_writes = {}
    seed_writes = {}
    if r4:
        rows = encoding_rows(root)
        helper_fields = {}
        for address, bits in actual:
            mnemonic = names[address]
            if mnemonic in ('ztt_mmove32_m_x', 'ztt_mmov_a_m'):
                helper = ('mmove32.m.x' if mnemonic == 'ztt_mmove32_m_x' else 'mmov.a.m')
                helper_fields[address] = {key: (bits >> int(shift)) & 31
                                          for key, shift in (part.split('@') for part in
                                              rows[helper]['fields'].split())}
    for address, dynamic_name, line in trace_records(path / 'm5out/exec.log'):
        if not (start <= address <= instructions[-1][0]
                or special and address in (pc, pc + 4)):
            continue
        observed.append(address)
        if 'FAULTING' in line and not (trap and address == pc):
            raise ValueError('Faulting instruction in generated probe path')
        if address in samples:
            accepted = {names[address]} if address in names else boundary_names.get(address, set())
            if dynamic_name not in accepted:
                raise ValueError('Boundary trace mnemonic differs from ELF')
            value = re.search(r'\bD=0x([0-9a-f]+)\b', line, re.I)
            key = samples[address]
            if key in snapshot:
                raise ValueError('Duplicate boundary read: ' + key)
            snapshot[key] = int(value[1], 16) if value and len(value[1]) <= 16 else None
        if address in names and dynamic_name != names[address]:
            raise ValueError('Executed helper name differs: ' + hex(address))
        if r4 and not target_lines and address in helper_fields:
            fields = helper_fields[address]
            try:
                value = trace_matrix(line)
            except ValueError:
                value = None
            if 'acc' in fields:
                seed_writes[fields['acc']] = value
            else:
                matrix_writes[fields['md']] = value
        if extended and address in names:
            helper_lines[address] = line.strip()
            if target_lines and names[address] == 'ztt_mmove32_x_m':
                readback_lines.setdefault(address, []).append(line.strip())
        if address == pc:
            target_lines.append(line.strip())
    if observed not in allowed:
        raise ValueError('Generated initialization, target or readback trace incomplete or out of order')
    result = {'trace_line': target_lines[0] if target_lines else '',
              'target_executions': len(target_lines), 'probe_path_verified': True,
              'probe_instruction_count': len(observed)}
    if r4:
        fields = case['fields']
        roles = [fields[key] for key in ('ms1', 'ms2', 'md') if key in fields]
        expected = {f'm{reg}': [v & 0xffffffff for v in case['tiles'][f'm{reg}']]
                    for reg in roles}
        measured = {f'm{reg}': matrix_writes.get(reg) for reg in roles}
        if 'acc' in fields:
            expected['acc_seed'] = [v & 0xffffffff for v in case['tiles']['m2']]
            measured['acc_seed'] = seed_writes.get(fields['acc'])
        if 'rs1' in fields:
            expected['scalar'] = case['registers']['a0'] & ((1 << 64) - 1)
            measured['scalar'] = snapshot.get(f'pre_a{fields["rs1"]-10}')
        mismatches = {key: {'expected': expected[key], 'actual': value}
                      for key, value in measured.items()
                      if value is not None and value != expected[key]}
        result['input_dataflow'] = {
            'status': ('FAILED' if mismatches else 'VERIFIED' if
                       all(value is not None for value in measured.values()) else 'NOT_OBSERVED'),
            'actual': measured, 'mismatches': mismatches}
    if samples:
        sample_requests = []
        for address, name in samples.items():
            if name not in snapshot:
                continue
            if re.search(r'_m\d+_\d+$', name):
                sample_requests.append((address, 5))
            elif re.search(r'_buffer_\d+_\d+$', name):
                sample_requests.append((address, 7))
        observed_sources = scalar_trace_values(path, sample_requests, direct=not special, root=root)
        for address, reg in sample_requests:
            name = samples[address]
            if reg == 5:
                wanted = int(name.rsplit('_', 1)[1])
            else:
                wanted = symbols['buffer_' + name.split('_')[-2]]
            if observed_sources.get((address, reg), {}).get('actual') != wanted:
                snapshot[name] = None
        result['boundary'] = boundary_evidence(case, snapshot, samples, data, symbols,
                                               abi, trap=trap, full=extended)
    if extended:
        # Identify helpers by their linked PC, including helpers with the same
        # opcode as the target. Each raw M register is one 64-byte image.
        rows = encoding_rows(root)
        expected_inputs, measured = {}, {}
        observed_m, observed_acc = {}, {}
        after = False
        addresses = []
        typed = {}
        for address in dict.fromkeys(observed):
            if address == pc:
                after = True
            if address not in names:
                continue
            name = (case['instruction'] if address == pc else
                    names[address][4:].replace('_', '.'))
            if name not in rows:
                continue
            word = int.from_bytes(elf_bytes(data, address, 4, True), 'little')
            fields = {key: (word >> int(shift)) & 31 for key, shift in
                      (part.split('@') for part in rows[name]['fields'].split())}
            line = helper_lines.get(address, '')
            if not after and name in ('mmove32.m.x', 'mls.rm', 'mmov.a.m'):
                try:
                    values = trace_matrix(line)
                except ValueError:
                    values = None
                if name == 'mmov.a.m':
                    observed_acc[fields['acc']] = values
                else:
                    observed_m[fields['md']] = values
            if not after and name in ('msettyp', 'asettyp'):
                typed[('m', fields['md']) if name == 'msettyp' else
                      ('acc', fields['ad'])] = (address, fields['rs1'])
            if name.startswith(('mls.', 'mss.')):
                addresses.append((address, fields, after and address != pc))
        mask = (1 << 64) - 1
        def scalar_value(value):
            if isinstance(value, dict):
                index = list(case['buffers']).index(value['buffer'])
                return symbols[f'buffer_{index}'] + 4 * value.get('word', 0)
            return (int(value, 0) if isinstance(value, str) else value) & mask
        for role, register in abi.items():
            if not role.startswith('rs'):
                continue
            name = 'target_' + role
            expected_inputs[name] = scalar_value(case['registers'][f'a{case["fields"][role]-10}'])
            measured[name] = snapshot.get(f'pre_a{register-10}')
            if not samples:
                measured[name] = native_scalar_trace(
                    path, pc, register, direct=not special, root=root).get('actual')
        from .reference.datatype import descriptor_bits
        for name, value in case.get('types', {}).items():
            acc = name.startswith('acc')
            number = int(name[3:] if acc else name[1:])
            register = (accumulators if acc else matrices).get(number, number)
            key = name + '_type'
            expected_inputs[key] = descriptor_bits(value)
            entry = typed.get(('acc' if acc else 'm', register))
            measured[key] = snapshot.get('pre_' + key) if samples else (
                native_scalar_trace(path, *entry, direct=not special, root=root).get('actual')
                if entry else None)
        tiles = {key: [v & 0xffffffff for v in words]
                 for key, words in case.get('tiles', {}).items()}
        for name, fields in case.get('before', []):
            if name == 'mls.rm':
                pointer = case['registers'][f'a{fields["rs1"]-10}']
                words = [word & 0xffffffff for word in case['buffers'][pointer['buffer']]]
                offset = pointer.get('word', 0)
                tiles[f'm{fields["md"]}'] = words[offset:offset+16]
            elif name == 'mmov.a.m':
                tiles[f'acc{fields["acc"]}'] = tiles[f'm{fields["ms"]}']
        for name, words in tiles.items():
            acc = name.startswith('acc')
            number = int(name[3:] if acc else name[1:])
            register = (accumulators if acc else matrices).get(number, number)
            expected_inputs[name] = words
            measured[name] = ((observed_acc if acc else observed_m).get(register)
                              if acc or not samples else
                              result['boundary']['before'].get(name))
        # Every explicit memory address and stride is compared with the actual
        # scalar write preceding that instruction. The target uses ABI fields;
        # helpers retain the original scalar registers.
        memory_requests = [(address, register) for address, operands, _ in addresses
                           for role, register in operands.items()
                           if role.startswith('rs') and address != pc]
        memory_scalars = scalar_trace_values(path, memory_requests, direct=not special, root=root)
        writeback_expected, writeback_actual = {}, {}
        for address, fields, post_target in addresses:
            for role, register in fields.items():
                if not role.startswith('rs'):
                    continue
                original = case['fields'][role] if address == pc else register
                value = case.get('registers', {}).get(f'a{original-10}')
                if value is None:
                    continue
                key = f'memory_{address:x}_{role}'
                want = scalar_value(value)
                got = (snapshot.get(f'pre_a{register-10}') if address == pc and samples
                       else memory_scalars.get((address, register), {}).get('actual'))
                if post_target:
                    writeback_expected[key] = want
                    writeback_actual[key] = got
                else:
                    expected_inputs[key] = want
                    measured[key] = got
        mismatches = {key: {'expected': expected_inputs[key], 'actual': value}
                      for key, value in measured.items()
                      if value is not None and value != expected_inputs[key]}
        boundary = result.get('boundary', {})
        mismatches.update(boundary.get('initial_differences', {}))
        result['input_dataflow'] = {
            'status': ('FAILED' if mismatches else 'VERIFIED' if
                       all(value is not None for value in measured.values())
                       and boundary.get('initial_verified') else 'NOT_OBSERVED'),
            'actual': measured, 'mismatches': mismatches,
            'ordinary_operands': 'OBSERVED' if measured else 'NOT_APPLICABLE'}
        readback = {}
        for address, lines in readback_lines.items():
            word = int.from_bytes(elf_bytes(data, address, 4, True), 'little')
            fields = {key: (word >> int(shift)) & 31 for key, shift in
                      (part.split('@') for part in rows['mmove32.x.m']['fields'].split())}
            if fields['rd'] != 6 or fields['rs1'] != 5 or len(lines) != 16:
                continue
            original = next((key for key, value in matrices.items()
                             if value == fields['ms2']), fields['ms2'])
            name = f'm{original}'
            values = [re.search(r'\bD=0x([0-9a-f]+)\b', line, re.I) for line in lines]
            if name in case['expect'] and all(values):
                readback[name] = [int(value[1], 16) & 0xffffffff for value in values]
        if 'rd' in abi and target_lines:
            value = re.search(r'\bD=0x([0-9a-f]+)\b', target_lines[0], re.I)
            if value:
                readback[f'a{case["fields"]["rd"]-10}'] = [int(value[1], 16)]
        for address, line in helper_lines.items():
            if address == pc or names.get(address) != 'ztt_mmov_m_a':
                continue
            bits = int.from_bytes(elf_bytes(data, address, 4, True), 'little')
            fields = {key: (bits >> int(shift)) & 31 for key, shift in
                      (part.split('@') for part in rows['mmov.m.a']['fields'].split())}
            original = next((key for key, value in matrices.items()
                             if value == fields['md']), fields['md'])
            key = f'm{original}'
            if key in case['expect']:
                try:
                    transfer = trace_matrix(line)
                except ValueError:
                    transfer = None
                if transfer is None or readback.get(key) != transfer:
                    result.setdefault('acc_readback_missing', []).append(key)
        for key, value in boundary.get('final_buffers', {}).items():
            if key in case['expect']:
                readback[key] = value
        # Final readback and target-boundary reads are independent.
        later_m = {f'm{operands["md"]}' for _, operands in case.get('after', [])
                   if 'md' in operands}
        post_readback = {key: value for key, value in boundary.get('after', {}).items()
                         if re.fullmatch(r'm\d+', key) and key in case['expect']
                         and key not in later_m}
        if any(readback.get(key) != value for key, value in post_readback.items()):
            result['boundary_readback_mismatch'] = {
                key: {'boundary': value, 'readback': readback.get(key)}
                for key, value in post_readback.items() if readback.get(key) != value}
        result['probe_readback'] = readback
        writeback_mismatches = {key: {'expected': writeback_expected[key], 'actual': value}
                                for key, value in writeback_actual.items()
                                if value is not None and value != writeback_expected[key]}
        result['writeback_address'] = {
            'status': ('FAILED' if writeback_mismatches else
                       'NOT_OBSERVED' if any(value is None for value in writeback_actual.values()) else
                       'VERIFIED' if writeback_actual else 'NOT_APPLICABLE'),
            'expected': writeback_expected, 'actual': writeback_actual,
            'mismatches': writeback_mismatches}
    return result


def boundary_evidence(case, samples, labels, data, symbols, abi, *, trap, full):
    """Judge only sampled target-boundary state, before caller restoration.

    Names identify original logical roles; physical argument registers remain
    in the ABI namespace. Memory values are final-state evidence, not a
    claim that every bus transaction was observed.
    """
    from .reference.datatype import descriptor_bits
    from .reference.floating import finite_measurement_nx

    mask = (1 << 64) - 1
    expect = case.get('expect', {})
    fields = case['fields']
    def integer(value):
        return (int(value, 0) if isinstance(value, str) else value) & mask

    def words(values):
        return [integer(v) & 0xffffffff for v in values]

    def read_phase(phase):
        values = {name.removeprefix(phase + '_'): value for name, value in samples.items()
                  if name.startswith(phase + '_') and value is not None}
        # A missing word is not replaced with a design value.
        for key in case.get('types', {}):
            if key.startswith('m') and all(f'{key}_{i}' in values for i in range(16)):
                values[key] = words([values.pop(f'{key}_{i}') for i in range(16)])
        for index, (key, initial) in enumerate(case.get('buffers', {}).items()):
            prefix = f'buffer_{index}_'
            if all(prefix + str(i) in values for i in range(len(initial))):
                values['buffer:' + key] = words([values.pop(prefix + str(i))
                                                 for i in range(len(initial))])
        return values

    before, after, final, cleanup = (read_phase(phase) for phase in
                                     ('pre', 'post', 'final', 'cleanup'))
    leaf = leaf_dataflow_case(case) and not full
    required = {name for name in labels.values()
                if not trap or name.startswith('pre_')}
    missing = sorted(name for name in required if samples.get(name) is None)
    # Verify the linked instruction at each labelled scalar or buffer read.
    # The generated non-compressed addi/csrr/lw reads are unambiguous.
    csrs = {'ameown': 0xcc3, 'mstatus': 0x300, 'amestatus': 0x800,
            'amefflags': 0xcc4, 'amexsat': 0xcc5, 'amestype': 0xcc2, 'fflags': 1}
    for address, name in labels.items():
        key = name.split('_', 1)[1]
        word = int.from_bytes(elf_bytes(data, address, 4, True), 'little')
        csr = key.removesuffix('_readback')
        if re.fullmatch(r'a[0-7]', key):
            wanted = ((10 + int(key[1])) << 15) | (6 << 7) | 0x13
        elif csr in csrs:
            wanted = (csrs[csr] << 20) | (2 << 12) | (6 << 7) | 0x73
        elif key.startswith('buffer_'):
            index = int(key.rsplit('_', 1)[1])
            wanted = (index * 4 << 20) | (7 << 15) | (2 << 12) | (6 << 7) | 3
        else:
            # Matrix and descriptor helpers are already matched byte-for-byte
            # against the frozen generated assembly by probe_trace.
            continue
        if word != wanted:
            raise ValueError('Boundary reader machine word differs: ' + name)

    initial, changes, unavailable = {}, {}, []
    pending_state = []
    observer_differences, cleanup_differences = {}, {}
    state_assertions = {}

    def compare(bucket, key, wanted, got):
        if got is None:
            unavailable.append(key)
        else:
            if bucket is changes and wanted is not None:
                state_assertions[key] = {'expected': wanted, 'actual': got}
            if wanted != got:
                bucket[key] = {'expected': wanted, 'actual': got}

    def state(values, key):
        if key == 'ms':
            return (values['mstatus'] >> 23) & 3 if 'mstatus' in values else None
        if key == 'ameown':
            return values[key] & 1 if key in values else None
        return values.get(key)

    owner = int(case.get('acquire', True))
    compare(initial, 'ameown', owner, state(before, 'ameown'))
    if not owner and 'expect_trap' in case:
        # The registered no-owner case is distinct from an MS-Off access fault.
        ms = state(before, 'ms')
        if ms is None:
            unavailable.append('ms')
        elif ms == 0:
            initial['ms'] = {'expected': 'non-Off', 'actual': ms}
    if 'ms' in case.get('state_probe', {}):
        requested_ms = case['state_probe']['ms']
        if expect.get('ms_before') != requested_ms:
            raise ValueError('MS setup differs from the expected target state')
        compare(initial, 'ms', requested_ms, state(before, 'ms'))
    elif 'ms_before' in expect:
        compare(initial, 'ms', expect['ms_before'], state(before, 'ms'))
    if owner and case['instruction'] != 'ame.release':
        for key in ('amestatus', 'amefflags', 'amexsat', 'amestype'):
            if key in case.get('csrs', {}) or key == 'amestatus' or (
                    leaf and key in ('amefflags', 'amexsat')):
                compare(initial, key, integer(case.get('csrs', {}).get(
                    key, case.get('initial_status', 0) if key == 'amestatus' else 0)),
                    before.get(key))
    if ('fflags' in case.get('state_probe', {})
            or leaf):
        compare(initial, 'fflags', case.get('state_probe', {}).get('fflags', 0),
                before.get('fflags'))
    for role, reg in abi.items():
        if role.startswith('rs'):
            value = case['registers'][f'a{fields[role]-10}']
            if isinstance(value, dict):
                index = list(case['buffers']).index(value['buffer'])
                value = symbols[f'buffer_{index}'] + 4 * value.get('word', 0)
            compare(initial, 'target_' + role, integer(value), before.get(f'a{reg-10}'))
    raw_tiles = {key: words(values) for key, values in case.get('tiles', {}).items()}
    for op, operands in case.get('before', []):
        if op == 'mls.rm':
            pointer = case['registers'][f'a{operands["rs1"]-10}']
            offset = pointer.get('word', 0)
            raw_tiles[f'm{operands["md"]}'] = words(
                case['buffers'][pointer['buffer']][offset:offset+16])
    if (full or leaf) and owner:
        for key, descriptor in case.get('types', {}).items():
            compare(initial, key + '_type', descriptor_bits(descriptor), before.get(key + '_type'))
            if full and key.startswith('m'):
                compare(initial, key, raw_tiles.get(key, [0]*16), before.get(key))
    for key, values in case.get('buffers', {}).items():
        if full:
            compare(initial, 'buffer:' + key, words(values), before.get('buffer:' + key))
    for key in csrs:
        if key + '_readback' in before:
            compare(initial, 'pre_' + key + '_observer',
                    before.get(key), before[key + '_readback'])
    initial_verified = (not initial and not unavailable
                        and not any(name.startswith('pre_') for name in missing))
    for key in csrs:
        if key + '_readback' in after:
            compare(observer_differences, 'post_' + key + '_observer',
                    after.get(key), after[key + '_readback'])
    if trap:
        return {'before': before, 'after': {}, 'initial_verified': initial_verified,
                'initial_differences': initial, 'missing': missing + unavailable,
                'state_differences': {}, 'status': 'NOT_OBSERVED', 'final_buffers': {},
                'scope': 'target preconditions only'}

    result_reg = abi.get('rd')
    for i in range(8):
        if i + 10 != result_reg:
            compare(changes, f'a{i}', before.get(f'a{i}'), after.get(f'a{i}'))
    if result_reg is not None:
        key = f'a{fields["rd"]-10}'
        if key in expect:
            compare(changes, 'return_' + key, integer(expect[key]), after.get(f'a{result_reg-10}'))
    rejected = before.get('amestatus') == 0 and after.get('amestatus') == 1
    for key, actual_key in (('ameown', 'ameown'), ('ms_after', 'ms'),
                            ('amestatus', 'amestatus'), ('amefflags', 'amefflags'),
                            ('amexsat', 'amexsat'), ('amestype', 'amestype'),
                            ('fflags_after', 'fflags')):
        if rejected and actual_key in ('amefflags', 'amexsat', 'amestype', 'fflags'):
            if actual_key in before:
                compare(changes, key, state(before, actual_key), state(after, actual_key))
        elif (actual_key == 'amefflags' and key not in expect
              and case['instruction'] in ('mcmovge.ew', 'mcmovlt.ew',
                                          'mselge.ew', 'msellt.ew')
              and case.get('types') == {'m0': 'f32', 'm1': 'i32', 'm2': 'i32'}
              and any((integer(word) & 0x7fc00000) == 0x7fc00000
                      for word in case['tiles']['m0'])):
            # The ordered predicate defines the selected value. Its qNaN NV
            # contract is pending; no other new flag or lost sticky bit is allowed.
            previous, got = before.get(actual_key), after.get(actual_key)
            if previous is None or got is None:
                unavailable.append(key)
            else:
                if not previous & 0x10:
                    pending_state.append('amefflags.NV')
                wanted = previous | (got & 0x10)
                compare(changes, key, wanted, got)
        elif key in expect:
            got = state(after, actual_key)
            if key == 'amefflags' and case.get('approximation'):
                measured = after.get(case['approximation']['output'])
                nx = finite_measurement_nx(case, measured) if measured is not None else None
                if nx is None:
                    if not integer(case.get('csrs', {}).get(key, 0)) & 1:
                        pending_state.append('amefflags.NX')
                    if got is not None:
                        initial_nx = integer(case.get('csrs', {}).get(key, 0)) & 1
                        expected_other = (integer(expect[key]) & ~1) | (got & 1) | initial_nx
                        compare(changes, key, expected_other, got)
                else:
                    compare(changes, key, (integer(expect[key]) & ~1) | nx, got)
            else:
                compare(changes, key, integer(expect[key]), got)
        elif actual_key in before and key != 'ms_after':
            compare(changes, key, state(before, actual_key), state(after, actual_key))
    output_m = set()
    if 'md' in fields:
        output_m.add(f'm{fields["md"]}')
    if 'zip.ew' in case['instruction']:
        output_m.update(f'm{fields[k]}' for k in ('ms1', 'ms2'))
    if (full or leaf) and owner:
        for key, descriptor in case.get('types', {}).items():
            wanted = descriptor_bits(descriptor)
            if (case['instruction'] in ('msettyp', 'asettyp') and key ==
                    (f'm{fields["md"]}' if 'md' in fields else f'acc{fields["ad"]}')
                    and not rejected):
                wanted = integer(case['registers'][f'a{fields["rs1"]-10}']) & 0xffffffff
            compare(changes, key + '_type', wanted, after.get(key + '_type'))
            if full and key.startswith('m'):
                if rejected or key not in output_m:
                    want = before.get(key)
                else:
                    want = target_matrix_expected(case, key)
                    if want is None:
                        if not case.get('approximation'):
                            pending_state.append('Independent target data: ' + key)
                        continue
                compare(changes, key, want, after.get(key))
    final_buffers = {}
    for key, values in case.get('buffers', {}).items():
        if not full:
            continue
        name = 'buffer:' + key
        want = words(expect[key]) if (case['instruction'].startswith('mss.')
                                      and not rejected and key in expect) else words(values)
        compare(changes, name, want, after.get(name))
        if name in final:
            final_buffers[key] = final[name]
            if not case.get('after'):
                compare(observer_differences, 'final_' + name,
                        after.get(name), final[name])
        else:
            unavailable.append('final_' + name)
    if any(name == 'cleanup_ameown' for name in labels.values()):
        compare(cleanup_differences, 'ameown', 0, state(cleanup, 'ameown'))
    # A rejected Acc or GPR-returning operation needs an independent data
    # preservation contract; a descriptor alone is not that evidence.
    rejection_complete = (rejected and full and owner and not missing and not unavailable
                          and initial_verified and not observer_differences
                          and not any(k.startswith('acc') for k in case.get('types', {}))
                          and result_reg is None)
    return {'before': before, 'after': after, 'initial_verified': initial_verified,
            'initial_differences': initial, 'missing': missing + unavailable,
            'observer_differences': observer_differences,
            'cleanup_differences': cleanup_differences,
            'state_differences': changes, 'state_assertions': state_assertions,
            'final_buffers': final_buffers,
            'pending_state': pending_state,
            'status': ('NOT_OBSERVED' if missing or unavailable or not initial_verified
                       or observer_differences else 'FAILED' if changes
                       else 'OBLIGATION_FAILED' if pending_state else 'VERIFIED'),
            'scope': 'sampled operands, descriptors, GPRs, CSRs and registered buffers',
            'memory_transactions': 'NOT_OBSERVED',
            'rejection_complete': rejection_complete}


def after_trace(case, path, pc, *, root=ROOT):
    """Retain the explicit helper report using dynamic order, not PC ordering."""
    helpers = iter(case.get('after', []))
    helper = next(helpers, None)
    if helper is None:
        return []
    data = (path / 'probe.elf').read_bytes()
    evidence, reached = [], False
    for address, dynamic_name, line in trace_records(path / 'm5out/exec.log'):
        if address == pc:
            reached = True
            continue
        name, fields = helper
        if not reached or dynamic_name != 'ztt_' + name.replace('.', '_'):
            continue
        if 'FAULTING' in line:
            raise ValueError('Faulting post-target helper')
        word = machine_word({'instruction': name, 'fields': fields}, root=root)
        if int.from_bytes(elf_bytes(data, address, 4, True), 'little') != word:
            continue
        evidence.append({'instruction': name, 'pc': hex(address), 'word': f'0x{word:08x}'})
        helper = next(helpers, None)
        if helper is None:
            return evidence
    raise ValueError('Post-target helper execution not verified: ' + helper[0])


def un_observation_complete(case):
    expect = case.get('expect', {})
    value = expect.get('amestatus', 0)
    status = int(value, 0) if isinstance(value, str) else value
    if not status & 1:
        return True
    registers = case.get('state_probe', {}).get('descriptors', [])
    return (bool(registers) and expect.get('un_before') == 0 and expect.get('un_after') == 1
            and all(register in expect and register + '_type_before' in expect
                    and expect[register + '_type_before'] == expect.get(register + '_type_after')
                    for register in registers))


def direct_rejection(case, actual, *, boundary=None):
    """Evaluate observed rejection separately from the normal arithmetic oracle."""
    expect = case['expect']
    if boundary and boundary.get('initial_verified') and not boundary.get('missing'):
        before, after = boundary['before'], boundary['after']
        if (before.get('amestatus'), after.get('amestatus')) != (0, 1):
            return {'status': 'NOT_OBSERVED', 'differences': []}
        fields = case['fields']
        tiles = case.get('tiles', {})
        if ('md' not in fields or 'acc' in fields or not tiles
                or not set(tiles) <= actual.keys()
                or boundary.get('observer_differences')):
            return {'status': 'NOT_OBSERVED', 'differences': []}
        diff = differences(tiles, {key: actual[key] for key in tiles})
        diff.extend(dict(name=key, **value) for key, value in
                    boundary['state_differences'].items() if key != 'amestatus')
        return {'status': 'VIOLATION' if diff else 'PRESERVED',
                'differences': diff, 'support': 'NOT_ESTABLISHED'}
    if actual.get('un_before') != [0] or actual.get('un_after') != [1]:
        return {'status': 'NOT_OBSERVED', 'differences': []}
    # Only the registered matrix arithmetic contracts with observed pre-state
    # are covered here. A destination Acc requires its own seed/readback binding.
    fields = case['fields']
    if 'md' not in fields or 'acc' in fields:
        return {'status': 'NOT_OBSERVED', 'differences': []}
    destination = f"m{fields['md']}"
    if destination not in case.get('tiles', {}):
        return {'status': 'NOT_OBSERVED', 'differences': []}
    preserved = {key: values for key, values in case['tiles'].items()
                 if key in expect}
    if destination not in preserved:
        return {'status': 'NOT_OBSERVED', 'differences': []}
    for key in ('amefflags', 'amexsat'):
        if key + '_before' not in expect or actual.get(key + '_before') != [expect[key + '_before']]:
            return {'status': 'NOT_OBSERVED', 'differences': []}
        preserved[key] = expect[key + '_before']
    for register in case.get('state_probe', {}).get('descriptors', []):
        key = register + '_type_before'
        if key not in expect or actual.get(key) != [expect[key]]:
            return {'status': 'NOT_OBSERVED', 'differences': []}
        preserved[register + '_type_after'] = expect[key]
    if destination + '_type_after' not in preserved:
        return {'status': 'NOT_OBSERVED', 'differences': []}
    for key, after in (('fflags_before', 'fflags_after'),
                       ('amestype_before', 'amestype')):
        if key in expect:
            if differences({key: expect[key]}, {key: actual.get(key, [])}):
                return {'status': 'NOT_OBSERVED', 'differences': []}
            preserved[after] = expect[key]
    # Rejection cannot alter a registered scalar input. The normal oracle
    # already declares these values; use the initial register bit pattern.
    for key, value in case.get('registers', {}).items():
        if key in expect and not isinstance(value, dict):
            preserved[key] = value
    if not set(preserved) <= actual.keys():
        return {'status': 'NOT_OBSERVED', 'differences': []}
    diff = differences(preserved, {key: actual[key] for key in preserved})
    return {'status': 'VIOLATION' if diff else 'PRESERVED', 'differences': diff,
            'support': 'NOT_ESTABLISHED'}


def measurement_readback_complete(case, actual, log):
    # A missing or invalid flag readback is not a missing destination.
    if not case.get('approximation'):
        return False
    expected = case['expect']
    names = set(expected) - {'amefflags'}
    return (names <= actual.keys() <= expected.keys()
            and all(isinstance(actual[name], list)
                    and len(actual[name]) == (len(expected[name])
                        if isinstance(expected[name], list) else 1)
                    and all(type(word) is int and 0 <= word < (
                        1 << (32 if isinstance(expected[name], list) else 64))
                            for word in actual[name]) for name in names)
            and not re.search(r'^(UNRESOLVED|EVIDENCE_INCOMPLETE|BLOCKED|trap |TRAP )',
                              log, re.M))


def measured_flags_valid(actual):
    words = actual.get('amefflags')
    return (isinstance(words, list) and len(words) == 1
            and type(words[0]) is int and 0 <= words[0] < 32)


def measure_approximation(case, actual, result, *, root=ROOT, readback_complete=None):
    if readback_complete is None:
        readback_complete = result['observation_complete']
    if case.get('approximation') and readback_complete:
        result['raw_differences'] = list(result['differences'])
        destination = case['approximation']['output']
        reference = case['expect'][destination]
        measured = actual.get(destination, [])
        if (not isinstance(reference, list) or not reference
                or any(type(word) is not int or not 0 <= word <= 0xffffffff
                       or (word & 0x7fffffff) >= 0x7f800000 for word in reference)
                or not isinstance(measured, list) or len(measured) != len(reference)
                or any(type(word) is not int or not 0 <= word <= 0xffffffff
                       for word in measured)):
            result['observation_complete'] = False
            result['approximation'] = {
                'output': destination, 'max_ulp': None, 'limit_documented': False,
                'reference_step_distances': [],
                'precision_status': 'NOT_ESTABLISHED', 'flags_status': 'NOT_ESTABLISHED',
                'reason': 'Incomplete or invalid FP32 destination measurement'}
            return
        def rank(word):
            # Distance in representable FP32 steps, not a claimed ULP bound.
            return 0x80000000 - (word & 0x7fffffff) if word & 0x80000000 else 0x80000000 + word
        distances = [abs(rank(a) - rank(b)) if 0 <= b <= 0xffffffff
                     and (b & 0x7fffffff) < 0x7f800000 else None
                     for a, b in zip(reference, measured)]
        from .inventory import approximation_limit
        limit = approximation_limit(case, root=root)
        result['approximation'] = {'output': destination, 'max_ulp': limit,
                                   'limit_documented': limit is not None,
                                   'reference_step_distances': distances,
                                   'numeric_observation_complete': True}
        nonfinite = [i for i, distance in enumerate(distances) if distance is None]
        exceeded = [i for i, distance in enumerate(distances)
                    if limit is not None and distance is not None and distance > limit]
        result['approximation']['exceeded_indices'] = exceeded
        result['approximation']['precision_status'] = ('FAILED' if nonfinite or exceeded else
            'NOT_ESTABLISHED' if limit is None else 'WITHIN_DOCUMENTED_LIMIT')
        result['approximation']['nonfinite_indices'] = nonfinite
        def as_float(word):
            return struct.unpack('<f', struct.pack('<I', word))[0]
        absolute = [abs(as_float(a) - as_float(b)) if distance is not None else None
                    for a, b, distance in zip(reference, measured, distances)]
        result['approximation']['absolute_errors'] = absolute
        result['approximation']['relative_errors'] = [
            error / abs(as_float(a)) if error is not None and as_float(a) != 0 else None
            for a, error in zip(reference, absolute)]
        from .reference.floating import finite_measurement_nx
        nx = finite_measurement_nx(case, measured)
        observed_flags = actual.get('amefflags', [])
        result['approximation']['expected_nx'] = nx
        result['approximation']['observed_amefflags'] = observed_flags
        # The historical zero flag value is a measurement placeholder.
        # Retain only independently established numerical/flag differences.
        result['differences'] = [
            d for d in result['differences']
            if (d.get('name') != destination or d.get('index') in nonfinite + exceeded)
            and d.get('name') != 'amefflags']
        if not measured_flags_valid(actual):
            result['observation_complete'] = False
            result['approximation']['flags_status'] = 'NOT_ESTABLISHED'
            return
        got = observed_flags[0]
        if nx is not None:
            wanted = (case['expect']['amefflags'] & ~1) | nx
            status = 'VERIFIED'
        else:
            initial_nx = case.get('csrs', {}).get('amefflags', 0) & 1
            wanted = (case['expect']['amefflags'] & ~1) | (got & 1) | initial_nx
            status = 'NOT_ESTABLISHED'
        result['approximation']['expected_amefflags'] = wanted
        result['approximation']['flags_status'] = 'FAILED' if got != wanted else status
        if got != wanted:
            result['differences'].append({
                'name': 'amefflags', 'index': 0, 'expected': wanted, 'actual': got})



def guest_trap(log, exit_code, *, bridge=False, expected=None, pc=None):
    """Parse the original guest handler's unique record and termination."""
    lines = log.splitlines()
    recorded_exits = {}
    for name in ('gem5_exit', 'case_exit'):
        exits = [line.strip() for line in lines
                 if re.match(r'^\s*' + name + r'\b', line)]
        if exits:
            if len(exits) != 1 or not re.fullmatch(name + r'=\d+', exits[0]):
                raise ValueError('Malformed or ambiguous guest exit: ' + name)
            recorded_exits[name] = int(exits[0].split('=', 1)[1])
    if recorded_exits.get('case_exit', exit_code) != exit_code:
        raise ValueError('Recorded guest case exit differs')
    gem5_exit = recorded_exits.get('gem5_exit', exit_code)
    if gem5_exit != exit_code and not (
            gem5_exit == 0 and exit_code == 2
            and recorded_exits.get('case_exit') == 2):
        raise ValueError('Recorded simulator exit differs')
    records = [line for line in lines if re.match(r'^\s*trap\b', line, re.I)]
    if not records:
        if any(line.strip() in ('PASS expected trap', 'FAIL unexpected trap')
               for line in lines):
            raise ValueError('Trap termination marker without a trap record')
        return None
    pattern = (r'TRAP mcause=(\d+) pc=(0x[0-9a-f]+)' if bridge else
               r'trap mcause=(\d+) mepc=(0x[0-9a-f]+) mtval=0x[0-9a-f]+')
    if len(records) != 1:
        raise ValueError('Ambiguous guest trap record')
    match = re.fullmatch(pattern, records[0])
    if not match:
        raise ValueError('Malformed guest trap record')
    observed = {'cause': int(match[1]), 'pc': hex(int(match[2], 16))}
    if isinstance(expected, str):
        expected = int(expected, 0)
    success = expected is not None and observed == {'cause': expected, 'pc': hex(pc)}
    expected_exit = 4 if bridge else 0 if success else 3
    markers = [line for line in lines if line.lstrip().startswith(
        ('PASS', 'FAIL', 'BLOCKED', 'UNRESOLVED', 'EVIDENCE_INCOMPLETE'))]
    wanted = ([] if bridge else ['PASS expected trap', 'PASS case'] if success
              else ['FAIL unexpected trap'])
    if exit_code != expected_exit or markers != wanted:
        raise ValueError('Guest trap termination or assertion record differs')
    if any(value != expected_exit for value in recorded_exits.values()):
        raise ValueError('Recorded guest trap exit differs')
    return observed


def direct_evidence(case, path, exit_code, controls_ok=True, *, root=ROOT,
                    trap_observation=None, special_direct=False):
    result = {'status': 'OBLIGATION_FAILED', 'exit': exit_code}
    checkpoint = 'simulate'
    try:
        if not (path / 'probe.elf').is_file() or not (path / 'run.log').is_file():
            raise ValueError('Build failed or simulator not run')
        if load(path / 'case.json') != case:
            raise ValueError('Executed input differs')
        header = (path / 'probe.elf').read_bytes()[:64]
        if (header[:6] != b'\x7fELF\x02\x01'
                or struct.unpack_from('<HH', header, 16) != (2, 243)
                or struct.unpack_from('<I', header, 48)[0] & 6 != 4):
            raise ValueError('Expected RV64 little-endian LP64D direct ELF')
        checkpoint = 'guest_assertion'
        log = read(path / 'run.log')
        if ('gem5 exit: semi:ADP_Stopped_ApplicationExit' not in log
                or '--debug-flags=Exec' not in log):
            raise ValueError('Simulator exit or required Exec trace option not verified')
        checkpoint = 'initial_profile'
        mismatches = []
        try:
            actual_profile(path, case=case, profile_differences=mismatches)
        except ValueError:
            if mismatches:
                result['initial_profile_differences'] = mismatches
            raise
        checkpoint = 'target_binding'
        match = re.search(r'^Target address:\s*(0x[0-9a-f]+)',
                          read(path / 'target.log'), re.M | re.I)
        if not match:
            raise ValueError('Target address missing')
        pc = int(match[1], 16)
        symbol = [line.split() for line in read(path / 'probe.readelf').splitlines()
                  if line.split() and line.split()[-1] == 'ztt_target']
        if len(symbol) != 1 or int(symbol[0][1], 16) != pc:
            raise ValueError('Target symbol and trace address disagree')
        checkpoint = 'target_binding'
        word = elf_word(path / 'probe.elf', pc)
        want = machine_word(case, root=root)
        name = 'ztt_' + case['instruction'].replace('.', '_')
        result.update(pc=hex(pc), word=f'0x{word:08x}', expected_word=f'0x{want:08x}',
                      expected_trace_name=name)
        if word != want:
            raise ValueError('Target ELF word differs')
        result['trace_line'] = trace_match(path / 'm5out/exec.log', pc, name)
        expected_cause = case.get('expect_trap')
        trap = guest_trap(log, exit_code, expected=expected_cause, pc=pc)
        if 'expect_trap' in case:
            expected = case['expect_trap']
            cause = int(expected, 0) if isinstance(expected, str) else expected
            if trap:
                actual_trap = trap
                result['observed_trap'] = actual_trap
                if trap['pc'] == hex(pc):
                    result.update(probe_trace(case, path, pc, root=root, trap=True))
                    result['trap_preconditions_verified'] = bool(
                        result.get('boundary', {}).get('initial_verified') and controls_ok)
                    if (actual_trap['cause'] == cause
                            and result['trap_preconditions_verified']):
                        result['status'] = 'TRAP_OBSERVED'
                        result['expected_target_trap'] = actual_trap
                        result['trap_observation'] = trap_observation or 'cause_and_pc'
                        result['reason'] = 'Cause and address verified; state preservation not observed'
                        return result
                    if actual_trap['cause'] != cause:
                        result['unexpected_target_trap'] = actual_trap
                        result['reason'] = 'Unexpected cause at expected trap target PC'
                        return result
            if (not trap and exit_code == 1
                    and 'FAIL expected trap did not occur' in log.splitlines()
                    and 'PASS expected trap' not in log.splitlines()
                    and 'FAIL unexpected trap' not in log.splitlines()
                    and not re.search(
                        r'^(UNRESOLVED|EVIDENCE_INCOMPLETE|BLOCKED|PASS case)', log, re.M)):
                # The full generated path includes the post-target samples
                # and normal return. A target trace alone is insufficient.
                result.update(probe_trace(case, path, pc, root=root))
                result['trap_preconditions_verified'] = bool(
                    result.get('boundary', {}).get('initial_verified') and controls_ok)
                if (result['trap_preconditions_verified']
                        and result.get('probe_path_verified')
                        and result.get('target_executions') == 1
                        and result.get('trace_line')
                        and 'FAULTING' not in result['trace_line']):
                    result['missing_expected_trap'] = {'cause': cause, 'pc': hex(pc)}
                    result['reason'] = 'Expected target trap did not occur; normal probe return verified'
                    return result
            raise ValueError('Expected trap not verified')
        if trap and trap['pc'] == hex(pc):
            result.update(probe_trace(case, path, pc, root=root, trap=True,
                                      special_direct=special_direct))
            result['trap_preconditions_verified'] = bool(
                result.get('boundary', {}).get('initial_verified') and controls_ok
                and result.get('input_dataflow', {}).get('status') == 'VERIFIED')
            result['unexpected_target_trap'] = trap
            result['reason'] = 'Unexpected trap at target PC'
            return result
        if trap:
            raise ValueError('Guest trap target or termination record differs')
        initial_status = re.search(
            r'^UNRESOLVED initial amestatus=(0x[0-9a-fA-F]+)$', log, re.M)
        if initial_status:
            want = case.get('initial_status', 0)
            want = int(want, 0) if isinstance(want, str) else want
            result['initial_status_difference'] = {
                'name': 'amestatus', 'expected': want,
                'actual': int(initial_status[1], 16)}
            result.update(observation_complete=False, verification_stage='input_state',
                          reason='Pre-target amestatus differs: ' + str(
                              result['initial_status_difference']))
            return result
        if not result['trace_line']:
            trace = path / 'm5out/exec.log'
            # The official probe returns before ztt_target when acquisition fails.
            # A missing mnemonic alone cannot establish that the target was not reached.
            if (trace.is_file() and trace.stat().st_size
                    and 'UNRESOLVED case setup' in log.splitlines()
                    and 'gem5 exit: semi:ADP_Stopped_ApplicationExit' in log
                    and '--debug-flags=Exec' in log):
                pattern = re.compile(r'\b0x0*' + format(pc, 'x') + r'\b', re.I)
                seen_setup = False
                seen_pc = False
                with trace.open(encoding='utf-8', errors='replace') as stream:
                    for line in stream:
                        seen_setup |= '@ztt_generated' in line
                        seen_pc |= bool(pattern.search(line))
                if seen_setup and not seen_pc:
                    result.update(
                        status='NOT_REACHED', verification_stage='case_setup',
                        reason=f'Generated setup returned nonzero (exit={exit_code}); '
                               'Exec trace proves the selected target was not reached')
                    return result
            raise ValueError('Target PC or execution name missing in trace')
        if 'FAULTING' in result['trace_line']:
            raise ValueError('Faulting target trace cannot establish normal execution')
        result.update(probe_trace(case, path, pc, root=root, special_direct=special_direct))
        if result.get('input_dataflow', {}).get('status') == 'FAILED':
            result['operand_mismatch'] = result['input_dataflow']['mismatches']
            result['observation_complete'] = False
            result['reason'] = 'Direct target initial operands differ from case'
            return result
        actual = actual_values(log)
        saved = actual_values('\n'.join('ACTUAL ' + line for line in
                                        read(path / 'actual.txt').splitlines()))
        if saved != actual:
            raise ValueError('Actual data and run log disagree')
        result['actual'] = actual
        if special_direct or leaf_dataflow_case(case):
            boundary = result['boundary']
            result['state_differences'] = [dict(name=key, **diff)
                                           for key, diff in boundary['state_differences'].items()]
            if (not boundary['initial_verified'] or boundary['missing']
                    or boundary.get('observer_differences')
                    or result.get('acc_readback_missing') or result.get('boundary_readback_mismatch')
                    or result.get('input_dataflow', {}).get('status') != 'VERIFIED'):
                raise ValueError('Direct target boundary evidence incomplete')
        if special_direct:
            if result['writeback_address']['status'] not in ('VERIFIED', 'NOT_APPLICABLE'):
                raise ValueError('Direct post-target memory operands differ or are not observed')
            traced = result.get('probe_readback', {})
            required = {key for key in case['expect'] if re.fullmatch(r'm\d+', key)
                        or key in case.get('buffers', {})}
            if 'rd' in case['fields']:
                key = f'a{case["fields"]["rd"]-10}'
                if key in case['expect']:
                    required.add(key)
            if not required <= traced.keys() or any(
                    actual.get(key) != value for key, value in traced.items()
                    if not (case.get('approximation') and key == 'amefflags'
                            and not measured_flags_valid(actual))):
                result['observation_complete'] = False
                result['reason'] = 'Direct special readback differs from trace'
                return result
        result['observation_complete'] = (
            set(actual) == set(case['expect'])
            and all(len(actual[name]) == (len(value) if isinstance(value, list) else 1)
                    for name, value in case['expect'].items())
            and not re.search(r'^(UNRESOLVED|EVIDENCE_INCOMPLETE|BLOCKED|trap )', log, re.M))
        result['differences'] = differences(case['expect'], actual)
        measure_approximation(
            case, actual, result, root=root,
            readback_complete=measurement_readback_complete(case, actual, log))
        if any(d.get('name', '').endswith('_before') for d in result['differences']):
            result['observation_complete'] = False
            result['reason'] = 'Pre-target state differs from declared initial state'
            return result
        if case.get('after'):
            try:
                result['after_trace'] = after_trace(case, path, pc, root=root)
            except (ValueError, OSError, KeyError, struct.error, IndexError):
                result['observation_complete'] = False
                raise
        if leaf_dataflow_case(case):
            destination = ('m3' if 'acc' in case['fields'] else
                           f"m{case['fields']['md']}")
            result['target_dataflow'] = 'NOT_OBSERVED'
            if 'D={' in result['trace_line']:
                target = trace_matrix(result['trace_line'])
                result['target_dataflow'] = ('VERIFIED' if target == actual.get(destination)
                                             else 'FAILED')
                if result['target_dataflow'] == 'FAILED':
                    result['readback_mismatch'] = {'expected': target, 'actual': actual.get(destination)}
                    result['observation_complete'] = False
                    result['reason'] = 'Target trace and direct readback differ'
                    return result
        # A numeric match cannot replace a required dynamic operand or result.
        if leaf_dataflow_case(case) and not special_direct and (
                result.get('input_dataflow', {}).get('status') != 'VERIFIED'
                or (result.get('target_dataflow') != 'VERIFIED'
                    and not ((actual.get('amestatus') or [0])[0] & 1))):
            result['observation_complete'] = False
            result['reason'] = 'Required Direct target dataflow not observed'
            return result
        if not un_observation_complete(case):
            result['observation_complete'] = False
            result['reason'] = 'UN transition or destination preservation not fully observed'
            return result
        approximation = result.get('approximation', {})
        result['measurement_anomaly_verified'] = bool(
            approximation.get('numeric_observation_complete') and special_direct
            and result.get('probe_path_verified')
            and result.get('input_dataflow', {}).get('status') == 'VERIFIED'
            and (approximation.get('nonfinite_indices')
                 or approximation.get('flags_status') == 'FAILED'
                 or (approximation.get('limit_documented')
                     and approximation.get('exceeded_indices')))
            and exit_code in (0, 1)
            and (exit_code == 1 or 'PASS case' in log.splitlines()))
        if case.get('approximation'):
            result['measurement_complete'] = bool(
                result['observation_complete'] and controls_ok
                and exit_code == 0 and 'PASS case' in log.splitlines()
                and not result['differences'] and not result.get('state_differences')
                and not result.get('boundary', {}).get('cleanup_differences')
                and not re.search(r'^(FAIL|UNRESOLVED|EVIDENCE_INCOMPLETE|BLOCKED|trap )',
                                  log, re.M))
        if result['differences']:
            want = case['expect'].get('amestatus', 0)
            want = int(want, 0) if isinstance(want, str) else want
            if ('amestatus' in case['expect'] and not want & 1
                    and (actual.get('amestatus') or [0])[0] & 1):
                result['unsupported_type_observed'] = True
                result['measurement_anomaly_verified'] = False
                boundary = result.get('boundary', {})
                if boundary.get('rejection_complete'):
                    violations = [d for d in result['state_differences'] if d['name'] != 'amestatus']
                    result['type_rejection'] = {'status': 'VIOLATION' if violations else 'PRESERVED',
                                                'differences': violations, 'support': 'NOT_ESTABLISHED'}
                    result['state_differences'] = violations
                else:
                    rejection = (direct_rejection(case, actual, boundary=boundary)
                                 if result['observation_complete'] and not special_direct else
                                 {'status': 'NOT_OBSERVED', 'differences': []})
                    result['type_rejection'] = rejection
                result['reason'] = 'Unexpected UN; investigate operation/type support'
                if result['observation_complete']:
                    rejection = result['type_rejection']
                    if rejection['status'] != 'NOT_OBSERVED':
                        result['raw_differences'] = result['differences']
                        result['differences'] = rejection['differences']
                        result['reason'] = ('Type rejection changed required state'
                                            if rejection['status'] == 'VIOLATION' else
                                            'Type rejection preserved observed state; support not established')
            elif result.get('approximation', {}).get('nonfinite_indices'):
                result['reason'] = 'Nonfinite output in moderate finite reference domain'
            else:
                result['reason'] = 'Output mismatch'
        elif result.get('state_differences'):
            result['reason'] = 'Target boundary state mismatch'
        elif result.get('boundary', {}).get('cleanup_differences'):
            result['reason'] = 'Direct cleanup ownership not verified'
        elif result.get('boundary', {}).get('pending_state'):
            result['reason'] = ('State contract not established: '
                                + ', '.join(result['boundary']['pending_state']))
        elif case.get('approximation'):
            if (result['measurement_complete']
                    and result['approximation']['precision_status'] == 'WITHIN_DOCUMENTED_LIMIT'
                    and result['approximation']['flags_status'] == 'VERIFIED'):
                result.update(status='PASS', reason='Documented precision and state checks passed')
            else:
                result['reason'] = (
                    'Missing applicable finite accuracy or flag contract: '
                    + case['instruction'] + ' / ' + str(case.get('types', {}))
                    if result['measurement_complete'] else
                    'Finite measurement or control incomplete')
        elif (result['observation_complete'] and exit_code == 0 and 'PASS case' in log.splitlines()
              and not re.search(r'^(FAIL|UNRESOLVED|EVIDENCE_INCOMPLETE|BLOCKED|trap )', log, re.M)
              and controls_ok):
            result['status'] = 'PASS'
            result['reason'] = 'All checks passed'
        else:
            result['reason'] = 'Guest result or control check incomplete'
    except (ValueError, OSError, KeyError, struct.error, IndexError) as exc:
        result['verification_stage'] = checkpoint
        result.update(status='OBLIGATION_FAILED' if result['status'] != 'NOT_RUN' else 'NOT_RUN',
                      observation_complete=False, reason=str(exc))
    return result


def special_evidence(path, case, stage, *, root=ROOT, source_path):
    """Recheck a typed leaf using the original full architectural probe."""
    from .generator import special_signature
    result = {'status': 'OBLIGATION_FAILED', 'stage': stage, 'expected': case['expect'],
              'observation_contract': 'special_boundary'}
    checkpoint = 'simulate'
    try:
        actual_profile(path, case=case)
        log = read(path / 'run.log')
        rc = stage['simulate']
        if (f'gem5_exit={rc}' not in log.splitlines()
                or '--debug-flags=Exec' not in log
                or 'gem5 exit: semi:ADP_Stopped_ApplicationExit' not in log):
            raise ValueError('Special leaf simulator evidence incomplete')
        result['guest_exit_verified'] = True
        checkpoint = 'target_binding'
        pc = int(read(path / 'target-pc.txt').strip(), 0)
        word = elf_word(path / 'program.elf', pc)
        abi = special_signature(case)[3]
        if word != machine_word({'instruction': case['instruction'], 'fields': abi}, root=root):
            raise ValueError('Special leaf target ABI differs')
        result.update(pc=hex(pc), word=f'0x{word:08x}', operands=abi,
                      trace_line=trace_match(path / 'm5out/exec.log', pc,
                                             'ztt_' + case['instruction'].replace('.', '_')))
        if case['instruction'].startswith(('mls.', 'mss.')):
            target = 'ztt_' + case['instruction'].replace('.', '_')
            events = []
            with (path / 'm5out/exec.log').open(
                    encoding='utf-8', errors='replace') as stream:
                for line in stream:
                    if (re.search(r'\bpc: ' + re.escape(hex(pc)) + r'\s',
                                  line)
                            and '(' + target + ')' in line
                            and any(event in line for event in (
                                'Initiating memRef inst:', 'Memory response inst:',
                                'Trying to commit mem response:', 'Completed inst:'))):
                        events.append(line.strip())
            result['memory_transaction_trace'] = {
                'status': 'NOT_VERIFIED', 'events': events,
                'scope': 'MinorExecute/MinorMem target events; '
                         'request/response and store completion contract pending'}
        checkpoint = 'target_execution'
        trap = guest_trap(log, rc)
        if trap:
            if trap['pc'] == hex(pc):
                result.update(probe_trace(case, path, pc, root=root, trap=True,
                                          source_path=source_path))
                result['trap_preconditions_verified'] = bool(
                    result.get('boundary', {}).get('initial_verified') and
                    result.get('input_dataflow', {}).get('status') == 'VERIFIED')
                result['unexpected_target_trap'] = trap
            raise ValueError('Special leaf unexpected trap; verify preconditions before attribution')
        if not result['trace_line'] or 'FAULTING' in result['trace_line']:
            raise ValueError('Normal special target execution not established')
        checkpoint = 'input_state'
        result.update(probe_trace(case, path, pc, root=root, source_path=source_path))
        checkpoint = 'writeback'
        if result['writeback_address']['status'] not in ('VERIFIED', 'NOT_APPLICABLE'):
            raise ValueError('Special leaf post-target memory operands differ or are not observed')
        actual = actual_values(log)
        saved = actual_values('\n'.join('ACTUAL ' + line for line in
                                       read(path / 'actual.txt').splitlines()))
        if saved != actual:
            raise ValueError('Special leaf actual output differs from log')
        result['actual'] = actual
        traced = result.get('probe_readback', {})
        readback_mismatch = {key: {'trace': value, 'actual': actual.get(key)}
                             for key, value in traced.items() if actual.get(key) != value
                             and not (case.get('approximation') and key == 'amefflags'
                                      and not measured_flags_valid(actual))}
        if readback_mismatch:
            result['readback_mismatch'] = readback_mismatch
            raise ValueError('Special leaf dynamic readback differs from guest output')
        result['observation_complete'] = (set(actual) == set(case['expect']) and all(
            len(actual[key]) == (len(value) if isinstance(value, list) else 1)
            for key, value in case['expect'].items()) and not re.search(
                r'^(UNRESOLVED|EVIDENCE_INCOMPLETE|BLOCKED|trap )', log, re.M))
        result['differences'] = differences(case['expect'], actual)
        measure_approximation(
            case, actual, result, root=root,
            readback_complete=measurement_readback_complete(case, actual, log))
        boundary = result['boundary']
        required_readback = {key for key in case['expect'] if re.fullmatch(r'm\d+', key)
                             or key in case.get('buffers', {})}
        if 'rd' in abi and f'a{case["fields"]["rd"]-10}' in case['expect']:
            required_readback.add(f'a{case["fields"]["rd"]-10}')
        input_ok = (result['input_dataflow']['status'] == 'VERIFIED'
                    and boundary['initial_verified'] and required_readback <= traced.keys()
                    and not result.get('acc_readback_missing')
                    and not result.get('boundary_readback_mismatch'))
        result['dataflow_verified'] = bool(input_ok
                                           and (result['observation_complete']
                                                or result.get('approximation', {}).get(
                                                    'numeric_observation_complete'))
                                           and result['target_executions'] == 1
                                           and not boundary['missing']
                                           and not boundary.get('observer_differences'))
        # Distinguish target boundary from the caller's restored logical registers.
        # The final readback remains a separate assertion of wrapper correctness.
        result['native_state_scope'] = {
            'scope': 'primary_probe',
            'observation_scope': 'primary_probe',
            'primary_elf_sha256': sha(path / 'program.elf'),
            'primary_target_pc': result['pc'],
            'target_word': result['word'],
            'target_fields': abi,
            'target_trace_line': result['trace_line'],
            'target_executions': result['target_executions'],
            'probe_path_verified': result['probe_path_verified'],
            'target_state_preservation': (boundary['status'] if result['dataflow_verified']
                                          else 'NOT_OBSERVED'),
            'observed_assertions': sorted(actual),
            'state_before': boundary['before'], 'state_after': boundary['after'],
            'memory_transactions': boundary['memory_transactions'],
            'physical_register_scope': 'ABI operands; fixed-register coverage remains Direct',
            'primary_physical_state_verified': False,
            'non_target_acc_data': 'NOT_OBSERVED',
            'non_target_m_data': 'NOT_OBSERVED',
            'all_slots_independently_trace_bound': False}
        result['state_differences'] = [dict(name=key, **diff)
                                       for key, diff in boundary['state_differences'].items()]
        result['target_dataflow'] = ('VERIFIED' if result['dataflow_verified'] else 'NOT_OBSERVED')
        if not result['dataflow_verified']:
            raise ValueError('Special leaf initialization or readback not established')
        if any(d.get('name', '').endswith('_before') for d in result['differences']):
            result['dataflow_verified'] = False
            raise ValueError('Special leaf initial state differs')
        if boundary['before'].get('amestatus') == 0 and boundary['after'].get('amestatus') == 1:
            result['unsupported_type_observed'] = True
            # UN itself is the allowed change on rejection. Keep the ordinary
            # oracle separate from the actually observed preservation verdict.
            violations = [d for d in result['state_differences'] if d['name'] != 'amestatus']
            result['type_rejection'] = {'status': (
                'VIOLATION' if violations and boundary['rejection_complete'] else
                'PRESERVED' if boundary['rejection_complete'] else 'NOT_OBSERVED'),
                'differences': violations, 'support': 'NOT_ESTABLISHED'}
            result['rejection_input_dataflow_verified'] = bool(input_ok)
            if boundary['rejection_complete']:
                result['raw_differences'] = result['differences']
                result['differences'] = []
                result['state_differences'] = violations
            raise ValueError('Unexpected UN; operation/type acceptance not established')
        # The original C checker emits the first failing word for each array
        # and a separate XLEN assertion for each scalar.
        checkpoint = 'numeric_assertion'
        assertions = []
        for diff in result['differences']:
            if 'index' not in diff:
                continue
            name = diff['name']
            if isinstance(case['expect'][name], list):
                name += f'[{diff["index"]}]'
                want, got = (f'0x{diff[key]:08x}' for key in ('expected', 'actual'))
            else:
                want, got = (hex(diff[key]) for key in ('expected', 'actual'))
            assertions.append(f'FAIL {name} expected={want} actual={got}')
        result['numeric_assertion_verified'] = bool(rc == 1 and any(
            assertion in log.splitlines() for assertion in assertions))
        approximation = result.get('approximation', {})
        result['measurement_anomaly_verified'] = bool(
            result['dataflow_verified'] and rc in (0, 1)
            and (approximation.get('nonfinite_indices')
                 or approximation.get('flags_status') == 'FAILED'
                 or (approximation.get('limit_documented')
                     and approximation.get('exceeded_indices')))
            and (rc == 1 or 'PASS case' in log.splitlines()))
        if (result['differences'] or result['state_differences']
                or boundary.get('cleanup_differences') or rc != 0
                or 'PASS case' not in log.splitlines() or re.search(
                r'^(FAIL|UNRESOLVED|EVIDENCE_INCOMPLETE|BLOCKED|trap )', log, re.M)):
            raise ValueError('Special leaf assertion or execution differs')
        if case.get('approximation'):
            result['measurement_complete'] = bool(result['observation_complete'])
        if boundary.get('pending_state'):
            result['reason'] = ('State contract not established: '
                                + ', '.join(result['boundary']['pending_state']))
        elif (case.get('approximation') and (
                result['approximation']['precision_status'] != 'WITHIN_DOCUMENTED_LIMIT'
                or result['approximation']['flags_status'] != 'VERIFIED')):
            result['reason'] = ('Missing applicable finite accuracy or flag contract: '
                                + case['instruction'] + ' / ' + str(case.get('types', {})))
        elif not result['observation_complete']:
            result['reason'] = 'Complete guest observation not established'
        elif not primary_state_verified(result['native_state_scope']):
            result['native_state_scope']['registered_assertions_passed'] = True
            result['reason'] = 'Complete primary physical state not observed'
        else:
            result.update(status='PASS_NATIVE', reason='All original assertions passed')
    except (ValueError, OSError, KeyError, TypeError, struct.error, IndexError) as exc:
        result['verification_stage'] = checkpoint
        result['reason'] = str(exc)
    return result


def trace_matrix(line):
    # The locked tracer prints the maximum-size register image (16 rows);
    # only the first four rows are active at AMENLEN=4, AMEUDSZ=32.
    data = re.search(r'\bD=\{((?:\[[0-9a-f_]+\],?)+)\}', line, re.I)
    if not data:
        raise ValueError('Bridge matrix trace data missing or malformed')
    blocks = [block.split('_') for block in re.findall(r'\[([0-9a-f_]+)\]', data[1], re.I)]
    if len(blocks) not in (4, 16) or any(
            len(block) != 4 or any(len(word) != 8 for word in block)
            for block in blocks):
        raise ValueError('Bridge trace matrix shape differs')
    return [int.from_bytes(bytes.fromhex(word), 'little')
            for block in blocks[:4] for word in block]


def scalar_trace_values(path, requests, *, direct=False, root=ROOT,
                        trap_boundary=None):
    """Read the last observed integer write before the real target, not its input design."""
    requested = set(requests)
    if not requested:
        return {}
    registers = {reg for _, reg in requested}
    candidates, encodings, trace_names = {}, set(), {}
    rows = list(encoding_rows(root).values())
    integer_ops = {0x03, 0x13, 0x17, 0x1b, 0x33, 0x37, 0x3b,
                   0x67, 0x6f}
    no_gpr_ops = {0x07, 0x0f, 0x23, 0x27, 0x63}
    elf = (path / ('probe.elf' if direct else 'program.elf')).read_bytes()
    for line in read(path / ('probe.dis' if direct else 'program.dis')).splitlines():
        parsed = parse_disassembly_line(line)
        if parsed is None:
            continue
        address = parsed['address']
        raw_bytes = instruction_bytes(elf, address, parsed['bytes'])
        word = f'{int.from_bytes(raw_bytes, "little"):0{len(raw_bytes) * 2}x}'
        raw = int(word, 16)
        if address in encodings:
            raise ValueError('Duplicate instruction address in disassembly')
        encodings.add(address)
        rd, supported = None, False
        unknown = False
        ame = None
        if len(word) == 8:
            ame = (next((row for row in rows
                         if raw & int(row['mask'], 0) == int(row['value'], 0)), None)
                   if raw & 0x7f == 0x2b else None)
            if ame is not None:
                fields = dict(part.split('@') for part in ame['fields'].split())
                if 'rd' in fields:
                    rd, supported = (raw >> int(fields['rd'])) & 31, True
            elif raw & 0x7f in integer_ops or (raw & 0x7f == 0x73 and raw & 0x7000):
                rd, supported = (raw >> 7) & 31, True
            elif raw & 0x7f == 0x2f:
                # Atomic trace data need not identify the returned GPR value.
                rd = (raw >> 7) & 31
            elif raw & 0x7f in no_gpr_ops:
                pass
            else:
                # Unclassified instructions may have implicit integer destinations.
                unknown = True
        elif len(word) == 4:
            quadrant, funct = raw & 3, raw >> 13
            if quadrant == 0 and funct in (0, 2, 3):
                rd, supported = 8 + ((raw >> 2) & 7), True
            elif quadrant == 1 and funct in (0, 1, 2, 3):
                rd, supported = (raw >> 7) & 31, True
            elif quadrant == 1 and funct == 4:
                rd, supported = 8 + ((raw >> 7) & 7), True
            elif quadrant == 2 and funct in (0, 2, 3):
                rd, supported = (raw >> 7) & 31, True
            elif quadrant == 2 and funct == 4:
                if (raw >> 2) & 31:
                    rd, supported = (raw >> 7) & 31, True
                elif raw & 0x1000 and (raw >> 7) & 31:
                    rd, supported = 1, True
            else:
                # Other standard compressed memory stores and branches do not write GPRs.
                unknown = (quadrant, funct) not in {
                    (0, 1), (0, 5), (0, 6), (0, 7), (1, 5), (1, 6), (1, 7),
                    (2, 1), (2, 5), (2, 6), (2, 7)}
        accepted = trace_instruction_names(
            raw_bytes, ame['instruction'] if ame is not None else None)
        if accepted:
            trace_names[address] = accepted
        else:
            supported = False
        if unknown:
            candidates[address] = (registers - {0}, False)
        elif rd in registers and rd:
            candidates[address] = ({rd}, supported)
    result, current = {}, {0: {'actual': 0, 'source': 'architectural zero register'}}
    by_pc = {}
    for pc, reg in requested:
        by_pc.setdefault(pc, set()).add(reg)
    for address, dynamic_name, line in trace_records(path / 'm5out/exec.log'):
        if address not in encodings:
            current = {0: current[0]}
        if address in trace_names and dynamic_name not in trace_names[address]:
            raise ValueError('Trace mnemonic differs from ELF: ' + hex(address))
        if 'FAULTING' in line.upper():
            # The pre-state of an expected trap can be observed, but the
            # faulting instruction cannot contribute a committed write.
            for reg in by_pc.get(address, ()):
                key = (address, reg)
                result[key] = ({} if key in result or address not in trace_names
                               else current.get(reg, {}))
            current = {0: current[0]}
            continue
        for reg in by_pc.get(address, ()):
            key = (address, reg)
            result[key] = ({} if key in result or address not in trace_names
                           else current.get(reg, {}))
        if address in candidates:
            written, supported = candidates[address]
            values = re.findall(r'\bD=0x([0-9a-f]+)\b', line, re.I)
            for register in written:
                current[register] = ({'actual': int(values[0], 16),
                                      'write_pc': hex(address), 'trace_line': line.strip()}
                                     if supported and address in trace_names
                                     and len(values) == 1 and len(values[0]) <= 16 else {})
        if trap_boundary is not None and address == trap_boundary[0]:
            target = trap_boundary[1]
            for reg in by_pc.get(target, ()):
                key = (target, reg)
                result[key] = ({} if key in result or address not in trace_names
                               else current.get(reg, {}))
    return result


def native_scalar_trace(path, target_pc, register, *, direct=False, root=ROOT):
    return scalar_trace_values(path, [(target_pc, register)], direct=direct, root=root).get(
        (target_pc, register), {})

def bridge_dataflow(path, pc, fields, inputs, *, root=ROOT,
                    function='ztt_mma_i32_4x4', instruction='mmulacc.2d', case=None, details=None,
                    rejected=False, trap=False, trap_prefix_end=None):
    """Check the fixed adapter's actual loads, accumulator seed and readback."""
    if inputs is None:
        raise ValueError('Bridge input matrices unavailable')
    rows = encoding_rows(root)
    names = ('mls.rm', 'mmov.a.m', 'mmov.m.a', 'mss.rm', instruction,
             'msettyp', 'asettyp')
    mnemonics = {f'ztt_{name.replace(".", "_")}': name for name in names}
    pattern = re.compile(r'\b(0x[0-9a-f]+)\s+@' + re.escape(function) + r'(?:\+[^\s]+)?'
                         r'\s*:\s*(ztt_[a-z0-9_]+)\b', re.I)
    m, acc = {}, {}
    elf = (path / 'program.elf').read_bytes()
    reached = stored = False
    result_words = None
    result_reg = None
    setters, loads, acc_seeds = {}, {}, {}
    acquired = released = False

    accumulator = 'acc' in fields

    def path_failure(reason, address, mnemonic, line):
        evidence = details.setdefault('input_dataflow', {
            'scope': 'primary target operand writes in Exec trace'})
        evidence['status'] = 'FAILED'
        evidence['path_failure'] = {
            'reason': reason, 'pc': hex(address), 'mnemonic': mnemonic,
            'trace_line': line.strip()}
        raise ValueError(reason)

    def transaction_address(line):
        matches = re.findall(r'\bA=0x([0-9a-f]+)\b', line, re.I)
        return int(matches[0], 16) if len(matches) == 1 else None

    def check_inputs():
        old = acc.get(fields['acc']) if accumulator else m.get(fields['md'])
        if 'rs1' in fields:
            if case is None:
                raise ValueError('Native scalar case unavailable')
            source = f"m{case['fields']['ms2']}"
            expected = [[v & 0xffffffff for v in inputs[k]] for k in (source, 'm2')]
            observed = [m.get(fields['ms2']), old]
        elif 'ms1' not in fields and 'ms2' not in fields:
            expected = [[v & 0xffffffff for v in inputs['m2']]]
            observed = [old]
        elif 'ms2' not in fields:
            source = f"m{case['fields']['ms1']}"
            expected = [[v & 0xffffffff for v in inputs[k]] for k in (source, 'm2')]
            observed = [m.get(fields['ms1']), old]
        else:
            expected = [[v & 0xffffffff for v in inputs[k]]
                        for k in ('m0', 'm1', 'm2')]
            observed = [m.get(fields['ms1']), m.get(fields['ms2']), old]
        if details is not None:
            roles = [(role, f'm{fields[role]}')
                     for role in ('ms1', 'ms2') if role in fields]
            roles.append(('old_destination', f'acc{fields["acc"]}' if accumulator
                          else f'm{fields["md"]}'))
            details['input_dataflow'] = {
                'status': ('FAILED' if observed != expected and
                           all(value is not None for value in observed)
                           else 'NOT_OBSERVED'),
                'scope': 'primary target operand writes in Exec trace',
                'physical_slots': dict(roles),
                'actual': {role: got for (role, _), got in zip(roles, observed)},
                'mismatches': {role: {'expected': want, 'actual': got}
                               for (role, _), want, got in zip(roles, expected, observed)
                               if got is not None and got != want}}
            if case is not None:
                from .reference.datatype import descriptor_bits

                # Check the actual setter operands, not a descriptor copied
                # from the requested case. Retain the original seed load
                # even if its physical M slot is later reused.
                type_requests, load_requests = {}, {}
                for role, physical in roles:
                    logical = (f'acc{case["fields"]["acc"]}' if accumulator
                               and role == 'old_destination' else
                               f'm{case["fields"]["md" if role == "old_destination" else role]}')
                    type_requests[role] = {
                        'request': setters.get(physical),
                        'expected': descriptor_bits(case['types'][logical])}
                    if physical.startswith('m'):
                        load_requests[role] = loads.get(physical)
                if accumulator:
                    seed = acc_seeds.get(fields['acc'], {})
                    type_requests['accumulator_seed_source'] = {
                        'request': seed.get('setter'),
                        'expected': descriptor_bits(case['types']['m2'])}
                    load_requests['accumulator_seed_source'] = seed.get('load')
                details['descriptor_requests'] = type_requests
                details['load_requests'] = load_requests
        if observed != expected:
            if details is not None and all(value is not None for value in observed):
                details['operand_mismatch'] = {'expected': expected, 'actual': observed}
            raise ValueError('Native source and old destination operands differ')

    for address, dynamic_name, line in trace_records(path / 'm5out/exec.log'):
        if trap_prefix_end is not None:
            if address == trap_prefix_end:
                # The final prefix instruction may itself load an operand.
                prefix_finished = True
            else:
                prefix_finished = False
        else:
            prefix_finished = False
        match = pattern.search(line)
        if details is not None and dynamic_name.startswith('ztt_'):
            # The ordinary checker owns AME around one compiler leaf call.
            # Do not silently discard actual AME events outside that leaf.
            if dynamic_name in ('ztt_ame_acquire', 'ztt_ame_release'):
                name = dynamic_name.removeprefix('ztt_').replace('_', '.')
                row = rows[name]
                word = int.from_bytes(elf_bytes(elf, address, 4, True), 'little')
                if (match or 'FAULTING' in line
                        or word & int(row['mask'], 0) != int(row['value'], 0)):
                    path_failure('Primary ownership trace and ELF disagree',
                                 address, dynamic_name, line)
                if name == 'ame.acquire':
                    owner = re.search(r'\bD=0x([0-9a-f]+)\b', line, re.I)
                    if acquired or released or reached:
                        path_failure('Unexpected Primary acquire',
                                     address, dynamic_name, line)
                    if not owner or not int(owner[1], 16) & 1:
                        raise ValueError('Primary acquire success not observed')
                    acquired = True
                else:
                    if not acquired or released or not stored:
                        path_failure('Unexpected Primary release',
                                     address, dynamic_name, line)
                    released = True
                continue
            if not match or not acquired or released:
                path_failure('AME operation outside owned Primary leaf',
                             address, dynamic_name, line)
            if match[2] not in mnemonics:
                path_failure('Unobserved AME operation in primary leaf',
                             address, dynamic_name, line)
            if stored:
                path_failure('AME operation after Primary result store',
                             address, dynamic_name, line)
            name = mnemonics[match[2]]
            if reached and name not in ('mmov.m.a', 'mss.rm'):
                path_failure('Unexpected AME operation after Primary target',
                             address, dynamic_name, line)
            if not reached and name in ('mmov.m.a', 'mss.rm'):
                path_failure('Unexpected AME readback before Primary target',
                             address, dynamic_name, line)
        if not match or match[2] not in mnemonics:
            if prefix_finished:
                check_inputs()
                return None
            continue
        address = int(match[1], 16)
        name = mnemonics[match[2]]
        if 'FAULTING' in line and not (trap and address == pc):
            raise ValueError('Faulting bridge helper instruction')
        row = rows[name]
        word = int.from_bytes(elf_bytes(elf, address, 4, True), 'little')
        if word & int(row['mask'], 0) != int(row['value'], 0):
            raise ValueError('Bridge helper trace and ELF disagree')
        operands = {k: (word >> int(shift)) & 31 for k, shift in
                    (part.split('@') for part in row['fields'].split())}
        if name == 'msettyp':
            reg = operands['md']
            m.pop(reg, None)
            if details is not None:
                setters[f'm{reg}'] = (address, operands['rs1'])
                loads.pop(f'm{reg}', None)
        elif name == 'asettyp':
            reg = operands['ad']
            acc.pop(reg, None)
            if details is not None:
                setters[f'acc{reg}'] = (address, operands['rs1'])
                acc_seeds.pop(reg, None)
        elif name == 'mls.rm':
            reg = operands['md']
            m[reg] = trace_matrix(line)
            if details is not None:
                loads[f'm{reg}'] = {
                    'request': (address, operands['rs1']),
                    'transaction_address': transaction_address(line),
                    'trace_line': line.strip()}
        elif name == 'mmov.a.m':
            data = trace_matrix(line)
            if m.get(operands['ms']) != data:
                raise ValueError('Bridge accumulator seed differs from source matrix')
            acc[operands['acc']] = data
            if details is not None:
                source_slot = f'm{operands["ms"]}'
                acc_seeds[operands['acc']] = {
                    'setter': setters.get(source_slot), 'load': loads.get(source_slot)}
        elif name == instruction:
            if address != pc or reached or operands != fields:
                raise ValueError('Bridge target identity differs')
            check_inputs()
            reached = True
            if trap:
                return None
            if rejected and 'D={' not in line:
                result_words = None
            else:
                result_words = trace_matrix(line)
            if details is not None:
                details['target_write'] = result_words
            if accumulator:
                acc[fields['acc']] = result_words
            else:
                m[fields['md']] = result_words
                result_reg = fields['md']
        elif name == 'mmov.m.a':
            if details is not None and (
                    not accumulator or operands['acc'] != fields['acc']
                    or result_reg is not None):
                raise ValueError('Primary accumulator readback uses a different result role')
            data = trace_matrix(line)
            if not reached or acc.get(operands['acc']) != data:
                raise ValueError('Bridge accumulator readback differs')
            m[operands['md']] = data
            result_reg = operands['md']
        elif name == 'mss.rm' and reached:
            if details is not None and operands['ms1'] != result_reg:
                raise ValueError('Primary result store uses a different matrix role')
            stored_words = m.get(operands['ms1'])
            if result_words is not None and stored_words != result_words:
                if details is not None and stored_words is not None:
                    details['readback_mismatch'] = {'expected': result_words, 'actual': stored_words}
                raise ValueError('Bridge stored matrix differs from target output')
            if details is not None:
                details['store_pc'] = address
                details['store_register'] = operands['rs1']
                details['store_transaction_address'] = transaction_address(line)
                details['store_trace_line'] = line.strip()
            stored = True
        if prefix_finished:
            check_inputs()
            return None
    if not reached or not stored:
        raise ValueError('Bridge target or readback trace incomplete')
    if details is not None and not (acquired and released):
        raise ValueError('Primary acquire/release trace incomplete')
    return result_words


def native_trap_prefix(path, pc, fields, inputs, case, instruction, root):
    """Check the executed leaf prefix; a trap has no required output readback."""
    from .probe import native_observation
    from .reference.datatype import descriptor_bits

    _, _, _, original, target_label = native_observation(path, instruction, root)
    function = 'ame_matmul' if instruction.endswith('.2d') else 'ame_elementwise'
    data = (path / 'program.elf').read_bytes()
    start = elf_symbols(data)[function]
    address = start
    prefix = []
    for label, raw in original.items():
        prefix.append(address)
        if label == target_label:
            break
        address += len(raw) // 2
    if address != pc:
        raise ValueError('Trap target does not match linked leaf prefix')
    end = start + sum(len(raw) // 2 for raw in original.values())

    rows = encoding_rows(root)
    setters = {}
    initial_csrs = {}
    acquired = False
    acquisitions = 0
    reached = False
    executed = []
    # Only read actual trace values, never fill in missing values from the case.
    for address, dynamic_name, line in trace_records(path / 'm5out/exec.log'):
        if start <= address < end:
            executed.append(address)
        if address == pc:
            reached = True
            continue
        if reached:
            continue
        if acquired and 'FAULTING' in line:
            raise ValueError('Fault before the native target')
        if executed == prefix[:-1] and not start <= address < end:
            continue
        if start <= address < pc:
            if 'FAULTING' in line:
                raise ValueError('Fault in target initialization prefix')
            raw = int.from_bytes(elf_bytes(data, address, 2, True), 'little')
            if raw & 3 != 3:
                continue
            word = int.from_bytes(elf_bytes(data, address, 4, True), 'little')
            for name, role in (('msettyp', 'md'), ('asettyp', 'ad')):
                row = rows[name]
                if word & int(row['mask'], 0) == int(row['value'], 0):
                    operands = {key: (word >> int(shift)) & 31 for key, shift in
                                (part.split('@') for part in row['fields'].split())}
                    setters[(name, operands[role])] = (address, operands['rs1'])
        if re.search(r':\s*ztt_ame_(?:acquire|release)\b', line):
            name = 'ame.acquire' if 'ztt_ame_acquire' in line else 'ame.release'
            row = rows[name]
            word = int.from_bytes(elf_bytes(data, address, 4, True), 'little')
            if word & int(row['mask'], 0) != int(row['value'], 0):
                raise ValueError('Ownership trace and ELF disagree')
            value = re.search(r'\bD=0x([0-9a-f]+)\b', line, re.I)
            acquisitions += int(name == 'ame.acquire')
            acquired = bool(name == 'ame.acquire' and value
                            and int(value[1], 16) & 1 and 'FAULTING' not in line)
            initial_csrs.clear()
        if not acquired or not re.search(r':\s*csr\w*\b', line):
            continue
        word = int.from_bytes(elf_bytes(data, address, 4, True), 'little')
        csr, funct, source = word >> 20, (word >> 12) & 7, (word >> 15) & 31
        if word & 0x7f != 0x73 or csr not in (0x800, 0xcc4, 0xcc5, 0xcc2, 1):
            continue
        if dynamic_name not in trace_instruction_names(word.to_bytes(4, 'little')):
            raise ValueError('CSR trace mnemonic differs from ELF')
        if funct in (2, 3) and source == 0 and (word >> 7) & 31:
            value = re.search(r'\bD=0x([0-9a-f]+)\b', line, re.I)
            initial_csrs[csr] = (int(value[1], 16) if value
                                 and 'FAULTING' not in line else None)
        elif funct in (1, 5) or source:
            initial_csrs.pop(csr, None)
    missing_target = bool(prefix[:-1]) and executed == prefix[:-1]
    if not acquired or acquisitions != 1 or (executed != prefix and not missing_target):
        raise ValueError('Native acquire or executed leaf prefix not established')
    want_csrs = {0x800: 0, 0xcc4: case.get('csrs', {}).get('amefflags', 0),
                 0xcc5: case.get('csrs', {}).get('amexsat', 0)}
    if 'amestype' in case.get('csrs', {}):
        want_csrs[0xcc2] = int(case['csrs']['amestype'], 0)
    if 'fflags' in case.get('state_probe', {}):
        want_csrs[1] = case['state_probe']['fflags']
    if any(initial_csrs.get(key) != value for key, value in want_csrs.items()):
        raise ValueError('Native caller initial CSR values not established')

    # The original leaf has no calls/branches; check its descriptor operands
    # and actual typed loads/accumulator seed before judging the fault.
    expected_types = {('msettyp', fields[role]): descriptor_bits(
        case['types'][f'm{case["fields"][role]}'])
        for role in ('ms1', 'ms2', 'md') if role in fields}
    if 'acc' in fields:
        expected_types[('asettyp', fields['acc'])] = descriptor_bits(case['types']['acc0'])
    if not expected_types.keys() <= setters.keys():
        raise ValueError('Native target descriptor setup missing')
    requests = [setters[key] for key in expected_types]
    if 'rs1' in fields:
        requests.append((pc, fields['rs1']))
    boundary = (prefix[-2], pc) if missing_target else None
    values = scalar_trace_values(path, requests, root=root, trap_boundary=boundary)
    if any(values.get(setters[key], {}).get('actual') != value
           for key, value in expected_types.items()):
        raise ValueError('Native target descriptor operands differ or are missing')
    if 'rs1' in fields and values.get((pc, fields['rs1']), {}).get('actual') != (
            case['registers']['a0'] & ((1 << 64) - 1)):
        raise ValueError('Native target scalar operand differs or is missing')
    bridge_dataflow(path, pc, fields, inputs, root=root, function=function,
                    instruction=instruction, case=case, trap=True,
                    trap_prefix_end=prefix[-2] if missing_target else None)
    return {'scope': 'caller_csr_and_executed_leaf_prefix',
            'caller_csrs': {hex(key): initial_csrs[key] for key in want_csrs},
            'descriptor_operands': {f'{name}:{reg}': value
                                    for (name, reg), value in expected_types.items()},
            'prefix_pcs': [hex(value) for value in executed],
            'target_trace_observed': not missing_target}


def bridge_evidence(path, expected, stage, instruction, *, root=ROOT, inputs=None,
                    native=False, case=None):
    if native:
        from .reference.integer import interpret
        expected = [interpret(value, 32, True) for value in expected]
    result = {'status': 'NOT_RUN' if 'simulate' not in stage else 'OBLIGATION_FAILED',
              'stage': stage, 'route': 'BUDDY_NATIVE' if native else 'OFFICIAL_BRIDGE'}
    checkpoint = 'simulate'
    try:
        if 'simulate' not in stage:
            raise ValueError('Bridge simulator not run')
        actual_profile(path, require_readback=native, case=case)
        checkpoint = 'target_binding'
        pcs = read(path / 'target-pc.txt').split()
        if len(pcs) != 1:
            raise ValueError('Expected one target PC')
        pc = int(pcs[0], 16)
        word = elf_word(path / 'program.elf', pc)
        row = encoding_rows(root)[instruction]
        if word & int(row['mask'], 0) != int(row['value'], 0):
            raise ValueError('Bridge machine word does not match target instruction')
        line = trace_match(path / 'm5out/exec.log', pc,
                           'ztt_' + instruction.replace('.', '_'))
        fields = {name: (word >> int(shift)) & 31 for name, shift in
                  (entry.split('@') for entry in row['fields'].split())}
        result.update(pc=hex(pc), word=f'0x{word:08x}', trace_line=line,
                      operands=fields, expected=expected)
        checkpoint = 'guest_assertion'
        log = read(path / 'run.log')
        exit_record = (f'gem5_exit={stage["simulate"]}' in log.splitlines()
                       if native else 'gem5_exit=' in log and 'case_exit=' in log)
        if not (exit_record and '--debug-flags=Exec' in log
                and 'gem5 exit: semi:ADP_Stopped_ApplicationExit' in log):
            raise ValueError('Bridge simulator exit or trace option not verified')
        result['guest_exit_verified'] = True
        checkpoint = 'target_execution'
        trap = guest_trap(log, stage['simulate'], bridge=True)
        if trap:
            if trap['pc'] != hex(pc):
                raise ValueError('Bridge trap occurred outside target PC')
            result['unexpected_target_trap'] = trap
            result['trap_preconditions_verified'] = False
            if native and case is not None:
                result['trap_prefix'] = native_trap_prefix(
                    path, pc, fields, inputs, case, instruction, root)
                result['trap_preconditions_verified'] = True
            raise ValueError('Unexpected trap at bridge target')
        if not line or 'FAULTING' in line:
            raise ValueError('Normal target instruction trace missing or faulting')
        checkpoint = 'writeback'
        result['guard_failure'] = 'FAIL output guard' in log.splitlines()
        actual = [int(x) for x in read(path / 'actual.txt').split()]
        result['actual'] = actual
        logged = [int(x) for row in log.splitlines() if row.startswith('OUTPUT_C ')
                  for x in row.split()[1:]]
        outputs_match = actual == logged and len(actual) == len(expected) == 16
        result['guard_assertion_verified'] = bool(
            result['guard_failure'] and stage['simulate'] == 1 and outputs_match
            and log.splitlines().count('FAIL output guard') == 1)
        result['differences'] = [
            {'index': i, 'expected': want, 'actual': got}
            for i, (want, got) in enumerate(zip(expected, actual)) if want != got
        ] if outputs_match else []
        # The checker assertion is a partial numeric observation, not proof
        # of valid input roles, target state, or a confirmed component defect.
        if result['differences']:
            first = result['differences'][0]
            i = first['index']
            assertion = (f'FAIL C[{i // 4},{i % 4}] expected={first["expected"]} '
                         f'actual={first["actual"]}')
            result['numeric_assertion_verified'] = (
                stage['simulate'] == 1 and assertion in log.splitlines()
                and not re.search(r'^(BLOCKED|TRAP|FAIL output guard)', log, re.M))
        rejected = (native and 'md' in fields and stage['simulate'] == 2
                    and 'BLOCKED native state' in log.splitlines()
                    and 'NATIVE_STATE before=0 after=1 owner=0' in log.splitlines())
        checkpoint = 'input_state'
        if native or instruction == 'mmulacc.2d':
            function = ('ame_matmul' if instruction.endswith('.2d')
                        else 'ame_elementwise') if native else 'ztt_mma_i32_4x4'
            details = {}
            try:
                observed = bridge_dataflow(
                    path, pc, fields, inputs, root=root, function=function,
                    instruction=instruction, case=case, details=details if native else None,
                    rejected=rejected)
            finally:
                if ('input_dataflow' in details
                        and details.get('target_write') is not None):
                    details['input_dataflow']['target_write'] = details['target_write']
                result.update({key: details[key] for key in (
                    'operand_mismatch', 'readback_mismatch', 'input_dataflow')
                    if key in details})
            if observed is not None and observed != [v & 0xffffffff for v in actual]:
                if native and len(actual) == 16:
                    result['readback_mismatch'] = {'expected': observed,
                                                   'actual': [v & 0xffffffff for v in actual]}
                if not native:
                    raise ValueError('Bridge target trace and final output disagree')
            result['matrix_dataflow_verified'] = observed is not None
            if observed is None:
                result['target_write_observed'] = False
            if native:
                requests = [(details['store_pc'], details['store_register'])]
                if 'rs1' in fields:
                    requests.append((pc, fields['rs1']))
                type_requests = details.get('descriptor_requests', {})
                load_requests = details.get('load_requests', {})
                requests.extend(entry['request'] for entry in type_requests.values()
                                if entry['request'] is not None)
                requests.extend(entry['request'] for entry in load_requests.values()
                                if entry is not None)
                values = scalar_trace_values(path, requests, root=root)
                input_dataflow = result['input_dataflow']
                descriptors = {}
                for key, entry in type_requests.items():
                    descriptors[key] = {
                        'expected': entry['expected'],
                        **values.get(entry['request'], {})}
                input_dataflow['descriptor_operands'] = descriptors
                transactions = {}
                for key, entry in load_requests.items():
                    if entry is None:
                        transactions[key] = {'status': 'NOT_OBSERVED'}
                        continue
                    pointer = values.get(entry['request'], {})
                    address = entry['transaction_address']
                    actual_pointer = pointer.get('actual')
                    caller = re.findall(
                        r'^NATIVE_INPUT_ADDRESS ' + re.escape(key) +
                        r' 0x([0-9a-f]+)$', log, re.M)
                    expected_address = int(caller[0], 16) if len(caller) == 1 else None
                    transactions[key] = {
                        'expected': expected_address, 'pointer': pointer,
                        'transaction_address': address, 'trace_line': entry['trace_line'],
                        'status': ('VERIFIED' if expected_address is not None and
                                   address == actual_pointer == expected_address else
                                   'FAILED' if expected_address is not None and any(
                                       value is not None and value != expected_address
                                       for value in (address, actual_pointer))
                                   else 'NOT_OBSERVED')}
                input_dataflow['load_transactions'] = transactions
                descriptor_failed = any(
                    value.get('actual') is not None and
                    value['actual'] != value.get('expected')
                    for value in descriptors.values())
                transaction_failed = any(
                    value['status'] == 'FAILED' for value in transactions.values())
                if descriptor_failed or transaction_failed:
                    input_dataflow['status'] = 'FAILED'
                    raise ValueError('Primary descriptor or load transaction differs')
                if (not all(value.get('actual') is not None
                            for value in descriptors.values())
                        or any(value['status'] != 'VERIFIED'
                               for value in transactions.values())):
                    raise ValueError('Primary descriptor or load transaction not observed')
                input_dataflow['status'] = 'VERIFIED'
            if native and 'rs1' in fields:
                scalar = values.get((pc, fields['rs1']), {})
                want = case['registers']['a0'] & ((1 << 64) - 1)
                result['scalar_operand'] = {'expected': want, **scalar}
                checkpoint = 'input_state'
                if scalar.get('actual') != want:
                    raise ValueError('Native target scalar value not established or differs')
            checkpoint = 'writeback'
            if native:
                addresses = re.findall(r'^NATIVE_OUTPUT_ADDRESS 0x([0-9a-f]+)$', log, re.M)
                pointer = values.get((details['store_pc'], details['store_register']), {})
                address = int(addresses[0], 16) if len(addresses) == 1 else None
                got = pointer.get('actual')
                transaction = details['store_transaction_address']
                result['writeback_address'] = {
                    'expected': address, **pointer,
                    'transaction_address': transaction,
                    'transaction_trace_line': details['store_trace_line'],
                    'status': ('VERIFIED' if address is not None and
                               got == transaction == address else
                               'FAILED' if address is not None and any(
                                   value is not None and value != address
                                   for value in (got, transaction)) else 'NOT_OBSERVED')}
            result['dataflow_verified'] = bool(
                observed is not None and not result.get('readback_mismatch')
                and observed == [value & 0xffffffff for value in actual])
            if result.get('writeback_address', {}).get('status') == 'FAILED':
                raise ValueError('Native result store address differs from caller buffer')
            if observed is not None and observed != [value & 0xffffffff for value in actual]:
                raise ValueError('Bridge target trace and final output disagree')
            if rejected and observed is None:
                result['rejection_input_dataflow_verified'] = True
        checkpoint = 'guest_assertion'
        cleanup_failed = (native and stage['simulate'] == 2
                          and 'NATIVE_STATE before=0 after=0 owner=1' in log.splitlines())
        blockers = [entry for entry in log.splitlines()
                    if re.match(r'^(BLOCKED|TRAP|FAIL output guard)', entry)]
        result['observation_complete'] = bool(
            line and outputs_match
            and (not blockers or ((rejected or cleanup_failed)
                                  and blockers == ['BLOCKED native state'])))
        if (stage['simulate'] != 0 or not result['observation_complete']
                or (native and (not result.get('dataflow_verified') or
                    result.get('writeback_address', {}).get('status') != 'VERIFIED'))
                or result['differences']
                or not re.search(r'^PASS all 16 values;', log, re.M)
                or re.search(r'^(FAIL|BLOCKED|TRAP)', log, re.M)):
            raise ValueError('Bridge execution or assertion evidence differs')
        result['status'] = 'PASS_NATIVE' if native else 'PASS_BRIDGE_ONLY'
    except (ValueError, OSError, KeyError, struct.error, IndexError) as exc:
        result['verification_stage'] = checkpoint
        result['reason'] = str(exc)
    return result


def actual_profile(path, *, require_readback=True, scalar=False, case=None,
                   profile_differences=None):
    """Check the recorded simulator configuration and actual guest CSR readback."""
    config = load(path / ('native-scalar-m5out/config.json' if scalar else 'm5out/config.json'))
    system = config['system']
    cpu = system['cpu']
    ranges = [tuple(int(value, 0) for value in region.split(':'))
              for region in system['mem_ranges']]
    if (cpu['type'] != 'BaseMinorCPU'
            or sum(end - start for start, end in ranges) != 128 * 1024 * 1024
            or not cpu['isa']
            or any(isa['type'] != 'RiscvISA' or isa['ame_backend_state'] != 'available'
                   for isa in cpu['isa'])):
        raise ValueError('Actual simulator profile differs from the fixed profile')
    required = {'M', 'A', 'F', 'D', 'C', 'Zicsr', 'Zifencei'}
    for isa in cpu['isa']:
        profile = isa.get('riscv_profile', '')
        reported = set(isa.get('reported_extensions', []))
        # gem5 dumps config.json before getCCParams fills reported_extensions.
        # The fixed upstream RVA/RVB supervisor profiles include RV64GC.
        configured = profile in ('RVA20S64', 'RVA22S64', 'RVA23S64', 'RVB23S64')
        if not profile.endswith(('U64', 'S64')) or not (
                required <= reported if reported else configured):
            raise ValueError('Actual RISC-V configuration does not establish RV64GC')
    if case and case['instruction'] in ('mldexp.ew.x', 'mldexpacc.ew.x'):
        observed = [isa.get('ame_max_int_dtype') for isa in cpu['isa']]
        if any(value != 0x40000080 for value in observed):
            raise ValueError('Fixed exponent AME_MAX_INT_DTYPE: expected 0x40000080 '
                             f'(signed 128-bit); observed {observed}')
    # AME dimensions are architectural CSRs, not necessarily config.json parameters.
    # Use the actual initial guest readback on all current Direct and Native routes.
    matches = re.findall(r'^N=(\d+) UDS=(\d+) owner=(\d+) MS=(\d+)$',
                         read(path / ('native-scalar-run.log' if scalar else 'run.log')), re.M)
    if require_readback or matches:
        if len(matches) != 1:
            raise ValueError('Guest initial amenlen/ameudsz/owner/MS sample missing or ambiguous')
        names = ('amenlen', 'ameudsz', 'ameown', 'MS')
        actual = dict(zip(names, map(int, matches[0])))
        expected = {'amenlen': 4, 'ameudsz': 32, 'ameown': 0, 'MS': [1, 2, 3]}
        mismatches = [
            {'name': key, 'expected': expected[key], 'actual': actual[key]}
            for key in names
            if (actual[key] not in expected[key] if key == 'MS'
                else actual[key] != expected[key])]
        if mismatches:
            if profile_differences is not None:
                profile_differences.extend(mismatches)
            raise ValueError('Guest initial profile differs: ' + ', '.join(
                f"{x['name']} expected {x['expected']}, actual {x['actual']}"
                for x in mismatches))
    return config


def comparable_profile(path, *, require_readback=True):
    config = actual_profile(path, require_readback=require_readback)
    workload = config['system']['workload']
    # The recorded simulator command identifies the only interchangeable ELF path.
    command = read(path / 'run.log').partition('\n')[0]
    args = shlex.split(command.removeprefix('$ '))
    target = []
    if '--cmd' in args:
        index = args.index('--cmd') + 1
        if index < len(args):
            target = shlex.split(args[index])
    if (len(target) != 1 or not Path(target[0]).is_absolute()
            or Path(target[0]).name not in ('program.elf', 'probe.elf')
            or not (path / Path(target[0]).name).is_file()):
        return config
    elf = target[0]
    marker = '<executed-elf>'
    if workload.get('bootloader') == elf:
        workload['bootloader'] = marker
    elif isinstance(workload.get('bootloader'), list):
        workload['bootloader'] = [marker if value == elf else value
                                  for value in workload['bootloader']]
    semihosting = workload.get('semihosting', {})
    cmd_line = semihosting.get('cmd_line')
    if isinstance(cmd_line, str):
        words = shlex.split(cmd_line)
        if words and words[0] == elf:
            semihosting['cmd_line'] = shlex.join([marker, *words[1:]])
    elif isinstance(cmd_line, list) and cmd_line and cmd_line[0] == elf:
        semihosting['cmd_line'] = [marker, *cmd_line[1:]]
    return config


def paired_profile(direct, native, *, readback=(True, True)):
    """Compare recorded gem5 configurations, excluding only ELF paths."""
    return comparable_profile(direct, require_readback=readback[0]) == comparable_profile(
        native, require_readback=readback[1])


def native_observation_evidence(primary, case, instruction, result, *, root=ROOT):
    """Verify the separate readback ELF, retaining its scope and actual differences."""
    from .probe import native_observation

    state = {'target_state_preservation': 'NOT_OBSERVED',
             'observation_scope': 'separate_elf_copied_kernel',
             'slot_evidence': 'guest_buffer_with_verified_kernel_path',
             'all_slots_independently_trace_bound': False,
             'primary_physical_state_verified': False,
             'non_target_acc_data': 'NOT_OBSERVED',
             'non_target_m_data': 'NOT_OBSERVED'}
    observation = primary.parent / 'observation'
    evidence = observation / 'evidence'
    try:
        error = observation / 'framework-error.txt'
        if error.is_file():
            raise ValueError(read(error).strip())
        assembly, layout, fields, original, target_label = native_observation(
            primary, instruction, root)
        if read(observation / 'observe.S') != assembly:
            raise ValueError('Observation source differs from primary ELF')
        for name in ('assemble', 'checker', 'build', 'disassemble', 'simulate'):
            log = read(observation / (name + '.log'))
            exits = re.findall(r'^\[exit=(-?\d+)\]$', log, re.M)
            if len(exits) != 1 or (name != 'simulate' and exits != ['0']):
                raise ValueError('Observation stage incomplete: ' + name)
            if name == 'simulate':
                rc = int(exits[0])
                if rc not in (0, 1, 2):
                    raise ValueError('Observation guest did not complete normally')
        build_args = shlex.split(read(observation / 'build.log').splitlines()[0][2:])
        for suffix in ('/ame/evidence/crt0.o', '/ame/evidence/runtime.o',
                       '/observation/observe.o', '/observation/check.o'):
            if sum(arg.endswith(suffix) for arg in build_args) != 1:
                raise ValueError('Observation link inputs differ: ' + suffix)
        checker_args = shlex.split(read(observation / 'checker.log').splitlines()[0][2:])
        if ('-DR4_OBSERVE' not in checker_args or not any(
                arg.endswith('/ame/evidence/check.c') for arg in checker_args)):
            raise ValueError('Observation checker compile command differs')
        if not paired_profile(primary, evidence):
            raise ValueError('Observation simulator profile differs')
        data = (evidence / 'program.elf').read_bytes()
        symbols = elf_symbols(data)
        for name, raw in original.items():
            if elf_bytes(data, symbols[name], len(raw) // 2, True).hex() != raw:
                raise ValueError('Copied kernel bytes differ: ' + name)
        pc = symbols[target_label]
        if (int(read(evidence / 'target-pc.txt').strip(), 16) != pc
                or elf_word(evidence / 'program.elf', pc) != int(result['word'], 16)):
            raise ValueError('Observation target differs from primary')
        trace_path = evidence / 'm5out/exec.log'
        line = trace_match(trace_path, pc, 'ztt_' + instruction.replace('.', '_'))
        if not line:
            raise ValueError('Observation target trace missing')
        missing_write = (result.get('target_write_observed') is False
                         and 'D={' not in line and 'md' in fields)
        if not missing_write and trace_matrix(line) != trace_matrix(result['trace_line']):
            raise ValueError('Observation and primary target results differ')
        if 'acc' in fields:
            seed = encoding_rows(root)['mmov.a.m']
            seed_mask, seed_value = int(seed['mask'], 0), int(seed['value'], 0)
            seeds = [symbols[name] for name, raw in original.items()
                     if len(raw) == 8 and int.from_bytes(bytes.fromhex(raw), 'little')
                     & seed_mask == seed_value]
            if len(seeds) != 1 or trace_matrix(trace_match(trace_path, seeds[0], 'ztt_mmov_a_m')) != [
                    v & 0xffffffff for v in case['tiles']['m2']]:
                raise ValueError('Observation accumulator seed differs')
        function = 'ame_matmul' if instruction.endswith('.2d') else 'ame_elementwise'
        address, end = symbols[function], symbols['r4_observe_end']
        expected_pcs = []
        while address < end:
            expected_pcs.append(address)
            half = int.from_bytes(elf_bytes(data, address, 2, True), 'little')
            if half & 3 == 3 and half & 0x1f == 0x1f:
                raise ValueError('Unsupported instruction length in observation')
            address += 4 if half & 3 == 3 else 2
        executed = []
        samples = {}
        sample_addresses = {address: name for name, address in symbols.items()
                            if re.fullmatch(r'r4_(?:slot|store)_[01]_\d+', name)}
        for addr, _, entry in trace_records(trace_path):
            if symbols[function] <= addr < end:
                if 'FAULTING' in entry:
                    raise ValueError('Faulting observation instruction')
                executed.append(addr)
                if addr in sample_addresses or addr - 4 in sample_addresses:
                    if addr in samples:
                        raise ValueError('Repeated observation sample PC')
                    samples[addr] = entry.strip()
        if address != end or executed != expected_pcs:
            raise ValueError('Observation kernel execution path incomplete')
        log = read(evidence / 'run.log')
        rejected = (rc == 2 and result.get('stage', {}).get('simulate') == 2
                    and 'BLOCKED native state' in log.splitlines()
                    and 'NATIVE_STATE before=0 after=1 owner=0' in log.splitlines())
        blockers = [entry for entry in log.splitlines()
                    if re.match(r'^(BLOCKED|TRAP|FAIL output guard)', entry)]
        if (log != read(observation / 'simulate.log') + f'gem5_exit={rc}\n'
                or 'gem5 exit: semi:ADP_Stopped_ApplicationExit' not in log
                or (blockers and not (rejected and blockers == ['BLOCKED native state']))):
            raise ValueError('Observation run did not complete with valid guard')
        if rejected:
            if re.search(r'^(PASS all 16 values;|FAIL C\[)', log, re.M):
                raise ValueError('Rejected tuple was evaluated as normal arithmetic')
        elif result.get('differences'):
            first = result['differences'][0]
            i = first['index']
            assertion = (f'FAIL C[{i // 4},{i % 4}] expected={first["expected"]} '
                         f'actual={first["actual"]}')
            if rc != 1 or assertion not in log.splitlines():
                raise ValueError('Observation numeric assertion differs')
        elif rc != 0 or not re.search(r'^PASS all 16 values;', log, re.M):
            raise ValueError('Observation checker assertion is missing')
        if ([int(x) for x in read(evidence / 'actual.txt').split()] != result['actual']
                or [int(x) for row in log.splitlines() if row.startswith('OUTPUT_C ')
                    for x in row.split()[1:]] != result['actual']):
            raise ValueError('Observation output differs from primary')
        if 'fflags' in case.get('state_probe', {}):
            primary_flags = re.findall(r'^NATIVE_FFLAGS (\d+)/(\d+)$',
                                       read(primary / 'run.log'), re.M)
            auxiliary_flags = re.findall(r'^NATIVE_FFLAGS (\d+)/(\d+)$', log, re.M)
            if len(primary_flags) != 1 or primary_flags != auxiliary_flags:
                raise ValueError('Primary and auxiliary kernel ordinary flags differ')
        records = [{}, {}]
        for phase, index, value in re.findall(r'^R4_OBS ([01]) (\d+) ([0-9a-f]+)$', log, re.M):
            slot = records[int(phase)]
            if int(index) in slot:
                raise ValueError('Duplicate observation slot')
            slot[int(index)] = int(value, 16)
        if any(set(record) != set(range(40)) for record in records):
            raise ValueError('Incomplete observation buffer output')
        # The readback values must agree with the actual labelled machine reads,
        # not just the guest's later formatted buffer output.
        csr_ids = {'amestatus': 0x800, 'amefflags': 0xcc4, 'amexsat': 0xcc5,
                   'amestype': 0xcc2, 'ameown': 0xcc3, 'fflags': 1}
        buffer = symbols['r4_observed']

        def sample_word(name, expected):
            addr = symbols[name]
            if (addr not in samples or int.from_bytes(elf_bytes(data, addr, 4, True),
                                                      'little') != expected):
                raise ValueError('Observation sample instruction differs: ' + name)
            return addr, samples[addr]

        def trace_value(line, tag):
            match = re.search(r'\b' + tag + r'=0x([0-9a-f]+)\b', line, re.I)
            return int(match[1], 16) if match else None

        def load_word(base, offset):
            return (offset << 20) | (base << 15) | (3 << 12) | (6 << 7) | 3

        for phase, record in enumerate(records):
            for key, slot in layout.items():
                offset = (phase * 40 + slot) * 8
                if re.fullmatch(r'm\d+', key):
                    reg = int(key[1:])
                    _, line = sample_word(f'r4_store_{phase}_{reg}', machine_word(
                        {'instruction': 'mss.rm', 'fields': {'ms1': reg, 'rs1': 6}}, root=root))
                    if trace_value(line, 'A') != buffer + offset:
                        raise ValueError('Observation matrix store address differs: ' + key)
                    for i in range(slot, slot + 8):
                        off = (phase * 40 + i) * 8
                        _, line = sample_word(f'r4_slot_{phase}_{i}', load_word(5, off))
                        if (trace_value(line, 'D') != record[i]
                                or trace_value(line, 'A') != buffer + off):
                            raise ValueError('Observation matrix readback trace differs: ' + key)
                    continue
                csr = key.removesuffix('_readback')
                if csr in csr_ids:
                    expected_word = (csr_ids[csr] << 20) | (2 << 12) | (6 << 7) | 0x73
                elif key == 'scalar':
                    reg = fields['rs1']
                    expected_word = (load_word(2, 0 if reg == 5 else 8) if reg in (5, 6)
                                     else (reg << 15) | (6 << 7) | 0x13)
                else:
                    operation = ('agettyp' if key == 'acc_type' else 'mgettyp')
                    operands = ({'rd': 6, 'ad': fields['acc']} if key == 'acc_type'
                                else {'rd': 6, 'ms1': int(key[1:].split('_')[0])})
                    expected_word = machine_word({'instruction': operation, 'fields': operands},
                                                 root=root)
                addr, line = sample_word(f'r4_slot_{phase}_{slot}', expected_word)
                store_word = ((offset >> 5) << 25) | (6 << 20) | (5 << 15) | (
                    3 << 12) | ((offset & 31) << 7) | 0x23
                if (trace_value(line, 'D') != record[slot]
                        or int.from_bytes(elf_bytes(data, addr + 4, 4, True), 'little') != store_word
                        or trace_value(samples.get(addr + 4, ''), 'A') != buffer + offset):
                    raise ValueError('Observation scalar/CSR trace differs: ' + key)
        state['registered_slots_trace_bound'] = True
        state['slot_evidence'] = 'labelled_trace_reads_and_guest_buffer'
        before, after = ({key: record[index] for key, index in layout.items()}
                         for record in records)
        for key, index in layout.items():
            if re.fullmatch(r'm\d+', key):
                for state_values, record in zip((before, after), records):
                    state_values[key] = [v for i in range(index, index + 8)
                                         for v in (record[i] & 0xffffffff, record[i] >> 32)]
        csrs = ('amestatus', 'amefflags', 'amexsat', 'amestype', 'ameown', 'fflags')
        for key in csrs:
            if any(values[key] != values[key + '_readback'] for values in (before, after)):
                raise ValueError('Observation readback changed ' + key)
        initial = case.get('csrs', {})
        if (before['amestatus'] or before['amefflags'] != initial.get('amefflags', 0)
                or before['amexsat'] != initial.get('amexsat', 0)
                or before['fflags'] != case.get('state_probe', {}).get('fflags', 0)
                or not before['ameown'] & 1):
            raise ValueError('Observation initial CSR state differs')
        stype = case.get('csrs', {}).get('amestype')
        if stype is not None and before['amestype'] != int(stype, 0):
            raise ValueError('Observation initial scalar type differs')
        want = {}
        if 'rs1' in fields:
            want['scalar'] = case['registers']['a0'] & ((1 << 64) - 1)
            source = f"m{case['fields']['ms2']}"
            want[f"m{fields['ms2']}"] = [v & 0xffffffff for v in case['tiles'][source]]
        else:
            for field in ('ms1', 'ms2'):
                if field in fields:
                    tile = f"m{case['fields'][field]}"
                    want[f'm{fields[field]}'] = [v & 0xffffffff for v in case['tiles'][tile]]
        if 'md' in fields:
            destination = f"m{fields['md']}"
            want[destination] = [v & 0xffffffff for v in case['tiles']['m2']]
        else:
            destination = None
        from .reference.datatype import descriptor_bits
        roles = {role: f"m{case['fields'][role]}"
                 for role in ('ms1', 'ms2', 'md') if role in case['fields']}
        for role, tile in roles.items():
            if role in fields:
                key = f'm{fields[role]}_type'
                descriptor = descriptor_bits(case['types'][tile])
                if key in want and want[key] != descriptor:
                    raise ValueError('Observation overlapping operand descriptors differ')
                want[key] = descriptor
        if 'acc' in fields:
            want['acc_type'] = descriptor_bits(case['types']['acc0'])
        if any(before[key] != value for key, value in want.items()):
            raise ValueError('Observation initial operands or descriptors differ')
        # The accumulator seed/readback and destination trace are verified by
        # the primary dataflow. The auxiliary run separately checks its source
        # matrices and descriptors without clobbering an M register to read Acc.
        expected_after = {key: before[key] for key in (*csrs, *want)}
        if missing_write and not rejected:
            raise ValueError('Target write trace missing outside rejected execution')
        if rejected:
            if after['amestatus'] != 1 or destination is None:
                raise ValueError('Target-boundary rejection not established')
            expected_after['amestatus'] = 1
            if after[destination] != [word & 0xffffffff for word in result['actual']]:
                raise ValueError('Observed rejected destination differs from actual output')
        else:
            for key in ('amefflags', 'amexsat'):
                if key in case['expect']:
                    expected_after[key] = case['expect'][key]
            if 'fflags_after' in case['expect']:
                expected_after['fflags'] = case['expect']['fflags_after']
            if destination:
                expected_after[destination] = trace_matrix(result['trace_line'])
        diff = [{'name': key, 'expected': value, 'actual': after[key]}
                for key, value in expected_after.items() if after[key] != value]
        state.update(target_state_preservation='FAILED' if diff else 'VERIFIED',
                     state_before=before, state_after=after, state_differences=diff,
                     observation_pc=hex(pc),
                     primary_elf_sha256=sha(primary / 'program.elf'),
                     observation_elf_sha256=sha(evidence / 'program.elf'),
                     primary_target_pc=result['pc'], target_word=result['word'],
                     target_fields=fields, observation_buffer_address=hex(buffer),
                     primary_physical_state_verified=False)
        if rejected:
            state['type_rejection'] = {'status': 'VIOLATION' if diff else 'PRESERVED',
                                       'differences': diff, 'support': 'NOT_ESTABLISHED'}
    except (ValueError, OSError, KeyError, TypeError, IndexError, struct.error) as exc:
        state['observation_reason'] = str(exc)
    return state
