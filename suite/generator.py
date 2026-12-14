"""Create the official probe input from independently evaluated case designs."""
import tempfile
from pathlib import Path

from .common import ROOT, dump, load
from .reference import (from_design, integer_result, operand_inputs,
                        standard_product_result)
from .inventory import encoding_rows, registry
from .reference.bitwise import SHIFTS
from .reference.datatype import descriptor_bits, integer_type
from .reference import floating, rearrangement
from .reference.matmul import evaluate_f32
from .verification import machine_word

SENTINEL = [9001 + i for i in range(16)]


def make_case(design, result=None, *, root=ROOT):
    """Build the established R4 operand layout from the supplied reference."""
    name = design['instruction']
    a, b, d = (design[key] for key in ('A', 'B', 'D'))
    scalar = design.get('scalar')
    if result is None:
        result = from_design(design, root=root)
    family = registry(root)[name]['semantic_family']
    if family == 'matmul':
        return {
            'instruction': name,
            'fields': {'acc': 0, 'ms1': 0, 'ms2': 1},
            'types': {key: 'i32' for key in ('m0', 'm1', 'm2', 'm3', 'acc0')},
            'tiles': {'m0': a, 'm1': b, 'm2': d, 'm3': SENTINEL},
            'before': [['mmov.a.m', {'acc': 0, 'ms': 2}]],
            'after': [['mmov.m.a', {'md': 3, 'acc': 0}]],
            'expect': {'m0': a, 'm1': b, 'm2': d, 'm3': result, 'amestatus': 0},
        }
    if 'rs1@15' in encoding_rows(root)[name]['fields'].split():
        case = {
            'instruction': name,
            'fields': {'md': 2, 'rs1': 10, 'ms2': 0},
            'types': {'m0': 'i32', 'm2': 'i32'},
            'tiles': {'m0': b, 'm2': d},
            'registers': {'a0': scalar},
            'expect': {'m0': b, 'm2': result, 'a0': scalar, 'amestatus': 0},
        }
        if not name.startswith('mldexp'):
            case['csrs'] = {'amestype': '0x40000020'}
            case['expect']['amestype'] = '0x40000020'
        return case
    return {
        'instruction': name,
        'fields': {'md': 2, 'ms1': 0, 'ms2': 1},
        'types': {key: 'i32' for key in ('m0', 'm1', 'm2')},
        'tiles': {'m0': a, 'm1': b, 'm2': d},
        'expect': {'m0': a, 'm1': b, 'm2': result, 'amestatus': 0},
    }



def research_state(case, design, flags):
    """Record actual descriptor and CSR observations at the target boundary."""
    csrs = case.setdefault('csrs', {})
    expect = case['expect']
    flags = dict(flags)
    flags.setdefault('amefflags', design.get('initial_amefflags', 0))
    for name, final in flags.items():
        initial = design.get('initial_' + name, 0)
        if (type(initial) is not int or not 0 <= initial <
                (2 if name == 'amexsat' else 32)):
            raise ValueError('Invalid initial state: ' + name)
        csrs[name] = initial
        expect[name] = final
        expect[name + '_before'] = initial
    if 'amestype' in csrs:
        expect['amestype_before'] = descriptor_bits(csrs['amestype'])
    case['state_probe'] = {'descriptors': list(case['types'])}
    for register, dtype in case['types'].items():
        descriptor = descriptor_bits(dtype)
        expect[register + '_type_before'] = descriptor
        expect[register + '_type_after'] = descriptor
    expect.update(un_before=0, un_after=0)
    if 'ordinary_fflags' in design:
        flags = design['ordinary_fflags']
        case['state_probe']['fflags'] = flags
        expect.update(fflags_before=flags, fflags_after=flags)
    return case


def standard_product_case(design, *, root=ROOT):
    result, flags = standard_product_result(design)
    case = make_case(design, result, root=root)
    dtype = design['dtype']
    case['types'] = dict.fromkeys(case['types'], dtype)
    if 'amestype' in case.get('csrs', {}):
        stype = hex(descriptor_bits(dtype))
        case['csrs']['amestype'] = stype
        case['expect']['amestype'] = stype
    return research_state(case, design, flags)


def exact_f32_matmul_case(design, *, root=ROOT):
    if (design['dtype'] != 'f32' or design['profile'] != 'gem5-default'
            or design['layout'] != 'row-major' or design['initial_status'] != 0
            or design.get('scalar') is not None):
        raise ValueError('FP32 2D exact-domain contract differs')
    result = evaluate_f32(design['instruction'], design['A'],
                                design['B'], design['D'])
    case = make_case(design, result, root=root)
    case['types'] = dict.fromkeys(case['types'], 'f32')
    case['tiles']['m3'] = [0x41000000 + i * 0x10000 for i in range(16)]
    return research_state(case, design, {
        'amefflags': design.get('initial_amefflags', 0),
        'amexsat': design.get('initial_amexsat', 0),
    })


R4_ACCUMULATOR_OPS = frozenset({
    'mmulacc.2d', 'mmulaccneg.2d', 'mmulatacc.2d',
    'mmulataccneg.2d', 'mmulbtacc.2d', 'mmulbtaccneg.2d',
})
R4_ELEMENTWISE_OPS = frozenset({
    'mldexpacc.ew', 'mmul.ew', 'mmulacc.ew', 'mmulaccneg.ew',
    'mmuladd.ew', 'mmulneg.ew', 'mmulsub.ew',
})
R4_SCALAR_OPS = frozenset(name + '.x' for name in R4_ELEMENTWISE_OPS)


# These ordinary operations have the same operand order as the R4 leaf
# kernels. Keep multi-result, memory, ownership and mixed-type cases separate.
NATIVE_UNARY_OPS = frozenset({
    'mabs.ew', 'mprefixadd.col', 'mprefixadd.row', 'mprefixmax.col',
    'mprefixmax.row', 'mreduceadd.col', 'mreduceadd.row',
    'mreducemax.col', 'mreducemax.row', 'mreducemin.col', 'mreducemin.row',
    'msqrt.ew', 'mcos.ew', 'mexp2.ew', 'mlog2.ew', 'mrec.ew',
    'mrsqrt.ew', 'msin.ew', 'mtanh.ew',
})
NATIVE_MATRIX_OPS = frozenset({
    'mabsdiff.ew', 'madd.ew', 'mcmovge.ew', 'mcmovlt.ew',
    'mhdiff.ew', 'mmax.ew', 'mmean.ew', 'mmin.ew', 'mselge.ew',
    'msellt.ew', 'msub.ew', 'mand.ew', 'mandnot.ew', 'mcmpge.ew',
    'mcmplt.ew', 'mor.ew', 'mornot.ew', 'msll.ew', 'msra.ew',
    'msrl.ew', 'mxor.ew', 'mcolgather.ew', 'mrowgather.ew',
    'mrowscatadd.ew', 'mcolscatadd.ew', 'mrowscatmax.ew',
    'mcolscatmax.ew', 'mlog2sub.ew', 'msublog2.ew',
    'mldexp.ew', 'mrdexp.ew', 'mrdexpacc.ew',
})
NATIVE_SCALAR_OPS = frozenset({
    'mabsdiff.ew.x', 'madd.ew.x', 'mhdiff.ew.x', 'mmax.ew.x',
    'mmean.ew.x', 'mmin.ew.x', 'msub.ew.x', 'mand.ew.x',
    'mandnot.ew.x', 'mcmpge.ew.x', 'mcmplt.ew.x', 'mor.ew.x',
    'mornot.ew.x', 'msll.ew.x', 'msra.ew.x', 'msrl.ew.x',
    'mxor.ew.x', 'mcolshift.ew.x', 'mrowshift.ew.x',
    'mlog2sub.ew.x', 'msublog2.ew.x', 'mldexp.ew.x',
    'mcolbcast.ew.x', 'mrowbcast.ew.x',
})
NATIVE_DESTINATION_OPS = frozenset({'mcolid.ew', 'mrowid.ew'})
NATIVE_F32_REFERENCES = frozenset({
    'standard_f32_product', 'f32_exact', 'f32_sqrt', 'exact_f32_matmul',
})


# These leaf calls use the locked XAME calling convention, not a C matrix ABI.
SPECIAL_ROLES = {
    'ame.acquire': ('rs1',), 'ame.release': (),
    'mgettyp': ('ms1',), 'agettyp': ('ad',),
    'msettyp': ('md', 'rs1'), 'asettyp': ('ad', 'rs1'),
    'mbcast.m.x': ('md', 'rs1', 'rs2'),
    'mzero.2d.m': ('md',), 'mzero.2d.acc': ('acc',),
    'mmov.m.m': ('md', 'ms'), 'mmov.m.a': ('md', 'acc'),
    'mmov.a.m': ('acc', 'ms'), 'mconv.ew': ('md', 'ms1'),
    'mpack.ew.x': ('md', 'rs1', 'ms2'),
    'munpack.ew.x': ('md', 'rs1', 'ms2'),
}
for _width in (8, 16, 32, 64):
    SPECIAL_ROLES[f'mmove{_width}.m.x'] = ('md', 'rs2', 'rs1')
    SPECIAL_ROLES[f'mmove{_width}.x.m'] = ('ms2', 'rs1')
for _layout in ('1r', 'cm', 'rm', 'st', 'tst'):
    _scalar = ('rs1', 'rs2') if _layout in ('st', 'tst') else ('rs1',)
    SPECIAL_ROLES['mls.' + _layout] = ('md', *_scalar)
    SPECIAL_ROLES['mss.' + _layout] = ('ms1', *_scalar)
for _axis in ('row', 'col'):
    for _operation in ('zip', 'unzip'):
        SPECIAL_ROLES[f'm{_axis}{_operation}.ew'] = ('ms1', 'ms2')
for _rounding in ('m', 'n', 'p', 'z'):
    SPECIAL_ROLES[f'mfrint{_rounding}.ew'] = ('md', 'ms1')


def special_signature(case):
    """Return the reviewed AME.td operands, types and physical ABI mapping.

    RISCVCallingConv.cpp assignXAMEReg assigns independent register classes.
    RISCVRegisterInfo.td orders single M and Acc registers from zero. The
    registered i8 packed type occupies one M, just like a 4x4 i32 square.
    The generated object's actual instruction operands must match this ABI.
    """
    name, fields = case['instruction'], case['fields']
    roles = SPECIAL_ROLES.get(name)
    if (roles is None and name in ('mcmovge.ew', 'mcmovlt.ew', 'mselge.ew', 'msellt.ew')
            and case.get('types') == {'m0': 'f32', 'm1': 'i32', 'm2': 'i32'}):
        roles = ('md', 'ms1', 'ms2')
    if roles is None and case.get('approximation'):
        roles = (('md', 'rs1', 'ms2') if name in NATIVE_SCALAR_OPS else
                 ('md', 'ms1') if name in NATIVE_UNARY_OPS else
                 ('md', 'ms1', 'ms2') if name in NATIVE_MATRIX_OPS else None)
    if roles is None or set(roles) != set(fields) - {'rd'}:
        raise ValueError('No matching special AME operand contract: ' + name)
    types = case.get('types', {})
    matrices, accumulators, scalars = {}, {}, []
    abi, arguments = {}, []
    for role in roles:
        register = fields[role]
        if role.startswith('rs'):
            value = case['registers'][f'a{register - 10}']
            kind = '!llvm.ptr' if isinstance(value, dict) else 'i64'
            abi[role] = 10 + len(scalars)
            scalars.append(register - 10)
        else:
            acc = role in ('acc', 'ad')
            mapping = accumulators if acc else matrices
            if register not in mapping:
                mapping[register] = len(mapping)
            abi[role] = mapping[register]
            dtype = descriptor_bits(types[('acc' if acc else 'm') + str(register)])
            if dtype == descriptor_bits('f32'):
                element, squares = 'f32', ''
            elif dtype & 0xff == 32 and not dtype & 0x07ffff00:
                element, squares = 'i32', ''
            elif dtype == 0x40000008 and not acc:
                element, squares = 'i8', ', 4'
            else:
                raise ValueError('Unreviewed special matrix descriptor')
            target = 'acc' if acc else 'matrix'
            kind = f'!llvm.target<"riscv.ztt.{target}", {element}, 4, 4{squares}>'
        arguments.append(kind)
    if 'rd' in fields:
        abi['rd'] = 10
        result = 'i64'
    elif name.startswith('mss.') or name == 'ame.release':
        result = None
    elif 'zip.ew' in name:
        result = '!llvm.struct<(' + ', '.join(arguments) + ')>'
    else:
        result = arguments[0]
    return roles, arguments, result, abi, matrices, accumulators, scalars


def special_mlir(case):
    roles, types, result, *_ = special_signature(case)
    args = ', '.join(f'%{role}: {kind}' for role, kind in zip(roles, types))
    operands = ', '.join('%' + role for role in roles)
    op = case['instruction']
    if not op.startswith('ame.'):
        op = 'ame.' + op
    ret = ' -> ' + result if result else ''
    body = ('%result = ' if result else '') + f'"{op}"({operands}) : '
    body += '(' + ', '.join(types) + ') -> ' + (result or '()')
    end = 'func.return' + (' %result : ' + result if result else '')
    return ('// Typed XAME ABI leaf; the caller supplies initialized registers.\n'
            f'module {{\n  func.func @ame_target({args}){ret} {{\n'
            f'    {body}\n    {end}\n  }}\n}}\n')


def r4_contract(item):
    """Classify the compatible leaf-kernel signatures in the locked AME.td."""
    reference = item.get('reference')
    name = item['instruction']
    if item['kind'] == 'highest-m' or item['kind'] in ('ownership-trap', 'unsupported-zero-type'):
        return None
    if (name in SPECIAL_ROLES or reference == 'f32_measurement'
            or (item['kind'] == 'mixed-predicate' and name in
                ('mcmovge.ew', 'mcmovlt.ew', 'mselge.ew', 'msellt.ew'))):
        return 'special'
    if reference == 'standard_i32_product':
        return ('matrix' if name in R4_ELEMENTWISE_OPS else
                'scalar' if name in R4_SCALAR_OPS else None)
    if reference == 'standard_f32_product':
        if name == 'mldexpacc.ew.x':
            return 'scalar'
        return 'matrix' if name in {
            'mmulacc.ew', 'mmulaccneg.ew', 'mmuladd.ew', 'mmulsub.ew'} else None
    if reference == 'manual':
        if name in ('mldexp.ew', 'mrdexp.ew', 'mrdexpacc.ew'):
            return 'matrix'
        if name in ('mldexp.ew.x', 'mcolbcast.ew.x', 'mrowbcast.ew.x'):
            return 'scalar'
        return None
    if reference in ('integer_elementwise', 'integer_structural',
                     'f32_exact', 'f32_sqrt'):
        if name in NATIVE_DESTINATION_OPS:
            return 'destination'
        if name in NATIVE_UNARY_OPS:
            return 'unary'
        if name in NATIVE_MATRIX_OPS:
            return 'matrix'
        if name in NATIVE_SCALAR_OPS:
            return 'scalar'
        return None
    if reference == 'exact_f32_matmul':
        return 'accumulator' if name in R4_ACCUMULATOR_OPS else None
    if reference != 'exact_i32_product':
        return None
    if name in R4_ACCUMULATOR_OPS:
        return 'accumulator'
    if name in R4_ELEMENTWISE_OPS:
        return 'matrix'
    if name in R4_SCALAR_OPS:
        return 'scalar'
    return None


def leaf_element(item, case):
    """Choose the existing same-type leaf signature from the actual descriptors."""
    descriptors = {descriptor_bits(value) for value in case['types'].values()}
    if len(descriptors) != 1:
        raise ValueError('Native leaf kernel requires a common 32-bit descriptor')
    descriptor = descriptors.pop()
    if descriptor == descriptor_bits('f32'):
        element = 'f32'
    elif integer_type(descriptor).width == 32:
        element = 'i32'
    else:
        raise ValueError('No reviewed native leaf signature for this width')
    if (element == 'f32') != (item.get('reference') in NATIVE_F32_REFERENCES):
        raise ValueError('Native static type and descriptor differ')
    return element


def uses_official_matmul_example(item, case, root=ROOT):
    """Use the frozen official MLIR only for its exact official case."""
    return (item.get('ame') == 'native'
            and item['instruction'] == 'mmulacc.2d'
            and item.get('reference') == 'exact_i32_product'
            and case == load(root / 'isa/examples/mmulacc.2d.json'))


def requires_official_matmul_example(items, root=ROOT):
    """Match the selected cases, including a full-scope preflight."""
    if items is None:
        from .inventory import manifests
        items = manifests(root)
    return any(uses_official_matmul_example(
        item, load(root / item['path'] / 'case.json'), root)
        for item in items
        if item.get('ame') == 'native' and item['instruction'] == 'mmulacc.2d')


def r4_mlir(item, case=None):
    """Create a typed AME leaf kernel using the existing pointer ABI."""
    family = r4_contract(item)
    if family == 'special':
        return special_mlir(case if case is not None else load(ROOT / item['path'] / 'case.json'))
    if family is None:
        raise ValueError('No reviewed R4 AME signature: ' + item['instruction'])
    acc = family == 'accumulator'
    scalar = family == 'scalar'
    unary = family == 'unary'
    destination = family == 'destination'
    matrices = (('c',) if destination else ('b', 'c') if scalar or unary
                else ('a', 'b', 'c'))
    element = leaf_element(item, case if case is not None else
                           load(ROOT / item['path'] / 'case.json'))
    function = 'ame_matmul' if acc else 'ame_elementwise'
    args = [f'%{name}_seed: !matrix' for name in matrices]
    if acc:
        args.append('%acc_seed: !accumulator')
    args.append('%descriptor: i64')
    if acc:
        args.append('%acc_descriptor: i64')
    if scalar:
        args.append('%scalar: i64')
    args.extend(f'%{name}_ptr: !llvm.ptr' for name in matrices)
    lines = ['// Caller owns AME and supplies the descriptor and input buffers.',
             '// Data-scalar instructions require the caller to set amestype.',
             f'!matrix = !llvm.target<"riscv.ztt.matrix", {element}, 4, 4>']
    if acc:
        lines.append(f'!accumulator = !llvm.target<"riscv.ztt.acc", {element}, 4, 4>')
    lines.extend(['module {', f'  func.func @{function}(',
                  '      ' + ',\n      '.join(args) + ') {'])
    for name in matrices:
        lines.extend([
            f'    %{name}_config = ame.msettyp %{name}_seed, %descriptor :',
            '        (!matrix, i64) -> !matrix',
            f'    %{name} = ame.mls.rm %{name}_config, %{name}_ptr :',
            '        (!matrix, !llvm.ptr) -> !matrix'])
    if acc:
        lines.extend([
            '    %acc_config = ame.asettyp %acc_seed, %acc_descriptor :',
            '        (!accumulator, i64) -> !accumulator',
            '    %initial = ame.mmov.a.m %acc_config, %c :',
            '        (!accumulator, !matrix) -> !accumulator'])
        operands = '%initial, %a, %b'
        signature = '(!accumulator, !matrix, !matrix) -> !accumulator'
    elif scalar:
        operands = '%c, %scalar, %b'
        signature = '(!matrix, i64, !matrix) -> !matrix'
    elif destination:
        operands = '%c'
        signature = '(!matrix) -> !matrix'
    elif unary:
        operands = '%c, %b'
        signature = '(!matrix, !matrix) -> !matrix'
    else:
        operands = '%c, %a, %b'
        signature = '(!matrix, !matrix, !matrix) -> !matrix'
    lines.extend([f'    %result = ame.{item["instruction"]} {operands} :',
                  '        ' + signature])
    output = '%result'
    if acc:
        lines.extend(['    %output = ame.mmov.m.a %c, %result :',
                      '        (!matrix, !accumulator) -> !matrix'])
        output = '%output'
    lines.extend([f'    ame.mss.rm {output}, %c_ptr : (!matrix, !llvm.ptr) -> ()',
                  '    func.return', '  }', '}'])
    return '\n'.join(lines) + '\n'


# The fixed-profile overloads below were accepted by the locked Ruyi
# assembly and object stages in the retained r4 R4 execution evidence.
# No unobserved overload is inferred from an operation's spelling.
_RUYI_SIGNATURES = {
    'asettyp': ('A:AI', 'B:BI'),
    'mldexpacc.ew': ('M:MMM',),
    'mldexpacc.ew.x': ('F:FIF', 'M:MIM'),
    'mls.rm': ('F:FP', 'M:MP'),
    'mmov.a.m': ('A:AM', 'B:BF'),
    'mmov.m.a': ('F:FB', 'M:MA'),
    'mmove32.m.x': ('M:MII',),
    'mmove32.x.m': ('I:MI',),
    'mmul.ew': ('M:MMM',),
    'mmul.ew.x': ('M:MIM',),
    'mmulacc.2d': ('A:AMM', 'B:BFF'),
    'mmulacc.ew': ('F:FFF', 'M:MMM'),
    'mmulacc.ew.x': ('M:MIM',),
    'mmulaccneg.2d': ('A:AMM', 'B:BFF'),
    'mmulaccneg.ew': ('F:FFF', 'M:MMM'),
    'mmulaccneg.ew.x': ('M:MIM',),
    'mmuladd.ew': ('F:FFF', 'M:MMM'),
    'mmuladd.ew.x': ('M:MIM',),
    'mmulatacc.2d': ('A:AMM', 'B:BFF'),
    'mmulataccneg.2d': ('A:AMM', 'B:BFF'),
    'mmulbtacc.2d': ('A:AMM', 'B:BFF'),
    'mmulbtaccneg.2d': ('A:AMM', 'B:BFF'),
    'mmulneg.ew': ('M:MMM',),
    'mmulneg.ew.x': ('M:MIM',),
    'mmulsub.ew': ('F:FFF', 'M:MMM'),
    'mmulsub.ew.x': ('M:MIM',),
    'msettyp': ('F:FI', 'M:MI'),
    'mss.rm': ('V:FP', 'V:MP'),
}
# The additional shapes follow the locked Ruyi IntrinsicsRISCVXAME.td
# declarations. They establish source-level input coverage, not codegen support.
for _op in NATIVE_MATRIX_OPS:
    _RUYI_SIGNATURES.setdefault(_op, ('M:MMM', 'F:FFF'))
for _op in NATIVE_SCALAR_OPS:
    _RUYI_SIGNATURES.setdefault(_op, ('M:MIM', 'F:FIF'))
for _op in NATIVE_UNARY_OPS:
    _RUYI_SIGNATURES.setdefault(_op, ('M:MM', 'F:FF'))
for _op in NATIVE_DESTINATION_OPS:
    _RUYI_SIGNATURES.setdefault(_op, ('M:M',))
for _op in ('mcmovge.ew', 'mcmovlt.ew', 'mselge.ew', 'msellt.ew'):
    _RUYI_SIGNATURES[_op] += ('M:MFM',)
_RUYI_SIGNATURES.update({
    'agettyp': ('I:A', 'I:B'),
    'ame.acquire': ('I:I',),
    'ame.release': ('V:',),
    'mbcast.m.x': ('M:MII',),
    'mconv.ew': ('M:MF', 'F:FM'),
    'mgettyp': ('I:M', 'I:F'),
    'mls.1r': ('M:MP',),
    'mls.cm': ('M:MP',),
    'mls.st': ('M:MPI',),
    'mls.tst': ('M:MPI',),
    'mmov.m.m': ('M:MM',),
    'mpack.ew.x': ('K:KIM',),
    'munpack.ew.x': ('M:MIK',),
    'mss.1r': ('V:MP',),
    'mss.cm': ('V:MP',),
    'mss.st': ('V:MPI',),
    'mss.tst': ('V:MPI',),
    'mzero.2d.acc': ('A:A',),
    'mzero.2d.m': ('M:M',),
})
for _op in ('mcolzip.ew', 'mcolunzip.ew', 'mrowzip.ew', 'mrowunzip.ew'):
    _RUYI_SIGNATURES[_op] = ('Q:MM',)
for _width in (8, 16, 64):
    _RUYI_SIGNATURES[f'mmove{_width}.m.x'] = ('M:MII',)
    _RUYI_SIGNATURES[f'mmove{_width}.x.m'] = ('I:MI',)
for _op in ('mfrintm.ew', 'mfrintn.ew', 'mfrintp.ew', 'mfrintz.ew'):
    _RUYI_SIGNATURES[_op] = ('F:FF',)

_RUYI_TYPES = {
    'M': 'target("riscv.ztt.matrix", i32, 4, 4)',
    'F': 'target("riscv.ztt.matrix", float, 4, 4)',
    'A': 'target("riscv.ztt.acc", i32, 4, 4)',
    'B': 'target("riscv.ztt.acc", float, 4, 4)',
    'K': 'target("riscv.ztt.matrix", i8, 4, 4, 4)',
    'Q': '{ target("riscv.ztt.matrix", i32, 4, 4), '
         'target("riscv.ztt.matrix", i32, 4, 4) }',
    'I': 'i64', 'P': 'ptr', 'V': 'void',
}
_RUYI_MANGLE = {
    'M': 'triscv.ztt.matrix_i32_4_4t',
    'F': 'triscv.ztt.matrix_f32_4_4t',
    'A': 'triscv.ztt.acc_i32_4_4t',
    'B': 'triscv.ztt.acc_f32_4_4t',
    'K': 'triscv.ztt.matrix_i8_4_4_4t',
    'I': 'i64',
}


def ruyi_ir(item, case):
    """Generate a separate typed IR leaf from the frozen case and ABI.

    Established signatures and the locked source-declared fixed ABI are
    independent inputs, not evidence of successful Ruyi compilation.
    This input never calls Buddy lowering or reads Buddy-generated IR.
    """
    name = item['instruction']
    family = r4_contract(item)
    if item.get('ame') != 'native' or name not in _RUYI_SIGNATURES:
        return None

    declarations = {}
    body = []

    def call(op, result_type, operands, output=None):
        codes = ''.join(kind for kind, _ in operands)
        signature = result_type + ':' + codes
        if signature not in _RUYI_SIGNATURES.get(op, ()):
            raise ValueError('Unestablished Ruyi overload: ' + op + ' ' + signature)
        if result_type == 'Q':
            suffix_codes = codes[0]
        elif result_type == 'I':
            suffix_codes = 'I' if op == 'ame.acquire' else 'I' + codes[0]
        else:
            suffix_codes = codes.replace('P', '')
        suffix = '.'.join(_RUYI_MANGLE[kind] for kind in suffix_codes)
        intrinsic = 'llvm.riscv.ztt.' + op + ('.' + suffix if suffix else '')
        result = _RUYI_TYPES[result_type]
        formal = ', '.join(_RUYI_TYPES[kind] for kind, _ in operands)
        declarations[intrinsic] = f'declare {result} @{intrinsic}({formal}) #0'
        actual = ', '.join(f'{_RUYI_TYPES[kind]} %{value}'
                           for kind, value in operands)
        prefix = f'%{output} = ' if output else ''
        body.append(f'  {prefix}call {result} @{intrinsic}({actual})')

    if family == 'special':
        roles, arguments, result, *_ = special_signature(case)
        # Retain the fixed, explicitly declared matrix and scalar ABI.
        reverse = {value: key for key, value in _RUYI_TYPES.items()}

        def kind(value):
            if value is None:
                return 'V'
            if value == '!llvm.ptr':
                return 'P'
            if value.startswith('!llvm.struct<('):
                return 'Q' if arguments == [
                    '!llvm.target<"riscv.ztt.matrix", i32, 4, 4>'] * 2 else None
            return reverse.get(value.replace('!llvm.target<', 'target(')
                               .replace('>', ')').replace('f32', 'float'))

        parameters = [(kind(value), role)
                      for value, role in zip(arguments, roles)]
        returned = kind(result)
        if returned is None or any(t is None for t, _ in parameters):
            return None
        signature = returned + ':' + ''.join(t for t, _ in parameters)
        if signature not in _RUYI_SIGNATURES[name]:
            return None
        function = 'ame_target'
        call(name, returned, parameters, None if returned == 'V' else 'result')
        body.append('  ret void' if returned == 'V'
                    else f'  ret {_RUYI_TYPES[returned]} %result')
    else:
        if family not in ('accumulator', 'matrix', 'scalar', 'unary', 'destination'):
            return None
        acc = family == 'accumulator'
        scalar = family == 'scalar'
        unary = family == 'unary'
        destination = family == 'destination'
        matrix = 'F' if leaf_element(item, case) == 'f32' else 'M'
        accumulator = 'B' if matrix == 'F' else 'A'
        names = (('c',) if destination else ('b', 'c') if scalar or unary
                 else ('a', 'b', 'c'))
        target_args = (accumulator + matrix * 2 if acc else
                       matrix + 'I' + matrix if scalar else
                       matrix if destination else matrix * 2 if unary else matrix * 3)
        target_type = accumulator if acc else matrix
        if target_type + ':' + target_args not in _RUYI_SIGNATURES[name]:
            return None
        parameters = [(matrix, role + '_seed') for role in names]
        if acc:
            parameters.append((accumulator, 'acc_seed'))
        parameters.append(('I', 'descriptor'))
        if acc:
            parameters.append(('I', 'acc_descriptor'))
        if scalar:
            parameters.append(('I', 'scalar'))
        parameters.extend(('P', role + '_ptr') for role in names)
        function = 'ame_matmul' if acc else 'ame_elementwise'
        returned = 'V'
        # Keep the official integer mmulacc.2d setup order. Other leaves use
        # the registered descriptor/load sequence, independent of Buddy IR.
        official_order = name == 'mmulacc.2d' and matrix == 'M'
        for role in names:
            call('msettyp', matrix, [(matrix, role + '_seed'),
                                     ('I', 'descriptor')], role + '_config')
            if not official_order:
                call('mls.rm', matrix, [(matrix, role + '_config'),
                                        ('P', role + '_ptr')], role)
        if acc:
            call('asettyp', accumulator, [(accumulator, 'acc_seed'),
                                           ('I', 'acc_descriptor')], 'acc_config')
        if official_order:
            for role in names:
                call('mls.rm', matrix, [(matrix, role + '_config'),
                                        ('P', role + '_ptr')], role)
        if acc:
            call('mmov.a.m', accumulator, [(accumulator, 'acc_config'),
                                            (matrix, 'c')], 'initial')
            operands = [(accumulator, 'initial'), (matrix, 'a'), (matrix, 'b')]
        elif scalar:
            operands = [(matrix, 'c'), ('I', 'scalar'), (matrix, 'b')]
        elif destination:
            operands = [(matrix, 'c')]
        elif unary:
            operands = [(matrix, 'c'), (matrix, 'b')]
        else:
            operands = [(matrix, 'c'), (matrix, 'a'), (matrix, 'b')]
        call(name, target_type, operands, 'result')
        output = 'result'
        if acc:
            call('mmov.m.a', matrix, [(matrix, 'c'),
                                      (accumulator, 'result')], 'output')
            output = 'output'
        call('mss.rm', 'V', [(matrix, output), ('P', 'c_ptr')])
        body.append('  ret void')

    formal = ', '.join(f'{_RUYI_TYPES[kind]} %{role}'
                       for kind, role in parameters)
    lines = ['; Independent Ruyi input from the frozen case and typed ABI.',
             f'define {_RUYI_TYPES[returned]} @{function}({formal}) {{',
             *body, '}', '', *declarations.values(), '',
             'attributes #0 = { convergent nocallback nofree nounwind }', '']
    return '\n'.join(lines)


def paired_inputs(design, kind, *, root=ROOT):
    """The official AB/BA convention uses the same input file for the swap."""
    a, b, d = (design[key] for key in ('A', 'B', 'D'))
    result = from_design(design, root=root)
    if kind == 'swap':
        a, b = b, a
    data = '\n'.join(' '.join(map(str, m[i:i + 4]))
                     for m in (a, b, d) for i in range(0, 16, 4)) + '\n'
    expected = '\n'.join(' '.join(map(str, result[i:i + 4]))
                         for i in range(0, 16, 4)) + '\n'
    return {'input.txt': data, 'expected.txt': expected}


def operand_case(design, *, root=ROOT):
    name = design['instruction']
    family = registry(root)[name]['semantic_family']
    inputs = operand_inputs(design, root=root)
    dtype = design['dtype']
    csrs = {}
    flags = {}
    if family in ('integer_elementwise', 'bitwise'):
        values, saturated = integer_result(design, family, root=root)
        outputs = {'D': values}
        csrs['amexsat'] = 0
        flags['amexsat'] = saturated | design.get('initial_amexsat', 0)
    elif family == 'rearrangement':
        outputs = rearrangement.evaluate(name, inputs, integer_type(dtype))
        csrs['amexsat'] = flags['amexsat'] = 0
    elif family == 'floating' and dtype == 'f32':
        if design.get('approximation'):
            values, accrued = floating.finite_reference(name, inputs), 0
        else:
            values, accrued = floating.evaluate(name, inputs)
        outputs = {'D': values}
        csrs['amefflags'] = design.get('initial_amefflags', 0)
        flags['amefflags'] = accrued | csrs['amefflags']
    else:
        raise ValueError('No implemented operand reference: ' + name)
    fields = {}
    tiles = {}
    registers = {'A': ('ms1', 0), 'B': ('ms2', 1), 'D': ('md', 2)}
    for key, (field, number) in registers.items():
        if key in inputs:
            fields[field] = number
            tiles[f'm{number}'] = inputs[key]
    expect = dict(tiles, amestatus=0, **flags)
    for key, value in outputs.items():
        expect[f'm{registers[key][1]}'] = value
    case = {'instruction': name, 'fields': fields, 'tiles': tiles}
    if 'scalar' in inputs:
        fields['rs1'] = 10
        case['registers'] = {'a0': inputs['scalar']}
        expect['a0'] = inputs['scalar']
        if family in ('integer_elementwise', 'bitwise') and name.split('.')[0] not in SHIFTS:
            csrs['amestype'] = {'i32': '0x40000020', 'u32': '0x20'}.get(dtype, dtype)
            expect['amestype'] = csrs['amestype']
        elif family == 'floating':
            csrs['amestype'] = '0x20300120'
            expect['amestype'] = csrs['amestype']
    case.update(types={key: dtype for key in tiles}, csrs=csrs, expect=expect)
    if design.get('observe_state', False):
        return research_state(case, design, flags)
    if design.get('state_probe'):
        case['state_probe'] = design['state_probe']
        flags = design['state_probe']['fflags']
        expect.update(fflags_before=flags, fflags_after=flags,
                      amefflags_before=csrs['amefflags'])
    if design.get('approximation'):
        case['approximation'] = design['approximation']
    return case


def derived(item, *, root=ROOT):
    folder = root / item['path']
    design = load(folder / 'design.json')
    if any(design.get(k) != item[k] for k in ('instruction', 'section', 'kind')):
        raise ValueError('Design identity mismatch: ' + item['id'])
    reference = item.get('reference')
    if reference == 'exact_i32_product':
        case = make_case(design, root=root)
        pairs = (paired_inputs(design, item['kind'], root=root)
                 if item.get('ame') == 'native' and item['instruction'] == 'mmulacc.2d'
                 else {})
    elif reference == 'exact_f32_matmul':
        case, pairs = exact_f32_matmul_case(design, root=root), {}
    elif reference in ('standard_i32_product', 'standard_f32_product'):
        if (design['dtype'] == 'f32') != (reference == 'standard_f32_product'):
            raise ValueError('Standard product reference and datatype differ')
        case, pairs = standard_product_case(design, root=root), {}
    elif reference in ('integer_elementwise', 'integer_structural', 'f32_sqrt', 'f32_exact', 'f32_measurement'):
        families = {'integer_elementwise': ('integer_elementwise', 'bitwise'),
                    'integer_structural': ('rearrangement',),
                    'f32_sqrt': ('floating',), 'f32_exact': ('floating',),
                    'f32_measurement': ('floating',)}
        if registry(root)[item['instruction']]['semantic_family'] not in families[reference]:
            raise ValueError('Reference and semantic family differ: ' + item['id'])
        if reference in ('f32_sqrt', 'f32_exact') and (
                (reference == 'f32_sqrt') != (item['instruction'] == 'msqrt.ew')):
            raise ValueError('Floating reference mode differs: ' + item['id'])
        if bool(design.get('approximation')) != (reference == 'f32_measurement'):
            raise ValueError('Approximation policy differs from reference mode')
        if item.get('ame') == 'native' and r4_contract(item) is None:
            raise ValueError('No compatible native leaf-kernel signature: ' + item['id'])
        case = operand_case(design, root=root)
        pairs = {}
    else:
        raise ValueError('No implemented generator for ' + item['id'])
    return case, case['expect'], pairs


def variation_metadata(item, design):
    """Compare actual operand changes and independently computed results."""
    if item['kind'] not in ('variation', 'extra', 'swap'):
        return {}
    folder = ROOT / item['path']
    base = load(folder.parent / 'base/design.json')
    if design.get('variation_of') != 'base':
        raise ValueError('Variation must reference base: ' + item['id'])
    legacy = item.get('reference') == 'exact_i32_product'
    if legacy:
        keys = ('A', 'B', 'D', 'scalar')
        changes = [k for k in keys if base[k] != design[k]]
        before, after = from_design(base), from_design(design)
        if item['kind'] == 'swap' and (
                design['A'] != base['B'] or design['B'] != base['A']
                or design['D'] != base['D'] or design['scalar'] != base['scalar']
                or before == after):
            raise ValueError('AB/BA pair does not preserve inputs and swap operands')
    else:
        for key in ('instruction', 'section', 'dtype', 'profile', 'layout',
                    'initial_status'):
            if base.get(key) != design.get(key):
                raise ValueError('Variation changes non-operand condition: ' + key)
        old, new = base['operands'], design['operands']
        if old.keys() != new.keys():
            raise ValueError('Variation changes operand set')
        changes = [k for k in old if old[k] != new[k]]
        old_case, new_case = operand_case(base), operand_case(design)
        before, after = old_case['expect'], new_case['expect']
    if not changes or (item['kind'] == 'variation' and len(changes) != 1):
        raise ValueError('Variation must change one declared operand: ' + item['id'])

    def changed_indices(x, y):
        return [i for i, (a, b) in enumerate(zip(x, y)) if a != b]

    if legacy:
        changed = changed_indices(before, after)
        return {'changed_inputs': changes, 'changed_output_indices': changed,
                'unchanged_output_indices': [i for i in range(len(before))
                                             if i not in changed]}
    targets = ('m2',) if 'md' in old_case['fields'] else ('m0', 'm1')
    changed = {name: changed_indices(before[name], after[name]) for name in targets}
    unchanged = {name: [i for i in range(len(before[name])) if i not in changed[name]]
                 for name in targets}
    states = [name for name, value in before.items() if not isinstance(value, list)]
    return {'changed_inputs': changes,
            'changed_output_indices': changed['m2'] if len(targets) == 1 else changed,
            'unchanged_output_indices': unchanged['m2'] if len(targets) == 1 else unchanged,
            'changed_states': sorted(name for name in states if before[name] != after[name]),
            'unchanged_states': sorted(name for name in states if before[name] == after[name])}


def manual_variation_metadata(base, case):
    """Record actual input changes and all declared output observations."""
    def changed_paths(old, new, prefix):
        if old == new:
            return []
        if isinstance(old, dict) and isinstance(new, dict):
            return [path for key in sorted(old.keys() | new.keys())
                    for path in changed_paths(old.get(key), new.get(key),
                                              f'{prefix}.{key}')]
        if isinstance(old, list) and isinstance(new, list) and len(old) == len(new):
            return [path for i, (a, b) in enumerate(zip(old, new))
                    for path in changed_paths(a, b, f'{prefix}[{i}]')]
        return [prefix]

    keys = sorted((base.keys() | case.keys()) - {'instruction', 'expect'})
    changes = [k for k in keys if base.get(k) != case.get(k)]
    paths = [path for key in changes for path in
             changed_paths(base.get(key), case.get(key), key)]
    if len(paths) != 1:
        raise ValueError('Manual variation must change one input path')
    before, after = base.get('expect', {}), case.get('expect', {})
    if before.keys() != after.keys():
        raise ValueError('Manual variation changes observation set')
    changed, unchanged = {}, {}
    changed_states, unchanged_states = [], []
    for name, old in before.items():
        new = after[name]
        if isinstance(old, list):
            if not isinstance(new, list) or len(old) != len(new):
                raise ValueError('Manual variation changes observation width: ' + name)
            changed[name] = [i for i, (a, b) in enumerate(zip(old, new)) if a != b]
            unchanged[name] = [i for i in range(len(old)) if i not in changed[name]]
        elif isinstance(new, list):
            raise ValueError('Manual variation changes observation type: ' + name)
        else:
            (changed_states if old != new else unchanged_states).append(name)
    return {'changed_inputs': changes,
            'changed_input_paths': paths,
            'changed_output_indices': changed, 'unchanged_output_indices': unchanged,
            'changed_states': sorted(changed_states),
            'unchanged_states': sorted(unchanged_states)}


def validate_probe(case, case_id):
    """Check the generated source using the unchanged official probe."""
    from .probe import build
    assembly, checker = build(case)
    if (f'ztt_target:\n.4byte 0x{machine_word(case):08x}' not in assembly
            or ('expect_trap' not in case and 'PASS case' not in checker)):
        raise ValueError('Official source generation differs: ' + case_id)


def generate(items, *, groups=None):
    # Finish all derivation and variation checks before writing any files.
    pending = []
    for item in items:
        if item.get('reference') in ('manual', 'manual_control'):
            continue
        folder = ROOT / item['path']
        design = load(folder / 'design.json')
        case, golden, pairs = derived(item)
        design.update(variation_metadata(item, design))
        validate_probe(case, item['id'])
        pending.append((folder, design, case, golden, pairs, item['kind']))
    from .check import check

    # Stage complete outputs before replacing any live case files. Restore
    # previous bytes if writing or the existing final check raises.
    (ROOT / 'tmp').mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT / 'tmp') as temporary:
        staging = Path(temporary)
        updates = {}
        for folder, design, case, golden, pairs, kind in pending:
            values = {'case.json': case, 'golden.json': golden}
            if kind != 'base':
                values['design.json'] = design
            for name, value in values.items():
                path = folder / name
                staged = staging / path.relative_to(ROOT)
                dump(staged, value)
                updates[path] = staged
            for name, content in pairs.items():
                path = folder / name
                staged = staging / path.relative_to(ROOT)
                staged.parent.mkdir(parents=True, exist_ok=True)
                staged.write_text(content, encoding='utf-8')
                updates[path] = staged
        originals = {path: path.read_bytes() if path.is_file() else None
                     for path in updates}
        applied = []
        try:
            for path, staged in updates.items():
                if originals[path] == staged.read_bytes():
                    continue
                if path.exists():
                    staged.chmod(path.stat().st_mode & 0o777)
                staged.replace(path)
                applied.append(path)
            check(groups if groups is not None else
                  sorted({item['group'] for item in items}), baseline=False)
        except BaseException:
            for path in reversed(applied):
                if originals[path] is None:
                    path.unlink()
                else:
                    staged = staging / path.relative_to(ROOT)
                    staged.write_bytes(originals[path])
                    staged.chmod(path.stat().st_mode & 0o777)
                    staged.replace(path)
            raise
