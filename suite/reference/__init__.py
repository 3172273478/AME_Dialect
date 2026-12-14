"""Independent, bounded scalar reference functions."""
from .integer import checked
from ..common import ROOT
from ..inventory import encoding_rows, registry
from .matmul import evaluate as matmul
from .elementwise import evaluate as elementwise
from .special_math import evaluate as special_math


def from_design(design, *, root=ROOT):
    if (design.get('dtype') != 'i32' or design.get('profile') != 'gem5-default'
            or design.get('layout') != 'row-major'
            or type(design.get('initial_status')) is not int
            or design['initial_status'] != 0):
        raise ValueError('Reference requires row-major i32, gem5-default and initial status 0')
    name = design['instruction']
    a, b, d = (design[key] for key in ('A', 'B', 'D'))
    if not len(a) == len(b) == len(d) == 16:
        raise ValueError('The implemented reference domain is one 4x4 i32 tile')
    for value in [*a, *b, *d]:
        if type(value) is not int:
            raise ValueError('Expected signed i32 integers')
        checked(value)
    if name.endswith('.x'):
        if type(design.get('scalar')) is not int:
            raise ValueError('Expected an integer scalar')
        checked(design['scalar'])
    family = registry(root)[name]['semantic_family']
    if family == 'matmul':
        return matmul(name, a, b, d)
    if family == 'special_math':
        return special_math(name, a, b, d, design.get('scalar'))
    if family == 'elementwise':
        return elementwise(name, a, b, d, design.get('scalar'))
    raise ValueError('No exact product reference for ' + name)


def operand_inputs(design, *, root=ROOT):
    """Validate the official fixed-profile, single-square probe inputs."""
    if (design.get('profile') != 'gem5-default'
            or design.get('layout') != 'row-major'
            or type(design.get('initial_status')) is not int
            or design['initial_status'] != 0):
        raise ValueError('Reference requires the fixed profile and initial status 0')
    inputs = design['operands']
    fields = {part.split('@')[0] for part in
              encoding_rows(root)[design['instruction']]['fields'].split()}
    operand_names = {'ms1': 'A', 'ms2': 'B', 'md': 'D', 'rs1': 'scalar'}
    allowed = {operand_names[field] for field in fields}
    if set(inputs) != allowed:
        raise ValueError('Operand set differs from instruction form')
    for name in allowed - {'scalar'}:
        values = inputs[name]
        if (not isinstance(values, list) or len(values) != 16
                or any(type(v) is not int or
                not -(1 << 31) <= v < (1 << 32) for v in values)):
            raise ValueError('Expected 16 raw or signed 32-bit words: ' + name)
    scalar = inputs.get('scalar', 0)
    if type(scalar) is not int or not -(1 << 63) <= scalar < (1 << 64):
        raise ValueError('Scalar does not fit XLEN')
    return inputs


def integer_result(design, family, *, root=ROOT):
    """Evaluate explicit same-type operands; return raw words and sticky SAT."""
    from .datatype import integer_type

    dtype = integer_type(design['dtype'])
    if dtype.width != 32:
        raise ValueError('Integer probe requires one 32-bit square')
    inputs = operand_inputs(design, root=root)
    return _integer_result(design, family, inputs)


def _integer_result(design, family, inputs):
    from .datatype import integer_type
    from .integer import convert, interpret, raw_bits
    from .elementwise import integer_value
    from .bitwise import evaluate as bitwise, SHIFTS

    dtype = integer_type(design['dtype'])
    op = design['instruction'].split('.')[0]
    scalar = inputs.get('scalar', 0)
    if family == 'bitwise' and dtype.saturating:
        raise ValueError('Raw-bit reference uses a non-saturating descriptor')
    result = []
    saturated = False
    for i, old in enumerate(inputs['D']):
        a = inputs['A'][i] if 'A' in inputs else scalar
        b = inputs['B'][i] if 'B' in inputs else 0
        if family == 'bitwise':
            if op in SHIFTS and 'scalar' in inputs:
                a, b = b, scalar
            word = bitwise(op, a, b, dtype.width)
        elif family == 'integer_elementwise':
            a, b, old = (interpret(v, dtype.width, dtype.signed)
                         for v in (a, b, old))
            value = integer_value(op, a, b, old, dtype.rounding)
            if op in ('mcmpge', 'mcmplt'):
                word = raw_bits(value, dtype.width)
            else:
                word, sat = convert(value, dtype)
                saturated |= sat
        else:
            raise ValueError('Unknown integer semantic family: ' + family)
        result.append(word)
    return result, int(saturated)


def standard_product_result(design):
    """Single-square standard products, excluding implementation-defined 2D folds."""
    from .datatype import integer_type
    from .integer import convert, interpret
    from .elementwise import product_value
    from .floating import finite_product, scale_acc_f32

    if (design.get('profile') != 'gem5-default'
            or design.get('layout') != 'row-major'
            or design.get('initial_status') != 0):
        raise ValueError('Standard product requires the fixed single-square profile')
    name = design['instruction']
    op = name.split('.')[0]
    if not name.endswith(('.ew', '.ew.x')):
        raise ValueError('Standard product does not define 2D accumulation')
    a, b, d = (design[key] for key in ('A', 'B', 'D'))
    if any(len(tile) != 16 or any(type(v) is not int or
           not -(1 << 31) <= v < (1 << 32) for v in tile) for tile in (a, b, d)):
        raise ValueError('Expected one square of 32-bit words per operand')
    scalar = design.get('scalar')
    if name.endswith('.x') and (type(scalar) is not int
                                or not -(1 << 63) <= scalar < (1 << 63)):
        raise ValueError('Expected signed XLEN scalar')
    if design['dtype'] == 'f32':
        if name == 'mldexpacc.ew.x':
            values, flags = [], 0
            for source, old in zip(b, d):
                word, accrued = scale_acc_f32(source, scalar, old)
                values.append(word)
                flags |= accrued
        elif name.endswith('.x') or op == 'mldexpacc':
            raise ValueError('Unreviewed FP32 product operand form')
        else:
            values, flags = finite_product(op, a, b, d)
        return values, {'amefflags': flags | design.get('initial_amefflags', 0),
                        'amexsat': design.get('initial_amexsat', 0)}
    dtype = integer_type(design['dtype'])
    if dtype.width != 32:
        raise ValueError('Standard product requires 32-bit storage')
    saturated = design.get('initial_amexsat', 0)
    result = []
    for x, y, old in zip(a, b, d):
        x, y, old = (interpret(v, 32, dtype.signed) for v in (x, y, old))
        if op == 'mldexpacc':
            value, exponent = (y, scalar) if name.endswith('.x') else (x, y)
            if not 0 <= exponent <= 8:
                raise ValueError('Only unambiguous nonnegative small exponents are reviewed')
            exact = old + value * (1 << exponent)
        else:
            if name.endswith('.x'):
                x = interpret(scalar, 32, dtype.signed)
            exact = product_value(op, x, y, old)
        word, sat = convert(exact, dtype)
        # Native checker prints signed i32 storage words, independent of descriptor.
        result.append(interpret(word, 32, True))
        saturated |= int(sat)
    return result, {'amexsat': saturated, 'amefflags': design.get('initial_amefflags', 0)}
