"""Exact integer elementwise products and fused expressions."""
from .integer import checked


def evaluate(name, a, b, d, scalar=None):
    if not len(a) == len(b) == len(d) or not a:
        raise ValueError('Elementwise operands must have equal nonzero lengths')
    result = []
    for x, y, z in zip(a, b, d):
        if name.endswith('.x'):
            x = scalar
        op = name.split('.')[0]
        result.append(checked(product_value(op, x, y, z)))
    return result


def product_value(op, a, b, old):
    """Exact expression before the single destination conversion (section 6.2.2)."""
    if op == 'mmul':
        return a * b
    if op == 'mmulneg':
        return -a * b
    if op == 'mmulacc':
        return old + a * b
    if op == 'mmulaccneg':
        return old - a * b
    if op == 'mmuladd':
        return a + b * old
    if op == 'mmulsub':
        return a - b * old
    raise ValueError(op)


def integer_value(op, a, b, old, rounding):
    """Standard integer arithmetic and predicates (sections 6.9-6.134)."""
    from .integer import round_fraction

    if op == 'mabs':
        return abs(a)
    if op == 'mabsdiff':
        return abs(a - b)
    if op == 'madd':
        return a + b
    if op == 'msub':
        return b - a
    if op == 'mhdiff':
        return round_fraction(b - a, 1, rounding)
    if op == 'mmean':
        return round_fraction(a + b, 1, rounding)
    if op == 'mmax':
        return max(a, b)
    if op == 'mmin':
        return min(a, b)
    if op == 'mcmovge':
        return b if a >= 0 else old
    if op == 'mcmovlt':
        return b if a < 0 else old
    if op == 'mselge':
        return b if a >= 0 else 0
    if op == 'msellt':
        return b if a < 0 else 0
    if op == 'mcmpge':
        return -1 if a >= b else 0
    if op == 'mcmplt':
        return -1 if a < b else 0
    raise ValueError('No integer reference for ' + op)
