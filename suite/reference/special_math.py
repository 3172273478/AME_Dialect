"""Exact nonnegative small exponents for the current i32 cases."""
from .integer import checked


def scale(value, exponent):
    if not 0 <= exponent <= 8:
        raise ValueError('Exponent outside the implemented reference domain')
    return checked(value * (1 << exponent))


def evaluate(name, a, b, d, scalar=None):
    if not len(a) == len(b) == len(d) or not a:
        raise ValueError('Scale operands must have equal nonzero lengths')
    if name == 'mldexpacc.ew':
        return [checked(z + scale(x, y)) for x, y, z in zip(a, b, d)]
    if name == 'mldexpacc.ew.x':
        return [checked(z + scale(y, scalar)) for y, z in zip(b, d)]
    raise ValueError(name)
