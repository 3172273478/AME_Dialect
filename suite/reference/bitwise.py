"""Integer raw-bit operations and shifts."""
from .integer import interpret, raw_bits


SHIFTS = {'msll', 'msra', 'msrl'}


def evaluate(op, a, b, width):
    a, b = raw_bits(a, width), raw_bits(b, width)
    if op == 'mand':
        result = a & b
    elif op == 'mandnot':
        result = a & ~b
    elif op == 'mor':
        result = a | b
    elif op == 'mornot':
        result = a | ~b
    elif op == 'mxor':
        result = a ^ b
    elif op == 'msll':
        result = a << (b % width)
    elif op == 'msra':
        result = interpret(a, width, True) >> (b % width)
    elif op == 'msrl':
        result = a >> (b % width)
    else:
        raise ValueError('No bitwise reference for ' + op)
    return raw_bits(result, width)
