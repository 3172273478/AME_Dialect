"""Exact signed 32-bit arithmetic."""


def checked(value):
    if not -(1 << 31) <= value < (1 << 31):
        raise ValueError('Outside the exact i32 reference domain')
    return value


def raw_bits(value, width):
    return value & ((1 << width) - 1)


def interpret(value, width, signed):
    value = raw_bits(value, width)
    if signed and value & (1 << (width - 1)):
        return value - (1 << width)
    return value


def round_fraction(value, discarded, mode):
    """Round an exact signed integer divided by 2**discarded (section 6.1.4)."""
    if discarded < 0:
        raise ValueError('Negative discarded bit count')
    if not discarded:
        return value
    divisor = 1 << discarded
    quotient, remainder = divmod(value, divisor)
    if mode == 'RNU':
        return quotient + (2 * remainder >= divisor)
    if mode == 'RNE':
        return quotient + (2 * remainder > divisor or
                           (2 * remainder == divisor and quotient & 1))
    if mode == 'RDN':
        return quotient
    if mode == 'ROD':
        return quotient | bool(remainder)
    raise ValueError('Unknown integer rounding mode: ' + mode)


def convert(value, dtype):
    """Return destination raw bits and whether this conversion saturated."""
    low = -(1 << (dtype.width - 1)) if dtype.signed else 0
    high = (1 << (dtype.width - int(dtype.signed))) - 1
    saturated = dtype.saturating and not low <= value <= high
    if saturated:
        value = min(high, max(low, value))
    return raw_bits(value, dtype.width), saturated
