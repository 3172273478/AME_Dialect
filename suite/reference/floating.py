"""Exact FP32 square root, integral rounding and specified special values."""
from fractions import Fraction
from decimal import Decimal, localcontext
import math
import struct


NV, DZ, NX = 0x10, 0x08, 0x01
CANONICAL_NAN = 0x7fc00000


def _value(bits):
    return Fraction(struct.unpack('<f', struct.pack('<I', bits))[0])


def sqrt_f32(bits):
    """Use exact rational comparisons, not a host sqrt or an arbitrary tolerance."""
    sign = bits >> 31
    exponent = (bits >> 23) & 0xff
    fraction = bits & 0x7fffff
    if exponent == 0xff and fraction:
        return CANONICAL_NAN, 0 if fraction & 0x400000 else NV
    if (bits & 0x7fffffff) == 0:
        return bits, 0
    if sign:
        return CANONICAL_NAN, NV
    if exponent == 0xff:
        return bits, 0
    value = _value(bits)
    low, high = 0, 0x7f7fffff
    while low < high:
        mid = (low + high + 1) // 2
        if _value(mid) ** 2 <= value:
            low = mid
        else:
            high = mid - 1
    if _value(low) ** 2 == value:
        return low, 0
    midpoint = (_value(low) + _value(low + 1)) / 2
    if midpoint ** 2 < value or (midpoint ** 2 == value and low & 1):
        low += 1
    return low, NX



POS_INF = 0x7f800000
NEG_INF = 0xff800000
ONE = 0x3f800000
SIGN = 0x80000000


def _bits(value):
    return struct.unpack('<I', struct.pack('<f', value))[0]


def _nan(bits):
    return (bits & 0x7fffffff) > POS_INF


def _nan_flags(bits):
    return NV if _nan(bits) and not bits & 0x400000 else 0


def round_integral(op, bits):
    if _nan(bits):
        return CANONICAL_NAN, _nan_flags(bits)
    if (bits & 0x7fffffff) in (0, POS_INF):
        return bits, 0
    value = _value(bits)
    result = {'mfrintm': math.floor, 'mfrintn': round,
              'mfrintp': math.ceil, 'mfrintz': math.trunc}[op](value)
    # The specified integral operation itself has an exact FP32 result.
    return (_bits(result) if result else bits & SIGN), 0


def special_value(op, bits):
    """Exact special-value rules only; ordinary approximations require an ULP bound."""
    if _nan(bits):
        return CANONICAL_NAN, _nan_flags(bits)
    magnitude = bits & 0x7fffffff
    sign = bits & SIGN
    if op == 'mcos':
        if magnitude == 0:
            return ONE, 0
        if magnitude == POS_INF:
            return CANONICAL_NAN, NV
    elif op == 'msin':
        if magnitude == 0:
            return bits, 0
        if magnitude == POS_INF:
            return CANONICAL_NAN, NV
    elif op == 'mtanh':
        if magnitude == 0:
            return bits, 0
        if magnitude == POS_INF:
            return sign | ONE, 0
    elif op == 'mexp2':
        if magnitude == 0:
            return ONE, 0
        if magnitude == POS_INF:
            return (0 if sign else POS_INF), 0
    elif op == 'mlog2':
        if magnitude == 0:
            return NEG_INF, DZ
        if sign:
            return CANONICAL_NAN, NV
        if magnitude == POS_INF:
            return POS_INF, 0
        if magnitude == ONE:
            return 0, 0
    elif op == 'mrec':
        if magnitude == 0:
            return sign | POS_INF, DZ
        if magnitude == POS_INF:
            return sign, 0
    elif op == 'mrsqrt':
        if magnitude == 0:
            return sign | POS_INF, DZ
        if sign:
            return CANONICAL_NAN, NV
        if magnitude == POS_INF:
            return 0, 0
    raise ValueError('Finite approximation requires documented ULP bound: ' + op)


def biased_log(op, source, bias):
    if _nan(source) or _nan(bias):
        return CANONICAL_NAN, _nan_flags(source) | _nan_flags(bias)
    term, flags = special_value('mlog2', source & 0x7fffffff)
    if (bias & 0x7fffffff) >= POS_INF:
        raise ValueError('Biased-log reference requires a finite bias')
    if term in (POS_INF, NEG_INF):
        return (term ^ SIGN if op == 'msublog2' else term), flags
    value = _value(bias)
    result = value if op == 'msublog2' else -value
    word = _bits(result)
    if _value(word) != result:
        raise ValueError('Biased-log special-value result must be exactly representable')
    return word, flags


def evaluate(name, inputs):
    """Evaluate one square with exact FP32 observations and accrued flags."""
    op = name.split('.')[0]
    words = inputs['B'] if 'scalar' in inputs else inputs['A']
    result = []
    flags = 0
    for i, word in enumerate(words):
        word &= 0xffffffff
        if op == 'msqrt':
            bits, accrued = sqrt_f32(word)
        elif op in ('mfrintm', 'mfrintn', 'mfrintp', 'mfrintz'):
            bits, accrued = round_integral(op, word)
        elif op in ('mlog2sub', 'msublog2'):
            bias = inputs['scalar'] if 'scalar' in inputs else inputs['B'][i]
            bits, accrued = biased_log(op, word, bias & 0xffffffff)
        else:
            bits, accrued = special_value(op, word)
        result.append(bits)
        flags |= accrued
    return result, flags


def int_to_f32(value):
    """The signed i32 input is exactly representable in binary64 before RNE packing."""
    if not -(1 << 31) <= value < 1 << 31:
        raise ValueError('Expected signed i32')
    word = _bits(value)
    return word, int(_value(word) != value)


def rounded_f32(value):
    """Round a high-precision rational approximation to FP32, ties to even."""
    sign = SIGN if value < 0 else 0
    value = abs(Fraction(value))
    low, high = 0, 0x7f7fffff
    while low < high:
        mid = (low + high + 1) // 2
        if _value(mid) <= value:
            low = mid
        else:
            high = mid - 1
    if low == 0x7f7fffff:
        if value == _value(low):
            return sign | low
        raise ValueError('Finite reference input outside measurement domain')
    midpoint = (_value(low) + _value(low + 1)) / 2
    if value > midpoint or (value == midpoint and low & 1):
        low += 1
    return sign | low


def finite_reference(name, inputs):
    """Independent RNE reference for moderate finite inputs; not an ULP contract."""
    op = name.split('.')[0]
    source = inputs['B'] if 'scalar' in inputs else inputs['A']

    def evaluate_one(word, bias, precision):
        with localcontext() as ctx:
            ctx.prec = precision
            x = Decimal(_value(word).numerator) / Decimal(_value(word).denominator)
            if op in ('mcos', 'msin'):
                if abs(x) > 2:
                    raise ValueError('Series reference domain is [-2,2]')
                term = total = Decimal(1) if op == 'mcos' else x
                n = 0 if op == 'mcos' else 1
                while abs(term) > Decimal(10) ** (-precision + 4):
                    term *= -x * x / ((n + 1) * (n + 2))
                    total += term
                    n += 2
                result = total
            elif op == 'mtanh':
                e = (2 * x).exp()
                result = (e - 1) / (e + 1)
            elif op == 'mexp2':
                result = Decimal(2) ** int(x) if x == int(x) else (x * Decimal(2).ln()).exp()
            elif op == 'mrec':
                result = 1 / x
            elif op == 'mrsqrt':
                result = 1 / x.sqrt()
            elif op in ('mlog2', 'mlog2sub', 'msublog2'):
                if op != 'mlog2':
                    x = abs(x)
                # Exact powers of two avoid a spurious residual at zero.
                frac = Fraction(x)
                num, den = frac.numerator, frac.denominator
                if num > 0 and num & (num - 1) == 0 and den & (den - 1) == 0:
                    result = Decimal(num.bit_length() - den.bit_length())
                else:
                    result = x.ln() / Decimal(2).ln()
                if bias is not None:
                    v = _value(bias)
                    b = Decimal(v.numerator) / Decimal(v.denominator)
                    result = result - b if op == 'mlog2sub' else b - result
            else:
                raise ValueError('Unsupported finite reference: ' + name)
            return rounded_f32(result)

    output = []
    for index, word in enumerate(source):
        bias = (inputs.get('scalar') if 'scalar' in inputs else inputs['B'][index]
                if op in ('mlog2sub', 'msublog2') else None)
        first = evaluate_one(word, bias, 64)
        if first != evaluate_one(word, bias, 96):
            raise ValueError('Finite reference did not stabilize at FP32')
        output.append(first)
    return output



def finite_measurement_nx(case, measured):
    """Determine NX for finite FP32 measurement inputs and observed values.

    Only the registered elementary functions and finite moderate domain are
    covered. This is independent of the rounded measurement reference.
    """
    fields = case['fields']
    op = case['instruction'].split('.')[0]
    scalar = 'rs1' in fields
    source = case['tiles'][f"m{fields['ms2' if scalar else 'ms1']}"]
    biased = op in ('mlog2sub', 'msublog2')
    if biased:
        bias = ([case['registers'][f"a{fields['rs1'] - 10}"]] * len(source)
                if scalar else case['tiles'][f"m{fields['ms2']}"])
    else:
        bias = [0] * len(source)
    if len(source) != len(bias) or len(source) != len(measured):
        return None
    if any(type(word) is not int or not 0 <= word <= 0xffffffff
           or (word & 0x7fffffff) >= POS_INF
           for word in (*source, *bias, *measured)):
        return None

    nx = bool(case.get('csrs', {}).get('amefflags', 0) & NX)
    for source_word, bias_word, measured_word in zip(source, bias, measured):
        x, b, actual = map(_value, (source_word, bias_word, measured_word))
        if abs(x) > 128 or abs(b) > 128:
            return None
        if op in ('msin', 'mcos', 'mtanh'):
            # For a nonzero rational input these values are not rational.
            unequal = x != 0 or actual != (1 if op == 'mcos' else 0)
        elif op == 'mexp2':
            unequal = (x.denominator != 1 or actual != Fraction(2) ** int(x))
        elif op == 'mrec' and x != 0:
            unequal = actual * x != 1
        elif op == 'mrsqrt' and x > 0:
            unequal = actual <= 0 or actual * actual * x != 1
        elif op in ('mlog2', 'mlog2sub', 'msublog2'):
            x = abs(x) if biased else x
            if x <= 0:
                return None
            num, den = x.numerator, x.denominator
            if num & (num - 1) or den & (den - 1):
                unequal = True
            else:
                exact = num.bit_length() - den.bit_length()
                if biased:
                    exact = exact - b if op == 'mlog2sub' else b - exact
                unequal = actual != exact
        else:
            return None
        nx |= unequal
    return int(nx)


def round_product(value, zero_sign=0):
    """Round an exact finite product expression to FP32 RNE and accrue flags."""
    if not value:
        return zero_sign, 0
    sign = SIGN if value < 0 else 0
    magnitude = abs(value)
    maximum = _value(0x7f7fffff)
    if magnitude >= maximum + (1 << 103):
        return sign | POS_INF, 0x04 | NX
    if magnitude >= maximum:
        return sign | 0x7f7fffff, NX if magnitude != maximum else 0
    word = rounded_f32(value)
    flags = NX if _value(word) != value else 0
    if flags and (word & 0x7fffffff) < 0x00800000:
        flags |= 0x02
    return word, flags


def finite_product(op, a, b, d):
    """Exact standard same-type FP32 RNE products, including special values."""
    if not len(a) == len(b) == len(d) or not a:
        raise ValueError('FP32 product operands must have equal nonzero lengths')
    result, flags = [], 0
    for x, y, old in zip(a, b, d):
        x, y, old = (word & 0xffffffff for word in (x, y, old))
        if op in ('mmul', 'mmulneg', 'mmulacc', 'mmulaccneg'):
            lhs, rhs = x, y
            addend = old if op.startswith('mmulacc') else None
        elif op in ('mmuladd', 'mmulsub'):
            lhs, rhs, addend = y, old, x
        else:
            raise ValueError('Unsupported FP32 product: ' + op)
        operands = (lhs, rhs) if addend is None else (lhs, rhs, addend)
        invalid = any(_nan_flags(word) for word in operands)
        lmag, rmag = lhs & ~SIGN, rhs & ~SIGN
        invalid |= (lmag == 0 and rmag == POS_INF or
                    rmag == 0 and lmag == POS_INF)
        sign = (lhs ^ rhs) & SIGN
        if op in ('mmulneg', 'mmulaccneg', 'mmulsub'):
            sign ^= SIGN
        infinite = (lmag == POS_INF or rmag == POS_INF) and not (
            _nan(lhs) or _nan(rhs) or invalid)
        if infinite and addend is not None and (addend & ~SIGN) == POS_INF:
            invalid |= bool((addend ^ sign) & SIGN)
        if invalid or any(_nan(word) for word in operands):
            word, accrued = CANONICAL_NAN, NV if invalid else 0
        elif infinite:
            word, accrued = sign | POS_INF, 0
        elif addend is not None and (addend & ~SIGN) == POS_INF:
            word, accrued = addend, 0
        else:
            exact = abs(_value(lhs) * _value(rhs))
            if sign:
                exact = -exact
            zero_sign = sign
            if addend is not None:
                # RNE exact cancellation is +0, except -0 plus -0.
                zero_sign = SIGN if (not exact and sign and addend == SIGN) else 0
                exact += _value(addend)
            word, accrued = round_product(exact, zero_sign)
        result.append(word)
        flags |= accrued
    return result, flags



def scale_acc_f32(source, exponent, old):
    """Exact D + B * 2**c, with a zero-extended RV64 control exponent."""
    source &= 0xffffffff
    old &= 0xffffffff
    exponent &= (1 << 64) - 1
    if _nan(source) or _nan(old):
        return CANONICAL_NAN, _nan_flags(source) | _nan_flags(old)
    sign = source & SIGN
    if (source & ~SIGN) == POS_INF:
        if (old & ~SIGN) == POS_INF and (source ^ old) & SIGN:
            return CANONICAL_NAN, NV
        return source, 0
    if (old & ~SIGN) == POS_INF:
        return old, 0
    if not (source & ~SIGN):
        return old if old & ~SIGN else source & old & SIGN, 0
    # Even the least positive FP32 subnormal scaled by 2**278 exceeds
    # twice the maximum finite magnitude. A finite old D cannot cancel it.
    if exponent >= 278:
        return sign | POS_INF, 0x04 | NX
    return round_product(_value(source) * (1 << exponent) + _value(old))


def f32_to_integer(bits, dtype):
    """Evaluate an accepted finite, in-range FP32-to-integer conversion."""
    from .integer import round_fraction

    if (bits & 0x7fffffff) >= POS_INF:
        raise ValueError('Non-finite integer conversion requires a separate contract')
    value = _value(bits)
    discarded = value.denominator.bit_length() - 1
    result = round_fraction(value.numerator, discarded, dtype.rounding)
    low = -(1 << (dtype.width - 1)) if dtype.signed else 0
    high = (1 << (dtype.width - int(dtype.signed))) - 1
    if not low <= result <= high:
        raise ValueError('Out-of-range integer conversion requires a separate contract')
    return result, NX if value != result else 0
