"""Single square matrix product with an initial accumulator."""
from itertools import combinations

from .floating import _value, rounded_f32
from .integer import checked


def evaluate(name, a, b, d):
    if not len(a) == len(b) == len(d) == 16:
        raise ValueError('Matrix product requires three 4x4 tiles')
    if name not in {
        'mmulacc.2d', 'mmulaccneg.2d', 'mmulatacc.2d',
        'mmulataccneg.2d', 'mmulbtacc.2d', 'mmulbtaccneg.2d',
    }:
        raise ValueError(name)
    n = 4
    result = []
    for i in range(n):
        for j in range(n):
            seed = d[n * i + j]
            products = []
            for k in range(n):
                x = a[n * k + i] if 'mulat' in name else a[n * i + k]
                y = b[n * j + k] if 'mulbt' in name else b[n * k + j]
                product = checked(x * y)
                products.append(checked(-product) if 'neg' in name else product)
            # The extrema over all subsets bound every possible fold order.
            low = sum(p for p in products if p < 0)
            high = sum(p for p in products if p > 0)
            for value in (low, high, seed + low, seed + high):
                checked(value)
            result.append(seed + sum(products))
    return result


def evaluate_f32(name, a, b, d):
    """Exact finite FP32 products and sums, independent of fold order.

    The narrow domain deliberately excludes subnormals, non-finite values,
    rounding differences and a zero final result with ambiguous sign.
    """
    if name not in {
        'mmulacc.2d', 'mmulaccneg.2d', 'mmulatacc.2d',
        'mmulataccneg.2d', 'mmulbtacc.2d', 'mmulbtaccneg.2d',
    }:
        raise ValueError(name)

    def decode(words):
        if len(words) != 16 or any(
                type(word) is not int or not 0 <= word < (1 << 32)
                or (word != 0 and not 0x00800000 <= (word & 0x7fffffff) < 0x7f800000)
                for word in words):
            raise ValueError('FP32 2D exact domain requires normal numbers or +0')
        return [_value(word) for word in words]

    def exact_word(value):
        word = rounded_f32(value)
        if (_value(word) != value or
                (word != 0 and (word & 0x7fffffff) < 0x00800000)):
            raise ValueError('FP32 2D intermediate outside exact normal domain')
        return word

    a, b, d = map(decode, (a, b, d))
    result = []
    for i in range(4):
        for j in range(4):
            products = []
            for k in range(4):
                x = a[4 * k + i] if 'mulat' in name else a[4 * i + k]
                y = b[4 * j + k] if 'mulbt' in name else b[4 * k + j]
                products.append((-1 if 'neg' in name else 1) * x * y)
            seed = d[4 * i + j]
            # Any partial sum of products, with or without the seed, must
            # remain exactly representable for every permitted fold order.
            for size in range(5):
                for subset in combinations(products, size):
                    partial = sum(subset)
                    exact_word(partial)
                    exact_word(seed + partial)
            value = seed + sum(products)
            if not value:
                raise ValueError('Zero final result outside the exact 2D domain')
            result.append(exact_word(value))
    return result
