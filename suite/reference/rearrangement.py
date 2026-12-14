"""Single-square integer structural operations (Ztt sections 6.25-6.116)."""
from .integer import interpret, raw_bits


def evaluate(name, inputs, dtype):
    """Return logical destinations after a source snapshot and ordered updates."""
    if dtype.width != 32 or dtype.saturating:
        raise ValueError('Structural reference supports non-saturating 32-bit integers')
    n = 4
    op, axis = name.split('.')[:2]
    a = inputs.get('A', [])
    b = inputs.get('B', [])
    d = inputs.get('D', [])
    signed = dtype.signed

    def numeric(word):
        return interpret(word, 32, signed)

    if op in ('mrowzip', 'mrowunzip', 'mcolzip', 'mcolunzip'):
        columns = op.startswith('mcol')
        unzip = 'unzip' in op
        first, second = [0] * 16, [0] * 16
        for i in range(n):
            def offset(k):
                return n * i + k if columns else n * k + i

            left = [a[offset(k)] for k in range(n)]
            right = [b[offset(k)] for k in range(n)]
            if unzip:
                combined = left + right
                x, y = combined[::2], combined[1::2]
            else:
                combined = [v for pair in zip(left, right) for v in pair]
                x, y = combined[:n], combined[n:]
            for k in range(n):
                first[offset(k)], second[offset(k)] = x[k], y[k]
        return {'A': first, 'B': second}

    result = list(d)
    if op.startswith(('mreduce', 'mprefix')):
        prefix = op.startswith('mprefix')
        fold = op.removeprefix('mprefix' if prefix else 'mreduce')
        for i in range(n):
            indices = ([n * i + k for k in range(n)] if axis == 'row'
                       else [n * k + i for k in range(n)])
            acc = numeric(a[indices[0]])
            result[indices[0]] = raw_bits(acc, 32)
            for index in indices[1:]:
                value = numeric(a[index])
                if fold == 'add':
                    acc = numeric(acc + value)
                elif fold == 'max':
                    acc = max(acc, value)
                elif fold == 'min':
                    acc = min(acc, value)
                else:
                    raise ValueError(name)
                result[index] = raw_bits(acc, 32)
            if not prefix:
                for index in indices:
                    result[index] = raw_bits(acc, 32)
        return {'D': result}

    for k in range(n * n):
        i, j = divmod(k, n)
        if op == 'mrowid':
            result[k] = i
        elif op == 'mcolid':
            result[k] = j
        elif op in ('mrowshift', 'mcolshift'):
            offset = interpret(inputs['scalar'], 32, True)
            row = i + offset if op == 'mrowshift' else i
            col = j + offset if op == 'mcolshift' else j
            result[k] = b[n * row + col] if 0 <= row < n and 0 <= col < n else 0
        elif op in ('mrowgather', 'mcolgather'):
            index = raw_bits(b[k], 32) % n
            result[k] = a[n * index + j if op == 'mrowgather' else n * i + index]
        elif op in ('mrowscatadd', 'mcolscatadd', 'mrowscatmax', 'mcolscatmax'):
            index = raw_bits(b[k], 32) % n
            target = n * index + j if op.startswith('mrow') else n * i + index
            old, value = numeric(result[target]), numeric(a[k])
            result[target] = raw_bits(old + value if op.endswith('add')
                                      else max(old, value), 32)
        else:
            raise ValueError('No structural reference for ' + name)
    return {'D': result}
