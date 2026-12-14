# §6.43 `mldexpacc.ew`

Formula: `D[i] = D[i] + A[i] × pow2(B[i])`.

Test data: nonzero initial D, exponents 0 and 1; compare power-of-two scaling followed by accumulation under the specified type rules.

Data type: 4×4 i32, row-major, without overflow. Exponents are small nonnegative integers.

Initial state and readback: see each case's `case.json`.

## Additional cases

| Case | Type | Route | Research purpose |
| --- | --- | --- | --- |
| `scale-boundary` | i32 | native | Positive exponent scaling followed by accumulation and low-bit result. |
| `scale-single-conversion` | 0x60000020 | native | Positive exponent scaling with out-of-range intermediate but representable final result. |
