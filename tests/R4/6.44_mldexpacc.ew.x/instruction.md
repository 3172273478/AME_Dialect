# §6.44 `mldexpacc.ew.x`

Formula: `D[i] = D[i] + B[i] × pow2(c)`.

Test data: nonzero initial D. Set scalar exponents 0 and 1; compare scaling B and adding to old D under the specification.

Data type: 4×4 i32, row-major, without overflow. Exponents are small nonnegative integers.

Initial state and readback: see each case's `case.json`.

## Additional cases

| Case | Type | Route | Research purpose |
| --- | --- | --- | --- |
| `scale-boundary` | i32 | native | Positive control for exponent scaling and accumulation boundary. |
| `extreme-exponent-qnan` | f32 | native (execution pending) | At exponent 2^31, preserve quiet NaN without NV |
| `scale-infinite-addend` | f32 | native (execution pending) | Add a finite scaled term to negative infinity; intermediate overflow must not change the result |
