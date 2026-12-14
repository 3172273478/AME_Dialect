# §6.84 `mmulneg.ew`

Formula: `D[i] = -(A[i] × B[i])`.

Test data: positive, negative and zero values; verify negation of the product, with at least one nonzero product.

Data type: 4×4 i32, row-major, without overflow.

Initial state and readback: see each case's `case.json`.

## Additional cases

| Case | Type | Route | Research purpose |
| --- | --- | --- | --- |
| `wrap-boundary` | i32 | native | 32-bit nonsaturating complete expression and signed boundaries. |
| `saturation-boundary` | 0x60000020 | native | Saturating descriptor: complete expression, upper/lower bounds and SAT. |
