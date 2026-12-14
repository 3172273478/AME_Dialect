# §6.85 `mmulneg.ew.x`

Formula: `D[i] = -(c × B[i])`.

Test data: fixed scalar and varied positive, negative and zero values; verify negation of the product, with at least one nonzero product.

Data type: 4×4 i32, row-major, without overflow.

Initial state and readback: see each case's `case.json`.

## Additional cases

| Case | Type | Route | Research purpose |
| --- | --- | --- | --- |
| `wrap-boundary` | i32 | native | 32-bit nonsaturating complete expression and signed boundaries. |
