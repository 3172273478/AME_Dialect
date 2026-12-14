# §6.74 `mmulacc.ew.x`

Formula: `D[i] = D[i] + c × B[i]`.

Test data: fixed scalar, varied inputs and nonzero initial D. Compare old D plus product; check preservation when a product is zero.

Data type: 4×4 i32, row-major, without overflow.

Initial state and readback: see each case's `case.json`.

## Additional cases

| Case | Type | Route | Research purpose |
| --- | --- | --- | --- |
| `wrap-boundary` | i32 | native | 32-bit nonsaturating complete expression and signed boundaries. |
| `saturation-boundary` | 0x60000020 | native | Saturating descriptor: complete expression, upper/lower bounds and SAT. |
