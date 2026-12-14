# §6.76 `mmulaccneg.ew`

Formula: `D[i] = D[i] - A[i] × B[i]`.

Test data: nonzero initial D. Compare old D minus product; check preservation when a product is zero.

Data type: 4×4 i32, row-major, without overflow.

Initial state and readback: see each case's `case.json`.

## Additional cases

| Case | Type | Route | Research purpose |
| --- | --- | --- | --- |
| `wrap-boundary` | i32 | native | 32-bit nonsaturating complete expression and signed boundaries. |
| `saturation-boundary` | 0x60000020 | native | Saturating descriptor: complete expression, upper/lower bounds and SAT. |
| `fused-rounding` | f32 | native (execution pending) | FP32 fused negative-product accumulation: single rounding. |
