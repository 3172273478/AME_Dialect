# §6.86 `mmulsub.ew`

Formula: `D[i] = A[i] - B[i] × D[i]`.

Test data: distinct D, A and B. Compute A minus B times old D; use B=0 to verify the minuend.

Data type: 4×4 i32, row-major, without overflow.

Initial state and readback: see each case's `case.json`.

## Additional cases

| Case | Type | Route | Research purpose |
| --- | --- | --- | --- |
| `wrap-boundary` | i32 | native | 32-bit nonsaturating complete expression and signed boundaries. |
| `saturation-boundary` | 0x60000020 | native | Saturating descriptor: complete expression, upper/lower bounds and SAT. |
| `fused-rounding` | f32 | native (execution pending) | FP32 old destination is a multiplicand in fused multiply-subtract. |
