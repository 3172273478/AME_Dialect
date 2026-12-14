# §6.87 `mmulsub.ew.x`

Formula: `D[i] = c - B[i] × D[i]`.

Test data: fixed scalar and varied inputs; D, scalar and matrix input are distinct. Compute scalar minus B times old D; use B=0 to verify the minuend.

Data type: 4×4 i32, row-major, without overflow.

Initial state and readback: see each case's `case.json`.

## Additional cases

| Case | Type | Route | Research purpose |
| --- | --- | --- | --- |
| `wrap-boundary` | i32 | native | 32-bit nonsaturating complete expression and signed boundaries. |
| `saturation-boundary` | 0x60000020 | native | Saturating descriptor: complete expression, upper/lower bounds and SAT. |
