# §6.70 `mmul.ew`

Formula: `D[i] = A[i] × B[i]`.

Test data: positive, negative and zero inputs; check every product.

Data type: 4×4 i32, row-major, without overflow.

Initial state and readback: see each case's `case.json`.

## Additional cases

| Case | Type | Route | Research purpose |
| --- | --- | --- | --- |
| `wrap-boundary` | i32 | native | 32-bit nonsaturating complete expression and signed boundaries. |
| `saturation-boundary` | 0x60000020 | native | Original positive saturation and exact lower-bound product. |
| `negative-wrap` | i32 | native | True negative overflow; low 32 bits, SAT clear. |
| `negative-saturation` | 0x60000020 | native | True negative overflow; clamp to INT32_MIN. |
| `sticky-sat` | 0x60000020 | native | In-range products preserve initially set SAT. |
