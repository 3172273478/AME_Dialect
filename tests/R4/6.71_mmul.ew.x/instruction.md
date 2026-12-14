# §6.71 `mmul.ew.x`

Formula: `D[i] = c × B[i]`.

Test data: fixed scalar and varied inputs, including positive, negative and zero; check every product.

Data type: 4×4 i32, row-major, without overflow.

Initial state and readback: see each case's `case.json`.

## Additional cases

| Case | Type | Route | Research purpose |
| --- | --- | --- | --- |
| `wrap-boundary` | i32 | native | 32-bit nonsaturating complete expression and signed boundaries. |
