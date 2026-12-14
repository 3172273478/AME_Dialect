# §6.75 `mmulaccneg.2d`

Formula: `C = C - A × B`.

Test data: asymmetric A/B and nonzero initial C. Preserve the original layouts, subtract the matrix product from C and change one input element to verify row/column orientation.

Data type: 4×4 i32, row-major, without overflow.

Initial state and readback: see each case's `case.json`.

## Additional cases

| Case | Type | Route | Research purpose |
| --- | --- | --- | --- |
| `exact-cancellation` | i32 | native | Asymmetric large matrices, positive/negative cancellation and nonzero accumulator. |
