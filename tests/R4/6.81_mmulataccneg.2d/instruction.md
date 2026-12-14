# §6.81 `mmulataccneg.2d`

Formula: `C = C - sum(transpose(A[s]) × B[s], s = 0 .. N_sq-1)`.

Test data: asymmetric A/B and nonzero initial C. Transpose A under the specification, subtract the matrix product from C and vary one element to verify row/column orientation.

Data type: 4×4 i32, row-major, without overflow.

Initial state and readback: see each case's `case.json`.

## Additional cases

| Case | Type | Route | Research purpose |
| --- | --- | --- | --- |
| `exact-cancellation` | i32 | native | Asymmetric large matrices, positive/negative cancellation and nonzero accumulator. |
