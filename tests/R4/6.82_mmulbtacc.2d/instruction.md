# §6.82 `mmulbtacc.2d`

Formula: `C = C + sum(A[s] × transpose(B[s]), s = 0 .. N_sq-1)`.

Test data: asymmetric A/B and nonzero initial C. Transpose B under the specification, add the matrix product to C and vary one element to verify row/column orientation.

Data type: 4×4 i32, row-major, without overflow.

Initial state and readback: see each case's `case.json`.

## Additional cases

| Case | Type | Route | Research purpose |
| --- | --- | --- | --- |
| `exact-cancellation` | i32 | native | Asymmetric large matrices, positive/negative cancellation and nonzero accumulator. |
