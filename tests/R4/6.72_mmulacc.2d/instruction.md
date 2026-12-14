# §6.72 `mmulacc.2d`

Formula: `C = C + A × B`.

Test data: asymmetric A and B and nonzero initial C. Preserve original A/B layouts and add their matrix product to C. Change one input element to verify row/column orientation.

Data type: 4×4 i32, row-major, without overflow.

Initial state and readback: see each case's `case.json`.

AME: base, variation, extra and swap use `ame.mma.w.mm` for compilation comparison.

## Additional cases

| Case | Type | Route | Research purpose |
| --- | --- | --- | --- |
| `exact-cancellation` | i32 | native | Asymmetric large matrices, positive/negative cancellation and nonzero accumulator. |
