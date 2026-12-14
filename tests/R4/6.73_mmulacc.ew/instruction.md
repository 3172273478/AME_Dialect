# §6.73 `mmulacc.ew`

Formula: `D[i] = D[i] + A[i] × B[i]`.

Test data: nonzero initial D. Compare old D plus product; check that a zero product preserves the old value.

Data type: 4×4 i32, row-major, without overflow.

Initial state and readback: see each case's `case.json`.

## Additional cases

| Case | Type | Route | Research purpose |
| --- | --- | --- | --- |
| `wrap-boundary` | i32 | native | 32-bit nonsaturating complete expression and signed boundaries. |
| `saturation-boundary` | 0x60000020 | native | Saturating descriptor: complete expression, upper/lower bounds and SAT. |
| `single-conversion` | 0x60000020 | native | Intermediate product exceeds range but final result is exactly representable; SAT must remain zero. |
| `sticky-sat` | i32 | native | Exact operation preserves previously set SAT. |
| `unsigned-boundary` | u32 | native | Unsigned descriptor acceptance/preservation and low-bit result; same-width nonsaturating multiply-accumulate cannot distinguish signed interpretation |
| `fused-rounding` | f32 | native (execution pending) | FP32 fused multiply-accumulate: single rounding and ordinary fflags preservation. |
| `fused-inexact` | f32 | native (execution pending) | FP32 fused result with inexact rounding and sticky floating state. |
| `qnan-alone` | f32 | native (execution pending) | Quiet NaN raises no NV |
| `qnan-invalid-product` | f32 | native (execution pending) | NaN does not hide NV from zero times infinity |
| `subnormal-exact` | f32 | native (execution pending) | Exact subnormal result without UF/NX |
| `subnormal-tie` | f32 | native (execution pending) | RNE half-subnormal rounds to zero with UF/NX |
