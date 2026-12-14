# §6.12 madd.ew

Fixed gem5-default, one 4×4 i32 square, row-major. The independent integer reference model computes expected values; check source/destination matrices, scalars and state.

## Additional cases

| Case | Type | Route | Research purpose |
| --- | --- | --- | --- |
| `saturation-boundary` | 0x60000020 | native (execution pending) | Saturating integer descriptor, existing extreme inputs and SAT. |

## Native notes

- unsupported-zero-type: AME.td requires runtime descriptors to agree with static matrix types. The zero descriptor is not a legal typed matrix element type in LLVM Type.cpp. Keep the architectural rejection test in Direct ISA.

- ownership-trap: AME.td requires the caller to own AME for madd.ew; a non-owning execution violates the ordinary operation precondition. Keep the architectural trap test in Direct ISA.
