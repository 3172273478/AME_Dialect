# §6.142 mzero.2d.m

clear the selected i32 logical square and preserve other M registers.

Fixed gem5-default profile; use the official Direct instruction probe.

## Additional cases

| Case | Type | Route | Research purpose |
| --- | --- | --- | --- |
| `highest-m` | i32 | review_required | Clear the highest legal M register and preserve its neighbor. |

## Native notes

- highest-m: The ordinary AME SSA interface does not specify a physical M31 allocation. Keep this fixed-register assertion in Direct ISA; do not substitute another register.
