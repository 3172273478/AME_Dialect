# §6.38 mgettyp

read type descriptors from different register indices and zero-extend to XLEN: i32=0x40000020, u32=0x20.

Fixed gem5-default profile; use the official Direct instruction probe.

## Additional cases

| Case | Type | Route | Research purpose |
| --- | --- | --- | --- |
| `highest-m` | u32, i32 | review_required | Read back the descriptor of the highest legal M register. |

## Native notes

- highest-m: The ordinary AME SSA interface does not specify a physical M31 allocation. Keep this fixed-register assertion in Direct ISA; do not substitute another register.
