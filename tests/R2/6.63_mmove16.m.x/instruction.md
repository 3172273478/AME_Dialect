# §6.63 mmove16.m.x

Select the low-bit index in the row-major physical register view; 16-bit raw slice, truncate on write or zero-extend on read. Prepare memory independently; check the full buffer by store for writes.

Fixed gem5-default profile; use the official Direct instruction probe.

## Additional cases

| Case | Type | Route | Research purpose |
| --- | --- | --- | --- |
| `last-subword` | i32 | review_required | Last legal subword in physical storage and untouched region. |

