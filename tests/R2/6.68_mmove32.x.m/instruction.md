# §6.68 mmove32.x.m

Select the low-bit index in the row-major physical register view; 32-bit raw slice, truncate on write or zero-extend on read. Prepare memory independently; check the full buffer by store for writes.

Fixed gem5-default profile; use the official Direct instruction probe.

After reading, use independent mss.rm to observe the entire source M; the 8-bit base selects a raw value with top bit set where applicable.

