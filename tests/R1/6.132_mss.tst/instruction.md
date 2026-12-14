# §6.132 mss.tst

byte stride and row/column layout determine addresses: row-major offset+i*stride+j, column-major offset+j*stride+i. Check every matrix element and all 48 memory words.

Fixed gem5-default profile; use the official Direct instruction probe.

## Native notes

## Targeted stride regression study

`overlap-stride` (12 bytes) and `zero-stride` (0 bytes) retain the base matrix, 48-word sentinel buffer and original controls, changing only the stride. Under Ztt v0.6 §2.6.2 later segments overwrite overlapping locations; all memory words and the source matrix have independent expectations. Research leads: [PR #4](https://github.com/OpenXiangShan/AME_gem5/pull/4), [PR #5](https://github.com/OpenXiangShan/AME_gem5/pull/5). Native uses the existing special-memory contract; dynamic support and novelty still require review.
