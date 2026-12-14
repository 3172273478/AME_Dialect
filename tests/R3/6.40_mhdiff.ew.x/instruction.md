# §6.40 mhdiff.ew.x

Fixed gem5-default, one 4×4 i32 square, row-major. The independent integer reference model computes expected values; check source/destination matrices, scalars and state.

## Additional cases

| Case | Type | Route | Research purpose |
| --- | --- | --- | --- |
| `rne-ties` | 0x48000020 | native (execution pending) | RNE rounding: positive/negative ties and even/odd boundaries. |
| `rdn-ties` | 0x50000020 | native (execution pending) | RDN rounding: positive/negative ties and even/odd boundaries. |
| `rod-ties` | 0x58000020 | native (execution pending) | ROD rounding: positive/negative ties and even/odd boundaries. |
