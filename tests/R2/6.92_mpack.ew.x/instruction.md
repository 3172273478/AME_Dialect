# §6.92 mpack.ew.x

convert i32 to i8 within the exact range; insert into the low-two-bit slot and preserve the other three packed squares. Use the explicit logical memory layout of typed load/store under §2.6, not an assumed physical M layout. The locked implementation must accept the tuple.

