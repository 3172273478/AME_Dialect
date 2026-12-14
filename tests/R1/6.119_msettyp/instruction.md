# §6.119 msettyp

resetting nonzero old u32 data to i32 clears it; after reads the new descriptor with mgettyp, writes it to the first element of independent scratch M and reads every element. Preserve another M and all other scratch elements.

