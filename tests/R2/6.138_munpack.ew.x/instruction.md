# §6.138 munpack.ew.x

select a slot using the low two bits and sign-extend i8 to i32; check the complete destination square. Use the explicit logical memory layout of typed load/store under §2.6 rather than assuming physical M layout. The locked implementation must accept the tuple.

