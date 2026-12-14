/* Ztt words come from the v0.6 inventory. The assembler needs only RV64GC. */
    .text
    .p2align 2
    .globl ztt_trap_entry
    .type ztt_trap_entry, @function
ztt_trap_entry:
    csrr a0, mcause
    csrr a1, mepc
    csrr a2, mtval
    tail ztt_report_trap
    .size ztt_trap_entry, . - ztt_trap_entry

