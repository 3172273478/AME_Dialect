#include <stdint.h>
#include <stdio.h>

extern void ztt_trap_entry(void);
#if defined(CASE_CUSTOM)
extern const char ztt_target[];
extern const uint64_t ztt_expected_mcause;
extern int verify_generated(void);
#endif

static __attribute__((noreturn)) void exit_from_trap(int code)
{
    const uintptr_t args[] = {0x20026, (uintptr_t)code};
    register long operation __asm__("a0") = 0x20;
    register const uintptr_t *arguments __asm__("a1") = args;
    __asm__ volatile(
        "fence rw, rw\n"
        ".option push\n"
        ".option norvc\n"
        "slli zero, zero, 0x1f\n"
        "ebreak\n"
        "srai zero, zero, 7\n"
        ".option pop\n"
        : "+r"(operation) : "r"(arguments) : "memory");
    for (;;)
        __asm__ volatile("wfi");
}

__attribute__((noreturn)) void ztt_report_trap(unsigned long cause,
                                               unsigned long pc,
                                               unsigned long value)
{
    fprintf(stderr, "trap mcause=%lu mepc=0x%lx mtval=0x%lx\n", cause, pc, value);
#if defined(CASE_CUSTOM)
    if (ztt_expected_mcause != UINT64_MAX &&
        cause == ztt_expected_mcause && pc == (uintptr_t)ztt_target) {
        fprintf(stderr, "PASS expected trap\n");
        fprintf(stderr, "PASS case\n");
        exit_from_trap(0);
    }
#endif
    fprintf(stderr, "FAIL unexpected trap\n");
    exit_from_trap(3);
}

int main(void)
{
    __asm__ volatile("csrw mtvec, %0" : : "r"(ztt_trap_entry) : "memory");
#if defined(CASE_SCALAR)
    fprintf(stderr, "PASS scalar\n");
    return 0;
#else
    unsigned long len, uds, owner, mstatus;
    __asm__ volatile("csrr %0, 0xcc0" : "=r"(len));
    __asm__ volatile("csrr %0, 0xcc1" : "=r"(uds));
    __asm__ volatile("csrr %0, 0xcc3" : "=r"(owner));
    __asm__ volatile("csrr %0, mstatus" : "=r"(mstatus));
    fprintf(stderr, "N=%lu UDS=%lu owner=%lu MS=%lu\n", len, uds, owner & 1, (mstatus >> 23) & 3);
    if (len != 4 || uds != 32 || (owner & 1) || !((mstatus >> 23) & 3)) {
        fprintf(stderr, "UNRESOLVED profile or initial state\n");
        return 2;
    }
    return verify_generated();
#endif
}
