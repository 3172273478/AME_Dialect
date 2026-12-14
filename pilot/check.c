#include <stdint.h>
#include <stdio.h>

#include "case_data.h"

extern void ame_case(int32_t *c, const int32_t *a, const int32_t *b);
extern int ztt_case_status;

__attribute__((noreturn, used)) void report_trap(unsigned long cause,
                                                unsigned long pc)
{
    fprintf(stderr, "TRAP mcause=%lu pc=0x%lx\n", cause, pc);
    const uintptr_t args[] = {0x20026, 4};
    register long op __asm__("a0") = 0x20;
    register const uintptr_t *params __asm__("a1") = args;
    __asm__ volatile(".option push\n.option norvc\n"
                     "slli zero, zero, 0x1f\nebreak\nsrai zero, zero, 7\n"
                     ".option pop\n"
                     : "+r"(op) : "r"(params) : "memory");
    for (;;)
        __asm__ volatile("wfi");
}

__attribute__((naked, aligned(4))) static void trap_entry(void)
{
    __asm__("csrr a0, mcause\ncsrr a1, mepc\ntail report_trap");
}

int main(void)
{
    enum { Guard = 9999 };
    _Alignas(16) int32_t guarded[24];
    int32_t *c = guarded + 4;
    __asm__ volatile("csrw mtvec, %0" : : "r"(trap_entry) : "memory");
    unsigned long n, uds, owner, mstatus;
    __asm__ volatile("csrr %0, 0xcc0" : "=r"(n));
    __asm__ volatile("csrr %0, 0xcc1" : "=r"(uds));
    __asm__ volatile("csrr %0, 0xcc3" : "=r"(owner));
    __asm__ volatile("csrr %0, mstatus" : "=r"(mstatus));
    if (n != 4 || uds != 32 || (owner & 1) || !((mstatus >> 23) & 3)) {
        fprintf(stderr, "BLOCKED unexpected gem5 configuration\n");
        return 2;
    }
    for (unsigned i = 0; i < 4; ++i) {
        guarded[i] = Guard;
        guarded[20 + i] = Guard;
    }
    for (unsigned i = 0; i < 16; ++i)
        c[i] = c_seed[i];
    ame_case(c, a, b);
    if (ztt_case_status) {
        fprintf(stderr, "BLOCKED Ztt adapter status=%d\n", ztt_case_status);
        return 2;
    }
    for (unsigned i = 0; i < 16; i += 4)
        fprintf(stderr, "OUTPUT_C %d %d %d %d\n", c[i], c[i + 1], c[i + 2], c[i + 3]);
    for (unsigned i = 0; i < 4; ++i) {
        if (guarded[i] != Guard || guarded[20 + i] != Guard) {
            fprintf(stderr, "FAIL output guard\n");
            return 1;
        }
    }
    for (unsigned i = 0; i < 16; ++i) {
        if (c[i] != expected[i]) {
            fprintf(stderr, "FAIL C[%u,%u] expected=%d actual=%d\n",
                    i / 4, i % 4, expected[i], c[i]);
            return 1;
        }
    }
    fprintf(stderr, "PASS all 16 values; C[0,0]=%d\n", c[0]);
    return 0;
}
