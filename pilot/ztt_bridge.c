#include <riscv_ztt.h>
#include <stdint.h>

int ztt_case_status;

void ztt_mma_i32_4x4(int32_t *c, const int32_t *a, const int32_t *b,
                     uint64_t m, uint64_t n, uint64_t k)
{
    if (m != 4 || n != 4 || k != 4) {
        ztt_case_status = 3;
        return;
    }
    if (!(__riscv_ztt_ame_acquire(0) & 1)) {
        ztt_case_status = 2;
        return;
    }

    __riscv_ztt_i32_1x1_t lhs = __riscv_ztt_mls_rm_i32_1x1(a);
    __riscv_ztt_i32_1x1_t rhs = __riscv_ztt_mls_rm_i32_1x1(b);
    __riscv_ztt_i32_1x1_t seed = __riscv_ztt_mls_rm_i32_1x1(c);
    __riscv_ztt_i32_accx1_t initial = __riscv_ztt_mcopy_m2a_i32_accx1(seed);
    __riscv_ztt_i32_accx1_t result =
        __riscv_ztt_mmulacc_2d_i32_accx1(initial, lhs, rhs);
    __riscv_ztt_i32_1x1_t tile = __riscv_ztt_mcopy_a2m_i32_1x1(result);
    __riscv_ztt_mss_rm(c, tile);
    ztt_case_status = __riscv_ztt_get_amestatus() & 1;
    __riscv_ztt_ame_release();
}
