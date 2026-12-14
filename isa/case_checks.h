#ifndef ZTT_CASE_CHECKS_H
#define ZTT_CASE_CHECKS_H

#include <stdint.h>
#include <stdio.h>

extern int ztt_generated(void);

static inline int check_words(const char *name, const uint32_t *actual,
                              const uint32_t *expected, unsigned count)
{
    fprintf(stderr, "ACTUAL %s", name);
    for (unsigned i = 0; i < count; ++i)
        fprintf(stderr, " 0x%08x", actual[i]);
    fprintf(stderr, "\n");
    for (unsigned i = 0; i < count; ++i) {
        if (actual[i] != expected[i]) {
            fprintf(stderr, "FAIL %s[%u] expected=0x%08x actual=0x%08x\n",
                    name, i, expected[i], actual[i]);
            return 1;
        }
    }
    return 0;
}

static inline int check_state(const char *name, uint64_t actual, uint64_t expected)
{
    fprintf(stderr, "ACTUAL %s 0x%lx\n", name, (unsigned long)actual);
    if (actual != expected) {
        fprintf(stderr, "FAIL %s expected=0x%lx actual=0x%lx\n",
                name, (unsigned long)expected, (unsigned long)actual);
        return 1;
    }
    return 0;
}

#endif
