#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

__attribute__((noinline))
static uint64_t nsieve(size_t m) {
    uint8_t *flags = (uint8_t *)calloc(m, 1);
    uint64_t count = 0;
    for (size_t i = 2; i < m; i++) {
        if (flags[i] == 0) {
            count++;
            for (size_t j = i + i; j < m; j += i) {
                flags[j] = 1;
            }
        }
    }
    free(flags);
    return count;
}

int main(void) {
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    uint64_t total = nsieve(10000u << 8) + nsieve(10000u << 7) + nsieve(10000u << 6);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double ms = (double)(t1.tv_sec - t0.tv_sec) * 1e3 + (double)(t1.tv_nsec - t0.tv_nsec) * 1e-6;
    printf("nsieve: total=%llu time_ms=%.3f\n", (unsigned long long)total, ms);
    return 0;
}
