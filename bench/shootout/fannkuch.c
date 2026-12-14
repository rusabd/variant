#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

__attribute__((noinline))
static uint64_t fannkuch(int n, int64_t *out_chk, uint64_t *out_max) {
    uint8_t perm[16], perm1[16], count[16];
    for (int i = 0; i < n; i++) perm1[i] = (uint8_t)i;
    uint64_t max_flips = 0, perm_count = 0;
    int64_t checksum = 0;
    int r = n;
    for (;;) {
        while (r != 1) { count[r - 1] = (uint8_t)r; r--; }
        memcpy(perm, perm1, (size_t)n);
        uint64_t flips = 0;
        for (;;) {
            int k = perm[0];
            if (k == 0) break;
            for (int lo = 0, hi = k; lo < hi; lo++, hi--) {
                uint8_t tmp = perm[lo];
                perm[lo] = perm[hi];
                perm[hi] = tmp;
            }
            flips++;
        }
        if (flips > max_flips) max_flips = flips;
        if ((perm_count & 1) == 0) checksum += (int64_t)flips;
        else checksum -= (int64_t)flips;
        perm_count++;
        for (;;) {
            if (r == n) {
                *out_chk = checksum;
                *out_max = max_flips;
                return ((uint64_t)checksum << 16) | max_flips;
            }
            uint8_t p0 = perm1[0];
            for (int i = 0; i < r; i++) perm1[i] = perm1[i + 1];
            perm1[r] = p0;
            if (--count[r] > 0) break;
            r++;
        }
    }
}

int main(void) {
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    volatile int n = 9;
    int64_t chk = 0;
    uint64_t max_flips = 0;
    uint64_t packed = fannkuch(n, &chk, &max_flips);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double ms = (double)(t1.tv_sec - t0.tv_sec) * 1e3 + (double)(t1.tv_nsec - t0.tv_nsec) * 1e-6;
    printf("fannkuch(9): checksum=%lld max_flips=%llu packed=0x%08llx time_ms=%.3f\n",
           (long long)chk, (unsigned long long)max_flips, (unsigned long long)packed, ms);
    return 0;
}
