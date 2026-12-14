#include <stdint.h>
#include <stdio.h>
#include <time.h>

__attribute__((noinline))
static uint64_t fib(uint64_t n) {
    uint64_t a = 0, b = 1;
    while (n > 0) {
        uint64_t next = a + b;
        a = b;
        b = next;
        n--;
    }
    return a;
}

int main(void) {
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    volatile uint64_t arg = 92;
    uint64_t acc = 0;
    for (uint64_t k = 0; k < 100000; k++) {
        acc += fib(arg);
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double ms = (double)(t1.tv_sec - t0.tv_sec) * 1e3 + (double)(t1.tv_nsec - t0.tv_nsec) * 1e-6;
    printf("c_fib: acc=0x%016llx time_ms=%.3f\n", (unsigned long long)acc, ms);
    return 0;
}
