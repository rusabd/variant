#define _POSIX_C_SOURCE 200809L
#include <cblas.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static void fill_pat_a64(double *p, size_t n) {
    static const double pat[4] = {1.0, -0.5, 0.25, -0.125};
    for (size_t i = 0; i < n; i++) p[i] = pat[i & 3];
}

static void fill_pat_b64(double *p, size_t n) {
    static const double pat[4] = {0.5, 0.25, -0.5, 0.125};
    for (size_t i = 0; i < n; i++) p[i] = pat[i & 3];
}

static void fill_pat_a32(float *p, size_t n) {
    static const float pat[4] = {1.0f, -0.5f, 0.25f, -0.125f};
    for (size_t i = 0; i < n; i++) p[i] = pat[i & 3];
}

static void fill_pat_a32_1024(float *p, size_t n) {
    static const float pat[4] = {1.0f, -0.5f, 0.25f, -0.25f};
    for (size_t i = 0; i < n; i++) p[i] = pat[i & 3];
}

static void fill_pat_a32_2048(float *p, size_t n) {
    static const float pat[4] = {0.5f, -0.25f, 0.125f, -0.125f};
    for (size_t i = 0; i < n; i++) p[i] = pat[i & 3];
}

static void fill_pat_b32(float *p, size_t n) {
    static const float pat[4] = {0.5f, 0.25f, -0.5f, 0.125f};
    for (size_t i = 0; i < n; i++) p[i] = pat[i & 3];
}

typedef struct {
    uint64_t bits;
    uint64_t cold_ns;
    uint64_t warm_ns;
    int warm_iters;
} BenchRes;

static volatile double g_sink64 = 0.0;
static volatile float g_sink32 = 0.0f;

static double matvec_25(const double *A, const double *x, const double *b, double *y, int N) {
    double out = 0.0;
    for (int it = 0; it < 25; it++) {
        cblas_dgemv(CblasRowMajor, CblasNoTrans, N, N, 1.0, A, N, x, 1, 0.0, y, 1);
        for (int i = 0; i < N; i++) {
            double v = y[i] + b[i];
            y[i] = v > 0.0 ? v : 0.0;
        }
        out = cblas_ddot(N, y, 1, x, 1);
    }
    return out;
}

static BenchRes run_matvec(int warm_iters) {
    const int N = 1024;
    double *A = (double *)malloc((size_t)N * N * sizeof(double));
    double *x = (double *)malloc((size_t)N * sizeof(double));
    double *b = (double *)malloc((size_t)N * sizeof(double));
    double *y = (double *)malloc((size_t)N * sizeof(double));
    fill_pat_a64(A, (size_t)N * N);
    fill_pat_b64(x, (size_t)N);
    fill_pat_b64(b, (size_t)N);

    uint64_t t0 = now_ns();
    double out = matvec_25(A, x, b, y, N);
    uint64_t t1 = now_ns();

    uint64_t bits = 0;
    memcpy(&bits, &out, sizeof(bits));

    uint64_t t2 = now_ns();
    double acc = 0.0;
    for (int w = 0; w < warm_iters; w++) {
        acc += matvec_25(A, x, b, y, N);
    }
    uint64_t t3 = now_ns();
    g_sink64 = acc;

    free(A); free(x); free(b); free(y);
    BenchRes r = {bits, t1 - t0, t3 - t2, warm_iters};
    return r;
}

static BenchRes run_dgemm_n(int N, int warm_iters) {
    double *A = (double *)malloc((size_t)N * N * sizeof(double));
    double *B = (double *)malloc((size_t)N * N * sizeof(double));
    double *C = (double *)calloc((size_t)N * N, sizeof(double));
    fill_pat_a64(A, (size_t)N * N);
    fill_pat_b64(B, (size_t)N * N);

    uint64_t t0 = now_ns();
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, N, N, N, 1.0, A, N, B, N, 1.0, C, N);
    uint64_t t1 = now_ns();

    double sum = cblas_ddot(N * N, C, 1, A, 1);
    uint64_t bits = 0;
    memcpy(&bits, &sum, sizeof(bits));

    uint64_t t2 = now_ns();
    for (int w = 0; w < warm_iters; w++) {
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, N, N, N, 1.0, A, N, B, N, 1.0, C, N);
    }
    uint64_t t3 = now_ns();
    g_sink64 = C[0];

    free(A); free(B); free(C);
    BenchRes r = {bits, t1 - t0, t3 - t2, warm_iters};
    return r;
}

static BenchRes run_sgemm_n(int N, int warm_iters) {
    float *A = (float *)malloc((size_t)N * N * sizeof(float));
    float *B = (float *)malloc((size_t)N * N * sizeof(float));
    float *C = (float *)calloc((size_t)N * N, sizeof(float));
    if (N == 2048) fill_pat_a32_2048(A, (size_t)N * N);
    else if (N == 1024) fill_pat_a32_1024(A, (size_t)N * N);
    else fill_pat_a32(A, (size_t)N * N);
    fill_pat_b32(B, (size_t)N * N);

    uint64_t t0 = now_ns();
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, N, N, N, 1.0f, A, N, B, N, 1.0f, C, N);
    uint64_t t1 = now_ns();

    float sum = cblas_sdot(N * N, C, 1, A, 1);
    uint32_t bits = 0;
    memcpy(&bits, &sum, sizeof(bits));

    uint64_t t2 = now_ns();
    for (int w = 0; w < warm_iters; w++) {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, N, N, N, 1.0f, A, N, B, N, 1.0f, C, N);
    }
    uint64_t t3 = now_ns();
    g_sink32 = C[0];

    free(A); free(B); free(C);
    BenchRes r = {(uint64_t)bits, t1 - t0, t3 - t2, warm_iters};
    return r;
}

int main(int argc, char **argv) {
    if (argc < 2) return 1;
    int warm = argc >= 3 ? atoi(argv[2]) : 5;
    if (warm < 1) warm = 1;
    BenchRes r;
    if (strcmp(argv[1], "matvec") == 0) r = run_matvec(warm);
    else if (strcmp(argv[1], "dgemm") == 0) r = run_dgemm_n(512, warm);
    else if (strcmp(argv[1], "sgemm") == 0) r = run_sgemm_n(512, warm);
    else if (strcmp(argv[1], "dgemm1024") == 0) r = run_dgemm_n(1024, warm);
    else if (strcmp(argv[1], "sgemm1024") == 0) r = run_sgemm_n(1024, warm);
    else if (strcmp(argv[1], "dgemm2048") == 0) r = run_dgemm_n(2048, warm);
    else if (strcmp(argv[1], "sgemm2048") == 0) r = run_sgemm_n(2048, warm);
    else return 2;
    printf("%s: bits=0x%016llx cold_ns=%llu warm_ns=%llu warm_iters=%d\n",
           argv[1],
           (unsigned long long)r.bits,
           (unsigned long long)r.cold_ns,
           (unsigned long long)r.warm_ns,
           r.warm_iters);
    return 0;
}
