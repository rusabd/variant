#include <cblas.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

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

static void fill_pat_b32(float *p, size_t n) {
    static const float pat[4] = {0.5f, 0.25f, -0.5f, 0.125f};
    for (size_t i = 0; i < n; i++) p[i] = pat[i & 3];
}

static uint64_t run_matvec(void) {
    const int N = 1024;
    double *A = (double *)malloc((size_t)N * N * sizeof(double));
    double *x = (double *)malloc((size_t)N * sizeof(double));
    double *b = (double *)malloc((size_t)N * sizeof(double));
    double *y = (double *)malloc((size_t)N * sizeof(double));
    fill_pat_a64(A, (size_t)N * N);
    fill_pat_b64(x, (size_t)N);
    fill_pat_b64(b, (size_t)N);
    double out = 0.0;
    for (int it = 0; it < 25; it++) {
        cblas_dgemv(CblasRowMajor, CblasNoTrans, N, N, 1.0, A, N, x, 1, 0.0, y, 1);
        for (int i = 0; i < N; i++) {
            double v = y[i] + b[i];
            y[i] = v > 0.0 ? v : 0.0;
        }
        out = cblas_ddot(N, y, 1, x, 1);
    }
    uint64_t bits = 0;
    memcpy(&bits, &out, sizeof(bits));
    free(A); free(x); free(b); free(y);
    return bits;
}

static uint64_t run_dgemm_n(int N) {
    double *A = (double *)malloc((size_t)N * N * sizeof(double));
    double *B = (double *)malloc((size_t)N * N * sizeof(double));
    double *C = (double *)calloc((size_t)N * N, sizeof(double));
    fill_pat_a64(A, (size_t)N * N);
    fill_pat_b64(B, (size_t)N * N);
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, N, N, N, 1.0, A, N, B, N, 1.0, C, N);
    double sum = cblas_ddot(N * N, C, 1, A, 1);
    uint64_t bits = 0;
    memcpy(&bits, &sum, sizeof(bits));
    free(A); free(B); free(C);
    return bits;
}

static uint64_t run_sgemm_n(int N) {
    float *A = (float *)malloc((size_t)N * N * sizeof(float));
    float *B = (float *)malloc((size_t)N * N * sizeof(float));
    float *C = (float *)calloc((size_t)N * N, sizeof(float));
    if (N == 1024) fill_pat_a32_1024(A, (size_t)N * N);
    else fill_pat_a32(A, (size_t)N * N);
    fill_pat_b32(B, (size_t)N * N);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, N, N, N, 1.0f, A, N, B, N, 1.0f, C, N);
    float sum = cblas_sdot(N * N, C, 1, A, 1);
    uint32_t bits = 0;
    memcpy(&bits, &sum, sizeof(bits));
    free(A); free(B); free(C);
    return (uint64_t)bits;
}

int main(int argc, char **argv) {
    if (argc < 2) return 1;
    uint64_t bits = 0;
    if (strcmp(argv[1], "matvec") == 0) bits = run_matvec();
    else if (strcmp(argv[1], "dgemm") == 0) bits = run_dgemm_n(512);
    else if (strcmp(argv[1], "sgemm") == 0) bits = run_sgemm_n(512);
    else if (strcmp(argv[1], "dgemm1024") == 0) bits = run_dgemm_n(1024);
    else if (strcmp(argv[1], "sgemm1024") == 0) bits = run_sgemm_n(1024);
    else return 2;
    printf("%s: bits=0x%016llx\n", argv[1], (unsigned long long)bits);
    return 0;
}
