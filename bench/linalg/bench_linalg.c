#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

__attribute__((noinline))
static uint64_t run_matvec(void) {
    const size_t N = 1024;
    double *A = (double *)malloc(N * N * sizeof(double));
    double *x = (double *)malloc(N * sizeof(double));
    double *b = (double *)malloc(N * sizeof(double));
    double *y = (double *)malloc(N * sizeof(double));
    fill_pat_a64(A, N * N);
    fill_pat_b64(x, N);
    fill_pat_b64(b, N);
    double out = 0.0;
    for (int it = 0; it < 25; it++) {
        for (size_t i = 0; i < N; i++) {
            const double *row = A + i * N;
            double s = 0.0;
            for (size_t j = 0; j < N; j++) s += row[j] * x[j];
            y[i] = s;
        }
        for (size_t i = 0; i < N; i++) {
            double v = y[i] + b[i];
            y[i] = v > 0.0 ? v : 0.0;
        }
        double s = 0.0;
        for (size_t i = 0; i < N; i++) s += y[i] * x[i];
        out = s;
    }
    uint64_t bits = 0;
    memcpy(&bits, &out, sizeof(bits));
    free(A); free(x); free(b); free(y);
    return bits;
}

__attribute__((noinline))
static uint64_t run_dgemm_n(size_t N) {
    double *A = (double *)malloc(N * N * sizeof(double));
    double *B = (double *)malloc(N * N * sizeof(double));
    double *C = (double *)calloc(N * N, sizeof(double));
    fill_pat_a64(A, N * N);
    fill_pat_b64(B, N * N);
    for (size_t i = 0; i < N; i++) {
        double *ci = C + i * N;
        const double *ai = A + i * N;
        for (size_t k = 0; k < N; k++) {
            double aik = ai[k];
            const double *bk = B + k * N;
            for (size_t j = 0; j < N; j++) {
                ci[j] += aik * bk[j];
            }
        }
    }
    double sum = 0.0;
    for (size_t i = 0; i < N * N; i++) sum += C[i] * A[i];
    uint64_t bits = 0;
    memcpy(&bits, &sum, sizeof(bits));
    free(A); free(B); free(C);
    return bits;
}

__attribute__((noinline))
static uint64_t run_sgemm_n(size_t N) {
    float *A = (float *)malloc(N * N * sizeof(float));
    float *B = (float *)malloc(N * N * sizeof(float));
    float *C = (float *)calloc(N * N, sizeof(float));
    if (N == 1024) fill_pat_a32_1024(A, N * N);
    else fill_pat_a32(A, N * N);
    fill_pat_b32(B, N * N);
    for (size_t i = 0; i < N; i++) {
        float *ci = C + i * N;
        const float *ai = A + i * N;
        for (size_t k = 0; k < N; k++) {
            float aik = ai[k];
            const float *bk = B + k * N;
            for (size_t j = 0; j < N; j++) {
                ci[j] += aik * bk[j];
            }
        }
    }
    float sum = 0.0f;
    for (size_t i = 0; i < N * N; i++) sum += C[i] * A[i];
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
