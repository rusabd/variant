# Variant Benchmark Suite & Performance Guide

This directory contains three self-verifying benchmark suites comparing **Variant** (pure bytecode interpreter and x86-64 JIT, zero external Rust crates) against **OpenBLAS**, **C (`gcc` / `clang`)**, **Rust**, and **Go**:

1. **[Linear Algebra (`bench/linalg/`)](file:///home/ubuntu/dev/variant/bench/linalg/run.py)** — Dense vector, `GEMV`, and `512×512` / `1024×1024` / `2048×2048` `DGEMM` (`f64`) & `SGEMM` (`f32`) with in-process `CLOCK_MONOTONIC` **Cold** vs. **Warm** kernel timing.
2. **[Shootout Algorithms (`bench/shootout/`)](file:///home/ubuntu/dev/variant/bench/shootout/run.py)** — Classic Programming Language Benchmarks Game workloads: `nsieve`, `binary-trees` (depth 14 arena), and `fannkuch-redux` (`N = 9`).
3. **[Scalar Microbenchmark (`bench/`)](file:///home/ubuntu/dev/variant/bench/run.py)** — `100,000 × fib(92)` comparing self-modifying Variant bytecode (`31` bytes) against native optimizing compilers.

---

## 1. Test Environment (Pinned CPUs `0–15`)

| Component | Specification |
|---|---|
| **CPU** | Intel(R) Xeon(R) CPU E5-2699 v3 @ 2.30 GHz (Haswell-EP, 16 pinned physical cores `0–15`, 1 thread/core, AVX2 + FMA3) |
| **Cache Hierarchy** | `32 KiB` L1d/core (`512 KiB` total), `256 KiB` physical L2/core, `16 MiB` shared L3, single NUMA node (`0–15`) |
| **OS & Huge Pages** | Linux `7.0.0-44-generic` `x86_64`, Transparent Huge Pages: `always [madvise] never` |
| **Variant** | `rustc 1.86.0` (`--release`, zero external crate dependencies) |
| **OpenBLAS** | `libopenblas0-pthread 0.3.32+ds-5` (`Haswell`, `DYNAMIC_ARCH`, `NO_AFFINITY`, 16 pthreads) |
| **C Compilers** | `gcc 15.2.0` (`-O3 -march=native`, `-O3`, `-O0`), `clang 21.1.8` (`-O3 -march=native`, `-O3`) |
| **Rust & Go** | `rustc 1.86.0` (`-C opt-level=3 -C target-cpu=native`, `-O3`, `-O0`), `go 1.24.2` (`default`, `-gcflags="-N -l"`) |

---

## 2. Methodology

### Cold vs. Warm In-Process Kernel Timing (`bench/linalg/run.py`)
Process startup, `mmap` allocation, input matrix initialization, and checksum reduction are **excluded** from kernel timings across all languages. Every target brackets the actual compute kernel in-process using `clock_gettime(CLOCK_MONOTONIC, ...)` (via raw Linux syscall `228` in Variant [timer.var](file:///home/ubuntu/dev/variant/bench/linalg/timer.var)):

- **Cold (`ms` / `GF/s`)**: The **1st** kernel execution inside a freshly spawned OS process (captures JIT compilation, lazy thread-pool startup, scratch buffer allocation, and first-touch page/TLB faults on `C` and pack buffers).
- **Warm (`ms` / `GF/s`)**: Sustained steady-state per-call latency averaged over `W` back-to-back calls immediately following the cold call (`W = 5` for `512×512`, `W = 3` for `matvec` & `1024×1024`, `W = 2` for `2048×2048`), taking the median across multiple independent OS processes.
- **Bit-Exact Checksum Gate**: Inputs use deterministic dyadic IEEE-754 rationals (`1.0`, `-0.5`, `0.25`, `-0.25`, `0.125`) whose products and sums have zero rounding ambiguity across evaluation orders. Every single run verifies the exact 64-bit IEEE-754 hex bit pattern (`bits=0x...`) on the 1st call before recording timings.
- **Thread Control**: Single-threaded runs pin `VARIANT_THREADS=1` / `OPENBLAS_NUM_THREADS=1`. Multi-threaded runs leave thread caps unset so both Variant and OpenBLAS utilize all 16 pinned cores.

### Reproducing All Suites

```bash
# 1. Vector & Matrix Linear Algebra Suite (Cold & Warm vs OpenBLAS, GCC, Clang, Rust, Go)
python3 bench/linalg/run.py

# 2. Programming Language Shootout Suite (nsieve, binary-trees, fannkuch-redux)
python3 bench/shootout/run.py

# 3. Scalar Self-Modifying Fibonacci Microbenchmark (100,000 x fib(92))
python3 bench/run.py
```

---

## 3. Linear Algebra Results (`PRIM_VEC` / `V` vs. OpenBLAS, C, Rust, Go — Pinned CPUs)

### 3.1 `matvec + bias + ReLU + dot` (`N = 1024` `f64` × 25 passes, `52.5M` FLOPs, checksum `0x4109a28000000000`)

Variant's [matvec_gemv.var](file:///home/ubuntu/dev/variant/bench/linalg/matvec_gemv.var) uses overwrite-mode `dgemv_set` (`VEC_F64_GEMM_SET = 22` with `N = 1`, zero `y` read-modify-write traffic), lock-free 16-row dynamic-chunk work-stealing across all 16 cores while the 8 MiB matrix stays hot in the 16 MiB L3 cache, and JIT-fused inline 4×-unrolled AVX2 `vadd + vrelu`.

| Target | Cold (ms) | Cold GF/s | Warm Median (ms) | Warm Min–Max (ms) | Warm GF/s | vs. OpenBLAS |
|---|---:|---:|---:|---:|---:|---:|
| **Variant JIT (`V dgemv` multi-thread)** | **1.94** | **27.11** | **0.70** | **0.69–0.78** | **74.57** | **1.31× faster vs OpenBLAS MT** |
| C (OpenBLAS multi-thread) | 1.16 | 45.20 | 0.92 | 0.85–2.09 | 56.87 | 1.00× (MT baseline) |
| **Variant JIT (`V dgemv` 1-thread)** | **7.57** | **6.94** | **7.27** | **7.18–8.29** | **7.23** | **1.38× faster vs OpenBLAS 1T** |
| **Variant JIT (inline AVX2 `V` loop)** | **8.75** | **6.00** | **8.58** | **8.26–8.73** | **6.12** | **1.17× faster vs OpenBLAS 1T** |
| C (OpenBLAS 1-thread) | 9.76 | 5.38 | 10.05 | 9.93–12.29 | 5.23 | 1.00× (1T baseline) |
| C (`clang -O3 -march=native`) | 10.23 | 5.13 | 10.17 | 9.43–10.57 | 5.16 | 0.99× |
| Variant Interp (AVX2 `V` loop, 1-thread) | 12.53 | 4.19 | 12.06 | 12.00–12.55 | 4.35 | 0.83× (beats `gcc -O3 -march=native`!) |
| C (`gcc -O3 -march=native`) | 13.80 | 3.80 | 14.29 | 13.96–14.83 | 3.67 | 0.70× |
| C (`gcc -O3`) | 30.26 | 1.74 | 30.24 | 29.94–30.86 | 1.74 | 0.33× |
| Rust (`-O3`) | 30.80 | 1.70 | 30.58 | 30.43–30.93 | 1.72 | 0.33× |
| Go (default) | 30.62 | 1.71 | 31.37 | 31.21–31.70 | 1.67 | 0.32× |
| Rust (`-O3 target-cpu=native`) | 32.82 | 1.60 | 33.17 | 33.00–33.73 | 1.58 | 0.30× |
| C (`gcc -O0`) | 90.47 | 0.58 | 90.23 | 89.78–91.45 | 0.58 | 0.11× |

---

### 3.2 `DGEMM` `C += A * B` (`512×512` `f64`, `268.4M` FLOPs, checksum `0x4132c00000000000`)

| Target | Cold (ms) | Cold GF/s | Warm Median (ms) | Warm Min–Max (ms) | Warm GF/s |
|---|---:|---:|---:|---:|---:|
| **Variant JIT (`V #6` multi-thread)** | **6.02** | **44.56** | **0.80** | **0.76–1.47** | **336.02** |
| C (OpenBLAS multi-thread) | 11.83 | 22.69 | 1.34 | 0.89–3.20 | 200.22 |
| C (OpenBLAS 1-thread) | 11.16 | 24.06 | 8.58 | 8.53–10.14 | 31.28 |
| Variant Interp (`V #6` 1-thread) | 9.60 | 27.96 | 8.75 | 8.72–9.01 | 30.69 |
| Variant JIT (`V #6` 1-thread) | 9.88 | 27.17 | 9.06 | 8.87–12.06 | 29.62 |
| Variant JIT (`i-k` loop `vaxpy`, 1-thread) | 44.15 | 6.08 | 43.75 | 43.34–46.67 | 6.14 |
| C (`clang -O3 -march=native`) | 58.03 | 4.63 | 48.27 | 46.27–50.98 | 5.56 |
| Rust (`-O3 target-cpu=native`) | 62.15 | 4.32 | 50.53 | 49.89–51.96 | 5.31 |
| C (`gcc -O3 -march=native`) | 70.67 | 3.80 | 53.85 | 51.83–55.73 | 4.98 |
| Rust (`-O3`) | 70.06 | 3.83 | 59.92 | 58.79–61.77 | 4.48 |
| C (`gcc -O3`) | 74.43 | 3.61 | 66.31 | 64.02–68.06 | 4.05 |
| Go (default) | 109.03 | 2.46 | 102.85 | 97.76–103.92 | 2.61 |
| C (`gcc -O0`) | 416.78 | 0.64 | 424.06 | 393.04–518.66 | 0.63 |

---

### 3.3 `SGEMM` `C += A * B` (`512×512` `f32`, `268.4M` FLOPs, checksum `0x0000000049960000`)

| Target | Cold (ms) | Cold GF/s | Warm Median (ms) | Warm Min–Max (ms) | Warm GF/s |
|---|---:|---:|---:|---:|---:|
| C (OpenBLAS multi-thread) | 4.10 | 65.46 | 0.39 | 0.37–0.56 | 684.73 |
| **Variant JIT (`V #9` multi-thread)** | **2.66** | **100.75** | **0.41** | **0.38–0.75** | **648.99** |
| C (OpenBLAS 1-thread) | 5.94 | 45.20 | 4.10 | 3.96–4.21 | 65.49 |
| Variant Interp (`V #9` 1-thread) | 5.24 | 51.25 | 4.12 | 4.02–4.31 | 65.08 |
| Variant JIT (`V #9` 1-thread) | 5.30 | 50.62 | 4.14 | 4.02–4.40 | 64.85 |
| C (`clang -O3 -march=native`) | 27.09 | 9.91 | 23.35 | 23.16–24.35 | 11.50 |
| Rust (`-O3 target-cpu=native`) | 29.25 | 9.18 | 25.20 | 25.11–26.30 | 10.65 |
| C (`gcc -O3 -march=native`) | 31.89 | 8.42 | 27.04 | 26.10–27.78 | 9.93 |
| Rust (`-O3`) | 34.55 | 7.77 | 30.38 | 29.72–32.08 | 8.84 |
| C (`gcc -O3`) | 36.44 | 7.37 | 33.41 | 33.15–34.46 | 8.03 |
| Go (default) | 98.33 | 2.73 | 92.66 | 92.54–95.80 | 2.90 |
| C (`gcc -O0`) | 399.00 | 0.67 | 394.35 | 392.40–414.61 | 0.68 |

---

### 3.4 `DGEMM` `C += A * B` (`1024×1024` `f64`, `2.15G` FLOPs, `24 MiB > L3`, checksum `0x4162c00000000000`)

| Target | Cold (ms) | Cold GF/s | Warm Median (ms) | Warm Min–Max (ms) | Warm GF/s |
|---|---:|---:|---:|---:|---:|
| **Variant JIT (`V #6` multi-thread)** | **10.57** | **203.12** | **5.83** | **5.82–5.91** | **368.34** |
| C (OpenBLAS multi-thread) | 13.49 | 159.18 | 6.67 | 5.72–14.09 | 322.06 |
| **Variant JIT (`V #6` 1-thread)** | **71.03** | **30.23** | **72.27** | **66.15–74.56** | **29.71** |
| C (OpenBLAS 1-thread) | 86.83 | 24.73 | 73.59 | 70.09–73.74 | 29.18 |
| C (`clang -O3 -march=native`) | 480.59 | 4.47 | 472.12 | 464.18–480.49 | 4.55 |
| Rust (`-O3 target-cpu=native`) | 493.11 | 4.35 | 503.41 | 478.76–524.75 | 4.27 |
| C (`gcc -O3 -march=native`) | 544.86 | 3.94 | 522.14 | 515.03–545.41 | 4.11 |
| Rust (`-O3`) | 567.52 | 3.78 | 557.67 | 533.65–577.54 | 3.85 |
| C (`gcc -O3`) | 590.00 | 3.64 | 590.06 | 566.04–618.01 | 3.64 |
| Go (default) | 893.55 | 2.40 | 888.13 | 882.75–895.91 | 2.42 |

---

### 3.5 `SGEMM` `C += A * B` (`1024×1024` `f32`, `2.15G` FLOPs, `12 MiB`, checksum `0x000000004ae00000`)

| Target | Cold (ms) | Cold GF/s | Warm Median (ms) | Warm Min–Max (ms) | Warm GF/s |
|---|---:|---:|---:|---:|---:|
| **Variant JIT (`V #9` multi-thread)** | **5.12** | **419.75** | **3.27** | **2.74–3.45** *(min `2.74 ms = 783.8 GF/s`)* | **656.51** |
| C (OpenBLAS multi-thread) | 10.86 | 197.83 | 3.82 | 2.77–18.19 | 561.96 |
| **Variant JIT (`V #9` 1-thread)** | **33.51** | **64.08** | **31.31** | **30.58–31.70** | **68.59** |
| C (OpenBLAS 1-thread) | 38.84 | 55.30 | 34.56 | 33.16–35.18 | 62.13 |
| Rust (`-O3 target-cpu=native`) | 228.45 | 9.40 | 215.26 | 213.20–239.81 | 9.98 |
| C (`clang -O3 -march=native`) | 240.01 | 8.95 | 215.61 | 182.54–221.37 | 9.96 |
| C (`gcc -O3 -march=native`) | 265.39 | 8.09 | 231.05 | 230.11–242.23 | 9.29 |
| Rust (`-O3`) | 263.83 | 8.14 | 252.85 | 244.74–260.65 | 8.49 |
| C (`gcc -O3`) | 304.07 | 7.06 | 276.47 | 267.52–298.67 | 7.77 |
| Go (default) | 806.13 | 2.66 | 795.86 | 769.86–801.15 | 2.70 |

---

### 3.6 Large Out-of-L3 `GEMM` (`2048×2048`, `17.18G` FLOPs, `96 MiB` `f64` / `48 MiB` `f32`)

On `2048×2048`, `A`, `B`, and `C` exceed the `16 MiB` L3 cache by 3–6×. With pinned CPUs, Variant beats multi-threaded OpenBLAS on **both Cold and Warm** across both `DGEMM 2048` and `SGEMM 2048` with razor-tight latency consistency (`22.62–22.78 ms` on `SGEMM 2048` and `43.77–47.58 ms` on `DGEMM 2048`):

| Benchmark | Target | Cold (ms) | Cold GF/s | Warm Median (ms) | Warm Min–Max (ms) | Warm GF/s |
|---|---|---:|---:|---:|---:|---:|
| **DGEMM `2048×2048` `f64`** (`0x4192c00000000000`) | **Variant JIT (`V #6` multi-thread)** | **55.93** | **307.15** | **44.88** | **43.77–47.58** *(peak `392.5 GF/s`)* | **382.77** |
| | C (OpenBLAS multi-thread) | 72.67 | 236.40 | 50.42 | 47.06–177.88 | 340.74 |
| | C (OpenBLAS 1-thread) | 612.29 | 28.06 | 554.86 | 540.85–574.90 | 30.96 |
| | **Variant JIT (`V #6` 1-thread)** | **576.99** | **29.77** | 557.04 | 548.13–566.12 | 30.84 |
| **SGEMM `2048×2048` `f32`** (`0x000000004b600000`) | **Variant JIT (`V #9` multi-thread)** | **27.21** | **631.42** | **22.64** | **22.62–22.78** *(standalone peak `20.88 ms = 822.8 GF/s`)* | **758.71** |
| | C (OpenBLAS multi-thread) | 34.12 | 503.51 | 26.04 | 21.52–26.59 | 659.63 |
| | **Variant JIT (`V #9` 1-thread)** | **257.75** | **66.65** | **257.74** | **252.92–261.99** | **66.66** |
| | C (OpenBLAS 1-thread) | 307.65 | 55.84 | 268.26 | 261.11–289.23 | 64.04 |

---

### 3.7 Out-of-L3 Multi-Threaded Level-1 Vector Stream (`N = 1,048,576` `f64` × 25 passes, `24 MiB > L3`, `1.68 GB` streamed, checksum `0x410a500000000000`)

Workload: 25 passes of `C = relu(A + B)` (auto-fused by the JIT into `VEC_F64_ADD_RELU_FUSED`), `C += alpha * B` (`vaxpy`), and `dot = C · B` (`vdot`) over three 8 MiB vectors (`len = 1,048,576 >= VEC_L1_PAR_MIN_LEN = 65,536`). Parallel `vdot` reduces 64B-padded per-chunk partial sums in deterministic chunk order (`0..chunks`), preserving 100% bit-exact IEEE-754 parity between 1-thread and 16-thread execution:

| Target | Cold (ms) | Warm Median (ms) | Warm Min (ms) | Effective Bandwidth | Speedup vs. 1-Thread |
|---|---:|---:|---:|---:|---:|
| **Variant JIT (`VARIANT_THREADS=16`)** | **10.62** | **8.03** | **7.23** | **209.00 GB/s** (`232.0 GB/s` peak) | **9.46×** |
| Variant JIT (`VARIANT_THREADS=1`) | 76.77 | 75.95 | 74.74 | 22.09 GB/s | 1.00× |

---

## 4. Programming Language Shootout Results (`bench/shootout/run.py`)

| Benchmark | Variant JIT (`.vbin`) | C (`gcc -O3`) | C (`clang -O3`) | Rust (`-O3`) | Go (default) | C (`gcc -O0`) | Rust (`-O0`) | Go (`-N -l`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`nsieve` (`n=8`: 2.56M/1.28M/640K)** | **34.56 ms** (`33.51–34.59`) | 32.30 ms | 32.07 ms | 33.34 ms | 34.75 ms | 122.39 ms | 448.45 ms | 128.41 ms |
| **`binary-trees` (`depth=14`, arena)** | **9.00 ms** (`8.97–9.32`) | 10.51 ms | 18.44 ms | 22.40 ms | 25.67 ms | 32.20 ms | 184.10 ms | 45.47 ms |
| **`fannkuch-redux` (`N=9`, 362,880 perms)** | **30.98 ms** (`28.09–31.50`) | 24.92 ms | 25.11 ms | 23.36 ms | 27.50 ms | 45.85 ms | 82.60 ms | 68.66 ms |

- On **`binary-trees`**, Variant JIT (**`9.00 ms`**) outperforms **`gcc -O3` (`10.51 ms`) by 1.17×**, **`clang -O3` (`18.44 ms`) by 2.05×**, **`Rust -O3` (`22.40 ms`) by 2.49×**, and **`Go` (`25.67 ms`) by 2.85×**.
- On **`nsieve`**, Variant JIT (**`34.56 ms`**) slightly edges out compiled **Go** (`34.75 ms`) and stays within ~7% of `gcc -O3` (`32.30 ms`).

---

## 5. Scalar Self-Modifying Microbenchmark (`100,000 × fib(92)`, `bench/run.py`)

All targets compute `fib(92)` 100,000 times and verify the exact wrapping 64-bit checksum `0x09f1622bf87bc420`. [fib.var](file:///home/ubuntu/dev/variant/examples/fib.var) implements Fibonacci in **31 bytes** of self-modifying bytecode.

| Target | Median (ms) | Min–Max (ms) | Latency / `fib(92)` |
|---|---:|---:|---:|
| C (`clang -O3`) | 3.39 | 3.34–3.59 | 33.9 ns |
| **Variant JIT (inlined core)** | **5.16** | **5.06–5.38** | **51.6 ns** |
| **Variant JIT (idiomatic `F`/`O`/`+`/`?`)** | **5.33** | **5.12–5.79** | **53.3 ns** |
| C (`gcc -O3`) | 6.38 | 6.35–6.49 | 63.8 ns |
| Go (default) | 7.94 | 7.55–19.64 | 79.4 ns |
| Go (unoptimized `-N -l`) | 31.73 | 31.46–32.49 | 317.3 ns |
| C (`gcc -O0`) | 43.06 | 42.25–44.03 | 430.6 ns |
| Rust (unoptimized `-O0`) | 47.28 | 46.76–47.52 | 472.8 ns |
| Variant Interp (inlined core) | 815.29 | 801.99–823.84 | 8,152.9 ns |
| Variant Interp (idiomatic) | 1,240.42 | 1,213.33–1,290.22 | 12,404.2 ns |

---

## 6. Architectural Drivers of Variant's Performance

1. **Domain-Separated Zero-Guard Memory Model (Formally Verified in Lean 4)**:
   - Pure data stores (`!`, `]`, `V`) never alias executable code pages, `VmCtx`/IVT, VM registers (`r0..r15`), or stacks. Every data store compiles to a 1-instruction x86-64 `mov` with **zero runtime SMC guards** (`store_data_no_smc_guard` proven in Lean 4), while `r0..r3` stay globally pinned in `R8..R11` and `TOS` stays in `RBP`.
2. **2 MiB Transparent Huge Pages (`MADV_HUGEPAGE`)**:
   - Both `~3` user `mmap` allocations (`>= 2 MiB`) and internal GEMM pack arenas (`MmapScratch`) over-allocate and trim to exact 2 MiB boundaries and invoke `madvise(MADV_HUGEPAGE)`, shrinking a 96 MiB `2048×2048` `DGEMM` working set from `24,576` 4 KiB pages to **48 huge-page TLB entries** (fitting entirely inside Haswell's 64-entry L1 dTLB / 1024-entry L2 STLB).
3. **4-Level L1d/L2/L3/THP Cache-Blocked GEMM with Single-Write `C`**:
   - **L1d (`32 KiB`)**: `KC_L1 = 256` (`16 KiB` `B` micropanel) + thread-local `c_col` / `c_buf` scratch so `C` is read once from DRAM/L3 on `p = 0` and written back once on the final `K`-slice.
   - **L2 (`256 KiB`)**: Per-worker `144–192 KiB` packed `A[tm, 0..K_SUPER]` reused across `NB`-panels without Haswell 8-way L2 set-conflict evictions.
   - **L3 (`16 MiB`) & Shared THP `A`**: Shared L3-resident `B_super` (`<= 4 MiB`) plus a global THP `A`-prepack shared across outer `N`-strips so `A` is transposed/packed **once** across the entire `2048×2048` multiply.
4. **Hand-Scheduled `core::arch::asm!` `6×8` (`f64`) & `6×16` (`f32`) AVX2+FMA3 Micro-Kernels**:
   - Explicitly pins all 16 YMM registers (`ymm0..ymm11` accumulators, `ymm12..ymm13` aligned `vmovapd`/`vmovaps` `B` loads, `ymm14..ymm15` alternating `vbroadcastsd`/`vbroadcastss` `A` broadcasts) with zero stack spills, `+128B`-biased `disp8` VEX encodings, cross-step load pipelining, folded memory-source `vaddpd`/`vaddps` epilogues, and `#[cold] #[inline(never)]` edge-tile fallbacks (`758.7–822.8 GFLOP/s` `f32`, `382.8–396.9 GFLOP/s` `f64`).
5. **Overwrite (`beta = 0`) Modes, JIT Kernel Fusion & Multi-Threaded Level-1 Dispatch**:
   - `VEC_F64_GEMM_SET = 22` / `VEC_F32_GEMM_SET = 25` (`dgemm_set` / `sgemm_set` / `dgemv_set` / `sgemv_set`) eliminate initial `C` read bandwidth; the JIT fuses chained `vadd + vrelu` into single-pass AVX2 `vaddpd + vmaxpd`, passes `PRIM_VEC` operands directly in registers without `[r13]` stack traffic, and dispatches Level-1 vector operations (`len >= 65,536`) across the lock-free persistent worker pool (`209–232 GB/s`).
