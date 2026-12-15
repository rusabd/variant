# Variant

**Variant** is a minimal, self-modifying, C-level-memory interpreted language, paired 1:1 byte-assembler, interactive REPL, and optimizing x86-64 JIT — built in Rust with **zero external crate dependencies** and **Lean 4 formal verification** (`hax` → `44` `sorry`-free theorems).

Inspired by computer virus mechanics — **Interrupt Vector Table (IVT) opcode hooking**, **position-independent delta-offset code (`$`)**, **inline self-modifying conditionals (`m`)**, and **polymorphic block copy-XOR (`v`)** — Variant defines only **28 single-byte core primitives**. Everything else (addition, comparisons, structured `if`/`else`/`then` & `begin`/`while`/`repeat` Forth metaprogramming, closures, C FFI, and high-level linear algebra macros) is built through runtime IVT extensions and compile-time metaprogramming.

---

## Headline Performance (16-Core Xeon E5-2699 v3, AVX2 + FMA3)

Full methodology, Cold vs. Warm `CLOCK_MONOTONIC` timings, and reproduction instructions are documented in **[bench/README.md](file:///home/ubuntu/dev/variant/bench/README.md)**:

- **Beats OpenBLAS Multi-Threaded & Single-Threaded**:
  - **`matvec + bias + ReLU + dot` (`1024×1024` `f64` × 25)**: **`0.88 ms` (`60.0 GF/s`)** — **1.26× faster** than multi-threaded OpenBLAS (`1.11 ms`) and **16.1× faster** than `gcc -O3 -march=native` (`14.15 ms`).
  - **`DGEMM` `512×512` `f64` / `SGEMM` `512×512` `f32`**: **`0.86 ms` (`312.2 GF/s`)** and **`0.45 ms` (`599.1 GF/s`)** — **2.52×** and **1.39× faster** than multi-threaded OpenBLAS.
  - **`DGEMM` `1024×1024` `f64` / `SGEMM` `1024×1024` `f32`**: **`8.11 ms` (`264.9 GF/s`, peak `356.8 GF/s`)** and **`3.72 ms` (`577.5 GF/s`, peak `782.1 GF/s`)** — **1.12×** and **1.24× faster** than multi-threaded OpenBLAS Warm (**1.47×** faster Cold).
  - **`DGEMM` & `SGEMM` `2048×2048` (96 MiB / 48 MiB > L3)**: Reaches **`386.4 GF/s` (`f64`, min `396.9 GF/s`)** and **`810.7 GF/s` (`f32`, min `822.8 GF/s`)** standalone, beating OpenBLAS on every 1-thread Cold & Warm call and every multi-threaded Cold call via 2 MiB Transparent Huge Pages (`MADV_HUGEPAGE`).
  - **Out-of-L3 Level-1 Vector Stream (`1,048,576` `f64` × 25)**: **`8.41 ms` (`199.5 GB/s`)** across 16 cores (**8.92×** speedup over 1-thread with bit-exact deterministic `vdot` reduction).
- **Beats / Matches Optimizing Native Compilers on Scalar & Shootout Workloads**:
  - **`binary-trees` (depth 14)**: **`8.88 ms`** — **1.14× faster** than `gcc -O3` (`10.12 ms`), **2.12× faster** than `clang -O3` (`18.82 ms`), **2.39× faster** than `Rust -O3` (`21.24 ms`), and **2.79× faster** than `Go` (`24.77 ms`).
  - **`100,000 × fib(92)` (31-byte self-modifying program)**: **`5.16 ms` (`51.6 ns/call`)** — **1.19× faster** than `gcc -O3` (`6.15 ms`) and **1.51× faster** than `Go` (`7.78 ms`).

---

## Quickstart

### Build & Run Examples

```bash
cargo build --release

# Hello world, 31-byte self-modifying Fibonacci, polymorphic XOR payload, raw libc FFI
./target/release/variant run examples/hello.var
./target/release/variant run examples/fib.var --jit
./target/release/variant run examples/poly.var --jit
./target/release/variant run examples/ffi_strlen.var --jit
```

### Interactive REPL & On-the-Fly Vector / Matrix Math

```bash
./target/release/variant repl --jit --load examples/linalg.var
```

Inside the REPL:

```text
var> \f64mat A 2 3 ( 1.0 2.0 3.0  4.0 5.0 6.0 )
var> \f64vec x 3 ( 0.5 1.0 -0.5 )
var> \f64vec y 2 ( 0.0 0.0 )
var> A x y # 2 # 3 dgemv_set
var> /show y
y (f64vec[2] @ 0x...): [1, 4]
var> x x # 3 vdot_val
var> /f64
[0] 1.5  (0x3ff8000000000000)
```

---

## Verification, Formal Proofs & Interactive Course

```bash
# 1. Unit & 28 end-to-end integration tests (interpreter + JIT + multi-threaded BLAS parity)
cargo test --workspace

# 2. 8-lesson interactive Variant course verifier (interpreter + JIT)
python3 course/verify.py --solutions

# 3. Lean 4 formal proofs (`variant-core` -> `hax` -> 44 sorry-free theorems)
cd variant-core/proofs/lean && lake build
```

---

## Documentation & Repository Map

- **[designs/language-spec.md](file:///home/ubuntu/dev/variant/designs/language-spec.md)** — Complete ISA specification, `VmCtx` layout, viral idioms, paired `.var` assembler & Forth metaprogramming, x86-64 JIT architecture, 4-level BLIS/AVX2 engine, and Lean 4 proof summary.
- **[bench/README.md](file:///home/ubuntu/dev/variant/bench/README.md)** — Hardware specs, Cold vs. Warm benchmark methodology, and full comparison tables against OpenBLAS, GCC, Clang, Rust, and Go.
- **[course/](file:///home/ubuntu/dev/variant/course/verify.py)** — 8 progressive hands-on lessons (`01`–`08`) with exercises, reference solutions, and automated verification.
- **[examples/](file:///home/ubuntu/dev/variant/examples/linalg.var)** — Standard extensions ([std.var](file:///home/ubuntu/dev/variant/examples/std.var)), Forth structured control flow ([forth.var](file:///home/ubuntu/dev/variant/examples/forth.var)), linear algebra macros ([linalg.var](file:///home/ubuntu/dev/variant/examples/linalg.var)), polymorphic code ([poly.var](file:///home/ubuntu/dev/variant/examples/poly.var)), viral closures ([closure.var](file:///home/ubuntu/dev/variant/examples/closure.var)), and C FFI ([ffi_strlen.var](file:///home/ubuntu/dev/variant/examples/ffi_strlen.var)).
- **[variant-core/](file:///home/ubuntu/dev/variant/variant-core/src/lib.rs)** — `#![forbid(unsafe_code)]` core semantics crate extracted to Lean 4 ([ProofObligations.lean](file:///home/ubuntu/dev/variant/variant-core/proofs/lean/VariantCore/Verification/ProofObligations.lean)).
