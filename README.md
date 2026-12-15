# Variant

**Variant** is a minimal, self-modifying, C-level-memory interpreted language, paired 1:1 byte-assembler, interactive REPL, and optimizing x86-64 JIT — built in Rust with **zero external crate dependencies** and **Lean 4 formal verification** (`hax` → `44` `sorry`-free theorems).

Inspired by computer virus mechanics — **Interrupt Vector Table (IVT) opcode hooking**, **position-independent delta-offset code (`$`)**, **inline self-modifying conditionals (`m`)**, and **polymorphic block copy-XOR (`v`)** — Variant defines only **28 single-byte core primitives**. Everything else (addition, comparisons, structured `if`/`else`/`then` & `begin`/`while`/`repeat` Forth metaprogramming, closures, C FFI, and high-level linear algebra macros) is built through runtime IVT extensions and compile-time metaprogramming.

---

## Headline Performance (16 Pinned Cores, Xeon E5-2699 v3, AVX2 + FMA3)

Full methodology, Cold vs. Warm `CLOCK_MONOTONIC` timings, and reproduction instructions are documented in **[bench/README.md](file:///home/ubuntu/dev/variant/bench/README.md)**:

- **Beats OpenBLAS Multi-Threaded & Single-Threaded**:
  - **`matvec + bias + ReLU + dot` (`1024×1024` `f64` × 25)**: **`0.70 ms` (`74.6 GF/s`, `0.69–0.78 ms`)** — **1.31× faster** than multi-threaded OpenBLAS (`0.92 ms`), **1.38× faster** 1-thread (`7.27` vs `10.05 ms`), and **20.4× faster** than `gcc -O3 -march=native` (`14.29 ms`).
  - **`DGEMM` `512×512` `f64` / `SGEMM` `512×512` `f32`**: **`0.80 ms` (`336.0 GF/s`)** (**1.68× faster** than OpenBLAS MT `1.34 ms`) and **`0.41 ms` (`649.0 GF/s`)** (**1.54× faster** Cold than OpenBLAS MT).
  - **`DGEMM` `1024×1024` `f64` / `SGEMM` `1024×1024` `f32`**: **`5.83 ms` (`368.3 GF/s`, `5.82–5.91 ms`)** and **`3.27 ms` (`656.5 GF/s`, min `2.74 ms = 783.8 GF/s`)** — **1.14×** and **1.17× faster** than multi-threaded OpenBLAS Warm (**1.28×–2.12× faster Cold**).
  - **`DGEMM` & `SGEMM` `2048×2048` (96 MiB / 48 MiB > L3)**: **`44.88 ms` (`382.8 GF/s`, min `43.77 ms = 392.5 GF/s`)** and **`22.64 ms` (`758.7 GF/s`, `22.62–22.78 ms`)** — beating multi-threaded OpenBLAS (`50.42 ms` / `26.04 ms`) both **Warm (`1.12×–1.15×`)** and **Cold (`1.25×–1.30×`)**.
  - **Out-of-L3 Level-1 Vector Stream (`1,048,576` `f64` × 25)**: **`8.03 ms` (`209.0 GB/s`, min `7.23 ms = 232.0 GB/s`)** across 16 cores (**9.46×** speedup over 1-thread with bit-exact deterministic `vdot` reduction).
- **Beats / Matches Optimizing Native Compilers on Scalar & Shootout Workloads**:
  - **`binary-trees` (depth 14)**: **`9.00 ms`** — **1.17× faster** than `gcc -O3` (`10.51 ms`), **2.05× faster** than `clang -O3` (`18.44 ms`), **2.49× faster** than `Rust -O3` (`22.40 ms`), and **2.85× faster** than `Go` (`25.67 ms`).
  - **`100,000 × fib(92)` (31-byte self-modifying program)**: **`5.16 ms` (`51.6 ns/call`)** — **1.24× faster** than `gcc -O3` (`6.38 ms`) and **1.54× faster** than `Go` (`7.94 ms`).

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
var> \f64mat A ( 1.0 2.0 3.0 ; 4.0 5.0 6.0 )
var> \f64vec vx ( 0.5 1.0 -0.5 )
var> \f64zeros vy ( 2 )
var> A vx vy A_rows A_cols dgemv_set
var> /show vy
var> vx vx vx_len vdot_val
var> /f64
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

- **[designs/cheatsheet.md](file:///home/ubuntu/dev/variant/designs/cheatsheet.md)** — One-page quick reference for Variant's 28 core primitives, traps, `V` SIMD/BLAS modes, assembler directives, Forth control flow, and REPL commands.
- **[designs/language-spec.md](file:///home/ubuntu/dev/variant/designs/language-spec.md)** — Complete ISA specification, `VmCtx` layout, viral idioms, paired `.var` assembler & Forth metaprogramming, x86-64 JIT architecture, 4-level BLIS/AVX2 engine, and Lean 4 proof summary.
- **[bench/README.md](file:///home/ubuntu/dev/variant/bench/README.md)** — Hardware specs, Cold vs. Warm benchmark methodology, and full comparison tables against OpenBLAS, GCC, Clang, Rust, and Go.
- **[course/](file:///home/ubuntu/dev/variant/course/verify.py)** — 8 progressive hands-on lessons (`01`–`08`) with exercises, reference solutions, and automated verification.
- **[examples/](file:///home/ubuntu/dev/variant/examples/linalg.var)** — Standard extensions ([std.var](file:///home/ubuntu/dev/variant/examples/std.var)), Forth structured control flow ([forth.var](file:///home/ubuntu/dev/variant/examples/forth.var)), linear algebra macros ([linalg.var](file:///home/ubuntu/dev/variant/examples/linalg.var)), polymorphic code ([poly.var](file:///home/ubuntu/dev/variant/examples/poly.var)), viral closures ([closure.var](file:///home/ubuntu/dev/variant/examples/closure.var)), and C FFI ([ffi_strlen.var](file:///home/ubuntu/dev/variant/examples/ffi_strlen.var)).
- **[variant-core/](file:///home/ubuntu/dev/variant/variant-core/src/lib.rs)** — `#![forbid(unsafe_code)]` core semantics crate extracted to Lean 4 ([ProofObligations.lean](file:///home/ubuntu/dev/variant/variant-core/proofs/lean/VariantCore/Verification/ProofObligations.lean)).
