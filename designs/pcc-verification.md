# Proof-Carrying Bytecode (`.vpcc`) Verification Architecture

Variant achieves **C / OpenBLAS-level runtime throughput** by executing raw, tagless 64-bit bytecode without runtime bounds checks, runtime type tags, or store-aliasing guards. To guarantee deep semantic safety **without any runtime overhead**, Variant adopts **Proof-Carrying Bytecode (`.vpcc`)**:

1. **Assemble-Time Prover (`Z3` SMT-LIB2 `QF_BV` + Refinement Abstract Interpretation + Linear Region Capabilities)**:
   - Runs automatically during `variant asm`, `variant run <file.var>`, `variant check`, and `variant -e`.
   - Discharges arithmetic, array/matrix slice bounds, linear `mmap` lifetime/alias obligations, structured self-modifying code (SMC) transitions, and loop/recursion termination obligations via an incremental `z3 -in -smt2` solver subprocess.
   - Emits a compact sidecar certificate `<stem>.vpcc` alongside `<stem>.vbin` (`0` extra instructions or tags inside `.vbin`).
2. **Load-Time Verifier ($O(N)$ Single-Pass Certificate Checker)**:
   - Mandatory gate before executing `.vbin` (unless `--unchecked` is explicitly passed).
   - Verifies the 128-bit bytecode digest and checks every instruction boundary, abstract state transition, linear region transition, bounds witness, and ranking witness in **$O(N)$ linear time** (no SMT solver invoked at load/run time).
3. **Formally Verified Core Kernel (`variant-core::pcc` $\rightarrow$ Hax $\rightarrow$ Lean 4)**:
   - Core step-checking predicates (`#![forbid(unsafe_code)]`) live in `variant-core/src/pcc.rs` and are extracted via Hax into Lean 4 with machine-checked soundness theorems (`sorry`-free).

---

## 1. Eight Static Safety Domains (Zero Runtime Cost)

| # | Safety Domain | Static Mechanism | Bugs Caught Before Execution |
|---:|---|---|---|
| **1** | **Stack-height balance** | Exact `(dstack_depth, rstack_depth)` abstract state at every instruction, branch join, subroutine `;`, and loop back-edge (`delta == 0`). | Data/return stack underflow, stack overflow (`> 8,192`), `if`/`else` stack-height mismatch, loop stack drift, leaked `t`/`f` return-stack cells. |
| **2** | **Value-representation / tag safety** | Refinement tag lattice `ValTag` (`BoolMask` $\in \{0, -1\}$, `U8`, `U32`, `Int64`, `F32Bits`, `F64Bits`, `Ptr(RegionId, Domain, ElemKind)`, `PackedDims`, `FfiHandle`, `FfiFnPtr`) paired with `QF_BV` symbolic terms. | Non-boolean mask (`# 5`) passed to `?` or SMC branch (corrupting jump offsets), `f32`/`f64` representation mixups (`\f32vec` passed to `vadd`/`vdot` or `F32Bits` to `f64` ops), dereferencing integers/floats as pointers, hooking non-`CodePtr` into IVT. |
| **3** | **Control-flow well-formedness** | Exact instruction-boundary table (`is_insn_boundary[0..code_len)`), structured SMC target resolution, and `init_regs: u16` initialized-register bitmask + initialized local heap slots. | Jumping into the middle of `# <u8>`, `r/w <idx>`, `j <rel8>`, `L/G/Z {{u64}}`, or `S <len> "..."`; out-of-range jumps; falling into unencrypted `\xor` data; reading `r0..r15` or local scratch slots before initialization on any path. |
| **4** | **Local memory-layout validity** | Byte-accurate arena map over `heap_base + [0 .. 1,048,576)` separating typed `\f64vec`/`\f32vec`/`\f64mat`/`\f32mat` extents `[4096..)` from typed scalar scratch slots `[0..4096)`. | Partial-width misaligned overlaps across typed `F32`/`F64`/`Ptr` scratch slots, scratch writes colliding with static vectors/matrices, negative or `>= 1 MiB` heap offsets. |
| **5** | **Array / slice bounds safety** | Z3 `QF_BV` obligations `0 <= off` and `off + bytes <= region.logical_bytes` (with no `u64` wraparound) for `@`, `!`, `|`, `=`, `[`, `]`, `v`, `# 1..2 ~`, and `V` (1D vectors & unpacked 20-bit `M×N×K` GEMM matrices). | Out-of-bounds element indexing (`A # 4 f32_get` on 4-elem vector), page-boundary over-reads (`ld64` at `4092` in a `4096`B page), off-by-one loop bounds (`<= N`), mismatched GEMM matrix dimensions. |
| **6** | **Arithmetic / overflow safety** | Z3 `QF_BV` checks on division/modulo divisors, shift amounts, 20-bit `pack_dims` fields (`M, N, K < 2^20`), and non-overflowing byte-offset / allocation-size arithmetic (`idx << 2`, `M * N * elem_bytes`). | Provable division/modulo by zero, shift count overflow (`>= 64` in address/dimension shifts), 64-bit unsigned wraparound in pointer indexing or allocation sizing, 20-bit GEMM dimension packing overflow. |
| **7** | **Alias / lifetime / UAF safety** | Linear Region Capability FSM (`Unallocated -> Live(size) -> Freed`) for `# 3 ~` (`alloc_rw`) / `# 4 ~` (`free_rw`) + Domain-Separated Non-Aliasing enforcement (`Data` vs `Code` vs `VmCtx`) + `PRIM_VEC` output alias check. | Use-after-free (`UAF`), double-free, freeing interior/static-heap pointers, mismatched `munmap` byte size, region leaks inside loops, writing to `Code` or `VmCtx` via pure-data stores (`!`, `=`, `]`), illegal overlapping `GEMM` output aliasing. |
| **8** | **Termination, time, & heap bounds** | Z3 `QF_BV` well-founded ranking witnesses (`V_prev > 0 && 0 <= V_next < V_prev`) or verified EOF-bounded stream progress on every loop back-edge & recursive SCC, plus static stack/heap/mmap budget summaries. | Unconditional infinite loops (`j -2`), unsatisfiable loop exits, stationary or wrong-direction loop counters, unbounded recursion, unbounded `mmap` growth in loops, exceeding static `1 MiB` heap capacity. |

---

## 2. Self-Modifying Code (`SMC`) Verification Policy

Variant treats structured self-modifying code as a first-class verified paradigm while gating arbitrary runtime code synthesis behind explicit contracts:

1. **Automatically Verified Structured & Bounded SMC (Zero Annotations Required)**:
   - **Operand-Live Conditional & Loop Jumps (`m` + `j 0`)**:
     - `forth.var` short `if` / `while` (`# 0 # 1 - ^ # <len> & # 1 m j 0`), upgraded `if` / `while` (`. . . ? 9 G {{len}}`), short/long `until`, and `cnt_dec_until`.
     - Hand-written branchless SMC jumps (`<mask> # <rel8> & # <off> m ... j :target 0`), tracked via bounded operand sets `MutImm(target) ∈ {0, rel8}` provided `<mask>` has refinement `BoolMask` (`{0, -1}`) and `code[target - 1] == b'j'`.
   - **Inline Mutable Counters (`# :cnt <init>` + `m`)**:
     - `m` targeting `cnt` where `code[cnt - 1] == b'#'` preserves all instruction boundaries (`PRIM_LIT8` always reads 1 byte in `0..=255`) and yields a Z3-verified monotone ranking witness.
   - **Return-Address-Patching IVT Extensions (`std.var` & User Macros)**:
     - Startup `k` / `H` hooks installing `+`, `<`, `H`, `? <u8>`, `L {{u64}}`, `S <u8> "..."`, `G {{i64}}`, `Z {{i64}}`, `\word` definitions, and custom inline-immediate readers (`f d # <C> + t ... ;` such as `K <u8>`).
   - **Static Polymorphic `\xor(key)(...)` Payloads (`examples/poly.var`)**:
     - Tracks `XorSpanState ∈ {Encrypted(key), Decrypted}` per `\xor` span. Verifies that in-place `v` with matching `(addr, len, key)` decrypts ciphertext into valid verified instructions before execution and optionally re-encrypts behind `IP`.
2. **Explicit Contract Directive for Dynamic Code Synthesis (`\unsafe_smc`)**:
   - Arbitrary opcode morphing (`q` / `m` overwriting an opcode byte) or executing/hooking dynamically synthesized code in `Data` memory (`examples/closure.var`, Lesson 7 `07_poly_closure.var`) is **rejected by default**.
   - Opting in requires wrapping the dynamic synthesis/invocation block (or declaring hooked dynamic opcodes) with the zero-byte assembler contract directive:
     ```forth
     \unsafe_smc (
       // dynamic code synthesis / heap closure hooking
     )
     ```
   - The `.vpcc` certificate records the explicit `unsafe_smc_sites` count so downstream loaders know whether a binary is 100% pure-verified (`unsafe_smc_sites == 0`) or relies on audited dynamic SMC contracts.

---

## 3. Binary `.vpcc` Sidecar Certificate Format (`VPCC v1`)

All multi-byte integers are little-endian:

```text
+-------------------------------------------------------------------+
| Header (64 bytes)                                                 |
|   magic              : [u8; 8]  = b"VPCC\x01\x00\x00\x00"         |
|   code_len           : u32      exact .vbin byte length           |
|   flags              : u32      bit0 = has_unsafe_smc,            |
|                                 bit1 = has_io_stream_loop,        |
|                                 bit2 = has_ffi_call               |
|   code_hash_lo       : u64      128-bit FNV-1a / Sip-mix digest   |
|   code_hash_hi       : u64      over exact .vbin bytes            |
|   max_dstack         : u32      verified peak data stack cells    |
|   max_rstack         : u32      verified peak return stack cells  |
|   static_heap_bytes  : u64      verified static heap footprint    |
|   max_mmap_bytes     : u64      verified peak live mmap bytes     |
|   est_max_steps      : u64      static step bound (0 = I/O-bound) |
|   section_counts     : [u16; 4] (blocks, mem_proofs, loops, xors) |
+-------------------------------------------------------------------+
| Section 0: Instruction Boundary Bitset (`ceil(code_len / 8)` B)   |
+-------------------------------------------------------------------+
| Section 1: Verified Block Entry Table (`blocks` records)          |
|   pc                 : u32                                        |
|   dstack_depth       : u16                                        |
|   rstack_depth       : u16                                        |
|   init_regs_mask     : u16      r0..r15 initialized bitmask       |
|   live_regions_mask  : u16      linear mmap capability states     |
|   stack_tags_len     : u16      followed by `ValTag` bytes        |
|   reg_tags           : [u8; 16] `ValTag` per r0..r15              |
+-------------------------------------------------------------------+
| Section 2: Memory & Slice Bounds Witnesses (`mem_proofs` records) |
|   pc                 : u32      instruction offset                |
|   region_id          : u16      0 = StaticHeap, 1..K = Mmap(site) |
|   domain             : u8       RegionDomain (Data / Code / Ctx)  |
|   op_kind            : u8       Load/Store/Viral/Vec/Free/Alloc   |
|   region_size        : u64      proven capacity in bytes          |
|   off_hi             : u64      Z3-proven max byte offset         |
|   access_bytes       : u64      Z3-proven byte span               |
+-------------------------------------------------------------------+
| Section 3: Loop & Recursion Termination Witnesses (`loops` recs)  |
|   header_pc          : u32                                        |
|   backedge_pc        : u32                                        |
|   witness_kind       : u8       1=Z3Ranking, 2=IoEof, 3=FiniteSt  |
|   bound_hint         : u64      Z3 iteration bound (0 if dynamic) |
+-------------------------------------------------------------------+
| Section 4: Polymorphic `\xor` Plaintext Spans (`xors` records)    |
|   start_pc           : u32                                        |
|   len                : u32                                        |
|   xor_key            : u8                                         |
|   plaintext          : [u8; len]                                  |
+-------------------------------------------------------------------+
```

### $O(N)$ Load-Time Verification Algorithm (`verify_vpcc`)

Given `(vbin_bytes, vpcc_bytes)`:
1. Check `magic == "VPCC\x01\x00\x00\x00"`, `code_len == vbin_bytes.len()`, and `hash128(vbin_bytes) == (code_hash_lo, code_hash_hi)` (rejects any modified/corrupted `.vbin` or stale `.vpcc`).
2. Check resource caps (`max_dstack <= 65,536`, `max_rstack <= 65,536`, `static_heap_bytes <= DEFAULT_HEAP_BYTES`).
3. For each `\xor` span `(start, len, key, plaintext)`, check `vbin_bytes[start + i] ^ key == plaintext[i]` in $O(\text{len})$.
4. Linearly scan every reachable basic block and instruction boundary in `0..code_len`, invoking the Lean-verified `variant_core::pcc` step predicates:
   - `check_stack_step(depth, min_in, delta, max_dstack)`
   - `check_reg_init_read(init_mask, reg_idx)` / `apply_reg_write(init_mask, reg_idx)`
   - `check_jump_target_valid(target_pc, code_len, is_insn_boundary)`
   - `check_val_tag_compat(actual_tag, expected_tag)`
   - `check_region_access(region_state, domain, region_size, off_hi, access_bytes)`
   - `check_region_free(region_state, alloc_size, free_off, free_size)`
   - Verify every back-edge `target_pc <= curr_pc` has a valid entry in Section 3 (`check_loop_witness_valid`).
5. Total load-time complexity: **$O(N)$** in `code_len`, typically **$< 25\ \mu\text{s}$**, followed by **100% unmodified x86-64 JIT / VM execution**.

---

## 4. CLI & Zero-Byte Source Annotations

### CLI Enforcement
- `variant asm <in.var> [-o <out.vbin>] [--unchecked]`:
  - Runs the Z3-backed prover, verifies the resulting certificate with `verify_vpcc`, and writes both `<out.vbin>` and `<out.vpcc>`.
  - With `--unchecked`, skips `.vpcc` generation and emits raw `.vbin` only.
- `variant run <file.var|file.vbin> [--jit] [--unchecked] ...`:
  - For `.var`: assembles, generates `.vpcc` in memory, runs `verify_vpcc`, then executes.
  - For `.vbin` / `--raw`: loads sidecar `<stem>.vpcc` and runs `verify_vpcc` in $O(N)$ before execution (fails closed if `.vpcc` is missing or invalid unless `--unchecked` is passed).
- `variant check <file.var|file.vbin>`:
  - Runs full verification (proving `.var` via Z3 or checking `.vbin` + `.vpcc` in $O(N)$) and prints a human-readable safety & resource certificate report.
- `variant -e <code> [--jit] [--unchecked]`:
  - Verifies inline snippets before execution unless `--unchecked` is passed.

### Zero-Byte Source Directives
All verification directives emit **0 bytes** into `.vbin`:
- `\unsafe_smc ( <body> )`: Explicitly authorizes dynamic code synthesis / opcode morphing / data-pointer IVT hooks inside `<body>`.
- `\heap_bound ( <max_bytes> )`: Asserts a strict upper bound on total static + dynamic `mmap` bytes.
- `\step_bound ( <max_steps> )`: Asserts a strict compile-time upper bound on static execution steps.
