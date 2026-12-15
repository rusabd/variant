# Variant Language Quick Cheat Sheet

Full specification: [designs/language-spec.md](file:///home/ubuntu/dev/variant/designs/language-spec.md) | Benchmarks: [bench/README.md](file:///home/ubuntu/dev/variant/bench/README.md)

---

## 1. Core 28 Single-Byte Primitives

All stack cells and registers are 64-bit (`u64` / `i64` / raw host pointers). Stack notation: `( before -- after )`.

### Stack, Return Stack & Registers
| Op | ID | Name | Stack Effect | Semantics |
|:--:|---:|---|---|---|
| `.` / `\0` | `0` | **NOP** | `( -- )` | No-op (all unhooked byte slots `0x00..0xFF` default to `NOP`) |
| `d` | `16` | **Dup** | `( a -- a a )` | Duplicate TOS |
| `x` | `17` | **Swap** | `( a b -- b a )` | Swap top two items |
| `p` | `18` | **Drop** | `( a -- )` | Discard TOS |
| `o` | `23` | **Over** | `( a b -- a b a )` | Copy second item to TOS |
| `t` | `25` | **ToR** | `( val -- )` | Move TOS to Return Stack (`>r`) |
| `f` | `26` | **FromR** | `( -- val )` | Pop Return Stack to Data Stack (`r>`) |
| `r` | `21` | **RegGet** | `( -- val )` | `r <0..15>`: push non-aliasing register `regs[idx]` (`r0..r3` pinned in `R8..R11` in JIT) |
| `w` | `22` | **RegPut** | `( val -- )` | `w <0..15>`: pop into `regs[idx]` |

### Literals & Bitwise / ALU
| Op | ID | Name | Stack Effect | Semantics |
|:--:|---:|---|---|---|
| `#` | `1` | **Lit8** | `( -- u8 )` | `# <byte>`: push unsigned immediate byte (`0..255`) |
| `-` | `2` | **Sub** | `( a b -- a-b )` | Wrapping 64-bit subtraction (`a + b` is `a - (0 - b)`) |
| `^` | `3` | **Xor** | `( a b -- a^b )` | Bitwise XOR |
| `&` | `4` | **And** | `( a b -- a&b )` | Bitwise AND |
| `>` | `5` | **Shift** | `( a n -- r )` | Signed `n as i64`: `n >= 0` arithmetic `>>` (clamped at 63); `n < 0` logical `<< (-n)` |

### Raw Memory & VM Context
| Op | ID | Name | Stack Effect | Semantics |
|:--:|---:|---|---|---|
| `@` | `6` | **Load8** | `( addr -- u8 )` | Raw byte load `*(u8*)addr` |
| `!` | `7` | **Store8** | `( val addr -- )` | Pure data byte store `*(u8*)addr = val` (non-aliasing, zero JIT guards) |
| `[` | `8` | **Load64** | `( addr -- u64 )` | Unaligned 64-bit load `*(u64*)addr` |
| `]` | `9` | **Store64** | `( val addr -- )` | Pure data unaligned 64-bit store `*(u64*)addr = val` (non-aliasing, zero JIT guards) |
| `$` | `10` | **Here** | `( -- ip )` | Push runtime `ip` (address of byte immediately after `$`) |
| `%` | `11` | **Ctx** | `( -- ctx )` | Push `&mut VmCtx` (`+0` `rp`, `+8` `sp`, `+32` `code_base`, `+40` `heap_base`, `+48` `heap_size`, `+64` `ivt[256]`) |

### Control Flow, Code Modification, Block Copy-XOR, Hooks, Traps & SIMD
| Op | ID | Name | Stack Effect | Semantics |
|:--:|---:|---|---|---|
| `j` | `14` | **Jump** | `( -- )` | `j <i8>`: relative jump `ip += 1 + rel8` (commonly `j {->label}`) |
| `;` | `15` | **Ret** | `( -- )` | Pop return address from Return Stack into `ip` (halts VM if empty, returning TOS) |
| `m` | `12` | **Mutate** | `( val off -- )` | IP-relative 1-byte code patch: `*(ip + (off as isize)) = val as u8` |
| `q` | `24` | **Poke** | `( val addr -- )` | Arbitrary-address 1-byte code/meta write with JIT cache invalidation |
| `v` | `13` | **BlockCopyXor** | `( src dst len key -- )` | Overlap-safe block transform `dst[i] = src[i] ^ key` (`key=0` -> fast `memmove`) |
| `k` | `20` | **Hook** | `( target op -- )` | Bind opcode slot `ivt[op & 0xFF] = target` (`< 32` primitive ID, `>= 32` subroutine ptr) |
| `~` | `19` | **Sys** | `( args... id -- res )` | OS trap / C FFI call (see §2) |
| `V` | `27` | **Vec** | `( a b dst len op -- )` | AVX2+FMA3 vector, GEMV, and 4-level BLIS GEMM engine (see §3) |

---

## 2. Host Traps (`~`)

| Call Pattern | ID | Description |
|---|---:|---|
| `code # 0 ~` | `0` | `exit(code)` |
| `fd buf len # 1 ~` | `1` | POSIX `read(fd, buf, len) -> n` |
| `fd buf len # 2 ~` | `2` | POSIX `write(fd, buf, len) -> n` |
| `size # 3 ~` | `3` | `mmap` zeroed RW memory (`>= 2 MiB` auto-aligned to 2 MiB + `MADV_HUGEPAGE`) `-> ptr` |
| `ptr size # 4 ~` | `4` | `munmap(ptr, size) -> 0` |
| `a0 a1 a2 a3 a4 a5 nr # 5 ~` | `5` | Raw Linux `syscall(nr, a0..a5) -> res` |
| `cstr_ptr # 6 ~` | `6` | `dlopen(cstr_ptr, RTLD_LAZY) -> handle` (`0` = current process) |
| `handle cstr_ptr # 7 ~` | `7` | `dlsym(handle, cstr_ptr) -> fn_ptr` |
| `a0..aN nargs fn_ptr # 8 ~` | `8` | `ccall` raw C function (`0..=6` args) `-> u64` |

---

## 3. `V` (`PRIM_VEC`) Vector & Matrix Modes

Stack signature: `( a b dst len_or_dims # <op> V )` (or shorthand macros from [forth.var](file:///home/ubuntu/dev/variant/examples/forth.var) / [linalg.var](file:///home/ubuntu/dev/variant/examples/linalg.var)):

| `# op` | Macro | Precision | Semantics (`len >= 65,536` Level-1 & large GEMM/GEMV auto-parallelize across `VARIANT_THREADS`) |
|---:|---|---|---|
| `0` | `vadd` | `f64` | `dst[0..len] = a[i] + b[i]` *(chained `vadd` + `vrelu` auto-fuses in JIT)* |
| `1` | `vmul` | `f64` | `dst[0..len] = a[i] * b[i]` |
| `2` | `vaxpy` | `f64` | `dst[0..len] += (*a) * b[i]` (`a` points to scalar `alpha`) |
| `3` | `vdot` | `f64` | `*dst = sum(a[i] * b[i])` |
| `4` | `vscale` | `f64` | `dst[0..len] = (*a) * b[i]` (`b` unused in `vrelu`: pass `# 0`) |
| `5` | `vrelu` | `f64` | `dst[0..len] = max(0.0, a[i])` (`b` unused: pass `# 0`) |
| `6` / `22` | `dgemm` / `dgemm_set` | `f64` | `C += A * B` (`6`) or `C = A * B` (`22`, `beta=0`); `N=1` triggers fast L3 `GEMV` |
| `7` / `8` | `saxpy` / `sdot` | `f32` | Single-precision `axpy` (`7`) and `dot` (`8`) |
| `9` / `25` | `sgemm` / `sgemm_set` | `f32` | `C += A * B` (`9`) or `C = A * B` (`25`, `beta=0`) |

- **Dimension encoding (`len_or_dims`)**: `< 2^20` = square `N×N×N`; else `M | (N << 20) | (K << 40)` (use `\dims(N)`, `\dims(M, K)` for GEMV, `\dims(M, N, K)` for rectangular GEMM, or runtime `M N K dgemm_set_mnk` / `M K dgemv_set`).

---

## 4. Assembler (`.var`) Syntax & Directives ([asm.rs](file:///home/ubuntu/dev/variant/src/asm.rs))

- **Literals & Labels**:
  - `:loop` — label definition (0 bytes).
  - `42`, `0x2A`, `'A'`, `"hello\n\0"` — raw 1-byte / UTF-8 byte emission (`j-5` emits `j` + signed `-5`; `-` followed by space is `Sub`).
  - `{expr}` — 1-byte computed expression (`+ - * / & | ^ << >>`, `$` = current offset); `{->label}` = relative `i8` jump offset to `:label`.
  - `{{expr}}` — 8-byte little-endian `u64` (used with `std.var`'s `L {{0x1234...}}`).
- **Code & Metaprogramming Directives**:
  - `\include("path.var")` — splice file relative to current source file.
  - `\pad(n)` / `\align(n)` / `\xor(key) ( body... )` — zero-fill, align, or XOR-encode an assembled block.
  - `\macro name ( body... )` — zero-overhead inline expansion with hygienic local labels.
  - `\word name ( body... )` — allocates an unused IVT opcode (`0x80..0xFE`), emits a 7-byte position-independent `k` hook installer, and binds `name` to that 1-byte call.
  - `\meta_run ( ... )` / `\meta name ( ... )` — execute Variant code at **compile time** inside `meta_vm` (`heap+0` = `here`, `heap+64..` = output buffer) to synthesize/backpatch bytecode (`if`/`else`/`then`).
- **Float, Vector & Matrix Heap Directives** *(require `std.var` / `forth.var` / `linalg.var`)*:
  - `\f64(3.14)` / `\f32(3.14)` — push IEEE-754 bits via `L {{...}}`.
  - `\f64vec vx ( 1.0, 2.0, 3.0 )` / `\f64zeros vy ( 3 )` (and `\f32vec` / `\f32zeros`) — 64B-aligned heap vector; auto-binds `vx` (ptr) and `vx_len`.
  - `\f64mat A ( 1, 2, 3 ; 4, 5, 6 )` / `\f64mat_zeros C ( 2, 3 )` (and `\f32mat` / `\f32mat_zeros`) — `;` separates rows; auto-binds `A` (ptr), `A_len`, `A_rows`, `A_cols`.
  - **Naming tip**: Avoid naming macros/arrays after single-letter lowercase core opcodes (`d x p o m v j k q r w t f`), e.g. prefer `vx`/`vy` over `x` (which is `Swap`).

---

## 5. Standard Libraries & Core Idioms

### `std.var` + `forth.var` + `linalg.var`
```text
\include("examples/linalg.var")   // includes forth.var -> std.var

// Readable aliases: dup swap drop over tor fromr add sub xor and shl shr neg not
//                   ld8 st8 ld64 st64 ctx heap ret hook poke lt gt
// 64-bit & string literals:  L {{1000000}}    S {end - s} :s "hi\n" :end

// Structured control flow (Forth booleans: -1 = true, 0 = false):
r 0 # 10 lt if
  r 0 # 1 add w 0
else
  # 0 w 0
then

begin  r 0 # 100 lt  while  r 0 # 1 add w 0  repeat
begin  r 0 # 1 sub dup w 0 # 1 lt  until

// Vector & matrix helpers (linalg.var):
//   vx vy vx_len vdot_val            -> ( -- f64_bits )
//   \f64(2.5) vx vy vx_len vaxpy_s   -> vy += 2.5 * vx
//   A vx vy A_rows A_cols dgemv_set  -> vy = A * vx
//   A B C M N K dgemm_set_mnk        -> C  = A * B
```

### Raw Self-Modifying Idioms (Core ISA Only, Zero Includes)
```text
// 1. Signed `<` mask: (a - b) >> 63  ->  -1 (0xFFFF..FF) if a < b, else 0
- # 63 >

// 2. 7-byte re-entrant self-modifying `if` (mask on TOS: 0 = run 5B body, -1 = skip 5B body)
# 5 & # 1 m j 0  <5-byte-body>

// 3. Position-independent runtime opcode hook (bind '+' to :my_add)
j {->install}
:my_add  # 0 x - - ;
:install $ # {$ - 1 - my_add} - # '+' k
```

---

## 6. CLI & Interactive REPL

```bash
variant                                              # Launch interactive REPL
variant repl --jit --load examples/linalg.var        # REPL with x86-64 JIT & linalg preloaded
variant run prog.var --jit [--stack] [--profile] [--dump-jit] [--trace]
variant asm prog.var -o prog.vbin                    # Assemble .var -> raw 1:1 bytecode
variant -e '# 40 # 2 # 0 x - - ;' --jit --stack      # Run inline snippet (prints 42)
```

**REPL Slash Commands**:
`/stack` (`/s`), `/f64` (`/f`), `/f32`, `/show [name]`, `/vec <addr|name|rN> <len> [f32]`, `/mat <addr|name|rN> <rows> <cols> [f32]`, `/mem <addr> [len]`, `/ivt`, `/dict`, `/jit`, `/trace`, `/load <file>`, `/asm <code>`, `/clear`, `/reset`, `/help`, `/quit`.
