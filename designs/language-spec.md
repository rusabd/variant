# Variant Language Specification (v0.2)

**Variant** is a minimal, concise, high-performance interpreted language built around **self-modifying code**, **raw C-level memory access**, and **extensibility via runtime opcode hooking**. Its design borrows mechanics directly from computer viruses — Interrupt Vector Table (IVT) hooking, delta-offset position-independent code, NOP sleds, polymorphic XOR payloads, and code replication — and turns them into first-class programming primitives.

---

## 1. Design Principles

1. **Source *is* Bytecode**: Programs execute directly from raw bytes in memory. No runtime parser, no AST, no garbage collector, no hash-table dispatch.
2. **Von Neumann Raw Memory**: Code, data, stacks, and the VM's own dispatch table live in the host's flat 64-bit virtual address space. Pointers are raw 64-bit host addresses (`usize` / `*mut u8`).
3. **Extensibility via IVT Hooking**: A 256-entry **Opcode Vector Table** (`IVT`) lives in addressable memory. Defining a new operator or control structure means writing a code address into an unused byte slot (`0x00..0xFF`). Core primitives themselves can be hooked, wrapped, or remapped at runtime.
4. **Mutation *is* Control Flow**: There are **no conditional branches** (`jz`, `jnz`, `if`) and **no comparison operators** (`<`, `>`, `==`) in the core ISA. The only jump (`j`) takes a static 1-byte immediate offset. Conditional execution relies on mutating the upcoming instruction stream (`m`), block-mutating code (`v`), or patching return addresses (`RP`).
5. **Conciseness & Throughput**: Single-byte stack-based opcodes minimize code size (keeping hot loops inside L1 cache) while dedicated word-access (`[`/`]`) and bulk viral mutation (`v`) primitives preserve C-like speed.

---

## 2. Memory Model & VM State (`VmCtx`)

All addresses in Variant are **raw 64-bit host virtual addresses**. Unchecked raw loads/stores (`@`, `!`, `|`, `=`, `[`, `]`) operate directly on host memory, identical to C pointers.

Because null-page addresses (`0x0000`) are unmapped on modern OSes, the VM exposes its control structure via the `%` (`Ctx`) primitive, which pushes `&mut VmCtx as u64`.

### `VmCtx` Layout (`#[repr(C)]`)

Header fields are placed at offsets `0..56` so every field offset and the `ivt` base (`64`) fit in a single unsigned 1-byte `#` literal. The `ivt` is aligned to a 64-byte CPU cache line.

| Offset | Field | Type | Description |
|---:|---|---|---|
| `0` | `rp` | `*mut u64` | Pointer to the **top occupied word** of the Return Stack (`rstack_base - 8` when empty) |
| `8` | `sp` | `*mut u64` | Pointer to the **top occupied word** of the Data Stack (`dstack_base - 8` when empty) |
| `16` | `rstack_base` | `*mut u64` | Base address of Return Stack buffer (grows upward) |
| `24` | `dstack_base` | `*mut u64` | Base address of Data Stack buffer (grows upward) |
| `32` | `code_base` | `*mut u8` | Start address of loaded program buffer |
| `40` | `heap_base` | `*mut u8` | Start address of pre-allocated RW scratch arena |
| `48` | `heap_size` | `u64` | Size in bytes of pre-allocated scratch arena |
| `56` | `_reserved` | `u64` | Padding / future flags |
| `64..2111` | `ivt` | `[u64; 256]` | 256-entry Opcode Vector Table (`slot_addr = ctx + 64 + opcode * 8`) |
| `2112..2239` | `regs` | `[u64; 16]` | 16 non-aliasing 64-bit VM registers (`r0..r15`); `r0..r3` globally pinned to `R8..R11` in x86-64 JIT |

### Domain-Separated Non-Aliasing Memory Model

To maximize both pure-interpreter and JIT throughput while preserving first-class self-modifying code:
- **Pure Data Stores (`!`, `=`, `]`)**: Write directly to raw data memory (heap arena, `~` `mmap` buffers, C FFI buffers). By contract, `!`, `=`, and `]` **never** alias executable code pages, `VmCtx`/IVT, VM registers, or VM stacks (`dstack`/`rstack`). In the JIT, every `!`, `=`, and `]` compiles to a raw 1-instruction `mov` with **zero runtime store guards** (formally verified in Lean 4: `store_data_no_smc_guard`).
- **Explicit Viral/Meta Mutation (`m`, `q`, `v`, `k`)**: Self-modifying code and IVT hooking go through explicit primitives: `m` (IP-relative 1-byte SMC), `q` (arbitrary-address 1-byte code/meta patch), `v` (bulk viral copy/XOR), and `k` (dedicated IVT hook).
- **Non-Aliasing VM Registers (`r <0..15>`, `w <0..15>`) & Return Stack (`t`, `f`)**: Unaddressable by `!`/`]`, allowing the pure interpreter to keep `sp`, `rp`, and `regs[0..16]` in CPU registers/L1 without per-op `VmCtx` round-trips, and allowing the JIT to globally pin `r0..r3` in x86-64 `R8..R11` across all blocks and subroutine calls.

### IVT Dispatch Semantics

Every fetched opcode byte `op` (`0..255`) indexes `entry = ctx.ivt[op as usize]`:
- **`entry < 32`**: Execute built-in core primitive `entry` directly (all 32 slots `0..=31` defined).
- **`entry >= 32`**: Treated as a raw host code pointer (`*mut u8`). The VM pushes the current `ip` (pointing to the byte immediately after `op`) onto the Return Stack and sets `ip = entry as *mut u8`.

Because valid user-space pointers on 64-bit OSes are always `>= 0x1000`, primitive IDs (`0..31`) never collide with host code pointers. All uninitialized IVT slots are initialized to `0` (`NOP`), so every byte `0x00..0xFF` is safely executable as a NOP sled or metamorphic junk padding until hooked.

### Stack Conventions

- **Data Stack**: 64-bit cells (`u64` / `i64`), grows upward. `push(v)` does `sp += 8; *sp = v`. `pop()` does `v = *sp; sp -= 8`.
- **Return Stack**: 64-bit return addresses (`*mut u8 as u64`), grows upward. When a hooked opcode is invoked, `*ctx.rp` holds the exact return address (making `% [ [` read the caller's return address in 3 bytes).
- **Clean Halt**: Executing `;` (`Ret`) when `rp < rstack_base` halts the VM cleanly. If the data stack is non-empty, top-of-stack is returned as the VM exit status (otherwise `0`).

---

## 3. Core ISA (32 Primitives)

All operations operate on 64-bit stack cells. `ip` is incremented past the fetched opcode byte *before* the primitive executes (so inside every primitive, `ip` points to the byte immediately following the opcode).

| ID | Default Byte | Name | Stack Effect | Semantics |
|---:|:---:|---|---|---|
| `0` | `0x00`, `.` | **NOP** | `( -- )` | No-op. Both `0x00` and `'.'` (`0x2E`) map to ID `0` at startup. |
| `1` | `#` | **Lit8** | `( -- u8 )` | Read `*ip as u64`, push it, `ip += 1`. |
| `2` | `-` | **Sub** | `( a b -- a-b )` | 64-bit wrapping subtraction `a.wrapping_sub(b)`. |
| `3` | `^` | **Xor** | `( a b -- a^b )` | 64-bit bitwise XOR. |
| `4` | `&` | **And** | `( a b -- a&b )` | 64-bit bitwise AND. |
| `5` | `>` | **Shift** | `( a n -- r )` | Signed shift count `s = n as i64`. If `s >= 0`: arithmetic right shift `((a as i64) >> s.min(63)) as u64`. If `s < 0`: logical left shift (`0` if `-s >= 64`, else `a << (-s)`). |
| `6` | `@` | **Load8** | `( addr -- u8 )` | Raw read `*(addr as *const u8) as u64`. |
| `7` | `!` | **Store8** | `( val addr -- )` | Pure data byte write `*(addr as *mut u8) = val as u8` (non-aliasing, zero JIT guards). |
| `8` | `[` | **Load64** | `( addr -- u64 )` | Raw unaligned 64-bit read `(addr as *const u64).read_unaligned()`. |
| `9` | `]` | **Store64** | `( val addr -- )` | Pure data unaligned 64-bit write `(addr as *mut u64).write_unaligned(val)` (non-aliasing, zero JIT guards). |
| `10` | `$` | **Here** | `( -- ip )` | Push current `ip as u64` (byte immediately following `$`). Viral delta-offset. |
| `11` | `%` | **Ctx** | `( -- ctx )` | Push `&mut VmCtx as u64`. |
| `12` | `m` | **Mutate** | `( val off -- )` | IP-relative byte patch: `*(ip.offset(off as isize)) = val as u8`. |
| `13` | `v` | **Viral** | `( src dst len key -- )` | Overlap-safe block copy-XOR: `dst[i] = src[i] ^ (key as u8)` for `i in 0..len`. |
| `14` | `j` | **Jump** | `( -- )` | Static relative jump: `rel = (*ip as i8) as isize; ip = ip.offset(1 + rel)`. |
| `15` | `;` | **Ret** | `( -- )` | If `rp < rstack_base`, halt VM. Else pop `*rp` into `ip`. |
| `16` | `d` | **Dup** | `( a -- a a )` | Duplicate top of data stack. |
| `17` | `x` | **Swap** | `( a b -- b a )` | Swap top two data stack items. |
| `18` | `p` | **Drop** | `( a -- )` | Discard top of data stack. |
| `19` | `~` | **Sys** | `( args... id -- res )` | Host OS trap / C FFI bridge (see §4). |
| `20` | `k` | **Hook** | `( target op -- )` | Explicit IVT update: `ctx.ivt[op & 0xFF] = target` (triggers JIT IVT invalidation). |
| `21` | `r` | **RegGet** | `( -- val )` | Read 1-byte immediate `idx = *ip++ & 15`; push non-aliasing register `regs[idx]`. |
| `22` | `w` | **RegPut** | `( val -- )` | Read 1-byte immediate `idx = *ip++ & 15`; store `regs[idx] = val`. |
| `23` | `o` | **Over** | `( a b -- a b a )` | Copy second-from-top data stack item to top. |
| `24` | `q` | **Poke** | `( val addr -- )` | Explicit arbitrary-address code/meta byte write `*(addr as *mut u8) = val as u8` with full JIT SMC invalidation. |
| `25` | `t` | **ToR** | `( val -- )` | Move top of data stack onto return stack (`>r`). |
| `26` | `f` | **FromR** | `( -- val )` | Move top of return stack onto data stack (`r>`). |
| `27` | `V` | **Vec** | `( a b dst len op -- )` | Pure-data SIMD/matrix block primitive (`op & 0x1F` in `0..21`; GEMM flags `0x20` `ZERO_C`, `0x40` `TRANS_A`, `0x80` `TRANS_B`). |
| `28` | `*` | **Mul** | `( a b -- a*b )` | 64-bit wrapping multiplication `a.wrapping_mul(b)`. |
| `29` | `/` | **UDivMod** | `( a b -- quot rem )` | Total 64-bit unsigned division & remainder (`b == 0 -> (0, a)`, else `(a / b, a % b)`). |
| `30` | `\|` | **Load32** | `( addr -- u32 )` | Raw unaligned 32-bit zero-extending read `(addr as *const u32).read_unaligned() as u64`. |
| `31` | `=` | **Store32** | `( val addr -- )` | Pure data unaligned 32-bit write `(addr as *mut u32).write_unaligned(val as u32)` (non-aliasing, zero JIT guards). |

### Notes on `V` (Block-Vector & Matrix Primitive)

Symmetric with `v` (viral block copy-XOR), `V` provides a single minimal, pure-data (`StoreKind::Data`, zero SMC guards) vector/matrix primitive over raw Variant pointers:
- **`op & 0x1F` (`VEC_MODE_MASK = 0x1F`, modes `0..21`)**:
  - `f64` vector & reduction ops: `0` `vadd` (`dst = a + b`), `1` `vmul` (`dst = a * b`), `2` `vaxpy` (`dst += (*a) * b`), `3` `vdot` (`*dst = sum(a * b)`), `4` `vscale` (`dst = (*a) * b`), `5` `vrelu` (`dst = max(0, a)`), `10` `vexp` (`dst = exp(a)` via single-pass AVX2+FMA Cody-Waite range reduction), `11` `vrsqrt` (`dst = 1/sqrt(a)` via `vrsqrtps` + 3 Newton-Raphson FMA steps), `18` `vsum` (`*dst = sum(a)`), `19` `vmax` (`*dst = max(a)`, `-inf` if `len == 0`).
  - `f32` vector & reduction ops: `7` `saxpy`, `8` `sdot`, `12` `sadd`, `13` `smul`, `14` `sscale`, `15` `srelu`, `16` `sexp`, `17` `srsqrt`, `20` `ssum`, `21` `smax` (8× `f32`/YMM, 4×-unrolled AVX2+FMA, auto-parallelized across `ParallelPool` for `len >= 65,536`).
  - Under `--jit` on AVX2+FMA CPUs, `# <op> V` emits direct **4×-unrolled inline x86-64 AVX2+FMA machine code** (zero C-ABI call and zero `R8..R11` register spills) across both `f64` (`0..=5`, `18..=19`) and `f32` (`7..=8`, `12..=15`, `20..=21`) for `len < 65,536`, fuses chained `vadd` + `vrelu` (`VEC_F64_ADD_RELU_FUSED = 0x100`), and dispatches `len >= 65,536` across `ParallelPool`.
- **`op & 0x1F == 6` (`f64` GEMM) & `op & 0x1F == 9` (`f32` GEMM) + Flags `0x20`/`0x40`/`0x80`**:
  - `VEC_FLAG_ZERO_C = 0x20` (`32`): overwrite mode (`C = op(A) * op(B)`, `beta = 0`: `dgemm_set = 38`, `sgemm_set = 41`) vs. accumulate (`C += op(A) * op(B)`, `beta = 1`: `6`, `9`).
  - `VEC_FLAG_TRANS_A = 0x40` (`64`) and `VEC_FLAG_TRANS_B = 0x80` (`128`): fuse `A^T` (`K×M` row-major) and/or `B^T` (`N×K` row-major) directly into the AVX2 L2/L3 panel packers (`dgemm{,_set}_{tn,nt,tt}`, `sgemm{,_set}_{tn,nt,tt}`) with zero extra memory passes and zero changes to the `6×8` / `6×16` `asm!` micro-kernels (`vec_elem_bytes_valid_spec` proven in Lean 4).

### Notes on `v` (Viral Block Copy-XOR)

`v` unifies three essential operations into a single auto-vectorizable native loop:
- **`key == 0`**: C-speed overlap-safe `memmove(dst, src, len)`.
- **`src == dst, key != 0`**: In-place polymorphic XOR decrypt/encrypt of a code or data region.
- **`src != dst, key != 0`**: Polymorphic replication — copies a routine to a new address while simultaneously encrypting or decrypting it.

Overlap handling: if `dst > src` and `dst < src + len`, iterate backward `i = len-1..0`; otherwise iterate forward `i = 0..len`.

### Notes on `>` (Branchless Masking)

Because `>` performs an **arithmetic** right shift for positive counts:
- `(a - b) >> 63` produces `0xFFFF_FFFF_FFFF_FFFF` (`-1`, all bits set) when `a < b` (signed), and `0` when `a >= b`.
- This mask feeds directly into `&` and `m` for branchless self-modifying conditionals.

---

## 4. Host Trap & C Bridge (`~`)

`~` pops a trap `id`, then pops its arguments and pushes a single `u64` result (except traps that do not return or return void, which push `0` for stack uniformity unless noted).

| Trap ID | Name | Stack Effect | Description |
|---:|---|---|---|
| `0` | `exit` | `( code 0 -- ! )` | Immediately terminate process with exit code `code as i32`. |
| `1` | `read` | `( fd buf len 1 -- n )` | POSIX `read(fd, buf, len)` into raw pointer `buf`. Returns bytes read or `-errno`. |
| `2` | `write` | `( fd buf len 2 -- n )` | POSIX `write(fd, buf, len)` from raw pointer `buf`. Returns bytes written or `-errno`. |
| `3` | `alloc` | `( size 3 -- ptr )` | Allocate `size` zeroed bytes via `mmap(MAP_PRIVATE \| MAP_ANONYMOUS)` (raw RW memory; allocations `>= 2 MiB` are 2 MiB-aligned and advised with `MADV_HUGEPAGE`). Returns pointer or `0` on failure. |
| `4` | `free` | `( ptr size 4 -- res )` | Release `mmap` region via `munmap(ptr, size)`. Returns `0` or `-1`. |
| `5` | `syscall` | `( a0 a1 a2 a3 a4 a5 nr 5 -- res )` | Raw Linux `syscall(nr, a0..a5)` passthrough. |
| `6` | `dlopen` | `( cstr_ptr 6 -- handle )` | Load shared library via `dlopen(cstr_ptr, RTLD_LAZY)`. Passing `0` opens the host process symbol table. |
| `7` | `dlsym` | `( handle cstr_ptr 7 -- fn_ptr )` | Resolve C symbol address via `dlsym(handle, cstr_ptr)`. |
| `8` | `ccall` | `( a0..aN nargs fn_ptr 8 -- res )` | Call raw C function pointer with `nargs` (`0..=6`) integer/pointer arguments using the platform C ABI (`extern "C"`). |

*(No external Rust crates are required on Linux; `extern "C"` bindings link against system `libc` directly.)*

---

## 5. Viral Idioms & Standard Extensions

### 5.1 Inline Self-Modifying `if` (7 bytes, loop-safe)

Given a mask `C` on the stack (`0` = execute body, `-1` = skip a 5-byte body):

```text
# 5        // push body length (5)
&          // C & 5 -> 0 or 5
# 1        // offset +1 from post-'m' IP points to j's immediate byte
m          // M[IP + 1] = 0 or 5
j 0        // jumps 0 (falls through) or 5 (skips body)
<5 bytes>  // conditional body
```

Because `m` overwrites `j`'s immediate byte fresh on every pass, this pattern is re-entrant inside loops with zero cleanup.

### 5.2 Defining `+` and `<` (Left Shift) as 1-Byte Extensions

```text
// '+' routine (5 bytes): a + b = a - (0 - b)
:add  # 0 x - - ;

// '<' routine (5 bytes): a << n = a >> (-n)
:shl  # 0 x - > ;
```

Hooking `'+'` (`0x2B = 43`) into the IVT writes the runtime address of `:add` into `ctx + 64 + 43 * 8`:
- Using delta-offset `$` so the hook installer is position-independent, store `addr_of_add` via `]`.
- From that moment on, `+` is a 1-byte native-speed instruction.

### 5.3 Defining `?` (1-Byte `if` Macro via Return-Address Patching)

Once `+` is hooked, `?` can be defined in **16 bytes** and invoked as `<mask> ? <len> <body...>`:

```text
// Entry stack: ( mask ), *rp points directly at <len>
:if_macro
  % [ [ @       // ( mask len )         read inline <len> byte at *rp
  &             // ( mask&len )         0 if execute, len if skip
  # 1 +         // ( 1 + (mask&len) )   advance past <len> + optional body
  % [ [ +       // ( new_ret_ip )       add to caller's return address
  % [ ]         // ( )                  overwrite *rp with new_ret_ip
  ;             // return into body or right past it
```

### 5.4 Defining `L` (1-Byte Inline `Lit64`)

Invoked as `L {{0xDEADBEEFCAFEBABE}}`:

```text
:lit64
  % [ [         // ( ret_ip )           points to 8-byte little-endian literal
  d [           // ( ret_ip val )       read 64-bit value
  x # 8 +       // ( val ret_ip+8 )     advance past the 8 inline bytes
  % [ ]         // ( val )              patch caller return address
  ;
```

### 5.5 Polymorphic Self-Decrypting Payload

Using `v` and the assembler's `\xor(key)(...)` directive, code can stay encrypted in memory until immediately before execution, then re-encrypt itself afterward:

```text
// Decrypt payload in-place ahead of IP, run it, re-encrypt it
// Runtime '$' pushes IP+1 (which is assembler '$' - 1 at the immediate byte)
$ # {payload - $ + 1} +      // src = &payload
d                            // dst = &payload
# {end - payload}            // len
# 0x5A                       // key
v                            // decrypt in-place!

:payload
\xor(0x5A) (
  // encrypted payload bytecode lives here
  ...
)
:end

// Re-encrypt behind IP (same key restores ciphertext)
$ # {$ - 1 - payload} - d # {end - payload} # 0x5A v
```

### 5.6 Viral Closures (Replication + Mutation)

To build a specialized closure `add_k` from a template `# 0 + ;` (4 bytes):
1. Allocate (or carve from `heap_base`) 4 bytes at `dst`.
2. Copy the 4-byte template from `$ + offset` to `dst` with `v` (`key = 0`).
3. Patch the literal byte at `dst + 1` with `k` using `!`.
4. Either bind `dst` into an IVT opcode slot or return `dst` as a callable code pointer.

### 5.7 Core Opcode Hooking & Chaining

To intercept every byte store (`!`, primitive ID `7`):
1. Move primitive ID `7` into an unused slot, e.g. `IVT['W'] = 7`.
2. Write the wrapper routine's address into `IVT['!']`.
3. Inside the wrapper, inspect/log `(val, addr)` and invoke `W` to execute the real primitive store, then `;`.

---

## 6. Paired Zero-Abstraction Byte-Assembler (`.var`)

Variant executes raw binary files (`.vbin`) directly, and ships with a paired 1:1 byte-assembler (`.var` → raw bytes) that adds labels, offset math, literals, and compile-time XOR blocks with zero hidden instructions.

### Lexical & Syntax Rules

1. **Comments**: `//` to end of line is ignored.
2. **Whitespace**: Ignored between tokens (concatenating single-byte opcodes like `%[[@&#1+%[[+%[];` is valid).
3. **Labels**: `:ident` defines a label bound to the current byte offset (no bytes emitted). Label names match `[A-Za-z_][A-Za-z0-9_]*`.
4. **Numeric Byte Literals** (1 byte each):
   - Hex: `0x00`..`0xFF` (e.g., `0x5A`).
   - Unsigned decimal: `0`..`255` (e.g., `64`).
   - Signed decimal: `-128`..`-1`, recognized **only** when `-` immediately precedes a digit (`0-9`) with no space (e.g., `j-5`). A `-` not immediately followed by a digit emits the `Sub` opcode (`0x2D`).
5. **Character & String Literals**:
   - `'c'` (with escapes `\n`, `\r`, `\t`, `\0`, `\\`, `\'`): emits 1 byte.
   - `"..."` (same escapes + `\"`, `\xNN`): emits raw UTF-8 bytes (not null-terminated unless `\0` is written).
6. **Computed Expressions**:
   - `{expr}`: evaluates `expr` (supporting `+`, `-`, `*`, `/`, `&`, `|`, `^`, `<<`, `>>`, parentheses, integers, labels, and `$` = byte offset of this emitted byte) and emits **1 byte** (assembler errors if outside `-128..=255`).
   - `{->label}`: shorthand for `{label - ($ + 1)}`, the exact relative `i8` offset expected by `j`.
   - `{{expr}}`: evaluates `expr` and emits an **8-byte little-endian `u64`**.
7. **Directives** (always prefixed with `\`):
   - `\xor(byte_expr) ( ... )`: assembles the body and XORs every emitted byte with `byte_expr & 0xFF`.
   - `\pad(count_expr)`: emits `count` zero bytes (`0x00` NOP sled / cavity).
   - `\align(n)`: emits `0x00` bytes until current offset is a multiple of `n`.
   - `\include("path")` / `\include_once("path")`: textually splices another `.var` file relative to the current file (`\include_once` skips already-included canonical paths).
   - `\macro name ( body... )`: defines a compile-time inline macro with automatic hygienic local labels. Invoked whenever identifier `name` appears in source.
   - `\word name ( body... )`: defines a named subroutine, automatically allocates an unused IVT slot in `0x80..0xFE`, emits a position-independent hook installer (`$ # <delta> - # <slot> k`, auto-upgrading bodies `> 127`B via `G {{rel64}}`), and binds `name` to emit that 1-byte opcode.
   - `\proc name ( body... )`: defines a named subroutine requiring **zero IVT slots** (unlimited procedure count and body size), invoked via 9-byte `Z {{rel64}}` (`std_far_call`) and compiled by the JIT into `fast_blocks` inline / 1-instruction `call rel32`.
   - `\meta_run ( variant_code... )`: executes Variant bytecode immediately in the persistent compile-time `meta_vm` (used to bootstrap compile-time helpers like `E` emit, `C` here, `P` patch).
   - `\meta name ( variant_code... )`: defines a Forth-style `IMMEDIATE` compile-time word executed by the embedded `meta_vm` whenever `name` is encountered during assembly. Inside `meta_vm`, `heap_base + 0` holds `here` (`u64`), `heap_base + 8` holds `out_ptr` (`heap_base + 64`), and `heap_base + 64..` holds the live output bytecode buffer (`out[0..here]`), allowing compile-time Variant code to emit bytes and backpatch earlier offsets (`if`/`else`/`then`, `begin`/`until`, etc.).
8. **Identifiers & Single-Byte Opcodes**: An ASCII identifier `[A-Za-z_][A-Za-z0-9_]*` is first looked up in the active compile-time dictionary (`\meta`, `\macro`, `\word`). If found, it is expanded/executed; otherwise each character emits its exact ASCII byte 1:1 (preserving full compatibility with concatenated golfed opcodes like `%[[@&#1+%[[+%[];` and `xO+`).

### Two-Pass Assembly

- **Pass 1**: Tokenize, expand `\include`, record label offsets, and reserve exact byte widths (`{...}` = 1 byte, `{{...}}` = 8 bytes, `\pad`/`\align`/`\xor` compute exact sizes).
- **Pass 2**: Resolve all `{...}` and `{{...}}` expressions, apply `\xor` masks, verify `i8`/`u8` bounds, and emit the raw byte vector.

---

## 7. Implementation Architecture, JIT & Formal Verification

### Repository & Crate Layout

Zero external third-party Rust crates are used; the main `variant` crate depends only on the local `#![forbid(unsafe_code)]` path crate `variant-core`.

```text
variant-core/                 // Pure safe core semantics (#![forbid(unsafe_code)]), hax-verified
  src/
    lib.rs                    // Core primitive IDs (0..31), DEFAULT_OPS, NUM_REGS, VEC_* modes
    alu.rs                    // Wrapping sub/mul, total udivmod, u32 zero-ext & shift semantics
    guard.rs                  // Domain-separated StoreKind, VmCtx layout (2240 B), GEMM dim packing
    viral.rs                  // Overlap-safe copy direction & XOR-copy / XOR-in-place semantics
    semantics.rs              // Pure stack/ALU/register model for verified JIT peephole & loop rewrites
  proofs/lean/                // Auto-extracted via `cargo hax into lean` + Lean 4 proofs
    VariantCore/Verification/ProofObligations.lean  // 50 sorry-free theorems (`lake build`)
src/
  lib.rs                      // Library exports (`asm`, `jit`, `sys`, `vec_ops`, `vm`)
  main.rs                     // CLI (`run`, `asm`, `repl`, `-e`) + persistent REPL
  vm.rs                       // VmCtx, mmap arenas, IVT initialization, register-cached dispatch loop
  vec_ops.rs                  // AVX2+FMA3 asm! 6x8/6x16 4-level THP GEMM, dynamic-chunk L3 GEMV, MT Level-1 vector pool
  jit.rs                      // x86-64 optimizing JIT, inline/fused AVX2+FMA `V`, register-direct `V` calls, pure-return ABI/inliner, TCE
  sys.rs                      // `~` host traps: POSIX read/write, 2 MiB THP mmap/munmap, raw syscall, dlopen/dlsym/ccall
  asm.rs                      // Two-pass `.var` byte-assembler, `\macro`/`\word`, embedded `meta_vm`
tests/
  integration.rs              // 40 end-to-end tests (32 primitives, registers, `V` AVX2/f32/sum/max/MT parity, linalg & IEEE-754 helpers, REPL, FFI, Forth, JIT)
examples/
  std.var                     // Reusable extension hooks (`+`, `<`, `H`, `?`, `L`, `S`, `G`, `Z`)
  forth.var                   // Forth-style metaprogramming library (`if`/`else`/`lelse`/`then`, `begin`/`while`/`repeat`/`until`, etc.)
  linalg.var                  // Float, vector, matrix & IEEE-754 scalar stdlib (`vdot_val`, `smax_val`, `i64_to_f64`, `f64_to_f32`, `u64_to_f64_u01`, etc.)
  hello.var                   // Hello world via `~` write
  if_loop.var                 // Self-modifying `if` + inline mutable counter loop
  poly.var                    // Self-decrypting `\xor` payload using `v`
  closure.var                 // Viral closure replication + mutation
  ffi_strlen.var              // Raw C FFI calling libc `strlen`
  fib.var                     // 31-byte self-modifying Fibonacci (`O`, `F`, `P`)
  fib_forth.var               // Readable Forth-style Fibonacci using `forth.var`
course/
  01..08-*.md                 // 8-lesson step-by-step interactive course
  exercises/, solutions/      // Hands-on exercises and reference solutions
  verify.py                   // Automated lesson verifier
bench/
  run.py, fib.{var,c,rs,go}   // Fibonacci benchmark harness (Variant vs C, Rust, Go)
  shootout/                   // Shootout suite (`nsieve`, `binary_trees`, `fannkuch`: .var/.c/.rs/.go) + `run.py`
  linalg/                     // Cold/warm CLOCK_MONOTONIC suite (`matvec`, `512`/`1024`/`2048` DGEMM & SGEMM vs OpenBLAS/C/Rust/Go)
```

### CLI & Interactive REPL

- **CLI commands**:
  - `variant` / `variant repl [--jit] [--trace] [--load <file>]`
  - `variant run <file> [--jit] [--profile] [--dump-jit] [--raw] [--trace] [--stack] [--unchecked]`
  - `variant asm <in.var> [-o <out.vbin>] [--unchecked]` *(emits raw `<out.vbin>` + Proof-Carrying Bytecode sidecar `<out.vpcc>`)*
  - `variant check <file.var|file.vbin> [--raw]` *(verifies all 8 static safety domains and prints resource bounds)*
  - `variant -e <code> [--jit] [--profile] [--trace] [--stack] [--unchecked]`
- **REPL commands**: `/stack` (`/s`), `/f64` (`/f`), `/f32`, `/show [name]`, `/vec <addr|name|rN> <len> [f32]`, `/mat <addr|name|rN> <rows> <cols> [f32]`, `/ivt`, `/dict`, `/jit`, `/trace`, `/clear`, `/reset`, `/load <file>`, `/asm <code>`, `/mem <addr> [len]`, `/help` (`/h`), `/quit` (`/q`, `/exit`).

### Interpreter Performance, Memory Arenas & Coherency Rules

- **Dispatch loop**:
  ```rust
  loop {
      let op = unsafe { *ip };
      ip = unsafe { ip.add(1) };
      let entry = ctx.ivt[op as usize];
      if entry < 32 {
          match entry { ... }
      } else {
          // push ip to rstack; ip = entry as *mut u8
      }
  }
  ```
- **Memory arenas**: `Vm::new()` allocates `mmap`-backed RW buffers: a **4 MiB** code arena (`code_base`), a **1 MiB** scratch heap arena (`heap_base`, `heap_size`), and **8192-word** (+ 16-word guard) data and return stacks. Because the code arena is writable, self-modification (`m`, `v`, `!`, `]`) works natively without memory-protection faults.
- **Register-cached interpreter**: Under the domain-separated non-aliasing model, `run_fast` keeps `sp`, `rp`, and `regs[0..16]` in local CPU registers/L1 across the entire dispatch loop (with in-place binary ops avoiding push/pop round-trips), syncing back to `VmCtx` only on `%`, `~`, or halt.
- **Auto-vectorization of `v`**: Implemented in `variant-core::viral` with explicit non-overlapping, forward, backward, and in-place loops so LLVM vectorizes XOR-copy with SIMD instructions.
- **Debug trace mode (`--trace`)**: Separate cold dispatch path (zero branching cost when tracing is off) dumping `IP`, opcode byte, IVT target, and top of stacks.

### x86-64 Optimizing JIT (`src/jit.rs`)

Activated with `--jit` (or `/jit` in REPL), executing compiled native code from an `mmap` RWX buffer while preserving exact Variant self-modifying and IVT-hooking semantics:

- **Fixed register allocation**: `R12 = &mut VmCtx`, `R13 = sp`, `R14 = rp`, `R15 = ctx.heap_base`, `RBX = &mut JitRuntime`, `RBP = TOS` (top-of-stack cache, carried live across intra-block loop back-edges), and **`R8..R11` globally pinned to VM registers `r0..r3`** across all blocks and subroutine calls (`r4..r15` reside in non-aliasing `[R12 + 2112..2239]`).
- **Domain-separated zero-guard data stores & explicit SMC/IVT invalidation**:
  - Pure data stores (`!`, `]`) emit raw 1-instruction x86-64 stores with **zero runtime guards** (`store_data_no_smc_guard` proven in Lean 4).
  - Explicit mutation primitives (`m`, `q`, `v`, `k`) handle SMC/IVT coherency: `k` invalidates IVT immediately, and `m`/`q`/`v` check the executable-page bitmap via `jit_helper_check_store`/`jit_helper_viral` (spilling/reloading `R8..R11` around rare C helper calls).
- **Subroutine call/return, pure-return ABI & general inlining**:
  - Static `analyze_pure_return` detects pure-return subroutines (no `t`/`f`/`%`/`~`/`k`/`q` or external exits) and compiles them into `fast_blocks` using **1-instruction native `call`/`ret`** with zero guest `r14` return-stack writes and a **`TOS`-in-`RBP` ABI** (`tos_in_rbp_in` when `min_in >= 1`, `tos_in_rbp_out` when `net_delta >= 1` or `min_in >= 1 && net_delta == 0`).
  - Small non-recursive pure-return subroutines (`<= 112` bytecode bytes, up to depth 2) are **inlined directly** into their callers, collapsing multi-word programs into monolithic native loops.
  - Recursive pure-return words (e.g., `make_tree`, `check_tree`) keep 1-instruction native `call`/`ret` + `RBP` arg/return passing; binary-tree arena builders and associative tree folds compile with **right-spine tail-call elimination**, **2-level (`depth == 2` 6-node / 3-node left-subtree) inline bypass**, macro-fused `test/jg` guards, and zero `r13` stack traffic.
  - General non-pure subroutines use hardware RSB `call`/`ret 8` with out-of-line `ColdStub::RetEmpty`/`RetSlow`; `flush_all()` uses `O(dirty)` sparse bitmap/cache clearing instead of full-arena `memset`.
- **Intra-block structured control flow & general peepholes**:
  - Forward jump patching (`fwd_patches`) keeps `if`/`else`/`then` and `while`/`repeat` inside a single basic block without external `PatchJmp` splits, and standalone `until` uses direct boolean branches with cold dynamic fallback.
  - Single-instruction register ops (`# k w i`, `r i w j`, `r i # k +/- w i`, `r i d # k + w i` bump allocator, `r i d # k - hp # off + + !` indexed byte store, `r i +/-`, `r i @/[` / `!/]`, `r i r j + @` SIB loads, `r i @ r j @ r i ! r j !` 4-insn byte swaps, `r i # mask & # k lt if`, `r i r j lt/gt if/while`, `r i lt not until`, `dup r i lt not until`).
  - Immediate ALU/shift folding (`# a # b -`, `# k -`, `# k ^`, `# k &`, `# k >`, `# 0 -` negate, `dup ^` zero, `forth.var` fused branches without dead `rel_addr` stores).
  - Inline heap-offset & `v` fusions when `heap_has_code == 0`: `hp # off + d w i + w j`, `hp # off + @` (plus `dup # 0 gt while` loop-test fusion), `hp # off + r i + @/!`, `dup hp # off + r i + !`, static heap-to-heap `v` (`<= 16` bytes), and byte-granularity left-shift heap `v` (avoiding 8B/1B store-to-load forwarding stalls).
  - Specialized hot-loop compilers: scratch-first guarded 4× chunked countdown compiler (1 branch per 4 iterations, zero `R8..R11` spills on `fib`), 16-byte-aligned 4-way parallel SIB 8× unrolled guard-free register strided byte-fill loop (`nsieve`), and 16-byte-aligned guarded do-while byte-slice reversal loop (`fannkuch`).
  - Inline `std.var` `L {{imm64}}` 64-bit literal specialization (`movabs rbp, imm64`, `L {{imm64}} w i`, and `L {{imm64}} r i [# off +] ]` direct store fusions), register-direct `PRIM_VEC` helper dispatch (zero `[r13]` guest-stack writes), inline 4×-unrolled AVX2+FMA codegen for `V # 0..5` (`len < 65,536`) with chained `vadd + vrelu` single-pass fusion, and automatic parallel `ParallelPool` dispatch for `len >= 65,536` (`~200 GB/s`).
  - 4-level L1d/L2/L3/THP cache-blocked GEMM (`V # 6`/`22`, `V # 9`/`25`) with 2 MiB Transparent Huge Page arenas (`MADV_HUGEPAGE`), single-write `C` accumulation (`c_col` in L1d / `c_buf` in L2), shared once-packed `A` across outer `N`-strips, hand-scheduled `core::arch::asm!` `6×8` (`f64`) and `6×16` (`f32`) AVX2+FMA3 micro-kernels (`ymm0..ymm15` explicitly pinned, `disp8` VEX offsets, cross-step pipelining, cold edge-tile fallbacks), 16-core lock-free 16-row dynamic-chunk L3 GEMV (`~60 GFLOP/s` on `1024×1024`), and 1-barrier 2D `(tile_m, tile_n)` atomic work-stealing (reaching **>810 GFLOP/s `f32`** and **~386–397 GFLOP/s `f64`**).
  - Built-in profiler & disassembler (`--profile`, `--dump-jit`): 20 kHz sampling profiler + per-block execution counters + JIT exit telemetry, with optional `objdump` disassembly of the hottest compiled blocks.

### Verification & Formal Proofs

1. **Proof-Carrying Bytecode (`.vpcc`) Static Verification (`src/pcc.rs`, [designs/pcc-verification.md](file:///home/ubuntu/dev/variant/designs/pcc-verification.md))**:
   - Mandatory gate on `variant asm`, `variant run`, `variant check`, and `variant -e` (with `--unchecked` escape hatch), adding **0.0% runtime overhead** and **0 extra bytecode instructions**.
   - **Assemble-Time Z3 `QF_BV` Prover**: Combines refinement abstract interpretation, linear `mmap` region capabilities (`Live -> Freed`), domain-separated non-aliasing enforcement, structured SMC tracking, and incremental SMT-LIB2 `QF_BV` queries to `z3` across all 8 safety domains (stack-height balance, value-representation/tag safety, control-flow well-formedness & initialized registers/locals, local memory-layout validity, array/matrix slice bounds, arithmetic/overflow safety, alias/lifetime/UAF safety, and termination/time/heap bounds).
   - **Load-Time $O(N)$ Certificate Verifier (`verify_vpcc`)**: Checks the 128-bit bytecode digest and linearly verifies every block, instruction boundary, stack/register transition, linear region proof, and loop witness in microseconds using the Lean-verified `variant-core::pcc` kernel.
2. **Formal Verification (`variant-core` → `hax` → Lean 4)**:
   - Core semantics and `.vpcc` checker predicates in `variant-core/src/` are extracted to Lean 4 via `cargo hax into lean` and checked by `lake build` in `variant-core/proofs/lean/`.
   - **57 `sorry`-free Lean 4 theorems** (`ProofObligations.lean`) prove `.vpcc` stack-step balance (`pcc_stack_step_sound`), value-tag representation separation (`pcc_val_tag_separation_sound`), instruction-boundary jump validity (`pcc_jump_target_valid_sound`), register initialization & CFG join soundness (`pcc_reg_init_read_after_write_and_merge_sound`), non-wrapping live `Data`-region bounds (`pcc_data_region_access_sound`), linear `munmap` UAF & double-free impossibility (`pcc_region_free_prevents_uaf_and_double_free_sound`), well-founded ranking decrease (`pcc_ranking_decrease_well_founded_sound`), ALU shift saturation/bounds, 64-bit wrapping `*` & total `/` Euclidean identity, 32-bit `|`/`=` truncation/zero-extension bounds, `fast_blocks` `TOS`-in-`RBP` ABI soundness, zero-guard data stores (`store_data_no_smc_guard`), `PRIM_VEC` mode/reduction/transpose/zero-C flags & GEMM dimension packing, `v` overlap copy direction and XOR involution, and JIT peephole/unroll rewrites.
3. **Unit & Integration Tests (`cargo test --workspace`)**:
   - `variant-core` unit tests (4 tests) and `tests/integration.rs` (40 end-to-end tests) verifying all 32 primitives (`|`/`=` page-exact `PROT_NONE` guard-page safety), non-aliasing registers (`r0..r15`), all `V` vector/matrix/reduction AVX2+FMA modes (including `vsum`/`vmax`/`ssum`/`smax`, inline `f32` JIT AVX2, `ZERO_C`/`TRANS_A`/`TRANS_B` across 1T/16T `f64`/`f32`, single-pass `vexp`/`sexp`/`vrsqrt`/`srsqrt`, JIT-fused `vadd + vrelu`, `n == 1` GEMV, and multi-threaded parity), full-range IEEE-754 scalar conversions (`f32 <-> f64`, `i64 <-> f64`, `u64_to_f64_u01`), unlimited `\proc`, `>127`B auto-upgraded branches (`if`/`lelse`/`while`/`until`), `\include_once`, REPL, metaprogramming, self-modifying `if`, IVT hooking, polymorphic `\xor` payloads, viral closures, raw C FFI, and interpreter-vs-JIT parity.
4. **Interactive Course Verification (`python3 course/verify.py --solutions`)**:
   - Verifies all 8 lessons end-to-end (with `.vpcc` verification enabled) across both interpreter and JIT modes.
