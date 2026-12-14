# Learn Variant: A Short, Hands-On Course

Welcome to **Variant** — a minimal, viral-inspired, self-modifying language where **source bytes are bytecode**, **code mutation is control flow**, **extensibility happens by hooking a 256-entry Opcode Vector Table (IVT)**, and **every pointer is a raw 64-bit host address**.

Each lesson takes ~5–10 minutes and ends with a small exercise you can verify automatically in both the **interpreter** and the **x86-64 JIT**.

---

## Setup

Build the release binary once from the repository root:

```bash
cargo build --release
```

Keep a REPL open in a second terminal as a scratchpad:

```bash
./target/release/variant repl
# Tip: /help, /stack, /ivt, /mem heap 64, /asm <code>, /jit, /trace
```

---

## Lessons

| # | Lesson | Core Concepts | Exercise |
|---:|---|---|---|
| 1 | [Stack & Core Primitives](01-stack-and-core.md) | `#`, `-`, `^`, `&`, `>`, `d`, `x`, `p`, `;` | `exercises/01_add_shift.var` |
| 2 | [Raw Memory & `VmCtx`](02-raw-memory-and-ctx.md) | `%`, `@`, `!`, `[`, `]`, `heap_base` | `exercises/02_memory.var` |
| 3 | [Self-Modifying `if`](03-self-modifying-if.md) | `# 63 >`, `m`, `j`, branchless masks | `exercises/03_branchless_max.var` |
| 4 | [Inline State & Loops](04-inline-state-and-loops.md) | `# :cnt 0`, backwards `m`, mutated `j` | `exercises/04_pow2_loop.var` |
| 5 | [IVT Hooking & Extensions](05-ivt-hooking.md) | `$`, `IVT`, `std.var`, core-op chaining | `exercises/05_hook_triple.var` |
| 6 | [Return-Address Macros](06-rop-macros.md) | `% [ [` (`*rp`), inline operands (`?`, `L`, `S`) | `exercises/06_inline_add_imm.var` |
| 7 | [Polymorphism & Viral Closures](07-viral-polymorphism-and-closures.md) | `v` copy-XOR, `\xor`, template cloning | `exercises/07_poly_closure.var` |
| 8 | [Raw C FFI & the x86-64 JIT](08-raw-c-ffi-and-jit.md) | `~` traps, `dlopen`/`dlsym`/`ccall`, `--jit` | `exercises/08_ffi_labs.var` |

---

## Verifying Your Work

Run the verifier from the repository root:

```bash
# Check a single lesson (runs both Interpreter and x86-64 JIT!)
./course/verify.py 1

# Check all 8 lessons
./course/verify.py

# Stuck? Inspect reference solutions in course/solutions/ or test them:
./course/verify.py --solutions
```

---

## Core ISA Quick Reference (20 Primitives)

```text
.  NOP     #  lit8       -  a-b       ^  a^b       &  a&b       >  shift (signed)
@  load8   !  store8     [  load64    ]  store64   $  push IP   %  push &VmCtx
m  patch   v  copy-xor   j  jmp rel8  ;  ret/halt  d  dup       x  swap
p  drop    ~  syscall/FFI
```
