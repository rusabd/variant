# Lesson 8: Raw OS Traps (`~`), C FFI & the x86-64 JIT

Because Variant's pointers are **raw host virtual addresses**, talking to the Linux kernel or any C shared library takes just one primitive: **`~`** (`( args... id -- res )`).

## 1. Host Trap Table (`~`)

| ID | Name | Stack Effect |
|---:|---|---|
| `0` | `exit` | `( code 0 -- ! )` |
| `1` | `read` | `( fd buf len 1 -- n )` |
| `2` | `write` | `( fd buf len 2 -- n )` |
| `3` | `alloc` | `( size 3 -- ptr )` (zeroed `mmap` RW memory) |
| `4` | `free` | `( ptr size 4 -- res )` (`munmap`) |
| `5` | `syscall` | `( a0 a1 a2 a3 a4 a5 nr 5 -- res )` |
| `6` | `dlopen` | `( cstr_ptr 6 -- handle )` (`0` = current process / libc) |
| `7` | `dlsym` | `( handle cstr_ptr 7 -- fn_ptr )` |
| `8` | `ccall` | `( a0..aN nargs fn_ptr 8 -- res )` (`0 <= nargs <= 6`) |

## 2. Calling Any C Function (`dlopen` + `dlsym` + `ccall`)

Example: calling libc `strlen("Hello, C FFI!\0")` (see `examples/ffi_strlen.var`):

```text
# 0 # 6 ~                     // handle = dlopen(NULL)
S 7 "strlen\0" p              // push C string pointer (drop length from 'S')
# 7 ~                         // fn_ptr = dlsym(handle, "strlen")
S 14 "Hello, C FFI!\0" p      // push arg0 = str_ptr
x # 1 x                       // stack: ( arg0, nargs=1, fn_ptr )
# 8 ~                         // res = strlen(arg0) -> 13!
```

*(Note: `S` from `std.var` pushes `( ptr, len )`; `p` drops `len`, leaving the raw null-terminated `char*`.)*

## 3. Running with the Adaptive Operand-Live x86-64 JIT (`--jit`)

Variant includes a zero-dependency x86-64 JIT (`src/jit.rs`):

```bash
# Run any .var or .vbin with native x86-64 JIT
./target/release/variant run examples/fib.var --jit --stack

# Toggle JIT live inside the REPL
./target/release/variant repl --jit --load examples/fib.var
# variant> /jit
```

How the JIT stays fast *despite* self-modifying code:
- **Adaptive Operand-Live Promotion**: `#`/`j`/`?` immediates compile as direct x86-64 immediates until first mutated, then promote once to live memory loads with **zero further invalidations**.
- **Closed Self-Loop Register Promotion & 4× Unrolling**: Self-modifying loops (like `examples/fib.var`) keep stack slots and inline counters 100% in CPU registers — running `100,000 × fib(92)` in **~6.7 ms** (faster than optimized `go build`).

Try running the built-in benchmark suite:

```bash
./bench/run.py
```

---

## Exercise 8 (Final Challenge!)

Edit [exercises/08_ffi_labs.var](exercises/08_ffi_labs.var):

Use `~6` (`dlopen(NULL)`), `~7` (`dlsym("labs\0")`), and `~8` (`ccall`) to call libc's `long labs(long x)` with **`-42`** (`# 0 # 42 -`) and leave **`42`** on the stack!

Verify Lesson 8 — and then the entire course:

```bash
./course/verify.py 8
./course/verify.py
```
