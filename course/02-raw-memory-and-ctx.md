# Lesson 2: Raw Memory & `VmCtx` (`%`)

Variant has **no memory sandbox**: every address is a **raw 64-bit host virtual address**, just like a C pointer (`uint8_t*` / `uint64_t*`).

## 1. Load & Store Primitives

| Op | Stack Effect | C Equivalent |
|---|---|---|
| `@` | `( addr -- u8 )` | `*(uint8_t*)addr` |
| `!` | `( val addr -- )` | `*(uint8_t*)addr = (uint8_t)val` |
| `[` | `( addr -- u64 )` | `*(uint64_t*)addr` (unaligned OK) |
| `]` | `( val addr -- )` | `*(uint64_t*)addr = val` (unaligned OK) |

Notice the argument order for stores: **value first, destination address on top**.

## 2. Finding Memory via `%` (`VmCtx`)

Since null addresses (`0x0000`) are unmapped on Linux, the `%` primitive pushes `&VmCtx` — the VM's own `#[repr(C)]` control struct:

| Offset | Field | Meaning |
|---:|---|---|
| `0` | `rp` | Pointer to top of Return Stack |
| `8` | `sp` | Pointer to top of Data Stack |
| `16` | `rstack_base` | Base of Return Stack |
| `24` | `dstack_base` | Base of Data Stack |
| `32` | `code_base` | Base of loaded program |
| `40` | `heap_base` | Base of 1 MiB zeroed RW scratch arena |
| `48` | `heap_size` | Size of scratch arena in bytes |
| `64..2111` | `ivt[256]` | 256-entry Opcode Vector Table |

To load `heap_base` using only core ops (remember `ctx + 40 = ctx - (0 - 40)`):

```text
% # 0 # 40 - - [    // pushes ctx.heap_base
```

## 3. Writing & Inspecting Raw Bytes in the REPL

```text
variant> # 0x41 % # 0 # 40 - - [ !     // write 'A' to heap[0]
variant> # 0x42 % # 0 # 40 - - [ # 0 # 1 - - !  // write 'B' to heap[1]
variant> /mem heap 16
```

You can also emit 8-byte little-endian constants in `.var` with `{{expr}}`, or build a 64-bit integer with shifts — in Lesson 5 we'll hook `L` to load inline `u64` literals in 1 byte. For now, note that `std.var` is not yet included, OR you can build multi-byte values via `>` (left shift) and `^`.

Wait: for Exercise 2, you **may** use `examples/std.var` (which gives you `+`, `<`, `L`) — or raw core ops! Let's try with core ops or `std.var`:

```text
\include("../../examples/std.var")
L {{0x0102030405060708}}    // pushes 64-bit literal!
% # 40 + [                  // pushes heap_base
```

---

## Exercise 2

Edit [exercises/02_memory.var](exercises/02_memory.var):

1. Store the 64-bit little-endian value `0x0102030405060708` at `heap_base`.
2. Overwrite **only byte 1** (`heap_base + 1`) with `0xFF` using `!`.
3. Read the 64-bit word back from `heap_base` using `[`.

Because x86-64 is little-endian, byte 0 is `0x08` and byte 1 is `0x07`, so the final word on the stack must be `0x010203040506FF08`.

Verify:

```bash
./course/verify.py 2
```
