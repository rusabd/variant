# Lesson 5: Extending the Language via IVT Hooking

Variant has **no `def`, `fn`, or symbol table**. Instead, the VM dispatches every byte `op` (`0..255`) through the **256-entry Opcode Vector Table (`IVT`)** at `ctx + 64`:

- `IVT[op] < 32` → execute built-in primitive ID.
- `IVT[op] >= 32` → push `IP` to Return Stack, jump to raw host address `IVT[op]`.

Defining a new operator means writing your routine's runtime address into `ctx + 64 + op * 8`.

## 1. Computing Routine Addresses with Delta-Offset (`$`)

Because Variant code can live anywhere in host RAM, use `$` (pushes current `IP`, i.e., byte immediately *after* `$`) to compute **position-independent** pointers — just like classic computer viruses (`call $+5; pop ebp`):

- **Routine BEFORE `$`**:
  ```text
  $ # {$ - 1 - my_fn} -     // pushes runtime address of :my_fn
  ```
- **Routine AFTER `$`**:
  ```text
  $ # {my_fn - $ + 1} +     // pushes runtime address of :my_fn
  ```

Why `$ - 1`? At runtime `$` pushes `P + 1` (byte after `$`), while inside `{...}` the assembler's `$` is `P + 2` (the immediate byte after `#`), so runtime `$` equals assembler `$ - 1`.

## 2. Hooking with `H` from `examples/std.var`

`examples/std.var` bootstraps `+`, `<`, and `H` (`( code_ptr op_byte -- )`, 11 bytes: `# 3 < # 64 + % + ] ;`):

```text
\include("../../examples/std.var")

j {->main}

:double
  d + ;

:main
  $ # {$ - 1 - double} -   // &double
  # 'D' H                  // hook 'D' -> &double
  # 21 D                   // calls :double -> 42!
;
```

Check your live hooks in the REPL with `/ivt`!

## 3. Advanced Viral Trick: Hooking & Chaining Core Opcodes

Because core primitives are just IDs `0..19` in the same IVT, you can **intercept any core opcode** — e.g., wrap `!` (`PRIM_STORE8`, ID `7`) — by relocating ID `7` into another slot (`'W'`) first:

```text
# 7 # 'W' H                         // 'W' now executes real Store8!
$ # {$ - 1 - store_wrapper} - # '!' H  // '!' now calls your wrapper, which chains to 'W'!
```

---

## Exercise 5

Edit [exercises/05_hook_triple.var](exercises/05_hook_triple.var):

1. Include `../../examples/std.var`.
2. Define a routine `:triple` that computes `3 * x` (`( x -- 3*x )`).
3. Hook `:triple` into the 1-byte opcode `'T'` using `H`.
4. Execute `# 14 T` to leave `42` on the stack.

Verify:

```bash
./course/verify.py 5
```
