# Lesson 6: Return-Address Patching Macros (`RP`)

Built-ins like `# <u8>` and `j <i8>` read **inline operand bytes** straight from the instruction stream right after the opcode.
In Variant, **user extensions can do the exact same thing** by inspecting and mutating the caller's return address on the Return Stack!

## 1. Reading & Patching `*ctx.rp` in 3 Bytes

Remember `VmCtx` puts `rp` at **offset `0`**, pointing directly at the top occupied return address:

- `% [` → pushes `rp` (2 bytes!).
- `% [ [` → pushes `*rp` = the caller's `ret_ip` (3 bytes!) — pointing **directly at the byte right after your opcode**!
- `<new_ip> % [ ]` → overwrites `*rp` so when `;` runs, execution resumes at `<new_ip>`!

## 2. Dissecting `std.var`'s `?` (`if`) Macro (16 Bytes)

Caller syntax: `<mask> ? <len> <body of len bytes>`

```text
:std_if
  % [ [ @       // ( mask, len )         read inline <len> at *rp
  &             // ( mask & len )        0 (take) or len (skip)
  # 1 +         // ( 1 + (mask & len) )  skip <len> byte + optional body
  % [ [ +       // ( ret_ip + 1 + skip )
  % [ ]         // overwrite *rp
  ;             // jump straight to patched return address!
```

And `std.var`'s `L` (`Lit64`, 14 bytes: `L {{0xDEADBEEF}}`):

```text
:std_lit64
  % [ [         // ( ret_ip )
  d [           // ( ret_ip, u64_val )
  x # 8 +       // ( u64_val, ret_ip + 8 )
  % [ ]         // advance *rp past the 8 inline bytes
  ;
```

This is the exact same ROP / return-address-patching technique used in shellcode and Forth `LIT` — turning 1-byte hooks into full syntax extensions.

---

## Exercise 6

Edit [exercises/06_inline_add_imm.var](exercises/06_inline_add_imm.var):

Build a 1-byte macro `'K'` invoked as:

```text
# 30 K 12    // adds the inline byte 12 to TOS (30) -> 42!
```

Your `:add_imm` routine must:
1. Read the inline byte at `*rp` (`% [ [ @`).
2. Advance `*rp` by `1` (`% [ [ # 1 + % [ ]`) so `;` skips past the operand byte.
3. Add that byte to the value on the data stack (`+`) and return (`;`).

Hook `:add_imm` into `'K'` and run `# 30 K 12` → `42`.

Verify:

```bash
./course/verify.py 6
```
