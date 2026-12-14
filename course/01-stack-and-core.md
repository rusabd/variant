# Lesson 1: Stack & Core Primitives

Variant is a **stack machine** with 64-bit cells (`i64`/`u64`) and **1-byte opcodes**. There is no runtime parser: the `.var` assembler emits raw bytes 1:1.

## 1. Pushing Bytes & Subtraction

- `# <u8>` pushes an unsigned byte (`0..255`).
- `-` pops `b`, then `a`, and pushes `a - b` (wrapping 64-bit).
- `;` returns from a call — or **halts** the VM when the return stack is empty.

Try in the REPL (`./target/release/variant repl`):

```text
variant> # 10 # 3 -
[1] 7 (0x7)
variant> /clear
```

Notice there is **no `+` opcode** in the core! You derive addition from subtraction:

$$a + b = a - (0 - b)$$

```text
# 10 # 3     // stack: ( 10, 3 )
# 0 x -      // stack: ( 10, -3 )   ('x' swaps top two)
-            // stack: ( 13 )
```

## 2. Bitwise Ops & Signed Shift (`>`)

- `^` (XOR), `&` (AND).
- `>` pops shift count `n` (as signed `i64`) and value `a`:
  - `n >= 0` → **arithmetic right shift** `a >> min(n, 63)` (preserves sign bit!).
  - `n < 0` → **logical left shift** `a << (-n)`.

So shifting `21` left by `3` (`21 << 3 = 168`) uses `n = 0 - 3 = -3`:

```text
# 21 # 0 # 3 - >    // 21 << 3 = 168
```

## 3. Stack Manipulation

Only three stack primitives exist in core:
- `d` — `dup`: `( a -- a a )`
- `x` — `swap`: `( a b -- b a )`
- `p` — `drop`: `( a -- )`

## 4. Golfing & Comments

Whitespace is optional between opcodes, and `//` starts a line comment:

```text
#10#3#0x--   // identical to `# 10 # 3 # 0 x - -` -> 13
```

---

## Exercise 1

Edit [exercises/01_add_shift.var](exercises/01_add_shift.var) using **only core primitives** (no `\include`):

Compute:

$$((12 + 30) \ll 2) \oplus \text{0xFF} = 87$$

Leave `87` as the sole item on the stack, then verify:

```bash
./course/verify.py 1
```
