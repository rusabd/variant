# Lesson 3: Self-Modifying `if` (Mutation *Is* Control Flow)

Variant has **zero conditional jump opcodes** and **zero comparison opcodes**.
Here are the only two control/mutation primitives you need to build `if`:

- `j <i8>` — **static relative jump**: reads signed byte `rel = M[IP++] as i8`, sets `IP += rel`. If `rel == 0`, it falls straight through!
- `m` — **IP-relative code mutation**: `( val off -- )` writes `M[IP + off] = val as u8` (where `IP` is the byte immediately *after* `m`).

## 1. Branchless Comparisons via `# 63 >`

Because `>` is an **arithmetic** right shift for positive counts:

```text
a b - # 63 >
```

- If `a < b` (signed): `a - b < 0` → `>> 63` produces **`-1` (`0xFFFF_FFFF_FFFF_FFFF`, all 1-bits)**.
- If `a >= b` (signed): `a - b >= 0` → `>> 63` produces **`0` (all 0-bits)**.

## 2. The 7-Byte Self-Modifying `if`

Suppose the top of stack holds a mask `C` (`0` = execute body, `-1` = skip body):

```text
# {end - body}   // push body length in bytes
&                // C & body_len  ->  0 (enter) or body_len (skip!)
# 1              // offset +1 from post-'m' IP points to j's immediate byte
m                // patch M[IP + 1] = 0 or body_len
j 0              // jumps 0 (falls through) or body_len (skips body!)
:body
  // ... conditional instructions ...
:end
```

Why is this **loop-safe**? Because `m` overwrites `j`'s immediate byte fresh on every pass — no cleanup needed.

Try tracing it with `--trace` to watch `j`'s immediate byte mutate live:

```bash
./target/release/variant -e '# 0 # 1 - # 3 & # 1 m j 0 # 99 ; # 42 ;' --trace
```

## 3. Example: Conditional Swap to Compute `max(a, b)`

Suppose the stack holds `( a, b )`.
If `a < b`, we want to drop `a` (keep `b`). If `a >= b`, we want to swap and drop `b` (keep `a`).

1. Compute `mask = (a - b) >> 63`:
   - `a < b` → `mask = -1` (skip `x`, leaving `( a, b )`, then `x p`? Even easier: leave `( b )` by doing `x` ONLY when `a >= b`, then always doing `x p`!)
   - Check both cases with `x` inside the `if`-body (1 byte!):
     - Start `( a, b )`:
     - If `a < b` (`mask == -1`): skip `x` → stack stays `( a, b )` → `x p` leaves **`b`**!
     - If `a >= b` (`mask == 0`): execute `x` → stack becomes `( b, a )` → `x p` leaves **`a`**!

*(Tip: to inspect `a` and `b` without losing them, you can `\include("../../examples/std.var")` and define `over`, OR store `a` and `b` briefly in `heap_base`!)*

---

## Exercise 3

Edit [exercises/03_branchless_max.var](exercises/03_branchless_max.var).

The file starts by pushing two inputs `a` and `b` onto the stack (the verifier tests **two** different `(a, b)` pairs — `(17, 42)` and `(99, 12)` — to make sure your branch actually works both ways!).
Use a **self-modifying `m` + `j 0` branch** (do **not** use `?`!) to leave `max(a, b)` on top of the stack.

Verify:

```bash
./course/verify.py 3
```
