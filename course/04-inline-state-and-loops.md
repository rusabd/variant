# Lesson 4: Inline Mutable State & Self-Modifying Loops

In Variant, you don't even need RAM variables for loop counters — **a literal byte inside your own instruction stream *is* your variable**.

## 1. Mutating an Earlier Literal Byte

Look at `# :cnt 10`:
- Byte `0` is `#` (`0x23`).
- Byte `1` (labeled `:cnt`) is `10` (`0x0A`).

When execution reaches `# :cnt 10`, it pushes whatever byte is currently stored at `:cnt`.
To decrement `:cnt` in place using `m`:

```text
:loop
  # :cnt 10                    // push current byte at :cnt
  # 1 -                        // n - 1
  d                            // keep a copy on stack
  # 0 # {$ + 3 - cnt} -        // negative offset from post-'m' IP back to :cnt
  m                            // overwrite M[cnt] = n - 1 !
```

Why `{$ + 3 - cnt}`?
- Inside `{...}`, the assembler's `$` is the byte offset of that `{...}` immediate byte.
- Next byte (`$+1`) is `-`, next (`$+2`) is `m`, and post-`m` `IP` is **`$ + 3`**.
- Computing `0 - (($ + 3) - cnt)` produces the exact negative signed 64-bit offset `cnt - post_m_ip`!

## 2. Self-Modifying Loop Back-Edge

Suppose top of stack has `done_mask` (`0` = keep looping, `-1` = exit loop):

```text
# 255 ^                                  // 0 -> 0xFF, -1 -> 0xFFFF...FF00
# {(loop - (jmp_off + 1)) & 255} &       // 0 -> rel8 back to :loop, -1 -> 0!
# {jmp_off - ($ + 2)} m                  // patch :jmp_off in-place!
j :jmp_off 0                             // loops back or falls through!
```

Check the bitmath:
- `done_mask == 0`: `(0 ^ 255) & rel8 = rel8` → `j` jumps back to `:loop`.
- `done_mask == -1`: `(-1 ^ 255) & rel8 = 0xFF...FF00 & rel8 = 0` → `j 0` falls right out of the loop!

Notice how `examples/if_loop.var` uses this exact pattern to sum `1..=10` in ~35 bytes.

---

## Exercise 4

Edit [exercises/04_pow2_loop.var](exercises/04_pow2_loop.var):

Using an **inline self-modifying counter** (`# :cnt 10`) and a **self-modifying loop jump** (`m` + `j :jmp_off 0`), start with `# 1` on the stack and double it (`d +`) 10 times to compute:

$$2^{10} = 1024$$

Leave `1024` as the sole item on the stack.

Verify:

```bash
./course/verify.py 4
```
