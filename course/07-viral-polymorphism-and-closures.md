# Lesson 7: Viral Block Mutation (`v`), `\xor` Payloads & Closures

Variant's signature viral primitive is **`v`**:

```text
( src dst len key -- )   // overlap-safe: dst[i] = src[i] ^ (key as u8)
```

One 1-byte primitive covers three distinct operations at native SIMD speed:
1. **`key == 0`**: C-speed `memmove(dst, src, len)` (bulk copy / code replication).
2. **`src == dst, key != 0`**: In-place polymorphic XOR decrypt / encrypt.
3. **`src != dst, key != 0`**: Polymorphic replication — copy AND decrypt/encrypt in a single pass!

## 1. Compile-Time Encrypted Code with `\xor(key)(...)`

The `.var` assembler lets you emit XOR-encrypted bytecode directly into the binary:

```text
// Decrypt :payload in-place (key 0x5A) right before IP reaches it
$ # {payload - $ + 1} +  d  # {end - payload}  # 0x5A  v

:payload
\xor(0x5A) (
  # 42
)
:end

// Re-encrypt behind IP (same key restores original ciphertext!)
$ # {$ - 1 - payload} -  d  # {end - payload}  # 0x5A  v
```

Because `A ^ K ^ K == A`, running the exact same `v` after `:end` wipes the plaintext back to ciphertext in memory.

## 2. Viral Closures (Replicate + Mutate + Hook)

In Variant, **closures and partial application are just viral replication + mutation**:

1. Start with a 4-byte template routine `:tpl`: `# 0 + ;`.
2. Replicate `:tpl` into `heap_base` using `v` (if `:tpl` is XOR-encrypted with key `K`, passing `key = K` decrypts it *while* cloning!).
3. Mutate the clone's embedded literal byte at `heap_base + 1` with `!` to bind a captured constant `c`.
4. Hook `heap_base` into a 1-byte opcode via `H`!

> **Proof-Carrying Bytecode (`.vpcc`) Note**: Static `\xor` decrypt-run-reencrypt payloads in code memory are verified automatically by the Z3 `.vpcc` prover. Synthesizing and hooking executable closures inside `heap_base` (`Data` memory) crosses the code/data domain boundary, so wrap dynamic closure synthesis in `\unsafe_smc ( ... )` (zero runtime bytes).

```text
// Clone encrypted template directly into heap_base while decrypting with 0x33!
$ # {$ - 1 - tpl} -   // src = &tpl (ciphertext!)
% # 40 + [            // dst = heap_base
# {tpl_end - tpl}     // len = 4
# 0x33                // key = 0x33 (decrypts during copy!)
v                     // heap_base[0..4] is now live `# 0 + ;`!
```

---

## Exercise 7

Edit [exercises/07_poly_closure.var](exercises/07_poly_closure.var):

The starter file contains a `\xor(0x33)`-encrypted 4-byte template (`# 0 + ;`) at `:tpl`.
1. Use `v` with `key = 0x33` to copy & decrypt `:tpl` into `heap_base`.
2. Patch the literal byte at `heap_base + 1` to `25` using `!`.
3. Hook `heap_base` into opcode `'Q'` using `H`.
4. Execute `# 17 Q` to leave `42` on the stack!

Verify:

```bash
./course/verify.py 7
```
