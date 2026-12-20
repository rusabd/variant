/// Core Variant ALU operations and JIT-fused equivalents.
///
/// Every JIT peephole / fusion in `variant::jit` has its exact guest bytecode
/// formula and native JIT formula modeled here so Lean 4 can prove equivalence
/// directly over the hax-extracted definitions.

/// Variant `-` primitive: 64-bit wrapping subtraction (`a - b`).
#[inline(always)]
pub fn eval_sub(a: u64, b: u64) -> u64 {
    a.wrapping_sub(b)
}

/// Variant `^` primitive: 64-bit bitwise XOR.
#[inline(always)]
pub fn eval_xor(a: u64, b: u64) -> u64 {
    a ^ b
}

/// Variant `&` primitive: 64-bit bitwise AND.
#[inline(always)]
pub fn eval_and(a: u64, b: u64) -> u64 {
    a & b
}

/// Variant `*` (`PRIM_MUL = 28`) primitive: 64-bit wrapping multiplication (`a * b`).
#[inline(always)]
pub fn eval_mul(a: u64, b: u64) -> u64 {
    a.wrapping_mul(b)
}

/// Variant `/` (`PRIM_UDIVMOD = 29`) primitive: total 64-bit unsigned division and remainder
/// `( a b -- quot rem )`. Following RISC-V M-extension / Lean `BitVec` total division,
/// `b == 0` yields `(0, a)` so `quot * b + rem == a` holds unconditionally for all `64`-bit inputs.
#[inline(always)]
pub fn eval_udivmod(a: u64, b: u64) -> (u64, u64) {
    if b == 0 {
        (0, a)
    } else {
        (a / b, a % b)
    }
}

/// Variant `|` (`PRIM_LOAD32 = 30`) / `=` (`PRIM_STORE32 = 31`) 32-bit value truncation and
/// zero-extension model: storing a 64-bit value as 4 little-endian bytes and loading 4 bytes
/// with zero-extension (`mov ebp, [rax]`) yields the lower 32 bits (`val & 0xFFFF_FFFF`).
#[inline(always)]
pub fn eval_u32_zero_ext(val: u64) -> u64 {
    val & 0xFFFF_FFFF
}

/// Variant `>` primitive: unified arithmetic-right / logical-left shift.
///
/// - `n >= 0`: arithmetic right shift by `min(n, 63)`.
/// - `n < 0`: logical left shift by `-n`, returning `0` if `-n >= 64`.
#[inline(always)]
pub fn eval_shift(a: u64, n: i64) -> u64 {
    if n >= 0 {
        let amt: u32 = if n > 63 { 63 } else { n as u32 };
        ((a as i64) >> amt) as u64
    } else {
        let l = n.wrapping_neg() as u64;
        if l >= 64 {
            0
        } else {
            a << (l as u32)
        }
    }
}

/// Variant addition idiom `# 0 x - -`: computes `a - (0 - b)`.
/// JIT fuses this to `add a, b` (`a.wrapping_add(b)`).
#[inline(always)]
pub fn eval_add_from_sub(a: u64, b: u64) -> u64 {
    eval_sub(a, eval_sub(0, b))
}

/// Variant live-operand addition idiom `# <imm> x - -`: computes `a - (imm - b)`.
/// JIT fuses this to `a.wrapping_add(b).wrapping_sub(imm as u64)`.
#[inline(always)]
pub fn eval_add_from_sub_imm(a: u64, b: u64, imm: u8) -> u64 {
    eval_sub(a, eval_sub(imm as u64, b))
}

/// Variant left-shift idiom `# 0 x - >`: computes `eval_shift(a, (0 - n) as i64)`.
/// For `n < 64`, JIT fuses this to `shl a, n` (`a << n`).
#[inline(always)]
pub fn eval_shl_from_shift(a: u64, n: u8) -> u64 {
    let neg_n = eval_sub(0, n as u64) as i64;
    eval_shift(a, neg_n)
}

/// Variant sign-mask idiom `# 63 >`: arithmetic right shift by 63.
/// Yields `u64::MAX` (`-1`) if `(x as i64) < 0`, else `0`.
#[inline(always)]
pub fn eval_sign_mask(x: u64) -> u64 {
    eval_shift(x, 63)
}

/// Variant conditional back-edge (`until`) offset idiom:
/// `# 63 > # 255 ^ # <rel> &` (low byte written into `j <rel>` operand).
/// Returns `rel` when `(x as i64) >= 0`, else `0`.
#[inline(always)]
pub fn eval_until_offset(x: u64, rel: u8) -> u8 {
    let mask = eval_sign_mask(x);
    let flipped = eval_xor(mask, 255);
    (eval_and(flipped, rel as u64)) as u8
}

/// `forth.var` structured `if` offset idiom (given signed flag `x`, after `# 63 >`):
/// `# 63 > # 0 # 1 - ^ # <len> &` (low byte written into `j <len>` operand).
/// Returns `0` (enter body) when `(x as i64) < 0`, else `len` (skip body).
#[inline(always)]
pub fn eval_forth_if_offset(x: u64, len: u8) -> u8 {
    let mask = eval_sign_mask(x);
    let neg1 = eval_sub(0, 1);
    let inverted = eval_xor(mask, neg1);
    (eval_and(inverted, len as u64)) as u8
}

/// `forth.var` `lt if` fused idiom: `- # 63 > # 0 # 1 - ^ # <len> &`.
/// JIT fuses this to `sub a, b; jns skip` (skip iff `((a - b) as i64) >= 0`).
#[inline(always)]
pub fn eval_lt_if_offset(a: u64, b: u64, len: u8) -> u8 {
    eval_forth_if_offset(eval_sub(a, b), len)
}

/// `forth.var` `lt until` fused idiom: `- # 63 > # 255 ^ # <rel> &`.
/// JIT fuses this to `sub a, b; jns loop` (loop iff `((a - b) as i64) >= 0`).
#[inline(always)]
pub fn eval_lt_until_offset(a: u64, b: u64, rel: u8) -> u8 {
    eval_until_offset(eval_sub(a, b), rel)
}

/// `forth.var` `lt not until` fused idiom:
/// `- # 63 > # 0 # 1 - ^ # 255 ^ # <rel> &`.
/// JIT fuses this to `sub a, b; js loop` (loop iff `((a - b) as i64) < 0`).
#[inline(always)]
pub fn eval_lt_not_until_offset(a: u64, b: u64, rel: u8) -> u8 {
    let mask = eval_sign_mask(eval_sub(a, b));
    let neg1 = eval_sub(0, 1);
    let not_mask = eval_xor(mask, neg1);
    let flipped = eval_xor(not_mask, 255);
    (eval_and(flipped, rel as u64)) as u8
}

/// `forth.var` `# <imm> lt if` fused idiom: `a # <imm> - # 63 > # 0 # 1 - ^ # <len> &`.
/// JIT fuses this to `sub a, imm; jns skip` (skip iff `((a - imm) as i64) >= 0`).
#[inline(always)]
pub fn eval_lt_imm_if_offset(a: u64, imm: u8, len: u8) -> u8 {
    eval_forth_if_offset(eval_sub(a, imm as u64), len)
}

/// `forth.var` `# <imm> gt if` fused idiom (e.g. `dup # 0 gt if` in `make_tree`/`check_tree`):
/// `a # <imm> x - # 63 > # 0 # 1 - ^ # <len> &`.
/// JIT fuses this to `mov rax, imm; sub rax, a; jns skip` (skip iff `((imm - a) as i64) >= 0`).
#[inline(always)]
pub fn eval_gt_imm_if_offset(a: u64, imm: u8, len: u8) -> u8 {
    eval_forth_if_offset(eval_sub(imm as u64, a), len)
}

/// `forth.var` `# <imm> lt until` fused idiom (e.g. `# 1 lt until` in `binary_trees`):
/// `a # <imm> - # 63 > # 255 ^ # <rel> &`.
/// JIT fuses this to `sub a, imm; jns loop` (loop iff `((a - imm) as i64) >= 0`).
#[inline(always)]
pub fn eval_lt_imm_until_offset(a: u64, imm: u8, rel: u8) -> u8 {
    eval_until_offset(eval_sub(a, imm as u64), rel)
}

/// `forth.var` `# <imm> gt until` fused idiom (e.g. `# 14 gt until` in `binary_trees`, `# 8 gt until` in `fannkuch`):
/// `a # <imm> x - # 63 > # 255 ^ # <rel> &`.
/// JIT fuses this to `mov rax, imm; sub rax, a; jns loop` (loop iff `((imm - a) as i64) >= 0`).
#[inline(always)]
pub fn eval_gt_imm_until_offset(a: u64, imm: u8, rel: u8) -> u8 {
    eval_until_offset(eval_sub(imm as u64, a), rel)
}

/// Closed-loop JIT countdown Idiom A (guest bytecode semantics):
/// `[PushLiveCnt, PushConst(1), Sub, Dup, StoreLiveCnt, ExitIfNeg]`.
/// Returns `(stored_byte, should_exit, next_rsi_u64)`.
#[inline(always)]
pub fn eval_countdown_a_guest(cnt: u8) -> (u8, bool) {
    let dec = eval_sub(cnt as u64, 1);
    let stored = dec as u8;
    let should_exit = (dec as i64) < 0;
    (stored, should_exit)
}

/// Closed-loop JIT countdown Idiom A (native `sub rsi, 1; js .exit` semantics):
/// Returns `(stored_byte, should_exit)` and also verifies `rsi` fits in `0..=255`
/// on the non-exit path (justifying `movzx` elision).
#[inline(always)]
pub fn eval_countdown_a_jit(cnt: u8) -> (u8, bool, u64) {
    let rsi = (cnt as u64).wrapping_sub(1);
    let should_exit = (rsi as i64) < 0;
    (rsi as u8, should_exit, rsi)
}

/// Closed-loop JIT countdown Idiom B (guest bytecode semantics):
/// `[PushLiveCnt, PushConst(1), Sub, Dup, StoreLiveCnt, PushConst(1), Sub, LoopIfNonNeg]`.
/// Returns `(stored_byte, should_exit)`.
#[inline(always)]
pub fn eval_countdown_b_guest(cnt: u8) -> (u8, bool) {
    let dec1 = eval_sub(cnt as u64, 1);
    let stored = dec1 as u8;
    let dec2 = eval_sub(dec1, 1);
    let should_exit = (dec2 as i64) < 0;
    (stored, should_exit)
}

/// Closed-loop JIT countdown Idiom B (native `sub rsi, 1; jle .exit` semantics):
/// Returns `(stored_byte, should_exit, next_rsi_u64)`.
#[inline(always)]
pub fn eval_countdown_b_jit(cnt: u8) -> (u8, bool, u64) {
    let rsi = (cnt as u64).wrapping_sub(1);
    let should_exit = (rsi as i64) <= 0;
    (rsi as u8, should_exit, rsi)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_identities_exhaustive_samples() {
        let samples: &[u64] = &[0, 1, 2, 63, 64, 255, i64::MAX as u64, i64::MIN as u64, u64::MAX];
        for &a in samples {
            for &b in samples {
                assert_eq!(eval_add_from_sub(a, b), a.wrapping_add(b));
                assert_eq!(eval_add_from_sub_imm(a, b, 7), a.wrapping_add(b).wrapping_sub(7));
                assert_eq!(eval_mul(a, b), a.wrapping_mul(b));
                let (q, r) = eval_udivmod(a, b);
                assert_eq!(q.wrapping_mul(b).wrapping_add(r), a);
                if b != 0 {
                    assert!(r < b);
                } else {
                    assert_eq!((q, r), (0, a));
                }
                let is_neg = (a.wrapping_sub(b) as i64) < 0;
                assert_eq!(eval_lt_if_offset(a, b, 42), if is_neg { 0 } else { 42 });
                assert_eq!(eval_lt_until_offset(a, b, 239), if is_neg { 0 } else { 239 });
                assert_eq!(eval_lt_not_until_offset(a, b, 239), if is_neg { 239 } else { 0 });
            }
            for n in 0u8..64 {
                assert_eq!(eval_shl_from_shift(a, n), a << (n as u32));
            }
            assert_eq!(eval_u32_zero_ext(a), (a as u32) as u64);
            assert_eq!(eval_u32_zero_ext(eval_u32_zero_ext(a)), eval_u32_zero_ext(a));
        }
        for cnt in 0u8..=255 {
            let (gs, ge) = eval_countdown_a_guest(cnt);
            let (js, je, rsi) = eval_countdown_a_jit(cnt);
            assert_eq!((gs, ge), (js, je));
            if !je {
                assert_eq!(rsi, js as u64);
            }
            let (gs, ge) = eval_countdown_b_guest(cnt);
            let (js, je, rsi) = eval_countdown_b_jit(cnt);
            assert_eq!((gs, ge), (js, je));
            if !je {
                assert_eq!(rsi, js as u64);
            }
        }
    }
}
