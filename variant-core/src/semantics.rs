/// Pure functional control-flow and JIT loop-unrolling semantics.

use crate::alu::{eval_add_from_sub, eval_and, eval_shift, eval_sub, eval_xor};

/// Compute target IP for Variant's relative jump `j <rel: i8>`:
/// `next_ip` is the address immediately after the 2-byte `j <rel>` instruction.
#[inline(always)]
pub fn eval_jump_target(next_ip: u64, rel: i8) -> u64 {
    next_ip.wrapping_add(rel as i64 as u64)
}

/// Single Fibonacci step matching Variant's stack sequence `x O +`
/// (`swap; over; add` using `# 0 x - -`):
/// `(a, b) -> (b, a + b)`.
#[inline(always)]
pub fn fib_step(a: u64, b: u64) -> (u64, u64) {
    let next = eval_add_from_sub(a, b);
    (b, next)
}

/// 2x unrolled register-renamed Fibonacci step (no intermediate register swap):
/// `a' = a + b; b' = b + a'`.
#[inline(always)]
pub fn fib_step_2x(a: u64, b: u64) -> (u64, u64) {
    let a1 = a.wrapping_add(b);
    let b1 = b.wrapping_add(a1);
    (a1, b1)
}

/// 4x unrolled register-renamed Fibonacci step matching `variant::jit`'s 4x closed-loop
/// register promotion (4 `add` instructions, zero `mov`/`xchg` instructions):
/// `a1 = a + b; b1 = b + a1; a2 = a1 + b1; b2 = b1 + a2`.
#[inline(always)]
pub fn fib_step_4x(a: u64, b: u64) -> (u64, u64) {
    let a1 = a.wrapping_add(b);
    let b1 = b.wrapping_add(a1);
    let a2 = a1.wrapping_add(b1);
    let b2 = b1.wrapping_add(a2);
    (a2, b2)
}

/// Core stack-ALU opcodes modeled for pure reference stepping.
#[cfg_attr(not(hax), derive(Debug))]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum StackOp {
    Lit(u8),
    Sub,
    Xor,
    And,
    Shift,
    Dup,
    Swap,
    Drop,
}

/// Pure 2-slot top-of-stack transition for binary ALU ops `(nos, tos) -> new_tos`.
#[inline(always)]
pub fn eval_binary_op(op: StackOp, nos: u64, tos: u64) -> u64 {
    match op {
        StackOp::Sub => eval_sub(nos, tos),
        StackOp::Xor => eval_xor(nos, tos),
        StackOp::And => eval_and(nos, tos),
        StackOp::Shift => eval_shift(nos, tos as i64),
        _ => tos,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fib_unroll_equivalence() {
        let (a0, b0) = (0u64, 1u64);
        let (a1, b1) = fib_step(a0, b0);
        let (a2, b2) = fib_step(a1, b1);
        let (a3, b3) = fib_step(a2, b2);
        let (a4, b4) = fib_step(a3, b3);
        assert_eq!(fib_step_2x(a0, b0), (a2, b2));
        assert_eq!(fib_step_4x(a0, b0), (a4, b4));
    }
}
