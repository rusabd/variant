/// Pure, verifiable store-guard and address-disjointness logic used by `variant::jit`.

/// Byte size of `VmCtx` header + IVT (`rp`..`ivt[256]`).
/// Header (`rp`, `sp`, bases, heap_size, reserved) is bytes `0..64`; `ivt[256]` is bytes `64..2112`.
/// Non-aliasing VM registers `regs[16]` sit at bytes `2112..2240`.
pub const VMCTX_SIZE: u64 = 2112;
pub const VMCTX_HEADER_SIZE: u64 = 24;
pub const VMCTX_IVT_OFFSET: u64 = 64;
pub const VMCTX_IVT_SIZE: u64 = 2048;
pub const VMCTX_REGS_OFFSET: u64 = 2112;
pub const VMCTX_REGS_SIZE: u64 = 128;
pub const VMCTX_TOTAL_SIZE: u64 = 2240;

/// Domain-separated store classification for Variant's non-aliasing memory model:
/// - `Data`: pure data stores (`!`, `=`, `]`) that never alias executable code, `VmCtx`, or VM stacks.
/// - `Poke`: explicit arbitrary-address code/meta byte mutation (`q`).
/// - `Mutate`: IP-relative inline SMC byte mutation (`m`).
/// - `Viral`: bulk viral copy/XOR (`v`).
/// - `Hook`: dedicated IVT slot update (`k`).
#[cfg_attr(not(hax), derive(Debug))]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum StoreKind {
    Data,
    Poke,
    Mutate,
    Viral,
    Hook,
}

/// Under the domain-separated memory model, only explicit viral/meta mutation ops
/// require SMC / IVT coherency checks. Pure data stores (`!`, `=`, `]`) emit zero guards.
#[inline(always)]
pub fn store_requires_smc_guard(kind: StoreKind) -> bool {
    match kind {
        StoreKind::Data => false,
        StoreKind::Poke | StoreKind::Mutate | StoreKind::Viral | StoreKind::Hook => true,
    }
}

/// Mask an immediate byte into a valid VM register index in `0..16`.
#[inline(always)]
pub fn reg_index(imm: u8) -> u8 {
    imm & 0x0F
}

/// Returns `true` iff VM register `idx` is globally pinned in an x86-64 hardware GPR (`R8..R11`).
#[inline(always)]
pub fn is_hw_pinned_reg(idx: u8) -> bool {
    (idx & 0x0F) < 4
}

/// Byte offset of `ctx.regs[idx & 15]` from `VmCtx` base (`R12`).
#[inline(always)]
pub fn reg_ctx_offset(idx: u8) -> u64 {
    VMCTX_REGS_OFFSET + ((idx & 0x0F) as u64) * 8
}

/// Mask for 20-bit packed GEMM dimensions (`M | (N << 20) | (K << 40)`).
pub const GEMM_DIM_MASK: u64 = 0x000F_FFFF;
pub const GEMM_SQUARE_LIMIT: u64 = 1 << 20;

/// Decode packed GEMM dimensions for `PRIM_VEC` (`VEC_F64_GEMM` / `VEC_F32_GEMM`):
/// - If `packed < 2^20`, returns square `(packed, packed, packed)`.
/// - Otherwise unpacks 20-bit `(M, N, K)` from bits `[0..20)`, `[20..40)`, `[40..60)`.
#[inline(always)]
pub fn decode_gemm_dims(packed: u64) -> (u64, u64, u64) {
    if packed < GEMM_SQUARE_LIMIT {
        (packed, packed, packed)
    } else {
        let m = packed & GEMM_DIM_MASK;
        let n = (packed >> 20) & GEMM_DIM_MASK;
        let k = (packed >> 40) & GEMM_DIM_MASK;
        (m, n, k)
    }
}

/// Bitmask clearing the 3 legal GEMM modifier flags (`VEC_FLAG_ZERO_C = 0x20`,
/// `VEC_FLAG_TRANS_A = 0x40`, `VEC_FLAG_TRANS_B = 0x80`) while preserving both the
/// 5-bit mode (`0x1F`) and upper bits (`8..64`).
pub const VEC_CLEAR_GEMM_FLAGS: u64 = 0xFFFF_FFFF_FFFF_FF1F;

/// Element byte width for `PRIM_VEC` operation `op` (including GEMM `ZERO_C` / `TRANS_A` / `TRANS_B` flags):
/// `8` for `f64` modes (`0..=5`, `10..=11`, `18..=19`, or `6 | flags` where `flags ⊆ {0x20, 0x40, 0x80}`),
/// `4` for `f32` modes (`7..=8`, `12..=17`, `20..=21`, or `9 | flags` where `flags ⊆ {0x20, 0x40, 0x80}`),
/// `0` for unknown modes or invalid flag combinations.
#[inline(always)]
pub fn vec_elem_bytes(op: u64) -> u64 {
    let base = op & VEC_CLEAR_GEMM_FLAGS;
    if op <= 5 || op == 10 || op == 11 || op == 18 || op == 19 || base == 6 {
        8
    } else if op == 7 || op == 8 || (op >= 12 && op <= 17) || op == 20 || op == 21 || base == 9 {
        4
    } else {
        0
    }
}

/// Returns `true` iff `op` is a defined `PRIM_VEC` mode (`0..=21`, with optional `0x20|0x40|0x80` on GEMM `6`/`9`).
#[inline(always)]
pub fn vec_is_valid_op(op: u64) -> bool {
    let base = op & VEC_CLEAR_GEMM_FLAGS;
    op <= 5
        || op == 10
        || op == 11
        || op == 18
        || op == 19
        || base == 6
        || op == 7
        || op == 8
        || (op >= 12 && op <= 17)
        || op == 20
        || op == 21
        || base == 9
}

/// Unified single-range unsigned wraparound check for an unaligned store of `width` bytes
/// at `addr` against a protected region `[base, base + size)`.
///
/// Returns `true` iff `[addr, addr + width)` could overlap `[base, base + size)`
/// (assuming `width >= 1`, `size + width - 1 < 2^64`, and no 64-bit address-space wraparound
/// of either interval).
#[inline(always)]
pub fn store_may_overlap_region(addr: u64, width: u64, base: u64, size: u64) -> bool {
    let w_minus_1 = width.wrapping_sub(1);
    let end_addr = addr.wrapping_add(w_minus_1);
    let rel = end_addr.wrapping_sub(base);
    rel < size.wrapping_add(w_minus_1)
}

/// Unified `VmCtx` store guard: covers BOTH the `VmCtx` header (`[ctx, ctx + 24)`)
/// AND the full 256-entry IVT (`[ctx + 64, ctx + 2112)`) in one single unsigned compare.
#[inline(always)]
pub fn store_may_overlap_vmctx(addr: u64, width: u64, ctx_base: u64) -> bool {
    store_may_overlap_region(addr, width, ctx_base, VMCTX_SIZE)
}

/// Guard-free proven-heap store check: returns `true` iff storing `width` bytes at
/// `heap_base + off` stays strictly inside `[heap_base, heap_base + heap_size)` while
/// `heap_has_code == false`.
#[inline(always)]
pub fn is_guard_free_heap_store(
    off: u64,
    width: u64,
    heap_size: u64,
    heap_has_code: bool,
) -> bool {
    !heap_has_code && width <= heap_size && off <= heap_size - width
}

/// Half-open interval disjointness check: returns `true` iff `[lo, hi)` is
/// guaranteed disjoint from `[base, base + size)` (assuming `lo <= hi` and
/// `base + size <= 2^64`).
#[inline(always)]
pub fn interval_disjoint(lo: u64, hi: u64, base: u64, size: u64) -> bool {
    hi <= base || lo >= base.wrapping_add(size)
}

/// Maximum safe span/stride (`1 GiB`) used to guarantee zero 64-bit signed or
/// unsigned wraparound in loop-invariant hoisted pointer loops.
pub const MAX_HOIST_SPAN: u64 = 0x4000_0000;

/// Pre-header safety guard for a hoisted strided byte-fill loop:
/// `ptr` starts at `ptr0`, increments by `stride`, while `(ptr - end) as i64 < 0`.
/// When this returns `true`, every byte written lies in `[ptr0, end)`, is strictly
/// disjoint from `VmCtx` and `code_arena`, and unsigned `ptr < end` is bit-exact
/// with signed `(ptr - end) < 0`.
#[inline(always)]
pub fn strided_loop_guard(
    ptr0: u64,
    end: u64,
    stride: u64,
    ctx_base: u64,
    code_base: u64,
    code_size: u64,
    heap_has_code: bool,
) -> bool {
    !heap_has_code
        && stride >= 1
        && stride <= MAX_HOIST_SPAN
        && ptr0 < end
        && (end - ptr0) <= MAX_HOIST_SPAN
        && end <= u64::MAX - MAX_HOIST_SPAN
        && interval_disjoint(ptr0, end, ctx_base, VMCTX_SIZE)
        && interval_disjoint(ptr0, end, code_base, code_size)
}

/// Pre-header safety guard for a hoisted two-pointer byte-swap loop (`rev_prefix`):
/// `lo` increments by 1, `hi` decrements by 1, while `(lo - hi) as i64 < 0`.
/// When this returns `true`, every byte read/written lies in `[lo, hi]`, is strictly
/// disjoint from `VmCtx` and `code_arena`, and unsigned `lo < hi` is bit-exact
/// with signed `(lo - hi) < 0`.
#[inline(always)]
pub fn two_ptr_swap_guard(
    lo: u64,
    hi: u64,
    ctx_base: u64,
    code_base: u64,
    code_size: u64,
    heap_has_code: bool,
) -> bool {
    !heap_has_code
        && lo < hi
        && (hi - lo) <= MAX_HOIST_SPAN
        && hi < u64::MAX
        && interval_disjoint(lo, hi + 1, ctx_base, VMCTX_SIZE)
        && interval_disjoint(lo, hi + 1, code_base, code_size)
}

/// Subroutine return-stack ABI used by `variant::jit`:
/// - `GuestSynced`: caller pushes return IP onto both guest `rstack` (`R14`) and hardware `RSP`.
/// - `FastNativeOnly`: pure-return `fast_block` (`fast_ret == true`); caller executes a raw
///   1-instruction native `call` (pushing return address only onto `RSP`, leaving guest `R14` untouched).
#[cfg_attr(not(hax), derive(Debug))]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum CallAbi {
    GuestSynced,
    FastNativeOnly,
}

/// Exit classifications emitted inside a compiled JIT block body:
/// - `NativeRet`: stays on hardware `RSP` (`ret`, `ret 8`, or inlined jump to `done_pos`).
/// - `TerminalUnderflow`: halts VM immediately (`EXIT_UNDERFLOW`); never resumes guest `PRIM_RET`.
/// - `TrampolineResume`: unwinds `RSP = tramp_rsp` via `epilogue_ptr` and resumes execution in the
///   dispatcher (`EXIT_CONTINUE`, `EXIT_PATCH_J`, `EXIT_PATCH_JMP_STATIC`, `EXIT_INVALIDATE`,
///   `ColdStub::PatchJmp` / `RetEmpty` / `RetSlow`, or `PRIM_SYS` halt/trap).
#[cfg_attr(not(hax), derive(Debug))]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum BlockExitKind {
    NativeRet,
    TerminalUnderflow,
    TrampolineResume,
}

/// Guest `rstack` (`R14`) frame depth remaining after entering a subroutine with `abi`
/// (from `caller_rstack_depth`) and taking a `TrampolineResume` exit that resets `RSP = tramp_rsp`.
#[inline(always)]
pub fn rstack_depth_after_trampoline_unwind(abi: CallAbi, caller_rstack_depth: u64) -> u64 {
    match abi {
        CallAbi::GuestSynced => caller_rstack_depth.wrapping_add(1),
        CallAbi::FastNativeOnly => caller_rstack_depth,
    }
}

/// Returns `true` iff `exit` is safe to emit inside a `CallAbi::FastNativeOnly` (`fast_ret`) block.
/// `TrampolineResume` is forbidden because unwinding `RSP = tramp_rsp` discards the native `call`
/// return frame without a backing guest `R14` frame.
#[inline(always)]
pub fn is_valid_fast_block_exit(exit: BlockExitKind) -> bool {
    match exit {
        BlockExitKind::NativeRet | BlockExitKind::TerminalUnderflow => true,
        BlockExitKind::TrampolineResume => false,
    }
}

/// Unified `compile_block_body` safety gate for `fast_ret` blocks (`CallAbi::FastNativeOnly`):
/// returns `true` iff the block emitted zero inline trampoline-resume exits (`has_tramp_exit`)
/// and zero non-underflow cold stubs (`PatchJmp`, `RetEmpty`, `RetSlow`).
#[inline(always)]
pub fn can_compile_fast_block(has_tramp_exit: bool, has_non_underflow_cold_stub: bool) -> bool {
    !has_tramp_exit && !has_non_underflow_cold_stub
}

/// Caller `tos_in_rbp` abstract state immediately after invoking or inlining a
/// `CallAbi::FastNativeOnly` (`fast_block`) callee: regardless of whether the callee
/// took an input in `RBP` (`callee_tos_in_rbp_in`), its post-return `RBP` state is
/// uniquely determined by `callee_tos_in_rbp_out`.
#[inline(always)]
pub fn after_fast_call_tos_in_rbp(
    _callee_tos_in_rbp_in: bool,
    callee_tos_in_rbp_out: bool,
) -> bool {
    callee_tos_in_rbp_out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_unaligned_overlap_boundaries() {
        let base = 0x10000u64;
        // 8-byte store starting at base - 8 touches [base-8, base-1]: disjoint
        assert!(!store_may_overlap_vmctx(base - 8, 8, base));
        // 8-byte store starting at base - 7 touches base: overlaps!
        assert!(store_may_overlap_vmctx(base - 7, 8, base));
        // 8-byte store at last byte of VmCtx (base + 2111): overlaps!
        assert!(store_may_overlap_vmctx(base + VMCTX_SIZE - 1, 8, base));
        // 8-byte store at base + 2112: disjoint!
        assert!(!store_may_overlap_vmctx(base + VMCTX_SIZE, 8, base));
    }
}
