/// Formally verified Proof-Carrying Bytecode (`.vpcc`) load-time checker kernel.
///
/// Every predicate in this module is `#![forbid(unsafe_code)]`, total (panic-free),
/// extracted to Lean 4 via Hax, and proven sound in `ProofObligations.lean`.

/// Hard upper bound on verified Data Stack or Return Stack depth (`8,192` 64-bit cells = `64 KiB`,
/// matching `STACK_WORDS` in `variant::vm`).
pub const PCC_MAX_STACK_DEPTH: u64 = 8_192;

/// Refinement value-representation tags tracked in `.vpcc` block certificates.
#[cfg_attr(not(hax), derive(Debug))]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ValTag {
    /// Uninitialized register or local scratch slot (must never be read).
    Uninit,
    /// Arbitrary initialized 64-bit value (top of initialized value lattice).
    AnyBits,
    /// Canonical Forth/Variant boolean bitmask (`0` or `0xFFFF_FFFF_FFFF_FFFF`).
    BoolMask,
    /// Unsigned 8-bit integer (`0..=255`).
    U8,
    /// Unsigned 32-bit zero-extended integer (`0..=u32::MAX`).
    U32,
    /// General 64-bit two's-complement / unsigned integer.
    Int64,
    /// IEEE-754 single-precision (`f32`) bit pattern in low 32 bits.
    F32Bits,
    /// IEEE-754 double-precision (`f64`) 64-bit pattern.
    F64Bits,
    /// Pointer into a pure-data region (`StaticHeap` or live `Mmap` allocation).
    DataPtr,
    /// Pointer into the executable bytecode image (`$` / inline `S` string).
    CodePtr,
    /// Pointer to `VmCtx` (`%`).
    CtxPtr,
    /// Packed 20-bit GEMM dimensions (`M | (N << 20) | (K << 40)`).
    PackedDims,
    /// Opaque C `dlopen` library handle (`# 6 ~`).
    FfiHandle,
    /// Resolved C function pointer from `dlsym` (`# 7 ~`), callable via `# 8 ~`.
    FfiFnPtr,
}

/// Linear allocation capability state for static and `mmap` (`# 3 ~` / `# 4 ~`) regions.
#[cfg_attr(not(hax), derive(Debug))]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum RegionState {
    Unallocated,
    Live,
    Freed,
}

/// Memory domain under Variant's Domain-Separated Non-Aliasing Memory Model.
#[cfg_attr(not(hax), derive(Debug))]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum RegionDomain {
    Data,
    Code,
    VmCtx,
    Stack,
}

/// Returns `true` iff `bits` is a canonical Variant boolean mask (`0` or `-1` / `u64::MAX`).
#[inline(always)]
pub fn is_canonical_bool_mask(bits: u64) -> bool {
    bits == 0 || bits == u64::MAX
}

/// Refinement subtyping relation `actual <= expected`:
/// - `Uninit` is never compatible with any initialized value expectation.
/// - `F32Bits`, `F64Bits`, `DataPtr`, and `CodePtr` are mutually disjoint representations
///   (cannot pass `F32Bits` where `F64Bits` or `DataPtr` is required, nor `DataPtr` as `CodePtr`).
#[inline(always)]
pub fn val_tag_compat(actual: ValTag, expected: ValTag) -> bool {
    match expected {
        ValTag::Uninit => false,
        ValTag::AnyBits => !matches!(actual, ValTag::Uninit),
        ValTag::BoolMask => matches!(actual, ValTag::BoolMask),
        ValTag::U8 => matches!(actual, ValTag::U8),
        ValTag::U32 => matches!(actual, ValTag::U8 | ValTag::U32),
        ValTag::Int64 => matches!(
            actual,
            ValTag::BoolMask | ValTag::U8 | ValTag::U32 | ValTag::Int64 | ValTag::PackedDims
        ),
        ValTag::F32Bits => matches!(actual, ValTag::F32Bits),
        ValTag::F64Bits => matches!(actual, ValTag::F64Bits),
        ValTag::DataPtr => matches!(actual, ValTag::DataPtr),
        ValTag::CodePtr => matches!(actual, ValTag::CodePtr),
        ValTag::CtxPtr => matches!(actual, ValTag::CtxPtr),
        ValTag::PackedDims => matches!(actual, ValTag::PackedDims | ValTag::U8 | ValTag::U32 | ValTag::Int64),
        ValTag::FfiHandle => matches!(actual, ValTag::FfiHandle),
        ValTag::FfiFnPtr => matches!(actual, ValTag::FfiFnPtr),
    }
}

/// Domain #1 (Stack-height balance): returns `true` iff popping `pop_count` items and pushing
/// `push_count` items from `depth` never underflows and never exceeds `max_depth <= PCC_MAX_STACK_DEPTH`.
#[inline(always)]
pub fn check_stack_step(depth: u64, pop_count: u64, push_count: u64, max_depth: u64) -> bool {
    max_depth <= PCC_MAX_STACK_DEPTH
        && depth <= max_depth
        && pop_count <= depth
        && push_count <= max_depth - (depth - pop_count)
}

/// Pure stack-depth transition after a validated `check_stack_step`.
#[inline(always)]
pub fn apply_stack_step(depth: u64, pop_count: u64, push_count: u64) -> u64 {
    depth.wrapping_sub(pop_count).wrapping_add(push_count)
}

/// Domain #3 (Control-flow well-formedness): target offset must lie strictly inside `[0, code_len)`
/// and land on a decoded instruction boundary (never mid-immediate or mid-literal).
#[inline(always)]
pub fn check_jump_target_valid(target_pc: u64, code_len: u64, is_insn_boundary: bool) -> bool {
    is_insn_boundary && target_pc < code_len
}

/// Domain #3 (Initialized locals/registers): returns `true` iff register `reg_idx & 15`
/// has been definitely initialized on all paths reaching this program point.
#[inline(always)]
pub fn check_reg_init_read(init_mask: u16, reg_idx: u8) -> bool {
    let bit = 1u16 << ((reg_idx & 0x0F) as u32);
    (init_mask & bit) != 0
}

/// Marks register `reg_idx & 15` as initialized in `init_mask`.
#[inline(always)]
pub fn apply_reg_write(init_mask: u16, reg_idx: u8) -> u16 {
    let bit = 1u16 << ((reg_idx & 0x0F) as u32);
    init_mask | bit
}

/// Conservative CFG join for initialized register bitmasks (`must-be-initialized` intersection).
#[inline(always)]
pub fn merge_reg_init_masks(mask_a: u16, mask_b: u16) -> u16 {
    mask_a & mask_b
}

/// Domains #4, #5, #6, #7 (Local layout, slice bounds, no-wrap arithmetic, live non-aliasing Data domain):
/// Verifies that accessing `access_bytes` at an offset bounded above by `off_hi` inside `(state, domain, region_size)`
/// targets a `Live` `Data` region with zero 64-bit wraparound and `off_hi + access_bytes <= region_size`.
#[inline(always)]
pub fn check_data_region_access(
    state: RegionState,
    domain: RegionDomain,
    region_size: u64,
    off_hi: u64,
    access_bytes: u64,
) -> bool {
    matches!(state, RegionState::Live)
        && matches!(domain, RegionDomain::Data)
        && access_bytes <= region_size
        && off_hi <= region_size - access_bytes
}

/// Domain #7 (Linear `munmap` / `# 4 ~` capability check):
/// Only a `Live` `Data` region may be freed, at exact base offset `0`, with exact `free_size == alloc_size > 0`.
#[inline(always)]
pub fn check_region_free(
    state: RegionState,
    domain: RegionDomain,
    alloc_size: u64,
    free_off: u64,
    free_size: u64,
) -> bool {
    matches!(state, RegionState::Live)
        && matches!(domain, RegionDomain::Data)
        && alloc_size > 0
        && free_off == 0
        && free_size == alloc_size
}

/// Linear transition of a freed region's state (`Live -> Freed`).
#[inline(always)]
pub fn apply_region_free() -> RegionState {
    RegionState::Freed
}

/// Domain #8 (Well-founded termination ranking decrease on loop back-edges / recursive calls):
/// `next_rank < prev_rank` in well-founded `(u64, <)`.
#[inline(always)]
pub fn check_ranking_decrease(prev_rank: u64, next_rank: u64) -> bool {
    prev_rank > 0 && next_rank < prev_rank
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pcc_kernel_predicates_sanity() {
        assert!(check_stack_step(2, 2, 1, 64));
        assert_eq!(apply_stack_step(2, 2, 1), 1);
        assert!(!check_stack_step(1, 2, 0, 64)); // underflow
        assert!(!check_stack_step(64, 0, 1, 64)); // overflow

        assert!(!val_tag_compat(ValTag::Uninit, ValTag::AnyBits));
        assert!(!val_tag_compat(ValTag::F32Bits, ValTag::F64Bits));
        assert!(!val_tag_compat(ValTag::DataPtr, ValTag::CodePtr));
        assert!(val_tag_compat(ValTag::BoolMask, ValTag::Int64));

        let m0 = 0u16;
        assert!(!check_reg_init_read(m0, 3));
        let m1 = apply_reg_write(m0, 3);
        assert!(check_reg_init_read(m1, 3));
        assert!(!check_reg_init_read(merge_reg_init_masks(m0, m1), 3));

        assert!(check_data_region_access(
            RegionState::Live,
            RegionDomain::Data,
            4096,
            4092,
            4
        ));
        // Old f32_get page-boundary bug: 8-byte read at 4092 in 4096B buffer -> rejected!
        assert!(!check_data_region_access(
            RegionState::Live,
            RegionDomain::Data,
            4096,
            4092,
            8
        ));
        assert!(check_region_free(
            RegionState::Live,
            RegionDomain::Data,
            4096,
            0,
            4096
        ));
        let freed = apply_region_free();
        assert!(!check_data_region_access(freed, RegionDomain::Data, 4096, 0, 4));
        assert!(!check_region_free(freed, RegionDomain::Data, 4096, 0, 4096));
    }
}
