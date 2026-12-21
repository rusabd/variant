/-
Formal verification of Variant's core VM semantics and JIT optimization identities.
All theorems are proved directly over the Lean 4 definitions extracted from
`variant-core` via `cargo hax into lean` (Charon + Aeneas).
-/

import VariantCore.Extraction

open CoreModels Aeneas
open Aeneas.Std hiding namespace core alloc
open RustM ControlFlow Error
open variant_core

namespace VariantCore.Verification

/-! ## Helper Simplification Lemmas for Extracted Primitives -/

private theorem uscalar_ext {ty : UScalarTy} {x y : UScalar ty} (h : x.bv = y.bv) : x = y := by
  cases x; cases y; simp_all

private theorem iscalar_ext {ty : IScalarTy} {x y : IScalar ty} (h : x.bv = y.bv) : x = y := by
  cases x; cases y; simp_all

private theorem u64_zero_bv : (0#u64).bv = 0#64 := rfl
private theorem u64_one_bv : (1#u64).bv = 1#64 := rfl
private theorem u64_255_bv : (255#u64).bv = 255#64 := rfl
private theorem u8_zero_bv : (0#u8).bv = 0#8 := rfl
private theorem i8_zero_bv : (0#i8).bv = 0#8 := rfl
private theorem i64_zero_bv : (0#i64).bv = 0#64 := rfl

private theorem wrapping_sub_u64_eq (a b : Std.U64) :
    core.num.U64.wrapping_sub a b = ok ⟨a.bv - b.bv⟩ := by
  simp [core.num.U64.wrapping_sub, rust_primitives.arithmetic.wrapping_sub_u64,
    U64.wrapping_sub, UScalar.wrapping_sub]

private theorem wrapping_add_u64_eq (a b : Std.U64) :
    core.num.U64.wrapping_add a b = ok ⟨a.bv + b.bv⟩ := by
  simp [core.num.U64.wrapping_add, rust_primitives.arithmetic.wrapping_add_u64,
    U64.wrapping_add, UScalar.wrapping_add]

private theorem wrapping_mul_u64_eq (a b : Std.U64) :
    core.num.U64.wrapping_mul a b = ok ⟨a.bv * b.bv⟩ := by
  simp [core.num.U64.wrapping_mul, rust_primitives.arithmetic.wrapping_mul_u64,
    U64.wrapping_mul, UScalar.wrapping_mul]

private theorem wrapping_neg_i64_eq (x : Std.I64) :
    core.num.I64.wrapping_neg x = ok ⟨-x.bv⟩ := by
  simp only [core.num.I64.wrapping_neg, rust_primitives.arithmetic.wrapping_sub_i64,
    I64.wrapping_sub, IScalar.wrapping_sub]
  apply congrArg ok
  apply iscalar_ext
  cases x with | mk xbv =>
    dsimp only [IScalarTy.numBits] at xbv ⊢
    change 0#64 - xbv = -xbv
    bv_decide

private theorem eval_sub_eq (a b : Std.U64) :
    alu.eval_sub a b = ok ⟨a.bv - b.bv⟩ := by
  simp [alu.eval_sub, wrapping_sub_u64_eq]

private theorem eval_xor_eq (a b : Std.U64) :
    alu.eval_xor a b = ok ⟨a.bv ^^^ b.bv⟩ := by
  rfl

private theorem eval_and_eq (a b : Std.U64) :
    alu.eval_and a b = ok ⟨a.bv &&& b.bv⟩ := by
  rfl

private theorem saturating_add_usize_val (x y : Std.Usize)
    (hfit : x.val + y.val ≤ UScalar.max .Usize) :
    (UScalar.saturating_add x y).val = x.val + y.val := by
  change (BitVec.ofNat UScalarTy.Usize.numBits (min (UScalar.max .Usize) (x.val + y.val))).toNat =
    x.val + y.val
  rw [Nat.min_eq_right hfit, BitVec.toNat_ofNat]
  have hmax : UScalar.max .Usize < 2 ^ UScalarTy.Usize.numBits := by
    simp only [UScalar.max]
    exact Nat.sub_lt (Nat.two_pow_pos _) Nat.zero_lt_one
  exact Nat.mod_eq_of_lt (Nat.lt_of_le_of_lt hfit hmax)

private theorem toNat_zeroExtend_u8_64 (v : BitVec 8) :
    (v.zeroExtend 64).toNat = v.toNat := by
  rw [BitVec.zeroExtend, BitVec.toNat_setWidth]
  have hlt : v.toNat < 2 ^ 64 := Nat.lt_trans v.isLt (by decide)
  exact Nat.mod_eq_of_lt hlt

private theorem toNat_zeroExtend_u8_32 (v : BitVec 8) :
    (v.zeroExtend 32).toNat = v.toNat := by
  rw [BitVec.zeroExtend, BitVec.toNat_setWidth]
  have hlt : v.toNat < 2 ^ 32 := Nat.lt_trans v.isLt (by decide)
  exact Nat.mod_eq_of_lt hlt

/-! ## 1. Core ALU & Derived JIT Arithmetic Fusions -/

/-- Variant's addition idiom `# 0 x - -` (`a - (0 - b)`) is bit-exact with
    native 64-bit wrapping addition (`add a, b`). -/
theorem eval_add_from_sub_eq (a b : Std.U64) :
    alu.eval_add_from_sub a b = ok ⟨a.bv + b.bv⟩ := by
  simp only [alu.eval_add_from_sub, eval_sub_eq, bind_ok]
  apply congrArg ok
  apply uscalar_ext
  cases a with | mk abv =>
  cases b with | mk bbv =>
    dsimp only [UScalarTy.numBits] at abv bbv ⊢
    change abv - (0#64 - bbv) = abv + bbv
    bv_decide

/-- Variant's live-operand addition idiom `# <imm> x - -` (`a - (imm - b)`)
    is bit-exact with `a + b - imm`. -/
theorem eval_add_from_sub_imm_eq (a b : Std.U64) (imm : Std.U8) :
    alu.eval_add_from_sub_imm a b imm = ok ⟨a.bv + b.bv - imm.bv.zeroExtend 64⟩ := by
  simp only [alu.eval_add_from_sub_imm, lift, eval_sub_eq, bind_ok, UScalar.cast]
  apply congrArg ok
  apply uscalar_ext
  cases a with | mk abv =>
  cases b with | mk bbv =>
  cases imm with | mk ibv =>
    dsimp only [UScalarTy.numBits] at abv bbv ibv ⊢
    change abv - (ibv.zeroExtend 64 - bbv) = abv + bbv - ibv.zeroExtend 64
    bv_decide

/-- `eval_shift` is 100% panic-free across the entire `U64 × I64` domain,
    including `n = i64::MIN` (where unchecked `-n` would overflow). -/
theorem eval_shift_total (a : Std.U64) (n : Std.I64) :
    ∃ r : Std.U64, alu.eval_shift a n = ok r := by
  cases a with | mk abv =>
  cases n with | mk nbv =>
  dsimp only [UScalarTy.numBits, IScalarTy.numBits] at abv nbv
  simp only [alu.eval_shift, lift, bind_ok]
  by_cases hge : (⟨nbv⟩ : Std.I64) ≥ 0#i64
  · simp only [hge, ↓reduceIte]
    by_cases hgt : (⟨nbv⟩ : Std.I64) > 63#i64
    · simp only [hgt, ↓reduceIte, bind_ok, HShiftRight.hShiftRight,
        IScalar.shiftRight_UScalar, IScalar.shiftRight]
      have hlt : (63#u32).val < IScalarTy.I64.numBits := by decide
      simp only [hlt, ↓reduceIte, bind_ok]
      exact ⟨_, rfl⟩
    · simp only [hgt, ↓reduceIte, bind_ok, HShiftRight.hShiftRight,
        IScalar.shiftRight_UScalar, IScalar.shiftRight]
      have hle63 : nbv.toInt ≤ 63 := by
        change ¬(nbv.toInt > (63#i64).bv.toInt) at hgt
        have h63 : (63#i64).bv.toInt = 63 := by decide
        omega
      have hge0 : 0 ≤ nbv.toInt := by
        change nbv.toInt ≥ (0#i64).bv.toInt at hge
        have h0 : (0#i64).bv.toInt = 0 := by decide
        omega
      have hlt : (IScalar.hcast .U32 (⟨nbv⟩ : Std.I64)).val < IScalarTy.I64.numBits := by
        change (nbv.signExtend 32).toNat < 64
        have hsge : nbv.sle 63#64 = true := by
          rw [BitVec.sle_iff_toInt_le]
          have h63 : (63#64).toInt = 63 := by decide
          omega
        have hsge0 : (0#64).sle nbv = true := by
          rw [BitVec.sle_iff_toInt_le]
          have h0 : (0#64).toInt = 0 := by decide
          omega
        have hltbv : nbv.signExtend 32 < 64#32 := by bv_decide
        rw [BitVec.lt_def] at hltbv
        exact hltbv
      simp only [hlt, ↓reduceIte, bind_ok]
      exact ⟨_, rfl⟩
  · simp only [hge, ↓reduceIte, wrapping_neg_i64_eq, bind_ok]
    by_cases hlge : IScalar.hcast .U64 (⟨-nbv⟩ : Std.I64) ≥ 64#u64
    · simp only [hlge, ↓reduceIte]
      exact ⟨0#u64, rfl⟩
    · simp only [hlge, ↓reduceIte, HShiftLeft.hShiftLeft, UScalar.shiftLeft_UScalar,
        UScalar.shiftLeft]
      have hl_lt : (IScalar.hcast .U64 (⟨-nbv⟩ : Std.I64)).val < 64 := by
        change ¬((IScalar.hcast .U64 (⟨-nbv⟩ : Std.I64)).val ≥ (64#u64).val) at hlge
        have h64 : (64#u64).val = 64 := by decide
        omega
      have hlt : (UScalar.cast .U32 (IScalar.hcast .U64 (⟨-nbv⟩ : Std.I64))).val < UScalarTy.U64.numBits := by
        change (((-nbv).signExtend 64).zeroExtend 32).toNat < 64
        have hlt64 : ((-nbv).signExtend 64).toNat < 64 := hl_lt
        have hltbv : (-nbv).signExtend 64 < 64#64 := by
          rw [BitVec.lt_def]
          exact hlt64
        have hlt32 : ((-nbv).signExtend 64).zeroExtend 32 < 64#32 := by bv_decide
        rw [BitVec.lt_def] at hlt32
        exact hlt32
      simp only [hlt, ↓reduceIte]
      exact ⟨_, rfl⟩

/-- Specifically at `n = i64::MIN` (`-2^63`), `eval_shift` cleanly returns `0` without panicking. -/
theorem eval_shift_i64_min (a : Std.U64) :
    alu.eval_shift a ⟨BitVec.intMin 64⟩ = ok 0#u64 := by
  simp only [alu.eval_shift, lift, wrapping_neg_i64_eq, bind_ok]
  have hneg : ¬((⟨BitVec.intMin 64⟩ : Std.I64) ≥ 0#i64) := by decide
  have hlge : IScalar.hcast .U64 (⟨-(BitVec.intMin 64)⟩ : Std.I64) ≥ 64#u64 := by decide
  simp only [hneg, ↓reduceIte, hlge]

/-- `eval_sign_mask` (`# 63 >`) never panics and yields all-ones (`-1`) iff
    the 64-bit MSB (sign bit) of `x` is set, and `0` otherwise. -/
theorem eval_sign_mask_spec (x : Std.U64) :
    alu.eval_sign_mask x = ok (if x.bv.msb then ⟨BitVec.allOnes 64⟩ else 0#u64) := by
  simp only [alu.eval_sign_mask, alu.eval_shift, lift, bind_ok]
  have h1 : (63#i64 ≥ 0#i64) := by decide
  have h2 : ¬(63#i64 > 63#i64) := by decide
  simp only [h1, ↓reduceIte, h2, bind_ok]
  have hcast : IScalar.hcast .U32 63#i64 = 63#u32 := by decide
  rw [hcast]
  simp only [HShiftRight.hShiftRight, IScalar.shiftRight_UScalar, IScalar.shiftRight]
  have hlt : (63#u32).val < IScalarTy.I64.numBits := by decide
  simp only [hlt, ↓reduceIte, bind_ok]
  apply congrArg ok
  apply uscalar_ext
  have hval : (63#u32).val = 63 := by decide
  cases x with | mk xbv =>
    dsimp only [UScalarTy.numBits, IScalarTy.numBits] at xbv ⊢
    simp only [UScalar.hcast, IScalar.hcast, hval, UScalarTy.numBits, IScalarTy.numBits]
    cases hmsb : xbv.msb
    · simp only [Bool.false_eq_true, ↓reduceIte, u64_zero_bv]
      bv_decide
    · simp only [↓reduceIte]
      bv_decide

/-- `eval_shl_from_shift` (`# 0 x - >`) is bit-exact with logical left shift
    `a <<< n` for every shift amount `n < 64`, including `n = 0`. -/
theorem eval_shl_from_shift_eq (a : Std.U64) (n : Std.U8) (hn : n.val < 64) :
    alu.eval_shl_from_shift a n = ok ⟨a.bv <<< n.val⟩ := by
  cases a with | mk abv =>
  cases n with | mk nbv =>
  dsimp only [UScalarTy.numBits] at abv nbv
  have hn_nat : nbv.toNat < 64 := hn
  have hnbv_lt : nbv < 64#8 := by
    rw [BitVec.lt_def]
    exact hn_nat
  simp only [alu.eval_shl_from_shift, lift, eval_sub_eq, bind_ok, alu.eval_shift]
  by_cases hz : nbv = 0#8
  · subst hz
    have hge : UScalar.hcast .I64 (⟨(0#u64).bv - (UScalar.cast .U64 (⟨0#8⟩ : Std.U8)).bv⟩ : Std.U64) ≥ 0#i64 := by
      decide
    have hngt : ¬(UScalar.hcast .I64 (⟨(0#u64).bv - (UScalar.cast .U64 (⟨0#8⟩ : Std.U8)).bv⟩ : Std.U64) > 63#i64) := by
      decide
    simp only [hge, ↓reduceIte, hngt, bind_ok]
    have hzero : IScalar.hcast .U32 (UScalar.hcast .I64 (⟨(0#u64).bv - (UScalar.cast .U64 (⟨0#8⟩ : Std.U8)).bv⟩ : Std.U64)) = 0#u32 := by
      decide
    rw [hzero]
    simp only [HShiftRight.hShiftRight, IScalar.shiftRight_UScalar, IScalar.shiftRight]
    have hlt0 : (0#u32).val < IScalarTy.I64.numBits := by decide
    simp only [hlt0, ↓reduceIte, bind_ok]
    apply congrArg ok
    apply uscalar_ext
    have hval0 : (0#u32).val = 0 := by decide
    have hn0 : (⟨0#8⟩ : Std.U8).val = 0 := by decide
    simp only [UScalar.hcast, IScalar.hcast, hval0, hn0, UScalarTy.numBits, IScalarTy.numBits]
    bv_decide
  · have hneg : ¬(UScalar.hcast .I64 (⟨(0#u64).bv - (UScalar.cast .U64 (⟨nbv⟩ : Std.U8)).bv⟩ : Std.U64) ≥ 0#i64) := by
      change ¬((0#64 - nbv.zeroExtend 64).zeroExtend 64).toInt ≥ (0#64).toInt
      have hslt : ((0#64 - nbv.zeroExtend 64).zeroExtend 64).slt 0#64 = true := by bv_decide
      rw [BitVec.slt_iff_toInt_lt] at hslt
      omega
    simp only [hneg, ↓reduceIte, wrapping_neg_i64_eq, bind_ok]
    have hl_bv : (IScalar.hcast .U64 ⟨-(UScalar.hcast .I64 (⟨(0#u64).bv - (UScalar.cast .U64 (⟨nbv⟩ : Std.U8)).bv⟩ : Std.U64)).bv⟩).bv = nbv.zeroExtend 64 := by
      simp only [IScalar.hcast, UScalar.hcast, UScalar.cast, UScalarTy.numBits, IScalarTy.numBits, u64_zero_bv]
      bv_decide
    have hl_lt : ¬(IScalar.hcast .U64 ⟨-(UScalar.hcast .I64 (⟨(0#u64).bv - (UScalar.cast .U64 (⟨nbv⟩ : Std.U8)).bv⟩ : Std.U64)).bv⟩ ≥ 64#u64) := by
      change ¬((IScalar.hcast .U64 ⟨-(UScalar.hcast .I64 (⟨(0#u64).bv - (UScalar.cast .U64 (⟨nbv⟩ : Std.U8)).bv⟩ : Std.U64)).bv⟩).bv.toNat ≥ (64#u64).val)
      rw [hl_bv, toNat_zeroExtend_u8_64]
      have h64 : (64#u64).val = 64 := by decide
      omega
    simp only [hl_lt, ↓reduceIte]
    simp only [HShiftLeft.hShiftLeft, UScalar.shiftLeft_UScalar, UScalar.shiftLeft]
    have hcast_val : (UScalar.cast .U32 (IScalar.hcast .U64 ⟨-(UScalar.hcast .I64 (⟨(0#u64).bv - (UScalar.cast .U64 (⟨nbv⟩ : Std.U8)).bv⟩ : Std.U64)).bv⟩)).val = (⟨nbv⟩ : Std.U8).val := by
      change ((IScalar.hcast .U64 ⟨-(UScalar.hcast .I64 (⟨(0#u64).bv - (UScalar.cast .U64 (⟨nbv⟩ : Std.U8)).bv⟩ : Std.U64)).bv⟩).bv.zeroExtend 32).toNat = nbv.toNat
      rw [hl_bv]
      have : (nbv.zeroExtend 64).zeroExtend 32 = nbv.zeroExtend 32 := by bv_decide
      rw [this, toNat_zeroExtend_u8_32]
    rw [hcast_val]
    have hlt64 : (⟨nbv⟩ : Std.U8).val < UScalarTy.U64.numBits := hn_nat
    simp only [hlt64, ↓reduceIte]

/-- `eval_shl_from_shift` cleanly returns `0` (never panics) when `n ≥ 64`. -/
theorem eval_shl_from_shift_ge64 (a : Std.U64) (n : Std.U8) (hn : n.val ≥ 64) :
    alu.eval_shl_from_shift a n = ok 0#u64 := by
  cases a with | mk abv =>
  cases n with | mk nbv =>
  dsimp only [UScalarTy.numBits] at abv nbv
  have hn_nat : nbv.toNat ≥ 64 := hn
  have hnbv_ge : 64#8 ≤ nbv := by
    rw [BitVec.le_def]
    exact hn_nat
  simp only [alu.eval_shl_from_shift, lift, eval_sub_eq, bind_ok, alu.eval_shift]
  have hneg : ¬(UScalar.hcast .I64 (⟨(0#u64).bv - (UScalar.cast .U64 (⟨nbv⟩ : Std.U8)).bv⟩ : Std.U64) ≥ 0#i64) := by
    change ¬((0#64 - nbv.zeroExtend 64).zeroExtend 64).toInt ≥ (0#64).toInt
    have hslt : ((0#64 - nbv.zeroExtend 64).zeroExtend 64).slt 0#64 = true := by bv_decide
    rw [BitVec.slt_iff_toInt_lt] at hslt
    omega
  simp only [hneg, ↓reduceIte, wrapping_neg_i64_eq, bind_ok]
  have hl_bv : (IScalar.hcast .U64 ⟨-(UScalar.hcast .I64 (⟨(0#u64).bv - (UScalar.cast .U64 (⟨nbv⟩ : Std.U8)).bv⟩ : Std.U64)).bv⟩).bv = nbv.zeroExtend 64 := by
    simp only [IScalar.hcast, UScalar.hcast, UScalar.cast, UScalarTy.numBits, IScalarTy.numBits, u64_zero_bv]
    bv_decide
  have hl_ge : IScalar.hcast .U64 ⟨-(UScalar.hcast .I64 (⟨(0#u64).bv - (UScalar.cast .U64 (⟨nbv⟩ : Std.U8)).bv⟩ : Std.U64)).bv⟩ ≥ 64#u64 := by
    change (IScalar.hcast .U64 ⟨-(UScalar.hcast .I64 (⟨(0#u64).bv - (UScalar.cast .U64 (⟨nbv⟩ : Std.U8)).bv⟩ : Std.U64)).bv⟩).bv.toNat ≥ (64#u64).val
    rw [hl_bv, toNat_zeroExtend_u8_64]
    have h64 : (64#u64).val = 64 := by decide
    omega
  simp only [hl_ge, ↓reduceIte]

/-! ## 2. Branch & Mask JIT Fusions (`forth.var` & Self-Modifying Branches) -/

/-- `# 63 > # 255 ^ # rel &` yields `0` if `x` is negative (MSB=1), else `rel`. -/
theorem eval_until_offset_spec (x : Std.U64) (rel : Std.U8) :
    alu.eval_until_offset x rel = ok (if x.bv.msb then 0#u8 else rel) := by
  simp only [alu.eval_until_offset, eval_sign_mask_spec, eval_xor_eq, eval_and_eq, lift,
    bind_ok, UScalar.cast]
  apply congrArg ok
  apply uscalar_ext
  cases x with | mk xbv =>
  cases rel with | mk rbv =>
    dsimp only [UScalarTy.numBits] at xbv rbv ⊢
    cases h : xbv.msb
    · simp only [Bool.false_eq_true, ↓reduceIte, u64_zero_bv, u64_255_bv]
      change ((0#64 ^^^ 255#64) &&& rbv.zeroExtend 64).zeroExtend 8 = rbv
      bv_decide
    · simp only [↓reduceIte, u8_zero_bv, u64_255_bv]
      change ((BitVec.allOnes 64 ^^^ 255#64) &&& rbv.zeroExtend 64).zeroExtend 8 = 0#8
      bv_decide

/-- `forth.var`'s `if` offset (`# 63 > # 0 # 1 - ^ # len &`) yields `0` (enter body)
    when `x` is negative (truthy `-1`), and `len` (skip body) when `x` is non-negative. -/
theorem eval_forth_if_offset_spec (x : Std.U64) (len : Std.U8) :
    alu.eval_forth_if_offset x len = ok (if x.bv.msb then 0#u8 else len) := by
  simp only [alu.eval_forth_if_offset, eval_sign_mask_spec, eval_sub_eq, eval_xor_eq,
    eval_and_eq, lift, bind_ok, UScalar.cast]
  apply congrArg ok
  apply uscalar_ext
  cases x with | mk xbv =>
  cases len with | mk lbv =>
    dsimp only [UScalarTy.numBits] at xbv lbv ⊢
    cases h : xbv.msb
    · simp only [Bool.false_eq_true, ↓reduceIte, u64_zero_bv, u64_one_bv]
      change ((0#64 ^^^ (0#64 - 1#64)) &&& lbv.zeroExtend 64).zeroExtend 8 = lbv
      bv_decide
    · simp only [↓reduceIte, u64_zero_bv, u64_one_bv, u8_zero_bv]
      change ((BitVec.allOnes 64 ^^^ (0#64 - 1#64)) &&& lbv.zeroExtend 64).zeroExtend 8 = 0#8
      bv_decide

/-- JIT fusion for `lt if` (`sub a, b; jns skip`): skips `len` bytes iff
    the Sign Flag (bit 63 of `a - b`) is clear, bit-exact even under signed overflow. -/
theorem eval_lt_if_offset_spec (a b : Std.U64) (len : Std.U8) :
    alu.eval_lt_if_offset a b len = ok (if (a.bv - b.bv).msb then 0#u8 else len) := by
  simp only [alu.eval_lt_if_offset, eval_sub_eq, bind_ok]
  exact eval_forth_if_offset_spec ⟨a.bv - b.bv⟩ len

/-- JIT fusion for `lt until` (`sub a, b; jns loop`): jumps by `rel` iff
    the Sign Flag (bit 63 of `a - b`) is clear. -/
theorem eval_lt_until_offset_spec (a b : Std.U64) (rel : Std.U8) :
    alu.eval_lt_until_offset a b rel = ok (if (a.bv - b.bv).msb then 0#u8 else rel) := by
  simp only [alu.eval_lt_until_offset, eval_sub_eq, bind_ok]
  exact eval_until_offset_spec ⟨a.bv - b.bv⟩ rel

/-- JIT fusion for `lt not until` (`sub a, b; js loop`): jumps by `rel` iff
    the Sign Flag (bit 63 of `a - b`) is set. -/
theorem eval_lt_not_until_offset_spec (a b : Std.U64) (rel : Std.U8) :
    alu.eval_lt_not_until_offset a b rel = ok (if (a.bv - b.bv).msb then rel else 0#u8) := by
  simp only [alu.eval_lt_not_until_offset, eval_sub_eq, eval_sign_mask_spec, eval_xor_eq,
    eval_and_eq, lift, bind_ok, UScalar.cast]
  apply congrArg ok
  apply uscalar_ext
  cases a with | mk abv =>
  cases b with | mk bbv =>
  cases rel with | mk rbv =>
    dsimp only [UScalarTy.numBits] at abv bbv rbv ⊢
    cases h : (abv - bbv).msb
    · simp only [Bool.false_eq_true, ↓reduceIte, u64_zero_bv, u64_one_bv, u64_255_bv, u8_zero_bv]
      change (((0#64 ^^^ (0#64 - 1#64)) ^^^ 255#64) &&& rbv.zeroExtend 64).zeroExtend 8 = 0#8
      bv_decide
    · simp only [↓reduceIte, u64_zero_bv, u64_one_bv, u64_255_bv]
      change (((BitVec.allOnes 64 ^^^ (0#64 - 1#64)) ^^^ 255#64) &&& rbv.zeroExtend 64).zeroExtend 8 = rbv
      bv_decide

/-! ## 3. Closed-Loop JIT Self-Modifying Countdown Idioms -/

/-- Closed-loop JIT countdown Idiom A (`sub rsi, 1; js .exit`):
    exact equivalence to guest bytecode AND `movzx` elision invariant on continue path. -/
theorem countdown_a_jit_equiv (cnt : Std.U8) :
    ∃ (stored : Std.U8) (should_exit : Bool) (rsi : Std.U64),
      alu.eval_countdown_a_guest cnt = ok (stored, should_exit) ∧
      alu.eval_countdown_a_jit cnt = ok (stored, should_exit, rsi) ∧
      (should_exit = false → rsi.bv = stored.bv.zeroExtend 64) := by
  cases cnt with | mk cbv =>
  dsimp only [UScalarTy.numBits] at cbv
  simp only [alu.eval_countdown_a_guest, alu.eval_countdown_a_jit, lift, eval_sub_eq,
    wrapping_sub_u64_eq, bind_ok]
  refine ⟨_, _, _, rfl, rfl, ?_⟩
  intro hno
  have hnslt : ¬((cbv.zeroExtend 64 - 1#64).slt 0#64 = true) := by
    intro hslt
    rw [BitVec.slt_iff_toInt_lt] at hslt
    have hlt : UScalar.hcast .I64 (⟨(UScalar.cast .U64 (⟨cbv⟩ : Std.U8)).bv - (1#u64).bv⟩ : Std.U64) < 0#i64 := by
      change ((cbv.zeroExtend 64 - 1#64).zeroExtend 64).toInt < (0#64).toInt
      simpa using hslt
    rw [decide_eq_true hlt] at hno
    cases hno
  have hslt_f : (cbv.zeroExtend 64 - 1#64).slt 0#64 = false := Bool.eq_false_iff.mpr hnslt
  change cbv.zeroExtend 64 - 1#64 = ((cbv.zeroExtend 64 - 1#64).zeroExtend 8).zeroExtend 64
  bv_decide

/-- Closed-loop JIT countdown Idiom B (`sub rsi, 1; jle .exit`):
    exact equivalence to guest bytecode (`cnt - 1 - 1 < 0` ↔ `cnt - 1 ≤ 0` for `cnt : u8`)
    AND `movzx` elision invariant on continue path. -/
theorem countdown_b_jit_equiv (cnt : Std.U8) :
    ∃ (stored : Std.U8) (should_exit : Bool) (rsi : Std.U64),
      alu.eval_countdown_b_guest cnt = ok (stored, should_exit) ∧
      alu.eval_countdown_b_jit cnt = ok (stored, should_exit, rsi) ∧
      (should_exit = false → rsi.bv = stored.bv.zeroExtend 64) := by
  cases cnt with | mk cbv =>
  dsimp only [UScalarTy.numBits] at cbv
  simp only [alu.eval_countdown_b_guest, alu.eval_countdown_b_jit, lift, eval_sub_eq,
    wrapping_sub_u64_eq, bind_ok]
  let dec1 : Std.U64 := ⟨(UScalar.cast .U64 (⟨cbv⟩ : Std.U8)).bv - (1#u64).bv⟩
  refine ⟨UScalar.cast .U8 dec1,
          decide (UScalar.hcast .I64 dec1 ≤ 0#i64),
          dec1, ?_, rfl, ?_⟩
  · apply congrArg ok
    apply Prod.ext
    · rfl
    · apply decide_eq_decide.mpr
      change (((cbv.zeroExtend 64 - 1#64) - 1#64).zeroExtend 64).toInt < (0#64).toInt ↔
             ((cbv.zeroExtend 64 - 1#64).zeroExtend 64).toInt ≤ (0#64).toInt
      rw [← BitVec.slt_iff_toInt_lt, ← BitVec.sle_iff_toInt_le]
      have hb : (((cbv.zeroExtend 64 - 1#64) - 1#64).zeroExtend 64).slt 0#64 =
                ((cbv.zeroExtend 64 - 1#64).zeroExtend 64).sle 0#64 := by bv_decide
      rw [hb]
  · intro hno
    have hnsle : ¬((cbv.zeroExtend 64 - 1#64).sle 0#64 = true) := by
      intro hsle
      rw [BitVec.sle_iff_toInt_le] at hsle
      have hle : UScalar.hcast .I64 dec1 ≤ 0#i64 := by
        change ((cbv.zeroExtend 64 - 1#64).zeroExtend 64).toInt ≤ (0#64).toInt
        simpa using hsle
      rw [decide_eq_true hle] at hno
      cases hno
    have hsle_f : (cbv.zeroExtend 64 - 1#64).sle 0#64 = false := Bool.eq_false_iff.mpr hnsle
    change cbv.zeroExtend 64 - 1#64 = ((cbv.zeroExtend 64 - 1#64).zeroExtend 8).zeroExtend 64
    bv_decide

/-! ## 4. 4x Unrolled Register-Renaming Fibonacci Loop Equivalence -/

/-- 2x register-renamed Fibonacci step equals two sequential Variant `x O +` steps. -/
theorem fib_step_2x_equiv (a b : Std.U64) :
    (do let (a1, b1) ← semantics.fib_step a b
        semantics.fib_step a1 b1) = semantics.fib_step_2x a b := by
  simp only [semantics.fib_step, semantics.fib_step_2x, eval_add_from_sub_eq,
    wrapping_add_u64_eq, bind_ok]
  rfl

/-- 4x register-renamed Fibonacci step (matching `variant::jit`'s 4x closed-loop
    register promotion) equals four sequential Variant `x O +` steps. -/
theorem fib_step_4x_equiv (a b : Std.U64) :
    (do let (a1, b1) ← semantics.fib_step a b
        let (a2, b2) ← semantics.fib_step a1 b1
        let (a3, b3) ← semantics.fib_step a2 b2
        semantics.fib_step a3 b3) = semantics.fib_step_4x a b := by
  simp only [semantics.fib_step, semantics.fib_step_4x, eval_add_from_sub_eq,
    wrapping_add_u64_eq, bind_ok]
  rfl

/-! ## 5. Viral Copy/XOR (`v`) & Overlap Safety -/

/-- Polymorphic self-decryption involution: XORing twice with the same key restores the byte. -/
theorem xor_byte_involution (b key : Std.U8) :
    (do let y ← viral.xor_byte b key
        viral.xor_byte y key) = ok b := by
  simp only [viral.xor_byte, bind_ok]
  apply congrArg ok
  apply uscalar_ext
  cases b with | mk bbv =>
  cases key with | mk kbv =>
    dsimp only [UScalarTy.numBits] at bbv kbv ⊢
    simp only [UScalar.bv_xor]
    bv_decide

/-- Key 0 is the identity transform (justifies the `key == 0` `memcpy` fast path in `src/vm.rs`). -/
theorem xor_byte_zero (b : Std.U8) :
    viral.xor_byte b 0#u8 = ok b := by
  simp only [viral.xor_byte]
  apply congrArg ok
  apply uscalar_ext
  cases b with | mk bbv =>
    dsimp only [UScalarTy.numBits] at bbv ⊢
    simp only [UScalar.bv_xor, u8_zero_bv]
    bv_decide

/-- Overlap direction classifier: when `dst == src`, always selects `InPlace`. -/
theorem overlap_copy_dir_inplace (addr len : Std.Usize) :
    viral.overlap_copy_dir addr addr len = ok viral.CopyDir.InPlace := by
  simp [viral.overlap_copy_dir]

/-- Overlap direction classifier: when `src < dst < src + len`, always selects `Backward`
    so copying from high-to-low never overwrites unread source bytes. -/
theorem overlap_copy_dir_backward (src dst len : Std.Usize)
    (h1 : src.val < dst.val) (h2 : dst.val < src.val + len.val)
    (hfit : src.val + len.val ≤ UScalar.max .Usize) :
    viral.overlap_copy_dir src dst len = ok viral.CopyDir.Backward := by
  simp only [viral.overlap_copy_dir]
  have hne : dst ≠ src := by
    intro h; subst h; omega
  have hgt : dst > src := h1
  simp only [hne, ↓reduceIte, hgt, core.num.Usize.saturating_add,
    rust_primitives.arithmetic.saturating_add_usize, bind_ok]
  have hlt : dst < UScalar.saturating_add src len := by
    change dst.val < (UScalar.saturating_add src len).val
    rw [saturating_add_usize_val src len hfit]
    exact h2
  simp [hlt]

/-- Overlap direction classifier: when `dst < src < dst + len`, always selects `Forward`
    so copying from low-to-high never overwrites unread source bytes. -/
theorem overlap_copy_dir_forward (src dst len : Std.Usize)
    (h1 : dst.val < src.val) (h2 : src.val < dst.val + len.val)
    (hfit : dst.val + len.val ≤ UScalar.max .Usize) :
    viral.overlap_copy_dir src dst len = ok viral.CopyDir.Forward := by
  simp only [viral.overlap_copy_dir]
  have hne : dst ≠ src := by
    intro h; subst h; omega
  have hngt : ¬(dst > src) := by
    change ¬(dst.val > src.val); omega
  have hsgt : src > dst := h1
  simp only [hne, ↓reduceIte, hngt, hsgt, core.num.Usize.saturating_add,
    rust_primitives.arithmetic.saturating_add_usize, bind_ok]
  have hlt : src < UScalar.saturating_add dst len := by
    change src.val < (UScalar.saturating_add dst len).val
    rw [saturating_add_usize_val dst len hfit]
    exact h2
  simp [hlt]

/-- Overlap soundness: `overlap_copy_dir` returns `NonOverlapping` ONLY when
    `[src, src + len)` and `[dst, dst + len)` are strictly disjoint. -/
theorem overlap_copy_dir_nonoverlapping_sound (src dst len : Std.Usize)
    (hfit_s : src.val + len.val ≤ UScalar.max .Usize)
    (hfit_d : dst.val + len.val ≤ UScalar.max .Usize)
    (hres : viral.overlap_copy_dir src dst len = ok viral.CopyDir.NonOverlapping) :
    src.val + len.val ≤ dst.val ∨ dst.val + len.val ≤ src.val := by
  by_cases heq : dst = src
  · subst heq
    rw [overlap_copy_dir_inplace] at hres
    simp at hres
  · by_cases hlt : src.val < dst.val
    · left
      by_contra hbad
      have h2 : dst.val < src.val + len.val := by omega
      rw [overlap_copy_dir_backward src dst len hlt h2 hfit_s] at hres
      simp at hres
    · right
      have hgt : dst.val < src.val := by
        have hne_val : dst.val ≠ src.val := by
          intro hv; apply heq; apply uscalar_ext; exact BitVec.eq_of_toNat_eq hv
        omega
      by_contra hbad
      have h2 : src.val < dst.val + len.val := by omega
      rw [overlap_copy_dir_forward src dst len hgt h2 hfit_d] at hres
      simp at hres

/-! ## 6. Control-Flow & IVT Invariants -/

/-- A relative jump with offset `0` (used by self-modifying branches when taken/fallthrough)
    leaves `next_ip` unchanged. -/
theorem eval_jump_target_zero (next_ip : Std.U64) :
    semantics.eval_jump_target next_ip 0#i8 = ok next_ip := by
  simp only [semantics.eval_jump_target, lift, wrapping_add_u64_eq, bind_ok]
  apply congrArg ok
  apply uscalar_ext
  cases next_ip with | mk ipv =>
    dsimp only [UScalarTy.numBits] at ipv ⊢
    change ipv + ((0#i8).bv.signExtend 64).signExtend 64 = ipv
    rw [i8_zero_bv]
    bv_decide

/-- Any valid user-space bytecode pointer (`≥ 0x1000`) is strictly disjoint from
    built-in VM primitive sentinels (`< PRIM_LIMIT = 32`). -/
theorem is_primitive_entry_disjoint (ptr : Std.U64) (hptr : ptr.val ≥ 4096) :
    is_primitive_entry ptr = ok false := by
  simp only [is_primitive_entry, PRIM_LIMIT]
  apply congrArg ok
  apply decide_eq_false
  change ¬(ptr.val < (32#u64).val)
  have h32 : (32#u64).val = 32 := by decide
  omega

/-! ## 7. Immediate-Operand Branch Fusions & Unified Store Guards -/

/-- JIT fusion for `# <imm> lt if` (`sub a, imm; jns skip`): skips `len` iff
    bit 63 of `a - imm` is clear, bit-exact for all 64-bit `a` and `imm : u8`. -/
theorem eval_lt_imm_if_offset_spec (a : Std.U64) (imm len : Std.U8) :
    alu.eval_lt_imm_if_offset a imm len =
      ok (if (a.bv - imm.bv.zeroExtend 64).msb then 0#u8 else len) := by
  simp only [alu.eval_lt_imm_if_offset, lift, eval_sub_eq, bind_ok, UScalar.cast]
  exact eval_forth_if_offset_spec ⟨a.bv - imm.bv.zeroExtend 64⟩ len

/-- JIT fusion for `# <imm> gt if` (`mov rax, imm; sub rax, a; jns skip`):
    skips `len` iff bit 63 of `imm - a` is clear (bit-exact even at `a = i64::MIN`). -/
theorem eval_gt_imm_if_offset_spec (a : Std.U64) (imm len : Std.U8) :
    alu.eval_gt_imm_if_offset a imm len =
      ok (if (imm.bv.zeroExtend 64 - a.bv).msb then 0#u8 else len) := by
  simp only [alu.eval_gt_imm_if_offset, lift, eval_sub_eq, bind_ok, UScalar.cast]
  exact eval_forth_if_offset_spec ⟨imm.bv.zeroExtend 64 - a.bv⟩ len

/-- JIT fusion for `# <imm> lt until` (`sub a, imm; jns loop`). -/
theorem eval_lt_imm_until_offset_spec (a : Std.U64) (imm rel : Std.U8) :
    alu.eval_lt_imm_until_offset a imm rel =
      ok (if (a.bv - imm.bv.zeroExtend 64).msb then 0#u8 else rel) := by
  simp only [alu.eval_lt_imm_until_offset, lift, eval_sub_eq, bind_ok, UScalar.cast]
  exact eval_until_offset_spec ⟨a.bv - imm.bv.zeroExtend 64⟩ rel

/-- JIT fusion for `# <imm> gt until` (`mov rax, imm; sub rax, a; jns loop`). -/
theorem eval_gt_imm_until_offset_spec (a : Std.U64) (imm rel : Std.U8) :
    alu.eval_gt_imm_until_offset a imm rel =
      ok (if (imm.bv.zeroExtend 64 - a.bv).msb then 0#u8 else rel) := by
  simp only [alu.eval_gt_imm_until_offset, lift, eval_sub_eq, bind_ok, UScalar.cast]
  exact eval_until_offset_spec ⟨imm.bv.zeroExtend 64 - a.bv⟩ rel

/-- Soundness of the unified unaligned store-overlap guard:
    whenever `store_may_overlap_region addr width base size = ok false`,
    no address `p` lies in both `[addr, addr + width)` and `[base, base + size)`. -/
theorem store_may_overlap_region_sound
    (addr width base size : Std.U64)
    (hw : 1 ≤ width.val)
    (ha_nw : addr.val + width.val ≤ 2 ^ 64)
    (hb_nw : base.val + size.val ≤ 2 ^ 64)
    (hsz_nw : size.val + width.val - 1 < 2 ^ 64)
    (hguard : guard.store_may_overlap_region addr width base size = ok false) :
    ∀ p : Nat, addr.val ≤ p → p < addr.val + width.val →
      base.val ≤ p → p < base.val + size.val → False := by
  cases addr with | mk abv =>
  cases width with | mk wbv =>
  cases base with | mk bbv =>
  cases size with | mk sbv =>
  dsimp only [UScalarTy.numBits] at abv wbv bbv sbv
  simp only [guard.store_may_overlap_region, wrapping_sub_u64_eq, wrapping_add_u64_eq,
    bind_ok] at hguard
  have hge : ¬((abv + (wbv - 1#64) - bbv).toNat < (sbv + (wbv - 1#64)).toNat) := by
    have hf : decide ((⟨(abv + (wbv - 1#64)) - bbv⟩ : Std.U64) <
        (⟨sbv + (wbv - 1#64)⟩ : Std.U64)) = false := by
      simpa using hguard
    exact of_decide_eq_false hf
  intro p hp_a1 hp_a2 hp_b1 hp_b2
  have hw_nat : 1 ≤ wbv.toNat := hw
  have ha_nat : abv.toNat + wbv.toNat ≤ 2 ^ 64 := ha_nw
  have hb_nat : bbv.toNat + sbv.toNat ≤ 2 ^ 64 := hb_nw
  have hsz_nat : sbv.toNat + wbv.toNat - 1 < 2 ^ 64 := hsz_nw
  have hp1 : abv.toNat ≤ p := hp_a1
  have hp2 : p < abv.toNat + wbv.toNat := hp_a2
  have hp3 : bbv.toNat ≤ p := hp_b1
  have hp4 : p < bbv.toNat + sbv.toNat := hp_b2
  have hw1 : (wbv - 1#64).toNat = wbv.toNat - 1 := by
    rw [BitVec.toNat_sub_of_le (by rw [BitVec.le_def]; exact hw_nat)]
    rfl
  have hend : (abv + (wbv - 1#64)).toNat = abv.toNat + wbv.toNat - 1 := by
    rw [BitVec.toNat_add, hw1, Nat.mod_eq_of_lt (by omega)]
    omega
  have hlim : (sbv + (wbv - 1#64)).toNat = sbv.toNat + wbv.toNat - 1 := by
    rw [BitVec.toNat_add, hw1, Nat.mod_eq_of_lt (by omega)]
    omega
  have hge_base : bbv.toNat ≤ (abv + (wbv - 1#64)).toNat := by omega
  have hrel : (abv + (wbv - 1#64) - bbv).toNat = abv.toNat + wbv.toNat - 1 - bbv.toNat := by
    rw [BitVec.toNat_sub_of_le (by rw [BitVec.le_def]; exact hge_base), hend]
  rw [hrel, hlim] at hge
  omega

/-- Unified `VmCtx` store guard soundness: passing the single `VMCTX_SIZE = 2112` check
    simultaneously guarantees strict disjointness from BOTH `VmCtx` header `[ctx, ctx + 24)`
    AND the full 256-entry IVT `[ctx + 64, ctx + 2112)`. -/
theorem store_may_overlap_vmctx_covers_header_and_ivt
    (addr width ctx_base : Std.U64)
    (hw1 : 1 ≤ width.val) (hw8 : width.val ≤ 8)
    (ha_nw : addr.val + width.val ≤ 2 ^ 64)
    (hc_nw : ctx_base.val + 2112 ≤ 2 ^ 64)
    (hguard : guard.store_may_overlap_vmctx addr width ctx_base = ok false) :
    (∀ p : Nat, addr.val ≤ p → p < addr.val + width.val →
      ctx_base.val ≤ p → p < ctx_base.val + 24 → False) ∧
    (∀ p : Nat, addr.val ≤ p → p < addr.val + width.val →
      ctx_base.val + 64 ≤ p → p < ctx_base.val + 2112 → False) := by
  simp only [guard.store_may_overlap_vmctx, guard.VMCTX_SIZE] at hguard
  have h2112 : (2112#u64).val = 2112 := by decide
  have hall := store_may_overlap_region_sound addr width ctx_base 2112#u64
    hw1 ha_nw (by omega) (by omega) hguard
  constructor
  · intro p ha1 ha2 hb1 hb2
    exact hall p ha1 ha2 hb1 (by omega)
  · intro p ha1 ha2 hb1 hb2
    exact hall p ha1 ha2 (by omega) (by omega)

/-- Guard-free proven-heap store soundness: when `is_guard_free_heap_store` returns `true`,
    `heap_has_code` is `false` and the store `[heap_base + off, heap_base + off + width)`
    lies strictly inside `[heap_base, heap_base + heap_size)`. -/
theorem guard_free_heap_store_sound
    (off width heap_base heap_size : Std.U64) (heap_has_code : Bool)
    (hres : guard.is_guard_free_heap_store off width heap_size heap_has_code = ok true) :
    heap_has_code = false ∧
    heap_base.val ≤ heap_base.val + off.val ∧
    heap_base.val + off.val + width.val ≤ heap_base.val + heap_size.val := by
  simp only [guard.is_guard_free_heap_store] at hres
  cases heap_has_code
  · simp only [Bool.false_eq_true, ↓reduceIte] at hres
    split at hres
    · rename_i hle
      have hsub : heap_size - width = ok ⟨heap_size.bv - width.bv⟩ := by
        simp only [HSub.hSub, UScalar.sub]
        have hlt : ¬(heap_size.val < width.val) := Nat.not_lt.mpr hle
        simp only [hlt, ↓reduceIte]
        congr 1
        apply uscalar_ext
        have hbv : width.bv ≤ heap_size.bv := by rw [BitVec.le_def]; exact hle
        apply BitVec.eq_of_toNat_eq
        dsimp only [UScalar.bv]
        rw [BitVec.toNat_ofNat]
        change (heap_size.val - width.val) % 2 ^ UScalarTy.U64.numBits = (heap_size.bv - width.bv).toNat
        rw [BitVec.toNat_sub_of_le hbv]
        have hbound : heap_size.val - width.val < 2 ^ UScalarTy.U64.numBits := by
          have hlt_hs : heap_size.val < 2 ^ UScalarTy.U64.numBits := heap_size.bv.isLt
          omega
        exact Nat.mod_eq_of_lt hbound
      rw [hsub, bind_ok] at hres
      have hoff : off ≤ (⟨heap_size.bv - width.bv⟩ : Std.U64) :=
        of_decide_eq_true (by simpa using hres)
      have hbv : width.bv ≤ heap_size.bv := by rw [BitVec.le_def]; exact hle
      have hle_nat : width.val ≤ heap_size.val := hle
      have hoff_nat : off.val ≤ heap_size.val - width.val := by
        change off.val ≤ (heap_size.bv - width.bv).toNat at hoff
        rw [BitVec.toNat_sub_of_le hbv] at hoff
        exact hoff
      exact ⟨rfl, by omega, by omega⟩
    · simp at hres
  · simp at hres

/-! ## 8. Loop-Invariant Guard Hoisting & Pointer-Loop Soundness -/

/-- Soundness of half-open interval disjointness `[lo, hi) ∩ [base, base + size) = ∅`. -/
theorem interval_disjoint_sound
    (lo hi base size : Std.U64)
    (hb_nw : base.val + size.val < 2 ^ 64)
    (hres : guard.interval_disjoint lo hi base size = ok true) :
    ∀ p : Nat, lo.val ≤ p → p < hi.val →
      base.val ≤ p → p < base.val + size.val → False := by
  simp only [guard.interval_disjoint, wrapping_add_u64_eq, bind_ok] at hres
  intro p hp1 hp2 hp3 hp4
  split at hres
  · rename_i hle
    have hle_nat : hi.val ≤ base.val := hle
    omega
  · have hge : lo ≥ (⟨base.bv + size.bv⟩ : Std.U64) :=
      of_decide_eq_true (by simpa using hres)
    have hge_nat : (base.bv + size.bv).toNat ≤ lo.val := hge
    have hsum : (base.bv + size.bv).toNat = base.val + size.val := by
      rw [BitVec.toNat_add]
      exact Nat.mod_eq_of_lt hb_nw
    omega

/-- When two 64-bit addresses differ by less than `2^63`, signed subtraction sign-bit
    `(p - q).msb` is bit-exact with unsigned comparison `p < q`. -/
theorem signed_sub_msb_iff_lt_of_small_span (p q : Std.U64)
    (h1 : p.val < q.val → q.val - p.val ≤ 2 ^ 63)
    (h2 : q.val ≤ p.val → p.val - q.val < 2 ^ 63) :
    (p.bv - q.bv).msb = true ↔ p.val < q.val := by
  cases p with | mk pbv =>
  cases q with | mk qbv =>
  dsimp only [UScalarTy.numBits] at pbv qbv
  have h1' : pbv.toNat < qbv.toNat → qbv.toNat - pbv.toNat ≤ 2 ^ 63 := h1
  have h2' : qbv.toNat ≤ pbv.toNat → pbv.toNat - qbv.toNat < 2 ^ 63 := h2
  rw [BitVec.msb_eq_toNat, decide_eq_true_eq]
  change (pbv - qbv).toNat ≥ 2 ^ 63 ↔ pbv.toNat < qbv.toNat
  rw [BitVec.toNat_sub]
  have hp : pbv.toNat < 2 ^ 64 := pbv.isLt
  have hq : qbv.toNat < 2 ^ 64 := qbv.isLt
  by_cases hlt : pbv.toNat < qbv.toNat
  · have hspan := h1' hlt
    have hmod : (2 ^ 64 - qbv.toNat + pbv.toNat) % 2 ^ 64 = 2 ^ 64 - (qbv.toNat - pbv.toNat) := by
      rw [Nat.mod_eq_of_lt (by omega)]; omega
    rw [hmod]
    constructor <;> intro _ <;> omega
  · have hge : qbv.toNat ≤ pbv.toNat := Nat.le_of_not_lt hlt
    have hspan := h2' hge
    have hmod : (2 ^ 64 - qbv.toNat + pbv.toNat) % 2 ^ 64 = pbv.toNat - qbv.toNat := by
      have heq : 2 ^ 64 - qbv.toNat + pbv.toNat = (pbv.toNat - qbv.toNat) + 2 ^ 64 := by omega
      rw [heq, Nat.add_mod_right, Nat.mod_eq_of_lt (by omega)]
    rw [hmod]
    constructor <;> intro _ <;> omega

private theorem u64_sub_ok_of_le (a b : Std.U64) (h : b.val ≤ a.val) :
    a - b = ok ⟨a.bv - b.bv⟩ := by
  simp only [HSub.hSub, UScalar.sub]
  have hlt : ¬(a.val < b.val) := Nat.not_lt.mpr h
  simp only [hlt, ↓reduceIte]
  apply congrArg ok
  apply uscalar_ext
  have hbv : b.bv ≤ a.bv := by rw [BitVec.le_def]; exact h
  apply BitVec.eq_of_toNat_eq
  dsimp only [UScalar.bv]
  rw [BitVec.toNat_ofNat]
  change (a.val - b.val) % 2 ^ UScalarTy.U64.numBits = (a.bv - b.bv).toNat
  rw [BitVec.toNat_sub_of_le hbv]
  have hlt_a : a.val < 2 ^ UScalarTy.U64.numBits := a.bv.isLt
  exact Nat.mod_eq_of_lt (by omega)

private theorem u64_add_ok_of_lt (a b : Std.U64) (h : a.val + b.val < 2 ^ 64) :
    a + b = ok ⟨a.bv + b.bv⟩ := by
  simp only [HAdd.hAdd, UScalar.add, UScalar.tryMk, UScalar.tryMkOpt, RustM.ofOption]
  have hchk : UScalar.check_bounds .U64 (Add.add a.val b.val) = true := by
    simp only [UScalar.check_bounds, UScalarTy.numBits, decide_eq_true_eq]
    exact h
  simp only [hchk, ↓reduceDIte]
  apply congrArg ok
  apply uscalar_ext
  apply BitVec.eq_of_toNat_eq
  dsimp only [UScalar.bv, UScalar.ofNatCore]
  change a.val + b.val = (a.bv + b.bv).toNat
  rw [BitVec.toNat_add]
  exact (Nat.mod_eq_of_lt h).symm

private theorem interval_disjoint_total (lo hi base size : Std.U64) :
    ∃ b : Bool, guard.interval_disjoint lo hi base size = ok b := by
  simp only [guard.interval_disjoint, wrapping_add_u64_eq, bind_ok]
  split
  · exact ⟨true, rfl⟩
  · exact ⟨_, rfl⟩

/-- Hoisted strided fill loop soundness (`mark_multiples` 4x unrolled fast path):
    when `strided_loop_guard` holds, every address in `[ptr0, end)` is disjoint from
    `VmCtx` and `code_arena`, `end + stride` does not overflow, and `ptr < end` unsigned
    matches Variant's signed `(ptr - end) < 0` on both loop continuation and exit! -/
theorem strided_loop_guard_sound
    (ptr0 end_ptr stride ctx_base code_base code_size : Std.U64)
    (heap_has_code : Bool)
    (hctx_nw : ctx_base.val + 2112 < 2 ^ 64)
    (hcode_nw : code_base.val + code_size.val < 2 ^ 64)
    (hres : guard.strided_loop_guard ptr0 end_ptr stride ctx_base code_base code_size heap_has_code = ok true) :
    heap_has_code = false ∧
    1 ≤ stride.val ∧ stride.val ≤ 1073741824 ∧
    ptr0.val < end_ptr.val ∧ end_ptr.val - ptr0.val ≤ 1073741824 ∧
    end_ptr.val + stride.val < 2 ^ 64 ∧
    (∀ p : Nat, ptr0.val ≤ p → p < end_ptr.val →
      ctx_base.val ≤ p → p < ctx_base.val + 2112 → False) ∧
    (∀ p : Nat, ptr0.val ≤ p → p < end_ptr.val →
      code_base.val ≤ p → p < code_base.val + code_size.val → False) ∧
    (∀ p : Std.U64, ptr0.val ≤ p.val → p.val < end_ptr.val + stride.val →
      ((p.bv - end_ptr.bv).msb = true ↔ p.val < end_ptr.val)) := by
  simp only [guard.strided_loop_guard, guard.MAX_HOIST_SPAN, guard.VMCTX_SIZE] at hres
  cases heap_has_code
  · simp only [Bool.false_eq_true, ↓reduceIte] at hres
    split at hres; swap; · simp at hres
    rename_i hs1
    split at hres; swap; · simp at hres
    rename_i hs2
    split at hres; swap; · simp at hres
    rename_i hpe
    have hpe_nat : ptr0.val < end_ptr.val := hpe
    rw [u64_sub_ok_of_le end_ptr ptr0 (Nat.le_of_lt hpe_nat), bind_ok] at hres
    split at hres; swap; · simp at hres
    rename_i hspan
    have hspan_nat : end_ptr.val - ptr0.val ≤ 1073741824 := by
      have hbv : ptr0.bv ≤ end_ptr.bv := by rw [BitVec.le_def]; exact Nat.le_of_lt hpe_nat
      have h1 : (end_ptr.bv - ptr0.bv).toNat ≤ (1073741824#u64).val := hspan
      rw [BitVec.toNat_sub_of_le hbv] at h1
      have hc : (1073741824#u64).val = 1073741824 := by decide
      change end_ptr.bv.toNat - ptr0.bv.toNat ≤ 1073741824
      omega
    rw [u64_sub_ok_of_le core.num.U64.MAX 1073741824#u64 (by decide), bind_ok] at hres
    split at hres; swap; · simp at hres
    rename_i hend_max
    have hend_nat : end_ptr.val ≤ 18446744072635809791 := by
      have h1 : end_ptr.val ≤ (⟨core.num.U64.MAX.bv - U64.bv 1073741824#u64⟩ : Std.U64).val := hend_max
      have h2 : (⟨core.num.U64.MAX.bv - U64.bv 1073741824#u64⟩ : Std.U64).val = 18446744072635809791 := by decide
      omega
    have hs1_nat : 1 ≤ stride.val := hs1
    have hs2_nat : stride.val ≤ 1073741824 := hs2
    rcases interval_disjoint_total ptr0 end_ptr ctx_base 2112#u64 with ⟨b, hctx_b⟩
    rw [hctx_b, bind_ok] at hres
    cases b
    · simp at hres
    · simp only [↓reduceIte] at hres
      have h2112 : (2112#u64).val = 2112 := by decide
      have hdisj_ctx := interval_disjoint_sound ptr0 end_ptr ctx_base 2112#u64 (by omega) hctx_b
      have hdisj_code := interval_disjoint_sound ptr0 end_ptr code_base code_size hcode_nw hres
      refine ⟨rfl, hs1_nat, hs2_nat, hpe_nat, hspan_nat, by omega, ?_, hdisj_code, ?_⟩
      · intro p hp1 hp2 hp3 hp4
        exact hdisj_ctx p hp1 hp2 hp3 (by omega)
      · intro p hp_lo hp_hi
        exact signed_sub_msb_iff_lt_of_small_span p end_ptr (by omega) (by omega)
  · simp at hres

/-- Hoisted two-pointer byte-swap loop soundness (`rev_prefix` register-promoted fast path):
    when `two_ptr_swap_guard` holds, every address in `[lo, hi]` is disjoint from
    `VmCtx` and `code_arena`, and for any `lo ≤ lo' ≤ hi' ≤ hi`, unsigned `lo' < hi'`
    is bit-exact with Variant's signed `(lo' - hi') < 0`. -/
theorem two_ptr_swap_guard_sound
    (lo hi ctx_base code_base code_size : Std.U64)
    (heap_has_code : Bool)
    (hctx_nw : ctx_base.val + 2112 < 2 ^ 64)
    (hcode_nw : code_base.val + code_size.val < 2 ^ 64)
    (hres : guard.two_ptr_swap_guard lo hi ctx_base code_base code_size heap_has_code = ok true) :
    heap_has_code = false ∧
    lo.val < hi.val ∧ hi.val - lo.val ≤ 1073741824 ∧
    (∀ p : Nat, lo.val ≤ p → p ≤ hi.val →
      ctx_base.val ≤ p → p < ctx_base.val + 2112 → False) ∧
    (∀ p : Nat, lo.val ≤ p → p ≤ hi.val →
      code_base.val ≤ p → p < code_base.val + code_size.val → False) ∧
    (∀ lo' hi' : Std.U64, lo.val ≤ lo'.val → lo'.val ≤ hi.val + 1 →
      lo.val ≤ hi'.val → hi'.val ≤ hi.val →
      ((lo'.bv - hi'.bv).msb = true ↔ lo'.val < hi'.val)) := by
  simp only [guard.two_ptr_swap_guard, guard.MAX_HOIST_SPAN, guard.VMCTX_SIZE] at hres
  cases heap_has_code
  · simp only [Bool.false_eq_true, ↓reduceIte] at hres
    split at hres; swap; · simp at hres
    rename_i hlh
    have hlh_nat : lo.val < hi.val := hlh
    rw [u64_sub_ok_of_le hi lo (Nat.le_of_lt hlh_nat), bind_ok] at hres
    split at hres; swap; · simp at hres
    rename_i hspan
    have hspan_nat : hi.val - lo.val ≤ 1073741824 := by
      have hbv : lo.bv ≤ hi.bv := by rw [BitVec.le_def]; exact Nat.le_of_lt hlh_nat
      have h1 : (hi.bv - lo.bv).toNat ≤ (1073741824#u64).val := hspan
      rw [BitVec.toNat_sub_of_le hbv] at h1
      have hc : (1073741824#u64).val = 1073741824 := by decide
      change hi.bv.toNat - lo.bv.toNat ≤ 1073741824
      omega
    split at hres; swap; · simp at hres
    rename_i hhi_lt
    have hhi_nat : hi.val < 2 ^ 64 - 1 := by
      have h1 : hi.val < core.num.U64.MAX.val := hhi_lt
      have hmax : core.num.U64.MAX.val = 2 ^ 64 - 1 := by decide
      omega
    have h1val : (1#u64).val = 1 := by decide
    have hhi_add_lt : hi.val + (1#u64).val < 2 ^ 64 := by omega
    rw [u64_add_ok_of_lt hi 1#u64 hhi_add_lt, bind_ok] at hres
    let hi1 : Std.U64 := ⟨hi.bv + U64.bv 1#u64⟩
    have hhi1_val : hi1.val = hi.val + 1 := by
      change (hi.bv + U64.bv 1#u64).toNat = hi.bv.toNat + 1
      rw [BitVec.toNat_add]
      have h1b : (U64.bv 1#u64).toNat = 1 := by decide
      rw [h1b]
      have hlt64 : hi.bv.toNat + 1 < 2 ^ 64 := by
        change hi.val + 1 < 2 ^ 64; omega
      exact Nat.mod_eq_of_lt hlt64
    rcases interval_disjoint_total lo hi1 ctx_base 2112#u64 with ⟨b, hctx_b⟩
    rw [hctx_b, bind_ok] at hres
    cases b
    · simp at hres
    · simp only [↓reduceIte] at hres
      have h2112 : (2112#u64).val = 2112 := by decide
      have hdisj_ctx := interval_disjoint_sound lo hi1 ctx_base 2112#u64 (by omega) hctx_b
      have hdisj_code := interval_disjoint_sound lo hi1 code_base code_size hcode_nw hres
      refine ⟨rfl, hlh_nat, hspan_nat, ?_, ?_, ?_⟩
      · intro p hp1 hp2 hp3 hp4
        exact hdisj_ctx p hp1 (by omega) hp3 (by omega)
      · intro p hp1 hp2 hp3 hp4
        exact hdisj_code p hp1 (by omega) hp3 hp4
      · intro lo' hi' h1 h2 h3 h4
        exact signed_sub_msb_iff_lt_of_small_span lo' hi' (by omega) (by omega)
  · simp at hres

/-! ## 10. Domain-Separated Store Model & Non-Aliasing VM Registers -/

/-- Pure data stores (`!`, `]`) require zero SMC/IVT guards under the domain-separated model. -/
theorem store_data_no_smc_guard :
    guard.store_requires_smc_guard .Data = ok false := by
  rfl

/-- Every non-data mutation primitive (`q`, `m`, `v`, `k`) explicitly requires an SMC/IVT guard. -/
theorem store_non_data_requires_guard (kind : guard.StoreKind) (hne : kind ≠ .Data) :
    guard.store_requires_smc_guard kind = ok true := by
  cases kind
  · exact absurd rfl hne
  · rfl
  · rfl
  · rfl
  · rfl

private lemma u8_and_15_lt (imm : Std.U8) : (imm &&& 15#u8).val < 16 := by
  cases imm with | mk bv =>
  dsimp only [UScalarTy.numBits] at bv
  change (bv &&& 15#8).toNat < 16
  have h : BitVec.ult (bv &&& 15#8) 16#8 = true := by bv_decide
  simpa [BitVec.ult] using h

/-- Immediate register index masking always yields a valid slot in `0..16`. -/
theorem reg_index_bounded (imm : Std.U8) :
    ∃ r : Std.U8, guard.reg_index imm = ok r ∧ r.val < 16 :=
  ⟨imm &&& 15#u8, rfl, u8_and_15_lt imm⟩

/-- Every VM register slot `ctx.regs[idx & 15]` maps strictly inside `[2112, 2240)`,
    8-byte aligned, and strictly disjoint from the `VmCtx` header + IVT region `[0, 2112)`. -/
theorem reg_ctx_offset_in_regs_region (idx : Std.U8) :
    ∃ off : Std.U64,
      guard.reg_ctx_offset idx = ok off ∧
      2112 ≤ off.val ∧
      off.val + 8 ≤ 2240 ∧
      off.val % 8 = 0 := by
  have hmask : (idx &&& 15#u8).val < 16 := u8_and_15_lt idx
  have hcast : (UScalar.cast .U64 (idx &&& 15#u8)).val = (idx &&& 15#u8).val := by
    cases idx with | mk bv =>
    dsimp only [UScalarTy.numBits] at bv
    change ((bv &&& 15#8).setWidth 64).toNat = (bv &&& 15#8).toNat
    rw [BitVec.toNat_setWidth]
    have hlt : (bv &&& 15#8).toNat < 2 ^ 64 := by
      have := (bv &&& 15#8).isLt; omega
    exact Nat.mod_eq_of_lt hlt
  have h8val : (8#u64).val = 8 := by decide
  have hmul_lt : (UScalar.cast .U64 (idx &&& 15#u8)).val * (8#u64).val < 2 ^ 64 := by
    rw [hcast, h8val]; omega
  have hmul_ok :
      (UScalar.cast .U64 (idx &&& 15#u8)) * 8#u64 =
      ok ⟨(UScalar.cast .U64 (idx &&& 15#u8)).bv * (8#u64).bv⟩ := by
    simp only [HMul.hMul, UScalar.mul, UScalar.tryMk, UScalar.tryMkOpt, RustM.ofOption]
    have hchk : UScalar.check_bounds .U64 (Mul.mul (UScalar.cast .U64 (idx &&& 15#u8)).val (8#u64).val) = true := by
      simp only [UScalar.check_bounds, UScalarTy.numBits, decide_eq_true_eq]
      exact hmul_lt
    simp only [hchk, ↓reduceDIte]
    apply congrArg ok
    apply uscalar_ext
    apply BitVec.eq_of_toNat_eq
    dsimp only [UScalar.bv, UScalar.ofNatCore]
    change (UScalar.cast .U64 (idx &&& 15#u8)).val * (8#u64).val =
           ((UScalar.cast .U64 (idx &&& 15#u8)).bv * (8#u64).bv).toNat
    rw [BitVec.toNat_mul]
    exact (Nat.mod_eq_of_lt hmul_lt).symm
  let prod : Std.U64 := ⟨(UScalar.cast .U64 (idx &&& 15#u8)).bv * (8#u64).bv⟩
  have hprod_val : prod.val = (idx &&& 15#u8).val * 8 := by
    change ((UScalar.cast .U64 (idx &&& 15#u8)).bv * (8#u64).bv).toNat = (idx &&& 15#u8).val * 8
    rw [BitVec.toNat_mul]
    change ((UScalar.cast .U64 (idx &&& 15#u8)).val * (8#u64).val) % 2 ^ 64 = (idx &&& 15#u8).val * 8
    rw [Nat.mod_eq_of_lt hmul_lt, hcast, h8val]
  have hbase_val : guard.VMCTX_REGS_OFFSET.val = 2112 := by
    unfold guard.VMCTX_REGS_OFFSET; decide
  have hadd_lt : guard.VMCTX_REGS_OFFSET.val + prod.val < 2 ^ 64 := by omega
  have hadd_ok := u64_add_ok_of_lt guard.VMCTX_REGS_OFFSET prod hadd_lt
  let off : Std.U64 := ⟨guard.VMCTX_REGS_OFFSET.bv + prod.bv⟩
  have hoff_val : off.val = 2112 + (idx &&& 15#u8).val * 8 := by
    change (guard.VMCTX_REGS_OFFSET.bv + prod.bv).toNat = 2112 + (idx &&& 15#u8).val * 8
    rw [BitVec.toNat_add]
    have hb : guard.VMCTX_REGS_OFFSET.bv.toNat = 2112 := by
      unfold guard.VMCTX_REGS_OFFSET; decide
    rw [hb, show prod.bv.toNat = (idx &&& 15#u8).val * 8 from hprod_val]
    exact Nat.mod_eq_of_lt (by omega)
  refine ⟨off, ?_, by omega, by omega, by omega⟩
  simp only [guard.reg_ctx_offset, lift, bind_ok, hmul_ok]
  exact hadd_ok

private lemma u8_and_3_cases (idx : Std.U8) :
    (idx &&& 3#u8) = 0#u8 ∨ (idx &&& 3#u8) = 1#u8 ∨
    (idx &&& 3#u8) = 2#u8 ∨ (idx &&& 3#u8) = 3#u8 := by
  cases idx with | mk bv =>
  dsimp only [UScalarTy.numBits] at bv
  have h : (bv &&& 3#8) = 0#8 ∨ (bv &&& 3#8) = 1#8 ∨ (bv &&& 3#8) = 2#8 ∨ (bv &&& 3#8) = 3#8 := by
    bv_decide
  rcases h with h | h | h | h
  · left; exact uscalar_ext h
  · right; left; exact uscalar_ext h
  · right; right; left; exact uscalar_ext h
  · right; right; right; exact uscalar_ext h

private lemma reg4_get_eq (r0 r1 r2 r3 : Std.U64) (idx : Std.U8) :
    semantics.reg4_get r0 r1 r2 r3 idx =
    ok (if idx &&& 3#u8 = 0#u8 then r0
        else if idx &&& 3#u8 = 1#u8 then r1
        else if idx &&& 3#u8 = 2#u8 then r2
        else r3) := by
  rcases u8_and_3_cases idx with h | h | h | h <;>
    (simp [semantics.reg4_get, lift, h, bind_ok]; rfl)

private lemma reg4_put_eq (r0 r1 r2 r3 val : Std.U64) (idx : Std.U8) :
    semantics.reg4_put r0 r1 r2 r3 idx val =
    ok (if idx &&& 3#u8 = 0#u8 then (val, r1, r2, r3)
        else if idx &&& 3#u8 = 1#u8 then (r0, val, r2, r3)
        else if idx &&& 3#u8 = 2#u8 then (r0, r1, val, r3)
        else (r0, r1, r2, val)) := by
  rcases u8_and_3_cases idx with h | h | h | h <;>
    (simp [semantics.reg4_put, lift, h, bind_ok]; rfl)

/-- Read-after-write on hardware-pinned VM registers `r0..r3`: writing `val` to `i` and reading `i` returns `val`. -/
theorem reg4_read_after_write (r0 r1 r2 r3 val : Std.U64) (idx : Std.U8) :
    (do let (a0, a1, a2, a3) ← semantics.reg4_put r0 r1 r2 r3 idx val
        semantics.reg4_get a0 a1 a2 a3 idx) = ok val := by
  rcases u8_and_3_cases idx with h | h | h | h <;>
    simp [reg4_put_eq, reg4_get_eq, h, bind_ok]

/-- Non-interference on hardware-pinned VM registers `r0..r3`: writing slot `i` never modifies any other slot `j`. -/
theorem reg4_non_interference (r0 r1 r2 r3 val : Std.U64) (i j : Std.U8)
    (hne : (i &&& 3#u8) ≠ (j &&& 3#u8)) :
    (do let (a0, a1, a2, a3) ← semantics.reg4_put r0 r1 r2 r3 i val
        semantics.reg4_get a0 a1 a2 a3 j) = semantics.reg4_get r0 r1 r2 r3 j := by
  rcases u8_and_3_cases i with hi | hi | hi | hi <;>
  rcases u8_and_3_cases j with hj | hj | hj | hj <;>
    first
    | (rw [hi, hj] at hne; exact absurd rfl hne)
    | simp [reg4_put_eq, reg4_get_eq, hi, hj, bind_ok]

/-- Fused JIT peephole `r i # k + w i` (`add hw_reg, k`) is bit-exact with Variant's `eval_add_from_sub`. -/
theorem reg4_add_imm_equiv (r0 r1 r2 r3 k : Std.U64) (idx : Std.U8) :
    (do let cur ← semantics.reg4_get r0 r1 r2 r3 idx
        let sum ← alu.eval_add_from_sub cur k
        semantics.reg4_put r0 r1 r2 r3 idx sum) =
    semantics.reg4_add_imm r0 r1 r2 r3 idx k := by
  rcases u8_and_3_cases idx with h | h | h | h <;>
    simp only [semantics.reg4_add_imm, semantics.reg4_get, semantics.reg4_put,
          eval_add_from_sub_eq, wrapping_add_u64_eq, lift, h, bind_ok]

/-- Fused JIT peephole `r i # k - w i` (`sub hw_reg, k`) is bit-exact with Variant's `eval_sub`. -/
theorem reg4_sub_imm_equiv (r0 r1 r2 r3 k : Std.U64) (idx : Std.U8) :
    (do let cur ← semantics.reg4_get r0 r1 r2 r3 idx
        let diff ← alu.eval_sub cur k
        semantics.reg4_put r0 r1 r2 r3 idx diff) =
    semantics.reg4_sub_imm r0 r1 r2 r3 idx k := by
  rcases u8_and_3_cases idx with h | h | h | h <;>
    simp only [semantics.reg4_sub_imm, semantics.reg4_get, semantics.reg4_put,
          eval_sub_eq, wrapping_sub_u64_eq, lift, h, bind_ok]

/-! ## 10. Block-Vector Primitive (`PRIM_VEC` / `V`) Semantics & Dimension Packing -/

/-- `PRIM_VEC` (27) is a valid built-in VM primitive (`< PRIM_LIMIT = 32`). -/
theorem prim_vec_is_primitive :
    is_primitive_entry PRIM_VEC = ok true := by
  unfold is_primitive_entry PRIM_VEC PRIM_LIMIT
  apply congrArg ok
  decide

/-- Square GEMM encoding: any `n < 2^20` decodes to `(n, n, n)`. -/
theorem decode_gemm_dims_square (n : Std.U64) (hn : n.val < 1048576) :
    guard.decode_gemm_dims n = ok (n, n, n) := by
  have hlim : guard.GEMM_SQUARE_LIMIT = ok 1048576#u64 := by
    unfold guard.GEMM_SQUARE_LIMIT; rfl
  have hlt : n < 1048576#u64 := by
    change n.val < (1048576#u64).val
    have : (1048576#u64).val = 1048576 := by decide
    omega
  simp only [guard.decode_gemm_dims, hlim, bind_ok, hlt, ↓reduceIte]

/-- Rectangular GEMM decoding always returns 20-bit bounded dimensions `(m, n, k)` each `< 2^20`. -/
theorem decode_gemm_dims_bounded (packed : Std.U64) :
    ∃ m n k : Std.U64,
      guard.decode_gemm_dims packed = ok (m, n, k) ∧
      m.val < 1048576 ∧ n.val < 1048576 ∧ k.val < 1048576 := by
  have hlim : guard.GEMM_SQUARE_LIMIT = ok 1048576#u64 := by
    unfold guard.GEMM_SQUARE_LIMIT; rfl
  have hmask : guard.GEMM_DIM_MASK = 1048575#u64 := by
    unfold guard.GEMM_DIM_MASK; rfl
  by_cases hlt : packed.val < 1048576
  · refine ⟨packed, packed, packed, ?_, hlt, hlt, hlt⟩
    exact decode_gemm_dims_square packed hlt
  · have hnlt : ¬(packed < 1048576#u64) := by
      change ¬(packed.val < (1048576#u64).val)
      have : (1048576#u64).val = 1048576 := by decide
      omega
    have hshr20 : (packed >>> 20#i32) = ok (⟨packed.bv >>> (20 : Nat)⟩ : Std.U64) := by
      rfl
    have hshr40 : (packed >>> 40#i32) = ok (⟨packed.bv >>> (40 : Nat)⟩ : Std.U64) := by
      rfl
    let m : Std.U64 := packed &&& 1048575#u64
    let n : Std.U64 := (⟨packed.bv >>> (20 : Nat)⟩ : Std.U64) &&& 1048575#u64
    let k : Std.U64 := (⟨packed.bv >>> (40 : Nat)⟩ : Std.U64) &&& 1048575#u64
    have hbound : ∀ x : Std.U64, (x &&& 1048575#u64).val < 1048576 := by
      intro x
      cases x with | mk xbv =>
      dsimp only [UScalarTy.numBits] at xbv
      change (xbv &&& 1048575#64).toNat < 1048576
      have hb : (xbv &&& 1048575#64) < 1048576#64 := by bv_decide
      exact hb
    refine ⟨m, n, k, ?_, hbound _, hbound _, hbound _⟩
    simp only [guard.decode_gemm_dims, hlim, hmask, bind_ok, hnlt, ↓reduceIte, lift, hshr20, hshr40]
    rfl

/-- Element byte width classification is exact under the widened 5-bit `VEC_MODE_MASK = 0x1F`
    and GEMM flags `ZERO_C (0x20) | TRANS_A (0x40) | TRANS_B (0x80)`:
    `f64` ops (`0..=5`, `10..=11`, `18..=19`, and `6 | gemm_flags`) -> `8`,
    `f32` ops (`7..=8`, `12..=17`, `20..=21`, and `9 | gemm_flags`) -> `4`,
    and `vec_is_valid_op op = ok true` holds iff `vec_elem_bytes op` returns `8` or `4`. -/
theorem vec_elem_bytes_valid_spec (op : Std.U64) :
    (guard.vec_elem_bytes op = ok 8#u64 ∨
     guard.vec_elem_bytes op = ok 4#u64 ∨
     guard.vec_elem_bytes op = ok 0#u64) ∧
    (guard.vec_is_valid_op op = ok true ↔ guard.vec_elem_bytes op ≠ ok 0#u64) := by
  have hmask : guard.VEC_CLEAR_GEMM_FLAGS = 18446744073709551391#u64 := by
    simp [guard.VEC_CLEAR_GEMM_FLAGS]
  simp only [guard.vec_elem_bytes, guard.vec_is_valid_op, hmask, lift, bind_ok]
  by_cases hc5 : op ≤ 5#u64
  · simp [hc5]
  · by_cases hc10 : op = 10#u64
    · simp [hc10]
    · by_cases hc11 : op = 11#u64
      · simp [hc11]
      · by_cases hc18 : op = 18#u64
        · simp [hc18]
        · by_cases hc19 : op = 19#u64
          · simp [hc19]
          · by_cases hb6 : (op &&& 18446744073709551391#u64) = 6#u64
            · simp [hc5, hc10, hc11, hc18, hc19, hb6]
            · by_cases hc7 : op = 7#u64
              · simp [hc7]
              · by_cases hc8 : op = 8#u64
                · simp [hc8]
                · by_cases hc20 : op = 20#u64
                  · simp [hc20]
                  · by_cases hc21 : op = 21#u64
                    · simp [hc21]
                    · by_cases hc12 : op ≥ 12#u64
                      · by_cases hc17 : op ≤ 17#u64
                        · simp [hc5, hc10, hc11, hc18, hc19, hb6, hc7, hc8, hc12, hc17]
                        · by_cases hb9 : (op &&& 18446744073709551391#u64) = 9#u64
                          · simp [hc5, hc10, hc11, hc18, hc19, hc7, hc8, hc20, hc21, hc12, hc17, hb9]
                          · simp [hc5, hc10, hc11, hc18, hc19, hb6, hc7, hc8, hc20, hc21, hc12, hc17, hb9]
                      · by_cases hb9 : (op &&& 18446744073709551391#u64) = 9#u64
                        · simp [hc5, hc10, hc11, hc18, hc19, hc7, hc8, hc20, hc21, hc12, hb9]
                        · simp [hc5, hc10, hc11, hc18, hc19, hb6, hc7, hc8, hc20, hc21, hc12, hb9]

/-! ## 12. Pure-Return `fast_block` Calling-Convention & Trampoline-Exit Gate -/

/-- Under `CallAbi.GuestSynced`, unwinding `RSP = tramp_rsp` via a trampoline exit preserves
    `d + 1` guest `rstack` (`R14`) frames, whereas under `CallAbi.FastNativeOnly` (`fast_ret`)
    guest `R14` remains at `d` (losing the callee's return frame). -/
theorem fast_native_trampoline_unwind_loses_frame (d : Std.U64) (hd : d.val + 1 < 2 ^ 64) :
    (∃ g : Std.U64,
      guard.rstack_depth_after_trampoline_unwind guard.CallAbi.GuestSynced d = ok g ∧
      g.val = d.val + 1) ∧
    guard.rstack_depth_after_trampoline_unwind guard.CallAbi.FastNativeOnly d = ok d := by
  constructor
  · simp only [guard.rstack_depth_after_trampoline_unwind, wrapping_add_u64_eq]
    refine ⟨_, rfl, ?_⟩
    change (d.bv + U64.bv 1#u64).toNat = d.val + 1
    rw [BitVec.toNat_add]
    have h1 : (U64.bv 1#u64).toNat = 1 := by decide
    rw [h1]
    exact Nat.mod_eq_of_lt hd
  · rfl

/-- Only `NativeRet` and `TerminalUnderflow` are valid exits inside a `FastNativeOnly` block;
    `TrampolineResume` is rejected. -/
theorem fast_block_valid_exit_forbids_trampoline_resume (exit : guard.BlockExitKind) :
    guard.is_valid_fast_block_exit exit = ok true ↔
      exit ≠ guard.BlockExitKind.TrampolineResume := by
  cases exit <;> simp [guard.is_valid_fast_block_exit]

/-- Soundness of the unified `can_compile_fast_block` gate used by `src/jit.rs`:
    `can_compile_fast_block` succeeds if and only if the compiled body emitted zero inline
    trampoline-resume exits (`has_tramp_exit = false`) and zero non-underflow cold stubs
    (`has_non_underflow_cold_stub = false`). -/
theorem can_compile_fast_block_sound (has_tramp_exit has_non_underflow_cold_stub : Bool) :
    guard.can_compile_fast_block has_tramp_exit has_non_underflow_cold_stub = ok true ↔
      (has_tramp_exit = false ∧ has_non_underflow_cold_stub = false) := by
  cases has_tramp_exit <;> cases has_non_underflow_cold_stub <;> simp [guard.can_compile_fast_block]

/-- Soundness of post-call `tos_in_rbp` caller state after invoking or inlining a
    `CallAbi.FastNativeOnly` (`fast_block`) callee: regardless of `callee_tos_in_rbp_in`
    (including 0-arg getters where `tos_in_rbp_in = false` and `tos_in_rbp_out = true`),
    the caller's `tos_in_rbp` state equals `callee_tos_in_rbp_out`. -/
theorem after_fast_call_tos_in_rbp_sound (callee_in callee_out : Bool) :
    guard.after_fast_call_tos_in_rbp callee_in callee_out = ok callee_out := by
  cases callee_in <;> cases callee_out <;> rfl

/-! ## 13. Core 64-Bit Multiply (`PRIM_MUL = 28`) & Total Unsigned Div/Mod (`PRIM_UDIVMOD = 29`) -/

/-- `eval_mul` (`PRIM_MUL = 28`, `*`) implements exact 64-bit wrapping multiplication (`BitVec.mul`),
    is commutative, and distributes over Variant's `# 0 x - -` addition (`eval_add_from_sub`). -/
theorem eval_mul_comm_distrib_spec (a b c : Std.U64) :
    alu.eval_mul a b = ok (⟨a.bv * b.bv⟩ : Std.U64) ∧
    alu.eval_mul a b = alu.eval_mul b a ∧
    (do
      let s ← alu.eval_add_from_sub b c
      alu.eval_mul a s) =
    (do
      let ab ← alu.eval_mul a b
      let ac ← alu.eval_mul a c
      alu.eval_add_from_sub ab ac) := by
  cases a with | mk abv =>
  cases b with | mk bbv =>
  cases c with | mk cbv =>
  dsimp only [UScalarTy.numBits] at abv bbv cbv
  simp only [alu.eval_mul, alu.eval_add_from_sub, alu.eval_sub, wrapping_mul_u64_eq,
             wrapping_sub_u64_eq, bind_ok]
  refine ⟨trivial, ?_, ?_⟩
  · apply congrArg ok
    apply uscalar_ext
    exact BitVec.mul_comm abv bbv
  · simp
    exact BitVec.mul_add

/-- `eval_udivmod` (`PRIM_UDIVMOD = 29`, `/`) is total over all `64`-bit inputs (including `b = 0`),
    agrees bit-for-bit with total 64-bit `BitVec` unsigned quotient and remainder (`a.bv / b.bv`,
    `a.bv % b.bv`), and satisfies the unconditional Euclidean division identity
    `q * b + r = a` (plus `r < b` whenever `b ≠ 0`). -/
theorem eval_udivmod_euclidean_spec (a b : Std.U64) :
    alu.eval_udivmod a b = ok ((⟨a.bv / b.bv⟩ : Std.U64), (⟨a.bv % b.bv⟩ : Std.U64)) ∧
    ((a.bv / b.bv) * b.bv + (a.bv % b.bv) = a.bv) ∧
    (b ≠ 0#u64 → (a.bv % b.bv) < b.bv) := by
  cases a with | mk abv =>
  cases b with | mk bbv =>
  dsimp only [UScalarTy.numBits] at abv bbv
  have heucl_nat : (abv.toNat / bbv.toNat) * bbv.toNat + abv.toNat % bbv.toNat = abv.toNat := by
    rw [Nat.mul_comm]
    exact Nat.div_add_mod abv.toNat bbv.toNat
  constructor
  · simp only [alu.eval_udivmod]
    by_cases h0 : (⟨bbv⟩ : Std.U64) = 0#u64
    · have hbv0 : bbv = 0#64 := by
        have := congrArg UScalar.bv h0
        simpa using this
      subst hbv0
      have hq0 : abv / 0#64 = 0#64 := by
        apply BitVec.eq_of_toNat_eq
        simp
      have hr0 : abv % 0#64 = abv := by
        apply BitVec.eq_of_toNat_eq
        simp
      rw [hq0, hr0]
      rfl
    · simp only [h0, ↓reduceIte]
      have hne : (bbv != 0#64) = true := by
        apply bne_iff_ne.mpr
        intro hc; apply h0; subst hc; rfl
      have hdiv : (⟨abv⟩ : Std.U64) / (⟨bbv⟩ : Std.U64) = ok (⟨abv / bbv⟩ : Std.U64) := by
        change (if bbv != 0#64 then ok (⟨BitVec.udiv abv bbv⟩ : Std.U64) else fail panic) =
          ok (⟨abv / bbv⟩ : Std.U64)
        rw [hne]; rfl
      have hrem : (⟨abv⟩ : Std.U64) % (⟨bbv⟩ : Std.U64) = ok (⟨abv % bbv⟩ : Std.U64) := by
        change (if bbv != 0#64 then ok (⟨BitVec.umod abv bbv⟩ : Std.U64) else fail panic) =
          ok (⟨abv % bbv⟩ : Std.U64)
        rw [hne]; rfl
      rw [hdiv, bind_ok, hrem, bind_ok]
  · constructor
    · apply BitVec.eq_of_toNat_eq
      change ((abv / bbv) * bbv + (abv % bbv)).toNat = abv.toNat
      rw [BitVec.toNat_add, BitVec.toNat_mul, BitVec.toNat_udiv, BitVec.toNat_umod]
      rw [Nat.mod_add_mod, heucl_nat]
      exact Nat.mod_eq_of_lt abv.isLt
    · intro hne
      have hpos : 0 < bbv.toNat := by
        apply Nat.pos_of_ne_zero
        intro hz
        apply hne
        apply uscalar_ext
        apply BitVec.eq_of_toNat_eq
        simpa using hz
      rw [BitVec.lt_def, BitVec.toNat_umod]
      exact Nat.mod_lt abv.toNat hpos

/-! ## 14. Core 32-Bit Load/Store (`PRIM_LOAD32 = 30`, `PRIM_STORE32 = 31`) Semantics -/

/-- `PRIM_LOAD32` (`|`, 30) and `PRIM_STORE32` (`=`, 31) claim the final two built-in
    VM primitive slots strictly below `PRIM_LIMIT = 32`. -/
theorem prim_load32_store32_are_primitives :
    is_primitive_entry PRIM_LOAD32 = ok true ∧
    is_primitive_entry PRIM_STORE32 = ok true := by
  unfold is_primitive_entry PRIM_LOAD32 PRIM_STORE32 PRIM_LIMIT
  constructor <;> (apply congrArg ok; decide)

/-- `eval_u32_zero_ext` models 32-bit store truncation (`=`) composed with 32-bit zero-extending
    load (`|` / x86-64 `mov ebp, [rax]`): it agrees bit-for-bit with `(val.bv.setWidth 32).zeroExtend 64`,
    bounds the result strictly below `2^32`, and is idempotent. -/
theorem eval_u32_zero_ext_idempotent_bounds_spec (val : Std.U64) :
    alu.eval_u32_zero_ext val = ok (⟨(val.bv.setWidth 32).zeroExtend 64⟩ : Std.U64) ∧
    ((val.bv.setWidth 32).zeroExtend 64).toNat < 2 ^ 32 ∧
    (do
      let x ← alu.eval_u32_zero_ext val
      alu.eval_u32_zero_ext x) = alu.eval_u32_zero_ext val := by
  cases val with | mk vbv =>
  dsimp only [UScalarTy.numBits] at vbv
  simp only [alu.eval_u32_zero_ext, bind_ok]
  refine ⟨?_, ?_, ?_⟩
  · apply congrArg ok
    apply uscalar_ext
    change vbv &&& 4294967295#64 = (vbv.setWidth 32).zeroExtend 64
    bv_decide
  · have hlt : (vbv.setWidth 32).zeroExtend 64 < 4294967296#64 := by bv_decide
    rw [BitVec.lt_def] at hlt
    exact hlt
  · apply congrArg ok
    apply uscalar_ext
    change (vbv &&& 4294967295#64) &&& 4294967295#64 = vbv &&& 4294967295#64
    bv_decide

/-! ## 15. Proof-Carrying Bytecode (`.vpcc`) Load-Time Checker Kernel Soundness -/

/-- Domain #1 (Stack-height balance): whenever `check_stack_step` succeeds, `pop_count ≤ depth`
    (zero underflow), `max_depth ≤ 8192`, and `apply_stack_step` produces the exact natural-number
    depth `depth - pop_count + push_count ≤ max_depth` with zero 64-bit wraparound. -/
theorem pcc_stack_step_sound (depth pop_count push_count max_depth : Std.U64)
    (h : pcc.check_stack_step depth pop_count push_count max_depth = ok true) :
    pop_count.val ≤ depth.val ∧
    depth.val ≤ max_depth.val ∧
    max_depth.val ≤ 8192 ∧
    ∃ next : Std.U64,
      pcc.apply_stack_step depth pop_count push_count = ok next ∧
      next.val = depth.val - pop_count.val + push_count.val ∧
      next.val ≤ max_depth.val := by
  simp only [pcc.check_stack_step, pcc.PCC_MAX_STACK_DEPTH] at h
  split at h; swap; · simp at h
  rename_i hmax
  split at h; swap; · simp at h
  rename_i hdm
  split at h; swap; · simp at h
  rename_i hpop
  have hmax_nat : max_depth.val ≤ 8192 := by
    have h1 : max_depth.val ≤ (8192#u64).val := hmax
    have h2 : (8192#u64).val = 8192 := by decide
    omega
  have hdm_nat : depth.val ≤ max_depth.val := hdm
  have hpop_nat : pop_count.val ≤ depth.val := hpop
  rw [u64_sub_ok_of_le depth pop_count hpop_nat, bind_ok] at h
  have hrem_val : (⟨depth.bv - pop_count.bv⟩ : Std.U64).val = depth.val - pop_count.val := by
    have hbv : pop_count.bv ≤ depth.bv := by rw [BitVec.le_def]; exact hpop_nat
    change (depth.bv - pop_count.bv).toNat = depth.val - pop_count.val
    rw [BitVec.toNat_sub_of_le hbv]
    rfl
  have hrem_le : (⟨depth.bv - pop_count.bv⟩ : Std.U64).val ≤ max_depth.val := by omega
  rw [u64_sub_ok_of_le max_depth ⟨depth.bv - pop_count.bv⟩ hrem_le, bind_ok] at h
  have hpush_le : push_count ≤ (⟨max_depth.bv - (depth.bv - pop_count.bv)⟩ : Std.U64) :=
    of_decide_eq_true (by simpa using h)
  have hcap_val : (⟨max_depth.bv - (depth.bv - pop_count.bv)⟩ : Std.U64).val =
      max_depth.val - (depth.val - pop_count.val) := by
    have hbv : (depth.bv - pop_count.bv) ≤ max_depth.bv := by
      rw [BitVec.le_def]
      exact hrem_le
    change (max_depth.bv - (depth.bv - pop_count.bv)).toNat = max_depth.val - (depth.val - pop_count.val)
    rw [BitVec.toNat_sub_of_le hbv]
    exact congrArg (max_depth.val - ·) hrem_val
  have hpush_nat : push_count.val ≤ max_depth.val - (depth.val - pop_count.val) := by
    have h1 : push_count.val ≤ (⟨max_depth.bv - (depth.bv - pop_count.bv)⟩ : Std.U64).val := hpush_le
    omega
  have hpc_bv : push_count.bv.toNat = push_count.val := rfl
  refine ⟨hpop_nat, hdm_nat, hmax_nat, ⟨(depth.bv - pop_count.bv) + push_count.bv⟩, ?_, ?_, ?_⟩
  · simp [pcc.apply_stack_step, wrapping_sub_u64_eq, wrapping_add_u64_eq]
  · change ((depth.bv - pop_count.bv) + push_count.bv).toNat = depth.val - pop_count.val + push_count.val
    rw [BitVec.toNat_add]
    have heq : (depth.bv - pop_count.bv).toNat = depth.val - pop_count.val := hrem_val
    rw [heq, hpc_bv]
    exact Nat.mod_eq_of_lt (by omega)
  · change ((depth.bv - pop_count.bv) + push_count.bv).toNat ≤ max_depth.val
    rw [BitVec.toNat_add]
    have heq : (depth.bv - pop_count.bv).toNat = depth.val - pop_count.val := hrem_val
    rw [heq, hpc_bv, Nat.mod_eq_of_lt (by omega)]
    omega

/-- Domain #2 (Value-representation / tag safety): `Uninit` is rejected under every expected
    tag, and `F32Bits`, `F64Bits`, `DataPtr`, and `CodePtr` cannot masquerade as one another. -/
theorem pcc_val_tag_separation_sound (expected : pcc.ValTag) :
    pcc.val_tag_compat .Uninit expected = ok false ∧
    pcc.val_tag_compat .F32Bits .F64Bits = ok false ∧
    pcc.val_tag_compat .F64Bits .F32Bits = ok false ∧
    pcc.val_tag_compat .DataPtr .CodePtr = ok false ∧
    pcc.val_tag_compat .CodePtr .DataPtr = ok false ∧
    pcc.val_tag_compat .Int64 .DataPtr = ok false ∧
    pcc.val_tag_compat .Int64 .BoolMask = ok false := by
  refine ⟨?_, rfl, rfl, rfl, rfl, rfl, rfl⟩
  cases expected <;> simp [pcc.val_tag_compat]

/-- Domain #3 (Control-flow well-formedness): jump target validation succeeds iff the target
    lands on a decoded instruction boundary strictly within `[0, code_len)`. -/
theorem pcc_jump_target_valid_sound (target_pc code_len : Std.U64) (is_insn_boundary : Bool) :
    pcc.check_jump_target_valid target_pc code_len is_insn_boundary = ok true ↔
      (is_insn_boundary = true ∧ target_pc.val < code_len.val) := by
  unfold pcc.check_jump_target_valid
  cases is_insn_boundary
  · simp
  · constructor
    · intro h
      have hlt : target_pc < code_len := of_decide_eq_true (by simpa using h)
      exact ⟨rfl, hlt⟩
    · rintro ⟨_, hlt⟩
      have hlt' : target_pc < code_len := hlt
      simpa using decide_eq_true hlt'

private theorem u16_shl_masked_ok (reg_idx : Std.U8) :
    1#u16 <<< (UScalar.cast .U32 (reg_idx &&& 15#u8)) =
      ok (⟨1#16 <<< (reg_idx.bv &&& 15#8).toNat⟩ : Std.U16) := by
  cases reg_idx with | mk rbv =>
  dsimp only [UScalarTy.numBits] at rbv
  simp only [HShiftLeft.hShiftLeft, UScalar.shiftLeft_UScalar, UScalar.shiftLeft]
  have hlt : (UScalar.cast .U32 ((⟨rbv⟩ : Std.U8) &&& 15#u8)).val < UScalarTy.U16.numBits := by
    change ((rbv &&& 15#8).zeroExtend 32).toNat < 16
    have hbv : (rbv &&& 15#8).zeroExtend 32 < 16#32 := by bv_decide
    rw [BitVec.lt_def] at hbv
    exact hbv
  simp only [hlt, ↓reduceIte]
  apply congrArg ok
  apply uscalar_ext
  change 1#16 <<< ((rbv &&& 15#8).zeroExtend 32).toNat = 1#16 <<< (rbv &&& 15#8).toNat
  rw [toNat_zeroExtend_u8_32]

/-- Domain #3 (Initialized registers before use): writing `reg_idx` guarantees subsequent reads
    of `reg_idx` pass `check_reg_init_read`, and CFG join (`merge_reg_init_masks`) passes iff
    the register is initialized on BOTH incoming branches. -/
theorem pcc_reg_init_read_after_write_and_merge_sound
    (init_mask mask_a mask_b : Std.U16) (reg_idx : Std.U8) :
    (do
      let m' ← pcc.apply_reg_write init_mask reg_idx
      pcc.check_reg_init_read m' reg_idx) = ok true ∧
    ((do
      let m ← pcc.merge_reg_init_masks mask_a mask_b
      pcc.check_reg_init_read m reg_idx) = ok true ↔
      (pcc.check_reg_init_read mask_a reg_idx = ok true ∧
       pcc.check_reg_init_read mask_b reg_idx = ok true)) := by
  have hshl := u16_shl_masked_ok reg_idx
  cases init_mask with | mk mbv =>
  cases mask_a with | mk abv =>
  cases mask_b with | mk bbv =>
  cases reg_idx with | mk rbv =>
  dsimp only [UScalarTy.numBits] at mbv abv bbv rbv
  simp only [pcc.apply_reg_write, pcc.check_reg_init_read, pcc.merge_reg_init_masks,
    lift, hshl, bind_ok]
  have uscalar_and_bv : ∀ x y : BitVec 16,
      ((⟨x⟩ : Std.U16) &&& (⟨y⟩ : Std.U16)) = (⟨x &&& y⟩ : Std.U16) := by
    intro x y; rfl
  have uscalar_or_bv : ∀ x y : BitVec 16,
      ((⟨x⟩ : Std.U16) ||| (⟨y⟩ : Std.U16)) = (⟨x ||| y⟩ : Std.U16) := by
    intro x y; rfl
  have uscalar_bne_zero : ∀ x : BitVec 16,
      (((⟨x⟩ : Std.U16) != 0#u16) = true) ↔ ((x != 0#16) = true) := by
    intro x
    simp only [bne_iff_ne]
    constructor
    · intro h hc; apply h; subst hc; rfl
    · intro h hc; apply h; exact congrArg UScalar.bv hc
  have hshift_bv : 1#16 <<< (rbv &&& 15#8).toNat = 1#16 <<< (rbv &&& 15#8) := by
    rw [← BitVec.shiftLeft_eq']
  simp only [ok.injEq, uscalar_and_bv, uscalar_or_bv, uscalar_bne_zero, hshift_bv]
  constructor
  · bv_decide
  · bv_decide

/-- Domains #4, #5, #6, #7 (Local layout, slice bounds, no-wrap arithmetic, live Data domain):
    whenever `check_data_region_access` returns `true`, the region is `Live`, belongs strictly
    to `RegionDomain.Data`, and `off_hi + access_bytes ≤ region_size < 2^64` (zero wraparound). -/
theorem pcc_data_region_access_sound
    (state : pcc.RegionState) (domain : pcc.RegionDomain)
    (region_size off_hi access_bytes : Std.U64)
    (h : pcc.check_data_region_access state domain region_size off_hi access_bytes = ok true) :
    state = .Live ∧
    domain = .Data ∧
    off_hi.val + access_bytes.val ≤ region_size.val ∧
    off_hi.val + access_bytes.val < 2 ^ 64 := by
  unfold pcc.check_data_region_access at h
  cases state <;> simp only [bind_ok, ↓reduceIte, ok.injEq, Bool.false_eq_true] at h
  cases domain <;> simp only [bind_ok, ↓reduceIte, ok.injEq, Bool.false_eq_true] at h
  split at h; swap; · simp at h
  rename_i hab
  have hab_nat : access_bytes.val ≤ region_size.val := hab
  rw [u64_sub_ok_of_le region_size access_bytes hab_nat, bind_ok] at h
  have hoff : off_hi ≤ (⟨region_size.bv - access_bytes.bv⟩ : Std.U64) :=
    of_decide_eq_true (by simpa using h)
  have hsub_val : (⟨region_size.bv - access_bytes.bv⟩ : Std.U64).val =
      region_size.val - access_bytes.val := by
    have hbv : access_bytes.bv ≤ region_size.bv := by rw [BitVec.le_def]; exact hab_nat
    change (region_size.bv - access_bytes.bv).toNat = region_size.val - access_bytes.val
    rw [BitVec.toNat_sub_of_le hbv]
    rfl
  have hoff_nat : off_hi.val ≤ region_size.val - access_bytes.val := by
    have h1 : off_hi.val ≤ (⟨region_size.bv - access_bytes.bv⟩ : Std.U64).val := hoff
    omega
  have hrs_lt : region_size.val < 2 ^ 64 := region_size.bv.isLt
  exact ⟨rfl, rfl, by omega, by omega⟩

/-- Domain #7 (Linear region `munmap` / `# 4 ~` safety):
    `check_region_free` requires a `Live` `Data` region freed at exact base offset `0` with
    `free_size = alloc_size > 0`, and once transitioned via `apply_region_free`, BOTH subsequent
    memory accesses (`UAF`) AND subsequent `free` calls (`double-free`) are unconditionally rejected. -/
theorem pcc_region_free_prevents_uaf_and_double_free_sound
    (state : pcc.RegionState) (domain : pcc.RegionDomain)
    (alloc_size free_off free_size : Std.U64)
    (h : pcc.check_region_free state domain alloc_size free_off free_size = ok true) :
    state = .Live ∧
    domain = .Data ∧
    0 < alloc_size.val ∧
    free_off.val = 0 ∧
    free_size = alloc_size ∧
    (∀ (d : pcc.RegionDomain) (sz off bytes : Std.U64),
      (do
        let freed ← pcc.apply_region_free
        pcc.check_data_region_access freed d sz off bytes) = ok false) ∧
    (∀ (d : pcc.RegionDomain) (sz foff fsz : Std.U64),
      (do
        let freed ← pcc.apply_region_free
        pcc.check_region_free freed d sz foff fsz) = ok false) := by
  unfold pcc.check_region_free at h
  cases state <;> simp only [bind_ok, ↓reduceIte, ok.injEq, Bool.false_eq_true] at h
  cases domain <;> simp only [bind_ok, ↓reduceIte, ok.injEq, Bool.false_eq_true] at h
  split at h; swap; · simp at h
  rename_i hpos
  split at h; swap; · simp at h
  rename_i hoff0
  have hfsz : free_size = alloc_size := of_decide_eq_true (by simpa using h)
  have hpos_nat : 0 < alloc_size.val := hpos
  have hoff_nat : free_off.val = 0 := by rw [hoff0]; rfl
  refine ⟨rfl, rfl, hpos_nat, hoff_nat, hfsz, ?_, ?_⟩
  · intro d sz off bytes
    simp [pcc.apply_region_free, pcc.check_data_region_access]
  · intro d sz foff fsz
    simp [pcc.apply_region_free, pcc.check_region_free]

/-- Domain #8 (Termination ranking step): `check_ranking_decrease` holds iff `next_rank < prev_rank`
    in the well-founded natural-number order `(Nat, <)`. -/
theorem pcc_ranking_decrease_well_founded_sound (prev_rank next_rank : Std.U64) :
    pcc.check_ranking_decrease prev_rank next_rank = ok true ↔ next_rank.val < prev_rank.val := by
  unfold pcc.check_ranking_decrease
  by_cases hgt : prev_rank > 0#u64
  · simp only [hgt, ↓reduceIte, ok.injEq, decide_eq_true_eq]
    rfl
  · simp only [hgt, ↓reduceIte, ok.injEq, Bool.false_eq_true, false_iff]
    have hle : prev_rank.val ≤ 0 := Nat.le_of_not_lt hgt
    omega

end VariantCore.Verification
