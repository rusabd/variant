//! ARM64 NEON + DotProd (`sdot`) + FP16 quantized GGML matmul, activation, DeltaNet, and GQA kernels.

#![allow(unsafe_op_in_unsafe_fn)]

use std::arch::aarch64::*;
use std::arch::asm;

use super::{
    BlockQ8K, BlockQ80, IQ3S_GRID, KVALUES_IQ4NL, decode_scales_mins_k4, read_u16_le, read_u32_le,
};
use crate::vec_ops::neon::exp_f32_neon;

#[inline(always)]
pub(crate) unsafe fn f16_to_f32_hw(bits: u16) -> f32 {
    let out: f32;
    asm!(
        "fmov {tmp:h}, {inp:w}",
        "fcvt {out:s}, {tmp:h}",
        inp = in(reg) bits as u32,
        tmp = lateout(vreg) _,
        out = lateout(vreg) out,
        options(pure, nomem, nostack)
    );
    out
}

#[inline(always)]
unsafe fn load_f16x4_as_f32x4(ptr: *const u16) -> float32x4_t {
    let out: float32x4_t;
    asm!(
        "ldr {tmp:d}, [{p}]",
        "fcvtl {out:v}.4s, {tmp:v}.4h",
        p = in(reg) ptr,
        tmp = lateout(vreg) _,
        out = lateout(vreg) out,
        options(readonly, nostack)
    );
    out
}

#[inline(always)]
unsafe fn store_f32x4_as_f16x4(ptr: *mut u16, val: float32x4_t) {
    asm!(
        "fcvtn {tmp:v}.4h, {val:v}.4s",
        "str {tmp:d}, [{p}]",
        p = in(reg) ptr,
        val = in(vreg) val,
        tmp = lateout(vreg) _,
        options(nostack)
    );
}

#[inline(always)]
unsafe fn load_f16x8_as_f32x4_pair(ptr: *const u16) -> (float32x4_t, float32x4_t) {
    let lo: float32x4_t;
    let hi: float32x4_t;
    asm!(
        "ldr {tmp:q}, [{p}]",
        "fcvtl {lo:v}.4s, {tmp:v}.4h",
        "fcvtl2 {hi:v}.4s, {tmp:v}.8h",
        p = in(reg) ptr,
        tmp = lateout(vreg) _,
        lo = lateout(vreg) lo,
        hi = lateout(vreg) hi,
        options(readonly, nostack)
    );
    (lo, hi)
}

#[inline(always)]
unsafe fn prefetch_l1(ptr: *const u8) {
    asm!("prfm pldl1keep, [{p}]", p = in(reg) ptr, options(nostack, preserves_flags));
}

#[inline(always)]
unsafe fn vdotq_s32(mut acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
    asm!(
        "sdot {acc:v}.4s, {a:v}.16b, {b:v}.16b",
        acc = inout(vreg) acc,
        a = in(vreg) a,
        b = in(vreg) b,
        options(nomem, nostack, preserves_flags)
    );
    acc
}

// ============================================================================
// Activation Quantization (`Q8_K` and `Q8_0`) in NEON
// ============================================================================

pub(crate) unsafe fn quantize_f32_to_q8_k_neon(x: &[f32], out: &mut [BlockQ8K]) {
    let nb = x.len() / 256;
    for i in 0..nb {
        let base = x.as_ptr().add(i * 256);
        let mut vmax0 = vld1q_f32(base);
        let mut vmin0 = vmax0;
        let mut vmax1 = vld1q_f32(base.add(4));
        let mut vmin1 = vmax1;
        let mut vmax2 = vld1q_f32(base.add(8));
        let mut vmin2 = vmax2;
        let mut vmax3 = vld1q_f32(base.add(12));
        let mut vmin3 = vmax3;
        let mut j = 16usize;
        while j < 256 {
            let v0 = vld1q_f32(base.add(j));
            let v1 = vld1q_f32(base.add(j + 4));
            let v2 = vld1q_f32(base.add(j + 8));
            let v3 = vld1q_f32(base.add(j + 12));
            vmax0 = vmaxq_f32(vmax0, v0);
            vmin0 = vminq_f32(vmin0, v0);
            vmax1 = vmaxq_f32(vmax1, v1);
            vmin1 = vminq_f32(vmin1, v1);
            vmax2 = vmaxq_f32(vmax2, v2);
            vmin2 = vminq_f32(vmin2, v2);
            vmax3 = vmaxq_f32(vmax3, v3);
            vmin3 = vminq_f32(vmin3, v3);
            j += 16;
        }
        let max_v = vmaxvq_f32(vmaxq_f32(vmaxq_f32(vmax0, vmax1), vmaxq_f32(vmax2, vmax3)));
        let min_v = vminvq_f32(vminq_f32(vminq_f32(vmin0, vmin1), vminq_f32(vmin2, vmin3)));
        let signed_max = if max_v >= -min_v { max_v } else { min_v };
        if signed_max == 0.0 {
            out[i].d = 0.0;
            out[i].qs = [0; 256];
            out[i].bsums = [0; 16];
            continue;
        }
        let iscale = -127.0f32 / signed_max;
        out[i].d = 1.0f32 / iscale;
        let viscale = vdupq_n_f32(iscale);
        let qdst = out[i].qs.as_mut_ptr();
        let bsums = out[i].bsums.as_mut_ptr();
        for sb in 0..16usize {
            let p = base.add(sb * 16);
            let q0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(p), viscale));
            let q1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(p.add(4)), viscale));
            let q2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(p.add(8)), viscale));
            let q3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(p.add(12)), viscale));
            let p01 = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
            let p23 = vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3));
            let q16 = vcombine_s8(vqmovn_s16(p01), vqmovn_s16(p23));
            vst1q_s8(qdst.add(sb * 16), q16);
            *bsums.add(sb) = vaddlvq_s8(q16);
        }
    }
}

pub(crate) unsafe fn quantize_f32_to_q8_0_neon(x: &[f32], out: &mut [BlockQ80]) {
    let nb = x.len() / 32;
    for i in 0..nb {
        let base = x.as_ptr().add(i * 32);
        let mut amax0 = vabsq_f32(vld1q_f32(base));
        let mut amax1 = vabsq_f32(vld1q_f32(base.add(4)));
        let mut amax2 = vabsq_f32(vld1q_f32(base.add(8)));
        let mut amax3 = vabsq_f32(vld1q_f32(base.add(12)));
        amax0 = vmaxq_f32(amax0, vabsq_f32(vld1q_f32(base.add(16))));
        amax1 = vmaxq_f32(amax1, vabsq_f32(vld1q_f32(base.add(20))));
        amax2 = vmaxq_f32(amax2, vabsq_f32(vld1q_f32(base.add(24))));
        amax3 = vmaxq_f32(amax3, vabsq_f32(vld1q_f32(base.add(28))));
        let amax = vmaxvq_f32(vmaxq_f32(vmaxq_f32(amax0, amax1), vmaxq_f32(amax2, amax3)));
        let d = amax / 127.0f32;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        out[i].d = d;
        let vid = vdupq_n_f32(id);
        let qdst = out[i].qs.as_mut_ptr();
        for sb in 0..2usize {
            let p = base.add(sb * 16);
            let q0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(p), vid));
            let q1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(p.add(4)), vid));
            let q2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(p.add(8)), vid));
            let q3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(p.add(12)), vid));
            let p01 = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
            let p23 = vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3));
            let q16 = vcombine_s8(vqmovn_s16(p01), vqmovn_s16(p23));
            vst1q_s8(qdst.add(sb * 16), q16);
        }
    }
}

// ============================================================================
// Float & Simple Quantized Row Dots (F32, F16, BF16, Q4_0, Q8_0, IQ4_NL)
// ============================================================================

pub(crate) unsafe fn dot_f32_neon(w: *const f32, x: *const f32, k: usize) -> f32 {
    let mut s0 = vdupq_n_f32(0.0);
    let mut s1 = vdupq_n_f32(0.0);
    let mut s2 = vdupq_n_f32(0.0);
    let mut s3 = vdupq_n_f32(0.0);
    let mut i = 0;
    while i + 16 <= k {
        s0 = vfmaq_f32(s0, vld1q_f32(w.add(i)), vld1q_f32(x.add(i)));
        s1 = vfmaq_f32(s1, vld1q_f32(w.add(i + 4)), vld1q_f32(x.add(i + 4)));
        s2 = vfmaq_f32(s2, vld1q_f32(w.add(i + 8)), vld1q_f32(x.add(i + 8)));
        s3 = vfmaq_f32(s3, vld1q_f32(w.add(i + 12)), vld1q_f32(x.add(i + 12)));
        i += 16;
    }
    while i + 4 <= k {
        s0 = vfmaq_f32(s0, vld1q_f32(w.add(i)), vld1q_f32(x.add(i)));
        i += 4;
    }
    let mut sum = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
    while i < k {
        sum = (*w.add(i)).mul_add(*x.add(i), sum);
        i += 1;
    }
    sum
}

pub(crate) unsafe fn dot_f16_neon(w: *const u16, x: *const f32, k: usize) -> f32 {
    let mut s0 = vdupq_n_f32(0.0);
    let mut s1 = vdupq_n_f32(0.0);
    let mut s2 = vdupq_n_f32(0.0);
    let mut s3 = vdupq_n_f32(0.0);
    let mut i = 0;
    while i + 16 <= k {
        let (w0, w1) = load_f16x8_as_f32x4_pair(w.add(i));
        let (w2, w3) = load_f16x8_as_f32x4_pair(w.add(i + 8));
        s0 = vfmaq_f32(s0, w0, vld1q_f32(x.add(i)));
        s1 = vfmaq_f32(s1, w1, vld1q_f32(x.add(i + 4)));
        s2 = vfmaq_f32(s2, w2, vld1q_f32(x.add(i + 8)));
        s3 = vfmaq_f32(s3, w3, vld1q_f32(x.add(i + 12)));
        i += 16;
    }
    while i + 4 <= k {
        let w0 = load_f16x4_as_f32x4(w.add(i));
        s0 = vfmaq_f32(s0, w0, vld1q_f32(x.add(i)));
        i += 4;
    }
    let mut sum = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
    while i < k {
        sum = f16_to_f32_hw(*w.add(i)).mul_add(*x.add(i), sum);
        i += 1;
    }
    sum
}

pub(crate) unsafe fn dot_bf16_neon(w: *const u16, x: *const f32, k: usize) -> f32 {
    let mut s0 = vdupq_n_f32(0.0);
    let mut s1 = vdupq_n_f32(0.0);
    let mut i = 0;
    while i + 8 <= k {
        let raw = vld1q_u16(w.add(i));
        let w0 = vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(raw)));
        let w1 = vreinterpretq_f32_u32(vshll_high_n_u16::<16>(raw));
        s0 = vfmaq_f32(s0, w0, vld1q_f32(x.add(i)));
        s1 = vfmaq_f32(s1, w1, vld1q_f32(x.add(i + 4)));
        i += 8;
    }
    let mut sum = vaddvq_f32(vaddq_f32(s0, s1));
    while i < k {
        let wf = f32::from_bits((*w.add(i) as u32) << 16);
        sum = wf.mul_add(*x.add(i), sum);
        i += 1;
    }
    sum
}

#[target_feature(enable = "neon", enable = "dotprod")]
pub(crate) unsafe fn dot_q4_0_q8_0_neon(w: *const u8, y: &[BlockQ80], nb: usize) -> f32 {
    let m4 = vdupq_n_u8(0x0F);
    let off = vdupq_n_s8(8);
    let zero = vdupq_n_s32(0);
    let mut sumv = vdupq_n_f32(0.0);
    for i in 0..nb {
        let blk = w.add(i * 18);
        let d = vdupq_n_f32(f16_to_f32_hw(read_u16_le(blk)) * y[i].d);
        let raw = vld1q_u8(blk.add(2));
        let q0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, m4)), off);
        let q1 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(raw)), off);
        let y0 = vld1q_s8(y[i].qs.as_ptr());
        let y1 = vld1q_s8(y[i].qs.as_ptr().add(16));
        let acc = vdotq_s32(vdotq_s32(zero, q0, y0), q1, y1);
        sumv = vfmaq_f32(sumv, d, vcvtq_f32_s32(acc));
    }
    vaddvq_f32(sumv)
}

#[target_feature(enable = "neon", enable = "dotprod")]
pub(crate) unsafe fn dot_q8_0_q8_0_neon(w: *const u8, y: &[BlockQ80], nb: usize) -> f32 {
    let zero = vdupq_n_s32(0);
    let mut sumv = vdupq_n_f32(0.0);
    for i in 0..nb {
        let blk = w.add(i * 34);
        let d = vdupq_n_f32(f16_to_f32_hw(read_u16_le(blk)) * y[i].d);
        let q0 = vld1q_s8(blk.add(2) as *const i8);
        let q1 = vld1q_s8(blk.add(18) as *const i8);
        let y0 = vld1q_s8(y[i].qs.as_ptr());
        let y1 = vld1q_s8(y[i].qs.as_ptr().add(16));
        let acc = vdotq_s32(vdotq_s32(zero, q0, y0), q1, y1);
        sumv = vfmaq_f32(sumv, d, vcvtq_f32_s32(acc));
    }
    vaddvq_f32(sumv)
}

#[target_feature(enable = "neon", enable = "dotprod")]
pub(crate) unsafe fn dot_q8_0_q8_0_m4_neon(w: *const u8, ys: [*const BlockQ80; 4], nb: usize) -> [f32; 4] {
    let zero = vdupq_n_s32(0);
    let mut s0 = vdupq_n_f32(0.0);
    let mut s1 = vdupq_n_f32(0.0);
    let mut s2 = vdupq_n_f32(0.0);
    let mut s3 = vdupq_n_f32(0.0);
    for i in 0..nb {
        let blk = w.add(i * 34);
        let wd = f16_to_f32_hw(read_u16_le(blk));
        let q0 = vld1q_s8(blk.add(2) as *const i8);
        let q1 = vld1q_s8(blk.add(18) as *const i8);
        let yb0 = &*ys[0].add(i);
        let yb1 = &*ys[1].add(i);
        let yb2 = &*ys[2].add(i);
        let yb3 = &*ys[3].add(i);
        let a0 = vdotq_s32(vdotq_s32(zero, q0, vld1q_s8(yb0.qs.as_ptr())), q1, vld1q_s8(yb0.qs.as_ptr().add(16)));
        let a1 = vdotq_s32(vdotq_s32(zero, q0, vld1q_s8(yb1.qs.as_ptr())), q1, vld1q_s8(yb1.qs.as_ptr().add(16)));
        let a2 = vdotq_s32(vdotq_s32(zero, q0, vld1q_s8(yb2.qs.as_ptr())), q1, vld1q_s8(yb2.qs.as_ptr().add(16)));
        let a3 = vdotq_s32(vdotq_s32(zero, q0, vld1q_s8(yb3.qs.as_ptr())), q1, vld1q_s8(yb3.qs.as_ptr().add(16)));
        s0 = vfmaq_f32(s0, vdupq_n_f32(wd * yb0.d), vcvtq_f32_s32(a0));
        s1 = vfmaq_f32(s1, vdupq_n_f32(wd * yb1.d), vcvtq_f32_s32(a1));
        s2 = vfmaq_f32(s2, vdupq_n_f32(wd * yb2.d), vcvtq_f32_s32(a2));
        s3 = vfmaq_f32(s3, vdupq_n_f32(wd * yb3.d), vcvtq_f32_s32(a3));
    }
    [vaddvq_f32(s0), vaddvq_f32(s1), vaddvq_f32(s2), vaddvq_f32(s3)]
}

#[target_feature(enable = "neon", enable = "dotprod")]
pub(crate) unsafe fn dot_iq4_nl_q8_0_neon(w: *const u8, y: &[BlockQ80], nb: usize) -> f32 {
    let lut = vld1q_s8(KVALUES_IQ4NL.as_ptr());
    let m4 = vdupq_n_u8(0x0F);
    let zero = vdupq_n_s32(0);
    let mut sumv = vdupq_n_f32(0.0);
    for i in 0..nb {
        let blk = w.add(i * 18);
        let d = vdupq_n_f32(f16_to_f32_hw(read_u16_le(blk)) * y[i].d);
        let raw = vld1q_u8(blk.add(2));
        let q0 = vqtbl1q_s8(lut, vandq_u8(raw, m4));
        let q1 = vqtbl1q_s8(lut, vshrq_n_u8::<4>(raw));
        let y0 = vld1q_s8(y[i].qs.as_ptr());
        let y1 = vld1q_s8(y[i].qs.as_ptr().add(16));
        let acc = vdotq_s32(vdotq_s32(zero, q0, y0), q1, y1);
        sumv = vfmaq_f32(sumv, d, vcvtq_f32_s32(acc));
    }
    vaddvq_f32(sumv)
}

#[target_feature(enable = "neon", enable = "dotprod")]
pub(crate) unsafe fn dot_iq4_nl_q8_0_m4_neon(w: *const u8, ys: [*const BlockQ80; 4], nb: usize) -> [f32; 4] {
    let lut = vld1q_s8(KVALUES_IQ4NL.as_ptr());
    let m4 = vdupq_n_u8(0x0F);
    let zero = vdupq_n_s32(0);
    let mut s0 = vdupq_n_f32(0.0);
    let mut s1 = vdupq_n_f32(0.0);
    let mut s2 = vdupq_n_f32(0.0);
    let mut s3 = vdupq_n_f32(0.0);
    for i in 0..nb {
        let blk = w.add(i * 18);
        let wd = f16_to_f32_hw(read_u16_le(blk));
        let raw = vld1q_u8(blk.add(2));
        let q0 = vqtbl1q_s8(lut, vandq_u8(raw, m4));
        let q1 = vqtbl1q_s8(lut, vshrq_n_u8::<4>(raw));
        let yb0 = &*ys[0].add(i);
        let yb1 = &*ys[1].add(i);
        let yb2 = &*ys[2].add(i);
        let yb3 = &*ys[3].add(i);
        let a0 = vdotq_s32(vdotq_s32(zero, q0, vld1q_s8(yb0.qs.as_ptr())), q1, vld1q_s8(yb0.qs.as_ptr().add(16)));
        let a1 = vdotq_s32(vdotq_s32(zero, q0, vld1q_s8(yb1.qs.as_ptr())), q1, vld1q_s8(yb1.qs.as_ptr().add(16)));
        let a2 = vdotq_s32(vdotq_s32(zero, q0, vld1q_s8(yb2.qs.as_ptr())), q1, vld1q_s8(yb2.qs.as_ptr().add(16)));
        let a3 = vdotq_s32(vdotq_s32(zero, q0, vld1q_s8(yb3.qs.as_ptr())), q1, vld1q_s8(yb3.qs.as_ptr().add(16)));
        s0 = vfmaq_f32(s0, vdupq_n_f32(wd * yb0.d), vcvtq_f32_s32(a0));
        s1 = vfmaq_f32(s1, vdupq_n_f32(wd * yb1.d), vcvtq_f32_s32(a1));
        s2 = vfmaq_f32(s2, vdupq_n_f32(wd * yb2.d), vcvtq_f32_s32(a2));
        s3 = vfmaq_f32(s3, vdupq_n_f32(wd * yb3.d), vcvtq_f32_s32(a3));
    }
    [vaddvq_f32(s0), vaddvq_f32(s1), vaddvq_f32(s2), vaddvq_f32(s3)]
}

// ============================================================================
// K-Quant & IQ Superblock Kernels (Q4_K, Q5_K, Q6_K, Q3_K, IQ4_XS, IQ3_S)
// with Zero-Stall NEON Vector Accumulators (_x2 Decode & _m4/_m8 Batched)
// ============================================================================

#[target_feature(enable = "neon", enable = "dotprod")]
pub(crate) unsafe fn dot_q4_k_q8_k_neon(w: *const u8, y: &[BlockQ8K], nb: usize) -> f32 {
    let m4 = vdupq_n_u8(0x0F);
    let zero = vdupq_n_s32(0);
    let mut sumv = vdupq_n_f32(0.0);
    let mut sum_min = 0.0f32;
    for i in 0..nb {
        let blk = w.add(i * 144);
        if i + 2 < nb {
            prefetch_l1(w.add((i + 2) * 144));
        }
        let yd = y[i].d;
        let d = yd * f16_to_f32_hw(read_u16_le(blk));
        let dmin = yd * f16_to_f32_hw(read_u16_le(blk.add(2)));
        let (sc, mn) = decode_scales_mins_k4(blk.add(4));
        let mut q4 = blk.add(16);
        let mut q8 = y[i].qs.as_ptr();
        let bs = &y[i].bsums;
        let mut vsumi = zero;
        let mut sumi_min = 0i32;
        let mut is = 0usize;
        for _j in 0..4 {
            sumi_min += (mn[is] as i32) * (bs[is * 2] as i32 + bs[is * 2 + 1] as i32)
                + (mn[is + 1] as i32) * (bs[is * 2 + 2] as i32 + bs[is * 2 + 3] as i32);
            let r0 = vld1q_u8(q4);
            let r1 = vld1q_u8(q4.add(16));
            let q4l0 = vreinterpretq_s8_u8(vandq_u8(r0, m4));
            let q4l1 = vreinterpretq_s8_u8(vandq_u8(r1, m4));
            let q4h0 = vreinterpretq_s8_u8(vshrq_n_u8::<4>(r0));
            let q4h1 = vreinterpretq_s8_u8(vshrq_n_u8::<4>(r1));
            let p1 = vdotq_s32(vdotq_s32(zero, q4l0, vld1q_s8(q8)), q4l1, vld1q_s8(q8.add(16)));
            let p2 = vdotq_s32(vdotq_s32(zero, q4h0, vld1q_s8(q8.add(32))), q4h1, vld1q_s8(q8.add(48)));
            vsumi = vmlaq_s32(vsumi, p1, vdupq_n_s32(sc[is] as i32));
            vsumi = vmlaq_s32(vsumi, p2, vdupq_n_s32(sc[is + 1] as i32));
            q4 = q4.add(32);
            q8 = q8.add(64);
            is += 2;
        }
        sumv = vfmaq_f32(sumv, vdupq_n_f32(d), vcvtq_f32_s32(vsumi));
        sum_min = dmin.mul_add(sumi_min as f32, sum_min);
    }
    vaddvq_f32(sumv) - sum_min
}

#[target_feature(enable = "neon", enable = "dotprod")]
pub(crate) unsafe fn dot_q4_k_q8_k_x2_neon(w0: *const u8, w1: *const u8, y: &[BlockQ8K], nb: usize) -> (f32, f32) {
    let m4 = vdupq_n_u8(0x0F);
    let zero = vdupq_n_s32(0);
    let mut sum0 = vdupq_n_f32(0.0);
    let mut sum1 = vdupq_n_f32(0.0);
    let mut min0 = 0.0f32;
    let mut min1 = 0.0f32;
    for i in 0..nb {
        let b0 = w0.add(i * 144);
        let b1 = w1.add(i * 144);
        if i + 2 < nb {
            prefetch_l1(w0.add((i + 2) * 144));
            prefetch_l1(w1.add((i + 2) * 144));
        }
        let yd = y[i].d;
        let d0 = yd * f16_to_f32_hw(read_u16_le(b0));
        let dm0 = yd * f16_to_f32_hw(read_u16_le(b0.add(2)));
        let d1 = yd * f16_to_f32_hw(read_u16_le(b1));
        let dm1 = yd * f16_to_f32_hw(read_u16_le(b1.add(2)));
        let (sc0, mn0) = decode_scales_mins_k4(b0.add(4));
        let (sc1, mn1) = decode_scales_mins_k4(b1.add(4));
        let mut q0 = b0.add(16);
        let mut q1 = b1.add(16);
        let mut q8 = y[i].qs.as_ptr();
        let bs = &y[i].bsums;
        let mut si0 = zero;
        let mut si1 = zero;
        let mut sm0 = 0i32;
        let mut sm1 = 0i32;
        let mut is = 0usize;
        for _j in 0..4 {
            let bs_a = bs[is * 2] as i32 + bs[is * 2 + 1] as i32;
            let bs_b = bs[is * 2 + 2] as i32 + bs[is * 2 + 3] as i32;
            sm0 += (mn0[is] as i32) * bs_a + (mn0[is + 1] as i32) * bs_b;
            sm1 += (mn1[is] as i32) * bs_a + (mn1[is + 1] as i32) * bs_b;

            let y0 = vld1q_s8(q8);
            let y1 = vld1q_s8(q8.add(16));
            let y2 = vld1q_s8(q8.add(32));
            let y3 = vld1q_s8(q8.add(48));

            let a0 = vld1q_u8(q0);
            let a1 = vld1q_u8(q0.add(16));
            let pa1 = vdotq_s32(vdotq_s32(zero, vreinterpretq_s8_u8(vandq_u8(a0, m4)), y0), vreinterpretq_s8_u8(vandq_u8(a1, m4)), y1);
            let pa2 = vdotq_s32(vdotq_s32(zero, vreinterpretq_s8_u8(vshrq_n_u8::<4>(a0)), y2), vreinterpretq_s8_u8(vshrq_n_u8::<4>(a1)), y3);
            si0 = vmlaq_s32(si0, pa1, vdupq_n_s32(sc0[is] as i32));
            si0 = vmlaq_s32(si0, pa2, vdupq_n_s32(sc0[is + 1] as i32));

            let c0 = vld1q_u8(q1);
            let c1 = vld1q_u8(q1.add(16));
            let pc1 = vdotq_s32(vdotq_s32(zero, vreinterpretq_s8_u8(vandq_u8(c0, m4)), y0), vreinterpretq_s8_u8(vandq_u8(c1, m4)), y1);
            let pc2 = vdotq_s32(vdotq_s32(zero, vreinterpretq_s8_u8(vshrq_n_u8::<4>(c0)), y2), vreinterpretq_s8_u8(vshrq_n_u8::<4>(c1)), y3);
            si1 = vmlaq_s32(si1, pc1, vdupq_n_s32(sc1[is] as i32));
            si1 = vmlaq_s32(si1, pc2, vdupq_n_s32(sc1[is + 1] as i32));

            q0 = q0.add(32);
            q1 = q1.add(32);
            q8 = q8.add(64);
            is += 2;
        }
        sum0 = vfmaq_f32(sum0, vdupq_n_f32(d0), vcvtq_f32_s32(si0));
        min0 = dm0.mul_add(sm0 as f32, min0);
        sum1 = vfmaq_f32(sum1, vdupq_n_f32(d1), vcvtq_f32_s32(si1));
        min1 = dm1.mul_add(sm1 as f32, min1);
    }
    (vaddvq_f32(sum0) - min0, vaddvq_f32(sum1) - min1)
}

#[target_feature(enable = "neon", enable = "dotprod")]
pub(crate) unsafe fn dot_q4_k_q8_k_m4_neon(w: *const u8, ys: [*const BlockQ8K; 4], nb: usize) -> [f32; 4] {
    let m4 = vdupq_n_u8(0x0F);
    let zero = vdupq_n_s32(0);
    let mut sum = [vdupq_n_f32(0.0); 4];
    let mut smin = [0.0f32; 4];
    for i in 0..nb {
        let blk = w.add(i * 144);
        if i + 2 < nb {
            prefetch_l1(w.add((i + 2) * 144));
        }
        let wd = f16_to_f32_hw(read_u16_le(blk));
        let wdmin = f16_to_f32_hw(read_u16_le(blk.add(2)));
        let (sc, mn) = decode_scales_mins_k4(blk.add(4));
        let mut q4 = blk.add(16);
        let mut si = [zero; 4];
        let mut sm = [0i32; 4];
        let mut is = 0usize;
        for j in 0..4 {
            let r0 = vld1q_u8(q4);
            let r1 = vld1q_u8(q4.add(16));
            let q4l0 = vreinterpretq_s8_u8(vandq_u8(r0, m4));
            let q4l1 = vreinterpretq_s8_u8(vandq_u8(r1, m4));
            let q4h0 = vreinterpretq_s8_u8(vshrq_n_u8::<4>(r0));
            let q4h1 = vreinterpretq_s8_u8(vshrq_n_u8::<4>(r1));
            let vs0 = vdupq_n_s32(sc[is] as i32);
            let vs1 = vdupq_n_s32(sc[is + 1] as i32);
            let m0 = mn[is] as i32;
            let m1 = mn[is + 1] as i32;
            for t in 0..4 {
                let yb = &*ys[t].add(i);
                let bs = &yb.bsums;
                sm[t] += m0 * (bs[is * 2] as i32 + bs[is * 2 + 1] as i32)
                    + m1 * (bs[is * 2 + 2] as i32 + bs[is * 2 + 3] as i32);
                let q8 = yb.qs.as_ptr().add(j * 64);
                let p1 = vdotq_s32(vdotq_s32(zero, q4l0, vld1q_s8(q8)), q4l1, vld1q_s8(q8.add(16)));
                let p2 = vdotq_s32(vdotq_s32(zero, q4h0, vld1q_s8(q8.add(32))), q4h1, vld1q_s8(q8.add(48)));
                si[t] = vmlaq_s32(si[t], p1, vs0);
                si[t] = vmlaq_s32(si[t], p2, vs1);
            }
            q4 = q4.add(32);
            is += 2;
        }
        for t in 0..4 {
            let yd = (*ys[t].add(i)).d;
            sum[t] = vfmaq_f32(sum[t], vdupq_n_f32(yd * wd), vcvtq_f32_s32(si[t]));
            smin[t] = (yd * wdmin).mul_add(sm[t] as f32, smin[t]);
        }
    }
    [
        vaddvq_f32(sum[0]) - smin[0],
        vaddvq_f32(sum[1]) - smin[1],
        vaddvq_f32(sum[2]) - smin[2],
        vaddvq_f32(sum[3]) - smin[3],
    ]
}

#[target_feature(enable = "neon", enable = "dotprod")]
pub(crate) unsafe fn dot_q4_k_q8_k_m8_neon(w: *const u8, ys: [*const BlockQ8K; 8], nb: usize) -> [f32; 8] {
    let m4 = vdupq_n_u8(0x0F);
    let zero = vdupq_n_s32(0);
    let mut sum = [vdupq_n_f32(0.0); 8];
    let mut smin = [0.0f32; 8];
    for i in 0..nb {
        let blk = w.add(i * 144);
        if i + 2 < nb {
            prefetch_l1(w.add((i + 2) * 144));
        }
        let wd = f16_to_f32_hw(read_u16_le(blk));
        let wdmin = f16_to_f32_hw(read_u16_le(blk.add(2)));
        let (sc, mn) = decode_scales_mins_k4(blk.add(4));
        let mut q4 = blk.add(16);
        let mut si = [zero; 8];
        let mut sm = [0i32; 8];
        let mut is = 0usize;
        for j in 0..4 {
            let r0 = vld1q_u8(q4);
            let r1 = vld1q_u8(q4.add(16));
            let q4l0 = vreinterpretq_s8_u8(vandq_u8(r0, m4));
            let q4l1 = vreinterpretq_s8_u8(vandq_u8(r1, m4));
            let q4h0 = vreinterpretq_s8_u8(vshrq_n_u8::<4>(r0));
            let q4h1 = vreinterpretq_s8_u8(vshrq_n_u8::<4>(r1));
            let vs0 = vdupq_n_s32(sc[is] as i32);
            let vs1 = vdupq_n_s32(sc[is + 1] as i32);
            let m0 = mn[is] as i32;
            let m1 = mn[is + 1] as i32;
            for t in 0..8 {
                let yb = &*ys[t].add(i);
                let bs = &yb.bsums;
                sm[t] += m0 * (bs[is * 2] as i32 + bs[is * 2 + 1] as i32)
                    + m1 * (bs[is * 2 + 2] as i32 + bs[is * 2 + 3] as i32);
                let q8 = yb.qs.as_ptr().add(j * 64);
                let p1 = vdotq_s32(vdotq_s32(zero, q4l0, vld1q_s8(q8)), q4l1, vld1q_s8(q8.add(16)));
                let p2 = vdotq_s32(vdotq_s32(zero, q4h0, vld1q_s8(q8.add(32))), q4h1, vld1q_s8(q8.add(48)));
                si[t] = vmlaq_s32(si[t], p1, vs0);
                si[t] = vmlaq_s32(si[t], p2, vs1);
            }
            q4 = q4.add(32);
            is += 2;
        }
        for t in 0..8 {
            let yd = (*ys[t].add(i)).d;
            sum[t] = vfmaq_f32(sum[t], vdupq_n_f32(yd * wd), vcvtq_f32_s32(si[t]));
            smin[t] = (yd * wdmin).mul_add(sm[t] as f32, smin[t]);
        }
    }
    let mut out = [0.0f32; 8];
    for t in 0..8 {
        out[t] = vaddvq_f32(sum[t]) - smin[t];
    }
    out
}

#[target_feature(enable = "neon", enable = "dotprod")]
pub(crate) unsafe fn dot_q5_k_q8_k_neon(w: *const u8, y: &[BlockQ8K], nb: usize) -> f32 {
    let m4 = vdupq_n_u8(0x0F);
    let m1 = vdupq_n_u8(0x01);
    let m2 = vdupq_n_u8(0x02);
    let zero = vdupq_n_s32(0);
    let mut sumv = vdupq_n_f32(0.0);
    let mut sum_min = 0.0f32;
    for i in 0..nb {
        let blk = w.add(i * 176);
        if i + 2 < nb {
            prefetch_l1(w.add((i + 2) * 176));
        }
        let yd = y[i].d;
        let d = yd * f16_to_f32_hw(read_u16_le(blk));
        let dmin = yd * f16_to_f32_hw(read_u16_le(blk.add(2)));
        let (sc, mn) = decode_scales_mins_k4(blk.add(4));
        let mut qh0 = vld1q_u8(blk.add(16));
        let mut qh1 = vld1q_u8(blk.add(32));
        let mut ql = blk.add(48);
        let mut q8 = y[i].qs.as_ptr();
        let bs = &y[i].bsums;
        let mut vsumi = zero;
        let mut sumi_min = 0i32;
        let mut is = 0usize;
        for _j in 0..4 {
            sumi_min += (mn[is] as i32) * (bs[is * 2] as i32 + bs[is * 2 + 1] as i32)
                + (mn[is + 1] as i32) * (bs[is * 2 + 2] as i32 + bs[is * 2 + 3] as i32);
            let r0 = vld1q_u8(ql);
            let r1 = vld1q_u8(ql.add(16));
            let q5l0 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(r0, m4), vshlq_n_u8::<4>(vandq_u8(qh0, m1))));
            let q5l1 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(r1, m4), vshlq_n_u8::<4>(vandq_u8(qh1, m1))));
            let q5h0 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8::<4>(r0), vshlq_n_u8::<3>(vandq_u8(qh0, m2))));
            let q5h1 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8::<4>(r1), vshlq_n_u8::<3>(vandq_u8(qh1, m2))));
            let p1 = vdotq_s32(vdotq_s32(zero, q5l0, vld1q_s8(q8)), q5l1, vld1q_s8(q8.add(16)));
            let p2 = vdotq_s32(vdotq_s32(zero, q5h0, vld1q_s8(q8.add(32))), q5h1, vld1q_s8(q8.add(48)));
            vsumi = vmlaq_s32(vsumi, p1, vdupq_n_s32(sc[is] as i32));
            vsumi = vmlaq_s32(vsumi, p2, vdupq_n_s32(sc[is + 1] as i32));
            qh0 = vshrq_n_u8::<2>(qh0);
            qh1 = vshrq_n_u8::<2>(qh1);
            ql = ql.add(32);
            q8 = q8.add(64);
            is += 2;
        }
        sumv = vfmaq_f32(sumv, vdupq_n_f32(d), vcvtq_f32_s32(vsumi));
        sum_min = dmin.mul_add(sumi_min as f32, sum_min);
    }
    vaddvq_f32(sumv) - sum_min
}

#[target_feature(enable = "neon", enable = "dotprod")]
pub(crate) unsafe fn dot_q5_k_q8_k_x2_neon(w0: *const u8, w1: *const u8, y: &[BlockQ8K], nb: usize) -> (f32, f32) {
    let m4 = vdupq_n_u8(0x0F);
    let m1 = vdupq_n_u8(0x01);
    let m2 = vdupq_n_u8(0x02);
    let zero = vdupq_n_s32(0);
    let mut sum0 = vdupq_n_f32(0.0);
    let mut sum1 = vdupq_n_f32(0.0);
    let mut min0 = 0.0f32;
    let mut min1 = 0.0f32;
    for i in 0..nb {
        let b0 = w0.add(i * 176);
        let b1 = w1.add(i * 176);
        if i + 2 < nb {
            prefetch_l1(w0.add((i + 2) * 176));
            prefetch_l1(w1.add((i + 2) * 176));
        }
        let yd = y[i].d;
        let d0 = yd * f16_to_f32_hw(read_u16_le(b0));
        let dm0 = yd * f16_to_f32_hw(read_u16_le(b0.add(2)));
        let d1 = yd * f16_to_f32_hw(read_u16_le(b1));
        let dm1 = yd * f16_to_f32_hw(read_u16_le(b1.add(2)));
        let (sc0, mn0) = decode_scales_mins_k4(b0.add(4));
        let (sc1, mn1) = decode_scales_mins_k4(b1.add(4));
        let mut qh0a = vld1q_u8(b0.add(16));
        let mut qh0b = vld1q_u8(b0.add(32));
        let mut qh1a = vld1q_u8(b1.add(16));
        let mut qh1b = vld1q_u8(b1.add(32));
        let mut ql0 = b0.add(48);
        let mut ql1 = b1.add(48);
        let mut q8 = y[i].qs.as_ptr();
        let bs = &y[i].bsums;
        let mut si0 = zero;
        let mut si1 = zero;
        let mut sm0 = 0i32;
        let mut sm1 = 0i32;
        let mut is = 0usize;
        for _j in 0..4 {
            let bs_a = bs[is * 2] as i32 + bs[is * 2 + 1] as i32;
            let bs_b = bs[is * 2 + 2] as i32 + bs[is * 2 + 3] as i32;
            sm0 += (mn0[is] as i32) * bs_a + (mn0[is + 1] as i32) * bs_b;
            sm1 += (mn1[is] as i32) * bs_a + (mn1[is + 1] as i32) * bs_b;

            let y0 = vld1q_s8(q8);
            let y1 = vld1q_s8(q8.add(16));
            let y2 = vld1q_s8(q8.add(32));
            let y3 = vld1q_s8(q8.add(48));

            let a0 = vld1q_u8(ql0);
            let a1 = vld1q_u8(ql0.add(16));
            let pa1 = vdotq_s32(
                vdotq_s32(zero, vreinterpretq_s8_u8(vorrq_u8(vandq_u8(a0, m4), vshlq_n_u8::<4>(vandq_u8(qh0a, m1)))), y0),
                vreinterpretq_s8_u8(vorrq_u8(vandq_u8(a1, m4), vshlq_n_u8::<4>(vandq_u8(qh0b, m1)))),
                y1,
            );
            let pa2 = vdotq_s32(
                vdotq_s32(zero, vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8::<4>(a0), vshlq_n_u8::<3>(vandq_u8(qh0a, m2)))), y2),
                vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8::<4>(a1), vshlq_n_u8::<3>(vandq_u8(qh0b, m2)))),
                y3,
            );
            si0 = vmlaq_s32(si0, pa1, vdupq_n_s32(sc0[is] as i32));
            si0 = vmlaq_s32(si0, pa2, vdupq_n_s32(sc0[is + 1] as i32));

            let c0 = vld1q_u8(ql1);
            let c1 = vld1q_u8(ql1.add(16));
            let pc1 = vdotq_s32(
                vdotq_s32(zero, vreinterpretq_s8_u8(vorrq_u8(vandq_u8(c0, m4), vshlq_n_u8::<4>(vandq_u8(qh1a, m1)))), y0),
                vreinterpretq_s8_u8(vorrq_u8(vandq_u8(c1, m4), vshlq_n_u8::<4>(vandq_u8(qh1b, m1)))),
                y1,
            );
            let pc2 = vdotq_s32(
                vdotq_s32(zero, vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8::<4>(c0), vshlq_n_u8::<3>(vandq_u8(qh1a, m2)))), y2),
                vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8::<4>(c1), vshlq_n_u8::<3>(vandq_u8(qh1b, m2)))),
                y3,
            );
            si1 = vmlaq_s32(si1, pc1, vdupq_n_s32(sc1[is] as i32));
            si1 = vmlaq_s32(si1, pc2, vdupq_n_s32(sc1[is + 1] as i32));

            qh0a = vshrq_n_u8::<2>(qh0a);
            qh0b = vshrq_n_u8::<2>(qh0b);
            qh1a = vshrq_n_u8::<2>(qh1a);
            qh1b = vshrq_n_u8::<2>(qh1b);
            ql0 = ql0.add(32);
            ql1 = ql1.add(32);
            q8 = q8.add(64);
            is += 2;
        }
        sum0 = vfmaq_f32(sum0, vdupq_n_f32(d0), vcvtq_f32_s32(si0));
        min0 = dm0.mul_add(sm0 as f32, min0);
        sum1 = vfmaq_f32(sum1, vdupq_n_f32(d1), vcvtq_f32_s32(si1));
        min1 = dm1.mul_add(sm1 as f32, min1);
    }
    (vaddvq_f32(sum0) - min0, vaddvq_f32(sum1) - min1)
}

#[target_feature(enable = "neon", enable = "dotprod")]
pub(crate) unsafe fn dot_q5_k_q8_k_m4_neon(w: *const u8, ys: [*const BlockQ8K; 4], nb: usize) -> [f32; 4] {
    let m4 = vdupq_n_u8(0x0F);
    let m1 = vdupq_n_u8(0x01);
    let m2 = vdupq_n_u8(0x02);
    let zero = vdupq_n_s32(0);
    let mut sum = [vdupq_n_f32(0.0); 4];
    let mut smin = [0.0f32; 4];
    for i in 0..nb {
        let blk = w.add(i * 176);
        if i + 2 < nb {
            prefetch_l1(w.add((i + 2) * 176));
        }
        let wd = f16_to_f32_hw(read_u16_le(blk));
        let wdmin = f16_to_f32_hw(read_u16_le(blk.add(2)));
        let (sc, mn) = decode_scales_mins_k4(blk.add(4));
        let mut qh0 = vld1q_u8(blk.add(16));
        let mut qh1 = vld1q_u8(blk.add(32));
        let mut ql = blk.add(48);
        let mut si = [zero; 4];
        let mut sm = [0i32; 4];
        let mut is = 0usize;
        for j in 0..4 {
            let r0 = vld1q_u8(ql);
            let r1 = vld1q_u8(ql.add(16));
            let q5l0 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(r0, m4), vshlq_n_u8::<4>(vandq_u8(qh0, m1))));
            let q5l1 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(r1, m4), vshlq_n_u8::<4>(vandq_u8(qh1, m1))));
            let q5h0 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8::<4>(r0), vshlq_n_u8::<3>(vandq_u8(qh0, m2))));
            let q5h1 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8::<4>(r1), vshlq_n_u8::<3>(vandq_u8(qh1, m2))));
            let vs0 = vdupq_n_s32(sc[is] as i32);
            let vs1 = vdupq_n_s32(sc[is + 1] as i32);
            let m0 = mn[is] as i32;
            let m1v = mn[is + 1] as i32;
            for t in 0..4 {
                let yb = &*ys[t].add(i);
                let bs = &yb.bsums;
                sm[t] += m0 * (bs[is * 2] as i32 + bs[is * 2 + 1] as i32)
                    + m1v * (bs[is * 2 + 2] as i32 + bs[is * 2 + 3] as i32);
                let q8 = yb.qs.as_ptr().add(j * 64);
                let p1 = vdotq_s32(vdotq_s32(zero, q5l0, vld1q_s8(q8)), q5l1, vld1q_s8(q8.add(16)));
                let p2 = vdotq_s32(vdotq_s32(zero, q5h0, vld1q_s8(q8.add(32))), q5h1, vld1q_s8(q8.add(48)));
                si[t] = vmlaq_s32(si[t], p1, vs0);
                si[t] = vmlaq_s32(si[t], p2, vs1);
            }
            qh0 = vshrq_n_u8::<2>(qh0);
            qh1 = vshrq_n_u8::<2>(qh1);
            ql = ql.add(32);
            is += 2;
        }
        for t in 0..4 {
            let yd = (*ys[t].add(i)).d;
            sum[t] = vfmaq_f32(sum[t], vdupq_n_f32(yd * wd), vcvtq_f32_s32(si[t]));
            smin[t] = (yd * wdmin).mul_add(sm[t] as f32, smin[t]);
        }
    }
    [
        vaddvq_f32(sum[0]) - smin[0],
        vaddvq_f32(sum[1]) - smin[1],
        vaddvq_f32(sum[2]) - smin[2],
        vaddvq_f32(sum[3]) - smin[3],
    ]
}

#[target_feature(enable = "neon", enable = "dotprod")]
pub(crate) unsafe fn dot_q5_k_q8_k_m8_neon(w: *const u8, ys: [*const BlockQ8K; 8], nb: usize) -> [f32; 8] {
    let m4 = vdupq_n_u8(0x0F);
    let m1 = vdupq_n_u8(0x01);
    let m2 = vdupq_n_u8(0x02);
    let zero = vdupq_n_s32(0);
    let mut sum = [vdupq_n_f32(0.0); 8];
    let mut smin = [0.0f32; 8];
    for i in 0..nb {
        let blk = w.add(i * 176);
        if i + 2 < nb {
            prefetch_l1(w.add((i + 2) * 176));
        }
        let wd = f16_to_f32_hw(read_u16_le(blk));
        let wdmin = f16_to_f32_hw(read_u16_le(blk.add(2)));
        let (sc, mn) = decode_scales_mins_k4(blk.add(4));
        let mut qh0 = vld1q_u8(blk.add(16));
        let mut qh1 = vld1q_u8(blk.add(32));
        let mut ql = blk.add(48);
        let mut si = [zero; 8];
        let mut sm = [0i32; 8];
        let mut is = 0usize;
        for j in 0..4 {
            let r0 = vld1q_u8(ql);
            let r1 = vld1q_u8(ql.add(16));
            let q5l0 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(r0, m4), vshlq_n_u8::<4>(vandq_u8(qh0, m1))));
            let q5l1 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(r1, m4), vshlq_n_u8::<4>(vandq_u8(qh1, m1))));
            let q5h0 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8::<4>(r0), vshlq_n_u8::<3>(vandq_u8(qh0, m2))));
            let q5h1 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8::<4>(r1), vshlq_n_u8::<3>(vandq_u8(qh1, m2))));
            let vs0 = vdupq_n_s32(sc[is] as i32);
            let vs1 = vdupq_n_s32(sc[is + 1] as i32);
            let m0 = mn[is] as i32;
            let m1v = mn[is + 1] as i32;
            for t in 0..8 {
                let yb = &*ys[t].add(i);
                let bs = &yb.bsums;
                sm[t] += m0 * (bs[is * 2] as i32 + bs[is * 2 + 1] as i32)
                    + m1v * (bs[is * 2 + 2] as i32 + bs[is * 2 + 3] as i32);
                let q8 = yb.qs.as_ptr().add(j * 64);
                let p1 = vdotq_s32(vdotq_s32(zero, q5l0, vld1q_s8(q8)), q5l1, vld1q_s8(q8.add(16)));
                let p2 = vdotq_s32(vdotq_s32(zero, q5h0, vld1q_s8(q8.add(32))), q5h1, vld1q_s8(q8.add(48)));
                si[t] = vmlaq_s32(si[t], p1, vs0);
                si[t] = vmlaq_s32(si[t], p2, vs1);
            }
            qh0 = vshrq_n_u8::<2>(qh0);
            qh1 = vshrq_n_u8::<2>(qh1);
            ql = ql.add(32);
            is += 2;
        }
        for t in 0..8 {
            let yd = (*ys[t].add(i)).d;
            sum[t] = vfmaq_f32(sum[t], vdupq_n_f32(yd * wd), vcvtq_f32_s32(si[t]));
            smin[t] = (yd * wdmin).mul_add(sm[t] as f32, smin[t]);
        }
    }
    let mut out = [0.0f32; 8];
    for t in 0..8 {
        out[t] = vaddvq_f32(sum[t]) - smin[t];
    }
    out
}

#[inline(always)]
unsafe fn unpack_q6_half(ql: *const u8, qh: *const u8) -> [int8x16_t; 8] {
    let m4 = vdupq_n_u8(0x0F);
    let m2 = vdupq_n_u8(0x03);
    let off32 = vdupq_n_s8(32);

    let ql0a = vld1q_u8(ql);
    let ql0b = vld1q_u8(ql.add(16));
    let ql1a = vld1q_u8(ql.add(32));
    let ql1b = vld1q_u8(ql.add(48));
    let qha = vld1q_u8(qh);
    let qhb = vld1q_u8(qh.add(16));

    let q0 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0a, m4), vshlq_n_u8::<4>(vandq_u8(qha, m2)))), off32);
    let q1 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0b, m4), vshlq_n_u8::<4>(vandq_u8(qhb, m2)))), off32);
    let q2 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql1a, m4), vshlq_n_u8::<4>(vandq_u8(vshrq_n_u8::<2>(qha), m2)))), off32);
    let q3 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql1b, m4), vshlq_n_u8::<4>(vandq_u8(vshrq_n_u8::<2>(qhb), m2)))), off32);
    let q4 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8::<4>(ql0a), vshlq_n_u8::<4>(vandq_u8(vshrq_n_u8::<4>(qha), m2)))), off32);
    let q5 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8::<4>(ql0b), vshlq_n_u8::<4>(vandq_u8(vshrq_n_u8::<4>(qhb), m2)))), off32);
    let q6 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8::<4>(ql1a), vshlq_n_u8::<4>(vshrq_n_u8::<6>(qha)))), off32);
    let q7 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8::<4>(ql1b), vshlq_n_u8::<4>(vshrq_n_u8::<6>(qhb)))), off32);
    [q0, q1, q2, q3, q4, q5, q6, q7]
}

#[target_feature(enable = "neon", enable = "dotprod")]
pub(crate) unsafe fn dot_q6_k_q8_k_neon(w: *const u8, y: &[BlockQ8K], nb: usize) -> f32 {
    let zero = vdupq_n_s32(0);
    let mut sumv = vdupq_n_f32(0.0);
    for i in 0..nb {
        let blk = w.add(i * 210);
        if i + 2 < nb {
            prefetch_l1(w.add((i + 2) * 210));
        }
        let d = y[i].d * f16_to_f32_hw(read_u16_le(blk.add(208)));
        let sc = blk.add(192) as *const i8;
        let q8 = y[i].qs.as_ptr();
        let mut vsumi = zero;
        for h in 0..2usize {
            let qs = unpack_q6_half(blk.add(h * 64), blk.add(128 + h * 32));
            for s in 0..8usize {
                let p = vdotq_s32(zero, qs[s], vld1q_s8(q8.add(h * 128 + s * 16)));
                vsumi = vmlaq_s32(vsumi, p, vdupq_n_s32(*sc.add(h * 8 + s) as i32));
            }
        }
        sumv = vfmaq_f32(sumv, vdupq_n_f32(d), vcvtq_f32_s32(vsumi));
    }
    vaddvq_f32(sumv)
}

#[target_feature(enable = "neon", enable = "dotprod")]
pub(crate) unsafe fn dot_q6_k_q8_k_x2_neon(w0: *const u8, w1: *const u8, y: &[BlockQ8K], nb: usize) -> (f32, f32) {
    let zero = vdupq_n_s32(0);
    let mut sum0 = vdupq_n_f32(0.0);
    let mut sum1 = vdupq_n_f32(0.0);
    for i in 0..nb {
        let b0 = w0.add(i * 210);
        let b1 = w1.add(i * 210);
        if i + 2 < nb {
            prefetch_l1(w0.add((i + 2) * 210));
            prefetch_l1(w1.add((i + 2) * 210));
        }
        let yd = y[i].d;
        let d0 = yd * f16_to_f32_hw(read_u16_le(b0.add(208)));
        let d1 = yd * f16_to_f32_hw(read_u16_le(b1.add(208)));
        let sc0 = b0.add(192) as *const i8;
        let sc1 = b1.add(192) as *const i8;
        let q8 = y[i].qs.as_ptr();
        let mut si0 = zero;
        let mut si1 = zero;
        for h in 0..2usize {
            let qa = unpack_q6_half(b0.add(h * 64), b0.add(128 + h * 32));
            let qb = unpack_q6_half(b1.add(h * 64), b1.add(128 + h * 32));
            for s in 0..8usize {
                let yv = vld1q_s8(q8.add(h * 128 + s * 16));
                si0 = vmlaq_s32(si0, vdotq_s32(zero, qa[s], yv), vdupq_n_s32(*sc0.add(h * 8 + s) as i32));
                si1 = vmlaq_s32(si1, vdotq_s32(zero, qb[s], yv), vdupq_n_s32(*sc1.add(h * 8 + s) as i32));
            }
        }
        sum0 = vfmaq_f32(sum0, vdupq_n_f32(d0), vcvtq_f32_s32(si0));
        sum1 = vfmaq_f32(sum1, vdupq_n_f32(d1), vcvtq_f32_s32(si1));
    }
    (vaddvq_f32(sum0), vaddvq_f32(sum1))
}

#[target_feature(enable = "neon", enable = "dotprod")]
pub(crate) unsafe fn dot_q6_k_q8_k_m4_neon(w: *const u8, ys: [*const BlockQ8K; 4], nb: usize) -> [f32; 4] {
    let zero = vdupq_n_s32(0);
    let mut sum = [vdupq_n_f32(0.0); 4];
    for i in 0..nb {
        let blk = w.add(i * 210);
        if i + 2 < nb {
            prefetch_l1(w.add((i + 2) * 210));
        }
        let wd = f16_to_f32_hw(read_u16_le(blk.add(208)));
        let sc = blk.add(192) as *const i8;
        let mut si = [zero; 4];
        for h in 0..2usize {
            let qs = unpack_q6_half(blk.add(h * 64), blk.add(128 + h * 32));
            for s in 0..8usize {
                let vsv = vdupq_n_s32(*sc.add(h * 8 + s) as i32);
                let off = h * 128 + s * 16;
                for t in 0..4 {
                    let yv = vld1q_s8((*ys[t].add(i)).qs.as_ptr().add(off));
                    si[t] = vmlaq_s32(si[t], vdotq_s32(zero, qs[s], yv), vsv);
                }
            }
        }
        for t in 0..4 {
            sum[t] = vfmaq_f32(sum[t], vdupq_n_f32(wd * (*ys[t].add(i)).d), vcvtq_f32_s32(si[t]));
        }
    }
    [vaddvq_f32(sum[0]), vaddvq_f32(sum[1]), vaddvq_f32(sum[2]), vaddvq_f32(sum[3])]
}

#[target_feature(enable = "neon", enable = "dotprod")]
pub(crate) unsafe fn dot_q6_k_q8_k_m8_neon(w: *const u8, ys: [*const BlockQ8K; 8], nb: usize) -> [f32; 8] {
    let zero = vdupq_n_s32(0);
    let mut sum = [vdupq_n_f32(0.0); 8];
    for i in 0..nb {
        let blk = w.add(i * 210);
        if i + 2 < nb {
            prefetch_l1(w.add((i + 2) * 210));
        }
        let wd = f16_to_f32_hw(read_u16_le(blk.add(208)));
        let sc = blk.add(192) as *const i8;
        let mut si = [zero; 8];
        for h in 0..2usize {
            let qs = unpack_q6_half(blk.add(h * 64), blk.add(128 + h * 32));
            for s in 0..8usize {
                let vsv = vdupq_n_s32(*sc.add(h * 8 + s) as i32);
                let off = h * 128 + s * 16;
                for t in 0..8 {
                    let yv = vld1q_s8((*ys[t].add(i)).qs.as_ptr().add(off));
                    si[t] = vmlaq_s32(si[t], vdotq_s32(zero, qs[s], yv), vsv);
                }
            }
        }
        for t in 0..8 {
            sum[t] = vfmaq_f32(sum[t], vdupq_n_f32(wd * (*ys[t].add(i)).d), vcvtq_f32_s32(si[t]));
        }
    }
    let mut out = [0.0f32; 8];
    for t in 0..8 {
        out[t] = vaddvq_f32(sum[t]);
    }
    out
}

#[target_feature(enable = "neon", enable = "dotprod")]
pub(crate) unsafe fn dot_q3_k_q8_k_neon(w: *const u8, y: &[BlockQ8K], nb: usize) -> f32 {
    const KMASK1: u32 = 0x0303_0303;
    const KMASK2: u32 = 0x0F0F_0F0F;
    let m2 = vdupq_n_u8(3);
    let four = vdupq_n_u8(4);
    let off4 = vdupq_n_s8(4);
    let zero = vdupq_n_s32(0);
    let mut sumv = vdupq_n_f32(0.0);
    for i in 0..nb {
        let blk = w.add(i * 110);
        let hma = vld1q_u8(blk);
        let hmb = vld1q_u8(blk.add(16));
        let mut q = blk.add(32);
        let d = y[i].d * f16_to_f32_hw(read_u16_le(blk.add(108)));
        let s0 = read_u32_le(blk.add(96));
        let s1 = read_u32_le(blk.add(100));
        let tmp = read_u32_le(blk.add(104));
        let aux = [
            (s0 & KMASK2) | (((tmp >> 0) & KMASK1) << 4),
            (s1 & KMASK2) | (((tmp >> 2) & KMASK1) << 4),
            ((s0 >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4),
            ((s1 >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4),
        ];
        let mut scales = [0i32; 16];
        for wi in 0..4 {
            let bs = aux[wi].to_le_bytes();
            for bi in 0..4 {
                scales[wi * 4 + bi] = (bs[bi] as i8 as i32) - 32;
            }
        }
        let mut q8 = y[i].qs.as_ptr();
        let mut vsumi = zero;
        let mut is = 0usize;
        let mut mbit = vdupq_n_u8(1);
        for _n in 0..2 {
            let mut qa = vld1q_u8(q);
            let mut qb = vld1q_u8(q.add(16));
            for _j in 0..4 {
                let ha = vandq_u8(vceqq_u8(vandq_u8(hma, mbit), mbit), four);
                let hb = vandq_u8(vceqq_u8(vandq_u8(hmb, mbit), mbit), four);
                let q3a = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(qa, m2), ha)), off4);
                let q3b = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(qb, m2), hb)), off4);
                let pa = vdotq_s32(zero, q3a, vld1q_s8(q8));
                let pb = vdotq_s32(zero, q3b, vld1q_s8(q8.add(16)));
                vsumi = vmlaq_s32(vsumi, pa, vdupq_n_s32(scales[is]));
                vsumi = vmlaq_s32(vsumi, pb, vdupq_n_s32(scales[is + 1]));
                qa = vshrq_n_u8::<2>(qa);
                qb = vshrq_n_u8::<2>(qb);
                q8 = q8.add(32);
                is += 2;
                mbit = vshlq_n_u8::<1>(mbit);
            }
            q = q.add(32);
        }
        sumv = vfmaq_f32(sumv, vdupq_n_f32(d), vcvtq_f32_s32(vsumi));
    }
    vaddvq_f32(sumv)
}

#[target_feature(enable = "neon", enable = "dotprod")]
pub(crate) unsafe fn dot_iq4_xs_q8_k_neon(w: *const u8, y: &[BlockQ8K], nb: usize) -> f32 {
    let lut = vld1q_s8(KVALUES_IQ4NL.as_ptr());
    let m4 = vdupq_n_u8(0x0F);
    let zero = vdupq_n_s32(0);
    let mut sumv = vdupq_n_f32(0.0);
    for i in 0..nb {
        let blk = w.add(i * 136);
        if i + 2 < nb {
            prefetch_l1(w.add((i + 2) * 136));
        }
        let d = y[i].d * f16_to_f32_hw(read_u16_le(blk));
        let scales_h = read_u16_le(blk.add(2)) as u32;
        let scales_l = read_u32_le(blk.add(4));
        let mut qs = blk.add(8);
        let mut q8 = y[i].qs.as_ptr();
        let mut vsumi = zero;
        for ib in 0..8usize {
            let ls = ((((scales_l >> (ib * 4)) & 0x0F) | (((scales_h >> (ib * 2)) & 3) << 4)) as i32) - 32;
            let raw = vld1q_u8(qs);
            let q0 = vqtbl1q_s8(lut, vandq_u8(raw, m4));
            let q1 = vqtbl1q_s8(lut, vshrq_n_u8::<4>(raw));
            let p = vdotq_s32(vdotq_s32(zero, q0, vld1q_s8(q8)), q1, vld1q_s8(q8.add(16)));
            vsumi = vmlaq_s32(vsumi, p, vdupq_n_s32(ls));
            qs = qs.add(16);
            q8 = q8.add(32);
        }
        sumv = vfmaq_f32(sumv, vdupq_n_f32(d), vcvtq_f32_s32(vsumi));
    }
    vaddvq_f32(sumv)
}

#[target_feature(enable = "neon", enable = "dotprod")]
pub(crate) unsafe fn dot_iq4_xs_q8_k_x2_neon(w0: *const u8, w1: *const u8, y: &[BlockQ8K], nb: usize) -> (f32, f32) {
    let lut = vld1q_s8(KVALUES_IQ4NL.as_ptr());
    let m4 = vdupq_n_u8(0x0F);
    let zero = vdupq_n_s32(0);
    let mut sum0 = vdupq_n_f32(0.0);
    let mut sum1 = vdupq_n_f32(0.0);
    for i in 0..nb {
        let b0 = w0.add(i * 136);
        let b1 = w1.add(i * 136);
        if i + 2 < nb {
            prefetch_l1(w0.add((i + 2) * 136));
            prefetch_l1(w1.add((i + 2) * 136));
        }
        let yd = y[i].d;
        let d0 = yd * f16_to_f32_hw(read_u16_le(b0));
        let d1 = yd * f16_to_f32_hw(read_u16_le(b1));
        let sh0 = read_u16_le(b0.add(2)) as u32;
        let sh1 = read_u16_le(b1.add(2)) as u32;
        let sl0 = read_u32_le(b0.add(4));
        let sl1 = read_u32_le(b1.add(4));
        let mut qs0 = b0.add(8);
        let mut qs1 = b1.add(8);
        let mut q8 = y[i].qs.as_ptr();
        let mut si0 = zero;
        let mut si1 = zero;
        for ib in 0..8usize {
            let ls0 = ((((sl0 >> (ib * 4)) & 0x0F) | (((sh0 >> (ib * 2)) & 3) << 4)) as i32) - 32;
            let ls1 = ((((sl1 >> (ib * 4)) & 0x0F) | (((sh1 >> (ib * 2)) & 3) << 4)) as i32) - 32;
            let y0 = vld1q_s8(q8);
            let y1 = vld1q_s8(q8.add(16));

            let r0 = vld1q_u8(qs0);
            let pa = vdotq_s32(
                vdotq_s32(zero, vqtbl1q_s8(lut, vandq_u8(r0, m4)), y0),
                vqtbl1q_s8(lut, vshrq_n_u8::<4>(r0)),
                y1,
            );
            si0 = vmlaq_s32(si0, pa, vdupq_n_s32(ls0));

            let r1 = vld1q_u8(qs1);
            let pb = vdotq_s32(
                vdotq_s32(zero, vqtbl1q_s8(lut, vandq_u8(r1, m4)), y0),
                vqtbl1q_s8(lut, vshrq_n_u8::<4>(r1)),
                y1,
            );
            si1 = vmlaq_s32(si1, pb, vdupq_n_s32(ls1));

            qs0 = qs0.add(16);
            qs1 = qs1.add(16);
            q8 = q8.add(32);
        }
        sum0 = vfmaq_f32(sum0, vdupq_n_f32(d0), vcvtq_f32_s32(si0));
        sum1 = vfmaq_f32(sum1, vdupq_n_f32(d1), vcvtq_f32_s32(si1));
    }
    (vaddvq_f32(sum0), vaddvq_f32(sum1))
}

#[target_feature(enable = "neon", enable = "dotprod")]
pub(crate) unsafe fn dot_iq4_xs_q8_k_m4_neon(w: *const u8, ys: [*const BlockQ8K; 4], nb: usize) -> [f32; 4] {
    let lut = vld1q_s8(KVALUES_IQ4NL.as_ptr());
    let m4 = vdupq_n_u8(0x0F);
    let zero = vdupq_n_s32(0);
    let mut sum = [vdupq_n_f32(0.0); 4];
    for i in 0..nb {
        let blk = w.add(i * 136);
        if i + 2 < nb {
            prefetch_l1(w.add((i + 2) * 136));
        }
        let wd = f16_to_f32_hw(read_u16_le(blk));
        let sh = read_u16_le(blk.add(2)) as u32;
        let sl = read_u32_le(blk.add(4));
        let mut qs = blk.add(8);
        let mut si = [zero; 4];
        for ib in 0..8usize {
            let vls = vdupq_n_s32(((((sl >> (ib * 4)) & 0x0F) | (((sh >> (ib * 2)) & 3) << 4)) as i32) - 32);
            let raw = vld1q_u8(qs);
            let q0 = vqtbl1q_s8(lut, vandq_u8(raw, m4));
            let q1 = vqtbl1q_s8(lut, vshrq_n_u8::<4>(raw));
            let off = ib * 32;
            for t in 0..4 {
                let q8 = (*ys[t].add(i)).qs.as_ptr().add(off);
                let p = vdotq_s32(vdotq_s32(zero, q0, vld1q_s8(q8)), q1, vld1q_s8(q8.add(16)));
                si[t] = vmlaq_s32(si[t], p, vls);
            }
            qs = qs.add(16);
        }
        for t in 0..4 {
            sum[t] = vfmaq_f32(sum[t], vdupq_n_f32(wd * (*ys[t].add(i)).d), vcvtq_f32_s32(si[t]));
        }
    }
    [vaddvq_f32(sum[0]), vaddvq_f32(sum[1]), vaddvq_f32(sum[2]), vaddvq_f32(sum[3])]
}

#[target_feature(enable = "neon", enable = "dotprod")]
pub(crate) unsafe fn dot_iq4_xs_q8_k_m8_neon(w: *const u8, ys: [*const BlockQ8K; 8], nb: usize) -> [f32; 8] {
    let lut = vld1q_s8(KVALUES_IQ4NL.as_ptr());
    let m4 = vdupq_n_u8(0x0F);
    let zero = vdupq_n_s32(0);
    let mut sum = [vdupq_n_f32(0.0); 8];
    for i in 0..nb {
        let blk = w.add(i * 136);
        if i + 2 < nb {
            prefetch_l1(w.add((i + 2) * 136));
        }
        let wd = f16_to_f32_hw(read_u16_le(blk));
        let sh = read_u16_le(blk.add(2)) as u32;
        let sl = read_u32_le(blk.add(4));
        let mut qs = blk.add(8);
        let mut si = [zero; 8];
        for ib in 0..8usize {
            let vls = vdupq_n_s32(((((sl >> (ib * 4)) & 0x0F) | (((sh >> (ib * 2)) & 3) << 4)) as i32) - 32);
            let raw = vld1q_u8(qs);
            let q0 = vqtbl1q_s8(lut, vandq_u8(raw, m4));
            let q1 = vqtbl1q_s8(lut, vshrq_n_u8::<4>(raw));
            let off = ib * 32;
            for t in 0..8 {
                let q8 = (*ys[t].add(i)).qs.as_ptr().add(off);
                let p = vdotq_s32(vdotq_s32(zero, q0, vld1q_s8(q8)), q1, vld1q_s8(q8.add(16)));
                si[t] = vmlaq_s32(si[t], p, vls);
            }
            qs = qs.add(16);
        }
        for t in 0..8 {
            sum[t] = vfmaq_f32(sum[t], vdupq_n_f32(wd * (*ys[t].add(i)).d), vcvtq_f32_s32(si[t]));
        }
    }
    let mut out = [0.0f32; 8];
    for t in 0..8 {
        out[t] = vaddvq_f32(sum[t]);
    }
    out
}

#[target_feature(enable = "neon", enable = "dotprod")]
pub(crate) unsafe fn dot_iq3_s_q8_k_neon(w: *const u8, y: &[BlockQ8K], nb: usize) -> f32 {
    let zero = vdupq_n_s32(0);
    let mut sum = 0.0f32;
    for i in 0..nb {
        let blk = w.add(i * 110);
        let d = y[i].d * f16_to_f32_hw(read_u16_le(blk));
        let mut qs = blk.add(2);
        let mut qh = blk.add(66);
        let mut signs = blk.add(74);
        let scales = blk.add(106);
        let mut q8 = y[i].qs.as_ptr();
        let mut sumi = 0i32;
        for ib32 in (0..8usize).step_by(2) {
            let sc_b = *scales.add(ib32 / 2);
            let sc1 = (1 + 2 * (sc_b & 0x0F)) as i32;
            let sc2 = (1 + 2 * (sc_b >> 4)) as i32;
            for half in 0..2usize {
                let qhb = *qh.add(half) as usize;
                let sc = if half == 0 { sc1 } else { sc2 };
                let mut gbuf = [0u32; 8];
                let mut sbuf = [0i8; 32];
                for l in 0..4usize {
                    let idx1 = (*qs.add(2 * l) as usize) | ((qhb << (8 - 2 * l)) & 256);
                    let idx2 = (*qs.add(2 * l + 1) as usize) | ((qhb << (7 - 2 * l)) & 256);
                    gbuf[2 * l] = IQ3S_GRID[idx1];
                    gbuf[2 * l + 1] = IQ3S_GRID[idx2];
                    let sb = *signs.add(l);
                    for j in 0..8usize {
                        let yv = *q8.add(l * 8 + j) as i32;
                        sbuf[l * 8 + j] = if (sb & (1u8 << j)) != 0 {
                            (-yv).clamp(-128, 127) as i8
                        } else {
                            yv as i8
                        };
                    }
                }
                let gp = gbuf.as_ptr() as *const i8;
                let sp = sbuf.as_ptr();
                let p = vdotq_s32(
                    vdotq_s32(zero, vld1q_s8(gp), vld1q_s8(sp)),
                    vld1q_s8(gp.add(16)),
                    vld1q_s8(sp.add(16)),
                );
                sumi += sc * vaddvq_s32(p);
                qs = qs.add(8);
                signs = signs.add(4);
                q8 = q8.add(32);
            }
            qh = qh.add(2);
        }
        sum = d.mul_add(sumi as f32, sum);
    }
    sum
}

// ============================================================================
// Activation & F16 Conversion NEON Kernels
// ============================================================================

pub(crate) unsafe fn silu_f32_neon_slice(src: *const f32, dst: *mut f32, n: usize) {
    let one = vdupq_n_f32(1.0);
    let mut i = 0;
    while i + 16 <= n {
        for u in 0..4 {
            let off = i + u * 4;
            let x = vld1q_f32(src.add(off));
            let denom = vaddq_f32(one, exp_f32_neon(vnegq_f32(x)));
            vst1q_f32(dst.add(off), vdivq_f32(x, denom));
        }
        i += 16;
    }
    while i + 4 <= n {
        let x = vld1q_f32(src.add(i));
        let denom = vaddq_f32(one, exp_f32_neon(vnegq_f32(x)));
        vst1q_f32(dst.add(i), vdivq_f32(x, denom));
        i += 4;
    }
    while i < n {
        let x = *src.add(i);
        *dst.add(i) = x / (1.0f32 + (-x).exp());
        i += 1;
    }
}

pub(crate) unsafe fn sigmoid_f32_neon_slice(src: *const f32, dst: *mut f32, n: usize) {
    let one = vdupq_n_f32(1.0);
    let mut i = 0;
    while i + 16 <= n {
        for u in 0..4 {
            let off = i + u * 4;
            let x = vld1q_f32(src.add(off));
            let denom = vaddq_f32(one, exp_f32_neon(vnegq_f32(x)));
            vst1q_f32(dst.add(off), vdivq_f32(one, denom));
        }
        i += 16;
    }
    while i + 4 <= n {
        let x = vld1q_f32(src.add(i));
        let denom = vaddq_f32(one, exp_f32_neon(vnegq_f32(x)));
        vst1q_f32(dst.add(i), vdivq_f32(one, denom));
        i += 4;
    }
    while i < n {
        let x = *src.add(i);
        *dst.add(i) = 1.0f32 / (1.0f32 + (-x).exp());
        i += 1;
    }
}

pub(crate) unsafe fn f16_to_f32_neon_slice(src: *const u16, dst: *mut f32, n: usize) {
    let mut i = 0;
    while i + 8 <= n {
        let (lo, hi) = load_f16x8_as_f32x4_pair(src.add(i));
        vst1q_f32(dst.add(i), lo);
        vst1q_f32(dst.add(i + 4), hi);
        i += 8;
    }
    while i + 4 <= n {
        vst1q_f32(dst.add(i), load_f16x4_as_f32x4(src.add(i)));
        i += 4;
    }
    while i < n {
        *dst.add(i) = f16_to_f32_hw(*src.add(i));
        i += 1;
    }
}

pub(crate) unsafe fn f32_to_f16_neon_slice(src: *const f32, dst: *mut u16, n: usize) {
    let mut i = 0;
    while i + 4 <= n {
        store_f32x4_as_f16x4(dst.add(i), vld1q_f32(src.add(i)));
        i += 4;
    }
    while i < n {
        *dst.add(i) = super::f32_to_f16(*src.add(i));
        i += 1;
    }
}

// ============================================================================
// DeltaNet & GQA Head Kernels in NEON + Hardware FP16
// ============================================================================

pub(crate) unsafe fn deltanet_head_step_128_neon(
    s_head: *mut f32,
    q: *const f32,
    k: *const f32,
    v: *const f32,
    z_silu: *const f32,
    ssm_norm: *const f32,
    out: *mut f32,
    expg: f32,
    beta: f32,
    scale: f32,
    eps: f64,
) {
    let v_expg = vdupq_n_f32(expg);
    let mut sum_sq = 0.0f64;
    for r in 0..128usize {
        let row = s_head.add(r * 128);
        let mut d0 = vdupq_n_f32(0.0);
        let mut d1 = vdupq_n_f32(0.0);
        let mut d2 = vdupq_n_f32(0.0);
        let mut d3 = vdupq_n_f32(0.0);
        let mut c = 0usize;
        while c < 128 {
            let s0 = vmulq_f32(vld1q_f32(row.add(c)), v_expg);
            let s1 = vmulq_f32(vld1q_f32(row.add(c + 4)), v_expg);
            let s2 = vmulq_f32(vld1q_f32(row.add(c + 8)), v_expg);
            let s3 = vmulq_f32(vld1q_f32(row.add(c + 12)), v_expg);
            vst1q_f32(row.add(c), s0);
            vst1q_f32(row.add(c + 4), s1);
            vst1q_f32(row.add(c + 8), s2);
            vst1q_f32(row.add(c + 12), s3);
            d0 = vfmaq_f32(d0, s0, vld1q_f32(k.add(c)));
            d1 = vfmaq_f32(d1, s1, vld1q_f32(k.add(c + 4)));
            d2 = vfmaq_f32(d2, s2, vld1q_f32(k.add(c + 8)));
            d3 = vfmaq_f32(d3, s3, vld1q_f32(k.add(c + 12)));
            c += 16;
        }
        let sk_r = vaddvq_f32(vaddq_f32(vaddq_f32(d0, d1), vaddq_f32(d2, d3)));
        let v_delta = vdupq_n_f32((*v.add(r) - sk_r) * beta);
        let mut a0 = vdupq_n_f32(0.0);
        let mut a1 = vdupq_n_f32(0.0);
        let mut a2 = vdupq_n_f32(0.0);
        let mut a3 = vdupq_n_f32(0.0);
        c = 0;
        while c < 128 {
            let s0 = vfmaq_f32(vld1q_f32(row.add(c)), v_delta, vld1q_f32(k.add(c)));
            let s1 = vfmaq_f32(vld1q_f32(row.add(c + 4)), v_delta, vld1q_f32(k.add(c + 4)));
            let s2 = vfmaq_f32(vld1q_f32(row.add(c + 8)), v_delta, vld1q_f32(k.add(c + 8)));
            let s3 = vfmaq_f32(vld1q_f32(row.add(c + 12)), v_delta, vld1q_f32(k.add(c + 12)));
            vst1q_f32(row.add(c), s0);
            vst1q_f32(row.add(c + 4), s1);
            vst1q_f32(row.add(c + 8), s2);
            vst1q_f32(row.add(c + 12), s3);
            a0 = vfmaq_f32(a0, s0, vld1q_f32(q.add(c)));
            a1 = vfmaq_f32(a1, s1, vld1q_f32(q.add(c + 4)));
            a2 = vfmaq_f32(a2, s2, vld1q_f32(q.add(c + 8)));
            a3 = vfmaq_f32(a3, s3, vld1q_f32(q.add(c + 12)));
            c += 16;
        }
        let ov = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3))) * scale;
        *out.add(r) = ov;
        sum_sq += (ov as f64) * (ov as f64);
    }
    let v_inv = vdupq_n_f32((sum_sq / 128.0 + eps).sqrt().recip() as f32);
    let mut c = 0usize;
    while c < 128 {
        let ov = vmulq_f32(vld1q_f32(out.add(c)), v_inv);
        let nw = vld1q_f32(ssm_norm.add(c));
        let zv = vld1q_f32(z_silu.add(c));
        vst1q_f32(out.add(c), vmulq_f32(vmulq_f32(ov, nw), zv));
        c += 4;
    }
}

pub(crate) unsafe fn deltanet_head_replay_128_neon(
    s_head: *mut f32,
    k: *const f32,
    v: *const f32,
    expg: f32,
    beta: f32,
) {
    let v_expg = vdupq_n_f32(expg);
    for r in 0..128usize {
        let row = s_head.add(r * 128);
        let mut d0 = vdupq_n_f32(0.0);
        let mut d1 = vdupq_n_f32(0.0);
        let mut d2 = vdupq_n_f32(0.0);
        let mut d3 = vdupq_n_f32(0.0);
        let mut c = 0usize;
        while c < 128 {
            let s0 = vmulq_f32(vld1q_f32(row.add(c)), v_expg);
            let s1 = vmulq_f32(vld1q_f32(row.add(c + 4)), v_expg);
            let s2 = vmulq_f32(vld1q_f32(row.add(c + 8)), v_expg);
            let s3 = vmulq_f32(vld1q_f32(row.add(c + 12)), v_expg);
            vst1q_f32(row.add(c), s0);
            vst1q_f32(row.add(c + 4), s1);
            vst1q_f32(row.add(c + 8), s2);
            vst1q_f32(row.add(c + 12), s3);
            d0 = vfmaq_f32(d0, s0, vld1q_f32(k.add(c)));
            d1 = vfmaq_f32(d1, s1, vld1q_f32(k.add(c + 4)));
            d2 = vfmaq_f32(d2, s2, vld1q_f32(k.add(c + 8)));
            d3 = vfmaq_f32(d3, s3, vld1q_f32(k.add(c + 12)));
            c += 16;
        }
        let sk_r = vaddvq_f32(vaddq_f32(vaddq_f32(d0, d1), vaddq_f32(d2, d3)));
        let v_delta = vdupq_n_f32((*v.add(r) - sk_r) * beta);
        c = 0;
        while c < 128 {
            vst1q_f32(row.add(c), vfmaq_f32(vld1q_f32(row.add(c)), v_delta, vld1q_f32(k.add(c))));
            vst1q_f32(row.add(c + 4), vfmaq_f32(vld1q_f32(row.add(c + 4)), v_delta, vld1q_f32(k.add(c + 4))));
            vst1q_f32(row.add(c + 8), vfmaq_f32(vld1q_f32(row.add(c + 8)), v_delta, vld1q_f32(k.add(c + 8))));
            vst1q_f32(row.add(c + 12), vfmaq_f32(vld1q_f32(row.add(c + 12)), v_delta, vld1q_f32(k.add(c + 12))));
            c += 16;
        }
    }
}

pub(crate) unsafe fn gqa_head_neon(
    q_h: *const f32,
    gate_h: *const f32,
    kv_k: *const u16,
    kv_v: *const u16,
    out_h: *mut f32,
    seq_len: usize,
    kv_stride: usize,
    kv_off: usize,
    head_dim: usize,
    scale: f32,
    scores: &mut [f32],
) {
    let mut max_s = -1e30f64;
    for s in 0..seq_len {
        let kp = kv_k.add(s * kv_stride + kv_off);
        let mut a0 = vdupq_n_f32(0.0);
        let mut a1 = vdupq_n_f32(0.0);
        let mut a2 = vdupq_n_f32(0.0);
        let mut a3 = vdupq_n_f32(0.0);
        let mut c = 0usize;
        while c + 16 <= head_dim {
            let (k0, k1) = load_f16x8_as_f32x4_pair(kp.add(c));
            let (k2, k3) = load_f16x8_as_f32x4_pair(kp.add(c + 8));
            a0 = vfmaq_f32(a0, vld1q_f32(q_h.add(c)), k0);
            a1 = vfmaq_f32(a1, vld1q_f32(q_h.add(c + 4)), k1);
            a2 = vfmaq_f32(a2, vld1q_f32(q_h.add(c + 8)), k2);
            a3 = vfmaq_f32(a3, vld1q_f32(q_h.add(c + 12)), k3);
            c += 16;
        }
        while c + 4 <= head_dim {
            let k0 = load_f16x4_as_f32x4(kp.add(c));
            a0 = vfmaq_f32(a0, vld1q_f32(q_h.add(c)), k0);
            c += 4;
        }
        let mut dot = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
        while c < head_dim {
            dot = (*q_h.add(c)).mul_add(f16_to_f32_hw(*kp.add(c)), dot);
            c += 1;
        }
        let sc = (dot as f64) * (scale as f64);
        if sc > max_s {
            max_s = sc;
        }
        scores[s] = sc as f32;
    }

    let mut sum_exp = 0.0f64;
    for s in 0..seq_len {
        let e = ((scores[s] as f64) - max_s).exp();
        sum_exp += e;
        scores[s] = e as f32;
    }
    let inv_sum = (1.0 / sum_exp) as f32;
    for s in 0..seq_len {
        scores[s] *= inv_sum;
    }

    std::ptr::write_bytes(out_h, 0, head_dim);
    for s in 0..seq_len {
        let w = scores[s];
        let vw = vdupq_n_f32(w);
        let vp = kv_v.add(s * kv_stride + kv_off);
        let mut c = 0usize;
        while c + 16 <= head_dim {
            let (v0, v1) = load_f16x8_as_f32x4_pair(vp.add(c));
            let (v2, v3) = load_f16x8_as_f32x4_pair(vp.add(c + 8));
            vst1q_f32(out_h.add(c), vfmaq_f32(vld1q_f32(out_h.add(c)), vw, v0));
            vst1q_f32(out_h.add(c + 4), vfmaq_f32(vld1q_f32(out_h.add(c + 4)), vw, v1));
            vst1q_f32(out_h.add(c + 8), vfmaq_f32(vld1q_f32(out_h.add(c + 8)), vw, v2));
            vst1q_f32(out_h.add(c + 12), vfmaq_f32(vld1q_f32(out_h.add(c + 12)), vw, v3));
            c += 16;
        }
        while c + 4 <= head_dim {
            let v0 = load_f16x4_as_f32x4(vp.add(c));
            vst1q_f32(out_h.add(c), vfmaq_f32(vld1q_f32(out_h.add(c)), vw, v0));
            c += 4;
        }
        while c < head_dim {
            *out_h.add(c) = w.mul_add(f16_to_f32_hw(*vp.add(c)), *out_h.add(c));
            c += 1;
        }
    }

    let one = vdupq_n_f32(1.0);
    let mut c = 0usize;
    while c + 4 <= head_dim {
        let g = vld1q_f32(gate_h.add(c));
        let sig = vdivq_f32(one, vaddq_f32(one, exp_f32_neon(vnegq_f32(g))));
        vst1q_f32(out_h.add(c), vmulq_f32(vld1q_f32(out_h.add(c)), sig));
        c += 4;
    }
    while c < head_dim {
        let sig = 1.0f32 / (1.0f32 + (-*gate_h.add(c)).exp());
        *out_h.add(c) *= sig;
        c += 1;
    }
}

// ============================================================================
// Exact F32 Dequant-Once + 4x16 NEON FMA Tiled Prefill Matmul (M >= 12)
// ============================================================================

#[inline]
unsafe fn microkernel_4x16_f32_neon(
    a_ptr: *const f32,
    lda: usize,
    b_panel: *const f32, // [256 x 16] contiguous row-major
    c_ptr: *mut f32,
    ldc: usize,
    m_rows: usize,
    first_k: bool,
) {
    let mut r = 0usize;
    while r + 4 <= m_rows {
        let a0 = a_ptr.add(r * lda);
        let a1 = a_ptr.add((r + 1) * lda);
        let a2 = a_ptr.add((r + 2) * lda);
        let a3 = a_ptr.add((r + 3) * lda);
        let c0 = c_ptr.add(r * ldc);
        let c1 = c_ptr.add((r + 1) * ldc);
        let c2 = c_ptr.add((r + 2) * ldc);
        let c3 = c_ptr.add((r + 3) * ldc);

        let (mut acc00, mut acc01, mut acc02, mut acc03, mut acc10, mut acc11, mut acc12, mut acc13,
             mut acc20, mut acc21, mut acc22, mut acc23, mut acc30, mut acc31, mut acc32, mut acc33) =
            if first_k {
                let z = vdupq_n_f32(0.0);
                (z, z, z, z, z, z, z, z, z, z, z, z, z, z, z, z)
            } else {
                (
                    vld1q_f32(c0), vld1q_f32(c0.add(4)), vld1q_f32(c0.add(8)), vld1q_f32(c0.add(12)),
                    vld1q_f32(c1), vld1q_f32(c1.add(4)), vld1q_f32(c1.add(8)), vld1q_f32(c1.add(12)),
                    vld1q_f32(c2), vld1q_f32(c2.add(4)), vld1q_f32(c2.add(8)), vld1q_f32(c2.add(12)),
                    vld1q_f32(c3), vld1q_f32(c3.add(4)), vld1q_f32(c3.add(8)), vld1q_f32(c3.add(12)),
                )
            };

        for kk in 0..256usize {
            let bp = b_panel.add(kk * 16);
            let b0 = vld1q_f32(bp);
            let b1 = vld1q_f32(bp.add(4));
            let b2 = vld1q_f32(bp.add(8));
            let b3 = vld1q_f32(bp.add(12));

            let va0 = vdupq_n_f32(*a0.add(kk));
            acc00 = vfmaq_f32(acc00, va0, b0);
            acc01 = vfmaq_f32(acc01, va0, b1);
            acc02 = vfmaq_f32(acc02, va0, b2);
            acc03 = vfmaq_f32(acc03, va0, b3);

            let va1 = vdupq_n_f32(*a1.add(kk));
            acc10 = vfmaq_f32(acc10, va1, b0);
            acc11 = vfmaq_f32(acc11, va1, b1);
            acc12 = vfmaq_f32(acc12, va1, b2);
            acc13 = vfmaq_f32(acc13, va1, b3);

            let va2 = vdupq_n_f32(*a2.add(kk));
            acc20 = vfmaq_f32(acc20, va2, b0);
            acc21 = vfmaq_f32(acc21, va2, b1);
            acc22 = vfmaq_f32(acc22, va2, b2);
            acc23 = vfmaq_f32(acc23, va2, b3);

            let va3 = vdupq_n_f32(*a3.add(kk));
            acc30 = vfmaq_f32(acc30, va3, b0);
            acc31 = vfmaq_f32(acc31, va3, b1);
            acc32 = vfmaq_f32(acc32, va3, b2);
            acc33 = vfmaq_f32(acc33, va3, b3);
        }

        vst1q_f32(c0, acc00);
        vst1q_f32(c0.add(4), acc01);
        vst1q_f32(c0.add(8), acc02);
        vst1q_f32(c0.add(12), acc03);
        vst1q_f32(c1, acc10);
        vst1q_f32(c1.add(4), acc11);
        vst1q_f32(c1.add(8), acc12);
        vst1q_f32(c1.add(12), acc13);
        vst1q_f32(c2, acc20);
        vst1q_f32(c2.add(4), acc21);
        vst1q_f32(c2.add(8), acc22);
        vst1q_f32(c2.add(12), acc23);
        vst1q_f32(c3, acc30);
        vst1q_f32(c3.add(4), acc31);
        vst1q_f32(c3.add(8), acc32);
        vst1q_f32(c3.add(12), acc33);
        r += 4;
    }
    while r < m_rows {
        let a0 = a_ptr.add(r * lda);
        let c0 = c_ptr.add(r * ldc);
        let (mut acc0, mut acc1, mut acc2, mut acc3) = if first_k {
            let z = vdupq_n_f32(0.0);
            (z, z, z, z)
        } else {
            (vld1q_f32(c0), vld1q_f32(c0.add(4)), vld1q_f32(c0.add(8)), vld1q_f32(c0.add(12)))
        };
        for kk in 0..256usize {
            let bp = b_panel.add(kk * 16);
            let va0 = vdupq_n_f32(*a0.add(kk));
            acc0 = vfmaq_f32(acc0, va0, vld1q_f32(bp));
            acc1 = vfmaq_f32(acc1, va0, vld1q_f32(bp.add(4)));
            acc2 = vfmaq_f32(acc2, va0, vld1q_f32(bp.add(8)));
            acc3 = vfmaq_f32(acc3, va0, vld1q_f32(bp.add(12)));
        }
        vst1q_f32(c0, acc0);
        vst1q_f32(c0.add(4), acc1);
        vst1q_f32(c0.add(8), acc2);
        vst1q_f32(c0.add(12), acc3);
        r += 1;
    }
}

// ============================================================================
// NEON SIMD 256-Element Superblock Dequantizers (for M >= 12 Prefill)
// ============================================================================

#[inline(always)]
unsafe fn store_i8x16_scaled(q: int8x16_t, scale: float32x4_t, dst: *mut f32) {
    let lo16 = vmovl_s8(vget_low_s8(q));
    let hi16 = vmovl_high_s8(q);
    vst1q_f32(dst, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16))), scale));
    vst1q_f32(dst.add(4), vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(lo16)), scale));
    vst1q_f32(dst.add(8), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16))), scale));
    vst1q_f32(dst.add(12), vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(hi16)), scale));
}

#[inline(always)]
unsafe fn store_u8x16_scaled_sub(q: uint8x16_t, scale: float32x4_t, sub: float32x4_t, dst: *mut f32) {
    let lo16 = vmovl_u8(vget_low_u8(q));
    let hi16 = vmovl_high_u8(q);
    vst1q_f32(dst, vsubq_f32(vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo16))), scale), sub));
    vst1q_f32(dst.add(4), vsubq_f32(vmulq_f32(vcvtq_f32_u32(vmovl_high_u16(lo16)), scale), sub));
    vst1q_f32(dst.add(8), vsubq_f32(vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi16))), scale), sub));
    vst1q_f32(dst.add(12), vsubq_f32(vmulq_f32(vcvtq_f32_u32(vmovl_high_u16(hi16)), scale), sub));
}

#[inline]
unsafe fn dequant_256_neon(ty: u64, src: *const u8, dst: *mut f32) {
    match ty {
        super::GGML_TYPE_IQ4_XS => {
            let lut = vld1q_s8(KVALUES_IQ4NL.as_ptr());
            let m4 = vdupq_n_u8(0x0F);
            let d = f16_to_f32_hw(read_u16_le(src));
            let sh = read_u16_le(src.add(2)) as u32;
            let sl = read_u32_le(src.add(4));
            let qs = src.add(8);
            for ib in 0..8usize {
                let ls = ((((sl >> (ib * 4)) & 0x0F) | (((sh >> (ib * 2)) & 3) << 4)) as i32) - 32;
                let dl = vdupq_n_f32(d * (ls as f32));
                let raw = vld1q_u8(qs.add(ib * 16));
                store_i8x16_scaled(vqtbl1q_s8(lut, vandq_u8(raw, m4)), dl, dst.add(ib * 32));
                store_i8x16_scaled(vqtbl1q_s8(lut, vshrq_n_u8::<4>(raw)), dl, dst.add(ib * 32 + 16));
            }
        }
        super::GGML_TYPE_Q4_K => {
            let m4 = vdupq_n_u8(0x0F);
            let d = f16_to_f32_hw(read_u16_le(src));
            let dmin = f16_to_f32_hw(read_u16_le(src.add(2)));
            let (sc, mn) = decode_scales_mins_k4(src.add(4));
            let qs = src.add(16);
            for j in 0..4usize {
                let d1 = vdupq_n_f32(d * (sc[j * 2] as f32));
                let m1 = vdupq_n_f32(dmin * (mn[j * 2] as f32));
                let d2 = vdupq_n_f32(d * (sc[j * 2 + 1] as f32));
                let m2 = vdupq_n_f32(dmin * (mn[j * 2 + 1] as f32));
                let r0 = vld1q_u8(qs.add(j * 32));
                let r1 = vld1q_u8(qs.add(j * 32 + 16));
                store_u8x16_scaled_sub(vandq_u8(r0, m4), d1, m1, dst.add(j * 64));
                store_u8x16_scaled_sub(vandq_u8(r1, m4), d1, m1, dst.add(j * 64 + 16));
                store_u8x16_scaled_sub(vshrq_n_u8::<4>(r0), d2, m2, dst.add(j * 64 + 32));
                store_u8x16_scaled_sub(vshrq_n_u8::<4>(r1), d2, m2, dst.add(j * 64 + 48));
            }
        }
        super::GGML_TYPE_Q5_K => {
            let m4 = vdupq_n_u8(0x0F);
            let m1 = vdupq_n_u8(0x01);
            let m2 = vdupq_n_u8(0x02);
            let d = f16_to_f32_hw(read_u16_le(src));
            let dmin = f16_to_f32_hw(read_u16_le(src.add(2)));
            let (sc, mn) = decode_scales_mins_k4(src.add(4));
            let mut qh0 = vld1q_u8(src.add(16));
            let mut qh1 = vld1q_u8(src.add(32));
            let ql = src.add(48);
            for j in 0..4usize {
                let d1 = vdupq_n_f32(d * (sc[j * 2] as f32));
                let dm1 = vdupq_n_f32(dmin * (mn[j * 2] as f32));
                let d2 = vdupq_n_f32(d * (sc[j * 2 + 1] as f32));
                let dm2 = vdupq_n_f32(dmin * (mn[j * 2 + 1] as f32));
                let r0 = vld1q_u8(ql.add(j * 32));
                let r1 = vld1q_u8(ql.add(j * 32 + 16));
                let q5l0 = vorrq_u8(vandq_u8(r0, m4), vshlq_n_u8::<4>(vandq_u8(qh0, m1)));
                let q5l1 = vorrq_u8(vandq_u8(r1, m4), vshlq_n_u8::<4>(vandq_u8(qh1, m1)));
                let q5h0 = vorrq_u8(vshrq_n_u8::<4>(r0), vshlq_n_u8::<3>(vandq_u8(qh0, m2)));
                let q5h1 = vorrq_u8(vshrq_n_u8::<4>(r1), vshlq_n_u8::<3>(vandq_u8(qh1, m2)));
                store_u8x16_scaled_sub(q5l0, d1, dm1, dst.add(j * 64));
                store_u8x16_scaled_sub(q5l1, d1, dm1, dst.add(j * 64 + 16));
                store_u8x16_scaled_sub(q5h0, d2, dm2, dst.add(j * 64 + 32));
                store_u8x16_scaled_sub(q5h1, d2, dm2, dst.add(j * 64 + 48));
                qh0 = vshrq_n_u8::<2>(qh0);
                qh1 = vshrq_n_u8::<2>(qh1);
            }
        }
        super::GGML_TYPE_Q6_K => {
            let d = f16_to_f32_hw(read_u16_le(src.add(208)));
            let sc = src.add(192) as *const i8;
            for h in 0..2usize {
                let qs = unpack_q6_half(src.add(h * 64), src.add(128 + h * 32));
                for s in 0..8usize {
                    let dl = vdupq_n_f32(d * (*sc.add(h * 8 + s) as f32));
                    store_i8x16_scaled(qs[s], dl, dst.add(h * 128 + s * 16));
                }
            }
        }
        super::GGML_TYPE_Q8_0 => {
            for b in 0..8usize {
                let blk = src.add(b * 34);
                let dl = vdupq_n_f32(f16_to_f32_hw(read_u16_le(blk)));
                store_i8x16_scaled(vld1q_s8(blk.add(2) as *const i8), dl, dst.add(b * 32));
                store_i8x16_scaled(vld1q_s8(blk.add(18) as *const i8), dl, dst.add(b * 32 + 16));
            }
        }
        super::GGML_TYPE_IQ4_NL => {
            let lut = vld1q_s8(KVALUES_IQ4NL.as_ptr());
            let m4 = vdupq_n_u8(0x0F);
            for b in 0..8usize {
                let blk = src.add(b * 18);
                let dl = vdupq_n_f32(f16_to_f32_hw(read_u16_le(blk)));
                let raw = vld1q_u8(blk.add(2));
                store_i8x16_scaled(vqtbl1q_s8(lut, vandq_u8(raw, m4)), dl, dst.add(b * 32));
                store_i8x16_scaled(vqtbl1q_s8(lut, vshrq_n_u8::<4>(raw)), dl, dst.add(b * 32 + 16));
            }
        }
        _ => super::dequantize_row(ty, src, dst, 256),
    }
}

/// Exact F32 tiled NEON+FMA matmul for batched prefill (`M >= 12`, `K % 256 == 0`, `N >= 16`).
/// Dequantizes each weight superblock ONCE per 16 output columns and reuses it across all `M` tokens.
pub(crate) unsafe fn exec_qmatmul_f32_tiled_neon(
    a_ptr: *const f32,
    w_ptr: *const u8,
    c_ptr: *mut f32,
    m: usize,
    n: usize,
    k: usize,
    ty: u64,
    row_bytes: usize,
) {
    let Some((blk_elems, blk_bytes)) = super::ggml_block_info(ty) else {
        return;
    };
    let blks_per_256 = 256 / blk_elems;
    let bytes_per_256 = blks_per_256 * blk_bytes;
    let num_k256 = k / 256;

    let a_addr = a_ptr as usize;
    let w_addr = w_ptr as usize;
    let c_addr = c_ptr as usize;
    let n_tiles = (n + 15) / 16;
    let nt = crate::vec_ops::active_thread_count().min(n_tiles).max(1);

    crate::vec_ops::run_parallel_pool(nt, |tid, nthreads| {
        let t0 = (n_tiles * tid) / nthreads;
        let t1 = (n_tiles * (tid + 1)) / nthreads;
        let a_p = a_addr as *const f32;
        let w_p = w_addr as *const u8;
        let c_p = c_addr as *mut f32;

        let mut deq = [0.0f32; 16 * 256];
        let mut panel = [0.0f32; 256 * 16];

        for tile in t0..t1 {
            let j0 = tile * 16;
            let cols = (n - j0).min(16);
            if cols == 16 {
                for kb in 0..num_k256 {
                    let k_off = kb * 256;
                    let b_off = kb * bytes_per_256;
                    for col in 0..16usize {
                        let src = w_p.add((j0 + col) * row_bytes + b_off);
                        dequant_256_neon(ty, src, deq.as_mut_ptr().add(col * 256));
                    }
                    // Transpose [16 x 256] -> [256 x 16] using NEON 4x4 transposes
                    for cg in 0..4usize {
                        let col0 = cg * 4;
                        let r0 = deq.as_ptr().add(col0 * 256);
                        let r1 = deq.as_ptr().add((col0 + 1) * 256);
                        let r2 = deq.as_ptr().add((col0 + 2) * 256);
                        let r3 = deq.as_ptr().add((col0 + 3) * 256);
                        let mut kk = 0usize;
                        while kk < 256 {
                            let v0 = vld1q_f32(r0.add(kk));
                            let v1 = vld1q_f32(r1.add(kk));
                            let v2 = vld1q_f32(r2.add(kk));
                            let v3 = vld1q_f32(r3.add(kk));
                            let t01 = vzip1q_f32(v0, v1);
                            let t23 = vzip1q_f32(v2, v3);
                            let u01 = vzip2q_f32(v0, v1);
                            let u23 = vzip2q_f32(v2, v3);
                            let out0 = vreinterpretq_f32_f64(vzip1q_f64(vreinterpretq_f64_f32(t01), vreinterpretq_f64_f32(t23)));
                            let out1 = vreinterpretq_f32_f64(vzip2q_f64(vreinterpretq_f64_f32(t01), vreinterpretq_f64_f32(t23)));
                            let out2 = vreinterpretq_f32_f64(vzip1q_f64(vreinterpretq_f64_f32(u01), vreinterpretq_f64_f32(u23)));
                            let out3 = vreinterpretq_f32_f64(vzip2q_f64(vreinterpretq_f64_f32(u01), vreinterpretq_f64_f32(u23)));
                            vst1q_f32(panel.as_mut_ptr().add(kk * 16 + col0), out0);
                            vst1q_f32(panel.as_mut_ptr().add((kk + 1) * 16 + col0), out1);
                            vst1q_f32(panel.as_mut_ptr().add((kk + 2) * 16 + col0), out2);
                            vst1q_f32(panel.as_mut_ptr().add((kk + 3) * 16 + col0), out3);
                            kk += 4;
                        }
                    }
                    microkernel_4x16_f32_neon(
                        a_p.add(k_off),
                        k,
                        panel.as_ptr(),
                        c_p.add(j0),
                        n,
                        m,
                        kb == 0,
                    );
                }
            } else {
                // Edge columns (< 16)
                for r in 0..m {
                    for col in 0..cols {
                        *c_p.add(r * n + j0 + col) = 0.0;
                    }
                }
                for kb in 0..num_k256 {
                    let k_off = kb * 256;
                    let b_off = kb * bytes_per_256;
                    for col in 0..cols {
                        let src = w_p.add((j0 + col) * row_bytes + b_off);
                        super::dequantize_row(ty, src, deq.as_mut_ptr(), 256);
                        for r in 0..m {
                            *c_p.add(r * n + j0 + col) += dot_f32_neon(deq.as_ptr(), a_p.add(r * k + k_off), 256);
                        }
                    }
                }
            }
        }
    });
}
