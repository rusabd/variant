//! ARM64 NEON + FMA accelerated Level-1/2/3 vector and matrix kernels for Apple Silicon & AArch64.

#![allow(unsafe_op_in_unsafe_fn)]

use std::arch::aarch64::*;
use variant_core::guard::{VEC_CLEAR_GEMM_FLAGS, decode_gemm_dims};
use variant_core::{
    VEC_F32_ADD, VEC_F32_AXPY, VEC_F32_DOT, VEC_F32_EXP, VEC_F32_GEMM, VEC_F32_MAX, VEC_F32_MUL,
    VEC_F32_RELU, VEC_F32_RSQRT, VEC_F32_SCALE, VEC_F32_SUM, VEC_F64_ADD, VEC_F64_AXPY,
    VEC_F64_DOT, VEC_F64_EXP, VEC_F64_GEMM, VEC_F64_MAX, VEC_F64_MUL, VEC_F64_RELU, VEC_F64_RSQRT,
    VEC_F64_SCALE, VEC_F64_SUM, VEC_FLAG_TRANS_A, VEC_FLAG_TRANS_B, VEC_FLAG_ZERO_C,
};

use super::{
    VEC_F64_ADD_RELU_FUSED, VEC_MT_CHUNK, VEC_MT_MIN_LEN, active_thread_count, run_parallel_pool,
    safe_parallel_alias,
};

#[inline]
unsafe fn vec_add_f64_slice(pa: *const f64, pb: *const f64, pd: *mut f64, n: usize) {
    let mut i = 0;
    while i + 8 <= n {
        let a0 = vld1q_f64(pa.add(i));
        let b0 = vld1q_f64(pb.add(i));
        let a1 = vld1q_f64(pa.add(i + 2));
        let b1 = vld1q_f64(pb.add(i + 2));
        let a2 = vld1q_f64(pa.add(i + 4));
        let b2 = vld1q_f64(pb.add(i + 4));
        let a3 = vld1q_f64(pa.add(i + 6));
        let b3 = vld1q_f64(pb.add(i + 6));
        vst1q_f64(pd.add(i), vaddq_f64(a0, b0));
        vst1q_f64(pd.add(i + 2), vaddq_f64(a1, b1));
        vst1q_f64(pd.add(i + 4), vaddq_f64(a2, b2));
        vst1q_f64(pd.add(i + 6), vaddq_f64(a3, b3));
        i += 8;
    }
    while i + 2 <= n {
        vst1q_f64(pd.add(i), vaddq_f64(vld1q_f64(pa.add(i)), vld1q_f64(pb.add(i))));
        i += 2;
    }
    while i < n {
        *pd.add(i) = *pa.add(i) + *pb.add(i);
        i += 1;
    }
}

#[inline]
unsafe fn vec_add_relu_f64_slice(pa: *const f64, pb: *const f64, pd: *mut f64, n: usize) {
    let zero = vdupq_n_f64(0.0);
    let mut i = 0;
    while i + 8 <= n {
        for u in 0..4 {
            let off = i + u * 2;
            let s = vaddq_f64(vld1q_f64(pa.add(off)), vld1q_f64(pb.add(off)));
            vst1q_f64(pd.add(off), vmaxq_f64(s, zero));
        }
        i += 8;
    }
    while i + 2 <= n {
        let s = vaddq_f64(vld1q_f64(pa.add(i)), vld1q_f64(pb.add(i)));
        vst1q_f64(pd.add(i), vmaxq_f64(s, zero));
        i += 2;
    }
    while i < n {
        let v = *pa.add(i) + *pb.add(i);
        *pd.add(i) = if v > 0.0 { v } else { 0.0 };
        i += 1;
    }
}

#[inline]
unsafe fn vec_mul_f64_slice(pa: *const f64, pb: *const f64, pd: *mut f64, n: usize) {
    let mut i = 0;
    while i + 8 <= n {
        for u in 0..4 {
            let off = i + u * 2;
            vst1q_f64(pd.add(off), vmulq_f64(vld1q_f64(pa.add(off)), vld1q_f64(pb.add(off))));
        }
        i += 8;
    }
    while i + 2 <= n {
        vst1q_f64(pd.add(i), vmulq_f64(vld1q_f64(pa.add(i)), vld1q_f64(pb.add(i))));
        i += 2;
    }
    while i < n {
        *pd.add(i) = *pa.add(i) * *pb.add(i);
        i += 1;
    }
}

#[inline]
unsafe fn vec_axpy_f64_slice(alpha: f64, pb: *const f64, pd: *mut f64, n: usize) {
    let va = vdupq_n_f64(alpha);
    let mut i = 0;
    while i + 8 <= n {
        for u in 0..4 {
            let off = i + u * 2;
            let vd = vld1q_f64(pd.add(off));
            let vb = vld1q_f64(pb.add(off));
            vst1q_f64(pd.add(off), vfmaq_f64(vd, va, vb));
        }
        i += 8;
    }
    while i + 2 <= n {
        let vd = vld1q_f64(pd.add(i));
        let vb = vld1q_f64(pb.add(i));
        vst1q_f64(pd.add(i), vfmaq_f64(vd, va, vb));
        i += 2;
    }
    while i < n {
        *pd.add(i) = alpha.mul_add(*pb.add(i), *pd.add(i));
        i += 1;
    }
}

#[inline]
unsafe fn vec_dot_f64_slice(pa: *const f64, pb: *const f64, n: usize) -> f64 {
    let mut s0 = vdupq_n_f64(0.0);
    let mut s1 = vdupq_n_f64(0.0);
    let mut s2 = vdupq_n_f64(0.0);
    let mut s3 = vdupq_n_f64(0.0);
    let mut i = 0;
    while i + 8 <= n {
        s0 = vfmaq_f64(s0, vld1q_f64(pa.add(i)), vld1q_f64(pb.add(i)));
        s1 = vfmaq_f64(s1, vld1q_f64(pa.add(i + 2)), vld1q_f64(pb.add(i + 2)));
        s2 = vfmaq_f64(s2, vld1q_f64(pa.add(i + 4)), vld1q_f64(pb.add(i + 4)));
        s3 = vfmaq_f64(s3, vld1q_f64(pa.add(i + 6)), vld1q_f64(pb.add(i + 6)));
        i += 8;
    }
    while i + 2 <= n {
        s0 = vfmaq_f64(s0, vld1q_f64(pa.add(i)), vld1q_f64(pb.add(i)));
        i += 2;
    }
    let s01 = vaddq_f64(s0, s1);
    let s23 = vaddq_f64(s2, s3);
    let mut sum = vaddvq_f64(vaddq_f64(s01, s23));
    while i < n {
        sum = (*pa.add(i)).mul_add(*pb.add(i), sum);
        i += 1;
    }
    sum
}

#[inline]
unsafe fn vec_scale_f64_slice(alpha: f64, pb: *const f64, pd: *mut f64, n: usize) {
    let va = vdupq_n_f64(alpha);
    let mut i = 0;
    while i + 8 <= n {
        for u in 0..4 {
            let off = i + u * 2;
            vst1q_f64(pd.add(off), vmulq_f64(va, vld1q_f64(pb.add(off))));
        }
        i += 8;
    }
    while i + 2 <= n {
        vst1q_f64(pd.add(i), vmulq_f64(va, vld1q_f64(pb.add(i))));
        i += 2;
    }
    while i < n {
        *pd.add(i) = alpha * *pb.add(i);
        i += 1;
    }
}

#[inline]
unsafe fn vec_relu_f64_slice(pa: *const f64, pd: *mut f64, n: usize) {
    let zero = vdupq_n_f64(0.0);
    let mut i = 0;
    while i + 8 <= n {
        for u in 0..4 {
            let off = i + u * 2;
            vst1q_f64(pd.add(off), vmaxq_f64(vld1q_f64(pa.add(off)), zero));
        }
        i += 8;
    }
    while i + 2 <= n {
        vst1q_f64(pd.add(i), vmaxq_f64(vld1q_f64(pa.add(i)), zero));
        i += 2;
    }
    while i < n {
        let v = *pa.add(i);
        *pd.add(i) = if v > 0.0 { v } else { 0.0 };
        i += 1;
    }
}

#[inline]
unsafe fn vec_sum_f64_slice(pa: *const f64, n: usize) -> f64 {
    let mut s0 = vdupq_n_f64(0.0);
    let mut s1 = vdupq_n_f64(0.0);
    let mut s2 = vdupq_n_f64(0.0);
    let mut s3 = vdupq_n_f64(0.0);
    let mut i = 0;
    while i + 8 <= n {
        s0 = vaddq_f64(s0, vld1q_f64(pa.add(i)));
        s1 = vaddq_f64(s1, vld1q_f64(pa.add(i + 2)));
        s2 = vaddq_f64(s2, vld1q_f64(pa.add(i + 4)));
        s3 = vaddq_f64(s3, vld1q_f64(pa.add(i + 6)));
        i += 8;
    }
    while i + 2 <= n {
        s0 = vaddq_f64(s0, vld1q_f64(pa.add(i)));
        i += 2;
    }
    let mut sum = vaddvq_f64(vaddq_f64(vaddq_f64(s0, s1), vaddq_f64(s2, s3)));
    while i < n {
        sum += *pa.add(i);
        i += 1;
    }
    sum
}

#[inline]
unsafe fn vec_max_f64_slice(pa: *const f64, n: usize) -> f64 {
    if n == 0 {
        return f64::NEG_INFINITY;
    }
    let mut m0 = vdupq_n_f64(f64::NEG_INFINITY);
    let mut m1 = m0;
    let mut m2 = m0;
    let mut m3 = m0;
    let mut i = 0;
    while i + 8 <= n {
        m0 = vmaxq_f64(m0, vld1q_f64(pa.add(i)));
        m1 = vmaxq_f64(m1, vld1q_f64(pa.add(i + 2)));
        m2 = vmaxq_f64(m2, vld1q_f64(pa.add(i + 4)));
        m3 = vmaxq_f64(m3, vld1q_f64(pa.add(i + 6)));
        i += 8;
    }
    while i + 2 <= n {
        m0 = vmaxq_f64(m0, vld1q_f64(pa.add(i)));
        i += 2;
    }
    let mut best = vmaxvq_f64(vmaxq_f64(vmaxq_f64(m0, m1), vmaxq_f64(m2, m3)));
    while i < n {
        let v = *pa.add(i);
        if v > best {
            best = v;
        }
        i += 1;
    }
    best
}

#[inline]
unsafe fn vec_rsqrt_f64_slice(pa: *const f64, pd: *mut f64, n: usize) {
    let one = vdupq_n_f64(1.0);
    let mut i = 0;
    while i + 8 <= n {
        for u in 0..4 {
            let off = i + u * 2;
            vst1q_f64(pd.add(off), vdivq_f64(one, vsqrtq_f64(vld1q_f64(pa.add(off)))));
        }
        i += 8;
    }
    while i + 2 <= n {
        vst1q_f64(pd.add(i), vdivq_f64(one, vsqrtq_f64(vld1q_f64(pa.add(i)))));
        i += 2;
    }
    while i < n {
        *pd.add(i) = 1.0 / (*pa.add(i)).sqrt();
        i += 1;
    }
}

#[inline]
unsafe fn vec_exp_f64_slice(pa: *const f64, pd: *mut f64, n: usize) {
    // Full 53-bit IEEE-754 f64 range-reduced degree-11 Horner polynomial in NEON f64
    let lo = vdupq_n_f64(-708.0);
    let hi = vdupq_n_f64(709.0);
    let log2e = vdupq_n_f64(1.44269504088896340736);
    let ln2_hi = vdupq_n_f64(0.69314718036912381649);
    let ln2_lo = vdupq_n_f64(1.90821492927058770002e-10);
    let c1 = vdupq_n_f64(1.0);
    let c2 = vdupq_n_f64(0.5);
    let c3 = vdupq_n_f64(1.0 / 6.0);
    let c4 = vdupq_n_f64(1.0 / 24.0);
    let c5 = vdupq_n_f64(1.0 / 120.0);
    let c6 = vdupq_n_f64(1.0 / 720.0);
    let c7 = vdupq_n_f64(1.0 / 5040.0);
    let c8 = vdupq_n_f64(1.0 / 40320.0);
    let c9 = vdupq_n_f64(1.0 / 362880.0);
    let c10 = vdupq_n_f64(1.0 / 3628800.0);
    let c11 = vdupq_n_f64(1.0 / 39916800.0);
    let bias = vdupq_n_s64(1023);
    let mut i = 0;
    while i + 2 <= n {
        let x = vminq_f64(vmaxq_f64(vld1q_f64(pa.add(i)), lo), hi);
        let kf = vrndnq_f64(vmulq_f64(x, log2e));
        let k = vcvtq_s64_f64(kf);
        let r = vfmsq_f64(vfmsq_f64(x, kf, ln2_hi), kf, ln2_lo);
        let mut p = vfmaq_f64(c10, r, c11);
        p = vfmaq_f64(c9, r, p);
        p = vfmaq_f64(c8, r, p);
        p = vfmaq_f64(c7, r, p);
        p = vfmaq_f64(c6, r, p);
        p = vfmaq_f64(c5, r, p);
        p = vfmaq_f64(c4, r, p);
        p = vfmaq_f64(c3, r, p);
        p = vfmaq_f64(c2, r, p);
        p = vfmaq_f64(c1, r, p);
        p = vfmaq_f64(c1, r, p);
        let exp_bits = vshlq_n_s64::<52>(vaddq_s64(k, bias));
        let scale = vreinterpretq_f64_s64(exp_bits);
        vst1q_f64(pd.add(i), vmulq_f64(p, scale));
        i += 2;
    }
    while i < n {
        *pd.add(i) = (*pa.add(i)).exp();
        i += 1;
    }
}

// ============================================================================
// F32 Level-1 NEON Kernels (4x unrolled = 16 f32 / iter)
// ============================================================================

#[inline]
unsafe fn vec_add_f32_slice(pa: *const f32, pb: *const f32, pd: *mut f32, n: usize) {
    let mut i = 0;
    while i + 16 <= n {
        for u in 0..4 {
            let off = i + u * 4;
            vst1q_f32(pd.add(off), vaddq_f32(vld1q_f32(pa.add(off)), vld1q_f32(pb.add(off))));
        }
        i += 16;
    }
    while i + 4 <= n {
        vst1q_f32(pd.add(i), vaddq_f32(vld1q_f32(pa.add(i)), vld1q_f32(pb.add(i))));
        i += 4;
    }
    while i < n {
        *pd.add(i) = *pa.add(i) + *pb.add(i);
        i += 1;
    }
}

#[inline]
unsafe fn vec_mul_f32_slice(pa: *const f32, pb: *const f32, pd: *mut f32, n: usize) {
    let mut i = 0;
    while i + 16 <= n {
        for u in 0..4 {
            let off = i + u * 4;
            vst1q_f32(pd.add(off), vmulq_f32(vld1q_f32(pa.add(off)), vld1q_f32(pb.add(off))));
        }
        i += 16;
    }
    while i + 4 <= n {
        vst1q_f32(pd.add(i), vmulq_f32(vld1q_f32(pa.add(i)), vld1q_f32(pb.add(i))));
        i += 4;
    }
    while i < n {
        *pd.add(i) = *pa.add(i) * *pb.add(i);
        i += 1;
    }
}

#[inline]
unsafe fn vec_axpy_f32_slice(alpha: f32, pb: *const f32, pd: *mut f32, n: usize) {
    let va = vdupq_n_f32(alpha);
    let mut i = 0;
    while i + 16 <= n {
        for u in 0..4 {
            let off = i + u * 4;
            let vd = vld1q_f32(pd.add(off));
            let vb = vld1q_f32(pb.add(off));
            vst1q_f32(pd.add(off), vfmaq_f32(vd, va, vb));
        }
        i += 16;
    }
    while i + 4 <= n {
        let vd = vld1q_f32(pd.add(i));
        let vb = vld1q_f32(pb.add(i));
        vst1q_f32(pd.add(i), vfmaq_f32(vd, va, vb));
        i += 4;
    }
    while i < n {
        *pd.add(i) = alpha.mul_add(*pb.add(i), *pd.add(i));
        i += 1;
    }
}

#[inline]
unsafe fn vec_dot_f32_slice(pa: *const f32, pb: *const f32, n: usize) -> f32 {
    let mut s0 = vdupq_n_f32(0.0);
    let mut s1 = vdupq_n_f32(0.0);
    let mut s2 = vdupq_n_f32(0.0);
    let mut s3 = vdupq_n_f32(0.0);
    let mut i = 0;
    while i + 16 <= n {
        s0 = vfmaq_f32(s0, vld1q_f32(pa.add(i)), vld1q_f32(pb.add(i)));
        s1 = vfmaq_f32(s1, vld1q_f32(pa.add(i + 4)), vld1q_f32(pb.add(i + 4)));
        s2 = vfmaq_f32(s2, vld1q_f32(pa.add(i + 8)), vld1q_f32(pb.add(i + 8)));
        s3 = vfmaq_f32(s3, vld1q_f32(pa.add(i + 12)), vld1q_f32(pb.add(i + 12)));
        i += 16;
    }
    while i + 4 <= n {
        s0 = vfmaq_f32(s0, vld1q_f32(pa.add(i)), vld1q_f32(pb.add(i)));
        i += 4;
    }
    let mut sum = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
    while i < n {
        sum = (*pa.add(i)).mul_add(*pb.add(i), sum);
        i += 1;
    }
    sum
}

#[inline]
unsafe fn vec_scale_f32_slice(alpha: f32, pb: *const f32, pd: *mut f32, n: usize) {
    let va = vdupq_n_f32(alpha);
    let mut i = 0;
    while i + 16 <= n {
        for u in 0..4 {
            let off = i + u * 4;
            vst1q_f32(pd.add(off), vmulq_f32(va, vld1q_f32(pb.add(off))));
        }
        i += 16;
    }
    while i + 4 <= n {
        vst1q_f32(pd.add(i), vmulq_f32(va, vld1q_f32(pb.add(i))));
        i += 4;
    }
    while i < n {
        *pd.add(i) = alpha * *pb.add(i);
        i += 1;
    }
}

#[inline]
unsafe fn vec_relu_f32_slice(pa: *const f32, pd: *mut f32, n: usize) {
    let zero = vdupq_n_f32(0.0);
    let mut i = 0;
    while i + 16 <= n {
        for u in 0..4 {
            let off = i + u * 4;
            vst1q_f32(pd.add(off), vmaxq_f32(vld1q_f32(pa.add(off)), zero));
        }
        i += 16;
    }
    while i + 4 <= n {
        vst1q_f32(pd.add(i), vmaxq_f32(vld1q_f32(pa.add(i)), zero));
        i += 4;
    }
    while i < n {
        let v = *pa.add(i);
        *pd.add(i) = if v > 0.0 { v } else { 0.0 };
        i += 1;
    }
}

#[inline]
unsafe fn vec_sum_f32_slice(pa: *const f32, n: usize) -> f32 {
    let mut s0 = vdupq_n_f32(0.0);
    let mut s1 = vdupq_n_f32(0.0);
    let mut s2 = vdupq_n_f32(0.0);
    let mut s3 = vdupq_n_f32(0.0);
    let mut i = 0;
    while i + 16 <= n {
        s0 = vaddq_f32(s0, vld1q_f32(pa.add(i)));
        s1 = vaddq_f32(s1, vld1q_f32(pa.add(i + 4)));
        s2 = vaddq_f32(s2, vld1q_f32(pa.add(i + 8)));
        s3 = vaddq_f32(s3, vld1q_f32(pa.add(i + 12)));
        i += 16;
    }
    while i + 4 <= n {
        s0 = vaddq_f32(s0, vld1q_f32(pa.add(i)));
        i += 4;
    }
    let mut sum = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
    while i < n {
        sum += *pa.add(i);
        i += 1;
    }
    sum
}

#[inline]
unsafe fn vec_max_f32_slice(pa: *const f32, n: usize) -> f32 {
    if n == 0 {
        return f32::NEG_INFINITY;
    }
    let mut m0 = vdupq_n_f32(f32::NEG_INFINITY);
    let mut m1 = m0;
    let mut m2 = m0;
    let mut m3 = m0;
    let mut i = 0;
    while i + 16 <= n {
        m0 = vmaxq_f32(m0, vld1q_f32(pa.add(i)));
        m1 = vmaxq_f32(m1, vld1q_f32(pa.add(i + 4)));
        m2 = vmaxq_f32(m2, vld1q_f32(pa.add(i + 8)));
        m3 = vmaxq_f32(m3, vld1q_f32(pa.add(i + 12)));
        i += 16;
    }
    while i + 4 <= n {
        m0 = vmaxq_f32(m0, vld1q_f32(pa.add(i)));
        i += 4;
    }
    let mut best = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3)));
    while i < n {
        let v = *pa.add(i);
        if v > best {
            best = v;
        }
        i += 1;
    }
    best
}

#[inline]
pub(crate) unsafe fn exp_f32_neon(x: float32x4_t) -> float32x4_t {
    let x = vmaxq_f32(vminq_f32(x, vdupq_n_f32(88.3762626647949)), vdupq_n_f32(-88.3762626647949));
    let kf = vrndnq_f32(vmulq_f32(x, vdupq_n_f32(1.4426950408889634)));
    let r = vfmsq_f32(vfmsq_f32(x, kf, vdupq_n_f32(0.693359375)), kf, vdupq_n_f32(-2.12194440e-4));
    let mut p = vfmaq_f32(vdupq_n_f32(1.38888889e-3), r, vdupq_n_f32(1.98412698e-4));
    p = vfmaq_f32(vdupq_n_f32(8.33333333e-3), r, p);
    p = vfmaq_f32(vdupq_n_f32(4.16666667e-2), r, p);
    p = vfmaq_f32(vdupq_n_f32(1.66666667e-1), r, p);
    p = vfmaq_f32(vdupq_n_f32(0.5), r, p);
    p = vfmaq_f32(vdupq_n_f32(1.0), r, p);
    p = vfmaq_f32(vdupq_n_f32(1.0), r, p);
    let ki = vaddq_s32(vcvtq_s32_f32(kf), vdupq_n_s32(127));
    let scale = vreinterpretq_f32_s32(vshlq_n_s32::<23>(ki));
    vmulq_f32(p, scale)
}

#[inline]
unsafe fn vec_exp_f32_slice(pa: *const f32, pd: *mut f32, n: usize) {
    let mut i = 0;
    while i + 16 <= n {
        for u in 0..4 {
            let off = i + u * 4;
            vst1q_f32(pd.add(off), exp_f32_neon(vld1q_f32(pa.add(off))));
        }
        i += 16;
    }
    while i + 4 <= n {
        vst1q_f32(pd.add(i), exp_f32_neon(vld1q_f32(pa.add(i))));
        i += 4;
    }
    while i < n {
        *pd.add(i) = (*pa.add(i)).exp();
        i += 1;
    }
}

#[inline]
unsafe fn vec_rsqrt_f32_slice(pa: *const f32, pd: *mut f32, n: usize) {
    let one = vdupq_n_f32(1.0);
    let mut i = 0;
    while i + 16 <= n {
        for u in 0..4 {
            let off = i + u * 4;
            vst1q_f32(pd.add(off), vdivq_f32(one, vsqrtq_f32(vld1q_f32(pa.add(off)))));
        }
        i += 16;
    }
    while i + 4 <= n {
        vst1q_f32(pd.add(i), vdivq_f32(one, vsqrtq_f32(vld1q_f32(pa.add(i)))));
        i += 4;
    }
    while i < n {
        *pd.add(i) = 1.0 / (*pa.add(i)).sqrt();
        i += 1;
    }
}

// ============================================================================
// Tiled & Parallel NEON GEMM (F64 and F32)
// ============================================================================

unsafe fn gemm_f64_neon(
    pa: *const f64,
    pb: *const f64,
    pc: *mut f64,
    m: usize,
    n: usize,
    k: usize,
    zero_c: bool,
    trans_a: bool,
    trans_b: bool,
) {
    if m == 0 || n == 0 {
        return;
    }
    let pa_addr = pa as usize;
    let pb_addr = pb as usize;
    let pc_addr = pc as usize;
    let work = m.saturating_mul(n).saturating_mul(k);
    let nt = if work >= 65_536 && m >= 4 {
        active_thread_count().min(m)
    } else {
        1
    };

    run_parallel_pool(nt, |tid, nthreads| {
        let i0 = (m * tid) / nthreads;
        let i1 = (m * (tid + 1)) / nthreads;
        let pa = pa_addr as *const f64;
        let pb = pb_addr as *const f64;
        let pc = pc_addr as *mut f64;

        if zero_c {
            for i in i0..i1 {
                std::ptr::write_bytes(pc.add(i * n), 0, n);
            }
        }
        if k == 0 {
            return;
        }

        if !trans_a && !trans_b {
            // 4x8 NEON FMA blocked inner loop over K tiles
            const KC: usize = 128;
            let mut kk0 = 0;
            while kk0 < k {
                let kk1 = (kk0 + KC).min(k);
                let mut i = i0;
                while i + 4 <= i1 {
                    let c0 = pc.add(i * n);
                    let c1 = pc.add((i + 1) * n);
                    let c2 = pc.add((i + 2) * n);
                    let c3 = pc.add((i + 3) * n);
                    let mut j = 0;
                    while j + 8 <= n {
                        let mut acc00 = vld1q_f64(c0.add(j));
                        let mut acc01 = vld1q_f64(c0.add(j + 2));
                        let mut acc02 = vld1q_f64(c0.add(j + 4));
                        let mut acc03 = vld1q_f64(c0.add(j + 6));
                        let mut acc10 = vld1q_f64(c1.add(j));
                        let mut acc11 = vld1q_f64(c1.add(j + 2));
                        let mut acc12 = vld1q_f64(c1.add(j + 4));
                        let mut acc13 = vld1q_f64(c1.add(j + 6));
                        let mut acc20 = vld1q_f64(c2.add(j));
                        let mut acc21 = vld1q_f64(c2.add(j + 2));
                        let mut acc22 = vld1q_f64(c2.add(j + 4));
                        let mut acc23 = vld1q_f64(c2.add(j + 6));
                        let mut acc30 = vld1q_f64(c3.add(j));
                        let mut acc31 = vld1q_f64(c3.add(j + 2));
                        let mut acc32 = vld1q_f64(c3.add(j + 4));
                        let mut acc33 = vld1q_f64(c3.add(j + 6));
                        for kk in kk0..kk1 {
                            let b_row = pb.add(kk * n + j);
                            let b0 = vld1q_f64(b_row);
                            let b1 = vld1q_f64(b_row.add(2));
                            let b2 = vld1q_f64(b_row.add(4));
                            let b3 = vld1q_f64(b_row.add(6));
                            let a0 = vdupq_n_f64(*pa.add(i * k + kk));
                            acc00 = vfmaq_f64(acc00, a0, b0);
                            acc01 = vfmaq_f64(acc01, a0, b1);
                            acc02 = vfmaq_f64(acc02, a0, b2);
                            acc03 = vfmaq_f64(acc03, a0, b3);
                            let a1 = vdupq_n_f64(*pa.add((i + 1) * k + kk));
                            acc10 = vfmaq_f64(acc10, a1, b0);
                            acc11 = vfmaq_f64(acc11, a1, b1);
                            acc12 = vfmaq_f64(acc12, a1, b2);
                            acc13 = vfmaq_f64(acc13, a1, b3);
                            let a2 = vdupq_n_f64(*pa.add((i + 2) * k + kk));
                            acc20 = vfmaq_f64(acc20, a2, b0);
                            acc21 = vfmaq_f64(acc21, a2, b1);
                            acc22 = vfmaq_f64(acc22, a2, b2);
                            acc23 = vfmaq_f64(acc23, a2, b3);
                            let a3 = vdupq_n_f64(*pa.add((i + 3) * k + kk));
                            acc30 = vfmaq_f64(acc30, a3, b0);
                            acc31 = vfmaq_f64(acc31, a3, b1);
                            acc32 = vfmaq_f64(acc32, a3, b2);
                            acc33 = vfmaq_f64(acc33, a3, b3);
                        }
                        vst1q_f64(c0.add(j), acc00);
                        vst1q_f64(c0.add(j + 2), acc01);
                        vst1q_f64(c0.add(j + 4), acc02);
                        vst1q_f64(c0.add(j + 6), acc03);
                        vst1q_f64(c1.add(j), acc10);
                        vst1q_f64(c1.add(j + 2), acc11);
                        vst1q_f64(c1.add(j + 4), acc12);
                        vst1q_f64(c1.add(j + 6), acc13);
                        vst1q_f64(c2.add(j), acc20);
                        vst1q_f64(c2.add(j + 2), acc21);
                        vst1q_f64(c2.add(j + 4), acc22);
                        vst1q_f64(c2.add(j + 6), acc23);
                        vst1q_f64(c3.add(j), acc30);
                        vst1q_f64(c3.add(j + 2), acc31);
                        vst1q_f64(c3.add(j + 4), acc32);
                        vst1q_f64(c3.add(j + 6), acc33);
                        j += 8;
                    }
                    for r in 0..4 {
                        let cr = pc.add((i + r) * n);
                        for kk in kk0..kk1 {
                            let aik = *pa.add((i + r) * k + kk);
                            let b_row = pb.add(kk * n);
                            for jj in j..n {
                                *cr.add(jj) = aik.mul_add(*b_row.add(jj), *cr.add(jj));
                            }
                        }
                    }
                    i += 4;
                }
                while i < i1 {
                    let cr = pc.add(i * n);
                    for kk in kk0..kk1 {
                        let aik = *pa.add(i * k + kk);
                        vec_axpy_f64_slice(aik, pb.add(kk * n), cr, n);
                    }
                    i += 1;
                }
                kk0 = kk1;
            }
        } else if !trans_a && trans_b {
            for i in i0..i1 {
                let a_row = pa.add(i * k);
                let c_row = pc.add(i * n);
                for j in 0..n {
                    *c_row.add(j) += vec_dot_f64_slice(a_row, pb.add(j * k), k);
                }
            }
        } else {
            for i in i0..i1 {
                let c_row = pc.add(i * n);
                for kk in 0..k {
                    let aik = if trans_a {
                        *pa.add(kk * m + i)
                    } else {
                        *pa.add(i * k + kk)
                    };
                    if !trans_b {
                        vec_axpy_f64_slice(aik, pb.add(kk * n), c_row, n);
                    } else {
                        for j in 0..n {
                            *c_row.add(j) = aik.mul_add(*pb.add(j * k + kk), *c_row.add(j));
                        }
                    }
                }
            }
        }
    });
}

unsafe fn gemm_f32_neon(
    pa: *const f32,
    pb: *const f32,
    pc: *mut f32,
    m: usize,
    n: usize,
    k: usize,
    zero_c: bool,
    trans_a: bool,
    trans_b: bool,
) {
    if m == 0 || n == 0 {
        return;
    }
    let pa_addr = pa as usize;
    let pb_addr = pb as usize;
    let pc_addr = pc as usize;
    let work = m.saturating_mul(n).saturating_mul(k);
    let nt = if work >= 65_536 && m >= 4 {
        active_thread_count().min(m)
    } else {
        1
    };

    run_parallel_pool(nt, |tid, nthreads| {
        let i0 = (m * tid) / nthreads;
        let i1 = (m * (tid + 1)) / nthreads;
        let pa = pa_addr as *const f32;
        let pb = pb_addr as *const f32;
        let pc = pc_addr as *mut f32;

        if zero_c {
            for i in i0..i1 {
                std::ptr::write_bytes(pc.add(i * n), 0, n);
            }
        }
        if k == 0 {
            return;
        }

        if !trans_a && !trans_b {
            const KC: usize = 256;
            let mut kk0 = 0;
            while kk0 < k {
                let kk1 = (kk0 + KC).min(k);
                let mut i = i0;
                while i + 4 <= i1 {
                    let c0 = pc.add(i * n);
                    let c1 = pc.add((i + 1) * n);
                    let c2 = pc.add((i + 2) * n);
                    let c3 = pc.add((i + 3) * n);
                    let mut j = 0;
                    while j + 16 <= n {
                        let mut acc00 = vld1q_f32(c0.add(j));
                        let mut acc01 = vld1q_f32(c0.add(j + 4));
                        let mut acc02 = vld1q_f32(c0.add(j + 8));
                        let mut acc03 = vld1q_f32(c0.add(j + 12));
                        let mut acc10 = vld1q_f32(c1.add(j));
                        let mut acc11 = vld1q_f32(c1.add(j + 4));
                        let mut acc12 = vld1q_f32(c1.add(j + 8));
                        let mut acc13 = vld1q_f32(c1.add(j + 12));
                        let mut acc20 = vld1q_f32(c2.add(j));
                        let mut acc21 = vld1q_f32(c2.add(j + 4));
                        let mut acc22 = vld1q_f32(c2.add(j + 8));
                        let mut acc23 = vld1q_f32(c2.add(j + 12));
                        let mut acc30 = vld1q_f32(c3.add(j));
                        let mut acc31 = vld1q_f32(c3.add(j + 4));
                        let mut acc32 = vld1q_f32(c3.add(j + 8));
                        let mut acc33 = vld1q_f32(c3.add(j + 12));
                        for kk in kk0..kk1 {
                            let b_row = pb.add(kk * n + j);
                            let b0 = vld1q_f32(b_row);
                            let b1 = vld1q_f32(b_row.add(4));
                            let b2 = vld1q_f32(b_row.add(8));
                            let b3 = vld1q_f32(b_row.add(12));
                            let a0 = vdupq_n_f32(*pa.add(i * k + kk));
                            acc00 = vfmaq_f32(acc00, a0, b0);
                            acc01 = vfmaq_f32(acc01, a0, b1);
                            acc02 = vfmaq_f32(acc02, a0, b2);
                            acc03 = vfmaq_f32(acc03, a0, b3);
                            let a1 = vdupq_n_f32(*pa.add((i + 1) * k + kk));
                            acc10 = vfmaq_f32(acc10, a1, b0);
                            acc11 = vfmaq_f32(acc11, a1, b1);
                            acc12 = vfmaq_f32(acc12, a1, b2);
                            acc13 = vfmaq_f32(acc13, a1, b3);
                            let a2 = vdupq_n_f32(*pa.add((i + 2) * k + kk));
                            acc20 = vfmaq_f32(acc20, a2, b0);
                            acc21 = vfmaq_f32(acc21, a2, b1);
                            acc22 = vfmaq_f32(acc22, a2, b2);
                            acc23 = vfmaq_f32(acc23, a2, b3);
                            let a3 = vdupq_n_f32(*pa.add((i + 3) * k + kk));
                            acc30 = vfmaq_f32(acc30, a3, b0);
                            acc31 = vfmaq_f32(acc31, a3, b1);
                            acc32 = vfmaq_f32(acc32, a3, b2);
                            acc33 = vfmaq_f32(acc33, a3, b3);
                        }
                        vst1q_f32(c0.add(j), acc00);
                        vst1q_f32(c0.add(j + 4), acc01);
                        vst1q_f32(c0.add(j + 8), acc02);
                        vst1q_f32(c0.add(j + 12), acc03);
                        vst1q_f32(c1.add(j), acc10);
                        vst1q_f32(c1.add(j + 4), acc11);
                        vst1q_f32(c1.add(j + 8), acc12);
                        vst1q_f32(c1.add(j + 12), acc13);
                        vst1q_f32(c2.add(j), acc20);
                        vst1q_f32(c2.add(j + 4), acc21);
                        vst1q_f32(c2.add(j + 8), acc22);
                        vst1q_f32(c2.add(j + 12), acc23);
                        vst1q_f32(c3.add(j), acc30);
                        vst1q_f32(c3.add(j + 4), acc31);
                        vst1q_f32(c3.add(j + 8), acc32);
                        vst1q_f32(c3.add(j + 12), acc33);
                        j += 16;
                    }
                    for r in 0..4 {
                        let cr = pc.add((i + r) * n);
                        for kk in kk0..kk1 {
                            let aik = *pa.add((i + r) * k + kk);
                            vec_axpy_f32_slice(aik, pb.add(kk * n + j), cr.add(j), n - j);
                        }
                    }
                    i += 4;
                }
                while i < i1 {
                    let cr = pc.add(i * n);
                    for kk in kk0..kk1 {
                        let aik = *pa.add(i * k + kk);
                        vec_axpy_f32_slice(aik, pb.add(kk * n), cr, n);
                    }
                    i += 1;
                }
                kk0 = kk1;
            }
        } else if !trans_a && trans_b {
            for i in i0..i1 {
                let a_row = pa.add(i * k);
                let c_row = pc.add(i * n);
                for j in 0..n {
                    *c_row.add(j) += vec_dot_f32_slice(a_row, pb.add(j * k), k);
                }
            }
        } else {
            for i in i0..i1 {
                let c_row = pc.add(i * n);
                for kk in 0..k {
                    let aik = if trans_a {
                        *pa.add(kk * m + i)
                    } else {
                        *pa.add(i * k + kk)
                    };
                    if !trans_b {
                        vec_axpy_f32_slice(aik, pb.add(kk * n), c_row, n);
                    } else {
                        for j in 0..n {
                            *c_row.add(j) = aik.mul_add(*pb.add(j * k + kk), *c_row.add(j));
                        }
                    }
                }
            }
        }
    });
}

pub unsafe fn exec_vec_op_neon(a: u64, b: u64, dst: u64, len: u64, op: u64) {
    let n = len as usize;
    match op {
        VEC_F64_ADD => {
            let bytes = n * 8;
            if n >= VEC_MT_MIN_LEN
                && safe_parallel_alias(a, bytes, dst, bytes)
                && safe_parallel_alias(b, bytes, dst, bytes)
            {
                let nt = active_thread_count().min((n + VEC_MT_CHUNK - 1) / VEC_MT_CHUNK);
                if nt > 1 {
                    run_parallel_pool(nt, |tid, nthreads| {
                        let i0 = ((n * tid) / nthreads) & !1;
                        let i1 = if tid + 1 == nthreads { n } else { ((n * (tid + 1)) / nthreads) & !1 };
                        vec_add_f64_slice((a as *const f64).add(i0), (b as *const f64).add(i0), (dst as *mut f64).add(i0), i1 - i0);
                    });
                    return;
                }
            }
            vec_add_f64_slice(a as *const f64, b as *const f64, dst as *mut f64, n);
        }
        VEC_F64_ADD_RELU_FUSED => {
            let bytes = n * 8;
            if n >= VEC_MT_MIN_LEN
                && safe_parallel_alias(a, bytes, dst, bytes)
                && safe_parallel_alias(b, bytes, dst, bytes)
            {
                let nt = active_thread_count().min((n + VEC_MT_CHUNK - 1) / VEC_MT_CHUNK);
                if nt > 1 {
                    run_parallel_pool(nt, |tid, nthreads| {
                        let i0 = ((n * tid) / nthreads) & !1;
                        let i1 = if tid + 1 == nthreads { n } else { ((n * (tid + 1)) / nthreads) & !1 };
                        vec_add_relu_f64_slice((a as *const f64).add(i0), (b as *const f64).add(i0), (dst as *mut f64).add(i0), i1 - i0);
                    });
                    return;
                }
            }
            vec_add_relu_f64_slice(a as *const f64, b as *const f64, dst as *mut f64, n);
        }
        VEC_F64_MUL => {
            let bytes = n * 8;
            if n >= VEC_MT_MIN_LEN
                && safe_parallel_alias(a, bytes, dst, bytes)
                && safe_parallel_alias(b, bytes, dst, bytes)
            {
                let nt = active_thread_count().min((n + VEC_MT_CHUNK - 1) / VEC_MT_CHUNK);
                if nt > 1 {
                    run_parallel_pool(nt, |tid, nthreads| {
                        let i0 = ((n * tid) / nthreads) & !1;
                        let i1 = if tid + 1 == nthreads { n } else { ((n * (tid + 1)) / nthreads) & !1 };
                        vec_mul_f64_slice((a as *const f64).add(i0), (b as *const f64).add(i0), (dst as *mut f64).add(i0), i1 - i0);
                    });
                    return;
                }
            }
            vec_mul_f64_slice(a as *const f64, b as *const f64, dst as *mut f64, n);
        }
        VEC_F64_AXPY => {
            let alpha = *(a as *const f64);
            let bytes = n * 8;
            if n >= VEC_MT_MIN_LEN && safe_parallel_alias(b, bytes, dst, bytes) {
                let nt = active_thread_count().min((n + VEC_MT_CHUNK - 1) / VEC_MT_CHUNK);
                if nt > 1 {
                    run_parallel_pool(nt, |tid, nthreads| {
                        let i0 = ((n * tid) / nthreads) & !1;
                        let i1 = if tid + 1 == nthreads { n } else { ((n * (tid + 1)) / nthreads) & !1 };
                        vec_axpy_f64_slice(alpha, (b as *const f64).add(i0), (dst as *mut f64).add(i0), i1 - i0);
                    });
                    return;
                }
            }
            vec_axpy_f64_slice(alpha, b as *const f64, dst as *mut f64, n);
        }
        VEC_F64_DOT => {
            if n >= VEC_MT_MIN_LEN {
                let nt = active_thread_count().min((n + VEC_MT_CHUNK - 1) / VEC_MT_CHUNK);
                if nt > 1 {
                    let mut partials = [0.0f64; 64];
                    let p_addr = partials.as_mut_ptr() as usize;
                    run_parallel_pool(nt, |tid, nthreads| {
                        let i0 = ((n * tid) / nthreads) & !1;
                        let i1 = if tid + 1 == nthreads { n } else { ((n * (tid + 1)) / nthreads) & !1 };
                        let s = vec_dot_f64_slice((a as *const f64).add(i0), (b as *const f64).add(i0), i1 - i0);
                        *(p_addr as *mut f64).add(tid) = s;
                    });
                    let mut total = 0.0f64;
                    for t in 0..nt {
                        total += partials[t];
                    }
                    *(dst as *mut f64) = total;
                    return;
                }
            }
            *(dst as *mut f64) = vec_dot_f64_slice(a as *const f64, b as *const f64, n);
        }
        VEC_F64_SCALE => {
            let alpha = *(a as *const f64);
            let bytes = n * 8;
            if n >= VEC_MT_MIN_LEN && safe_parallel_alias(b, bytes, dst, bytes) {
                let nt = active_thread_count().min((n + VEC_MT_CHUNK - 1) / VEC_MT_CHUNK);
                if nt > 1 {
                    run_parallel_pool(nt, |tid, nthreads| {
                        let i0 = ((n * tid) / nthreads) & !1;
                        let i1 = if tid + 1 == nthreads { n } else { ((n * (tid + 1)) / nthreads) & !1 };
                        vec_scale_f64_slice(alpha, (b as *const f64).add(i0), (dst as *mut f64).add(i0), i1 - i0);
                    });
                    return;
                }
            }
            vec_scale_f64_slice(alpha, b as *const f64, dst as *mut f64, n);
        }
        VEC_F64_RELU => {
            let bytes = n * 8;
            if n >= VEC_MT_MIN_LEN && safe_parallel_alias(a, bytes, dst, bytes) {
                let nt = active_thread_count().min((n + VEC_MT_CHUNK - 1) / VEC_MT_CHUNK);
                if nt > 1 {
                    run_parallel_pool(nt, |tid, nthreads| {
                        let i0 = ((n * tid) / nthreads) & !1;
                        let i1 = if tid + 1 == nthreads { n } else { ((n * (tid + 1)) / nthreads) & !1 };
                        vec_relu_f64_slice((a as *const f64).add(i0), (dst as *mut f64).add(i0), i1 - i0);
                    });
                    return;
                }
            }
            vec_relu_f64_slice(a as *const f64, dst as *mut f64, n);
        }
        VEC_F64_EXP => {
            vec_exp_f64_slice(a as *const f64, dst as *mut f64, n);
        }
        VEC_F64_RSQRT => {
            vec_rsqrt_f64_slice(a as *const f64, dst as *mut f64, n);
        }
        VEC_F64_SUM => {
            *(dst as *mut f64) = vec_sum_f64_slice(a as *const f64, n);
        }
        VEC_F64_MAX => {
            *(dst as *mut f64) = vec_max_f64_slice(a as *const f64, n);
        }
        VEC_F32_ADD => {
            vec_add_f32_slice(a as *const f32, b as *const f32, dst as *mut f32, n);
        }
        VEC_F32_MUL => {
            vec_mul_f32_slice(a as *const f32, b as *const f32, dst as *mut f32, n);
        }
        VEC_F32_AXPY => {
            let alpha = *(a as *const f32);
            vec_axpy_f32_slice(alpha, b as *const f32, dst as *mut f32, n);
        }
        VEC_F32_DOT => {
            *(dst as *mut f32) = vec_dot_f32_slice(a as *const f32, b as *const f32, n);
        }
        VEC_F32_SCALE => {
            let alpha = *(a as *const f32);
            vec_scale_f32_slice(alpha, b as *const f32, dst as *mut f32, n);
        }
        VEC_F32_RELU => {
            vec_relu_f32_slice(a as *const f32, dst as *mut f32, n);
        }
        VEC_F32_EXP => {
            vec_exp_f32_slice(a as *const f32, dst as *mut f32, n);
        }
        VEC_F32_RSQRT => {
            vec_rsqrt_f32_slice(a as *const f32, dst as *mut f32, n);
        }
        VEC_F32_SUM => {
            *(dst as *mut f32) = vec_sum_f32_slice(a as *const f32, n);
        }
        VEC_F32_MAX => {
            if n >= 65_536 {
                let nt = active_thread_count().min(n / 16_384);
                if nt > 1 {
                    let mut partials = [f32::NEG_INFINITY; 64];
                    let p_addr = partials.as_mut_ptr() as usize;
                    run_parallel_pool(nt, |tid, nthreads| {
                        let i0 = ((n * tid) / nthreads) & !3;
                        let i1 = if tid + 1 == nthreads { n } else { ((n * (tid + 1)) / nthreads) & !3 };
                        let m = vec_max_f32_slice((a as *const f32).add(i0), i1 - i0);
                        *(p_addr as *mut f32).add(tid) = m;
                    });
                    let mut best = f32::NEG_INFINITY;
                    for t in 0..nt {
                        if partials[t] > best {
                            best = partials[t];
                        }
                    }
                    *(dst as *mut f32) = best;
                    return;
                }
            }
            *(dst as *mut f32) = vec_max_f32_slice(a as *const f32, n);
        }
        op if (op & VEC_CLEAR_GEMM_FLAGS) == VEC_F64_GEMM => {
            let zero_c = (op & VEC_FLAG_ZERO_C) != 0;
            let trans_a = (op & VEC_FLAG_TRANS_A) != 0;
            let trans_b = (op & VEC_FLAG_TRANS_B) != 0;
            let (m, nn, k) = decode_gemm_dims(len);
            gemm_f64_neon(
                a as *const f64,
                b as *const f64,
                dst as *mut f64,
                m as usize,
                nn as usize,
                k as usize,
                zero_c,
                trans_a,
                trans_b,
            );
        }
        op if (op & VEC_CLEAR_GEMM_FLAGS) == VEC_F32_GEMM => {
            let zero_c = (op & VEC_FLAG_ZERO_C) != 0;
            let trans_a = (op & VEC_FLAG_TRANS_A) != 0;
            let trans_b = (op & VEC_FLAG_TRANS_B) != 0;
            let (m, nn, k) = decode_gemm_dims(len);
            gemm_f32_neon(
                a as *const f32,
                b as *const f32,
                dst as *mut f32,
                m as usize,
                nn as usize,
                k as usize,
                zero_c,
                trans_a,
                trans_b,
            );
        }
        _ => {}
    }
}
