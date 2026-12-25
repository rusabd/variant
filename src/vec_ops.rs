//! Block-vector (`PRIM_VEC` / `V`) execution kernels with AVX2+FMA acceleration
//! and portable scalar fallbacks.
//!
//! Stack contract: `( a, b, dst, len, op -- )`
//! Pure data operation (`StoreKind::Data`): never writes to executable code or `VmCtx`.

#![allow(unsafe_op_in_unsafe_fn)]

#[cfg(not(target_arch = "aarch64"))]
use variant_core::guard::{VEC_CLEAR_GEMM_FLAGS, decode_gemm_dims};
#[cfg(not(target_arch = "aarch64"))]
use variant_core::{
    VEC_F32_ADD, VEC_F32_AXPY, VEC_F32_DOT, VEC_F32_EXP, VEC_F32_GEMM, VEC_F32_MAX, VEC_F32_MUL,
    VEC_F32_RELU, VEC_F32_RSQRT, VEC_F32_SCALE, VEC_F32_SUM, VEC_F64_ADD, VEC_F64_AXPY,
    VEC_F64_DOT, VEC_F64_EXP, VEC_F64_GEMM, VEC_F64_MAX, VEC_F64_MUL, VEC_F64_RELU, VEC_F64_RSQRT,
    VEC_F64_SCALE, VEC_F64_SUM, VEC_FLAG_TRANS_A, VEC_FLAG_TRANS_B, VEC_FLAG_ZERO_C,
};

#[cfg(target_arch = "aarch64")]
#[path = "vec_ops_neon.rs"]
pub(crate) mod neon;

#[inline]
pub unsafe fn exec_vec_op(a: u64, b: u64, dst: u64, len: u64, op: u64) {
    if op >= 22 && (op & 0x1F) >= 22 || op >= 0x100 {
        if crate::qops::exec_ext_vec_op(a, b, dst, len, op) {
            return;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            unsafe {
                exec_vec_op_avx2(a, b, dst, len, op);
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        unsafe {
            neon::exec_vec_op_neon(a, b, dst, len, op);
        }
        return;
    }
    #[cfg(not(target_arch = "aarch64"))]
    unsafe {
        exec_vec_op_scalar(a, b, dst, len, op);
    }
}

#[cfg(not(target_arch = "aarch64"))]
unsafe fn exec_vec_op_scalar(a: u64, b: u64, dst: u64, len: u64, op: u64) {
    let n = len as usize;
    match op {
        VEC_F64_ADD => {
            let pa = a as *const f64;
            let pb = b as *const f64;
            let pd = dst as *mut f64;
            for i in 0..n {
                *pd.add(i) = *pa.add(i) + *pb.add(i);
            }
        }
        VEC_F64_MUL => {
            let pa = a as *const f64;
            let pb = b as *const f64;
            let pd = dst as *mut f64;
            for i in 0..n {
                *pd.add(i) = *pa.add(i) * *pb.add(i);
            }
        }
        VEC_F64_AXPY => {
            let alpha = *(a as *const f64);
            let pb = b as *const f64;
            let pd = dst as *mut f64;
            for i in 0..n {
                *pd.add(i) += alpha * *pb.add(i);
            }
        }
        VEC_F64_DOT => {
            let pa = a as *const f64;
            let pb = b as *const f64;
            let mut sum = 0.0f64;
            for i in 0..n {
                sum += *pa.add(i) * *pb.add(i);
            }
            *(dst as *mut f64) = sum;
        }
        VEC_F64_SCALE => {
            let alpha = *(a as *const f64);
            let pb = b as *const f64;
            let pd = dst as *mut f64;
            for i in 0..n {
                *pd.add(i) = alpha * *pb.add(i);
            }
        }
        VEC_F64_RELU => {
            let pa = a as *const f64;
            let pd = dst as *mut f64;
            for i in 0..n {
                let v = *pa.add(i);
                *pd.add(i) = if v > 0.0 { v } else { 0.0 };
            }
        }
        VEC_F64_ADD_RELU_FUSED => {
            let pa = a as *const f64;
            let pb = b as *const f64;
            let pd = dst as *mut f64;
            for i in 0..n {
                let v = *pa.add(i) + *pb.add(i);
                *pd.add(i) = if v > 0.0 { v } else { 0.0 };
            }
        }
        op if (op & VEC_CLEAR_GEMM_FLAGS) == VEC_F64_GEMM => {
            let zero_c = (op & VEC_FLAG_ZERO_C) != 0;
            let trans_a = (op & VEC_FLAG_TRANS_A) != 0;
            let trans_b = (op & VEC_FLAG_TRANS_B) != 0;
            let (m, nn, k) = decode_gemm_dims(len);
            let (m, nn, k) = (m as usize, nn as usize, k as usize);
            let pa = a as *const f64;
            let pb = b as *const f64;
            let pc = dst as *mut f64;
            for i in 0..m {
                let c_row = pc.add(i * nn);
                if zero_c {
                    for j in 0..nn {
                        *c_row.add(j) = 0.0;
                    }
                }
                for kk in 0..k {
                    let aik = if trans_a {
                        *pa.add(kk * m + i)
                    } else {
                        *pa.add(i * k + kk)
                    };
                    for j in 0..nn {
                        let bkj = if trans_b {
                            *pb.add(j * k + kk)
                        } else {
                            *pb.add(kk * nn + j)
                        };
                        *c_row.add(j) += aik * bkj;
                    }
                }
            }
        }
        VEC_F32_AXPY => {
            let alpha = *(a as *const f32);
            let pb = b as *const f32;
            let pd = dst as *mut f32;
            for i in 0..n {
                *pd.add(i) += alpha * *pb.add(i);
            }
        }
        VEC_F32_DOT => {
            let pa = a as *const f32;
            let pb = b as *const f32;
            let mut sum = 0.0f32;
            for i in 0..n {
                sum += *pa.add(i) * *pb.add(i);
            }
            *(dst as *mut f32) = sum;
        }
        VEC_F64_EXP => {
            let pa = a as *const f64;
            let pd = dst as *mut f64;
            for i in 0..n {
                *pd.add(i) = (*pa.add(i)).exp();
            }
        }
        VEC_F64_RSQRT => {
            let pa = a as *const f64;
            let pd = dst as *mut f64;
            for i in 0..n {
                *pd.add(i) = 1.0 / (*pa.add(i)).sqrt();
            }
        }
        VEC_F32_ADD => {
            let pa = a as *const f32;
            let pb = b as *const f32;
            let pd = dst as *mut f32;
            for i in 0..n {
                *pd.add(i) = *pa.add(i) + *pb.add(i);
            }
        }
        VEC_F32_MUL => {
            let pa = a as *const f32;
            let pb = b as *const f32;
            let pd = dst as *mut f32;
            for i in 0..n {
                *pd.add(i) = *pa.add(i) * *pb.add(i);
            }
        }
        VEC_F32_SCALE => {
            let alpha = *(a as *const f32);
            let pb = b as *const f32;
            let pd = dst as *mut f32;
            for i in 0..n {
                *pd.add(i) = alpha * *pb.add(i);
            }
        }
        VEC_F32_RELU => {
            let pa = a as *const f32;
            let pd = dst as *mut f32;
            for i in 0..n {
                let v = *pa.add(i);
                *pd.add(i) = if v > 0.0 { v } else { 0.0 };
            }
        }
        VEC_F32_EXP => {
            let pa = a as *const f32;
            let pd = dst as *mut f32;
            for i in 0..n {
                *pd.add(i) = (*pa.add(i)).exp();
            }
        }
        VEC_F32_RSQRT => {
            let pa = a as *const f32;
            let pd = dst as *mut f32;
            for i in 0..n {
                *pd.add(i) = 1.0 / (*pa.add(i)).sqrt();
            }
        }
        VEC_F64_SUM => {
            let pa = a as *const f64;
            let mut sum = 0.0f64;
            for i in 0..n {
                sum += *pa.add(i);
            }
            *(dst as *mut f64) = sum;
        }
        VEC_F64_MAX => {
            let pa = a as *const f64;
            let mut best = f64::NEG_INFINITY;
            for i in 0..n {
                let v = *pa.add(i);
                if v > best {
                    best = v;
                }
            }
            *(dst as *mut f64) = best;
        }
        VEC_F32_SUM => {
            let pa = a as *const f32;
            let mut sum = 0.0f32;
            for i in 0..n {
                sum += *pa.add(i);
            }
            *(dst as *mut f32) = sum;
        }
        VEC_F32_MAX => {
            let pa = a as *const f32;
            let mut best = f32::NEG_INFINITY;
            for i in 0..n {
                let v = *pa.add(i);
                if v > best {
                    best = v;
                }
            }
            *(dst as *mut f32) = best;
        }
        op if (op & VEC_CLEAR_GEMM_FLAGS) == VEC_F32_GEMM => {
            let zero_c = (op & VEC_FLAG_ZERO_C) != 0;
            let trans_a = (op & VEC_FLAG_TRANS_A) != 0;
            let trans_b = (op & VEC_FLAG_TRANS_B) != 0;
            let (m, nn, k) = decode_gemm_dims(len);
            let (m, nn, k) = (m as usize, nn as usize, k as usize);
            let pa = a as *const f32;
            let pb = b as *const f32;
            let pc = dst as *mut f32;
            for i in 0..m {
                let c_row = pc.add(i * nn);
                if zero_c {
                    for j in 0..nn {
                        *c_row.add(j) = 0.0;
                    }
                }
                for kk in 0..k {
                    let aik = if trans_a {
                        *pa.add(kk * m + i)
                    } else {
                        *pa.add(i * k + kk)
                    };
                    for j in 0..nn {
                        let bkj = if trans_b {
                            *pb.add(j * k + kk)
                        } else {
                            *pb.add(kk * nn + j)
                        };
                        *c_row.add(j) += aik * bkj;
                    }
                }
            }
        }
        _ => {}
    }
}

/// Internal JIT-fused multi-threaded `dst[i] = max(0.0, a[i] + b[i])` mode for `len >= 65_536`.
pub const VEC_F64_ADD_RELU_FUSED: u64 = 0x100;

/// Minimum vector length (`>= 512 KiB` for `f64`, exceeding private 256 KiB L2) to parallelize Level-1 ops.
const VEC_MT_MIN_LEN: usize = 65_536;
/// Cache-line- and SIMD-aligned chunk size (`16,384` elements = `128 KiB` `f64` / `64 KiB` `f32`).
const VEC_MT_CHUNK: usize = 16_384;

#[inline]
fn safe_parallel_alias(src: u64, src_bytes: usize, dst: u64, dst_bytes: usize) -> bool {
    src == dst
        || dst >= src.saturating_add(src_bytes as u64)
        || src >= dst.saturating_add(dst_bytes as u64)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn vec_add_f64_slice(pa: *const f64, pb: *const f64, pd: *mut f64, n: usize) {
    use std::arch::x86_64::*;
    let mut i = 0;
    while i + 16 <= n {
        for u in 0..4 {
            let off = i + u * 4;
            let va = _mm256_loadu_pd(pa.add(off));
            let vb = _mm256_loadu_pd(pb.add(off));
            _mm256_storeu_pd(pd.add(off), _mm256_add_pd(va, vb));
        }
        i += 16;
    }
    while i + 4 <= n {
        let va = _mm256_loadu_pd(pa.add(i));
        let vb = _mm256_loadu_pd(pb.add(i));
        _mm256_storeu_pd(pd.add(i), _mm256_add_pd(va, vb));
        i += 4;
    }
    while i < n {
        *pd.add(i) = *pa.add(i) + *pb.add(i);
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn vec_add_relu_f64_slice(pa: *const f64, pb: *const f64, pd: *mut f64, n: usize) {
    use std::arch::x86_64::*;
    let zero = _mm256_setzero_pd();
    let mut i = 0;
    while i + 16 <= n {
        for u in 0..4 {
            let off = i + u * 4;
            let s = _mm256_add_pd(_mm256_loadu_pd(pa.add(off)), _mm256_loadu_pd(pb.add(off)));
            _mm256_storeu_pd(pd.add(off), _mm256_max_pd(zero, s));
        }
        i += 16;
    }
    while i + 4 <= n {
        let s = _mm256_add_pd(_mm256_loadu_pd(pa.add(i)), _mm256_loadu_pd(pb.add(i)));
        _mm256_storeu_pd(pd.add(i), _mm256_max_pd(zero, s));
        i += 4;
    }
    while i < n {
        let v = *pa.add(i) + *pb.add(i);
        *pd.add(i) = if v > 0.0 { v } else { 0.0 };
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn vec_mul_f64_slice(pa: *const f64, pb: *const f64, pd: *mut f64, n: usize) {
    use std::arch::x86_64::*;
    let mut i = 0;
    while i + 16 <= n {
        for u in 0..4 {
            let off = i + u * 4;
            let va = _mm256_loadu_pd(pa.add(off));
            let vb = _mm256_loadu_pd(pb.add(off));
            _mm256_storeu_pd(pd.add(off), _mm256_mul_pd(va, vb));
        }
        i += 16;
    }
    while i + 4 <= n {
        let va = _mm256_loadu_pd(pa.add(i));
        let vb = _mm256_loadu_pd(pb.add(i));
        _mm256_storeu_pd(pd.add(i), _mm256_mul_pd(va, vb));
        i += 4;
    }
    while i < n {
        *pd.add(i) = *pa.add(i) * *pb.add(i);
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn vec_axpy_f64_slice(alpha: f64, pb: *const f64, pd: *mut f64, n: usize) {
    use std::arch::x86_64::*;
    let va = _mm256_set1_pd(alpha);
    let mut i = 0;
    while i + 16 <= n {
        let d0 = _mm256_loadu_pd(pd.add(i));
        let d1 = _mm256_loadu_pd(pd.add(i + 4));
        let d2 = _mm256_loadu_pd(pd.add(i + 8));
        let d3 = _mm256_loadu_pd(pd.add(i + 12));
        let b0 = _mm256_loadu_pd(pb.add(i));
        let b1 = _mm256_loadu_pd(pb.add(i + 4));
        let b2 = _mm256_loadu_pd(pb.add(i + 8));
        let b3 = _mm256_loadu_pd(pb.add(i + 12));
        _mm256_storeu_pd(pd.add(i), _mm256_fmadd_pd(va, b0, d0));
        _mm256_storeu_pd(pd.add(i + 4), _mm256_fmadd_pd(va, b1, d1));
        _mm256_storeu_pd(pd.add(i + 8), _mm256_fmadd_pd(va, b2, d2));
        _mm256_storeu_pd(pd.add(i + 12), _mm256_fmadd_pd(va, b3, d3));
        i += 16;
    }
    while i + 4 <= n {
        let d0 = _mm256_loadu_pd(pd.add(i));
        let b0 = _mm256_loadu_pd(pb.add(i));
        _mm256_storeu_pd(pd.add(i), _mm256_fmadd_pd(va, b0, d0));
        i += 4;
    }
    while i < n {
        *pd.add(i) = alpha.mul_add(*pb.add(i), *pd.add(i));
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn vec_dot_f64_slice(pa: *const f64, pb: *const f64, n: usize) -> f64 {
    use std::arch::x86_64::*;
    let mut s0 = _mm256_setzero_pd();
    let mut s1 = _mm256_setzero_pd();
    let mut s2 = _mm256_setzero_pd();
    let mut s3 = _mm256_setzero_pd();
    let mut i = 0;
    while i + 16 <= n {
        s0 = _mm256_fmadd_pd(_mm256_loadu_pd(pa.add(i)), _mm256_loadu_pd(pb.add(i)), s0);
        s1 = _mm256_fmadd_pd(_mm256_loadu_pd(pa.add(i + 4)), _mm256_loadu_pd(pb.add(i + 4)), s1);
        s2 = _mm256_fmadd_pd(_mm256_loadu_pd(pa.add(i + 8)), _mm256_loadu_pd(pb.add(i + 8)), s2);
        s3 = _mm256_fmadd_pd(
            _mm256_loadu_pd(pa.add(i + 12)),
            _mm256_loadu_pd(pb.add(i + 12)),
            s3,
        );
        i += 16;
    }
    s0 = _mm256_add_pd(_mm256_add_pd(s0, s1), _mm256_add_pd(s2, s3));
    while i + 4 <= n {
        s0 = _mm256_fmadd_pd(_mm256_loadu_pd(pa.add(i)), _mm256_loadu_pd(pb.add(i)), s0);
        i += 4;
    }
    let hi = _mm256_extractf128_pd(s0, 1);
    let lo = _mm256_castpd256_pd128(s0);
    let sum2 = _mm_add_pd(lo, hi);
    let sum1 = _mm_hadd_pd(sum2, sum2);
    let mut total = _mm_cvtsd_f64(sum1);
    while i < n {
        total = (*pa.add(i)).mul_add(*pb.add(i), total);
        i += 1;
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn vec_scale_f64_slice(alpha: f64, pb: *const f64, pd: *mut f64, n: usize) {
    use std::arch::x86_64::*;
    let va = _mm256_set1_pd(alpha);
    let mut i = 0;
    while i + 16 <= n {
        for u in 0..4 {
            let off = i + u * 4;
            _mm256_storeu_pd(pd.add(off), _mm256_mul_pd(va, _mm256_loadu_pd(pb.add(off))));
        }
        i += 16;
    }
    while i + 4 <= n {
        _mm256_storeu_pd(pd.add(i), _mm256_mul_pd(va, _mm256_loadu_pd(pb.add(i))));
        i += 4;
    }
    while i < n {
        *pd.add(i) = alpha * *pb.add(i);
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn vec_relu_f64_slice(pa: *const f64, pd: *mut f64, n: usize) {
    use std::arch::x86_64::*;
    let zero = _mm256_setzero_pd();
    let mut i = 0;
    while i + 16 <= n {
        for u in 0..4 {
            let off = i + u * 4;
            _mm256_storeu_pd(pd.add(off), _mm256_max_pd(zero, _mm256_loadu_pd(pa.add(off))));
        }
        i += 16;
    }
    while i + 4 <= n {
        _mm256_storeu_pd(pd.add(i), _mm256_max_pd(zero, _mm256_loadu_pd(pa.add(i))));
        i += 4;
    }
    while i < n {
        let v = *pa.add(i);
        *pd.add(i) = if v > 0.0 { v } else { 0.0 };
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn vec_axpy_f32_slice(alpha: f32, pb: *const f32, pd: *mut f32, n: usize) {
    use std::arch::x86_64::*;
    let va = _mm256_set1_ps(alpha);
    let mut i = 0;
    while i + 32 <= n {
        for u in 0..4 {
            let off = i + u * 8;
            let d0 = _mm256_loadu_ps(pd.add(off));
            let b0 = _mm256_loadu_ps(pb.add(off));
            _mm256_storeu_ps(pd.add(off), _mm256_fmadd_ps(va, b0, d0));
        }
        i += 32;
    }
    while i + 8 <= n {
        let d0 = _mm256_loadu_ps(pd.add(i));
        let b0 = _mm256_loadu_ps(pb.add(i));
        _mm256_storeu_ps(pd.add(i), _mm256_fmadd_ps(va, b0, d0));
        i += 8;
    }
    while i < n {
        *pd.add(i) = alpha.mul_add(*pb.add(i), *pd.add(i));
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn vec_dot_f32_slice(pa: *const f32, pb: *const f32, n: usize) -> f32 {
    use std::arch::x86_64::*;
    let mut s0 = _mm256_setzero_ps();
    let mut s1 = _mm256_setzero_ps();
    let mut s2 = _mm256_setzero_ps();
    let mut s3 = _mm256_setzero_ps();
    let mut i = 0;
    while i + 32 <= n {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i + 8)), _mm256_loadu_ps(pb.add(i + 8)), s1);
        s2 = _mm256_fmadd_ps(
            _mm256_loadu_ps(pa.add(i + 16)),
            _mm256_loadu_ps(pb.add(i + 16)),
            s2,
        );
        s3 = _mm256_fmadd_ps(
            _mm256_loadu_ps(pa.add(i + 24)),
            _mm256_loadu_ps(pb.add(i + 24)),
            s3,
        );
        i += 32;
    }
    s0 = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
    while i + 8 <= n {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)), s0);
        i += 8;
    }
    let hi = _mm256_extractf128_ps(s0, 1);
    let lo = _mm256_castps256_ps128(s0);
    let sum4 = _mm_add_ps(lo, hi);
    let sum2 = _mm_hadd_ps(sum4, sum4);
    let sum1 = _mm_hadd_ps(sum2, sum2);
    let mut total = _mm_cvtss_f32(sum1);
    while i < n {
        total = (*pa.add(i)).mul_add(*pb.add(i), total);
        i += 1;
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn vec_add_f32_slice(pa: *const f32, pb: *const f32, pd: *mut f32, n: usize) {
    use std::arch::x86_64::*;
    let mut i = 0;
    while i + 32 <= n {
        for u in 0..4 {
            let off = i + u * 8;
            let va = _mm256_loadu_ps(pa.add(off));
            let vb = _mm256_loadu_ps(pb.add(off));
            _mm256_storeu_ps(pd.add(off), _mm256_add_ps(va, vb));
        }
        i += 32;
    }
    while i + 8 <= n {
        let va = _mm256_loadu_ps(pa.add(i));
        let vb = _mm256_loadu_ps(pb.add(i));
        _mm256_storeu_ps(pd.add(i), _mm256_add_ps(va, vb));
        i += 8;
    }
    while i < n {
        *pd.add(i) = *pa.add(i) + *pb.add(i);
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn vec_mul_f32_slice(pa: *const f32, pb: *const f32, pd: *mut f32, n: usize) {
    use std::arch::x86_64::*;
    let mut i = 0;
    while i + 32 <= n {
        for u in 0..4 {
            let off = i + u * 8;
            let va = _mm256_loadu_ps(pa.add(off));
            let vb = _mm256_loadu_ps(pb.add(off));
            _mm256_storeu_ps(pd.add(off), _mm256_mul_ps(va, vb));
        }
        i += 32;
    }
    while i + 8 <= n {
        let va = _mm256_loadu_ps(pa.add(i));
        let vb = _mm256_loadu_ps(pb.add(i));
        _mm256_storeu_ps(pd.add(i), _mm256_mul_ps(va, vb));
        i += 8;
    }
    while i < n {
        *pd.add(i) = *pa.add(i) * *pb.add(i);
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn vec_scale_f32_slice(alpha: f32, pb: *const f32, pd: *mut f32, n: usize) {
    use std::arch::x86_64::*;
    let va = _mm256_set1_ps(alpha);
    let mut i = 0;
    while i + 32 <= n {
        for u in 0..4 {
            let off = i + u * 8;
            _mm256_storeu_ps(pd.add(off), _mm256_mul_ps(va, _mm256_loadu_ps(pb.add(off))));
        }
        i += 32;
    }
    while i + 8 <= n {
        _mm256_storeu_ps(pd.add(i), _mm256_mul_ps(va, _mm256_loadu_ps(pb.add(i))));
        i += 8;
    }
    while i < n {
        *pd.add(i) = alpha * *pb.add(i);
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn vec_relu_f32_slice(pa: *const f32, pd: *mut f32, n: usize) {
    use std::arch::x86_64::*;
    let zero = _mm256_setzero_ps();
    let mut i = 0;
    while i + 32 <= n {
        for u in 0..4 {
            let off = i + u * 8;
            _mm256_storeu_ps(pd.add(off), _mm256_max_ps(zero, _mm256_loadu_ps(pa.add(off))));
        }
        i += 32;
    }
    while i + 8 <= n {
        _mm256_storeu_ps(pd.add(i), _mm256_max_ps(zero, _mm256_loadu_ps(pa.add(i))));
        i += 8;
    }
    while i < n {
        let v = *pa.add(i);
        *pd.add(i) = if v > 0.0 { v } else { 0.0 };
        i += 1;
    }
}

/// Register-resident single-pass AVX2+FMA `f32` `exp(x)` (8 floats/vector, < 1.5 ULP):
/// Cody-Waite 2-part range reduction `x = k * ln(2) + r` (`|r| <= ln(2)/2`), degree-6
/// FMA Horner polynomial, and exact `2^k` IEEE-754 exponent reconstruction.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn vec_exp_f32_slice(pa: *const f32, pd: *mut f32, n: usize) {
    use std::arch::x86_64::*;
    let v_min = _mm256_set1_ps(-87.336544f32);
    let v_max = _mm256_set1_ps(88.722839f32);
    let v_log2e = _mm256_set1_ps(std::f32::consts::LOG2_E);
    let v_ln2_hi = _mm256_set1_ps(0.693359375f32);
    let v_ln2_lo = _mm256_set1_ps(-2.12194440e-4f32);
    let c6 = _mm256_set1_ps(1.3888889e-3f32);
    let c5 = _mm256_set1_ps(8.3333338e-3f32);
    let c4 = _mm256_set1_ps(4.1666668e-2f32);
    let c3 = _mm256_set1_ps(1.6666667e-1f32);
    let c2 = _mm256_set1_ps(0.5f32);
    let v_one = _mm256_set1_ps(1.0f32);
    let v_bias = _mm256_set1_epi32(127);

    let mut i = 0;
    while i + 8 <= n {
        let raw = _mm256_loadu_ps(pa.add(i));
        let underflow_mask = _mm256_cmp_ps(raw, v_min, _CMP_GE_OQ);
        let x = _mm256_min_ps(_mm256_max_ps(raw, v_min), v_max);
        let kf = _mm256_round_ps(
            _mm256_mul_ps(x, v_log2e),
            _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC,
        );
        let r = _mm256_fnmadd_ps(kf, v_ln2_lo, _mm256_fnmadd_ps(kf, v_ln2_hi, x));
        let mut p = _mm256_fmadd_ps(c6, r, c5);
        p = _mm256_fmadd_ps(p, r, c4);
        p = _mm256_fmadd_ps(p, r, c3);
        p = _mm256_fmadd_ps(p, r, c2);
        p = _mm256_fmadd_ps(p, _mm256_mul_ps(r, r), _mm256_add_ps(r, v_one));
        let ki = _mm256_cvtps_epi32(kf);
        let pow2k = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(ki, v_bias), 23));
        let res = _mm256_and_ps(_mm256_mul_ps(p, pow2k), underflow_mask);
        _mm256_storeu_ps(pd.add(i), res);
        i += 8;
    }
    while i < n {
        *pd.add(i) = (*pa.add(i)).exp();
        i += 1;
    }
}

/// Register-resident single-pass AVX2+FMA `f64` `exp(x)` (4 doubles/vector, < 1.5 ULP):
/// Cody-Waite 2-part range reduction `x = k * ln(2) + r`, degree-11 Horner polynomial,
/// and split `2^{k1} * 2^{k2}` IEEE-754 exponent scaling across `[-708.396, 709.782]`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn vec_exp_f64_slice(pa: *const f64, pd: *mut f64, n: usize) {
    use std::arch::x86_64::*;
    let v_min = _mm256_set1_pd(-708.3964185322641f64);
    let v_max = _mm256_set1_pd(709.782712893384f64);
    let v_log2e = _mm256_set1_pd(std::f64::consts::LOG2_E);
    let v_ln2_hi = _mm256_set1_pd(6.93147180369123816490e-01f64);
    let v_ln2_lo = _mm256_set1_pd(1.90821492927058770002e-10f64);
    let c11 = _mm256_set1_pd(1.0f64 / 39916800.0);
    let c10 = _mm256_set1_pd(1.0f64 / 3628800.0);
    let c9 = _mm256_set1_pd(1.0f64 / 362880.0);
    let c8 = _mm256_set1_pd(1.0f64 / 40320.0);
    let c7 = _mm256_set1_pd(1.0f64 / 5040.0);
    let c6 = _mm256_set1_pd(1.0f64 / 720.0);
    let c5 = _mm256_set1_pd(1.0f64 / 120.0);
    let c4 = _mm256_set1_pd(1.0f64 / 24.0);
    let c3 = _mm256_set1_pd(1.0f64 / 6.0);
    let c2 = _mm256_set1_pd(0.5f64);
    let v_one = _mm256_set1_pd(1.0f64);
    let bias128 = _mm_set1_epi32(1023);

    let mut i = 0;
    while i + 4 <= n {
        let raw = _mm256_loadu_pd(pa.add(i));
        let underflow_mask = _mm256_cmp_pd(raw, v_min, _CMP_GE_OQ);
        let x = _mm256_min_pd(_mm256_max_ps_or_pd_helper_min(raw, v_min), v_max);
        let kf = _mm256_round_pd(
            _mm256_mul_pd(x, v_log2e),
            _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC,
        );
        let r = _mm256_fnmadd_pd(kf, v_ln2_lo, _mm256_fnmadd_pd(kf, v_ln2_hi, x));
        let mut p = _mm256_fmadd_pd(c11, r, c10);
        p = _mm256_fmadd_pd(p, r, c9);
        p = _mm256_fmadd_pd(p, r, c8);
        p = _mm256_fmadd_pd(p, r, c7);
        p = _mm256_fmadd_pd(p, r, c6);
        p = _mm256_fmadd_pd(p, r, c5);
        p = _mm256_fmadd_pd(p, r, c4);
        p = _mm256_fmadd_pd(p, r, c3);
        p = _mm256_fmadd_pd(p, r, c2);
        p = _mm256_fmadd_pd(p, _mm256_mul_pd(r, r), _mm256_add_pd(r, v_one));

        let ki32 = _mm256_cvtpd_epi32(kf);
        let k1_32 = _mm_srai_epi32(ki32, 1);
        let k2_32 = _mm_sub_epi32(ki32, k1_32);
        let pow1 = _mm256_castsi256_pd(_mm256_slli_epi64(
            _mm256_cvtepi32_epi64(_mm_add_epi32(k1_32, bias128)),
            52,
        ));
        let pow2 = _mm256_castsi256_pd(_mm256_slli_epi64(
            _mm256_cvtepi32_epi64(_mm_add_epi32(k2_32, bias128)),
            52,
        ));
        let res = _mm256_and_pd(_mm256_mul_pd(_mm256_mul_pd(p, pow1), pow2), underflow_mask);
        _mm256_storeu_pd(pd.add(i), res);
        i += 4;
    }
    while i < n {
        *pd.add(i) = (*pa.add(i)).exp();
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn _mm256_max_ps_or_pd_helper_min(
    a: std::arch::x86_64::__m256d,
    b: std::arch::x86_64::__m256d,
) -> std::arch::x86_64::__m256d {
    std::arch::x86_64::_mm256_max_pd(a, b)
}

/// Fast single-pass AVX2+FMA `f32` `1 / sqrt(x)` (`vrsqrtps` + 1 FMA Newton-Raphson step, < 1.5 ULP).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn vec_rsqrt_f32_slice(pa: *const f32, pd: *mut f32, n: usize) {
    use std::arch::x86_64::*;
    let zero = _mm256_setzero_ps();
    let pos_inf = _mm256_set1_ps(f32::INFINITY);
    let neg_half = _mm256_set1_ps(-0.5f32);
    let three_halves = _mm256_set1_ps(1.5f32);
    let mut i = 0;
    while i + 8 <= n {
        let x = _mm256_loadu_ps(pa.add(i));
        let y0 = _mm256_rsqrt_ps(x);
        let hx = _mm256_mul_ps(neg_half, x);
        let corr = _mm256_fmadd_ps(hx, _mm256_mul_ps(y0, y0), three_halves);
        let y1 = _mm256_mul_ps(y0, corr);
        let normal = _mm256_and_ps(
            _mm256_cmp_ps(x, zero, _CMP_GT_OQ),
            _mm256_cmp_ps(x, pos_inf, _CMP_LT_OQ),
        );
        _mm256_storeu_ps(pd.add(i), _mm256_blendv_ps(y0, y1, normal));
        i += 8;
    }
    while i < n {
        *pd.add(i) = 1.0 / (*pa.add(i)).sqrt();
        i += 1;
    }
}

/// Fast single-pass AVX2+FMA `f64` `1 / sqrt(x)` (`vrsqrtps` seed + 3 FMA Newton-Raphson steps, < 1 ULP).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn vec_rsqrt_f64_slice(pa: *const f64, pd: *mut f64, n: usize) {
    use std::arch::x86_64::*;
    let zero = _mm256_setzero_pd();
    let pos_inf = _mm256_set1_pd(f64::INFINITY);
    let neg_half = _mm256_set1_pd(-0.5f64);
    let three_halves = _mm256_set1_pd(1.5f64);
    let mut i = 0;
    while i + 4 <= n {
        let x = _mm256_loadu_pd(pa.add(i));
        let seed_f32 = _mm_rsqrt_ps(_mm256_cvtpd_ps(x));
        let y0 = _mm256_cvtps_pd(seed_f32);
        let hx = _mm256_mul_pd(neg_half, x);
        let mut y = _mm256_mul_pd(y0, _mm256_fmadd_pd(hx, _mm256_mul_pd(y0, y0), three_halves));
        y = _mm256_mul_pd(y, _mm256_fmadd_pd(hx, _mm256_mul_pd(y, y), three_halves));
        y = _mm256_mul_pd(y, _mm256_fmadd_pd(hx, _mm256_mul_pd(y, y), three_halves));
        let normal = _mm256_and_pd(
            _mm256_cmp_pd(x, zero, _CMP_GT_OQ),
            _mm256_cmp_pd(x, pos_inf, _CMP_LT_OQ),
        );
        _mm256_storeu_pd(pd.add(i), _mm256_blendv_pd(y0, y, normal));
        i += 4;
    }
    while i < n {
        *pd.add(i) = 1.0 / (*pa.add(i)).sqrt();
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn vec_sum_f64_slice(pa: *const f64, n: usize) -> f64 {
    use std::arch::x86_64::*;
    let mut s0 = _mm256_setzero_pd();
    let mut s1 = _mm256_setzero_pd();
    let mut s2 = _mm256_setzero_pd();
    let mut s3 = _mm256_setzero_pd();
    let mut i = 0;
    while i + 16 <= n {
        s0 = _mm256_add_pd(s0, _mm256_loadu_pd(pa.add(i)));
        s1 = _mm256_add_pd(s1, _mm256_loadu_pd(pa.add(i + 4)));
        s2 = _mm256_add_pd(s2, _mm256_loadu_pd(pa.add(i + 8)));
        s3 = _mm256_add_pd(s3, _mm256_loadu_pd(pa.add(i + 12)));
        i += 16;
    }
    s0 = _mm256_add_pd(_mm256_add_pd(s0, s1), _mm256_add_pd(s2, s3));
    while i + 4 <= n {
        s0 = _mm256_add_pd(s0, _mm256_loadu_pd(pa.add(i)));
        i += 4;
    }
    let hi = _mm256_extractf128_pd(s0, 1);
    let lo = _mm256_castpd256_pd128(s0);
    let sum2 = _mm_add_pd(lo, hi);
    let sum1 = _mm_hadd_pd(sum2, sum2);
    let mut total = _mm_cvtsd_f64(sum1);
    while i < n {
        total += *pa.add(i);
        i += 1;
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn vec_max_f64_slice(pa: *const f64, n: usize) -> f64 {
    use std::arch::x86_64::*;
    let mut m0 = _mm256_set1_pd(f64::NEG_INFINITY);
    let mut m1 = m0;
    let mut m2 = m0;
    let mut m3 = m0;
    let mut i = 0;
    while i + 16 <= n {
        m0 = _mm256_max_pd(m0, _mm256_loadu_pd(pa.add(i)));
        m1 = _mm256_max_pd(m1, _mm256_loadu_pd(pa.add(i + 4)));
        m2 = _mm256_max_pd(m2, _mm256_loadu_pd(pa.add(i + 8)));
        m3 = _mm256_max_pd(m3, _mm256_loadu_pd(pa.add(i + 12)));
        i += 16;
    }
    m0 = _mm256_max_pd(_mm256_max_pd(m0, m1), _mm256_max_pd(m2, m3));
    while i + 4 <= n {
        m0 = _mm256_max_pd(m0, _mm256_loadu_pd(pa.add(i)));
        i += 4;
    }
    let hi = _mm256_extractf128_pd(m0, 1);
    let lo = _mm256_castpd256_pd128(m0);
    let max2 = _mm_max_pd(lo, hi);
    let shuf = _mm_unpackhi_pd(max2, max2);
    let max1 = _mm_max_sd(max2, shuf);
    let mut best = _mm_cvtsd_f64(max1);
    while i < n {
        let v = *pa.add(i);
        if v > best {
            best = v;
        }
        i += 1;
    }
    best
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn vec_sum_f32_slice(pa: *const f32, n: usize) -> f32 {
    use std::arch::x86_64::*;
    let mut s0 = _mm256_setzero_ps();
    let mut s1 = _mm256_setzero_ps();
    let mut s2 = _mm256_setzero_ps();
    let mut s3 = _mm256_setzero_ps();
    let mut i = 0;
    while i + 32 <= n {
        s0 = _mm256_add_ps(s0, _mm256_loadu_ps(pa.add(i)));
        s1 = _mm256_add_ps(s1, _mm256_loadu_ps(pa.add(i + 8)));
        s2 = _mm256_add_ps(s2, _mm256_loadu_ps(pa.add(i + 16)));
        s3 = _mm256_add_ps(s3, _mm256_loadu_ps(pa.add(i + 24)));
        i += 32;
    }
    s0 = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
    while i + 8 <= n {
        s0 = _mm256_add_ps(s0, _mm256_loadu_ps(pa.add(i)));
        i += 8;
    }
    let hi = _mm256_extractf128_ps(s0, 1);
    let lo = _mm256_castps256_ps128(s0);
    let sum4 = _mm_add_ps(lo, hi);
    let sum2 = _mm_hadd_ps(sum4, sum4);
    let sum1 = _mm_hadd_ps(sum2, sum2);
    let mut total = _mm_cvtss_f32(sum1);
    while i < n {
        total += *pa.add(i);
        i += 1;
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn vec_max_f32_slice(pa: *const f32, n: usize) -> f32 {
    use std::arch::x86_64::*;
    let mut m0 = _mm256_set1_ps(f32::NEG_INFINITY);
    let mut m1 = m0;
    let mut m2 = m0;
    let mut m3 = m0;
    let mut i = 0;
    while i + 32 <= n {
        m0 = _mm256_max_ps(m0, _mm256_loadu_ps(pa.add(i)));
        m1 = _mm256_max_ps(m1, _mm256_loadu_ps(pa.add(i + 8)));
        m2 = _mm256_max_ps(m2, _mm256_loadu_ps(pa.add(i + 16)));
        m3 = _mm256_max_ps(m3, _mm256_loadu_ps(pa.add(i + 24)));
        i += 32;
    }
    m0 = _mm256_max_ps(_mm256_max_ps(m0, m1), _mm256_max_ps(m2, m3));
    while i + 8 <= n {
        m0 = _mm256_max_ps(m0, _mm256_loadu_ps(pa.add(i)));
        i += 8;
    }
    let hi = _mm256_extractf128_ps(m0, 1);
    let lo = _mm256_castps256_ps128(m0);
    let max4 = _mm_max_ps(lo, hi);
    let max2 = _mm_max_ps(max4, _mm_movehl_ps(max4, max4));
    let max1 = _mm_max_ss(max2, _mm_shuffle_ps(max2, max2, 1));
    let mut best = _mm_cvtss_f32(max1);
    while i < n {
        let v = *pa.add(i);
        if v > best {
            best = v;
        }
        i += 1;
    }
    best
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn exec_vec_op_avx2(a: u64, b: u64, dst: u64, len: u64, op: u64) {
    let n = len as usize;
    match op {
        VEC_F64_ADD | VEC_F64_MUL | VEC_F64_ADD_RELU_FUSED => {
            let bytes = n.saturating_mul(8);
            let (threads, _) = variant_threads_config();
            if n >= VEC_MT_MIN_LEN
                && threads > 1
                && safe_parallel_alias(a, bytes, dst, bytes)
                && safe_parallel_alias(b, bytes, dst, bytes)
            {
                let chunks = n.div_ceil(VEC_MT_CHUNK);
                let nt = threads.min(chunks).max(1);
                let next = CachePadded(AtomicUsize::new(0));
                ParallelPool::global().run(nt, |_tid, _n| loop {
                    let c = next.0.fetch_add(1, Ordering::Relaxed);
                    if c >= chunks {
                        break;
                    }
                    let i0 = c * VEC_MT_CHUNK;
                    let cnt = (n - i0).min(VEC_MT_CHUNK);
                    unsafe {
                        let pa = (a as *const f64).add(i0);
                        let pb = (b as *const f64).add(i0);
                        let pd = (dst as *mut f64).add(i0);
                        if op == VEC_F64_ADD {
                            vec_add_f64_slice(pa, pb, pd, cnt);
                        } else if op == VEC_F64_MUL {
                            vec_mul_f64_slice(pa, pb, pd, cnt);
                        } else {
                            vec_add_relu_f64_slice(pa, pb, pd, cnt);
                        }
                    }
                });
            } else if op == VEC_F64_ADD {
                vec_add_f64_slice(a as *const f64, b as *const f64, dst as *mut f64, n);
            } else if op == VEC_F64_MUL {
                vec_mul_f64_slice(a as *const f64, b as *const f64, dst as *mut f64, n);
            } else {
                vec_add_relu_f64_slice(a as *const f64, b as *const f64, dst as *mut f64, n);
            }
        }
        VEC_F64_AXPY => {
            let alpha = *(a as *const f64);
            let bytes = n.saturating_mul(8);
            let (threads, _) = variant_threads_config();
            if n >= VEC_MT_MIN_LEN
                && threads > 1
                && safe_parallel_alias(b, bytes, dst, bytes)
                && (a.saturating_add(8) <= dst || dst.saturating_add(bytes as u64) <= a)
            {
                let chunks = n.div_ceil(VEC_MT_CHUNK);
                let nt = threads.min(chunks).max(1);
                let next = CachePadded(AtomicUsize::new(0));
                ParallelPool::global().run(nt, |_tid, _n| loop {
                    let c = next.0.fetch_add(1, Ordering::Relaxed);
                    if c >= chunks {
                        break;
                    }
                    let i0 = c * VEC_MT_CHUNK;
                    let cnt = (n - i0).min(VEC_MT_CHUNK);
                    unsafe {
                        vec_axpy_f64_slice(
                            alpha,
                            (b as *const f64).add(i0),
                            (dst as *mut f64).add(i0),
                            cnt,
                        );
                    }
                });
            } else {
                vec_axpy_f64_slice(alpha, b as *const f64, dst as *mut f64, n);
            }
        }
        VEC_F64_DOT => {
            let (threads, _) = variant_threads_config();
            if n >= VEC_MT_MIN_LEN && threads > 1 {
                let chunks = n.div_ceil(VEC_MT_CHUNK);
                let nt = threads.min(chunks).max(1);
                let next = CachePadded(AtomicUsize::new(0));
                let mut partials: Vec<CachePadded<std::sync::atomic::AtomicU64>> =
                    Vec::with_capacity(chunks);
                for _ in 0..chunks {
                    partials.push(CachePadded(std::sync::atomic::AtomicU64::new(0)));
                }
                ParallelPool::global().run(nt, |_tid, _n| loop {
                    let c = next.0.fetch_add(1, Ordering::Relaxed);
                    if c >= chunks {
                        break;
                    }
                    let i0 = c * VEC_MT_CHUNK;
                    let cnt = (n - i0).min(VEC_MT_CHUNK);
                    let s = unsafe {
                        vec_dot_f64_slice((a as *const f64).add(i0), (b as *const f64).add(i0), cnt)
                    };
                    partials[c].0.store(s.to_bits(), Ordering::Relaxed);
                });
                let mut total = 0.0f64;
                for p in &partials {
                    total += f64::from_bits(p.0.load(Ordering::Relaxed));
                }
                *(dst as *mut f64) = total;
            } else {
                *(dst as *mut f64) = vec_dot_f64_slice(a as *const f64, b as *const f64, n);
            }
        }
        VEC_F64_SCALE => {
            let alpha = *(a as *const f64);
            let bytes = n.saturating_mul(8);
            let (threads, _) = variant_threads_config();
            if n >= VEC_MT_MIN_LEN
                && threads > 1
                && safe_parallel_alias(b, bytes, dst, bytes)
                && (a.saturating_add(8) <= dst || dst.saturating_add(bytes as u64) <= a)
            {
                let chunks = n.div_ceil(VEC_MT_CHUNK);
                let nt = threads.min(chunks).max(1);
                let next = CachePadded(AtomicUsize::new(0));
                ParallelPool::global().run(nt, |_tid, _n| loop {
                    let c = next.0.fetch_add(1, Ordering::Relaxed);
                    if c >= chunks {
                        break;
                    }
                    let i0 = c * VEC_MT_CHUNK;
                    let cnt = (n - i0).min(VEC_MT_CHUNK);
                    unsafe {
                        vec_scale_f64_slice(
                            alpha,
                            (b as *const f64).add(i0),
                            (dst as *mut f64).add(i0),
                            cnt,
                        );
                    }
                });
            } else {
                vec_scale_f64_slice(alpha, b as *const f64, dst as *mut f64, n);
            }
        }
        VEC_F64_RELU => {
            let bytes = n.saturating_mul(8);
            let (threads, _) = variant_threads_config();
            if n >= VEC_MT_MIN_LEN && threads > 1 && safe_parallel_alias(a, bytes, dst, bytes) {
                let chunks = n.div_ceil(VEC_MT_CHUNK);
                let nt = threads.min(chunks).max(1);
                let next = CachePadded(AtomicUsize::new(0));
                ParallelPool::global().run(nt, |_tid, _n| loop {
                    let c = next.0.fetch_add(1, Ordering::Relaxed);
                    if c >= chunks {
                        break;
                    }
                    let i0 = c * VEC_MT_CHUNK;
                    let cnt = (n - i0).min(VEC_MT_CHUNK);
                    unsafe {
                        vec_relu_f64_slice(
                            (a as *const f64).add(i0),
                            (dst as *mut f64).add(i0),
                            cnt,
                        );
                    }
                });
            } else {
                vec_relu_f64_slice(a as *const f64, dst as *mut f64, n);
            }
        }
        op if (op & VEC_CLEAR_GEMM_FLAGS) == VEC_F64_GEMM => {
            let (m, nn, k) = decode_gemm_dims(len);
            gemm_f64_avx2(
                a as *const f64,
                b as *const f64,
                dst as *mut f64,
                m as usize,
                nn as usize,
                k as usize,
                (op & VEC_FLAG_ZERO_C) != 0,
                (op & VEC_FLAG_TRANS_A) != 0,
                (op & VEC_FLAG_TRANS_B) != 0,
            );
        }
        VEC_F32_AXPY => {
            let alpha = *(a as *const f32);
            let bytes = n.saturating_mul(4);
            let (threads, _) = variant_threads_config();
            if n >= VEC_MT_MIN_LEN
                && threads > 1
                && safe_parallel_alias(b, bytes, dst, bytes)
                && (a.saturating_add(4) <= dst || dst.saturating_add(bytes as u64) <= a)
            {
                let chunks = n.div_ceil(VEC_MT_CHUNK);
                let nt = threads.min(chunks).max(1);
                let next = CachePadded(AtomicUsize::new(0));
                ParallelPool::global().run(nt, |_tid, _n| loop {
                    let c = next.0.fetch_add(1, Ordering::Relaxed);
                    if c >= chunks {
                        break;
                    }
                    let i0 = c * VEC_MT_CHUNK;
                    let cnt = (n - i0).min(VEC_MT_CHUNK);
                    unsafe {
                        vec_axpy_f32_slice(
                            alpha,
                            (b as *const f32).add(i0),
                            (dst as *mut f32).add(i0),
                            cnt,
                        );
                    }
                });
            } else {
                vec_axpy_f32_slice(alpha, b as *const f32, dst as *mut f32, n);
            }
        }
        VEC_F32_DOT => {
            let (threads, _) = variant_threads_config();
            if n >= VEC_MT_MIN_LEN && threads > 1 {
                let chunks = n.div_ceil(VEC_MT_CHUNK);
                let nt = threads.min(chunks).max(1);
                let next = CachePadded(AtomicUsize::new(0));
                let mut partials: Vec<CachePadded<std::sync::atomic::AtomicU32>> =
                    Vec::with_capacity(chunks);
                for _ in 0..chunks {
                    partials.push(CachePadded(std::sync::atomic::AtomicU32::new(0)));
                }
                ParallelPool::global().run(nt, |_tid, _n| loop {
                    let c = next.0.fetch_add(1, Ordering::Relaxed);
                    if c >= chunks {
                        break;
                    }
                    let i0 = c * VEC_MT_CHUNK;
                    let cnt = (n - i0).min(VEC_MT_CHUNK);
                    let s = unsafe {
                        vec_dot_f32_slice((a as *const f32).add(i0), (b as *const f32).add(i0), cnt)
                    };
                    partials[c].0.store(s.to_bits(), Ordering::Relaxed);
                });
                let mut total = 0.0f32;
                for p in &partials {
                    total += f32::from_bits(p.0.load(Ordering::Relaxed));
                }
                *(dst as *mut f32) = total;
            } else {
                *(dst as *mut f32) = vec_dot_f32_slice(a as *const f32, b as *const f32, n);
            }
        }
        op if (op & VEC_CLEAR_GEMM_FLAGS) == VEC_F32_GEMM => {
            let (m, nn, k) = decode_gemm_dims(len);
            gemm_f32_avx2(
                a as *const f32,
                b as *const f32,
                dst as *mut f32,
                m as usize,
                nn as usize,
                k as usize,
                (op & VEC_FLAG_ZERO_C) != 0,
                (op & VEC_FLAG_TRANS_A) != 0,
                (op & VEC_FLAG_TRANS_B) != 0,
            );
        }
        VEC_F64_EXP | VEC_F64_RSQRT => {
            let bytes = n.saturating_mul(8);
            let (threads, _) = variant_threads_config();
            if n >= VEC_MT_MIN_LEN && threads > 1 && safe_parallel_alias(a, bytes, dst, bytes) {
                let chunks = n.div_ceil(VEC_MT_CHUNK);
                let nt = threads.min(chunks).max(1);
                let next = CachePadded(AtomicUsize::new(0));
                ParallelPool::global().run(nt, |_tid, _n| loop {
                    let c = next.0.fetch_add(1, Ordering::Relaxed);
                    if c >= chunks {
                        break;
                    }
                    let i0 = c * VEC_MT_CHUNK;
                    let cnt = (n - i0).min(VEC_MT_CHUNK);
                    unsafe {
                        let pa = (a as *const f64).add(i0);
                        let pd = (dst as *mut f64).add(i0);
                        if op == VEC_F64_EXP {
                            vec_exp_f64_slice(pa, pd, cnt);
                        } else {
                            vec_rsqrt_f64_slice(pa, pd, cnt);
                        }
                    }
                });
            } else if op == VEC_F64_EXP {
                vec_exp_f64_slice(a as *const f64, dst as *mut f64, n);
            } else {
                vec_rsqrt_f64_slice(a as *const f64, dst as *mut f64, n);
            }
        }
        VEC_F32_ADD | VEC_F32_MUL => {
            let bytes = n.saturating_mul(4);
            let (threads, _) = variant_threads_config();
            if n >= VEC_MT_MIN_LEN
                && threads > 1
                && safe_parallel_alias(a, bytes, dst, bytes)
                && safe_parallel_alias(b, bytes, dst, bytes)
            {
                let chunks = n.div_ceil(VEC_MT_CHUNK);
                let nt = threads.min(chunks).max(1);
                let next = CachePadded(AtomicUsize::new(0));
                ParallelPool::global().run(nt, |_tid, _n| loop {
                    let c = next.0.fetch_add(1, Ordering::Relaxed);
                    if c >= chunks {
                        break;
                    }
                    let i0 = c * VEC_MT_CHUNK;
                    let cnt = (n - i0).min(VEC_MT_CHUNK);
                    unsafe {
                        let pa = (a as *const f32).add(i0);
                        let pb = (b as *const f32).add(i0);
                        let pd = (dst as *mut f32).add(i0);
                        if op == VEC_F32_ADD {
                            vec_add_f32_slice(pa, pb, pd, cnt);
                        } else {
                            vec_mul_f32_slice(pa, pb, pd, cnt);
                        }
                    }
                });
            } else if op == VEC_F32_ADD {
                vec_add_f32_slice(a as *const f32, b as *const f32, dst as *mut f32, n);
            } else {
                vec_mul_f32_slice(a as *const f32, b as *const f32, dst as *mut f32, n);
            }
        }
        VEC_F32_SCALE => {
            let alpha = *(a as *const f32);
            let bytes = n.saturating_mul(4);
            let (threads, _) = variant_threads_config();
            if n >= VEC_MT_MIN_LEN
                && threads > 1
                && safe_parallel_alias(b, bytes, dst, bytes)
                && (a.saturating_add(4) <= dst || dst.saturating_add(bytes as u64) <= a)
            {
                let chunks = n.div_ceil(VEC_MT_CHUNK);
                let nt = threads.min(chunks).max(1);
                let next = CachePadded(AtomicUsize::new(0));
                ParallelPool::global().run(nt, |_tid, _n| loop {
                    let c = next.0.fetch_add(1, Ordering::Relaxed);
                    if c >= chunks {
                        break;
                    }
                    let i0 = c * VEC_MT_CHUNK;
                    let cnt = (n - i0).min(VEC_MT_CHUNK);
                    unsafe {
                        vec_scale_f32_slice(
                            alpha,
                            (b as *const f32).add(i0),
                            (dst as *mut f32).add(i0),
                            cnt,
                        );
                    }
                });
            } else {
                vec_scale_f32_slice(alpha, b as *const f32, dst as *mut f32, n);
            }
        }
        VEC_F32_RELU | VEC_F32_EXP | VEC_F32_RSQRT => {
            let bytes = n.saturating_mul(4);
            let (threads, _) = variant_threads_config();
            if n >= VEC_MT_MIN_LEN && threads > 1 && safe_parallel_alias(a, bytes, dst, bytes) {
                let chunks = n.div_ceil(VEC_MT_CHUNK);
                let nt = threads.min(chunks).max(1);
                let next = CachePadded(AtomicUsize::new(0));
                ParallelPool::global().run(nt, |_tid, _n| loop {
                    let c = next.0.fetch_add(1, Ordering::Relaxed);
                    if c >= chunks {
                        break;
                    }
                    let i0 = c * VEC_MT_CHUNK;
                    let cnt = (n - i0).min(VEC_MT_CHUNK);
                    unsafe {
                        let pa = (a as *const f32).add(i0);
                        let pd = (dst as *mut f32).add(i0);
                        if op == VEC_F32_RELU {
                            vec_relu_f32_slice(pa, pd, cnt);
                        } else if op == VEC_F32_EXP {
                            vec_exp_f32_slice(pa, pd, cnt);
                        } else {
                            vec_rsqrt_f32_slice(pa, pd, cnt);
                        }
                    }
                });
            } else if op == VEC_F32_RELU {
                vec_relu_f32_slice(a as *const f32, dst as *mut f32, n);
            } else if op == VEC_F32_EXP {
                vec_exp_f32_slice(a as *const f32, dst as *mut f32, n);
            } else {
                vec_rsqrt_f32_slice(a as *const f32, dst as *mut f32, n);
            }
        }
        VEC_F64_SUM | VEC_F64_MAX => {
            let is_sum = op == VEC_F64_SUM;
            let (threads, _) = variant_threads_config();
            if n >= VEC_MT_MIN_LEN && threads > 1 {
                let chunks = n.div_ceil(VEC_MT_CHUNK);
                let nt = threads.min(chunks).max(1);
                let next = CachePadded(AtomicUsize::new(0));
                let init_bits = if is_sum {
                    0.0f64.to_bits()
                } else {
                    f64::NEG_INFINITY.to_bits()
                };
                let mut partials: Vec<CachePadded<std::sync::atomic::AtomicU64>> =
                    Vec::with_capacity(chunks);
                for _ in 0..chunks {
                    partials.push(CachePadded(std::sync::atomic::AtomicU64::new(init_bits)));
                }
                ParallelPool::global().run(nt, |_tid, _n| loop {
                    let c = next.0.fetch_add(1, Ordering::Relaxed);
                    if c >= chunks {
                        break;
                    }
                    let i0 = c * VEC_MT_CHUNK;
                    let cnt = (n - i0).min(VEC_MT_CHUNK);
                    let r = unsafe {
                        let pa = (a as *const f64).add(i0);
                        if is_sum {
                            vec_sum_f64_slice(pa, cnt)
                        } else {
                            vec_max_f64_slice(pa, cnt)
                        }
                    };
                    partials[c].0.store(r.to_bits(), Ordering::Relaxed);
                });
                if is_sum {
                    let mut total = 0.0f64;
                    for p in &partials {
                        total += f64::from_bits(p.0.load(Ordering::Relaxed));
                    }
                    *(dst as *mut f64) = total;
                } else {
                    let mut best = f64::NEG_INFINITY;
                    for p in &partials {
                        let v = f64::from_bits(p.0.load(Ordering::Relaxed));
                        if v > best {
                            best = v;
                        }
                    }
                    *(dst as *mut f64) = best;
                }
            } else if is_sum {
                *(dst as *mut f64) = vec_sum_f64_slice(a as *const f64, n);
            } else {
                *(dst as *mut f64) = vec_max_f64_slice(a as *const f64, n);
            }
        }
        VEC_F32_SUM | VEC_F32_MAX => {
            let is_sum = op == VEC_F32_SUM;
            let (threads, _) = variant_threads_config();
            if n >= VEC_MT_MIN_LEN && threads > 1 {
                let chunks = n.div_ceil(VEC_MT_CHUNK);
                let nt = threads.min(chunks).max(1);
                let next = CachePadded(AtomicUsize::new(0));
                let init_bits = if is_sum {
                    0.0f32.to_bits()
                } else {
                    f32::NEG_INFINITY.to_bits()
                };
                let mut partials: Vec<CachePadded<std::sync::atomic::AtomicU32>> =
                    Vec::with_capacity(chunks);
                for _ in 0..chunks {
                    partials.push(CachePadded(std::sync::atomic::AtomicU32::new(init_bits)));
                }
                ParallelPool::global().run(nt, |_tid, _n| loop {
                    let c = next.0.fetch_add(1, Ordering::Relaxed);
                    if c >= chunks {
                        break;
                    }
                    let i0 = c * VEC_MT_CHUNK;
                    let cnt = (n - i0).min(VEC_MT_CHUNK);
                    let r = unsafe {
                        let pa = (a as *const f32).add(i0);
                        if is_sum {
                            vec_sum_f32_slice(pa, cnt)
                        } else {
                            vec_max_f32_slice(pa, cnt)
                        }
                    };
                    partials[c].0.store(r.to_bits(), Ordering::Relaxed);
                });
                if is_sum {
                    let mut total = 0.0f32;
                    for p in &partials {
                        total += f32::from_bits(p.0.load(Ordering::Relaxed));
                    }
                    *(dst as *mut f32) = total;
                } else {
                    let mut best = f32::NEG_INFINITY;
                    for p in &partials {
                        let v = f32::from_bits(p.0.load(Ordering::Relaxed));
                        if v > best {
                            best = v;
                        }
                    }
                    *(dst as *mut f32) = best;
                }
            } else if is_sum {
                *(dst as *mut f32) = vec_sum_f32_slice(a as *const f32, n);
            } else {
                *(dst as *mut f32) = vec_max_f32_slice(a as *const f32, n);
            }
        }
        _ => {}
    }
}

// ============================================================================
// Phase 2: GotoBLAS / BLIS 5-Loop Cache-Blocked AVX2+FMA GEMM
//   - DGEMM (`f64`): MR=6, NR=8  (12 YMM accumulators, MC=72, KC=256, NC=256)
//   - SGEMM (`f32`): MR=6, NR=16 (12 YMM accumulators, MC=96, KC=256, NC=512)
//   - Both A and B packed into contiguous 64-byte-aligned micro-panels (zero 4 KiB L1 aliasing)
//   - 4x K-unrolled micro-kernels with software prefetching
// ============================================================================

#[cfg(target_arch = "x86_64")]
#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct Align64F64([f64; 8]);

#[cfg(target_arch = "x86_64")]
#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct Align64F32([f32; 16]);

/// Pack `A[0..mb, 0..kb]` (row-major stride `lda`) into contiguous `MR=6` interleaved micro-panels:
/// panel `p` holds `kb * 6` doubles where `panel[kk * 6 + r] = A[(p*6 + r) * lda + kk]`.
/// Uses AVX2 6×4 in-register transpose + software prefetch.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn pack_a_f64(a: *const f64, lda: usize, mb: usize, kb: usize, mut dst: *mut f64) {
    use std::arch::x86_64::*;
    let mut i = 0;
    while i + 6 <= mb {
        let a0 = a.add(i * lda);
        let a1 = a.add((i + 1) * lda);
        let a2 = a.add((i + 2) * lda);
        let a3 = a.add((i + 3) * lda);
        let a4 = a.add((i + 4) * lda);
        let a5 = a.add((i + 5) * lda);
        let mut kk = 0;
        while kk + 4 <= kb {
            _mm_prefetch(a0.add(kk + 16) as *const i8, _MM_HINT_T0);
            _mm_prefetch(a1.add(kk + 16) as *const i8, _MM_HINT_T0);
            _mm_prefetch(a2.add(kk + 16) as *const i8, _MM_HINT_T0);
            _mm_prefetch(a3.add(kk + 16) as *const i8, _MM_HINT_T0);
            _mm_prefetch(a4.add(kk + 16) as *const i8, _MM_HINT_T0);
            _mm_prefetch(a5.add(kk + 16) as *const i8, _MM_HINT_T0);

            let r0 = _mm256_loadu_pd(a0.add(kk));
            let r1 = _mm256_loadu_pd(a1.add(kk));
            let r2 = _mm256_loadu_pd(a2.add(kk));
            let r3 = _mm256_loadu_pd(a3.add(kk));
            let r4 = _mm256_loadu_pd(a4.add(kk));
            let r5 = _mm256_loadu_pd(a5.add(kk));

            let u0 = _mm256_unpacklo_pd(r0, r1);
            let u1 = _mm256_unpackhi_pd(r0, r1);
            let u2 = _mm256_unpacklo_pd(r2, r3);
            let u3 = _mm256_unpackhi_pd(r2, r3);
            let u4 = _mm256_unpacklo_pd(r4, r5);
            let u5 = _mm256_unpackhi_pd(r4, r5);

            _mm256_storeu_pd(dst, _mm256_permute2f128_pd(u0, u2, 0x20));
            _mm_storeu_pd(dst.add(4), _mm256_castpd256_pd128(u4));

            _mm256_storeu_pd(dst.add(6), _mm256_permute2f128_pd(u1, u3, 0x20));
            _mm_storeu_pd(dst.add(10), _mm256_castpd256_pd128(u5));

            _mm256_storeu_pd(dst.add(12), _mm256_permute2f128_pd(u0, u2, 0x31));
            _mm_storeu_pd(dst.add(16), _mm256_extractf128_pd(u4, 1));

            _mm256_storeu_pd(dst.add(18), _mm256_permute2f128_pd(u1, u3, 0x31));
            _mm_storeu_pd(dst.add(22), _mm256_extractf128_pd(u5, 1));

            dst = dst.add(24);
            kk += 4;
        }
        while kk < kb {
            *dst = *a0.add(kk);
            *dst.add(1) = *a1.add(kk);
            *dst.add(2) = *a2.add(kk);
            *dst.add(3) = *a3.add(kk);
            *dst.add(4) = *a4.add(kk);
            *dst.add(5) = *a5.add(kk);
            dst = dst.add(6);
            kk += 1;
        }
        i += 6;
    }
    if i < mb {
        let rem = mb - i;
        for kk in 0..kb {
            for r in 0..rem {
                *dst.add(r) = *a.add((i + r) * lda + kk);
            }
            for r in rem..6 {
                *dst.add(r) = 0.0;
            }
            dst = dst.add(6);
        }
    }
}

/// Pack transposed `A^T` where `A_mem` is `[kb, mb]` with row stride `lda` (`= m`):
/// each 6-element column of `A^T` is already contiguous in memory!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn pack_a_f64_trans(a: *const f64, lda: usize, mb: usize, kb: usize, mut dst: *mut f64) {
    use std::arch::x86_64::*;
    let mut i = 0;
    while i + 6 <= mb {
        for kk in 0..kb {
            let src = a.add(kk * lda + i);
            _mm256_storeu_pd(dst, _mm256_loadu_pd(src));
            _mm_storeu_pd(dst.add(4), _mm_loadu_pd(src.add(4)));
            dst = dst.add(6);
        }
        i += 6;
    }
    if i < mb {
        let rem = mb - i;
        for kk in 0..kb {
            let src = a.add(kk * lda + i);
            for r in 0..rem {
                *dst.add(r) = *src.add(r);
            }
            for r in rem..6 {
                *dst.add(r) = 0.0;
            }
            dst = dst.add(6);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn pack_a_f64_sub(
    a: *const f64,
    m: usize,
    k: usize,
    ic: usize,
    pc: usize,
    mb: usize,
    kb: usize,
    trans_a: bool,
    dst: *mut f64,
) {
    if trans_a {
        pack_a_f64_trans(a.add(pc * m + ic), m, mb, kb, dst);
    } else {
        pack_a_f64(a.add(ic * k + pc), k, mb, kb, dst);
    }
}

/// Pack panels `p_start..p_end` of `B[0..kb, 0..nb]` (row-major stride `ldb`) into `NR=8` panels.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn pack_b_f64_panels(
    b: *const f64,
    ldb: usize,
    kb: usize,
    nb: usize,
    bp_base: *mut f64,
    p_start: usize,
    p_end: usize,
) {
    use std::arch::x86_64::*;
    for p in p_start..p_end {
        let j = p * 8;
        let mut dst = bp_base.add(p * kb * 8);
        if j + 8 <= nb {
            let mut kk = 0;
            while kk < kb {
                let src = b.add(kk * ldb + j);
                _mm256_store_pd(dst, _mm256_loadu_pd(src));
                _mm256_store_pd(dst.add(4), _mm256_loadu_pd(src.add(4)));
                dst = dst.add(8);
                kk += 1;
            }
        } else if j < nb {
            let rem = nb - j;
            for kk in 0..kb {
                let src = b.add(kk * ldb + j);
                for col in 0..rem {
                    *dst.add(col) = *src.add(col);
                }
                for col in rem..8 {
                    *dst.add(col) = 0.0;
                }
                dst = dst.add(8);
            }
        }
    }
}

/// Pack transposed `B^T` panels `p_start..p_end` where `B_mem` is `[nb, kb]` with stride `ldb` (`= k`).
/// Uses dual 4×4 AVX2 in-register transposes per `NR=8` panel.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn pack_b_f64_panels_trans(
    b: *const f64,
    ldb: usize,
    kb: usize,
    nb: usize,
    bp_base: *mut f64,
    p_start: usize,
    p_end: usize,
) {
    use std::arch::x86_64::*;
    for p in p_start..p_end {
        let j = p * 8;
        let mut dst = bp_base.add(p * kb * 8);
        if j + 8 <= nb {
            let b0 = b.add(j * ldb);
            let b1 = b.add((j + 1) * ldb);
            let b2 = b.add((j + 2) * ldb);
            let b3 = b.add((j + 3) * ldb);
            let b4 = b.add((j + 4) * ldb);
            let b5 = b.add((j + 5) * ldb);
            let b6 = b.add((j + 6) * ldb);
            let b7 = b.add((j + 7) * ldb);
            let mut kk = 0;
            while kk + 4 <= kb {
                let r0 = _mm256_loadu_pd(b0.add(kk));
                let r1 = _mm256_loadu_pd(b1.add(kk));
                let r2 = _mm256_loadu_pd(b2.add(kk));
                let r3 = _mm256_loadu_pd(b3.add(kk));
                let u0 = _mm256_unpacklo_pd(r0, r1);
                let u1 = _mm256_unpackhi_pd(r0, r1);
                let u2 = _mm256_unpacklo_pd(r2, r3);
                let u3 = _mm256_unpackhi_pd(r2, r3);

                let r4 = _mm256_loadu_pd(b4.add(kk));
                let r5 = _mm256_loadu_pd(b5.add(kk));
                let r6 = _mm256_loadu_pd(b6.add(kk));
                let r7 = _mm256_loadu_pd(b7.add(kk));
                let u4 = _mm256_unpacklo_pd(r4, r5);
                let u5 = _mm256_unpackhi_pd(r4, r5);
                let u6 = _mm256_unpacklo_pd(r6, r7);
                let u7 = _mm256_unpackhi_pd(r6, r7);

                _mm256_store_pd(dst, _mm256_permute2f128_pd(u0, u2, 0x20));
                _mm256_store_pd(dst.add(4), _mm256_permute2f128_pd(u4, u6, 0x20));
                _mm256_store_pd(dst.add(8), _mm256_permute2f128_pd(u1, u3, 0x20));
                _mm256_store_pd(dst.add(12), _mm256_permute2f128_pd(u5, u7, 0x20));
                _mm256_store_pd(dst.add(16), _mm256_permute2f128_pd(u0, u2, 0x31));
                _mm256_store_pd(dst.add(20), _mm256_permute2f128_pd(u4, u6, 0x31));
                _mm256_store_pd(dst.add(24), _mm256_permute2f128_pd(u1, u3, 0x31));
                _mm256_store_pd(dst.add(28), _mm256_permute2f128_pd(u5, u7, 0x31));

                dst = dst.add(32);
                kk += 4;
            }
            while kk < kb {
                *dst = *b0.add(kk);
                *dst.add(1) = *b1.add(kk);
                *dst.add(2) = *b2.add(kk);
                *dst.add(3) = *b3.add(kk);
                *dst.add(4) = *b4.add(kk);
                *dst.add(5) = *b5.add(kk);
                *dst.add(6) = *b6.add(kk);
                *dst.add(7) = *b7.add(kk);
                dst = dst.add(8);
                kk += 1;
            }
        } else if j < nb {
            let rem = nb - j;
            for kk in 0..kb {
                for col in 0..rem {
                    *dst.add(col) = *b.add((j + col) * ldb + kk);
                }
                for col in rem..8 {
                    *dst.add(col) = 0.0;
                }
                dst = dst.add(8);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn pack_b_f64_panels_sub(
    b: *const f64,
    n: usize,
    k: usize,
    pc: usize,
    jc: usize,
    kb: usize,
    nb: usize,
    trans_b: bool,
    bp_base: *mut f64,
    p_start: usize,
    p_end: usize,
) {
    if trans_b {
        pack_b_f64_panels_trans(b.add(jc * k + pc), k, kb, nb, bp_base, p_start, p_end);
    } else {
        pack_b_f64_panels(b.add(pc * n + jc), n, kb, nb, bp_base, p_start, p_end);
    }
}

/// Pack `B[0..kb, 0..nb]` (row-major stride `ldb`) into contiguous `NR=8` micro-panels:
/// panel `p` holds `kb * 8` doubles (32B aligned for `_mm256_load_pd`).
#[cfg(target_arch = "x86_64")]
#[allow(dead_code)]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn pack_b_f64(b: *const f64, ldb: usize, kb: usize, nb: usize, dst: *mut f64) {
    let n_panels = (nb + 7) / 8;
    pack_b_f64_panels(b, ldb, kb, nb, dst, 0, n_panels);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[cold]
#[inline(never)]
unsafe fn microkernel_6x8_f64_edge(
    kb: usize,
    mut ap: *const f64,
    mut bp: *const f64,
    c_in: *const f64,
    ldc_in: usize,
    c_out: *mut f64,
    ldc_out: usize,
    mr_rem: usize,
    nr_rem: usize,
) {
    use std::arch::x86_64::*;

    let mut c00 = _mm256_setzero_pd();
    let mut c01 = _mm256_setzero_pd();
    let mut c10 = _mm256_setzero_pd();
    let mut c11 = _mm256_setzero_pd();
    let mut c20 = _mm256_setzero_pd();
    let mut c21 = _mm256_setzero_pd();
    let mut c30 = _mm256_setzero_pd();
    let mut c31 = _mm256_setzero_pd();
    let mut c40 = _mm256_setzero_pd();
    let mut c41 = _mm256_setzero_pd();
    let mut c50 = _mm256_setzero_pd();
    let mut c51 = _mm256_setzero_pd();

    macro_rules! fma_step_6x8 {
        ($a_off:expr, $b_off:expr) => {{
            let b0 = _mm256_load_pd(bp.add($b_off));
            let b1 = _mm256_load_pd(bp.add($b_off + 4));

            let a0 = _mm256_broadcast_sd(&*ap.add($a_off));
            let a1 = _mm256_broadcast_sd(&*ap.add($a_off + 1));
            c00 = _mm256_fmadd_pd(a0, b0, c00);
            c01 = _mm256_fmadd_pd(a0, b1, c01);
            c10 = _mm256_fmadd_pd(a1, b0, c10);
            c11 = _mm256_fmadd_pd(a1, b1, c11);

            let a2 = _mm256_broadcast_sd(&*ap.add($a_off + 2));
            let a3 = _mm256_broadcast_sd(&*ap.add($a_off + 3));
            c20 = _mm256_fmadd_pd(a2, b0, c20);
            c21 = _mm256_fmadd_pd(a2, b1, c21);
            c30 = _mm256_fmadd_pd(a3, b0, c30);
            c31 = _mm256_fmadd_pd(a3, b1, c31);

            let a4 = _mm256_broadcast_sd(&*ap.add($a_off + 4));
            let a5 = _mm256_broadcast_sd(&*ap.add($a_off + 5));
            c40 = _mm256_fmadd_pd(a4, b0, c40);
            c41 = _mm256_fmadd_pd(a4, b1, c41);
            c50 = _mm256_fmadd_pd(a5, b0, c50);
            c51 = _mm256_fmadd_pd(a5, b1, c51);
        }};
    }

    let mut kk = 0;
    while kk + 4 <= kb {
        _mm_prefetch(ap.add(48) as *const i8, _MM_HINT_T0);
        _mm_prefetch(bp.add(64) as *const i8, _MM_HINT_T0);
        fma_step_6x8!(0, 0);
        fma_step_6x8!(6, 8);
        fma_step_6x8!(12, 16);
        fma_step_6x8!(18, 24);
        ap = ap.add(24);
        bp = bp.add(32);
        kk += 4;
    }
    while kk < kb {
        fma_step_6x8!(0, 0);
        ap = ap.add(6);
        bp = bp.add(8);
        kk += 1;
    }

    let mut tmp = [Align64F64([0.0; 8]); 6];
    let tp = tmp.as_mut_ptr() as *mut f64;
    _mm256_store_pd(tp, c00);
    _mm256_store_pd(tp.add(4), c01);
    _mm256_store_pd(tp.add(8), c10);
    _mm256_store_pd(tp.add(12), c11);
    _mm256_store_pd(tp.add(16), c20);
    _mm256_store_pd(tp.add(20), c21);
    _mm256_store_pd(tp.add(24), c30);
    _mm256_store_pd(tp.add(28), c31);
    _mm256_store_pd(tp.add(32), c40);
    _mm256_store_pd(tp.add(36), c41);
    _mm256_store_pd(tp.add(40), c50);
    _mm256_store_pd(tp.add(44), c51);
    for r in 0..mr_rem {
        let out_row = c_out.add(r * ldc_out);
        let trow = tp.add(r * 8);
        if c_in.is_null() {
            for col in 0..nr_rem {
                *out_row.add(col) = *trow.add(col);
            }
        } else {
            let in_row = c_in.add(r * ldc_in);
            for col in 0..nr_rem {
                *out_row.add(col) = *in_row.add(col) + *trow.add(col);
            }
        }
    }
}

/// 6×8 AVX2+FMA `f64` micro-kernel: hand-scheduled `asm!` with all 16 `ymm0..ymm15` registers
/// explicitly pinned (zero spills), `+128B`-biased `disp8` VEX encodings, cross-step pipelined
/// `vmovapd` + alternating `vbroadcastsd`, and folded memory-source `vaddpd` epilogue.
/// Reads initial tile from `(c_in, ldc_in)` (or treats initial tile as zero if `c_in.is_null()`)
/// and writes accumulated tile to `(c_out, ldc_out)`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn microkernel_6x8_f64(
    kb: usize,
    ap: *const f64,
    bp: *const f64,
    c_in: *const f64,
    ldc_in: usize,
    c_out: *mut f64,
    ldc_out: usize,
    mr_rem: usize,
    nr_rem: usize,
) {
    use std::arch::x86_64::*;

    if mr_rem != 6 || nr_rem != 8 {
        microkernel_6x8_f64_edge(kb, ap, bp, c_in, ldc_in, c_out, ldc_out, mr_rem, nr_rem);
        return;
    }

    if !c_in.is_null() {
        _mm_prefetch(c_in as *const i8, _MM_HINT_T0);
        _mm_prefetch(c_in.add(ldc_in) as *const i8, _MM_HINT_T0);
        _mm_prefetch(c_in.add(2 * ldc_in) as *const i8, _MM_HINT_T0);
        _mm_prefetch(c_in.add(3 * ldc_in) as *const i8, _MM_HINT_T0);
        _mm_prefetch(c_in.add(4 * ldc_in) as *const i8, _MM_HINT_T0);
        _mm_prefetch(c_in.add(5 * ldc_in) as *const i8, _MM_HINT_T0);
    }
    if (c_out as *const f64) != c_in {
        _mm_prefetch(c_out as *const i8, _MM_HINT_T0);
        _mm_prefetch(c_out.add(ldc_out) as *const i8, _MM_HINT_T0);
        _mm_prefetch(c_out.add(2 * ldc_out) as *const i8, _MM_HINT_T0);
        _mm_prefetch(c_out.add(3 * ldc_out) as *const i8, _MM_HINT_T0);
        _mm_prefetch(c_out.add(4 * ldc_out) as *const i8, _MM_HINT_T0);
        _mm_prefetch(c_out.add(5 * ldc_out) as *const i8, _MM_HINT_T0);
    }

    let mut ap_b = (ap as *const u8).wrapping_add(128);
    let mut bp_b = (bp as *const u8).wrapping_add(128);
    let mut k_rem = kb;
    let mut cin = c_in as *const u8;
    let ldc_in_b = ldc_in * 8;
    let mut cout = c_out as *mut u8;
    let ldc_out_b = ldc_out * 8;

    core::arch::asm!(
        "vxorpd ymm0, ymm0, ymm0",
        "vxorpd ymm1, ymm1, ymm1",
        "vxorpd ymm2, ymm2, ymm2",
        "vxorpd ymm3, ymm3, ymm3",
        "vxorpd ymm4, ymm4, ymm4",
        "vxorpd ymm5, ymm5, ymm5",
        "vxorpd ymm6, ymm6, ymm6",
        "vxorpd ymm7, ymm7, ymm7",
        "vxorpd ymm8, ymm8, ymm8",
        "vxorpd ymm9, ymm9, ymm9",
        "vxorpd ymm10, ymm10, ymm10",
        "vxorpd ymm11, ymm11, ymm11",

        "cmp {k}, 4",
        "jb 3f",
        ".p2align 4",
        "2:",
        "prefetcht0 [{ap} + 256]",
        "prefetcht0 [{bp} + 384]",

        // Step 0 (ap[-128..-88], bp[-128, -96]) -> pipelines Step 1
        "vmovapd ymm12, ymmword ptr [{bp} - 128]",
        "vmovapd ymm13, ymmword ptr [{bp} - 96]",
        "vbroadcastsd ymm14, qword ptr [{ap} - 128]",
        "vbroadcastsd ymm15, qword ptr [{ap} - 120]",
        "vfmadd231pd ymm0, ymm14, ymm12",
        "vfmadd231pd ymm1, ymm14, ymm13",
        "vbroadcastsd ymm14, qword ptr [{ap} - 112]",
        "vfmadd231pd ymm2, ymm15, ymm12",
        "vfmadd231pd ymm3, ymm15, ymm13",
        "vbroadcastsd ymm15, qword ptr [{ap} - 104]",
        "vfmadd231pd ymm4, ymm14, ymm12",
        "vfmadd231pd ymm5, ymm14, ymm13",
        "vbroadcastsd ymm14, qword ptr [{ap} - 96]",
        "vfmadd231pd ymm6, ymm15, ymm12",
        "vfmadd231pd ymm7, ymm15, ymm13",
        "vbroadcastsd ymm15, qword ptr [{ap} - 88]",
        "vfmadd231pd ymm8, ymm14, ymm12",
        "vfmadd231pd ymm9, ymm14, ymm13",
        "vbroadcastsd ymm14, qword ptr [{ap} - 80]",
        "vfmadd231pd ymm10, ymm15, ymm12",
        "vmovapd ymm12, ymmword ptr [{bp} - 64]",
        "vfmadd231pd ymm11, ymm15, ymm13",
        "vmovapd ymm13, ymmword ptr [{bp} - 32]",
        "vbroadcastsd ymm15, qword ptr [{ap} - 72]",

        // Step 1 (ap[-80..-40], bp[-64, -32]) -> pipelines Step 2
        "vfmadd231pd ymm0, ymm14, ymm12",
        "vfmadd231pd ymm1, ymm14, ymm13",
        "vbroadcastsd ymm14, qword ptr [{ap} - 64]",
        "vfmadd231pd ymm2, ymm15, ymm12",
        "vfmadd231pd ymm3, ymm15, ymm13",
        "vbroadcastsd ymm15, qword ptr [{ap} - 56]",
        "vfmadd231pd ymm4, ymm14, ymm12",
        "vfmadd231pd ymm5, ymm14, ymm13",
        "vbroadcastsd ymm14, qword ptr [{ap} - 48]",
        "vfmadd231pd ymm6, ymm15, ymm12",
        "vfmadd231pd ymm7, ymm15, ymm13",
        "vbroadcastsd ymm15, qword ptr [{ap} - 40]",
        "vfmadd231pd ymm8, ymm14, ymm12",
        "vfmadd231pd ymm9, ymm14, ymm13",
        "vbroadcastsd ymm14, qword ptr [{ap} - 32]",
        "vfmadd231pd ymm10, ymm15, ymm12",
        "vmovapd ymm12, ymmword ptr [{bp}]",
        "vfmadd231pd ymm11, ymm15, ymm13",
        "vmovapd ymm13, ymmword ptr [{bp} + 32]",
        "vbroadcastsd ymm15, qword ptr [{ap} - 24]",

        // Step 2 (ap[-32..+8], bp[0, +32]) -> pipelines Step 3
        "vfmadd231pd ymm0, ymm14, ymm12",
        "vfmadd231pd ymm1, ymm14, ymm13",
        "vbroadcastsd ymm14, qword ptr [{ap} - 16]",
        "vfmadd231pd ymm2, ymm15, ymm12",
        "vfmadd231pd ymm3, ymm15, ymm13",
        "vbroadcastsd ymm15, qword ptr [{ap} - 8]",
        "vfmadd231pd ymm4, ymm14, ymm12",
        "vfmadd231pd ymm5, ymm14, ymm13",
        "vbroadcastsd ymm14, qword ptr [{ap}]",
        "vfmadd231pd ymm6, ymm15, ymm12",
        "vfmadd231pd ymm7, ymm15, ymm13",
        "vbroadcastsd ymm15, qword ptr [{ap} + 8]",
        "vfmadd231pd ymm8, ymm14, ymm12",
        "vfmadd231pd ymm9, ymm14, ymm13",
        "vbroadcastsd ymm14, qword ptr [{ap} + 16]",
        "vfmadd231pd ymm10, ymm15, ymm12",
        "vmovapd ymm12, ymmword ptr [{bp} + 64]",
        "vfmadd231pd ymm11, ymm15, ymm13",
        "vmovapd ymm13, ymmword ptr [{bp} + 96]",
        "vbroadcastsd ymm15, qword ptr [{ap} + 24]",

        // Step 3 (ap[+16..+56], bp[+64, +96])
        "vfmadd231pd ymm0, ymm14, ymm12",
        "vfmadd231pd ymm1, ymm14, ymm13",
        "vbroadcastsd ymm14, qword ptr [{ap} + 32]",
        "vfmadd231pd ymm2, ymm15, ymm12",
        "vfmadd231pd ymm3, ymm15, ymm13",
        "vbroadcastsd ymm15, qword ptr [{ap} + 40]",
        "vfmadd231pd ymm4, ymm14, ymm12",
        "vfmadd231pd ymm5, ymm14, ymm13",
        "vbroadcastsd ymm14, qword ptr [{ap} + 48]",
        "vfmadd231pd ymm6, ymm15, ymm12",
        "vfmadd231pd ymm7, ymm15, ymm13",
        "vbroadcastsd ymm15, qword ptr [{ap} + 56]",
        "vfmadd231pd ymm8, ymm14, ymm12",
        "vfmadd231pd ymm9, ymm14, ymm13",
        "vfmadd231pd ymm10, ymm15, ymm12",
        "vfmadd231pd ymm11, ymm15, ymm13",

        "add {ap}, 192",
        "add {bp}, 256",
        "sub {k}, 4",
        "cmp {k}, 4",
        "jae 2b",

        "3:",
        "test {k}, {k}",
        "jz 5f",
        "4:",
        "vmovapd ymm12, ymmword ptr [{bp} - 128]",
        "vmovapd ymm13, ymmword ptr [{bp} - 96]",
        "vbroadcastsd ymm14, qword ptr [{ap} - 128]",
        "vbroadcastsd ymm15, qword ptr [{ap} - 120]",
        "vfmadd231pd ymm0, ymm14, ymm12",
        "vfmadd231pd ymm1, ymm14, ymm13",
        "vbroadcastsd ymm14, qword ptr [{ap} - 112]",
        "vfmadd231pd ymm2, ymm15, ymm12",
        "vfmadd231pd ymm3, ymm15, ymm13",
        "vbroadcastsd ymm15, qword ptr [{ap} - 104]",
        "vfmadd231pd ymm4, ymm14, ymm12",
        "vfmadd231pd ymm5, ymm14, ymm13",
        "vbroadcastsd ymm14, qword ptr [{ap} - 96]",
        "vfmadd231pd ymm6, ymm15, ymm12",
        "vfmadd231pd ymm7, ymm15, ymm13",
        "vbroadcastsd ymm15, qword ptr [{ap} - 88]",
        "vfmadd231pd ymm8, ymm14, ymm12",
        "vfmadd231pd ymm9, ymm14, ymm13",
        "vfmadd231pd ymm10, ymm15, ymm12",
        "vfmadd231pd ymm11, ymm15, ymm13",
        "add {ap}, 48",
        "add {bp}, 64",
        "dec {k}",
        "jnz 4b",

        "5:",
        "test {cin}, {cin}",
        "jz 6f",
        "vaddpd ymm0, ymm0, ymmword ptr [{cin}]",
        "vaddpd ymm1, ymm1, ymmword ptr [{cin} + 32]",
        "vaddpd ymm2, ymm2, ymmword ptr [{cin} + {ldci}]",
        "vaddpd ymm3, ymm3, ymmword ptr [{cin} + {ldci} + 32]",
        "vaddpd ymm4, ymm4, ymmword ptr [{cin} + 2*{ldci}]",
        "vaddpd ymm5, ymm5, ymmword ptr [{cin} + 2*{ldci} + 32]",
        "lea {cin}, [{cin} + 2*{ldci}]",
        "add {cin}, {ldci}",
        "vaddpd ymm6, ymm6, ymmword ptr [{cin}]",
        "vaddpd ymm7, ymm7, ymmword ptr [{cin} + 32]",
        "vaddpd ymm8, ymm8, ymmword ptr [{cin} + {ldci}]",
        "vaddpd ymm9, ymm9, ymmword ptr [{cin} + {ldci} + 32]",
        "vaddpd ymm10, ymm10, ymmword ptr [{cin} + 2*{ldci}]",
        "vaddpd ymm11, ymm11, ymmword ptr [{cin} + 2*{ldci} + 32]",

        "6:",
        "vmovupd ymmword ptr [{cout}], ymm0",
        "vmovupd ymmword ptr [{cout} + 32], ymm1",
        "vmovupd ymmword ptr [{cout} + {ldco}], ymm2",
        "vmovupd ymmword ptr [{cout} + {ldco} + 32], ymm3",
        "vmovupd ymmword ptr [{cout} + 2*{ldco}], ymm4",
        "vmovupd ymmword ptr [{cout} + 2*{ldco} + 32], ymm5",
        "lea {cout}, [{cout} + 2*{ldco}]",
        "add {cout}, {ldco}",
        "vmovupd ymmword ptr [{cout}], ymm6",
        "vmovupd ymmword ptr [{cout} + 32], ymm7",
        "vmovupd ymmword ptr [{cout} + {ldco}], ymm8",
        "vmovupd ymmword ptr [{cout} + {ldco} + 32], ymm9",
        "vmovupd ymmword ptr [{cout} + 2*{ldco}], ymm10",
        "vmovupd ymmword ptr [{cout} + 2*{ldco} + 32], ymm11",

        ap = inout(reg) ap_b,
        bp = inout(reg) bp_b,
        k = inout(reg) k_rem,
        cin = inout(reg) cin,
        ldci = in(reg) ldc_in_b,
        cout = inout(reg) cout,
        ldco = in(reg) ldc_out_b,
        out("ymm0") _,
        out("ymm1") _,
        out("ymm2") _,
        out("ymm3") _,
        out("ymm4") _,
        out("ymm5") _,
        out("ymm6") _,
        out("ymm7") _,
        out("ymm8") _,
        out("ymm9") _,
        out("ymm10") _,
        out("ymm11") _,
        out("ymm12") _,
        out("ymm13") _,
        out("ymm14") _,
        out("ymm15") _,
        options(nostack),
    );
    let _ = (ap_b, bp_b, k_rem, cin, cout);
}

#[cfg(target_arch = "x86_64")]
use std::cell::RefCell;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

unsafe extern "C" {
    fn getenv(name: *const u8) -> *const u8;
    #[cfg(target_os = "macos")]
    fn sysctlbyname(
        name: *const i8,
        oldp: *mut std::ffi::c_void,
        oldlenp: *mut usize,
        newp: *mut std::ffi::c_void,
        newlen: usize,
    ) -> i32;
}

/// Zero-allocation (~12 ns) query of `VARIANT_THREADS` -> `(threads, is_explicit)`.
#[inline]
fn variant_threads_config() -> (usize, bool) {
    static HW_THREADS: OnceLock<usize> = OnceLock::new();
    let ptr = unsafe { getenv(b"VARIANT_THREADS\0".as_ptr()) };
    if !ptr.is_null() {
        let mut n = 0usize;
        let mut any = false;
        let mut p = ptr;
        unsafe {
            while *p == b' ' || *p == b'\t' {
                p = p.add(1);
            }
            while (*p).is_ascii_digit() {
                any = true;
                n = n.saturating_mul(10).saturating_add((*p - b'0') as usize);
                p = p.add(1);
            }
        }
        if any {
            return (n.clamp(1, 64), true);
        }
    }
    let hw = *HW_THREADS.get_or_init(|| {
        // On Apple Silicon (heterogeneous P+E cores), default to Performance cores so equal-split
        // parallel loops aren't stalled by slower Efficiency cores (override with VARIANT_THREADS).
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            let mut pcores: i32 = 0;
            let mut size = std::mem::size_of::<i32>();
            let rc = unsafe {
                sysctlbyname(
                    b"hw.perflevel0.physicalcpu\0".as_ptr() as *const i8,
                    &mut pcores as *mut i32 as *mut std::ffi::c_void,
                    &mut size,
                    std::ptr::null_mut(),
                    0,
                )
            };
            if rc == 0 && pcores > 0 {
                return (pcores as usize).clamp(1, 64);
            }
        }
        std::thread::available_parallelism()
            .map(|n| n.get().clamp(1, 64))
            .unwrap_or(1)
    });
    (hw, false)
}

#[cfg(target_arch = "x86_64")]
#[repr(align(64))]
struct CachePadded<T>(T);

/// Cache-line-padded sense-reversing atomic spin-barrier (~60 ns, zero false sharing).
#[cfg(target_arch = "x86_64")]
struct SpinBarrier {
    count: CachePadded<AtomicUsize>,
    sense: CachePadded<AtomicUsize>,
    n: usize,
}

#[cfg(target_arch = "x86_64")]
impl SpinBarrier {
    fn new(n: usize) -> Self {
        Self {
            count: CachePadded(AtomicUsize::new(0)),
            sense: CachePadded(AtomicUsize::new(0)),
            n,
        }
    }

    #[inline]
    fn wait(&self, local_sense: &mut usize) {
        let target = *local_sense ^ 1;
        *local_sense = target;
        if self.count.0.fetch_add(1, Ordering::AcqRel) + 1 == self.n {
            self.count.0.store(0, Ordering::Relaxed);
            self.sense.0.store(target, Ordering::Release);
        } else {
            let mut spins = 0u32;
            while self.sense.0.load(Ordering::Acquire) != target {
                spins += 1;
                if spins < 20_000 {
                    std::hint::spin_loop();
                } else {
                    std::thread::yield_now();
                    spins = 0;
                }
            }
        }
    }
}

/// Per-worker cacheline-aligned control slot: eliminates shared atomic contention and wakes only `1..n`.
#[cfg_attr(target_arch = "aarch64", repr(align(128)))]
#[cfg_attr(not(target_arch = "aarch64"), repr(align(64)))]
struct WorkerSlot {
    epoch: AtomicUsize,
    done: AtomicUsize,
    sleeping: AtomicUsize,
    mu: Mutex<()>,
    cv: Condvar,
}

impl WorkerSlot {
    fn new() -> Self {
        Self {
            epoch: AtomicUsize::new(0),
            done: AtomicUsize::new(0),
            sleeping: AtomicUsize::new(0),
            mu: Mutex::new(()),
            cv: Condvar::new(),
        }
    }
}

/// Zero-dependency persistent worker thread pool for multi-threaded BLAS & quantized inference.
/// Lazily initialized on the first parallel call (`VARIANT_THREADS=1` spawns zero threads).
struct PoolInner {
    run_lock: Mutex<()>,
    epoch: AtomicUsize,
    func: AtomicUsize,
    ctx: AtomicUsize,
    active_threads: AtomicUsize,
    spawned: AtomicUsize,
    slots: Vec<WorkerSlot>,
}

struct ParallelPool {
    max_threads: usize,
    inner: Arc<PoolInner>,
}

impl ParallelPool {
    fn global() -> &'static ParallelPool {
        static POOL: OnceLock<ParallelPool> = OnceLock::new();
        POOL.get_or_init(|| {
            let max_threads = std::thread::available_parallelism()
                .map(|n| n.get().clamp(1, 64))
                .unwrap_or(1);
            let mut slots = Vec::with_capacity(max_threads);
            for _ in 0..max_threads {
                slots.push(WorkerSlot::new());
            }
            let inner = Arc::new(PoolInner {
                run_lock: Mutex::new(()),
                epoch: AtomicUsize::new(0),
                func: AtomicUsize::new(0),
                ctx: AtomicUsize::new(0),
                active_threads: AtomicUsize::new(1),
                spawned: AtomicUsize::new(1),
                slots,
            });
            ParallelPool { max_threads, inner }
        })
    }

    fn ensure_workers(&self, target: usize, cur_epoch: usize) {
        let already = self.inner.spawned.load(Ordering::Relaxed);
        if target <= already {
            return;
        }
        for tid in already..target {
            self.inner.slots[tid].epoch.store(cur_epoch, Ordering::Relaxed);
            self.inner.slots[tid].done.store(cur_epoch, Ordering::Relaxed);
            let st = Arc::clone(&self.inner);
            let _ = std::thread::Builder::new()
                .name(format!("variant-blas-{tid}"))
                .spawn(move || {
                    let mut my_gen = cur_epoch;
                    let slot = &st.slots[tid];
                    loop {
                        let mut g = slot.epoch.load(Ordering::Acquire);
                        if g == my_gen {
                            #[cfg(target_arch = "aarch64")]
                            let max_spins = 250_000;
                            #[cfg(not(target_arch = "aarch64"))]
                            let max_spins = 1_000_000;
                            for _ in 0..max_spins {
                                std::hint::spin_loop();
                                g = slot.epoch.load(Ordering::Acquire);
                                if g != my_gen {
                                    break;
                                }
                            }
                        }
                        if g == my_gen {
                            let mut lock = slot.mu.lock().unwrap();
                            slot.sleeping.store(1, Ordering::SeqCst);
                            loop {
                                g = slot.epoch.load(Ordering::SeqCst);
                                if g != my_gen {
                                    break;
                                }
                                lock = slot.cv.wait(lock).unwrap();
                            }
                            slot.sleeping.store(0, Ordering::Relaxed);
                        }
                        my_gen = g;
                        let n = st.active_threads.load(Ordering::Relaxed);
                        let f_ptr = st.func.load(Ordering::Relaxed);
                        let ctx = st.ctx.load(Ordering::Relaxed);
                        let f: fn(usize, usize, usize) =
                            unsafe { std::mem::transmute(f_ptr) };
                        f(ctx, tid, n);
                        slot.done.store(g, Ordering::Release);
                    }
                });
        }
        self.inner.spawned.store(target, Ordering::Relaxed);
    }

    fn run<F: Fn(usize, usize) + Sync>(&self, requested_threads: usize, f: F) {
        let _guard = self.inner.run_lock.lock().unwrap();
        let n = requested_threads.min(self.max_threads).max(1);
        if n == 1 || self.max_threads <= 1 {
            f(0, 1);
            return;
        }
        let cur_epoch = self.inner.epoch.load(Ordering::Relaxed);
        self.ensure_workers(n, cur_epoch);

        fn trampoline<F: Fn(usize, usize) + Sync>(ctx: usize, tid: usize, n: usize) {
            let func = unsafe { &*(ctx as *const F) };
            func(tid, n);
        }
        let f_addr = trampoline::<F> as usize;
        let ctx_addr = (&f as *const F) as usize;
        self.inner.func.store(f_addr, Ordering::Relaxed);
        self.inner.ctx.store(ctx_addr, Ordering::Relaxed);
        self.inner.active_threads.store(n, Ordering::Relaxed);
        let next_gen = cur_epoch + 1;
        self.inner.epoch.store(next_gen, Ordering::Relaxed);

        // Wake ONLY workers 1..n (workers n..max_threads stay asleep with zero overhead)
        for tid in 1..n {
            let slot = &self.inner.slots[tid];
            slot.epoch.store(next_gen, Ordering::SeqCst);
            if slot.sleeping.load(Ordering::SeqCst) != 0 {
                let _lk = slot.mu.lock().unwrap();
                slot.cv.notify_one();
            }
        }

        f(0, n);

        for tid in 1..n {
            let slot = &self.inner.slots[tid];
            let mut spins = 0u32;
            while slot.done.load(Ordering::Acquire) != next_gen {
                spins += 1;
                if spins < 20_000 {
                    std::hint::spin_loop();
                } else {
                    std::thread::yield_now();
                    spins = 0;
                }
            }
        }
    }
}

pub(crate) fn active_thread_count() -> usize {
    let (n, _) = variant_threads_config();
    n.max(1)
}

pub(crate) fn run_parallel_pool<F: Fn(usize, usize) + Sync>(requested_threads: usize, f: F) {
    ParallelPool::global().run(requested_threads, f);
}

/// Lazy `mmap`-backed 64B/2MiB-aligned scratch buffer (opts into `MADV_HUGEPAGE` >= 2 MiB
/// and avoids Rust `Vec::resize`'s eager single-thread `memset` on cold allocation).
#[cfg(target_arch = "x86_64")]
struct MmapScratch {
    ptr: *mut u8,
    cap_bytes: usize,
}

#[cfg(target_arch = "x86_64")]
impl MmapScratch {
    const fn new() -> Self {
        Self {
            ptr: std::ptr::null_mut(),
            cap_bytes: 0,
        }
    }

    #[inline]
    fn ensure_bytes(&mut self, needed: usize) -> *mut u8 {
        if needed > self.cap_bytes {
            if !self.ptr.is_null() {
                crate::sys::free_rw(self.ptr, self.cap_bytes);
            }
            let alloc_len = ((needed.max(4096) + 4095) / 4096) * 4096;
            let p = crate::sys::alloc_rw(alloc_len);
            assert!(!p.is_null(), "MmapScratch alloc_rw failed");
            self.ptr = p;
            self.cap_bytes = alloc_len;
        }
        self.ptr
    }
}

#[cfg(target_arch = "x86_64")]
impl Drop for MmapScratch {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            crate::sys::free_rw(self.ptr, self.cap_bytes);
            self.ptr = std::ptr::null_mut();
            self.cap_bytes = 0;
        }
    }
}

#[cfg(target_arch = "x86_64")]
thread_local! {
    static SCRATCH_F64_A_GLOBAL: RefCell<MmapScratch> = const { RefCell::new(MmapScratch::new()) };
    static SCRATCH_F64_A: RefCell<MmapScratch> = const { RefCell::new(MmapScratch::new()) };
    static SCRATCH_F64_B: RefCell<MmapScratch> = const { RefCell::new(MmapScratch::new()) };
    static SCRATCH_F64_C: RefCell<MmapScratch> = const { RefCell::new(MmapScratch::new()) };
    static SCRATCH_F32_A_GLOBAL: RefCell<MmapScratch> = const { RefCell::new(MmapScratch::new()) };
    static SCRATCH_F32_A: RefCell<MmapScratch> = const { RefCell::new(MmapScratch::new()) };
    static SCRATCH_F32_B: RefCell<MmapScratch> = const { RefCell::new(MmapScratch::new()) };
    static SCRATCH_F32_C: RefCell<MmapScratch> = const { RefCell::new(MmapScratch::new()) };
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn hsum256_pd(v: std::arch::x86_64::__m256d) -> f64 {
    use std::arch::x86_64::*;
    let hi = _mm256_extractf128_pd(v, 1);
    let lo = _mm256_castpd256_pd128(v);
    let s = _mm_add_pd(lo, hi);
    let shuf = _mm_unpackhi_pd(s, s);
    _mm_cvtsd_f64(_mm_add_sd(s, shuf))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn hsum256_ps(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let s = _mm_add_ps(lo, hi);
    let s2 = _mm_add_ps(s, _mm_movehl_ps(s, s));
    let s3 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
    _mm_cvtss_f32(s3)
}

/// Fast 4-row-unrolled AVX2+FMA `y = A * x` / `y += A * x` (`n == 1` GEMM fast path).
/// Shares every `x` vector load across 4 rows of `A` (4x lower L1 traffic, 8 independent FMA chains).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn gemv_f64_avx2_slice(
    a: *const f64,
    x: *const f64,
    y: *mut f64,
    m: usize,
    k: usize,
    zero_c: bool,
) {
    use std::arch::x86_64::*;

    let mut i = 0;
    while i + 4 <= m {
        let r0 = a.add(i * k);
        let r1 = a.add((i + 1) * k);
        let r2 = a.add((i + 2) * k);
        let r3 = a.add((i + 3) * k);

        let mut s0a = _mm256_setzero_pd();
        let mut s0b = _mm256_setzero_pd();
        let mut s1a = _mm256_setzero_pd();
        let mut s1b = _mm256_setzero_pd();
        let mut s2a = _mm256_setzero_pd();
        let mut s2b = _mm256_setzero_pd();
        let mut s3a = _mm256_setzero_pd();
        let mut s3b = _mm256_setzero_pd();

        let mut kk = 0;
        while kk + 8 <= k {
            _mm_prefetch(r0.add(kk + 32) as *const i8, _MM_HINT_T0);
            _mm_prefetch(r1.add(kk + 32) as *const i8, _MM_HINT_T0);
            _mm_prefetch(r2.add(kk + 32) as *const i8, _MM_HINT_T0);
            _mm_prefetch(r3.add(kk + 32) as *const i8, _MM_HINT_T0);
            let x0 = _mm256_loadu_pd(x.add(kk));
            let x1 = _mm256_loadu_pd(x.add(kk + 4));
            s0a = _mm256_fmadd_pd(_mm256_loadu_pd(r0.add(kk)), x0, s0a);
            s0b = _mm256_fmadd_pd(_mm256_loadu_pd(r0.add(kk + 4)), x1, s0b);
            s1a = _mm256_fmadd_pd(_mm256_loadu_pd(r1.add(kk)), x0, s1a);
            s1b = _mm256_fmadd_pd(_mm256_loadu_pd(r1.add(kk + 4)), x1, s1b);
            s2a = _mm256_fmadd_pd(_mm256_loadu_pd(r2.add(kk)), x0, s2a);
            s2b = _mm256_fmadd_pd(_mm256_loadu_pd(r2.add(kk + 4)), x1, s2b);
            s3a = _mm256_fmadd_pd(_mm256_loadu_pd(r3.add(kk)), x0, s3a);
            s3b = _mm256_fmadd_pd(_mm256_loadu_pd(r3.add(kk + 4)), x1, s3b);
            kk += 8;
        }
        s0a = _mm256_add_pd(s0a, s0b);
        s1a = _mm256_add_pd(s1a, s1b);
        s2a = _mm256_add_pd(s2a, s2b);
        s3a = _mm256_add_pd(s3a, s3b);
        while kk + 4 <= k {
            let x0 = _mm256_loadu_pd(x.add(kk));
            s0a = _mm256_fmadd_pd(_mm256_loadu_pd(r0.add(kk)), x0, s0a);
            s1a = _mm256_fmadd_pd(_mm256_loadu_pd(r1.add(kk)), x0, s1a);
            s2a = _mm256_fmadd_pd(_mm256_loadu_pd(r2.add(kk)), x0, s2a);
            s3a = _mm256_fmadd_pd(_mm256_loadu_pd(r3.add(kk)), x0, s3a);
            kk += 4;
        }
        let mut t0 = hsum256_pd(s0a);
        let mut t1 = hsum256_pd(s1a);
        let mut t2 = hsum256_pd(s2a);
        let mut t3 = hsum256_pd(s3a);
        while kk < k {
            let xv = *x.add(kk);
            t0 += *r0.add(kk) * xv;
            t1 += *r1.add(kk) * xv;
            t2 += *r2.add(kk) * xv;
            t3 += *r3.add(kk) * xv;
            kk += 1;
        }
        if zero_c {
            *y.add(i) = t0;
            *y.add(i + 1) = t1;
            *y.add(i + 2) = t2;
            *y.add(i + 3) = t3;
        } else {
            *y.add(i) += t0;
            *y.add(i + 1) += t1;
            *y.add(i + 2) += t2;
            *y.add(i + 3) += t3;
        }
        i += 4;
    }
    while i < m {
        let r0 = a.add(i * k);
        let mut s0 = _mm256_setzero_pd();
        let mut kk = 0;
        while kk + 4 <= k {
            s0 = _mm256_fmadd_pd(_mm256_loadu_pd(r0.add(kk)), _mm256_loadu_pd(x.add(kk)), s0);
            kk += 4;
        }
        let mut t0 = hsum256_pd(s0);
        while kk < k {
            t0 += *r0.add(kk) * *x.add(kk);
            kk += 1;
        }
        if zero_c {
            *y.add(i) = t0;
        } else {
            *y.add(i) += t0;
        }
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn gemv_f64_avx2(
    a: *const f64,
    x: *const f64,
    y: *mut f64,
    m: usize,
    k: usize,
    zero_c: bool,
) {
    let (hw_threads, explicit) = variant_threads_config();
    let ops = m.saturating_mul(k);
    // Use all cores when L3-resident (<= 12 MiB, e.g. 1024x1024 = 8 MiB -> 16 L3 slices in parallel!);
    // cap at 8 when DRAM-bandwidth bound (> 12 MiB) unless VARIANT_THREADS is explicitly set.
    let threads = if explicit || ops * 8 <= 12 * 1024 * 1024 {
        hw_threads
    } else {
        hw_threads.min(8)
    };
    if threads > 1 && m >= 64 && ops >= 262_144 {
        // Cache-line-aligned (16 rows = 128B of `y`) lock-free dynamic work-stealing (immune to vCPU preemption!)
        const CHUNK_M: usize = 16;
        let groups = m.div_ceil(CHUNK_M);
        let nt = threads.min(groups).max(1);
        let next_chunk = CachePadded(AtomicUsize::new(0));
        let a_addr = a as usize;
        let x_addr = x as usize;
        let y_addr = y as usize;
        ParallelPool::global().run(nt, |_tid, _n| {
            loop {
                let c = next_chunk.0.fetch_add(1, Ordering::Relaxed);
                if c >= groups {
                    break;
                }
                let r0 = c * CHUNK_M;
                let r1 = (r0 + CHUNK_M).min(m);
                unsafe {
                    gemv_f64_avx2_slice(
                        (a_addr as *const f64).add(r0 * k),
                        x_addr as *const f64,
                        (y_addr as *mut f64).add(r0),
                        r1 - r0,
                        k,
                        zero_c,
                    );
                }
            }
        });
    } else {
        gemv_f64_avx2_slice(a, x, y, m, k, zero_c);
    }
}

/// Fast 4-row-unrolled AVX2+FMA `f32` `y = A * x` / `y += A * x` (`n == 1` GEMM fast path).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn gemv_f32_avx2_slice(
    a: *const f32,
    x: *const f32,
    y: *mut f32,
    m: usize,
    k: usize,
    zero_c: bool,
) {
    use std::arch::x86_64::*;

    let mut i = 0;
    while i + 4 <= m {
        let r0 = a.add(i * k);
        let r1 = a.add((i + 1) * k);
        let r2 = a.add((i + 2) * k);
        let r3 = a.add((i + 3) * k);

        let mut s0a = _mm256_setzero_ps();
        let mut s0b = _mm256_setzero_ps();
        let mut s1a = _mm256_setzero_ps();
        let mut s1b = _mm256_setzero_ps();
        let mut s2a = _mm256_setzero_ps();
        let mut s2b = _mm256_setzero_ps();
        let mut s3a = _mm256_setzero_ps();
        let mut s3b = _mm256_setzero_ps();

        let mut kk = 0;
        while kk + 16 <= k {
            let x0 = _mm256_loadu_ps(x.add(kk));
            let x1 = _mm256_loadu_ps(x.add(kk + 8));
            s0a = _mm256_fmadd_ps(_mm256_loadu_ps(r0.add(kk)), x0, s0a);
            s0b = _mm256_fmadd_ps(_mm256_loadu_ps(r0.add(kk + 8)), x1, s0b);
            s1a = _mm256_fmadd_ps(_mm256_loadu_ps(r1.add(kk)), x0, s1a);
            s1b = _mm256_fmadd_ps(_mm256_loadu_ps(r1.add(kk + 8)), x1, s1b);
            s2a = _mm256_fmadd_ps(_mm256_loadu_ps(r2.add(kk)), x0, s2a);
            s2b = _mm256_fmadd_ps(_mm256_loadu_ps(r2.add(kk + 8)), x1, s2b);
            s3a = _mm256_fmadd_ps(_mm256_loadu_ps(r3.add(kk)), x0, s3a);
            s3b = _mm256_fmadd_ps(_mm256_loadu_ps(r3.add(kk + 8)), x1, s3b);
            kk += 16;
        }
        s0a = _mm256_add_ps(s0a, s0b);
        s1a = _mm256_add_ps(s1a, s1b);
        s2a = _mm256_add_ps(s2a, s2b);
        s3a = _mm256_add_ps(s3a, s3b);
        while kk + 8 <= k {
            let x0 = _mm256_loadu_ps(x.add(kk));
            s0a = _mm256_fmadd_ps(_mm256_loadu_ps(r0.add(kk)), x0, s0a);
            s1a = _mm256_fmadd_ps(_mm256_loadu_ps(r1.add(kk)), x0, s1a);
            s2a = _mm256_fmadd_ps(_mm256_loadu_ps(r2.add(kk)), x0, s2a);
            s3a = _mm256_fmadd_ps(_mm256_loadu_ps(r3.add(kk)), x0, s3a);
            kk += 8;
        }
        let mut t0 = hsum256_ps(s0a);
        let mut t1 = hsum256_ps(s1a);
        let mut t2 = hsum256_ps(s2a);
        let mut t3 = hsum256_ps(s3a);
        while kk < k {
            let xv = *x.add(kk);
            t0 += *r0.add(kk) * xv;
            t1 += *r1.add(kk) * xv;
            t2 += *r2.add(kk) * xv;
            t3 += *r3.add(kk) * xv;
            kk += 1;
        }
        if zero_c {
            *y.add(i) = t0;
            *y.add(i + 1) = t1;
            *y.add(i + 2) = t2;
            *y.add(i + 3) = t3;
        } else {
            *y.add(i) += t0;
            *y.add(i + 1) += t1;
            *y.add(i + 2) += t2;
            *y.add(i + 3) += t3;
        }
        i += 4;
    }
    while i < m {
        let r0 = a.add(i * k);
        let mut s0 = _mm256_setzero_ps();
        let mut kk = 0;
        while kk + 8 <= k {
            s0 = _mm256_fmadd_ps(_mm256_loadu_ps(r0.add(kk)), _mm256_loadu_ps(x.add(kk)), s0);
            kk += 8;
        }
        let mut t0 = hsum256_ps(s0);
        while kk < k {
            t0 += *r0.add(kk) * *x.add(kk);
            kk += 1;
        }
        if zero_c {
            *y.add(i) = t0;
        } else {
            *y.add(i) += t0;
        }
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn gemv_f32_avx2(
    a: *const f32,
    x: *const f32,
    y: *mut f32,
    m: usize,
    k: usize,
    zero_c: bool,
) {
    let (hw_threads, explicit) = variant_threads_config();
    let ops = m.saturating_mul(k);
    let threads = if explicit || ops * 4 <= 12 * 1024 * 1024 {
        hw_threads
    } else {
        hw_threads.min(8)
    };
    if threads > 1 && m >= 64 && ops >= 262_144 {
        const CHUNK_M: usize = 16;
        let groups = m.div_ceil(CHUNK_M);
        let nt = threads.min(groups).max(1);
        let next_chunk = CachePadded(AtomicUsize::new(0));
        let a_addr = a as usize;
        let x_addr = x as usize;
        let y_addr = y as usize;
        ParallelPool::global().run(nt, |_tid, _n| {
            loop {
                let c = next_chunk.0.fetch_add(1, Ordering::Relaxed);
                if c >= groups {
                    break;
                }
                let r0 = c * CHUNK_M;
                let r1 = (r0 + CHUNK_M).min(m);
                unsafe {
                    gemv_f32_avx2_slice(
                        (a_addr as *const f32).add(r0 * k),
                        x_addr as *const f32,
                        (y_addr as *mut f32).add(r0),
                        r1 - r0,
                        k,
                        zero_c,
                    );
                }
            }
        });
    } else {
        gemv_f32_avx2_slice(a, x, y, m, k, zero_c);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn gemm_f64_avx2(
    a: *const f64,
    b: *const f64,
    c: *mut f64,
    m: usize,
    n: usize,
    k: usize,
    zero_c: bool,
    trans_a: bool,
    trans_b: bool,
) {
    if m == 0 || n == 0 || k == 0 {
        return;
    }
    if n == 1 && !trans_a {
        gemv_f64_avx2(a, b, c, m, k, zero_c);
        return;
    }
    const MR: usize = 6;
    const NR: usize = 8;
    const MC: usize = 72; // 72 * 256 * 8 = 144 KiB + 76 KiB c_buf + 16 KiB B < 256 KiB L2
    const KC: usize = 256; // 256 * 8 * 8 = 16 KiB (L1d)
    const NC: usize = 128;
    const MAX_GLOBAL_A_BYTES: usize = 64 * 1024 * 1024; // 64 MiB shared THP A-prepack cap

    let (threads, _) = variant_threads_config();
    let total_ops = (m as u128) * (n as u128) * (k as u128);
    let nt = if threads > 1 && m >= 24 && total_ops >= 4_194_304 {
        threads.min((m + 11) / 12).max(1)
    } else {
        1
    };

    let k_steps = k.div_ceil(KC);
    let m_panels = m.div_ceil(MR);
    let a_global_bytes = m_panels * MR * k * 8;

    if nt > 1 {
        // 4-Level Cache-Blocked Parallel BLIS Engine (Regs -> 32 KiB L1d -> 256 KiB L2 -> 16 MiB L3):
        //   - K <= 512: single L1/L2 slab (`kc_l1 = k`, `sub_steps = 1`, direct single-write C -> 307+ GF/s!)
        //   - K > 512: `K_SUPER = 1024` (L2 super-slab) subdivided into `KC_L1 = 256` (16 KiB L1d B-panels):
        //       * L1d (32 KiB): 16 KiB `B[sub_k, jr]` reused 3-4x across `ir` + 1.5 KiB stack `c_col`!
        //       * L2 (256 KiB): 144-192 KiB `A[tm, 0..K_SUPER]` stays 100% L2-resident across ALL `jr` cols!
        //       * L3 (16 MiB): `B_super` (<= 8 MiB) stays 100% L3-resident across all 16 cores!
        //       * THP shared `A`: when `outer_steps > 1` (e.g. 2048x2048), `A` is packed ONCE per `K_SUPER`!
        let k_super = if k > 1024 { 512 } else { k };
        let kc_l1 = if k <= 512 { k } else { 256 };
        let super_steps = k.div_ceil(k_super);
        let nc_cap = if n > 1024 { 512 } else { 1024 }; // 2 MiB B_super for >1024 keeps B+16*(A+C) = 6.5 MiB << 16 MiB L3!
        let raw_nc_outer = (1_048_576 / k_super.max(1)).clamp(64, nc_cap);
        let nc_outer = ((raw_nc_outer / NR) * NR).max(NR);
        let outer_steps = n.div_ceil(nc_outer);
        let total_slabs = super_steps * outer_steps;
        let n_panels_cap = n.min(nc_outer).div_ceil(NR);
        let b_slab_bytes = ((k_super * n_panels_cap * NR * 8 + 63) / 64) * 64;

        // 512: 2*MR=12; 1024: 3*MR=18 (144 KiB L2); >1024: 6*MR=36 (144 KiB L2, 6x L1d B reuse, 1x shared A pack!)
        let panels_per_tile = if k <= 512 {
            2
        } else if k <= 1024 {
            3
        } else {
            6
        };
        let tile_m = panels_per_tile * MR;
        let m_tiles = m.div_ceil(tile_m);
        let a_super_bytes = m_panels * MR * k_super * 8;
        let share_a = outer_steps > 1 && a_super_bytes <= MAX_GLOBAL_A_BYTES;

        let mut tile_counters: Vec<CachePadded<AtomicUsize>> = Vec::with_capacity(total_slabs);
        for _ in 0..total_slabs {
            tile_counters.push(CachePadded(AtomicUsize::new(0)));
        }

        SCRATCH_F64_A_GLOBAL.with(|ag_cell| {
            SCRATCH_F64_B.with(|b_cell| {
                let mut ag_pack = ag_cell.borrow_mut();
                let mut b_pack = b_cell.borrow_mut();
                let ap_global_addr = if share_a {
                    ag_pack.ensure_bytes(((a_super_bytes + 63) / 64) * 64) as usize
                } else {
                    0
                };
                let bp_slab_addr = b_pack.ensure_bytes(b_slab_bytes) as usize;
                let a_addr = a as usize;
                let b_addr = b as usize;
                let c_addr = c as usize;
                let barrier = SpinBarrier::new(nt);

                ParallelPool::global().run(nt, |tid, nthreads| {
                    let mut sense = 0usize;
                    let my_a_bytes = if share_a {
                        0
                    } else {
                        ((tile_m * k_super * 8 + 63) / 64) * 64
                    };
                    SCRATCH_F64_A.with(|a_cell| {
                        let mut a_pack = a_cell.borrow_mut();
                        let ap_local = if share_a {
                            std::ptr::null_mut()
                        } else {
                            a_pack.ensure_bytes(my_a_bytes) as *mut f64
                        };
                        let ap_global = ap_global_addr as *mut f64;
                        let bp_slab = bp_slab_addr as *mut f64;
                        let a_ptr = a_addr as *const f64;
                        let b_ptr = b_addr as *const f64;
                        let c_ptr = c_addr as *mut f64;
                        // 2.25 KiB 64B-aligned L1d column accumulator on stack (zero mmap/faults, zero 4 KiB aliasing!)
                        let mut c_col = [Align64F64([0.0; 8]); 36];
                        let cb_col = c_col.as_mut_ptr() as *mut f64;

                        for (slab_idx, tc) in tile_counters.iter().enumerate() {
                            let ks_super = slab_idx / outer_steps;
                            let outer_idx = slab_idx % outer_steps;
                            let pc_super = ks_super * k_super;
                            let kb_super = (k - pc_super).min(k_super);
                            let sub_steps = kb_super.div_ceil(kc_l1);
                            let jc_outer = outer_idx * nc_outer;
                            let nb_outer = (n - jc_outer).min(nc_outer);
                            let n_panels_outer = nb_outer.div_ceil(NR);

                            // Pre-pack A[:, pc_super..pc_super+kb_super] ONCE on outer_idx == 0 (before B so B stays hot in L3!)
                            if share_a && outer_idx == 0 {
                                let tm0 = (m_tiles * tid) / nthreads;
                                let tm1 = (m_tiles * (tid + 1)) / nthreads;
                                for tm_p in tm0..tm1 {
                                    let ic_p = tm_p * tile_m;
                                    let mb_p = (m - ic_p).min(tile_m);
                                    let mp_p = ic_p / MR;
                                    let mp_cnt = mb_p.div_ceil(MR);
                                    unsafe {
                                        let ap_tm = ap_global.add(mp_p * kb_super * MR);
                                        for sub_k in 0..sub_steps {
                                            let pc_sub = sub_k * kc_l1;
                                            let kb = (kb_super - pc_sub).min(kc_l1);
                                            pack_a_f64_sub(
                                                a_ptr,
                                                m,
                                                k,
                                                ic_p,
                                                pc_super + pc_sub,
                                                mb_p,
                                                kb,
                                                trans_a,
                                                ap_tm.add(pc_sub * mp_cnt * MR),
                                            );
                                        }
                                    }
                                }
                            }

                            // Parallel pack of all `sub_steps` L1d slabs of B into shared 16 MiB L3
                            let total_b_items = sub_steps * n_panels_outer;
                            let b0 = (total_b_items * tid) / nthreads;
                            let b1 = (total_b_items * (tid + 1)) / nthreads;
                            for item in b0..b1 {
                                let sub_k = item / n_panels_outer;
                                let p = item % n_panels_outer;
                                let pc_sub = sub_k * kc_l1;
                                let kb = (kb_super - pc_sub).min(kc_l1);
                                unsafe {
                                    let bp_sub = bp_slab.add(pc_sub * n_panels_outer * NR);
                                    pack_b_f64_panels_sub(
                                        b_ptr,
                                        n,
                                        k,
                                        pc_super + pc_sub,
                                        jc_outer,
                                        kb,
                                        nb_outer,
                                        trans_b,
                                        bp_sub,
                                        p,
                                        p + 1,
                                    );
                                }
                            }
                            barrier.wait(&mut sense);

                            let tile_n = if m_tiles >= 3 * nthreads {
                                nb_outer
                            } else if m_tiles * 2 >= 3 * nthreads {
                                (nb_outer.div_ceil(2).div_ceil(NR) * NR).max(NR)
                            } else {
                                (nb_outer.div_ceil(4).div_ceil(NR) * NR).max(NR)
                            };
                            let n_tiles = nb_outer.div_ceil(tile_n);
                            let total_tiles = m_tiles * n_tiles;

                            loop {
                                let t = tc.0.fetch_add(1, Ordering::Relaxed);
                                if t >= total_tiles {
                                    break;
                                }
                                let tm = t % m_tiles;
                                let tn = t / m_tiles;
                                let ic = tm * tile_m;
                                let mb = (m - ic).min(tile_m);
                                let mp_base = ic / MR;
                                let mp_cnt = mb.div_ceil(MR);
                                let jr_start = tn * tile_n;
                                let nb_tile = (nb_outer - jr_start).min(tile_n);
                                let p_tile_start = jr_start / NR;

                                unsafe {
                                    let ap_tm = if share_a {
                                        ap_global.add(mp_base * kb_super * MR)
                                    } else {
                                        for sub_k in 0..sub_steps {
                                            let pc_sub = sub_k * kc_l1;
                                            let kb = (kb_super - pc_sub).min(kc_l1);
                                            pack_a_f64_sub(
                                                a_ptr,
                                                m,
                                                k,
                                                ic,
                                                pc_super + pc_sub,
                                                mb,
                                                kb,
                                                trans_a,
                                                ap_local.add(pc_sub * mp_cnt * MR),
                                            );
                                        }
                                        ap_local
                                    };

                                    let mut jr = 0;
                                    let mut p_idx = p_tile_start;
                                    while jr < nb_tile {
                                        let nr_rem = (nb_tile - jr).min(NR);
                                        for sub_k in 0..sub_steps {
                                            let pc_sub = sub_k * kc_l1;
                                            let kb = (kb_super - pc_sub).min(kc_l1);
                                            let ap_sub = ap_tm.add(pc_sub * mp_cnt * MR);
                                            let bp = bp_slab
                                                .add(pc_sub * n_panels_outer * NR + p_idx * kb * NR);
                                            let first_sub = sub_k == 0;
                                            let last_sub = sub_k + 1 == sub_steps;

                                            let mut ir = 0;
                                            let mut a_idx = 0usize;
                                            while ir < mb {
                                                let mr_rem = (mb - ir).min(MR);
                                                let ap = ap_sub.add(a_idx * kb * MR);
                                                let c_dst = c_ptr
                                                    .add((ic + ir) * n + jc_outer + jr_start + jr);
                                                let c_init = if zero_c && ks_super == 0 {
                                                    std::ptr::null()
                                                } else {
                                                    c_dst as *const f64
                                                };
                                                let (c_in, ldc_in, c_out, ldc_out) =
                                                    if sub_steps == 1 {
                                                        (c_init, n, c_dst, n)
                                                    } else if first_sub {
                                                        let cb = cb_col.add(ir * NR);
                                                        (c_init, n, cb, NR)
                                                    } else if last_sub {
                                                        let cb = cb_col.add(ir * NR);
                                                        (cb as *const f64, NR, c_dst, n)
                                                    } else {
                                                        let cb = cb_col.add(ir * NR);
                                                        (cb as *const f64, NR, cb, NR)
                                                    };
                                                microkernel_6x8_f64(
                                                    kb, ap, bp, c_in, ldc_in, c_out, ldc_out,
                                                    mr_rem, nr_rem,
                                                );
                                                ir += MR;
                                                a_idx += 1;
                                            }
                                        }
                                        jr += NR;
                                        p_idx += 1;
                                    }
                                }
                            }

                            if slab_idx + 1 < total_slabs {
                                barrier.wait(&mut sense);
                            }
                        }
                    });
                });
            });
        });
        return;
    }

    // Single-threaded BLIS path with shared A-prepack (when >1 N-strip & <=64 MiB) + L2 c_buf
    let share_a_1t = n > NC && a_global_bytes <= MAX_GLOBAL_A_BYTES;
    let b_panel_cap = n.min(NC).div_ceil(NR);
    let b_bytes_1t = ((k * b_panel_cap * NR * 8 + 63) / 64) * 64;
    let a_bytes_1t = if share_a_1t {
        ((a_global_bytes + 63) / 64) * 64
    } else {
        ((m.min(MC).div_ceil(MR) * MR * k.min(KC) * 8 + 63) / 64) * 64
    };
    let ldc_buf_1t = NC + 8;
    let c_bytes_1t = if k_steps > 1 {
        m.min(MC) * ldc_buf_1t * 8
    } else {
        0
    };

    SCRATCH_F64_A.with(|a_cell| {
        SCRATCH_F64_B.with(|b_cell| {
            SCRATCH_F64_C.with(|c_cell| {
                let mut a_pack = a_cell.borrow_mut();
                let mut b_pack = b_cell.borrow_mut();
                let mut c_pack = c_cell.borrow_mut();
                let ap_base = a_pack.ensure_bytes(a_bytes_1t) as *mut f64;
                let bp_base = b_pack.ensure_bytes(b_bytes_1t) as *mut f64;
                let cb_base = if k_steps > 1 {
                    c_pack.ensure_bytes(c_bytes_1t) as *mut f64
                } else {
                    std::ptr::null_mut()
                };

                if share_a_1t {
                    for ks in 0..k_steps {
                        let pc = ks * KC;
                        let kb = (k - pc).min(KC);
                        pack_a_f64_sub(
                            a,
                            m,
                            k,
                            0,
                            pc,
                            m,
                            kb,
                            trans_a,
                            ap_base.add(pc * m_panels * MR),
                        );
                    }
                }

                let mut jc = 0;
                while jc < n {
                    let nb = (n - jc).min(NC);
                    let n_panels_jc = nb.div_ceil(NR);
                    for ks in 0..k_steps {
                        let pc = ks * KC;
                        let kb = (k - pc).min(KC);
                        pack_b_f64_panels_sub(
                            b,
                            n,
                            k,
                            pc,
                            jc,
                            kb,
                            nb,
                            trans_b,
                            bp_base.add(pc * n_panels_jc * NR),
                            0,
                            n_panels_jc,
                        );
                    }

                    let mut ic = 0;
                    while ic < m {
                        let mb = (m - ic).min(MC);
                        let mp_base = ic / MR;
                        for ks in 0..k_steps {
                            let pc = ks * KC;
                            let kb = (k - pc).min(KC);
                            let ap_slab = if share_a_1t {
                                ap_base.add(pc * m_panels * MR + mp_base * kb * MR)
                            } else {
                                pack_a_f64_sub(a, m, k, ic, pc, mb, kb, trans_a, ap_base);
                                ap_base
                            };
                            let bp_ks = bp_base.add(pc * n_panels_jc * NR);
                            let first_k = ks == 0;
                            let last_k = ks + 1 == k_steps;

                            let mut jr = 0;
                            let mut b_panel_idx = 0usize;
                            while jr < nb {
                                let nr_rem = (nb - jr).min(NR);
                                let bp = bp_ks.add(b_panel_idx * kb * NR);
                                let mut ir = 0;
                                let mut a_panel_idx = 0usize;
                                while ir < mb {
                                    let mr_rem = (mb - ir).min(MR);
                                    let ap = ap_slab.add(a_panel_idx * kb * MR);
                                    let c_dst = c.add((ic + ir) * n + jc + jr);
                                    let c_init = if zero_c {
                                        std::ptr::null()
                                    } else {
                                        c_dst as *const f64
                                    };
                                    let (c_in, ldc_in, c_out, ldc_out) = if k_steps == 1 {
                                        (c_init, n, c_dst, n)
                                    } else if first_k {
                                        let cb = cb_base.add(ir * ldc_buf_1t + jr);
                                        (c_init, n, cb, ldc_buf_1t)
                                    } else if last_k {
                                        let cb = cb_base.add(ir * ldc_buf_1t + jr);
                                        (cb as *const f64, ldc_buf_1t, c_dst, n)
                                    } else {
                                        let cb = cb_base.add(ir * ldc_buf_1t + jr);
                                        (cb as *const f64, ldc_buf_1t, cb, ldc_buf_1t)
                                    };
                                    microkernel_6x8_f64(
                                        kb, ap, bp, c_in, ldc_in, c_out, ldc_out, mr_rem, nr_rem,
                                    );
                                    ir += MR;
                                    a_panel_idx += 1;
                                }
                                jr += NR;
                                b_panel_idx += 1;
                            }
                        }
                        ic += MC;
                    }
                    jc += NC;
                }
            });
        });
    });
}

/// Pack `A[0..mb, 0..kb]` (f32, row-major stride `lda`) into contiguous `MR=6` interleaved panels.
/// Uses SSE/AVX 6×4 in-register transpose + software prefetch.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn pack_a_f32(a: *const f32, lda: usize, mb: usize, kb: usize, mut dst: *mut f32) {
    use std::arch::x86_64::*;
    let mut i = 0;
    while i + 6 <= mb {
        let a0 = a.add(i * lda);
        let a1 = a.add((i + 1) * lda);
        let a2 = a.add((i + 2) * lda);
        let a3 = a.add((i + 3) * lda);
        let a4 = a.add((i + 4) * lda);
        let a5 = a.add((i + 5) * lda);
        let mut kk = 0;
        while kk + 4 <= kb {
            _mm_prefetch(a0.add(kk + 32) as *const i8, _MM_HINT_T0);
            _mm_prefetch(a1.add(kk + 32) as *const i8, _MM_HINT_T0);
            _mm_prefetch(a2.add(kk + 32) as *const i8, _MM_HINT_T0);
            _mm_prefetch(a3.add(kk + 32) as *const i8, _MM_HINT_T0);
            _mm_prefetch(a4.add(kk + 32) as *const i8, _MM_HINT_T0);
            _mm_prefetch(a5.add(kk + 32) as *const i8, _MM_HINT_T0);

            let r0 = _mm_loadu_ps(a0.add(kk));
            let r1 = _mm_loadu_ps(a1.add(kk));
            let r2 = _mm_loadu_ps(a2.add(kk));
            let r3 = _mm_loadu_ps(a3.add(kk));
            let r4 = _mm_loadu_ps(a4.add(kk));
            let r5 = _mm_loadu_ps(a5.add(kk));

            let t0 = _mm_unpacklo_ps(r0, r1);
            let t1 = _mm_unpackhi_ps(r0, r1);
            let t2 = _mm_unpacklo_ps(r2, r3);
            let t3 = _mm_unpackhi_ps(r2, r3);
            let t4 = _mm_unpacklo_ps(r4, r5);
            let t5 = _mm_unpackhi_ps(r4, r5);

            _mm_storeu_ps(dst, _mm_movelh_ps(t0, t2));
            _mm_store_sd(dst.add(4) as *mut f64, _mm_castps_pd(t4));

            _mm_storeu_ps(dst.add(6), _mm_movehl_ps(t2, t0));
            _mm_storeh_pd(dst.add(10) as *mut f64, _mm_castps_pd(t4));

            _mm_storeu_ps(dst.add(12), _mm_movelh_ps(t1, t3));
            _mm_store_sd(dst.add(16) as *mut f64, _mm_castps_pd(t5));

            _mm_storeu_ps(dst.add(18), _mm_movehl_ps(t3, t1));
            _mm_storeh_pd(dst.add(22) as *mut f64, _mm_castps_pd(t5));

            dst = dst.add(24);
            kk += 4;
        }
        while kk < kb {
            *dst = *a0.add(kk);
            *dst.add(1) = *a1.add(kk);
            *dst.add(2) = *a2.add(kk);
            *dst.add(3) = *a3.add(kk);
            *dst.add(4) = *a4.add(kk);
            *dst.add(5) = *a5.add(kk);
            dst = dst.add(6);
            kk += 1;
        }
        i += 6;
    }
    if i < mb {
        let rem = mb - i;
        for kk in 0..kb {
            for r in 0..rem {
                *dst.add(r) = *a.add((i + r) * lda + kk);
            }
            for r in rem..6 {
                *dst.add(r) = 0.0;
            }
            dst = dst.add(6);
        }
    }
}

/// Pack transposed `A^T` (f32) where `A_mem` is `[kb, mb]` with stride `lda` (`= m`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn pack_a_f32_trans(a: *const f32, lda: usize, mb: usize, kb: usize, mut dst: *mut f32) {
    use std::arch::x86_64::*;
    let mut i = 0;
    while i + 6 <= mb {
        for kk in 0..kb {
            let src = a.add(kk * lda + i);
            _mm_storeu_ps(dst, _mm_loadu_ps(src));
            _mm_store_sd(dst.add(4) as *mut f64, _mm_load_sd(src.add(4) as *const f64));
            dst = dst.add(6);
        }
        i += 6;
    }
    if i < mb {
        let rem = mb - i;
        for kk in 0..kb {
            let src = a.add(kk * lda + i);
            for r in 0..rem {
                *dst.add(r) = *src.add(r);
            }
            for r in rem..6 {
                *dst.add(r) = 0.0;
            }
            dst = dst.add(6);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn pack_a_f32_sub(
    a: *const f32,
    m: usize,
    k: usize,
    ic: usize,
    pc: usize,
    mb: usize,
    kb: usize,
    trans_a: bool,
    dst: *mut f32,
) {
    if trans_a {
        pack_a_f32_trans(a.add(pc * m + ic), m, mb, kb, dst);
    } else {
        pack_a_f32(a.add(ic * k + pc), k, mb, kb, dst);
    }
}

/// Pack panels `p_start..p_end` of `B[0..kb, 0..nb]` (f32, row-major stride `ldb`) into `NR=16` panels.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn pack_b_f32_panels(
    b: *const f32,
    ldb: usize,
    kb: usize,
    nb: usize,
    bp_base: *mut f32,
    p_start: usize,
    p_end: usize,
) {
    use std::arch::x86_64::*;
    for p in p_start..p_end {
        let j = p * 16;
        let mut dst = bp_base.add(p * kb * 16);
        if j + 16 <= nb {
            let mut kk = 0;
            while kk < kb {
                let src = b.add(kk * ldb + j);
                _mm256_store_ps(dst, _mm256_loadu_ps(src));
                _mm256_store_ps(dst.add(8), _mm256_loadu_ps(src.add(8)));
                dst = dst.add(16);
                kk += 1;
            }
        } else if j < nb {
            let rem = nb - j;
            for kk in 0..kb {
                let src = b.add(kk * ldb + j);
                for col in 0..rem {
                    *dst.add(col) = *src.add(col);
                }
                for col in rem..16 {
                    *dst.add(col) = 0.0;
                }
                dst = dst.add(16);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn transpose_8x8_f32_to_panel(
    rows: [*const f32; 8],
    kk: usize,
    dst: *mut f32,
    col_off: usize,
) {
    use std::arch::x86_64::*;
    let r0 = _mm256_loadu_ps(rows[0].add(kk));
    let r1 = _mm256_loadu_ps(rows[1].add(kk));
    let r2 = _mm256_loadu_ps(rows[2].add(kk));
    let r3 = _mm256_loadu_ps(rows[3].add(kk));
    let r4 = _mm256_loadu_ps(rows[4].add(kk));
    let r5 = _mm256_loadu_ps(rows[5].add(kk));
    let r6 = _mm256_loadu_ps(rows[6].add(kk));
    let r7 = _mm256_loadu_ps(rows[7].add(kk));

    let t0 = _mm256_unpacklo_ps(r0, r1);
    let t1 = _mm256_unpackhi_ps(r0, r1);
    let t2 = _mm256_unpacklo_ps(r2, r3);
    let t3 = _mm256_unpackhi_ps(r2, r3);
    let t4 = _mm256_unpacklo_ps(r4, r5);
    let t5 = _mm256_unpackhi_ps(r4, r5);
    let t6 = _mm256_unpacklo_ps(r6, r7);
    let t7 = _mm256_unpackhi_ps(r6, r7);

    let s0 = _mm256_shuffle_ps(t0, t2, 0x44);
    let s1 = _mm256_shuffle_ps(t0, t2, 0xEE);
    let s2 = _mm256_shuffle_ps(t1, t3, 0x44);
    let s3 = _mm256_shuffle_ps(t1, t3, 0xEE);
    let s4 = _mm256_shuffle_ps(t4, t6, 0x44);
    let s5 = _mm256_shuffle_ps(t4, t6, 0xEE);
    let s6 = _mm256_shuffle_ps(t5, t7, 0x44);
    let s7 = _mm256_shuffle_ps(t5, t7, 0xEE);

    _mm256_store_ps(dst.add(col_off), _mm256_permute2f128_ps(s0, s4, 0x20));
    _mm256_store_ps(dst.add(16 + col_off), _mm256_permute2f128_ps(s1, s5, 0x20));
    _mm256_store_ps(dst.add(32 + col_off), _mm256_permute2f128_ps(s2, s6, 0x20));
    _mm256_store_ps(dst.add(48 + col_off), _mm256_permute2f128_ps(s3, s7, 0x20));
    _mm256_store_ps(dst.add(64 + col_off), _mm256_permute2f128_ps(s0, s4, 0x31));
    _mm256_store_ps(dst.add(80 + col_off), _mm256_permute2f128_ps(s1, s5, 0x31));
    _mm256_store_ps(dst.add(96 + col_off), _mm256_permute2f128_ps(s2, s6, 0x31));
    _mm256_store_ps(dst.add(112 + col_off), _mm256_permute2f128_ps(s3, s7, 0x31));
}

/// Pack transposed `B^T` panels `p_start..p_end` (f32) where `B_mem` is `[nb, kb]` with stride `ldb` (`= k`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn pack_b_f32_panels_trans(
    b: *const f32,
    ldb: usize,
    kb: usize,
    nb: usize,
    bp_base: *mut f32,
    p_start: usize,
    p_end: usize,
) {
    for p in p_start..p_end {
        let j = p * 16;
        let mut dst = bp_base.add(p * kb * 16);
        if j + 16 <= nb {
            let lo_rows = [
                b.add(j * ldb),
                b.add((j + 1) * ldb),
                b.add((j + 2) * ldb),
                b.add((j + 3) * ldb),
                b.add((j + 4) * ldb),
                b.add((j + 5) * ldb),
                b.add((j + 6) * ldb),
                b.add((j + 7) * ldb),
            ];
            let hi_rows = [
                b.add((j + 8) * ldb),
                b.add((j + 9) * ldb),
                b.add((j + 10) * ldb),
                b.add((j + 11) * ldb),
                b.add((j + 12) * ldb),
                b.add((j + 13) * ldb),
                b.add((j + 14) * ldb),
                b.add((j + 15) * ldb),
            ];
            let mut kk = 0;
            while kk + 8 <= kb {
                transpose_8x8_f32_to_panel(lo_rows, kk, dst, 0);
                transpose_8x8_f32_to_panel(hi_rows, kk, dst, 8);
                dst = dst.add(128);
                kk += 8;
            }
            while kk < kb {
                for col in 0..8 {
                    *dst.add(col) = *lo_rows[col].add(kk);
                    *dst.add(8 + col) = *hi_rows[col].add(kk);
                }
                dst = dst.add(16);
                kk += 1;
            }
        } else if j < nb {
            let rem = nb - j;
            for kk in 0..kb {
                for col in 0..rem {
                    *dst.add(col) = *b.add((j + col) * ldb + kk);
                }
                for col in rem..16 {
                    *dst.add(col) = 0.0;
                }
                dst = dst.add(16);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn pack_b_f32_panels_sub(
    b: *const f32,
    n: usize,
    k: usize,
    pc: usize,
    jc: usize,
    kb: usize,
    nb: usize,
    trans_b: bool,
    bp_base: *mut f32,
    p_start: usize,
    p_end: usize,
) {
    if trans_b {
        pack_b_f32_panels_trans(b.add(jc * k + pc), k, kb, nb, bp_base, p_start, p_end);
    } else {
        pack_b_f32_panels(b.add(pc * n + jc), n, kb, nb, bp_base, p_start, p_end);
    }
}

/// Pack `B[0..kb, 0..nb]` (f32, row-major stride `ldb`) into contiguous `NR=16` panels (64B aligned).
#[cfg(target_arch = "x86_64")]
#[allow(dead_code)]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn pack_b_f32(b: *const f32, ldb: usize, kb: usize, nb: usize, dst: *mut f32) {
    let n_panels = (nb + 15) / 16;
    pack_b_f32_panels(b, ldb, kb, nb, dst, 0, n_panels);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[cold]
#[inline(never)]
unsafe fn microkernel_6x16_f32_edge(
    kb: usize,
    mut ap: *const f32,
    mut bp: *const f32,
    c_in: *const f32,
    ldc_in: usize,
    c_out: *mut f32,
    ldc_out: usize,
    mr_rem: usize,
    nr_rem: usize,
) {
    use std::arch::x86_64::*;

    let mut c00 = _mm256_setzero_ps();
    let mut c01 = _mm256_setzero_ps();
    let mut c10 = _mm256_setzero_ps();
    let mut c11 = _mm256_setzero_ps();
    let mut c20 = _mm256_setzero_ps();
    let mut c21 = _mm256_setzero_ps();
    let mut c30 = _mm256_setzero_ps();
    let mut c31 = _mm256_setzero_ps();
    let mut c40 = _mm256_setzero_ps();
    let mut c41 = _mm256_setzero_ps();
    let mut c50 = _mm256_setzero_ps();
    let mut c51 = _mm256_setzero_ps();

    macro_rules! fma_step_6x16 {
        ($a_off:expr, $b_off:expr) => {{
            let b0 = _mm256_load_ps(bp.add($b_off));
            let b1 = _mm256_load_ps(bp.add($b_off + 8));

            let a0 = _mm256_broadcast_ss(&*ap.add($a_off));
            let a1 = _mm256_broadcast_ss(&*ap.add($a_off + 1));
            c00 = _mm256_fmadd_ps(a0, b0, c00);
            c01 = _mm256_fmadd_ps(a0, b1, c01);
            c10 = _mm256_fmadd_ps(a1, b0, c10);
            c11 = _mm256_fmadd_ps(a1, b1, c11);

            let a2 = _mm256_broadcast_ss(&*ap.add($a_off + 2));
            let a3 = _mm256_broadcast_ss(&*ap.add($a_off + 3));
            c20 = _mm256_fmadd_ps(a2, b0, c20);
            c21 = _mm256_fmadd_ps(a2, b1, c21);
            c30 = _mm256_fmadd_ps(a3, b0, c30);
            c31 = _mm256_fmadd_ps(a3, b1, c31);

            let a4 = _mm256_broadcast_ss(&*ap.add($a_off + 4));
            let a5 = _mm256_broadcast_ss(&*ap.add($a_off + 5));
            c40 = _mm256_fmadd_ps(a4, b0, c40);
            c41 = _mm256_fmadd_ps(a4, b1, c41);
            c50 = _mm256_fmadd_ps(a5, b0, c50);
            c51 = _mm256_fmadd_ps(a5, b1, c51);
        }};
    }

    let mut kk = 0;
    while kk + 4 <= kb {
        _mm_prefetch(ap.add(48) as *const i8, _MM_HINT_T0);
        _mm_prefetch(bp.add(128) as *const i8, _MM_HINT_T0);
        fma_step_6x16!(0, 0);
        fma_step_6x16!(6, 16);
        fma_step_6x16!(12, 32);
        fma_step_6x16!(18, 48);
        ap = ap.add(24);
        bp = bp.add(64);
        kk += 4;
    }
    while kk < kb {
        fma_step_6x16!(0, 0);
        ap = ap.add(6);
        bp = bp.add(16);
        kk += 1;
    }

    let mut tmp = [Align64F32([0.0; 16]); 6];
    let tp = tmp.as_mut_ptr() as *mut f32;
    _mm256_store_ps(tp, c00);
    _mm256_store_ps(tp.add(8), c01);
    _mm256_store_ps(tp.add(16), c10);
    _mm256_store_ps(tp.add(24), c11);
    _mm256_store_ps(tp.add(32), c20);
    _mm256_store_ps(tp.add(40), c21);
    _mm256_store_ps(tp.add(48), c30);
    _mm256_store_ps(tp.add(56), c31);
    _mm256_store_ps(tp.add(64), c40);
    _mm256_store_ps(tp.add(72), c41);
    _mm256_store_ps(tp.add(80), c50);
    _mm256_store_ps(tp.add(88), c51);
    for r in 0..mr_rem {
        let out_row = c_out.add(r * ldc_out);
        let trow = tp.add(r * 16);
        if c_in.is_null() {
            for col in 0..nr_rem {
                *out_row.add(col) = *trow.add(col);
            }
        } else {
            let in_row = c_in.add(r * ldc_in);
            for col in 0..nr_rem {
                *out_row.add(col) = *in_row.add(col) + *trow.add(col);
            }
        }
    }
}

/// 6×16 AVX2+FMA `f32` micro-kernel: hand-scheduled `asm!` with all 16 `ymm0..ymm15` registers
/// explicitly pinned (zero spills), `disp8` VEX encodings, cross-step pipelined `vmovaps` +
/// alternating `vbroadcastss`, and folded memory-source `vaddps` epilogue.
/// Reads initial tile from `(c_in, ldc_in)` (or treats initial tile as zero if `c_in.is_null()`)
/// and writes accumulated tile to `(c_out, ldc_out)`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn microkernel_6x16_f32(
    kb: usize,
    ap: *const f32,
    bp: *const f32,
    c_in: *const f32,
    ldc_in: usize,
    c_out: *mut f32,
    ldc_out: usize,
    mr_rem: usize,
    nr_rem: usize,
) {
    use std::arch::x86_64::*;

    if mr_rem != 6 || nr_rem != 16 {
        microkernel_6x16_f32_edge(kb, ap, bp, c_in, ldc_in, c_out, ldc_out, mr_rem, nr_rem);
        return;
    }

    if !c_in.is_null() {
        _mm_prefetch(c_in as *const i8, _MM_HINT_T0);
        _mm_prefetch(c_in.add(ldc_in) as *const i8, _MM_HINT_T0);
        _mm_prefetch(c_in.add(2 * ldc_in) as *const i8, _MM_HINT_T0);
        _mm_prefetch(c_in.add(3 * ldc_in) as *const i8, _MM_HINT_T0);
        _mm_prefetch(c_in.add(4 * ldc_in) as *const i8, _MM_HINT_T0);
        _mm_prefetch(c_in.add(5 * ldc_in) as *const i8, _MM_HINT_T0);
    }
    if (c_out as *const f32) != c_in {
        _mm_prefetch(c_out as *const i8, _MM_HINT_T0);
        _mm_prefetch(c_out.add(ldc_out) as *const i8, _MM_HINT_T0);
        _mm_prefetch(c_out.add(2 * ldc_out) as *const i8, _MM_HINT_T0);
        _mm_prefetch(c_out.add(3 * ldc_out) as *const i8, _MM_HINT_T0);
        _mm_prefetch(c_out.add(4 * ldc_out) as *const i8, _MM_HINT_T0);
        _mm_prefetch(c_out.add(5 * ldc_out) as *const i8, _MM_HINT_T0);
    }

    let mut ap_b = ap as *const u8;
    let mut bp_b = (bp as *const u8).wrapping_add(128);
    let mut k_rem = kb;
    let mut cin = c_in as *const u8;
    let ldc_in_b = ldc_in * 4;
    let mut cout = c_out as *mut u8;
    let ldc_out_b = ldc_out * 4;

    core::arch::asm!(
        "vxorps ymm0, ymm0, ymm0",
        "vxorps ymm1, ymm1, ymm1",
        "vxorps ymm2, ymm2, ymm2",
        "vxorps ymm3, ymm3, ymm3",
        "vxorps ymm4, ymm4, ymm4",
        "vxorps ymm5, ymm5, ymm5",
        "vxorps ymm6, ymm6, ymm6",
        "vxorps ymm7, ymm7, ymm7",
        "vxorps ymm8, ymm8, ymm8",
        "vxorps ymm9, ymm9, ymm9",
        "vxorps ymm10, ymm10, ymm10",
        "vxorps ymm11, ymm11, ymm11",

        "cmp {k}, 4",
        "jb 3f",
        ".p2align 4",
        "2:",
        "prefetcht0 [{ap} + 192]",
        "prefetcht0 [{bp} + 384]",

        // Step 0 (ap[0..20], bp[-128, -96]) -> pipelines Step 1
        "vmovaps ymm12, ymmword ptr [{bp} - 128]",
        "vmovaps ymm13, ymmword ptr [{bp} - 96]",
        "vbroadcastss ymm14, dword ptr [{ap}]",
        "vbroadcastss ymm15, dword ptr [{ap} + 4]",
        "vfmadd231ps ymm0, ymm14, ymm12",
        "vfmadd231ps ymm1, ymm14, ymm13",
        "vbroadcastss ymm14, dword ptr [{ap} + 8]",
        "vfmadd231ps ymm2, ymm15, ymm12",
        "vfmadd231ps ymm3, ymm15, ymm13",
        "vbroadcastss ymm15, dword ptr [{ap} + 12]",
        "vfmadd231ps ymm4, ymm14, ymm12",
        "vfmadd231ps ymm5, ymm14, ymm13",
        "vbroadcastss ymm14, dword ptr [{ap} + 16]",
        "vfmadd231ps ymm6, ymm15, ymm12",
        "vfmadd231ps ymm7, ymm15, ymm13",
        "vbroadcastss ymm15, dword ptr [{ap} + 20]",
        "vfmadd231ps ymm8, ymm14, ymm12",
        "vfmadd231ps ymm9, ymm14, ymm13",
        "vbroadcastss ymm14, dword ptr [{ap} + 24]",
        "vfmadd231ps ymm10, ymm15, ymm12",
        "vmovaps ymm12, ymmword ptr [{bp} - 64]",
        "vfmadd231ps ymm11, ymm15, ymm13",
        "vmovaps ymm13, ymmword ptr [{bp} - 32]",
        "vbroadcastss ymm15, dword ptr [{ap} + 28]",

        // Step 1 (ap[24..44], bp[-64, -32]) -> pipelines Step 2
        "vfmadd231ps ymm0, ymm14, ymm12",
        "vfmadd231ps ymm1, ymm14, ymm13",
        "vbroadcastss ymm14, dword ptr [{ap} + 32]",
        "vfmadd231ps ymm2, ymm15, ymm12",
        "vfmadd231ps ymm3, ymm15, ymm13",
        "vbroadcastss ymm15, dword ptr [{ap} + 36]",
        "vfmadd231ps ymm4, ymm14, ymm12",
        "vfmadd231ps ymm5, ymm14, ymm13",
        "vbroadcastss ymm14, dword ptr [{ap} + 40]",
        "vfmadd231ps ymm6, ymm15, ymm12",
        "vfmadd231ps ymm7, ymm15, ymm13",
        "vbroadcastss ymm15, dword ptr [{ap} + 44]",
        "vfmadd231ps ymm8, ymm14, ymm12",
        "vfmadd231ps ymm9, ymm14, ymm13",
        "vbroadcastss ymm14, dword ptr [{ap} + 48]",
        "vfmadd231ps ymm10, ymm15, ymm12",
        "vmovaps ymm12, ymmword ptr [{bp}]",
        "vfmadd231ps ymm11, ymm15, ymm13",
        "vmovaps ymm13, ymmword ptr [{bp} + 32]",
        "vbroadcastss ymm15, dword ptr [{ap} + 52]",

        // Step 2 (ap[48..68], bp[0, +32]) -> pipelines Step 3
        "vfmadd231ps ymm0, ymm14, ymm12",
        "vfmadd231ps ymm1, ymm14, ymm13",
        "vbroadcastss ymm14, dword ptr [{ap} + 56]",
        "vfmadd231ps ymm2, ymm15, ymm12",
        "vfmadd231ps ymm3, ymm15, ymm13",
        "vbroadcastss ymm15, dword ptr [{ap} + 60]",
        "vfmadd231ps ymm4, ymm14, ymm12",
        "vfmadd231ps ymm5, ymm14, ymm13",
        "vbroadcastss ymm14, dword ptr [{ap} + 64]",
        "vfmadd231ps ymm6, ymm15, ymm12",
        "vfmadd231ps ymm7, ymm15, ymm13",
        "vbroadcastss ymm15, dword ptr [{ap} + 68]",
        "vfmadd231ps ymm8, ymm14, ymm12",
        "vfmadd231ps ymm9, ymm14, ymm13",
        "vbroadcastss ymm14, dword ptr [{ap} + 72]",
        "vfmadd231ps ymm10, ymm15, ymm12",
        "vmovaps ymm12, ymmword ptr [{bp} + 64]",
        "vfmadd231ps ymm11, ymm15, ymm13",
        "vmovaps ymm13, ymmword ptr [{bp} + 96]",
        "vbroadcastss ymm15, dword ptr [{ap} + 76]",

        // Step 3 (ap[72..92], bp[+64, +96])
        "vfmadd231ps ymm0, ymm14, ymm12",
        "vfmadd231ps ymm1, ymm14, ymm13",
        "vbroadcastss ymm14, dword ptr [{ap} + 80]",
        "vfmadd231ps ymm2, ymm15, ymm12",
        "vfmadd231ps ymm3, ymm15, ymm13",
        "vbroadcastss ymm15, dword ptr [{ap} + 84]",
        "vfmadd231ps ymm4, ymm14, ymm12",
        "vfmadd231ps ymm5, ymm14, ymm13",
        "vbroadcastss ymm14, dword ptr [{ap} + 88]",
        "vfmadd231ps ymm6, ymm15, ymm12",
        "vfmadd231ps ymm7, ymm15, ymm13",
        "vbroadcastss ymm15, dword ptr [{ap} + 92]",
        "vfmadd231ps ymm8, ymm14, ymm12",
        "vfmadd231ps ymm9, ymm14, ymm13",
        "vfmadd231ps ymm10, ymm15, ymm12",
        "vfmadd231ps ymm11, ymm15, ymm13",

        "add {ap}, 96",
        "add {bp}, 256",
        "sub {k}, 4",
        "cmp {k}, 4",
        "jae 2b",

        "3:",
        "test {k}, {k}",
        "jz 5f",
        "4:",
        "vmovaps ymm12, ymmword ptr [{bp} - 128]",
        "vmovaps ymm13, ymmword ptr [{bp} - 96]",
        "vbroadcastss ymm14, dword ptr [{ap}]",
        "vbroadcastss ymm15, dword ptr [{ap} + 4]",
        "vfmadd231ps ymm0, ymm14, ymm12",
        "vfmadd231ps ymm1, ymm14, ymm13",
        "vbroadcastss ymm14, dword ptr [{ap} + 8]",
        "vfmadd231ps ymm2, ymm15, ymm12",
        "vfmadd231ps ymm3, ymm15, ymm13",
        "vbroadcastss ymm15, dword ptr [{ap} + 12]",
        "vfmadd231ps ymm4, ymm14, ymm12",
        "vfmadd231ps ymm5, ymm14, ymm13",
        "vbroadcastss ymm14, dword ptr [{ap} + 16]",
        "vfmadd231ps ymm6, ymm15, ymm12",
        "vfmadd231ps ymm7, ymm15, ymm13",
        "vbroadcastss ymm15, dword ptr [{ap} + 20]",
        "vfmadd231ps ymm8, ymm14, ymm12",
        "vfmadd231ps ymm9, ymm14, ymm13",
        "vfmadd231ps ymm10, ymm15, ymm12",
        "vfmadd231ps ymm11, ymm15, ymm13",
        "add {ap}, 24",
        "add {bp}, 64",
        "dec {k}",
        "jnz 4b",

        "5:",
        "test {cin}, {cin}",
        "jz 6f",
        "vaddps ymm0, ymm0, ymmword ptr [{cin}]",
        "vaddps ymm1, ymm1, ymmword ptr [{cin} + 32]",
        "vaddps ymm2, ymm2, ymmword ptr [{cin} + {ldci}]",
        "vaddps ymm3, ymm3, ymmword ptr [{cin} + {ldci} + 32]",
        "vaddps ymm4, ymm4, ymmword ptr [{cin} + 2*{ldci}]",
        "vaddps ymm5, ymm5, ymmword ptr [{cin} + 2*{ldci} + 32]",
        "lea {cin}, [{cin} + 2*{ldci}]",
        "add {cin}, {ldci}",
        "vaddps ymm6, ymm6, ymmword ptr [{cin}]",
        "vaddps ymm7, ymm7, ymmword ptr [{cin} + 32]",
        "vaddps ymm8, ymm8, ymmword ptr [{cin} + {ldci}]",
        "vaddps ymm9, ymm9, ymmword ptr [{cin} + {ldci} + 32]",
        "vaddps ymm10, ymm10, ymmword ptr [{cin} + 2*{ldci}]",
        "vaddps ymm11, ymm11, ymmword ptr [{cin} + 2*{ldci} + 32]",

        "6:",
        "vmovups ymmword ptr [{cout}], ymm0",
        "vmovups ymmword ptr [{cout} + 32], ymm1",
        "vmovups ymmword ptr [{cout} + {ldco}], ymm2",
        "vmovups ymmword ptr [{cout} + {ldco} + 32], ymm3",
        "vmovups ymmword ptr [{cout} + 2*{ldco}], ymm4",
        "vmovups ymmword ptr [{cout} + 2*{ldco} + 32], ymm5",
        "lea {cout}, [{cout} + 2*{ldco}]",
        "add {cout}, {ldco}",
        "vmovups ymmword ptr [{cout}], ymm6",
        "vmovups ymmword ptr [{cout} + 32], ymm7",
        "vmovups ymmword ptr [{cout} + {ldco}], ymm8",
        "vmovups ymmword ptr [{cout} + {ldco} + 32], ymm9",
        "vmovups ymmword ptr [{cout} + 2*{ldco}], ymm10",
        "vmovups ymmword ptr [{cout} + 2*{ldco} + 32], ymm11",

        ap = inout(reg) ap_b,
        bp = inout(reg) bp_b,
        k = inout(reg) k_rem,
        cin = inout(reg) cin,
        ldci = in(reg) ldc_in_b,
        cout = inout(reg) cout,
        ldco = in(reg) ldc_out_b,
        out("ymm0") _,
        out("ymm1") _,
        out("ymm2") _,
        out("ymm3") _,
        out("ymm4") _,
        out("ymm5") _,
        out("ymm6") _,
        out("ymm7") _,
        out("ymm8") _,
        out("ymm9") _,
        out("ymm10") _,
        out("ymm11") _,
        out("ymm12") _,
        out("ymm13") _,
        out("ymm14") _,
        out("ymm15") _,
        options(nostack),
    );
    let _ = (ap_b, bp_b, k_rem, cin, cout);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn gemm_f32_avx2(
    a: *const f32,
    b: *const f32,
    c: *mut f32,
    m: usize,
    n: usize,
    k: usize,
    zero_c: bool,
    trans_a: bool,
    trans_b: bool,
) {
    if m == 0 || n == 0 || k == 0 {
        return;
    }
    if n == 1 && !trans_a {
        gemv_f32_avx2(a, b, c, m, k, zero_c);
        return;
    }
    const MR: usize = 6;
    const NR: usize = 16;
    const MC: usize = 96; // 96 * 256 * 4 = 96 KiB + 102 KiB c_buf + 16 KiB B = 214 KiB < 256 KiB L2
    const KC: usize = 256;
    const NC: usize = 256;
    const MAX_GLOBAL_A_BYTES: usize = 64 * 1024 * 1024;

    let (threads, _) = variant_threads_config();
    let total_ops = (m as u128) * (n as u128) * (k as u128);
    let nt = if threads > 1 && m >= 24 && total_ops >= 8_388_608 {
        threads.min((m + 11) / 12).max(1)
    } else {
        1
    };

    let k_steps = k.div_ceil(KC);
    let m_panels = m.div_ceil(MR);
    let a_global_bytes = m_panels * MR * k * 4;

    if nt > 1 {
        // 4-Level Cache-Blocked Parallel SGEMM (Regs -> 32 KiB L1d -> 256 KiB L2 -> 16 MiB L3):
        //   - K <= 512: single L1/L2 slab (`kc_l1 = k`, `sub_steps = 1`, direct single-write C -> 626+ GF/s!)
        //   - K > 512: `K_SUPER = 2048` (24 * 2048 * 4 = 192 KiB < 256 KiB L2!) subdivided into `KC_L1 = 256`
        //     (16 KiB L1d B-panels reused 4x across `ir` + 1.5 KiB stack `c_col` -> SINGLE-WRITE `C` up to K=2048!)
        let k_super = k.min(2048);
        let kc_l1 = if k <= 512 { k } else { 256 };
        let super_steps = k.div_ceil(k_super);
        let raw_nc_outer = (2_097_152 / k_super.max(1)).clamp(64, 1024);
        let nc_outer = ((raw_nc_outer / NR) * NR).max(NR);
        let outer_steps = n.div_ceil(nc_outer);
        let total_slabs = super_steps * outer_steps;
        let n_panels_cap = n.min(nc_outer).div_ceil(NR);
        let b_slab_bytes = ((k_super * n_panels_cap * NR * 4 + 63) / 64) * 64;

        let panels_per_tile = if k <= 512 {
            2
        } else if m <= 1024 {
            3
        } else {
            4
        };
        let tile_m = panels_per_tile * MR;
        let m_tiles = m.div_ceil(tile_m);
        let a_super_bytes = m_panels * MR * k_super * 4;
        let share_a = outer_steps > 1 && a_super_bytes <= MAX_GLOBAL_A_BYTES;

        let mut tile_counters: Vec<CachePadded<AtomicUsize>> = Vec::with_capacity(total_slabs);
        for _ in 0..total_slabs {
            tile_counters.push(CachePadded(AtomicUsize::new(0)));
        }

        SCRATCH_F32_A_GLOBAL.with(|ag_cell| {
            SCRATCH_F32_B.with(|b_cell| {
                let mut ag_pack = ag_cell.borrow_mut();
                let mut b_pack = b_cell.borrow_mut();
                let ap_global_addr = if share_a {
                    ag_pack.ensure_bytes(((a_super_bytes + 63) / 64) * 64) as usize
                } else {
                    0
                };
                let bp_slab_addr = b_pack.ensure_bytes(b_slab_bytes) as usize;
                let a_addr = a as usize;
                let b_addr = b as usize;
                let c_addr = c as usize;
                let barrier = SpinBarrier::new(nt);

                ParallelPool::global().run(nt, |tid, nthreads| {
                    let mut sense = 0usize;
                    let my_a_bytes = if share_a {
                        0
                    } else {
                        ((tile_m * k_super * 4 + 63) / 64) * 64
                    };
                    SCRATCH_F32_A.with(|a_cell| {
                        let mut a_pack = a_cell.borrow_mut();
                        let ap_local = if share_a {
                            std::ptr::null_mut()
                        } else {
                            a_pack.ensure_bytes(my_a_bytes) as *mut f32
                        };
                        let ap_global = ap_global_addr as *mut f32;
                        let bp_slab = bp_slab_addr as *mut f32;
                        let a_ptr = a_addr as *const f32;
                        let b_ptr = b_addr as *const f32;
                        let c_ptr = c_addr as *mut f32;
                        let mut c_col = [Align64F32([0.0; 16]); 24];
                        let cb_col = c_col.as_mut_ptr() as *mut f32;

                        for (slab_idx, tc) in tile_counters.iter().enumerate() {
                            let ks_super = slab_idx / outer_steps;
                            let outer_idx = slab_idx % outer_steps;
                            let pc_super = ks_super * k_super;
                            let kb_super = (k - pc_super).min(k_super);
                            let sub_steps = kb_super.div_ceil(kc_l1);
                            let jc_outer = outer_idx * nc_outer;
                            let nb_outer = (n - jc_outer).min(nc_outer);
                            let n_panels_outer = nb_outer.div_ceil(NR);

                            if share_a && outer_idx == 0 {
                                let tm0 = (m_tiles * tid) / nthreads;
                                let tm1 = (m_tiles * (tid + 1)) / nthreads;
                                for tm_p in tm0..tm1 {
                                    let ic_p = tm_p * tile_m;
                                    let mb_p = (m - ic_p).min(tile_m);
                                    let mp_p = ic_p / MR;
                                    let mp_cnt = mb_p.div_ceil(MR);
                                    unsafe {
                                        let ap_tm = ap_global.add(mp_p * kb_super * MR);
                                        for sub_k in 0..sub_steps {
                                            let pc_sub = sub_k * kc_l1;
                                            let kb = (kb_super - pc_sub).min(kc_l1);
                                            pack_a_f32_sub(
                                                a_ptr,
                                                m,
                                                k,
                                                ic_p,
                                                pc_super + pc_sub,
                                                mb_p,
                                                kb,
                                                trans_a,
                                                ap_tm.add(pc_sub * mp_cnt * MR),
                                            );
                                        }
                                    }
                                }
                            }

                            let total_b_items = sub_steps * n_panels_outer;
                            let b0 = (total_b_items * tid) / nthreads;
                            let b1 = (total_b_items * (tid + 1)) / nthreads;
                            for item in b0..b1 {
                                let sub_k = item / n_panels_outer;
                                let p = item % n_panels_outer;
                                let pc_sub = sub_k * kc_l1;
                                let kb = (kb_super - pc_sub).min(kc_l1);
                                unsafe {
                                    let bp_sub = bp_slab.add(pc_sub * n_panels_outer * NR);
                                    pack_b_f32_panels_sub(
                                        b_ptr,
                                        n,
                                        k,
                                        pc_super + pc_sub,
                                        jc_outer,
                                        kb,
                                        nb_outer,
                                        trans_b,
                                        bp_sub,
                                        p,
                                        p + 1,
                                    );
                                }
                            }
                            barrier.wait(&mut sense);

                            let tile_n = if m_tiles >= 3 * nthreads {
                                nb_outer
                            } else if m_tiles * 2 >= 3 * nthreads {
                                (nb_outer.div_ceil(2).div_ceil(NR) * NR).max(NR)
                            } else {
                                (nb_outer.div_ceil(4).div_ceil(NR) * NR).max(NR)
                            };
                            let n_tiles = nb_outer.div_ceil(tile_n);
                            let total_tiles = m_tiles * n_tiles;

                            loop {
                                let t = tc.0.fetch_add(1, Ordering::Relaxed);
                                if t >= total_tiles {
                                    break;
                                }
                                let tm = t % m_tiles;
                                let tn = t / m_tiles;
                                let ic = tm * tile_m;
                                let mb = (m - ic).min(tile_m);
                                let mp_base = ic / MR;
                                let mp_cnt = mb.div_ceil(MR);
                                let jr_start = tn * tile_n;
                                let nb_tile = (nb_outer - jr_start).min(tile_n);
                                let p_tile_start = jr_start / NR;

                                unsafe {
                                    let ap_tm = if share_a {
                                        ap_global.add(mp_base * kb_super * MR)
                                    } else {
                                        for sub_k in 0..sub_steps {
                                            let pc_sub = sub_k * kc_l1;
                                            let kb = (kb_super - pc_sub).min(kc_l1);
                                            pack_a_f32_sub(
                                                a_ptr,
                                                m,
                                                k,
                                                ic,
                                                pc_super + pc_sub,
                                                mb,
                                                kb,
                                                trans_a,
                                                ap_local.add(pc_sub * mp_cnt * MR),
                                            );
                                        }
                                        ap_local
                                    };

                                    let mut jr = 0;
                                    let mut p_idx = p_tile_start;
                                    while jr < nb_tile {
                                        let nr_rem = (nb_tile - jr).min(NR);
                                        for sub_k in 0..sub_steps {
                                            let pc_sub = sub_k * kc_l1;
                                            let kb = (kb_super - pc_sub).min(kc_l1);
                                            let ap_sub = ap_tm.add(pc_sub * mp_cnt * MR);
                                            let bp = bp_slab
                                                .add(pc_sub * n_panels_outer * NR + p_idx * kb * NR);
                                            let first_sub = sub_k == 0;
                                            let last_sub = sub_k + 1 == sub_steps;

                                            let mut ir = 0;
                                            let mut a_idx = 0usize;
                                            while ir < mb {
                                                let mr_rem = (mb - ir).min(MR);
                                                let ap = ap_sub.add(a_idx * kb * MR);
                                                let c_dst = c_ptr
                                                    .add((ic + ir) * n + jc_outer + jr_start + jr);
                                                let c_init = if zero_c && ks_super == 0 {
                                                    std::ptr::null()
                                                } else {
                                                    c_dst as *const f32
                                                };
                                                let (c_in, ldc_in, c_out, ldc_out) =
                                                    if sub_steps == 1 {
                                                        (c_init, n, c_dst, n)
                                                    } else if first_sub {
                                                        let cb = cb_col.add(ir * NR);
                                                        (c_init, n, cb, NR)
                                                    } else if last_sub {
                                                        let cb = cb_col.add(ir * NR);
                                                        (cb as *const f32, NR, c_dst, n)
                                                    } else {
                                                        let cb = cb_col.add(ir * NR);
                                                        (cb as *const f32, NR, cb, NR)
                                                    };
                                                microkernel_6x16_f32(
                                                    kb, ap, bp, c_in, ldc_in, c_out, ldc_out,
                                                    mr_rem, nr_rem,
                                                );
                                                ir += MR;
                                                a_idx += 1;
                                            }
                                        }
                                        jr += NR;
                                        p_idx += 1;
                                    }
                                }
                            }

                            if slab_idx + 1 < total_slabs {
                                barrier.wait(&mut sense);
                            }
                        }
                    });
                });
            });
        });
        return;
    }

    let share_a_1t = n > NC && a_global_bytes <= MAX_GLOBAL_A_BYTES;
    let b_panel_cap = n.min(NC).div_ceil(NR);
    let b_bytes_1t = ((k * b_panel_cap * NR * 4 + 63) / 64) * 64;
    let a_bytes_1t = if share_a_1t {
        ((a_global_bytes + 63) / 64) * 64
    } else {
        ((m.min(MC).div_ceil(MR) * MR * k.min(KC) * 4 + 63) / 64) * 64
    };
    let ldc_buf_1t = NC + 16;
    let c_bytes_1t = if k_steps > 1 {
        m.min(MC) * ldc_buf_1t * 4
    } else {
        0
    };

    SCRATCH_F32_A.with(|a_cell| {
        SCRATCH_F32_B.with(|b_cell| {
            SCRATCH_F32_C.with(|c_cell| {
                let mut a_pack = a_cell.borrow_mut();
                let mut b_pack = b_cell.borrow_mut();
                let mut c_pack = c_cell.borrow_mut();
                let ap_base = a_pack.ensure_bytes(a_bytes_1t) as *mut f32;
                let bp_base = b_pack.ensure_bytes(b_bytes_1t) as *mut f32;
                let cb_base = if k_steps > 1 {
                    c_pack.ensure_bytes(c_bytes_1t) as *mut f32
                } else {
                    std::ptr::null_mut()
                };

                if share_a_1t {
                    for ks in 0..k_steps {
                        let pc = ks * KC;
                        let kb = (k - pc).min(KC);
                        pack_a_f32_sub(
                            a,
                            m,
                            k,
                            0,
                            pc,
                            m,
                            kb,
                            trans_a,
                            ap_base.add(pc * m_panels * MR),
                        );
                    }
                }

                let mut jc = 0;
                while jc < n {
                    let nb = (n - jc).min(NC);
                    let n_panels_jc = nb.div_ceil(NR);
                    for ks in 0..k_steps {
                        let pc = ks * KC;
                        let kb = (k - pc).min(KC);
                        pack_b_f32_panels_sub(
                            b,
                            n,
                            k,
                            pc,
                            jc,
                            kb,
                            nb,
                            trans_b,
                            bp_base.add(pc * n_panels_jc * NR),
                            0,
                            n_panels_jc,
                        );
                    }

                    let mut ic = 0;
                    while ic < m {
                        let mb = (m - ic).min(MC);
                        let mp_base = ic / MR;
                        for ks in 0..k_steps {
                            let pc = ks * KC;
                            let kb = (k - pc).min(KC);
                            let ap_slab = if share_a_1t {
                                ap_base.add(pc * m_panels * MR + mp_base * kb * MR)
                            } else {
                                pack_a_f32_sub(a, m, k, ic, pc, mb, kb, trans_a, ap_base);
                                ap_base
                            };
                            let bp_ks = bp_base.add(pc * n_panels_jc * NR);
                            let first_k = ks == 0;
                            let last_k = ks + 1 == k_steps;

                            let mut jr = 0;
                            let mut b_panel_idx = 0usize;
                            while jr < nb {
                                let nr_rem = (nb - jr).min(NR);
                                let bp = bp_ks.add(b_panel_idx * kb * NR);
                                let mut ir = 0;
                                let mut a_panel_idx = 0usize;
                                while ir < mb {
                                    let mr_rem = (mb - ir).min(MR);
                                    let ap = ap_slab.add(a_panel_idx * kb * MR);
                                    let c_dst = c.add((ic + ir) * n + jc + jr);
                                    let c_init = if zero_c {
                                        std::ptr::null()
                                    } else {
                                        c_dst as *const f32
                                    };
                                    let (c_in, ldc_in, c_out, ldc_out) = if k_steps == 1 {
                                        (c_init, n, c_dst, n)
                                    } else if first_k {
                                        let cb = cb_base.add(ir * ldc_buf_1t + jr);
                                        (c_init, n, cb, ldc_buf_1t)
                                    } else if last_k {
                                        let cb = cb_base.add(ir * ldc_buf_1t + jr);
                                        (cb as *const f32, ldc_buf_1t, c_dst, n)
                                    } else {
                                        let cb = cb_base.add(ir * ldc_buf_1t + jr);
                                        (cb as *const f32, ldc_buf_1t, cb, ldc_buf_1t)
                                    };
                                    microkernel_6x16_f32(
                                        kb, ap, bp, c_in, ldc_in, c_out, ldc_out, mr_rem, nr_rem,
                                    );
                                    ir += MR;
                                    a_panel_idx += 1;
                                }
                                jr += NR;
                                b_panel_idx += 1;
                            }
                        }
                        ic += MC;
                    }
                    jc += NC;
                }
            });
        });
    });
}
