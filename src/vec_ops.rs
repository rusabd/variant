//! Block-vector (`PRIM_VEC` / `V`) execution kernels with AVX2+FMA acceleration
//! and portable scalar fallbacks.
//!
//! Stack contract: `( a, b, dst, len, op -- )`
//! Pure data operation (`StoreKind::Data`): never writes to executable code or `VmCtx`.

#![allow(unsafe_op_in_unsafe_fn)]

use variant_core::guard::decode_gemm_dims;
use variant_core::{
    VEC_F32_AXPY, VEC_F32_DOT, VEC_F32_GEMM, VEC_F64_ADD, VEC_F64_AXPY, VEC_F64_DOT, VEC_F64_GEMM,
    VEC_F64_MUL, VEC_F64_RELU, VEC_F64_SCALE,
};

#[inline]
pub unsafe fn exec_vec_op(a: u64, b: u64, dst: u64, len: u64, op: u64) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            unsafe {
                exec_vec_op_avx2(a, b, dst, len, op);
            }
            return;
        }
    }
    unsafe {
        exec_vec_op_scalar(a, b, dst, len, op);
    }
}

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
        VEC_F64_GEMM => {
            let (m, nn, k) = decode_gemm_dims(len);
            let (m, nn, k) = (m as usize, nn as usize, k as usize);
            let pa = a as *const f64;
            let pb = b as *const f64;
            let pc = dst as *mut f64;
            for i in 0..m {
                let c_row = pc.add(i * nn);
                let a_row = pa.add(i * k);
                for kk in 0..k {
                    let aik = *a_row.add(kk);
                    let b_row = pb.add(kk * nn);
                    for j in 0..nn {
                        *c_row.add(j) += aik * *b_row.add(j);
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
        VEC_F32_GEMM => {
            let (m, nn, k) = decode_gemm_dims(len);
            let (m, nn, k) = (m as usize, nn as usize, k as usize);
            let pa = a as *const f32;
            let pb = b as *const f32;
            let pc = dst as *mut f32;
            for i in 0..m {
                let c_row = pc.add(i * nn);
                let a_row = pa.add(i * k);
                for kk in 0..k {
                    let aik = *a_row.add(kk);
                    let b_row = pb.add(kk * nn);
                    for j in 0..nn {
                        *c_row.add(j) += aik * *b_row.add(j);
                    }
                }
            }
        }
        _ => {}
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn exec_vec_op_avx2(a: u64, b: u64, dst: u64, len: u64, op: u64) {
    use std::arch::x86_64::*;

    let n = len as usize;
    match op {
        VEC_F64_ADD => {
            let pa = a as *const f64;
            let pb = b as *const f64;
            let pd = dst as *mut f64;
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
        VEC_F64_MUL => {
            let pa = a as *const f64;
            let pb = b as *const f64;
            let pd = dst as *mut f64;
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
        VEC_F64_AXPY => {
            let alpha = *(a as *const f64);
            let va = _mm256_set1_pd(alpha);
            let pb = b as *const f64;
            let pd = dst as *mut f64;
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
        VEC_F64_DOT => {
            let pa = a as *const f64;
            let pb = b as *const f64;
            let mut s0 = _mm256_setzero_pd();
            let mut s1 = _mm256_setzero_pd();
            let mut s2 = _mm256_setzero_pd();
            let mut s3 = _mm256_setzero_pd();
            let mut i = 0;
            while i + 16 <= n {
                s0 = _mm256_fmadd_pd(_mm256_loadu_pd(pa.add(i)), _mm256_loadu_pd(pb.add(i)), s0);
                s1 = _mm256_fmadd_pd(
                    _mm256_loadu_pd(pa.add(i + 4)),
                    _mm256_loadu_pd(pb.add(i + 4)),
                    s1,
                );
                s2 = _mm256_fmadd_pd(
                    _mm256_loadu_pd(pa.add(i + 8)),
                    _mm256_loadu_pd(pb.add(i + 8)),
                    s2,
                );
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
            *(dst as *mut f64) = total;
        }
        VEC_F64_SCALE => {
            let alpha = *(a as *const f64);
            let va = _mm256_set1_pd(alpha);
            let pb = b as *const f64;
            let pd = dst as *mut f64;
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
        VEC_F64_RELU => {
            let pa = a as *const f64;
            let pd = dst as *mut f64;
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
        VEC_F64_GEMM => {
            let (m, nn, k) = decode_gemm_dims(len);
            gemm_f64_avx2(
                a as *const f64,
                b as *const f64,
                dst as *mut f64,
                m as usize,
                nn as usize,
                k as usize,
            );
        }
        VEC_F32_AXPY => {
            let alpha = *(a as *const f32);
            let va = _mm256_set1_ps(alpha);
            let pb = b as *const f32;
            let pd = dst as *mut f32;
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
        VEC_F32_DOT => {
            let pa = a as *const f32;
            let pb = b as *const f32;
            let mut s0 = _mm256_setzero_ps();
            let mut s1 = _mm256_setzero_ps();
            let mut s2 = _mm256_setzero_ps();
            let mut s3 = _mm256_setzero_ps();
            let mut i = 0;
            while i + 32 <= n {
                s0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)), s0);
                s1 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(pa.add(i + 8)),
                    _mm256_loadu_ps(pb.add(i + 8)),
                    s1,
                );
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
            *(dst as *mut f32) = total;
        }
        VEC_F32_GEMM => {
            let (m, nn, k) = decode_gemm_dims(len);
            gemm_f32_avx2(
                a as *const f32,
                b as *const f32,
                dst as *mut f32,
                m as usize,
                nn as usize,
                k as usize,
            );
        }
        _ => {}
    }
}

/// Cache-blocked 4×12 AVX2+FMA `DGEMM`: `C[M×N] += A[M×K] * B[K×N]`.
/// Keeps 12 `ymm` accumulators (`4 rows × 12 f64 cols`) resident in registers across `K`
/// and packs L1-resident `KC × 12` panels of `B` for sustained dual-FMA throughput.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn gemm_f64_avx2(
    a: *const f64,
    b: *const f64,
    c: *mut f64,
    m: usize,
    n: usize,
    k: usize,
) {
    use std::arch::x86_64::*;

    const KC: usize = 64;
    const NC: usize = 96; // 8 panels of 12 cols
    const MC: usize = 64;

    let mut b_pack = [0.0f64; KC * 12];

    let mut k0 = 0;
    while k0 < k {
        let kb = (k - k0).min(KC);
        let mut j0 = 0;
        while j0 < n {
            let nb = (n - j0).min(NC);
            let mut j = j0;
            let j_end = j0 + nb;
            while j + 12 <= j_end {
                // Pack B[k0..k0+kb, j..j+12] contiguously into L1
                for kk in 0..kb {
                    let src = b.add((k0 + kk) * n + j);
                    let dst_p = b_pack.as_mut_ptr().add(kk * 12);
                    _mm256_storeu_pd(dst_p, _mm256_loadu_pd(src));
                    _mm256_storeu_pd(dst_p.add(4), _mm256_loadu_pd(src.add(4)));
                    _mm256_storeu_pd(dst_p.add(8), _mm256_loadu_pd(src.add(8)));
                }
                let mut i0 = 0;
                while i0 < m {
                    let mb = (m - i0).min(MC);
                    let mut i = i0;
                    let i_end = i0 + mb;
                    while i + 4 <= i_end {
                        let c0 = c.add(i * n + j);
                        let c1 = c.add((i + 1) * n + j);
                        let c2 = c.add((i + 2) * n + j);
                        let c3 = c.add((i + 3) * n + j);

                        let mut r00 = _mm256_loadu_pd(c0);
                        let mut r01 = _mm256_loadu_pd(c0.add(4));
                        let mut r02 = _mm256_loadu_pd(c0.add(8));
                        let mut r10 = _mm256_loadu_pd(c1);
                        let mut r11 = _mm256_loadu_pd(c1.add(4));
                        let mut r12 = _mm256_loadu_pd(c1.add(8));
                        let mut r20 = _mm256_loadu_pd(c2);
                        let mut r21 = _mm256_loadu_pd(c2.add(4));
                        let mut r22 = _mm256_loadu_pd(c2.add(8));
                        let mut r30 = _mm256_loadu_pd(c3);
                        let mut r31 = _mm256_loadu_pd(c3.add(4));
                        let mut r32 = _mm256_loadu_pd(c3.add(8));

                        let a0 = a.add(i * k + k0);
                        let a1 = a.add((i + 1) * k + k0);
                        let a2 = a.add((i + 2) * k + k0);
                        let a3 = a.add((i + 3) * k + k0);
                        let bp = b_pack.as_ptr();

                        for kk in 0..kb {
                            let b0 = _mm256_loadu_pd(bp.add(kk * 12));
                            let b1 = _mm256_loadu_pd(bp.add(kk * 12 + 4));
                            let b2 = _mm256_loadu_pd(bp.add(kk * 12 + 8));

                            let va0 = _mm256_broadcast_sd(&*a0.add(kk));
                            r00 = _mm256_fmadd_pd(va0, b0, r00);
                            r01 = _mm256_fmadd_pd(va0, b1, r01);
                            r02 = _mm256_fmadd_pd(va0, b2, r02);

                            let va1 = _mm256_broadcast_sd(&*a1.add(kk));
                            r10 = _mm256_fmadd_pd(va1, b0, r10);
                            r11 = _mm256_fmadd_pd(va1, b1, r11);
                            r12 = _mm256_fmadd_pd(va1, b2, r12);

                            let va2 = _mm256_broadcast_sd(&*a2.add(kk));
                            r20 = _mm256_fmadd_pd(va2, b0, r20);
                            r21 = _mm256_fmadd_pd(va2, b1, r21);
                            r22 = _mm256_fmadd_pd(va2, b2, r22);

                            let va3 = _mm256_broadcast_sd(&*a3.add(kk));
                            r30 = _mm256_fmadd_pd(va3, b0, r30);
                            r31 = _mm256_fmadd_pd(va3, b1, r31);
                            r32 = _mm256_fmadd_pd(va3, b2, r32);
                        }

                        _mm256_storeu_pd(c0, r00);
                        _mm256_storeu_pd(c0.add(4), r01);
                        _mm256_storeu_pd(c0.add(8), r02);
                        _mm256_storeu_pd(c1, r10);
                        _mm256_storeu_pd(c1.add(4), r11);
                        _mm256_storeu_pd(c1.add(8), r12);
                        _mm256_storeu_pd(c2, r20);
                        _mm256_storeu_pd(c2.add(4), r21);
                        _mm256_storeu_pd(c2.add(8), r22);
                        _mm256_storeu_pd(c3, r30);
                        _mm256_storeu_pd(c3.add(4), r31);
                        _mm256_storeu_pd(c3.add(8), r32);
                        i += 4;
                    }
                    // Tail rows (< 4)
                    while i < i_end {
                        let c0 = c.add(i * n + j);
                        let mut r00 = _mm256_loadu_pd(c0);
                        let mut r01 = _mm256_loadu_pd(c0.add(4));
                        let mut r02 = _mm256_loadu_pd(c0.add(8));
                        let a0 = a.add(i * k + k0);
                        let bp = b_pack.as_ptr();
                        for kk in 0..kb {
                            let va0 = _mm256_broadcast_sd(&*a0.add(kk));
                            r00 = _mm256_fmadd_pd(va0, _mm256_loadu_pd(bp.add(kk * 12)), r00);
                            r01 = _mm256_fmadd_pd(va0, _mm256_loadu_pd(bp.add(kk * 12 + 4)), r01);
                            r02 = _mm256_fmadd_pd(va0, _mm256_loadu_pd(bp.add(kk * 12 + 8)), r02);
                        }
                        _mm256_storeu_pd(c0, r00);
                        _mm256_storeu_pd(c0.add(4), r01);
                        _mm256_storeu_pd(c0.add(8), r02);
                        i += 1;
                    }
                    i0 += mb;
                }
                j += 12;
            }
            // Tail columns (< 12)
            if j < j_end {
                let rem = j_end - j;
                for i in 0..m {
                    let c_row = c.add(i * n + j);
                    let a_row = a.add(i * k + k0);
                    for kk in 0..kb {
                        let aik = *a_row.add(kk);
                        let b_row = b.add((k0 + kk) * n + j);
                        let mut jj = 0;
                        let va = _mm256_set1_pd(aik);
                        while jj + 4 <= rem {
                            let cur = _mm256_loadu_pd(c_row.add(jj));
                            let bv = _mm256_loadu_pd(b_row.add(jj));
                            _mm256_storeu_pd(c_row.add(jj), _mm256_fmadd_pd(va, bv, cur));
                            jj += 4;
                        }
                        while jj < rem {
                            *c_row.add(jj) = aik.mul_add(*b_row.add(jj), *c_row.add(jj));
                            jj += 1;
                        }
                    }
                }
            }
            j0 += nb;
        }
        k0 += kb;
    }
}

/// Cache-blocked 4×24 AVX2+FMA `SGEMM`: `C[M×N] += A[M×K] * B[K×N]`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn gemm_f32_avx2(
    a: *const f32,
    b: *const f32,
    c: *mut f32,
    m: usize,
    n: usize,
    k: usize,
) {
    use std::arch::x86_64::*;

    const KC: usize = 64;
    const NC: usize = 192;
    const MC: usize = 64;

    let mut b_pack = [0.0f32; KC * 24];

    let mut k0 = 0;
    while k0 < k {
        let kb = (k - k0).min(KC);
        let mut j0 = 0;
        while j0 < n {
            let nb = (n - j0).min(NC);
            let mut j = j0;
            let j_end = j0 + nb;
            while j + 24 <= j_end {
                for kk in 0..kb {
                    let src = b.add((k0 + kk) * n + j);
                    let dst_p = b_pack.as_mut_ptr().add(kk * 24);
                    _mm256_storeu_ps(dst_p, _mm256_loadu_ps(src));
                    _mm256_storeu_ps(dst_p.add(8), _mm256_loadu_ps(src.add(8)));
                    _mm256_storeu_ps(dst_p.add(16), _mm256_loadu_ps(src.add(16)));
                }
                let mut i0 = 0;
                while i0 < m {
                    let mb = (m - i0).min(MC);
                    let mut i = i0;
                    let i_end = i0 + mb;
                    while i + 4 <= i_end {
                        let c0 = c.add(i * n + j);
                        let c1 = c.add((i + 1) * n + j);
                        let c2 = c.add((i + 2) * n + j);
                        let c3 = c.add((i + 3) * n + j);

                        let mut r00 = _mm256_loadu_ps(c0);
                        let mut r01 = _mm256_loadu_ps(c0.add(8));
                        let mut r02 = _mm256_loadu_ps(c0.add(16));
                        let mut r10 = _mm256_loadu_ps(c1);
                        let mut r11 = _mm256_loadu_ps(c1.add(8));
                        let mut r12 = _mm256_loadu_ps(c1.add(16));
                        let mut r20 = _mm256_loadu_ps(c2);
                        let mut r21 = _mm256_loadu_ps(c2.add(8));
                        let mut r22 = _mm256_loadu_ps(c2.add(16));
                        let mut r30 = _mm256_loadu_ps(c3);
                        let mut r31 = _mm256_loadu_ps(c3.add(8));
                        let mut r32 = _mm256_loadu_ps(c3.add(16));

                        let a0 = a.add(i * k + k0);
                        let a1 = a.add((i + 1) * k + k0);
                        let a2 = a.add((i + 2) * k + k0);
                        let a3 = a.add((i + 3) * k + k0);
                        let bp = b_pack.as_ptr();

                        for kk in 0..kb {
                            let b0 = _mm256_loadu_ps(bp.add(kk * 24));
                            let b1 = _mm256_loadu_ps(bp.add(kk * 24 + 8));
                            let b2 = _mm256_loadu_ps(bp.add(kk * 24 + 16));

                            let va0 = _mm256_broadcast_ss(&*a0.add(kk));
                            r00 = _mm256_fmadd_ps(va0, b0, r00);
                            r01 = _mm256_fmadd_ps(va0, b1, r01);
                            r02 = _mm256_fmadd_ps(va0, b2, r02);

                            let va1 = _mm256_broadcast_ss(&*a1.add(kk));
                            r10 = _mm256_fmadd_ps(va1, b0, r10);
                            r11 = _mm256_fmadd_ps(va1, b1, r11);
                            r12 = _mm256_fmadd_ps(va1, b2, r12);

                            let va2 = _mm256_broadcast_ss(&*a2.add(kk));
                            r20 = _mm256_fmadd_ps(va2, b0, r20);
                            r21 = _mm256_fmadd_ps(va2, b1, r21);
                            r22 = _mm256_fmadd_ps(va2, b2, r22);

                            let va3 = _mm256_broadcast_ss(&*a3.add(kk));
                            r30 = _mm256_fmadd_ps(va3, b0, r30);
                            r31 = _mm256_fmadd_ps(va3, b1, r31);
                            r32 = _mm256_fmadd_ps(va3, b2, r32);
                        }

                        _mm256_storeu_ps(c0, r00);
                        _mm256_storeu_ps(c0.add(8), r01);
                        _mm256_storeu_ps(c0.add(16), r02);
                        _mm256_storeu_ps(c1, r10);
                        _mm256_storeu_ps(c1.add(8), r11);
                        _mm256_storeu_ps(c1.add(16), r12);
                        _mm256_storeu_ps(c2, r20);
                        _mm256_storeu_ps(c2.add(8), r21);
                        _mm256_storeu_ps(c2.add(16), r22);
                        _mm256_storeu_ps(c3, r30);
                        _mm256_storeu_ps(c3.add(8), r31);
                        _mm256_storeu_ps(c3.add(16), r32);
                        i += 4;
                    }
                    while i < i_end {
                        let c0 = c.add(i * n + j);
                        let mut r00 = _mm256_loadu_ps(c0);
                        let mut r01 = _mm256_loadu_ps(c0.add(8));
                        let mut r02 = _mm256_loadu_ps(c0.add(16));
                        let a0 = a.add(i * k + k0);
                        let bp = b_pack.as_ptr();
                        for kk in 0..kb {
                            let va0 = _mm256_broadcast_ss(&*a0.add(kk));
                            r00 = _mm256_fmadd_ps(va0, _mm256_loadu_ps(bp.add(kk * 24)), r00);
                            r01 = _mm256_fmadd_ps(va0, _mm256_loadu_ps(bp.add(kk * 24 + 8)), r01);
                            r02 = _mm256_fmadd_ps(va0, _mm256_loadu_ps(bp.add(kk * 24 + 16)), r02);
                        }
                        _mm256_storeu_ps(c0, r00);
                        _mm256_storeu_ps(c0.add(8), r01);
                        _mm256_storeu_ps(c0.add(16), r02);
                        i += 1;
                    }
                    i0 += mb;
                }
                j += 24;
            }
            if j < j_end {
                let rem = j_end - j;
                for i in 0..m {
                    let c_row = c.add(i * n + j);
                    let a_row = a.add(i * k + k0);
                    for kk in 0..kb {
                        let aik = *a_row.add(kk);
                        let b_row = b.add((k0 + kk) * n + j);
                        let mut jj = 0;
                        let va = _mm256_set1_ps(aik);
                        while jj + 8 <= rem {
                            let cur = _mm256_loadu_ps(c_row.add(jj));
                            let bv = _mm256_loadu_ps(b_row.add(jj));
                            _mm256_storeu_ps(c_row.add(jj), _mm256_fmadd_ps(va, bv, cur));
                            jj += 8;
                        }
                        while jj < rem {
                            *c_row.add(jj) = aik.mul_add(*b_row.add(jj), *c_row.add(jj));
                            jj += 1;
                        }
                    }
                }
            }
            j0 += nb;
        }
        k0 += kb;
    }
}
