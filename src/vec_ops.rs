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
                    _mm256_storeu_pd(
                        pd.add(off),
                        _mm256_max_pd(zero, _mm256_loadu_pd(pa.add(off))),
                    );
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
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn pack_a_f64(a: *const f64, lda: usize, mb: usize, kb: usize, mut dst: *mut f64) {
    let mut i = 0;
    while i + 6 <= mb {
        let a0 = a.add(i * lda);
        let a1 = a.add((i + 1) * lda);
        let a2 = a.add((i + 2) * lda);
        let a3 = a.add((i + 3) * lda);
        let a4 = a.add((i + 4) * lda);
        let a5 = a.add((i + 5) * lda);
        let mut kk = 0;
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

/// Pack `B[0..kb, 0..nb]` (row-major stride `ldb`) into contiguous `NR=8` micro-panels:
/// panel `p` holds `kb * 8` doubles (32B aligned for `_mm256_load_pd`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn pack_b_f64(b: *const f64, ldb: usize, kb: usize, nb: usize, mut dst: *mut f64) {
    use std::arch::x86_64::*;
    let mut j = 0;
    while j + 8 <= nb {
        let mut kk = 0;
        while kk < kb {
            let src = b.add(kk * ldb + j);
            _mm256_store_pd(dst, _mm256_loadu_pd(src));
            _mm256_store_pd(dst.add(4), _mm256_loadu_pd(src.add(4)));
            dst = dst.add(8);
            kk += 1;
        }
        j += 8;
    }
    if j < nb {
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

/// 6×8 AVX2+FMA `f64` micro-kernel: 12 `ymm` accumulators, 4× K-unroll, software prefetch.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn microkernel_6x8_f64(
    kb: usize,
    mut ap: *const f64,
    mut bp: *const f64,
    c: *mut f64,
    ldc: usize,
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

    if mr_rem == 6 && nr_rem == 8 {
        let r0 = c;
        let r1 = c.add(ldc);
        let r2 = c.add(2 * ldc);
        let r3 = c.add(3 * ldc);
        let r4 = c.add(4 * ldc);
        let r5 = c.add(5 * ldc);
        _mm256_storeu_pd(r0, _mm256_add_pd(_mm256_loadu_pd(r0), c00));
        _mm256_storeu_pd(r0.add(4), _mm256_add_pd(_mm256_loadu_pd(r0.add(4)), c01));
        _mm256_storeu_pd(r1, _mm256_add_pd(_mm256_loadu_pd(r1), c10));
        _mm256_storeu_pd(r1.add(4), _mm256_add_pd(_mm256_loadu_pd(r1.add(4)), c11));
        _mm256_storeu_pd(r2, _mm256_add_pd(_mm256_loadu_pd(r2), c20));
        _mm256_storeu_pd(r2.add(4), _mm256_add_pd(_mm256_loadu_pd(r2.add(4)), c21));
        _mm256_storeu_pd(r3, _mm256_add_pd(_mm256_loadu_pd(r3), c30));
        _mm256_storeu_pd(r3.add(4), _mm256_add_pd(_mm256_loadu_pd(r3.add(4)), c31));
        _mm256_storeu_pd(r4, _mm256_add_pd(_mm256_loadu_pd(r4), c40));
        _mm256_storeu_pd(r4.add(4), _mm256_add_pd(_mm256_loadu_pd(r4.add(4)), c41));
        _mm256_storeu_pd(r5, _mm256_add_pd(_mm256_loadu_pd(r5), c50));
        _mm256_storeu_pd(r5.add(4), _mm256_add_pd(_mm256_loadu_pd(r5.add(4)), c51));
    } else {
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
            let crow = c.add(r * ldc);
            let trow = tp.add(r * 8);
            for col in 0..nr_rem {
                *crow.add(col) += *trow.add(col);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
use std::cell::RefCell;

#[cfg(target_arch = "x86_64")]
thread_local! {
    static SCRATCH_F64_A: RefCell<Vec<Align64F64>> = const { RefCell::new(Vec::new()) };
    static SCRATCH_F64_B: RefCell<Vec<Align64F64>> = const { RefCell::new(Vec::new()) };
    static SCRATCH_F32_A: RefCell<Vec<Align64F32>> = const { RefCell::new(Vec::new()) };
    static SCRATCH_F32_B: RefCell<Vec<Align64F32>> = const { RefCell::new(Vec::new()) };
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

/// Fast 4-row-unrolled AVX2+FMA `y += A * x` (`n == 1` GEMM fast path).
/// Shares every `x` vector load across 4 rows of `A` (4x lower L1 traffic, 8 independent FMA chains).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn gemv_f64_avx2(a: *const f64, x: *const f64, y: *mut f64, m: usize, k: usize) {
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
        *y.add(i) += t0;
        *y.add(i + 1) += t1;
        *y.add(i + 2) += t2;
        *y.add(i + 3) += t3;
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
        *y.add(i) += t0;
        i += 1;
    }
}

/// Fast 4-row-unrolled AVX2+FMA `f32` `y += A * x` (`n == 1` GEMM fast path).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn gemv_f32_avx2(a: *const f32, x: *const f32, y: *mut f32, m: usize, k: usize) {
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
        *y.add(i) += t0;
        *y.add(i + 1) += t1;
        *y.add(i + 2) += t2;
        *y.add(i + 3) += t3;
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
        *y.add(i) += t0;
        i += 1;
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
) {
    if m == 0 || n == 0 || k == 0 {
        return;
    }
    if n == 1 {
        gemv_f64_avx2(a, b, c, m, k);
        return;
    }
    const MR: usize = 6;
    const NR: usize = 8;
    const MC: usize = 72;  // 12 * MR  -> 72 * 256 * 8 = 144 KiB (L2)
    const KC: usize = 256; // 256 * 8 * 8 = 16 KiB (L1d)
    const NC: usize = 256; // 32 * NR  -> 256 * 256 * 8 = 512 KiB (L3)

    let a_chunks = (MC * KC + 7) / 8;
    let b_chunks = (KC * NC + 7) / 8;
    SCRATCH_F64_A.with(|a_cell| {
        SCRATCH_F64_B.with(|b_cell| {
            let mut a_pack = a_cell.borrow_mut();
            let mut b_pack = b_cell.borrow_mut();
            if a_pack.len() < a_chunks {
                a_pack.resize(a_chunks, Align64F64([0.0; 8]));
            }
            if b_pack.len() < b_chunks {
                b_pack.resize(b_chunks, Align64F64([0.0; 8]));
            }
            let ap_base = a_pack.as_mut_ptr() as *mut f64;
            let bp_base = b_pack.as_mut_ptr() as *mut f64;

            let mut jc = 0;
            while jc < n {
                let nb = (n - jc).min(NC);
                let mut pc = 0;
                while pc < k {
                    let kb = (k - pc).min(KC);
                    pack_b_f64(b.add(pc * n + jc), n, kb, nb, bp_base);

                    let mut ic = 0;
                    while ic < m {
                        let mb = (m - ic).min(MC);
                        pack_a_f64(a.add(ic * k + pc), k, mb, kb, ap_base);

                        let mut jr = 0;
                        let mut b_panel_idx = 0usize;
                        while jr < nb {
                            let nr_rem = (nb - jr).min(NR);
                            let bp = bp_base.add(b_panel_idx * kb * NR);
                            let mut ir = 0;
                            let mut a_panel_idx = 0usize;
                            while ir < mb {
                                let mr_rem = (mb - ir).min(MR);
                                let ap = ap_base.add(a_panel_idx * kb * MR);
                                microkernel_6x8_f64(
                                    kb,
                                    ap,
                                    bp,
                                    c.add((ic + ir) * n + jc + jr),
                                    n,
                                    mr_rem,
                                    nr_rem,
                                );
                                ir += MR;
                                a_panel_idx += 1;
                            }
                            jr += NR;
                            b_panel_idx += 1;
                        }
                        ic += MC;
                    }
                    pc += KC;
                }
                jc += NC;
            }
        });
    });
}

/// Pack `A[0..mb, 0..kb]` (f32, row-major stride `lda`) into contiguous `MR=6` interleaved panels.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn pack_a_f32(a: *const f32, lda: usize, mb: usize, kb: usize, mut dst: *mut f32) {
    let mut i = 0;
    while i + 6 <= mb {
        let a0 = a.add(i * lda);
        let a1 = a.add((i + 1) * lda);
        let a2 = a.add((i + 2) * lda);
        let a3 = a.add((i + 3) * lda);
        let a4 = a.add((i + 4) * lda);
        let a5 = a.add((i + 5) * lda);
        let mut kk = 0;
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

/// Pack `B[0..kb, 0..nb]` (f32, row-major stride `ldb`) into contiguous `NR=16` panels (64B aligned).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn pack_b_f32(b: *const f32, ldb: usize, kb: usize, nb: usize, mut dst: *mut f32) {
    use std::arch::x86_64::*;
    let mut j = 0;
    while j + 16 <= nb {
        let mut kk = 0;
        while kk < kb {
            let src = b.add(kk * ldb + j);
            _mm256_store_ps(dst, _mm256_loadu_ps(src));
            _mm256_store_ps(dst.add(8), _mm256_loadu_ps(src.add(8)));
            dst = dst.add(16);
            kk += 1;
        }
        j += 16;
    }
    if j < nb {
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

/// 6×16 AVX2+FMA `f32` micro-kernel: 12 `ymm` accumulators (96 f32s), 4× K-unroll, software prefetch.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn microkernel_6x16_f32(
    kb: usize,
    mut ap: *const f32,
    mut bp: *const f32,
    c: *mut f32,
    ldc: usize,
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

    if mr_rem == 6 && nr_rem == 16 {
        let r0 = c;
        let r1 = c.add(ldc);
        let r2 = c.add(2 * ldc);
        let r3 = c.add(3 * ldc);
        let r4 = c.add(4 * ldc);
        let r5 = c.add(5 * ldc);
        _mm256_storeu_ps(r0, _mm256_add_ps(_mm256_loadu_ps(r0), c00));
        _mm256_storeu_ps(r0.add(8), _mm256_add_ps(_mm256_loadu_ps(r0.add(8)), c01));
        _mm256_storeu_ps(r1, _mm256_add_ps(_mm256_loadu_ps(r1), c10));
        _mm256_storeu_ps(r1.add(8), _mm256_add_ps(_mm256_loadu_ps(r1.add(8)), c11));
        _mm256_storeu_ps(r2, _mm256_add_ps(_mm256_loadu_ps(r2), c20));
        _mm256_storeu_ps(r2.add(8), _mm256_add_ps(_mm256_loadu_ps(r2.add(8)), c21));
        _mm256_storeu_ps(r3, _mm256_add_ps(_mm256_loadu_ps(r3), c30));
        _mm256_storeu_ps(r3.add(8), _mm256_add_ps(_mm256_loadu_ps(r3.add(8)), c31));
        _mm256_storeu_ps(r4, _mm256_add_ps(_mm256_loadu_ps(r4), c40));
        _mm256_storeu_ps(r4.add(8), _mm256_add_ps(_mm256_loadu_ps(r4.add(8)), c41));
        _mm256_storeu_ps(r5, _mm256_add_ps(_mm256_loadu_ps(r5), c50));
        _mm256_storeu_ps(r5.add(8), _mm256_add_ps(_mm256_loadu_ps(r5.add(8)), c51));
    } else {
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
            let crow = c.add(r * ldc);
            let trow = tp.add(r * 16);
            for col in 0..nr_rem {
                *crow.add(col) += *trow.add(col);
            }
        }
    }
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
) {
    if m == 0 || n == 0 || k == 0 {
        return;
    }
    if n == 1 {
        gemv_f32_avx2(a, b, c, m, k);
        return;
    }
    const MR: usize = 6;
    const NR: usize = 16;
    const MC: usize = 96;  // 16 * MR -> 96 * 256 * 4 = 96 KiB (L2)
    const KC: usize = 256; // 256 * 16 * 4 = 16 KiB (L1d)
    const NC: usize = 512; // 32 * NR -> 512 * 256 * 4 = 512 KiB (L3)

    let a_chunks = (MC * KC + 15) / 16;
    let b_chunks = (KC * NC + 15) / 16;
    SCRATCH_F32_A.with(|a_cell| {
        SCRATCH_F32_B.with(|b_cell| {
            let mut a_pack = a_cell.borrow_mut();
            let mut b_pack = b_cell.borrow_mut();
            if a_pack.len() < a_chunks {
                a_pack.resize(a_chunks, Align64F32([0.0; 16]));
            }
            if b_pack.len() < b_chunks {
                b_pack.resize(b_chunks, Align64F32([0.0; 16]));
            }
            let ap_base = a_pack.as_mut_ptr() as *mut f32;
            let bp_base = b_pack.as_mut_ptr() as *mut f32;

            let mut jc = 0;
            while jc < n {
                let nb = (n - jc).min(NC);
                let mut pc = 0;
                while pc < k {
                    let kb = (k - pc).min(KC);
                    pack_b_f32(b.add(pc * n + jc), n, kb, nb, bp_base);

                    let mut ic = 0;
                    while ic < m {
                        let mb = (m - ic).min(MC);
                        pack_a_f32(a.add(ic * k + pc), k, mb, kb, ap_base);

                        let mut jr = 0;
                        let mut b_panel_idx = 0usize;
                        while jr < nb {
                            let nr_rem = (nb - jr).min(NR);
                            let bp = bp_base.add(b_panel_idx * kb * NR);
                            let mut ir = 0;
                            let mut a_panel_idx = 0usize;
                            while ir < mb {
                                let mr_rem = (mb - ir).min(MR);
                                let ap = ap_base.add(a_panel_idx * kb * MR);
                                microkernel_6x16_f32(
                                    kb,
                                    ap,
                                    bp,
                                    c.add((ic + ir) * n + jc + jr),
                                    n,
                                    mr_rem,
                                    nr_rem,
                                );
                                ir += MR;
                                a_panel_idx += 1;
                            }
                            jr += NR;
                            b_panel_idx += 1;
                        }
                        ic += MC;
                    }
                    pc += KC;
                }
                jc += NC;
            }
        });
    });
}
