//! Quantized GGUF Matrix-Vector / Matrix-Matrix (`QMATMUL`), Row Dequantization (`QDEQUANT_ROW`),
//! `F16`/`BF16` Conversion, and `SiLU`/`Sigmoid` Vector Primitives for Variant (`PRIM_VEC` / `V`).
//!
//! Supports all GGML tensor types used by `Qwen3.8-27B-UD-Q4_K_M` and `Qwen3.5-*`:
//!   - `0`  (`F32`),  `1`  (`F16`),  `2`  (`Q4_0`), `8`  (`Q8_0`),
//!   - `11` (`Q3_K`), `12` (`Q4_K`), `13` (`Q5_K`), `14` (`Q6_K`),
//!   - `20` (`IQ4_NL`), `21` (`IQ3_S`), `23` (`IQ4_XS`), `30` (`BF16`).
//!
//! Op encoding for `V` `( a, b, dst, len_or_packed, op -- )`:
//!   - `22`: `VEC_F32_SILU`    — `dst[i] = a[i] / (1 + exp(-a[i]))`
//!   - `23`: `VEC_F32_TO_F16`  — `dst_u16[i] = f32_to_f16(a_f32[i])`
//!   - `24`: `VEC_F16_TO_F32`  — `dst_f32[i] = f16_to_f32(a_u16[i])`
//!   - `25`: `VEC_F32_SIGMOID` — `dst[i] = 1 / (1 + exp(-a[i]))`
//!   - `0x100 | (ggml_type & 0x3F) | (w_bytes << 16)`: `VEC_QMATMUL`
//!       Computes `C[M x N] = A[M x K] @ W_q[N x K]^T` (`a = A_f32`, `b = W_q`, `dst = C_f32`,
//!       `len = pack_dims(M, N, K)`). If `w_bytes > 0`, enforces `N * row_bytes(ggml_type, K) <= w_bytes`.
//!   - `0x200 | (ggml_type & 0x3F) | (w_bytes << 16)`: `VEC_QDEQUANT_ROW`
//!       Dequantizes 1 row of `len = K` elements from `a = W_q_row` into `dst = out_f32[0..K]`.

#![allow(unsafe_op_in_unsafe_fn)]

use variant_core::guard::decode_gemm_dims;

pub const VEC_F32_SILU: u64 = 22;
pub const VEC_F32_TO_F16: u64 = 23;
pub const VEC_F16_TO_F32: u64 = 24;
pub const VEC_F32_SIGMOID: u64 = 25;

pub const VEC_QMATMUL_TAG: u64 = 0x100;
pub const VEC_QDEQUANT_ROW_TAG: u64 = 0x200;

pub const GGML_TYPE_F32: u64 = 0;
pub const GGML_TYPE_F16: u64 = 1;
pub const GGML_TYPE_Q4_0: u64 = 2;
pub const GGML_TYPE_Q8_0: u64 = 8;
pub const GGML_TYPE_Q3_K: u64 = 11;
pub const GGML_TYPE_Q4_K: u64 = 12;
pub const GGML_TYPE_Q5_K: u64 = 13;
pub const GGML_TYPE_Q6_K: u64 = 14;
pub const GGML_TYPE_IQ4_NL: u64 = 20;
pub const GGML_TYPE_IQ3_S: u64 = 21;
pub const GGML_TYPE_IQ4_XS: u64 = 23;
pub const GGML_TYPE_BF16: u64 = 30;

/// Returns `(elements_per_block, bytes_per_block)` for supported GGML tensor types.
#[inline]
pub const fn ggml_block_info(ty: u64) -> Option<(usize, usize)> {
    match ty {
        GGML_TYPE_F32 => Some((1, 4)),
        GGML_TYPE_F16 | GGML_TYPE_BF16 => Some((1, 2)),
        GGML_TYPE_Q4_0 => Some((32, 18)),
        GGML_TYPE_Q8_0 => Some((32, 34)),
        GGML_TYPE_Q3_K => Some((256, 110)),
        GGML_TYPE_Q4_K => Some((256, 144)),
        GGML_TYPE_Q5_K => Some((256, 176)),
        GGML_TYPE_Q6_K => Some((256, 210)),
        GGML_TYPE_IQ4_NL => Some((32, 18)),
        GGML_TYPE_IQ3_S => Some((256, 110)),
        GGML_TYPE_IQ4_XS => Some((256, 136)),
        _ => None,
    }
}

/// Exact byte length of one row of `k` elements in format `ty`.
#[inline]
pub const fn ggml_row_bytes(ty: u64, k: usize) -> Option<usize> {
    let Some((blk_elems, blk_bytes)) = ggml_block_info(ty) else {
        return None;
    };
    if k % blk_elems != 0 {
        return None;
    }
    (k / blk_elems).checked_mul(blk_bytes)
}

#[inline]
pub const fn is_ext_vec_op(op: u64) -> bool {
    if matches!(op, VEC_F32_SILU | VEC_F32_TO_F16 | VEC_F16_TO_F32 | VEC_F32_SIGMOID) {
        return true;
    }
    let tag = op & 0xFF00;
    let ty = op & 0x3F;
    (tag == VEC_QMATMUL_TAG || tag == VEC_QDEQUANT_ROW_TAG) && ggml_block_info(ty).is_some()
}

/// Exact non-linear 4-bit lookup table (`kvalues_iq4nl` from `ggml-common.h`).
pub const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// Exact 512-entry `iq3s_grid` lookup table from `ggml-common.h`.
pub const IQ3S_GRID: [u32; 512] = [
    0x01010101, 0x01010103, 0x01010105, 0x0101010b, 0x0101010f, 0x01010301, 0x01010303, 0x01010305,
    0x01010309, 0x0101030d, 0x01010501, 0x01010503, 0x0101050b, 0x01010707, 0x01010901, 0x01010905,
    0x0101090b, 0x0101090f, 0x01010b03, 0x01010b07, 0x01010d01, 0x01010d05, 0x01010f03, 0x01010f09,
    0x01010f0f, 0x01030101, 0x01030103, 0x01030105, 0x01030109, 0x01030301, 0x01030303, 0x0103030b,
    0x01030501, 0x01030507, 0x0103050f, 0x01030703, 0x0103070b, 0x01030909, 0x01030d03, 0x01030d0b,
    0x01030f05, 0x01050101, 0x01050103, 0x0105010b, 0x0105010f, 0x01050301, 0x01050307, 0x0105030d,
    0x01050503, 0x0105050b, 0x01050701, 0x01050709, 0x01050905, 0x0105090b, 0x0105090f, 0x01050b03,
    0x01050b07, 0x01050f01, 0x01050f07, 0x01070107, 0x01070303, 0x0107030b, 0x01070501, 0x01070505,
    0x01070703, 0x01070707, 0x0107070d, 0x01070909, 0x01070b01, 0x01070b05, 0x01070d0f, 0x01070f03,
    0x01070f0b, 0x01090101, 0x01090307, 0x0109030f, 0x01090503, 0x01090509, 0x01090705, 0x01090901,
    0x01090907, 0x01090b03, 0x01090f01, 0x010b0105, 0x010b0109, 0x010b0501, 0x010b0505, 0x010b050d,
    0x010b0707, 0x010b0903, 0x010b090b, 0x010b090f, 0x010b0d0d, 0x010b0f07, 0x010d010d, 0x010d0303,
    0x010d0307, 0x010d0703, 0x010d0b05, 0x010d0f03, 0x010f0101, 0x010f0105, 0x010f0109, 0x010f0501,
    0x010f0505, 0x010f050d, 0x010f0707, 0x010f0b01, 0x010f0b09, 0x03010101, 0x03010103, 0x03010105,
    0x03010109, 0x03010301, 0x03010303, 0x03010307, 0x0301030b, 0x0301030f, 0x03010501, 0x03010505,
    0x03010703, 0x03010709, 0x0301070d, 0x03010b09, 0x03010b0d, 0x03010d03, 0x03010f05, 0x03030101,
    0x03030103, 0x03030107, 0x0303010d, 0x03030301, 0x03030309, 0x03030503, 0x03030701, 0x03030707,
    0x03030903, 0x03030b01, 0x03030b05, 0x03030f01, 0x03030f0d, 0x03050101, 0x03050305, 0x0305030b,
    0x0305030f, 0x03050501, 0x03050509, 0x03050705, 0x03050901, 0x03050907, 0x03050b0b, 0x03050d01,
    0x03050f05, 0x03070103, 0x03070109, 0x0307010f, 0x03070301, 0x03070307, 0x03070503, 0x0307050f,
    0x03070701, 0x03070709, 0x03070903, 0x03070d05, 0x03070f01, 0x03090107, 0x0309010b, 0x03090305,
    0x03090309, 0x03090703, 0x03090707, 0x03090905, 0x0309090d, 0x03090b01, 0x03090b09, 0x030b0103,
    0x030b0301, 0x030b0307, 0x030b0503, 0x030b0701, 0x030b0705, 0x030b0b03, 0x030d0501, 0x030d0509,
    0x030d050f, 0x030d0909, 0x030d090d, 0x030f0103, 0x030f0107, 0x030f0301, 0x030f0305, 0x030f0503,
    0x030f070b, 0x030f0903, 0x030f0d05, 0x030f0f01, 0x05010101, 0x05010103, 0x05010107, 0x0501010b,
    0x0501010f, 0x05010301, 0x05010305, 0x05010309, 0x0501030d, 0x05010503, 0x05010507, 0x0501050f,
    0x05010701, 0x05010705, 0x05010903, 0x05010907, 0x0501090b, 0x05010b01, 0x05010b05, 0x05010d0f,
    0x05010f01, 0x05010f07, 0x05010f0b, 0x05030101, 0x05030105, 0x05030301, 0x05030307, 0x0503030f,
    0x05030505, 0x0503050b, 0x05030703, 0x05030709, 0x05030905, 0x05030b03, 0x05050103, 0x05050109,
    0x0505010f, 0x05050503, 0x05050507, 0x05050701, 0x0505070f, 0x05050903, 0x05050b07, 0x05050b0f,
    0x05050f03, 0x05050f09, 0x05070101, 0x05070105, 0x0507010b, 0x05070303, 0x05070505, 0x05070509,
    0x05070703, 0x05070707, 0x05070905, 0x05070b01, 0x05070d0d, 0x05090103, 0x0509010f, 0x05090501,
    0x05090507, 0x05090705, 0x0509070b, 0x05090903, 0x05090f05, 0x05090f0b, 0x050b0109, 0x050b0303,
    0x050b0505, 0x050b070f, 0x050b0901, 0x050b0b07, 0x050b0f01, 0x050d0101, 0x050d0105, 0x050d010f,
    0x050d0503, 0x050d0b0b, 0x050d0d03, 0x050f010b, 0x050f0303, 0x050f050d, 0x050f0701, 0x050f0907,
    0x050f0b01, 0x07010105, 0x07010303, 0x07010307, 0x0701030b, 0x0701030f, 0x07010505, 0x07010703,
    0x07010707, 0x0701070b, 0x07010905, 0x07010909, 0x0701090f, 0x07010b03, 0x07010d07, 0x07010f03,
    0x07030103, 0x07030107, 0x0703010b, 0x07030309, 0x07030503, 0x07030507, 0x07030901, 0x07030d01,
    0x07030f05, 0x07030f0d, 0x07050101, 0x07050305, 0x07050501, 0x07050705, 0x07050709, 0x07050b01,
    0x07070103, 0x07070301, 0x07070309, 0x07070503, 0x07070507, 0x0707050f, 0x07070701, 0x07070903,
    0x07070907, 0x0707090f, 0x07070b0b, 0x07070f07, 0x07090107, 0x07090303, 0x0709030d, 0x07090505,
    0x07090703, 0x07090b05, 0x07090d01, 0x07090d09, 0x070b0103, 0x070b0301, 0x070b0305, 0x070b050b,
    0x070b0705, 0x070b0909, 0x070b0b0d, 0x070b0f07, 0x070d030d, 0x070d0903, 0x070f0103, 0x070f0107,
    0x070f0501, 0x070f0505, 0x070f070b, 0x09010101, 0x09010109, 0x09010305, 0x09010501, 0x09010509,
    0x0901050f, 0x09010705, 0x09010903, 0x09010b01, 0x09010f01, 0x09030105, 0x0903010f, 0x09030303,
    0x09030307, 0x09030505, 0x09030701, 0x0903070b, 0x09030907, 0x09030b03, 0x09030b0b, 0x09050103,
    0x09050107, 0x09050301, 0x0905030b, 0x09050503, 0x09050707, 0x09050901, 0x09050b0f, 0x09050d05,
    0x09050f01, 0x09070109, 0x09070303, 0x09070307, 0x09070501, 0x09070505, 0x09070703, 0x0907070b,
    0x09090101, 0x09090105, 0x09090509, 0x0909070f, 0x09090901, 0x09090f03, 0x090b010b, 0x090b010f,
    0x090b0503, 0x090b0d05, 0x090d0307, 0x090d0709, 0x090d0d01, 0x090f0301, 0x090f030b, 0x090f0701,
    0x090f0907, 0x090f0b03, 0x0b010105, 0x0b010301, 0x0b010309, 0x0b010505, 0x0b010901, 0x0b010909,
    0x0b01090f, 0x0b010b05, 0x0b010d0d, 0x0b010f09, 0x0b030103, 0x0b030107, 0x0b03010b, 0x0b030305,
    0x0b030503, 0x0b030705, 0x0b030f05, 0x0b050101, 0x0b050303, 0x0b050507, 0x0b050701, 0x0b05070d,
    0x0b050b07, 0x0b070105, 0x0b07010f, 0x0b070301, 0x0b07050f, 0x0b070909, 0x0b070b03, 0x0b070d0b,
    0x0b070f07, 0x0b090103, 0x0b090109, 0x0b090501, 0x0b090705, 0x0b09090d, 0x0b0b0305, 0x0b0b050d,
    0x0b0b0b03, 0x0b0b0b07, 0x0b0d0905, 0x0b0f0105, 0x0b0f0109, 0x0b0f0505, 0x0d010303, 0x0d010307,
    0x0d01030b, 0x0d010703, 0x0d010707, 0x0d010d01, 0x0d030101, 0x0d030501, 0x0d03050f, 0x0d030d09,
    0x0d050305, 0x0d050709, 0x0d050905, 0x0d050b0b, 0x0d050d05, 0x0d050f01, 0x0d070101, 0x0d070309,
    0x0d070503, 0x0d070901, 0x0d09050b, 0x0d090907, 0x0d090d05, 0x0d0b0101, 0x0d0b0107, 0x0d0b0709,
    0x0d0b0d01, 0x0d0d010b, 0x0d0d0901, 0x0d0f0303, 0x0d0f0307, 0x0f010101, 0x0f010109, 0x0f01010f,
    0x0f010501, 0x0f010505, 0x0f01070d, 0x0f010901, 0x0f010b09, 0x0f010d05, 0x0f030105, 0x0f030303,
    0x0f030509, 0x0f030907, 0x0f03090b, 0x0f050103, 0x0f050109, 0x0f050301, 0x0f05030d, 0x0f050503,
    0x0f050701, 0x0f050b03, 0x0f070105, 0x0f070705, 0x0f07070b, 0x0f070b07, 0x0f090103, 0x0f09010b,
    0x0f090307, 0x0f090501, 0x0f090b01, 0x0f0b0505, 0x0f0b0905, 0x0f0d0105, 0x0f0d0703, 0x0f0f0101,
];

// ============================================================================
// Exact IEEE-754 Half-Precision (f16) & BF16 Conversions
// ============================================================================

#[inline(always)]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = (h >> 10) & 0x1F;
    let mant = (h & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal f16
        let mut m = mant;
        let mut e: i32 = -14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        let bits = sign | (((e + 127) as u32) << 23) | (m << 13);
        f32::from_bits(bits)
    } else if exp == 31 {
        let bits = sign | 0x7F80_0000 | (mant << 13);
        f32::from_bits(bits)
    } else {
        let bits = sign | (((exp as u32) + 112) << 23) | (mant << 13);
        f32::from_bits(bits)
    }
}

#[inline(always)]
pub fn f32_to_f16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 255 {
        if mant != 0 {
            return sign | 0x7E00 | ((mant >> 13) as u16);
        }
        return sign | 0x7C00;
    }
    let new_exp = exp - 112;
    if new_exp >= 31 {
        return sign | 0x7C00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (1 - new_exp);
        let round = (m + 0x0000_1000 + ((m >> 13) & 1)) >> 13;
        return sign | (round as u16);
    }
    let round_bits = mant + 0x0000_0FFF + ((mant >> 13) & 1);
    if (round_bits & 0x0080_0000) != 0 {
        let ne = new_exp + 1;
        if ne >= 31 {
            return sign | 0x7C00;
        }
        return sign | ((ne as u16) << 10);
    }
    sign | ((new_exp as u16) << 10) | ((round_bits >> 13) as u16)
}

#[inline(always)]
pub fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

#[inline(always)]
unsafe fn read_u16_le(p: *const u8) -> u16 {
    u16::from_le_bytes([*p, *p.add(1)])
}

#[inline(always)]
unsafe fn read_u32_le(p: *const u8) -> u32 {
    u32::from_le_bytes([*p, *p.add(1), *p.add(2), *p.add(3)])
}

#[inline(always)]
fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

// ============================================================================
// Exact Scalar Dequantization (`dequantize_row`) for All 12 GGML Types
// ============================================================================

pub unsafe fn dequantize_row(ty: u64, src: *const u8, dst: *mut f32, k: usize) {
    match ty {
        GGML_TYPE_F32 => {
            std::ptr::copy_nonoverlapping(src as *const f32, dst, k);
        }
        GGML_TYPE_F16 => {
            #[cfg(target_arch = "x86_64")]
            if std::is_x86_feature_detected!("f16c") && std::is_x86_feature_detected!("avx2") {
                f16_to_f32_avx2(src as *const u16, dst, k);
                return;
            }
            let p = src as *const u16;
            for i in 0..k {
                *dst.add(i) = f16_to_f32(u16::from_le(*p.add(i)));
            }
        }
        GGML_TYPE_BF16 => {
            let p = src as *const u16;
            for i in 0..k {
                *dst.add(i) = bf16_to_f32(u16::from_le(*p.add(i)));
            }
        }
        GGML_TYPE_Q4_0 => {
            let nb = k / 32;
            for i in 0..nb {
                let blk = src.add(i * 18);
                let d = f16_to_f32(read_u16_le(blk));
                let qs = blk.add(2);
                let y = dst.add(i * 32);
                for j in 0..16 {
                    let v = *qs.add(j);
                    let x0 = ((v & 0x0F) as i32) - 8;
                    let x1 = ((v >> 4) as i32) - 8;
                    *y.add(j) = (x0 as f32) * d;
                    *y.add(j + 16) = (x1 as f32) * d;
                }
            }
        }
        GGML_TYPE_Q8_0 => {
            let nb = k / 32;
            for i in 0..nb {
                let blk = src.add(i * 34);
                let d = f16_to_f32(read_u16_le(blk));
                let qs = blk.add(2) as *const i8;
                let y = dst.add(i * 32);
                for j in 0..32 {
                    *y.add(j) = (*qs.add(j) as f32) * d;
                }
            }
        }
        GGML_TYPE_Q3_K => {
            // block_q3_K: hmask[32] (0..32), qs[64] (32..96), scales[12] (96..108), d (108..110)
            let nb = k / 256;
            const KMASK1: u32 = 0x0303_0303;
            const KMASK2: u32 = 0x0F0F_0F0F;
            for i in 0..nb {
                let blk = src.add(i * 110);
                let hm = blk;
                let mut q = blk.add(32);
                let d_all = f16_to_f32(read_u16_le(blk.add(108)));
                let s0 = read_u32_le(blk.add(96));
                let s1 = read_u32_le(blk.add(100));
                let tmp = read_u32_le(blk.add(104));
                let aux = [
                    (s0 & KMASK2) | (((tmp >> 0) & KMASK1) << 4),
                    (s1 & KMASK2) | (((tmp >> 2) & KMASK1) << 4),
                    ((s0 >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4),
                    ((s1 >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4),
                ];
                let mut scales = [0i8; 16];
                for w in 0..4 {
                    let bs = aux[w].to_le_bytes();
                    for b in 0..4 {
                        scales[w * 4 + b] = bs[b] as i8;
                    }
                }
                let mut y = dst.add(i * 256);
                let mut is = 0usize;
                let mut m: u8 = 1;
                for _n in 0..2 {
                    let mut shift = 0u32;
                    for _j in 0..4 {
                        let dl0 = d_all * ((scales[is] as i32 - 32) as f32);
                        is += 1;
                        for l in 0..16 {
                            let qv = ((*q.add(l) >> shift) & 3) as i32
                                - if (*hm.add(l) & m) != 0 { 0 } else { 4 };
                            *y = dl0 * (qv as f32);
                            y = y.add(1);
                        }
                        let dl1 = d_all * ((scales[is] as i32 - 32) as f32);
                        is += 1;
                        for l in 0..16 {
                            let qv = ((*q.add(l + 16) >> shift) & 3) as i32
                                - if (*hm.add(l + 16) & m) != 0 { 0 } else { 4 };
                            *y = dl1 * (qv as f32);
                            y = y.add(1);
                        }
                        shift += 2;
                        m = m.wrapping_shl(1);
                    }
                    q = q.add(32);
                }
            }
        }
        GGML_TYPE_Q4_K => {
            // block_q4_K: d (0..2), dmin (2..4), scales[12] (4..16), qs[128] (16..144)
            let nb = k / 256;
            for i in 0..nb {
                let blk = src.add(i * 144);
                let d = f16_to_f32(read_u16_le(blk));
                let min = f16_to_f32(read_u16_le(blk.add(2)));
                let sc_slice = std::slice::from_raw_parts(blk.add(4), 12);
                let mut q = blk.add(16);
                let mut y = dst.add(i * 256);
                let mut is = 0usize;
                for _j in 0..4 {
                    let (sc1, m1) = get_scale_min_k4(is, sc_slice);
                    let (sc2, m2) = get_scale_min_k4(is + 1, sc_slice);
                    let d1 = d * (sc1 as f32);
                    let min1 = min * (m1 as f32);
                    let d2 = d * (sc2 as f32);
                    let min2 = min * (m2 as f32);
                    for l in 0..32 {
                        *y.add(l) = d1 * ((*q.add(l) & 0x0F) as f32) - min1;
                    }
                    for l in 0..32 {
                        *y.add(l + 32) = d2 * ((*q.add(l) >> 4) as f32) - min2;
                    }
                    y = y.add(64);
                    q = q.add(32);
                    is += 2;
                }
            }
        }
        GGML_TYPE_Q5_K => {
            // block_q5_K: d (0..2), dmin (2..4), scales[12] (4..16), qh[32] (16..48), qs[128] (48..176)
            let nb = k / 256;
            for i in 0..nb {
                let blk = src.add(i * 176);
                let d = f16_to_f32(read_u16_le(blk));
                let min = f16_to_f32(read_u16_le(blk.add(2)));
                let sc_slice = std::slice::from_raw_parts(blk.add(4), 12);
                let qh = blk.add(16);
                let mut ql = blk.add(48);
                let mut y = dst.add(i * 256);
                let mut is = 0usize;
                let mut u1: u8 = 1;
                let mut u2: u8 = 2;
                for _j in 0..4 {
                    let (sc1, m1) = get_scale_min_k4(is, sc_slice);
                    let (sc2, m2) = get_scale_min_k4(is + 1, sc_slice);
                    let d1 = d * (sc1 as f32);
                    let min1 = min * (m1 as f32);
                    let d2 = d * (sc2 as f32);
                    let min2 = min * (m2 as f32);
                    for l in 0..32 {
                        let qv = (*ql.add(l) & 0x0F) + if (*qh.add(l) & u1) != 0 { 16 } else { 0 };
                        *y.add(l) = d1 * (qv as f32) - min1;
                    }
                    for l in 0..32 {
                        let qv = (*ql.add(l) >> 4) + if (*qh.add(l) & u2) != 0 { 16 } else { 0 };
                        *y.add(l + 32) = d2 * (qv as f32) - min2;
                    }
                    y = y.add(64);
                    ql = ql.add(32);
                    is += 2;
                    u1 = u1.wrapping_shl(2);
                    u2 = u2.wrapping_shl(2);
                }
            }
        }
        GGML_TYPE_Q6_K => {
            // block_q6_K: ql[128] (0..128), qh[64] (128..192), scales[16] (192..208), d (208..210)
            let nb = k / 256;
            for i in 0..nb {
                let blk = src.add(i * 210);
                let mut ql = blk;
                let mut qh = blk.add(128);
                let mut sc = blk.add(192) as *const i8;
                let d = f16_to_f32(read_u16_le(blk.add(208)));
                let mut y = dst.add(i * 256);
                for _n in 0..2 {
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = (((*ql.add(l) & 0x0F) | (((*qh.add(l) >> 0) & 3) << 4)) as i32) - 32;
                        let q2 = (((*ql.add(l + 32) & 0x0F) | (((*qh.add(l) >> 2) & 3) << 4)) as i32) - 32;
                        let q3 = (((*ql.add(l) >> 4) | (((*qh.add(l) >> 4) & 3) << 4)) as i32) - 32;
                        let q4 = (((*ql.add(l + 32) >> 4) | (((*qh.add(l) >> 6) & 3) << 4)) as i32) - 32;
                        *y.add(l + 0) = d * (*sc.add(is + 0) as f32) * (q1 as f32);
                        *y.add(l + 32) = d * (*sc.add(is + 2) as f32) * (q2 as f32);
                        *y.add(l + 64) = d * (*sc.add(is + 4) as f32) * (q3 as f32);
                        *y.add(l + 96) = d * (*sc.add(is + 6) as f32) * (q4 as f32);
                    }
                    y = y.add(128);
                    ql = ql.add(64);
                    qh = qh.add(32);
                    sc = sc.add(8);
                }
            }
        }
        GGML_TYPE_IQ4_NL => {
            // block_iq4_nl: d (0..2), qs[16] (2..18)
            let nb = k / 32;
            for i in 0..nb {
                let blk = src.add(i * 18);
                let d = f16_to_f32(read_u16_le(blk));
                let qs = blk.add(2);
                let y = dst.add(i * 32);
                for j in 0..16 {
                    let v = *qs.add(j);
                    *y.add(j) = d * (KVALUES_IQ4NL[(v & 0x0F) as usize] as f32);
                    *y.add(j + 16) = d * (KVALUES_IQ4NL[(v >> 4) as usize] as f32);
                }
            }
        }
        GGML_TYPE_IQ4_XS => {
            // block_iq4_xs: d (0..2), scales_h (2..4), scales_l[4] (4..8), qs[128] (8..136)
            let nb = k / 256;
            for i in 0..nb {
                let blk = src.add(i * 136);
                let d = f16_to_f32(read_u16_le(blk));
                let scales_h = read_u16_le(blk.add(2));
                let scales_l = blk.add(4);
                let mut qs = blk.add(8);
                let mut y = dst.add(i * 256);
                for ib in 0..8 {
                    let sl = (*scales_l.add(ib / 2) >> (4 * (ib % 2))) & 0x0F;
                    let sh = ((scales_h >> (2 * ib)) & 3) as u8;
                    let ls = (sl | (sh << 4)) as i32;
                    let dl = d * ((ls - 32) as f32);
                    for j in 0..16 {
                        let v = *qs.add(j);
                        *y.add(j) = dl * (KVALUES_IQ4NL[(v & 0x0F) as usize] as f32);
                        *y.add(j + 16) = dl * (KVALUES_IQ4NL[(v >> 4) as usize] as f32);
                    }
                    y = y.add(32);
                    qs = qs.add(16);
                }
            }
        }
        GGML_TYPE_IQ3_S => {
            // block_iq3_s: d (0..2), qs[64] (2..66), qh[8] (66..74), signs[32] (74..106), scales[4] (106..110)
            let nb = k / 256;
            for i in 0..nb {
                let blk = src.add(i * 110);
                let d = f16_to_f32(read_u16_le(blk));
                let mut qs = blk.add(2);
                let mut qh = blk.add(66);
                let mut signs = blk.add(74);
                let scales = blk.add(106);
                let mut y = dst.add(i * 256);
                for ib32 in (0..8).step_by(2) {
                    let sc_b = *scales.add(ib32 / 2);
                    let db1 = d * ((1 + 2 * (sc_b & 0x0F)) as f32);
                    let db2 = d * ((1 + 2 * (sc_b >> 4)) as f32);
                    let qh0 = *qh as usize;
                    for l in 0..4 {
                        let idx1 = (*qs.add(2 * l) as usize) | ((qh0 << (8 - 2 * l)) & 256);
                        let idx2 = (*qs.add(2 * l + 1) as usize) | ((qh0 << (7 - 2 * l)) & 256);
                        let g1 = IQ3S_GRID[idx1].to_le_bytes();
                        let g2 = IQ3S_GRID[idx2].to_le_bytes();
                        let sb = *signs.add(l);
                        for j in 0..4 {
                            let s1 = if (sb & (1u8 << j)) != 0 { -1.0f32 } else { 1.0f32 };
                            let s2 = if (sb & (1u8 << (j + 4))) != 0 { -1.0f32 } else { 1.0f32 };
                            *y.add(j) = db1 * (g1[j] as f32) * s1;
                            *y.add(j + 4) = db1 * (g2[j] as f32) * s2;
                        }
                        y = y.add(8);
                    }
                    qs = qs.add(8);
                    signs = signs.add(4);
                    let qh1 = *qh.add(1) as usize;
                    for l in 0..4 {
                        let idx1 = (*qs.add(2 * l) as usize) | ((qh1 << (8 - 2 * l)) & 256);
                        let idx2 = (*qs.add(2 * l + 1) as usize) | ((qh1 << (7 - 2 * l)) & 256);
                        let g1 = IQ3S_GRID[idx1].to_le_bytes();
                        let g2 = IQ3S_GRID[idx2].to_le_bytes();
                        let sb = *signs.add(l);
                        for j in 0..4 {
                            let s1 = if (sb & (1u8 << j)) != 0 { -1.0f32 } else { 1.0f32 };
                            let s2 = if (sb & (1u8 << (j + 4))) != 0 { -1.0f32 } else { 1.0f32 };
                            *y.add(j) = db2 * (g1[j] as f32) * s1;
                            *y.add(j + 4) = db2 * (g2[j] as f32) * s2;
                        }
                        y = y.add(8);
                    }
                    qh = qh.add(2);
                    qs = qs.add(8);
                    signs = signs.add(4);
                }
            }
        }
        _ => {}
    }
}

// ============================================================================
// Intermediate Activation Quantization (`Q8_K` and `Q8_0`) for Fast AVX2 Dots
// ============================================================================

#[repr(C)]
#[derive(Clone, Copy)]
struct BlockQ8K {
    d: f32,
    qs: [i8; 256],
    bsums: [i16; 16],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct BlockQ80 {
    d: f32, // pre-expanded to f32 for faster inner dot!
    qs: [i8; 32],
}

fn quantize_f32_to_q8_k(x: &[f32], out: &mut [BlockQ8K]) {
    let nb = x.len() / 256;
    for i in 0..nb {
        let src = &x[i * 256..(i + 1) * 256];
        let mut max_val = 0.0f32;
        let mut amax = 0.0f32;
        for &v in src {
            let av = v.abs();
            if av > amax {
                amax = av;
                max_val = v;
            }
        }
        if amax == 0.0 {
            out[i] = BlockQ8K {
                d: 0.0,
                qs: [0; 256],
                bsums: [0; 16],
            };
            continue;
        }
        let iscale = -127.0f32 / max_val;
        let blk = &mut out[i];
        for j in 0..256 {
            let v = (iscale * src[j]).round();
            let q = if v > 127.0 {
                127i8
            } else if v < -128.0 {
                -128i8
            } else {
                v as i8
            };
            blk.qs[j] = q;
        }
        for j in 0..16 {
            let mut sum = 0i32;
            for l in 0..16 {
                sum += blk.qs[j * 16 + l] as i32;
            }
            blk.bsums[j] = sum as i16;
        }
        blk.d = 1.0f32 / iscale;
    }
}

fn quantize_f32_to_q8_0(x: &[f32], out: &mut [BlockQ80]) {
    let nb = x.len() / 32;
    for i in 0..nb {
        let src = &x[i * 32..(i + 1) * 32];
        let mut amax = 0.0f32;
        for &v in src {
            let av = v.abs();
            if av > amax {
                amax = av;
            }
        }
        let d = amax / 127.0f32;
        let id = if d != 0.0 { 1.0f32 / d } else { 0.0 };
        let blk = &mut out[i];
        blk.d = d;
        for j in 0..32 {
            let v = (src[j] * id).round();
            blk.qs[j] = v.clamp(-127.0, 127.0) as i8;
        }
    }
}

// ============================================================================
// Portable Scalar Quantized Row Dot Product (exact fallback & test reference)
// ============================================================================

pub unsafe fn dot_quant_row_scalar(ty: u64, w_row: *const u8, x: *const f32, k: usize) -> f32 {
    let mut buf = [0.0f32; 256];
    let Some((blk_elems, blk_bytes)) = ggml_block_info(ty) else {
        return 0.0;
    };
    if ty == GGML_TYPE_F32 {
        let wf = w_row as *const f32;
        let mut s = 0.0f32;
        for i in 0..k {
            s += *wf.add(i) * *x.add(i);
        }
        return s;
    }
    if ty == GGML_TYPE_F16 {
        let wh = w_row as *const u16;
        let mut s = 0.0f32;
        for i in 0..k {
            s += f16_to_f32(u16::from_le(*wh.add(i))) * *x.add(i);
        }
        return s;
    }
    if ty == GGML_TYPE_BF16 {
        let wb = w_row as *const u16;
        let mut s = 0.0f32;
        for i in 0..k {
            s += bf16_to_f32(u16::from_le(*wb.add(i))) * *x.add(i);
        }
        return s;
    }
    let nb = k / blk_elems;
    let mut sum = 0.0f32;
    for b in 0..nb {
        dequantize_row(ty, w_row.add(b * blk_bytes), buf.as_mut_ptr(), blk_elems);
        let xb = x.add(b * blk_elems);
        for j in 0..blk_elems {
            sum += buf[j] * *xb.add(j);
        }
    }
    sum
}

// ============================================================================
// AVX2 + FMA + F16C Accelerated Quantized Dot Products & Elementwise Ops
// ============================================================================

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn hsum256_ps(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let lo = _mm256_castps256_ps128(v);
    let hi = _mm256_extractf128_ps(v, 1);
    let s1 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(s1);
    let s2 = _mm_add_ps(s1, shuf);
    let s3 = _mm_movehl_ps(shuf, s2);
    _mm_cvtss_f32(_mm_add_ss(s2, s3))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn mul_sum_i8_pairs_float(
    x: std::arch::x86_64::__m256i,
    y: std::arch::x86_64::__m256i,
) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let ax = _mm256_sign_epi8(x, x);
    let sy = _mm256_sign_epi8(y, x);
    let p = _mm256_maddubs_epi16(ax, sy);
    let ones = _mm256_set1_epi16(1);
    _mm256_cvtepi32_ps(_mm256_madd_epi16(ones, p))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn mul_sum_u8_i8_i32(
    u: std::arch::x86_64::__m256i,
    s: std::arch::x86_64::__m256i,
) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    let p = _mm256_maddubs_epi16(u, s);
    _mm256_madd_epi16(_mm256_set1_epi16(1), p)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_f32_avx2(w: *const f32, x: *const f32, k: usize) -> f32 {
    use std::arch::x86_64::*;
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 32 <= k {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(w.add(i)), _mm256_loadu_ps(x.add(i)), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(w.add(i + 8)), _mm256_loadu_ps(x.add(i + 8)), acc1);
        acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(w.add(i + 16)), _mm256_loadu_ps(x.add(i + 16)), acc2);
        acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(w.add(i + 24)), _mm256_loadu_ps(x.add(i + 24)), acc3);
        i += 32;
    }
    acc0 = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
    while i + 8 <= k {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(w.add(i)), _mm256_loadu_ps(x.add(i)), acc0);
        i += 8;
    }
    let mut sum = hsum256_ps(acc0);
    while i < k {
        sum += *w.add(i) * *x.add(i);
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn dot_f16_avx2(w: *const u16, x: *const f32, k: usize) -> f32 {
    use std::arch::x86_64::*;
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= k {
        let wf0 = _mm256_cvtph_ps(_mm_loadu_si128(w.add(i) as *const __m128i));
        let wf1 = _mm256_cvtph_ps(_mm_loadu_si128(w.add(i + 8) as *const __m128i));
        acc0 = _mm256_fmadd_ps(wf0, _mm256_loadu_ps(x.add(i)), acc0);
        acc1 = _mm256_fmadd_ps(wf1, _mm256_loadu_ps(x.add(i + 8)), acc1);
        i += 16;
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    while i + 8 <= k {
        let wf = _mm256_cvtph_ps(_mm_loadu_si128(w.add(i) as *const __m128i));
        acc0 = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x.add(i)), acc0);
        i += 8;
    }
    let mut sum = hsum256_ps(acc0);
    while i < k {
        sum += f16_to_f32(*w.add(i)) * *x.add(i);
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_bf16_avx2(w: *const u16, x: *const f32, k: usize) -> f32 {
    use std::arch::x86_64::*;
    let mut acc = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= k {
        let w16 = _mm_loadu_si128(w.add(i) as *const __m128i);
        let w32 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(w16), 16);
        let wf = _mm256_castsi256_ps(w32);
        acc = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x.add(i)), acc);
        i += 8;
    }
    let mut sum = hsum256_ps(acc);
    while i < k {
        sum += bf16_to_f32(*w.add(i)) * *x.add(i);
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_q4_0_q8_0_avx2(w: *const u8, y: &[BlockQ80], nb: usize) -> f32 {
    use std::arch::x86_64::*;
    let mut acc = _mm256_setzero_ps();
    let mask = _mm256_set1_epi8(0x0F);
    let off = _mm256_set1_epi8(8);
    for i in 0..nb {
        let blk = w.add(i * 18);
        let d = _mm256_set1_ps(f16_to_f32(read_u16_le(blk)) * y[i].d);
        let raw = _mm_loadu_si128(blk.add(2) as *const __m128i);
        let lo = _mm256_castsi128_si256(raw);
        let hi = _mm256_castsi128_si256(_mm_srli_epi16(raw, 4));
        let q = _mm256_sub_epi8(
            _mm256_and_si256(_mm256_inserti128_si256(lo, _mm256_castsi256_si128(hi), 1), mask),
            off,
        );
        let qy = _mm256_loadu_si256(y[i].qs.as_ptr() as *const __m256i);
        let dot = mul_sum_i8_pairs_float(q, qy);
        acc = _mm256_fmadd_ps(d, dot, acc);
    }
    hsum256_ps(acc)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_q8_0_q8_0_avx2(w: *const u8, y: &[BlockQ80], nb: usize) -> f32 {
    use std::arch::x86_64::*;
    let mut acc = _mm256_setzero_ps();
    for i in 0..nb {
        let blk = w.add(i * 34);
        let d = _mm256_set1_ps(f16_to_f32(read_u16_le(blk)) * y[i].d);
        let qx = _mm256_loadu_si256(blk.add(2) as *const __m256i);
        let qy = _mm256_loadu_si256(y[i].qs.as_ptr() as *const __m256i);
        let dot = mul_sum_i8_pairs_float(qx, qy);
        acc = _mm256_fmadd_ps(d, dot, acc);
    }
    hsum256_ps(acc)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_iq4_nl_q8_0_avx2(w: *const u8, y: &[BlockQ80], nb: usize) -> f32 {
    use std::arch::x86_64::*;
    let mut acc = _mm256_setzero_ps();
    let lut = _mm256_broadcastsi128_si256(_mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i));
    let mask = _mm256_set1_epi8(0x0F);
    for i in 0..nb {
        let blk = w.add(i * 18);
        let d = _mm256_set1_ps(f16_to_f32(read_u16_le(blk)) * y[i].d);
        let raw = _mm_loadu_si128(blk.add(2) as *const __m128i);
        let hi = _mm_srli_epi16(raw, 4);
        let idx = _mm256_and_si256(_mm256_inserti128_si256(_mm256_castsi128_si256(raw), hi, 1), mask);
        let qx = _mm256_shuffle_epi8(lut, idx);
        let qy = _mm256_loadu_si256(y[i].qs.as_ptr() as *const __m256i);
        let dot = mul_sum_i8_pairs_float(qx, qy);
        acc = _mm256_fmadd_ps(d, dot, acc);
    }
    hsum256_ps(acc)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_q4_k_q8_k_avx2(w: *const u8, y: &[BlockQ8K], nb: usize) -> f32 {
    use std::arch::x86_64::*;
    let mut acc = _mm256_setzero_ps();
    let m4 = _mm256_set1_epi8(0x0F);
    for i in 0..nb {
        let blk = w.add(i * 144);
        let d = y[i].d * f16_to_f32(read_u16_le(blk));
        let dmin = y[i].d * f16_to_f32(read_u16_le(blk.add(2)));
        let sc_slice = std::slice::from_raw_parts(blk.add(4), 12);
        let mut q4 = blk.add(16);
        let mut q8 = y[i].qs.as_ptr();
        let mut sumi_min = 0i32;
        let mut acc_blk = _mm256_setzero_si256();
        let mut is = 0usize;
        for _j in 0..4 {
            let (sc1, m1) = get_scale_min_k4(is, sc_slice);
            let (sc2, m2) = get_scale_min_k4(is + 1, sc_slice);
            sumi_min += (m1 as i32) * (y[i].bsums[is * 2] as i32 + y[i].bsums[is * 2 + 1] as i32)
                + (m2 as i32) * (y[i].bsums[is * 2 + 2] as i32 + y[i].bsums[is * 2 + 3] as i32);

            let q4bits = _mm256_loadu_si256(q4 as *const __m256i);
            let q4l = _mm256_and_si256(q4bits, m4);
            let q4h = _mm256_and_si256(_mm256_srli_epi16(q4bits, 4), m4);

            let q8l = _mm256_loadu_si256(q8 as *const __m256i);
            let q8h = _mm256_loadu_si256(q8.add(32) as *const __m256i);

            let p1 = _mm256_maddubs_epi16(q4l, q8l);
            let p2 = _mm256_maddubs_epi16(q4h, q8h);
            let s1 = _mm256_madd_epi16(_mm256_set1_epi16(sc1 as i16), p1);
            let s2 = _mm256_madd_epi16(_mm256_set1_epi16(sc2 as i16), p2);
            acc_blk = _mm256_add_epi32(acc_blk, _mm256_add_epi32(s1, s2));

            q4 = q4.add(32);
            q8 = q8.add(64);
            is += 2;
        }
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(acc_blk), acc);
        // Subtract dmin * sumi_min into lane 0 via scalar accumulation
        let sub = _mm256_set_ps(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -(dmin * (sumi_min as f32)));
        acc = _mm256_add_ps(acc, sub);
    }
    hsum256_ps(acc)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_q5_k_q8_k_avx2(w: *const u8, y: &[BlockQ8K], nb: usize) -> f32 {
    use std::arch::x86_64::*;
    let mut acc = _mm256_setzero_ps();
    let m4 = _mm256_set1_epi8(0x0F);
    let hbit = _mm256_set1_epi8(16);
    for i in 0..nb {
        let blk = w.add(i * 176);
        let d = y[i].d * f16_to_f32(read_u16_le(blk));
        let dmin = y[i].d * f16_to_f32(read_u16_le(blk.add(2)));
        let sc_slice = std::slice::from_raw_parts(blk.add(4), 12);
        let qh_vec = _mm256_loadu_si256(blk.add(16) as *const __m256i);
        let mut ql = blk.add(48);
        let mut q8 = y[i].qs.as_ptr();
        let mut sumi_min = 0i32;
        let mut acc_blk = _mm256_setzero_si256();
        let mut is = 0usize;
        let mut hm1 = _mm256_set1_epi8(1);
        let mut hm2 = _mm256_set1_epi8(2);
        for _j in 0..4 {
            let (sc1, m1) = get_scale_min_k4(is, sc_slice);
            let (sc2, m2) = get_scale_min_k4(is + 1, sc_slice);
            sumi_min += (m1 as i32) * (y[i].bsums[is * 2] as i32 + y[i].bsums[is * 2 + 1] as i32)
                + (m2 as i32) * (y[i].bsums[is * 2 + 2] as i32 + y[i].bsums[is * 2 + 3] as i32);

            let qlv = _mm256_loadu_si256(ql as *const __m256i);
            let hb1 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh_vec, hm1), hm1), hbit);
            let hb2 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh_vec, hm2), hm2), hbit);
            let q5l = _mm256_or_si256(_mm256_and_si256(qlv, m4), hb1);
            let q5h = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(qlv, 4), m4), hb2);

            let q8l = _mm256_loadu_si256(q8 as *const __m256i);
            let q8h = _mm256_loadu_si256(q8.add(32) as *const __m256i);

            let p1 = _mm256_maddubs_epi16(q5l, q8l);
            let p2 = _mm256_maddubs_epi16(q5h, q8h);
            let s1 = _mm256_madd_epi16(_mm256_set1_epi16(sc1 as i16), p1);
            let s2 = _mm256_madd_epi16(_mm256_set1_epi16(sc2 as i16), p2);
            acc_blk = _mm256_add_epi32(acc_blk, _mm256_add_epi32(s1, s2));

            ql = ql.add(32);
            q8 = q8.add(64);
            is += 2;
            hm1 = _mm256_slli_epi16(hm1, 2);
            hm2 = _mm256_slli_epi16(hm2, 2);
        }
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(acc_blk), acc);
        let sub = _mm256_set_ps(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -(dmin * (sumi_min as f32)));
        acc = _mm256_add_ps(acc, sub);
    }
    hsum256_ps(acc)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_q6_k_q8_k_avx2(w: *const u8, y: &[BlockQ8K], nb: usize) -> f32 {
    use std::arch::x86_64::*;
    let mut acc = _mm256_setzero_ps();
    let m4 = _mm256_set1_epi8(0x0F);
    let m2 = _mm256_set1_epi8(0x03);
    for i in 0..nb {
        let blk = w.add(i * 210);
        let mut ql = blk;
        let mut qh = blk.add(128);
        let mut sc = blk.add(192) as *const i8;
        let d = y[i].d * f16_to_f32(read_u16_le(blk.add(208)));
        let mut q8 = y[i].qs.as_ptr();
        let mut sum_blk = _mm256_setzero_si256();
        let mut sub_32 = 0i32;
        for n in 0..2 {
            let ql0 = _mm256_loadu_si256(ql as *const __m256i);
            let ql1 = _mm256_loadu_si256(ql.add(32) as *const __m256i);
            let qhv = _mm256_loadu_si256(qh as *const __m256i);

            // q1..q4 are unsigned 0..63 (shifted by +32); subtract 32 * sum(sc * bsum) once!
            let q1 = _mm256_or_si256(
                _mm256_and_si256(ql0, m4),
                _mm256_slli_epi16(_mm256_and_si256(qhv, m2), 4),
            );
            let q2 = _mm256_or_si256(
                _mm256_and_si256(ql1, m4),
                _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 2), m2), 4),
            );
            let q3 = _mm256_or_si256(
                _mm256_and_si256(_mm256_srli_epi16(ql0, 4), m4),
                _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 4), m2), 4),
            );
            let q4 = _mm256_or_si256(
                _mm256_and_si256(_mm256_srli_epi16(ql1, 4), m4),
                _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 6), m2), 4),
            );

            let qs_arr = [q1, q2, q3, q4];
            for g in 0..4 {
                let s_lo = *sc.add(g * 2) as i16;
                let s_hi = *sc.add(g * 2 + 1) as i16;
                let bs_idx = n * 8 + g * 2;
                sub_32 += (s_lo as i32) * (y[i].bsums[bs_idx] as i32)
                    + (s_hi as i32) * (y[i].bsums[bs_idx + 1] as i32);

                let sv = _mm256_inserti128_si256(
                    _mm256_castsi128_si256(_mm_set1_epi16(s_lo)),
                    _mm_set1_epi16(s_hi),
                    1,
                );
                let yv = _mm256_loadu_si256(q8.add(g * 32) as *const __m256i);
                let p = _mm256_maddubs_epi16(qs_arr[g], yv);
                sum_blk = _mm256_add_epi32(sum_blk, _mm256_madd_epi16(sv, p));
            }
            ql = ql.add(64);
            qh = qh.add(32);
            sc = sc.add(8);
            q8 = q8.add(128);
        }
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sum_blk), acc);
        let sub = _mm256_set_ps(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -(d * 32.0 * (sub_32 as f32)));
        acc = _mm256_add_ps(acc, sub);
    }
    hsum256_ps(acc)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_q3_k_q8_k_avx2(w: *const u8, y: &[BlockQ8K], nb: usize) -> f32 {
    use std::arch::x86_64::*;
    const KMASK1: u32 = 0x0303_0303;
    const KMASK2: u32 = 0x0F0F_0F0F;
    let mut acc = _mm256_setzero_ps();
    let m2 = _mm256_set1_epi8(3);
    let four = _mm256_set1_epi8(4);
    for i in 0..nb {
        let blk = w.add(i * 110);
        let hmv = _mm256_loadu_si256(blk as *const __m256i);
        let mut q = blk.add(32);
        let d = y[i].d * f16_to_f32(read_u16_le(blk.add(108)));
        let s0 = read_u32_le(blk.add(96));
        let s1 = read_u32_le(blk.add(100));
        let tmp = read_u32_le(blk.add(104));
        let aux = [
            (s0 & KMASK2) | (((tmp >> 0) & KMASK1) << 4),
            (s1 & KMASK2) | (((tmp >> 2) & KMASK1) << 4),
            ((s0 >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4),
            ((s1 >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4),
        ];
        let mut scales = [0i16; 16];
        for wi in 0..4 {
            let bs = aux[wi].to_le_bytes();
            for bi in 0..4 {
                scales[wi * 4 + bi] = (bs[bi] as i8 as i16) - 32;
            }
        }
        let mut q8 = y[i].qs.as_ptr();
        let mut sum_blk = _mm256_setzero_si256();
        let mut sub_4 = 0i32;
        let mut is = 0usize;
        let mut mbit = _mm256_set1_epi8(1);
        for _n in 0..2 {
            let mut qv = _mm256_loadu_si256(q as *const __m256i);
            for _j in 0..4 {
                let low2 = _mm256_and_si256(qv, m2);
                qv = _mm256_srli_epi16(qv, 2);
                // high bit is 4 if (hm & mbit) != 0 else 0, so (low2 + high_bit) in 0..7 represents (true_q + 4)!
                let hb = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(hmv, mbit), mbit), four);
                let q_u = _mm256_or_si256(low2, hb);
                let s_lo = scales[is];
                let s_hi = scales[is + 1];
                sub_4 += (s_lo as i32) * (y[i].bsums[is] as i32)
                    + (s_hi as i32) * (y[i].bsums[is + 1] as i32);
                let sv = _mm256_inserti128_si256(
                    _mm256_castsi128_si256(_mm_set1_epi16(s_lo)),
                    _mm_set1_epi16(s_hi),
                    1,
                );
                let yv = _mm256_loadu_si256(q8 as *const __m256i);
                let p = _mm256_maddubs_epi16(q_u, yv);
                sum_blk = _mm256_add_epi32(sum_blk, _mm256_madd_epi16(sv, p));
                q8 = q8.add(32);
                is += 2;
                mbit = _mm256_slli_epi16(mbit, 1);
            }
            q = q.add(32);
        }
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sum_blk), acc);
        let sub = _mm256_set_ps(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -(d * 4.0 * (sub_4 as f32)));
        acc = _mm256_add_ps(acc, sub);
    }
    hsum256_ps(acc)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_iq4_xs_q8_k_avx2(w: *const u8, y: &[BlockQ8K], nb: usize) -> f32 {
    use std::arch::x86_64::*;
    let mut acc = _mm256_setzero_ps();
    let lut = _mm256_broadcastsi128_si256(_mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i));
    let mask = _mm256_set1_epi8(0x0F);
    let ones = _mm256_set1_epi16(1);
    for i in 0..nb {
        let blk = w.add(i * 136);
        let d = y[i].d * f16_to_f32(read_u16_le(blk));
        let scales_h = read_u16_le(blk.add(2));
        let scales_l = blk.add(4);
        let mut qs = blk.add(8);
        let mut q8 = y[i].qs.as_ptr();
        let mut sum_blk = _mm256_setzero_si256();
        for ib in 0..8 {
            let sl = (*scales_l.add(ib / 2) >> (4 * (ib % 2))) & 0x0F;
            let sh = ((scales_h >> (2 * ib)) & 3) as u8;
            let ls = ((sl | (sh << 4)) as i16) - 32;

            let raw = _mm_loadu_si128(qs as *const __m128i);
            let hi = _mm_srli_epi16(raw, 4);
            let idx = _mm256_and_si256(
                _mm256_inserti128_si256(_mm256_castsi128_si256(raw), hi, 1),
                mask,
            );
            let qx = _mm256_shuffle_epi8(lut, idx);
            let qy = _mm256_loadu_si256(q8 as *const __m256i);

            let ax = _mm256_sign_epi8(qx, qx);
            let sy = _mm256_sign_epi8(qy, qx);
            let p = _mm256_maddubs_epi16(ax, sy);
            let p32 = _mm256_madd_epi16(ones, p);
            sum_blk = _mm256_add_epi32(sum_blk, _mm256_mullo_epi32(p32, _mm256_set1_epi32(ls as i32)));

            qs = qs.add(16);
            q8 = q8.add(32);
        }
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sum_blk), acc);
    }
    hsum256_ps(acc)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_iq3_s_q8_k_avx2(w: *const u8, y: &[BlockQ8K], nb: usize) -> f32 {
    use std::arch::x86_64::*;
    let mut acc = _mm256_setzero_ps();
    for i in 0..nb {
        let blk = w.add(i * 110);
        let d = y[i].d * f16_to_f32(read_u16_le(blk));
        let mut qs = blk.add(2);
        let mut qh = blk.add(66);
        let mut signs = blk.add(74);
        let scales = blk.add(106);
        let mut q8 = y[i].qs.as_ptr();
        let mut sum_blk = _mm256_setzero_si256();
        for ib32 in (0..8).step_by(2) {
            let sc_b = *scales.add(ib32 / 2);
            let sc1 = (1 + 2 * (sc_b & 0x0F)) as i32;
            let sc2 = (1 + 2 * (sc_b >> 4)) as i32;
            for half in 0..2 {
                let qhb = *qh.add(half) as usize;
                let sc = if half == 0 { sc1 } else { sc2 };
                let mut gbuf = [0u32; 8];
                let mut sbuf = [0i8; 32];
                for l in 0..4 {
                    let idx1 = (*qs.add(2 * l) as usize) | ((qhb << (8 - 2 * l)) & 256);
                    let idx2 = (*qs.add(2 * l + 1) as usize) | ((qhb << (7 - 2 * l)) & 256);
                    gbuf[2 * l] = IQ3S_GRID[idx1];
                    gbuf[2 * l + 1] = IQ3S_GRID[idx2];
                    let sb = *signs.add(l);
                    for j in 0..8 {
                        let yv = *q8.add(l * 8 + j) as i32;
                        sbuf[l * 8 + j] = if (sb & (1u8 << j)) != 0 {
                            (-yv).clamp(-128, 127) as i8
                        } else {
                            yv as i8
                        };
                    }
                }
                let gv = _mm256_loadu_si256(gbuf.as_ptr() as *const __m256i);
                let yv = _mm256_loadu_si256(sbuf.as_ptr() as *const __m256i);
                let p32 = mul_sum_u8_i8_i32(gv, yv);
                sum_blk = _mm256_add_epi32(sum_blk, _mm256_mullo_epi32(p32, _mm256_set1_epi32(sc)));
                qs = qs.add(8);
                signs = signs.add(4);
                q8 = q8.add(32);
            }
            qh = qh.add(2);
        }
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sum_blk), acc);
    }
    hsum256_ps(acc)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "f16c")]
unsafe fn f16_to_f32_avx2(src: *const u16, dst: *mut f32, n: usize) {
    use std::arch::x86_64::*;
    let mut i = 0usize;
    while i + 8 <= n {
        let h = _mm_loadu_si128(src.add(i) as *const __m128i);
        let f = _mm256_cvtph_ps(h);
        _mm256_storeu_ps(dst.add(i), f);
        i += 8;
    }
    while i < n {
        *dst.add(i) = f16_to_f32(*src.add(i));
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "f16c")]
unsafe fn f32_to_f16_avx2(src: *const f32, dst: *mut u16, n: usize) {
    use std::arch::x86_64::*;
    let mut i = 0usize;
    while i + 8 <= n {
        let f = _mm256_loadu_ps(src.add(i));
        let h = _mm256_cvtps_ph(f, _MM_FROUND_TO_NEAREST_INT);
        _mm_storeu_si128(dst.add(i) as *mut __m128i, h);
        i += 8;
    }
    while i < n {
        *dst.add(i) = f32_to_f16(*src.add(i));
        i += 1;
    }
}

// ============================================================================
// Multi-Threaded `QMATMUL` Dispatcher (`C[M x N] = A[M x K] @ W_q[N x K]^T`)
// ============================================================================

pub unsafe fn exec_qmatmul(
    a_ptr: *const f32,
    w_ptr: *const u8,
    c_ptr: *mut f32,
    m: usize,
    n: usize,
    k: usize,
    ty: u64,
    w_bytes_cap: usize,
) {
    if m == 0 || n == 0 || k == 0 {
        return;
    }
    let Some(row_bytes) = ggml_row_bytes(ty, k) else {
        return;
    };
    let Some(total_w_bytes) = n.checked_mul(row_bytes) else {
        return;
    };
    if w_bytes_cap != 0 && total_w_bytes > w_bytes_cap {
        return;
    }

    #[cfg(target_arch = "x86_64")]
    let use_avx2 = std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma");
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx2 = false;

    #[cfg(target_arch = "x86_64")]
    let has_f16c = std::is_x86_feature_detected!("f16c");
    #[cfg(not(target_arch = "x86_64"))]
    let has_f16c = false;

    // Pre-quantize input rows once into `Q8_K` or `Q8_0` when using AVX2 integer dots
    let needs_q8k = use_avx2
        && matches!(
            ty,
            GGML_TYPE_Q3_K
                | GGML_TYPE_Q4_K
                | GGML_TYPE_Q5_K
                | GGML_TYPE_Q6_K
                | GGML_TYPE_IQ4_XS
                | GGML_TYPE_IQ3_S
        );
    let needs_q80 = use_avx2 && matches!(ty, GGML_TYPE_Q4_0 | GGML_TYPE_Q8_0 | GGML_TYPE_IQ4_NL);

    let nb_k = k / 256;
    let nb_0 = k / 32;
    let mut q8k_buf: Vec<BlockQ8K> = Vec::new();
    let mut q80_buf: Vec<BlockQ80> = Vec::new();
    if needs_q8k {
        q8k_buf.resize(
            m * nb_k,
            BlockQ8K {
                d: 0.0,
                qs: [0; 256],
                bsums: [0; 16],
            },
        );
        for row in 0..m {
            let x_row = std::slice::from_raw_parts(a_ptr.add(row * k), k);
            quantize_f32_to_q8_k(x_row, &mut q8k_buf[row * nb_k..(row + 1) * nb_k]);
        }
    } else if needs_q80 {
        q80_buf.resize(m * nb_0, BlockQ80 { d: 0.0, qs: [0; 32] });
        for row in 0..m {
            let x_row = std::slice::from_raw_parts(a_ptr.add(row * k), k);
            quantize_f32_to_q8_0(x_row, &mut q80_buf[row * nb_0..(row + 1) * nb_0]);
        }
    }

    let a_addr = a_ptr as usize;
    let w_addr = w_ptr as usize;
    let c_addr = c_ptr as usize;
    let q8k_addr = q8k_buf.as_ptr() as usize;
    let q80_addr = q80_buf.as_ptr() as usize;

    let work = n * k;
    let req_threads = if work >= 65_536 && n >= 16 {
        crate::vec_ops::active_thread_count().min(n)
    } else {
        1
    };

    crate::vec_ops::run_parallel_pool(req_threads, |tid, nthreads| {
        let j0 = (n * tid) / nthreads;
        let j1 = (n * (tid + 1)) / nthreads;
        let a_p = a_addr as *const f32;
        let w_p = w_addr as *const u8;
        let c_p = c_addr as *mut f32;
        let q8k_p = q8k_addr as *const BlockQ8K;
        let q80_p = q80_addr as *const BlockQ80;

        for j in j0..j1 {
            let w_row = unsafe { w_p.add(j * row_bytes) };
            for row in 0..m {
                let val = unsafe {
                    #[cfg(target_arch = "x86_64")]
                    if use_avx2 {
                        match ty {
                            GGML_TYPE_F32 => dot_f32_avx2(w_row as *const f32, a_p.add(row * k), k),
                            GGML_TYPE_F16 if has_f16c => {
                                dot_f16_avx2(w_row as *const u16, a_p.add(row * k), k)
                            }
                            GGML_TYPE_BF16 => dot_bf16_avx2(w_row as *const u16, a_p.add(row * k), k),
                            GGML_TYPE_Q4_0 => {
                                let y = std::slice::from_raw_parts(q80_p.add(row * nb_0), nb_0);
                                dot_q4_0_q8_0_avx2(w_row, y, nb_0)
                            }
                            GGML_TYPE_Q8_0 => {
                                let y = std::slice::from_raw_parts(q80_p.add(row * nb_0), nb_0);
                                dot_q8_0_q8_0_avx2(w_row, y, nb_0)
                            }
                            GGML_TYPE_IQ4_NL => {
                                let y = std::slice::from_raw_parts(q80_p.add(row * nb_0), nb_0);
                                dot_iq4_nl_q8_0_avx2(w_row, y, nb_0)
                            }
                            GGML_TYPE_Q3_K => {
                                let y = std::slice::from_raw_parts(q8k_p.add(row * nb_k), nb_k);
                                dot_q3_k_q8_k_avx2(w_row, y, nb_k)
                            }
                            GGML_TYPE_Q4_K => {
                                let y = std::slice::from_raw_parts(q8k_p.add(row * nb_k), nb_k);
                                dot_q4_k_q8_k_avx2(w_row, y, nb_k)
                            }
                            GGML_TYPE_Q5_K => {
                                let y = std::slice::from_raw_parts(q8k_p.add(row * nb_k), nb_k);
                                dot_q5_k_q8_k_avx2(w_row, y, nb_k)
                            }
                            GGML_TYPE_Q6_K => {
                                let y = std::slice::from_raw_parts(q8k_p.add(row * nb_k), nb_k);
                                dot_q6_k_q8_k_avx2(w_row, y, nb_k)
                            }
                            GGML_TYPE_IQ4_XS => {
                                let y = std::slice::from_raw_parts(q8k_p.add(row * nb_k), nb_k);
                                dot_iq4_xs_q8_k_avx2(w_row, y, nb_k)
                            }
                            GGML_TYPE_IQ3_S => {
                                let y = std::slice::from_raw_parts(q8k_p.add(row * nb_k), nb_k);
                                dot_iq3_s_q8_k_avx2(w_row, y, nb_k)
                            }
                            _ => dot_quant_row_scalar(ty, w_row, a_p.add(row * k), k),
                        }
                    } else {
                        dot_quant_row_scalar(ty, w_row, a_p.add(row * k), k)
                    }
                    #[cfg(not(target_arch = "x86_64"))]
                    {
                        dot_quant_row_scalar(ty, w_row, a_p.add(row * k), k)
                    }
                };
                unsafe {
                    *c_p.add(row * n + j) = val;
                }
            }
        }
    });
}

// ============================================================================
// Top-Level Extended `V` Dispatcher (called by `vec_ops::exec_vec_op`)
// ============================================================================

pub unsafe fn exec_ext_vec_op(a: u64, b: u64, dst: u64, len: u64, op: u64) -> bool {
    match op {
        VEC_F32_SILU => {
            let n = len as usize;
            let pa = a as *const f32;
            let pd = dst as *mut f32;
            for i in 0..n {
                let x = *pa.add(i);
                *pd.add(i) = x / (1.0f32 + (-x).exp());
            }
            true
        }
        VEC_F32_SIGMOID => {
            let n = len as usize;
            let pa = a as *const f32;
            let pd = dst as *mut f32;
            for i in 0..n {
                let x = *pa.add(i);
                *pd.add(i) = 1.0f32 / (1.0f32 + (-x).exp());
            }
            true
        }
        VEC_F32_TO_F16 => {
            let n = len as usize;
            #[cfg(target_arch = "x86_64")]
            if std::is_x86_feature_detected!("f16c") && std::is_x86_feature_detected!("avx2") {
                f32_to_f16_avx2(a as *const f32, dst as *mut u16, n);
                return true;
            }
            let pa = a as *const f32;
            let pd = dst as *mut u16;
            for i in 0..n {
                *pd.add(i) = f32_to_f16(*pa.add(i)).to_le();
            }
            true
        }
        VEC_F16_TO_F32 => {
            let n = len as usize;
            #[cfg(target_arch = "x86_64")]
            if std::is_x86_feature_detected!("f16c") && std::is_x86_feature_detected!("avx2") {
                f16_to_f32_avx2(a as *const u16, dst as *mut f32, n);
                return true;
            }
            let pa = a as *const u16;
            let pd = dst as *mut f32;
            for i in 0..n {
                *pd.add(i) = f16_to_f32(u16::from_le(*pa.add(i)));
            }
            true
        }
        _ => {
            let tag = op & 0xFF00;
            let ty = op & 0x3F;
            let w_cap = (op >> 16) as usize;
            if tag == VEC_QMATMUL_TAG {
                let (m, n, k) = decode_gemm_dims(len);
                exec_qmatmul(
                    a as *const f32,
                    b as *const u8,
                    dst as *mut f32,
                    m as usize,
                    n as usize,
                    k as usize,
                    ty,
                    w_cap,
                );
                return true;
            }
            if tag == VEC_QDEQUANT_ROW_TAG {
                let k = len as usize;
                if let Some(rb) = ggml_row_bytes(ty, k) {
                    if w_cap == 0 || rb <= w_cap {
                        dequantize_row(ty, a as *const u8, dst as *mut f32, k);
                    }
                }
                return true;
            }
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn prng(state: &mut u64) -> u64 {
        *state = state.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }

    fn rand_f32(state: &mut u64) -> f32 {
        let u = (prng(state) >> 40) as f32 / ((1u32 << 24) as f32);
        u * 2.0 - 1.0
    }

    #[test]
    fn test_f16_roundtrip_and_silu_sigmoid() {
        let vals = [0.0f32, -0.0, 1.0, -1.0, 0.5, -0.25, 3.140625, 65504.0, 1e-4, -1e-4];
        for &v in &vals {
            let h = f32_to_f16(v);
            let back = f16_to_f32(h);
            assert!((v - back).abs() <= v.abs() * 1e-3 + 1e-6, "v={} back={}", v, back);
        }
        let mut x = [-2.0f32, -0.5, 0.0, 0.5, 2.0, 4.0, -4.0, 1.25];
        let mut out = [0.0f32; 8];
        unsafe {
            assert!(exec_ext_vec_op(x.as_ptr() as u64, 0, out.as_mut_ptr() as u64, 8, VEC_F32_SILU));
        }
        for i in 0..8 {
            let exp = x[i] / (1.0 + (-x[i]).exp());
            assert!((out[i] - exp).abs() < 1e-6);
        }
        unsafe {
            assert!(exec_ext_vec_op(x.as_ptr() as u64, 0, out.as_mut_ptr() as u64, 8, VEC_F32_SIGMOID));
        }
        for i in 0..8 {
            let exp = 1.0 / (1.0 + (-x[i]).exp());
            assert!((out[i] - exp).abs() < 1e-6);
        }
        let mut hbuf = [0u16; 8];
        let mut fbuf = [0.0f32; 8];
        unsafe {
            assert!(exec_ext_vec_op(x.as_ptr() as u64, 0, hbuf.as_mut_ptr() as u64, 8, VEC_F32_TO_F16));
            assert!(exec_ext_vec_op(hbuf.as_ptr() as u64, 0, fbuf.as_mut_ptr() as u64, 8, VEC_F16_TO_F32));
        }
        for i in 0..8 {
            assert!((x[i] - fbuf[i]).abs() < 1e-3, "x={} fbuf={}", x[i], fbuf[i]);
        }
        x[0] = 0.0;
    }

    #[test]
    fn test_all_12_ggml_qmatmul_avx2_vs_scalar_parity() {
        let all_types = [
            GGML_TYPE_F32,
            GGML_TYPE_F16,
            GGML_TYPE_BF16,
            GGML_TYPE_Q4_0,
            GGML_TYPE_Q8_0,
            GGML_TYPE_Q3_K,
            GGML_TYPE_Q4_K,
            GGML_TYPE_Q5_K,
            GGML_TYPE_Q6_K,
            GGML_TYPE_IQ4_NL,
            GGML_TYPE_IQ3_S,
            GGML_TYPE_IQ4_XS,
        ];
        let m = 2usize;
        let n = 20usize;
        let k = 512usize; // 2 superblocks of 256, 16 blocks of 32
        let mut rng = 0x1234_5678_9abc_def0u64;
        let a: Vec<f32> = (0..m * k).map(|_| rand_f32(&mut rng)).collect();

        for &ty in &all_types {
            let rb = ggml_row_bytes(ty, k).expect("valid row_bytes");
            let mut w = vec![0u8; n * rb];
            for b in &mut w {
                *b = (prng(&mut rng) & 0xFF) as u8;
            }
            // Replace f16/f32/bf16 scales with finite well-behaved values so random bytes don't form NaN/Inf
            let (blk_elems, blk_bytes) = ggml_block_info(ty).unwrap();
            let nb = k / blk_elems;
            for r in 0..n {
                for bi in 0..nb {
                    let off = r * rb + bi * blk_bytes;
                    let d_h = f32_to_f16(0.05 + 0.01 * ((r + bi) % 7) as f32).to_le_bytes();
                    let dmin_h = f32_to_f16(0.02 + 0.01 * ((r + bi) % 5) as f32).to_le_bytes();
                    match ty {
                        GGML_TYPE_F32 => {
                            let v = rand_f32(&mut rng).to_le_bytes();
                            w[off..off + 4].copy_from_slice(&v);
                        }
                        GGML_TYPE_F16 => w[off..off + 2].copy_from_slice(&d_h),
                        GGML_TYPE_BF16 => {
                            let bits = rand_f32(&mut rng).to_bits();
                            let b16 = ((bits >> 16) as u16).to_le_bytes();
                            w[off..off + 2].copy_from_slice(&b16);
                        }
                        GGML_TYPE_Q4_0 | GGML_TYPE_Q8_0 | GGML_TYPE_IQ4_NL | GGML_TYPE_IQ4_XS
                        | GGML_TYPE_IQ3_S => {
                            w[off..off + 2].copy_from_slice(&d_h);
                        }
                        GGML_TYPE_Q3_K => {
                            w[off + 108..off + 110].copy_from_slice(&d_h);
                        }
                        GGML_TYPE_Q4_K | GGML_TYPE_Q5_K => {
                            w[off..off + 2].copy_from_slice(&d_h);
                            w[off + 2..off + 4].copy_from_slice(&dmin_h);
                        }
                        GGML_TYPE_Q6_K => {
                            w[off + 208..off + 210].copy_from_slice(&d_h);
                        }
                        _ => {}
                    }
                }
            }

            let mut c_avx = vec![0.0f32; m * n];
            let mut c_ref = vec![0.0f32; m * n];
            let packed = ((m as u64) & 0xFFFFF)
                | (((n as u64) & 0xFFFFF) << 20)
                | (((k as u64) & 0xFFFFF) << 40);
            let op = VEC_QMATMUL_TAG | ty | (((n * rb) as u64) << 16);
            unsafe {
                assert!(exec_ext_vec_op(
                    a.as_ptr() as u64,
                    w.as_ptr() as u64,
                    c_avx.as_mut_ptr() as u64,
                    packed,
                    op
                ));
                for row in 0..m {
                    for j in 0..n {
                        c_ref[row * n + j] =
                            dot_quant_row_scalar(ty, w.as_ptr().add(j * rb), a.as_ptr().add(row * k), k);
                    }
                }
            }
            let mut max_rel = 0.0f32;
            for row in 0..m {
                let x_row = &a[row * k..(row + 1) * k];
                let x_norm: f32 = x_row.iter().map(|v| v * v).sum::<f32>().sqrt().max(1.0);
                for j in 0..n {
                    let i = row * n + j;
                    let mut w_dq = vec![0.0f32; k];
                    unsafe {
                        dequantize_row(ty, w.as_ptr().add(j * rb), w_dq.as_mut_ptr(), k);
                    }
                    let w_norm: f32 = w_dq.iter().map(|v| v * v).sum::<f32>().sqrt().max(1.0);
                    let err = (c_avx[i] - c_ref[i]).abs();
                    let rel = err / (x_norm * w_norm);
                    if rel > max_rel {
                        max_rel = rel;
                    }
                }
            }
            // Exact for F32/F16/BF16 (<1e-5), and <2e-3 of ||x||*||w|| for Q8_K/Q8_0 activation quantization!
            let tol = if matches!(ty, GGML_TYPE_F32 | GGML_TYPE_F16 | GGML_TYPE_BF16) {
                1e-5
            } else {
                2e-3
            };
            assert!(
                max_rel < tol,
                "ggml type {} AVX2 vs scalar max_rel={} (tol={})",
                ty,
                max_rel,
                tol
            );

            // Also verify VEC_QDEQUANT_ROW matches dequantize_row exact
            let mut dq1 = vec![0.0f32; k];
            let mut dq2 = vec![0.0f32; k];
            let dq_op = VEC_QDEQUANT_ROW_TAG | ty | ((rb as u64) << 16);
            unsafe {
                assert!(exec_ext_vec_op(
                    w.as_ptr() as u64,
                    0,
                    dq1.as_mut_ptr() as u64,
                    k as u64,
                    dq_op
                ));
                dequantize_row(ty, w.as_ptr(), dq2.as_mut_ptr(), k);
            }
            for i in 0..k {
                assert!((dq1[i] - dq2[i]).abs() <= 1e-6, "dequant mismatch ty={} i={}", ty, i);
            }
        }
    }
}
