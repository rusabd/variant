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

#[cfg(target_arch = "aarch64")]
#[path = "qops_neon.rs"]
mod neon;

pub const VEC_F32_SILU: u64 = 22;
pub const VEC_F32_TO_F16: u64 = 23;
pub const VEC_F16_TO_F32: u64 = 24;
pub const VEC_F32_SIGMOID: u64 = 25;
pub const VEC_DELTANET_BATCH: u64 = 26;
pub const VEC_GQA_BATCH: u64 = 27;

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
    if matches!(
        op,
        VEC_F32_SILU
            | VEC_F32_TO_F16
            | VEC_F16_TO_F32
            | VEC_F32_SIGMOID
            | VEC_DELTANET_BATCH
            | VEC_GQA_BATCH
    ) {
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

#[inline(always)]
unsafe fn decode_scales_mins_k4(p: *const u8) -> ([u8; 8], [u8; 8]) {
    let utmp0 = read_u32_le(p);
    let utmp1 = read_u32_le(p.add(4));
    let utmp2 = read_u32_le(p.add(8));
    let s_lo = utmp0 & 0x3f3f_3f3f;
    let m_lo = utmp1 & 0x3f3f_3f3f;
    let s_hi = (utmp2 & 0x0f0f_0f0f) | (((utmp0 >> 6) & 0x0303_0303) << 4);
    let m_hi = ((utmp2 >> 4) & 0x0f0f_0f0f) | (((utmp1 >> 6) & 0x0303_0303) << 4);
    let a = s_lo.to_le_bytes();
    let b = s_hi.to_le_bytes();
    let c = m_lo.to_le_bytes();
    let d = m_hi.to_le_bytes();
    (
        [a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]],
        [c[0], c[1], c[2], c[3], d[0], d[1], d[2], d[3]],
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
#[inline]
unsafe fn f16_to_f32_f16c(bits: u16) -> f32 {
    use std::arch::x86_64::*;
    _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(bits as i32)))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn quantize_f32_to_q8_k_avx2(x: &[f32], out: &mut [BlockQ8K]) {
    use std::arch::x86_64::*;
    let nb = x.len() / 256;
    let ones_u8 = _mm256_set1_epi8(1);
    for i in 0..nb {
        let base = x.as_ptr().add(i * 256);
        let mut vmax0 = _mm256_loadu_ps(base);
        let mut vmin0 = vmax0;
        let mut vmax1 = _mm256_loadu_ps(base.add(8));
        let mut vmin1 = vmax1;
        let mut vmax2 = _mm256_loadu_ps(base.add(16));
        let mut vmin2 = vmax2;
        let mut vmax3 = _mm256_loadu_ps(base.add(24));
        let mut vmin3 = vmax3;
        let mut off = 32usize;
        while off < 256 {
            let v0 = _mm256_loadu_ps(base.add(off));
            let v1 = _mm256_loadu_ps(base.add(off + 8));
            let v2 = _mm256_loadu_ps(base.add(off + 16));
            let v3 = _mm256_loadu_ps(base.add(off + 24));
            vmax0 = _mm256_max_ps(vmax0, v0);
            vmin0 = _mm256_min_ps(vmin0, v0);
            vmax1 = _mm256_max_ps(vmax1, v1);
            vmin1 = _mm256_min_ps(vmin1, v1);
            vmax2 = _mm256_max_ps(vmax2, v2);
            vmin2 = _mm256_min_ps(vmin2, v2);
            vmax3 = _mm256_max_ps(vmax3, v3);
            vmin3 = _mm256_min_ps(vmin3, v3);
            off += 32;
        }
        let vmax = _mm256_max_ps(_mm256_max_ps(vmax0, vmax1), _mm256_max_ps(vmax2, vmax3));
        let vmin = _mm256_min_ps(_mm256_min_ps(vmin0, vmin1), _mm256_min_ps(vmin2, vmin3));
        let mut max_arr = [0.0f32; 8];
        let mut min_arr = [0.0f32; 8];
        _mm256_storeu_ps(max_arr.as_mut_ptr(), vmax);
        _mm256_storeu_ps(min_arr.as_mut_ptr(), vmin);
        let mut hi = max_arr[0];
        let mut lo = min_arr[0];
        for lane in 1..8 {
            if max_arr[lane] > hi { hi = max_arr[lane]; }
            if min_arr[lane] < lo { lo = min_arr[lane]; }
        }
        let max_val = if -lo > hi { lo } else { hi };
        let amax = max_val.abs();
        let blk = &mut out[i];
        if amax == 0.0 {
            blk.d = 0.0;
            blk.qs = [0; 256];
            blk.bsums = [0; 16];
            continue;
        }
        let iscale = -127.0f32 / max_val;
        let viscale = _mm256_set1_ps(iscale);
        blk.d = 1.0f32 / iscale;
        let dst_qs = blk.qs.as_mut_ptr();
        for g in 0..8 {
            let p = base.add(g * 32);
            let i0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(p), viscale));
            let i1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(p.add(8)), viscale));
            let i2 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(p.add(16)), viscale));
            let i3 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(p.add(24)), viscale));
            let q0 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
            let q1 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i2, i3), 0xD8);
            let b = _mm256_max_epi8(
                _mm256_permute4x64_epi64(_mm256_packs_epi16(q0, q1), 0xD8),
                _mm256_set1_epi8(-127),
            );
            _mm256_storeu_si256(dst_qs.add(g * 32) as *mut __m256i, b);
            let s16 = _mm256_maddubs_epi16(ones_u8, b);
            let h1 = _mm256_hadd_epi16(s16, s16);
            let h2 = _mm256_hadd_epi16(h1, h1);
            let h3 = _mm256_hadd_epi16(h2, h2);
            blk.bsums[g * 2] = _mm256_extract_epi16(h3, 0) as i16;
            blk.bsums[g * 2 + 1] = _mm256_extract_epi16(h3, 8) as i16;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn quantize_f32_to_q8_0_avx2(x: &[f32], out: &mut [BlockQ80]) {
    use std::arch::x86_64::*;
    let nb = x.len() / 32;
    let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFFu32 as i32));
    for i in 0..nb {
        let p = x.as_ptr().add(i * 32);
        let v0 = _mm256_loadu_ps(p);
        let v1 = _mm256_loadu_ps(p.add(8));
        let v2 = _mm256_loadu_ps(p.add(16));
        let v3 = _mm256_loadu_ps(p.add(24));
        let m01 = _mm256_max_ps(_mm256_and_ps(v0, abs_mask), _mm256_and_ps(v1, abs_mask));
        let m23 = _mm256_max_ps(_mm256_and_ps(v2, abs_mask), _mm256_and_ps(v3, abs_mask));
        let m = _mm256_max_ps(m01, m23);
        let m128 = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
        let m64 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
        let m32 = _mm_max_ss(m64, _mm_shuffle_ps(m64, m64, 1));
        let amax = _mm_cvtss_f32(m32);
        let blk = &mut out[i];
        let d = amax / 127.0f32;
        let id = if d != 0.0 { 1.0f32 / d } else { 0.0 };
        blk.d = d;
        let vid = _mm256_set1_ps(id);
        let i0 = _mm256_cvtps_epi32(_mm256_mul_ps(v0, vid));
        let i1 = _mm256_cvtps_epi32(_mm256_mul_ps(v1, vid));
        let i2 = _mm256_cvtps_epi32(_mm256_mul_ps(v2, vid));
        let i3 = _mm256_cvtps_epi32(_mm256_mul_ps(v3, vid));
        let q0 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
        let q1 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i2, i3), 0xD8);
        let b = _mm256_permute4x64_epi64(_mm256_packs_epi16(q0, q1), 0xD8);
        _mm256_storeu_si256(blk.qs.as_mut_ptr() as *mut __m256i, b);
    }
}

#[cfg(target_arch = "aarch64")]
#[allow(dead_code)]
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

#[cfg_attr(any(target_arch = "x86_64", target_arch = "aarch64"), allow(dead_code))]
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
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn dot_q4_k_q8_k_avx2(w: *const u8, y: &[BlockQ8K], nb: usize) -> f32 {
    use std::arch::x86_64::*;
    let mut acc = _mm256_setzero_ps();
    let mut sum_min = 0.0f32;
    let m4 = _mm256_set1_epi8(0x0F);
    for i in 0..nb {
        let blk = w.add(i * 144);
        if i + 2 < nb {
            _mm_prefetch(w.add((i + 2) * 144) as *const i8, _MM_HINT_T0);
        }
        let yd = y[i].d;
        let d = yd * f16_to_f32_f16c(read_u16_le(blk));
        let dmin = yd * f16_to_f32_f16c(read_u16_le(blk.add(2)));
        let (sc, mn) = decode_scales_mins_k4(blk.add(4));
        let mut q4 = blk.add(16);
        let mut q8 = y[i].qs.as_ptr();
        let bs = &y[i].bsums;
        let mut sumi_min = 0i32;
        let mut acc_blk = _mm256_setzero_si256();
        let mut is = 0usize;
        for _j in 0..4 {
            let sc1 = sc[is] as i16;
            let sc2 = sc[is + 1] as i16;
            sumi_min += (mn[is] as i32) * (bs[is * 2] as i32 + bs[is * 2 + 1] as i32)
                + (mn[is + 1] as i32) * (bs[is * 2 + 2] as i32 + bs[is * 2 + 3] as i32);

            let q4bits = _mm256_loadu_si256(q4 as *const __m256i);
            let q4l = _mm256_and_si256(q4bits, m4);
            let q4h = _mm256_and_si256(_mm256_srli_epi16(q4bits, 4), m4);

            let q8l = _mm256_loadu_si256(q8 as *const __m256i);
            let q8h = _mm256_loadu_si256(q8.add(32) as *const __m256i);

            let p1 = _mm256_maddubs_epi16(q4l, q8l);
            let p2 = _mm256_maddubs_epi16(q4h, q8h);
            let s1 = _mm256_madd_epi16(_mm256_set1_epi16(sc1), p1);
            let s2 = _mm256_madd_epi16(_mm256_set1_epi16(sc2), p2);
            acc_blk = _mm256_add_epi32(acc_blk, _mm256_add_epi32(s1, s2));

            q4 = q4.add(32);
            q8 = q8.add(64);
            is += 2;
        }
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(acc_blk), acc);
        sum_min += dmin * (sumi_min as f32);
    }
    hsum256_ps(acc) - sum_min
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn dot_q4_k_q8_k_x2_avx2(w0: *const u8, w1: *const u8, y: &[BlockQ8K], nb: usize) -> (f32, f32) {
    use std::arch::x86_64::*;
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut smin0 = 0.0f32;
    let mut smin1 = 0.0f32;
    let m4 = _mm256_set1_epi8(0x0F);
    for i in 0..nb {
        let b0 = w0.add(i * 144);
        let b1 = w1.add(i * 144);
        if i + 2 < nb {
            _mm_prefetch(w0.add((i + 2) * 144) as *const i8, _MM_HINT_T0);
            _mm_prefetch(w1.add((i + 2) * 144) as *const i8, _MM_HINT_T0);
        }
        let yd = y[i].d;
        let d0 = yd * f16_to_f32_f16c(read_u16_le(b0));
        let dm0 = yd * f16_to_f32_f16c(read_u16_le(b0.add(2)));
        let d1 = yd * f16_to_f32_f16c(read_u16_le(b1));
        let dm1 = yd * f16_to_f32_f16c(read_u16_le(b1.add(2)));
        let (sc0, mn0) = decode_scales_mins_k4(b0.add(4));
        let (sc1, mn1) = decode_scales_mins_k4(b1.add(4));
        let mut q4_0 = b0.add(16);
        let mut q4_1 = b1.add(16);
        let mut q8 = y[i].qs.as_ptr();
        let bs = &y[i].bsums;
        let mut smi0 = 0i32;
        let mut smi1 = 0i32;
        let mut ab0 = _mm256_setzero_si256();
        let mut ab1 = _mm256_setzero_si256();
        let mut is = 0usize;
        for _j in 0..4 {
            let bs_a = bs[is * 2] as i32 + bs[is * 2 + 1] as i32;
            let bs_b = bs[is * 2 + 2] as i32 + bs[is * 2 + 3] as i32;
            smi0 += (mn0[is] as i32) * bs_a + (mn0[is + 1] as i32) * bs_b;
            smi1 += (mn1[is] as i32) * bs_a + (mn1[is + 1] as i32) * bs_b;

            let q8l = _mm256_loadu_si256(q8 as *const __m256i);
            let q8h = _mm256_loadu_si256(q8.add(32) as *const __m256i);

            let bits0 = _mm256_loadu_si256(q4_0 as *const __m256i);
            let p0a = _mm256_maddubs_epi16(_mm256_and_si256(bits0, m4), q8l);
            let p0b = _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(bits0, 4), m4), q8h);
            ab0 = _mm256_add_epi32(
                ab0,
                _mm256_add_epi32(
                    _mm256_madd_epi16(_mm256_set1_epi16(sc0[is] as i16), p0a),
                    _mm256_madd_epi16(_mm256_set1_epi16(sc0[is + 1] as i16), p0b),
                ),
            );

            let bits1 = _mm256_loadu_si256(q4_1 as *const __m256i);
            let p1a = _mm256_maddubs_epi16(_mm256_and_si256(bits1, m4), q8l);
            let p1b = _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(bits1, 4), m4), q8h);
            ab1 = _mm256_add_epi32(
                ab1,
                _mm256_add_epi32(
                    _mm256_madd_epi16(_mm256_set1_epi16(sc1[is] as i16), p1a),
                    _mm256_madd_epi16(_mm256_set1_epi16(sc1[is + 1] as i16), p1b),
                ),
            );

            q4_0 = q4_0.add(32);
            q4_1 = q4_1.add(32);
            q8 = q8.add(64);
            is += 2;
        }
        acc0 = _mm256_fmadd_ps(_mm256_set1_ps(d0), _mm256_cvtepi32_ps(ab0), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_set1_ps(d1), _mm256_cvtepi32_ps(ab1), acc1);
        smin0 += dm0 * (smi0 as f32);
        smin1 += dm1 * (smi1 as f32);
    }
    (hsum256_ps(acc0) - smin0, hsum256_ps(acc1) - smin1)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn dot_q4_k_q8_k_m4_avx2(w: *const u8, y: [*const BlockQ8K; 4], nb: usize) -> [f32; 4] {
    use std::arch::x86_64::*;
    let mut acc = [_mm256_setzero_ps(); 4];
    let mut smin = [0.0f32; 4];
    let m4 = _mm256_set1_epi8(0x0F);
    for i in 0..nb {
        let blk = w.add(i * 144);
        if i + 2 < nb {
            let p = w.add((i + 2) * 144) as *const i8;
            _mm_prefetch(p, _MM_HINT_T0);
            _mm_prefetch(p.add(64), _MM_HINT_T0);
            _mm_prefetch(p.add(128), _MM_HINT_T0);
        }
        let d_w = f16_to_f32_f16c(read_u16_le(blk));
        let dm_w = f16_to_f32_f16c(read_u16_le(blk.add(2)));
        let (sc, mn) = decode_scales_mins_k4(blk.add(4));
        let mut q4 = blk.add(16);
        let mut ab = [_mm256_setzero_si256(); 4];
        let mut smi = [0i32; 4];
        let mut is = 0usize;
        for _j in 0..4 {
            let sv1 = _mm256_set1_epi16(sc[is] as i16);
            let sv2 = _mm256_set1_epi16(sc[is + 1] as i16);
            let mn1 = mn[is] as i32;
            let mn2 = mn[is + 1] as i32;
            let q4bits = _mm256_loadu_si256(q4 as *const __m256i);
            let q4l = _mm256_and_si256(q4bits, m4);
            let q4h = _mm256_and_si256(_mm256_srli_epi16(q4bits, 4), m4);
            let q8_off = is * 32;
            for t in 0..4 {
                let yt = &*y[t].add(i);
                smi[t] += mn1 * (yt.bsums[is * 2] as i32 + yt.bsums[is * 2 + 1] as i32)
                    + mn2 * (yt.bsums[is * 2 + 2] as i32 + yt.bsums[is * 2 + 3] as i32);
                let q8p = yt.qs.as_ptr().add(q8_off);
                let p1 = _mm256_maddubs_epi16(q4l, _mm256_loadu_si256(q8p as *const __m256i));
                let p2 = _mm256_maddubs_epi16(q4h, _mm256_loadu_si256(q8p.add(32) as *const __m256i));
                ab[t] = _mm256_add_epi32(ab[t], _mm256_add_epi32(_mm256_madd_epi16(sv1, p1), _mm256_madd_epi16(sv2, p2)));
            }
            q4 = q4.add(32);
            is += 2;
        }
        for t in 0..4 {
            let yd = (*y[t].add(i)).d;
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(yd * d_w), _mm256_cvtepi32_ps(ab[t]), acc[t]);
            smin[t] += (yd * dm_w) * (smi[t] as f32);
        }
    }
    [
        hsum256_ps(acc[0]) - smin[0],
        hsum256_ps(acc[1]) - smin[1],
        hsum256_ps(acc[2]) - smin[2],
        hsum256_ps(acc[3]) - smin[3],
    ]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn dot_q4_k_q8_k_m8_avx2(w: *const u8, y: [*const BlockQ8K; 8], nb: usize) -> [f32; 8] {
    use std::arch::x86_64::*;
    let mut acc = [_mm256_setzero_ps(); 8];
    let mut smin = [0.0f32; 8];
    let m4 = _mm256_set1_epi8(0x0F);
    for i in 0..nb {
        let blk = w.add(i * 144);
        if i + 2 < nb {
            let p = w.add((i + 2) * 144) as *const i8;
            _mm_prefetch(p, _MM_HINT_T0);
            _mm_prefetch(p.add(64), _MM_HINT_T0);
            _mm_prefetch(p.add(128), _MM_HINT_T0);
        }
        let d_w = f16_to_f32_f16c(read_u16_le(blk));
        let dm_w = f16_to_f32_f16c(read_u16_le(blk.add(2)));
        let (sc, mn) = decode_scales_mins_k4(blk.add(4));
        let mut q4 = blk.add(16);
        let mut ab = [_mm256_setzero_si256(); 8];
        let mut smi = [0i32; 8];
        let mut is = 0usize;
        for _j in 0..4 {
            let sv1 = _mm256_set1_epi16(sc[is] as i16);
            let sv2 = _mm256_set1_epi16(sc[is + 1] as i16);
            let mn1 = mn[is] as i32;
            let mn2 = mn[is + 1] as i32;
            let q4bits = _mm256_loadu_si256(q4 as *const __m256i);
            let q4l = _mm256_and_si256(q4bits, m4);
            let q4h = _mm256_and_si256(_mm256_srli_epi16(q4bits, 4), m4);
            let q8_off = is * 32;
            for t in 0..8 {
                let yt = &*y[t].add(i);
                smi[t] += mn1 * (yt.bsums[is * 2] as i32 + yt.bsums[is * 2 + 1] as i32)
                    + mn2 * (yt.bsums[is * 2 + 2] as i32 + yt.bsums[is * 2 + 3] as i32);
                let q8p = yt.qs.as_ptr().add(q8_off);
                let p1 = _mm256_maddubs_epi16(q4l, _mm256_loadu_si256(q8p as *const __m256i));
                let p2 = _mm256_maddubs_epi16(q4h, _mm256_loadu_si256(q8p.add(32) as *const __m256i));
                ab[t] = _mm256_add_epi32(ab[t], _mm256_add_epi32(_mm256_madd_epi16(sv1, p1), _mm256_madd_epi16(sv2, p2)));
            }
            q4 = q4.add(32);
            is += 2;
        }
        for t in 0..8 {
            let yd = (*y[t].add(i)).d;
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(yd * d_w), _mm256_cvtepi32_ps(ab[t]), acc[t]);
            smin[t] += (yd * dm_w) * (smi[t] as f32);
        }
    }
    [
        hsum256_ps(acc[0]) - smin[0], hsum256_ps(acc[1]) - smin[1],
        hsum256_ps(acc[2]) - smin[2], hsum256_ps(acc[3]) - smin[3],
        hsum256_ps(acc[4]) - smin[4], hsum256_ps(acc[5]) - smin[5],
        hsum256_ps(acc[6]) - smin[6], hsum256_ps(acc[7]) - smin[7],
    ]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn dot_q5_k_q8_k_avx2(w: *const u8, y: &[BlockQ8K], nb: usize) -> f32 {
    use std::arch::x86_64::*;
    let mut acc = _mm256_setzero_ps();
    let mut sum_min = 0.0f32;
    let m4 = _mm256_set1_epi8(0x0F);
    let m1 = _mm256_set1_epi8(0x01);
    let m2 = _mm256_set1_epi8(0x02);
    for i in 0..nb {
        let blk = w.add(i * 176);
        if i + 2 < nb {
            _mm_prefetch(w.add((i + 2) * 176) as *const i8, _MM_HINT_T0);
        }
        let yd = y[i].d;
        let d = yd * f16_to_f32_f16c(read_u16_le(blk));
        let dmin = yd * f16_to_f32_f16c(read_u16_le(blk.add(2)));
        let (sc, mn) = decode_scales_mins_k4(blk.add(4));
        let mut qh_vec = _mm256_loadu_si256(blk.add(16) as *const __m256i);
        let mut ql = blk.add(48);
        let mut q8 = y[i].qs.as_ptr();
        let bs = &y[i].bsums;
        let mut sumi_min = 0i32;
        let mut acc_blk = _mm256_setzero_si256();
        let mut is = 0usize;
        for _j in 0..4 {
            let sc1 = sc[is] as i16;
            let sc2 = sc[is + 1] as i16;
            sumi_min += (mn[is] as i32) * (bs[is * 2] as i32 + bs[is * 2 + 1] as i32)
                + (mn[is + 1] as i32) * (bs[is * 2 + 2] as i32 + bs[is * 2 + 3] as i32);

            let qlv = _mm256_loadu_si256(ql as *const __m256i);
            let hb1 = _mm256_slli_epi16(_mm256_and_si256(qh_vec, m1), 4);
            let hb2 = _mm256_slli_epi16(_mm256_and_si256(qh_vec, m2), 3);
            let q5l = _mm256_or_si256(_mm256_and_si256(qlv, m4), hb1);
            let q5h = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(qlv, 4), m4), hb2);

            let q8l = _mm256_loadu_si256(q8 as *const __m256i);
            let q8h = _mm256_loadu_si256(q8.add(32) as *const __m256i);

            let p1 = _mm256_maddubs_epi16(q5l, q8l);
            let p2 = _mm256_maddubs_epi16(q5h, q8h);
            let s1 = _mm256_madd_epi16(_mm256_set1_epi16(sc1), p1);
            let s2 = _mm256_madd_epi16(_mm256_set1_epi16(sc2), p2);
            acc_blk = _mm256_add_epi32(acc_blk, _mm256_add_epi32(s1, s2));

            ql = ql.add(32);
            q8 = q8.add(64);
            is += 2;
            qh_vec = _mm256_srli_epi16(qh_vec, 2);
        }
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(acc_blk), acc);
        sum_min += dmin * (sumi_min as f32);
    }
    hsum256_ps(acc) - sum_min
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn dot_q5_k_q8_k_x2_avx2(w0: *const u8, w1: *const u8, y: &[BlockQ8K], nb: usize) -> (f32, f32) {
    use std::arch::x86_64::*;
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut smin0 = 0.0f32;
    let mut smin1 = 0.0f32;
    let m4 = _mm256_set1_epi8(0x0F);
    let m1 = _mm256_set1_epi8(0x01);
    let m2 = _mm256_set1_epi8(0x02);
    for i in 0..nb {
        let b0 = w0.add(i * 176);
        let b1 = w1.add(i * 176);
        if i + 2 < nb {
            let p0 = w0.add((i + 2) * 176) as *const i8;
            let p1 = w1.add((i + 2) * 176) as *const i8;
            _mm_prefetch(p0, _MM_HINT_T0);
            _mm_prefetch(p0.add(64), _MM_HINT_T0);
            _mm_prefetch(p0.add(128), _MM_HINT_T0);
            _mm_prefetch(p1, _MM_HINT_T0);
            _mm_prefetch(p1.add(64), _MM_HINT_T0);
            _mm_prefetch(p1.add(128), _MM_HINT_T0);
        }
        let yd = y[i].d;
        let d0 = yd * f16_to_f32_f16c(read_u16_le(b0));
        let dm0 = yd * f16_to_f32_f16c(read_u16_le(b0.add(2)));
        let d1 = yd * f16_to_f32_f16c(read_u16_le(b1));
        let dm1 = yd * f16_to_f32_f16c(read_u16_le(b1.add(2)));
        let (sc0, mn0) = decode_scales_mins_k4(b0.add(4));
        let (sc1, mn1) = decode_scales_mins_k4(b1.add(4));
        let mut qh0 = _mm256_loadu_si256(b0.add(16) as *const __m256i);
        let mut qh1 = _mm256_loadu_si256(b1.add(16) as *const __m256i);
        let mut ql0 = b0.add(48);
        let mut ql1 = b1.add(48);
        let mut q8 = y[i].qs.as_ptr();
        let bs = &y[i].bsums;
        let mut smi0 = 0i32;
        let mut smi1 = 0i32;
        let mut ab0_a = _mm256_setzero_si256();
        let mut ab0_b = _mm256_setzero_si256();
        let mut ab1_a = _mm256_setzero_si256();
        let mut ab1_b = _mm256_setzero_si256();
        let mut is = 0usize;
        for _j in 0..4 {
            let bs_a = bs[is * 2] as i32 + bs[is * 2 + 1] as i32;
            let bs_b = bs[is * 2 + 2] as i32 + bs[is * 2 + 3] as i32;
            smi0 += (mn0[is] as i32) * bs_a + (mn0[is + 1] as i32) * bs_b;
            smi1 += (mn1[is] as i32) * bs_a + (mn1[is + 1] as i32) * bs_b;

            let q8l = _mm256_loadu_si256(q8 as *const __m256i);
            let q8h = _mm256_loadu_si256(q8.add(32) as *const __m256i);

            let v0 = _mm256_loadu_si256(ql0 as *const __m256i);
            let q5l0 = _mm256_or_si256(_mm256_and_si256(v0, m4), _mm256_slli_epi16(_mm256_and_si256(qh0, m1), 4));
            let q5h0 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(v0, 4), m4), _mm256_slli_epi16(_mm256_and_si256(qh0, m2), 3));
            ab0_a = _mm256_add_epi32(ab0_a, _mm256_madd_epi16(_mm256_set1_epi16(sc0[is] as i16), _mm256_maddubs_epi16(q5l0, q8l)));
            ab0_b = _mm256_add_epi32(ab0_b, _mm256_madd_epi16(_mm256_set1_epi16(sc0[is + 1] as i16), _mm256_maddubs_epi16(q5h0, q8h)));

            let v1 = _mm256_loadu_si256(ql1 as *const __m256i);
            let q5l1 = _mm256_or_si256(_mm256_and_si256(v1, m4), _mm256_slli_epi16(_mm256_and_si256(qh1, m1), 4));
            let q5h1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(v1, 4), m4), _mm256_slli_epi16(_mm256_and_si256(qh1, m2), 3));
            ab1_a = _mm256_add_epi32(ab1_a, _mm256_madd_epi16(_mm256_set1_epi16(sc1[is] as i16), _mm256_maddubs_epi16(q5l1, q8l)));
            ab1_b = _mm256_add_epi32(ab1_b, _mm256_madd_epi16(_mm256_set1_epi16(sc1[is + 1] as i16), _mm256_maddubs_epi16(q5h1, q8h)));

            ql0 = ql0.add(32);
            ql1 = ql1.add(32);
            q8 = q8.add(64);
            is += 2;
            qh0 = _mm256_srli_epi16(qh0, 2);
            qh1 = _mm256_srli_epi16(qh1, 2);
        }
        acc0 = _mm256_fmadd_ps(_mm256_set1_ps(d0), _mm256_cvtepi32_ps(_mm256_add_epi32(ab0_a, ab0_b)), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_set1_ps(d1), _mm256_cvtepi32_ps(_mm256_add_epi32(ab1_a, ab1_b)), acc1);
        smin0 += dm0 * (smi0 as f32);
        smin1 += dm1 * (smi1 as f32);
    }
    (hsum256_ps(acc0) - smin0, hsum256_ps(acc1) - smin1)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn dot_q5_k_q8_k_m4_avx2(w: *const u8, y: [*const BlockQ8K; 4], nb: usize) -> [f32; 4] {
    use std::arch::x86_64::*;
    let mut acc = [_mm256_setzero_ps(); 4];
    let mut smin = [0.0f32; 4];
    let m4 = _mm256_set1_epi8(0x0F);
    let m1 = _mm256_set1_epi8(0x01);
    let m2 = _mm256_set1_epi8(0x02);
    for i in 0..nb {
        let blk = w.add(i * 176);
        if i + 2 < nb {
            let p = w.add((i + 2) * 176) as *const i8;
            _mm_prefetch(p, _MM_HINT_T0);
            _mm_prefetch(p.add(64), _MM_HINT_T0);
            _mm_prefetch(p.add(128), _MM_HINT_T0);
        }
        let d_w = f16_to_f32_f16c(read_u16_le(blk));
        let dm_w = f16_to_f32_f16c(read_u16_le(blk.add(2)));
        let (sc, mn) = decode_scales_mins_k4(blk.add(4));
        let mut qh_vec = _mm256_loadu_si256(blk.add(16) as *const __m256i);
        let mut ql = blk.add(48);
        let mut ab = [_mm256_setzero_si256(); 4];
        let mut smi = [0i32; 4];
        let mut is = 0usize;
        for _j in 0..4 {
            let sv1 = _mm256_set1_epi16(sc[is] as i16);
            let sv2 = _mm256_set1_epi16(sc[is + 1] as i16);
            let mn1 = mn[is] as i32;
            let mn2 = mn[is + 1] as i32;
            let qlv = _mm256_loadu_si256(ql as *const __m256i);
            let hb1 = _mm256_slli_epi16(_mm256_and_si256(qh_vec, m1), 4);
            let hb2 = _mm256_slli_epi16(_mm256_and_si256(qh_vec, m2), 3);
            let q5l = _mm256_or_si256(_mm256_and_si256(qlv, m4), hb1);
            let q5h = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(qlv, 4), m4), hb2);
            let q8_off = is * 32;
            for t in 0..4 {
                let yt = &*y[t].add(i);
                smi[t] += mn1 * (yt.bsums[is * 2] as i32 + yt.bsums[is * 2 + 1] as i32)
                    + mn2 * (yt.bsums[is * 2 + 2] as i32 + yt.bsums[is * 2 + 3] as i32);
                let q8p = yt.qs.as_ptr().add(q8_off);
                let p1 = _mm256_maddubs_epi16(q5l, _mm256_loadu_si256(q8p as *const __m256i));
                let p2 = _mm256_maddubs_epi16(q5h, _mm256_loadu_si256(q8p.add(32) as *const __m256i));
                ab[t] = _mm256_add_epi32(ab[t], _mm256_add_epi32(_mm256_madd_epi16(sv1, p1), _mm256_madd_epi16(sv2, p2)));
            }
            ql = ql.add(32);
            is += 2;
            qh_vec = _mm256_srli_epi16(qh_vec, 2);
        }
        for t in 0..4 {
            let yd = (*y[t].add(i)).d;
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(yd * d_w), _mm256_cvtepi32_ps(ab[t]), acc[t]);
            smin[t] += (yd * dm_w) * (smi[t] as f32);
        }
    }
    [
        hsum256_ps(acc[0]) - smin[0],
        hsum256_ps(acc[1]) - smin[1],
        hsum256_ps(acc[2]) - smin[2],
        hsum256_ps(acc[3]) - smin[3],
    ]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn dot_q5_k_q8_k_m8_avx2(w: *const u8, y: [*const BlockQ8K; 8], nb: usize) -> [f32; 8] {
    use std::arch::x86_64::*;
    let mut acc = [_mm256_setzero_ps(); 8];
    let mut smin = [0.0f32; 8];
    let m4 = _mm256_set1_epi8(0x0F);
    let m1 = _mm256_set1_epi8(0x01);
    let m2 = _mm256_set1_epi8(0x02);
    for i in 0..nb {
        let blk = w.add(i * 176);
        if i + 2 < nb {
            let p = w.add((i + 2) * 176) as *const i8;
            _mm_prefetch(p, _MM_HINT_T0);
            _mm_prefetch(p.add(64), _MM_HINT_T0);
            _mm_prefetch(p.add(128), _MM_HINT_T0);
        }
        let d_w = f16_to_f32_f16c(read_u16_le(blk));
        let dm_w = f16_to_f32_f16c(read_u16_le(blk.add(2)));
        let (sc, mn) = decode_scales_mins_k4(blk.add(4));
        let mut qh_vec = _mm256_loadu_si256(blk.add(16) as *const __m256i);
        let mut ql = blk.add(48);
        let mut ab = [_mm256_setzero_si256(); 8];
        let mut smi = [0i32; 8];
        let mut is = 0usize;
        for _j in 0..4 {
            let sv1 = _mm256_set1_epi16(sc[is] as i16);
            let sv2 = _mm256_set1_epi16(sc[is + 1] as i16);
            let mn1 = mn[is] as i32;
            let mn2 = mn[is + 1] as i32;
            let qlv = _mm256_loadu_si256(ql as *const __m256i);
            let hb1 = _mm256_slli_epi16(_mm256_and_si256(qh_vec, m1), 4);
            let hb2 = _mm256_slli_epi16(_mm256_and_si256(qh_vec, m2), 3);
            let q5l = _mm256_or_si256(_mm256_and_si256(qlv, m4), hb1);
            let q5h = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(qlv, 4), m4), hb2);
            let q8_off = is * 32;
            for t in 0..8 {
                let yt = &*y[t].add(i);
                smi[t] += mn1 * (yt.bsums[is * 2] as i32 + yt.bsums[is * 2 + 1] as i32)
                    + mn2 * (yt.bsums[is * 2 + 2] as i32 + yt.bsums[is * 2 + 3] as i32);
                let q8p = yt.qs.as_ptr().add(q8_off);
                let p1 = _mm256_maddubs_epi16(q5l, _mm256_loadu_si256(q8p as *const __m256i));
                let p2 = _mm256_maddubs_epi16(q5h, _mm256_loadu_si256(q8p.add(32) as *const __m256i));
                ab[t] = _mm256_add_epi32(ab[t], _mm256_add_epi32(_mm256_madd_epi16(sv1, p1), _mm256_madd_epi16(sv2, p2)));
            }
            ql = ql.add(32);
            is += 2;
            qh_vec = _mm256_srli_epi16(qh_vec, 2);
        }
        for t in 0..8 {
            let yd = (*y[t].add(i)).d;
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(yd * d_w), _mm256_cvtepi32_ps(ab[t]), acc[t]);
            smin[t] += (yd * dm_w) * (smi[t] as f32);
        }
    }
    [
        hsum256_ps(acc[0]) - smin[0], hsum256_ps(acc[1]) - smin[1],
        hsum256_ps(acc[2]) - smin[2], hsum256_ps(acc[3]) - smin[3],
        hsum256_ps(acc[4]) - smin[4], hsum256_ps(acc[5]) - smin[5],
        hsum256_ps(acc[6]) - smin[6], hsum256_ps(acc[7]) - smin[7],
    ]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn dot_q6_k_q8_k_avx2(w: *const u8, y: &[BlockQ8K], nb: usize) -> f32 {
    use std::arch::x86_64::*;
    let mut acc = _mm256_setzero_ps();
    let mut sum_sub = 0.0f32;
    let m4 = _mm256_set1_epi8(0x0F);
    let m2 = _mm256_set1_epi8(0x03);
    for i in 0..nb {
        let blk = w.add(i * 210);
        if i + 2 < nb {
            _mm_prefetch(w.add((i + 2) * 210) as *const i8, _MM_HINT_T0);
        }
        let mut ql = blk;
        let mut qh = blk.add(128);
        let mut sc = blk.add(192) as *const i8;
        let d = y[i].d * f16_to_f32_f16c(read_u16_le(blk.add(208)));
        let mut q8 = y[i].qs.as_ptr();
        let mut sum_blk = _mm256_setzero_si256();
        let mut sub_32 = 0i32;
        for n in 0..2 {
            let ql0 = _mm256_loadu_si256(ql as *const __m256i);
            let ql1 = _mm256_loadu_si256(ql.add(32) as *const __m256i);
            let qhv = _mm256_loadu_si256(qh as *const __m256i);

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
        sum_sub += d * 32.0 * (sub_32 as f32);
    }
    hsum256_ps(acc) - sum_sub
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn dot_q6_k_q8_k_x2_avx2(w0: *const u8, w1: *const u8, y: &[BlockQ8K], nb: usize) -> (f32, f32) {
    use std::arch::x86_64::*;
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut ssub0 = 0.0f32;
    let mut ssub1 = 0.0f32;
    let m4 = _mm256_set1_epi8(0x0F);
    let m2 = _mm256_set1_epi8(0x03);
    for i in 0..nb {
        let b0 = w0.add(i * 210);
        let b1 = w1.add(i * 210);
        if i + 2 < nb {
            let p0 = w0.add((i + 2) * 210) as *const i8;
            let p1 = w1.add((i + 2) * 210) as *const i8;
            _mm_prefetch(p0, _MM_HINT_T0);
            _mm_prefetch(p0.add(64), _MM_HINT_T0);
            _mm_prefetch(p0.add(128), _MM_HINT_T0);
            _mm_prefetch(p1, _MM_HINT_T0);
            _mm_prefetch(p1.add(64), _MM_HINT_T0);
            _mm_prefetch(p1.add(128), _MM_HINT_T0);
        }
        let yd = y[i].d;
        let d0 = yd * f16_to_f32_f16c(read_u16_le(b0.add(208)));
        let d1 = yd * f16_to_f32_f16c(read_u16_le(b1.add(208)));
        let mut ql0 = b0;
        let mut qh0 = b0.add(128);
        let mut sc0 = b0.add(192) as *const i8;
        let mut ql1 = b1;
        let mut qh1 = b1.add(128);
        let mut sc1 = b1.add(192) as *const i8;
        let mut q8 = y[i].qs.as_ptr();
        let bs = &y[i].bsums;
        let mut sb0 = _mm256_setzero_si256();
        let mut sb1 = _mm256_setzero_si256();
        let mut sub0 = 0i32;
        let mut sub1 = 0i32;
        for n in 0..2 {
            let y0 = _mm256_loadu_si256(q8 as *const __m256i);
            let y1 = _mm256_loadu_si256(q8.add(32) as *const __m256i);
            let y2 = _mm256_loadu_si256(q8.add(64) as *const __m256i);
            let y3 = _mm256_loadu_si256(q8.add(96) as *const __m256i);
            let yv = [y0, y1, y2, y3];

            let a0 = _mm256_loadu_si256(ql0 as *const __m256i);
            let a1 = _mm256_loadu_si256(ql0.add(32) as *const __m256i);
            let h0 = _mm256_loadu_si256(qh0 as *const __m256i);
            let qa = [
                _mm256_or_si256(_mm256_and_si256(a0, m4), _mm256_slli_epi16(_mm256_and_si256(h0, m2), 4)),
                _mm256_or_si256(_mm256_and_si256(a1, m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(h0, 2), m2), 4)),
                _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(a0, 4), m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(h0, 4), m2), 4)),
                _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(a1, 4), m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(h0, 6), m2), 4)),
            ];
            for g in 0..4 {
                let s_lo = *sc0.add(g * 2) as i16;
                let s_hi = *sc0.add(g * 2 + 1) as i16;
                let bi = n * 8 + g * 2;
                sub0 += (s_lo as i32) * (bs[bi] as i32) + (s_hi as i32) * (bs[bi + 1] as i32);
                let sv = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_set1_epi16(s_lo)), _mm_set1_epi16(s_hi), 1);
                sb0 = _mm256_add_epi32(sb0, _mm256_madd_epi16(sv, _mm256_maddubs_epi16(qa[g], yv[g])));
            }

            let c0 = _mm256_loadu_si256(ql1 as *const __m256i);
            let c1 = _mm256_loadu_si256(ql1.add(32) as *const __m256i);
            let h1 = _mm256_loadu_si256(qh1 as *const __m256i);
            let qb = [
                _mm256_or_si256(_mm256_and_si256(c0, m4), _mm256_slli_epi16(_mm256_and_si256(h1, m2), 4)),
                _mm256_or_si256(_mm256_and_si256(c1, m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(h1, 2), m2), 4)),
                _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(c0, 4), m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(h1, 4), m2), 4)),
                _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(c1, 4), m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(h1, 6), m2), 4)),
            ];
            for g in 0..4 {
                let s_lo = *sc1.add(g * 2) as i16;
                let s_hi = *sc1.add(g * 2 + 1) as i16;
                let bi = n * 8 + g * 2;
                sub1 += (s_lo as i32) * (bs[bi] as i32) + (s_hi as i32) * (bs[bi + 1] as i32);
                let sv = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_set1_epi16(s_lo)), _mm_set1_epi16(s_hi), 1);
                sb1 = _mm256_add_epi32(sb1, _mm256_madd_epi16(sv, _mm256_maddubs_epi16(qb[g], yv[g])));
            }

            ql0 = ql0.add(64);
            qh0 = qh0.add(32);
            sc0 = sc0.add(8);
            ql1 = ql1.add(64);
            qh1 = qh1.add(32);
            sc1 = sc1.add(8);
            q8 = q8.add(128);
        }
        acc0 = _mm256_fmadd_ps(_mm256_set1_ps(d0), _mm256_cvtepi32_ps(sb0), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_set1_ps(d1), _mm256_cvtepi32_ps(sb1), acc1);
        ssub0 += d0 * 32.0 * (sub0 as f32);
        ssub1 += d1 * 32.0 * (sub1 as f32);
    }
    (hsum256_ps(acc0) - ssub0, hsum256_ps(acc1) - ssub1)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn dot_q6_k_q8_k_m4_avx2(w: *const u8, y: [*const BlockQ8K; 4], nb: usize) -> [f32; 4] {
    use std::arch::x86_64::*;
    let mut acc = [_mm256_setzero_ps(); 4];
    let mut ssub = [0.0f32; 4];
    let m4 = _mm256_set1_epi8(0x0F);
    let m2 = _mm256_set1_epi8(0x03);
    for i in 0..nb {
        let blk = w.add(i * 210);
        if i + 2 < nb {
            let p = w.add((i + 2) * 210) as *const i8;
            _mm_prefetch(p, _MM_HINT_T0);
            _mm_prefetch(p.add(64), _MM_HINT_T0);
            _mm_prefetch(p.add(128), _MM_HINT_T0);
        }
        let mut ql = blk;
        let mut qh = blk.add(128);
        let mut sc = blk.add(192) as *const i8;
        let d_w = f16_to_f32_f16c(read_u16_le(blk.add(208)));
        let mut ab = [_mm256_setzero_si256(); 4];
        let mut sub32 = [0i32; 4];
        for n in 0..2 {
            let ql0 = _mm256_loadu_si256(ql as *const __m256i);
            let ql1 = _mm256_loadu_si256(ql.add(32) as *const __m256i);
            let qhv = _mm256_loadu_si256(qh as *const __m256i);
            let q1 = _mm256_or_si256(_mm256_and_si256(ql0, m4), _mm256_slli_epi16(_mm256_and_si256(qhv, m2), 4));
            let q2 = _mm256_or_si256(_mm256_and_si256(ql1, m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 2), m2), 4));
            let q3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 4), m2), 4));
            let q4 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 6), m2), 4));
            let qs_arr = [q1, q2, q3, q4];
            for g in 0..4 {
                let s_lo = *sc.add(g * 2) as i16;
                let s_hi = *sc.add(g * 2 + 1) as i16;
                let bs_idx = n * 8 + g * 2;
                let q8_off = n * 128 + g * 32;
                let sv = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_set1_epi16(s_lo)), _mm_set1_epi16(s_hi), 1);
                for t in 0..4 {
                    let yt = &*y[t].add(i);
                    sub32[t] += (s_lo as i32) * (yt.bsums[bs_idx] as i32)
                        + (s_hi as i32) * (yt.bsums[bs_idx + 1] as i32);
                    let yv = _mm256_loadu_si256(yt.qs.as_ptr().add(q8_off) as *const __m256i);
                    ab[t] = _mm256_add_epi32(ab[t], _mm256_madd_epi16(sv, _mm256_maddubs_epi16(qs_arr[g], yv)));
                }
            }
            ql = ql.add(64);
            qh = qh.add(32);
            sc = sc.add(8);
        }
        for t in 0..4 {
            let d = (*y[t].add(i)).d * d_w;
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(ab[t]), acc[t]);
            ssub[t] += d * 32.0 * (sub32[t] as f32);
        }
    }
    [
        hsum256_ps(acc[0]) - ssub[0],
        hsum256_ps(acc[1]) - ssub[1],
        hsum256_ps(acc[2]) - ssub[2],
        hsum256_ps(acc[3]) - ssub[3],
    ]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn dot_q6_k_q8_k_m8_avx2(w: *const u8, y: [*const BlockQ8K; 8], nb: usize) -> [f32; 8] {
    use std::arch::x86_64::*;
    let mut acc = [_mm256_setzero_ps(); 8];
    let mut ssub = [0.0f32; 8];
    let m4 = _mm256_set1_epi8(0x0F);
    let m2 = _mm256_set1_epi8(0x03);
    for i in 0..nb {
        let blk = w.add(i * 210);
        if i + 2 < nb {
            let p = w.add((i + 2) * 210) as *const i8;
            _mm_prefetch(p, _MM_HINT_T0);
            _mm_prefetch(p.add(64), _MM_HINT_T0);
            _mm_prefetch(p.add(128), _MM_HINT_T0);
        }
        let mut ql = blk;
        let mut qh = blk.add(128);
        let mut sc = blk.add(192) as *const i8;
        let d_w = f16_to_f32_f16c(read_u16_le(blk.add(208)));
        let mut ab = [_mm256_setzero_si256(); 8];
        let mut sub32 = [0i32; 8];
        for n in 0..2 {
            let ql0 = _mm256_loadu_si256(ql as *const __m256i);
            let ql1 = _mm256_loadu_si256(ql.add(32) as *const __m256i);
            let qhv = _mm256_loadu_si256(qh as *const __m256i);
            let q1 = _mm256_or_si256(_mm256_and_si256(ql0, m4), _mm256_slli_epi16(_mm256_and_si256(qhv, m2), 4));
            let q2 = _mm256_or_si256(_mm256_and_si256(ql1, m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 2), m2), 4));
            let q3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 4), m2), 4));
            let q4 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 6), m2), 4));
            let qs_arr = [q1, q2, q3, q4];
            for g in 0..4 {
                let s_lo = *sc.add(g * 2) as i16;
                let s_hi = *sc.add(g * 2 + 1) as i16;
                let bs_idx = n * 8 + g * 2;
                let q8_off = n * 128 + g * 32;
                let sv = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_set1_epi16(s_lo)), _mm_set1_epi16(s_hi), 1);
                for t in 0..8 {
                    let yt = &*y[t].add(i);
                    sub32[t] += (s_lo as i32) * (yt.bsums[bs_idx] as i32)
                        + (s_hi as i32) * (yt.bsums[bs_idx + 1] as i32);
                    let yv = _mm256_loadu_si256(yt.qs.as_ptr().add(q8_off) as *const __m256i);
                    ab[t] = _mm256_add_epi32(ab[t], _mm256_madd_epi16(sv, _mm256_maddubs_epi16(qs_arr[g], yv)));
                }
            }
            ql = ql.add(64);
            qh = qh.add(32);
            sc = sc.add(8);
        }
        for t in 0..8 {
            let d = (*y[t].add(i)).d * d_w;
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(ab[t]), acc[t]);
            ssub[t] += d * 32.0 * (sub32[t] as f32);
        }
    }
    [
        hsum256_ps(acc[0]) - ssub[0], hsum256_ps(acc[1]) - ssub[1],
        hsum256_ps(acc[2]) - ssub[2], hsum256_ps(acc[3]) - ssub[3],
        hsum256_ps(acc[4]) - ssub[4], hsum256_ps(acc[5]) - ssub[5],
        hsum256_ps(acc[6]) - ssub[6], hsum256_ps(acc[7]) - ssub[7],
    ]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn dot_q3_k_q8_k_avx2(w: *const u8, y: &[BlockQ8K], nb: usize) -> f32 {
    use std::arch::x86_64::*;
    const KMASK1: u32 = 0x0303_0303;
    const KMASK2: u32 = 0x0F0F_0F0F;
    let mut acc = _mm256_setzero_ps();
    let mut sum_sub = 0.0f32;
    let m2 = _mm256_set1_epi8(3);
    let four = _mm256_set1_epi8(4);
    for i in 0..nb {
        let blk = w.add(i * 110);
        let hmv = _mm256_loadu_si256(blk as *const __m256i);
        let mut q = blk.add(32);
        let d = y[i].d * f16_to_f32_f16c(read_u16_le(blk.add(108)));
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
        sum_sub += d * 4.0 * (sub_4 as f32);
    }
    hsum256_ps(acc) - sum_sub
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn dot_iq4_xs_q8_k_avx2(w: *const u8, y: &[BlockQ8K], nb: usize) -> f32 {
    use std::arch::x86_64::*;
    let mut acc = _mm256_setzero_ps();
    let lut = _mm256_broadcastsi128_si256(_mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i));
    let mask = _mm256_set1_epi8(0x0F);
    for i in 0..nb {
        let blk = w.add(i * 136);
        if i + 2 < nb {
            _mm_prefetch(w.add((i + 2) * 136) as *const i8, _MM_HINT_T0);
        }
        let d = y[i].d * f16_to_f32_f16c(read_u16_le(blk));
        let scales_h = read_u16_le(blk.add(2));
        let scales_l = blk.add(4);
        let mut qs = blk.add(8);
        let mut q8 = y[i].qs.as_ptr();
        let mut sum_blk = _mm256_setzero_si256();
        for ib in 0..8 {
            let sl = (*scales_l.add(ib >> 1) >> ((ib & 1) << 2)) & 0x0F;
            let sh = ((scales_h >> (ib << 1)) & 3) as u8;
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
            sum_blk = _mm256_add_epi32(sum_blk, _mm256_madd_epi16(_mm256_set1_epi16(ls), p));

            qs = qs.add(16);
            q8 = q8.add(32);
        }
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sum_blk), acc);
    }
    hsum256_ps(acc)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn dot_iq4_xs_q8_k_x2_avx2(w0: *const u8, w1: *const u8, y: &[BlockQ8K], nb: usize) -> (f32, f32) {
    use std::arch::x86_64::*;
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let lut = _mm256_broadcastsi128_si256(_mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i));
    let mask = _mm256_set1_epi8(0x0F);
    for i in 0..nb {
        let b0 = w0.add(i * 136);
        let b1 = w1.add(i * 136);
        if i + 2 < nb {
            let p0 = w0.add((i + 2) * 136) as *const i8;
            let p1 = w1.add((i + 2) * 136) as *const i8;
            _mm_prefetch(p0, _MM_HINT_T0);
            _mm_prefetch(p0.add(64), _MM_HINT_T0);
            _mm_prefetch(p1, _MM_HINT_T0);
            _mm_prefetch(p1.add(64), _MM_HINT_T0);
        }
        let yd = y[i].d;
        let d0 = yd * f16_to_f32_f16c(read_u16_le(b0));
        let d1 = yd * f16_to_f32_f16c(read_u16_le(b1));
        let mut sh0 = read_u16_le(b0.add(2)) as u32;
        let mut sl0 = read_u32_le(b0.add(4));
        let mut sh1 = read_u16_le(b1.add(2)) as u32;
        let mut sl1 = read_u32_le(b1.add(4));
        let mut qs0 = b0.add(8);
        let mut qs1 = b1.add(8);
        let mut q8 = y[i].qs.as_ptr();
        let mut sb0a = _mm256_setzero_si256();
        let mut sb0b = _mm256_setzero_si256();
        let mut sb1a = _mm256_setzero_si256();
        let mut sb1b = _mm256_setzero_si256();
        // Unroll 2 subblocks per iteration; share `abs(qy)` across both rows (cuts vpsignb in half!)
        for _p in 0..4 {
            // Subblock A
            let qy_a = _mm256_loadu_si256(q8 as *const __m256i);
            let aqy_a = _mm256_abs_epi8(qy_a);

            let ls0_a = (((sl0 & 0x0F) | ((sh0 & 3) << 4)) as i16) - 32;
            let r0_a = _mm_loadu_si128(qs0 as *const __m128i);
            let qx0_a = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_inserti128_si256(_mm256_castsi128_si256(r0_a), _mm_srli_epi16(r0_a, 4), 1), mask));
            let p0_a = _mm256_maddubs_epi16(aqy_a, _mm256_sign_epi8(qx0_a, qy_a));
            sb0a = _mm256_add_epi32(sb0a, _mm256_madd_epi16(_mm256_set1_epi16(ls0_a), p0_a));

            let ls1_a = (((sl1 & 0x0F) | ((sh1 & 3) << 4)) as i16) - 32;
            let r1_a = _mm_loadu_si128(qs1 as *const __m128i);
            let qx1_a = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_inserti128_si256(_mm256_castsi128_si256(r1_a), _mm_srli_epi16(r1_a, 4), 1), mask));
            let p1_a = _mm256_maddubs_epi16(aqy_a, _mm256_sign_epi8(qx1_a, qy_a));
            sb1a = _mm256_add_epi32(sb1a, _mm256_madd_epi16(_mm256_set1_epi16(ls1_a), p1_a));

            // Subblock B
            let qy_b = _mm256_loadu_si256(q8.add(32) as *const __m256i);
            let aqy_b = _mm256_abs_epi8(qy_b);

            let ls0_b = ((((sl0 >> 4) & 0x0F) | (((sh0 >> 2) & 3) << 4)) as i16) - 32;
            let r0_b = _mm_loadu_si128(qs0.add(16) as *const __m128i);
            let qx0_b = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_inserti128_si256(_mm256_castsi128_si256(r0_b), _mm_srli_epi16(r0_b, 4), 1), mask));
            let p0_b = _mm256_maddubs_epi16(aqy_b, _mm256_sign_epi8(qx0_b, qy_b));
            sb0b = _mm256_add_epi32(sb0b, _mm256_madd_epi16(_mm256_set1_epi16(ls0_b), p0_b));

            let ls1_b = ((((sl1 >> 4) & 0x0F) | (((sh1 >> 2) & 3) << 4)) as i16) - 32;
            let r1_b = _mm_loadu_si128(qs1.add(16) as *const __m128i);
            let qx1_b = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_inserti128_si256(_mm256_castsi128_si256(r1_b), _mm_srli_epi16(r1_b, 4), 1), mask));
            let p1_b = _mm256_maddubs_epi16(aqy_b, _mm256_sign_epi8(qx1_b, qy_b));
            sb1b = _mm256_add_epi32(sb1b, _mm256_madd_epi16(_mm256_set1_epi16(ls1_b), p1_b));

            sl0 >>= 8;
            sh0 >>= 4;
            sl1 >>= 8;
            sh1 >>= 4;
            qs0 = qs0.add(32);
            qs1 = qs1.add(32);
            q8 = q8.add(64);
        }
        acc0 = _mm256_fmadd_ps(_mm256_set1_ps(d0), _mm256_cvtepi32_ps(_mm256_add_epi32(sb0a, sb0b)), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_set1_ps(d1), _mm256_cvtepi32_ps(_mm256_add_epi32(sb1a, sb1b)), acc1);
    }
    (hsum256_ps(acc0), hsum256_ps(acc1))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn dot_iq4_xs_q8_k_m4_avx2(w: *const u8, y: [*const BlockQ8K; 4], nb: usize) -> [f32; 4] {
    use std::arch::x86_64::*;
    let mut acc = [_mm256_setzero_ps(); 4];
    let lut = _mm256_broadcastsi128_si256(_mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i));
    let mask = _mm256_set1_epi8(0x0F);
    for i in 0..nb {
        let blk = w.add(i * 136);
        if i + 2 < nb {
            let p = w.add((i + 2) * 136) as *const i8;
            _mm_prefetch(p, _MM_HINT_T0);
            _mm_prefetch(p.add(64), _MM_HINT_T0);
        }
        let d_w = f16_to_f32_f16c(read_u16_le(blk));
        let mut sh = read_u16_le(blk.add(2)) as u32;
        let mut sl = read_u32_le(blk.add(4));
        let mut qs = blk.add(8);
        let mut ab = [_mm256_setzero_si256(); 4];
        for ib in 0..8 {
            let sv = _mm256_set1_epi16((((sl & 0x0F) | ((sh & 3) << 4)) as i16) - 32);
            sl >>= 4;
            sh >>= 2;
            let raw = _mm_loadu_si128(qs as *const __m128i);
            let idx = _mm256_and_si256(_mm256_inserti128_si256(_mm256_castsi128_si256(raw), _mm_srli_epi16(raw, 4), 1), mask);
            let qx = _mm256_shuffle_epi8(lut, idx);
            let ax = _mm256_abs_epi8(qx);
            let q8_off = ib * 32;
            for t in 0..4 {
                let qy = _mm256_loadu_si256((*y[t].add(i)).qs.as_ptr().add(q8_off) as *const __m256i);
                let p = _mm256_maddubs_epi16(ax, _mm256_sign_epi8(qy, qx));
                ab[t] = _mm256_add_epi32(ab[t], _mm256_madd_epi16(sv, p));
            }
            qs = qs.add(16);
        }
        for t in 0..4 {
            let d = (*y[t].add(i)).d * d_w;
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(ab[t]), acc[t]);
        }
    }
    [hsum256_ps(acc[0]), hsum256_ps(acc[1]), hsum256_ps(acc[2]), hsum256_ps(acc[3])]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn dot_iq4_xs_q8_k_m8_avx2(w: *const u8, y: [*const BlockQ8K; 8], nb: usize) -> [f32; 8] {
    use std::arch::x86_64::*;
    let mut acc = [_mm256_setzero_ps(); 8];
    let lut = _mm256_broadcastsi128_si256(_mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i));
    let mask = _mm256_set1_epi8(0x0F);
    for i in 0..nb {
        let blk = w.add(i * 136);
        let d_w = f16_to_f32_f16c(read_u16_le(blk));
        let scales_h = read_u16_le(blk.add(2));
        let scales_l = blk.add(4);
        let mut qs = blk.add(8);
        let mut ab = [_mm256_setzero_si256(); 8];
        for ib in 0..8 {
            let sl = (*scales_l.add(ib >> 1) >> ((ib & 1) << 2)) & 0x0F;
            let sh = ((scales_h >> (ib << 1)) & 3) as u8;
            let sv = _mm256_set1_epi16(((sl | (sh << 4)) as i16) - 32);
            let raw = _mm_loadu_si128(qs as *const __m128i);
            let idx = _mm256_and_si256(_mm256_inserti128_si256(_mm256_castsi128_si256(raw), _mm_srli_epi16(raw, 4), 1), mask);
            let qx = _mm256_shuffle_epi8(lut, idx);
            let ax = _mm256_sign_epi8(qx, qx);
            let q8_off = ib * 32;
            for t in 0..8 {
                let qy = _mm256_loadu_si256((*y[t].add(i)).qs.as_ptr().add(q8_off) as *const __m256i);
                let p = _mm256_maddubs_epi16(ax, _mm256_sign_epi8(qy, qx));
                ab[t] = _mm256_add_epi32(ab[t], _mm256_madd_epi16(sv, p));
            }
            qs = qs.add(16);
        }
        for t in 0..8 {
            let d = (*y[t].add(i)).d * d_w;
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(ab[t]), acc[t]);
        }
    }
    [
        hsum256_ps(acc[0]), hsum256_ps(acc[1]), hsum256_ps(acc[2]), hsum256_ps(acc[3]),
        hsum256_ps(acc[4]), hsum256_ps(acc[5]), hsum256_ps(acc[6]), hsum256_ps(acc[7]),
    ]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn dot_iq4_nl_q8_0_m4_avx2(w: *const u8, y: [*const BlockQ80; 4], nb: usize) -> [f32; 4] {
    use std::arch::x86_64::*;
    let mut acc = [_mm256_setzero_ps(); 4];
    let lut = _mm256_broadcastsi128_si256(_mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i));
    let mask = _mm256_set1_epi8(0x0F);
    let ones = _mm256_set1_epi16(1);
    for i in 0..nb {
        let blk = w.add(i * 18);
        let d_w = f16_to_f32_f16c(read_u16_le(blk));
        let raw = _mm_loadu_si128(blk.add(2) as *const __m128i);
        let idx = _mm256_and_si256(_mm256_inserti128_si256(_mm256_castsi128_si256(raw), _mm_srli_epi16(raw, 4), 1), mask);
        let qx = _mm256_shuffle_epi8(lut, idx);
        let ax = _mm256_sign_epi8(qx, qx);
        for t in 0..4 {
            let yt = &*y[t].add(i);
            let qy = _mm256_loadu_si256(yt.qs.as_ptr() as *const __m256i);
            let p = _mm256_maddubs_epi16(ax, _mm256_sign_epi8(qy, qx));
            let dot = _mm256_cvtepi32_ps(_mm256_madd_epi16(ones, p));
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d_w * yt.d), dot, acc[t]);
        }
    }
    [hsum256_ps(acc[0]), hsum256_ps(acc[1]), hsum256_ps(acc[2]), hsum256_ps(acc[3])]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn dot_q8_0_q8_0_m4_avx2(w: *const u8, y: [*const BlockQ80; 4], nb: usize) -> [f32; 4] {
    use std::arch::x86_64::*;
    let mut acc = [_mm256_setzero_ps(); 4];
    let ones = _mm256_set1_epi16(1);
    for i in 0..nb {
        let blk = w.add(i * 34);
        let d_w = f16_to_f32_f16c(read_u16_le(blk));
        let qx = _mm256_loadu_si256(blk.add(2) as *const __m256i);
        let ax = _mm256_sign_epi8(qx, qx);
        for t in 0..4 {
            let yt = &*y[t].add(i);
            let qy = _mm256_loadu_si256(yt.qs.as_ptr() as *const __m256i);
            let p = _mm256_maddubs_epi16(ax, _mm256_sign_epi8(qy, qx));
            let dot = _mm256_cvtepi32_ps(_mm256_madd_epi16(ones, p));
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d_w * yt.d), dot, acc[t]);
        }
    }
    [hsum256_ps(acc[0]), hsum256_ps(acc[1]), hsum256_ps(acc[2]), hsum256_ps(acc[3])]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn dot_iq3_s_q8_k_avx2(w: *const u8, y: &[BlockQ8K], nb: usize) -> f32 {
    use std::arch::x86_64::*;
    let mut acc = _mm256_setzero_ps();
    for i in 0..nb {
        let blk = w.add(i * 110);
        let d = y[i].d * f16_to_f32_f16c(read_u16_le(blk));
        let mut qs = blk.add(2);
        let mut qh = blk.add(66);
        let mut signs = blk.add(74);
        let scales = blk.add(106);
        let mut q8 = y[i].qs.as_ptr();
        let mut sum_blk = _mm256_setzero_si256();
        for ib32 in (0..8).step_by(2) {
            let sc_b = *scales.add(ib32 / 2);
            let sc1 = (1 + 2 * (sc_b & 0x0F)) as i16;
            let sc2 = (1 + 2 * (sc_b >> 4)) as i16;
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
                let p = _mm256_maddubs_epi16(gv, yv);
                sum_blk = _mm256_add_epi32(sum_blk, _mm256_madd_epi16(_mm256_set1_epi16(sc), p));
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
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn exp_f32_avx2(x: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let x = _mm256_max_ps(_mm256_min_ps(x, _mm256_set1_ps(88.37626f32)), _mm256_set1_ps(-88.37626f32));
    let n_f = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.4426950408889634f32)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    let r = _mm256_fnmadd_ps(n_f, _mm256_set1_ps(0.693359375f32), x);
    let r = _mm256_fnmadd_ps(n_f, _mm256_set1_ps(-2.12194440e-4f32), r);
    let mut p = _mm256_set1_ps(1.9875691500e-4f32);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.3981999507e-3f32));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.3334519073e-3f32));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.1665795894e-2f32));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.6666665459e-1f32));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.0000001201e-1f32));
    p = _mm256_fmadd_ps(p, _mm256_mul_ps(r, r), _mm256_add_ps(r, _mm256_set1_ps(1.0f32)));
    let n_i = _mm256_cvtps_epi32(n_f);
    let pow2n = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(n_i, _mm256_set1_epi32(127)), 23));
    _mm256_mul_ps(p, pow2n)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn silu_f32_avx2_slice(src: *const f32, dst: *mut f32, n: usize) {
    use std::arch::x86_64::*;
    let one = _mm256_set1_ps(1.0f32);
    let neg_zero = _mm256_set1_ps(-0.0f32);
    let mut i = 0usize;
    while i + 8 <= n {
        let x = _mm256_loadu_ps(src.add(i));
        let e = exp_f32_avx2(_mm256_xor_ps(x, neg_zero));
        _mm256_storeu_ps(dst.add(i), _mm256_div_ps(x, _mm256_add_ps(one, e)));
        i += 8;
    }
    while i < n {
        let x = *src.add(i);
        *dst.add(i) = x / (1.0f32 + (-x).exp());
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn sigmoid_f32_avx2_slice(src: *const f32, dst: *mut f32, n: usize) {
    use std::arch::x86_64::*;
    let one = _mm256_set1_ps(1.0f32);
    let neg_zero = _mm256_set1_ps(-0.0f32);
    let mut i = 0usize;
    while i + 8 <= n {
        let x = _mm256_loadu_ps(src.add(i));
        let e = exp_f32_avx2(_mm256_xor_ps(x, neg_zero));
        _mm256_storeu_ps(dst.add(i), _mm256_div_ps(one, _mm256_add_ps(one, e)));
        i += 8;
    }
    while i < n {
        let x = *src.add(i);
        *dst.add(i) = 1.0f32 / (1.0f32 + (-x).exp());
        i += 1;
    }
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

thread_local! {
    static TLS_Q8K: std::cell::RefCell<Vec<BlockQ8K>> = const { std::cell::RefCell::new(Vec::new()) };
    static TLS_Q80: std::cell::RefCell<Vec<BlockQ80>> = const { std::cell::RefCell::new(Vec::new()) };
}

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

    #[cfg(target_arch = "aarch64")]
    let use_neon_dotprod = std::arch::is_aarch64_feature_detected!("dotprod");
    #[cfg(not(target_arch = "aarch64"))]
    let use_neon_dotprod = false;

    #[cfg(target_arch = "x86_64")]
    if use_avx2 && has_f16c && m >= 12 && (k & 255) == 0 && k > 0 && n >= 16 {
        crate::sys::mmap_stream_willneed(w_ptr, total_w_bytes);
        exec_qmatmul_f32_tiled_avx2(a_ptr, w_ptr, c_ptr, m, n, k, ty, row_bytes);
        crate::sys::mmap_stream_done(w_ptr, total_w_bytes);
        return;
    }

    #[cfg(target_arch = "aarch64")]
    if m >= 12 && (k & 255) == 0 && k > 0 && n >= 16 {
        crate::sys::mmap_stream_willneed(w_ptr, total_w_bytes);
        neon::exec_qmatmul_f32_tiled_neon(a_ptr, w_ptr, c_ptr, m, n, k, ty, row_bytes);
        crate::sys::mmap_stream_done(w_ptr, total_w_bytes);
        return;
    }

    // Pre-quantize input rows once into reusable TLS `Q8_K` or `Q8_0` buffers (zero per-call heap allocs!)
    let needs_q8k = ((use_avx2 && has_f16c) || use_neon_dotprod)
        && matches!(
            ty,
            GGML_TYPE_Q3_K
                | GGML_TYPE_Q4_K
                | GGML_TYPE_Q5_K
                | GGML_TYPE_Q6_K
                | GGML_TYPE_IQ4_XS
                | GGML_TYPE_IQ3_S
        );
    let needs_q80 = (use_avx2 || use_neon_dotprod)
        && matches!(ty, GGML_TYPE_Q4_0 | GGML_TYPE_Q8_0 | GGML_TYPE_IQ4_NL);

    let nb_k = k / 256;
    let nb_0 = k / 32;
    let a_addr = a_ptr as usize;
    let w_addr = w_ptr as usize;
    let c_addr = c_ptr as usize;

    let mut q8k_addr = 0usize;
    let mut q80_addr = 0usize;

    if needs_q8k {
        let total_blks = m * nb_k;
        TLS_Q8K.with(|cell| {
            let mut buf = cell.borrow_mut();
            if buf.len() < total_blks {
                buf.resize(
                    total_blks,
                    BlockQ8K {
                        d: 0.0,
                        qs: [0; 256],
                        bsums: [0; 16],
                    },
                );
            }
            q8k_addr = buf.as_ptr() as usize;
        });
        if m >= 4 {
            let q_threads = crate::vec_ops::active_thread_count().min(m);
            crate::vec_ops::run_parallel_pool(q_threads, |tid, nt| {
                let r0 = (m * tid) / nt;
                let r1 = (m * (tid + 1)) / nt;
                let ap = a_addr as *const f32;
                let qp = q8k_addr as *mut BlockQ8K;
                for row in r0..r1 {
                    let x_row = unsafe { std::slice::from_raw_parts(ap.add(row * k), k) };
                    let dst = unsafe { std::slice::from_raw_parts_mut(qp.add(row * nb_k), nb_k) };
                    #[cfg(target_arch = "x86_64")]
                    unsafe {
                        quantize_f32_to_q8_k_avx2(x_row, dst);
                    }
                    #[cfg(target_arch = "aarch64")]
                    unsafe {
                        neon::quantize_f32_to_q8_k_neon(x_row, dst);
                    }
                    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
                    quantize_f32_to_q8_k(x_row, dst);
                }
            });
        } else {
            let qp = q8k_addr as *mut BlockQ8K;
            for row in 0..m {
                let x_row = std::slice::from_raw_parts(a_ptr.add(row * k), k);
                let dst = std::slice::from_raw_parts_mut(qp.add(row * nb_k), nb_k);
                #[cfg(target_arch = "x86_64")]
                quantize_f32_to_q8_k_avx2(x_row, dst);
                #[cfg(target_arch = "aarch64")]
                neon::quantize_f32_to_q8_k_neon(x_row, dst);
                #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
                quantize_f32_to_q8_k(x_row, dst);
            }
        }
    } else if needs_q80 {
        let total_blks = m * nb_0;
        TLS_Q80.with(|cell| {
            let mut buf = cell.borrow_mut();
            if buf.len() < total_blks {
                buf.resize(total_blks, BlockQ80 { d: 0.0, qs: [0; 32] });
            }
            q80_addr = buf.as_ptr() as usize;
        });
        let qp = q80_addr as *mut BlockQ80;
        for row in 0..m {
            let x_row = std::slice::from_raw_parts(a_ptr.add(row * k), k);
            let dst = std::slice::from_raw_parts_mut(qp.add(row * nb_0), nb_0);
            #[cfg(target_arch = "x86_64")]
            quantize_f32_to_q8_0_avx2(x_row, dst);
            #[cfg(target_arch = "aarch64")]
            neon::quantize_f32_to_q8_0_neon(x_row, dst);
            #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
            quantize_f32_to_q8_0(x_row, dst);
        }
    }

    let work = m.saturating_mul(n).saturating_mul(k);
    let req_threads = if work >= 65_536 && n >= 16 {
        crate::vec_ops::active_thread_count().min(n)
    } else {
        1
    };

    crate::sys::mmap_stream_willneed(w_ptr, total_w_bytes);
    crate::vec_ops::run_parallel_pool(req_threads, |tid, nthreads| {
        let j0 = (n * tid) / nthreads;
        let j1 = (n * (tid + 1)) / nthreads;
        let a_p = a_addr as *const f32;
        let w_p = w_addr as *const u8;
        let c_p = c_addr as *mut f32;
        let q8k_p = q8k_addr as *const BlockQ8K;
        let q80_p = q80_addr as *const BlockQ80;

        #[cfg(target_arch = "x86_64")]
        if use_avx2 && has_f16c && m == 1 {
            // Dual-row (`N += 2`) decode fast paths for dominant 27B types (95.8% of weights)
            let mut j = j0;
            match ty {
                GGML_TYPE_IQ4_XS => {
                    let y = unsafe { std::slice::from_raw_parts(q8k_p, nb_k) };
                    while j + 2 <= j1 {
                        let (v0, v1) = unsafe {
                            dot_iq4_xs_q8_k_x2_avx2(w_p.add(j * row_bytes), w_p.add((j + 1) * row_bytes), y, nb_k)
                        };
                        unsafe {
                            *c_p.add(j) = v0;
                            *c_p.add(j + 1) = v1;
                        }
                        j += 2;
                    }
                    if j < j1 {
                        unsafe { *c_p.add(j) = dot_iq4_xs_q8_k_avx2(w_p.add(j * row_bytes), y, nb_k); }
                    }
                    return;
                }
                GGML_TYPE_Q5_K => {
                    let y = unsafe { std::slice::from_raw_parts(q8k_p, nb_k) };
                    while j + 2 <= j1 {
                        let (v0, v1) = unsafe {
                            dot_q5_k_q8_k_x2_avx2(w_p.add(j * row_bytes), w_p.add((j + 1) * row_bytes), y, nb_k)
                        };
                        unsafe {
                            *c_p.add(j) = v0;
                            *c_p.add(j + 1) = v1;
                        }
                        j += 2;
                    }
                    if j < j1 {
                        unsafe { *c_p.add(j) = dot_q5_k_q8_k_avx2(w_p.add(j * row_bytes), y, nb_k); }
                    }
                    return;
                }
                GGML_TYPE_Q4_K => {
                    let y = unsafe { std::slice::from_raw_parts(q8k_p, nb_k) };
                    while j + 2 <= j1 {
                        let (v0, v1) = unsafe {
                            dot_q4_k_q8_k_x2_avx2(w_p.add(j * row_bytes), w_p.add((j + 1) * row_bytes), y, nb_k)
                        };
                        unsafe {
                            *c_p.add(j) = v0;
                            *c_p.add(j + 1) = v1;
                        }
                        j += 2;
                    }
                    if j < j1 {
                        unsafe { *c_p.add(j) = dot_q4_k_q8_k_avx2(w_p.add(j * row_bytes), y, nb_k); }
                    }
                    return;
                }
                GGML_TYPE_Q6_K => {
                    let y = unsafe { std::slice::from_raw_parts(q8k_p, nb_k) };
                    while j + 2 <= j1 {
                        let (v0, v1) = unsafe {
                            dot_q6_k_q8_k_x2_avx2(w_p.add(j * row_bytes), w_p.add((j + 1) * row_bytes), y, nb_k)
                        };
                        unsafe {
                            *c_p.add(j) = v0;
                            *c_p.add(j + 1) = v1;
                        }
                        j += 2;
                    }
                    if j < j1 {
                        unsafe { *c_p.add(j) = dot_q6_k_q8_k_avx2(w_p.add(j * row_bytes), y, nb_k); }
                    }
                    return;
                }
                _ => {}
            }
        }

        #[cfg(target_arch = "x86_64")]
        if use_avx2 && has_f16c && m >= 4 {
            // 4-token batched prefill (`M += 4`) kernels: unpack each weight block ONCE per 4 tokens
            // while keeping `w_row` hot in L1 across all `m` tokens (1 DRAM read per weight matrix)!
            match ty {
                GGML_TYPE_IQ4_XS | GGML_TYPE_Q5_K | GGML_TYPE_Q4_K | GGML_TYPE_Q6_K => {
                    for j in j0..j1 {
                        let w_row = unsafe { w_p.add(j * row_bytes) };
                        let mut rb = 0usize;
                        while rb + 8 <= m {
                            let ys = unsafe {
                                [
                                    q8k_p.add(rb * nb_k),
                                    q8k_p.add((rb + 1) * nb_k),
                                    q8k_p.add((rb + 2) * nb_k),
                                    q8k_p.add((rb + 3) * nb_k),
                                    q8k_p.add((rb + 4) * nb_k),
                                    q8k_p.add((rb + 5) * nb_k),
                                    q8k_p.add((rb + 6) * nb_k),
                                    q8k_p.add((rb + 7) * nb_k),
                                ]
                            };
                            let vals = unsafe {
                                match ty {
                                    GGML_TYPE_IQ4_XS => dot_iq4_xs_q8_k_m8_avx2(w_row, ys, nb_k),
                                    GGML_TYPE_Q5_K => dot_q5_k_q8_k_m8_avx2(w_row, ys, nb_k),
                                    GGML_TYPE_Q4_K => dot_q4_k_q8_k_m8_avx2(w_row, ys, nb_k),
                                    _ => dot_q6_k_q8_k_m8_avx2(w_row, ys, nb_k),
                                }
                            };
                            for t in 0..8 {
                                unsafe { *c_p.add((rb + t) * n + j) = vals[t]; }
                            }
                            rb += 8;
                        }
                        while rb + 4 <= m {
                            let ys = unsafe {
                                [
                                    q8k_p.add(rb * nb_k),
                                    q8k_p.add((rb + 1) * nb_k),
                                    q8k_p.add((rb + 2) * nb_k),
                                    q8k_p.add((rb + 3) * nb_k),
                                ]
                            };
                            let vals = unsafe {
                                match ty {
                                    GGML_TYPE_IQ4_XS => dot_iq4_xs_q8_k_m4_avx2(w_row, ys, nb_k),
                                    GGML_TYPE_Q5_K => dot_q5_k_q8_k_m4_avx2(w_row, ys, nb_k),
                                    GGML_TYPE_Q4_K => dot_q4_k_q8_k_m4_avx2(w_row, ys, nb_k),
                                    _ => dot_q6_k_q8_k_m4_avx2(w_row, ys, nb_k),
                                }
                            };
                            unsafe {
                                *c_p.add(rb * n + j) = vals[0];
                                *c_p.add((rb + 1) * n + j) = vals[1];
                                *c_p.add((rb + 2) * n + j) = vals[2];
                                *c_p.add((rb + 3) * n + j) = vals[3];
                            }
                            rb += 4;
                        }
                        while rb < m {
                            let y = unsafe { std::slice::from_raw_parts(q8k_p.add(rb * nb_k), nb_k) };
                            let v = unsafe {
                                match ty {
                                    GGML_TYPE_IQ4_XS => dot_iq4_xs_q8_k_avx2(w_row, y, nb_k),
                                    GGML_TYPE_Q5_K => dot_q5_k_q8_k_avx2(w_row, y, nb_k),
                                    GGML_TYPE_Q4_K => dot_q4_k_q8_k_avx2(w_row, y, nb_k),
                                    _ => dot_q6_k_q8_k_avx2(w_row, y, nb_k),
                                }
                            };
                            unsafe { *c_p.add(rb * n + j) = v; }
                            rb += 1;
                        }
                    }
                    return;
                }
                GGML_TYPE_IQ4_NL | GGML_TYPE_Q8_0 => {
                    for j in j0..j1 {
                        let w_row = unsafe { w_p.add(j * row_bytes) };
                        let mut rb = 0usize;
                        while rb + 4 <= m {
                            let ys = unsafe {
                                [
                                    q80_p.add(rb * nb_0),
                                    q80_p.add((rb + 1) * nb_0),
                                    q80_p.add((rb + 2) * nb_0),
                                    q80_p.add((rb + 3) * nb_0),
                                ]
                            };
                            let vals = unsafe {
                                if ty == GGML_TYPE_IQ4_NL {
                                    dot_iq4_nl_q8_0_m4_avx2(w_row, ys, nb_0)
                                } else {
                                    dot_q8_0_q8_0_m4_avx2(w_row, ys, nb_0)
                                }
                            };
                            unsafe {
                                *c_p.add(rb * n + j) = vals[0];
                                *c_p.add((rb + 1) * n + j) = vals[1];
                                *c_p.add((rb + 2) * n + j) = vals[2];
                                *c_p.add((rb + 3) * n + j) = vals[3];
                            }
                            rb += 4;
                        }
                        while rb < m {
                            let y = unsafe { std::slice::from_raw_parts(q80_p.add(rb * nb_0), nb_0) };
                            let v = unsafe {
                                if ty == GGML_TYPE_IQ4_NL {
                                    dot_iq4_nl_q8_0_avx2(w_row, y, nb_0)
                                } else {
                                    dot_q8_0_q8_0_avx2(w_row, y, nb_0)
                                }
                            };
                            unsafe { *c_p.add(rb * n + j) = v; }
                            rb += 1;
                        }
                    }
                    return;
                }
                _ => {}
            }
        }

        #[cfg(target_arch = "aarch64")]
        if use_neon_dotprod && m == 1 {
            let mut j = j0;
            match ty {
                GGML_TYPE_IQ4_XS => {
                    let y = unsafe { std::slice::from_raw_parts(q8k_p, nb_k) };
                    while j + 2 <= j1 {
                        let (v0, v1) = unsafe {
                            neon::dot_iq4_xs_q8_k_x2_neon(w_p.add(j * row_bytes), w_p.add((j + 1) * row_bytes), y, nb_k)
                        };
                        unsafe {
                            *c_p.add(j) = v0;
                            *c_p.add(j + 1) = v1;
                        }
                        j += 2;
                    }
                    if j < j1 {
                        unsafe { *c_p.add(j) = neon::dot_iq4_xs_q8_k_neon(w_p.add(j * row_bytes), y, nb_k); }
                    }
                    return;
                }
                GGML_TYPE_Q5_K => {
                    let y = unsafe { std::slice::from_raw_parts(q8k_p, nb_k) };
                    while j + 2 <= j1 {
                        let (v0, v1) = unsafe {
                            neon::dot_q5_k_q8_k_x2_neon(w_p.add(j * row_bytes), w_p.add((j + 1) * row_bytes), y, nb_k)
                        };
                        unsafe {
                            *c_p.add(j) = v0;
                            *c_p.add(j + 1) = v1;
                        }
                        j += 2;
                    }
                    if j < j1 {
                        unsafe { *c_p.add(j) = neon::dot_q5_k_q8_k_neon(w_p.add(j * row_bytes), y, nb_k); }
                    }
                    return;
                }
                GGML_TYPE_Q4_K => {
                    let y = unsafe { std::slice::from_raw_parts(q8k_p, nb_k) };
                    while j + 2 <= j1 {
                        let (v0, v1) = unsafe {
                            neon::dot_q4_k_q8_k_x2_neon(w_p.add(j * row_bytes), w_p.add((j + 1) * row_bytes), y, nb_k)
                        };
                        unsafe {
                            *c_p.add(j) = v0;
                            *c_p.add(j + 1) = v1;
                        }
                        j += 2;
                    }
                    if j < j1 {
                        unsafe { *c_p.add(j) = neon::dot_q4_k_q8_k_neon(w_p.add(j * row_bytes), y, nb_k); }
                    }
                    return;
                }
                GGML_TYPE_Q6_K => {
                    let y = unsafe { std::slice::from_raw_parts(q8k_p, nb_k) };
                    while j + 2 <= j1 {
                        let (v0, v1) = unsafe {
                            neon::dot_q6_k_q8_k_x2_neon(w_p.add(j * row_bytes), w_p.add((j + 1) * row_bytes), y, nb_k)
                        };
                        unsafe {
                            *c_p.add(j) = v0;
                            *c_p.add(j + 1) = v1;
                        }
                        j += 2;
                    }
                    if j < j1 {
                        unsafe { *c_p.add(j) = neon::dot_q6_k_q8_k_neon(w_p.add(j * row_bytes), y, nb_k); }
                    }
                    return;
                }
                _ => {}
            }
        }

        #[cfg(target_arch = "aarch64")]
        if use_neon_dotprod && m >= 4 {
            match ty {
                GGML_TYPE_IQ4_XS | GGML_TYPE_Q5_K | GGML_TYPE_Q4_K | GGML_TYPE_Q6_K => {
                    for j in j0..j1 {
                        let w_row = unsafe { w_p.add(j * row_bytes) };
                        let mut rb = 0usize;
                        while rb + 8 <= m {
                            let ys = unsafe {
                                [
                                    q8k_p.add(rb * nb_k),
                                    q8k_p.add((rb + 1) * nb_k),
                                    q8k_p.add((rb + 2) * nb_k),
                                    q8k_p.add((rb + 3) * nb_k),
                                    q8k_p.add((rb + 4) * nb_k),
                                    q8k_p.add((rb + 5) * nb_k),
                                    q8k_p.add((rb + 6) * nb_k),
                                    q8k_p.add((rb + 7) * nb_k),
                                ]
                            };
                            let vals = unsafe {
                                match ty {
                                    GGML_TYPE_IQ4_XS => neon::dot_iq4_xs_q8_k_m8_neon(w_row, ys, nb_k),
                                    GGML_TYPE_Q5_K => neon::dot_q5_k_q8_k_m8_neon(w_row, ys, nb_k),
                                    GGML_TYPE_Q4_K => neon::dot_q4_k_q8_k_m8_neon(w_row, ys, nb_k),
                                    _ => neon::dot_q6_k_q8_k_m8_neon(w_row, ys, nb_k),
                                }
                            };
                            for t in 0..8 {
                                unsafe { *c_p.add((rb + t) * n + j) = vals[t]; }
                            }
                            rb += 8;
                        }
                        while rb + 4 <= m {
                            let ys = unsafe {
                                [
                                    q8k_p.add(rb * nb_k),
                                    q8k_p.add((rb + 1) * nb_k),
                                    q8k_p.add((rb + 2) * nb_k),
                                    q8k_p.add((rb + 3) * nb_k),
                                ]
                            };
                            let vals = unsafe {
                                match ty {
                                    GGML_TYPE_IQ4_XS => neon::dot_iq4_xs_q8_k_m4_neon(w_row, ys, nb_k),
                                    GGML_TYPE_Q5_K => neon::dot_q5_k_q8_k_m4_neon(w_row, ys, nb_k),
                                    GGML_TYPE_Q4_K => neon::dot_q4_k_q8_k_m4_neon(w_row, ys, nb_k),
                                    _ => neon::dot_q6_k_q8_k_m4_neon(w_row, ys, nb_k),
                                }
                            };
                            unsafe {
                                *c_p.add(rb * n + j) = vals[0];
                                *c_p.add((rb + 1) * n + j) = vals[1];
                                *c_p.add((rb + 2) * n + j) = vals[2];
                                *c_p.add((rb + 3) * n + j) = vals[3];
                            }
                            rb += 4;
                        }
                        while rb < m {
                            let y = unsafe { std::slice::from_raw_parts(q8k_p.add(rb * nb_k), nb_k) };
                            let v = unsafe {
                                match ty {
                                    GGML_TYPE_IQ4_XS => neon::dot_iq4_xs_q8_k_neon(w_row, y, nb_k),
                                    GGML_TYPE_Q5_K => neon::dot_q5_k_q8_k_neon(w_row, y, nb_k),
                                    GGML_TYPE_Q4_K => neon::dot_q4_k_q8_k_neon(w_row, y, nb_k),
                                    _ => neon::dot_q6_k_q8_k_neon(w_row, y, nb_k),
                                }
                            };
                            unsafe { *c_p.add(rb * n + j) = v; }
                            rb += 1;
                        }
                    }
                    return;
                }
                GGML_TYPE_IQ4_NL | GGML_TYPE_Q8_0 => {
                    for j in j0..j1 {
                        let w_row = unsafe { w_p.add(j * row_bytes) };
                        let mut rb = 0usize;
                        while rb + 4 <= m {
                            let ys = unsafe {
                                [
                                    q80_p.add(rb * nb_0),
                                    q80_p.add((rb + 1) * nb_0),
                                    q80_p.add((rb + 2) * nb_0),
                                    q80_p.add((rb + 3) * nb_0),
                                ]
                            };
                            let vals = unsafe {
                                if ty == GGML_TYPE_IQ4_NL {
                                    neon::dot_iq4_nl_q8_0_m4_neon(w_row, ys, nb_0)
                                } else {
                                    neon::dot_q8_0_q8_0_m4_neon(w_row, ys, nb_0)
                                }
                            };
                            unsafe {
                                *c_p.add(rb * n + j) = vals[0];
                                *c_p.add((rb + 1) * n + j) = vals[1];
                                *c_p.add((rb + 2) * n + j) = vals[2];
                                *c_p.add((rb + 3) * n + j) = vals[3];
                            }
                            rb += 4;
                        }
                        while rb < m {
                            let y = unsafe { std::slice::from_raw_parts(q80_p.add(rb * nb_0), nb_0) };
                            let v = unsafe {
                                if ty == GGML_TYPE_IQ4_NL {
                                    neon::dot_iq4_nl_q8_0_neon(w_row, y, nb_0)
                                } else {
                                    neon::dot_q8_0_q8_0_neon(w_row, y, nb_0)
                                }
                            };
                            unsafe { *c_p.add(rb * n + j) = v; }
                            rb += 1;
                        }
                    }
                    return;
                }
                _ => {}
            }
        }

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
                            GGML_TYPE_Q3_K if has_f16c => {
                                let y = std::slice::from_raw_parts(q8k_p.add(row * nb_k), nb_k);
                                dot_q3_k_q8_k_avx2(w_row, y, nb_k)
                            }
                            GGML_TYPE_Q4_K if has_f16c => {
                                let y = std::slice::from_raw_parts(q8k_p.add(row * nb_k), nb_k);
                                dot_q4_k_q8_k_avx2(w_row, y, nb_k)
                            }
                            GGML_TYPE_Q5_K if has_f16c => {
                                let y = std::slice::from_raw_parts(q8k_p.add(row * nb_k), nb_k);
                                dot_q5_k_q8_k_avx2(w_row, y, nb_k)
                            }
                            GGML_TYPE_Q6_K if has_f16c => {
                                let y = std::slice::from_raw_parts(q8k_p.add(row * nb_k), nb_k);
                                dot_q6_k_q8_k_avx2(w_row, y, nb_k)
                            }
                            GGML_TYPE_IQ4_XS if has_f16c => {
                                let y = std::slice::from_raw_parts(q8k_p.add(row * nb_k), nb_k);
                                dot_iq4_xs_q8_k_avx2(w_row, y, nb_k)
                            }
                            GGML_TYPE_IQ3_S if has_f16c => {
                                let y = std::slice::from_raw_parts(q8k_p.add(row * nb_k), nb_k);
                                dot_iq3_s_q8_k_avx2(w_row, y, nb_k)
                            }
                            _ => dot_quant_row_scalar(ty, w_row, a_p.add(row * k), k),
                        }
                    } else {
                        dot_quant_row_scalar(ty, w_row, a_p.add(row * k), k)
                    }
                    #[cfg(target_arch = "aarch64")]
                    {
                        match ty {
                            GGML_TYPE_F32 => neon::dot_f32_neon(w_row as *const f32, a_p.add(row * k), k),
                            GGML_TYPE_F16 => neon::dot_f16_neon(w_row as *const u16, a_p.add(row * k), k),
                            GGML_TYPE_BF16 => neon::dot_bf16_neon(w_row as *const u16, a_p.add(row * k), k),
                            GGML_TYPE_Q4_0 if use_neon_dotprod => {
                                let y = std::slice::from_raw_parts(q80_p.add(row * nb_0), nb_0);
                                neon::dot_q4_0_q8_0_neon(w_row, y, nb_0)
                            }
                            GGML_TYPE_Q8_0 if use_neon_dotprod => {
                                let y = std::slice::from_raw_parts(q80_p.add(row * nb_0), nb_0);
                                neon::dot_q8_0_q8_0_neon(w_row, y, nb_0)
                            }
                            GGML_TYPE_IQ4_NL if use_neon_dotprod => {
                                let y = std::slice::from_raw_parts(q80_p.add(row * nb_0), nb_0);
                                neon::dot_iq4_nl_q8_0_neon(w_row, y, nb_0)
                            }
                            GGML_TYPE_Q3_K if use_neon_dotprod => {
                                let y = std::slice::from_raw_parts(q8k_p.add(row * nb_k), nb_k);
                                neon::dot_q3_k_q8_k_neon(w_row, y, nb_k)
                            }
                            GGML_TYPE_Q4_K if use_neon_dotprod => {
                                let y = std::slice::from_raw_parts(q8k_p.add(row * nb_k), nb_k);
                                neon::dot_q4_k_q8_k_neon(w_row, y, nb_k)
                            }
                            GGML_TYPE_Q5_K if use_neon_dotprod => {
                                let y = std::slice::from_raw_parts(q8k_p.add(row * nb_k), nb_k);
                                neon::dot_q5_k_q8_k_neon(w_row, y, nb_k)
                            }
                            GGML_TYPE_Q6_K if use_neon_dotprod => {
                                let y = std::slice::from_raw_parts(q8k_p.add(row * nb_k), nb_k);
                                neon::dot_q6_k_q8_k_neon(w_row, y, nb_k)
                            }
                            GGML_TYPE_IQ4_XS if use_neon_dotprod => {
                                let y = std::slice::from_raw_parts(q8k_p.add(row * nb_k), nb_k);
                                neon::dot_iq4_xs_q8_k_neon(w_row, y, nb_k)
                            }
                            GGML_TYPE_IQ3_S if use_neon_dotprod => {
                                let y = std::slice::from_raw_parts(q8k_p.add(row * nb_k), nb_k);
                                neon::dot_iq3_s_q8_k_neon(w_row, y, nb_k)
                            }
                            _ => dot_quant_row_scalar(ty, w_row, a_p.add(row * k), k),
                        }
                    }
                    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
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
    crate::sys::mmap_stream_done(w_ptr, total_w_bytes);
}

// ============================================================================
// Top-Level Extended `V` Dispatcher (called by `vec_ops::exec_vec_op`)
// ============================================================================

pub unsafe fn exec_ext_vec_op(a: u64, b: u64, dst: u64, len: u64, op: u64) -> bool {
    match op {
        VEC_F32_SILU => {
            let n = len as usize;
            #[cfg(target_arch = "x86_64")]
            if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                if n >= 32_768 {
                    let nt = crate::vec_ops::active_thread_count().min(n / 4096).max(1);
                    let aa = a as usize;
                    let dd = dst as usize;
                    crate::vec_ops::run_parallel_pool(nt, |tid, nthreads| {
                        let s0 = (n * tid) / nthreads;
                        let s1 = (n * (tid + 1)) / nthreads;
                        unsafe { silu_f32_avx2_slice((aa as *const f32).add(s0), (dd as *mut f32).add(s0), s1 - s0); }
                    });
                } else {
                    silu_f32_avx2_slice(a as *const f32, dst as *mut f32, n);
                }
                return true;
            }
            #[cfg(target_arch = "aarch64")]
            {
                if n >= 32_768 {
                    let nt = crate::vec_ops::active_thread_count().min(n / 4096).max(1);
                    let aa = a as usize;
                    let dd = dst as usize;
                    crate::vec_ops::run_parallel_pool(nt, |tid, nthreads| {
                        let s0 = (n * tid) / nthreads;
                        let s1 = (n * (tid + 1)) / nthreads;
                        unsafe { neon::silu_f32_neon_slice((aa as *const f32).add(s0), (dd as *mut f32).add(s0), s1 - s0); }
                    });
                } else {
                    neon::silu_f32_neon_slice(a as *const f32, dst as *mut f32, n);
                }
                return true;
            }
            #[cfg(not(target_arch = "aarch64"))]
            {
                let pa = a as *const f32;
                let pd = dst as *mut f32;
                for i in 0..n {
                    let x = *pa.add(i);
                    *pd.add(i) = x / (1.0f32 + (-x).exp());
                }
                true
            }
        }
        VEC_F32_SIGMOID => {
            let n = len as usize;
            #[cfg(target_arch = "x86_64")]
            if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                if n >= 32_768 {
                    let nt = crate::vec_ops::active_thread_count().min(n / 4096).max(1);
                    let aa = a as usize;
                    let dd = dst as usize;
                    crate::vec_ops::run_parallel_pool(nt, |tid, nthreads| {
                        let s0 = (n * tid) / nthreads;
                        let s1 = (n * (tid + 1)) / nthreads;
                        unsafe { sigmoid_f32_avx2_slice((aa as *const f32).add(s0), (dd as *mut f32).add(s0), s1 - s0); }
                    });
                } else {
                    sigmoid_f32_avx2_slice(a as *const f32, dst as *mut f32, n);
                }
                return true;
            }
            #[cfg(target_arch = "aarch64")]
            {
                if n >= 32_768 {
                    let nt = crate::vec_ops::active_thread_count().min(n / 4096).max(1);
                    let aa = a as usize;
                    let dd = dst as usize;
                    crate::vec_ops::run_parallel_pool(nt, |tid, nthreads| {
                        let s0 = (n * tid) / nthreads;
                        let s1 = (n * (tid + 1)) / nthreads;
                        unsafe { neon::sigmoid_f32_neon_slice((aa as *const f32).add(s0), (dd as *mut f32).add(s0), s1 - s0); }
                    });
                } else {
                    neon::sigmoid_f32_neon_slice(a as *const f32, dst as *mut f32, n);
                }
                return true;
            }
            #[cfg(not(target_arch = "aarch64"))]
            {
                let pa = a as *const f32;
                let pd = dst as *mut f32;
                for i in 0..n {
                    let x = *pa.add(i);
                    *pd.add(i) = 1.0f32 / (1.0f32 + (-x).exp());
                }
                true
            }
        }
        VEC_F32_TO_F16 => {
            let n = len as usize;
            #[cfg(target_arch = "x86_64")]
            if std::is_x86_feature_detected!("f16c") && std::is_x86_feature_detected!("avx2") {
                f32_to_f16_avx2(a as *const f32, dst as *mut u16, n);
                return true;
            }
            #[cfg(target_arch = "aarch64")]
            {
                neon::f32_to_f16_neon_slice(a as *const f32, dst as *mut u16, n);
                return true;
            }
            #[cfg(not(target_arch = "aarch64"))]
            {
                let pa = a as *const f32;
                let pd = dst as *mut u16;
                for i in 0..n {
                    *pd.add(i) = f32_to_f16(*pa.add(i)).to_le();
                }
                true
            }
        }
        VEC_F16_TO_F32 => {
            let n = len as usize;
            #[cfg(target_arch = "x86_64")]
            if std::is_x86_feature_detected!("f16c") && std::is_x86_feature_detected!("avx2") {
                f16_to_f32_avx2(a as *const u16, dst as *mut f32, n);
                return true;
            }
            #[cfg(target_arch = "aarch64")]
            {
                neon::f16_to_f32_neon_slice(a as *const u16, dst as *mut f32, n);
                return true;
            }
            #[cfg(not(target_arch = "aarch64"))]
            {
                let pa = a as *const u16;
                let pd = dst as *mut f32;
                for i in 0..n {
                    *pd.add(i) = f16_to_f32(u16::from_le(*pa.add(i)));
                }
                true
            }
        }
        VEC_DELTANET_BATCH => {
            exec_deltanet_batch(a as *mut f32, b as *const u64, dst as *mut f32, len as usize);
            true
        }
        VEC_GQA_BATCH => {
            exec_gqa_batch(a as *const u16, b as *const u64, dst as *mut f32, len as usize);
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

// ============================================================================
// High-Throughput Batched Prefill (`M >= 8`, `K % 256 == 0`):
// Fast AVX2 Superblock Dequantization (once per 32 tokens!) + Zero-Spill 4x3 FMA Microkernel
// ============================================================================

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
#[inline]
unsafe fn dequant_blk_iq4_xs_avx2(blk: *const u8, dst: *mut f32) {
    use std::arch::x86_64::*;
    let d = f16_to_f32_f16c(read_u16_le(blk));
    let mut sh = read_u16_le(blk.add(2)) as u32;
    let mut sl = read_u32_le(blk.add(4));
    let mut qs = blk.add(8);
    let lut = _mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i);
    let m4 = _mm_set1_epi8(0x0F);
    for ib in 0..8usize {
        let ls = (((sl & 0x0F) | ((sh & 3) << 4)) as i32) - 32;
        let dl = _mm256_set1_ps(d * (ls as f32));
        sl >>= 4;
        sh >>= 2;
        let raw = _mm_loadu_si128(qs as *const __m128i);
        qs = qs.add(16);
        let lo16 = _mm_shuffle_epi8(lut, _mm_and_si128(raw, m4));
        let hi16 = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), m4));
        let out = dst.add(ib * 32);
        _mm256_storeu_ps(out, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo16)), dl));
        _mm256_storeu_ps(out.add(8), _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo16, 8))), dl));
        _mm256_storeu_ps(out.add(16), _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi16)), dl));
        _mm256_storeu_ps(out.add(24), _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi16, 8))), dl));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
#[inline]
unsafe fn dequant_blk_q4_k_avx2(blk: *const u8, dst: *mut f32) {
    use std::arch::x86_64::*;
    let d = f16_to_f32_f16c(read_u16_le(blk));
    let dmin = f16_to_f32_f16c(read_u16_le(blk.add(2)));
    let (sc, mn) = decode_scales_mins_k4(blk.add(4));
    let mut qs = blk.add(16);
    let m4 = _mm_set1_epi8(0x0F);
    for j in 0..4usize {
        let is = j * 2;
        let d1 = _mm256_set1_ps(d * (sc[is] as f32));
        let m1 = _mm256_set1_ps(-dmin * (mn[is] as f32));
        let d2 = _mm256_set1_ps(d * (sc[is + 1] as f32));
        let m2 = _mm256_set1_ps(-dmin * (mn[is + 1] as f32));
        let q0 = _mm_loadu_si128(qs as *const __m128i);
        let q1 = _mm_loadu_si128(qs.add(16) as *const __m128i);
        qs = qs.add(32);
        let out = dst.add(j * 64);
        let l0 = _mm_and_si128(q0, m4);
        let l1 = _mm_and_si128(q1, m4);
        _mm256_storeu_ps(out, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(l0)), d1, m1));
        _mm256_storeu_ps(out.add(8), _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(l0, 8))), d1, m1));
        _mm256_storeu_ps(out.add(16), _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(l1)), d1, m1));
        _mm256_storeu_ps(out.add(24), _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(l1, 8))), d1, m1));
        let h0 = _mm_and_si128(_mm_srli_epi16(q0, 4), m4);
        let h1 = _mm_and_si128(_mm_srli_epi16(q1, 4), m4);
        _mm256_storeu_ps(out.add(32), _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(h0)), d2, m2));
        _mm256_storeu_ps(out.add(40), _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(h0, 8))), d2, m2));
        _mm256_storeu_ps(out.add(48), _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(h1)), d2, m2));
        _mm256_storeu_ps(out.add(56), _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(h1, 8))), d2, m2));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
#[inline]
unsafe fn dequant_blk_q5_k_avx2(blk: *const u8, dst: *mut f32) {
    use std::arch::x86_64::*;
    let d = f16_to_f32_f16c(read_u16_le(blk));
    let dmin = f16_to_f32_f16c(read_u16_le(blk.add(2)));
    let (sc, mn) = decode_scales_mins_k4(blk.add(4));
    let mut qh = _mm256_loadu_si256(blk.add(16) as *const __m256i);
    let mut ql = blk.add(48);
    let m4 = _mm256_set1_epi8(0x0F);
    let m1 = _mm256_set1_epi8(0x01);
    let m2 = _mm256_set1_epi8(0x02);
    for j in 0..4usize {
        let is = j * 2;
        let d1 = _mm256_set1_ps(d * (sc[is] as f32));
        let m1v = _mm256_set1_ps(-dmin * (mn[is] as f32));
        let d2 = _mm256_set1_ps(d * (sc[is + 1] as f32));
        let m2v = _mm256_set1_ps(-dmin * (mn[is + 1] as f32));
        let qlv = _mm256_loadu_si256(ql as *const __m256i);
        ql = ql.add(32);
        let q5l = _mm256_or_si256(_mm256_and_si256(qlv, m4), _mm256_slli_epi16(_mm256_and_si256(qh, m1), 4));
        let q5h = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(qlv, 4), m4), _mm256_slli_epi16(_mm256_and_si256(qh, m2), 3));
        qh = _mm256_srli_epi16(qh, 2);

        let out = dst.add(j * 64);
        let l0 = _mm256_castsi256_si128(q5l);
        let l1 = _mm256_extracti128_si256(q5l, 1);
        _mm256_storeu_ps(out, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(l0)), d1, m1v));
        _mm256_storeu_ps(out.add(8), _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(l0, 8))), d1, m1v));
        _mm256_storeu_ps(out.add(16), _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(l1)), d1, m1v));
        _mm256_storeu_ps(out.add(24), _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(l1, 8))), d1, m1v));

        let h0 = _mm256_castsi256_si128(q5h);
        let h1 = _mm256_extracti128_si256(q5h, 1);
        _mm256_storeu_ps(out.add(32), _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(h0)), d2, m2v));
        _mm256_storeu_ps(out.add(40), _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(h0, 8))), d2, m2v));
        _mm256_storeu_ps(out.add(48), _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(h1)), d2, m2v));
        _mm256_storeu_ps(out.add(56), _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(h1, 8))), d2, m2v));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
#[inline]
unsafe fn dequant_blk_q6_k_avx2(blk: *const u8, dst: *mut f32) {
    use std::arch::x86_64::*;
    let d = f16_to_f32_f16c(read_u16_le(blk.add(208)));
    let mut ql = blk;
    let mut qh = blk.add(128);
    let mut sc = blk.add(192) as *const i8;
    let m4 = _mm256_set1_epi8(0x0F);
    let m2 = _mm256_set1_epi8(0x03);
    let s32 = _mm256_set1_epi8(32);
    for n in 0..2usize {
        let ql0 = _mm256_loadu_si256(ql as *const __m256i);
        let ql1 = _mm256_loadu_si256(ql.add(32) as *const __m256i);
        let qhv = _mm256_loadu_si256(qh as *const __m256i);
        let qs = [
            _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(ql0, m4), _mm256_slli_epi16(_mm256_and_si256(qhv, m2), 4)), s32),
            _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(ql1, m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 2), m2), 4)), s32),
            _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 4), m2), 4)), s32),
            _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 6), m2), 4)), s32),
        ];
        for g in 0..4usize {
            let d_lo = _mm256_set1_ps(d * (*sc.add(g * 2) as f32));
            let d_hi = _mm256_set1_ps(d * (*sc.add(g * 2 + 1) as f32));
            let lo = _mm256_castsi256_si128(qs[g]);
            let hi = _mm256_extracti128_si256(qs[g], 1);
            let out = dst.add(n * 128 + g * 32);
            _mm256_storeu_ps(out, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), d_lo));
            _mm256_storeu_ps(out.add(8), _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8))), d_lo));
            _mm256_storeu_ps(out.add(16), _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), d_hi));
            _mm256_storeu_ps(out.add(24), _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8))), d_hi));
        }
        ql = ql.add(64);
        qh = qh.add(32);
        sc = sc.add(8);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
#[inline]
unsafe fn dequant_256_avx2(ty: u64, blk: *const u8, dst: *mut f32) {
    match ty {
        GGML_TYPE_IQ4_XS => dequant_blk_iq4_xs_avx2(blk, dst),
        GGML_TYPE_Q5_K => dequant_blk_q5_k_avx2(blk, dst),
        GGML_TYPE_Q4_K => dequant_blk_q4_k_avx2(blk, dst),
        GGML_TYPE_Q6_K => dequant_blk_q6_k_avx2(blk, dst),
        _ => dequantize_row(ty, blk, dst, 256),
    }
}

/// In-register AVX2 8x8 f32 transpose: `src[r * 256 + col..+8]` (`r=0..8`) -> `dst[(col+p)*16 + dst_col..+8]` (`p=0..8`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn transpose_8x8_to_panel16_avx2(src: *const f32, src_stride: usize, dst: *mut f32) {
    use std::arch::x86_64::*;
    let r0 = _mm256_loadu_ps(src);
    let r1 = _mm256_loadu_ps(src.add(src_stride));
    let r2 = _mm256_loadu_ps(src.add(src_stride * 2));
    let r3 = _mm256_loadu_ps(src.add(src_stride * 3));
    let r4 = _mm256_loadu_ps(src.add(src_stride * 4));
    let r5 = _mm256_loadu_ps(src.add(src_stride * 5));
    let r6 = _mm256_loadu_ps(src.add(src_stride * 6));
    let r7 = _mm256_loadu_ps(src.add(src_stride * 7));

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

    _mm256_storeu_ps(dst, _mm256_permute2f128_ps(s0, s4, 0x20));
    _mm256_storeu_ps(dst.add(16), _mm256_permute2f128_ps(s1, s5, 0x20));
    _mm256_storeu_ps(dst.add(32), _mm256_permute2f128_ps(s2, s6, 0x20));
    _mm256_storeu_ps(dst.add(48), _mm256_permute2f128_ps(s3, s7, 0x20));
    _mm256_storeu_ps(dst.add(64), _mm256_permute2f128_ps(s0, s4, 0x31));
    _mm256_storeu_ps(dst.add(80), _mm256_permute2f128_ps(s1, s5, 0x31));
    _mm256_storeu_ps(dst.add(96), _mm256_permute2f128_ps(s2, s6, 0x31));
    _mm256_storeu_ps(dst.add(112), _mm256_permute2f128_ps(s3, s7, 0x31));
}

/// Zero-spill Haswell 6x16 broadcast-A × vector-B AVX2+FMA microkernel over K=64 (4 KiB L1 panel!):
/// 12 FMA accumulators + 2 B regs + 1 broadcast A reg = 15 YMMs (ZERO spills, ZERO hsums, 100% L1D!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn f32_gemm_6x16_k64_avx2(
    a0: *const f32,
    a1: *const f32,
    a2: *const f32,
    a3: *const f32,
    a4: *const f32,
    a5: *const f32,
    b_panel: *const f32, // [64][16] = 4 KiB
    c: *mut f32,         // [mb][16], starting at row `t`
) {
    use std::arch::x86_64::*;
    let mut c00 = _mm256_loadu_ps(c);
    let mut c01 = _mm256_loadu_ps(c.add(8));
    let mut c10 = _mm256_loadu_ps(c.add(16));
    let mut c11 = _mm256_loadu_ps(c.add(24));
    let mut c20 = _mm256_loadu_ps(c.add(32));
    let mut c21 = _mm256_loadu_ps(c.add(40));
    let mut c30 = _mm256_loadu_ps(c.add(48));
    let mut c31 = _mm256_loadu_ps(c.add(56));
    let mut c40 = _mm256_loadu_ps(c.add(64));
    let mut c41 = _mm256_loadu_ps(c.add(72));
    let mut c50 = _mm256_loadu_ps(c.add(80));
    let mut c51 = _mm256_loadu_ps(c.add(88));

    let mut bp = b_panel;
    for p in 0..64usize {
        let b0 = _mm256_loadu_ps(bp);
        let b1 = _mm256_loadu_ps(bp.add(8));
        bp = bp.add(16);

        let va = _mm256_broadcast_ss(&*a0.add(p));
        c00 = _mm256_fmadd_ps(va, b0, c00);
        c01 = _mm256_fmadd_ps(va, b1, c01);

        let va = _mm256_broadcast_ss(&*a1.add(p));
        c10 = _mm256_fmadd_ps(va, b0, c10);
        c11 = _mm256_fmadd_ps(va, b1, c11);

        let va = _mm256_broadcast_ss(&*a2.add(p));
        c20 = _mm256_fmadd_ps(va, b0, c20);
        c21 = _mm256_fmadd_ps(va, b1, c21);

        let va = _mm256_broadcast_ss(&*a3.add(p));
        c30 = _mm256_fmadd_ps(va, b0, c30);
        c31 = _mm256_fmadd_ps(va, b1, c31);

        let va = _mm256_broadcast_ss(&*a4.add(p));
        c40 = _mm256_fmadd_ps(va, b0, c40);
        c41 = _mm256_fmadd_ps(va, b1, c41);

        let va = _mm256_broadcast_ss(&*a5.add(p));
        c50 = _mm256_fmadd_ps(va, b0, c50);
        c51 = _mm256_fmadd_ps(va, b1, c51);
    }

    _mm256_storeu_ps(c, c00);
    _mm256_storeu_ps(c.add(8), c01);
    _mm256_storeu_ps(c.add(16), c10);
    _mm256_storeu_ps(c.add(24), c11);
    _mm256_storeu_ps(c.add(32), c20);
    _mm256_storeu_ps(c.add(40), c21);
    _mm256_storeu_ps(c.add(48), c30);
    _mm256_storeu_ps(c.add(56), c31);
    _mm256_storeu_ps(c.add(64), c40);
    _mm256_storeu_ps(c.add(72), c41);
    _mm256_storeu_ps(c.add(80), c50);
    _mm256_storeu_ps(c.add(88), c51);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn f32_gemm_2x16_k64_avx2(a0: *const f32, a1: *const f32, b_panel: *const f32, c: *mut f32) {
    use std::arch::x86_64::*;
    let mut c00 = _mm256_loadu_ps(c);
    let mut c01 = _mm256_loadu_ps(c.add(8));
    let mut c10 = _mm256_loadu_ps(c.add(16));
    let mut c11 = _mm256_loadu_ps(c.add(24));
    let mut bp = b_panel;
    for p in 0..64usize {
        let b0 = _mm256_loadu_ps(bp);
        let b1 = _mm256_loadu_ps(bp.add(8));
        bp = bp.add(16);
        let va0 = _mm256_broadcast_ss(&*a0.add(p));
        c00 = _mm256_fmadd_ps(va0, b0, c00);
        c01 = _mm256_fmadd_ps(va0, b1, c01);
        let va1 = _mm256_broadcast_ss(&*a1.add(p));
        c10 = _mm256_fmadd_ps(va1, b0, c10);
        c11 = _mm256_fmadd_ps(va1, b1, c11);
    }
    _mm256_storeu_ps(c, c00);
    _mm256_storeu_ps(c.add(8), c01);
    _mm256_storeu_ps(c.add(16), c10);
    _mm256_storeu_ps(c.add(24), c11);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn f32_gemm_1x16_k64_avx2(a0: *const f32, b_panel: *const f32, c: *mut f32) {
    use std::arch::x86_64::*;
    let mut c0 = _mm256_loadu_ps(c);
    let mut c1 = _mm256_loadu_ps(c.add(8));
    let mut bp = b_panel;
    for p in 0..64usize {
        let va = _mm256_broadcast_ss(&*a0.add(p));
        c0 = _mm256_fmadd_ps(va, _mm256_loadu_ps(bp), c0);
        c1 = _mm256_fmadd_ps(va, _mm256_loadu_ps(bp.add(8)), c1);
        bp = bp.add(16);
    }
    _mm256_storeu_ps(c, c0);
    _mm256_storeu_ps(c.add(8), c1);
}

#[cfg(target_arch = "x86_64")]
unsafe fn exec_qmatmul_f32_tiled_avx2(
    a_ptr: *const f32,
    w_ptr: *const u8,
    c_ptr: *mut f32,
    m: usize,
    n: usize,
    k: usize,
    ty: u64,
    row_bytes: usize,
) {
    thread_local! {
        static TLS_A_PACKED: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    let nb_k = k / 256;
    let blk256_bytes = row_bytes / nb_k;
    let w_addr = w_ptr as usize;
    let c_addr = c_ptr as usize;
    let req_threads = crate::vec_ops::active_thread_count().min(n).max(1);

    let mut m0 = 0usize;
    while m0 < m {
        let mb = (m - m0).min(32);
        let need_a = nb_k * mb * 256;
        let mut ap_addr = 0usize;
        TLS_A_PACKED.with(|cell| {
            let mut buf = cell.borrow_mut();
            if buf.len() < need_a {
                buf.resize(need_a, 0.0f32);
            }
            ap_addr = buf.as_mut_ptr() as usize;
        });

        let a_src_addr = a_ptr.add(m0 * k) as usize;
        let pack_nt = req_threads.min(mb).max(1);
        crate::vec_ops::run_parallel_pool(pack_nt, |tid, nt| {
            let t0 = (mb * tid) / nt;
            let t1 = (mb * (tid + 1)) / nt;
            let src_p = a_src_addr as *const f32;
            let dst_p = ap_addr as *mut f32;
            for t in t0..t1 {
                for kb in 0..nb_k {
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            src_p.add(t * k + kb * 256),
                            dst_p.add((kb * mb + t) * 256),
                            256,
                        );
                    }
                }
            }
        });

        crate::vec_ops::run_parallel_pool(req_threads, |tid, nthreads| {
            let j0 = (n * tid) / nthreads;
            let j1 = (n * (tid + 1)) / nthreads;
            let w_p = w_addr as *const u8;
            let c_p = c_addr as *mut f32;
            let ap = ap_addr as *const f32;
            // 16 KiB dequant scratch + 4 KiB transposed [64][16] L1 panel + 2 KiB C tile = 22 KiB (< 32 KiB L1D!)
            let mut w_raw = [0.0f32; 16 * 256];
            let mut b_panel = [0.0f32; 64 * 16];
            let mut c_tile = [0.0f32; 32 * 16];

            let mut jb = j0;
            while jb + 16 <= j1 {
                for v in &mut c_tile[..mb * 16] {
                    *v = 0.0;
                }
                for kb in 0..nb_k {
                    let a_kb = unsafe { ap.add(kb * mb * 256) };
                    let w_kb_off = kb * blk256_bytes;
                    unsafe {
                        if kb + 1 < nb_k {
                            let next_off = (kb + 1) * blk256_bytes;
                            for r in 0..16usize {
                                std::arch::x86_64::_mm_prefetch(
                                    w_p.add((jb + r) * row_bytes + next_off) as *const i8,
                                    std::arch::x86_64::_MM_HINT_T0,
                                );
                            }
                        }
                        for r in 0..16usize {
                            dequant_256_avx2(
                                ty,
                                w_p.add((jb + r) * row_bytes + w_kb_off),
                                w_raw.as_mut_ptr().add(r * 256),
                            );
                        }
                        // Process 4 L1-resident K=64 sub-panels (`4 KiB` each!) per superblock
                        for kp in 0..4usize {
                            let col0 = kp * 64;
                            let mut c_off = 0usize;
                            while c_off < 64 {
                                transpose_8x8_to_panel16_avx2(
                                    w_raw.as_ptr().add(col0 + c_off),
                                    256,
                                    b_panel.as_mut_ptr().add(c_off * 16),
                                );
                                transpose_8x8_to_panel16_avx2(
                                    w_raw.as_ptr().add(8 * 256 + col0 + c_off),
                                    256,
                                    b_panel.as_mut_ptr().add(c_off * 16 + 8),
                                );
                                c_off += 8;
                            }
                            let mut t = 0usize;
                            while t + 6 <= mb {
                                f32_gemm_6x16_k64_avx2(
                                    a_kb.add(t * 256 + col0),
                                    a_kb.add((t + 1) * 256 + col0),
                                    a_kb.add((t + 2) * 256 + col0),
                                    a_kb.add((t + 3) * 256 + col0),
                                    a_kb.add((t + 4) * 256 + col0),
                                    a_kb.add((t + 5) * 256 + col0),
                                    b_panel.as_ptr(),
                                    c_tile.as_mut_ptr().add(t * 16),
                                );
                                t += 6;
                            }
                            while t + 2 <= mb {
                                f32_gemm_2x16_k64_avx2(
                                    a_kb.add(t * 256 + col0),
                                    a_kb.add((t + 1) * 256 + col0),
                                    b_panel.as_ptr(),
                                    c_tile.as_mut_ptr().add(t * 16),
                                );
                                t += 2;
                            }
                            if t < mb {
                                f32_gemm_1x16_k64_avx2(
                                    a_kb.add(t * 256 + col0),
                                    b_panel.as_ptr(),
                                    c_tile.as_mut_ptr().add(t * 16),
                                );
                            }
                        }
                    }
                }
                for t in 0..mb {
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            c_tile.as_ptr().add(t * 16),
                            c_p.add((m0 + t) * n + jb),
                            16,
                        );
                    }
                }
                jb += 16;
            }
            // Tail `jb..j1` (< 16 rows)
            while jb < j1 {
                for t in 0..mb {
                    c_tile[t] = 0.0;
                }
                for kb in 0..nb_k {
                    let a_kb = unsafe { ap.add(kb * mb * 256) };
                    unsafe {
                        dequant_256_avx2(ty, w_p.add(jb * row_bytes + kb * blk256_bytes), w_raw.as_mut_ptr());
                        for t in 0..mb {
                            c_tile[t] += dot_f32_avx2(w_raw.as_ptr(), a_kb.add(t * 256), 256);
                        }
                    }
                }
                for t in 0..mb {
                    unsafe { *c_p.add((m0 + t) * n + jb) = c_tile[t]; }
                }
                jb += 1;
            }
        });
        m0 += mb;
    }
}

/// Fused multi-threaded AVX2+FMA Gated DeltaNet recurrence + gated RMSNorm across `bs` tokens
/// and all `num_v_heads` heads. Each worker keeps each 128×128 (`64 KiB`) head state `S` resident
/// in L2 cache across all `t = 0..bs-1` and updates each 512 B row of `S` in a single DRAM pass!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn deltanet_head_step_128_avx2(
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
    use std::arch::x86_64::*;
    let v_expg = _mm256_set1_ps(expg);
    let mut sum_sq = 0.0f64;

    for r in 0..128usize {
        let row = s_head.add(r * 128);
        // Pass 1 on row `r` (512 B = 8 cache lines, stays in L1!): S[r] *= expg; sk = dot(S[r], k)
        let mut d0 = _mm256_setzero_ps();
        let mut d1 = _mm256_setzero_ps();
        let mut d2 = _mm256_setzero_ps();
        let mut d3 = _mm256_setzero_ps();
        let mut c = 0usize;
        while c < 128 {
            let s0 = _mm256_mul_ps(_mm256_loadu_ps(row.add(c)), v_expg);
            let s1 = _mm256_mul_ps(_mm256_loadu_ps(row.add(c + 8)), v_expg);
            let s2 = _mm256_mul_ps(_mm256_loadu_ps(row.add(c + 16)), v_expg);
            let s3 = _mm256_mul_ps(_mm256_loadu_ps(row.add(c + 24)), v_expg);
            _mm256_storeu_ps(row.add(c), s0);
            _mm256_storeu_ps(row.add(c + 8), s1);
            _mm256_storeu_ps(row.add(c + 16), s2);
            _mm256_storeu_ps(row.add(c + 24), s3);
            d0 = _mm256_fmadd_ps(s0, _mm256_loadu_ps(k.add(c)), d0);
            d1 = _mm256_fmadd_ps(s1, _mm256_loadu_ps(k.add(c + 8)), d1);
            d2 = _mm256_fmadd_ps(s2, _mm256_loadu_ps(k.add(c + 16)), d2);
            d3 = _mm256_fmadd_ps(s3, _mm256_loadu_ps(k.add(c + 24)), d3);
            c += 32;
        }
        let d_sum = _mm256_add_ps(_mm256_add_ps(d0, d1), _mm256_add_ps(d2, d3));
        let sk_r = hsum256_ps(d_sum);
        let delta_r = (*v.add(r) - sk_r) * beta;
        let v_delta = _mm256_set1_ps(delta_r);

        // Pass 2 on row `r` (100% L1 hit!): S[r] += delta_r * k; out[r] = dot(S[r], q) * scale
        let mut o0 = _mm256_setzero_ps();
        let mut o1 = _mm256_setzero_ps();
        let mut o2 = _mm256_setzero_ps();
        let mut o3 = _mm256_setzero_ps();
        c = 0;
        while c < 128 {
            let s0 = _mm256_fmadd_ps(v_delta, _mm256_loadu_ps(k.add(c)), _mm256_loadu_ps(row.add(c)));
            let s1 = _mm256_fmadd_ps(v_delta, _mm256_loadu_ps(k.add(c + 8)), _mm256_loadu_ps(row.add(c + 8)));
            let s2 = _mm256_fmadd_ps(v_delta, _mm256_loadu_ps(k.add(c + 16)), _mm256_loadu_ps(row.add(c + 16)));
            let s3 = _mm256_fmadd_ps(v_delta, _mm256_loadu_ps(k.add(c + 24)), _mm256_loadu_ps(row.add(c + 24)));
            _mm256_storeu_ps(row.add(c), s0);
            _mm256_storeu_ps(row.add(c + 8), s1);
            _mm256_storeu_ps(row.add(c + 16), s2);
            _mm256_storeu_ps(row.add(c + 24), s3);
            o0 = _mm256_fmadd_ps(s0, _mm256_loadu_ps(q.add(c)), o0);
            o1 = _mm256_fmadd_ps(s1, _mm256_loadu_ps(q.add(c + 8)), o1);
            o2 = _mm256_fmadd_ps(s2, _mm256_loadu_ps(q.add(c + 16)), o2);
            o3 = _mm256_fmadd_ps(s3, _mm256_loadu_ps(q.add(c + 24)), o3);
            c += 32;
        }
        let o_sum = _mm256_add_ps(_mm256_add_ps(o0, o1), _mm256_add_ps(o2, o3));
        let ov = hsum256_ps(o_sum) * scale;
        *out.add(r) = ov;
        sum_sq += (ov as f64) * (ov as f64);
    }

    // Fused per-head gated RMSNorm: `out[c] = out[c] * inv * ssm_norm[c] * z_silu[c]`
    let inv = (sum_sq / 128.0 + eps).sqrt().recip() as f32;
    let v_inv = _mm256_set1_ps(inv);
    let mut c = 0usize;
    while c < 128 {
        let ov = _mm256_mul_ps(_mm256_loadu_ps(out.add(c)), v_inv);
        let nw = _mm256_loadu_ps(ssm_norm.add(c));
        let zv = _mm256_loadu_ps(z_silu.add(c));
        _mm256_storeu_ps(out.add(c), _mm256_mul_ps(_mm256_mul_ps(ov, nw), zv));
        c += 8;
    }
}

#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
unsafe fn deltanet_head_step_128_scalar(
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
    let mut sum_sq = 0.0f64;
    for r in 0..128usize {
        let row = s_head.add(r * 128);
        let mut sk = 0.0f32;
        for c in 0..128usize {
            let nv = *row.add(c) * expg;
            *row.add(c) = nv;
            sk += nv * *k.add(c);
        }
        let delta = (*v.add(r) - sk) * beta;
        let mut acc = 0.0f32;
        for c in 0..128usize {
            let nv = *row.add(c) + delta * *k.add(c);
            *row.add(c) = nv;
            acc += nv * *q.add(c);
        }
        let ov = acc * scale;
        *out.add(r) = ov;
        sum_sq += (ov as f64) * (ov as f64);
    }
    let inv = (sum_sq / 128.0 + eps).sqrt().recip() as f32;
    for c in 0..128usize {
        *out.add(c) = *out.add(c) * inv * *ssm_norm.add(c) * *z_silu.add(c);
    }
}

/// Fast replay-only DeltaNet state update (skips `S@q` output & gated RMSNorm for speculative rollback).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn deltanet_head_replay_128_avx2(
    s_head: *mut f32,
    k: *const f32,
    v: *const f32,
    expg: f32,
    beta: f32,
) {
    use std::arch::x86_64::*;
    let v_expg = _mm256_set1_ps(expg);
    for r in 0..128usize {
        let row = s_head.add(r * 128);
        let mut d0 = _mm256_setzero_ps();
        let mut d1 = _mm256_setzero_ps();
        let mut d2 = _mm256_setzero_ps();
        let mut d3 = _mm256_setzero_ps();
        let mut c = 0usize;
        while c < 128 {
            let s0 = _mm256_mul_ps(_mm256_loadu_ps(row.add(c)), v_expg);
            let s1 = _mm256_mul_ps(_mm256_loadu_ps(row.add(c + 8)), v_expg);
            let s2 = _mm256_mul_ps(_mm256_loadu_ps(row.add(c + 16)), v_expg);
            let s3 = _mm256_mul_ps(_mm256_loadu_ps(row.add(c + 24)), v_expg);
            _mm256_storeu_ps(row.add(c), s0);
            _mm256_storeu_ps(row.add(c + 8), s1);
            _mm256_storeu_ps(row.add(c + 16), s2);
            _mm256_storeu_ps(row.add(c + 24), s3);
            d0 = _mm256_fmadd_ps(s0, _mm256_loadu_ps(k.add(c)), d0);
            d1 = _mm256_fmadd_ps(s1, _mm256_loadu_ps(k.add(c + 8)), d1);
            d2 = _mm256_fmadd_ps(s2, _mm256_loadu_ps(k.add(c + 16)), d2);
            d3 = _mm256_fmadd_ps(s3, _mm256_loadu_ps(k.add(c + 24)), d3);
            c += 32;
        }
        let sk_r = hsum256_ps(_mm256_add_ps(_mm256_add_ps(d0, d1), _mm256_add_ps(d2, d3)));
        let v_delta = _mm256_set1_ps((*v.add(r) - sk_r) * beta);
        c = 0;
        while c < 128 {
            _mm256_storeu_ps(row.add(c), _mm256_fmadd_ps(v_delta, _mm256_loadu_ps(k.add(c)), _mm256_loadu_ps(row.add(c))));
            _mm256_storeu_ps(row.add(c + 8), _mm256_fmadd_ps(v_delta, _mm256_loadu_ps(k.add(c + 8)), _mm256_loadu_ps(row.add(c + 8))));
            _mm256_storeu_ps(row.add(c + 16), _mm256_fmadd_ps(v_delta, _mm256_loadu_ps(k.add(c + 16)), _mm256_loadu_ps(row.add(c + 16))));
            _mm256_storeu_ps(row.add(c + 24), _mm256_fmadd_ps(v_delta, _mm256_loadu_ps(k.add(c + 24)), _mm256_loadu_ps(row.add(c + 24))));
            c += 32;
        }
    }
}

#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
unsafe fn deltanet_head_replay_128_scalar(
    s_head: *mut f32,
    k: *const f32,
    v: *const f32,
    expg: f32,
    beta: f32,
) {
    for r in 0..128usize {
        let row = s_head.add(r * 128);
        let mut sk = 0.0f32;
        for c in 0..128usize {
            let nv = *row.add(c) * expg;
            *row.add(c) = nv;
            sk += nv * *k.add(c);
        }
        let delta = (*v.add(r) - sk) * beta;
        for c in 0..128usize {
            *row.add(c) += delta * *k.add(c);
        }
    }
}

unsafe fn exec_deltanet_batch(s_layer: *mut f32, desc: *const u64, dst: *mut f32, s_bytes: usize) {
    if s_layer.is_null() || desc.is_null() || dst.is_null() {
        return;
    }
    let qkv_addr = *desc.add(0) as usize;
    let z_addr = *desc.add(1) as usize;
    let alpha_addr = *desc.add(2) as usize;
    let beta_addr = *desc.add(3) as usize;
    let dt_addr = *desc.add(4) as usize;
    let a_addr = *desc.add(5) as usize;
    let norm_addr = *desc.add(6) as usize;
    let eps = f64::from_bits(*desc.add(7));
    let bs = (*desc.add(8)) as usize;
    let conv_dim = (*desc.add(9)) as usize;
    let num_k_heads = (*desc.add(10)) as usize;
    let num_v_heads = (*desc.add(11)) as usize;
    let snap_addr = *desc.add(12) as usize;
    let mode_flags = *desc.add(13); // 0=normal, 1=snapshot s->snap then run, 2=restore snap->s then replay-only

    if bs > 32 || num_k_heads == 0 || num_k_heads > 64 || num_v_heads == 0 || num_v_heads > 64 {
        return;
    }
    if mode_flags != 2 && bs == 0 {
        return;
    }
    if mode_flags == 2 {
        if snap_addr == 0 {
            return;
        }
        if bs > 0 && (qkv_addr == 0 || alpha_addr == 0 || beta_addr == 0 || dt_addr == 0 || a_addr == 0) {
            return;
        }
    } else if qkv_addr == 0 || z_addr == 0 || alpha_addr == 0 || beta_addr == 0 || dt_addr == 0 || a_addr == 0 || norm_addr == 0 {
        return;
    }
    if num_v_heads * 65536 > s_bytes {
        return;
    }

    let s_addr = s_layer as usize;
    let dst_addr = dst as usize;
    let qk_dim = num_k_heads * 128;
    let d_inner = num_v_heads * 128;
    let scale = (128.0f64).sqrt().recip() as f32;

    #[cfg(target_arch = "x86_64")]
    let use_avx2 = std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma");

    let nt = num_v_heads.min(crate::vec_ops::active_thread_count()).max(1);
    crate::vec_ops::run_parallel_pool(nt, |tid, nthreads| {
        let h0 = (num_v_heads * tid) / nthreads;
        let h1 = (num_v_heads * (tid + 1)) / nthreads;
        let s_p = s_addr as *mut f32;
        let snap_p = snap_addr as *mut f32;
        let dst_p = dst_addr as *mut f32;
        let qkv_p = qkv_addr as *const f32;
        let z_p = z_addr as *const f32;
        let alpha_p = alpha_addr as *const f32;
        let beta_p = beta_addr as *const f32;
        let dt_p = dt_addr as *const f32;
        let a_p = a_addr as *const f32;
        let norm_p = norm_addr as *const f32;

        for iv in h0..h1 {
            let ik = iv % num_k_heads;
            let s_head = unsafe { s_p.add(iv * 16384) };
            if mode_flags == 1 && snap_addr != 0 {
                unsafe { std::ptr::copy_nonoverlapping(s_head, snap_p.add(iv * 16384), 16384); }
            } else if mode_flags == 2 {
                unsafe { std::ptr::copy_nonoverlapping(snap_p.add(iv * 16384), s_head, 16384); }
                if bs == 0 {
                    continue;
                }
            }
            let dt_b = unsafe { *dt_p.add(iv) as f64 };
            let a_v = unsafe { *a_p.add(iv) as f64 };
            for t in 0..bs {
                let ab_idx = t * num_v_heads + iv;
                let g_in = unsafe { (*alpha_p.add(ab_idx) as f64) + dt_b };
                let sp = if g_in > 20.0 { g_in } else { (1.0 + g_in.exp()).ln() };
                let expg = (sp * a_v).exp() as f32;
                let beta = unsafe { *beta_p.add(ab_idx) };
                let qkv_row = unsafe { qkv_p.add(t * conv_dim) };
                let k_ptr = unsafe { qkv_row.add(qk_dim + ik * 128) };
                let v_ptr = unsafe { qkv_row.add(2 * qk_dim + iv * 128) };
                if mode_flags == 2 {
                    #[cfg(target_arch = "x86_64")]
                    if use_avx2 {
                        unsafe { deltanet_head_replay_128_avx2(s_head, k_ptr, v_ptr, expg, beta); }
                        continue;
                    }
                    #[cfg(target_arch = "aarch64")]
                    {
                        unsafe { neon::deltanet_head_replay_128_neon(s_head, k_ptr, v_ptr, expg, beta); }
                        continue;
                    }
                    #[cfg(not(target_arch = "aarch64"))]
                    {
                        unsafe { deltanet_head_replay_128_scalar(s_head, k_ptr, v_ptr, expg, beta); }
                        continue;
                    }
                }
                let q_ptr = unsafe { qkv_row.add(ik * 128) };
                let z_ptr = unsafe { z_p.add(t * d_inner + iv * 128) };
                let out_ptr = unsafe { dst_p.add(t * d_inner + iv * 128) };
                #[cfg(target_arch = "x86_64")]
                if use_avx2 {
                    unsafe {
                        deltanet_head_step_128_avx2(
                            s_head, q_ptr, k_ptr, v_ptr, z_ptr, norm_p, out_ptr, expg, beta, scale, eps,
                        );
                    }
                    continue;
                }
                #[cfg(target_arch = "aarch64")]
                {
                    unsafe {
                        neon::deltanet_head_step_128_neon(
                            s_head, q_ptr, k_ptr, v_ptr, z_ptr, norm_p, out_ptr, expg, beta, scale, eps,
                        );
                    }
                    continue;
                }
                #[cfg(not(target_arch = "aarch64"))]
                unsafe {
                    deltanet_head_step_128_scalar(
                        s_head, q_ptr, k_ptr, v_ptr, z_ptr, norm_p, out_ptr, expg, beta, scale, eps,
                    );
                }
            }
        }
    });
}

/// Fused multi-threaded AVX2+FMA+F16C causal GQA attention + sigmoid output gate across all
/// `(t, h)` pairs (`bs * n_head`), streaming `f16` K & V directly into AVX2 registers!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn gqa_head_avx2(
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
    use std::arch::x86_64::*;
    let mut max_s = -1e30f64;
    for s in 0..seq_len {
        let kp = kv_k.add(s * kv_stride + kv_off);
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();
        let mut c = 0usize;
        while c + 32 <= head_dim {
            let k0 = _mm256_cvtph_ps(_mm_loadu_si128(kp.add(c) as *const __m128i));
            let k1 = _mm256_cvtph_ps(_mm_loadu_si128(kp.add(c + 8) as *const __m128i));
            let k2 = _mm256_cvtph_ps(_mm_loadu_si128(kp.add(c + 16) as *const __m128i));
            let k3 = _mm256_cvtph_ps(_mm_loadu_si128(kp.add(c + 24) as *const __m128i));
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(q_h.add(c)), k0, a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(q_h.add(c + 8)), k1, a1);
            a2 = _mm256_fmadd_ps(_mm256_loadu_ps(q_h.add(c + 16)), k2, a2);
            a3 = _mm256_fmadd_ps(_mm256_loadu_ps(q_h.add(c + 24)), k3, a3);
            c += 32;
        }
        let mut dot = hsum256_ps(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
        while c + 8 <= head_dim {
            let k0 = _mm256_cvtph_ps(_mm_loadu_si128(kp.add(c) as *const __m128i));
            dot += hsum256_ps(_mm256_mul_ps(_mm256_loadu_ps(q_h.add(c)), k0));
            c += 8;
        }
        while c < head_dim {
            dot += *q_h.add(c) * f16_to_f32_f16c(*kp.add(c));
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

    // Zero output and accumulate weighted V directly from f16 via F16C
    std::ptr::write_bytes(out_h, 0, head_dim);
    for s in 0..seq_len {
        let w = scores[s];
        let vw = _mm256_set1_ps(w);
        let vp = kv_v.add(s * kv_stride + kv_off);
        let mut c = 0usize;
        while c + 32 <= head_dim {
            let v0 = _mm256_cvtph_ps(_mm_loadu_si128(vp.add(c) as *const __m128i));
            let v1 = _mm256_cvtph_ps(_mm_loadu_si128(vp.add(c + 8) as *const __m128i));
            let v2 = _mm256_cvtph_ps(_mm_loadu_si128(vp.add(c + 16) as *const __m128i));
            let v3 = _mm256_cvtph_ps(_mm_loadu_si128(vp.add(c + 24) as *const __m128i));
            _mm256_storeu_ps(out_h.add(c), _mm256_fmadd_ps(vw, v0, _mm256_loadu_ps(out_h.add(c))));
            _mm256_storeu_ps(out_h.add(c + 8), _mm256_fmadd_ps(vw, v1, _mm256_loadu_ps(out_h.add(c + 8))));
            _mm256_storeu_ps(out_h.add(c + 16), _mm256_fmadd_ps(vw, v2, _mm256_loadu_ps(out_h.add(c + 16))));
            _mm256_storeu_ps(out_h.add(c + 24), _mm256_fmadd_ps(vw, v3, _mm256_loadu_ps(out_h.add(c + 24))));
            c += 32;
        }
        while c + 8 <= head_dim {
            let v0 = _mm256_cvtph_ps(_mm_loadu_si128(vp.add(c) as *const __m128i));
            _mm256_storeu_ps(out_h.add(c), _mm256_fmadd_ps(vw, v0, _mm256_loadu_ps(out_h.add(c))));
            c += 8;
        }
        while c < head_dim {
            *out_h.add(c) += w * f16_to_f32_f16c(*vp.add(c));
            c += 1;
        }
    }

    // Sigmoid output gate: `out_h *= sigmoid(gate_h)`
    let one = _mm256_set1_ps(1.0);
    let mut c = 0usize;
    while c + 8 <= head_dim {
        let g = _mm256_loadu_ps(gate_h.add(c));
        let neg_g = _mm256_sub_ps(_mm256_setzero_ps(), g);
        let sig = _mm256_div_ps(one, _mm256_add_ps(one, exp_f32_avx2(neg_g)));
        _mm256_storeu_ps(out_h.add(c), _mm256_mul_ps(_mm256_loadu_ps(out_h.add(c)), sig));
        c += 8;
    }
    while c < head_dim {
        let sig = 1.0f32 / (1.0f32 + (-*gate_h.add(c)).exp());
        *out_h.add(c) *= sig;
        c += 1;
    }
}

#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
unsafe fn gqa_head_scalar(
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
        let mut dot = 0.0f32;
        for c in 0..head_dim {
            dot += *q_h.add(c) * f16_to_f32(u16::from_le(*kp.add(c)));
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
        let vp = kv_v.add(s * kv_stride + kv_off);
        for c in 0..head_dim {
            *out_h.add(c) += w * f16_to_f32(u16::from_le(*vp.add(c)));
        }
    }
    for c in 0..head_dim {
        *out_h.add(c) *= 1.0f32 / (1.0f32 + (-*gate_h.add(c)).exp());
    }
}

unsafe fn exec_gqa_batch(kv_k: *const u16, desc: *const u64, dst: *mut f32, kv_bytes: usize) {
    if kv_k.is_null() || desc.is_null() || dst.is_null() {
        return;
    }
    let kv_v_addr = *desc.add(0) as usize;
    let qkv_addr = *desc.add(1) as usize;
    let bs = (*desc.add(2)) as usize;
    let start_pos = (*desc.add(3)) as usize;
    let n_head = (*desc.add(4)) as usize;
    let n_head_kv = (*desc.add(5)) as usize;
    let head_dim = (*desc.add(6)) as usize;
    let max_ctx = (*desc.add(7)) as usize;

    if bs == 0 || bs > 32 || n_head == 0 || n_head > 64 || n_head_kv == 0 || n_head_kv > 64 || head_dim == 0 || head_dim > 512 || max_ctx == 0 {
        return;
    }
    if kv_v_addr == 0 || qkv_addr == 0 {
        return;
    }
    let need_kv_bytes = max_ctx.saturating_mul(n_head_kv).saturating_mul(head_dim).saturating_mul(2);
    if need_kv_bytes > kv_bytes {
        return;
    }

    let kv_k_addr = kv_k as usize;
    let dst_addr = dst as usize;
    let kv_mul = (n_head / n_head_kv).max(1);
    let kv_stride = n_head_kv * head_dim;
    let scale = (head_dim as f64).sqrt().recip() as f32;
    let total_tasks = bs * n_head;

    #[cfg(target_arch = "x86_64")]
    let use_avx2 = std::is_x86_feature_detected!("avx2")
        && std::is_x86_feature_detected!("fma")
        && std::is_x86_feature_detected!("f16c");

    let nt = total_tasks.min(crate::vec_ops::active_thread_count()).max(1);
    crate::vec_ops::run_parallel_pool(nt, |tid, nthreads| {
        thread_local! {
            static TLS_SCORES: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        let t0 = (total_tasks * tid) / nthreads;
        let t1 = (total_tasks * (tid + 1)) / nthreads;
        let k_p = kv_k_addr as *const u16;
        let v_p = kv_v_addr as *const u16;
        let qkv_p = qkv_addr as *const f32;
        let dst_p = dst_addr as *mut f32;

        TLS_SCORES.with(|cell| {
            let mut scores = cell.borrow_mut();
            let max_seq = (start_pos + bs).min(max_ctx);
            if scores.len() < max_seq {
                scores.resize(max_seq, 0.0f32);
            }
            for task in t0..t1 {
                let t = task / n_head;
                let h = task % n_head;
                let pos_t = (start_pos + t).min(max_ctx - 1);
                let seq_len = pos_t + 1;
                let hkv = h / kv_mul;
                let kv_off = hkv * head_dim;
                let q_h = unsafe { qkv_p.add((t * n_head + h) * 2 * head_dim) };
                let gate_h = unsafe { q_h.add(head_dim) };
                let out_h = unsafe { dst_p.add((t * n_head + h) * head_dim) };
                #[cfg(target_arch = "x86_64")]
                if use_avx2 {
                    unsafe {
                        gqa_head_avx2(
                            q_h, gate_h, k_p, v_p, out_h, seq_len, kv_stride, kv_off, head_dim, scale, &mut scores,
                        );
                    }
                    continue;
                }
                #[cfg(target_arch = "aarch64")]
                {
                    unsafe {
                        neon::gqa_head_neon(
                            q_h, gate_h, k_p, v_p, out_h, seq_len, kv_stride, kv_off, head_dim, scale, &mut scores,
                        );
                    }
                    continue;
                }
                #[cfg(not(target_arch = "aarch64"))]
                unsafe {
                    gqa_head_scalar(
                        q_h, gate_h, k_p, v_p, out_h, seq_len, kv_stride, kv_off, head_dim, scale, &mut scores,
                    );
                }
            }
        });
    });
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

    #[test]
    fn test_batched_qmatmul_m1_to_m17_and_silu_avx2_parity() {
        let mut rng = 0xCAFE_BABE_1234_5678u64;
        let k = 512usize;
        let n = 19usize; // odd N exercises both x2 pairs and tail
        for &ty in &[
            GGML_TYPE_IQ4_XS,
            GGML_TYPE_Q5_K,
            GGML_TYPE_Q4_K,
            GGML_TYPE_Q6_K,
            GGML_TYPE_IQ4_NL,
            GGML_TYPE_Q8_0,
            GGML_TYPE_Q3_K,
            GGML_TYPE_IQ3_S,
        ] {
            let (be, bb) = ggml_block_info(ty).unwrap();
            let rb = ggml_row_bytes(ty, k).unwrap();
            let mut w = vec![0u8; n * rb];
            for j in 0..n {
                for b in 0..(k / be) {
                    let off = j * rb + b * bb;
                    for z in 0..bb {
                        w[off + z] = (prng(&mut rng) & 0xFF) as u8;
                    }
                    let d_h = f32_to_f16(0.05).to_le_bytes();
                    let dm_h = f32_to_f16(0.02).to_le_bytes();
                    match ty {
                        GGML_TYPE_Q8_0 | GGML_TYPE_IQ4_NL | GGML_TYPE_IQ4_XS | GGML_TYPE_IQ3_S => {
                            w[off..off + 2].copy_from_slice(&d_h);
                        }
                        GGML_TYPE_Q3_K => w[off + 108..off + 110].copy_from_slice(&d_h),
                        GGML_TYPE_Q4_K | GGML_TYPE_Q5_K => {
                            w[off..off + 2].copy_from_slice(&d_h);
                            w[off + 2..off + 4].copy_from_slice(&dm_h);
                        }
                        GGML_TYPE_Q6_K => w[off + 208..off + 210].copy_from_slice(&d_h),
                        _ => {}
                    }
                }
            }
            for &m in &[1usize, 3, 4, 7, 8, 17, 32] {
                let mut a = vec![0.0f32; m * k];
                for v in &mut a {
                    *v = rand_f32(&mut rng);
                }
                let mut c_batch = vec![0.0f32; m * n];
                let mut c_ref = vec![0.0f32; m * n];
                let packed_b = ((m as u64) & 0xFFFFF) | (((n as u64) & 0xFFFFF) << 20) | (((k as u64) & 0xFFFFF) << 40);
                let packed_1 = 1u64 | (((n as u64) & 0xFFFFF) << 20) | (((k as u64) & 0xFFFFF) << 40);
                let op = VEC_QMATMUL_TAG | ty | (((n * rb) as u64) << 16);
                unsafe {
                    assert!(exec_ext_vec_op(a.as_ptr() as u64, w.as_ptr() as u64, c_batch.as_mut_ptr() as u64, packed_b, op));
                    if m >= 12 {
                        // M >= 12 uses exact F32 6x16 tiled AVX2+FMA dequant-once matmul (verify exact vs scalar!)
                        for r in 0..m {
                            for j in 0..n {
                                c_ref[r * n + j] = dot_quant_row_scalar(ty, w.as_ptr().add(j * rb), a.as_ptr().add(r * k), k);
                            }
                        }
                    } else {
                        for r in 0..m {
                            assert!(exec_ext_vec_op(
                                a.as_ptr().add(r * k) as u64,
                                w.as_ptr() as u64,
                                c_ref.as_mut_ptr().add(r * n) as u64,
                                packed_1,
                                op
                            ));
                        }
                    }
                }
                for i in 0..(m * n) {
                    assert!(
                        (c_batch[i] - c_ref[i]).abs() < 5e-4 * (c_ref[i].abs().max(1.0)),
                        "batched M={} parity mismatch ty={} idx={}: {} vs {}",
                        m, ty, i, c_batch[i], c_ref[i]
                    );
                }
            }
        }
        // Verify AVX2 SiLU & Sigmoid across large MT buffer (n = 40963)
        let n_act = 40_963usize;
        let x: Vec<f32> = (0..n_act).map(|i| -10.0 + 20.0 * (i as f32) / (n_act as f32)).collect();
        let mut y_silu = vec![0.0f32; n_act];
        let mut y_sig = vec![0.0f32; n_act];
        unsafe {
            assert!(exec_ext_vec_op(x.as_ptr() as u64, 0, y_silu.as_mut_ptr() as u64, n_act as u64, VEC_F32_SILU));
            assert!(exec_ext_vec_op(x.as_ptr() as u64, 0, y_sig.as_mut_ptr() as u64, n_act as u64, VEC_F32_SIGMOID));
        }
        for i in 0..n_act {
            let ref_sig = 1.0f32 / (1.0f32 + (-x[i]).exp());
            let ref_silu = x[i] * ref_sig;
            assert!((y_sig[i] - ref_sig).abs() < 2e-6, "sigmoid mismatch i={}: {} vs {}", i, y_sig[i], ref_sig);
            assert!((y_silu[i] - ref_silu).abs() < 1e-5, "silu mismatch i={}: {} vs {}", i, y_silu[i], ref_silu);
        }
    }

    #[test]
    fn test_deltanet_and_gqa_batch_avx2_vs_scalar_parity() {
        let mut rng = 0xfeed_face_cafe_beefu64;
        // 1. Test VEC_DELTANET_BATCH (op 26) with bs=4, num_k_heads=2, num_v_heads=4 (GQA-style modulo head map)
        let bs = 4usize;
        let nk = 2usize;
        let nv = 4usize;
        let conv_dim = (2 * nk + nv) * 128;
        let d_inner = nv * 128;
        let qkv: Vec<f32> = (0..bs * conv_dim).map(|_| rand_f32(&mut rng) * 0.25).collect();
        let z_silu: Vec<f32> = (0..bs * d_inner).map(|_| rand_f32(&mut rng) * 0.5).collect();
        let alpha: Vec<f32> = (0..bs * nv).map(|_| rand_f32(&mut rng)).collect();
        let beta: Vec<f32> = (0..bs * nv).map(|_| 0.1 + 0.4 * (rand_f32(&mut rng) + 1.0)).collect();
        let dt_bias: Vec<f32> = (0..nv).map(|_| rand_f32(&mut rng)).collect();
        let ssm_a: Vec<f32> = (0..nv).map(|_| -0.2 - 0.5 * (rand_f32(&mut rng) + 1.0)).collect();
        let ssm_norm: Vec<f32> = (0..128).map(|_| 0.5 + 0.5 * rand_f32(&mut rng)).collect();
        let eps = 1e-6f64;

        let mut s_avx = vec![0.0f32; nv * 16384];
        let mut s_ref = vec![0.0f32; nv * 16384];
        let mut out_avx = vec![0.0f32; bs * d_inner];
        let mut out_ref = vec![0.0f32; bs * d_inner];
        let desc: [u64; 16] = [
            qkv.as_ptr() as u64,
            z_silu.as_ptr() as u64,
            alpha.as_ptr() as u64,
            beta.as_ptr() as u64,
            dt_bias.as_ptr() as u64,
            ssm_a.as_ptr() as u64,
            ssm_norm.as_ptr() as u64,
            eps.to_bits(),
            bs as u64,
            conv_dim as u64,
            nk as u64,
            nv as u64,
            0, 0, 0, 0,
        ];
        unsafe {
            assert!(exec_ext_vec_op(
                s_avx.as_mut_ptr() as u64,
                desc.as_ptr() as u64,
                out_avx.as_mut_ptr() as u64,
                (nv * 65536) as u64,
                VEC_DELTANET_BATCH,
            ));
            let qk_dim = nk * 128;
            let scale = (128.0f64).sqrt().recip() as f32;
            for iv in 0..nv {
                let ik = iv % nk;
                for t in 0..bs {
                    let g_in = (alpha[t * nv + iv] as f64) + (dt_bias[iv] as f64);
                    let sp = if g_in > 20.0 { g_in } else { (1.0 + g_in.exp()).ln() };
                    let expg = (sp * (ssm_a[iv] as f64)).exp() as f32;
                    deltanet_head_step_128_scalar(
                        s_ref.as_mut_ptr().add(iv * 16384),
                        qkv.as_ptr().add(t * conv_dim + ik * 128),
                        qkv.as_ptr().add(t * conv_dim + qk_dim + ik * 128),
                        qkv.as_ptr().add(t * conv_dim + 2 * qk_dim + iv * 128),
                        z_silu.as_ptr().add(t * d_inner + iv * 128),
                        ssm_norm.as_ptr(),
                        out_ref.as_mut_ptr().add(t * d_inner + iv * 128),
                        expg,
                        beta[t * nv + iv],
                        scale,
                        eps,
                    );
                }
            }
        }
        for i in 0..out_avx.len() {
            assert!(
                (out_avx[i] - out_ref[i]).abs() < 1e-5,
                "deltanet out mismatch i={}: {} vs {}", i, out_avx[i], out_ref[i]
            );
        }
        for i in 0..s_avx.len() {
            assert!(
                (s_avx[i] - s_ref[i]).abs() < 1e-5,
                "deltanet state mismatch i={}: {} vs {}", i, s_avx[i], s_ref[i]
            );
        }

        // 1b. Test VEC_DELTANET_BATCH snapshot (mode=1) + partial rollback replay (mode=2, keep=2)
        // Must match running bs=2 directly bit-for-bit!
        let mut s_direct = vec![0.25f32; nv * 16384];
        let mut s_spec = s_direct.clone();
        let mut s_snap = vec![0.0f32; nv * 16384];
        let mut out_tmp = vec![0.0f32; bs * d_inner];
        let mut desc_direct = desc;
        desc_direct[8] = 2; // bs = 2 directly
        let mut desc_spec = desc;
        desc_spec[12] = s_snap.as_mut_ptr() as u64;
        desc_spec[13] = 1; // snapshot s -> s_snap then run bs=4
        let mut desc_replay = desc;
        desc_replay[8] = 2; // replay keep = 2
        desc_replay[12] = s_snap.as_mut_ptr() as u64;
        desc_replay[13] = 2; // restore s_snap -> s then replay keep=2
        unsafe {
            assert!(exec_ext_vec_op(s_direct.as_mut_ptr() as u64, desc_direct.as_ptr() as u64, out_tmp.as_mut_ptr() as u64, (nv * 65536) as u64, VEC_DELTANET_BATCH));
            assert!(exec_ext_vec_op(s_spec.as_mut_ptr() as u64, desc_spec.as_ptr() as u64, out_tmp.as_mut_ptr() as u64, (nv * 65536) as u64, VEC_DELTANET_BATCH));
            assert!(exec_ext_vec_op(s_spec.as_mut_ptr() as u64, desc_replay.as_ptr() as u64, out_tmp.as_mut_ptr() as u64, (nv * 65536) as u64, VEC_DELTANET_BATCH));
        }
        for i in 0..s_direct.len() {
            assert_eq!(
                s_spec[i].to_bits(),
                s_direct[i].to_bits(),
                "deltanet snapshot+replay bit mismatch i={}: {} vs {}", i, s_spec[i], s_direct[i]
            );
        }

        // 2. Test VEC_GQA_BATCH (op 27) with bs=4, start_pos=5, n_head=8, n_head_kv=2, head_dim=256, max_ctx=16
        let max_ctx = 16usize;
        let start_pos = 5usize;
        let nh = 8usize;
        let nh_kv = 2usize;
        let hd = 256usize;
        let kv_k: Vec<u16> = (0..max_ctx * nh_kv * hd).map(|_| f32_to_f16(rand_f32(&mut rng) * 0.5).to_le()).collect();
        let kv_v: Vec<u16> = (0..max_ctx * nh_kv * hd).map(|_| f32_to_f16(rand_f32(&mut rng) * 0.5).to_le()).collect();
        let q_gate: Vec<f32> = (0..bs * nh * 2 * hd).map(|_| rand_f32(&mut rng)).collect();
        let mut gqa_avx = vec![0.0f32; bs * nh * hd];
        let mut gqa_ref = vec![0.0f32; bs * nh * hd];
        let gdesc: [u64; 16] = [
            kv_v.as_ptr() as u64,
            q_gate.as_ptr() as u64,
            bs as u64,
            start_pos as u64,
            nh as u64,
            nh_kv as u64,
            hd as u64,
            max_ctx as u64,
            0, 0, 0, 0, 0, 0, 0, 0,
        ];
        unsafe {
            assert!(exec_ext_vec_op(
                kv_k.as_ptr() as u64,
                gdesc.as_ptr() as u64,
                gqa_avx.as_mut_ptr() as u64,
                (max_ctx * nh_kv * hd * 2) as u64,
                VEC_GQA_BATCH,
            ));
            let kv_mul = nh / nh_kv;
            let kv_stride = nh_kv * hd;
            let scale = (hd as f64).sqrt().recip() as f32;
            let mut scores = vec![0.0f32; max_ctx];
            for t in 0..bs {
                for h in 0..nh {
                    let hkv = h / kv_mul;
                    let qh = q_gate.as_ptr().add((t * nh + h) * 2 * hd);
                    gqa_head_scalar(
                        qh,
                        qh.add(hd),
                        kv_k.as_ptr(),
                        kv_v.as_ptr(),
                        gqa_ref.as_mut_ptr().add((t * nh + h) * hd),
                        start_pos + t + 1,
                        kv_stride,
                        hkv * hd,
                        hd,
                        scale,
                        &mut scores,
                    );
                }
            }
        }
        for i in 0..gqa_avx.len() {
            assert!(
                (gqa_avx[i] - gqa_ref[i]).abs() < 1e-5,
                "gqa mismatch i={}: {} vs {}", i, gqa_avx[i], gqa_ref[i]
            );
        }
    }
}
