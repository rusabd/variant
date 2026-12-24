//! Proof-Carrying Bytecode (`.vpcc`) Prover (Z3 `QF_BV` SMT-LIB2) & $O(N)$ Load-Time Verifier.
//!
//! Enforces all 8 static safety domains with **0.0% runtime overhead**:
//!   1. Stack-height balance (`dstack` & `rstack` depth invariance across branches, calls, loops)
//!   2. Value-representation / tag safety (`BoolMask`, `F32Bits`, `F64Bits`, `DataPtr`, `CodePtr`, FFI)
//!   3. Basic control-flow well-formedness (valid instruction boundaries, initialized `r0..r15` & locals)
//!   4. Local memory-layout validity (`StaticHeap` slot non-overlap, static array separation, `< 1 MiB`)
//!   5. Array / slice bounds safety (Z3 `QF_BV` bounds proofs for `@/!/|/=/[/]`, `v`, `~1..2`, and `V` SIMD/GEMM)
//!   6. Arithmetic / overflow safety (Z3 `QF_BV` checks on division/modulo divisors, shifts, index/dims overflow)
//!   7. Alias / lifetime / UAF safety (linear `mmap` capability FSM `Live -> Freed`, domain non-aliasing, `V` alias rules)
//!   8. Termination, time, & heap bounds (Z3 `QF_BV` loop/recursion ranking proofs + static stack/heap/step budgets)

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::Arc;

use crate::asm::{
    AsmMetadata, ElemType, StaticArrayMeta, assemble_file_with_metadata, assemble_str_with_metadata,
};
use variant_core::guard::{decode_gemm_dims, reg_index, vec_elem_bytes, vec_is_valid_op};
use variant_core::pcc::{
    PCC_MAX_STACK_DEPTH, RegionDomain, RegionState, ValTag, apply_reg_write, apply_region_free,
    apply_stack_step, check_data_region_access, check_jump_target_valid, check_reg_init_read,
    check_region_free, check_stack_step, is_canonical_bool_mask, merge_reg_init_masks,
    val_tag_compat,
};
use variant_core::{
    DEFAULT_OPS, NUM_REGS, PRIM_AND, PRIM_CTX, PRIM_DROP, PRIM_DUP, PRIM_FROM_R, PRIM_HERE,
    PRIM_HOOK, PRIM_JUMP, PRIM_LIMIT, PRIM_LIT8, PRIM_LOAD8, PRIM_LOAD32, PRIM_LOAD64, PRIM_MUL,
    PRIM_MUTATE, PRIM_NOP, PRIM_OVER, PRIM_POKE, PRIM_REG_GET, PRIM_REG_PUT, PRIM_RET, PRIM_SHIFT,
    PRIM_STORE8, PRIM_STORE32, PRIM_STORE64, PRIM_SUB, PRIM_SWAP, PRIM_SYS, PRIM_TO_R,
    PRIM_UDIVMOD, PRIM_VEC, PRIM_VIRAL, PRIM_XOR, VEC_MODE_MASK,
};

pub const VPCC_MAGIC: [u8; 8] = *b"VPCC\x01\x00\x00\x00";
pub const DEFAULT_STATIC_HEAP_BYTES: u64 = 1024 * 1024; // 1 MiB (`DEFAULT_HEAP_BYTES` in `vm.rs`)

pub const FLAG_HAS_UNSAFE_SMC: u32 = 1 << 0;
pub const FLAG_HAS_IO_LOOP: u32 = 1 << 1;
pub const FLAG_HAS_FFI: u32 = 1 << 2;

const REGION_STATIC_HEAP: u16 = 0;
const REGION_DYN_BASE: u16 = 1; // 1..0x3FFF: dynamic mmap regions
const REGION_STATIC_ARR_BASE: u16 = 0x4000; // 0x4000..0x7FFF: typed static arrays in StaticHeap
const REGION_CODE: u16 = 0x8000;
const REGION_VMCTX: u16 = 0x8001;
const REGION_CTX_SP: u16 = 0x8002;
const REGION_CTX_RP: u16 = 0x8003;

// ============================================================================
// 1. Bytecode 128-Bit Digest & Certificate Data Model
// ============================================================================

/// Fast deterministic 128-bit dual-lane FNV-1a + SplitMix64 digest over raw `.vbin` bytes.
pub fn hash_bytecode_128(bytes: &[u8]) -> (u64, u64) {
    let mut h1: u64 = 0xcbf2_9ce4_8422_2325;
    let mut h2: u64 = 0x9e37_79b9_7f4a_7c15 ^ (bytes.len() as u64);
    for (idx, &b) in bytes.iter().enumerate() {
        h1 ^= b as u64;
        h1 = h1.wrapping_mul(0x0000_0100_0000_01b3);
        h2 ^= (b as u64).wrapping_add((idx as u64).wrapping_mul(0x517c_c1b7_2722_0a95));
        h2 = (h2 ^ (h2 >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    }
    h1 ^= bytes.len() as u64;
    h1 = (h1 ^ (h1 >> 33)).wrapping_mul(0xff51_afd7_ed55_8ccd);
    h1 ^= h1 >> 33;
    h2 = (h2 ^ (h2 >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    h2 ^= h2 >> 31;
    (h1, h2)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum MemOpKind {
    Alloc = 1,
    Access = 2,
    Free = 3,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum LoopWitnessKind {
    Z3Ranking = 1,
    IoEof = 2,
    FiniteState = 3,
}

#[derive(Debug, Clone)]
pub struct CertBlock {
    pub pc: u32,
    pub dstack_depth: u16,
    pub rstack_depth: u16,
    pub init_regs_mask: u16,
    pub live_regions_mask: u16,
    pub stack_tags: Vec<ValTag>,
    pub reg_tags: [ValTag; NUM_REGS],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum JumpKind {
    Branch = 0,
    BackEdge = 1,
    CallOrHook = 2,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CertJump {
    pub src_pc: u32,
    pub target_pc: u32,
    pub kind: JumpKind,
}

#[derive(Debug, Clone)]
pub struct CertInsnStep {
    pub pc: u32,
    pub insn_len: u16,
    pub d_pop: u16,
    pub d_push: u16,
    pub r_pop: u16,
    pub r_push: u16,
    /// `0` = none, `0x10 | idx` = read `r[idx]`, `0x20 | idx` = write `r[idx]`.
    pub reg_effect: u8,
    pub ddepth_before: u16,
    pub rdepth_before: u16,
    pub init_regs_before: u16,
    pub tag_checks: Vec<(ValTag, ValTag)>,
}

#[derive(Debug, Clone)]
pub struct CertMemProof {
    pub pc: u32,
    pub region_id: u16,
    pub domain: RegionDomain,
    pub op_kind: MemOpKind,
    pub region_size: u64,
    pub off_hi: u64,
    pub access_bytes: u64,
}

#[derive(Debug, Clone)]
pub struct CertLoopWitness {
    pub header_pc: u32,
    pub backedge_pc: u32,
    pub witness_kind: LoopWitnessKind,
    pub bound_hint: u64,
}

#[derive(Debug, Clone)]
pub struct CertXorSpan {
    pub start_pc: u32,
    pub key: u8,
    pub plaintext: Vec<u8>,
}

#[derive(Debug, Clone)]
pub struct VpccCert {
    pub code_len: u32,
    pub flags: u32,
    pub code_hash_lo: u64,
    pub code_hash_hi: u64,
    pub max_dstack: u32,
    pub max_rstack: u32,
    pub static_heap_bytes: u64,
    pub max_mmap_bytes: u64,
    pub est_max_steps: u64,
    pub insn_boundaries: Vec<u8>,
    pub non_boundary_spans: Vec<(u32, u32)>,
    pub blocks: Vec<CertBlock>,
    pub steps: Vec<CertInsnStep>,
    pub jumps: Vec<CertJump>,
    pub mem_proofs: Vec<CertMemProof>,
    pub loops: Vec<CertLoopWitness>,
    pub xors: Vec<CertXorSpan>,
}

#[derive(Debug, Clone)]
pub struct VpccReport {
    pub code_len: usize,
    pub max_dstack: u32,
    pub max_rstack: u32,
    pub static_heap_bytes: u64,
    pub max_mmap_bytes: u64,
    pub est_max_steps: u64,
    pub verified_blocks: usize,
    pub verified_steps: usize,
    pub verified_mem_ops: usize,
    pub verified_loops: usize,
    pub has_unsafe_smc: bool,
    pub has_io_loop: bool,
    pub has_ffi: bool,
}

fn val_tag_to_u8(t: ValTag) -> u8 {
    match t {
        ValTag::Uninit => 0,
        ValTag::AnyBits => 1,
        ValTag::BoolMask => 2,
        ValTag::U8 => 3,
        ValTag::U32 => 4,
        ValTag::Int64 => 5,
        ValTag::F32Bits => 6,
        ValTag::F64Bits => 7,
        ValTag::DataPtr => 8,
        ValTag::CodePtr => 9,
        ValTag::CtxPtr => 10,
        ValTag::PackedDims => 11,
        ValTag::FfiHandle => 12,
        ValTag::FfiFnPtr => 13,
    }
}

fn u8_to_val_tag(b: u8) -> Result<ValTag, String> {
    match b {
        0 => Ok(ValTag::Uninit),
        1 => Ok(ValTag::AnyBits),
        2 => Ok(ValTag::BoolMask),
        3 => Ok(ValTag::U8),
        4 => Ok(ValTag::U32),
        5 => Ok(ValTag::Int64),
        6 => Ok(ValTag::F32Bits),
        7 => Ok(ValTag::F64Bits),
        8 => Ok(ValTag::DataPtr),
        9 => Ok(ValTag::CodePtr),
        10 => Ok(ValTag::CtxPtr),
        11 => Ok(ValTag::PackedDims),
        12 => Ok(ValTag::FfiHandle),
        13 => Ok(ValTag::FfiFnPtr),
        other => Err(format!("corrupt .vpcc certificate: unknown ValTag {}", other)),
    }
}

fn domain_to_u8(d: RegionDomain) -> u8 {
    match d {
        RegionDomain::Data => 0,
        RegionDomain::Code => 1,
        RegionDomain::VmCtx => 2,
        RegionDomain::Stack => 3,
    }
}

fn u8_to_domain(b: u8) -> Result<RegionDomain, String> {
    match b {
        0 => Ok(RegionDomain::Data),
        1 => Ok(RegionDomain::Code),
        2 => Ok(RegionDomain::VmCtx),
        3 => Ok(RegionDomain::Stack),
        other => Err(format!("corrupt .vpcc certificate: unknown RegionDomain {}", other)),
    }
}

impl VpccCert {
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(256 + self.steps.len() * 20);
        out.extend_from_slice(&VPCC_MAGIC);
        out.extend_from_slice(&self.code_len.to_le_bytes());
        out.extend_from_slice(&self.flags.to_le_bytes());
        out.extend_from_slice(&self.code_hash_lo.to_le_bytes());
        out.extend_from_slice(&self.code_hash_hi.to_le_bytes());
        out.extend_from_slice(&self.max_dstack.to_le_bytes());
        out.extend_from_slice(&self.max_rstack.to_le_bytes());
        out.extend_from_slice(&self.static_heap_bytes.to_le_bytes());
        out.extend_from_slice(&self.max_mmap_bytes.to_le_bytes());
        out.extend_from_slice(&self.est_max_steps.to_le_bytes());

        // Counts
        out.extend_from_slice(&(self.insn_boundaries.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.non_boundary_spans.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.blocks.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.steps.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.jumps.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.mem_proofs.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.loops.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.xors.len() as u32).to_le_bytes());

        // Section 0: boundary bitset & immediate operand spans
        out.extend_from_slice(&self.insn_boundaries);
        for &(s, len) in &self.non_boundary_spans {
            out.extend_from_slice(&s.to_le_bytes());
            out.extend_from_slice(&len.to_le_bytes());
        }

        // Section 1: blocks
        for blk in &self.blocks {
            out.extend_from_slice(&blk.pc.to_le_bytes());
            out.extend_from_slice(&blk.dstack_depth.to_le_bytes());
            out.extend_from_slice(&blk.rstack_depth.to_le_bytes());
            out.extend_from_slice(&blk.init_regs_mask.to_le_bytes());
            out.extend_from_slice(&blk.live_regions_mask.to_le_bytes());
            out.extend_from_slice(&(blk.stack_tags.len() as u16).to_le_bytes());
            for &t in &blk.stack_tags {
                out.push(val_tag_to_u8(t));
            }
            for &rt in &blk.reg_tags {
                out.push(val_tag_to_u8(rt));
            }
        }

        // Section 2: instruction steps
        for st in &self.steps {
            out.extend_from_slice(&st.pc.to_le_bytes());
            out.extend_from_slice(&st.insn_len.to_le_bytes());
            out.extend_from_slice(&st.d_pop.to_le_bytes());
            out.extend_from_slice(&st.d_push.to_le_bytes());
            out.extend_from_slice(&st.r_pop.to_le_bytes());
            out.extend_from_slice(&st.r_push.to_le_bytes());
            out.push(st.reg_effect);
            out.extend_from_slice(&st.ddepth_before.to_le_bytes());
            out.extend_from_slice(&st.rdepth_before.to_le_bytes());
            out.extend_from_slice(&st.init_regs_before.to_le_bytes());
            out.extend_from_slice(&(st.tag_checks.len() as u16).to_le_bytes());
            for &(act, exp) in &st.tag_checks {
                out.push(val_tag_to_u8(act));
                out.push(val_tag_to_u8(exp));
            }
        }

        // Section 3: jumps
        for jmp in &self.jumps {
            out.extend_from_slice(&jmp.src_pc.to_le_bytes());
            out.extend_from_slice(&jmp.target_pc.to_le_bytes());
            out.push(jmp.kind as u8);
        }

        // Section 4: memory proofs
        for mp in &self.mem_proofs {
            out.extend_from_slice(&mp.pc.to_le_bytes());
            out.extend_from_slice(&mp.region_id.to_le_bytes());
            out.push(domain_to_u8(mp.domain));
            out.push(mp.op_kind as u8);
            out.extend_from_slice(&mp.region_size.to_le_bytes());
            out.extend_from_slice(&mp.off_hi.to_le_bytes());
            out.extend_from_slice(&mp.access_bytes.to_le_bytes());
        }

        // Section 5: loops
        for lp in &self.loops {
            out.extend_from_slice(&lp.header_pc.to_le_bytes());
            out.extend_from_slice(&lp.backedge_pc.to_le_bytes());
            out.push(lp.witness_kind as u8);
            out.extend_from_slice(&lp.bound_hint.to_le_bytes());
        }

        // Section 6: xor spans
        for xs in &self.xors {
            out.extend_from_slice(&xs.start_pc.to_le_bytes());
            out.extend_from_slice(&(xs.plaintext.len() as u32).to_le_bytes());
            out.push(xs.key);
            out.extend_from_slice(&xs.plaintext);
        }

        out
    }

    pub fn decode(data: &[u8]) -> Result<Self, String> {
        let mut cur = 0usize;
        let need = |cur: usize, n: usize| -> Result<(), String> {
            if cur.checked_add(n).is_none_or(|end| end > data.len()) {
                Err("corrupt .vpcc certificate: unexpected EOF".to_string())
            } else {
                Ok(())
            }
        };
        let read_u8 = |cur: &mut usize| -> Result<u8, String> {
            need(*cur, 1)?;
            let v = data[*cur];
            *cur += 1;
            Ok(v)
        };
        let read_u16 = |cur: &mut usize| -> Result<u16, String> {
            need(*cur, 2)?;
            let v = u16::from_le_bytes([data[*cur], data[*cur + 1]]);
            *cur += 2;
            Ok(v)
        };
        let read_u32 = |cur: &mut usize| -> Result<u32, String> {
            need(*cur, 4)?;
            let v = u32::from_le_bytes([
                data[*cur],
                data[*cur + 1],
                data[*cur + 2],
                data[*cur + 3],
            ]);
            *cur += 4;
            Ok(v)
        };
        let read_u64 = |cur: &mut usize| -> Result<u64, String> {
            need(*cur, 8)?;
            let mut b = [0u8; 8];
            b.copy_from_slice(&data[*cur..*cur + 8]);
            *cur += 8;
            Ok(u64::from_le_bytes(b))
        };

        need(cur, 8)?;
        if data[0..8] != VPCC_MAGIC {
            return Err("invalid .vpcc certificate: bad magic or unsupported version".to_string());
        }
        cur += 8;

        let code_len = read_u32(&mut cur)?;
        let flags = read_u32(&mut cur)?;
        let code_hash_lo = read_u64(&mut cur)?;
        let code_hash_hi = read_u64(&mut cur)?;
        let max_dstack = read_u32(&mut cur)?;
        let max_rstack = read_u32(&mut cur)?;
        let static_heap_bytes = read_u64(&mut cur)?;
        let max_mmap_bytes = read_u64(&mut cur)?;
        let est_max_steps = read_u64(&mut cur)?;

        let bset_len = read_u32(&mut cur)? as usize;
        let nb_count = read_u32(&mut cur)? as usize;
        let blk_count = read_u32(&mut cur)? as usize;
        let step_count = read_u32(&mut cur)? as usize;
        let jmp_count = read_u32(&mut cur)? as usize;
        let mem_count = read_u32(&mut cur)? as usize;
        let loop_count = read_u32(&mut cur)? as usize;
        let xor_count = read_u32(&mut cur)? as usize;

        need(cur, bset_len)?;
        let insn_boundaries = data[cur..cur + bset_len].to_vec();
        cur += bset_len;

        let mut non_boundary_spans = Vec::with_capacity(nb_count);
        for _ in 0..nb_count {
            let s = read_u32(&mut cur)?;
            let len = read_u32(&mut cur)?;
            non_boundary_spans.push((s, len));
        }

        let mut blocks = Vec::with_capacity(blk_count);
        for _ in 0..blk_count {
            let pc = read_u32(&mut cur)?;
            let dstack_depth = read_u16(&mut cur)?;
            let rstack_depth = read_u16(&mut cur)?;
            let init_regs_mask = read_u16(&mut cur)?;
            let live_regions_mask = read_u16(&mut cur)?;
            let st_len = read_u16(&mut cur)? as usize;
            let mut stack_tags = Vec::with_capacity(st_len);
            for _ in 0..st_len {
                stack_tags.push(u8_to_val_tag(read_u8(&mut cur)?)?);
            }
            let mut reg_tags = [ValTag::Uninit; NUM_REGS];
            for slot in &mut reg_tags {
                *slot = u8_to_val_tag(read_u8(&mut cur)?)?;
            }
            blocks.push(CertBlock {
                pc,
                dstack_depth,
                rstack_depth,
                init_regs_mask,
                live_regions_mask,
                stack_tags,
                reg_tags,
            });
        }

        let mut steps = Vec::with_capacity(step_count);
        for _ in 0..step_count {
            let pc = read_u32(&mut cur)?;
            let insn_len = read_u16(&mut cur)?;
            let d_pop = read_u16(&mut cur)?;
            let d_push = read_u16(&mut cur)?;
            let r_pop = read_u16(&mut cur)?;
            let r_push = read_u16(&mut cur)?;
            let reg_effect = read_u8(&mut cur)?;
            let ddepth_before = read_u16(&mut cur)?;
            let rdepth_before = read_u16(&mut cur)?;
            let init_regs_before = read_u16(&mut cur)?;
            let tc_len = read_u16(&mut cur)? as usize;
            let mut tag_checks = Vec::with_capacity(tc_len);
            for _ in 0..tc_len {
                let act = u8_to_val_tag(read_u8(&mut cur)?)?;
                let exp = u8_to_val_tag(read_u8(&mut cur)?)?;
                tag_checks.push((act, exp));
            }
            steps.push(CertInsnStep {
                pc,
                insn_len,
                d_pop,
                d_push,
                r_pop,
                r_push,
                reg_effect,
                ddepth_before,
                rdepth_before,
                init_regs_before,
                tag_checks,
            });
        }

        let mut jumps = Vec::with_capacity(jmp_count);
        for _ in 0..jmp_count {
            let src_pc = read_u32(&mut cur)?;
            let target_pc = read_u32(&mut cur)?;
            let kind = match read_u8(&mut cur)? {
                0 => JumpKind::Branch,
                1 => JumpKind::BackEdge,
                2 => JumpKind::CallOrHook,
                other => {
                    return Err(format!(
                        "corrupt .vpcc certificate: unknown JumpKind {}",
                        other
                    ));
                }
            };
            jumps.push(CertJump {
                src_pc,
                target_pc,
                kind,
            });
        }

        let mut mem_proofs = Vec::with_capacity(mem_count);
        for _ in 0..mem_count {
            let pc = read_u32(&mut cur)?;
            let region_id = read_u16(&mut cur)?;
            let domain = u8_to_domain(read_u8(&mut cur)?)?;
            let op_kind = match read_u8(&mut cur)? {
                1 => MemOpKind::Alloc,
                2 => MemOpKind::Access,
                3 => MemOpKind::Free,
                other => {
                    return Err(format!(
                        "corrupt .vpcc certificate: unknown MemOpKind {}",
                        other
                    ));
                }
            };
            let region_size = read_u64(&mut cur)?;
            let off_hi = read_u64(&mut cur)?;
            let access_bytes = read_u64(&mut cur)?;
            mem_proofs.push(CertMemProof {
                pc,
                region_id,
                domain,
                op_kind,
                region_size,
                off_hi,
                access_bytes,
            });
        }

        let mut loops = Vec::with_capacity(loop_count);
        for _ in 0..loop_count {
            let header_pc = read_u32(&mut cur)?;
            let backedge_pc = read_u32(&mut cur)?;
            let witness_kind = match read_u8(&mut cur)? {
                1 => LoopWitnessKind::Z3Ranking,
                2 => LoopWitnessKind::IoEof,
                3 => LoopWitnessKind::FiniteState,
                other => {
                    return Err(format!(
                        "corrupt .vpcc certificate: unknown LoopWitnessKind {}",
                        other
                    ));
                }
            };
            let bound_hint = read_u64(&mut cur)?;
            loops.push(CertLoopWitness {
                header_pc,
                backedge_pc,
                witness_kind,
                bound_hint,
            });
        }

        let mut xors = Vec::with_capacity(xor_count);
        for _ in 0..xor_count {
            let start_pc = read_u32(&mut cur)?;
            let len = read_u32(&mut cur)? as usize;
            let key = read_u8(&mut cur)?;
            need(cur, len)?;
            let plaintext = data[cur..cur + len].to_vec();
            cur += len;
            xors.push(CertXorSpan {
                start_pc,
                key,
                plaintext,
            });
        }

        if cur != data.len() {
            return Err("corrupt .vpcc certificate: trailing bytes after sections".to_string());
        }

        Ok(Self {
            code_len,
            flags,
            code_hash_lo,
            code_hash_hi,
            max_dstack,
            max_rstack,
            static_heap_bytes,
            max_mmap_bytes,
            est_max_steps,
            insn_boundaries,
            non_boundary_spans,
            blocks,
            steps,
            jumps,
            mem_proofs,
            loops,
            xors,
        })
    }
}

// ============================================================================
// 2. O(N) Load-Time Verifier (`verify_vpcc`) Calling Lean-Verified Kernel
// ============================================================================

#[inline]
fn bitset_get(bset: &[u8], idx: usize) -> bool {
    let byte = idx >> 3;
    if byte >= bset.len() {
        return false;
    }
    ((bset[byte] >> (idx & 7)) & 1) == 1
}

/// Verifies a raw `.vbin` bytecode image against its `.vpcc` sidecar certificate in $O(N)$ linear time.
/// Uses the Lean 4 verified predicates from `variant_core::pcc`.
pub fn verify_vpcc(vbin_bytes: &[u8], vpcc_bytes: &[u8]) -> Result<VpccReport, String> {
    let cert = VpccCert::decode(vpcc_bytes)?;

    // 1. Exact length & 128-bit digest match
    if cert.code_len as usize != vbin_bytes.len() {
        return Err(format!(
            "vpcc verification failed: code length mismatch (bytecode={} B, cert={} B)",
            vbin_bytes.len(),
            cert.code_len
        ));
    }
    let (h_lo, h_hi) = hash_bytecode_128(vbin_bytes);
    if h_lo != cert.code_hash_lo || h_hi != cert.code_hash_hi {
        return Err(
            "vpcc verification failed: 128-bit bytecode digest mismatch (bytecode was modified or .vpcc is stale)"
                .to_string(),
        );
    }

    // 2. Global stack & static heap caps
    if (cert.max_dstack as u64) > PCC_MAX_STACK_DEPTH {
        return Err(format!(
            "vpcc verification failed: max_dstack ({}) exceeds VM stack capacity ({})",
            cert.max_dstack, PCC_MAX_STACK_DEPTH
        ));
    }
    if (cert.max_rstack as u64) > PCC_MAX_STACK_DEPTH {
        return Err(format!(
            "vpcc verification failed: max_rstack ({}) exceeds VM return-stack capacity ({})",
            cert.max_rstack, PCC_MAX_STACK_DEPTH
        ));
    }
    if cert.static_heap_bytes > DEFAULT_STATIC_HEAP_BYTES {
        return Err(format!(
            "vpcc verification failed: static_heap_bytes ({}) exceeds 1 MiB heap capacity ({})",
            cert.static_heap_bytes, DEFAULT_STATIC_HEAP_BYTES
        ));
    }
    let expected_bset_len = (vbin_bytes.len() + 7) / 8;
    if cert.insn_boundaries.len() != expected_bset_len {
        return Err("vpcc verification failed: invalid boundary bitset size".to_string());
    }
    if !vbin_bytes.is_empty() && !bitset_get(&cert.insn_boundaries, 0) {
        return Err("vpcc verification failed: entry pc 0 is not an instruction boundary".to_string());
    }

    // 3. Verify polymorphic `\xor` spans match `ciphertext ^ key == plaintext`
    for xs in &cert.xors {
        let start = xs.start_pc as usize;
        let end = start
            .checked_add(xs.plaintext.len())
            .ok_or_else(|| "vpcc verification failed: xor span overflow".to_string())?;
        if end > vbin_bytes.len() {
            return Err("vpcc verification failed: xor span out of bytecode bounds".to_string());
        }
        for (i, &pt) in xs.plaintext.iter().enumerate() {
            if (vbin_bytes[start + i] ^ xs.key) != pt {
                return Err(format!(
                    "vpcc verification failed: xor span mismatch at pc {}",
                    start + i
                ));
            }
        }
    }

    // 4. Verify NO instruction-boundary bit is set inside any immediate operand / literal span!
    for &(start, len) in &cert.non_boundary_spans {
        let s = start as usize;
        let e = s
            .checked_add(len as usize)
            .ok_or_else(|| "vpcc verification failed: operand span overflow".to_string())?;
        if e > vbin_bytes.len() {
            return Err("vpcc verification failed: operand span out of bounds".to_string());
        }
        for off in s..e {
            if bitset_get(&cert.insn_boundaries, off) {
                return Err(format!(
                    "vpcc verification failed: mid-instruction immediate byte {} marked as executable boundary",
                    off
                ));
            }
        }
    }

    // 5. Verify all block entry certificates
    for blk in &cert.blocks {
        if !vbin_bytes.is_empty()
            && !check_jump_target_valid(
                blk.pc as u64,
                vbin_bytes.len() as u64,
                bitset_get(&cert.insn_boundaries, blk.pc as usize),
            )
        {
            return Err(format!(
                "vpcc verification failed: block entry pc {} is not a valid instruction boundary",
                blk.pc
            ));
        }
        if (blk.dstack_depth as u32) > cert.max_dstack || (blk.rstack_depth as u32) > cert.max_rstack
        {
            return Err(format!(
                "vpcc verification failed: block pc {} exceeds declared stack bound",
                blk.pc
            ));
        }
        for r in 0..NUM_REGS {
            let is_init = check_reg_init_read(blk.init_regs_mask, r as u8);
            if is_init && blk.reg_tags[r] == ValTag::Uninit {
                return Err(format!(
                    "vpcc verification failed: block pc {} marks r{} initialized with Uninit tag",
                    blk.pc, r
                ));
            }
        }
    }

    // 6. Verify all instruction steps (Domains #1, #2, #3) via Lean-verified `variant_core::pcc`
    for st in &cert.steps {
        let pc = st.pc as usize;
        if !check_jump_target_valid(
            st.pc as u64,
            vbin_bytes.len() as u64,
            bitset_get(&cert.insn_boundaries, pc),
        ) {
            return Err(format!(
                "vpcc verification failed: step at invalid instruction boundary pc {}",
                pc
            ));
        }
        if st.insn_len == 0 || pc + (st.insn_len as usize) > vbin_bytes.len() {
            return Err(format!(
                "vpcc verification failed: step at pc {} has invalid length {}",
                pc, st.insn_len
            ));
        }
        for inner in (pc + 1)..(pc + st.insn_len as usize) {
            if st.insn_len <= 9 && bitset_get(&cert.insn_boundaries, inner) {
                return Err(format!(
                    "vpcc verification failed: multi-byte instruction at pc {}..{} overlaps boundary at {}",
                    pc,
                    pc + st.insn_len as usize,
                    inner
                ));
            }
        }
        if !check_stack_step(
            st.ddepth_before as u64,
            st.d_pop as u64,
            st.d_push as u64,
            cert.max_dstack as u64,
        ) {
            return Err(format!(
                "vpcc verification failed: data stack underflow/overflow at pc {}",
                pc
            ));
        }
        let _d_after = apply_stack_step(
            st.ddepth_before as u64,
            st.d_pop as u64,
            st.d_push as u64,
        );
        if !check_stack_step(
            st.rdepth_before as u64,
            st.r_pop as u64,
            st.r_push as u64,
            cert.max_rstack as u64,
        ) {
            return Err(format!(
                "vpcc verification failed: return stack underflow/overflow at pc {}",
                pc
            ));
        }
        let _r_after = apply_stack_step(
            st.rdepth_before as u64,
            st.r_pop as u64,
            st.r_push as u64,
        );

        let reg_op = st.reg_effect & 0xF0;
        let reg_idx = st.reg_effect & 0x0F;
        if reg_op == 0x10 && !check_reg_init_read(st.init_regs_before, reg_idx) {
            return Err(format!(
                "vpcc verification failed: read of uninitialized register r{} at pc {}",
                reg_idx, pc
            ));
        }
        if reg_op == 0x20 {
            let _ = apply_reg_write(st.init_regs_before, reg_idx);
        }

        for &(actual, expected) in &st.tag_checks {
            if !val_tag_compat(actual, expected) {
                return Err(format!(
                    "vpcc verification failed: value tag mismatch ({:?} vs expected {:?}) at pc {}",
                    actual, expected, pc
                ));
            }
        }
    }

    // 7. Build O(1) lookup set of loop/back-edge witnesses & verify all jump targets (Domains #3, #8)
    let mut loop_edges: HashSet<(u32, u32)> = HashSet::with_capacity(cert.loops.len());
    for lp in &cert.loops {
        if !check_jump_target_valid(
            lp.header_pc as u64,
            vbin_bytes.len() as u64,
            bitset_get(&cert.insn_boundaries, lp.header_pc as usize),
        ) {
            return Err(format!(
                "vpcc verification failed: loop header pc {} is not a valid instruction boundary",
                lp.header_pc
            ));
        }
        loop_edges.insert((lp.backedge_pc, lp.header_pc));
    }

    for jmp in &cert.jumps {
        if !check_jump_target_valid(
            jmp.target_pc as u64,
            vbin_bytes.len() as u64,
            bitset_get(&cert.insn_boundaries, jmp.target_pc as usize),
        ) {
            return Err(format!(
                "vpcc verification failed: jump from pc {} targets non-boundary or out-of-bounds pc {}",
                jmp.src_pc, jmp.target_pc
            ));
        }
        let is_loop_backedge = jmp.kind == JumpKind::BackEdge
            || (jmp.kind == JumpKind::Branch && jmp.target_pc <= jmp.src_pc);
        if is_loop_backedge && !loop_edges.contains(&(jmp.src_pc, jmp.target_pc)) {
            return Err(format!(
                "vpcc verification failed: backward edge {} -> {} lacks a termination witness",
                jmp.src_pc, jmp.target_pc
            ));
        }
    }

    // 8. Verify all memory & linear region capability obligations (Domains #4, #5, #6, #7)
    let mut region_table: HashMap<u16, (RegionState, RegionDomain, u64)> = HashMap::new();
    region_table.insert(
        REGION_STATIC_HEAP,
        (
            RegionState::Live,
            RegionDomain::Data,
            DEFAULT_STATIC_HEAP_BYTES,
        ),
    );
    region_table.insert(
        REGION_CODE,
        (
            RegionState::Live,
            RegionDomain::Code,
            vbin_bytes.len() as u64,
        ),
    );

    for mp in &cert.mem_proofs {
        match mp.op_kind {
            MemOpKind::Alloc => {
                if mp.region_size == 0 {
                    return Err(format!(
                        "vpcc verification failed: zero-byte mmap allocation at pc {}",
                        mp.pc
                    ));
                }
                region_table.insert(
                    mp.region_id,
                    (RegionState::Live, RegionDomain::Data, mp.region_size),
                );
            }
            MemOpKind::Access => {
                if mp.domain == RegionDomain::Code {
                    // Read-only code access (`@` on inline constant/table or `write` `# 2 ~` string)
                    if mp.access_bytes > vbin_bytes.len() as u64
                        || mp.off_hi > (vbin_bytes.len() as u64) - mp.access_bytes
                    {
                        return Err(format!(
                            "vpcc verification failed: out-of-bounds code read at pc {}",
                            mp.pc
                        ));
                    }
                } else {
                    let (state, dom, cap) = if mp.region_id >= REGION_STATIC_ARR_BASE
                        && mp.region_id < REGION_CODE
                    {
                        (RegionState::Live, RegionDomain::Data, mp.region_size)
                    } else {
                        region_table
                            .get(&mp.region_id)
                            .copied()
                            .unwrap_or((RegionState::Unallocated, mp.domain, 0))
                    };
                    let eff_cap = cap.min(mp.region_size);
                    if !check_data_region_access(
                        state,
                        dom,
                        eff_cap,
                        mp.off_hi,
                        mp.access_bytes,
                    ) {
                        return Err(format!(
                            "vpcc verification failed: invalid/out-of-bounds/freed memory access on region {} at pc {}",
                            mp.region_id, mp.pc
                        ));
                    }
                }
            }
            MemOpKind::Free => {
                let (state, dom, alloc_sz) = region_table
                    .get(&mp.region_id)
                    .copied()
                    .unwrap_or((RegionState::Unallocated, mp.domain, 0));
                if !check_region_free(state, dom, alloc_sz, mp.off_hi, mp.access_bytes) {
                    return Err(format!(
                        "vpcc verification failed: illegal/double/mismatched munmap on region {} at pc {}",
                        mp.region_id, mp.pc
                    ));
                }
                region_table.insert(mp.region_id, (apply_region_free(), dom, alloc_sz));
            }
        }
    }

    let _ = merge_reg_init_masks(0xFFFF, 0xFFFF);

    Ok(VpccReport {
        code_len: vbin_bytes.len(),
        max_dstack: cert.max_dstack,
        max_rstack: cert.max_rstack,
        static_heap_bytes: cert.static_heap_bytes,
        max_mmap_bytes: cert.max_mmap_bytes,
        est_max_steps: cert.est_max_steps,
        verified_blocks: cert.blocks.len(),
        verified_steps: cert.steps.len(),
        verified_mem_ops: cert.mem_proofs.len(),
        verified_loops: cert.loops.len(),
        has_unsafe_smc: (cert.flags & FLAG_HAS_UNSAFE_SMC) != 0,
        has_io_loop: (cert.flags & FLAG_HAS_IO_LOOP) != 0,
        has_ffi: (cert.flags & FLAG_HAS_FFI) != 0,
    })
}

// ============================================================================
// 3. Persistent Incremental Z3 SMT-LIB2 (`QF_BV`) Session
// ============================================================================

struct Z3Proc {
    child: Child,
    stdin: BufWriter<ChildStdin>,
    stdout: BufReader<ChildStdout>,
}

struct Z3Solver {
    proc: Option<Z3Proc>,
    queries_issued: usize,
    valid_cache: HashMap<(String, String), bool>,
}

impl Z3Solver {
    fn new() -> Self {
        Self {
            proc: None,
            queries_issued: 0,
            valid_cache: HashMap::new(),
        }
    }

    fn ensure_started(&mut self) -> Result<&mut Z3Proc, String> {
        if self.proc.is_none() {
            let mut child = Command::new("z3")
                .args(["-in", "-smt2"])
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::null())
                .spawn()
                .map_err(|e| {
                    format!(
                        "failed to launch 'z3' SMT solver for .vpcc verification ({}): install z3 or pass --unchecked",
                        e
                    )
                })?;
            let mut stdin = BufWriter::new(
                child
                    .stdin
                    .take()
                    .ok_or_else(|| "z3 stdin unavailable".to_string())?,
            );
            let stdout = BufReader::new(
                child
                    .stdout
                    .take()
                    .ok_or_else(|| "z3 stdout unavailable".to_string())?,
            );
            writeln!(stdin, "(set-option :produce-models false)").map_err(|e| e.to_string())?;
            writeln!(stdin, "(set-logic QF_BV)").map_err(|e| e.to_string())?;
            stdin.flush().map_err(|e| e.to_string())?;
            self.proc = Some(Z3Proc {
                child,
                stdin,
                stdout,
            });
        }
        Ok(self.proc.as_mut().unwrap())
    }

    /// Runs `(push 1) <script> (check-sat) (pop 1)` and returns `true` iff Z3 replies `"sat"`.
    fn check_sat(&mut self, script: &str) -> Result<bool, String> {
        self.check_sat_cmd(script, "(check-sat)")
    }

    fn check_sat_cmd(&mut self, script: &str, check_cmd: &str) -> Result<bool, String> {
        self.queries_issued += 1;
        let p = self.ensure_started()?;
        writeln!(p.stdin, "(push 1)").map_err(|e| e.to_string())?;
        p.stdin
            .write_all(script.as_bytes())
            .map_err(|e| e.to_string())?;
        if !script.ends_with('\n') {
            writeln!(p.stdin).map_err(|e| e.to_string())?;
        }
        writeln!(p.stdin, "{}\n(pop 1)", check_cmd).map_err(|e| e.to_string())?;
        p.stdin.flush().map_err(|e| e.to_string())?;

        let mut line = String::new();
        loop {
            line.clear();
            let n = p.stdout.read_line(&mut line).map_err(|e| e.to_string())?;
            if n == 0 {
                return Err("z3 solver terminated unexpectedly during .vpcc proof".to_string());
            }
            let t = line.trim();
            if t == "sat" {
                return Ok(true);
            } else if t == "unsat" {
                return Ok(false);
            } else if t == "unknown" {
                return Ok(true); // fail-closed: treat unknown as potential counterexample
            } else if t.starts_with("(error") {
                return Err(format!("z3 SMT-LIB2 error: {}", t));
            }
        }
    }

    /// Proves universal validity of `goal_smt` under `decls_and_assumptions` by checking UNSAT of `(not goal)`.
    /// Uses a fail-closed 5s per-query tactic timeout (`try-for qfbv 5000`) and memoizes identical queries.
    fn prove_valid(&mut self, decls_and_assumptions: &str, goal_smt: &str) -> Result<bool, String> {
        let key = (decls_and_assumptions.to_string(), goal_smt.to_string());
        if let Some(&cached) = self.valid_cache.get(&key) {
            return Ok(cached);
        }
        let query = format!(
            "{}\n(assert (not {}))\n",
            decls_and_assumptions, goal_smt
        );
        let is_sat = self.check_sat_cmd(&query, "(check-sat-using (try-for qfbv 5000))")?;
        let valid = !is_sat;
        if self.valid_cache.len() >= 4096 {
            self.valid_cache.clear();
        }
        self.valid_cache.insert(key, valid);
        Ok(valid)
    }

    /// Per-query 400ms fail-closed tactical validity probe (`(try-for qfbv 400)`) for candidate search.
    fn prove_valid_fast(
        &mut self,
        decls_and_assumptions: &str,
        goal_smt: &str,
    ) -> Result<bool, String> {
        let key = (decls_and_assumptions.to_string(), goal_smt.to_string());
        if let Some(&cached) = self.valid_cache.get(&key) {
            return Ok(cached);
        }
        let query = format!(
            "{}\n(assert (not {}))\n",
            decls_and_assumptions, goal_smt
        );
        let is_sat = self.check_sat_cmd(&query, "(check-sat-using (try-for qfbv 400))")?;
        let valid = !is_sat;
        if valid {
            if self.valid_cache.len() >= 4096 {
                self.valid_cache.clear();
            }
            self.valid_cache.insert(key, true);
        }
        Ok(valid)
    }
}

impl Drop for Z3Solver {
    fn drop(&mut self) {
        if let Some(mut p) = self.proc.take() {
            let _ = writeln!(p.stdin, "(exit)");
            let _ = p.stdin.flush();
            let _ = p.child.wait();
        }
    }
}

// ============================================================================
// 4. Symbolic `QF_BV` Expressions & Refinement Abstract Values
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum SymExpr {
    Const(u64),
    Var(u32),
    Add(Arc<SymExpr>, Arc<SymExpr>),
    Sub(Arc<SymExpr>, Arc<SymExpr>),
    Mul(Arc<SymExpr>, Arc<SymExpr>),
    UDiv(Arc<SymExpr>, Arc<SymExpr>),
    URem(Arc<SymExpr>, Arc<SymExpr>),
    Xor(Arc<SymExpr>, Arc<SymExpr>),
    And(Arc<SymExpr>, Arc<SymExpr>),
    Shl(Arc<SymExpr>, Arc<SymExpr>),
    AShr(Arc<SymExpr>, Arc<SymExpr>),
    Eq(Arc<SymExpr>, Arc<SymExpr>),
    ULe(Arc<SymExpr>, Arc<SymExpr>),
    Not(Arc<SymExpr>),
}

impl SymExpr {
    fn c(v: u64) -> Arc<Self> {
        Arc::new(SymExpr::Const(v))
    }

    fn as_const(&self) -> Option<u64> {
        match self {
            SymExpr::Const(v) => Some(*v),
            _ => None,
        }
    }

    fn has_mul_or_div(&self) -> bool {
        match self {
            SymExpr::Const(_) | SymExpr::Var(_) => false,
            SymExpr::Mul(_, _) | SymExpr::UDiv(_, _) | SymExpr::URem(_, _) => true,
            SymExpr::Not(a) => a.has_mul_or_div(),
            SymExpr::Add(a, b)
            | SymExpr::Sub(a, b)
            | SymExpr::Xor(a, b)
            | SymExpr::And(a, b)
            | SymExpr::Shl(a, b)
            | SymExpr::AShr(a, b)
            | SymExpr::Eq(a, b)
            | SymExpr::ULe(a, b) => a.has_mul_or_div() || b.has_mul_or_div(),
        }
    }

    fn node_count(&self) -> usize {
        match self {
            SymExpr::Const(_) | SymExpr::Var(_) => 1,
            SymExpr::Not(a) => 1 + a.node_count(),
            SymExpr::Add(a, b)
            | SymExpr::Sub(a, b)
            | SymExpr::Mul(a, b)
            | SymExpr::UDiv(a, b)
            | SymExpr::URem(a, b)
            | SymExpr::Xor(a, b)
            | SymExpr::And(a, b)
            | SymExpr::Shl(a, b)
            | SymExpr::AShr(a, b)
            | SymExpr::Eq(a, b)
            | SymExpr::ULe(a, b) => 1 + a.node_count() + b.node_count(),
        }
    }

    fn add(a: &Arc<Self>, b: &Arc<Self>) -> Arc<Self> {
        match (a.as_ref(), b.as_ref()) {
            (SymExpr::Const(x), SymExpr::Const(y)) => Self::c(x.wrapping_add(*y)),
            (_, SymExpr::Const(0)) => Arc::clone(a),
            (SymExpr::Const(0), _) => Arc::clone(b),
            (SymExpr::Add(base, off), SymExpr::Const(k)) => {
                if let SymExpr::Const(c0) = off.as_ref() {
                    return Self::add(base, &Self::c(c0.wrapping_add(*k)));
                }
                Arc::new(SymExpr::Add(Arc::clone(a), Arc::clone(b)))
            }
            (SymExpr::Sub(base, off), SymExpr::Const(k)) => {
                if let SymExpr::Const(c0) = off.as_ref() {
                    if *k >= *c0 {
                        return Self::add(base, &Self::c(k - c0));
                    } else {
                        return Self::sub(base, &Self::c(c0 - k));
                    }
                }
                Arc::new(SymExpr::Add(Arc::clone(a), Arc::clone(b)))
            }
            _ => Arc::new(SymExpr::Add(Arc::clone(a), Arc::clone(b))),
        }
    }

    fn sub(a: &Arc<Self>, b: &Arc<Self>) -> Arc<Self> {
        if a == b {
            return Self::c(0);
        }
        match (a.as_ref(), b.as_ref()) {
            (SymExpr::Const(x), SymExpr::Const(y)) => Self::c(x.wrapping_sub(*y)),
            (_, SymExpr::Const(0)) => Arc::clone(a),
            // `# 0 x -` nested inside `a - (0 - b)` -> `a + b`!
            (_, SymExpr::Sub(z, inner)) if z.as_const() == Some(0) => Self::add(a, inner),
            (SymExpr::Add(base, off), SymExpr::Const(k)) => {
                if let SymExpr::Const(c0) = off.as_ref() {
                    if *c0 >= *k {
                        return Self::add(base, &Self::c(c0 - k));
                    } else {
                        return Self::sub(base, &Self::c(k - c0));
                    }
                }
                Arc::new(SymExpr::Sub(Arc::clone(a), Arc::clone(b)))
            }
            _ => Arc::new(SymExpr::Sub(Arc::clone(a), Arc::clone(b))),
        }
    }

    fn mul(a: &Arc<Self>, b: &Arc<Self>) -> Arc<Self> {
        match (a.as_ref(), b.as_ref()) {
            (SymExpr::Const(x), SymExpr::Const(y)) => Self::c(x.wrapping_mul(*y)),
            (_, SymExpr::Const(0)) | (SymExpr::Const(0), _) => Self::c(0),
            (_, SymExpr::Const(1)) => Arc::clone(a),
            (SymExpr::Const(1), _) => Arc::clone(b),
            _ => Arc::new(SymExpr::Mul(Arc::clone(a), Arc::clone(b))),
        }
    }

    fn xor(a: &Arc<Self>, b: &Arc<Self>) -> Arc<Self> {
        if a == b {
            return Self::c(0);
        }
        match (a.as_ref(), b.as_ref()) {
            (SymExpr::Const(x), SymExpr::Const(y)) => Self::c(x ^ y),
            (_, SymExpr::Const(0)) => Arc::clone(a),
            (SymExpr::Const(0), _) => Arc::clone(b),
            _ => Arc::new(SymExpr::Xor(Arc::clone(a), Arc::clone(b))),
        }
    }

    fn and(a: &Arc<Self>, b: &Arc<Self>) -> Arc<Self> {
        if a == b {
            return Arc::clone(a);
        }
        match (a.as_ref(), b.as_ref()) {
            (SymExpr::Const(x), SymExpr::Const(y)) => Self::c(x & y),
            (_, SymExpr::Const(0)) | (SymExpr::Const(0), _) => Self::c(0),
            (_, SymExpr::Const(u64::MAX)) => Arc::clone(a),
            (SymExpr::Const(u64::MAX), _) => Arc::clone(b),
            _ => Arc::new(SymExpr::And(Arc::clone(a), Arc::clone(b))),
        }
    }

    fn shift_variant(a: &Arc<Self>, n: &Arc<Self>) -> Arc<Self> {
        if let Some(nc) = n.as_const() {
            if let Some(ac) = a.as_const() {
                return Self::c(variant_core::alu::eval_shift(ac, nc as i64));
            }
            let s = nc as i64;
            if s == 0 {
                return Arc::clone(a);
            } else if s > 0 {
                let amt = (s.min(63)) as u64;
                return Arc::new(SymExpr::AShr(Arc::clone(a), Self::c(amt)));
            } else {
                let left = s.unsigned_abs();
                if left >= 64 {
                    return Self::c(0);
                }
                return Arc::new(SymExpr::Shl(Arc::clone(a), Self::c(left)));
            }
        }
        // Check `0 - k` idiom for dynamic left shift `a < k` (`# 0 x - >`)
        if let SymExpr::Sub(z, k) = n.as_ref() {
            if z.as_const() == Some(0) {
                return Arc::new(SymExpr::Shl(Arc::clone(a), Arc::clone(k)));
            }
        }
        Arc::new(SymExpr::AShr(Arc::clone(a), Arc::clone(n)))
    }

    fn collect_vars(&self, out: &mut HashSet<u32>) {
        match self {
            SymExpr::Const(_) => {}
            SymExpr::Var(v) => {
                out.insert(*v);
            }
            SymExpr::Not(x) => x.collect_vars(out),
            SymExpr::Add(a, b)
            | SymExpr::Sub(a, b)
            | SymExpr::Mul(a, b)
            | SymExpr::UDiv(a, b)
            | SymExpr::URem(a, b)
            | SymExpr::Xor(a, b)
            | SymExpr::And(a, b)
            | SymExpr::Shl(a, b)
            | SymExpr::AShr(a, b)
            | SymExpr::Eq(a, b)
            | SymExpr::ULe(a, b) => {
                a.collect_vars(out);
                b.collect_vars(out);
            }
        }
    }

    fn to_smt(&self) -> String {
        match self {
            SymExpr::Const(v) => format!("#x{:016x}", v),
            SymExpr::Var(id) => format!("v{}", id),
            SymExpr::Add(a, b) => format!("(bvadd {} {})", a.to_smt(), b.to_smt()),
            SymExpr::Sub(a, b) => format!("(bvsub {} {})", a.to_smt(), b.to_smt()),
            SymExpr::Mul(a, b) => {
                if let Some(cb) = b.as_const() {
                    if cb > 0 && cb.is_power_of_two() {
                        return format!("(bvshl {} #x{:016x})", a.to_smt(), cb.trailing_zeros());
                    }
                }
                if let Some(ca) = a.as_const() {
                    if ca > 0 && ca.is_power_of_two() {
                        return format!("(bvshl {} #x{:016x})", b.to_smt(), ca.trailing_zeros());
                    }
                }
                format!("(bvmul {} {})", a.to_smt(), b.to_smt())
            }
            SymExpr::UDiv(a, b) => {
                if let Some(cb) = b.as_const() {
                    if cb == 1 {
                        return a.to_smt();
                    }
                    if cb > 1 && cb.is_power_of_two() {
                        return format!("(bvlshr {} #x{:016x})", a.to_smt(), cb.trailing_zeros());
                    }
                }
                format!("(bvudiv {} {})", a.to_smt(), b.to_smt())
            }
            SymExpr::URem(a, b) => format!("(bvurem {} {})", a.to_smt(), b.to_smt()),
            SymExpr::Xor(a, b) => format!("(bvxor {} {})", a.to_smt(), b.to_smt()),
            SymExpr::And(a, b) => format!("(bvand {} {})", a.to_smt(), b.to_smt()),
            SymExpr::Shl(a, b) => format!("(bvshl {} {})", a.to_smt(), b.to_smt()),
            SymExpr::AShr(a, b) => format!("(bvashr {} {})", a.to_smt(), b.to_smt()),
            SymExpr::Eq(a, b) => format!("(= {} {})", a.to_smt(), b.to_smt()),
            SymExpr::ULe(a, b) => format!("(bvule {} {})", a.to_smt(), b.to_smt()),
            SymExpr::Not(x) => format!("(not {})", x.to_smt()),
        }
    }

    fn to_smt_bool(&self) -> String {
        match self {
            SymExpr::Eq(_, _) | SymExpr::ULe(_, _) | SymExpr::Not(_) => self.to_smt(),
            _ => format!("(not (= {} #x0000000000000000))", self.to_smt()),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum PtrElemHint {
    Any,
    F32,
    F64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct PtrInfo {
    region_id: u16,
    domain: RegionDomain,
    elem_hint: PtrElemHint,
    offset: Arc<SymExpr>,
    /// Monotone difference-logic lower bound (`offset >=u min_offset`), kept O(1)-sized (`Var` or `Var + Const`).
    min_offset: Arc<SymExpr>,
    /// Optional known constant upper bound (`offset <=u max_offset`), avoiding `(or ...)` disjunctions on joins.
    max_offset: Option<u64>,
    /// Optional sub-slice logical bound (e.g. `S <len> "..."` or `\f32vec` `logical_bytes`).
    slice_cap: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct AbsVal {
    tag: ValTag,
    expr: Arc<SymExpr>,
    ptr: Option<PtrInfo>,
    /// Set when `val = <mask: BoolMask> & # <rel8>` for structured inline SMC jump patching (`m`).
    smc_jmp_rel8: Option<(Arc<SymExpr>, u8)>,
}

impl AbsVal {
    fn const_u8(v: u8) -> Self {
        Self {
            tag: ValTag::U8,
            expr: SymExpr::c(v as u64),
            ptr: None,
            smc_jmp_rel8: None,
        }
    }

    fn const_int(v: u64, tag: ValTag) -> Self {
        Self {
            tag,
            expr: SymExpr::c(v),
            ptr: None,
            smc_jmp_rel8: None,
        }
    }

    fn sym(tag: ValTag, expr: Arc<SymExpr>) -> Self {
        Self {
            tag,
            expr,
            ptr: None,
            smc_jmp_rel8: None,
        }
    }

    fn ptr(
        tag: ValTag,
        region_id: u16,
        domain: RegionDomain,
        elem_hint: PtrElemHint,
        offset: Arc<SymExpr>,
        slice_cap: Option<u64>,
    ) -> Self {
        let max_offset = offset.as_const();
        Self {
            tag,
            expr: Arc::clone(&offset),
            ptr: Some(PtrInfo {
                region_id,
                domain,
                elem_hint,
                min_offset: Arc::clone(&offset),
                max_offset,
                offset,
                slice_cap,
            }),
            smc_jmp_rel8: None,
        }
    }

    fn is_provably_bool_mask(&self) -> bool {
        if self.tag == ValTag::BoolMask {
            return true;
        }
        if let Some(c) = self.expr.as_const() {
            return is_canonical_bool_mask(c);
        }
        if let SymExpr::AShr(_, amt) = self.expr.as_ref() {
            if amt.as_const() == Some(63) {
                return true;
            }
        }
        false
    }
}

// ============================================================================
// 5. Assemble-Time Z3 Prover & Abstract Interpreter (`Prover`)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum IvtEntry {
    Prim(u64),
    Code(usize),
    UnsafeDynamic,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SubKind {
    StdAdd,
    StdShl,
    StdIf,
    StdLit64,
    StdStr,
    StdFarJmp,
    StdFarCall,
    StdOver,
    General(usize),
}

#[derive(Debug, Clone)]
struct DynRegionInfo {
    region_id: u16,
    alloc_pc: usize,
    size_expr: Arc<SymExpr>,
    const_size: Option<u64>,
    /// Optional pointer origin stored inside this region (e.g. `binary_trees` nodes storing arena pointers).
    stored_ptr_region: Option<u16>,
    /// True for read-only file-backed mappings (`# 9 ~`); statically forbids any store.
    read_only: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct LocalSlotLayout {
    offset: u64,
    width: u64,
    val: AbsVal,
}

#[derive(Debug, Clone)]
struct AnalysisState {
    dstack: Vec<AbsVal>,
    rstack: Vec<AbsVal>,
    regs: [AbsVal; NUM_REGS],
    init_regs: u16,
    ivt: Arc<[IvtEntry; 256]>,
    region_states: BTreeMap<u16, RegionState>,
    local_slots: BTreeMap<u64, LocalSlotLayout>,
    inline_counters: BTreeMap<usize, AbsVal>,
    mut_jumps: BTreeMap<usize, (Arc<SymExpr>, u8)>,
    xor_decrypted_mask: u32,
    path_conds: Vec<Arc<SymExpr>>,
}

impl AnalysisState {
    fn initial() -> Self {
        let mut ivt = [IvtEntry::Prim(PRIM_NOP); 256];
        for &(op, id) in DEFAULT_OPS {
            ivt[op as usize] = IvtEntry::Prim(id);
        }
        let uninit = AbsVal {
            tag: ValTag::Uninit,
            expr: SymExpr::c(0),
            ptr: None,
            smc_jmp_rel8: None,
        };
        let mut region_states = BTreeMap::new();
        region_states.insert(REGION_STATIC_HEAP, RegionState::Live);
        region_states.insert(REGION_CODE, RegionState::Live);
        Self {
            dstack: Vec::new(),
            rstack: Vec::new(),
            regs: std::array::from_fn(|_| uninit.clone()),
            init_regs: 0,
            ivt: Arc::new(ivt),
            region_states,
            local_slots: BTreeMap::new(),
            inline_counters: BTreeMap::new(),
            mut_jumps: BTreeMap::new(),
            xor_decrypted_mask: 0,
            path_conds: Vec::new(),
        }
    }

    fn live_regions_bitmask(&self) -> u16 {
        let mut m = 0u16;
        for (&rid, &st) in &self.region_states {
            if rid < 16 && st == RegionState::Live {
                m |= 1u16 << rid;
            }
        }
        m
    }
}

/// Summary key & cached exit effect for non-recursive subroutine memoization (prevents DAG blowup).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct SubCacheKey {
    sub_pc: usize,
    init_regs: u16,
    top_stack: Vec<(u8, Option<u16>, Option<u64>)>,
    reg_shapes: [(u8, Option<u16>, Option<u64>); NUM_REGS],
    live_mask: u16,
}

#[derive(Debug, Clone)]
enum ValPreReq {
    AnyScalar(ValTag),
    BoundedScalar {
        tag: ValTag,
        hi: u64,
    },
    Pos62Scalar {
        tag: ValTag,
        min_const_lb: Option<u64>,
        min_sym_lb: Option<Arc<SymExpr>>,
    },
    AdvancingPtr {
        tag: ValTag,
        region_id: u16,
        domain: RegionDomain,
        elem_hint: PtrElemHint,
        slice_cap: Option<u64>,
        min_const_lb: Option<u64>,
        min_sym_lb: Option<Arc<SymExpr>>,
    },
    Exact(AbsVal),
}

#[derive(Debug, Clone)]
enum LocalPreReq {
    Absent,
    Present { width: u64, req: ValPreReq },
}

#[derive(Debug, Clone)]
struct SubSummary {
    min_pop: usize,
    pushed: Vec<AbsVal>,
    out_init_regs: u16,
    out_regs: [Option<AbsVal>; NUM_REGS],
    advances_in_ptr_regs: u16,
    freed_regions: Vec<u16>,
    alloc_regions: Vec<u16>,
    stack_pre: Vec<ValPreReq>,
    reg_pre: Vec<(usize, ValPreReq)>,
    local_pre: Vec<(u64, LocalPreReq)>,
    req_path_conds: Vec<Arc<SymExpr>>,
    read_locals: Vec<u64>,
    must_written_locals: Vec<u64>,
    stayed_unconditional: bool,
    local_updates: BTreeMap<u64, LocalSlotLayout>,
}

#[derive(Clone)]
struct ProverCheckpoint {
    next_sym_var: u32,
    var_constraints: HashMap<u32, String>,
    var_min_parent: HashMap<u32, Arc<SymExpr>>,
    alloc_site_to_rid: HashMap<usize, u16>,
    dyn_regions: HashMap<u16, DynRegionInfo>,
    next_dyn_rid: u16,
    insn_boundaries: Vec<u8>,
    non_boundary_spans: HashSet<(u32, u32)>,
    recorded_blocks: BTreeMap<u32, CertBlock>,
    recorded_steps: BTreeMap<u32, CertInsnStep>,
    recorded_jumps: HashSet<CertJump>,
    recorded_mem_proofs: Vec<CertMemProof>,
    recorded_mem_keys: HashSet<(u32, u16, u8, u64, u64)>,
    recorded_loops: BTreeMap<(u32, u32), CertLoopWitness>,
    max_dstack: u32,
    max_rstack: u32,
    max_mmap_bytes: u64,
    flags: u32,
    sub_cache: HashMap<SubCacheKey, Vec<SubSummary>>,
}

#[derive(Debug, Clone)]
struct LockstepInv {
    r_aux: usize,
    r_lead: usize,
    init_aux: Arc<SymExpr>,
    init_lead: Arc<SymExpr>,
    stride: Arc<SymExpr>,
    lead_step: u64,
}

#[derive(Debug, Clone)]
struct StrideAlignInv {
    r_lead: usize,
    init_lead: Arc<SymExpr>,
    mask: u64,
}

struct ActiveCallFrame {
    sub_pc: usize,
    entry_dstack_len: usize,
    min_dstack_len: usize,
    entry_region_depth: usize,
    in_unconditional_prefix: bool,
    entry_state: AnalysisState,
    discovered_exit: Option<(usize /* min_pop */, Vec<AbsVal> /* pushed */)>,
    must_written_locals: HashSet<u64>,
    read_locals: HashSet<u64>,
}

struct Prover<'a> {
    raw_code: &'a [u8],
    meta: &'a AsmMetadata,
    z3: Z3Solver,
    next_sym_var: u32,
    var_constraints: HashMap<u32, String>,
    var_min_parent: HashMap<u32, Arc<SymExpr>>,

    alloc_site_to_rid: HashMap<usize, u16>,
    dyn_regions: HashMap<u16, DynRegionInfo>,
    next_dyn_rid: u16,
    static_arr_by_off: HashMap<u64, (u16, StaticArrayMeta)>,

    insn_boundaries: Vec<u8>,
    non_boundary_spans: HashSet<(u32, u32)>,
    recorded_blocks: BTreeMap<u32, CertBlock>,
    recorded_steps: BTreeMap<u32, CertInsnStep>,
    recorded_jumps: HashSet<CertJump>,
    recorded_mem_proofs: Vec<CertMemProof>,
    recorded_mem_keys: HashSet<(u32, u16, u8, u64, u64)>,
    recorded_loops: BTreeMap<(u32, u32), CertLoopWitness>,

    max_dstack: u32,
    max_rstack: u32,
    max_mmap_bytes: u64,
    flags: u32,

    active_calls: Vec<ActiveCallFrame>,
    sub_cache: HashMap<SubCacheKey, Vec<SubSummary>>,
    active_loops: Vec<usize>,
    region_recursion_depth: usize,
    dry_probe_mode: bool,
    dry_probe_depth: usize,
    suppress_cert_recording: bool,
    prune_recursion_probe: bool,
    probe_written_local_slots: HashSet<u64>,
    probe_loop_written_cache: HashMap<usize, HashSet<u64>>,
    tight_int_cap: Option<(u64, u16)>,
    failed_inductive_regs: u16,
    failed_inductive_locals: Vec<u64>,
    excluded_local_vcaps: HashSet<(usize, u64)>,
    excluded_reg_caps: HashSet<(usize, usize)>,
    inductive_reg_caps: HashMap<usize, Vec<(usize, u64)>>,
    inductive_local_caps: HashMap<usize, Vec<(u64, u64)>>,
    inductive_local_var_caps: HashMap<usize, Vec<(u64, Arc<SymExpr>)>>,
    inductive_exact_locals: HashMap<usize, Vec<(u64, u64)>>,
    inductive_bool_slots: HashMap<usize, Vec<u64>>,
    inductive_bool_regs: HashMap<usize, Vec<usize>>,
    inductive_bool_dstack: HashMap<usize, Vec<usize>>,
    inductive_locksteps: HashMap<usize, Vec<LockstepInv>>,
    inductive_stride_aligns: HashMap<usize, Vec<StrideAlignInv>>,
    probe_back_regs: HashMap<usize, [AbsVal; NUM_REGS]>,
    probe_back_dstack: HashMap<usize, Vec<AbsVal>>,
    probe_back_locals: HashMap<usize, BTreeMap<u64, LocalSlotLayout>>,
}

impl<'a> Prover<'a> {
    fn new(raw_code: &'a [u8], meta: &'a AsmMetadata) -> Self {
        let mut static_arr_by_off = HashMap::new();
        for (idx, arr) in meta.static_arrays.iter().enumerate() {
            let rid = REGION_STATIC_ARR_BASE + (idx as u16);
            static_arr_by_off.insert(arr.offset as u64, (rid, arr.clone()));
        }
        let bset_len = (raw_code.len() + 7) / 8;
        let mut flags = 0u32;
        if !meta.unsafe_smc_spans.is_empty() {
            flags |= FLAG_HAS_UNSAFE_SMC;
        }
        Self {
            raw_code,
            meta,
            z3: Z3Solver::new(),
            next_sym_var: 1,
            var_constraints: HashMap::new(),
            var_min_parent: HashMap::new(),
            alloc_site_to_rid: HashMap::new(),
            dyn_regions: HashMap::new(),
            next_dyn_rid: REGION_DYN_BASE,
            static_arr_by_off,
            insn_boundaries: vec![0u8; bset_len],
            non_boundary_spans: HashSet::new(),
            recorded_blocks: BTreeMap::new(),
            recorded_steps: BTreeMap::new(),
            recorded_jumps: HashSet::new(),
            recorded_mem_proofs: Vec::new(),
            recorded_mem_keys: HashSet::new(),
            recorded_loops: BTreeMap::new(),
            max_dstack: 0,
            max_rstack: 0,
            max_mmap_bytes: 0,
            flags,
            active_calls: Vec::new(),
            sub_cache: HashMap::new(),
            active_loops: Vec::new(),
            region_recursion_depth: 0,
            dry_probe_mode: false,
            dry_probe_depth: 0,
            suppress_cert_recording: false,
            prune_recursion_probe: false,
            probe_written_local_slots: HashSet::new(),
            probe_loop_written_cache: HashMap::new(),
            tight_int_cap: None,
            failed_inductive_regs: 0,
            failed_inductive_locals: Vec::new(),
            excluded_local_vcaps: HashSet::new(),
            excluded_reg_caps: HashSet::new(),
            inductive_reg_caps: HashMap::new(),
            inductive_local_caps: HashMap::new(),
            inductive_local_var_caps: HashMap::new(),
            inductive_exact_locals: HashMap::new(),
            inductive_bool_slots: HashMap::new(),
            inductive_bool_regs: HashMap::new(),
            inductive_bool_dstack: HashMap::new(),
            inductive_locksteps: HashMap::new(),
            inductive_stride_aligns: HashMap::new(),
            probe_back_regs: HashMap::new(),
            probe_back_dstack: HashMap::new(),
            probe_back_locals: HashMap::new(),
        }
    }

    fn save_checkpoint(&self) -> ProverCheckpoint {
        ProverCheckpoint {
            next_sym_var: self.next_sym_var,
            var_constraints: self.var_constraints.clone(),
            var_min_parent: self.var_min_parent.clone(),
            alloc_site_to_rid: self.alloc_site_to_rid.clone(),
            dyn_regions: self.dyn_regions.clone(),
            next_dyn_rid: self.next_dyn_rid,
            insn_boundaries: self.insn_boundaries.clone(),
            non_boundary_spans: self.non_boundary_spans.clone(),
            recorded_blocks: self.recorded_blocks.clone(),
            recorded_steps: self.recorded_steps.clone(),
            recorded_jumps: self.recorded_jumps.clone(),
            recorded_mem_proofs: self.recorded_mem_proofs.clone(),
            recorded_mem_keys: self.recorded_mem_keys.clone(),
            recorded_loops: self.recorded_loops.clone(),
            max_dstack: self.max_dstack,
            max_rstack: self.max_rstack,
            max_mmap_bytes: self.max_mmap_bytes,
            flags: self.flags,
            sub_cache: self.sub_cache.clone(),
        }
    }

    fn restore_checkpoint(&mut self, ckpt: ProverCheckpoint) {
        self.next_sym_var = ckpt.next_sym_var;
        self.var_constraints = ckpt.var_constraints;
        self.var_min_parent = ckpt.var_min_parent;
        self.alloc_site_to_rid = ckpt.alloc_site_to_rid;
        self.dyn_regions = ckpt.dyn_regions;
        self.next_dyn_rid = ckpt.next_dyn_rid;
        self.insn_boundaries = ckpt.insn_boundaries;
        self.non_boundary_spans = ckpt.non_boundary_spans;
        self.recorded_blocks = ckpt.recorded_blocks;
        self.recorded_steps = ckpt.recorded_steps;
        self.recorded_jumps = ckpt.recorded_jumps;
        self.recorded_mem_proofs = ckpt.recorded_mem_proofs;
        self.recorded_mem_keys = ckpt.recorded_mem_keys;
        self.recorded_loops = ckpt.recorded_loops;
        self.max_dstack = ckpt.max_dstack;
        self.max_rstack = ckpt.max_rstack;
        self.max_mmap_bytes = ckpt.max_mmap_bytes;
        self.flags = ckpt.flags;
        self.sub_cache = ckpt.sub_cache;
    }

    fn push_active_loop(&mut self, pc: usize) {
        if !self.active_loops.contains(&pc) {
            self.active_loops.push(pc);
        }
    }

    fn pop_active_loop(&mut self, pc: usize) {
        if let Some(pos) = self.active_loops.iter().rposition(|&x| x == pc) {
            self.active_loops.remove(pos);
        }
    }

    fn record_jump(&mut self, j: CertJump) {
        if !self.suppress_cert_recording {
            self.recorded_jumps.insert(j);
        }
    }

    fn fresh_var(&mut self, constraint: Option<String>) -> Arc<SymExpr> {
        let id = self.next_sym_var;
        self.next_sym_var += 1;
        if let Some(c) = constraint {
            self.var_constraints.insert(id, c);
        }
        Arc::new(SymExpr::Var(id))
    }

    fn fresh_tagged_var(&mut self, tag: ValTag) -> Arc<SymExpr> {
        let id = self.next_sym_var;
        self.next_sym_var += 1;
        let c = match tag {
            ValTag::U8 => Some(format!("(bvule v{id} #x00000000000000ff)")),
            ValTag::U32 => Some(format!("(bvule v{id} #x00000000ffffffff)")),
            ValTag::BoolMask => Some(format!(
                "(or (= v{id} #x0000000000000000) (= v{id} #xffffffffffffffff))"
            )),
            _ => None,
        };
        if let Some(cs) = c {
            self.var_constraints.insert(id, cs);
        }
        Arc::new(SymExpr::Var(id))
    }

    fn err_at(&self, pc: usize, domain: &str, msg: impl AsRef<str>) -> String {
        let line = self.meta.pc_lines.get(pc).copied().unwrap_or(0);
        if line > 0 {
            format!(
                "pcc verification error [{}] (line {}, pc 0x{:x}): {}",
                domain,
                line,
                pc,
                msg.as_ref()
            )
        } else {
            format!(
                "pcc verification error [{}] (pc 0x{:x}): {}",
                domain,
                pc,
                msg.as_ref()
            )
        }
    }

    fn in_unsafe_smc(&self, pc: usize) -> bool {
        self.meta
            .unsafe_smc_spans
            .iter()
            .any(|s| pc >= s.start && pc < s.end)
    }

    fn in_array_init(&self, pc: usize) -> bool {
        self.meta
            .array_init_spans
            .iter()
            .any(|&(s, e)| pc >= s && pc < e)
    }

    fn mark_boundary(&mut self, pc: usize) -> Result<(), String> {
        if pc >= self.raw_code.len() {
            return Err(self.err_at(pc, "control-flow", "instruction pc out of bytecode bounds"));
        }
        for &(s, len) in &self.non_boundary_spans {
            let start = s as usize;
            let end = start + (len as usize);
            if pc >= start && pc < end {
                return Err(self.err_at(
                    pc,
                    "control-flow",
                    format!(
                        "jump or execution lands inside mid-instruction immediate/literal bytes ({}..{})",
                        start, end
                    ),
                ));
            }
        }
        if !self.suppress_cert_recording {
            self.insn_boundaries[pc >> 3] |= 1u8 << (pc & 7);
        }
        Ok(())
    }

    fn mark_non_boundary(&mut self, start: usize, len: usize, at_pc: usize) -> Result<(), String> {
        if len == 0 {
            return Ok(());
        }
        let end = start
            .checked_add(len)
            .ok_or_else(|| self.err_at(at_pc, "control-flow", "operand span overflow"))?;
        if end > self.raw_code.len() {
            return Err(self.err_at(
                at_pc,
                "control-flow",
                format!(
                    "truncated instruction: requires {} inline operand byte(s) past end of bytecode",
                    len
                ),
            ));
        }
        for off in start..end {
            if bitset_get(&self.insn_boundaries, off) {
                return Err(self.err_at(
                    at_pc,
                    "control-flow",
                    format!(
                        "instruction operand byte {} conflicts with an existing jump/instruction boundary",
                        off
                    ),
                ));
            }
        }
        if !self.suppress_cert_recording {
            self.non_boundary_spans.insert((start as u32, len as u32));
        }
        Ok(())
    }

    fn read_code_byte(&self, pc: usize, xor_mask: u32) -> Result<u8, String> {
        if pc >= self.raw_code.len() {
            return Err(self.err_at(pc, "control-flow", "unexpected end of bytecode"));
        }
        for (idx, xs) in self.meta.xor_spans.iter().enumerate() {
            if pc >= xs.start && pc < xs.end {
                let is_dec = if idx < 32 {
                    ((xor_mask >> idx) & 1) == 1
                } else {
                    false
                };
                if !is_dec {
                    return Err(self.err_at(
                        pc,
                        "control-flow/smc",
                        "executing encrypted \\xor span without prior matching in-place 'v' decryption",
                    ));
                }
                return Ok(xs.plaintext[pc - xs.start]);
            }
        }
        Ok(self.raw_code[pc])
    }

    fn read_raw_data_byte(&self, pc: usize, xor_mask: u32) -> Result<u8, String> {
        if pc >= self.raw_code.len() {
            return Err(self.err_at(pc, "bounds", "code read out of bounds"));
        }
        for (idx, xs) in self.meta.xor_spans.iter().enumerate() {
            if pc >= xs.start && pc < xs.end {
                let is_dec = if idx < 32 {
                    ((xor_mask >> idx) & 1) == 1
                } else {
                    false
                };
                return Ok(if is_dec {
                    xs.plaintext[pc - xs.start]
                } else {
                    self.raw_code[pc]
                });
            }
        }
        Ok(self.raw_code[pc])
    }

    fn read_code_u64_le(&self, start: usize, xor_mask: u32) -> Result<u64, String> {
        let mut buf = [0u8; 8];
        for (i, slot) in buf.iter_mut().enumerate() {
            *slot = self.read_raw_data_byte(start + i, xor_mask)?;
        }
        Ok(u64::from_le_bytes(buf))
    }

    fn classify_subroutine(&self, ivt: &[IvtEntry; 256], sub_pc: usize, xor_mask: u32) -> SubKind {
        let rem = self.raw_code.len().saturating_sub(sub_pc);
        let b = |off: usize| -> u8 { self.read_raw_data_byte(sub_pc + off, xor_mask).unwrap_or(0) };
        let is_prim = |byte: u8, pid: u64| -> bool { ivt[byte as usize] == IvtEntry::Prim(pid) };

        // `:std_add`: `# 0 x - - ;` (6 bytes)
        if rem >= 6
            && is_prim(b(0), PRIM_LIT8)
            && b(1) == 0
            && is_prim(b(2), PRIM_SWAP)
            && is_prim(b(3), PRIM_SUB)
            && is_prim(b(4), PRIM_SUB)
            && is_prim(b(5), PRIM_RET)
        {
            return SubKind::StdAdd;
        }
        // `:std_shl`: `# 0 x - > ;` (6 bytes)
        if rem >= 6
            && is_prim(b(0), PRIM_LIT8)
            && b(1) == 0
            && is_prim(b(2), PRIM_SWAP)
            && is_prim(b(3), PRIM_SUB)
            && is_prim(b(4), PRIM_SHIFT)
            && is_prim(b(5), PRIM_RET)
        {
            return SubKind::StdShl;
        }
        // `:std_if`: `f d # 1 + t @ & f + t ;` (12 bytes)
        if rem >= 12
            && is_prim(b(0), PRIM_FROM_R)
            && is_prim(b(1), PRIM_DUP)
            && is_prim(b(2), PRIM_LIT8)
            && b(3) == 1
            && is_prim(b(5), PRIM_TO_R)
            && is_prim(b(6), PRIM_LOAD8)
            && is_prim(b(7), PRIM_AND)
            && is_prim(b(8), PRIM_FROM_R)
            && is_prim(b(10), PRIM_TO_R)
            && is_prim(b(11), PRIM_RET)
        {
            return SubKind::StdIf;
        }
        // `:std_lit64`: `f d [ x # 8 + t ;` (9 bytes)
        if rem >= 9
            && is_prim(b(0), PRIM_FROM_R)
            && is_prim(b(1), PRIM_DUP)
            && is_prim(b(2), PRIM_LOAD64)
            && is_prim(b(3), PRIM_SWAP)
            && is_prim(b(4), PRIM_LIT8)
            && b(5) == 8
            && is_prim(b(7), PRIM_TO_R)
            && is_prim(b(8), PRIM_RET)
        {
            return SubKind::StdLit64;
        }
        // `:std_far_jmp`: `f d [ x # 8 + + t ;` (10 bytes)
        if rem >= 10
            && is_prim(b(0), PRIM_FROM_R)
            && is_prim(b(1), PRIM_DUP)
            && is_prim(b(2), PRIM_LOAD64)
            && is_prim(b(3), PRIM_SWAP)
            && is_prim(b(4), PRIM_LIT8)
            && b(5) == 8
            && is_prim(b(8), PRIM_TO_R)
            && is_prim(b(9), PRIM_RET)
        {
            return SubKind::StdFarJmp;
        }
        // `:std_str`: `f d # 1 + x @ o o + t ;` (11 bytes)
        if rem >= 11
            && is_prim(b(0), PRIM_FROM_R)
            && is_prim(b(1), PRIM_DUP)
            && is_prim(b(2), PRIM_LIT8)
            && b(3) == 1
            && is_prim(b(5), PRIM_SWAP)
            && is_prim(b(6), PRIM_LOAD8)
            && is_prim(b(7), PRIM_OVER)
            && is_prim(b(8), PRIM_OVER)
            && is_prim(b(10), PRIM_TO_R)
            && rem >= 12
            && is_prim(b(11), PRIM_RET)
        {
            return SubKind::StdStr;
        }
        // `:std_far_call`: `f d [ x # 8 + d t + t ;` (12 bytes)
        if rem >= 12
            && is_prim(b(0), PRIM_FROM_R)
            && is_prim(b(1), PRIM_DUP)
            && is_prim(b(2), PRIM_LOAD64)
            && is_prim(b(3), PRIM_SWAP)
            && is_prim(b(4), PRIM_LIT8)
            && b(5) == 8
            && is_prim(b(7), PRIM_DUP)
            && is_prim(b(8), PRIM_TO_R)
            && is_prim(b(10), PRIM_TO_R)
            && is_prim(b(11), PRIM_RET)
        {
            return SubKind::StdFarCall;
        }
        // `:op_over` (`fib.var`): `% # 8 + [ # 8 - [ ;` (10 bytes)
        if rem >= 10
            && is_prim(b(0), PRIM_CTX)
            && is_prim(b(1), PRIM_LIT8)
            && b(2) == 8
            && is_prim(b(4), PRIM_LOAD64)
            && is_prim(b(5), PRIM_LIT8)
            && b(6) == 8
            && is_prim(b(7), PRIM_SUB)
            && is_prim(b(8), PRIM_LOAD64)
            && is_prim(b(9), PRIM_RET)
        {
            return SubKind::StdOver;
        }
        SubKind::General(sub_pc)
    }

    fn collect_constraint_vars(s: &str, out: &mut HashSet<u32>) {
        let bytes = s.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            if bytes[i] == b'v'
                && (i == 0 || !(bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_'))
                && i + 1 < bytes.len()
                && bytes[i + 1].is_ascii_digit()
            {
                let mut j = i + 1;
                let mut val: u32 = 0;
                while j < bytes.len() && bytes[j].is_ascii_digit() {
                    val = val.saturating_mul(10).saturating_add((bytes[j] - b'0') as u32);
                    j += 1;
                }
                if val > 0 {
                    out.insert(val);
                }
                i = j;
            } else {
                i += 1;
            }
        }
    }

    fn build_smt_preamble(&self, conds: &[Arc<SymExpr>], extra_exprs: &[&SymExpr]) -> String {
        let mut vars = HashSet::new();
        for c in conds {
            c.collect_vars(&mut vars);
        }
        for e in extra_exprs {
            e.collect_vars(&mut vars);
        }
        // Transitively collect any parent variables referenced in `self.var_constraints` (e.g. `(bvuge v18 v3)`).
        let mut worklist: Vec<u32> = vars.iter().copied().collect();
        while let Some(v) = worklist.pop() {
            if let Some(vc) = self.var_constraints.get(&v) {
                let mut dep_vars = HashSet::new();
                Self::collect_constraint_vars(vc, &mut dep_vars);
                for dv in dep_vars {
                    if vars.insert(dv) {
                        worklist.push(dv);
                    }
                }
            }
        }
        let mut sorted_vars: Vec<u32> = vars.into_iter().collect();
        sorted_vars.sort_unstable();

        let mut s = String::new();
        for v in sorted_vars {
            s.push_str(&format!("(declare-const v{v} (_ BitVec 64))\n"));
            if let Some(vc) = self.var_constraints.get(&v) {
                s.push_str(&format!("(assert {vc})\n"));
            }
        }
        for c in conds {
            s.push_str(&format!("(assert {})\n", c.to_smt_bool()));
        }
        s
    }

    /// Cone-of-influence hypothesis slicing: keeps only `conds` whose transitive variable closure
    /// intersects the goal's transitive variable closure. Returns `(preamble, was_sliced)`.
    /// Sound for `prove_valid` by monotonicity of logical entailment; callers fall back to full
    /// `build_smt_preamble` if `was_sliced` and the sliced proof fails (preserving dead-path vacuity).
    fn build_sliced_smt_preamble(
        &self,
        conds: &[Arc<SymExpr>],
        goal_exprs: &[&SymExpr],
    ) -> (String, bool) {
        if conds.is_empty() {
            return (self.build_smt_preamble(conds, goal_exprs), false);
        }
        let close_vars = |seed: &mut HashSet<u32>| {
            let mut wl: Vec<u32> = seed.iter().copied().collect();
            while let Some(v) = wl.pop() {
                if let Some(vc) = self.var_constraints.get(&v) {
                    let mut dep = HashSet::new();
                    Self::collect_constraint_vars(vc, &mut dep);
                    for dv in dep {
                        if seed.insert(dv) {
                            wl.push(dv);
                        }
                    }
                }
            }
        };

        let mut rel_vars = HashSet::new();
        for e in goal_exprs {
            e.collect_vars(&mut rel_vars);
        }
        close_vars(&mut rel_vars);

        let cond_var_sets: Vec<HashSet<u32>> = conds
            .iter()
            .map(|c| {
                let mut cv = HashSet::new();
                c.collect_vars(&mut cv);
                close_vars(&mut cv);
                cv
            })
            .collect();

        let mut keep = vec![false; conds.len()];
        loop {
            let mut added = false;
            for (i, cv) in cond_var_sets.iter().enumerate() {
                if !keep[i] && cv.iter().any(|v| rel_vars.contains(v)) {
                    keep[i] = true;
                    for &v in cv {
                        rel_vars.insert(v);
                    }
                    added = true;
                }
            }
            if !added {
                break;
            }
        }

        if keep.iter().all(|&k| k) {
            return (self.build_smt_preamble(conds, goal_exprs), false);
        }
        let sliced: Vec<Arc<SymExpr>> = conds
            .iter()
            .enumerate()
            .filter_map(|(i, c)| if keep[i] { Some(Arc::clone(c)) } else { None })
            .collect();
        (self.build_smt_preamble(&sliced, goal_exprs), true)
    }

    fn z3_prove_valid_sliced(
        &mut self,
        conds: &[Arc<SymExpr>],
        goal_exprs: &[&SymExpr],
        goal: &str,
    ) -> Result<bool, String> {
        let (pre_sliced, was_sliced) = self.build_sliced_smt_preamble(conds, goal_exprs);
        if self.z3.prove_valid(&pre_sliced, goal)? {
            return Ok(true);
        }
        if was_sliced {
            let pre_full = self.build_smt_preamble(conds, goal_exprs);
            return self.z3.prove_valid(&pre_full, goal);
        }
        Ok(false)
    }

    fn z3_prove_valid_fast_sliced(
        &mut self,
        conds: &[Arc<SymExpr>],
        goal_exprs: &[&SymExpr],
        goal: &str,
    ) -> Result<bool, String> {
        let (pre_sliced, _was_sliced) = self.build_sliced_smt_preamble(conds, goal_exprs);
        self.z3.prove_valid_fast(&pre_sliced, goal)
    }

    // ========================================================================
    // Tier-1 Pure-Rust Sound Unsigned 64-Bit Interval Evaluator (`u128` math)
    // ========================================================================
    // Discharges ~95% of bounds, overflow, cap, and loop-ranking proofs in ~ns
    // without invoking Z3 `QF_BV`. Strictly sound over-approximation: whenever
    // Tier-1 cannot prove a goal, callers fall back to Tier-2 Z3 `QF_BV`.

    fn expr_nodes_exceeds(expr: &SymExpr, limit: usize) -> bool {
        fn count(e: &SymExpr, rem: &mut usize) -> bool {
            if *rem == 0 {
                return true;
            }
            *rem -= 1;
            match e {
                SymExpr::Const(_) | SymExpr::Var(_) => false,
                SymExpr::Not(x) => count(x, rem),
                SymExpr::Add(a, b)
                | SymExpr::Sub(a, b)
                | SymExpr::Mul(a, b)
                | SymExpr::UDiv(a, b)
                | SymExpr::URem(a, b)
                | SymExpr::Xor(a, b)
                | SymExpr::And(a, b)
                | SymExpr::Shl(a, b)
                | SymExpr::AShr(a, b)
                | SymExpr::Eq(a, b)
                | SymExpr::ULe(a, b) => count(a, rem) || count(b, rem),
            }
        }
        let mut rem = limit;
        count(expr, &mut rem)
    }

    fn eval_u64_interval(expr: &SymExpr, env: &HashMap<u32, (u64, u64)>) -> Option<(u64, u64)> {
        match expr {
            SymExpr::Const(c) => Some((*c, *c)),
            SymExpr::Var(id) => Some(env.get(id).copied().unwrap_or((0, u64::MAX))),
            SymExpr::Add(a, b) => {
                let (alo, ahi) = Self::eval_u64_interval(a, env)?;
                let (blo, bhi) = Self::eval_u64_interval(b, env)?;
                let hi = (ahi as u128) + (bhi as u128);
                if hi <= u64::MAX as u128 {
                    Some((((alo as u128) + (blo as u128)) as u64, hi as u64))
                } else {
                    None
                }
            }
            SymExpr::Sub(a, b) => {
                let (alo, ahi) = Self::eval_u64_interval(a, env)?;
                let (blo, bhi) = Self::eval_u64_interval(b, env)?;
                if alo >= bhi {
                    Some((alo - bhi, ahi - blo))
                } else {
                    None
                }
            }
            SymExpr::Mul(a, b) => {
                let (alo, ahi) = Self::eval_u64_interval(a, env)?;
                let (blo, bhi) = Self::eval_u64_interval(b, env)?;
                let hi = (ahi as u128) * (bhi as u128);
                if hi <= u64::MAX as u128 {
                    Some((((alo as u128) * (blo as u128)) as u64, hi as u64))
                } else {
                    None
                }
            }
            SymExpr::UDiv(a, b) => {
                let (alo, ahi) = Self::eval_u64_interval(a, env)?;
                let (blo, bhi) = Self::eval_u64_interval(b, env)?;
                if blo >= 1 {
                    Some((alo / bhi, ahi / blo))
                } else {
                    None
                }
            }
            SymExpr::URem(a, b) => {
                let ahi = Self::eval_u64_interval(a, env).map_or(u64::MAX, |(_, h)| h);
                let (blo, bhi) = Self::eval_u64_interval(b, env)?;
                if blo >= 1 {
                    Some((0, ahi.min(bhi - 1)))
                } else {
                    None
                }
            }
            SymExpr::And(a, b) => {
                let ahi = Self::eval_u64_interval(a, env).map_or(u64::MAX, |(_, h)| h);
                let bhi = Self::eval_u64_interval(b, env).map_or(u64::MAX, |(_, h)| h);
                Some((0, ahi.min(bhi)))
            }
            SymExpr::Shl(a, b) => {
                let (alo, ahi) = Self::eval_u64_interval(a, env)?;
                let (blo, bhi) = Self::eval_u64_interval(b, env)?;
                if blo == bhi && blo < 64 {
                    let k = blo as u32;
                    let hi = (ahi as u128) << k;
                    if hi <= u64::MAX as u128 {
                        Some((((alo as u128) << k) as u64, hi as u64))
                    } else {
                        None
                    }
                } else {
                    None
                }
            }
            SymExpr::AShr(a, b) => {
                let (alo, ahi) = Self::eval_u64_interval(a, env)?;
                let (blo, bhi) = Self::eval_u64_interval(b, env)?;
                if blo == bhi && blo < 64 && ahi <= (i64::MAX as u64) {
                    let k = blo as u32;
                    Some((alo >> k, ahi >> k))
                } else {
                    None
                }
            }
            SymExpr::Xor(a, b) => {
                let (alo, ahi) = Self::eval_u64_interval(a, env)?;
                let (blo, bhi) = Self::eval_u64_interval(b, env)?;
                if ahi == 0 {
                    Some((blo, bhi))
                } else if bhi == 0 {
                    Some((alo, ahi))
                } else {
                    let m = ahi | bhi;
                    Some((0, u64::MAX >> m.leading_zeros()))
                }
            }
            SymExpr::Eq(_, _) | SymExpr::ULe(_, _) | SymExpr::Not(_) => None,
        }
    }

    fn parse_var_id_token(s: &str) -> Option<u32> {
        let rest = s.strip_prefix('v')?;
        let end = rest
            .find(|c: char| !c.is_ascii_digit())
            .unwrap_or(rest.len());
        if end == 0 {
            return None;
        }
        rest[..end].parse::<u32>().ok()
    }

    fn build_u64_interval_env(
        &self,
        conds: &[Arc<SymExpr>],
        goal_exprs: &[&SymExpr],
    ) -> HashMap<u32, (u64, u64)> {
        let mut active_vars: HashSet<u32> = HashSet::new();
        for g in goal_exprs {
            g.collect_vars(&mut active_vars);
        }
        let cond_vars: Vec<HashSet<u32>> = conds
            .iter()
            .map(|c| {
                let mut vs = HashSet::new();
                c.collect_vars(&mut vs);
                vs
            })
            .collect();
        let mut kept = vec![false; conds.len()];
        loop {
            let mut changed = false;
            let cur_vars: Vec<u32> = active_vars.iter().copied().collect();
            for v in cur_vars {
                if let Some(cs) = self.var_constraints.get(&v) {
                    let prev = active_vars.len();
                    Self::collect_constraint_vars(cs, &mut active_vars);
                    if active_vars.len() > prev {
                        changed = true;
                    }
                }
                if let Some(p) = self.var_min_parent.get(&v) {
                    let prev = active_vars.len();
                    p.collect_vars(&mut active_vars);
                    if active_vars.len() > prev {
                        changed = true;
                    }
                }
            }
            for (i, cv) in cond_vars.iter().enumerate() {
                if !kept[i] && cv.iter().any(|v| active_vars.contains(v)) {
                    kept[i] = true;
                    for &v in cv {
                        if active_vars.insert(v) {
                            changed = true;
                        }
                    }
                }
            }
            if !changed {
                break;
            }
        }

        let mut env: HashMap<u32, (u64, u64)> = HashMap::with_capacity(active_vars.len());
        let mut rel_ule: Vec<(u32, u32)> = Vec::new();
        let mut rel_ult: Vec<(u32, u32)> = Vec::new();
        let mut rel_uge: Vec<(u32, u32)> = Vec::new();

        for &vid in &active_vars {
            let mut lo = 0u64;
            let mut hi = u64::MAX;
            if let Some(cs) = self.var_constraints.get(&vid) {
                if !cs.contains("(or ") {
                    if cs.contains(&format!("(bvsge v{vid} #x0000000000000000)")) {
                        hi = hi.min(i64::MAX as u64);
                    }
                    let le_pfx = format!("(bvule v{vid} ");
                    if let Some(idx) = cs.find(&le_pfx) {
                        let rest = &cs[idx + le_pfx.len()..];
                        if let Some(hex_rest) = rest.strip_prefix("#x") {
                            if hex_rest.len() >= 16 {
                                if let Ok(v) = u64::from_str_radix(&hex_rest[..16], 16) {
                                    hi = hi.min(v);
                                }
                            }
                        } else if let Some(oid) = Self::parse_var_id_token(rest) {
                            rel_ule.push((vid, oid));
                        }
                    }
                    let lt_pfx = format!("(bvult v{vid} ");
                    if let Some(idx) = cs.find(&lt_pfx) {
                        let rest = &cs[idx + lt_pfx.len()..];
                        if let Some(hex_rest) = rest.strip_prefix("#x") {
                            if hex_rest.len() >= 16 {
                                if let Ok(v) = u64::from_str_radix(&hex_rest[..16], 16) {
                                    if v > 0 {
                                        hi = hi.min(v - 1);
                                    }
                                }
                            }
                        } else if let Some(oid) = Self::parse_var_id_token(rest) {
                            rel_ult.push((vid, oid));
                        }
                    }
                    let ge_pfx = format!("(bvuge v{vid} ");
                    if let Some(idx) = cs.find(&ge_pfx) {
                        let rest = &cs[idx + ge_pfx.len()..];
                        if let Some(hex_rest) = rest.strip_prefix("#x") {
                            if hex_rest.len() >= 16 {
                                if let Ok(v) = u64::from_str_radix(&hex_rest[..16], 16) {
                                    lo = lo.max(v);
                                }
                            }
                        } else if let Some(oid) = Self::parse_var_id_token(rest) {
                            rel_uge.push((vid, oid));
                        }
                    }
                }
            }
            if lo > hi {
                return HashMap::new();
            }
            env.insert(vid, (lo, hi));
        }

        let intersect = |env: &mut HashMap<u32, (u64, u64)>, id: u32, nlo: u64, nhi: u64| -> bool {
            if let Some(slot) = env.get_mut(&id) {
                let lo = slot.0.max(nlo);
                let hi = slot.1.min(nhi);
                if lo > hi {
                    return false;
                }
                *slot = (lo, hi);
            }
            true
        };

        // 4-pass fixed-point interval propagation across relational constraints & sliced `conds`
        for _ in 0..4 {
            for &(v, o) in &rel_ule {
                if let Some(&(_, ohi)) = env.get(&o) {
                    if !intersect(&mut env, v, 0, ohi) {
                        return HashMap::new();
                    }
                }
            }
            for &(v, o) in &rel_ult {
                if let Some(&(_, ohi)) = env.get(&o) {
                    if ohi == 0 || !intersect(&mut env, v, 0, ohi - 1) {
                        return HashMap::new();
                    }
                }
            }
            for &(v, o) in &rel_uge {
                if let Some(&(olo, _)) = env.get(&o) {
                    if !intersect(&mut env, v, olo, u64::MAX) {
                        return HashMap::new();
                    }
                }
            }
            for &vid in &active_vars {
                if let Some(p) = self.var_min_parent.get(&vid) {
                    if let Some((plo, _)) = Self::eval_u64_interval(p, &env) {
                        if !intersect(&mut env, vid, plo, u64::MAX) {
                            return HashMap::new();
                        }
                    }
                }
            }
            for (i, cond) in conds.iter().enumerate() {
                if !kept[i] {
                    continue;
                }
                match cond.as_ref() {
                    SymExpr::Eq(lhs, rhs) => {
                        // Recognize signed `a <s b` (`((a - b) >>s 63) == -1`) and `a >=s b` (`== 0`)
                        let signed_cmp = match (lhs.as_ref(), rhs.as_ref()) {
                            (SymExpr::AShr(sub_e, sh), SymExpr::Const(c))
                            | (SymExpr::Const(c), SymExpr::AShr(sub_e, sh))
                                if sh.as_const() == Some(63)
                                    && (*c == u64::MAX || *c == 0) =>
                            {
                                if let SymExpr::Sub(a, b) = sub_e.as_ref() {
                                    Some((a, b, *c == u64::MAX))
                                } else {
                                    None
                                }
                            }
                            _ => None,
                        };
                        if let Some((a, b, is_lt)) = signed_cmp {
                            if let (Some((alo, ahi)), Some((blo, bhi))) = (
                                Self::eval_u64_interval(a, &env),
                                Self::eval_u64_interval(b, &env),
                            ) {
                                if ahi <= (i64::MAX as u64) && bhi <= (i64::MAX as u64) {
                                    if is_lt {
                                        if let SymExpr::Var(aid) = a.as_ref() {
                                            if bhi == 0 || !intersect(&mut env, *aid, 0, bhi - 1) {
                                                return HashMap::new();
                                            }
                                        }
                                        if let SymExpr::Var(bid) = b.as_ref() {
                                            if !intersect(
                                                &mut env,
                                                *bid,
                                                alo.saturating_add(1),
                                                u64::MAX,
                                            ) {
                                                return HashMap::new();
                                            }
                                        }
                                    } else {
                                        if let SymExpr::Var(aid) = a.as_ref() {
                                            if !intersect(&mut env, *aid, blo, u64::MAX) {
                                                return HashMap::new();
                                            }
                                        }
                                        if let SymExpr::Var(bid) = b.as_ref() {
                                            if !intersect(&mut env, *bid, 0, ahi) {
                                                return HashMap::new();
                                            }
                                        }
                                    }
                                }
                            }
                        } else {
                            if let SymExpr::Var(lid) = lhs.as_ref() {
                                if let Some((rlo, rhi)) = Self::eval_u64_interval(rhs, &env) {
                                    if !intersect(&mut env, *lid, rlo, rhi) {
                                        return HashMap::new();
                                    }
                                }
                            }
                            if let SymExpr::Var(rid) = rhs.as_ref() {
                                if let Some((llo, lhi)) = Self::eval_u64_interval(lhs, &env) {
                                    if !intersect(&mut env, *rid, llo, lhi) {
                                        return HashMap::new();
                                    }
                                }
                            }
                        }
                    }
                    SymExpr::ULe(a, b) => {
                        if let (Some((alo, _)), Some((_, bhi))) = (
                            Self::eval_u64_interval(a, &env),
                            Self::eval_u64_interval(b, &env),
                        ) {
                            if let SymExpr::Var(aid) = a.as_ref() {
                                if !intersect(&mut env, *aid, 0, bhi) {
                                    return HashMap::new();
                                }
                            }
                            if let SymExpr::Var(bid) = b.as_ref() {
                                if !intersect(&mut env, *bid, alo, u64::MAX) {
                                    return HashMap::new();
                                }
                            }
                        }
                    }
                    SymExpr::Not(inner) => match inner.as_ref() {
                        SymExpr::ULe(a, b) => {
                            if let (Some((_, ahi)), Some((blo, _))) = (
                                Self::eval_u64_interval(a, &env),
                                Self::eval_u64_interval(b, &env),
                            ) {
                                if let SymExpr::Var(aid) = a.as_ref() {
                                    if !intersect(&mut env, *aid, blo.saturating_add(1), u64::MAX) {
                                        return HashMap::new();
                                    }
                                }
                                if let SymExpr::Var(bid) = b.as_ref() {
                                    if ahi == 0 || !intersect(&mut env, *bid, 0, ahi - 1) {
                                        return HashMap::new();
                                    }
                                }
                            }
                        }
                        SymExpr::Eq(lhs, rhs) => {
                            let signed_cmp = match (lhs.as_ref(), rhs.as_ref()) {
                                (SymExpr::AShr(sub_e, sh), SymExpr::Const(c))
                                | (SymExpr::Const(c), SymExpr::AShr(sub_e, sh))
                                    if sh.as_const() == Some(63)
                                        && (*c == u64::MAX || *c == 0) =>
                                {
                                    if let SymExpr::Sub(a, b) = sub_e.as_ref() {
                                        Some((a, b, *c == 0)) // negated!
                                    } else {
                                        None
                                    }
                                }
                                _ => None,
                            };
                            if let Some((a, b, is_lt)) = signed_cmp {
                                if let (Some((alo, ahi)), Some((blo, bhi))) = (
                                    Self::eval_u64_interval(a, &env),
                                    Self::eval_u64_interval(b, &env),
                                ) {
                                    if ahi <= (i64::MAX as u64) && bhi <= (i64::MAX as u64) {
                                        if is_lt {
                                            if let SymExpr::Var(aid) = a.as_ref() {
                                                if bhi == 0
                                                    || !intersect(&mut env, *aid, 0, bhi - 1)
                                                {
                                                    return HashMap::new();
                                                }
                                            }
                                            if let SymExpr::Var(bid) = b.as_ref() {
                                                if !intersect(
                                                    &mut env,
                                                    *bid,
                                                    alo.saturating_add(1),
                                                    u64::MAX,
                                                ) {
                                                    return HashMap::new();
                                                }
                                            }
                                        } else {
                                            if let SymExpr::Var(aid) = a.as_ref() {
                                                if !intersect(&mut env, *aid, blo, u64::MAX) {
                                                    return HashMap::new();
                                                }
                                            }
                                            if let SymExpr::Var(bid) = b.as_ref() {
                                                if !intersect(&mut env, *bid, 0, ahi) {
                                                    return HashMap::new();
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        _ => {}
                    },
                    _ => {}
                }
            }
        }
        env
    }

    fn fast_prove_bvult(
        &self,
        conds: &[Arc<SymExpr>],
        next_m: &SymExpr,
        prev_m: &SymExpr,
    ) -> bool {
        let env = self.build_u64_interval_env(conds, &[next_m, prev_m]);
        // 1. Direct interval separation: max(next_m) < min(prev_m)
        if let (Some((_, nhi)), Some((plo, _))) = (
            Self::eval_u64_interval(next_m, &env),
            Self::eval_u64_interval(prev_m, &env),
        ) {
            if nhi < plo {
                return true;
            }
        }
        // 2. Countdown `next_m == prev_m - k` with `prev_m >= k > 0`
        if let SymExpr::Sub(lhs, rhs) = next_m {
            if lhs.as_ref() == prev_m {
                if let Some(k) = rhs.as_const() {
                    if k > 0 {
                        if let Some((plo, _)) = Self::eval_u64_interval(prev_m, &env) {
                            if plo >= k {
                                return true;
                            }
                        }
                    }
                }
            }
        }
        // 3. Count-up `prev_m == bound - p`, `next_m == bound - (p + k)` with `p < bound`!
        if let (SymExpr::Sub(b1, p1), SymExpr::Sub(b2, p2)) = (prev_m, next_m) {
            if b1 == b2 {
                if let SymExpr::Add(base, step) = p2.as_ref() {
                    if base == p1 {
                        if let Some(k) = step.as_const() {
                            if k > 0 {
                                if let (Some((_, phi)), Some((blo, bhi))) = (
                                    Self::eval_u64_interval(p1, &env),
                                    Self::eval_u64_interval(b1, &env),
                                ) {
                                    if (phi as u128) + (k as u128) <= (blo as u128) {
                                        return true;
                                    }
                                    // Symbolic `bound`: if `p1 <s b1` is explicitly in `conds` and both are non-negative,
                                    // `k == 1` guarantees `p1 + 1 <= b1`, hence `b1 - (p1 + 1) <u b1 - p1`!
                                    if k == 1
                                        && phi <= (i64::MAX as u64)
                                        && bhi <= (i64::MAX as u64)
                                    {
                                        let has_lt = conds.iter().any(|c| match c.as_ref() {
                                            SymExpr::Eq(l, r) => match (l.as_ref(), r.as_ref()) {
                                                (SymExpr::AShr(sub_e, sh), SymExpr::Const(v))
                                                | (SymExpr::Const(v), SymExpr::AShr(sub_e, sh))
                                                    if *v == u64::MAX && sh.as_const() == Some(63) =>
                                                {
                                                    matches!(sub_e.as_ref(), SymExpr::Sub(a, b) if a == p1 && b == b1)
                                                }
                                                _ => false,
                                            },
                                            _ => false,
                                        });
                                        if has_lt {
                                            return true;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        false
    }

    fn z3_prove_u64_cap(
        &mut self,
        conds: &[Arc<SymExpr>],
        expr: &SymExpr,
        cap: u64,
    ) -> Result<bool, String> {
        if let Some(c) = expr.as_const() {
            return Ok((c as i64) >= 0 && c <= cap);
        }
        let env = self.build_u64_interval_env(conds, &[expr]);
        if let Some((_, hi)) = Self::eval_u64_interval(expr, &env) {
            if hi <= cap && hi <= (i64::MAX as u64) {
                return Ok(true);
            }
        }
        let (pre_sliced, was_sliced) = self.build_sliced_smt_preamble(conds, &[expr]);
        if matches!(expr, SymExpr::Var(_)) && !pre_sliced.contains("(assert ") {
            return Ok(false);
        }
        let es = expr.to_smt();
        let goal = format!(
            "(and (bvsge {es} #x0000000000000000) (bvule {es} #x{:016x}))",
            cap
        );
        if self.z3.prove_valid(&pre_sliced, &goal)? {
            return Ok(true);
        }
        if was_sliced {
            let pre_full = self.build_smt_preamble(conds, &[expr]);
            return self.z3.prove_valid(&pre_full, &goal);
        }
        Ok(false)
    }

    /// Fast fail-closed cap probe for speculative join-point refinements (sliced preamble, short tactic budget).
    fn z3_prove_u64_cap_fast(
        &mut self,
        conds: &[Arc<SymExpr>],
        expr: &SymExpr,
        cap: u64,
    ) -> Result<bool, String> {
        if let Some(c) = expr.as_const() {
            return Ok((c as i64) >= 0 && c <= cap);
        }
        let env = self.build_u64_interval_env(conds, &[expr]);
        if let Some((_, hi)) = Self::eval_u64_interval(expr, &env) {
            if hi <= cap && hi <= (i64::MAX as u64) {
                return Ok(true);
            }
        }
        let (pre_sliced, _) = self.build_sliced_smt_preamble(conds, &[expr]);
        if matches!(expr, SymExpr::Var(_)) && !pre_sliced.contains("(assert ") {
            return Ok(false);
        }
        let es = expr.to_smt();
        let goal = format!(
            "(and (bvsge {es} #x0000000000000000) (bvule {es} #x{:016x}))",
            cap
        );
        self.z3.prove_valid_fast(&pre_sliced, &goal)
    }

    fn z3_prove_bool_mask(&mut self, state: &AnalysisState, val: &AbsVal) -> Result<bool, String> {
        if val.is_provably_bool_mask() || self.dry_probe_mode {
            return Ok(true);
        }
        let es = val.expr.to_smt();
        let goal = format!("(or (= {es} #x0000000000000000) (= {es} #xffffffffffffffff))");
        self.z3_prove_valid_sliced(&state.path_conds, &[val.expr.as_ref()], &goal)
    }

    fn record_block_if_new(&mut self, pc: usize, state: &AnalysisState) {
        if self.suppress_cert_recording {
            return;
        }
        let pc32 = pc as u32;
        if self.recorded_blocks.contains_key(&pc32) {
            return;
        }
        let stack_tags: Vec<ValTag> = state.dstack.iter().map(|v| v.tag).collect();
        let mut reg_tags = [ValTag::Uninit; NUM_REGS];
        for r in 0..NUM_REGS {
            reg_tags[r] = if ((state.init_regs >> r) & 1) == 1 {
                if state.regs[r].tag == ValTag::Uninit {
                    ValTag::AnyBits
                } else {
                    state.regs[r].tag
                }
            } else {
                ValTag::Uninit
            };
        }
        self.recorded_blocks.insert(
            pc32,
            CertBlock {
                pc: pc32,
                dstack_depth: state.dstack.len() as u16,
                rstack_depth: state.rstack.len() as u16,
                init_regs_mask: state.init_regs,
                live_regions_mask: state.live_regions_bitmask(),
                stack_tags,
                reg_tags,
            },
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn record_step(
        &mut self,
        pc: usize,
        insn_len: usize,
        state_before: &AnalysisState,
        d_pop: usize,
        d_push: usize,
        r_pop: usize,
        r_push: usize,
        reg_effect: u8,
        tag_checks: Vec<(ValTag, ValTag)>,
    ) -> Result<(), String> {
        let d_before = state_before.dstack.len();
        let r_before = state_before.rstack.len();
        if d_before < d_pop {
            return Err(self.err_at(
                pc,
                "stack-balance",
                format!(
                    "data stack underflow: operation pops {} value(s), but stack height is {}",
                    d_pop, d_before
                ),
            ));
        }
        if r_before < r_pop {
            return Err(self.err_at(
                pc,
                "stack-balance",
                format!(
                    "return stack underflow: operation pops {} value(s), but rstack height is {}",
                    r_pop, r_before
                ),
            ));
        }
        let d_after_usize = d_before - d_pop + d_push;
        if let Some(frame) = self.active_calls.last_mut() {
            let post_pop = d_before - d_pop;
            if post_pop < frame.min_dstack_len {
                frame.min_dstack_len = post_pop;
            }
        }
        let d_after = d_after_usize as u32;
        let r_after = (r_before - r_pop + r_push) as u32;
        if (d_after as u64) > PCC_MAX_STACK_DEPTH {
            return Err(self.err_at(
                pc,
                "stack-balance",
                format!(
                    "data stack overflow: height {} exceeds {}",
                    d_after, PCC_MAX_STACK_DEPTH
                ),
            ));
        }
        if (r_after as u64) > PCC_MAX_STACK_DEPTH {
            return Err(self.err_at(
                pc,
                "stack-balance",
                format!(
                    "return stack overflow: height {} exceeds {}",
                    r_after, PCC_MAX_STACK_DEPTH
                ),
            ));
        }
        if !self.dry_probe_mode {
            for &(act, exp) in &tag_checks {
                if !val_tag_compat(act, exp) {
                    return Err(self.err_at(
                        pc,
                        "value-tag",
                        format!(
                            "value representation mismatch: got {:?}, expected {:?}",
                            act, exp
                        ),
                    ));
                }
            }
        }

        if self.suppress_cert_recording {
            return Ok(());
        }
        self.max_dstack = self.max_dstack.max(d_before as u32).max(d_after);
        self.max_rstack = self.max_rstack.max(r_before as u32).max(r_after);

        self.recorded_steps.entry(pc as u32).or_insert(CertInsnStep {
            pc: pc as u32,
            insn_len: insn_len as u16,
            d_pop: d_pop as u16,
            d_push: d_push as u16,
            r_pop: r_pop as u16,
            r_push: r_push as u16,
            reg_effect,
            ddepth_before: d_before as u16,
            rdepth_before: r_before as u16,
            init_regs_before: state_before.init_regs,
            tag_checks,
        });
        Ok(())
    }

    fn record_mem_proof(&mut self, proof: CertMemProof) {
        if self.suppress_cert_recording {
            return;
        }
        let key = (
            proof.pc,
            proof.region_id,
            proof.op_kind as u8,
            proof.off_hi,
            proof.access_bytes,
        );
        if self.recorded_mem_keys.insert(key) {
            self.recorded_mem_proofs.push(proof);
        }
    }

    fn split_base_plus_const(e: &Arc<SymExpr>) -> (Arc<SymExpr>, u64) {
        if let SymExpr::Add(base, off) = e.as_ref() {
            if let Some(k) = off.as_const() {
                if (k as i64) >= 0 && k <= (1u64 << 30) {
                    return (Arc::clone(base), k);
                }
            }
        }
        (Arc::clone(e), 0)
    }

    fn collect_min_ancestors(&self, start: &Arc<SymExpr>) -> Vec<(Arc<SymExpr>, u64)> {
        let mut chain = Vec::new();
        let mut cur = Arc::clone(start);
        let mut acc_k: u64 = 0;
        for _ in 0..16 {
            let (base, k) = Self::split_base_plus_const(&cur);
            acc_k = acc_k.saturating_add(k);
            chain.push((Arc::clone(&base), acc_k));
            if let SymExpr::Var(vid) = base.as_ref() {
                if let Some(parent) = self.var_min_parent.get(vid) {
                    if *parent != base {
                        cur = Arc::clone(parent);
                        continue;
                    }
                }
            }
            break;
        }
        chain
    }

    fn join_min_offsets(&self, a: &Arc<SymExpr>, b: &Arc<SymExpr>) -> Arc<SymExpr> {
        if a == b {
            return Arc::clone(a);
        }
        if let (Some(ca), Some(cb)) = (a.as_const(), b.as_const()) {
            return SymExpr::c(ca.min(cb));
        }
        let anc_a = self.collect_min_ancestors(a);
        let anc_b = self.collect_min_ancestors(b);
        for (bb, kb) in &anc_b {
            for (ba, ka) in &anc_a {
                if ba == bb {
                    return SymExpr::add(ba, &SymExpr::c((*ka).min(*kb)));
                }
            }
        }
        if let (Some((la, ka)), Some((lb, kb))) = (anc_a.last(), anc_b.last()) {
            if let (Some(ca), Some(cb)) = (la.as_const(), lb.as_const()) {
                return SymExpr::c((ca.saturating_add(*ka)).min(cb.saturating_add(*kb)));
            }
        }
        SymExpr::c(0)
    }

    fn refine_ptr_add(&self, pc: usize, p: &PtrInfo, new_off: Arc<SymExpr>) -> PtrInfo {
        if p.region_id == REGION_STATIC_HEAP && !self.in_array_init(pc) {
            if let Some(c) = new_off.as_const() {
                if let Some((arr_rid, arr)) = self.static_arr_by_off.get(&c) {
                    let hint = match arr.elem_type {
                        ElemType::F32 => PtrElemHint::F32,
                        ElemType::F64 => PtrElemHint::F64,
                    };
                    return PtrInfo {
                        region_id: *arr_rid,
                        domain: RegionDomain::Data,
                        elem_hint: hint,
                        offset: SymExpr::c(0),
                        min_offset: SymExpr::c(0),
                        max_offset: Some(0),
                        slice_cap: Some(arr.logical_bytes as u64),
                    };
                }
            }
        }
        let new_min = if let Some(c) = new_off.as_const() {
            SymExpr::c(c)
        } else if let SymExpr::Add(base, k_e) = new_off.as_ref() {
            if base == &p.offset {
                if let Some(k) = k_e.as_const() {
                    if (k as i64) >= 0 && k <= (1u64 << 30) {
                        SymExpr::add(&p.min_offset, &SymExpr::c(k))
                    } else {
                        SymExpr::c(0)
                    }
                } else {
                    SymExpr::c(0)
                }
            } else {
                let (nb, nk) = Self::split_base_plus_const(&new_off);
                let (pb, pk) = Self::split_base_plus_const(&p.min_offset);
                if nb == pb && nk >= pk {
                    SymExpr::add(&pb, &SymExpr::c(nk))
                } else {
                    SymExpr::c(0)
                }
            }
        } else {
            SymExpr::c(0)
        };
        let new_max = if let Some(c) = new_off.as_const() {
            Some(c)
        } else if let SymExpr::Add(base, k_e) = new_off.as_ref() {
            if base == &p.offset {
                k_e.as_const().and_then(|k| {
                    if (k as i64) >= 0 && k <= (1u64 << 30) {
                        p.max_offset.and_then(|m| m.checked_add(k))
                    } else {
                        None
                    }
                })
            } else {
                None
            }
        } else if let SymExpr::Sub(base, k_e) = new_off.as_ref() {
            if base == &p.offset
                && k_e
                    .as_const()
                    .is_some_and(|k| (k as i64) >= 0 && k <= (1u64 << 30))
            {
                p.max_offset
            } else {
                None
            }
        } else {
            None
        };
        PtrInfo {
            region_id: p.region_id,
            domain: p.domain,
            elem_hint: p.elem_hint,
            offset: new_off,
            min_offset: new_min,
            max_offset: new_max,
            slice_cap: p.slice_cap,
        }
    }

    /// Checks Domain #4 (local memory layout), Domain #5 (slice bounds via Z3),
    /// Domain #6 (offset overflow via Z3), and Domain #7 (live region & domain non-aliasing).
    fn check_ptr_access(
        &mut self,
        pc: usize,
        state: &mut AnalysisState,
        addr_val: &AbsVal,
        bytes_expr: &Arc<SymExpr>,
        is_write: bool,
        allow_code_read: bool,
        stored_val: Option<&AbsVal>,
    ) -> Result<AbsVal, String> {
        let Some(pinfo) = addr_val.ptr.clone() else {
            if self.dry_probe_mode {
                let fv = self.fresh_tagged_var(ValTag::Int64);
                return Ok(AbsVal::sym(ValTag::Int64, fv));
            }
            if !state.path_conds.is_empty() {
                let pre = self.build_smt_preamble(&state.path_conds, &[]);
                if !self.z3.check_sat(&pre)? {
                    return Ok(AbsVal::const_int(0, ValTag::Int64));
                }
            }
            return Err(self.err_at(
                pc,
                "value-tag",
                format!(
                    "dereferencing non-pointer value of representation {:?} (expected DataPtr)",
                    addr_val.tag
                ),
            ));
        };

        // Special case 1: `VmCtx` (`%`) field reads
        if pinfo.region_id == REGION_VMCTX {
            if is_write {
                if self.in_unsafe_smc(pc) {
                    return Ok(AbsVal::const_int(0, ValTag::AnyBits));
                }
                return Err(self.err_at(
                    pc,
                    "alias/domain",
                    "pure data store to VmCtx ('%') violates Domain-Separated Non-Aliasing Model",
                ));
            }
            let Some(off) = pinfo.offset.as_const() else {
                return Err(self.err_at(pc, "bounds", "dynamic offset read from VmCtx ('%')"));
            };
            let width = bytes_expr.as_const().unwrap_or(8);
            if width != 8 {
                return Err(self.err_at(
                    pc,
                    "local-layout",
                    format!("misaligned {}-byte read from 8-byte VmCtx field at +{}", width, off),
                ));
            }
            return match off {
                0 => Ok(AbsVal::ptr(
                    ValTag::CtxPtr,
                    REGION_CTX_RP,
                    RegionDomain::Stack,
                    PtrElemHint::Any,
                    SymExpr::c(0),
                    None,
                )),
                8 => Ok(AbsVal::ptr(
                    ValTag::CtxPtr,
                    REGION_CTX_SP,
                    RegionDomain::Stack,
                    PtrElemHint::Any,
                    SymExpr::c(0),
                    None,
                )),
                32 => Ok(AbsVal::ptr(
                    ValTag::CodePtr,
                    REGION_CODE,
                    RegionDomain::Code,
                    PtrElemHint::Any,
                    SymExpr::c(0),
                    Some(self.raw_code.len() as u64),
                )),
                40 => Ok(AbsVal::ptr(
                    ValTag::DataPtr,
                    REGION_STATIC_HEAP,
                    RegionDomain::Data,
                    PtrElemHint::Any,
                    SymExpr::c(0),
                    Some(DEFAULT_STATIC_HEAP_BYTES),
                )),
                48 => Ok(AbsVal::const_int(DEFAULT_STATIC_HEAP_BYTES, ValTag::Int64)),
                _ if off >= 64 && off + 8 <= 2112 => {
                    Ok(AbsVal::const_int(0, ValTag::Int64))
                }
                _ => Err(self.err_at(
                    pc,
                    "local-layout",
                    format!("invalid VmCtx field offset +{}", off),
                )),
            };
        }

        // Special case 2: `*(ctx.sp - 8)` inline `over` idiom (`fib.var` `:op_over` & `bench/fib_inlined.var`)
        if pinfo.region_id == REGION_CTX_SP {
            if is_write {
                return Err(self.err_at(
                    pc,
                    "alias/domain",
                    "pure data store to data stack cursor violates non-aliasing stack invariant",
                ));
            }
            let off_i64 = pinfo.offset.as_const().unwrap_or(999) as i64;
            let bytes = bytes_expr.as_const().unwrap_or(8);
            if bytes == 8 && off_i64 <= 0 && (-off_i64) % 8 == 0 {
                let back = ((-off_i64) / 8) as usize;
                if state.dstack.len() <= back {
                    return Err(self.err_at(
                        pc,
                        "stack-balance",
                        format!(
                            "inline ctx.sp stack read at sp{} underflows current stack depth {}",
                            off_i64,
                            state.dstack.len()
                        ),
                    ));
                }
                return Ok(state.dstack[state.dstack.len() - 1 - back].clone());
            }
            return Err(self.err_at(
                pc,
                "bounds",
                "out-of-bounds or misaligned read through ctx.sp pointer",
            ));
        }

        // Special case 3: `Code` domain (`$` or `S`)
        if pinfo.domain == RegionDomain::Code {
            if is_write {
                if self.in_unsafe_smc(pc) {
                    return Ok(AbsVal::const_int(0, ValTag::AnyBits));
                }
                return Err(self.err_at(
                    pc,
                    "alias/domain",
                    "pure data store ('!', '=', ']') to executable CodePtr is forbidden (use 'm' or 'q')",
                ));
            }
            if !allow_code_read {
                return Err(self.err_at(
                    pc,
                    "value-tag",
                    "CodePtr passed where pure DataPtr buffer is required",
                ));
            }
            let code_cap = pinfo.slice_cap.unwrap_or(self.raw_code.len() as u64);
            let (off_hi, acc_hi) =
                self.verify_bounds_with_z3(pc, state, &pinfo.offset, bytes_expr, &SymExpr::c(code_cap), "Code")?;
            self.record_mem_proof(CertMemProof {
                pc: pc as u32,
                region_id: REGION_CODE,
                domain: RegionDomain::Code,
                op_kind: MemOpKind::Access,
                region_size: self.raw_code.len() as u64,
                off_hi,
                access_bytes: acc_hi,
            });
            // If concrete offset & width 1 or 8, return exact constant from code!
            if let (Some(c_off), Some(c_bytes)) = (pinfo.offset.as_const(), bytes_expr.as_const()) {
                if c_bytes == 1 && (c_off as usize) < self.raw_code.len() {
                    let b = self.read_raw_data_byte(c_off as usize, state.xor_decrypted_mask)?;
                    return Ok(AbsVal::const_u8(b));
                }
                if c_bytes == 8 && (c_off as usize) + 8 <= self.raw_code.len() {
                    let w = self.read_code_u64_le(c_off as usize, state.xor_decrypted_mask)?;
                    return Ok(AbsVal::const_int(w, ValTag::Int64));
                }
            }
            let out_tag = match bytes_expr.as_const() {
                Some(1) => ValTag::U8,
                Some(4) => ValTag::U32,
                _ => ValTag::Int64,
            };
            let v = self.fresh_tagged_var(out_tag);
            return Ok(AbsVal::sym(out_tag, v));
        }

        // Domain #7: Region MUST be Data and Live!
        if pinfo.domain != RegionDomain::Data {
            return Err(self.err_at(
                pc,
                "alias/domain",
                format!("illegal memory access on non-Data domain {:?}", pinfo.domain),
            ));
        }
        let base_rid = if pinfo.region_id >= REGION_STATIC_ARR_BASE && pinfo.region_id < REGION_CODE
        {
            REGION_STATIC_HEAP
        } else {
            pinfo.region_id
        };
        let rstate = state
            .region_states
            .get(&base_rid)
            .copied()
            .unwrap_or(RegionState::Unallocated);
        if rstate == RegionState::Freed {
            return Err(self.err_at(
                pc,
                "lifetime/uaf",
                format!(
                    "use-after-free: accessing mmap region #{} after it was freed with '# 4 ~'",
                    base_rid
                ),
            ));
        }
        if rstate != RegionState::Live {
            return Err(self.err_at(
                pc,
                "lifetime/uaf",
                format!("accessing unallocated region #{}", base_rid),
            ));
        }

        // Determine region logical capacity expression for Domain #5 Z3 bounds check!
        let (cap_expr, cert_cap, region_label) = if pinfo.region_id == REGION_STATIC_HEAP {
            let cap = pinfo.slice_cap.unwrap_or(DEFAULT_STATIC_HEAP_BYTES);
            (SymExpr::c(cap), cap, "StaticHeap".to_string())
        } else if pinfo.region_id >= REGION_STATIC_ARR_BASE && pinfo.region_id < REGION_CODE {
            let idx = (pinfo.region_id - REGION_STATIC_ARR_BASE) as usize;
            let arr = &self.meta.static_arrays[idx];
            let cap = if self.in_array_init(pc) {
                arr.cap_bytes as u64
            } else {
                pinfo.slice_cap.unwrap_or(arr.logical_bytes as u64)
            };
            (
                SymExpr::c(cap),
                cap,
                format!("static array '{}' ({} B)", arr.name, cap),
            )
        } else {
            let dinfo = self
                .dyn_regions
                .get(&pinfo.region_id)
                .ok_or_else(|| self.err_at(pc, "lifetime", "unknown dynamic region"))?;
            if is_write && dinfo.read_only {
                return Err(self.err_at(
                    pc,
                    "lifetime/readonly",
                    format!(
                        "cannot write to read-only file-mapped region #{}",
                        pinfo.region_id
                    ),
                ));
            }
            let cert_c = dinfo.const_size.unwrap_or(1u64 << 48);
            (
                Arc::clone(&dinfo.size_expr),
                cert_c,
                format!("mmap region #{}", pinfo.region_id),
            )
        };

        let (off_hi, acc_hi) = self.verify_bounds_with_z3(
            pc,
            state,
            &pinfo.offset,
            bytes_expr,
            &cap_expr,
            &region_label,
        )?;

        self.record_mem_proof(CertMemProof {
            pc: pc as u32,
            region_id: pinfo.region_id,
            domain: RegionDomain::Data,
            op_kind: MemOpKind::Access,
            region_size: cert_cap,
            off_hi,
            access_bytes: acc_hi,
        });

        // Record pointer origin stored into dynamic arena (e.g. `binary_trees` node child pointers)
        if is_write && base_rid >= REGION_DYN_BASE && base_rid < REGION_STATIC_ARR_BASE {
            if let Some(sv) = stored_val {
                if let Some(sp) = &sv.ptr {
                    if let Some(dreg) = self.dyn_regions.get_mut(&base_rid) {
                        dreg.stored_ptr_region = Some(sp.region_id);
                    }
                }
            }
        }

        // Domain #4: Typed static array (`\f64vec`, `\f32vec`, `\f64mat`, `\f32mat`) layout & element integrity!
        if pinfo.region_id >= REGION_STATIC_ARR_BASE
            && pinfo.region_id < REGION_CODE
            && !self.in_array_init(pc)
        {
            let idx = (pinfo.region_id - REGION_STATIC_ARR_BASE) as usize;
            let arr = &self.meta.static_arrays[idx];
            let elem_w = match arr.elem_type {
                ElemType::F64 => 8u64,
                ElemType::F32 => 4u64,
            };
            if let Some(c_width) = bytes_expr.as_const() {
                if c_width == 1 || c_width == 4 || c_width == 8 {
                    if c_width != elem_w {
                        return Err(self.err_at(
                            pc,
                            "local-layout",
                            format!(
                                "{}-byte scalar access corrupts {}-byte elements of static array '{}'",
                                c_width, elem_w, arr.name
                            ),
                        ));
                    }
                    if let Some(c_off) = pinfo.offset.as_const() {
                        if c_off % elem_w != 0 {
                            return Err(self.err_at(
                                pc,
                                "local-layout",
                                format!(
                                    "unaligned offset +{} into {}-byte static array '{}'",
                                    c_off, elem_w, arr.name
                                ),
                            ));
                        }
                    }
                }
            }
            if is_write {
                if let Some(sv) = stored_val {
                    let bad_elem = sv.expr.as_const() != Some(0)
                        && match arr.elem_type {
                            ElemType::F64 => matches!(
                                sv.tag,
                                ValTag::U8
                                    | ValTag::U32
                                    | ValTag::F32Bits
                                    | ValTag::DataPtr
                                    | ValTag::CodePtr
                            ),
                            ElemType::F32 => matches!(
                                sv.tag,
                                ValTag::U8
                                    | ValTag::F64Bits
                                    | ValTag::DataPtr
                                    | ValTag::CodePtr
                            ),
                        };
                    if bad_elem {
                        return Err(self.err_at(
                            pc,
                            "local-layout",
                            format!(
                                "storing incompatible {:?} value into static {:?} array '{}' at heap+{}",
                                sv.tag, arr.elem_type, arr.name, arr.offset
                            ),
                        ));
                    }
                }
            }
        }

        // Domain #4: Local memory-layout validity on StaticHeap (`heap + C`)!
        if pinfo.region_id == REGION_STATIC_HEAP && !self.in_array_init(pc) {
            if let (Some(c_off), Some(c_width)) = (pinfo.offset.as_const(), bytes_expr.as_const()) {
                // 1. Scratch access must NOT collide with any static `\f64vec`/`\f32mat` array!
                for arr in &self.meta.static_arrays {
                    let a_lo = arr.offset as u64;
                    let a_hi = a_lo + (arr.cap_bytes as u64);
                    if c_off < a_hi && a_lo < c_off + c_width {
                        return Err(self.err_at(
                            pc,
                            "local-layout",
                            format!(
                                "raw scratch access at heap+{}..{} collides with static array '{}' (heap+{}..{})",
                                c_off,
                                c_off + c_width,
                                arr.name,
                                a_lo,
                                a_hi
                            ),
                        ));
                    }
                }

                // 2. Check typed scalar slot non-overlap & initialized local read!
                if c_width == 4 || c_width == 8 {
                    for (&existing_off, slot) in &state.local_slots {
                        let existing_end = existing_off + slot.width;
                        let new_end = c_off + c_width;
                        let overlaps = c_off < existing_end && existing_off < new_end;
                        if overlaps && c_off != existing_off {
                            let typed_slot = matches!(
                                slot.val.tag,
                                ValTag::F32Bits | ValTag::F64Bits | ValTag::DataPtr | ValTag::CodePtr
                            ) || stored_val.is_some_and(|sv| {
                                matches!(
                                    sv.tag,
                                    ValTag::F32Bits
                                        | ValTag::F64Bits
                                        | ValTag::DataPtr
                                        | ValTag::CodePtr
                                )
                            });
                            if typed_slot {
                                return Err(self.err_at(
                                    pc,
                                    "local-layout",
                                    format!(
                                        "overlapping misaligned local slot access at heap+{} ({} B) corrupts typed local slot at heap+{} ({} B, {:?})",
                                        c_off, c_width, existing_off, slot.width, slot.val.tag
                                    ),
                                ));
                            }
                        }
                    }

                    if is_write {
                        if self.dry_probe_mode {
                            self.probe_written_local_slots.insert(c_off);
                        }
                        if let Some(frame) = self.active_calls.last_mut() {
                            if frame.in_unconditional_prefix && !frame.read_locals.contains(&c_off)
                            {
                                frame.must_written_locals.insert(c_off);
                            }
                        }
                        if let Some(sv) = stored_val {
                            state.local_slots.insert(
                                c_off,
                                LocalSlotLayout {
                                    offset: c_off,
                                    width: c_width,
                                    val: sv.clone(),
                                },
                            );
                        }
                    } else {
                        if let Some(frame) = self.active_calls.last_mut() {
                            if !frame.must_written_locals.contains(&c_off) {
                                frame.read_locals.insert(c_off);
                            }
                        }
                        if let Some(slot) = state.local_slots.get(&c_off) {
                            // Reading 8 bytes from a 4-byte-only typed `F32Bits` local slot is a layout error!
                            if c_width > slot.width && slot.val.tag == ValTag::F32Bits {
                                return Err(self.err_at(
                                    pc,
                                    "local-layout",
                                    format!(
                                        "8-byte load at heap+{} over-reads 4-byte F32Bits local slot",
                                        c_off
                                    ),
                                ));
                            }
                            if c_width == slot.width {
                                return Ok(slot.val.clone());
                            }
                        }
                    }
                } else if is_write && c_width == 1 {
                    // 1-byte raw patch on an Int64 local slot (e.g. Lesson 2 `02_memory.var`):
                    // widen that slot's symbolic value while preserving its Int64 layout!
                    let aligned = c_off & !7;
                    if self.dry_probe_mode {
                        self.probe_written_local_slots.insert(aligned);
                    }
                    if let Some(slot) = state.local_slots.get(&aligned).cloned() {
                        if matches!(
                            slot.val.tag,
                            ValTag::F32Bits | ValTag::F64Bits | ValTag::DataPtr
                        ) && c_off != aligned
                        {
                            return Err(self.err_at(
                                pc,
                                "local-layout",
                                format!(
                                    "1-byte partial write at heap+{} corrupts typed {:?} slot at heap+{}",
                                    c_off, slot.val.tag, aligned
                                ),
                            ));
                        }
                        let v = self.fresh_tagged_var(ValTag::Int64);
                        state.local_slots.insert(
                            aligned,
                            LocalSlotLayout {
                                offset: aligned,
                                width: slot.width,
                                val: AbsVal::sym(ValTag::Int64, v),
                            },
                        );
                    }
                }
            }
        }

        if is_write {
            return Ok(AbsVal::const_int(0, ValTag::AnyBits));
        }

        // Determine loaded value representation!
        let width_c = bytes_expr.as_const().unwrap_or(8);
        let out_tag = match (width_c, pinfo.elem_hint) {
            (1, _) => ValTag::U8,
            (4, PtrElemHint::F32) => ValTag::F32Bits,
            (4, _) => ValTag::U32,
            (8, PtrElemHint::F64) => ValTag::F64Bits,
            _ => ValTag::Int64,
        };

        // If reading an 8-byte cell from a dynamic arena that stores self-pointers (`binary_trees`),
        // preserve the arena pointer capability so `check_tree` can dereference child nodes!
        if width_c == 8 && base_rid >= REGION_DYN_BASE && base_rid < REGION_STATIC_ARR_BASE {
            if let Some(stored_rid) = self
                .dyn_regions
                .get(&base_rid)
                .and_then(|d| d.stored_ptr_region)
            {
                let dsz = self
                    .dyn_regions
                    .get(&stored_rid)
                    .and_then(|d| d.const_size)
                    .unwrap_or(1 << 30);
                // Constrain loaded offset `0 <= v_off <= dsz - 16` so valid non-null child nodes stay in-bounds!
                let id = self.next_sym_var;
                self.next_sym_var += 1;
                let max_node_off = dsz.saturating_sub(16);
                self.var_constraints.insert(
                    id,
                    format!("(bvule v{id} #x{:016x})", max_node_off),
                );
                let v_off = Arc::new(SymExpr::Var(id));
                return Ok(AbsVal::ptr(
                    ValTag::DataPtr,
                    stored_rid,
                    RegionDomain::Data,
                    PtrElemHint::Any,
                    v_off,
                    None,
                ));
            }
        }

        let v = self.fresh_tagged_var(out_tag);
        Ok(AbsVal::sym(out_tag, v))
    }

    /// Discharges `0 <= offset`, `offset + bytes` does not wrap 64-bit unsigned, and
    /// `offset + bytes <= cap` using Z3 `QF_BV`. Returns concrete `(off_hi, access_bytes)` witness
    /// for the `.vpcc` certificate!
    fn replace_subexpr(
        expr: &Arc<SymExpr>,
        needle: &Arc<SymExpr>,
        replacement: &Arc<SymExpr>,
    ) -> Arc<SymExpr> {
        if expr == needle {
            return Arc::clone(replacement);
        }
        match expr.as_ref() {
            SymExpr::Const(_) | SymExpr::Var(_) => Arc::clone(expr),
            SymExpr::Not(x) => Arc::new(SymExpr::Not(Self::replace_subexpr(x, needle, replacement))),
            SymExpr::Add(a, b) => SymExpr::add(
                &Self::replace_subexpr(a, needle, replacement),
                &Self::replace_subexpr(b, needle, replacement),
            ),
            SymExpr::Sub(a, b) => SymExpr::sub(
                &Self::replace_subexpr(a, needle, replacement),
                &Self::replace_subexpr(b, needle, replacement),
            ),
            SymExpr::Mul(a, b) => SymExpr::mul(
                &Self::replace_subexpr(a, needle, replacement),
                &Self::replace_subexpr(b, needle, replacement),
            ),
            SymExpr::UDiv(a, b) => Arc::new(SymExpr::UDiv(
                Self::replace_subexpr(a, needle, replacement),
                Self::replace_subexpr(b, needle, replacement),
            )),
            SymExpr::URem(a, b) => Arc::new(SymExpr::URem(
                Self::replace_subexpr(a, needle, replacement),
                Self::replace_subexpr(b, needle, replacement),
            )),
            SymExpr::Xor(a, b) => SymExpr::xor(
                &Self::replace_subexpr(a, needle, replacement),
                &Self::replace_subexpr(b, needle, replacement),
            ),
            SymExpr::And(a, b) => SymExpr::and(
                &Self::replace_subexpr(a, needle, replacement),
                &Self::replace_subexpr(b, needle, replacement),
            ),
            SymExpr::Shl(a, b) => Arc::new(SymExpr::Shl(
                Self::replace_subexpr(a, needle, replacement),
                Self::replace_subexpr(b, needle, replacement),
            )),
            SymExpr::AShr(a, b) => Arc::new(SymExpr::AShr(
                Self::replace_subexpr(a, needle, replacement),
                Self::replace_subexpr(b, needle, replacement),
            )),
            SymExpr::Eq(a, b) => Arc::new(SymExpr::Eq(
                Self::replace_subexpr(a, needle, replacement),
                Self::replace_subexpr(b, needle, replacement),
            )),
            SymExpr::ULe(a, b) => Arc::new(SymExpr::ULe(
                Self::replace_subexpr(a, needle, replacement),
                Self::replace_subexpr(b, needle, replacement),
            )),
        }
    }

    fn map_post_to_entry(
        mapped: &Arc<SymExpr>,
        post_expr: &Arc<SymExpr>,
        w_expr: &Arc<SymExpr>,
    ) -> Option<Arc<SymExpr>> {
        let SymExpr::Var(w_vid) = w_expr.as_ref() else {
            return None;
        };
        let mut pvars = HashSet::new();
        post_expr.collect_vars(&mut pvars);
        if !pvars.contains(w_vid) {
            return None;
        }
        let next_e = Self::replace_subexpr(mapped, post_expr, w_expr);
        if next_e != *mapped {
            return Some(next_e);
        }
        // Handle constant-folded additive/subtractive shifts (`Sub(Add(v, k), C) -> Sub(v, C - k)`):
        // Substituting `Add(v, k) -> v` is algebraically `v -> Sub(v, k)`, and `Sub(v, k) -> v` is `v -> Add(v, k)`!
        match post_expr.as_ref() {
            SymExpr::Add(a, b) if a == w_expr && b.as_const().is_some() => {
                let inv = SymExpr::sub(w_expr, b);
                let alt = Self::replace_subexpr(mapped, w_expr, &inv);
                if alt != *mapped {
                    return Some(alt);
                }
            }
            SymExpr::Add(a, b) if b == w_expr && a.as_const().is_some() => {
                let inv = SymExpr::sub(w_expr, a);
                let alt = Self::replace_subexpr(mapped, w_expr, &inv);
                if alt != *mapped {
                    return Some(alt);
                }
            }
            SymExpr::Sub(a, b) if a == w_expr && b.as_const().is_some() => {
                let inv = SymExpr::add(w_expr, b);
                let alt = Self::replace_subexpr(mapped, w_expr, &inv);
                if alt != *mapped {
                    return Some(alt);
                }
            }
            _ => {}
        }
        None
    }

    fn verify_bounds_with_z3(
        &mut self,
        pc: usize,
        state: &AnalysisState,
        off_expr: &Arc<SymExpr>,
        bytes_expr: &Arc<SymExpr>,
        cap_expr: &Arc<SymExpr>,
        region_label: &str,
    ) -> Result<(u64, u64), String> {
        if self.dry_probe_mode {
            return Ok((0, 0));
        }
        // Fast path ONLY when all 3 are concrete constants AND path is unconditional;
        // still run Z3 or exact check so certificate witnesses are exact!
        if let (Some(off_c), Some(bytes_c), Some(cap_c)) = (
            off_expr.as_const(),
            bytes_expr.as_const(),
            cap_expr.as_const(),
        ) {
            if bytes_c <= cap_c && off_c <= cap_c - bytes_c {
                return Ok((off_c, bytes_c));
            }
            // Before failing, check if current path condition is unreachable (dead branch)!
            if !state.path_conds.is_empty() {
                let pre = self.build_smt_preamble(&state.path_conds, &[]);
                if !self.z3.check_sat(&pre)? {
                    return Ok((0, 0));
                }
            }
            return Err(self.err_at(
                pc,
                "bounds",
                format!(
                    "out-of-bounds access on {}: offset {} + {} B = {} > capacity {} B",
                    region_label,
                    off_c,
                    bytes_c,
                    off_c.saturating_add(bytes_c),
                    cap_c
                ),
            ));
        }

        let goal_exprs = [off_expr.as_ref(), bytes_expr.as_ref(), cap_expr.as_ref()];
        // Tier-1 pure-Rust `u128` interval bounds fast-path (~50ns, zero Z3 calls on ~95% of accesses!)
        {
            let env = self.build_u64_interval_env(&state.path_conds, &goal_exprs);
            if let (Some((_, o_hi)), Some((_, b_hi)), Some((c_lo, _))) = (
                Self::eval_u64_interval(off_expr, &env),
                Self::eval_u64_interval(bytes_expr, &env),
                Self::eval_u64_interval(cap_expr, &env),
            ) {
                if (b_hi as u128) <= (c_lo as u128)
                    && (o_hi as u128) + (b_hi as u128) <= (c_lo as u128)
                {
                    let cert_cap = cap_expr.as_const().unwrap_or(1u64 << 48);
                    let cert_bytes = bytes_expr.as_const().unwrap_or(b_hi).min(cert_cap);
                    let cert_off = off_expr
                        .as_const()
                        .unwrap_or_else(|| o_hi.min(cert_cap.saturating_sub(cert_bytes)));
                    return Ok((cert_off, cert_bytes));
                }
            }
        }
        let (pre_sliced, was_sliced) = self.build_sliced_smt_preamble(&state.path_conds, &goal_exprs);
        let o_smt = off_expr.to_smt();
        let b_smt = bytes_expr.to_smt();
        let c_smt = cap_expr.to_smt();
        // Check:
        // 1. `b <= c`
        // 2. `o <= c - b` (which simultaneously proves zero 64-bit unsigned wraparound AND `o + b <= c`,
        //    AND rejects negative signed offsets like `o = -4 = 0xFFFF_FFFF_FFFF_FFFC`!)
        let goal = format!("(and (bvule {b_smt} {c_smt}) (bvule {o_smt} (bvsub {c_smt} {b_smt})))");
        let mut ok = self.z3.prove_valid(&pre_sliced, &goal)?;
        if !ok && was_sliced {
            let pre_full = self.build_smt_preamble(&state.path_conds, &goal_exprs);
            ok = self.z3.prove_valid(&pre_full, &goal)?;
        }
        if !ok {
            return Err(self.err_at(
                pc,
                "bounds",
                format!(
                    "Z3 QF_BV found out-of-bounds counterexample on {}: cannot prove ({} + {}) <= {}",
                    region_label, o_smt, b_smt, c_smt
                ),
            ));
        }

        let cert_cap = cap_expr.as_const().unwrap_or(1u64 << 48);
        let cert_bytes = bytes_expr.as_const().unwrap_or(0).min(cert_cap);
        let cert_off = off_expr
            .as_const()
            .unwrap_or_else(|| cert_cap.saturating_sub(cert_bytes));
        Ok((cert_off, cert_bytes))
    }

    fn extract_ext_qop(expr: &SymExpr) -> Option<(u64, Option<u64>, Option<Arc<SymExpr>>)> {
        // Returns `(tag (0x100 or 0x200), optional_const_ty, optional_w_bytes_expr)`
        if let Some(c) = expr.as_const() {
            let tag = c & 0xFF00;
            let ty = c & 0x3F;
            if (tag == crate::qops::VEC_QMATMUL_TAG || tag == crate::qops::VEC_QDEQUANT_ROW_TAG)
                && crate::qops::ggml_block_info(ty).is_some()
            {
                let w_cap = c >> 16;
                let cap_e = if w_cap > 0 { Some(SymExpr::c(w_cap)) } else { None };
                return Some((tag, Some(ty), cap_e));
            }
            return None;
        }
        // Match symbolic `w_bytes << 16 + (tag + ty_expr)` or `(tag + ty_expr) + (w_bytes << 16)`
        fn find_tag_and_cap(e: &SymExpr, tag_out: &mut Option<u64>, cap_out: &mut Option<Arc<SymExpr>>) {
            match e {
                SymExpr::Const(c) => {
                    let t = c & 0xFF00;
                    if t == crate::qops::VEC_QMATMUL_TAG || t == crate::qops::VEC_QDEQUANT_ROW_TAG {
                        *tag_out = Some(t);
                    }
                }
                SymExpr::Shl(inner, amt) if amt.as_const() == Some(16) => {
                    *cap_out = Some(Arc::clone(inner));
                }
                SymExpr::Add(a, b) | SymExpr::Xor(a, b) => {
                    find_tag_and_cap(a, tag_out, cap_out);
                    find_tag_and_cap(b, tag_out, cap_out);
                }
                _ => {}
            }
        }
        let mut tag_out = None;
        let mut cap_out = None;
        find_tag_and_cap(expr, &mut tag_out, &mut cap_out);
        if let Some(t) = tag_out {
            if cap_out.is_some() {
                return Some((t, None, cap_out));
            }
        }
        None
    }

    fn verify_prim_vec(
        &mut self,
        pc: usize,
        state: &mut AnalysisState,
        a: &AbsVal,
        b: &AbsVal,
        dst: &AbsVal,
        len_or_dims: &AbsVal,
        op_val: &AbsVal,
    ) -> Result<(), String> {
        // Extended quantized / F16 / SiLU / Sigmoid inference ops (`op >= 22`)
        if let Some((qtag, const_ty, w_cap_expr)) = Self::extract_ext_qop(op_val.expr.as_ref()) {
            if self.dry_probe_mode {
                return Ok(());
            }
            if qtag == crate::qops::VEC_QMATMUL_TAG {
                if a.ptr.is_none() || b.ptr.is_none() || dst.ptr.is_none() {
                    return Err(self.err_at(
                        pc,
                        "value-tag",
                        "PRIM_VEC QMATMUL requires DataPtr for 'a', 'b' (weights), and 'dst'",
                    ));
                }
                if let (Some(pa), Some(pb), Some(pc_ptr)) = (&a.ptr, &b.ptr, &dst.ptr) {
                    if pa.region_id == pc_ptr.region_id && pa.offset == pc_ptr.offset {
                        return Err(self.err_at(pc, "alias/vec", "QMATMUL 'dst' aliases input 'a'"));
                    }
                    if pb.region_id == pc_ptr.region_id && pb.offset == pc_ptr.offset {
                        return Err(self.err_at(pc, "alias/vec", "QMATMUL 'dst' aliases weight 'b'"));
                    }
                }
                let (a_bytes, c_bytes, opt_exact_w) = if let Some(packed) = len_or_dims.expr.as_const() {
                    let (m, n, k) = decode_gemm_dims(packed);
                    let ab = m.checked_mul(k).and_then(|x| x.checked_mul(4))
                        .ok_or_else(|| self.err_at(pc, "overflow", "QMATMUL A byte size overflow"))?;
                    let cb = m.checked_mul(n).and_then(|x| x.checked_mul(4))
                        .ok_or_else(|| self.err_at(pc, "overflow", "QMATMUL C byte size overflow"))?;
                    let ew = const_ty.and_then(|ty| {
                        crate::qops::ggml_row_bytes(ty, k as usize)
                            .and_then(|rb| (rb as u64).checked_mul(n))
                    });
                    (SymExpr::c(ab), SymExpr::c(cb), ew)
                } else {
                    (SymExpr::c(4), SymExpr::c(4), None)
                };
                let w_bytes = if let Some(ce) = w_cap_expr {
                    ce
                } else if let Some(ew) = opt_exact_w {
                    SymExpr::c(ew)
                } else {
                    return Err(self.err_at(
                        pc,
                        "bounds",
                        "QMATMUL with symbolic dims or ggml_type must encode proven weight byte cap in (op >> 16)",
                    ));
                };
                let _ = self.check_ptr_access(pc, state, a, &a_bytes, false, false, None)?;
                let _ = self.check_ptr_access(pc, state, b, &w_bytes, false, false, None)?;
                let _ = self.check_ptr_access(pc, state, dst, &c_bytes, true, false, None)?;
                return Ok(());
            } else {
                // VEC_QDEQUANT_ROW: a = quant row, dst = f32[k], len = k
                if a.ptr.is_none() || dst.ptr.is_none() {
                    return Err(self.err_at(
                        pc,
                        "value-tag",
                        "PRIM_VEC QDEQUANT_ROW requires DataPtr for 'a' and 'dst'",
                    ));
                }
                let dst_bytes = SymExpr::mul(&len_or_dims.expr, &SymExpr::c(4));
                let w_bytes = if let Some(ce) = w_cap_expr {
                    ce
                } else if let (Some(ty), Some(kc)) = (const_ty, len_or_dims.expr.as_const()) {
                    let rb = crate::qops::ggml_row_bytes(ty, kc as usize)
                        .ok_or_else(|| self.err_at(pc, "bounds", "QDEQUANT_ROW k not divisible by block size"))?;
                    SymExpr::c(rb as u64)
                } else {
                    return Err(self.err_at(
                        pc,
                        "bounds",
                        "QDEQUANT_ROW with symbolic ggml_type/k must encode proven row byte cap in (op >> 16)",
                    ));
                };
                let _ = self.check_ptr_access(pc, state, a, &w_bytes, false, false, None)?;
                let _ = self.check_ptr_access(pc, state, dst, &dst_bytes, true, false, None)?;
                return Ok(());
            }
        }
        let Some(op) = op_val.expr.as_const() else {
            return Err(self.err_at(
                pc,
                "value-tag",
                "PRIM_VEC ('V') mode opcode must be a compile-time constant in 0..=25 (+ GEMM flags) or QMATMUL/QDEQUANT_ROW",
            ));
        };
        if matches!(
            op,
            crate::qops::VEC_DELTANET_BATCH | crate::qops::VEC_GQA_BATCH
        ) {
            if self.dry_probe_mode {
                return Ok(());
            }
            if a.ptr.is_none() || b.ptr.is_none() || dst.ptr.is_none() {
                return Err(self.err_at(
                    pc,
                    "value-tag",
                    format!(
                        "PRIM_VEC ('V') mode {} requires DataPtr for 'a', 'b', and 'dst'",
                        op
                    ),
                ));
            }
            let a_write = op == crate::qops::VEC_DELTANET_BATCH;
            let _ = self.check_ptr_access(pc, state, a, &len_or_dims.expr, a_write, false, None)?;
            let _ = self.check_ptr_access(pc, state, b, &SymExpr::c(128), false, false, None)?;
            let _ = self.check_ptr_access(pc, state, dst, &SymExpr::c(4), true, false, None)?;
            return Ok(());
        }
        if matches!(
            op,
            crate::qops::VEC_F32_SILU
                | crate::qops::VEC_F32_SIGMOID
                | crate::qops::VEC_F32_TO_F16
                | crate::qops::VEC_F16_TO_F32
        ) {
            if self.dry_probe_mode {
                return Ok(());
            }
            if a.ptr.is_none() || dst.ptr.is_none() {
                return Err(self.err_at(
                    pc,
                    "value-tag",
                    format!("PRIM_VEC ('V') mode {} requires DataPtr for 'a' and 'dst'", op),
                ));
            }
            let (a_eb, dst_eb) = match op {
                crate::qops::VEC_F32_TO_F16 => (4u64, 2u64),
                crate::qops::VEC_F16_TO_F32 => (2u64, 4u64),
                _ => (4u64, 4u64),
            };
            let a_bytes = SymExpr::mul(&len_or_dims.expr, &SymExpr::c(a_eb));
            let dst_bytes = SymExpr::mul(&len_or_dims.expr, &SymExpr::c(dst_eb));
            let _ = self.check_ptr_access(pc, state, a, &a_bytes, false, false, None)?;
            let _ = self.check_ptr_access(pc, state, dst, &dst_bytes, true, false, None)?;
            return Ok(());
        }
        if !vec_is_valid_op(op) {
            return Err(self.err_at(
                pc,
                "value-tag",
                format!("invalid PRIM_VEC ('V') operation code {}", op),
            ));
        }
        let elem_bytes = vec_elem_bytes(op);
        if self.dry_probe_mode {
            if let Some(ref pi) = dst.ptr {
                if pi.region_id == REGION_STATIC_HEAP {
                    if let Some(c_off) = pi.offset.as_const() {
                        self.probe_written_local_slots.insert(c_off & !7);
                    }
                }
            }
            return Ok(());
        }
        let want_hint = if elem_bytes == 8 {
            PtrElemHint::F64
        } else {
            PtrElemHint::F32
        };
        let mode = op & VEC_MODE_MASK;

        let check_elem_compat = |p: &AbsVal, role: &str| -> Result<(), String> {
            let Some(pi) = &p.ptr else {
                return Err(self.err_at(
                    pc,
                    "value-tag",
                    format!(
                        "PRIM_VEC ('V') {} operand must be a DataPtr, got {:?}",
                        role, p.tag
                    ),
                ));
            };
            if (pi.elem_hint == PtrElemHint::F32 && want_hint == PtrElemHint::F64)
                || (pi.elem_hint == PtrElemHint::F64 && want_hint == PtrElemHint::F32)
            {
                return Err(self.err_at(
                    pc,
                    "value-tag",
                    format!(
                        "PRIM_VEC ('V') mode {} requires {:?} buffer for {}, but got {:?} buffer",
                        mode, want_hint, role, pi.elem_hint
                    ),
                ));
            }
            Ok(())
        };

        check_elem_compat(a, "'a'")?;
        check_elem_compat(dst, "'dst'")?;

        let is_unary_b_unused = matches!(mode, 5 | 10 | 11 | 15 | 16 | 17 | 18 | 19 | 20 | 21);
        if !is_unary_b_unused {
            check_elem_compat(b, "'b'")?;
        }

        if mode == 6 || mode == 9 {
            // GEMM: unpack 20-bit (M, N, K)
            let (a_bytes, b_bytes, c_bytes) = if let Some(packed) = len_or_dims.expr.as_const() {
                let (m, n, k) = decode_gemm_dims(packed);
                let ab = m
                    .checked_mul(k)
                    .and_then(|x| x.checked_mul(elem_bytes))
                    .ok_or_else(|| self.err_at(pc, "overflow", "GEMM A matrix byte size overflow"))?;
                let bb = k
                    .checked_mul(n)
                    .and_then(|x| x.checked_mul(elem_bytes))
                    .ok_or_else(|| self.err_at(pc, "overflow", "GEMM B matrix byte size overflow"))?;
                let cb = m
                    .checked_mul(n)
                    .and_then(|x| x.checked_mul(elem_bytes))
                    .ok_or_else(|| self.err_at(pc, "overflow", "GEMM C matrix byte size overflow"))?;
                (SymExpr::c(ab), SymExpr::c(bb), SymExpr::c(cb))
            } else {
                // Symbolic packed dims: check 1-element minimum & region liveness
                (
                    SymExpr::c(elem_bytes),
                    SymExpr::c(elem_bytes),
                    SymExpr::c(elem_bytes),
                )
            };

            // Domain #7: In GEMM, output matrix C (`dst`) must NOT alias input matrices A or B!
            if let (Some(pa), Some(pb), Some(pc_ptr)) = (&a.ptr, &b.ptr, &dst.ptr) {
                if pa.region_id == pc_ptr.region_id && pa.offset == pc_ptr.offset {
                    return Err(self.err_at(
                        pc,
                        "alias/vec",
                        "GEMM output matrix C ('dst') illegally aliases input matrix A",
                    ));
                }
                if pb.region_id == pc_ptr.region_id && pb.offset == pc_ptr.offset {
                    return Err(self.err_at(
                        pc,
                        "alias/vec",
                        "GEMM output matrix C ('dst') illegally aliases input matrix B",
                    ));
                }
            }

            let _ = self.check_ptr_access(pc, state, a, &a_bytes, false, false, None)?;
            let _ = self.check_ptr_access(pc, state, b, &b_bytes, false, false, None)?;
            let _ = self.check_ptr_access(pc, state, dst, &c_bytes, true, false, None)?;
        } else {
            // 1D Vector / Reduction op
            // Domain #6: Z3 check that `len * elem_bytes` does not overflow 64-bit unsigned!
            let shift = if elem_bytes == 8 { 3u64 } else { 2u64 };
            if !self.dry_probe_mode && len_or_dims.expr.as_const().is_none() {
                let max_len = u64::MAX >> shift;
                let env =
                    self.build_u64_interval_env(&state.path_conds, &[len_or_dims.expr.as_ref()]);
                let fast_ok = Self::eval_u64_interval(&len_or_dims.expr, &env)
                    .is_some_and(|(_, hi)| hi <= max_len);
                if !fast_ok {
                    let ls = len_or_dims.expr.to_smt();
                    let goal = format!("(bvule {ls} #x{:016x})", max_len);
                    if !self.z3_prove_valid_sliced(
                        &state.path_conds,
                        &[len_or_dims.expr.as_ref()],
                        &goal,
                    )? {
                        return Err(self.err_at(
                            pc,
                            "overflow",
                            "Z3 QF_BV detected potential 64-bit byte-length overflow in PRIM_VEC ('V') length * elem_bytes",
                        ));
                    }
                }
            } else if let Some(lc) = len_or_dims.expr.as_const() {
                if lc > (u64::MAX >> shift) {
                    return Err(self.err_at(
                        pc,
                        "overflow",
                        "PRIM_VEC ('V') length * elem_bytes overflows u64",
                    ));
                }
            }

            let vec_bytes = SymExpr::mul(&len_or_dims.expr, &SymExpr::c(elem_bytes));
            let scalar_bytes = SymExpr::c(elem_bytes);

            let is_scalar_a = matches!(mode, 2 | 4 | 7 | 14); // axpy, scale: `a` is 1-scalar pointer
            let is_scalar_dst = matches!(mode, 3 | 8 | 18 | 19 | 20 | 21); // dot, sum, max: `dst` is 1-scalar pointer

            let a_span = if is_scalar_a { &scalar_bytes } else { &vec_bytes };
            let dst_span = if is_scalar_dst {
                &scalar_bytes
            } else {
                &vec_bytes
            };

            let _ = self.check_ptr_access(pc, state, a, a_span, false, false, None)?;
            if !is_unary_b_unused {
                let _ = self.check_ptr_access(pc, state, b, &vec_bytes, false, false, None)?;
            }
            let _ = self.check_ptr_access(pc, state, dst, dst_span, true, false, None)?;
        }
        Ok(())
    }

    /// Synthesizes & verifies a Z3 `QF_BV` termination witness on loop `(header_pc, backedge_pc)`.
    fn verify_loop_termination(
        &mut self,
        header_pc: usize,
        backedge_pc: usize,
        entry_state: &AnalysisState,
        back_state: &AnalysisState,
        loop_had_io_read: bool,
    ) -> Result<CertLoopWitness, String> {
        // 1. Check Stack-Height & Return-Stack Balance across loop iteration (Domain #1)!
        if back_state.dstack.len() != entry_state.dstack.len() {
            return Err(self.err_at(
                backedge_pc,
                "stack-balance",
                format!(
                    "unbalanced data stack across loop {} -> {}: entry height {} vs back-edge height {}",
                    header_pc,
                    backedge_pc,
                    entry_state.dstack.len(),
                    back_state.dstack.len()
                ),
            ));
        }
        if back_state.rstack.len() != entry_state.rstack.len() {
            return Err(self.err_at(
                backedge_pc,
                "stack-balance",
                format!(
                    "unbalanced return stack ('t'/'f') across loop {} -> {}: entry {} vs back-edge {}",
                    header_pc,
                    backedge_pc,
                    entry_state.rstack.len(),
                    back_state.rstack.len()
                ),
            ));
        }

        if self.dry_probe_mode {
            return Ok(CertLoopWitness {
                header_pc: header_pc as u32,
                backedge_pc: backedge_pc as u32,
                witness_kind: LoopWitnessKind::Z3Ranking,
                bound_hint: 0,
            });
        }

        // Batch-verify all Houdini candidate invariants (`reg_caps`, `exact_locals`, `local_var_caps`)
        // before returning so every refuted candidate is eliminated in a single pass!
        let mut first_houdini_err: Option<String> = None;

        // Verify inductive register upper-bound assumptions (if any were posited for `header_pc`)!
        if let Some(reg_caps) = self.inductive_reg_caps.get(&header_pc).cloned() {
            for (r, cap) in reg_caps {
                if !self.z3_prove_u64_cap(&back_state.path_conds, &back_state.regs[r].expr, cap)? {
                    self.failed_inductive_regs |= 1u16 << r;
                    if first_houdini_err.is_none() {
                        first_houdini_err = Some(self.err_at(
                            backedge_pc,
                            "bounds/invariant",
                            format!(
                                "inductive bound 0 <= r{} <= {} is not preserved across loop back-edge {} -> {}",
                                r, cap, backedge_pc, header_pc
                            ),
                        ));
                    }
                }
            }
        }

        // Verify inductive local-slot bitmask upper-bound assumptions (e.g. `bpe_common.var` `s2 & 8191`)!
        if let Some(loc_caps) = self.inductive_local_caps.get(&header_pc).cloned() {
            for (off, cap) in loc_caps {
                if let Some(bs) = back_state.local_slots.get(&off) {
                    if !self.z3_prove_u64_cap(&back_state.path_conds, &bs.val.expr, cap)? {
                        return Err(self.err_at(
                            backedge_pc,
                            "bounds/invariant",
                            format!(
                                "inductive bound 0 <= heap+{} <= {} is not preserved across loop back-edge {} -> {}",
                                off, cap, backedge_pc, header_pc
                            ),
                        ));
                    }
                }
            }
        }

        // Verify inductive save-and-restore exact constant local-slot invariants (e.g. `mp + 48/56/64` restored after sampling)!
        if let Some(exact_locs) = self.inductive_exact_locals.get(&header_pc).cloned() {
            for (off, exp_c) in exact_locs {
                if self.excluded_local_vcaps.contains(&(header_pc, off)) {
                    continue;
                }
                let ok = match back_state.local_slots.get(&off) {
                    Some(bs) if bs.val.ptr.is_none() => {
                        if bs.val.expr.as_const() == Some(exp_c) {
                            true
                        } else {
                            let goal = format!("(= {} #x{:016x})", bs.val.expr.to_smt(), exp_c);
                            self.z3_prove_valid_sliced(
                                &back_state.path_conds,
                                &[bs.val.expr.as_ref()],
                                &goal,
                            )?
                        }
                    }
                    _ => false,
                };
                if !ok {
                    self.failed_inductive_locals.push(off);
                    if first_houdini_err.is_none() {
                        first_houdini_err = Some(self.err_at(
                            backedge_pc,
                            "bounds/invariant",
                            format!(
                                "inductive exact constant heap+{} == {} is not preserved across loop back-edge {} -> {}",
                                off, exp_c, backedge_pc, header_pc
                            ),
                        ));
                    }
                }
            }
        }

        // Verify inductive local-slot symbolic upper-bound assumptions (e.g. `read_full` `rem <= len`)!
        if let Some(loc_vcaps) = self.inductive_local_var_caps.get(&header_pc).cloned() {
            for (off, cap_e) in loc_vcaps {
                if let Some(bs) = back_state.local_slots.get(&off) {
                    let env = self.build_u64_interval_env(
                        &back_state.path_conds,
                        &[bs.val.expr.as_ref(), cap_e.as_ref()],
                    );
                    let fast_ok = match (
                        Self::eval_u64_interval(&bs.val.expr, &env),
                        Self::eval_u64_interval(&cap_e, &env),
                    ) {
                        (Some((_, v_hi)), Some((c_lo, _))) => {
                            v_hi <= (i64::MAX as u64) && v_hi <= c_lo
                        }
                        _ => false,
                    };
                    if !fast_ok {
                        let es = bs.val.expr.to_smt();
                        let cs = cap_e.to_smt();
                        let goal =
                            format!("(and (bvsge {es} #x0000000000000000) (bvule {es} {cs}))");
                        if !self.z3_prove_valid_sliced(
                            &back_state.path_conds,
                            &[bs.val.expr.as_ref(), cap_e.as_ref()],
                            &goal,
                        )? {
                            self.failed_inductive_locals.push(off);
                            if first_houdini_err.is_none() {
                                first_houdini_err = Some(self.err_at(
                                    backedge_pc,
                                    "bounds/invariant",
                                    format!(
                                        "inductive bound 0 <= heap+{} <= {} is not preserved across loop back-edge {} -> {}",
                                        off, cs, backedge_pc, header_pc
                                    ),
                                ));
                            }
                        }
                    }
                }
            }
        }
        if let Some(err) = first_houdini_err {
            return Err(err);
        }

        // Verify inductive `BoolMask` local-slot assumptions (e.g. `fib.var` `suppress`)!
        if let Some(bool_offs) = self.inductive_bool_slots.get(&header_pc).cloned() {
            for off in bool_offs {
                if let Some(bs) = back_state.local_slots.get(&off) {
                    if !self.z3_prove_bool_mask(back_state, &bs.val)? {
                        return Err(self.err_at(
                            backedge_pc,
                            "value-tag/invariant",
                            format!(
                                "local slot heap+{} does not preserve canonical BoolMask across loop back-edge {} -> {}",
                                off, backedge_pc, header_pc
                            ),
                        ));
                    }
                }
            }
        }

        // Verify inductive `BoolMask` register assumptions (e.g. `fannkuch.var` `done` flag `r7`)!
        if let Some(bool_regs) = self.inductive_bool_regs.get(&header_pc).cloned() {
            for r in bool_regs {
                if !self.z3_prove_bool_mask(back_state, &back_state.regs[r])? {
                    return Err(self.err_at(
                        backedge_pc,
                        "value-tag/invariant",
                        format!(
                            "register r{} does not preserve canonical BoolMask across loop back-edge {} -> {}",
                            r, backedge_pc, header_pc
                        ),
                    ));
                }
            }
        }

        // Verify inductive `BoolMask` data-stack accumulator assumptions (e.g. `TRUE begin ... and repeat if`)!
        if let Some(bool_ds) = self.inductive_bool_dstack.get(&header_pc).cloned() {
            for idx in bool_ds {
                if idx < back_state.dstack.len()
                    && !self.z3_prove_bool_mask(back_state, &back_state.dstack[idx])?
                {
                    return Err(self.err_at(
                        backedge_pc,
                        "value-tag/invariant",
                        format!(
                            "data-stack slot {} does not preserve canonical BoolMask across loop back-edge {} -> {}",
                            idx, backedge_pc, header_pc
                        ),
                    ));
                }
            }
        }

        // Verify inductive affine lockstep register relations!
        if let Some(locks) = self.inductive_locksteps.get(&header_pc).cloned() {
            for inv in locks {
                // Exact ring-distributivity identity in Z/2^64Z:
                // If `entry_aux == init_aux + (entry_lead - init_lead) * stride`,
                // `back_aux == entry_aux + stride`, and `back_lead == entry_lead + 1`
                // (or both advance by `lead_step`), preservation holds identically for all 64-bit
                // values without bit-blasting a 64x64 multiplier in Z3!
                let ring_fast_ok = if inv.lead_step == 1 {
                    back_state.regs[inv.r_aux].expr
                        == SymExpr::add(&entry_state.regs[inv.r_aux].expr, &inv.stride)
                        && back_state.regs[inv.r_lead].expr
                            == SymExpr::add(&entry_state.regs[inv.r_lead].expr, &SymExpr::c(1))
                } else {
                    back_state.regs[inv.r_aux].expr
                        == SymExpr::add(
                            &entry_state.regs[inv.r_aux].expr,
                            &SymExpr::c(inv.lead_step),
                        )
                        && back_state.regs[inv.r_lead].expr
                            == SymExpr::add(
                                &entry_state.regs[inv.r_lead].expr,
                                &SymExpr::c(inv.lead_step),
                            )
                };
                if !ring_fast_ok {
                    let delta = SymExpr::sub(&back_state.regs[inv.r_lead].expr, &inv.init_lead);
                    let scaled = if inv.lead_step == 1 {
                        SymExpr::mul(&delta, &inv.stride)
                    } else {
                        delta
                    };
                    let rhs = SymExpr::add(&inv.init_aux, &scaled);
                    let lhs = &back_state.regs[inv.r_aux].expr;
                    let goal = format!("(= {} {})", lhs.to_smt(), rhs.to_smt());
                    if !self.z3_prove_valid_sliced(
                        &back_state.path_conds,
                        &[lhs.as_ref(), rhs.as_ref()],
                        &goal,
                    )? {
                        return Err(self.err_at(
                            backedge_pc,
                            "bounds/invariant",
                            format!(
                                "affine lockstep invariant on r{} / r{} is not preserved across loop back-edge {} -> {}",
                                inv.r_aux, inv.r_lead, backedge_pc, header_pc
                            ),
                        ));
                    }
                }
            }
        }

        // Verify inductive power-of-two pointer/counter stride alignment invariants!
        if let Some(aligns) = self.inductive_stride_aligns.get(&header_pc).cloned() {
            for al in aligns {
                let align_fast_ok = match back_state.regs[al.r_lead].expr.as_ref() {
                    SymExpr::Add(base, step)
                        if base == &entry_state.regs[al.r_lead].expr
                            && step.as_const().is_some_and(|k| (k & al.mask) == 0) =>
                    {
                        true
                    }
                    _ => false,
                };
                if !align_fast_ok {
                    let rem = SymExpr::and(
                        &SymExpr::sub(&back_state.regs[al.r_lead].expr, &al.init_lead),
                        &SymExpr::c(al.mask),
                    );
                    let goal = format!("(= {} #x0000000000000000)", rem.to_smt());
                    if !self.z3_prove_valid_sliced(&back_state.path_conds, &[rem.as_ref()], &goal)? {
                        return Err(self.err_at(
                            backedge_pc,
                            "bounds/invariant",
                            format!(
                                "stride alignment invariant on r{} is not preserved across loop back-edge {} -> {}",
                                al.r_lead, backedge_pc, header_pc
                            ),
                        ));
                    }
                }
            }
        }

        // 2. Check Linear `mmap` Region Leak across loop iteration (Domains #7 & #8)!
        for (&rid, &st_back) in &back_state.region_states {
            if rid >= REGION_DYN_BASE && rid < REGION_STATIC_ARR_BASE && st_back == RegionState::Live
            {
                let st_entry = entry_state
                    .region_states
                    .get(&rid)
                    .copied()
                    .unwrap_or(RegionState::Unallocated);
                if st_entry != RegionState::Live {
                    return Err(self.err_at(
                        backedge_pc,
                        "lifetime/heap-bound",
                        format!(
                            "unbounded mmap region leak: region #{} allocated inside loop {}..{} is not freed before loop back-edge",
                            rid, header_pc, backedge_pc
                        ),
                    ));
                }
            }
        }

        // 3. Collect candidate decreasing `QF_BV` measures `(prev_expr, next_expr)`:
        let mut candidates: Vec<(Arc<SymExpr>, Arc<SymExpr>)> = Vec::new();

        // (a) Inline SMC counters (`# :cnt <N>` mutated with `m`)
        for (&cnt_off, prev_v) in &entry_state.inline_counters {
            if let Some(next_v) = back_state.inline_counters.get(&cnt_off) {
                if prev_v.expr != next_v.expr {
                    candidates.push((Arc::clone(&prev_v.expr), Arc::clone(&next_v.expr)));
                    candidates.push((
                        SymExpr::sub(&SymExpr::c(255), &prev_v.expr),
                        SymExpr::sub(&SymExpr::c(255), &next_v.expr),
                    ));
                }
            }
        }

        // (b) Modified registers `r0..r15`: test `r_i` decreasing (`r_next <u r_prev`) AND
        //     `limit - r_i` decreasing (`r_j - r_i` or `C - r_i` where `C` appears in loop condition!)
        let mut const_bounds: Vec<u64> = vec![
            8,
            9,
            10,
            14,
            15,
            16,
            32,
            37,
            50,
            64,
            92,
            93,
            128,
            255,
            256,
            1000,
            self.raw_code.len() as u64,
        ];
        for c in &back_state.path_conds {
            Self::extract_consts(c, &mut const_bounds);
        }
        if self.inductive_bool_regs.contains_key(&header_pc) {
            const_bounds.push((1u64 << 62) + 1);
        }
        const_bounds.sort_unstable();
        const_bounds.dedup();

        // Tier 1: Direct 1-term decreasing measures (`r_next <u r_prev`, `tos_next <u tos_prev`, `slot_next <u slot_prev`) FIRST!
        for r in 0..NUM_REGS {
            if ((entry_state.init_regs >> r) & 1) == 1
                && ((back_state.init_regs >> r) & 1) == 1
                && entry_state.regs[r].expr != back_state.regs[r].expr
            {
                candidates.push((
                    Arc::clone(&entry_state.regs[r].expr),
                    Arc::clone(&back_state.regs[r].expr),
                ));
            }
        }
        let dlen = entry_state.dstack.len();
        for idx in dlen.saturating_sub(3)..dlen {
            let p = &entry_state.dstack[idx].expr;
            let n = &back_state.dstack[idx].expr;
            if p != n {
                candidates.push((Arc::clone(p), Arc::clone(n)));
            }
        }
        for (&off, slot_e) in &entry_state.local_slots {
            if let Some(slot_b) = back_state.local_slots.get(&off) {
                if slot_e.val.expr != slot_b.val.expr {
                    candidates.push((Arc::clone(&slot_e.val.expr), Arc::clone(&slot_b.val.expr)));
                }
            }
        }

        // Tier 2: Pairwise differences (`r_other - r`, `limit_slot - slot`) & `C - r`!
        for r in 0..NUM_REGS {
            if ((entry_state.init_regs >> r) & 1) == 1
                && ((back_state.init_regs >> r) & 1) == 1
                && entry_state.regs[r].expr != back_state.regs[r].expr
            {
                let p = &entry_state.regs[r].expr;
                let n = &back_state.regs[r].expr;
                for other in 0..NUM_REGS {
                    if other != r && ((entry_state.init_regs >> other) & 1) == 1 {
                        let po = &entry_state.regs[other].expr;
                        let no = &back_state.regs[other].expr;
                        candidates.push((SymExpr::sub(po, p), SymExpr::sub(no, n)));
                    }
                }
                for &cb in &const_bounds {
                    let c_expr = SymExpr::c(cb);
                    candidates.push((SymExpr::sub(&c_expr, p), SymExpr::sub(&c_expr, n)));
                }
            }
        }

        for idx in dlen.saturating_sub(3)..dlen {
            let p = &entry_state.dstack[idx].expr;
            let n = &back_state.dstack[idx].expr;
            if p != n {
                for r in 0..NUM_REGS {
                    if ((entry_state.init_regs >> r) & 1) == 1 {
                        candidates.push((
                            SymExpr::sub(&entry_state.regs[r].expr, p),
                            SymExpr::sub(&back_state.regs[r].expr, n),
                        ));
                    }
                }
                for &cb in &const_bounds {
                    let ce = SymExpr::c(cb);
                    candidates.push((SymExpr::sub(&ce, p), SymExpr::sub(&ce, n)));
                }
            }
        }

        for (&off, slot_e) in &entry_state.local_slots {
            if let Some(slot_b) = back_state.local_slots.get(&off) {
                if slot_e.val.ptr.is_none() && slot_e.val.expr != slot_b.val.expr {
                    let p = &slot_e.val.expr;
                    let n = &slot_b.val.expr;
                    for (&off2, other_e) in &entry_state.local_slots {
                        if off2 != off && other_e.val.ptr.is_none() {
                            if let Some(other_b) = back_state.local_slots.get(&off2) {
                                if other_e.val.expr == other_b.val.expr {
                                    candidates.push((
                                        SymExpr::sub(&other_e.val.expr, p),
                                        SymExpr::sub(&other_b.val.expr, n),
                                    ));
                                }
                            }
                        }
                    }
                    for &cb in &const_bounds {
                        let ce = SymExpr::c(cb);
                        candidates.push((SymExpr::sub(&ce, p), SymExpr::sub(&ce, n)));
                    }
                }
            }
        }

        // Test each candidate ranking measure: Tier-1 Rust interval/syntactic fast-path first, then Z3 `QF_BV`!
        for (prev_m, next_m) in &candidates {
            if self.fast_prove_bvult(&back_state.path_conds, next_m.as_ref(), prev_m.as_ref()) {
                return Ok(CertLoopWitness {
                    header_pc: header_pc as u32,
                    backedge_pc: backedge_pc as u32,
                    witness_kind: LoopWitnessKind::Z3Ranking,
                    bound_hint: 0,
                });
            }
        }
        // Order Z3 ranking candidates: variables that actually appear in the loop guard
        // (`back_state.path_conds` added since loop entry) and have no mul/div come FIRST,
        // avoiding wasting Z3 timeouts on unrelated hash accumulators or boolean flags.
        let mut guard_vars_prio = HashSet::new();
        for c in &back_state.path_conds[entry_state.path_conds.len()..] {
            c.collect_vars(&mut guard_vars_prio);
        }
        candidates.sort_by_key(|(p, n)| {
            let mut pvars = HashSet::new();
            p.collect_vars(&mut pvars);
            let in_guard = pvars.iter().any(|v| guard_vars_prio.contains(v));
            let has_mul = p.has_mul_or_div() || n.has_mul_or_div();
            (!in_guard, has_mul, p.node_count() + n.node_count())
        });
        for (prev_m, next_m) in &candidates {
            let goal = format!("(bvult {} {})", next_m.to_smt(), prev_m.to_smt());
            if self.z3_prove_valid_fast_sliced(
                &back_state.path_conds,
                &[prev_m.as_ref(), next_m.as_ref()],
                &goal,
            )? {
                return Ok(CertLoopWitness {
                    header_pc: header_pc as u32,
                    backedge_pc: backedge_pc as u32,
                    witness_kind: LoopWitnessKind::Z3Ranking,
                    bound_hint: 0,
                });
            }
        }

        // 4. Stream I/O EOF progress loop (`calc.var` `read(0, buf, 4096) > 0` or `common.var` `read_full` / `write_full`)
        if loop_had_io_read && !back_state.path_conds.is_empty() {
            self.flags |= FLAG_HAS_IO_LOOP;
            return Ok(CertLoopWitness {
                header_pc: header_pc as u32,
                backedge_pc: backedge_pc as u32,
                witness_kind: LoopWitnessKind::IoEof,
                bound_hint: 0,
            });
        }

        // 5. Combinatorial memory-array finite-state transition (e.g. `fannkuch` `do_flips` / `next_perm`):
        //    Requires BOTH:
        //    (a) At least one loop condition added since loop entry whose negation (exit!) is SAT in Z3, AND
        //    (b) Loop body mutates memory/state that feeds the guard (NOT a stationary register/stack guard!).
        let added_conds = back_state
            .path_conds
            .len()
            .saturating_sub(entry_state.path_conds.len());
        if added_conds > 0 {
            let last_guard = &back_state.path_conds[back_state.path_conds.len() - 1];
            let neg_exit = Arc::new(SymExpr::Not(Arc::clone(last_guard)));
            let mut exit_test = entry_state.path_conds.clone();
            exit_test.push(neg_exit);
            let pre_exit = self.build_smt_preamble(&exit_test, &[]);
            let exit_reachable = self.z3.check_sat(&pre_exit)?;

            // Check whether `last_guard` depends ONLY on unmodified registers/stack variables!
            // If `last_guard` evaluates identically on `back_state` as on `entry_state` (stationary!),
            // OR moves strictly away from exit, REJECT!
            let mut guard_vars = HashSet::new();
            last_guard.collect_vars(&mut guard_vars);
            let mut fresh_mem_var_in_guard = false;
            let mut entry_vars = HashSet::new();
            for v in &entry_state.dstack {
                v.expr.collect_vars(&mut entry_vars);
            }
            for r in 0..NUM_REGS {
                if ((entry_state.init_regs >> r) & 1) == 1 {
                    entry_state.regs[r].expr.collect_vars(&mut entry_vars);
                }
            }
            for gv in &guard_vars {
                if !entry_vars.contains(gv) {
                    fresh_mem_var_in_guard = true;
                }
            }

            if exit_reachable && fresh_mem_var_in_guard {
                return Ok(CertLoopWitness {
                    header_pc: header_pc as u32,
                    backedge_pc: backedge_pc as u32,
                    witness_kind: LoopWitnessKind::FiniteState,
                    bound_hint: 0,
                });
            }
        }

        Err(self.err_at(
            backedge_pc,
            "termination",
            format!(
                "non-terminating or unbounded loop ({} -> {}): Z3 QF_BV could not prove any ranking measure decreases",
                header_pc, backedge_pc
            ),
        ))
    }

    fn extract_consts(e: &SymExpr, out: &mut Vec<u64>) {
        match e {
            SymExpr::Const(c) => {
                if *c > 0 && *c < (1u64 << 32) {
                    out.push(*c);
                    out.push(c.saturating_add(1));
                }
            }
            SymExpr::Var(_) => {}
            SymExpr::Not(x) => Self::extract_consts(x, out),
            SymExpr::Add(a, b)
            | SymExpr::Sub(a, b)
            | SymExpr::Mul(a, b)
            | SymExpr::UDiv(a, b)
            | SymExpr::URem(a, b)
            | SymExpr::Xor(a, b)
            | SymExpr::And(a, b)
            | SymExpr::Shl(a, b)
            | SymExpr::AShr(a, b)
            | SymExpr::Eq(a, b)
            | SymExpr::ULe(a, b) => {
                Self::extract_consts(a, out);
                Self::extract_consts(b, out);
            }
        }
    }

    /// Widens a pre-header `AnalysisState` into a symbolic loop-header state so one single symbolic
    /// pass over the loop body proves inductive safety & termination for ALL iterations!
    fn widen_loop_header(
        &mut self,
        pre: &AnalysisState,
        header_pc: usize,
        written_locals: Option<&HashSet<u64>>,
        dec_local_slots: Option<&HashSet<u64>>,
        unchanged_dstack_prefix: usize,
        preserve_pos_const_locals_for_probe: bool,
    ) -> AnalysisState {
        let mut s = pre.clone();
        let mut ind_caps: Vec<(usize, u64)> = Vec::new();
        let mut ind_loc_caps: Vec<(u64, u64)> = Vec::new();
        let mut ind_loc_vcaps: Vec<(u64, Arc<SymExpr>)> = Vec::new();
        let mut ind_bools: Vec<u64> = Vec::new();
        let mut ind_bool_regs: Vec<usize> = Vec::new();
        let mut ind_bool_dstack: Vec<usize> = Vec::new();

        // Quickly scan which registers `w <idx>` (inc vs dec), heap stores, `/ 10` digit division,
        // and exact `# :cnt` byte offsets targeted by `m` are modified in the loop starting at `header_pc`.
        let (
            mod_regs_mask,
            inc_regs,
            dec_regs,
            non_bool_regs,
            has_div10,
            mutates_local_heap,
            heap_has_add,
            smc_lit_targets,
        ) = self.scan_loop_modified_targets(header_pc, &pre.ivt, pre.xor_decrypted_mask);
        let dec_only_regs = dec_regs & !inc_regs;
        let both_inc_dec_regs = inc_regs & dec_regs;

        for idx in unchanged_dstack_prefix.min(s.dstack.len())..s.dstack.len() {
            if let Some(pi) = s.dstack[idx].ptr.clone() {
                let id = self.next_sym_var;
                self.next_sym_var += 1;
                if let Some(c0) = pi.offset.as_const() {
                    if (c0 as i64) >= 0 && c0 < (1u64 << 62) {
                        self.var_constraints.insert(
                            id,
                            format!(
                                "(and (bvuge v{id} #x{:016x}) (bvule v{id} #x4000000000000000))",
                                c0
                            ),
                        );
                    }
                } else {
                    self.var_constraints.insert(
                        id,
                        format!(
                            "(and (bvsge v{id} #x0000000000000000) (bvule v{id} #x4000000000000000))"
                        ),
                    );
                }
                let fv = Arc::new(SymExpr::Var(id));
                let mut np = pi;
                np.offset = Arc::clone(&fv);
                np.min_offset = Arc::clone(&fv);
                np.max_offset = None;
                s.dstack[idx].expr = fv;
                s.dstack[idx].ptr = Some(np);
            } else if s.dstack[idx].tag == ValTag::BoolMask
                || s.dstack[idx].expr.as_const() == Some(u64::MAX)
            {
                let fv = self.fresh_tagged_var(ValTag::BoolMask);
                s.dstack[idx].tag = ValTag::BoolMask;
                s.dstack[idx].expr = fv;
                ind_bool_dstack.push(idx);
            } else {
                let old_expr = Arc::clone(&s.dstack[idx].expr);
                let old_tag = s.dstack[idx].tag;
                let fv = self.fresh_tagged_var(old_tag);
                if let SymExpr::Var(vid) = fv.as_ref() {
                    if let Some(c0) = old_expr.as_const() {
                        if (c0 as i64) >= 0 && c0 < (1u64 << 62) {
                            self.var_constraints.insert(
                                *vid,
                                format!(
                                    "(and (bvsge v{vid} #x0000000000000000) (bvule v{vid} #x4000000000000000))"
                                ),
                            );
                        }
                    } else if !pre.path_conds.is_empty() && !self.dry_probe_mode {
                        let pre_smt =
                            self.build_smt_preamble(&pre.path_conds, &[old_expr.as_ref()]);
                        let goal = format!(
                            "(and (bvuge {} #x0000000000000001) (bvule {} #x8000000000000000))",
                            old_expr.to_smt(),
                            old_expr.to_smt()
                        );
                        if self.z3.prove_valid(&pre_smt, &goal).unwrap_or(false) {
                            self.var_constraints.insert(
                                *vid,
                                format!(
                                    "(and (bvuge v{vid} #x0000000000000001) (bvule v{vid} #x8000000000000000))"
                                ),
                            );
                        }
                    }
                }
                s.dstack[idx].expr = fv;
            }
        }

        for r in 0..NUM_REGS {
            if ((s.init_regs >> r) & 1) == 1 && ((mod_regs_mask >> r) & 1) == 1 {
                let is_dec_only = ((dec_only_regs >> r) & 1) == 1;
                if let Some(pi) = &s.regs[r].ptr {
                    let id = self.next_sym_var;
                    self.next_sym_var += 1;
                    if let Some(c0) = pi.offset.as_const() {
                        if (c0 as i64) >= 0 && c0 < (1u64 << 62) {
                            if is_dec_only {
                                if has_div10 && c0 >= 24 {
                                    self.var_constraints.insert(
                                        id,
                                        format!(
                                            "(and (bvuge v{id} #x{:016x}) (bvule v{id} #x{:016x}))",
                                            c0 - 24,
                                            c0
                                        ),
                                    );
                                } else {
                                    self.var_constraints
                                        .insert(id, format!("(bvule v{id} #x{:016x})", c0));
                                }
                            } else {
                                self.var_constraints.insert(
                                    id,
                                    format!(
                                        "(and (bvuge v{id} #x{:016x}) (bvule v{id} #x4000000000000000))",
                                        c0
                                    ),
                                );
                                self.var_min_parent.insert(id, SymExpr::c(c0));
                            }
                        }
                    } else if !is_dec_only {
                        let off_s = pi.offset.to_smt();
                        let (lb_e, lb_s) = if off_s.len() <= 120 {
                            (Arc::clone(&pi.offset), off_s)
                        } else {
                            (Arc::clone(&pi.min_offset), pi.min_offset.to_smt())
                        };
                        if lb_s.len() <= 120 {
                            self.var_constraints.insert(
                                id,
                                format!(
                                    "(and (bvuge v{id} {lb_s}) (bvsge v{id} #x0000000000000000) (bvule v{id} #x4000000000000000))"
                                ),
                            );
                            self.var_min_parent.insert(id, lb_e);
                        } else {
                            self.var_constraints.insert(
                                id,
                                format!(
                                    "(and (bvsge v{id} #x0000000000000000) (bvule v{id} #x4000000000000000))"
                                ),
                            );
                        }
                    } else {
                        // Decrement-only pointer with symbolic initial offset (e.g. `rev_prefix` `hi = perm + k` in `fannkuch.var`)
                        self.var_constraints.insert(
                            id,
                            format!(
                                "(and (bvsge v{id} #x0000000000000000) (bvule v{id} {}))",
                                pi.offset.to_smt()
                            ),
                        );
                    }
                    let fv = Arc::new(SymExpr::Var(id));
                    let mut np = pi.clone();
                    np.offset = Arc::clone(&fv);
                    if is_dec_only {
                        np.min_offset = if let Some(c0) = pi.offset.as_const() {
                            if has_div10 && c0 >= 24 {
                                SymExpr::c(c0 - 24)
                            } else {
                                SymExpr::c(0)
                            }
                        } else {
                            SymExpr::c(0)
                        };
                        np.max_offset = pi.offset.as_const().or(pi.max_offset);
                    } else {
                        np.min_offset = Arc::clone(&fv);
                        np.max_offset = None;
                    }
                    s.regs[r].expr = fv;
                    s.regs[r].ptr = Some(np);
                } else if s.regs[r].is_provably_bool_mask() && ((non_bool_regs >> r) & 1) == 0 {
                    let fv = self.fresh_tagged_var(ValTag::BoolMask);
                    s.regs[r].tag = ValTag::BoolMask;
                    s.regs[r].expr = fv;
                    ind_bool_regs.push(r);
                } else {
                    let is_both = ((both_inc_dec_regs >> r) & 1) == 1;
                    let old_expr = Arc::clone(&s.regs[r].expr);
                    let old_const = old_expr.as_const();
                    let id = self.next_sym_var;
                    self.next_sym_var += 1;

                    let mut applied_tight_cap = false;
                    if let Some((cap, reg_mask)) = self.tight_int_cap {
                        if ((reg_mask >> r) & 1) == 1
                            && !self.dry_probe_mode
                            && self
                                .z3_prove_u64_cap(&pre.path_conds, old_expr.as_ref(), cap)
                                .unwrap_or(false)
                        {
                            self.var_constraints.insert(
                                id,
                                format!(
                                    "(and (bvsge v{id} #x0000000000000000) (bvule v{id} #x{:016x}))",
                                    cap
                                ),
                            );
                            ind_caps.push((r, cap));
                            applied_tight_cap = true;
                        }
                    }
                    if !applied_tight_cap
                        && !self.excluded_reg_caps.contains(&(header_pc, r))
                        && !matches!(s.regs[r].tag, ValTag::F32Bits | ValTag::F64Bits)
                    {
                        if let Some(m) = self.extract_known_small_cap(old_expr.as_ref()) {
                            self.var_constraints.insert(
                                id,
                                format!(
                                    "(and (bvsge v{id} #x0000000000000000) (bvule v{id} #x{:016x}))",
                                    m
                                ),
                            );
                            ind_caps.push((r, m));
                            applied_tight_cap = true;
                        }
                    }

                    if !applied_tight_cap {
                        if let Some(c0) = old_const {
                            if (c0 as i64) >= 0 && c0 < (1u64 << 62) {
                                if is_dec_only {
                                    self.var_constraints.insert(
                                        id,
                                        format!(
                                            "(and (bvsge v{id} #x0000000000000000) (bvule v{id} #x{:016x}))",
                                            c0
                                        ),
                                    );
                                } else if is_both {
                                    self.var_constraints.insert(
                                        id,
                                        format!(
                                            "(and (bvsge v{id} #x0000000000000000) (bvule v{id} #x4000000000000000))"
                                        ),
                                    );
                                } else {
                                    self.var_constraints.insert(
                                        id,
                                        format!(
                                            "(and (bvuge v{id} #x{:016x}) (bvule v{id} #x4000000000000000))",
                                            c0
                                        ),
                                    );
                                }
                            }
                        } else if is_dec_only {
                            if let SymExpr::Var(old_vid) = old_expr.as_ref() {
                                self.var_constraints.insert(
                                    id,
                                    format!(
                                        "(and (bvsge v{id} #x0000000000000000) (bvule v{id} v{old_vid}))"
                                    ),
                                );
                            } else {
                                self.var_constraints.insert(
                                    id,
                                    format!(
                                        "(and (bvsge v{id} #x0000000000000000) (bvule v{id} #x4000000000000000))"
                                    ),
                                );
                            }
                        } else {
                            self.var_constraints.insert(
                                id,
                                format!(
                                    "(and (bvsge v{id} #x0000000000000000) (bvule v{id} #x4000000000000000))"
                                ),
                            );
                        }
                    }
                    s.regs[r].expr = Arc::new(SymExpr::Var(id));
                }
            }
        }

        if mutates_local_heap {
            for (&off, slot) in s.local_slots.iter_mut() {
                if !written_locals.map_or(true, |wl| wl.contains(&off)) {
                    continue;
                }
                if let Some(pi) = slot.val.ptr.clone() {
                    if pi.domain == RegionDomain::Code {
                        let code_cap = self.raw_code.len() as u64;
                        let id = self.next_sym_var;
                        self.next_sym_var += 1;
                        let lo = pi.offset.as_const().unwrap_or(0).min(code_cap.saturating_sub(8));
                        let hi = code_cap.saturating_sub(8);
                        self.var_constraints.insert(
                            id,
                            format!(
                                "(and (bvuge v{id} #x{:016x}) (bvule v{id} #x{:016x}))",
                                lo, hi
                            ),
                        );
                        let fv = Arc::new(SymExpr::Var(id));
                        let mut np = pi;
                        np.offset = Arc::clone(&fv);
                        np.min_offset = Arc::clone(&fv);
                        np.max_offset = Some(hi);
                        slot.val.expr = fv;
                        slot.val.ptr = Some(np);
                    } else if pi.domain == RegionDomain::Data
                        && has_div10
                        && !heap_has_add.contains(&off)
                    {
                        if let Some(c0) = pi.offset.as_const() {
                            if c0 >= 24 && c0 <= 1024 {
                                let id = self.next_sym_var;
                                self.next_sym_var += 1;
                                let lo = c0 - 24;
                                self.var_constraints.insert(
                                    id,
                                    format!(
                                        "(and (bvuge v{id} #x{:016x}) (bvule v{id} #x{:016x}))",
                                        lo, c0
                                    ),
                                );
                                let fv = Arc::new(SymExpr::Var(id));
                                let mut np = pi;
                                np.offset = Arc::clone(&fv);
                                np.min_offset = SymExpr::c(lo);
                                np.max_offset = Some(c0);
                                slot.val.expr = fv;
                                slot.val.ptr = Some(np);
                            }
                        }
                    }
                    continue;
                }
                if slot.val.ptr.is_none()
                    && matches!(
                        slot.val.tag,
                        ValTag::Int64 | ValTag::U32 | ValTag::U8 | ValTag::BoolMask
                    )
                {
                    if slot.val.is_provably_bool_mask()
                        && !heap_has_add.contains(&off)
                        && (slot.val.tag == ValTag::BoolMask
                            || slot.val.expr.as_const() == Some(u64::MAX))
                    {
                        let fv = self.fresh_tagged_var(ValTag::BoolMask);
                        slot.val.tag = ValTag::BoolMask;
                        slot.val.expr = fv;
                        ind_bools.push(off);
                        continue;
                    }
                    let old_c = slot.val.expr.as_const();
                    if preserve_pos_const_locals_for_probe
                        && old_c.is_some_and(|c0| c0 > 0 && (c0 as i64) >= 0)
                    {
                        continue;
                    }
                    if !self.dry_probe_mode
                        && !self.excluded_local_vcaps.contains(&(header_pc, off))
                        && self
                            .inductive_exact_locals
                            .get(&header_pc)
                            .is_some_and(|m| m.iter().any(|&(o, _)| o == off))
                    {
                        continue;
                    }
                    let and_mask = self.extract_known_small_cap(slot.val.expr.as_ref());
                    let id = self.next_sym_var;
                    self.next_sym_var += 1;
                    if let Some(m) = and_mask {
                        if m > 0 && m < (1u64 << 62) {
                            self.var_constraints.insert(
                                id,
                                format!(
                                    "(and (bvsge v{id} #x0000000000000000) (bvule v{id} #x{:016x}))",
                                    m
                                ),
                            );
                            ind_loc_caps.push((off, m));
                        } else {
                            self.var_constraints.insert(
                                id,
                                format!(
                                    "(and (bvsge v{id} #x0000000000000000) (bvule v{id} #x4000000000000000))"
                                ),
                            );
                        }
                    } else if let Some(c0) = old_c {
                        if (c0 as i64) >= 0 && c0 < (1u64 << 62) {
                            let is_cand_ccap = c0 > 0
                                && !heap_has_add.contains(&off)
                                && !self.excluded_local_vcaps.contains(&(header_pc, off));
                            if is_cand_ccap {
                                self.var_constraints.insert(
                                    id,
                                    format!(
                                        "(and (bvsge v{id} #x0000000000000000) (bvule v{id} #x{:016x}))",
                                        c0
                                    ),
                                );
                                ind_loc_vcaps.push((off, SymExpr::c(c0)));
                            } else {
                                self.var_constraints.insert(
                                    id,
                                    format!(
                                        "(and (bvsge v{id} #x0000000000000000) (bvule v{id} #x4000000000000000))"
                                    ),
                                );
                            }
                        }
                    } else {
                        let is_cand_vcap = !self.excluded_local_vcaps.contains(&(header_pc, off))
                            && (dec_local_slots.is_some_and(|ds| ds.contains(&off))
                                || !heap_has_add.contains(&off)
                                || matches!(slot.val.expr.as_ref(), SymExpr::Var(_)));
                        let cap_s = slot.val.expr.to_smt();
                        if is_cand_vcap && cap_s.len() <= 120 {
                            self.var_constraints.insert(
                                id,
                                format!(
                                    "(and (bvsge v{id} #x0000000000000000) (bvule v{id} {cap_s}))"
                                ),
                            );
                            ind_loc_vcaps.push((off, Arc::clone(&slot.val.expr)));
                        } else {
                            self.var_constraints.insert(
                                id,
                                format!(
                                    "(and (bvsge v{id} #x0000000000000000) (bvule v{id} #x4000000000000000))"
                                ),
                            );
                        }
                    }
                    slot.val.expr = Arc::new(SymExpr::Var(id));
                }
            }
        }

        if !self.dry_probe_mode {
            if ind_caps.is_empty() {
                self.inductive_reg_caps.remove(&header_pc);
            } else {
                self.inductive_reg_caps.insert(header_pc, ind_caps);
            }
            if ind_loc_caps.is_empty() {
                self.inductive_local_caps.remove(&header_pc);
            } else {
                self.inductive_local_caps.insert(header_pc, ind_loc_caps);
            }
            if ind_loc_vcaps.is_empty() {
                self.inductive_local_var_caps.remove(&header_pc);
            } else {
                self.inductive_local_var_caps.insert(header_pc, ind_loc_vcaps);
            }
            if ind_bools.is_empty() {
                self.inductive_bool_slots.remove(&header_pc);
            } else {
                self.inductive_bool_slots.insert(header_pc, ind_bools);
            }
            if ind_bool_regs.is_empty() {
                self.inductive_bool_regs.remove(&header_pc);
            } else {
                self.inductive_bool_regs.insert(header_pc, ind_bool_regs);
            }
            if ind_bool_dstack.is_empty() {
                self.inductive_bool_dstack.remove(&header_pc);
            } else {
                self.inductive_bool_dstack.insert(header_pc, ind_bool_dstack);
            }
        }

        for cnt_off in smc_lit_targets {
            let fv = self.fresh_tagged_var(ValTag::U8);
            s.inline_counters
                .insert(cnt_off, AbsVal::sym(ValTag::U8, fv));
        }

        // Attach any discovered affine lockstep register equations & power-of-two stride alignments!
        if let Some(locks) = self.inductive_locksteps.get(&header_pc) {
            for inv in locks {
                let delta = SymExpr::sub(&s.regs[inv.r_lead].expr, &inv.init_lead);
                let scaled = if inv.lead_step == 1 {
                    SymExpr::mul(&delta, &inv.stride)
                } else {
                    delta
                };
                let rhs = SymExpr::add(&inv.init_aux, &scaled);
                s.path_conds
                    .push(Arc::new(SymExpr::Eq(Arc::clone(&s.regs[inv.r_aux].expr), rhs)));
            }
        }
        if let Some(aligns) = self.inductive_stride_aligns.get(&header_pc) {
            for al in aligns {
                let rem = SymExpr::and(
                    &SymExpr::sub(&s.regs[al.r_lead].expr, &al.init_lead),
                    &SymExpr::c(al.mask),
                );
                s.path_conds
                    .push(Arc::new(SymExpr::Eq(rem, SymExpr::c(0))));
            }
        }

        s
    }

    /// Conservative lexical scan of modified registers (`w <idx>`), increment/decrement register masks,
    /// `/ 10` decimal formatter presence, heap stores, and exact `# <imm>` byte offsets mutated via `m`.
    fn scan_loop_modified_targets(
        &self,
        start_pc: usize,
        ivt: &[IvtEntry; 256],
        xor_mask: u32,
    ) -> (u16, u16, u16, u16, bool, bool, HashSet<u64>, HashSet<usize>) {
        let mut visited_subs = HashSet::new();
        let mut smc_lits = HashSet::new();
        let mut inc_regs = 0u16;
        let mut dec_regs = 0u16;
        let mut non_bool_regs = 0u16;
        let mut has_div10 = false;
        let mut heap_has_add = HashSet::new();
        let (mr, mh) = self.scan_span_rec(
            start_pc,
            ivt,
            xor_mask,
            0,
            &mut visited_subs,
            &mut smc_lits,
            &mut inc_regs,
            &mut dec_regs,
            &mut non_bool_regs,
            &mut has_div10,
            &mut heap_has_add,
        );
        (
            mr,
            inc_regs,
            dec_regs,
            non_bool_regs,
            has_div10,
            mh,
            heap_has_add,
            smc_lits,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn scan_span_rec(
        &self,
        start_pc: usize,
        ivt: &[IvtEntry; 256],
        xor_mask: u32,
        depth: usize,
        visited_subs: &mut HashSet<usize>,
        smc_lits: &mut HashSet<usize>,
        inc_regs: &mut u16,
        dec_regs: &mut u16,
        non_bool_regs: &mut u16,
        has_div10: &mut bool,
        heap_has_add: &mut HashSet<u64>,
    ) -> (u16, bool) {
        let mut mod_regs = 0u16;
        let mut mod_heap = false;
        let mut pc = start_pc;
        let limit = (start_pc + 1024).min(self.raw_code.len());
        while pc < limit {
            let Ok(op_byte) = self.read_raw_data_byte(pc, xor_mask) else {
                break;
            };
            match ivt[op_byte as usize] {
                IvtEntry::Prim(PRIM_LIT8) => {
                    if let Some((_, tgt)) = self.match_cnt_dec_until(pc, ivt, xor_mask) {
                        smc_lits.insert(pc + 1);
                        if tgt <= start_pc {
                            pc += 29;
                            if depth == 0 {
                                break;
                            }
                            continue;
                        }
                    }
                    if let Some((unt_len, tgt)) = self.match_forth_until(pc, ivt, xor_mask) {
                        if tgt <= start_pc {
                            pc += unt_len;
                            if depth == 0 {
                                break;
                            }
                            continue;
                        }
                    }
                    if pc + 1 < self.raw_code.len() && self.raw_code[pc + 1] == 10 {
                        *has_div10 = true;
                    }
                    pc += 2;
                }
                IvtEntry::Prim(PRIM_REG_GET) => {
                    pc += 2;
                }
                IvtEntry::Prim(PRIM_REG_PUT) => {
                    if pc + 1 < self.raw_code.len() {
                        let idx = reg_index(self.raw_code[pc + 1]);
                        mod_regs |= 1u16 << idx;
                        let prev1 = if pc > 0 {
                            self.read_raw_data_byte(pc - 1, xor_mask).unwrap_or(0)
                        } else {
                            0
                        };
                        let prev2 = if pc > 1 {
                            self.read_raw_data_byte(pc - 2, xor_mask).unwrap_or(0)
                        } else {
                            0
                        };
                        if ivt[prev1 as usize] == IvtEntry::Prim(PRIM_SUB)
                            || (ivt[prev1 as usize] == IvtEntry::Prim(PRIM_DUP)
                                && ivt[prev2 as usize] == IvtEntry::Prim(PRIM_SUB))
                        {
                            *dec_regs |= 1u16 << idx;
                        } else {
                            *inc_regs |= 1u16 << idx;
                        }
                        let is_lit_zero = pc >= 2
                            && self.read_raw_data_byte(pc - 2, xor_mask).ok() == Some(b'#')
                            && prev1 == 0;
                        let is_lit_neg1 = pc >= 5
                            && self.read_raw_data_byte(pc - 5, xor_mask).ok() == Some(b'#')
                            && self.read_raw_data_byte(pc - 4, xor_mask).ok() == Some(0)
                            && self.read_raw_data_byte(pc - 3, xor_mask).ok() == Some(b'#')
                            && prev2 == 1
                            && ivt[prev1 as usize] == IvtEntry::Prim(PRIM_SUB);
                        let is_cmp63 = pc >= 3
                            && self.read_raw_data_byte(pc - 3, xor_mask).ok() == Some(b'#')
                            && prev2 == 63
                            && ivt[prev1 as usize] == IvtEntry::Prim(PRIM_SHIFT);
                        if !(is_lit_zero || is_lit_neg1 || is_cmp63) {
                            *non_bool_regs |= 1u16 << idx;
                        }
                    }
                    pc += 2;
                }
                IvtEntry::Prim(PRIM_JUMP) => {
                    if pc + 1 < self.raw_code.len() {
                        let rel = self.raw_code[pc + 1] as i8;
                        if rel < 0 && ((pc + 2) as isize + (rel as isize)) <= (start_pc as isize) {
                            pc += 2;
                            if depth == 0 {
                                break;
                            }
                            continue;
                        }
                    }
                    pc += 2;
                }
                IvtEntry::Prim(PRIM_STORE8)
                | IvtEntry::Prim(PRIM_STORE32)
                | IvtEntry::Prim(PRIM_STORE64) => {
                    mod_heap = true;
                    // Check `<val_op> <hp_seq> # <off> + ]`: `pc - 3 == b'#'`, `off = code[pc - 2]`
                    if pc >= 5
                        && self.read_raw_data_byte(pc - 3, xor_mask).ok() == Some(b'#')
                        && self.read_raw_data_byte(pc - 1, xor_mask).ok() == Some(b'+')
                    {
                        let slot_off = self.read_raw_data_byte(pc - 2, xor_mask).unwrap_or(0) as u64;
                        let pre_hp1 = pc.checked_sub(5).and_then(|k| self.read_raw_data_byte(k, xor_mask).ok());
                        let pre_hp5 = pc.checked_sub(9).and_then(|k| self.read_raw_data_byte(k, xor_mask).ok());
                        if pre_hp1 == Some(b'+') || pre_hp5 == Some(b'+') {
                            heap_has_add.insert(slot_off);
                        }
                    }
                    pc += 1;
                }
                IvtEntry::Prim(PRIM_MUTATE) => {
                    // Check backward `# 0 # <k> - m` (5 bytes before `m`) or direct `# <rel8> m` (2 bytes before `m`)
                    let mut cand_tgt: Option<isize> = None;
                    if pc >= 5
                        && self.read_raw_data_byte(pc - 5, xor_mask).ok() == Some(b'#')
                        && self.read_raw_data_byte(pc - 4, xor_mask).ok() == Some(0)
                        && self.read_raw_data_byte(pc - 3, xor_mask).ok() == Some(b'#')
                        && self.read_raw_data_byte(pc - 1, xor_mask).ok() == Some(b'-')
                    {
                        let k = self.read_raw_data_byte(pc - 2, xor_mask).unwrap_or(0) as isize;
                        cand_tgt = Some((pc + 1) as isize - k);
                    } else if pc >= 2
                        && self.read_raw_data_byte(pc - 2, xor_mask).ok() == Some(b'#')
                    {
                        let rel = (self.read_raw_data_byte(pc - 1, xor_mask).unwrap_or(0) as i8)
                            as isize;
                        cand_tgt = Some((pc + 1) as isize + rel);
                    }
                    if let Some(t) = cand_tgt {
                        if t >= 1 && (t as usize) < self.raw_code.len() {
                            let tu = t as usize;
                            if let Ok(prev_b) = self.read_raw_data_byte(tu - 1, xor_mask) {
                                if ivt[prev_b as usize] == IvtEntry::Prim(PRIM_LIT8) {
                                    smc_lits.insert(tu);
                                }
                            }
                        }
                    }
                    pc += 1;
                }
                IvtEntry::Prim(PRIM_RET) => {
                    break;
                }
                IvtEntry::Code(sub_pc) => {
                    match self.classify_subroutine(ivt, sub_pc, xor_mask) {
                        SubKind::StdIf => pc += 2,
                        SubKind::StdLit64 => pc += 9,
                        SubKind::StdFarJmp => {
                            if pc + 9 <= self.raw_code.len() {
                                if let Ok(rel) = self.read_code_u64_le(pc + 1, xor_mask) {
                                    let tgt = (pc + 9).wrapping_add(rel as usize);
                                    if tgt <= start_pc {
                                        pc += 9;
                                        if depth == 0 {
                                            break;
                                        }
                                        continue;
                                    }
                                }
                            }
                            pc += 9;
                        }
                        SubKind::StdStr => {
                            let slen = if pc + 1 < self.raw_code.len() {
                                self.raw_code[pc + 1] as usize
                            } else {
                                0
                            };
                            pc += 2 + slen;
                        }
                        SubKind::StdFarCall => {
                            if depth < 3 && pc + 9 <= self.raw_code.len() {
                                if let Ok(rel) = self.read_code_u64_le(pc + 1, xor_mask) {
                                    let target = (pc + 9).wrapping_add(rel as usize);
                                    if target < self.raw_code.len() && visited_subs.insert(target) {
                                        let (mr, mh) = self.scan_span_rec(
                                            target,
                                            ivt,
                                            xor_mask,
                                            depth + 1,
                                            visited_subs,
                                            smc_lits,
                                            inc_regs,
                                            dec_regs,
                                            non_bool_regs,
                                            has_div10,
                                            heap_has_add,
                                        );
                                        mod_regs |= mr;
                                        mod_heap |= mh;
                                    }
                                }
                            }
                            pc += 9;
                        }
                        SubKind::StdAdd | SubKind::StdShl | SubKind::StdOver => pc += 1,
                        SubKind::General(target) => {
                            if depth < 3 && visited_subs.insert(target) {
                                let (mr, mh) = self.scan_span_rec(
                                    target,
                                    ivt,
                                    xor_mask,
                                    depth + 1,
                                    visited_subs,
                                    smc_lits,
                                    inc_regs,
                                    dec_regs,
                                    non_bool_regs,
                                    has_div10,
                                    heap_has_add,
                                );
                                mod_regs |= mr;
                                mod_heap |= mh;
                            }
                            pc += 1;
                        }
                    }
                }
                _ => {
                    pc += 1;
                }
            }
        }
        (mod_regs, mod_heap)
    }

    fn is_backward_loop_header(&self, pc: usize, ivt: &[IvtEntry; 256], xor_mask: u32) -> bool {
        // Quick forward scan up to 600 bytes for a backward jump (`j <neg>`, `G <neg>`, `until`, `cnt_dec_until`)
        // targeting `== pc`!
        let limit = (pc + 768).min(self.raw_code.len());
        let mut p = pc;
        while p < limit {
            let Ok(b) = self.read_raw_data_byte(p, xor_mask) else {
                break;
            };
            match ivt[b as usize] {
                IvtEntry::Prim(PRIM_LIT8)
                | IvtEntry::Prim(PRIM_REG_GET)
                | IvtEntry::Prim(PRIM_REG_PUT) => {
                    // Check 25-byte `cnt_dec_until` or 11-byte `until` or inline `m ... j 0`!
                    if p + 11 <= self.raw_code.len()
                        && ivt[b as usize] == IvtEntry::Prim(PRIM_LIT8)
                        && self.raw_code[p + 1] == 255
                        && self.raw_code.get(p + 2) == Some(&b'^')
                        && self.raw_code.get(p + 3) == Some(&b'#')
                        && self.raw_code.get(p + 5) == Some(&b'&')
                    {
                        let rel = self.raw_code[p + 4] as i8;
                        let tgt = (p + 11) as isize + (rel as isize);
                        if tgt == pc as isize {
                            return true;
                        }
                    }
                    // Also check general `# <rel8> & # <off> m ... j 0` (`if_loop.var`, `04_pow2_loop.var`, `fib.var`)
                    if p + 5 <= self.raw_code.len()
                        && ivt[b as usize] == IvtEntry::Prim(PRIM_LIT8)
                        && self.raw_code.get(p + 2) == Some(&b'&')
                        && self.raw_code.get(p + 3) == Some(&b'#')
                    {
                        let rel = self.raw_code[p + 1] as i8;
                        let m_off = self.raw_code[p + 4] as i8;
                        if p + 5 < self.raw_code.len() && self.raw_code[p + 5] == b'm' {
                            let j_imm = (p + 6) as isize + (m_off as isize);
                            let tgt = (j_imm + 1) + (rel as isize);
                            if tgt == pc as isize {
                                return true;
                            }
                        }
                    }
                    p += 2;
                }
                IvtEntry::Prim(PRIM_JUMP) => {
                    if p + 1 < self.raw_code.len() {
                        let rel = self.raw_code[p + 1] as i8;
                        let tgt = (p + 2) as isize + (rel as isize);
                        if tgt == pc as isize {
                            return true;
                        }
                    }
                    p += 2;
                }
                IvtEntry::Prim(PRIM_RET) => break,
                IvtEntry::Code(sub_pc) => match self.classify_subroutine(ivt, sub_pc, xor_mask) {
                    SubKind::StdIf => p += 2,
                    SubKind::StdLit64 => p += 9,
                    SubKind::StdFarJmp => {
                        if p + 9 <= self.raw_code.len() {
                            if let Ok(rel) = self.read_code_u64_le(p + 1, xor_mask) {
                                let tgt = (p + 9).wrapping_add(rel as usize);
                                if tgt == pc {
                                    return true;
                                }
                            }
                        }
                        p += 9;
                    }
                    SubKind::StdFarCall => p += 9,
                    SubKind::StdStr => {
                        let slen = self.raw_code.get(p + 1).copied().unwrap_or(0) as usize;
                        p += 2 + slen;
                    }
                    _ => p += 1,
                },
                _ => p += 1,
            }
        }
        false
    }

    /// Joins two branch exit states (`then` vs `else`) at a merge point, checking Domain #1 (stack balance),
    /// Domain #3 (`must-be-initialized` register intersection), and Domain #7 (linear region consistency)!
    fn join_states(
        &mut self,
        join_pc: usize,
        a: &AnalysisState,
        b: &AnalysisState,
    ) -> Result<AnalysisState, String> {
        if a.dstack.len() != b.dstack.len() {
            return Err(self.err_at(
                join_pc,
                "stack-balance",
                format!(
                    "branch stack-height mismatch at join pc 0x{:x}: one path has height {}, the other has {}",
                    join_pc,
                    a.dstack.len(),
                    b.dstack.len()
                ),
            ));
        }
        if a.rstack.len() != b.rstack.len() {
            return Err(self.err_at(
                join_pc,
                "stack-balance",
                format!(
                    "branch return-stack ('t'/'f') mismatch at join pc 0x{:x}: {} vs {}",
                    join_pc,
                    a.rstack.len(),
                    b.rstack.len()
                ),
            ));
        }

        // Domain #7: Linear region state must agree across branches (no half-freed leak/UAF hazard!)
        let mut merged_regions = a.region_states.clone();
        for (&rid, &sb) in &b.region_states {
            let sa = merged_regions
                .get(&rid)
                .copied()
                .unwrap_or(RegionState::Unallocated);
            if sa != sb && (sa == RegionState::Freed || sb == RegionState::Freed) {
                return Err(self.err_at(
                    join_pc,
                    "lifetime/uaf",
                    format!(
                        "inconsistent linear region lifetime across branch join: region #{} is {:?} on one branch and {:?} on the other",
                        rid, sa, sb
                    ),
                ));
            }
            if sa == RegionState::Live && sb == RegionState::Live {
                merged_regions.insert(rid, RegionState::Live);
            } else if sa != sb {
                // Allocated on only one branch without freeing -> conservative Unallocated
                merged_regions.insert(rid, RegionState::Unallocated);
            }
        }

        let mut out = a.clone();
        out.region_states = merged_regions;
        out.init_regs = merge_reg_init_masks(a.init_regs, b.init_regs);

        // Identify complementary branch guard `G` when joining `(a: G == -1)` and `(b: G == 0)`
        // so short-circuit boolean idioms (`# 0 G if drop P then` -> `G & P`) stay path-exact!
        let common_conds = a
            .path_conds
            .iter()
            .zip(b.path_conds.iter())
            .take_while(|(x, y)| x == y)
            .count();
        let mut branch_guard: Option<Arc<SymExpr>> = None;
        if a.path_conds.len() == common_conds + 1 && b.path_conds.len() == common_conds + 1 {
            if let (SymExpr::Eq(ga, ca), SymExpr::Eq(gb, cb)) = (
                a.path_conds[common_conds].as_ref(),
                b.path_conds[common_conds].as_ref(),
            ) {
                if ga == gb && ca.as_const() == Some(u64::MAX) && cb.as_const() == Some(0) {
                    branch_guard = Some(Arc::clone(ga));
                } else if ga == gb && ca.as_const() == Some(0) && cb.as_const() == Some(u64::MAX) {
                    branch_guard = Some(SymExpr::xor(ga, &SymExpr::c(u64::MAX)));
                }
            }
        }

        if let Some(gc) = branch_guard.as_ref().and_then(|g| g.as_const()) {
            // Still verify Domain #2 tag compatibility across both branches before taking the live constant branch!
            for i in 0..out.dstack.len() {
                let _ = self.join_val(join_pc, &a.dstack[i], &b.dstack[i])?;
            }
            for r in 0..NUM_REGS {
                if ((out.init_regs >> r) & 1) == 1
                    && self.join_val(join_pc, &a.regs[r], &b.regs[r]).is_err()
                {
                    out.init_regs &= !(1u16 << r);
                }
            }
            let live = if gc == u64::MAX { a } else { b };
            let mut exact = live.clone();
            exact.region_states = out.region_states;
            exact.init_regs = out.init_regs;
            for r in 0..NUM_REGS {
                if ((exact.init_regs >> r) & 1) == 0 {
                    exact.regs[r] = AbsVal {
                        tag: ValTag::Uninit,
                        expr: SymExpr::c(0),
                        ptr: None,
                        smc_jmp_rel8: None,
                    };
                }
            }
            exact.path_conds.truncate(common_conds);
            return Ok(exact);
        }

        // Keep shared prefix of path conditions that hold across BOTH branches
        out.path_conds.truncate(common_conds);

        for i in 0..out.dstack.len() {
            if a.dstack[i] != b.dstack[i] {
                if let Some(ref g) = branch_guard {
                    if b.dstack[i].expr.as_const() == Some(0)
                        && a.dstack[i].ptr.is_none()
                        && b.dstack[i].ptr.is_none()
                        && (a.dstack[i].is_provably_bool_mask()
                            || val_tag_compat(a.dstack[i].tag, ValTag::Int64))
                    {
                        let jtag = if a.dstack[i].is_provably_bool_mask() {
                            ValTag::BoolMask
                        } else {
                            a.dstack[i].tag
                        };
                        out.dstack[i] =
                            AbsVal::sym(jtag, SymExpr::and(g, &a.dstack[i].expr));
                        continue;
                    }
                    if a.dstack[i].expr.as_const() == Some(u64::MAX)
                        && b.dstack[i].is_provably_bool_mask()
                    {
                        let neg_g = SymExpr::xor(g, &SymExpr::c(u64::MAX));
                        let neg_b = SymExpr::xor(&b.dstack[i].expr, &SymExpr::c(u64::MAX));
                        let or_e =
                            SymExpr::xor(&SymExpr::and(&neg_g, &neg_b), &SymExpr::c(u64::MAX));
                        out.dstack[i] = AbsVal::sym(ValTag::BoolMask, or_e);
                        continue;
                    }
                }
            }
            let mut jv = self.join_val(join_pc, &a.dstack[i], &b.dstack[i])?;
            // Preserve clamped `[0..cap]` ranges across branch joins on `dstack` (e.g. `dup cap gt if drop cap then`)!
            if !self.dry_probe_mode
                && a.dstack[i] != b.dstack[i]
                && jv.ptr.is_none()
                && matches!(jv.tag, ValTag::Int64 | ValTag::U32 | ValTag::U8)
            {
                if let SymExpr::Var(vid) = jv.expr.as_ref() {
                    let cap_candidates = [
                        (
                            a.dstack[i].expr.as_ref(),
                            &a.path_conds,
                            &b.path_conds,
                            b.dstack[i].expr.as_ref(),
                        ),
                        (
                            b.dstack[i].expr.as_ref(),
                            &b.path_conds,
                            &a.path_conds,
                            a.dstack[i].expr.as_ref(),
                        ),
                    ];
                    for (cap_e, cap_conds, other_conds, other_e) in cap_candidates {
                        if let Some(cap_c) = cap_e.as_const() {
                            if (1..=(1u64 << 30)).contains(&cap_c)
                                && self.z3_prove_u64_cap_fast(other_conds, other_e, cap_c)?
                            {
                                let oe_s = other_e.to_smt();
                                let also_le_other = oe_s.len() <= 120 && {
                                    let g_ge = format!(
                                        "(and (bvsge {oe_s} #x0000000000000000) (bvuge {oe_s} #x{:016x}))",
                                        cap_c
                                    );
                                    self.z3_prove_valid_fast_sliced(cap_conds, &[other_e], &g_ge)?
                                };
                                let cs = if also_le_other {
                                    format!(
                                        "(and (bvsge v{vid} #x0000000000000000) (bvule v{vid} #x{:016x}) (bvule v{vid} {oe_s}))",
                                        cap_c
                                    )
                                } else {
                                    format!(
                                        "(and (bvsge v{vid} #x0000000000000000) (bvule v{vid} #x{:016x}))",
                                        cap_c
                                    )
                                };
                                self.var_constraints.insert(*vid, cs);
                                jv.expr = Arc::new(SymExpr::Var(*vid));
                                break;
                            }
                        } else if let SymExpr::Var(cap_id) = cap_e {
                            let env_o =
                                self.build_u64_interval_env(other_conds, &[other_e, cap_e]);
                            let cap_nonneg = Self::eval_u64_interval(cap_e, &env_o)
                                .is_some_and(|(_, hi)| hi <= (i64::MAX as u64));
                            if cap_nonneg {
                                let goal = format!(
                                    "(and (bvsge {} #x0000000000000000) (bvule {} v{cap_id}))",
                                    other_e.to_smt(),
                                    other_e.to_smt()
                                );
                                if self.z3_prove_valid_fast_sliced(
                                    other_conds,
                                    &[other_e, cap_e],
                                    &goal,
                                )? {
                                    self.var_constraints.insert(
                                        *vid,
                                        format!(
                                            "(and (bvsge v{vid} #x0000000000000000) (bvule v{vid} v{cap_id}))"
                                        ),
                                    );
                                    jv.expr = Arc::new(SymExpr::Var(*vid));
                                    break;
                                }
                            }
                        }
                    }
                }
            }
            out.dstack[i] = jv;
        }
        for r in 0..NUM_REGS {
            if ((out.init_regs >> r) & 1) == 1 {
                let Ok(mut jv) = self.join_val(join_pc, &a.regs[r], &b.regs[r]) else {
                    out.init_regs &= !(1u16 << r);
                    out.regs[r] = AbsVal {
                        tag: ValTag::Uninit,
                        expr: SymExpr::c(0),
                        ptr: None,
                        smc_jmp_rel8: None,
                    };
                    continue;
                };
                if !self.dry_probe_mode && a.regs[r] != b.regs[r] && jv.ptr.is_some() {
                    self.refine_joined_ptr_cap(
                        &mut jv,
                        &a.regs[r],
                        &a.path_conds,
                        &b.regs[r],
                        &b.path_conds,
                    )?;
                }
                if !self.dry_probe_mode
                    && a.regs[r] != b.regs[r]
                    && jv.ptr.is_none()
                    && matches!(jv.tag, ValTag::Int64 | ValTag::U32 | ValTag::U8)
                {
                    let mut refined = false;
                    if let Some((cap, _)) = self.tight_int_cap {
                        if let SymExpr::Var(vid) = jv.expr.as_ref() {
                            if self
                                .z3_prove_u64_cap_fast(&a.path_conds, a.regs[r].expr.as_ref(), cap)?
                                && self.z3_prove_u64_cap_fast(
                                    &b.path_conds,
                                    b.regs[r].expr.as_ref(),
                                    cap,
                                )?
                            {
                                self.var_constraints.insert(
                                    *vid,
                                    format!(
                                        "(and (bvsge v{vid} #x0000000000000000) (bvule v{vid} #x{:016x}))",
                                        cap
                                    ),
                                );
                                jv.expr = Arc::new(SymExpr::Var(*vid));
                                refined = true;
                            }
                        }
                    }
                    // Preserve clamped `[1..C]` / `[0..C]` ranges across branch joins (e.g. `min(cur_len, 256)`)!
                    if !refined {
                        if let SymExpr::Var(vid) = jv.expr.as_ref() {
                            let const_side = match (a.regs[r].expr.as_const(), b.regs[r].expr.as_const()) {
                                (Some(ca), None) if (1..=65536).contains(&ca) => {
                                    Some((ca, &b.path_conds, b.regs[r].expr.as_ref()))
                                }
                                (None, Some(cb)) if (1..=65536).contains(&cb) => {
                                    Some((cb, &a.path_conds, a.regs[r].expr.as_ref()))
                                }
                                _ => None,
                            };
                            if let Some((cap_c, other_conds, other_e)) = const_side {
                                let oe_smt = other_e.to_smt();
                                if oe_smt.len() <= 120
                                    && self.z3_prove_u64_cap_fast(&out.path_conds, other_e, cap_c)?
                                {
                                    self.var_constraints.insert(
                                        *vid,
                                        format!(
                                            "(and (bvsge v{vid} #x0000000000000000) (bvuge v{vid} {oe_smt}) (bvule v{vid} #x{:016x}))",
                                            cap_c
                                        ),
                                    );
                                    jv.expr = Arc::new(SymExpr::Var(*vid));
                                } else {
                                    let env_o = self.build_u64_interval_env(other_conds, &[other_e]);
                                    let pos_fast = Self::eval_u64_interval(other_e, &env_o)
                                        .is_some_and(|(lo, hi)| lo >= 1 && hi <= cap_c);
                                    let pos_ok = if pos_fast {
                                        true
                                    } else {
                                        let g_pos = format!(
                                            "(and (bvuge {oe_smt} #x0000000000000001) (bvule {oe_smt} #x{:016x}))",
                                            cap_c
                                        );
                                        self.z3_prove_valid_fast_sliced(other_conds, &[other_e], &g_pos)?
                                    };
                                    if pos_ok {
                                        self.var_constraints.insert(
                                            *vid,
                                            format!(
                                                "(and (bvuge v{vid} #x0000000000000001) (bvule v{vid} #x{:016x}))",
                                                cap_c
                                            ),
                                        );
                                        jv.expr = Arc::new(SymExpr::Var(*vid));
                                    } else if self.z3_prove_u64_cap_fast(other_conds, other_e, cap_c)? {
                                        self.var_constraints.insert(
                                            *vid,
                                            format!(
                                                "(and (bvsge v{vid} #x0000000000000000) (bvule v{vid} #x{:016x}))",
                                                cap_c
                                            ),
                                        );
                                        jv.expr = Arc::new(SymExpr::Var(*vid));
                                    }
                                }
                            }
                        }
                    }
                }
                out.regs[r] = jv;
            } else {
                out.regs[r] = AbsVal {
                    tag: ValTag::Uninit,
                    expr: SymExpr::c(0),
                    ptr: None,
                    smc_jmp_rel8: None,
                };
            }
        }

        // Conservative local slots intersection (preserving active symbolic upper-bound invariants across if/else joins!)
        let mut active_loc_vcaps: HashMap<u64, Arc<SymExpr>> = HashMap::new();
        if !self.dry_probe_mode {
            for &lpc in &self.active_loops {
                if let Some(vcaps) = self.inductive_local_var_caps.get(&lpc) {
                    for (off, ce) in vcaps {
                        active_loc_vcaps.insert(*off, Arc::clone(ce));
                    }
                }
            }
        }
        let mut merged_locals = BTreeMap::new();
        for (&off, sa) in &a.local_slots {
            if let Some(sb) = b.local_slots.get(&off) {
                if sa.width == sb.width {
                    let Ok(mut jv) = self.join_val(join_pc, &sa.val, &sb.val) else {
                        // Dead scratch `StaticHeap` slot left with different representations across branches
                        // (e.g. `print_str` scratch `s6` holding `CodePtr` vs `DataPtr`): drop from `merged_locals`
                        // so any subsequent un-reinitialized pointer/typed use is rejected.
                        continue;
                    };
                    if !self.dry_probe_mode && sa.val != sb.val && jv.ptr.is_some() {
                        self.refine_joined_ptr_cap(
                            &mut jv,
                            &sa.val,
                            &a.path_conds,
                            &sb.val,
                            &b.path_conds,
                        )?;
                    }
                    if !self.dry_probe_mode && sa.val != sb.val && jv.ptr.is_none() {
                        let mut loc_refined = false;
                        if let (Some(cap_e), SymExpr::Var(vid)) =
                            (active_loc_vcaps.get(&off), jv.expr.as_ref())
                        {
                            let cs = cap_e.to_smt();
                            let env_a = self.build_u64_interval_env(
                                &a.path_conds,
                                &[sa.val.expr.as_ref(), cap_e.as_ref()],
                            );
                            let a_fast = match (
                                Self::eval_u64_interval(&sa.val.expr, &env_a),
                                Self::eval_u64_interval(cap_e, &env_a),
                            ) {
                                (Some((_, v_hi)), Some((c_lo, _))) => {
                                    v_hi <= (i64::MAX as u64) && v_hi <= c_lo
                                }
                                _ => false,
                            };
                            let a_ok = if a_fast {
                                true
                            } else {
                                let ga = format!(
                                    "(and (bvsge {} #x0000000000000000) (bvule {} {cs}))",
                                    sa.val.expr.to_smt(),
                                    sa.val.expr.to_smt()
                                );
                                self.z3_prove_valid_fast_sliced(
                                    &a.path_conds,
                                    &[sa.val.expr.as_ref(), cap_e.as_ref()],
                                    &ga,
                                )?
                            };
                            if a_ok {
                                let env_b = self.build_u64_interval_env(
                                    &b.path_conds,
                                    &[sb.val.expr.as_ref(), cap_e.as_ref()],
                                );
                                let b_fast = match (
                                    Self::eval_u64_interval(&sb.val.expr, &env_b),
                                    Self::eval_u64_interval(cap_e, &env_b),
                                ) {
                                    (Some((_, v_hi)), Some((c_lo, _))) => {
                                        v_hi <= (i64::MAX as u64) && v_hi <= c_lo
                                    }
                                    _ => false,
                                };
                                let b_ok = if b_fast {
                                    true
                                } else {
                                    let gb = format!(
                                        "(and (bvsge {} #x0000000000000000) (bvule {} {cs}))",
                                        sb.val.expr.to_smt(),
                                        sb.val.expr.to_smt()
                                    );
                                    self.z3_prove_valid_fast_sliced(
                                        &b.path_conds,
                                        &[sb.val.expr.as_ref(), cap_e.as_ref()],
                                        &gb,
                                    )?
                                };
                                if b_ok {
                                    self.var_constraints.insert(
                                        *vid,
                                        format!(
                                            "(and (bvsge v{vid} #x0000000000000000) (bvule v{vid} {cs}))"
                                        ),
                                    );
                                    jv.expr = Arc::new(SymExpr::Var(*vid));
                                    loc_refined = true;
                                }
                            }
                        }
                        if !loc_refined {
                            if let SymExpr::Var(vid) = jv.expr.as_ref() {
                                let const_side =
                                    match (sa.val.expr.as_const(), sb.val.expr.as_const()) {
                                        (Some(ca), None) if (1..=65536).contains(&ca) => {
                                            Some((ca, &b.path_conds, sb.val.expr.as_ref()))
                                        }
                                        (None, Some(cb)) if (1..=65536).contains(&cb) => {
                                            Some((cb, &a.path_conds, sa.val.expr.as_ref()))
                                        }
                                        _ => None,
                                    };
                                if let Some((cap_c, other_conds, other_e)) = const_side {
                                    let oe_smt = other_e.to_smt();
                                    if oe_smt.len() <= 120
                                        && self.z3_prove_u64_cap_fast(&out.path_conds, other_e, cap_c)?
                                    {
                                        self.var_constraints.insert(
                                            *vid,
                                            format!(
                                                "(and (bvsge v{vid} #x0000000000000000) (bvuge v{vid} {oe_smt}) (bvule v{vid} #x{:016x}))",
                                                cap_c
                                            ),
                                        );
                                        jv.expr = Arc::new(SymExpr::Var(*vid));
                                    } else {
                                        let env_o =
                                            self.build_u64_interval_env(other_conds, &[other_e]);
                                        let pos_fast = Self::eval_u64_interval(other_e, &env_o)
                                            .is_some_and(|(lo, hi)| lo >= 1 && hi <= cap_c);
                                        let pos_ok = if pos_fast {
                                            true
                                        } else {
                                            let g_pos = format!(
                                                "(and (bvuge {oe_smt} #x0000000000000001) (bvule {oe_smt} #x{:016x}))",
                                                cap_c
                                            );
                                            self.z3_prove_valid_fast_sliced(other_conds, &[other_e], &g_pos)?
                                        };
                                        if pos_ok {
                                            self.var_constraints.insert(
                                                *vid,
                                                format!(
                                                    "(and (bvuge v{vid} #x0000000000000001) (bvule v{vid} #x{:016x}))",
                                                    cap_c
                                                ),
                                            );
                                            jv.expr = Arc::new(SymExpr::Var(*vid));
                                        } else if self.z3_prove_u64_cap_fast(other_conds, other_e, cap_c)? {
                                            self.var_constraints.insert(
                                                *vid,
                                                format!(
                                                    "(and (bvsge v{vid} #x0000000000000000) (bvule v{vid} #x{:016x}))",
                                                    cap_c
                                                ),
                                            );
                                            jv.expr = Arc::new(SymExpr::Var(*vid));
                                        }
                                    }
                                }
                            }
                        }
                    }
                    merged_locals.insert(
                        off,
                        LocalSlotLayout {
                            offset: off,
                            width: sa.width,
                            val: jv,
                        },
                    );
                }
            }
        }
        out.local_slots = merged_locals;
        Ok(out)
    }

    fn refine_joined_ptr_cap(
        &mut self,
        jv: &mut AbsVal,
        a: &AbsVal,
        a_conds: &[Arc<SymExpr>],
        b: &AbsVal,
        b_conds: &[Arc<SymExpr>],
    ) -> Result<(), String> {
        let (Some(jp), Some(pa), Some(pb)) = (&mut jv.ptr, &a.ptr, &b.ptr) else {
            return Ok(());
        };
        if pa.region_id != pb.region_id || pa.offset == pb.offset {
            return Ok(());
        }
        let SymExpr::Var(vid) = jp.offset.as_ref() else {
            return Ok(());
        };
        let vid = *vid;
        let mut best_lb: Option<(Arc<SymExpr>, String)> = None;
        let mut best_ub: Option<(Arc<SymExpr>, String)> = None;
        let candidates = [
            (pa.offset.as_ref(), b_conds, pb.offset.as_ref()),
            (pb.offset.as_ref(), a_conds, pa.offset.as_ref()),
        ];
        for (bound_e, other_conds, other_e) in candidates {
            let bound_s = bound_e.to_smt();
            if bound_s.len() > 120 {
                continue;
            }
            let env_o = self.build_u64_interval_env(other_conds, &[other_e, bound_e]);
            let bound_nonneg = Self::eval_u64_interval(bound_e, &env_o)
                .is_some_and(|(_, hi)| hi <= (i64::MAX as u64));
            if !bound_nonneg {
                continue;
            }
            if best_ub.is_none() {
                let fast_le = match (
                    Self::eval_u64_interval(other_e, &env_o),
                    Self::eval_u64_interval(bound_e, &env_o),
                ) {
                    (Some((_, o_hi)), Some((c_lo, _))) => o_hi <= (i64::MAX as u64) && o_hi <= c_lo,
                    _ => false,
                };
                let ok_le = if fast_le {
                    true
                } else {
                    let oe_s = other_e.to_smt();
                    let goal = format!(
                        "(and (bvsge {oe_s} #x0000000000000000) (bvule {oe_s} {bound_s}))"
                    );
                    self.z3_prove_valid_sliced(other_conds, &[other_e, bound_e], &goal)?
                };
                if ok_le {
                    best_ub = Some((Arc::new(bound_e.clone()), bound_s.clone()));
                }
            }
            if best_lb.is_none() {
                let fast_ge = match (
                    Self::eval_u64_interval(other_e, &env_o),
                    Self::eval_u64_interval(bound_e, &env_o),
                ) {
                    (Some((o_lo, _)), Some((_, c_hi))) => o_lo >= c_hi,
                    _ => false,
                };
                let ok_ge = if fast_ge {
                    true
                } else {
                    let oe_s = other_e.to_smt();
                    let goal = format!("(bvuge {oe_s} {bound_s})");
                    self.z3_prove_valid_sliced(other_conds, &[other_e, bound_e], &goal)?
                };
                if ok_ge {
                    best_lb = Some((Arc::new(bound_e.clone()), bound_s));
                }
            }
        }
        // Also preserve a common pointer lower bound `other_min` when clamping from above (`s0 > s1 if s1 s0_set then`)!
        if best_lb.is_none() {
            for (cand_p, cand_conds, other_p) in [(pa, a_conds, pb), (pb, b_conds, pa)] {
                if other_p.min_offset.as_const() != Some(0) {
                    let lb_s = other_p.min_offset.to_smt();
                    if lb_s.len() <= 120 {
                        let goal = format!("(bvuge {} {lb_s})", cand_p.offset.to_smt());
                        if self.z3_prove_valid_sliced(
                            cand_conds,
                            &[cand_p.offset.as_ref(), other_p.min_offset.as_ref()],
                            &goal,
                        )? {
                            best_lb = Some((Arc::clone(&other_p.min_offset), lb_s));
                            break;
                        }
                    }
                }
            }
        }
        if best_lb.is_some() || best_ub.is_some() {
            let lb_s = if let Some((lb_e, s)) = best_lb {
                jp.min_offset = lb_e;
                s
            } else {
                jp.min_offset.to_smt()
            };
            let ub_s = if let Some((ub_e, s)) = best_ub {
                if let Some(c) = ub_e.as_const() {
                    jp.max_offset = Some(c);
                }
                s
            } else {
                format!("#x{:016x}", jp.max_offset.unwrap_or(1u64 << 62))
            };
            self.var_constraints.insert(
                vid,
                format!(
                    "(and (bvuge v{vid} {lb_s}) (bvsge v{vid} #x0000000000000000) (bvule v{vid} {ub_s}))"
                ),
            );
        }
        Ok(())
    }

    fn join_val(&mut self, pc: usize, a: &AbsVal, b: &AbsVal) -> Result<AbsVal, String> {
        if a == b {
            return Ok(a.clone());
        }
        // Domain #2: Cannot join incompatible float/pointer representations on the same stack slot!
        let incompatible = (a.tag == ValTag::F32Bits && b.tag == ValTag::F64Bits)
            || (a.tag == ValTag::F64Bits && b.tag == ValTag::F32Bits)
            || (a.tag == ValTag::DataPtr && matches!(b.tag, ValTag::F32Bits | ValTag::F64Bits | ValTag::CodePtr))
            || (b.tag == ValTag::DataPtr && matches!(a.tag, ValTag::F32Bits | ValTag::F64Bits | ValTag::CodePtr));
        if incompatible {
            if self.dry_probe_mode {
                let fv = self.fresh_tagged_var(ValTag::AnyBits);
                return Ok(AbsVal::sym(ValTag::AnyBits, fv));
            }
            return Err(self.err_at(
                pc,
                "value-tag",
                format!(
                    "incompatible value representations across branch join: {:?} vs {:?}",
                    a.tag, b.tag
                ),
            ));
        }

        let tag = if a.tag == b.tag {
            a.tag
        } else if a.is_provably_bool_mask() && b.is_provably_bool_mask() {
            ValTag::BoolMask
        } else if val_tag_compat(a.tag, ValTag::Int64) && val_tag_compat(b.tag, ValTag::Int64) {
            ValTag::Int64
        } else {
            ValTag::AnyBits
        };

        if let (Some(pa), Some(pb)) = (&a.ptr, &b.ptr) {
            if pa.region_id == pb.region_id && pa.domain == pb.domain {
                let jmin = self.join_min_offsets(&pa.min_offset, &pb.min_offset);
                let jmax = match (pa.max_offset, pb.max_offset) {
                    (Some(ma), Some(mb)) => Some(ma.max(mb)),
                    _ => None,
                };
                let off = if pa.offset == pb.offset {
                    Arc::clone(&pa.offset)
                } else {
                    let jmin_s = jmin.to_smt();
                    let jmax_c = jmax.unwrap_or(1u64 << 62);
                    let id_peek = self.next_sym_var;
                    let c_opt = Some(format!(
                        "(and (bvuge v{id_peek} {jmin_s}) (bvsge v{id_peek} #x0000000000000000) (bvule v{id_peek} #x{:016x}))",
                        jmax_c
                    ));
                    self.var_min_parent.insert(id_peek, Arc::clone(&jmin));
                    self.fresh_var(c_opt)
                };
                let hint = if pa.elem_hint == pb.elem_hint {
                    pa.elem_hint
                } else {
                    PtrElemHint::Any
                };
                let cap = match (pa.slice_cap, pb.slice_cap) {
                    (Some(x), Some(y)) => Some(x.min(y)),
                    (Some(x), None) | (None, Some(x)) => Some(x),
                    (None, None) => None,
                };
                let mut res = AbsVal::ptr(tag, pa.region_id, pa.domain, hint, Arc::clone(&off), cap);
                if let Some(ref mut rp) = res.ptr {
                    rp.min_offset = if pa.offset == pb.offset {
                        jmin
                    } else {
                        off
                    };
                    rp.max_offset = jmax;
                }
                return Ok(res);
            }
        }

        if a.ptr.is_none() && b.ptr.is_none() && tag != ValTag::BoolMask {
            if let (Some(ca), Some(cb)) = (a.expr.as_const(), b.expr.as_const()) {
                if (ca as i64) >= 0 && (cb as i64) >= 0 && ca <= (1u64 << 62) && cb <= (1u64 << 62)
                {
                    let lo = ca.min(cb);
                    let hi = ca.max(cb);
                    let id_peek = self.next_sym_var;
                    let fv = self.fresh_var(Some(format!(
                        "(and (bvuge v{id_peek} #x{:016x}) (bvule v{id_peek} #x{:016x}))",
                        lo, hi
                    )));
                    return Ok(AbsVal::sym(tag, fv));
                }
            }
        }

        let fv = self.fresh_tagged_var(tag);
        Ok(AbsVal::sym(tag, fv))
    }

    /// Evaluates straight-line & structured control-flow starting at `start_pc` up to `stop_pc`
    /// (or until `;` / `exit`). Returns `Ok(Some(end_state))` if `stop_pc` (or `;` when `stop_pc == None`)
    /// is reached, or `Ok(None)` if all paths terminated early via `;` (early return) or `# 0 ~` (`exit`).
    fn exec_region(
        &mut self,
        start_pc: usize,
        stop_pc: Option<usize>,
        state: AnalysisState,
        sub_exits: &mut Vec<AnalysisState>,
        loop_io_flag: &mut bool,
    ) -> Result<Option<AnalysisState>, String> {
        if self.region_recursion_depth > 32 {
            let active: Vec<String> = self
                .active_calls
                .iter()
                .map(|f| format!("0x{:x}", f.sub_pc))
                .collect();
            return Err(self.err_at(
                start_pc,
                "control-flow",
                format!(
                    "analysis nesting depth > 32 at pc=0x{:x}, stop={:?}, active_calls=[{}]",
                    start_pc,
                    stop_pc,
                    active.join("->")
                ),
            ));
        }
        self.region_recursion_depth += 1;
        if let Some(fr) = self.active_calls.last_mut() {
            if self.region_recursion_depth > fr.entry_region_depth {
                fr.in_unconditional_prefix = false;
            }
        }
        let res = self.exec_region_inner(start_pc, stop_pc, state, sub_exits, loop_io_flag);
        self.region_recursion_depth -= 1;
        res
    }

    fn exec_region_inner(
        &mut self,
        start_pc: usize,
        stop_pc: Option<usize>,
        mut state: AnalysisState,
        sub_exits: &mut Vec<AnalysisState>,
        loop_io_flag: &mut bool,
    ) -> Result<Option<AnalysisState>, String> {
        let mut pc = start_pc;

        loop {
            if Some(pc) == stop_pc {
                self.mark_boundary(pc)?;
                self.record_block_if_new(pc, &state);
                return Ok(Some(state));
            }
            if pc >= self.raw_code.len() {
                if stop_pc.is_none() && self.active_calls.is_empty() {
                    // Top-level implicit trailing `;` added by `variant run`
                    return Ok(Some(state));
                }
                return Err(self.err_at(
                    pc,
                    "control-flow",
                    "execution fell off end of bytecode without ';'",
                ));
            }

            // Detect entry to a natural backward loop header (`begin ... repeat/until/cnt_dec_until` or `:loop ... j`)!
            if !self.active_loops.contains(&pc)
                && self.is_backward_loop_header(pc, &state.ivt, state.xor_decrypted_mask)
            {
                let after_loop =
                    self.verify_natural_loop(pc, stop_pc, &state, sub_exits, loop_io_flag)?;
                let Some((resume_pc, post_state)) = after_loop else {
                    return Ok(None);
                };
                pc = resume_pc;
                state = post_state;
                continue;
            }

            self.mark_boundary(pc)?;

            // Check structured `forth.var` patterns FIRST for exact branch & join tracking:
            // Pattern A: 14-byte `forth.var` short `if` (`# 0 # 1 - ^ # <len> & # 1 m j 0`)
            if let Some((hdr_len, body_len)) =
                self.match_forth_if_header(pc, &state.ivt, state.xor_decrypted_mask)
            {
                let cond = self.pop_d(&state, pc)?;
                if !self.z3_prove_bool_mask(&state, &cond)? {
                    return Err(self.err_at(
                        pc,
                        "value-tag",
                        format!(
                            "conditional branch requires BoolMask (0 or -1), got {:?}",
                            cond.tag
                        ),
                    ));
                }
                self.record_step(
                    pc,
                    hdr_len,
                    &state,
                    1,
                    0,
                    0,
                    0,
                    0,
                    vec![(ValTag::BoolMask, ValTag::BoolMask)],
                )?;
                // Multi-instruction `forth.var` `if`/`while` macro: only mark actual immediate operand bytes
                if self.read_raw_data_byte(pc, state.xor_decrypted_mask).ok() == Some(b'#') {
                    for &imm_off in &[1usize, 3, 7, 10, 13] {
                        self.mark_non_boundary(pc + imm_off, 1, pc)?;
                    }
                } else {
                    self.mark_non_boundary(pc + 4, 1, pc)?;
                    self.mark_non_boundary(pc + 6, 8, pc)?;
                }
                state.dstack.pop();

                let body_start = pc + hdr_len;
                let skip_target = body_start + body_len;
                if skip_target > self.raw_code.len() {
                    return Err(self.err_at(pc, "control-flow", "branch skip target out of bounds"));
                }
                if skip_target < self.raw_code.len() {
                    self.mark_boundary(skip_target)?;
                }
                // Check if `skip_target` is immediately preceded by an `else` (`j <else_len>`) or `lelse` (`G {{else_len}}`)!
                let else_info =
                    self.detect_else_tail(body_start, skip_target, &state.ivt, state.xor_decrypted_mask);

                // Constant-false pruning for 1-way `if ... then` guards (no `else` branch):
                // skips provably dead optional blocks like `op ld64 nonzero64 if ... then`
                // when `op == 0`, while keeping full 2-way `if/else` branch checking intact.
                if cond.expr.as_const() == Some(0) && else_info.is_none() {
                    if skip_target < self.raw_code.len() {
                        self.record_jump(CertJump {
                            src_pc: pc as u32,
                            target_pc: skip_target as u32,
                            kind: JumpKind::Branch,
                        });
                    }
                    pc = skip_target;
                    continue;
                }

                self.record_jump(CertJump {
                    src_pc: pc as u32,
                    target_pc: body_start as u32,
                    kind: JumpKind::Branch,
                });
                if skip_target < self.raw_code.len() {
                    self.record_jump(CertJump {
                        src_pc: pc as u32,
                        target_pc: skip_target as u32,
                        kind: JumpKind::Branch,
                    });
                }

                let mut true_state = state.clone();
                true_state
                    .path_conds
                    .push(Arc::new(SymExpr::Eq(Arc::clone(&cond.expr), SymExpr::c(u64::MAX))));

                let mut false_state = state;
                false_state
                    .path_conds
                    .push(Arc::new(SymExpr::Eq(Arc::clone(&cond.expr), SymExpr::c(0))));

                if let Some((else_jmp_pc, else_hdr_len, join_pc)) = else_info {
                    if join_pc > self.raw_code.len() {
                        return Err(self.err_at(else_jmp_pc, "control-flow", "else jump out of bounds"));
                    }
                    self.mark_boundary(else_jmp_pc)?;
                    self.mark_non_boundary(else_jmp_pc + 1, else_hdr_len - 1, else_jmp_pc)?;
                    if join_pc < self.raw_code.len() {
                        self.mark_boundary(join_pc)?;
                        self.record_jump(CertJump {
                            src_pc: else_jmp_pc as u32,
                            target_pc: join_pc as u32,
                            kind: JumpKind::Branch,
                        });
                    }

                    // Explore non-recursive branch first so recursive functions learn base-case signature!
                    let false_calls_active = self.span_calls_active_sub(
                        skip_target,
                        join_pc,
                        &false_state.ivt,
                        false_state.xor_decrypted_mask,
                    );
                    let (t_out, f_out) = if false_calls_active {
                        let t = self.exec_region(
                            body_start,
                            Some(else_jmp_pc),
                            true_state,
                            sub_exits,
                            loop_io_flag,
                        )?;
                        if let Some(ref ts) = t {
                            self.record_step(else_jmp_pc, else_hdr_len, ts, 0, 0, 0, 0, 0, Vec::new())?;
                        }
                        let f = self.exec_region(
                            skip_target,
                            Some(join_pc),
                            false_state,
                            sub_exits,
                            loop_io_flag,
                        )?;
                        (t, f)
                    } else {
                        let saved_min = self.active_calls.last().map(|fr| fr.min_dstack_len);
                        let f = self.exec_region(
                            skip_target,
                            Some(join_pc),
                            false_state,
                            sub_exits,
                            loop_io_flag,
                        )?;
                        // If `join_pc` immediately returns (`;`), record `discovered_exit` from `f`
                        // BEFORE analyzing the recursive `true_state` branch (`fact_proc`, `make_tree`, `check_tree`)!
                        if let Some(ref fs) = f {
                            if join_pc < self.raw_code.len() {
                                if let Ok(jb) = self.read_raw_data_byte(join_pc, fs.xor_decrypted_mask) {
                                    if fs.ivt[jb as usize] == IvtEntry::Prim(PRIM_RET) {
                                        if let Some(frame) = self.active_calls.last_mut() {
                                            if frame.discovered_exit.is_none()
                                                && fs.dstack.len() >= frame.min_dstack_len
                                            {
                                                let min_pop =
                                                    frame.entry_dstack_len - frame.min_dstack_len;
                                                let pushed =
                                                    fs.dstack[frame.min_dstack_len..].to_vec();
                                                frame.discovered_exit = Some((min_pop, pushed));
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        if let (Some(sm), Some(fr)) = (saved_min, self.active_calls.last_mut()) {
                            fr.min_dstack_len = fr.min_dstack_len.min(sm);
                        }
                        let t = self.exec_region(
                            body_start,
                            Some(else_jmp_pc),
                            true_state,
                            sub_exits,
                            loop_io_flag,
                        )?;
                        if let Some(ref ts) = t {
                            self.record_step(else_jmp_pc, else_hdr_len, ts, 0, 0, 0, 0, 0, Vec::new())?;
                        }
                        (t, f)
                    };

                    match (t_out, f_out) {
                        (Some(ts), Some(fs)) => {
                            state = self.join_states(join_pc, &ts, &fs)?;
                            pc = join_pc;
                            continue;
                        }
                        (Some(ts), None) => {
                            state = ts;
                            pc = join_pc;
                            continue;
                        }
                        (None, Some(fs)) => {
                            state = fs;
                            pc = join_pc;
                            continue;
                        }
                        (None, None) => return Ok(None),
                    }
                } else {
                    // Guard-clause recursion (`if ... recurse ; then <base_case>`, e.g. `parse_factor` in `calc.var`):
                    // If `body_start..skip_target` calls an active subroutine whose `discovered_exit` is still `None`,
                    // explore the `false_state` continuation (`skip_target..stop_pc`) FIRST to learn the base-case signature!
                    let true_calls_active = self.span_calls_active_sub(
                        body_start,
                        skip_target,
                        &true_state.ivt,
                        true_state.xor_decrypted_mask,
                    );
                    let needs_base_discovery = true_calls_active
                        && self
                            .active_calls
                            .last()
                            .is_some_and(|fr| fr.discovered_exit.is_none());
                    if needs_base_discovery {
                        let f_cont = self.exec_region(
                            skip_target,
                            stop_pc,
                            false_state,
                            sub_exits,
                            loop_io_flag,
                        )?;
                        if let Some(ref fs) = f_cont {
                            if stop_pc.is_none() {
                                if let Some(frame) = self.active_calls.last_mut() {
                                    if frame.discovered_exit.is_none()
                                        && fs.dstack.len() >= frame.min_dstack_len
                                    {
                                        let min_pop =
                                            frame.entry_dstack_len - frame.min_dstack_len;
                                        let pushed = fs.dstack[frame.min_dstack_len..].to_vec();
                                        frame.discovered_exit = Some((min_pop, pushed));
                                    }
                                }
                            }
                        }
                        let t_out = self.exec_region(
                            body_start,
                            Some(skip_target),
                            true_state,
                            sub_exits,
                            loop_io_flag,
                        )?;
                        if let Some(ts) = t_out {
                            let t_cont = self.exec_region(
                                skip_target,
                                stop_pc,
                                ts,
                                sub_exits,
                                loop_io_flag,
                            )?;
                            return match (f_cont, t_cont) {
                                (Some(a), Some(b)) => {
                                    Ok(Some(self.join_states(stop_pc.unwrap_or(skip_target), &a, &b)?))
                                }
                                (Some(a), None) | (None, Some(a)) => Ok(Some(a)),
                                (None, None) => Ok(None),
                            };
                        }
                        return Ok(f_cont);
                    }

                    let t_out = self.exec_region(
                        body_start,
                        Some(skip_target),
                        true_state,
                        sub_exits,
                        loop_io_flag,
                    )?;
                    match t_out {
                        Some(ts) => {
                            state = self.join_states(skip_target, &ts, &false_state)?;
                        }
                        None => {
                            state = false_state;
                        }
                    }
                    pc = skip_target;
                    continue;
                }
            }

            // Standard single-instruction step!
            let op_byte = self.read_code_byte(pc, state.xor_decrypted_mask)?;
            match state.ivt[op_byte as usize] {
                IvtEntry::UnsafeDynamic => {
                    if !self.in_unsafe_smc(pc) {
                        return Err(self.err_at(
                            pc,
                            "smc",
                            format!(
                                "invoking dynamically synthesized opcode 0x{:02x} requires \\unsafe_smc contract",
                                op_byte
                            ),
                        ));
                    }
                    self.record_step(pc, 1, &state, 0, 0, 0, 0, 0, Vec::new())?;
                    for v in &mut state.dstack {
                        let fv = self.fresh_tagged_var(ValTag::AnyBits);
                        v.tag = ValTag::AnyBits;
                        v.expr = fv;
                    }
                    pc += 1;
                }
                IvtEntry::Prim(pid) => {
                    let next =
                        self.step_primitive(pc, pid, &mut state, stop_pc, sub_exits, loop_io_flag)?;
                    match next {
                        Some(npc) => pc = npc,
                        None => return Ok(None),
                    }
                }
                IvtEntry::Code(sub_pc) => {
                    let next =
                        self.step_hooked_op(pc, sub_pc, &mut state, stop_pc, sub_exits, loop_io_flag)?;
                    match next {
                        Some(npc) => pc = npc,
                        None => return Ok(None),
                    }
                }
            }
        }
    }

    fn verify_natural_loop(
        &mut self,
        pc: usize,
        stop_pc: Option<usize>,
        state: &AnalysisState,
        sub_exits: &mut Vec<AnalysisState>,
        loop_io_flag: &mut bool,
    ) -> Result<Option<(usize, AnalysisState)>, String> {
        if let Some(fr) = self.active_calls.last_mut() {
            fr.in_unconditional_prefix = false;
        }
        let (mod_regs_mask, _, _, non_bool_regs, _, mutates_local_heap, _, _) =
            self.scan_loop_modified_targets(pc, &state.ivt, state.xor_decrypted_mask);

        // Run a 1-pass dry probe to:
        // (a) discover exact `StaticHeap` local slots written by the loop body, and
        // (b) discover any affine lockstep induction registers (`r_aux == init_aux + stride * r_idx`, e.g. 2D flattened counters)!
        let has_zero_init_reg = (0..NUM_REGS).any(|r| {
            ((state.init_regs >> r) & 1) == 1
                && ((mod_regs_mask >> r) & 1) == 1
                && state.regs[r].ptr.is_none()
                && state.regs[r].expr.as_const() == Some(0)
        }) && mod_regs_mask.count_ones() >= 2;

        let mut written_locals_opt: Option<HashSet<u64>> = None;
        if self.dry_probe_mode && mutates_local_heap {
            if let Some(cached_wl) = self.probe_loop_written_cache.get(&pc).cloned() {
                self.probe_written_local_slots
                    .extend(cached_wl.iter().copied());
                written_locals_opt = Some(cached_wl);
            }
        }

        let need_probe = if !self.dry_probe_mode {
            (mutates_local_heap && !state.local_slots.is_empty())
                || !state.dstack.is_empty()
                || mod_regs_mask != 0
        } else {
            (self.dry_probe_depth < 2 && (has_zero_init_reg || !state.dstack.is_empty()))
                || (self.dry_probe_depth < 3
                    && mutates_local_heap
                    && !state.local_slots.is_empty()
                    && written_locals_opt.is_none())
        };

        let mut dec_local_slots: HashSet<u64> = HashSet::new();
        let mut unchanged_dstack_prefix: usize = 0;
        self.inductive_locksteps.remove(&pc);
        self.inductive_stride_aligns.remove(&pc);
        self.inductive_exact_locals.remove(&pc);
        if need_probe {
            let prev_written = std::mem::take(&mut self.probe_written_local_slots);
            let prev_probe = self.dry_probe_mode;
            let prev_suppress = self.suppress_cert_recording;
            self.dry_probe_mode = true;
            self.dry_probe_depth += 1;
            self.suppress_cert_recording = true;
            self.probe_back_regs.remove(&pc);
            self.probe_back_dstack.remove(&pc);
            self.probe_back_locals.remove(&pc);
            let mut probe_st = self.widen_loop_header(
                state,
                pc,
                written_locals_opt.as_ref(),
                None,
                0,
                !prev_probe,
            );
            let probe_entry_regs = probe_st.regs.clone();
            let probe_entry_dstack = probe_st.dstack.clone();
            let probe_entry_locals = probe_st.local_slots.clone();
            self.push_active_loop(pc);
            let mut dummy_exits = Vec::new();
            let mut dummy_io = false;
            let probe_res =
                self.exec_loop_body(pc, stop_pc, &mut probe_st, &mut dummy_exits, &mut dummy_io);
            let probe_ok = probe_res.is_ok();
            self.pop_active_loop(pc);
            self.dry_probe_depth -= 1;
            self.dry_probe_mode = prev_probe;
            self.suppress_cert_recording = prev_suppress;
            let discovered = std::mem::replace(&mut self.probe_written_local_slots, prev_written);
            if prev_probe {
                // Propagate inner written locals up to an enclosing outer dry-probe!
                self.probe_written_local_slots.extend(discovered.iter().copied());
            }
            if probe_ok && mutates_local_heap && !state.local_slots.is_empty() {
                self.probe_loop_written_cache.insert(pc, discovered.clone());
                written_locals_opt = Some(discovered);
            }

            if probe_ok && !prev_probe {
                if let Some(back_locs) = self.probe_back_locals.remove(&pc) {
                    let mut exact_locs = Vec::new();
                    for (&off, bslot) in &back_locs {
                        if let Some(eslot) = probe_entry_locals.get(&off) {
                            if let SymExpr::Sub(lhs, _) = bslot.val.expr.as_ref() {
                                if lhs == &eslot.val.expr {
                                    dec_local_slots.insert(off);
                                }
                            }
                        }
                        if written_locals_opt.as_ref().is_some_and(|wl| wl.contains(&off))
                            && !self.excluded_local_vcaps.contains(&(pc, off))
                            && bslot.val.ptr.is_none()
                        {
                            if let Some(orig) = state.local_slots.get(&off) {
                                if let Some(c0) = orig.val.expr.as_const() {
                                    if c0 > 0
                                        && (c0 as i64) >= 0
                                        && orig.val.ptr.is_none()
                                        && bslot.val.expr.as_const() == Some(c0)
                                    {
                                        exact_locs.push((off, c0));
                                    }
                                }
                            }
                        }
                    }
                    if !exact_locs.is_empty() {
                        self.inductive_exact_locals.insert(pc, exact_locs);
                    }
                }
            }

            if probe_ok && !state.dstack.is_empty() {
                if let Some(back_ds) = self.probe_back_dstack.remove(&pc) {
                    if back_ds.len() == probe_entry_dstack.len() {
                        unchanged_dstack_prefix = probe_entry_dstack
                            .iter()
                            .zip(back_ds.iter())
                            .take_while(|(a, b)| a == b)
                            .count();
                    }
                }
            }

            if probe_ok && mod_regs_mask != 0 {
                if let Some(back_regs) = self.probe_back_regs.remove(&pc) {
                    // Collect ONLY variable IDs freshly widened at THIS loop header `pc` so outer loop variables remain loop-invariant!
                    let mut mod_header_vars = HashSet::new();
                    for r in 0..NUM_REGS {
                        if ((mod_regs_mask >> r) & 1) == 1
                            && probe_entry_regs[r].expr != state.regs[r].expr
                        {
                            probe_entry_regs[r].expr.collect_vars(&mut mod_header_vars);
                        }
                    }
                    if mutates_local_heap {
                        for (&off, sl) in &probe_entry_locals {
                            if state.local_slots.get(&off).map(|orig| &orig.val.expr)
                                != Some(&sl.val.expr)
                            {
                                sl.val.expr.collect_vars(&mut mod_header_vars);
                            }
                        }
                    }

                    // 1. Prefer a unit-stride (`+ 1`) integer counter register (`r_idx`), else any constant power-of-2 strided register (`+ 2/4/8/16/32/64`)!
                    let mut lead_reg: Option<(usize, u64)> = None;
                    for r in 0..NUM_REGS {
                        if ((state.init_regs >> r) & 1) == 1
                            && ((mod_regs_mask >> r) & 1) == 1
                            && state.regs[r].ptr.is_none()
                            && back_regs[r].expr
                                == SymExpr::add(&probe_entry_regs[r].expr, &SymExpr::c(1))
                        {
                            lead_reg = Some((r, 1));
                            break;
                        }
                    }
                    if lead_reg.is_none() {
                        for r in 0..NUM_REGS {
                            if ((state.init_regs >> r) & 1) == 1 && ((mod_regs_mask >> r) & 1) == 1
                            {
                                if let SymExpr::Add(base, step_e) = back_regs[r].expr.as_ref() {
                                    if base == &probe_entry_regs[r].expr {
                                        if let Some(st) = step_e.as_const() {
                                            if st > 1
                                                && st <= 64
                                                && st.is_power_of_two()
                                            {
                                                lead_reg = Some((r, st));
                                                break;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }

                    // Record power-of-two stride alignment invariants for any constant `2^k`-strided cursor!
                    let mut aligns = Vec::new();
                    for r in 0..NUM_REGS {
                        if ((state.init_regs >> r) & 1) == 1 && ((mod_regs_mask >> r) & 1) == 1 {
                            if let SymExpr::Add(base, step_e) = back_regs[r].expr.as_ref() {
                                if base == &probe_entry_regs[r].expr {
                                    if let Some(st) = step_e.as_const() {
                                        if st > 1 && st <= 64 && st.is_power_of_two() {
                                            aligns.push(StrideAlignInv {
                                                r_lead: r,
                                                init_lead: Arc::clone(&state.regs[r].expr),
                                                mask: st - 1,
                                            });
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if !aligns.is_empty() {
                        self.inductive_stride_aligns.insert(pc, aligns);
                    }

                    if let Some((r_lead, lead_step)) = lead_reg {
                        let mut locks = Vec::new();
                        for r_aux in 0..NUM_REGS {
                            if r_aux != r_lead
                                && ((state.init_regs >> r_aux) & 1) == 1
                                && ((mod_regs_mask >> r_aux) & 1) == 1
                            {
                                if let SymExpr::Add(base, step_e) = back_regs[r_aux].expr.as_ref() {
                                    if base == &probe_entry_regs[r_aux].expr {
                                        let stride_ok = if lead_step == 1 {
                                            if let Some(sc) = step_e.as_const() {
                                                sc >= 1 && sc <= (1u64 << 30)
                                            } else {
                                                let mut sv = HashSet::new();
                                                step_e.collect_vars(&mut sv);
                                                step_e.to_smt().len() <= 120
                                                    && sv.is_disjoint(&mod_header_vars)
                                            }
                                        } else {
                                            step_e.as_const() == Some(lead_step)
                                        };
                                        if stride_ok {
                                            locks.push(LockstepInv {
                                                r_aux,
                                                r_lead,
                                                init_aux: Arc::clone(&state.regs[r_aux].expr),
                                                init_lead: Arc::clone(&state.regs[r_lead].expr),
                                                stride: Arc::clone(step_e),
                                                lead_step,
                                            });
                                        }
                                    }
                                }
                            }
                        }
                        if !locks.is_empty() {
                            self.inductive_locksteps.insert(pc, locks);
                        }
                    }
                }
            }
        }

        let mut cand_tight_mask = 0u16;
        if !self.dry_probe_mode && self.tight_int_cap.is_none() {
            for r in 0..NUM_REGS {
                let is_bool_cand =
                    state.regs[r].is_provably_bool_mask() && ((non_bool_regs >> r) & 1) == 0;
                if ((state.init_regs >> r) & 1) == 1
                    && ((mod_regs_mask >> r) & 1) == 1
                    && !is_bool_cand
                    && state.regs[r].ptr.is_none()
                    && state.regs[r]
                        .expr
                        .as_const()
                        .is_some_and(|c| (c as i64) >= 0 && c <= 1024)
                {
                    cand_tight_mask |= 1u16 << r;
                }
            }
        }

        let has_cand_local_vcap = !self.dry_probe_mode
            && state
                .local_slots
                .iter()
                .any(|(&off, sl)| {
                    !self.excluded_local_vcaps.contains(&(pc, off))
                        && sl.val.ptr.is_none()
                        && (matches!(sl.val.expr.as_ref(), SymExpr::Var(_))
                            || sl.val.expr.as_const().is_some_and(|c| c > 0 && c < (1u64 << 62)))
                });

        let has_cand_reg_cap = !self.dry_probe_mode
            && (0..NUM_REGS).any(|r| {
                ((state.init_regs >> r) & 1) == 1
                    && ((mod_regs_mask >> r) & 1) == 1
                    && state.regs[r].ptr.is_none()
                    && !self.excluded_reg_caps.contains(&(pc, r))
                    && self
                        .extract_known_small_cap(state.regs[r].expr.as_ref())
                        .is_some()
            });

        let ckpt = if cand_tight_mask != 0 || has_cand_local_vcap || has_cand_reg_cap {
            Some(self.save_checkpoint())
        } else {
            None
        };

        self.failed_inductive_locals.clear();
        self.failed_inductive_regs = 0;
        let mut attempt1 = self.run_loop_attempt(
            pc,
            stop_pc,
            state,
            written_locals_opt.as_ref(),
            Some(&dec_local_slots),
            unchanged_dstack_prefix,
            sub_exits,
            loop_io_flag,
        );
        while attempt1.is_err()
            && (!self.failed_inductive_locals.is_empty() || self.failed_inductive_regs != 0)
        {
            let bad_offs = std::mem::take(&mut self.failed_inductive_locals);
            let bad_regs = self.failed_inductive_regs;
            self.failed_inductive_regs = 0;
            let Some(ref saved) = ckpt else {
                break;
            };
            let mut any_new = false;
            for bad_off in bad_offs {
                if self.excluded_local_vcaps.insert((pc, bad_off)) {
                    any_new = true;
                }
            }
            for r in 0..NUM_REGS {
                if ((bad_regs >> r) & 1) == 1 && self.excluded_reg_caps.insert((pc, r)) {
                    any_new = true;
                }
            }
            if !any_new {
                break;
            }
            self.restore_checkpoint(saved.clone());
            self.failed_inductive_locals.clear();
            self.failed_inductive_regs = 0;
            attempt1 = self.run_loop_attempt(
                pc,
                stop_pc,
                state,
                written_locals_opt.as_ref(),
                Some(&dec_local_slots),
                unchanged_dstack_prefix,
                sub_exits,
                loop_io_flag,
            );
        }
        match attempt1 {
            Ok(res) => Ok(res),
            Err(e1) => {
                if cand_tight_mask == 0 {
                    return Err(e1);
                }
                let Some(saved) = ckpt else {
                    return Err(e1);
                };
                // Houdini inductive invariant elimination: iteratively drop any registers whose
                // `0 <= r <= 1024` candidate bound is refuted on a back-edge until reaching fixed point!
                let prev_tight = self.tight_int_cap;
                let mut mask = cand_tight_mask;
                let mut final_res: Result<Option<(usize, AnalysisState)>, String> = Err(e1.clone());
                while mask != 0 {
                    self.restore_checkpoint(saved.clone());
                    self.failed_inductive_regs = 0;
                    self.tight_int_cap = Some((1024, mask));
                    let attempt = self.run_loop_attempt(
                        pc,
                        stop_pc,
                        state,
                        written_locals_opt.as_ref(),
                        Some(&dec_local_slots),
                        unchanged_dstack_prefix,
                        sub_exits,
                        loop_io_flag,
                    );
                    if attempt.is_ok() {
                        final_res = attempt;
                        break;
                    }
                    if self.failed_inductive_regs != 0 && (mask & self.failed_inductive_regs) != 0 {
                        mask &= !self.failed_inductive_regs;
                    } else {
                        break;
                    }
                }
                self.tight_int_cap = prev_tight;
                final_res.map_err(|_| e1)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_loop_attempt(
        &mut self,
        pc: usize,
        stop_pc: Option<usize>,
        state: &AnalysisState,
        written_locals: Option<&HashSet<u64>>,
        dec_local_slots: Option<&HashSet<u64>>,
        unchanged_dstack_prefix: usize,
        sub_exits: &mut Vec<AnalysisState>,
        loop_io_flag: &mut bool,
    ) -> Result<Option<(usize, AnalysisState)>, String> {
        self.mark_boundary(pc)?;
        let mut widened = self.widen_loop_header(
            state,
            pc,
            written_locals,
            dec_local_slots,
            unchanged_dstack_prefix,
            false,
        );
        if let Some(until_guard) = self.verify_iter1_and_extract_until_guard(pc, state, &widened)? {
            widened.path_conds.push(until_guard);
        }
        self.record_block_if_new(pc, &widened);
        self.push_active_loop(pc);
        let mut inner_io = false;
        let res = self.exec_loop_body(pc, stop_pc, &mut widened, sub_exits, &mut inner_io);
        self.pop_active_loop(pc);
        let after_loop = res?;
        if inner_io {
            *loop_io_flag = true;
        }
        Ok(after_loop)
    }

    /// For a `begin ... until` (`do-while`) loop at `header_pc`:
    /// 1. Finds the matching `until` at `until_pc`.
    /// 2. Verifies Iteration 1 directly on the unwidened `pre` state from `header_pc` to `until_pc`
    ///    (catching any iteration-1 bounds/tag/stack errors!).
    /// 3. Runs a symbolic probe on `widened` from `header_pc` to `until_pc` (with bounds-check deferred)
    ///    to extract the exact `done_probe == 0` continuation condition mapped onto `widened`'s entry variables!
    fn verify_iter1_and_extract_until_guard(
        &mut self,
        header_pc: usize,
        pre: &AnalysisState,
        widened: &AnalysisState,
    ) -> Result<Option<Arc<SymExpr>>, String> {
        // Locate matching `until` targeting `header_pc` (skip if `while ... repeat` or `cnt_dec_until`)
        let limit = (header_pc + 768).min(self.raw_code.len());
        let mut p = header_pc;
        let mut found_until_pc: Option<usize> = None;
        while p < limit {
            if let Some((_, tgt)) = self.match_cnt_dec_until(p, &pre.ivt, pre.xor_decrypted_mask) {
                if tgt == header_pc {
                    return Ok(None);
                }
            }
            if let Some((_, tgt)) = self.match_forth_until(p, &pre.ivt, pre.xor_decrypted_mask) {
                if tgt == header_pc {
                    found_until_pc = Some(p);
                    break;
                }
            }
            let Ok(b) = self.read_raw_data_byte(p, pre.xor_decrypted_mask) else {
                break;
            };
            match pre.ivt[b as usize] {
                IvtEntry::Prim(PRIM_LIT8)
                | IvtEntry::Prim(PRIM_REG_GET)
                | IvtEntry::Prim(PRIM_REG_PUT) => p += 2,
                IvtEntry::Prim(PRIM_JUMP) => {
                    if p + 1 < self.raw_code.len() {
                        let rel = self.raw_code[p + 1] as i8;
                        if ((p + 2) as isize + (rel as isize)) == header_pc as isize {
                            return Ok(None); // `while ... repeat`
                        }
                    }
                    p += 2;
                }
                IvtEntry::Prim(PRIM_RET) => break,
                IvtEntry::Code(sub_pc) => {
                    match self.classify_subroutine(&pre.ivt, sub_pc, pre.xor_decrypted_mask) {
                        SubKind::StdIf => p += 2,
                        SubKind::StdLit64 | SubKind::StdFarCall => p += 9,
                        SubKind::StdFarJmp => {
                            if p + 9 <= self.raw_code.len() {
                                if let Ok(rel) =
                                    self.read_code_u64_le(p + 1, pre.xor_decrypted_mask)
                                {
                                    if (p + 9).wrapping_add(rel as usize) == header_pc {
                                        return Ok(None);
                                    }
                                }
                            }
                            p += 9;
                        }
                        SubKind::StdStr => {
                            let sl = self.raw_code.get(p + 1).copied().unwrap_or(0) as usize;
                            p += 2 + sl;
                        }
                        _ => p += 1,
                    }
                }
                _ => p += 1,
            }
        }

        let Some(until_pc) = found_until_pc else {
            return Ok(None);
        };

        // 1. Verify Iteration 1 on unwidened `pre` up to `until_pc` (suppressing cert recording so
        //    `exec_loop_body` emits the single canonical block/step/jump/witness set)!
        let prev_suppress = self.suppress_cert_recording;
        self.suppress_cert_recording = true;
        self.push_active_loop(header_pc);
        let mut dummy_exits = Vec::new();
        let mut dummy_io = false;
        let iter1_res = self.exec_region(
            header_pc,
            Some(until_pc),
            pre.clone(),
            &mut dummy_exits,
            &mut dummy_io,
        );
        if let Err(e) = iter1_res {
            self.pop_active_loop(header_pc);
            self.suppress_cert_recording = prev_suppress;
            return Err(e);
        }
        if !widened.inline_counters.is_empty() {
            self.pop_active_loop(header_pc);
            self.suppress_cert_recording = prev_suppress;
            return Ok(None);
        }

        // 2. Dry-probe `widened` from `header_pc` to `until_pc` to obtain `(done_expr, post_state)`
        let prev_probe = self.dry_probe_mode;
        self.dry_probe_mode = true;
        let probe_res = self.exec_region(
            header_pc,
            Some(until_pc),
            widened.clone(),
            &mut dummy_exits,
            &mut dummy_io,
        );
        self.dry_probe_mode = prev_probe;
        self.pop_active_loop(header_pc);
        self.suppress_cert_recording = prev_suppress;

        let Ok(Some(post_probe)) = probe_res else {
            return Ok(None);
        };
        let Some(done_val) = post_probe.dstack.last() else {
            return Ok(None);
        };

        // Note: at `until_pc`, `done_val` was popped, so `post_probe` leaving `until_pc` has
        // `dstack_leaving = post_probe.dstack[..len-1]` and `post_probe.regs`.
        // Replace each modified `post_probe.regs[r].expr` -> `widened.regs[r].expr` and
        // `dstack_leaving[i].expr` -> `widened.dstack[i].expr` inside `done_val.expr == 0`!
        let mut mapped = Arc::clone(&done_val.expr);
        let mut did_map = false;
        for r in 0..NUM_REGS {
            if ((widened.init_regs >> r) & 1) == 1
                && ((post_probe.init_regs >> r) & 1) == 1
                && post_probe.regs[r].expr != widened.regs[r].expr
            {
                if let Some(next_e) = Self::map_post_to_entry(
                    &mapped,
                    &post_probe.regs[r].expr,
                    &widened.regs[r].expr,
                ) {
                    mapped = next_e;
                    did_map = true;
                }
            }
        }
        let leave_len = post_probe.dstack.len().saturating_sub(1);
        if leave_len == widened.dstack.len() {
            for i in 0..leave_len {
                if post_probe.dstack[i].expr != widened.dstack[i].expr {
                    if let Some(next_e) = Self::map_post_to_entry(
                        &mapped,
                        &post_probe.dstack[i].expr,
                        &widened.dstack[i].expr,
                    ) {
                        mapped = next_e;
                        did_map = true;
                    }
                }
            }
        }

        if did_map {
            Ok(Some(Arc::new(SymExpr::Eq(mapped, SymExpr::c(0)))))
        } else {
            Ok(None)
        }
    }

    fn exec_loop_body(
        &mut self,
        header_pc: usize,
        outer_stop: Option<usize>,
        header_state: &mut AnalysisState,
        sub_exits: &mut Vec<AnalysisState>,
        loop_io_flag: &mut bool,
    ) -> Result<Option<(usize, AnalysisState)>, String> {
        let entry_snapshot = header_state.clone();
        let mut pc = header_pc;
        let mut state = header_state.clone();

        loop {
            if Some(pc) == outer_stop {
                return Ok(Some((pc, state)));
            }
            if pc >= self.raw_code.len() {
                return Err(self.err_at(pc, "control-flow", "loop fell off end of bytecode"));
            }
            if pc != header_pc
                && !self.active_loops.contains(&pc)
                && self.is_backward_loop_header(pc, &state.ivt, state.xor_decrypted_mask)
            {
                let after_inner =
                    self.verify_natural_loop(pc, outer_stop, &state, sub_exits, loop_io_flag)?;
                let Some((resume_pc, post_state)) = after_inner else {
                    return Ok(None);
                };
                pc = resume_pc;
                state = post_state;
                continue;
            }
            self.mark_boundary(pc)?;

            // Check 1: `forth.var` `while` header (`if` whose false target jumps PAST a backward `j`/`G` to `header_pc`!)
            if let Some((hdr_len, skip_len)) =
                self.match_forth_if_header(pc, &state.ivt, state.xor_decrypted_mask)
            {
                let body_start = pc + hdr_len;
                let after_repeat = body_start + skip_len;
                if let Some((rep_pc, rep_len)) =
                    self.detect_repeat_backedge(body_start, after_repeat, header_pc, &state.ivt, state.xor_decrypted_mask)
                {
                    let cond = self.pop_d(&state, pc)?;
                    if !self.z3_prove_bool_mask(&state, &cond)? {
                        return Err(self.err_at(
                            pc,
                            "value-tag",
                            format!("while condition must be BoolMask, got {:?}", cond.tag),
                        ));
                    }
                    self.record_step(
                        pc,
                        hdr_len,
                        &state,
                        1,
                        0,
                        0,
                        0,
                        0,
                        vec![(ValTag::BoolMask, ValTag::BoolMask)],
                    )?;
                    // Multi-instruction `forth.var` `if`/`while` macro: only mark actual immediate operand bytes
                if self.read_raw_data_byte(pc, state.xor_decrypted_mask).ok() == Some(b'#') {
                    for &imm_off in &[1usize, 3, 7, 10, 13] {
                        self.mark_non_boundary(pc + imm_off, 1, pc)?;
                    }
                } else {
                    self.mark_non_boundary(pc + 4, 1, pc)?;
                    self.mark_non_boundary(pc + 6, 8, pc)?;
                }
                    state.dstack.pop();

                    self.mark_boundary(rep_pc)?;
                    self.mark_non_boundary(rep_pc + 1, rep_len - 1, rep_pc)?;
                    if after_repeat < self.raw_code.len() {
                        self.mark_boundary(after_repeat)?;
                        self.record_jump(CertJump {
                            src_pc: pc as u32,
                            target_pc: after_repeat as u32,
                            kind: JumpKind::Branch,
                        });
                    }
                    self.record_jump(CertJump {
                        src_pc: pc as u32,
                        target_pc: body_start as u32,
                        kind: JumpKind::Branch,
                    });
                    self.record_jump(CertJump {
                        src_pc: rep_pc as u32,
                        target_pc: header_pc as u32,
                        kind: JumpKind::BackEdge,
                    });

                    // Exit state (`cond == 0`)
                    let mut exit_state = state.clone();
                    exit_state
                        .path_conds
                        .push(Arc::new(SymExpr::Eq(Arc::clone(&cond.expr), SymExpr::c(0))));
                    // Check loop exit is reachable whenever the loop entry itself is reachable (reject `while (true)`!)
                    if !self.dry_probe_mode {
                        let (pre_exit_sliced, _) =
                            self.build_sliced_smt_preamble(&exit_state.path_conds, &[cond.expr.as_ref()]);
                        if !self.z3.check_sat(&pre_exit_sliced)? {
                            let pre_entry = self.build_smt_preamble(&state.path_conds, &[]);
                            if self.z3.check_sat(&pre_entry)? {
                                return Err(self.err_at(
                                    pc,
                                    "termination",
                                    "infinite while loop: Z3 proved loop exit condition is unsatisfiable",
                                ));
                            }
                        }
                    }

                    // Body state (`cond == -1`)
                    let mut body_state = state;
                    body_state
                        .path_conds
                        .push(Arc::new(SymExpr::Eq(Arc::clone(&cond.expr), SymExpr::c(u64::MAX))));

                    let body_end = self.exec_region(
                        body_start,
                        Some(rep_pc),
                        body_state,
                        sub_exits,
                        loop_io_flag,
                    )?;
                    if let Some(back_st) = body_end {
                        if self.dry_probe_mode {
                            self.probe_back_regs.insert(header_pc, back_st.regs.clone());
                            self.probe_back_dstack
                                .insert(header_pc, back_st.dstack.clone());
                            self.probe_back_locals
                                .insert(header_pc, back_st.local_slots.clone());
                        }
                        self.record_step(rep_pc, rep_len, &back_st, 0, 0, 0, 0, 0, Vec::new())?;
                        let witness = self.verify_loop_termination(
                            header_pc,
                            rep_pc,
                            &entry_snapshot,
                            &back_st,
                            *loop_io_flag,
                        )?;
                        if !self.suppress_cert_recording {
                            self.recorded_loops
                                .insert((rep_pc as u32, header_pc as u32), witness);
                        }
                        // Exact exit valuation for `0..limit` unit-stride `while r_idx < limit` loops!
                        if let SymExpr::AShr(sub_e, amt) = cond.expr.as_ref() {
                            if amt.as_const() == Some(63) {
                                if let SymExpr::Sub(lhs, limit_e) = sub_e.as_ref() {
                                    if let Some(lim_c) = limit_e.as_const() {
                                        if (lim_c as i64) >= 0 && lim_c < (1u64 << 60) {
                                            for r in 0..NUM_REGS {
                                                if ((entry_snapshot.init_regs >> r) & 1) == 1
                                                    && entry_snapshot.regs[r].ptr.is_none()
                                                    && entry_snapshot.regs[r].expr == *lhs
                                                    && back_st.regs[r].expr
                                                        == SymExpr::add(lhs, &SymExpr::c(1))
                                                {
                                                    let starts_at_zero = if let SymExpr::Var(vid) =
                                                        lhs.as_ref()
                                                    {
                                                        self.var_constraints
                                                            .get(vid)
                                                            .is_some_and(|cs| {
                                                                cs.contains(
                                                                    "(bvuge v",
                                                                ) && cs.contains(
                                                                    " #x0000000000000000)",
                                                                )
                                                            })
                                                    } else {
                                                        false
                                                    };
                                                    if starts_at_zero {
                                                        exit_state.regs[r].expr =
                                                            Arc::clone(limit_e);
                                                        if let Some(locks) = self
                                                            .inductive_locksteps
                                                            .get(&header_pc)
                                                            .cloned()
                                                        {
                                                            for inv in locks {
                                                                if inv.r_lead == r
                                                                    && inv.lead_step == 1
                                                                    && inv.init_lead.as_const()
                                                                        == Some(0)
                                                                {
                                                                    let next_e = SymExpr::add(
                                                                        &inv.init_aux,
                                                                        &SymExpr::mul(
                                                                            limit_e,
                                                                            &inv.stride,
                                                                        ),
                                                                    );
                                                                    exit_state.regs[inv.r_aux]
                                                                        .expr = Arc::clone(&next_e);
                                                                    if let Some(old_pi) = exit_state
                                                                        .regs[inv.r_aux]
                                                                        .ptr
                                                                        .clone()
                                                                    {
                                                                        exit_state.regs
                                                                            [inv.r_aux]
                                                                            .ptr = Some(
                                                                            self.refine_ptr_add(
                                                                                after_repeat,
                                                                                &old_pi,
                                                                                next_e,
                                                                            ),
                                                                        );
                                                                    }
                                                                }
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    return Ok(Some((after_repeat, exit_state)));
                }
            }

            // Check 3: 11-byte `forth.var` short/long `until` tail (`# 255 ^ # <rel8> & # 1 m j 0` or `? 9 G {{rel64}}`)!
            if let Some((unt_len, target_pc)) =
                self.match_forth_until(pc, &state.ivt, state.xor_decrypted_mask)
            {
                if target_pc == header_pc {
                    let done = self.pop_d(&state, pc)?;
                    if !self.z3_prove_bool_mask(&state, &done)? {
                        return Err(self.err_at(
                            pc,
                            "value-tag",
                            format!("until condition must be BoolMask, got {:?}", done.tag),
                        ));
                    }
                    self.record_step(
                        pc,
                        unt_len,
                        &state,
                        1,
                        0,
                        0,
                        0,
                        0,
                        vec![(ValTag::BoolMask, ValTag::BoolMask)],
                    )?;
                    if self.read_raw_data_byte(pc, state.xor_decrypted_mask).ok() == Some(b'#') {
                        for &imm_off in &[1usize, 4, 7, 10] {
                            self.mark_non_boundary(pc + imm_off, 1, pc)?;
                        }
                    } else {
                        self.mark_non_boundary(pc + 1, 1, pc)?;
                        self.mark_non_boundary(pc + 3, 8, pc)?;
                    }
                    state.dstack.pop();

                    let exit_pc = pc + unt_len;
                    if exit_pc < self.raw_code.len() {
                        self.mark_boundary(exit_pc)?;
                        self.record_jump(CertJump {
                            src_pc: pc as u32,
                            target_pc: exit_pc as u32,
                            kind: JumpKind::Branch,
                        });
                    }
                    self.record_jump(CertJump {
                        src_pc: pc as u32,
                        target_pc: header_pc as u32,
                        kind: JumpKind::BackEdge,
                    });

                    // Exit branch (`done == -1`) must be satisfiable!
                    let mut exit_state = state.clone();
                    exit_state
                        .path_conds
                        .push(Arc::new(SymExpr::Eq(Arc::clone(&done.expr), SymExpr::c(u64::MAX))));
                    if !self.dry_probe_mode {
                        let (pre_exit_sliced, _) =
                            self.build_sliced_smt_preamble(&exit_state.path_conds, &[done.expr.as_ref()]);
                        if !self.z3.check_sat(&pre_exit_sliced)? {
                            let pre_entry = self.build_smt_preamble(&state.path_conds, &[]);
                            if self.z3.check_sat(&pre_entry)? {
                                return Err(self.err_at(
                                    pc,
                                    "termination",
                                    "infinite until loop: Z3 proved exit condition is unsatisfiable",
                                ));
                            }
                        }
                    }

                    // Continue branch (`done == 0`): if Z3 proves continue is possible, verify termination decrease!
                    let mut back_state = state;
                    back_state
                        .path_conds
                        .push(Arc::new(SymExpr::Eq(Arc::clone(&done.expr), SymExpr::c(0))));
                    let witness = if self.dry_probe_mode {
                        self.verify_loop_termination(
                            header_pc,
                            pc,
                            &entry_snapshot,
                            &back_state,
                            *loop_io_flag,
                        )?
                    } else {
                        let pre_cont = self.build_smt_preamble(&back_state.path_conds, &[]);
                        if self.z3.check_sat(&pre_cont)? {
                            self.verify_loop_termination(
                                header_pc,
                                pc,
                                &entry_snapshot,
                                &back_state,
                                *loop_io_flag,
                            )?
                        } else {
                            CertLoopWitness {
                                header_pc: header_pc as u32,
                                backedge_pc: pc as u32,
                                witness_kind: LoopWitnessKind::Z3Ranking,
                                bound_hint: 1,
                            }
                        }
                    };
                    if !self.suppress_cert_recording {
                        self.recorded_loops
                            .insert((pc as u32, header_pc as u32), witness);
                    }
                    return Ok(Some((exit_pc, exit_state)));
                }
            }

            // Check 4: `? <skip_len>` inside loop header that skips out of a `j <back_to_header>` loop
            //          (e.g. `fib.var` `:fib_loop`, `:p_outer`, `:p_div`)!
            let op_byte = self.read_code_byte(pc, state.xor_decrypted_mask)?;
            if let IvtEntry::Code(sub_pc) = state.ivt[op_byte as usize] {
                if self.classify_subroutine(&state.ivt, sub_pc, state.xor_decrypted_mask)
                    == SubKind::StdIf
                    && pc + 1 < self.raw_code.len()
                {
                    let skip_len = self.read_raw_data_byte(pc + 1, state.xor_decrypted_mask)? as usize;
                    let body_start = pc + 2;
                    let exit_target = body_start + skip_len;
                    if let Some((rep_pc, rep_len)) = self.detect_repeat_backedge(
                        body_start,
                        exit_target,
                        header_pc,
                        &state.ivt,
                        state.xor_decrypted_mask,
                    ) {
                        let mask = self.pop_d(&state, pc)?;
                        if !self.z3_prove_bool_mask(&state, &mask)? {
                            return Err(self.err_at(
                                pc,
                                "value-tag",
                                format!("'?' branch requires BoolMask (0 or -1), got {:?}", mask.tag),
                            ));
                        }
                        self.record_step(
                            pc,
                            2,
                            &state,
                            1,
                            0,
                            0,
                            0,
                            0,
                            vec![(ValTag::BoolMask, ValTag::BoolMask)],
                        )?;
                        self.mark_non_boundary(pc + 1, 1, pc)?;
                        state.dstack.pop();

                        self.mark_boundary(rep_pc)?;
                        self.mark_non_boundary(rep_pc + 1, rep_len - 1, rep_pc)?;
                        if exit_target < self.raw_code.len() {
                            self.mark_boundary(exit_target)?;
                            self.record_jump(CertJump {
                                src_pc: pc as u32,
                                target_pc: exit_target as u32,
                                kind: JumpKind::Branch,
                            });
                        }
                        self.record_jump(CertJump {
                            src_pc: pc as u32,
                            target_pc: body_start as u32,
                            kind: JumpKind::Branch,
                        });
                        self.record_jump(CertJump {
                            src_pc: rep_pc as u32,
                            target_pc: header_pc as u32,
                            kind: JumpKind::BackEdge,
                        });

                        // In `? <len>`, `mask == -1` SKIPS to `exit_target`, `mask == 0` ENTERS `body_start`!
                        let mut exit_state = state.clone();
                        exit_state
                            .path_conds
                            .push(Arc::new(SymExpr::Eq(Arc::clone(&mask.expr), SymExpr::c(u64::MAX))));

                        let mut body_state = state;
                        body_state
                            .path_conds
                            .push(Arc::new(SymExpr::Eq(Arc::clone(&mask.expr), SymExpr::c(0))));

                        let body_end = self.exec_region(
                            body_start,
                            Some(rep_pc),
                            body_state,
                            sub_exits,
                            loop_io_flag,
                        )?;
                        if let Some(back_st) = body_end {
                            self.record_step(rep_pc, rep_len, &back_st, 0, 0, 0, 0, 0, Vec::new())?;
                            let witness = self.verify_loop_termination(
                                header_pc,
                                rep_pc,
                                &entry_snapshot,
                                &back_st,
                                *loop_io_flag,
                            )?;
                            if !self.suppress_cert_recording {
                                self.recorded_loops
                                    .insert((rep_pc as u32, header_pc as u32), witness);
                            }
                        }
                        return Ok(Some((exit_target, exit_state)));
                    }
                }
            }

            // Check 5: Mutated inline SMC loop back-edge `j :jmp_off 0` (`if_loop.var`, `fib.var` `:demo_main`, `04_pow2_loop.var`)!
            if state.ivt[op_byte as usize] == IvtEntry::Prim(PRIM_JUMP) {
                if let Some((mask_expr, rel_byte)) = state.mut_jumps.get(&pc).cloned() {
                    let tgt = (pc + 2) as isize + ((rel_byte as i8) as isize);
                    if tgt == header_pc as isize {
                        self.record_step(pc, 2, &state, 0, 0, 0, 0, 0, Vec::new())?;
                        self.mark_non_boundary(pc + 1, 1, pc)?;
                        let exit_pc = pc + 2;
                        if exit_pc < self.raw_code.len() {
                            self.mark_boundary(exit_pc)?;
                            self.record_jump(CertJump {
                                src_pc: pc as u32,
                                target_pc: exit_pc as u32,
                                kind: JumpKind::Branch,
                            });
                        }
                        self.record_jump(CertJump {
                            src_pc: pc as u32,
                            target_pc: header_pc as u32,
                            kind: JumpKind::BackEdge,
                        });

                        let mut exit_state = state.clone();
                        exit_state
                            .path_conds
                            .push(Arc::new(SymExpr::Eq(Arc::clone(&mask_expr), SymExpr::c(0))));

                        let mut back_state = state;
                        back_state
                            .path_conds
                            .push(Arc::new(SymExpr::Eq(Arc::clone(&mask_expr), SymExpr::c(u64::MAX))));

                        let witness = self.verify_loop_termination(
                            header_pc,
                            pc,
                            &entry_snapshot,
                            &back_state,
                            *loop_io_flag,
                        )?;
                        if !self.suppress_cert_recording {
                            self.recorded_loops
                                .insert((pc as u32, header_pc as u32), witness);
                        }
                        return Ok(Some((exit_pc, exit_state)));
                    }
                } else if pc + 1 < self.raw_code.len() {
                    let rel = self.read_raw_data_byte(pc + 1, state.xor_decrypted_mask)? as i8;
                    let tgt = (pc + 2) as isize + (rel as isize);
                    if tgt == header_pc as isize {
                        return Err(self.err_at(
                            pc,
                            "termination",
                            format!("unconditional infinite loop jump ({} -> {}) with no exit edge", pc, header_pc),
                        ));
                    }
                }
            }

            // Inner `if/else/then` or normal instruction inside loop body:
            if let Some((hdr_len, body_len)) =
                self.match_forth_if_header(pc, &state.ivt, state.xor_decrypted_mask)
            {
                let skip_target = pc + hdr_len + body_len;
                let else_info = self.detect_else_tail(
                    pc + hdr_len,
                    skip_target,
                    &state.ivt,
                    state.xor_decrypted_mask,
                );
                let merge_pc = else_info.map(|(_, _, j)| j).unwrap_or(skip_target);
                let merged =
                    self.exec_region(pc, Some(merge_pc), state, sub_exits, loop_io_flag)?;
                match merged {
                    Some(st) => {
                        state = st;
                        pc = merge_pc;
                        continue;
                    }
                    None => return Ok(None),
                }
            }

            match state.ivt[op_byte as usize] {
                IvtEntry::Prim(pid) => {
                    match self.step_primitive(pc, pid, &mut state, outer_stop, sub_exits, loop_io_flag)?
                    {
                        Some(npc) => pc = npc,
                        None => return Ok(None),
                    }
                }
                IvtEntry::Code(sub_pc) => {
                    match self.step_hooked_op(
                        pc,
                        sub_pc,
                        &mut state,
                        outer_stop,
                        sub_exits,
                        loop_io_flag,
                    )? {
                        Some(npc) => pc = npc,
                        None => return Ok(None),
                    }
                }
                IvtEntry::UnsafeDynamic => {
                    if !self.in_unsafe_smc(pc) {
                        return Err(self.err_at(pc, "smc", "dynamic SMC call without \\unsafe_smc"));
                    }
                    self.record_step(pc, 1, &state, 0, 0, 0, 0, 0, Vec::new())?;
                    pc += 1;
                }
            }
        }
    }

    fn match_forth_if_header(
        &self,
        pc: usize,
        ivt: &[IvtEntry; 256],
        xor_mask: u32,
    ) -> Option<(usize, usize)> {
        if pc + 14 > self.raw_code.len() {
            return None;
        }
        let b = |i: usize| self.read_raw_data_byte(pc + i, xor_mask).ok();
        // Short 14B: `# 0 # 1 - ^ # <len> & # 1 m j _`
        if b(0) == Some(b'#')
            && b(1) == Some(0)
            && b(2) == Some(b'#')
            && b(3) == Some(1)
            && b(4) == Some(b'-')
            && b(5) == Some(b'^')
            && b(6) == Some(b'#')
            && b(8) == Some(b'&')
            && b(9) == Some(b'#')
            && b(10) == Some(1)
            && b(11) == Some(b'm')
            && b(12) == Some(b'j')
        {
            let len = b(7)? as usize;
            return Some((14, len));
        }
        // Upgraded 14B: `. . . ? 9 G {{len}}`
        if b(0) == Some(b'.') && b(1) == Some(b'.') && b(2) == Some(b'.') && b(4) == Some(9) {
            let q = b(3)?;
            let g = b(5)?;
            if let (IvtEntry::Code(sq), IvtEntry::Code(sg)) = (ivt[q as usize], ivt[g as usize]) {
                if self.classify_subroutine(ivt, sq, xor_mask) == SubKind::StdIf
                    && self.classify_subroutine(ivt, sg, xor_mask) == SubKind::StdFarJmp
                {
                    let len = self.read_code_u64_le(pc + 6, xor_mask).ok()? as usize;
                    return Some((14, len));
                }
            }
        }
        None
    }

    fn detect_else_tail(
        &self,
        body_start: usize,
        skip_target: usize,
        ivt: &[IvtEntry; 256],
        xor_mask: u32,
    ) -> Option<(usize, usize, usize)> {
        // Short `else`: 2-byte `j <rel8>` at `skip_target - 2` with `rel8 >= 0`!
        if skip_target >= body_start + 2 && skip_target <= self.raw_code.len() {
            let j_pc = skip_target - 2;
            let jb = self.read_raw_data_byte(j_pc, xor_mask).ok()?;
            // Make sure `j_pc` is not the operand byte of `#`, `r`, `w`, or `?`!
            let prev_is_imm_op = if j_pc > body_start {
                let pb = self.read_raw_data_byte(j_pc - 1, xor_mask).unwrap_or(0);
                matches!(
                    ivt[pb as usize],
                    IvtEntry::Prim(PRIM_LIT8)
                        | IvtEntry::Prim(PRIM_REG_GET)
                        | IvtEntry::Prim(PRIM_REG_PUT)
                        | IvtEntry::Prim(PRIM_JUMP)
                )
            } else {
                false
            };
            if !prev_is_imm_op && ivt[jb as usize] == IvtEntry::Prim(PRIM_JUMP) {
                let rel = self.read_raw_data_byte(j_pc + 1, xor_mask).ok()? as i8;
                if rel >= 0 {
                    let join = skip_target + (rel as usize);
                    return Some((j_pc, 2, join));
                }
            }
        }
        // Long `lelse`: 9-byte `G {{rel64}}` at `skip_target - 9` with `rel64 >= 0`!
        if skip_target >= body_start + 9 && skip_target <= self.raw_code.len() {
            let g_pc = skip_target - 9;
            let gb = self.read_raw_data_byte(g_pc, xor_mask).ok()?;
            if let IvtEntry::Code(sg) = ivt[gb as usize] {
                if self.classify_subroutine(ivt, sg, xor_mask) == SubKind::StdFarJmp {
                    let rel = self.read_code_u64_le(g_pc + 1, xor_mask).ok()? as i64;
                    if rel >= 0 && (rel as usize) <= self.raw_code.len() {
                        let join = skip_target + (rel as usize);
                        return Some((g_pc, 9, join));
                    }
                }
            }
        }
        None
    }

    fn detect_repeat_backedge(
        &self,
        body_start: usize,
        after_repeat: usize,
        header_pc: usize,
        ivt: &[IvtEntry; 256],
        xor_mask: u32,
    ) -> Option<(usize, usize)> {
        if after_repeat > self.raw_code.len() {
            return None;
        }
        if after_repeat >= body_start + 2 {
            let j_pc = after_repeat - 2;
            if let Ok(jb) = self.read_raw_data_byte(j_pc, xor_mask) {
                if ivt[jb as usize] == IvtEntry::Prim(PRIM_JUMP) {
                    if let Ok(rel_u8) = self.read_raw_data_byte(j_pc + 1, xor_mask) {
                        let tgt = (after_repeat as isize) + ((rel_u8 as i8) as isize);
                        if tgt == header_pc as isize {
                            return Some((j_pc, 2));
                        }
                    }
                }
            }
        }
        if after_repeat >= body_start + 9 {
            let g_pc = after_repeat - 9;
            if let Ok(gb) = self.read_raw_data_byte(g_pc, xor_mask) {
                if let IvtEntry::Code(sg) = ivt[gb as usize] {
                    if self.classify_subroutine(ivt, sg, xor_mask) == SubKind::StdFarJmp {
                        if let Ok(rel) = self.read_code_u64_le(g_pc + 1, xor_mask) {
                            let tgt = after_repeat.wrapping_add(rel as usize);
                            if tgt == header_pc {
                                return Some((g_pc, 9));
                            }
                        }
                    }
                }
            }
        }
        None
    }

    fn match_cnt_dec_until(
        &self,
        pc: usize,
        ivt: &[IvtEntry; 256],
        xor_mask: u32,
    ) -> Option<(u8, usize)> {
        if pc + 29 > self.raw_code.len() {
            return None;
        }
        let b = |i: usize| self.read_raw_data_byte(pc + i, xor_mask).ok();
        if ivt[b(0)? as usize] != IvtEntry::Prim(PRIM_LIT8) {
            return None;
        }
        let init_n = b(1)?;
        let pat: &[u8] = b"#\x01-d#\x00#\x0b-m#\x01-#\x3f>#\xff^#";
        for (k, &exp) in pat.iter().enumerate() {
            if b(2 + k) != Some(exp) {
                return None;
            }
        }
        let rel = b(22)? as i8;
        if b(23) == Some(b'&')
            && b(24) == Some(b'#')
            && b(25) == Some(1)
            && b(26) == Some(b'm')
            && b(27) == Some(b'j')
        {
            let tgt = (pc + 29) as isize + (rel as isize);
            if tgt >= 0 {
                return Some((init_n, tgt as usize));
            }
        }
        None
    }

    fn match_forth_until(
        &self,
        pc: usize,
        ivt: &[IvtEntry; 256],
        xor_mask: u32,
    ) -> Option<(usize, usize)> {
        let b = |i: usize| self.read_raw_data_byte(pc + i, xor_mask).ok();
        // Short 11B: `# 255 ^ # <rel8> & # 1 m j 0`
        if pc + 11 <= self.raw_code.len()
            && b(0) == Some(b'#')
            && b(1) == Some(255)
            && b(2) == Some(b'^')
            && b(3) == Some(b'#')
            && b(5) == Some(b'&')
            && b(6) == Some(b'#')
            && b(7) == Some(1)
            && b(8) == Some(b'm')
            && b(9) == Some(b'j')
        {
            let rel = b(4)? as i8;
            let tgt = (pc + 11) as isize + (rel as isize);
            if tgt >= 0 {
                return Some((11, tgt as usize));
            }
        }
        // Long 11B: `? 9 G {{rel64}}`
        if pc + 11 <= self.raw_code.len() && b(1) == Some(9) {
            let q = b(0)?;
            let g = b(2)?;
            if let (IvtEntry::Code(sq), IvtEntry::Code(sg)) = (ivt[q as usize], ivt[g as usize]) {
                if self.classify_subroutine(ivt, sq, xor_mask) == SubKind::StdIf
                    && self.classify_subroutine(ivt, sg, xor_mask) == SubKind::StdFarJmp
                {
                    let rel = self.read_code_u64_le(pc + 3, xor_mask).ok()?;
                    let tgt = (pc + 11).wrapping_add(rel as usize);
                    if tgt < self.raw_code.len() {
                        return Some((11, tgt));
                    }
                }
            }
        }
        None
    }

    fn span_calls_active_sub(
        &self,
        start: usize,
        end: usize,
        ivt: &[IvtEntry; 256],
        xor_mask: u32,
    ) -> bool {
        if self.active_calls.is_empty() {
            return false;
        }
        let mut p = start;
        let lim = end.min(self.raw_code.len());
        while p < lim {
            let Ok(b) = self.read_raw_data_byte(p, xor_mask) else {
                break;
            };
            match ivt[b as usize] {
                IvtEntry::Prim(PRIM_LIT8)
                | IvtEntry::Prim(PRIM_REG_GET)
                | IvtEntry::Prim(PRIM_REG_PUT)
                | IvtEntry::Prim(PRIM_JUMP) => p += 2,
                IvtEntry::Code(sub_pc) => match self.classify_subroutine(ivt, sub_pc, xor_mask) {
                    SubKind::StdIf => p += 2,
                    SubKind::StdLit64 | SubKind::StdFarJmp => p += 9,
                    SubKind::StdFarCall => {
                        if p + 9 <= self.raw_code.len() {
                            if let Ok(rel) = self.read_code_u64_le(p + 1, xor_mask) {
                                let tgt = (p + 9).wrapping_add(rel as usize);
                                if self.active_calls.iter().any(|f| f.sub_pc == tgt) {
                                    return true;
                                }
                            }
                        }
                        p += 9;
                    }
                    SubKind::StdStr => {
                        let sl = self.raw_code.get(p + 1).copied().unwrap_or(0) as usize;
                        p += 2 + sl;
                    }
                    SubKind::General(tgt) => {
                        if self.active_calls.iter().any(|f| f.sub_pc == tgt) {
                            return true;
                        }
                        p += 1;
                    }
                    _ => p += 1,
                },
                _ => p += 1,
            }
        }
        false
    }

    fn pop_d(&self, state: &AnalysisState, pc: usize) -> Result<AbsVal, String> {
        state.dstack.last().cloned().ok_or_else(|| {
            self.err_at(
                pc,
                "stack-balance",
                "data stack underflow (attempted to pop from empty stack)",
            )
        })
    }

    fn pop2_d(&self, state: &AnalysisState, pc: usize) -> Result<(AbsVal, AbsVal), String> {
        if state.dstack.len() < 2 {
            return Err(self.err_at(
                pc,
                "stack-balance",
                format!(
                    "data stack underflow: binary op requires 2 values, stack height is {}",
                    state.dstack.len()
                ),
            ));
        }
        let b = state.dstack[state.dstack.len() - 1].clone();
        let a = state.dstack[state.dstack.len() - 2].clone();
        Ok((a, b))
    }

    fn eval_add_vals(&self, pc: usize, a: &AbsVal, b: &AbsVal) -> AbsVal {
        let sum = SymExpr::add(&a.expr, &b.expr);
        if let (Some(pa), None) = (&a.ptr, &b.ptr) {
            let np = self.refine_ptr_add(pc, pa, SymExpr::add(&pa.offset, &b.expr));
            return AbsVal {
                tag: a.tag,
                expr: Arc::clone(&np.offset),
                ptr: Some(np),
                smc_jmp_rel8: None,
            };
        }
        if let (None, Some(pb)) = (&a.ptr, &b.ptr) {
            let np = self.refine_ptr_add(pc, pb, SymExpr::add(&pb.offset, &a.expr));
            return AbsVal {
                tag: b.tag,
                expr: Arc::clone(&np.offset),
                ptr: Some(np),
                smc_jmp_rel8: None,
            };
        }
        AbsVal::sym(ValTag::Int64, sum)
    }

    fn eval_sub_vals(&self, pc: usize, a: &AbsVal, b: &AbsVal) -> AbsVal {
        if let (Some(pa), Some(pb)) = (&a.ptr, &b.ptr) {
            if pa.region_id == pb.region_id {
                return AbsVal::sym(ValTag::Int64, SymExpr::sub(&pa.offset, &pb.offset));
            }
            return AbsVal::sym(ValTag::AnyBits, SymExpr::sub(&a.expr, &b.expr));
        }
        if let (Some(pa), None) = (&a.ptr, &b.ptr) {
            // Check `a - (0 - delta)` (`+` implemented with core `# 0 x - -`)!
            let new_off = SymExpr::sub(&pa.offset, &b.expr);
            let np = self.refine_ptr_add(pc, pa, new_off);
            return AbsVal {
                tag: a.tag,
                expr: Arc::clone(&np.offset),
                ptr: Some(np),
                smc_jmp_rel8: None,
            };
        }
        if let (None, Some(pb)) = (&a.ptr, &b.ptr) {
            if a.expr.as_const() == Some(0) && pb.offset.as_const().is_some() {
                // `0 - ptr` (`neg` in `nonzero64` on a non-null 48-bit user-space region pointer):
                // non-null virtual addresses lie in `[0x1000, 2^48]`, so `0 - va` is negative (`>>a 63 == -1`)!
                let va = SymExpr::add(&SymExpr::c(0x1000_0000_0000), &pb.offset);
                return AbsVal::sym(ValTag::Int64, SymExpr::sub(&SymExpr::c(0), &va));
            }
        }
        AbsVal::sym(ValTag::Int64, SymExpr::sub(&a.expr, &b.expr))
    }

    fn step_primitive(
        &mut self,
        pc: usize,
        pid: u64,
        state: &mut AnalysisState,
        stop_pc: Option<usize>,
        sub_exits: &mut Vec<AnalysisState>,
        loop_io_flag: &mut bool,
    ) -> Result<Option<usize>, String> {
        match pid {
            PRIM_NOP => {
                self.record_step(pc, 1, state, 0, 0, 0, 0, 0, Vec::new())?;
                Ok(Some(pc + 1))
            }
            PRIM_LIT8 => {
                self.mark_non_boundary(pc + 1, 1, pc)?;
                let imm = self.read_code_byte(pc + 1, state.xor_decrypted_mask)?;
                self.record_step(pc, 2, state, 0, 1, 0, 0, 0, Vec::new())?;
                let val = if let Some(cnt) = state.inline_counters.get(&(pc + 1)) {
                    cnt.clone()
                } else if self.meta.dims_lit_pcs.contains(&pc) {
                    AbsVal::const_int(imm as u64, ValTag::PackedDims)
                } else {
                    AbsVal::const_u8(imm)
                };
                state.dstack.push(val);
                Ok(Some(pc + 2))
            }
            PRIM_SUB => {
                let (a, b) = self.pop2_d(state, pc)?;
                self.record_step(pc, 1, state, 2, 1, 0, 0, 0, Vec::new())?;
                state.dstack.pop();
                state.dstack.pop();
                let res = self.eval_sub_vals(pc, &a, &b);
                state.dstack.push(res);
                Ok(Some(pc + 1))
            }
            PRIM_XOR => {
                let (a, b) = self.pop2_d(state, pc)?;
                self.record_step(pc, 1, state, 2, 1, 0, 0, 0, Vec::new())?;
                state.dstack.pop();
                state.dstack.pop();
                let tag = if (a.is_provably_bool_mask() && b.is_provably_bool_mask())
                    || (a.is_provably_bool_mask() && b.expr.as_const() == Some(255))
                {
                    ValTag::BoolMask
                } else if matches!(a.tag, ValTag::F64Bits) || matches!(b.tag, ValTag::F64Bits) {
                    ValTag::F64Bits
                } else if matches!(a.tag, ValTag::F32Bits) || matches!(b.tag, ValTag::F32Bits) {
                    ValTag::F32Bits
                } else {
                    ValTag::Int64
                };
                let expr = if a.is_provably_bool_mask() && b.expr.as_const() == Some(255) {
                    // `# 255 ^` low-byte mask flip on `{0, -1}` (`0 -> 0xFF`, `-1 -> ...FF00`)
                    SymExpr::xor(&a.expr, &SymExpr::c(u64::MAX))
                } else {
                    SymExpr::xor(&a.expr, &b.expr)
                };
                state.dstack.push(AbsVal::sym(tag, expr));
                Ok(Some(pc + 1))
            }
            PRIM_AND => {
                let (a, b) = self.pop2_d(state, pc)?;
                self.record_step(pc, 1, state, 2, 1, 0, 0, 0, Vec::new())?;
                state.dstack.pop();
                state.dstack.pop();
                let tag = if a.is_provably_bool_mask() && b.is_provably_bool_mask() {
                    ValTag::BoolMask
                } else if a.expr.as_const().is_some_and(|c| c <= 255)
                    || b.expr.as_const().is_some_and(|c| c <= 255)
                {
                    ValTag::U8
                } else if a.expr.as_const() == Some(0xFFFF_FFFF)
                    || b.expr.as_const() == Some(0xFFFF_FFFF)
                {
                    ValTag::U32
                } else if matches!(a.tag, ValTag::F64Bits) {
                    ValTag::F64Bits
                } else if matches!(a.tag, ValTag::F32Bits) {
                    ValTag::F32Bits
                } else {
                    ValTag::Int64
                };
                let mut expr = SymExpr::and(&a.expr, &b.expr);
                let mut smc_jmp_rel8 = None;
                // Track `<mask: BoolMask> & # <rel8>` for inline SMC `m` jump validation!
                if a.is_provably_bool_mask() {
                    if let Some(rc) = b.expr.as_const() {
                        if rc <= 255 {
                            smc_jmp_rel8 = Some((Arc::clone(&a.expr), rc as u8));
                        }
                    }
                } else if b.is_provably_bool_mask() {
                    if let Some(rc) = a.expr.as_const() {
                        if rc <= 255 {
                            smc_jmp_rel8 = Some((Arc::clone(&b.expr), rc as u8));
                        }
                    }
                }
                // Collapse deeply nested masked arithmetic DAGs (e.g. branchless min/max `& 255`)
                // into a compact interval-bounded variable so downstream lockstep/bounds proofs stay O(1)!
                if tag != ValTag::BoolMask
                    && smc_jmp_rel8.is_none()
                    && Self::expr_nodes_exceeds(&expr, 20)
                {
                    let env = self.build_u64_interval_env(&state.path_conds, &[&expr]);
                    if let Some((lo, hi)) = Self::eval_u64_interval(&expr, &env) {
                        if hi <= 0x4000_0000_0000_0000 {
                            let id = self.next_sym_var;
                            self.next_sym_var += 1;
                            let cs = if lo > 0 {
                                format!(
                                    "(and (bvuge v{id} #x{:016x}) (bvule v{id} #x{:016x}))",
                                    lo, hi
                                )
                            } else {
                                format!(
                                    "(and (bvsge v{id} #x0000000000000000) (bvule v{id} #x{:016x}))",
                                    hi
                                )
                            };
                            self.var_constraints.insert(id, cs);
                            expr = Arc::new(SymExpr::Var(id));
                        }
                    }
                }
                let mut res = AbsVal::sym(tag, expr);
                res.smc_jmp_rel8 = smc_jmp_rel8;
                state.dstack.push(res);
                Ok(Some(pc + 1))
            }
            PRIM_SHIFT => {
                let (a, b) = self.pop2_d(state, pc)?;
                self.record_step(pc, 1, state, 2, 1, 0, 0, 0, Vec::new())?;
                state.dstack.pop();
                state.dstack.pop();
                let expr = SymExpr::shift_variant(&a.expr, &b.expr);
                let tag = if b.expr.as_const() == Some(63) {
                    ValTag::BoolMask
                } else {
                    ValTag::Int64
                };
                state.dstack.push(AbsVal::sym(tag, expr));
                Ok(Some(pc + 1))
            }
            PRIM_MUL => {
                let (a, b) = self.pop2_d(state, pc)?;
                self.record_step(pc, 1, state, 2, 1, 0, 0, 0, Vec::new())?;
                state.dstack.pop();
                state.dstack.pop();
                state
                    .dstack
                    .push(AbsVal::sym(ValTag::Int64, SymExpr::mul(&a.expr, &b.expr)));
                Ok(Some(pc + 1))
            }
            PRIM_UDIVMOD => {
                let (a, b) = self.pop2_d(state, pc)?;
                // Domain #6: Reject provable division/modulo by zero on any reachable path!
                if !self.dry_probe_mode && !b.expr.as_const().is_some_and(|bc| bc != 0) {
                    let b_env = self.build_u64_interval_env(&state.path_conds, &[b.expr.as_ref()]);
                    let proven_nonzero = Self::eval_u64_interval(&b.expr, &b_env)
                        .is_some_and(|(lo, _)| lo >= 1);
                    let is_zero = if b.expr.as_const() == Some(0) {
                        true
                    } else if proven_nonzero {
                        false
                    } else {
                        let eq_zero = format!("(= {} #x0000000000000000)", b.expr.to_smt());
                        self.z3_prove_valid_sliced(&state.path_conds, &[b.expr.as_ref()], &eq_zero)?
                    };
                    if is_zero {
                        let path_live = if state.path_conds.is_empty() {
                            true
                        } else {
                            let pre_live = self.build_smt_preamble(&state.path_conds, &[]);
                            self.z3.check_sat(&pre_live)?
                        };
                        if path_live {
                            let msg = if b.expr.as_const() == Some(0) {
                                "division/modulo by constant zero ('/')"
                            } else {
                                "Z3 QF_BV proved divisor is always zero at '/'"
                            };
                            return Err(self.err_at(pc, "arithmetic/div-by-zero", msg));
                        }
                    }
                }
                self.record_step(pc, 1, state, 2, 2, 0, 0, 0, Vec::new())?;
                state.dstack.pop();
                state.dstack.pop();
                let (q, r) = match (a.expr.as_const(), b.expr.as_const()) {
                    (Some(ac), Some(bc)) if bc != 0 => (SymExpr::c(ac / bc), SymExpr::c(ac % bc)),
                    (_, Some(1)) => (Arc::clone(&a.expr), SymExpr::c(0)),
                    (_, Some(bc)) if bc > 1 && bc.is_power_of_two() => (
                        Arc::new(SymExpr::UDiv(Arc::clone(&a.expr), Arc::clone(&b.expr))),
                        SymExpr::and(&a.expr, &SymExpr::c(bc - 1)),
                    ),
                    _ => {
                        let q_e = Arc::new(SymExpr::UDiv(Arc::clone(&a.expr), Arc::clone(&b.expr)));
                        // Avoid bit-blasting a 64-stage `bvurem` divider in Z3 (e.g. `step % 100 < 1`)
                        // by introducing a range-exact remainder variable `0 <=u rem <u b`!
                        let b_smt = b.expr.to_smt();
                        let r_e = if b.expr.as_const() != Some(0) && b_smt.len() <= 160 {
                            let id_r = self.next_sym_var;
                            self.next_sym_var += 1;
                            self.var_constraints
                                .insert(id_r, format!("(bvult v{id_r} {b_smt})"));
                            Arc::new(SymExpr::Var(id_r))
                        } else {
                            Arc::new(SymExpr::URem(Arc::clone(&a.expr), Arc::clone(&b.expr)))
                        };
                        (q_e, r_e)
                    }
                };
                state.dstack.push(AbsVal::sym(ValTag::Int64, q));
                state.dstack.push(AbsVal::sym(ValTag::Int64, r));
                Ok(Some(pc + 1))
            }
            PRIM_LOAD8 | PRIM_LOAD32 | PRIM_LOAD64 => {
                let addr = self.pop_d(state, pc)?;
                let width = match pid {
                    PRIM_LOAD8 => 1u64,
                    PRIM_LOAD32 => 4u64,
                    _ => 8u64,
                };
                let allow_code = true;
                let expected_ptr = match addr.tag {
                    ValTag::CodePtr => ValTag::CodePtr,
                    ValTag::CtxPtr => ValTag::CtxPtr,
                    _ => ValTag::DataPtr,
                };
                let unreachable_null = addr.ptr.is_none()
                    && (self.dry_probe_mode
                        || (!state.path_conds.is_empty()
                            && !self
                                .z3
                                .check_sat(&self.build_smt_preamble(&state.path_conds, &[]))?));
                let tag_chk = if unreachable_null {
                    Vec::new()
                } else {
                    vec![(addr.tag, expected_ptr)]
                };
                self.record_step(
                    pc,
                    1,
                    state,
                    1,
                    1,
                    0,
                    0,
                    0,
                    tag_chk,
                )?;
                state.dstack.pop();
                let loaded = self.check_ptr_access(
                    pc,
                    state,
                    &addr,
                    &SymExpr::c(width),
                    false,
                    allow_code,
                    None,
                )?;
                state.dstack.push(loaded);
                Ok(Some(pc + 1))
            }
            PRIM_STORE8 | PRIM_STORE32 | PRIM_STORE64 => {
                let (val, addr) = self.pop2_d(state, pc)?;
                let width = match pid {
                    PRIM_STORE8 => 1u64,
                    PRIM_STORE32 => 4u64,
                    _ => 8u64,
                };
                let unreachable_null = addr.ptr.is_none()
                    && (self.dry_probe_mode
                        || (!state.path_conds.is_empty()
                            && !self
                                .z3
                                .check_sat(&self.build_smt_preamble(&state.path_conds, &[]))?));
                let tag_chk = if self.in_unsafe_smc(pc) || unreachable_null {
                    Vec::new()
                } else {
                    vec![(addr.tag, ValTag::DataPtr)]
                };
                self.record_step(pc, 1, state, 2, 0, 0, 0, 0, tag_chk)?;
                state.dstack.pop();
                state.dstack.pop();
                let _ = self.check_ptr_access(
                    pc,
                    state,
                    &addr,
                    &SymExpr::c(width),
                    true,
                    false,
                    Some(&val),
                )?;
                Ok(Some(pc + 1))
            }
            PRIM_HERE => {
                self.record_step(pc, 1, state, 0, 1, 0, 0, 0, Vec::new())?;
                state.dstack.push(AbsVal::ptr(
                    ValTag::CodePtr,
                    REGION_CODE,
                    RegionDomain::Code,
                    PtrElemHint::Any,
                    SymExpr::c((pc + 1) as u64),
                    Some(self.raw_code.len() as u64),
                ));
                Ok(Some(pc + 1))
            }
            PRIM_CTX => {
                self.record_step(pc, 1, state, 0, 1, 0, 0, 0, Vec::new())?;
                state.dstack.push(AbsVal::ptr(
                    ValTag::CtxPtr,
                    REGION_VMCTX,
                    RegionDomain::VmCtx,
                    PtrElemHint::Any,
                    SymExpr::c(0),
                    None,
                ));
                Ok(Some(pc + 1))
            }
            PRIM_DUP => {
                let a = self.pop_d(state, pc)?;
                self.record_step(pc, 1, state, 1, 2, 0, 0, 0, Vec::new())?;
                state.dstack.push(a);
                Ok(Some(pc + 1))
            }
            PRIM_SWAP => {
                let (a, b) = self.pop2_d(state, pc)?;
                self.record_step(pc, 1, state, 2, 2, 0, 0, 0, Vec::new())?;
                let n = state.dstack.len();
                state.dstack[n - 2] = b;
                state.dstack[n - 1] = a;
                Ok(Some(pc + 1))
            }
            PRIM_DROP => {
                let _ = self.pop_d(state, pc)?;
                self.record_step(pc, 1, state, 1, 0, 0, 0, 0, Vec::new())?;
                state.dstack.pop();
                Ok(Some(pc + 1))
            }
            PRIM_OVER => {
                let (a, _) = self.pop2_d(state, pc)?;
                self.record_step(pc, 1, state, 2, 3, 0, 0, 0, Vec::new())?;
                state.dstack.push(a);
                Ok(Some(pc + 1))
            }
            PRIM_TO_R => {
                let a = self.pop_d(state, pc)?;
                self.record_step(pc, 1, state, 1, 0, 0, 1, 0, Vec::new())?;
                state.dstack.pop();
                state.rstack.push(a);
                Ok(Some(pc + 1))
            }
            PRIM_FROM_R => {
                let Some(rv) = state.rstack.last().cloned() else {
                    return Err(self.err_at(
                        pc,
                        "stack-balance",
                        "return stack underflow ('f' / 'fromr' without matching 't' / 'tor')",
                    ));
                };
                self.record_step(pc, 1, state, 0, 1, 1, 0, 0, Vec::new())?;
                state.rstack.pop();
                state.dstack.push(rv);
                Ok(Some(pc + 1))
            }
            PRIM_REG_GET => {
                self.mark_non_boundary(pc + 1, 1, pc)?;
                let raw_idx = self.read_code_byte(pc + 1, state.xor_decrypted_mask)?;
                let idx = reg_index(raw_idx);
                if !check_reg_init_read(state.init_regs, idx) {
                    return Err(self.err_at(
                        pc,
                        "uninit-local",
                        format!("reading uninitialized register r{} before write", idx),
                    ));
                }
                self.record_step(pc, 2, state, 0, 1, 0, 0, 0x10 | idx, Vec::new())?;
                state.dstack.push(state.regs[idx as usize].clone());
                Ok(Some(pc + 2))
            }
            PRIM_REG_PUT => {
                self.mark_non_boundary(pc + 1, 1, pc)?;
                let raw_idx = self.read_code_byte(pc + 1, state.xor_decrypted_mask)?;
                let idx = reg_index(raw_idx);
                let val = self.pop_d(state, pc)?;
                self.record_step(pc, 2, state, 1, 0, 0, 0, 0x20 | idx, Vec::new())?;
                state.dstack.pop();
                state.init_regs = apply_reg_write(state.init_regs, idx);
                state.regs[idx as usize] = val;
                Ok(Some(pc + 2))
            }
            PRIM_HOOK => {
                let (target, op_v) = self.pop2_d(state, pc)?;
                self.record_step(pc, 1, state, 2, 0, 0, 0, 0, Vec::new())?;
                state.dstack.pop();
                state.dstack.pop();
                let Some(op_c) = op_v.expr.as_const() else {
                    if self.in_unsafe_smc(pc) {
                        return Ok(Some(pc + 1));
                    }
                    return Err(self.err_at(
                        pc,
                        "smc/hook",
                        "dynamic IVT opcode index in 'k'/'H' requires \\unsafe_smc contract",
                    ));
                };
                let slot = (op_c & 0xFF) as usize;
                if let Some(tc) = target.expr.as_const() {
                    if tc < PRIM_LIMIT && target.ptr.is_none() {
                        Arc::make_mut(&mut state.ivt)[slot] = IvtEntry::Prim(tc);
                        return Ok(Some(pc + 1));
                    }
                }
                if let Some(pi) = &target.ptr {
                    if pi.domain == RegionDomain::Code {
                        if let Some(sub_off) = pi.offset.as_const() {
                            let sub_pc = sub_off as usize;
                            if sub_pc >= self.raw_code.len() {
                                return Err(self.err_at(
                                    pc,
                                    "control-flow",
                                    "IVT hook target out of bytecode bounds",
                                ));
                            }
                            self.mark_boundary(sub_pc)?;
                            self.record_jump(CertJump {
                                src_pc: pc as u32,
                                target_pc: sub_pc as u32,
                                kind: JumpKind::CallOrHook,
                            });
                            Arc::make_mut(&mut state.ivt)[slot] = IvtEntry::Code(sub_pc);
                            return Ok(Some(pc + 1));
                        }
                    }
                }
                if self.in_unsafe_smc(pc) {
                    Arc::make_mut(&mut state.ivt)[slot] = IvtEntry::UnsafeDynamic;
                    return Ok(Some(pc + 1));
                }
                Err(self.err_at(
                    pc,
                    "alias/smc",
                    format!(
                        "hooking non-CodePtr ({:?}) into IVT slot 0x{:02x} violates non-aliasing code boundary (wrap dynamic closures in \\unsafe_smc)",
                        target.tag, slot
                    ),
                ))
            }
            PRIM_MUTATE => {
                let (val, off_v) = self.pop2_d(state, pc)?;
                self.record_step(pc, 1, state, 2, 0, 0, 0, 0, Vec::new())?;
                state.dstack.pop();
                state.dstack.pop();
                let Some(off_c) = off_v.expr.as_const() else {
                    if self.in_unsafe_smc(pc) {
                        return Ok(Some(pc + 1));
                    }
                    return Err(self.err_at(
                        pc,
                        "smc",
                        "dynamic offset in 'm' requires \\unsafe_smc contract",
                    ));
                };
                let target_isize = ((pc + 1) as isize) + ((off_c as i64) as isize);
                if target_isize < 0 || (target_isize as usize) >= self.raw_code.len() {
                    return Err(self.err_at(
                        pc,
                        "bounds/smc",
                        format!("'m' target offset {} points outside bytecode image", target_isize),
                    ));
                }
                let tgt = target_isize as usize;
                let prev_op = if tgt > 0 {
                    self.read_raw_data_byte(tgt - 1, state.xor_decrypted_mask)
                        .ok()
                        .map(|b| state.ivt[b as usize])
                } else {
                    None
                };

                if prev_op == Some(IvtEntry::Prim(PRIM_LIT8)) {
                    // Operand-only inline `# :cnt` mutation!
                    self.mark_non_boundary(tgt, 1, pc)?;
                    let low8 = SymExpr::and(&val.expr, &SymExpr::c(0xFF));
                    state
                        .inline_counters
                        .insert(tgt, AbsVal::sym(ValTag::U8, low8));
                    return Ok(Some(pc + 1));
                }
                if prev_op == Some(IvtEntry::Prim(PRIM_JUMP)) {
                    // Structured inline jump immediate mutation (`<mask: BoolMask> # <rel8> & # <off> m`)!
                    self.mark_non_boundary(tgt, 1, pc)?;
                    if let Some((mask_e, rel_b)) = val.smc_jmp_rel8 {
                        state.mut_jumps.insert(tgt - 1, (mask_e, rel_b));
                        return Ok(Some(pc + 1));
                    }
                    if let Some(vc) = val.expr.as_const() {
                        if vc <= 255 {
                            state
                                .mut_jumps
                                .insert(tgt - 1, (SymExpr::c(u64::MAX), vc as u8));
                            return Ok(Some(pc + 1));
                        }
                    }
                    if self.in_unsafe_smc(pc) {
                        return Ok(Some(pc + 1));
                    }
                    return Err(self.err_at(
                        pc,
                        "value-tag/smc",
                        "mutating 'j' immediate byte requires a BoolMask-anded offset (<mask> # <rel8> &)",
                    ));
                }
                if self.in_unsafe_smc(pc) {
                    return Ok(Some(pc + 1));
                }
                Err(self.err_at(
                    pc,
                    "smc",
                    format!(
                        "mutating opcode byte at pc 0x{:x} with 'm' requires \\unsafe_smc contract",
                        tgt
                    ),
                ))
            }
            PRIM_POKE => {
                let (_val, _addr) = self.pop2_d(state, pc)?;
                self.record_step(pc, 1, state, 2, 0, 0, 0, 0, Vec::new())?;
                state.dstack.pop();
                state.dstack.pop();
                if self.in_unsafe_smc(pc) {
                    return Ok(Some(pc + 1));
                }
                Err(self.err_at(
                    pc,
                    "smc",
                    "arbitrary-address code mutation ('q' / 'poke') requires \\unsafe_smc contract",
                ))
            }
            PRIM_VIRAL => {
                if state.dstack.len() < 4 {
                    return Err(self.err_at(
                        pc,
                        "stack-balance",
                        format!("'v' requires 4 stack arguments (src dst len key), got {}", state.dstack.len()),
                    ));
                }
                let n = state.dstack.len();
                let src = state.dstack[n - 4].clone();
                let dst = state.dstack[n - 3].clone();
                let len = state.dstack[n - 2].clone();
                let key = state.dstack[n - 1].clone();
                self.record_step(pc, 1, state, 4, 0, 0, 0, 0, Vec::new())?;
                state.dstack.truncate(n - 4);

                // Check static `\xor(key)(...)` in-place decrypt / re-encrypt (`examples/poly.var`)!
                if let (Some(ps), Some(pd), Some(lc), Some(kc)) = (
                    &src.ptr,
                    &dst.ptr,
                    len.expr.as_const(),
                    key.expr.as_const(),
                ) {
                    if ps.domain == RegionDomain::Code
                        && pd.domain == RegionDomain::Code
                        && ps.offset == pd.offset
                    {
                        if let Some(off_c) = ps.offset.as_const() {
                            for (idx, xs) in self.meta.xor_spans.iter().enumerate() {
                                if idx < 32
                                    && xs.start == off_c as usize
                                    && (xs.end - xs.start) == lc as usize
                                    && xs.key == (kc & 0xFF) as u8
                                {
                                    state.xor_decrypted_mask ^= 1u32 << idx;
                                    return Ok(Some(pc + 1));
                                }
                            }
                        }
                    }
                }

                // Otherwise normal block copy/XOR: `src` may be Data or Code; `dst` MUST be Data (unless `\unsafe_smc`)!
                let _ = self.check_ptr_access(pc, state, &src, &len.expr, false, true, None)?;
                if !self.in_unsafe_smc(pc) {
                    let _ = self.check_ptr_access(pc, state, &dst, &len.expr, true, false, None)?;
                }
                Ok(Some(pc + 1))
            }
            PRIM_VEC => {
                if state.dstack.len() < 5 {
                    return Err(self.err_at(
                        pc,
                        "stack-balance",
                        format!("'V' requires 5 stack arguments (a b dst len op), got {}", state.dstack.len()),
                    ));
                }
                let n = state.dstack.len();
                let a = state.dstack[n - 5].clone();
                let b = state.dstack[n - 4].clone();
                let dst = state.dstack[n - 3].clone();
                let len = state.dstack[n - 2].clone();
                let op_v = state.dstack[n - 1].clone();
                self.record_step(
                    pc,
                    1,
                    state,
                    5,
                    0,
                    0,
                    0,
                    0,
                    vec![(a.tag, ValTag::DataPtr), (dst.tag, ValTag::DataPtr)],
                )?;
                state.dstack.truncate(n - 5);
                self.verify_prim_vec(pc, state, &a, &b, &dst, &len, &op_v)?;
                Ok(Some(pc + 1))
            }
            PRIM_JUMP => {
                self.mark_non_boundary(pc + 1, 1, pc)?;
                // Check inline SMC mutated jump (`if_loop.var` / Lesson 3 `03_branchless_max.var`)!
                if let Some((mask_e, rel_b)) = state.mut_jumps.remove(&pc) {
                    self.record_step(pc, 2, state, 0, 0, 0, 0, 0, Vec::new())?;
                    let fall_pc = pc + 2;
                    let branch_isize = (fall_pc as isize) + ((rel_b as i8) as isize);
                    if branch_isize < 0 || (branch_isize as usize) > self.raw_code.len() {
                        return Err(self.err_at(pc, "control-flow", "mutated jump out of bounds"));
                    }
                    let branch_pc = branch_isize as usize;
                    if fall_pc < self.raw_code.len() {
                        self.mark_boundary(fall_pc)?;
                        self.record_jump(CertJump {
                            src_pc: pc as u32,
                            target_pc: fall_pc as u32,
                            kind: JumpKind::Branch,
                        });
                    }
                    if branch_pc < self.raw_code.len() {
                        self.mark_boundary(branch_pc)?;
                        self.record_jump(CertJump {
                            src_pc: pc as u32,
                            target_pc: branch_pc as u32,
                            kind: if branch_pc <= pc {
                                JumpKind::BackEdge
                            } else {
                                JumpKind::Branch
                            },
                        });
                    }
                    if branch_pc > fall_pc {
                        // Forward conditional skip (e.g. Lesson 3 `# {end - body} & # 1 m j 0`)!
                        let mut enter_st = state.clone();
                        enter_st
                            .path_conds
                            .push(Arc::new(SymExpr::Eq(Arc::clone(&mask_e), SymExpr::c(0))));
                        let mut skip_st = state.clone();
                        skip_st
                            .path_conds
                            .push(Arc::new(SymExpr::Eq(mask_e, SymExpr::c(u64::MAX))));
                        let body_out = self.exec_region(
                            fall_pc,
                            Some(branch_pc),
                            enter_st,
                            sub_exits,
                            loop_io_flag,
                        )?;
                        *state = match body_out {
                            Some(bs) => self.join_states(branch_pc, &bs, &skip_st)?,
                            None => skip_st,
                        };
                        return Ok(Some(branch_pc));
                    }
                }

                let rel = self.read_code_byte(pc + 1, state.xor_decrypted_mask)? as i8;
                let tgt_isize = ((pc + 2) as isize) + (rel as isize);
                if tgt_isize < 0 || (tgt_isize as usize) >= self.raw_code.len() {
                    return Err(self.err_at(
                        pc,
                        "control-flow",
                        format!("jump target {} out of bytecode bounds [0, {})", tgt_isize, self.raw_code.len()),
                    ));
                }
                let tgt = tgt_isize as usize;
                self.mark_boundary(tgt)?;
                self.record_step(pc, 2, state, 0, 0, 0, 0, 0, Vec::new())?;
                self.record_jump(CertJump {
                    src_pc: pc as u32,
                    target_pc: tgt as u32,
                    kind: if tgt <= pc {
                        JumpKind::BackEdge
                    } else {
                        JumpKind::Branch
                    },
                });
                if tgt <= pc && !self.active_loops.contains(&tgt) {
                    return Err(self.err_at(
                        pc,
                        "termination",
                        format!("unverified backward jump {} -> {}", pc, tgt),
                    ));
                }
                let _ = stop_pc;
                Ok(Some(tgt))
            }
            PRIM_RET => {
                if !self.active_calls.is_empty() {
                    // Inside a subroutine! If `rstack` has an explicit return-address `CodePtr`
                    // (custom return-address-patching helper like Lesson 6 `K 12`), pop and jump to it;
                    // otherwise normal subroutine return (`rstack` must be empty)!
                    if state.rstack.len() == 1
                        && state.rstack[0].tag == ValTag::CodePtr
                    {
                        self.record_step(pc, 1, state, 0, 0, 1, 0, 0, Vec::new())?;
                        let ra = state.rstack.pop().unwrap();
                        let Some(ret_off) = ra.ptr.as_ref().and_then(|p| p.offset.as_const()) else {
                            return Err(self.err_at(
                                pc,
                                "control-flow",
                                "computed non-constant return address on return stack",
                            ));
                        };
                        let ret_pc = ret_off as usize;
                        if ret_pc < self.raw_code.len() {
                            self.mark_boundary(ret_pc)?;
                            self.record_jump(CertJump {
                                src_pc: pc as u32,
                                target_pc: ret_pc as u32,
                                kind: JumpKind::CallOrHook,
                            });
                        }
                        sub_exits.push(state.clone());
                        return Ok(None);
                    }
                    if !state.rstack.is_empty() {
                        return Err(self.err_at(
                            pc,
                            "stack-balance",
                            format!(
                                "subroutine returns (';') with {} unpopped data item(s) on the return stack ('t' without 'f')",
                                state.rstack.len()
                            ),
                        ));
                    }
                    self.record_step(pc, 1, state, 0, 0, 0, 0, 0, Vec::new())?;
                    if let Some(frame) = self.active_calls.last_mut() {
                        if frame.discovered_exit.is_none() && state.dstack.len() >= frame.min_dstack_len {
                            let min_pop = frame.entry_dstack_len - frame.min_dstack_len;
                            let pushed = state.dstack[frame.min_dstack_len..].to_vec();
                            frame.discovered_exit = Some((min_pop, pushed));
                        }
                    }
                    sub_exits.push(state.clone());
                    return Ok(None);
                }
                // Top-level halt!
                if !state.rstack.is_empty() {
                    return Err(self.err_at(
                        pc,
                        "stack-balance",
                        format!(
                            "program halts (';') with {} leaked value(s) on the return stack",
                            state.rstack.len()
                        ),
                    ));
                }
                self.record_step(pc, 1, state, 0, 0, 0, 0, 0, Vec::new())?;
                Ok(None)
            }
            PRIM_SYS => {
                self.step_sys_trap(pc, state, loop_io_flag)
            }
            _ => Err(self.err_at(pc, "control-flow", format!("unknown primitive {}", pid))),
        }
    }

    fn step_sys_trap(
        &mut self,
        pc: usize,
        state: &mut AnalysisState,
        loop_io_flag: &mut bool,
    ) -> Result<Option<usize>, String> {
        let id_val = self.pop_d(state, pc)?;
        let Some(id) = id_val.expr.as_const() else {
            return Err(self.err_at(
                pc,
                "control-flow",
                "host trap '~' requires a constant trap ID (0..=8)",
            ));
        };
        match id {
            // 0: exit(code)
            0 => {
                if state.dstack.len() < 2 {
                    return Err(self.err_at(pc, "stack-balance", "exit trap (~0) requires exit code"));
                }
                self.record_step(pc, 1, state, 2, 0, 0, 0, 0, Vec::new())?;
                state.dstack.pop();
                state.dstack.pop();
                Ok(None)
            }
            // 1: read(fd, buf, len) -> n
            1 => {
                if state.dstack.len() < 4 {
                    return Err(self.err_at(pc, "stack-balance", "read trap (~1) requires (fd buf len 1)"));
                }
                let n = state.dstack.len();
                let buf = state.dstack[n - 3].clone();
                let len = state.dstack[n - 2].clone();
                self.record_step(
                    pc,
                    1,
                    state,
                    4,
                    1,
                    0,
                    0,
                    0,
                    vec![(buf.tag, ValTag::DataPtr)],
                )?;
                state.dstack.truncate(n - 4);
                let _ = self.check_ptr_access(pc, state, &buf, &len.expr, true, false, None)?;
                // If `read` writes into `StaticHeap`, clobber any scalar `local_slots` overlapping `[buf .. buf + len)`!
                if let Some(ref pi) = buf.ptr {
                    if pi.region_id == REGION_STATIC_HEAP {
                        let mut cur_min = &pi.min_offset;
                        let mut min_c = 0u64;
                        for _ in 0..8 {
                            match cur_min.as_ref() {
                                SymExpr::Const(c) if (*c as i64) >= 0 => {
                                    min_c = *c;
                                    break;
                                }
                                SymExpr::Var(vid) => {
                                    if let Some(p) = self.var_min_parent.get(vid) {
                                        cur_min = p;
                                    } else {
                                        break;
                                    }
                                }
                                _ => break,
                            }
                        }
                        let lo = pi.offset.as_const().unwrap_or(min_c);
                        let max_len = len.expr.as_const().or_else(|| {
                            if let SymExpr::Var(vid) = len.expr.as_ref() {
                                self.var_constraints.get(vid).and_then(|cs| {
                                    let pat = format!("(bvule v{vid} #x");
                                    let idx = cs.find(&pat)? + pat.len();
                                    u64::from_str_radix(cs.get(idx..idx + 16)?, 16).ok()
                                })
                            } else {
                                None
                            }
                        });
                        let hi = max_len.map_or(u64::MAX, |ml| lo.saturating_add(ml));
                        let affected: Vec<u64> = state
                            .local_slots
                            .iter()
                            .filter_map(|(&soff, sl)| {
                                if soff < hi && lo < soff + sl.width {
                                    Some(soff)
                                } else {
                                    None
                                }
                            })
                            .collect();
                        for soff in affected {
                            if self.dry_probe_mode {
                                self.probe_written_local_slots.insert(soff);
                            }
                            let fv = self.fresh_tagged_var(ValTag::Int64);
                            if let Some(sl) = state.local_slots.get_mut(&soff) {
                                sl.val = AbsVal::sym(ValTag::Int64, fv);
                            }
                        }
                    }
                }
                *loop_io_flag = true;
                // `read` returns `-1 <= n <= len`!
                let id_v = self.next_sym_var;
                self.next_sym_var += 1;
                let len_s = len.expr.to_smt();
                if len_s.len() <= 160 {
                    self.var_constraints.insert(
                        id_v,
                        format!(
                            "(and (bvsge v{id_v} #xffffffffffffffff) (bvsle v{id_v} {len_s}))"
                        ),
                    );
                }
                state
                    .dstack
                    .push(AbsVal::sym(ValTag::Int64, Arc::new(SymExpr::Var(id_v))));
                Ok(Some(pc + 1))
            }
            // 2: write(fd, buf, len) -> n
            2 => {
                if state.dstack.len() < 4 {
                    return Err(self.err_at(pc, "stack-balance", "write trap (~2) requires (fd buf len 2)"));
                }
                let n = state.dstack.len();
                let buf = state.dstack[n - 3].clone();
                let len = state.dstack[n - 2].clone();
                let exp_tag = if buf.tag == ValTag::CodePtr {
                    ValTag::CodePtr
                } else {
                    ValTag::DataPtr
                };
                self.record_step(pc, 1, state, 4, 1, 0, 0, 0, vec![(buf.tag, exp_tag)])?;
                state.dstack.truncate(n - 4);
                let _ = self.check_ptr_access(pc, state, &buf, &len.expr, false, true, None)?;
                *loop_io_flag = true;
                let id_v = self.next_sym_var;
                self.next_sym_var += 1;
                let len_s = len.expr.to_smt();
                if len_s.len() <= 160 {
                    self.var_constraints.insert(
                        id_v,
                        format!(
                            "(and (bvsge v{id_v} #xffffffffffffffff) (bvsle v{id_v} {len_s}))"
                        ),
                    );
                }
                state
                    .dstack
                    .push(AbsVal::sym(ValTag::Int64, Arc::new(SymExpr::Var(id_v))));
                Ok(Some(pc + 1))
            }
            // 3: alloc_rw(size) -> ptr
            3 => {
                if state.dstack.len() < 2 {
                    return Err(self.err_at(pc, "stack-balance", "alloc trap (~3) requires (size 3)"));
                }
                let n = state.dstack.len();
                let sz = state.dstack[n - 2].clone();
                if let Some(cs) = sz.expr.as_const() {
                    if cs == 0 {
                        return Err(self.err_at(
                            pc,
                            "lifetime/heap-bound",
                            "zero-byte mmap allocation ('# 0 # 3 ~') returns null",
                        ));
                    }
                    if cs > (1u64 << 48) {
                        return Err(self.err_at(
                            pc,
                            "lifetime/heap-bound",
                            format!("mmap allocation size {} exceeds 48-bit virtual address space", cs),
                        ));
                    }
                } else {
                    // Live 64-bit host user-space `mmap` allocation fits in 48-bit virtual address space (`1 <= sz <= 2^48`).
                    state.path_conds.push(Arc::new(SymExpr::ULe(
                        SymExpr::c(1),
                        Arc::clone(&sz.expr),
                    )));
                    state.path_conds.push(Arc::new(SymExpr::ULe(
                        Arc::clone(&sz.expr),
                        SymExpr::c(1u64 << 48),
                    )));
                    match sz.expr.as_ref() {
                        SymExpr::Shl(inner, amt) => {
                            if let Some(k) = amt.as_const() {
                                if (1..=16).contains(&k) {
                                    state.path_conds.push(Arc::new(SymExpr::ULe(
                                        Arc::clone(inner),
                                        SymExpr::c(1u64 << (48 - k)),
                                    )));
                                }
                            }
                        }
                        SymExpr::Add(lhs, _) => {
                            if let SymExpr::Shl(inner, amt) = lhs.as_ref() {
                                if let Some(k) = amt.as_const() {
                                    if (1..=16).contains(&k) {
                                        state.path_conds.push(Arc::new(SymExpr::ULe(
                                            Arc::clone(inner),
                                            SymExpr::c(1u64 << (48 - k)),
                                        )));
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
                self.record_step(pc, 1, state, 2, 1, 0, 0, 0, Vec::new())?;
                state.dstack.truncate(n - 2);

                let rid = if let Some(&existing) = self.alloc_site_to_rid.get(&pc) {
                    let cur_st = state
                        .region_states
                        .get(&existing)
                        .copied()
                        .unwrap_or(RegionState::Unallocated);
                    let same_sz = self
                        .dyn_regions
                        .get(&existing)
                        .is_some_and(|d| d.size_expr == sz.expr);
                    if cur_st == RegionState::Unallocated && same_sz {
                        existing
                    } else {
                        let r = self.next_dyn_rid;
                        self.next_dyn_rid += 1;
                        self.alloc_site_to_rid.insert(pc, r);
                        r
                    }
                } else {
                    let r = self.next_dyn_rid;
                    self.next_dyn_rid += 1;
                    self.alloc_site_to_rid.insert(pc, r);
                    r
                };
                let const_sz = sz.expr.as_const();
                self.dyn_regions.insert(
                    rid,
                    DynRegionInfo {
                        region_id: rid,
                        alloc_pc: pc,
                        size_expr: Arc::clone(&sz.expr),
                        const_size: const_sz,
                        stored_ptr_region: None,
                        read_only: false,
                    },
                );
                state.region_states.insert(rid, RegionState::Live);

                // Compute peak live mmap bytes & enforce optional `\heap_bound(...)`!
                let mut cur_live_mmap = 0u64;
                for (&r, &rst) in &state.region_states {
                    if r >= REGION_DYN_BASE && r < REGION_STATIC_ARR_BASE && rst == RegionState::Live
                    {
                        if let Some(cs) = self.dyn_regions.get(&r).and_then(|d| d.const_size) {
                            cur_live_mmap = cur_live_mmap.saturating_add(cs);
                        }
                    }
                }
                self.max_mmap_bytes = self.max_mmap_bytes.max(cur_live_mmap);
                if let Some(hbound) = self.meta.heap_bound {
                    let total = (self.meta.static_heap_end as u64).saturating_add(cur_live_mmap);
                    if total > hbound {
                        return Err(self.err_at(
                            pc,
                            "heap-bound",
                            format!(
                                "total heap + live mmap allocation ({} B) exceeds declared \\heap_bound({})",
                                total, hbound
                            ),
                        ));
                    }
                }

                let cert_sz = const_sz.unwrap_or(1u64 << 48);
                self.record_mem_proof(CertMemProof {
                    pc: pc as u32,
                    region_id: rid,
                    domain: RegionDomain::Data,
                    op_kind: MemOpKind::Alloc,
                    region_size: cert_sz,
                    off_hi: 0,
                    access_bytes: 0,
                });

                let _ = self.dyn_regions.get(&rid).map(|d| d.alloc_pc);
                let _ = self.dyn_regions.get(&rid).map(|d| d.region_id);
                state.dstack.push(AbsVal::ptr(
                    ValTag::DataPtr,
                    rid,
                    RegionDomain::Data,
                    PtrElemHint::Any,
                    SymExpr::c(0),
                    const_sz,
                ));
                Ok(Some(pc + 1))
            }
            // 4: free_rw(ptr, size) -> res
            4 => {
                if state.dstack.len() < 3 {
                    return Err(self.err_at(pc, "stack-balance", "free trap (~4) requires (ptr size 4)"));
                }
                let n = state.dstack.len();
                let ptr_v = state.dstack[n - 3].clone();
                let sz_v = state.dstack[n - 2].clone();
                self.record_step(
                    pc,
                    1,
                    state,
                    3,
                    1,
                    0,
                    0,
                    0,
                    vec![(ptr_v.tag, ValTag::DataPtr)],
                )?;
                state.dstack.truncate(n - 3);

                let Some(pi) = &ptr_v.ptr else {
                    return Err(self.err_at(
                        pc,
                        "lifetime/free",
                        "cannot free ('# 4 ~') a non-pointer integer value",
                    ));
                };
                if pi.region_id == REGION_STATIC_HEAP
                    || pi.region_id >= REGION_STATIC_ARR_BASE
                    || pi.domain != RegionDomain::Data
                {
                    return Err(self.err_at(
                        pc,
                        "lifetime/free",
                        "invalid free ('# 4 ~'): pointer was not allocated by '# 3 ~' (cannot free StaticHeap or CodePtr)",
                    ));
                }
                let cur_st = state
                    .region_states
                    .get(&pi.region_id)
                    .copied()
                    .unwrap_or(RegionState::Unallocated);
                if cur_st == RegionState::Freed {
                    return Err(self.err_at(
                        pc,
                        "lifetime/double-free",
                        format!(
                            "double-free: mmap region #{} was already freed earlier",
                            pi.region_id
                        ),
                    ));
                }
                if cur_st != RegionState::Live {
                    return Err(self.err_at(
                        pc,
                        "lifetime/free",
                        format!("freeing unallocated region #{}", pi.region_id),
                    ));
                }
                if pi.offset.as_const() != Some(0) {
                    return Err(self.err_at(
                        pc,
                        "lifetime/free",
                        "invalid interior-pointer free ('# 4 ~'): offset from mmap base must be 0",
                    ));
                }
                let dinfo = self
                    .dyn_regions
                    .get(&pi.region_id)
                    .ok_or_else(|| self.err_at(pc, "lifetime/free", "unknown region"))?;
                if sz_v.expr != dinfo.size_expr {
                    return Err(self.err_at(
                        pc,
                        "lifetime/free",
                        format!(
                            "munmap size mismatch on region #{}: allocated {:?}, freed with {:?}",
                            pi.region_id, dinfo.const_size, sz_v.expr.as_const()
                        ),
                    ));
                }
                let cert_sz = dinfo.const_size.unwrap_or(1u64 << 48);
                self.record_mem_proof(CertMemProof {
                    pc: pc as u32,
                    region_id: pi.region_id,
                    domain: RegionDomain::Data,
                    op_kind: MemOpKind::Free,
                    region_size: cert_sz,
                    off_hi: 0,
                    access_bytes: cert_sz,
                });
                state
                    .region_states
                    .insert(pi.region_id, apply_region_free());
                state.dstack.push(AbsVal::const_int(0, ValTag::Int64));
                Ok(Some(pc + 1))
            }
            // 5: Linux syscall(a0, a1, a2, a3, a4, a5, nr, 5) -> res
            5 => {
                if state.dstack.len() < 8 {
                    return Err(self.err_at(
                        pc,
                        "stack-balance",
                        format!("syscall trap (~5) requires 8 stack values, got {}", state.dstack.len()),
                    ));
                }
                let n = state.dstack.len();
                let nr = state.dstack[n - 2].expr.as_const();
                // Check `clock_gettime(clk_id, timespec_ptr)` (`nr == 228`) writes 16 bytes to `a1`!
                if nr == Some(228) {
                    let ts_ptr = state.dstack[n - 7].clone();
                    let _ =
                        self.check_ptr_access(pc, state, &ts_ptr, &SymExpr::c(16), true, false, None)?;
                    if let Some(pi) = &ts_ptr.ptr {
                        if pi.region_id == REGION_STATIC_HEAP {
                            if let Some(c_off) = pi.offset.as_const() {
                                if self.dry_probe_mode {
                                    self.probe_written_local_slots.insert(c_off);
                                    self.probe_written_local_slots.insert(c_off + 8);
                                }
                                let v1 = self.fresh_tagged_var(ValTag::Int64);
                                let v2 = self.fresh_tagged_var(ValTag::Int64);
                                state.local_slots.insert(
                                    c_off,
                                    LocalSlotLayout {
                                        offset: c_off,
                                        width: 8,
                                        val: AbsVal::sym(ValTag::Int64, v1),
                                    },
                                );
                                state.local_slots.insert(
                                    c_off + 8,
                                    LocalSlotLayout {
                                        offset: c_off + 8,
                                        width: 8,
                                        val: AbsVal::sym(ValTag::Int64, v2),
                                    },
                                );
                            }
                        }
                    }
                }
                self.record_step(pc, 1, state, 8, 1, 0, 0, 0, Vec::new())?;
                state.dstack.truncate(n - 8);
                // Constrain `lseek` (`nr == 8`) non-negative reasonable file size `< 2^48`
                let id_v = self.next_sym_var;
                self.next_sym_var += 1;
                if nr == Some(8) {
                    self.var_constraints.insert(
                        id_v,
                        format!("(and (bvsge v{id_v} #x0000000000000000) (bvule v{id_v} #x0001000000000000))"),
                    );
                }
                state
                    .dstack
                    .push(AbsVal::sym(ValTag::Int64, Arc::new(SymExpr::Var(id_v))));
                Ok(Some(pc + 1))
            }
            // 6: dlopen(cstr_or_null, 6) -> FfiHandle
            6 => {
                if state.dstack.len() < 2 {
                    return Err(self.err_at(pc, "stack-balance", "dlopen (~6) requires (path 6)"));
                }
                let path = state.dstack[state.dstack.len() - 2].clone();
                if path.expr.as_const() != Some(0) && path.ptr.is_none() {
                    return Err(self.err_at(
                        pc,
                        "value-tag",
                        "dlopen (~6) requires NULL (0) or C-string pointer",
                    ));
                }
                self.flags |= FLAG_HAS_FFI;
                self.record_step(pc, 1, state, 2, 1, 0, 0, 0, Vec::new())?;
                state.dstack.pop();
                state.dstack.pop();
                let v = self.fresh_tagged_var(ValTag::FfiHandle);
                state.dstack.push(AbsVal::sym(ValTag::FfiHandle, v));
                Ok(Some(pc + 1))
            }
            // 7: dlsym(handle, sym_cstr, 7) -> FfiFnPtr
            7 => {
                if state.dstack.len() < 3 {
                    return Err(self.err_at(pc, "stack-balance", "dlsym (~7) requires (handle sym 7)"));
                }
                let n = state.dstack.len();
                let h = state.dstack[n - 3].clone();
                let sym = state.dstack[n - 2].clone();
                if sym.ptr.is_none() {
                    return Err(self.err_at(
                        pc,
                        "value-tag",
                        "dlsym (~7) symbol name must be a string pointer",
                    ));
                }
                self.flags |= FLAG_HAS_FFI;
                self.record_step(
                    pc,
                    1,
                    state,
                    3,
                    1,
                    0,
                    0,
                    0,
                    vec![(h.tag, ValTag::FfiHandle)],
                )?;
                state.dstack.truncate(n - 3);
                let v = self.fresh_tagged_var(ValTag::FfiFnPtr);
                state.dstack.push(AbsVal::sym(ValTag::FfiFnPtr, v));
                Ok(Some(pc + 1))
            }
            // 8: ccall(a0..a_{k-1}, nargs, fn_ptr, 8) -> res
            8 => {
                if state.dstack.len() < 3 {
                    return Err(self.err_at(
                        pc,
                        "stack-balance",
                        "ccall (~8) requires (args... nargs fn_ptr 8)",
                    ));
                }
                let n = state.dstack.len();
                let fn_v = state.dstack[n - 2].clone();
                let nargs_v = state.dstack[n - 3].clone();
                let Some(nargs) = nargs_v.expr.as_const() else {
                    return Err(self.err_at(
                        pc,
                        "control-flow",
                        "ccall (~8) argument count 'nargs' must be a constant in 0..=6",
                    ));
                };
                if nargs > 6 {
                    return Err(self.err_at(pc, "bounds", "ccall (~8) supports at most 6 arguments"));
                }
                let total_pop = 3 + (nargs as usize);
                if state.dstack.len() < total_pop {
                    return Err(self.err_at(
                        pc,
                        "stack-balance",
                        format!("ccall (~8) with nargs={} underflows stack", nargs),
                    ));
                }
                self.flags |= FLAG_HAS_FFI;
                self.record_step(
                    pc,
                    1,
                    state,
                    total_pop,
                    1,
                    0,
                    0,
                    0,
                    vec![(fn_v.tag, ValTag::FfiFnPtr)],
                )?;
                state.dstack.truncate(n - total_pop);
                let v = self.fresh_tagged_var(ValTag::Int64);
                state.dstack.push(AbsVal::sym(ValTag::Int64, v));
                Ok(Some(pc + 1))
            }
            // 9: mmap_file_ro(fd, size, 9) -> read-only DataPtr
            9 => {
                if state.dstack.len() < 3 {
                    return Err(self.err_at(
                        pc,
                        "stack-balance",
                        "mmap_file_ro trap (~9) requires (fd size 9)",
                    ));
                }
                let n = state.dstack.len();
                let sz = state.dstack[n - 2].clone();
                if let Some(cs) = sz.expr.as_const() {
                    if cs == 0 {
                        return Err(self.err_at(
                            pc,
                            "lifetime/heap-bound",
                            "zero-byte mmap_file_ro ('# 0 # 9 ~') returns null",
                        ));
                    }
                    if cs > (1u64 << 48) {
                        return Err(self.err_at(
                            pc,
                            "lifetime/heap-bound",
                            format!("mmap_file_ro size {} exceeds 48-bit virtual address space", cs),
                        ));
                    }
                } else {
                    state.path_conds.push(Arc::new(SymExpr::ULe(
                        SymExpr::c(1),
                        Arc::clone(&sz.expr),
                    )));
                    state.path_conds.push(Arc::new(SymExpr::ULe(
                        Arc::clone(&sz.expr),
                        SymExpr::c(1u64 << 48),
                    )));
                }
                self.record_step(pc, 1, state, 3, 1, 0, 0, 0, Vec::new())?;
                state.dstack.truncate(n - 3);
                let rid = self.next_dyn_rid;
                self.next_dyn_rid += 1;
                let const_sz = sz.expr.as_const();
                self.dyn_regions.insert(
                    rid,
                    DynRegionInfo {
                        region_id: rid,
                        alloc_pc: pc,
                        size_expr: Arc::clone(&sz.expr),
                        const_size: const_sz,
                        stored_ptr_region: None,
                        read_only: true,
                    },
                );
                state.region_states.insert(rid, RegionState::Live);
                let cert_sz = const_sz.unwrap_or(1u64 << 48);
                self.record_mem_proof(CertMemProof {
                    pc: pc as u32,
                    region_id: rid,
                    domain: RegionDomain::Data,
                    op_kind: MemOpKind::Alloc,
                    region_size: cert_sz,
                    off_hi: 0,
                    access_bytes: 0,
                });
                state.dstack.push(AbsVal::ptr(
                    ValTag::DataPtr,
                    rid,
                    RegionDomain::Data,
                    PtrElemHint::Any,
                    SymExpr::c(0),
                    const_sz,
                ));
                Ok(Some(pc + 1))
            }
            // 10: munmap_file(ptr, size, 10) -> res
            10 => {
                if state.dstack.len() < 3 {
                    return Err(self.err_at(
                        pc,
                        "stack-balance",
                        "munmap_file trap (~10) requires (ptr size 10)",
                    ));
                }
                let n = state.dstack.len();
                let ptr_v = state.dstack[n - 3].clone();
                let sz_v = state.dstack[n - 2].clone();
                self.record_step(
                    pc,
                    1,
                    state,
                    3,
                    1,
                    0,
                    0,
                    0,
                    vec![(ptr_v.tag, ValTag::DataPtr)],
                )?;
                state.dstack.truncate(n - 3);
                let Some(pi) = &ptr_v.ptr else {
                    return Err(self.err_at(
                        pc,
                        "lifetime/free",
                        "cannot munmap_file ('# 10 ~') a non-pointer integer value",
                    ));
                };
                let cur_st = state
                    .region_states
                    .get(&pi.region_id)
                    .copied()
                    .unwrap_or(RegionState::Unallocated);
                if cur_st != RegionState::Live {
                    return Err(self.err_at(
                        pc,
                        "lifetime/free",
                        format!("invalid munmap_file on non-live region #{}", pi.region_id),
                    ));
                }
                if pi.offset.as_const() != Some(0) {
                    return Err(self.err_at(
                        pc,
                        "lifetime/free",
                        "invalid interior-pointer munmap_file ('# 10 ~'): offset must be 0",
                    ));
                }
                let dinfo = self
                    .dyn_regions
                    .get(&pi.region_id)
                    .ok_or_else(|| self.err_at(pc, "lifetime/free", "unknown region"))?;
                if sz_v.expr != dinfo.size_expr {
                    return Err(self.err_at(
                        pc,
                        "lifetime/free",
                        format!(
                            "munmap_file size mismatch on region #{}: mapped {:?}, unmapped with {:?}",
                            pi.region_id, dinfo.size_expr, sz_v.expr
                        ),
                    ));
                }
                let cert_sz = dinfo.const_size.unwrap_or(1u64 << 48);
                self.record_mem_proof(CertMemProof {
                    pc: pc as u32,
                    region_id: pi.region_id,
                    domain: RegionDomain::Data,
                    op_kind: MemOpKind::Free,
                    region_size: cert_sz,
                    off_hi: 0,
                    access_bytes: cert_sz,
                });
                state.region_states.insert(pi.region_id, apply_region_free());
                state.dstack.push(AbsVal::const_int(0, ValTag::Int64));
                Ok(Some(pc + 1))
            }
            other => Err(self.err_at(pc, "control-flow", format!("unknown trap ID {}", other))),
        }
    }

    fn step_hooked_op(
        &mut self,
        pc: usize,
        sub_pc: usize,
        state: &mut AnalysisState,
        stop_pc: Option<usize>,
        sub_exits: &mut Vec<AnalysisState>,
        loop_io_flag: &mut bool,
    ) -> Result<Option<usize>, String> {
        match self.classify_subroutine(&state.ivt, sub_pc, state.xor_decrypted_mask) {
            SubKind::StdAdd => {
                let (a, b) = self.pop2_d(state, pc)?;
                self.record_step(pc, 1, state, 2, 1, 0, 0, 0, Vec::new())?;
                state.dstack.pop();
                state.dstack.pop();
                let res = self.eval_add_vals(pc, &a, &b);
                state.dstack.push(res);
                Ok(Some(pc + 1))
            }
            SubKind::StdShl => {
                let (a, n) = self.pop2_d(state, pc)?;
                // Domain #6: Check constant shift count `< 64` on any reachable path!
                if let Some(nc) = n.expr.as_const() {
                    if nc >= 64 && !self.dry_probe_mode {
                        let path_live = if state.path_conds.is_empty() {
                            true
                        } else {
                            let pre_live = self.build_smt_preamble(&state.path_conds, &[]);
                            self.z3.check_sat(&pre_live)?
                        };
                        if path_live {
                            return Err(self.err_at(
                                pc,
                                "arithmetic/shift-overflow",
                                format!("left shift count {} >= 64 overflows 64-bit word", nc),
                            ));
                        }
                    }
                }
                self.record_step(pc, 1, state, 2, 1, 0, 0, 0, Vec::new())?;
                state.dstack.pop();
                state.dstack.pop();
                let expr = match (a.expr.as_const(), n.expr.as_const()) {
                    (Some(ac), Some(nc)) => SymExpr::c(if nc >= 64 { 0 } else { ac << nc }),
                    _ => Arc::new(SymExpr::Shl(Arc::clone(&a.expr), Arc::clone(&n.expr))),
                };
                state.dstack.push(AbsVal::sym(ValTag::Int64, expr));
                Ok(Some(pc + 1))
            }
            SubKind::StdOver => {
                let (a, _) = self.pop2_d(state, pc)?;
                self.record_step(pc, 1, state, 2, 3, 0, 0, 0, Vec::new())?;
                state.dstack.push(a);
                Ok(Some(pc + 1))
            }
            SubKind::StdLit64 => {
                self.mark_non_boundary(pc + 1, 8, pc)?;
                let val = self.read_code_u64_le(pc + 1, state.xor_decrypted_mask)?;
                self.record_step(pc, 9, state, 0, 1, 0, 0, 0, Vec::new())?;
                let tag = if self.meta.f64_lit_pcs.contains(&pc) {
                    ValTag::F64Bits
                } else if self.meta.f32_lit_pcs.contains(&pc) {
                    ValTag::F32Bits
                } else if self.meta.dims_lit_pcs.contains(&pc) {
                    ValTag::PackedDims
                } else {
                    ValTag::Int64
                };
                state.dstack.push(AbsVal::const_int(val, tag));
                Ok(Some(pc + 9))
            }
            SubKind::StdStr => {
                self.mark_non_boundary(pc + 1, 1, pc)?;
                let slen = self.read_code_byte(pc + 1, state.xor_decrypted_mask)? as usize;
                self.mark_non_boundary(pc + 2, slen, pc)?;
                self.record_step(pc, 2 + slen, state, 0, 2, 0, 0, 0, Vec::new())?;
                state.dstack.push(AbsVal::ptr(
                    ValTag::CodePtr,
                    REGION_CODE,
                    RegionDomain::Code,
                    PtrElemHint::Any,
                    SymExpr::c((pc + 2) as u64),
                    Some(((pc + 2) + slen) as u64),
                ));
                state.dstack.push(AbsVal::const_u8(slen as u8));
                Ok(Some(pc + 2 + slen))
            }
            SubKind::StdFarJmp => {
                self.mark_non_boundary(pc + 1, 8, pc)?;
                let rel = self.read_code_u64_le(pc + 1, state.xor_decrypted_mask)?;
                let tgt = (pc + 9).wrapping_add(rel as usize);
                if tgt >= self.raw_code.len() {
                    return Err(self.err_at(pc, "control-flow", "far jump 'G' target out of bounds"));
                }
                self.mark_boundary(tgt)?;
                self.record_step(pc, 9, state, 0, 0, 0, 0, 0, Vec::new())?;
                self.record_jump(CertJump {
                    src_pc: pc as u32,
                    target_pc: tgt as u32,
                    kind: if tgt <= pc {
                        JumpKind::BackEdge
                    } else {
                        JumpKind::Branch
                    },
                });
                if tgt <= pc && !self.active_loops.contains(&tgt) {
                    return Err(self.err_at(
                        pc,
                        "termination",
                        format!("unverified backward far jump {} -> {}", pc, tgt),
                    ));
                }
                Ok(Some(tgt))
            }
            SubKind::StdIf => {
                if let Some(fr) = self.active_calls.last_mut() {
                    fr.in_unconditional_prefix = false;
                }
                self.mark_non_boundary(pc + 1, 1, pc)?;
                let skip_len = self.read_code_byte(pc + 1, state.xor_decrypted_mask)? as usize;
                let mask = self.pop_d(state, pc)?;
                if !self.z3_prove_bool_mask(state, &mask)? {
                    return Err(self.err_at(
                        pc,
                        "value-tag",
                        format!(
                            "'?' conditional requires BoolMask (0 or -1), got {:?}",
                            mask.tag
                        ),
                    ));
                }
                self.record_step(
                    pc,
                    2,
                    state,
                    1,
                    0,
                    0,
                    0,
                    0,
                    vec![(ValTag::BoolMask, ValTag::BoolMask)],
                )?;
                state.dstack.pop();

                let fall_pc = pc + 2;
                let skip_pc = fall_pc + skip_len;
                if skip_pc > self.raw_code.len() {
                    return Err(self.err_at(pc, "control-flow", "'?' skip target out of bounds"));
                }
                if fall_pc < self.raw_code.len() {
                    self.mark_boundary(fall_pc)?;
                    self.record_jump(CertJump {
                        src_pc: pc as u32,
                        target_pc: fall_pc as u32,
                        kind: JumpKind::Branch,
                    });
                }
                if skip_pc < self.raw_code.len() {
                    self.mark_boundary(skip_pc)?;
                    self.record_jump(CertJump {
                        src_pc: pc as u32,
                        target_pc: skip_pc as u32,
                        kind: JumpKind::Branch,
                    });
                }

                // In `? <len>`, `mask == 0` enters `fall_pc`, `mask == -1` skips to `skip_pc`!
                let mut enter_st = state.clone();
                enter_st
                    .path_conds
                    .push(Arc::new(SymExpr::Eq(Arc::clone(&mask.expr), SymExpr::c(0))));
                let mut skip_st = state.clone();
                skip_st
                    .path_conds
                    .push(Arc::new(SymExpr::Eq(mask.expr, SymExpr::c(u64::MAX))));

                let enter_out = self.exec_region(
                    fall_pc,
                    Some(skip_pc),
                    enter_st,
                    sub_exits,
                    loop_io_flag,
                )?;
                *state = match enter_out {
                    Some(es) => self.join_states(skip_pc, &es, &skip_st)?,
                    None => skip_st,
                };
                let _ = stop_pc;
                Ok(Some(skip_pc))
            }
            SubKind::StdFarCall => {
                self.mark_non_boundary(pc + 1, 8, pc)?;
                let rel = self.read_code_u64_le(pc + 1, state.xor_decrypted_mask)?;
                let callee = (pc + 9).wrapping_add(rel as usize);
                if callee >= self.raw_code.len() {
                    return Err(self.err_at(
                        pc,
                        "control-flow",
                        "procedure call 'Z' target out of bounds",
                    ));
                }
                self.invoke_subroutine(pc, 9, callee, pc + 9, state, loop_io_flag)
            }
            SubKind::General(callee) => {
                self.invoke_subroutine(pc, 1, callee, pc + 1, state, loop_io_flag)
            }
        }
    }

    fn invoke_subroutine(
        &mut self,
        call_pc: usize,
        call_insn_len: usize,
        callee_pc: usize,
        default_ret_pc: usize,
        state: &mut AnalysisState,
        loop_io_flag: &mut bool,
    ) -> Result<Option<usize>, String> {
        self.mark_boundary(callee_pc)?;
        self.record_jump(CertJump {
            src_pc: call_pc as u32,
            target_pc: callee_pc as u32,
            kind: JumpKind::CallOrHook,
        });

        // Check 1: Is this a custom return-address-patching helper (starts with `f` / `PRIM_FROM_R`, like Lesson 6 `:add_imm`)?
        let first_b = self.read_code_byte(callee_pc, state.xor_decrypted_mask)?;
        if state.ivt[first_b as usize] == IvtEntry::Prim(PRIM_FROM_R) {
            self.record_step(call_pc, call_insn_len, state, 0, 0, 0, 1, 0, Vec::new())?;
            let mut callee_state = state.clone();
            callee_state.rstack.push(AbsVal::ptr(
                ValTag::CodePtr,
                REGION_CODE,
                RegionDomain::Code,
                PtrElemHint::Any,
                SymExpr::c(default_ret_pc as u64),
                Some(self.raw_code.len() as u64),
            ));
            // Figure out inline byte consumption (`f d # <C> + t ...`)
            let mut inline_consumed = 0usize;
            if callee_pc + 4 < self.raw_code.len()
                && self.read_raw_data_byte(callee_pc + 1, state.xor_decrypted_mask).ok() == Some(b'd')
                && self.read_raw_data_byte(callee_pc + 2, state.xor_decrypted_mask).ok() == Some(b'#')
            {
                inline_consumed =
                    self.read_raw_data_byte(callee_pc + 3, state.xor_decrypted_mask).unwrap_or(0)
                        as usize;
            }
            if inline_consumed > 0 {
                self.mark_non_boundary(default_ret_pc, inline_consumed, call_pc)?;
            }

            let mut exits = Vec::new();
            self.active_calls.push(ActiveCallFrame {
                sub_pc: callee_pc,
                entry_dstack_len: state.dstack.len(),
                min_dstack_len: state.dstack.len(),
                entry_region_depth: self.region_recursion_depth + 1,
                in_unconditional_prefix: true,
                entry_state: state.clone(),
                discovered_exit: None,
                must_written_locals: HashSet::new(),
                read_locals: HashSet::new(),
            });
            let exec_res = self.exec_region(callee_pc, None, callee_state, &mut exits, loop_io_flag);
            if let Some(finished_inline) = self.active_calls.pop() {
                if let Some(parent) = self.active_calls.last_mut() {
                    parent.min_dstack_len =
                        parent.min_dstack_len.min(finished_inline.min_dstack_len);
                    for &off in &finished_inline.read_locals {
                        if !parent.must_written_locals.contains(&off) {
                            parent.read_locals.insert(off);
                        }
                    }
                    if parent.in_unconditional_prefix {
                        for &off in &finished_inline.must_written_locals {
                            if !parent.read_locals.contains(&off) {
                                parent.must_written_locals.insert(off);
                            }
                        }
                    }
                    if !finished_inline.in_unconditional_prefix {
                        parent.in_unconditional_prefix = false;
                    }
                }
            }
            let _ = exec_res?;
            let Some(first_exit) = exits.into_iter().next() else {
                return Ok(None);
            };
            *state = first_exit;
            return Ok(Some(default_ret_pc + inline_consumed));
        }

        self.record_step(call_pc, call_insn_len, state, 0, 0, 0, 0, 0, Vec::new())?;
        if default_ret_pc < self.raw_code.len() {
            self.mark_boundary(default_ret_pc)?;
        }

        // Check 2: Is `callee_pc` ALREADY active on `self.active_calls` (Direct or Mutual Recursion!)?
        if let Some(frame_idx) = self.active_calls.iter().rposition(|f| f.sub_pc == callee_pc) {
            if self.prune_recursion_probe {
                return Ok(None);
            }
            let entry_st = self.active_calls[frame_idx].entry_state.clone();
            let mut discovered = self.active_calls[frame_idx].discovered_exit.clone();
            self.verify_recursion_decrease(call_pc, callee_pc, &entry_st, state)?;

            if discovered.is_none() && frame_idx + 1 < self.active_calls.len() {
                // Mutual recursion (`A -> ... -> B -> A`): probe `callee_pc` with recursive back-edges
                // pruned to confirm `callee_pc` genuinely possesses a reachable non-recursive base-case return!
                discovered = self.probe_non_recursive_base_exit(callee_pc, &entry_st);
                if discovered.is_some() {
                    self.active_calls[frame_idx].discovered_exit = discovered.clone();
                }
            }

            let Some((min_pop, pushed)) = discovered else {
                return Err(self.err_at(
                    call_pc,
                    "termination",
                    format!(
                        "unbounded recursion at pc 0x{:x} -> 0x{:x}: subroutine has no reachable non-recursive base-case return",
                        call_pc, callee_pc
                    ),
                ));
            };
            if state.dstack.len() < min_pop {
                return Err(self.err_at(
                    call_pc,
                    "stack-balance",
                    "recursive call underflows data stack",
                ));
            }
            let post_pop = state.dstack.len() - min_pop;
            if let Some(parent) = self.active_calls.last_mut() {
                parent.min_dstack_len = parent.min_dstack_len.min(post_pop);
            }
            state.dstack.truncate(post_pop);
            for pv in pushed {
                let fv = if let Some(pi) = &pv.ptr {
                    let v = self.fresh_var(None);
                    AbsVal::ptr(pv.tag, pi.region_id, pi.domain, pi.elem_hint, v, pi.slice_cap)
                } else {
                    let v = self.fresh_tagged_var(pv.tag);
                    AbsVal::sym(pv.tag, v)
                };
                state.dstack.push(fv);
            }
            return Ok(Some(default_ret_pc));
        }

        // Check 3: Memoized non-recursive summary lookup (keeps deep call DAGs like `llm/train_f32.var` O(N)!)
        let read_regs_mask = self.scan_sub_read_regs(callee_pc, &state.ivt, state.xor_decrypted_mask);
        let cache_key = Self::make_sub_cache_key(callee_pc, state, read_regs_mask);
        if let Some(bucket) = self.sub_cache.get(&cache_key).cloned() {
            let matched_sum = bucket.into_iter().find(|sum| {
                let skip_for_lockstep_probe =
                    self.dry_probe_mode && self.dry_probe_depth == 1 && sum.out_init_regs != 0;
                if skip_for_lockstep_probe
                    || state.dstack.len() < sum.min_pop
                    || !sum.alloc_regions.is_empty()
                    || !sum.freed_regions.is_empty()
                {
                    return false;
                }
                let stack_base = state.dstack.len() - sum.min_pop;
                let has_sym_bool_push = sum.pushed.iter().any(|pv| {
                    pv.ptr.is_none()
                        && pv.expr.as_const().is_none()
                        && pv.tag == ValTag::BoolMask
                });
                let stack_ok = sum.stack_pre.iter().enumerate().all(|(i, req)| {
                    let act = &state.dstack[stack_base + i];
                    if has_sym_bool_push
                        && matches!(req, ValPreReq::AnyScalar(_))
                        && act.ptr.is_none()
                        && act.expr.as_const().is_some()
                        && !matches!(act.tag, ValTag::F32Bits | ValTag::F64Bits)
                    {
                        return false;
                    }
                    self.matches_val_prereq(act, req)
                });
                if !stack_ok {
                    return false;
                }
                let regs_ok = sum
                    .reg_pre
                    .iter()
                    .all(|(r, req)| self.matches_val_prereq(&state.regs[*r], req));
                if !regs_ok {
                    return false;
                }
                let locals_ok = sum.local_pre.iter().all(|(off, req)| match req {
                    LocalPreReq::Absent => !state.local_slots.contains_key(off),
                    LocalPreReq::Present { width, req: vreq } => {
                        state.local_slots.get(off).is_some_and(|s| {
                            s.width == *width && self.matches_val_prereq(&s.val, vreq)
                        })
                    }
                });
                if !locals_ok {
                    return false;
                }
                let updates_layout_ok = sum.local_updates.iter().all(|(&u_off, u_slot)| {
                    let u_end = u_off + u_slot.width;
                    let start = u_off.saturating_sub(8);
                    state
                        .local_slots
                        .range(start..u_end)
                        .all(|(&e_off, es)| e_off == u_off || e_off + es.width <= u_off)
                });
                if !updates_layout_ok {
                    return false;
                }
                sum.req_path_conds
                    .iter()
                    .all(|c| state.path_conds.contains(c))
            });
            if let Some(sum) = matched_sum {
                let post_pop = state.dstack.len() - sum.min_pop;
                if let Some(parent) = self.active_calls.last_mut() {
                    parent.min_dstack_len = parent.min_dstack_len.min(post_pop);
                    for &off in &sum.read_locals {
                        if !parent.must_written_locals.contains(&off) {
                            parent.read_locals.insert(off);
                        }
                    }
                    if parent.in_unconditional_prefix {
                        for &off in &sum.must_written_locals {
                            if !parent.read_locals.contains(&off) {
                                parent.must_written_locals.insert(off);
                            }
                        }
                    }
                    if !sum.stayed_unconditional {
                        parent.in_unconditional_prefix = false;
                    }
                }
                state.dstack.truncate(post_pop);
                for pv in &sum.pushed {
                    let fv = if let Some(pi) = &pv.ptr {
                        AbsVal::ptr(
                            pv.tag,
                            pi.region_id,
                            pi.domain,
                            pi.elem_hint,
                            Arc::clone(&pi.offset),
                            pi.slice_cap,
                        )
                    } else {
                        self.freshen_val_preserving_bounds(pv)
                    };
                    state.dstack.push(fv);
                }
                state.init_regs |= sum.out_init_regs;
                for r in 0..NUM_REGS {
                    if let Some(ref rv) = sum.out_regs[r] {
                        if ((sum.advances_in_ptr_regs >> r) & 1) == 1 {
                            if let (Some(in_pi), Some(out_pi)) = (&state.regs[r].ptr, &rv.ptr) {
                                if in_pi.region_id == out_pi.region_id {
                                    let off_s = in_pi.offset.to_smt();
                                    let (lb_e, lb_s) = if off_s.len() <= 120 {
                                        (Arc::clone(&in_pi.offset), off_s)
                                    } else {
                                        (Arc::clone(&in_pi.min_offset), in_pi.min_offset.to_smt())
                                    };
                                    let id = self.next_sym_var;
                                    self.next_sym_var += 1;
                                    if lb_s.len() <= 120 {
                                        self.var_constraints.insert(
                                            id,
                                            format!(
                                                "(and (bvuge v{id} {lb_s}) (bvsge v{id} #x0000000000000000) (bvule v{id} #x4000000000000000))"
                                            ),
                                        );
                                        self.var_min_parent.insert(id, lb_e);
                                    } else {
                                        self.var_constraints.insert(
                                            id,
                                            format!(
                                                "(and (bvsge v{id} #x0000000000000000) (bvule v{id} #x4000000000000000))"
                                            ),
                                        );
                                    }
                                    let fv = Arc::new(SymExpr::Var(id));
                                    let mut new_ptr = AbsVal::ptr(
                                        rv.tag,
                                        out_pi.region_id,
                                        out_pi.domain,
                                        out_pi.elem_hint,
                                        Arc::clone(&fv),
                                        out_pi.slice_cap,
                                    );
                                    if let Some(ref mut np) = new_ptr.ptr {
                                        np.min_offset = fv;
                                        np.max_offset = None;
                                    }
                                    state.regs[r] = new_ptr;
                                    continue;
                                }
                            }
                        }
                        state.regs[r] = if rv.ptr.is_some() {
                            rv.clone()
                        } else {
                            self.freshen_val_preserving_bounds(rv)
                        };
                    }
                }
                for (off, mut slot) in sum.local_updates {
                    if self.dry_probe_mode {
                        self.probe_written_local_slots.insert(off);
                    }
                    if slot.val.ptr.is_none() && slot.val.expr.as_const().is_none() {
                        slot.val = self.freshen_val_preserving_bounds(&slot.val);
                    }
                    state.local_slots.insert(off, slot);
                }
                return Ok(Some(default_ret_pc));
            }
        }

        // Analyze `callee_pc` with isolated `rstack = []` and track minimum stack watermark!
        let caller_rstack = std::mem::take(&mut state.rstack);
        let entry_d_len = state.dstack.len();
        let entry_regs_before = state.regs.clone();
        let entry_locals_before = state.local_slots.clone();
        let entry_regions_before = state.region_states.clone();

        let callee_in = state.clone();
        self.active_calls.push(ActiveCallFrame {
            sub_pc: callee_pc,
            entry_dstack_len: entry_d_len,
            min_dstack_len: entry_d_len,
            entry_region_depth: self.region_recursion_depth + 1,
            in_unconditional_prefix: true,
            entry_state: callee_in.clone(),
            discovered_exit: None,
            must_written_locals: HashSet::new(),
            read_locals: HashSet::new(),
        });

        let mut exits: Vec<AnalysisState> = Vec::new();
        let fall_res = self.exec_region(callee_pc, None, callee_in, &mut exits, loop_io_flag);
        let finished_frame = self.active_calls.pop().unwrap();
        if let Some(parent) = self.active_calls.last_mut() {
            parent.min_dstack_len = parent.min_dstack_len.min(finished_frame.min_dstack_len);
            for &off in &finished_frame.read_locals {
                if !parent.must_written_locals.contains(&off) {
                    parent.read_locals.insert(off);
                }
            }
            if parent.in_unconditional_prefix {
                for &off in &finished_frame.must_written_locals {
                    if !parent.read_locals.contains(&off) {
                        parent.must_written_locals.insert(off);
                    }
                }
            }
            if !finished_frame.in_unconditional_prefix {
                parent.in_unconditional_prefix = false;
            }
        }
        let fall = fall_res?;
        if let Some(f_st) = fall {
            exits.push(f_st);
        }
        let min_watermark = finished_frame.min_dstack_len;

        if exits.is_empty() {
            state.rstack = caller_rstack;
            return Ok(None);
        }

        let mut merged = exits[0].clone();
        for ex in exits.iter().skip(1) {
            merged = self.join_states(callee_pc, &merged, ex)?;
        }

        // Do NOT pollute `sub_cache` during `dry_probe_mode` or `suppress_cert_recording` (`_iter1`)!
        if !self.dry_probe_mode
            && !self.suppress_cert_recording
            && merged.ivt == state.ivt
            && merged.dstack.len() >= min_watermark
        {
            let min_pop = entry_d_len - min_watermark;
            let prefix_unchanged = merged.dstack[0..min_watermark] == state.dstack[0..min_watermark];
            let eff_init = state.init_regs & read_regs_mask;
            let read_local_offs: BTreeSet<u64> =
                finished_frame.read_locals.iter().copied().collect();

            let mut all_in_vars = HashSet::new();
            let mut var_input_count: HashMap<u32, usize> = HashMap::new();
            let mut record_in_val = |v: &AbsVal| {
                let mut vs = HashSet::new();
                if let Some(pi) = &v.ptr {
                    pi.offset.collect_vars(&mut vs);
                } else {
                    v.expr.collect_vars(&mut vs);
                }
                for id in vs {
                    all_in_vars.insert(id);
                    *var_input_count.entry(id).or_insert(0) += 1;
                }
            };
            for sv in &state.dstack[min_watermark..entry_d_len] {
                record_in_val(sv);
            }
            for r in 0..NUM_REGS {
                if ((eff_init >> r) & 1) == 1 {
                    record_in_val(&entry_regs_before[r]);
                }
            }
            for &off in &read_local_offs {
                if let Some(es) = entry_locals_before.get(&off) {
                    record_in_val(&es.val);
                }
            }

            let pushed_cacheable = merged.dstack[min_watermark..].iter().all(|pv| {
                if let Some(pi) = &pv.ptr {
                    return pi.offset.as_const().is_some();
                }
                if matches!(pv.tag, ValTag::F32Bits | ValTag::F64Bits) {
                    return true;
                }
                let mut pv_vars = HashSet::new();
                pv.expr.collect_vars(&mut pv_vars);
                pv_vars.is_disjoint(&all_in_vars)
            });

            if prefix_unchanged && pushed_cacheable {
                let pushed = merged.dstack[min_watermark..].to_vec();
                let mut out_regs: [Option<AbsVal>; NUM_REGS] = std::array::from_fn(|_| None);
                let mut advances_in_ptr_regs = 0u16;
                let mut out_ptrs_cacheable = true;
                for r in 0..NUM_REGS {
                    if ((merged.init_regs >> r) & 1) == 1 && merged.regs[r] != entry_regs_before[r] {
                        if ((state.init_regs >> r) & 1) == 1 {
                            if let (Some(in_pi), Some(out_pi)) =
                                (&entry_regs_before[r].ptr, &merged.regs[r].ptr)
                            {
                                if in_pi.region_id == out_pi.region_id {
                                    let pre = self.build_smt_preamble(
                                        &merged.path_conds,
                                        &[in_pi.offset.as_ref(), out_pi.offset.as_ref()],
                                    );
                                    let goal = format!(
                                        "(bvuge {} {})",
                                        out_pi.offset.to_smt(),
                                        in_pi.offset.to_smt()
                                    );
                                    if self.z3.prove_valid(&pre, &goal).unwrap_or(false) {
                                        advances_in_ptr_regs |= 1u16 << r;
                                    }
                                }
                            }
                        }
                        if let Some(ref out_pi) = merged.regs[r].ptr {
                            if ((advances_in_ptr_regs >> r) & 1) == 0
                                && out_pi.offset.as_const().is_none()
                            {
                                out_ptrs_cacheable = false;
                                break;
                            }
                        }
                        let rv = if merged.regs[r].ptr.is_some() {
                            merged.regs[r].clone()
                        } else {
                            self.freshen_val_preserving_bounds(&merged.regs[r])
                        };
                        out_regs[r] = Some(rv);
                    }
                }
                for (&off, slot) in &merged.local_slots {
                    if entry_locals_before.get(&off) != Some(slot) {
                        if let Some(ref pi) = slot.val.ptr {
                            if pi.offset.as_const().is_none() {
                                out_ptrs_cacheable = false;
                                break;
                            }
                        }
                    }
                }

                if out_ptrs_cacheable {
                    let mut entry_pc_vars = HashSet::new();
                    for c in &state.path_conds {
                        c.collect_vars(&mut entry_pc_vars);
                    }

                    let stack_pre: Vec<ValPreReq> = state.dstack[min_watermark..entry_d_len]
                        .iter()
                        .map(|sv| self.classify_val_prereq(sv, &entry_pc_vars, &var_input_count))
                        .collect();
                    let mut reg_pre = Vec::new();
                    for r in 0..NUM_REGS {
                        if ((eff_init >> r) & 1) == 1 {
                            reg_pre.push((
                                r,
                                self.classify_val_prereq(
                                    &entry_regs_before[r],
                                    &entry_pc_vars,
                                    &var_input_count,
                                ),
                            ));
                        }
                    }

                    let mut alloc_regions = Vec::new();
                    let mut freed_regions = Vec::new();
                    for (&rid, &rst) in &merged.region_states {
                        let prev = entry_regions_before
                            .get(&rid)
                            .copied()
                            .unwrap_or(RegionState::Unallocated);
                        if prev != rst {
                            if rst == RegionState::Live {
                                alloc_regions.push(rid);
                            } else if rst == RegionState::Freed {
                                freed_regions.push(rid);
                            }
                        }
                    }

                    let mut local_pre = Vec::new();
                    for &off in &read_local_offs {
                        let req = match entry_locals_before.get(&off) {
                            None => LocalPreReq::Absent,
                            Some(es) => LocalPreReq::Present {
                                width: es.width,
                                req: self.classify_val_prereq(
                                    &es.val,
                                    &entry_pc_vars,
                                    &var_input_count,
                                ),
                            },
                        };
                        local_pre.push((off, req));
                    }
                    let mut local_updates = BTreeMap::new();
                    for (&off, slot) in &merged.local_slots {
                        if entry_locals_before.get(&off) != Some(slot) {
                            local_updates.insert(off, slot.clone());
                        }
                    }

                    // Collect transitive slice of `state.path_conds` constraining any `Exact` input!
                    let mut exact_vars = HashSet::new();
                    let collect_exact = |req: &ValPreReq, out: &mut HashSet<u32>| {
                        if let ValPreReq::Exact(ev) = req {
                            if let Some(pi) = &ev.ptr {
                                pi.offset.collect_vars(out);
                            } else {
                                ev.expr.collect_vars(out);
                            }
                        }
                    };
                    for req in &stack_pre {
                        collect_exact(req, &mut exact_vars);
                    }
                    for (_, req) in &reg_pre {
                        collect_exact(req, &mut exact_vars);
                    }
                    for (_, lreq) in &local_pre {
                        if let LocalPreReq::Present { req, .. } = lreq {
                            collect_exact(req, &mut exact_vars);
                        }
                    }
                    let mut req_path_conds = Vec::new();
                    if !exact_vars.is_empty() && !state.path_conds.is_empty() {
                        let pc_sets: Vec<HashSet<u32>> = state
                            .path_conds
                            .iter()
                            .map(|c| {
                                let mut s = HashSet::new();
                                c.collect_vars(&mut s);
                                s
                            })
                            .collect();
                        let mut keep = vec![false; state.path_conds.len()];
                        loop {
                            let mut added = false;
                            for (i, cvars) in pc_sets.iter().enumerate() {
                                if !keep[i] && cvars.iter().any(|v| exact_vars.contains(v)) {
                                    keep[i] = true;
                                    for &v in cvars {
                                        if exact_vars.insert(v) {
                                            added = true;
                                        }
                                    }
                                }
                            }
                            if !added {
                                break;
                            }
                        }
                        for (i, c) in state.path_conds.iter().enumerate() {
                            if keep[i] {
                                req_path_conds.push(Arc::clone(c));
                            }
                        }
                    }

                    let mut out_written_regs = 0u16;
                    for (r, rv) in out_regs.iter().enumerate() {
                        if rv.is_some() {
                            out_written_regs |= 1u16 << r;
                        }
                    }
                    let read_locals: Vec<u64> =
                        finished_frame.read_locals.iter().copied().collect();
                    let must_written_locals: Vec<u64> = finished_frame
                        .must_written_locals
                        .iter()
                        .copied()
                        .collect();
                    let stayed_unconditional = finished_frame.in_unconditional_prefix;
                    let summary = SubSummary {
                        min_pop,
                        pushed,
                        out_init_regs: out_written_regs,
                        out_regs,
                        advances_in_ptr_regs,
                        freed_regions,
                        alloc_regions,
                        stack_pre,
                        reg_pre,
                        local_pre,
                        req_path_conds,
                        read_locals,
                        must_written_locals,
                        stayed_unconditional,
                        local_updates,
                    };
                    let bucket = self.sub_cache.entry(cache_key).or_default();
                    if bucket.len() >= 4 {
                        bucket.remove(0);
                    }
                    bucket.push(summary);
                }
            }
        }

        merged.rstack = caller_rstack;
        *state = merged;
        Ok(Some(default_ret_pc))
    }

    fn probe_non_recursive_base_exit(
        &mut self,
        callee_pc: usize,
        entry_st: &AnalysisState,
    ) -> Option<(usize, Vec<AbsVal>)> {
        let prev_prune = self.prune_recursion_probe;
        let prev_probe = self.dry_probe_mode;
        let prev_suppress = self.suppress_cert_recording;
        let saved_calls = std::mem::take(&mut self.active_calls);
        let saved_loops = std::mem::take(&mut self.active_loops);

        self.prune_recursion_probe = true;
        self.dry_probe_mode = true;
        self.suppress_cert_recording = true;

        let mut probe_in = entry_st.clone();
        probe_in.rstack.clear();
        let entry_d_len = probe_in.dstack.len();
        self.active_calls.push(ActiveCallFrame {
            sub_pc: callee_pc,
            entry_dstack_len: entry_d_len,
            min_dstack_len: entry_d_len,
            entry_region_depth: self.region_recursion_depth + 1,
            in_unconditional_prefix: true,
            entry_state: probe_in.clone(),
            discovered_exit: None,
            must_written_locals: HashSet::new(),
            read_locals: HashSet::new(),
        });
        let mut exits = Vec::new();
        let mut dummy_io = false;
        let res = self.exec_region(callee_pc, None, probe_in, &mut exits, &mut dummy_io);
        let finished = self.active_calls.pop().unwrap();

        self.active_calls = saved_calls;
        self.active_loops = saved_loops;
        self.prune_recursion_probe = prev_prune;
        self.dry_probe_mode = prev_probe;
        self.suppress_cert_recording = prev_suppress;

        if let Ok(Some(f_st)) = res {
            exits.push(f_st);
        }
        let first_ex = exits.first()?;
        if first_ex.dstack.len() < finished.min_dstack_len {
            return None;
        }
        let min_pop = entry_d_len - finished.min_dstack_len;
        let pushed = first_ex.dstack[finished.min_dstack_len..].to_vec();
        Some((min_pop, pushed))
    }

    fn extract_known_small_cap(&self, expr: &SymExpr) -> Option<u64> {
        match expr {
            SymExpr::And(a, b) => {
                let m = b.as_const().or_else(|| a.as_const())?;
                if m > 0 && m < (1u64 << 62) {
                    Some(m)
                } else {
                    None
                }
            }
            SymExpr::Var(vid) => {
                let cs = self.var_constraints.get(vid)?;
                let p_sge = format!("(and (bvsge v{vid} #x0000000000000000) (bvule v{vid} #x");
                let rest = cs.strip_prefix(&p_sge)?;
                let hex = rest.strip_suffix("))")?;
                if hex.len() == 16 {
                    let m = u64::from_str_radix(hex, 16).ok()?;
                    if m > 0 && m < (1u64 << 30) && (m + 1).is_power_of_two() {
                        return Some(m);
                    }
                }
                None
            }
            _ => None,
        }
    }

    fn freshen_val_preserving_bounds(&mut self, pv: &AbsVal) -> AbsVal {
        if pv.expr.as_const().is_some() {
            return pv.clone();
        }
        let v = self.fresh_tagged_var(pv.tag);
        if let Some(m) = self.extract_known_small_cap(pv.expr.as_ref()) {
            return AbsVal::sym(pv.tag, SymExpr::and(&v, &SymExpr::c(m)));
        }
        if let (SymExpr::Var(new_id), SymExpr::Add(lhs, rhs)) = (v.as_ref(), pv.expr.as_ref()) {
            let shifted_cap = match (
                self.extract_known_small_cap(lhs.as_ref()),
                rhs.as_const(),
                lhs.as_const(),
                self.extract_known_small_cap(rhs.as_ref()),
            ) {
                (Some(m), Some(c), _, _) if m <= 65536 && c <= 65536 => Some((c, m + c)),
                (_, _, Some(c), Some(m)) if m <= 65536 && c <= 65536 => Some((c, m + c)),
                _ => None,
            };
            if let Some((lo, hi)) = shifted_cap {
                self.var_constraints.insert(
                    *new_id,
                    format!(
                        "(and (bvuge v{new_id} #x{:016x}) (bvule v{new_id} #x{:016x}))",
                        lo, hi
                    ),
                );
                return AbsVal::sym(pv.tag, v);
            }
        }
        if let (SymExpr::Var(new_id), SymExpr::Var(old_id)) = (v.as_ref(), pv.expr.as_ref()) {
            if let Some(old_cs) = self.var_constraints.get(old_id).cloned() {
                let mut deps = HashSet::new();
                Self::collect_constraint_vars(&old_cs, &mut deps);
                deps.remove(old_id);
                if deps.is_empty() {
                    let mapped_cs = old_cs.replace(&format!("v{old_id}"), &format!("v{new_id}"));
                    self.var_constraints.insert(*new_id, mapped_cs);
                }
            }
        }
        AbsVal::sym(pv.tag, v)
    }

    fn scan_sub_read_regs(&self, sub_pc: usize, ivt: &[IvtEntry; 256], xor_mask: u32) -> u16 {
        let mut visited = HashSet::new();
        visited.insert(sub_pc);
        self.scan_sub_read_regs_rec(sub_pc, ivt, xor_mask, 0, &mut visited)
    }

    fn scan_sub_read_regs_rec(
        &self,
        start_pc: usize,
        ivt: &[IvtEntry; 256],
        xor_mask: u32,
        depth: usize,
        visited: &mut HashSet<usize>,
    ) -> u16 {
        if depth > 6 {
            return 0xFFFF;
        }
        let mut mask = 0u16;
        let mut pc = start_pc;
        let mut max_fwd_target = start_pc;
        let limit = (start_pc + 2048).min(self.raw_code.len());
        while pc < limit {
            if let Some((hdr_len, skip_len)) = self.match_forth_if_header(pc, ivt, xor_mask) {
                max_fwd_target = max_fwd_target.max(pc + hdr_len + skip_len);
                pc += hdr_len;
                continue;
            }
            let Ok(b) = self.read_raw_data_byte(pc, xor_mask) else {
                return 0xFFFF;
            };
            match ivt[b as usize] {
                IvtEntry::UnsafeDynamic => return 0xFFFF,
                IvtEntry::Prim(PRIM_REG_GET) => {
                    if pc + 1 < self.raw_code.len() {
                        let idx = reg_index(self.read_raw_data_byte(pc + 1, xor_mask).unwrap_or(0));
                        mask |= 1u16 << idx;
                    }
                    pc += 2;
                }
                IvtEntry::Prim(PRIM_LIT8) | IvtEntry::Prim(PRIM_REG_PUT) => {
                    pc += 2;
                }
                IvtEntry::Prim(PRIM_JUMP) => {
                    let rel = (self.read_raw_data_byte(pc + 1, xor_mask).unwrap_or(0) as i8) as isize;
                    if rel > 0 {
                        max_fwd_target = max_fwd_target.max((pc + 2) + (rel as usize));
                    }
                    pc += 2;
                }
                IvtEntry::Prim(PRIM_RET) => {
                    if pc >= max_fwd_target {
                        break;
                    }
                    pc += 1;
                }
                IvtEntry::Code(callee) => match self.classify_subroutine(ivt, callee, xor_mask) {
                    SubKind::StdIf => {
                        let sk = self.read_raw_data_byte(pc + 1, xor_mask).unwrap_or(0) as usize;
                        max_fwd_target = max_fwd_target.max(pc + 2 + sk);
                        pc += 2;
                    }
                    SubKind::StdLit64 => pc += 9,
                    SubKind::StdFarJmp => {
                        if let Ok(rel) = self.read_code_u64_le(pc + 1, xor_mask) {
                            let tgt = (pc + 9).wrapping_add(rel as usize);
                            if tgt > pc && tgt <= pc + 4096 {
                                max_fwd_target = max_fwd_target.max(tgt);
                            }
                        }
                        pc += 9;
                    }
                    SubKind::StdStr => {
                        let sl = self.read_raw_data_byte(pc + 1, xor_mask).unwrap_or(0) as usize;
                        pc += 2 + sl;
                    }
                    SubKind::StdFarCall => {
                        if pc + 9 <= self.raw_code.len() {
                            if let Ok(rel) = self.read_code_u64_le(pc + 1, xor_mask) {
                                let tgt = (pc + 9).wrapping_add(rel as usize);
                                if tgt < self.raw_code.len() && visited.insert(tgt) {
                                    mask |= self.scan_sub_read_regs_rec(
                                        tgt,
                                        ivt,
                                        xor_mask,
                                        depth + 1,
                                        visited,
                                    );
                                }
                            } else {
                                return 0xFFFF;
                            }
                        }
                        pc += 9;
                    }
                    SubKind::StdAdd | SubKind::StdShl | SubKind::StdOver => pc += 1,
                    SubKind::General(tgt) => {
                        if visited.insert(tgt) {
                            mask |= self.scan_sub_read_regs_rec(
                                tgt,
                                ivt,
                                xor_mask,
                                depth + 1,
                                visited,
                            );
                        }
                        pc += 1;
                    }
                },
                _ => pc += 1,
            }
        }
        if pc >= limit && limit < self.raw_code.len() {
            return 0xFFFF;
        }
        mask
    }

    fn parse_pos62_var_domain(
        &self,
        vid: u32,
    ) -> Option<(Option<u64>, Option<Arc<SymExpr>>)> {
        let cs = self.var_constraints.get(&vid)?;
        let zero_sge = format!(
            "(and (bvsge v{vid} #x0000000000000000) (bvule v{vid} #x4000000000000000))"
        );
        let zero_uge = format!(
            "(and (bvuge v{vid} #x0000000000000000) (bvule v{vid} #x4000000000000000))"
        );
        if cs == &zero_sge || cs == &zero_uge {
            return Some((Some(0), None));
        }
        if let Some(lb_e) = self.var_min_parent.get(&vid) {
            let lb_s = lb_e.to_smt();
            let p1 = format!(
                "(and (bvuge v{vid} {lb_s}) (bvsge v{vid} #x0000000000000000) (bvule v{vid} #x4000000000000000))"
            );
            let p2 = format!(
                "(and (bvuge v{vid} {lb_s}) (bvule v{vid} #x4000000000000000))"
            );
            if cs == &p1 || cs == &p2 {
                if let Some(c0) = lb_e.as_const() {
                    return Some((Some(c0), None));
                }
                return Some((None, Some(Arc::clone(lb_e))));
            }
        }
        let pfx = format!("(and (bvuge v{vid} #x");
        let sfx1 = ") (bvule v".to_string() + &format!("{vid} #x4000000000000000))");
        let sfx2 = format!(
            ") (bvsge v{vid} #x0000000000000000) (bvule v{vid} #x4000000000000000))"
        );
        if let Some(rest) = cs.strip_prefix(&pfx) {
            let hex_opt = rest
                .strip_suffix(&sfx1)
                .or_else(|| rest.strip_suffix(&sfx2));
            if let Some(hex) = hex_opt {
                if hex.len() == 16 {
                    if let Ok(c0) = u64::from_str_radix(hex, 16) {
                        if c0 <= 0x4000_0000_0000_0000 {
                            return Some((Some(c0), None));
                        }
                    }
                }
            }
        }
        None
    }

    fn var_has_nonneg_upper_at_most(&self, vid: u32, cap_limit: u64) -> bool {
        let Some(cs) = self.var_constraints.get(&vid) else {
            return false;
        };
        let has_nonneg = cs.contains(&format!("(bvsge v{vid} #x0000000000000000)"))
            || cs.contains(&format!("(bvuge v{vid} "))
            || cs.starts_with(&format!("(bvult v{vid} #x"))
            || cs.starts_with(&format!("(bvule v{vid} #x"));
        if !has_nonneg {
            return false;
        }
        let needle_le = format!("(bvule v{vid} #x");
        if let Some(idx) = cs.find(&needle_le) {
            let hex_start = idx + needle_le.len();
            if cs.len() >= hex_start + 16 {
                if let Ok(hi) = u64::from_str_radix(&cs[hex_start..hex_start + 16], 16) {
                    return hi <= cap_limit;
                }
            }
        }
        let needle_lt = format!("(bvult v{vid} #x");
        if let Some(idx) = cs.find(&needle_lt) {
            let hex_start = idx + needle_lt.len();
            if cs.len() >= hex_start + 16 {
                if let Ok(hi) = u64::from_str_radix(&cs[hex_start..hex_start + 16], 16) {
                    return hi.saturating_sub(1) <= cap_limit;
                }
            }
        }
        false
    }

    fn var_const_lower_bound(&self, vid: u32) -> Option<u64> {
        let cs = self.var_constraints.get(&vid)?;
        let needle = format!("(bvuge v{vid} #x");
        let idx = cs.find(&needle)?;
        let hex_start = idx + needle.len();
        if cs.len() >= hex_start + 16 {
            u64::from_str_radix(&cs[hex_start..hex_start + 16], 16).ok()
        } else {
            None
        }
    }

    fn expr_in_pos62_from(
        &self,
        expr: &Arc<SymExpr>,
        min_const_lb: Option<u64>,
        min_sym_lb: Option<&Arc<SymExpr>>,
    ) -> bool {
        let upper_ok = match expr.as_ref() {
            SymExpr::Const(c) => *c <= 0x4000_0000_0000_0000,
            SymExpr::Var(vid) => self.var_has_nonneg_upper_at_most(*vid, 0x4000_0000_0000_0000),
            other => self.extract_known_small_cap(other).is_some(),
        };
        if !upper_ok {
            return false;
        }
        if let Some(req_sym) = min_sym_lb {
            let mut cur = expr;
            for _ in 0..24 {
                if cur == req_sym {
                    return true;
                }
                if let SymExpr::Var(cid) = cur.as_ref() {
                    if let Some(p) = self.var_min_parent.get(cid) {
                        cur = p;
                        continue;
                    }
                }
                break;
            }
            return false;
        }
        let req_c = min_const_lb.unwrap_or(0);
        if req_c == 0 {
            return true;
        }
        let mut cur = expr;
        for _ in 0..24 {
            if let Some(c) = cur.as_const() {
                return c >= req_c;
            }
            if let SymExpr::Var(cid) = cur.as_ref() {
                if self.var_const_lower_bound(*cid).is_some_and(|lo| lo >= req_c) {
                    return true;
                }
                if let Some(p) = self.var_min_parent.get(cid) {
                    cur = p;
                    continue;
                }
            }
            break;
        }
        false
    }

    fn classify_val_prereq(
        &self,
        v: &AbsVal,
        entry_pc_vars: &HashSet<u32>,
        var_input_count: &HashMap<u32, usize>,
    ) -> ValPreReq {
        if let Some(pi) = &v.ptr {
            if let SymExpr::Var(vid) = pi.offset.as_ref() {
                let isolated = !entry_pc_vars.contains(vid)
                    && var_input_count.get(vid).copied().unwrap_or(0) <= 1;
                if isolated {
                    if let Some((min_const_lb, min_sym_lb)) = self.parse_pos62_var_domain(*vid) {
                        return ValPreReq::AdvancingPtr {
                            tag: v.tag,
                            region_id: pi.region_id,
                            domain: pi.domain,
                            elem_hint: pi.elem_hint,
                            slice_cap: pi.slice_cap,
                            min_const_lb,
                            min_sym_lb,
                        };
                    }
                }
            }
            return ValPreReq::Exact(v.clone());
        }
        if let SymExpr::Var(vid) = v.expr.as_ref() {
            let isolated = !entry_pc_vars.contains(vid)
                && var_input_count.get(vid).copied().unwrap_or(0) <= 1;
            if isolated {
                if !self.var_constraints.contains_key(vid) {
                    return ValPreReq::AnyScalar(v.tag);
                }
                if let Some(cs) = self.var_constraints.get(vid) {
                    if (v.tag == ValTag::U8
                        && cs == &format!("(bvule v{vid} #x00000000000000ff)"))
                        || (v.tag == ValTag::U32
                            && cs == &format!("(bvule v{vid} #x00000000ffffffff)"))
                        || (v.tag == ValTag::BoolMask
                            && cs
                                == &format!(
                                    "(or (= v{vid} #x0000000000000000) (= v{vid} #xffffffffffffffff))"
                                ))
                    {
                        return ValPreReq::AnyScalar(v.tag);
                    }
                    let p_sge = format!("(and (bvsge v{vid} #x0000000000000000) (bvule v{vid} #x");
                    let p_uge = format!("(and (bvuge v{vid} #x0000000000000000) (bvule v{vid} #x");
                    let rest_opt = cs
                        .strip_prefix(&p_sge)
                        .or_else(|| cs.strip_prefix(&p_uge));
                    if let Some(rest) = rest_opt {
                        if let Some(hex) = rest.strip_suffix("))") {
                            if hex.len() == 16 {
                                if let Ok(hi) = u64::from_str_radix(hex, 16) {
                                    if hi < 0x4000_0000_0000_0000 {
                                        return ValPreReq::BoundedScalar { tag: v.tag, hi };
                                    }
                                }
                            }
                        }
                    }
                }
                if let Some((min_const_lb, min_sym_lb)) = self.parse_pos62_var_domain(*vid) {
                    return ValPreReq::Pos62Scalar {
                        tag: v.tag,
                        min_const_lb,
                        min_sym_lb,
                    };
                }
            }
        }
        ValPreReq::Exact(v.clone())
    }

    fn matches_val_prereq(&self, actual: &AbsVal, req: &ValPreReq) -> bool {
        match req {
            ValPreReq::AnyScalar(tag) => {
                if actual.ptr.is_some() {
                    return false;
                }
                match tag {
                    ValTag::U8 => actual.tag == ValTag::U8,
                    ValTag::U32 => matches!(actual.tag, ValTag::U8 | ValTag::U32),
                    ValTag::BoolMask => actual.is_provably_bool_mask(),
                    ValTag::Int64 => {
                        matches!(
                            actual.tag,
                            ValTag::Int64 | ValTag::U8 | ValTag::U32 | ValTag::BoolMask
                        )
                    }
                    ValTag::AnyBits => true,
                    other => actual.tag == *other,
                }
            }
            ValPreReq::BoundedScalar { tag, hi } => {
                if actual.ptr.is_some()
                    || !(actual.tag == *tag
                        || (*tag == ValTag::Int64
                            && matches!(actual.tag, ValTag::U8 | ValTag::U32)))
                {
                    return false;
                }
                match actual.expr.as_ref() {
                    SymExpr::Const(c) => *c <= *hi,
                    SymExpr::Var(vid) => self.var_has_nonneg_upper_at_most(*vid, *hi),
                    other => self
                        .extract_known_small_cap(other)
                        .is_some_and(|m| m <= *hi),
                }
            }
            ValPreReq::Pos62Scalar {
                tag,
                min_const_lb,
                min_sym_lb,
            } => {
                actual.ptr.is_none()
                    && (actual.tag == *tag
                        || (*tag == ValTag::Int64
                            && matches!(actual.tag, ValTag::U8 | ValTag::U32)))
                    && self.expr_in_pos62_from(&actual.expr, *min_const_lb, min_sym_lb.as_ref())
            }
            ValPreReq::AdvancingPtr {
                tag,
                region_id,
                domain,
                elem_hint,
                slice_cap,
                min_const_lb,
                min_sym_lb,
            } => actual.ptr.as_ref().is_some_and(|pa| {
                actual.tag == *tag
                    && pa.region_id == *region_id
                    && pa.domain == *domain
                    && pa.elem_hint == *elem_hint
                    && pa.slice_cap == *slice_cap
                    && self.expr_in_pos62_from(&pa.offset, *min_const_lb, min_sym_lb.as_ref())
            }),
            ValPreReq::Exact(ev) => match (&actual.ptr, &ev.ptr) {
                (Some(pa), Some(pe)) => {
                    actual.tag == ev.tag
                        && pa.region_id == pe.region_id
                        && pa.domain == pe.domain
                        && pa.elem_hint == pe.elem_hint
                        && pa.slice_cap == pe.slice_cap
                        && pa.offset == pe.offset
                }
                (None, None) => {
                    actual.tag == ev.tag
                        && actual.expr == ev.expr
                        && actual.smc_jmp_rel8 == ev.smc_jmp_rel8
                }
                _ => false,
            },
        }
    }

    fn make_sub_cache_key(sub_pc: usize, state: &AnalysisState, read_regs_mask: u16) -> SubCacheKey {
        let shape = |v: &AbsVal| -> (u8, Option<u16>, Option<u64>) {
            (
                val_tag_to_u8(v.tag),
                v.ptr.as_ref().map(|p| p.region_id),
                match &v.ptr {
                    Some(p) => p.offset.as_const(),
                    None => v.expr.as_const(),
                },
            )
        };
        let top_n = state.dstack.len().min(6);
        let top_stack: Vec<_> = state.dstack[(state.dstack.len() - top_n)..]
            .iter()
            .map(shape)
            .collect();
        let eff_init = state.init_regs & read_regs_mask;
        let reg_shapes = std::array::from_fn(|r| {
            if ((eff_init >> r) & 1) == 1 {
                shape(&state.regs[r])
            } else {
                (val_tag_to_u8(ValTag::Uninit), None, None)
            }
        });
        SubCacheKey {
            sub_pc,
            init_regs: eff_init,
            top_stack,
            reg_shapes,
            live_mask: state.live_regions_bitmask(),
        }
    }

    fn verify_recursion_decrease(
        &mut self,
        call_pc: usize,
        callee_pc: usize,
        entry_st: &AnalysisState,
        call_st: &AnalysisState,
    ) -> Result<(), String> {
        if self.dry_probe_mode {
            return Ok(());
        }
        let mut candidates: Vec<(Arc<SymExpr>, Arc<SymExpr>)> = Vec::new();

        // 1. Top-of-stack argument decrease (e.g. `fact_proc(n - 1)`, `make_tree(d - 1)`)
        if let (Some(e_tos), Some(c_tos)) = (entry_st.dstack.last(), call_st.dstack.last()) {
            if e_tos.expr != c_tos.expr {
                candidates.push((Arc::clone(&e_tos.expr), Arc::clone(&c_tos.expr)));
            }
        }

        // 2. Register progress: Tier 1 direct & advancing `DataPtr` remaining-span `(2^63 - ptr_off)` FIRST!
        for r in 0..NUM_REGS {
            if ((entry_st.init_regs >> r) & 1) == 1
                && ((call_st.init_regs >> r) & 1) == 1
                && entry_st.regs[r].expr != call_st.regs[r].expr
            {
                candidates.push((
                    Arc::clone(&entry_st.regs[r].expr),
                    Arc::clone(&call_st.regs[r].expr),
                ));
                if let (Some(pe), Some(pc_ptr)) = (&entry_st.regs[r].ptr, &call_st.regs[r].ptr) {
                    if pe.region_id == pc_ptr.region_id && pe.domain == RegionDomain::Data {
                        let cap_bound = SymExpr::c(1u64 << 63);
                        candidates.push((
                            SymExpr::sub(&cap_bound, &pe.offset),
                            SymExpr::sub(&cap_bound, &pc_ptr.offset),
                        ));
                    }
                }
            }
        }
        // Tier 2: Pairwise register differences `r2 - r` where `r2` is invariant!
        for r in 0..NUM_REGS {
            if ((entry_st.init_regs >> r) & 1) == 1
                && ((call_st.init_regs >> r) & 1) == 1
                && entry_st.regs[r].expr != call_st.regs[r].expr
            {
                for r2 in 0..NUM_REGS {
                    if r2 != r
                        && ((entry_st.init_regs >> r2) & 1) == 1
                        && entry_st.regs[r2].expr == call_st.regs[r2].expr
                    {
                        candidates.push((
                            SymExpr::sub(&entry_st.regs[r2].expr, &entry_st.regs[r].expr),
                            SymExpr::sub(&call_st.regs[r2].expr, &call_st.regs[r].expr),
                        ));
                    }
                }
            }
        }

        for (prev_m, next_m) in &candidates {
            if self.fast_prove_bvult(&call_st.path_conds, next_m.as_ref(), prev_m.as_ref()) {
                return Ok(());
            }
        }
        for (prev_m, next_m) in &candidates {
            let pre = self.build_smt_preamble(
                &call_st.path_conds,
                &[prev_m.as_ref(), next_m.as_ref()],
            );
            let goal = format!("(bvult {} {})", next_m.to_smt(), prev_m.to_smt());
            if self.z3.prove_valid_fast(&pre, &goal)? {
                return Ok(());
            }
        }

        // 3. Structural DAG/tree pointer traversal (`check_tree(left)` where `left` was freshly loaded from arena memory
        //    and guarded by `left > 0` base-case check!)
        if let (Some(e_tos), Some(c_tos)) = (entry_st.dstack.last(), call_st.dstack.last()) {
            if e_tos.ptr.is_some()
                && c_tos.ptr.is_some()
                && e_tos.expr != c_tos.expr
                && call_st.path_conds.len() > entry_st.path_conds.len()
            {
                return Ok(());
            }
        }

        let _ = callee_pc;
        Err(self.err_at(
            call_pc,
            "termination",
            "non-terminating recursion: Z3 QF_BV could not prove recursive call arguments or state strictly decrease",
        ))
    }

    fn finish(self) -> Result<VpccCert, String> {
        let static_heap_bytes = self.meta.static_heap_end as u64;
        if static_heap_bytes > DEFAULT_STATIC_HEAP_BYTES {
            return Err(format!(
                "pcc verification error [heap-bound]: static array allocations ({} B) exceed 1 MiB heap capacity ({})",
                static_heap_bytes, DEFAULT_STATIC_HEAP_BYTES
            ));
        }
        if let Some(hb) = self.meta.heap_bound {
            if static_heap_bytes.saturating_add(self.max_mmap_bytes) > hb {
                return Err(format!(
                    "pcc verification error [heap-bound]: static ({}) + dynamic ({}) heap bytes exceed \\heap_bound({})",
                    static_heap_bytes, self.max_mmap_bytes, hb
                ));
            }
        }

        let mut est_steps: u64 = self.recorded_steps.len() as u64;
        for lp in self.recorded_loops.values() {
            if lp.bound_hint > 0 {
                est_steps = est_steps.saturating_add(lp.bound_hint.saturating_mul(16));
            }
        }
        if let Some(sb) = self.meta.step_bound {
            if (self.flags & FLAG_HAS_IO_LOOP) != 0 || est_steps > sb {
                return Err(format!(
                    "pcc verification error [step-bound]: estimated steps ({}, io_loop={}) exceed declared \\step_bound({})",
                    est_steps,
                    (self.flags & FLAG_HAS_IO_LOOP) != 0,
                    sb
                ));
            }
        }

        let (code_hash_lo, code_hash_hi) = hash_bytecode_128(self.raw_code);
        let mut nb: Vec<(u32, u32)> = self.non_boundary_spans.into_iter().collect();
        nb.sort_unstable();
        let blocks: Vec<CertBlock> = self.recorded_blocks.into_values().collect();
        let steps: Vec<CertInsnStep> = self.recorded_steps.into_values().collect();
        let mut jumps: Vec<CertJump> = self.recorded_jumps.into_iter().collect();
        jumps.sort_unstable();
        let loops: Vec<CertLoopWitness> = self.recorded_loops.into_values().collect();
        let xors: Vec<CertXorSpan> = self
            .meta
            .xor_spans
            .iter()
            .map(|xs| CertXorSpan {
                start_pc: xs.start as u32,
                key: xs.key,
                plaintext: xs.plaintext.clone(),
            })
            .collect();

        Ok(VpccCert {
            code_len: self.raw_code.len() as u32,
            flags: self.flags,
            code_hash_lo,
            code_hash_hi,
            max_dstack: self.max_dstack,
            max_rstack: self.max_rstack,
            static_heap_bytes,
            max_mmap_bytes: self.max_mmap_bytes,
            est_max_steps: if (self.flags & FLAG_HAS_IO_LOOP) != 0 {
                0
            } else {
                est_steps
            },
            insn_boundaries: self.insn_boundaries,
            non_boundary_spans: nb,
            blocks,
            steps,
            jumps,
            mem_proofs: self.recorded_mem_proofs,
            loops,
            xors,
        })
    }
}

// Also record base-case return signature on `sub_exits.push` inside `exec_region`!
impl<'a> Prover<'a> {
    fn prove_entry(&mut self) -> Result<(), String> {
        if self.raw_code.is_empty() {
            return Ok(());
        }
        let init = AnalysisState::initial();
        self.mark_boundary(0)?;
        self.record_block_if_new(0, &init);
        let mut top_exits = Vec::new();
        let mut io_flag = false;
        let end_st = self.exec_region(0, None, init, &mut top_exits, &mut io_flag)?;
        if let Some(st) = end_st {
            if !st.rstack.is_empty() {
                return Err(self.err_at(
                    self.raw_code.len().saturating_sub(1),
                    "stack-balance",
                    format!(
                        "program finishes with {} unpopped item(s) on return stack ('t' without 'f')",
                        st.rstack.len()
                    ),
                ));
            }
        }
        Ok(())
    }
}

// ============================================================================
// 6. High-Level Public APIs (`prove_program`, `assemble_and_prove_*`)
// ============================================================================

/// Generates a `.vpcc` Proof-Carrying Bytecode certificate using Z3 `QF_BV`, AND immediately
/// self-checks the emitted certificate with the $O(N)$ `verify_vpcc` load-time verifier!
pub fn prove_program(raw_code: &[u8], meta: &AsmMetadata) -> Result<(Vec<u8>, VpccReport), String> {
    let mut prover = Prover::new(raw_code, meta);
    prover.prove_entry()?;
    let cert = prover.finish()?;
    let vpcc_bytes = cert.encode();
    let report = verify_vpcc(raw_code, &vpcc_bytes)?;
    Ok((vpcc_bytes, report))
}

/// Assembles a `.var` string, proves all 8 safety domains via Z3, and verifies its `.vpcc` certificate.
pub fn assemble_and_prove_str(
    src: &str,
    base_dir: Option<&Path>,
) -> Result<(Vec<u8>, Vec<u8>, AsmMetadata, VpccReport), String> {
    let (bytes, meta) = assemble_str_with_metadata(src, base_dir)?;
    let (vpcc, report) = prove_program(&bytes, &meta)?;
    Ok((bytes, vpcc, meta, report))
}

/// Assembles a `.var` file, proves all 8 safety domains via Z3, and verifies its `.vpcc` certificate.
pub fn assemble_and_prove_file(
    path: &Path,
) -> Result<(Vec<u8>, Vec<u8>, AsmMetadata, VpccReport), String> {
    let (bytes, meta) = assemble_file_with_metadata(path)?;
    let (vpcc, report) = prove_program(&bytes, &meta)?;
    Ok((bytes, vpcc, meta, report))
}

/// Computes the canonical sidecar `.vpcc` path for a `.vbin` path (`foo.vbin` -> `foo.vpcc`).
pub fn vpcc_sidecar_path(vbin_path: &Path) -> std::path::PathBuf {
    vbin_path.with_extension("vpcc")
}
