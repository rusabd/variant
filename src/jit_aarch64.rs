//! Native AArch64 (ARM64 / Apple Silicon) operand-live JIT for Variant.
//!
//! Architecture & Calling Convention:
//!   - Uses `MAP_JIT` + `pthread_jit_write_protect_np` + `sys_icache_invalidate` on macOS ARM64.
//!   - Persistent callee-saved register allocation (survives all C helper calls):
//!       x19 = rt: *mut JitRuntime
//!       x20 = ctx: *mut VmCtx
//!       x21 = sp: *mut u64 (top occupied data-stack word)
//!       x22 = rp: *mut u64 (top occupied return-stack word)
//!       x23 = heap_base: *mut u8 (ctx.heap_base)
//!       x24 = r0 (hardware-pinned VM register 0)
//!       x25 = r1 (hardware-pinned VM register 1)
//!       x26 = r2 (hardware-pinned VM register 2)
//!       x27 = r3 (hardware-pinned VM register 3)
//!       x28 = dstack_empty: *mut u64 (ctx.dstack_base - 1)
//!   - Operand-live `#` (LIT8) and `j` (JUMP): operand bytes are NOT marked in the SMC opcode
//!     bitmap, so self-modifying counters (`fib.var`, `if_loop.var`) and Forth `if`/`while`
//!     mutating `j` displacements run with ZERO JIT invalidations.

use std::collections::HashMap;
use std::mem::offset_of;

use crate::sys::{
    TrapOutcome, alloc_rw, alloc_rwx, dispatch_trap, free_rw, free_rwx, jit_exec_enable,
    jit_icache_invalidate, jit_write_enable,
};
use crate::vec_ops::exec_vec_op;
use crate::vm::{
    HaltReason, PRIM_AND, PRIM_CTX, PRIM_DROP, PRIM_DUP, PRIM_FROM_R, PRIM_HERE, PRIM_HOOK,
    PRIM_JUMP, PRIM_LIMIT, PRIM_LIT8, PRIM_LOAD8, PRIM_LOAD32, PRIM_LOAD64, PRIM_MUL, PRIM_MUTATE,
    PRIM_NOP, PRIM_OVER, PRIM_POKE, PRIM_REG_GET, PRIM_REG_PUT, PRIM_RET, PRIM_SHIFT, PRIM_STORE8,
    PRIM_STORE32, PRIM_STORE64, PRIM_SUB, PRIM_SWAP, PRIM_SYS, PRIM_TO_R, PRIM_UDIVMOD, PRIM_VEC,
    PRIM_VIRAL, PRIM_XOR, REG_INDEX_MASK, Vm, VmCtx, viral_copy_xor,
};
use variant_core::guard::{VMCTX_REGS_OFFSET, is_hw_pinned_reg, reg_ctx_offset};

const RET_CACHE_SIZE: usize = 131_072; // 128K direct-mapped slots (2 MiB) -> 0 collisions for <128 KiB code!
const RET_CACHE_MASK: u64 = (RET_CACHE_SIZE - 1) as u64;
const EXEC_BUF_SIZE: usize = 8 * 1024 * 1024; // 8 MiB MAP_JIT buffer
const MAX_BLOCK_OPS: usize = 512;

const EXIT_CONTINUE: u64 = 0;
const EXIT_RETURNED: u64 = 1;
const EXIT_EXITED: u64 = 2;
const EXIT_UNDERFLOW: u64 = 3;
const EXIT_INVALIDATE: u64 = 4;
const EXIT_PATCH_CALL: u64 = 5;

// AArch64 GPRs (never touch x18 on Darwin!)
const X0: u8 = 0;
const X1: u8 = 1;
const X2: u8 = 2;
const X3: u8 = 3;
const X4: u8 = 4;
const X9: u8 = 9;
const X10: u8 = 10;
const X11: u8 = 11;
const X12: u8 = 12;
const X19: u8 = 19; // rt: *mut JitRuntime
const X20: u8 = 20; // ctx: *mut VmCtx
const X21: u8 = 21; // sp: *mut u64
const X22: u8 = 22; // rp: *mut u64
const X23: u8 = 23; // heap_base
const X24: u8 = 24; // r0
const X25: u8 = 25; // r1
const X26: u8 = 26; // r2
const X27: u8 = 27; // r3
const X28: u8 = 28; // dstack_empty
const X29: u8 = 29; // FP
const X30: u8 = 30; // LR
const XZR: u8 = 31; // zero register / SP depending on instruction
const SP: u8 = 31;

const HW_REGS: [u8; 4] = [X24, X25, X26, X27];

// ARM64 condition codes
const COND_EQ: u8 = 0x0;
const COND_NE: u8 = 0x1;
const COND_HS: u8 = 0x2; // unsigned >=
const COND_LO: u8 = 0x3; // unsigned <
const COND_LT: u8 = 0xB; // signed <
const COND_GT: u8 = 0xC; // signed >

#[repr(C)]
#[derive(Clone, Copy)]
pub struct RetCacheEntry {
    pub guest_ip: u64,
    pub native_ptr: u64,
}

#[repr(C)]
pub struct JitRuntime {
    pub ret_cache_ptr: *mut RetCacheEntry,
    pub code_arena_base: u64,
    pub code_arena_size: u64,
    pub code_bitmap: *mut u8,
    pub heap_base: u64,
    pub heap_size: u64,
    pub heap_bitmap: *mut u8,
    pub heap_has_code: u64,
    pub ivt_start: u64,
    pub ivt_end: u64,
    pub dstack_empty: u64,
    pub rstack_base: u64,
    pub exit_reason: u64,
    pub exit_ip: u64,
    pub exit_code: i64,
    pub patch_site_off: u64,
    pub helper_viral: u64,
    pub helper_sys: u64,
    pub helper_check_store: u64,
    pub helper_vec: u64,
}

extern "C" fn helper_check_store(rt: *mut JitRuntime, addr: u64, len: u64) -> u64 {
    unsafe {
        let rt = &mut *rt;
        let end = addr.saturating_add(len);
        // 1. Check IVT overlap
        if addr < rt.ivt_end && end > rt.ivt_start {
            rt.exit_reason = EXIT_INVALIDATE;
            return 1;
        }
        // 2. Check code arena opcode bitmap
        let c_base = rt.code_arena_base;
        let c_end = c_base.saturating_add(rt.code_arena_size);
        if addr < c_end && end > c_base {
            let lo = addr.max(c_base) - c_base;
            let hi = end.min(c_end) - c_base;
            for off in lo..hi {
                if *rt.code_bitmap.add(off as usize) != 0 {
                    rt.exit_reason = EXIT_INVALIDATE;
                    return 1;
                }
            }
        }
        // 3. Check heap opcode bitmap (only when code has been executed from heap)
        if rt.heap_has_code != 0 {
            let h_base = rt.heap_base;
            let h_end = h_base.saturating_add(rt.heap_size);
            if addr < h_end && end > h_base {
                let lo = addr.max(h_base) - h_base;
                let hi = end.min(h_end) - h_base;
                for off in lo..hi {
                    if *rt.heap_bitmap.add(off as usize) != 0 {
                        rt.exit_reason = EXIT_INVALIDATE;
                        return 1;
                    }
                }
            }
        }
        0
    }
}

extern "C" fn helper_viral(
    rt: *mut JitRuntime,
    src: u64,
    dst: u64,
    len: u64,
    key: u64,
) -> u64 {
    unsafe {
        viral_copy_xor(src as *const u8, dst as *mut u8, len as usize, key as u8);
        helper_check_store(rt, dst, len)
    }
}

extern "C" fn helper_sys(ctx: *mut VmCtx, rt: *mut JitRuntime, id: u64) -> u64 {
    unsafe {
        let dstack_empty = (*rt).dstack_empty as *mut u64;
        let mut underflow = false;
        let outcome = dispatch_trap(
            id,
            || {
                let cur_sp = (*ctx).sp;
                if cur_sp == dstack_empty {
                    underflow = true;
                    return 0;
                }
                let val = *cur_sp;
                (*ctx).sp = cur_sp.sub(1);
                val
            },
            |v| {
                let next_sp = (*ctx).sp.add(1);
                (*ctx).sp = next_sp;
                *next_sp = v;
            },
        );
        if underflow {
            (*rt).exit_reason = EXIT_UNDERFLOW;
            return 1;
        }
        if let TrapOutcome::Exit(code) = outcome {
            (*rt).exit_reason = EXIT_EXITED;
            (*rt).exit_code = code as i64;
            return 1;
        }
        0
    }
}

extern "C" fn helper_vec(a: u64, b: u64, dst: u64, len: u64, op: u64) {
    unsafe {
        exec_vec_op(a, b, dst, len, op);
    }
}

// ============================================================================
// AArch64 Machine-Code Emitter
// ============================================================================

struct Emitter {
    buf: *mut u8,
    cap: usize,
    pos: usize,
}

impl Emitter {
    fn new(buf: *mut u8, cap: usize, start: usize) -> Self {
        debug_assert!(start % 4 == 0);
        Self { buf, cap, pos: start }
    }

    #[inline]
    fn here(&self) -> usize {
        self.pos
    }

    #[inline]
    fn emit(&mut self, insn: u32) {
        assert!(self.pos + 4 <= self.cap, "AArch64 JIT exec buffer overflow");
        unsafe {
            (self.buf.add(self.pos) as *mut u32).write(insn);
        }
        self.pos += 4;
    }

    #[inline]
    fn patch_u32(&mut self, offset: usize, insn: u32) {
        debug_assert!(offset + 4 <= self.cap && offset % 4 == 0);
        unsafe {
            (self.buf.add(offset) as *mut u32).write(insn);
        }
    }

    #[inline]
    fn mov_r_r(&mut self, rd: u8, rm: u8) {
        if rd != rm {
            self.emit(0xAA00_03E0 | ((rm as u32) << 16) | (rd as u32));
        }
    }

    fn mov_r_u64(&mut self, rd: u8, val: u64) {
        if val == 0 {
            self.emit(0xD280_0000 | (rd as u32)); // movz xd, #0
            return;
        }
        let h0 = (val & 0xFFFF) as u32;
        let h1 = ((val >> 16) & 0xFFFF) as u32;
        let h2 = ((val >> 32) & 0xFFFF) as u32;
        let h3 = ((val >> 48) & 0xFFFF) as u32;
        let mut first = true;
        for (hw, h) in [(0u32, h0), (1, h1), (2, h2), (3, h3)] {
            if h != 0 {
                if first {
                    self.emit(0xD280_0000 | (hw << 21) | (h << 5) | (rd as u32));
                    first = false;
                } else {
                    self.emit(0xF280_0000 | (hw << 21) | (h << 5) | (rd as u32));
                }
            }
        }
    }

    fn mov_r_i64(&mut self, rd: u8, val: i64) {
        if val >= 0 {
            self.mov_r_u64(rd, val as u64);
        } else {
            let inv = !val as u64;
            if inv <= 0xFFFF {
                // movn xd, #inv16
                self.emit(0x9280_0000 | (((inv as u32) & 0xFFFF) << 5) | (rd as u32));
            } else {
                self.mov_r_u64(rd, val as u64);
            }
        }
    }

    #[inline]
    fn add_r_r(&mut self, rd: u8, rn: u8, rm: u8) {
        self.emit(0x8B00_0000 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32));
    }

    #[inline]
    fn add_imm12(&mut self, rd: u8, rn: u8, imm: u16) {
        debug_assert!(imm < 4096);
        self.emit(0x9100_0000 | (((imm as u32) & 0xFFF) << 10) | ((rn as u32) << 5) | (rd as u32));
    }

    #[inline]
    fn sub_r_r(&mut self, rd: u8, rn: u8, rm: u8) {
        self.emit(0xCB00_0000 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32));
    }

    #[inline]
    fn sub_imm12(&mut self, rd: u8, rn: u8, imm: u16) {
        debug_assert!(imm < 4096);
        self.emit(0xD100_0000 | (((imm as u32) & 0xFFF) << 10) | ((rn as u32) << 5) | (rd as u32));
    }

    #[inline]
    fn cmp_r_r(&mut self, rn: u8, rm: u8) {
        self.emit(0xEB00_0000 | ((rm as u32) << 16) | ((rn as u32) << 5) | (XZR as u32));
    }

    #[inline]
    fn cmp_imm12(&mut self, rn: u8, imm: u16) {
        debug_assert!(imm < 4096);
        self.emit(0xF100_0000 | (((imm as u32) & 0xFFF) << 10) | ((rn as u32) << 5) | (XZR as u32));
    }

    #[inline]
    fn neg_r(&mut self, rd: u8, rm: u8) {
        self.sub_r_r(rd, XZR, rm);
    }

    #[inline]
    fn eor_r_r(&mut self, rd: u8, rn: u8, rm: u8) {
        self.emit(0xCA00_0000 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32));
    }

    #[inline]
    fn and_r_r(&mut self, rd: u8, rn: u8, rm: u8) {
        self.emit(0x8A00_0000 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32));
    }

    #[inline]
    fn mul_r_r(&mut self, rd: u8, rn: u8, rm: u8) {
        self.emit(0x9B00_7C00 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32));
    }

    #[inline]
    fn msub_r(&mut self, rd: u8, rn: u8, rm: u8, ra: u8) {
        self.emit(
            0x9B00_8000
                | ((rm as u32) << 16)
                | ((ra as u32) << 10)
                | ((rn as u32) << 5)
                | (rd as u32),
        );
    }

    #[inline]
    fn udiv_r_r(&mut self, rd: u8, rn: u8, rm: u8) {
        self.emit(0x9AC0_0800 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32));
    }

    #[inline]
    fn lslv_r_r(&mut self, rd: u8, rn: u8, rm: u8) {
        self.emit(0x9AC0_2000 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32));
    }

    #[inline]
    fn asrv_r_r(&mut self, rd: u8, rn: u8, rm: u8) {
        self.emit(0x9AC0_2800 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32));
    }

    #[inline]
    fn lsr_imm(&mut self, rd: u8, rn: u8, shift: u8) {
        debug_assert!(shift < 64);
        self.emit(0xD340_FC00 | (((shift & 63) as u32) << 16) | ((rn as u32) << 5) | (rd as u32));
    }

    #[inline]
    fn lsl_imm(&mut self, rd: u8, rn: u8, shift: u8) {
        debug_assert!(shift > 0 && shift < 64);
        let immr = (64 - shift) as u32;
        let imms = (63 - shift) as u32;
        self.emit(0xD340_0000 | (immr << 16) | (imms << 10) | ((rn as u32) << 5) | (rd as u32));
    }

    #[inline]
    fn csel(&mut self, rd: u8, rn: u8, rm: u8, cond: u8) {
        self.emit(
            0x9A80_0000
                | ((rm as u32) << 16)
                | (((cond & 15) as u32) << 12)
                | ((rn as u32) << 5)
                | (rd as u32),
        );
    }

    #[inline]
    fn ldr_u64(&mut self, rt: u8, rn: u8, off: usize) {
        debug_assert!(off % 8 == 0 && (off / 8) < 4096);
        self.emit(0xF940_0000 | ((((off / 8) as u32) & 0xFFF) << 10) | ((rn as u32) << 5) | (rt as u32));
    }

    #[inline]
    fn str_u64(&mut self, rt: u8, rn: u8, off: usize) {
        debug_assert!(off % 8 == 0 && (off / 8) < 4096);
        self.emit(0xF900_0000 | ((((off / 8) as u32) & 0xFFF) << 10) | ((rn as u32) << 5) | (rt as u32));
    }

    #[inline]
    fn ldr_u32(&mut self, rt: u8, rn: u8, off: usize) {
        debug_assert!(off % 4 == 0 && (off / 4) < 4096);
        self.emit(0xB940_0000 | ((((off / 4) as u32) & 0xFFF) << 10) | ((rn as u32) << 5) | (rt as u32));
    }

    #[inline]
    fn str_u32(&mut self, rt: u8, rn: u8, off: usize) {
        debug_assert!(off % 4 == 0 && (off / 4) < 4096);
        self.emit(0xB900_0000 | ((((off / 4) as u32) & 0xFFF) << 10) | ((rn as u32) << 5) | (rt as u32));
    }

    #[inline]
    fn ldrb(&mut self, rt: u8, rn: u8, off: usize) {
        debug_assert!(off < 4096);
        self.emit(0x3940_0000 | (((off as u32) & 0xFFF) << 10) | ((rn as u32) << 5) | (rt as u32));
    }

    #[inline]
    fn ldrb_reg(&mut self, rt: u8, rn: u8, rm: u8) {
        self.emit(0x3860_6800 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rt as u32));
    }

    #[inline]
    fn ldrsb_x(&mut self, rt: u8, rn: u8, off: usize) {
        debug_assert!(off < 4096);
        self.emit(0x3980_0000 | (((off as u32) & 0xFFF) << 10) | ((rn as u32) << 5) | (rt as u32));
    }

    #[inline]
    fn strb(&mut self, rt: u8, rn: u8, off: usize) {
        debug_assert!(off < 4096);
        self.emit(0x3900_0000 | (((off as u32) & 0xFFF) << 10) | ((rn as u32) << 5) | (rt as u32));
    }

    #[inline]
    fn str_u64_pre(&mut self, rt: u8, rn: u8, simm9: i16) {
        debug_assert!((-256..=255).contains(&simm9));
        self.emit(0xF800_0C00 | (((simm9 as u32) & 0x1FF) << 12) | ((rn as u32) << 5) | (rt as u32));
    }

    #[inline]
    fn ldr_u64_post(&mut self, rt: u8, rn: u8, simm9: i16) {
        debug_assert!((-256..=255).contains(&simm9));
        self.emit(0xF840_0400 | (((simm9 as u32) & 0x1FF) << 12) | ((rn as u32) << 5) | (rt as u32));
    }

    #[inline]
    fn ldur_u64(&mut self, rt: u8, rn: u8, simm9: i16) {
        debug_assert!((-256..=255).contains(&simm9));
        self.emit(0xF840_0000 | (((simm9 as u32) & 0x1FF) << 12) | ((rn as u32) << 5) | (rt as u32));
    }

    #[inline]
    fn stur_u64(&mut self, rt: u8, rn: u8, simm9: i16) {
        debug_assert!((-256..=255).contains(&simm9));
        self.emit(0xF800_0000 | (((simm9 as u32) & 0x1FF) << 12) | ((rn as u32) << 5) | (rt as u32));
    }

    #[inline]
    fn stp_pre(&mut self, rt1: u8, rt2: u8, rn: u8, off: i16) {
        debug_assert!(off % 8 == 0 && (-512..=504).contains(&off));
        let imm7 = ((off / 8) as u32) & 0x7F;
        self.emit(0xA980_0000 | (imm7 << 15) | ((rt2 as u32) << 10) | ((rn as u32) << 5) | (rt1 as u32));
    }

    #[inline]
    fn stp(&mut self, rt1: u8, rt2: u8, rn: u8, off: i16) {
        debug_assert!(off % 8 == 0 && (-512..=504).contains(&off));
        let imm7 = ((off / 8) as u32) & 0x7F;
        self.emit(0xA900_0000 | (imm7 << 15) | ((rt2 as u32) << 10) | ((rn as u32) << 5) | (rt1 as u32));
    }

    #[inline]
    fn ldp(&mut self, rt1: u8, rt2: u8, rn: u8, off: i16) {
        debug_assert!(off % 8 == 0 && (-512..=504).contains(&off));
        let imm7 = ((off / 8) as u32) & 0x7F;
        self.emit(0xA940_0000 | (imm7 << 15) | ((rt2 as u32) << 10) | ((rn as u32) << 5) | (rt1 as u32));
    }

    #[inline]
    fn ldp_post(&mut self, rt1: u8, rt2: u8, rn: u8, off: i16) {
        debug_assert!(off % 8 == 0 && (-512..=504).contains(&off));
        let imm7 = ((off / 8) as u32) & 0x7F;
        self.emit(0xA8C0_0000 | (imm7 << 15) | ((rt2 as u32) << 10) | ((rn as u32) << 5) | (rt1 as u32));
    }

    #[inline]
    fn b_to(&mut self, target_off: usize) {
        let rel = (target_off as isize) - (self.pos as isize);
        debug_assert!(rel % 4 == 0);
        let imm26 = ((rel >> 2) as u32) & 0x03FF_FFFF;
        self.emit(0x1400_0000 | imm26);
    }

    #[inline]
    fn b_cond_placeholder(&mut self, cond: u8) -> usize {
        let off = self.pos;
        self.emit(0x5400_0000 | ((cond & 15) as u32));
        off
    }

    #[inline]
    fn patch_b_cond(&mut self, site: usize, target_off: usize, cond: u8) {
        let rel = (target_off as isize) - (site as isize);
        debug_assert!(rel % 4 == 0);
        let imm19 = ((rel >> 2) as u32) & 0x7FFFF;
        self.patch_u32(site, 0x5400_0000 | (imm19 << 5) | ((cond & 15) as u32));
    }

    #[inline]
    fn cbz_placeholder(&mut self, rt: u8) -> usize {
        let off = self.pos;
        self.emit(0xB400_0000 | (rt as u32));
        off
    }

    #[inline]
    fn patch_cbz(&mut self, site: usize, target_off: usize, rt: u8) {
        let rel = (target_off as isize) - (site as isize);
        debug_assert!(rel % 4 == 0);
        let imm19 = ((rel >> 2) as u32) & 0x7FFFF;
        self.patch_u32(site, 0xB400_0000 | (imm19 << 5) | (rt as u32));
    }

    #[inline]
    fn b_placeholder(&mut self) -> usize {
        let off = self.pos;
        self.emit(0x1400_0000);
        off
    }

    #[inline]
    fn patch_b(&mut self, site: usize, target_off: usize) {
        let rel = (target_off as isize) - (site as isize);
        debug_assert!(rel % 4 == 0);
        let imm26 = ((rel >> 2) as u32) & 0x03FF_FFFF;
        self.patch_u32(site, 0x1400_0000 | imm26);
    }

    #[inline]
    fn br(&mut self, rn: u8) {
        self.emit(0xD61F_0000 | ((rn as u32) << 5));
    }

    #[inline]
    fn blr(&mut self, rn: u8) {
        self.emit(0xD63F_0000 | ((rn as u32) << 5));
    }

    #[inline]
    fn ret(&mut self) {
        self.emit(0xD65F_03C0);
    }
}

// ============================================================================
// JitEngine (Public API matching x86_64 JitEngine)
// ============================================================================

pub struct JitEngine {
    exec_buf: *mut u8,
    exec_cap: usize,
    exec_pos: usize,
    tramp_entry_off: usize,
    tramp_epilogue_off: usize,
    underflow_stub_off: usize,
    returned_stub_off: usize,
    blocks_start_off: usize,
    blocks: HashMap<u64, usize>, // guest_ip -> native offset inside exec_buf
    rt: Box<JitRuntime>,
    code_arena_base: u64,
    code_arena_size: usize,
    heap_base: u64,
    heap_size: usize,
    pub profile: bool,
    pub invalidations: u64,
    pub compilations: u64,
    pub hot_loops_compiled: u64,
    pub exit_continue_count: u64,
    pub exit_patch_j_count: u64,
    pub exit_patch_static_count: u64,
}

impl Drop for JitEngine {
    fn drop(&mut self) {
        free_rwx(self.exec_buf, self.exec_cap);
        free_rw(self.rt.code_bitmap, self.code_arena_size);
        free_rw(self.rt.heap_bitmap, self.heap_size);
        free_rw(
            self.rt.ret_cache_ptr as *mut u8,
            RET_CACHE_SIZE * std::mem::size_of::<RetCacheEntry>(),
        );
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum StdIdiom {
    Add,
    Shl,
    Lit64,
    FarJmp,
    FarCall,
    SkipIf,
    StrLit,
}

impl JitEngine {
    fn is_std_add(&self, vm: &Vm, addr: u64) -> bool {
        let p = addr as *const u8;
        unsafe {
            vm.ctx.ivt[*p as usize] == PRIM_LIT8
                && *p.add(1) == 0
                && vm.ctx.ivt[*p.add(2) as usize] == PRIM_SWAP
                && vm.ctx.ivt[*p.add(3) as usize] == PRIM_SUB
                && vm.ctx.ivt[*p.add(4) as usize] == PRIM_SUB
                && vm.ctx.ivt[*p.add(5) as usize] == PRIM_RET
        }
    }

    fn recognize_std_idiom(&self, vm: &Vm, addr: u64, mark_out: &mut Vec<u64>) -> Option<StdIdiom> {
        let p = addr as *const u8;
        unsafe {
            let e0 = vm.ctx.ivt[*p as usize];
            if e0 == PRIM_LIT8 && *p.add(1) == 0 && vm.ctx.ivt[*p.add(2) as usize] == PRIM_SWAP
                && vm.ctx.ivt[*p.add(3) as usize] == PRIM_SUB
                && vm.ctx.ivt[*p.add(5) as usize] == PRIM_RET
            {
                let e4 = vm.ctx.ivt[*p.add(4) as usize];
                if e4 == PRIM_SUB {
                    for k in 0..6u64 { mark_out.push(addr + k); }
                    return Some(StdIdiom::Add);
                }
                if e4 == PRIM_SHIFT {
                    for k in 0..6u64 { mark_out.push(addr + k); }
                    return Some(StdIdiom::Shl);
                }
            }
            if e0 == PRIM_FROM_R && vm.ctx.ivt[*p.add(1) as usize] == PRIM_DUP {
                let e2 = vm.ctx.ivt[*p.add(2) as usize];
                // L: f d [ x # 8 + t ;
                // G: f d [ x # 8 + + t ;
                // Z: f d [ x # 8 + d t + t ;
                if e2 == PRIM_LOAD64
                    && vm.ctx.ivt[*p.add(3) as usize] == PRIM_SWAP
                    && vm.ctx.ivt[*p.add(4) as usize] == PRIM_LIT8
                    && *p.add(5) == 8
                {
                    let add_ent = vm.ctx.ivt[*p.add(6) as usize];
                    if add_ent >= PRIM_LIMIT && self.is_std_add(vm, add_ent) {
                        let e7 = vm.ctx.ivt[*p.add(7) as usize];
                        let e8 = vm.ctx.ivt[*p.add(8) as usize];
                        if e7 == PRIM_TO_R && e8 == PRIM_RET {
                            for k in 0..9u64 { mark_out.push(addr + k); }
                            for k in 0..6u64 { mark_out.push(add_ent + k); }
                            return Some(StdIdiom::Lit64);
                        }
                        if e7 == add_ent
                            && e8 == PRIM_TO_R
                            && vm.ctx.ivt[*p.add(9) as usize] == PRIM_RET
                        {
                            for k in 0..10u64 { mark_out.push(addr + k); }
                            for k in 0..6u64 { mark_out.push(add_ent + k); }
                            return Some(StdIdiom::FarJmp);
                        }
                        if e7 == PRIM_DUP
                            && e8 == PRIM_TO_R
                            && vm.ctx.ivt[*p.add(9) as usize] == add_ent
                            && vm.ctx.ivt[*p.add(10) as usize] == PRIM_TO_R
                            && vm.ctx.ivt[*p.add(11) as usize] == PRIM_RET
                        {
                            for k in 0..12u64 { mark_out.push(addr + k); }
                            for k in 0..6u64 { mark_out.push(add_ent + k); }
                            return Some(StdIdiom::FarCall);
                        }
                    }
                }
                // ?: f d # 1 + t @ & f + t ;
                // S: f d # 1 + x @ o o + t ;
                if e2 == PRIM_LIT8 && *p.add(3) == 1 {
                    let add_ent = vm.ctx.ivt[*p.add(4) as usize];
                    if add_ent >= PRIM_LIMIT && self.is_std_add(vm, add_ent) {
                        let e5 = vm.ctx.ivt[*p.add(5) as usize];
                        if e5 == PRIM_TO_R
                            && vm.ctx.ivt[*p.add(6) as usize] == PRIM_LOAD8
                            && vm.ctx.ivt[*p.add(7) as usize] == PRIM_AND
                            && vm.ctx.ivt[*p.add(8) as usize] == PRIM_FROM_R
                            && vm.ctx.ivt[*p.add(9) as usize] == add_ent
                            && vm.ctx.ivt[*p.add(10) as usize] == PRIM_TO_R
                            && vm.ctx.ivt[*p.add(11) as usize] == PRIM_RET
                        {
                            for k in 0..12u64 { mark_out.push(addr + k); }
                            for k in 0..6u64 { mark_out.push(add_ent + k); }
                            return Some(StdIdiom::SkipIf);
                        }
                        if e5 == PRIM_SWAP
                            && vm.ctx.ivt[*p.add(6) as usize] == PRIM_LOAD8
                            && vm.ctx.ivt[*p.add(7) as usize] == PRIM_OVER
                            && vm.ctx.ivt[*p.add(8) as usize] == PRIM_OVER
                            && vm.ctx.ivt[*p.add(9) as usize] == add_ent
                            && vm.ctx.ivt[*p.add(10) as usize] == PRIM_TO_R
                            && vm.ctx.ivt[*p.add(11) as usize] == PRIM_RET
                        {
                            for k in 0..12u64 { mark_out.push(addr + k); }
                            for k in 0..6u64 { mark_out.push(add_ent + k); }
                            return Some(StdIdiom::StrLit);
                        }
                    }
                }
            }
        }
        None
    }

    pub fn new(vm: &mut Vm) -> Self {
        let exec_buf = alloc_rwx(EXEC_BUF_SIZE);
        assert!(!exec_buf.is_null(), "MAP_JIT allocation failed for AArch64 JIT");
        let (code_base_ptr, code_arena_size) = vm.code_arena_range();
        let code_arena_base = code_base_ptr as u64;
        let heap_base = vm.ctx.heap_base as u64;
        let heap_size = vm.ctx.heap_size as usize;

        let code_bitmap = alloc_rw(code_arena_size);
        let heap_bitmap = alloc_rw(heap_size);
        let ret_cache_bytes = RET_CACHE_SIZE * std::mem::size_of::<RetCacheEntry>();
        let ret_cache_raw = alloc_rw(ret_cache_bytes);
        assert!(!code_bitmap.is_null() && !heap_bitmap.is_null() && !ret_cache_raw.is_null());

        let ctx_ptr = vm.ctx_ptr();
        let ivt_start = unsafe { (*ctx_ptr).ivt.as_ptr() as u64 };
        let ivt_end = ivt_start + (256 * 8);
        let dstack_empty = unsafe { (*ctx_ptr).dstack_base.sub(1) as u64 };
        let rstack_base = unsafe { (*ctx_ptr).rstack_base as u64 };

        let rt = Box::new(JitRuntime {
            ret_cache_ptr: ret_cache_raw as *mut RetCacheEntry,
            code_arena_base,
            code_arena_size: code_arena_size as u64,
            code_bitmap,
            heap_base,
            heap_size: heap_size as u64,
            heap_bitmap,
            heap_has_code: 0,
            ivt_start,
            ivt_end,
            dstack_empty,
            rstack_base,
            exit_reason: EXIT_CONTINUE,
            exit_ip: 0,
            exit_code: 0,
            patch_site_off: 0,
            helper_viral: helper_viral as usize as u64,
            helper_sys: helper_sys as usize as u64,
            helper_check_store: helper_check_store as usize as u64,
            helper_vec: helper_vec as usize as u64,
        });

        let (tramp_entry_off, tramp_epilogue_off, underflow_stub_off, returned_stub_off, blocks_start_off) =
            Self::emit_trampoline_and_stubs(exec_buf, EXEC_BUF_SIZE);

        Self {
            exec_buf,
            exec_cap: EXEC_BUF_SIZE,
            exec_pos: blocks_start_off,
            tramp_entry_off,
            tramp_epilogue_off,
            underflow_stub_off,
            returned_stub_off,
            blocks_start_off,
            blocks: HashMap::new(),
            rt,
            code_arena_base,
            code_arena_size,
            heap_base,
            heap_size,
            profile: false,
            invalidations: 0,
            compilations: 0,
            hot_loops_compiled: 0,
            exit_continue_count: 0,
            exit_patch_j_count: 0,
            exit_patch_static_count: 0,
        }
    }

    fn emit_trampoline_and_stubs(
        exec_buf: *mut u8,
        cap: usize,
    ) -> (usize, usize, usize, usize, usize) {
        jit_write_enable();
        let mut e = Emitter::new(exec_buf, cap, 0);

        // 1. Trampoline entry: extern "C" fn(ctx: *mut VmCtx, rt: *mut JitRuntime, block_fn: *const u8)
        let tramp_entry_off = e.here();
        e.stp_pre(X29, X30, SP, -96);
        e.add_imm12(X29, SP, 0);
        e.stp(X19, X20, SP, 16);
        e.stp(X21, X22, SP, 32);
        e.stp(X23, X24, SP, 48);
        e.stp(X25, X26, SP, 64);
        e.stp(X27, X28, SP, 80);

        e.mov_r_r(X20, X0); // ctx
        e.mov_r_r(X19, X1); // rt
        e.mov_r_r(X9, X2); // block_fn

        e.ldr_u64(X22, X20, offset_of!(VmCtx, rp));
        e.ldr_u64(X21, X20, offset_of!(VmCtx, sp));
        e.ldr_u64(X23, X20, offset_of!(VmCtx, heap_base));
        let regs_off = VMCTX_REGS_OFFSET as usize;
        e.ldr_u64(X24, X20, regs_off);
        e.ldr_u64(X25, X20, regs_off + 8);
        e.ldr_u64(X26, X20, regs_off + 16);
        e.ldr_u64(X27, X20, regs_off + 24);
        e.ldr_u64(X28, X19, offset_of!(JitRuntime, dstack_empty));

        e.br(X9);

        // 2. Trampoline epilogue (jumped to by all block exits)
        let tramp_epilogue_off = e.here();
        e.str_u64(X22, X20, offset_of!(VmCtx, rp));
        e.str_u64(X21, X20, offset_of!(VmCtx, sp));
        e.str_u64(X24, X20, regs_off);
        e.str_u64(X25, X20, regs_off + 8);
        e.str_u64(X26, X20, regs_off + 16);
        e.str_u64(X27, X20, regs_off + 24);

        e.ldp(X27, X28, SP, 80);
        e.ldp(X25, X26, SP, 64);
        e.ldp(X23, X24, SP, 48);
        e.ldp(X21, X22, SP, 32);
        e.ldp(X19, X20, SP, 16);
        e.ldp_post(X29, X30, SP, 96);
        e.ret();

        // 3. Shared Underflow stub
        let underflow_stub_off = e.here();
        e.mov_r_u64(X0, EXIT_UNDERFLOW);
        e.str_u64(X0, X19, offset_of!(JitRuntime, exit_reason));
        e.b_to(tramp_epilogue_off);

        // 4. Shared Returned stub
        let returned_stub_off = e.here();
        e.mov_r_u64(X0, EXIT_RETURNED);
        e.str_u64(X0, X19, offset_of!(JitRuntime, exit_reason));
        e.b_to(tramp_epilogue_off);

        let blocks_start_off = e.here();
        jit_icache_invalidate(exec_buf, blocks_start_off);
        jit_exec_enable();

        (
            tramp_entry_off,
            tramp_epilogue_off,
            underflow_stub_off,
            returned_stub_off,
            blocks_start_off,
        )
    }

    pub fn flush_all(&mut self) {
        self.blocks.clear();
        self.exec_pos = self.blocks_start_off;
        unsafe {
            std::ptr::write_bytes(self.rt.code_bitmap, 0, self.code_arena_size);
            if self.rt.heap_has_code != 0 {
                std::ptr::write_bytes(self.rt.heap_bitmap, 0, self.heap_size);
                self.rt.heap_has_code = 0;
            }
            std::ptr::write_bytes(
                self.rt.ret_cache_ptr as *mut u8,
                0,
                RET_CACHE_SIZE * std::mem::size_of::<RetCacheEntry>(),
            );
        }
    }

    #[inline]
    fn mark_opcode_byte(&mut self, guest_addr: u64) {
        if guest_addr >= self.code_arena_base
            && guest_addr < self.code_arena_base + (self.code_arena_size as u64)
        {
            let off = (guest_addr - self.code_arena_base) as usize;
            unsafe {
                *self.rt.code_bitmap.add(off) = 1;
            }
        } else if guest_addr >= self.heap_base
            && guest_addr < self.heap_base + (self.heap_size as u64)
        {
            let off = (guest_addr - self.heap_base) as usize;
            unsafe {
                *self.rt.heap_bitmap.add(off) = 1;
            }
            self.rt.heap_has_code = 1;
        }
    }

    #[inline]
    fn insert_ret_cache(&mut self, guest_ip: u64, native_off: usize) {
        let slot = ((guest_ip ^ (guest_ip >> 17)) & RET_CACHE_MASK) as usize;
        let native_ptr = unsafe { self.exec_buf.add(native_off) as u64 };
        unsafe {
            *self.rt.ret_cache_ptr.add(slot) = RetCacheEntry {
                guest_ip,
                native_ptr,
            };
        }
    }

    fn emit_underflow_check(&self, e: &mut Emitter, need_words: usize) {
        if need_words == 1 {
            // sp == dstack_empty -> underflow
            e.cmp_r_r(X21, X28);
            let br = e.b_cond_placeholder(COND_EQ);
            // Actually use b.ne over b_to(underflow_stub) so distance is unlimited (±128 MiB)
            let ok = e.here() + 4;
            e.patch_b_cond(br, ok, COND_NE);
            e.b_to(self.underflow_stub_off);
        } else {
            // (sp - dstack_empty) < need_words * 8 -> underflow
            e.sub_r_r(X9, X21, X28);
            e.cmp_imm12(X9, (need_words * 8) as u16);
            let br = e.b_cond_placeholder(COND_HS);
            e.b_to(self.underflow_stub_off);
            let ok = e.here();
            e.patch_b_cond(br, ok, COND_HS);
        }
    }

    /// Emit fast inline store SMC check for `[addr_reg, addr_reg + len)`.
    /// Clobbers X9, X10, X11, X12 (and X0..X5 if slow path is taken).
    fn emit_store_guard(&self, e: &mut Emitter, addr_reg: u8, len: u64, next_ip: u64) {
        // Fast check 1: (addr - code_arena_base) < code_arena_size
        e.ldr_u64(X9, X19, offset_of!(JitRuntime, code_arena_base));
        e.sub_r_r(X10, addr_reg, X9);
        e.ldr_u64(X11, X19, offset_of!(JitRuntime, code_arena_size));
        e.cmp_r_r(X10, X11);
        let slow1 = e.b_cond_placeholder(COND_LO);

        // Fast check 2: (addr - ivt_start) < 2048
        e.ldr_u64(X9, X19, offset_of!(JitRuntime, ivt_start));
        e.sub_r_r(X10, addr_reg, X9);
        e.cmp_imm12(X10, 2048);
        let slow2 = e.b_cond_placeholder(COND_LO);

        // Fast check 3: only emit heap range check if heap currently contains compiled code!
        let done_fast = if self.rt.heap_has_code != 0 {
            e.sub_r_r(X10, addr_reg, X23);
            e.ldr_u64(X11, X19, offset_of!(JitRuntime, heap_size));
            e.cmp_r_r(X10, X11);
            Some(e.b_cond_placeholder(COND_HS))
        } else {
            None
        };
        let skip_slow = if done_fast.is_none() {
            Some(e.b_placeholder())
        } else {
            None
        };

        // Slow path: call helper_check_store(rt, addr, len)
        let slow_lbl = e.here();
        e.patch_b_cond(slow1, slow_lbl, COND_LO);
        e.patch_b_cond(slow2, slow_lbl, COND_LO);

        e.mov_r_r(X1, addr_reg);
        e.mov_r_r(X0, X19);
        e.mov_r_u64(X2, len);
        e.ldr_u64(X9, X19, offset_of!(JitRuntime, helper_check_store));
        e.blr(X9);
        let ok_after_slow = e.cbz_placeholder(X0);
        // Invalidate exit!
        e.mov_r_u64(X9, next_ip);
        e.str_u64(X9, X19, offset_of!(JitRuntime, exit_ip));
        e.b_to(self.tramp_epilogue_off);

        let done = e.here();
        if let Some(s) = done_fast {
            e.patch_b_cond(s, done, COND_HS);
        }
        if let Some(s) = skip_slow {
            e.patch_b(s, done);
        }
        e.patch_cbz(ok_after_slow, done, X0);
    }

    /// Emit direct `ret_cache` dispatch for a runtime guest IP in `target_reg`.
    fn emit_ret_cache_dispatch(&self, e: &mut Emitter, target_reg: u8) {
        // slot = (target ^ (target >> 17)) & RET_CACHE_MASK (128K slots -> 0 collisions for <128 KiB!)
        e.lsr_imm(X10, target_reg, 17);
        e.eor_r_r(X10, target_reg, X10);
        e.mov_r_u64(X11, RET_CACHE_MASK);
        e.and_r_r(X10, X10, X11);
        e.lsl_imm(X10, X10, 4); // * 16 bytes per RetCacheEntry
        e.ldr_u64(X11, X19, offset_of!(JitRuntime, ret_cache_ptr));
        e.add_r_r(X10, X11, X10);
        e.ldr_u64(X11, X10, 0); // entry.guest_ip
        e.cmp_r_r(X11, target_reg);
        let miss = e.b_cond_placeholder(COND_NE);
        e.ldr_u64(X12, X10, 8); // entry.native_ptr
        e.br(X12);

        let miss_lbl = e.here();
        e.patch_b_cond(miss, miss_lbl, COND_NE);
        e.str_u64(target_reg, X19, offset_of!(JitRuntime, exit_ip));
        e.mov_r_u64(X9, EXIT_CONTINUE);
        e.str_u64(X9, X19, offset_of!(JitRuntime, exit_reason));
        e.b_to(self.tramp_epilogue_off);
    }

    /// Check if a hooked user word at `callee_ip` is a small straight-line leaf routine
    /// safe to inline directly (no jumps, calls, IP-relative ops, return-stack ops, or hooks).
    fn can_inline_leaf(&self, vm: &Vm, callee_ip: u64, depth: u8) -> bool {
        if depth >= 3 {
            return false;
        }
        let mut cip = callee_ip;
        for _ in 0..20 {
            let op = unsafe { *(cip as *const u8) };
            cip += 1;
            let ent = vm.ctx.ivt[op as usize];
            if ent >= PRIM_LIMIT {
                let mut dummy = Vec::new();
                if let Some(StdIdiom::Lit64) = self.recognize_std_idiom(vm, ent, &mut dummy) {
                    cip += 8;
                    continue;
                }
                if let Some(StdIdiom::Add) = self.recognize_std_idiom(vm, ent, &mut dummy) {
                    continue;
                }
                if !self.can_inline_leaf(vm, ent, depth + 1) {
                    return false;
                }
                continue;
            }
            match ent {
                PRIM_RET => return true,
                PRIM_NOP | PRIM_SUB | PRIM_XOR | PRIM_AND | PRIM_SHIFT | PRIM_MUL
                | PRIM_UDIVMOD | PRIM_LOAD8 | PRIM_LOAD32 | PRIM_LOAD64 | PRIM_DUP | PRIM_SWAP
                | PRIM_DROP | PRIM_OVER | PRIM_CTX => {}
                PRIM_LIT8 | PRIM_REG_GET | PRIM_REG_PUT => {
                    cip += 1;
                }
                _ => return false,
            }
        }
        false
    }

    fn emit_primitive(
        &self,
        e: &mut Emitter,
        entry: u64,
        ip: &mut u64,
        marked_addrs: &mut Vec<u64>,
    ) {
        match entry {
            PRIM_NOP => {}
            PRIM_LIT8 => {
                // Operand-live: DO NOT mark `*ip` in opcode bitmap; read live byte at runtime!
                let operand_addr = *ip;
                *ip += 1;
                e.mov_r_u64(X9, operand_addr);
                e.ldrb(X0, X9, 0);
                e.str_u64_pre(X0, X21, 8);
            }
            PRIM_SUB => {
                self.emit_underflow_check(e, 2);
                e.ldr_u64_post(X1, X21, -8); // b
                e.ldr_u64(X0, X21, 0); // a
                e.sub_r_r(X0, X0, X1);
                e.str_u64(X0, X21, 0);
            }
            PRIM_XOR => {
                self.emit_underflow_check(e, 2);
                e.ldr_u64_post(X1, X21, -8);
                e.ldr_u64(X0, X21, 0);
                e.eor_r_r(X0, X0, X1);
                e.str_u64(X0, X21, 0);
            }
            PRIM_AND => {
                self.emit_underflow_check(e, 2);
                e.ldr_u64_post(X1, X21, -8);
                e.ldr_u64(X0, X21, 0);
                e.and_r_r(X0, X0, X1);
                e.str_u64(X0, X21, 0);
            }
            PRIM_MUL => {
                self.emit_underflow_check(e, 2);
                e.ldr_u64_post(X1, X21, -8);
                e.ldr_u64(X0, X21, 0);
                e.mul_r_r(X0, X0, X1);
                e.str_u64(X0, X21, 0);
            }
            PRIM_UDIVMOD => {
                self.emit_underflow_check(e, 2);
                e.ldr_u64(X1, X21, 0); // b
                e.ldur_u64(X0, X21, -8); // a
                e.udiv_r_r(X2, X0, X1);
                e.msub_r(X3, X2, X1, X0);
                e.stur_u64(X2, X21, -8); // quot
                e.str_u64(X3, X21, 0); // rem
            }
            PRIM_SHIFT => {
                self.emit_underflow_check(e, 2);
                e.ldr_u64_post(X1, X21, -8); // n (i64)
                e.ldr_u64(X0, X21, 0); // a
                e.cmp_imm12(X1, 0);
                let neg_br = e.b_cond_placeholder(COND_LT);
                e.mov_r_u64(X2, 63);
                e.cmp_imm12(X1, 63);
                e.csel(X1, X2, X1, COND_GT);
                e.asrv_r_r(X0, X0, X1);
                let done_br = e.b_placeholder();
                let neg_lbl = e.here();
                e.patch_b_cond(neg_br, neg_lbl, COND_LT);
                e.neg_r(X1, X1);
                e.cmp_imm12(X1, 64);
                e.lslv_r_r(X2, X0, X1);
                e.csel(X0, XZR, X2, COND_HS);
                let done_lbl = e.here();
                e.patch_b(done_br, done_lbl);
                e.str_u64(X0, X21, 0);
            }
            PRIM_LOAD8 => {
                self.emit_underflow_check(e, 1);
                e.ldr_u64(X0, X21, 0);
                e.ldrb(X0, X0, 0);
                e.str_u64(X0, X21, 0);
            }
            PRIM_LOAD32 => {
                self.emit_underflow_check(e, 1);
                e.ldr_u64(X0, X21, 0);
                e.ldr_u32(X0, X0, 0);
                e.str_u64(X0, X21, 0);
            }
            PRIM_LOAD64 => {
                self.emit_underflow_check(e, 1);
                e.ldr_u64(X0, X21, 0);
                e.ldr_u64(X0, X0, 0);
                e.str_u64(X0, X21, 0);
            }
            PRIM_STORE8 | PRIM_POKE => {
                self.emit_underflow_check(e, 2);
                e.ldr_u64_post(X0, X21, -8); // addr
                e.ldr_u64_post(X1, X21, -8); // val
                e.strb(X1, X0, 0);
                self.emit_store_guard(e, X0, 1, *ip);
            }
            PRIM_STORE32 => {
                self.emit_underflow_check(e, 2);
                e.ldr_u64_post(X0, X21, -8); // addr
                e.ldr_u64_post(X1, X21, -8); // val
                e.str_u32(X1, X0, 0);
                self.emit_store_guard(e, X0, 4, *ip);
            }
            PRIM_STORE64 => {
                self.emit_underflow_check(e, 2);
                e.ldr_u64_post(X0, X21, -8); // addr
                e.ldr_u64_post(X1, X21, -8); // val
                e.str_u64(X1, X0, 0);
                self.emit_store_guard(e, X0, 8, *ip);
            }
            PRIM_CTX => {
                e.str_u64(X21, X20, offset_of!(VmCtx, sp));
                e.str_u64(X22, X20, offset_of!(VmCtx, rp));
                e.str_u64_pre(X20, X21, 8);
            }
            PRIM_DUP => {
                self.emit_underflow_check(e, 1);
                e.ldr_u64(X0, X21, 0);
                e.str_u64_pre(X0, X21, 8);
            }
            PRIM_SWAP => {
                self.emit_underflow_check(e, 2);
                e.ldr_u64(X1, X21, 0);
                e.ldur_u64(X0, X21, -8);
                e.stur_u64(X1, X21, -8);
                e.str_u64(X0, X21, 0);
            }
            PRIM_DROP => {
                self.emit_underflow_check(e, 1);
                e.sub_imm12(X21, X21, 8);
            }
            PRIM_OVER => {
                self.emit_underflow_check(e, 2);
                e.ldur_u64(X0, X21, -8);
                e.str_u64_pre(X0, X21, 8);
            }
            PRIM_REG_GET => {
                let idx_addr = *ip;
                let idx = unsafe { *(idx_addr as *const u8) } & REG_INDEX_MASK;
                marked_addrs.push(idx_addr);
                *ip += 1;
                if is_hw_pinned_reg(idx) {
                    e.str_u64_pre(HW_REGS[idx as usize], X21, 8);
                } else {
                    e.ldr_u64(X0, X20, reg_ctx_offset(idx) as usize);
                    e.str_u64_pre(X0, X21, 8);
                }
            }
            PRIM_REG_PUT => {
                let idx_addr = *ip;
                let idx = unsafe { *(idx_addr as *const u8) } & REG_INDEX_MASK;
                marked_addrs.push(idx_addr);
                *ip += 1;
                self.emit_underflow_check(e, 1);
                if is_hw_pinned_reg(idx) {
                    e.ldr_u64_post(HW_REGS[idx as usize], X21, -8);
                } else {
                    e.ldr_u64_post(X0, X21, -8);
                    e.str_u64(X0, X20, reg_ctx_offset(idx) as usize);
                }
            }
            _ => {}
        }
    }

    fn emit_inlined_leaf(
        &self,
        vm: &Vm,
        e: &mut Emitter,
        callee_ip: u64,
        caller_resume_ip: u64,
        marked_addrs: &mut Vec<u64>,
    ) {
        let mut cip = callee_ip;
        loop {
            let op_ip = cip;
            let op = unsafe { *(op_ip as *const u8) };
            marked_addrs.push(op_ip);
            cip += 1;
            let ent = vm.ctx.ivt[op as usize];
            if ent == PRIM_RET {
                break;
            }
            if ent >= PRIM_LIMIT {
                if let Some(idiom) = self.recognize_std_idiom(vm, ent, marked_addrs) {
                    match idiom {
                        StdIdiom::Add => {
                            self.emit_underflow_check(e, 2);
                            e.ldr_u64_post(X1, X21, -8);
                            e.ldr_u64(X0, X21, 0);
                            e.add_r_r(X0, X0, X1);
                            e.str_u64(X0, X21, 0);
                            continue;
                        }
                        StdIdiom::Lit64 => {
                            let val = unsafe { (cip as *const u64).read_unaligned() };
                            for k in 0..8u64 { marked_addrs.push(cip + k); }
                            cip += 8;
                            e.mov_r_u64(X0, val);
                            e.str_u64_pre(X0, X21, 8);
                            continue;
                        }
                        _ => {}
                    }
                }
                self.emit_inlined_leaf(vm, e, ent, caller_resume_ip, marked_addrs);
                continue;
            }
            self.emit_primitive(e, ent, &mut cip, marked_addrs);
        }
    }

    /// Emit patchable direct branch to `target_ip` (1 instruction `b` after first execution).
    fn emit_direct_or_patch_branch(&self, e: &mut Emitter, target_ip: u64) {
        if let Some(&target_off) = self.blocks.get(&target_ip) {
            e.b_to(target_off);
        } else {
            let patch_site = e.here();
            let skip = e.b_placeholder();
            let stub = e.here();
            e.patch_b(skip, stub);
            e.mov_r_u64(X9, target_ip);
            e.str_u64(X9, X19, offset_of!(JitRuntime, exit_ip));
            e.mov_r_u64(X9, patch_site as u64);
            e.str_u64(X9, X19, offset_of!(JitRuntime, patch_site_off));
            e.mov_r_u64(X9, EXIT_PATCH_CALL);
            e.str_u64(X9, X19, offset_of!(JitRuntime, exit_reason));
            e.b_to(self.tramp_epilogue_off);
        }
    }

    fn emit_exit_continue(&self, e: &mut Emitter, next_ip: u64) {
        e.mov_r_u64(X9, next_ip);
        e.str_u64(X9, X19, offset_of!(JitRuntime, exit_ip));
        e.mov_r_u64(X9, EXIT_CONTINUE);
        e.str_u64(X9, X19, offset_of!(JitRuntime, exit_reason));
        e.b_to(self.tramp_epilogue_off);
    }

    fn compile_block(&mut self, vm: &Vm, start_ip: u64) -> usize {
        // If executing code from heap for the first time, flush previously compiled code-arena
        // blocks so all future blocks include the heap SMC store guard.
        if start_ip >= self.heap_base
            && start_ip < self.heap_base + (self.heap_size as u64)
            && self.rt.heap_has_code == 0
        {
            self.flush_all();
            self.rt.heap_has_code = 1;
        }
        // Reserve generous space check; if near capacity, flush and restart cleanly.
        if self.exec_pos + 65536 > self.exec_cap {
            self.flush_all();
        }

        jit_write_enable();
        let block_off = self.exec_pos;
        let mut e = Emitter::new(self.exec_buf, self.exec_cap, block_off);

        let mut ip = start_ip;
        let mut ops = 0usize;
        let mut terminated = false;
        let mut marked_addrs: Vec<u64> = Vec::new();

        while ops < MAX_BLOCK_OPS {
            let op_ip = ip;
            let op = unsafe { *(op_ip as *const u8) };
            marked_addrs.push(op_ip);
            ip += 1;
            let entry = vm.ctx.ivt[op as usize];
            ops += 1;

            if entry >= PRIM_LIMIT {
                // Fast-path recognize core `std.var` hooked idioms (`+`, `<`, `L`, `G`, `Z`, `?`, `S`)!
                if let Some(idiom) = self.recognize_std_idiom(vm, entry, &mut marked_addrs) {
                    match idiom {
                        StdIdiom::Add => {
                            self.emit_underflow_check(&mut e, 2);
                            e.ldr_u64_post(X1, X21, -8);
                            e.ldr_u64(X0, X21, 0);
                            e.add_r_r(X0, X0, X1);
                            e.str_u64(X0, X21, 0);
                            continue;
                        }
                        StdIdiom::Shl => {
                            self.emit_underflow_check(&mut e, 2);
                            e.ldr_u64_post(X1, X21, -8); // n
                            e.ldr_u64(X0, X21, 0); // a
                            // std_shl executes `eval_shift(a, 0 - n)`
                            e.neg_r(X1, X1);
                            e.cmp_imm12(X1, 0);
                            let neg_br = e.b_cond_placeholder(COND_LT);
                            e.mov_r_u64(X2, 63);
                            e.cmp_imm12(X1, 63);
                            e.csel(X1, X2, X1, COND_GT);
                            e.asrv_r_r(X0, X0, X1);
                            let done_br = e.b_placeholder();
                            let neg_lbl = e.here();
                            e.patch_b_cond(neg_br, neg_lbl, COND_LT);
                            e.neg_r(X1, X1);
                            e.cmp_imm12(X1, 64);
                            e.lslv_r_r(X2, X0, X1);
                            e.csel(X0, XZR, X2, COND_HS);
                            let done_lbl = e.here();
                            e.patch_b(done_br, done_lbl);
                            e.str_u64(X0, X21, 0);
                            continue;
                        }
                        StdIdiom::Lit64 => {
                            let val = unsafe { (ip as *const u64).read_unaligned() };
                            for k in 0..8u64 { marked_addrs.push(ip + k); }
                            ip += 8;
                            e.mov_r_u64(X0, val);
                            e.str_u64_pre(X0, X21, 8);
                            continue;
                        }
                        StdIdiom::StrLit => {
                            let len = unsafe { *(ip as *const u8) } as u64;
                            marked_addrs.push(ip);
                            let str_ptr = ip + 1;
                            ip = str_ptr + len;
                            e.mov_r_u64(X0, str_ptr);
                            e.str_u64_pre(X0, X21, 8);
                            e.mov_r_u64(X0, len);
                            e.str_u64_pre(X0, X21, 8);
                            continue;
                        }
                        StdIdiom::FarJmp => {
                            let rel = unsafe { (ip as *const i64).read_unaligned() };
                            for k in 0..8u64 { marked_addrs.push(ip + k); }
                            let target_ip = (ip + 8).wrapping_add(rel as u64);
                            self.emit_direct_or_patch_branch(&mut e, target_ip);
                            terminated = true;
                            break;
                        }
                        StdIdiom::FarCall => {
                            let rel = unsafe { (ip as *const i64).read_unaligned() };
                            for k in 0..8u64 { marked_addrs.push(ip + k); }
                            let ret_ip = ip + 8;
                            let target_ip = ret_ip.wrapping_add(rel as u64);
                            if self.can_inline_leaf(vm, target_ip, 0) {
                                self.emit_inlined_leaf(vm, &mut e, target_ip, ret_ip, &mut marked_addrs);
                                ip = ret_ip;
                                continue;
                            }
                            e.mov_r_u64(X9, ret_ip);
                            e.str_u64_pre(X9, X22, 8);
                            self.emit_direct_or_patch_branch(&mut e, target_ip);
                            terminated = true;
                            break;
                        }
                        StdIdiom::SkipIf => {
                            // `? <len>`: pop mask; if mask == 0 -> ip+1; if mask == -1 -> ip+1+len; else general!
                            let len_addr = ip;
                            let orig_len = unsafe { *(len_addr as *const u8) } as u64;
                            marked_addrs.push(len_addr);
                            let fallthrough_ip = ip + 1;
                            let skip_ip = fallthrough_ip + orig_len;

                            self.emit_underflow_check(&mut e, 1);
                            e.ldr_u64_post(X0, X21, -8); // mask
                            // Fast path 1: mask == 0 -> fallthrough
                            let not_zero = e.cbz_placeholder(X0);
                            // Check mask == -1 (all-ones -> skip orig_len)
                            e.mov_r_i64(X1, -1);
                            e.cmp_r_r(X0, X1);
                            let not_neg1 = e.b_cond_placeholder(COND_NE);
                            self.emit_direct_or_patch_branch(&mut e, skip_ip);

                            let ft_lbl = e.here();
                            e.patch_cbz(not_zero, ft_lbl, X0);
                            self.emit_direct_or_patch_branch(&mut e, fallthrough_ip);

                            // General mask fallback: target = fallthrough_ip + (mask & orig_len)
                            let gen_lbl = e.here();
                            e.patch_b_cond(not_neg1, gen_lbl, COND_NE);
                            e.mov_r_u64(X1, orig_len);
                            e.and_r_r(X0, X0, X1);
                            e.mov_r_u64(X1, fallthrough_ip);
                            e.add_r_r(X9, X1, X0);
                            self.emit_ret_cache_dispatch(&mut e, X9);
                            terminated = true;
                            break;
                        }
                    }
                }
                // Inline small pure leaf words (hp, gp, mp, ld16, etc.)!
                if self.can_inline_leaf(vm, entry, 0) {
                    self.emit_inlined_leaf(vm, &mut e, entry, ip, &mut marked_addrs);
                    continue;
                }
                // Hooked user opcode call: push return IP `ip`, jump to `entry` (patchable direct `b`!)
                e.mov_r_u64(X9, ip);
                e.str_u64_pre(X9, X22, 8);
                self.emit_direct_or_patch_branch(&mut e, entry);
                terminated = true;
                break;
            }

            match entry {
                PRIM_NOP | PRIM_LIT8 | PRIM_SUB | PRIM_XOR | PRIM_AND | PRIM_MUL
                | PRIM_UDIVMOD | PRIM_SHIFT | PRIM_LOAD8 | PRIM_LOAD32 | PRIM_LOAD64
                | PRIM_STORE8 | PRIM_POKE | PRIM_STORE32 | PRIM_STORE64 | PRIM_CTX | PRIM_DUP
                | PRIM_SWAP | PRIM_DROP | PRIM_OVER | PRIM_REG_GET | PRIM_REG_PUT => {
                    self.emit_primitive(&mut e, entry, &mut ip, &mut marked_addrs);
                }
                PRIM_HERE => {
                    e.mov_r_u64(X0, ip);
                    e.str_u64_pre(X0, X21, 8);
                }
                PRIM_MUTATE => {
                    // ( val off -- ) -> *(ip + off) = val as u8
                    self.emit_underflow_check(&mut e, 2);
                    e.ldr_u64_post(X0, X21, -8); // off (isize)
                    e.ldr_u64_post(X1, X21, -8); // val
                    e.mov_r_u64(X2, ip);
                    e.add_r_r(X0, X2, X0); // write_addr = ip + off
                    e.strb(X1, X0, 0);
                    // Inline ultra-fast code_bitmap check (0 helper calls on operand-live mutations!)
                    e.ldr_u64(X9, X19, offset_of!(JitRuntime, code_arena_base));
                    e.sub_r_r(X10, X0, X9);
                    e.ldr_u64(X11, X19, offset_of!(JitRuntime, code_arena_size));
                    e.cmp_r_r(X10, X11);
                    let not_code = e.b_cond_placeholder(COND_HS);
                    e.ldr_u64(X11, X19, offset_of!(JitRuntime, code_bitmap));
                    e.ldrb_reg(X12, X11, X10);
                    let ok_code = e.cbz_placeholder(X12);
                    // Opcode byte was mutated -> invalidate!
                    e.mov_r_u64(X9, EXIT_INVALIDATE);
                    e.str_u64(X9, X19, offset_of!(JitRuntime, exit_reason));
                    e.mov_r_u64(X9, ip);
                    e.str_u64(X9, X19, offset_of!(JitRuntime, exit_ip));
                    e.b_to(self.tramp_epilogue_off);

                    let slow_lbl = e.here();
                    e.patch_b_cond(not_code, slow_lbl, COND_HS);
                    // Outside code_arena (e.g. heap code or IVT) -> full check
                    self.emit_store_guard(&mut e, X0, 1, ip);

                    let done = e.here();
                    e.patch_cbz(ok_code, done, X12);
                }
                PRIM_VIRAL => {
                    // ( src dst len key -- )
                    self.emit_underflow_check(&mut e, 4);
                    e.ldr_u64_post(X4, X21, -8); // key
                    e.ldr_u64_post(X3, X21, -8); // len
                    e.ldr_u64_post(X2, X21, -8); // dst
                    e.ldr_u64_post(X1, X21, -8); // src
                    e.mov_r_r(X0, X19); // rt
                    e.ldr_u64(X9, X19, offset_of!(JitRuntime, helper_viral));
                    e.blr(X9);
                    let ok = e.cbz_placeholder(X0);
                    e.mov_r_u64(X9, ip);
                    e.str_u64(X9, X19, offset_of!(JitRuntime, exit_ip));
                    e.b_to(self.tramp_epilogue_off);
                    let done = e.here();
                    e.patch_cbz(ok, done, X0);
                }
                PRIM_JUMP => {
                    // Operand-live: DO NOT mark `ip` in opcode bitmap; read signed i8 displacement live!
                    // Emit TAGE-friendly direct 2-way branches for `rel == 0` and `rel == orig_rel`,
                    // falling back to `ret_cache` only if mutated to a third displacement.
                    let rel_addr = ip;
                    let next_ip = ip + 1;
                    let orig_rel = unsafe { *(rel_addr as *const i8) } as i64;
                    let target_zero = next_ip;
                    let target_taken = next_ip.wrapping_add(orig_rel as u64);

                    e.mov_r_u64(X9, rel_addr);
                    e.ldrsb_x(X9, X9, 0);

                    if orig_rel == 0 {
                        let not_zero = e.b_cond_placeholder(COND_NE); // overwritten below with cbnz? Use cmp+b.ne
                        // Actually cmp x9, #0 + b.ne
                        e.pos = not_zero;
                        e.cmp_imm12(X9, 0);
                        let br_nz = e.b_cond_placeholder(COND_NE);
                        self.emit_direct_or_patch_branch(&mut e, target_zero);
                        let slow = e.here();
                        e.patch_b_cond(br_nz, slow, COND_NE);
                        e.mov_r_u64(X10, next_ip);
                        e.add_r_r(X9, X10, X9);
                        self.emit_ret_cache_dispatch(&mut e, X9);
                    } else {
                        // Fast path 1: rel == orig_rel (100% taken for static `j`, or branch-taken of `if`/`while`)
                        e.mov_r_i64(X10, orig_rel);
                        e.cmp_r_r(X9, X10);
                        let not_taken = e.b_cond_placeholder(COND_NE);
                        self.emit_direct_or_patch_branch(&mut e, target_taken);

                        // Fast path 2: rel == 0 (fallthrough of `if`/`while`/`until`)
                        let chk_zero = e.here();
                        e.patch_b_cond(not_taken, chk_zero, COND_NE);
                        e.cmp_imm12(X9, 0);
                        let not_zero = e.b_cond_placeholder(COND_NE);
                        self.emit_direct_or_patch_branch(&mut e, target_zero);

                        // Fallback: dynamic displacement -> ret_cache
                        let slow = e.here();
                        e.patch_b_cond(not_zero, slow, COND_NE);
                        e.mov_r_u64(X10, next_ip);
                        e.add_r_r(X9, X10, X9);
                        self.emit_ret_cache_dispatch(&mut e, X9);
                    }
                    terminated = true;
                    break;
                }
                PRIM_RET => {
                    // if rp < rstack_base -> EXIT_RETURNED
                    e.ldr_u64(X9, X19, offset_of!(JitRuntime, rstack_base));
                    e.cmp_r_r(X22, X9);
                    let non_empty = e.b_cond_placeholder(COND_HS);
                    e.b_to(self.returned_stub_off);
                    let pop_lbl = e.here();
                    e.patch_b_cond(non_empty, pop_lbl, COND_HS);
                    e.ldr_u64_post(X9, X22, -8);
                    self.emit_ret_cache_dispatch(&mut e, X9);
                    terminated = true;
                    break;
                }
                PRIM_TO_R => {
                    self.emit_underflow_check(&mut e, 1);
                    e.ldr_u64_post(X0, X21, -8);
                    e.str_u64_pre(X0, X22, 8);
                }
                PRIM_FROM_R => {
                    e.ldr_u64(X9, X19, offset_of!(JitRuntime, rstack_base));
                    e.cmp_r_r(X22, X9);
                    let ok = e.b_cond_placeholder(COND_HS);
                    e.b_to(self.underflow_stub_off);
                    let pop_lbl = e.here();
                    e.patch_b_cond(ok, pop_lbl, COND_HS);
                    e.ldr_u64_post(X0, X22, -8);
                    e.str_u64_pre(X0, X21, 8);
                }
                PRIM_HOOK => {
                    // ( target op_byte -- )
                    self.emit_underflow_check(&mut e, 2);
                    e.ldr_u64_post(X0, X21, -8); // op_byte
                    e.ldr_u64_post(X1, X21, -8); // target
                    e.mov_r_u64(X9, 0xFF);
                    e.and_r_r(X0, X0, X9);
                    e.lsl_imm(X0, X0, 3); // * 8
                    e.ldr_u64(X9, X19, offset_of!(JitRuntime, ivt_start));
                    e.add_r_r(X9, X9, X0);
                    e.str_u64(X1, X9, 0);
                    // IVT modified -> invalidate compiled blocks and continue at `ip`
                    e.mov_r_u64(X9, EXIT_INVALIDATE);
                    e.str_u64(X9, X19, offset_of!(JitRuntime, exit_reason));
                    e.mov_r_u64(X9, ip);
                    e.str_u64(X9, X19, offset_of!(JitRuntime, exit_ip));
                    e.b_to(self.tramp_epilogue_off);
                    terminated = true;
                    break;
                }
                PRIM_SYS => {
                    self.emit_underflow_check(&mut e, 1);
                    e.ldr_u64_post(X2, X21, -8); // id
                    e.str_u64(X21, X20, offset_of!(VmCtx, sp));
                    e.str_u64(X22, X20, offset_of!(VmCtx, rp));
                    e.mov_r_r(X0, X20); // ctx
                    e.mov_r_r(X1, X19); // rt
                    e.ldr_u64(X9, X19, offset_of!(JitRuntime, helper_sys));
                    e.blr(X9);
                    e.ldr_u64(X21, X20, offset_of!(VmCtx, sp));
                    e.ldr_u64(X22, X20, offset_of!(VmCtx, rp));
                    let ok = e.cbz_placeholder(X0);
                    e.b_to(self.tramp_epilogue_off);
                    let done = e.here();
                    e.patch_cbz(ok, done, X0);
                }
                PRIM_VEC => {
                    // ( a b dst len op -- )
                    self.emit_underflow_check(&mut e, 5);
                    e.ldr_u64_post(X4, X21, -8); // op
                    e.ldr_u64_post(X3, X21, -8); // len
                    e.ldr_u64_post(X2, X21, -8); // dst
                    e.ldr_u64_post(X1, X21, -8); // b
                    e.ldr_u64_post(X0, X21, -8); // a
                    e.ldr_u64(X9, X19, offset_of!(JitRuntime, helper_vec));
                    e.blr(X9);
                }
                _ => {}
            }
        }

        if !terminated {
            self.emit_exit_continue(&mut e, ip);
        }

        let end_off = e.here();
        self.exec_pos = end_off;
        jit_icache_invalidate(unsafe { self.exec_buf.add(block_off) }, end_off - block_off);
        jit_exec_enable();

        for addr in marked_addrs {
            self.mark_opcode_byte(addr);
        }
        self.blocks.insert(start_ip, block_off);
        self.insert_ret_cache(start_ip, block_off);
        self.compilations += 1;
        block_off
    }

    pub fn run(&mut self, vm: &mut Vm, entry: *mut u8) -> HaltReason {
        let mut ip = entry as u64;
        let tramp: extern "C" fn(*mut VmCtx, *mut JitRuntime, *const u8) =
            unsafe { std::mem::transmute(self.exec_buf.add(self.tramp_entry_off)) };

        loop {
            let block_off = if let Some(&off) = self.blocks.get(&ip) {
                self.insert_ret_cache(ip, off);
                off
            } else {
                self.compile_block(vm, ip)
            };

            self.rt.exit_reason = EXIT_CONTINUE;
            let ctx_ptr = vm.ctx_ptr();
            let rt_ptr: *mut JitRuntime = &mut *self.rt;
            let block_ptr = unsafe { self.exec_buf.add(block_off) };
            tramp(ctx_ptr, rt_ptr, block_ptr);

            match self.rt.exit_reason {
                EXIT_CONTINUE => {
                    self.exit_continue_count += 1;
                    ip = self.rt.exit_ip;
                }
                EXIT_PATCH_CALL => {
                    self.exit_patch_static_count += 1;
                    let target_ip = self.rt.exit_ip;
                    let patch_site = self.rt.patch_site_off as usize;
                    let target_off = if let Some(&off) = self.blocks.get(&target_ip) {
                        off
                    } else {
                        self.compile_block(vm, target_ip)
                    };
                    // Patch `b` at `patch_site` only if buffer wasn't flushed during compile_block
                    if patch_site < self.exec_pos {
                        jit_write_enable();
                        let rel = (target_off as isize) - (patch_site as isize);
                        let insn = 0x1400_0000 | (((rel >> 2) as u32) & 0x03FF_FFFF);
                        unsafe {
                            (self.exec_buf.add(patch_site) as *mut u32).write(insn);
                        }
                        jit_icache_invalidate(unsafe { self.exec_buf.add(patch_site) }, 4);
                        jit_exec_enable();
                    }
                    ip = target_ip;
                }
                EXIT_INVALIDATE => {
                    self.invalidations += 1;
                    ip = self.rt.exit_ip;
                    self.flush_all();
                }
                EXIT_RETURNED => {
                    return HaltReason::Returned(vm.top_data());
                }
                EXIT_EXITED => {
                    return HaltReason::Exited(self.rt.exit_code as i32);
                }
                EXIT_UNDERFLOW => {
                    return HaltReason::StackUnderflow;
                }
                _ => {
                    return HaltReason::Returned(vm.top_data());
                }
            }
        }
    }

    pub fn print_profile_report(
        &self,
        _code_base: u64,
        _symbols: &[(usize, String)],
        _top_n: usize,
    ) {
        eprintln!(
            "AArch64 JIT summary: compilations={}, invalidations={}, exit_continue={}",
            self.compilations, self.invalidations, self.exit_continue_count
        );
    }
}
