use std::collections::{HashMap, HashSet};
use std::mem::offset_of;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;

use crate::sys::{TrapOutcome, alloc_rw, alloc_rwx, dispatch_trap, free_rw};
use crate::vec_ops::{VEC_F64_ADD_RELU_FUSED, exec_vec_op};
use crate::vm::{
    HaltReason, PRIM_AND, PRIM_CTX, PRIM_DROP, PRIM_DUP, PRIM_FROM_R, PRIM_HERE, PRIM_HOOK,
    PRIM_JUMP, PRIM_LIMIT, PRIM_LIT8, PRIM_LOAD8, PRIM_LOAD32, PRIM_LOAD64, PRIM_MUL, PRIM_MUTATE,
    PRIM_NOP, PRIM_OVER, PRIM_POKE, PRIM_REG_GET, PRIM_REG_PUT, PRIM_RET, PRIM_SHIFT, PRIM_STORE8,
    PRIM_STORE32, PRIM_STORE64, PRIM_SUB, PRIM_SWAP, PRIM_SYS, PRIM_TO_R, PRIM_UDIVMOD, PRIM_VEC,
    PRIM_VIRAL, PRIM_XOR, REG_INDEX_MASK, Vm, VmCtx, viral_copy_xor,
};
use variant_core::{
    VEC_F32_ADD, VEC_F32_AXPY, VEC_F32_DOT, VEC_F32_MAX, VEC_F32_MUL, VEC_F32_RELU, VEC_F32_SCALE,
    VEC_F32_SUM, VEC_F64_ADD, VEC_F64_AXPY, VEC_F64_DOT, VEC_F64_MAX, VEC_F64_MUL, VEC_F64_RELU,
    VEC_F64_SCALE, VEC_F64_SUM,
};
use variant_core::guard::{
    MAX_HOIST_SPAN, StoreKind, VMCTX_REGS_OFFSET, VMCTX_SIZE, after_fast_call_tos_in_rbp,
    can_compile_fast_block, is_guard_free_heap_store, is_hw_pinned_reg, reg_ctx_offset,
    store_requires_smc_guard,
};

const RET_CACHE_SIZE: usize = 4096;
const RET_CACHE_MASK: u32 = (RET_CACHE_SIZE - 1) as u32;
const EXEC_BUF_SIZE: usize = 4 * 1024 * 1024; // 4 MiB RWX JIT code buffer
const MAX_BLOCK_OPS: usize = 256;

const EXIT_CONTINUE: u64 = 0;
const EXIT_RETURNED: u64 = 1;
const EXIT_EXITED: u64 = 2;
const EXIT_UNDERFLOW: u64 = 3;
const EXIT_INVALIDATE: u64 = 4;
const EXIT_PATCH_J: u64 = 5;
const EXIT_PATCH_JMP_STATIC: u64 = 6;

const MAX_PROF_SLOTS: usize = 4096;
const SLOT_RUNTIME: u32 = 0;
const SLOT_HELPER_VIRAL: u32 = 1;
const SLOT_HELPER_SYS: u32 = 2;
const FIRST_BLOCK_SLOT: u32 = 3;

// x86-64 register indices
const RAX: u8 = 0;
const RCX: u8 = 1;
const RDX: u8 = 2;
const RBX: u8 = 3; // rt: *mut JitRuntime
const RSP: u8 = 4;
const RBP: u8 = 5; // Basic-block local TOS cache when tos_in_rbp == true
const RSI: u8 = 6;
const RDI: u8 = 7;
const R8: u8 = 8; // Globally hardware-pinned VM register r0
const R9: u8 = 9; // Globally hardware-pinned VM register r1
const R10: u8 = 10; // Globally hardware-pinned VM register r2
const R11: u8 = 11; // Globally hardware-pinned VM register r3
const R12: u8 = 12; // ctx: *mut VmCtx
const R13: u8 = 13; // sp: *mut u64 (top occupied word)
const R14: u8 = 14; // rp: *mut u64 (top occupied word)
const R15: u8 = 15; // ctx.heap_base (hot callee-saved register!)

const HW_REGS: [u8; 4] = [R8, R9, R10, R11];

fn emit_spill_hw_regs(e: &mut Emitter) {
    let base = VMCTX_REGS_OFFSET as i32;
    e.mov_mem_r64(R12, base, R8);
    e.mov_mem_r64(R12, base + 8, R9);
    e.mov_mem_r64(R12, base + 16, R10);
    e.mov_mem_r64(R12, base + 24, R11);
}

fn emit_reload_hw_regs(e: &mut Emitter) {
    let base = VMCTX_REGS_OFFSET as i32;
    e.mov_r64_mem(R8, R12, base);
    e.mov_r64_mem(R9, R12, base + 8);
    e.mov_r64_mem(R10, R12, base + 16);
    e.mov_r64_mem(R11, R12, base + 24);
}

fn emit_reg_load_to(e: &mut Emitter, dst: u8, idx: u8) {
    let i = idx & REG_INDEX_MASK;
    if is_hw_pinned_reg(i) {
        let src = HW_REGS[i as usize];
        if dst != src {
            e.mov_r64_r64(dst, src);
        }
    } else {
        e.mov_r64_mem(dst, R12, reg_ctx_offset(i) as i32);
    }
}

fn emit_reg_store_from(e: &mut Emitter, idx: u8, src: u8) {
    let i = idx & REG_INDEX_MASK;
    if is_hw_pinned_reg(i) {
        let dst = HW_REGS[i as usize];
        if dst != src {
            e.mov_r64_r64(dst, src);
        }
    } else {
        e.mov_mem_r64(R12, reg_ctx_offset(i) as i32, src);
    }
}

fn emit_reg_add_imm8(e: &mut Emitter, idx: u8, imm: i8) {
    let i = idx & REG_INDEX_MASK;
    if is_hw_pinned_reg(i) {
        e.add_r64_imm8(HW_REGS[i as usize], imm);
    } else {
        e.add_mem_imm8(R12, reg_ctx_offset(i) as i32, imm);
    }
}

fn emit_reg_sub_imm8(e: &mut Emitter, idx: u8, imm: i8) {
    let i = idx & REG_INDEX_MASK;
    if is_hw_pinned_reg(i) {
        e.sub_r64_imm8(HW_REGS[i as usize], imm);
    } else {
        e.sub_mem_imm8(R12, reg_ctx_offset(i) as i32, imm);
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct RetCacheEntry {
    pub guest_ip: u64,
    pub native_ptr: u64,
}

#[repr(C)]
pub struct JitRuntime {
    pub ret_cache: [RetCacheEntry; RET_CACHE_SIZE], // offset 0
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
    pub exit_reason: u64,
    pub exit_ip: u64,
    pub exit_code: i64,
    pub exit_write_addr: u64,
    pub patch_site: u64,
    pub patch_rel: i64,
    pub helper_viral: u64,
    pub helper_sys: u64,
    pub helper_check_store: u64,
    pub helper_vec: u64,
    pub tramp_rsp: u64,
    pub current_slot: u64,
    pub viral_slow_calls: u64,
    pub sys_calls: u64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum VVal {
    Reg(u8),
    Const(i64),
}

enum LoopOp {
    PushConst(i64),
    PushLiveCnt,
    StoreLiveCnt,
    Add,
    Sub,
    Xor,
    And,
    Shift,
    Dup,
    Swap,
    Drop,
    Over,
    ExitIfNeg { target_ip: u64 },
    LoopIfNonNeg { jmp_rel_addr: u64, fallthrough_ip: u64 },
    BackEdge,
}

struct LoopPlan {
    ops: Vec<LoopOp>,
    mark_bytes: Vec<u64>,
    const_operands: Vec<u64>,
    cnt_addr: Option<u64>,
    need: usize,
}

/// Emit parallel register moves putting `vs[i]` into `targets[i]` safely (handles cycles via R11).
fn emit_reconcile_regs(e: &mut Emitter, vs: &[VVal], targets: &[u8]) {
    let n = targets.len();
    debug_assert_eq!(vs.len(), n);
    if n == 0 {
        return;
    }
    if n == 1 {
        match vs[0] {
            VVal::Reg(r) if r != targets[0] => e.mov_r64_r64(targets[0], r),
            VVal::Const(c) => e.mov_r64_imm64(targets[0], c as u64),
            _ => {}
        }
        return;
    }
    if n == 2 {
        match (vs[0], vs[1]) {
            (VVal::Reg(a), VVal::Reg(b)) if a == targets[1] && b == targets[0] => {
                // 2-cycle swap (e.g. Fibonacci `(b, a+b)` -> `(a, b)`): 3 zero-latency movs!
                e.mov_r64_r64(R11, a);
                e.mov_r64_r64(a, b);
                e.mov_r64_r64(b, R11);
                return;
            }
            (VVal::Reg(a), VVal::Reg(b)) if b == targets[0] && a != targets[0] => {
                // Move targets[1] first so we don't clobber b!
                e.mov_r64_r64(targets[1], b);
                e.mov_r64_r64(targets[0], a);
                return;
            }
            _ => {}
        }
    }
    // General cycle-safe parallel move for n <= 3: save colliding sources into temps first.
    let temps = [R11, R10, RAX];
    let mut srcs = vs.to_vec();
    for i in 0..n {
        if let VVal::Reg(r) = srcs[i] {
            if r != targets[i] && targets[..i].contains(&r) {
                // Already overwritten if we weren't careful — move all sources to temps first!
                for j in 0..n {
                    if let VVal::Reg(rj) = vs[j] {
                        e.mov_r64_r64(temps[j], rj);
                        srcs[j] = VVal::Reg(temps[j]);
                    }
                }
                break;
            }
        }
    }
    // Also check forward collision (if vs[j] == targets[i] for j > i)
    let mut has_collision = false;
    for i in 0..n {
        for j in (i + 1)..n {
            if srcs[j] == VVal::Reg(targets[i]) {
                has_collision = true;
            }
        }
    }
    if has_collision {
        for j in 0..n {
            if let VVal::Reg(rj) = srcs[j] {
                e.mov_r64_r64(temps[j], rj);
                srcs[j] = VVal::Reg(temps[j]);
            }
        }
    }
    for i in 0..n {
        match srcs[i] {
            VVal::Reg(r) if r != targets[i] => e.mov_r64_r64(targets[i], r),
            VVal::Const(c) => e.mov_r64_imm64(targets[i], c as u64),
            _ => {}
        }
    }
}

/// Out-of-line cold stubs emitted at the end of each basic block to keep hot paths
/// compact and straight-line in L1 instruction cache.
enum ColdStub {
    Underflow {
        j_patch: usize,
    },
    PatchJmp {
        j_patch: usize,
        patch_site: u64,
        target_ip: u64,
    },
    RetEmpty {
        j_patch: usize,
    },
    RetSlow {
        j_no_native: usize,
        j_mismatch: usize,
    },
}

/// Statically verified pure-return subroutine summary (never touches rstack `t`/`f`,
/// `%`, `~`, `k`, `q`, `v`, or external uncompiled blocks). Allows 1-instruction native
/// `call`/`ret` and optional `TOS`-in-`RBP` argument/return passing across calls.
#[derive(Clone, Copy)]
struct PureReturnInfo {
    min_in: isize,
    net_delta: isize,
    tos_in_rbp_in: bool,
    tos_in_rbp_out: bool,
    has_self_call: bool,
    bytecode_size: usize,
}

/// Per-basic-block abstract state for register TOS caching, coalesced underflow checks,
/// intra-block loop-header tracking, forward branch patching, and out-of-line cold stubs.
struct BlockState {
    tos_in_rbp: bool,
    known_depth: isize,
    cold: Vec<ColdStub>,
    /// Intra-block native entry offsets where `tos_in_rbp == true && known_depth >= 1`.
    rbp_entries: HashMap<u64, (usize, isize)>,
    /// Intra-block native entry offsets where `tos_in_rbp == false`.
    clean_entries: HashMap<u64, usize>,
    /// Intra-block forward conditional jump placeholders keyed by target guest IP.
    fwd_patches: HashMap<u64, Vec<usize>>,
    /// Pure-return fast-call mode (1-instruction native `ret`, no guest `r14` traffic).
    fast_ret: bool,
    /// Inline pure-return mode (jumps to `inline_ret_patches` instead of `ret`).
    inline_ret: bool,
    inline_depth: usize,
    inline_ret_patches: Vec<usize>,
    /// Pure-return `TOS`-in-`RBP` calling convention (`min_in >= 1 && net_delta == 0`).
    fast_tos_in_rbp: bool,
    /// Self-recursive fast entry guest IP and native address (when `fast_ret == true`).
    fast_self_ip: u64,
    fast_self_native: u64,
    /// Set whenever any inline trampoline-resume exit (`EXIT_CONTINUE`, `EXIT_PATCH_J`,
    /// `EXIT_INVALIDATE`, or `PRIM_SYS` exit) is emitted in this block body.
    has_tramp_exit: bool,
}

impl BlockState {
    fn new() -> Self {
        Self {
            tos_in_rbp: false,
            known_depth: 0,
            cold: Vec::new(),
            rbp_entries: HashMap::new(),
            clean_entries: HashMap::new(),
            fwd_patches: HashMap::new(),
            fast_ret: false,
            inline_ret: false,
            inline_depth: 0,
            inline_ret_patches: Vec::new(),
            fast_tos_in_rbp: false,
            fast_self_ip: 0,
            fast_self_native: 0,
            has_tramp_exit: false,
        }
    }

    #[inline]
    fn flush_tos(&mut self, e: &mut Emitter) {
        if self.tos_in_rbp {
            e.mov_mem_r64(R13, 0, RBP);
            self.tos_in_rbp = false;
        }
    }

    #[inline]
    fn load_tos(&mut self, e: &mut Emitter) {
        if !self.tos_in_rbp {
            e.mov_r64_mem(RBP, R13, 0);
            self.tos_in_rbp = true;
        }
    }
}

#[derive(Clone)]
struct ProfBlockInfo {
    guest_ip: u64,
    native_ptr: u64,
    native_size: usize,
    is_hot_loop: bool,
}

pub struct JitEngine {
    rt: Box<JitRuntime>,
    exec_buf: *mut u8,
    exec_cap: usize,
    exec_len: usize,
    trampoline_ptr: *const u8,
    epilogue_ptr: *const u8,
    trampoline_end: usize,
    code_bitmap_bytes: usize,
    heap_bitmap_bytes: usize,
    blocks: HashMap<u64, u64>,
    fast_blocks: HashMap<u64, (u64, PureReturnInfo)>,
    operand_addrs: HashSet<u64>,
    live_operands: HashSet<u64>,
    dirty_code_bitmap: Vec<usize>,
    dirty_heap_bitmap: Vec<usize>,
    dirty_ret_slots: Vec<usize>,
    heap_code_transitioned: bool,
    has_avx2_fma: bool,
    pub profile: bool,
    prof_hits: *mut u64,
    guest_to_slot: HashMap<u64, u32>,
    prof_blocks: Vec<ProfBlockInfo>,
    prof_samples: Vec<u64>,
    pub invalidations: u64,
    pub compilations: u64,
    pub hot_loops_compiled: u64,
    pub exit_continue_count: u64,
    pub exit_patch_j_count: u64,
    pub exit_patch_static_count: u64,
}

impl JitEngine {
    pub fn new(vm: &mut Vm) -> Self {
        let exec_buf = alloc_rwx(EXEC_BUF_SIZE);
        assert!(!exec_buf.is_null(), "RWX mmap allocation failed for JIT");

        let (code_base, code_size) = vm.code_arena_range();
        let heap_base = vm.ctx.heap_base;
        let heap_size = vm.ctx.heap_size as usize;

        let code_bitmap_bytes = (code_size + 7) / 8;
        let heap_bitmap_bytes = (heap_size + 7) / 8;
        let code_bitmap = alloc_rw(code_bitmap_bytes);
        let heap_bitmap = alloc_rw(heap_bitmap_bytes);
        let prof_hits = alloc_rw(MAX_PROF_SLOTS * std::mem::size_of::<u64>()) as *mut u64;
        assert!(!code_bitmap.is_null() && !heap_bitmap.is_null() && !prof_hits.is_null());

        let ctx_addr = vm.ctx_ptr() as u64;
        let dstack_empty = unsafe { vm.ctx.dstack_base.sub(1) } as u64;

        let rt = Box::new(JitRuntime {
            ret_cache: [RetCacheEntry {
                guest_ip: 0,
                native_ptr: 0,
            }; RET_CACHE_SIZE],
            code_arena_base: code_base as u64,
            code_arena_size: code_size as u64,
            code_bitmap,
            heap_base: heap_base as u64,
            heap_size: heap_size as u64,
            heap_bitmap,
            heap_has_code: 0,
            ivt_start: ctx_addr + 64,
            ivt_end: ctx_addr + 64 + 256 * 8,
            dstack_empty,
            exit_reason: 0,
            exit_ip: 0,
            exit_code: 0,
            exit_write_addr: 0,
            patch_site: 0,
            patch_rel: 0,
            helper_viral: jit_helper_viral as usize as u64,
            helper_sys: jit_helper_sys as usize as u64,
            helper_check_store: jit_helper_check_store as usize as u64,
            helper_vec: jit_helper_vec as usize as u64,
            tramp_rsp: 0,
            current_slot: SLOT_RUNTIME as u64,
            viral_slow_calls: 0,
            sys_calls: 0,
        });

        let mut engine = Self {
            rt,
            exec_buf,
            exec_cap: EXEC_BUF_SIZE,
            exec_len: 0,
            trampoline_ptr: std::ptr::null(),
            epilogue_ptr: std::ptr::null(),
            trampoline_end: 0,
            code_bitmap_bytes,
            heap_bitmap_bytes,
            blocks: HashMap::new(),
            fast_blocks: HashMap::new(),
            operand_addrs: HashSet::new(),
            live_operands: HashSet::new(),
            dirty_code_bitmap: Vec::new(),
            dirty_heap_bitmap: Vec::new(),
            dirty_ret_slots: Vec::new(),
            heap_code_transitioned: false,
            has_avx2_fma: std::is_x86_feature_detected!("avx2")
                && std::is_x86_feature_detected!("fma"),
            profile: false,
            prof_hits,
            guest_to_slot: HashMap::new(),
            prof_blocks: vec![
                ProfBlockInfo { guest_ip: 0, native_ptr: 0, native_size: 0, is_hot_loop: false };
                FIRST_BLOCK_SLOT as usize
            ],
            prof_samples: vec![0; MAX_PROF_SLOTS],
            invalidations: 0,
            compilations: 0,
            hot_loops_compiled: 0,
            exit_continue_count: 0,
            exit_patch_j_count: 0,
            exit_patch_static_count: 0,
        };
        engine.emit_trampoline_and_epilogue();
        engine
    }

    fn emit_trampoline_and_epilogue(&mut self) {
        let mut e = Emitter::new(self.exec_buf, self.exec_cap, 0);
        let trampoline_off = e.pos;
        // extern "C" fn(rdi=ctx, rsi=rt, rdx=target)
        e.push(RBX);
        e.push(RBP);
        e.push(R12);
        e.push(R13);
        e.push(R14);
        e.push(R15);
        e.sub_r64_imm8(RSP, 8); // align rsp to 16 bytes
        e.mov_r64_r64(R12, RDI);
        e.mov_r64_r64(RBX, RSI);
        e.mov_mem_r64(RBX, offset_of!(JitRuntime, tramp_rsp) as i32, RSP);
        e.mov_r64_mem(R14, R12, 0); // r14 = ctx.rp
        e.mov_r64_mem(R13, R12, 8); // r13 = ctx.sp
        e.mov_r64_mem(R15, R12, 40); // r15 = ctx.heap_base
        emit_reload_hw_regs(&mut e); // r8..r11 = ctx.regs[0..4]
        e.jmp_r64(RDX);

        let epilogue_off = e.pos;
        // Restore rsp to trampoline base (cleanly unwinds any native `call` frames on exit/invalidation!)
        e.mov_r64_mem(RSP, RBX, offset_of!(JitRuntime, tramp_rsp) as i32);
        emit_spill_hw_regs(&mut e); // ctx.regs[0..4] = r8..r11
        e.mov_mem_r64(R12, 0, R14);
        e.mov_mem_r64(R12, 8, R13);
        e.add_r64_imm8(RSP, 8);
        e.pop(R15);
        e.pop(R14);
        e.pop(R13);
        e.pop(R12);
        e.pop(RBP);
        e.pop(RBX);
        e.ret();

        while e.pos % 16 != 0 {
            e.u8(0x90);
        }

        self.trampoline_ptr = unsafe { self.exec_buf.add(trampoline_off) };
        self.epilogue_ptr = unsafe { self.exec_buf.add(epilogue_off) };
        self.trampoline_end = e.pos;
        self.exec_len = e.pos;
    }

    pub fn flush_all(&mut self) {
        self.invalidations += 1;
        self.exec_len = self.trampoline_end;
        self.blocks.clear();
        self.fast_blocks.clear();
        self.operand_addrs.clear();
        self.rt.heap_has_code = 0;
        for idx in self.dirty_ret_slots.drain(..) {
            self.rt.ret_cache[idx].guest_ip = 0;
            self.rt.ret_cache[idx].native_ptr = 0;
        }
        unsafe {
            for byte_idx in self.dirty_code_bitmap.drain(..) {
                *self.rt.code_bitmap.add(byte_idx) = 0;
            }
            for byte_idx in self.dirty_heap_bitmap.drain(..) {
                *self.rt.heap_bitmap.add(byte_idx) = 0;
            }
        }
    }

    /// Adaptive Operand-Live tracking:
    /// - If `addr` was previously mutated at runtime, returns `true` (compile as live memory load,
    ///   do NOT mark in opcode_bitmap so future mutations never invalidate).
    /// - Otherwise records `addr` as an operand byte, marks it in opcode_bitmap, and returns `false`
    ///   so the JIT bakes the byte as a fast direct x86-64 immediate!
    fn is_live_operand(&mut self, addr: u64) -> bool {
        self.operand_addrs.insert(addr);
        if self.live_operands.contains(&addr) {
            true
        } else {
            self.mark_opcode_byte(addr);
            false
        }
    }

    fn mark_opcode_byte(&mut self, guest_addr: u64) {
        if guest_addr >= self.rt.code_arena_base
            && guest_addr < self.rt.code_arena_base + self.rt.code_arena_size
        {
            let off = (guest_addr - self.rt.code_arena_base) as usize;
            let byte_idx = off >> 3;
            unsafe {
                let p = self.rt.code_bitmap.add(byte_idx);
                if *p == 0 {
                    self.dirty_code_bitmap.push(byte_idx);
                }
                *p |= 1u8 << (off & 7);
            }
        } else if guest_addr >= self.rt.heap_base
            && guest_addr < self.rt.heap_base + self.rt.heap_size
        {
            if self.rt.heap_has_code == 0 {
                self.rt.heap_has_code = 1;
                self.heap_code_transitioned = true;
            }
            let off = (guest_addr - self.rt.heap_base) as usize;
            let byte_idx = off >> 3;
            unsafe {
                let p = self.rt.heap_bitmap.add(byte_idx);
                if *p == 0 {
                    self.dirty_heap_bitmap.push(byte_idx);
                }
                *p |= 1u8 << (off & 7);
            }
        }
    }

    fn insert_ret_cache(&mut self, guest_ip: u64, native_ptr: u64) {
        let idx = (guest_ip as u32 & RET_CACHE_MASK) as usize;
        if self.rt.ret_cache[idx].guest_ip == 0 {
            self.dirty_ret_slots.push(idx);
        }
        self.rt.ret_cache[idx] = RetCacheEntry {
            guest_ip,
            native_ptr,
        };
    }

    fn alloc_prof_slot(&mut self, guest_ip: u64, native_ptr: u64, is_hot_loop: bool) -> u32 {
        if let Some(&slot) = self.guest_to_slot.get(&guest_ip) {
            let info = &mut self.prof_blocks[slot as usize];
            info.native_ptr = native_ptr;
            info.is_hot_loop = is_hot_loop;
            return slot;
        }
        let slot = self.prof_blocks.len() as u32;
        if (slot as usize) >= MAX_PROF_SLOTS {
            return SLOT_RUNTIME;
        }
        self.guest_to_slot.insert(guest_ip, slot);
        self.prof_blocks.push(ProfBlockInfo {
            guest_ip,
            native_ptr,
            native_size: 0,
            is_hot_loop,
        });
        slot
    }

    fn finish_prof_slot(&mut self, slot: u32, native_size: usize) {
        if let Some(info) = self.prof_blocks.get_mut(slot as usize) {
            info.native_size = native_size;
        }
    }

    /// Emit 3-instruction profiling prologue when `self.profile == true` (0 bytes when off).
    fn emit_prof_prologue(&self, e: &mut Emitter, slot: u32) {
        if !self.profile || slot == SLOT_RUNTIME {
            return;
        }
        e.mov_mem_imm32(RBX, offset_of!(JitRuntime, current_slot) as i32, slot as i32);
        let hit_ptr = unsafe { self.prof_hits.add(slot as usize) } as u64;
        e.mov_r64_imm64(RAX, hit_ptr);
        e.inc_mem_r64(RAX);
    }

    pub fn run(&mut self, vm: &mut Vm, entry: *mut u8) -> HaltReason {
        self.rt.dstack_empty = unsafe { vm.ctx.dstack_base.sub(1) } as u64;
        let ctx_ptr = vm.ctx_ptr();
        let trampoline: extern "C" fn(*mut VmCtx, *mut JitRuntime, *const u8) =
            unsafe { std::mem::transmute(self.trampoline_ptr) };

        // Optional 20 kHz statistical sampling thread when `--profile` is enabled
        let stop_flag = Arc::new(AtomicBool::new(false));
        let sampler_handle = if self.profile {
            let stop = Arc::clone(&stop_flag);
            let slot_addr = (&self.rt.current_slot as *const u64) as usize;
            Some(std::thread::spawn(move || {
                let mut counts = vec![0u64; MAX_PROF_SLOTS];
                let slot_atomic = unsafe { AtomicU64::from_ptr(slot_addr as *mut u64) };
                while !stop.load(Ordering::Relaxed) {
                    let s = slot_atomic.load(Ordering::Relaxed) as usize;
                    if s < MAX_PROF_SLOTS {
                        counts[s] += 1;
                    }
                    std::thread::sleep(Duration::from_micros(50));
                }
                counts
            }))
        } else {
            None
        };

        let mut guest_ip = entry as u64;
        let halt = loop {
            self.rt.current_slot = SLOT_RUNTIME as u64;
            let native_ptr = self.get_or_compile(vm, guest_ip);
            self.insert_ret_cache(guest_ip, native_ptr);
            self.rt.exit_reason = EXIT_CONTINUE;
            self.rt.exit_write_addr = 0;

            let rt_ptr: *mut JitRuntime = &mut *self.rt;
            trampoline(ctx_ptr, rt_ptr, native_ptr as *const u8);
            self.rt.current_slot = SLOT_RUNTIME as u64;

            match self.rt.exit_reason {
                EXIT_RETURNED => break HaltReason::Returned(vm.top_data()),
                EXIT_EXITED => break HaltReason::Exited(self.rt.exit_code as i32),
                EXIT_UNDERFLOW => break HaltReason::StackUnderflow,
                EXIT_CONTINUE => {
                    self.exit_continue_count += 1;
                    guest_ip = self.rt.exit_ip;
                }
                EXIT_PATCH_J => {
                    self.exit_patch_j_count += 1;
                    guest_ip = self.rt.exit_ip;
                    let patch_site = self.rt.patch_site;
                    let patch_rel = self.rt.patch_rel as i32;
                    let prev_inv = self.invalidations;
                    let target_native = self.get_or_compile(vm, guest_ip);
                    self.insert_ret_cache(guest_ip, target_native);
                    if self.invalidations == prev_inv {
                        self.patch_j_slot(patch_site, patch_rel, target_native);
                    }
                }
                EXIT_PATCH_JMP_STATIC => {
                    self.exit_patch_static_count += 1;
                    guest_ip = self.rt.exit_ip;
                    let patch_site = self.rt.patch_site;
                    let prev_inv = self.invalidations;
                    let target_native = self.get_or_compile(vm, guest_ip);
                    self.insert_ret_cache(guest_ip, target_native);
                    if self.invalidations == prev_inv {
                        unsafe {
                            let p = patch_site as *mut u8;
                            let next_rip = patch_site + 5;
                            let disp = (target_native as i64 - next_rip as i64) as i32;
                            (p.add(1) as *mut i32).write_unaligned(disp);
                        }
                    }
                }
                EXIT_INVALIDATE => {
                    guest_ip = self.rt.exit_ip;
                    let waddr = self.rt.exit_write_addr;
                    if waddr != 0 && self.operand_addrs.contains(&waddr) {
                        self.live_operands.insert(waddr);
                    }
                    self.flush_all();
                }
                _ => break HaltReason::Returned(vm.top_data()),
            }
        };

        if let Some(handle) = sampler_handle {
            stop_flag.store(true, Ordering::Relaxed);
            if let Ok(counts) = handle.join() {
                for (dst, src) in self.prof_samples.iter_mut().zip(counts.iter()) {
                    *dst += *src;
                }
            }
        }
        halt
    }

    fn patch_j_slot(&self, patch_site: u64, rel: i32, target_native: u64) {
        // Layout at patch_site:
        //   [+0..+5]: cmp eax, imm32  (0x3D imm32)      -> imm32 at +1
        //   [+5..+11]: je rel32       (0x0F 0x84 rel32) -> rel32 at +7 (relative to +11)
        unsafe {
            let p = patch_site as *mut u8;
            (p.add(1) as *mut i32).write_unaligned(rel);
            let next_rip = patch_site + 11;
            let disp = (target_native as i64 - next_rip as i64) as i32;
            (p.add(7) as *mut i32).write_unaligned(disp);
        }
    }

    fn get_or_compile(&mut self, vm: &Vm, start_ip: u64) -> u64 {
        if let Some(&native) = self.blocks.get(&start_ip) {
            return native;
        }
        if self.exec_len + 32 * 1024 > self.exec_cap {
            self.flush_all();
        }
        if self.rt.heap_has_code == 0
            && start_ip >= self.rt.heap_base
            && start_ip < self.rt.heap_base + self.rt.heap_size
        {
            self.flush_all();
            self.rt.heap_has_code = 1;
        }
        self.heap_code_transitioned = false;
        let native = self.compile_block(vm, start_ip);
        if self.heap_code_transitioned {
            self.flush_all();
            self.rt.heap_has_code = 1;
            self.heap_code_transitioned = false;
            return self.compile_block(vm, start_ip);
        }
        native
    }

    /// Match the exact `add` leaf routine: `# 0 x - - ;` (6 bytes, unhooked core ops).
    fn is_std_add_routine(&self, vm: &Vm, target: u64) -> bool {
        unsafe {
            let p = target as *const u8;
            vm.ctx.ivt[*p as usize] == PRIM_LIT8
                && *p.add(1) == 0
                && vm.ctx.ivt[*p.add(2) as usize] == PRIM_SWAP
                && vm.ctx.ivt[*p.add(3) as usize] == PRIM_SUB
                && vm.ctx.ivt[*p.add(4) as usize] == PRIM_SUB
                && vm.ctx.ivt[*p.add(5) as usize] == PRIM_RET
        }
    }

    /// Match `over` routine: `% # 8 <add> [ # 8 - [ ;` (9 bytes).
    /// Returns the `add` target address if matched.
    fn match_std_over_routine(&self, vm: &Vm, target: u64) -> Option<u64> {
        unsafe {
            let p = target as *const u8;
            if vm.ctx.ivt[*p as usize] != PRIM_CTX
                || vm.ctx.ivt[*p.add(1) as usize] != PRIM_LIT8
                || *p.add(2) != 8
            {
                return None;
            }
            let add_target = vm.ctx.ivt[*p.add(3) as usize];
            if add_target < PRIM_LIMIT || !self.is_std_add_routine(vm, add_target) {
                return None;
            }
            if vm.ctx.ivt[*p.add(4) as usize] == PRIM_LOAD64
                && vm.ctx.ivt[*p.add(5) as usize] == PRIM_LIT8
                && *p.add(6) == 8
                && vm.ctx.ivt[*p.add(7) as usize] == PRIM_SUB
                && vm.ctx.ivt[*p.add(8) as usize] == PRIM_LOAD64
                && vm.ctx.ivt[*p.add(9) as usize] == PRIM_RET
            {
                Some(add_target)
            } else {
                None
            }
        }
    }

    /// Match `?` (`std_if`) macro:
    /// - New non-aliasing form: `f d # 1 <add> t @ & f <add> t ;` (12 bytes)
    /// - Legacy form: `% [ [ @ & # 1 <add> % [ [ <add> % [ ] ;` (16 bytes)
    /// Returns `Some((add_target, routine_len))`.
    fn match_std_if_routine(&self, vm: &Vm, target: u64) -> Option<(u64, u64)> {
        unsafe {
            let p = target as *const u8;
            // New non-aliasing form (12 bytes): f d # 1 + t @ & f + t ;
            if vm.ctx.ivt[*p as usize] == PRIM_FROM_R
                && vm.ctx.ivt[*p.add(1) as usize] == PRIM_DUP
                && vm.ctx.ivt[*p.add(2) as usize] == PRIM_LIT8
                && *p.add(3) == 1
            {
                let add1 = vm.ctx.ivt[*p.add(4) as usize];
                if add1 >= PRIM_LIMIT
                    && self.is_std_add_routine(vm, add1)
                    && vm.ctx.ivt[*p.add(5) as usize] == PRIM_TO_R
                    && vm.ctx.ivt[*p.add(6) as usize] == PRIM_LOAD8
                    && vm.ctx.ivt[*p.add(7) as usize] == PRIM_AND
                    && vm.ctx.ivt[*p.add(8) as usize] == PRIM_FROM_R
                    && vm.ctx.ivt[*p.add(9) as usize] == add1
                    && vm.ctx.ivt[*p.add(10) as usize] == PRIM_TO_R
                    && vm.ctx.ivt[*p.add(11) as usize] == PRIM_RET
                {
                    return Some((add1, 12));
                }
            }
            // Legacy form (16 bytes)
            if vm.ctx.ivt[*p as usize] != PRIM_CTX
                || vm.ctx.ivt[*p.add(1) as usize] != PRIM_LOAD64
                || vm.ctx.ivt[*p.add(2) as usize] != PRIM_LOAD64
                || vm.ctx.ivt[*p.add(3) as usize] != PRIM_LOAD8
                || vm.ctx.ivt[*p.add(4) as usize] != PRIM_AND
                || vm.ctx.ivt[*p.add(5) as usize] != PRIM_LIT8
                || *p.add(6) != 1
            {
                return None;
            }
            let add1 = vm.ctx.ivt[*p.add(7) as usize];
            if add1 < PRIM_LIMIT || !self.is_std_add_routine(vm, add1) {
                return None;
            }
            if vm.ctx.ivt[*p.add(8) as usize] != PRIM_CTX
                || vm.ctx.ivt[*p.add(9) as usize] != PRIM_LOAD64
                || vm.ctx.ivt[*p.add(10) as usize] != PRIM_LOAD64
            {
                return None;
            }
            let add2 = vm.ctx.ivt[*p.add(11) as usize];
            if add2 != add1 {
                return None;
            }
            if vm.ctx.ivt[*p.add(12) as usize] == PRIM_CTX
                && vm.ctx.ivt[*p.add(13) as usize] == PRIM_LOAD64
                && vm.ctx.ivt[*p.add(14) as usize] == PRIM_STORE64
                && vm.ctx.ivt[*p.add(15) as usize] == PRIM_RET
            {
                Some((add1, 16))
            } else {
                None
            }
        }
    }

    /// Match a heap-global address expression at `ip`:
    /// - `hp` (1 byte, off = 0), OR
    /// - `hp # <const_off> <add>` (4 bytes, off = const_off).
    /// Returns `Some((off, byte_len, hp_target, hp_add_target, opt_add_target))`.
    fn match_hp_global_at(
        &self,
        vm: &Vm,
        ip: u64,
    ) -> Option<(i32, u64, u64, u64, Option<u64>)> {
        unsafe {
            let b0 = *(ip as *const u8);
            let e0 = vm.ctx.ivt[b0 as usize];
            if e0 < PRIM_LIMIT {
                return None;
            }
            let (40, hp_add) = self.match_std_ctx_field_routine(vm, e0)? else {
                return None;
            };
            let b1 = *((ip + 1) as *const u8);
            if vm.ctx.ivt[b1 as usize] == PRIM_LIT8 && !self.live_operands.contains(&(ip + 2)) {
                let b3 = *((ip + 3) as *const u8);
                let e3 = vm.ctx.ivt[b3 as usize];
                if e3 >= PRIM_LIMIT && self.is_std_add_routine(vm, e3) {
                    let off = *((ip + 2) as *const u8) as i32;
                    return Some((off, 4, e0, hp_add, Some(e3)));
                }
            }
            Some((0, 1, e0, hp_add, None))
        }
    }

    /// Match a bump-allocator leaf word: `hp [ d # <imm> <add> hp ] ;` (8 bytes).
    /// E.g., `\word alloc_node ( G_ALLOC ld64 dup # 16 add G_ALLOC st64 )`!
    fn match_bump_alloc_routine(&self, vm: &Vm, target: u64) -> Option<(u8, u64, u64, u64)> {
        unsafe {
            let p = target as *const u8;
            let e0 = vm.ctx.ivt[*p as usize];
            if e0 < PRIM_LIMIT {
                return None;
            }
            let (40, hp_add) = self.match_std_ctx_field_routine(vm, e0)? else {
                return None;
            };
            if vm.ctx.ivt[*p.add(1) as usize] != PRIM_LOAD64
                || vm.ctx.ivt[*p.add(2) as usize] != PRIM_DUP
                || vm.ctx.ivt[*p.add(3) as usize] != PRIM_LIT8
                || self.live_operands.contains(&(target + 4))
            {
                return None;
            }
            let imm = *p.add(4);
            let e5 = vm.ctx.ivt[*p.add(5) as usize];
            if e5 < PRIM_LIMIT || !self.is_std_add_routine(vm, e5) {
                return None;
            }
            let e6 = vm.ctx.ivt[*p.add(6) as usize];
            if e6 != e0
                || vm.ctx.ivt[*p.add(7) as usize] != PRIM_STORE64
                || vm.ctx.ivt[*p.add(8) as usize] != PRIM_RET
            {
                return None;
            }
            Some((imm, e0, hp_add, e5))
        }
    }

    /// Match `std.var` inline 64-bit literal routine `L`: `f d [ x # 8 <add> t ;` (9 bytes).
    /// Returns `Some(add_target)` if matched.
    fn match_std_lit64_routine(&self, vm: &Vm, target: u64) -> Option<u64> {
        unsafe {
            let p = target as *const u8;
            if vm.ctx.ivt[*p as usize] != PRIM_FROM_R
                || vm.ctx.ivt[*p.add(1) as usize] != PRIM_DUP
                || vm.ctx.ivt[*p.add(2) as usize] != PRIM_LOAD64
                || vm.ctx.ivt[*p.add(3) as usize] != PRIM_SWAP
                || vm.ctx.ivt[*p.add(4) as usize] != PRIM_LIT8
                || *p.add(5) != 8
                || self.live_operands.contains(&(target + 5))
            {
                return None;
            }
            let add_target = vm.ctx.ivt[*p.add(6) as usize];
            if add_target >= PRIM_LIMIT
                && self.is_std_add_routine(vm, add_target)
                && vm.ctx.ivt[*p.add(7) as usize] == PRIM_TO_R
                && vm.ctx.ivt[*p.add(8) as usize] == PRIM_RET
            {
                Some(add_target)
            } else {
                None
            }
        }
    }

    /// Match `G` (`std_far_jmp`): `f d [ x # 8 <add> <add> t ;` (10 bytes).
    fn match_std_far_jmp_routine(&self, vm: &Vm, target: u64) -> Option<u64> {
        unsafe {
            let p = target as *const u8;
            if vm.ctx.ivt[*p as usize] != PRIM_FROM_R
                || vm.ctx.ivt[*p.add(1) as usize] != PRIM_DUP
                || vm.ctx.ivt[*p.add(2) as usize] != PRIM_LOAD64
                || vm.ctx.ivt[*p.add(3) as usize] != PRIM_SWAP
                || vm.ctx.ivt[*p.add(4) as usize] != PRIM_LIT8
                || *p.add(5) != 8
                || self.live_operands.contains(&(target + 5))
            {
                return None;
            }
            let add_t = vm.ctx.ivt[*p.add(6) as usize];
            if add_t >= PRIM_LIMIT
                && self.is_std_add_routine(vm, add_t)
                && vm.ctx.ivt[*p.add(7) as usize] == add_t
                && vm.ctx.ivt[*p.add(8) as usize] == PRIM_TO_R
                && vm.ctx.ivt[*p.add(9) as usize] == PRIM_RET
            {
                Some(add_t)
            } else {
                None
            }
        }
    }

    /// Match `Z` (`std_far_call`): `f d [ x # 8 <add> d t <add> t ;` (12 bytes).
    fn match_std_far_call_routine(&self, vm: &Vm, target: u64) -> Option<u64> {
        unsafe {
            let p = target as *const u8;
            if vm.ctx.ivt[*p as usize] != PRIM_FROM_R
                || vm.ctx.ivt[*p.add(1) as usize] != PRIM_DUP
                || vm.ctx.ivt[*p.add(2) as usize] != PRIM_LOAD64
                || vm.ctx.ivt[*p.add(3) as usize] != PRIM_SWAP
                || vm.ctx.ivt[*p.add(4) as usize] != PRIM_LIT8
                || *p.add(5) != 8
                || self.live_operands.contains(&(target + 5))
            {
                return None;
            }
            let add_t = vm.ctx.ivt[*p.add(6) as usize];
            if add_t >= PRIM_LIMIT
                && self.is_std_add_routine(vm, add_t)
                && vm.ctx.ivt[*p.add(7) as usize] == PRIM_DUP
                && vm.ctx.ivt[*p.add(8) as usize] == PRIM_TO_R
                && vm.ctx.ivt[*p.add(9) as usize] == add_t
                && vm.ctx.ivt[*p.add(10) as usize] == PRIM_TO_R
                && vm.ctx.ivt[*p.add(11) as usize] == PRIM_RET
            {
                Some(add_t)
            } else {
                None
            }
        }
    }

    /// Match `S` (`std_str`): `f d # 1 <add> x @ o o <add> t ;` (12 bytes).
    /// Pushes `(ptr, len)` where `len = *(ip+1)` and `ptr = ip+2`, skipping `1 + len` inline bytes.
    fn match_std_str_routine(&self, vm: &Vm, target: u64) -> Option<u64> {
        unsafe {
            let p = target as *const u8;
            if vm.ctx.ivt[*p as usize] != PRIM_FROM_R
                || vm.ctx.ivt[*p.add(1) as usize] != PRIM_DUP
                || vm.ctx.ivt[*p.add(2) as usize] != PRIM_LIT8
                || *p.add(3) != 1
                || self.live_operands.contains(&(target + 3))
            {
                return None;
            }
            let add_t = vm.ctx.ivt[*p.add(4) as usize];
            if add_t >= PRIM_LIMIT
                && self.is_std_add_routine(vm, add_t)
                && vm.ctx.ivt[*p.add(5) as usize] == PRIM_SWAP
                && vm.ctx.ivt[*p.add(6) as usize] == PRIM_LOAD8
                && vm.ctx.ivt[*p.add(7) as usize] == PRIM_OVER
                && vm.ctx.ivt[*p.add(8) as usize] == PRIM_OVER
                && vm.ctx.ivt[*p.add(9) as usize] == add_t
                && vm.ctx.ivt[*p.add(10) as usize] == PRIM_TO_R
                && vm.ctx.ivt[*p.add(11) as usize] == PRIM_RET
            {
                Some(add_t)
            } else {
                None
            }
        }
    }

    /// Match read-only ctx-header field routine: `% # <off> <add> [ ;` (6 bytes, off >= 16).
    /// E.g., `\word hp ( % # 40 + [ )` -> loads `ctx.heap_base` in 1 instruction!
    fn match_std_ctx_field_routine(&self, vm: &Vm, target: u64) -> Option<(u8, u64)> {
        unsafe {
            let p = target as *const u8;
            if vm.ctx.ivt[*p as usize] != PRIM_CTX || vm.ctx.ivt[*p.add(1) as usize] != PRIM_LIT8 {
                return None;
            }
            let off = *p.add(2);
            if off < 16 || off > 56 {
                return None;
            }
            let add_target = vm.ctx.ivt[*p.add(3) as usize];
            if add_target < PRIM_LIMIT || !self.is_std_add_routine(vm, add_target) {
                return None;
            }
            if vm.ctx.ivt[*p.add(4) as usize] == PRIM_LOAD64
                && vm.ctx.ivt[*p.add(5) as usize] == PRIM_RET
            {
                Some((off, add_target))
            } else {
                None
            }
        }
    }

    fn is_inlinable_leaf(&self, vm: &Vm, target: u64, depth: usize) -> bool {
        if depth > 2 {
            return false;
        }
        let mut ip = target;
        for _ in 0..16 {
            let byte = unsafe { *(ip as *const u8) };
            let entry = vm.ctx.ivt[byte as usize];
            if entry == PRIM_RET {
                return true;
            }
            if entry < PRIM_LIMIT {
                match entry {
                    PRIM_NOP | PRIM_SUB | PRIM_XOR | PRIM_AND | PRIM_SHIFT | PRIM_MUL
                    | PRIM_UDIVMOD | PRIM_DUP | PRIM_SWAP | PRIM_DROP | PRIM_OVER
                    | PRIM_LOAD64 | PRIM_LOAD32 | PRIM_LOAD8 | PRIM_STORE64 | PRIM_STORE32
                    | PRIM_STORE8 => ip += 1,
                    PRIM_LIT8 | PRIM_REG_GET | PRIM_REG_PUT => ip += 2,
                    _ => return false,
                }
            } else if self.match_std_ctx_field_routine(vm, entry).is_some()
                || self.is_std_add_routine(vm, entry)
                || self.match_std_over_routine(vm, entry).is_some()
                || self.is_inlinable_leaf(vm, entry, depth + 1)
            {
                ip += 1;
            } else {
                return false;
            }
        }
        false
    }

    fn mark_all_bytes(&mut self, start: u64, len: u64) {
        for off in 0..len {
            self.mark_opcode_byte(start + off);
        }
    }

    /// Compute static `(min_in, net_delta)` for a straight-line inlinable leaf routine.
    fn leaf_stack_effect(&self, vm: &Vm, target: u64, depth: usize) -> Option<(isize, isize)> {
        if depth > 2 {
            return None;
        }
        let mut ip = target;
        let mut cur = 0isize;
        let mut min_d = 0isize;
        for _ in 0..16 {
            let b = unsafe { *(ip as *const u8) };
            let entry = vm.ctx.ivt[b as usize];
            if entry == PRIM_RET {
                return Some((-min_d, cur));
            }
            if entry < PRIM_LIMIT {
                match entry {
                    PRIM_NOP => ip += 1,
                    PRIM_LIT8 | PRIM_REG_GET => {
                        cur += 1;
                        ip += 2;
                    }
                    PRIM_REG_PUT => {
                        min_d = min_d.min(cur - 1);
                        cur -= 1;
                        ip += 2;
                    }
                    PRIM_SUB | PRIM_XOR | PRIM_AND | PRIM_SHIFT | PRIM_MUL => {
                        min_d = min_d.min(cur - 2);
                        cur -= 1;
                        ip += 1;
                    }
                    PRIM_LOAD8 | PRIM_LOAD32 | PRIM_LOAD64 => {
                        min_d = min_d.min(cur - 1);
                        ip += 1;
                    }
                    PRIM_STORE8 | PRIM_STORE32 | PRIM_STORE64 => {
                        min_d = min_d.min(cur - 2);
                        cur -= 2;
                        ip += 1;
                    }
                    PRIM_DUP => {
                        min_d = min_d.min(cur - 1);
                        cur += 1;
                        ip += 1;
                    }
                    PRIM_SWAP | PRIM_UDIVMOD => {
                        min_d = min_d.min(cur - 2);
                        ip += 1;
                    }
                    PRIM_DROP => {
                        min_d = min_d.min(cur - 1);
                        cur -= 1;
                        ip += 1;
                    }
                    PRIM_OVER => {
                        min_d = min_d.min(cur - 2);
                        cur += 1;
                        ip += 1;
                    }
                    _ => return None,
                }
            } else if self.is_std_add_routine(vm, entry) {
                min_d = min_d.min(cur - 2);
                cur -= 1;
                ip += 1;
            } else if self.match_std_over_routine(vm, entry).is_some() {
                min_d = min_d.min(cur - 2);
                cur += 1;
                ip += 1;
            } else if self.match_std_ctx_field_routine(vm, entry).is_some() {
                cur += 1;
                ip += 1;
            } else {
                let (li, ld) = self.leaf_stack_effect(vm, entry, depth + 1)?;
                min_d = min_d.min(cur - li);
                cur += ld;
                ip += 1;
            }
        }
        None
    }

    /// Match our zero-exit inline heap-to-heap `v` fusions (4c and 4d) when `heap_has_code == 0`.
    /// Returns `Some(next_ip)` past `PRIM_VIRAL` if guaranteed to compile inline with zero VM exits.
    fn match_pure_heap_viral_at(&self, vm: &Vm, ip: u64) -> Option<u64> {
        if self.rt.heap_has_code != 0 {
            return None;
        }
        let b0 = unsafe { *(ip as *const u8) };
        let e0 = vm.ctx.ivt[b0 as usize];
        if e0 < PRIM_LIMIT {
            return None;
        }
        let (40, _) = self.match_std_ctx_field_routine(vm, e0)? else {
            return None;
        };
        let b1 = unsafe { *((ip + 1) as *const u8) };
        if vm.ctx.ivt[b1 as usize] != PRIM_LIT8 || self.live_operands.contains(&(ip + 2)) {
            return None;
        }
        let off_val = unsafe { *((ip + 2) as *const u8) } as i32;
        let e3 = vm.ctx.ivt[unsafe { *((ip + 3) as *const u8) } as usize];
        if e3 < PRIM_LIMIT || !self.is_std_add_routine(vm, e3) {
            return None;
        }
        // 4c: `hp # s + hp # d + # len # 0 v` (disjoint, 1 <= len <= 16, in heap bounds)
        if let Some((dst_off, dst_len, _, _, _)) = self.match_hp_global_at(vm, ip + 4) {
            let p_len = ip + 4 + dst_len;
            if vm.ctx.ivt[unsafe { *(p_len as *const u8) } as usize] == PRIM_LIT8
                && !self.live_operands.contains(&(p_len + 1))
                && vm.ctx.ivt[unsafe { *((p_len + 2) as *const u8) } as usize] == PRIM_LIT8
                && unsafe { *((p_len + 3) as *const u8) } == 0
                && !self.live_operands.contains(&(p_len + 3))
                && vm.ctx.ivt[unsafe { *((p_len + 4) as *const u8) } as usize] == PRIM_VIRAL
            {
                let copy_len = unsafe { *((p_len + 1) as *const u8) } as i32;
                let disjoint =
                    (dst_off + copy_len <= off_val) || (dst_off >= off_val + copy_len);
                if copy_len > 0
                    && copy_len <= 16
                    && disjoint
                    && (off_val as u64 + copy_len as u64) <= self.rt.heap_size
                    && (dst_off as u64 + copy_len as u64) <= self.rt.heap_size
                {
                    return Some(p_len + 5);
                }
            }
        }
        // 4d: `hp # s + # inc + hp # d + r i # 0 v` (s + inc >= d)
        let e4 = vm.ctx.ivt[unsafe { *((ip + 4) as *const u8) } as usize];
        if e4 == PRIM_LIT8 && !self.live_operands.contains(&(ip + 5)) {
            let inc_v = unsafe { *((ip + 5) as *const u8) } as i32;
            let e6 = vm.ctx.ivt[unsafe { *((ip + 6) as *const u8) } as usize];
            if e6 >= PRIM_LIMIT && self.is_std_add_routine(vm, e6) {
                if let Some((dst_off, dst_len, _, _, _)) = self.match_hp_global_at(vm, ip + 7) {
                    let p_reg = ip + 7 + dst_len;
                    if vm.ctx.ivt[unsafe { *(p_reg as *const u8) } as usize] == PRIM_REG_GET
                        && vm.ctx.ivt[unsafe { *((p_reg + 2) as *const u8) } as usize] == PRIM_LIT8
                        && unsafe { *((p_reg + 3) as *const u8) } == 0
                        && !self.live_operands.contains(&(p_reg + 3))
                        && vm.ctx.ivt[unsafe { *((p_reg + 4) as *const u8) } as usize] == PRIM_VIRAL
                        && (off_val + inc_v) >= dst_off
                    {
                        return Some(p_reg + 5);
                    }
                }
            }
        }
        None
    }

    /// Analyze whether subroutine `entry` is a pure-return routine eligible for native
    /// 1-instruction `call`/`ret` (and `TOS`-in-`RBP` ABI when `min_in >= 1 && net_delta == 0`).
    fn analyze_pure_return(&self, vm: &Vm, entry: u64) -> Option<PureReturnInfo> {
        let max_ip = entry + 4096;
        let mut work: Vec<(u64, isize)> = vec![(entry, 0)];
        let mut visited: HashMap<u64, isize> = HashMap::new();
        let mut min_d = 0isize;
        let mut ret_delta: Option<isize> = None;
        let mut has_self_call = false;

        while let Some((mut ip, mut d)) = work.pop() {
            let mut steps = 0usize;
            while steps < 2048 {
                if ip < entry || ip >= max_ip {
                    return None;
                }
                if let Some(&prev_d) = visited.get(&ip) {
                    if prev_d != d {
                        return None;
                    }
                    break;
                }
                visited.insert(ip, d);
                steps += 1;

                // Match zero-exit inline heap-to-heap `v` fusions before raw opcode dispatch
                if let Some(next_ip) = self.match_pure_heap_viral_at(vm, ip) {
                    ip = next_ip;
                    continue;
                }

                // Match `forth.var` `if` / `until` before raw primitive inspection
                if let Some((len, _, fallthrough_ip)) = self.match_forth_if_at(vm, ip) {
                    min_d = min_d.min(d - 1);
                    d -= 1;
                    let skip_ip = fallthrough_ip + len as u64;
                    if skip_ip < entry || skip_ip >= max_ip {
                        return None;
                    }
                    work.push((skip_ip, d));
                    ip = fallthrough_ip;
                    continue;
                }
                if let Some((rel, _, fallthrough_ip)) = self.match_forth_until_at(vm, ip) {
                    min_d = min_d.min(d - 1);
                    d -= 1;
                    let back_ip = (fallthrough_ip as i64 + rel as i64) as u64;
                    if back_ip < entry || back_ip >= max_ip {
                        return None;
                    }
                    work.push((back_ip, d));
                    ip = fallthrough_ip;
                    continue;
                }

                let b = unsafe { *(ip as *const u8) };
                let target = vm.ctx.ivt[b as usize];
                if target < PRIM_LIMIT {
                    match target {
                        PRIM_NOP => ip += 1,
                        PRIM_LIT8 => {
                            if self.live_operands.contains(&(ip + 1)) {
                                return None;
                            }
                            let imm = unsafe { *((ip + 1) as *const u8) };
                            let next_b = unsafe { *((ip + 2) as *const u8) };
                            if self.has_avx2_fma
                                && is_inline_avx2_vec_op(imm as u64)
                                && vm.ctx.ivt[next_b as usize] == PRIM_VEC
                            {
                                // Inline AVX2+FMA `# <op> V` (zero C calls, pops 4 args!)
                                min_d = min_d.min(d - 4);
                                d -= 4;
                                ip += 3;
                            } else {
                                d += 1;
                                ip += 2;
                            }
                        }
                        PRIM_REG_GET => {
                            d += 1;
                            ip += 2;
                        }
                        PRIM_REG_PUT => {
                            min_d = min_d.min(d - 1);
                            d -= 1;
                            ip += 2;
                        }
                        PRIM_SUB | PRIM_XOR | PRIM_AND | PRIM_SHIFT | PRIM_MUL => {
                            min_d = min_d.min(d - 2);
                            d -= 1;
                            ip += 1;
                        }
                        PRIM_LOAD8 | PRIM_LOAD32 | PRIM_LOAD64 => {
                            min_d = min_d.min(d - 1);
                            ip += 1;
                        }
                        PRIM_STORE8 | PRIM_STORE32 | PRIM_STORE64 => {
                            min_d = min_d.min(d - 2);
                            d -= 2;
                            ip += 1;
                        }
                        PRIM_DUP => {
                            min_d = min_d.min(d - 1);
                            d += 1;
                            ip += 1;
                        }
                        PRIM_SWAP | PRIM_UDIVMOD => {
                            min_d = min_d.min(d - 2);
                            ip += 1;
                        }
                        PRIM_DROP => {
                            min_d = min_d.min(d - 1);
                            d -= 1;
                            ip += 1;
                        }
                        PRIM_OVER => {
                            min_d = min_d.min(d - 2);
                            d += 1;
                            ip += 1;
                        }
                        PRIM_JUMP => {
                            if self.live_operands.contains(&(ip + 1)) {
                                return None;
                            }
                            let rel = unsafe { *((ip + 1) as *const i8) };
                            let next = ((ip + 2) as i64 + rel as i64) as u64;
                            ip = next;
                        }
                        PRIM_RET => {
                            if let Some(rd) = ret_delta {
                                if rd != d {
                                    return None;
                                }
                            } else {
                                ret_delta = Some(d);
                            }
                            break;
                        }
                        _ => return None,
                    }
                } else if self.is_std_add_routine(vm, target) {
                    min_d = min_d.min(d - 2);
                    d -= 1;
                    ip += 1;
                } else if self.match_std_over_routine(vm, target).is_some() {
                    min_d = min_d.min(d - 2);
                    d += 1;
                    ip += 1;
                } else if self.match_std_lit64_routine(vm, target).is_some() {
                    if (1..=8u64).any(|off| self.live_operands.contains(&(ip + off))) {
                        return None;
                    }
                    d += 1;
                    ip += 9;
                } else if self.match_std_str_routine(vm, target).is_some() {
                    if self.live_operands.contains(&(ip + 1)) {
                        return None;
                    }
                    let len = unsafe { *((ip + 1) as *const u8) } as u64;
                    d += 2;
                    ip += 2 + len;
                } else if self.match_std_if_routine(vm, target).is_some()
                    && !self.live_operands.contains(&(ip + 1))
                    && unsafe { *((ip + 1) as *const u8) } == 9
                {
                    let g_op = unsafe { *((ip + 2) as *const u8) };
                    let g_target = vm.ctx.ivt[g_op as usize];
                    if g_target < PRIM_LIMIT
                        || self.match_std_far_jmp_routine(vm, g_target).is_none()
                        || (3..11u64).any(|off| self.live_operands.contains(&(ip + off)))
                    {
                        return None;
                    }
                    min_d = min_d.min(d - 1);
                    d -= 1;
                    let rel64 = unsafe { ((ip + 3) as *const i64).read_unaligned() };
                    let after_g = ip + 11;
                    let dest = (after_g as i64).wrapping_add(rel64) as u64;
                    if dest < entry || dest >= max_ip {
                        return None;
                    }
                    work.push((dest, d));
                    ip = after_g;
                } else if self.match_std_far_jmp_routine(vm, target).is_some() {
                    if (1..=8u64).any(|off| self.live_operands.contains(&(ip + off))) {
                        return None;
                    }
                    let rel64 = unsafe { ((ip + 1) as *const i64).read_unaligned() };
                    ip = ((ip + 9) as i64).wrapping_add(rel64) as u64;
                } else if self.match_std_far_call_routine(vm, target).is_some() {
                    if (1..=8u64).any(|off| self.live_operands.contains(&(ip + off))) {
                        return None;
                    }
                    let rel64 = unsafe { ((ip + 1) as *const i64).read_unaligned() };
                    let callee = ((ip + 9) as i64).wrapping_add(rel64) as u64;
                    if self.is_inlinable_leaf(vm, callee, 0) {
                        let (li, ld) = self.leaf_stack_effect(vm, callee, 0)?;
                        min_d = min_d.min(d - li);
                        d += ld;
                    } else if callee == entry {
                        has_self_call = true;
                        min_d = min_d.min(d - 1);
                    } else if let Some(&(_, callee_info)) = self.fast_blocks.get(&callee) {
                        min_d = min_d.min(d - callee_info.min_in);
                        d += callee_info.net_delta;
                    } else {
                        return None;
                    }
                    ip += 9;
                } else if let Some((40, _)) = self.match_std_ctx_field_routine(vm, target) {
                    d += 1;
                    ip += 1;
                } else if self.is_inlinable_leaf(vm, target, 0) {
                    let (li, ld) = self.leaf_stack_effect(vm, target, 0)?;
                    min_d = min_d.min(d - li);
                    d += ld;
                    ip += 1;
                } else if target == entry {
                    has_self_call = true;
                    min_d = min_d.min(d - 1);
                    ip += 1;
                } else if let Some(&(_, callee_info)) = self.fast_blocks.get(&target) {
                    min_d = min_d.min(d - callee_info.min_in);
                    d += callee_info.net_delta;
                    ip += 1;
                } else {
                    return None;
                }
            }
            if steps >= 2048 {
                return None;
            }
        }

        let rd = ret_delta?;
        let min_in = -min_d;
        if has_self_call && (rd != 0 || min_in < 1) {
            return None;
        }
        let max_seen = visited.keys().copied().max().unwrap_or(entry);
        let bytecode_size = (max_seen - entry + 1) as usize;
        Some(PureReturnInfo {
            min_in,
            net_delta: rd,
            tos_in_rbp_in: min_in >= 1,
            tos_in_rbp_out: rd >= 1 || (min_in >= 1 && rd == 0),
            has_self_call,
            bytecode_size,
        })
    }

    /// Pre-compile pure-return callees referenced within `[start_ip, start_ip + 96)` into
    /// `self.fast_blocks` BEFORE opening an `Emitter` for `start_ip`.
    fn precompile_pure_callees(&mut self, vm: &Vm, start_ip: u64, depth: usize) {
        if depth > 2 {
            return;
        }
        let code_base = self.rt.code_arena_base;
        let code_end = code_base + self.rt.code_arena_size as u64;
        let mut ip = start_ip;
        for _ in 0..1024 {
            if ip < code_base || ip >= code_end {
                break;
            }
            let b = unsafe { *(ip as *const u8) };
            let entry = vm.ctx.ivt[b as usize];
            if entry == PRIM_RET {
                break;
            }
            if entry < PRIM_LIMIT {
                ip += match entry {
                    PRIM_LIT8 | PRIM_JUMP | PRIM_REG_GET | PRIM_REG_PUT => 2,
                    _ => 1,
                };
            } else {
                if self.match_std_str_routine(vm, entry).is_some() {
                    if ip + 1 >= code_end {
                        break;
                    }
                    let len = unsafe { *((ip + 1) as *const u8) } as u64;
                    ip += 2 + len;
                    continue;
                }
                if self.match_std_lit64_routine(vm, entry).is_some()
                    || self.match_std_far_jmp_routine(vm, entry).is_some()
                {
                    ip += 9;
                    continue;
                }
                if self.match_std_if_routine(vm, entry).is_some() {
                    ip += 2;
                    continue;
                }
                let (callee, step) = if self.match_std_far_call_routine(vm, entry).is_some()
                    && !(1..=8u64).any(|off| self.live_operands.contains(&(ip + off)))
                {
                    let rel64 = unsafe { ((ip + 1) as *const i64).read_unaligned() };
                    (((ip + 9) as i64).wrapping_add(rel64) as u64, 9u64)
                } else {
                    (entry, 1u64)
                };
                if callee >= code_base
                    && callee < code_end
                    && callee != start_ip
                    && !self.fast_blocks.contains_key(&callee)
                    && !self.is_std_add_routine(vm, callee)
                    && self.match_std_over_routine(vm, callee).is_none()
                    && self.match_std_ctx_field_routine(vm, callee).is_none()
                    && !self.is_inlinable_leaf(vm, callee, 0)
                {
                    self.precompile_pure_callees(vm, callee, depth + 1);
                    if let Some(info) = self.analyze_pure_return(vm, callee) {
                        let _ = self.compile_block_inner(vm, callee, Some(info));
                    }
                }
                ip += step;
            }
        }
    }

    /// Detect and register-allocate closed self-modifying loops (e.g. `fib_loop`, `if_loop`)
    /// with zero memory traffic inside the loop body and exact memory flush on exit.
    fn try_compile_hot_loop(&mut self, vm: &Vm, start_ip: u64) -> Option<u64> {
        let plan = self.scan_hot_loop(vm, start_ip)?;
        Some(self.emit_hot_loop(start_ip, plan))
    }

    fn scan_hot_loop(&self, vm: &Vm, start_ip: u64) -> Option<LoopPlan> {
        let mut cur_ip = start_ip;
        let mut ops: Vec<LoopOp> = Vec::new();
        let mut mark_bytes: Vec<u64> = Vec::new();
        let mut const_operands: Vec<u64> = Vec::new();
        let mut cnt_addr: Option<u64> = None;

        let mut depth: isize = 0;
        let mut min_depth: isize = 0;
        let mut closed = false;

        for _ in 0..64 {
            let b = unsafe { *(cur_ip as *const u8) };
            let entry = vm.ctx.ivt[b as usize];

            if entry < PRIM_LIMIT {
                // Inline `over` core idiom: `% # 0 # 8 - - [ # 8 - [` (12 bytes)
                if entry == PRIM_CTX {
                    unsafe {
                        let p = cur_ip as *const u8;
                        if vm.ctx.ivt[*p.add(1) as usize] == PRIM_LIT8
                            && *p.add(2) == 0
                            && vm.ctx.ivt[*p.add(3) as usize] == PRIM_LIT8
                            && *p.add(4) == 8
                            && vm.ctx.ivt[*p.add(5) as usize] == PRIM_SUB
                            && vm.ctx.ivt[*p.add(6) as usize] == PRIM_SUB
                            && vm.ctx.ivt[*p.add(7) as usize] == PRIM_LOAD64
                            && vm.ctx.ivt[*p.add(8) as usize] == PRIM_LIT8
                            && *p.add(9) == 8
                            && vm.ctx.ivt[*p.add(10) as usize] == PRIM_SUB
                            && vm.ctx.ivt[*p.add(11) as usize] == PRIM_LOAD64
                        {
                            for k in 0..12 {
                                mark_bytes.push(cur_ip + k);
                            }
                            min_depth = min_depth.min(depth - 2);
                            depth += 1;
                            ops.push(LoopOp::Over);
                            cur_ip += 12;
                            continue;
                        }
                    }
                    return None;
                }

                if entry == PRIM_LIT8 {
                    let imm_addr = cur_ip + 1;
                    let imm_val = unsafe { *(imm_addr as *const u8) };
                    let b2 = unsafe { *((cur_ip + 2) as *const u8) };
                    let e2 = vm.ctx.ivt[b2 as usize];

                    // Idiom A: `# 63 > ? <const_len>` -> ExitIfNeg
                    if imm_val == 63
                        && !self.live_operands.contains(&imm_addr)
                        && e2 == PRIM_SHIFT
                    {
                        let b3 = unsafe { *((cur_ip + 3) as *const u8) };
                        let e3 = vm.ctx.ivt[b3 as usize];
                        if e3 >= PRIM_LIMIT {
                            if let Some((add_t, if_len)) = self.match_std_if_routine(vm, e3) {
                                let len_addr = cur_ip + 4;
                                if !self.live_operands.contains(&len_addr) {
                                    let len = unsafe { *(len_addr as *const u8) } as u64;
                                    if len != 0 {
                                        mark_bytes.extend_from_slice(&[
                                            cur_ip,
                                            imm_addr,
                                            cur_ip + 2,
                                            cur_ip + 3,
                                            len_addr,
                                        ]);
                                        const_operands.push(imm_addr);
                                        const_operands.push(len_addr);
                                        for k in 0..if_len {
                                            mark_bytes.push(e3 + k);
                                        }
                                        for k in 0..6 {
                                            mark_bytes.push(add_t + k);
                                        }
                                        min_depth = min_depth.min(depth - 1);
                                        depth -= 1;
                                        if depth != 0 {
                                            return None;
                                        }
                                        ops.push(LoopOp::ExitIfNeg {
                                            target_ip: (cur_ip + 5) + len,
                                        });
                                        cur_ip += 5;
                                        continue;
                                    }
                                }
                            }
                        }

                        // Idiom B: `# 63 > # 255 ^ # <rel> & # 1 m j <rel_addr>` (conditional back-edge!)
                        let p = cur_ip as *const u8;
                        unsafe {
                            if vm.ctx.ivt[*p.add(3) as usize] == PRIM_LIT8
                                && *p.add(4) == 255
                                && !self.live_operands.contains(&(cur_ip + 4))
                                && vm.ctx.ivt[*p.add(5) as usize] == PRIM_XOR
                                && vm.ctx.ivt[*p.add(6) as usize] == PRIM_LIT8
                                && !self.live_operands.contains(&(cur_ip + 7))
                                && vm.ctx.ivt[*p.add(8) as usize] == PRIM_AND
                                && vm.ctx.ivt[*p.add(9) as usize] == PRIM_LIT8
                                && *p.add(10) == 1
                                && !self.live_operands.contains(&(cur_ip + 10))
                                && vm.ctx.ivt[*p.add(11) as usize] == PRIM_MUTATE
                                && vm.ctx.ivt[*p.add(12) as usize] == PRIM_JUMP
                            {
                                let rel = *p.add(7) as i8;
                                let jmp_rel_addr = cur_ip + 13;
                                let fallthrough_ip = cur_ip + 14;
                                let target_ip = (fallthrough_ip as i64 + rel as i64) as u64;
                                if target_ip == start_ip {
                                    for k in 0..13 {
                                        mark_bytes.push(cur_ip + k);
                                    }
                                    const_operands.extend_from_slice(&[
                                        cur_ip + 1,
                                        cur_ip + 4,
                                        cur_ip + 7,
                                        cur_ip + 10,
                                    ]);
                                    min_depth = min_depth.min(depth - 1);
                                    depth -= 1;
                                    if depth != 0 {
                                        return None;
                                    }
                                    ops.push(LoopOp::LoopIfNonNeg {
                                        jmp_rel_addr,
                                        fallthrough_ip,
                                    });
                                    closed = true;
                                    break;
                                }
                            }
                        }
                    }

                    // `# 0 x - -` -> Add
                    if imm_val == 0 && !self.live_operands.contains(&imm_addr) && e2 == PRIM_SWAP {
                        let b3 = unsafe { *((cur_ip + 3) as *const u8) };
                        let b4 = unsafe { *((cur_ip + 4) as *const u8) };
                        if vm.ctx.ivt[b3 as usize] == PRIM_SUB
                            && vm.ctx.ivt[b4 as usize] == PRIM_SUB
                        {
                            mark_bytes.extend_from_slice(&[
                                cur_ip,
                                imm_addr,
                                cur_ip + 2,
                                cur_ip + 3,
                                cur_ip + 4,
                            ]);
                            const_operands.push(imm_addr);
                            min_depth = min_depth.min(depth - 2);
                            depth -= 1;
                            ops.push(LoopOp::Add);
                            cur_ip += 5;
                            continue;
                        }
                    }

                    // `# <imm1> # <imm2> - m` -> StoreLiveCnt if target is the promoted counter byte
                    if !self.live_operands.contains(&imm_addr) && e2 == PRIM_LIT8 {
                        let imm2_addr = cur_ip + 3;
                        let b3 = unsafe { *((cur_ip + 4) as *const u8) };
                        let b4 = unsafe { *((cur_ip + 5) as *const u8) };
                        if !self.live_operands.contains(&imm2_addr)
                            && vm.ctx.ivt[b3 as usize] == PRIM_SUB
                            && vm.ctx.ivt[b4 as usize] == PRIM_MUTATE
                        {
                            let next_ip = cur_ip + 6;
                            let imm2_val = unsafe { *(imm2_addr as *const u8) };
                            let target = (next_ip as i64 + imm_val as i64 - imm2_val as i64) as u64;
                            if self.live_operands.contains(&target)
                                && (cnt_addr.is_none() || cnt_addr == Some(target))
                            {
                                cnt_addr = Some(target);
                                mark_bytes.extend_from_slice(&[
                                    cur_ip,
                                    imm_addr,
                                    cur_ip + 2,
                                    imm2_addr,
                                    cur_ip + 4,
                                    cur_ip + 5,
                                ]);
                                const_operands.push(imm_addr);
                                const_operands.push(imm2_addr);
                                min_depth = min_depth.min(depth - 1);
                                depth -= 1;
                                ops.push(LoopOp::StoreLiveCnt);
                                cur_ip = next_ip;
                                continue;
                            }
                            return None;
                        }
                    }

                    // `# <imm> m` -> StoreLiveCnt
                    if !self.live_operands.contains(&imm_addr) && e2 == PRIM_MUTATE {
                        let next_ip = cur_ip + 3;
                        let target = next_ip + imm_val as u64;
                        if self.live_operands.contains(&target)
                            && (cnt_addr.is_none() || cnt_addr == Some(target))
                        {
                            cnt_addr = Some(target);
                            mark_bytes.extend_from_slice(&[cur_ip, imm_addr, cur_ip + 2]);
                            const_operands.push(imm_addr);
                            min_depth = min_depth.min(depth - 1);
                            depth -= 1;
                            ops.push(LoopOp::StoreLiveCnt);
                            cur_ip = next_ip;
                            continue;
                        }
                        return None;
                    }

                    // Plain `# <imm>` (either promoted live counter OR compile-time constant)
                    mark_bytes.push(cur_ip);
                    if self.live_operands.contains(&imm_addr) {
                        if cnt_addr.is_some() && cnt_addr != Some(imm_addr) {
                            return None;
                        }
                        cnt_addr = Some(imm_addr);
                        ops.push(LoopOp::PushLiveCnt);
                    } else {
                        mark_bytes.push(imm_addr);
                        const_operands.push(imm_addr);
                        ops.push(LoopOp::PushConst(imm_val as i64));
                    }
                    depth += 1;
                    cur_ip += 2;
                    continue;
                }

                // Core 1-byte ops
                mark_bytes.push(cur_ip);
                match entry {
                    PRIM_NOP => {
                        cur_ip += 1;
                    }
                    PRIM_SUB => {
                        min_depth = min_depth.min(depth - 2);
                        depth -= 1;
                        ops.push(LoopOp::Sub);
                        cur_ip += 1;
                    }
                    PRIM_XOR => {
                        min_depth = min_depth.min(depth - 2);
                        depth -= 1;
                        ops.push(LoopOp::Xor);
                        cur_ip += 1;
                    }
                    PRIM_AND => {
                        min_depth = min_depth.min(depth - 2);
                        depth -= 1;
                        ops.push(LoopOp::And);
                        cur_ip += 1;
                    }
                    PRIM_SHIFT => {
                        min_depth = min_depth.min(depth - 2);
                        depth -= 1;
                        ops.push(LoopOp::Shift);
                        cur_ip += 1;
                    }
                    PRIM_DUP => {
                        min_depth = min_depth.min(depth - 1);
                        depth += 1;
                        ops.push(LoopOp::Dup);
                        cur_ip += 1;
                    }
                    PRIM_SWAP => {
                        min_depth = min_depth.min(depth - 2);
                        ops.push(LoopOp::Swap);
                        cur_ip += 1;
                    }
                    PRIM_DROP => {
                        min_depth = min_depth.min(depth - 1);
                        depth -= 1;
                        ops.push(LoopOp::Drop);
                        cur_ip += 1;
                    }
                    PRIM_OVER => {
                        min_depth = min_depth.min(depth - 2);
                        depth += 1;
                        ops.push(LoopOp::Over);
                        cur_ip += 1;
                    }
                    PRIM_JUMP => {
                        let rel_addr = cur_ip + 1;
                        if self.live_operands.contains(&rel_addr) {
                            return None;
                        }
                        let rel = unsafe { *(rel_addr as *const i8) };
                        let target = ((cur_ip + 2) as i64 + rel as i64) as u64;
                        if target == start_ip && depth == 0 {
                            mark_bytes.push(rel_addr);
                            const_operands.push(rel_addr);
                            ops.push(LoopOp::BackEdge);
                            closed = true;
                            break;
                        }
                        return None;
                    }
                    _ => return None,
                }
            } else {
                // Hooked extensions recognized inside pure loops: `+`, `O`
                mark_bytes.push(cur_ip);
                if self.is_std_add_routine(vm, entry) {
                    for k in 0..6 {
                        mark_bytes.push(entry + k);
                    }
                    min_depth = min_depth.min(depth - 2);
                    depth -= 1;
                    ops.push(LoopOp::Add);
                    cur_ip += 1;
                } else if let Some(add_t) = self.match_std_over_routine(vm, entry) {
                    for k in 0..10 {
                        mark_bytes.push(entry + k);
                    }
                    for k in 0..6 {
                        mark_bytes.push(add_t + k);
                    }
                    min_depth = min_depth.min(depth - 2);
                    depth += 1;
                    ops.push(LoopOp::Over);
                    cur_ip += 1;
                } else {
                    return None;
                }
            }
        }

        if !closed || depth != 0 {
            return None;
        }
        let need = (-min_depth) as usize;
        if need > 3 {
            return None;
        }

        Some(LoopPlan {
            ops,
            mark_bytes,
            const_operands,
            cnt_addr,
            need,
        })
    }

    fn emit_hot_loop(&mut self, start_ip: u64, plan: LoopPlan) -> u64 {
        self.compilations += 1;
        self.hot_loops_compiled += 1;
        for &b in &plan.mark_bytes {
            self.mark_opcode_byte(b);
        }
        for &o in &plan.const_operands {
            self.operand_addrs.insert(o);
        }

        let mut e = Emitter::new(self.exec_buf, self.exec_cap, self.exec_len);
        while e.pos % 16 != 0 {
            e.u8(0x90);
        }
        let start_pos = e.pos;
        let entry_native = unsafe { self.exec_buf.add(e.pos) } as u64;
        self.blocks.insert(start_ip, entry_native);
        self.insert_ret_cache(start_ip, entry_native);
        let prof_slot = if self.profile {
            let s = self.alloc_prof_slot(start_ip, entry_native, true);
            self.emit_prof_prologue(&mut e, s);
            s
        } else {
            SLOT_RUNTIME
        };

        // Canonical loop-header register assignment for the `need` stack slots.
        // Prefer caller-saved scratch registers (`RAX, RBP, RCX, RDX, RDI`) so compact loops
        // (like Fibonacci) never touch hardware-pinned VM regs `R8..R11` (zero spill/reload!).
        const INIT_REGS: [u8; 3] = [RAX, RBP, RCX];
        const POOL: [u8; 8] = [RDX, RDI, RAX, RBP, RCX, R8, R9, R10];

        let mut max_live = plan.need as isize;
        let mut cur_live = plan.need as isize;
        let mut has_shift = false;
        for op in &plan.ops {
            match op {
                LoopOp::PushConst(_) | LoopOp::PushLiveCnt | LoopOp::Dup | LoopOp::Over => {
                    cur_live += 1;
                    max_live = max_live.max(cur_live);
                }
                LoopOp::StoreLiveCnt
                | LoopOp::Drop
                | LoopOp::Add
                | LoopOp::Sub
                | LoopOp::Xor
                | LoopOp::And
                | LoopOp::ExitIfNeg { .. }
                | LoopOp::LoopIfNonNeg { .. } => {
                    cur_live -= 1;
                }
                LoopOp::Shift => {
                    has_shift = true;
                    cur_live -= 1;
                }
                LoopOp::Swap | LoopOp::BackEdge => {}
            }
        }
        let needs_hw_spill = max_live > 4 || has_shift;

        // --- Prologue ---
        if plan.need > 0 {
            self.emit_pop_check(&mut e, plan.need);
        }
        if needs_hw_spill {
            emit_spill_hw_regs(&mut e);
        }
        if plan.need > 0 {
            for i in 0..plan.need {
                let disp = -((plan.need - 1 - i) as i32) * 8;
                e.mov_r64_mem(INIT_REGS[i], R13, disp);
            }
        }
        if let Some(ca) = plan.cnt_addr {
            e.movzx_r64_mem8_abs(RSI, ca);
        }

        fn alloc_reg(vs: &[VVal]) -> u8 {
            for &r in &POOL {
                if !vs.iter().any(|v| *v == VVal::Reg(r)) {
                    return r;
                }
            }
            unreachable!("hot loop exceeded 8 live registers")
        }

        fn ref_count(vs: &[VVal], r: u8) -> usize {
            vs.iter().filter(|&&v| v == VVal::Reg(r)).count()
        }

        fn ensure_reg(e: &mut Emitter, vs: &[VVal], v: VVal) -> u8 {
            match v {
                VVal::Reg(r) => r,
                VVal::Const(c) => {
                    let r = alloc_reg(vs);
                    if c >= 0 && c <= u32::MAX as i64 {
                        e.mov_r32_imm32(r, c as u32);
                    } else {
                        e.mov_r64_imm64(r, c as u64);
                    }
                    r
                }
            }
        }

        fn ensure_writable(e: &mut Emitter, vs: &[VVal], v: VVal) -> u8 {
            match v {
                VVal::Reg(r) if ref_count(vs, r) == 0 => r,
                VVal::Reg(r) => {
                    let nr = alloc_reg(vs);
                    e.mov_r64_r64(nr, r);
                    nr
                }
                VVal::Const(c) => ensure_reg(e, vs, VVal::Const(c)),
            }
        }

        fn emit_straight_ops(e: &mut Emitter, vs: &mut Vec<VVal>, ops: &[LoopOp]) {
            for op in ops {
                match *op {
                    LoopOp::PushConst(c) => vs.push(VVal::Const(c)),
                    LoopOp::Dup => {
                        let top = *vs.last().unwrap();
                        vs.push(top);
                    }
                    LoopOp::Swap => {
                        let n = vs.len();
                        vs.swap(n - 1, n - 2);
                    }
                    LoopOp::Drop => {
                        vs.pop();
                    }
                    LoopOp::Over => {
                        let n = vs.len();
                        let second = vs[n - 2];
                        vs.push(second);
                    }
                    LoopOp::Add => {
                        let b = vs.pop().unwrap();
                        let a = vs.pop().unwrap();
                        match (a, b) {
                            (VVal::Const(ca), VVal::Const(cb)) => {
                                vs.push(VVal::Const(ca.wrapping_add(cb)))
                            }
                            (VVal::Reg(ra), VVal::Const(cb)) if ref_count(vs, ra) == 0 => {
                                e.add_r64_imm32(ra, cb as i32);
                                vs.push(VVal::Reg(ra));
                            }
                            (VVal::Const(ca), VVal::Reg(rb)) if ref_count(vs, rb) == 0 => {
                                e.add_r64_imm32(rb, ca as i32);
                                vs.push(VVal::Reg(rb));
                            }
                            (VVal::Reg(ra), VVal::Reg(rb)) if ref_count(vs, ra) == 0 => {
                                e.add_r64_r64(ra, rb);
                                vs.push(VVal::Reg(ra));
                            }
                            (VVal::Reg(ra), VVal::Reg(rb)) if ref_count(vs, rb) == 0 => {
                                e.add_r64_r64(rb, ra);
                                vs.push(VVal::Reg(rb));
                            }
                            _ => {
                                let ra = ensure_writable(e, vs, a);
                                match b {
                                    VVal::Const(cb) => e.add_r64_imm32(ra, cb as i32),
                                    VVal::Reg(rb) => e.add_r64_r64(ra, rb),
                                }
                                vs.push(VVal::Reg(ra));
                            }
                        }
                    }
                    LoopOp::Sub => {
                        let b = vs.pop().unwrap();
                        let a = vs.pop().unwrap();
                        match (a, b) {
                            (VVal::Const(ca), VVal::Const(cb)) => {
                                vs.push(VVal::Const(ca.wrapping_sub(cb)))
                            }
                            _ => {
                                let ra = ensure_writable(e, vs, a);
                                match b {
                                    VVal::Const(cb) => e.sub_r64_imm32(ra, cb as i32),
                                    VVal::Reg(rb) => e.sub_r64_r64(ra, rb),
                                }
                                vs.push(VVal::Reg(ra));
                            }
                        }
                    }
                    LoopOp::Xor => {
                        let b = vs.pop().unwrap();
                        let a = vs.pop().unwrap();
                        match (a, b) {
                            (VVal::Const(ca), VVal::Const(cb)) => vs.push(VVal::Const(ca ^ cb)),
                            _ => {
                                let ra = ensure_writable(e, vs, a);
                                match b {
                                    VVal::Const(cb) => e.xor_r64_imm32(ra, cb as i32),
                                    VVal::Reg(rb) => e.xor_r64_r64(ra, rb),
                                }
                                vs.push(VVal::Reg(ra));
                            }
                        }
                    }
                    LoopOp::And => {
                        let b = vs.pop().unwrap();
                        let a = vs.pop().unwrap();
                        match (a, b) {
                            (VVal::Const(ca), VVal::Const(cb)) => vs.push(VVal::Const(ca & cb)),
                            _ => {
                                let ra = ensure_writable(e, vs, a);
                                match b {
                                    VVal::Const(cb) => e.and_r64_imm32(ra, cb as i32),
                                    VVal::Reg(rb) => e.and_r64_r64(ra, rb),
                                }
                                vs.push(VVal::Reg(ra));
                            }
                        }
                    }
                    _ => unreachable!("non-straight op in chunked hot loop"),
                }
            }
        }

        let op_count = plan.ops.len();
        let is_straight = |slice: &[LoopOp]| -> bool {
            slice.iter().all(|op| {
                matches!(
                    op,
                    LoopOp::PushConst(_)
                        | LoopOp::Dup
                        | LoopOp::Swap
                        | LoopOp::Drop
                        | LoopOp::Over
                        | LoopOp::Add
                        | LoopOp::Sub
                        | LoopOp::Xor
                        | LoopOp::And
                )
            })
        };

        // Fast guarded 4x chunked countdown loop (1 counter sub + 1 branch per 4 iterations!)
        // Handles both bottom-tested Idiom B (e.g. `fib_inlined`) and top-tested Idiom A (e.g. `fib_idiomatic`).
        let idiom_b_chunk = if plan.cnt_addr.is_some()
            && op_count >= 8
            && op_count <= 20
            && is_straight(&plan.ops[..op_count - 8])
            && matches!(
                (
                    &plan.ops[op_count - 8],
                    &plan.ops[op_count - 7],
                    &plan.ops[op_count - 6],
                    &plan.ops[op_count - 5],
                    &plan.ops[op_count - 4],
                    &plan.ops[op_count - 3],
                    &plan.ops[op_count - 2],
                    &plan.ops[op_count - 1],
                ),
                (
                    LoopOp::PushLiveCnt,
                    LoopOp::PushConst(1),
                    LoopOp::Sub,
                    LoopOp::Dup,
                    LoopOp::StoreLiveCnt,
                    LoopOp::PushConst(1),
                    LoopOp::Sub,
                    LoopOp::LoopIfNonNeg { .. },
                )
            ) {
            if let LoopOp::LoopIfNonNeg {
                jmp_rel_addr,
                fallthrough_ip,
            } = plan.ops[op_count - 1]
            {
                Some((jmp_rel_addr, fallthrough_ip))
            } else {
                None
            }
        } else {
            None
        };

        let idiom_a_chunk = if idiom_b_chunk.is_none()
            && plan.cnt_addr.is_some()
            && op_count >= 7
            && op_count <= 20
            && matches!(plan.ops[op_count - 1], LoopOp::BackEdge)
            && is_straight(&plan.ops[6..op_count - 1])
            && matches!(
                (
                    &plan.ops[0],
                    &plan.ops[1],
                    &plan.ops[2],
                    &plan.ops[3],
                    &plan.ops[4],
                    &plan.ops[5],
                ),
                (
                    LoopOp::PushLiveCnt,
                    LoopOp::PushConst(1),
                    LoopOp::Sub,
                    LoopOp::Dup,
                    LoopOp::StoreLiveCnt,
                    LoopOp::ExitIfNeg { .. },
                )
            ) {
            if let LoopOp::ExitIfNeg { target_ip } = plan.ops[5] {
                Some(target_ip)
            } else {
                None
            }
        } else {
            None
        };

        if idiom_b_chunk.is_some() || idiom_a_chunk.is_some() {
            let (body_slice, target_ip, flush_jmp_rel_zero, is_idiom_b) =
                if let Some((ja, fip)) = idiom_b_chunk {
                    (&plan.ops[..op_count - 8], fip, Some(ja), true)
                } else {
                    (&plan.ops[6..op_count - 1], idiom_a_chunk.unwrap(), None, false)
                };
            e.cmp_r64_imm8(RSI, 4);
            let j_to_tail = if is_idiom_b {
                e.jle_rel32_placeholder()
            } else {
                e.jb_rel32_placeholder()
            };
            while e.pos % 16 != 0 {
                e.u8(0x90);
            }
            let loop4_pos = e.pos;
            let mut vs: Vec<VVal> = (0..plan.need).map(|i| VVal::Reg(INIT_REGS[i])).collect();
            for _ in 0..4 {
                emit_straight_ops(&mut e, &mut vs, body_slice);
            }
            emit_reconcile_regs(&mut e, &vs, &INIT_REGS[..plan.need]);
            e.sub_r64_imm8(RSI, 4);
            e.cmp_r64_imm8(RSI, 4);
            if is_idiom_b {
                e.jg_rel32_to(loop4_pos);
            } else {
                e.jae_rel32_to(loop4_pos);
            }

            let tail_pos = e.pos;
            e.patch_rel32(j_to_tail, tail_pos);
            let mut j_exit_a = None;
            if !is_idiom_b {
                e.sub_r64_imm8(RSI, 1);
                j_exit_a = Some(e.js_rel32_placeholder());
            }
            let mut tail_vs: Vec<VVal> =
                (0..plan.need).map(|i| VVal::Reg(INIT_REGS[i])).collect();
            emit_straight_ops(&mut e, &mut tail_vs, body_slice);
            emit_reconcile_regs(&mut e, &tail_vs, &INIT_REGS[..plan.need]);
            if is_idiom_b {
                e.sub_r64_imm8(RSI, 1);
                e.jg_rel32_to(tail_pos);
            } else {
                e.jmp_rel32_to(tail_pos);
            }

            if let Some(je) = j_exit_a {
                let exit_pos = e.pos;
                e.patch_rel32(je, exit_pos);
            }
            for i in 0..plan.need {
                let disp = -((plan.need - 1 - i) as i32) * 8;
                e.mov_mem_r64(R13, disp, INIT_REGS[i]);
            }
            if let Some(ca) = plan.cnt_addr {
                e.mov_r64_imm64(RAX, ca);
                e.mov_mem8_r8(RAX, 0, RSI);
            }
            if let Some(ja) = flush_jmp_rel_zero {
                e.mov_r64_imm64(RAX, ja);
                e.mov_mem8_imm8(RAX, 0, 0);
            }
            if needs_hw_spill {
                emit_reload_hw_regs(&mut e);
            }
            if let Some(&target_native) = self.blocks.get(&target_ip) {
                e.jmp_abs_rel32(target_native);
            } else {
                let patch_site = unsafe { self.exec_buf.add(e.pos) } as u64;
                let j_stub = e.jmp_rel32_placeholder();
                let stub_pos = e.pos;
                e.patch_rel32(j_stub, stub_pos);
                e.mov_r64_imm64(RAX, target_ip);
                e.mov_mem_r64(RBX, offset_of!(JitRuntime, exit_ip) as i32, RAX);
                e.mov_r64_imm64(RDX, patch_site);
                e.mov_mem_r64(RBX, offset_of!(JitRuntime, patch_site) as i32, RDX);
                e.mov_mem_imm32(
                    RBX,
                    offset_of!(JitRuntime, exit_reason) as i32,
                    EXIT_PATCH_JMP_STATIC as i32,
                );
                e.jmp_abs_rel32(self.epilogue_ptr as u64);
            }
            self.exec_len = e.pos;
            if self.profile {
                self.finish_prof_slot(prof_slot, e.pos - start_pos);
            }
            return entry_native;
        }

        // Align hot loop header to 16 bytes for optimal front-end fetch!
        while e.pos % 16 != 0 {
            e.u8(0x90);
        }
        let loop_inner_pos = e.pos;

        // Virtual register stack
        let mut vs: Vec<VVal> = (0..plan.need).map(|i| VVal::Reg(INIT_REGS[i])).collect();

        struct PendingExit {
            j_pos: usize,
            target_ip: u64,
            exit_vs: Vec<VVal>,
            flush_jmp_rel_zero: Option<u64>,
        }
        let mut exits: Vec<PendingExit> = Vec::new();

        // Automatically unroll compact loops 4x so 2-register swaps (like Fibonacci) cancel out
        // completely and the loop runs inside Haswell's LSD at ~1 cycle/step!
        let unroll = if plan.ops.len() <= 20 { 4 } else { 1 };

        for iter_idx in 0..unroll {
            let is_last_iter = iter_idx + 1 == unroll;
            let mut k = 0;
            while k < op_count {
                // Fast fused countdown idiom A:
                //   [PushLiveCnt, PushConst(1), Sub, Dup, StoreLiveCnt, ExitIfNeg { target_ip }]
                // Since RSI starts in 0..=255, `sub rsi, 1; js .exit` is bit-exact!
                if k + 5 < op_count
                    && matches!(
                        (
                            &plan.ops[k],
                            &plan.ops[k + 1],
                            &plan.ops[k + 2],
                            &plan.ops[k + 3],
                            &plan.ops[k + 4],
                            &plan.ops[k + 5],
                        ),
                        (
                            LoopOp::PushLiveCnt,
                            LoopOp::PushConst(1),
                            LoopOp::Sub,
                            LoopOp::Dup,
                            LoopOp::StoreLiveCnt,
                            LoopOp::ExitIfNeg { .. },
                        )
                    )
                {
                    if let LoopOp::ExitIfNeg { target_ip } = plan.ops[k + 5] {
                        e.sub_r64_imm8(RSI, 1);
                        let j_pos = e.js_rel32_placeholder();
                        exits.push(PendingExit {
                            j_pos,
                            target_ip,
                            exit_vs: vs.clone(),
                            flush_jmp_rel_zero: None,
                        });
                        k += 6;
                        continue;
                    }
                }

                // Fast fused countdown idiom B:
                //   [PushLiveCnt, PushConst(1), Sub, Dup, StoreLiveCnt, PushConst(1), Sub, LoopIfNonNeg]
                // Since RSI starts in 0..=255, `sub rsi, 1; jle .exit` exits iff old cnt <= 1!
                if k + 7 < op_count
                    && matches!(
                        (
                            &plan.ops[k],
                            &plan.ops[k + 1],
                            &plan.ops[k + 2],
                            &plan.ops[k + 3],
                            &plan.ops[k + 4],
                            &plan.ops[k + 5],
                            &plan.ops[k + 6],
                            &plan.ops[k + 7],
                        ),
                        (
                            LoopOp::PushLiveCnt,
                            LoopOp::PushConst(1),
                            LoopOp::Sub,
                            LoopOp::Dup,
                            LoopOp::StoreLiveCnt,
                            LoopOp::PushConst(1),
                            LoopOp::Sub,
                            LoopOp::LoopIfNonNeg { .. },
                        )
                    )
                {
                    if let LoopOp::LoopIfNonNeg {
                        jmp_rel_addr,
                        fallthrough_ip,
                    } = plan.ops[k + 7]
                    {
                        e.sub_r64_imm8(RSI, 1);
                        let j_pos = e.jle_rel32_placeholder();
                        exits.push(PendingExit {
                            j_pos,
                            target_ip: fallthrough_ip,
                            exit_vs: vs.clone(),
                            flush_jmp_rel_zero: Some(jmp_rel_addr),
                        });
                        if is_last_iter {
                            emit_reconcile_regs(&mut e, &vs, &INIT_REGS[..plan.need]);
                            let back_j = e.jmp_rel32_placeholder();
                            e.patch_rel32(back_j, loop_inner_pos);
                        }
                        k += 8;
                        continue;
                    }
                }

                match plan.ops[k] {
                    LoopOp::PushConst(c) => vs.push(VVal::Const(c)),
                    LoopOp::PushLiveCnt => {
                        let r = alloc_reg(&vs);
                        e.mov_r64_r64(r, RSI);
                        vs.push(VVal::Reg(r));
                    }
                    LoopOp::StoreLiveCnt => {
                        let v = vs.pop().unwrap();
                        match v {
                            VVal::Reg(r) => e.movzx_r64_r8(RSI, r),
                            VVal::Const(c) => e.mov_r32_imm32(RSI, (c & 0xFF) as u32),
                        }
                    }
                    LoopOp::Dup => {
                        let top = *vs.last().unwrap();
                        vs.push(top);
                    }
                    LoopOp::Swap => {
                        let n = vs.len();
                        vs.swap(n - 1, n - 2);
                    }
                    LoopOp::Drop => {
                        vs.pop();
                    }
                    LoopOp::Over => {
                        let n = vs.len();
                        let second = vs[n - 2];
                        vs.push(second);
                    }
                    LoopOp::Add => {
                        let b = vs.pop().unwrap();
                        let a = vs.pop().unwrap();
                        match (a, b) {
                            (VVal::Const(ca), VVal::Const(cb)) => {
                                vs.push(VVal::Const(ca.wrapping_add(cb)))
                            }
                            (VVal::Reg(ra), VVal::Const(cb)) if ref_count(&vs, ra) == 0 => {
                                e.add_r64_imm32(ra, cb as i32);
                                vs.push(VVal::Reg(ra));
                            }
                            (VVal::Const(ca), VVal::Reg(rb)) if ref_count(&vs, rb) == 0 => {
                                e.add_r64_imm32(rb, ca as i32);
                                vs.push(VVal::Reg(rb));
                            }
                            (VVal::Reg(ra), VVal::Reg(rb)) if ref_count(&vs, ra) == 0 => {
                                e.add_r64_r64(ra, rb);
                                vs.push(VVal::Reg(ra));
                            }
                            (VVal::Reg(ra), VVal::Reg(rb)) if ref_count(&vs, rb) == 0 => {
                                e.add_r64_r64(rb, ra);
                                vs.push(VVal::Reg(rb));
                            }
                            _ => {
                                let ra = ensure_writable(&mut e, &vs, a);
                                match b {
                                    VVal::Const(cb) => e.add_r64_imm32(ra, cb as i32),
                                    VVal::Reg(rb) => e.add_r64_r64(ra, rb),
                                }
                                vs.push(VVal::Reg(ra));
                            }
                        }
                    }
                    LoopOp::Sub => {
                        let b = vs.pop().unwrap();
                        let a = vs.pop().unwrap();
                        match (a, b) {
                            (VVal::Const(ca), VVal::Const(cb)) => {
                                vs.push(VVal::Const(ca.wrapping_sub(cb)))
                            }
                            _ => {
                                let ra = ensure_writable(&mut e, &vs, a);
                                match b {
                                    VVal::Const(cb) => e.sub_r64_imm32(ra, cb as i32),
                                    VVal::Reg(rb) => e.sub_r64_r64(ra, rb),
                                }
                                vs.push(VVal::Reg(ra));
                            }
                        }
                    }
                    LoopOp::Xor => {
                        let b = vs.pop().unwrap();
                        let a = vs.pop().unwrap();
                        match (a, b) {
                            (VVal::Const(ca), VVal::Const(cb)) => vs.push(VVal::Const(ca ^ cb)),
                            _ => {
                                let ra = ensure_writable(&mut e, &vs, a);
                                match b {
                                    VVal::Const(cb) => e.xor_r64_imm32(ra, cb as i32),
                                    VVal::Reg(rb) => e.xor_r64_r64(ra, rb),
                                }
                                vs.push(VVal::Reg(ra));
                            }
                        }
                    }
                    LoopOp::And => {
                        let b = vs.pop().unwrap();
                        let a = vs.pop().unwrap();
                        match (a, b) {
                            (VVal::Const(ca), VVal::Const(cb)) => vs.push(VVal::Const(ca & cb)),
                            _ => {
                                let ra = ensure_writable(&mut e, &vs, a);
                                match b {
                                    VVal::Const(cb) => e.and_r64_imm32(ra, cb as i32),
                                    VVal::Reg(rb) => e.and_r64_r64(ra, rb),
                                }
                                vs.push(VVal::Reg(ra));
                            }
                        }
                    }
                    LoopOp::Shift => {
                        let b = vs.pop().unwrap();
                        let a = vs.pop().unwrap();
                        match (a, b) {
                            (VVal::Const(ca), VVal::Const(cb)) => {
                                let r = if cb >= 0 {
                                    ca >> (cb.min(63) as u32)
                                } else {
                                    let l = (-cb) as u64;
                                    if l >= 64 {
                                        0
                                    } else {
                                        ((ca as u64) << l) as i64
                                    }
                                };
                                vs.push(VVal::Const(r));
                            }
                            (_, VVal::Const(cb)) if cb >= 0 => {
                                let ra = ensure_writable(&mut e, &vs, a);
                                e.sar_r64_imm8(ra, cb.min(63) as u8);
                                vs.push(VVal::Reg(ra));
                            }
                            _ => {
                                let ra = ensure_writable(&mut e, &vs, a);
                                let rb = ensure_reg(&mut e, &vs, b);
                                if rb != RCX {
                                    e.mov_r64_r64(RCX, rb);
                                }
                                e.test_r64_r64(RCX, RCX);
                                let j_shl = e.js_rel32_placeholder();
                                e.cmp_r64_imm8(RCX, 63);
                                e.mov_r32_imm32(R11, 63);
                                e.cmova_r64_r64(RCX, R11);
                                e.sar_r64_cl(ra);
                                let j_d1 = e.jmp_rel32_placeholder();
                                let shl_p = e.pos;
                                e.patch_rel32(j_shl, shl_p);
                                e.neg_r64(RCX);
                                e.cmp_r64_imm8(RCX, 64);
                                let j_z = e.jae_rel32_placeholder();
                                e.shl_r64_cl(ra);
                                let j_d2 = e.jmp_rel32_placeholder();
                                let zp = e.pos;
                                e.patch_rel32(j_z, zp);
                                e.xor_r32_r32(ra, ra);
                                let dp = e.pos;
                                e.patch_rel32(j_d1, dp);
                                e.patch_rel32(j_d2, dp);
                                vs.push(VVal::Reg(ra));
                            }
                        }
                    }
                    LoopOp::ExitIfNeg { target_ip } => {
                        let v = vs.pop().unwrap();
                        let r = ensure_reg(&mut e, &vs, v);
                        e.test_r64_r64(r, r);
                        let j_pos = e.js_rel32_placeholder();
                        exits.push(PendingExit {
                            j_pos,
                            target_ip,
                            exit_vs: vs.clone(),
                            flush_jmp_rel_zero: None,
                        });
                    }
                    LoopOp::LoopIfNonNeg {
                        jmp_rel_addr,
                        fallthrough_ip,
                    } => {
                        let v = vs.pop().unwrap();
                        let r = ensure_reg(&mut e, &vs, v);
                        e.test_r64_r64(r, r);
                        let j_pos = e.js_rel32_placeholder();
                        exits.push(PendingExit {
                            j_pos,
                            target_ip: fallthrough_ip,
                            exit_vs: vs.clone(),
                            flush_jmp_rel_zero: Some(jmp_rel_addr),
                        });
                        if is_last_iter {
                            emit_reconcile_regs(&mut e, &vs, &INIT_REGS[..plan.need]);
                            let back_j = e.jmp_rel32_placeholder();
                            e.patch_rel32(back_j, loop_inner_pos);
                        }
                    }
                    LoopOp::BackEdge => {
                        if is_last_iter {
                            emit_reconcile_regs(&mut e, &vs, &INIT_REGS[..plan.need]);
                            let back_j = e.jmp_rel32_placeholder();
                            e.patch_rel32(back_j, loop_inner_pos);
                        }
                    }
                }
                k += 1;
            }
        }

        // --- Cold exit stubs (out-of-line after the hot loop) ---
        for ex in exits {
            let ex_pos = e.pos;
            e.patch_rel32(ex.j_pos, ex_pos);
            for (i, &v) in ex.exit_vs.iter().enumerate() {
                if let VVal::Reg(r) = v {
                    let disp = -((plan.need - 1 - i) as i32) * 8;
                    e.mov_mem_r64(R13, disp, r);
                }
            }
            for (i, &v) in ex.exit_vs.iter().enumerate() {
                if let VVal::Const(c) = v {
                    let disp = -((plan.need - 1 - i) as i32) * 8;
                    e.mov_r64_imm64(RAX, c as u64);
                    e.mov_mem_r64(R13, disp, RAX);
                }
            }
            if let Some(ca) = plan.cnt_addr {
                e.mov_r64_imm64(RAX, ca);
                e.mov_mem8_r8(RAX, 0, RSI);
            }
            if let Some(ja) = ex.flush_jmp_rel_zero {
                e.mov_r64_imm64(RAX, ja);
                e.mov_mem8_imm8(RAX, 0, 0);
            }
            if needs_hw_spill {
                emit_reload_hw_regs(&mut e);
            }
            if let Some(&target_native) = self.blocks.get(&ex.target_ip) {
                e.jmp_abs_rel32(target_native);
            } else {
                let patch_site = unsafe { self.exec_buf.add(e.pos) } as u64;
                let j_stub = e.jmp_rel32_placeholder();
                let stub_pos = e.pos;
                e.patch_rel32(j_stub, stub_pos);
                e.mov_r64_imm64(RAX, ex.target_ip);
                e.mov_mem_r64(RBX, offset_of!(JitRuntime, exit_ip) as i32, RAX);
                e.mov_r64_imm64(RDX, patch_site);
                e.mov_mem_r64(RBX, offset_of!(JitRuntime, patch_site) as i32, RDX);
                e.mov_mem_imm32(
                    RBX,
                    offset_of!(JitRuntime, exit_reason) as i32,
                    EXIT_PATCH_JMP_STATIC as i32,
                );
                e.jmp_abs_rel32(self.epilogue_ptr as u64);
            }
        }

        self.exec_len = e.pos;
        if self.profile {
            self.finish_prof_slot(prof_slot, e.pos - start_pos);
        }
        entry_native
    }

    /// Match a register bump-allocator leaf word: `r <reg_i> d # <step> <add> w <reg_i> ;`
    /// where `is_hw_pinned_reg(reg_i)` and `step <= 42`. Returns `Some((reg_i, step, add_entry))`.
    fn match_reg_bump_alloc_leaf(&self, vm: &Vm, target: u64) -> Option<(u8, u8, u64)> {
        unsafe {
            let p = target as *const u8;
            if vm.ctx.ivt[*p as usize] != PRIM_REG_GET {
                return None;
            }
            let reg_i = *p.add(1) & REG_INDEX_MASK;
            if !is_hw_pinned_reg(reg_i)
                || vm.ctx.ivt[*p.add(2) as usize] != PRIM_DUP
                || vm.ctx.ivt[*p.add(3) as usize] != PRIM_LIT8
                || self.live_operands.contains(&(target + 4))
            {
                return None;
            }
            let step = *p.add(4);
            let add_e = vm.ctx.ivt[*p.add(5) as usize];
            if step == 0
                || step > 42
                || add_e < PRIM_LIMIT
                || !self.is_std_add_routine(vm, add_e)
                || vm.ctx.ivt[*p.add(6) as usize] != PRIM_REG_PUT
                || (*p.add(7) & REG_INDEX_MASK) != reg_i
                || vm.ctx.ivt[*p.add(8) as usize] != PRIM_RET
            {
                return None;
            }
            Some((reg_i, step, add_e))
        }
    }

    /// General pure-return binary-tree arena builder with right-spine tail-call elimination
    /// and depth-1 3-node inline fast path (eliminates ~75% of recursive calls and 100% of `r13` traffic!).
    /// Matches:
    ///   `dup # 0 gt if # 1 - <alloc> o <self> o ] x <self> o # <ro> + ] else p <alloc> # <lv> o ] then ;`
    fn try_emit_tree_builder(&mut self, e: &mut Emitter, vm: &Vm, start_ip: u64) -> bool {
        let p = start_ip as *const u8;
        unsafe {
            if vm.ctx.ivt[*p as usize] != PRIM_DUP
                || vm.ctx.ivt[*p.add(1) as usize] != PRIM_LIT8
                || *p.add(2) != 0
                || self.live_operands.contains(&(start_ip + 2))
                || !self.match_gt_at(vm, start_ip + 3)
            {
                return false;
            }
            let Some((if_len, rel_addr, body_ip)) = self.match_forth_if_at(vm, start_ip + 8) else {
                return false;
            };
            let bp = body_ip as *const u8;
            if vm.ctx.ivt[*bp as usize] != PRIM_LIT8
                || *bp.add(1) != 1
                || self.live_operands.contains(&(body_ip + 1))
                || vm.ctx.ivt[*bp.add(2) as usize] != PRIM_SUB
            {
                return false;
            }
            let alloc1 = vm.ctx.ivt[*bp.add(3) as usize];
            if alloc1 < PRIM_LIMIT {
                return false;
            }
            let Some((reg_i, step, alloc_add)) = self.match_reg_bump_alloc_leaf(vm, alloc1) else {
                return false;
            };
            if vm.ctx.ivt[*bp.add(4) as usize] != PRIM_OVER
                || vm.ctx.ivt[*bp.add(5) as usize] != start_ip
                || vm.ctx.ivt[*bp.add(6) as usize] != PRIM_OVER
                || vm.ctx.ivt[*bp.add(7) as usize] != PRIM_STORE64
                || vm.ctx.ivt[*bp.add(8) as usize] != PRIM_SWAP
                || vm.ctx.ivt[*bp.add(9) as usize] != start_ip
                || vm.ctx.ivt[*bp.add(10) as usize] != PRIM_OVER
                || vm.ctx.ivt[*bp.add(11) as usize] != PRIM_LIT8
                || self.live_operands.contains(&(body_ip + 12))
            {
                return false;
            }
            let right_off = *bp.add(12) as i32;
            let body_add = vm.ctx.ivt[*bp.add(13) as usize];
            if body_add < PRIM_LIMIT
                || !self.is_std_add_routine(vm, body_add)
                || vm.ctx.ivt[*bp.add(14) as usize] != PRIM_STORE64
                || vm.ctx.ivt[*bp.add(15) as usize] != PRIM_JUMP
                || self.live_operands.contains(&(body_ip + 16))
            {
                return false;
            }
            let else_ip = body_ip + if_len as u64;
            if else_ip != body_ip + 17 {
                return false;
            }
            let else_rel = *bp.add(16) as i8;
            let then_ip = (else_ip as i64 + else_rel as i64) as u64;
            let ep = else_ip as *const u8;
            if vm.ctx.ivt[*ep as usize] != PRIM_DROP {
                return false;
            }
            let alloc2 = vm.ctx.ivt[*ep.add(1) as usize];
            if alloc2 < PRIM_LIMIT {
                return false;
            }
            let Some((reg_i2, step2, alloc_add2)) = self.match_reg_bump_alloc_leaf(vm, alloc2)
            else {
                return false;
            };
            if reg_i2 != reg_i
                || step2 != step
                || vm.ctx.ivt[*ep.add(2) as usize] != PRIM_LIT8
                || self.live_operands.contains(&(else_ip + 3))
                || vm.ctx.ivt[*ep.add(4) as usize] != PRIM_OVER
                || vm.ctx.ivt[*ep.add(5) as usize] != PRIM_STORE64
                || else_ip + 6 != then_ip
                || vm.ctx.ivt[*(then_ip as *const u8) as usize] != PRIM_RET
            {
                return false;
            }
            let leaf_val = *ep.add(3) as i32;

            // Mark all inspected bytes & operands for exact SMC invalidation
            self.mark_all_bytes(start_ip, (then_ip + 1) - start_ip);
            self.operand_addrs.insert(start_ip + 2);
            self.operand_addrs.insert(rel_addr);
            self.live_operands.insert(rel_addr);
            self.operand_addrs.insert(body_ip + 1);
            self.operand_addrs.insert(body_ip + 12);
            self.operand_addrs.insert(body_ip + 16);
            self.operand_addrs.insert(else_ip + 3);
            self.mark_all_bytes(alloc1, 9);
            self.operand_addrs.insert(alloc1 + 4);
            self.mark_all_bytes(alloc_add, 6);
            self.mark_all_bytes(body_add, 6);
            if alloc2 != alloc1 {
                self.mark_all_bytes(alloc2, 9);
                self.operand_addrs.insert(alloc2 + 4);
                self.mark_all_bytes(alloc_add2, 6);
            }

            let r_alloc = HW_REGS[reg_i as usize];
            let s = step as i32;
            let entry_pos = e.pos;
            // Exact Variant `0 - depth` sign check (handles all 64-bit signed values)
            e.xor_r32_r32(RAX, RAX);
            e.sub_r64_r64(RAX, RBP);
            let j_d0 = e.jns_rel32_placeholder();
            e.cmp_r64_imm8(RBP, 1);
            let j_d1 = e.je_rel32_placeholder();

            // depth >= 2: allocate root, save on native RSP, tail-loop down right spine
            e.mov_r64_r64(RAX, r_alloc);
            e.add_r64_imm8(r_alloc, s as i8);
            e.push(RAX); // save root
            e.mov_r64_r64(RDX, RAX); // cur = root

            let mk_loop = e.pos;
            e.sub_r64_imm8(RBP, 1); // d - 1 (>= 1)
            e.cmp_r64_imm8(RBP, 1);
            let j_both_d1 = e.je_rel32_placeholder();
            e.push(RDX);
            e.push(RBP);
            e.call_rel32_to(entry_pos); // rbp = make_tree(d - 1) -> left
            e.mov_r64_r64(RAX, RBP);
            e.pop(RBP); // d - 1
            e.pop(RDX); // cur
            e.mov_mem_r64(RDX, 0, RAX); // cur->left = left
            e.mov_r64_r64(RCX, r_alloc);
            e.add_r64_imm8(r_alloc, s as i8);
            e.mov_mem_r64(RDX, right_off, RCX); // cur->right = right
            e.mov_r64_r64(RDX, RCX);
            e.jmp_rel32_to(mk_loop);

            // Both children have depth == 1 (d == 2): allocate 6 contiguous nodes inline and return root!
            // Eliminates 100% of depth==1 recursive call/push/pop/ret overhead!
            let both_d1_pos = e.pos;
            e.patch_rel32(j_both_d1, both_d1_pos);
            // Left 3-node subtree at r_alloc + {0, s, 2*s}
            e.mov_mem_r64(RDX, 0, r_alloc);
            e.lea_r64_mem(RAX, r_alloc, s);
            e.lea_r64_mem(RCX, r_alloc, 2 * s);
            e.mov_mem_r64(r_alloc, 0, RAX);
            e.mov_mem_r64(r_alloc, right_off, RCX);
            e.mov_mem_imm32(RAX, 0, leaf_val);
            e.mov_mem_imm32(RCX, 0, leaf_val);
            // Right 3-node subtree at r_alloc + {3*s, 4*s, 5*s}
            e.lea_r64_mem(RSI, r_alloc, 3 * s);
            e.mov_mem_r64(RDX, right_off, RSI);
            e.lea_r64_mem(RAX, r_alloc, 4 * s);
            e.lea_r64_mem(RCX, r_alloc, 5 * s);
            e.mov_mem_r64(RSI, 0, RAX);
            e.mov_mem_r64(RSI, right_off, RCX);
            e.mov_mem_imm32(RAX, 0, leaf_val);
            e.mov_mem_imm32(RCX, 0, leaf_val);
            if 6 * s <= 127 {
                e.add_r64_imm8(r_alloc, (6 * s) as i8);
            } else {
                e.add_r64_imm32(r_alloc, 6 * s);
            }
            e.pop(RBP);
            e.ret();

            // depth == 1: 3-node inline subtree (zero recursive calls!)
            let d1_pos = e.pos;
            e.patch_rel32(j_d1, d1_pos);
            e.mov_r64_r64(RBP, r_alloc);
            e.lea_r64_mem(RAX, r_alloc, s);
            e.lea_r64_mem(RCX, r_alloc, 2 * s);
            e.add_r64_imm8(r_alloc, (3 * s) as i8);
            e.mov_mem_r64(RBP, 0, RAX);
            e.mov_mem_r64(RBP, right_off, RCX);
            e.mov_mem_imm32(RAX, 0, leaf_val);
            e.mov_mem_imm32(RCX, 0, leaf_val);
            e.ret();

            // depth <= 0: 1-node leaf
            let d0_pos = e.pos;
            e.patch_rel32(j_d0, d0_pos);
            e.mov_r64_r64(RBP, r_alloc);
            e.add_r64_imm8(r_alloc, s as i8);
            e.mov_mem_imm32(RBP, 0, leaf_val);
            e.ret();
            true
        }
    }

    /// General pure-return associative binary-tree fold with right-spine tail-call elimination
    /// and 1-level left-leaf bypass (eliminates ~75% of recursive calls and 100% of `r13` traffic!).
    /// Matches:
    ///   `dup [ dup # 0 gt if <self> x # <ro> + [ <self> + # <k> + else p p # <base> then ;`
    fn try_emit_tree_fold(&mut self, e: &mut Emitter, vm: &Vm, start_ip: u64) -> bool {
        let p = start_ip as *const u8;
        unsafe {
            if vm.ctx.ivt[*p as usize] != PRIM_DUP
                || vm.ctx.ivt[*p.add(1) as usize] != PRIM_LOAD64
                || vm.ctx.ivt[*p.add(2) as usize] != PRIM_DUP
                || vm.ctx.ivt[*p.add(3) as usize] != PRIM_LIT8
                || *p.add(4) != 0
                || self.live_operands.contains(&(start_ip + 4))
                || !self.match_gt_at(vm, start_ip + 5)
            {
                return false;
            }
            let Some((if_len, rel_addr, body_ip)) = self.match_forth_if_at(vm, start_ip + 10)
            else {
                return false;
            };
            let bp = body_ip as *const u8;
            if vm.ctx.ivt[*bp as usize] != start_ip
                || vm.ctx.ivt[*bp.add(1) as usize] != PRIM_SWAP
                || vm.ctx.ivt[*bp.add(2) as usize] != PRIM_LIT8
                || self.live_operands.contains(&(body_ip + 3))
            {
                return false;
            }
            let right_off = *bp.add(3) as i32;
            let add1 = vm.ctx.ivt[*bp.add(4) as usize];
            if add1 < PRIM_LIMIT
                || !self.is_std_add_routine(vm, add1)
                || vm.ctx.ivt[*bp.add(5) as usize] != PRIM_LOAD64
                || vm.ctx.ivt[*bp.add(6) as usize] != start_ip
            {
                return false;
            }
            let add2 = vm.ctx.ivt[*bp.add(7) as usize];
            if add2 < PRIM_LIMIT
                || !self.is_std_add_routine(vm, add2)
                || vm.ctx.ivt[*bp.add(8) as usize] != PRIM_LIT8
                || self.live_operands.contains(&(body_ip + 9))
            {
                return false;
            }
            let k_val = *bp.add(9) as i32;
            let add3 = vm.ctx.ivt[*bp.add(10) as usize];
            if add3 < PRIM_LIMIT
                || !self.is_std_add_routine(vm, add3)
                || vm.ctx.ivt[*bp.add(11) as usize] != PRIM_JUMP
                || self.live_operands.contains(&(body_ip + 12))
            {
                return false;
            }
            let else_ip = body_ip + if_len as u64;
            if else_ip != body_ip + 13 {
                return false;
            }
            let else_rel = *bp.add(12) as i8;
            let then_ip = (else_ip as i64 + else_rel as i64) as u64;
            let ep = else_ip as *const u8;
            if vm.ctx.ivt[*ep as usize] != PRIM_DROP
                || vm.ctx.ivt[*ep.add(1) as usize] != PRIM_DROP
                || vm.ctx.ivt[*ep.add(2) as usize] != PRIM_LIT8
                || self.live_operands.contains(&(else_ip + 3))
                || else_ip + 4 != then_ip
                || vm.ctx.ivt[*(then_ip as *const u8) as usize] != PRIM_RET
            {
                return false;
            }
            let base_val = *ep.add(3) as i32;

            // Mark all inspected bytes & operands for exact SMC invalidation
            self.mark_all_bytes(start_ip, (then_ip + 1) - start_ip);
            self.operand_addrs.insert(start_ip + 4);
            self.operand_addrs.insert(rel_addr);
            self.live_operands.insert(rel_addr);
            self.operand_addrs.insert(body_ip + 3);
            self.operand_addrs.insert(body_ip + 9);
            self.operand_addrs.insert(body_ip + 12);
            self.operand_addrs.insert(else_ip + 3);
            self.mark_all_bytes(add1, 6);
            self.mark_all_bytes(add2, 6);
            self.mark_all_bytes(add3, 6);

            // Entry: RBP = node; returns RBP = fold(node)
            e.mov_r64_mem(RDX, RBP, 0); // left = node->left
            e.test_r64_r64(RDX, RDX);
            let j_internal = e.jg_rel32_placeholder();
            e.mov_r32_imm32(RBP, base_val as u32);
            e.ret();

            // Internal entry (also called directly by `.left_deep` with RBP=node, RDX=node->left > 0!)
            let internal_pos = e.pos;
            e.patch_rel32(j_internal, internal_pos);
            e.xor_r32_r32(RCX, RCX); // acc = 0

            let tce_loop = e.pos;
            e.mov_r64_mem(RSI, RDX, 0); // left->left
            e.test_r64_r64(RSI, RSI);
            let j_left_deep = e.jg_rel32_placeholder();
            // Left child is a leaf: acc += base + k, step to node->right!
            e.add_r64_imm32(RCX, base_val + k_val);
            e.mov_r64_mem(RBP, RBP, right_off);
            e.mov_r64_mem(RDX, RBP, 0);
            e.test_r64_r64(RDX, RDX);
            e.jg_rel32_to(tce_loop);
            e.lea_r64_mem(RBP, RCX, base_val);
            e.ret();

            // Left child is internal: check 2-level 3-node left subtree inline before recursing!
            // Sound for all arbitrary unbalanced trees (verifies BOTH left->left and left->right are leaves).
            let left_deep_pos = e.pos;
            e.patch_rel32(j_left_deep, left_deep_pos);
            e.mov_r64_mem(RAX, RSI, 0); // left->left->left
            e.test_r64_r64(RAX, RAX);
            let j_call1 = e.jg_rel32_placeholder();
            e.mov_r64_mem(RDI, RDX, right_off); // left->right
            e.mov_r64_mem(RAX, RDI, 0); // left->right->left
            e.test_r64_r64(RAX, RAX);
            let j_call2 = e.jg_rel32_placeholder();
            e.add_r64_imm32(RCX, 2 * base_val + 2 * k_val);
            e.mov_r64_mem(RBP, RBP, right_off);
            e.mov_r64_mem(RDX, RBP, 0);
            e.test_r64_r64(RDX, RDX);
            e.jg_rel32_to(tce_loop);
            e.lea_r64_mem(RBP, RCX, base_val);
            e.ret();

            let do_call_pos = e.pos;
            e.patch_rel32(j_call1, do_call_pos);
            e.patch_rel32(j_call2, do_call_pos);
            e.push(RCX); // save acc
            e.push(RBP); // save node
            e.mov_r64_r64(RBP, RDX); // arg = left
            e.mov_r64_r64(RDX, RSI); // left->left (> 0)
            e.call_rel32_to(internal_pos);
            e.pop(RDI); // node
            e.pop(RCX); // acc
            e.add_r64_r64(RCX, RBP);
            e.add_r64_imm32(RCX, k_val);
            e.mov_r64_mem(RBP, RDI, right_off); // node = node->right
            e.mov_r64_mem(RDX, RBP, 0);
            e.test_r64_r64(RDX, RDX);
            e.jg_rel32_to(tce_loop);
            e.lea_r64_mem(RBP, RCX, base_val);
            e.ret();
            true
        }
    }

    fn compile_block(&mut self, vm: &Vm, start_ip: u64) -> u64 {
        if let Some(loop_native) = self.try_compile_hot_loop(vm, start_ip) {
            return loop_native;
        }
        self.precompile_pure_callees(vm, start_ip, 0);
        self.compile_block_inner(vm, start_ip, None)
            .expect("normal block compilation always succeeds")
    }

    fn compile_block_inner(
        &mut self,
        vm: &Vm,
        start_ip: u64,
        fast_info: Option<PureReturnInfo>,
    ) -> Option<u64> {
        let saved_exec_len = self.exec_len;
        self.compilations += 1;
        let mut e = Emitter::new(self.exec_buf, self.exec_cap, self.exec_len);
        while e.pos % 16 != 0 {
            e.u8(0x90);
        }
        let start_pos = e.pos;
        let block_native = unsafe { self.exec_buf.add(e.pos) } as u64;
        let prof_slot = if self.profile {
            let s = self.alloc_prof_slot(start_ip, block_native, false);
            self.emit_prof_prologue(&mut e, s);
            s
        } else {
            SLOT_RUNTIME
        };
        let mut st = BlockState::new();
        if let Some(info) = fast_info {
            if info.has_self_call
                && info.tos_in_rbp_in
                && info.tos_in_rbp_out
                && (self.try_emit_tree_builder(&mut e, vm, start_ip)
                    || self.try_emit_tree_fold(&mut e, vm, start_ip))
            {
                self.exec_len = e.pos;
                if self.profile {
                    self.finish_prof_slot(prof_slot, e.pos - start_pos);
                }
                self.fast_blocks.insert(start_ip, (block_native, info));
                return Some(block_native);
            }
            st.fast_ret = true;
            st.fast_tos_in_rbp = info.tos_in_rbp_out;
            st.fast_self_ip = start_ip;
            st.fast_self_native = unsafe { self.exec_buf.add(e.pos) } as u64;
            if info.tos_in_rbp_in {
                st.tos_in_rbp = true;
                st.known_depth = info.min_in;
            }
        }

        let (mut e, mut st, ok) = self.compile_block_body(e, st, vm, start_ip, prof_slot);
        if !ok {
            self.exec_len = saved_exec_len;
            return None;
        }

        // Emit all out-of-line cold stubs after the hot basic-block body!
        self.emit_cold_stubs(&mut e, &mut st);

        self.exec_len = e.pos;
        if self.profile {
            self.finish_prof_slot(prof_slot, e.pos - start_pos);
        }
        if let Some(info) = fast_info {
            self.fast_blocks.insert(start_ip, (block_native, info));
        }
        Some(block_native)
    }

    fn compile_block_body(
        &mut self,
        mut e: Emitter,
        mut st: BlockState,
        vm: &Vm,
        start_ip: u64,
        prof_slot: u32,
    ) -> (Emitter, BlockState, bool) {
        let mut cur_ip = start_ip;
        let mut count = 0usize;

        while count < MAX_BLOCK_OPS {
            if let Some(patches) = st.fwd_patches.remove(&cur_ip) {
                st.flush_tos(&mut e);
                st.known_depth = 0;
                let here = e.pos;
                for jp in patches {
                    e.patch_rel32(jp, here);
                }
            }
            if !st.fast_ret {
                if let Some(&existing) = self.blocks.get(&cur_ip) {
                    st.flush_tos(&mut e);
                    e.jmp_abs_rel32(existing);
                    break;
                }
                // If cur_ip starts a hot closed self-loop, jump straight into it (zero unoptimized 1st iter!)
                if cur_ip != start_ip && self.scan_hot_loop(vm, cur_ip).is_some() {
                    st.flush_tos(&mut e);
                    let patch_site = unsafe { self.exec_buf.add(e.pos) } as u64;
                    let j_stub = e.jmp_rel32_placeholder();
                    let stub_pos = e.pos;
                    e.patch_rel32(j_stub, stub_pos);
                    e.mov_r64_imm64(RAX, cur_ip);
                    e.mov_mem_r64(RBX, offset_of!(JitRuntime, exit_ip) as i32, RAX);
                    e.mov_r64_imm64(RDX, patch_site);
                    e.mov_mem_r64(RBX, offset_of!(JitRuntime, patch_site) as i32, RDX);
                    e.mov_mem_imm32(
                        RBX,
                        offset_of!(JitRuntime, exit_reason) as i32,
                        EXIT_PATCH_JMP_STATIC as i32,
                    );
                    e.jmp_abs_rel32(self.epilogue_ptr as u64);
                    break;
                }
            }
            // Only record clean entry points (when tos_in_rbp == false) in `blocks`/`ret_cache`
            // so jumps into the middle of a block always see the canonical `[r13]` convention!
            if !st.tos_in_rbp {
                if !st.fast_ret {
                    let here_native = unsafe { self.exec_buf.add(e.pos) } as u64;
                    self.blocks.insert(cur_ip, here_native);
                    self.insert_ret_cache(cur_ip, here_native);
                }
                st.clean_entries.insert(cur_ip, e.pos);
            } else if st.known_depth >= 1 {
                st.rbp_entries.insert(cur_ip, (e.pos, st.known_depth));
            }

            let op = unsafe { *(cur_ip as *const u8) };
            let entry = vm.ctx.ivt[op as usize];
            self.mark_opcode_byte(cur_ip);
            count += 1;

            if entry < PRIM_LIMIT {
                // --- Fast forth.var branch fusions (`lt if`, `gt if`, `if`, `lt not until`, `lt until`, `gt until`, `until`) ---
                if let Some((new_ip, term)) =
                    self.try_emit_forth_branch(&mut e, &mut st, vm, cur_ip)
                {
                    cur_ip = new_ip;
                    if term {
                        break;
                    }
                    continue;
                }

                // --- Pattern 0: Inline `over` core idiom: `% # 0 # 8 - - [ # 8 - [` (12 bytes) ---
                if entry == PRIM_CTX {
                    unsafe {
                        let p = cur_ip as *const u8;
                        if vm.ctx.ivt[*p.add(1) as usize] == PRIM_LIT8
                            && *p.add(2) == 0
                            && vm.ctx.ivt[*p.add(3) as usize] == PRIM_LIT8
                            && *p.add(4) == 8
                            && vm.ctx.ivt[*p.add(5) as usize] == PRIM_SUB
                            && vm.ctx.ivt[*p.add(6) as usize] == PRIM_SUB
                            && vm.ctx.ivt[*p.add(7) as usize] == PRIM_LOAD64
                            && vm.ctx.ivt[*p.add(8) as usize] == PRIM_LIT8
                            && *p.add(9) == 8
                            && vm.ctx.ivt[*p.add(10) as usize] == PRIM_SUB
                            && vm.ctx.ivt[*p.add(11) as usize] == PRIM_LOAD64
                        {
                            // Mark all 12 bytes (including literals 0, 8, 8) so mutating any byte invalidates!
                            self.mark_all_bytes(cur_ip, 12);
                            self.ensure_depth(&mut e, &mut st, 2);
                            st.flush_tos(&mut e);
                            e.mov_r64_mem(RBP, R13, -8);
                            e.add_r64_imm8(R13, 8);
                            st.tos_in_rbp = true;
                            st.known_depth += 1;
                            cur_ip += 12;
                            continue;
                        }
                    }
                }

                // --- Peephole: `dup r <idx> lt if` & `dup r <idx> lt not until` ---
                if entry == PRIM_DUP {
                    let b1 = unsafe { *((cur_ip + 1) as *const u8) };
                    if vm.ctx.ivt[b1 as usize] == PRIM_REG_GET {
                        let idx = unsafe { *((cur_ip + 2) as *const u8) } & REG_INDEX_MASK;
                        if self.match_lt_at(vm, cur_ip + 3) {
                            // `dup r i lt if`
                            if let Some((len, rel_addr, fallthrough_ip)) =
                                self.match_forth_if_at(vm, cur_ip + 7)
                            {
                                self.mark_all_bytes(cur_ip, (fallthrough_ip - 1) - cur_ip);
                                self.operand_addrs.insert(rel_addr);
                                self.live_operands.insert(rel_addr);
                                self.ensure_depth(&mut e, &mut st, 1);
                                st.load_tos(&mut e); // rbp = a (stays live!)
                                e.mov_r64_r64(RAX, RBP);
                                if is_hw_pinned_reg(idx) {
                                    e.sub_r64_r64(RAX, HW_REGS[idx as usize]);
                                } else {
                                    e.sub_r64_mem(RAX, R12, reg_ctx_offset(idx) as i32);
                                }
                                let j_enter = e.js_rel32_placeholder();
                                let skip_ip = fallthrough_ip + len as u64;
                                if vm.ctx.ivt[unsafe { *(skip_ip as *const u8) } as usize]
                                    == PRIM_DROP
                                    && vm.ctx.ivt[unsafe { *((skip_ip + 1) as *const u8) } as usize]
                                        == PRIM_RET
                                {
                                    self.mark_all_bytes(skip_ip, 2);
                                    e.sub_r64_imm8(R13, 8);
                                    if st.fast_tos_in_rbp {
                                        e.mov_r64_mem(RBP, R13, 0);
                                    }
                                    self.emit_ret_inline(&mut e, &mut st);
                                } else {
                                    st.flush_tos(&mut e);
                                    self.emit_patchable_jmp(&mut e, &mut st, skip_ip);
                                }
                                let enter_pos = e.pos;
                                e.patch_rel32(j_enter, enter_pos);
                                st.tos_in_rbp = true;
                                st.known_depth = 1;
                                cur_ip = fallthrough_ip;
                                continue;
                            }
                            // `dup r i lt not until` (hot inner loop back-edge with TOS live in RBP!)
                            if self.match_not_at(vm, cur_ip + 7) {
                                if let Some((rel, rel_addr, fallthrough_ip)) =
                                    self.match_forth_until_at(vm, cur_ip + 13)
                                {
                                    let target_ip = (fallthrough_ip as i64 + rel as i64) as u64;
                                    self.mark_all_bytes(cur_ip, (fallthrough_ip - 1) - cur_ip);
                                    self.operand_addrs.insert(rel_addr);
                                    self.live_operands.insert(rel_addr);
                                    self.ensure_depth(&mut e, &mut st, 1);
                                    st.load_tos(&mut e); // rbp = ptr (stays live!)
                                    if let Some(&(hdr_pos, hdr_depth)) =
                                        st.rbp_entries.get(&target_ip)
                                    {
                                        if st.known_depth >= hdr_depth {
                                            e.mov_r64_r64(RAX, RBP);
                                            if is_hw_pinned_reg(idx) {
                                                e.sub_r64_r64(RAX, HW_REGS[idx as usize]);
                                            } else {
                                                e.sub_r64_mem(RAX, R12, reg_ctx_offset(idx) as i32);
                                            }
                                            e.js_rel32_to(hdr_pos);
                                            cur_ip = fallthrough_ip;
                                            continue;
                                        }
                                    }
                                    st.flush_tos(&mut e);
                                    e.mov_r64_r64(RAX, RBP);
                                    if is_hw_pinned_reg(idx) {
                                        e.sub_r64_r64(RAX, HW_REGS[idx as usize]);
                                    } else {
                                        e.sub_r64_mem(RAX, R12, reg_ctx_offset(idx) as i32);
                                    }
                                    let j_fall = e.jns_rel32_placeholder();
                                    self.emit_patchable_jmp(&mut e, &mut st, target_ip);
                                    let fall_pos = e.pos;
                                    e.patch_rel32(j_fall, fall_pos);
                                    cur_ip = fallthrough_ip;
                                    continue;
                                }
                            }
                        }
                    }
                    // `dup hp # off + r i + !` (e.g. `dup A_COUNT r 3 add st8` in rotate_step!)
                    // Stores TOS byte into heap[off + reg_i] while keeping TOS live in RBP (zero r13 traffic!)
                    if let Some((off_val, g_len, hp_t, hp_add, opt_add)) =
                        self.match_hp_global_at(vm, cur_ip + 1)
                    {
                        let p_reg = cur_ip + 1 + g_len;
                        if vm.ctx.ivt[unsafe { *(p_reg as *const u8) } as usize] == PRIM_REG_GET {
                            let r_idx =
                                unsafe { *((p_reg + 1) as *const u8) } & REG_INDEX_MASK;
                            let e_add =
                                vm.ctx.ivt[unsafe { *((p_reg + 2) as *const u8) } as usize];
                            if e_add >= PRIM_LIMIT
                                && self.is_std_add_routine(vm, e_add)
                                && vm.ctx.ivt[unsafe { *((p_reg + 3) as *const u8) } as usize]
                                    == PRIM_STORE8
                            {
                                self.mark_all_bytes(cur_ip, (p_reg + 4) - cur_ip);
                                if g_len == 4 {
                                    self.operand_addrs.insert(cur_ip + 3);
                                }
                                self.mark_all_bytes(hp_t, 6);
                                self.mark_all_bytes(hp_add, 6);
                                if let Some(at) = opt_add {
                                    self.mark_all_bytes(at, 6);
                                }
                                self.mark_all_bytes(e_add, 6);
                                self.ensure_depth(&mut e, &mut st, 1);
                                st.load_tos(&mut e); // rbp stays live!
                                e.lea_r64_mem(RAX, R15, off_val);
                                if is_hw_pinned_reg(r_idx) {
                                    e.mov_sib8_r8(RAX, HW_REGS[r_idx as usize], RBP);
                                } else {
                                    e.add_r64_mem(RAX, R12, reg_ctx_offset(r_idx) as i32);
                                    e.mov_mem8_r8(RAX, 0, RBP);
                                }
                                cur_ip = p_reg + 4;
                                continue;
                            }
                        }
                    }
                }

                // --- General Non-Aliasing VM Register Peepholes (`PRIM_REG_GET`: `r <idx>`) ---
                if entry == PRIM_REG_GET {
                    let idx_addr = cur_ip + 1;
                    let idx = unsafe { *(idx_addr as *const u8) } & REG_INDEX_MASK;
                    let b2 = unsafe { *((cur_ip + 2) as *const u8) };
                    let e2 = vm.ctx.ivt[b2 as usize];

                    // 0a. Register-direct `PRIM_VEC` (`r ra r rb r rd (r rn | # n8 | L {{n64}}) # op V`)
                    //     + fused `vadd` + `vrelu` (`dst[i] = max(0.0, a[i] + b[i])`) with ZERO `[r13]` traffic!
                    if e2 == PRIM_REG_GET
                        && vm.ctx.ivt[unsafe { *((cur_ip + 4) as *const u8) } as usize]
                            == PRIM_REG_GET
                    {
                        let rb = unsafe { *((cur_ip + 3) as *const u8) } & REG_INDEX_MASK;
                        let rd = unsafe { *((cur_ip + 5) as *const u8) } & REG_INDEX_MASK;
                        let p_len = cur_ip + 6;
                        let e_len = vm.ctx.ivt[unsafe { *(p_len as *const u8) } as usize];
                        // Parse `<LEN>`: `(is_reg, reg_or_0, imm_val, byte_len, opt_lit64_targets)`
                        let len_parsed: Option<(bool, u8, u64, u64, Option<(u64, u64)>)> =
                            if e_len == PRIM_REG_GET {
                                let rn =
                                    unsafe { *((p_len + 1) as *const u8) } & REG_INDEX_MASK;
                                Some((true, rn, 0, 2, None))
                            } else if e_len == PRIM_LIT8
                                && !self.live_operands.contains(&(p_len + 1))
                            {
                                let n8 = unsafe { *((p_len + 1) as *const u8) } as u64;
                                Some((false, 0, n8, 2, None))
                            } else if e_len >= PRIM_LIMIT {
                                if let Some(add_t) = self.match_std_lit64_routine(vm, e_len) {
                                    let any_live = (0..8u64)
                                        .any(|k| self.live_operands.contains(&(p_len + 1 + k)));
                                    if !any_live {
                                        let n64 = unsafe {
                                            ((p_len + 1) as *const u64).read_unaligned()
                                        };
                                        Some((false, 0, n64, 9, Some((e_len, add_t))))
                                    } else {
                                        None
                                    }
                                } else {
                                    None
                                }
                            } else {
                                None
                            };

                        if let Some((len_is_reg, rn, n_imm, len_bytes, opt_l64)) = len_parsed {
                            let p_op = p_len + len_bytes;
                            if vm.ctx.ivt[unsafe { *(p_op as *const u8) } as usize] == PRIM_LIT8
                                && !self.live_operands.contains(&(p_op + 1))
                                && vm.ctx.ivt[unsafe { *((p_op + 2) as *const u8) } as usize]
                                    == PRIM_VEC
                            {
                                let vec_op = unsafe { *((p_op + 1) as *const u8) } as u64;
                                let after_v1 = p_op + 3;

                                // Check chained `r rd # _ r rd <same LEN> # 5 V` after `vadd` (`vec_op == 0`)!
                                let mut fused_relu_end: Option<u64> = None;
                                if self.has_avx2_fma
                                    && vec_op == VEC_F64_ADD
                                    && (idx == rd || rb == rd)
                                    && len_is_reg
                                    && unsafe {
                                        let q = after_v1 as *const u8;
                                        vm.ctx.ivt[*q as usize] == PRIM_REG_GET
                                            && (*q.add(1) & REG_INDEX_MASK) == rd
                                            && vm.ctx.ivt[*q.add(2) as usize] == PRIM_LIT8
                                            && !self.live_operands.contains(&(after_v1 + 3))
                                            && vm.ctx.ivt[*q.add(4) as usize] == PRIM_REG_GET
                                            && (*q.add(5) & REG_INDEX_MASK) == rd
                                            && vm.ctx.ivt[*q.add(6) as usize] == PRIM_REG_GET
                                            && (*q.add(7) & REG_INDEX_MASK) == rn
                                            && vm.ctx.ivt[*q.add(8) as usize] == PRIM_LIT8
                                            && !self.live_operands.contains(&(after_v1 + 9))
                                            && *q.add(9) == (VEC_F64_RELU as u8)
                                            && vm.ctx.ivt[*q.add(10) as usize] == PRIM_VEC
                                    }
                                {
                                    fused_relu_end = Some(after_v1 + 11);
                                }

                                let end_ip = fused_relu_end.unwrap_or(after_v1);
                                self.mark_all_bytes(cur_ip, end_ip - cur_ip);
                                self.operand_addrs.insert(p_op + 1);
                                if !len_is_reg {
                                    for k in 0..(len_bytes - 1) {
                                        self.operand_addrs.insert(p_len + 1 + k);
                                    }
                                    if let Some((l_entry, add_t)) = opt_l64 {
                                        self.mark_all_bytes(l_entry, 9);
                                        self.operand_addrs.insert(l_entry + 5);
                                        self.mark_all_bytes(add_t, 6);
                                    }
                                }
                                if fused_relu_end.is_some() {
                                    self.operand_addrs.insert(after_v1 + 3);
                                    self.operand_addrs.insert(after_v1 + 9);
                                    emit_reg_load_to(&mut e, RAX, idx);
                                    emit_reg_load_to(&mut e, RSI, rb);
                                    emit_reg_load_to(&mut e, RDX, rd);
                                    emit_reg_load_to(&mut e, RCX, rn);
                                    emit_inline_vec_add_relu_f64(&mut e);
                                    cur_ip = end_ip;
                                    continue;
                                }
                                if self.has_avx2_fma
                                    && is_inline_avx2_vec_op(vec_op)
                                    && (len_is_reg || n_imm < 65_536)
                                {
                                    emit_reg_load_to(&mut e, RAX, idx);
                                    emit_reg_load_to(&mut e, RSI, rb);
                                    emit_reg_load_to(&mut e, RDX, rd);
                                    if len_is_reg {
                                        emit_reg_load_to(&mut e, RCX, rn);
                                    } else {
                                        e.mov_r32_imm32(RCX, n_imm as u32);
                                    }
                                    emit_inline_vec_avx2(&mut e, vec_op, len_is_reg);
                                    cur_ip = end_ip;
                                    continue;
                                }
                                // Direct register-to-C-ABI call to `jit_helper_vec(a, b, dst, len, op)`!
                                st.flush_tos(&mut e);
                                emit_reg_load_to(&mut e, RDI, idx);
                                emit_reg_load_to(&mut e, RSI, rb);
                                emit_reg_load_to(&mut e, RDX, rd);
                                if len_is_reg {
                                    emit_reg_load_to(&mut e, RCX, rn);
                                } else if n_imm <= u32::MAX as u64 {
                                    e.mov_r32_imm32(RCX, n_imm as u32);
                                } else {
                                    e.mov_r64_imm64(RCX, n_imm);
                                }
                                emit_spill_hw_regs(&mut e);
                                e.mov_r32_imm32(R8, vec_op as u32);
                                e.mov_r64_mem(
                                    RAX,
                                    RBX,
                                    offset_of!(JitRuntime, helper_vec) as i32,
                                );
                                e.call_r64(RAX);
                                emit_reload_hw_regs(&mut e);
                                cur_ip = end_ip;
                                continue;
                            }
                        }
                    }

                    // 0. `r i lt not until` (e.g. `sieve_loop`: `r 3 # 1 + d w 3; r 4 lt not until`)!
                    if self.match_lt_at(vm, cur_ip + 2) && self.match_not_at(vm, cur_ip + 6) {
                        if let Some((rel, rel_addr, fallthrough_ip)) =
                            self.match_forth_until_at(vm, cur_ip + 12)
                        {
                            let target_ip = (fallthrough_ip as i64 + rel as i64) as u64;
                            self.mark_all_bytes(cur_ip, (fallthrough_ip - 1) - cur_ip);
                            self.operand_addrs.insert(rel_addr);
                            self.live_operands.insert(rel_addr);
                            self.ensure_depth(&mut e, &mut st, 1);
                            if st.tos_in_rbp {
                                e.mov_r64_r64(RAX, RBP);
                                st.tos_in_rbp = false;
                            } else {
                                e.mov_r64_mem(RAX, R13, 0);
                            }
                            e.sub_r64_imm8(R13, 8);
                            st.known_depth -= 1;
                            if is_hw_pinned_reg(idx) {
                                e.sub_r64_r64(RAX, HW_REGS[idx as usize]);
                            } else {
                                e.sub_r64_mem(RAX, R12, reg_ctx_offset(idx) as i32);
                            }
                            if let Some(&native_pos) = st.clean_entries.get(&target_ip) {
                                e.js_rel32_to(native_pos);
                            } else if let Some(&target_native) = self.blocks.get(&target_ip) {
                                e.js_abs_rel32(target_native);
                            } else {
                                let j_fall = e.jns_rel32_placeholder();
                                self.emit_patchable_jmp(&mut e, &mut st, target_ip);
                                let fall_pos = e.pos;
                                e.patch_rel32(j_fall, fall_pos);
                            }
                            cur_ip = fallthrough_ip;
                            continue;
                        }
                    }

                    // 1. `r i # <k> <add> w i` -> 1-insn `add reg_i, k`! (Lean 4: `reg4_add_imm_equiv`)
                    //    `r i # <k> - w i`     -> 1-insn `sub reg_i, k`! (Lean 4: `reg4_sub_imm_equiv`)
                    //    `r i # <k> <add> d w i` / `r i # <k> - d w i` -> update + push!
                    if e2 == PRIM_LIT8 && !self.live_operands.contains(&(cur_ip + 3)) {
                        let k_addr = cur_ip + 3;
                        let k = unsafe { *(k_addr as *const u8) };
                        let b4 = unsafe { *((cur_ip + 4) as *const u8) };
                        let e4 = vm.ctx.ivt[b4 as usize];
                        let is_add = e4 >= PRIM_LIMIT && self.is_std_add_routine(vm, e4);
                        let is_sub = e4 == PRIM_SUB;
                        if (is_add || is_sub) && k <= 127 {
                            let b5 = unsafe { *((cur_ip + 5) as *const u8) };
                            let e5 = vm.ctx.ivt[b5 as usize];
                            // `r i # k +/- w i`
                            if e5 == PRIM_REG_PUT
                                && (unsafe { *((cur_ip + 6) as *const u8) } & REG_INDEX_MASK) == idx
                            {
                                self.mark_all_bytes(cur_ip, 7);
                                self.operand_addrs.insert(k_addr);
                                if is_add {
                                    self.mark_all_bytes(e4, 6);
                                    emit_reg_add_imm8(&mut e, idx, k as i8);
                                } else {
                                    emit_reg_sub_imm8(&mut e, idx, k as i8);
                                }
                                cur_ip += 7;
                                continue;
                            }
                            // `r i # k +/- d w i` -> check fused `r j lt not until` (e.g. sieve_loop!), else update + push!
                            if e5 == PRIM_DUP
                                && vm.ctx.ivt[unsafe { *((cur_ip + 6) as *const u8) } as usize]
                                    == PRIM_REG_PUT
                                && (unsafe { *((cur_ip + 7) as *const u8) } & REG_INDEX_MASK) == idx
                            {
                                // Fused `r i # k +/- d w i; r j lt not until` -> 4 insns, ZERO r13 traffic!
                                if vm.ctx.ivt[unsafe { *((cur_ip + 8) as *const u8) } as usize]
                                    == PRIM_REG_GET
                                    && self.match_lt_at(vm, cur_ip + 10)
                                    && self.match_not_at(vm, cur_ip + 14)
                                {
                                    let idx_lim =
                                        unsafe { *((cur_ip + 9) as *const u8) } & REG_INDEX_MASK;
                                    if let Some((rel, rel_addr, fallthrough_ip)) =
                                        self.match_forth_until_at(vm, cur_ip + 20)
                                    {
                                        let target_ip =
                                            (fallthrough_ip as i64 + rel as i64) as u64;
                                        self.mark_all_bytes(cur_ip, (fallthrough_ip - 1) - cur_ip);
                                        self.operand_addrs.insert(k_addr);
                                        self.operand_addrs.insert(rel_addr);
                                        self.live_operands.insert(rel_addr);
                                        if is_add {
                                            self.mark_all_bytes(e4, 6);
                                            emit_reg_add_imm8(&mut e, idx, k as i8);
                                        } else {
                                            emit_reg_sub_imm8(&mut e, idx, k as i8);
                                        }
                                        st.flush_tos(&mut e);
                                        emit_reg_load_to(&mut e, RAX, idx);
                                        if is_hw_pinned_reg(idx_lim) {
                                            e.sub_r64_r64(RAX, HW_REGS[idx_lim as usize]);
                                        } else {
                                            e.sub_r64_mem(
                                                RAX,
                                                R12,
                                                reg_ctx_offset(idx_lim) as i32,
                                            );
                                        }
                                        if let Some(&native_pos) = st.clean_entries.get(&target_ip)
                                        {
                                            e.js_rel32_to(native_pos);
                                        } else if let Some(&target_native) =
                                            self.blocks.get(&target_ip)
                                        {
                                            e.js_abs_rel32(target_native);
                                        } else {
                                            let j_fall = e.jns_rel32_placeholder();
                                            self.emit_patchable_jmp(&mut e, &mut st, target_ip);
                                            let fall_pos = e.pos;
                                            e.patch_rel32(j_fall, fall_pos);
                                        }
                                        cur_ip = fallthrough_ip;
                                        continue;
                                    }
                                }
                                self.mark_all_bytes(cur_ip, 8);
                                self.operand_addrs.insert(k_addr);
                                if is_add {
                                    self.mark_all_bytes(e4, 6);
                                    emit_reg_add_imm8(&mut e, idx, k as i8);
                                } else {
                                    emit_reg_sub_imm8(&mut e, idx, k as i8);
                                }
                                st.flush_tos(&mut e);
                                emit_reg_load_to(&mut e, RBP, idx);
                                e.add_r64_imm8(R13, 8);
                                st.tos_in_rbp = true;
                                st.known_depth += 1;
                                cur_ip += 8;
                                continue;
                            }
                        }
                        // `r i # <mask> & # <k> lt if` (e.g. `(perm_count & 1) < 1` in update_stats!)
                        if e4 == PRIM_AND
                            && vm.ctx.ivt[unsafe { *((cur_ip + 5) as *const u8) } as usize]
                                == PRIM_LIT8
                            && !self.live_operands.contains(&(cur_ip + 6))
                            && self.match_lt_at(vm, cur_ip + 7)
                        {
                            if let Some((len, rel_addr, fallthrough_ip)) =
                                self.match_forth_if_at(vm, cur_ip + 11)
                            {
                                let k2 = unsafe { *((cur_ip + 6) as *const u8) };
                                let skip_ip = fallthrough_ip + len as u64;
                                self.mark_all_bytes(cur_ip, (fallthrough_ip - 1) - cur_ip);
                                self.operand_addrs.insert(k_addr);
                                self.operand_addrs.insert(cur_ip + 6);
                                self.operand_addrs.insert(rel_addr);
                                self.live_operands.insert(rel_addr);
                                st.flush_tos(&mut e);
                                emit_reg_load_to(&mut e, RAX, idx);
                                e.and_r32_imm32(RAX, k as u32);
                                let j_skip = if k2 == 1 {
                                    e.test_r32_r32(RAX, RAX);
                                    e.jne_rel32_placeholder()
                                } else {
                                    e.sub_r64_imm32(RAX, k2 as i32);
                                    e.jns_rel32_placeholder()
                                };
                                st.fwd_patches.entry(skip_ip).or_default().push(j_skip);
                                cur_ip = fallthrough_ip;
                                continue;
                            }
                        }
                        // `r i # <k> gt if` (e.g. `r 3 # 1 gt while` in fill_count!)
                        if self.match_gt_at(vm, cur_ip + 4) {
                            if let Some((len, rel_addr, fallthrough_ip)) =
                                self.match_forth_if_at(vm, cur_ip + 9)
                            {
                                self.mark_all_bytes(cur_ip, (fallthrough_ip - 1) - cur_ip);
                                self.operand_addrs.insert(k_addr);
                                self.operand_addrs.insert(rel_addr);
                                self.live_operands.insert(rel_addr);
                                st.flush_tos(&mut e);
                                if k == 0 {
                                    e.xor_r32_r32(RAX, RAX);
                                } else {
                                    e.mov_r32_imm32(RAX, k as u32);
                                }
                                if is_hw_pinned_reg(idx) {
                                    e.sub_r64_r64(RAX, HW_REGS[idx as usize]);
                                } else {
                                    e.sub_r64_mem(RAX, R12, reg_ctx_offset(idx) as i32);
                                }
                                let skip_ip = fallthrough_ip + len as u64;
                                let j_skip = e.jns_rel32_placeholder();
                                st.fwd_patches.entry(skip_ip).or_default().push(j_skip);
                                cur_ip = fallthrough_ip;
                                continue;
                            }
                        }
                    }

                    // 2. `r i d # <k> ...` fusions:
                    //    2a. `r i d # <k> <add> w i` (bump allocator: push old reg_i, then reg_i += k!)
                    //    2b. `r i d # <k> - hp # <off> + + !` (`*(hp + off + reg_i - k) = reg_i` -> 2 insns vs 15!)
                    if e2 == PRIM_DUP
                        && vm.ctx.ivt[unsafe { *((cur_ip + 3) as *const u8) } as usize] == PRIM_LIT8
                        && !self.live_operands.contains(&(cur_ip + 4))
                    {
                        let k = unsafe { *((cur_ip + 4) as *const u8) };
                        let e5 = vm.ctx.ivt[unsafe { *((cur_ip + 5) as *const u8) } as usize];
                        if e5 == PRIM_SUB {
                            if let Some((off_val, g_len, hp_t, hp_add, opt_add)) =
                                self.match_hp_global_at(vm, cur_ip + 6)
                            {
                                let p_add = cur_ip + 6 + g_len;
                                let e_add =
                                    vm.ctx.ivt[unsafe { *(p_add as *const u8) } as usize];
                                if e_add >= PRIM_LIMIT
                                    && self.is_std_add_routine(vm, e_add)
                                    && vm.ctx.ivt[unsafe { *((p_add + 1) as *const u8) } as usize]
                                        == PRIM_STORE8
                                {
                                    self.mark_all_bytes(cur_ip, (p_add + 2) - cur_ip);
                                    self.operand_addrs.insert(cur_ip + 4);
                                    if g_len == 4 {
                                        self.operand_addrs.insert(cur_ip + 8);
                                    }
                                    self.mark_all_bytes(hp_t, 6);
                                    self.mark_all_bytes(hp_add, 6);
                                    if let Some(at) = opt_add {
                                        self.mark_all_bytes(at, 6);
                                    }
                                    self.mark_all_bytes(e_add, 6);
                                    e.lea_r64_mem(RAX, R15, off_val - (k as i32));
                                    if is_hw_pinned_reg(idx) {
                                        let r_i = HW_REGS[idx as usize];
                                        e.mov_sib8_r8(RAX, r_i, r_i);
                                    } else {
                                        e.mov_r64_mem(RCX, R12, reg_ctx_offset(idx) as i32);
                                        e.mov_sib8_r8(RAX, RCX, RCX);
                                    }
                                    cur_ip = p_add + 2;
                                    continue;
                                }
                            }
                        }
                        if k <= 127
                            && e5 >= PRIM_LIMIT
                            && self.is_std_add_routine(vm, e5)
                            && vm.ctx.ivt[unsafe { *((cur_ip + 6) as *const u8) } as usize]
                                == PRIM_REG_PUT
                            && (unsafe { *((cur_ip + 7) as *const u8) } & REG_INDEX_MASK) == idx
                        {
                            self.mark_all_bytes(cur_ip, 8);
                            self.operand_addrs.insert(cur_ip + 4);
                            self.mark_all_bytes(e5, 6);
                            st.flush_tos(&mut e);
                            emit_reg_load_to(&mut e, RBP, idx);
                            e.add_r64_imm8(R13, 8);
                            st.tos_in_rbp = true;
                            st.known_depth += 1;
                            emit_reg_add_imm8(&mut e, idx, k as i8);
                            cur_ip += 8;
                            continue;
                        }
                    }

                    // 3. `r i w j` -> 1-insn register move!
                    if e2 == PRIM_REG_PUT {
                        let dst_idx = unsafe { *((cur_ip + 3) as *const u8) } & REG_INDEX_MASK;
                        self.mark_all_bytes(cur_ip, 4);
                        if idx != dst_idx {
                            if is_hw_pinned_reg(idx) && is_hw_pinned_reg(dst_idx) {
                                e.mov_r64_r64(HW_REGS[dst_idx as usize], HW_REGS[idx as usize]);
                            } else if is_hw_pinned_reg(idx) {
                                e.mov_mem_r64(
                                    R12,
                                    reg_ctx_offset(dst_idx) as i32,
                                    HW_REGS[idx as usize],
                                );
                            } else if is_hw_pinned_reg(dst_idx) {
                                e.mov_r64_mem(
                                    HW_REGS[dst_idx as usize],
                                    R12,
                                    reg_ctx_offset(idx) as i32,
                                );
                            } else {
                                e.mov_r64_mem(RAX, R12, reg_ctx_offset(idx) as i32);
                                e.mov_mem_r64(R12, reg_ctx_offset(dst_idx) as i32, RAX);
                            }
                        }
                        cur_ip += 4;
                        continue;
                    }

                    // 4. `r i r j ...` two-register fusions!
                    if e2 == PRIM_REG_GET {
                        let idx2 = unsafe { *((cur_ip + 3) as *const u8) } & REG_INDEX_MASK;
                        let b4 = unsafe { *((cur_ip + 4) as *const u8) };
                        let e4 = vm.ctx.ivt[b4 as usize];
                        // `r i r j dup <add> <add>` -> `rbp = reg_i + 2*reg_j` (mark_multiples prologue: 4 insns vs 11!)
                        if e4 == PRIM_DUP {
                            let e5 = vm.ctx.ivt[unsafe { *((cur_ip + 5) as *const u8) } as usize];
                            let e6 = vm.ctx.ivt[unsafe { *((cur_ip + 6) as *const u8) } as usize];
                            if e5 >= PRIM_LIMIT
                                && self.is_std_add_routine(vm, e5)
                                && e6 >= PRIM_LIMIT
                                && self.is_std_add_routine(vm, e6)
                            {
                                self.mark_all_bytes(cur_ip, 7);
                                self.mark_all_bytes(e5, 6);
                                self.mark_all_bytes(e6, 6);
                                st.flush_tos(&mut e);
                                emit_reg_load_to(&mut e, RBP, idx2);
                                e.add_r64_r64(RBP, RBP);
                                if is_hw_pinned_reg(idx) {
                                    e.add_r64_r64(RBP, HW_REGS[idx as usize]);
                                } else {
                                    e.add_r64_mem(RBP, R12, reg_ctx_offset(idx) as i32);
                                }
                                e.add_r64_imm8(R13, 8);
                                st.tos_in_rbp = true;
                                st.known_depth += 1;
                                cur_ip += 7;
                                continue;
                            }
                        }
                        // `r i r j <add> @` -> 1-insn SIB load (+ fused `# <k> lt if` -> 1 branch, ZERO r13 traffic!)
                        if e4 >= PRIM_LIMIT && self.is_std_add_routine(vm, e4) {
                            let b5 = unsafe { *((cur_ip + 5) as *const u8) };
                            let e5 = vm.ctx.ivt[b5 as usize];
                            if e5 == PRIM_LOAD8 {
                                // Fused `r i r j <add> @ # <k> lt if` (e.g. sieve_loop `flags[i] < 1`!)
                                if vm.ctx.ivt[unsafe { *((cur_ip + 6) as *const u8) } as usize]
                                    == PRIM_LIT8
                                    && !self.live_operands.contains(&(cur_ip + 7))
                                    && self.match_lt_at(vm, cur_ip + 8)
                                {
                                    if let Some((len, rel_addr, fallthrough_ip)) =
                                        self.match_forth_if_at(vm, cur_ip + 12)
                                    {
                                        let k = unsafe { *((cur_ip + 7) as *const u8) };
                                        let skip_ip = fallthrough_ip + len as u64;
                                        self.mark_all_bytes(cur_ip, (fallthrough_ip - 1) - cur_ip);
                                        self.operand_addrs.insert(cur_ip + 7);
                                        self.operand_addrs.insert(rel_addr);
                                        self.live_operands.insert(rel_addr);
                                        self.mark_all_bytes(e4, 6);
                                        st.flush_tos(&mut e);
                                        if is_hw_pinned_reg(idx) && is_hw_pinned_reg(idx2) {
                                            e.movzx_r64_sib8(
                                                RAX,
                                                HW_REGS[idx as usize],
                                                HW_REGS[idx2 as usize],
                                            );
                                        } else {
                                            emit_reg_load_to(&mut e, RAX, idx);
                                            if is_hw_pinned_reg(idx2) {
                                                e.add_r64_r64(RAX, HW_REGS[idx2 as usize]);
                                            } else {
                                                e.add_r64_mem(
                                                    RAX,
                                                    R12,
                                                    reg_ctx_offset(idx2) as i32,
                                                );
                                            }
                                            e.movzx_r64_mem8(RAX, RAX, 0);
                                        }
                                        let j_skip = if k == 1 {
                                            e.test_r32_r32(RAX, RAX);
                                            e.jne_rel32_placeholder()
                                        } else {
                                            e.sub_r64_imm32(RAX, k as i32);
                                            e.jns_rel32_placeholder()
                                        };
                                        st.fwd_patches.entry(skip_ip).or_default().push(j_skip);
                                        cur_ip = fallthrough_ip;
                                        continue;
                                    }
                                }
                                self.mark_all_bytes(cur_ip, 6);
                                self.mark_all_bytes(e4, 6);
                                st.flush_tos(&mut e);
                                if is_hw_pinned_reg(idx) && is_hw_pinned_reg(idx2) {
                                    e.movzx_r64_sib8(
                                        RBP,
                                        HW_REGS[idx as usize],
                                        HW_REGS[idx2 as usize],
                                    );
                                } else {
                                    emit_reg_load_to(&mut e, RAX, idx);
                                    if is_hw_pinned_reg(idx2) {
                                        e.add_r64_r64(RAX, HW_REGS[idx2 as usize]);
                                    } else {
                                        e.add_r64_mem(RAX, R12, reg_ctx_offset(idx2) as i32);
                                    }
                                    e.movzx_r64_mem8(RBP, RAX, 0);
                                }
                                e.add_r64_imm8(R13, 8);
                                st.tos_in_rbp = true;
                                st.known_depth += 1;
                                cur_ip += 6;
                                continue;
                            }
                            // `r i r j <add> w k` -> direct reg add!
                            if e5 == PRIM_REG_PUT {
                                let dst_k =
                                    unsafe { *((cur_ip + 6) as *const u8) } & REG_INDEX_MASK;
                                self.mark_all_bytes(cur_ip, 7);
                                self.mark_all_bytes(e4, 6);
                                if dst_k == idx && is_hw_pinned_reg(idx) {
                                    if is_hw_pinned_reg(idx2) {
                                        e.add_r64_r64(
                                            HW_REGS[idx as usize],
                                            HW_REGS[idx2 as usize],
                                        );
                                    } else {
                                        e.add_r64_mem(
                                            HW_REGS[idx as usize],
                                            R12,
                                            reg_ctx_offset(idx2) as i32,
                                        );
                                    }
                                } else if dst_k == idx2 && is_hw_pinned_reg(idx2) {
                                    if is_hw_pinned_reg(idx) {
                                        e.add_r64_r64(
                                            HW_REGS[idx2 as usize],
                                            HW_REGS[idx as usize],
                                        );
                                    } else {
                                        e.add_r64_mem(
                                            HW_REGS[idx2 as usize],
                                            R12,
                                            reg_ctx_offset(idx) as i32,
                                        );
                                    }
                                } else {
                                    emit_reg_load_to(&mut e, RAX, idx);
                                    if is_hw_pinned_reg(idx2) {
                                        e.add_r64_r64(RAX, HW_REGS[idx2 as usize]);
                                    } else {
                                        e.add_r64_mem(RAX, R12, reg_ctx_offset(idx2) as i32);
                                    }
                                    emit_reg_store_from(&mut e, dst_k, RAX);
                                }
                                cur_ip += 7;
                                continue;
                            }
                        }
                        // `r i r j - w k`
                        if e4 == PRIM_SUB
                            && vm.ctx.ivt[unsafe { *((cur_ip + 5) as *const u8) } as usize]
                                == PRIM_REG_PUT
                        {
                            let dst_k = unsafe { *((cur_ip + 6) as *const u8) } & REG_INDEX_MASK;
                            self.mark_all_bytes(cur_ip, 7);
                            if dst_k == idx && is_hw_pinned_reg(idx) {
                                if is_hw_pinned_reg(idx2) {
                                    e.sub_r64_r64(HW_REGS[idx as usize], HW_REGS[idx2 as usize]);
                                } else {
                                    e.sub_r64_mem(
                                        HW_REGS[idx as usize],
                                        R12,
                                        reg_ctx_offset(idx2) as i32,
                                    );
                                }
                            } else {
                                emit_reg_load_to(&mut e, RAX, idx);
                                if is_hw_pinned_reg(idx2) {
                                    e.sub_r64_r64(RAX, HW_REGS[idx2 as usize]);
                                } else {
                                    e.sub_r64_mem(RAX, R12, reg_ctx_offset(idx2) as i32);
                                }
                                emit_reg_store_from(&mut e, dst_k, RAX);
                            }
                            cur_ip += 7;
                            continue;
                        }
                        // `r i r j lt if` (e.g. `r 0 r 1 lt while` in rev_prefix!)
                        if self.match_lt_at(vm, cur_ip + 4) {
                            if let Some((len, rel_addr, fallthrough_ip)) =
                                self.match_forth_if_at(vm, cur_ip + 8)
                            {
                                let skip_ip = fallthrough_ip + len as u64;
                                // Guarded 16B-aligned do-while reversal fusion:
                                // `r i r j lt while r i @ r j @ r i ! r j ! r i # 1 + w i r j # 1 - w j repeat`
                                // Eliminates 1 branch per iteration (1 branch instead of 2) + aligns inner loop!
                                if idx != idx2
                                    && is_hw_pinned_reg(idx)
                                    && is_hw_pinned_reg(idx2)
                                    && len == 28
                                {
                                    let b = fallthrough_ip;
                                    let bp = b as *const u8;
                                    let is_rev_body = unsafe {
                                        vm.ctx.ivt[*bp as usize] == PRIM_REG_GET
                                            && (*bp.add(1) & REG_INDEX_MASK) == idx
                                            && vm.ctx.ivt[*bp.add(2) as usize] == PRIM_LOAD8
                                            && vm.ctx.ivt[*bp.add(3) as usize] == PRIM_REG_GET
                                            && (*bp.add(4) & REG_INDEX_MASK) == idx2
                                            && vm.ctx.ivt[*bp.add(5) as usize] == PRIM_LOAD8
                                            && vm.ctx.ivt[*bp.add(6) as usize] == PRIM_REG_GET
                                            && (*bp.add(7) & REG_INDEX_MASK) == idx
                                            && vm.ctx.ivt[*bp.add(8) as usize] == PRIM_STORE8
                                            && vm.ctx.ivt[*bp.add(9) as usize] == PRIM_REG_GET
                                            && (*bp.add(10) & REG_INDEX_MASK) == idx2
                                            && vm.ctx.ivt[*bp.add(11) as usize] == PRIM_STORE8
                                            && vm.ctx.ivt[*bp.add(12) as usize] == PRIM_REG_GET
                                            && (*bp.add(13) & REG_INDEX_MASK) == idx
                                            && vm.ctx.ivt[*bp.add(14) as usize] == PRIM_LIT8
                                            && *bp.add(15) == 1
                                            && !self.live_operands.contains(&(b + 15))
                                            && vm.ctx.ivt[*bp.add(16) as usize] >= PRIM_LIMIT
                                            && self.is_std_add_routine(
                                                vm,
                                                vm.ctx.ivt[*bp.add(16) as usize],
                                            )
                                            && vm.ctx.ivt[*bp.add(17) as usize] == PRIM_REG_PUT
                                            && (*bp.add(18) & REG_INDEX_MASK) == idx
                                            && vm.ctx.ivt[*bp.add(19) as usize] == PRIM_REG_GET
                                            && (*bp.add(20) & REG_INDEX_MASK) == idx2
                                            && vm.ctx.ivt[*bp.add(21) as usize] == PRIM_LIT8
                                            && *bp.add(22) == 1
                                            && !self.live_operands.contains(&(b + 22))
                                            && vm.ctx.ivt[*bp.add(23) as usize] == PRIM_SUB
                                            && vm.ctx.ivt[*bp.add(24) as usize] == PRIM_REG_PUT
                                            && (*bp.add(25) & REG_INDEX_MASK) == idx2
                                            && vm.ctx.ivt[*bp.add(26) as usize] == PRIM_JUMP
                                            && !self.live_operands.contains(&(b + 27))
                                            && ((b + 28) as i64 + (*bp.add(27) as i8 as i64))
                                                as u64
                                                == cur_ip
                                    };
                                    if is_rev_body {
                                        let add_e =
                                            vm.ctx.ivt[unsafe { *((b + 16) as *const u8) } as usize];
                                        self.mark_all_bytes(cur_ip, skip_ip - cur_ip);
                                        self.operand_addrs.insert(rel_addr);
                                        self.live_operands.insert(rel_addr);
                                        self.operand_addrs.insert(b + 15);
                                        self.operand_addrs.insert(b + 22);
                                        self.operand_addrs.insert(b + 27);
                                        self.mark_all_bytes(add_e, 6);
                                        let p1 = HW_REGS[idx as usize];
                                        let p2 = HW_REGS[idx2 as usize];
                                        e.mov_r64_r64(RAX, p1);
                                        e.sub_r64_r64(RAX, p2);
                                        let j_done = e.jns_rel32_placeholder();
                                        while e.pos % 16 != 0 {
                                            e.u8(0x90);
                                        }
                                        let swap_loop = e.pos;
                                        e.movzx_r64_mem8(RAX, p1, 0);
                                        e.movzx_r64_mem8(RCX, p2, 0);
                                        e.mov_mem8_r8(p1, 0, RCX);
                                        e.mov_mem8_r8(p2, 0, RAX);
                                        e.add_r64_imm8(p1, 1);
                                        e.sub_r64_imm8(p2, 1);
                                        e.mov_r64_r64(RAX, p1);
                                        e.sub_r64_r64(RAX, p2);
                                        e.js_rel32_to(swap_loop);
                                        let done_pos = e.pos;
                                        e.patch_rel32(j_done, done_pos);
                                        cur_ip = skip_ip;
                                        continue;
                                    }
                                }
                                self.mark_all_bytes(cur_ip, (fallthrough_ip - 1) - cur_ip);
                                self.operand_addrs.insert(rel_addr);
                                self.live_operands.insert(rel_addr);
                                st.flush_tos(&mut e);
                                emit_reg_load_to(&mut e, RAX, idx);
                                if is_hw_pinned_reg(idx2) {
                                    e.sub_r64_r64(RAX, HW_REGS[idx2 as usize]);
                                } else {
                                    e.sub_r64_mem(RAX, R12, reg_ctx_offset(idx2) as i32);
                                }
                                let j_skip = e.jns_rel32_placeholder();
                                st.fwd_patches.entry(skip_ip).or_default().push(j_skip);
                                cur_ip = fallthrough_ip;
                                continue;
                            }
                        }
                        // `r i r j gt if` (e.g. `r 2 r 4 gt if` in update_stats!)
                        if self.match_gt_at(vm, cur_ip + 4) {
                            if let Some((len, rel_addr, fallthrough_ip)) =
                                self.match_forth_if_at(vm, cur_ip + 9)
                            {
                                self.mark_all_bytes(cur_ip, (fallthrough_ip - 1) - cur_ip);
                                self.operand_addrs.insert(rel_addr);
                                self.live_operands.insert(rel_addr);
                                st.flush_tos(&mut e);
                                emit_reg_load_to(&mut e, RAX, idx2);
                                if is_hw_pinned_reg(idx) {
                                    e.sub_r64_r64(RAX, HW_REGS[idx as usize]);
                                } else {
                                    e.sub_r64_mem(RAX, R12, reg_ctx_offset(idx) as i32);
                                }
                                let skip_ip = fallthrough_ip + len as u64;
                                let j_skip = e.jns_rel32_placeholder();
                                st.fwd_patches.entry(skip_ip).or_default().push(j_skip);
                                cur_ip = fallthrough_ip;
                                continue;
                            }
                        }
                    }

                    // 5. Single-reg ALU & memory fusions:
                    //    `r i <add>` -> `add rbp, reg_i`
                    //    `r i -`     -> `sub rbp, reg_i`
                    //    `r i @`     -> `movzx rbp, byte ptr [reg_i]`
                    //    `r i [`     -> `mov rbp, [reg_i]`
                    //    `r i !`     -> `mov byte ptr [reg_i], bpl` (ZERO guard!)
                    //    `r i ]`     -> `mov [reg_i], rbp` (ZERO guard!)
                    if e2 >= PRIM_LIMIT && self.is_std_add_routine(vm, e2) {
                        self.mark_all_bytes(cur_ip, 3);
                        self.mark_all_bytes(e2, 6);
                        self.ensure_depth(&mut e, &mut st, 1);
                        st.load_tos(&mut e);
                        if is_hw_pinned_reg(idx) {
                            e.add_r64_r64(RBP, HW_REGS[idx as usize]);
                        } else {
                            e.add_r64_mem(RBP, R12, reg_ctx_offset(idx) as i32);
                        }
                        cur_ip += 3;
                        continue;
                    }
                    if e2 == PRIM_SUB {
                        self.mark_all_bytes(cur_ip, 3);
                        self.ensure_depth(&mut e, &mut st, 1);
                        st.load_tos(&mut e);
                        if is_hw_pinned_reg(idx) {
                            e.sub_r64_r64(RBP, HW_REGS[idx as usize]);
                        } else {
                            e.sub_r64_mem(RBP, R12, reg_ctx_offset(idx) as i32);
                        }
                        cur_ip += 3;
                        continue;
                    }
                    if e2 == PRIM_LOAD8 {
                        // Fast 2-register byte swap: `r i @ r j @ r i ! r j !` -> 4 insns, ZERO stack traffic!
                        if vm.ctx.ivt[unsafe { *((cur_ip + 3) as *const u8) } as usize]
                            == PRIM_REG_GET
                            && vm.ctx.ivt[unsafe { *((cur_ip + 5) as *const u8) } as usize]
                                == PRIM_LOAD8
                            && vm.ctx.ivt[unsafe { *((cur_ip + 6) as *const u8) } as usize]
                                == PRIM_REG_GET
                            && (unsafe { *((cur_ip + 7) as *const u8) } & REG_INDEX_MASK) == idx
                            && vm.ctx.ivt[unsafe { *((cur_ip + 8) as *const u8) } as usize]
                                == PRIM_STORE8
                            && vm.ctx.ivt[unsafe { *((cur_ip + 9) as *const u8) } as usize]
                                == PRIM_REG_GET
                            && vm.ctx.ivt[unsafe { *((cur_ip + 11) as *const u8) } as usize]
                                == PRIM_STORE8
                        {
                            let idx2 = unsafe { *((cur_ip + 4) as *const u8) } & REG_INDEX_MASK;
                            let idx2b = unsafe { *((cur_ip + 10) as *const u8) } & REG_INDEX_MASK;
                            if idx2 == idx2b {
                                self.mark_all_bytes(cur_ip, 12);
                                if is_hw_pinned_reg(idx) && is_hw_pinned_reg(idx2) {
                                    let p1 = HW_REGS[idx as usize];
                                    let p2 = HW_REGS[idx2 as usize];
                                    e.movzx_r64_mem8(RAX, p1, 0);
                                    e.movzx_r64_mem8(RCX, p2, 0);
                                    e.mov_mem8_r8(p1, 0, RCX);
                                    e.mov_mem8_r8(p2, 0, RAX);
                                } else {
                                    emit_reg_load_to(&mut e, RSI, idx);
                                    emit_reg_load_to(&mut e, RDI, idx2);
                                    e.movzx_r64_mem8(RAX, RSI, 0);
                                    e.movzx_r64_mem8(RCX, RDI, 0);
                                    e.mov_mem8_r8(RSI, 0, RCX);
                                    e.mov_mem8_r8(RDI, 0, RAX);
                                }
                                cur_ip += 12;
                                continue;
                            }
                        }
                        self.mark_all_bytes(cur_ip, 3);
                        st.flush_tos(&mut e);
                        if is_hw_pinned_reg(idx) {
                            e.movzx_r64_mem8(RBP, HW_REGS[idx as usize], 0);
                        } else {
                            e.mov_r64_mem(RAX, R12, reg_ctx_offset(idx) as i32);
                            e.movzx_r64_mem8(RBP, RAX, 0);
                        }
                        e.add_r64_imm8(R13, 8);
                        st.tos_in_rbp = true;
                        st.known_depth += 1;
                        cur_ip += 3;
                        continue;
                    }
                    if e2 == PRIM_LOAD32 {
                        self.mark_all_bytes(cur_ip, 3);
                        st.flush_tos(&mut e);
                        if is_hw_pinned_reg(idx) {
                            e.mov_r32_mem(RBP, HW_REGS[idx as usize], 0);
                        } else {
                            e.mov_r64_mem(RAX, R12, reg_ctx_offset(idx) as i32);
                            e.mov_r32_mem(RBP, RAX, 0);
                        }
                        e.add_r64_imm8(R13, 8);
                        st.tos_in_rbp = true;
                        st.known_depth += 1;
                        cur_ip += 3;
                        continue;
                    }
                    if e2 == PRIM_LOAD64 {
                        self.mark_all_bytes(cur_ip, 3);
                        st.flush_tos(&mut e);
                        if is_hw_pinned_reg(idx) {
                            e.mov_r64_mem(RBP, HW_REGS[idx as usize], 0);
                        } else {
                            e.mov_r64_mem(RAX, R12, reg_ctx_offset(idx) as i32);
                            e.mov_r64_mem(RBP, RAX, 0);
                        }
                        e.add_r64_imm8(R13, 8);
                        st.tos_in_rbp = true;
                        st.known_depth += 1;
                        cur_ip += 3;
                        continue;
                    }
                    if e2 == PRIM_STORE8 {
                        self.mark_all_bytes(cur_ip, 3);
                        self.ensure_depth(&mut e, &mut st, 1);
                        if st.tos_in_rbp {
                            e.mov_r64_r64(RCX, RBP);
                            st.tos_in_rbp = false;
                        } else {
                            e.mov_r64_mem(RCX, R13, 0);
                        }
                        e.sub_r64_imm8(R13, 8);
                        st.known_depth -= 1;
                        if is_hw_pinned_reg(idx) {
                            e.mov_mem8_r8(HW_REGS[idx as usize], 0, RCX);
                        } else {
                            e.mov_r64_mem(RDX, R12, reg_ctx_offset(idx) as i32);
                            e.mov_mem8_r8(RDX, 0, RCX);
                        }
                        cur_ip += 3;
                        continue;
                    }
                    if e2 == PRIM_STORE32 {
                        self.mark_all_bytes(cur_ip, 3);
                        self.ensure_depth(&mut e, &mut st, 1);
                        if st.tos_in_rbp {
                            e.mov_r64_r64(RCX, RBP);
                            st.tos_in_rbp = false;
                        } else {
                            e.mov_r64_mem(RCX, R13, 0);
                        }
                        e.sub_r64_imm8(R13, 8);
                        st.known_depth -= 1;
                        if is_hw_pinned_reg(idx) {
                            e.mov_mem32_r32(HW_REGS[idx as usize], 0, RCX);
                        } else {
                            e.mov_r64_mem(RDX, R12, reg_ctx_offset(idx) as i32);
                            e.mov_mem32_r32(RDX, 0, RCX);
                        }
                        cur_ip += 3;
                        continue;
                    }
                    if e2 == PRIM_STORE64 {
                        self.mark_all_bytes(cur_ip, 3);
                        self.ensure_depth(&mut e, &mut st, 1);
                        if st.tos_in_rbp {
                            e.mov_r64_r64(RCX, RBP);
                            st.tos_in_rbp = false;
                        } else {
                            e.mov_r64_mem(RCX, R13, 0);
                        }
                        e.sub_r64_imm8(R13, 8);
                        st.known_depth -= 1;
                        if is_hw_pinned_reg(idx) {
                            e.mov_mem_r64(HW_REGS[idx as usize], 0, RCX);
                        } else {
                            e.mov_r64_mem(RDX, R12, reg_ctx_offset(idx) as i32);
                            e.mov_mem_r64(RDX, 0, RCX);
                        }
                        cur_ip += 3;
                        continue;
                    }
                }

                // --- Native `PRIM_OVER` (`o`) store peepholes (`o ]` and `o # <imm> + ]`) ---
                if entry == PRIM_OVER {
                    let b1 = unsafe { *((cur_ip + 1) as *const u8) };
                    let e1 = vm.ctx.ivt[b1 as usize];
                    if e1 == PRIM_STORE64 {
                        self.mark_opcode_byte(cur_ip + 1);
                        self.ensure_depth(&mut e, &mut st, 2);
                        if st.tos_in_rbp {
                            e.mov_r64_r64(RCX, RBP);
                            st.tos_in_rbp = false;
                        } else {
                            e.mov_r64_mem(RCX, R13, 0);
                        }
                            e.mov_r64_mem(RDX, R13, -8);
                            e.sub_r64_imm8(R13, 8);
                            st.known_depth -= 1;
                            e.mov_mem_r64(RDX, 0, RCX);
                            e.mov_r64_r64(RBP, RDX);
                            st.tos_in_rbp = true;
                            cur_ip += 2;
                            continue;
                    }
                    if e1 == PRIM_LIT8 && !self.live_operands.contains(&(cur_ip + 2)) {
                        let b3 = unsafe { *((cur_ip + 3) as *const u8) };
                        let b4 = unsafe { *((cur_ip + 4) as *const u8) };
                        let e3 = vm.ctx.ivt[b3 as usize];
                        if e3 >= PRIM_LIMIT
                            && self.is_std_add_routine(vm, e3)
                            && vm.ctx.ivt[b4 as usize] == PRIM_STORE64
                        {
                            let imm = unsafe { *((cur_ip + 2) as *const u8) } as i32;
                            self.mark_all_bytes(cur_ip, 5);
                            self.operand_addrs.insert(cur_ip + 2);
                            self.mark_all_bytes(e3, 6);
                            self.ensure_depth(&mut e, &mut st, 2);
                            if st.tos_in_rbp {
                                e.mov_r64_r64(RCX, RBP);
                                st.tos_in_rbp = false;
                            } else {
                                e.mov_r64_mem(RCX, R13, 0);
                            }
                            e.mov_r64_mem(RDX, R13, -8);
                            e.sub_r64_imm8(R13, 8);
                            st.known_depth -= 1;
                            e.mov_mem_r64(RDX, imm, RCX);
                            e.mov_r64_r64(RBP, RDX);
                            st.tos_in_rbp = true;
                            cur_ip += 5;
                            continue;
                        }
                    }
                }

                // --- Peephole: `dup # <imm> gt if` (zero r13 traffic! Hits make_tree, check_tree, do_flips) ---
                // Formally verified by `eval_gt_imm_if_offset_spec` in Lean 4!
                if entry == PRIM_DUP {
                    let b1 = unsafe { *((cur_ip + 1) as *const u8) };
                    let imm_addr = cur_ip + 2;
                    if vm.ctx.ivt[b1 as usize] == PRIM_LIT8
                        && !self.live_operands.contains(&imm_addr)
                        && self.match_gt_at(vm, cur_ip + 3)
                    {
                        if let Some((len, rel_addr, fallthrough_ip)) =
                            self.match_forth_if_at(vm, cur_ip + 8)
                        {
                            let imm = unsafe { *(imm_addr as *const u8) } as u32;
                            self.mark_all_bytes(cur_ip, 21); // all except rel_addr
                            self.operand_addrs.insert(imm_addr);
                            self.operand_addrs.insert(rel_addr);
                            self.live_operands.insert(rel_addr);
                            self.ensure_depth(&mut e, &mut st, 1);
                            st.load_tos(&mut e); // rbp = a (stays live on stack!)
                            if imm == 0 {
                                e.xor_r32_r32(RAX, RAX);
                            } else {
                                e.mov_r32_imm32(RAX, imm);
                            }
                            e.sub_r64_r64(RAX, RBP); // imm - a: SF=1 iff a > imm (enter!)
                            let skip_ip = fallthrough_ip + len as u64;
                            // Fast leaf-else specialization (e.g. check_tree's `drop drop # 1 ;` & make_tree's `drop ...`)!
                            let skip_b0 = unsafe { *(skip_ip as *const u8) };
                            if vm.ctx.ivt[skip_b0 as usize] == PRIM_DROP
                                && vm.ctx.ivt[unsafe { *((skip_ip + 1) as *const u8) } as usize]
                                    == PRIM_RET
                            {
                                // Fall straight through on hot path (`a > imm`); jump to `drop ;` on exit!
                                // `PRIM_DROP` discards TOS without reading `[r13]`, so RBP stays unflushed & live!
                                let j_skip = e.jns_rel32_placeholder();
                                st.fwd_patches.entry(skip_ip).or_default().push(j_skip);
                                st.tos_in_rbp = true;
                                st.known_depth = 1;
                                cur_ip = fallthrough_ip;
                                continue;
                            }
                            let j_enter = e.js_rel32_placeholder();
                            if vm.ctx.ivt[skip_b0 as usize] == PRIM_DROP
                                && vm.ctx.ivt[unsafe { *((skip_ip + 1) as *const u8) } as usize]
                                    == PRIM_DROP
                                && vm.ctx.ivt[unsafe { *((skip_ip + 2) as *const u8) } as usize]
                                    == PRIM_LIT8
                                && !self.live_operands.contains(&(skip_ip + 3))
                                && vm.ctx.ivt[unsafe { *((skip_ip + 4) as *const u8) } as usize]
                                    == PRIM_RET
                            {
                                let ret_imm = unsafe { *((skip_ip + 3) as *const u8) } as i32;
                                self.mark_all_bytes(skip_ip, 5);
                                self.operand_addrs.insert(skip_ip + 3);
                                // Pop 2 (one is unflushed RBP), push ret_imm -> net R13 -= 8!
                                e.sub_r64_imm8(R13, 8);
                                if st.fast_tos_in_rbp {
                                    e.mov_r32_imm32(RBP, ret_imm as u32);
                                    e.ret();
                                } else {
                                    e.mov_mem_imm32(R13, 0, ret_imm);
                                    self.emit_ret_inline(&mut e, &mut st);
                                }
                            } else if vm.ctx.ivt[skip_b0 as usize] == PRIM_DROP
                                && vm.ctx.ivt[unsafe { *((skip_ip + 1) as *const u8) } as usize]
                                    >= PRIM_LIMIT
                                && self.is_inlinable_leaf(
                                    vm,
                                    vm.ctx.ivt[unsafe { *((skip_ip + 1) as *const u8) } as usize],
                                    0,
                                )
                                && vm.ctx.ivt[unsafe { *((skip_ip + 2) as *const u8) } as usize]
                                    == PRIM_LIT8
                                && !self.live_operands.contains(&(skip_ip + 3))
                                && vm.ctx.ivt[unsafe { *((skip_ip + 4) as *const u8) } as usize]
                                    == PRIM_OVER
                                && vm.ctx.ivt[unsafe { *((skip_ip + 5) as *const u8) } as usize]
                                    == PRIM_STORE64
                                && vm.ctx.ivt[unsafe { *((skip_ip + 6) as *const u8) } as usize]
                                    == PRIM_RET
                            {
                                // Fast leaf-else inline (e.g. make_tree's `drop alloc_node # 0 over st64 ;`)!
                                let leaf_target =
                                    vm.ctx.ivt[unsafe { *((skip_ip + 1) as *const u8) } as usize];
                                let store_imm = unsafe { *((skip_ip + 3) as *const u8) } as i32;
                                self.mark_all_bytes(skip_ip, 7);
                                self.operand_addrs.insert(skip_ip + 3);
                                let mut else_st = BlockState::new();
                                else_st.fast_ret = st.fast_ret;
                                else_st.fast_tos_in_rbp = st.fast_tos_in_rbp;
                                // Fast-path bump allocator leaf `r i d # k + w i ;` -> cancels sub/add r13!
                                let leaf_is_bump = vm.ctx.ivt
                                    [unsafe { *(leaf_target as *const u8) } as usize]
                                    == PRIM_REG_GET
                                    && vm.ctx.ivt
                                        [unsafe { *((leaf_target + 2) as *const u8) } as usize]
                                        == PRIM_DUP
                                    && vm.ctx.ivt
                                        [unsafe { *((leaf_target + 3) as *const u8) } as usize]
                                        == PRIM_LIT8
                                    && !self.live_operands.contains(&(leaf_target + 4))
                                    && vm.ctx.ivt
                                        [unsafe { *((leaf_target + 5) as *const u8) } as usize]
                                        >= PRIM_LIMIT
                                    && self.is_std_add_routine(
                                        vm,
                                        vm.ctx.ivt
                                            [unsafe { *((leaf_target + 5) as *const u8) } as usize],
                                    )
                                    && vm.ctx.ivt
                                        [unsafe { *((leaf_target + 6) as *const u8) } as usize]
                                        == PRIM_REG_PUT
                                    && (unsafe { *((leaf_target + 7) as *const u8) }
                                        & REG_INDEX_MASK)
                                        == (unsafe { *((leaf_target + 1) as *const u8) }
                                            & REG_INDEX_MASK)
                                    && vm.ctx.ivt
                                        [unsafe { *((leaf_target + 8) as *const u8) } as usize]
                                        == PRIM_RET;
                                if leaf_is_bump {
                                    let reg_i = unsafe { *((leaf_target + 1) as *const u8) }
                                        & REG_INDEX_MASK;
                                    let bump_k = unsafe { *((leaf_target + 4) as *const u8) };
                                    self.mark_all_bytes(leaf_target, 9);
                                    self.operand_addrs.insert(leaf_target + 4);
                                    self.mark_all_bytes(
                                        vm.ctx.ivt
                                            [unsafe { *((leaf_target + 5) as *const u8) } as usize],
                                        6,
                                    );
                                    // Drop replaces unflushed TOS in RBP with new node pointer -> zero R13 touch!
                                    emit_reg_load_to(&mut e, RBP, reg_i);
                                    emit_reg_add_imm8(&mut e, reg_i, bump_k as i8);
                                    e.mov_mem_imm32(RBP, 0, store_imm);
                                    else_st.tos_in_rbp = true;
                                    if !else_st.fast_tos_in_rbp {
                                        else_st.flush_tos(&mut e);
                                    }
                                    self.emit_ret_inline(&mut e, &mut else_st);
                                } else {
                                    e.sub_r64_imm8(R13, 8);
                                    self.emit_inlined_leaf(
                                        &mut e,
                                        &mut else_st,
                                        vm,
                                        leaf_target,
                                        skip_ip + 2,
                                        0,
                                    );
                                    else_st.load_tos(&mut e);
                                    e.mov_mem_imm32(RBP, 0, store_imm);
                                    if !else_st.fast_tos_in_rbp {
                                        else_st.flush_tos(&mut e);
                                    }
                                    self.emit_ret_inline(&mut e, &mut else_st);
                                }
                                st.cold.extend(else_st.cold);
                            } else if vm.ctx.ivt[skip_b0 as usize] == PRIM_DROP
                                && skip_ip >= fallthrough_ip + 2
                                && vm.ctx.ivt
                                    [unsafe { *((skip_ip - 2) as *const u8) } as usize]
                                    == PRIM_JUMP
                                && unsafe { *((skip_ip - 1) as *const i8) } < 0
                            {
                                // Loop-exit `while ... repeat drop`: skip flush of RBP + skip `drop`!
                                self.mark_opcode_byte(skip_ip);
                                e.sub_r64_imm8(R13, 8);
                                let j_fwd = e.jmp_rel32_placeholder();
                                st.fwd_patches.entry(skip_ip + 1).or_default().push(j_fwd);
                            } else if vm.ctx.ivt[skip_b0 as usize] == PRIM_RET {
                                self.mark_opcode_byte(skip_ip);
                                if !st.fast_tos_in_rbp {
                                    st.flush_tos(&mut e);
                                }
                                self.emit_ret_inline(&mut e, &mut st);
                            } else {
                                st.flush_tos(&mut e);
                                let j_fwd = e.jmp_rel32_placeholder();
                                st.fwd_patches.entry(skip_ip).or_default().push(j_fwd);
                            }
                            let enter_pos = e.pos;
                            e.patch_rel32(j_enter, enter_pos);
                            // On enter path, RBP still holds TOS (skip path handled separately)!
                            st.tos_in_rbp = true;
                            st.known_depth = st.known_depth.max(1);
                            cur_ip = fallthrough_ip;
                            continue;
                        }
                    }

                    // --- Peephole: `dup G ld64 lt if` (e.g. mark_multiples prologue `dup G_END ld64 lt if`!) ---
                    if let Some((off_val, g_len, hp_t, hp_add, opt_add)) =
                        self.match_hp_global_at(vm, cur_ip + 1)
                    {
                        let p_ld = cur_ip + 1 + g_len;
                        if vm.ctx.ivt[unsafe { *(p_ld as *const u8) } as usize] == PRIM_LOAD64
                            && self.match_lt_at(vm, p_ld + 1)
                        {
                            if let Some((len, rel_addr, fallthrough_ip)) =
                                self.match_forth_if_at(vm, p_ld + 5)
                            {
                                self.mark_all_bytes(cur_ip, (fallthrough_ip - 1) - cur_ip);
                                if g_len == 4 {
                                    self.operand_addrs.insert(cur_ip + 3);
                                }
                                self.operand_addrs.insert(rel_addr);
                                self.live_operands.insert(rel_addr);
                                self.mark_all_bytes(hp_t, 6);
                                self.mark_all_bytes(hp_add, 6);
                                if let Some(at) = opt_add {
                                    self.mark_all_bytes(at, 6);
                                }
                                self.ensure_depth(&mut e, &mut st, 1);
                                st.load_tos(&mut e); // rbp = a (stays live on stack!)
                                e.mov_r64_r64(RAX, RBP);
                                e.sub_r64_mem(RAX, R15, off_val); // a - heap[off]: SF=1 iff a < heap[off] (enter!)
                                let j_enter = e.js_rel32_placeholder();
                                let skip_ip = fallthrough_ip + len as u64;
                                if vm.ctx.ivt[unsafe { *(skip_ip as *const u8) } as usize]
                                    == PRIM_DROP
                                    && vm.ctx.ivt[unsafe { *((skip_ip + 1) as *const u8) } as usize]
                                        == PRIM_RET
                                {
                                    // e.g. mark_multiples skip -> `drop ;`!
                                    self.mark_all_bytes(skip_ip, 2);
                                    e.sub_r64_imm8(R13, 8);
                                    e.mov_r64_imm64(RDX, rel_addr);
                                    e.mov_mem8_imm8(RDX, 0, len);
                                    self.emit_ret_inline(&mut e, &mut st);
                                } else {
                                    st.flush_tos(&mut e);
                                    e.mov_r64_imm64(RDX, rel_addr);
                                    e.mov_mem8_imm8(RDX, 0, len);
                                    self.emit_patchable_jmp(&mut e, &mut st, skip_ip);
                                }
                                let enter_pos = e.pos;
                                e.patch_rel32(j_enter, enter_pos);
                                st.tos_in_rbp = true;
                                st.known_depth = 1;
                                e.mov_r64_imm64(RDX, rel_addr);
                                e.mov_mem8_imm8(RDX, 0, 0);
                                cur_ip = fallthrough_ip;
                                continue;
                            }
                        }
                    }
                    // `dup hp # off + r i + !` (e.g. `dup A_COUNT r 3 add st8` in rotate_step!)
                    // Stores TOS byte into heap[off + reg_i] while keeping TOS live in RBP (zero r13 traffic!)
                    if let Some((off_val, g_len, hp_t, hp_add, opt_add)) =
                        self.match_hp_global_at(vm, cur_ip + 1)
                    {
                        let p_reg = cur_ip + 1 + g_len;
                        if vm.ctx.ivt[unsafe { *(p_reg as *const u8) } as usize] == PRIM_REG_GET {
                            let r_idx =
                                unsafe { *((p_reg + 1) as *const u8) } & REG_INDEX_MASK;
                            let e_add =
                                vm.ctx.ivt[unsafe { *((p_reg + 2) as *const u8) } as usize];
                            if e_add >= PRIM_LIMIT
                                && self.is_std_add_routine(vm, e_add)
                                && vm.ctx.ivt[unsafe { *((p_reg + 3) as *const u8) } as usize]
                                    == PRIM_STORE8
                            {
                                self.mark_all_bytes(cur_ip, (p_reg + 4) - cur_ip);
                                if g_len == 4 {
                                    self.operand_addrs.insert(cur_ip + 3);
                                }
                                self.mark_all_bytes(hp_t, 6);
                                self.mark_all_bytes(hp_add, 6);
                                if let Some(at) = opt_add {
                                    self.mark_all_bytes(at, 6);
                                }
                                self.mark_all_bytes(e_add, 6);
                                self.ensure_depth(&mut e, &mut st, 1);
                                st.load_tos(&mut e); // rbp stays live!
                                e.lea_r64_mem(RAX, R15, off_val);
                                if is_hw_pinned_reg(r_idx) {
                                    e.mov_sib8_r8(RAX, HW_REGS[r_idx as usize], RBP);
                                } else {
                                    e.add_r64_mem(RAX, R12, reg_ctx_offset(r_idx) as i32);
                                    e.mov_mem8_r8(RAX, 0, RBP);
                                }
                                cur_ip = p_reg + 4;
                                continue;
                            }
                        }
                    }
                }

                // --- Peephole: `swap # <imm> <add> [` (e.g. `swap # 8 add ld64` in check_tree!) ---
                if entry == PRIM_SWAP {
                    let b1 = unsafe { *((cur_ip + 1) as *const u8) };
                    let imm_addr = cur_ip + 2;
                    let b3 = unsafe { *((cur_ip + 3) as *const u8) };
                    let b4 = unsafe { *((cur_ip + 4) as *const u8) };
                    let e3 = vm.ctx.ivt[b3 as usize];
                    if vm.ctx.ivt[b1 as usize] == PRIM_LIT8
                        && !self.live_operands.contains(&imm_addr)
                        && e3 >= PRIM_LIMIT
                        && self.is_std_add_routine(vm, e3)
                        && vm.ctx.ivt[b4 as usize] == PRIM_LOAD64
                    {
                        let imm = unsafe { *(imm_addr as *const u8) } as i32;
                        self.mark_all_bytes(cur_ip, 5);
                        self.operand_addrs.insert(imm_addr);
                        self.mark_all_bytes(e3, 6);
                        self.ensure_depth(&mut e, &mut st, 2);
                        st.load_tos(&mut e); // rbp = old tos
                        e.mov_r64_mem(RAX, R13, -8); // rax = old nos
                        e.mov_mem_r64(R13, -8, RBP); // new nos = old tos
                        if imm != 0 {
                            e.lea_r64_mem(RAX, RAX, imm);
                        }
                        self.emit_ctx_load_sync(&mut e, &mut st, RAX);
                        e.mov_r64_mem(RBP, RAX, 0); // new tos = *(old_nos + imm)
                        cur_ip += 5;
                        continue;
                    }
                }

                // --- Peephole: `dup hp # <off> + [ lt not until` (zero r13 traffic!) ---
                if entry == PRIM_DUP {
                    let b1 = unsafe { *((cur_ip + 1) as *const u8) };
                    let e1 = vm.ctx.ivt[b1 as usize];
                    if e1 >= PRIM_LIMIT {
                        if let Some((40, add_t1)) = self.match_std_ctx_field_routine(vm, e1) {
                            let b2 = unsafe { *((cur_ip + 2) as *const u8) };
                            let off_addr = cur_ip + 3;
                            let b4 = unsafe { *((cur_ip + 4) as *const u8) };
                            let b5 = unsafe { *((cur_ip + 5) as *const u8) };
                            if vm.ctx.ivt[b2 as usize] == PRIM_LIT8
                                && !self.live_operands.contains(&off_addr)
                                && vm.ctx.ivt[b4 as usize] >= PRIM_LIMIT
                                && self.is_std_add_routine(vm, vm.ctx.ivt[b4 as usize])
                                && vm.ctx.ivt[b5 as usize] == PRIM_LOAD64
                                && self.match_lt_at(vm, cur_ip + 6)
                                && self.match_not_at(vm, cur_ip + 10)
                            {
                                if let Some((rel, rel_addr, fallthrough_ip)) =
                                    self.match_forth_until_at(vm, cur_ip + 16)
                                {
                                    let off_val = unsafe { *(off_addr as *const u8) } as i32;
                                    self.mark_all_bytes(e1, 6);
                                    self.mark_all_bytes(add_t1, 6);
                                    self.mark_all_bytes(vm.ctx.ivt[b4 as usize], 6);
                                    self.mark_all_bytes(cur_ip, 26); // all except rel_addr
                                    self.operand_addrs.insert(off_addr);
                                    self.operand_addrs.insert(rel_addr);
                                    self.live_operands.insert(rel_addr);
                                    self.ensure_depth(&mut e, &mut st, 1);
                                    st.load_tos(&mut e); // rbp = a
                                    let loop_ip = (fallthrough_ip as i64 + rel as i64) as u64;
                                    if let Some(&(hdr_pos, hdr_depth)) = st.rbp_entries.get(&loop_ip)
                                    {
                                        if st.known_depth >= hdr_depth {
                                            // Tight self-loop fast path: keep TOS in RBP across back-edge!
                                            // ZERO r13 stores/reloads, ZERO underflow checks, ONE backward `js`!
                                            e.mov_r64_r64(RCX, RBP);
                                            e.sub_r64_mem(RCX, R15, off_val);
                                            e.js_rel32_to(hdr_pos);
                                            e.mov_r64_imm64(RDX, rel_addr);
                                            e.mov_mem8_imm8(RDX, 0, 0);
                                            cur_ip = fallthrough_ip;
                                            continue;
                                        }
                                    }
                                    e.mov_mem_r64(R13, 0, RBP);
                                    st.tos_in_rbp = false;
                                    st.known_depth = 0;
                                    e.mov_r64_r64(RCX, RBP);
                                    e.sub_r64_mem(RCX, R15, off_val); // a - heap[off]: SF=1 iff a < heap[off]
                                    if let Some(&hdr_pos) = st.clean_entries.get(&loop_ip) {
                                        e.js_rel32_to(hdr_pos);
                                    } else if let Some(&target_native) = self.blocks.get(&loop_ip) {
                                        e.js_abs_rel32(target_native);
                                    } else {
                                        let j_exit = e.jns_rel32_placeholder();
                                        self.emit_patchable_jmp(&mut e, &mut st, loop_ip);
                                        let exit_pos = e.pos;
                                        e.patch_rel32(j_exit, exit_pos);
                                    }
                                    e.mov_r64_imm64(RDX, rel_addr);
                                    e.mov_mem8_imm8(RDX, 0, 0);
                                    cur_ip = fallthrough_ip;
                                    continue;
                                }
                            }
                        }
                    }
                    // `dup hp # off + r i + !` (e.g. `dup A_COUNT r 3 add st8` in rotate_step!)
                    // Stores TOS byte into heap[off + reg_i] while keeping TOS live in RBP (zero r13 traffic!)
                    if let Some((off_val, g_len, hp_t, hp_add, opt_add)) =
                        self.match_hp_global_at(vm, cur_ip + 1)
                    {
                        let p_reg = cur_ip + 1 + g_len;
                        if vm.ctx.ivt[unsafe { *(p_reg as *const u8) } as usize] == PRIM_REG_GET {
                            let r_idx =
                                unsafe { *((p_reg + 1) as *const u8) } & REG_INDEX_MASK;
                            let e_add =
                                vm.ctx.ivt[unsafe { *((p_reg + 2) as *const u8) } as usize];
                            if e_add >= PRIM_LIMIT
                                && self.is_std_add_routine(vm, e_add)
                                && vm.ctx.ivt[unsafe { *((p_reg + 3) as *const u8) } as usize]
                                    == PRIM_STORE8
                            {
                                self.mark_all_bytes(cur_ip, (p_reg + 4) - cur_ip);
                                if g_len == 4 {
                                    self.operand_addrs.insert(cur_ip + 3);
                                }
                                self.mark_all_bytes(hp_t, 6);
                                self.mark_all_bytes(hp_add, 6);
                                if let Some(at) = opt_add {
                                    self.mark_all_bytes(at, 6);
                                }
                                self.mark_all_bytes(e_add, 6);
                                self.ensure_depth(&mut e, &mut st, 1);
                                st.load_tos(&mut e); // rbp stays live!
                                e.lea_r64_mem(RAX, R15, off_val);
                                if is_hw_pinned_reg(r_idx) {
                                    e.mov_sib8_r8(RAX, HW_REGS[r_idx as usize], RBP);
                                } else {
                                    e.add_r64_mem(RAX, R12, reg_ctx_offset(r_idx) as i32);
                                    e.mov_mem8_r8(RAX, 0, RBP);
                                }
                                cur_ip = p_reg + 4;
                                continue;
                            }
                        }
                    }
                }

                // --- Peephole fusions for LIT8-prefixed idioms (100% operand-live!) ---
                if entry == PRIM_LIT8 {
                    let imm_addr = cur_ip + 1;
                    let op2 = unsafe { *((cur_ip + 2) as *const u8) };
                    let entry2 = vm.ctx.ivt[op2 as usize];

                    // Pattern 0a: `# <const_imm> lt/gt if/until` (Lean-verified `eval_{lt,gt}_imm_{if,until}_offset_spec`!)
                    if !self.live_operands.contains(&imm_addr) {
                        let imm = unsafe { *(imm_addr as *const u8) };
                        // `# <imm> lt if`: `# <imm> - # 63 >` + `if` (20 bytes)
                        if self.match_lt_at(vm, cur_ip + 2) {
                            if let Some((len, rel_addr, fallthrough_ip)) =
                                self.match_forth_if_at(vm, cur_ip + 6)
                            {
                                self.mark_all_bytes(cur_ip, 19);
                                self.operand_addrs.insert(imm_addr);
                                self.operand_addrs.insert(rel_addr);
                                self.live_operands.insert(rel_addr);
                                self.ensure_depth(&mut e, &mut st, 1);
                                if st.tos_in_rbp {
                                    e.mov_r64_r64(RAX, RBP);
                                    st.tos_in_rbp = false;
                                } else {
                                    e.mov_r64_mem(RAX, R13, 0);
                                }
                                e.sub_r64_imm8(R13, 8);
                                st.known_depth = 0;
                                e.sub_r64_imm32(RAX, imm as i32); // a - imm: SF=1 iff a < imm (enter!)
                                let skip_ip = fallthrough_ip + len as u64;
                                let j_skip = e.jns_rel32_placeholder();
                                st.fwd_patches.entry(skip_ip).or_default().push(j_skip);
                                cur_ip = fallthrough_ip;
                                continue;
                            }
                            if let Some((rel, rel_addr, fallthrough_ip)) =
                                self.match_forth_until_at(vm, cur_ip + 6)
                            {
                                self.mark_all_bytes(cur_ip, 16);
                                self.operand_addrs.insert(imm_addr);
                                self.operand_addrs.insert(rel_addr);
                                self.live_operands.insert(rel_addr);
                                self.ensure_depth(&mut e, &mut st, 1);
                                if st.tos_in_rbp {
                                    e.mov_r64_r64(RAX, RBP);
                                    st.tos_in_rbp = false;
                                } else {
                                    e.mov_r64_mem(RAX, R13, 0);
                                }
                                e.sub_r64_imm8(R13, 8);
                                st.known_depth = 0;
                                let loop_ip = (fallthrough_ip as i64 + rel as i64) as u64;
                                e.sub_r64_imm32(RAX, imm as i32); // SF=1 iff a < imm -> EXIT!
                                if let Some(&hdr_pos) = st.clean_entries.get(&loop_ip) {
                                    e.jns_rel32_to(hdr_pos);
                                } else if let Some(&target_native) =
                                    (!st.fast_ret).then(|| self.blocks.get(&loop_ip)).flatten()
                                {
                                    e.jns_abs_rel32(target_native);
                                } else {
                                    let j_exit = e.js_rel32_placeholder();
                                    self.emit_patchable_jmp(&mut e, &mut st, loop_ip);
                                    let exit_pos = e.pos;
                                    e.patch_rel32(j_exit, exit_pos);
                                }
                                cur_ip = fallthrough_ip;
                                continue;
                            }
                        }
                        // `# <imm> gt if` / `# <imm> gt until`: `# <imm> x - # 63 >` + `if` / `until`
                        if self.match_gt_at(vm, cur_ip + 2) {
                            if let Some((len, rel_addr, fallthrough_ip)) =
                                self.match_forth_if_at(vm, cur_ip + 7)
                            {
                                self.mark_all_bytes(cur_ip, 20);
                                self.operand_addrs.insert(imm_addr);
                                self.operand_addrs.insert(rel_addr);
                                self.live_operands.insert(rel_addr);
                                self.ensure_depth(&mut e, &mut st, 1);
                                if st.tos_in_rbp {
                                    e.mov_r64_r64(RCX, RBP);
                                    st.tos_in_rbp = false;
                                } else {
                                    e.mov_r64_mem(RCX, R13, 0);
                                }
                                e.sub_r64_imm8(R13, 8);
                                st.known_depth = 0;
                                if imm == 0 {
                                    e.xor_r32_r32(RAX, RAX);
                                } else {
                                    e.mov_r32_imm32(RAX, imm as u32);
                                }
                                e.sub_r64_r64(RAX, RCX); // imm - a: SF=1 iff a > imm (enter!)
                                let skip_ip = fallthrough_ip + len as u64;
                                let j_skip = e.jns_rel32_placeholder();
                                st.fwd_patches.entry(skip_ip).or_default().push(j_skip);
                                cur_ip = fallthrough_ip;
                                continue;
                            }
                            if let Some((rel, rel_addr, fallthrough_ip)) =
                                self.match_forth_until_at(vm, cur_ip + 7)
                            {
                                self.mark_all_bytes(cur_ip, 17);
                                self.operand_addrs.insert(imm_addr);
                                self.operand_addrs.insert(rel_addr);
                                self.live_operands.insert(rel_addr);
                                self.ensure_depth(&mut e, &mut st, 1);
                                if st.tos_in_rbp {
                                    e.mov_r64_r64(RCX, RBP);
                                    st.tos_in_rbp = false;
                                } else {
                                    e.mov_r64_mem(RCX, R13, 0);
                                }
                                e.sub_r64_imm8(R13, 8);
                                st.known_depth = 0;
                                let loop_ip = (fallthrough_ip as i64 + rel as i64) as u64;
                                if imm == 0 {
                                    e.xor_r32_r32(RAX, RAX);
                                } else {
                                    e.mov_r32_imm32(RAX, imm as u32);
                                }
                                e.sub_r64_r64(RAX, RCX); // imm - a: SF=1 iff a > imm -> EXIT!
                                if let Some(&hdr_pos) = st.clean_entries.get(&loop_ip) {
                                    e.jns_rel32_to(hdr_pos);
                                } else if let Some(&target_native) =
                                    (!st.fast_ret).then(|| self.blocks.get(&loop_ip)).flatten()
                                {
                                    e.jns_abs_rel32(target_native);
                                } else {
                                    let j_exit = e.js_rel32_placeholder();
                                    self.emit_patchable_jmp(&mut e, &mut st, loop_ip);
                                    let exit_pos = e.pos;
                                    e.patch_rel32(j_exit, exit_pos);
                                }
                                cur_ip = fallthrough_ip;
                                continue;
                            }
                        }
                        // `# <const_imm> w <idx>` -> 1-insn `mov reg_i, imm` (ZERO stack traffic!)
                        if entry2 == PRIM_REG_PUT {
                            let reg_idx = unsafe { *((cur_ip + 3) as *const u8) } & REG_INDEX_MASK;
                            self.is_live_operand(imm_addr);
                            self.mark_opcode_byte(cur_ip + 2);
                            self.mark_opcode_byte(cur_ip + 3);
                            if is_hw_pinned_reg(reg_idx) {
                                let hw = HW_REGS[reg_idx as usize];
                                if imm == 0 {
                                    e.xor_r32_r32(hw, hw);
                                } else {
                                    e.mov_r32_imm32(hw, imm as u32);
                                }
                            } else {
                                e.mov_mem_imm32(R12, reg_ctx_offset(reg_idx) as i32, imm as i32);
                            }
                            cur_ip += 4;
                            continue;
                        }
                        // `# <const_imm> o !` / `# <const_imm> o ]` (native `PRIM_OVER` fast store + rbp loop header!)
                        if entry2 == PRIM_OVER {
                            let op3 = unsafe { *((cur_ip + 3) as *const u8) };
                            if vm.ctx.ivt[op3 as usize] == PRIM_STORE8 {
                                // Fast 4x unrolled register strided fill:
                                //   `# <imm> o ! r <step> + d r <end> lt not until` (e.g. `mark_multiples`!)
                                // Under domain-separated pure data stores (`!`), ZERO aliasing checks needed!
                                if vm.ctx.ivt[unsafe { *((cur_ip + 4) as *const u8) } as usize]
                                    == PRIM_REG_GET
                                {
                                    let step_idx =
                                        unsafe { *((cur_ip + 5) as *const u8) } & REG_INDEX_MASK;
                                    let add_op = unsafe { *((cur_ip + 6) as *const u8) };
                                    let add_e = vm.ctx.ivt[add_op as usize];
                                    if add_e >= PRIM_LIMIT
                                        && self.is_std_add_routine(vm, add_e)
                                        && vm.ctx.ivt
                                            [unsafe { *((cur_ip + 7) as *const u8) } as usize]
                                            == PRIM_DUP
                                        && vm.ctx.ivt
                                            [unsafe { *((cur_ip + 8) as *const u8) } as usize]
                                            == PRIM_REG_GET
                                        && self.match_lt_at(vm, cur_ip + 10)
                                        && self.match_not_at(vm, cur_ip + 14)
                                    {
                                        let end_idx = unsafe { *((cur_ip + 9) as *const u8) }
                                            & REG_INDEX_MASK;
                                        if let Some((rel, rel_addr, fallthrough_ip)) =
                                            self.match_forth_until_at(vm, cur_ip + 20)
                                        {
                                            let target_ip =
                                                (fallthrough_ip as i64 + rel as i64) as u64;
                                            if target_ip == cur_ip {
                                                self.mark_all_bytes(
                                                    cur_ip,
                                                    (fallthrough_ip - 1) - cur_ip,
                                                );
                                                self.operand_addrs.insert(imm_addr);
                                                self.operand_addrs.insert(rel_addr);
                                                self.live_operands.insert(rel_addr);
                                                self.mark_all_bytes(add_e, 6);
                                                self.ensure_depth(&mut e, &mut st, 1);
                                                st.load_tos(&mut e); // rbp = ptr0
                                                emit_reg_load_to(&mut e, RSI, step_idx);
                                                emit_reg_load_to(&mut e, RDI, end_idx);
                                                // Safe span check (prevents wraparound on 4x unroll)
                                                e.lea_r64_mem(RAX, RSI, -1);
                                                e.cmp_r64_imm32(RAX, (MAX_HOIST_SPAN - 1) as i32);
                                                let j_fb1 = e.ja_rel32_placeholder();
                                                e.cmp_r64_r64(RBP, RDI);
                                                let j_fb2 = e.jae_rel32_placeholder();
                                                e.mov_r64_r64(RAX, RDI);
                                                e.sub_r64_r64(RAX, RBP);
                                                e.cmp_r64_imm32(RAX, MAX_HOIST_SPAN as i32);
                                                let j_fb3 = e.ja_rel32_placeholder();
                                                // 8x unrolled 4-way parallel SIB fill loop (aligned to 16B)!
                                                // Breaks the 8-cycle serial `add rbp, rsi` chain into 2 cycles.
                                                e.mov_r64_r64(RDX, RSI);
                                                e.shl_r64_imm8(RDX, 3); // 8 * stride
                                                e.cmp_r64_r64(RAX, RDX);
                                                let j_tail = e.jb_rel32_placeholder();
                                                e.mov_r64_r64(RCX, RDI);
                                                e.sub_r64_r64(RCX, RDX); // end - 8*stride
                                                e.lea_r64_sib(RAX, RSI, RSI, 1); // 3 * stride
                                                e.mov_r64_r64(RDX, RSI);
                                                e.shl_r64_imm8(RDX, 2); // 4 * stride
                                                while e.pos % 16 != 0 {
                                                    e.u8(0x90);
                                                }
                                                let loop8_pos = e.pos;
                                                for _ in 0..2 {
                                                    e.mov_mem8_imm8(RBP, 0, imm);
                                                    e.mov_sib8_imm8(RBP, RSI, 0, imm);
                                                    e.mov_sib8_imm8(RBP, RSI, 1, imm);
                                                    e.mov_sib8_imm8(RBP, RAX, 0, imm);
                                                    e.add_r64_r64(RBP, RDX);
                                                }
                                                e.cmp_r64_r64(RBP, RCX);
                                                e.jb_rel32_to(loop8_pos);
                                                let tail_pos = e.pos;
                                                e.patch_rel32(j_tail, tail_pos);
                                                e.cmp_r64_r64(RBP, RDI);
                                                let j_done1 = e.jae_rel32_placeholder();
                                                let loop1_pos = e.pos;
                                                e.mov_mem8_imm8(RBP, 0, imm);
                                                e.add_r64_r64(RBP, RSI);
                                                e.cmp_r64_r64(RBP, RDI);
                                                e.jb_rel32_to(loop1_pos);
                                                let j_done2 = e.jmp_rel32_placeholder();
                                                // Fallback for edge cases
                                                let fb_pos = e.pos;
                                                e.patch_rel32(j_fb1, fb_pos);
                                                e.patch_rel32(j_fb2, fb_pos);
                                                e.patch_rel32(j_fb3, fb_pos);
                                                let fb_loop = e.pos;
                                                e.mov_mem8_imm8(RBP, 0, imm);
                                                e.add_r64_r64(RBP, RSI);
                                                e.mov_r64_r64(RAX, RBP);
                                                e.sub_r64_r64(RAX, RDI);
                                                e.js_rel32_to(fb_loop);
                                                let done_pos = e.pos;
                                                e.patch_rel32(j_done1, done_pos);
                                                e.patch_rel32(j_done2, done_pos);
                                                cur_ip = fallthrough_ip;
                                                continue;
                                            }
                                        }
                                    }
                                }
                                self.is_live_operand(imm_addr);
                                self.mark_opcode_byte(cur_ip + 2);
                                self.mark_opcode_byte(cur_ip + 3);
                                self.ensure_depth(&mut e, &mut st, 1);
                                st.load_tos(&mut e); // rbp = ptr
                                st.rbp_entries.insert(cur_ip, (e.pos, st.known_depth));
                                e.mov_mem8_imm8(RBP, 0, imm);
                                cur_ip += 4;
                                continue;
                            }
                            if vm.ctx.ivt[op3 as usize] == PRIM_STORE64 {
                                self.is_live_operand(imm_addr);
                                self.mark_opcode_byte(cur_ip + 2);
                                self.mark_opcode_byte(cur_ip + 3);
                                self.ensure_depth(&mut e, &mut st, 1);
                                st.load_tos(&mut e); // rbp = ptr
                                e.mov_mem_imm32(RBP, 0, imm as i32);
                                cur_ip += 4;
                                continue;
                            }
                        }
                        // `# <const_op> V` (inline 4x-unrolled AVX2+FMA `f64` vector kernel, zero C calls!)
                        if self.has_avx2_fma
                            && entry2 == PRIM_VEC
                            && is_inline_avx2_vec_op(imm as u64)
                        {
                            self.mark_all_bytes(cur_ip, 3);
                            self.operand_addrs.insert(imm_addr);
                            self.ensure_depth(&mut e, &mut st, 4);
                            if st.tos_in_rbp {
                                e.mov_r64_r64(RCX, RBP); // len
                                st.tos_in_rbp = false;
                            } else {
                                e.mov_r64_mem(RCX, R13, 0);
                            }
                            e.mov_r64_mem(RDX, R13, -8); // dst
                            e.mov_r64_mem(RSI, R13, -16); // b
                            e.mov_r64_mem(RAX, R13, -24); // a
                            e.sub_r64_imm8(R13, 32);
                            st.known_depth = (st.known_depth - 4).max(0);
                            emit_inline_vec_avx2(&mut e, imm as u64, true);
                            cur_ip += 3;
                            continue;
                        }
                        // `# a # b -` (e.g. `# 0 # 1 -` = `-1` literal!) -> single imm load!
                        if entry2 == PRIM_LIT8
                            && !self.live_operands.contains(&(cur_ip + 3))
                            && vm.ctx.ivt[unsafe { *((cur_ip + 4) as *const u8) } as usize]
                                == PRIM_SUB
                        {
                            let imm2 = unsafe { *((cur_ip + 3) as *const u8) };
                            let diff = (imm as i64) - (imm2 as i64);
                            self.mark_all_bytes(cur_ip, 5);
                            self.operand_addrs.insert(imm_addr);
                            self.operand_addrs.insert(cur_ip + 3);
                            st.flush_tos(&mut e);
                            if diff >= 0 {
                                e.mov_r32_imm32(RBP, diff as u32);
                            } else {
                                e.mov_r64_imm64(RBP, diff as u64);
                            }
                            e.add_r64_imm8(R13, 8);
                            st.tos_in_rbp = true;
                            st.known_depth += 1;
                            cur_ip += 5;
                            continue;
                        }
                        // `# <const_imm> <add>` -> 1-insn `add rbp, imm`!
                        if entry2 >= PRIM_LIMIT && self.is_std_add_routine(vm, entry2) {
                            self.is_live_operand(imm_addr);
                            self.mark_opcode_byte(cur_ip + 2);
                            self.mark_all_bytes(entry2, 6);
                            self.ensure_depth(&mut e, &mut st, 1);
                            st.load_tos(&mut e);
                            if imm != 0 {
                                e.add_r64_imm32(RBP, imm as i32);
                            }
                            cur_ip += 3;
                            continue;
                        }
                        // `# <const_imm> hp [# off +] ]` -> 1-insn `mov QWORD PTR [r15 + off], imm` (guard-free)!
                        if let Some((off, g_len, hp_t, hp_add, opt_add)) =
                            self.match_hp_global_at(vm, cur_ip + 2)
                        {
                            let st_ip = cur_ip + 2 + g_len;
                            if vm.ctx.ivt[unsafe { *(st_ip as *const u8) } as usize] == PRIM_STORE64
                                && is_guard_free_heap_store(
                                    off as u64,
                                    8,
                                    self.rt.heap_size,
                                    self.rt.heap_has_code != 0,
                                )
                            {
                                self.mark_all_bytes(cur_ip, 2 + g_len + 1);
                                self.operand_addrs.insert(imm_addr);
                                if g_len == 4 {
                                    self.operand_addrs.insert(cur_ip + 4);
                                }
                                self.mark_all_bytes(hp_t, 6);
                                self.mark_all_bytes(hp_add, 6);
                                if let Some(at) = opt_add {
                                    self.mark_all_bytes(at, 6);
                                }
                                e.mov_mem_imm32(R15, off, imm as i32);
                                cur_ip = st_ip + 1;
                                continue;
                            }
                        }
                    }

                    // Pattern 0b: `# <const_byte> <over> !` / `# <const_byte> <over> ]`
                    // Stores constant byte/u64 to *TOS without pushing/popping r13!
                    if entry2 >= PRIM_LIMIT {
                        if let Some(add_t) = self.match_std_over_routine(vm, entry2) {
                            let op3 = unsafe { *((cur_ip + 3) as *const u8) };
                            if vm.ctx.ivt[op3 as usize] == PRIM_STORE8
                                && !self.live_operands.contains(&imm_addr)
                            {
                                let val = unsafe { *(imm_addr as *const u8) };
                                // Pillar 1: Hoisted 4x unrolled strided byte-fill loop (mark_multiples!)
                                // Formally verified by `strided_loop_guard_sound` in Lean 4!
                                if self.rt.heap_has_code == 0 {
                                    if let Some((off_step, len_s, hp_s, hp_s_add, opt_s_add)) =
                                        self.match_hp_global_at(vm, cur_ip + 4)
                                    {
                                        let p_s_ld = cur_ip + 4 + len_s;
                                        let b_s_add = unsafe { *((p_s_ld + 1) as *const u8) };
                                        let e_s_add = vm.ctx.ivt[b_s_add as usize];
                                        if vm.ctx.ivt[unsafe { *(p_s_ld as *const u8) } as usize]
                                            == PRIM_LOAD64
                                            && e_s_add >= PRIM_LIMIT
                                            && self.is_std_add_routine(vm, e_s_add)
                                            && vm.ctx.ivt
                                                [unsafe { *((p_s_ld + 2) as *const u8) } as usize]
                                                == PRIM_DUP
                                        {
                                            if let Some((off_end, len_e, hp_e, hp_e_add, opt_e_add)) =
                                                self.match_hp_global_at(vm, p_s_ld + 3)
                                            {
                                                let p_e_ld = p_s_ld + 3 + len_e;
                                                if vm.ctx.ivt
                                                    [unsafe { *(p_e_ld as *const u8) } as usize]
                                                    == PRIM_LOAD64
                                                    && self.match_lt_at(vm, p_e_ld + 1)
                                                    && self.match_not_at(vm, p_e_ld + 5)
                                                {
                                                    if let Some((rel, rel_addr, fallthrough_ip)) =
                                                        self.match_forth_until_at(vm, p_e_ld + 11)
                                                    {
                                                        let loop_ip =
                                                            (fallthrough_ip as i64 + rel as i64)
                                                                as u64;
                                                        if loop_ip == cur_ip {
                                                            self.mark_all_bytes(
                                                                cur_ip,
                                                                (fallthrough_ip - 1) - cur_ip,
                                                            );
                                                            self.operand_addrs.insert(imm_addr);
                                                            if len_s == 4 {
                                                                self.operand_addrs
                                                                    .insert(cur_ip + 6);
                                                            }
                                                            if len_e == 4 {
                                                                self.operand_addrs
                                                                    .insert(p_s_ld + 5);
                                                            }
                                                            self.operand_addrs.insert(rel_addr);
                                                            self.live_operands.insert(rel_addr);
                                                            self.mark_all_bytes(entry2, 10);
                                                            self.mark_all_bytes(add_t, 6);
                                                            self.mark_all_bytes(hp_s, 6);
                                                            self.mark_all_bytes(hp_s_add, 6);
                                                            if let Some(a) = opt_s_add {
                                                                self.mark_all_bytes(a, 6);
                                                            }
                                                            self.mark_all_bytes(e_s_add, 6);
                                                            self.mark_all_bytes(hp_e, 6);
                                                            self.mark_all_bytes(hp_e_add, 6);
                                                            if let Some(a) = opt_e_add {
                                                                self.mark_all_bytes(a, 6);
                                                            }
                                                            self.ensure_depth(&mut e, &mut st, 1);
                                                            st.load_tos(&mut e); // rbp = ptr0

                                                            // Pre-header check matching `strided_loop_guard` 1-to-1!
                                                            e.mov_r64_mem(RSI, R15, off_step);
                                                            e.mov_r64_mem(RDI, R15, off_end);
                                                            // 1. 1 <= stride <= MAX_HOIST_SPAN
                                                            e.lea_r64_mem(RAX, RSI, -1);
                                                            e.cmp_r64_imm32(
                                                                RAX,
                                                                (MAX_HOIST_SPAN - 1) as i32,
                                                            );
                                                            let j_fb1 = e.ja_rel32_placeholder();
                                                            // 2. ptr0 < end && end - ptr0 <= MAX_HOIST_SPAN
                                                            e.cmp_r64_r64(RBP, RDI);
                                                            let j_fb2 = e.jae_rel32_placeholder();
                                                            e.mov_r64_r64(RAX, RDI);
                                                            e.sub_r64_r64(RAX, RBP);
                                                            e.cmp_r64_imm32(
                                                                RAX,
                                                                MAX_HOIST_SPAN as i32,
                                                            );
                                                            let j_fb3 = e.ja_rel32_placeholder();
                                                            // 3. end <= u64::MAX - MAX_HOIST_SPAN
                                                            e.mov_r64_imm64(
                                                                RDX,
                                                                u64::MAX - MAX_HOIST_SPAN,
                                                            );
                                                            e.cmp_r64_r64(RDI, RDX);
                                                            let j_fb4 = e.ja_rel32_placeholder();
                                                            // 4. interval_disjoint(ptr0, end, r12, VMCTX_SIZE)
                                                            let j_fb5 = self
                                                                .emit_interval_disjoint_vmctx(
                                                                    &mut e, RBP, RDI,
                                                                );
                                                            // 5. interval_disjoint(ptr0, end, code_base, code_size)
                                                            let j_fb6 = self
                                                                .emit_interval_disjoint_code(
                                                                    &mut e, RBP, RDI,
                                                                );

                                                            // FAST 4x UNROLLED GUARD-FREE FILL LOOP!
                                                            e.mov_r64_r64(RDX, RSI);
                                                            e.shl_r64_imm8(RDX, 2); // rdx = 4 * stride
                                                            e.mov_r64_r64(RAX, RDI);
                                                            e.sub_r64_r64(RAX, RBP); // span = end - ptr0
                                                            e.cmp_r64_r64(RAX, RDX);
                                                            let j_tail = e.jb_rel32_placeholder();
                                                            e.mov_r64_r64(RCX, RDI);
                                                            e.sub_r64_r64(RCX, RDX); // limit4 = end - 4*stride
                                                            let loop4_pos = e.pos;
                                                            for _ in 0..4 {
                                                                e.mov_mem8_imm8(RBP, 0, val);
                                                                e.add_r64_r64(RBP, RSI);
                                                            }
                                                            e.cmp_r64_r64(RBP, RCX);
                                                            e.jb_rel32_to(loop4_pos);

                                                            let tail_pos = e.pos;
                                                            e.patch_rel32(j_tail, tail_pos);
                                                            e.cmp_r64_r64(RBP, RDI);
                                                            let j_fast_done =
                                                                e.jae_rel32_placeholder();
                                                            let loop1_pos = e.pos;
                                                            e.mov_mem8_imm8(RBP, 0, val);
                                                            e.add_r64_r64(RBP, RSI);
                                                            e.cmp_r64_r64(RBP, RDI);
                                                            e.jb_rel32_to(loop1_pos);
                                                            let j_after_fast =
                                                                e.jmp_rel32_placeholder();

                                                            // FALLBACK: guarded per-iteration loop (100% sound for all edge cases!)
                                                            let fb_pos = e.pos;
                                                            e.patch_rel32(j_fb1, fb_pos);
                                                            e.patch_rel32(j_fb2, fb_pos);
                                                            e.patch_rel32(j_fb3, fb_pos);
                                                            e.patch_rel32(j_fb4, fb_pos);
                                                            e.patch_rel32(j_fb5, fb_pos);
                                                            e.patch_rel32(j_fb6, fb_pos);
                                                            let fb_loop = e.pos;
                                                            self.emit_unified_store(
                                                                &mut e,
                                                                &mut st,
                                                                RBP,
                                                                1,
                                                                Some(val),
                                                                cur_ip + 4,
                                                                true,
                                                            );
                                                            e.add_r64_mem(RBP, R15, off_step);
                                                            e.mov_r64_r64(RCX, RBP);
                                                            e.sub_r64_mem(RCX, R15, off_end);
                                                            e.js_rel32_to(fb_loop);

                                                            let done_pos = e.pos;
                                                            e.patch_rel32(j_fast_done, done_pos);
                                                            e.patch_rel32(j_after_fast, done_pos);
                                                            e.mov_r64_imm64(RDX, rel_addr);
                                                            e.mov_mem8_imm8(RDX, 0, 0);
                                                            cur_ip = fallthrough_ip;
                                                            continue;
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                                self.is_live_operand(imm_addr);
                                self.mark_opcode_byte(cur_ip + 2);
                                self.mark_opcode_byte(cur_ip + 3);
                                self.mark_all_bytes(entry2, 10);
                                self.mark_all_bytes(add_t, 6);
                                // Record intra-block `tos_in_rbp` loop header right AFTER loading TOS!
                                self.ensure_depth(&mut e, &mut st, 1);
                                st.load_tos(&mut e); // rbp = ptr
                                st.rbp_entries.insert(cur_ip, (e.pos, st.known_depth));
                                self.emit_unified_store(
                                    &mut e,
                                    &mut st,
                                    RBP,
                                    1,
                                    Some(val),
                                    cur_ip + 4,
                                    true,
                                );
                                cur_ip += 4;
                                continue;
                            }
                            if vm.ctx.ivt[op3 as usize] == PRIM_STORE64
                                && !self.live_operands.contains(&imm_addr)
                            {
                                let val = unsafe { *(imm_addr as *const u8) };
                                self.is_live_operand(imm_addr);
                                self.mark_opcode_byte(cur_ip + 2);
                                self.mark_opcode_byte(cur_ip + 3);
                                self.mark_all_bytes(entry2, 10);
                                self.mark_all_bytes(add_t, 6);
                                self.ensure_depth(&mut e, &mut st, 1);
                                st.load_tos(&mut e); // rbp = ptr (stays live!)
                                if val == 0 {
                                    e.xor_r32_r32(RCX, RCX);
                                } else {
                                    e.mov_r32_imm32(RCX, val as u32);
                                }
                                self.emit_unified_store(
                                    &mut e,
                                    &mut st,
                                    RBP,
                                    8,
                                    None,
                                    cur_ip + 4,
                                    true,
                                );
                                cur_ip += 4;
                                continue;
                            }
                        }
                    }

                    // Pattern 1: `# <imm> x - -` (Add idiom!)
                    if entry2 == PRIM_SWAP {
                        let op3 = unsafe { *((cur_ip + 3) as *const u8) };
                        let op4 = unsafe { *((cur_ip + 4) as *const u8) };
                        if vm.ctx.ivt[op3 as usize] == PRIM_SUB
                            && vm.ctx.ivt[op4 as usize] == PRIM_SUB
                        {
                            self.mark_opcode_byte(cur_ip + 2);
                            self.mark_opcode_byte(cur_ip + 3);
                            self.mark_opcode_byte(cur_ip + 4);
                            self.ensure_depth(&mut e, &mut st, 2);
                            st.load_tos(&mut e); // rbp = b
                            if !self.is_live_operand(imm_addr)
                                && unsafe { *(imm_addr as *const u8) } == 0
                            {
                                e.sub_r64_imm8(R13, 8);
                                e.add_r64_mem(RBP, R13, 0); // a + b in 2 insns!
                            } else {
                                e.movzx_r64_mem8_abs(RAX, imm_addr);
                                e.sub_r64_r64(RAX, RBP); // imm - b
                                e.sub_r64_imm8(R13, 8);
                                e.mov_r64_mem(RBP, R13, 0); // a
                                e.sub_r64_r64(RBP, RAX); // a - (imm - b)
                            }
                            st.known_depth -= 1;
                            cur_ip += 5;
                            continue;
                        }
                    }

                    // Pattern 2: `# <imm1> # <imm2> - m` (negative-offset inline mutate!)
                    if entry2 == PRIM_LIT8 {
                        let imm2_addr = cur_ip + 3;
                        let op3 = unsafe { *((cur_ip + 4) as *const u8) };
                        let op4 = unsafe { *((cur_ip + 5) as *const u8) };
                        if vm.ctx.ivt[op3 as usize] == PRIM_SUB
                            && vm.ctx.ivt[op4 as usize] == PRIM_MUTATE
                        {
                            self.mark_opcode_byte(cur_ip + 2);
                            self.mark_opcode_byte(cur_ip + 4);
                            self.mark_opcode_byte(cur_ip + 5);
                            let next_ip = cur_ip + 6;
                            self.ensure_depth(&mut e, &mut st, 1);
                            if st.tos_in_rbp {
                                e.mov_r64_r64(RCX, RBP);
                                st.tos_in_rbp = false;
                            } else {
                                e.mov_r64_mem(RCX, R13, 0);
                            }
                            e.sub_r64_imm8(R13, 8);
                            st.known_depth -= 1;
                            let live1 = self.is_live_operand(imm_addr);
                            let live2 = self.is_live_operand(imm2_addr);
                            if !live1 && !live2 {
                                let off = (unsafe { *(imm_addr as *const u8) } as i64)
                                    - (unsafe { *(imm2_addr as *const u8) } as i64);
                                let target_addr = (next_ip as i64 + off) as u64;
                                e.mov_r64_imm64(RDX, target_addr);
                                e.mov_mem8_r8(RDX, 0, RCX);
                                if !self.live_operands.contains(&target_addr) {
                                    self.emit_store_invalidation_check(
                                        &mut e,
                                        &mut st,
                                        RDX,
                                        1,
                                        next_ip,
                                    );
                                }
                            } else {
                                e.movzx_r64_mem8_abs(RAX, imm_addr);
                                e.movzx_r64_mem8_abs(RDX, imm2_addr);
                                e.sub_r64_r64(RAX, RDX);
                                self.emit_mutate_body(&mut e, &mut st, next_ip, false);
                            }
                            cur_ip = next_ip;
                            continue;
                        }
                    }

                    // Pattern 3: `# <imm> -`
                    if entry2 == PRIM_SUB {
                        self.mark_opcode_byte(cur_ip + 2);
                        self.ensure_depth(&mut e, &mut st, 1);
                        st.load_tos(&mut e);
                        if !self.is_live_operand(imm_addr) {
                            let v = unsafe { *(imm_addr as *const u8) };
                            e.sub_r64_imm32(RBP, v as i32);
                        } else {
                            e.movzx_r64_mem8_abs(RAX, imm_addr);
                            e.sub_r64_r64(RBP, RAX);
                        }
                        cur_ip += 3;
                        continue;
                    }

                    // Pattern 4: `# <imm> ^`
                    if entry2 == PRIM_XOR {
                        self.mark_opcode_byte(cur_ip + 2);
                        self.ensure_depth(&mut e, &mut st, 1);
                        st.load_tos(&mut e);
                        if !self.is_live_operand(imm_addr) {
                            let v = unsafe { *(imm_addr as *const u8) };
                            e.xor_r64_imm32(RBP, v as i32);
                        } else {
                            e.movzx_r64_mem8_abs(RAX, imm_addr);
                            e.xor_r64_r64(RBP, RAX);
                        }
                        cur_ip += 3;
                        continue;
                    }

                    // Pattern 5: `# <imm> &`
                    if entry2 == PRIM_AND {
                        self.mark_opcode_byte(cur_ip + 2);
                        self.ensure_depth(&mut e, &mut st, 1);
                        st.load_tos(&mut e);
                        if !self.is_live_operand(imm_addr) {
                            let v = unsafe { *(imm_addr as *const u8) };
                            e.and_r64_imm32(RBP, v as i32);
                        } else {
                            e.movzx_r64_mem8_abs(RAX, imm_addr);
                            e.and_r64_r64(RBP, RAX);
                        }
                        cur_ip += 3;
                        continue;
                    }

                    // Pattern 6: `# <imm> >` (1-cycle sar imm8 when constant!)
                    if entry2 == PRIM_SHIFT {
                        self.mark_opcode_byte(cur_ip + 2);
                        self.ensure_depth(&mut e, &mut st, 1);
                        st.load_tos(&mut e);
                        if !self.is_live_operand(imm_addr) {
                            let v = unsafe { *(imm_addr as *const u8) }.min(63);
                            e.sar_r64_imm8(RBP, v);
                        } else {
                            e.movzx_r64_mem8_abs(RCX, imm_addr);
                            e.cmp_r64_imm8(RCX, 63);
                            e.mov_r32_imm32(RAX, 63);
                            e.cmova_r64_r64(RCX, RAX);
                            e.sar_r64_cl(RBP);
                        }
                        cur_ip += 3;
                        continue;
                    }

                    // Pattern 7: `# <imm> m j <rel>` — FUSED self-modifying branch!
                    if entry2 == PRIM_MUTATE {
                        let op3 = unsafe { *((cur_ip + 3) as *const u8) };
                        if vm.ctx.ivt[op3 as usize] == PRIM_JUMP {
                            let j_ip = cur_ip + 3;
                            let j_rel_addr = j_ip + 1;
                            let fallthrough_ip = j_ip + 2;
                            let initial_off = unsafe { *(imm_addr as *const u8) };
                            let initial_rel = unsafe { *(j_rel_addr as *const i8) };
                            if initial_off == 1 && !self.is_live_operand(imm_addr) {
                                self.mark_opcode_byte(cur_ip + 2);
                                self.mark_opcode_byte(j_ip);
                                // Mark j_rel_addr as a live operand so mutating it never invalidates
                                self.operand_addrs.insert(j_rel_addr);
                                self.live_operands.insert(j_rel_addr);
                                self.ensure_depth(&mut e, &mut st, 1);
                                if st.tos_in_rbp {
                                    e.mov_r64_r64(RCX, RBP);
                                    st.tos_in_rbp = false;
                                } else {
                                    e.mov_r64_mem(RCX, R13, 0);
                                }
                                e.sub_r64_imm8(R13, 8);
                                st.known_depth -= 1;
                                // Write directly to j_rel_addr and sign-extend cl -> rax
                                e.mov_r64_imm64(RDX, j_rel_addr);
                                e.mov_mem8_r8(RDX, 0, RCX);
                                e.movsx_r64_r8(RAX, RCX);

                                let term = self.emit_jump_with_rel_in_rax(
                                    &mut e,
                                    &mut st,
                                    fallthrough_ip,
                                    initial_rel == 0,
                                );
                                st.known_depth = 0;
                                cur_ip = fallthrough_ip;
                                if term {
                                    break;
                                }
                                continue;
                            }
                        }

                        // Pattern 8: `# <imm> m` (general unsigned offset mutate)
                        self.mark_opcode_byte(cur_ip + 2);
                        let next_ip = cur_ip + 3;
                        self.ensure_depth(&mut e, &mut st, 1);
                        if st.tos_in_rbp {
                            e.mov_r64_r64(RCX, RBP);
                            st.tos_in_rbp = false;
                        } else {
                            e.mov_r64_mem(RCX, R13, 0);
                        }
                        e.sub_r64_imm8(R13, 8);
                        st.known_depth -= 1;
                        if !self.is_live_operand(imm_addr) {
                            let off = unsafe { *(imm_addr as *const u8) } as u64;
                            let target_addr = next_ip + off;
                            e.mov_r64_imm64(RDX, target_addr);
                            e.mov_mem8_r8(RDX, 0, RCX);
                            if !self.live_operands.contains(&target_addr) {
                                self.emit_store_invalidation_check(
                                    &mut e,
                                    &mut st,
                                    RDX,
                                    1,
                                    next_ip,
                                );
                            }
                        } else {
                            e.movzx_r64_mem8_abs(RAX, imm_addr);
                            self.emit_mutate_body(&mut e, &mut st, next_ip, false);
                        }
                        cur_ip = next_ip;
                        continue;
                    }
                }

                let term = self.emit_primitive(&mut e, &mut st, vm, entry, cur_ip);
                cur_ip += match entry {
                    PRIM_LIT8 | PRIM_JUMP | PRIM_REG_GET | PRIM_REG_PUT => 2,
                    _ => 1,
                };
                if term {
                    if st.fwd_patches.contains_key(&cur_ip) {
                        st.tos_in_rbp = false;
                        st.known_depth = 0;
                        continue;
                    }
                    break;
                }
            } else {
                // Hooked user opcode call (target = entry, or resolved `Z {{rel64}}` `\proc` target!)
                let mut entry = entry;
                let mut next_ip = cur_ip + 1;

                if let Some(add_target) = self.match_std_far_call_routine(vm, entry) {
                    let imm_start = cur_ip + 1;
                    if !(0..8u64).any(|off| self.live_operands.contains(&(imm_start + off))) {
                        self.mark_all_bytes(entry, 12);
                        self.operand_addrs.insert(entry + 5);
                        self.mark_all_bytes(add_target, 6);
                        self.mark_all_bytes(imm_start, 8);
                        for off in 0..8u64 {
                            self.operand_addrs.insert(imm_start + off);
                        }
                        let rel64 = unsafe { (imm_start as *const i64).read_unaligned() };
                        next_ip = cur_ip + 9;
                        entry = (next_ip as i64).wrapping_add(rel64) as u64;
                    }
                }

                // Fast specialization 1a: `G {{rel64}}` (`f d [ x # 8 + + t ;`) -> 1-insn static `jmp rel32`!
                if next_ip == cur_ip + 1 {
                    if let Some(add_target) = self.match_std_far_jmp_routine(vm, entry) {
                        let imm_start = cur_ip + 1;
                        if !(0..8u64).any(|off| self.live_operands.contains(&(imm_start + off))) {
                            self.mark_all_bytes(entry, 10);
                            self.operand_addrs.insert(entry + 5);
                            self.mark_all_bytes(add_target, 6);
                            self.mark_all_bytes(imm_start, 8);
                            for off in 0..8u64 {
                                self.operand_addrs.insert(imm_start + off);
                            }
                            let rel64 = unsafe { (imm_start as *const i64).read_unaligned() };
                            let after_g = cur_ip + 9;
                            let target_ip = (after_g as i64).wrapping_add(rel64) as u64;
                            let target_in_code = target_ip >= self.rt.code_arena_base
                                && target_ip < self.rt.code_arena_base + self.rt.code_arena_size as u64;
                            if target_in_code
                                && vm.ctx.ivt[unsafe { *(target_ip as *const u8) } as usize]
                                    == PRIM_RET
                            {
                                self.mark_opcode_byte(target_ip);
                                if st.fast_tos_in_rbp {
                                    st.load_tos(&mut e);
                                } else {
                                    st.flush_tos(&mut e);
                                }
                                st.known_depth = 0;
                                self.emit_ret_inline(&mut e, &mut st);
                            } else if rel64 > 0 && st.fwd_patches.contains_key(&after_g) {
                                st.flush_tos(&mut e);
                                st.known_depth = 0;
                                let j_end = e.jmp_rel32_placeholder();
                                st.fwd_patches.entry(target_ip).or_default().push(j_end);
                                cur_ip = after_g;
                                continue;
                            } else {
                                st.flush_tos(&mut e);
                                st.known_depth = 0;
                                self.emit_patchable_jmp(&mut e, &mut st, target_ip);
                            }
                            if st.fwd_patches.contains_key(&after_g) {
                                st.tos_in_rbp = false;
                                st.known_depth = 0;
                                cur_ip = after_g;
                                continue;
                            }
                            break;
                        }
                    }
                }

                // Fast specialization 1b: `L {{imm64}}` (`f d [ x # 8 + t ;`) -> 1-insn 64-bit imm load + store/reg fusions!
                if let Some(add_target) = self.match_std_lit64_routine(vm, entry) {
                    self.mark_all_bytes(entry, 9);
                    self.operand_addrs.insert(entry + 5);
                    self.mark_all_bytes(add_target, 6);
                    let imm_start = cur_ip + 1;
                    let any_live = (0..8u64).any(|off| self.live_operands.contains(&(imm_start + off)));
                    if !any_live {
                        let imm64 = unsafe { (imm_start as *const u64).read_unaligned() };
                        self.mark_all_bytes(imm_start, 8);
                        for off in 0..8u64 {
                            self.operand_addrs.insert(imm_start + off);
                        }
                        let after_l = cur_ip + 9;
                        let e_next = vm.ctx.ivt[unsafe { *(after_l as *const u8) } as usize];
                        // Fused `L {{imm64}} w i` -> direct reg load (zero r13 traffic!)
                        if e_next == PRIM_REG_PUT {
                            let r_idx =
                                unsafe { *((after_l + 1) as *const u8) } & REG_INDEX_MASK;
                            self.mark_all_bytes(after_l, 2);
                            if is_hw_pinned_reg(r_idx) {
                                e.mov_r64_imm64(HW_REGS[r_idx as usize], imm64);
                            } else {
                                e.mov_r64_imm64(RAX, imm64);
                                e.mov_mem_r64(R12, reg_ctx_offset(r_idx) as i32, RAX);
                            }
                            cur_ip = after_l + 2;
                            continue;
                        }
                        // Fused `L {{imm64}} r i ]` or `L {{imm64}} r i # <off> <add> ]` (direct 64-bit store, zero r13 traffic!)
                        if e_next == PRIM_REG_GET {
                            let r_idx =
                                unsafe { *((after_l + 1) as *const u8) } & REG_INDEX_MASK;
                            let e_a2 = vm.ctx.ivt[unsafe { *((after_l + 2) as *const u8) } as usize];
                            if e_a2 == PRIM_STORE64 {
                                self.mark_all_bytes(after_l, 3);
                                e.mov_r64_imm64(RAX, imm64);
                                if is_hw_pinned_reg(r_idx) {
                                    e.mov_mem_r64(HW_REGS[r_idx as usize], 0, RAX);
                                } else {
                                    e.mov_r64_mem(RDX, R12, reg_ctx_offset(r_idx) as i32);
                                    e.mov_mem_r64(RDX, 0, RAX);
                                }
                                cur_ip = after_l + 3;
                                continue;
                            }
                            if e_a2 == PRIM_LIT8 && !self.live_operands.contains(&(after_l + 3)) {
                                let off8 = unsafe { *((after_l + 3) as *const u8) } as i32;
                                let e_a4 =
                                    vm.ctx.ivt[unsafe { *((after_l + 4) as *const u8) } as usize];
                                let e_a5 =
                                    vm.ctx.ivt[unsafe { *((after_l + 5) as *const u8) } as usize];
                                if e_a4 >= PRIM_LIMIT
                                    && self.is_std_add_routine(vm, e_a4)
                                    && e_a5 == PRIM_STORE64
                                {
                                    self.mark_all_bytes(after_l, 6);
                                    self.operand_addrs.insert(after_l + 3);
                                    self.mark_all_bytes(e_a4, 6);
                                    e.mov_r64_imm64(RAX, imm64);
                                    if is_hw_pinned_reg(r_idx) {
                                        e.mov_mem_r64(HW_REGS[r_idx as usize], off8, RAX);
                                    } else {
                                        e.mov_r64_mem(RDX, R12, reg_ctx_offset(r_idx) as i32);
                                        e.mov_mem_r64(RDX, off8, RAX);
                                    }
                                    cur_ip = after_l + 6;
                                    continue;
                                }
                            }
                        }
                        st.flush_tos(&mut e);
                        e.mov_r64_imm64(RBP, imm64);
                        e.add_r64_imm8(R13, 8);
                        st.tos_in_rbp = true;
                        st.known_depth += 1;
                        cur_ip = after_l;
                        continue;
                    } else {
                        st.flush_tos(&mut e);
                        e.mov_r64_imm64(RAX, imm_start);
                        e.mov_r64_mem(RBP, RAX, 0);
                        e.add_r64_imm8(R13, 8);
                        st.tos_in_rbp = true;
                        st.known_depth += 1;
                        cur_ip += 9;
                        continue;
                    }
                }

                // Fast specialization 1c: `S <len> "..."` (`f d # 1 + x @ o o + t ;`) -> direct push `(cur_ip + 2, len)` and skip `1 + len` inline bytes!
                if next_ip == cur_ip + 1 {
                    if let Some(add_target) = self.match_std_str_routine(vm, entry) {
                        let len_addr = cur_ip + 1;
                        if !self.live_operands.contains(&len_addr) {
                            let len = unsafe { *(len_addr as *const u8) } as u64;
                            self.mark_all_bytes(entry, 12);
                            self.operand_addrs.insert(entry + 3);
                            self.mark_all_bytes(add_target, 6);
                            self.mark_all_bytes(len_addr, 1);
                            self.operand_addrs.insert(len_addr);
                            st.flush_tos(&mut e);
                            e.mov_r64_imm64(RAX, cur_ip + 2);
                            e.mov_mem_r64(R13, 8, RAX);
                            e.mov_r64_imm64(RBP, len);
                            e.add_r64_imm8(R13, 16);
                            st.tos_in_rbp = true;
                            st.known_depth += 2;
                            cur_ip = cur_ip + 2 + len;
                            continue;
                        }
                    }
                }

                // Fast specialization 1: `+` (`# 0 x - - ;`) -> 3-insn register add!
                if self.is_std_add_routine(vm, entry) {
                    self.mark_all_bytes(entry, 6);
                    self.ensure_depth(&mut e, &mut st, 2);
                    st.load_tos(&mut e); // rbp = b
                    e.sub_r64_imm8(R13, 8);
                    e.add_r64_mem(RBP, R13, 0); // rbp = a + b
                    st.known_depth -= 1;
                    cur_ip = next_ip;
                    continue;
                }

                // Fast specialization 2: `O` (`% # 8 + [ # 8 - [ ;`) + fused `over ]` / `over # <imm> + ]`!
                if let Some(add_target) = self.match_std_over_routine(vm, entry) {
                    self.mark_all_bytes(entry, 10);
                    self.mark_all_bytes(add_target, 6);
                    let b1 = unsafe { *((cur_ip + 1) as *const u8) };
                    let e1 = vm.ctx.ivt[b1 as usize];
                    // `over ]` (`over st64`): stores TOS into *NOS, pops TOS, leaves NOS!
                    if e1 == PRIM_STORE64 {
                        self.mark_opcode_byte(cur_ip + 1);
                        self.ensure_depth(&mut e, &mut st, 2);
                        if st.tos_in_rbp {
                            e.mov_r64_r64(RCX, RBP);
                            st.tos_in_rbp = false;
                        } else {
                            e.mov_r64_mem(RCX, R13, 0);
                        }
                        e.mov_r64_mem(RDX, R13, -8);
                        e.sub_r64_imm8(R13, 8);
                        st.known_depth -= 1;
                        self.emit_unified_store(&mut e, &mut st, RDX, 8, None, cur_ip + 2, false);
                        cur_ip += 2;
                        continue;
                    }
                    // `over # <imm> <add> ]` (`over # 8 add st64` in make_tree!)
                    if e1 == PRIM_LIT8 && !self.live_operands.contains(&(cur_ip + 2)) {
                        let b3 = unsafe { *((cur_ip + 3) as *const u8) };
                        let b4 = unsafe { *((cur_ip + 4) as *const u8) };
                        let e3 = vm.ctx.ivt[b3 as usize];
                        if e3 >= PRIM_LIMIT
                            && self.is_std_add_routine(vm, e3)
                            && vm.ctx.ivt[b4 as usize] == PRIM_STORE64
                        {
                            let imm = unsafe { *((cur_ip + 2) as *const u8) } as i32;
                            self.mark_all_bytes(cur_ip, 5);
                            self.operand_addrs.insert(cur_ip + 2);
                            self.mark_all_bytes(e3, 6);
                            self.ensure_depth(&mut e, &mut st, 2);
                            if st.tos_in_rbp {
                                e.mov_r64_r64(RCX, RBP);
                                st.tos_in_rbp = false;
                            } else {
                                e.mov_r64_mem(RCX, R13, 0);
                            }
                            e.mov_r64_mem(RDX, R13, -8);
                            if imm != 0 {
                                e.lea_r64_mem(RDX, RDX, imm);
                            }
                            e.sub_r64_imm8(R13, 8);
                            st.known_depth -= 1;
                            self.emit_unified_store(
                                &mut e,
                                &mut st,
                                RDX,
                                8,
                                None,
                                cur_ip + 5,
                                false,
                            );
                            cur_ip += 5;
                            continue;
                        }
                    }
                    self.ensure_depth(&mut e, &mut st, 2);
                    st.flush_tos(&mut e);
                    e.mov_r64_mem(RBP, R13, -8);
                    e.add_r64_imm8(R13, 8);
                    st.tos_in_rbp = true;
                    st.known_depth += 1;
                    cur_ip = next_ip;
                    continue;
                }

                // Fast specialization 2b: bump-allocator leaf (`hp [ d # <imm> + hp ] ;`, e.g. `alloc_node`)!
                if let Some((step, hp_t, hp_add, add_t)) = self.match_bump_alloc_routine(vm, entry)
                {
                    if is_guard_free_heap_store(
                        0,
                        8,
                        self.rt.heap_size,
                        self.rt.heap_has_code != 0,
                    ) {
                        self.mark_all_bytes(entry, 9);
                        self.mark_all_bytes(hp_t, 6);
                        self.mark_all_bytes(hp_add, 6);
                        self.mark_all_bytes(add_t, 6);
                        st.flush_tos(&mut e);
                        e.mov_r64_mem(RBP, R15, 0);
                        e.lea_r64_mem(RAX, RBP, step as i32);
                        e.mov_mem_r64(R15, 0, RAX);
                        e.add_r64_imm8(R13, 8);
                        st.tos_in_rbp = true;
                        st.known_depth += 1;
                        cur_ip = next_ip;
                        continue;
                    }
                }

                // Fast specialization 3: `?` -> inline branch (including 64-bit `? 9 G {{rel64}}` long branch)!
                if next_ip == cur_ip + 1 {
                if let Some((add_target, if_len)) = self.match_std_if_routine(vm, entry) {
                    self.mark_all_bytes(entry, if_len);
                    self.mark_all_bytes(add_target, 6);
                    let len_addr = cur_ip + 1;
                    let fallthrough_ip = cur_ip + 2;
                    if !self.is_live_operand(len_addr)
                        && unsafe { *(len_addr as *const u8) } == 9
                    {
                        let g_op = unsafe { *(fallthrough_ip as *const u8) };
                        let g_entry = vm.ctx.ivt[g_op as usize];
                        if g_entry >= PRIM_LIMIT
                            && !(3..11u64).any(|off| self.live_operands.contains(&(cur_ip + off)))
                        {
                            if let Some(g_add) = self.match_std_far_jmp_routine(vm, g_entry) {
                                self.mark_all_bytes(cur_ip + 2, 9);
                                self.operand_addrs.insert(len_addr);
                                for off in 3..11u64 {
                                    self.operand_addrs.insert(cur_ip + off);
                                }
                                self.mark_all_bytes(g_entry, 10);
                                self.operand_addrs.insert(g_entry + 5);
                                self.mark_all_bytes(g_add, 6);

                                self.ensure_depth(&mut e, &mut st, 1);
                                if st.tos_in_rbp {
                                    e.mov_r64_r64(RAX, RBP);
                                    st.tos_in_rbp = false;
                                } else {
                                    e.mov_r64_mem(RAX, R13, 0);
                                }
                                e.sub_r64_imm8(R13, 8);
                                st.known_depth = 0;

                                let rel64 =
                                    unsafe { ((cur_ip + 3) as *const i64).read_unaligned() };
                                let after_g = cur_ip + 11;
                                let target_ip = (after_g as i64).wrapping_add(rel64) as u64;
                                e.and_r32_imm32(RAX, 9);
                                if rel64 >= 0 {
                                    let j_skip = e.jz_rel32_placeholder();
                                    st.fwd_patches.entry(target_ip).or_default().push(j_skip);
                                } else if let Some(&hdr_pos) = st.clean_entries.get(&target_ip) {
                                    e.je_rel32_to(hdr_pos);
                                } else if let Some(&target_native) =
                                    (!st.fast_ret).then(|| self.blocks.get(&target_ip)).flatten()
                                {
                                    e.je_abs_rel32(target_native);
                                } else {
                                    let j_exit = e.jne_rel32_placeholder();
                                    self.emit_patchable_jmp(&mut e, &mut st, target_ip);
                                    let exit_pos = e.pos;
                                    e.patch_rel32(j_exit, exit_pos);
                                }
                                cur_ip = after_g;
                                continue;
                            }
                        }
                    }
                    self.ensure_depth(&mut e, &mut st, 1);
                    if st.tos_in_rbp {
                        e.mov_r64_r64(RAX, RBP);
                        st.tos_in_rbp = false;
                    } else {
                        e.mov_r64_mem(RAX, R13, 0);
                    }
                    e.sub_r64_imm8(R13, 8);
                    st.known_depth -= 1;
                    if !self.is_live_operand(len_addr) {
                        let len = unsafe { *(len_addr as *const u8) } as i32;
                        e.and_r64_imm32(RAX, len); // skip = mask & len
                    } else {
                        e.movzx_r64_mem8_abs(RCX, len_addr);
                        e.and_r64_r64(RAX, RCX);
                    }
                    let term =
                        self.emit_jump_with_rel_in_rax(&mut e, &mut st, fallthrough_ip, true);
                    st.known_depth = 0;
                    cur_ip = fallthrough_ip;
                    if term {
                        break;
                    }
                    continue;
                }
                }

                // Fast specialization 4: ctx-header field hook (`hp` = `% # 40 + [ ;`) + fused global ops!
                if let Some((field_off, add_target)) = self.match_std_ctx_field_routine(vm, entry) {
                    self.mark_all_bytes(entry, 6);
                    self.mark_all_bytes(add_target, 6);
                    if field_off == 40 {
                        // First check multi-op heap-global patterns starting with `hp [# off +] [`!
                        if let Some((off1, len1, hp1, hp1_add, opt_add1)) =
                            self.match_hp_global_at(vm, cur_ip)
                        {
                            let after_g1 = cur_ip + len1;
                            if vm.ctx.ivt[unsafe { *(after_g1 as *const u8) } as usize]
                                == PRIM_LOAD64
                            {
                                let p_after_ld = after_g1 + 1;
                                // A. In-place `G ld64 # <imm> (+|-) [dup] G st64` (same off, guard-free!)
                                if is_guard_free_heap_store(
                                    off1 as u64,
                                    8,
                                    self.rt.heap_size,
                                    self.rt.heap_has_code != 0,
                                ) {
                                    let op_lit = unsafe { *(p_after_ld as *const u8) };
                                    if vm.ctx.ivt[op_lit as usize] == PRIM_LIT8
                                        && !self.live_operands.contains(&(p_after_ld + 1))
                                    {
                                        let imm_u8 = unsafe { *((p_after_ld + 1) as *const u8) };
                                        let op_arith =
                                            unsafe { *((p_after_ld + 2) as *const u8) };
                                        let e_arith = vm.ctx.ivt[op_arith as usize];
                                        let is_add = e_arith >= PRIM_LIMIT
                                            && self.is_std_add_routine(vm, e_arith);
                                        let is_sub = e_arith == PRIM_SUB;
                                        if (is_add || is_sub) && imm_u8 <= 127 {
                                            let p_after_arith = p_after_ld + 3;
                                            let has_dup = vm.ctx.ivt
                                                [unsafe { *(p_after_arith as *const u8) } as usize]
                                                == PRIM_DUP;
                                            let p_g2 = if has_dup {
                                                p_after_arith + 1
                                            } else {
                                                p_after_arith
                                            };
                                            if let Some((off2, len2, hp2, hp2_add, opt_add2)) =
                                                self.match_hp_global_at(vm, p_g2)
                                            {
                                                let p_st = p_g2 + len2;
                                                if off2 == off1
                                                    && vm.ctx.ivt[unsafe { *(p_st as *const u8) }
                                                        as usize]
                                                        == PRIM_STORE64
                                                {
                                                    let total_len = (p_st + 1) - cur_ip;
                                                    self.mark_all_bytes(cur_ip, total_len);
                                                    self.operand_addrs.insert(p_after_ld + 1);
                                                    if len1 == 4 {
                                                        self.operand_addrs.insert(cur_ip + 2);
                                                    }
                                                    if len2 == 4 {
                                                        self.operand_addrs.insert(p_g2 + 2);
                                                    }
                                                    self.mark_all_bytes(hp1, 6);
                                                    self.mark_all_bytes(hp1_add, 6);
                                                    if let Some(a) = opt_add1 {
                                                        self.mark_all_bytes(a, 6);
                                                    }
                                                    self.mark_all_bytes(hp2, 6);
                                                    self.mark_all_bytes(hp2_add, 6);
                                                    if let Some(a) = opt_add2 {
                                                        self.mark_all_bytes(a, 6);
                                                    }
                                                    if is_add {
                                                        self.mark_all_bytes(e_arith, 6);
                                                    }
                                                    if has_dup {
                                                        st.flush_tos(&mut e);
                                                        e.mov_r64_mem(RBP, R15, off1);
                                                        if is_add {
                                                            e.add_r64_imm8(RBP, imm_u8 as i8);
                                                        } else {
                                                            e.sub_r64_imm8(RBP, imm_u8 as i8);
                                                        }
                                                        e.mov_mem_r64(R15, off1, RBP);
                                                        e.add_r64_imm8(R13, 8);
                                                        st.tos_in_rbp = true;
                                                        st.known_depth += 1;
                                                    } else if is_add {
                                                        e.add_mem_imm8(R15, off1, imm_u8 as i8);
                                                    } else {
                                                        e.sub_mem_imm8(R15, off1, imm_u8 as i8);
                                                    }
                                                    cur_ip = p_st + 1;
                                                    continue;
                                                }
                                            }
                                        }
                                    }
                                }

                                // B. Two-global compare + branch: `G1 ld64 G2 ld64 (lt|gt) if`
                                // Also checks Pillar 2: hoisted register-promoted two-pointer byte-swap loop (`rev_prefix`)!
                                if let Some((off2, len2, hp2, hp2_add, opt_add2)) =
                                    self.match_hp_global_at(vm, p_after_ld)
                                {
                                    let p_ld2 = p_after_ld + len2;
                                    if vm.ctx.ivt[unsafe { *(p_ld2 as *const u8) } as usize]
                                        == PRIM_LOAD64
                                    {
                                        let p_cmp = p_ld2 + 1;
                                        let cmp_is_lt = self.match_lt_at(vm, p_cmp);
                                        let cmp_is_gt = !cmp_is_lt && self.match_gt_at(vm, p_cmp);
                                        if cmp_is_lt || cmp_is_gt {
                                            let p_if = p_cmp + if cmp_is_lt { 4 } else { 5 };
                                            if let Some((len, rel_addr, fallthrough_ip)) =
                                                self.match_forth_if_at(vm, p_if)
                                            {
                                                let skip_ip = fallthrough_ip + len as u64;
                                                // Pillar 2: Check for `rev_prefix`-style two-pointer byte-swap `while ... repeat`!
                                                // Formally verified by `two_ptr_swap_guard_sound` in Lean 4!
                                                if cmp_is_lt
                                                    && off1 != off2
                                                    && self.rt.heap_has_code == 0
                                                    && self.match_two_ptr_swap_body(
                                                        vm,
                                                        fallthrough_ip,
                                                        cur_ip,
                                                        skip_ip,
                                                        off1,
                                                        off2,
                                                    )
                                                {
                                                    // Mark all loop bytes except `rel_addr` (operand-live)
                                                    self.mark_all_bytes(
                                                        cur_ip,
                                                        (fallthrough_ip - 1) - cur_ip,
                                                    );
                                                    self.mark_all_bytes(
                                                        fallthrough_ip,
                                                        skip_ip - fallthrough_ip,
                                                    );
                                                    self.operand_addrs.insert(rel_addr);
                                                    self.live_operands.insert(rel_addr);
                                                    self.mark_all_bytes(hp1, 6);
                                                    self.mark_all_bytes(hp1_add, 6);
                                                    if let Some(a) = opt_add1 {
                                                        self.mark_all_bytes(a, 6);
                                                    }
                                                    self.mark_all_bytes(hp2, 6);
                                                    self.mark_all_bytes(hp2_add, 6);
                                                    if let Some(a) = opt_add2 {
                                                        self.mark_all_bytes(a, 6);
                                                    }
                                                    st.flush_tos(&mut e);
                                                    st.known_depth = 0;

                                                    e.mov_r64_mem(RSI, R15, off1); // lo
                                                    e.mov_r64_mem(RDI, R15, off2); // hi
                                                    // Empty check: if (lo - hi) >= 0 signed, 0 iterations!
                                                    e.mov_r64_r64(RAX, RSI);
                                                    e.sub_r64_r64(RAX, RDI);
                                                    let j_empty = e.jns_rel32_placeholder();

                                                    // Pre-header check matching `two_ptr_swap_guard` 1-to-1!
                                                    e.cmp_r64_r64(RSI, RDI);
                                                    let j_fb1 = e.jae_rel32_placeholder();
                                                    e.mov_r64_r64(RAX, RDI);
                                                    e.sub_r64_r64(RAX, RSI);
                                                    e.cmp_r64_imm32(RAX, MAX_HOIST_SPAN as i32);
                                                    let j_fb2 = e.ja_rel32_placeholder();
                                                    e.lea_r64_mem(RDX, RDI, 1); // hi + 1
                                                    e.test_r64_r64(RDX, RDX);
                                                    let j_fb3 = e.jz_rel32_placeholder(); // hi == u64::MAX
                                                    let j_fb4 = self.emit_interval_disjoint_vmctx(
                                                        &mut e, RSI, RDX,
                                                    );
                                                    let j_fb5 = self.emit_interval_disjoint_code(
                                                        &mut e, RSI, RDX,
                                                    );

                                                    // FAST REGISTER-PROMOTED BYTE-SWAP LOOP (8 insns, 0 guards, 0 stack ops!)
                                                    let rev_loop = e.pos;
                                                    e.movzx_r64_mem8(RAX, RSI, 0);
                                                    e.movzx_r64_mem8(RCX, RDI, 0);
                                                    e.mov_mem8_r8(RSI, 0, RCX);
                                                    e.mov_mem8_r8(RDI, 0, RAX);
                                                    e.inc_r64(RSI);
                                                    e.dec_r64(RDI);
                                                    e.cmp_r64_r64(RSI, RDI);
                                                    e.jb_rel32_to(rev_loop);
                                                    e.mov_mem_r64(R15, off1, RSI);
                                                    e.mov_mem_r64(R15, off2, RDI);
                                                    let j_fast_done = e.jmp_rel32_placeholder();

                                                    // FALLBACK: guarded per-iteration byte-swap loop (100% sound!)
                                                    let fb_pos = e.pos;
                                                    e.patch_rel32(j_fb1, fb_pos);
                                                    e.patch_rel32(j_fb2, fb_pos);
                                                    e.patch_rel32(j_fb3, fb_pos);
                                                    e.patch_rel32(j_fb4, fb_pos);
                                                    e.patch_rel32(j_fb5, fb_pos);
                                                    let fb_loop = e.pos;
                                                    e.mov_r64_mem(RSI, R15, off1);
                                                    e.mov_r64_mem(RDI, R15, off2);
                                                    e.mov_r64_r64(RAX, RSI);
                                                    e.sub_r64_r64(RAX, RDI);
                                                    let j_fb_done = e.jns_rel32_placeholder();
                                                    self.emit_ctx_load_sync(&mut e, &mut st, RSI);
                                                    e.movzx_r64_mem8(RAX, RSI, 0); // *lo
                                                    self.emit_ctx_load_sync(&mut e, &mut st, RDI);
                                                    e.movzx_r64_mem8(RCX, RDI, 0); // *hi
                                                    self.emit_unified_store(
                                                        &mut e,
                                                        &mut st,
                                                        RSI,
                                                        1,
                                                        None,
                                                        fallthrough_ip,
                                                        false,
                                                    );
                                                    e.mov_r64_r64(RCX, RAX);
                                                    self.emit_unified_store(
                                                        &mut e,
                                                        &mut st,
                                                        RDI,
                                                        1,
                                                        None,
                                                        fallthrough_ip,
                                                        false,
                                                    );
                                                    e.add_mem_imm8(R15, off1, 1);
                                                    e.sub_mem_imm8(R15, off2, 1);
                                                    e.jmp_rel32_to(fb_loop);

                                                    let done_pos = e.pos;
                                                    e.patch_rel32(j_empty, done_pos);
                                                    e.patch_rel32(j_fast_done, done_pos);
                                                    e.patch_rel32(j_fb_done, done_pos);
                                                    e.mov_r64_imm64(RDX, rel_addr);
                                                    e.mov_mem8_imm8(RDX, 0, len);
                                                    // Continue directly at `skip_ip` (e.g. `;` in rev_prefix -> ZERO jump!)
                                                    cur_ip = skip_ip;
                                                    continue;
                                                }

                                                self.mark_all_bytes(
                                                    cur_ip,
                                                    (fallthrough_ip - 1) - cur_ip,
                                                );
                                                if len1 == 4 {
                                                    self.operand_addrs.insert(cur_ip + 2);
                                                }
                                                if len2 == 4 {
                                                    self.operand_addrs.insert(p_after_ld + 2);
                                                }
                                                self.operand_addrs.insert(rel_addr);
                                                self.live_operands.insert(rel_addr);
                                                self.mark_all_bytes(hp1, 6);
                                                self.mark_all_bytes(hp1_add, 6);
                                                if let Some(a) = opt_add1 {
                                                    self.mark_all_bytes(a, 6);
                                                }
                                                self.mark_all_bytes(hp2, 6);
                                                self.mark_all_bytes(hp2_add, 6);
                                                if let Some(a) = opt_add2 {
                                                    self.mark_all_bytes(a, 6);
                                                }
                                                st.flush_tos(&mut e);
                                                st.known_depth = 0;
                                                if cmp_is_lt {
                                                    e.mov_r64_mem(RAX, R15, off1);
                                                    e.sub_r64_mem(RAX, R15, off2); // G1 - G2: SF=1 iff G1 < G2
                                                } else {
                                                    e.mov_r64_mem(RAX, R15, off2);
                                                    e.sub_r64_mem(RAX, R15, off1); // G2 - G1: SF=1 iff G1 > G2
                                                }
                                                let j_enter = e.js_rel32_placeholder();
                                                e.mov_r64_imm64(RDX, rel_addr);
                                                e.mov_mem8_imm8(RDX, 0, len);
                                                if vm.ctx.ivt[unsafe { *(skip_ip as *const u8) }
                                                    as usize]
                                                    == PRIM_RET
                                                {
                                                    self.mark_opcode_byte(skip_ip);
                                                    self.emit_ret_inline(&mut e, &mut st);
                                                } else {
                                                    self.emit_patchable_jmp(&mut e, &mut st, skip_ip);
                                                }
                                                let enter_pos = e.pos;
                                                e.patch_rel32(j_enter, enter_pos);
                                                e.mov_r64_imm64(RDX, rel_addr);
                                                e.mov_mem8_imm8(RDX, 0, 0);
                                                cur_ip = fallthrough_ip;
                                                continue;
                                            }
                                        }
                                    }
                                }

                                // C. `G ld64 lt not until` (pops TOS `a`, loops while `a < G`, e.g. sieve_loop!)
                                if self.match_lt_at(vm, p_after_ld)
                                    && self.match_not_at(vm, p_after_ld + 4)
                                {
                                    if let Some((rel, rel_addr, fallthrough_ip)) =
                                        self.match_forth_until_at(vm, p_after_ld + 10)
                                    {
                                        self.mark_all_bytes(
                                            cur_ip,
                                            (fallthrough_ip - 1) - cur_ip,
                                        );
                                        if len1 == 4 {
                                            self.operand_addrs.insert(cur_ip + 2);
                                        }
                                        self.operand_addrs.insert(rel_addr);
                                        self.live_operands.insert(rel_addr);
                                        self.mark_all_bytes(hp1, 6);
                                        self.mark_all_bytes(hp1_add, 6);
                                        if let Some(a) = opt_add1 {
                                            self.mark_all_bytes(a, 6);
                                        }
                                        self.ensure_depth(&mut e, &mut st, 1);
                                        if st.tos_in_rbp {
                                            e.mov_r64_r64(RAX, RBP);
                                            st.tos_in_rbp = false;
                                        } else {
                                            e.mov_r64_mem(RAX, R13, 0);
                                        }
                                        e.sub_r64_imm8(R13, 8);
                                        st.known_depth = 0;
                                        let loop_ip =
                                            (fallthrough_ip as i64 + rel as i64) as u64;
                                        e.sub_r64_mem(RAX, R15, off1); // SF=1 iff a < heap[off1] -> LOOP!
                                        if let Some(&hdr_pos) = st.clean_entries.get(&loop_ip) {
                                            e.js_rel32_to(hdr_pos);
                                        } else if let Some(&target_native) =
                                            self.blocks.get(&loop_ip)
                                        {
                                            e.js_abs_rel32(target_native);
                                        } else {
                                            let j_exit = e.jns_rel32_placeholder();
                                            self.emit_patchable_jmp(&mut e, &mut st, loop_ip);
                                            let exit_pos = e.pos;
                                            e.patch_rel32(j_exit, exit_pos);
                                        }
                                        e.mov_r64_imm64(RDX, rel_addr);
                                        e.mov_mem8_imm8(RDX, 0, 0);
                                        cur_ip = fallthrough_ip;
                                        continue;
                                    }
                                }
                            }
                        }

                        // Peek ahead for `hp [`, `hp ]`, `hp # <off> + [`, `hp # <off> + ]`, `hp # <off> + @`, `hp # <off> + !`, `hp # <off> +`
                        let b1 = unsafe { *((cur_ip + 1) as *const u8) };
                        let e1 = vm.ctx.ivt[b1 as usize];
                        if e1 == PRIM_LOAD32 {
                            self.mark_opcode_byte(cur_ip + 1);
                            st.flush_tos(&mut e);
                            e.mov_r32_mem(RBP, R15, 0);
                            e.add_r64_imm8(R13, 8);
                            st.tos_in_rbp = true;
                            st.known_depth += 1;
                            cur_ip += 2;
                            continue;
                        }
                        if e1 == PRIM_STORE32 {
                            self.mark_opcode_byte(cur_ip + 1);
                            self.ensure_depth(&mut e, &mut st, 1);
                            if st.tos_in_rbp {
                                e.mov_r64_r64(RCX, RBP);
                                st.tos_in_rbp = false;
                            } else {
                                e.mov_r64_mem(RCX, R13, 0);
                            }
                            e.sub_r64_imm8(R13, 8);
                            st.known_depth -= 1;
                            e.mov_mem32_r32(R15, 0, RCX);
                            cur_ip += 2;
                            continue;
                        }
                        if e1 == PRIM_LOAD64 {
                            self.mark_opcode_byte(cur_ip + 1);
                            st.flush_tos(&mut e);
                            e.mov_r64_mem(RBP, R15, 0);
                            e.add_r64_imm8(R13, 8);
                            st.tos_in_rbp = true;
                            st.known_depth += 1;
                            cur_ip += 2;
                            continue;
                        }
                        if e1 == PRIM_STORE64 {
                            self.mark_opcode_byte(cur_ip + 1);
                            self.ensure_depth(&mut e, &mut st, 1);
                            if st.tos_in_rbp {
                                e.mov_r64_r64(RCX, RBP);
                                st.tos_in_rbp = false;
                            } else {
                                e.mov_r64_mem(RCX, R13, 0);
                            }
                            e.sub_r64_imm8(R13, 8);
                            st.known_depth -= 1;
                            self.emit_heap_store64_fast(&mut e, &mut st, 0, cur_ip + 2);
                            cur_ip += 2;
                            continue;
                        }
                        if e1 == PRIM_LIT8 && !self.live_operands.contains(&(cur_ip + 2)) {
                            let off_addr = cur_ip + 2;
                            let off_val = unsafe { *(off_addr as *const u8) } as i32;
                            let b3 = unsafe { *((cur_ip + 3) as *const u8) };
                            let e3 = vm.ctx.ivt[b3 as usize];
                            if e3 >= PRIM_LIMIT && self.is_std_add_routine(vm, e3) {
                                let b4 = unsafe { *((cur_ip + 4) as *const u8) };
                                let e4 = vm.ctx.ivt[b4 as usize];
                                if e4 == PRIM_LOAD64 {
                                    self.mark_opcode_byte(cur_ip + 1);
                                    self.is_live_operand(off_addr);
                                    self.mark_opcode_byte(cur_ip + 3);
                                    self.mark_all_bytes(e3, 6);
                                    self.mark_opcode_byte(cur_ip + 4);
                                    // Peek ahead for `hp # <off> + [ +` (e.g. `G_I ld64 add` -> 1 insn, zero r13 touch!)
                                    let b5 = unsafe { *((cur_ip + 5) as *const u8) };
                                    let e5 = vm.ctx.ivt[b5 as usize];
                                    if e5 >= PRIM_LIMIT && self.is_std_add_routine(vm, e5) {
                                        self.mark_opcode_byte(cur_ip + 5);
                                        self.mark_all_bytes(e5, 6);
                                        self.ensure_depth(&mut e, &mut st, 1);
                                        st.load_tos(&mut e);
                                        e.add_r64_mem(RBP, R15, off_val);
                                        cur_ip += 6;
                                        continue;
                                    }
                                    if e5 == PRIM_SUB {
                                        self.mark_opcode_byte(cur_ip + 5);
                                        self.ensure_depth(&mut e, &mut st, 1);
                                        st.load_tos(&mut e);
                                        e.sub_r64_mem(RBP, R15, off_val);
                                        cur_ip += 6;
                                        continue;
                                    }
                                    if e5 == PRIM_LOAD8 {
                                        // `G_LO ld64 ld8` -> load ptr from [r15+off], indirect byte load!
                                        self.mark_opcode_byte(cur_ip + 5);
                                        st.flush_tos(&mut e);
                                        e.mov_r64_mem(RAX, R15, off_val);
                                        self.emit_ctx_load_sync(&mut e, &mut st, RAX);
                                        e.movzx_r64_mem8(RBP, RAX, 0);
                                        e.add_r64_imm8(R13, 8);
                                        st.tos_in_rbp = true;
                                        st.known_depth += 1;
                                        cur_ip += 6;
                                        continue;
                                    }
                                    if e5 == PRIM_STORE8 {
                                        // `G_LO ld64 st8` -> pop val into RCX, load ptr from [r15+off], unified store8!
                                        self.mark_opcode_byte(cur_ip + 5);
                                        self.ensure_depth(&mut e, &mut st, 1);
                                        if st.tos_in_rbp {
                                            e.mov_r64_r64(RCX, RBP);
                                            st.tos_in_rbp = false;
                                        } else {
                                            e.mov_r64_mem(RCX, R13, 0);
                                        }
                                        e.sub_r64_imm8(R13, 8);
                                        st.known_depth -= 1;
                                        e.mov_r64_mem(RDX, R15, off_val);
                                        self.emit_unified_store(
                                            &mut e,
                                            &mut st,
                                            RDX,
                                            1,
                                            None,
                                            cur_ip + 6,
                                            false,
                                        );
                                        cur_ip += 6;
                                        continue;
                                    }
                                    st.flush_tos(&mut e);
                                    e.mov_r64_mem(RBP, R15, off_val);
                                    e.add_r64_imm8(R13, 8);
                                    st.tos_in_rbp = true;
                                    st.known_depth += 1;
                                    cur_ip += 5;
                                    continue;
                                }
                                if e4 == PRIM_STORE64 {
                                    self.mark_opcode_byte(cur_ip + 1);
                                    self.is_live_operand(off_addr);
                                    self.mark_opcode_byte(cur_ip + 3);
                                    self.mark_all_bytes(e3, 6);
                                    self.mark_opcode_byte(cur_ip + 4);
                                    self.ensure_depth(&mut e, &mut st, 1);
                                    if st.tos_in_rbp {
                                        e.mov_r64_r64(RCX, RBP);
                                        st.tos_in_rbp = false;
                                    } else {
                                        e.mov_r64_mem(RCX, R13, 0);
                                    }
                                    e.sub_r64_imm8(R13, 8);
                                    st.known_depth -= 1;
                                    self.emit_heap_store64_fast(&mut e, &mut st, off_val, cur_ip + 5);
                                    cur_ip += 5;
                                    continue;
                                }
                                if e4 == PRIM_LOAD32 {
                                    self.mark_opcode_byte(cur_ip + 1);
                                    self.is_live_operand(off_addr);
                                    self.mark_opcode_byte(cur_ip + 3);
                                    self.mark_all_bytes(e3, 6);
                                    self.mark_opcode_byte(cur_ip + 4);
                                    st.flush_tos(&mut e);
                                    e.mov_r32_mem(RBP, R15, off_val);
                                    e.add_r64_imm8(R13, 8);
                                    st.tos_in_rbp = true;
                                    st.known_depth += 1;
                                    cur_ip += 5;
                                    continue;
                                }
                                if e4 == PRIM_STORE32 {
                                    self.mark_opcode_byte(cur_ip + 1);
                                    self.is_live_operand(off_addr);
                                    self.mark_opcode_byte(cur_ip + 3);
                                    self.mark_all_bytes(e3, 6);
                                    self.mark_opcode_byte(cur_ip + 4);
                                    self.ensure_depth(&mut e, &mut st, 1);
                                    if st.tos_in_rbp {
                                        e.mov_r64_r64(RCX, RBP);
                                        st.tos_in_rbp = false;
                                    } else {
                                        e.mov_r64_mem(RCX, R13, 0);
                                    }
                                    e.sub_r64_imm8(R13, 8);
                                    st.known_depth -= 1;
                                    e.mov_mem32_r32(R15, off_val, RCX);
                                    cur_ip += 5;
                                    continue;
                                }
                                if e4 == PRIM_LOAD8 {
                                    // `A_PERM ld8` (`hp # off + @`) -> 1-insn direct heap byte load!
                                    self.mark_opcode_byte(cur_ip + 1);
                                    self.is_live_operand(off_addr);
                                    self.mark_opcode_byte(cur_ip + 3);
                                    self.mark_all_bytes(e3, 6);
                                    self.mark_opcode_byte(cur_ip + 4);
                                    st.flush_tos(&mut e);
                                    e.movzx_r64_mem8(RBP, R15, off_val);
                                    e.add_r64_imm8(R13, 8);
                                    st.tos_in_rbp = true;
                                    st.known_depth += 1;
                                    cur_ip += 5;
                                    continue;
                                }
                                if e4 == PRIM_STORE8 {
                                    self.mark_opcode_byte(cur_ip + 1);
                                    self.is_live_operand(off_addr);
                                    self.mark_opcode_byte(cur_ip + 3);
                                    self.mark_all_bytes(e3, 6);
                                    self.mark_opcode_byte(cur_ip + 4);
                                    self.ensure_depth(&mut e, &mut st, 1);
                                    if st.tos_in_rbp {
                                        e.mov_r64_r64(RCX, RBP);
                                        st.tos_in_rbp = false;
                                    } else {
                                        e.mov_r64_mem(RCX, R13, 0);
                                    }
                                    e.sub_r64_imm8(R13, 8);
                                    st.known_depth -= 1;
                                    self.emit_heap_store8_fast(&mut e, &mut st, off_val, cur_ip + 5);
                                    cur_ip += 5;
                                    continue;
                                }
                                // --- Step 4 General Heap-Offset Fusions (`hp # off + ...`) ---
                                // 4a. `hp # off + d w i + w j` (e.g. rev_prefix `A_PERM dup w 0 add w 1` -> 3 insns vs 15!)
                                if e4 == PRIM_DUP
                                    && vm.ctx.ivt[unsafe { *((cur_ip + 5) as *const u8) } as usize]
                                        == PRIM_REG_PUT
                                {
                                    let idx_i =
                                        unsafe { *((cur_ip + 6) as *const u8) } & REG_INDEX_MASK;
                                    let e7 =
                                        vm.ctx.ivt[unsafe { *((cur_ip + 7) as *const u8) } as usize];
                                    if e7 >= PRIM_LIMIT
                                        && self.is_std_add_routine(vm, e7)
                                        && vm.ctx.ivt
                                            [unsafe { *((cur_ip + 8) as *const u8) } as usize]
                                            == PRIM_REG_PUT
                                    {
                                        let idx_j = unsafe { *((cur_ip + 9) as *const u8) }
                                            & REG_INDEX_MASK;
                                        self.mark_all_bytes(cur_ip, 10);
                                        self.operand_addrs.insert(off_addr);
                                        self.mark_all_bytes(e3, 6);
                                        self.mark_all_bytes(e7, 6);
                                        self.ensure_depth(&mut e, &mut st, 1);
                                        if is_hw_pinned_reg(idx_i)
                                            && is_hw_pinned_reg(idx_j)
                                            && idx_i != idx_j
                                        {
                                            let r_i = HW_REGS[idx_i as usize];
                                            let r_j = HW_REGS[idx_j as usize];
                                            if st.tos_in_rbp {
                                                e.mov_r64_r64(r_j, RBP);
                                                st.tos_in_rbp = false;
                                            } else {
                                                e.mov_r64_mem(r_j, R13, 0);
                                            }
                                            e.sub_r64_imm8(R13, 8);
                                            st.known_depth -= 1;
                                            e.lea_r64_mem(r_i, R15, off_val);
                                            e.add_r64_r64(r_j, r_i);
                                        } else {
                                            if st.tos_in_rbp {
                                                e.mov_r64_r64(RAX, RBP);
                                                st.tos_in_rbp = false;
                                            } else {
                                                e.mov_r64_mem(RAX, R13, 0);
                                            }
                                            e.sub_r64_imm8(R13, 8);
                                            st.known_depth -= 1;
                                            if is_hw_pinned_reg(idx_i) {
                                                let r_i = HW_REGS[idx_i as usize];
                                                e.lea_r64_mem(r_i, R15, off_val);
                                                e.add_r64_r64(RAX, r_i);
                                            } else {
                                                e.lea_r64_mem(RCX, R15, off_val);
                                                e.mov_mem_r64(
                                                    R12,
                                                    reg_ctx_offset(idx_i) as i32,
                                                    RCX,
                                                );
                                                e.add_r64_r64(RAX, RCX);
                                            }
                                            emit_reg_store_from(&mut e, idx_j, RAX);
                                        }
                                        cur_ip += 10;
                                        continue;
                                    }
                                }
                                // 4b. `hp # off + r i + @` / `!` (indexed heap byte load/store, zero r13 traffic!)
                                if e4 == PRIM_REG_GET {
                                    let r_idx =
                                        unsafe { *((cur_ip + 5) as *const u8) } & REG_INDEX_MASK;
                                    let e6 =
                                        vm.ctx.ivt[unsafe { *((cur_ip + 6) as *const u8) } as usize];
                                    if e6 >= PRIM_LIMIT && self.is_std_add_routine(vm, e6) {
                                        let e7 = vm.ctx.ivt
                                            [unsafe { *((cur_ip + 7) as *const u8) } as usize];
                                        if e7 == PRIM_LOAD8 {
                                            self.mark_all_bytes(cur_ip, 8);
                                            self.operand_addrs.insert(off_addr);
                                            self.mark_all_bytes(e3, 6);
                                            self.mark_all_bytes(e6, 6);
                                            st.flush_tos(&mut e);
                                            e.lea_r64_mem(RAX, R15, off_val);
                                            if is_hw_pinned_reg(r_idx) {
                                                e.movzx_r64_sib8(RBP, RAX, HW_REGS[r_idx as usize]);
                                            } else {
                                                e.add_r64_mem(RAX, R12, reg_ctx_offset(r_idx) as i32);
                                                e.movzx_r64_mem8(RBP, RAX, 0);
                                            }
                                            e.add_r64_imm8(R13, 8);
                                            st.tos_in_rbp = true;
                                            st.known_depth += 1;
                                            cur_ip += 8;
                                            continue;
                                        }
                                        if e7 == PRIM_STORE8 {
                                            self.mark_all_bytes(cur_ip, 8);
                                            self.operand_addrs.insert(off_addr);
                                            self.mark_all_bytes(e3, 6);
                                            self.mark_all_bytes(e6, 6);
                                            self.ensure_depth(&mut e, &mut st, 1);
                                            if st.tos_in_rbp {
                                                e.mov_r64_r64(RCX, RBP);
                                                st.tos_in_rbp = false;
                                            } else {
                                                e.mov_r64_mem(RCX, R13, 0);
                                            }
                                            e.sub_r64_imm8(R13, 8);
                                            st.known_depth -= 1;
                                            e.lea_r64_mem(RAX, R15, off_val);
                                            if is_hw_pinned_reg(r_idx) {
                                                e.mov_sib8_r8(RAX, HW_REGS[r_idx as usize], RCX);
                                            } else {
                                                e.add_r64_mem(RAX, R12, reg_ctx_offset(r_idx) as i32);
                                                e.mov_mem8_r8(RAX, 0, RCX);
                                            }
                                            cur_ip += 8;
                                            continue;
                                        }
                                    }
                                }
                                // 4c. Static heap-to-heap `hp # s + hp # d + # len # 0 v` (non-overlapping, len <= 16, heap_has_code == 0)
                                //     e.g. do_flips `A_PERM1 A_PERM # 9 # 0 v` -> 4 insns vs 55!
                                if self.rt.heap_has_code == 0 {
                                    if let Some((dst_off, dst_len, hp2_t, hp2_add, opt_add2)) =
                                        self.match_hp_global_at(vm, cur_ip + 4)
                                    {
                                        let p_len = cur_ip + 4 + dst_len;
                                        if vm.ctx.ivt[unsafe { *(p_len as *const u8) } as usize]
                                            == PRIM_LIT8
                                            && !self.live_operands.contains(&(p_len + 1))
                                            && vm.ctx.ivt
                                                [unsafe { *((p_len + 2) as *const u8) } as usize]
                                                == PRIM_LIT8
                                            && unsafe { *((p_len + 3) as *const u8) } == 0
                                            && !self.live_operands.contains(&(p_len + 3))
                                            && vm.ctx.ivt
                                                [unsafe { *((p_len + 4) as *const u8) } as usize]
                                                == PRIM_VIRAL
                                        {
                                            let copy_len =
                                                unsafe { *((p_len + 1) as *const u8) } as i32;
                                            let disjoint = (dst_off + copy_len <= off_val)
                                                || (dst_off >= off_val + copy_len);
                                            if copy_len > 0
                                                && copy_len <= 16
                                                && disjoint
                                                && (off_val as u64 + copy_len as u64)
                                                    <= self.rt.heap_size
                                                && (dst_off as u64 + copy_len as u64)
                                                    <= self.rt.heap_size
                                            {
                                                self.mark_all_bytes(cur_ip, (p_len + 5) - cur_ip);
                                                self.operand_addrs.insert(off_addr);
                                                if dst_len == 4 {
                                                    self.operand_addrs.insert(cur_ip + 6);
                                                }
                                                self.operand_addrs.insert(p_len + 1);
                                                self.operand_addrs.insert(p_len + 3);
                                                self.mark_all_bytes(e3, 6);
                                                self.mark_all_bytes(hp2_t, 6);
                                                self.mark_all_bytes(hp2_add, 6);
                                                if let Some(a2) = opt_add2 {
                                                    self.mark_all_bytes(a2, 6);
                                                }
                                                let mut pos = 0i32;
                                                while pos + 8 <= copy_len {
                                                    e.mov_r64_mem(RAX, R15, off_val + pos);
                                                    e.mov_mem_r64(R15, dst_off + pos, RAX);
                                                    pos += 8;
                                                }
                                                while pos < copy_len {
                                                    e.movzx_r64_mem8(RAX, R15, off_val + pos);
                                                    e.mov_mem8_r8(R15, dst_off + pos, RAX);
                                                    pos += 1;
                                                }
                                                cur_ip = p_len + 5;
                                                continue;
                                            }
                                        }
                                    }
                                    // 4d. Left-shift heap memmove `hp # s + # inc + hp # d + r i # 0 v` (s + inc >= d, heap_has_code == 0)
                                    //     e.g. rotate_step `A_PERM1 # 1 add A_PERM1 r 3 # 0 v` -> 8 insns vs 55!
                                    if e4 == PRIM_LIT8 && !self.live_operands.contains(&(cur_ip + 5))
                                    {
                                        let inc_v = unsafe { *((cur_ip + 5) as *const u8) } as i32;
                                        let e6 = vm.ctx.ivt
                                            [unsafe { *((cur_ip + 6) as *const u8) } as usize];
                                        if e6 >= PRIM_LIMIT && self.is_std_add_routine(vm, e6) {
                                            if let Some((dst_off, dst_len, hp2_t, hp2_add, opt_add2)) =
                                                self.match_hp_global_at(vm, cur_ip + 7)
                                            {
                                                let p_reg = cur_ip + 7 + dst_len;
                                                if vm.ctx.ivt
                                                    [unsafe { *(p_reg as *const u8) } as usize]
                                                    == PRIM_REG_GET
                                                    && vm.ctx.ivt
                                                        [unsafe { *((p_reg + 2) as *const u8) }
                                                            as usize]
                                                        == PRIM_LIT8
                                                    && unsafe { *((p_reg + 3) as *const u8) } == 0
                                                    && !self.live_operands.contains(&(p_reg + 3))
                                                    && vm.ctx.ivt
                                                        [unsafe { *((p_reg + 4) as *const u8) }
                                                            as usize]
                                                        == PRIM_VIRAL
                                                    && (off_val + inc_v) >= dst_off
                                                {
                                                    let len_reg = unsafe {
                                                        *((p_reg + 1) as *const u8)
                                                    } & REG_INDEX_MASK;
                                                    self.mark_all_bytes(
                                                        cur_ip,
                                                        (p_reg + 5) - cur_ip,
                                                    );
                                                    self.operand_addrs.insert(off_addr);
                                                    self.operand_addrs.insert(cur_ip + 5);
                                                    if dst_len == 4 {
                                                        self.operand_addrs.insert(cur_ip + 9);
                                                    }
                                                    self.operand_addrs.insert(p_reg + 3);
                                                    self.mark_all_bytes(e3, 6);
                                                    self.mark_all_bytes(e6, 6);
                                                    self.mark_all_bytes(hp2_t, 6);
                                                    self.mark_all_bytes(hp2_add, 6);
                                                    if let Some(a2) = opt_add2 {
                                                        self.mark_all_bytes(a2, 6);
                                                    }
                                                    emit_reg_load_to(&mut e, RCX, len_reg);
                                                    e.test_r64_r64(RCX, RCX);
                                                    let j_done = e.jz_rel32_placeholder();
                                                    // Byte-granularity left-shift memmove (avoids 8B/1B STLF stalls!)
                                                    e.lea_r64_mem(RSI, R15, off_val + inc_v);
                                                    e.lea_r64_mem(RDX, R15, dst_off);
                                                    e.xor_r32_r32(RDI, RDI);
                                                    let mv_loop = e.pos;
                                                    e.movzx_r64_sib8(RAX, RSI, RDI);
                                                    e.mov_sib8_r8(RDX, RDI, RAX);
                                                    e.inc_r64(RDI);
                                                    e.cmp_r64_r64(RDI, RCX);
                                                    let j_back = e.jb_rel32_placeholder();
                                                    e.patch_rel32(j_back, mv_loop);
                                                    let done_pos = e.pos;
                                                    e.patch_rel32(j_done, done_pos);
                                                    cur_ip = p_reg + 5;
                                                    continue;
                                                }
                                            }
                                        }
                                    }
                                }
                                // 4e. `hp # <off> + @` (1-insn `movzx ebp, BYTE PTR [r15+off]`, plus `dup # 0 gt while` fusion!)
                                if e4 == PRIM_LOAD32 {
                                    self.mark_all_bytes(cur_ip, 5);
                                    self.operand_addrs.insert(off_addr);
                                    self.mark_all_bytes(e3, 6);
                                    st.flush_tos(&mut e);
                                    e.mov_r32_mem(RBP, R15, off_val);
                                    e.add_r64_imm8(R13, 8);
                                    st.tos_in_rbp = true;
                                    st.known_depth += 1;
                                    cur_ip += 5;
                                    continue;
                                }
                                if e4 == PRIM_STORE32 {
                                    self.mark_all_bytes(cur_ip, 5);
                                    self.operand_addrs.insert(off_addr);
                                    self.mark_all_bytes(e3, 6);
                                    self.ensure_depth(&mut e, &mut st, 1);
                                    if st.tos_in_rbp {
                                        e.mov_r64_r64(RCX, RBP);
                                        st.tos_in_rbp = false;
                                    } else {
                                        e.mov_r64_mem(RCX, R13, 0);
                                    }
                                    e.sub_r64_imm8(R13, 8);
                                    st.known_depth -= 1;
                                    e.mov_mem32_r32(R15, off_val, RCX);
                                    cur_ip += 5;
                                    continue;
                                }
                                if e4 == PRIM_LOAD8 {
                                    // Check `hp # <off> + @ d # 0 gt (if|while)` (e.g. fannkuch `A_PERM ld8 dup # 0 gt while`)!
                                    if vm.ctx.ivt[unsafe { *((cur_ip + 5) as *const u8) } as usize]
                                        == PRIM_DUP
                                        && vm.ctx.ivt
                                            [unsafe { *((cur_ip + 6) as *const u8) } as usize]
                                            == PRIM_LIT8
                                        && unsafe { *((cur_ip + 7) as *const u8) } == 0
                                        && !self.live_operands.contains(&(cur_ip + 7))
                                        && self.match_gt_at(vm, cur_ip + 8)
                                    {
                                        if let Some((len, rel_addr, fallthrough_ip)) =
                                            self.match_forth_if_at(vm, cur_ip + 13)
                                        {
                                            let skip_ip = fallthrough_ip + len as u64;
                                            let skip_b0 = unsafe { *(skip_ip as *const u8) };
                                            if vm.ctx.ivt[skip_b0 as usize] == PRIM_DROP
                                                && skip_ip >= fallthrough_ip + 2
                                                && vm.ctx.ivt[unsafe {
                                                    *((skip_ip - 2) as *const u8)
                                                }
                                                    as usize]
                                                    == PRIM_JUMP
                                                && unsafe { *((skip_ip - 1) as *const i8) } < 0
                                            {
                                                self.mark_all_bytes(
                                                    cur_ip,
                                                    (fallthrough_ip - 1) - cur_ip,
                                                );
                                                self.mark_opcode_byte(skip_ip);
                                                self.operand_addrs.insert(off_addr);
                                                self.operand_addrs.insert(cur_ip + 7);
                                                self.operand_addrs.insert(rel_addr);
                                                self.live_operands.insert(rel_addr);
                                                self.mark_all_bytes(e3, 6);
                                                st.flush_tos(&mut e);
                                                e.movzx_r64_mem8(RBP, R15, off_val);
                                                e.test_r32_r32(RBP, RBP);
                                                let j_skip = e.jz_rel32_placeholder();
                                                st.fwd_patches
                                                    .entry(skip_ip + 1)
                                                    .or_default()
                                                    .push(j_skip);
                                                e.add_r64_imm8(R13, 8);
                                                st.tos_in_rbp = true;
                                                st.known_depth += 1;
                                                cur_ip = fallthrough_ip;
                                                continue;
                                            }
                                        }
                                    }
                                    self.mark_all_bytes(cur_ip, 5);
                                    self.operand_addrs.insert(off_addr);
                                    self.mark_all_bytes(e3, 6);
                                    st.flush_tos(&mut e);
                                    e.movzx_r64_mem8(RBP, R15, off_val);
                                    e.add_r64_imm8(R13, 8);
                                    st.tos_in_rbp = true;
                                    st.known_depth += 1;
                                    cur_ip += 5;
                                    continue;
                                }
                                // `hp # <off> +` (e.g. A_PERM / A_PERM1 / A_COUNT) -> 1-insn `lea rbp, [r15+off]`!
                                self.mark_opcode_byte(cur_ip + 1);
                                self.is_live_operand(off_addr);
                                self.mark_opcode_byte(cur_ip + 3);
                                self.mark_all_bytes(e3, 6);
                                st.flush_tos(&mut e);
                                e.lea_r64_mem(RBP, R15, off_val);
                                e.add_r64_imm8(R13, 8);
                                st.tos_in_rbp = true;
                                st.known_depth += 1;
                                cur_ip += 4;
                                continue;
                            }
                        }
                        st.flush_tos(&mut e);
                        e.mov_r64_r64(RBP, R15);
                        e.add_r64_imm8(R13, 8);
                        st.tos_in_rbp = true;
                        st.known_depth += 1;
                        cur_ip = next_ip;
                        continue;
                    }
                    st.flush_tos(&mut e);
                    e.mov_r64_mem(RBP, R12, field_off as i32);
                    e.add_r64_imm8(R13, 8);
                    st.tos_in_rbp = true;
                    st.known_depth += 1;
                    cur_ip = next_ip;
                    continue;
                }

                // Generic leaf hook inlining
                if self.is_inlinable_leaf(vm, entry, 0) {
                    self.emit_inlined_leaf(&mut e, &mut st, vm, entry, next_ip, 0);
                    cur_ip = next_ip;
                    continue;
                }

                // Pure-return fast self-recursive call (1-insn native `call` + `TOS`-in-`RBP` ABI!)
                if st.fast_ret && entry == st.fast_self_ip {
                    if st.fast_tos_in_rbp {
                        self.ensure_depth(&mut e, &mut st, 1);
                        st.load_tos(&mut e);
                        e.call_abs_rel32(st.fast_self_native);
                        st.tos_in_rbp = true;
                    } else {
                        st.flush_tos(&mut e);
                        e.call_abs_rel32(st.fast_self_native);
                        st.known_depth = 0;
                    }
                    cur_ip = next_ip;
                    continue;
                }

                // Pure-return fast callee: inline small non-recursive callees directly, else 1-insn `call`!
                if let Some(&(fast_native, callee_info)) = self.fast_blocks.get(&entry) {
                    if !callee_info.has_self_call
                        && callee_info.bytecode_size <= 112
                        && st.inline_depth < 2
                    {
                        let saved_pos = e.pos;
                        let saved_tos = st.tos_in_rbp;
                        let saved_depth = st.known_depth;
                        let saved_cold_len = st.cold.len();
                        if callee_info.tos_in_rbp_in {
                            self.ensure_depth(&mut e, &mut st, callee_info.min_in);
                            st.load_tos(&mut e);
                        } else {
                            if callee_info.min_in > 0 {
                                self.ensure_depth(&mut e, &mut st, callee_info.min_in);
                            }
                            st.flush_tos(&mut e);
                        }
                        let mut callee_st = BlockState::new();
                        callee_st.fast_ret = true;
                        callee_st.inline_ret = true;
                        callee_st.inline_depth = st.inline_depth + 1;
                        callee_st.fast_tos_in_rbp = callee_info.tos_in_rbp_out;
                        callee_st.tos_in_rbp = callee_info.tos_in_rbp_in;
                        callee_st.known_depth = callee_info.min_in;
                        let (e_back, callee_st, ok) =
                            self.compile_block_body(e, callee_st, vm, entry, SLOT_RUNTIME);
                        e = e_back;
                        if ok {
                            let done_pos = e.pos;
                            for jp in callee_st.inline_ret_patches {
                                e.patch_rel32(jp, done_pos);
                            }
                            st.cold.extend(callee_st.cold);
                            st.has_tramp_exit |= callee_st.has_tramp_exit;
                            st.tos_in_rbp = after_fast_call_tos_in_rbp(
                                callee_info.tos_in_rbp_in,
                                callee_info.tos_in_rbp_out,
                            );
                            st.known_depth = (st.known_depth + callee_info.net_delta).max(0);
                            cur_ip = next_ip;
                            continue;
                        } else {
                            e.pos = saved_pos;
                            st.tos_in_rbp = saved_tos;
                            st.known_depth = saved_depth;
                            st.cold.truncate(saved_cold_len);
                        }
                    }
                    if callee_info.tos_in_rbp_in {
                        self.ensure_depth(&mut e, &mut st, callee_info.min_in);
                        st.load_tos(&mut e);
                        e.call_abs_rel32(fast_native);
                        st.tos_in_rbp = after_fast_call_tos_in_rbp(
                            callee_info.tos_in_rbp_in,
                            callee_info.tos_in_rbp_out,
                        );
                        st.known_depth = (st.known_depth + callee_info.net_delta).max(0);
                    } else {
                        if callee_info.min_in > 0 {
                            self.ensure_depth(&mut e, &mut st, callee_info.min_in);
                        }
                        st.flush_tos(&mut e);
                        e.call_abs_rel32(fast_native);
                        st.tos_in_rbp = after_fast_call_tos_in_rbp(
                            callee_info.tos_in_rbp_in,
                            callee_info.tos_in_rbp_out,
                        );
                        st.known_depth = (st.known_depth + callee_info.net_delta).max(0);
                    }
                    if self.profile && prof_slot != SLOT_RUNTIME {
                        e.mov_mem_imm32(
                            RBX,
                            offset_of!(JitRuntime, current_slot) as i32,
                            prof_slot as i32,
                        );
                    }
                    cur_ip = next_ip;
                    continue;
                }

                // Non-inlined call: keep r14 in sync AND use native x86-64 `call` (hardware RSB!)
                // Push 8-byte expected guest `next_ip` + 8-byte native return addr = 16-byte aligned RSP!
                st.flush_tos(&mut e);
                st.known_depth = 0;
                e.add_r64_imm8(R14, 8);
                e.mov_r64_imm64(RAX, next_ip);
                e.mov_mem_r64(R14, 0, RAX);
                e.push(RAX);

                if let Some(&target_native) = self.blocks.get(&entry) {
                    e.call_abs_rel32(target_native);
                } else {
                    // Patchable 5-byte `call rel32`: initially calls out-of-line cold stub
                    // which exits to Rust, compiles `entry`, and patches `call` to `target_native`!
                    let patch_site = unsafe { self.exec_buf.add(e.pos) } as u64;
                    let c_stub = e.call_rel32_placeholder();
                    st.cold.push(ColdStub::PatchJmp {
                        j_patch: c_stub,
                        patch_site,
                        target_ip: entry,
                    });
                }
                if self.profile && prof_slot != SLOT_RUNTIME {
                    e.mov_mem_imm32(
                        RBX,
                        offset_of!(JitRuntime, current_slot) as i32,
                        prof_slot as i32,
                    );
                }
                // Continue compiling `next_ip` inline right after `call` (eliminates block splits!)
                cur_ip = next_ip;
                continue;
            }
        }

        if count >= MAX_BLOCK_OPS {
            if st.fast_ret {
                return (e, st, false);
            }
            st.flush_tos(&mut e);
            self.emit_exit_continue(&mut e, &mut st, cur_ip);
        }

        // Flush any forward intra-block jumps whose target wasn't reached inline
        if !st.fwd_patches.is_empty() {
            if st.fast_ret {
                return (e, st, false);
            }
            let remaining: Vec<(u64, Vec<usize>)> = st.fwd_patches.drain().collect();
            for (target_ip, patches) in remaining {
                let pos = e.pos;
                for jp in patches {
                    e.patch_rel32(jp, pos);
                }
                self.emit_patchable_jmp(&mut e, &mut st, target_ip);
            }
        }

        // Formally verified safety gate (`can_compile_fast_block` in `variant-core`):
        // a `fast_ret` block (`CallAbi::FastNativeOnly`) has no guest `R14` return frame, so it
        // must NEVER emit any inline trampoline-resume exit or non-underflow cold stub.
        let has_non_underflow_cold_stub = st
            .cold
            .iter()
            .any(|c| !matches!(c, ColdStub::Underflow { .. }));
        if st.fast_ret && !can_compile_fast_block(st.has_tramp_exit, has_non_underflow_cold_stub) {
            return (e, st, false);
        }

        (e, st, true)
    }

    fn emit_inlined_leaf(
        &mut self,
        e: &mut Emitter,
        st: &mut BlockState,
        vm: &Vm,
        target: u64,
        caller_next_ip: u64,
        depth: usize,
    ) {
        let mut ip = target;
        loop {
            let b = unsafe { *(ip as *const u8) };
            let entry = vm.ctx.ivt[b as usize];
            self.mark_opcode_byte(ip);
            if entry == PRIM_RET {
                break;
            }
            if entry >= PRIM_LIMIT {
                if self.is_std_add_routine(vm, entry) {
                    self.mark_all_bytes(entry, 6);
                    self.ensure_depth(e, st, 2);
                    st.load_tos(e);
                    e.sub_r64_imm8(R13, 8);
                    e.add_r64_mem(RBP, R13, 0);
                    st.known_depth -= 1;
                } else if let Some(add_target) = self.match_std_over_routine(vm, entry) {
                    self.mark_all_bytes(entry, 10);
                    self.mark_all_bytes(add_target, 6);
                    self.ensure_depth(e, st, 2);
                    st.flush_tos(e);
                    e.mov_r64_mem(RBP, R13, -8);
                    e.add_r64_imm8(R13, 8);
                    st.tos_in_rbp = true;
                    st.known_depth += 1;
                } else if let Some((field_off, add_target)) =
                    self.match_std_ctx_field_routine(vm, entry)
                {
                    self.mark_all_bytes(entry, 6);
                    self.mark_all_bytes(add_target, 6);
                    st.flush_tos(e);
                    e.mov_r64_mem(RBP, R12, field_off as i32);
                    e.add_r64_imm8(R13, 8);
                    st.tos_in_rbp = true;
                    st.known_depth += 1;
                } else {
                    self.emit_inlined_leaf(e, st, vm, entry, caller_next_ip, depth + 1);
                }
                ip += 1;
                continue;
            }
            // Fuse bump-allocator leaf idiom `r i d # k + w i` inside inlined leaves (e.g. alloc_node)!
            if entry == PRIM_REG_GET {
                let idx = unsafe { *((ip + 1) as *const u8) } & REG_INDEX_MASK;
                if vm.ctx.ivt[unsafe { *((ip + 2) as *const u8) } as usize] == PRIM_DUP
                    && vm.ctx.ivt[unsafe { *((ip + 3) as *const u8) } as usize] == PRIM_LIT8
                    && !self.live_operands.contains(&(ip + 4))
                {
                    let k = unsafe { *((ip + 4) as *const u8) };
                    let e5 = vm.ctx.ivt[unsafe { *((ip + 5) as *const u8) } as usize];
                    if k <= 127
                        && e5 >= PRIM_LIMIT
                        && self.is_std_add_routine(vm, e5)
                        && vm.ctx.ivt[unsafe { *((ip + 6) as *const u8) } as usize] == PRIM_REG_PUT
                        && (unsafe { *((ip + 7) as *const u8) } & REG_INDEX_MASK) == idx
                    {
                        self.mark_all_bytes(ip, 8);
                        self.operand_addrs.insert(ip + 4);
                        self.mark_all_bytes(e5, 6);
                        st.flush_tos(e);
                        emit_reg_load_to(e, RBP, idx);
                        e.add_r64_imm8(R13, 8);
                        st.tos_in_rbp = true;
                        st.known_depth += 1;
                        emit_reg_add_imm8(e, idx, k as i8);
                        ip += 8;
                        continue;
                    }
                }
            }
            // Use caller_next_ip for store invalidation resume inside inlined leaves!
            let op_ip = if entry == PRIM_STORE8 || entry == PRIM_STORE32 || entry == PRIM_STORE64 {
                caller_next_ip - 1
            } else {
                ip
            };
            let _ = self.emit_primitive(e, st, vm, entry, op_ip);
            ip += match entry {
                PRIM_LIT8 | PRIM_REG_GET | PRIM_REG_PUT => 2,
                _ => 1,
            };
        }
    }

    fn emit_patchable_jmp(&self, e: &mut Emitter, st: &mut BlockState, target_ip: u64) {
        if let Some(&target_pos) = st.clean_entries.get(&target_ip) {
            e.jmp_rel32_to(target_pos);
        } else if let Some(&target_native) =
            (!st.fast_ret).then(|| self.blocks.get(&target_ip)).flatten()
        {
            e.jmp_abs_rel32(target_native);
        } else {
            let patch_site = unsafe { self.exec_buf.add(e.pos) } as u64;
            let j_stub = e.jmp_rel32_placeholder();
            st.cold.push(ColdStub::PatchJmp {
                j_patch: j_stub,
                patch_site,
                target_ip,
            });
        }
    }

    /// Emit out-of-line cold stubs accumulated during block compilation.
    fn emit_cold_stubs(&self, e: &mut Emitter, st: &mut BlockState) {
        let stubs = std::mem::take(&mut st.cold);
        for stub in stubs {
            match stub {
                ColdStub::Underflow { j_patch } => {
                    let pos = e.pos;
                    e.patch_rel32(j_patch, pos);
                    e.mov_mem_imm32(
                        RBX,
                        offset_of!(JitRuntime, exit_reason) as i32,
                        EXIT_UNDERFLOW as i32,
                    );
                    e.jmp_abs_rel32(self.epilogue_ptr as u64);
                }
                ColdStub::PatchJmp {
                    j_patch,
                    patch_site,
                    target_ip,
                } => {
                    let pos = e.pos;
                    e.patch_rel32(j_patch, pos);
                    e.mov_r64_imm64(RAX, target_ip);
                    e.mov_mem_r64(RBX, offset_of!(JitRuntime, exit_ip) as i32, RAX);
                    e.mov_r64_imm64(RDX, patch_site);
                    e.mov_mem_r64(RBX, offset_of!(JitRuntime, patch_site) as i32, RDX);
                    e.mov_mem_imm32(
                        RBX,
                        offset_of!(JitRuntime, exit_reason) as i32,
                        EXIT_PATCH_JMP_STATIC as i32,
                    );
                    e.jmp_abs_rel32(self.epilogue_ptr as u64);
                }
                ColdStub::RetEmpty { j_patch } => {
                    let pos = e.pos;
                    e.patch_rel32(j_patch, pos);
                    e.mov_mem_imm32(
                        RBX,
                        offset_of!(JitRuntime, exit_reason) as i32,
                        EXIT_RETURNED as i32,
                    );
                    e.jmp_abs_rel32(self.epilogue_ptr as u64);
                }
                ColdStub::RetSlow {
                    j_no_native,
                    j_mismatch,
                } => {
                    let mismatch_pos = e.pos;
                    e.patch_rel32(j_mismatch, mismatch_pos);
                    e.add_r64_imm8(RSP, 16);

                    let no_native_pos = e.pos;
                    e.patch_rel32(j_no_native, no_native_pos);
                    e.mov_r64_r64(RCX, RAX);
                    e.and_r32_imm32(RCX, RET_CACHE_MASK);
                    e.shl_r64_imm8(RCX, 4);
                    e.u8(0x48);
                    e.u8(0x39);
                    e.u8(0x04);
                    e.u8(0x0B);
                    let j_miss = e.jne_rel32_placeholder();
                    e.u8(0xFF);
                    e.u8(0x64);
                    e.u8(0x0B);
                    e.u8(0x08);

                    let miss_pos = e.pos;
                    e.patch_rel32(j_miss, miss_pos);
                    e.mov_mem_r64(RBX, offset_of!(JitRuntime, exit_ip) as i32, RAX);
                    e.mov_mem_imm32(
                        RBX,
                        offset_of!(JitRuntime, exit_reason) as i32,
                        EXIT_CONTINUE as i32,
                    );
                    e.jmp_abs_rel32(self.epilogue_ptr as u64);
                }
            }
        }
    }

    /// Compact straight-line `PRIM_RET` (`;`):
    /// - In pure-return `fast_ret` mode: literally 1 instruction (`ret`)!
    /// - In normal mode: 26 bytes hot path with hardware RSB `ret 8` and out-of-line cold stubs.
    fn emit_ret_inline(&self, e: &mut Emitter, st: &mut BlockState) {
        if st.inline_ret {
            if st.fast_tos_in_rbp {
                st.load_tos(e);
            }
            let jp = e.jmp_rel32_placeholder();
            st.inline_ret_patches.push(jp);
            return;
        }
        if st.fast_ret {
            if st.fast_tos_in_rbp {
                st.load_tos(e);
            }
            e.ret();
            return;
        }
        e.cmp_r64_mem(R14, R12, 16);
        let j_empty = e.jb_rel32_placeholder();
        e.mov_r64_mem(RAX, R14, 0);
        e.sub_r64_imm8(R14, 8);
        e.cmp_r64_mem(RSP, RBX, offset_of!(JitRuntime, tramp_rsp) as i32);
        let j_no_native = e.je_rel32_placeholder();
        e.cmp_r64_mem(RAX, RSP, 8);
        let j_mismatch = e.jne_rel32_placeholder();
        e.ret_imm16(8);
        st.cold.push(ColdStub::RetEmpty { j_patch: j_empty });
        st.cold.push(ColdStub::RetSlow {
            j_no_native,
            j_mismatch,
        });
    }

    /// Emit `interval_disjoint(lo_reg, hi_reg, r12, VMCTX_SIZE) == false` branch placeholder.
    fn emit_interval_disjoint_vmctx(&self, e: &mut Emitter, lo_reg: u8, hi_reg: u8) -> usize {
        e.cmp_r64_r64(hi_reg, R12);
        let j_ok = e.jbe_rel32_placeholder();
        e.lea_r64_mem(RAX, R12, VMCTX_SIZE as i32);
        e.cmp_r64_r64(lo_reg, RAX);
        let j_fail = e.jb_rel32_placeholder();
        let ok_pos = e.pos;
        e.patch_rel32(j_ok, ok_pos);
        j_fail
    }

    /// Emit `interval_disjoint(lo_reg, hi_reg, code_arena_base, code_arena_size) == false` branch placeholder.
    fn emit_interval_disjoint_code(&self, e: &mut Emitter, lo_reg: u8, hi_reg: u8) -> usize {
        e.mov_r64_mem(RAX, RBX, offset_of!(JitRuntime, code_arena_base) as i32);
        e.cmp_r64_r64(hi_reg, RAX);
        let j_ok = e.jbe_rel32_placeholder();
        e.add_r64_imm32(RAX, self.rt.code_arena_size as i32);
        e.cmp_r64_r64(lo_reg, RAX);
        let j_fail = e.jb_rel32_placeholder();
        let ok_pos = e.pos;
        e.patch_rel32(j_ok, ok_pos);
        j_fail
    }

    /// Match the `rev_prefix` two-pointer byte-swap `while ... repeat` body starting at `body_ip`:
    /// `G1 ld64 ld8; G2 ld64 ld8; G1 ld64 st8; G2 ld64 st8; G1 ld64 # 1 + G1 st64; G2 ld64 # 1 - G2 st64; j <back>`
    fn match_two_ptr_swap_body(
        &self,
        vm: &Vm,
        body_ip: u64,
        loop_head_ip: u64,
        expected_exit_ip: u64,
        off1: i32,
        off2: i32,
    ) -> bool {
        let mut p = body_ip;
        // 1. G1 ld64 ld8
        let Some((o, l, _, _, _)) = self.match_hp_global_at(vm, p) else {
            return false;
        };
        if o != off1
            || vm.ctx.ivt[unsafe { *((p + l) as *const u8) } as usize] != PRIM_LOAD64
            || vm.ctx.ivt[unsafe { *((p + l + 1) as *const u8) } as usize] != PRIM_LOAD8
        {
            return false;
        }
        p += l + 2;
        // 2. G2 ld64 ld8
        let Some((o, l, _, _, _)) = self.match_hp_global_at(vm, p) else {
            return false;
        };
        if o != off2
            || vm.ctx.ivt[unsafe { *((p + l) as *const u8) } as usize] != PRIM_LOAD64
            || vm.ctx.ivt[unsafe { *((p + l + 1) as *const u8) } as usize] != PRIM_LOAD8
        {
            return false;
        }
        p += l + 2;
        // 3. G1 ld64 st8
        let Some((o, l, _, _, _)) = self.match_hp_global_at(vm, p) else {
            return false;
        };
        if o != off1
            || vm.ctx.ivt[unsafe { *((p + l) as *const u8) } as usize] != PRIM_LOAD64
            || vm.ctx.ivt[unsafe { *((p + l + 1) as *const u8) } as usize] != PRIM_STORE8
        {
            return false;
        }
        p += l + 2;
        // 4. G2 ld64 st8
        let Some((o, l, _, _, _)) = self.match_hp_global_at(vm, p) else {
            return false;
        };
        if o != off2
            || vm.ctx.ivt[unsafe { *((p + l) as *const u8) } as usize] != PRIM_LOAD64
            || vm.ctx.ivt[unsafe { *((p + l + 1) as *const u8) } as usize] != PRIM_STORE8
        {
            return false;
        }
        p += l + 2;
        // 5. G1 ld64 # 1 add G1 st64
        let Some((o, l, _, _, _)) = self.match_hp_global_at(vm, p) else {
            return false;
        };
        if o != off1 || vm.ctx.ivt[unsafe { *((p + l) as *const u8) } as usize] != PRIM_LOAD64 {
            return false;
        }
        p += l + 1;
        let e_add = vm.ctx.ivt[unsafe { *((p + 2) as *const u8) } as usize];
        if vm.ctx.ivt[unsafe { *(p as *const u8) } as usize] != PRIM_LIT8
            || unsafe { *((p + 1) as *const u8) } != 1
            || self.live_operands.contains(&(p + 1))
            || e_add < PRIM_LIMIT
            || !self.is_std_add_routine(vm, e_add)
        {
            return false;
        }
        p += 3;
        let Some((o, l, _, _, _)) = self.match_hp_global_at(vm, p) else {
            return false;
        };
        if o != off1 || vm.ctx.ivt[unsafe { *((p + l) as *const u8) } as usize] != PRIM_STORE64 {
            return false;
        }
        p += l + 1;
        // 6. G2 ld64 # 1 sub G2 st64
        let Some((o, l, _, _, _)) = self.match_hp_global_at(vm, p) else {
            return false;
        };
        if o != off2 || vm.ctx.ivt[unsafe { *((p + l) as *const u8) } as usize] != PRIM_LOAD64 {
            return false;
        }
        p += l + 1;
        if vm.ctx.ivt[unsafe { *(p as *const u8) } as usize] != PRIM_LIT8
            || unsafe { *((p + 1) as *const u8) } != 1
            || self.live_operands.contains(&(p + 1))
            || vm.ctx.ivt[unsafe { *((p + 2) as *const u8) } as usize] != PRIM_SUB
        {
            return false;
        }
        p += 3;
        let Some((o, l, _, _, _)) = self.match_hp_global_at(vm, p) else {
            return false;
        };
        if o != off2 || vm.ctx.ivt[unsafe { *((p + l) as *const u8) } as usize] != PRIM_STORE64 {
            return false;
        }
        p += l + 1;
        // 7. `j <back_rel>` (`repeat`) jumping back to `loop_head_ip` and ending at `expected_exit_ip`
        if vm.ctx.ivt[unsafe { *(p as *const u8) } as usize] != PRIM_JUMP
            || self.live_operands.contains(&(p + 1))
        {
            return false;
        }
        let back_rel = unsafe { *((p + 1) as *const i8) };
        let after_j = p + 2;
        after_j == expected_exit_ip && ((after_j as i64 + back_rel as i64) as u64) == loop_head_ip
    }

    /// No-op under domain-separated non-aliasing model: `PRIM_CTX` (`%`) syncs `ctx.rp`/`ctx.sp`
    /// eagerly, so pointer loads (`@`, `[`) compile directly to raw 1-instruction `mov`!
    fn emit_ctx_load_sync(&self, _e: &mut Emitter, _st: &mut BlockState, _addr_reg: u8) {}

    /// Formally verified domain-separated pure data store (`store_data_no_smc_guard` in Lean 4):
    /// Under the non-aliasing contract, `!` and `]` only touch data memory (never executable code,
    /// `VmCtx`/IVT, or VM stacks), emitting a raw 1-instruction x86-64 store with ZERO guards!
    /// Code/IVT mutation uses explicit `q` (`PRIM_POKE`), `m` (`PRIM_MUTATE`), `v` (`PRIM_VIRAL`),
    /// and `k` (`PRIM_HOOK`).
    fn emit_unified_store(
        &self,
        e: &mut Emitter,
        _st: &mut BlockState,
        addr_reg: u8,
        width: usize,
        imm8: Option<u8>,
        _next_ip: u64,
        _flush_rbp_on_exit: bool,
    ) {
        debug_assert!(!store_requires_smc_guard(StoreKind::Data));
        match (width, imm8) {
            (1, Some(v)) => e.mov_mem8_imm8(addr_reg, 0, v),
            (1, None) => e.mov_mem8_r8(addr_reg, 0, RCX),
            (4, None) => e.mov_mem32_r32(addr_reg, 0, RCX),
            (8, None) => e.mov_mem_r64(addr_reg, 0, RCX),
            _ => unreachable!(),
        }
    }

    /// Guard-free proven-heap 64-bit store of `RCX` into `[r15 + off]` (1 instruction total!).
    fn emit_heap_store64_fast(&self, e: &mut Emitter, _st: &mut BlockState, off: i32, _next_ip: u64) {
        e.mov_mem_r64(R15, off, RCX);
    }

    /// Guard-free proven-heap 8-bit store of `CL` into `[r15 + off]` (1 instruction total!).
    fn emit_heap_store8_fast(&self, e: &mut Emitter, _st: &mut BlockState, off: i32, _next_ip: u64) {
        e.mov_mem8_r8(R15, off, RCX);
    }

    /// Match `forth.var` structured `if` (`# 0 # 1 - ^ # <len> & # 1 m j <rel>`) at `ip`.
    /// Returns `Some((len, rel_addr, fallthrough_ip))` if all opcode & const bytes match.
    fn match_forth_if_at(&self, vm: &Vm, ip: u64) -> Option<(u8, u64, u64)> {
        unsafe {
            let p = ip as *const u8;
            if vm.ctx.ivt[*p as usize] == PRIM_LIT8
                && *p.add(1) == 0
                && !self.live_operands.contains(&(ip + 1))
                && vm.ctx.ivt[*p.add(2) as usize] == PRIM_LIT8
                && *p.add(3) == 1
                && !self.live_operands.contains(&(ip + 3))
                && vm.ctx.ivt[*p.add(4) as usize] == PRIM_SUB
                && vm.ctx.ivt[*p.add(5) as usize] == PRIM_XOR
                && vm.ctx.ivt[*p.add(6) as usize] == PRIM_LIT8
                && !self.live_operands.contains(&(ip + 7))
                && vm.ctx.ivt[*p.add(8) as usize] == PRIM_AND
                && vm.ctx.ivt[*p.add(9) as usize] == PRIM_LIT8
                && *p.add(10) == 1
                && !self.live_operands.contains(&(ip + 10))
                && vm.ctx.ivt[*p.add(11) as usize] == PRIM_MUTATE
                && vm.ctx.ivt[*p.add(12) as usize] == PRIM_JUMP
            {
                let len = *p.add(7);
                if len > 0 && len <= 127 {
                    return Some((len, ip + 13, ip + 14));
                }
            }
            None
        }
    }

    /// Match `forth.var` `until` (`# 255 ^ # <rel> & # 1 m j <rel_addr>`) at `ip`.
    /// Returns `Some((rel_i8, rel_addr, fallthrough_ip))`.
    fn match_forth_until_at(&self, vm: &Vm, ip: u64) -> Option<(i8, u64, u64)> {
        unsafe {
            let p = ip as *const u8;
            if vm.ctx.ivt[*p as usize] == PRIM_LIT8
                && *p.add(1) == 255
                && !self.live_operands.contains(&(ip + 1))
                && vm.ctx.ivt[*p.add(2) as usize] == PRIM_XOR
                && vm.ctx.ivt[*p.add(3) as usize] == PRIM_LIT8
                && !self.live_operands.contains(&(ip + 4))
                && vm.ctx.ivt[*p.add(5) as usize] == PRIM_AND
                && vm.ctx.ivt[*p.add(6) as usize] == PRIM_LIT8
                && *p.add(7) == 1
                && !self.live_operands.contains(&(ip + 7))
                && vm.ctx.ivt[*p.add(8) as usize] == PRIM_MUTATE
                && vm.ctx.ivt[*p.add(9) as usize] == PRIM_JUMP
            {
                let rel = *p.add(4) as i8;
                if rel != 0 {
                    return Some((rel, ip + 10, ip + 11));
                }
            }
            None
        }
    }

    /// Match `- # 63 >` at `ip` (4 bytes).
    fn match_lt_at(&self, vm: &Vm, ip: u64) -> bool {
        unsafe {
            let p = ip as *const u8;
            vm.ctx.ivt[*p as usize] == PRIM_SUB
                && vm.ctx.ivt[*p.add(1) as usize] == PRIM_LIT8
                && *p.add(2) == 63
                && !self.live_operands.contains(&(ip + 2))
                && vm.ctx.ivt[*p.add(3) as usize] == PRIM_SHIFT
        }
    }

    /// Match `x - # 63 >` at `ip` (5 bytes).
    fn match_gt_at(&self, vm: &Vm, ip: u64) -> bool {
        unsafe {
            let p = ip as *const u8;
            vm.ctx.ivt[*p as usize] == PRIM_SWAP && self.match_lt_at(vm, ip + 1)
        }
    }

    /// Match `# 0 # 1 - ^` (`not`) at `ip` (6 bytes).
    fn match_not_at(&self, vm: &Vm, ip: u64) -> bool {
        unsafe {
            let p = ip as *const u8;
            vm.ctx.ivt[*p as usize] == PRIM_LIT8
                && *p.add(1) == 0
                && !self.live_operands.contains(&(ip + 1))
                && vm.ctx.ivt[*p.add(2) as usize] == PRIM_LIT8
                && *p.add(3) == 1
                && !self.live_operands.contains(&(ip + 3))
                && vm.ctx.ivt[*p.add(4) as usize] == PRIM_SUB
                && vm.ctx.ivt[*p.add(5) as usize] == PRIM_XOR
        }
    }

    fn try_emit_forth_branch(
        &mut self,
        e: &mut Emitter,
        st: &mut BlockState,
        vm: &Vm,
        cur_ip: u64,
    ) -> Option<(u64, bool)> {
        // 1. `lt if`: `- # 63 >` + `if` (18 bytes) -> `sub a, b; jns skip`
        if self.match_lt_at(vm, cur_ip) {
            if let Some((len, rel_addr, fallthrough_ip)) = self.match_forth_if_at(vm, cur_ip + 4) {
                self.mark_all_bytes(cur_ip, 17); // all except rel_addr
                self.operand_addrs.insert(rel_addr);
                self.live_operands.insert(rel_addr);
                self.ensure_depth(e, st, 2);
                st.load_tos(e); // rbp = b
                e.sub_r64_imm8(R13, 8);
                e.mov_r64_mem(RAX, R13, 0); // rax = a
                e.sub_r64_imm8(R13, 8);
                st.tos_in_rbp = false;
                st.known_depth = 0;
                e.sub_r64_r64(RAX, RBP); // SF=1 iff a < b (enter)
                let skip_ip = fallthrough_ip + len as u64;
                let j_skip = e.jns_rel32_placeholder();
                st.fwd_patches.entry(skip_ip).or_default().push(j_skip);
                return Some((fallthrough_ip, false));
            }
            // 2. `lt not until`: `- # 63 > # 0 # 1 - ^` + `until` (21 bytes) -> `sub a, b; js loop_ip`!
            if self.match_not_at(vm, cur_ip + 4) {
                if let Some((rel, rel_addr, fallthrough_ip)) =
                    self.match_forth_until_at(vm, cur_ip + 10)
                {
                    self.mark_all_bytes(cur_ip, 20);
                    self.operand_addrs.insert(rel_addr);
                    self.live_operands.insert(rel_addr);
                    self.ensure_depth(e, st, 2);
                    st.load_tos(e); // b
                    e.sub_r64_imm8(R13, 8);
                    e.mov_r64_mem(RAX, R13, 0); // a
                    e.sub_r64_imm8(R13, 8);
                    st.tos_in_rbp = false;
                    st.known_depth = 0;
                    let loop_ip = (fallthrough_ip as i64 + rel as i64) as u64;
                    e.sub_r64_r64(RAX, RBP); // SF=1 iff a < b -> LOOP BACK!
                    if let Some(&hdr_pos) = st.clean_entries.get(&loop_ip) {
                        e.js_rel32_to(hdr_pos);
                    } else if let Some(&target_native) =
                        (!st.fast_ret).then(|| self.blocks.get(&loop_ip)).flatten()
                    {
                        e.js_abs_rel32(target_native);
                    } else {
                        let j_exit = e.jns_rel32_placeholder();
                        self.emit_patchable_jmp(e, st, loop_ip);
                        let exit_pos = e.pos;
                        e.patch_rel32(j_exit, exit_pos);
                    }
                    return Some((fallthrough_ip, false));
                }
            }
            // 3. `lt until`: `- # 63 >` + `until` (15 bytes) -> `sub a, b; jns loop_ip`!
            if let Some((rel, rel_addr, fallthrough_ip)) = self.match_forth_until_at(vm, cur_ip + 4)
            {
                self.mark_all_bytes(cur_ip, 14);
                self.operand_addrs.insert(rel_addr);
                self.live_operands.insert(rel_addr);
                self.ensure_depth(e, st, 2);
                st.load_tos(e); // b
                e.sub_r64_imm8(R13, 8);
                e.mov_r64_mem(RAX, R13, 0); // a
                e.sub_r64_imm8(R13, 8);
                st.tos_in_rbp = false;
                st.known_depth = 0;
                let loop_ip = (fallthrough_ip as i64 + rel as i64) as u64;
                e.sub_r64_r64(RAX, RBP); // SF=1 iff a < b -> EXIT!
                if let Some(&hdr_pos) = st.clean_entries.get(&loop_ip) {
                    e.jns_rel32_to(hdr_pos);
                } else if let Some(&target_native) =
                    (!st.fast_ret).then(|| self.blocks.get(&loop_ip)).flatten()
                {
                    e.jns_abs_rel32(target_native);
                } else {
                    let j_exit = e.js_rel32_placeholder();
                    self.emit_patchable_jmp(e, st, loop_ip);
                    let exit_pos = e.pos;
                    e.patch_rel32(j_exit, exit_pos);
                }
                return Some((fallthrough_ip, false));
            }
        }

        // 4. `gt if` & `gt until`: `x - # 63 >` + `if` / `until`
        if self.match_gt_at(vm, cur_ip) {
            if let Some((len, rel_addr, fallthrough_ip)) = self.match_forth_if_at(vm, cur_ip + 5) {
                self.mark_all_bytes(cur_ip, 18);
                self.operand_addrs.insert(rel_addr);
                self.live_operands.insert(rel_addr);
                self.ensure_depth(e, st, 2);
                st.load_tos(e); // rbp = b
                e.sub_r64_imm8(R13, 8);
                e.mov_r64_mem(RAX, R13, 0); // rax = a
                e.sub_r64_imm8(R13, 8);
                st.tos_in_rbp = false;
                st.known_depth = 0;
                e.sub_r64_r64(RBP, RAX); // b - a: SF=1 iff a > b (enter!)
                let skip_ip = fallthrough_ip + len as u64;
                let j_skip = e.jns_rel32_placeholder();
                st.fwd_patches.entry(skip_ip).or_default().push(j_skip);
                return Some((fallthrough_ip, false));
            }
            if let Some((rel, rel_addr, fallthrough_ip)) = self.match_forth_until_at(vm, cur_ip + 5)
            {
                self.mark_all_bytes(cur_ip, 15);
                self.operand_addrs.insert(rel_addr);
                self.live_operands.insert(rel_addr);
                self.ensure_depth(e, st, 2);
                st.load_tos(e); // b
                e.sub_r64_imm8(R13, 8);
                e.mov_r64_mem(RAX, R13, 0); // a
                e.sub_r64_imm8(R13, 8);
                st.tos_in_rbp = false;
                st.known_depth = 0;
                let loop_ip = (fallthrough_ip as i64 + rel as i64) as u64;
                e.sub_r64_r64(RBP, RAX); // SF=1 iff a > b -> EXIT!
                if let Some(&hdr_pos) = st.clean_entries.get(&loop_ip) {
                    e.jns_rel32_to(hdr_pos);
                } else if let Some(&target_native) =
                    (!st.fast_ret).then(|| self.blocks.get(&loop_ip)).flatten()
                {
                    e.jns_abs_rel32(target_native);
                } else {
                    let j_exit = e.js_rel32_placeholder();
                    self.emit_patchable_jmp(e, st, loop_ip);
                    let exit_pos = e.pos;
                    e.patch_rel32(j_exit, exit_pos);
                }
                return Some((fallthrough_ip, false));
            }
        }

        // 5. Standalone `if`: `# 0 # 1 - ^ # <len> & # 1 m j <rel>` (14 bytes)
        if let Some((len, rel_addr, fallthrough_ip)) = self.match_forth_if_at(vm, cur_ip) {
            self.mark_all_bytes(cur_ip, 13);
            self.operand_addrs.insert(rel_addr);
            self.live_operands.insert(rel_addr);
            self.ensure_depth(e, st, 1);
            if st.tos_in_rbp {
                e.mov_r64_r64(RAX, RBP);
                st.tos_in_rbp = false;
            } else {
                e.mov_r64_mem(RAX, R13, 0);
            }
            e.sub_r64_imm8(R13, 8);
            st.known_depth = 0;
            let skip_ip = fallthrough_ip + len as u64;
            e.not_r64(RAX);
            e.and_r64_imm32(RAX, len as i32);
            let j_enter = e.jz_rel32_placeholder();
            if !st.fast_ret {
                e.cmp_r64_imm32(RAX, len as i32);
                let j_skip = e.je_rel32_placeholder();
                st.fwd_patches.entry(skip_ip).or_default().push(j_skip);
                // Rare partial-mask fallback (non-boolean mask in non-fast blocks)
                e.mov_r64_imm64(RDX, rel_addr);
                e.mov_mem8_r8(RDX, 0, RAX);
                let _ = self.emit_jump_with_rel_in_rax(e, st, fallthrough_ip, false);
            } else {
                let j_skip = e.jmp_rel32_placeholder();
                st.fwd_patches.entry(skip_ip).or_default().push(j_skip);
            }
            let enter_pos = e.pos;
            e.patch_rel32(j_enter, enter_pos);
            return Some((fallthrough_ip, false));
        }

        // 6. Standalone `until`: `# 255 ^ # <rel> & # 1 m j <rel_addr>` (11 bytes)
        if let Some((rel, rel_addr, fallthrough_ip)) = self.match_forth_until_at(vm, cur_ip) {
            self.mark_all_bytes(cur_ip, 10);
            self.operand_addrs.insert(rel_addr);
            self.live_operands.insert(rel_addr);
            self.ensure_depth(e, st, 1);
            if st.tos_in_rbp {
                e.mov_r64_r64(RAX, RBP);
                st.tos_in_rbp = false;
            } else {
                e.mov_r64_mem(RAX, R13, 0);
            }
            e.sub_r64_imm8(R13, 8);
            st.known_depth = 0;
            let rel_u8 = rel as u8;
            let loop_ip = (fallthrough_ip as i64 + rel as i64) as u64;
            e.xor_r64_imm32(RAX, 255);
            e.and_r64_imm32(RAX, rel_u8 as i32);
            let j_exit = e.jz_rel32_placeholder();
            if !st.fast_ret {
                e.cmp_r64_imm32(RAX, rel_u8 as i32);
                if let Some(&hdr_pos) = st.clean_entries.get(&loop_ip) {
                    e.je_rel32_to(hdr_pos);
                } else if let Some(&target_native) = self.blocks.get(&loop_ip) {
                    e.je_abs_rel32(target_native);
                } else {
                    let j_not_full = e.jne_rel32_placeholder();
                    self.emit_patchable_jmp(e, st, loop_ip);
                    let not_full_pos = e.pos;
                    e.patch_rel32(j_not_full, not_full_pos);
                }
                // Rare partial-mask fallback (non-boolean tos, non-fast blocks): exact dynamic dispatch
                e.mov_r64_imm64(RDX, rel_addr);
                e.mov_mem8_r8(RDX, 0, RAX);
                e.movsx_r64_r8(RAX, RAX);
                let _ = self.emit_jump_with_rel_in_rax(e, st, fallthrough_ip, false);
            } else {
                self.emit_patchable_jmp(e, st, loop_ip);
            }
            let exit_pos = e.pos;
            e.patch_rel32(j_exit, exit_pos);
            return Some((fallthrough_ip, false));
        }

        None
    }

    fn ensure_depth(&self, e: &mut Emitter, st: &mut BlockState, needed: isize) {
        if st.known_depth < needed {
            let count = needed as usize;
            if count == 1 {
                e.cmp_r64_mem(R13, RBX, offset_of!(JitRuntime, dstack_empty) as i32);
                let j_uf = e.je_rel32_placeholder();
                st.cold.push(ColdStub::Underflow { j_patch: j_uf });
            } else {
                e.mov_r64_r64(RAX, R13);
                e.sub_r64_mem(RAX, RBX, offset_of!(JitRuntime, dstack_empty) as i32);
                e.cmp_r64_imm8(RAX, (count * 8) as i8);
                let j_uf = e.jb_rel32_placeholder();
                st.cold.push(ColdStub::Underflow { j_patch: j_uf });
            }
            st.known_depth = needed;
        }
    }

    /// Emit 2-slot inline-cached relative jump where signed/unsigned offset is already in `RAX`.
    /// Returns `true` if block compilation should stop here.
    fn emit_jump_with_rel_in_rax(
        &self,
        e: &mut Emitter,
        st: &mut BlockState,
        fallthrough_ip: u64,
        allow_fallthrough: bool,
    ) -> bool {
        st.has_tramp_exit = true;
        e.test_r32_r32(RAX, RAX);
        let j_zero = e.jz_rel32_placeholder();

        // Inline cache slot 1: patched on first non-zero offset taken
        let patch_site = unsafe { self.exec_buf.add(e.pos) } as u64;
        e.u8(0x3D); // cmp eax, imm32
        e.i32(0x7FFF_FFFF);
        let j_slot1 = e.je_rel32_placeholder();
        let cold_pos = e.pos;
        e.patch_rel32(j_slot1, cold_pos);

        // Cold path: EXIT_PATCH_J
        e.mov_r64_imm64(RCX, fallthrough_ip);
        e.add_r64_r64(RCX, RAX);
        e.mov_mem_r64(RBX, offset_of!(JitRuntime, exit_ip) as i32, RCX);
        e.mov_mem_r64(RBX, offset_of!(JitRuntime, patch_rel) as i32, RAX);
        e.mov_r64_imm64(RDX, patch_site);
        e.mov_mem_r64(RBX, offset_of!(JitRuntime, patch_site) as i32, RDX);
        e.mov_mem_imm32(
            RBX,
            offset_of!(JitRuntime, exit_reason) as i32,
            EXIT_PATCH_J as i32,
        );
        e.jmp_abs_rel32(self.epilogue_ptr as u64);

        let zero_pos = e.pos;
        e.patch_rel32(j_zero, zero_pos);

        if allow_fallthrough {
            false
        } else {
            self.emit_exit_continue(e, st, fallthrough_ip);
            true
        }
    }

    /// Returns `true` if block compilation should terminate after this primitive.
    fn emit_primitive(
        &mut self,
        e: &mut Emitter,
        st: &mut BlockState,
        vm: &Vm,
        id: u64,
        cur_ip: u64,
    ) -> bool {
        match id {
            PRIM_NOP => false,
            PRIM_LIT8 => {
                st.flush_tos(e);
                let imm_addr = cur_ip + 1;
                if !self.is_live_operand(imm_addr) {
                    let v = unsafe { *(imm_addr as *const u8) } as u32;
                    e.mov_r32_imm32(RBP, v);
                } else {
                    e.movzx_r64_mem8_abs(RBP, imm_addr);
                }
                e.add_r64_imm8(R13, 8);
                st.tos_in_rbp = true;
                st.known_depth += 1;
                false
            }
            PRIM_SUB => {
                self.ensure_depth(e, st, 2);
                if st.tos_in_rbp {
                    e.sub_r64_imm8(R13, 8);
                    e.mov_r64_mem(RAX, R13, 0);
                    e.sub_r64_r64(RAX, RBP);
                    e.mov_r64_r64(RBP, RAX);
                } else {
                    e.mov_r64_mem(RAX, R13, 0);
                    e.sub_r64_imm8(R13, 8);
                    e.mov_r64_mem(RBP, R13, 0);
                    e.sub_r64_r64(RBP, RAX);
                    st.tos_in_rbp = true;
                }
                st.known_depth -= 1;
                false
            }
            PRIM_XOR => {
                self.ensure_depth(e, st, 2);
                st.load_tos(e);
                e.sub_r64_imm8(R13, 8);
                e.xor_r64_mem(RBP, R13, 0);
                st.known_depth -= 1;
                false
            }
            PRIM_AND => {
                self.ensure_depth(e, st, 2);
                st.load_tos(e);
                e.sub_r64_imm8(R13, 8);
                e.and_r64_mem(RBP, R13, 0);
                st.known_depth -= 1;
                false
            }
            PRIM_SHIFT => {
                self.ensure_depth(e, st, 2);
                if st.tos_in_rbp {
                    e.mov_r64_r64(RCX, RBP);
                    st.tos_in_rbp = false;
                } else {
                    e.mov_r64_mem(RCX, R13, 0);
                }
                e.sub_r64_imm8(R13, 8);
                e.mov_r64_mem(RBP, R13, 0);
                st.tos_in_rbp = true;
                st.known_depth -= 1;

                e.test_r64_r64(RCX, RCX);
                let j_shl = e.js_rel32_placeholder();
                e.cmp_r64_imm8(RCX, 63);
                e.mov_r32_imm32(RAX, 63);
                e.cmova_r64_r64(RCX, RAX);
                e.sar_r64_cl(RBP);
                let j_done1 = e.jmp_rel32_placeholder();

                let shl_pos = e.pos;
                e.patch_rel32(j_shl, shl_pos);
                e.neg_r64(RCX);
                e.cmp_r64_imm8(RCX, 64);
                let j_zero = e.jae_rel32_placeholder();
                e.shl_r64_cl(RBP);
                let j_done2 = e.jmp_rel32_placeholder();

                let zero_pos = e.pos;
                e.patch_rel32(j_zero, zero_pos);
                e.xor_r32_r32(RBP, RBP);

                let done_pos = e.pos;
                e.patch_rel32(j_done1, done_pos);
                e.patch_rel32(j_done2, done_pos);
                false
            }
            PRIM_LOAD8 => {
                self.ensure_depth(e, st, 1);
                if st.tos_in_rbp {
                    e.mov_r64_r64(RAX, RBP);
                } else {
                    e.mov_r64_mem(RAX, R13, 0);
                }
                self.emit_ctx_load_sync(e, st, RAX);
                e.movzx_r64_mem8(RBP, RAX, 0);
                st.tos_in_rbp = true;
                false
            }
            PRIM_LOAD32 => {
                self.ensure_depth(e, st, 1);
                if st.tos_in_rbp {
                    e.mov_r64_r64(RAX, RBP);
                } else {
                    e.mov_r64_mem(RAX, R13, 0);
                }
                self.emit_ctx_load_sync(e, st, RAX);
                e.mov_r32_mem(RBP, RAX, 0);
                st.tos_in_rbp = true;
                false
            }
            PRIM_LOAD64 => {
                self.ensure_depth(e, st, 1);
                if st.tos_in_rbp {
                    e.mov_r64_r64(RAX, RBP);
                } else {
                    e.mov_r64_mem(RAX, R13, 0);
                }
                self.emit_ctx_load_sync(e, st, RAX);
                e.mov_r64_mem(RBP, RAX, 0);
                st.tos_in_rbp = true;
                false
            }
            PRIM_STORE8 => {
                self.ensure_depth(e, st, 2);
                if st.tos_in_rbp {
                    e.mov_r64_r64(RDX, RBP);
                    st.tos_in_rbp = false;
                } else {
                    e.mov_r64_mem(RDX, R13, 0);
                }
                e.mov_r64_mem(RCX, R13, -8);
                e.sub_r64_imm8(R13, 16);
                st.known_depth -= 2;
                self.emit_unified_store(e, st, RDX, 1, None, cur_ip + 1, false);
                false
            }
            PRIM_STORE32 => {
                self.ensure_depth(e, st, 2);
                if st.tos_in_rbp {
                    e.mov_r64_r64(RDX, RBP);
                    st.tos_in_rbp = false;
                } else {
                    e.mov_r64_mem(RDX, R13, 0);
                }
                e.mov_r64_mem(RCX, R13, -8);
                e.sub_r64_imm8(R13, 16);
                st.known_depth -= 2;
                self.emit_unified_store(e, st, RDX, 4, None, cur_ip + 1, false);
                false
            }
            PRIM_STORE64 => {
                self.ensure_depth(e, st, 2);
                if st.tos_in_rbp {
                    e.mov_r64_r64(RDX, RBP);
                    st.tos_in_rbp = false;
                } else {
                    e.mov_r64_mem(RDX, R13, 0);
                }
                e.mov_r64_mem(RCX, R13, -8);
                e.sub_r64_imm8(R13, 16);
                st.known_depth -= 2;
                self.emit_unified_store(e, st, RDX, 8, None, cur_ip + 1, false);
                false
            }
            PRIM_HERE => {
                st.flush_tos(e);
                e.mov_r64_imm64(RBP, cur_ip + 1);
                e.add_r64_imm8(R13, 8);
                st.tos_in_rbp = true;
                st.known_depth += 1;
                false
            }
            PRIM_CTX => {
                st.flush_tos(e);
                e.mov_mem_r64(R12, 0, R14);
                e.mov_mem_r64(R12, 8, R13);
                e.mov_r64_r64(RBP, R12);
                e.add_r64_imm8(R13, 8);
                st.tos_in_rbp = true;
                st.known_depth += 1;
                false
            }
            PRIM_MUTATE => {
                self.ensure_depth(e, st, 2);
                if st.tos_in_rbp {
                    e.mov_r64_r64(RAX, RBP);
                    st.tos_in_rbp = false;
                } else {
                    e.mov_r64_mem(RAX, R13, 0);
                }
                e.mov_r64_mem(RCX, R13, -8);
                e.sub_r64_imm8(R13, 16);
                st.known_depth -= 2;
                self.emit_mutate_body(e, st, cur_ip + 1, false);
                false
            }
            PRIM_VIRAL => {
                self.ensure_depth(e, st, 4);
                st.flush_tos(e);
                e.mov_r64_mem(RDI, R13, 0); // key
                e.mov_r64_mem(RCX, R13, -8); // len
                e.mov_r64_mem(RDX, R13, -16); // dst
                e.mov_r64_mem(RSI, R13, -24); // src
                e.sub_r64_imm8(R13, 32);
                st.known_depth -= 4;

                // Fast inline memmove path when:
                //   key == 0, len <= 16, heap_has_code == 0, dst in [heap_base, heap_base + heap_size - 16)
                //   and dst <= src (covers non-overlapping & left-shift memmove like fannkuch!)
                e.test_r64_r64(RDI, RDI);
                let j_slow1 = e.jne_rel32_placeholder();
                e.cmp_r64_imm8(RCX, 16);
                let j_slow2 = e.ja_rel32_placeholder();
                let j_slow3 = if self.rt.heap_has_code != 0 {
                    Some(e.jmp_rel32_placeholder())
                } else {
                    None
                };
                e.mov_r64_r64(RAX, RDX);
                e.sub_r64_r64(RAX, R15);
                e.cmp_r64_imm32(RAX, (self.rt.heap_size - 16) as i32);
                let j_slow4 = e.jae_rel32_placeholder();
                // Check safe for forward loop: dst <= src OR dst >= src + len
                e.cmp_r64_r64(RDX, RSI);
                let j_fwd_ok = e.jbe_rel32_placeholder();
                e.mov_r64_r64(RAX, RSI);
                e.add_r64_r64(RAX, RCX);
                e.cmp_r64_r64(RDX, RAX);
                let j_slow5 = e.jb_rel32_placeholder();

                let fwd_ok = e.pos;
                e.patch_rel32(j_fwd_ok, fwd_ok);
                e.test_r64_r64(RCX, RCX);
                let j_fast_done1 = e.jz_rel32_placeholder();
                // 8-byte fast path when len >= 8 and non-overlapping (dst + 8 <= src OR dst >= src + len)
                e.cmp_r64_imm8(RCX, 8);
                let j_byte_loop = e.jb_rel32_placeholder();
                e.lea_r64_mem(RAX, RDX, 8);
                e.cmp_r64_r64(RAX, RSI);
                let j_qword_ok = e.jbe_rel32_placeholder();
                e.mov_r64_r64(RAX, RSI);
                e.add_r64_r64(RAX, RCX);
                e.cmp_r64_r64(RDX, RAX);
                let j_byte_loop2 = e.jb_rel32_placeholder();
                let qword_ok = e.pos;
                e.patch_rel32(j_qword_ok, qword_ok);
                e.mov_r64_mem(RAX, RSI, 0);
                e.mov_mem_r64(RDX, 0, RAX);
                e.add_r64_imm8(RSI, 8);
                e.add_r64_imm8(RDX, 8);
                e.sub_r64_imm8(RCX, 8);
                let j_fast_done_q = e.jz_rel32_placeholder();

                let byte_loop_start = e.pos;
                e.patch_rel32(j_byte_loop, byte_loop_start);
                e.patch_rel32(j_byte_loop2, byte_loop_start);
                // RDI is guaranteed 0 here (key == 0), reuse as byte index!
                e.xor_r32_r32(RDI, RDI);
                let fwd_loop = e.pos;
                e.movzx_r64_sib8(RAX, RSI, RDI);
                e.mov_sib8_r8(RDX, RDI, RAX);
                e.inc_r64(RDI);
                e.cmp_r64_r64(RDI, RCX);
                let j_back = e.jb_rel32_placeholder();
                e.patch_rel32(j_back, fwd_loop);
                let j_fast_done2 = e.jmp_rel32_placeholder();

                // Slow path: C-ABI helper_viral (handles XOR, large copies, overlap, code invalidation)
                let slow_pos = e.pos;
                e.patch_rel32(j_slow1, slow_pos);
                e.patch_rel32(j_slow2, slow_pos);
                if let Some(j3) = j_slow3 {
                    e.patch_rel32(j3, slow_pos);
                }
                e.patch_rel32(j_slow4, slow_pos);
                e.patch_rel32(j_slow5, slow_pos);
                e.mov_mem_r64(R12, 0, R14);
                e.mov_mem_r64(R12, 8, R13);
                emit_spill_hw_regs(e);
                e.mov_r64_r64(R8, RDI); // 5th C-ABI arg: key
                e.mov_r64_r64(RDI, RBX); // 1st C-ABI arg: rt
                e.mov_r64_mem(RAX, RBX, offset_of!(JitRuntime, helper_viral) as i32);
                e.call_r64(RAX);
                emit_reload_hw_regs(e);
                e.mov_r64_mem(R14, R12, 0);
                e.mov_r64_mem(R13, R12, 8);
                st.known_depth = 0;
                e.test_r64_r64(RAX, RAX);
                let j_ok = e.jz_rel32_placeholder();
                self.emit_exit_invalidate(e, st, cur_ip + 1);

                let ok_pos = e.pos;
                e.patch_rel32(j_fast_done1, ok_pos);
                e.patch_rel32(j_fast_done_q, ok_pos);
                e.patch_rel32(j_fast_done2, ok_pos);
                e.patch_rel32(j_ok, ok_pos);
                false
            }
            PRIM_JUMP => {
                let rel_addr = cur_ip + 1;
                let fallthrough_ip = cur_ip + 2;
                let initial_rel = unsafe { *(rel_addr as *const i8) };
                if !self.is_live_operand(rel_addr) {
                    if initial_rel == 0 {
                        // Static j 0 -> fall straight through!
                        st.flush_tos(e);
                        st.known_depth = 0;
                        false
                    } else {
                        let target_ip = (fallthrough_ip as i64 + initial_rel as i64) as u64;
                        if vm.ctx.ivt[unsafe { *(target_ip as *const u8) } as usize] == PRIM_RET {
                            // Inline `PRIM_RET` directly instead of jumping to a 1-byte `;` block!
                            self.mark_opcode_byte(target_ip);
                            if st.fast_tos_in_rbp {
                                st.load_tos(e);
                            } else {
                                st.flush_tos(e);
                            }
                            st.known_depth = 0;
                            self.emit_ret_inline(e, st);
                        } else if initial_rel > 0 && st.fwd_patches.contains_key(&fallthrough_ip) {
                            // Forward `else` jump: keep compiling inline and let `then` patch `j_end`!
                            st.flush_tos(e);
                            st.known_depth = 0;
                            let j_end = e.jmp_rel32_placeholder();
                            st.fwd_patches.entry(target_ip).or_default().push(j_end);
                            return false;
                        } else {
                            st.flush_tos(e);
                            st.known_depth = 0;
                            self.emit_patchable_jmp(e, st, target_ip);
                        }
                        true
                    }
                } else {
                    st.flush_tos(e);
                    st.known_depth = 0;
                    e.movsx_r64_mem8_abs(RAX, rel_addr);
                    self.emit_jump_with_rel_in_rax(e, st, fallthrough_ip, initial_rel == 0)
                }
            }
            PRIM_RET => {
                if !st.fast_tos_in_rbp {
                    st.flush_tos(e);
                } else {
                    st.load_tos(e);
                }
                if st.inline_ret && st.fwd_patches.is_empty() {
                    return true;
                }
                self.emit_ret_inline(e, st);
                true
            }
            PRIM_DUP => {
                self.ensure_depth(e, st, 1);
                if st.tos_in_rbp {
                    e.mov_mem_r64(R13, 0, RBP);
                } else {
                    e.mov_r64_mem(RBP, R13, 0);
                    st.tos_in_rbp = true;
                }
                e.add_r64_imm8(R13, 8);
                // RBP still holds TOS!
                st.known_depth += 1;
                false
            }
            PRIM_SWAP => {
                self.ensure_depth(e, st, 2);
                st.load_tos(e);
                e.mov_r64_mem(RAX, R13, -8);
                e.mov_mem_r64(R13, -8, RBP);
                e.mov_r64_r64(RBP, RAX);
                false
            }
            PRIM_DROP => {
                self.ensure_depth(e, st, 1);
                st.tos_in_rbp = false;
                e.sub_r64_imm8(R13, 8);
                st.known_depth -= 1;
                false
            }
            PRIM_SYS => {
                self.ensure_depth(e, st, 1);
                if st.tos_in_rbp {
                    e.mov_r64_r64(RSI, RBP);
                    st.tos_in_rbp = false;
                } else {
                    e.mov_r64_mem(RSI, R13, 0);
                }
                e.sub_r64_imm8(R13, 8);
                e.mov_mem_r64(R12, 0, R14);
                e.mov_mem_r64(R12, 8, R13);
                emit_spill_hw_regs(e);
                e.mov_r64_r64(RDI, R12);
                e.mov_r64_r64(RDX, RBX);
                e.mov_r64_mem(RAX, RBX, offset_of!(JitRuntime, helper_sys) as i32);
                e.call_r64(RAX);
                emit_reload_hw_regs(e);
                e.mov_r64_mem(R14, R12, 0);
                e.mov_r64_mem(R13, R12, 8);
                st.known_depth = 0;
                st.has_tramp_exit = true;
                e.test_r64_r64(RAX, RAX);
                let j_cont = e.jz_rel32_placeholder();
                e.jmp_abs_rel32(self.epilogue_ptr as u64);
                let cont_pos = e.pos;
                e.patch_rel32(j_cont, cont_pos);
                false
            }
            PRIM_HOOK => {
                // ( target, op -- ) -> ctx.ivt[op & 0xFF] = target; invalidate JIT!
                self.ensure_depth(e, st, 2);
                if st.tos_in_rbp {
                    e.mov_r64_r64(RCX, RBP);
                    st.tos_in_rbp = false;
                } else {
                    e.mov_r64_mem(RCX, R13, 0);
                }
                e.mov_r64_mem(RDX, R13, -8);
                e.sub_r64_imm8(R13, 16);
                st.known_depth -= 2;
                e.and_r32_imm32(RCX, 0xFF);
                e.shl_r64_imm8(RCX, 3);
                e.lea_r64_mem(RAX, R12, 64);
                e.add_r64_r64(RAX, RCX);
                e.mov_mem_r64(RAX, 0, RDX);
                self.emit_exit_invalidate(e, st, cur_ip + 1);
                true
            }
            PRIM_REG_GET => {
                let idx_addr = cur_ip + 1;
                let idx = unsafe { *(idx_addr as *const u8) } & REG_INDEX_MASK;
                self.mark_opcode_byte(idx_addr);
                st.flush_tos(e);
                emit_reg_load_to(e, RBP, idx);
                e.add_r64_imm8(R13, 8);
                st.tos_in_rbp = true;
                st.known_depth += 1;
                false
            }
            PRIM_REG_PUT => {
                let idx_addr = cur_ip + 1;
                let idx = unsafe { *(idx_addr as *const u8) } & REG_INDEX_MASK;
                self.mark_opcode_byte(idx_addr);
                self.ensure_depth(e, st, 1);
                if st.tos_in_rbp {
                    emit_reg_store_from(e, idx, RBP);
                    st.tos_in_rbp = false;
                } else {
                    e.mov_r64_mem(RAX, R13, 0);
                    emit_reg_store_from(e, idx, RAX);
                }
                e.sub_r64_imm8(R13, 8);
                st.known_depth -= 1;
                false
            }
            PRIM_OVER => {
                self.ensure_depth(e, st, 2);
                st.flush_tos(e);
                e.mov_r64_mem(RBP, R13, -8);
                e.add_r64_imm8(R13, 8);
                st.tos_in_rbp = true;
                st.known_depth += 1;
                false
            }
            PRIM_POKE => {
                // Explicit arbitrary-address code/meta byte mutation with full SMC invalidation!
                self.ensure_depth(e, st, 2);
                if st.tos_in_rbp {
                    e.mov_r64_r64(RDX, RBP);
                    st.tos_in_rbp = false;
                } else {
                    e.mov_r64_mem(RDX, R13, 0);
                }
                e.mov_r64_mem(RCX, R13, -8);
                e.sub_r64_imm8(R13, 16);
                st.known_depth -= 2;
                e.mov_mem8_r8(RDX, 0, RCX);
                self.emit_store_invalidation_check(e, st, RDX, 1, cur_ip + 1);
                false
            }
            PRIM_TO_R => {
                self.ensure_depth(e, st, 1);
                if st.tos_in_rbp {
                    e.mov_r64_r64(RAX, RBP);
                    st.tos_in_rbp = false;
                } else {
                    e.mov_r64_mem(RAX, R13, 0);
                }
                e.sub_r64_imm8(R13, 8);
                st.known_depth -= 1;
                e.add_r64_imm8(R14, 8);
                e.mov_mem_r64(R14, 0, RAX);
                false
            }
            PRIM_FROM_R => {
                e.cmp_r64_mem(R14, R12, 16);
                let j_uf = e.jb_rel32_placeholder();
                st.cold.push(ColdStub::Underflow { j_patch: j_uf });
                st.flush_tos(e);
                e.mov_r64_mem(RBP, R14, 0);
                e.sub_r64_imm8(R14, 8);
                e.add_r64_imm8(R13, 8);
                st.tos_in_rbp = true;
                st.known_depth += 1;
                false
            }
            PRIM_VEC => {
                // ( a, b, dst, len, op -- ) -> pure data SIMD/GEMM helper (zero SMC guards!)
                self.ensure_depth(e, st, 5);
                if st.tos_in_rbp {
                    e.mov_r64_r64(RAX, RBP); // op
                    st.tos_in_rbp = false;
                } else {
                    e.mov_r64_mem(RAX, R13, 0);
                }
                e.mov_r64_mem(RCX, R13, -8); // len (4th C-ABI arg)
                e.mov_r64_mem(RDX, R13, -16); // dst (3rd C-ABI arg)
                e.mov_r64_mem(RSI, R13, -24); // b   (2nd C-ABI arg)
                e.mov_r64_mem(RDI, R13, -32); // a   (1st C-ABI arg)
                e.sub_r64_imm8(R13, 40);
                st.known_depth = (st.known_depth - 5).max(0);
                emit_spill_hw_regs(e);
                e.mov_r64_r64(R8, RAX); // op (5th C-ABI arg)
                e.mov_r64_mem(RAX, RBX, offset_of!(JitRuntime, helper_vec) as i32);
                e.call_r64(RAX);
                emit_reload_hw_regs(e);
                false
            }
            PRIM_MUL => {
                self.ensure_depth(e, st, 2);
                st.load_tos(e);
                e.sub_r64_imm8(R13, 8);
                e.imul_r64_mem(RBP, R13, 0);
                st.known_depth -= 1;
                false
            }
            PRIM_UDIVMOD => {
                self.ensure_depth(e, st, 2);
                if st.tos_in_rbp {
                    e.mov_r64_r64(RCX, RBP);
                } else {
                    e.mov_r64_mem(RCX, R13, 0);
                }
                e.mov_r64_mem(RAX, R13, -8);
                e.test_r64_r64(RCX, RCX);
                let j_zero = e.jz_rel32_placeholder();
                e.xor_r32_r32(RDX, RDX);
                e.div_r64(RCX);
                let j_done = e.jmp_rel32_placeholder();

                let zero_pos = e.pos;
                e.patch_rel32(j_zero, zero_pos);
                e.mov_r64_r64(RDX, RAX);
                e.xor_r32_r32(RAX, RAX);

                let done_pos = e.pos;
                e.patch_rel32(j_done, done_pos);
                e.mov_mem_r64(R13, -8, RAX);
                e.mov_r64_r64(RBP, RDX);
                st.tos_in_rbp = true;
                false
            }
            _ => false,
        }
    }

    fn emit_mutate_body(&self, e: &mut Emitter, st: &mut BlockState, next_ip: u64, _unused: bool) {
        e.mov_r64_imm64(RDX, next_ip);
        e.add_r64_r64(RDX, RAX);
        e.mov_mem8_r8(RDX, 0, RCX);
        self.emit_store_invalidation_check(e, st, RDX, 1, next_ip);
    }

    /// Compact inline range guard (~32 bytes instead of ~350 bytes of inline `bt` loops!).
    /// Calls out-of-line `jit_helper_check_store` ONLY if `addr` falls in code_arena, ivt, or
    /// heap when `heap_has_code != 0`.
    fn emit_store_invalidation_check(
        &self,
        e: &mut Emitter,
        st: &mut BlockState,
        addr_reg: u8,
        width: usize,
        next_ip: u64,
    ) {
        // 1. Is addr in code_arena?
        e.mov_r64_r64(RAX, addr_reg);
        e.sub_r64_mem(RAX, RBX, offset_of!(JitRuntime, code_arena_base) as i32);
        e.cmp_r64_mem(RAX, RBX, offset_of!(JitRuntime, code_arena_size) as i32);
        let j_check1 = e.jb_rel32_placeholder();

        // 2. Is addr in ctx.ivt?
        e.mov_r64_r64(RAX, addr_reg);
        e.sub_r64_mem(RAX, RBX, offset_of!(JitRuntime, ivt_start) as i32);
        e.cmp_r64_imm32(RAX, 256 * 8);
        let j_check2 = e.jb_rel32_placeholder();

        // 3. Does heap contain JITted code?
        e.cmp_mem_imm8(RBX, offset_of!(JitRuntime, heap_has_code) as i32, 0);
        let j_done = e.je_rel32_placeholder();

        // Cold path: call `jit_helper_check_store(rt, addr, width)`
        let check_pos = e.pos;
        e.patch_rel32(j_check1, check_pos);
        e.patch_rel32(j_check2, check_pos);
        emit_spill_hw_regs(e);
        e.mov_r64_r64(RDI, RBX);
        e.mov_r64_r64(RSI, addr_reg);
        e.mov_r32_imm32(RDX, width as u32);
        e.mov_r64_mem(RAX, RBX, offset_of!(JitRuntime, helper_check_store) as i32);
        e.call_r64(RAX);
        emit_reload_hw_regs(e);
        e.test_r64_r64(RAX, RAX);
        let j_ok = e.jz_rel32_placeholder();
        // Record mutated address (helper already wrote exit_write_addr) and invalidate!
        self.emit_exit_invalidate(e, st, next_ip);

        let done_pos = e.pos;
        e.patch_rel32(j_done, done_pos);
        e.patch_rel32(j_ok, done_pos);
    }

    fn emit_pop_check(&self, e: &mut Emitter, count: usize) {
        if count == 1 {
            e.cmp_r64_mem(R13, RBX, offset_of!(JitRuntime, dstack_empty) as i32);
            let j_ok = e.jne_rel32_placeholder();
            e.mov_mem_imm32(
                RBX,
                offset_of!(JitRuntime, exit_reason) as i32,
                EXIT_UNDERFLOW as i32,
            );
            e.jmp_abs_rel32(self.epilogue_ptr as u64);
            let ok_pos = e.pos;
            e.patch_rel32(j_ok, ok_pos);
        } else {
            e.mov_r64_r64(RAX, R13);
            e.sub_r64_mem(RAX, RBX, offset_of!(JitRuntime, dstack_empty) as i32);
            e.cmp_r64_imm8(RAX, (count * 8) as i8);
            let j_ok = e.jae_rel32_placeholder();
            e.mov_mem_imm32(
                RBX,
                offset_of!(JitRuntime, exit_reason) as i32,
                EXIT_UNDERFLOW as i32,
            );
            e.jmp_abs_rel32(self.epilogue_ptr as u64);
            let ok_pos = e.pos;
            e.patch_rel32(j_ok, ok_pos);
        }
    }

    fn emit_exit_continue(&self, e: &mut Emitter, st: &mut BlockState, next_ip: u64) {
        st.has_tramp_exit = true;
        e.mov_r64_imm64(RAX, next_ip);
        e.mov_mem_r64(RBX, offset_of!(JitRuntime, exit_ip) as i32, RAX);
        e.mov_mem_imm32(
            RBX,
            offset_of!(JitRuntime, exit_reason) as i32,
            EXIT_CONTINUE as i32,
        );
        e.jmp_abs_rel32(self.epilogue_ptr as u64);
    }

    fn emit_exit_invalidate(&self, e: &mut Emitter, st: &mut BlockState, next_ip: u64) {
        st.has_tramp_exit = true;
        e.mov_r64_imm64(RAX, next_ip);
        e.mov_mem_r64(RBX, offset_of!(JitRuntime, exit_ip) as i32, RAX);
        e.mov_mem_imm32(
            RBX,
            offset_of!(JitRuntime, exit_reason) as i32,
            EXIT_INVALIDATE as i32,
        );
        e.jmp_abs_rel32(self.epilogue_ptr as u64);
    }
    pub fn print_profile_report(
        &self,
        code_base: u64,
        symbols: &[(usize, String)],
        dump_top_n: usize,
    ) {
        let total_samples: u64 = self.prof_samples.iter().sum();
        eprintln!("\n==================== VARIANT JIT PROFILE ====================");
        eprintln!(
            "compilations={}  hot_loops={}  invalidations={}  live_operands={}",
            self.compilations,
            self.hot_loops_compiled,
            self.invalidations,
            self.live_operands.len()
        );
        eprintln!(
            "exits: continue(ret_miss)={}  patch_j={}  patch_static={}  viral_slow={}  sys={}",
            self.exit_continue_count,
            self.exit_patch_j_count,
            self.exit_patch_static_count,
            self.rt.viral_slow_calls,
            self.rt.sys_calls
        );
        eprintln!("total_samples={} (~50us interval)\n", total_samples);

        // Collect all slots with either samples > 0 or hits > 0
        struct Row {
            samples: u64,
            hits: u64,
            kind: &'static str,
            native_size: usize,
            native_ptr: u64,
            name: String,
        }
        let mut rows: Vec<Row> = Vec::new();
        for s in 0..self.prof_blocks.len() {
            let samples = self.prof_samples[s];
            let hits = unsafe { *self.prof_hits.add(s) };
            if samples == 0 && hits == 0 {
                continue;
            }
            let (kind, name, native_size, native_ptr) = match s as u32 {
                SLOT_RUNTIME => ("RUNTIME", "[jit_runtime / compiler]".to_string(), 0, 0),
                SLOT_HELPER_VIRAL => ("HELPER", "[helper_viral]".to_string(), 0, 0),
                SLOT_HELPER_SYS => ("HELPER", "[helper_sys]".to_string(), 0, 0),
                _ => {
                    let info = &self.prof_blocks[s];
                    let kind = if info.is_hot_loop { "HOTLOOP" } else { "BLOCK" };
                    let label = resolve_symbol(info.guest_ip, code_base, symbols);
                    (kind, label, info.native_size, info.native_ptr)
                }
            };
            rows.push(Row {
                samples,
                hits,
                kind,
                native_size,
                native_ptr,
                name,
            });
        }

        rows.sort_by(|a, b| b.samples.cmp(&a.samples).then(b.hits.cmp(&a.hits)));
        eprintln!(
            "{:>6}  {:>8}  {:>12}  {:>7}  {:>6}  {}",
            "CPU%", "Samples", "Hits", "Kind", "Bytes", "Block / Symbol"
        );
        eprintln!("{}", "-".repeat(78));
        let denom = total_samples.max(1) as f64;
        for r in rows.iter().take(20) {
            let pct = (r.samples as f64) * 100.0 / denom;
            eprintln!(
                "{:>5.1}%  {:>8}  {:>12}  {:>7}  {:>6}  {}",
                pct, r.samples, r.hits, r.kind, r.native_size, r.name
            );
        }

        if dump_top_n > 0 {
            let mut dumped = 0;
            for r in &rows {
                if dumped >= dump_top_n {
                    break;
                }
                if r.native_ptr == 0 || r.native_size == 0 {
                    continue;
                }
                dumped += 1;
                let pct = (r.samples as f64) * 100.0 / denom;
                eprintln!(
                    "\n--- Disassembly #{}: {} ({:.1}%, {} hits, {} bytes @ 0x{:x}) ---",
                    dumped, r.name, pct, r.hits, r.native_size, r.native_ptr
                );
                let code_slice =
                    unsafe { std::slice::from_raw_parts(r.native_ptr as *const u8, r.native_size) };
                dump_disasm_x86(code_slice, r.native_ptr);
            }
        }
        eprintln!("=============================================================\n");
    }
}

fn resolve_symbol(guest_ip: u64, code_base: u64, symbols: &[(usize, String)]) -> String {
    if guest_ip < code_base {
        return format!("0x{:x}", guest_ip);
    }
    let off = (guest_ip - code_base) as usize;
    let mut best: Option<(usize, &str)> = None;
    for (soff, sname) in symbols {
        if *soff <= off {
            best = Some((*soff, sname.as_str()));
        } else {
            break;
        }
    }
    match best {
        Some((soff, sname)) if soff == off => format!("{} (+0x{:x})", sname, off),
        Some((soff, sname)) => format!("{}+0x{:x} (off 0x{:x})", sname, off - soff, off),
        None => format!("code+0x{:x}", off),
    }
}

fn dump_disasm_x86(bytes: &[u8], base_addr: u64) {
    let tmp = std::env::temp_dir().join(format!("variant_jit_dump_{}.bin", std::process::id()));
    if std::fs::write(&tmp, bytes).is_ok() {
        let out = std::process::Command::new("objdump")
            .args([
                "-D",
                "-b",
                "binary",
                "-m",
                "i386:x86-64",
                "-M",
                "intel",
                "--adjust-vma",
                &format!("0x{:x}", base_addr),
            ])
            .arg(&tmp)
            .output();
        let _ = std::fs::remove_file(&tmp);
        if let Ok(o) = out {
            if o.status.success() {
                let s = String::from_utf8_lossy(&o.stdout);
                for line in s.lines().skip(7) {
                    eprintln!("  {}", line);
                }
                return;
            }
        }
    }
    // Fallback hex dump if objdump unavailable
    for chunk in bytes.chunks(16) {
        let hex: Vec<String> = chunk.iter().map(|b| format!("{:02x}", b)).collect();
        eprintln!("  {}", hex.join(" "));
    }
}

impl Drop for JitEngine {
    fn drop(&mut self) {
        free_rw(self.exec_buf, self.exec_cap);
        free_rw(self.rt.code_bitmap, self.code_bitmap_bytes);
        free_rw(self.rt.heap_bitmap, self.heap_bitmap_bytes);
        free_rw(
            self.prof_hits as *mut u8,
            MAX_PROF_SLOTS * std::mem::size_of::<u64>(),
        );
    }
}

// --- C-ABI Helpers Called by JIT Code ---

extern "C" fn jit_helper_check_store(rt: *mut JitRuntime, addr: u64, width: u64) -> u64 {
    let rt_ref = unsafe { &mut *rt };
    let end = addr.saturating_add(width);

    // 1. Check IVT overlap
    if addr < rt_ref.ivt_end && end > rt_ref.ivt_start {
        rt_ref.exit_write_addr = addr;
        return 1;
    }
    // 2. Check code_arena bitmap
    let code_end = rt_ref.code_arena_base + rt_ref.code_arena_size;
    if addr < code_end && end > rt_ref.code_arena_base {
        let lo = (addr.max(rt_ref.code_arena_base) - rt_ref.code_arena_base) as usize;
        let hi = (end.min(code_end) - rt_ref.code_arena_base) as usize;
        for off in lo..hi {
            let b = unsafe { *rt_ref.code_bitmap.add(off >> 3) };
            if (b & (1u8 << (off & 7))) != 0 {
                rt_ref.exit_write_addr = rt_ref.code_arena_base + off as u64;
                return 1;
            }
        }
    }
    // 3. Check heap_base bitmap (only if heap has compiled code)
    if rt_ref.heap_has_code != 0 {
        let heap_end = rt_ref.heap_base + rt_ref.heap_size;
        if addr < heap_end && end > rt_ref.heap_base {
            let lo = (addr.max(rt_ref.heap_base) - rt_ref.heap_base) as usize;
            let hi = (end.min(heap_end) - rt_ref.heap_base) as usize;
            for off in lo..hi {
                let b = unsafe { *rt_ref.heap_bitmap.add(off >> 3) };
                if (b & (1u8 << (off & 7))) != 0 {
                    rt_ref.exit_write_addr = rt_ref.heap_base + off as u64;
                    return 1;
                }
            }
        }
    }
    0
}

extern "C" fn jit_helper_vec(a: u64, b: u64, dst: u64, len: u64, op: u64) {
    unsafe {
        exec_vec_op(a, b, dst, len, op);
    }
}

#[inline(always)]
fn is_inline_avx2_vec_op(op: u64) -> bool {
    matches!(
        op,
        VEC_F64_ADD
            | VEC_F64_MUL
            | VEC_F64_AXPY
            | VEC_F64_DOT
            | VEC_F64_SCALE
            | VEC_F64_RELU
            | VEC_F32_AXPY
            | VEC_F32_DOT
            | VEC_F32_ADD
            | VEC_F32_MUL
            | VEC_F32_SCALE
            | VEC_F32_RELU
            | VEC_F64_SUM
            | VEC_F64_MAX
            | VEC_F32_SUM
            | VEC_F32_MAX
    )
}

/// Emit direct inline 4x-unrolled AVX2+FMA x86-64 code for `V` across `f64` (`0..=5`, `18..=19`)
/// and `f32` (`7..=8`, `12..=15`, `20..=21`) modes:
/// Inputs: `RAX = a`, `RSI = b`, `RDX = dst`, `RCX = len` (element count).
/// Preserves `RBP`, `RBX`, `R8..R15` (zero C-ABI call and zero GPR spills for `len < 65_536`;
/// dispatches to multi-threaded `jit_helper_vec` when `check_mt && len >= 65_536`).
fn emit_inline_vec_avx2(e: &mut Emitter, op: u64, check_mt: bool) {
    let j_mt = if check_mt {
        e.cmp_r64_imm32(RCX, 65_536);
        Some(e.jae_rel32_placeholder())
    } else {
        None
    };
    match op {
        VEC_F64_ADD | VEC_F64_MUL => {
            let is_add = op == VEC_F64_ADD;
            e.cmp_r64_imm8(RCX, 16);
            let j_t4 = e.jb_rel32_placeholder();
            while e.pos % 16 != 0 {
                e.u8(0x90);
            }
            let l16 = e.pos;
            for u in 0..4 {
                let d = (u * 32) as i32;
                let y = u as u8;
                e.vmovupd_ymm_mem(y, RAX, d);
                if is_add {
                    e.vaddpd_ymm_mem(y, y, RSI, d);
                } else {
                    e.vmulpd_ymm_mem(y, y, RSI, d);
                }
                e.vmovupd_mem_ymm(RDX, d, y);
            }
            e.add_r64_imm32(RAX, 128);
            e.add_r64_imm32(RSI, 128);
            e.add_r64_imm32(RDX, 128);
            e.sub_r64_imm8(RCX, 16);
            e.cmp_r64_imm8(RCX, 16);
            e.jae_rel32_to(l16);

            let t4_pos = e.pos;
            e.patch_rel32(j_t4, t4_pos);
            e.cmp_r64_imm8(RCX, 4);
            let j_t1 = e.jb_rel32_placeholder();
            let l4 = e.pos;
            e.vmovupd_ymm_mem(0, RAX, 0);
            if is_add {
                e.vaddpd_ymm_mem(0, 0, RSI, 0);
            } else {
                e.vmulpd_ymm_mem(0, 0, RSI, 0);
            }
            e.vmovupd_mem_ymm(RDX, 0, 0);
            e.add_r64_imm8(RAX, 32);
            e.add_r64_imm8(RSI, 32);
            e.add_r64_imm8(RDX, 32);
            e.sub_r64_imm8(RCX, 4);
            e.cmp_r64_imm8(RCX, 4);
            e.jae_rel32_to(l4);

            let t1_pos = e.pos;
            e.patch_rel32(j_t1, t1_pos);
            e.test_r64_r64(RCX, RCX);
            let j_done = e.jz_rel32_placeholder();
            let l1 = e.pos;
            e.vmovsd_xmm_mem(0, RAX, 0);
            if is_add {
                e.vaddsd_xmm_mem(0, 0, RSI, 0);
            } else {
                e.vmulsd_xmm_mem(0, 0, RSI, 0);
            }
            e.vmovsd_mem_xmm(RDX, 0, 0);
            e.add_r64_imm8(RAX, 8);
            e.add_r64_imm8(RSI, 8);
            e.add_r64_imm8(RDX, 8);
            e.sub_r64_imm8(RCX, 1);
            let j_back = e.jne_rel32_placeholder();
            e.patch_rel32(j_back, l1);

            let done_pos = e.pos;
            e.patch_rel32(j_done, done_pos);
            e.vzeroupper();
        }
        VEC_F64_AXPY => {
            // dst[i] += (*a) * b[i]
            e.vbroadcastsd_ymm_mem(0, RAX, 0);
            e.cmp_r64_imm8(RCX, 16);
            let j_t4 = e.jb_rel32_placeholder();
            while e.pos % 16 != 0 {
                e.u8(0x90);
            }
            let l16 = e.pos;
            for u in 0..4 {
                let d = (u * 32) as i32;
                let y = (u + 1) as u8;
                e.vmovupd_ymm_mem(y, RDX, d);
                e.vfmadd231pd_ymm_mem(y, 0, RSI, d);
                e.vmovupd_mem_ymm(RDX, d, y);
            }
            e.add_r64_imm32(RSI, 128);
            e.add_r64_imm32(RDX, 128);
            e.sub_r64_imm8(RCX, 16);
            e.cmp_r64_imm8(RCX, 16);
            e.jae_rel32_to(l16);

            let t4_pos = e.pos;
            e.patch_rel32(j_t4, t4_pos);
            e.cmp_r64_imm8(RCX, 4);
            let j_t1 = e.jb_rel32_placeholder();
            let l4 = e.pos;
            e.vmovupd_ymm_mem(1, RDX, 0);
            e.vfmadd231pd_ymm_mem(1, 0, RSI, 0);
            e.vmovupd_mem_ymm(RDX, 0, 1);
            e.add_r64_imm8(RSI, 32);
            e.add_r64_imm8(RDX, 32);
            e.sub_r64_imm8(RCX, 4);
            e.cmp_r64_imm8(RCX, 4);
            e.jae_rel32_to(l4);

            let t1_pos = e.pos;
            e.patch_rel32(j_t1, t1_pos);
            e.test_r64_r64(RCX, RCX);
            let j_done = e.jz_rel32_placeholder();
            let l1 = e.pos;
            e.vmovsd_xmm_mem(1, RDX, 0);
            e.vfmadd231sd_xmm_mem(1, 0, RSI, 0);
            e.vmovsd_mem_xmm(RDX, 0, 1);
            e.add_r64_imm8(RSI, 8);
            e.add_r64_imm8(RDX, 8);
            e.sub_r64_imm8(RCX, 1);
            let j_back = e.jne_rel32_placeholder();
            e.patch_rel32(j_back, l1);

            let done_pos = e.pos;
            e.patch_rel32(j_done, done_pos);
            e.vzeroupper();
        }
        VEC_F64_DOT => {
            // *dst = sum_{i=0..len-1} a[i] * b[i] (4 independent YMM accumulators!)
            e.vxorpd_ymm(0, 0, 0);
            e.vxorpd_ymm(1, 1, 1);
            e.vxorpd_ymm(2, 2, 2);
            e.vxorpd_ymm(3, 3, 3);
            e.cmp_r64_imm8(RCX, 16);
            let j_t4 = e.jb_rel32_placeholder();
            while e.pos % 16 != 0 {
                e.u8(0x90);
            }
            let l16 = e.pos;
            for u in 0..4 {
                let d = (u * 32) as i32;
                let acc = u as u8;
                let tmp = (u + 4) as u8;
                e.vmovupd_ymm_mem(tmp, RAX, d);
                e.vfmadd231pd_ymm_mem(acc, tmp, RSI, d);
            }
            e.add_r64_imm32(RAX, 128);
            e.add_r64_imm32(RSI, 128);
            e.sub_r64_imm8(RCX, 16);
            e.cmp_r64_imm8(RCX, 16);
            e.jae_rel32_to(l16);

            let t4_pos = e.pos;
            e.patch_rel32(j_t4, t4_pos);
            e.vaddpd_ymm(0, 0, 1);
            e.vaddpd_ymm(2, 2, 3);
            e.vaddpd_ymm(0, 0, 2);

            e.cmp_r64_imm8(RCX, 4);
            let j_hsum = e.jb_rel32_placeholder();
            let l4 = e.pos;
            e.vmovupd_ymm_mem(4, RAX, 0);
            e.vfmadd231pd_ymm_mem(0, 4, RSI, 0);
            e.add_r64_imm8(RAX, 32);
            e.add_r64_imm8(RSI, 32);
            e.sub_r64_imm8(RCX, 4);
            e.cmp_r64_imm8(RCX, 4);
            e.jae_rel32_to(l4);

            let hsum_pos = e.pos;
            e.patch_rel32(j_hsum, hsum_pos);
            e.vextractf128_xmm_ymm(1, 0, 1);
            e.vaddpd_xmm(0, 0, 1);
            e.vhaddpd_xmm(0, 0, 0);

            e.test_r64_r64(RCX, RCX);
            let j_done = e.jz_rel32_placeholder();
            let l1 = e.pos;
            e.vmovsd_xmm_mem(1, RAX, 0);
            e.vfmadd231sd_xmm_mem(0, 1, RSI, 0);
            e.add_r64_imm8(RAX, 8);
            e.add_r64_imm8(RSI, 8);
            e.sub_r64_imm8(RCX, 1);
            let j_back = e.jne_rel32_placeholder();
            e.patch_rel32(j_back, l1);

            let done_pos = e.pos;
            e.patch_rel32(j_done, done_pos);
            e.vmovsd_mem_xmm(RDX, 0, 0);
            e.vzeroupper();
        }
        VEC_F64_SCALE => {
            // dst[i] = (*a) * b[i]
            e.vbroadcastsd_ymm_mem(0, RAX, 0);
            e.cmp_r64_imm8(RCX, 16);
            let j_t4 = e.jb_rel32_placeholder();
            while e.pos % 16 != 0 {
                e.u8(0x90);
            }
            let l16 = e.pos;
            for u in 0..4 {
                let d = (u * 32) as i32;
                let y = (u + 1) as u8;
                e.vmulpd_ymm_mem(y, 0, RSI, d);
                e.vmovupd_mem_ymm(RDX, d, y);
            }
            e.add_r64_imm32(RSI, 128);
            e.add_r64_imm32(RDX, 128);
            e.sub_r64_imm8(RCX, 16);
            e.cmp_r64_imm8(RCX, 16);
            e.jae_rel32_to(l16);

            let t4_pos = e.pos;
            e.patch_rel32(j_t4, t4_pos);
            e.cmp_r64_imm8(RCX, 4);
            let j_t1 = e.jb_rel32_placeholder();
            let l4 = e.pos;
            e.vmulpd_ymm_mem(1, 0, RSI, 0);
            e.vmovupd_mem_ymm(RDX, 0, 1);
            e.add_r64_imm8(RSI, 32);
            e.add_r64_imm8(RDX, 32);
            e.sub_r64_imm8(RCX, 4);
            e.cmp_r64_imm8(RCX, 4);
            e.jae_rel32_to(l4);

            let t1_pos = e.pos;
            e.patch_rel32(j_t1, t1_pos);
            e.test_r64_r64(RCX, RCX);
            let j_done = e.jz_rel32_placeholder();
            let l1 = e.pos;
            e.vmulsd_xmm_mem(1, 0, RSI, 0);
            e.vmovsd_mem_xmm(RDX, 0, 1);
            e.add_r64_imm8(RSI, 8);
            e.add_r64_imm8(RDX, 8);
            e.sub_r64_imm8(RCX, 1);
            let j_back = e.jne_rel32_placeholder();
            e.patch_rel32(j_back, l1);

            let done_pos = e.pos;
            e.patch_rel32(j_done, done_pos);
            e.vzeroupper();
        }
        VEC_F64_RELU => {
            // dst[i] = max(0.0, a[i])
            e.vxorpd_ymm(0, 0, 0);
            e.cmp_r64_imm8(RCX, 16);
            let j_t4 = e.jb_rel32_placeholder();
            while e.pos % 16 != 0 {
                e.u8(0x90);
            }
            let l16 = e.pos;
            for u in 0..4 {
                let d = (u * 32) as i32;
                let y = (u + 1) as u8;
                e.vmaxpd_ymm_mem(y, 0, RAX, d);
                e.vmovupd_mem_ymm(RDX, d, y);
            }
            e.add_r64_imm32(RAX, 128);
            e.add_r64_imm32(RDX, 128);
            e.sub_r64_imm8(RCX, 16);
            e.cmp_r64_imm8(RCX, 16);
            e.jae_rel32_to(l16);

            let t4_pos = e.pos;
            e.patch_rel32(j_t4, t4_pos);
            e.cmp_r64_imm8(RCX, 4);
            let j_t1 = e.jb_rel32_placeholder();
            let l4 = e.pos;
            e.vmaxpd_ymm_mem(1, 0, RAX, 0);
            e.vmovupd_mem_ymm(RDX, 0, 1);
            e.add_r64_imm8(RAX, 32);
            e.add_r64_imm8(RDX, 32);
            e.sub_r64_imm8(RCX, 4);
            e.cmp_r64_imm8(RCX, 4);
            e.jae_rel32_to(l4);

            let t1_pos = e.pos;
            e.patch_rel32(j_t1, t1_pos);
            e.test_r64_r64(RCX, RCX);
            let j_done = e.jz_rel32_placeholder();
            let l1 = e.pos;
            e.vmaxsd_xmm_mem(1, 0, RAX, 0);
            e.vmovsd_mem_xmm(RDX, 0, 1);
            e.add_r64_imm8(RAX, 8);
            e.add_r64_imm8(RDX, 8);
            e.sub_r64_imm8(RCX, 1);
            let j_back = e.jne_rel32_placeholder();
            e.patch_rel32(j_back, l1);

            let done_pos = e.pos;
            e.patch_rel32(j_done, done_pos);
            e.vzeroupper();
        }
        VEC_F32_ADD | VEC_F32_MUL => {
            let is_add = op == VEC_F32_ADD;
            e.cmp_r64_imm8(RCX, 32);
            let j_t8 = e.jb_rel32_placeholder();
            while e.pos % 16 != 0 {
                e.u8(0x90);
            }
            let l32 = e.pos;
            for u in 0..4 {
                let d = (u * 32) as i32;
                let y = u as u8;
                e.vmovups_ymm_mem(y, RAX, d);
                if is_add {
                    e.vaddps_ymm_mem(y, y, RSI, d);
                } else {
                    e.vmulps_ymm_mem(y, y, RSI, d);
                }
                e.vmovups_mem_ymm(RDX, d, y);
            }
            e.add_r64_imm32(RAX, 128);
            e.add_r64_imm32(RSI, 128);
            e.add_r64_imm32(RDX, 128);
            e.sub_r64_imm8(RCX, 32);
            e.cmp_r64_imm8(RCX, 32);
            e.jae_rel32_to(l32);

            let t8_pos = e.pos;
            e.patch_rel32(j_t8, t8_pos);
            e.cmp_r64_imm8(RCX, 8);
            let j_t1 = e.jb_rel32_placeholder();
            let l8 = e.pos;
            e.vmovups_ymm_mem(0, RAX, 0);
            if is_add {
                e.vaddps_ymm_mem(0, 0, RSI, 0);
            } else {
                e.vmulps_ymm_mem(0, 0, RSI, 0);
            }
            e.vmovups_mem_ymm(RDX, 0, 0);
            e.add_r64_imm8(RAX, 32);
            e.add_r64_imm8(RSI, 32);
            e.add_r64_imm8(RDX, 32);
            e.sub_r64_imm8(RCX, 8);
            e.cmp_r64_imm8(RCX, 8);
            e.jae_rel32_to(l8);

            let t1_pos = e.pos;
            e.patch_rel32(j_t1, t1_pos);
            e.test_r64_r64(RCX, RCX);
            let j_done = e.jz_rel32_placeholder();
            let l1 = e.pos;
            e.vmovss_xmm_mem(0, RAX, 0);
            if is_add {
                e.vaddss_xmm_mem(0, 0, RSI, 0);
            } else {
                e.vmulss_xmm_mem(0, 0, RSI, 0);
            }
            e.vmovss_mem_xmm(RDX, 0, 0);
            e.add_r64_imm8(RAX, 4);
            e.add_r64_imm8(RSI, 4);
            e.add_r64_imm8(RDX, 4);
            e.sub_r64_imm8(RCX, 1);
            let j_back = e.jne_rel32_placeholder();
            e.patch_rel32(j_back, l1);

            let done_pos = e.pos;
            e.patch_rel32(j_done, done_pos);
            e.vzeroupper();
        }
        VEC_F32_AXPY => {
            // dst[i] += (*a) * b[i] (f32)
            e.vbroadcastss_ymm_mem(0, RAX, 0);
            e.cmp_r64_imm8(RCX, 32);
            let j_t8 = e.jb_rel32_placeholder();
            while e.pos % 16 != 0 {
                e.u8(0x90);
            }
            let l32 = e.pos;
            for u in 0..4 {
                let d = (u * 32) as i32;
                let y = (u + 1) as u8;
                e.vmovups_ymm_mem(y, RDX, d);
                e.vfmadd231ps_ymm_mem(y, 0, RSI, d);
                e.vmovups_mem_ymm(RDX, d, y);
            }
            e.add_r64_imm32(RSI, 128);
            e.add_r64_imm32(RDX, 128);
            e.sub_r64_imm8(RCX, 32);
            e.cmp_r64_imm8(RCX, 32);
            e.jae_rel32_to(l32);

            let t8_pos = e.pos;
            e.patch_rel32(j_t8, t8_pos);
            e.cmp_r64_imm8(RCX, 8);
            let j_t1 = e.jb_rel32_placeholder();
            let l8 = e.pos;
            e.vmovups_ymm_mem(1, RDX, 0);
            e.vfmadd231ps_ymm_mem(1, 0, RSI, 0);
            e.vmovups_mem_ymm(RDX, 0, 1);
            e.add_r64_imm8(RSI, 32);
            e.add_r64_imm8(RDX, 32);
            e.sub_r64_imm8(RCX, 8);
            e.cmp_r64_imm8(RCX, 8);
            e.jae_rel32_to(l8);

            let t1_pos = e.pos;
            e.patch_rel32(j_t1, t1_pos);
            e.test_r64_r64(RCX, RCX);
            let j_done = e.jz_rel32_placeholder();
            let l1 = e.pos;
            e.vmovss_xmm_mem(1, RDX, 0);
            e.vfmadd231ss_xmm_mem(1, 0, RSI, 0);
            e.vmovss_mem_xmm(RDX, 0, 1);
            e.add_r64_imm8(RSI, 4);
            e.add_r64_imm8(RDX, 4);
            e.sub_r64_imm8(RCX, 1);
            let j_back = e.jne_rel32_placeholder();
            e.patch_rel32(j_back, l1);

            let done_pos = e.pos;
            e.patch_rel32(j_done, done_pos);
            e.vzeroupper();
        }
        VEC_F32_DOT => {
            // *dst = sum_{i=0..len-1} a[i] * b[i] (f32, 4 independent YMM accumulators = 32 floats/iter)
            e.vxorps_ymm(0, 0, 0);
            e.vxorps_ymm(1, 1, 1);
            e.vxorps_ymm(2, 2, 2);
            e.vxorps_ymm(3, 3, 3);
            e.cmp_r64_imm8(RCX, 32);
            let j_t8 = e.jb_rel32_placeholder();
            while e.pos % 16 != 0 {
                e.u8(0x90);
            }
            let l32 = e.pos;
            for u in 0..4 {
                let d = (u * 32) as i32;
                let acc = u as u8;
                let tmp = (u + 4) as u8;
                e.vmovups_ymm_mem(tmp, RAX, d);
                e.vfmadd231ps_ymm_mem(acc, tmp, RSI, d);
            }
            e.add_r64_imm32(RAX, 128);
            e.add_r64_imm32(RSI, 128);
            e.sub_r64_imm8(RCX, 32);
            e.cmp_r64_imm8(RCX, 32);
            e.jae_rel32_to(l32);

            let t8_pos = e.pos;
            e.patch_rel32(j_t8, t8_pos);
            e.vaddps_ymm(0, 0, 1);
            e.vaddps_ymm(2, 2, 3);
            e.vaddps_ymm(0, 0, 2);

            e.cmp_r64_imm8(RCX, 8);
            let j_hsum = e.jb_rel32_placeholder();
            let l8 = e.pos;
            e.vmovups_ymm_mem(4, RAX, 0);
            e.vfmadd231ps_ymm_mem(0, 4, RSI, 0);
            e.add_r64_imm8(RAX, 32);
            e.add_r64_imm8(RSI, 32);
            e.sub_r64_imm8(RCX, 8);
            e.cmp_r64_imm8(RCX, 8);
            e.jae_rel32_to(l8);

            let hsum_pos = e.pos;
            e.patch_rel32(j_hsum, hsum_pos);
            e.vextractf128_xmm_ymm(1, 0, 1);
            e.vaddps_xmm(0, 0, 1);
            e.vhaddps_xmm(0, 0, 0);
            e.vhaddps_xmm(0, 0, 0);

            e.test_r64_r64(RCX, RCX);
            let j_done = e.jz_rel32_placeholder();
            let l1 = e.pos;
            e.vmovss_xmm_mem(1, RAX, 0);
            e.vfmadd231ss_xmm_mem(0, 1, RSI, 0);
            e.add_r64_imm8(RAX, 4);
            e.add_r64_imm8(RSI, 4);
            e.sub_r64_imm8(RCX, 1);
            let j_back = e.jne_rel32_placeholder();
            e.patch_rel32(j_back, l1);

            let done_pos = e.pos;
            e.patch_rel32(j_done, done_pos);
            e.vmovss_mem_xmm(RDX, 0, 0);
            e.vzeroupper();
        }
        VEC_F32_SCALE => {
            // dst[i] = (*a) * b[i] (f32)
            e.vbroadcastss_ymm_mem(0, RAX, 0);
            e.cmp_r64_imm8(RCX, 32);
            let j_t8 = e.jb_rel32_placeholder();
            while e.pos % 16 != 0 {
                e.u8(0x90);
            }
            let l32 = e.pos;
            for u in 0..4 {
                let d = (u * 32) as i32;
                let y = (u + 1) as u8;
                e.vmulps_ymm_mem(y, 0, RSI, d);
                e.vmovups_mem_ymm(RDX, d, y);
            }
            e.add_r64_imm32(RSI, 128);
            e.add_r64_imm32(RDX, 128);
            e.sub_r64_imm8(RCX, 32);
            e.cmp_r64_imm8(RCX, 32);
            e.jae_rel32_to(l32);

            let t8_pos = e.pos;
            e.patch_rel32(j_t8, t8_pos);
            e.cmp_r64_imm8(RCX, 8);
            let j_t1 = e.jb_rel32_placeholder();
            let l8 = e.pos;
            e.vmulps_ymm_mem(1, 0, RSI, 0);
            e.vmovups_mem_ymm(RDX, 0, 1);
            e.add_r64_imm8(RSI, 32);
            e.add_r64_imm8(RDX, 32);
            e.sub_r64_imm8(RCX, 8);
            e.cmp_r64_imm8(RCX, 8);
            e.jae_rel32_to(l8);

            let t1_pos = e.pos;
            e.patch_rel32(j_t1, t1_pos);
            e.test_r64_r64(RCX, RCX);
            let j_done = e.jz_rel32_placeholder();
            let l1 = e.pos;
            e.vmulss_xmm_mem(1, 0, RSI, 0);
            e.vmovss_mem_xmm(RDX, 0, 1);
            e.add_r64_imm8(RSI, 4);
            e.add_r64_imm8(RDX, 4);
            e.sub_r64_imm8(RCX, 1);
            let j_back = e.jne_rel32_placeholder();
            e.patch_rel32(j_back, l1);

            let done_pos = e.pos;
            e.patch_rel32(j_done, done_pos);
            e.vzeroupper();
        }
        VEC_F32_RELU => {
            // dst[i] = max(0.0f32, a[i])
            e.vxorps_ymm(0, 0, 0);
            e.cmp_r64_imm8(RCX, 32);
            let j_t8 = e.jb_rel32_placeholder();
            while e.pos % 16 != 0 {
                e.u8(0x90);
            }
            let l32 = e.pos;
            for u in 0..4 {
                let d = (u * 32) as i32;
                let y = (u + 1) as u8;
                e.vmaxps_ymm_mem(y, 0, RAX, d);
                e.vmovups_mem_ymm(RDX, d, y);
            }
            e.add_r64_imm32(RAX, 128);
            e.add_r64_imm32(RDX, 128);
            e.sub_r64_imm8(RCX, 32);
            e.cmp_r64_imm8(RCX, 32);
            e.jae_rel32_to(l32);

            let t8_pos = e.pos;
            e.patch_rel32(j_t8, t8_pos);
            e.cmp_r64_imm8(RCX, 8);
            let j_t1 = e.jb_rel32_placeholder();
            let l8 = e.pos;
            e.vmaxps_ymm_mem(1, 0, RAX, 0);
            e.vmovups_mem_ymm(RDX, 0, 1);
            e.add_r64_imm8(RAX, 32);
            e.add_r64_imm8(RDX, 32);
            e.sub_r64_imm8(RCX, 8);
            e.cmp_r64_imm8(RCX, 8);
            e.jae_rel32_to(l8);

            let t1_pos = e.pos;
            e.patch_rel32(j_t1, t1_pos);
            e.test_r64_r64(RCX, RCX);
            let j_done = e.jz_rel32_placeholder();
            let l1 = e.pos;
            e.vmaxss_xmm_mem(1, 0, RAX, 0);
            e.vmovss_mem_xmm(RDX, 0, 1);
            e.add_r64_imm8(RAX, 4);
            e.add_r64_imm8(RDX, 4);
            e.sub_r64_imm8(RCX, 1);
            let j_back = e.jne_rel32_placeholder();
            e.patch_rel32(j_back, l1);

            let done_pos = e.pos;
            e.patch_rel32(j_done, done_pos);
            e.vzeroupper();
        }
        VEC_F64_SUM => {
            // *dst = sum_{i=0..len-1} a[i] (f64)
            e.vxorpd_ymm(0, 0, 0);
            e.vxorpd_ymm(1, 1, 1);
            e.vxorpd_ymm(2, 2, 2);
            e.vxorpd_ymm(3, 3, 3);
            e.cmp_r64_imm8(RCX, 16);
            let j_t4 = e.jb_rel32_placeholder();
            while e.pos % 16 != 0 {
                e.u8(0x90);
            }
            let l16 = e.pos;
            for u in 0..4 {
                let d = (u * 32) as i32;
                let acc = u as u8;
                e.vaddpd_ymm_mem(acc, acc, RAX, d);
            }
            e.add_r64_imm32(RAX, 128);
            e.sub_r64_imm8(RCX, 16);
            e.cmp_r64_imm8(RCX, 16);
            e.jae_rel32_to(l16);

            let t4_pos = e.pos;
            e.patch_rel32(j_t4, t4_pos);
            e.vaddpd_ymm(0, 0, 1);
            e.vaddpd_ymm(2, 2, 3);
            e.vaddpd_ymm(0, 0, 2);

            e.cmp_r64_imm8(RCX, 4);
            let j_hsum = e.jb_rel32_placeholder();
            let l4 = e.pos;
            e.vaddpd_ymm_mem(0, 0, RAX, 0);
            e.add_r64_imm8(RAX, 32);
            e.sub_r64_imm8(RCX, 4);
            e.cmp_r64_imm8(RCX, 4);
            e.jae_rel32_to(l4);

            let hsum_pos = e.pos;
            e.patch_rel32(j_hsum, hsum_pos);
            e.vextractf128_xmm_ymm(1, 0, 1);
            e.vaddpd_xmm(0, 0, 1);
            e.vhaddpd_xmm(0, 0, 0);

            e.test_r64_r64(RCX, RCX);
            let j_done = e.jz_rel32_placeholder();
            let l1 = e.pos;
            e.vaddsd_xmm_mem(0, 0, RAX, 0);
            e.add_r64_imm8(RAX, 8);
            e.sub_r64_imm8(RCX, 1);
            let j_back = e.jne_rel32_placeholder();
            e.patch_rel32(j_back, l1);

            let done_pos = e.pos;
            e.patch_rel32(j_done, done_pos);
            e.vmovsd_mem_xmm(RDX, 0, 0);
            e.vzeroupper();
        }
        VEC_F64_MAX => {
            // *dst = max_{i=0..len-1} a[i] (-inf when len == 0)
            e.mov_r64_imm64(RSI, f64::NEG_INFINITY.to_bits());
            e.vmovq_xmm_r64(0, RSI);
            e.vbroadcastsd_ymm_xmm(0, 0);
            e.vbroadcastsd_ymm_xmm(1, 0);
            e.vbroadcastsd_ymm_xmm(2, 0);
            e.vbroadcastsd_ymm_xmm(3, 0);
            e.cmp_r64_imm8(RCX, 16);
            let j_t4 = e.jb_rel32_placeholder();
            while e.pos % 16 != 0 {
                e.u8(0x90);
            }
            let l16 = e.pos;
            for u in 0..4 {
                let d = (u * 32) as i32;
                let acc = u as u8;
                e.vmaxpd_ymm_mem(acc, acc, RAX, d);
            }
            e.add_r64_imm32(RAX, 128);
            e.sub_r64_imm8(RCX, 16);
            e.cmp_r64_imm8(RCX, 16);
            e.jae_rel32_to(l16);

            let t4_pos = e.pos;
            e.patch_rel32(j_t4, t4_pos);
            e.vmaxpd_ymm(0, 0, 1);
            e.vmaxpd_ymm(2, 2, 3);
            e.vmaxpd_ymm(0, 0, 2);

            e.cmp_r64_imm8(RCX, 4);
            let j_hmax = e.jb_rel32_placeholder();
            let l4 = e.pos;
            e.vmaxpd_ymm_mem(0, 0, RAX, 0);
            e.add_r64_imm8(RAX, 32);
            e.sub_r64_imm8(RCX, 4);
            e.cmp_r64_imm8(RCX, 4);
            e.jae_rel32_to(l4);

            let hmax_pos = e.pos;
            e.patch_rel32(j_hmax, hmax_pos);
            e.vextractf128_xmm_ymm(1, 0, 1);
            e.vmaxpd_xmm(0, 0, 1);
            e.vunpckhpd_xmm(1, 0, 0);
            e.vmaxsd_xmm(0, 0, 1);

            e.test_r64_r64(RCX, RCX);
            let j_done = e.jz_rel32_placeholder();
            let l1 = e.pos;
            e.vmaxsd_xmm_mem(0, 0, RAX, 0);
            e.add_r64_imm8(RAX, 8);
            e.sub_r64_imm8(RCX, 1);
            let j_back = e.jne_rel32_placeholder();
            e.patch_rel32(j_back, l1);

            let done_pos = e.pos;
            e.patch_rel32(j_done, done_pos);
            e.vmovsd_mem_xmm(RDX, 0, 0);
            e.vzeroupper();
        }
        VEC_F32_SUM => {
            // *dst = sum_{i=0..len-1} a[i] (f32)
            e.vxorps_ymm(0, 0, 0);
            e.vxorps_ymm(1, 1, 1);
            e.vxorps_ymm(2, 2, 2);
            e.vxorps_ymm(3, 3, 3);
            e.cmp_r64_imm8(RCX, 32);
            let j_t8 = e.jb_rel32_placeholder();
            while e.pos % 16 != 0 {
                e.u8(0x90);
            }
            let l32 = e.pos;
            for u in 0..4 {
                let d = (u * 32) as i32;
                let acc = u as u8;
                e.vaddps_ymm_mem(acc, acc, RAX, d);
            }
            e.add_r64_imm32(RAX, 128);
            e.sub_r64_imm8(RCX, 32);
            e.cmp_r64_imm8(RCX, 32);
            e.jae_rel32_to(l32);

            let t8_pos = e.pos;
            e.patch_rel32(j_t8, t8_pos);
            e.vaddps_ymm(0, 0, 1);
            e.vaddps_ymm(2, 2, 3);
            e.vaddps_ymm(0, 0, 2);

            e.cmp_r64_imm8(RCX, 8);
            let j_hsum = e.jb_rel32_placeholder();
            let l8 = e.pos;
            e.vaddps_ymm_mem(0, 0, RAX, 0);
            e.add_r64_imm8(RAX, 32);
            e.sub_r64_imm8(RCX, 8);
            e.cmp_r64_imm8(RCX, 8);
            e.jae_rel32_to(l8);

            let hsum_pos = e.pos;
            e.patch_rel32(j_hsum, hsum_pos);
            e.vextractf128_xmm_ymm(1, 0, 1);
            e.vaddps_xmm(0, 0, 1);
            e.vhaddps_xmm(0, 0, 0);
            e.vhaddps_xmm(0, 0, 0);

            e.test_r64_r64(RCX, RCX);
            let j_done = e.jz_rel32_placeholder();
            let l1 = e.pos;
            e.vaddss_xmm_mem(0, 0, RAX, 0);
            e.add_r64_imm8(RAX, 4);
            e.sub_r64_imm8(RCX, 1);
            let j_back = e.jne_rel32_placeholder();
            e.patch_rel32(j_back, l1);

            let done_pos = e.pos;
            e.patch_rel32(j_done, done_pos);
            e.vmovss_mem_xmm(RDX, 0, 0);
            e.vzeroupper();
        }
        VEC_F32_MAX => {
            // *dst = max_{i=0..len-1} a[i] (-inf when len == 0)
            e.mov_r32_imm32(RSI, f32::NEG_INFINITY.to_bits());
            e.vmovd_xmm_r32(0, RSI);
            e.vbroadcastss_ymm_xmm(0, 0);
            e.vbroadcastss_ymm_xmm(1, 0);
            e.vbroadcastss_ymm_xmm(2, 0);
            e.vbroadcastss_ymm_xmm(3, 0);
            e.cmp_r64_imm8(RCX, 32);
            let j_t8 = e.jb_rel32_placeholder();
            while e.pos % 16 != 0 {
                e.u8(0x90);
            }
            let l32 = e.pos;
            for u in 0..4 {
                let d = (u * 32) as i32;
                let acc = u as u8;
                e.vmaxps_ymm_mem(acc, acc, RAX, d);
            }
            e.add_r64_imm32(RAX, 128);
            e.sub_r64_imm8(RCX, 32);
            e.cmp_r64_imm8(RCX, 32);
            e.jae_rel32_to(l32);

            let t8_pos = e.pos;
            e.patch_rel32(j_t8, t8_pos);
            e.vmaxps_ymm(0, 0, 1);
            e.vmaxps_ymm(2, 2, 3);
            e.vmaxps_ymm(0, 0, 2);

            e.cmp_r64_imm8(RCX, 8);
            let j_hmax = e.jb_rel32_placeholder();
            let l8 = e.pos;
            e.vmaxps_ymm_mem(0, 0, RAX, 0);
            e.add_r64_imm8(RAX, 32);
            e.sub_r64_imm8(RCX, 8);
            e.cmp_r64_imm8(RCX, 8);
            e.jae_rel32_to(l8);

            let hmax_pos = e.pos;
            e.patch_rel32(j_hmax, hmax_pos);
            e.vextractf128_xmm_ymm(1, 0, 1);
            e.vmaxps_xmm(0, 0, 1);
            e.vshufps_xmm(1, 0, 0, 0x4E);
            e.vmaxps_xmm(0, 0, 1);
            e.vshufps_xmm(1, 0, 0, 0xB1);
            e.vmaxss_xmm(0, 0, 1);

            e.test_r64_r64(RCX, RCX);
            let j_done = e.jz_rel32_placeholder();
            let l1 = e.pos;
            e.vmaxss_xmm_mem(0, 0, RAX, 0);
            e.add_r64_imm8(RAX, 4);
            e.sub_r64_imm8(RCX, 1);
            let j_back = e.jne_rel32_placeholder();
            e.patch_rel32(j_back, l1);

            let done_pos = e.pos;
            e.patch_rel32(j_done, done_pos);
            e.vmovss_mem_xmm(RDX, 0, 0);
            e.vzeroupper();
        }
        _ => unreachable!(),
    }
    if let Some(j_to_mt) = j_mt {
        let j_skip = e.jmp_rel32_placeholder();
        let mt_pos = e.pos;
        e.patch_rel32(j_to_mt, mt_pos);
        e.mov_r64_r64(RDI, RAX);
        emit_spill_hw_regs(e);
        e.mov_r32_imm32(R8, op as u32);
        e.mov_r64_mem(RAX, RBX, offset_of!(JitRuntime, helper_vec) as i32);
        e.call_r64(RAX);
        emit_reload_hw_regs(e);
        let after_mt = e.pos;
        e.patch_rel32(j_skip, after_mt);
    }
}

/// Fused inline 4x-unrolled AVX2 `vadd` + `vrelu`: `dst[i] = max(0.0, a[i] + b[i])`.
/// Inputs: `RAX = a`, `RSI = b`, `RDX = dst`, `RCX = len`. Preserves `RBP, RBX, R8..R15`.
fn emit_inline_vec_add_relu_f64(e: &mut Emitter) {
    e.cmp_r64_imm32(RCX, 65_536);
    let j_mt = e.jae_rel32_placeholder();
    e.vxorpd_ymm(4, 4, 4);
    e.cmp_r64_imm8(RCX, 16);
    let j_t4 = e.jb_rel32_placeholder();
    while e.pos % 16 != 0 {
        e.u8(0x90);
    }
    let l16 = e.pos;
    for u in 0..4 {
        let d = (u * 32) as i32;
        let y = u as u8;
        e.vmovupd_ymm_mem(y, RAX, d);
        e.vaddpd_ymm_mem(y, y, RSI, d);
        e.vmaxpd_ymm(y, 4, y);
        e.vmovupd_mem_ymm(RDX, d, y);
    }
    e.add_r64_imm32(RAX, 128);
    e.add_r64_imm32(RSI, 128);
    e.add_r64_imm32(RDX, 128);
    e.sub_r64_imm8(RCX, 16);
    e.cmp_r64_imm8(RCX, 16);
    e.jae_rel32_to(l16);

    let t4_pos = e.pos;
    e.patch_rel32(j_t4, t4_pos);
    e.cmp_r64_imm8(RCX, 4);
    let j_t1 = e.jb_rel32_placeholder();
    let l4 = e.pos;
    e.vmovupd_ymm_mem(0, RAX, 0);
    e.vaddpd_ymm_mem(0, 0, RSI, 0);
    e.vmaxpd_ymm(0, 4, 0);
    e.vmovupd_mem_ymm(RDX, 0, 0);
    e.add_r64_imm8(RAX, 32);
    e.add_r64_imm8(RSI, 32);
    e.add_r64_imm8(RDX, 32);
    e.sub_r64_imm8(RCX, 4);
    e.cmp_r64_imm8(RCX, 4);
    e.jae_rel32_to(l4);

    let t1_pos = e.pos;
    e.patch_rel32(j_t1, t1_pos);
    e.test_r64_r64(RCX, RCX);
    let j_done = e.jz_rel32_placeholder();
    let l1 = e.pos;
    e.vmovsd_xmm_mem(0, RAX, 0);
    e.vaddsd_xmm_mem(0, 0, RSI, 0);
    e.vmaxsd_xmm(0, 4, 0);
    e.vmovsd_mem_xmm(RDX, 0, 0);
    e.add_r64_imm8(RAX, 8);
    e.add_r64_imm8(RSI, 8);
    e.add_r64_imm8(RDX, 8);
    e.sub_r64_imm8(RCX, 1);
    let j_back = e.jne_rel32_placeholder();
    e.patch_rel32(j_back, l1);

    let done_pos = e.pos;
    e.patch_rel32(j_done, done_pos);
    e.vzeroupper();
    let j_skip = e.jmp_rel32_placeholder();
    let mt_pos = e.pos;
    e.patch_rel32(j_mt, mt_pos);
    e.mov_r64_r64(RDI, RAX);
    emit_spill_hw_regs(e);
    e.mov_r32_imm32(R8, VEC_F64_ADD_RELU_FUSED as u32);
    e.mov_r64_mem(RAX, RBX, offset_of!(JitRuntime, helper_vec) as i32);
    e.call_r64(RAX);
    emit_reload_hw_regs(e);
    let after_mt = e.pos;
    e.patch_rel32(j_skip, after_mt);
}

extern "C" fn jit_helper_viral(
    rt: *mut JitRuntime,
    src: u64,
    dst: u64,
    len: u64,
    key: u64,
) -> u64 {
    let prev_slot = unsafe {
        (*rt).viral_slow_calls += 1;
        let p = (*rt).current_slot;
        (*rt).current_slot = SLOT_HELPER_VIRAL as u64;
        p
    };
    let len_u = len as usize;
    unsafe {
        viral_copy_xor(src as *const u8, dst as *mut u8, len_u, key as u8);
    }
    let res = (|| -> u64 {
        if len_u == 0 {
            return 0;
        }
        let rt_ref = unsafe { &*rt };
        let dst_end = dst.saturating_add(len);

        if dst < rt_ref.ivt_end && dst_end > rt_ref.ivt_start {
            return 1;
        }
        let code_end = rt_ref.code_arena_base + rt_ref.code_arena_size;
        if dst < code_end && dst_end > rt_ref.code_arena_base {
            let lo = (dst.max(rt_ref.code_arena_base) - rt_ref.code_arena_base) as usize;
            let hi = (dst_end.min(code_end) - rt_ref.code_arena_base) as usize;
            for off in lo..hi {
                let b = unsafe { *rt_ref.code_bitmap.add(off >> 3) };
                if (b & (1u8 << (off & 7))) != 0 {
                    return 1;
                }
            }
        }
        let heap_end = rt_ref.heap_base + rt_ref.heap_size;
        if dst < heap_end && dst_end > rt_ref.heap_base {
            let lo = (dst.max(rt_ref.heap_base) - rt_ref.heap_base) as usize;
            let hi = (dst_end.min(heap_end) - rt_ref.heap_base) as usize;
            for off in lo..hi {
                let b = unsafe { *rt_ref.heap_bitmap.add(off >> 3) };
                if (b & (1u8 << (off & 7))) != 0 {
                    return 1;
                }
            }
        }
        0
    })();
    unsafe {
        (*rt).current_slot = prev_slot;
    }
    res
}

extern "C" fn jit_helper_sys(ctx_ptr: *mut VmCtx, id: u64, rt: *mut JitRuntime) -> u64 {
    let prev_slot = unsafe {
        (*rt).sys_calls += 1;
        let p = (*rt).current_slot;
        (*rt).current_slot = SLOT_HELPER_SYS as u64;
        p
    };
    let dstack_empty = unsafe { (*rt).dstack_empty } as *mut u64;
    let mut underflow = false;
    let outcome = unsafe {
        dispatch_trap(
            id,
            || {
                let sp = (*ctx_ptr).sp;
                if sp == dstack_empty {
                    underflow = true;
                    return 0;
                }
                let val = *sp;
                (*ctx_ptr).sp = sp.sub(1);
                val
            },
            |v| {
                let sp = (*ctx_ptr).sp.add(1);
                (*ctx_ptr).sp = sp;
                *sp = v;
            },
        )
    };
    unsafe {
        (*rt).current_slot = prev_slot;
    }
    if underflow {
        unsafe {
            (*rt).exit_reason = EXIT_UNDERFLOW;
        }
        return 1;
    }
    match outcome {
        TrapOutcome::Continue => 0,
        TrapOutcome::Exit(code) => {
            unsafe {
                (*rt).exit_code = code as i64;
                (*rt).exit_reason = EXIT_EXITED;
            }
            1
        }
    }
}

// --- Minimal x86-64 Machine Code Emitter ---

struct Emitter {
    buf: *mut u8,
    cap: usize,
    pos: usize,
}

#[allow(dead_code)]
impl Emitter {
    fn new(buf: *mut u8, cap: usize, pos: usize) -> Self {
        Self { buf, cap, pos }
    }

    #[inline(always)]
    fn u8(&mut self, b: u8) {
        assert!(self.pos < self.cap, "JIT exec buffer overflow");
        unsafe {
            *self.buf.add(self.pos) = b;
        }
        self.pos += 1;
    }

    #[inline(always)]
    fn i32(&mut self, v: i32) {
        for b in v.to_le_bytes() {
            self.u8(b);
        }
    }

    #[inline(always)]
    fn u32(&mut self, v: u32) {
        for b in v.to_le_bytes() {
            self.u8(b);
        }
    }

    #[inline(always)]
    fn u64(&mut self, v: u64) {
        for b in v.to_le_bytes() {
            self.u8(b);
        }
    }

    fn rex(&mut self, w: bool, r: u8, x: u8, b: u8) {
        let mut v = 0x40u8;
        if w {
            v |= 0x08;
        }
        if r >= 8 {
            v |= 0x04;
        }
        if x >= 8 {
            v |= 0x02;
        }
        if b >= 8 {
            v |= 0x01;
        }
        if v != 0x40 {
            self.u8(v);
        }
    }

    fn emit_modrm_disp(&mut self, reg: u8, base: u8, disp: i32) {
        let r = reg & 7;
        let b = base & 7;
        if disp == 0 && b != 5 {
            self.u8((r << 3) | b);
            if b == 4 {
                self.u8(0x24);
            }
        } else if (-128..=127).contains(&disp) {
            self.u8(0x40 | (r << 3) | b);
            if b == 4 {
                self.u8(0x24);
            }
            self.u8(disp as i8 as u8);
        } else {
            self.u8(0x80 | (r << 3) | b);
            if b == 4 {
                self.u8(0x24);
            }
            self.i32(disp);
        }
    }

    fn push(&mut self, r: u8) {
        if r >= 8 {
            self.u8(0x41);
        }
        self.u8(0x50 | (r & 7));
    }

    fn pop(&mut self, r: u8) {
        if r >= 8 {
            self.u8(0x41);
        }
        self.u8(0x58 | (r & 7));
    }

    fn ret(&mut self) {
        self.u8(0xC3);
    }

    fn ret_imm16(&mut self, imm: u16) {
        self.u8(0xC2);
        for b in imm.to_le_bytes() {
            self.u8(b);
        }
    }

    fn mov_r64_r64(&mut self, dst: u8, src: u8) {
        if dst == src {
            return;
        }
        self.rex(true, src, 0, dst);
        self.u8(0x89);
        self.u8(0xC0 | ((src & 7) << 3) | (dst & 7));
    }

    fn mov_r64_imm64(&mut self, dst: u8, imm: u64) {
        self.rex(true, 0, 0, dst);
        self.u8(0xB8 | (dst & 7));
        self.u64(imm);
    }

    fn mov_r32_imm32(&mut self, dst: u8, imm: u32) {
        if dst >= 8 {
            self.u8(0x41);
        }
        self.u8(0xB8 | (dst & 7));
        self.u32(imm);
    }

    fn mov_r32_mem(&mut self, dst: u8, base: u8, disp: i32) {
        self.rex(false, dst, 0, base);
        self.u8(0x8B);
        self.emit_modrm_disp(dst, base, disp);
    }

    fn mov_r64_mem(&mut self, dst: u8, base: u8, disp: i32) {
        self.rex(true, dst, 0, base);
        self.u8(0x8B);
        self.emit_modrm_disp(dst, base, disp);
    }

    fn lea_r64_mem(&mut self, dst: u8, base: u8, disp: i32) {
        self.rex(true, dst, 0, base);
        self.u8(0x8D);
        self.emit_modrm_disp(dst, base, disp);
    }

    fn add_mem_imm8(&mut self, base: u8, disp: i32, imm: i8) {
        self.rex(true, 0, 0, base);
        self.u8(0x83);
        self.emit_modrm_disp(0, base, disp);
        self.u8(imm as u8);
    }

    fn sub_mem_imm8(&mut self, base: u8, disp: i32, imm: i8) {
        self.rex(true, 0, 0, base);
        self.u8(0x83);
        self.emit_modrm_disp(5, base, disp);
        self.u8(imm as u8);
    }

    fn mov_mem32_r32(&mut self, base: u8, disp: i32, src: u8) {
        self.rex(false, src, 0, base);
        self.u8(0x89);
        self.emit_modrm_disp(src, base, disp);
    }

    fn mov_mem_r64(&mut self, base: u8, disp: i32, src: u8) {
        self.rex(true, src, 0, base);
        self.u8(0x89);
        self.emit_modrm_disp(src, base, disp);
    }

    fn mov_mem_imm32(&mut self, base: u8, disp: i32, imm: i32) {
        self.rex(true, 0, 0, base);
        self.u8(0xC7);
        self.emit_modrm_disp(0, base, disp);
        self.i32(imm);
    }

    fn mov_mem8_r8(&mut self, base: u8, disp: i32, src: u8) {
        if src >= 4 || base >= 8 {
            let v = 0x40 | (if src >= 8 { 4 } else { 0 }) | (if base >= 8 { 1 } else { 0 });
            self.u8(v);
        }
        self.u8(0x88);
        self.emit_modrm_disp(src, base, disp);
    }

    fn mov_mem8_imm8(&mut self, base: u8, disp: i32, imm: u8) {
        if base >= 8 {
            self.u8(0x41);
        }
        self.u8(0xC6);
        self.emit_modrm_disp(0, base, disp);
        self.u8(imm);
    }

    fn movzx_r64_r8(&mut self, dst: u8, src: u8) {
        // REX.W always emitted so spl/bpl/sil/dil/r8b..r15b encode properly!
        self.rex(true, dst, 0, src);
        self.u8(0x0F);
        self.u8(0xB6);
        self.u8(0xC0 | ((dst & 7) << 3) | (src & 7));
    }

    fn movzx_r64_mem8(&mut self, dst: u8, base: u8, disp: i32) {
        self.rex(false, dst, 0, base);
        self.u8(0x0F);
        self.u8(0xB6);
        self.emit_modrm_disp(dst, base, disp);
    }

    fn movzx_r64_mem8_abs(&mut self, dst: u8, abs_addr: u64) {
        self.mov_r64_imm64(dst, abs_addr);
        self.movzx_r64_mem8(dst, dst, 0);
    }

    fn movsx_r64_mem8_abs(&mut self, dst: u8, abs_addr: u64) {
        self.mov_r64_imm64(dst, abs_addr);
        self.rex(true, dst, 0, dst);
        self.u8(0x0F);
        self.u8(0xBE);
        self.emit_modrm_disp(dst, dst, 0);
    }

    fn movsx_r64_r8(&mut self, dst: u8, src: u8) {
        self.rex(true, dst, 0, src);
        self.u8(0x0F);
        self.u8(0xBE);
        self.u8(0xC0 | ((dst & 7) << 3) | (src & 7));
    }

    fn add_r64_imm8(&mut self, dst: u8, imm: i8) {
        self.rex(true, 0, 0, dst);
        self.u8(0x83);
        self.u8(0xC0 | (dst & 7));
        self.u8(imm as u8);
    }

    fn add_r64_imm32(&mut self, dst: u8, imm: i32) {
        if (-128..=127).contains(&imm) {
            self.add_r64_imm8(dst, imm as i8);
        } else {
            self.rex(true, 0, 0, dst);
            self.u8(0x81);
            self.u8(0xC0 | (dst & 7));
            self.i32(imm);
        }
    }

    fn sub_r64_imm8(&mut self, dst: u8, imm: i8) {
        self.rex(true, 0, 0, dst);
        self.u8(0x83);
        self.u8(0xE8 | (dst & 7));
        self.u8(imm as u8);
    }

    fn sub_r64_imm32(&mut self, dst: u8, imm: i32) {
        if (-128..=127).contains(&imm) {
            self.sub_r64_imm8(dst, imm as i8);
        } else {
            self.rex(true, 0, 0, dst);
            self.u8(0x81);
            self.u8(0xE8 | (dst & 7));
            self.i32(imm);
        }
    }

    fn xor_r64_imm32(&mut self, dst: u8, imm: i32) {
        if (-128..=127).contains(&imm) {
            self.rex(true, 0, 0, dst);
            self.u8(0x83);
            self.u8(0xF0 | (dst & 7));
            self.u8(imm as i8 as u8);
        } else {
            self.rex(true, 0, 0, dst);
            self.u8(0x81);
            self.u8(0xF0 | (dst & 7));
            self.i32(imm);
        }
    }

    fn and_r64_imm32(&mut self, dst: u8, imm: i32) {
        if (-128..=127).contains(&imm) {
            self.rex(true, 0, 0, dst);
            self.u8(0x83);
            self.u8(0xE0 | (dst & 7));
            self.u8(imm as i8 as u8);
        } else {
            self.rex(true, 0, 0, dst);
            self.u8(0x81);
            self.u8(0xE0 | (dst & 7));
            self.i32(imm);
        }
    }

    fn sar_r64_imm8(&mut self, dst: u8, imm: u8) {
        self.rex(true, 0, 0, dst);
        self.u8(0xC1);
        self.u8(0xF8 | (dst & 7));
        self.u8(imm);
    }

    fn add_r64_r64(&mut self, dst: u8, src: u8) {
        self.rex(true, src, 0, dst);
        self.u8(0x01);
        self.u8(0xC0 | ((src & 7) << 3) | (dst & 7));
    }

    fn add_r64_mem(&mut self, dst: u8, base: u8, disp: i32) {
        self.rex(true, dst, 0, base);
        self.u8(0x03);
        self.emit_modrm_disp(dst, base, disp);
    }

    fn sub_r64_r64(&mut self, dst: u8, src: u8) {
        self.rex(true, src, 0, dst);
        self.u8(0x29);
        self.u8(0xC0 | ((src & 7) << 3) | (dst & 7));
    }

    fn sub_r64_mem(&mut self, dst: u8, base: u8, disp: i32) {
        self.rex(true, dst, 0, base);
        self.u8(0x2B);
        self.emit_modrm_disp(dst, base, disp);
    }

    fn xor_r64_r64(&mut self, dst: u8, src: u8) {
        self.rex(true, src, 0, dst);
        self.u8(0x31);
        self.u8(0xC0 | ((src & 7) << 3) | (dst & 7));
    }

    fn xor_r32_r32(&mut self, dst: u8, src: u8) {
        self.rex(false, src, 0, dst);
        self.u8(0x31);
        self.u8(0xC0 | ((src & 7) << 3) | (dst & 7));
    }

    fn xor_r64_mem(&mut self, dst: u8, base: u8, disp: i32) {
        self.rex(true, dst, 0, base);
        self.u8(0x33);
        self.emit_modrm_disp(dst, base, disp);
    }

    fn and_r64_r64(&mut self, dst: u8, src: u8) {
        self.rex(true, src, 0, dst);
        self.u8(0x21);
        self.u8(0xC0 | ((src & 7) << 3) | (dst & 7));
    }

    fn and_r64_mem(&mut self, dst: u8, base: u8, disp: i32) {
        self.rex(true, dst, 0, base);
        self.u8(0x23);
        self.emit_modrm_disp(dst, base, disp);
    }

    fn imul_r64_mem(&mut self, dst: u8, base: u8, disp: i32) {
        self.rex(true, dst, 0, base);
        self.u8(0x0F);
        self.u8(0xAF);
        self.emit_modrm_disp(dst, base, disp);
    }

    fn div_r64(&mut self, src: u8) {
        self.rex(true, 0, 0, src);
        self.u8(0xF7);
        self.u8(0xF0 | (src & 7));
    }

    fn and_r32_imm32(&mut self, dst: u8, imm: u32) {
        if dst >= 8 {
            self.u8(0x41);
        }
        self.u8(0x81);
        self.u8(0xE0 | (dst & 7));
        self.u32(imm);
    }

    fn shl_r64_imm8(&mut self, dst: u8, imm: u8) {
        self.rex(true, 0, 0, dst);
        self.u8(0xC1);
        self.u8(0xE0 | (dst & 7));
        self.u8(imm);
    }

    fn sar_r64_cl(&mut self, dst: u8) {
        self.rex(true, 0, 0, dst);
        self.u8(0xD3);
        self.u8(0xF8 | (dst & 7));
    }

    fn shl_r64_cl(&mut self, dst: u8) {
        self.rex(true, 0, 0, dst);
        self.u8(0xD3);
        self.u8(0xE0 | (dst & 7));
    }

    fn lea_r64_sib(&mut self, dst: u8, base: u8, index: u8, scale_log2: u8) {
        debug_assert!(base != RBP && base != R13 && index != RSP && scale_log2 <= 3);
        self.rex(true, dst, index, base);
        self.u8(0x8D);
        self.u8(((dst & 7) << 3) | 4);
        self.u8((scale_log2 << 6) | ((index & 7) << 3) | (base & 7));
    }

    fn mov_sib8_imm8(&mut self, base: u8, index: u8, scale_log2: u8, imm: u8) {
        debug_assert!(index != RSP && scale_log2 <= 3);
        self.rex(false, 0, index, base);
        self.u8(0xC6);
        let sib = (scale_log2 << 6) | ((index & 7) << 3) | (base & 7);
        if base == RBP || base == R13 {
            self.u8(0x44);
            self.u8(sib);
            self.u8(0x00);
        } else {
            self.u8(0x04);
            self.u8(sib);
        }
        self.u8(imm);
    }

    fn neg_r64(&mut self, dst: u8) {
        self.rex(true, 0, 0, dst);
        self.u8(0xF7);
        self.u8(0xD8 | (dst & 7));
    }

    fn not_r64(&mut self, dst: u8) {
        self.rex(true, 0, 0, dst);
        self.u8(0xF7);
        self.u8(0xD0 | (dst & 7));
    }

    fn inc_r64(&mut self, dst: u8) {
        self.rex(true, 0, 0, dst);
        self.u8(0xFF);
        self.u8(0xC0 | (dst & 7));
    }

    fn dec_r64(&mut self, dst: u8) {
        self.rex(true, 0, 0, dst);
        self.u8(0xFF);
        self.u8(0xC8 | (dst & 7));
    }

    fn inc_mem_r64(&mut self, base: u8) {
        self.rex(true, 0, 0, base);
        self.u8(0xFF);
        self.emit_modrm_disp(0, base, 0);
    }

    fn cmp_r64_r64(&mut self, a: u8, b: u8) {
        self.rex(true, b, 0, a);
        self.u8(0x39);
        self.u8(0xC0 | ((b & 7) << 3) | (a & 7));
    }

    fn movzx_r64_sib8(&mut self, dst: u8, base: u8, index: u8) {
        debug_assert!(base != RBP && base != R13);
        self.rex(false, dst, index, base);
        self.u8(0x0F);
        self.u8(0xB6);
        self.u8(((dst & 7) << 3) | 4);
        self.u8(((index & 7) << 3) | (base & 7));
    }

    fn mov_sib8_r8(&mut self, base: u8, index: u8, src: u8) {
        debug_assert!(base != RBP && base != R13);
        let mut rex = 0x40u8;
        if src >= 8 { rex |= 4; }
        if index >= 8 { rex |= 2; }
        if base >= 8 { rex |= 1; }
        if rex != 0x40 || src >= 4 {
            self.u8(rex);
        }
        self.u8(0x88);
        self.u8(((src & 7) << 3) | 4);
        self.u8(((index & 7) << 3) | (base & 7));
    }

    fn test_r64_r64(&mut self, a: u8, b: u8) {
        self.rex(true, b, 0, a);
        self.u8(0x85);
        self.u8(0xC0 | ((b & 7) << 3) | (a & 7));
    }

    fn test_r32_r32(&mut self, a: u8, b: u8) {
        self.rex(false, b, 0, a);
        self.u8(0x85);
        self.u8(0xC0 | ((b & 7) << 3) | (a & 7));
    }

    fn cmp_r64_imm8(&mut self, r: u8, imm: i8) {
        self.rex(true, 0, 0, r);
        self.u8(0x83);
        self.u8(0xF8 | (r & 7));
        self.u8(imm as u8);
    }

    fn cmp_r64_imm32(&mut self, r: u8, imm: i32) {
        self.rex(true, 0, 0, r);
        self.u8(0x81);
        self.u8(0xF8 | (r & 7));
        self.i32(imm);
    }

    fn cmp_r64_mem(&mut self, r: u8, base: u8, disp: i32) {
        self.rex(true, r, 0, base);
        self.u8(0x3B);
        self.emit_modrm_disp(r, base, disp);
    }

    fn cmp_mem_imm8(&mut self, base: u8, disp: i32, imm: u8) {
        if base >= 8 {
            self.u8(0x41);
        }
        self.u8(0x80);
        self.emit_modrm_disp(7, base, disp);
        self.u8(imm);
    }

    fn cmova_r64_r64(&mut self, dst: u8, src: u8) {
        self.rex(true, dst, 0, src);
        self.u8(0x0F);
        self.u8(0x47);
        self.u8(0xC0 | ((dst & 7) << 3) | (src & 7));
    }

    fn bt_mem_r64(&mut self, base: u8, bit_reg: u8) {
        self.rex(true, bit_reg, 0, base);
        self.u8(0x0F);
        self.u8(0xA3);
        self.emit_modrm_disp(bit_reg, base, 0);
    }

    fn jmp_r64(&mut self, r: u8) {
        if r >= 8 {
            self.u8(0x41);
        }
        self.u8(0xFF);
        self.u8(0xE0 | (r & 7));
    }

    fn call_r64(&mut self, r: u8) {
        if r >= 8 {
            self.u8(0x41);
        }
        self.u8(0xFF);
        self.u8(0xD0 | (r & 7));
    }

    fn jmp_abs_rel32(&mut self, target_addr: u64) {
        let next_rip = (self.buf as u64) + (self.pos as u64) + 5;
        let disp = target_addr as i64 - next_rip as i64;
        if let Ok(d32) = i32::try_from(disp) {
            self.u8(0xE9);
            self.i32(d32);
        } else {
            self.mov_r64_imm64(RAX, target_addr);
            self.jmp_r64(RAX);
        }
    }

    fn call_abs_rel32(&mut self, target_addr: u64) {
        let next_rip = (self.buf as u64) + (self.pos as u64) + 5;
        let disp = target_addr as i64 - next_rip as i64;
        if let Ok(d32) = i32::try_from(disp) {
            self.u8(0xE8);
            self.i32(d32);
        } else {
            self.mov_r64_imm64(RAX, target_addr);
            self.call_r64(RAX);
        }
    }

    fn call_rel32_placeholder(&mut self) -> usize {
        self.u8(0xE8);
        let p = self.pos;
        self.i32(0);
        p
    }

    fn jmp_rel32_placeholder(&mut self) -> usize {
        self.u8(0xE9);
        let p = self.pos;
        self.i32(0);
        p
    }

    fn call_rel32_to(&mut self, target_pos: usize) {
        self.u8(0xE8);
        let next = self.pos + 4;
        self.i32((target_pos as isize - next as isize) as i32);
    }

    fn jmp_rel32_to(&mut self, target_pos: usize) {
        self.u8(0xE9);
        let next = self.pos + 4;
        self.i32((target_pos as isize - next as isize) as i32);
    }

    fn jg_rel32_to(&mut self, target_pos: usize) {
        self.u8(0x0F);
        self.u8(0x8F);
        let next = self.pos + 4;
        self.i32((target_pos as isize - next as isize) as i32);
    }

    fn jae_rel32_to(&mut self, target_pos: usize) {
        self.u8(0x0F);
        self.u8(0x83);
        let next = self.pos + 4;
        self.i32((target_pos as isize - next as isize) as i32);
    }

    fn js_rel32_to(&mut self, target_pos: usize) {
        self.u8(0x0F);
        self.u8(0x88);
        let next = self.pos + 4;
        self.i32((target_pos as isize - next as isize) as i32);
    }

    fn jns_rel32_to(&mut self, target_pos: usize) {
        self.u8(0x0F);
        self.u8(0x89);
        let next = self.pos + 4;
        self.i32((target_pos as isize - next as isize) as i32);
    }

    fn jb_rel32_to(&mut self, target_pos: usize) {
        self.u8(0x0F);
        self.u8(0x82);
        let next = self.pos + 4;
        self.i32((target_pos as isize - next as isize) as i32);
    }

    fn je_rel32_to(&mut self, target_pos: usize) {
        self.u8(0x0F);
        self.u8(0x84);
        let next = self.pos + 4;
        self.i32((target_pos as isize - next as isize) as i32);
    }

    fn je_abs_rel32(&mut self, target_addr: u64) {
        self.u8(0x0F);
        self.u8(0x84);
        let next_rip = (self.buf as u64) + (self.pos as u64) + 4;
        self.i32((target_addr as i64 - next_rip as i64) as i32);
    }

    fn js_abs_rel32(&mut self, target_addr: u64) {
        self.u8(0x0F);
        self.u8(0x88);
        let next_rip = (self.buf as u64) + (self.pos as u64) + 4;
        self.i32((target_addr as i64 - next_rip as i64) as i32);
    }

    fn jns_abs_rel32(&mut self, target_addr: u64) {
        self.u8(0x0F);
        self.u8(0x89);
        let next_rip = (self.buf as u64) + (self.pos as u64) + 4;
        self.i32((target_addr as i64 - next_rip as i64) as i32);
    }

    fn jcc_rel32_placeholder(&mut self, cc: u8) -> usize {
        self.u8(0x0F);
        self.u8(cc);
        let p = self.pos;
        self.i32(0);
        p
    }

    fn je_rel32_placeholder(&mut self) -> usize {
        self.jcc_rel32_placeholder(0x84)
    }

    fn jz_rel32_placeholder(&mut self) -> usize {
        self.jcc_rel32_placeholder(0x84)
    }

    fn jne_rel32_placeholder(&mut self) -> usize {
        self.jcc_rel32_placeholder(0x85)
    }

    fn jc_rel32_placeholder(&mut self) -> usize {
        self.jcc_rel32_placeholder(0x82)
    }

    fn jae_rel32_placeholder(&mut self) -> usize {
        self.jcc_rel32_placeholder(0x83)
    }

    fn js_rel32_placeholder(&mut self) -> usize {
        self.jcc_rel32_placeholder(0x88)
    }

    fn jns_rel32_placeholder(&mut self) -> usize {
        self.jcc_rel32_placeholder(0x89)
    }

    fn jb_rel32_placeholder(&mut self) -> usize {
        self.jcc_rel32_placeholder(0x82)
    }

    fn jbe_rel32_placeholder(&mut self) -> usize {
        self.jcc_rel32_placeholder(0x86)
    }

    fn ja_rel32_placeholder(&mut self) -> usize {
        self.jcc_rel32_placeholder(0x87)
    }

    fn jle_rel32_placeholder(&mut self) -> usize {
        self.jcc_rel32_placeholder(0x8E)
    }

    fn jg_rel32_placeholder(&mut self) -> usize {
        self.jcc_rel32_placeholder(0x8F)
    }

    fn patch_rel32(&mut self, patch_pos: usize, target_pos: usize) {
        let disp = (target_pos as isize - (patch_pos as isize + 4)) as i32;
        unsafe {
            (self.buf.add(patch_pos) as *mut i32).write_unaligned(disp);
        }
    }

    // --- x86-64 AVX2 + FMA3 VEX instruction encoders (for inline `PRIM_VEC` / `V`) ---
    fn vex3(&mut self, mm: u8, w: bool, reg: u8, idx: u8, rm: u8, vvvv: u8, l256: bool, pp: u8) {
        self.u8(0xC4);
        let r_bit = if reg < 8 { 0x80 } else { 0 };
        let x_bit = if idx < 8 { 0x40 } else { 0 };
        let b_bit = if rm < 8 { 0x20 } else { 0 };
        self.u8(r_bit | x_bit | b_bit | (mm & 0x1F));
        let w_bit = if w { 0x80 } else { 0 };
        let v_bits = ((!vvvv) & 0x0F) << 3;
        let l_bit = if l256 { 0x04 } else { 0 };
        self.u8(w_bit | v_bits | l_bit | (pp & 0x03));
    }

    fn vzeroupper(&mut self) {
        self.u8(0xC5);
        self.u8(0xF8);
        self.u8(0x77);
    }

    fn vmovupd_ymm_mem(&mut self, dst: u8, base: u8, disp: i32) {
        self.vex3(1, false, dst, 0, base, 0, true, 1);
        self.u8(0x10);
        self.emit_modrm_disp(dst, base, disp);
    }

    fn vmovupd_mem_ymm(&mut self, base: u8, disp: i32, src: u8) {
        self.vex3(1, false, src, 0, base, 0, true, 1);
        self.u8(0x11);
        self.emit_modrm_disp(src, base, disp);
    }

    fn vmovsd_xmm_mem(&mut self, dst: u8, base: u8, disp: i32) {
        self.vex3(1, false, dst, 0, base, 0, false, 3);
        self.u8(0x10);
        self.emit_modrm_disp(dst, base, disp);
    }

    fn vmovsd_mem_xmm(&mut self, base: u8, disp: i32, src: u8) {
        self.vex3(1, false, src, 0, base, 0, false, 3);
        self.u8(0x11);
        self.emit_modrm_disp(src, base, disp);
    }

    fn vbroadcastsd_ymm_mem(&mut self, dst: u8, base: u8, disp: i32) {
        self.vex3(2, false, dst, 0, base, 0, true, 1);
        self.u8(0x19);
        self.emit_modrm_disp(dst, base, disp);
    }

    fn vxorpd_ymm(&mut self, dst: u8, a: u8, b: u8) {
        self.vex3(1, false, dst, 0, b, a, true, 1);
        self.u8(0x57);
        self.u8(0xC0 | ((dst & 7) << 3) | (b & 7));
    }

    fn vaddpd_ymm(&mut self, dst: u8, a: u8, b: u8) {
        self.vex3(1, false, dst, 0, b, a, true, 1);
        self.u8(0x58);
        self.u8(0xC0 | ((dst & 7) << 3) | (b & 7));
    }

    fn vaddpd_ymm_mem(&mut self, dst: u8, a: u8, base: u8, disp: i32) {
        self.vex3(1, false, dst, 0, base, a, true, 1);
        self.u8(0x58);
        self.emit_modrm_disp(dst, base, disp);
    }

    fn vmulpd_ymm_mem(&mut self, dst: u8, a: u8, base: u8, disp: i32) {
        self.vex3(1, false, dst, 0, base, a, true, 1);
        self.u8(0x59);
        self.emit_modrm_disp(dst, base, disp);
    }

    fn vmaxpd_ymm(&mut self, dst: u8, a: u8, b: u8) {
        self.vex3(1, false, dst, 0, b, a, true, 1);
        self.u8(0x5F);
        self.u8(0xC0 | ((dst & 7) << 3) | (b & 7));
    }

    fn vmaxpd_ymm_mem(&mut self, dst: u8, a: u8, base: u8, disp: i32) {
        self.vex3(1, false, dst, 0, base, a, true, 1);
        self.u8(0x5F);
        self.emit_modrm_disp(dst, base, disp);
    }

    fn vfmadd231pd_ymm_mem(&mut self, dst: u8, a: u8, base: u8, disp: i32) {
        self.vex3(2, true, dst, 0, base, a, true, 1);
        self.u8(0xB8);
        self.emit_modrm_disp(dst, base, disp);
    }

    fn vaddsd_xmm_mem(&mut self, dst: u8, a: u8, base: u8, disp: i32) {
        self.vex3(1, false, dst, 0, base, a, false, 3);
        self.u8(0x58);
        self.emit_modrm_disp(dst, base, disp);
    }

    fn vmulsd_xmm_mem(&mut self, dst: u8, a: u8, base: u8, disp: i32) {
        self.vex3(1, false, dst, 0, base, a, false, 3);
        self.u8(0x59);
        self.emit_modrm_disp(dst, base, disp);
    }

    fn vmaxsd_xmm(&mut self, dst: u8, a: u8, b: u8) {
        self.vex3(1, false, dst, 0, b, a, false, 3);
        self.u8(0x5F);
        self.u8(0xC0 | ((dst & 7) << 3) | (b & 7));
    }

    fn vmaxsd_xmm_mem(&mut self, dst: u8, a: u8, base: u8, disp: i32) {
        self.vex3(1, false, dst, 0, base, a, false, 3);
        self.u8(0x5F);
        self.emit_modrm_disp(dst, base, disp);
    }

    fn vfmadd231sd_xmm_mem(&mut self, dst: u8, a: u8, base: u8, disp: i32) {
        self.vex3(2, true, dst, 0, base, a, false, 1);
        self.u8(0xB9);
        self.emit_modrm_disp(dst, base, disp);
    }

    fn vextractf128_xmm_ymm(&mut self, dst: u8, src: u8, imm8: u8) {
        self.vex3(3, false, src, 0, dst, 0, true, 1);
        self.u8(0x19);
        self.u8(0xC0 | ((src & 7) << 3) | (dst & 7));
        self.u8(imm8);
    }

    fn vaddpd_xmm(&mut self, dst: u8, a: u8, b: u8) {
        self.vex3(1, false, dst, 0, b, a, false, 1);
        self.u8(0x58);
        self.u8(0xC0 | ((dst & 7) << 3) | (b & 7));
    }

    fn vhaddpd_xmm(&mut self, dst: u8, a: u8, b: u8) {
        self.vex3(1, false, dst, 0, b, a, false, 1);
        self.u8(0x7C);
        self.u8(0xC0 | ((dst & 7) << 3) | (b & 7));
    }

    fn vmaxpd_xmm(&mut self, dst: u8, a: u8, b: u8) {
        self.vex3(1, false, dst, 0, b, a, false, 1);
        self.u8(0x5F);
        self.u8(0xC0 | ((dst & 7) << 3) | (b & 7));
    }

    fn vunpckhpd_xmm(&mut self, dst: u8, a: u8, b: u8) {
        self.vex3(1, false, dst, 0, b, a, false, 1);
        self.u8(0x15);
        self.u8(0xC0 | ((dst & 7) << 3) | (b & 7));
    }

    fn vmovd_xmm_r32(&mut self, dst: u8, src: u8) {
        self.vex3(1, false, dst, 0, src, 0, false, 1);
        self.u8(0x6E);
        self.u8(0xC0 | ((dst & 7) << 3) | (src & 7));
    }

    fn vmovq_xmm_r64(&mut self, dst: u8, src: u8) {
        self.vex3(1, true, dst, 0, src, 0, false, 1);
        self.u8(0x6E);
        self.u8(0xC0 | ((dst & 7) << 3) | (src & 7));
    }

    fn vbroadcastsd_ymm_xmm(&mut self, dst: u8, src: u8) {
        self.vex3(2, false, dst, 0, src, 0, true, 1);
        self.u8(0x19);
        self.u8(0xC0 | ((dst & 7) << 3) | (src & 7));
    }

    fn vbroadcastss_ymm_xmm(&mut self, dst: u8, src: u8) {
        self.vex3(2, false, dst, 0, src, 0, true, 1);
        self.u8(0x18);
        self.u8(0xC0 | ((dst & 7) << 3) | (src & 7));
    }

    fn vbroadcastss_ymm_mem(&mut self, dst: u8, base: u8, disp: i32) {
        self.vex3(2, false, dst, 0, base, 0, true, 1);
        self.u8(0x18);
        self.emit_modrm_disp(dst, base, disp);
    }

    fn vmovups_ymm_mem(&mut self, dst: u8, base: u8, disp: i32) {
        self.vex3(1, false, dst, 0, base, 0, true, 0);
        self.u8(0x10);
        self.emit_modrm_disp(dst, base, disp);
    }

    fn vmovups_mem_ymm(&mut self, base: u8, disp: i32, src: u8) {
        self.vex3(1, false, src, 0, base, 0, true, 0);
        self.u8(0x11);
        self.emit_modrm_disp(src, base, disp);
    }

    fn vmovss_xmm_mem(&mut self, dst: u8, base: u8, disp: i32) {
        self.vex3(1, false, dst, 0, base, 0, false, 2);
        self.u8(0x10);
        self.emit_modrm_disp(dst, base, disp);
    }

    fn vmovss_mem_xmm(&mut self, base: u8, disp: i32, src: u8) {
        self.vex3(1, false, src, 0, base, 0, false, 2);
        self.u8(0x11);
        self.emit_modrm_disp(src, base, disp);
    }

    fn vxorps_ymm(&mut self, dst: u8, a: u8, b: u8) {
        self.vex3(1, false, dst, 0, b, a, true, 0);
        self.u8(0x57);
        self.u8(0xC0 | ((dst & 7) << 3) | (b & 7));
    }

    fn vaddps_ymm(&mut self, dst: u8, a: u8, b: u8) {
        self.vex3(1, false, dst, 0, b, a, true, 0);
        self.u8(0x58);
        self.u8(0xC0 | ((dst & 7) << 3) | (b & 7));
    }

    fn vaddps_xmm(&mut self, dst: u8, a: u8, b: u8) {
        self.vex3(1, false, dst, 0, b, a, false, 0);
        self.u8(0x58);
        self.u8(0xC0 | ((dst & 7) << 3) | (b & 7));
    }

    fn vaddps_ymm_mem(&mut self, dst: u8, a: u8, base: u8, disp: i32) {
        self.vex3(1, false, dst, 0, base, a, true, 0);
        self.u8(0x58);
        self.emit_modrm_disp(dst, base, disp);
    }

    fn vmulps_ymm_mem(&mut self, dst: u8, a: u8, base: u8, disp: i32) {
        self.vex3(1, false, dst, 0, base, a, true, 0);
        self.u8(0x59);
        self.emit_modrm_disp(dst, base, disp);
    }

    fn vmaxps_ymm(&mut self, dst: u8, a: u8, b: u8) {
        self.vex3(1, false, dst, 0, b, a, true, 0);
        self.u8(0x5F);
        self.u8(0xC0 | ((dst & 7) << 3) | (b & 7));
    }

    fn vmaxps_xmm(&mut self, dst: u8, a: u8, b: u8) {
        self.vex3(1, false, dst, 0, b, a, false, 0);
        self.u8(0x5F);
        self.u8(0xC0 | ((dst & 7) << 3) | (b & 7));
    }

    fn vmaxps_ymm_mem(&mut self, dst: u8, a: u8, base: u8, disp: i32) {
        self.vex3(1, false, dst, 0, base, a, true, 0);
        self.u8(0x5F);
        self.emit_modrm_disp(dst, base, disp);
    }

    fn vfmadd231ps_ymm_mem(&mut self, dst: u8, a: u8, base: u8, disp: i32) {
        self.vex3(2, false, dst, 0, base, a, true, 1);
        self.u8(0xB8);
        self.emit_modrm_disp(dst, base, disp);
    }

    fn vaddss_xmm_mem(&mut self, dst: u8, a: u8, base: u8, disp: i32) {
        self.vex3(1, false, dst, 0, base, a, false, 2);
        self.u8(0x58);
        self.emit_modrm_disp(dst, base, disp);
    }

    fn vmulss_xmm_mem(&mut self, dst: u8, a: u8, base: u8, disp: i32) {
        self.vex3(1, false, dst, 0, base, a, false, 2);
        self.u8(0x59);
        self.emit_modrm_disp(dst, base, disp);
    }

    fn vmaxss_xmm(&mut self, dst: u8, a: u8, b: u8) {
        self.vex3(1, false, dst, 0, b, a, false, 2);
        self.u8(0x5F);
        self.u8(0xC0 | ((dst & 7) << 3) | (b & 7));
    }

    fn vmaxss_xmm_mem(&mut self, dst: u8, a: u8, base: u8, disp: i32) {
        self.vex3(1, false, dst, 0, base, a, false, 2);
        self.u8(0x5F);
        self.emit_modrm_disp(dst, base, disp);
    }

    fn vfmadd231ss_xmm_mem(&mut self, dst: u8, a: u8, base: u8, disp: i32) {
        self.vex3(2, false, dst, 0, base, a, false, 1);
        self.u8(0xB9);
        self.emit_modrm_disp(dst, base, disp);
    }

    fn vhaddps_xmm(&mut self, dst: u8, a: u8, b: u8) {
        self.vex3(1, false, dst, 0, b, a, false, 3);
        self.u8(0x7C);
        self.u8(0xC0 | ((dst & 7) << 3) | (b & 7));
    }

    fn vshufps_xmm(&mut self, dst: u8, a: u8, b: u8, imm8: u8) {
        self.vex3(1, false, dst, 0, b, a, false, 0);
        self.u8(0xC6);
        self.u8(0xC0 | ((dst & 7) << 3) | (b & 7));
        self.u8(imm8);
    }
}
