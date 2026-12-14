use std::collections::{HashMap, HashSet};
use std::mem::offset_of;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;

use crate::sys::{TrapOutcome, alloc_rw, alloc_rwx, dispatch_trap, free_rw};
use crate::vm::{
    HaltReason, PRIM_AND, PRIM_CTX, PRIM_DROP, PRIM_DUP, PRIM_HERE, PRIM_JUMP, PRIM_LIMIT,
    PRIM_LIT8, PRIM_LOAD8, PRIM_LOAD64, PRIM_MUTATE, PRIM_NOP, PRIM_RET, PRIM_SHIFT, PRIM_STORE8,
    PRIM_STORE64, PRIM_SUB, PRIM_SWAP, PRIM_SYS, PRIM_VIRAL, PRIM_XOR, Vm, VmCtx, viral_copy_xor,
};
use variant_core::guard::{MAX_HOIST_SPAN, VMCTX_SIZE, is_guard_free_heap_store};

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
const R8: u8 = 8;
const R9: u8 = 9;
const R10: u8 = 10;
const R11: u8 = 11;
const R12: u8 = 12; // ctx: *mut VmCtx
const R13: u8 = 13; // sp: *mut u64 (top occupied word)
const R14: u8 = 14; // rp: *mut u64 (top occupied word)
const R15: u8 = 15; // ctx.heap_base (hot callee-saved register!)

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
    CtxLoadSync {
        j_patch: usize,
        resume_pos: usize,
    },
    VmCtxStore {
        j_patch: usize,
        resume_pos: usize,
        width: usize,
        imm8: Option<u8>,
        addr_reg: u8,
        next_ip: u64,
        flush_rbp_on_exit: bool,
    },
    CheckStore {
        j_patches: Vec<usize>,
        resume_pos: usize,
        width: usize,
        addr_reg: u8,
        next_ip: u64,
        flush_rbp_on_exit: bool,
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

/// Per-basic-block abstract state for register TOS caching, coalesced underflow checks,
/// intra-block loop-header tracking, and out-of-line cold stubs.
struct BlockState {
    tos_in_rbp: bool,
    known_depth: isize,
    cold: Vec<ColdStub>,
    /// Intra-block native entry offsets where `tos_in_rbp == true && known_depth >= 1`.
    rbp_entries: HashMap<u64, (usize, isize)>,
    /// Intra-block native entry offsets where `tos_in_rbp == false`.
    clean_entries: HashMap<u64, usize>,
}

impl BlockState {
    fn new() -> Self {
        Self {
            tos_in_rbp: false,
            known_depth: 0,
            cold: Vec::new(),
            rbp_entries: HashMap::new(),
            clean_entries: HashMap::new(),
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
    operand_addrs: HashSet<u64>,
    live_operands: HashSet<u64>,
    heap_code_transitioned: bool,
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
            operand_addrs: HashSet::new(),
            live_operands: HashSet::new(),
            heap_code_transitioned: false,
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
        e.jmp_r64(RDX);

        let epilogue_off = e.pos;
        // Restore rsp to trampoline base (cleanly unwinds any native `call` frames on exit/invalidation!)
        e.mov_r64_mem(RSP, RBX, offset_of!(JitRuntime, tramp_rsp) as i32);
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
        self.operand_addrs.clear();
        self.rt.heap_has_code = 0;
        for entry in self.rt.ret_cache.iter_mut() {
            entry.guest_ip = 0;
            entry.native_ptr = 0;
        }
        unsafe {
            std::ptr::write_bytes(self.rt.code_bitmap, 0, self.code_bitmap_bytes);
            std::ptr::write_bytes(self.rt.heap_bitmap, 0, self.heap_bitmap_bytes);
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
            unsafe {
                *self.rt.code_bitmap.add(off >> 3) |= 1u8 << (off & 7);
            }
        } else if guest_addr >= self.rt.heap_base
            && guest_addr < self.rt.heap_base + self.rt.heap_size
        {
            if self.rt.heap_has_code == 0 {
                self.rt.heap_has_code = 1;
                self.heap_code_transitioned = true;
            }
            let off = (guest_addr - self.rt.heap_base) as usize;
            unsafe {
                *self.rt.heap_bitmap.add(off >> 3) |= 1u8 << (off & 7);
            }
        }
    }

    fn insert_ret_cache(&mut self, guest_ip: u64, native_ptr: u64) {
        let idx = (guest_ip as u32 & RET_CACHE_MASK) as usize;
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
        e.mov_r64_imm64(R10, hit_ptr);
        e.inc_mem_r64(R10);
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

    /// Match `?` (`std_if`) macro: `% [ [ @ & # 1 <add> % [ [ <add> % [ ] ;` (16 bytes).
    /// Returns the `add` target address if matched.
    fn match_std_if_routine(&self, vm: &Vm, target: u64) -> Option<u64> {
        unsafe {
            let p = target as *const u8;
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
                Some(add1)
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
                    PRIM_NOP | PRIM_SUB | PRIM_XOR | PRIM_AND | PRIM_SHIFT | PRIM_DUP
                    | PRIM_SWAP | PRIM_DROP | PRIM_LOAD64 | PRIM_LOAD8 | PRIM_STORE64
                    | PRIM_STORE8 => ip += 1,
                    PRIM_LIT8 => ip += 2,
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
                            if let Some(add_t) = self.match_std_if_routine(vm, e3) {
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
                                        for k in 0..16 {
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

        // Canonical loop-header register assignment for the `need` stack slots
        // INIT_REGS[0] = bottom-most needed slot [r13 - 8*(need-1)], INIT_REGS[need-1] = TOS [r13]
        const INIT_REGS: [u8; 3] = [R8, RBP, R9];
        const POOL: [u8; 8] = [RAX, RCX, RDX, RDI, R10, R8, RBP, R9];

        // --- Prologue ---
        if plan.need > 0 {
            self.emit_pop_check(&mut e, plan.need);
            for i in 0..plan.need {
                let disp = -((plan.need - 1 - i) as i32) * 8;
                e.mov_r64_mem(INIT_REGS[i], R13, disp);
            }
        }
        if let Some(ca) = plan.cnt_addr {
            e.movzx_r64_mem8_abs(RSI, ca);
        }

        // Align hot loop header to 16 bytes for optimal front-end fetch!
        while e.pos % 16 != 0 {
            e.u8(0x90);
        }
        let loop_inner_pos = e.pos;

        // Virtual register stack
        let mut vs: Vec<VVal> = (0..plan.need).map(|i| VVal::Reg(INIT_REGS[i])).collect();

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
        let op_count = plan.ops.len();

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
                let disp = -((plan.need - 1 - i) as i32) * 8;
                match v {
                    VVal::Reg(r) => e.mov_mem_r64(R13, disp, r),
                    VVal::Const(c) => {
                        e.mov_r64_imm64(R11, c as u64);
                        e.mov_mem_r64(R13, disp, R11);
                    }
                }
            }
            if let Some(ca) = plan.cnt_addr {
                e.mov_r64_imm64(R10, ca);
                e.mov_mem8_r8(R10, 0, RSI);
            }
            if let Some(ja) = ex.flush_jmp_rel_zero {
                e.mov_r64_imm64(R10, ja);
                e.mov_mem8_imm8(R10, 0, 0);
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

    fn compile_block(&mut self, vm: &Vm, start_ip: u64) -> u64 {
        if let Some(loop_native) = self.try_compile_hot_loop(vm, start_ip) {
            return loop_native;
        }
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
        let mut cur_ip = start_ip;
        let mut count = 0usize;
        let mut st = BlockState::new();

        while count < MAX_BLOCK_OPS {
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
            // Only record clean entry points (when tos_in_rbp == false) in `blocks`/`ret_cache`
            // so jumps into the middle of a block always see the canonical `[r13]` convention!
            if !st.tos_in_rbp {
                let here_native = unsafe { self.exec_buf.add(e.pos) } as u64;
                self.blocks.insert(cur_ip, here_native);
                self.insert_ret_cache(cur_ip, here_native);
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
                            let j_enter = e.js_rel32_placeholder();
                            let skip_ip = fallthrough_ip + len as u64;
                            // Fast leaf-else specialization (e.g. check_tree's `drop drop # 1 ;` & make_tree's `drop ...`)!
                            let skip_b0 = unsafe { *(skip_ip as *const u8) };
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
                                // Pop 2 (one is unflushed RBP), push ret_imm -> net R13 -= 8, [R13] = ret_imm!
                                e.sub_r64_imm8(R13, 8);
                                e.mov_mem_imm32(R13, 0, ret_imm);
                                e.mov_r64_imm64(R10, rel_addr);
                                e.mov_mem8_imm8(R10, 0, len);
                                self.emit_ret_inline(&mut e, &mut st);
                            } else if vm.ctx.ivt[skip_b0 as usize] == PRIM_DROP {
                                // Skip flush of RBP + skip `drop` (e.g. make_tree leaf `drop alloc_node ...`)!
                                self.mark_opcode_byte(skip_ip);
                                e.sub_r64_imm8(R13, 8);
                                e.mov_r64_imm64(R10, rel_addr);
                                e.mov_mem8_imm8(R10, 0, len);
                                self.emit_patchable_jmp(&mut e, &mut st, skip_ip + 1);
                            } else if vm.ctx.ivt[skip_b0 as usize] == PRIM_RET {
                                self.mark_opcode_byte(skip_ip);
                                st.flush_tos(&mut e);
                                e.mov_r64_imm64(R10, rel_addr);
                                e.mov_mem8_imm8(R10, 0, len);
                                self.emit_ret_inline(&mut e, &mut st);
                            } else {
                                st.flush_tos(&mut e);
                                e.mov_r64_imm64(R10, rel_addr);
                                e.mov_mem8_imm8(R10, 0, len);
                                self.emit_patchable_jmp(&mut e, &mut st, skip_ip);
                            }
                            let enter_pos = e.pos;
                            e.patch_rel32(j_enter, enter_pos);
                            // On enter path, RBP still holds TOS (skip path handled separately)!
                            st.tos_in_rbp = true;
                            st.known_depth = 1;
                            e.mov_r64_imm64(R10, rel_addr);
                            e.mov_mem8_imm8(R10, 0, 0);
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
                                    e.mov_r64_imm64(R10, rel_addr);
                                    e.mov_mem8_imm8(R10, 0, len);
                                    self.emit_ret_inline(&mut e, &mut st);
                                } else {
                                    st.flush_tos(&mut e);
                                    e.mov_r64_imm64(R10, rel_addr);
                                    e.mov_mem8_imm8(R10, 0, len);
                                    self.emit_patchable_jmp(&mut e, &mut st, skip_ip);
                                }
                                let enter_pos = e.pos;
                                e.patch_rel32(j_enter, enter_pos);
                                st.tos_in_rbp = true;
                                st.known_depth = 1;
                                e.mov_r64_imm64(R10, rel_addr);
                                e.mov_mem8_imm8(R10, 0, 0);
                                cur_ip = fallthrough_ip;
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
                                            e.mov_r64_imm64(R10, rel_addr);
                                            e.mov_mem8_imm8(R10, 0, 0);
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
                                    e.mov_r64_imm64(R10, rel_addr);
                                    e.mov_mem8_imm8(R10, 0, 0);
                                    cur_ip = fallthrough_ip;
                                    continue;
                                }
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
                                let j_enter = e.js_rel32_placeholder();
                                let skip_ip = fallthrough_ip + len as u64;
                                e.mov_r64_imm64(R10, rel_addr);
                                e.mov_mem8_imm8(R10, 0, len);
                                self.emit_patchable_jmp(&mut e, &mut st, skip_ip);
                                let enter_pos = e.pos;
                                e.patch_rel32(j_enter, enter_pos);
                                e.mov_r64_imm64(R10, rel_addr);
                                e.mov_mem8_imm8(R10, 0, 0);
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
                                } else if let Some(&target_native) = self.blocks.get(&loop_ip) {
                                    e.jns_abs_rel32(target_native);
                                } else {
                                    let j_exit = e.js_rel32_placeholder();
                                    self.emit_patchable_jmp(&mut e, &mut st, loop_ip);
                                    let exit_pos = e.pos;
                                    e.patch_rel32(j_exit, exit_pos);
                                }
                                e.mov_r64_imm64(R10, rel_addr);
                                e.mov_mem8_imm8(R10, 0, 0);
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
                                let j_enter = e.js_rel32_placeholder();
                                let skip_ip = fallthrough_ip + len as u64;
                                e.mov_r64_imm64(R10, rel_addr);
                                e.mov_mem8_imm8(R10, 0, len);
                                self.emit_patchable_jmp(&mut e, &mut st, skip_ip);
                                let enter_pos = e.pos;
                                e.patch_rel32(j_enter, enter_pos);
                                e.mov_r64_imm64(R10, rel_addr);
                                e.mov_mem8_imm8(R10, 0, 0);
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
                                } else if let Some(&target_native) = self.blocks.get(&loop_ip) {
                                    e.jns_abs_rel32(target_native);
                                } else {
                                    let j_exit = e.js_rel32_placeholder();
                                    self.emit_patchable_jmp(&mut e, &mut st, loop_ip);
                                    let exit_pos = e.pos;
                                    e.patch_rel32(j_exit, exit_pos);
                                }
                                e.mov_r64_imm64(R10, rel_addr);
                                e.mov_mem8_imm8(R10, 0, 0);
                                cur_ip = fallthrough_ip;
                                continue;
                            }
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
                                                                R8,
                                                                u64::MAX - MAX_HOIST_SPAN,
                                                            );
                                                            e.cmp_r64_r64(RDI, R8);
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
                                                            e.mov_r64_r64(R8, RSI);
                                                            e.shl_r64_imm8(R8, 2); // r8 = 4 * stride
                                                            e.mov_r64_r64(RAX, RDI);
                                                            e.sub_r64_r64(RAX, RBP); // span = end - ptr0
                                                            e.cmp_r64_r64(RAX, R8);
                                                            let j_tail = e.jb_rel32_placeholder();
                                                            e.mov_r64_r64(R9, RDI);
                                                            e.sub_r64_r64(R9, R8); // limit4 = end - 4*stride
                                                            let loop4_pos = e.pos;
                                                            for _ in 0..4 {
                                                                e.mov_mem8_imm8(RBP, 0, val);
                                                                e.add_r64_r64(RBP, RSI);
                                                            }
                                                            e.cmp_r64_r64(RBP, R9);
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
                                                            e.mov_r64_imm64(R10, rel_addr);
                                                            e.mov_mem8_imm8(R10, 0, 0);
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
                                    self.emit_store_invalidation_check(&mut e, RDX, 1, next_ip);
                                }
                            } else {
                                e.movzx_r64_mem8_abs(RAX, imm_addr);
                                e.movzx_r64_mem8_abs(RDX, imm2_addr);
                                e.sub_r64_r64(RAX, RDX);
                                self.emit_mutate_body(&mut e, next_ip, false);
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
                                self.emit_store_invalidation_check(&mut e, RDX, 1, next_ip);
                            }
                        } else {
                            e.movzx_r64_mem8_abs(RAX, imm_addr);
                            self.emit_mutate_body(&mut e, next_ip, false);
                        }
                        cur_ip = next_ip;
                        continue;
                    }
                }

                let term = self.emit_primitive(&mut e, &mut st, vm, entry, cur_ip);
                cur_ip += match entry {
                    PRIM_LIT8 | PRIM_JUMP => 2,
                    _ => 1,
                };
                if term {
                    break;
                }
            } else {
                // Hooked user opcode call (target = entry)
                let next_ip = cur_ip + 1;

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

                // Fast specialization 3: `?` (`%[[@&#1+%[[+%[];`) -> inline branch!
                if let Some(add_target) = self.match_std_if_routine(vm, entry) {
                    self.mark_all_bytes(entry, 16);
                    self.mark_all_bytes(add_target, 6);
                    let len_addr = cur_ip + 1;
                    let fallthrough_ip = cur_ip + 2;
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
                    let term = self.emit_jump_with_rel_in_rax(&mut e, fallthrough_ip, true);
                    st.known_depth = 0;
                    cur_ip = fallthrough_ip;
                    if term {
                        break;
                    }
                    continue;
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
                                                    e.lea_r64_mem(R8, RDI, 1); // hi + 1
                                                    e.test_r64_r64(R8, R8);
                                                    let j_fb3 = e.jz_rel32_placeholder(); // hi == u64::MAX
                                                    let j_fb4 = self.emit_interval_disjoint_vmctx(
                                                        &mut e, RSI, R8,
                                                    );
                                                    let j_fb5 = self.emit_interval_disjoint_code(
                                                        &mut e, RSI, R8,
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
                                                    e.movzx_r64_mem8(R8, RSI, 0); // *lo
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
                                                    e.mov_r64_r64(RCX, R8);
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
                                                    e.mov_r64_imm64(R10, rel_addr);
                                                    e.mov_mem8_imm8(R10, 0, len);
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
                                                e.mov_r64_imm64(R10, rel_addr);
                                                e.mov_mem8_imm8(R10, 0, len);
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
                                                e.mov_r64_imm64(R10, rel_addr);
                                                e.mov_mem8_imm8(R10, 0, 0);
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
                                        e.mov_r64_imm64(R10, rel_addr);
                                        e.mov_mem8_imm8(R10, 0, 0);
                                        cur_ip = fallthrough_ip;
                                        continue;
                                    }
                                }
                            }
                        }

                        // Peek ahead for `hp [`, `hp ]`, `hp # <off> + [`, `hp # <off> + ]`, `hp # <off> + @`, `hp # <off> + !`, `hp # <off> +`
                        let b1 = unsafe { *((cur_ip + 1) as *const u8) };
                        let e1 = vm.ctx.ivt[b1 as usize];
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
            st.flush_tos(&mut e);
            self.emit_exit_continue(&mut e, cur_ip);
        }

        // Emit all out-of-line cold stubs after the hot basic-block body!
        self.emit_cold_stubs(&mut e, &mut st);

        self.exec_len = e.pos;
        if self.profile {
            self.finish_prof_slot(prof_slot, e.pos - start_pos);
        }
        block_native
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
            // Use caller_next_ip for store invalidation resume inside inlined leaves!
            let op_ip = if entry == PRIM_STORE8 || entry == PRIM_STORE64 {
                caller_next_ip - 1
            } else {
                ip
            };
            let _ = self.emit_primitive(e, st, vm, entry, op_ip);
            ip += if entry == PRIM_LIT8 { 2 } else { 1 };
        }
    }

    fn emit_patchable_jmp(&self, e: &mut Emitter, st: &mut BlockState, target_ip: u64) {
        if let Some(&target_native) = self.blocks.get(&target_ip) {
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
                ColdStub::CtxLoadSync {
                    j_patch,
                    resume_pos,
                } => {
                    let pos = e.pos;
                    e.patch_rel32(j_patch, pos);
                    e.mov_mem_r64(R12, 0, R14);
                    e.mov_r64_r64(R10, R13);
                    e.sub_r64_imm8(R10, 8);
                    e.mov_mem_r64(R12, 8, R10);
                    e.jmp_rel32_to(resume_pos);
                }
                ColdStub::VmCtxStore {
                    j_patch,
                    resume_pos,
                    width,
                    imm8,
                    addr_reg,
                    next_ip,
                    flush_rbp_on_exit,
                } => {
                    let pos = e.pos;
                    e.patch_rel32(j_patch, pos);
                    if flush_rbp_on_exit {
                        e.mov_mem_r64(R13, 0, RBP);
                    }
                    e.mov_mem_r64(R12, 0, R14);
                    e.mov_mem_r64(R12, 8, R13);
                    match (width, imm8) {
                        (1, Some(v)) => e.mov_mem8_imm8(addr_reg, 0, v),
                        (1, None) => e.mov_mem8_r8(addr_reg, 0, RCX),
                        (8, None) => e.mov_mem_r64(addr_reg, 0, RCX),
                        _ => unreachable!(),
                    }
                    e.mov_r64_mem(R14, R12, 0);
                    e.mov_r64_mem(R13, R12, 8);
                    e.mov_r64_mem(R15, R12, 40);
                    e.mov_r64_r64(RDI, RBX);
                    e.mov_r64_r64(RSI, addr_reg);
                    e.mov_r32_imm32(RDX, width as u32);
                    e.mov_r64_mem(RAX, RBX, offset_of!(JitRuntime, helper_check_store) as i32);
                    e.call_r64(RAX);
                    e.test_r64_r64(RAX, RAX);
                    let j_inv = e.jne_rel32_placeholder();
                    if flush_rbp_on_exit {
                        e.mov_r64_mem(RBP, R13, 0);
                    }
                    e.jmp_rel32_to(resume_pos);
                    let inv_pos = e.pos;
                    e.patch_rel32(j_inv, inv_pos);
                    self.emit_exit_invalidate(e, next_ip);
                }
                ColdStub::CheckStore {
                    j_patches,
                    resume_pos,
                    width,
                    addr_reg,
                    next_ip,
                    flush_rbp_on_exit,
                } => {
                    let pos = e.pos;
                    for jp in j_patches {
                        e.patch_rel32(jp, pos);
                    }
                    e.mov_r64_r64(RDI, RBX);
                    e.mov_r64_r64(RSI, addr_reg);
                    e.mov_r32_imm32(RDX, width as u32);
                    e.mov_r64_mem(RAX, RBX, offset_of!(JitRuntime, helper_check_store) as i32);
                    e.call_r64(RAX);
                    e.test_r64_r64(RAX, RAX);
                    let j_inv = e.jne_rel32_placeholder();
                    e.jmp_rel32_to(resume_pos);
                    let inv_pos = e.pos;
                    e.patch_rel32(j_inv, inv_pos);
                    if flush_rbp_on_exit {
                        e.mov_mem_r64(R13, 0, RBP);
                    }
                    self.emit_exit_invalidate(e, next_ip);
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

    /// Compact straight-line `PRIM_RET` (`;`) with out-of-line cold stubs (26 bytes hot path, 0 taken branches!).
    fn emit_ret_inline(&self, e: &mut Emitter, st: &mut BlockState) {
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

    /// Out-of-line sync for `[ctx, ctx + 24)` loads: 4-instruction straight-line hot path!
    fn emit_ctx_load_sync(&self, e: &mut Emitter, st: &mut BlockState, addr_reg: u8) {
        e.mov_r64_r64(R10, addr_reg);
        e.sub_r64_r64(R10, R12);
        e.cmp_r64_imm8(R10, 24);
        let j_cold = e.jb_rel32_placeholder();
        let resume_pos = e.pos;
        st.cold.push(ColdStub::CtxLoadSync {
            j_patch: j_cold,
            resume_pos,
        });
    }

    /// Formally verified unified store + guard (`store_may_overlap_vmctx_covers_header_and_ivt`
    /// & `store_may_overlap_region_sound` in Lean 4):
    /// - Single `VmCtx` check covers BOTH `[r12, r12+24)` rp/sp sync AND `[r12+64, r12+2112)` IVT!
    /// - Single `code_arena` check uses baked `code_arena_size` immediate!
    /// - Omits heap-code check completely when `self.rt.heap_has_code == 0`!
    /// - Emits all cold slow-path code out-of-line at end of block!
    fn emit_unified_store(
        &self,
        e: &mut Emitter,
        st: &mut BlockState,
        addr_reg: u8,
        width: usize,
        imm8: Option<u8>,
        next_ip: u64,
        flush_rbp_on_exit: bool,
    ) {
        let w_m1 = (width - 1) as i32;
        // 1. Unified VmCtx check BEFORE store (covers header rp/sp AND IVT even for unaligned 8B stores!)
        if w_m1 == 0 {
            e.mov_r64_r64(RAX, addr_reg);
        } else {
            e.lea_r64_mem(RAX, addr_reg, w_m1);
        }
        e.sub_r64_r64(RAX, R12);
        e.cmp_r64_imm32(RAX, VMCTX_SIZE as i32 + w_m1);
        let j_vmctx = e.jb_rel32_placeholder();

        // 2. Fast-path store
        match (width, imm8) {
            (1, Some(v)) => e.mov_mem8_imm8(addr_reg, 0, v),
            (1, None) => e.mov_mem8_r8(addr_reg, 0, RCX),
            (8, None) => e.mov_mem_r64(addr_reg, 0, RCX),
            _ => unreachable!(),
        }

        // 3. Code-arena check (baked size immediate, zero extra memory load)
        if w_m1 == 0 {
            e.mov_r64_r64(RAX, addr_reg);
        } else {
            e.lea_r64_mem(RAX, addr_reg, w_m1);
        }
        e.sub_r64_mem(RAX, RBX, offset_of!(JitRuntime, code_arena_base) as i32);
        e.cmp_r64_imm32(RAX, self.rt.code_arena_size as i32 + w_m1);
        let mut check_patches = vec![e.jb_rel32_placeholder()];

        // 4. Heap check ONLY when heap actually contains JIT-compiled code!
        if self.rt.heap_has_code != 0 {
            if w_m1 == 0 {
                e.mov_r64_r64(RAX, addr_reg);
            } else {
                e.lea_r64_mem(RAX, addr_reg, w_m1);
            }
            e.sub_r64_r64(RAX, R15);
            e.cmp_r64_imm32(RAX, self.rt.heap_size as i32 + w_m1);
            check_patches.push(e.jb_rel32_placeholder());
        }

        let resume_pos = e.pos;
        st.cold.push(ColdStub::VmCtxStore {
            j_patch: j_vmctx,
            resume_pos,
            width,
            imm8,
            addr_reg,
            next_ip,
            flush_rbp_on_exit,
        });
        st.cold.push(ColdStub::CheckStore {
            j_patches: check_patches,
            resume_pos,
            width,
            addr_reg,
            next_ip,
            flush_rbp_on_exit,
        });
    }

    /// Proven-heap 64-bit store of `RCX` into `[r15 + off]`.
    /// When `is_guard_free_heap_store(off, 8, heap_size, heap_has_code != 0)` holds
    /// (formally verified in Lean 4!), emits ZERO runtime guards (1 instruction total!).
    fn emit_heap_store64_fast(&self, e: &mut Emitter, st: &mut BlockState, off: i32, next_ip: u64) {
        e.mov_mem_r64(R15, off, RCX);
        if !is_guard_free_heap_store(
            off as u64,
            8,
            self.rt.heap_size,
            self.rt.heap_has_code != 0,
        ) {
            e.lea_r64_mem(RDX, R15, off);
            let j_check = e.jmp_rel32_placeholder();
            let resume_pos = e.pos;
            st.cold.push(ColdStub::CheckStore {
                j_patches: vec![j_check],
                resume_pos,
                width: 8,
                addr_reg: RDX,
                next_ip,
                flush_rbp_on_exit: false,
            });
        }
    }

    /// Proven-heap 8-bit store of `CL` into `[r15 + off]`.
    fn emit_heap_store8_fast(&self, e: &mut Emitter, st: &mut BlockState, off: i32, next_ip: u64) {
        e.mov_mem8_r8(R15, off, RCX);
        if !is_guard_free_heap_store(
            off as u64,
            1,
            self.rt.heap_size,
            self.rt.heap_has_code != 0,
        ) {
            e.lea_r64_mem(RDX, R15, off);
            let j_check = e.jmp_rel32_placeholder();
            let resume_pos = e.pos;
            st.cold.push(ColdStub::CheckStore {
                j_patches: vec![j_check],
                resume_pos,
                width: 1,
                addr_reg: RDX,
                next_ip,
                flush_rbp_on_exit: false,
            });
        }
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
                let j_enter = e.js_rel32_placeholder();
                let skip_ip = fallthrough_ip + len as u64;
                e.mov_r64_imm64(R10, rel_addr);
                e.mov_mem8_imm8(R10, 0, len);
                self.emit_patchable_jmp(e, st, skip_ip);
                let enter_pos = e.pos;
                e.patch_rel32(j_enter, enter_pos);
                e.mov_r64_imm64(R10, rel_addr);
                e.mov_mem8_imm8(R10, 0, 0);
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
                    } else if let Some(&target_native) = self.blocks.get(&loop_ip) {
                        e.js_abs_rel32(target_native);
                    } else {
                        let j_exit = e.jns_rel32_placeholder();
                        self.emit_patchable_jmp(e, st, loop_ip);
                        let exit_pos = e.pos;
                        e.patch_rel32(j_exit, exit_pos);
                    }
                    e.mov_r64_imm64(R10, rel_addr);
                    e.mov_mem8_imm8(R10, 0, 0);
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
                } else if let Some(&target_native) = self.blocks.get(&loop_ip) {
                    e.jns_abs_rel32(target_native);
                } else {
                    let j_exit = e.js_rel32_placeholder();
                    self.emit_patchable_jmp(e, st, loop_ip);
                    let exit_pos = e.pos;
                    e.patch_rel32(j_exit, exit_pos);
                }
                e.mov_r64_imm64(R10, rel_addr);
                e.mov_mem8_imm8(R10, 0, 0);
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
                let j_enter = e.js_rel32_placeholder();
                let skip_ip = fallthrough_ip + len as u64;
                e.mov_r64_imm64(R10, rel_addr);
                e.mov_mem8_imm8(R10, 0, len);
                self.emit_patchable_jmp(e, st, skip_ip);
                let enter_pos = e.pos;
                e.patch_rel32(j_enter, enter_pos);
                e.mov_r64_imm64(R10, rel_addr);
                e.mov_mem8_imm8(R10, 0, 0);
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
                } else if let Some(&target_native) = self.blocks.get(&loop_ip) {
                    e.jns_abs_rel32(target_native);
                } else {
                    let j_exit = e.js_rel32_placeholder();
                    self.emit_patchable_jmp(e, st, loop_ip);
                    let exit_pos = e.pos;
                    e.patch_rel32(j_exit, exit_pos);
                }
                e.mov_r64_imm64(R10, rel_addr);
                e.mov_mem8_imm8(R10, 0, 0);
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
            e.not_r64(RAX);
            e.and_r64_imm32(RAX, len as i32);
            e.mov_r64_imm64(R10, rel_addr);
            e.mov_mem8_r8(R10, 0, RAX);
            let term = self.emit_jump_with_rel_in_rax(e, fallthrough_ip, true);
            return Some((fallthrough_ip, term));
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
            e.xor_r64_imm32(RAX, 255);
            e.and_r64_imm32(RAX, (rel as u8) as i32);
            e.mov_r64_imm64(R10, rel_addr);
            e.mov_mem8_r8(R10, 0, RAX);
            e.movsx_r64_r8(RAX, RAX);
            let term = self.emit_jump_with_rel_in_rax(e, fallthrough_ip, true);
            return Some((fallthrough_ip, term));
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
        fallthrough_ip: u64,
        allow_fallthrough: bool,
    ) -> bool {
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
            self.emit_exit_continue(e, fallthrough_ip);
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
                self.emit_mutate_body(e, cur_ip + 1, false);
                false
            }
            PRIM_VIRAL => {
                self.ensure_depth(e, st, 4);
                st.flush_tos(e);
                e.mov_r64_mem(R8, R13, 0); // key
                e.mov_r64_mem(RCX, R13, -8); // len
                e.mov_r64_mem(RDX, R13, -16); // dst
                e.mov_r64_mem(RSI, R13, -24); // src
                e.sub_r64_imm8(R13, 32);
                st.known_depth -= 4;

                // Fast inline memmove path when:
                //   key == 0, len <= 16, heap_has_code == 0, dst in [heap_base, heap_base + heap_size - 16)
                //   and dst <= src (covers non-overlapping & left-shift memmove like fannkuch!)
                e.test_r64_r64(R8, R8);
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
                e.xor_r32_r32(R9, R9);
                let fwd_loop = e.pos;
                e.movzx_r64_sib8(RAX, RSI, R9);
                e.mov_sib8_r8(RDX, R9, RAX);
                e.inc_r64(R9);
                e.cmp_r64_r64(R9, RCX);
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
                e.mov_r64_r64(RDI, RBX);
                e.mov_r64_mem(RAX, RBX, offset_of!(JitRuntime, helper_viral) as i32);
                e.call_r64(RAX);
                e.mov_r64_mem(R14, R12, 0);
                e.mov_r64_mem(R13, R12, 8);
                st.known_depth = 0;
                e.test_r64_r64(RAX, RAX);
                let j_ok = e.jz_rel32_placeholder();
                self.emit_exit_invalidate(e, cur_ip + 1);

                let ok_pos = e.pos;
                e.patch_rel32(j_fast_done1, ok_pos);
                e.patch_rel32(j_fast_done_q, ok_pos);
                e.patch_rel32(j_fast_done2, ok_pos);
                e.patch_rel32(j_ok, ok_pos);
                false
            }
            PRIM_JUMP => {
                st.flush_tos(e);
                st.known_depth = 0;
                let rel_addr = cur_ip + 1;
                let fallthrough_ip = cur_ip + 2;
                let initial_rel = unsafe { *(rel_addr as *const i8) };
                if !self.is_live_operand(rel_addr) {
                    if initial_rel == 0 {
                        // Static j 0 -> fall straight through!
                        false
                    } else {
                        let target_ip = (fallthrough_ip as i64 + initial_rel as i64) as u64;
                        if vm.ctx.ivt[unsafe { *(target_ip as *const u8) } as usize] == PRIM_RET {
                            // Inline `PRIM_RET` directly instead of jumping to a 1-byte `;` block!
                            self.mark_opcode_byte(target_ip);
                            self.emit_ret_inline(e, st);
                        } else {
                            self.emit_patchable_jmp(e, st, target_ip);
                        }
                        true
                    }
                } else {
                    e.movsx_r64_mem8_abs(RAX, rel_addr);
                    self.emit_jump_with_rel_in_rax(e, fallthrough_ip, initial_rel == 0)
                }
            }
            PRIM_RET => {
                st.flush_tos(e);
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
                e.mov_r64_r64(RDI, R12);
                e.mov_r64_r64(RDX, RBX);
                e.mov_r64_mem(RAX, RBX, offset_of!(JitRuntime, helper_sys) as i32);
                e.call_r64(RAX);
                e.mov_r64_mem(R14, R12, 0);
                e.mov_r64_mem(R13, R12, 8);
                st.known_depth = 0;
                e.test_r64_r64(RAX, RAX);
                let j_cont = e.jz_rel32_placeholder();
                e.jmp_abs_rel32(self.epilogue_ptr as u64);
                let cont_pos = e.pos;
                e.patch_rel32(j_cont, cont_pos);
                false
            }
            _ => false,
        }
    }

    fn emit_mutate_body(&self, e: &mut Emitter, next_ip: u64, _unused: bool) {
        e.mov_r64_imm64(RDX, next_ip);
        e.add_r64_r64(RDX, RAX);
        e.mov_mem8_r8(RDX, 0, RCX);
        self.emit_store_invalidation_check(e, RDX, 1, next_ip);
    }

    /// Compact inline range guard (~32 bytes instead of ~350 bytes of inline `bt` loops!).
    /// Calls out-of-line `jit_helper_check_store` ONLY if `addr` falls in code_arena, ivt, or
    /// heap when `heap_has_code != 0`.
    fn emit_store_invalidation_check(
        &self,
        e: &mut Emitter,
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
        e.mov_r64_r64(RDI, RBX);
        e.mov_r64_r64(RSI, addr_reg);
        e.mov_r32_imm32(RDX, width as u32);
        e.mov_r64_mem(RAX, RBX, offset_of!(JitRuntime, helper_check_store) as i32);
        e.call_r64(RAX);
        e.test_r64_r64(RAX, RAX);
        let j_ok = e.jz_rel32_placeholder();
        // Record mutated address (helper already wrote exit_write_addr) and invalidate!
        self.emit_exit_invalidate(e, next_ip);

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

    fn emit_exit_continue(&self, e: &mut Emitter, next_ip: u64) {
        e.mov_r64_imm64(RAX, next_ip);
        e.mov_mem_r64(RBX, offset_of!(JitRuntime, exit_ip) as i32, RAX);
        e.mov_mem_imm32(
            RBX,
            offset_of!(JitRuntime, exit_reason) as i32,
            EXIT_CONTINUE as i32,
        );
        e.jmp_abs_rel32(self.epilogue_ptr as u64);
    }

    fn emit_exit_invalidate(&self, e: &mut Emitter, next_ip: u64) {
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
        self.mov_r64_imm64(R10, abs_addr);
        self.movzx_r64_mem8(dst, R10, 0);
    }

    fn movsx_r64_mem8_abs(&mut self, dst: u8, abs_addr: u64) {
        self.mov_r64_imm64(R10, abs_addr);
        self.rex(true, dst, 0, R10);
        self.u8(0x0F);
        self.u8(0xBE);
        self.emit_modrm_disp(dst, R10, 0);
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
            self.mov_r64_imm64(R11, target_addr);
            self.jmp_r64(R11);
        }
    }

    fn call_abs_rel32(&mut self, target_addr: u64) {
        let next_rip = (self.buf as u64) + (self.pos as u64) + 5;
        let disp = target_addr as i64 - next_rip as i64;
        if let Ok(d32) = i32::try_from(disp) {
            self.u8(0xE8);
            self.i32(d32);
        } else {
            self.mov_r64_imm64(R11, target_addr);
            self.call_r64(R11);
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

    fn jmp_rel32_to(&mut self, target_pos: usize) {
        self.u8(0xE9);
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

    fn patch_rel32(&mut self, patch_pos: usize, target_pos: usize) {
        let disp = (target_pos as isize - (patch_pos as isize + 4)) as i32;
        unsafe {
            (self.buf.add(patch_pos) as *mut i32).write_unaligned(disp);
        }
    }
}
