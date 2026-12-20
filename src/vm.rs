use crate::sys::{TrapOutcome, alloc_rw, dispatch_trap, free_rw};
use crate::vec_ops::exec_vec_op;
use variant_core::alu::{eval_mul, eval_shift, eval_udivmod};
use variant_core::viral::{CopyDir, overlap_copy_dir, viral_copy_xor_slice, viral_xor_inplace};
pub use variant_core::{
    DEFAULT_OPS, HW_REG_COUNT, NUM_REGS, PRIM_AND, PRIM_CTX, PRIM_DROP, PRIM_DUP, PRIM_FROM_R,
    PRIM_HERE, PRIM_HOOK, PRIM_JUMP, PRIM_LIMIT, PRIM_LIT8, PRIM_LOAD8, PRIM_LOAD32, PRIM_LOAD64,
    PRIM_MUL, PRIM_MUTATE, PRIM_NOP, PRIM_OVER, PRIM_POKE, PRIM_REG_GET, PRIM_REG_PUT, PRIM_RET,
    PRIM_SHIFT, PRIM_STORE8, PRIM_STORE32, PRIM_STORE64, PRIM_SUB, PRIM_SWAP, PRIM_SYS, PRIM_TO_R,
    PRIM_UDIVMOD, PRIM_VEC, PRIM_VIRAL, PRIM_XOR, REG_INDEX_MASK, is_primitive_entry,
};

pub const PRIM_NAMES: [&str; 32] = [
    "NOP", "LIT8", "SUB", "XOR", "AND", "SHIFT", "LOAD8", "STORE8", "LOAD64", "STORE64", "HERE",
    "CTX", "MUTATE", "VIRAL", "JUMP", "RET", "DUP", "SWAP", "DROP", "SYS", "HOOK", "REG_GET",
    "REG_PUT", "OVER", "POKE", "TO_R", "FROM_R", "VEC", "MUL", "UDIVMOD", "LOAD32", "STORE32",
];

const STACK_WORDS: usize = 8192;
const STACK_GUARD_WORDS: usize = 16;
const STACK_ALLOC_BYTES: usize = (STACK_WORDS + STACK_GUARD_WORDS) * std::mem::size_of::<u64>();
const DEFAULT_HEAP_BYTES: usize = 1024 * 1024; // 1 MiB scratch arena
const DEFAULT_CODE_BYTES: usize = 4 * 1024 * 1024; // 4 MiB code arena

/// Memory-mapped VM Control Block exposed to Variant programs via `%`.
#[repr(C, align(64))]
pub struct VmCtx {
    pub rp: *mut u64,          // offset 0
    pub sp: *mut u64,          // offset 8
    pub rstack_base: *mut u64, // offset 16
    pub dstack_base: *mut u64, // offset 24
    pub code_base: *mut u8,    // offset 32
    pub heap_base: *mut u8,    // offset 40
    pub heap_size: u64,        // offset 48
    pub _reserved: u64,        // offset 56
    pub ivt: [u64; 256],       // offset 64..2111
    pub regs: [u64; NUM_REGS], // offset 2112..2239 (non-aliasing VM registers r0..r15)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HaltReason {
    /// Clean return with empty return stack. Carries top-of-stack if non-empty.
    Returned(Option<u64>),
    /// Explicit `~` exit trap (id 0).
    Exited(i32),
    /// Data stack underflow.
    StackUnderflow,
    /// Exceeded optional step budget.
    StepLimit,
}

pub struct Vm {
    pub ctx: Box<VmCtx>,
    rstack_raw: *mut u8,
    dstack_raw: *mut u8,
    code_arena: *mut u8,
    code_capacity: usize,
    code_cursor: usize,
    pub trace: bool,
    pub step_limit: Option<u64>,
    pub steps_executed: u64,
}

impl Vm {
    pub fn new() -> Self {
        let rstack_raw = alloc_rw(STACK_ALLOC_BYTES);
        let dstack_raw = alloc_rw(STACK_ALLOC_BYTES);
        let heap_base = alloc_rw(DEFAULT_HEAP_BYTES);
        let code_arena = alloc_rw(DEFAULT_CODE_BYTES);
        assert!(
            !rstack_raw.is_null()
                && !dstack_raw.is_null()
                && !heap_base.is_null()
                && !code_arena.is_null(),
            "mmap allocation failed"
        );

        let rstack_base = unsafe { (rstack_raw as *mut u64).add(STACK_GUARD_WORDS) };
        let dstack_base = unsafe { (dstack_raw as *mut u64).add(STACK_GUARD_WORDS) };

        let mut ivt = [PRIM_NOP; 256];
        for &(byte, id) in DEFAULT_OPS {
            ivt[byte as usize] = id;
        }

        let ctx = Box::new(VmCtx {
            rp: unsafe { rstack_base.sub(1) },
            sp: unsafe { dstack_base.sub(1) },
            rstack_base,
            dstack_base,
            code_base: code_arena,
            heap_base,
            heap_size: DEFAULT_HEAP_BYTES as u64,
            _reserved: 0,
            ivt,
            regs: [0u64; NUM_REGS],
        });

        Self {
            ctx,
            rstack_raw,
            dstack_raw,
            code_arena,
            code_capacity: DEFAULT_CODE_BYTES,
            code_cursor: 0,
            trace: false,
            step_limit: None,
            steps_executed: 0,
        }
    }

    pub fn ctx_ptr(&mut self) -> *mut VmCtx {
        &mut *self.ctx as *mut VmCtx
    }

    pub fn code_arena_range(&self) -> (*mut u8, usize) {
        (self.code_arena, self.code_capacity)
    }

    /// Append raw bytecode into the persistent RW code arena and return its start pointer.
    /// Does not relocate existing chunks, so IVT pointers stay valid across REPL lines.
    pub fn load_chunk(&mut self, bytes: &[u8]) -> Result<*mut u8, String> {
        // Align each chunk to 8 bytes for neatness and readable addresses.
        let aligned = (self.code_cursor + 7) & !7;
        if aligned + bytes.len() > self.code_capacity {
            return Err("code arena exhausted".to_string());
        }
        let start = unsafe { self.code_arena.add(aligned) };
        if !bytes.is_empty() {
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), start, bytes.len());
            }
        }
        if self.code_cursor == 0 {
            self.ctx.code_base = start;
        }
        self.code_cursor = aligned + bytes.len();
        Ok(start)
    }

    /// Load a program into the arena and run it from its start address.
    pub fn load_and_run(&mut self, bytes: &[u8]) -> Result<HaltReason, String> {
        let entry = self.load_chunk(bytes)?;
        Ok(self.run_from(entry))
    }

    /// Inspect current data stack contents (bottom to top).
    pub fn stack_slice(&self) -> &[u64] {
        let sp = self.ctx.sp as isize;
        let base = self.ctx.dstack_base as isize;
        if sp < base {
            return &[];
        }
        let len = ((sp - base) / 8) as usize + 1;
        unsafe { std::slice::from_raw_parts(self.ctx.dstack_base, len) }
    }

    /// Inspect current return stack contents (bottom to top).
    pub fn rstack_slice(&self) -> &[u64] {
        let rp = self.ctx.rp as isize;
        let base = self.ctx.rstack_base as isize;
        if rp < base {
            return &[];
        }
        let len = ((rp - base) / 8) as usize + 1;
        unsafe { std::slice::from_raw_parts(self.ctx.rstack_base, len) }
    }

    pub fn push_data(&mut self, val: u64) {
        unsafe {
            self.ctx.sp = self.ctx.sp.add(1);
            *self.ctx.sp = val;
        }
    }

    pub fn top_data(&self) -> Option<u64> {
        if self.ctx.sp < self.ctx.dstack_base {
            None
        } else {
            Some(unsafe { *self.ctx.sp })
        }
    }

    pub fn run_from(&mut self, entry: *mut u8) -> HaltReason {
        if self.trace || self.step_limit.is_some() {
            self.run_slow(entry)
        } else {
            self.run_fast(entry)
        }
    }

    fn run_fast(&mut self, mut ip: *mut u8) -> HaltReason {
        let ctx_ptr: *mut VmCtx = &mut *self.ctx;
        let dstack_base = unsafe { (*ctx_ptr).dstack_base };
        let dstack_empty = unsafe { dstack_base.sub(1) };
        let rstack_base = unsafe { (*ctx_ptr).rstack_base };
        let ivt_ptr = unsafe { (*ctx_ptr).ivt.as_mut_ptr() };

        // Non-aliasing domain model: sp, rp, and regs[0..16] stay in local CPU registers/L1
        // across the entire dispatch loop without per-op VmCtx memory round-trips.
        let mut sp = unsafe { (*ctx_ptr).sp };
        let mut rp = unsafe { (*ctx_ptr).rp };
        let mut regs = unsafe { (*ctx_ptr).regs };

        macro_rules! sync_back {
            () => {
                unsafe {
                    (*ctx_ptr).sp = sp;
                    (*ctx_ptr).rp = rp;
                    (*ctx_ptr).regs = regs;
                }
            };
        }

        macro_rules! push {
            ($v:expr) => {{
                let val: u64 = $v;
                unsafe {
                    sp = sp.add(1);
                    *sp = val;
                }
            }};
        }

        macro_rules! pop {
            () => {{
                if sp == dstack_empty {
                    sync_back!();
                    return HaltReason::StackUnderflow;
                }
                unsafe {
                    let val = *sp;
                    sp = sp.sub(1);
                    val
                }
            }};
        }

        loop {
            let op = unsafe { *ip };
            ip = unsafe { ip.add(1) };
            let entry = unsafe { *ivt_ptr.add(op as usize) };

            if entry < PRIM_LIMIT {
                match entry {
                    PRIM_NOP => {}
                    PRIM_LIT8 => {
                        let byte = unsafe { *ip } as u64;
                        ip = unsafe { ip.add(1) };
                        push!(byte);
                    }
                    PRIM_SUB => {
                        if sp <= dstack_base {
                            sync_back!();
                            return HaltReason::StackUnderflow;
                        }
                        unsafe {
                            let b = *sp;
                            sp = sp.sub(1);
                            *sp = (*sp).wrapping_sub(b);
                        }
                    }
                    PRIM_XOR => {
                        if sp <= dstack_base {
                            sync_back!();
                            return HaltReason::StackUnderflow;
                        }
                        unsafe {
                            let b = *sp;
                            sp = sp.sub(1);
                            *sp ^= b;
                        }
                    }
                    PRIM_AND => {
                        if sp <= dstack_base {
                            sync_back!();
                            return HaltReason::StackUnderflow;
                        }
                        unsafe {
                            let b = *sp;
                            sp = sp.sub(1);
                            *sp &= b;
                        }
                    }
                    PRIM_SHIFT => {
                        if sp <= dstack_base {
                            sync_back!();
                            return HaltReason::StackUnderflow;
                        }
                        unsafe {
                            let n = *sp as i64;
                            sp = sp.sub(1);
                            *sp = eval_shift(*sp, n);
                        }
                    }
                    PRIM_LOAD8 => {
                        if sp == dstack_empty {
                            sync_back!();
                            return HaltReason::StackUnderflow;
                        }
                        unsafe {
                            let addr = *sp;
                            *sp = *(addr as *const u8) as u64;
                        }
                    }
                    PRIM_STORE8 => {
                        let addr = pop!();
                        let val = pop!();
                        unsafe { *(addr as *mut u8) = val as u8 };
                    }
                    PRIM_LOAD64 => {
                        if sp == dstack_empty {
                            sync_back!();
                            return HaltReason::StackUnderflow;
                        }
                        unsafe {
                            let addr = *sp;
                            *sp = (addr as *const u64).read_unaligned();
                        }
                    }
                    PRIM_STORE64 => {
                        let addr = pop!();
                        let val = pop!();
                        unsafe { (addr as *mut u64).write_unaligned(val) };
                    }
                    PRIM_HERE => {
                        push!(ip as u64);
                    }
                    PRIM_CTX => {
                        unsafe {
                            (*ctx_ptr).sp = sp;
                            (*ctx_ptr).rp = rp;
                        }
                        push!(ctx_ptr as u64);
                    }
                    PRIM_MUTATE => {
                        let off = pop!() as isize;
                        let val = pop!() as u8;
                        unsafe { *ip.offset(off) = val };
                    }
                    PRIM_VIRAL => {
                        let key = pop!() as u8;
                        let len = pop!() as usize;
                        let dst = pop!() as *mut u8;
                        let src = pop!() as *const u8;
                        unsafe { viral_copy_xor(src, dst, len, key) };
                    }
                    PRIM_JUMP => {
                        let rel = unsafe { *ip as i8 } as isize;
                        ip = unsafe { ip.offset(1 + rel) };
                    }
                    PRIM_RET => {
                        if rp < rstack_base {
                            let top = if sp < dstack_base {
                                None
                            } else {
                                Some(unsafe { *sp })
                            };
                            sync_back!();
                            return HaltReason::Returned(top);
                        }
                        unsafe {
                            ip = (*rp) as *mut u8;
                            rp = rp.sub(1);
                        }
                    }
                    PRIM_DUP => {
                        if sp == dstack_empty {
                            sync_back!();
                            return HaltReason::StackUnderflow;
                        }
                        unsafe {
                            let a = *sp;
                            sp = sp.add(1);
                            *sp = a;
                        }
                    }
                    PRIM_SWAP => {
                        if sp <= dstack_base {
                            sync_back!();
                            return HaltReason::StackUnderflow;
                        }
                        unsafe {
                            let b = *sp;
                            let a = *sp.sub(1);
                            *sp = a;
                            *sp.sub(1) = b;
                        }
                    }
                    PRIM_DROP => {
                        if sp == dstack_empty {
                            sync_back!();
                            return HaltReason::StackUnderflow;
                        }
                        unsafe { sp = sp.sub(1) };
                    }
                    PRIM_SYS => {
                        let id = pop!();
                        let mut underflow = false;
                        unsafe {
                            (*ctx_ptr).sp = sp;
                            (*ctx_ptr).rp = rp;
                        }
                        let outcome = unsafe {
                            dispatch_trap(
                                id,
                                || {
                                    let cur_sp = (*ctx_ptr).sp;
                                    if cur_sp == dstack_empty {
                                        underflow = true;
                                        return 0;
                                    }
                                    let val = *cur_sp;
                                    (*ctx_ptr).sp = cur_sp.sub(1);
                                    val
                                },
                                |v| {
                                    let next_sp = (*ctx_ptr).sp.add(1);
                                    (*ctx_ptr).sp = next_sp;
                                    *next_sp = v;
                                },
                            )
                        };
                        sp = unsafe { (*ctx_ptr).sp };
                        if underflow {
                            sync_back!();
                            return HaltReason::StackUnderflow;
                        }
                        if let TrapOutcome::Exit(code) = outcome {
                            sync_back!();
                            return HaltReason::Exited(code);
                        }
                    }
                    PRIM_HOOK => {
                        let op_byte = pop!() as u8;
                        let target = pop!();
                        unsafe { *ivt_ptr.add(op_byte as usize) = target };
                    }
                    PRIM_REG_GET => {
                        let idx = unsafe { *ip & REG_INDEX_MASK } as usize;
                        ip = unsafe { ip.add(1) };
                        push!(unsafe { *regs.get_unchecked(idx) });
                    }
                    PRIM_REG_PUT => {
                        let idx = unsafe { *ip & REG_INDEX_MASK } as usize;
                        ip = unsafe { ip.add(1) };
                        let val = pop!();
                        unsafe { *regs.get_unchecked_mut(idx) = val };
                    }
                    PRIM_OVER => {
                        if sp <= dstack_base {
                            sync_back!();
                            return HaltReason::StackUnderflow;
                        }
                        unsafe {
                            let a = *sp.sub(1);
                            sp = sp.add(1);
                            *sp = a;
                        }
                    }
                    PRIM_POKE => {
                        let addr = pop!();
                        let val = pop!();
                        unsafe { *(addr as *mut u8) = val as u8 };
                    }
                    PRIM_TO_R => {
                        let val = pop!();
                        unsafe {
                            rp = rp.add(1);
                            *rp = val;
                        }
                    }
                    PRIM_FROM_R => {
                        if rp < rstack_base {
                            sync_back!();
                            return HaltReason::StackUnderflow;
                        }
                        let val = unsafe {
                            let v = *rp;
                            rp = rp.sub(1);
                            v
                        };
                        push!(val);
                    }
                    PRIM_VEC => {
                        let op = pop!();
                        let len = pop!();
                        let dst = pop!();
                        let b = pop!();
                        let a = pop!();
                        unsafe {
                            exec_vec_op(a, b, dst, len, op);
                        }
                    }
                    PRIM_MUL => {
                        if sp <= dstack_base {
                            sync_back!();
                            return HaltReason::StackUnderflow;
                        }
                        unsafe {
                            let b = *sp;
                            sp = sp.sub(1);
                            *sp = eval_mul(*sp, b);
                        }
                    }
                    PRIM_UDIVMOD => {
                        if sp <= dstack_base {
                            sync_back!();
                            return HaltReason::StackUnderflow;
                        }
                        unsafe {
                            let b = *sp;
                            let a = *sp.sub(1);
                            let (q, r) = eval_udivmod(a, b);
                            *sp.sub(1) = q;
                            *sp = r;
                        }
                    }
                    PRIM_LOAD32 => {
                        if sp == dstack_empty {
                            sync_back!();
                            return HaltReason::StackUnderflow;
                        }
                        unsafe {
                            let addr = *sp;
                            *sp = (addr as *const u32).read_unaligned() as u64;
                        }
                    }
                    PRIM_STORE32 => {
                        let addr = pop!();
                        let val = pop!();
                        unsafe { (addr as *mut u32).write_unaligned(val as u32) };
                    }
                    _ => {}
                }
            } else {
                // Call hooked user opcode
                unsafe {
                    rp = rp.add(1);
                    *rp = ip as u64;
                }
                ip = entry as *mut u8;
            }
        }
    }

    fn run_slow(&mut self, mut ip: *mut u8) -> HaltReason {
        let trace = self.trace;
        let limit = self.step_limit;
        let ctx_ptr: *mut VmCtx = &mut *self.ctx;
        let dstack_empty = unsafe { (*ctx_ptr).dstack_base.sub(1) };

        macro_rules! push {
            ($v:expr) => {{
                let val: u64 = $v;
                unsafe {
                    let sp = (*ctx_ptr).sp.add(1);
                    (*ctx_ptr).sp = sp;
                    *sp = val;
                }
            }};
        }

        macro_rules! pop {
            () => {{
                unsafe {
                    let sp = (*ctx_ptr).sp;
                    if sp == dstack_empty {
                        return HaltReason::StackUnderflow;
                    }
                    let val = *sp;
                    (*ctx_ptr).sp = sp.sub(1);
                    val
                }
            }};
        }

        loop {
            if let Some(max) = limit {
                if self.steps_executed >= max {
                    return HaltReason::StepLimit;
                }
            }
            self.steps_executed += 1;

            let op_ip = ip;
            let op = unsafe { *ip };
            ip = unsafe { ip.add(1) };
            let entry = unsafe { (*ctx_ptr).ivt[op as usize] };

            if trace {
                let op_ch = if op.is_ascii_graphic() {
                    format!("'{}'", op as char)
                } else {
                    format!("0x{:02x}", op)
                };
                let target = if entry < (PRIM_NAMES.len() as u64) {
                    PRIM_NAMES[entry as usize].to_string()
                } else if entry < PRIM_LIMIT {
                    format!("RSVD({})", entry)
                } else {
                    format!("CALL(0x{:x})", entry)
                };
                let stack_preview = format_stack_preview(ctx_ptr);
                eprintln!(
                    "[trace] ip=0x{:x} op={:<4} -> {:<16} stack={}",
                    op_ip as usize, op_ch, target, stack_preview
                );
            }

            if entry < PRIM_LIMIT {
                match entry {
                    PRIM_NOP => {}
                    PRIM_LIT8 => {
                        let byte = unsafe { *ip } as u64;
                        ip = unsafe { ip.add(1) };
                        push!(byte);
                    }
                    PRIM_SUB => {
                        let b = pop!();
                        let a = pop!();
                        push!(a.wrapping_sub(b));
                    }
                    PRIM_XOR => {
                        let b = pop!();
                        let a = pop!();
                        push!(a ^ b);
                    }
                    PRIM_AND => {
                        let b = pop!();
                        let a = pop!();
                        push!(a & b);
                    }
                    PRIM_SHIFT => {
                        let n = pop!() as i64;
                        let a = pop!();
                        push!(eval_shift(a, n));
                    }
                    PRIM_LOAD8 => {
                        let addr = pop!();
                        let val = unsafe { *(addr as *const u8) } as u64;
                        push!(val);
                    }
                    PRIM_STORE8 => {
                        let addr = pop!();
                        let val = pop!();
                        unsafe { *(addr as *mut u8) = val as u8 };
                    }
                    PRIM_LOAD64 => {
                        let addr = pop!();
                        let val = unsafe { (addr as *const u64).read_unaligned() };
                        push!(val);
                    }
                    PRIM_STORE64 => {
                        let addr = pop!();
                        let val = pop!();
                        unsafe { (addr as *mut u64).write_unaligned(val) };
                    }
                    PRIM_HERE => {
                        push!(ip as u64);
                    }
                    PRIM_CTX => {
                        push!(ctx_ptr as u64);
                    }
                    PRIM_MUTATE => {
                        let off = pop!() as isize;
                        let val = pop!() as u8;
                        unsafe { *ip.offset(off) = val };
                    }
                    PRIM_VIRAL => {
                        let key = pop!() as u8;
                        let len = pop!() as usize;
                        let dst = pop!() as *mut u8;
                        let src = pop!() as *const u8;
                        unsafe { viral_copy_xor(src, dst, len, key) };
                    }
                    PRIM_JUMP => {
                        let rel = unsafe { *ip as i8 } as isize;
                        ip = unsafe { ip.offset(1 + rel) };
                    }
                    PRIM_RET => unsafe {
                        let rp = (*ctx_ptr).rp;
                        if rp < (*ctx_ptr).rstack_base {
                            let top = if (*ctx_ptr).sp < (*ctx_ptr).dstack_base {
                                None
                            } else {
                                Some(*(*ctx_ptr).sp)
                            };
                            return HaltReason::Returned(top);
                        }
                        ip = (*rp) as *mut u8;
                        (*ctx_ptr).rp = rp.sub(1);
                    },
                    PRIM_DUP => {
                        let a = pop!();
                        push!(a);
                        push!(a);
                    }
                    PRIM_SWAP => {
                        let b = pop!();
                        let a = pop!();
                        push!(b);
                        push!(a);
                    }
                    PRIM_DROP => {
                        let _ = pop!();
                    }
                    PRIM_SYS => {
                        let id = pop!();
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
                        if underflow {
                            return HaltReason::StackUnderflow;
                        }
                        if let TrapOutcome::Exit(code) = outcome {
                            return HaltReason::Exited(code);
                        }
                    }
                    PRIM_HOOK => {
                        let op_byte = pop!() as u8;
                        let target = pop!();
                        unsafe { (*ctx_ptr).ivt[op_byte as usize] = target };
                    }
                    PRIM_REG_GET => {
                        let idx = unsafe { *ip & REG_INDEX_MASK } as usize;
                        ip = unsafe { ip.add(1) };
                        push!(unsafe { (*ctx_ptr).regs[idx] });
                    }
                    PRIM_REG_PUT => {
                        let idx = unsafe { *ip & REG_INDEX_MASK } as usize;
                        ip = unsafe { ip.add(1) };
                        let val = pop!();
                        unsafe { (*ctx_ptr).regs[idx] = val };
                    }
                    PRIM_OVER => {
                        let b = pop!();
                        let a = pop!();
                        push!(a);
                        push!(b);
                        push!(a);
                    }
                    PRIM_POKE => {
                        let addr = pop!();
                        let val = pop!();
                        unsafe { *(addr as *mut u8) = val as u8 };
                    }
                    PRIM_TO_R => {
                        let val = pop!();
                        unsafe {
                            let rp = (*ctx_ptr).rp.add(1);
                            (*ctx_ptr).rp = rp;
                            *rp = val;
                        }
                    }
                    PRIM_FROM_R => {
                        let rp = unsafe { (*ctx_ptr).rp };
                        if rp < unsafe { (*ctx_ptr).rstack_base } {
                            return HaltReason::StackUnderflow;
                        }
                        let val = unsafe {
                            let v = *rp;
                            (*ctx_ptr).rp = rp.sub(1);
                            v
                        };
                        push!(val);
                    }
                    PRIM_VEC => {
                        let op = pop!();
                        let len = pop!();
                        let dst = pop!();
                        let b = pop!();
                        let a = pop!();
                        unsafe {
                            exec_vec_op(a, b, dst, len, op);
                        }
                    }
                    PRIM_MUL => {
                        let b = pop!();
                        let a = pop!();
                        push!(eval_mul(a, b));
                    }
                    PRIM_UDIVMOD => {
                        let b = pop!();
                        let a = pop!();
                        let (q, r) = eval_udivmod(a, b);
                        push!(q);
                        push!(r);
                    }
                    PRIM_LOAD32 => {
                        let addr = pop!();
                        let val = unsafe { (addr as *const u32).read_unaligned() } as u64;
                        push!(val);
                    }
                    PRIM_STORE32 => {
                        let addr = pop!();
                        let val = pop!();
                        unsafe { (addr as *mut u32).write_unaligned(val as u32) };
                    }
                    _ => {}
                }
            } else {
                unsafe {
                    let rp = (*ctx_ptr).rp.add(1);
                    (*ctx_ptr).rp = rp;
                    *rp = ip as u64;
                }
                ip = entry as *mut u8;
            }
        }
    }
}

impl Default for Vm {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for Vm {
    fn drop(&mut self) {
        free_rw(self.rstack_raw, STACK_ALLOC_BYTES);
        free_rw(self.dstack_raw, STACK_ALLOC_BYTES);
        free_rw(self.ctx.heap_base, self.ctx.heap_size as usize);
        free_rw(self.code_arena, self.code_capacity);
    }
}

#[inline]
pub unsafe fn viral_copy_xor(src: *const u8, dst: *mut u8, len: usize, key: u8) {
    if len == 0 {
        return;
    }
    if key == 0 {
        unsafe { std::ptr::copy(src, dst, len) };
        return;
    }
    match overlap_copy_dir(src as usize, dst as usize, len) {
        CopyDir::InPlace => {
            let slice = unsafe { std::slice::from_raw_parts_mut(dst, len) };
            viral_xor_inplace(slice, key);
        }
        CopyDir::Backward => {
            let mut i = len;
            while i > 0 {
                i -= 1;
                unsafe { *dst.add(i) = *src.add(i) ^ key };
            }
        }
        CopyDir::Forward => {
            for i in 0..len {
                unsafe { *dst.add(i) = *src.add(i) ^ key };
            }
        }
        CopyDir::NonOverlapping => {
            let src_s = unsafe { std::slice::from_raw_parts(src, len) };
            let dst_s = unsafe { std::slice::from_raw_parts_mut(dst, len) };
            viral_copy_xor_slice(src_s, dst_s, key);
        }
    }
}

fn format_stack_preview(ctx_ptr: *const VmCtx) -> String {
    unsafe {
        let sp = (*ctx_ptr).sp as isize;
        let base = (*ctx_ptr).dstack_base as isize;
        if sp < base {
            return "[]".to_string();
        }
        let len = ((sp - base) / 8) as usize + 1;
        let slice = std::slice::from_raw_parts((*ctx_ptr).dstack_base, len);
        let start = len.saturating_sub(6);
        let mut out = String::from("[");
        if start > 0 {
            out.push_str(".., ");
        }
        for (i, &v) in slice[start..].iter().enumerate() {
            if i > 0 {
                out.push_str(", ");
            }
            out.push_str(&format!("{}", v as i64));
        }
        out.push(']');
        out
    }
}
