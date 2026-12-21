#![forbid(unsafe_code)]

pub mod alu;
pub mod guard;
pub mod pcc;
pub mod semantics;
pub mod viral;

pub const PRIM_NOP: u64 = 0;
pub const PRIM_LIT8: u64 = 1;
pub const PRIM_SUB: u64 = 2;
pub const PRIM_XOR: u64 = 3;
pub const PRIM_AND: u64 = 4;
pub const PRIM_SHIFT: u64 = 5;
pub const PRIM_LOAD8: u64 = 6;
pub const PRIM_STORE8: u64 = 7;
pub const PRIM_LOAD64: u64 = 8;
pub const PRIM_STORE64: u64 = 9;
pub const PRIM_HERE: u64 = 10;
pub const PRIM_CTX: u64 = 11;
pub const PRIM_MUTATE: u64 = 12;
pub const PRIM_VIRAL: u64 = 13;
pub const PRIM_JUMP: u64 = 14;
pub const PRIM_RET: u64 = 15;
pub const PRIM_DUP: u64 = 16;
pub const PRIM_SWAP: u64 = 17;
pub const PRIM_DROP: u64 = 18;
pub const PRIM_SYS: u64 = 19;
pub const PRIM_HOOK: u64 = 20;
pub const PRIM_REG_GET: u64 = 21;
pub const PRIM_REG_PUT: u64 = 22;
pub const PRIM_OVER: u64 = 23;
pub const PRIM_POKE: u64 = 24;
pub const PRIM_TO_R: u64 = 25;
pub const PRIM_FROM_R: u64 = 26;
pub const PRIM_VEC: u64 = 27;
pub const PRIM_MUL: u64 = 28;
pub const PRIM_UDIVMOD: u64 = 29;
pub const PRIM_LOAD32: u64 = 30;
pub const PRIM_STORE32: u64 = 31;

pub const PRIM_LIMIT: u64 = 32;
pub const NUM_REGS: usize = 16;
pub const HW_REG_COUNT: usize = 4;
pub const REG_INDEX_MASK: u8 = 0x0F;

/// Block-vector (`V`) operation mode codes (`( a, b, dst, len, op -- )`):
pub const VEC_F64_ADD: u64 = 0;
pub const VEC_F64_MUL: u64 = 1;
pub const VEC_F64_AXPY: u64 = 2;
pub const VEC_F64_DOT: u64 = 3;
pub const VEC_F64_SCALE: u64 = 4;
pub const VEC_F64_RELU: u64 = 5;
pub const VEC_F64_GEMM: u64 = 6;
pub const VEC_F32_AXPY: u64 = 7;
pub const VEC_F32_DOT: u64 = 8;
pub const VEC_F32_GEMM: u64 = 9;
pub const VEC_F64_EXP: u64 = 10;
pub const VEC_F64_RSQRT: u64 = 11;
pub const VEC_F32_ADD: u64 = 12;
pub const VEC_F32_MUL: u64 = 13;
pub const VEC_F32_SCALE: u64 = 14;
pub const VEC_F32_RELU: u64 = 15;
pub const VEC_F32_EXP: u64 = 16;
pub const VEC_F32_RSQRT: u64 = 17;
pub const VEC_F64_SUM: u64 = 18;
pub const VEC_F64_MAX: u64 = 19;
pub const VEC_F32_SUM: u64 = 20;
pub const VEC_F32_MAX: u64 = 21;
pub const VEC_OP_COUNT: u64 = 22;
pub const VEC_MODE_MASK: u64 = 0x1F;
pub const VEC_FLAG_ZERO_C: u64 = 0x20;
pub const VEC_FLAG_TRANS_A: u64 = 0x40;
pub const VEC_FLAG_TRANS_B: u64 = 0x80;
pub const VEC_GEMM_FLAGS_MASK: u64 = VEC_FLAG_ZERO_C | VEC_FLAG_TRANS_A | VEC_FLAG_TRANS_B;
pub const VEC_F64_GEMM_SET: u64 = VEC_F64_GEMM | VEC_FLAG_ZERO_C; // 38
pub const VEC_F32_GEMM_SET: u64 = VEC_F32_GEMM | VEC_FLAG_ZERO_C; // 41

pub const DEFAULT_OPS: &[(u8, u64)] = &[
    (0x00, PRIM_NOP),
    (b'.', PRIM_NOP),
    (b'#', PRIM_LIT8),
    (b'-', PRIM_SUB),
    (b'^', PRIM_XOR),
    (b'&', PRIM_AND),
    (b'>', PRIM_SHIFT),
    (b'@', PRIM_LOAD8),
    (b'!', PRIM_STORE8),
    (b'[', PRIM_LOAD64),
    (b']', PRIM_STORE64),
    (b'$', PRIM_HERE),
    (b'%', PRIM_CTX),
    (b'm', PRIM_MUTATE),
    (b'v', PRIM_VIRAL),
    (b'j', PRIM_JUMP),
    (b';', PRIM_RET),
    (b'd', PRIM_DUP),
    (b'x', PRIM_SWAP),
    (b'p', PRIM_DROP),
    (b'~', PRIM_SYS),
    (b'k', PRIM_HOOK),
    (b'r', PRIM_REG_GET),
    (b'w', PRIM_REG_PUT),
    (b'o', PRIM_OVER),
    (b'q', PRIM_POKE),
    (b't', PRIM_TO_R),
    (b'f', PRIM_FROM_R),
    (b'V', PRIM_VEC),
    (b'*', PRIM_MUL),
    (b'/', PRIM_UDIVMOD),
    (b'|', PRIM_LOAD32),
    (b'=', PRIM_STORE32),
];

/// Returns `true` iff an IVT entry encodes a built-in VM primitive sentinel
/// rather than a user-defined bytecode address.
#[inline(always)]
pub fn is_primitive_entry(ivt_entry: u64) -> bool {
    ivt_entry < PRIM_LIMIT
}
