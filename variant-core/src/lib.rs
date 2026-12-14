#![forbid(unsafe_code)]

pub mod alu;
pub mod guard;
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

pub const PRIM_LIMIT: u64 = 32;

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
];

/// Returns `true` iff an IVT entry encodes a built-in VM primitive sentinel
/// rather than a user-defined bytecode address.
#[inline(always)]
pub fn is_primitive_entry(ivt_entry: u64) -> bool {
    ivt_entry < PRIM_LIMIT
}
