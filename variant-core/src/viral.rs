/// Pure, safe viral copy/XOR logic (`v` primitive).

/// Overlap-safe copy direction chosen for `viral_copy_xor(src, dst, len, key)`.
#[cfg_attr(not(hax), derive(Debug))]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum CopyDir {
    InPlace,
    Backward,
    Forward,
    NonOverlapping,
}

/// Choose an overlap-safe traversal order for copying `len` bytes from `src` to `dst`.
#[inline(always)]
pub fn overlap_copy_dir(src: usize, dst: usize, len: usize) -> CopyDir {
    if dst == src {
        CopyDir::InPlace
    } else if dst > src && dst < src.saturating_add(len) {
        CopyDir::Backward
    } else if src > dst && src < dst.saturating_add(len) {
        CopyDir::Forward
    } else {
        CopyDir::NonOverlapping
    }
}

/// Single-byte XOR transform used by the `v` (viral) primitive.
#[inline(always)]
pub fn xor_byte(b: u8, key: u8) -> u8 {
    b ^ key
}

/// In-place viral XOR over a mutable byte slice.
pub fn viral_xor_inplace(buf: &mut [u8], key: u8) {
    let mut i: usize = 0;
    while i < buf.len() {
        buf[i] = xor_byte(buf[i], key);
        i += 1;
    }
}

/// Non-overlapping viral copy + XOR between two slices of length `min(src.len(), dst.len())`.
pub fn viral_copy_xor_slice(src: &[u8], dst: &mut [u8], key: u8) {
    let len = if src.len() < dst.len() {
        src.len()
    } else {
        dst.len()
    };
    let mut i: usize = 0;
    while i < len {
        dst[i] = xor_byte(src[i], key);
        i += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_viral_involution_and_overlap() {
        let mut buf = [0x10u8, 0x20, 0x30, 0xFF, 0x00];
        let orig = buf;
        viral_xor_inplace(&mut buf, 0x5A);
        viral_xor_inplace(&mut buf, 0x5A);
        assert_eq!(buf, orig);

        assert_eq!(overlap_copy_dir(100, 100, 16), CopyDir::InPlace);
        assert_eq!(overlap_copy_dir(100, 104, 16), CopyDir::Backward);
        assert_eq!(overlap_copy_dir(104, 100, 16), CopyDir::Forward);
        assert_eq!(overlap_copy_dir(100, 200, 16), CopyDir::NonOverlapping);
    }
}
