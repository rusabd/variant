use std::ffi::c_void;

pub const PROT_NONE: i32 = 0x0;
pub const PROT_READ: i32 = 0x1;
pub const PROT_WRITE: i32 = 0x2;
pub const PROT_EXEC: i32 = 0x4;
pub const MAP_PRIVATE: i32 = 0x02;
pub const MAP_ANONYMOUS: i32 = 0x20;
pub const MAP_FAILED: *mut c_void = usize::MAX as *mut c_void;
pub const RTLD_LAZY: i32 = 0x00001;
const PAGE_BYTES: usize = 4096;
#[cfg(target_os = "linux")]
const MADV_WILLNEED: i32 = 3;
#[cfg(target_os = "linux")]
const MADV_HUGEPAGE: i32 = 14;
const HUGEPAGE_BYTES: usize = 2 * 1024 * 1024;

unsafe extern "C" {
    fn read(fd: i32, buf: *mut c_void, count: usize) -> isize;
    fn write(fd: i32, buf: *const c_void, count: usize) -> isize;
    fn mmap(
        addr: *mut c_void,
        length: usize,
        prot: i32,
        flags: i32,
        fd: i32,
        offset: isize,
    ) -> *mut c_void;
    fn munmap(addr: *mut c_void, length: usize) -> i32;
    fn mprotect(addr: *mut c_void, length: usize, prot: i32) -> i32;
    #[cfg(target_os = "linux")]
    fn madvise(addr: *mut c_void, length: usize, advice: i32) -> i32;
    fn syscall(number: i64, ...) -> i64;
    fn dlopen(filename: *const i8, flag: i32) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const i8) -> *mut c_void;
}

/// Allocate `size` zeroed bytes of raw RW memory via `mmap` with a trailing `PROT_NONE` guard page.
/// Returns null on failure or if `size == 0`.
pub fn alloc_rw(size: usize) -> *mut u8 {
    alloc_mmap(size, PROT_READ | PROT_WRITE)
}

/// Allocate `size` zeroed bytes of raw RWX memory via `mmap` (for JIT code emission).
pub fn alloc_rwx(size: usize) -> *mut u8 {
    alloc_mmap(size, PROT_READ | PROT_WRITE | PROT_EXEC)
}

fn alloc_mmap(size: usize, prot: i32) -> *mut u8 {
    if size == 0 {
        return std::ptr::null_mut();
    }
    // For >= 2 MiB RW data allocations on Linux, 2 MiB-align the virtual range and opt into
    // Transparent Huge Pages (MADV_HUGEPAGE) so 100% of data pages map via 2 MiB PMD TLB entries,
    // followed immediately by a 4 KiB `PROT_NONE` guard page to trap out-of-bounds accesses.
    #[cfg(target_os = "linux")]
    if size >= HUGEPAGE_BYTES && (prot & PROT_EXEC) == 0 {
        let aligned_size = (size + HUGEPAGE_BYTES - 1) & !(HUGEPAGE_BYTES - 1);
        if let Some((mapped_body, reserve)) = aligned_size
            .checked_add(PAGE_BYTES)
            .and_then(|mb| mb.checked_add(HUGEPAGE_BYTES).map(|r| (mb, r)))
        {
            let raw = unsafe {
                mmap(
                    std::ptr::null_mut(),
                    reserve,
                    prot,
                    MAP_PRIVATE | MAP_ANONYMOUS,
                    -1,
                    0,
                )
            };
            if raw != MAP_FAILED {
                let raw_addr = raw as usize;
                let base = (raw_addr + HUGEPAGE_BYTES - 1) & !(HUGEPAGE_BYTES - 1);
                let prefix = base - raw_addr;
                let suffix = (raw_addr + reserve) - (base + mapped_body);
                unsafe {
                    if prefix > 0 {
                        munmap(raw, prefix);
                    }
                    if suffix > 0 {
                        munmap((base + mapped_body) as *mut c_void, suffix);
                    }
                    let _ = madvise(base as *mut c_void, aligned_size, MADV_HUGEPAGE);
                    let _ = mprotect((base + aligned_size) as *mut c_void, PAGE_BYTES, PROT_NONE);
                }
                return base as *mut u8;
            }
        }
    }
    let Some(page_aligned) = size
        .checked_add(PAGE_BYTES - 1)
        .map(|n| n & !(PAGE_BYTES - 1))
    else {
        return std::ptr::null_mut();
    };
    let Some(total_len) = page_aligned.checked_add(PAGE_BYTES) else {
        return std::ptr::null_mut();
    };
    let ptr = unsafe {
        mmap(
            std::ptr::null_mut(),
            total_len,
            prot,
            MAP_PRIVATE | MAP_ANONYMOUS,
            -1,
            0,
        )
    };
    if ptr == MAP_FAILED {
        std::ptr::null_mut()
    } else {
        unsafe {
            let _ = mprotect(
                (ptr as *mut u8).add(page_aligned) as *mut c_void,
                PAGE_BYTES,
                PROT_NONE,
            );
        }
        ptr as *mut u8
    }
}

/// Release an `mmap` region (including its trailing guard page) allocated by `alloc_rw`/`alloc_rwx`.
pub fn free_rw(ptr: *mut u8, size: usize) -> i32 {
    if ptr.is_null() || size == 0 {
        return 0;
    }
    #[cfg(target_os = "linux")]
    let body_len = if size >= HUGEPAGE_BYTES && (ptr as usize) % HUGEPAGE_BYTES == 0 {
        (size + HUGEPAGE_BYTES - 1) & !(HUGEPAGE_BYTES - 1)
    } else {
        (size + PAGE_BYTES - 1) & !(PAGE_BYTES - 1)
    };
    #[cfg(not(target_os = "linux"))]
    let body_len = (size + PAGE_BYTES - 1) & !(PAGE_BYTES - 1);
    unsafe { munmap(ptr as *mut c_void, body_len.saturating_add(PAGE_BYTES)) }
}

/// Map `size` bytes of an open file descriptor `fd` read-only via `mmap(PROT_READ, MAP_PRIVATE)`.
/// Calls `madvise(MADV_WILLNEED)` on Linux to pre-fault pages into RAM without disk duplication.
pub fn mmap_file_ro(fd: i32, size: usize) -> *mut u8 {
    if fd < 0 || size == 0 {
        return std::ptr::null_mut();
    }
    let ptr = unsafe {
        mmap(
            std::ptr::null_mut(),
            size,
            PROT_READ,
            MAP_PRIVATE,
            fd,
            0,
        )
    };
    if ptr == MAP_FAILED {
        std::ptr::null_mut()
    } else {
        #[cfg(target_os = "linux")]
        unsafe {
            let _ = madvise(ptr, size, MADV_WILLNEED);
        }
        ptr as *mut u8
    }
}

/// Unmap a read-only file mapping created by `mmap_file_ro`.
pub fn munmap_file(ptr: *mut u8, size: usize) -> i32 {
    if ptr.is_null() || size == 0 {
        return 0;
    }
    unsafe { munmap(ptr as *mut c_void, size) }
}

pub enum TrapOutcome {
    Continue,
    Exit(i32),
}

/// Execute host trap `~`.
/// Pops arguments and pushes the result using the provided pop/push closures.
pub unsafe fn dispatch_trap<Pop, Push>(
    id: u64,
    mut pop: Pop,
    mut push: Push,
) -> TrapOutcome
where
    Pop: FnMut() -> u64,
    Push: FnMut(u64),
{
    match id {
        // 0: exit(code)
        0 => {
            let code = pop() as i32;
            TrapOutcome::Exit(code)
        }
        // 1: read(fd, buf, len) -> n
        1 => {
            let len = pop() as usize;
            let buf = pop() as *mut c_void;
            let fd = pop() as i32;
            let res = unsafe { read(fd, buf, len) };
            push(res as u64);
            TrapOutcome::Continue
        }
        // 2: write(fd, buf, len) -> n
        2 => {
            let len = pop() as usize;
            let buf = pop() as *const c_void;
            let fd = pop() as i32;
            let res = unsafe { write(fd, buf, len) };
            push(res as u64);
            TrapOutcome::Continue
        }
        // 3: alloc(size) -> ptr
        3 => {
            let size = pop() as usize;
            let ptr = alloc_rw(size);
            push(ptr as u64);
            TrapOutcome::Continue
        }
        // 4: free(ptr, size) -> res
        4 => {
            let size = pop() as usize;
            let ptr = pop() as *mut u8;
            let res = free_rw(ptr, size);
            push(res as i64 as u64);
            TrapOutcome::Continue
        }
        // 5: raw Linux syscall(a0, a1, a2, a3, a4, a5, nr) -> res
        5 => {
            let nr = pop() as i64;
            let a5 = pop();
            let a4 = pop();
            let a3 = pop();
            let a2 = pop();
            let a1 = pop();
            let a0 = pop();
            let res = unsafe { syscall(nr, a0, a1, a2, a3, a4, a5) };
            push(res as u64);
            TrapOutcome::Continue
        }
        // 6: dlopen(cstr_ptr) -> handle
        6 => {
            let path = pop() as *const i8;
            let handle = unsafe { dlopen(path, RTLD_LAZY) };
            push(handle as u64);
            TrapOutcome::Continue
        }
        // 7: dlsym(handle, cstr_ptr) -> fn_ptr
        7 => {
            let sym = pop() as *const i8;
            let handle = pop() as *mut c_void;
            let ptr = unsafe { dlsym(handle, sym) };
            push(ptr as u64);
            TrapOutcome::Continue
        }
        // 8: ccall(a0..aN, nargs, fn_ptr) -> res
        8 => {
            let fn_ptr = pop() as usize;
            let nargs = pop();
            let res = unsafe {
                match nargs {
                    0 => {
                        let f: extern "C" fn() -> u64 = std::mem::transmute(fn_ptr);
                        f()
                    }
                    1 => {
                        let a0 = pop();
                        let f: extern "C" fn(u64) -> u64 = std::mem::transmute(fn_ptr);
                        f(a0)
                    }
                    2 => {
                        let a1 = pop();
                        let a0 = pop();
                        let f: extern "C" fn(u64, u64) -> u64 = std::mem::transmute(fn_ptr);
                        f(a0, a1)
                    }
                    3 => {
                        let a2 = pop();
                        let a1 = pop();
                        let a0 = pop();
                        let f: extern "C" fn(u64, u64, u64) -> u64 = std::mem::transmute(fn_ptr);
                        f(a0, a1, a2)
                    }
                    4 => {
                        let a3 = pop();
                        let a2 = pop();
                        let a1 = pop();
                        let a0 = pop();
                        let f: extern "C" fn(u64, u64, u64, u64) -> u64 =
                            std::mem::transmute(fn_ptr);
                        f(a0, a1, a2, a3)
                    }
                    5 => {
                        let a4 = pop();
                        let a3 = pop();
                        let a2 = pop();
                        let a1 = pop();
                        let a0 = pop();
                        let f: extern "C" fn(u64, u64, u64, u64, u64) -> u64 =
                            std::mem::transmute(fn_ptr);
                        f(a0, a1, a2, a3, a4)
                    }
                    6 => {
                        let a5 = pop();
                        let a4 = pop();
                        let a3 = pop();
                        let a2 = pop();
                        let a1 = pop();
                        let a0 = pop();
                        let f: extern "C" fn(u64, u64, u64, u64, u64, u64) -> u64 =
                            std::mem::transmute(fn_ptr);
                        f(a0, a1, a2, a3, a4, a5)
                    }
                    _ => u64::MAX,
                }
            };
            push(res);
            TrapOutcome::Continue
        }
        // 9: mmap_file_ro(fd, size) -> ptr
        9 => {
            let size = pop() as usize;
            let fd = pop() as i32;
            let ptr = mmap_file_ro(fd, size);
            push(ptr as u64);
            TrapOutcome::Continue
        }
        // 10: munmap_file(ptr, size) -> res
        10 => {
            let size = pop() as usize;
            let ptr = pop() as *mut u8;
            let res = munmap_file(ptr, size);
            push(res as i64 as u64);
            TrapOutcome::Continue
        }
        _ => {
            push(u64::MAX);
            TrapOutcome::Continue
        }
    }
}
