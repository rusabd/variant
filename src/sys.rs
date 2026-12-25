use std::ffi::c_void;

pub const PROT_NONE: i32 = 0x0;
pub const PROT_READ: i32 = 0x1;
pub const PROT_WRITE: i32 = 0x2;
pub const PROT_EXEC: i32 = 0x4;
pub const MAP_PRIVATE: i32 = 0x02;
#[cfg(target_os = "macos")]
pub const MAP_ANONYMOUS: i32 = 0x1000;
#[cfg(not(target_os = "macos"))]
pub const MAP_ANONYMOUS: i32 = 0x20;
#[cfg(target_os = "macos")]
const MAP_JIT: i32 = 0x0800;
pub const MAP_FAILED: *mut c_void = usize::MAX as *mut c_void;
pub const RTLD_LAZY: i32 = 0x00001;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
const PAGE_BYTES: usize = 16384;
#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
const PAGE_BYTES: usize = 4096;
#[cfg(target_os = "macos")]
const MADV_SEQUENTIAL: i32 = 2;
#[cfg(any(target_os = "linux", target_os = "macos"))]
const MADV_WILLNEED: i32 = 3;
#[cfg(target_os = "macos")]
const MADV_DONTNEED: i32 = 4;
#[cfg(target_os = "macos")]
const F_RDAHEAD: i32 = 45;
#[cfg(target_os = "linux")]
const MADV_HUGEPAGE: i32 = 14;
#[cfg(target_os = "linux")]
const HUGEPAGE_BYTES: usize = 2 * 1024 * 1024;

#[cfg(target_os = "macos")]
#[repr(C)]
struct Timespec {
    tv_sec: i64,
    tv_nsec: i64,
}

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
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    fn madvise(addr: *mut c_void, length: usize, advice: i32) -> i32;
    #[cfg(target_os = "macos")]
    fn fcntl(fd: i32, cmd: i32, ...) -> i32;
    #[cfg(target_os = "macos")]
    fn sysctlbyname(
        name: *const i8,
        oldp: *mut c_void,
        oldlenp: *mut usize,
        newp: *mut c_void,
        newlen: usize,
    ) -> i32;
    #[cfg(not(target_os = "macos"))]
    fn syscall(number: i64, ...) -> i64;
    #[cfg(target_os = "macos")]
    fn open(path: *const i8, oflag: i32, ...) -> i32;
    #[cfg(target_os = "macos")]
    fn close(fd: i32) -> i32;
    #[cfg(target_os = "macos")]
    fn lseek(fd: i32, offset: i64, whence: i32) -> i64;
    #[cfg(target_os = "macos")]
    fn clock_gettime(clk_id: i32, tp: *mut Timespec) -> i32;
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    fn pthread_jit_write_protect_np(enabled: i32);
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    fn sys_icache_invalidate(start: *mut c_void, len: usize);
    fn dlopen(filename: *const i8, flag: i32) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const i8) -> *mut c_void;
}

/// Switch current thread's MAP_JIT permissions to writable (Apple Silicon W^X).
#[inline]
pub fn jit_write_enable() {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    unsafe {
        pthread_jit_write_protect_np(0);
    }
}

/// Switch current thread's MAP_JIT permissions to executable (Apple Silicon W^X).
#[inline]
pub fn jit_exec_enable() {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    unsafe {
        pthread_jit_write_protect_np(1);
    }
}

/// Flush instruction cache for freshly emitted JIT code on ARM64.
#[inline]
pub fn jit_icache_invalidate(ptr: *mut u8, len: usize) {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    unsafe {
        if !ptr.is_null() && len > 0 {
            sys_icache_invalidate(ptr as *mut c_void, len);
        }
    }
    #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
    {
        let _ = (ptr, len);
    }
}

/// Allocate `size` zeroed bytes of raw RW memory via `mmap` with a trailing `PROT_NONE` guard page.
/// Returns null on failure or if `size == 0`.
pub fn alloc_rw(size: usize) -> *mut u8 {
    alloc_mmap(size, PROT_READ | PROT_WRITE)
}

/// Allocate `size` zeroed bytes of raw RWX memory via `mmap` (for JIT code emission).
pub fn alloc_rwx(size: usize) -> *mut u8 {
    #[cfg(target_os = "macos")]
    {
        if size == 0 {
            return std::ptr::null_mut();
        }
        let Some(page_aligned) = size
            .checked_add(PAGE_BYTES - 1)
            .map(|n| n & !(PAGE_BYTES - 1))
        else {
            return std::ptr::null_mut();
        };
        let ptr = unsafe {
            mmap(
                std::ptr::null_mut(),
                page_aligned,
                PROT_READ | PROT_WRITE | PROT_EXEC,
                MAP_PRIVATE | MAP_ANONYMOUS | MAP_JIT,
                -1,
                0,
            )
        };
        if ptr == MAP_FAILED {
            std::ptr::null_mut()
        } else {
            ptr as *mut u8
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        alloc_mmap(size, PROT_READ | PROT_WRITE | PROT_EXEC)
    }
}

/// Release a JIT RWX region allocated by `alloc_rwx`.
pub fn free_rwx(ptr: *mut u8, size: usize) -> i32 {
    #[cfg(target_os = "macos")]
    {
        if ptr.is_null() || size == 0 {
            return 0;
        }
        let page_aligned = (size + PAGE_BYTES - 1) & !(PAGE_BYTES - 1);
        unsafe { munmap(ptr as *mut c_void, page_aligned) }
    }
    #[cfg(not(target_os = "macos"))]
    {
        free_rw(ptr, size)
    }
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

#[cfg(target_os = "macos")]
mod macos_mmap_stream {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::OnceLock;

    static TAIL_START: AtomicUsize = AtomicUsize::new(0);
    static TAIL_END: AtomicUsize = AtomicUsize::new(0);

    pub fn host_ram_bytes() -> usize {
        static RAM: OnceLock<usize> = OnceLock::new();
        *RAM.get_or_init(|| {
            let mut mem: u64 = 0;
            let mut len = std::mem::size_of::<u64>();
            let rc = unsafe {
                sysctlbyname(
                    b"hw.memsize\0".as_ptr() as *const i8,
                    &mut mem as *mut u64 as *mut c_void,
                    &mut len,
                    std::ptr::null_mut(),
                    0,
                )
            };
            if rc == 0 && mem > 0 { mem as usize } else { 0 }
        })
    }

    pub fn register_oversized_mapping(fd: i32, ptr: *mut u8, size: usize) {
        let ram = host_ram_bytes();
        if ram == 0 || size <= (ram * 65) / 100 {
            return;
        }
        // Oversized model (e.g. 15.4 GiB 27B on an 18 GiB Mac): keep the first ~40% of RAM hot
        // (MRU resident, zero disk re-reads) and stream only the tail with clustered NVMe readahead.
        let keep_bytes = std::env::var("VARIANT_MMAP_KEEP_MB")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .map(|mb| mb.saturating_mul(1024 * 1024))
            .unwrap_or((ram * 40) / 100);
        let keep_aligned = (keep_bytes.min(size)) & !(PAGE_BYTES - 1);
        unsafe {
            let _ = fcntl(fd, F_RDAHEAD, 1i32);
            if keep_aligned < size {
                let tail_ptr = ptr.add(keep_aligned);
                let tail_len = size - keep_aligned;
                let _ = madvise(tail_ptr as *mut c_void, tail_len, MADV_SEQUENTIAL);
                TAIL_START.store(tail_ptr as usize, Ordering::Relaxed);
                TAIL_END.store(tail_ptr as usize + tail_len, Ordering::Relaxed);
            }
        }
    }

    pub fn unregister_mapping(ptr: *mut u8, size: usize) {
        let base = ptr as usize;
        let ts = TAIL_START.load(Ordering::Relaxed);
        if ts >= base && ts < base.saturating_add(size) {
            TAIL_START.store(0, Ordering::Relaxed);
            TAIL_END.store(0, Ordering::Relaxed);
        }
    }

    #[inline]
    pub fn in_oversized_tail(addr: usize, len: usize) -> Option<(usize, usize)> {
        let ts = TAIL_START.load(Ordering::Relaxed);
        if ts == 0 {
            return None;
        }
        let te = TAIL_END.load(Ordering::Relaxed);
        let end = addr.saturating_add(len);
        if end <= ts || addr >= te {
            return None;
        }
        let lo = addr.max(ts) & !(PAGE_BYTES - 1);
        let hi = (end.min(te) + PAGE_BYTES - 1) & !(PAGE_BYTES - 1);
        if hi > lo { Some((lo, hi - lo)) } else { None }
    }
}

/// Hint the OS to cluster-prefetch an oversized weight tensor before reading it.
#[inline]
pub fn mmap_stream_willneed(ptr: *const u8, len: usize) {
    #[cfg(target_os = "macos")]
    if len >= 256 * 1024 {
        if let Some((lo, bytes)) = macos_mmap_stream::in_oversized_tail(ptr as usize, len) {
            unsafe {
                let _ = madvise(lo as *mut c_void, bytes, MADV_WILLNEED);
            }
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (ptr, len);
    }
}

/// Hint the OS that an oversized tail weight tensor was just consumed (MRU eviction, protects hot layers).
#[inline]
pub fn mmap_stream_done(ptr: *const u8, len: usize) {
    #[cfg(target_os = "macos")]
    if len >= 256 * 1024 {
        if let Some((lo, bytes)) = macos_mmap_stream::in_oversized_tail(ptr as usize, len) {
            unsafe {
                let _ = madvise(lo as *mut c_void, bytes, MADV_DONTNEED);
            }
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (ptr, len);
    }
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
        #[cfg(target_os = "macos")]
        macos_mmap_stream::register_oversized_mapping(fd, ptr as *mut u8, size);
        ptr as *mut u8
    }
}

/// Unmap a read-only file mapping created by `mmap_file_ro`.
pub fn munmap_file(ptr: *mut u8, size: usize) -> i32 {
    if ptr.is_null() || size == 0 {
        return 0;
    }
    #[cfg(target_os = "macos")]
    macos_mmap_stream::unregister_mapping(ptr, size);
    unsafe { munmap(ptr as *mut c_void, size) }
}

#[cfg(target_os = "macos")]
mod macos_compat {
    use super::*;
    use std::collections::HashMap;
    use std::ffi::CStr;
    use std::os::unix::ffi::OsStrExt;
    use std::sync::{Mutex, OnceLock};

    const VFD_BASE: i32 = 1_000_000;

    struct VirtualFdTable {
        next_fd: i32,
        files: HashMap<i32, (Vec<u8>, usize)>,
    }

    fn vfd_table() -> &'static Mutex<VirtualFdTable> {
        static TABLE: OnceLock<Mutex<VirtualFdTable>> = OnceLock::new();
        TABLE.get_or_init(|| {
            Mutex::new(VirtualFdTable {
                next_fd: VFD_BASE,
                files: HashMap::new(),
            })
        })
    }

    fn build_environ_bytes() -> Vec<u8> {
        // Put Variant/LLM config keys first so they are never truncated by fixed 64 KiB readers.
        const PRIORITY: &[&str] = &[
            "MODEL",
            "DRAFT_MODEL",
            "DRAFT_K",
            "PROMPT",
            "CTX",
            "MAX_TOKENS",
            "TEMP",
            "THINK",
            "VARIANT_THREADS",
        ];
        let mut out = Vec::with_capacity(4096);
        let vars: Vec<(std::ffi::OsString, std::ffi::OsString)> = std::env::vars_os().collect();
        for &key in PRIORITY {
            for (k, v) in &vars {
                if k.as_bytes() == key.as_bytes() {
                    out.extend_from_slice(k.as_bytes());
                    out.push(b'=');
                    out.extend_from_slice(v.as_bytes());
                    out.push(0);
                }
            }
        }
        for (k, v) in &vars {
            let kb = k.as_bytes();
            if PRIORITY.iter().any(|p| p.as_bytes() == kb) {
                continue;
            }
            out.extend_from_slice(kb);
            out.push(b'=');
            out.extend_from_slice(v.as_bytes());
            out.push(0);
        }
        out
    }

    pub fn try_read_vfd(fd: i32, buf: *mut c_void, count: usize) -> Option<isize> {
        if fd < VFD_BASE {
            return None;
        }
        let mut tbl = vfd_table().lock().unwrap();
        let Some((data, pos)) = tbl.files.get_mut(&fd) else {
            return Some(-1);
        };
        if *pos >= data.len() || count == 0 {
            return Some(0);
        }
        let avail = data.len() - *pos;
        let n = avail.min(count);
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr().add(*pos), buf as *mut u8, n);
        }
        *pos += n;
        Some(n as isize)
    }

    pub fn try_close_vfd(fd: i32) -> Option<i32> {
        if fd < VFD_BASE {
            return None;
        }
        let mut tbl = vfd_table().lock().unwrap();
        if tbl.files.remove(&fd).is_some() {
            Some(0)
        } else {
            Some(-1)
        }
    }

    fn translate_linux_open_flags(linux_flags: i32) -> i32 {
        let mut mac_flags = linux_flags & 0x3; // O_RDONLY(0), O_WRONLY(1), O_RDWR(2)
        if (linux_flags & 0x0040) != 0 {
            mac_flags |= 0x0200; // O_CREAT
        }
        if (linux_flags & 0x0080) != 0 {
            mac_flags |= 0x0800; // O_EXCL
        }
        if (linux_flags & 0x0200) != 0 {
            mac_flags |= 0x0400; // O_TRUNC
        }
        if (linux_flags & 0x0400) != 0 {
            mac_flags |= 0x0008; // O_APPEND
        }
        if (linux_flags & 0x0800) != 0 {
            mac_flags |= 0x0004; // O_NONBLOCK
        }
        if (linux_flags & 0x80000) != 0 {
            mac_flags |= 0x1000000; // O_CLOEXEC
        }
        mac_flags
    }

    pub unsafe fn linux_syscall_emulate(
        nr: i64,
        a0: u64,
        a1: u64,
        a2: u64,
        a3: u64,
        _a4: u64,
        _a5: u64,
    ) -> i64 {
        match nr {
            // Linux SYS_read (0): read(fd, buf, count)
            0 => {
                let fd = a0 as i32;
                let buf = a1 as *mut c_void;
                let count = a2 as usize;
                if let Some(n) = try_read_vfd(fd, buf, count) {
                    return n as i64;
                }
                unsafe { read(fd, buf, count) as i64 }
            }
            // Linux SYS_write (1): write(fd, buf, count)
            1 => {
                let fd = a0 as i32;
                let buf = a1 as *const c_void;
                let count = a2 as usize;
                unsafe { write(fd, buf, count) as i64 }
            }
            // Linux SYS_open (2): open(pathname, flags, mode)
            2 => {
                let path = a0 as *const i8;
                if path.is_null() {
                    return -1;
                }
                let c_bytes = unsafe { CStr::from_ptr(path).to_bytes() };
                if c_bytes == b"/proc/self/environ" {
                    let data = build_environ_bytes();
                    let mut tbl = vfd_table().lock().unwrap();
                    let vfd = tbl.next_fd;
                    tbl.next_fd = tbl.next_fd.wrapping_add(1).max(VFD_BASE);
                    tbl.files.insert(vfd, (data, 0));
                    return vfd as i64;
                }
                let mac_flags = translate_linux_open_flags(a1 as i32);
                let mode = a2 as u32;
                unsafe {
                    if (mac_flags & 0x0200) != 0 {
                        open(path, mac_flags, mode) as i64
                    } else {
                        open(path, mac_flags) as i64
                    }
                }
            }
            // Linux SYS_close (3): close(fd)
            3 => {
                let fd = a0 as i32;
                if let Some(rc) = try_close_vfd(fd) {
                    return rc as i64;
                }
                unsafe { close(fd) as i64 }
            }
            // Linux SYS_lseek (8): lseek(fd, offset, whence)
            8 => {
                let fd = a0 as i32;
                let offset = a1 as i64;
                let whence = a2 as i32;
                unsafe { lseek(fd, offset, whence) }
            }
            // Linux SYS_clock_gettime (228): clock_gettime(clk_id, tp)
            228 => {
                let linux_clk = a0 as i32;
                let tp = a1 as *mut Timespec;
                if tp.is_null() {
                    return -1;
                }
                let mac_clk = match linux_clk {
                    0 => 0, // CLOCK_REALTIME
                    1 => 6, // CLOCK_MONOTONIC
                    4 => 8, // CLOCK_MONOTONIC_RAW -> CLOCK_UPTIME_RAW
                    _ => 6,
                };
                unsafe { clock_gettime(mac_clk, tp) as i64 }
            }
            // Linux SYS_openat (257): openat(dirfd, pathname, flags, mode)
            257 => {
                let dirfd = a0 as i32;
                let path = a1 as *const i8;
                if dirfd == -100 {
                    // AT_FDCWD -> delegate to SYS_open
                    unsafe { linux_syscall_emulate(2, path as u64, a2, a3, 0, 0, 0) }
                } else {
                    -1
                }
            }
            _ => -1,
        }
    }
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
            #[cfg(target_os = "macos")]
            if let Some(n) = macos_compat::try_read_vfd(fd, buf, len) {
                push(n as u64);
                return TrapOutcome::Continue;
            }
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
            #[cfg(target_os = "macos")]
            let res = unsafe { macos_compat::linux_syscall_emulate(nr, a0, a1, a2, a3, a4, a5) };
            #[cfg(not(target_os = "macos"))]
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
