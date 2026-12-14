use std::time::Instant;

#[inline(never)]
fn fannkuch(n: usize) -> (i64, u64) {
    let mut perm = [0u8; 16];
    let mut perm1 = [0u8; 16];
    let mut count = [0u8; 16];
    for i in 0..n {
        perm1[i] = i as u8;
    }

    let mut max_flips: u64 = 0;
    let mut checksum: i64 = 0;
    let mut perm_count: u64 = 0;
    let mut r = n;

    loop {
        while r != 1 {
            count[r - 1] = r as u8;
            r -= 1;
        }
        perm[..n].copy_from_slice(&perm1[..n]);

        let mut flips: u64 = 0;
        loop {
            let k = perm[0] as usize;
            if k == 0 {
                break;
            }
            let mut lo = 0;
            let mut hi = k;
            while lo < hi {
                let tmp = perm[lo];
                perm[lo] = perm[hi];
                perm[hi] = tmp;
                lo += 1;
                hi -= 1;
            }
            flips += 1;
        }

        if flips > max_flips {
            max_flips = flips;
        }
        if (perm_count & 1) == 0 {
            checksum += flips as i64;
        } else {
            checksum -= flips as i64;
        }
        perm_count += 1;

        loop {
            if r == n {
                return (checksum, max_flips);
            }
            let p0 = perm1[0];
            let mut i = 0;
            while i < r {
                perm1[i] = perm1[i + 1];
                i += 1;
            }
            perm1[r] = p0;
            count[r] -= 1;
            if count[r] > 0 {
                break;
            }
            r += 1;
        }
    }
}

fn main() {
    let t0 = Instant::now();
    let (chk, max_flips) = fannkuch(9);
    let dt = t0.elapsed();
    let packed = ((chk as u64) << 16) | max_flips;
    println!(
        "fannkuch(9): checksum={} max_flips={} packed=0x{:08x} time_ms={:.3}",
        chk,
        max_flips,
        packed,
        dt.as_secs_f64() * 1000.0
    );
}
