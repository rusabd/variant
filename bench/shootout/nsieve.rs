use std::time::Instant;

#[inline(never)]
fn nsieve(m: usize) -> u64 {
    let mut flags = vec![0u8; m];
    let mut count: u64 = 0;
    let mut i = 2;
    while i < m {
        if flags[i] == 0 {
            count += 1;
            let mut j = i + i;
            while j < m {
                flags[j] = 1;
                j += i;
            }
        }
        i += 1;
    }
    count
}

fn main() {
    let t0 = Instant::now();
    let total = nsieve(10_000 << 8) + nsieve(10_000 << 7) + nsieve(10_000 << 6);
    let dt = t0.elapsed();
    println!("nsieve: total={} time_ms={:.3}", total, dt.as_secs_f64() * 1000.0);
}
