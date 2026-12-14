use std::time::Instant;

#[inline(never)]
fn fib(n: u64) -> u64 {
    let mut a: u64 = 0;
    let mut b: u64 = 1;
    let mut i = n;
    while i > 0 {
        let next = a.wrapping_add(b);
        a = b;
        b = next;
        i -= 1;
    }
    a
}

fn main() {
    let iters: u64 = 100_000;
    let t0 = Instant::now();
    let mut acc: u64 = 0;
    let mut k = 0;
    while k < iters {
        acc = acc.wrapping_add(fib(92));
        k += 1;
    }
    let dt = t0.elapsed();
    println!("rust_unopt: acc=0x{:016x} time_ms={:.3}", acc, dt.as_secs_f64() * 1000.0);
}
