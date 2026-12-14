use std::env;
use std::hint::black_box;
use std::time::Instant;

fn fill_pat_a64(v: &mut [f64]) {
    const PAT: [f64; 4] = [1.0, -0.5, 0.25, -0.125];
    for (i, x) in v.iter_mut().enumerate() {
        *x = PAT[i & 3];
    }
}

fn fill_pat_b64(v: &mut [f64]) {
    const PAT: [f64; 4] = [0.5, 0.25, -0.5, 0.125];
    for (i, x) in v.iter_mut().enumerate() {
        *x = PAT[i & 3];
    }
}

fn fill_pat_a32(v: &mut [f32]) {
    const PAT: [f32; 4] = [1.0, -0.5, 0.25, -0.125];
    for (i, x) in v.iter_mut().enumerate() {
        *x = PAT[i & 3];
    }
}

fn fill_pat_a32_1024(v: &mut [f32]) {
    const PAT: [f32; 4] = [1.0, -0.5, 0.25, -0.25];
    for (i, x) in v.iter_mut().enumerate() {
        *x = PAT[i & 3];
    }
}

fn fill_pat_a32_2048(v: &mut [f32]) {
    const PAT: [f32; 4] = [0.5, -0.25, 0.125, -0.125];
    for (i, x) in v.iter_mut().enumerate() {
        *x = PAT[i & 3];
    }
}

fn fill_pat_b32(v: &mut [f32]) {
    const PAT: [f32; 4] = [0.5, 0.25, -0.5, 0.125];
    for (i, x) in v.iter_mut().enumerate() {
        *x = PAT[i & 3];
    }
}

#[inline(never)]
fn matvec_25(a: &[f64], x: &[f64], b: &[f64], y: &mut [f64], n: usize) -> f64 {
    let mut out = 0.0f64;
    for _ in 0..25 {
        for i in 0..n {
            let row = &a[i * n..(i + 1) * n];
            let mut s = 0.0f64;
            for j in 0..n {
                s += row[j] * x[j];
            }
            y[i] = s;
        }
        for i in 0..n {
            let v = y[i] + b[i];
            y[i] = if v > 0.0 { v } else { 0.0 };
        }
        let mut s = 0.0f64;
        for i in 0..n {
            s += y[i] * x[i];
        }
        out = s;
    }
    out
}

#[inline(never)]
fn dgemm_kernel(a: &[f64], b: &[f64], c: &mut [f64], n: usize) {
    for i in 0..n {
        let ci = &mut c[i * n..(i + 1) * n];
        let ai = &a[i * n..(i + 1) * n];
        for k in 0..n {
            let aik = ai[k];
            let bk = &b[k * n..(k + 1) * n];
            for j in 0..n {
                ci[j] += aik * bk[j];
            }
        }
    }
}

#[inline(never)]
fn sgemm_kernel(a: &[f32], b: &[f32], c: &mut [f32], n: usize) {
    for i in 0..n {
        let ci = &mut c[i * n..(i + 1) * n];
        let ai = &a[i * n..(i + 1) * n];
        for k in 0..n {
            let aik = ai[k];
            let bk = &b[k * n..(k + 1) * n];
            for j in 0..n {
                ci[j] += aik * bk[j];
            }
        }
    }
}

fn run_matvec(warm_iters: usize) -> (u64, u128, u128) {
    const N: usize = 1024;
    let mut a = vec![0.0f64; N * N];
    let mut x = vec![0.0f64; N];
    let mut b = vec![0.0f64; N];
    let mut y = vec![0.0f64; N];
    fill_pat_a64(&mut a);
    fill_pat_b64(&mut x);
    fill_pat_b64(&mut b);

    let t0 = Instant::now();
    let out = matvec_25(&a, &x, &b, &mut y, N);
    let cold_ns = t0.elapsed().as_nanos();

    let t1 = Instant::now();
    let mut acc = 0.0f64;
    for _ in 0..warm_iters {
        acc += matvec_25(black_box(&a), black_box(&x), black_box(&b), black_box(&mut y), N);
    }
    let warm_ns = t1.elapsed().as_nanos();
    black_box(acc);
    (out.to_bits(), cold_ns, warm_ns)
}

fn run_dgemm_n(n: usize, warm_iters: usize) -> (u64, u128, u128) {
    let mut a = vec![0.0f64; n * n];
    let mut b = vec![0.0f64; n * n];
    let mut c = vec![0.0f64; n * n];
    fill_pat_a64(&mut a);
    fill_pat_b64(&mut b);

    let t0 = Instant::now();
    dgemm_kernel(&a, &b, &mut c, n);
    let cold_ns = t0.elapsed().as_nanos();

    let mut sum = 0.0f64;
    for i in 0..(n * n) {
        sum += c[i] * a[i];
    }

    let t1 = Instant::now();
    for _ in 0..warm_iters {
        dgemm_kernel(black_box(&a), black_box(&b), black_box(&mut c), n);
    }
    let warm_ns = t1.elapsed().as_nanos();
    black_box(c[0]);
    (sum.to_bits(), cold_ns, warm_ns)
}

fn run_sgemm_n(n: usize, warm_iters: usize) -> (u64, u128, u128) {
    let mut a = vec![0.0f32; n * n];
    let mut b = vec![0.0f32; n * n];
    let mut c = vec![0.0f32; n * n];
    if n == 2048 {
        fill_pat_a32_2048(&mut a);
    } else if n == 1024 {
        fill_pat_a32_1024(&mut a);
    } else {
        fill_pat_a32(&mut a);
    }
    fill_pat_b32(&mut b);

    let t0 = Instant::now();
    sgemm_kernel(&a, &b, &mut c, n);
    let cold_ns = t0.elapsed().as_nanos();

    let mut sum = 0.0f32;
    for i in 0..(n * n) {
        sum += c[i] * a[i];
    }

    let t1 = Instant::now();
    for _ in 0..warm_iters {
        sgemm_kernel(black_box(&a), black_box(&b), black_box(&mut c), n);
    }
    let warm_ns = t1.elapsed().as_nanos();
    black_box(c[0]);
    (sum.to_bits() as u64, cold_ns, warm_ns)
}

fn main() {
    let mode = env::args().nth(1).expect("mode required");
    let warm: usize = env::args()
        .nth(2)
        .and_then(|s| s.parse().ok())
        .unwrap_or(5)
        .max(1);
    let (bits, cold_ns, warm_ns) = match mode.as_str() {
        "matvec" => run_matvec(warm),
        "dgemm" => run_dgemm_n(512, warm),
        "sgemm" => run_sgemm_n(512, warm),
        "dgemm1024" => run_dgemm_n(1024, warm),
        "sgemm1024" => run_sgemm_n(1024, warm),
        "dgemm2048" => run_dgemm_n(2048, warm),
        "sgemm2048" => run_sgemm_n(2048, warm),
        _ => panic!("unknown mode"),
    };
    println!(
        "{}: bits=0x{:016x} cold_ns={} warm_ns={} warm_iters={}",
        mode, bits, cold_ns, warm_ns, warm
    );
}
