use std::env;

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

fn fill_pat_b32(v: &mut [f32]) {
    const PAT: [f32; 4] = [0.5, 0.25, -0.5, 0.125];
    for (i, x) in v.iter_mut().enumerate() {
        *x = PAT[i & 3];
    }
}

#[inline(never)]
fn run_matvec() -> u64 {
    const N: usize = 1024;
    let mut a = vec![0.0f64; N * N];
    let mut x = vec![0.0f64; N];
    let mut b = vec![0.0f64; N];
    let mut y = vec![0.0f64; N];
    fill_pat_a64(&mut a);
    fill_pat_b64(&mut x);
    fill_pat_b64(&mut b);
    let mut out = 0.0f64;
    for _ in 0..25 {
        for i in 0..N {
            let row = &a[i * N..(i + 1) * N];
            let mut s = 0.0f64;
            for j in 0..N {
                s += row[j] * x[j];
            }
            y[i] = s;
        }
        for i in 0..N {
            let v = y[i] + b[i];
            y[i] = if v > 0.0 { v } else { 0.0 };
        }
        let mut s = 0.0f64;
        for i in 0..N {
            s += y[i] * x[i];
        }
        out = s;
    }
    out.to_bits()
}

#[inline(never)]
fn run_dgemm_n(n: usize) -> u64 {
    let mut a = vec![0.0f64; n * n];
    let mut b = vec![0.0f64; n * n];
    let mut c = vec![0.0f64; n * n];
    fill_pat_a64(&mut a);
    fill_pat_b64(&mut b);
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
    let mut sum = 0.0f64;
    for i in 0..(n * n) {
        sum += c[i] * a[i];
    }
    sum.to_bits()
}

#[inline(never)]
fn run_sgemm_n(n: usize) -> u64 {
    let mut a = vec![0.0f32; n * n];
    let mut b = vec![0.0f32; n * n];
    let mut c = vec![0.0f32; n * n];
    if n == 1024 {
        fill_pat_a32_1024(&mut a);
    } else {
        fill_pat_a32(&mut a);
    }
    fill_pat_b32(&mut b);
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
    let mut sum = 0.0f32;
    for i in 0..(n * n) {
        sum += c[i] * a[i];
    }
    sum.to_bits() as u64
}

fn main() {
    let mode = env::args().nth(1).expect("mode required");
    let bits = match mode.as_str() {
        "matvec" => run_matvec(),
        "dgemm" => run_dgemm_n(512),
        "sgemm" => run_sgemm_n(512),
        "dgemm1024" => run_dgemm_n(1024),
        "sgemm1024" => run_sgemm_n(1024),
        _ => panic!("unknown mode"),
    };
    println!("{}: bits=0x{:016x}", mode, bits);
}
