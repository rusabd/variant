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
fn run_dgemm() -> u64 {
    const N: usize = 512;
    let mut a = vec![0.0f64; N * N];
    let mut b = vec![0.0f64; N * N];
    let mut c = vec![0.0f64; N * N];
    fill_pat_a64(&mut a);
    fill_pat_b64(&mut b);
    for i in 0..N {
        let ci = &mut c[i * N..(i + 1) * N];
        let ai = &a[i * N..(i + 1) * N];
        for k in 0..N {
            let aik = ai[k];
            let bk = &b[k * N..(k + 1) * N];
            for j in 0..N {
                ci[j] += aik * bk[j];
            }
        }
    }
    let mut sum = 0.0f64;
    for i in 0..(N * N) {
        sum += c[i] * a[i];
    }
    sum.to_bits()
}

#[inline(never)]
fn run_sgemm() -> u64 {
    const N: usize = 512;
    let mut a = vec![0.0f32; N * N];
    let mut b = vec![0.0f32; N * N];
    let mut c = vec![0.0f32; N * N];
    fill_pat_a32(&mut a);
    fill_pat_b32(&mut b);
    for i in 0..N {
        let ci = &mut c[i * N..(i + 1) * N];
        let ai = &a[i * N..(i + 1) * N];
        for k in 0..N {
            let aik = ai[k];
            let bk = &b[k * N..(k + 1) * N];
            for j in 0..N {
                ci[j] += aik * bk[j];
            }
        }
    }
    let mut sum = 0.0f32;
    for i in 0..(N * N) {
        sum += c[i] * a[i];
    }
    sum.to_bits() as u64
}

fn main() {
    let mode = env::args().nth(1).expect("mode required");
    let bits = match mode.as_str() {
        "matvec" => run_matvec(),
        "dgemm" => run_dgemm(),
        "sgemm" => run_sgemm(),
        _ => panic!("unknown mode"),
    };
    println!("{}: bits=0x{:016x}", mode, bits);
}
