#!/usr/bin/env python3
"""Vector & Matrix Linear Algebra benchmark suite: Variant (`V` AVX2+FMA) vs C, Rust, Go.

Benchmarks (exact dyadic IEEE-754 inputs -> bit-exact checksum verification across all targets):
  1. matvec : 25x (y = ReLU(A*x + b), out = dot(y, x)), N=1024 f64 (52.5M FLOPs)
  2. dgemm  : C += A * B, 512x512 f64 (268.4M FLOPs) — pure Variant `vaxpy` loop AND tiled `dgemm`
  3. sgemm  : C += A * B, 512x512 f32 (268.4M FLOPs) — tiled `sgemm`
"""

import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
DIR = Path(__file__).resolve().parent
VARIANT = ROOT / "target" / "release" / "variant"

RUNS = 5

BENCHMARKS = [
    {
        "id": "matvec",
        "title": "matvec + bias + ReLU + dot (N=1024 f64 x 25, 52.5M FLOPs)",
        "flops": 25 * (2 * 1024 * 1024 + 3 * 1024),
        "runs": RUNS,
        "skip_o0": False,
        "var_targets": [
            ("Variant JIT (V dgemv 1-thread)", "matvec_gemv.var", True, "1"),
            ("Variant JIT (V dgemv multi-thr)", "matvec_gemv.var", True, None),
            ("Variant JIT (inline AVX2 V)", "matvec.var", True, "1"),
            ("Variant Interp (AVX2 V)", "matvec.var", False, "1"),
        ],
    },
    {
        "id": "dgemm",
        "title": "DGEMM C += A*B (512x512 f64, 268.4M FLOPs)",
        "flops": 2 * 512 * 512 * 512,
        "runs": RUNS,
        "skip_o0": False,
        "var_targets": [
            ("Variant JIT (`V #6` 1-thread)", "dgemm.var", True, "1"),
            ("Variant JIT (`V #6` multi-thr)", "dgemm.var", True, None),
            ("Variant JIT (i-k loop `vaxpy`)", "dgemm_axpy.var", True, "1"),
            ("Variant Interp (`V #6` 1-thr)", "dgemm.var", False, "1"),
        ],
    },
    {
        "id": "sgemm",
        "title": "SGEMM C += A*B (512x512 f32, 268.4M FLOPs)",
        "flops": 2 * 512 * 512 * 512,
        "runs": RUNS,
        "skip_o0": False,
        "var_targets": [
            ("Variant JIT (`V #9` 1-thread)", "sgemm.var", True, "1"),
            ("Variant JIT (`V #9` multi-thr)", "sgemm.var", True, None),
            ("Variant Interp (`V #9` 1-thr)", "sgemm.var", False, "1"),
        ],
    },
    {
        "id": "dgemm1024",
        "title": "DGEMM C += A*B (1024x1024 f64, 2.15G FLOPs)",
        "flops": 2 * 1024 * 1024 * 1024,
        "runs": 3,
        "skip_o0": True,
        "var_targets": [
            ("Variant JIT (`V #6` 1-thread)", "dgemm1024.var", True, "1"),
            ("Variant JIT (`V #6` multi-thr)", "dgemm1024.var", True, None),
        ],
    },
    {
        "id": "sgemm1024",
        "title": "SGEMM C += A*B (1024x1024 f32, 2.15G FLOPs)",
        "flops": 2 * 1024 * 1024 * 1024,
        "runs": 3,
        "skip_o0": True,
        "var_targets": [
            ("Variant JIT (`V #9` 1-thread)", "sgemm1024.var", True, "1"),
            ("Variant JIT (`V #9` multi-thr)", "sgemm1024.var", True, None),
        ],
    },
]


def run_cmd(cmd, **kwargs):
    return subprocess.run(cmd, check=True, **kwargs)


def extract_hex_bits(out: str) -> str:
    m = re.search(r"0x([0-9a-fA-F]{16})", out)
    if not m:
        raise RuntimeError(f"Could not find 64-bit hex checksum in:\n{out}")
    return m.group(1).lower()


def bench_cmd(cmd, runs=RUNS, env=None):
    run_cmd(cmd, stdout=subprocess.DEVNULL, env=env)  # warmup
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        run_cmd(cmd, stdout=subprocess.DEVNULL, env=env)
        times.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(times), min(times), max(times)


def main():
    print("Building variant (release)...")
    run_cmd(["cargo", "build", "--release", "--quiet"], cwd=ROOT)

    with tempfile.TemporaryDirectory(prefix="variant_linalg_") as tmp:
        tmp = Path(tmp)

        openblas_bin = None
        if shutil.which("gcc") and (Path("/usr/include/cblas.h").exists() or Path("/usr/include/x86_64-linux-gnu/cblas.h").exists()):
            b_ob = tmp / "linalg_openblas"
            res = subprocess.run(
                ["gcc", "-O3", "-march=native", str(DIR / "bench_openblas.c"), "-lopenblas", "-o", str(b_ob)],
                stderr=subprocess.DEVNULL,
            )
            if res.returncode == 0:
                openblas_bin = b_ob

        c_bins = []
        if shutil.which("gcc"):
            b_nat = tmp / "linalg_gcc_native"
            b_o3 = tmp / "linalg_gcc_o3"
            b_o0 = tmp / "linalg_gcc_o0"
            run_cmd(["gcc", "-O3", "-march=native", "-ffast-math", str(DIR / "bench_linalg.c"), "-o", str(b_nat)])
            run_cmd(["gcc", "-O3", str(DIR / "bench_linalg.c"), "-o", str(b_o3)])
            run_cmd(["gcc", "-O0", str(DIR / "bench_linalg.c"), "-o", str(b_o0)])
            c_bins.append(("C (gcc -O3 -march=native)", b_nat))
            c_bins.append(("C (gcc -O3)", b_o3))
            c_bins.append(("C (gcc -O0)", b_o0))

        if shutil.which("clang"):
            b_cnat = tmp / "linalg_clang_native"
            run_cmd(["clang", "-O3", "-march=native", "-ffast-math", str(DIR / "bench_linalg.c"), "-o", str(b_cnat)])
            c_bins.append(("C (clang -O3 -march=native)", b_cnat))

        rs_bins = []
        if shutil.which("rustc"):
            b_rnat = tmp / "linalg_rs_native"
            b_ro3 = tmp / "linalg_rs_o3"
            run_cmd(["rustc", "-C", "opt-level=3", "-C", "target-cpu=native", str(DIR / "bench_linalg.rs"), "-o", str(b_rnat)])
            run_cmd(["rustc", "-C", "opt-level=3", str(DIR / "bench_linalg.rs"), "-o", str(b_ro3)])
            rs_bins.append(("Rust (-O3 target-cpu=native)", b_rnat))
            rs_bins.append(("Rust (-O3)", b_ro3))

        go_bin = None
        if shutil.which("go"):
            go_bin = tmp / "linalg_go"
            run_cmd(["go", "build", "-o", str(go_bin), str(DIR / "bench_linalg.go")])

        for b in BENCHMARKS:
            targets = []
            if openblas_bin:
                env_1t = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
                env_mt = dict(os.environ)
                env_mt.pop("OPENBLAS_NUM_THREADS", None)
                targets.append(("C (OpenBLAS 1-thread)", [str(openblas_bin), b["id"]], False, env_1t))
                targets.append(("C (OpenBLAS multi-thread)", [str(openblas_bin), b["id"]], False, env_mt))
            for label, path in c_bins:
                if b.get("skip_o0") and "-O0" in label:
                    continue
                targets.append((label, [str(path), b["id"]], False, None))
            for label, path in rs_bins:
                targets.append((label, [str(path), b["id"]], False, None))
            if go_bin:
                targets.append(("Go (default)", [str(go_bin), b["id"]], False, None))

            vbin_cache = {}
            for label, var_file, use_jit, var_threads in b["var_targets"]:
                if var_file not in vbin_cache:
                    vbin = tmp / (Path(var_file).stem + ".vbin")
                    run_cmd([str(VARIANT), "asm", str(DIR / var_file), "-o", str(vbin)], stderr=subprocess.DEVNULL)
                    vbin_cache[var_file] = vbin
                cmd = [str(VARIANT), "run", str(vbin_cache[var_file])]
                if use_jit:
                    cmd.append("--jit")
                env_v = dict(os.environ)
                if var_threads is not None:
                    env_v["VARIANT_THREADS"] = var_threads
                else:
                    env_v.pop("VARIANT_THREADS", None)
                targets.append((label, cmd, True, env_v))

            runs = b.get("runs", RUNS)
            print(f"\n=== {b['title']} (median of {runs} runs) ===")
            print(f"{'Target':<32} {'Median (ms)':>11} {'Min–Max (ms)':>17} {'GFLOP/s':>10}")
            print("-" * 74)

            expected_bits = None
            for label, cmd, is_var, env in targets:
                check_cmd = cmd + (["--stack"] if is_var else [])
                out = subprocess.check_output(check_cmd, text=True, env=env)
                bits = extract_hex_bits(out)
                if expected_bits is None:
                    expected_bits = bits
                elif bits != expected_bits:
                    sys.exit(f"Checksum mismatch on {b['id']} / {label}: got 0x{bits}, expected 0x{expected_bits}")
                med, mn, mx = bench_cmd(cmd, runs=runs, env=env)
                gflops = (b["flops"] / (med * 1e-3)) / 1e9
                print(f"{label:<32} {med:>11.2f} {mn:>7.2f}–{mx:<8.2f} {gflops:>10.2f}")


if __name__ == "__main__":
    main()
