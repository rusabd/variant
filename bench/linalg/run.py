#!/usr/bin/env python3
"""Vector & Matrix Linear Algebra benchmark suite: Variant (`V` AVX2+FMA) vs OpenBLAS, C, Rust, Go.

All targets measure **in-process kernel execution time** using CLOCK_MONOTONIC
(excluding process startup, allocation, A/B initialization, and checksum):
  - Cold : 1st kernel execution inside a freshly initialized process
           (includes first-touch C faults, JIT compile, lazy worker-pool spawn)
  - Warm : steady-state per-call execution averaged over W back-to-back calls
           after the cold/warmup call (pure sustained kernel throughput)

Every target is verified against bit-exact IEEE-754 checksums on the 1st call.
"""

import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
DIR = Path(__file__).resolve().parent
VARIANT = ROOT / "target" / "release" / "variant"

BENCHMARKS = [
    {
        "id": "matvec",
        "title": "matvec + bias + ReLU + dot (N=1024 f64 x 25, 52.5M FLOPs)",
        "flops": 25 * (2 * 1024 * 1024 + 3 * 1024),
        "runs": 5,
        "warm_iters": 3,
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
        "runs": 5,
        "warm_iters": 5,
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
        "runs": 5,
        "warm_iters": 5,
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
        "warm_iters": 3,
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
        "warm_iters": 3,
        "skip_o0": True,
        "var_targets": [
            ("Variant JIT (`V #9` 1-thread)", "sgemm1024.var", True, "1"),
            ("Variant JIT (`V #9` multi-thr)", "sgemm1024.var", True, None),
        ],
    },
    {
        "id": "dgemm2048",
        "title": "DGEMM C += A*B (2048x2048 f64, 17.18G FLOPs, 96 MiB > L3)",
        "flops": 2 * 2048 * 2048 * 2048,
        "runs": 3,
        "warm_iters": 2,
        "blas_only": True,
        "var_targets": [
            ("Variant JIT (`V #6` 1-thread)", "dgemm2048.var", True, "1"),
            ("Variant JIT (`V #6` multi-thr)", "dgemm2048.var", True, None),
        ],
    },
    {
        "id": "sgemm2048",
        "title": "SGEMM C += A*B (2048x2048 f32, 17.18G FLOPs, 48 MiB > L3)",
        "flops": 2 * 2048 * 2048 * 2048,
        "runs": 3,
        "warm_iters": 2,
        "blas_only": True,
        "var_targets": [
            ("Variant JIT (`V #9` 1-thread)", "sgemm2048.var", True, "1"),
            ("Variant JIT (`V #9` multi-thr)", "sgemm2048.var", True, None),
        ],
    },
]


def run_cmd(cmd, **kwargs):
    return subprocess.run(cmd, check=True, **kwargs)


def parse_native_out(out: str):
    m = re.search(
        r"bits=0x([0-9a-fA-F]{16})\s+cold_ns=(\d+)\s+warm_ns=(\d+)\s+warm_iters=(\d+)",
        out,
    )
    if not m:
        raise RuntimeError(f"Could not parse native timing output:\n{out}")
    bits = m.group(1).lower()
    cold_ms = int(m.group(2)) / 1e6
    warm_ms = (int(m.group(3)) / int(m.group(4))) / 1e6
    return bits, cold_ms, warm_ms


def parse_variant_stack(out: str):
    vals = [int(x, 16) for x in re.findall(r"0x([0-9a-fA-F]{16})", out)]
    if len(vals) < 10:
        raise RuntimeError(f"Expected 10 stack values (8 ts + warm_iters + checksum), got {len(vals)}:\n{out}")
    t0_s, t0_ns, t1_s, t1_ns, t2_s, t2_ns, t3_s, t3_ns, warm_iters, checksum = vals[-10:]
    cold_ns = (t1_s - t0_s) * 1_000_000_000 + (t1_ns - t0_ns)
    warm_ns = (t3_s - t2_s) * 1_000_000_000 + (t3_ns - t2_ns)
    bits = f"{checksum:016x}"
    return bits, cold_ns / 1e6, (warm_ns / max(1, warm_iters)) / 1e6


def bench_target(cmd, is_var, runs, env=None):
    colds = []
    warms = []
    bits_seen = None
    exec_cmd = cmd + (["--stack"] if is_var else [])
    for _ in range(runs):
        out = subprocess.check_output(exec_cmd, text=True, env=env)
        bits, cold_ms, warm_ms = parse_variant_stack(out) if is_var else parse_native_out(out)
        if bits_seen is None:
            bits_seen = bits
        elif bits != bits_seen:
            raise RuntimeError(f"Non-deterministic checksum: 0x{bits} vs 0x{bits_seen}")
        colds.append(cold_ms)
        warms.append(warm_ms)
    return bits_seen, statistics.median(colds), statistics.median(warms), min(warms), max(warms)


def main():
    print("Building variant (release)...")
    run_cmd(["cargo", "build", "--release", "--quiet"], cwd=ROOT)

    with tempfile.TemporaryDirectory(prefix="variant_linalg_") as tmp:
        tmp = Path(tmp)

        openblas_bin = None
        if shutil.which("gcc") and (
            Path("/usr/include/cblas.h").exists()
            or Path("/usr/include/x86_64-linux-gnu/cblas.h").exists()
        ):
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
            runs = b["runs"]
            warm_iters = b["warm_iters"]
            targets = []
            if openblas_bin:
                env_1t = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
                env_mt = dict(os.environ)
                env_mt.pop("OPENBLAS_NUM_THREADS", None)
                targets.append(("C (OpenBLAS 1-thread)", [str(openblas_bin), b["id"], str(warm_iters)], False, env_1t))
                targets.append(("C (OpenBLAS multi-thread)", [str(openblas_bin), b["id"], str(warm_iters)], False, env_mt))
            if not b.get("blas_only"):
                for label, path in c_bins:
                    if b.get("skip_o0") and "-O0" in label:
                        continue
                    w = 1 if "-O0" in label else warm_iters
                    targets.append((label, [str(path), b["id"], str(w)], False, None))
                for label, path in rs_bins:
                    targets.append((label, [str(path), b["id"], str(warm_iters)], False, None))
                if go_bin:
                    targets.append(("Go (default)", [str(go_bin), b["id"], str(warm_iters)], False, None))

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

            print(f"\n=== {b['title']} (in-process CLOCK_MONOTONIC, median of {runs} procs, W={warm_iters} warm) ===")
            print(
                f"{'Target':<32} {'Cold (ms)':>10} {'Cold GF/s':>10} | {'Warm (ms)':>10} {'Warm Min–Max':>17} {'Warm GF/s':>10}"
            )
            print("-" * 97)

            expected_bits = None
            for label, cmd, is_var, env in targets:
                bits, cold_med, warm_med, warm_mn, warm_mx = bench_target(cmd, is_var, runs, env=env)
                if expected_bits is None:
                    expected_bits = bits
                elif bits != expected_bits:
                    sys.exit(f"Checksum mismatch on {b['id']} / {label}: got 0x{bits}, expected 0x{expected_bits}")
                cold_gf = (b["flops"] / (cold_med * 1e-3)) / 1e9
                warm_gf = (b["flops"] / (warm_med * 1e-3)) / 1e9
                print(
                    f"{label:<32} {cold_med:>10.2f} {cold_gf:>10.2f} | {warm_med:>10.2f} {warm_mn:>7.2f}–{warm_mx:<8.2f} {warm_gf:>10.2f}"
                )


if __name__ == "__main__":
    main()
