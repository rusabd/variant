#!/usr/bin/env python3
"""Computer Language Benchmarks Game (Shootout) suite for Variant vs Rust & Go.

Benchmarks:
  1. nsieve         (n=8: 2.56M + 1.28M + 640K sieve) -> 337,818 primes
  2. binary-trees   (depth=14, arena-allocated nodes) -> 3,222,190 checksum
  3. fannkuch-redux (N=9: 362,880 permutations)       -> 0x21b5001e (8629, 30)
"""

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

BENCHMARKS = [
    {
        "id": "nsieve",
        "title": "nsieve (n=8: 2.56M/1.28M/640K)",
        "var": "nsieve.var",
        "c": "nsieve.c",
        "rs": "nsieve.rs",
        "go": "nsieve.go",
        "check_var": "0x000000000005279a",
        "check_native": "total=337818",
    },
    {
        "id": "binary_trees",
        "title": "binary-trees (depth=14, arena)",
        "var": "binary_trees.var",
        "c": "binary_trees.c",
        "rs": "binary_trees.rs",
        "go": "binary_trees.go",
        "check_var": "0x0000000000312aae",
        "check_native": "total=3222190",
    },
    {
        "id": "fannkuch",
        "title": "fannkuch-redux (N=9, 362,880 perms)",
        "var": "fannkuch.var",
        "c": "fannkuch.c",
        "rs": "fannkuch.rs",
        "go": "fannkuch.go",
        "check_var": "0x0000000021b5001e",
        "check_native": "packed=0x21b5001e",
    },
]

RUNS = 3


def run_cmd(cmd, **kwargs):
    return subprocess.run(cmd, check=True, **kwargs)


def bench_cmd(cmd, runs=RUNS):
    run_cmd(cmd, stdout=subprocess.DEVNULL)  # warmup
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        run_cmd(cmd, stdout=subprocess.DEVNULL)
        times.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(times), min(times), max(times)


def main():
    include_interp = "--interp" in sys.argv
    selected = [a for a in sys.argv[1:] if not a.startswith("-")]

    print("Building variant (release)...")
    run_cmd(["cargo", "build", "--release", "--quiet"], cwd=ROOT)

    benches = [b for b in BENCHMARKS if not selected or b["id"] in selected]
    if not benches:
        sys.exit(f"no matching benchmarks (choose from: {[b['id'] for b in BENCHMARKS]})")

    with tempfile.TemporaryDirectory(prefix="variant_shootout_") as tmp:
        tmp = Path(tmp)
        for b in benches:
            vbin = tmp / f"{b['id']}.vbin"
            run_cmd([str(VARIANT), "asm", str(DIR / b["var"]), "-o", str(vbin)],
                    stderr=subprocess.DEVNULL)

            targets = []
            if shutil.which("gcc"):
                c_gcc_opt = tmp / f"{b['id']}_gcc_o3"
                c_gcc_unopt = tmp / f"{b['id']}_gcc_o0"
                run_cmd(["gcc", "-O3", str(DIR / b["c"]), "-o", str(c_gcc_opt)])
                run_cmd(["gcc", "-O0", str(DIR / b["c"]), "-o", str(c_gcc_unopt)])
                targets.append(("C (gcc -O3)", [str(c_gcc_opt)], b["check_native"]))
                targets.append(("C (gcc -O0, unopt)", [str(c_gcc_unopt)], b["check_native"]))

            if shutil.which("clang"):
                c_clang_opt = tmp / f"{b['id']}_clang_o3"
                run_cmd(["clang", "-O3", str(DIR / b["c"]), "-o", str(c_clang_opt)])
                targets.append(("C (clang -O3)", [str(c_clang_opt)], b["check_native"]))

            if shutil.which("rustc"):
                r_opt = tmp / f"{b['id']}_rs_opt"
                r_unopt = tmp / f"{b['id']}_rs_unopt"
                run_cmd(["rustc", "-C", "opt-level=3", str(DIR / b["rs"]), "-o", str(r_opt)])
                run_cmd(["rustc", "-C", "opt-level=0", str(DIR / b["rs"]), "-o", str(r_unopt)])
                targets.append(("Rust (-O3)", [str(r_opt)], b["check_native"]))
                targets.append(("Rust (-O0, unopt)", [str(r_unopt)], b["check_native"]))

            if shutil.which("go"):
                g_opt = tmp / f"{b['id']}_go_opt"
                g_unopt = tmp / f"{b['id']}_go_unopt"
                run_cmd(["go", "build", "-o", str(g_opt), str(DIR / b["go"])])
                run_cmd(["go", "build", "-gcflags=all=-N -l", "-o", str(g_unopt), str(DIR / b["go"])])
                targets.append(("Go (default)", [str(g_opt)], b["check_native"]))
                targets.append(("Go (-N -l, unopt)", [str(g_unopt)], b["check_native"]))

            targets.append(("Variant JIT (.vbin)", [str(VARIANT), "run", str(vbin), "--jit"], b["check_var"]))
            if include_interp:
                targets.append(("Variant Interp (.vbin)", [str(VARIANT), "run", str(vbin)], b["check_var"]))

            print(f"\n=== {b['title']} (median of {RUNS} runs) ===")
            print(f"{'Target':<28} {'Median (ms)':>12} {'Min–Max (ms)':>18}")
            print("-" * 60)

            for name, cmd, needle in targets:
                check_cmd = cmd + (["--stack"] if cmd[0] == str(VARIANT) else [])
                out = subprocess.check_output(check_cmd, text=True)
                if needle not in out:
                    sys.exit(f"Verification failed for {b['id']} / {name}: expected '{needle}' in:\n{out}")
                med, mn, mx = bench_cmd(cmd)
                print(f"{name:<28} {med:>12.2f} {mn:>8.2f}–{mx:<9.2f}")


if __name__ == "__main__":
    main()
