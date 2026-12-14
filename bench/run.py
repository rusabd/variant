#!/usr/bin/env python3
"""Benchmark 100,000 x fib(92): Variant (JIT & Interp) vs unoptimized Rust & Go."""

import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BENCH = Path(__file__).resolve().parent
VARIANT = ROOT / "target" / "release" / "variant"
EXPECTED_CHECKSUM = "0x09f1622bf87bc420"
RUNS = 5
ITERS = 100_000


def run_cmd(cmd, **kwargs):
    return subprocess.run(cmd, check=True, **kwargs)


def main():
    print("Building variant (release)...")
    run_cmd(["cargo", "build", "--release", "--quiet"], cwd=ROOT)

    with tempfile.TemporaryDirectory(prefix="variant_bench_") as tmp:
        tmp = Path(tmp)
        v_idiom = tmp / "fib_idiomatic.vbin"
        v_inlin = tmp / "fib_inlined.vbin"
        r_unopt = tmp / "fib_rust_unopt"
        g_unopt = tmp / "fib_go_unopt"
        g_def = tmp / "fib_go_default"

        run_cmd([str(VARIANT), "asm", str(BENCH / "fib_idiomatic.var"), "-o", str(v_idiom)],
                stderr=subprocess.DEVNULL)
        run_cmd([str(VARIANT), "asm", str(BENCH / "fib_inlined.var"), "-o", str(v_inlin)],
                stderr=subprocess.DEVNULL)

        targets = []

        if shutil.which("go"):
            run_cmd(["go", "build", "-o", str(g_def), str(BENCH / "fib.go")])
            run_cmd(["go", "build", "-gcflags=all=-N -l", "-o", str(g_unopt), str(BENCH / "fib.go")])
            targets.append(("Go (default)", [str(g_def)]))
            targets.append(("Go (unoptimized -N -l)", [str(g_unopt)]))

        if shutil.which("rustc"):
            run_cmd(["rustc", "-C", "opt-level=0", str(BENCH / "fib.rs"), "-o", str(r_unopt)])
            targets.append(("Rust (unoptimized -O0)", [str(r_unopt)]))

        targets.extend([
            ("Variant JIT (idiomatic F/O/+/?)", [str(VARIANT), "run", str(v_idiom), "--jit"]),
            ("Variant JIT (inlined core)", [str(VARIANT), "run", str(v_inlin), "--jit"]),
            ("Variant Interp (inlined core)", [str(VARIANT), "run", str(v_inlin)]),
            ("Variant Interp (idiomatic)", [str(VARIANT), "run", str(v_idiom)]),
        ])

        # Verify identical checksum across all targets
        for name, cmd in targets:
            check_cmd = cmd + (["--stack"] if cmd[0] == str(VARIANT) else [])
            out = subprocess.check_output(check_cmd, text=True)
            if EXPECTED_CHECKSUM not in out:
                sys.exit(f"Checksum mismatch for {name}: expected {EXPECTED_CHECKSUM}, got:\n{out}")

        print(f"\nBenchmark: {ITERS:,} x fib(92)  (median of {RUNS} runs, checksum {EXPECTED_CHECKSUM})\n")
        print(f"{'Target':<36} {'Median (ms)':>11} {'Min–Max (ms)':>17} {'ns/fib(92)':>12}")
        print("-" * 80)

        for name, cmd in targets:
            run_cmd(cmd, stdout=subprocess.DEVNULL)  # warmup
            times = []
            for _ in range(RUNS):
                t0 = time.perf_counter()
                run_cmd(cmd, stdout=subprocess.DEVNULL)
                times.append((time.perf_counter() - t0) * 1000.0)
            med = statistics.median(times)
            mn, mx = min(times), max(times)
            ns = med * 1e6 / ITERS
            print(f"{name:<36} {med:>11.2f} {mn:>7.2f}–{mx:<8.2f} {ns:>12.1f}")


if __name__ == "__main__":
    main()
