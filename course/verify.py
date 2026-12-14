#!/usr/bin/env python3
"""Verify Variant course exercises in both Interpreter and x86-64 JIT modes.

Usage:
  ./course/verify.py               # Verify all 8 exercises in course/exercises/
  ./course/verify.py 3             # Verify Lesson 3 only
  ./course/verify.py --solutions   # Verify all reference solutions in course/solutions/
"""

import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
COURSE = Path(__file__).resolve().parent

LESSONS = [
    {
        "num": 1,
        "name": "Stack & Core Primitives",
        "file": "01_add_shift.var",
        "expected": 87,
        "forbid": [r"\\include"],
        "hint": "Use only core ops (no \\include): ((12 + 30) << 2) ^ 0xFF == 87",
    },
    {
        "num": 2,
        "name": "Raw Memory & VmCtx",
        "file": "02_memory.var",
        "expected": 0x010203040506FF08,
        "hint": "Store 0x0102030405060708 at heap_base, patch heap_base+1 to 0xFF with '!', reload with '['.",
    },
    {
        "num": 3,
        "name": "Self-Modifying `if`",
        "file": "03_branchless_max.var",
        "expected": 42,
        "extra_inputs": [("# 99 # 12 // INPUTS", 99), ("# 7 # 7 // INPUTS", 7)],
        "require_op": "m",
        "forbid": [r"(?<!/)\?"],
        "hint": "Use `m` + `j 0` (not `?`) and keep the `// INPUTS` line.",
    },
    {
        "num": 4,
        "name": "Inline State & Self-Modifying Loops",
        "file": "04_pow2_loop.var",
        "expected": 1024,
        "require_op": "m",
        "hint": "Use an inline counter `# :cnt 10` mutated with `m` and a self-modifying `j` loop.",
    },
    {
        "num": 5,
        "name": "IVT Hooking & Extensions",
        "file": "05_hook_triple.var",
        "expected": 42,
        "require_op": "$",
        "hint": "Define `:triple`, hook `'T'` with `$` and `H`, then run `# 14 T`.",
    },
    {
        "num": 6,
        "name": "Return-Address Patching Macros",
        "file": "06_inline_add_imm.var",
        "expected": 42,
        "require_op": "f",
        "hint": "Pop return address via `f`, duplicate & push `ra + 1` back via `d # 1 + t`, read inline byte via `@`, and add to TOS (`+`).",
    },
    {
        "num": 7,
        "name": "Viral Polymorphism & Closures",
        "file": "07_poly_closure.var",
        "expected": 42,
        "require_op": "v",
        "hint": "Clone & decrypt `:tpl` with `v` (key 0x33), patch literal byte to 25 with `!`, hook `'Q'`, call `# 17 Q`.",
    },
    {
        "num": 8,
        "name": "Raw C FFI & x86-64 JIT",
        "file": "08_ffi_labs.var",
        "expected": 42,
        "require_op": "~",
        "hint": "Call dlopen(0) (~6), dlsym(handle, \"labs\\0\") (~7), and ccall(-42, 1, fn_ptr) (~8).",
    },
]


def find_variant_bin() -> Path:
    for p in (ROOT / "target/release/variant", ROOT / "target/debug/variant"):
        if p.exists():
            return p
    print("Building variant binary...")
    subprocess.run(["cargo", "build", "--release", "--quiet"], cwd=ROOT, check=True)
    return ROOT / "target/release/variant"


def strip_comments(src: str) -> str:
    return "\n".join(line.split("//", 1)[0] for line in src.splitlines())


def run_variant(bin_path: Path, var_file: Path, use_jit: bool):
    cmd = [str(bin_path), "run", str(var_file), "--stack"]
    if use_jit:
        cmd.append("--jit")
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout).strip()
        return None, f"exit {proc.returncode}: {err}"

    # Parse final stack values from `--stack` output
    values = []
    for line in proc.stdout.splitlines():
        m = re.search(r"0x([0-9a-fA-F]{16})\)", line)
        if m:
            values.append(int(m.group(1), 16))
    return values, None


def check_one(bin_path: Path, lesson: dict, folder: Path) -> tuple[bool, str]:
    path = folder / lesson["file"]
    if not path.exists():
        return False, f"missing file {path}"

    src = path.read_text()
    code_only = strip_comments(src)

    for pat in lesson.get("forbid", []):
        if re.search(pat, code_only):
            return False, f"disallowed construct matched `{pat}` — {lesson['hint']}"

    req = lesson.get("require_op")
    if req and req not in code_only:
        return False, f"expected to use `{req}` — {lesson['hint']}"

    # Build list of (label, file_path, expected_u64, cleanup_path)
    cases = [("default", path, lesson["expected"], None)]
    for idx, (replacement_line, exp_val) in enumerate(lesson.get("extra_inputs", [])):
        if "// INPUTS" not in src:
            return False, "missing `// INPUTS` marker line for multi-case testing"
        modified = re.sub(r"^.*//\s*INPUTS.*$", replacement_line, src, flags=re.MULTILINE)
        # Create temp file in the SAME folder so relative \include(...) resolves identically
        tf = tempfile.NamedTemporaryFile(
            mode="w", suffix=f"_case{idx}.var", dir=folder, delete=False
        )
        tf.write(modified)
        tf.close()
        cases.append((f"case({replacement_line.split('//')[0].strip()})", Path(tf.name), exp_val, Path(tf.name)))

    try:
        for case_label, fpath, expected, _ in cases:
            for mode_name, use_jit in (("interp", False), ("jit", True)):
                vals, err = run_variant(bin_path, fpath, use_jit)
                if err is not None:
                    return False, f"[{mode_name} {case_label}] {err}"
                if len(vals) != 1 or vals[0] != expected:
                    got = "empty" if not vals else ", ".join(f"{v} (0x{v:x})" for v in vals)
                    return (
                        False,
                        f"[{mode_name} {case_label}] expected [{expected} (0x{expected:x})], got [{got}]",
                    )
    finally:
        for _, _, _, cleanup in cases:
            if cleanup is not None and cleanup.exists():
                cleanup.unlink()

    return True, f"interp + jit OK (0x{lesson['expected']:x})"


def main():
    args = sys.argv[1:]
    use_solutions = False
    selected = []
    for a in args:
        if a in ("--solutions", "-s"):
            use_solutions = True
        elif a in ("-h", "--help"):
            print(__doc__.strip())
            return
        elif a.isdigit():
            selected.append(int(a))
        else:
            sys.exit(f"unknown argument: {a} (try --help)")

    folder = COURSE / ("solutions" if use_solutions else "exercises")
    bin_path = find_variant_bin()

    lessons = [l for l in LESSONS if not selected or l["num"] in selected]
    if not lessons:
        sys.exit("no matching lesson numbers (valid: 1..8)")

    label = "reference solutions" if use_solutions else "exercises"
    print(f"Verifying Variant {label} ({len(lessons)} lessons, interp + x86-64 JIT):\n")

    passed = 0
    for lesson in lessons:
        ok, msg = check_one(bin_path, lesson, folder)
        status = "PASS" if ok else "FAIL"
        print(f"  [{status}] Lesson {lesson['num']}: {lesson['name']:<38} {msg}")
        if not ok:
            print(f"         Hint: {lesson['hint']}")
        else:
            passed += 1

    print(f"\nResult: {passed}/{len(lessons)} passed")
    sys.exit(0 if passed == len(lessons) else 1)


if __name__ == "__main__":
    main()
