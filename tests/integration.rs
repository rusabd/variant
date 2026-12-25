use std::mem::offset_of;
use std::path::Path;
use std::process::{Command, Stdio};
use std::io::Write;

use variant::asm::{assemble_file, assemble_str};
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use variant::jit::JitEngine;
use variant::vm::{HaltReason, Vm, VmCtx};

fn run_var(src: &str) -> (Vm, HaltReason) {
    let mut bytes = assemble_str(src, Some(Path::new("examples"))).expect("assemble failed");
    bytes.push(b';');
    let mut vm = Vm::new();
    let res = vm.load_and_run(&bytes).expect("load_and_run failed");
    (vm, res)
}

#[test]
fn vmctx_offsets_match_spec() {
    assert_eq!(offset_of!(VmCtx, rp), 0);
    assert_eq!(offset_of!(VmCtx, sp), 8);
    assert_eq!(offset_of!(VmCtx, rstack_base), 16);
    assert_eq!(offset_of!(VmCtx, dstack_base), 24);
    assert_eq!(offset_of!(VmCtx, code_base), 32);
    assert_eq!(offset_of!(VmCtx, heap_base), 40);
    assert_eq!(offset_of!(VmCtx, heap_size), 48);
    assert_eq!(offset_of!(VmCtx, ivt), 64);
}

#[test]
fn core_arithmetic_and_shifts() {
    // 10 - 3 = 7
    let (_, res) = run_var("# 10 # 3 -");
    assert_eq!(res, HaltReason::Returned(Some(7)));

    // Wrapping sub: 3 - 10 = -7; arithmetic right shift by 63 -> -1 (u64::MAX)
    let (_, res) = run_var("# 3 # 10 - # 63 >");
    assert_eq!(res, HaltReason::Returned(Some(u64::MAX)));

    // Non-negative >> 63 -> 0
    let (_, res) = run_var("# 10 # 3 - # 63 >");
    assert_eq!(res, HaltReason::Returned(Some(0)));

    // Right shift saturation >= 64
    let (_, res) = run_var("# 0 # 1 - # 100 >");
    assert_eq!(res, HaltReason::Returned(Some(u64::MAX)));

    // Negative shift count = left shift: 1 << 8 = 256
    let (_, res) = run_var("# 1 # 0 # 8 - >");
    assert_eq!(res, HaltReason::Returned(Some(256)));

    // Left shift >= 64 -> 0
    let (_, res) = run_var("# 1 # 0 # 64 - >");
    assert_eq!(res, HaltReason::Returned(Some(0)));

    // XOR & AND
    let (_, res) = run_var("# 0xF0 # 0xAA ^ # 0x0F &");
    assert_eq!(res, HaltReason::Returned(Some(0x0A)));
}

#[test]
fn raw_unaligned_memory_access() {
    let (vm, res) = run_var(
        r#"
        \include("std.var")
        // Write 64-bit value at unaligned heap_base + 3 and read it back
        L {{0x1122334455667788}}
        % # 40 + [ # 3 +
        ]
        % # 40 + [ # 3 +
        [
        "#,
    );
    assert_eq!(res, HaltReason::Returned(Some(0x1122_3344_5566_7788)));
    // Verify low byte at heap_base + 3 via raw host pointer
    let b = unsafe { *vm.ctx.heap_base.add(3) };
    assert_eq!(b, 0x88);
}

#[test]
fn viral_copy_xor_overlap_modes() {
    // Test in-place XOR, non-overlapping copy-XOR, overlapping forward & backward
    let (vm, res) = run_var(
        r#"
        \include("std.var")
        // Write "ABCDEF" at heap_base + 0
        S 6 "ABCDEF" p             // ( str_ptr )
        % # 40 + [                 // ( str_ptr, heap )
        # 6 # 0 v                  // plain memmove: heap[0..6] = "ABCDEF"

        // Overlapping forward copy-XOR: heap[0..4] -> heap[2..6] with key 0x00 (memmove)
        % # 40 + [ d # 2 + # 4 # 0 v
        // heap[0..6] is now "ABABCD"

        // Copy heap[0..6] -> heap[16..22] with key 0x20 (ASCII case flip!)
        % # 40 + [ d # 16 + # 6 # 0x20 v
        // heap[16..22] is now "ababcd"

        // Overlapping forward with non-zero key: heap[16..20] -> heap[18..22] with key 0x20
        // "abab" ^ 0x20 = "ABAB" -> heap[16..22] becomes "abABAB"
        % # 40 + [ # 16 + d # 2 + # 4 # 0x20 v

        // In-place XOR heap[16..22] with 0x20 -> "ABabab"
        % # 40 + [ # 16 + d # 6 # 0x20 v

        // Overlapping backward with non-zero key: heap[18..22] ("abab") -> heap[16..20] with 0x20 -> "ABABab"
        % # 40 + [ # 18 + % # 40 + [ # 16 + # 4 # 0x20 v
        "#,
    );
    assert_eq!(res, HaltReason::Returned(None));
    let slice = unsafe { std::slice::from_raw_parts(vm.ctx.heap_base.add(16), 6) };
    assert_eq!(slice, b"ABABab");
}

#[test]
fn assembler_golfed_and_directives() {
    // 1:1 golfed '?' macro
    let bytes = assemble_str("%[[@&#1+%[[+%[];", None).unwrap();
    assert_eq!(
        bytes,
        vec![
            0x25, 0x5b, 0x5b, 0x40, 0x26, 0x23, 0x01, 0x2b, 0x25, 0x5b, 0x5b, 0x2b, 0x25, 0x5b,
            0x5d, 0x3b
        ]
    );

    // Negative signed byte vs Sub opcode
    let bytes = assemble_str("j-5 #10 #3 -", None).unwrap();
    assert_eq!(bytes, vec![b'j', (-5i8) as u8, b'#', 10, b'#', 3, b'-']);

    // \xor + \pad + \align
    let bytes = assemble_str("\\xor(0x5A) ( # 1 ) \\pad(2) \\align(8)", None).unwrap();
    assert_eq!(bytes.len(), 8);
    assert_eq!(bytes[0], b'#' ^ 0x5A);
    assert_eq!(bytes[1], 1 ^ 0x5A);
    assert_eq!(&bytes[2..], &[0, 0, 0, 0, 0, 0]);

    // Error cases
    assert!(assemble_str(":a :a", None).is_err());
    assert!(assemble_str("{missing}", None).is_err());
    assert!(assemble_str("{300}", None).is_err());
    assert!(assemble_str("256", None).is_err());
}

#[test]
fn std_if_macro_taken_and_skipped() {
    // mask == 0 -> enter body -> pushes 99
    let (_, res) = run_var(
        r#"
        \include("std.var")
        # 1
        # 0 ? {end - body}
        :body
          p # 99
        :end
        "#,
    );
    assert_eq!(res, HaltReason::Returned(Some(99)));

    // mask == -1 -> skip body -> keeps 1
    let (_, res) = run_var(
        r#"
        \include("std.var")
        # 1
        # 0 # 1 - ? {end - body}
        :body
          p # 99
        :end
        "#,
    );
    assert_eq!(res, HaltReason::Returned(Some(1)));
}

#[test]
fn example_if_loop_computes_55() {
    let mut bytes = assemble_file(Path::new("examples/if_loop.var")).unwrap();
    bytes.push(b';');
    let mut vm = Vm::new();
    let res = vm.load_and_run(&bytes).unwrap();
    assert_eq!(res, HaltReason::Returned(Some(55)));
}

#[test]
fn example_poly_executes_and_reencrypts() {
    let bytes = assemble_file(Path::new("examples/poly.var")).unwrap();
    let mut run_bytes = bytes.clone();
    run_bytes.push(b';');
    let mut vm = Vm::new();
    let res = vm.load_and_run(&run_bytes).unwrap();
    assert_eq!(res, HaltReason::Returned(Some(42)));

    // Confirm memory matches the original encrypted binary image after re-encryption!
    let live = unsafe { std::slice::from_raw_parts(vm.ctx.code_base, bytes.len()) };
    assert_eq!(live, bytes.as_slice());
}

#[test]
fn example_closure_clones_and_mutates() {
    let mut bytes = assemble_file(Path::new("examples/closure.var")).unwrap();
    bytes.push(b';');
    let mut vm = Vm::new();
    let res = vm.load_and_run(&bytes).unwrap();
    assert_eq!(res, HaltReason::Returned(Some(150)));
}

#[test]
fn core_opcode_hooking_and_chaining() {
    // Relocate PRIM_STORE8 (7) to 'W', hook '!' to add +1 to every stored byte, then chain to 'W'!
    let (vm, res) = run_var(
        r#"
        \include("std.var")
        j {->main}

        // Wrapper for '!': ( val addr -- ) -> stores (val + 1) using relocated primitive 'W'
        :store_hook
          x # 1 + x W ;

        :main
          // Move primitive ID 7 (STORE8) to IVT['W']
          # 7 # 'W' H
          // Hook '!' to :store_hook
          $ # {$ - 1 - store_hook} - # '!' H
          // Now use '!' normally: stores 41, hook turns it into 42!
          # 41 % # 40 + [ !
          % # 40 + [ @
        "#,
    );
    assert_eq!(res, HaltReason::Returned(Some(42)));
    assert_eq!(unsafe { *vm.ctx.heap_base }, 42);
}

#[test]
fn raw_c_ffi_strlen_and_mmap() {
    let mut bytes = assemble_file(Path::new("examples/ffi_strlen.var")).unwrap();
    bytes.push(b';');
    let mut vm = Vm::new();
    let res = vm.load_and_run(&bytes).unwrap();
    assert_eq!(res, HaltReason::Returned(Some(13)));

    // Test ~3 (alloc) and ~4 (free)
    let (_, res) = run_var(
        r#"
        \include("std.var")
        # 64 # 3 ~        // ptr = alloc(64)
        d # 77 x !        // *ptr = 77
        d @               // ( ptr 77 )
        x # 64 # 4 ~      // ( 77 munmap_res )
        p                 // ( 77 )
        "#,
    );
    assert_eq!(res, HaltReason::Returned(Some(77)));
}

#[test]
fn repl_persistent_state_and_hooks() {
    let bin = env!("CARGO_BIN_EXE_variant");
    let mut child = Command::new(bin)
        .arg("repl")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("failed to spawn variant repl");

    {
        let stdin = child.stdin.as_mut().unwrap();
        writeln!(stdin, "/load examples/std.var").unwrap();
        // Define a new 1-byte opcode 'D' (double: d + ;) in the REPL and call it on the next line!
        writeln!(stdin, "j {{->done}} :dbl d + ; :done $ # {{$ - 1 - dbl}} - # 'D' H").unwrap();
        writeln!(stdin, "# 21 D").unwrap();
        writeln!(stdin, "/stack").unwrap();
        writeln!(stdin, "/ivt").unwrap();
        writeln!(stdin, "/q").unwrap();
    }

    let output = child.wait_with_output().expect("wait failed");
    assert!(
        output.status.success(),
        "repl failed: stderr={}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("[1] 42 (0x2a)"), "stdout was:\n{}", stdout);
    assert!(stdout.contains("'D' (0x44) -> HOOK"), "stdout was:\n{}", stdout);
}

#[test]
fn cli_asm_and_raw_vbin_execution() {
    let bin = env!("CARGO_BIN_EXE_variant");
    let tmp_bin = std::env::temp_dir().join("variant_test_if_loop.vbin");

    let status = Command::new(bin)
        .args(["asm", "examples/if_loop.var", "-o"])
        .arg(&tmp_bin)
        .status()
        .expect("asm failed");
    assert!(status.success());

    let out = Command::new(bin)
        .arg("run")
        .arg(&tmp_bin)
        .arg("--stack")
        .output()
        .expect("run vbin failed");
    let _ = std::fs::remove_file(&tmp_bin);
    let _ = std::fs::remove_file(tmp_bin.with_extension("vpcc"));

    assert!(out.status.success());
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("55"), "stdout was:\n{}", stdout);
}

#[test]
fn example_fib_computes_exact_values() {
    let mut bytes = assemble_file(Path::new("examples/fib.var")).unwrap();
    bytes.push(b';');
    let mut vm = Vm::new();
    let res = vm.load_and_run(&bytes).unwrap();
    assert_eq!(res, HaltReason::Returned(Some(12_586_269_025)));

    // Verify F is re-entrant in the live VM across edge cases up to u64 max (fib(93))
    let cases: &[(u8, u64)] = &[
        (0, 0),
        (1, 1),
        (2, 1),
        (10, 55),
        (20, 6_765),
        (50, 12_586_269_025),
        (92, 7_540_113_804_746_346_429),
        (93, 12_200_160_415_121_876_738),
    ];
    for &(n, expected) in cases {
        let mut snippet = assemble_str(&format!("p # {} F", n), None).unwrap();
        snippet.push(b';');
        let r = vm.load_and_run(&snippet).unwrap();
        assert_eq!(
            r,
            HaltReason::Returned(Some(expected)),
            "fib({}) mismatch",
            n
        );
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn run_var_jit(src: &str) -> (Vm, JitEngine, HaltReason) {
    let mut bytes = assemble_str(src, Some(Path::new("examples"))).expect("assemble failed");
    bytes.push(b';');
    let mut vm = Vm::new();
    let entry = vm.load_chunk(&bytes).expect("load_chunk failed");
    let mut jit = JitEngine::new(&mut vm);
    let res = jit.run(&mut vm, entry);
    (vm, jit, res)
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn jit_matches_interpreter_on_all_examples() {
    // 1. if_loop (self-modifying counter + mutated jump)
    let mut bytes = assemble_file(Path::new("examples/if_loop.var")).unwrap();
    bytes.push(b';');
    let mut vm = Vm::new();
    let entry = vm.load_chunk(&bytes).unwrap();
    let mut jit = JitEngine::new(&mut vm);
    assert_eq!(jit.run(&mut vm, entry), HaltReason::Returned(Some(55)));

    // 2. poly (polymorphic decrypt + execute + re-encrypt)
    let orig = assemble_file(Path::new("examples/poly.var")).unwrap();
    let mut bytes = orig.clone();
    bytes.push(b';');
    let mut vm = Vm::new();
    let entry = vm.load_chunk(&bytes).unwrap();
    let mut jit = JitEngine::new(&mut vm);
    assert_eq!(jit.run(&mut vm, entry), HaltReason::Returned(Some(42)));
    let live = unsafe { std::slice::from_raw_parts(vm.ctx.code_base, orig.len()) };
    assert_eq!(live, orig.as_slice());

    // 3. closure (viral template cloning into heap_base + literal patching + IVT hook)
    let mut bytes = assemble_file(Path::new("examples/closure.var")).unwrap();
    bytes.push(b';');
    let mut vm = Vm::new();
    let entry = vm.load_chunk(&bytes).unwrap();
    let mut jit = JitEngine::new(&mut vm);
    assert_eq!(jit.run(&mut vm, entry), HaltReason::Returned(Some(150)));

    // 4. raw C FFI strlen
    let mut bytes = assemble_file(Path::new("examples/ffi_strlen.var")).unwrap();
    bytes.push(b';');
    let mut vm = Vm::new();
    let entry = vm.load_chunk(&bytes).unwrap();
    let mut jit = JitEngine::new(&mut vm);
    assert_eq!(jit.run(&mut vm, entry), HaltReason::Returned(Some(13)));

    // 5. fib (with zero invalidations during repeated fib(93) calls!)
    let mut bytes = assemble_file(Path::new("examples/fib.var")).unwrap();
    bytes.push(b';');
    let mut vm = Vm::new();
    let entry = vm.load_chunk(&bytes).unwrap();
    let mut jit = JitEngine::new(&mut vm);
    assert_eq!(
        jit.run(&mut vm, entry),
        HaltReason::Returned(Some(12_586_269_025))
    );

    let inv_before = jit.invalidations;
    for &(n, expected) in &[(0u8, 0u64), (1, 1), (10, 55), (92, 7_540_113_804_746_346_429), (93, 12_200_160_415_121_876_738)] {
        let mut s = assemble_str(&format!("p # {} F", n), None).unwrap();
        s.push(b';');
        let e = vm.load_chunk(&s).unwrap();
        assert_eq!(jit.run(&mut vm, e), HaltReason::Returned(Some(expected)));
    }
    assert_eq!(
        jit.invalidations, inv_before,
        "operand-live fib(n) mutations must trigger ZERO JIT invalidations!"
    );
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn jit_invalidates_on_opcode_mutation_and_ivt_hooking() {
    // 1. Live opcode morphing: call a routine twice; first run executes NOP '.' and returns 10,
    //    then mutates that exact compiled '.' opcode into ';' (RET) -> second run exits early with 7!
    let (_, jit, res) = run_var_jit(
        r#"
        \include("std.var")
        j {->main}

        :morph
          # 7
          :slot .
          p # 10
          ;

        :main
          $ # {$ - 1 - morph} - # 'M' H
          M                          // pushes 10 (slot is '.')
          // Mutate compiled opcode byte :slot from '.' to ';' using explicit `q` (Poke)
          # ';' $ # {$ - 1 - slot} - q
          M                          // pushes 7 (slot is now ';', returns early!)
          +                          // 10 + 7 = 17
        "#,
    );
    assert_eq!(res, HaltReason::Returned(Some(17)));
    assert!(jit.invalidations >= 2, "expected IVT hook + opcode mutation invalidations");

    // 2. Core opcode hooking & chaining under JIT
    let (vm, _, res) = run_var_jit(
        r#"
        \include("std.var")
        j {->main}
        :store_hook
          x # 1 + x W ;
        :main
          # 7 # 'W' H
          $ # {$ - 1 - store_hook} - # '!' H
          # 41 % # 40 + [ !
          % # 40 + [ @
        "#,
    );
    assert_eq!(res, HaltReason::Returned(Some(42)));
    assert_eq!(unsafe { *vm.ctx.heap_base }, 42);

    // 3. Stack underflow detection under JIT
    let (_, _, res) = run_var_jit("# 1 -");
    assert_eq!(res, HaltReason::StackUnderflow);
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn repl_jit_mode_works_interactively() {
    let bin = env!("CARGO_BIN_EXE_variant");
    let mut child = Command::new(bin)
        .args(["repl", "--jit"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("failed to spawn variant repl --jit");

    {
        let stdin = child.stdin.as_mut().unwrap();
        writeln!(stdin, "/load examples/fib.var").unwrap();
        writeln!(stdin, "p # 93 F").unwrap();
        writeln!(stdin, "/jit").unwrap();
        writeln!(stdin, "p # 10 F").unwrap();
        writeln!(stdin, "/q").unwrap();
    }

    let output = child.wait_with_output().expect("wait failed");
    assert!(output.status.success());
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("12200160415121876738") || stdout.contains("a94fad42221f2702"), "stdout:\n{}", stdout);
    assert!(stdout.contains("jit = false"), "stdout:\n{}", stdout);
    assert!(stdout.contains("[1] 55 (0x37)"), "stdout:\n{}", stdout);
}

#[test]
fn meta_hygienic_macros_and_standalone_words() {
    // 1. Hygienic local labels inside \macro expanded twice without collision
    // 2. \word works WITHOUT std.var (uses core ops only!)
    let src = r#"
        \macro add_core ( # 0 x - - )
        \macro skip_one (
            j {->local_end}
            # 99
            :local_end
        )
        \word triple ( d d add_core add_core )

        skip_one
        skip_one
        # 14 triple
    "#;
    let (_, res) = run_var(src);
    assert_eq!(res, HaltReason::Returned(Some(42)));
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    {
        let (_, _, jres) = run_var_jit(src);
        assert_eq!(jres, HaltReason::Returned(Some(42)));
    }
}

#[test]
fn meta_forth_structured_control_flow_and_fib() {
    // Nested if/else/then + begin/cnt_dec_until in both Interpreter and JIT!
    let cases: &[(&str, u64)] = &[
        (
            r#"
            \include("forth.var")
            # 5 # 10 lt if
                # 20 # 30 lt if # 100 else # 200 then
            else
                # 250
            then
            "#,
            100,
        ),
        (
            r#"
            \include("forth.var")
            # 5 # 10 lt if
                # 30 # 20 lt if # 100 else # 200 then
            else
                # 250
            then
            "#,
            200,
        ),
        (
            r#"
            \include("forth.var")
            # 10 # 5 lt if
                # 100
            else
                # 250
            then
            "#,
            250,
        ),
        (
            r#"
            \include("forth.var")
            # 1
            begin
                dup add
            # 10 cnt_dec_until
            "#,
            1024,
        ),
    ];

    for (src, expected) in cases {
        let (_, res) = run_var(src);
        assert_eq!(res, HaltReason::Returned(Some(*expected)));
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        {
            let (_, _, jres) = run_var_jit(src);
            assert_eq!(jres, HaltReason::Returned(Some(*expected)));
        }
    }

    // Verify examples/fib_forth.var in both Interpreter and JIT
    let mut bytes = assemble_file(Path::new("examples/fib_forth.var")).unwrap();
    bytes.push(b';');
    let mut vm = Vm::new();
    assert_eq!(
        vm.load_and_run(&bytes).unwrap(),
        HaltReason::Returned(Some(7_540_113_804_746_346_429))
    );
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    {
        let mut vm2 = Vm::new();
        let entry = vm2.load_chunk(&bytes).unwrap();
        let mut jit = JitEngine::new(&mut vm2);
        assert_eq!(
            jit.run(&mut vm2, entry),
            HaltReason::Returned(Some(7_540_113_804_746_346_429))
        );
    }
}

#[test]
fn repl_persistent_metaprogramming_and_dict() {
    let bin = env!("CARGO_BIN_EXE_variant");
    let mut child = Command::new(bin)
        .args(["repl", "--jit"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("failed to spawn variant repl");

    {
        let stdin = child.stdin.as_mut().unwrap();
        writeln!(stdin, "/load examples/forth.var").unwrap();
        writeln!(stdin, "\\word triple ( dup dup add add )").unwrap();
        writeln!(stdin, "# 14 triple").unwrap();
        writeln!(stdin, "# 10 # 20 lt if # 99 else # 77 then").unwrap();
        writeln!(stdin, "/dict").unwrap();
        writeln!(stdin, "/q").unwrap();
    }

    let output = child.wait_with_output().expect("wait failed");
    assert!(
        output.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("[1] 42 (0x2a)"), "stdout:\n{}", stdout);
    assert!(stdout.contains("99 (0x63)"), "stdout:\n{}", stdout);
    assert!(stdout.contains("triple(0x80)"), "stdout:\n{}", stdout);
    assert!(stdout.contains("if"), "stdout:\n{}", stdout);
}

#[test]
fn non_aliasing_registers_and_new_primitives_match_jit() {
    // Tests k (Hook), r/w (VM registers r0..r15 including hardware-pinned r0..r3 and L1 r4..r15),
    // o (Over), t/f (ToR/FromR), and q (Poke) across BOTH interpreter and JIT!
    let src = r#"
        \include("forth.var")
        // Exercise hardware regs r0..r3 and L1 regs r4..r7 + fused add/sub/move/branch peepholes
        # 10 w 0
        # 20 w 1
        # 100 w 5
        r 0 # 5 add w 0          // r0 = 15
        r 1 # 3 sub w 1          // r1 = 17
        r 0 r 1 add w 2          // r2 = 32
        r 5 r 2 add w 6          // r6 = 132
        r 6 w 3                  // r3 = 132
        // Exercise t/f (rstack) + o (over)
        # 7 t # 40 # 2 o add add f add  // 40 + 2 + 40 + 7 = 89
        r 3 add                  // 89 + 132 = 221
        // Exercise loop with hardware registers r0 (i) and r1 (limit) and r2 (acc)
        # 0 w 0
        # 10 w 1
        # 0 w 2
        begin
          r 0 r 1 lt
        while
          r 2 r 0 add w 2
          r 0 # 1 add w 0
        repeat
        r 2 add                  // 221 + 45 = 266
        ;
    "#;
    let (_, res_interp) = run_var(src);
    assert_eq!(res_interp, HaltReason::Returned(Some(266)));
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    {
        let (_, _, res_jit) = run_var_jit(src);
        assert_eq!(res_jit, HaltReason::Returned(Some(266)));
    }
}

#[test]
fn vec_primitive_all_modes_and_jit_parity() {
    // Tests all 10 `V` modes (f64 add/mul/axpy/dot/scale/relu/gemm + f32 axpy/dot/gemm)
    // across odd non-multiple-of-16 vector lengths (23) and non-aligned rectangular GEMM (13x19x17),
    // verifying exact numerical accuracy and interpreter-vs-JIT parity.
    let src = r#"
        \include("forth.var")
        // Heap layout (all f64 unless noted):
        //   r0 = a_ptr, r1 = b_ptr, r2 = dst_ptr, r3 = alpha_ptr
        //   r4 = out_dot_ptr, r5 = mat_a, r6 = mat_b, r7 = mat_c
        //   r8 = f32_a, r9 = f32_b, r10 = f32_c, r11 = f32_dot
        // 1. f64 ADD (len=23): dst = a + b
        r 0 r 1 r 2 # 23 # 0 V
        // 2. f64 AXPY (len=23): dst += (*alpha) * b
        r 3 r 1 r 2 # 23 # 2 V
        // 3. f64 MUL (len=23): dst = dst * a
        r 2 r 0 r 2 # 23 # 1 V
        // 4. f64 SCALE (len=23): dst = (*alpha) * dst
        r 3 r 2 r 2 # 23 # 4 V
        // 5. f64 RELU (len=23): dst = max(0, dst)
        r 2 # 0 r 2 # 23 # 5 V
        // 6. f64 DOT (len=23): *out_dot = dot(dst, b)
        r 2 r 1 r 4 # 23 # 3 V
        // 7. f64 GEMM (13 x 19 x 17 packed = 13 | (19<<20) | (17<<40))
        r 5 r 6 r 7 L {{18691717595149}} # 6 V
        // 8. f32 AXPY (len=37): f32_c += (*f32_a) * f32_b
        r 8 r 9 r 10 # 37 # 7 V
        // 9. f32 DOT (len=37): *f32_dot = dot(f32_c, f32_b)
        r 10 r 9 r 11 # 37 # 8 V
        // 10. f32 GEMM (13 x 19 x 17) -> reuse f32 buffers at offset +1024
        r 8 L {{1024}} add r 9 L {{1024}} add r 10 L {{1024}} add L {{18691717595149}} # 9 V
        r 4 [
        ;
    "#;
    let base = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples");
    let code = assemble_str(src, Some(&base)).expect("assemble vec test");

    let run_once = |use_jit: bool| -> (f64, Vec<f64>, f32, Vec<f32>) {
        let mut vm = Vm::new();
        let entry = vm.load_chunk(&code).expect("load_chunk");
        let hp = vm.ctx.heap_base as usize;

        // Allocate non-overlapping buffers inside 1 MiB heap
        let a_ptr = (hp + 0x1000) as *mut f64;
        let b_ptr = (hp + 0x2000) as *mut f64;
        let dst_ptr = (hp + 0x3000) as *mut f64;
        let alpha_ptr = (hp + 0x4000) as *mut f64;
        let out_dot_ptr = (hp + 0x4008) as *mut f64;
        let mat_a = (hp + 0x10000) as *mut f64;
        let mat_b = (hp + 0x20000) as *mut f64;
        let mat_c = (hp + 0x30000) as *mut f64;
        let f32_a = (hp + 0x40000) as *mut f32;
        let f32_b = (hp + 0x44000) as *mut f32;
        let f32_c = (hp + 0x48000) as *mut f32;
        let f32_dot = (hp + 0x4C000) as *mut f32;

        unsafe {
            *alpha_ptr = 1.5f64;
            for i in 0..23 {
                *a_ptr.add(i) = (i as f64) - 10.0;
                *b_ptr.add(i) = 0.25 * (i as f64) + 1.0;
                *dst_ptr.add(i) = 0.0;
            }
            for i in 0..(13 * 17) {
                *mat_a.add(i) = ((i % 7) as f64) - 3.0;
            }
            for i in 0..(17 * 19) {
                *mat_b.add(i) = ((i % 5) as f64) * 0.5 - 1.0;
            }
            for i in 0..(13 * 19) {
                *mat_c.add(i) = 0.0;
            }
            for i in 0..37 {
                *f32_a.add(i) = 2.0f32;
                *f32_b.add(i) = (i as f32) * 0.5 - 5.0;
                *f32_c.add(i) = 1.0f32;
            }
            let ma32 = (hp + 0x40000 + 1024) as *mut f32;
            let mb32 = (hp + 0x44000 + 1024) as *mut f32;
            let mc32 = (hp + 0x48000 + 1024) as *mut f32;
            for i in 0..(13 * 17) {
                *ma32.add(i) = ((i % 7) as f32) - 3.0;
            }
            for i in 0..(17 * 19) {
                *mb32.add(i) = ((i % 5) as f32) * 0.5 - 1.0;
            }
            for i in 0..(13 * 19) {
                *mc32.add(i) = 0.0;
            }
        }

        vm.ctx.regs[0] = a_ptr as u64;
        vm.ctx.regs[1] = b_ptr as u64;
        vm.ctx.regs[2] = dst_ptr as u64;
        vm.ctx.regs[3] = alpha_ptr as u64;
        vm.ctx.regs[4] = out_dot_ptr as u64;
        vm.ctx.regs[5] = mat_a as u64;
        vm.ctx.regs[6] = mat_b as u64;
        vm.ctx.regs[7] = mat_c as u64;
        vm.ctx.regs[8] = f32_a as u64;
        vm.ctx.regs[9] = f32_b as u64;
        vm.ctx.regs[10] = f32_c as u64;
        vm.ctx.regs[11] = f32_dot as u64;

        let res = if use_jit {
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            {
                let mut jit = variant::jit::JitEngine::new(&mut vm);
                jit.run(&mut vm, entry)
            }
            #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
            {
                vm.run_from(entry)
            }
        } else {
            vm.run_from(entry)
        };
        let top_bits = match res {
            HaltReason::Returned(Some(v)) => v,
            other => panic!("unexpected halt: {:?}", other),
        };
        let dot_f64 = f64::from_bits(top_bits);
        let c64 = unsafe { std::slice::from_raw_parts(mat_c, 13 * 19).to_vec() };
        let d32 = unsafe { *f32_dot };
        let c32 = unsafe {
            std::slice::from_raw_parts((hp + 0x48000 + 1024) as *const f32, 13 * 19).to_vec()
        };
        (dot_f64, c64, d32, c32)
    };

    // Reference scalar check
    let mut ref_dot = 0.0f64;
    for i in 0..23 {
        let a = (i as f64) - 10.0;
        let b = 0.25 * (i as f64) + 1.0;
        let mut d = a + b;
        d += 1.5 * b;
        d *= a;
        d *= 1.5;
        if d < 0.0 {
            d = 0.0;
        }
        ref_dot += d * b;
    }
    let mut ref_c64 = vec![0.0f64; 13 * 19];
    for i in 0..13 {
        for k in 0..17 {
            let aik = (((i * 17 + k) % 7) as f64) - 3.0;
            for j in 0..19 {
                let bkj = (((k * 19 + j) % 5) as f64) * 0.5 - 1.0;
                ref_c64[i * 19 + j] += aik * bkj;
            }
        }
    }

    let (id64, ic64, id32, ic32) = run_once(false);
    let (jd64, jc64, jd32, jc32) = run_once(true);

    assert!((id64 - ref_dot).abs() < 1e-9, "interp dot={id64} ref={ref_dot}");
    assert!((jd64 - ref_dot).abs() < 1e-9, "jit dot={jd64} ref={ref_dot}");
    assert!((id64 - jd64).abs() < 1e-12, "interp vs jit dot mismatch: {id64} vs {jd64}");
    for idx in 0..ref_c64.len() {
        assert!((ic64[idx] - ref_c64[idx]).abs() < 1e-9);
        assert!((jc64[idx] - ref_c64[idx]).abs() < 1e-9);
        assert!((ic32[idx] as f64 - ref_c64[idx]).abs() < 1e-4);
        assert!((jc32[idx] as f64 - ref_c64[idx]).abs() < 1e-4);
    }
    assert!((id32 - jd32).abs() < 1e-4);
}

#[test]
fn test_vec_gemv_n1_f64_f32_parity() {
    // Verify the n==1 AVX2+FMA GEMV fast path for non-multiple-of-4 M=11, K=19
    let m = 11usize;
    let k = 19usize;
    let packed: u64 = (m as u64) | (1u64 << 20) | ((k as u64) << 40);

    let mut a64 = vec![0.0f64; m * k];
    let mut x64 = vec![0.0f64; k];
    let mut y64 = vec![1.25f64; m];
    let mut ref64 = y64.clone();
    for i in 0..(m * k) {
        a64[i] = ((i % 7) as f64) * 0.5 - 1.5;
    }
    for j in 0..k {
        x64[j] = ((j % 5) as f64) * 0.25 - 0.5;
    }
    for i in 0..m {
        for j in 0..k {
            ref64[i] += a64[i * k + j] * x64[j];
        }
    }
    unsafe {
        variant::vec_ops::exec_vec_op(
            a64.as_ptr() as u64,
            x64.as_ptr() as u64,
            y64.as_mut_ptr() as u64,
            packed,
            variant_core::VEC_F64_GEMM,
        );
    }
    for i in 0..m {
        assert!((y64[i] - ref64[i]).abs() < 1e-12, "f64 gemv row {i}: {} vs {}", y64[i], ref64[i]);
    }

    let a32: Vec<f32> = a64.iter().map(|&v| v as f32).collect();
    let x32: Vec<f32> = x64.iter().map(|&v| v as f32).collect();
    let mut y32 = vec![1.25f32; m];
    unsafe {
        variant::vec_ops::exec_vec_op(
            a32.as_ptr() as u64,
            x32.as_ptr() as u64,
            y32.as_mut_ptr() as u64,
            packed,
            variant_core::VEC_F32_GEMM,
        );
    }
    for i in 0..m {
        assert!((y32[i] as f64 - ref64[i]).abs() < 1e-5, "f32 gemv row {i}: {} vs {}", y32[i], ref64[i]);
    }
}

static VARIANT_THREADS_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[test]
fn test_vec_gemm_and_gemv_multithreaded_parity() {
    let _env_guard = VARIANT_THREADS_TEST_LOCK.lock().unwrap();
    // Exercise the multi-threaded BLIS GEMM (> 200^3 ops) and GEMV (> 262k ops) paths
    // with non-power-of-two odd dimensions (M=211, N=209, K=205) and verify exact parity
    // between VARIANT_THREADS=1 and VARIANT_THREADS=4.
    let (m, n, k) = (211usize, 209usize, 205usize);
    let packed: u64 = (m as u64) | ((n as u64) << 20) | ((k as u64) << 40);

    let a64: Vec<f64> = (0..m * k).map(|i| [1.0, -0.5, 0.25, -0.125][i & 3]).collect();
    let b64: Vec<f64> = (0..k * n).map(|i| [0.5, 0.25, -0.5, 0.125][i & 3]).collect();
    let mut c64_1t = vec![0.0f64; m * n];
    let mut c64_mt = vec![0.0f64; m * n];

    let a32: Vec<f32> = a64.iter().map(|&v| v as f32).collect();
    let b32: Vec<f32> = b64.iter().map(|&v| v as f32).collect();
    let mut c32_1t = vec![0.0f32; m * n];
    let mut c32_mt = vec![0.0f32; m * n];

    // Also test multi-threaded GEMV (M=515, N=1, K=523 -> 269,345 ops >= 262,144)
    let (gm, gk) = (515usize, 523usize);
    let gpacked: u64 = (gm as u64) | (1u64 << 20) | ((gk as u64) << 40);
    let ga64: Vec<f64> = (0..gm * gk).map(|i| [1.0, -0.5, 0.25, -0.125][i & 3]).collect();
    let gx64: Vec<f64> = (0..gk).map(|i| [0.5, 0.25, -0.5, 0.125][i & 3]).collect();
    let mut gy64_1t = vec![0.0f64; gm];
    let mut gy64_mt = vec![0.0f64; gm];

    unsafe {
        std::env::set_var("VARIANT_THREADS", "1");
        variant::vec_ops::exec_vec_op(
            a64.as_ptr() as u64,
            b64.as_ptr() as u64,
            c64_1t.as_mut_ptr() as u64,
            packed,
            variant_core::VEC_F64_GEMM,
        );
        variant::vec_ops::exec_vec_op(
            a32.as_ptr() as u64,
            b32.as_ptr() as u64,
            c32_1t.as_mut_ptr() as u64,
            packed,
            variant_core::VEC_F32_GEMM,
        );
        variant::vec_ops::exec_vec_op(
            ga64.as_ptr() as u64,
            gx64.as_ptr() as u64,
            gy64_1t.as_mut_ptr() as u64,
            gpacked,
            variant_core::VEC_F64_GEMM,
        );

        std::env::set_var("VARIANT_THREADS", "4");
        variant::vec_ops::exec_vec_op(
            a64.as_ptr() as u64,
            b64.as_ptr() as u64,
            c64_mt.as_mut_ptr() as u64,
            packed,
            variant_core::VEC_F64_GEMM,
        );
        variant::vec_ops::exec_vec_op(
            a32.as_ptr() as u64,
            b32.as_ptr() as u64,
            c32_mt.as_mut_ptr() as u64,
            packed,
            variant_core::VEC_F32_GEMM,
        );
        variant::vec_ops::exec_vec_op(
            ga64.as_ptr() as u64,
            gx64.as_ptr() as u64,
            gy64_mt.as_mut_ptr() as u64,
            gpacked,
            variant_core::VEC_F64_GEMM,
        );
        std::env::remove_var("VARIANT_THREADS");
    }

    for i in 0..(m * n) {
        assert_eq!(c64_1t[i].to_bits(), c64_mt[i].to_bits(), "f64 MT mismatch at {i}");
        assert_eq!(c32_1t[i].to_bits(), c32_mt[i].to_bits(), "f32 MT mismatch at {i}");
    }
    for i in 0..gm {
        assert_eq!(gy64_1t[i].to_bits(), gy64_mt[i].to_bits(), "f64 GEMV MT mismatch at {i}");
    }
}

#[test]
fn test_linalg_macros_floats_vectors_matrices_and_jit_parity() {
    let src = r#"
        \include("linalg.var")

        // Vectors: a = [2.0, 3.0], b = [4.0, 5.0]
        \f64vec a ( 2.0, 3.0 )
        \f64vec b ( 4.0, 5.0 )
        \f64zeros c ( 2 )

        // c = a * b = [8.0, 15.0], then c += 2.0 * a => [12.0, 21.0]
        a b c a_len vmul
        \f64(2.0) a c a_len vaxpy_s

        // dot(c, b) = 12*4 + 21*5 = 153.0
        c b a_len vdot_val

        // 2x3 * 3x2 rectangular matrix multiply via \f64mat + \dims
        \f64mat A (
            1, 2, 3 ;
            4, 5, 6
        )
        \f64mat B (
            7, 8 ;
            9, 10 ;
            11, 12
        )
        \f64mat_zeros C ( 2, 2 )
        A B C C_len \dims(2, 2, 3) dgemm_eq
        // C = [[58, 64], [139, 154]]

        // Matrix-vector multiply: y = C * [1, -0.5] = [58 - 32, 139 - 77] = [26, 62]
        \f64vec x ( 1.0, -0.5 )
        \f64zeros y ( 2 )
        C x y C_rows C_cols dgemv_eq

        // Push y[0] (26.0) and y[1] (62.0), plus f64_abs(-3.5) = 3.5
        y # 0 f64_get
        y # 1 f64_get
        \f64(-3.5) f64_abs

        // Also test f32 vector dot: [1.5f, 2.0f] . [4.0f, -1.0f] = 4.0f
        \f32vec fa ( 1.5, 2.0 )
        \f32vec fb ( 4.0, -1.0 )
        fa fb fa_len sdot_val
        ;
    "#;
    let base = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples");
    let code = assemble_str(src, Some(&base)).expect("assemble linalg macros");

    let run = |use_jit: bool| -> Vec<u64> {
        let mut vm = Vm::new();
        let entry = vm.load_chunk(&code).expect("load_chunk");
        let res = if use_jit {
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            {
                let mut jit = variant::jit::JitEngine::new(&mut vm);
                jit.run(&mut vm, entry)
            }
            #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
            {
                vm.run_from(entry)
            }
        } else {
            vm.run_from(entry)
        };
        assert!(matches!(res, HaltReason::Returned(_)), "unexpected halt: {:?}", res);
        vm.stack_slice().to_vec()
    };

    let s_interp = run(false);
    let s_jit = run(true);
    assert_eq!(s_interp, s_jit, "interp vs jit stack mismatch");
    assert_eq!(s_jit.len(), 5);
    assert_eq!(f64::from_bits(s_jit[0]), 153.0);
    assert_eq!(f64::from_bits(s_jit[1]), 26.0);
    assert_eq!(f64::from_bits(s_jit[2]), 62.0);
    assert_eq!(f64::from_bits(s_jit[3]), 3.5);
    assert_eq!(f32::from_bits(s_jit[4] as u32), 4.0f32);
}

#[test]
fn test_repl_linalg_interactive_show_and_f64() {
    let bin = env!("CARGO_BIN_EXE_variant");
    let linalg_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/linalg.var");
    let input = "\
\\f64mat A ( 1, 2 ; 3, 4 )
\\f64mat B ( 5, 6 ; 7, 8 )
\\f64mat_zeros C ( 2, 2 )
A B C C_len # 2 dgemm_eq
/show C
\\f64vec x ( 5, 7 )
\\f64zeros y ( 2 )
A x y A_rows A_cols dgemv_eq
/show y
x y # 2 vdot_val
/f64
/quit
";
    let mut child = Command::new(bin)
        .args(["repl", "--jit", "--load", linalg_path.to_str().unwrap()])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn repl");
    child.stdin.as_mut().unwrap().write_all(input.as_bytes()).unwrap();
    let out = child.wait_with_output().expect("wait repl");
    assert!(out.status.success(), "stderr: {}", String::from_utf8_lossy(&out.stderr));
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("[ 19, 22 ]"), "missing C row 0 in:\n{}", stdout);
    assert!(stdout.contains("[ 43, 50 ]"), "missing C row 1 in:\n{}", stdout);
    assert!(stdout.contains("[ 19, 43 ]"), "missing y vector in:\n{}", stdout);
    // dot([5, 7], [19, 43]) = 95 + 301 = 396
    assert!(stdout.contains("[1] 396"), "missing dot result 396 in:\n{}", stdout);
}

#[test]
fn test_gemm_set_overwrite_and_fused_vadd_vrelu_jit_parity() {
    let _env_guard = VARIANT_THREADS_TEST_LOCK.lock().unwrap();
    // 1. Test `VEC_F64_GEMM_SET` (22) and `VEC_F32_GEMM_SET` (25) overwrite dirty C/y buffers
    //    across odd multi-K-slab dimensions (M=67, N=53, K=301 -> >1 KC=256 slab) and 1T vs MT!
    let (m, n, k) = (211usize, 209usize, 301usize);
    let packed: u64 = (m as u64) | ((n as u64) << 20) | ((k as u64) << 40);
    let a64: Vec<f64> = (0..m * k).map(|i| [1.0, -0.5, 0.25, -0.125][i & 3]).collect();
    let b64: Vec<f64> = (0..k * n).map(|i| [0.5, 0.25, -0.5, 0.125][i & 3]).collect();
    let mut c64_dirty_1t = vec![999.0f64; m * n];
    let mut c64_dirty_mt = vec![-777.0f64; m * n];
    let mut c64_ref = vec![0.0f64; m * n];

    let a32: Vec<f32> = a64.iter().map(|&v| v as f32).collect();
    let b32: Vec<f32> = b64.iter().map(|&v| v as f32).collect();
    let mut c32_dirty_1t = vec![999.0f32; m * n];
    let mut c32_dirty_mt = vec![-777.0f32; m * n];
    let mut c32_ref = vec![0.0f32; m * n];

    unsafe {
        std::env::set_var("VARIANT_THREADS", "1");
        variant::vec_ops::exec_vec_op(
            a64.as_ptr() as u64,
            b64.as_ptr() as u64,
            c64_ref.as_mut_ptr() as u64,
            packed,
            variant_core::VEC_F64_GEMM,
        );
        variant::vec_ops::exec_vec_op(
            a64.as_ptr() as u64,
            b64.as_ptr() as u64,
            c64_dirty_1t.as_mut_ptr() as u64,
            packed,
            variant_core::VEC_F64_GEMM_SET,
        );
        variant::vec_ops::exec_vec_op(
            a32.as_ptr() as u64,
            b32.as_ptr() as u64,
            c32_ref.as_mut_ptr() as u64,
            packed,
            variant_core::VEC_F32_GEMM,
        );
        variant::vec_ops::exec_vec_op(
            a32.as_ptr() as u64,
            b32.as_ptr() as u64,
            c32_dirty_1t.as_mut_ptr() as u64,
            packed,
            variant_core::VEC_F32_GEMM_SET,
        );

        std::env::set_var("VARIANT_THREADS", "4");
        variant::vec_ops::exec_vec_op(
            a64.as_ptr() as u64,
            b64.as_ptr() as u64,
            c64_dirty_mt.as_mut_ptr() as u64,
            packed,
            variant_core::VEC_F64_GEMM_SET,
        );
        variant::vec_ops::exec_vec_op(
            a32.as_ptr() as u64,
            b32.as_ptr() as u64,
            c32_dirty_mt.as_mut_ptr() as u64,
            packed,
            variant_core::VEC_F32_GEMM_SET,
        );
        std::env::remove_var("VARIANT_THREADS");
    }
    for i in 0..(m * n) {
        assert_eq!(c64_dirty_1t[i].to_bits(), c64_ref[i].to_bits());
        assert_eq!(c64_dirty_mt[i].to_bits(), c64_ref[i].to_bits());
        assert_eq!(c32_dirty_1t[i].to_bits(), c32_ref[i].to_bits());
        assert_eq!(c32_dirty_mt[i].to_bits(), c32_ref[i].to_bits());
    }

    // 2. Test JIT register-direct `dgemm_set` + fused `vadd` + `vrelu` + `vdot` on odd tail len=37
    let src = r#"
        \include("linalg.var")
        // Allocate dirty y[37], x[37], bias[37], A[37*37], out_dot[1] on heap + 8192
        heap L {{8192}} add w 4                      // A (37*37 f64)
        heap L {{19648}} add w 1                     // x (37 f64)
        heap L {{20000}} add w 5                     // b (37 f64)
        heap L {{20352}} add w 6                     // y (37 f64, pre-filled with 999.0!)
        heap L {{20704}} add w 7                     // dot scalar
        # 37 w 11
        L {{0x0000250000100025}} w 12                // M=37, N=1, K=37

        # 0 w 0
        begin r 0 # 37 lt while
          \f64(999.0) r 6 r 0 f64_set
          \f64(0.5)   r 1 r 0 f64_set
          \f64(-2.0)  r 5 r 0 f64_set
          r 0 # 1 add w 0
        repeat
        # 0 w 0
        begin r 0 L {{1369}} lt while
          \f64(0.25) r 4 r 0 f64_set
          r 0 # 1 add w 0
        repeat
        // Make row 3 positive after bias (-2.0): 37 * (1.0 * 0.5) - 2.0 = 16.5
        # 0 w 0
        begin r 0 # 37 lt while
          \f64(1.0) r 4 # 111 r 0 add f64_set
          r 0 # 1 add w 0
        repeat

        r 4 r 1 r 6 r 12 dgemm_set
        r 6 r 5 r 6 r 11 vadd
        r 6 # 0 r 6 r 11 vrelu
        r 6 r 1 r 7 r 11 vdot
        r 7 ld64
        ;
    "#;
    let base = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples");
    let code = assemble_str(src, Some(&base)).expect("assemble fused vadd+vrelu");

    let run = |use_jit: bool| -> u64 {
        let mut vm = Vm::new();
        let entry = vm.load_chunk(&code).expect("load");
        let res = if use_jit {
            let mut jit = variant::jit::JitEngine::new(&mut vm);
            jit.run(&mut vm, entry)
        } else {
            vm.run_from(entry)
        };
        assert!(matches!(res, HaltReason::Returned(_)));
        vm.stack_slice()[0]
    };
    let v_interp = run(false);
    let v_jit = run(true);
    assert_eq!(v_interp, v_jit);
    // All rows != 3 have 37*(0.25*0.5) - 2.0 = 4.625 - 2.0 = 2.625 (36 rows)
    // Row 3 has 37*(1.0*0.5) - 2.0 = 18.5 - 2.0 = 16.5 (1 row)
    // dot with x=0.5: 0.5 * (36 * 2.625 + 16.5) = 0.5 * (94.5 + 16.5) = 55.5
    assert_eq!(f64::from_bits(v_jit), 55.5);
}

#[test]
fn test_multithreaded_level1_vec_ops_parity() {
    let _env_guard = VARIANT_THREADS_TEST_LOCK.lock().unwrap();
    // Exercise ALL Level-1 vector operations (`vadd`, `vmul`, `vaxpy`, `vdot`, `vscale`, `vrelu`,
    // fused `vadd+vrelu`, `saxpy`, `sdot`) at `len = 100_003 >= 65_536` across 1-thread vs 4-thread
    // AND Interpreter vs JIT!
    let n = 100_003usize;
    let src = r#"
        \include("linalg.var")
        // Allocate 4 x 100_003 f64 buffers (~3.2 MiB) + f32 buffers (~1.6 MiB) via mmap trap 3
        L {{5242880}} # 3 ~ w 10
        r 10 w 4                                  // a64 (800_024 B)
        r 10 L {{819200}} add w 5                 // b64
        r 10 L {{1638400}} add w 6                // d64
        r 10 L {{2457600}} add w 7                // scalar box (alpha64, out_dot64, alpha32, out_dot32)
        r 10 L {{2465792}} add w 8                // a32
        r 10 L {{2875392}} add w 9                // b32
        L {{100003}} w 11

        // Fill deterministic dyadic values
        # 0 w 0
        begin r 0 r 11 lt while
          r 0 # 3 and # 1 lt
          if \f64(0.5) else \f64(-0.25) then
          r 4 r 0 f64_set
          \f64(0.75) r 5 r 0 f64_set
          r 0 # 1 add w 0
        repeat

        // 1. vadd + vrelu (fused in JIT -> dispatches to VEC_F64_ADD_RELU_FUSED at len >= 65536!)
        r 4 r 5 r 6 r 11 vadd
        r 6 # 0 r 6 r 11 vrelu
        // 2. vmul + vaxpy + vscale
        r 6 r 4 r 6 r 11 vmul
        \f64(2.0) r 7 st64
        r 7 r 5 r 6 r 11 vaxpy
        \f64(0.5) r 7 st64
        r 7 r 6 r 6 r 11 vscale
        // 3. vrelu standalone (via stack-popped `# 5 V` too!)
        r 6 # 0 r 6 r 11 # 5 V
        // 4. vdot
        r 6 r 5 r 7 # 8 add r 11 vdot

        // 5. f32 saxpy + sdot at len = 100_003
        # 0 w 0
        begin r 0 r 11 lt while
          \f32(0.5)  r 8 r 0 # 2 shl add st64
          \f32(0.25) r 9 r 0 # 2 shl add st64
          r 0 # 1 add w 0
        repeat
        \f32(2.0) r 7 # 16 add st64
        r 7 # 16 add r 8 r 9 r 11 saxpy
        r 8 r 9 r 7 # 24 add r 11 sdot

        r 7 # 8 add ld64
        r 7 # 24 add ld64 L {{0xffffffff}} and
        r 10 L {{5242880}} # 4 ~ drop
        ;
    "#;
    let base = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples");
    let code = assemble_str(src, Some(&base)).expect("assemble large level1 vec test");

    let run = |use_jit: bool, threads: &str| -> Vec<u64> {
        unsafe {
            std::env::set_var("VARIANT_THREADS", threads);
        }
        let mut vm = Vm::new();
        let entry = vm.load_chunk(&code).expect("load");
        let res = if use_jit {
            let mut jit = variant::jit::JitEngine::new(&mut vm);
            jit.run(&mut vm, entry)
        } else {
            vm.run_from(entry)
        };
        assert!(matches!(res, HaltReason::Returned(_)));
        vm.stack_slice().to_vec()
    };

    let s_interp_1t = run(false, "1");
    let s_jit_1t = run(true, "1");
    let s_jit_4t = run(true, "4");
    let s_jit_16t = run(true, "16");
    unsafe {
        std::env::remove_var("VARIANT_THREADS");
    }

    assert_eq!(s_interp_1t, s_jit_1t, "interp vs jit 1T mismatch for len={n}");
    assert_eq!(s_jit_1t, s_jit_4t, "jit 1T vs 4T mismatch for len={n}");
    assert_eq!(s_jit_1t, s_jit_16t, "jit 1T vs 16T mismatch for len={n}");
    // Verify f32 saxpy+sdot exact value: b32 = 0.25 + 2.0*0.5 = 1.25; dot(0.5, 1.25) * 100003 = 62501.875
    assert_eq!(f32::from_bits(s_jit_16t[1] as u32), 62501.875f32);
}

#[test]
fn test_arithmetic_expression_parser_interp_and_jit() {
    let bin = env!("CARGO_BIN_EXE_variant");
    let calc_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/calc.var");
    let input = "\
2 + 3 * 4
(2 + 3) * 4
100 - 30 - 15 + 5
20 / 5 * 2
-5 * -7 + 100 / 3
-100 / 3
100 / -3
-100 / -3
---(3 + 4) * +(2 - -5)
(((1 + 2) * (3 + 4)) - ((5 - 6) * (7 + 8)))
0 * 999999999
-9223372036854775808
-9223372036854775808 / 2
9223372036854775807 - 9223372036854775806

   \t  
10 / 0
1 + (2 * 3) / (4 - 4)
2 + * 3
(1 + 2
1 + 2)
()
42 abc";

    let expected = "\
14
20
60
8
68
-33
-33
33
-49
36
0
-9223372036854775808
-4611686018427387904
1
error: division by zero
error: division by zero
error: syntax error
error: syntax error
error: syntax error
error: syntax error
error: syntax error
";

    for use_jit in [false, true] {
        let mut cmd = Command::new(bin);
        cmd.arg("run").arg(&calc_path);
        if use_jit {
            cmd.arg("--jit");
        }
        let mut child = cmd
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn calc.var");
        child
            .stdin
            .as_mut()
            .unwrap()
            .write_all(input.as_bytes())
            .unwrap();
        let out = child.wait_with_output().expect("wait calc.var");
        assert!(
            out.status.success(),
            "calc.var failed (jit={use_jit}): {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert_eq!(stdout, expected, "calc.var output mismatch (jit={use_jit})");
    }
}

#[test]
fn test_jit_fast_block_standalone_if_while_until_and_early_ret_parity() {
    // Regression torture test for pure-return `fast_blocks` (both inlined <=112B and non-inlined >112B)
    // using standalone `if`/`else`/`then`, standalone `while`/`repeat`, standalone `until`, and early `;`
    // inside `if ... ; then` where the condition comes from a predicate word (not adjacent `lt`/`gt`).
    let src = r#"
        \include("forth.var")

        \word is_even_flag (
            # 1 and # 1 lt
        )

        \word is_stop_flag (
            # 1 lt
        )

        // Small inlinable fast_block with early `;` inside standalone `if`
        \word classify_small (
            dup is_stop_flag if drop # 99 ; then
            is_even_flag if # 10 else # 20 then
        )

        // Larger (>112B) non-inlined fast_block exercising standalone `while` and standalone `until`
        \word accum_mixed (
            w 0
            # 0 w 1
            // Standalone `while` driven by predicate word
            begin
                r 0 is_stop_flag not
            while
                r 0 classify_small r 1 add w 1
                r 0 # 1 sub w 0
            repeat
            // Standalone `until` driven by predicate word
            # 5 w 2
            begin
                r 1 r 2 add w 1
                r 2 # 1 sub w 2
                r 2 is_stop_flag
            until
            // Extra arithmetic padding so bytecode_size > 112 (forces non-inlined `call fast_native`)
            r 1 # 1 add # 1 sub # 2 add # 2 sub # 3 add # 3 sub
            # 4 add # 4 sub # 5 add # 5 sub # 6 add # 6 sub
            classify_small r 1 add
        )

        # 0 classify_small
        # 6 accum_mixed
        # 7 accum_mixed
        ;
    "#;
    let base = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples");
    let code = assemble_str(src, Some(&base)).expect("assemble fast_block control-flow test");

    let run = |use_jit: bool| -> Vec<u64> {
        let mut vm = Vm::new();
        let entry = vm.load_chunk(&code).expect("load");
        let res = if use_jit {
            let mut jit = JitEngine::new(&mut vm);
            jit.run(&mut vm, entry)
        } else {
            vm.run_from(entry)
        };
        assert!(matches!(res, HaltReason::Returned(_)), "unexpected halt: {:?}", res);
        vm.stack_slice().to_vec()
    };

    let s_interp = run(false);
    let s_jit = run(true);
    assert_eq!(s_interp, s_jit, "fast_block standalone if/while/until mismatch");
    // #0 classify_small = 99
    // #6 accum_mixed: (6->10, 5->20, 4->10, 3->20, 2->10, 1->20 => 90) + (5+4+3+2+1=15 => 105) + classify_small(105)=20 => 125
    // #7 accum_mixed: (7->20 + 90 = 110) + 15 = 125; classify_small(125)=20 => 145
    assert_eq!(s_jit, vec![99, 125, 145]);
}

#[test]
fn test_jit_nested_fast_block_else_and_zero_arg_getter_abi() {
    // Regression test for:
    // 1. 0-input 1-output `fast_block` (`tp`: `tos_in_rbp_in = false, tos_in_rbp_out = true`)
    //    called via non-inlined `call fast_native` at `inline_depth == 2` across nested `else` blocks.
    // 2. Non-terminal `dup # 0 gt if ... else drop then <more>` inside `fast_block` & top-level blocks.
    let src = r#"
        \include("forth.var")

        \word tp_base ( heap L {{512}} add )

        \word inner_scan (
            begin
                r 3 r 7 lt
            while
                r 6 r 3 # 3 shl add ld64
                dup r 4 gt if w 4 r 3 w 5 else drop then
                r 3 # 1 add w 3
            repeat
        )

        \word mid_rescan (
            # 0 w 4  # 0 w 5
            tp_base # 64 add w 6
            tp_base # 16 add ld64 w 7
            # 0 w 3
            inner_scan
            r 4 tp_base st64
            r 5 tp_base # 8 add st64
        )

        \word outer_check (
            tp_base # 24 add
            dup ld64 # 0 gt if # 0 swap st64 mid_rescan else drop then
            tp_base ld64
            dup # 0 gt if # 10 add else drop # 77 then
            tp_base # 8 add ld64 add
        )

        \word top_driver (
            # 0 w 2
            # 0 w 8
            begin
                r 2 # 3 lt
            while
                outer_check r 8 add w 8
                r 2 # 1 add w 2
            repeat
            r 8
        )

        // Populate tp_base[64..96] = [12, 45, 30, 9], len = 4, dirty = 1
        # 4  tp_base # 16 add st64
        # 1  tp_base # 24 add st64
        # 12 tp_base # 64 add st64
        # 45 tp_base # 72 add st64
        # 30 tp_base # 80 add st64
        # 9  tp_base # 88 add st64
        top_driver
        ;
    "#;
    let base = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples");
    let code = assemble_str(src, Some(&base)).expect("assemble nested fast_block else test");

    let run = |use_jit: bool| -> Vec<u64> {
        let mut vm = Vm::new();
        let entry = vm.load_chunk(&code).expect("load");
        let res = if use_jit {
            let mut jit = JitEngine::new(&mut vm);
            jit.run(&mut vm, entry)
        } else {
            vm.run_from(entry)
        };
        assert!(matches!(res, HaltReason::Returned(_)), "unexpected halt: {:?}", res);
        vm.stack_slice().to_vec()
    };

    let s_interp = run(false);
    let s_jit = run(true);
    assert_eq!(s_interp, s_jit, "nested fast_block else / 0-arg getter ABI mismatch");
    // Iter 0: dirty=1 -> max=45 at idx=1 -> (45 + 10) + 1 = 56; dirty becomes 0
    // Iter 1 & 2: dirty=0 -> keeps max=45, idx=1 -> 56 each -> 56 * 3 = 168
    assert_eq!(s_jit, vec![168]);
}

#[test]
fn test_branch_rel8_overflow_rejected_at_compile_time() {
    let base = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples");
    let body_140_nops = ". ".repeat(140);

    // 1. Oversized short `else` (> 127 bytes without `lelse`) must fail with a helpful diagnostic
    let src_else = format!(
        "\\include(\"forth.var\")\n# 1 # 0 gt if # 1 else {} # 2 then ;",
        body_140_nops
    );
    let err_else = assemble_str(&src_else, Some(&base)).expect_err("oversized short else must fail");
    assert!(
        err_else.contains("exceeds 127-byte rel8") && err_else.contains("lelse"),
        "unexpected error for oversized else: {err_else}"
    );

    // 2. Oversized `cnt_dec_until` (> 128 bytes) must fail cleanly at compile time
    let src_cnt = format!(
        "\\include(\"forth.var\")\nbegin {} # 3 cnt_dec_until ;",
        body_140_nops
    );
    let err_cnt = assemble_str(&src_cnt, Some(&base)).expect_err("oversized cnt_dec_until must fail");
    assert!(
        err_cnt.contains("exceeds 128-byte rel8"),
        "unexpected error for oversized cnt_dec_until: {err_cnt}"
    );
}

#[test]
fn test_gemm_trans_a_trans_b_all_modes_f64_f32_1t_16t_parity() {
    // Non-tile-aligned dimensions large enough to exercise both 1-thread and 16-thread BLIS paths
    // (`M * N * K = 131 * 277 * 263 = 9,543,481 >= 8,388,608`), edge micro-panels, and L1/L2 slabs!
    let (m, n, k) = (131usize, 277usize, 263usize);
    let packed_dims = (m as u64) | ((n as u64) << 20) | ((k as u64) << 40);

    let a_nn: Vec<f64> = (0..m * k)
        .map(|idx| ((idx * 17 + 5) % 97) as f64 * 0.03125 - 1.5)
        .collect();
    let mut a_tn = vec![0.0f64; k * m];
    for i in 0..m {
        for kk in 0..k {
            a_tn[kk * m + i] = a_nn[i * k + kk];
        }
    }

    let b_nn: Vec<f64> = (0..k * n)
        .map(|idx| ((idx * 29 + 11) % 89) as f64 * 0.03125 - 1.25)
        .collect();
    let mut b_nt = vec![0.0f64; n * k];
    for kk in 0..k {
        for j in 0..n {
            b_nt[j * k + kk] = b_nn[kk * n + j];
        }
    }

    let c_init: Vec<f64> = (0..m * n)
        .map(|idx| ((idx * 7 + 3) % 53) as f64 * 0.0625 - 1.0)
        .collect();

    // Reference C_prod = A * B
    let mut c_prod = vec![0.0f64; m * n];
    for i in 0..m {
        for kk in 0..k {
            let aik = a_nn[i * k + kk];
            for j in 0..n {
                c_prod[i * n + j] += aik * b_nn[kk * n + j];
            }
        }
    }

    for &threads in &["1", "16"] {
        unsafe {
            std::env::set_var("VARIANT_THREADS", threads);
        }
        for &trans_a in &[false, true] {
            for &trans_b in &[false, true] {
                for &zero_c in &[false, true] {
                    let flags = (if zero_c { variant_core::VEC_FLAG_ZERO_C } else { 0 })
                        | (if trans_a { variant_core::VEC_FLAG_TRANS_A } else { 0 })
                        | (if trans_b { variant_core::VEC_FLAG_TRANS_B } else { 0 });

                    // 1. f64 DGEMM
                    let a64 = if trans_a { &a_tn } else { &a_nn };
                    let b64 = if trans_b { &b_nt } else { &b_nn };
                    let mut c64 = c_init.clone();
                    unsafe {
                        variant::vec_ops::exec_vec_op(
                            a64.as_ptr() as u64,
                            b64.as_ptr() as u64,
                            c64.as_mut_ptr() as u64,
                            packed_dims,
                            variant_core::VEC_F64_GEMM | flags,
                        );
                    }
                    for idx in 0..m * n {
                        let exp = if zero_c {
                            c_prod[idx]
                        } else {
                            c_init[idx] + c_prod[idx]
                        };
                        assert!(
                            (c64[idx] - exp).abs() < 1e-11,
                            "f64 GEMM mismatch (T={threads}, ta={trans_a}, tb={trans_b}, zc={zero_c}) at {idx}: got {} vs {}",
                            c64[idx],
                            exp
                        );
                    }

                    // 2. f32 SGEMM
                    let a32: Vec<f32> = a64.iter().map(|&v| v as f32).collect();
                    let b32: Vec<f32> = b64.iter().map(|&v| v as f32).collect();
                    let mut c32: Vec<f32> = c_init.iter().map(|&v| v as f32).collect();
                    unsafe {
                        variant::vec_ops::exec_vec_op(
                            a32.as_ptr() as u64,
                            b32.as_ptr() as u64,
                            c32.as_mut_ptr() as u64,
                            packed_dims,
                            variant_core::VEC_F32_GEMM | flags,
                        );
                    }
                    for idx in 0..m * n {
                        let exp = if zero_c {
                            c_prod[idx] as f32
                        } else {
                            (c_init[idx] + c_prod[idx]) as f32
                        };
                        assert!(
                            (c32[idx] - exp).abs() < 1e-3,
                            "f32 GEMM mismatch (T={threads}, ta={trans_a}, tb={trans_b}, zc={zero_c}) at {idx}: got {} vs {}",
                            c32[idx],
                            exp
                        );
                    }
                }
            }
        }
    }
    unsafe {
        std::env::remove_var("VARIANT_THREADS");
    }

    // 3. Also verify end-to-end `.var` macros (`dgemm_set_nt_mnk`, `dgemm_tn_mnk`, `sgemm_set_nt_mnk`) under interp & JIT
    let src = r#"
        \include("linalg.var")
        // A = [[1, 2, 3], [4, 5, 6]] (2x3), B_T = [[1, 2, 3], [4, 5, 6]] (2x3) -> A * B_T^T = [[14, 32], [32, 77]]
        \f64mat A ( 1.0 2.0 3.0 ; 4.0 5.0 6.0 )
        \f64mat C ( 9.0 9.0 ; 9.0 9.0 )
        A A C # 2 # 2 # 3 dgemm_set_nt_mnk
        C # 0 f64_get
        C # 1 f64_get
        C # 2 f64_get
        C # 3 f64_get
        ;
    "#;
    let base = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples");
    let code = assemble_str(src, Some(&base)).expect("assemble dgemm_set_nt_mnk");
    for use_jit in [false, true] {
        let mut vm = Vm::new();
        let entry = vm.load_chunk(&code).expect("load");
        let res = if use_jit {
            let mut jit = JitEngine::new(&mut vm);
            jit.run(&mut vm, entry)
        } else {
            vm.run_from(entry)
        };
        assert!(matches!(res, HaltReason::Returned(_)));
        let vals: Vec<f64> = vm.stack_slice().iter().map(|&b| f64::from_bits(b)).collect();
        assert_eq!(vals, vec![14.0, 32.0, 32.0, 77.0]);
    }
}

#[test]
fn test_core_mul_and_udivmod_interp_slow_and_jit_parity() {
    // Test PRIM_MUL (`*`) and PRIM_UDIVMOD (`/`) across:
    // - 64-bit wrapping overflow (`u64::MAX * u64::MAX`, SplitMix64 constants)
    // - Normal unsigned division + remainder (`udivmod`, `udiv`, `umod`)
    // - Total division by zero (`(a, 0) -> (0, a)` in interp, trace/slow interp, and JIT!)
    // - Inlined leaves and pure-return `fast_blocks`
    let src = r#"
        \include("forth.var")

        // Inlinable leaf helper (< 16 ops) using `mul` and `umod`
        \word mix_leaf (
            L {{0xbf58476d1ce4e5b9}} mul
            L {{1000000007}} umod
        )

        // Pure-return fast_block loop using `mul`, `udivmod`, `udiv`, and `b == 0`
        \word poly_div_acc (
            w 0
            # 1 w 1
            begin
                r 0 # 0 gt
            while
                r 1 # 131 mul r 0 add mix_leaf w 1
                r 0 # 1 sub w 0
            repeat
            r 1
        )

        L {{0xffffffffffffffff}} L {{0xffffffffffffffff}} *
        L {{12345678901234567890}} L {{987654321}} /
        L {{1000000}} L {{256}} udiv
        L {{1000000}} L {{256}} umod
        L {{0xdeadbeefcafebabe}} # 0 /
        # 25 poly_div_acc
        ;
    "#;
    let base = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples");
    let code = assemble_str(src, Some(&base)).expect("assemble mul/udivmod test");

    let run = |mode: u8| -> Vec<u64> {
        let mut vm = Vm::new();
        if mode == 1 {
            vm.step_limit = Some(10_000_000); // forces `run_slow` interpreter path!
        }
        let entry = vm.load_chunk(&code).expect("load");
        let res = if mode == 2 {
            let mut jit = JitEngine::new(&mut vm);
            jit.run(&mut vm, entry)
        } else {
            vm.run_from(entry)
        };
        assert!(matches!(res, HaltReason::Returned(_)), "mode {mode} failed: {:?}", res);
        vm.stack_slice().to_vec()
    };

    let s_fast = run(0);
    let s_slow = run(1);
    let s_jit = run(2);
    assert_eq!(s_fast, s_slow, "interp fast vs slow mismatch");
    assert_eq!(s_fast, s_jit, "interp vs jit mismatch");

    assert_eq!(s_jit[0], u64::MAX.wrapping_mul(u64::MAX)); // 1
    assert_eq!(s_jit[1], 12345678901234567890u64 / 987654321u64);
    assert_eq!(s_jit[2], 12345678901234567890u64 % 987654321u64);
    assert_eq!(s_jit[3], 1_000_000u64 / 256);
    assert_eq!(s_jit[4], 1_000_000u64 % 256);
    assert_eq!(s_jit[5], 0);
    assert_eq!(s_jit[6], 0xdead_beef_cafe_babeu64);
}

#[test]
fn test_f32_vec_suite_and_avx2_vexp_vrsqrt_accuracy_and_mt_parity() {
    let n = 100_003usize; // >= 65,536 (exercises 16-core ParallelPool + vector tails!)

    // 1. Test `vexp` & `vrsqrt` (`f64`) + `sadd`, `smul`, `sscale`, `srelu`, `sexp`, `srsqrt` (`f32`)
    let x64: Vec<f64> = (0..n)
        .map(|i| -40.0 + (i as f64 / n as f64) * 80.0)
        .collect();
    let pos64: Vec<f64> = (0..n)
        .map(|i| 1e-5 + ((i * 37 + 13) % 10007) as f64 * 0.01)
        .collect();

    let a32: Vec<f32> = (0..n)
        .map(|i| -20.0 + (i as f32 / n as f32) * 40.0)
        .collect();
    let b32: Vec<f32> = (0..n)
        .map(|i| ((i * 19 + 7) % 1009) as f32 * 0.01 - 5.0)
        .collect();
    let pos32: Vec<f32> = (0..n)
        .map(|i| 1e-5 + ((i * 41 + 3) % 9973) as f32 * 0.01)
        .collect();

    for &threads in &["1", "16"] {
        unsafe {
            std::env::set_var("VARIANT_THREADS", threads);
        }
        let mut out_exp64 = vec![0.0f64; n];
        let mut out_rsqrt64 = vec![0.0f64; n];
        let mut out_add32 = vec![0.0f32; n];
        let mut out_mul32 = vec![0.0f32; n];
        let mut out_scale32 = vec![0.0f32; n];
        let mut out_relu32 = vec![0.0f32; n];
        let mut out_exp32 = vec![0.0f32; n];
        let mut out_rsqrt32 = vec![0.0f32; n];
        let alpha32: f32 = 2.5;

        unsafe {
            variant::vec_ops::exec_vec_op(
                x64.as_ptr() as u64,
                0,
                out_exp64.as_mut_ptr() as u64,
                n as u64,
                variant_core::VEC_F64_EXP,
            );
            variant::vec_ops::exec_vec_op(
                pos64.as_ptr() as u64,
                0,
                out_rsqrt64.as_mut_ptr() as u64,
                n as u64,
                variant_core::VEC_F64_RSQRT,
            );
            variant::vec_ops::exec_vec_op(
                a32.as_ptr() as u64,
                b32.as_ptr() as u64,
                out_add32.as_mut_ptr() as u64,
                n as u64,
                variant_core::VEC_F32_ADD,
            );
            variant::vec_ops::exec_vec_op(
                a32.as_ptr() as u64,
                b32.as_ptr() as u64,
                out_mul32.as_mut_ptr() as u64,
                n as u64,
                variant_core::VEC_F32_MUL,
            );
            variant::vec_ops::exec_vec_op(
                (&alpha32 as *const f32) as u64,
                b32.as_ptr() as u64,
                out_scale32.as_mut_ptr() as u64,
                n as u64,
                variant_core::VEC_F32_SCALE,
            );
            variant::vec_ops::exec_vec_op(
                a32.as_ptr() as u64,
                0,
                out_relu32.as_mut_ptr() as u64,
                n as u64,
                variant_core::VEC_F32_RELU,
            );
            variant::vec_ops::exec_vec_op(
                a32.as_ptr() as u64,
                0,
                out_exp32.as_mut_ptr() as u64,
                n as u64,
                variant_core::VEC_F32_EXP,
            );
            variant::vec_ops::exec_vec_op(
                pos32.as_ptr() as u64,
                0,
                out_rsqrt32.as_mut_ptr() as u64,
                n as u64,
                variant_core::VEC_F32_RSQRT,
            );
        }

        for i in (0..n).step_by(31) {
            let e64 = x64[i].exp();
            assert!(
                (out_exp64[i] - e64).abs() <= 1e-13 * e64.max(1e-300),
                "vexp f64 mismatch at {i}: got {} vs {}",
                out_exp64[i],
                e64
            );
            let r64 = 1.0 / pos64[i].sqrt();
            assert!(
                (out_rsqrt64[i] - r64).abs() <= 1e-14 * r64,
                "vrsqrt f64 mismatch at {i}: got {} vs {}",
                out_rsqrt64[i],
                r64
            );
            assert_eq!(out_add32[i], a32[i] + b32[i]);
            assert_eq!(out_mul32[i], a32[i] * b32[i]);
            assert_eq!(out_scale32[i], alpha32 * b32[i]);
            assert_eq!(out_relu32[i], a32[i].max(0.0));
            let e32 = a32[i].exp();
            assert!(
                (out_exp32[i] - e32).abs() <= 5e-6 * e32.max(1e-38),
                "sexp f32 mismatch at {i}: got {} vs {}",
                out_exp32[i],
                e32
            );
            let r32 = 1.0 / pos32[i].sqrt();
            assert!(
                (out_rsqrt32[i] - r32).abs() <= 2e-6 * r32,
                "srsqrt f32 mismatch at {i}: got {} vs {}",
                out_rsqrt32[i],
                r32
            );
        }
    }
    unsafe {
        std::env::remove_var("VARIANT_THREADS");
    }

    // 2. Also verify `.var` macros (`sadd`, `smul`, `srelu_u`, `sexp_u`, `srsqrt_u`, `f32_set`, `f32_get`)
    let src = r#"
        \include("linalg.var")
        \f32vec A ( -2.0 0.0 1.0 4.0 )
        \f32vec B (  3.0 4.0 3.0 5.0 )
        \f32zeros C ( 4 )
        \f32zeros D ( 4 )
        A B C # 4 sadd
        C D # 4 srelu_u
        \f32(9.0) D # 0 f32_set
        D D # 4 srsqrt_u
        D # 0 f32_get
        D # 1 f32_get
        D # 2 f32_get
        ;
    "#;
    let base = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples");
    let code = assemble_str(src, Some(&base)).expect("assemble f32 linalg test");
    for use_jit in [false, true] {
        let mut vm = Vm::new();
        let entry = vm.load_chunk(&code).expect("load");
        let res = if use_jit {
            let mut jit = JitEngine::new(&mut vm);
            jit.run(&mut vm, entry)
        } else {
            vm.run_from(entry)
        };
        assert!(matches!(res, HaltReason::Returned(_)));
        let vals: Vec<f32> = vm
            .stack_slice()
            .iter()
            .map(|&b| f32::from_bits(b as u32))
            .collect();
        // A+B = [1, 4, 4, 9] -> relu = [1, 4, 4, 9] -> D[0]=9 -> rsqrt([9, 4, 4, 9]) = [1/3, 0.5, 0.5, ...]
        assert!((vals[0] - (1.0f32 / 3.0)).abs() < 1e-6);
        assert!((vals[1] - 0.5f32).abs() < 1e-6);
        assert!((vals[2] - 0.5f32).abs() < 1e-6);
    }
}

#[test]
fn test_unlimited_procs_large_words_long_branches_and_include_once_jit_parity() {
    // 1. Define 180 distinct `\proc` subroutines (> 127 IVT limit!),
    // 2. Exercise > 250-byte `\proc` AND `\word` bodies,
    // 3. Exercise > 200-byte `if ... then`, `if ... lelse ... then`, `begin ... while ... repeat`, and `begin ... until`,
    // 4. Exercise recursive `\proc` (`fact_proc`) and idempotent `\include_once("linalg.var")`!
    let mut src = String::from(
        "\\include_once(\"linalg.var\")\n\\include_once(\"linalg.var\")\n\\include_once(\"forth.var\")\n",
    );
    for idx in 0..180 {
        src.push_str(&format!("\\proc p_inc_{idx} ( # 1 add )\n"));
    }
    let pad220 = ". ".repeat(220);
    src.push_str(&format!(
        r#"
        // Recursive \proc
        \proc fact_proc (
            dup # 1 gt if
                dup # 1 sub fact_proc mul
            else
                drop # 1
            then
        )

        // > 300-byte \word body + > 200-byte `if ... lelse ... then`
        \word big_word_branch (
            # 10 gt if
                {pad220}
                # 111
            lelse
                {pad220}
                # 222
            then
        )

        // > 500-byte \proc body + > 220-byte `while ... repeat` and `begin ... until`
        \proc big_loops_proc (
            w 0
            # 0 w 1
            begin
                r 0 # 0 gt
            while
                {pad220}
                r 1 r 0 add w 1
                r 0 # 1 sub w 0
            repeat
            # 4 w 2
            begin
                {pad220}
                r 1 # 10 add w 1
                r 2 # 1 sub w 2
                r 2 # 1 lt
            until
            r 1
        )

        # 0 p_inc_0 p_inc_42 p_inc_127 p_inc_179
        # 6 fact_proc
        # 5 big_word_branch
        # 25 big_word_branch
        # 5 big_loops_proc
        ;
        "#
    ));

    let base = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples");
    let code = assemble_str(&src, Some(&base)).expect("assemble 180 procs + long branches");

    let run = |use_jit: bool| -> Vec<u64> {
        let mut vm = Vm::new();
        let entry = vm.load_chunk(&code).expect("load");
        let res = if use_jit {
            let mut jit = JitEngine::new(&mut vm);
            jit.run(&mut vm, entry)
        } else {
            vm.run_from(entry)
        };
        assert!(matches!(res, HaltReason::Returned(_)), "halt (jit={use_jit}): {:?}", res);
        vm.stack_slice().to_vec()
    };

    let s_interp = run(false);
    let s_jit = run(true);
    assert_eq!(s_interp, s_jit, "interp vs jit mismatch on procs & long branches");
    // 4 inc calls -> 4; 6! -> 720; big_word_branch(5) -> 222; big_word_branch(25) -> 111;
    // big_loops_proc(5) -> (5+4+3+2+1 = 15) + 4*10 = 55
    assert_eq!(s_jit, vec![4, 720, 222, 111, 55]);
}

#[test]
fn test_load32_store32_and_f32_get_exact_page_boundary_guard_page() {
    // Regression test for the page-exact `f32_get` `PROT_NONE` guard-page crash:
    // `L {{4096}} # 3 ~` allocates exactly 1 page (1024 `f32` elements) with a trailing
    // `4096`B `PROT_NONE` guard page immediately at `buf + 4096`.
    // The old `f32_get` (`# 2 shl add ld64 L {{0xffffffff}} and`) executed an 8-byte load at
    // `buf + 4092`, crossing into `[4096..4100)` (`SIGSEGV`).
    // Native 4-byte `PRIM_LOAD32` (`|`) and `PRIM_STORE32` (`=`) stay strictly inside `[4092..4096)`,
    // zero-extend 32-bit reads, preserve adjacent bytes on unaligned stores, and match across
    // `run_fast`, `run_slow`, and `JitEngine` (including hw-pinned `r0`, memory `r8`, and `heap` peepholes).
    let src = r#"
        \include("linalg.var")

        // Inlinable leaf (< 16 ops) exercising `ld32` / `st32`
        \word copy_u32_leaf (
            // ( src dst -- )
            swap ld32 swap st32
        )

        // Allocate exact 4096B page right against PROT_NONE guard page!
        L {{4096}} # 3 ~ w 0

        // 1. Write & read last f32 element (index 1023 -> byte offset 4092..4096)
        \f32(-42.5) r 0 L {{1023}} f32_set
        r 0 L {{1023}} f32_get

        // 2. Truncate 64-bit value with upper garbage via `r i =` and zero-extend via `r i |` (both r0 & r8)
        r 0 L {{4092}} add w 1
        r 0 L {{4088}} add w 8
        L {{0xdeadbeefcafebabe}} r 1 =
        L {{0xfeedface12345678}} r 8 =
        r 1 |
        r 8 |

        // 3. Unaligned 32-bit store/load at `buf + 3` must NOT clobber surrounding sentinel bytes!
        L {{0xaaaaaaaa55555555}} r 0 st64
        L {{0x11223344}} r 0 # 3 add st32
        r 0 # 2 add ld8
        r 0 # 3 add ld32
        r 0 # 7 add ld8

        // 4. `heap` + `heap # off +` 32-bit peepholes + leaf copy
        L {{0x9999999987654321}} heap =
        heap |
        r 8 heap # 36 add copy_u32_leaf
        heap # 36 add |

        // Free exact 4096B page (`( ptr size -- ) # 4 ~`)
        r 0 L {{4096}} # 4 ~
        ;
    "#;

    let base = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples");
    let code = assemble_str(src, Some(&base)).expect("assemble load32/store32 guard-page test");

    let run = |mode: u8| -> Vec<u64> {
        let mut vm = Vm::new();
        if mode == 1 {
            vm.step_limit = Some(10_000_000); // forces `run_slow`
        }
        let entry = vm.load_chunk(&code).expect("load");
        let res = if mode == 2 {
            let mut jit = JitEngine::new(&mut vm);
            jit.run(&mut vm, entry)
        } else {
            vm.run_from(entry)
        };
        assert!(
            matches!(res, HaltReason::Returned(_)),
            "mode {mode} failed: {:?}",
            res
        );
        vm.stack_slice().to_vec()
    };

    let s_fast = run(0);
    let s_slow = run(1);
    let s_jit = run(2);
    assert_eq!(s_fast, s_slow, "interp fast vs slow mismatch");
    assert_eq!(s_fast, s_jit, "interp vs jit mismatch");

    assert_eq!(s_jit[0], (-42.5f32).to_bits() as u64);
    assert_eq!(s_jit[1], 0xcafe_babeu64);
    assert_eq!(s_jit[2], 0x1234_5678u64);
    assert_eq!(s_jit[3], 0x55u64); // byte 2 untouched
    assert_eq!(s_jit[4], 0x1122_3344u64); // unaligned u32 at +3..+7
    assert_eq!(s_jit[5], 0xaau64); // byte 7 untouched
    assert_eq!(s_jit[6], 0x8765_4321u64);
    assert_eq!(s_jit[7], 0x1234_5678u64);
}

#[test]
fn test_vec_sum_and_max_f64_f32_1t_16t_and_jit_parity() {
    // 1. Test `VEC_F64_SUM (18)`, `VEC_F64_MAX (19)`, `VEC_F32_SUM (20)`, `VEC_F32_MAX (21)`
    //    across 1T and 16T (`n = 100,003` >= 65,536), all-negative inputs, `n = 1`, and `n = 0`.
    let n = 100_003usize;
    let mut neg64: Vec<f64> = (0..n)
        .map(|i| -1000.0 - ((i * 73 + 19) % 9973) as f64 * 0.125)
        .collect();
    neg64[77_777] = -3.75; // unique maximum in an all-negative vector!

    let mut neg32: Vec<f32> = (0..n)
        .map(|i| -500.0 - ((i * 31 + 11) % 4093) as f32 * 0.25)
        .collect();
    neg32[88_888] = -1.25; // unique maximum in an all-negative vector!

    let ref_sum64: f64 = neg64.iter().copied().sum();
    let ref_sum32: f64 = neg32.iter().map(|&x| x as f64).sum();

    let mut sum64_1t = 0.0f64;
    let mut sum32_1t = 0.0f32;

    for &threads in &["1", "16"] {
        unsafe {
            std::env::set_var("VARIANT_THREADS", threads);
        }
        let mut out_sum64 = -1.0f64;
        let mut out_max64 = 0.0f64;
        let mut out_sum32 = -1.0f32;
        let mut out_max32 = 0.0f32;
        let mut empty_max64 = 0.0f64;
        let mut empty_max32 = 0.0f32;
        let mut empty_sum64 = 99.0f64;
        let mut empty_sum32 = 99.0f32;

        unsafe {
            variant::vec_ops::exec_vec_op(
                neg64.as_ptr() as u64,
                0,
                (&mut out_sum64 as *mut f64) as u64,
                n as u64,
                variant_core::VEC_F64_SUM,
            );
            variant::vec_ops::exec_vec_op(
                neg64.as_ptr() as u64,
                0,
                (&mut out_max64 as *mut f64) as u64,
                n as u64,
                variant_core::VEC_F64_MAX,
            );
            variant::vec_ops::exec_vec_op(
                neg32.as_ptr() as u64,
                0,
                (&mut out_sum32 as *mut f32) as u64,
                n as u64,
                variant_core::VEC_F32_SUM,
            );
            variant::vec_ops::exec_vec_op(
                neg32.as_ptr() as u64,
                0,
                (&mut out_max32 as *mut f32) as u64,
                n as u64,
                variant_core::VEC_F32_MAX,
            );
            // Empty n == 0 identities: sum = 0.0, max = -inf
            variant::vec_ops::exec_vec_op(
                neg64.as_ptr() as u64,
                0,
                (&mut empty_max64 as *mut f64) as u64,
                0,
                variant_core::VEC_F64_MAX,
            );
            variant::vec_ops::exec_vec_op(
                neg32.as_ptr() as u64,
                0,
                (&mut empty_max32 as *mut f32) as u64,
                0,
                variant_core::VEC_F32_MAX,
            );
            variant::vec_ops::exec_vec_op(
                neg64.as_ptr() as u64,
                0,
                (&mut empty_sum64 as *mut f64) as u64,
                0,
                variant_core::VEC_F64_SUM,
            );
            variant::vec_ops::exec_vec_op(
                neg32.as_ptr() as u64,
                0,
                (&mut empty_sum32 as *mut f32) as u64,
                0,
                variant_core::VEC_F32_SUM,
            );
        }

        assert_eq!(out_max64, -3.75f64);
        assert_eq!(out_max32, -1.25f32);
        assert_eq!(empty_max64, f64::NEG_INFINITY);
        assert_eq!(empty_max32, f32::NEG_INFINITY);
        assert_eq!(empty_sum64, 0.0f64);
        assert_eq!(empty_sum32, 0.0f32);
        assert!((out_sum64 - ref_sum64).abs() <= 1e-6 * ref_sum64.abs());
        assert!(((out_sum32 as f64) - ref_sum32).abs() <= 1e-4 * ref_sum32.abs());
        if threads == "1" {
            sum64_1t = out_sum64;
            sum32_1t = out_sum32;
        } else {
            // Deterministic chunk-ordered reduction: 16T matches 1T closely and never races
            assert!((out_sum64 - sum64_1t).abs() <= 1e-7 * sum64_1t.abs());
            assert!((out_sum32 - sum32_1t).abs() <= 1e-4 * sum32_1t.abs());
        }
    }
    unsafe {
        std::env::remove_var("VARIANT_THREADS");
    }

    // 2. Test `.var` stdlib words `vsum_val`, `vmax_val`, `ssum_val`, `smax_val` in interp + JIT
    //    (including short causal-softmax lengths 1, 5, 9 and all-negative vectors)
    let src = r#"
        \include("linalg.var")
        \f64vec V64 ( -9.0 -2.5 -7.0 -4.0 -1.5 -8.0 -3.0 -6.0 -5.0 )
        \f32vec V32 ( -9.0 -2.5 -7.0 -4.0 -1.5 -8.0 -3.0 -6.0 -5.0 )

        V64 # 1 vmax_val
        V64 # 5 vmax_val
        V64 # 9 vsum_val
        V32 # 1 smax_val
        V32 # 5 smax_val
        V32 # 9 ssum_val
        V32 # 0 smax_val
        ;
    "#;
    let base = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples");
    let code = assemble_str(src, Some(&base)).expect("assemble vsum/vmax/ssum/smax test");
    for use_jit in [false, true] {
        let mut vm = Vm::new();
        let entry = vm.load_chunk(&code).expect("load");
        let res = if use_jit {
            let mut jit = JitEngine::new(&mut vm);
            jit.run(&mut vm, entry)
        } else {
            vm.run_from(entry)
        };
        assert!(matches!(res, HaltReason::Returned(_)));
        let st = vm.stack_slice();
        assert_eq!(f64::from_bits(st[0]), -9.0f64);
        assert_eq!(f64::from_bits(st[1]), -1.5f64);
        assert_eq!(f64::from_bits(st[2]), -46.0f64);
        assert_eq!(f32::from_bits(st[3] as u32), -9.0f32);
        assert_eq!(f32::from_bits(st[4] as u32), -1.5f32);
        assert_eq!(f32::from_bits(st[5] as u32), -46.0f32);
        assert_eq!(f32::from_bits(st[6] as u32), f32::NEG_INFINITY);
    }
}

#[test]
fn test_inline_jit_f32_and_reduction_avx2_all_tail_lengths_and_reg_preservation() {
    // Exhaustively test inline JIT AVX2+FMA emission for:
    //   - f32 elementwise & FMA/dot ops: `saxpy (7)`, `sdot (8)`, `sadd (12)`, `smul (13)`, `sscale (14)`, `srelu (15)`
    //   - f64 & f32 reductions: `vsum (18)`, `vmax (19)`, `ssum (20)`, `smax (21)`
    // across BOTH register-direct (`r 0 r 1 r 2 r 3 # <op> V`) and stack-based (`... # <op> V`)
    // callsites, across every SIMD boundary/tail length (0, 1, 3, 4, 7, 8, 15, 16, 31, 32, 33, 63, 64, 99),
    // AND verifying hw-pinned `r0..r3` (`R8..R11`) + live `RBP` TOS preservation!
    let max_n = 128usize;
    let a32: Vec<f32> = (0..max_n)
        .map(|i| -12.5 + ((i * 29 + 5) % 97) as f32 * 0.25)
        .collect();
    let b32: Vec<f32> = (0..max_n)
        .map(|i| -8.0 + ((i * 17 + 11) % 83) as f32 * 0.125)
        .collect();
    let neg32: Vec<f32> = (0..max_n)
        .map(|i| -200.0 - ((i * 43 + 7) % 113) as f32 * 0.5)
        .collect();
    let neg64: Vec<f64> = (0..max_n)
        .map(|i| -300.0 - ((i * 53 + 9) % 127) as f64 * 0.25)
        .collect();
    let alpha32: f32 = 1.75;

    let src = r#"
        \include("linalg.var")

        // Pure-return fast_block exercising register-direct AND stack-based inline AVX2 ops
        // Inputs in r0=a32, r1=b32, r2=dst32, r3=len, r4=&alpha32, r5=neg32, r6=neg64, r7=out_scalar
        \proc run_all_inline_ops (
            // Keep a live sentinel on TOS (`RBP`) across register-direct inline AVX2 calls!
            L {{0x13579bdf2468ace0}}

            // 1. Register-direct `sadd` (12), `smul` (13), `sscale` (14), `saxpy` (7), `srelu` (15)
            r 0 r 1 r 2 r 3 sadd
            r 2 r 1 r 2 r 3 smul
            r 4 r 0 r 8 r 3 sscale
            r 4 r 1 r 2 r 3 saxpy
            r 8 r 1 r 9 r 3 srelu

            // 2. Stack-based `sdot` (8), `ssum` (20), `smax` (21), `vsum` (18), `vmax` (19)
            r 0 r 1 r 7 r 3 sdot
            r 5 # 0 r 7 # 4 add r 3 ssum
            r 5 # 0 r 7 # 8 add r 3 smax
            r 6 # 0 r 7 # 16 add r 3 vsum
            r 6 # 0 r 7 # 24 add r 3 vmax

            // Verify r0..r3 and TOS sentinel survived untouched!
            r 3 xor
        )

        run_all_inline_ops
        ;
    "#;
    let base = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples");
    let code = assemble_str(src, Some(&base)).expect("assemble inline f32 avx2 test");

    for &len in &[0usize, 1, 3, 4, 7, 8, 15, 16, 31, 32, 33, 63, 64, 99] {
        let mut dst_interp = vec![-777.0f32; max_n];
        let mut scale_interp = vec![-777.0f32; max_n];
        let mut relu_interp = vec![-777.0f32; max_n];
        let mut sc_interp = [0u64; 4];

        let mut dst_jit = vec![-777.0f32; max_n];
        let mut scale_jit = vec![-777.0f32; max_n];
        let mut relu_jit = vec![-777.0f32; max_n];
        let mut sc_jit = [0u64; 4];

        for use_jit in [false, true] {
            let mut vm = Vm::new();
            let entry = vm.load_chunk(&code).expect("load");
            vm.ctx.regs[0] = a32.as_ptr() as u64;
            vm.ctx.regs[1] = b32.as_ptr() as u64;
            vm.ctx.regs[2] = if use_jit {
                dst_jit.as_mut_ptr() as u64
            } else {
                dst_interp.as_mut_ptr() as u64
            };
            vm.ctx.regs[3] = len as u64;
            vm.ctx.regs[4] = (&alpha32 as *const f32) as u64;
            vm.ctx.regs[5] = neg32.as_ptr() as u64;
            vm.ctx.regs[6] = neg64.as_ptr() as u64;
            vm.ctx.regs[7] = if use_jit {
                sc_jit.as_mut_ptr() as u64
            } else {
                sc_interp.as_mut_ptr() as u64
            };
            vm.ctx.regs[8] = if use_jit {
                scale_jit.as_mut_ptr() as u64
            } else {
                scale_interp.as_mut_ptr() as u64
            };
            vm.ctx.regs[9] = if use_jit {
                relu_jit.as_mut_ptr() as u64
            } else {
                relu_interp.as_mut_ptr() as u64
            };

            let res = if use_jit {
                let mut jit = JitEngine::new(&mut vm);
                jit.run(&mut vm, entry)
            } else {
                vm.run_from(entry)
            };
            assert!(matches!(res, HaltReason::Returned(_)), "len={len} jit={use_jit}");
            assert_eq!(
                vm.stack_slice(),
                &[0x1357_9bdf_2468_ace0u64 ^ (len as u64)],
                "TOS/r3 clobbered at len={len} jit={use_jit}"
            );
            assert_eq!(vm.ctx.regs[0], a32.as_ptr() as u64);
            assert_eq!(vm.ctx.regs[1], b32.as_ptr() as u64);
            assert_eq!(vm.ctx.regs[3], len as u64);
        }

        for i in 0..max_n {
            assert!(
                (dst_jit[i] - dst_interp[i]).abs() <= 1e-5,
                "dst mismatch len={len} i={i}: jit={} interp={}",
                dst_jit[i],
                dst_interp[i]
            );
            assert_eq!(scale_jit[i], scale_interp[i], "sscale mismatch len={len} i={i}");
            assert_eq!(relu_jit[i], relu_interp[i], "srelu mismatch len={len} i={i}");
        }
        let sc_i_32 = unsafe { std::slice::from_raw_parts(sc_interp.as_ptr() as *const f32, 3) };
        let sc_j_32 = unsafe { std::slice::from_raw_parts(sc_jit.as_ptr() as *const f32, 3) };
        assert!((sc_j_32[0] - sc_i_32[0]).abs() <= 1e-3, "sdot mismatch len={len}");
        assert!((sc_j_32[1] - sc_i_32[1]).abs() <= 1e-3, "ssum mismatch len={len}");
        assert_eq!(
            sc_j_32[2].to_bits(),
            sc_i_32[2].to_bits(),
            "smax mismatch len={len}: jit={} interp={}",
            sc_j_32[2],
            sc_i_32[2]
        );
        let vsum_i = f64::from_bits(sc_interp[2]);
        let vsum_j = f64::from_bits(sc_jit[2]);
        let vmax_i = f64::from_bits(sc_interp[3]);
        let vmax_j = f64::from_bits(sc_jit[3]);
        assert!((vsum_j - vsum_i).abs() <= 1e-9, "vsum mismatch len={len}");
        assert_eq!(
            vmax_j.to_bits(),
            vmax_i.to_bits(),
            "vmax mismatch len={len}: jit={} interp={}",
            vmax_j,
            vmax_i
        );
    }
}

#[test]
fn test_linalg_ieee754_scalar_conversions_full_range_and_u01_bounds() {
    let src = r#"
        \include("linalg.var")
        // Dispatcher in r0:
        //   0 -> u64_to_f64_u01(r1)
        //   1 -> f32_to_f64(r1)
        //   2 -> f64_to_f32(r1)
        //   3 -> i64_to_f64(r1)
        //   4 -> f64_round_i64(r1)
        r 0 # 0 xor # 1 sub # 63 shr if r 1 u64_to_f64_u01 ; then
        r 0 # 1 xor # 1 sub # 63 shr if r 1 f32_to_f64 ; then
        r 0 # 2 xor # 1 sub # 63 shr if r 1 f64_to_f32 ; then
        r 0 # 3 xor # 1 sub # 63 shr if r 1 i64_to_f64 ; then
        r 1 f64_round_i64 ;
    "#;
    let base = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples");
    let code = assemble_str(src, Some(&base)).expect("assemble ieee754 scalar conversions");

    let eval_both = |op: u64, arg: u64| -> u64 {
        let mut out = [0u64; 2];
        for (idx, use_jit) in [false, true].into_iter().enumerate() {
            let mut vm = Vm::new();
            let entry = vm.load_chunk(&code).expect("load");
            for r in 0..16 {
                vm.ctx.regs[r] = 0xA5A5_0000_0000_0000u64 | (r as u64);
            }
            vm.ctx.regs[0] = op;
            vm.ctx.regs[1] = arg;
            let res = if use_jit {
                let mut jit = JitEngine::new(&mut vm);
                jit.run(&mut vm, entry)
            } else {
                vm.run_from(entry)
            };
            assert!(matches!(res, HaltReason::Returned(_)));
            // Verify ALL r0..r15 registers were preserved!
            assert_eq!(vm.ctx.regs[0], op);
            assert_eq!(vm.ctx.regs[1], arg);
            for r in 2..16 {
                assert_eq!(vm.ctx.regs[r], 0xA5A5_0000_0000_0000u64 | (r as u64));
            }
            out[idx] = vm.stack_slice()[0];
        }
        assert_eq!(out[0], out[1], "interp vs jit mismatch for op={op} arg=0x{arg:x}");
        out[1]
    };

    // 1. `u64_to_f64_u01`: strictly inside `(0.0, 1.0)` across all 64-bit extremes (no >= 2^51 overflow!)
    for &u in &[
        0u64,
        1,
        (1u64 << 51) - 1,
        1u64 << 51,
        1u64 << 52,
        1u64 << 63,
        0xDEAD_BEEF_CAFE_BABEu64,
        u64::MAX - 1,
        u64::MAX,
    ] {
        let v = f64::from_bits(eval_both(0, u));
        assert!(v > 0.0 && v < 1.0, "u64_to_f64_u01(0x{u:x}) = {v} out of (0, 1)");
    }
    assert!(f64::from_bits(eval_both(0, 1u64 << 63)) >= 0.5);

    // 2. `f32_to_f64` & `f64_to_f32`: normals, subnormals, +-0.0, +-inf, NaN, RNE rounding & overflow
    let f32_samples: &[f32] = &[
        0.0,
        -0.0,
        1.0,
        -1.0,
        3.1415927,
        -42.125,
        f32::MIN_POSITIVE,
        f32::from_bits(1),        // smallest f32 subnormal (2^-149)
        f32::from_bits(0x7fffff), // largest f32 subnormal
        f32::MAX,
        f32::MIN,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ];
    for &f in f32_samples {
        let d_bits = eval_both(1, f.to_bits() as u64);
        assert_eq!(d_bits, (f as f64).to_bits(), "f32_to_f64({f}) mismatch");
        let back32 = eval_both(2, d_bits) as u32;
        assert_eq!(back32, f.to_bits(), "f64_to_f32 round-trip({f}) mismatch");
    }
    assert!(f64::from_bits(eval_both(1, f32::NAN.to_bits() as u64)).is_nan());
    assert!(f32::from_bits(eval_both(2, f64::NAN.to_bits()) as u32).is_nan());

    let f64_to_f32_edges: &[f64] = &[
        1.0 + (2.0f64).powi(-24),           // exact tie with even LSB -> 1.0f32
        1.0 + 3.0 * (2.0f64).powi(-25),     // > tie -> 1.0 + 2^-23
        1.0 + (2.0f64).powi(-23) + (2.0f64).powi(-24), // tie with odd LSB -> rounds up!
        (f32::MAX as f64) * 1.0000001,      // mantissa carry overflow -> +inf
        -(f32::MAX as f64) * 1.0000001,     // -> -inf
        (2.0f64).powi(-150),                // subnormal tie with even 0 -> +0.0f32
        -(2.0f64).powi(-150) * 1.01,        // > tie -> -2^-149
        1e-300,                             // deep underflow -> +0.0f32
        -1e-300,                            // deep underflow -> -0.0f32
        1e300,                              // huge overflow -> +inf
        -1e300,                             // huge overflow -> -inf
    ];
    for &d in f64_to_f32_edges {
        let got = eval_both(2, d.to_bits()) as u32;
        let want = (d as f32).to_bits();
        assert_eq!(got, want, "f64_to_f32({d:e}) got 0x{got:08x} want 0x{want:08x}");
    }

    // 3. `i64_to_f64`: bit-exact across ALL i64 magnitudes (including >= 2^51, RNE ties, i64::MAX, i64::MIN!)
    let i64_samples: &[i64] = &[
        0,
        1,
        -1,
        42,
        -42,
        (1i64 << 51) - 1,
        -(1i64 << 51),
        1i64 << 51,
        (1i64 << 51) + 12345,
        -(1i64 << 51) - 12345,
        1i64 << 52,
        (1i64 << 53) + 1, // RNE tie (even)
        (1i64 << 53) + 2, // exact
        (1i64 << 53) + 3, // RNE tie (odd -> +4)
        -((1i64 << 53) + 3),
        1i64 << 60,
        -(1i64 << 60),
        i64::MAX,
        i64::MAX - 1,
        i64::MIN + 1,
        i64::MIN,
    ];
    for &x in i64_samples {
        let got = eval_both(3, x as u64);
        let want = (x as f64).to_bits();
        assert_eq!(
            got, want,
            "i64_to_f64({x}) got {} (0x{got:016x}) want {} (0x{want:016x})",
            f64::from_bits(got),
            x as f64
        );
    }

    // 4. `f64_round_i64`: RNE rounding + full finite range + saturation
    let round_cases: &[(f64, i64)] = &[
        (0.0, 0),
        (-0.0, 0),
        (2.5, 2),
        (3.5, 4),
        (-2.5, -2),
        (-3.5, -4),
        ((1i64 << 51) as f64 + 0.5, 1i64 << 51),
        ((1i64 << 51) as f64 + 1.5, (1i64 << 51) + 2),
        (-((1i64 << 51) as f64 + 1.5), -((1i64 << 51) + 2)),
        ((1i64 << 60) as f64, 1i64 << 60),
        (-((1i64 << 60) as f64), -(1i64 << 60)),
        (i64::MIN as f64, i64::MIN),
        (1e30, i64::MAX),
        (-1e30, i64::MIN),
        (f64::INFINITY, i64::MAX),
        (f64::NEG_INFINITY, i64::MIN),
        (f64::NAN, i64::MIN),
    ];
    for &(d, want) in round_cases {
        let got = eval_both(4, d.to_bits()) as i64;
        assert_eq!(got, want, "f64_round_i64({d}) got {got} want {want}");
    }
}

// ============================================================================
// Proof-Carrying Bytecode (`.vpcc`) & All 8 Static Safety Domains Tests
// ============================================================================

fn expect_pcc_err(src: &str, expected_domain_tag: &str) {
    let res = variant::pcc::assemble_and_prove_str(src, Some(Path::new("examples")));
    let err = res.expect_err(&format!(
        "expected PCC rejection [{}], but program verified:\n{}",
        expected_domain_tag, src
    ));
    assert!(
        err.contains(expected_domain_tag),
        "expected error containing '{}', got: {}\nsrc:\n{}",
        expected_domain_tag,
        err,
        src
    );
}

#[test]
fn pcc_positive_cli_asm_check_and_tamper_rejection() {
    let bin = env!("CARGO_BIN_EXE_variant");

    // 1. `variant check` succeeds on safe programs (including polymorphic `\xor` and `\unsafe_smc` contract)
    for (file, want_unsafe_smc) in [
        ("examples/fib.var", "unsafe_smc=false"),
        ("examples/poly.var", "unsafe_smc=false"),
        ("examples/closure.var", "unsafe_smc=true"),
        ("examples/calc.var", "unsafe_smc=false"),
    ] {
        let out = Command::new(bin)
            .args(["check", file])
            .output()
            .expect("variant check failed to spawn");
        assert!(
            out.status.success(),
            "variant check {} failed:\n{}",
            file,
            String::from_utf8_lossy(&out.stderr)
        );
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(stdout.contains("VERIFIED"), "stdout: {}", stdout);
        assert!(stdout.contains(want_unsafe_smc), "stdout: {}", stdout);
    }

    // 2. `variant asm` emits 1:1 `.vbin` (zero extra bytes!) + `.vpcc` sidecar, and `variant run` verifies it
    let raw_expected = assemble_file(Path::new("examples/fib_forth.var")).unwrap();
    let tmp_vbin = std::env::temp_dir().join("variant_pcc_test_fib.vbin");
    let tmp_vpcc = tmp_vbin.with_extension("vpcc");
    let _ = std::fs::remove_file(&tmp_vbin);
    let _ = std::fs::remove_file(&tmp_vpcc);

    let asm_out = Command::new(bin)
        .args(["asm", "examples/fib_forth.var", "-o"])
        .arg(&tmp_vbin)
        .output()
        .expect("variant asm failed");
    assert!(
        asm_out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&asm_out.stderr)
    );
    let vbin_bytes = std::fs::read(&tmp_vbin).expect("read .vbin");
    assert_eq!(
        vbin_bytes, raw_expected,
        ".vbin must retain 1:1 zero-overhead Variant bytecode"
    );
    assert!(tmp_vpcc.exists(), "expected sidecar .vpcc file");

    let run_ok = Command::new(bin)
        .arg("run")
        .arg(&tmp_vbin)
        .arg("--stack")
        .output()
        .expect("variant run .vbin");
    assert!(run_ok.status.success());
    assert!(String::from_utf8_lossy(&run_ok.stdout).contains("7540113804746346429"));

    // 3. 1-byte tampered `.vbin` must be rejected by the 128-bit `.vpcc` digest check!
    let mut tampered = vbin_bytes.clone();
    let last = tampered.len() - 1;
    tampered[last] ^= 0x01;
    std::fs::write(&tmp_vbin, &tampered).unwrap();
    let run_tampered = Command::new(bin)
        .arg("run")
        .arg(&tmp_vbin)
        .output()
        .expect("variant run tampered");
    assert!(!run_tampered.status.success(), "tampered .vbin must fail");
    assert!(
        String::from_utf8_lossy(&run_tampered.stderr).contains("digest mismatch"),
        "stderr: {}",
        String::from_utf8_lossy(&run_tampered.stderr)
    );

    // 4. Missing `.vpcc` must be rejected by default, and allowed only under explicit `--unchecked`!
    std::fs::write(&tmp_vbin, &vbin_bytes).unwrap();
    std::fs::remove_file(&tmp_vpcc).unwrap();
    let run_missing = Command::new(bin)
        .arg("run")
        .arg(&tmp_vbin)
        .output()
        .expect("variant run missing .vpcc");
    assert!(!run_missing.status.success(), "missing .vpcc must fail");
    assert!(
        String::from_utf8_lossy(&run_missing.stderr).contains("missing sidecar certificate"),
        "stderr: {}",
        String::from_utf8_lossy(&run_missing.stderr)
    );

    let run_unchecked = Command::new(bin)
        .args(["run", "--unchecked"])
        .arg(&tmp_vbin)
        .arg("--stack")
        .output()
        .expect("variant run --unchecked");
    let _ = std::fs::remove_file(&tmp_vbin);
    assert!(run_unchecked.status.success());
    assert!(String::from_utf8_lossy(&run_unchecked.stdout).contains("7540113804746346429"));
}

#[test]
fn pcc_rejects_domain1_stack_balance_violations() {
    // 1. Data stack underflow
    expect_pcc_err("# 1 - ;", "[stack-balance]");

    // 2. Branch stack-height mismatch (`if` pushes 2 items, `else` pushes 1)
    expect_pcc_err(
        r#"
        \include("forth.var")
        # 1 # 2 lt if
            # 10 # 20
        else
            # 30
        then
        ;
        "#,
        "[stack-balance]",
    );

    // 3. Loop stack-height drift (pushes 1 extra value per iteration)
    expect_pcc_err(
        r#"
        \include("forth.var")
        # 0 w 0
        begin
            r 0 # 5 lt
        while
            # 42
            r 0 # 1 add w 0
        repeat
        ;
        "#,
        "[stack-balance]",
    );

    // 4. Unbalanced return stack (`t` without matching `f` before return `;`)
    expect_pcc_err("# 99 t ;", "[stack-balance]");
}

#[test]
fn pcc_rejects_domain2_value_tag_violations() {
    // 1. Non-BoolMask integer passed to Forth `if`
    expect_pcc_err(
        r#"
        \include("forth.var")
        # 5 if # 1 then ;
        "#,
        "[value-tag]",
    );

    // 2. Non-BoolMask integer passed to `std.var` `?`
    expect_pcc_err(
        r#"
        \include("std.var")
        # 7 ? 2 # 1 ;
        "#,
        "[value-tag]",
    );

    // 3. Float width mismatch: passing `\f32vec` (4B elements) to `f64` SIMD `vadd` (8B elements)
    expect_pcc_err(
        r#"
        \include("linalg.var")
        \f32vec A (1.0 2.0 3.0 4.0)
        A A A # 4 vadd ;
        "#,
        "[value-tag]",
    );

    // 4. Dereferencing raw integer as DataPtr
    expect_pcc_err("# 100 [ ;", "[value-tag]");
}

#[test]
fn pcc_rejects_domain3_control_flow_and_uninit_locals() {
    // 1a. Out-of-bounds jump target
    expect_pcc_err("j 10 ;", "[control-flow]");

    // 1b. Conditional branch target landing in the middle of a multi-byte `# 42` instruction
    expect_pcc_err(
        r#"
        \include("std.var")
        # 1 # 2 - # 63 > ? 1 # 42 _ ;
        "#,
        "[control-flow]",
    );

    // 2. Reading uninitialized register `r 7` before any write `w 7`
    expect_pcc_err("r 7 ;", "[uninit-local]");

    // 3. Reading register initialized on only one branch of an `if/else` join
    expect_pcc_err(
        r#"
        \include("forth.var")
        # 1 # 2 lt if
            # 10 w 4
        then
        r 4 ;
        "#,
        "[uninit-local]",
    );
}

#[test]
fn pcc_rejects_domain4_local_memory_layout_collisions() {
    // 1a. Storing non-f64 integer into a static `\f64vec` array at `heap + 4096`
    expect_pcc_err(
        r#"
        \include("linalg.var")
        \f64vec V (1.0 2.0 3.0 4.0)
        # 99 heap L {{4096}} add st64 ;
        "#,
        "[local-layout]",
    );

    // 1b. Raw interior scratch access colliding with static `\f64vec` array `heap + 4096..4160`
    expect_pcc_err(
        r#"
        \include("linalg.var")
        \f64vec V (1.0 2.0 3.0 4.0)
        \f64(1.0) heap L {{4100}} add st64 ;
        "#,
        "[local-layout]",
    );

    // 2. Misaligned partial overlap corrupting a typed `F64Bits` local slot at `heap + 64`
    expect_pcc_err(
        r#"
        \include("linalg.var")
        \f64(3.14) heap # 64 add st64
        # 0 heap # 68 add st64 ;
        "#,
        "[local-layout]",
    );
}

#[test]
fn pcc_rejects_domain5_array_and_slice_bounds() {
    // 1. Off-by-one read on a 4-element `\f32vec` (`index 4` = bytes `16..20 > 16` logical bytes,
    //    even though the underlying 64B cache-line allocation has padding!)
    expect_pcc_err(
        r#"
        \include("linalg.var")
        \f32vec A (1.0 2.0 3.0 4.0)
        A # 4 f32_get ;
        "#,
        "[bounds]",
    );

    // 2. Classic 8-byte `ld64` over-reading past the end of a 4096-byte dynamic `mmap` buffer (`4092 + 8 > 4096`)
    expect_pcc_err(
        r#"
        \include("forth.var")
        L {{4096}} # 3 ~ dup L {{4092}} add ld64 drop L {{4096}} # 4 ~ drop ;
        "#,
        "[bounds]",
    );
}

#[test]
fn pcc_rejects_domain6_arithmetic_and_overflow_hazards() {
    // 1. Division/modulo by constant zero
    expect_pcc_err("# 10 # 0 / ;", "[arithmetic/div-by-zero]");

    // 2. Division by symbolic expression that Z3 `QF_BV` proves is identically zero (`r0 - r0 == 0`)
    expect_pcc_err(
        r#"
        \include("forth.var")
        # 7 w 0
        # 100 r 0 r 0 sub udiv ;
        "#,
        "[arithmetic/div-by-zero]",
    );

    // 3. Invalid shift count `>= 64`
    expect_pcc_err(
        r#"
        \include("forth.var")
        # 1 # 64 shl ;
        "#,
        "[arithmetic/shift-overflow]",
    );
}

#[test]
fn pcc_rejects_domain7_alias_lifetime_uaf_and_uncontracted_smc() {
    // 1. Use-after-free (`ld8` after `# 4 ~` `munmap`)
    expect_pcc_err(
        r#"
        \include("forth.var")
        # 64 # 3 ~ dup # 64 # 4 ~ drop ld8 ;
        "#,
        "[lifetime/uaf]",
    );

    // 2. Double-free (`# 4 ~` twice on same region)
    expect_pcc_err(
        r#"
        \include("forth.var")
        # 64 # 3 ~ dup # 64 # 4 ~ drop # 64 # 4 ~ drop ;
        "#,
        "[lifetime/double-free]",
    );

    // 3. Mismatched `munmap` byte length (`alloc(64)` freed with `32`)
    expect_pcc_err(
        r#"
        \include("forth.var")
        # 64 # 3 ~ # 32 # 4 ~ drop ;
        "#,
        "[lifetime/free]",
    );

    // 4. Attempting to `munmap` `StaticHeap`
    expect_pcc_err(
        r#"
        \include("forth.var")
        heap # 64 # 4 ~ drop ;
        "#,
        "[lifetime/free]",
    );

    // 5. Block write (`v`) into `Code` domain (`$`) violating Domain-Separated Non-Aliasing
    expect_pcc_err("$ $ # 1 # 0 v ;", "[alias/domain]");

    // 6. GEMM output `C` aliasing input matrix `A` (`C == A` causes corrupt numerical accumulation)
    expect_pcc_err(
        r#"
        \include("linalg.var")
        \f64mat M (1.0 2.0 ; 3.0 4.0)
        \f64mat B (1.0 0.0 ; 0.0 1.0)
        M B M # 2 # 2 # 2 dgemm_mnk ;
        "#,
        "[alias/vec]",
    );

    // 7. Dynamic heap code execution (`k` hooking `DataPtr` in `heap`) without `\unsafe_smc` contract
    expect_pcc_err(
        r#"
        \include("std.var")
        % # 40 + [ # 'C' k ;
        "#,
        "[alias/smc]",
    );
}

#[test]
fn pcc_rejects_domain8_nontermination_and_heap_bounds() {
    // 1. Unconditional infinite backward jump
    expect_pcc_err(":inf j {inf - ($ + 1)} ;", "[termination]");

    // 2. Stationary `while` loop (`r0` never modified inside body)
    expect_pcc_err(
        r#"
        \include("forth.var")
        # 0 w 0
        begin
            r 0 # 10 lt
        while
            # 1 drop
        repeat
        ;
        "#,
        "[termination]",
    );

    // 3. Unbounded direct recursion with no base-case exit
    expect_pcc_err(
        r#"
        \include("forth.var")
        \word boom ( boom )
        boom ;
        "#,
        "[termination]",
    );

    // 4. Dynamic `mmap` allocation leaked inside a loop without matching `munmap`
    expect_pcc_err(
        r#"
        \include("forth.var")
        # 0 w 0
        begin
            r 0 # 4 lt
        while
            # 64 # 3 ~ drop
            r 0 # 1 add w 0
        repeat
        ;
        "#,
        "[lifetime/heap-bound]",
    );

    // 5. Declared `\heap_bound(1024)` exceeded by `4096`-byte allocation
    expect_pcc_err(
        r#"
        \include("forth.var")
        \heap_bound(1024)
        L {{4096}} # 3 ~ L {{4096}} # 4 ~ drop ;
        "#,
        "[heap-bound]",
    );
}


#[test]
fn pcc_and_jit_parity_for_qops_and_ro_file_mmap() {
    // 1. PCC must statically reject any write to a read-only file-mapped region (`# 9 ~`)
    expect_pcc_err(
        r#"
        \include("forth.var")
        # 3 L {{4096}} # 9 ~ dup # 42 swap st8 L {{4096}} # 10 ~ drop ;
        "#,
        "[lifetime/readonly]",
    );

    // 2. PCC must reject QMATMUL when weight buffer is smaller than required `N * row_bytes(Q8_0, K)`
    // Q8_0: K=32 -> 34 B/row, N=4 -> 136 B required, but buffer is only 64 B!
    expect_pcc_err(
        r#"
        \include("forth.var")
        L {{128}} # 3 ~ w 0
        L {{64}}  # 3 ~ w 1
        L {{128}} # 3 ~ w 2
        r 0 r 1 r 2 L {{0x0000800000400001}} L {{0x108}} V
        r 0 L {{128}} # 4 ~ drop
        r 1 L {{64}}  # 4 ~ drop
        r 2 L {{128}} # 4 ~ drop ;
        "#,
        "[bounds]",
    );

    // 3. Positive PCC + interpreter vs JIT bit-exact parity for SiLU, Sigmoid, F32<->F16, QDEQUANT_ROW, QMATMUL
    let src = r#"
        \include("linalg.var")
        L {{128}} # 3 ~ w 0
        L {{128}} # 3 ~ w 1
        L {{128}} # 3 ~ w 2
        L {{128}} # 3 ~ w 3
        // Fill a[0..32] = 1.0f32
        # 0 w 4
        begin r 4 # 32 lt while
          \f32(1.0) r 0 r 4 # 2 shl add st32
          r 4 # 1 add w 4
        repeat
        // VEC_F32_SILU (22) -> w1
        r 0 # 0 r 1 # 32 # 22 V
        // VEC_F32_TO_F16 (23) -> w2, then VEC_F16_TO_F32 (24) -> w3
        r 1 # 0 r 2 # 32 # 23 V
        r 2 # 0 r 3 # 32 # 24 V
        // QMATMUL F32 (op=0x100): M=1, N=2, K=32 => packed = 1 | (2<<20) | (32<<40) = 0x0000200000200001
        // Use w0 (1.0f32 * 32) as both A and 2 rows of W? Need 2*32*4 = 256B for W!
        L {{256}} # 3 ~ w 5
        # 0 w 4
        begin r 4 # 64 lt while
          \f32(2.0) r 5 r 4 # 2 shl add st32
          r 4 # 1 add w 4
        repeat
        r 0 r 5 r 1 L {{0x0000200000200001}} L {{0x100}} V
        r 3 ld32
        r 1 ld32
        r 0 L {{128}} # 4 ~ drop
        r 1 L {{128}} # 4 ~ drop
        r 2 L {{128}} # 4 ~ drop
        r 3 L {{128}} # 4 ~ drop
        r 5 L {{256}} # 4 ~ drop ;
    "#;
    let (code, _, _, _) = variant::pcc::assemble_and_prove_str(src, Some(Path::new("examples")))
        .expect("qops positive program must verify under PCC");
    let mut vm_i = Vm::new();
    let res_i = vm_i.load_and_run(&code).expect("interp load_and_run");
    assert!(matches!(res_i, HaltReason::Returned(_)));
    let stack_i = vm_i.stack_slice().to_vec();
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    {
        let mut vm_j = Vm::new();
        let entry = vm_j.load_chunk(&code).expect("jit load_chunk");
        let mut jit = JitEngine::new(&mut vm_j);
        let res_j = jit.run(&mut vm_j, entry);
        assert_eq!(res_i, res_j, "interp vs JIT halt reason mismatch on qops");
        assert_eq!(stack_i, vm_j.stack_slice(), "interp vs JIT stack mismatch on qops");
    }
    let silu_f16_rt = f32::from_bits(stack_i[0] as u32);
    let qmm_out0 = f32::from_bits(stack_i[1] as u32);
    let expected_silu = 1.0f32 / (1.0 + (-1.0f32).exp());
    assert!((silu_f16_rt - expected_silu).abs() < 1e-3, "silu_f16_rt={}", silu_f16_rt);
    assert!((qmm_out0 - 64.0).abs() < 1e-4, "qmm_out0={}", qmm_out0);
}

#[test]
fn jit_std_str_with_hook_chars_no_crash() {
    // Regression test: `S <len> "..."` containing hooked opcode bytes ('G', 'Z', 'L', '?')
    // inside both taken and untaken branches must NOT be scanned as instructions by the JIT.
    let src = r#"
        \include("forth.var")
        \word test_str_fn (
          dup # 0 lt if
            drop
            S {e1 - s1} :s1 "error: bad GGUF ZZZ LLL ??? magic\n" :e1 drop drop
            # 99 ;
          then
          drop
          S {e2 - s2} :s2 "GGUF_ZL?" :e2
          swap ld8 add
        )
        # 5 test_str_fn
        # 0 # 1 sub test_str_fn
        ;
    "#;
    let (code, _, _, _) = variant::pcc::assemble_and_prove_str(src, Some(Path::new("examples")))
        .expect("std_str hook-chars test must verify under PCC");
    let mut vm_i = Vm::new();
    let res_i = vm_i.load_and_run(&code).expect("interp");
    assert!(matches!(res_i, HaltReason::Returned(_)));
    let stack_i = vm_i.stack_slice().to_vec();
    assert_eq!(stack_i, vec![(b'G' as u64) + 8, 99]);
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    {
        let mut vm_j = Vm::new();
        let entry = vm_j.load_chunk(&code).expect("jit load");
        let mut jit = JitEngine::new(&mut vm_j);
        let res_j = jit.run(&mut vm_j, entry);
        assert_eq!(res_i, res_j);
        assert_eq!(stack_i, vm_j.stack_slice());
    }
}
