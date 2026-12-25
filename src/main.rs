use std::io::{self, BufRead, IsTerminal, Write};
use std::path::{Path, PathBuf};

use variant::asm::{
    Assembler, ElemType, assemble_file, assemble_file_with_metadata, assemble_file_with_symbols,
};
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use variant::jit::JitEngine;
use variant::pcc::{
    VpccReport, assemble_and_prove_file, assemble_and_prove_str, prove_program, verify_vpcc,
    vpcc_sidecar_path,
};
use variant::vm::{HaltReason, PRIM_LIMIT, PRIM_NAMES, PRIM_NOP, PRIM_RET, Vm};

fn usage() {
    eprintln!(
        "variant — minimal self-modifying viral VM, x86-64 JIT, assembler & .vpcc verifier

Usage:
  variant                                            Start interactive REPL
  variant repl [--jit] [--trace] [--load <file>]     Start interactive REPL
  variant run <file> [--jit] [--profile] [--dump-jit] [--raw] [--trace] [--stack] [--unchecked]
                                                     Verify (.vpcc) and run (.var or .vbin)
  variant asm <in.var> [-o <out.vbin>] [--unchecked] Assemble .var + emit verified .vpcc sidecar
  variant check <file.var|file.vbin> [--raw]         Verify all 8 safety domains & print report
  variant -e <code> [--jit] [--profile] [--trace] [--stack] [--unchecked]
                                                     Verify and run inline snippet"
    );
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        run_repl(false, false, &[]);
        return;
    }

    match args[0].as_str() {
        "-h" | "--help" | "help" => usage(),
        "repl" => {
            let mut trace = false;
            let mut use_jit = false;
            let mut preload: Vec<PathBuf> = Vec::new();
            let mut i = 1;
            while i < args.len() {
                match args[i].as_str() {
                    "--trace" => trace = true,
                    "--jit" => use_jit = true,
                    "--load" => {
                        i += 1;
                        if i >= args.len() {
                            eprintln!("error: --load requires a file path");
                            std::process::exit(1);
                        }
                        preload.push(PathBuf::from(&args[i]));
                    }
                    other => {
                        eprintln!("error: unknown repl option '{}'", other);
                        std::process::exit(1);
                    }
                }
                i += 1;
            }
            run_repl(trace, use_jit, &preload);
        }
        "run" => {
            let mut file_opt: Option<PathBuf> = None;
            let mut raw_flag = false;
            let mut trace = false;
            let mut show_stack = false;
            let mut use_jit = false;
            let mut profile = false;
            let mut dump_jit = false;
            let mut unchecked = false;
            for arg in &args[1..] {
                match arg.as_str() {
                    "--raw" => raw_flag = true,
                    "--trace" => trace = true,
                    "--stack" => show_stack = true,
                    "--jit" => use_jit = true,
                    "--unchecked" => unchecked = true,
                    "--profile" => {
                        profile = true;
                        use_jit = true;
                    }
                    "--dump-jit" => {
                        dump_jit = true;
                        profile = true;
                        use_jit = true;
                    }
                    other if other.starts_with('-') => {
                        eprintln!("error: unknown run option '{}'", other);
                        std::process::exit(1);
                    }
                    path_s => {
                        if file_opt.is_some() {
                            eprintln!("error: unexpected extra argument '{}'", path_s);
                            std::process::exit(1);
                        }
                        file_opt = Some(PathBuf::from(path_s));
                    }
                }
            }
            let Some(file) = file_opt else {
                eprintln!("error: run requires a file path");
                usage();
                std::process::exit(1);
            };
            let raw = raw_flag || file.extension().and_then(|e| e.to_str()) == Some("vbin");
            let (mut bytes, symbols) = if raw {
                let raw_bytes = match std::fs::read(&file) {
                    Ok(b) => b,
                    Err(e) => {
                        eprintln!("error: failed to read {}: {}", file.display(), e);
                        std::process::exit(1);
                    }
                };
                if !unchecked {
                    let vpcc_path = vpcc_sidecar_path(&file);
                    let vpcc_bytes = match std::fs::read(&vpcc_path) {
                        Ok(c) => c,
                        Err(_) => {
                            eprintln!(
                                "pcc error: missing sidecar certificate '{}' for '{}' (assemble with 'variant asm' or pass --unchecked)",
                                vpcc_path.display(),
                                file.display()
                            );
                            std::process::exit(1);
                        }
                    };
                    if let Err(e) = verify_vpcc(&raw_bytes, &vpcc_bytes) {
                        eprintln!("{}", e);
                        std::process::exit(1);
                    }
                }
                (raw_bytes, Vec::new())
            } else if unchecked {
                match assemble_file_with_symbols(&file) {
                    Ok(pair) => pair,
                    Err(e) => {
                        eprintln!("assembly error: {}", e);
                        std::process::exit(1);
                    }
                }
            } else {
                let (raw_bytes, meta) = match assemble_file_with_metadata(&file) {
                    Ok(pair) => pair,
                    Err(e) => {
                        eprintln!("assembly error: {}", e);
                        std::process::exit(1);
                    }
                };
                if let Err(e) = prove_program(&raw_bytes, &meta) {
                    eprintln!("{}", e);
                    std::process::exit(1);
                }
                (raw_bytes, meta.symbols)
            };
            // Safety trailing RET so programs that omit ';' halt cleanly instead of sledding.
            bytes.push(b';');

            let mut vm = Vm::new();
            vm.trace = trace;
            let run_res = if use_jit && !trace {
                exec_with_jit(&mut vm, &bytes, profile, dump_jit, &symbols)
            } else {
                vm.load_and_run(&bytes)
            };
            match run_res {
                Ok(reason) => {
                    if show_stack {
                        print_stack_full(&vm);
                    }
                    match reason {
                        HaltReason::Returned(_) => {}
                        HaltReason::Exited(code) => std::process::exit(code),
                        HaltReason::StackUnderflow => {
                            eprintln!("runtime error: data stack underflow");
                            std::process::exit(1);
                        }
                        HaltReason::StepLimit => {
                            eprintln!("runtime error: step limit reached");
                            std::process::exit(1);
                        }
                    }
                }
                Err(e) => {
                    eprintln!("vm error: {}", e);
                    std::process::exit(1);
                }
            }
        }
        "asm" => {
            if args.len() < 2 {
                eprintln!("error: asm requires an input .var file");
                usage();
                std::process::exit(1);
            }
            let input = PathBuf::from(&args[1]);
            let mut output: Option<PathBuf> = None;
            let mut unchecked = false;
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "-o" => {
                        i += 1;
                        if i >= args.len() {
                            eprintln!("error: -o requires an output path");
                            std::process::exit(1);
                        }
                        output = Some(PathBuf::from(&args[i]));
                    }
                    "--unchecked" => unchecked = true,
                    other => {
                        eprintln!("error: unknown asm option '{}'", other);
                        std::process::exit(1);
                    }
                }
                i += 1;
            }
            let out_path = output.unwrap_or_else(|| input.with_extension("vbin"));
            if unchecked {
                let bytes = match assemble_file(&input) {
                    Ok(b) => b,
                    Err(e) => {
                        eprintln!("assembly error: {}", e);
                        std::process::exit(1);
                    }
                };
                if out_path.as_os_str() == "-" {
                    if let Err(e) = io::stdout().write_all(&bytes) {
                        eprintln!("error writing stdout: {}", e);
                        std::process::exit(1);
                    }
                } else {
                    if let Err(e) = std::fs::write(&out_path, &bytes) {
                        eprintln!("error writing {}: {}", out_path.display(), e);
                        std::process::exit(1);
                    }
                    eprintln!(
                        "assembled {} bytes (unchecked) -> {}",
                        bytes.len(),
                        out_path.display()
                    );
                }
            } else {
                let (bytes, meta) = match assemble_file_with_metadata(&input) {
                    Ok(pair) => pair,
                    Err(e) => {
                        eprintln!("assembly error: {}", e);
                        std::process::exit(1);
                    }
                };
                let (vpcc_bytes, report) = match prove_program(&bytes, &meta) {
                    Ok(res) => res,
                    Err(e) => {
                        eprintln!("{}", e);
                        std::process::exit(1);
                    }
                };
                if out_path.as_os_str() == "-" {
                    if let Err(e) = io::stdout().write_all(&bytes) {
                        eprintln!("error writing stdout: {}", e);
                        std::process::exit(1);
                    }
                } else {
                    let vpcc_path = vpcc_sidecar_path(&out_path);
                    if let Err(e) = std::fs::write(&out_path, &bytes) {
                        eprintln!("error writing {}: {}", out_path.display(), e);
                        std::process::exit(1);
                    }
                    if let Err(e) = std::fs::write(&vpcc_path, &vpcc_bytes) {
                        eprintln!("error writing {}: {}", vpcc_path.display(), e);
                        std::process::exit(1);
                    }
                    eprintln!(
                        "assembled & verified {} bytes -> {} (+ {} B cert -> {}, max_dstack={}, max_rstack={})",
                        bytes.len(),
                        out_path.display(),
                        vpcc_bytes.len(),
                        vpcc_path.display(),
                        report.max_dstack,
                        report.max_rstack
                    );
                }
            }
        }
        "check" => {
            if args.len() < 2 {
                eprintln!("error: check requires a .var or .vbin file path");
                usage();
                std::process::exit(1);
            }
            let file = PathBuf::from(&args[1]);
            let mut raw = file.extension().and_then(|e| e.to_str()) == Some("vbin");
            for flag in &args[2..] {
                match flag.as_str() {
                    "--raw" => raw = true,
                    other => {
                        eprintln!("error: unknown check option '{}'", other);
                        std::process::exit(1);
                    }
                }
            }
            let report: VpccReport = if raw {
                let raw_bytes = match std::fs::read(&file) {
                    Ok(b) => b,
                    Err(e) => {
                        eprintln!("error: failed to read {}: {}", file.display(), e);
                        std::process::exit(1);
                    }
                };
                let vpcc_path = vpcc_sidecar_path(&file);
                let vpcc_bytes = match std::fs::read(&vpcc_path) {
                    Ok(c) => c,
                    Err(_) => {
                        eprintln!(
                            "pcc error: missing sidecar certificate '{}' for '{}'",
                            vpcc_path.display(),
                            file.display()
                        );
                        std::process::exit(1);
                    }
                };
                match verify_vpcc(&raw_bytes, &vpcc_bytes) {
                    Ok(r) => r,
                    Err(e) => {
                        eprintln!("{}", e);
                        std::process::exit(1);
                    }
                }
            } else {
                match assemble_and_prove_file(&file) {
                    Ok((_b, _c, _m, r)) => r,
                    Err(e) => {
                        eprintln!("{}", e);
                        std::process::exit(1);
                    }
                }
            };
            println!(
                "VERIFIED {}: code={} B, blocks={}, steps={}, mem_proofs={}, loops={}, max_dstack={}, max_rstack={}, static_heap={} B, max_mmap={} B, unsafe_smc={}",
                file.display(),
                report.code_len,
                report.verified_blocks,
                report.verified_steps,
                report.verified_mem_ops,
                report.verified_loops,
                report.max_dstack,
                report.max_rstack,
                report.static_heap_bytes,
                report.max_mmap_bytes,
                report.has_unsafe_smc
            );
        }
        "-e" | "eval" => {
            if args.len() < 2 {
                eprintln!("error: -e requires code");
                std::process::exit(1);
            }
            let code = &args[1];
            let mut trace = false;
            let mut show_stack = false;
            let mut use_jit = false;
            let mut profile = false;
            let mut dump_jit = false;
            let mut unchecked = false;
            for flag in &args[2..] {
                match flag.as_str() {
                    "--trace" => trace = true,
                    "--stack" => show_stack = true,
                    "--jit" => use_jit = true,
                    "--unchecked" => unchecked = true,
                    "--profile" => {
                        profile = true;
                        use_jit = true;
                    }
                    "--dump-jit" => {
                        dump_jit = true;
                        profile = true;
                        use_jit = true;
                    }
                    other => {
                        eprintln!("error: unknown option '{}'", other);
                        std::process::exit(1);
                    }
                }
            }
            let (mut bytes, symbols) = if unchecked {
                let mut asm = Assembler::new();
                match asm.assemble_with_symbols(code, None) {
                    Ok(pair) => pair,
                    Err(e) => {
                        eprintln!("assembly error: {}", e);
                        std::process::exit(1);
                    }
                }
            } else {
                match assemble_and_prove_str(code, None) {
                    Ok((b, _c, meta, _rep)) => (b, meta.symbols),
                    Err(e) => {
                        eprintln!("{}", e);
                        std::process::exit(1);
                    }
                }
            };
            bytes.push(b';');
            let mut vm = Vm::new();
            vm.trace = trace;
            let run_res = if use_jit && !trace {
                exec_with_jit(&mut vm, &bytes, profile, dump_jit, &symbols)
            } else {
                vm.load_and_run(&bytes)
            };
            match run_res {
                Ok(reason) => {
                    if show_stack {
                        print_stack_full(&vm);
                    } else if let HaltReason::Returned(Some(top)) = reason {
                        println!("{} (0x{:x})", top as i64, top);
                    }
                    match reason {
                        HaltReason::Exited(c) => std::process::exit(c),
                        HaltReason::StackUnderflow => {
                            eprintln!("runtime error: data stack underflow");
                            std::process::exit(1);
                        }
                        _ => {}
                    }
                }
                Err(e) => {
                    eprintln!("vm error: {}", e);
                    std::process::exit(1);
                }
            }
        }
        other => {
            eprintln!("error: unknown command '{}'", other);
            usage();
            std::process::exit(1);
        }
    }
}

fn exec_with_jit(
    vm: &mut Vm,
    bytes: &[u8],
    profile: bool,
    dump_jit: bool,
    symbols: &[(usize, String)],
) -> Result<HaltReason, String> {
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    {
        let entry = vm.load_chunk(bytes)?;
        let mut jit = JitEngine::new(vm);
        jit.profile = profile;
        let res = jit.run(vm, entry);
        if profile {
            jit.print_profile_report(
                vm.ctx.code_base as u64,
                symbols,
                if dump_jit { 3 } else { 0 },
            );
        }
        Ok(res)
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        let _ = (profile, dump_jit, symbols);
        vm.load_and_run(bytes)
    }
}

fn find_ret_opcode(vm: &Vm) -> u8 {
    if vm.ctx.ivt[b';' as usize] == PRIM_RET {
        return b';';
    }
    for (i, &entry) in vm.ctx.ivt.iter().enumerate() {
        if entry == PRIM_RET {
            return i as u8;
        }
    }
    b';'
}

struct ReplState {
    vm: Vm,
    asm: Assembler,
    use_jit: bool,
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    jit: Option<JitEngine>,
}

impl ReplState {
    fn new(trace: bool, use_jit: bool) -> Self {
        let mut vm = Vm::new();
        vm.trace = trace;
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        let jit = if use_jit { Some(JitEngine::new(&mut vm)) } else { None };
        Self {
            vm,
            asm: Assembler::new(),
            use_jit,
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            jit,
        }
    }

    fn exec_bytes(&mut self, bytes: &[u8]) -> Result<HaltReason, String> {
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        if self.use_jit && !self.vm.trace {
            let entry = self.vm.load_chunk(bytes)?;
            let jit = self.jit.get_or_insert_with(|| JitEngine::new(&mut self.vm));
            return Ok(jit.run(&mut self.vm, entry));
        }
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        if let Some(jit) = self.jit.as_mut() {
            // Interpreter may mutate IVT/code while JIT is off; flush cached native blocks.
            jit.flush_all();
        }
        self.vm.load_and_run(bytes)
    }
}

fn run_repl(initial_trace: bool, initial_jit: bool, preload: &[PathBuf]) {
    let mut state = ReplState::new(initial_trace, initial_jit);

    let is_tty = io::stdin().is_terminal();
    if is_tty {
        println!(
            "Variant v0.1 REPL ({}) — ctx=0x{:x} heap=0x{:x} ({} KiB)",
            if state.use_jit { "x86-64 JIT" } else { "interpreter" },
            state.vm.ctx_ptr() as usize,
            state.vm.ctx.heap_base as usize,
            state.vm.ctx.heap_size / 1024
        );
        println!("Type Variant/.var code to execute, or /help for REPL commands.");
    }

    for path in preload {
        if let Err(e) = repl_load_file(&mut state, path) {
            eprintln!("preload error ({}): {}", path.display(), e);
        } else if is_tty {
            println!("loaded {}", path.display());
        }
    }

    let stdin = io::stdin();
    let mut lines = stdin.lock().lines();
    let mut buffer = String::new();

    loop {
        if is_tty {
            if buffer.is_empty() {
                print!("variant> ");
            } else {
                print!("      .. ");
            }
            let _ = io::stdout().flush();
        }

        let line = match lines.next() {
            Some(Ok(l)) => l,
            Some(Err(e)) => {
                eprintln!("read error: {}", e);
                break;
            }
            None => {
                if is_tty {
                    println!();
                }
                break;
            }
        };

        let trimmed = line.trim();
        if buffer.is_empty() {
            if trimmed.is_empty() {
                continue;
            }
            // REPL meta-commands start with single '/' (not '//' comment)
            if trimmed.starts_with('/') && !trimmed.starts_with("//") {
                if !handle_repl_command(&mut state, trimmed) {
                    break;
                }
                continue;
            }
        }

        buffer.push_str(&line);
        buffer.push('\n');

        if has_unclosed_delims(&buffer) {
            continue;
        }

        let snippet = std::mem::take(&mut buffer);
        let cwd = std::env::current_dir().ok();
        let mut bytes = match state.asm.assemble(&snippet, cwd.as_deref()) {
            Ok(b) => b,
            Err(e) => {
                eprintln!("assembly error: {}", e);
                continue;
            }
        };

        if bytes.is_empty() {
            continue;
        }

        let ret_op = find_ret_opcode(&state.vm);
        bytes.push(ret_op);

        match state.exec_bytes(&bytes) {
            Ok(HaltReason::Returned(_)) => {
                print_stack_summary(&state.vm);
            }
            Ok(HaltReason::Exited(code)) => {
                println!("[vm exited with code {}]", code);
            }
            Ok(HaltReason::StackUnderflow) => {
                eprintln!("runtime error: data stack underflow");
            }
            Ok(HaltReason::StepLimit) => {
                eprintln!("runtime error: step limit reached");
            }
            Err(e) => {
                eprintln!("vm error: {}", e);
            }
        }
    }
}

fn handle_repl_command(state: &mut ReplState, cmdline: &str) -> bool {
    let parts: Vec<&str> = cmdline.split_whitespace().collect();
    match parts[0] {
        "/q" | "/quit" | "/exit" => return false,
        "/h" | "/help" => {
            println!(
                "REPL commands:
  /help, /h                     Show this help
  /stack, /s                    Print full data stack (u64/hex)
  /f64, /f                      Print data stack decoded as IEEE-754 f64
  /f32                          Print data stack decoded as IEEE-754 f32
  /show [name]                  Pretty-print a \\f64vec/\\f64mat (or list all)
  /vec <addr|name|rN> <len> [f32]         Pretty-print vector in memory
  /mat <addr|name|rN> <rows> <cols> [f32] Pretty-print matrix in memory
  /ivt                          List active IVT entries (core primitives & hooked extensions)
  /dict                         List defined \\word, \\macro, \\meta, and array names
  /mem <addr> [len]             Hexdump raw memory (<addr>: ctx|heap|code|sp|rp|rN|name|0xHEX)
  /load <file>                  Assemble (or read .vbin) and run file in current VM
  /asm <code>                   Assemble snippet and print hex bytes without running
  /jit                          Toggle x86-64 operand-live JIT
  /trace                        Toggle execution trace (forces interpreter)
  /clear                        Clear data stack
  /reset                        Reset VM to fresh state
  /quit, /q                     Exit REPL

Core ISA:
  . NOP  # lit8  - sub  ^ xor  & and  > shift  @ ld8  ! st8  [ ld64  ] st64
  $ ip   % ctx   m patch  v copy-xor  j jmp8   ; ret  d dup  x swap  p drop  ~ sys
  r reg_get  w reg_put  o over  k hook  q poke  t to_r  f from_r  V vec_op"
            );
        }
        "/s" | "/stack" => print_stack_full(&state.vm),
        "/f" | "/f64" => print_stack_f64(&state.vm),
        "/f32" => print_stack_f32(&state.vm),
        "/show" => {
            if parts.len() < 2 {
                let arrs = state.asm.defined_arrays();
                if arrs.is_empty() {
                    println!("(no \\f64vec/\\f64mat arrays defined yet)");
                } else {
                    for (name, info) in arrs {
                        let ty = match info.elem_type {
                            ElemType::F64 => "f64",
                            ElemType::F32 => "f32",
                        };
                        if info.is_matrix {
                            println!("  {name:<16} {ty} {}x{} @ heap+0x{:x}", info.rows, info.cols, info.offset);
                        } else {
                            println!("  {name:<16} {ty}[{}] @ heap+0x{:x}", info.cols, info.offset);
                        }
                    }
                }
            } else {
                let name = parts[1];
                match state.asm.lookup_array(name) {
                    Some(info) => {
                        let ptr = unsafe { state.vm.ctx.heap_base.add(info.offset) } as usize;
                        let ty = match info.elem_type {
                            ElemType::F64 => "f64",
                            ElemType::F32 => "f32",
                        };
                        if info.is_matrix {
                            println!("{name} ({ty} {}x{} @ heap+0x{:x}):", info.rows, info.cols, info.offset);
                            print_matrix(ptr, info.rows, info.cols, info.elem_type);
                        } else {
                            print!("{name} ({ty}[{}] @ heap+0x{:x}): ", info.cols, info.offset);
                            print_vector(ptr, info.cols, info.elem_type);
                        }
                    }
                    None => eprintln!("unknown array '{}' (define with \\f64vec / \\f64mat, or use /vec /mat)", name),
                }
            }
        }
        "/vec" => {
            if parts.len() < 3 {
                eprintln!("usage: /vec <addr|name|rN> <len> [f32]");
            } else {
                match resolve_mem_addr(&mut state.vm, &state.asm, parts[1]) {
                    Ok(addr) => {
                        let len: usize = match parts[2].parse() {
                            Ok(n) => n,
                            Err(_) => {
                                eprintln!("invalid length '{}'", parts[2]);
                                return true;
                            }
                        };
                        let etype = if parts.get(3).copied() == Some("f32") {
                            ElemType::F32
                        } else {
                            ElemType::F64
                        };
                        print_vector(addr, len, etype);
                    }
                    Err(e) => eprintln!("vec error: {}", e),
                }
            }
        }
        "/mat" => {
            if parts.len() < 4 {
                eprintln!("usage: /mat <addr|name|rN> <rows> <cols> [f32]");
            } else {
                match resolve_mem_addr(&mut state.vm, &state.asm, parts[1]) {
                    Ok(addr) => {
                        let (rows, cols) = match (parts[2].parse::<usize>(), parts[3].parse::<usize>()) {
                            (Ok(r), Ok(c)) => (r, c),
                            _ => {
                                eprintln!("invalid dimensions '{}' '{}'", parts[2], parts[3]);
                                return true;
                            }
                        };
                        let etype = if parts.get(4).copied() == Some("f32") {
                            ElemType::F32
                        } else {
                            ElemType::F64
                        };
                        print_matrix(addr, rows, cols, etype);
                    }
                    Err(e) => eprintln!("mat error: {}", e),
                }
            }
        }
        "/ivt" => print_ivt(&state.vm),
        "/dict" => print_dict(&state.asm),
        "/jit" => {
            state.use_jit = !state.use_jit;
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            if let Some(jit) = state.jit.as_mut() {
                jit.flush_all();
            }
            println!("jit = {}", state.use_jit);
        }
        "/trace" => {
            state.vm.trace = !state.vm.trace;
            println!("trace = {}", state.vm.trace);
        }
        "/clear" => {
            state.vm.ctx.sp = unsafe { state.vm.ctx.dstack_base.sub(1) };
            println!("stack cleared");
        }
        "/reset" => {
            let trace = state.vm.trace;
            let use_jit = state.use_jit;
            *state = ReplState::new(trace, use_jit);
            println!(
                "VM reset — ctx=0x{:x} heap=0x{:x}",
                state.vm.ctx_ptr() as usize,
                state.vm.ctx.heap_base as usize
            );
        }
        "/load" => {
            if parts.len() < 2 {
                eprintln!("usage: /load <file.var|file.vbin>");
            } else {
                let path = Path::new(parts[1]);
                match repl_load_file(state, path) {
                    Ok(n) => {
                        println!("loaded {} ({} bytes)", path.display(), n);
                        print_stack_summary(&state.vm);
                    }
                    Err(e) => eprintln!("load error: {}", e),
                }
            }
        }
        "/asm" => {
            let rest = cmdline.strip_prefix("/asm").unwrap_or("").trim();
            let cwd = std::env::current_dir().ok();
            match state.asm.assemble(rest, cwd.as_deref()) {
                Ok(bytes) => {
                    let hex: Vec<String> = bytes.iter().map(|b| format!("{:02x}", b)).collect();
                    println!("({} bytes) {}", bytes.len(), hex.join(" "));
                }
                Err(e) => eprintln!("assembly error: {}", e),
            }
        }
        "/mem" => {
            if parts.len() < 2 {
                eprintln!("usage: /mem <ctx|heap|code|sp|rp|0xADDR> [len]");
            } else {
                let addr = match resolve_mem_addr(&mut state.vm, &state.asm, parts[1]) {
                    Ok(a) => a,
                    Err(e) => {
                        eprintln!("mem error: {}", e);
                        return true;
                    }
                };
                let len = if parts.len() >= 3 {
                    parts[2].parse::<usize>().unwrap_or(64)
                } else {
                    64
                };
                hexdump(addr as *const u8, len);
            }
        }
        other => {
            eprintln!("unknown REPL command '{}' (try /help)", other);
        }
    }
    true
}

fn repl_load_file(state: &mut ReplState, path: &Path) -> Result<usize, String> {
    let is_raw = path.extension().and_then(|e| e.to_str()) == Some("vbin");
    let mut bytes = if is_raw {
        std::fs::read(path).map_err(|e| format!("failed to read {}: {}", path.display(), e))?
    } else {
        state.asm.assemble_file(path)?
    };
    let n = bytes.len();
    let ret_op = find_ret_opcode(&state.vm);
    bytes.push(ret_op);
    match state.exec_bytes(&bytes)? {
        HaltReason::Returned(_) => Ok(n),
        HaltReason::Exited(c) => Err(format!("program called exit({})", c)),
        HaltReason::StackUnderflow => Err("data stack underflow".to_string()),
        HaltReason::StepLimit => Err("step limit reached".to_string()),
    }
}

fn resolve_mem_addr(vm: &mut Vm, asm: &Assembler, spec: &str) -> Result<usize, String> {
    if let Some(info) = asm.lookup_array(spec) {
        return Ok(unsafe { vm.ctx.heap_base.add(info.offset) } as usize);
    }
    if let Some(rest) = spec.strip_prefix('r') {
        if let Ok(idx) = rest.parse::<usize>() {
            if idx < vm.ctx.regs.len() {
                return Ok(vm.ctx.regs[idx] as usize);
            }
        }
    }
    match spec {
        "ctx" => Ok(vm.ctx_ptr() as usize),
        "ivt" => Ok(vm.ctx_ptr() as usize + 64),
        "heap" => Ok(vm.ctx.heap_base as usize),
        "code" => Ok(vm.ctx.code_base as usize),
        "sp" => Ok(vm.ctx.sp as usize),
        "rp" => Ok(vm.ctx.rp as usize),
        s if s.starts_with("0x") || s.starts_with("0X") => {
            usize::from_str_radix(&s[2..], 16).map_err(|_| format!("invalid hex address '{}'", s))
        }
        s => s
            .parse::<usize>()
            .map_err(|_| format!("invalid address '{}'", s)),
    }
}

fn format_float_clean(v: f64) -> String {
    if v.is_finite() && v.fract() == 0.0 && v.abs() < 1e12 {
        format!("{}", v as i64)
    } else {
        format!("{:.6}", v)
            .trim_end_matches('0')
            .trim_end_matches('.')
            .to_string()
    }
}

fn print_stack_f64(vm: &Vm) {
    let items = vm.stack_slice();
    if items.is_empty() {
        println!("[]");
        return;
    }
    let formatted: Vec<String> = items
        .iter()
        .map(|&bits| format_float_clean(f64::from_bits(bits)))
        .collect();
    println!("[{}] {}", items.len(), formatted.join(", "));
}

fn print_stack_f32(vm: &Vm) {
    let items = vm.stack_slice();
    if items.is_empty() {
        println!("[]");
        return;
    }
    let formatted: Vec<String> = items
        .iter()
        .map(|&bits| format_float_clean(f32::from_bits(bits as u32) as f64))
        .collect();
    println!("[{}] {}", items.len(), formatted.join(", "));
}

fn print_vector(addr: usize, len: usize, etype: ElemType) {
    let shown = len.min(32);
    let mut vals = Vec::with_capacity(shown);
    for i in 0..shown {
        let v = match etype {
            ElemType::F64 => unsafe { *(addr as *const f64).add(i) },
            ElemType::F32 => unsafe { *(addr as *const f32).add(i) as f64 },
        };
        vals.push(format_float_clean(v));
    }
    if len > shown {
        println!("[ {}, ... ({} total) ]", vals.join(", "), len);
    } else {
        println!("[ {} ]", vals.join(", "));
    }
}

fn print_matrix(addr: usize, rows: usize, cols: usize, etype: ElemType) {
    let r_show = rows.min(16);
    let c_show = cols.min(16);
    let mut grid: Vec<Vec<String>> = Vec::with_capacity(r_show);
    let mut max_w = 1usize;
    for r in 0..r_show {
        let mut row = Vec::with_capacity(c_show);
        for c in 0..c_show {
            let idx = r * cols + c;
            let v = match etype {
                ElemType::F64 => unsafe { *(addr as *const f64).add(idx) },
                ElemType::F32 => unsafe { *(addr as *const f32).add(idx) as f64 },
            };
            let s = format_float_clean(v);
            max_w = max_w.max(s.len());
            row.push(s);
        }
        grid.push(row);
    }
    for row in &grid {
        let cells: Vec<String> = row.iter().map(|s| format!("{:>width$}", s, width = max_w)).collect();
        if cols > c_show {
            println!("  [ {}, ... ]", cells.join(", "));
        } else {
            println!("  [ {} ]", cells.join(", "));
        }
    }
    if rows > r_show {
        println!("  ... ({} rows total)", rows);
    }
}

fn hexdump(ptr: *const u8, len: usize) {
    let base = ptr as usize;
    let slice = unsafe { std::slice::from_raw_parts(ptr, len) };
    for (row, chunk) in slice.chunks(16).enumerate() {
        print!("0x{:012x}: ", base + row * 16);
        for i in 0..16 {
            if i < chunk.len() {
                print!("{:02x} ", chunk[i]);
            } else {
                print!("   ");
            }
            if i == 7 {
                print!(" ");
            }
        }
        print!(" |");
        for &b in chunk {
            let ch = if (0x20..=0x7e).contains(&b) {
                b as char
            } else {
                '.'
            };
            print!("{}", ch);
        }
        println!("|");
    }
}

fn print_stack_summary(vm: &Vm) {
    let s = vm.stack_slice();
    if s.is_empty() {
        println!("[]");
        return;
    }
    let start = s.len().saturating_sub(8);
    print!("[{}] ", s.len());
    if start > 0 {
        print!(".. ");
    }
    for (i, &v) in s[start..].iter().enumerate() {
        if i > 0 {
            print!(", ");
        }
        print!("{} (0x{:x})", v as i64, v);
    }
    println!();
}

fn print_stack_full(vm: &Vm) {
    let s = vm.stack_slice();
    if s.is_empty() {
        println!("stack: (empty)");
        return;
    }
    println!("stack ({} items, bottom -> top):", s.len());
    for (i, &v) in s.iter().enumerate() {
        println!("  [{:2}] {:>20}  (u64: {:>20}, 0x{:016x})", i, v as i64, v, v);
    }
}

fn print_dict(asm: &Assembler) {
    let words = asm.defined_words();
    let macros = asm.defined_macros();
    let metas = asm.defined_metas();
    println!("Compile-time dictionary:");
    if words.is_empty() {
        println!("  \\word  : (none)");
    } else {
        let list: Vec<String> = words.iter().map(|(n, s)| format!("{}(0x{:02x})", n, s)).collect();
        println!("  \\word  : {}", list.join(", "));
    }
    println!(
        "  \\macro : {}",
        if macros.is_empty() { "(none)".to_string() } else { macros.join(", ") }
    );
    println!(
        "  \\meta  : {}",
        if metas.is_empty() { "(none)".to_string() } else { metas.join(", ") }
    );
    let arrays = asm.defined_arrays();
    if !arrays.is_empty() {
        let list: Vec<String> = arrays
            .iter()
            .map(|(n, info)| {
                let ty = match info.elem_type {
                    ElemType::F64 => "f64",
                    ElemType::F32 => "f32",
                };
                if info.is_matrix {
                    format!("{n}({ty} {}x{})", info.rows, info.cols)
                } else {
                    format!("{n}({ty}[{}])", info.cols)
                }
            })
            .collect();
        println!("  arrays : {}", list.join(", "));
    }
}

fn print_ivt(vm: &Vm) {
    println!("Active IVT entries (non-NOP):");
    for (op, &entry) in vm.ctx.ivt.iter().enumerate() {
        if entry == PRIM_NOP {
            continue;
        }
        let label = if (op as u8).is_ascii_graphic() {
            format!("'{}' (0x{:02x})", op as u8 as char, op)
        } else {
            format!("    (0x{:02x})", op)
        };
        if entry < PRIM_LIMIT {
            let name = PRIM_NAMES.get(entry as usize).copied().unwrap_or("RSVD");
            println!("  {} -> PRIM {} ({})", label, entry, name);
        } else {
            println!("  {} -> HOOK 0x{:012x}", label, entry);
        }
    }
}

fn has_unclosed_delims(src: &str) -> bool {
    let bytes = src.as_bytes();
    let mut i = 0;
    let mut braces = 0i32;
    let mut parens = 0i32;
    let mut in_str = false;
    let mut in_chr = false;

    while i < bytes.len() {
        let c = bytes[i];
        if in_str {
            if c == b'\\' {
                i += 2;
                continue;
            }
            if c == b'"' {
                in_str = false;
            }
            i += 1;
            continue;
        }
        if in_chr {
            if c == b'\\' {
                i += 2;
                continue;
            }
            if c == b'\'' {
                in_chr = false;
            }
            i += 1;
            continue;
        }
        if c == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        match c {
            b'"' => in_str = true,
            b'\'' => in_chr = true,
            b'{' => braces += 1,
            b'}' => braces = (braces - 1).max(0),
            b'(' => parens += 1,
            b')' => parens = (parens - 1).max(0),
            _ => {}
        }
        i += 1;
    }
    braces > 0 || parens > 0
}
