use std::io::{self, BufRead, IsTerminal, Write};
use std::path::{Path, PathBuf};

use variant::asm::{Assembler, assemble_file, assemble_file_with_symbols};
#[cfg(target_arch = "x86_64")]
use variant::jit::JitEngine;
use variant::vm::{HaltReason, PRIM_LIMIT, PRIM_NAMES, PRIM_NOP, PRIM_RET, Vm};

fn usage() {
    eprintln!(
        "variant — minimal self-modifying viral VM, x86-64 JIT & assembler

Usage:
  variant                                            Start interactive REPL
  variant repl [--jit] [--trace] [--load <file>]     Start interactive REPL
  variant run <file> [--jit] [--profile] [--dump-jit] [--raw] [--trace] [--stack]
                                                     Assemble (unless .vbin/--raw) and run
  variant asm <in.var> [-o <out.vbin>]               Assemble .var to raw bytecode
  variant -e <code> [--jit] [--profile] [--trace] [--stack]
                                                     Assemble and run inline snippet"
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
            if args.len() < 2 {
                eprintln!("error: run requires a file path");
                usage();
                std::process::exit(1);
            }
            let file = PathBuf::from(&args[1]);
            let mut raw = file.extension().and_then(|e| e.to_str()) == Some("vbin");
            let mut trace = false;
            let mut show_stack = false;
            let mut use_jit = false;
            let mut profile = false;
            let mut dump_jit = false;
            for flag in &args[2..] {
                match flag.as_str() {
                    "--raw" => raw = true,
                    "--trace" => trace = true,
                    "--stack" => show_stack = true,
                    "--jit" => use_jit = true,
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
                        eprintln!("error: unknown run option '{}'", other);
                        std::process::exit(1);
                    }
                }
            }
            let (mut bytes, symbols) = if raw {
                match std::fs::read(&file) {
                    Ok(b) => (b, Vec::new()),
                    Err(e) => {
                        eprintln!("error: failed to read {}: {}", file.display(), e);
                        std::process::exit(1);
                    }
                }
            } else {
                match assemble_file_with_symbols(&file) {
                    Ok(pair) => pair,
                    Err(e) => {
                        eprintln!("assembly error: {}", e);
                        std::process::exit(1);
                    }
                }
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
                    other => {
                        eprintln!("error: unknown asm option '{}'", other);
                        std::process::exit(1);
                    }
                }
                i += 1;
            }
            let bytes = match assemble_file(&input) {
                Ok(b) => b,
                Err(e) => {
                    eprintln!("assembly error: {}", e);
                    std::process::exit(1);
                }
            };
            let out_path = output.unwrap_or_else(|| input.with_extension("vbin"));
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
                eprintln!("assembled {} bytes -> {}", bytes.len(), out_path.display());
            }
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
            for flag in &args[2..] {
                match flag.as_str() {
                    "--trace" => trace = true,
                    "--stack" => show_stack = true,
                    "--jit" => use_jit = true,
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
            let mut asm = Assembler::new();
            let (mut bytes, symbols) = match asm.assemble_with_symbols(code, None) {
                Ok(pair) => pair,
                Err(e) => {
                    eprintln!("assembly error: {}", e);
                    std::process::exit(1);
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
    #[cfg(target_arch = "x86_64")]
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
    #[cfg(not(target_arch = "x86_64"))]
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
    #[cfg(target_arch = "x86_64")]
    jit: Option<JitEngine>,
}

impl ReplState {
    fn new(trace: bool, use_jit: bool) -> Self {
        let mut vm = Vm::new();
        vm.trace = trace;
        #[cfg(target_arch = "x86_64")]
        let jit = if use_jit { Some(JitEngine::new(&mut vm)) } else { None };
        Self {
            vm,
            asm: Assembler::new(),
            use_jit,
            #[cfg(target_arch = "x86_64")]
            jit,
        }
    }

    fn exec_bytes(&mut self, bytes: &[u8]) -> Result<HaltReason, String> {
        #[cfg(target_arch = "x86_64")]
        if self.use_jit && !self.vm.trace {
            let entry = self.vm.load_chunk(bytes)?;
            let jit = self.jit.get_or_insert_with(|| JitEngine::new(&mut self.vm));
            return Ok(jit.run(&mut self.vm, entry));
        }
        #[cfg(target_arch = "x86_64")]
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
  /help, /h             Show this help
  /stack, /s            Print full data stack
  /ivt                  List active IVT entries (core primitives & hooked extensions)
  /dict                 List defined \\word, \\macro, and \\meta names
  /mem <addr> [len]     Hexdump raw memory (<addr>: ctx|heap|code|sp|rp|0xHEX|DEC)
  /load <file>          Assemble (or read .vbin) and run file in current VM
  /asm <code>           Assemble snippet and print hex bytes without running
  /jit                  Toggle x86-64 operand-live JIT
  /trace                Toggle execution trace (forces interpreter)
  /clear                Clear data stack
  /reset                Reset VM to fresh state
  /quit, /q             Exit REPL

Core ISA:
  . NOP  # lit8  - sub  ^ xor  & and  > shift  @ ld8  ! st8  [ ld64  ] st64
  $ ip   % ctx   m patch  v copy-xor  j jmp8   ; ret  d dup  x swap  p drop  ~ sys"
            );
        }
        "/s" | "/stack" => print_stack_full(&state.vm),
        "/ivt" => print_ivt(&state.vm),
        "/dict" => print_dict(&state.asm),
        "/jit" => {
            state.use_jit = !state.use_jit;
            #[cfg(target_arch = "x86_64")]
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
                let addr = match resolve_mem_addr(&mut state.vm, parts[1]) {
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

fn resolve_mem_addr(vm: &mut Vm, spec: &str) -> Result<usize, String> {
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
