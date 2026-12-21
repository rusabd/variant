use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use crate::vm::{HaltReason, Vm};

const WORD_SLOT_START: u8 = 0x80;
const WORD_SLOT_END: u8 = 0xFE; // 127 auto-allocated slots via native `k` (Hook) primitive
const META_BUF_OFFSET: usize = 64;
const META_STEP_LIMIT: u64 = 10_000_000;
const HEAP_ARRAY_START: usize = 4096; // 0x1000: leaves heap+0..4095 for linalg.var / user scratch

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ElemType {
    F64,
    F32,
}

#[derive(Debug, Clone)]
pub struct HeapArrayInfo {
    pub offset: usize,
    pub logical_bytes: usize,
    pub cap_bytes: usize,
    pub elem_type: ElemType,
    pub rows: usize,
    pub cols: usize,
    pub is_matrix: bool,
}

#[derive(Debug, Clone)]
pub struct StaticArrayMeta {
    pub name: String,
    pub offset: usize,
    pub logical_bytes: usize,
    pub cap_bytes: usize,
    pub elem_type: ElemType,
    pub rows: usize,
    pub cols: usize,
    pub is_matrix: bool,
}

#[derive(Debug, Clone)]
pub struct XorSpanMeta {
    pub start: usize,
    pub end: usize,
    pub key: u8,
    pub plaintext: Vec<u8>,
    pub line: usize,
}

#[derive(Debug, Clone)]
pub struct UnsafeSmcSpan {
    pub start: usize,
    pub end: usize,
    pub line: usize,
}

#[derive(Debug, Clone, Default)]
pub struct AsmMetadata {
    pub symbols: Vec<(usize, String)>,
    pub labels: HashMap<String, usize>,
    pub static_arrays: Vec<StaticArrayMeta>,
    pub static_heap_end: usize,
    pub xor_spans: Vec<XorSpanMeta>,
    pub unsafe_smc_spans: Vec<UnsafeSmcSpan>,
    pub heap_bound: Option<u64>,
    pub step_bound: Option<u64>,
    pub f32_lit_pcs: HashSet<usize>,
    pub f64_lit_pcs: HashSet<usize>,
    pub dims_lit_pcs: HashSet<usize>,
    pub array_init_spans: Vec<(usize, usize)>,
    pub pc_lines: Vec<u32>,
}

#[derive(Debug, Clone)]
struct Fixup {
    offset: usize,
    expr: String,
    is_u64: bool,
    line: usize,
    scope: Option<usize>,
}

#[derive(Debug, Clone)]
struct XorSpan {
    start: usize,
    end: usize,
    key_expr: String,
    line: usize,
    scope: Option<usize>,
}

/// Persistent Variant assembler supporting `\macro`, `\word`, `\meta`, and `\meta_run`.
/// Can be reused across REPL lines so compile-time definitions and `meta_vm` state persist.
pub struct Assembler {
    macros: HashMap<String, String>,
    words: HashMap<String, u8>,
    procs: HashMap<String, String>,
    metas: HashMap<String, *mut u8>,
    arrays: HashMap<String, HeapArrayInfo>,
    included_files: HashSet<PathBuf>,
    meta_vm: Option<Vm>,
    next_word_slot: u8,
    next_proc_id: usize,
    next_scope_id: usize,
    next_heap_offset: usize,
}

impl Assembler {
    pub fn new() -> Self {
        Self {
            macros: HashMap::new(),
            words: HashMap::new(),
            procs: HashMap::new(),
            metas: HashMap::new(),
            arrays: HashMap::new(),
            included_files: HashSet::new(),
            meta_vm: None,
            next_word_slot: WORD_SLOT_START,
            next_proc_id: 1,
            next_scope_id: 1,
            next_heap_offset: HEAP_ARRAY_START,
        }
    }

    pub fn assemble(&mut self, src: &str, base_dir: Option<&Path>) -> Result<Vec<u8>, String> {
        let (bytes, _) = self.assemble_with_metadata(src, base_dir)?;
        Ok(bytes)
    }

    pub fn assemble_with_symbols(
        &mut self,
        src: &str,
        base_dir: Option<&Path>,
    ) -> Result<(Vec<u8>, Vec<(usize, String)>), String> {
        let (bytes, meta) = self.assemble_with_metadata(src, base_dir)?;
        Ok((bytes, meta.symbols))
    }

    pub fn assemble_with_metadata(
        &mut self,
        src: &str,
        base_dir: Option<&Path>,
    ) -> Result<(Vec<u8>, AsmMetadata), String> {
        self.procs.clear();
        let mut chunk = ChunkState::new();
        self.parse_into(src, base_dir, &mut chunk, 0, false, None)?;
        let mut syms: Vec<(usize, String)> = chunk
            .labels
            .iter()
            .filter(|(k, _)| !k.starts_with("__m") && !k.starts_with("__proc_"))
            .map(|(k, &off)| (off, k.clone()))
            .collect();
        syms.extend(chunk.word_symbols.iter().cloned());
        syms.sort_by_key(|(off, _)| *off);
        syms.dedup_by(|a, b| a.0 == b.0);
        let mut static_arrays: Vec<StaticArrayMeta> = self
            .arrays
            .iter()
            .map(|(name, info)| StaticArrayMeta {
                name: name.clone(),
                offset: info.offset,
                logical_bytes: info.logical_bytes,
                cap_bytes: info.cap_bytes,
                elem_type: info.elem_type,
                rows: info.rows,
                cols: info.cols,
                is_matrix: info.is_matrix,
            })
            .collect();
        static_arrays.sort_by_key(|a| a.offset);
        let static_heap_end = if self.arrays.is_empty() {
            0
        } else {
            self.next_heap_offset
        };
        chunk.finish_with_metadata(syms, static_arrays, static_heap_end)
    }

    pub fn assemble_file(&mut self, path: &Path) -> Result<Vec<u8>, String> {
        let src = std::fs::read_to_string(path)
            .map_err(|e| format!("failed to read {}: {}", path.display(), e))?;
        self.assemble(&src, path.parent())
    }

    pub fn assemble_file_with_symbols(
        &mut self,
        path: &Path,
    ) -> Result<(Vec<u8>, Vec<(usize, String)>), String> {
        let src = std::fs::read_to_string(path)
            .map_err(|e| format!("failed to read {}: {}", path.display(), e))?;
        self.assemble_with_symbols(&src, path.parent())
    }

    pub fn assemble_file_with_metadata(
        &mut self,
        path: &Path,
    ) -> Result<(Vec<u8>, AsmMetadata), String> {
        let src = std::fs::read_to_string(path)
            .map_err(|e| format!("failed to read {}: {}", path.display(), e))?;
        self.assemble_with_metadata(&src, path.parent())
    }

    pub fn defined_words(&self) -> Vec<(&str, u8)> {
        let mut v: Vec<(&str, u8)> = self.words.iter().map(|(k, &s)| (k.as_str(), s)).collect();
        v.sort_by_key(|&(_, s)| s);
        v
    }

    pub fn defined_macros(&self) -> Vec<&str> {
        let mut v: Vec<&str> = self.macros.keys().map(|k| k.as_str()).collect();
        v.sort();
        v
    }

    pub fn defined_metas(&self) -> Vec<&str> {
        let mut v: Vec<&str> = self.metas.keys().map(|k| k.as_str()).collect();
        v.sort();
        v
    }

    pub fn lookup_array(&self, name: &str) -> Option<&HeapArrayInfo> {
        self.arrays.get(name)
    }

    pub fn defined_arrays(&self) -> Vec<(&str, &HeapArrayInfo)> {
        let mut v: Vec<(&str, &HeapArrayInfo)> = self
            .arrays
            .iter()
            .map(|(k, info)| (k.as_str(), info))
            .collect();
        v.sort_by_key(|&(_, info)| info.offset);
        v
    }

    fn alloc_heap_array(
        &mut self,
        name: &str,
        byte_len: usize,
        elem_type: ElemType,
        rows: usize,
        cols: usize,
        is_matrix: bool,
    ) -> usize {
        let aligned_len = ((byte_len.max(8) + 63) / 64) * 64;
        let (offset, cap_bytes) = if let Some(prev) = self.arrays.get(name) {
            if prev.cap_bytes >= aligned_len {
                (prev.offset, prev.cap_bytes)
            } else {
                let off = self.next_heap_offset;
                self.next_heap_offset += aligned_len;
                (off, aligned_len)
            }
        } else {
            let off = self.next_heap_offset;
            self.next_heap_offset += aligned_len;
            (off, aligned_len)
        };
        self.arrays.insert(
            name.to_string(),
            HeapArrayInfo {
                offset,
                logical_bytes: byte_len,
                cap_bytes,
                elem_type,
                rows,
                cols,
                is_matrix,
            },
        );
        // Bind helper macros for pointer and shape
        let ptr_macro = if offset == 0 {
            "% # 40 + [".to_string()
        } else {
            format!("% # 40 + [ L {{{{{}}}}} +", offset)
        };
        self.macros.insert(name.to_string(), ptr_macro);
        let total = rows * cols;
        let len_macro = if total <= 255 {
            format!("# {}", total)
        } else {
            format!("L {{{{{}}}}}", total)
        };
        self.macros.insert(format!("{}_len", name), len_macro);
        if is_matrix {
            let r_macro = if rows <= 255 {
                format!("# {}", rows)
            } else {
                format!("L {{{{{}}}}}", rows)
            };
            let c_macro = if cols <= 255 {
                format!("# {}", cols)
            } else {
                format!("L {{{{{}}}}}", cols)
            };
            self.macros.insert(format!("{}_rows", name), r_macro);
            self.macros.insert(format!("{}_cols", name), c_macro);
        }
        offset
    }

    fn ensure_meta_vm(&mut self) -> &mut Vm {
        self.meta_vm.get_or_insert_with(|| {
            let mut vm = Vm::new();
            vm.step_limit = Some(META_STEP_LIMIT);
            vm
        })
    }

    fn run_meta_entry(
        &mut self,
        entry: *mut u8,
        chunk: &mut ChunkState,
        context_name: &str,
        line: usize,
    ) -> Result<(), String> {
        let vm = self.ensure_meta_vm();
        let cap = (vm.ctx.heap_size as usize).saturating_sub(META_BUF_OFFSET);
        if chunk.out.len() > cap {
            return Err(format!(
                "line {}: output buffer ({} bytes) exceeds meta VM heap capacity",
                line,
                chunk.out.len()
            ));
        }
        let heap = vm.ctx.heap_base;
        let out_ptr = unsafe { heap.add(META_BUF_OFFSET) };
        unsafe {
            (heap as *mut u64).write_unaligned(chunk.out.len() as u64);
            (heap.add(8) as *mut u64).write_unaligned(out_ptr as u64);
            if !chunk.out.is_empty() {
                std::ptr::copy_nonoverlapping(chunk.out.as_ptr(), out_ptr, chunk.out.len());
            }
        }

        vm.steps_executed = 0;
        match vm.run_from(entry) {
            HaltReason::Returned(_) => {}
            HaltReason::StackUnderflow => {
                return Err(format!(
                    "line {}: compile-time meta '{}' caused data stack underflow",
                    line, context_name
                ));
            }
            HaltReason::StepLimit => {
                return Err(format!(
                    "line {}: compile-time meta '{}' exceeded step limit ({})",
                    line, context_name, META_STEP_LIMIT
                ));
            }
            HaltReason::Exited(127) => {
                return Err(format!(
                    "line {}: forward branch span in '{}' exceeds 127-byte rel8 jump limit (use 'lelse' for >127-byte else branch)",
                    line, context_name
                ));
            }
            HaltReason::Exited(128) => {
                return Err(format!(
                    "line {}: backward loop span in '{}' exceeds 128-byte rel8 jump limit",
                    line, context_name
                ));
            }
            HaltReason::Exited(code) => {
                return Err(format!(
                    "line {}: compile-time meta '{}' called exit({})",
                    line, context_name, code
                ));
            }
        }

        let new_here = unsafe { (heap as *const u64).read_unaligned() } as usize;
        if new_here > cap {
            return Err(format!(
                "line {}: compile-time meta '{}' set invalid here={} (max {})",
                line, context_name, new_here, cap
            ));
        }
        chunk.out.resize(new_here, 0);
        chunk.pc_lines.resize(new_here, line as u32);
        if new_here > 0 {
            unsafe {
                std::ptr::copy_nonoverlapping(out_ptr, chunk.out.as_mut_ptr(), new_here);
            }
        }
        Ok(())
    }

    fn parse_into(
        &mut self,
        src: &str,
        base_dir: Option<&Path>,
        chunk: &mut ChunkState,
        depth: usize,
        stop_on_rparen: bool,
        scope: Option<usize>,
    ) -> Result<usize, String> {
        if depth > 48 {
            return Err("include/macro nesting depth exceeded (limit 48)".to_string());
        }
        let bytes = src.as_bytes();
        let mut i = 0;
        let mut line = 1usize;

        while i < bytes.len() {
            chunk.cur_line = line as u32;
            let c = bytes[i];

            // Whitespace
            if c.is_ascii_whitespace() {
                if c == b'\n' {
                    line += 1;
                }
                i += 1;
                continue;
            }

            // Line comment: //
            if c == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
                i += 2;
                while i < bytes.len() && bytes[i] != b'\n' {
                    i += 1;
                }
                continue;
            }

            // Closing paren of a \xor(...) block
            if stop_on_rparen && c == b')' {
                return Ok(i + 1);
            }

            // Label definition: :ident
            if c == b':' {
                i += 1;
                let start = i;
                if i < bytes.len() && (bytes[i].is_ascii_alphabetic() || bytes[i] == b'_') {
                    i += 1;
                    while i < bytes.len()
                        && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_')
                    {
                        i += 1;
                    }
                    let raw_name = &src[start..i];
                    let key = match scope {
                        Some(sid) => {
                            chunk
                                .scope_locals
                                .entry(sid)
                                .or_default()
                                .insert(raw_name.to_string());
                            format!("__m{}_{}", sid, raw_name)
                        }
                        None => raw_name.to_string(),
                    };
                    if chunk.labels.contains_key(&key) {
                        return Err(format!("line {}: duplicate label ':{}'", line, raw_name));
                    }
                    chunk.labels.insert(key, chunk.out.len());
                    continue;
                } else {
                    chunk.emit_byte(b':');
                    continue;
                }
            }

            // Computed expressions: {{expr}} or {expr}
            if c == b'{' {
                if i + 1 < bytes.len() && bytes[i + 1] == b'{' {
                    i += 2;
                    let start = i;
                    let expr_line = line;
                    let mut found = false;
                    while i + 1 < bytes.len() {
                        if bytes[i] == b'\n' {
                            line += 1;
                        }
                        if bytes[i] == b'}' && bytes[i + 1] == b'}' {
                            let expr = src[start..i].trim().to_string();
                            let off = chunk.out.len();
                            chunk.emit_bytes(&[0u8; 8]);
                            chunk.fixups.push(Fixup {
                                offset: off,
                                expr,
                                is_u64: true,
                                line: expr_line,
                                scope,
                            });
                            i += 2;
                            found = true;
                            break;
                        }
                        i += 1;
                    }
                    if !found {
                        return Err(format!("line {}: unclosed '{{{{' expression", expr_line));
                    }
                    continue;
                } else {
                    i += 1;
                    let start = i;
                    let expr_line = line;
                    let mut found = false;
                    while i < bytes.len() {
                        if bytes[i] == b'\n' {
                            line += 1;
                        }
                        if bytes[i] == b'}' {
                            let expr = src[start..i].trim().to_string();
                            let off = chunk.out.len();
                            chunk.emit_byte(0);
                            chunk.fixups.push(Fixup {
                                offset: off,
                                expr,
                                is_u64: false,
                                line: expr_line,
                                scope,
                            });
                            i += 1;
                            found = true;
                            break;
                        }
                        i += 1;
                    }
                    if !found {
                        return Err(format!("line {}: unclosed '{{' expression", expr_line));
                    }
                    continue;
                }
            }

            // Character literal: 'c'
            if c == b'\'' {
                let (ch, next_i) = parse_char_lit(src, i, line)?;
                chunk.emit_byte(ch);
                i = next_i;
                continue;
            }

            // String literal: "..."
            if c == b'"' {
                let (sbytes, next_i, newlines) = parse_string_lit(src, i, line)?;
                chunk.emit_bytes(&sbytes);
                i = next_i;
                line += newlines;
                continue;
            }

            // Hex literal: 0xNN
            if c == b'0' && i + 1 < bytes.len() && (bytes[i + 1] == b'x' || bytes[i + 1] == b'X') {
                i += 2;
                let start = i;
                while i < bytes.len() && bytes[i].is_ascii_hexdigit() {
                    i += 1;
                }
                if i == start {
                    return Err(format!("line {}: invalid hex literal '0x'", line));
                }
                let val = u64::from_str_radix(&src[start..i], 16)
                    .map_err(|_| format!("line {}: invalid hex literal", line))?;
                if val > 255 {
                    return Err(format!(
                        "line {}: hex literal 0x{} exceeds 1 byte (use {{{{0x{}}}}} for u64)",
                        line,
                        &src[start..i],
                        &src[start..i]
                    ));
                }
                chunk.emit_byte(val as u8);
                continue;
            }

            // Unsigned decimal byte literal: 0..255
            if c.is_ascii_digit() {
                let start = i;
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    i += 1;
                }
                let val: u64 = src[start..i]
                    .parse()
                    .map_err(|_| format!("line {}: invalid integer literal", line))?;
                if val > 255 {
                    return Err(format!(
                        "line {}: integer literal {} exceeds 1 byte (use {{{{{}}}}} for u64)",
                        line, val, val
                    ));
                }
                chunk.emit_byte(val as u8);
                continue;
            }

            // Signed negative byte literal: -128..-1 (only when '-' immediately precedes digit)
            if c == b'-' && i + 1 < bytes.len() && bytes[i + 1].is_ascii_digit() {
                let start = i;
                i += 1;
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    i += 1;
                }
                let val: i64 = src[start..i]
                    .parse()
                    .map_err(|_| format!("line {}: invalid signed integer literal", line))?;
                if val < -128 || val > 127 {
                    return Err(format!(
                        "line {}: signed byte literal {} out of i8 range (-128..=127)",
                        line, val
                    ));
                }
                chunk.emit_byte((val as i8) as u8);
                continue;
            }

            // Directives: \xor, \pad, \align, \include, \macro, \word, \meta, \meta_run,
            //             \f64, \f32, \dims, \f64vec, \f32vec, \f64mat, \f32mat,
            //             \f64zeros, \f32zeros, \f64mat_zeros, \f32mat_zeros
            if c == b'\\' {
                i += 1;
                let start = i;
                while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                }
                let dir = &src[start..i];
                match dir {
                    "xor" => {
                        let (key_expr, next_i, nl) = parse_balanced_body(src, i, line)?;
                        i = next_i;
                        line += nl;
                        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                            if bytes[i] == b'\n' {
                                line += 1;
                            }
                            i += 1;
                        }
                        if i >= bytes.len() || bytes[i] != b'(' {
                            return Err(format!("line {}: expected '(' to start \\xor body", line));
                        }
                        let dir_line = line;
                        i += 1;
                        let span_start = chunk.out.len();
                        let consumed =
                            self.parse_into(&src[i..], base_dir, chunk, depth + 1, true, scope)?;
                        for &ch in &bytes[i..i + consumed] {
                            if ch == b'\n' {
                                line += 1;
                            }
                        }
                        i += consumed;
                        let span_end = chunk.out.len();
                        chunk.xor_spans.push(XorSpan {
                            start: span_start,
                            end: span_end,
                            key_expr,
                            line: dir_line,
                            scope,
                        });
                    }
                    "pad" => {
                        let (arg, next_i, nl) = parse_balanced_body(src, i, line)?;
                        let count = eval_expr(
                            &arg,
                            &chunk.labels,
                            chunk.out.len(),
                            scope,
                            &chunk.scope_locals,
                        )
                        .map_err(|e| format!("line {}: in \\pad({}): {}", line, arg, e))?;
                        if count < 0 {
                            return Err(format!("line {}: \\pad count must be >= 0", line));
                        }
                        chunk.emit_bytes(&vec![0u8; count as usize]);
                        i = next_i;
                        line += nl;
                    }
                    "align" => {
                        let (arg, next_i, nl) = parse_balanced_body(src, i, line)?;
                        let align = eval_expr(
                            &arg,
                            &chunk.labels,
                            chunk.out.len(),
                            scope,
                            &chunk.scope_locals,
                        )
                        .map_err(|e| format!("line {}: in \\align({}): {}", line, arg, e))?;
                        if align <= 0 {
                            return Err(format!("line {}: \\align must be > 0", line));
                        }
                        let align = align as usize;
                        let rem = chunk.out.len() % align;
                        if rem != 0 {
                            chunk.emit_bytes(&vec![0u8; align - rem]);
                        }
                        i = next_i;
                        line += nl;
                    }
                    "include" | "include_once" => {
                        let is_once = dir == "include_once";
                        let (arg, next_i, nl) = parse_balanced_body(src, i, line)?;
                        let trimmed = arg.trim();
                        if !(trimmed.starts_with('"')
                            && trimmed.ends_with('"')
                            && trimmed.len() >= 2)
                        {
                            return Err(format!(
                                "line {}: \\{} expects a quoted path string",
                                line, dir
                            ));
                        }
                        let rel_path = &trimmed[1..trimmed.len() - 1];
                        let full_path: PathBuf = match base_dir {
                            Some(dir_p) => dir_p.join(rel_path),
                            None => PathBuf::from(rel_path),
                        };
                        let canon =
                            std::fs::canonicalize(&full_path).unwrap_or_else(|_| full_path.clone());
                        let already = !self.included_files.insert(canon);
                        if !(is_once && already) {
                            let inc_src = std::fs::read_to_string(&full_path).map_err(|e| {
                                format!(
                                    "line {}: failed to include '{}': {}",
                                    line,
                                    full_path.display(),
                                    e
                                )
                            })?;
                            self.parse_into(
                                &inc_src,
                                full_path.parent(),
                                chunk,
                                depth + 1,
                                false,
                                None,
                            )?;
                        }
                        i = next_i;
                        line += nl;
                    }
                    "macro" => {
                        let (name, next_i, nl1) = parse_ident_arg(src, i, line)?;
                        line += nl1;
                        let (body, next_i2, nl2) = parse_balanced_body(src, next_i, line)?;
                        self.macros.insert(name, body);
                        i = next_i2;
                        line += nl2;
                    }
                    "proc" => {
                        let (name, next_i, nl1) = parse_ident_arg(src, i, line)?;
                        line += nl1;
                        let (body, next_i2, nl2) = parse_balanced_body(src, next_i, line)?;
                        i = next_i2;
                        line += nl2;

                        let pid = self.next_proc_id;
                        self.next_proc_id += 1;
                        let proc_label = format!("__proc_{}_{}", name, pid);
                        self.procs.insert(name.clone(), proc_label.clone());

                        let jmp_pos = chunk.out.len();
                        chunk.emit_byte(b'j');
                        chunk.emit_byte(0);
                        let mut body_start = chunk.out.len();
                        chunk.labels.insert(proc_label, body_start);
                        chunk.word_symbols.push((body_start, name));

                        let sid = self.next_scope_id;
                        self.next_scope_id += 1;
                        self.parse_into(&body, base_dir, chunk, depth + 1, false, Some(sid))?;
                        if chunk.out.last().copied() != Some(b';') {
                            chunk.emit_byte(b';');
                        }
                        let mut body_end = chunk.out.len();
                        patch_or_upgrade_body_skip(chunk, jmp_pos, &mut body_start, &mut body_end);
                    }
                    "word" => {
                        let dir_line = line;
                        let (name, next_i, nl1) = parse_ident_arg(src, i, line)?;
                        line += nl1;
                        let (body, next_i2, nl2) = parse_balanced_body(src, next_i, line)?;
                        i = next_i2;
                        line += nl2;

                        // Reuse slot if redefining the same word name, else allocate next free slot
                        let slot = if let Some(&existing) = self.words.get(&name) {
                            existing
                        } else {
                            if self.next_word_slot > WORD_SLOT_END {
                                return Err(format!(
                                    "line {}: exhausted auto-allocated \\word IVT slots (max {}; use \\proc for unlimited zero-IVT procedures)",
                                    dir_line,
                                    (WORD_SLOT_END - WORD_SLOT_START + 1)
                                ));
                            }
                            let s = self.next_word_slot;
                            self.next_word_slot += 1;
                            self.words.insert(name.clone(), s);
                            s
                        };

                        // Emit: (j <body_len> | G {{body_len}}) <body...> ; <position-independent IVT hook>
                        let jmp_pos = chunk.out.len();
                        chunk.emit_byte(b'j');
                        chunk.emit_byte(0); // placeholder for rel8
                        let mut body_start = chunk.out.len();
                        chunk.word_symbols.push((body_start, name.clone()));

                        let sid = self.next_scope_id;
                        self.next_scope_id += 1;
                        self.parse_into(&body, base_dir, chunk, depth + 1, false, Some(sid))?;
                        if chunk.out.last().copied() != Some(b';') {
                            chunk.emit_byte(b';');
                        }
                        let mut body_end = chunk.out.len();
                        patch_or_upgrade_body_skip(chunk, jmp_pos, &mut body_start, &mut body_end);

                        // Position-independent hook installer using native `k` (Hook) primitive:
                        //   &body_start = $ - ((install + 1) - body_start)
                        //   # <slot> k
                        let mut delta = (body_end + 1) - body_start;
                        chunk.emit_byte(b'$');
                        while delta > 255 {
                            chunk.emit_bytes(&[b'#', 255, b'-']);
                            delta -= 255;
                        }
                        chunk.emit_bytes(&[b'#', delta as u8, b'-', b'#', slot, b'k']);
                    }
                    "meta_run" => {
                        let dir_line = line;
                        let (body, next_i, nl) = parse_balanced_body(src, i, line)?;
                        i = next_i;
                        line += nl;
                        let mut code = assemble_str(&body, base_dir)
                            .map_err(|e| format!("line {}: in \\meta_run: {}", dir_line, e))?;
                        code.push(b';');
                        let entry = self
                            .ensure_meta_vm()
                            .load_chunk(&code)
                            .map_err(|e| format!("line {}: meta VM load failed: {}", dir_line, e))?;
                        self.run_meta_entry(entry, chunk, "\\meta_run", dir_line)?;
                    }
                    "meta" => {
                        let dir_line = line;
                        let (name, next_i, nl1) = parse_ident_arg(src, i, line)?;
                        line += nl1;
                        let (body, next_i2, nl2) = parse_balanced_body(src, next_i, line)?;
                        i = next_i2;
                        line += nl2;
                        let mut code = assemble_str(&body, base_dir)
                            .map_err(|e| format!("line {}: in \\meta '{}': {}", dir_line, name, e))?;
                        code.push(b';');
                        let entry = self
                            .ensure_meta_vm()
                            .load_chunk(&code)
                            .map_err(|e| format!("line {}: meta VM load failed: {}", dir_line, e))?;
                        self.metas.insert(name, entry);
                    }
                    "f64" => {
                        let dir_line = line;
                        let (arg, next_i, nl) = parse_balanced_body(src, i, line)?;
                        i = next_i;
                        line += nl;
                        let val: f64 = arg.trim().parse().map_err(|_| {
                            format!("line {}: invalid f64 literal '{}'", dir_line, arg.trim())
                        })?;
                        chunk.f64_lit_pcs.insert(chunk.out.len());
                        emit_lit_u64_l(chunk, val.to_bits());
                    }
                    "f32" => {
                        let dir_line = line;
                        let (arg, next_i, nl) = parse_balanced_body(src, i, line)?;
                        i = next_i;
                        line += nl;
                        let val: f32 = arg.trim().parse().map_err(|_| {
                            format!("line {}: invalid f32 literal '{}'", dir_line, arg.trim())
                        })?;
                        chunk.f32_lit_pcs.insert(chunk.out.len());
                        emit_lit_u64_l(chunk, val.to_bits() as u64);
                    }
                    "dims" => {
                        let dir_line = line;
                        let (arg, next_i, nl) = parse_balanced_body(src, i, line)?;
                        i = next_i;
                        line += nl;
                        let nums = parse_usize_list(&arg, dir_line, "\\dims")?;
                        let packed: u64 = match nums.as_slice() {
                            [n] => {
                                if *n >= (1 << 20) {
                                    return Err(format!("line {}: \\dims({}) exceeds 20-bit limit", dir_line, n));
                                }
                                *n as u64
                            }
                            [m, k] => {
                                if *m >= (1 << 20) || *k >= (1 << 20) {
                                    return Err(format!("line {}: \\dims({}, {}) exceeds 20-bit limit", dir_line, m, k));
                                }
                                (*m as u64) | (1u64 << 20) | ((*k as u64) << 40)
                            }
                            [m, n, k] => {
                                if *m >= (1 << 20) || *n >= (1 << 20) || *k >= (1 << 20) {
                                    return Err(format!("line {}: \\dims({}, {}, {}) exceeds 20-bit limit", dir_line, m, n, k));
                                }
                                (*m as u64) | ((*n as u64) << 20) | ((*k as u64) << 40)
                            }
                            _ => {
                                return Err(format!(
                                    "line {}: \\dims expects 1 (N), 2 (M, K for GEMV), or 3 (M, N, K) dimensions",
                                    dir_line
                                ));
                            }
                        };
                        chunk.dims_lit_pcs.insert(chunk.out.len());
                        emit_push_u64_compact(chunk, packed);
                    }
                    "f64vec" | "f32vec" => {
                        let dir_line = line;
                        let is_f64 = dir == "f64vec";
                        let (name, next_i, nl1) = parse_ident_arg(src, i, line)?;
                        line += nl1;
                        let (body, next_i2, nl2) = parse_balanced_body(src, next_i, line)?;
                        i = next_i2;
                        line += nl2;
                        let vals = parse_f64_list(&body, dir_line, dir)?;
                        if vals.is_empty() {
                            return Err(format!("line {}: \\{} '{}' cannot be empty", dir_line, dir, name));
                        }
                        let elem_bytes = if is_f64 { 8 } else { 4 };
                        let etype = if is_f64 { ElemType::F64 } else { ElemType::F32 };
                        let off = self.alloc_heap_array(&name, vals.len() * elem_bytes, etype, 1, vals.len(), false);
                        if is_f64 {
                            emit_init_f64_array(chunk, off, &vals);
                        } else {
                            let f32s: Vec<f32> = vals.iter().map(|&v| v as f32).collect();
                            emit_init_f32_array(chunk, off, &f32s);
                        }
                    }
                    "f64mat" | "f32mat" => {
                        let dir_line = line;
                        let is_f64 = dir == "f64mat";
                        let (name, next_i, nl1) = parse_ident_arg(src, i, line)?;
                        line += nl1;
                        let (body, next_i2, nl2) = parse_balanced_body(src, next_i, line)?;
                        i = next_i2;
                        line += nl2;
                        let (rows, cols, vals) = parse_f64_matrix(&body, dir_line, dir)?;
                        let elem_bytes = if is_f64 { 8 } else { 4 };
                        let etype = if is_f64 { ElemType::F64 } else { ElemType::F32 };
                        let off = self.alloc_heap_array(&name, vals.len() * elem_bytes, etype, rows, cols, true);
                        if is_f64 {
                            emit_init_f64_array(chunk, off, &vals);
                        } else {
                            let f32s: Vec<f32> = vals.iter().map(|&v| v as f32).collect();
                            emit_init_f32_array(chunk, off, &f32s);
                        }
                    }
                    "f64zeros" | "f32zeros" => {
                        let dir_line = line;
                        let is_f64 = dir == "f64zeros";
                        let (name, next_i, nl1) = parse_ident_arg(src, i, line)?;
                        line += nl1;
                        let (body, next_i2, nl2) = parse_balanced_body(src, next_i, line)?;
                        i = next_i2;
                        line += nl2;
                        let nums = parse_usize_list(&body, dir_line, dir)?;
                        if nums.len() != 1 || nums[0] == 0 {
                            return Err(format!("line {}: \\{} expects a single positive length", dir_line, dir));
                        }
                        let len = nums[0];
                        let elem_bytes = if is_f64 { 8 } else { 4 };
                        let etype = if is_f64 { ElemType::F64 } else { ElemType::F32 };
                        let off = self.alloc_heap_array(&name, len * elem_bytes, etype, 1, len, false);
                        emit_zero_heap_bytes(chunk, off, len * elem_bytes);
                    }
                    "f64mat_zeros" | "f32mat_zeros" => {
                        let dir_line = line;
                        let is_f64 = dir == "f64mat_zeros";
                        let (name, next_i, nl1) = parse_ident_arg(src, i, line)?;
                        line += nl1;
                        let (body, next_i2, nl2) = parse_balanced_body(src, next_i, line)?;
                        i = next_i2;
                        line += nl2;
                        let nums = parse_usize_list(&body, dir_line, dir)?;
                        if nums.len() != 2 || nums[0] == 0 || nums[1] == 0 {
                            return Err(format!("line {}: \\{} expects (rows, cols) with rows>0, cols>0", dir_line, dir));
                        }
                        let (rows, cols) = (nums[0], nums[1]);
                        let elem_bytes = if is_f64 { 8 } else { 4 };
                        let etype = if is_f64 { ElemType::F64 } else { ElemType::F32 };
                        let off = self.alloc_heap_array(&name, rows * cols * elem_bytes, etype, rows, cols, true);
                        emit_zero_heap_bytes(chunk, off, rows * cols * elem_bytes);
                    }
                    "unsafe_smc" => {
                        let dir_line = line;
                        let (body, next_i, nl) = parse_balanced_body(src, i, line)?;
                        i = next_i;
                        line += nl;
                        let span_start = chunk.out.len();
                        self.parse_into(&body, base_dir, chunk, depth + 1, false, scope)?;
                        let span_end = chunk.out.len();
                        chunk.unsafe_smc_spans.push(UnsafeSmcSpan {
                            start: span_start,
                            end: span_end,
                            line: dir_line,
                        });
                    }
                    "heap_bound" => {
                        let dir_line = line;
                        let (arg, next_i, nl) = parse_balanced_body(src, i, line)?;
                        let val = eval_expr(
                            &arg,
                            &chunk.labels,
                            chunk.out.len(),
                            scope,
                            &chunk.scope_locals,
                        )
                        .map_err(|e| format!("line {}: in \\heap_bound({}): {}", dir_line, arg, e))?;
                        if val < 0 {
                            return Err(format!("line {}: \\heap_bound must be >= 0", dir_line));
                        }
                        chunk.heap_bound = Some(val as u64);
                        i = next_i;
                        line += nl;
                    }
                    "step_bound" => {
                        let dir_line = line;
                        let (arg, next_i, nl) = parse_balanced_body(src, i, line)?;
                        let val = eval_expr(
                            &arg,
                            &chunk.labels,
                            chunk.out.len(),
                            scope,
                            &chunk.scope_locals,
                        )
                        .map_err(|e| format!("line {}: in \\step_bound({}): {}", dir_line, arg, e))?;
                        if val <= 0 {
                            return Err(format!("line {}: \\step_bound must be > 0", dir_line));
                        }
                        chunk.step_bound = Some(val as u64);
                        i = next_i;
                        line += nl;
                    }
                    _ => {
                        return Err(format!("line {}: unknown directive '\\{}'", line, dir));
                    }
                }
                continue;
            }

            // Identifier: check compile-time dictionary (\meta, \macro, \word),
            // otherwise emit raw bytes 1:1 for full compatibility with golfed opcodes!
            if c.is_ascii_alphabetic() || c == b'_' {
                let start = i;
                i += 1;
                while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                }
                let ident = &src[start..i];
                if let Some(&meta_entry) = self.metas.get(ident) {
                    self.run_meta_entry(meta_entry, chunk, ident, line)?;
                } else if let Some(macro_body) = self.macros.get(ident).cloned() {
                    let sid = self.next_scope_id;
                    self.next_scope_id += 1;
                    self.parse_into(&macro_body, base_dir, chunk, depth + 1, false, Some(sid))?;
                } else if let Some(&slot) = self.words.get(ident) {
                    chunk.emit_byte(slot);
                } else if let Some(proc_label) = self.procs.get(ident).cloned() {
                    chunk.emit_byte(b'Z');
                    let off = chunk.out.len();
                    chunk.emit_bytes(&[0u8; 8]);
                    chunk.fixups.push(Fixup {
                        offset: off,
                        expr: format!("{} - ($ + 8)", proc_label),
                        is_u64: true,
                        line,
                        scope: None,
                    });
                } else {
                    chunk.emit_bytes(ident.as_bytes());
                }
                continue;
            }

            // Single printable ASCII opcode / byte
            chunk.emit_byte(c);
            i += 1;
        }

        if stop_on_rparen {
            return Err(format!("line {}: unclosed '\\xor' body '('", line));
        }

        Ok(i)
    }
}

impl Default for Assembler {
    fn default() -> Self {
        Self::new()
    }
}

struct ChunkState {
    out: Vec<u8>,
    pc_lines: Vec<u32>,
    cur_line: u32,
    labels: HashMap<String, usize>,
    word_symbols: Vec<(usize, String)>,
    scope_locals: HashMap<usize, HashSet<String>>,
    fixups: Vec<Fixup>,
    xor_spans: Vec<XorSpan>,
    unsafe_smc_spans: Vec<UnsafeSmcSpan>,
    heap_bound: Option<u64>,
    step_bound: Option<u64>,
    f32_lit_pcs: HashSet<usize>,
    f64_lit_pcs: HashSet<usize>,
    dims_lit_pcs: HashSet<usize>,
    array_init_spans: Vec<(usize, usize)>,
}

impl ChunkState {
    fn new() -> Self {
        Self {
            out: Vec::new(),
            pc_lines: Vec::new(),
            cur_line: 1,
            labels: HashMap::new(),
            word_symbols: Vec::new(),
            scope_locals: HashMap::new(),
            fixups: Vec::new(),
            xor_spans: Vec::new(),
            unsafe_smc_spans: Vec::new(),
            heap_bound: None,
            step_bound: None,
            f32_lit_pcs: HashSet::new(),
            f64_lit_pcs: HashSet::new(),
            dims_lit_pcs: HashSet::new(),
            array_init_spans: Vec::new(),
        }
    }

    fn emit_byte(&mut self, b: u8) {
        self.out.push(b);
        self.pc_lines.push(self.cur_line);
    }

    fn emit_bytes(&mut self, bs: &[u8]) {
        self.out.extend_from_slice(bs);
        self.pc_lines
            .extend(std::iter::repeat(self.cur_line).take(bs.len()));
    }

    fn finish_with_metadata(
        mut self,
        symbols: Vec<(usize, String)>,
        static_arrays: Vec<StaticArrayMeta>,
        static_heap_end: usize,
    ) -> Result<(Vec<u8>, AsmMetadata), String> {
        for f in &self.fixups {
            let val = eval_expr(&f.expr, &self.labels, f.offset, f.scope, &self.scope_locals)
                .map_err(|e| {
                    let braces = if f.is_u64 {
                        format!("{{{{{}}}}}", f.expr)
                    } else {
                        format!("{{{}}}", f.expr)
                    };
                    format!("line {}: in {}: {}", f.line, braces, e)
                })?;
            if f.is_u64 {
                self.out[f.offset..f.offset + 8].copy_from_slice(&(val as u64).to_le_bytes());
            } else {
                if val < -128 || val > 255 {
                    return Err(format!(
                        "line {}: expression {{{}}} evaluated to {}, out of byte range (-128..=255)",
                        f.line, f.expr, val
                    ));
                }
                let byte = if val < 0 { (val as i8) as u8 } else { val as u8 };
                self.out[f.offset] = byte;
            }
        }

        let mut xor_metas = Vec::with_capacity(self.xor_spans.len());
        for span in &self.xor_spans {
            let key = eval_expr(
                &span.key_expr,
                &self.labels,
                span.start,
                span.scope,
                &self.scope_locals,
            )
            .map_err(|e| format!("line {}: in \\xor({}): {}", span.line, span.key_expr, e))?;
            let k = (key & 0xFF) as u8;
            let plaintext = self.out[span.start..span.end].to_vec();
            for b in &mut self.out[span.start..span.end] {
                *b ^= k;
            }
            xor_metas.push(XorSpanMeta {
                start: span.start,
                end: span.end,
                key: k,
                plaintext,
                line: span.line,
            });
        }

        let meta = AsmMetadata {
            symbols,
            labels: self.labels,
            static_arrays,
            static_heap_end,
            xor_spans: xor_metas,
            unsafe_smc_spans: self.unsafe_smc_spans,
            heap_bound: self.heap_bound,
            step_bound: self.step_bound,
            f32_lit_pcs: self.f32_lit_pcs,
            f64_lit_pcs: self.f64_lit_pcs,
            dims_lit_pcs: self.dims_lit_pcs,
            array_init_spans: self.array_init_spans,
            pc_lines: self.pc_lines,
        };
        Ok((self.out, meta))
    }
}

pub fn assemble_str(src: &str, base_dir: Option<&Path>) -> Result<Vec<u8>, String> {
    let mut asm = Assembler::new();
    asm.assemble(src, base_dir)
}

fn patch_or_upgrade_body_skip(
    chunk: &mut ChunkState,
    jmp_pos: usize,
    body_start: &mut usize,
    body_end: &mut usize,
) {
    let body_len = *body_end - *body_start;
    if body_len <= 127 {
        chunk.out[jmp_pos + 1] = body_len as u8;
    } else {
        let mut g_hdr = [0u8; 9];
        g_hdr[0] = b'G';
        g_hdr[1..9].copy_from_slice(&(body_len as u64).to_le_bytes());
        let old_start = *body_start;
        let hdr_line = chunk.pc_lines.get(jmp_pos).copied().unwrap_or(chunk.cur_line);
        chunk.out.splice(jmp_pos..old_start, g_hdr);
        chunk.pc_lines.splice(jmp_pos..old_start, [hdr_line; 9]);
        for off in chunk.labels.values_mut() {
            if *off >= old_start {
                *off += 7;
            }
        }
        for (off, _) in &mut chunk.word_symbols {
            if *off >= old_start {
                *off += 7;
            }
        }
        for f in &mut chunk.fixups {
            if f.offset >= old_start {
                f.offset += 7;
            }
        }
        for s in &mut chunk.xor_spans {
            if s.start >= old_start {
                s.start += 7;
            }
            if s.end >= old_start {
                s.end += 7;
            }
        }
        for s in &mut chunk.unsafe_smc_spans {
            if s.start >= old_start {
                s.start += 7;
            }
            if s.end >= old_start {
                s.end += 7;
            }
        }
        let shift_set = |set: &mut HashSet<usize>| {
            let moved: HashSet<usize> = set
                .iter()
                .map(|&p| if p >= old_start { p + 7 } else { p })
                .collect();
            *set = moved;
        };
        shift_set(&mut chunk.f32_lit_pcs);
        shift_set(&mut chunk.f64_lit_pcs);
        shift_set(&mut chunk.dims_lit_pcs);
        for (s, e) in &mut chunk.array_init_spans {
            if *s >= old_start {
                *s += 7;
            }
            if *e >= old_start {
                *e += 7;
            }
        }
        *body_start += 7;
        *body_end += 7;
    }
}

pub fn assemble_file(path: &Path) -> Result<Vec<u8>, String> {
    let mut asm = Assembler::new();
    asm.assemble_file(path)
}

pub fn assemble_file_with_symbols(path: &Path) -> Result<(Vec<u8>, Vec<(usize, String)>), String> {
    let mut asm = Assembler::new();
    asm.assemble_file_with_symbols(path)
}

pub fn assemble_str_with_metadata(
    src: &str,
    base_dir: Option<&Path>,
) -> Result<(Vec<u8>, AsmMetadata), String> {
    let mut asm = Assembler::new();
    asm.assemble_with_metadata(src, base_dir)
}

pub fn assemble_file_with_metadata(path: &Path) -> Result<(Vec<u8>, AsmMetadata), String> {
    let mut asm = Assembler::new();
    asm.assemble_file_with_metadata(path)
}

fn parse_ident_arg(src: &str, mut i: usize, line: usize) -> Result<(String, usize, usize), String> {
    let bytes = src.as_bytes();
    let mut nl = 0usize;
    while i < bytes.len() && bytes[i].is_ascii_whitespace() {
        if bytes[i] == b'\n' {
            nl += 1;
        }
        i += 1;
    }
    let start = i;
    if i < bytes.len() && (bytes[i].is_ascii_alphabetic() || bytes[i] == b'_') {
        i += 1;
        while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
            i += 1;
        }
        Ok((src[start..i].to_string(), i, nl))
    } else {
        Err(format!("line {}: expected identifier name after directive", line + nl))
    }
}

/// Parse a balanced `(...)` body, respecting string/char literals and `//` comments.
fn parse_balanced_body(
    src: &str,
    mut i: usize,
    line: usize,
) -> Result<(String, usize, usize), String> {
    let bytes = src.as_bytes();
    let mut nl = 0usize;
    while i < bytes.len() && bytes[i].is_ascii_whitespace() {
        if bytes[i] == b'\n' {
            nl += 1;
        }
        i += 1;
    }
    if i >= bytes.len() || bytes[i] != b'(' {
        return Err(format!("line {}: expected '(' after directive", line + nl));
    }
    i += 1;
    let start = i;
    let mut depth = 1usize;
    let mut in_str = false;
    let mut in_chr = false;
    while i < bytes.len() {
        let c = bytes[i];
        if in_str {
            if c == b'\n' {
                nl += 1;
            }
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
        if c == b'\n' {
            nl += 1;
        } else if c == b'"' {
            in_str = true;
        } else if c == b'\'' {
            in_chr = true;
        } else if c == b'(' {
            depth += 1;
        } else if c == b')' {
            depth -= 1;
            if depth == 0 {
                let inner = src[start..i].trim().to_string();
                return Ok((inner, i + 1, nl));
            }
        }
        i += 1;
    }
    Err(format!("line {}: unclosed '(' in directive", line))
}

fn parse_escape(src: &str, i: usize, line: usize) -> Result<(u8, usize), String> {
    let bytes = src.as_bytes();
    if i >= bytes.len() {
        return Err(format!("line {}: unexpected end of escape sequence", line));
    }
    match bytes[i] {
        b'n' => Ok((b'\n', i + 1)),
        b'r' => Ok((b'\r', i + 1)),
        b't' => Ok((b'\t', i + 1)),
        b'0' => Ok((0, i + 1)),
        b'\\' => Ok((b'\\', i + 1)),
        b'\'' => Ok((b'\'', i + 1)),
        b'"' => Ok((b'"', i + 1)),
        b'x' => {
            if i + 2 >= bytes.len() {
                return Err(format!("line {}: incomplete \\xNN escape", line));
            }
            let val = u8::from_str_radix(&src[i + 1..i + 3], 16)
                .map_err(|_| format!("line {}: invalid \\xNN escape", line))?;
            Ok((val, i + 3))
        }
        other => Err(format!("line {}: unknown escape '\\{}'", line, other as char)),
    }
}

fn parse_char_lit(src: &str, i: usize, line: usize) -> Result<(u8, usize), String> {
    let bytes = src.as_bytes();
    let mut pos = i + 1;
    if pos >= bytes.len() {
        return Err(format!("line {}: unclosed character literal", line));
    }
    let ch = if bytes[pos] == b'\\' {
        let (b, next) = parse_escape(src, pos + 1, line)?;
        pos = next;
        b
    } else {
        let b = bytes[pos];
        pos += 1;
        b
    };
    if pos >= bytes.len() || bytes[pos] != b'\'' {
        return Err(format!("line {}: expected closing ' for char literal", line));
    }
    Ok((ch, pos + 1))
}

fn parse_string_lit(src: &str, i: usize, line: usize) -> Result<(Vec<u8>, usize, usize), String> {
    let bytes = src.as_bytes();
    let mut pos = i + 1;
    let mut out = Vec::new();
    let mut nl = 0usize;
    while pos < bytes.len() {
        let c = bytes[pos];
        if c == b'"' {
            return Ok((out, pos + 1, nl));
        }
        if c == b'\n' {
            nl += 1;
        }
        if c == b'\\' {
            let (b, next) = parse_escape(src, pos + 1, line + nl)?;
            out.push(b);
            pos = next;
        } else {
            out.push(c);
            pos += 1;
        }
    }
    Err(format!("line {}: unclosed string literal", line))
}

// --- Expression Evaluator for `{...}` and `{{...}}` ---

struct ExprParser<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
    labels: &'a HashMap<String, usize>,
    here: usize,
    scope: Option<usize>,
    scope_locals: &'a HashMap<usize, HashSet<String>>,
}

fn eval_expr(
    expr: &str,
    labels: &HashMap<String, usize>,
    here: usize,
    scope: Option<usize>,
    scope_locals: &HashMap<usize, HashSet<String>>,
) -> Result<i128, String> {
    let mut p = ExprParser {
        src: expr,
        bytes: expr.as_bytes(),
        pos: 0,
        labels,
        here,
        scope,
        scope_locals,
    };
    let val = p.parse_bitor()?;
    p.skip_ws();
    if p.pos < p.bytes.len() {
        return Err(format!("unexpected token '{}'", &p.src[p.pos..]));
    }
    Ok(val)
}

impl<'a> ExprParser<'a> {
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.bytes.get(self.pos).copied()
    }

    fn parse_bitor(&mut self) -> Result<i128, String> {
        let mut lhs = self.parse_bitxor()?;
        while self.peek() == Some(b'|') {
            self.pos += 1;
            let rhs = self.parse_bitxor()?;
            lhs |= rhs;
        }
        Ok(lhs)
    }

    fn parse_bitxor(&mut self) -> Result<i128, String> {
        let mut lhs = self.parse_bitand()?;
        while self.peek() == Some(b'^') {
            self.pos += 1;
            let rhs = self.parse_bitand()?;
            lhs ^= rhs;
        }
        Ok(lhs)
    }

    fn parse_bitand(&mut self) -> Result<i128, String> {
        let mut lhs = self.parse_shift()?;
        while self.peek() == Some(b'&') {
            self.pos += 1;
            let rhs = self.parse_shift()?;
            lhs &= rhs;
        }
        Ok(lhs)
    }

    fn parse_shift(&mut self) -> Result<i128, String> {
        let mut lhs = self.parse_add()?;
        loop {
            self.skip_ws();
            if self.pos + 1 < self.bytes.len()
                && self.bytes[self.pos] == b'<'
                && self.bytes[self.pos + 1] == b'<'
            {
                self.pos += 2;
                let rhs = self.parse_add()?;
                lhs <<= rhs as u32;
            } else if self.pos + 1 < self.bytes.len()
                && self.bytes[self.pos] == b'>'
                && self.bytes[self.pos + 1] == b'>'
            {
                self.pos += 2;
                let rhs = self.parse_add()?;
                lhs >>= rhs as u32;
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    fn parse_add(&mut self) -> Result<i128, String> {
        let mut lhs = self.parse_mul()?;
        loop {
            match self.peek() {
                Some(b'+') => {
                    self.pos += 1;
                    let rhs = self.parse_mul()?;
                    lhs += rhs;
                }
                Some(b'-') => {
                    if self.pos + 1 < self.bytes.len() && self.bytes[self.pos + 1] == b'>' {
                        break;
                    }
                    self.pos += 1;
                    let rhs = self.parse_mul()?;
                    lhs -= rhs;
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_mul(&mut self) -> Result<i128, String> {
        let mut lhs = self.parse_unary()?;
        loop {
            match self.peek() {
                Some(b'*') => {
                    self.pos += 1;
                    let rhs = self.parse_unary()?;
                    lhs *= rhs;
                }
                Some(b'/') => {
                    self.pos += 1;
                    let rhs = self.parse_unary()?;
                    if rhs == 0 {
                        return Err("division by zero".to_string());
                    }
                    lhs /= rhs;
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<i128, String> {
        self.skip_ws();
        if self.pos + 1 < self.bytes.len()
            && self.bytes[self.pos] == b'-'
            && self.bytes[self.pos + 1] == b'>'
        {
            self.pos += 2;
            let target = self.parse_atom()?;
            return Ok(target - (self.here as i128 + 1));
        }
        match self.peek() {
            Some(b'-') => {
                self.pos += 1;
                Ok(-self.parse_unary()?)
            }
            Some(b'~') => {
                self.pos += 1;
                Ok(!self.parse_unary()?)
            }
            Some(b'+') => {
                self.pos += 1;
                self.parse_unary()
            }
            _ => self.parse_atom(),
        }
    }

    fn parse_atom(&mut self) -> Result<i128, String> {
        let c = self
            .peek()
            .ok_or_else(|| "unexpected end of expression".to_string())?;
        if c == b'(' {
            self.pos += 1;
            let val = self.parse_bitor()?;
            if self.peek() != Some(b')') {
                return Err("expected ')'".to_string());
            }
            self.pos += 1;
            return Ok(val);
        }
        if c == b'$' {
            self.pos += 1;
            return Ok(self.here as i128);
        }
        if c == b'\'' {
            let (b, next) = parse_char_lit(self.src, self.pos, 0)?;
            self.pos = next;
            return Ok(b as i128);
        }
        if c == b'0'
            && self.pos + 1 < self.bytes.len()
            && (self.bytes[self.pos + 1] == b'x' || self.bytes[self.pos + 1] == b'X')
        {
            self.pos += 2;
            let start = self.pos;
            while self.pos < self.bytes.len()
                && (self.bytes[self.pos].is_ascii_hexdigit() || self.bytes[self.pos] == b'_')
            {
                self.pos += 1;
            }
            let clean: String = self.src[start..self.pos]
                .chars()
                .filter(|&ch| ch != '_')
                .collect();
            let v = u64::from_str_radix(&clean, 16)
                .map_err(|_| format!("invalid hex number '0x{}'", clean))?;
            return Ok(v as i128);
        }
        if c.is_ascii_digit() {
            let start = self.pos;
            while self.pos < self.bytes.len()
                && (self.bytes[self.pos].is_ascii_digit() || self.bytes[self.pos] == b'_')
            {
                self.pos += 1;
            }
            let clean: String = self.src[start..self.pos]
                .chars()
                .filter(|&ch| ch != '_')
                .collect();
            let v: u64 = clean
                .parse()
                .map_err(|_| format!("invalid number '{}'", clean))?;
            return Ok(v as i128);
        }
        if c.is_ascii_alphabetic() || c == b'_' {
            let start = self.pos;
            while self.pos < self.bytes.len()
                && (self.bytes[self.pos].is_ascii_alphanumeric() || self.bytes[self.pos] == b'_')
            {
                self.pos += 1;
            }
            let name = &self.src[start..self.pos];
            // Resolve macro-local hygienic label first, then outer label
            if let Some(sid) = self.scope {
                if self
                    .scope_locals
                    .get(&sid)
                    .is_some_and(|set| set.contains(name))
                {
                    let scoped_key = format!("__m{}_{}", sid, name);
                    if let Some(&addr) = self.labels.get(&scoped_key) {
                        return Ok(addr as i128);
                    }
                }
            }
            let &addr = self
                .labels
                .get(name)
                .ok_or_else(|| format!("undefined label '{}'", name))?;
            return Ok(addr as i128);
        }
        Err(format!("unexpected character '{}' in expression", c as char))
    }
}

/// Emit `L <u64_le>` (9 bytes) — pushes an exact 64-bit value using `std.var`'s `L` hook
/// (automatically specialized by the JIT to a single `movabs rbp, imm64`).
fn emit_lit_u64_l(chunk: &mut ChunkState, val: u64) {
    chunk.emit_byte(b'L');
    chunk.emit_bytes(&val.to_le_bytes());
}

/// Emit `# <u8>` when `val <= 255`, otherwise `L <u64_le>`.
fn emit_push_u64_compact(chunk: &mut ChunkState, val: u64) {
    if val <= 255 {
        chunk.emit_bytes(&[b'#', val as u8]);
    } else {
        emit_lit_u64_l(chunk, val);
    }
}

/// Emit bytecode pushing `heap_base + off` onto the data stack (`% # 40 + [ [off +]`).
fn emit_push_heap_ptr(chunk: &mut ChunkState, off: usize) {
    chunk.emit_bytes(&[b'%', b'#', 40, b'+', b'[']);
    if off > 0 {
        emit_push_u64_compact(chunk, off as u64);
        chunk.emit_byte(b'+');
    }
}

/// Emit stack-only initialization for `n` `u64` qwords at `heap_base + off` (0 registers touched).
fn emit_init_qwords(chunk: &mut ChunkState, off: usize, qwords: &[u64]) {
    if qwords.iter().all(|&w| w == 0) {
        emit_zero_heap_bytes(chunk, off, qwords.len() * 8);
        return;
    }
    let span_start = chunk.out.len();
    emit_push_heap_ptr(chunk, off); // stack: ( base )
    for (idx, &bits) in qwords.iter().enumerate() {
        let byte_off = idx * 8;
        emit_push_u64_compact(chunk, bits); // ( base val )
        chunk.emit_byte(b'o'); // ( base val base )
        if byte_off > 0 {
            emit_push_u64_compact(chunk, byte_off as u64);
            chunk.emit_byte(b'+');
        }
        chunk.emit_byte(b']'); // ( base )
    }
    chunk.emit_byte(b'p'); // ( )
    chunk.array_init_spans.push((span_start, chunk.out.len()));
}

fn emit_init_f64_array(chunk: &mut ChunkState, off: usize, vals: &[f64]) {
    let qwords: Vec<u64> = vals.iter().map(|v| v.to_bits()).collect();
    emit_init_qwords(chunk, off, &qwords);
}

fn emit_init_f32_array(chunk: &mut ChunkState, off: usize, vals: &[f32]) {
    let mut qwords = Vec::with_capacity((vals.len() + 1) / 2);
    let mut i = 0;
    while i < vals.len() {
        let lo = vals[i].to_bits() as u64;
        let hi = if i + 1 < vals.len() {
            vals[i + 1].to_bits() as u64
        } else {
            0u64
        };
        qwords.push(lo | (hi << 32));
        i += 2;
    }
    emit_init_qwords(chunk, off, &qwords);
}

/// Emit O(log N) stack-only viral-copy zero-initialization for `byte_len` bytes at `heap + off`.
/// Uses disjoint `v`-doubling (`8 -> 16 -> 32 -> ...`) with zero registers clobbered.
fn emit_zero_heap_bytes(chunk: &mut ChunkState, off: usize, byte_len: usize) {
    let span_start = chunk.out.len();
    let total = ((byte_len.max(8) + 7) / 8) * 8;
    emit_push_heap_ptr(chunk, off); // ( base )
    chunk.emit_bytes(&[b'#', 0, b'o', b']']); // *(u64*)base = 0
    let mut cur = 8usize;
    while cur < total {
        let step = cur.min(total - cur);
        chunk.emit_bytes(&[b'd', b'd']); // ( base base base )
        emit_push_u64_compact(chunk, cur as u64);
        chunk.emit_byte(b'+'); // ( base src dst )
        emit_push_u64_compact(chunk, step as u64);
        chunk.emit_bytes(&[b'#', 0, b'v']); // ( base )
        cur += step;
    }
    chunk.emit_byte(b'p'); // ( )
    chunk.array_init_spans.push((span_start, chunk.out.len()));
}

fn strip_line_comments(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for line in s.lines() {
        let clean = match line.find("//") {
            Some(idx) => &line[..idx],
            None => line,
        };
        out.push_str(clean);
        out.push('\n');
    }
    out
}

fn parse_usize_list(body: &str, line: usize, dir: &str) -> Result<Vec<usize>, String> {
    let clean = strip_line_comments(body);
    let mut out = Vec::new();
    for tok in clean.split(|c: char| c == ',' || c.is_ascii_whitespace()) {
        let t = tok.trim();
        if t.is_empty() {
            continue;
        }
        let v: usize = t
            .parse()
            .map_err(|_| format!("line {}: invalid integer '{}' in {}", line, t, dir))?;
        out.push(v);
    }
    Ok(out)
}

fn parse_f64_list(body: &str, line: usize, dir: &str) -> Result<Vec<f64>, String> {
    let clean = strip_line_comments(body);
    let mut out = Vec::new();
    for tok in clean.split(|c: char| c == ',' || c.is_ascii_whitespace()) {
        let t = tok.trim();
        if t.is_empty() {
            continue;
        }
        let v: f64 = t
            .parse()
            .map_err(|_| format!("line {}: invalid float '{}' in \\{}", line, t, dir))?;
        out.push(v);
    }
    Ok(out)
}

fn parse_f64_matrix(body: &str, line: usize, dir: &str) -> Result<(usize, usize, Vec<f64>), String> {
    let clean = strip_line_comments(body);
    let mut rows = 0usize;
    let mut cols: Option<usize> = None;
    let mut flat = Vec::new();
    for row_str in clean.split(';') {
        let row_vals = parse_f64_list(row_str, line, dir)?;
        if row_vals.is_empty() {
            continue;
        }
        match cols {
            None => cols = Some(row_vals.len()),
            Some(c) if c != row_vals.len() => {
                return Err(format!(
                    "line {}: ragged matrix in \\{} (row {} has {} cols, expected {})",
                    line,
                    dir,
                    rows + 1,
                    row_vals.len(),
                    c
                ));
            }
            Some(_) => {}
        }
        flat.extend_from_slice(&row_vals);
        rows += 1;
    }
    let cols = cols.ok_or_else(|| format!("line {}: \\{} matrix cannot be empty", line, dir))?;
    Ok((rows, cols, flat))
}
