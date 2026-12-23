# Pure-Variant `Qwen3.8-27B` / `Qwen3.5` Inference Engine

A **100% pure-Variant (`.var`)** GGUF v3 inference engine for the hybrid `qwen35` architecture — running **`unsloth/Qwen3.8-27B-GGUF` (`Qwen3.8-27B-UD-Q4_K_M.gguf`, 15.42 GiB, Apache-2.0)** and **`Qwen3.5-0.8B-Q4_K_M.gguf`** directly in host RAM with **zero disk spilling (`Swaps: 0`)**, **zero Python at runtime**, **mandatory `.vpcc` formal verification**, **batched prefill (`M <= 32`)**, and **exact token-for-token greedy parity with `llama.cpp`**.

---

## Architecture & Pure-Variant Modules (`3,007 LOC`)

| File | LOC | Responsibility |
| --- | ---: | --- |
| [`gguf.var`](gguf.var) | 488 | Read-only zero-copy GGUF v3 `mmap` loader (`# 9 ~`), FNV-1a KV metadata parser, 4,096-slot tensor descriptor table (`file_off, ggml_type, ne0, byte_size`) |
| [`bpe_qwen.var`](bpe_qwen.var) | 982 | 248K-vocab GPT-2/Qwen3.5 BPE tokenizer, 5-branch pre-tokenizer, ChatML special-token matcher, 247K merge hash table, streaming lossless UTF-8 detokenizer |
| [`qwen35_ops.var`](qwen35_ops.var) | 821 | Unified single-token & batched (`M <= 32`) 64-layer `qwen35` forward pass: 48 Gated DeltaNet layers (batched QKV/gate/alpha/beta/out projections, vectorized AVX2 `conv1d` + SiLU, L2-norm, loop-free AVX2 `sgemv`/`sgemm` 128×128 state update, gated RMSNorm) + 16 Gated Full-Attention layers (batched Q/K/V/out projections, interleaved Q/Gate, QK-RMSNorm, partial NeoX IMRoPE `dim=64`, `f16` KV cache, sigmoid gate) + batched SwiGLU FFN + quantized LM head |
| [`sampler.var`](sampler.var) | 168 | AVX2 `smax`-accelerated greedy argmax (`~0.25 ms` over 248K vocab) + temperature / top-K / min-P / top-P stochastic sampler |
| [`infer_qwen38.var`](infer_qwen38.var) | 548 | Chunked batched-prefill (`bs <= 32`) single-prompt CLI (`PROMPT=...`) & stateful multi-turn interactive ChatML REPL (`/think`, `/no_think`, `/reset`, `/temp`, `/max`, `/quit`) reading `/proc/self/environ` |

### VM / JIT / PCC Primitives (`src/qops.rs`, `src/vec_ops.rs`, `src/sys.rs`, `src/pcc.rs`)

- **12 GGML quantization types** in AVX2+FMA+F16C (`F32, F16, Q4_0, Q8_0, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ3_S, IQ4_XS, BF16`) via `VEC_QMATMUL` (`0x100 | ty`) and `VEC_QDEQUANT_ROW` (`0x200 | ty`), plus AVX2+FMA vectorized `ssilu` (`22`), `sf32_to_f16` (`23`), `sf16_to_f32` (`24`), and `ssigmoid` (`25`).
- **Batched & dual-row quantized AVX2 kernels**:
  - **8-token (`_m8`) and 4-token (`_m4`) batched prefill microkernels** for `IQ4_XS`, `Q5_K`, `Q4_K`, `Q6_K` (95.8% of 27B weights) + `_m4` for `IQ4_NL`, `Q8_0` (99.1% total), unpacking each weight block once across 4–8 tokens while keeping each weight row hot in L1.
  - **Dual-row (`_x2`) decode kernels** for `IQ4_XS`, `Q5_K`, `Q4_K`, hardware F16C scale conversion, branchless `Q4_K`/`Q5_K` scale decoding, shift-based `Q5_K` 5th-bit unpack, `madd_epi16` folding in `IQ4_XS`/`IQ3_S` (no 10-cycle `vpmulld`), thread-local reusable `Q8_K`/`Q8_0` AVX2 quantization buffers (zero per-call heap allocations), and tuned thread-pool worker spin.
- **Read-only file mapping traps** `# 9 ~` (`mmap_file_ro`, enforced read-only by PCC) and `# 10 ~` (`munmap_file`) — zero weight copying, zero RAM duplication.
- **Mandatory `.vpcc` verification**: `infer_qwen38.var` assembles into `63,609 B` bytecode + `683 KiB` (`699,118 B`) Z3 `QF_BV` proof-carrying certificate (`max_dstack=9, max_rstack=1`) covering all 8 safety domains (stack balance, tag safety, control-flow & initialized locals, local memory layout, array/slice bounds, overflow, linear region lifetimes, and loop termination).

---

## Quick Start

### 1. Build Variant & Download GGUF Weights

```bash
cargo build --release
mkdir -p llm/infer/models

# Flagship 27B model (15.42 GiB, Apache-2.0, fits in 25 GiB host RAM with 0 swap)
curl -L -C - -o llm/infer/models/Qwen3.8-27B-UD-Q4_K_M.gguf \
  "https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/resolve/main/Qwen3.8-27B-UD-Q4_K_M.gguf"

# Optional fast 0.8B smoke-test model (508 MiB)
curl -L -C - -o llm/infer/models/Qwen3.5-0.8B-Q4_K_M.gguf \
  "https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/resolve/main/Qwen3.5-0.8B-Q4_K_M.gguf"
```

### 2. Assemble & Formally Verify (`.vbin` + `.vpcc`)

```bash
./target/release/variant asm llm/infer/infer_qwen38.var -o llm/infer/infer_qwen38.vbin
# Produces: llm/infer/infer_qwen38.vbin (62 KiB) + llm/infer/infer_qwen38.vpcc (683 KiB)
```

### 3. Run Single-Prompt CLI (Mandatory `.vpcc`, `--jit`)

```bash
# Direct answer (/no_think, greedy)
MODEL=llm/infer/models/Qwen3.8-27B-UD-Q4_K_M.gguf \
PROMPT="What is the capital of France?" \
CTX=8192 MAX_TOKENS=64 TEMP=0 THINK=0 \
taskset -c 0-15 ./target/release/variant run llm/infer/infer_qwen38.vbin --jit

# Chain-of-thought reasoning (/think)
MODEL=llm/infer/models/Qwen3.8-27B-UD-Q4_K_M.gguf \
PROMPT="What is 17 * 23?" \
CTX=8192 MAX_TOKENS=128 TEMP=0 THINK=1 \
taskset -c 0-15 ./target/release/variant run llm/infer/infer_qwen38.vbin --jit
```

### 4. Run Stateful Multi-Turn Interactive Chat REPL

```bash
MODEL=llm/infer/models/Qwen3.8-27B-UD-Q4_K_M.gguf CTX=8192 MAX_TOKENS=256 TEMP=0 THINK=0 \
taskset -c 0-15 ./target/release/variant run llm/infer/infer_qwen38.vbin --jit
```

**Environment variables:** `MODEL`, `PROMPT` (optional one-shot), `CTX` (default `8192`), `MAX_TOKENS` (default `256`), `TEMP` (hundredths, e.g. `0`=greedy, `60`=0.60), `THINK` (`0`=`/no_think`, `1`=`/think`).  
**REPL commands:** `/think`, `/no_think`, `/reset`, `/temp <0..500>`, `/max <N>`, `/quit`, `/exit`.

---

## Verified Benchmarks & Greedy Parity vs. `llama.cpp`

Measured on 16 pinned CPU cores (`taskset -c 0-15`, Intel Xeon E5-2699 v3, AVX2+FMA+F16C, `CTX=8192`, greedy `TEMP=0`, warm page cache). Variant ran `./target/release/variant run llm/infer/infer_qwen38.vbin --jit` under **mandatory `.vpcc` verification** (no `--unchecked`).

### `Qwen3.8-27B-UD-Q4_K_M.gguf` (64 layers, 15.42 GiB, 8 quant types)

| Metric | Pure Variant (Baseline) | Pure Variant (Optimized + `bs<=32`, `.vpcc` + `--jit`) | `llama.cpp` (`-t 16 -c 8192 -ub 1`) | `llama.cpp` (`-t 16 -c 8192 -ub 512`) |
| --- | ---: | ---: | ---: | ---: |
| **Load / Init Time** | 859–885 ms | **819–856 ms** (`5–8×` faster) | 7,164 ms (15.1s cold) | 4,390–5,219 ms |
| **Prefill (`24 tok`)** | 1.87–1.96 tok/s | **4.70–5.06 tok/s** (`2.5×` speedup) | 2.50 tok/s | 8.44 tok/s |
| **Prefill (`86 tok`, `32+32+22`)** | ~1.9 tok/s | **4.73 tok/s** (`2.5×` speedup) | ~2.5 tok/s | 11.75 tok/s |
| **Decode (`40–48 tok`)** | 1.83 tok/s | **1.98–2.14 tok/s** (`73–78%` of `llama.cpp`) | 2.73 tok/s | 2.68–2.74 tok/s |
| **Peak RSS (`VmHWM`)** | 14.68 GiB | **14.69 GiB** (`15,403,556 KiB`) | 18.53 GiB (`19,434,608 KiB`) | 18.53 GiB |
| **Swaps** | 0 | **0** | 0 | 0 |
| **Greedy Parity** | 40/40 (sky) | **100% exact (40/40 sky + 48/48 Apollo)** | Reference | Reference |

> **Note on `llama.cpp` decode vs. RSS:** `llama.cpp` enables `REPACK = 1` at load time, copying & repacking quantized weights into `+3.84 GiB` of extra RAM (`18.53 GiB` RSS, `4.4–7.2 s` load) to reach `2.68–2.74 tok/s`. Variant keeps zero-copy read-only `mmap` (`14.69 GiB` RSS, `~0.84 s` load, `Swaps: 0`) so the entire 27B model fits comfortably in 25 GiB host RAM without spilling.

### `Qwen3.5-0.8B-Q4_K_M.gguf` (24 layers, 508 MiB)

| Metric | Pure Variant (Baseline) | Pure Variant (Optimized + `bs<=32`, `.vpcc` + `--jit`) | `llama.cpp` (`-t 16 -c 8192 -ub 1`) | `llama.cpp` (`-t 16 -c 8192 -ub 512`) |
| --- | ---: | ---: | ---: | ---: |
| **Load / Init Time** | 823–839 ms | 788–817 ms | 581 ms | 548–667 ms |
| **Prefill (`24 tok`)** | 29.8–41.2 tok/s | **84.8 tok/s** (`2.85×` vs 29.8) | 87.3 tok/s | 151.1 tok/s |
| **Prefill (`86 tok`, `32+32+22`)** | ~30 tok/s | **74.4 tok/s** | — | 389.8 tok/s |
| **Decode (`48–61 tok`)** | 23.0–26.4 tok/s | **33.2–41.2 tok/s** (`+42–56%`) | 57.0 tok/s | 53.6–56.8 tok/s |
| **Peak RSS (`VmHWM`)** | 581 MiB | **588 MiB** (`602,008 KiB`) | — | — |
| **Swaps** | 0 | **0** | 0 | 0 |
| **Greedy Parity** | 100% exact | **100% exact (61/61 sky + EOS)** | Reference | Reference |

### Sample Verified `Qwen3.8-27B` Transcripts (`.vpcc` + `--jit`)

- **`/no_think` (`"Explain why the sky is blue in two short sentences."`) — 40/40 tokens + EOS identical to `llama.cpp`:**
  > Sunlight is scattered by molecules in the atmosphere, a process known as Rayleigh scattering. This scattering affects shorter blue wavelengths more than longer red ones, causing the sky to appear blue to our eyes.
- **`/no_think` multi-chunk batched prefill (`86 tok = 32 + 32 + 22`) — 48/48 tokens identical to `llama.cpp`:**
  > The Apollo Guidance Computer’s limited memory and real-time constraints meant that any software error could not be easily patched or recovered from, making rigorous testing and structured coding essential for survival. Precise orbital mechanics required flawless execution of complex calculations, so disciplined
- **`/think` (`"What is 17 * 23?"`):**
  > The user is asking me to multiply 17 by 23.  
  > `17 × 23 = 17 × 20 + 17 × 3 = 340 + 51 = 391`  
  > `</think>`  
  > `17 × 23 = **391**`
- **Multi-turn Stateful REPL:**
  - User: `My name is Alice and I live in Lyon.` -> `Hello Alice! It's nice to meet you. Lyon is a wonderful city...`
  - User: `What is my name and where do I live?` -> `Your name is Alice, and you live in Lyon.`
  - User: `/reset` -> `[state reset]`
  - User: `What is my name?` -> `I don't know your name. As an AI assistant, I don't have access to your personal information...`
