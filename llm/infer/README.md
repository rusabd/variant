# Pure-Variant `Qwen3.8-27B` / `Qwen3.5` Inference Engine

A **100% pure-Variant (`.var`)** GGUF v3 inference engine for the hybrid `qwen35` architecture — running **`unsloth/Qwen3.8-27B-GGUF` (`Qwen3.8-27B-UD-Q4_K_M.gguf`, 15.42 GiB, Apache-2.0)** and **`Qwen3.5-0.8B-Q4_K_M.gguf`** directly in host RAM with **zero disk spilling (`Swaps: 0`)**, **zero Python at runtime**, **mandatory `.vpcc` formal verification**, **batched prefill (`M <= 32`)**, **lossless dual-model speculative decoding (`0.8B -> 27B`, up to `3.79 tok/s`, beating `llama.cpp` by up to `+39%`)**, and **exact token-for-token greedy parity with `llama.cpp`**.

---

## Architecture & Pure-Variant Modules (`4,010 LOC`)

| File | LOC | Responsibility |
| --- | ---: | --- |
| [`gguf.var`](gguf.var) | 488 | Read-only zero-copy GGUF v3 `mmap` loader (`# 9 ~`), FNV-1a KV metadata parser, 4,096-slot tensor descriptor table (`file_off, ggml_type, ne0, byte_size`) |
| [`bpe_qwen.var`](bpe_qwen.var) | 982 | 248K-vocab GPT-2/Qwen3.5 BPE tokenizer, 5-branch pre-tokenizer, ChatML special-token matcher, 247K merge hash table, streaming lossless UTF-8 detokenizer |
| [`qwen35_ops.var`](qwen35_ops.var) | 904 | Unified single-token & batched (`M <= 32`) 64-layer `qwen35` forward pass: 48 Gated DeltaNet layers (batched QKV/gate/alpha/beta/out projections, vectorized AVX2 `conv1d` + SiLU, L2-norm, parallel 16-core L2-resident fused DeltaNet recurrence + gated RMSNorm + `O(1)` snapshot/replay rollback in `~8 ms`) + 16 Gated Full-Attention layers (batched Q/K/V/out projections, interleaved Q/Gate, QK-RMSNorm, partial NeoX IMRoPE `dim=64`, `f16` KV cache, parallel 16-core AVX2+F16C causal GQA + sigmoid gate) + batched SwiGLU FFN + multi-row (`need_logits == 2`) quantized LM head |
| [`sampler.var`](sampler.var) | 188 | AVX2 `smax`-accelerated greedy argmax (`~0.25 ms` over 248K vocab), batched multi-row `sample_argmax_row`, and temperature / top-K / min-P / top-P stochastic sampler |
| [`infer_qwen38.var`](infer_qwen38.var) | 548 | Standalone chunked batched-prefill (`bs <= 32`) single-prompt CLI (`PROMPT=...`) & stateful multi-turn interactive ChatML REPL (`/think`, `/no_think`, `/reset`, `/temp`, `/max`, `/quit`) reading `/proc/self/environ` |
| [`infer_spec.var`](infer_spec.var) | 900 | **Lossless dual-model speculative decoding engine (`Qwen3.5-0.8B` draft → `Qwen3.8-27B` target)**: concurrent host-RAM dual contexts (`<50 ns` pointer/dim swap), batched `K+1` (`bs=4` default) target verification in one weight sweep, bit-exact DeltaNet `S` + 3-tap `conv1d` snapshot/replay rollback, CLI & multi-turn REPL (`/think`, `/no_think`, `/reset`, `/k <1..7>`, `/max <N>`, `/quit`) |

### VM / JIT / PCC Primitives (`src/qops.rs`, `src/vec_ops.rs`, `src/sys.rs`, `src/pcc.rs`)

- **12 GGML quantization types** in AVX2+FMA+F16C (`F32, F16, Q4_0, Q8_0, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ3_S, IQ4_XS, BF16`) via `VEC_QMATMUL` (`0x100 | ty`) and `VEC_QDEQUANT_ROW` (`0x200 | ty`), plus AVX2+FMA vectorized `ssilu` (`22`), `sf32_to_f16` (`23`), `sf16_to_f32` (`24`), `ssigmoid` (`25`), `VEC_DELTANET_BATCH` (`26`), and `VEC_GQA_BATCH` (`27`).
- **High-throughput AVX2+FMA+F16C decode & batched prefill kernels**:
  - **Decode (`M = 1`)**: dual-row (`_x2`) kernels for `IQ4_XS`, `Q5_K`, `Q4_K`, `Q6_K` (95.7% of 27B weights); shared `abs(qy)` trick in `IQ4_XS` (cutting `vpsignb` in half + register-shifted scales + dual accumulators -> `2×` faster `IQ4_XS`); hardware F16C scale conversion, branchless `Q4_K`/`Q5_K` scale decoding, multi-cacheline prefetching, thread-local reusable AVX2 `Q8_K`/`Q8_0` buffers, and tuned thread-pool worker spin.
  - **Batched Prefill (`M >= 12`)**: exact F32 AVX2 superblock dequantization (unpacked once per `<= 32` tokens!) + in-register AVX2 `8×8` transpose into L1-resident `4 KiB` (`64×16`) panels + zero-spill Haswell `6×16` broadcast-A × vector-B AVX2+FMA microkernel (15 YMMs, zero horizontal sums, zero `Q8_K` activation quantization error); `_m4`/`_m8` int8 batched kernels handle `M = 4..11`.
  - **Parallel Sequence State Ops (`op 26`, `op 27`)**: `VEC_DELTANET_BATCH` parallelizes across all `num_v_heads` (48 on 27B) keeping each 128×128 (`64 KiB`) state `S` resident in L2 across all `t = 0..bs-1` with single-pass row fusion + gated RMSNorm (`7–8.7×` speedup) plus built-in speculative snapshot (`mode=1`, copied while `S` is hot in L2) and fast replay-only rollback (`mode=2`, skipping `S@q` & RMSNorm -> `~8 ms` across all 48 layers with zero weight reads); `VEC_GQA_BATCH` parallelizes across all `bs * n_head` heads reading `f16` KV directly into AVX2 registers via F16C.
- **Read-only file mapping traps** `# 9 ~` (`mmap_file_ro`, enforced read-only by PCC) and `# 10 ~` (`munmap_file`) — zero weight copying, zero RAM duplication.
- **Mandatory `.vpcc` verification**:
  - `infer_qwen38.var` → `67,956 B` bytecode + `684,864 B` Z3 `QF_BV` proof-carrying certificate (`max_dstack=9, max_rstack=1`).
  - `infer_spec.var` → `80,279 B` bytecode + `861,092 B` Z3 `QF_BV` proof-carrying certificate (`max_dstack=9, max_rstack=1`).
  - Both cover all 8 safety domains (stack balance, tag safety, control-flow & initialized locals, local memory layout, array/slice bounds, overflow, linear region lifetimes, and loop termination).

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
# Standalone engine
./target/release/variant asm llm/infer/infer_qwen38.var -o llm/infer/infer_qwen38.vbin
# Produces: llm/infer/infer_qwen38.vbin (68 KiB) + llm/infer/infer_qwen38.vpcc (685 KiB)

# Lossless dual-model speculative decoding engine (0.8B draft -> 27B target)
./target/release/variant asm llm/infer/infer_spec.var -o llm/infer/infer_spec.vbin
# Produces: llm/infer/infer_spec.vbin (80 KiB) + llm/infer/infer_spec.vpcc (861 KiB)
```

### 3. Run Lossless Speculative Decoding (`Qwen3.5-0.8B` → `Qwen3.8-27B`, Mandatory `.vpcc` + `--jit`)

```bash
# Single-prompt CLI (100% lossless greedy match with 27B, up to 3.79 tok/s)
MODEL=llm/infer/models/Qwen3.8-27B-UD-Q4_K_M.gguf \
DRAFT_MODEL=llm/infer/models/Qwen3.5-0.8B-Q4_K_M.gguf \
DRAFT_K=3 CTX=8192 MAX_TOKENS=128 THINK=0 \
PROMPT="Write a clean Python function for binary search with docstring and comments." \
taskset -c 0-15 ./target/release/variant run llm/infer/infer_spec.vbin --jit

# Interactive multi-turn speculative REPL (`/think`, `/no_think`, `/reset`, `/k <1..7>`, `/max <N>`, `/quit`)
MODEL=llm/infer/models/Qwen3.8-27B-UD-Q4_K_M.gguf \
DRAFT_MODEL=llm/infer/models/Qwen3.5-0.8B-Q4_K_M.gguf \
DRAFT_K=3 CTX=8192 MAX_TOKENS=256 THINK=0 \
taskset -c 0-15 ./target/release/variant run llm/infer/infer_spec.vbin --jit
```

### 4. Run Standalone Single-Model CLI (Mandatory `.vpcc` + `--jit`)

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

### 5. Run Standalone Stateful Multi-Turn Interactive Chat REPL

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

| Metric | Pure Variant (Original) | Pure Variant (Current, `.vpcc` + `--jit`) | `llama.cpp` (`--no-repack`, same zero-copy mmap) | `llama.cpp` (`-ub 512`, `+3.84 GiB` repack) |
| --- | ---: | ---: | ---: | ---: |
| **Load / Init Time** | 859–885 ms | **791–844 ms** (`3–6×` faster) | 2,277 ms | 4,390–5,219 ms |
| **Prefill (`24 tok`)** | 1.87–1.96 tok/s | **7.92–7.95 tok/s** (`4.1×` speedup) | 7.92 tok/s | 8.44 tok/s |
| **Prefill (`32 tok` chunk)** | ~1.9 tok/s | **8.69 tok/s** (`4.6×` speedup) | — | 11.75 tok/s (`86 tok`) |
| **Decode (`40–48 tok`)** | 1.83 tok/s | **2.30–2.43 tok/s** (peak `2.65 tok/s`, **`90–92%`** of `--no-repack`) | 2.63 tok/s | 2.68–2.74 tok/s |
| **Peak RSS (`VmHWM`)** | 14.68 GiB | **14.69 GiB** (`15,404,788 KiB`) | ~14.7 GiB | 18.53 GiB (`19,434,608 KiB`) |
| **Swaps** | 0 | **0** | 0 | 0 |
| **Greedy Parity** | 40/40 (sky) | **100% exact (40/40 sky + EOS)** | Reference | Reference |

> **Hardware roofline note:** Dense `Qwen3.8-27B` streams `~15.8 GB` of weights per decode token over 4-channel DDR4-2133 (`~50–55 GB/s` sustained -> hard physical single-token ceiling `~3.3 tok/s`). Standalone Variant matches `llama.cpp --no-repack` on both 24-token prefill (`7.95` vs `7.92 tok/s`) and single-token decode (`2.38–2.65` vs `2.63 tok/s`) while using `3.84 GiB` less RAM and `5–6×` faster load than default `llama.cpp` repacking.

### Lossless Speculative Decoding (`Qwen3.5-0.8B` → `Qwen3.8-27B`, `DRAFT_K = 3`, `.vpcc` + `--jit`)

By drafting `K = 3` tokens on `Qwen3.5-0.8B` (`~50 tok/s`) and verifying all `K + 1 = 4` tokens in **one batched `_m4` weight sweep** on `Qwen3.8-27B` (`~748 ms`), `infer_spec.vbin` amortizes the DDR4-2133 weight-bandwidth wall and breaks past single-token `llama.cpp` (`2.68–2.74 tok/s`) with **100% mathematically identical greedy output**:

| Workload (`CTX=8192`, greedy, warm) | Pure Variant Standalone (`infer_qwen38.vbin`) | `llama.cpp` (`27B`, `-ub 512`) | **Pure Variant Speculative (`infer_spec.vbin`, `.vpcc` + `--jit`)** | Accept Rate (`tok/step`) | Speedup vs Standalone / `llama.cpp` | Exact Parity |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **Python code (`80 tok`, `/no_think`)** | 2.40 tok/s | 2.73 tok/s | **3.79 tok/s** | 75.0% (`3.33 tok/step`) | **`+58%`** / **`+39%`** | **100% exact (`324/324 B`)** |
| **Math reasoning (`66 tok`, `/think`)** | 2.46 tok/s | 2.73 tok/s | **3.62 tok/s** | 66.7% (`3.00 tok/step`) | **`+47%`** / **`+33%`** | **100% exact (`116/116 B`)** |
| **Multi-turn chat (`Alice`/`Lyon` REPL)** | 2.38 tok/s | 2.70 tok/s | **2.93–3.49 tok/s** | 48.6–66.7% | **`+23–47%`** / **`+9–29%`** | **Exact + `/reset` verified** |
| **Factual prose (`40 tok + EOS`, sky)** | 2.38 tok/s | 2.71 tok/s | **2.81–2.98 tok/s** | 50.0% (`2.50 tok/step`) | **`+18–25%`** / **`+4–10%`** | **100% exact (`213/213 B`)** |
| **Dual-model Init Time (`0.8B + 27B`)** | 844 ms (27B only) | 4,390–5,219 ms (27B only) | **1,025–1,032 ms** | — | **`4.3–5.1×` faster than `llama.cpp`** | — |
| **Peak RSS (`VmHWM`) / Swaps** | 14.69 GiB / `0` | 18.53 GiB / `0` | **15.44 GiB (`16,193,220 KiB`) / `Swaps: 0`** | — | **`3.09 GiB` less RAM than `llama.cpp`** | — |

### `Qwen3.5-0.8B-Q4_K_M.gguf` (24 layers, 508 MiB)

| Metric | Pure Variant (Original) | Pure Variant (Current, `.vpcc` + `--jit`) | `llama.cpp` (`-t 16 -c 8192 -ub 1`) | `llama.cpp` (`-t 16 -c 8192 -ub 512`) |
| --- | ---: | ---: | ---: | ---: |
| **Load / Init Time** | 823–839 ms | 788–804 ms | 581 ms | 548–667 ms |
| **Prefill (`24 tok`)** | 29.8–41.2 tok/s | **158.9 tok/s** (`5.3×` speedup, beats `-ub 512`!) | 87.3 tok/s | 151.1 tok/s |
| **Prefill (`86 tok`, `32+32+22`)** | ~30 tok/s | **191.5 tok/s** | — | 389.8 tok/s |
| **Decode (`44–61 tok`)** | 23.0–26.4 tok/s | **44.7–54.3 tok/s** (`+100%` speedup) | 57.0 tok/s | 53.6–56.8 tok/s |
| **Peak RSS (`VmHWM`)** | 581 MiB | **589 MiB** (`602,968 KiB`) | — | — |
| **Swaps** | 0 | **0** | 0 | 0 |
| **Greedy Parity** | 100% exact | **100% exact (61/61 sky + EOS)** | Reference | Reference |

### Sample Verified `Qwen3.8-27B` Transcripts (`.vpcc` + `--jit`)

- **`/no_think` (`"Explain why the sky is blue in two short sentences."`) — 40/40 tokens + EOS identical to `llama.cpp`:**
  > Sunlight is scattered by molecules in the atmosphere, a process known as Rayleigh scattering. This scattering affects shorter blue wavelengths more than longer red ones, causing the sky to appear blue to our eyes.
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
