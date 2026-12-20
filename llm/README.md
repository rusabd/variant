# Pure-Variant LLM Training Pipeline (`3.67M` Llama on Simple English Wikipedia)

An end-to-end Large Language Model training and inference pipeline implemented **100% in Variant (`.var`) bytecode** (`4,720+` LOC across 19 `.var` modules in both `f64` and `f32`, **zero** Rust, C, or Python pipeline code, running on the formally verified Variant VM + x86-64 JIT).

## Highlights

- **100% Pure Variant From Raw XML to Live Generation**:
  - **MediaWiki XML Cleaner** (`prepare_wiki.var`): Streams `1.73 GiB` of raw Simple English Wikipedia XML (`simplewiki-latest-pages-articles.xml`), filters `<ns>0</ns>` non-redirect articles, decodes XML entities, strips nested `{{...}}` templates, `{|...|}` tables, `<ref>`/`<!-- -->`/HTML tags, and `[[File:...]]`/`[[Category:...]]` blocks, unwraps `[[target|label]]` links, and extracts **224,398 clean articles (`328.4 MB` plain text)** in **56.6 seconds** (`30.5 MB/s`).
  - **Byte-Level BPE Trainer & Corpus Encoder** (`train_bpe.var`, `tokenize.var`, `bpe_common.var`): Learns a `2048`-token GPT-2-style byte-level BPE vocabulary (`256` base bytes + `1,792` merges) across `8 MiB` (`98,000` unique multi-byte words) in **19.8 seconds**, verifies byte-exact round-trip decoding, and encodes the full corpus into **125,694,129 training tokens** (`240 MiB`) and **2,565,186 validation tokens** (`4.9 MiB`).
  - **Pure-Variant IEEE-754 `f64` Math & 16-Core Tensor Engine** (`math.var`): Builds exact IEEE-754 scalar arithmetic via 1-element `PRIM_VEC` hardware boxes, branchless monotonic float comparisons, `1.5 * 2^52` magic-constant `i64 <-> f64` conversions, 53-bit Newton-Raphson `frcp`/`fdiv`/`frsqrt`/`fsqrt`, Cody-Waite range-reduced `fexp`/`fln`/`fsin`/`fcos`, Box-Muller Gaussian PRNG, and 16-core AVX2 vectorized `vrsqrt_f64` and `vexp_neg_f64`.
  - **3.67M Llama-Style Decoder Transformer** (`model.var`, `model_bwd.var`): `4` layers, `D_MODEL = 256`, `N_HEADS = 4` (`HEAD_DIM = 64`), `D_FF = 1024`, `SEQ_LEN = 256`, `VOCAB = 2048` (`3,672,320` tied parameters) with `RMSNorm`, vectorized Rotary Position Embeddings (`RoPE`), Causal Multi-Head Self-Attention, `ReLU²` MLP, and tied input/LM-head embeddings.
  - **Exhaustive Analytic Gradient Verification** (`gradcheck.var`, `gradcheck_f32.var`): Verifies all `1,160` parameters of a 2-layer, 2-head Transformer config against central finite differences in both `f64` (**`1.0e-9` max absolute error**) and `f32` (**`< 1.0e-4` max absolute error**).
  - **Full `f64` & `f32` Vectorized Training (`5,043 tok/s`), Checkpointing & Top-K Generator** (`optim.var`, `optim_f32.var`, `train.var`, `train_f32.var`, `generate.var`): Leverages fused GEMM `TRANS_A`/`TRANS_B`/`ZERO_C` panel packers (zero matrix transposes), single-pass AVX2+FMA `vexp`/`sexp` and `vrsqrt`/`srsqrt`, native 1-byte `*`/`/`, and zero-IVT-slot `\proc` subroutines—reaching **`4,528–4,644 tok/s` (`f64`)** and **`4,993–5,043 tok/s` (`f32`)** on 16 Xeon E5-2699 v3 cores (`2.93×` faster than the `1,719 tok/s` baseline, with `~48%` lower model/activation/optimizer RAM in `f32`).

---

## File Map (`3,783` Lines of Pure `.var`)

| File | LOC | Role |
|---|---:|---|
| `llm/common.var` | 220 | Zero-clobber Linux x86-64 file/console syscalls, 64-bit `imul64`/`udivmod64`, overflow-proof `slt64`/`ult64`, `clock_ms`, `SplitMix64` PRNG, JIT-safe `\meta else` |
| `llm/math.var` | 303 | IEEE-754 `f64` scalar & transcendental math (`fdiv`, `fsqrt`, `fexp`, `fln`, `fsin`, `fcos`), `print_f64`, Box-Muller `rng_f64_normal`, 16-core `vrsqrt_f64`, `mat_transpose_f64` |
| `llm/prepare_wiki.var` | 695 | 3-pass MediaWiki XML dump -> clean plain-text prose extractor (`simplewiki_raw.xml` -> `wiki_clean.txt`) |
| `llm/bpe_common.var` | 225 | GPT-2-style byte pre-tokenizer, open-addressed merge-pair hash table, BPE chunk encoder & token decoder |
| `llm/train_bpe.var` | 428 | 2048-token byte-level BPE trainer with word-frequency deduplication & dirty-row `2048x2048` pair-count tracking |
| `llm/tokenize.var` | 242 | Full-corpus BPE tokenizer, 512-token byte-exact round-trip verifier, and 98%/2% train/val splitter |
| `llm/model.var` | 617 | Parameterized Llama Decoder Transformer allocator, initializer, vectorized RoPE & `vexp_neg_f64`, and forward pass + CE loss |
| `llm/model_bwd.var` | 211 | Exact analytic backward pass across tied LM head, RMSNorm, RoPE, causal multi-head attention, `ReLU²` MLP, and input scatter-add |
| `llm/gradcheck.var` | 110 | Exhaustive `1,160`-parameter analytic vs. central finite-difference gradient verifier (`max_err = 3e-9`) |
| `llm/ckpt_io.var` | 43 | Binary `"VARLLM01"` checkpoint reader shared between trainer auto-resume and standalone generator |
| `llm/optim.var` | 170 | Global L2 grad-norm clipping, warmup + cosine LR schedule, 16-core vectorized AdamW, and binary checkpoint writer |
| `llm/sampler.var` | 141 | Temperature + Top-K causal autoregressive token sampler and sliding-window stream generator |
| `llm/train.var` | 274 | 16-core `f64` training loop (`3,672,320` params, `B=8, T=256`, **`4,528–4,644 tok/s`**), validation perplexity logger, checkpointing, live samples |
| `llm/model_f32.var` | 435 | Single-precision (`f32`) Llama Decoder Transformer (`sgemm_set`, `sgemm_set_nt`, `sexp_u`, `srelu_u`, `\proc`) |
| `llm/model_bwd_f32.var` | 158 | Single-precision (`f32`) analytic backward pass (`sgemm_set_nt`, `sgemm_tn`, zero matrix transposes) |
| `llm/optim_f32.var` | 152 | Single-precision (`f32`) 16-core vectorized AdamW (`srsqrt_u`) & `"VARLLM32"` checkpoint I/O |
| `llm/gradcheck_f32.var` | 88 | Exhaustive `1,160`-parameter `f32` analytic vs. central finite-difference gradient verifier (`max_err < 1e-4`) |
| `llm/sampler_f32.var` | 118 | Temperature + Top-K causal autoregressive token sampler for `f32` logits |
| `llm/train_f32.var` | 208 | 16-core `f32` training loop (`3,672,320` params, `B=8, T=256`, **`4,973–5,043 tok/s`**, `7m 18s` / 1,000 steps) |
| `llm/generate_f32.var` | 91 | Standalone `f32` BPE prompt encoder + autoregressive Wikipedia generator (`ckpt_f32_best.bin`) |
| `llm/generate.var` | 104 | Standalone `f64` BPE prompt encoder + autoregressive Wikipedia generator (`ckpt_best.bin`) |

---

## Training Results (16 Pinned Xeon E5-2699 v3 Cores: `7m 18s` in `f32` vs `21m 16s` Baseline)

Configuration: `N_PARAMS = 3,672,320` (`VOCAB = 2048`, `LAYERS = 4`, `D_MODEL = 256`, `N_HEADS = 4`, `D_FF = 1024`, `BATCH = 8`, `SEQ_LEN = 256` = `2,048` tokens/step), `1,000` steps (`2,048,000` tokens), `max_lr = 2.0e-3 -> 2.0e-4`, `warmup = 50` steps, `weight_decay = 0.1`, `grad_clip = 1.0`. Sustained throughput on 16 pinned Xeon E5-2699 v3 cores (`taskset -c 0-15`):
- **Baseline (`f64`, pre-upgrade)**: `1,665–1,719 tokens/sec` (`21m 16s` total wall time, `919 MB` RSS, `85 MiB` checkpoint)
- **Upgraded `f64` (`llm/train.var`)**: **`4,528–4,644 tokens/sec`** (`0.44 s/step`, **`2.63×–2.70×` speedup**)
- **Upgraded `f32` (`llm/train_f32.var`)**: **`4,973–5,043 tokens/sec`** pure training / **`4,753 tokens/sec`** net incl. 10 evals + 20 checkpoints + 10 live samples (**`7m 18s` (`437.55s`) total wall time — `2.92×` faster**, `606 MB` RSS, `43 MiB` checkpoint)

| Step | Tokens Seen | `f32` Val Loss (`f64` Baseline) | `f32` Val Perplexity | Elapsed (`f32`) | Notes |
|---:|---:|---:|---:|---:|---|
| 0 | 0 | `7.6475` (`7.6475`) | `2095.37` | `0s` | Random initialization (`ln(2048) = 7.6246`) |
| 100 | 204,800 | `5.7091` (`5.7091`) | `301.59` | `40s` | Post-warmup (`lr = 0.0020`) |
| 200 | 409,600 | `5.2867` (`5.2830`) | `197.69` | `83s` | Word morphology & punctuation emerge |
| 300 | 614,400 | `5.0984` (`5.1022`) | `163.76` | `126s` | Dates, headings & Markdown sections emerge |
| 400 | 819,200 | `4.9013` (`4.9075`) | `134.47` | `169s` | `== References ==` & bullet structure |
| 500 | 1,024,000 | `4.7286` (`4.7227`) | `113.14` | `212s` | Mid-training cosine decay (`lr = 0.0012`) |
| 600 | 1,228,800 | `4.6176` (`4.6149`) | `101.26` | `256s` | Train batch losses reach `3.36` (`ppl = 28.8`) |
| 700 | 1,433,600 | `4.4944` (`4.4992`) | `89.51` | `299s` | Multi-sentence encyclopedic clauses |
| 800 | 1,638,400 | `4.4271` (`4.4216`) | `83.69` | `342s` | Biographical `(born ...)` templates |
| 900 | 1,843,200 | `4.3737` (`4.3716`) | `79.34` | `387s` | Fine cosine tail (`lr = 0.0002`) |
| **1000** | **2,048,000** | **`4.3410`** (`4.3450`) | **`76.78`** | **`430s`** | **27.3x validation perplexity reduction** |

### Sample Generations from `ckpt_best.bin` (Step 1000)

```text
# Magala Charles Nonvel

Kingdom Timps (born April 28, 19th known 1960) was a American politician. He was a new
bgenter and produced right of the Fair. He was born in Kingdom.

==References==
```

```text
# United States

The United States is a estabor of her groups elfectness (20030) derwed it is a biter
countries in ıich Cup, and the story of purgendes.

==References==

2014

Aning Gro's Keags to the is that the first hurrly in The Minister of the Greata. It was
mostly written by You Booron, was gake old by Edit the Neser River.
```

---

## Reproducing End-to-End

1. **Download & decompress Simple English Wikipedia dump (one-time raw data placement)**:
   ```bash
   mkdir -p llm/data llm/checkpoints
   curl -L https://dumps.wikimedia.org/simplewiki/latest/simplewiki-latest-pages-articles.xml.bz2 \
     | bzip2 -dc > llm/data/simplewiki_raw.xml
   ```

2. **Extract clean plain-text Wikipedia prose (`-> llm/data/wiki_clean.txt`)**:
   ```bash
   ./target/release/variant run llm/prepare_wiki.var --jit
   ```

3. **Train 2048-token byte-level BPE & encode train/val splits**:
   ```bash
   ./target/release/variant run llm/train_bpe.var --jit
   ./target/release/variant run llm/tokenize.var --jit
   ```

4. **Verify analytic Transformer backward pass against finite differences (`f64` & `f32`)**:
   ```bash
   ./target/release/variant run llm/gradcheck.var --jit
   ./target/release/variant run llm/gradcheck_f32.var --jit
   ```

5. **Train the 3.67M Llama Transformer (`f32` fast path or `f64`; auto-resumes from `llm/checkpoints/`)**:
   ```bash
   taskset -c 0-15 ./target/release/variant run llm/train_f32.var --jit
   # or double-precision f64:
   taskset -c 0-15 ./target/release/variant run llm/train.var --jit
   ```

6. **Generate Wikipedia articles (4-prompt showcase or custom prompt via `stdin`)**:
   ```bash
   ./target/release/variant run llm/generate_f32.var --jit < /dev/null
   printf "# Albert Einstein\n\nAlbert Einstein was " | ./target/release/variant run llm/generate_f32.var --jit
   ```
