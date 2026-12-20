# Pure-Variant 3.67M Llama LLM Training Pipeline (Developmental Curriculum + Semantic Rearrangement + Probe-Gated Streaming)

An end-to-end Large Language Model training and inference pipeline where **100% of BPE vocabulary learning, tokenization, Transformer forward/backward/AdamW training, checkpointing, and autoregressive inference run in pure Variant (`.var`) bytecode** on the formally verified Variant VM + x86-64 JIT, paired with a classical NLP curriculum & deterministic semantic-rearrangement streamer (`spaCy` + `NLTK` WordNet + `lemminflect`).

## Highlights

- **100% Pure-Variant Engine (`~6,400 tok/s` on 16 Xeon E5-2699 v3 Cores)**:
  - **MediaWiki XML Cleaner** ([prepare_wiki.var](file:///home/ubuntu/dev/variant/llm/prepare_wiki.var)): Streams `1.73 GiB` of raw Simple English Wikipedia XML into `328.4 MB` plain text in `56.6s`.
  - **Byte-Level BPE Trainer & `4.5M tok/s` Record-Aligned Tokenizer** ([train_bpe.var](file:///home/ubuntu/dev/variant/llm/train_bpe.var), [tok_core.var](file:///home/ubuntu/dev/variant/llm/tok_core.var), [tokenize_shard.var](file:///home/ubuntu/dev/variant/llm/tokenize_shard.var), [tokenize_val.var](file:///home/ubuntu/dev/variant/llm/tokenize_val.var)): Learns a `2048`-token byte-level BPE vocabulary in `12.2s` and encodes `pos=0` single-topic `257`-token records at **`4.48M tokens/sec`** (`0.80s` per `3.1M`-token shard).
  - **3.67M Llama Decoder Transformer (`f32` & `f64`)** ([model_f32.var](file:///home/ubuntu/dev/variant/llm/model_f32.var), [model_bwd_f32.var](file:///home/ubuntu/dev/variant/llm/model_bwd_f32.var), [optim_f32.var](file:///home/ubuntu/dev/variant/llm/optim_f32.var), [train_stream_f32.var](file:///home/ubuntu/dev/variant/llm/train_stream_f32.var)): `4` layers, `D_MODEL = 256`, `N_HEADS = 4` (`HEAD_DIM = 64`), `D_FF = 1024`, `SEQ_LEN = 256`, `VOCAB = 2048` (`3,672,320` tied parameters) with `RMSNorm`, vectorized `RoPE`, Causal Multi-Head Self-Attention, `ReLU²` MLP, fused `TRANS_A`/`TRANS_B`/`ZERO_C` `sgemm`, inline JIT AVX2+FMA `f32` vector & `smax`/`ssum` reductions, single-pass AVX2+FMA `sexp`/`srsqrt`, and native 1-byte `ld32`/`st32` (`|`/`=`) (verified by [gradcheck.var](file:///home/ubuntu/dev/variant/llm/gradcheck.var) at `1.0e-9` and [gradcheck_f32.var](file:///home/ubuntu/dev/variant/llm/gradcheck_f32.var) at `< 1.0e-4`).
- **Developmental Curriculum + Deterministic NLP Semantic Rearrangement (`llm/nlp/`)**:
  1. **Age-3 / Age-7 / Age-10 Synthetic Conversations** ([synth_dialogues.py](file:///home/ubuntu/dev/variant/llm/nlp/synth_dialogues.py)): Extracts copula definitions, SVO facts, causal clauses, and WordNet hypernyms/meronyms/hyponyms via `spaCy`, synthesizing multi-turn `3yo` (concrete SVO), `7yo` (`why`/`how` causal), and `10yo` (multi-fact student–teacher `# Title` prose-bridge) conversations.
  2. **Deterministic Meaning-Preserving Sentence & Paragraph Rearrangement** ([rearrange_prose.py](file:///home/ubuntu/dev/variant/llm/nlp/rearrange_prose.py)): Applies `spaCy` dependency-tree + `lemminflect` syntactic transforms (temporal/locative PP fronting & postposing, active $\leftrightarrow$ passive voice, causal/temporal `advcl` inversion with cataphora-safe pronoun swap, appositive unpacking, flat coordination rotation, generic plural $\leftrightarrow$ singular definitions) and discourse-safe intra-paragraph sentence permutations.
  3. **Probe-Gated Single-Topic Record Streaming** ([stream_shard.py](file:///home/ubuntu/dev/variant/llm/nlp/stream_shard.py), [probe_f32.var](file:///home/ubuntu/dev/variant/llm/probe_f32.var)): Streams `pos=0` single-topic `257`-token records in `1,500`-step (`3.07M`-token) rounds until a blind 8-topic LLM judge passes **`>= 4.20 / 5.0`** mean (`>= 3.50` min topic).

---

## File Map

| File | Role |
|---|---|
| [common.var](file:///home/ubuntu/dev/variant/llm/common.var), [math.var](file:///home/ubuntu/dev/variant/llm/math.var) | Linux syscalls, native `*`/`/` & `ld32`/`st32`, full-range IEEE-754 scalar & transcendental math, exact 52-bit `rng_f64_u01`, Box-Muller PRNG |
| [prepare_wiki.var](file:///home/ubuntu/dev/variant/llm/prepare_wiki.var) | Pure-Variant 3-pass MediaWiki XML dump $\rightarrow$ plain-text extractor |
| [bpe_common.var](file:///home/ubuntu/dev/variant/llm/bpe_common.var), [train_bpe.var](file:///home/ubuntu/dev/variant/llm/train_bpe.var) | GPT-2-style byte pre-tokenizer, open-addressed merge hash table, and `2048`-token BPE trainer |
| [tok_core.var](file:///home/ubuntu/dev/variant/llm/tok_core.var), [tokenize_shard.var](file:///home/ubuntu/dev/variant/llm/tokenize_shard.var), [tokenize_val.var](file:///home/ubuntu/dev/variant/llm/tokenize_val.var) | `16 MiB`-cached pure-Variant file & `0x1e` `257`-token single-topic record BPE encoders (`4.48M tok/s`) |
| [model_f32.var](file:///home/ubuntu/dev/variant/llm/model_f32.var), [model_bwd_f32.var](file:///home/ubuntu/dev/variant/llm/model_bwd_f32.var), [optim_f32.var](file:///home/ubuntu/dev/variant/llm/optim_f32.var) | Single-precision (`f32`) 3.67M Llama forward, analytic backward, 16-core vectorized AdamW, and `"VARLLM32"` checkpoints |
| [train_stream_f32.var](file:///home/ubuntu/dev/variant/llm/train_stream_f32.var), [probe_f32.var](file:///home/ubuntu/dev/variant/llm/probe_f32.var) | `1,500`-step shard-streaming `f32` trainer (`6,396–6,403 tok/s`) and 8-topic `# Title` encyclopedic probe runner |
| [sampler_f32.var](file:///home/ubuntu/dev/variant/llm/sampler_f32.var), [generate_f32.var](file:///home/ubuntu/dev/variant/llm/generate_f32.var) | Top-K + temperature autoregressive sampler with `no_repeat_ngram_size = 8` & document-boundary stopping |
| [model.var](file:///home/ubuntu/dev/variant/llm/model.var), [model_bwd.var](file:///home/ubuntu/dev/variant/llm/model_bwd.var), [optim.var](file:///home/ubuntu/dev/variant/llm/optim.var), [train.var](file:///home/ubuntu/dev/variant/llm/train.var), [generate.var](file:///home/ubuntu/dev/variant/llm/generate.var) | Double-precision (`f64`) reference trainer (`4,528–4,644 tok/s`) and generator |
| [gradcheck.var](file:///home/ubuntu/dev/variant/llm/gradcheck.var), [gradcheck_f32.var](file:///home/ubuntu/dev/variant/llm/gradcheck_f32.var) | Exhaustive `1,160`-parameter analytic vs. central finite-difference gradient verifiers (`f64` & `f32`) |
| [prepare_corpus.py](file:///home/ubuntu/dev/variant/llm/nlp/prepare_corpus.py), [synth_dialogues.py](file:///home/ubuntu/dev/variant/llm/nlp/synth_dialogues.py), [rearrange_prose.py](file:///home/ubuntu/dev/variant/llm/nlp/rearrange_prose.py), [stream_shard.py](file:///home/ubuntu/dev/variant/llm/nlp/stream_shard.py), [test_nlp_transforms.py](file:///home/ubuntu/dev/variant/llm/nlp/test_nlp_transforms.py) | `uv`-isolated `spaCy` + WordNet + `lemminflect` prose cleaner, `3/7/10yo` dialogue synthesizer, deterministic semantic rearranger, and parallel shard streamer |

---

## Probe-Gated Curriculum Streaming Progression (Exact Same `3.67M` Llama Architecture)

Evaluated blind every `1,500` steps (`3,072,000` tokens/round, `~10` min/round on 16 Xeon cores) across 8 standard topics (`# Water`, `# Solar System`, `# Computer`, `# Trees`, `# Electricity`, `# Dogs`, `# April`, `# Music`) on a 4-dimension `1–5` rubric (*Grammar & Lexical Validity*, *Multi-Sentence Topic Coherence*, *Formatting Cleanliness*, *Conceptual Sense*):

| Round | Cumulative Steps (`Tokens`) | Curriculum Stage | Blind Judge Mean (`1–5`) | Min Topic | Verdict |
|---:|---:|---|---:|---:|:---:|
| **1** | `1,500` (`3.07M`) | `55%` 3yo + `25%` 7yo + `10%` 10yo + `10%` prose | `2.13` | `1.88` | `CONTINUE` |
| **2** | `3,000` (`6.14M`) | `10%` 3yo + `35%` 7yo + `25%` 10yo + `30%` prose (`val_loss = 3.8862`) | `2.16` | `1.75` | `CONTINUE` |
| **3** | `4,500` (`9.22M`) | `5%` 7yo + `20%` 10yo bridge + `75%` rearranged/clean `# Title` prose | `2.23` | `1.75` | `CONTINUE` |
| **4** | `6,000` (`12.29M`) | `15%` 7/10yo + `85%` WordNet-filtered rearranged/clean prose (`val_loss = 3.8282`) | `2.55` | `2.00` | `CONTINUE` |
| **5** | `7,500` (`15.36M`) | `pos=0` single-topic `257`-token record alignment + exact 52-bit `rng_f64_u01` | `3.92` | `2.88` | `CONTINUE` |
| **6** | `9,000` (`18.43M`) | Coherent multi-paragraph discourse windows (`# Trees 5.0`, `# Electricity 5.0`) | `4.36` | `3.13` | `CONTINUE` |
| **7** | **`10,500` (`21.50M`)** | Cool-down (`lr = 4e-4`) + `(Apr.)` parenthetical stripping + 8-gram loop guard | **`4.38`** | **`3.63`** | **`PASS`** |

### Final Blind Judge Rubric Breakdown at Round 7 (`step = 10,500`, `OVERALL_MEAN = 4.38 / 5.0`)

| Probe Topic | Grammar & Lexical | Topic Coherence | Formatting Cleanliness | Conceptual Sense | Topic Avg |
|---|:---:|:---:|:---:|:---:|:---:|
| `# Water` | `5.0` | `5.0` | `5.0` | `5.0` | **`5.00`** |
| `# Solar System` | `5.0` | `5.0` | `5.0` | `5.0` | **`5.00`** |
| `# Music` | `4.0` | `5.0` | `5.0` | `5.0` | **`4.75`** |
| `# Dogs` | `4.0` | `4.5` | `5.0` | `4.5` | **`4.50`** |
| `# Trees` | `3.0` | `5.0` | `5.0` | `4.0` | **`4.25`** |
| `# April` | `3.5` | `5.0` | `5.0` | `3.5` | **`4.25`** |
| `# Computer` | `3.0` | `3.5` | `5.0` | `3.0` | **`3.63`** |
| `# Electricity` | `2.5` | `4.0` | `5.0` | `3.0` | **`3.63`** |

---

## Before vs. After Generations (Identical `3.67M` Llama Parameter Count)

### Before (Raw Wikipedia 1,000-Step Baseline)
```text
# Water

Water is elved by Aveni, and the Mich Well of the National Cyamer Felciroe:
==Reath==
The Felth is a frum of the Malton. It is parts of its time out of the United States Winds.
```

### After (`ckpt_f32_best.bin`, Round 7 Curriculum + Rearranged Streaming)
```text
# Water

Water is a simple chemical compound made of two hydrogen atoms and one oxygen atom. Water molecules
stick together because of hydrogen bonds. All living things need water to survive. It is clear, has
no taste or smell, and is almost colorless. These bonds give water special properties. For example,
water has high surface tension, and can dissolve many substances. Water exists in three forms on
Earth: solid, liquid, and gas. The word "water" comes from the Old English word wæter.
```

```text
# Computer

A computer is a machine that uses electronics to input, process, store, and output data. Data is
information such as lists, numbers, and words. Input of data means to read information from a
keyboard, a storage device like a hard drive, or a sensor. The computer processes or changes the
data by following the instructions in software programs. A computer program is a list of instructions
the computer has to perform. Programs usually perform mathematical calculations, modify data, or
move it around.
```

```text
# Ocean  (Unseen custom stdin prompt)

An ocean is a large body of water between continents. The smallest ocean is the Arctic Ocean.
Oceans are extremely big and they join smaller seas together. Many types of animals live in oceans,
such as carp, crabs, starfish, sharks, and whales. There are five main oceans: the Pacific Ocean,
the Atlantic Ocean, the Indian Ocean, the Southern Ocean, and the Arctic Ocean.
```

---

## Reproducing End-to-End

1. **Set up isolated `uv` NLP producer environment & verify transforms**:
   ```bash
   uv venv llm/nlp/.venv
   uv pip install --python llm/nlp/.venv/bin/python spacy nltk lemminflect \
     https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl
   PYTHONPATH=llm/nlp llm/nlp/.venv/bin/python llm/nlp/test_nlp_transforms.py
   ```

2. **Extract clean Wikipedia prose & WordNet concept graph, retrain BPE, and encode validation split**:
   ```bash
   PYTHONPATH=llm/nlp llm/nlp/.venv/bin/python llm/nlp/prepare_corpus.py
   taskset -c 0-15 ./target/release/variant run llm/train_bpe.var --jit
   ./target/release/variant run llm/tokenize_val.var --jit
   ```

3. **Stream curriculum rounds (`1..N`) and run the 8-topic pure-Variant probe**:
   ```bash
   PYTHONPATH=llm/nlp llm/nlp/.venv/bin/python llm/nlp/stream_shard.py --round 1 --out llm/data/stream_shard.txt --workers 12
   ./target/release/variant run llm/tokenize_shard.var --jit
   taskset -c 0-15 ./target/release/variant run llm/train_stream_f32.var --jit
   taskset -c 0-15 ./target/release/variant run llm/probe_f32.var --jit
   ```

4. **Generate encyclopedia entries interactively (`stdin` or 4-topic showcase)**:
   ```bash
   ./target/release/variant run llm/generate_f32.var --jit < /dev/null
   printf "# Ocean\n\nAn ocean is" | ./target/release/variant run llm/generate_f32.var --jit
   ```
