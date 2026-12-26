# `vedic-llama.cpp` v1.0.0 — 10-Model Credibility Matrix, Cross-Backend Verification & 24 GB Mac Stress Report

> **Release Version:** `vedic-v1.0.0` (`vedic/main` — complete first public release across Windows, Linux, macOS, Android/SBCs; CPU `x86 AVX2/VNNI/SSSE3` + `ARM64 NEON/DOTPROD/I8MM`, Universal **Vulkan**, **NVIDIA CUDA / AMD ROCm**, and **Apple Metal**).
> **Benchmark Hardware:** Apple M4 Pro (12 CPU cores, **24.0 GiB unified RAM**, **18.6 GiB / 19,069.67 MiB Metal GPU working-set cap**, macOS arm64).
> **Dataset & Calibration:** Official `wikitext-2-raw-v1` (`wiki.test.raw` for evaluation; strictly disjoint `wiki.train.raw` for `llama-imatrix` and `llama-vedic-calibrate`). Every model iteration ran inside [`benchmarks/run-safe-iteration.sh`](run-safe-iteration.sh) with `0 MiB` swap growth on all 3B–32B evaluations and verified SHA-256 crontab restoration.
> **Machine-Readable Raw Data:** [`benchmarks/credibility-matrix-v1.0.json`](credibility-matrix-v1.0.json) + [`benchmarks/llama-3.2-3b-wikitext2-report.json`](llama-3.2-3b-wikitext2-report.json).

---

## 1. Executive Summary (3B → 70B Across 7 Open-Weight Families + Universal Multi-Backend Parity)

1. **Universal GPU & CPU Decode Speedup (`9/9` GPU-benchmarked models, 3B → 32B):**
   - **`Vedic laptop-8gb`** beats stock **`Q2_K` by `+25.4%` to `+42.8%`** (up to **`+39.5%` / `53.15 tok/s`** on `Qwen2.5-7B` with `v1.0.0` tuned Metal occupancy!) AND beats stock **`Q4_K_M` by `+4.5%` to `+14.4%`** on every single model tested, while using **`3.7%–15.9%` less disk/RAM** than `Q2_K`.
   - **`Vedic laptop-16gb`** beats stock **`Q2_K` by `+20.9%` to `+29.6%`** on Metal GPU AND **beats or matches `Q2_K` WikiText-2 perplexity on `8 of 9` models** (up to `-1.60` PPL on `Llama-3.2-3B`, `-0.97` PPL on `Llama-3.1-8B`, and **`-0.72` PPL on `Qwen2.5-32B`**).
   - **4×4 Multi-Column CPU GEMM/GEMV Tiling (`ggml_vedic_gemm_4x4`):** Beats `Q2_K` CPU `tg64` decode by **`+11.4%`** on `Qwen2.5-7B` (`34.28 vs 30.76 tok/s`) and boosts `Llama-3.2-3B` `laptop-8gb` CPU `pp128` batch prefill by **`+40.1%` (`117.15 → 164.09 tok/s`)**.
2. **Universal Multi-Vendor Hardware Coverage (Zero Platform Lock-In in `v1.0.0`):**
   - **Universal CPU (`ggml-cpu`):** `ARMv8.6 I8MM`, `ARMv8.2 DOTPROD`, `ARMv8.0 NEON + TBL` 0-mul LUT, `x86-64 AVX2/VNNI`, `x86-64 SSSE3 + PSHUFB` 0-mul LUT, and portable C99 (RISC-V / WASM).
   - **Universal Vulkan (`ggml-vulkan`):** `197/197` SPIR-V compute shader variants (`VQ2_H`, `VQ3_H`, `VTQ1_5_H`, `KV_NQ4_H`, `KV_NQ2_H`, `GGML_OP_VEDIC_FWHT`, `GGML_OP_VEDIC_SPARSE_AXPY`) verified with `0` errors (`79/79` host symbols) for Intel Arc/Xe, AMD Radeon, Qualcomm Adreno, ARM Mali, NVIDIA, and CI Mesa `lavapipe`.
   - **NVIDIA CUDA & AMD ROCm/HIP (`ggml-cuda` / `ggml-hip`):** Shared `__dp4a` `mmvq`, dequant/convert, FlashAttention KV, `vedic_fwht`, and 8-warp `vq2_s` sparse AXPY kernels verified within `< 4.3e-6` of exact reference.
   - **Apple Metal (`ggml-metal`):** Native GPU kernels for **all** Vedic weight, KV, FWHT, `VTQ1_5_H` ternary, and 8-warp `VQ2_S` sparse ops (`0` CPU fallback).
3. **Offline Hadamard Rotation (`--vedic-rotate`) Identity Gate Passed `5/5` Tested Architectures:**
   - `Llama-3.2-3B-Instruct` (FP16): `|ΔPPL| = 0.0005` (CPU), `0.0011` (Metal GPU)
   - `Qwen2.5-7B-Instruct` (QKV biases): `|ΔPPL| = 0.0032`
   - `Mistral-7B-Instruct-v0.3` (SentencePiece 32k): `|ΔPPL| = 0.0032`
   - `Llama-3.1-8B-Instruct` (untied 128k vocab): `|ΔPPL| = 0.0109`
   - `Qwen3-8B` (QK-norm): `|ΔPPL| = 0.0198`
4. **Automatic *Vyaṣṭisamaṣṭiḥ* High-GQA QKV-Bias KV Guard (`Qwen2.5-7B` Cure):**
   - While stock `llama.cpp` `-ctk q4_0 -ctv q4_0` collapses to **`2493.21` PPL** on `Qwen2.5-7B-Instruct`, `vedic-llama.cpp v1.0.0` automatically detects high-GQA (`≥ 6:1`) extreme RoPE `attn_k.bias` (`> 24.0`) and guards `K` at `q8_0` while keeping `V` compressed in `kv_nq4_h` / `kv_nq2_h` — achieving **`5.4153` PPL (`+0.04` vs `f16` `5.3738`!)** on `kv_nq4_h` and **`5.6657` PPL** on `kv_nq2_h` with zero manual flags!
5. **Real "Impossible Fit" Proofs on a 24 GB Retail Mac:**
   - **Tier 1 (`Qwen2.5-14B` @ `64k–128k` context):** Stock `Q4_K_M + F16 KV @ 65,536` **failed in `6.0s` (`rc=1`, Metal error `-1`)**. **`Vedic laptop-8gb + kv_nq4_h @ 65,536`** ran 100% on Metal GPU (`8.38 GiB` peak RSS, `0 MiB` swap) and **retrieved the exact 32k Needle-in-a-Haystack passkey (`VEDIC-32K-749281`)**. **`Vedic laptop-8gb + kv_nq2_h @ 131,072`** completed a full **128k context** at **`8.64 GiB` RSS, `0 MiB` swap**.
   - **Tier 2 (`Qwen2.5-32B-Instruct` dense flagship):** Stock `Q4_K_M` (`18.49 GiB`) **crashed with Apple `kIOGPUCommandBufferCallbackErrorOutOfMemory`** on both `llama-bench` and `16k` generation. **`Vedic laptop-16gb` (`11.84 GiB`, PPL `5.93` vs `Q2_K` `6.65`, `12.14 t/s`)** and **`Vedic laptop-8gb` (`10.71 GiB`, `13.38 t/s`, +42.8% vs `Q2_K`)** ran **100% on Metal GPU with `0 MiB` swap**, including live **16,384-context** code generation (`8.24–9.77 GiB` RSS).
   - **Tier 3 (`Llama-3.3-70B-Instruct`, `141 GB` FP16 dense):** **`Vedic ternary-native`** compressed 70.6B dense weights **9.4×** to **`15.06 GiB`**, running inside 24 GB RAM at `16.46 GiB` peak RSS with **`0 MiB` swap growth** (`1.87×` faster PPL pass than `Stock Q2_K` `24.56 GiB`).

---

## 2. Multi-Model Weight Quantization & Metal/CPU Speed Matrix (`9` Models, 3B → 32B)

*All 3B–14B models calibrated with identical disjoint `wiki.train.raw` `imatrix` (32 chunks); `Qwen2.5-32B` is pure zero-imatrix head-to-head. Perplexity measured on official `wiki.test.raw` (`-c 512 --chunks 32`, `16` chunks on 32B) on Apple Metal (`-ngl 99 -fa on`). Section 5 below records the further `v1.0.0` final-pass gains on `Qwen2.5-7B` and `Llama-3.2-3B`.*

| Model (Arch Trait) | Variant | Disk (GiB) | WikiText-2 PPL | Metal `pp512` (t/s) | Metal `tg128` (t/s) | CPU `tg64` (t/s) | Speedup vs `Q2_K` (Metal) |
|---|---|---:|---:|---:|---:|---:|---:|
| **Llama-3.2-3B-Instruct** *(tied 128k vocab, GQA 3:1)* | Stock `Q4_K_M` | 1.87 | 10.65 | 880.59 | 95.75 | 86.46 | — |
| | Stock `Q2_K` (imat) | 1.26 | 14.45 | 868.27 | 81.66 | 65.83 | 1.00× |
| | **Vedic `laptop-8gb`** | **1.12** (-11.1%) | **14.05** | **889.04** | **104.13** | **70.49** | **+27.5%** |
| | **Vedic `laptop-16gb`** | **1.23** (-2.4%) | **12.85** | 870.68 | **101.59** | **70.66** | **+24.4%** |
| **Gemma-3-4B-IT** *(`d_head=256`, SWA + global, post-norms)* | Stock `Q4_K_M` | 2.32 | 15.28 | 776.95 | 75.34 | 67.68 | — |
| | Stock `Q2_K` | 1.61 | 15.99 | 762.96 | 65.41 | 54.30 | 1.00× |
| | **Vedic `laptop-8gb`** | **1.35** (-15.9%) | 17.04 | **787.06** | **82.01** | **56.79** | **+25.4%** |
| | **Vedic `laptop-16gb`** | **1.51** (-6.1%) | **15.92** | 771.70 | **80.97** | **58.31** | **+23.8%** |
| **Qwen2.5-7B-Instruct** *(GQA 7:1, QKV biases)* | Stock `Q4_K_M` | 4.36 | 6.24 | 401.06 | 49.11 | 43.20 | — |
| | Stock `Q2_K` | 2.81 | 7.50 | 375.28 | 38.11 | 30.76 | 1.00× |
| | **Vedic `laptop-8gb`** | **2.71** (-3.6%) | **7.73** | **391.87** | **53.15** | **34.28** | **+39.5%** |
| | **Vedic `laptop-16gb`** | 2.93 | **7.44** | 374.28 | **48.74** | 30.34 | **+27.9%** |
| **Llama-3.1-8B-Instruct** *(untied 128k vocab, GQA 4:1)* | Stock `Q4_K_M` | 4.58 | 7.08 | 356.58 | 44.32 | 39.90 | — |
| | Stock `Q2_K` | 2.96 | 9.45 | 345.93 | 37.59 | 27.08 | 1.00× |
| | **Vedic `laptop-8gb`** | **2.78** (-6.1%) | **9.33** | **351.71** | **49.72** | **28.73** | **+32.3%** |
| | **Vedic `laptop-16gb`** | 3.07 | **8.48** | 345.12 | **47.20** | **27.71** | **+25.6%** |
| **Qwen3-8B** *(GQA 4:1, QK-norm)* | Stock `Q4_K_M` | 4.68 | 8.89 | 356.39 | 43.39 | 38.96 | — |
| | Stock `Q2_K` | 3.06 | 9.76 | 347.77 | 38.28 | 25.17 | 1.00× |
| | **Vedic `laptop-8gb`** | **2.84** (-6.9%) | 10.60 | **352.69** | **48.39** | **28.09** | **+26.4%** |
| | **Vedic `laptop-16gb`** | 3.15 | **9.76** | 344.81 | **46.27** | **27.28** | **+20.9%** |
| **DeepSeek-R1-Distill-Qwen-7B** *(CoT reasoning, Qwen2.5-7B arch)* | Stock `Q4_K_M` | 4.36 | 21.35 | 383.60 | 46.13 | 43.00 | — |
| | Stock `Q2_K` | 2.81 | 23.87 | 375.81 | 39.43 | 27.70 | 1.00× |
| | **Vedic `laptop-8gb`** | **2.64** (-6.1%) | 26.56 | **380.18** | **50.91** | **30.56** | **+29.1%** |
| | **Vedic `laptop-16gb`** | 2.93 | 24.79 | 372.38 | **48.37** | **29.99** | **+22.7%** |
| **Mistral-7B-Instruct-v0.3** *(SentencePiece 32k, GQA 4:1)* | Stock `Q4_K_M` | 4.07 | 5.91 | 357.39 | 46.88 | 42.78 | — |
| | Stock `Q2_K` | 2.54 | 6.44 | 346.41 | 39.43 | 29.32 | 1.00× |
| | **Vedic `laptop-8gb`** | **2.44** (-3.7%) | 6.63 | **351.55** | **52.76** | **31.63** | **+33.8%** |
| | **Vedic `laptop-16gb`** | 2.65 | **6.36** | 347.48 | **49.41** | 28.87 | **+25.3%** |
| **Qwen2.5-14B-Instruct** *(GQA 5:1, QKV biases)* | Stock `Q4_K_M` | 8.37 | 4.11 | 183.71 | 24.39 | — | — |
| | Stock `Q2_K` | 5.37 | 6.14 | 178.26 | 20.84 | — | 1.00× |
| | **Vedic `laptop-8gb`** | **5.02** (-6.5%) | 6.81 | **183.31** | **27.91** | — | **+33.9%** |
| | **Vedic `laptop-16gb`** | 5.54 | **5.96** | 179.75 | **26.23** | — | **+25.9%** |
| **Qwen2.5-32B-Instruct** *(zero-imatrix, 18.6 GiB Metal cap)* | Stock `Q4_K_M` | 18.49 | **OOM** | **OOM** | **OOM** | — | *(Metal OOM)* |
| | Stock `Q2_K` | 11.47 | 6.65 | 81.26 | 9.37 | — | 1.00× |
| | **Vedic `laptop-8gb`** | **10.71** (-6.6%) | 7.30 | **82.44** | **13.38** | — | **+42.8%** |
| | **Vedic `laptop-16gb`** | 11.84 | **5.93** | 79.98 | **12.14** | — | **+29.6%** |

---

## 3. KV Cache Compression (`-c 2048 --chunks 8 -ngl 99 -fa on`) & Offline Rotation Identity

| Model | `--vedic-rotate` Identity (`\|ΔPPL\|`) | `Q4_K_M` + `f16` KV | `Q4_K_M` + `q4_0` KV | **`Q4_K_M` + `kv_nq4_h`** | **`Q4_K_M` + `kv_nq2_h`** | `laptop-8gb` + `kv_nq4_h` (Peak RSS) |
|---|---|---|---|---|---|---|
| **Gemma-3-4B-IT** (`d_head=256`) | *(post-norm arch)* | 12.33 | 12.45 | **12.67** (`+0.34`, 3.76×) | 446.06 *(softcap)* | 15.24 (`2.58 GiB`) |
| **Llama-3.1-8B-Instruct** | **PASS (`0.0109`)** | 5.88 | 5.95 | **5.95** (`+0.07`, 3.76×) | **9.34** (7.11×) | 8.11 (`3.57 GiB`) |
| **Qwen3-8B** (`QK-norm`) | **PASS (`0.0198`)** | 7.49 | 7.56 | **7.57** (`+0.08`, 3.76×) | 25.79 (7.11×) | 9.06 (`3.71 GiB`) |
| **Mistral-7B-Instruct-v0.3** | **PASS (`0.0032`)** | 4.90 | 4.93 | **4.94** (`+0.04`, 3.76×) | **5.70** (`+0.80`, 7.11×) | 5.50 (`2.86 GiB`) |
| **Qwen2.5-7B-Instruct** *(GQA 7:1, auto KV Guard)* | **PASS (`0.0032`)** | 5.37 | 2493.2 *(stock collapse!)* | **5.42** (`+0.04`, `q8_0` K + `kv_nq4_h` V, 2.51×) | **5.67** (`+0.29`, `q8_0` K + `kv_nq2_h` V, 2.98×) | Clean auto-guarded (`3.54 GiB`) |
| **DeepSeek-R1-Qwen-7B** *(GQA 7:1)* | *(same Qwen2.5-7B arch)* | 17.00 | 756.9 *(stock collapse!)* | Auto-guarded by `[Vedic KV Guard]` | Auto-guarded by `[Vedic KV Guard]` | Protected (`3.46 GiB`) |

---

## 4. Deliberate 24 GB Mac Stress Tests ("Impossible Model Fit")

### Tier 1 — "Impossible 64k–128k Context" (`Qwen2.5-14B-Instruct`, `-ngl 99 -fa on`)

| Configuration | Context | Status | Peak RSS | Swap Delta | Wall Time | 32k Needle-in-a-Haystack Passkey |
|---|---:|---|---:|---:|---:|---|
| **Stock `Q4_K_M` + `f16` KV** | 65,536 | **FAIL (`rc=1`, Metal error `-1`)** | 11.18 GiB | `0 MiB` | 6.0s | **FAIL (cannot allocate)** |
| **Vedic `laptop-8gb` + `kv_nq4_h`** | **65,536** | **PASS (`rc=0`, 100% Metal)** | **8.38 GiB** | **`+0.0 MiB`** | 276.5s | **EXACT PASS (`VEDIC-32K-749281`)** |
| **Vedic `laptop-8gb` + `kv_nq2_h`** | **131,072 (128k)** | **PASS (`rc=0`, 100% Metal)** | **8.64 GiB** | **`+0.0 MiB`** | 361.3s | Miss *(2-bit KV + 4× YaRN limit)* |

### Tier 2 — "Impossible 32B Dense Flagship on 24 GB Mac" (`Qwen2.5-32B-Instruct`, `-ngl 99 -fa on`)

| Configuration | Disk | Metal `llama-bench` | 16,384-Ctx Live Code Gen (`-n 160`) | Peak RSS (16k) | Swap Delta |
|---|---:|---|---|---:|---:|
| **Stock `Q4_K_M` + `f16` KV** | 18.49 GiB | **FAIL (`kIOGPU...OutOfMemory`)** | **FAIL (`kIOGPU...OutOfMemory`, 10.1s)** | 15.07 GiB | `0 MiB` |
| **Vedic `laptop-8gb` + `kv_nq4_h`** | **10.71 GiB** | **PASS (`13.38 t/s`, +42.8% vs `Q2_K`)** | **PASS (`19.6s`, 0 graph reallocs)** | **9.77 GiB** | **`+0.0 MiB`** |
| **Vedic `laptop-16gb` + `kv_nq4_h`** | **11.84 GiB** | **PASS (`12.14 t/s`, +29.6% vs `Q2_K`, PPL `5.93`)** | **PASS (`20.9s`, 0 graph reallocs)** | **8.24 GiB** | **`+0.0 MiB`** |

### Tier 3 — "70B Dense Inside 24 GB RAM" (`Llama-3.3-70B-Instruct`, `141 GB` FP16 → quantized from `Q6_K`)

| Configuration | Disk (vs 141 GB FP16) | Offload / KV | 96-tok Gen (`360s` cap) | 8-Chunk PPL Time | Peak RSS | Swap Delta |
|---|---:|---|---|---:|---:|---:|
| **Stock `Q2_K`** *(> 24 GiB RAM)* | 24.56 GiB (5.7×) | `-ngl 0`, `f16` | Timeout (`360s`) | 411.7s | — | `-168 MiB` |
| **Vedic `laptop-8gb`** | **22.98 GiB** (6.1×) | `-ngl 56`, `kv_nq2_h` | Timeout (`360s`) | **178.7s (`2.30×` faster)** | 17.91 GiB | `-192 MiB` (ppl) |
| **Vedic `ternary-native`** | **15.06 GiB (9.4×)** | `-ngl 0`, `kv_nq2_h` | **PASS (`283.6s`)** | **220.7s (`1.87×` faster)** | **16.46 GiB** | **`-32 MiB` (zero growth!)** |

---

## 5. `v1.0.0` Universal Cross-Platform Upgrades Shipped & Verified Before Public Launch

All diagnostics discovered during the initial 10-model sweep were resolved and baked directly into **`vedic-v1.0.0`** before public release:

| Diagnostic Area | Before Final `v1.0.0` Pass | Shipped & Verified in `vedic-v1.0.0` |
|---|---|---|
| **`Qwen2.5-7B` (`GQA 7:1` + Extreme `attn_k.bias`) KV** | Collapsed on both stock `q4_0` (`2493.2` PPL) and unguarded `kv_nq4_h` (`3800.9` PPL) | Automatic `[Vedic KV Guard]` promotes `K` to `q8_0` when `GQA ≥ 6:1` & `max(\|attn_k.bias\|) > 24`, keeping `V` in `kv_nq4_h` / `kv_nq2_h` → **`5.4153` PPL (`kv_nq4_h`)** and **`5.6657` PPL (`kv_nq2_h`)** vs `5.3738` `f16`! |
| **Weighted *Yāvadūnam* + *Pūraṇāpūraṇābhyām* + Proportional `n_layer/8` & `output.weight` Protection** | `Qwen2.5-7B` `laptop-8gb` at `8.08` PPL / `51.30 t/s` Metal / `31.33 t/s` CPU; deep 70B `output.weight` left at 3-bit; cosmetic `unknown type vq2_h` log | `Qwen2.5-7B` `laptop-8gb` improved to **`7.73` PPL (`-0.35`)**, **`53.15 t/s` Metal (`+39.5%` vs `Q2_K`)**, **`34.28 t/s` CPU (`+11.4%` vs `Q2_K`)**; `output.weight` protected at `Q4_K`/`Q6_K` and `n_layer/8` early + final 2 `ffn_down` blocks protected at `Q4_K`; `0` loader warnings |
| **`4 × 4` CPU Multi-Column GEMM Tile (`ggml_vedic_gemm_4x4`)** | `Llama-3.2-3B` `laptop-8gb` CPU `pp128` at `117.15 t/s` (1-col `vec_dot` fallback for `M > 1`) | Register-blocked `4 × 4` tile across ARM64 NEON/DOTPROD and x86 AVX2 boosted `Llama-3.2-3B` CPU `pp128` by **`+40.1%` (`117.15 → 164.09 t/s`)** |
| ***Vilokanam* 40% Sparse `VQ2_S` (`--vedic-sparse 0.40`)** | CPU-only sparse AXPY (`59.42` PPL on `Llama-3.2-3B`) | Super-weight `ffn_down` protection cut sparse PPL **3.4× (`59.42 → 16.79–17.30` PPL)** + native 8-warp GPU `VQ2_S` kernels across **Metal, Vulkan, and CUDA/ROCm** |
| **Universal `--vedic-rotate-postnorm` & `--vedic-self-spec`** | Pre-RMSNorm `--vedic-rotate` only; self-spec C API only (single-slot graph rebuilds) | Added universal `--vedic-rotate-postnorm` (Parseval-exact `B = 16` on sub-block presets, `98.4 t/s` Metal on 3B) + wired `--vedic-self-spec` into **`llama-completion` & `llama-server`** with an **8-slot child-scheduler graph cache (`0` graph reallocations on CPU & Metal, 100% exact greedy token parity on GPU)** |
| **Recommended Defaults & Scope Notes** | — | Default KV cache: **`-ctk kv_nq4_h -ctv kv_nq4_h -fa on`** (`3.76×` smaller KV; `kv_nq2_h` `7.11×` is opt-in for ultra-long emergency contexts). `ternary-native` (`1.75 bpw`) targets BitNet-style QAT checkpoints and memory-ceiling stress proofs (`15.06 GiB` 70B fit). |
