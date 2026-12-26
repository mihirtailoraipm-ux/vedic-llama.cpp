# `vedic-llama.cpp` (`v1.0.0`)

> **An open-source, drop-in enhanced variant of `llama.cpp` applying mathematically rigorous Vedic arithmetic structures to compress LLMs for retail laptops and phones, accelerate local inference across every OS and every CPU/GPU vendor, heal silent hardware bit-flips in-flight, and emulate custom multiplier-free AI silicon with matching synthesizable SystemVerilog RTL.**

Built on upstream `ggml-org/llama.cpp` (`b13712`) with **100% backward compatibility** (`test-quantize-fns` and `test-gguf` pass unchanged) and zero runtime overhead when Vedic flags are off.

> **Plain-English Guides (ASD-STE100):**
> - **Math Explainer:** Read [docs/vedic-math-guide.md](docs/vedic-math-guide.md) for a step-by-step before-vs-after walkthrough with hand examples and 10-model benchmark tables.
> - **Launch & Reproduction Playbook:** See [docs/vedic-launch-guide.md](docs/vedic-launch-guide.md).
> - **10-Model (`3B → 70B`) Credibility & 24 GB Stress Report:** See [benchmarks/credibility-matrix-v1.0.md](benchmarks/credibility-matrix-v1.0.md).

---

## Universal OS & Hardware Coverage ("Local LLMs for the Masses")

Every Vedic format (`VQ2_H`, `VQ3_H`, `VTQ1_5_H`, `VQ2_S`, `KV_NQ4_H`, `KV_NQ2_H`) and graph op (`GGML_OP_VEDIC_FWHT`, `GGML_OP_VEDIC_SPARSE_AXPY`, `--vedic-self-spec`, `--abft`) runs natively across **Windows, Linux, macOS, Android, iOS, and SBCs**:

| Backend | Hardware Covered | `vedic-llama.cpp v1.0.0` Native Capabilities |
|---|---|---|
| **Universal CPU (`ggml-cpu`)** | Intel/AMD x86-64 (`AVX2`, `AVX-VNNI`, `SSSE3`), ARM64 (`I8MM`, `DOTPROD`, `NEON`), RISC-V, WASM | `4×4` & `4×1` register-blocked `VQ2_H`/`VQ3_H` GEMM/GEMV, SIMD `VTQ1_5_H`, `VQ2_S` sparse AXPY, and **zero-multiplier `VPSHUFB`/`TBL` 16-entry `VEDIC_LUT`** for older PCs & Raspberry Pi |
| **Universal Vulkan (`ggml-vulkan`)** | Intel Arc/Xe iGPU, AMD Radeon APU/dGPU, Qualcomm Adreno, ARM Mali, NVIDIA, Linux Mesa `lavapipe` | `197` validated SPIR-V shader variants covering all Vedic weight quants, `KV_NQ4_H`/`KV_NQ2_H` FlashAttention, `vedic_fwht`, and 8-warp `vq2_s` sparse AXPY |
| **NVIDIA CUDA & AMD ROCm (`ggml-cuda` / `ggml-hip`)** | NVIDIA GTX/RTX/Datacenter (`Pascal → Blackwell`) & AMD Radeon/Instinct (`RDNA2–4`, `CDNA`) | Shared `__dp4a` `mmvq` decode, dequant/convert, FlashAttention KV support, `vedic_fwht`, and 8-warp `vq2_s` sparse AXPY |
| **Apple Metal (`ggml-metal`)** | Apple Silicon M1–M4 Macs, iPhone & iPad | Coalesced zero-shift `uint16_t` `VQ2_H`/`VQ3_H`, native `VTQ1_5_H`, native `KV_NQ4_H`/`KV_NQ2_H` FlashAttention, `vedic_fwht`, and 8-warp `vq2_s` sparse AXPY |

---

## Plain-English Summary (What `v1.0.0` Gives You)

1. **Smaller, Faster Models for Everyday 8 GB / 16 GB / 24 GB Machines:**
   Packs weights into 16-element asymmetric *Nikhilam* `(scale, min)` 2-bit (`VQ2_H`, 2.625 bpw) and 3-bit (`VQ3_H`, 3.625 bpw) sub-blocks with weighted *Yāvadūnam* super-scale optimization, *Pūraṇāpūraṇābhyām* mean-offset refinement, and proportional super-weight layer protection (`--vedic-preset laptop-8gb`, `laptop-16gb`, `ultra-2bit`, `ternary-native`).
2. **3.76× to 7.11× Longer Context Without Running Out of RAM (`kv_nq4_h` / `kv_nq2_h`):**
   Compresses the attention KV cache to **4.25 bpw (`3.76×`)** or **2.25 bpw (`7.11×`)** using Hadamard smoothing + *Nikhilam* base-offset factoring — beating stock `Q4_0` KV attention SNR by **+6.72 dB**, with an automatic **`[Vedic KV Guard]`** that cures high-GQA QKV-bias models (`Qwen2.5-7B`: **`5.42` PPL** vs stock `q4_0` **`2493.2` PPL**!).
3. **Runtime Acceleration Without Extra Model RAM:**
   - **Skip-Zero FFN Memory Reads (`--vedic-sparse`):** Skips ~40% of near-zero post-SwiGLU columns in `ffn_down` (`VQ2_S`) across CPU, Metal, Vulkan, and CUDA (**1.76× isolated kernel speedup, 3.4× lower sparse PPL via super-weight protection**).
   - **Draft-Free Self-Speculative Decoding (`--vedic-self-spec` in `llama-completion` & `llama-server`):** Uses an upper-middle FFN-thinned view of the **same** loaded model with an 8-slot zero-rebuild child-scheduler cache (`0` extra VRAM, `0` graph reallocations, **100% lossless greedy verification**).
4. **Silent-Error Self-Healing (`--abft`) & Custom-Silicon Research Lab (`--vedic-mac`, `--vedic-rope`, `--vedic-sfu`, SystemVerilog RTL):**
   - Catches and heals silent floating-point bit-flips inside live GEMMs (**100% single-error repair, 0% false positives, `0.0000` PPL drift under 25% live fault injection**).
   - Emulates multiplier-free **Three-Anchor Binary Nikhilam `{1, 1.5, 2}` BF16/FP8 MACs** (**16.7× closer to exact FP16 than L-Mul**), **Pythagorean-Triple / Bhaskara I RoPE**, and **Padé-(3,3) SFUs** directly on real GGUF models — paired with **26,745/26,745 bit-exact synthesizable SystemVerilog RTL** (`tools/vedic-rtl-gen/`).

---

## Architecture & Mathematical Map

| Area | Vedic Principle | `vedic-llama.cpp v1.0.0` Implementation | Convergent Modern Literature |
|---|---|---|---|
| **Outlier Smoothing** | *Saṅkalana-Vyavakalanābhyām* (Add & Subtract) | `GGML_OP_VEDIC_FWHT` (0-mul Block-FWHT on CPU, Metal, Vulkan, CUDA/HIP) + `--vedic-rotate` (pre-norm fusion) & `--vedic-rotate-postnorm` (Parseval-exact universal post-norm) | QuaRot (Ashkboos et al., 2024), SpinQuant (Liu et al., 2024) |
| **KV Cache** | *Nikhilam* + *Ānurūpyeṇa* + *Vyaṣṭisamaṣṭiḥ* | `GGML_TYPE_KV_NQ4_H` (68B/128 = 4.25b) & `KV_NQ2_H` (36B/128 = 2.25b) + automatic high-GQA `attn_k.bias` `[Vedic KV Guard]` | KIVI (Liu et al., 2024), QJL |
| **Sub-3-Bit Quants** | *Nikhilam* Base-Offset + *Yāvadūnam* + *Pūraṇāpūraṇābhyām* | `VQ2_H` (84B/256 = 2.625b), `VQ3_H` (116B/256 = 3.625b), `VTQ1_5_H` (1.75b), `4×4` CPU GEMM, 0-mul `VEDIC_LUT`, native Metal/Vulkan/CUDA/HIP GPU kernels & presets | T-MAC (Wei et al., 2024), BitNet b1.58 (Ma et al., 2024), Yu et al. (2024) Super-Weights |
| **Activation Sparsity** | *Vilokanam* (Observation) | `llama-vedic-calibrate` quantile calibrator + `GGML_TYPE_VQ2_S` column-strip sparse `W_down` AXPY (CPU + 8-warp Metal/Vulkan/CUDA) | TEAL (Liu et al., 2024), Deja Vu |
| **Self-Speculation** | *Lopanasthāpanābhyām* (Elimination & Retention) | `--vedic-self-spec` in `llama-completion` & `llama-server` (`"vedic-self"`) with 8-slot child-scheduler graph cache | LayerSkip (Elhoushi et al., 2024), ShortGPT (Men et al., 2024) |
| **Fault Tolerance** | *Guṇitasamuccayaḥ* (Product of Sums = Sum of Products) | Higham-bounded ABFT GEMM checksum verifier + in-flight single-error localization & repair (`--abft`) | Huang & Abraham (1984) ABFT, Higham error analysis |
| **Silicon & RTL** | *Nikhilam `{1, 1.5, 2}`*, *Dvandvayoga*, *Baudhāyana* Triples, *Bījāṅka* | Bit-exact `--vedic-mac`, `--vedic-rope`, `--vedic-sfu` runtime emulators + matching SystemVerilog RTL (`tools/vedic-rtl-gen/`) | L-Mul (Luo & Sun, 2024), CORDIC/Weierstrass rotations |

---

## Build Instructions (All OSes & GPU Backends)

```bash
# macOS Apple Silicon (CPU + Metal GPU + OpenAI-compatible Server)
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_VEDIC=ON -DGGML_METAL=ON -DLLAMA_BUILD_SERVER=ON

# Linux / Windows / Android Universal GPU (Intel, AMD, Qualcomm, Mali, NVIDIA via Vulkan)
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_VEDIC=ON -DGGML_VULKAN=ON -DLLAMA_BUILD_SERVER=ON

# Linux / Windows NVIDIA CUDA (or -DGGML_HIP=ON for AMD ROCm)
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_VEDIC=ON -DGGML_CUDA=ON -DLLAMA_BUILD_SERVER=ON

# Build CLI tools, server, and verification suites
cmake --build build --config Release -j --target \
  llama-quantize llama-imatrix llama-vedic-calibrate llama-perplexity \
  llama-bench llama-completion llama-server \
  test-vedic-math test-vedic-quants test-vedic-ggml-op \
  test-vedic-e2e-m1 test-vedic-e2e-m2 \
  test-vedic-abft test-vedic-sim test-vedic-e2e-m3 \
  test-quantize-fns test-gguf
```

---

## Quick-Start Usage

### 1. Retail Laptop Compression Presets (`laptop-8gb`, `laptop-16gb`, `ultra-2bit`, `ternary-native`)

```bash
# Best quality: calibrate a quick imatrix, then quantize with a single preset flag
./build/bin/llama-imatrix -m model-f16.gguf -f calibration.txt -o imatrix.gguf -ngl 99
./build/bin/llama-quantize --imatrix imatrix.gguf --vedic-preset laptop-8gb  model-f16.gguf model-8gb.gguf
./build/bin/llama-quantize --imatrix imatrix.gguf --vedic-preset laptop-16gb model-f16.gguf model-16gb.gguf

# Universal post-norm Parseval sub-block Hadamard rotation (works on post-norm & QK-norm models too!)
./build/bin/llama-quantize --imatrix imatrix.gguf --vedic-rotate-postnorm --vedic-preset laptop-8gb \
    model-f16.gguf model-8gb-postnorm.gguf
```

### 2. 3.76×–7.11× Compressed Rotated KV Cache & Draft-Free Self-Speculative Serving

```bash
# Long-context CLI completion with 3.76x compressed KV cache (-fa on required for quantized V)
./build/bin/llama-completion -m model-8gb.gguf -ngl 99 -fa on -ctk kv_nq4_h -ctv kv_nq4_h -c 32768 \
    -p "Summarize the architecture of modern compilers:"

# Enable draft-free Lopanasthapanabhyam self-speculation in CLI or OpenAI-compatible HTTP server (0 extra VRAM)
./build/bin/llama-completion -m model-8gb.gguf -ngl 99 -fa on --vedic-self-spec -n 256 -p "Write binary search in C99:"
./build/bin/llama-server     -m model-8gb.gguf -ngl 99 -fa on -ctk kv_nq4_h -ctv kv_nq4_h --vedic-self-spec --port 8080
```

### 3. *Vilokanam* Sparse FFN, Live `--abft` Self-Healing & Custom-Silicon Emulation

```bash
# Calibrate Vilokanam post-SwiGLU sparsity thresholds (~9s) & pack ffn_down into column-strip VQ2_S
./build/bin/llama-vedic-calibrate -m model-f16.gguf -f calibration.txt -p 0.40 -o sparse_thresholds.txt
./build/bin/llama-quantize --imatrix imatrix.gguf --vedic-preset laptop-16gb \
    --vedic-sparse 0.40 --vedic-sparse-file sparse_thresholds.txt model-f16.gguf model-16gb-sparse.gguf

# Live ABFT silent-error healing under 25% deterministic bit-flip attack
./build/bin/llama-perplexity -m model.gguf -f wikitext.txt --abft correct --abft-inject-sdc 0.25

# Multiplier-free Three-Anchor Binary Nikhilam {1, 1.5, 2} BF16 silicon emulation
./build/bin/llama-perplexity -m model.gguf -f wikitext.txt \
    --vedic-mac nikhilam3_bf16 --vedic-rope triple --vedic-sfu pade
```

---

## Multi-Model Credibility Matrix (10 Open-Weight Models, `3B → 70B`, 7 Families)

Measured on **`Apple M4 Pro` (24.0 GiB unified RAM, 18.6 GiB Metal GPU cap)** on official `wikitext-2-raw` (`wiki.test.raw`, disjoint `wiki.train.raw` `imatrix`). Full tables and raw JSON live in [benchmarks/credibility-matrix-v1.0.md](benchmarks/credibility-matrix-v1.0.md) and [benchmarks/credibility-matrix-v1.0.json](benchmarks/credibility-matrix-v1.0.json).

### 1. Cross-Family Weight Compression & Apple Metal GPU Decode (`-ngl 99 -fa on`)

| Model Family | Stock `Q4_K_M` (GiB / PPL / `tg128`) | Stock `Q2_K` (GiB / PPL / `tg128`) | **Vedic `laptop-8gb`** (GiB / PPL / `tg128`) | **Vedic `laptop-16gb`** (GiB / PPL / `tg128`) | Metal Decode vs `Q2_K` (`l8` / `l16`) |
|---|---|---|---|---|---|
| **Llama-3.2-3B-Instruct** | 1.87 / 10.65 / 95.8 | 1.26 / 14.45 / 81.7 | **1.12 / 14.05 / 104.1** | **1.23 / 12.85 / 101.6** | **+27.5%** / **+24.4%** |
| **Gemma-3-4B-IT** (`d_head=256`) | 2.32 / 15.28 / 75.3 | 1.61 / 15.99 / 65.4 | 1.35 / 17.04 / **82.0** | **1.51 / 15.92 / 81.0** | **+25.4%** / **+23.8%** |
| **Qwen2.5-7B-Instruct** | 4.36 / 6.24 / 49.1 | 2.81 / 7.50 / 38.1 | **2.71 / 7.73 / 53.2** | **2.93 / 7.44 / 48.7** | **+39.5%** / **+27.9%** |
| **Llama-3.1-8B-Instruct** | 4.58 / 7.08 / 44.3 | 2.96 / 9.45 / 37.6 | **2.78 / 9.33 / 49.7** | **3.07 / 8.48 / 47.2** | **+32.3%** / **+25.6%** |
| **Qwen3-8B** (`QK-norm`) | 4.68 / 8.89 / 43.4 | 3.06 / 9.76 / 38.3 | 2.84 / 10.60 / **48.4** | **3.15 / 9.76 / 46.3** | **+26.4%** / **+20.9%** |
| **DeepSeek-R1-Distill-Qwen-7B** | 4.36 / 21.35 / 46.1 | 2.81 / 23.87 / 39.4 | 2.64 / 26.56 / **50.9** | 2.93 / 24.79 / **48.4** | **+29.1%** / **+22.7%** |
| **Mistral-7B-Instruct-v0.3** | 4.07 / 5.91 / 46.9 | 2.54 / 6.44 / 39.4 | 2.44 / 6.63 / **52.8** | **2.65 / 6.36 / 49.4** | **+33.8%** / **+25.3%** |
| **Qwen2.5-14B-Instruct** | 8.37 / 4.11 / 24.4 | 5.37 / 6.14 / 20.8 | 5.02 / 6.81 / **27.9** | **5.54 / 5.96 / 26.2** | **+33.9%** / **+25.9%** |
| **Qwen2.5-32B-Instruct** *(0-imat)* | 18.49 / **OOM** / **OOM** | 11.47 / 6.65 / 9.4 | 10.71 / 7.30 / **13.4** | **11.84 / 5.93 / 12.1** | **+42.8%** / **+29.6%** |

### 2. Long-Context KV Cache Quality (`-c 2048 --chunks 8 -ngl 99 -fa on`)
- **`Mistral-7B-v0.3`:** `f16` `4.90` → **`kv_nq4_h` `4.94` (`+0.04`, 3.76×)** → **`kv_nq2_h` `5.70` (`+0.80`, 7.11×)**.
- **`Llama-3.1-8B-Instruct`:** `f16` `5.88` → **`kv_nq4_h` `5.95` (`+0.07`, 3.76×)** → `kv_nq2_h` `9.34`.
- **`Qwen3-8B` (`QK-norm`):** `f16` `7.49` → **`kv_nq4_h` `7.57` (`+0.08`, 3.76×)**.
- **`Qwen2.5-7B-Instruct` (`GQA 7:1` + extreme `attn_k.bias`):** `f16` `5.37` | **stock `q4_0`: `2493.2` (collapse!)** | **`kv_nq4_h` (auto `[Vedic KV Guard]`): `5.42` (`+0.04`!)** | **`kv_nq2_h` (auto `[Vedic KV Guard]`): `5.67` (`+0.29`!)**.
- **`Gemma-3-4B-IT` (`d_head=256`):** `f16` `12.33` → **`kv_nq4_h` `12.67` (`+0.34`, 3.76×)**.

### 3. 24 GB Retail Mac "Impossible Fit" Stress Proofs
- **Tier 1 — `Qwen2.5-14B-Instruct @ 64k–128k` Context:** Stock `Q4_K_M + f16 KV @ 65,536` **crashed in `6.0s`**. Vedic `laptop-8gb + kv_nq4_h @ 65,536` ran in **`8.38 GiB` RSS (`0 MiB` swap)** with **exact 32k Needle-in-a-Haystack passkey recall (`VEDIC-32K-749281`)**; `kv_nq2_h @ 131,072` completed a full **128k context** in **`8.64 GiB` RSS (`0 MiB` swap)**.
- **Tier 2 — `Qwen2.5-32B-Instruct @ 16,384` Context:** Stock `Q4_K_M` (`18.49 GiB`) **crashed with `kIOGPUCommandBufferCallbackErrorOutOfMemory`**. Vedic `laptop-16gb` (`11.84 GiB`, **`5.93` PPL vs `Q2_K` `6.65`**, **`12.14 t/s`**) and `laptop-8gb` (`10.71 GiB`, **`13.38 t/s`, +42.8% vs `Q2_K`**) ran **100% on Metal GPU with `0 MiB` swap**.
- **Tier 3 — `Llama-3.3-70B-Instruct` (`141 GB` FP16):** Vedic `ternary-native` compressed 70.6B weights **9.4× to `15.06 GiB`**, running inside 24 GB RAM at `16.46 GiB` peak RSS with **`0 MiB` swap growth**.

### 4. Custom-Silicon Emulation, Live ABFT Self-Healing & SystemVerilog RTL (`Llama-3.2-3B` FP16)

| Mode | CLI Flags / Module | Result | Baseline / Reference |
|---|---|---|---|
| **Exact IEEE-754 FP16** | *(none)* | **`12.0846 ± 1.094` PPL** | Ground-truth reference |
| **Live ABFT Self-Healing (25% SDC)** | `--abft correct --abft-inject-sdc 0.25` | **`12.0846 ± 1.094` PPL (`Δ = 0.0000`)** | `0/1,000` FP, `1,000/1,000` repaired |
| **Three-Anchor Nikhilam-3 BF16 (0-mul)** | `--vedic-mac nikhilam3_bf16` | **`12.0823 ± 1.093` PPL (`\|Δ\| = 0.0023`)** | **16.7× closer to FP16 than L-Mul** (`12.0461`) |
| **Pythagorean-Triple / Bhaskara I RoPE & Padé SFU** | `--vedic-rope triple\|bhaskara --vedic-sfu pade` | **`12.0845 – 12.0847` PPL (`\|Δ\| = 0.0001`)** | Zero trig / `expf` lookup tables |
| **SystemVerilog `vedic_nikhilam3_bf16_mul`** | `tools/vedic-rtl-gen/vedic_nikhilam3_mac.sv` | **26,745 / 26,745 (`100.000%`) bit-exact** | Matches `libggml-base` IEEE-754 bits |
| **SystemVerilog `vedic_duplex_squarer`** | `tools/vedic-rtl-gen/vedic_duplex_squarer.sv` | **-52.1% to -56.2% AND gates** | 100% algebraically exact `x²` |
| **SystemVerilog `vedic_bijanka_checker`** | `tools/vedic-rtl-gen/vedic_bijanka_checker.sv` | **10,000 / 10,000 (`100%`) SDC caught, `0` FP** | Divider-free `mod 15` residue checker |

---

## Reproducing All Tests, Sanitizer Checks & Benchmarks

```bash
# Run CTest regression gate (all 10 C/C++ suites)
ctest --test-dir build --output-on-failure -R "^(test-vedic-|test-quantize-fns$|test-gguf$)"

# Run SystemVerilog RTL bit-equivalence suite (26,745 vectors + Verilator/Yosys if installed)
python3 tests/test-rtl-equivalence.py

# Run full Milestone 1-3 micro & E2E benchmark report
python3 benchmarks/vedic-bench.py --milestone all --markdown benchmarks/report-v1.md --json benchmarks/report-v1.json
```

---

## Upstream Contribution Strategy (`ggml-org/llama.cpp`)

1. **PR #1 — `GGML_OP_VEDIC_FWHT`:** Standalone zero-dependency Block-FWHT op (CPU, Metal, Vulkan, CUDA/HIP) useful for QuaRot, SpinQuant, and NVFP4.
2. **PR #2 — `KV_NQ4_H` / `KV_NQ2_H` Rotated KV Cache + High-GQA Bias Guard:** Drop-in `-ctk kv_nq4_h` / `kv_nq2_h` KV cache quantization with +6.72 dB outlier SNR over `Q4_0`.
3. **PR #3 — Optional `--abft` GEMM Fault Detection & Self-Healing:** Zero-overhead-when-off ABFT verification and single-error repair for fleet serving and fine-tuning.
4. **Community Fork (`vedic-llama.cpp`):** Full `VQ2_H`/`VQ3_H`/`VTQ1_5_H`/`VQ2_S` suite, retail laptop presets, *Vilokanam* sparse FFN, `--vedic-self-spec` CLI/server engine, custom-silicon emulators, and `tools/vedic-rtl-gen/` SystemVerilog RTL library.

---

## License

MIT License — matching upstream `ggml-org/llama.cpp`.
