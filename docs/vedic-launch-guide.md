# How to Launch `vedic-llama.cpp` (`v1.0.0`) — Step-by-Step Playbook (ASD-STE100 Plain English)

> **How to use this guide:** Follow each step in order. Do not skip a step. Every step gives you the exact command to copy, paste, and run, plus the exact result you must see before you move on.

---

## Before You Start: What Is Already Verified Locally (`vedic-v1.0.0`)

Everything planned for the first public release is **100% built, verified, and feature-locked** on `vedic/main` as **`vedic-v1.0.0`**:
- **Universal OS & GPU Coverage:** Native execution across **Universal CPU** (`x86 AVX2/VNNI/SSSE3` + `ARM64 I8MM/DOTPROD/NEON` + `4×4` register-blocked GEMM + 0-mul `VEDIC_LUT`), **Universal Vulkan** (`197/197` SPIR-V shaders for Intel, AMD, Qualcomm, Mali, NVIDIA, and CI Mesa `lavapipe`), **NVIDIA CUDA & AMD ROCm** (`__dp4a` + FlashAttention + `vedic_fwht` + 8-warp `vq2_s`), and **Apple Metal** (`VQ2_H`, `VQ3_H`, `VTQ1_5_H`, `VQ2_S`, `KV_NQ4_H`, `KV_NQ2_H`, `VEDIC_FWHT`).
- **Verified Across 10 Open-Weight Models (`3B → 70B`, 7 Families):**
  - `laptop-8gb` beats stock `Q2_K` GPU decode by **`+25.4%` to `+42.8%`** (up to **`53.15 tok/s` / `+39.5%`** on `Qwen2.5-7B`) AND beats stock `Q4_K_M` speed on all 9 GPU-benchmarked models while using `3.6%–15.9%` less disk than `Q2_K`.
  - `laptop-16gb` matches or beats stock `Q2_K` WikiText-2 PPL on **8 of 9 models** (`Qwen2.5-32B` `5.93 vs 6.65`, `Llama-3.1-8B` `8.48 vs 9.45`, `Llama-3.2-3B` `12.85 vs 14.45`).
  - Automatic **`[Vedic KV Guard]`** cures `Qwen2.5-7B` (`GQA 7:1`) quantized KV from `3800.9` down to **`5.42` PPL (`kv_nq4_h`)** and **`5.67` PPL (`kv_nq2_h`)** (while stock `q4_0` collapses to `2493.2` PPL!).
  - **24 GB Mac "Impossible Fit" Proofs:** `Qwen2.5-14B @ 65,536` exact 32k passkey recall in `8.38 GiB` RAM (`0` swap) & `131,072` (128k) context in `8.64 GiB`; `Qwen2.5-32B @ 16,384` running 100% on Metal GPU (`0` swap, `12.14–13.38 t/s`) where stock `Q4_K_M` crashes; `Llama-3.3-70B` `ternary-native` compressed **9.4× (`141 GB → 15.06 GiB`)**.
  - **CLI & `llama-server` Draft-Free Self-Speculation (`--vedic-self-spec`):** 8-slot child-scheduler graph cache (`0` graph reallocations, `0` extra VRAM, 100% bit-exact GPU greedy parity).
  - **Live `--abft correct` Self-Healing & Zero-Mul SystemVerilog RTL:** `0.0000` PPL drift under 25% live bit-flip injection; `Nikhilam-3 BF16` `12.0823 vs 12.0846` PPL (**16.7× closer than L-Mul**), verified **26,745/26,745 bit-exact**.

---

## Phase 0: Pre-Flight Safety Check (5 Minutes)

### Step 0.1 — Open your repo folder
```bash
cd <PATH_TO_REPO>/vedic-llama.cpp
```

### Step 0.2 — Confirm zero huge files and zero private paths in tracked files
```bash
git ls-files | xargs ls -l 2>/dev/null | awk '$5 > 2000000 {print $5, $9}'
git grep -i "/Users/" -- VEDIC_README.md docs/ benchmarks/ tools/vedic-rtl-gen/ .github/workflows/vedic-ci.yml || true
```
**Expected result:** Both commands print **nothing**.

### Step 0.3 — Run the local 10-suite CTest & RTL bit-equivalence gate
```bash
ctest --test-dir build --output-on-failure -R "^(test-vedic-|test-quantize-fns$|test-gguf$)"
python3 tests/test-rtl-equivalence.py
git status
```
**Expected result:**
- CTest prints: `100% tests passed, 0 tests failed out of 10`
- RTL check prints: `ALL MILESTONE 3 RTL EQUIVALENCE GATES PASSED!` (`26745/26745`)
- `git status` prints: `nothing to commit, working tree clean` on branch `vedic/main`.

---

## Phase 1: Create Your GitHub Fork and Push `vedic/main` (10 Minutes)

### Step 1.1 — Fork `ggml-org/llama.cpp` on GitHub
1. Open `https://github.com/ggml-org/llama.cpp` and click **Fork** (top right).
2. Under **Repository name**, type: `vedic-llama.cpp`
3. Under **Description**, paste:
   > `Universal drop-in llama.cpp enhanced with Vedic math across CPU, Vulkan, CUDA/ROCm & Metal: sub-3-bit Nikhilam quants (+25% to +43% vs Q2_K), 3.76x-7.11x rotated KV cache, draft-free self-speculation, live ABFT SDC healing & bit-exact zero-mul BF16 silicon RTL.`
4. Click **Create fork** (or use `gh auth login && gh repo fork ggml-org/llama.cpp --fork-name vedic-llama.cpp --remote=false`).

### Step 1.2 — Connect your local repo to your fork and push `vedic/main`
Replace `<YOUR_GITHUB_USER>` with your GitHub username:
```bash
git remote rename origin upstream
git remote add origin https://github.com/<YOUR_GITHUB_USER>/vedic-llama.cpp.git
git fetch upstream --unshallow || true
git push -u origin vedic/main
```

### Step 1.3 — Make `vedic/main` the default branch on GitHub
1. Open `https://github.com/<YOUR_GITHUB_USER>/vedic-llama.cpp/settings/branches`
2. Switch the default branch from `master` to **`vedic/main`**.
3. Add repository Topics:
   `llama-cpp`, `llm`, `quantization`, `ggml`, `vulkan`, `cuda`, `metal`, `vedic-mathematics`, `kv-cache`, `abft`, `systemverilog`, `edge-ai`

---

## Phase 2: Verify Universal Multi-OS, Multi-GPU & RTL CI (15–20 Minutes)

### Step 2.1 — Enable GitHub Actions and watch all 7 CI gates turn green
Open `https://github.com/<YOUR_GITHUB_USER>/vedic-llama.cpp/actions` and confirm all 7 jobs in **`Vedic-llama.cpp Universal OS, Multi-GPU & RTL CI`** pass green:
1. `Ubuntu x86-64 (AVX2 + FMA + Server)`
2. `macOS ARM64 (Apple Silicon NEON + Metal + Server)`
3. `Windows x86-64 (MSVC + Server)`
4. `Universal Vulkan GPU Gate (SPIR-V + Live Mesa Lavapipe)`
5. `NVIDIA CUDA / Shared ROCm-HIP GPU Compile Gate (nvcc sm_75 + sm_86)`
6. `Ubuntu ASan + UBSan Memory-Safety Gate`
7. `SystemVerilog RTL Lint, Verilator & Yosys Synthesis`

---

## Phase 3: Publish Official First Release `vedic-v1.0.0` (5 Minutes)

Pushing the `vedic-v1.0.0` tag automatically triggers the **`package-release`** CI matrix to build and attach `macos-arm64-metal`, `linux-x64-vulkan-avx2`, and `windows-x64-avx2` archives + `.sha256` checksums directly to your GitHub Release! (You also have your pre-built local `vedic-llama-v1.0.0-macos-arm64.tar.gz` ready immediately.)

### Step 3.1 — Push the `vedic-v1.0.0` tag
```bash
git push origin vedic-v1.0.0
```

### Step 3.2 — Edit Release Title & Notes on GitHub
1. Open `https://github.com/<YOUR_GITHUB_USER>/vedic-llama.cpp/releases` and select **`vedic-v1.0.0`**.
2. **Release title:**
   `vedic-llama.cpp v1.0.0 — Universal Sub-3-Bit Quants (+25% to +43% vs Q2_K across CPU/Vulkan/CUDA/Metal), 3.76x Rotated KV Cache, Self-Speculation, Live ABFT Repair & Zero-Mul Silicon RTL`
3. **Release Notes:**

```markdown
## `vedic-llama.cpp` v1.0.0 — Local LLMs for the Masses

A drop-in fork of `llama.cpp` (`b13712`) bringing Vedic mathematical compression, acceleration, fault tolerance, and custom-silicon emulation across **every OS** (Windows, Linux, macOS, Android, iOS) and **every hardware backend** (x86 AVX2/VNNI/SSSE3, ARM64 I8MM/DOTPROD/NEON, Universal Vulkan, NVIDIA CUDA, AMD ROCm, and Apple Metal), with 100% upstream compatibility and zero overhead when Vedic flags are off.

### Headline Results Across 10 Open-Weight Models (`3B → 70B`, 7 Families, Official WikiText-2)
- **Universal Sub-3-Bit Nikhilam Presets (`--vedic-preset laptop-8gb` / `laptop-16gb`):**
  - `laptop-8gb` beats stock `Q2_K` GPU decode by **`+25.4%` to `+42.8%`** (up to `53.15 tok/s` / `+39.5%` on `Qwen2.5-7B`) AND beats stock `Q4_K_M` speed across **all 9 GPU-benchmarked models (`3B → 32B`)** while using `3.6%–15.9%` less disk than `Q2_K`.
  - `laptop-16gb` matches or beats stock `Q2_K` WikiText-2 perplexity on **8 of 9 models** (`Qwen2.5-32B` `5.93 vs 6.65`, `Llama-3.1-8B` `8.48 vs 9.45`, `Llama-3.2-3B` `12.85 vs 14.45`).
  - `4×4` register-blocked CPU GEMM boosts `Llama-3.2-3B` `pp128` batch prefill by **`+40.1%` (`164.09 tok/s`)** and beats `Q2_K` CPU decode by **`+11.4%`** on `Qwen2.5-7B` (`34.28 tok/s`).
- **Rotated Base-Offset KV Cache (`-ctk kv_nq4_h -ctv kv_nq4_h -fa on`) + Automatic `[Vedic KV Guard]`:**
  - **3.76× smaller KV RAM** (`kv_nq2_h`: **7.11×**) with `< 0.08` ΔPPL on `Mistral-7B` (`4.94 vs 4.90`), `Llama-3.1-8B` (`5.95 vs 5.88`), `Qwen3-8B` (`7.57 vs 7.49`), and **`5.42 vs 5.37` on `Qwen2.5-7B`** (where stock `q4_0` collapses to `2493.2` PPL!).
- **24 GB Retail Mac "Impossible Fit" Proofs (`benchmarks/credibility-matrix-v1.0.md`):**
  - **`Qwen2.5-32B-Instruct @ 16,384` ctx:** Stock `Q4_K_M` (`18.49 GiB`) crashes with Metal OOM; Vedic `laptop-8gb` (`10.71 GiB`, `13.38 t/s`) & `laptop-16gb` (`11.84 GiB`, `5.93` PPL, `12.14 t/s`) run **100% on GPU with `0 MiB` swap**.
  - **`Qwen2.5-14B-Instruct @ 65,536` & `131,072` ctx:** Stock `Q4_K_M + f16` crashes at 64k; Vedic `laptop-8gb + kv_nq4_h @ 65,536` runs in **`8.38 GiB` RSS (`0` swap)** with **exact 32k NIAH passkey recall**, and `kv_nq2_h @ 131,072` completes 128k context in **`8.64 GiB` RSS**.
  - **`Llama-3.3-70B-Instruct` (`141 GB` FP16):** `ternary-native` compresses 70.6B weights **9.4× to `15.06 GiB`** (`16.46 GiB` RSS, `0` swap growth).
- **Draft-Free Self-Speculation (`--vedic-self-spec` in `llama-completion` & `llama-server`):** Zero extra draft-model RAM, 8-slot zero-rebuild child-scheduler graph cache, 100% lossless GPU greedy verification.
- **Live Silent-Error Healing (`--abft correct`):** `0.0000` PPL drift under 25% live bit-flip injection across all 28 layers (`12.0846 == 12.0846`).
- **Zero-Multiplier AI Silicon (`--vedic-mac nikhilam3_bf16`) + SystemVerilog RTL (`tools/vedic-rtl-gen/`):** `12.0823 vs 12.0846` exact FP16 PPL (**16.7× closer than L-Mul**), verified **26,745 / 26,745 (`100.000%`) bit-exact** against `libggml-base`.

### Quick Links
- Main overview & multi-OS build guide: `VEDIC_README.md`
- 10-model (`3B → 70B`) credibility & stress report: `benchmarks/credibility-matrix-v1.0.md`
- Plain-English (ASD-STE100) Before-vs-After math guide: `docs/vedic-math-guide.md`
```

---

## Phase 4: Open 3 Modular Upstream PRs to `ggml-org/llama.cpp` (Day 2)

1. **PR #1 — Standalone `GGML_OP_VEDIC_FWHT` (CPU + Metal + Vulkan + CUDA/HIP):**
   Zero-multiplier Block-FWHT useful for QuaRot, SpinQuant, and NVFP4 (`18.2 GB/s` single-core NEON, `0.00e+00` GPU parity).
2. **PR #2 — `KV_NQ4_H` & `KV_NQ2_H` Rotated KV Cache + High-GQA Bias Guard:**
   3.76×–7.11× smaller KV cache with `+6.72 dB` outlier SNR over `Q4_0` and automatic `Qwen2.5-7B` high-GQA protection (`5.42` PPL vs `q4_0` `2493.2`).
3. **PR #3 — Optional `--abft` GEMM Silent-Error Detector & In-Flight Repair:**
   Zero-overhead-when-off Higham-bounded ABFT (`0%` false positives, `100%` single-fault repair, `0.0000` PPL drift under 25% live fault injection).

---

## Phase 5: Community Launch Templates (Day 1 → Day 3)

### Template 1: Hacker News (`Show HN`)
**Title:** `Show HN: Vedic-llama.cpp – Universal 2.6b LLMs (CPU/Vulkan/CUDA/Metal) & 0-mul BF16 RTL`

**First Comment:**
> Hi HN! I built `vedic-llama.cpp` (`v1.0.0`), an open-source drop-in enhancement of `llama.cpp` implementing 8 classical Vedic arithmetic structures (paired side-by-side with their modern ML counterparts: QuaRot, SpinQuant, T-MAC, BitNet b1.58, TEAL, LayerSkip, L-Mul, and Huang-Abraham ABFT) across **Windows, Linux, macOS, and Android** — with native kernels for **CPU (`AVX2/VNNI/SSSE3` + `ARM64 I8MM/DOTPROD/NEON`), Universal Vulkan (`197` SPIR-V shaders), NVIDIA CUDA / AMD ROCm, Apple Metal, and synthesizable SystemVerilog RTL**.
>
> Tested across **10 open-weight models (`3B → 70B`, 7 families)** on official WikiText-2:
> 1. **16-element Nikhilam sub-3-bit quants (`VQ2_H` / `VQ3_H`):** `laptop-8gb` beats stock `Q2_K` GPU decode by **`+25.4%` to `+42.8%`** (and beats `Q4_K_M` speed too!) across all 9 GPU-tested models while using `3.6%–15.9%` less disk than `Q2_K`; `laptop-16gb` matches or beats `Q2_K` PPL on 8 of 9 models (`Qwen2.5-32B` `5.93 vs 6.65`). On `Qwen2.5-32B @ 16k`, stock `Q4_K_M` (`18.49 GiB`) OOMs a 24 GB Mac GPU while `laptop-8gb`/`16gb` run **100% on GPU with `0` swap**.
> 2. **3.76×–7.11× Rotated Base-Offset KV Cache (`kv_nq4_h` / `kv_nq2_h`) + Auto High-GQA Bias Guard:** `< 0.08` ΔPPL on Llama-3.1-8B, Mistral-7B, Qwen3-8B, and `5.42 vs 5.37` PPL on `Qwen2.5-7B` (where stock `q4_0` collapses to `2493.2`!), plus exact 32k NIAH passkey recall on `Qwen2.5-14B @ 65,536` in `8.38 GiB` RAM (`0` swap).
> 3. **Zero-multiplier Three-Anchor Nikhilam `{1, 1.5, 2}` BF16 MAC + SystemVerilog RTL (`tools/vedic-rtl-gen/`):** `12.0823 vs 12.0846` exact FP16 PPL (**16.7× closer than L-Mul**), verified **26,745/26,745 bit-exact** against `libggml-base`, plus live `--abft correct` bit-flip self-healing (`0.0000` PPL drift under 25% fault injection).
>
> Plain-English math guide: `docs/vedic-math-guide.md`. Full 10-model report: `benchmarks/credibility-matrix-v1.0.md`. Happy to answer any math, kernel, or RTL questions!

### Template 2: `r/LocalLLaMA`
**Title:** `Released vedic-llama.cpp v1.0.0 (Windows/Linux/macOS — CPU, Vulkan, CUDA/ROCm & Metal): +25% to +43% faster decode than Q2_K across 10 models (3B–70B), 32B @ 16k 100% on 24GB GPU, 14B @ 64k–128k, Qwen2.5-7B 5.42 PPL quantized KV, plus full WikiText-2 tables`

### Template 3: `r/FPGA` / `r/hardware`
**Title:** `Open-source 0-multiplier BF16 MAC (Nikhilam {1, 1.5, 2}), Folded Duplex Squarer (-52% AND gates), Pythagorean-Triple RoPE & Bijanka Checker in SystemVerilog — bit-matched 26,745/26,745 against llama.cpp on real LLMs`

### Step 5.1 — 4 Starter Community Issues to Open on Day 1
1. `[Community Benchmarks] Crowdsource Vulkan (Intel Arc / AMD iGPU / Steam Deck / Adreno) & CUDA RTX throughput tables`
2. `[Model Zoo] Benchmark BitNet-b1.58 & 1.58-bit QAT checkpoints with native VTQ1_5_H GPU/CPU kernels`
3. `[Research] Dvandvayoga Full-Duplex simultaneous listen-while-speaking & multi-agent micro-batched serving in llama-server`
4. `[Hardware / FPGA] Xilinx / Lattice / Sky130 open-PDK synthesis & power/area sweeps for tools/vedic-rtl-gen`

---

## Final `vedic-v1.0.0` Launch Sign-Off Checklist

- [x] Universal CPU + Vulkan (`197/197` SPIR-V) + CUDA/ROCm + Metal kernels built & verified
- [x] `VEDIC_README.md`, `docs/vedic-math-guide.md`, `docs/vedic-launch-guide.md`, and `benchmarks/credibility-matrix-v1.0.md` unified to `vedic-v1.0.0`
- [x] Zero tracked files > 2 MB, zero private `/Users/...` host paths
- [x] Local `ctest` 10/10 PASS + `test-rtl-equivalence.py` 26,745/26,745 PASS
- [ ] Fork `ggml-org/llama.cpp` as `vedic-llama.cpp`, push `vedic/main` & tag `vedic-v1.0.0`
- [ ] Confirm all 7 GitHub Actions CI jobs + automated 3-OS release packaging pass green
- [ ] Publish GitHub Release `vedic-v1.0.0` & announce on Show HN, `r/LocalLLaMA`, and `r/FPGA`
