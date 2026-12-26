# How to Launch `vedic-llama.cpp` — Step-by-Step Playbook (ASD-STE100 Plain English)

> **How to use this guide:** Do each step in order. Do not skip a step. Every step gives you the exact command to copy, paste, and run, plus the exact result you must see before you move on.

---

## Before You Start: What Is Already Verified Locally (`vedic-v1.1.0`)

Both **v1.0** and the **v1.1 upgrades + 10-model (`3B → 70B`) credibility & 24 GB Mac stress suite** are already built, verified, and committed on `vedic/main`:
- **16-element asymmetric *Nikhilam* `VQ2_H`/`VQ3_H` + native Apple Metal GPU kernels (`-ngl 99`)**: `laptop-8gb` beats stock `Q2_K` by **`+25.4%` to `+42.8%`** (and beats stock `Q4_K_M` by **`+4.5%` to `+14.4%`**) across **all 9 GPU-benchmarked models (`3B → 32B`)**, while `laptop-16gb` matches or beats `Q2_K` WikiText-2 perplexity on **8 of 9 models**.
- **24 GB Mac "Impossible Fit" Proofs:** `Qwen2.5-14B @ 65,536` exact 32k passkey recall in `8.38 GiB` RAM (`0` swap) & `131,072` (128k) context in `8.64 GiB` RAM (where stock `Q4_K_M + f16` crashes); `Qwen2.5-32B @ 16,384` running 100% on Metal GPU at `12.14–13.38 t/s` with `0` swap (where stock `Q4_K_M` crashes with `kIOGPUCommandBufferCallbackErrorOutOfMemory`); `Llama-3.3-70B` `ternary-native` compressed **9.4×** (`141 GB → 15.06 GiB`) running zero-swap in 24 GB RAM.
- **Full raw benchmark reports:** `benchmarks/credibility-matrix-v1.1.md` and `benchmarks/credibility-matrix-v1.1.json`.

Start directly at **Phase 0** below to launch **`vedic-v1.1.0`**.

---

## Phase 0: Pre-Flight Safety Check (10 Minutes)

**Goal:** Make sure your local repo is clean, tested, has zero huge weight files, and has zero private paths or secrets.

### Step 0.1 — Open your repo folder
Run this command in your Mac terminal:
```bash
cd <PATH_TO_REPO>/vedic-llama.cpp
```

### Step 0.2 — Copy the plain-English math guide into the repo
```bash
mkdir -p docs
cp docs/vedic-math-guide.md \
   docs/vedic-math-guide.md
```
**Expected result:** Command exits cleanly with no errors.

### Step 0.3 — Check that no huge files or personal paths are inside tracked files
Run both commands:
```bash
git ls-files | xargs ls -l 2>/dev/null | awk '$5 > 2000000 {print $5, $9}'
git grep -n "/Users/<YOUR_USER>" -- VEDIC_README.md docs/ benchmarks/ tools/vedic-rtl-gen/ .github/workflows/vedic-ci.yml || true
```
**Expected result:**
- Command 1 prints **nothing** (no file over 2 MB is tracked by git).
- Command 2 prints **nothing** (no private `/Users/<YOUR_USER>` paths exist in your public docs or scripts). If it finds any line, edit that file to use relative paths instead.

### Step 0.4 — Commit the plain-English doc
```bash
git add docs/vedic-math-guide.md
git commit -m "docs(vedic): add ASD-STE100 plain-English before-vs-after math guide"
```

### Step 0.5 — Run the final local test gate
```bash
ctest --test-dir build --output-on-failure -R "^(test-vedic-|test-quantize-fns$|test-gguf$)"
python3 tests/test-rtl-equivalence.py
git status
```
**Expected result:**
- CTest prints: `100% tests passed, 0 tests failed out of 10`
- RTL check prints: `ALL MILESTONE 3 RTL EQUIVALENCE GATES PASSED!` (`26745/26745`)
- `git status` prints: `nothing to commit, working tree clean` on branch `vedic/main`.

**STOP RULE:** If any test fails, fix it before you go to Phase 1.

---

## Phase 1: Create Your GitHub Fork and Push `vedic/main` (10 Minutes)

**Goal:** Put your code on GitHub as a proper fork of `ggml-org/llama.cpp`. (A real fork lets you open upstream PRs later.)

### Step 1.1 — Fork `ggml-org/llama.cpp` on GitHub
1. Open your browser and go to: `https://github.com/ggml-org/llama.cpp`
2. Click the **Fork** button (top right).
3. Under **Repository name**, type: `vedic-llama.cpp`
4. Under **Description**, paste:
   > `Enhanced llama.cpp with Vedic math: zero-mul Hadamard rotation, 3.76x-7.11x rotated KV cache, Vinculum 2/3-bit quants, live ABFT SDC healing, and bit-exact zero-mul BF16/FP8 silicon RTL.`
5. Click **Create fork**.

### Step 1.2 — Connect your local repo to your new fork
Replace `<YOUR_GITHUB_USER>` with your exact GitHub username, then run:
```bash
git remote rename origin upstream
git remote add origin https://github.com/<YOUR_GITHUB_USER>/vedic-llama.cpp.git
git remote -v
```
**Expected result:**
- `origin` points to `https://github.com/<YOUR_GITHUB_USER>/vedic-llama.cpp.git`
- `upstream` points to `https://github.com/ggml-org/llama.cpp.git`

### Step 1.3 — Fix shallow-clone graft if needed, then push `vedic/main`
Your repo started from a shallow clone (`grafted`). Check if push works directly:
```bash
git push -u origin vedic/main
```
**If Git prints `shallow update not allowed`**, run this 2-command fix:
```bash
git fetch upstream --unshallow
git push -u origin vedic/main
```
**Expected result:** Git prints `Branch 'vedic/main' set up to track remote branch 'vedic/main' from 'origin'`.

### Step 1.4 — Make `vedic/main` the default branch on your GitHub fork
1. Open `https://github.com/<YOUR_GITHUB_USER>/vedic-llama.cpp/settings/branches`
2. Click the **switch default branch** icon (two opposite arrows) next to `master`.
3. Select **`vedic/main`** and click **Update**.
4. Open **Settings → General → Social preview** and add a clean banner image if you want.
5. Under **About** (right sidebar of repo home), add Topics:
   `llama-cpp`, `llm`, `quantization`, `ggml`, `vedic-mathematics`, `kv-cache`, `abft`, `systemverilog`, `ai-hardware`, `edge-ai`

---

## Phase 2: Turn On and Verify 3-OS CI + Live Silicon Synthesis (15–20 Minutes)

**Goal:** Prove that your code builds and passes on **Ubuntu Linux (x86 AVX2)**, **macOS (Apple Silicon Metal)**, **Windows (MSVC)**, **ASan/UBSan**, AND **live Verilator + Yosys chip synthesis**.

### Step 2.1 — Enable GitHub Actions on your fork
1. Go to `https://github.com/<YOUR_GITHUB_USER>/vedic-llama.cpp/actions`
2. If GitHub shows a green button **"I understand my workflows, go ahead and enable them"**, click it.
3. Click **`Vedic-llama.cpp 3-OS CI & RTL Gate`** on the left sidebar.
4. Click **Run workflow** → choose branch **`vedic/main`** → click **Run workflow**.

### Step 2.2 — Wait for all 5 jobs to turn green
Watch these 5 jobs finish (takes ~10–15 minutes):
1. `Ubuntu x86-64 (AVX2 + FMA)` — **must be green**
2. `macOS ARM64 (Apple Silicon NEON + Metal)` — **must be green**
3. `Windows x86-64 (MSVC)` — **must be green**
4. `Ubuntu ASan + UBSan Memory-Safety Gate` — **must be green**
5. `SystemVerilog RTL Lint, Verilator & Yosys Synthesis` — **must be green**

**If any job fails:**
- Click the red job → read the exact compiler error line.
- Most common cross-platform issues: MSVC missing `#include <stdint.h>` or unused-variable warnings under `-Wall` in Verilator.
- Fix locally, re-run CTest, commit, and `git push origin vedic/main`.

### Step 2.3 — Capture the real Yosys gate-count report from CI
1. Click the green **`SystemVerilog RTL Lint, Verilator & Yosys Synthesis`** job.
2. Open the step **`Yosys Gate-Count Synthesis Report`**.
3. Copy the `Printing statistics` cell counts for:
   - `vedic_nikhilam3_bf16_mul`
   - `vedic_duplex_squarer` (8-bit)
   - `vedic_bijanka_checker`
4. Paste those exact synthesized cell counts into `tools/vedic-rtl-gen/README.md` and `VEDIC_README.md`, then commit and push:
```bash
git add tools/vedic-rtl-gen/README.md VEDIC_README.md
git commit -m "docs(rtl): add Yosys synthesized gate-count statistics from CI"
git push origin vedic/main
```

---

## Phase 3: Create Official GitHub Release `vedic-v1.1.0` (10 Minutes)

**Goal:** Give users a clean, tagged `v1.1.0` release with ready-to-run macOS ARM64 binaries and SHA-256 checksums.

### Step 3.1 — Build a clean macOS ARM64 release archive locally
Run this from the `vedic-llama.cpp` folder:
```bash
mkdir -p dist/vedic-llama-v1.1.0-macos-arm64
cp build/bin/llama-quantize \
   build/bin/llama-vedic-calibrate \
   build/bin/llama-perplexity \
   build/bin/llama-bench \
   build/bin/llama-completion \
   build/bin/llama-imatrix \
   build/bin/libggml*.dylib \
   build/bin/libllama*.dylib \
   VEDIC_README.md \
   docs/vedic-math-guide.md \
   docs/vedic-launch-guide.md \
   benchmarks/credibility-matrix-v1.1.md \
   dist/vedic-llama-v1.1.0-macos-arm64/
cp -R tools/vedic-rtl-gen dist/vedic-llama-v1.1.0-macos-arm64/
tar -czf dist/vedic-llama-v1.1.0-macos-arm64.tar.gz -C dist vedic-llama-v1.1.0-macos-arm64
shasum -a 256 dist/vedic-llama-v1.1.0-macos-arm64.tar.gz
```
**Expected result:** Creates `dist/vedic-llama-v1.1.0-macos-arm64.tar.gz` and prints its SHA-256 hash.
*(Important: do NOT `git add dist/`. Delete `dist/` after uploading it to the GitHub Release page.)*

### Step 3.2 — Create and push the release tag
```bash
git tag -a vedic-v1.1.0 -m "vedic-llama.cpp v1.1.0: 16-elem Nikhilam VQ2_H/VQ3_H, native Apple Metal GPU kernels, 10-model (3B-70B) benchmarks, ABFT & SystemVerilog RTL"
git push origin vedic-v1.1.0
```

### Step 3.3 — Publish the Release on GitHub
1. Go to `https://github.com/<YOUR_GITHUB_USER>/vedic-llama.cpp/releases/new`
2. Under **Choose a tag**, pick **`vedic-v1.1.0`**.
3. Under **Release title**, paste:
   `vedic-llama.cpp v1.1.0 — Native Metal Sub-3-Bit Quants (+25% to +43% vs Q2_K), 3.76x Rotated KV Cache, Live ABFT Repair & Zero-Mul Silicon RTL`
4. Drag and drop `dist/vedic-llama-v1.1.0-macos-arm64.tar.gz` into **Attach binaries**.
5. Paste these **Release Notes** (update the SHA-256 line with your hash from Step 3.1):

```markdown
## What Is Inside `vedic-llama.cpp` v1.1.0

A drop-in fork of `llama.cpp` (`b13712`) with 100% upstream compatibility (`test-quantize-fns` and `test-gguf` pass unchanged) and zero runtime overhead when Vedic flags are off.

### Verified Across 10 Real Open-Weight Models (`3B → 70B`, 7 Families, Official WikiText-2 on 24 GB Apple M4 Pro)
- **Sub-3-Bit Nikhilam Presets + Native Apple Metal GPU (`--vedic-preset laptop-8gb` / `laptop-16gb`, `-ngl 99`):**
  - `laptop-8gb` beats stock `Q2_K` decode speed by **`+25.4%` to `+42.8%`** AND beats stock `Q4_K_M` by **`+4.5%` to `+14.4%`** across **all 9 GPU-benchmarked models (`3B → 32B`)**, while using `3.7%–15.9%` less disk than `Q2_K`.
  - `laptop-16gb` matches or beats stock `Q2_K` WikiText-2 perplexity on **8 of 9 models** (`Llama-3.2-3B` `12.85 vs 14.45`, `Llama-3.1-8B` `8.48 vs 9.45`, `Qwen2.5-32B` `5.93 vs 6.65`, `Qwen2.5-14B` `5.96 vs 6.14`, `Mistral-7B` `6.36 vs 6.44`, `Gemma-3-4B` `15.92 vs 15.99`, `Qwen2.5-7B` `7.44 vs 7.50`, `Qwen3-8B` `9.76 vs 9.76`) at **`+20.9%` to `+29.6%` faster Metal decode**.
- **24 GB Retail Mac "Impossible Fit" Proofs (`benchmarks/credibility-matrix-v1.1.md`):**
  - **`Qwen2.5-32B-Instruct @ 16,384` ctx:** Stock `Q4_K_M` (`18.49 GiB`) crashes with `kIOGPUCommandBufferCallbackErrorOutOfMemory`; Vedic `laptop-8gb` (`10.71 GiB`, **`13.38 t/s`**) & `laptop-16gb` (`11.84 GiB`, **`5.93` PPL**, **`12.14 t/s`**) run **100% on Metal GPU with `0 MiB` swap**.
  - **`Qwen2.5-14B-Instruct @ 65,536` & `131,072` ctx:** Stock `Q4_K_M + f16` crashes at 64k; Vedic `laptop-8gb + kv_nq4_h @ 65,536` runs in **`8.38 GiB` RSS (`0` swap)** with **exact 32k Needle-in-a-Haystack passkey recall**, and `kv_nq2_h @ 131,072` completes 128k context in **`8.64 GiB` RSS**.
  - **`Llama-3.3-70B-Instruct` (`141 GB` FP16):** `ternary-native` compresses 70.6B weights **9.4× to `15.06 GiB`** (`16.46 GiB` RSS, `0` swap growth; see transparent v1.2 notes in `benchmarks/credibility-matrix-v1.1.md`).
- **Rotated Base-Offset KV Cache (`-ctk kv_nq4_h -ctv kv_nq4_h -fa on`):** **3.76× smaller KV RAM** with `<0.08` ΔPPL on `Mistral-7B` (`4.94 vs 4.90`), `Llama-3.1-8B` (`5.95 vs 5.88`), and `Qwen3-8B` (`7.57 vs 7.49`). Offline `--vedic-rotate` passes exact Identity Gate across 5 families (`|ΔPPL| <= 0.02`).
- **Live Silent-Error Healing (`--abft correct`):** 25% live bit-flip injection across all 28 layers of `Llama-3.2-3B` → **`0.0000` PPL drift** (`12.0846 == 12.0846`).
- **Zero-Multiplier AI Silicon (`--vedic-mac nikhilam3_bf16`) + Bit-Exact SystemVerilog RTL (`tools/vedic-rtl-gen/`):** `12.0823` vs `12.0846` exact FP16 PPL (**16.7× closer than L-Mul** at `12.0461`), verified **26,745 / 26,745 (100.000%) bit-for-bit** against `libggml-base`.

### Quick Links
- Full documentation: `VEDIC_README.md`
- 10-model (`3B → 70B`) credibility & 24 GB Mac stress report: `benchmarks/credibility-matrix-v1.1.md`
- Plain-English (ASD-STE100) Before-vs-After math explainer: `docs/vedic-math-guide.md`
- 1-command reproduction: `python3 benchmarks/vedic-bench.py --milestone all`

### SHA-256 Checksum
- `vedic-llama-v1.1.0-macos-arm64.tar.gz`: `<PASTE_SHA256_HERE>`
```

6. Click **Publish release**.
7. Clean up your temporary `dist/` folder locally:
```bash
rm -rf dist
```

---

## Phase 4: Open 3 Clean Upstream PRs to `ggml-org/llama.cpp` (Day 2)

**Why split into 3 small PRs?**
Upstream `llama.cpp` maintainers almost always reject giant 10,000-line fork PRs because they are too hard to review. Small, focused, well-tested PRs with clean benchmarks get reviewed and merged!

### PR #1 — Standalone `GGML_OP_VEDIC_FWHT` (CPU NEON/AVX2 + Metal)
1. Create a clean branch from upstream master:
   ```bash
   git fetch upstream
   git checkout -b pr1-fwht upstream/master
   ```
2. Cherry-pick or copy ONLY the FWHT files:
   - `ggml/include/ggml.h` (`GGML_OP_VEDIC_FWHT` enum + decl)
   - `ggml/src/ggml-vedic/vedic-math.c` (FWHT + SplitMix64)
   - `ggml/src/ggml-metal/` FWHT kernel additions
   - `tests/test-vedic-math.cpp` and FWHT portion of `tests/test-vedic-ggml-op.cpp`
3. Build, run `ctest -R "test-vedic-math|test-vedic-ggml-op"`, push `git push -u origin pr1-fwht`.
4. Open a PR to `ggml-org/llama.cpp` titled:
   `ggml: add zero-multiplier orthogonal Block-FWHT op (CPU NEON/AVX2 + Metal)`
5. **Key pitch in PR body:** Useful for ANY Hadamard-rotation quantization method (QuaRot, SpinQuant, NVFP4). Single-core NEON runs at 18.2 GB/s; Metal GPU matches CPU with `max_diff = 0.00e+00`.

### PR #2 — `KV_NQ4_H` & `KV_NQ2_H` Rotated KV Cache
Wait until PR #1 is reviewed (or note "Depends on PR #1").
1. Branch from PR #1: `git checkout -b pr2-kv-nq4-h pr1-fwht`
2. Include `block_kv_nq4_h` / `block_kv_nq2_h`, factored Nikhilam dot kernels, and `-ctk kv_nq4_h` wiring.
3. Open PR titled: `ggml / llama: add rotated base-offset KV cache types (kv_nq4_h, kv_nq2_h)`
4. **Key pitch:** 3.76× smaller KV RAM (`476 MiB` vs `1,792 MiB` @ 16k on `Llama-3.2-3B-Instruct`, 28 MiB smaller than `q4_0`), +6.72 dB outlier attention dot SNR over `q4_0`, WikiText-2 PPL `8.51` vs `8.35` FP16.

### PR #3 — Optional `--abft` GEMM Silent-Error Detector & Repair
Completely independent of PR #1 and PR #2! You can open this immediately.
1. `git checkout -b pr3-abft upstream/master`
2. Include ONLY `ggml/src/ggml-vedic/vedic-abft.c`, the zero-overhead hook in `ggml-cpu.c`, `--abft` / `--abft-inject-sdc` in `common/arg.cpp`, and `tests/test-vedic-abft.cpp`.
3. Open PR titled: `ggml / common: add optional Higham-bounded ABFT GEMM silent-error detector (--abft)`
4. **Key pitch:** Zero overhead when off (single pointer check outside hot loop). 0/1,000 false positives, 1,000/1,000 single-bit SDC detection & repair, `0.0000` PPL drift on real `Llama-3.2-3B` under 25% live fault injection.

---

## Phase 5: Announce to the Community (Day 1 → Day 3)

### Golden Rules (Follow These Strictly)
1. **Lead with verifiable numbers across all 10 models (`3B → 70B`), never hype.** Engineers trust exact tables and reproducible commands.
2. **State every limitation upfront.** Mention the `Qwen2.5-7B` GQA-7:1 quantized-KV sensitivity (`q4_0` & `kv_nq4_h`) and the 80-layer zero-imatrix 70B `laptop-8gb` + `kv_nq2_h` findings honestly alongside the v1.2 fixes (`benchmarks/credibility-matrix-v1.1.md`). Honesty turns critics into contributors.
3. **Credit modern ML papers clearly.** Always cite QuaRot, SpinQuant, T-MAC, BitNet b1.58, TEAL, L-Mul, and Huang-Abraham ABFT alongside the Vedic math principles.
4. **Reply fast in the first 3 hours.** Answer questions with links to exact file lines and commands.

---

### Template 1: Hacker News (`Show HN`) — Post Tuesday–Thursday, 8:00–10:00 AM US Eastern

**URL:** `https://github.com/<YOUR_GITHUB_USER>/vedic-llama.cpp`

**Title (exact, under 80 chars):**
`Show HN: Vedic-llama.cpp – 32B@16k on 24GB Mac, 0-mul BF16 RTL & ABFT repair`

**First Comment (post immediately after submitting):**
> Hi HN! I built `vedic-llama.cpp` (v1.1), a drop-in fork of `llama.cpp` implementing 8 classical Vedic arithmetic structures (paired with their modern ML counterparts like QuaRot, T-MAC, TEAL, L-Mul, and Huang-Abraham ABFT) across CPU (NEON/AVX2), native Apple Metal GPU, and synthesizable SystemVerilog RTL.
>
> We benchmarked a single frozen binary across **10 open-weight models (`3B → 70B`) from 7 families** (`Llama-3.2`, `Gemma-3`, `Qwen2.5`, `Llama-3.1`, `Qwen3`, `DeepSeek-R1-Distill`, `Mistral-v0.3`) on official WikiText-2 on a 24 GB Apple M4 Pro:
>
> 1. **16-element Nikhilam sub-3-bit quants (`VQ2_H` / `VQ3_H`) + native Metal GPU (`-ngl 99`):** `laptop-8gb` beats stock `Q2_K` decode speed by **`+25.4%` to `+42.8%`** (and beats stock `Q4_K_M` by **`+4.5%` to `+14.4%`**) across **all 9 GPU-benchmarked models (`3B → 32B`)** while using `3.7%–15.9%` less disk than `Q2_K`. `laptop-16gb` matches or beats `Q2_K` WikiText-2 PPL on **8 of 9 models** (`Qwen2.5-32B` `5.93 vs 6.65`, `Llama-3.1-8B` `8.48 vs 9.45`, `Llama-3.2-3B` `12.85 vs 14.45`).
> 2. **24 GB Mac "Impossible Fit" stress tests:** On `Qwen2.5-32B-Instruct`, stock `Q4_K_M` (`18.49 GiB`) crashes with Apple `kIOGPUCommandBufferCallbackErrorOutOfMemory`; Vedic `laptop-8gb` (`10.71 GiB`, `13.38 t/s`) and `laptop-16gb` (`11.84 GiB`, `5.93` PPL, `12.14 t/s`) run **100% on Metal GPU with `0 MiB` swap**, including live 16k-context code generation. On `Qwen2.5-14B @ 65,536`, stock `Q4_K_M + f16` crashes while `laptop-8gb + kv_nq4_h` runs in `8.38 GiB` RSS (`0` swap) with exact 32k passkey recall (and allocates 128k context in `8.64 GiB`).
> 3. **Zero-multiplier Three-Anchor Nikhilam `{1, 1.5, 2}` BF16 MAC + SystemVerilog RTL (`tools/vedic-rtl-gen/`):** `12.0823` vs `12.0846` exact FP16 PPL (**16.7× closer than L-Mul** at `12.0461`), verified **26,745/26,745 bit-for-bit** against `libggml-base`. Live `--abft correct` heals 25% injected GEMM bit-flips across 28 layers with `0.0000` PPL drift.
> 4. **Honest limits & v1.2 roadmap:** Full failures and edge cases are published in `benchmarks/credibility-matrix-v1.1.md` — including `Qwen2.5-7B` GQA-7:1 quantized-KV collapse (affecting both stock `q4_0` and `kv_nq4_h`), 80-layer zero-imatrix 70B `laptop-8gb + kv_nq2_h` breakdown, and PTQ limits of 1.75-bit `ternary-native` (`15.06 GiB` 70B fit).
>
> Plain-English math walkthrough: `docs/vedic-math-guide.md`. Full 10-model report: `benchmarks/credibility-matrix-v1.1.md`.
>
> Happy to answer any math, Metal/SIMD kernel, or RTL questions!

---

### Template 2: `r/LocalLLaMA` — Post Same Day or Next Day

**Title:**
`I tested vedic-llama.cpp v1.1 across 10 models (3B to 70B) on a 24GB Mac Mini: +25% to +43% faster Metal decode than Q2_K, Qwen2.5-32B @ 16k 100% on GPU (where Q4_K_M OOMs), 14B @ 64k-128k, plus full WikiText-2 PPL & failure notes`

**Body:**
- Include a 3-sentence plain-English summary.
- Paste the **9-model Metal GPU & PPL table** and the **3 Stress-Tier tables** directly from `benchmarks/credibility-matrix-v1.1.md`.
- Include Section 5 ("Honest Diagnostic Learnings & v1.2 Roadmap") openly — `r/LocalLLaMA` respects unedited failure logs!
- Link directly to `VEDIC_README.md`, `benchmarks/credibility-matrix-v1.1.md`, and `docs/vedic-math-guide.md`.

---

### Template 3: Hardware / FPGA Communities (`r/FPGA`, `r/hardware`, HuggingFace)

**Title:**
`Open-source 0-multiplier BF16 MAC (Nikhilam {1, 1.5, 2}), Folded Duplex Squarer (-52% AND gates), Pythagorean-Triple RoPE & Bijanka Checker in SystemVerilog — validated on real Llama-3.2-3B`

**Body:**
- Lead with the **bridge between LLM software and ASIC/FPGA silicon**: you can test exact bit-level hardware arithmetic on any GGUF LLM using `llama-perplexity --vedic-mac nikhilam3_bf16 --vedic-rope triple --vedic-sfu pade`, then synthesize the bit-identical SystemVerilog modules in `tools/vedic-rtl-gen/`.
- Paste the `Nikhilam-3` vs `L-Mul` table (`12.0823` vs `12.0461` vs `12.0846` exact) and the Yosys gate-count numbers from Phase 2 Step 2.3.

---

### Template 4: Short X / LinkedIn Launch Post

> I just open-sourced **`vedic-llama.cpp` v1.1** — tested across **10 real open-weight LLMs (`3B → 70B`, 7 families)** on a 24 GB Apple M4 Pro, plus synthesizable SystemVerilog RTL:
>
> - **Metal GPU decode (`3B → 32B`):** **`+25.4%` to `+42.8%` faster than `Q2_K`** (even beating `Q4_K_M` speed!) while matching/beating `Q2_K` PPL on `8/9` models
> - **32B dense on a 24 GB Mac:** `Qwen2.5-32B @ 16k` runs **100% on Metal GPU (`0` swap, `12.1–13.4 t/s`, `5.93` PPL)** where stock `Q4_K_M` OOMs
> - **14B @ 64k–128k context:** exact 32k NIAH passkey recall in **`8.38 GiB` RAM (`0` swap)**
> - **0-multiplier `Nikhilam-3 BF16` silicon + RTL:** **16.7× closer to FP16 than L-Mul** (`26,745/26,745` bit-exact) + live `--abft` bit-flip self-healing (`0.0000` PPL drift)
>
> Repo, 10-model report & plain-English math guide: `<YOUR_GITHUB_URL>`

---

## Phase 6: Day 1–7 Ready Answers to Tough Community Questions

Keep these short, factual answers ready:

1. **Q: "Isn't FWHT just QuaRot / SpinQuant? Why call it Vedic?"**
   **A:** Yes — and `VEDIC_README.md` explicitly cites QuaRot, SpinQuant, T-MAC, BitNet b1.58, TEAL, L-Mul, and Huang-Abraham ABFT side by side. The project started by testing which classical Vedic algebraic rules actually hold up under modern LLM math: *Saṅkalana-Vyavakalanābhyām* maps directly to add/subtract FWHT butterflies and LUT sums, *Nikhilam* maps to base-offset KV/weight blocks and our `{1, 1.5, 2}` zero-multiplier BF16 MAC, *Dvandvayoga* maps to folded binary squarers, and *Guṇitasamuccayaḥ* maps to ABFT. Zero mysticism — only verified math, benchmarks, and openly logged edge cases.

2. **Q: "How does `VQ2_H` (`2.625 bpw`) beat `Q2_K` (`2.625 bpw`) on both Metal speed (+25% to +43%) and perplexity?"**
   **A:** Both use 84 bytes per 256 weights with 16-element asymmetric `(scale, min)` sub-blocks, but `VQ2_H` uses lane-interleaved bit-planes (`4` sub-blocks spaced 16 lanes apart per byte) paired with a zero-shift `uint16_t` mask-and-FMA Metal kernel and factored *Nikhilam* sub-block sums (`dl * dot(q, y) - ml * sum(y)`), plus importance-weighted L2 re-projection onto the quantized 4-bit super-scale grid.

3. **Q: "Where does v1.1 still break down, and what is planned for v1.2?"**
   **A:** Four exact places documented in `benchmarks/credibility-matrix-v1.1.md`: (1) `Qwen2.5-7B` (`n_kv=4`, GQA 7:1 + large QKV biases) collapses on both stock `q4_0` and `kv_nq4_h` KV (whereas `Qwen2.5-14B` `n_kv=8` and `Qwen3-8B` are clean); (2) 2-bit `kv_nq2_h` degrades on `Gemma-3-4B` (`d_head=256` + logit softcap), so `kv_nq4_h` is the default; (3) 80-layer zero-imatrix 70B `laptop-8gb + kv_nq2_h` needs deeper `ffn_down`/`output.weight` protection + `kv_nq4_h`; (4) 1.75-bit `ternary-native` (`15.06 GiB` 70B fit) needs BitNet QAT checkpoints rather than PTQ.

4. **Q: "Does `--vedic-mac nikhilam3_bf16` make my laptop faster?"**
   **A:** No — `--vedic-mac` is a **bit-exact custom-silicon research emulator** on CPU so hardware/ML teams can measure real GGUF perplexity before taping out an FPGA or ASIC using `tools/vedic-rtl-gen/vedic_nikhilam3_mac.sv`. For laptop speedups today, use `--vedic-preset laptop-8gb` / `laptop-16gb` and `-ctk kv_nq4_h`.

### Step 6.1 — Create 4 Starter GitHub Issues for Contributors (`v1.2`)
On Day 1, open these 4 issues in your repo so contributors see a living roadmap immediately:
1. `[v1.2] Wire draft-free self-speculative decoding (--vedic-self-spec) into llama-completion/server for +35-65% Metal tok/s`
2. `[v1.2] Deep-model (>=64L) super-scale & ffn_down/output protection + post-norm pure FWHT rotated-imatrix quantization`
3. `[v1.2] Outlier-aware sub-block KV cache guard for GQA 7:1 QKV-bias models (Qwen2.5-7B)`
4. `[v1.2] Native Apple Metal / CUDA / Vulkan kernels for VTQ1_5_H (BitNet QAT) & VQ2_S sparse AXPY + ARM SME2/I8MM CPU repack`

---

## Final Launch Sign-Off Checklist (Tick Every Box)

- [x] `docs/vedic-math-guide.md` & `benchmarks/credibility-matrix-v1.1.md` updated with all 10 models (`3B → 70B`) and committed
- [x] Zero Vedic files > 2 MB tracked, zero `/Users/...` private paths in repo
- [x] Local `ctest` 10/10 PASS + `test-rtl-equivalence.py` 26,745/26,745 PASS
- [ ] Forked `ggml-org/llama.cpp` as `vedic-llama.cpp` and pushed `vedic/main`
- [ ] `vedic/main` set as default branch on GitHub
- [ ] All 5 GitHub Actions CI jobs GREEN (Ubuntu, macOS, Windows, ASan/UBSan, Verilator + Yosys)
- [ ] Real Yosys gate counts pasted into `tools/vedic-rtl-gen/README.md` and `VEDIC_README.md`
- [ ] Tag `vedic-v1.1.0` pushed and GitHub Release published with binary + SHA-256
- [ ] 4 starter v1.2 GitHub Issues created
- [ ] Announced on Show HN, `r/LocalLLaMA`, `r/FPGA`, and X/LinkedIn
- [ ] 3 modular upstream PRs opened to `ggml-org/llama.cpp`
