# How to Launch `vedic-llama.cpp` — Step-by-Step Playbook (ASD-STE100 Plain English)

> **How to use this guide:** Do each step in order. Do not skip a step. Every step gives you the exact command to copy, paste, and run, plus the exact result you must see before you move on.

---

## Before You Start: Pick Your Launch Track

Decide one thing first:
- **Track A (Launch Today as `v1.0.0-preview`):** Use the code you already have right now. Start at **Phase 0** below.
- **Track B (Launch After v1.1 Upgrade):** First add the `VQ2_H` `min` offset (so 2-bit text quality beats stock `Q2_K`) and Metal GPU kernels. Then run this exact same playbook from **Phase 0**.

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

## Phase 3: Create Official GitHub Release `vedic-v1.0.0` (10 Minutes)

**Goal:** Give users a clean, tagged version with ready-to-run binaries and SHA-256 checksums.

### Step 3.1 — Build a clean macOS ARM64 release archive locally
Run this from the `vedic-llama.cpp` folder:
```bash
mkdir -p dist/vedic-llama-v1.0.0-macos-arm64
cp build/bin/llama-quantize \
   build/bin/llama-vedic-calibrate \
   build/bin/llama-perplexity \
   build/bin/llama-bench \
   build/bin/libggml*.dylib \
   build/bin/libllama*.dylib \
   VEDIC_README.md \
   docs/vedic-math-guide.md \
   dist/vedic-llama-v1.0.0-macos-arm64/
cp -R tools/vedic-rtl-gen dist/vedic-llama-v1.0.0-macos-arm64/
tar -czf dist/vedic-llama-v1.0.0-macos-arm64.tar.gz -C dist vedic-llama-v1.0.0-macos-arm64
shasum -a 256 dist/vedic-llama-v1.0.0-macos-arm64.tar.gz
```
**Expected result:** Creates `dist/vedic-llama-v1.0.0-macos-arm64.tar.gz` and prints its SHA-256 hash.
*(Important: do NOT `git add dist/`. Delete `dist/` after uploading it to the GitHub Release page.)*

### Step 3.2 — Create and push the release tag
```bash
git tag -a vedic-v1.0.0 -m "vedic-llama.cpp v1.0.0: FWHT rotation, KV_NQ4_H/NQ2_H, Vinculum presets, ABFT SDC healing & SystemVerilog RTL"
git push origin vedic-v1.0.0
```

### Step 3.3 — Publish the Release on GitHub
1. Go to `https://github.com/<YOUR_GITHUB_USER>/vedic-llama.cpp/releases/new`
2. Under **Choose a tag**, pick **`vedic-v1.0.0`**.
3. Under **Release title**, paste:
   `vedic-llama.cpp v1.0.0 — Rotated KV Cache, Live ABFT Error Healing, Vinculum Quants & Zero-Multiplier AI Silicon RTL`
4. Drag and drop `dist/vedic-llama-v1.0.0-macos-arm64.tar.gz` into **Attach binaries**.
5. Paste these **Release Notes** (update the SHA-256 line with your hash from Step 3.1):

```markdown
## What Is Inside `vedic-llama.cpp` v1.0.0

A drop-in fork of `llama.cpp` (`b13712`) with 100% upstream compatibility (`test-quantize-fns` and `test-gguf` pass unchanged) and zero runtime overhead when Vedic flags are off.

### Verified Highlights on Real `Llama-3.2-3B-Instruct` (6.00 GiB FP16, Official WikiText-2)
- **Zero-Multiplier AI Silicon (`--vedic-mac nikhilam3_bf16`):** Matches exact IEEE-754 FP16 (`12.0823` vs `12.0846` PPL — **16.7× closer to exact FP16 than L-Mul** at `12.0461`) using only shifts, adds, and a 9-entry ROM.
- **Bit-Exact SystemVerilog RTL (`tools/vedic-rtl-gen/`):** `vedic_nikhilam3_mac.sv`, `vedic_duplex_squarer.sv` (-52% to -62.5% AND gates), `vedic_triple_rope.sv`, and `vedic_bijanka_checker.sv` — verified **26,745 / 26,745 (100.000%) bit-for-bit** against compiled `libggml-base`.
- **Live Silent-Error Healing (`--abft correct`):** Injected bit-flips into 25% of live GEMMs across all 28 layers → **0.0000 PPL drift** (`12.0846` == `12.0846`).
- **Long-Context KV Compression (`-ctk kv_nq4_h -ctv kv_nq4_h -fa on`):** Cuts 16k-token KV RAM from `1,792 MiB` → **`476 MiB` (3.76× smaller)** at `8.51` vs `8.35` PPL (`kv_nq2_h`: **`252 MiB` = 7.11× smaller**).
- **Exact Offline Hadamard Rotation (`--vedic-rotate`):** CPU `8.3529` vs `8.3524` PPL; Apple Metal GPU `10.3278` vs `10.3267` PPL (+2.5% time).
- **Sub-3-Bit Laptop Presets (`--vedic-preset laptop-8gb` / `laptop-16gb`):** `1.04–1.16 GiB` (5.2–5.8× smaller than FP16) and **+11–15% faster CPU decode** (`75.9–78.7 t/s`) than stock `Q2_K` (`68.4 t/s`). *(Transparent v1.0 note: v1.0 `VQ2_H` uses symmetric 32-weight blocks and trails `Q2_K` PPL on 3B; v1.1 adds per-sub-block Nikhilam `min` offsets to close the PPL gap.)*

### Quick Links
- Full documentation & benchmark tables: `VEDIC_README.md`
- Plain-English (ASD-STE100) Before-vs-After math explainer: `docs/vedic-math-guide.md`
- 1-command reproduction: `python3 benchmarks/vedic-bench.py --milestone all`

### SHA-256 Checksum
- `vedic-llama-v1.0.0-macos-arm64.tar.gz`: `<PASTE_SHA256_HERE>`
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
1. **Lead with verifiable numbers, never hype.** Engineers trust exact tables and reproducible commands.
2. **State every limitation upfront.** Mention the v1.0 `VQ2_H` 3B perplexity gap honestly and explain the v1.1 fix. Honesty turns critics into contributors.
3. **Credit modern ML papers clearly.** Always cite QuaRot, SpinQuant, T-MAC, BitNet b1.58, TEAL, L-Mul, and Huang-Abraham ABFT alongside the Vedic math principles.
4. **Reply fast in the first 3 hours.** Answer questions with links to exact file lines and commands.

---

### Template 1: Hacker News (`Show HN`) — Post Tuesday–Thursday, 8:00–10:00 AM US Eastern

**URL:** `https://github.com/<YOUR_GITHUB_USER>/vedic-llama.cpp`

**Title (exact, under 80 chars):**
`Show HN: Vedic-llama.cpp – 0-mul BF16 MAC (+RTL), ABFT repair & rotated KV cache`

**First Comment (post immediately after submitting):**
> Hi HN! I built `vedic-llama.cpp`, a drop-in fork of `llama.cpp` that implements 8 classical Vedic arithmetic structures (paired with their modern ML counterparts like QuaRot, T-MAC, TEAL, L-Mul, and Huang-Abraham ABFT) across CPU (NEON/AVX2), Apple Metal, and synthesizable SystemVerilog RTL.
>
> Everything is measured on a real 3.21B model (`Llama-3.2-3B-Instruct` FP16 on official WikiText-2) and passes 10/10 CTests, 8/8 ASan+UBSan checks, and 26,745/26,745 RTL bit-equivalence vectors:
>
> 1. **Zero-multiplier Three-Anchor Binary Nikhilam `{1, 1.5, 2}` BF16 MAC (`--vedic-mac nikhilam3_bf16`):** Uses only top-2-bit anchor selection, shifts, adds, and a 9-entry constant ROM — zero hardware multipliers. On real `Llama-3.2-3B-Instruct`, it gets `12.0823` PPL vs exact IEEE-754 FP16 `12.0846` (`|ΔPPL| = 0.0023` — 16.7× closer to exact FP16 than L-Mul at `12.0461`). Matching synthesizable SystemVerilog (`tools/vedic-rtl-gen/vedic_nikhilam3_mac.sv`) matches the C library on 26,745/26,745 vectors bit-for-bit.
> 2. **Live ABFT silent-error self-healing (`--abft correct`):** Higham-bounded row/column checksums catch and repair silent bit-flips in-flight. Under a live 25% SDC fault-injection attack across all 28 layers of `Llama-3.2-3B`, WikiText-2 PPL stayed `12.0846` == `12.0846` (`0.0000` drift).
> 3. **Rotated base-offset KV cache (`-ctk kv_nq4_h -ctv kv_nq4_h -fa on`):** Cuts 16k-context KV RAM 3.76× (`1,792 MiB` → `476 MiB`) at `8.51` vs `8.35` PPL (`kv_nq2_h`: `252 MiB` = 7.11× smaller). Offline Hadamard rotation passes exact FP16 identity on both CPU (`8.3529` vs `8.3524`) and Apple Metal (`10.3278` vs `10.3267`).
> 4. **Honest limit & v1.1 roadmap:** Our first 2-bit Vinculum format (`VQ2_H` in `--vedic-preset laptop-8gb/16gb`) is 9–18% smaller and +11–15% faster on CPU decode (`75.9–78.7 t/s`) than stock `Q2_K` (`68.4 t/s`), but its symmetric 32-weight blocks still trail `Q2_K` perplexity on 3B (`39.9` vs `16.35`). Adding per-sub-block Nikhilam `min` offsets and native Metal GPU decode kernels are top of the v1.1 list.
>
> Plain-English Before-vs-After math walkthrough: `docs/vedic-math-guide.md`.
> One-command verification: `python3 benchmarks/vedic-bench.py --milestone all`.
>
> Happy to answer any math, kernel, or RTL questions!

---

### Template 2: `r/LocalLLaMA` — Post Same Day or Next Day

**Title:**
`I built vedic-llama.cpp: 3.76x rotated KV cache, live ABFT bit-flip repair, 0-multiplier Nikhilam-3 BF16 silicon (+SystemVerilog RTL) — real Llama-3.2-3B WikiText-2 benchmarks inside`

**Body:**
- Include a 3-sentence plain-English summary.
- Paste the 3 real-model benchmark tables directly from `VEDIC_README.md`.
- Link directly to `VEDIC_README.md` and `docs/vedic-math-guide.md`.
- Explicitly ask the community: *"If you run this on a 7B/14B/32B model or x86 AVX2 laptop, drop your `benchmarks/real-model-bench.py` numbers in Discussions — and let us know which upstream `llama.cpp` PR (FWHT, `kv_nq4_h`, or `--abft`) you want prioritized first!"*

---

### Template 3: Hardware / FPGA Communities (`r/FPGA`, `r/hardware`, HuggingFace)

**Title:**
`Open-source 0-multiplier BF16 MAC (Nikhilam {1, 1.5, 2}), Folded Duplex Squarer (-52% AND gates), Pythagorean-Triple RoPE & Bijanka Checker in SystemVerilog — validated on real Llama-3.2-3B`

**Body:**
- Lead with the **bridge between LLM software and ASIC/FPGA silicon**: you can test exact bit-level hardware arithmetic on any GGUF LLM using `llama-perplexity --vedic-mac nikhilam3_bf16 --vedic-rope triple --vedic-sfu pade`, then synthesize the bit-identical SystemVerilog modules in `tools/vedic-rtl-gen/`.
- Paste the `Nikhilam-3` vs `L-Mul` table (`12.0823` vs `12.0461` vs `12.0846` exact) and the Yosys gate-count numbers from Phase 2 Step 2.3.

---

### Template 4: Short X / LinkedIn Launch Post

> I just open-sourced **`vedic-llama.cpp`** — a drop-in fork of `llama.cpp` applying classical Vedic arithmetic structures across CPU, Apple Metal, and synthesizable SystemVerilog RTL.
>
> Real `Llama-3.2-3B-Instruct` (WikiText-2) results:
> - **0-multiplier `Nikhilam-3 BF16` MAC:** `12.0823` vs `12.0846` exact FP16 (**16.7× closer than L-Mul**), with **26,745/26,745 bit-exact SystemVerilog RTL**
> - **Live `--abft` error healing:** 25% live bit-flip injection across 28 layers → **`0.0000` PPL drift**
> - **Rotated KV cache (`kv_nq4_h`):** **3.76× smaller** 16k KV RAM (`1,792 → 476 MiB`) at `8.51` vs `8.35` PPL
> - **100% open-source, 3-OS CI, reproducible in 1 command.**
>
> Repo + plain-English math walkthrough: `<YOUR_GITHUB_URL>`

---

## Phase 6: Day 1–7 Ready Answers to Tough Community Questions

Keep these short, factual answers ready:

1. **Q: "Isn't FWHT just QuaRot / SpinQuant? Why call it Vedic?"**
   **A:** Yes — and `VEDIC_README.md` explicitly cites QuaRot, SpinQuant, T-MAC, BitNet b1.58, TEAL, L-Mul, and Huang-Abraham ABFT side by side. The project started by testing which classical Vedic algebraic rules actually hold up under modern LLM math: *Saṅkalana-Vyavakalanābhyām* maps directly to add/subtract FWHT butterflies and LUT sums, *Nikhilam* maps to base-offset KV blocks and our new `{1, 1.5, 2}` zero-multiplier BF16 MAC, *Dvandvayoga* maps to folded binary squarers, and *Guṇitasamuccayaḥ* maps to ABFT. Zero mysticism — only verified math and benchmarks.

2. **Q: "Why is `laptop-16gb` perplexity (`39.9`) higher than stock `Q2_K` (`16.35`) on 3B?"**
   **A:** Two exact reasons we measured and documented openly: (1) `Q2_K` uses 16-weight *asymmetric* `(scale, min)` sub-blocks (`3.39 bpw`), while v1.0 `VQ2_H` (`2.375 bpw`) uses 32-weight *symmetric* odd levels `{-3, -1, +1, +3}` with no `min` offset; (2) smaller 3B models are much more sensitive to 2-bit quantization than 14B–32B models. Our #1 v1.1 issue adds a compact Nikhilam `min` offset per sub-block to close the PPL gap while keeping `VQ2_H`'s +11–15% CPU decode speedup.

3. **Q: "Does `--vedic-mac nikhilam3_bf16` make my laptop faster?"**
   **A:** No — `--vedic-mac` is a **bit-exact custom-silicon research emulator** on CPU so hardware/ML teams can measure real GGUF perplexity before taping out an FPGA or ASIC using `tools/vedic-rtl-gen/vedic_nikhilam3_mac.sv`. For laptop speedups today, use `--vedic-rotate`, `-ctk kv_nq4_h`, and the `VQ2_H`/`VQ3_H` presets.

4. **Q: "Can I use your `kv_nq4_h` or `--abft` without switching forks?"**
   **A:** Yes — we are submitting three clean, standalone upstream PRs to `ggml-org/llama.cpp` (PR #1: `GGML_OP_VEDIC_FWHT`, PR #2: `KV_NQ4_H`/`KV_NQ2_H`, PR #3: `--abft`).

### Step 6.1 — Create 4 Starter GitHub Issues for Contributors
On Day 1, open these 4 issues in your repo so contributors see a living roadmap immediately:
1. `[v1.1] Add per-sub-block Nikhilam min offset to VQ2_H to beat Q2_K perplexity at 3B–32B`
2. `[v1.1] Native Apple Metal / CUDA / Vulkan decode kernels for VQ2_H, VQ3_H, KV_NQ4_H, and VQ2_S`
3. `[v1.1] Expose --vedic-self-spec CLI flag in llama-cli and llama-server`
4. `[Benchmarks] Community benchmark tracker (7B / 8B / 14B / 32B on x86 AVX2, ARM NEON, CUDA, Metal)`

---

## Final Launch Sign-Off Checklist (Tick Every Box)

- [ ] `docs/vedic-math-guide.md` copied and committed
- [ ] Zero files > 2 MB tracked, zero `/Users/...` private paths in repo
- [ ] Local `ctest` 10/10 PASS + `test-rtl-equivalence.py` 26,745/26,745 PASS
- [ ] Forked `ggml-org/llama.cpp` as `vedic-llama.cpp` and pushed `vedic/main`
- [ ] `vedic/main` set as default branch on GitHub
- [ ] All 5 GitHub Actions CI jobs GREEN (Ubuntu, macOS, Windows, ASan/UBSan, Verilator + Yosys)
- [ ] Real Yosys gate counts pasted into `tools/vedic-rtl-gen/README.md` and `VEDIC_README.md`
- [ ] Tag `vedic-v1.0.0` pushed and GitHub Release published with binary + SHA-256
- [ ] 4 starter v1.1 GitHub Issues created
- [ ] Announced on Show HN, `r/LocalLLaMA`, `r/FPGA`, and X/LinkedIn
- [ ] 3 modular upstream PRs opened to `ggml-org/llama.cpp`
