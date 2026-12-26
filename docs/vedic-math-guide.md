# What LLM Math Did Before vs. What `vedic-llama.cpp` (`v1.0.0`) Does Now (ASD-STE100 Plain English)

> **Purpose:** This document explains every math change in `vedic-llama.cpp v1.0.0` in simple, plain English (ASD-STE100 style). It shows how a standard LLM calculates (**Before**) and how `vedic-llama.cpp` calculates (**After**) across **all operating systems** (Windows, Linux, macOS, Android, iOS) and **all processors/GPUs** (Intel/AMD/ARM CPUs, Vulkan GPUs, NVIDIA CUDA, AMD ROCm, and Apple Metal), with small hand examples and real test numbers across **10 open-weight models (`3B` to `70B`) from 7 major model families**.

---

## 0. First: What Does an LLM Actually Do?

An LLM (Large Language Model) is a giant set of stored numbers called **weights**.

When you type a prompt, the computer runs the same loop over and over (for example, 28 layers in `Llama-3.2-3B` or `Qwen2.5-7B`):

1. **Read weights from memory (RAM or GPU VRAM).**
2. **Multiply** each weight by an input number (**activation**), and **add** the results together (**matrix multiply**, GEMM or GEMV).
3. **Rotate position angles** (RoPE) so the model knows word order.
4. **Save past words in short-term memory** (the **KV cache**).
5. **Apply curve functions** (`Softmax` and `SiLU`) to pick important words and features.
6. **Repeat** for every single output word.

On everyday laptops, phones, and even datacenter GPUs, **memory bandwidth is the bottleneck**. The processor waits most of the time for weights and KV cache numbers to travel from RAM.

`vedic-llama.cpp v1.0.0` attacks this bottleneck — and prepares for future zero-multiplier AI chips — using classical Vedic math structures paired with modern ML proofs.

---

## 1. Outlier Smoothing (`--vedic-rotate` & `--vedic-rotate-postnorm`)
**Vedic Rule:** *Saṅkalana-Vyavakalanābhyām* ("By addition and by subtraction")

### What the Math Did Before
- AI weights and activations have a few giant numbers called **outliers** (spikes), such as `[100, 1, -2, 1]`.
- When you shrink these numbers into small 4-bit or 2-bit bins, the giant `100` sets a coarse step size for the whole group and crushes all small numbers (`1, -2, 1`).

### What `vedic-llama.cpp` Does After
- Mixes blocks of numbers using a **Fast Walsh-Hadamard Transform (FWHT)** that uses **only additions and subtractions** (zero multiplications inside the butterfly):
  - `[100, 0, 0, 0]` → **`[50, 50, 50, 50]`**.
- Because FWHT is **orthogonal**, `(Q·x) · (Q·w) = x · w` cancels out completely!
- **`--vedic-rotate`:** Fuses pre-RMSNorm weights offline for zero-overhead residual rotation.
- **`--vedic-rotate-postnorm`:** Universal post-norm FWHT that works on **any** architecture (including QK-norm and post-norm models), automatically using Parseval-exact `B = 16` sub-block smoothing on 16-element `VQ2_H`/`VQ3_H` presets so `imatrix` importance weights stay 100% intact across sub-blocks.

### Real Measured Results (5 Model Families Tested)
- Peak-to-average spike ratio dropped **4.52×** (`13.48× → 2.99×`).
- Exact offline rotation Identity Gate passed across **all 5 tested families** on official WikiText-2:
  - `Llama-3.2-3B-Instruct` (`FP16`): **`8.3524` vs. `8.3529`** (`|ΔPPL| = 0.0005`).
  - `Qwen2.5-7B-Instruct` (`Q8_0`, QKV biases): **`7.4963` vs. `7.4931`** (`|ΔPPL| = 0.0032`).
  - `Mistral-7B-Instruct-v0.3` (`Q8_0`): **`7.5966` vs. `7.5934`** (`|ΔPPL| = 0.0032`).
  - `Llama-3.1-8B-Instruct` (`Q8_0`, untied 128k vocab): **`8.5664` vs. `8.5773`** (`|ΔPPL| = 0.0109`).
  - `Qwen3-8B` (`Q8_0`, QK-norm): **`11.4444` vs. `11.4642`** (`|ΔPPL| = 0.0198`).

---

## 2. Long-Context Memory Compression (`kv_nq4_h` & `kv_nq2_h` + Automatic `[Vedic KV Guard]`)
**Vedic Rules:** *Nikhilam* ("All from a nearby base") + *Ānurūpyeṇa* + *Vyaṣṭisamaṣṭiḥ* ("Specific vs. general")

### What the Math Did Before
- Standard `f16` KV cache eats `1,792 MiB` at 16k words on a 3B model and crashes a 24 GB Mac at 64k words on a 14B model.
- Stock `q4_0` KV measures every block from `0`, loses `+6.72 dB` SNR on spikes, and **collapses completely (`2493.2` PPL!)** on `Qwen2.5-7B` (`GQA 7:1` with giant `±120` RoPE `attn_k.bias`).

### What `vedic-llama.cpp` Does After
1. Smooths each head with zero-multiply FWHT (on CPU, Metal, Vulkan, or CUDA/ROCm).
2. Stores one local center `base` per 128 numbers plus tiny signed offsets (`kv_nq4_h` = **4.25 bpw / 3.76× smaller**; `kv_nq2_h` = **2.25 bpw / 7.11× smaller**), factoring attention dots as `base * sum(q) + d * sum(q * delta)`.
3. **Automatic `[Vedic KV Guard]` (*Vyaṣṭisamaṣṭiḥ*):** At model load time, automatically detects high-GQA (`≥ 6:1`) models with extreme RoPE `attn_k.bias` (`> 24.0`, such as `Qwen2.5-7B`) and guards `K` at `q8_0` while keeping `V` compressed in `kv_nq4_h` / `kv_nq2_h` (`2.51×–2.98×` KV compression, zero user flags required!).

### Real Measured Results
- **Cross-Model KV Quality (`-c 2048 -ngl 99 -fa on`, `Q4_K_M` weights):**
  - `Mistral-7B-Instruct-v0.3`: `f16` `4.90` → **`kv_nq4_h` `4.94` (`+0.04`)** → **`kv_nq2_h` `5.70` (`+0.80` at 7.11×)**.
  - `Qwen2.5-7B-Instruct` (`GQA 7:1`): `f16` `5.37` | **stock `q4_0`: `2493.21` (broken!)** → **`kv_nq4_h` `5.42` (`+0.04`!)** → **`kv_nq2_h` `5.67` (`+0.29`!)**.
  - `Llama-3.1-8B-Instruct`: `f16` `5.88` → **`kv_nq4_h` `5.95` (`+0.07`)**.
  - `Qwen3-8B` (`QK-norm`): `f16` `7.49` → **`kv_nq4_h` `7.57` (`+0.08`)**.
  - `Gemma-3-4B-IT` (`d_head=256`): `f16` `12.33` → **`kv_nq4_h` `12.67` (`+0.34`)**.
- **24 GB Mac "Impossible Context" Proof (`Qwen2.5-14B-Instruct` @ `65,536` & `131,072` tokens):**
  - Stock `Q4_K_M + f16 KV @ 65,536`: **Crashed in 6.0 seconds**.
  - **Vedic `laptop-8gb + kv_nq4_h @ 65,536`:** **Ran in `8.38 GiB` RAM (`0 MiB` swap)** and **retrieved the exact hidden passkey (`VEDIC-32K-749281`)** inside a 32k haystack!
  - **Vedic `laptop-8gb + kv_nq2_h @ 131,072`:** **Completed a full 128k context** in **`8.64 GiB` RAM (`0 MiB` swap)**.

---

## 3. Sub-3-Bit Weights Across Every CPU & GPU (`VQ2_H`, `VQ3_H`, `VTQ1_5_H`, `VEDIC_LUT`)
**Vedic Rules:** *Nikhilam* base-offset + *Yāvadūnam* weighted scale solver + *Pūraṇāpūraṇābhyām* mean completion

### What the Math Did Before
- Standard `Q4_K_M` (`4.5–4.9 bpw`) is too big for 8 GB laptops (`8B` = `4.58 GiB`) or 24 GB Macs (`32B` = `18.49 GiB`, crashes Metal GPU).
- Standard `Q2_K` (`2.625 bpw`) uses complex bit-shifting that runs slow on GPUs and loses accuracy when a single super-weight clips a 256-weight block.

### What `vedic-llama.cpp` Does After
1. **16-Element *Nikhilam* Base-Offset Sub-Blocks + Weighted *Yāvadūnam* / *Pūraṇāpūraṇābhyām* Solver:**
   - `VQ2_H` (`84B/256 = 2.625 bpw`) and `VQ3_H` (`116B/256 = 3.625 bpw`) pack weights in lane-interleaved planes (`w = (d*sc)*q - (dmin*mn)`) with non-zeroing importance-weighted super-scales and closed-form mean-offset refinement.
   - `VTQ1_5_H` (`1.75 bpw`) packs 5 balanced ternary digits `{-1, 0, +1}` per byte (`3^5 = 243 < 256`).
2. **Universal Hardware Acceleration (Every CPU & Every GPU):**
   - **CPU:** `4×4` & `4×1` register-blocked tiles (`I8MM`, `DOTPROD`, `NEON`, `AVX2/VNNI`, `SSSE3`) — boosting `Llama-3.2-3B` `laptop-8gb` CPU `pp128` prefill by **`+40.1%` (`117.15 → 164.09 t/s`)** and beating `Q2_K` CPU decode by **`+11.4%`** on `Qwen2.5-7B` (`34.28 vs 30.76 t/s`), plus a pure **zero-multiplier 16-entry `VEDIC_LUT`** (`VPSHUFB`/`TBL`) for older PCs & SBCs.
   - **GPU:** Native kernels on **Universal Vulkan** (Intel/AMD/Adreno/Mali/NVIDIA), **NVIDIA CUDA / AMD ROCm** (`__dp4a`), and **Apple Metal** (`uint16_t` zero-shift FMA).

### Real Measured Results Across 9 Models (`3B → 32B` on 24 GB Apple M4 Pro)

| Model | Stock `Q4_K_M` (GiB / PPL / GPU t/s) | Stock `Q2_K` (GiB / PPL / GPU t/s) | **Vedic `laptop-8gb`** (GiB / PPL / GPU t/s) | **Vedic `laptop-16gb`** (GiB / PPL / GPU t/s) | GPU Speedup vs `Q2_K` (`l8` / `l16`) |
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

---

## 4. Smart Per-Layer Bit Budgets (`--vedic-preset`)
**Vedic Rule:** *Vyaṣṭisamaṣṭiḥ* ("Specific parts vs. the general whole")

- Protects proportional early (`n_layer / 8`) and final 2 super-weight `ffn_down` blocks, untied `output.weight` (`Q4_K`/`Q6_K`), high-GQA `attn_v`, and edge layers while packing bulk `attn_q/k` and `ffn_gate/up` into compact `VQ2_H`.
- **`Qwen2.5-32B-Instruct` on 24 GB Mac:** Stock `Q4_K_M` (`18.49 GiB`) **crashed with Metal Out-Of-Memory**; Vedic `laptop-16gb` (`11.84 GiB`, **`5.93` PPL vs `Q2_K` `6.65`**, `12.14 t/s`) and `laptop-8gb` (`10.71 GiB`, `13.38 t/s`) ran **100% on GPU with `0 MiB` swap**, including live 16k-context code generation.
- **`Llama-3.3-70B-Instruct` (`141 GB` FP16) in 24 GB RAM:** `ternary-native` shrank 70.6B weights **9.4× to `15.06 GiB`** (`16.46 GiB` RSS, `0 MiB` swap growth).

---

## 5. Skipping Near-Zero FFN Columns (`llama-vedic-calibrate` + `--vedic-sparse`)
**Vedic Rule:** *Vilokanam* ("By mere observation")

- Calibrates per-layer post-SwiGLU cutoffs `tau_l` in ~9 seconds, protects super-weight `ffn_down` layers in `Q4_K`, and repacks remaining `ffn_down` matrices into column-strip `VQ2_S` (`18B / 64 weights`) across **CPU (NEON/AVX2), Metal, Vulkan, and CUDA/ROCm**.
- **Measured Result:** Isolated `ffn_down` kernel runs **1.76× faster** (`40.0%` DRAM reads skipped); super-weight protection cut `Llama-3.2-3B` 40%-sparse PPL **3.4× (`59.42 → 16.79–17.30` PPL)** at `1.15 GiB` disk size.

---

## 6. Draft-Free Self-Speculative Decoding (`--vedic-self-spec` in CLI & `llama-server`)
**Vedic Rule:** *Lopanasthāpanābhyām* ("By elimination and retention")

- Temporarily skips upper-middle FFN blocks (keeping 100% of attention induction heads active!) inside the **same loaded model** to draft candidate tokens, then batch-verifies them losslessly using an **8-slot zero-rebuild child-scheduler graph cache** (`0` extra VRAM, `0` graph reallocations, auto-throttling when acceptance `< 45%`).
- **Measured Result:** **100% bit-for-bit identical greedy output** on GPU (`610/610` chars on `Qwen2.5-7B`, `608/608` chars on `Llama-3.2-3B`) and `48/48` E2E CTest parity across CPU & GPU, available in both `llama-completion` and `llama-server`.

---

## 7. Live Silent Hardware Error Detection & Repair (`--abft`)
**Vedic Rule:** *Guṇitasamuccayaḥ* ("The product of sums equals the sum of products")

- Checks GEMM column/row checksums against Higham adaptive rounding bounds and repairs single floating-point bit-flips in-flight (`C[i*, j*] += (c_hat[j*] - c[j*])`).
- **Measured Result:** **0 / 1,000 false positives**, **1,000 / 1,000 errors healed**, and **`0.0000` WikiText-2 PPL drift** (`12.0846 == 12.0846`) on `Llama-3.2-3B` under a live **25% bit-flip attack** across all 28 layers.

---

## 8. Multiplier-Free Custom AI Chip Math + SystemVerilog RTL (`--vedic-mac`, `--vedic-rope`, `--vedic-sfu`)
**Vedic Rules:** *Nikhilam* (`{1, 1.5, 2}`), *Dvandvayoga* (Duplex), *Baudhāyana* Pythagorean Triples, *Bījāṅka* (Digital Root)

- **`--vedic-mac nikhilam3_bf16` (`vedic_nikhilam3_mac.sv`):** Approximates mantissa products via nearest `{1.0, 1.5, 2.0}` shift-add anchors (`A*b + B*a - A*B`) with **zero hardware multipliers** → **`12.0823` PPL vs `12.0846` exact FP16** (**16.7× closer than L-Mul** `12.0461`), verified **26,745 / 26,745 (`100.000%`) bit-for-bit** against C `libggml-base`.
- **`vedic_duplex_squarer.sv` (*Dvandvayoga*):** Folded exact binary squarer cutting AND gates by **52.1%–56.2%**.
- **`--vedic-rope triple|bhaskara` & `--vedic-sfu pade`:** Table-free unit-norm RoPE and rational Softmax/SiLU within **`±0.0001` PPL** of exact FP16.
- **`vedic_bijanka_checker.sv` (*Bījāṅka*):** Divider-free `mod 15` ALU residue checker catching **10,000 / 10,000 (100%)** single-bit faults with **0** false positives.

---

## 9. One-Glance Cheat Sheet (`vedic-llama.cpp v1.0.0`)

| Area | Before (Standard LLM) | After (`vedic-llama.cpp v1.0.0`) | Proven Result (`10` Real Models `3B–70B` + 4 GPU/CPU Backends + RTL) |
|---|---|---|---|
| **OS & GPU Support** | Platform-specific research forks | Universal CPU + **Vulkan** + **CUDA/ROCm** + **Metal** | `10/10` CTests + `197/197` Vulkan SPIR-V + `5/5` CUDA `__dp4a` parity |
| **Spikes / Outliers** | Giant spikes ruin compression | Zero-mul FWHT (`--vedic-rotate` & `--vedic-rotate-postnorm`) | `4.52×` lower peak/RMS; **5/5 families pass Identity Gate** (`\|ΔPPL\| ≤ 0.02`) |
| **Long-Context KV** | `f16` KV OOMs `14B @ 64k`; `q4_0` breaks `Qwen2.5-7B` (`2493` PPL) | `kv_nq4_h` (3.76×) / `kv_nq2_h` (7.11×) + auto `[Vedic KV Guard]` | **`Qwen2.5-7B` `5.42` PPL** (`+0.04` vs `f16`!); **`14B @ 64k` exact 32k NIAH (`8.38 GiB`, `0` swap)** & **128k fit** |
| **Size & Speed** | `Q2_K` slow & lossy; **32B `Q4_K_M` OOMs** 24 GB Mac | Weighted *Nikhilam* `VQ2_H`/`VQ3_H` presets + `4×4` CPU + GPU kernels | **`+25.4%` to `+42.8%` faster GPU decode than `Q2_K`** (`9/9` models, beats `Q4_K_M` too!); **`+40.1%` CPU `pp128`**; **32B @ 16k 100% on 24 GB GPU** |
| **Sparse FFN** | Reads 100% of `ffn_down` from RAM | Super-weight guard + column-strip `VQ2_S` (CPU/Metal/Vulkan/CUDA) | **1.76×** isolated speedup, **40% DRAM skipped**, **3.4× lower sparse PPL (`59.4 → 17.3`)** |
| **Self-Speculation** | Needs 2nd draft model in RAM | `--vedic-self-spec` in CLI & `llama-server` (8-slot graph cache) | **100% identical** GPU greedy output, **0 extra RAM**, **0 graph reallocs** |
| **Silent Bit-Flips** | Unnoticed corruption | Higham-bounded `--abft correct` | **100% healed**, **`0.0000` PPL drift** under 25% live attack |
| **AI Chip Math** | Big FP multipliers + trig/exp ROMs | 0-mul `Nikhilam-3` + Duplex + Triples + Padé + Bījāṅka RTL | **`12.0823` vs `12.0846`** PPL (**16.7×** closer than L-Mul); **26,745/26,745** RTL bit-exact |
