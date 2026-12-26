# What LLM Math Did Before vs. What `vedic-llama.cpp` Does Now (ASD-STE100 Plain English)

> **Purpose:** This document explains every math change in `vedic-llama.cpp` in simple, plain English (ASD-STE100 style). It shows how a standard LLM calculates today (**Before**) and how `vedic-llama.cpp` calculates (**After**), with small hand examples and real test numbers across **10 open-weight models (`3B` to `70B`) from 7 major model families** (`Llama-3.2`, `Gemma-3`, `Qwen2.5`, `Llama-3.1`, `Qwen3`, `DeepSeek-R1-Distill`, and `Mistral-v0.3`).

---

## 0. First: What Does an LLM Actually Do?

An LLM (Large Language Model) is a giant set of stored numbers called **weights**.

When you type a prompt, the computer runs the same loop over and over (for example, 28 layers in `Llama-3.2-3B`):

1. **Read weights from memory (RAM).**
2. **Multiply** each weight by an input number (**activation**), and **add** the results together. This step is called a **matrix multiply** (GEMM or GEMV).
3. **Rotate position angles** (RoPE) so the model knows word order.
4. **Save past words in short-term memory** (the **KV cache**).
5. **Apply curve functions** (`Softmax` and `SiLU`) to pick important words and features.
6. **Repeat** for every single output word.

On a normal laptop, **memory speed is the bottleneck**. The processor waits most of the time for weights and KV cache numbers to travel from RAM.

`vedic-llama.cpp` attacks this bottleneck — and prepares for future low-power AI chips — using 8 classical Vedic math rules.

---

## 1. Outlier Smoothing (`--vedic-rotate`)
**Vedic Rule:** *Saṅkalana-Vyavakalanābhyām* ("By addition and by subtraction")

### What the Math Did Before
- AI weights and activations have a few giant numbers called **outliers** (spikes).
- Example 4 numbers: `[100, 1, -2, 1]`.
- When you shrink these numbers into small 4-bit or 2-bit bins, the giant `100` sets the step size for the whole group.
- All small numbers (`1, -2, 1`) get crushed to the same rough bin. The model loses accuracy.

### What `vedic-llama.cpp` Does After
- Before shrinking weights, we mix every block of 256 numbers using a **Fast Walsh-Hadamard Transform (FWHT)**.
- FWHT uses **only additions and subtractions** (zero multiplications inside the mix).
- Example on `[100, 0, 0, 0]`:
  - Stage 1 (pair add/sub): `[100, 100, 0, 0]`
  - Stage 2 (stride-2 add/sub): `[100, 100, 100, 100]`
  - Scale by `1 / sqrt(4) = 0.5`: **`[50, 50, 50, 50]`**.
- The giant spike disappears. Every number now sits in a smooth, even range.
- Because the mix is **orthogonal** (reversible), mixing the input by `Q` and the weights by `Q` cancels out completely: `(Q·x) · (Q·w) = x · w`.
- We do the weight mix **once offline** during `llama-quantize`, and fuse the RMSNorm scale weights at the same time.

### Real Measured Results (5 Model Families Tested)
- Peak-to-average spike ratio dropped **4.52×** (`13.48× → 2.99×`).
- Exact offline rotation Identity Gate passed across **every tested pre-RMSNorm architecture** on official WikiText-2:
  - `Llama-3.2-3B-Instruct` (FP16): **`8.3524` (stock) vs. `8.3529` (rotated)** on CPU (`|ΔPPL| = 0.0005`), and **`10.3267` vs. `10.3278`** on Apple Metal GPU (`+2.5%` time).
  - `Qwen2.5-7B-Instruct` (`Q8_0`, with QKV biases): **`7.4963` vs. `7.4931`** (`|ΔPPL| = 0.0032`).
  - `Mistral-7B-Instruct-v0.3` (`Q8_0`, SentencePiece 32k): **`7.5966` vs. `7.5934`** (`|ΔPPL| = 0.0032`).
  - `Llama-3.1-8B-Instruct` (`Q8_0`, untied 128k vocab): **`8.5664` vs. `8.5773`** (`|ΔPPL| = 0.0109`).
  - `Qwen3-8B` (`Q8_0`, with QK-norm): **`11.4444` vs. `11.4642`** (`|ΔPPL| = 0.0198`).

---

## 2. Long-Context Memory Compression (`KV_NQ4_H` & `KV_NQ2_H`)
**Vedic Rules:** *Nikhilam* ("All from a nearby base") + *Anurūpyeṇa* ("Proportional scaling")

### What the Math Did Before
- For every word in a long chat, the model saves a **Key (K)** and **Value (V)** vector in RAM.
- Standard `llama.cpp` stores K and V in 16-bit floats (`f16`). At 16,384 words on a 3B model, that uses **`1,792 MiB`** of RAM.
- If you compress K and V to stock 4-bit (`q4_0`), spikes distort the blocks, and every number is measured from `0`, even if the whole block sits around `+12.5`.

### What `vedic-llama.cpp` Does After
1. First, it smooths each head vector with zero-multiply FWHT (Section 1).
2. Next, it picks **one shared local base (`base`)** for every 128 numbers — the average center of the block.
3. It stores only the **small signed step (`delta`)** away from that base:
   - `x[i] = base + d * delta[i]`
   - `kv_nq4_h`: 4 bits per delta → **4.25 bits/number** (68 bytes per 128 numbers).
   - `kv_nq2_h`: 2 bits per delta (`-3, -1, +1, +3`) → **2.25 bits/number** (36 bytes per 128 numbers).
4. During attention math, it factors out the base:
   - Instead of computing `sum(q[i] * (base + d * delta[i]))` the slow way, it computes:
   - **`base * sum(q[i]) + d * sum(q[i] * delta[i])`**.

### Real Measured Results (Cross-Family KV Cache & 64k–128k Stress Tests)
- **`Llama-3.2-3B-Instruct` @ 16k Context:** `f16` KV uses `1,792.0 MiB` (`PPL = 8.35`); **`kv_nq4_h` uses `476.0 MiB` (3.76× smaller, `PPL = 8.51`)**; **`kv_nq2_h` uses `252.0 MiB` (7.11× smaller, saves `1.54 GiB`, `PPL = 15.26`)**.
- **Cross-Model Metal GPU KV Quality (`-c 2048 -ngl 99 -fa on`, Stock `Q4_K_M` weights):**
  - `Mistral-7B-Instruct-v0.3`: `f16` `4.90` → **`kv_nq4_h` `4.94` (`+0.04` PPL)** → **`kv_nq2_h` `5.70` (`+0.80` PPL at 7.11× smaller KV)**.
  - `Llama-3.1-8B-Instruct`: `f16` `5.88` → **`kv_nq4_h` `5.95` (`+0.07` PPL)** → `kv_nq2_h` `9.34`.
  - `Qwen3-8B` (`QK-norm`): `f16` `7.49` → **`kv_nq4_h` `7.57` (`+0.08` PPL)** → `kv_nq2_h` `25.79`.
  - `Gemma-3-4B-IT` (`d_head=256`): `f16` `12.33` → **`kv_nq4_h` `12.67` (`+0.34` PPL)**. *(2-bit `kv_nq2_h` is too coarse for Gemma-3's 4 KV heads + logit softcapping; use `kv_nq4_h`.)*
  - *Honest architecture note:* `Qwen2.5-7B` and `DeepSeek-R1-Distill-Qwen-7B` (which share GQA 7:1 `n_kv=4` + huge `attn_k/v` biases) degrade on **both** stock `q4_0` and `kv_nq4_h` (`>750` PPL), whereas `Qwen2.5-14B` (`n_kv=8`) and `Qwen3-8B` (`QK-norm`) work cleanly with `kv_nq4_h`.
- **24 GB Mac "Impossible Context" Proof (`Qwen2.5-14B-Instruct` @ `65,536` & `131,072` tokens):**
  - Stock `Q4_K_M + f16 KV @ 65,536` (`-ngl 99`): **Crashed in 6.0 seconds** (out of Metal memory).
  - **Vedic `laptop-8gb + kv_nq4_h @ 65,536` (`-ngl 99`):** **Ran in `8.38 GiB` RAM with `0 MiB` swap** and **found the exact hidden passkey (`VEDIC-32K-749281`)** inside a 32,000-token haystack!
  - **Vedic `laptop-8gb + kv_nq2_h @ 131,072` (`-ngl 99`):** **Allocated and finished a full 128k context window** on a 14B model in **`8.64 GiB` RAM with `0 MiB` swap**.

---

## 3. Sub-3-Bit Weights & Fast Integer/LUT Math (`VQ2_H`, `VQ3_H`, `VTQ1_5_H`, `VEDIC_LUT`)
**Vedic Rules:** *Vinculum* (balanced signed digits) + *Nikhilam* factoring + *Saṅkalana-Vyavakalanābhyām*

### What the Math Did Before
- Standard `Q4_K_M` uses **4.5–4.9 bits per weight**. A 3B model takes `1.88 GiB`; a 32B model takes ~`20 GiB` (too big for a 16 GB laptop).
- Standard `Q2_K` shrinks weights further, but its complex bit-packing runs slower on CPU (`68.4 tokens/sec` on our M4 Pro).
- Every multiply reads compressed weights, unpacks them, and multiplies them against input activations.

### What `vedic-llama.cpp` Does After
1. **16-Element *Nikhilam* Base-Offset Digits (v1.1 Upgrade):**
   - `VQ2_H` (84B / 256 = 2.625 bpw — exact same byte size as `Q2_K`): splits each 256-weight super-block into **16 tiny sub-blocks of 16 weights**, each with its own 4-bit scale `sc` and 4-bit *Nikhilam* minimum offset `mn`: `w = (d*sc)*q - (dmin*mn)` with `q in {0, 1, 2, 3}`.
   - `VQ3_H` (116B / 256 = 3.625 bpw): same 16-element asymmetric base-offset layout with 3-bit `q in {0..7}`.
   - `VTQ1_5_H` (1.75 bpw): packs 5 ternary digits **`{-1, 0, +1}`** into a single byte (`3^5 = 243 < 256`).
2. **Lane-Interleaved Packing (Zero Shuffles on CPU & Apple Metal GPU):**
   - Instead of packing 4 neighbor weights into 1 byte (which forces slow bit-shuffling), we pack 4 weights spaced 16 lanes apart into each byte.
   - Four 128-bit NEON/AVX2 loads unpack **all 256 weights** with zero shuffles; on Apple Silicon Metal GPUs (`-ngl 99`), a zero-shift `uint16_t` mask-and-FMA kernel streams all 16 sub-blocks in coalesced 64-byte bursts.
3. **Factored Nikhilam Dot Product (CPU & Metal Fast Path):**
   - Because `w = dl*q - ml`, the dot product `sum(w * a)` splits cleanly into **`dl * dot(q, a) - ml * sum(a)`**.
   - On CPU, `y.bsums[0..15]` already holds all 16 sub-block sums, so all 16 offset terms finish in just 3 SIMD instructions alongside hardware `SDOT`.
4. **Pure Zero-Multiply Lookup Table (`VEDIC_LUT`):**
   - For every 4 input activations `(a0, a1, a2, a3)`, we pre-build a 16-entry signed `int8` table of all `±a0 ± a1 ± a2 ± a3` sums using **only 8 add/subtracts** (and scaled to `|a| <= 31` so `|sum| <= 124 < 127` — guaranteed never to overflow!).
   - Multiplying weights becomes pure table lookups (`vqtbl1q_s8` / `VPSHUFB`) with **zero hardware multipliers**.

### Real Measured Results Across 9 Models (`3B → 32B`, v1.1 on Apple M4 Pro Metal GPU `-ngl 99`)

| Model | Stock `Q4_K_M` (GiB / PPL / GPU t/s) | Stock `Q2_K` (GiB / PPL / GPU t/s) | **Vedic `laptop-8gb`** (GiB / PPL / GPU t/s) | **Vedic `laptop-16gb`** (GiB / PPL / GPU t/s) | GPU Speedup vs `Q2_K` (`l8` / `l16`) |
|---|---|---|---|---|---|
| **Llama-3.2-3B-Instruct** | 1.87 / 10.65 / 95.8 | 1.26 / 14.45 / 81.7 | **1.12 / 14.06 / 104.1** | **1.23 / 12.85 / 101.6** | **+27.5%** / **+24.4%** |
| **Gemma-3-4B-IT** (`d_head=256`) | 2.32 / 15.28 / 75.3 | 1.61 / 15.99 / 65.4 | 1.35 / 17.04 / **82.0** | **1.51 / 15.92 / 81.0** | **+25.4%** / **+23.8%** |
| **Qwen2.5-7B-Instruct** | 4.36 / 6.24 / 49.1 | 2.81 / 7.50 / 38.1 | 2.64 / 8.08 / **51.3** | **2.93 / 7.44 / 48.7** | **+34.6%** / **+27.9%** |
| **Llama-3.1-8B-Instruct** | 4.58 / 7.08 / 44.3 | 2.96 / 9.45 / 37.6 | **2.78 / 9.33 / 49.7** | **3.07 / 8.48 / 47.2** | **+32.3%** / **+25.6%** |
| **Qwen3-8B** (`QK-norm`) | 4.68 / 8.89 / 43.4 | 3.06 / 9.76 / 38.3 | 2.84 / 10.60 / **48.4** | **3.15 / 9.76 / 46.3** | **+26.4%** / **+20.9%** |
| **DeepSeek-R1-Distill-Qwen-7B** | 4.36 / 21.35 / 46.1 | 2.81 / 23.87 / 39.4 | 2.64 / 26.56 / **50.9** | 2.93 / 24.79 / **48.4** | **+29.1%** / **+22.7%** |
| **Mistral-7B-Instruct-v0.3** | 4.07 / 5.91 / 46.9 | 2.54 / 6.44 / 39.4 | 2.44 / 6.63 / **52.8** | **2.65 / 6.36 / 49.4** | **+33.8%** / **+25.3%** |
| **Qwen2.5-14B-Instruct** | 8.37 / 4.11 / 24.4 | 5.37 / 6.14 / 20.8 | 5.02 / 6.81 / **27.9** | **5.54 / 5.96 / 26.2** | **+33.9%** / **+25.9%** |
| **Qwen2.5-32B-Instruct** *(0-imat)* | 18.49 / **OOM** / **OOM** | 11.47 / 6.65 / 9.4 | 10.71 / 7.30 / **13.4** | **11.84 / 5.93 / 12.1** | **+42.8%** / **+29.6%** |

- **Universal Metal GPU Speed Win (`9/9` models):** `laptop-8gb` beats stock `Q2_K` by **`+25.4%` to `+42.8%`** AND beats stock `Q4_K_M` by **`+4.5%` to `+14.4%`** on every model tested while using `3.7%–15.9%` less disk than `Q2_K`.
- **Quality Win (`8/9` models):** `laptop-16gb` matches or beats `Q2_K` perplexity on 8 of 9 models (including **`5.93` vs `6.65` on `Qwen2.5-32B`**) while running **`+20.9%` to `+29.6%` faster** on Metal GPU.

---

## 4. Smart Per-Layer Bit Budgets (`--vedic-preset`)
**Vedic Rule:** *Vyaṣṭisamaṣṭiḥ* ("Specific parts vs. the general whole")

### What the Math Did Before
- A user had to guess cryptic quantization names (`IQ2_XS`, `Q3_K_S`, `Q4_K_M`) and manually override sensitive tensors.
- Treating all layers the same wastes memory on robust middle layers or breaks the model by over-compressing fragile layers.

### What `vedic-llama.cpp` Does After
- One plain preset flag (`--vedic-preset laptop-8gb` or `laptop-16gb`) splits the model by sensitivity:
  - **Fragile parts (tiny fraction of RAM):** Protect early super-weight layers (`blk.0..2.ffn_down` in `Q4_K`), first/last 2 layers, `attn_v`, `attn_output`, and embeddings (`VQ3_H` / `Q4_K`).
  - **Robust bulk (most of the RAM):** Pack `attn_q`, `attn_k`, `ffn_gate`, and `ffn_up` into ultra-compact 2-bit `VQ2_H`.

### Real Measured Results (`3B → 70B` on a 24 GB Mac)
- **`Llama-3.2-3B-Instruct`:** `5.99 GiB → 1.12 GiB` (`laptop-8gb`, **5.35× smaller**, `104.1 t/s` Metal) and `1.23 GiB` (`laptop-16gb`, `-1.60` PPL better than `Q2_K`, `101.6 t/s` Metal).
- **`Qwen2.5-32B-Instruct` ("Impossible 32B Flagship on 24 GB Mac"):** Stock `Q4_K_M` (`18.49 GiB`) **crashed with Apple Metal Out-Of-Memory (`kIOGPUCommandBufferCallbackErrorOutOfMemory`)**. Vedic `laptop-16gb` (`11.84 GiB`, **`5.93` PPL vs `Q2_K` `6.65`**, **`12.14 t/s`**) and `laptop-8gb` (`10.71 GiB`, **`13.38 t/s`, +42.8% vs `Q2_K`**) ran **100% on Metal GPU with `0 MiB` swap**, including live **16,384-token** code generation (`8.24–9.77 GiB` RAM)!
- **`Llama-3.3-70B-Instruct` ("70B Dense Inside 24 GB RAM"):** `ternary-native` shrank the `141 GB` FP16 model **9.4× to `15.06 GiB`**, running inside 24 GB RAM at `16.46 GiB` peak RSS with **`0 MiB` swap growth** (`1.87×` faster PPL pass than `Stock Q2_K` `24.56 GiB`). *(Honest v1.1 limits logged for v1.2: 1.75-bit PTQ ternary requires BitNet-style QAT weights for text quality, and 80-layer 70B `laptop-8gb` needs `imatrix` + deeper `ffn_down`/`output.weight` protection + `kv_nq4_h` instead of 2-bit `kv_nq2_h`.)*

---

## 5. Skipping Tiny FFN Activations (`llama-vedic-calibrate` + `--vedic-sparse`)
**Vedic Rule:** *Vilokanam* ("By mere observation")

### What the Math Did Before
- Inside every FFN block, the model computes 8,192 intermediate activations (`h[0..8191]`) and multiplies them by the giant `ffn_down` matrix.
- In real text, **40% to 50% of those activations are nearly zero**.
- Standard `llama.cpp` stores `ffn_down` by rows, so it must still read **100% of the weights from RAM** even when `h[j] ≈ 0`.

### What `vedic-llama.cpp` Does After
1. **Observe Once (`llama-vedic-calibrate`):** Run a 6-second pass on sample text to find the exact per-layer cutoff `tau_l` where 40% of `|h[j]|` fall below `tau_l`.
2. **Repack by Columns (`VQ2_S`):** Store `ffn_down` in column strips (64 weights in one 16-byte SIMD load). Keep `ffn_down` input unrotated so zeros stay zero.
3. **Skip RAM Reads Live:** For each token, collect only the columns where `|h[j]| >= tau_l`, keep the 64 outputs pinned in 16 NEON CPU registers, and **never read the skipped 40% of columns from RAM**.

### Real Measured Result
- Isolated `ffn_down` kernel (`1024×2048`, 40% skipped): **`169 us → 96 us` (1.76× faster, 40.0% DRAM reads skipped)**, exact match (`max_diff = 3.34e-6`).
- Full 3B model decode: `59.1 tokens/sec` (currently FP32 unpack inside AXPY vs. hardware `SDOT` on dense layers; moving `VQ2_S` to int8 `SDOT` + Metal GPU is a v1.1 speed target).

---

## 6. Draft-Free Self-Speculative Decoding (`llama_vedic_spec_*`)
**Vedic Rule:** *Lopanasthāpanābhyām* ("By elimination and retention")

### What the Math Did Before
- During chat generation, the CPU reads all 28 layers from RAM to generate **1 word**, then reads all 28 layers again for the next word.
- Standard speculative decoding speeds this up by loading a **second, smaller draft model** into RAM — which wastes precious laptop memory.

### What `vedic-llama.cpp` Does After
1. **Eliminate (*Lopana*):** Temporarily turn off ~40% of middle FFN blocks inside the **same loaded model** to draft 4 candidate words quickly (writing only to a scratch draft KV slot).
2. **Retain (*Sthāpana*) & Batch-Verify:** Turn all 28 layers back on and check all 4 draft words together in **one batched matrix pass**.
3. **Exact Acceptance:** Accept the longest prefix that matches exact full-model probabilities (or exact argmax at `temp=0`). If acceptance drops below 45%, auto-disable drafting so it never slows down.

### Real Measured Result
- **48/48 (100%) bit-for-bit identical greedy tokens** vs. standard decoding.
- **72.9% draft acceptance** across 12 verification steps, with **zero extra model RAM**.

---

## 7. Live Silent Hardware Error Detection & Repair (`--abft`)
**Vedic Rule:** *Guṇitasamuccayaḥ* ("The product of sums equals the sum of products")

### What the Math Did Before
- On consumer laptops (no ECC RAM) or overclocked GPUs, a random bit-flip (**Silent Data Corruption / SDC**) inside a matrix multiply `C = A × B` goes completely unnoticed.
- One flipped exponent bit turns `0.5` into `1,000,000` and ruins the rest of the answer or fine-tuning run.

### What `vedic-llama.cpp` Does After
- Remember the simple algebra identity:
  - Sum each column of `A` into one tiny vector `u = sum_rows(A)`.
  - Multiply `u × B` to get the **expected column sums** `c_hat`.
  - Sum each column of the finished output `C` to get the **actual column sums** `c`.
  - In exact math, `c_hat` MUST equal `c`!
- We check `|c_hat[j] - c[j]|` against an adaptive **Higham rounding-error bound** (so normal floating-point rounding never triggers a false alarm).
- If column `j*` fails:
  - In `--abft=correct` mode, we also check row sums to find the exact broken row `i*`.
  - Then we repair that single broken cell in-flight: **`C[i*, j*] += (c_hat[j*] - c[j*])`**.

### Real Measured Result (`Llama-3.2-3B-Instruct` & 1,000-Trial Stress Test)
- Stress test: **0 / 1,000 false positives (0.00%)**, **1,000 / 1,000 (100.0%) errors detected and repaired**.
- Live 3B WikiText-2 test under **25% live bit-flip injection across all 28 layers**:
  - Exact clean FP16: **`PPL = 12.0846`**.
  - Under live 25% SDC attack with `--abft correct`: **`PPL = 12.0846`** (**`0.0000` quality drift**!).

---

## 8. Multiplier-Free Custom AI Chip Math + SystemVerilog RTL (`--vedic-mac`, `--vedic-rope`, `--vedic-sfu`)
**Vedic Rules:** *Nikhilam* (`{1, 1.5, 2}`), *Dvandvayoga* (Duplex), *Baudhāyana* Pythagorean Triples, *Bījāṅka* (Digital Root)

### What AI Chip Hardware Did Before
- Every AI chip core contains thousands of big floating-point **multipliers** (which eat most of the chip's silicon area and battery power).
- Computing squares (`x²` for RMSNorm / AdamW) uses a full `n × n` multiplier (`n²` AND gates).
- Computing RoPE (`cos`, `sin`) and activations (`exp`, `SiLU`) needs multi-cycle CORDIC units or large lookup tables.
- Recent research (`L-Mul`, Luo & Sun 2024) tried adding float bits instead of multiplying, but left a `+0.41%` bias and `7.3%` max error.

### What `vedic-llama.cpp` + `tools/vedic-rtl-gen/*.sv` Does After
1. **Zero-Multiplier MAC (`--vedic-mac nikhilam3_bf16`, `vedic_nikhilam3_mac.sv`):**
   - Every floating-point mantissa `a, b` sits between `1.0` and `2.0`.
   - Look at just the **top 2 bits** to pick the nearest anchor `A, B` in **`{1.0, 1.5, 2.0}`**.
   - Write `a = A + da`, `b = B + db`. Drop the tiny error term `da * db`:
     - **`a * b ≈ A*b + B*a - A*B`**.
   - **Hand Example:** Multiply `1.4 × 1.6`:
     - Exact answer: **`2.24`**.
     - Nearest anchor for both is `1.5` (`A = 1.5, B = 1.5`).
     - Formula: `1.5*(1.6) + 1.5*(1.4) - 2.25 = 2.40 + 2.10 - 2.25 =` **`2.25`** (only `0.45%` error!).
     - Multiplying by `1.0`, `1.5` (`x + x/2`), or `2.0` (`2*x`) uses **ONLY bit-shifts and adds — ZERO hardware multipliers!**
     - `A*B` is just a tiny 9-number constant table.
   - Inside the chip accumulator, we keep separate positive and negative totals (**Vinculum carry-save**) and subtract **once** at the end of a tile.
2. **Folded Binary Squarer (`vedic_duplex_squarer.sv` — *Dvandvayoga*):**
   - In binary `X²`, every pair `(x_i, x_j)` with `i < j` appears twice (`2 * x_i * x_j`), which is just a 1-bit left shift, and diagonal terms `x_i * x_i = x_i` need **zero AND gates**.
   - Cuts AND gates from `n²` to `n(n-1)/2` (**52.1%–62.5% fewer AND gates**) with **100% exact** outputs!
3. **Angle Rotation (`--vedic-rope triple` & `bhaskara`, `vedic_triple_rope.sv`):**
   - `triple`: Uses 16 exact unit-circle Pythagorean triples `(p²-q², 2pq)/(p²+q²)` plus one tiny exact-norm Weierstrass twist. Preserves vector length with zero trig tables.
   - `bhaskara`: Uses Bhaskara I's 629 CE formula `cos(a) ≈ (π² - 4a²) / (π² + a²)` — just one simple fraction!
4. **Activation Math (`--vedic-sfu pade`):**
   - Computes `exp(x)`, `sigmoid`, and `SiLU` using a tiny degree-(3,3) rational fraction `(even + odd) / (even - odd)` — max error `1.68 × 10⁻⁷`!
5. **Chip Error Check (`vedic_bijanka_checker.sv` — *Bījāṅka*):**
   - Digital root in binary (`mod 2^K - 1`, e.g., `mod 15`) needs **zero dividers** (just add 4-bit chunks with end-around carry).
   - Because flipping any single bit changes the value by `±2^b`, and `2^b` is never divisible by `15`, it catches **100.0% of single-bit ALU errors**.

### Real Measured Results (`Llama-3.2-3B-Instruct` & RTL Check)
- **Exact FP16 baseline:** `PPL = 12.0846`.
- **`--vedic-mac nikhilam3_bf16` (0 multipliers!):** **`PPL = 12.0823`** (`|ΔPPL| = 0.0023` — **16.7× closer to exact FP16 than L-Mul** at `12.0461`!).
- **`--vedic-rope triple` / `bhaskara` / `--vedic-sfu pade`:** **`12.0847` / `12.0845` / `12.0845`** (all within **`±0.0001` PPL** of exact FP16!).
- **RTL Bit-Exactness:** `vedic_nikhilam3_bf16_mul` matched C `libggml-base` on **26,745 / 26,745 (100.000%)** tests bit-for-bit; `vedic_duplex_squarer` was 100% exact with **-52.1% to -56.2% AND gates**; `vedic_bijanka_checker` caught **10,000 / 10,000 (100%)** single-bit faults with **0** false positives.

---

## 9. One-Glance Cheat Sheet (Before vs. After)

| Area | Before (Standard LLM) | After (`vedic-llama.cpp` v1.1) | Proven Result (`10` Real Models `3B–70B` + RTL) |
|---|---|---|---|
| **Spikes / Outliers** | Giant spikes ruin compression | Zero-multiply FWHT smooths spikes | `4.52×` lower peak/RMS; **5/5 model families pass Identity Gate** (`|ΔPPL| <= 0.02`) |
| **Long-Context KV Memory** | `f16` KV blows out 24 GB Mac on `14B @ 64k` | Base + offset (`kv_nq4_h` 3.76× / `kv_nq2_h` 7.11×) | **`<0.08` ΔPPL** on Llama-8B/Qwen3-8B/Mistral-7B; **14B @ 64k exact NIAH recall (`8.38 GiB` RSS, `0` swap)** & **128k fit (`8.64 GiB`)** |
| **Model Size & GPU Speed** | `Q2_K` slow & lossy; **32B `Q4_K_M` Metal OOMs** on 24 GB Mac | 16-elem *Nikhilam* `VQ2_H`/`VQ3_H` presets + native Metal GPU | **`+25.4%` to `+42.8%` faster Metal decode than `Q2_K`** (`9/9` models, beats `Q4_K_M` speed too!); `laptop-16gb` beats/ties `Q2_K` PPL on `8/9` models; **32B @ 16k runs 100% on 24 GB Mac GPU**; **70B `ternary-native` fits in `15.06 GiB` (9.4×)** |
| **Zero-ish FFN Work** | Reads 100% of `ffn_down` from RAM | Column strips (`VQ2_S`), skips 40% below `tau_l` | **1.76×** isolated kernel speedup, **40% DRAM skipped** |
| **Token Drafting** | 1 token/pass or second draft model in RAM | Skip middle FFNs inside same model + batch check | **100% identical** greedy output, **0 extra RAM** |
| **Silent Bit-Flips** | Unnoticed corruption | Higham-bounded row/col checksums + live fix | **100% healed**, **`0.0000` PPL drift** under 25% attack |
| **AI Chip Math** | Big FP multipliers + trig/exp tables | 0-mul `Nikhilam-3` + Duplex + Triples + Padé + Bījāṅka | **`12.0823` vs `12.0846`** PPL (**16.7×** closer than L-Mul); **26,745/26,745** RTL bit-exact |
