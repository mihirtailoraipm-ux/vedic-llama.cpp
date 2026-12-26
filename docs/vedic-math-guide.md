# What LLM Math Did Before vs. What `vedic-llama.cpp` Does Now (ASD-STE100 Plain English)

> **Purpose:** This document explains every math change in `vedic-llama.cpp` in simple, plain English (ASD-STE100 style). It shows how a standard LLM calculates today (**Before**) and how `vedic-llama.cpp` calculates (**After**), with small hand examples and real test numbers from `Llama-3.2-3B-Instruct` (3.21 billion weights).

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

### Real Measured Result (`Llama-3.2-3B-Instruct`)
- Peak-to-average spike ratio dropped **4.52×** (`13.48× → 2.99×`).
- Exact FP16 text error stayed identical: **`8.3524` (stock) vs. `8.3529` (rotated)** on CPU (`+0.006%`), and **`10.3267` vs. `10.3278`** on Apple Metal GPU (`+2.5%` time).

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

### Real Measured Result (`Llama-3.2-3B-Instruct`, 16k Context)
- `f16` KV RAM: `1,792.0 MiB` (`PPL = 8.3524`).
- **`kv_nq4_h` KV RAM:** **`476.0 MiB`** (**3.76× smaller**, 28 MiB smaller than stock `q4_0`) with **`PPL = 8.5097`**.
- **`kv_nq2_h` KV RAM:** **`252.0 MiB`** (**7.11× smaller** — saves **1.54 GiB** at 16k context) with **`PPL = 15.2614`**.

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

### Real Measured Result (`Llama-3.2-3B-Instruct`, v1.1 on Apple M4 Pro CPU & Metal GPU `-ngl 99`)
- **Perplexity (Official WikiText-2):**
  - Stock `Q2_K` (`1.26 GiB`): `16.35` (no `imatrix`) / `14.45` (with `imatrix`).
  - **Vedic v1.1 `laptop-8gb` (`1.12 GiB`, 11.1% smaller):** **`16.28`** / **`14.06`** (**beats stock `Q2_K` on both!**).
  - **Vedic v1.1 `laptop-16gb` (`1.23 GiB`, 2.4% smaller):** **`14.50`** / **`12.85`** (**-1.60 to -1.85 PPL better than stock `Q2_K`!**).
- **Speed (`llama-bench` on Apple M4 Pro):**
  - **Apple Metal GPU (`-ngl 99`, `tg128`):** `laptop-8gb` hits **`104.13 tokens/sec`** and `laptop-16gb` hits **`101.59 tokens/sec`** — **+24% to +27.5% faster than stock `Q2_K` (`81.66 t/s`)** and **+6% to +8.8% faster than stock `Q4_K_M` (`95.75 t/s`)**!
  - **CPU-only (`-ngl 0 -t 8`, `tg64`):** `laptop-8gb` (`70.49 t/s`) and `laptop-16gb` (`70.66 t/s`) are **+7.1% to +7.3% faster than stock `Q2_K` (`65.83 t/s`)**.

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

### Real Measured Result (`Llama-3.2-3B-Instruct`, v1.1)
- `laptop-8gb`: **`5.99 GiB → 1.12 GiB`** (**5.35× smaller** than FP16, **11.1% smaller** than `Q2_K`, **lower PPL**, **+27.5% faster on Metal GPU**).
- `laptop-16gb`: **`5.99 GiB → 1.23 GiB`** (**4.87× smaller** than FP16, **2.4% smaller** than `Q2_K`, **-1.60 to -1.85 better PPL**, **+24.4% faster on Metal GPU**).
- Protecting `blk.0..2.ffn_down` super-weights plus 16-element *Nikhilam* base offsets drops `laptop-16gb` WikiText-2 PPL all the way from `111.5 → 39.9 → 14.50` (`12.85` with `imatrix`)!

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

| Area | Before (Standard LLM) | After (`vedic-llama.cpp`) | Proven Result (Real 3B / RTL) |
|---|---|---|---|
| **Spikes / Outliers** | Giant spikes ruin compression | Zero-multiply FWHT smooths spikes | `4.52×` lower peak/RMS; `0.006%` FP16 PPL diff |
| **16k KV Memory** | `1,792 MiB` (`f16`) | Base + offset (`kv_nq4_h` / `kv_nq2_h`) | **`476 MiB` (3.76×)** @ `8.51` PPL; **`252 MiB` (7.11×)** |
| **Model Size & Speed** | `5.99 GiB` FP16 / `1.26 GiB` `Q2_K` (`81.7 t/s` GPU) | 16-elem *Nikhilam* `VQ2_H`/`VQ3_H` presets + native Metal GPU | **`1.12–1.23 GiB`** @ **`101.6–104.1 t/s` GPU** (+24–28% faster & lower PPL than `Q2_K`!) |
| **Zero-ish FFN Work** | Reads 100% of `ffn_down` from RAM | Column strips (`VQ2_S`), skips 40% below `tau_l` | **1.76×** isolated kernel speedup, **40% DRAM skipped** |
| **Token Drafting** | 1 token/pass or second draft model in RAM | Skip middle FFNs inside same model + batch check | **100% identical** greedy output, **0 extra RAM** |
| **Silent Bit-Flips** | Unnoticed corruption | Higham-bounded row/col checksums + live fix | **100% healed**, **`0.0000` PPL drift** under 25% attack |
| **AI Chip Math** | Big FP multipliers + trig/exp tables | 0-mul `Nikhilam-3` + Duplex + Triples + Padé + Bījāṅka | **`12.0823` vs `12.0846`** PPL (**16.7×** closer than L-Mul); **26,745/26,745** RTL bit-exact |
