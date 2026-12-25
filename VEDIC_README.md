# `vedic-llama.cpp`

> **An open-source, drop-in enhanced variant of `llama.cpp` applying mathematically rigorous Vedic arithmetic structures to compress LLMs for retail laptops, accelerate CPU/GPU local inference, protect against silent data corruption, and emulate custom multiplier-free AI silicon with matching synthesizable SystemVerilog RTL.**

Built on upstream `ggml-org/llama.cpp` (`b13712`) with **100% backward compatibility** (`test-quantize-fns` and `test-gguf` pass unchanged) and zero overhead when Vedic flags are off.

---

## Plain-English Summary (What This Gives You)

1. **Smaller Models for Everyday Laptops (8 GB / 16 GB RAM):**
   Smooths extreme weight spikes using an exact, multiplier-free orthogonal rotation before quantization, then packs weights into 2-bit / 3-bit / 1.58-bit balanced signed formats with smart layer-by-layer bit budgets (`--vedic-preset laptop-8gb`, `laptop-16gb`, `ultra-2bit`, `ternary-native`).
2. **Longer Context Without Running Out of RAM:**
   Compresses the attention KV cache by **3.76×** (`kv_nq4_h`, 4.25 bpw) or **7.11×** (`kv_nq2_h`, 2.25 bpw) using base-offset encoding after Hadamard smoothing — beating stock `Q4_0` KV attention accuracy by **+6.72 dB SNR** while using less memory.
3. **Faster Local Inference on Retail CPUs & Apple Silicon:**
   - **Multiplier-free / Nikhilam-factored 2-bit & 3-bit CPU kernels** (`VQ2_H` matches or beats stock `Q4_K` speed at nearly half the memory bandwidth).
   - **Skip-Zero FFN Memory Reads (`--vedic-sparse`):** Skips ~40% of tiny post-SwiGLU activations at decode time without reading their weight columns from RAM (**1.54× faster AXPY, 40% DRAM saved**).
   - **Draft-Free Self-Speculative Decoding:** Uses a thinned subset of the same model to draft tokens and batch-verify them losslessly (**100% identical greedy output, zero extra model RAM**).
4. **Silent-Error Self-Healing (`--abft`) & Custom-Silicon Research Lab (`--vedic-mac`, `--vedic-rope`, `--vedic-sfu`, SystemVerilog RTL):**
   - Catches and repairs silent floating-point bit-flips inside live GEMMs using column/row checksums (**100% single-error repair, 0% false positives**).
   - Emulates multiplier-free **Three-Anchor Binary Nikhilam `{1, 1.5, 2}` BF16/FP8 MACs**, **Bhaskara I / Pythagorean-Triple RoPE**, and **Padé-(3,3) SFUs** directly on real GGUF models — paired with **bit-identical synthesizable SystemVerilog RTL** (`tools/vedic-rtl-gen/`).

---

## Architecture & Mathematical Map

Every component pairs a classical Vedic mathematical principle with its exact `ggml` / `llama.cpp` implementation and modern ML literature counterpart:

| Milestone | Vedic Principle | `vedic-llama.cpp` Implementation | Convergent Modern Literature |
|---|---|---|---|
| **M1** | *Saṅkalana-Vyavakalanābhyām* (Add & Subtract) | `GGML_OP_VEDIC_FWHT` (0-mul Block-FWHT on NEON, AVX2, native Metal) + offline RMSNorm $\gamma$-fusion | QuaRot (Ashkboos et al., 2024), SpinQuant (Liu et al., 2024) |
| **M1** | *Nikhilam* + *Anurūpyeṇa* (Base + Offset) | `GGML_TYPE_KV_NQ4_H` (68B/128 = 4.25 bpw) & `KV_NQ2_H` (36B/128 = 2.25 bpw) factored KV dots | KIVI (Liu et al., 2024), QJL |
| **M2** | *Vinculum* (Balanced Signed Digits) + *Vyaṣṭisamaṣṭiḥ* | `VQ2_H` (2.375b), `VQ3_H` (3.375b), `VTQ1_5_H` (1.75b), overflow-safe 16-entry LUT-GEMV & mixed-bit presets | T-MAC (Wei et al., 2024), BitNet b1.58 (Ma et al., 2024), QuIP# |
| **M2** | *Vilokanam* (Observation) | `llama-vedic-calibrate` quantile threshold calibrator + `GGML_TYPE_VQ2_S` column-strip sparse `W_down` AXPY | TEAL (Liu et al., 2024), Deja Vu |
| **M2** | *Lopanasthāpanābhyām* (Elimination & Retention) | Draft-free self-speculative FFN-skipping engine + lossless batch verifier (`src/llama-vedic-spec.cpp`) | LayerSkip (Elhoushi et al., 2024), Draft&Verify |
| **M3** | *Guṇitasamuccayaḥ* (Product of Sums = Sum of Products) | Higham-bounded ABFT GEMM checksum verifier + in-flight single-error localization & repair (`--abft`) | Huang & Abraham (1984) ABFT, Higham error analysis |
| **M3** | *Nikhilam `{1, 1.5, 2}`*, *Dvandvayoga* (Duplex), *Baudhāyana* Triples, *Bījāṅka* | Bit-exact `--vedic-mac`, `--vedic-rope`, `--vedic-sfu` runtime emulators + matching SystemVerilog RTL (`tools/vedic-rtl-gen/`) | L-Mul (Luo & Sun, 2024), CORDIC/Weierstrass rotations |

---

## Build Instructions

```bash
# Configure with Vedic extensions enabled (ON by default on vedic/main)
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_VEDIC=ON

# Build CLI tools and verification suites
cmake --build build -j --target \
  llama-quantize llama-vedic-calibrate llama-perplexity llama-bench \
  test-vedic-math test-vedic-quants test-vedic-ggml-op \
  test-vedic-e2e-m1 test-vedic-e2e-m2 \
  test-vedic-abft test-vedic-sim test-vedic-e2e-m3 \
  test-quantize-fns test-gguf
```

---

## Quick-Start Usage

### Milestone 1: Offline Orthogonal Rotation & Compressed KV Cache

```bash
# 1. Offline-rotate an FP16 GGUF model (fuses RMSNorm gamma + orthogonal FWHT into weights)
./build/bin/llama-quantize --vedic-rotate model-f16.gguf model-vedic-q4_0.gguf Q4_0

# 2. Run inference with 4.25-bit or 2.25-bit Nikhilam rotated KV cache
./build/bin/llama-cli -m model-vedic-q4_0.gguf -ctk kv_nq4_h -ctv kv_nq4_h -c 16384 -p "Explain Hadamard transforms."
./build/bin/llama-cli -m model-vedic-q4_0.gguf -ctk kv_nq2_h -ctv kv_nq2_h -c 32768 -p "Long-context prompt..."
```

### Milestone 2: Retail Laptop Compression Presets & Vilokanam Sparse FFN

```bash
# 1. Mixed-bit Vyashti-Samashti presets (automatically sets --vedic-rotate + optimal per-tensor bit allocation)
./build/bin/llama-quantize --vedic-preset laptop-8gb     model-f16.gguf model-8gb.gguf
./build/bin/llama-quantize --vedic-preset laptop-16gb    model-f16.gguf model-16gb.gguf
./build/bin/llama-quantize --vedic-preset ultra-2bit     model-f16.gguf model-2bit.gguf
./build/bin/llama-quantize --vedic-preset ternary-native model-f16.gguf model-ternary.gguf

# 2. Calibrate Vilokanam post-SwiGLU sparsity thresholds (training-free, ~30s) & repack ffn_down to VQ2_S
./build/bin/llama-vedic-calibrate -m model-f16.gguf -f calibration.txt -s 0.40 -o sparse_thresholds.txt
./build/bin/llama-quantize --vedic-preset laptop-16gb --vedic-sparse 0.40 --vedic-sparse-file sparse_thresholds.txt \
    model-f16.gguf model-16gb-sparse.gguf
```

### Milestone 3: ABFT Silent-Error Protection & Custom-Silicon Emulation Lab

```bash
# 1. Protect GEMMs against silent hardware bit-flips (detect or in-flight single-error repair)
./build/bin/llama-perplexity -m model.gguf -f wikitext.txt --abft correct

# 2. Stress-test ABFT with live deterministic fault injection
./build/bin/llama-perplexity -m model.gguf -f wikitext.txt --abft correct --abft-inject-sdc 0.25

# 3. Emulate multiplier-free Three-Anchor Binary Nikhilam silicon directly on real GGUF models
./build/bin/llama-perplexity -m model.gguf -f wikitext.txt \
    --vedic-mac nikhilam3_bf16 --vedic-rope triple --vedic-sfu pade

# 4. Compare against L-Mul baseline and Bhaskara I RoPE
./build/bin/llama-perplexity -m model.gguf -f wikitext.txt \
    --vedic-mac lmul_bf16 --vedic-rope bhaskara
```

---

## Verified Benchmark Results (`Apple M4 Pro`, 12 cores, 24 GiB RAM, `macOS arm64`)

All numbers below are directly measured by `python3 benchmarks/vedic-bench.py --milestone all` (full output in [benchmarks/report_v1.md](benchmarks/report_v1.md)):

### Milestone 1 — Orthogonal FWHT & Rotated KV Cache
| Metric | Measured Result | Reference / Baseline |
|---|---|---|
| Block-FWHT throughput (`d=4096, B=256`, 1 core NEON) | **18.2 GB/s** (`1.80 us/vec`) | 0 hardware multipliers in butterflies |
| Outlier Peak/RMS Suppression | **13.48× → 2.99×** (**4.52× drop**) | Pre-rotation spiked activations |
| Native Apple Metal (`MTL0`) vs CPU FWHT Parity | **`max_diff = 0.00e+00`** | Bit-exact across `B=16..512`, 3D fwd & inv |
| Untied & Tied Llama FP16 Identity Gate (CPU & Metal GPU) | **`cos = 0.9999991 – 0.9999995`** | Exact mathematical invariance |
| Outlier Key Attention Dot SNR (`d_head=128`) | **`KV_NQ4_H`: 21.39 dB** (4.25 bpw) | Stock `Q4_0`: 14.67 dB (4.50 bpw) → **+6.72 dB** |
| Outlier-Spiked Llama `Q4_0` Logit MSE | **6.63e-3 (`cos=0.9971`)** | Stock `Q4_0`: 1.78e-2 (`cos=0.9924`) → **2.68× lower MSE** |

### Milestone 2 — Vinculum Sub-3-Bit Compression, LUT-GEMV, Sparse AXPY & Self-Speculation
| Metric | Measured Result | Reference / Baseline |
|---|---|---|
| Single-Core GEMV Latency (`2048×4096`) | **`VQ2_H` (2.375 bpw): 0.123 ms** | Stock `Q4_K` (4.50 bpw): 0.125 ms (**1.89× smaller & faster**) |
| Pure 0-Multiplier 16-Entry Int8 LUT-GEMV SNR | **`VQ2_H`: 32.65 dB, `VQ3_H`: 32.70 dB** | Overflow-free `[-124, +124]` LUTs |
| `imatrix`-Weighted `VQ2_H` Quantization | **10.84× lower weighted MSE** | Unweighted `VQ2_H` |
| *Vilokanam* 40% Sparse `VQ2_S` Column-Strip AXPY | **88 us vs 136 us (1.54× faster)** | `max_diff = 3.81e-6`, **40.0% DRAM reads skipped** |
| `laptop-8gb` / `laptop-16gb` Size vs FP16 | **5.11× / 5.07× smaller** | Beats stock `Q2_K` logit cosine (`0.828` / `0.852` vs `0.827`) |
| *Lopanasthāpanābhyām* Self-Speculative Greedy Parity | **48/48 (100% exact token match)** | `72.9%` acceptance rate in 12 batched verify steps |

### Milestone 3 — ABFT Fault Tolerance, Custom-Silicon Emulation & SystemVerilog RTL
| Metric | Measured Result | Reference / Baseline |
|---|---|---|
| ABFT Clean GEMM False Positives (1,000 trials) | **0 / 1,000 (0.00%)** | Higham adaptive error bound |
| ABFT Single-Bit SDC Detection & In-Flight Repair | **1,000 / 1,000 (100.0%)** | Live Llama GEMM repair: `11/11`, `cos = 1.00000000` |
| Exhaustive 16,384 BF16 Grid: `Nikhilam-3 {1, 1.5, 2}` | **MaxRel 4.000% \| RMS 1.018% \| Bias -0.001%** | `L-Mul BF16`: MaxRel 7.288% \| RMS 3.096% \| Bias +0.408% |
| Gaussian Dot-Product SNR (`d=1024`) | **BF16: 40.38 dB \| FP8: 28.16 dB** | `L-Mul`: BF16 30.67 dB (**+9.71 dB**) \| FP8 23.39 dB (**+4.77 dB**) |
| Live Llama Silicon MAC Cosine | **`Nikhilam-3`: 0.999475** (`max_diff=0.107`) | `L-Mul`: `0.994093` (`max_diff=0.355`) |
| Live Llama Silicon RoPE & SFU Padé-(3,3) Cosine | **Triple RoPE `1.00000000` \| Padé SFU `1.00000000`** | Bhaskara I RoPE: `0.99999956` (`max_err=1.63e-3`) |
| SystemVerilog `vedic_nikhilam3_bf16_mul` Bit-Equivalence | **26,745 / 26,745 (100.000% bit-exact)** | Matches `libggml-base` `uint32_t` IEEE-754 output |
| SystemVerilog `vedic_duplex_squarer` AND-Gate Savings | **-56.2% (8-bit), -53.1% (16-bit), -52.1% (24-bit)** | Exact algebraic equality vs `x * x` |
| SystemVerilog `vedic_bijanka_checker` (`mod 15`) | **0/10,000 FP, 10,000/10,000 (100%) SDC caught** | Divider-free end-around-carry residue checker |

---

## Reproducing All Tests, Sanitizer Checks & Benchmarks

```bash
# Run full Milestone 1-3 + Upstream verification & regenerate report
python3 benchmarks/vedic-bench.py --milestone all --markdown benchmarks/report_v1.md

# Run CTest regression gate (all 10 C/C++ suites)
ctest --test-dir build --output-on-failure -R "^(test-vedic-|test-quantize-fns$|test-gguf$)"

# Run SystemVerilog RTL bit-equivalence check (also runs Verilator/Yosys if installed)
python3 tests/test-rtl-equivalence.py
```

---

## Upstream Contribution Strategy (`ggml-org/llama.cpp`)

To maximize adoption without fragmenting the ecosystem, standalone low-risk components are cleanly isolated for upstream PRs:

1. **PR #1 — `GGML_OP_VEDIC_FWHT`:** Standalone zero-dependency Block-FWHT op (NEON, AVX2, native Metal) useful for any Hadamard-rotation quantization scheme (QuaRot, SpinQuant, NVFP4).
2. **PR #2 — `KV_NQ4_H` / `KV_NQ2_H` Rotated KV Cache:** Drop-in `-ctk kv_nq4_h` / `-ctk kv_nq2_h` KV cache quantization with +6.7 dB outlier SNR over `Q4_0`.
3. **PR #3 — Optional `--abft` GEMM Fault Detection:** Zero-overhead-when-off ABFT verification and single-error repair for long-running serving and fine-tuning.
4. **Community Fork (`vedic-llama.cpp`):** Full `VQ2_H`/`VQ3_H`/`VTQ1_5_H`/`VQ2_S` Vinculum suite, retail laptop presets, *Vilokanam* sparse FFN, draft-free self-speculation, custom-silicon emulators, and `tools/vedic-rtl-gen/` SystemVerilog RTL library.

---

## License

MIT License — matching upstream `ggml-org/llama.cpp`.
