# `vedic-llama.cpp` Verification & Benchmark Report (Milestone: `all`)

- **Generated:** 2026-12-26 05:46:41 UTC
- **Hardware:** `Apple M4 Pro` (12 logical cores, 24.0 GiB RAM, `Darwin arm64`)
- **Suite Status:** **11/11 PASSED**

## Execution Summary

| Suite | Status | Runtime (s) | Key Verified Output |
|---|---|---:|---|
| `m1:test-vedic-math` | **PASS** | 0.094 | [PASS] Block size selection across all LLM dimensions; [PASS] Deterministic SplitMix64 signs (pos=2068/4096, layer_diff=2032/4096) |
| `m1:test-vedic-quants` | **PASS** | 1.337 | [PASS] Struct sizes verified: KV_NQ4_H=68B (4.25 bpw), KV_NQ2_H=36B (2.25 bpw); [PASS] Adversarial edge cases (zero & constant blocks) |
| `m1:test-vedic-ggml-op` | **PASS** | 1.422 | [PASS] 4-thread GGML_OP_VEDIC_FWHT round-trip (3072x8): max_err=4.77e-07; [PASS] End-to-End GGML Graph Attention Q*K^T SNR: |
| `m1:test-vedic-e2e-m1` | **PASS** | 0.244 | [PASS] FP16 Identity Gate (untied, full rot):   max_diff=4.4814e-03, cos=0.99999910; [PASS] FP16 Identity Gate (untied, ADR-003 sp): max_... |
| `m2:test-vedic-e2e-m2` | **PASS** | 0.960 | [PASS] Preset laptop-8gb    : 4.87 MiB (4.73x smaller than FP16, 1.39x smaller than Q4_K_M) \| cos=0.899612; [PASS] Preset laptop-16gb   ... |
| `m3:test-vedic-abft` | **PASS** | 0.394 | [PASS] Clean GEMM stress test: 0 / 1000 false positives (0.00%); [PASS] SDC Fault Injection (1000 trials): detected=1000/1000 (100.0%), e... |
| `m3:test-vedic-sim` | **PASS** | 0.015 | [PASS] Exhaustive 16,384 BF16 Significand Grid:; [PASS] RoPE Sweep [-4pi, +4pi] (10,001 angles): |
| `m3:test-vedic-e2e-m3` | **PASS** | 0.108 | [PASS] Live ABFT In-Flight Repair (--abft=correct --abft-inject-sdc=1.0):; [PASS] Live Silicon MAC Emulation on Llama: |
| `m3:test-rtl-equivalence` | **PASS** | 0.173 | [PASS] vedic_nikhilam3_bf16_mul: 26745/26745 (100.000%) BIT-FOR-BIT match vs libggml-base!; [PASS] vedic_duplex_squarer: exact on 256/256... |
| `upstream:test-quantize-fns` | **PASS** | 15.425 |  |
| `upstream:test-gguf` | **PASS** | 0.121 |  |

## Detailed Highlights per Suite

### `m1:test-vedic-math` (PASS, 0.094s)
```text
=== Stage 1A Test: vedic-math (Orthogonal Block-FWHT) ===
[PASS] Block size selection across all LLM dimensions
[PASS] Deterministic SplitMix64 signs (pos=2068/4096, layer_diff=2032/4096)
[PASS] SIMD (NEON/AVX2) == Scalar reference across B=2..512 (max_diff < 1e-5)
[PASS] All 4 algebraic invariants verified across d=64..14336 (incl. 3072, 5120, 13824, 14336)
[PASS] Outlier peak/RMS ratio: 13.48x -> 2.99x (4.52x suppression)
[BENCH] FWHT d=4096 (B=256): 1.765 us/vec (effective 18.6 GB/s)
ALL vedic-math TESTS PASSED!
```

### `m1:test-vedic-quants` (PASS, 1.337s)
```text
=== Stage 1A Test: vedic-quants (KV_NQ4_H & KV_NQ2_H) ===
[PASS] Struct sizes verified: KV_NQ4_H=68B (4.25 bpw), KV_NQ2_H=36B (2.25 bpw)
[PASS] Adversarial edge cases (zero & constant blocks)
[PASS] Factored Nikhilam dot-product exactness: KV_NQ4_H max_rel=9.16e-06, KV_NQ2_H max_rel=6.41e-06
[BENCH] Outlier Key Vector Reconstruction SNR (200 trials, d_head=128):
  Stock Q4_0 (4.50 bpw, unrotated): 14.77 dB  | Attention Dot SNR: 14.67 dB
  Vedic KV_NQ4_H (4.25 bpw, FWHT):  21.88 dB  | Attention Dot SNR: 21.39 dB
  Vedic KV_NQ2_H (2.25 bpw, FWHT):  10.88 dB  | Attention Dot SNR: 10.17 dB
=== Stage 2A/2B Test: Vinculum Sign-Plane Quants, LUT-GEMV & Sparse AXPY ===
[PASS] Milestone 2/v1.1 struct sizes: VQ2_H=84B (2.625b), VQ3_H=116B (3.625b), VTQ1_5_H=56B (1.75b), VQ2_S=18B (2.25b)
[PASS] Bijection exact round-trips: VQ2_H=1.83e-04, VQ3_H=4.27e-04, VTQ1_5_H=0.00e+00
[PASS] Overflow-safe 16-entry int8 LUT bounds ([-124,+124]) & negation symmetry verified
[PASS] imatrix weighted VQ2_H: weighted MSE 220.8967 -> 12.6847 (17.41x lower!)
[PASS] 16-row 0-mul LUT-GEMV vs Q8_K Nikhilam SDOT SNR: VQ2_H=32.74 dB, VQ3_H=32.68 dB
[BENCH] Single-Core GEMV (2048x4096): Stock Q4_K (4.50b) = 0.137 ms | Stock Q2_K (2.625b) = 0.194 ms | Vedic VQ2_H (2.625b) = 0.181 ms (1.07x vs Q2_K)
[PASS] Vilokanam Sparse AXPY (1024x2048, 40.0% skipped): max_diff=3.34e-06 | 165 us -> 99 us (1.67x faster, 40.0% DRAM skipped!)
ALL vedic-quants TESTS PASSED!
```

### `m1:test-vedic-ggml-op` (PASS, 1.422s)
```text
=== Stage 1B Test: GGML_OP_VEDIC_FWHT + KV_NQ4_H/KV_NQ2_H in ggml_cgraph ===
[PASS] 4-thread GGML_OP_VEDIC_FWHT round-trip (3072x8): max_err=4.77e-07
[PASS] End-to-End GGML Graph Attention Q*K^T SNR:
  GGML_TYPE_KV_NQ4_H (4.25 bpw): 26.56 dB
  GGML_TYPE_KV_NQ2_H (2.25 bpw): 15.98 dB
[PASS] Native GPU (MTL0) == CPU GGML_OP_VEDIC_FWHT across B=16..512 (3D fwd+inv): max_diff=0.00e+00
[PASS] Native GPU (MTL0) vq2_h   : mul_mat(1,4,7,64) rel_err=2.96e-04 cos_cpu=0.999975 | get_rows_err=0.00e+00
[PASS] Native GPU (MTL0) vq3_h   : mul_mat(1,4,7,64) rel_err=2.92e-04 cos_cpu=0.999963 | get_rows_err=0.00e+00
[PASS] Native GPU (MTL0) kv_nq4_h: mul_mat(1,4,7,64) rel_err=3.04e-04 cos_cpu=1.000000 | get_rows_err=0.00e+00
[PASS] Native GPU (MTL0) kv_nq2_h: mul_mat(1,4,7,64) rel_err=2.82e-04 cos_cpu=1.000000 | get_rows_err=0.00e+00
[PASS] Native GPU (MTL0) kv_nq4_h: set_rows+cpy_diff=0.00e+00 | flash_attn_ext(n_q=1,32)_diff=2.32e-05
[PASS] Native GPU (MTL0) kv_nq2_h: set_rows+cpy_diff=0.00e+00 | flash_attn_ext(n_q=1,32)_diff=1.93e-05
[BENCH] Native GPU (MTL0) GEMV (2048x4096): Q4_K=0.259 ms | Q2_K=0.253 ms | VQ2_H=0.288 ms | VQ3_H=0.287 ms
ALL GGML OP & KV GRAPH TESTS PASSED!
```

### `m1:test-vedic-e2e-m1` (PASS, 0.244s)
```text
=== Milestone 1 E2E Test: Offline Rotation Identity Gate & Rotated KV Cache ===
[PASS] FP16 Identity Gate (untied, full rot):   max_diff=4.4814e-03, cos=0.99999910
[PASS] FP16 Identity Gate (untied, ADR-003 sp): max_diff=4.1494e-03, cos=0.99999918
[PASS] FP16 Identity Gate (untied, GPU ngl=99): max_diff=4.1618e-03, cos=0.99999906
[INFO] Stock   Model + Q8_0     (untied):       max_diff=4.9455e-02, cos=0.99988338, mse=2.1703e-04
[INFO] Stock   Model + Q4_0     (untied):       max_diff=5.8496e-01, cos=0.97523262, mse=4.6323e-02
[PASS] Rotated Model + KV_NQ4_H (untied):       max_diff=6.9778e-01, cos=0.97761387, mse=4.2882e-02
[PASS] Rotated Model + KV_NQ2_H (untied):       max_diff=2.1775e+00, cos=0.74347156, mse=4.7836e-01
[PASS] Stock   Model + KV_NQ4_H (untied):       max_diff=7.1889e-01, cos=0.97848585, mse=4.1221e-02
[PASS] FP16 Identity Gate (  tied, full rot):   max_diff=2.7164e-03, cos=0.99999935
[PASS] FP16 Identity Gate (  tied, ADR-003 sp): max_diff=3.2309e-03, cos=0.99999934
[PASS] FP16 Identity Gate (  tied, GPU ngl=99): max_diff=2.5497e-03, cos=0.99999945
[INFO] Stock   Model + Q8_0     (  tied):       max_diff=2.9285e-02, cos=0.99993602, mse=1.2879e-04
[INFO] Stock   Model + Q4_0     (  tied):       max_diff=5.6021e-01, cos=0.98317945, mse=3.4060e-02
[PASS] Rotated Model + KV_NQ4_H (  tied):       max_diff=4.7646e-01, cos=0.98501579, mse=2.9898e-02
[PASS] Rotated Model + KV_NQ2_H (  tied):       max_diff=1.6647e+00, cos=0.83118120, mse=3.2859e-01
[PASS] Stock   Model + KV_NQ4_H (  tied):       max_diff=5.5057e-01, cos=0.98564630, mse=2.8683e-02
[BENCH] Outlier-Spiked Llama Q4_0 Fidelity (vs FP16 exact):
  Stock Q4_0:         MSE=1.7772e-02 | max_diff=0.3365 | cos=0.992371
  Vedic-Rotated Q4_0: MSE=6.6280e-03 | max_diff=0.2271 | cos=0.997136 (2.68x lower MSE!)
ALL MILESTONE 1 E2E IDENTITY & KV GATES PASSED!
```

### `m2:test-vedic-e2e-m2` (PASS, 0.960s)
```text
=== Milestone 2 E2E Test: Presets, Vilokanam Sparse VQ2_S & Self-Speculative ===
[INFO] Baseline FP16: 23.04 MiB | Stock Q4_K_M: 6.79 MiB (cos=0.976325) | Stock Q2_K: 4.33 MiB (cos=0.827797)
[PASS] Preset laptop-8gb    : 4.87 MiB (4.73x smaller than FP16, 1.39x smaller than Q4_K_M) | cos=0.899612
[PASS] Preset laptop-16gb   : 4.99 MiB (4.61x smaller than FP16, 1.36x smaller than Q4_K_M) | cos=0.919967
[PASS] Preset ultra-2bit    : 4.70 MiB (4.91x smaller than FP16, 1.45x smaller than Q4_K_M) | cos=0.869831
[PASS] Preset ternary-native: 2.64 MiB (8.74x smaller than FP16, 2.58x smaller than Q4_K_M) | cos=0.417137
[PASS] Vilokanam 40% Sparse Column-Strip VQ2_S E2E (tau[0]=0.0583..tau[5]=0.0560): cos=0.878981
[PASS] Native GPU Offload (-ngl 99) E2E Parity vs CPU:
  FP16 model  (KV_NQ4_H + FA, pure KV check):  cos=0.999660
  FP16 model  (KV_NQ2_H + FA, pure KV check):  cos=0.998739
  laptop-8gb  (VQ2_H+VQ3_H, F16 KV):           cos=0.999865
  laptop-8gb  (VQ2_H+VQ3_H, KV_NQ4_H + FA):    cos=0.993445
  laptop-8gb  (VQ2_H+VQ3_H, KV_NQ2_H + FA):    cos=0.970618
  laptop-16gb (VQ3_H+Q4_K,  KV_NQ4_H + FA):    cos=0.994501
  laptop-8gb  + VQ2_S sparse (GPU+CPU hybrid): cos=0.999816
  ultra-2bit  (VQ2_H+VTQ1_5_H hybrid):         cos=0.999865
[PASS] Lopanasthapanabhyam Self-Speculative Greedy Match: 48/48 (100%!) | drafted=124, accepted=20 (16.1%), steps=31
ALL MILESTONE 2 E2E GATES PASSED!
```

### `m3:test-vedic-abft` (PASS, 0.394s)
```text
=== Stage 3A Test: vedic-abft (Gunitasamuccayah Higham ABFT Engine) ===
[PASS] Clean GEMM stress test: 0 / 1000 false positives (0.00%)
[PASS] SDC Fault Injection (1000 trials): detected=1000/1000 (100.0%), exact repair=1000/1000 (100.0%), worst post-repair err=3.81e-05
[PASS] GGML mul_mat layout ABFT repair at (17, 29): err=1.91e-06
ALL vedic-abft TESTS PASSED!
```

### `m3:test-vedic-sim` (PASS, 0.015s)
```text
=== Stage 3A Test: vedic-sim (Custom-Silicon MAC / RoPE / SFU Emulators) ===
[PASS] Exhaustive 16,384 BF16 Significand Grid:
  L-Mul BF16 (baseline):      MaxRel= 7.288% | RMSRel=3.096% | Bias=+0.408%
  Nikhilam-2 {1,2} BF16:      MaxRel=11.111% | RMSRel=3.835% | Bias=-0.027%
  Nikhilam-3 {1,1.5,2} BF16:  MaxRel= 4.000% | RMSRel=1.018% | Bias=-0.001%
[BENCH] Gaussian LLM Dot-Product SNR (100 trials, d=1024):
  BF16: L-Mul=30.67 dB | Nikhilam-2=30.34 dB | Nikhilam-3=40.38 dB
  FP8:  L-Mul=23.39 dB | Nikhilam-3=28.16 dB
[PASS] RoPE Sweep [-4pi, +4pi] (10,001 angles):
  Bhaskara I:          max_err=1.6318e-03 (bound <= 1.64e-3)
  Pythagorean-Triple:  max_err=1.7881e-07 | unit_norm_err=3.5763e-07 (bound < 1e-6)
[PASS] SFU Pade-(3,3) [-10,+10]: exp max_rel=1.68e-07 | sigmoid max_err=1.19e-07 | SiLU max_err=4.77e-07
ALL vedic-sim TESTS PASSED!
```

### `m3:test-vedic-e2e-m3` (PASS, 0.108s)
```text
=== Milestone 3 E2E Test: Live ABFT Repair & Custom-Silicon Emulation on Llama ===
[PASS] Live ABFT In-Flight Repair (--abft=correct --abft-inject-sdc=1.0):
       checked=11 GEMMs, detected=11, repaired=11 | max_diff=4.77e-07, cos=1.00000000
[PASS] Live Silicon MAC Emulation on Llama:
       L-Mul BF16 (baseline):   max_diff=3.5542e-01, cos=0.994093
       Nikhilam-3 BF16 (0-mul): max_diff=1.0689e-01, cos=0.999475
       Nikhilam-3 FP8  (0-mul): max_diff=4.5052e-01, cos=0.986046
[PASS] Live Silicon RoPE Emulation on Llama:
       Bhaskara I:          max_diff=3.3532e-03, cos=0.99999956
       Pythagorean-Triple:  max_diff=2.4855e-05, cos=1.00000000
[PASS] Live Silicon SFU Pade-(3,3) on Llama: max_diff=5.0068e-06, cos=1.00000000
ALL MILESTONE 3 E2E ABFT & SILICON EMULATION GATES PASSED!
```

### `m3:test-rtl-equivalence` (PASS, 0.173s)
```text
=== Milestone 3 Step 3.4: SystemVerilog RTL Bit-Equivalence Suite ===
[PASS] vedic_nikhilam3_bf16_mul: 26745/26745 (100.000%) BIT-FOR-BIT match vs libggml-base!
[PASS] vedic_duplex_squarer: exact on 256/256 (8-bit) + 10,000/10,000 (16-bit) + 24-bit! AND gates: 8b=28/64 (-56.2%), 16b=120/256 (-53.1%), 24b=276/576 (-52.1%)
[PASS] vedic_bijanka_checker (mod 15): 0/10,000 false positives, 10000/10,000 (100.0%) single-bit SDC detected!
[PASS] vedic_triple_rope (Q1.15 hardware): 4,096 phases vs libggml-base | max_err=7.45e-05, max_norm_err=1.48e-04
[INFO] verilator/iverilog not installed on this host — structural RTL cross-verification completed (CI runs live Verilator+Yosys).
ALL MILESTONE 3 RTL EQUIVALENCE GATES PASSED!
```

### `upstream:test-quantize-fns` (PASS, 15.425s)
```text
Testing f32
Testing f16
Testing q4_0
Testing q4_1
Testing q5_0
Testing q5_1
Testing q8_0
Testing q8_1
Testing q2_K
Testing q3_K
...
Testing kv_nq2_h
Testing vq2_h
Testing vq3_h
Testing vtq1_5_h
Testing vq2_s
Testing vedic_lut
Testing degenerate imatrix:
  - q2_K
  - q4_K
  - q5_K
  - q4_1
  - q5_1
```

### `upstream:test-gguf` (PASS, 0.121s)
```text
test_handcrafted_file: handcrafted_file_type=HEADER_BAD_MAGIC
test_handcrafted_file:   - context_null: [1;32mOK[0m
test_handcrafted_file: handcrafted_file_type=HEADER_BAD_VERSION_0
test_handcrafted_file:   - context_null: [1;32mOK[0m
test_handcrafted_file: handcrafted_file_type=HEADER_BAD_VERSION_1
test_handcrafted_file:   - context_null: [1;32mOK[0m
test_handcrafted_file: handcrafted_file_type=HEADER_BAD_VERSION_FUTURE
test_handcrafted_file:   - context_null: [1;32mOK[0m
test_handcrafted_file: handcrafted_file_type=HEADER_BAD_N_KV
test_handcrafted_file:   - context_null: [1;32mOK[0m
...
test_roundtrip: all_orig_tensors_in_read: [1;32mOK[0m
test_roundtrip: all_read_tensors_in_orig: [1;32mOK[0m
test_roundtrip: same_tensor_shapes: [1;32mOK[0m
test_roundtrip: same_tensor_data: [1;32mOK[0m
test_gguf_set_kv: device=Apple M4 Pro, backend=CPU
test_gguf_set_kv: same_n_kv: [1;32mOK[0m
test_gguf_set_kv: all_kv_0_in_1: [1;32mOK[0m
test_gguf_set_kv: all_kv_0_in_2: [1;32mOK[0m
test_gguf_set_kv: same_n_kv_after_double_copy: [1;32mOK[0m
test_gguf_set_kv: all_kv_1_in_0_after_double_copy: [1;32mOK[0m
206/206 tests passed
[1;32mOK[0m
```
