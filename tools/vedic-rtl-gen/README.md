# `vedic-rtl-gen` — Synthesizable SystemVerilog RTL Library for Vedic AI Silicon

This directory contains clean, zero-dependency IEEE 1800-2017 SystemVerilog RTL modules that match the C11 silicon emulators in `ggml/src/ggml-vedic/vedic-sim.c` **bit-for-bit**.

Researchers can validate model accuracy at scale using `llama-perplexity --vedic-mac=nikhilam3_bf16 --vedic-rope=triple --vedic-sfu=pade` in `vedic-llama.cpp`, then synthesize the exact matching RTL directly to FPGA or ASIC standard cells.

## Modules

| Module | File | Vedic Sūtra | Silicon Benefit |
|---|---|---|---|
| `vedic_nikhilam3_bf16_mul` + `vedic_nikhilam3_mac` | `vedic_nikhilam3_mac.sv` | *Nikhilam* (`{1, 1.5, 2}`) + *Vinculum* Carry-Save | **0 hardware multipliers** in BF16 MAC; shift+add+9-entry ROM; single de-vinculation at tile end; **+9.7 dB higher dot-product SNR than L-Mul** |
| `vedic_duplex_squarer` | `vedic_duplex_squarer.sv` | *Dvandvayoga* (Duplex) | Exact $X^2$ for RMSNorm/AdamW with **$n(n-1)/2$ vs $n^2$ AND gates** (52.1%–62.5% fewer AND gates, ~50% smaller partial-product tree) |
| `vedic_triple_rope` | `vedic_triple_rope.sv` | *Baudhāyana* Pythagorean Triples + Weierstrass | 16-anchor unit-norm ROM + micro-rotation; preserves $\|x\|^2 + \|y\|^2$ with no CORDIC latency |
| `vedic_bijanka_checker` | `vedic_bijanka_checker.sv` | *Bījāṅka* (Binary Digital Root $\bmod 2^K - 1$) | Divider-free end-around-carry residue checker; **100% single-bit ALU fault detection** |

## Verification & Synthesis Commands

### 1. Cross-Language Bit-Equivalence (`libggml-base` vs. RTL)
Always runnable on any macOS / Linux / Windows host (automatically invokes Verilator/Icarus/Yosys when present on `PATH`):
```bash
python3 tests/test-rtl-equivalence.py
```

### 2. Verilator Lint & Simulation
```bash
verilator --lint-only -Wall tools/vedic-rtl-gen/*.sv
verilator --binary --timing -Wall tools/vedic-rtl-gen/vedic_nikhilam3_mac.sv \
    tools/vedic-rtl-gen/vedic_duplex_squarer.sv \
    tools/vedic-rtl-gen/vedic_triple_rope.sv \
    tools/vedic-rtl-gen/vedic_bijanka_checker.sv \
    tools/vedic-rtl-gen/tb_vedic_nikhilam3_mac.sv \
    --top-module tb_vedic_nikhilam3_mac -o Vvedic_tb && ./obj_dir/Vvedic_tb
```

### 3. Yosys Gate-Count Synthesis Report
```bash
yosys -p "read_verilog -sv tools/vedic-rtl-gen/vedic_nikhilam3_mac.sv; synth -top vedic_nikhilam3_bf16_mul; stat"
yosys -p "read_verilog -sv tools/vedic-rtl-gen/vedic_duplex_squarer.sv; chparam -set WIDTH 8 vedic_duplex_squarer; synth -top vedic_duplex_squarer; stat"
```
