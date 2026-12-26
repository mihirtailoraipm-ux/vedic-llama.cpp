# vedic-llama.cpp (v1.0.0)

`vedic-llama.cpp` (`v1.0.0`) is an MIT-licensed, 100% backward-compatible drop-in upgrade to [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) (`b13712`) for **Windows, Linux, macOS, Android, and iOS**. When Vedic flags are off, behavior and speed match upstream `llama.cpp` with zero overhead.

**[Full Technical Reference (VEDIC_README.md)](VEDIC_README.md)** | **[Interactive Notion Benchmark Hub](https://gold-magician-df3.notion.site/vedic-llama-cpp-v1-0-0-Faster-Small-Memory-Local-LLMs-and-Multiplier-Free-AI-Chip-Math-442bd9a4a0d681bb897cc3202ff1ebea)** | **[Plain-English Math Guide](docs/vedic-math-guide.md)** | **[10-Model WikiText-2 Report](benchmarks/credibility-matrix-v1.0.md)** | **[Binary Releases](https://github.com/mihirtailoraipm-ux/vedic-llama.cpp/releases/tag/vedic-v1.0.0)** | **[Hugging Face GGUFs](https://huggingface.co/Mihirt10)**

---

## Key Capabilities Shipped in v1.0.0

1. **Universal CPU and GPU Support (Zero Vendor Lock-In):**
   - **CPU (`ggml-cpu`):** `x86 AVX2 / VNNI / SSSE3` and `ARM64 I8MM / DOTPROD / NEON`, including a `4x4` multi-row GEMM kernel (`+40.1%` faster `pp128` batch prefill on `Llama-3.2-3B`) and a zero-multiply 16-entry byte lookup table (`VPSHUFB` / `NEON TBL`) for older PCs and Raspberry Pi boards.
   - **Vulkan (`ggml-vulkan`):** `197` validated SPIR-V shaders for Intel Arc/Xe iGPUs, AMD Radeon APUs/dGPUs, Qualcomm Adreno, ARM Mali, and NVIDIA.
   - **NVIDIA CUDA and AMD ROCm (`ggml-cuda` / `ggml-hip`):** Shared `__dp4a` kernels, quantized FlashAttention KV, Fast Walsh-Hadamard transform, and 8-warp sparse `VQ2_S`.
   - **Apple Metal (`ggml-metal`):** Native GPU kernels for all Vedic weight, KV, rotation, ternary, and sparse operations (`0` CPU fallback).
2. **Faster Sub-3-Bit and Sub-4-Bit Weight Presets (`--vedic-preset laptop-8gb` and `laptop-16gb`):**
   - `laptop-8gb` beats stock `Q2_K` GPU decode speed by **25.4% to 42.8%** across all 9 GPU-tested models (`3B` to `32B`) and beats stock `Q4_K_M` decode speed by **4.5% to 14.4%** while using **3.6% to 15.9% less disk space** than `Q2_K`.
   - `laptop-16gb` runs **20.9% to 29.6% faster** than `Q2_K` and matches or beats `Q2_K` official WikiText-2 perplexity on **8 out of 9 models** (`Qwen2.5-32B`: `5.93` vs `6.65`; `Llama-3.1-8B`: `8.48` vs `9.45`; `Llama-3.2-3B`: `12.85` vs `14.45`).
3. **3.76x to 7.11x Smaller KV Cache (`kv_nq4_h` and `kv_nq2_h`) + Automatic `Qwen2.5-7B` Fix:**
   - Zero-multiply Fast Walsh-Hadamard outlier smoothing paired with local base-offset blocks.
   - Automatic load-time KV guard fixes `Qwen2.5-7B` quantized KV collapse (`5.42` perplexity vs `2493.21` on stock `q4_0`, compared to `5.37` in `f16`).
   - Runs `Qwen2.5-14B` at `65,536` context in `8.38 GiB` RAM (`0` swap) with exact 32k passkey recall, and `Qwen2.5-32B` at `16,384` context 100% on a `24 GB` GPU (`0` swap) where stock `Q4_K_M` crashes out of memory.
4. **Zero-VRAM Self-Speculation, Sparse FFN, Live Bit-Flip Repair, and 0-Multiplier Silicon RTL:**
   - `--vedic-self-spec` in `llama-completion` and `llama-server` (`0` extra VRAM, 8-slot child-scheduler graph cache with `0` graph reallocations, 100% exact greedy GPU output).
   - `--vedic-sparse 0.40` (`VQ2_S`) across CPU, Metal, Vulkan, and CUDA.
   - `--abft correct`: heals a live 25% bit-flip test across 28 layers of `Llama-3.2-3B` with `0.0000` perplexity drift (`12.0846 == 12.0846`).
   - `--vedic-mac nikhilam3_bf16` and `tools/vedic-rtl-gen/*.sv`: zero-multiplier `{1, 1.5, 2}` shift-and-add BF16 MAC (`12.0823` vs `12.0846` exact FP16 PPL, `16.7x` closer than `L-Mul`), verified `26,745/26,745` bit-for-bit in Verilator, plus a folded binary squarer (`52% to 56%` fewer AND gates).

## 9-Model Official WikiText-2 Summary (3B to 32B, Apple M4 Pro 24 GB)

| Model | Stock `Q4_K_M` (GiB / PPL / tok/s) | Stock `Q2_K` (GiB / PPL / tok/s) | Vedic `laptop-8gb` (GiB / PPL / tok/s) | Vedic `laptop-16gb` (GiB / PPL / tok/s) | GPU Speed vs `Q2_K` (`l8` / `l16`) |
|---|---|---|---|---|---|
| **Llama-3.2-3B-Instruct** | 1.87 / 10.65 / 95.8 | 1.26 / 14.45 / 81.7 | **1.12 / 14.05 / 104.1** | **1.23 / 12.85 / 101.6** | **+27.5%** / **+24.4%** |
| **Gemma-3-4B-IT** | 2.32 / 15.28 / 75.3 | 1.61 / 15.99 / 65.4 | 1.35 / 17.04 / **82.0** | **1.51 / 15.92 / 81.0** | **+25.4%** / **+23.8%** |
| **Qwen2.5-7B-Instruct** | 4.36 / 6.24 / 49.1 | 2.81 / 7.50 / 38.1 | **2.71 / 7.73 / 53.2** | **2.93 / 7.44 / 48.7** | **+39.5%** / **+27.9%** |
| **Llama-3.1-8B-Instruct** | 4.58 / 7.08 / 44.3 | 2.96 / 9.45 / 37.6 | **2.78 / 9.33 / 49.7** | **3.07 / 8.48 / 47.2** | **+32.3%** / **+25.6%** |
| **Qwen3-8B** | 4.68 / 8.89 / 43.4 | 3.06 / 9.76 / 38.3 | 2.84 / 10.60 / **48.4** | **3.15 / 9.76 / 46.3** | **+26.4%** / **+20.9%** |
| **DeepSeek-R1-Qwen-7B** | 4.36 / 21.35 / 46.1 | 2.81 / 23.87 / 39.4 | 2.64 / 26.56 / **50.9** | 2.93 / 24.79 / **48.4** | **+29.1%** / **+22.7%** |
| **Mistral-7B-v0.3** | 4.07 / 5.91 / 46.9 | 2.54 / 6.44 / 39.4 | 2.44 / 6.63 / **52.8** | **2.65 / 6.36 / 49.4** | **+33.8%** / **+25.3%** |
| **Qwen2.5-14B-Instruct** | 8.37 / 4.11 / 24.4 | 5.37 / 6.14 / 20.8 | 5.02 / 6.81 / **27.9** | **5.54 / 5.96 / 26.2** | **+33.9%** / **+25.9%** |
| **Qwen2.5-32B-Instruct** | 18.49 / **OOM** / **OOM** | 11.47 / 6.65 / 9.4 | 10.71 / 7.30 / **13.4** | **11.84 / 5.93 / 12.1** | **+42.8%** / **+29.6%** |

## Quick Start (Build and Run)

```bash
# Build with Vedic kernels enabled (pick -DGGML_METAL=ON, -DGGML_VULKAN=ON, or -DGGML_CUDA=ON)
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_VEDIC=ON -DGGML_METAL=ON -DLLAMA_BUILD_SERVER=ON
cmake --build build --config Release -j

# Quantize any FP16 GGUF model with laptop-8gb or laptop-16gb
./build/bin/llama-quantize --vedic-preset laptop-16gb model-f16.gguf model-vedic-16gb.gguf Q4_K_M

# Serve locally with 3.76x smaller rotated FlashAttention KV cache
./build/bin/llama-server -m model-vedic-16gb.gguf -ngl 99 -fa on -ctk kv_nq4_h -ctv kv_nq4_h -c 16384
```

See **[VEDIC_README.md](VEDIC_README.md)** for complete Windows/Linux/macOS/Android build commands, all CLI flags, SystemVerilog RTL verification, and honest limits.

---

# Upstream llama.cpp Reference (`b13712`)

![llama.cpp](https://raw.githubusercontent.com/ggml-org/llama-brand/refs/heads/master/logo/svg/cover/llama-cpp/cover-llama-cpp-dark.svg)

<div align="center">

<b>LLM inference in C/C++</b>

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Release](https://img.shields.io/github/v/release/ggml-org/llama.cpp?color=brightgreen)](https://github.com/ggml-org/llama.cpp/releases?q=tag:v1)
[![Nightly](https://img.shields.io/github/v/release/ggml-org/llama.cpp?label=nightly&filter=b*&color=orange)](https://github.com/ggml-org/llama.cpp/releases?q=b)
[![Server](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/server.yml?label=Server)](https://github.com/ggml-org/llama.cpp/actions/workflows/server.yml)
[![Docker](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/docker.yml?label=Docker)](https://github.com/ggml-org/llama.cpp/actions/workflows/docker.yml)
[![Winget](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/winget.yml?label=Winget)](https://github.com/ggml-org/llama.cpp/actions/workflows/winget.yml)

[v1.0.0](https://huggingface.co/blog/ggml-org/llama-cpp-v1) / [ggml](https://github.com/ggml-org/ggml) / [ops](https://github.com/ggml-org/llama.cpp/blob/master/docs/ops.md) / [maintainer PRs](https://github.com/ggml-org/llama.cpp/pulls?q=is%3Apr%20is%3Aopen%20draft%3AFalse%20(author%3Asanmai%20OR%20author%3Argerganov%20OR%20author%3AKitaitiMakoto%20OR%20author%3Adanbev%20OR%20author%3Aaldehir%20OR%20author%3Amax-krasnyansky%20OR%20author%3ACISC%20OR%20author%3Aggerganov%20OR%20author%3Aam17an%20OR%20author%3Ajhen0409%20OR%20author%3Abartowski1182%20OR%20author%3Anikwen%20OR%20author%3Ahipudding%20OR%20author%3Aravi9%20OR%20author%3AServeurpersoCom%20OR%20author%3Athelittlefireman%20OR%20author%3Apwilkin%20OR%20author%3Areeselevine%20OR%20author%3Angxson%20OR%20author%3Ajeffbolznv%20OR%20author%3Amarty1885%20OR%20author%3A0cc4m%20OR%20author%3ATitaniumtown%20OR%20author%3Aangt%20OR%20author%3AIMbackK%20OR%20author%3Aarthw%20OR%20author%3AJohannesGaessler%20OR%20author%3AORippler%20OR%20author%3Aruixiang63%20OR%20author%3Axctan%20OR%20author%3AmasterFoad%20OR%20author%3Aallozaur%20OR%20author%3AAndreas-Krebbel%20OR%20author%3Ayomaytk%20OR%20author%3Aaendk%20OR%20author%3Awine99%20OR%20author%3Agaugarg-nv%20OR%20author%3Ataronaeo%20OR%20author%3Aforforever73%20OR%20author%3Achaxu01%20OR%20author%3Alhez%20OR%20author%3AAlekseiNikiforovIBM%20OR%20author%3Anetrunnereve%20OR%20author%3Afairydreaming%20OR%20author%3Aynankani%20OR%20author%3Aanujj%20OR%20author%3AAaronStGeorge%20OR%20author%3Aanavp-nvidia%20OR%20author%3AGeramy%20OR%20author%3Atboinovski1%20OR%20author%3Awanghqc)%20sort%3Aupdated-desc) / [dev stats](https://github.com/ggml-org/llama.cpp-dev) / [lib llama API](https://github.com/ggml-org/llama.cpp/issues/9289) / [llama-server REST API](https://github.com/ggml-org/llama.cpp/issues/9291)

</div>

## Description

The main goal of `llama.cpp` is to enable LLM (and MLLM) inference with minimal setup and state-of-the-art performance on a wide range of hardware - locally and in the cloud.

The `llama.cpp` project is built on top of the [ggml](https://github.com/ggml-org/ggml) library.

## Quick start

A few options to get `llama.cpp` installed on your machine:

```bash
# curl
curl -LsSf https://llama.app/install.sh | sh

# powershell
irm https://llama.app/install.ps1 | iex
```

- Visit https://llama.app and follow the instructions
- Run with Docker - see our [Docker documentation](docs/docker.md)
- Download pre-built binaries from the [releases page](https://github.com/ggml-org/llama.cpp/releases)
- Build from source by cloning this repository - check out [our build guide](docs/build.md)

Once installed:

```sh
# Download and run a model directly from Hugging Face
llama cli -hf ggml-org/Qwen3.5-0.8B-GGUF

# Launch OpenAI-compatible API server
llama serve -hf ggml-org/Qwen3.5-0.8B-GGUF
```

<table align="center">
    <tr>
        <td align="center" width=50%>
            <img width="1310" height="888" alt="VLM session with `llama cli`" src="https://github.com/user-attachments/assets/88726b48-1713-48aa-a525-95a02e78afc4" />
            <i>VLM session with <b>llama cli</b></i>
        </td>
        <td align="center">
            <img width="1392" height="958" alt="Llama Chat, the built-in chat app, against `llama serve` running Qwen 3.6" src="https://github.com/user-attachments/assets/b402f972-2e32-4def-8771-8d849f08cf2e" />
            <i>Llama Chat, the built-in chat app, against <b>llama serve</b></i>
        </td>
    </tr>
<table>

## Documentation

#### Tools

- [cli](tools/cli/README.md)
- [completion](tools/completion/README.md)
- [server](tools/server/README.md)
- [Text-to-speech (TTS) models](docs/multimodal/tts.md)
- [GBNF grammars](grammars/README.md)

#### Development

- [How to build](docs/build.md)
- [Running on Docker](docs/docker.md)
- [Build on Android](docs/android.md)
- [Multi-GPU usage](docs/multi-gpu.md)
- [Performance troubleshooting](docs/development/token_generation_performance_tips.md)
- [GGML tips & tricks](https://github.com/ggml-org/llama.cpp/wiki/GGML-Tips-&-Tricks)
- [XCFramework](docs/xcframework.md)
- [Completions](docs/completions.md)
- [Models](docs/models.md)
- [Release process](docs/release.md)

## Contributing

- Contributors can open PRs
- Collaborators will be invited based on contributions
- Maintainers can push to branches in the `llama.cpp` repo and merge PRs into the `master` branch
- Any help with managing issues, PRs and projects is very appreciated!
- Read the [CONTRIBUTING.md](CONTRIBUTING.md) for more information

## Acknowledgements

- [yhirose/cpp-httplib](https://github.com/yhirose/cpp-httplib) - Single-header HTTP server and client, used by `llama-server`, `llama-cli` and model downloading - MIT License
- [google/wuffs](https://github.com/google/wuffs) - Single-file image format decoder, used by multimodal subsystem - Apache 2.0 or MIT License
- [nlohmann/json](https://github.com/nlohmann/json) - Single-header JSON library, used by various tools/examples - MIT License
- [mackron/miniaudio](https://github.com/mackron/miniaudio) - Single-header audio format decoder, used by multimodal subsystem - Public domain or MIT-0
- [sheredom/subprocess.h](https://github.com/sheredom/subprocess.h) - Single-header process launching solution for C and C++, used by `llama-server`, `llama service` and the multimodal subsystem - Public domain
- [Cyan4973/xxHash](https://github.com/Cyan4973/xxHash) - Fast non-cryptographic hash algorithm, used by `llama-gguf-hash` - BSD 2-Clause License
- [clibs/sha1](https://github.com/clibs/sha1) - SHA-1 implementation in C, used by `llama-gguf-hash` - Public domain
- [jb55/sha256.c](https://github.com/jb55/sha256.c) - SHA-256 implementation in C, used by `llama-server`, multimodal subsystem and `llama-gguf-hash` - Public domain
- [jb55/rotate-bits.h](https://github.com/jb55/rotate-bits.h) - Single-header bit rotation helpers, used by `sha256.c` - MIT License
- [google/shaderc](https://github.com/google/shaderc) - Shader compilation library, used by Vulkan backend - Apache 2.0 License
