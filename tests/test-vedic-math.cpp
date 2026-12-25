//
// test-vedic-math.cpp — Property-Based & Adversarial Tests for Stage 1A Zero-Dependency FWHT Core
//

#include "ggml-vedic.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

static void check(bool cond, const char * msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        std::exit(1);
    }
}

static float l2_norm(const std::vector<float> & v) {
    double s = 0.0;
    for (float x : v) s += (double)x * (double)x;
    return (float)std::sqrt(s);
}

static float dot_f32(const std::vector<float> & a, const std::vector<float> & b) {
    double s = 0.0;
    for (size_t i = 0; i < a.size(); ++i) s += (double)a[i] * (double)b[i];
    return (float)s;
}

static std::vector<float> rms_norm(const std::vector<float> & x, float eps = 1e-5f) {
    double ss = 0.0;
    for (float v : x) ss += (double)v * (double)v;
    float inv_rms = (float)(1.0 / std::sqrt(ss / (double)x.size() + (double)eps));
    std::vector<float> out(x.size());
    for (size_t i = 0; i < x.size(); ++i) out[i] = x[i] * inv_rms;
    return out;
}

int main() {
    std::printf("=== Stage 1A Test: vedic-math (Orthogonal Block-FWHT) ===\n");

    // 1. Block size selection across real LLM dimensions (incl. non-power-of-2 Llama-3 / Qwen)
    check(vedic_select_block_size(0) == 0, "dim=0");
    check(vedic_select_block_size(-8) == 0, "dim<0");
    check(vedic_select_block_size(7) == 1, "odd dim=7");
    check(vedic_select_block_size(64) == 64, "d_head=64");
    check(vedic_select_block_size(128) == 128, "d_head=128");
    check(vedic_select_block_size(256) == 256, "B=256");
    check(vedic_select_block_size(3072) == 256, "Llama-3.2-3B d=3072");
    check(vedic_select_block_size(4096) == 256, "Llama-3-8B d=4096");
    check(vedic_select_block_size(5120) == 256, "Qwen-14B d=5120");
    check(vedic_select_block_size(11008) == 256, "Llama-2-7B d_ff=11008");
    check(vedic_select_block_size(13824) == 256, "Qwen-14B d_ff=13824");
    check(vedic_select_block_size(14336) == 256, "Llama-3-8B d_ff=14336");
    std::printf("[PASS] Block size selection across all LLM dimensions\n");

    // 2. Deterministic SplitMix64 Rademacher signs
    std::vector<int8_t> s1(4096), s2(4096), s3(4096);
    vedic_rademacher_signs(VEDIC_DEFAULT_SEED, 0, VEDIC_SIGN_TAG_RESIDUAL, 4096, s1.data());
    vedic_rademacher_signs(VEDIC_DEFAULT_SEED, 0, VEDIC_SIGN_TAG_RESIDUAL, 4096, s2.data());
    vedic_rademacher_signs(VEDIC_DEFAULT_SEED, 1, VEDIC_SIGN_TAG_RESIDUAL, 4096, s3.data());
    int pos = 0, diff_layers = 0;
    for (int i = 0; i < 4096; ++i) {
        check(s1[i] == 1 || s1[i] == -1, "sign in {-1,+1}");
        check(s1[i] == s2[i], "deterministic reproducibility");
        if (s1[i] > 0) ++pos;
        if (s1[i] != s3[i]) ++diff_layers;
    }
    check(pos > 1900 && pos < 2200, "balanced Rademacher signs (~50%)");
    check(diff_layers > 1800 && diff_layers < 2300, "independent across layers");
    std::printf("[PASS] Deterministic SplitMix64 signs (pos=%d/4096, layer_diff=%d/4096)\n", pos, diff_layers);

    // 3. SIMD vs Scalar exact equivalence across ALL valid power-of-2 block sizes
    std::mt19937 rng(2026);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (int32_t bs = 2; bs <= 512; bs <<= 1) {
        std::vector<float> a(bs), b(bs);
        for (int i = 0; i < bs; ++i) a[i] = b[i] = nd(rng);
        vedic_fwht_f32_block_scalar(a.data(), bs);
        vedic_fwht_f32_block(b.data(), bs);
        float max_diff = 0.0f;
        for (int i = 0; i < bs; ++i) {
            max_diff = std::fmax(max_diff, std::fabs(a[i] - b[i]));
        }
        check(max_diff < 1e-5f, "SIMD FWHT matches scalar reference");
    }
    std::printf("[PASS] SIMD (NEON/AVX2) == Scalar reference across B=2..512 (max_diff < 1e-5)\n");

    // 4. Core algebraic invariants on real LLM dimensions (including non-power-of-2!)
    const int32_t dims[] = { 64, 128, 256, 3072, 4096, 5120, 13824, 14336 };
    for (int32_t d : dims) {
        const int32_t bs = vedic_select_block_size(d);
        std::vector<float> x(d), y(d);
        for (int i = 0; i < d; ++i) {
            x[i] = nd(rng);
            y[i] = nd(rng);
        }

        // 4a. Forward & Inverse round-trip
        std::vector<float> qx = x;
        std::vector<float> qy = y;
        vedic_hadamard_apply_seeded_f32(qx.data(), d, bs, VEDIC_DEFAULT_SEED, 3, VEDIC_SIGN_TAG_RESIDUAL, false);
        vedic_hadamard_apply_seeded_f32(qy.data(), d, bs, VEDIC_DEFAULT_SEED, 3, VEDIC_SIGN_TAG_RESIDUAL, false);

        std::vector<float> rec = qx;
        vedic_hadamard_apply_seeded_f32(rec.data(), d, bs, VEDIC_DEFAULT_SEED, 3, VEDIC_SIGN_TAG_RESIDUAL, true);
        float max_rt = 0.0f;
        for (int i = 0; i < d; ++i) max_rt = std::fmax(max_rt, std::fabs(rec[i] - x[i]));
        check(max_rt < 1e-5f, "Exact round-trip Q^-1(Q x) == x");

        // 4b. Norm preservation
        float nx = l2_norm(x), nqx = l2_norm(qx);
        check(std::fabs(nqx - nx) / nx < 1e-5f, "Exact L2 norm preservation");

        // 4c. Inner-product invariance
        float d_orig = dot_f32(x, y);
        float d_rot  = dot_f32(qx, qy);
        check(std::fabs(d_rot - d_orig) / (nx * l2_norm(y)) < 1e-5f, "Exact inner-product invariance");

        // 4d. RMSNorm commutation: RMSNorm(Q x) == Q RMSNorm(x)
        std::vector<float> lhs = rms_norm(qx);
        std::vector<float> rhs = rms_norm(x);
        vedic_hadamard_apply_seeded_f32(rhs.data(), d, bs, VEDIC_DEFAULT_SEED, 3, VEDIC_SIGN_TAG_RESIDUAL, false);
        float max_comm = 0.0f;
        for (int i = 0; i < d; ++i) max_comm = std::fmax(max_comm, std::fabs(lhs[i] - rhs[i]));
        check(max_comm < 1e-5f, "Exact RMSNorm commutation");
    }
    std::printf("[PASS] All 4 algebraic invariants verified across d=64..14336 (incl. 3072, 5120, 13824, 14336)\n");

    // 5. Outlier suppression test (4 massive 25-sigma spikes in d=1024)
    {
        const int32_t d = 1024;
        std::vector<float> act(d);
        for (int i = 0; i < d; ++i) act[i] = nd(rng);
        act[17] = 25.0f; act[211] = -25.0f; act[509] = 25.0f; act[888] = -25.0f;

        auto peak_over_rms = [&](const std::vector<float> & v) {
            float mx = 0.0f;
            for (float a : v) mx = std::fmax(mx, std::fabs(a));
            return mx / (l2_norm(v) / std::sqrt((float)v.size()));
        };
        float before = peak_over_rms(act);
        vedic_hadamard_apply_seeded_f32(act.data(), d, 256, VEDIC_DEFAULT_SEED, 0, VEDIC_SIGN_TAG_FFN_DOWN, false);
        float after = peak_over_rms(act);
        std::printf("[PASS] Outlier peak/RMS ratio: %.2fx -> %.2fx (%.2fx suppression)\n", before, after, before / after);
        check(before / after >= 3.0f, "At least 3x outlier suppression");
    }

    // 6. Throughput micro-benchmark (d=4096, B=256)
    {
        const int32_t d = 4096;
        const int iters = 50000;
        std::vector<float> buf(d);
        for (int i = 0; i < d; ++i) buf[i] = nd(rng);
        auto t0 = std::chrono::high_resolution_clock::now();
        for (int it = 0; it < iters; ++it) {
            vedic_hadamard_apply_f32(buf.data(), d, 256, nullptr, false);
        }
        auto t1 = std::chrono::high_resolution_clock::now();
        double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
        double gbps = (double)(d * sizeof(float) * 2) / (us * 1e3); // read + write
        std::printf("[BENCH] FWHT d=4096 (B=256): %.3f us/vec (effective %.1f GB/s)\n", us, gbps);
    }

    std::printf("ALL vedic-math TESTS PASSED!\n");
    return 0;
}
