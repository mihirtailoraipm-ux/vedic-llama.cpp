//
// test-vedic-quants.cpp — Unit, Property & Outlier-SNR Tests for Stage 1A KV_NQ4_H & KV_NQ2_H
//

#include "ggml-vedic.h"
#include "ggml-cpu.h"
#include "ggml-quants.h"

#include <algorithm>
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

static double snr_db(const std::vector<float> & orig, const std::vector<float> & approx) {
    double sig = 0.0, err = 0.0;
    for (size_t i = 0; i < orig.size(); ++i) {
        sig += (double)orig[i] * (double)orig[i];
        double d = (double)orig[i] - (double)approx[i];
        err += d * d;
    }
    return 10.0 * std::log10(sig / std::fmax(err, 1e-30));
}

int main() {
    ggml_cpu_init();
    std::printf("=== Stage 1A Test: vedic-quants (KV_NQ4_H & KV_NQ2_H) ===\n");

    // 1. Exact struct byte sizes & bpw
    static_assert(sizeof(block_kv_nq4_h) == 68, "KV_NQ4_H must be 68 bytes (4.25 bpw)");
    static_assert(sizeof(block_kv_nq2_h) == 36, "KV_NQ2_H must be 36 bytes (2.25 bpw)");
    std::printf("[PASS] Struct sizes verified: KV_NQ4_H=%zuB (4.25 bpw), KV_NQ2_H=%zuB (2.25 bpw)\n",
                sizeof(block_kv_nq4_h), sizeof(block_kv_nq2_h));

    // 2. Adversarial edge cases: all zeros & constant vector
    {
        std::vector<float> zeros(128, 0.0f), out(128, 1.0f);
        block_kv_nq4_h b4;
        block_kv_nq2_h b2;
        quantize_row_kv_nq4_h_ref(zeros.data(), &b4, 128);
        dequantize_row_kv_nq4_h(&b4, out.data(), 128);
        for (float v : out) check(std::fabs(v) < 1e-6f, "KV_NQ4_H all-zero");

        quantize_row_kv_nq2_h_ref(zeros.data(), &b2, 128);
        dequantize_row_kv_nq2_h(&b2, out.data(), 128);
        for (float v : out) check(std::fabs(v) < 1e-6f, "KV_NQ2_H all-zero");

        std::vector<float> cst(128, 3.125f);
        quantize_row_kv_nq4_h_ref(cst.data(), &b4, 128);
        dequantize_row_kv_nq4_h(&b4, out.data(), 128);
        for (float v : out) check(std::fabs(v - 3.125f) < 1e-2f, "KV_NQ4_H constant");

        quantize_row_kv_nq2_h_ref(cst.data(), &b2, 128);
        dequantize_row_kv_nq2_h(&b2, out.data(), 128);
        for (float v : out) check(std::fabs(v - 3.125f) < 1e-2f, "KV_NQ2_H constant");
    }
    std::printf("[PASS] Adversarial edge cases (zero & constant blocks)\n");

    // 3. Factored Nikhilam dot-product exactness vs dequantize-then-dot
    std::mt19937 rng(108);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    {
        const int n = 512; // 4 blocks of 128
        float max_rel4 = 0.0f, max_rel2 = 0.0f;
        for (int trial = 0; trial < 200; ++trial) {
            std::vector<float> k_vec(n), q_vec(n), deq4(n), deq2(n);
            for (int i = 0; i < n; ++i) {
                k_vec[i] = nd(rng) + 0.5f; // non-zero mean to stress Nikhilam centroid!
                q_vec[i] = nd(rng);
            }
            std::vector<block_kv_nq4_h> b4(n / QK_KV_NQ4_H);
            std::vector<block_kv_nq2_h> b2(n / QK_KV_NQ2_H);
            quantize_row_kv_nq4_h_ref(k_vec.data(), b4.data(), n);
            quantize_row_kv_nq2_h_ref(k_vec.data(), b2.data(), n);
            dequantize_row_kv_nq4_h(b4.data(), deq4.data(), n);
            dequantize_row_kv_nq2_h(b2.data(), deq2.data(), n);

            float dot_ref4 = 0.0f, dot_ref2 = 0.0f;
            for (int i = 0; i < n; ++i) {
                dot_ref4 += deq4[i] * q_vec[i];
                dot_ref2 += deq2[i] * q_vec[i];
            }

            float dot_nik4 = 0.0f, dot_nik2 = 0.0f;
            ggml_vec_dot_kv_nq4_h_f32(n, &dot_nik4, 0, b4.data(), 0, q_vec.data(), 0, 1);
            ggml_vec_dot_kv_nq2_h_f32(n, &dot_nik2, 0, b2.data(), 0, q_vec.data(), 0, 1);

            float denom4 = std::fmax(std::fabs(dot_ref4), 1.0f);
            float denom2 = std::fmax(std::fabs(dot_ref2), 1.0f);
            max_rel4 = std::fmax(max_rel4, std::fabs(dot_nik4 - dot_ref4) / denom4);
            max_rel2 = std::fmax(max_rel2, std::fabs(dot_nik2 - dot_ref2) / denom2);
        }
        std::printf("[PASS] Factored Nikhilam dot-product exactness: KV_NQ4_H max_rel=%.2e, KV_NQ2_H max_rel=%.2e\n",
                    max_rel4, max_rel2);
        check(max_rel4 < 1e-4f, "KV_NQ4_H factored dot exactness");
        check(max_rel2 < 1e-4f, "KV_NQ2_H factored dot exactness");
    }

    // 4. Outlier-heavy Transformer K-head SNR comparison: Raw Q4_0 vs FWHT + KV_NQ4_H vs FWHT + KV_NQ2_H
    {
        const int d_head = 128;
        const int trials = 200;
        double sum_snr_q4_raw = 0.0, sum_snr_nq4_h = 0.0, sum_snr_nq2_h = 0.0;
        double sum_dot_snr_q4_raw = 0.0, sum_dot_snr_nq4_h = 0.0, sum_dot_snr_nq2_h = 0.0;

        std::vector<float> exact_dots(trials), raw_dots(trials), nq4_dots(trials), nq2_dots(trials);

        for (int t = 0; t < trials; ++t) {
            std::vector<float> k(d_head), q(d_head);
            for (int i = 0; i < d_head; ++i) {
                k[i] = nd(rng);
                q[i] = nd(rng);
            }
            // Inject realistic Llama/Qwen Key outlier channels (20-sigma spikes!)
            k[5]  =  20.0f;
            k[73] = -18.0f;

            // Exact dot
            double ex = 0.0;
            for (int i = 0; i < d_head; ++i) ex += (double)q[i] * (double)k[i];
            exact_dots[t] = (float)ex;

            // Baseline: stock unrotated Q4_0
            std::vector<block_q4_0> b_q4(d_head / QK4_0);
            std::vector<float> k_q4(d_head);
            quantize_row_q4_0_ref(k.data(), b_q4.data(), d_head);
            dequantize_row_q4_0(b_q4.data(), k_q4.data(), d_head);
            sum_snr_q4_raw += snr_db(k, k_q4);
            double rd = 0.0;
            for (int i = 0; i < d_head; ++i) rd += (double)q[i] * (double)k_q4[i];
            raw_dots[t] = (float)rd;

            // Vedic: FWHT on both Q and K -> KV_NQ4_H & KV_NQ2_H
            std::vector<float> k_rot = k, q_rot = q;
            vedic_hadamard_apply_seeded_f32(k_rot.data(), d_head, d_head, VEDIC_DEFAULT_SEED, 0, VEDIC_SIGN_TAG_ATTN_K, false);
            vedic_hadamard_apply_seeded_f32(q_rot.data(), d_head, d_head, VEDIC_DEFAULT_SEED, 0, VEDIC_SIGN_TAG_ATTN_K, false);

            block_kv_nq4_h b4;
            std::vector<float> k_rot_nq4(d_head);
            quantize_row_kv_nq4_h_ref(k_rot.data(), &b4, d_head);
            dequantize_row_kv_nq4_h(&b4, k_rot_nq4.data(), d_head);
            sum_snr_nq4_h += snr_db(k_rot, k_rot_nq4);
            float d4 = 0.0f;
            ggml_vec_dot_kv_nq4_h_f32(d_head, &d4, 0, &b4, 0, q_rot.data(), 0, 1);
            nq4_dots[t] = d4;

            block_kv_nq2_h b2;
            std::vector<float> k_rot_nq2(d_head);
            quantize_row_kv_nq2_h_ref(k_rot.data(), &b2, d_head);
            dequantize_row_kv_nq2_h(&b2, k_rot_nq2.data(), d_head);
            sum_snr_nq2_h += snr_db(k_rot, k_rot_nq2);
            float d2 = 0.0f;
            ggml_vec_dot_kv_nq2_h_f32(d_head, &d2, 0, &b2, 0, q_rot.data(), 0, 1);
            nq2_dots[t] = d2;
        }

        sum_dot_snr_q4_raw = snr_db(exact_dots, raw_dots);
        sum_dot_snr_nq4_h  = snr_db(exact_dots, nq4_dots);
        sum_dot_snr_nq2_h  = snr_db(exact_dots, nq2_dots);

        std::printf("[BENCH] Outlier Key Vector Reconstruction SNR (200 trials, d_head=128):\n");
        std::printf("  Stock Q4_0 (4.50 bpw, unrotated): %.2f dB  | Attention Dot SNR: %.2f dB\n",
                    sum_snr_q4_raw / trials, sum_dot_snr_q4_raw);
        std::printf("  Vedic KV_NQ4_H (4.25 bpw, FWHT):  %.2f dB  | Attention Dot SNR: %.2f dB\n",
                    sum_snr_nq4_h / trials, sum_dot_snr_nq4_h);
        std::printf("  Vedic KV_NQ2_H (2.25 bpw, FWHT):  %.2f dB  | Attention Dot SNR: %.2f dB\n",
                    sum_snr_nq2_h / trials, sum_dot_snr_nq2_h);

        check(sum_snr_nq4_h / trials >= 20.0, "KV_NQ4_H rotated SNR >= 20 dB");
        check(sum_snr_nq2_h / trials >= 10.5, "KV_NQ2_H rotated SNR >= 10.5 dB");
        check(sum_dot_snr_nq4_h > sum_dot_snr_q4_raw + 3.0, "KV_NQ4_H beats raw Q4_0 by >3 dB in attention dot");
    }

    // -----------------------------------------------------------------------
    // Stage 2A & 2B Tests: VQ2_H, VQ3_H, VTQ1_5_H, VQ2_S, LUT-GEMV & Sparse AXPY
    // -----------------------------------------------------------------------
    std::printf("\n=== Stage 2A/2B Test: Vinculum Sign-Plane Quants, LUT-GEMV & Sparse AXPY ===\n");

    // 5. Struct size static assertions (v1.1 Nikhilam 16-elem asymmetric VQ2_H=84B, VQ3_H=116B)
    static_assert(sizeof(block_vq2_h)     == 84,  "VQ2_H == 84B");
    static_assert(sizeof(block_vq3_h)     == 116, "VQ3_H == 116B");
    static_assert(sizeof(block_vtq1_5_h)  == 56,  "VTQ1_5_H == 56B");
    static_assert(sizeof(block_vq2_s_col) == 18,  "VQ2_S == 18B");
    static_assert(sizeof(block_vedic_lut) == 168, "VEDIC_LUT == 168B");
    std::printf("[PASS] Milestone 2/v1.1 struct sizes: VQ2_H=84B (2.625b), VQ3_H=116B (3.625b), VTQ1_5_H=56B (1.75b), VQ2_S=18B (2.25b)\n");

    // 6. Exact Nikhilam asymmetric grid & ternary bijection tests
    {
        std::vector<float> v2(256), out2(256);
        for (int i = 0; i < 256; ++i) v2[i] = (float)(2 * (i & 3) - 3) * 0.25f;
        block_vq2_h b2;
        quantize_row_vq2_h_ref(v2.data(), &b2, 256);
        dequantize_row_vq2_h(&b2, out2.data(), 256);
        float max_e2 = 0.0f;
        for (int i = 0; i < 256; ++i) max_e2 = std::fmax(max_e2, std::fabs(v2[i] - out2[i]));
        check(max_e2 < 2e-3f, "VQ2_H exact grid bijection (FP16 super-scale)");

        std::vector<float> v3(256), out3(256);
        for (int i = 0; i < 256; ++i) v3[i] = (float)(2 * (i & 7) - 7) * 0.125f;
        block_vq3_h b3;
        quantize_row_vq3_h_ref(v3.data(), &b3, 256);
        dequantize_row_vq3_h(&b3, out3.data(), 256);
        float max_e3 = 0.0f;
        for (int i = 0; i < 256; ++i) max_e3 = std::fmax(max_e3, std::fabs(v3[i] - out3[i]));
        check(max_e3 < 2e-3f, "VQ3_H exact grid bijection (FP16 super-scale)");

        std::vector<float> vt(256), outt(256);
        for (int i = 0; i < 256; ++i) vt[i] = (float)((i % 3) - 1) * 0.5f;
        block_vtq1_5_h bt;
        quantize_row_vtq1_5_h_ref(vt.data(), &bt, 256);
        dequantize_row_vtq1_5_h(&bt, outt.data(), 256);
        float max_et = 0.0f;
        for (int i = 0; i < 256; ++i) max_et = std::fmax(max_et, std::fabs(vt[i] - outt[i]));
        check(max_et < 1e-5f, "VTQ1_5_H exact 5-trit/byte ternary bijection");

        std::printf("[PASS] Bijection exact round-trips: VQ2_H=%.2e, VQ3_H=%.2e, VTQ1_5_H=%.2e\n", max_e2, max_e3, max_et);
    }

    // 7. Overflow-proof LUT verification & negation symmetry T[15-j] == -T[j]
    {
        std::vector<float> adv(64);
        for (int i = 0; i < 32; ++i) adv[i]      = (i % 2 == 0 ? 1e5f : -1e5f);
        for (int i = 0; i < 32; ++i) adv[32 + i] = 42.0f;
        block_vedic_lut luts[2];
        quantize_row_vedic_lut_ref(adv.data(), luts, 64);
        for (int b = 0; b < 2; ++b) {
            for (int g = 0; g < 8; ++g) {
                for (int j = 0; j < 16; ++j) {
                    int val = (int)luts[b].lut[g][j];
                    check(val >= -124 && val <= 124, "LUT entry strictly inside [-124, +124]");
                    check(luts[b].lut[g][15 - j] == (int8_t)(-val), "LUT exact negation symmetry");
                }
            }
        }
        std::printf("[PASS] Overflow-safe 16-entry int8 LUT bounds ([-124,+124]) & negation symmetry verified\n");
    }

    // 8. imatrix weighted quantization strictly reduces weighted error on critical channels
    {
        std::mt19937 rng(999);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> w(256), imp(256, 1.0f);
        for (float & v : w) v = nd(rng);
        for (int i = 0; i < 16; ++i) {
            w[i] *= 0.25f;      // smaller-magnitude critical channels inside sub-block 0
            imp[i] = 100.0f;    // 100x imatrix importance on first 8 weights
        }
        // Mix larger weights into second half of the SAME 16-element sub-block 0
        for (int i = 8; i < 16; ++i) {
            w[i] *= 8.0f;
            imp[i] = 1.0f;
        }
        block_vq2_h b_unw, b_w;
        quantize_vq2_h(w.data(), &b_unw, 1, 256, nullptr);
        quantize_vq2_h(w.data(), &b_w,   1, 256, imp.data());
        std::vector<float> du(256), dw(256);
        dequantize_row_vq2_h(&b_unw, du.data(), 256);
        dequantize_row_vq2_h(&b_w,   dw.data(), 256);
        double err_u = 0.0, err_w = 0.0;
        for (int i = 0; i < 16; ++i) {
            err_u += imp[i] * (w[i] - du[i]) * (w[i] - du[i]);
            err_w += imp[i] * (w[i] - dw[i]) * (w[i] - dw[i]);
        }
        std::printf("[PASS] imatrix weighted VQ2_H: weighted MSE %.4f -> %.4f (%.2fx lower!)\n",
                    err_u, err_w, err_u / std::fmax(err_w, 1e-30));
        check(err_w < err_u, "imatrix weighting lowers weighted quantization error");
    }

    // 9. Multi-row 16-way SIMD LUT-GEMV exactness + Throughput Benchmark vs Stock Q4_K (4096 x 4096)
    {
        const int64_t K = 4096;
        const int64_t N = 2048;
        std::mt19937 rng(2026);
        std::normal_distribution<float> nd(0.0f, 0.05f);
        std::vector<float> W_f32((size_t)(N * K));
        std::vector<float> x_f32((size_t)K);
        for (float & v : W_f32) v = nd(rng);
        for (float & v : x_f32) v = nd(rng) * 20.0f;

        std::vector<block_vq2_h> W_vq2((size_t)(N * (K / QK_VEDIC)));
        std::vector<block_vq3_h> W_vq3((size_t)(N * (K / QK_VEDIC)));
        quantize_vq2_h(W_f32.data(), W_vq2.data(), N, K, nullptr);
        quantize_vq3_h(W_f32.data(), W_vq3.data(), N, K, nullptr);

        std::vector<block_vedic_lut> x_lut((size_t)(K / QK_VEDIC_LUT));
        quantize_row_vedic_lut_ref(x_f32.data(), x_lut.data(), K);

        const auto * q4k_cpu = ggml_get_type_traits_cpu(GGML_TYPE_Q4_K);
        const auto * q8k_cpu = ggml_get_type_traits_cpu(GGML_TYPE_Q8_K);
        std::vector<uint8_t> x_q8k(ggml_row_size(GGML_TYPE_Q8_K, K));
        q8k_cpu->from_float(x_f32.data(), x_q8k.data(), K);

        // Compare 16-row pure 0-mul SIMD LUT-GEMV vs Q8_K Nikhilam-factored SDOT streaming
        std::vector<float> y_simd2((size_t)N), y_ref2((size_t)N);
        std::vector<float> y_simd3((size_t)N), y_ref3((size_t)N);
        vedic_gemv_vq2_h_lut(K, N, W_vq2.data(), x_lut.data(), y_simd2.data());
        vedic_gemv_vq3_h_lut(K, N, W_vq3.data(), x_lut.data(), y_simd3.data());
        for (int64_t r = 0; r < N; ++r) {
            ggml_vec_dot_vq2_h_vedic_lut((int)K, &y_ref2[(size_t)r], 0, &W_vq2[(size_t)(r * (K / QK_VEDIC))], 0, x_q8k.data(), 0, 1);
            ggml_vec_dot_vq3_h_vedic_lut((int)K, &y_ref3[(size_t)r], 0, &W_vq3[(size_t)(r * (K / QK_VEDIC))], 0, x_q8k.data(), 0, 1);
        }
        double snr_lut2 = snr_db(y_ref2, y_simd2);
        double snr_lut3 = snr_db(y_ref3, y_simd3);
        std::printf("[PASS] 16-row 0-mul LUT-GEMV vs Q8_K Nikhilam SDOT SNR: VQ2_H=%.2f dB, VQ3_H=%.2f dB\n", snr_lut2, snr_lut3);
        check(snr_lut2 > 28.0 && snr_lut3 > 28.0, "0-mul LUT-GEMV matches Q8_K SDOT > 28 dB");

        // Compare single-core GEMV latency: Stock Q4_K & Q2_K vs Vedic VQ2_H (apples-to-apples, same x_q8k!)
        const auto * q2k_cpu = ggml_get_type_traits_cpu(GGML_TYPE_Q2_K);
        const size_t q4k_rs  = ggml_row_size(GGML_TYPE_Q4_K, K);
        const size_t q2k_rs  = ggml_row_size(GGML_TYPE_Q2_K, K);
        std::vector<uint8_t> W_q4k((size_t)N * q4k_rs);
        std::vector<uint8_t> W_q2k((size_t)N * q2k_rs);
        for (int64_t r = 0; r < N; ++r) {
            q4k_cpu->from_float(W_f32.data() + r * K, W_q4k.data() + (size_t)r * q4k_rs, K);
            q2k_cpu->from_float(W_f32.data() + r * K, W_q2k.data() + (size_t)r * q2k_rs, K);
        }
        std::vector<float> y_q4k((size_t)N), y_q2k((size_t)N);

        const int iters = 40;
        auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < iters; ++it) {
            for (int64_t r = 0; r < N; ++r) {
                q4k_cpu->vec_dot((int)K, &y_q4k[(size_t)r], 0, W_q4k.data() + (size_t)r * q4k_rs, 0, x_q8k.data(), 0, 1);
            }
        }
        auto t1 = std::chrono::steady_clock::now();
        for (int it = 0; it < iters; ++it) {
            for (int64_t r = 0; r < N; ++r) {
                q2k_cpu->vec_dot((int)K, &y_q2k[(size_t)r], 0, W_q2k.data() + (size_t)r * q2k_rs, 0, x_q8k.data(), 0, 1);
            }
        }
        auto t2 = std::chrono::steady_clock::now();
        for (int it = 0; it < iters; ++it) {
            for (int64_t r = 0; r < N; r += 4) {
                ggml_vedic_gemv_4rows(GGML_TYPE_VQ2_H, (int)K, &y_ref2[(size_t)r], &W_vq2[(size_t)(r * (K / QK_VEDIC))], (size_t)((K / QK_VEDIC) * sizeof(block_vq2_h)), x_q8k.data());
            }
        }
        auto t3 = std::chrono::steady_clock::now();

        double ms_q4k = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
        double ms_q2k = std::chrono::duration<double, std::milli>(t2 - t1).count() / iters;
        double ms_vq2 = std::chrono::duration<double, std::milli>(t3 - t2).count() / iters;
        std::printf("[BENCH] Single-Core GEMV (2048x4096): Stock Q4_K (4.50b) = %.3f ms | Stock Q2_K (2.625b) = %.3f ms | Vedic VQ2_H 4-row (2.625b) = %.3f ms (%.2fx vs Q2_K)\n",
                    ms_q4k, ms_q2k, ms_vq2, ms_q2k / std::fmax(ms_vq2, 1e-9));
    }

    // 10. Vilokanam Sparse Column-Strip AXPY (VQ2_S) exactness & sparsity speedup
    {
        const int64_t n_out = 1024;
        const int64_t n_in  = 2048;
        const int64_t n_strips = n_out / QK_VQ2_S;
        std::mt19937 rng(31415);
        std::normal_distribution<float> nd(0.0f, 0.1f);
        std::vector<float> W_col_f32((size_t)(n_in * n_out));
        std::vector<float> h((size_t)n_in);
        for (float & v : W_col_f32) v = nd(rng);
        for (float & v : h) v = nd(rng) * 10.0f;

        std::vector<block_vq2_s_col> W_col((size_t)(n_in * n_strips));
        quantize_vq2_s(W_col_f32.data(), W_col.data(), n_in, n_out, nullptr);

        // Compute exact 40% empirical magnitude quantile threshold tau
        std::vector<float> abs_h((size_t)n_in);
        for (int64_t j = 0; j < n_in; ++j) abs_h[(size_t)j] = std::fabs(h[(size_t)j]);
        std::sort(abs_h.begin(), abs_h.end());
        const float tau = abs_h[(size_t)(0.40 * (double)n_in)];

        // Reference: dequantize each surviving column and accumulate in FP64
        std::vector<float> y_ref((size_t)n_out, 0.0f);
        std::vector<float> col_deq((size_t)n_out);
        for (int64_t j = 0; j < n_in; ++j) {
            if (std::fabs(h[(size_t)j]) < tau) continue;
            dequantize_row_vq2_s(&W_col[(size_t)(j * n_strips)], col_deq.data(), n_out);
            for (int64_t i = 0; i < n_out; ++i) {
                y_ref[(size_t)i] += h[(size_t)j] * col_deq[(size_t)i];
            }
        }

        std::vector<float> y_sp((size_t)n_out, 0.0f);
        auto t0 = std::chrono::steady_clock::now();
        int64_t n_act_dense = vedic_sparse_axpy_vq2_s(n_out, n_in, W_col.data(), h.data(), 0.0f, y_sp.data(), 0, n_strips);
        auto t1 = std::chrono::steady_clock::now();
        int64_t n_act_sp = 0;
        for (int it = 0; it < 20; ++it) {
            n_act_sp = vedic_sparse_axpy_vq2_s(n_out, n_in, W_col.data(), h.data(), tau, y_sp.data(), 0, n_strips);
        }
        auto t2 = std::chrono::steady_clock::now();
        (void)n_act_dense;

        float max_sp_diff = 0.0f;
        for (int64_t i = 0; i < n_out; ++i) {
            max_sp_diff = std::fmax(max_sp_diff, std::fabs(y_sp[(size_t)i] - y_ref[(size_t)i]));
        }
        double sparsity_pct = 100.0 * (1.0 - (double)n_act_sp / (double)n_in);
        double us_dense = std::chrono::duration<double, std::micro>(t1 - t0).count();
        double us_sp    = std::chrono::duration<double, std::micro>(t2 - t1).count() / 20.0;
        std::printf("[PASS] Vilokanam Sparse AXPY (1024x2048, %.1f%% skipped): max_diff=%.2e | %.0f us -> %.0f us (%.2fx faster, %.1f%% DRAM skipped!)\n",
                    sparsity_pct, max_sp_diff, us_dense, us_sp, us_dense / std::fmax(us_sp, 1e-6), sparsity_pct);
        check(max_sp_diff < 1e-4f, "Sparse AXPY exact match vs dequantized zero-masked ref");
        check(std::fabs(sparsity_pct - 40.0) < 2.0, "Empirical sparsity hits 40% +- 2%");
    }

    // 11. Yavadunam Non-Zeroing Super-Scale Protection under 100x Super-Weight Spike
    {
        std::mt19937 rng(271828);
        std::normal_distribution<float> nd(0.0f, 0.15f);
        std::vector<float> x_sw(QK_VEDIC);
        for (int i = 0; i < QK_VEDIC; ++i) x_sw[(size_t)i] = nd(rng);
        x_sw[5] = 45.0f; // extreme LLM super-weight in sub-block 0

        block_vq2_h bq2;
        quantize_row_vq2_h_ref(x_sw.data(), &bq2, QK_VEDIC);
        std::vector<float> y_sw(QK_VEDIC);
        dequantize_row_vq2_h(&bq2, y_sw.data(), QK_VEDIC);

        int nonzero_sbs = 0;
        for (int sb = 0; sb < 16; ++sb) {
            if ((bq2.scales[sb] & 0x0Fu) >= 1) nonzero_sbs++;
        }
        std::printf("[PASS] Yavadunam Super-Weight Guard (x[5]=45.0): y[5]=%.2f, active_subblocks=%d/16\n",
                    y_sw[5], nonzero_sbs);
        check(y_sw[5] > 35.0f, "Super-weight magnitude preserved without catastrophic clipping");
        check(nonzero_sbs == 16, "Zero neighbor sub-block starvation (all 16 sub-blocks retain sc >= 1)");
    }

    std::printf("ALL vedic-quants TESTS PASSED!\n");
    return 0;
}
