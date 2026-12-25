//
// test-vedic-quants.cpp — Unit, Property & Outlier-SNR Tests for Stage 1A KV_NQ4_H & KV_NQ2_H
//

#include "ggml-vedic.h"
#include "ggml-quants.h"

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

    std::printf("ALL vedic-quants TESTS PASSED!\n");
    return 0;
}
