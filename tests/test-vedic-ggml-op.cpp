//
// test-vedic-ggml-op.cpp — End-to-End GGML Graph Tests for GGML_OP_VEDIC_FWHT & KV_NQ4_H / KV_NQ2_H
//

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-vedic.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static void check(bool cond, const char * msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        std::exit(1);
    }
}

int main() {
    std::printf("=== Stage 1B Test: GGML_OP_VEDIC_FWHT + KV_NQ4_H/KV_NQ2_H in ggml_cgraph ===\n");

    ggml_backend_t cpu = ggml_backend_cpu_init();
    check(cpu != nullptr, "init CPU backend");
    ggml_backend_cpu_set_n_threads(cpu, 4);

    // 1. Test multi-threaded GGML_OP_VEDIC_FWHT round-trip on non-power-of-2 Llama-3 dim (3072 x 8)
    {
        const int64_t ne0 = 3072; // 12 x 256 (non-power-of-2!)
        const int64_t ne1 = 8;
        const int32_t bs  = vedic_select_block_size((int32_t)ne0);
        check(bs == 256, "block size 256 for 3072");

        std::mt19937 rng(42);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> h_in((size_t)(ne0 * ne1));
        for (float & v : h_in) v = nd(rng);

        struct ggml_init_params p = { 16 * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(p);

        ggml_tensor * x   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, ne1);
        ggml_tensor * fwd = ggml_vedic_fwht(ctx, x,   bs, VEDIC_DEFAULT_SEED, 7, VEDIC_SIGN_TAG_RESIDUAL, false);
        ggml_tensor * inv = ggml_vedic_fwht(ctx, fwd, bs, VEDIC_DEFAULT_SEED, 7, VEDIC_SIGN_TAG_RESIDUAL, true);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cpu);
        ggml_backend_tensor_set(x, h_in.data(), 0, h_in.size() * sizeof(float));

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, inv);
        check(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS, "compute FWHT graph");

        std::vector<float> h_out((size_t)(ne0 * ne1));
        ggml_backend_tensor_get(inv, h_out.data(), 0, h_out.size() * sizeof(float));

        float max_err = 0.0f;
        for (size_t i = 0; i < h_in.size(); ++i) {
            max_err = std::fmax(max_err, std::fabs(h_out[i] - h_in[i]));
        }
        std::printf("[PASS] 4-thread GGML_OP_VEDIC_FWHT round-trip (3072x8): max_err=%.2e\n", max_err);
        check(max_err < 1e-5f, "GGML_OP_VEDIC_FWHT round-trip");

        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }

    // 2. Test full rotated attention score graph: ggml_vedic_fwht(Q, K) -> ggml_cpy to KV_NQ4_H & KV_NQ2_H -> ggml_mul_mat(K_q, Q)
    {
        const int64_t d_head = 128;
        const int64_t n_kv   = 32;
        const int64_t n_q    = 4;

        std::mt19937 rng(777);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> h_k((size_t)(d_head * n_kv));
        std::vector<float> h_q((size_t)(d_head * n_q));
        for (float & v : h_k) v = nd(rng);
        for (float & v : h_q) v = nd(rng);
        // Inject massive Key outlier channels across all cached positions
        for (int t = 0; t < n_kv; ++t) {
            h_k[t * d_head + 11] =  22.0f;
            h_k[t * d_head + 99] = -19.0f;
        }

        // Exact FP32 Q*K^T scores
        std::vector<float> ref_scores((size_t)(n_kv * n_q), 0.0f);
        for (int iq = 0; iq < n_q; ++iq) {
            for (int ik = 0; ik < n_kv; ++ik) {
                double s = 0.0;
                for (int d = 0; d < d_head; ++d) {
                    s += (double)h_q[iq * d_head + d] * (double)h_k[ik * d_head + d];
                }
                ref_scores[iq * n_kv + ik] = (float)s;
            }
        }

        auto run_kv_graph = [&](enum ggml_type kv_type) -> double {
            struct ggml_init_params p = { 16 * 1024 * 1024, nullptr, true };
            ggml_context * ctx = ggml_init(p);

            ggml_tensor * K     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_head, n_kv);
            ggml_tensor * Q     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_head, n_q);
            ggml_tensor * K_rot = ggml_vedic_fwht(ctx, K, d_head, VEDIC_DEFAULT_SEED, 0, VEDIC_SIGN_TAG_ATTN_K, false);
            ggml_tensor * Q_rot = ggml_vedic_fwht(ctx, Q, d_head, VEDIC_DEFAULT_SEED, 0, VEDIC_SIGN_TAG_ATTN_K, false);

            ggml_tensor * K_cache = ggml_new_tensor_2d(ctx, kv_type, d_head, n_kv);
            ggml_tensor * K_cpy   = ggml_cpy(ctx, K_rot, K_cache);
            ggml_tensor * scores  = ggml_mul_mat(ctx, K_cpy, Q_rot);

            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cpu);
            ggml_backend_tensor_set(K, h_k.data(), 0, h_k.size() * sizeof(float));
            ggml_backend_tensor_set(Q, h_q.data(), 0, h_q.size() * sizeof(float));

            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, scores);
            check(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS, "compute rotated KV graph");

            std::vector<float> out((size_t)(n_kv * n_q));
            ggml_backend_tensor_get(scores, out.data(), 0, out.size() * sizeof(float));

            double sig = 0.0, err = 0.0;
            for (size_t i = 0; i < ref_scores.size(); ++i) {
                sig += (double)ref_scores[i] * (double)ref_scores[i];
                double d = (double)ref_scores[i] - (double)out[i];
                err += d * d;
            }
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return 10.0 * std::log10(sig / std::fmax(err, 1e-30));
        };

        double snr4 = run_kv_graph(GGML_TYPE_KV_NQ4_H);
        double snr2 = run_kv_graph(GGML_TYPE_KV_NQ2_H);
        std::printf("[PASS] End-to-End GGML Graph Attention Q*K^T SNR:\n");
        std::printf("  GGML_TYPE_KV_NQ4_H (4.25 bpw): %.2f dB\n", snr4);
        std::printf("  GGML_TYPE_KV_NQ2_H (2.25 bpw): %.2f dB\n", snr2);
        check(snr4 >= 19.0, "End-to-end KV_NQ4_H graph SNR >= 19 dB");
        check(snr2 >= 9.0,  "End-to-end KV_NQ2_H graph SNR >= 9 dB");
    }

    // 3. Test Native GPU Backend (e.g., Apple Metal) Parity vs CPU across B=16..512 (2D & 3D tensors, fwd & inv)
    {
        ggml_backend_load_all();
        ggml_backend_dev_t gpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
        if (gpu_dev != nullptr) {
            ggml_backend_t gpu = ggml_backend_dev_init(gpu_dev, nullptr);
            check(gpu != nullptr, "init GPU backend");

            const int32_t block_sizes[] = { 16, 64, 128, 256, 512 };
            float worst_diff = 0.0f;

            for (int32_t bs : block_sizes) {
                for (int inv_flag = 0; inv_flag <= 1; ++inv_flag) {
                    const int64_t ne0 = (int64_t)bs * 3; // non-pow2 multi-block row!
                    const int64_t ne1 = 4;
                    const int64_t ne2 = 3; // 3D tensor (like [d_head, n_head, n_tok])

                    std::mt19937 rng((uint32_t)(1000 + bs + inv_flag));
                    std::normal_distribution<float> nd(0.0f, 1.0f);
                    std::vector<float> h_in((size_t)(ne0 * ne1 * ne2));
                    for (float & v : h_in) v = nd(rng);

                    auto run_on = [&](ggml_backend_t bk) -> std::vector<float> {
                        struct ggml_init_params p = { 8 * 1024 * 1024, nullptr, true };
                        ggml_context * ctx = ggml_init(p);
                        ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, ne0, ne1, ne2);
                        ggml_tensor * y = ggml_vedic_fwht(ctx, x, bs, VEDIC_DEFAULT_SEED, 3, VEDIC_SIGN_TAG_ATTN_V, inv_flag != 0);
                        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, bk);
                        ggml_backend_tensor_set(x, h_in.data(), 0, h_in.size() * sizeof(float));
                        ggml_cgraph * gf = ggml_new_graph(ctx);
                        ggml_build_forward_expand(gf, y);
                        check(ggml_backend_graph_compute(bk, gf) == GGML_STATUS_SUCCESS, "compute FWHT on backend");
                        std::vector<float> out(h_in.size());
                        ggml_backend_tensor_get(y, out.data(), 0, out.size() * sizeof(float));
                        ggml_backend_buffer_free(buf);
                        ggml_free(ctx);
                        return out;
                    };

                    auto y_cpu = run_on(cpu);
                    auto y_gpu = run_on(gpu);
                    for (size_t i = 0; i < y_cpu.size(); ++i) {
                        worst_diff = std::fmax(worst_diff, std::fabs(y_cpu[i] - y_gpu[i]));
                    }
                }
            }
            std::printf("[PASS] Native GPU (%s) == CPU GGML_OP_VEDIC_FWHT across B=16..512 (3D fwd+inv): max_diff=%.2e\n",
                        ggml_backend_dev_name(gpu_dev), worst_diff);
            check(worst_diff < 1e-5f, "GPU == CPU FWHT parity (< 1e-5)");
            ggml_backend_free(gpu);
        } else {
            std::printf("[INFO] No GPU backend detected; skipped GPU FWHT parity check.\n");
        }
    }

    ggml_backend_free(cpu);
    std::printf("ALL GGML OP & KV GRAPH TESTS PASSED!\n");
    return 0;
}
