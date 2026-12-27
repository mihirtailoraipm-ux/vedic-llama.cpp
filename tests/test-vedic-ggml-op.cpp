//
// test-vedic-ggml-op.cpp — End-to-End GGML Graph Tests for GGML_OP_VEDIC_FWHT & KV_NQ4_H / KV_NQ2_H
//

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-vedic.h"

#include <chrono>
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

            // 4. v1.1 Native Metal GPU Parity: VQ2_H, VQ3_H, KV_NQ4_H, KV_NQ2_H
            //    Covers: mul_mv (decode ne11=1), mul_mv_mma/ext (ne11=4,7), mul_mm (prefill ne11=64),
            //            get_rows, cpy (F32 <-> KV_NQ*), set_rows (F32+I64 -> KV_NQ*), and FLASH_ATTN_EXT!
            //    Guards each GPU dispatch with ggml_backend_dev_supports_op() so virtualized CI GPUs
            //    without simdgroup reduction (e.g. Apple Paravirtual device) skip only unsupported ops.
            auto graph_supported_on = [](ggml_backend_dev_t dev, ggml_cgraph * gf) -> bool {
                const int n_nodes = ggml_graph_n_nodes(gf);
                for (int i = 0; i < n_nodes; ++i) {
                    if (!ggml_backend_dev_supports_op(dev, ggml_graph_node(gf, i))) {
                        return false;
                    }
                }
                return true;
            };
            {
                const enum ggml_type test_types[5] = {
                    GGML_TYPE_VQ2_H, GGML_TYPE_VQ3_H, GGML_TYPE_VTQ1_5_H, GGML_TYPE_KV_NQ4_H, GGML_TYPE_KV_NQ2_H
                };
                const int64_t ne00 = 512;
                const int64_t ne01 = 131; // non-multiple of 4/8/64 to exercise bounds guards!
                const int64_t batch_sizes[4] = { 1, 4, 7, 64 };

                std::mt19937 rng_m(4242);
                std::normal_distribution<float> nd_m(0.0f, 0.25f);
                std::vector<float> W_f32((size_t)(ne00 * ne01));
                for (float & v : W_f32) v = nd_m(rng_m);

                for (enum ggml_type t : test_types) {
                    const size_t row_sz = ggml_row_size(t, ne00);
                    std::vector<uint8_t> W_q((size_t)ne01 * row_sz);
                    ggml_quantize_chunk(t, W_f32.data(), W_q.data(), 0, ne01, ne00, nullptr);

                    // Exact FP32 dequantized matrix for ground-truth check
                    std::vector<float> W_deq((size_t)(ne00 * ne01));
                    const auto * traits = ggml_get_type_traits(t);
                    for (int64_t r = 0; r < ne01; ++r) {
                        traits->to_float(W_q.data() + (size_t)r * row_sz, W_deq.data() + (size_t)r * ne00, ne00);
                    }

                    // 4a. mul_mat across decode (1), few-row MMA/ext (4, 7), and prefill GEMM (64)
                    double worst_rel_ref = 0.0;
                    double min_cos_cpu   = 1.0;
                    bool   mm_ran_gpu    = false;
                    for (int64_t ne11 : batch_sizes) {
                        std::vector<float> X_f32((size_t)(ne00 * ne11));
                        for (float & v : X_f32) v = nd_m(rng_m) * 4.0f;

                        // Exact FP32 reference Y = W_deq * X
                        std::vector<float> Y_ref((size_t)(ne01 * ne11), 0.0f);
                        for (int64_t c = 0; c < ne11; ++c) {
                            for (int64_t r = 0; r < ne01; ++r) {
                                double s = 0.0;
                                for (int64_t k = 0; k < ne00; ++k) {
                                    s += (double)W_deq[(size_t)(r * ne00 + k)] * (double)X_f32[(size_t)(c * ne00 + k)];
                                }
                                Y_ref[(size_t)(c * ne01 + r)] = (float)s;
                            }
                        }

                        auto run_mm = [&](ggml_backend_t bk, bool * supported_out) -> std::vector<float> {
                            struct ggml_init_params p = { 8 * 1024 * 1024, nullptr, true };
                            ggml_context * ctx = ggml_init(p);
                            ggml_tensor * W = ggml_new_tensor_2d(ctx, t, ne00, ne01);
                            ggml_tensor * X = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne00, ne11);
                            ggml_tensor * Y = ggml_mul_mat(ctx, W, X);
                            ggml_cgraph * gf = ggml_new_graph(ctx);
                            ggml_build_forward_expand(gf, Y);
                            if (supported_out != nullptr && !graph_supported_on(gpu_dev, gf)) {
                                *supported_out = false;
                                ggml_free(ctx);
                                return {};
                            }
                            if (supported_out != nullptr) *supported_out = true;
                            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, bk);
                            ggml_backend_tensor_set(W, W_q.data(),   0, W_q.size());
                            ggml_backend_tensor_set(X, X_f32.data(), 0, X_f32.size() * sizeof(float));
                            check(ggml_backend_graph_compute(bk, gf) == GGML_STATUS_SUCCESS, "compute mul_mat on backend");
                            std::vector<float> out((size_t)(ne01 * ne11));
                            ggml_backend_tensor_get(Y, out.data(), 0, out.size() * sizeof(float));
                            ggml_backend_buffer_free(buf);
                            ggml_free(ctx);
                            return out;
                        };

                        bool mm_ok = false;
                        auto Y_gpu = run_mm(gpu, &mm_ok);
                        if (!mm_ok) {
                            continue;
                        }
                        mm_ran_gpu = true;
                        auto Y_cpu = run_mm(cpu, nullptr);

                        double err2 = 0.0, ref2 = 0.0, dot = 0.0, ng = 0.0, nc = 0.0;
                        for (size_t i = 0; i < Y_ref.size(); ++i) {
                            double d = (double)Y_gpu[i] - (double)Y_ref[i];
                            err2 += d * d;
                            ref2 += (double)Y_ref[i] * (double)Y_ref[i];
                            dot  += (double)Y_gpu[i] * (double)Y_cpu[i];
                            ng   += (double)Y_gpu[i] * (double)Y_gpu[i];
                            nc   += (double)Y_cpu[i] * (double)Y_cpu[i];
                        }
                        worst_rel_ref = std::fmax(worst_rel_ref, std::sqrt(err2 / std::fmax(ref2, 1e-30)));
                        min_cos_cpu   = std::fmin(min_cos_cpu, dot / std::sqrt(std::fmax(ng * nc, 1e-30)));
                    }

                    // 4b. GGML_OP_GET_ROWS on GPU vs exact dequant
                    float get_rows_max_err = 0.0f;
                    bool  get_rows_ran_gpu = false;
                    {
                        const int32_t idxs[4] = { 0, 17, 64, (int32_t)(ne01 - 1) };
                        struct ggml_init_params p = { 4 * 1024 * 1024, nullptr, true };
                        ggml_context * ctx = ggml_init(p);
                        ggml_tensor * W   = ggml_new_tensor_2d(ctx, t, ne00, ne01);
                        ggml_tensor * idx = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4);
                        ggml_tensor * out = ggml_get_rows(ctx, W, idx);
                        ggml_cgraph * gf = ggml_new_graph(ctx);
                        ggml_build_forward_expand(gf, out);
                        if (graph_supported_on(gpu_dev, gf)) {
                            get_rows_ran_gpu = true;
                            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
                            ggml_backend_tensor_set(W,   W_q.data(), 0, W_q.size());
                            ggml_backend_tensor_set(idx, idxs,       0, sizeof(idxs));
                            check(ggml_backend_graph_compute(gpu, gf) == GGML_STATUS_SUCCESS, "GPU get_rows");
                            std::vector<float> got((size_t)(ne00 * 4));
                            ggml_backend_tensor_get(out, got.data(), 0, got.size() * sizeof(float));
                            for (int r = 0; r < 4; ++r) {
                                for (int64_t k = 0; k < ne00; ++k) {
                                    float refv = W_deq[(size_t)(idxs[r] * ne00 + k)];
                                    get_rows_max_err = std::fmax(get_rows_max_err, std::fabs(got[(size_t)(r * ne00 + k)] - refv));
                                }
                            }
                            ggml_backend_buffer_free(buf);
                        }
                        ggml_free(ctx);
                    }

                    if (mm_ran_gpu) {
                        std::printf("[PASS] Native GPU (%s) %-8s: mul_mat(1,4,7,64) rel_err=%.2e cos_cpu=%.6f | get_rows_err=%.2e\n",
                                    ggml_backend_dev_name(gpu_dev), ggml_type_name(t), worst_rel_ref, min_cos_cpu, get_rows_max_err);
                        check(worst_rel_ref < 5e-3, "GPU mul_mat rel_err vs dequant < 5e-3");
                        check(min_cos_cpu   > 0.999, "GPU vs CPU mul_mat cosine > 0.999");
                    } else {
                        std::printf("[SKIP] Native GPU (%s) %-8s: mul_mat unsupported by device capabilities | get_rows_err=%.2e (ran=%d)\n",
                                    ggml_backend_dev_name(gpu_dev), ggml_type_name(t), get_rows_max_err, get_rows_ran_gpu ? 1 : 0);
                    }
                    if (get_rows_ran_gpu) {
                        check(get_rows_max_err < 1e-5f, "GPU get_rows exact parity < 1e-5");
                    }
                }

                // 4c. GPU KV Cache Quantize (cpy + set_rows) & Native Metal Flash Attention (decode n_q=1 & prefill n_q=32)
                const enum ggml_type kv_types[2] = { GGML_TYPE_KV_NQ4_H, GGML_TYPE_KV_NQ2_H };
                for (enum ggml_type kvt : kv_types) {
                    const int64_t d_head = 128;
                    const int64_t n_kv   = 64;
                    const int64_t n_h    = 4;
                    const int64_t n_hkv  = 2;

                    std::vector<float> h_k((size_t)(d_head * n_kv * n_hkv));
                    std::vector<float> h_v((size_t)(d_head * n_kv * n_hkv));
                    for (float & v : h_k) v = nd_m(rng_m);
                    for (float & v : h_v) v = nd_m(rng_m);

                    // Verify GPU set_rows (F32 -> KV_NQ*) + cpy (KV_NQ* -> F32) matches CPU
                    float set_rows_max_err = 0.0f;
                    bool  sr_ran_gpu       = false;
                    {
                        std::vector<int64_t> row_idx((size_t)n_kv);
                        for (int64_t i = 0; i < n_kv; ++i) row_idx[(size_t)i] = n_kv - 1 - i;

                        auto run_sr = [&](ggml_backend_t bk, bool * supported_out) -> std::vector<float> {
                            struct ggml_init_params p = { 8 * 1024 * 1024, nullptr, true };
                            ggml_context * ctx = ggml_init(p);
                            ggml_tensor * src  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d_head, n_kv, n_hkv);
                            ggml_tensor * idx  = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_kv);
                            ggml_tensor * dst  = ggml_new_tensor_3d(ctx, kvt, d_head, n_kv, n_hkv);
                            ggml_tensor * sr   = ggml_set_rows(ctx, dst, src, idx);
                            ggml_tensor * f32  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d_head, n_kv, n_hkv);
                            ggml_tensor * out  = ggml_cpy(ctx, sr, f32);
                            ggml_cgraph * gf = ggml_new_graph(ctx);
                            ggml_build_forward_expand(gf, out);
                            if (supported_out != nullptr && !graph_supported_on(gpu_dev, gf)) {
                                *supported_out = false;
                                ggml_free(ctx);
                                return {};
                            }
                            if (supported_out != nullptr) *supported_out = true;
                            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, bk);
                            ggml_backend_tensor_set(src, h_k.data(),     0, h_k.size() * sizeof(float));
                            ggml_backend_tensor_set(idx, row_idx.data(), 0, row_idx.size() * sizeof(int64_t));
                            check(ggml_backend_graph_compute(bk, gf) == GGML_STATUS_SUCCESS, "set_rows+cpy");
                            std::vector<float> res(h_k.size());
                            ggml_backend_tensor_get(out, res.data(), 0, res.size() * sizeof(float));
                            ggml_backend_buffer_free(buf);
                            ggml_free(ctx);
                            return res;
                        };
                        bool sr_ok = false;
                        auto y_gpu = run_sr(gpu, &sr_ok);
                        if (sr_ok) {
                            sr_ran_gpu = true;
                            auto y_cpu = run_sr(cpu, nullptr);
                            for (size_t i = 0; i < y_cpu.size(); ++i) {
                                set_rows_max_err = std::fmax(set_rows_max_err, std::fabs(y_cpu[i] - y_gpu[i]));
                            }
                        }
                    }

                    // Verify Metal Flash Attention (both decode n_q=1 and prefill n_q=32) vs CPU
                    float fa_worst_diff = 0.0f;
                    bool  fa_ran_gpu    = false;
                    const int64_t nq_cases[2] = { 1, 32 };
                    for (int64_t n_q : nq_cases) {
                        std::vector<float> h_q((size_t)(d_head * n_q * n_h));
                        for (float & v : h_q) v = nd_m(rng_m);

                        auto run_fa = [&](ggml_backend_t bk, bool * supported_out) -> std::vector<float> {
                            struct ggml_init_params p = { 16 * 1024 * 1024, nullptr, true };
                            ggml_context * ctx = ggml_init(p);
                            ggml_tensor * Q   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d_head, n_q,  n_h);
                            ggml_tensor * Kf  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d_head, n_kv, n_hkv);
                            ggml_tensor * Vf  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d_head, n_kv, n_hkv);
                            ggml_tensor * Kq  = ggml_new_tensor_3d(ctx, kvt, d_head, n_kv, n_hkv);
                            ggml_tensor * Vq  = ggml_new_tensor_3d(ctx, kvt, d_head, n_kv, n_hkv);
                            ggml_tensor * Kc  = ggml_cpy(ctx, Kf, Kq);
                            ggml_tensor * Vc  = ggml_cpy(ctx, Vf, Vq);
                            ggml_tensor * out = ggml_flash_attn_ext(ctx, Q, Kc, Vc, nullptr, 1.0f / std::sqrt((float)d_head), 0.0f, 0.0f);
                            ggml_cgraph * gf = ggml_new_graph(ctx);
                            ggml_build_forward_expand(gf, out);
                            if (supported_out != nullptr && !graph_supported_on(gpu_dev, gf)) {
                                *supported_out = false;
                                ggml_free(ctx);
                                return {};
                            }
                            if (supported_out != nullptr) *supported_out = true;
                            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, bk);
                            ggml_backend_tensor_set(Q,  h_q.data(), 0, h_q.size() * sizeof(float));
                            ggml_backend_tensor_set(Kf, h_k.data(), 0, h_k.size() * sizeof(float));
                            ggml_backend_tensor_set(Vf, h_v.data(), 0, h_v.size() * sizeof(float));
                            check(ggml_backend_graph_compute(bk, gf) == GGML_STATUS_SUCCESS, "flash_attn_ext");
                            std::vector<float> res((size_t)(d_head * n_h * n_q));
                            ggml_backend_tensor_get(out, res.data(), 0, res.size() * sizeof(float));
                            ggml_backend_buffer_free(buf);
                            ggml_free(ctx);
                            return res;
                        };
                        bool fa_ok = false;
                        auto fa_gpu = run_fa(gpu, &fa_ok);
                        if (!fa_ok) {
                            continue;
                        }
                        fa_ran_gpu = true;
                        auto fa_cpu = run_fa(cpu, nullptr);
                        for (size_t i = 0; i < fa_cpu.size(); ++i) {
                            fa_worst_diff = std::fmax(fa_worst_diff, std::fabs(fa_cpu[i] - fa_gpu[i]));
                        }
                    }

                    std::printf("[%s] Native GPU (%s) %-8s: set_rows+cpy_diff=%.2e (ran=%d) | flash_attn_ext(n_q=1,32)_diff=%.2e (ran=%d)\n",
                                (sr_ran_gpu || fa_ran_gpu) ? "PASS" : "SKIP",
                                ggml_backend_dev_name(gpu_dev), ggml_type_name(kvt),
                                set_rows_max_err, sr_ran_gpu ? 1 : 0, fa_worst_diff, fa_ran_gpu ? 1 : 0);
                    if (sr_ran_gpu) check(set_rows_max_err < 1e-2f, "GPU set_rows+cpy matches CPU");
                    if (fa_ran_gpu) check(fa_worst_diff    < 5e-3f, "GPU flash_attn_ext matches CPU");
                }

                // 4d. Quick Metal GPU GEMV Throughput Benchmark (2048 x 4096): Stock Q4_K vs Q2_K vs Vedic VQ2_H vs VQ3_H
                {
                    const int64_t K = 4096, N = 2048;
                    std::vector<float> Wb((size_t)(K * N)), Xb((size_t)K);
                    for (float & v : Wb) v = nd_m(rng_m);
                    for (float & v : Xb) v = nd_m(rng_m);

                    auto bench_gpu = [&](enum ggml_type bt) -> double {
                        const size_t rsz = ggml_row_size(bt, K);
                        std::vector<uint8_t> Wq((size_t)N * rsz);
                        ggml_quantize_chunk(bt, Wb.data(), Wq.data(), 0, N, K, nullptr);
                        struct ggml_init_params p = { 4 * 1024 * 1024, nullptr, true };
                        ggml_context * ctx = ggml_init(p);
                        ggml_tensor * W = ggml_new_tensor_2d(ctx, bt, K, N);
                        ggml_tensor * X = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, K);
                        ggml_tensor * Y = ggml_mul_mat(ctx, W, X);
                        ggml_cgraph * gf = ggml_new_graph(ctx);
                        ggml_build_forward_expand(gf, Y);
                        if (!graph_supported_on(gpu_dev, gf)) {
                            ggml_free(ctx);
                            return -1.0;
                        }
                        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
                        ggml_backend_tensor_set(W, Wq.data(), 0, Wq.size());
                        ggml_backend_tensor_set(X, Xb.data(), 0, Xb.size() * sizeof(float));
                        for (int w = 0; w < 5; ++w) ggml_backend_graph_compute(gpu, gf);
                        const int iters = 50;
                        auto t0 = std::chrono::steady_clock::now();
                        for (int it = 0; it < iters; ++it) ggml_backend_graph_compute(gpu, gf);
                        auto t1 = std::chrono::steady_clock::now();
                        ggml_backend_buffer_free(buf);
                        ggml_free(ctx);
                        return std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
                    };

                    const double ms_q4k = bench_gpu(GGML_TYPE_Q4_K);
                    const double ms_q2k = bench_gpu(GGML_TYPE_Q2_K);
                    const double ms_vq2 = bench_gpu(GGML_TYPE_VQ2_H);
                    const double ms_vq3 = bench_gpu(GGML_TYPE_VQ3_H);
                    const double ms_vtq = bench_gpu(GGML_TYPE_VTQ1_5_H);
                    std::printf("[BENCH] Native GPU (%s) GEMV (2048x4096): Q4_K=%.3f ms | Q2_K=%.3f ms | VQ2_H=%.3f ms | VQ3_H=%.3f ms | VTQ1_5_H=%.3f ms\n",
                                ggml_backend_dev_name(gpu_dev), ms_q4k, ms_q2k, ms_vq2, ms_vq3, ms_vtq);
                }

                // 4e. Native GPU Vilokanam Column-Strip Sparse AXPY (GGML_OP_VEDIC_SPARSE_AXPY, n_tok=1 & n_tok=5)
                {
                    const int64_t n_out = 512;
                    const int64_t n_in  = 704; // non-multiple of 64 + non-trivial tail!
                    const int64_t n_strips = n_out / QK_VQ2_S;
                    std::vector<float> W_f((size_t)(n_in * n_out));
                    for (float & v : W_f) v = nd_m(rng_m);
                    std::vector<block_vq2_s_col> W_s((size_t)(n_in * n_strips));
                    quantize_vq2_s(W_f.data(), W_s.data(), n_in, n_out, nullptr);

                    float worst_sp_diff = 0.0f;
                    bool  sp_ran_gpu    = false;
                    for (int64_t n_tok : { (int64_t)1, (int64_t)5 }) {
                        std::vector<float> H_f((size_t)(n_in * n_tok));
                        for (float & v : H_f) v = nd_m(rng_m) * 4.0f;
                        const float tau = 0.35f; // ~40%+ columns skipped dynamically

                        auto run_sp = [&](ggml_backend_t bk, bool * supported_out) -> std::vector<float> {
                            struct ggml_init_params p = { 8 * 1024 * 1024, nullptr, true };
                            ggml_context * ctx = ggml_init(p);
                            ggml_tensor * W = ggml_new_tensor_2d(ctx, GGML_TYPE_VQ2_S, n_out, n_in);
                            ggml_tensor * H = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,   n_in,  n_tok);
                            ggml_tensor * Y = ggml_vedic_mul_mat_sparse_col(ctx, W, H, tau);
                            ggml_cgraph * gf = ggml_new_graph(ctx);
                            ggml_build_forward_expand(gf, Y);
                            if (supported_out != nullptr && !graph_supported_on(gpu_dev, gf)) {
                                *supported_out = false;
                                ggml_free(ctx);
                                return {};
                            }
                            if (supported_out != nullptr) *supported_out = true;
                            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, bk);
                            ggml_backend_tensor_set(W, W_s.data(), 0, W_s.size() * sizeof(block_vq2_s_col));
                            ggml_backend_tensor_set(H, H_f.data(), 0, H_f.size() * sizeof(float));
                            check(ggml_backend_graph_compute(bk, gf) == GGML_STATUS_SUCCESS, "compute ggml_vedic_sparse_axpy");
                            std::vector<float> out((size_t)(n_out * n_tok));
                            ggml_backend_tensor_get(Y, out.data(), 0, out.size() * sizeof(float));
                            ggml_backend_buffer_free(buf);
                            ggml_free(ctx);
                            return out;
                        };

                        bool sp_ok = false;
                        auto y_gpu = run_sp(gpu, &sp_ok);
                        if (!sp_ok) {
                            continue;
                        }
                        sp_ran_gpu = true;
                        auto y_cpu = run_sp(cpu, nullptr);
                        for (size_t i = 0; i < y_cpu.size(); ++i) {
                            worst_sp_diff = std::fmax(worst_sp_diff, std::fabs(y_cpu[i] - y_gpu[i]));
                        }
                    }
                    if (sp_ran_gpu) {
                        std::printf("[PASS] Native GPU (%s) VQ2_S   : ggml_vedic_sparse_axpy(n_tok=1,5) max_diff=%.2e\n",
                                    ggml_backend_dev_name(gpu_dev), worst_sp_diff);
                        check(worst_sp_diff < 1e-4f, "GPU == CPU ggml_vedic_sparse_axpy (< 1e-4)");
                    } else {
                        std::printf("[SKIP] Native GPU (%s) VQ2_S   : ggml_vedic_sparse_axpy unsupported by device capabilities\n",
                                    ggml_backend_dev_name(gpu_dev));
                    }
                }
            }
            ggml_backend_free(gpu);
        } else {
            std::printf("[INFO] No GPU backend detected; skipped GPU FWHT parity check.\n");
        }
    }

    ggml_backend_free(cpu);
    std::printf("ALL GGML OP & KV GRAPH TESTS PASSED!\n");
    return 0;
}
