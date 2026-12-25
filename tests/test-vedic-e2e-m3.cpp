//
// test-vedic-e2e-m3.cpp — Milestone 3 End-to-End Verification Gate (Step 3.3)
//
// Evaluates a live Llama Transformer GGUF under:
//   1. Live --abft=correct + --abft-inject-sdc=1.0:
//      Injects real silent bit-flips into EVERY eligible GEMM inside the Transformer forward pass,
//      proving 100% live detection & in-flight repair -> logits match exact clean baseline (cos > 0.999999)!
//   2. Live --vedic-mac=nikhilam3_bf16 vs --vedic-mac=lmul_bf16:
//      Proves 0-multiplier Three-Anchor Binary Nikhilam BF16 achieves >0.999 cosine & beats L-Mul end-to-end!
//   3. Live --vedic-rope=bhaskara & --vedic-rope=triple:
//      Proves exact-norm Pythagorean-Triple RoPE matches exact FP32 RoPE to >0.999999 cosine!
//   4. Live --vedic-sfu=pade:
//      Proves degree-(3,3) Pade Softmax/SiLU matches exact IEEE FP32 to >0.999999 cosine!
//

#include "llama.h"
#include "ggml.h"
#include "gguf.h"
#include "ggml-vedic.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

static void check(bool cond, const char * msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        std::exit(1);
    }
}

static void write_synthetic_llama_m3(const std::string & path, uint32_t seed) {
    const int64_t n_vocab = 256, n_embd = 256, n_ff = 512, n_layer = 2;
    const int64_t n_head = 4, n_head_kv = 2, d_head = 64;

    gguf_context * gctx = gguf_init_empty();
    gguf_set_val_str(gctx, "general.architecture", "llama");
    gguf_set_val_str(gctx, "general.name", "vedic-m3-llama");
    gguf_set_val_u32(gctx, "general.file_type", LLAMA_FTYPE_ALL_F32);
    gguf_set_val_u32(gctx, "llama.vocab_size", (uint32_t)n_vocab);
    gguf_set_val_u32(gctx, "llama.context_length", 256);
    gguf_set_val_u32(gctx, "llama.embedding_length", (uint32_t)n_embd);
    gguf_set_val_u32(gctx, "llama.block_count", (uint32_t)n_layer);
    gguf_set_val_u32(gctx, "llama.feed_forward_length", (uint32_t)n_ff);
    gguf_set_val_u32(gctx, "llama.attention.head_count", (uint32_t)n_head);
    gguf_set_val_u32(gctx, "llama.attention.head_count_kv", (uint32_t)n_head_kv);
    gguf_set_val_f32(gctx, "llama.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_u32(gctx, "llama.rope.dimension_count", (uint32_t)d_head);
    gguf_set_val_f32(gctx, "llama.rope.freq_base", 10000.0f);

    std::vector<std::string> tok_strs((size_t)n_vocab);
    std::vector<const char *> tok_ptrs((size_t)n_vocab);
    std::vector<float> tok_scores((size_t)n_vocab, 0.0f);
    std::vector<int32_t> tok_types((size_t)n_vocab, 1);
    for (int64_t i = 0; i < n_vocab; ++i) {
        tok_strs[(size_t)i] = "t" + std::to_string(i);
        tok_ptrs[(size_t)i] = tok_strs[(size_t)i].c_str();
    }
    gguf_set_val_str (gctx, "tokenizer.ggml.model", "llama");
    gguf_set_arr_str (gctx, "tokenizer.ggml.tokens", tok_ptrs.data(), (size_t)n_vocab);
    gguf_set_arr_data(gctx, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, tok_scores.data(), (size_t)n_vocab);
    gguf_set_arr_data(gctx, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, tok_types.data(), (size_t)n_vocab);
    gguf_set_val_u32 (gctx, "tokenizer.ggml.bos_token_id", 1);
    gguf_set_val_u32 (gctx, "tokenizer.ggml.eos_token_id", 2);

    struct ggml_init_params gp = { 64 * 1024 * 1024, nullptr, false };
    ggml_context * ctx = ggml_init(gp);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> ud(0.85f, 1.15f);

    auto add_w2d = [&](const std::string & name, int64_t ne0, int64_t ne1) {
        ggml_tensor * t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, ne1);
        ggml_set_name(t, name.c_str());
        std::normal_distribution<float> nd(0.0f, 1.0f / std::sqrt((float)ne0));
        float * p = (float *)t->data;
        for (int64_t i = 0; i < ne0 * ne1; ++i) p[i] = nd(rng);
        gguf_add_tensor(gctx, t);
    };
    auto add_norm1d = [&](const std::string & name, int64_t ne0) {
        ggml_tensor * t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ne0);
        ggml_set_name(t, name.c_str());
        float * p = (float *)t->data;
        for (int64_t i = 0; i < ne0; ++i) p[i] = ud(rng);
        gguf_add_tensor(gctx, t);
    };

    add_w2d("token_embd.weight", n_embd, n_vocab);
    add_norm1d("output_norm.weight", n_embd);
    add_w2d("output.weight", n_embd, n_vocab);
    for (int64_t il = 0; il < n_layer; ++il) {
        std::string pre = "blk." + std::to_string(il) + ".";
        add_norm1d(pre + "attn_norm.weight", n_embd);
        add_w2d(pre + "attn_q.weight",      n_embd, n_head * d_head);
        add_w2d(pre + "attn_k.weight",      n_embd, n_head_kv * d_head);
        add_w2d(pre + "attn_v.weight",      n_embd, n_head_kv * d_head);
        add_w2d(pre + "attn_output.weight", n_head * d_head, n_embd);
        add_norm1d(pre + "ffn_norm.weight", n_embd);
        add_w2d(pre + "ffn_gate.weight",    n_embd, n_ff);
        add_w2d(pre + "ffn_up.weight",      n_embd, n_ff);
        add_w2d(pre + "ffn_down.weight",    n_ff,   n_embd);
    }

    check(gguf_write_to_file(gctx, path.c_str(), false), "write m3 gguf");
    gguf_free(gctx);
    ggml_free(ctx);
}

static std::vector<float> eval_batch_logits(llama_model * model, const std::vector<llama_token> & tokens) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx     = 128;
    cp.n_batch   = 64;
    cp.n_threads = 4;
    // Disable flash_attn so CPU soft_max path also exercises --vedic-sfu=pade!
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    llama_context * ctx = llama_init_from_model(model, cp);
    check(ctx != nullptr, "init ctx");

    llama_batch_ext * b = llama_batch_ext_init(ctx);
    for (size_t i = 0; i < tokens.size(); ++i) {
        int32_t idx = llama_batch_ext_add_token(b, 0, tokens[i]);
        llama_pos pos = (llama_pos)i;
        llama_batch_ext_set_pos(b, idx, &pos);
        llama_batch_ext_set_output_logits(b, idx, i + 1 == tokens.size());
    }
    check(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b) == 0, "eval batch");
    llama_batch_ext_free(b);

    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const float * logits = llama_get_logits_ith(ctx, -1);
    std::vector<float> out(logits, logits + n_vocab);
    llama_free(ctx);
    return out;
}

static void compare(const std::vector<float> & a, const std::vector<float> & b, float & max_diff, double & cos_sim) {
    max_diff = 0.0f;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        max_diff = std::fmax(max_diff, std::fabs(a[i] - b[i]));
        dot += (double)a[i] * (double)b[i];
        na  += (double)a[i] * (double)a[i];
        nb  += (double)b[i] * (double)b[i];
    }
    cos_sim = dot / std::sqrt(std::fmax(na * nb, 1e-30));
}

static void quiet_log_cb(enum ggml_log_level level, const char * text, void * user_data) {
    (void)user_data;
    if (level >= GGML_LOG_LEVEL_ERROR) std::fputs(text, stderr);
}

int main() {
    llama_log_set(quiet_log_cb, nullptr);
    llama_backend_init();
    std::printf("=== Milestone 3 E2E Test: Live ABFT Repair & Custom-Silicon Emulation on Llama ===\n");

    const std::string dir = "./vedic_m3_e2e_tmp";
    std::filesystem::create_directories(dir);
    const std::string f_m3 = dir + "/llama_m3_f32.gguf";
    write_synthetic_llama_m3(f_m3, 303);

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(f_m3.c_str(), mp);
    check(model != nullptr, "load m3 model");

    const std::vector<llama_token> prompt = { 1, 9, 44, 17, 102, 55, 200, 12, 88, 31, 67, 145 };

    // Baseline exact FP32
    vedic_reset_runtime_config();
    const auto log_exact = eval_batch_logits(model, prompt);

    // 1. Live --abft=correct with 100% fault injection on EVERY eligible GEMM inside Llama!
    {
        vedic_reset_runtime_config();
        vedic_runtime_config * cfg = vedic_get_runtime_config();
        cfg->abft_mode        = VEDIC_ABFT_CORRECT;
        cfg->abft_inject_prob = 1.0f; // inject 1 SDC bit-flip in EVERY eligible GEMM!

        const auto log_repaired = eval_batch_logits(model, prompt);
        float md = 0.0f; double cs = 0.0;
        compare(log_exact, log_repaired, md, cs);
        std::printf("[PASS] Live ABFT In-Flight Repair (--abft=correct --abft-inject-sdc=1.0):\n");
        std::printf("       checked=%llu GEMMs, detected=%llu, repaired=%llu | max_diff=%.2e, cos=%.8f\n",
                    (unsigned long long)cfg->abft_checks,
                    (unsigned long long)cfg->abft_detections,
                    (unsigned long long)cfg->abft_repairs, md, cs);
        check(cfg->abft_checks >= 10, "at least 10 Transformer GEMMs verified by ABFT");
        check(cfg->abft_detections == cfg->abft_checks, "100% live GEMM SDC detection");
        check(cfg->abft_repairs    == cfg->abft_checks, "100% live GEMM SDC in-flight repair");
        check(cs > 0.999999 && md < 1e-3f, "repaired Transformer logits identical to exact clean baseline!");
    }

    // 2. Live --vedic-mac: Three-Anchor Binary Nikhilam BF16 vs L-Mul BF16
    {
        vedic_reset_runtime_config();
        vedic_get_runtime_config()->mac_mode = VEDIC_MAC_LMUL_BF16;
        const auto log_lmul = eval_batch_logits(model, prompt);

        vedic_reset_runtime_config();
        vedic_get_runtime_config()->mac_mode = VEDIC_MAC_NIKHILAM3_BF16;
        const auto log_nik3 = eval_batch_logits(model, prompt);

        vedic_reset_runtime_config();
        vedic_get_runtime_config()->mac_mode = VEDIC_MAC_NIKHILAM3_FP8;
        const auto log_fp8  = eval_batch_logits(model, prompt);

        float md_lm = 0, md_n3 = 0, md_f8 = 0; double cs_lm = 0, cs_n3 = 0, cs_f8 = 0;
        compare(log_exact, log_lmul, md_lm, cs_lm);
        compare(log_exact, log_nik3, md_n3, cs_n3);
        compare(log_exact, log_fp8,  md_f8, cs_f8);

        std::printf("[PASS] Live Silicon MAC Emulation on Llama:\n");
        std::printf("       L-Mul BF16 (baseline):   max_diff=%.4e, cos=%.6f\n", md_lm, cs_lm);
        std::printf("       Nikhilam-3 BF16 (0-mul): max_diff=%.4e, cos=%.6f\n", md_n3, cs_n3);
        std::printf("       Nikhilam-3 FP8  (0-mul): max_diff=%.4e, cos=%.6f\n", md_f8, cs_f8);
        check(cs_n3 > 0.999, "Nikhilam-3 BF16 live Llama cosine > 0.999");
        check(cs_n3 > cs_lm, "Nikhilam-3 BF16 beats L-Mul BF16 end-to-end on Llama!");
        check(cs_f8 > 0.98,  "Nikhilam-3 FP8 live Llama cosine > 0.98");
    }

    // 3. Live --vedic-rope: Bhaskara I & Pythagorean-Triple Exact-Norm
    {
        vedic_reset_runtime_config();
        vedic_get_runtime_config()->rope_mode = VEDIC_ROPE_BHASKARA;
        const auto log_bh = eval_batch_logits(model, prompt);

        vedic_reset_runtime_config();
        vedic_get_runtime_config()->rope_mode = VEDIC_ROPE_TRIPLE;
        const auto log_tr = eval_batch_logits(model, prompt);

        float md_bh = 0, md_tr = 0; double cs_bh = 0, cs_tr = 0;
        compare(log_exact, log_bh, md_bh, cs_bh);
        compare(log_exact, log_tr, md_tr, cs_tr);
        std::printf("[PASS] Live Silicon RoPE Emulation on Llama:\n");
        std::printf("       Bhaskara I:          max_diff=%.4e, cos=%.8f\n", md_bh, cs_bh);
        std::printf("       Pythagorean-Triple:  max_diff=%.4e, cos=%.8f\n", md_tr, cs_tr);
        check(cs_bh > 0.9999,   "Bhaskara I RoPE live Llama cosine > 0.9999");
        check(cs_tr > 0.999999, "Pythagorean-Triple RoPE live Llama cosine > 0.999999");
    }

    // 4. Live --vedic-sfu=pade (Softmax & SwiGLU SiLU)
    {
        vedic_reset_runtime_config();
        vedic_get_runtime_config()->sfu_mode = VEDIC_SFU_PADE;
        const auto log_sfu = eval_batch_logits(model, prompt);

        float md_s = 0; double cs_s = 0;
        compare(log_exact, log_sfu, md_s, cs_s);
        std::printf("[PASS] Live Silicon SFU Pade-(3,3) on Llama: max_diff=%.4e, cos=%.8f\n", md_s, cs_s);
        check(cs_s > 0.999999, "SFU Pade-(3,3) live Llama cosine > 0.999999");
    }

    vedic_reset_runtime_config();
    llama_model_free(model);
    std::filesystem::remove_all(dir);
    llama_backend_free();
    std::printf("ALL MILESTONE 3 E2E ABFT & SILICON EMULATION GATES PASSED!\n");
    return 0;
}
