//
// vedic-calibrate.cpp — Vilokanam Per-Layer Post-SwiGLU Sparsity Quantile Calibrator (Step 2.3)
//
// Runs a calibration text file through a GGUF model, collects empirical post-SwiGLU activation
// magnitudes |h^(l)| for every layer l, and outputs exact p-th quantile thresholds tau_l
// consumable by `llama-quantize --vedic-preset ... --vedic-sparse-file <out>`.
//

#include "llama.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static void print_usage(const char * prog) {
    std::fprintf(stderr,
        "Usage: %s -m <model.gguf> -f <calib.txt> -o <thresholds.txt> [-p <sparsity=0.40>] [-n <max_tokens=1024>] [-t <threads=4>]\n",
        prog);
}

int main(int argc, char ** argv) {
    std::string model_path;
    std::string text_path;
    std::string out_path = "vedic_sparse_taus.txt";
    float target_sparsity = 0.40f;
    int32_t max_tokens    = 1024;
    int32_t n_threads     = 4;

    for (int i = 1; i < argc; ++i) {
        if      (std::strcmp(argv[i], "-m") == 0 && i + 1 < argc) model_path      = argv[++i];
        else if (std::strcmp(argv[i], "-f") == 0 && i + 1 < argc) text_path       = argv[++i];
        else if (std::strcmp(argv[i], "-o") == 0 && i + 1 < argc) out_path        = argv[++i];
        else if (std::strcmp(argv[i], "-p") == 0 && i + 1 < argc) target_sparsity = std::strtof(argv[++i], nullptr);
        else if (std::strcmp(argv[i], "-n") == 0 && i + 1 < argc) max_tokens      = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "-t") == 0 && i + 1 < argc) n_threads       = std::atoi(argv[++i]);
        else { print_usage(argv[0]); return 1; }
    }

    if (model_path.empty() || text_path.empty()) {
        print_usage(argv[0]);
        return 1;
    }

    std::ifstream tf(text_path);
    if (!tf) {
        std::fprintf(stderr, "error: cannot open calibration text file '%s'\n", text_path.c_str());
        return 1;
    }
    std::ostringstream ss;
    ss << tf.rdbuf();
    const std::string text = ss.str();

    llama_backend_init();

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0; // CPU capture for guaranteed zero-copy tensor readback
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mp);
    if (!model) {
        std::fprintf(stderr, "error: failed to load model '%s'\n", model_path.c_str());
        llama_backend_free();
        return 1;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    std::vector<llama_token> tokens((size_t)max_tokens + 16);
    int32_t n_tok = llama_tokenize(vocab, text.c_str(), (int32_t)text.size(), tokens.data(), (int32_t)tokens.size(), true, false);
    if (n_tok < 0) {
        tokens.resize((size_t)(-n_tok));
        n_tok = llama_tokenize(vocab, text.c_str(), (int32_t)text.size(), tokens.data(), (int32_t)tokens.size(), true, false);
    }
    if (n_tok > max_tokens) n_tok = max_tokens;
    if (n_tok <= 0) {
        std::fprintf(stderr, "error: calibration text produced 0 tokens\n");
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx     = (uint32_t)std::max<int32_t>(n_tok + 16, 256);
    cp.n_batch   = (uint32_t)std::min<int32_t>(n_tok, 256);
    cp.n_threads = n_threads;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) {
        std::fprintf(stderr, "error: failed to init context\n");
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    const int32_t n_layer = llama_model_n_layer(model);
    std::vector<float> taus((size_t)n_layer, 0.0f);
    const int32_t n_cal = llama_vedic_calibrate_sparsity(ctx, tokens.data(), n_tok, target_sparsity, taus.data(), n_layer);
    if (n_cal != n_layer) {
        std::fprintf(stderr, "error: calibration failed (rc=%d)\n", n_cal);
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    std::ofstream of(out_path);
    for (int32_t il = 0; il < n_layer; ++il) {
        of << taus[(size_t)il] << "\n";
        std::printf("layer %3d: tau = %.6f (target sparsity = %.1f%%)\n", il, taus[(size_t)il], 100.0f * target_sparsity);
    }
    std::printf("Wrote %d Vilokanam per-layer sparsity thresholds to %s\n", n_layer, out_path.c_str());

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
