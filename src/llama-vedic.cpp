//
// llama-vedic.cpp — Offline Hadamard Weight Rotation & RMSNorm Gamma Fusion (ADR-001..003)
//

#include "llama-vedic.h"

#include "ggml-vedic.h"
#include "llama-arch.h"
#include "llama-hparams.h"
#include "llama-impl.h"
#include "llama-model-loader.h"

#include <cstdio>
#include <cstring>
#include <stdexcept>

static bool parse_blk_tensor(const std::string & name, int & layer_out, std::string & suffix_out) {
    if (name.rfind("blk.", 0) != 0) {
        return false;
    }
    const size_t dot = name.find('.', 4);
    if (dot == std::string::npos) {
        return false;
    }
    try {
        layer_out  = std::stoi(name.substr(4, dot - 4));
        suffix_out = name.substr(dot + 1);
        return true;
    } catch (...) {
        return false;
    }
}

static std::vector<float> load_tensor_as_f32(
        llama_model_loader & ml,
        const llama_model_loader::llama_tensor_weight & w) {
    const ggml_tensor * t = w.tensor;
    const int64_t n = ggml_nelements(t);
    const size_t nbytes = ggml_nbytes(t);

    std::vector<uint8_t> raw(nbytes);
    const void * ptr = ml.load_data_range(w, 0, nbytes, raw.data());

    std::vector<float> out((size_t)n);
    if (t->type == GGML_TYPE_F32) {
        std::memcpy(out.data(), ptr, (size_t)n * sizeof(float));
    } else {
        const auto * traits = ggml_get_type_traits(t->type);
        if (!traits || !traits->to_float) {
            throw std::runtime_error("vedic_rotator: unsupported norm tensor type");
        }
        traits->to_float(ptr, out.data(), n);
    }
    return out;
}

bool llama_vedic_rotator::init(
        llama_model_loader                & ml,
        const llama_hparams               & hparams,
        const llama_model_quantize_params * params,
        gguf_context                      * ctx_out) {
#ifdef GGML_USE_VEDIC
    if (!params || !params->vedic_rotate) {
        enabled = false;
        return false;
    }

    n_embd       = (int32_t)hparams.n_embd;
    n_head_v_dim = (int32_t)hparams.n_embd_head_v();
    block_size_res = vedic_select_block_size(n_embd);
    seed           = (params->vedic_seed != 0) ? params->vedic_seed : VEDIC_DEFAULT_SEED;
    ffn_down_rotated = params->vedic_rotate_ffn_down;

    if (block_size_res < 16 || !vedic_is_valid_block_size(n_head_v_dim)) {
        throw std::runtime_error(
            format("vedic_rotate: unsupported dimensions n_embd=%d (B=%d), d_head_v=%d",
                   n_embd, block_size_res, n_head_v_dim));
    }

    // Check architecture guard (ADR-002): require standard RMSNorm + separate Q/K/V + dense FFN
    if (hparams.n_expert > 0) {
        throw std::runtime_error("vedic_rotate: MoE expert rotation is not yet enabled in Milestone 1");
    }

    const bool has_output_weight = ml.weights_map.count("output.weight") > 0;
    tied_output = !has_output_weight;

    // Pre-load all norm weight vectors for exact gamma absorption into downstream projections
    for (const auto & kv : ml.weights_map) {
        const std::string & name = kv.first;
        if (name == "output_norm.weight") {
            if (!tied_output) {
                norm_weights[name] = load_tensor_as_f32(ml, kv.second);
            }
            continue;
        }
        int il = -1;
        std::string suf;
        if (parse_blk_tensor(name, il, suf)) {
            if (suf == "attn_norm.bias" || suf == "ffn_norm.bias") {
                throw std::runtime_error("vedic_rotate: LayerNorm bias models are not eligible for residual folding (ADR-002)");
            }
            if (suf == "attn_qkv.weight") {
                throw std::runtime_error("vedic_rotate: fused attn_qkv models are not yet supported in Milestone 1");
            }
            if (suf == "attn_norm.weight" || suf == "ffn_norm.weight") {
                norm_weights[name] = load_tensor_as_f32(ml, kv.second);
            }
        }
    }

    if (norm_weights.empty()) {
        throw std::runtime_error("vedic_rotate: no RMSNorm weight tensors found in source GGUF");
    }

    enabled = true;

    // Write vedic.* GGUF metadata contract (ADR-005)
    gguf_set_val_u32 (ctx_out, "vedic.format_version",            1);
    gguf_set_val_bool(ctx_out, "vedic.hadamard.enabled",          true);
    gguf_set_val_u32 (ctx_out, "vedic.hadamard.block_size",       (uint32_t)block_size_res);
    gguf_set_val_u64 (ctx_out, "vedic.hadamard.seed",             seed);
    gguf_set_val_bool(ctx_out, "vedic.hadamard.ffn_down_rotated", ffn_down_rotated);
    gguf_set_val_bool(ctx_out, "vedic.hadamard.tied_output",      tied_output);

    LLAMA_LOG_INFO("%s: enabled offline Vedic Hadamard rotation (B_res=%d, d_head_v=%d, ffn_down_rot=%s, tied_output=%s, seed=0x%016llx)\n",
                   __func__, block_size_res, n_head_v_dim,
                   ffn_down_rotated ? "true" : "false",
                   tied_output      ? "true" : "false",
                   (unsigned long long)seed);
    return true;
#else
    (void)ml; (void)hparams; (void)params; (void)ctx_out;
    enabled = false;
    return false;
#endif
}

bool llama_vedic_rotator::needs_transform(const std::string & name) const {
    if (!enabled) {
        return false;
    }
    if (name == "token_embd.weight") {
        return true;
    }
    if (name == "output.weight" && !tied_output) {
        return true;
    }
    if (name == "output_norm.weight" && !tied_output) {
        return true;
    }
    int il = -1;
    std::string suf;
    if (parse_blk_tensor(name, il, suf)) {
        return suf == "attn_norm.weight"   ||
               suf == "ffn_norm.weight"    ||
               suf == "attn_q.weight"      ||
               suf == "attn_k.weight"      ||
               suf == "attn_v.weight"      ||
               suf == "attn_output.weight" ||
               suf == "attn_output.bias"   ||
               suf == "ffn_gate.weight"    ||
               suf == "ffn_up.weight"      ||
               suf == "ffn_down.weight"    ||
               suf == "ffn_down.bias";
    }
    return false;
}

bool llama_vedic_rotator::needs_full_tensor(const std::string & name) const {
    if (!enabled) {
        return false;
    }
    int il = -1;
    std::string suf;
    if (parse_blk_tensor(name, il, suf)) {
        // Output-side residual rotation transforms along ne[1] (columns), requiring all rows in memory.
        return suf == "attn_output.weight" || suf == "ffn_down.weight";
    }
    return false;
}

static void rotate_columns_f32(
        float  * data,
        int64_t  n_per_row,
        int64_t  nrows,
        int32_t  block_size,
        uint64_t seed,
        int32_t  layer_id,
        int32_t  tag) {
    // data has shape [ne0 = n_per_row, ne1 = nrows]; apply forward Q to each column c in [0..n_per_row-1]
    std::vector<float> col((size_t)nrows);
    for (int64_t c = 0; c < n_per_row; ++c) {
        for (int64_t r = 0; r < nrows; ++r) {
            col[(size_t)r] = data[r * n_per_row + c];
        }
        vedic_hadamard_apply_seeded_f32(col.data(), (int32_t)nrows, block_size, seed, layer_id, tag, false);
        for (int64_t r = 0; r < nrows; ++r) {
            data[r * n_per_row + c] = col[(size_t)r];
        }
    }
}

void llama_vedic_rotator::transform_slab(
        const std::string & name,
        float             * data,
        int64_t             n_per_row,
        int64_t             nrows_cur) const {
#ifdef GGML_USE_VEDIC
    if (!enabled) {
        return;
    }

    // 1. Overwrite absorbed RMSNorm weights with 1.0f
    if (name == "output_norm.weight" && !tied_output) {
        for (int64_t i = 0; i < n_per_row * nrows_cur; ++i) data[i] = 1.0f;
        return;
    }

    // 2. token_embd.weight [n_embd, n_vocab]: rotate each row by Q_res
    if (name == "token_embd.weight") {
        for (int64_t r = 0; r < nrows_cur; ++r) {
            vedic_hadamard_apply_seeded_f32(
                data + r * n_per_row, (int32_t)n_per_row, block_size_res,
                seed, 0, VEDIC_SIGN_TAG_RESIDUAL, false);
        }
        return;
    }

    // 3. output.weight [n_embd, n_vocab] (untied): absorb output_norm, then rotate each row by Q_res
    if (name == "output.weight" && !tied_output) {
        const auto & gamma = norm_weights.at("output_norm.weight");
        GGML_ASSERT((int64_t)gamma.size() == n_per_row);
        for (int64_t r = 0; r < nrows_cur; ++r) {
            float * row = data + r * n_per_row;
            for (int64_t j = 0; j < n_per_row; ++j) row[j] *= gamma[(size_t)j];
            vedic_hadamard_apply_seeded_f32(
                row, (int32_t)n_per_row, block_size_res,
                seed, 0, VEDIC_SIGN_TAG_RESIDUAL, false);
        }
        return;
    }

    int il = -1;
    std::string suf;
    if (!parse_blk_tensor(name, il, suf)) {
        return;
    }

    if (suf == "attn_norm.weight" || suf == "ffn_norm.weight") {
        for (int64_t i = 0; i < n_per_row * nrows_cur; ++i) data[i] = 1.0f;
        return;
    }

    // 4. Attention Q/K/V weights [n_embd, n_out]: absorb attn_norm, then rotate rows by Q_res
    if (suf == "attn_q.weight" || suf == "attn_k.weight" || suf == "attn_v.weight") {
        const std::string norm_name = "blk." + std::to_string(il) + ".attn_norm.weight";
        const auto & gamma = norm_weights.at(norm_name);
        GGML_ASSERT((int64_t)gamma.size() == n_per_row);
        for (int64_t r = 0; r < nrows_cur; ++r) {
            float * row = data + r * n_per_row;
            for (int64_t j = 0; j < n_per_row; ++j) row[j] *= gamma[(size_t)j];
            vedic_hadamard_apply_seeded_f32(
                row, (int32_t)n_per_row, block_size_res,
                seed, 0, VEDIC_SIGN_TAG_RESIDUAL, false);
        }
        return;
    }

    // 5. FFN gate/up weights [n_embd, n_ff]: absorb ffn_norm, then rotate rows by Q_res
    if (suf == "ffn_gate.weight" || suf == "ffn_up.weight") {
        const std::string norm_name = "blk." + std::to_string(il) + ".ffn_norm.weight";
        const auto & gamma = norm_weights.at(norm_name);
        GGML_ASSERT((int64_t)gamma.size() == n_per_row);
        for (int64_t r = 0; r < nrows_cur; ++r) {
            float * row = data + r * n_per_row;
            for (int64_t j = 0; j < n_per_row; ++j) row[j] *= gamma[(size_t)j];
            vedic_hadamard_apply_seeded_f32(
                row, (int32_t)n_per_row, block_size_res,
                seed, 0, VEDIC_SIGN_TAG_RESIDUAL, false);
        }
        return;
    }

    // 6. attn_output.weight [n_head * d_head_v, n_embd]:
    //    Input side (rows, per-head block d_head_v): fold Q_V (cancels online V FWHT with 0 inverse op!)
    //    Output side (columns, length n_embd): rotate into residual stream via Q_res
    if (suf == "attn_output.weight") {
        GGML_ASSERT(nrows_cur == n_embd);
        GGML_ASSERT((n_per_row % n_head_v_dim) == 0);
        for (int64_t r = 0; r < nrows_cur; ++r) {
            float * row = data + r * n_per_row;
            // Each query head h receives V_g rotated by the EXACT same per-head Q_V (length d_head_v)
            for (int64_t h_off = 0; h_off < n_per_row; h_off += n_head_v_dim) {
                vedic_hadamard_apply_seeded_f32(
                    row + h_off, n_head_v_dim, n_head_v_dim,
                    seed, il, VEDIC_SIGN_TAG_ATTN_V, false);
            }
        }
        rotate_columns_f32(data, n_per_row, nrows_cur, block_size_res, seed, 0, VEDIC_SIGN_TAG_RESIDUAL);
        return;
    }

    // 7. ffn_down.weight [n_ff, n_embd]:
    //    Output side (columns, length n_embd): rotate into residual stream via Q_res
    //    Input side (rows, length n_ff): rotate ONLY if ffn_down_rotated == true (ADR-003!)
    if (suf == "ffn_down.weight") {
        GGML_ASSERT(nrows_cur == n_embd);
        if (ffn_down_rotated) {
            const int32_t b_ff = vedic_select_block_size((int32_t)n_per_row);
            for (int64_t r = 0; r < nrows_cur; ++r) {
                vedic_hadamard_apply_seeded_f32(
                    data + r * n_per_row, (int32_t)n_per_row, b_ff,
                    seed, il, VEDIC_SIGN_TAG_FFN_DOWN, false);
            }
        }
        rotate_columns_f32(data, n_per_row, nrows_cur, block_size_res, seed, 0, VEDIC_SIGN_TAG_RESIDUAL);
        return;
    }

    // 8. Output-space residual biases [n_embd]
    if (suf == "attn_output.bias" || suf == "ffn_down.bias") {
        GGML_ASSERT(n_per_row == n_embd && nrows_cur == 1);
        vedic_hadamard_apply_seeded_f32(
            data, (int32_t)n_per_row, block_size_res,
            seed, 0, VEDIC_SIGN_TAG_RESIDUAL, false);
        return;
    }
#else
    (void)name; (void)data; (void)n_per_row; (void)nrows_cur;
#endif
}
