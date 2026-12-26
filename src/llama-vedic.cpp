//
// llama-vedic.cpp — Offline Hadamard Weight Rotation & RMSNorm Gamma Fusion (ADR-001..003)
//

#include "llama-vedic.h"

#include "ggml-vedic.h"
#include "llama-arch.h"
#include "llama-context.h"
#include "llama-hparams.h"
#include "llama-impl.h"
#include "llama-model-loader.h"

#include <algorithm>
#include <cmath>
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

bool llama_vedic_is_ffn_down_weight(const std::string & name) {
    int il = -1;
    std::string suf;
    return parse_blk_tensor(name, il, suf) && suf == "ffn_down.weight";
}

bool llama_vedic_postnorm_weight_spec(
        const std::string & name,
        int64_t             ne0,
        int32_t             preferred_block_size,
        bool                ffn_down_rotated,
        bool                tied_output,
        int32_t           & block_size_out,
        int32_t           & layer_id_out,
        int32_t           & tag_out) {
#ifdef GGML_USE_VEDIC
    const int32_t b = (preferred_block_size >= 16 && vedic_is_valid_block_size(preferred_block_size) && (ne0 % preferred_block_size) == 0)
                    ? preferred_block_size
                    : vedic_select_block_size((int32_t)ne0);
    if (b < 16) {
        return false;
    }
    if (name == "output.weight" && !tied_output) {
        block_size_out = b;
        layer_id_out   = 0;
        tag_out        = VEDIC_SIGN_TAG_POSTNORM_OUT;
        return true;
    }
    int il = -1;
    std::string suf;
    if (!parse_blk_tensor(name, il, suf)) {
        return false;
    }
    if (suf == "attn_q.weight" || suf == "attn_k.weight" || suf == "attn_v.weight" || suf == "attn_qkv.weight") {
        block_size_out = b;
        layer_id_out   = il;
        tag_out        = VEDIC_SIGN_TAG_POSTNORM_ATTN;
        return true;
    }
    if (suf == "ffn_gate.weight"      || suf == "ffn_up.weight"      || suf == "ffn_gate_up.weight" ||
        suf == "ffn_gate_exps.weight" || suf == "ffn_up_exps.weight" || suf == "ffn_gate_up_exps.weight") {
        block_size_out = b;
        layer_id_out   = il;
        tag_out        = VEDIC_SIGN_TAG_POSTNORM_FFN;
        return true;
    }
    if (ffn_down_rotated && (suf == "ffn_down.weight" || suf == "ffn_down_exps.weight")) {
        block_size_out = b;
        layer_id_out   = il;
        tag_out        = VEDIC_SIGN_TAG_FFN_DOWN;
        return true;
    }
    return false;
#else
    (void)name; (void)ne0; (void)preferred_block_size; (void)ffn_down_rotated; (void)tied_output;
    (void)block_size_out; (void)layer_id_out; (void)tag_out;
    return false;
#endif
}

enum ggml_type llama_vedic_preset_target_type(
        enum llama_vedic_preset preset,
        const std::string     & name,
        int                     n_layer,
        int64_t                 ne0,
        int64_t                 ne1,
        bool                    sparse_enabled) {
#ifdef GGML_USE_VEDIC
    const bool div256 = (ne0 % QK_VEDIC) == 0;
    const bool div64c = (ne1 % QK_VQ2_S) == 0;

    int il_pre = -1;
    std::string suf_pre;
    const bool is_blk_pre = parse_blk_tensor(name, il_pre, suf_pre);
    // Proportional super-weight protection (Anurupyena + Vyashti-Samashtih):
    // early n_layer/8 blocks (e.g. blk.0..3 on 32L, blk.0..7 on 64L 32B, blk.0..9 on 80L 70B)
    // and final 2 blocks host extreme LLM super-weights (Yu et al., 2024) -> protect at Q4_K!
    const int  sw_early = std::max(3, n_layer / 8);
    const bool is_superweight_down = is_blk_pre && suf_pre == "ffn_down.weight" && (n_layer >= 12) &&
                                     (il_pre < sw_early || il_pre >= n_layer - 2);

    if (sparse_enabled && llama_vedic_is_ffn_down_weight(name) && div64c) {
        if (is_superweight_down) {
            return div256 ? GGML_TYPE_Q4_K : GGML_TYPE_Q4_0;
        }
        return GGML_TYPE_VQ2_S;
    }
    if (preset == LLAMA_VEDIC_PRESET_NONE) {
        return GGML_TYPE_COUNT;
    }

    auto pick_vq = [&](enum ggml_type pref) -> enum ggml_type {
        if ((pref == GGML_TYPE_VQ2_H || pref == GGML_TYPE_VQ3_H || pref == GGML_TYPE_VTQ1_5_H) && !div256) {
            return GGML_TYPE_Q4_0;
        }
        return pref;
    };

    // Untied vocabulary classifier head (output.weight): protect at Q6_K/Q4_K so 128k-262k logits never collapse
    // (<1.2% size impact on 7B-70B, matching upstream Q2_K / IQ2_XS output protection).
    if (name == "output.weight") {
        if (n_layer < 12) {
            return (preset == LLAMA_VEDIC_PRESET_LAPTOP_16GB || preset == LLAMA_VEDIC_PRESET_TERNARY_NATIVE)
                 ? (div256 ? GGML_TYPE_Q4_K : GGML_TYPE_Q4_0)
                 : pick_vq(GGML_TYPE_VQ3_H);
        }
        switch (preset) {
            case LLAMA_VEDIC_PRESET_LAPTOP_8GB:
            case LLAMA_VEDIC_PRESET_ULTRA_2BIT:
            case LLAMA_VEDIC_PRESET_TERNARY_NATIVE: return div256 ? GGML_TYPE_Q4_K : GGML_TYPE_Q4_0;
            case LLAMA_VEDIC_PRESET_LAPTOP_16GB:    return div256 ? GGML_TYPE_Q6_K : GGML_TYPE_Q8_0;
            default:                                return GGML_TYPE_COUNT;
        }
    }

    if (name == "token_embd.weight") {
        switch (preset) {
            case LLAMA_VEDIC_PRESET_LAPTOP_8GB:     return pick_vq(GGML_TYPE_VQ3_H);
            case LLAMA_VEDIC_PRESET_LAPTOP_16GB:    return div256 ? GGML_TYPE_Q4_K : GGML_TYPE_Q4_0;
            case LLAMA_VEDIC_PRESET_ULTRA_2BIT:     return pick_vq(GGML_TYPE_VQ3_H);
            case LLAMA_VEDIC_PRESET_TERNARY_NATIVE: return div256 ? GGML_TYPE_Q4_K : GGML_TYPE_Q4_0;
            default:                                return GGML_TYPE_COUNT;
        }
    }

    int il = -1;
    std::string suf;
    if (!parse_blk_tensor(name, il, suf)) {
        return GGML_TYPE_COUNT;
    }
    if (suf.size() < 7 || suf.compare(suf.size() - 7, 7, ".weight") != 0) {
        return GGML_TYPE_COUNT;
    }
    if (suf == "attn_norm.weight" || suf == "ffn_norm.weight") {
        return GGML_TYPE_COUNT;
    }

    // Protect first 2 and last 2 transformer blocks when n_layer >= 6 (Vyashti-Samashtih)
    const bool is_edge_layer = (n_layer >= 6) && (il < 2 || il >= n_layer - 2);
    // On GQA >= 4 models (ne0 = n_embd >= 4 * ne1), attn_v is 4x-8x smaller than attn_q -> Q4_K costs <0.5% size!
    const bool is_high_gqa_v = (suf == "attn_v.weight") && (ne1 > 0) && (ne0 >= 4 * ne1);

    switch (preset) {
        case LLAMA_VEDIC_PRESET_LAPTOP_8GB:
            if (is_superweight_down || is_high_gqa_v) {
                return div256 ? GGML_TYPE_Q4_K : GGML_TYPE_Q4_0;
            }
            if (is_edge_layer || suf == "attn_v.weight" || suf == "attn_output.weight") {
                return pick_vq(GGML_TYPE_VQ3_H);
            }
            return pick_vq(GGML_TYPE_VQ2_H);

        case LLAMA_VEDIC_PRESET_LAPTOP_16GB:
            if (is_superweight_down || is_high_gqa_v) {
                return div256 ? GGML_TYPE_Q4_K : GGML_TYPE_Q4_0;
            }
            if (is_edge_layer || suf == "attn_v.weight" || suf == "attn_output.weight" || suf == "ffn_down.weight") {
                return pick_vq(GGML_TYPE_VQ3_H);
            }
            return pick_vq(GGML_TYPE_VQ2_H);

        case LLAMA_VEDIC_PRESET_ULTRA_2BIT:
            if (is_edge_layer) {
                return pick_vq(GGML_TYPE_VQ3_H);
            }
            if (suf == "ffn_down.weight" && !sparse_enabled) {
                return pick_vq(GGML_TYPE_VTQ1_5_H);
            }
            return pick_vq(GGML_TYPE_VQ2_H);

        case LLAMA_VEDIC_PRESET_TERNARY_NATIVE:
            return pick_vq(GGML_TYPE_VTQ1_5_H);

        default:
            return GGML_TYPE_COUNT;
    }
#else
    (void)preset; (void)name; (void)n_layer; (void)ne0; (void)ne1; (void)sparse_enabled;
    return GGML_TYPE_COUNT;
#endif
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
    const bool want_sparse = params && (params->vedic_sparse_target > 0.0f || (params->vedic_sparse_thresholds && params->vedic_sparse_n_layers > 0));
    const bool want_preset = params && (params->vedic_preset != LLAMA_VEDIC_PRESET_NONE);
    // Keep offline Hadamard rotation explicitly opt-in (--vedic-rotate) so presets do not absorb
    // high-variance RMSNorm gamma into sub-3-bit weights or mismatch unrotated imatrix bases.
    const bool want_rotate          = params && params->vedic_rotate;
    const bool want_rotate_postnorm = params && params->vedic_rotate_postnorm;

    if (want_rotate && want_rotate_postnorm) {
        throw std::runtime_error("vedic_rotate: --vedic-rotate and --vedic-rotate-postnorm are mutually exclusive");
    }

    sparse_enabled = want_sparse;

    if (want_preset) {
        gguf_set_val_u32(ctx_out, "vedic.preset", (uint32_t)params->vedic_preset);
    }
    if (want_sparse) {
        gguf_set_val_bool(ctx_out, "vedic.sparse.enabled", true);
        std::vector<float> taus((size_t)hparams.n_layer(), 0.0f);
        if (params->vedic_sparse_thresholds && params->vedic_sparse_n_layers > 0) {
            const int n_copy = std::min<int>((int)hparams.n_layer(), params->vedic_sparse_n_layers);
            for (int l = 0; l < n_copy; ++l) {
                taus[(size_t)l] = params->vedic_sparse_thresholds[l];
            }
        }
        gguf_set_arr_data(ctx_out, "vedic.sparse.thresholds", GGUF_TYPE_FLOAT32, taus.data(), taus.size());
    }

    if (!want_rotate && !want_rotate_postnorm) {
        enabled       = false;
        postnorm_mode = false;
        return false;
    }

    n_embd           = (int32_t)hparams.n_embd;
    n_head_v_dim     = (int32_t)hparams.n_embd_head_v();
    block_size_res   = vedic_select_block_size(n_embd);
    seed             = (params->vedic_seed != 0) ? params->vedic_seed : VEDIC_DEFAULT_SEED;
    // ADR-003: NEVER rotate ffn_down input when Vilokanam sparsity is enabled!
    ffn_down_rotated = want_sparse ? false : params->vedic_rotate_ffn_down;
    tied_output      = (ml.weights_map.count("output.weight") == 0);

    if (want_rotate_postnorm) {
        // Option 4B (Parseval-Exact Sub-Block Hadamard):
        // When paired with 16-element asymmetric (scale, min) VQ2_H / VQ3_H presets (laptop-8gb, laptop-16gb, ultra-2bit),
        // align post-norm FWHT block size to B = 16 so intra-sub-block spikes are smoothed by 4x with ZERO cross-sub-block
        // variance leakage and 100% Parseval-exact per-sub-block imatrix importance preservation!
        if ((params->vedic_preset == LLAMA_VEDIC_PRESET_LAPTOP_8GB  ||
             params->vedic_preset == LLAMA_VEDIC_PRESET_LAPTOP_16GB ||
             params->vedic_preset == LLAMA_VEDIC_PRESET_ULTRA_2BIT) &&
            (n_embd % 16) == 0) {
            block_size_res = 16;
        }
        if (block_size_res < 16) {
            throw std::runtime_error(format("vedic_rotate_postnorm: unsupported n_embd=%d (B=%d)", n_embd, block_size_res));
        }
        enabled       = true;
        postnorm_mode = true;

        gguf_set_val_u32 (ctx_out, "vedic.format_version",            1);
        gguf_set_val_bool(ctx_out, "vedic.hadamard.postnorm",         true);
        gguf_set_val_u32 (ctx_out, "vedic.hadamard.block_size",       (uint32_t)block_size_res);
        gguf_set_val_u64 (ctx_out, "vedic.hadamard.seed",             seed);
        gguf_set_val_bool(ctx_out, "vedic.hadamard.ffn_down_rotated", ffn_down_rotated);
        gguf_set_val_bool(ctx_out, "vedic.hadamard.tied_output",      tied_output);

        LLAMA_LOG_INFO("%s: enabled universal Vedic post-norm FWHT rotation (B=%d, ffn_down_rot=%s, tied_output=%s, seed=0x%016llx)\n",
                       __func__, block_size_res,
                       ffn_down_rotated ? "true" : "false",
                       tied_output      ? "true" : "false",
                       (unsigned long long)seed);
        return true;
    }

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

bool llama_vedic_rotator::needs_transform(const std::string & name, int64_t ne0) const {
    if (!enabled) {
        return false;
    }
    if (postnorm_mode) {
        int32_t b = 0, lid = 0, tag = 0;
        return llama_vedic_postnorm_weight_spec(name, ne0, block_size_res, ffn_down_rotated, tied_output, b, lid, tag);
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

bool llama_vedic_rotator::has_rotated_input(const std::string & name, int64_t ne0) const {
    if (!enabled) {
        return false;
    }
    if (postnorm_mode) {
        int32_t b = 0, lid = 0, tag = 0;
        return llama_vedic_postnorm_weight_spec(name, ne0, block_size_res, ffn_down_rotated, tied_output, b, lid, tag);
    }
    if (name == "output.weight" && !tied_output) {
        return true;
    }
    int il = -1;
    std::string suf;
    if (parse_blk_tensor(name, il, suf)) {
        return suf == "attn_q.weight"      ||
               suf == "attn_k.weight"      ||
               suf == "attn_v.weight"      ||
               suf == "attn_output.weight" ||
               suf == "ffn_gate.weight"    ||
               suf == "ffn_up.weight"      ||
               (suf == "ffn_down.weight" && ffn_down_rotated);
    }
    return false;
}

const float * llama_vedic_rotator::project_imatrix(
        const std::string  & name,
        const float        * imatrix,
        int64_t              ne0,
        std::vector<float> & scratch) const {
#ifdef GGML_USE_VEDIC
    if (!imatrix || !has_rotated_input(name, ne0)) {
        return imatrix;
    }
    int32_t b = vedic_select_block_size((int32_t)ne0);
    if (postnorm_mode) {
        int32_t lid = 0, tag = 0;
        if (!llama_vedic_postnorm_weight_spec(name, ne0, block_size_res, ffn_down_rotated, tied_output, b, lid, tag)) {
            return imatrix;
        }
    } else {
        int il = -1;
        std::string suf;
        if (parse_blk_tensor(name, il, suf) && suf == "attn_output.weight") {
            b = n_head_v_dim;
        } else if (!parse_blk_tensor(name, il, suf) || suf != "ffn_down.weight") {
            b = block_size_res;
        }
    }
    if (b < 16 || (ne0 % b) != 0) {
        return imatrix;
    }
    scratch.resize((size_t)ne0);
    for (int64_t off = 0; off < ne0; off += b) {
        double sum = 0.0;
        for (int32_t j = 0; j < b; ++j) {
            sum += (double)imatrix[off + j];
        }
        const float avg = (float)(sum / (double)b);
        for (int32_t j = 0; j < b; ++j) {
            scratch[(size_t)(off + j)] = avg;
        }
    }
    return scratch.data();
#else
    (void)name; (void)ne0; (void)scratch;
    return imatrix;
#endif
}

bool llama_vedic_rotator::needs_full_tensor(const std::string & name) const {
    if (sparse_enabled && llama_vedic_is_ffn_down_weight(name)) {
        return true;
    }
    if (!enabled || postnorm_mode) {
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

bool llama_vedic_rotator::is_sparse_col_tensor(const std::string & name, enum ggml_type target_type, int64_t ne1) const {
#ifdef GGML_USE_VEDIC
    return sparse_enabled && target_type == GGML_TYPE_VQ2_S && llama_vedic_is_ffn_down_weight(name) && (ne1 % QK_VQ2_S) == 0;
#else
    (void)name; (void)target_type; (void)ne1;
    return false;
#endif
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

    if (postnorm_mode) {
        int32_t b = 0, lid = 0, tag = 0;
        if (llama_vedic_postnorm_weight_spec(name, n_per_row, block_size_res, ffn_down_rotated, tied_output, b, lid, tag)) {
            for (int64_t r = 0; r < nrows_cur; ++r) {
                vedic_hadamard_apply_seeded_f32(
                    data + r * n_per_row, (int32_t)n_per_row, b,
                    seed, lid, tag, false);
            }
        }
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

// ---------------------------------------------------------------------------
// Step 2.3: Vilokanam Per-Layer Activation Sparsity Quantile Calibrator
// ---------------------------------------------------------------------------

struct vedic_calib_state {
    int32_t                         n_layer;
    std::vector<std::vector<float>> abs_mags;
    ggml_backend_sched_eval_callback prev_cb;
    void                           * prev_ud;
};

static bool vedic_calib_eval_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * st = (vedic_calib_state *)user_data;
    const char * name = ggml_get_name(t);
    constexpr const char * prefix = "vedic_ffn_pre_down-";
    constexpr size_t prefix_len   = 19;

    if (name && std::strncmp(name, prefix, prefix_len) == 0) {
        if (ask) {
            return true;
        }
        const int il = std::atoi(name + prefix_len);
        if (il >= 0 && il < st->n_layer && t->type == GGML_TYPE_F32) {
            const int64_t ne = ggml_nelements(t);
            std::vector<float> buf((size_t)ne);
            ggml_backend_tensor_get(t, buf.data(), 0, (size_t)ne * sizeof(float));
            auto & dst = st->abs_mags[(size_t)il];
            dst.reserve(dst.size() + (size_t)ne);
            for (int64_t i = 0; i < ne; ++i) {
                dst.push_back(std::fabs(buf[(size_t)i]));
            }
        }
        return true;
    }
    if (st->prev_cb) {
        return st->prev_cb(t, ask, st->prev_ud);
    }
    return false;
}

int32_t llama_vedic_calibrate_sparsity(
        struct llama_context * ctx,
        const llama_token    * tokens,
        int32_t                n_tokens,
        float                  target_sparsity,
        float                * thresholds_out,
        int32_t                n_layers_max) {
    if (!ctx || !tokens || n_tokens <= 0 || !thresholds_out || n_layers_max <= 0) {
        return -1;
    }
    if (target_sparsity < 0.0f) target_sparsity = 0.0f;
    if (target_sparsity > 0.95f) target_sparsity = 0.95f;

    const llama_model * model = llama_get_model(ctx);
    const int32_t n_layer = std::min<int32_t>(llama_model_n_layer(model), n_layers_max);

    vedic_calib_state st;
    st.n_layer  = n_layer;
    st.abs_mags.resize((size_t)n_layer);
    st.prev_cb  = ctx->get_cparams().cb_eval;
    st.prev_ud  = ctx->get_cparams().cb_eval_user_data;

    // Install lightweight evaluation observer on "vedic_ffn_pre_down-<il>"
    auto & cparams = const_cast<llama_cparams &>(ctx->get_cparams());
    cparams.cb_eval           = vedic_calib_eval_cb;
    cparams.cb_eval_user_data = &st;

    llama_memory_clear(llama_get_memory(ctx), true);
    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    const int32_t max_batch = std::max<int32_t>(1, (int32_t)llama_n_batch(ctx));

    int32_t rc = 0;
    for (int32_t off = 0; off < n_tokens; off += max_batch) {
        llama_batch_ext_clear(batch);
        const int32_t chunk = std::min<int32_t>(max_batch, n_tokens - off);
        for (int32_t i = 0; i < chunk; ++i) {
            const int32_t idx = llama_batch_ext_add_token(batch, 0, tokens[off + i]);
            llama_pos pos = off + i;
            llama_batch_ext_set_pos(batch, idx, &pos);
            llama_batch_ext_set_output_logits(batch, idx, i == chunk - 1);
        }
        rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
        if (rc != 0) {
            break;
        }
    }

    llama_batch_ext_free(batch);
    cparams.cb_eval           = st.prev_cb;
    cparams.cb_eval_user_data = st.prev_ud;

    if (rc != 0) {
        return -2;
    }

    for (int32_t il = 0; il < n_layer; ++il) {
        auto & mags = st.abs_mags[(size_t)il];
        if (mags.empty() || target_sparsity <= 0.0f) {
            thresholds_out[il] = 0.0f;
            continue;
        }
        const size_t k = std::min<size_t>(mags.size() - 1, (size_t)((double)target_sparsity * (double)mags.size()));
        std::nth_element(mags.begin(), mags.begin() + (ptrdiff_t)k, mags.end());
        thresholds_out[il] = mags[k];
    }

    return n_layer;
}
