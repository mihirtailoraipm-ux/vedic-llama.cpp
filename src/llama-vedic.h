#pragma once

//
// llama-vedic.h — Offline Hadamard Rotation, Vyashti-Samashtih Presets & Vilokanam Sparsity
//

#include "ggml.h"
#include "llama.h"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

struct gguf_context;
struct llama_model_loader;
struct llama_hparams;

// Vyashti-Samashtih mixed-bit preset allocator (Step 2.2)
// Returns the recommended GGML type for a weight tensor given the active laptop preset.
// Returns GGML_TYPE_COUNT if the tensor should keep its default quantization type.
enum ggml_type llama_vedic_preset_target_type(
        enum llama_vedic_preset preset,
        const std::string     & name,
        int                     n_layer,
        int64_t                 ne0,
        int64_t                 ne1,
        bool                    sparse_enabled);

// Returns true iff tensor name is "blk.<L>.ffn_down.weight"
bool llama_vedic_is_ffn_down_weight(const std::string & name);

// Manages offline orthogonal rotation Q_res (residual stream), per-head V -> W_O folding,
// optional dense ffn_down input rotation, ADR-003 sparse compatibility, and exact RMSNorm gamma absorption.
class llama_vedic_rotator {
public:
    bool     enabled          = false;
    bool     ffn_down_rotated = false;
    bool     tied_output      = false;
    bool     sparse_enabled   = false;
    int32_t  block_size_res   = 256;
    int32_t  n_embd           = 0;
    int32_t  n_head_v_dim     = 0;
    uint64_t seed             = 0;

    // Pre-loaded FP32 norm weights ("blk.L.attn_norm.weight", "blk.L.ffn_norm.weight", "output_norm.weight")
    std::unordered_map<std::string, std::vector<float>> norm_weights;

    // Inspect model tensors, validate RMSNorm architecture, load 1D norm vectors,
    // and populate vedic.* GGUF metadata into ctx_out.
    bool init(
            llama_model_loader                & ml,
            const llama_hparams               & hparams,
            const llama_model_quantize_params * params,
            gguf_context                      * ctx_out);

    // Returns true if this tensor must be modified in FP32 before quantizing/writing.
    bool needs_transform(const std::string & name) const;

    // Returns true if this tensor needs full-column access (all ne[1] rows loaded in one slab).
    bool needs_full_tensor(const std::string & name) const;

    // Returns true if this tensor should be transposed to column-strip VQ2_S layout [n_embd, n_ff].
    bool is_sparse_col_tensor(const std::string & name, enum ggml_type target_type, int64_t ne1) const;

    // Apply exact in-place FP32 offline transformation to a slab [n_per_row x nrows_cur].
    void transform_slab(
            const std::string & name,
            float             * data,
            int64_t             n_per_row,
            int64_t             nrows_cur) const;
};
