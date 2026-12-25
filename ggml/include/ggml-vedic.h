#pragma once

//
// vedic-llama.cpp: Zero-Dependency Vedic Mathematical & Quantization Primitives
//
// Stage 1A Foundation Header (ADR-001 .. ADR-006)
//   - Sutra 7  (Sankalana-Vyavakalanabhyam): Orthogonal Block-Diagonal FWHT (0-mul)
//   - Sutra 2  (Nikhilam) + Upasutra 1 (Anurupyena): Base-Offset Rotated KV Blocks
//   - Vinculum (Balanced Signed-Digit): Symmetric 2-bit / 4-bit Delta Encoding
//

#include "ggml.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ---------------------------------------------------------------------------
// Constants & Packed Quantization Block Layouts (Milestone 1)
// ---------------------------------------------------------------------------

#define VEDIC_FWHT_MAX_BLOCK_SIZE 512
#define VEDIC_FWHT_DEFAULT_BLOCK_SIZE 256
#define VEDIC_DEFAULT_SEED UINT64_C(0x56454449434C4C4D) /* "VEDICLLM" */

// Tag namespace for deterministic SplitMix64 Rademacher sign streams
enum vedic_sign_tag {
    VEDIC_SIGN_TAG_RESIDUAL  = 1, // Residual stream orthogonal Q (offline folded)
    VEDIC_SIGN_TAG_ATTN_K    = 2, // Per-head Q/K online FWHT
    VEDIC_SIGN_TAG_ATTN_V    = 3, // Per-head V online FWHT (folded into W_O)
    VEDIC_SIGN_TAG_FFN_DOWN  = 4, // Post-SwiGLU dense W_down input FWHT
};

// Nikhilam Base-Offset 4-Bit Hadamard-Rotated KV Cache Block
// Dequant: x[i] = base + d * (q[i] - 8), where q[i] in [0..15] -> delta in [-8..+7]
// Size: 2 + 2 + 64 = 68 bytes for 128 elements = 4.25 bits/element (3.76x smaller than FP16)
#define QK_KV_NQ4_H 128
typedef struct {
    ggml_fp16_t d;                  // residual scale (Anurupyena)
    ggml_fp16_t base;               // shared Nikhilam block centroid B_g
    uint8_t     qs[QK_KV_NQ4_H / 2];// 128 x 4-bit offset-binary signed deltas [-8..+7]
} block_kv_nq4_h;

// Nikhilam Base-Offset 2-Bit Hadamard-Rotated KV Cache Block
// Dequant: x[i] = base + d * (2*code[i] - 3), where code[i] in [0..3] -> {-3,-1,+1,+3}
// Size: 2 + 2 + 32 = 36 bytes for 128 elements = 2.25 bits/element (7.11x smaller than FP16)
#define QK_KV_NQ2_H 128
typedef struct {
    ggml_fp16_t d;                  // residual half-step scale (Lloyd-Max Gaussian optimal)
    ggml_fp16_t base;               // shared Nikhilam block centroid B_g
    uint8_t     qs[QK_KV_NQ2_H / 4];// 128 x 2-bit symmetric Vinculum codes {0,1,2,3}
} block_kv_nq2_h;

#ifdef __cplusplus
static_assert(sizeof(block_kv_nq4_h) == 68, "block_kv_nq4_h must be exactly 68 bytes (4.25 bpw)");
static_assert(sizeof(block_kv_nq2_h) == 36, "block_kv_nq2_h must be exactly 36 bytes (2.25 bpw)");
#else
_Static_assert(sizeof(block_kv_nq4_h) == 68, "block_kv_nq4_h must be exactly 68 bytes (4.25 bpw)");
_Static_assert(sizeof(block_kv_nq2_h) == 36, "block_kv_nq2_h must be exactly 36 bytes (2.25 bpw)");
#endif

// ---------------------------------------------------------------------------
// Stage 1A: Zero-Dependency FWHT & Orthogonal Rotation API (vedic-math.c)
// ---------------------------------------------------------------------------

// Select largest power-of-2 block size <= VEDIC_FWHT_DEFAULT_BLOCK_SIZE dividing dim.
// Returns 0 if dim <= 0 or no power-of-2 >= 16 divides dim (falls back down to 2 if < 16).
GGML_API int32_t vedic_select_block_size(int32_t dim);

// Return true iff block_size is a power of 2 in [2, VEDIC_FWHT_MAX_BLOCK_SIZE].
GGML_API bool vedic_is_valid_block_size(int32_t block_size);

// Deterministic SplitMix64 Rademacher sign generator: fills signs_out[0..n-1] with +1 or -1.
// Bit-exact across x86, ARM64, macOS, Linux, and Windows.
GGML_API void vedic_rademacher_signs(
        uint64_t seed,
        int32_t  layer_id,
        int32_t  tag,
        int32_t  n,
        int8_t * signs_out);

// Pure scalar reference normalized FWHT on one power-of-2 block (exact golden baseline).
// Uses only additions/subtractions for all log2(block_size) butterfly stages, plus one final 1/sqrt(B) scale.
GGML_API void vedic_fwht_f32_block_scalar(float * x, int32_t block_size);

// Auto-dispatched (NEON / AVX2 / scalar) normalized FWHT on one power-of-2 block.
GGML_API void vedic_fwht_f32_block(float * x, int32_t block_size);

// Apply block-diagonal randomized orthogonal Hadamard transform Q = I_{n/B} (x) (H_B D_s):
//   forward (inverse == false): y = H_B (s * x)
//   inverse (inverse == true):  x = s * (H_B y)
// If signs == NULL, applies pure unrandomized H_B (symmetric: forward == inverse).
GGML_API void vedic_hadamard_apply_f32(
        float        * x,
        int32_t        n,
        int32_t        block_size,
        const int8_t * signs,
        bool           inverse);

// Convenience wrapper generating deterministic Rademacher signs on-the-fly (zero heap allocation).
// If seed == 0, skips sign flips (pure Walsh-Hadamard H_B).
GGML_API void vedic_hadamard_apply_seeded_f32(
        float  * x,
        int32_t  n,
        int32_t  block_size,
        uint64_t seed,
        int32_t  layer_id,
        int32_t  tag,
        bool     inverse);

// ---------------------------------------------------------------------------
// Stage 1A: Nikhilam Rotated KV Cache Quantization API (vedic-quants.c)
// ---------------------------------------------------------------------------

GGML_API void quantize_row_kv_nq4_h_ref(const float * GGML_RESTRICT x, block_kv_nq4_h * GGML_RESTRICT y, int64_t k);
GGML_API void quantize_row_kv_nq4_h    (const float * GGML_RESTRICT x, void           * GGML_RESTRICT y, int64_t k);
GGML_API void dequantize_row_kv_nq4_h  (const block_kv_nq4_h * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k);
GGML_API size_t quantize_kv_nq4_h      (const float * GGML_RESTRICT src, void * GGML_RESTRICT dst, int64_t nrow, int64_t n_per_row, const float * quant_weights);

GGML_API void quantize_row_kv_nq2_h_ref(const float * GGML_RESTRICT x, block_kv_nq2_h * GGML_RESTRICT y, int64_t k);
GGML_API void quantize_row_kv_nq2_h    (const float * GGML_RESTRICT x, void           * GGML_RESTRICT y, int64_t k);
GGML_API void dequantize_row_kv_nq2_h  (const block_kv_nq2_h * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k);
GGML_API size_t quantize_kv_nq2_h      (const float * GGML_RESTRICT src, void * GGML_RESTRICT dst, int64_t nrow, int64_t n_per_row, const float * quant_weights);

// Factored Nikhilam dot products: q . v = base * sum(q_i) + d * sum(q_i * delta_i)
// Matches ggml_vec_dot_t signature for direct registration in ggml_type_traits_cpu.
GGML_API void ggml_vec_dot_kv_nq4_h_f32(
        int           n,
        float       * GGML_RESTRICT s,
        size_t        bs,
        const void  * GGML_RESTRICT vx,
        size_t        bx,
        const void  * GGML_RESTRICT vy,
        size_t        by,
        int           nrc);

GGML_API void ggml_vec_dot_kv_nq2_h_f32(
        int           n,
        float       * GGML_RESTRICT s,
        size_t        bs,
        const void  * GGML_RESTRICT vx,
        size_t        bx,
        const void  * GGML_RESTRICT vy,
        size_t        by,
        int           nrc);

#ifdef __cplusplus
}
#endif
