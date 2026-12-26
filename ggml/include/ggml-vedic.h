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
    VEDIC_SIGN_TAG_RESIDUAL      = 1, // Residual stream orthogonal Q (offline folded)
    VEDIC_SIGN_TAG_ATTN_K        = 2, // Per-head Q/K online FWHT
    VEDIC_SIGN_TAG_ATTN_V        = 3, // Per-head V online FWHT (folded into W_O)
    VEDIC_SIGN_TAG_FFN_DOWN      = 4, // Post-SwiGLU dense W_down input FWHT
    VEDIC_SIGN_TAG_POSTNORM_ATTN = 5, // Post-attn_norm online FWHT (wq, wk, wv)
    VEDIC_SIGN_TAG_POSTNORM_FFN  = 6, // Post-ffn_norm online FWHT (ffn_gate, ffn_up)
    VEDIC_SIGN_TAG_POSTNORM_OUT  = 7, // Post-output_norm online FWHT (untied output.weight)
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

// ---------------------------------------------------------------------------
// Milestone 2: Sign-Plane Vinculum Weight Blocks & Overflow-Safe LUT Activations
// ---------------------------------------------------------------------------

#define QK_VEDIC 256  // 8 sub-blocks of 32 weights (Vyashti-Samashti)

// 2-bit Nikhilam Base-Offset Lane-Interleaved Block (v1.1):
//   16 sub-blocks of 16 weights: w[sb*16 + l] = (d * sc[sb]) * q - (dmin * mn[sb]), q in {0..3}
//   scales[sb]: lo4 = sc in [0..15], hi4 = mn in [0..15]
//   qs[64]: 4 chunks x 16 bytes, lane-interleaved 4x16 sub-blocks (zero shuffles on NEON/AVX2/Metal!)
// Size: 2 + 2 + 16 + 64 = 84 bytes / 256 weights = 2.625 bpw (same size as Q2_K!)
typedef struct {
    ggml_fp16_t d;                  // FP16 super-block scale (Samashti / Whole)
    ggml_fp16_t dmin;               // FP16 super-block Nikhilam base-offset scale
    uint8_t     scales[16];         // 16 x packed 4-bit (sc = lo4, mn = hi4) for 16x16 sub-blocks
    uint8_t     qs[QK_VEDIC / 4];   // 64 bytes: 4 chunks x 16B, bits [0..1],[2..3],[4..5],[6..7] = 4x16 lanes
} block_vq2_h;

// 3-bit Nikhilam Base-Offset Lane-Interleaved Block (v1.1):
//   16 sub-blocks of 16 weights: w[sb*16 + l] = (d * sc[sb]) * q - (dmin * mn[sb]), q in {0..7}
//   qs_lo[64]: low 2 bits (4 chunks x 16B); qs_hi[32]: high 1 bit (2 chunks x 16B, bits 0..7 = 8x16 lanes)
// Size: 2 + 2 + 16 + 64 + 32 = 116 bytes / 256 weights = 3.625 bpw
typedef struct {
    ggml_fp16_t d;                  // FP16 super-block scale
    ggml_fp16_t dmin;               // FP16 super-block Nikhilam base-offset scale
    uint8_t     scales[16];         // 16 x packed 4-bit (sc = lo4, mn = hi4) for 16x16 sub-blocks
    uint8_t     qs_lo[QK_VEDIC / 4];// 64 bytes: low 2 bits (lane-interleaved 4x16 sub-blocks/chunk)
    uint8_t     qs_hi[QK_VEDIC / 8];// 32 bytes: high 1 bit (lane-interleaved 8x16 sub-blocks/chunk)
} block_vq3_h;

// 1.58-bit Vinculum Ternary Block: w = d * t_i, t_i in {-1, 0, +1}, 5 trits/byte (3^5 = 243 < 256)
// Size: 4 + 52 = 56 bytes / 256 weights = 1.750 bpw
typedef struct {
    float   d;                      // FP32 super-block scale
    uint8_t qs[52];                 // 52 bytes: holds 260 trits (>= 256)
} block_vtq1_5_h;

// 2-bit Column-Strip Vinculum Block for Vilokanam Sparse W_down AXPY (64 weights in 1x16B SIMD load!)
// Size: 2 + 16 = 18 bytes / 64 weights = 2.250 bpw
#define QK_VQ2_S 64
typedef struct {
    ggml_fp16_t d;                  // FP16 strip scale
    uint8_t     qs[16];             // 16 bytes: 4x16 lane-interleaved 2-bit Vinculum codes {0..3}
} block_vq2_s_col;

// Overflow-Safe 16-Entry Int8 Activation LUT + Full 8-Bit Activation Block (Sankalana-Vyavakalanabhyam)
//   - lut[8][16]: 5-bit pre-scaled |a_i| <= 31 -> |+-a0 +-a1 +-a2 +-a3| <= 124 < 127 (0-mul LUT-GEMV)
//   - a8[32]:     7-bit signed int8 [-127, +127] for zero-gather SIMD dotprod/AVX2 streaming
// Size: 4 + 4 + 32 + 128 = 168 bytes / 32 activations
#define QK_VEDIC_LUT 32
typedef struct {
    float  s_x;                     // amax / 31.0f scale for overflow-safe 16-entry LUT
    float  s_x8;                    // amax / 127.0f scale for full-precision int8 streaming
    int8_t a8[32];                  // 32 x int8 [-127..+127] quantized activations
    int8_t lut[8][16];              // 8 groups of 4 activations x 16 signed 4-sums ([-124..+124])
} block_vedic_lut;

#ifdef __cplusplus
static_assert(sizeof(block_kv_nq4_h)    == 68,  "block_kv_nq4_h must be 68 bytes (4.25 bpw)");
static_assert(sizeof(block_kv_nq2_h)    == 36,  "block_kv_nq2_h must be 36 bytes (2.25 bpw)");
static_assert(sizeof(block_vq2_h)       == 84,  "block_vq2_h must be 84 bytes (2.625 bpw)");
static_assert(sizeof(block_vq3_h)       == 116, "block_vq3_h must be 116 bytes (3.625 bpw)");
static_assert(sizeof(block_vtq1_5_h)    == 56,  "block_vtq1_5_h must be 56 bytes (1.75 bpw)");
static_assert(sizeof(block_vq2_s_col)   == 18,  "block_vq2_s_col must be 18 bytes (2.25 bpw)");
static_assert(sizeof(block_vedic_lut)   == 168, "block_vedic_lut must be 168 bytes");
#else
_Static_assert(sizeof(block_kv_nq4_h)   == 68,  "block_kv_nq4_h must be 68 bytes (4.25 bpw)");
_Static_assert(sizeof(block_kv_nq2_h)   == 36,  "block_kv_nq2_h must be 36 bytes (2.25 bpw)");
_Static_assert(sizeof(block_vq2_h)      == 84,  "block_vq2_h must be 84 bytes (2.625 bpw)");
_Static_assert(sizeof(block_vq3_h)      == 116, "block_vq3_h must be 116 bytes (3.625 bpw)");
_Static_assert(sizeof(block_vtq1_5_h)   == 56,  "block_vtq1_5_h must be 56 bytes (1.75 bpw)");
_Static_assert(sizeof(block_vq2_s_col)  == 18,  "block_vq2_s_col must be 18 bytes (2.25 bpw)");
_Static_assert(sizeof(block_vedic_lut)  == 168, "block_vedic_lut must be 168 bytes");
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

// ---------------------------------------------------------------------------
// Stage 2A: Vinculum Sign-Plane Weight Quants & Overflow-Safe LUT API
// ---------------------------------------------------------------------------

GGML_API void quantize_row_vedic_lut_ref(const float * GGML_RESTRICT x, block_vedic_lut * GGML_RESTRICT y, int64_t k);
GGML_API void quantize_row_vedic_lut    (const float * GGML_RESTRICT x, void            * GGML_RESTRICT y, int64_t k);

GGML_API void   quantize_row_vq2_h_ref  (const float * GGML_RESTRICT x, block_vq2_h * GGML_RESTRICT y, int64_t k);
GGML_API void   quantize_row_vq2_h      (const float * GGML_RESTRICT x, void        * GGML_RESTRICT y, int64_t k);
GGML_API void   dequantize_row_vq2_h    (const block_vq2_h * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k);
GGML_API size_t quantize_vq2_h          (const float * GGML_RESTRICT src, void * GGML_RESTRICT dst, int64_t nrow, int64_t n_per_row, const float * quant_weights);
GGML_API void   ggml_vec_dot_vq2_h_vedic_lut(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);

GGML_API void   quantize_row_vq3_h_ref  (const float * GGML_RESTRICT x, block_vq3_h * GGML_RESTRICT y, int64_t k);
GGML_API void   quantize_row_vq3_h      (const float * GGML_RESTRICT x, void        * GGML_RESTRICT y, int64_t k);
GGML_API void   dequantize_row_vq3_h    (const block_vq3_h * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k);
GGML_API size_t quantize_vq3_h          (const float * GGML_RESTRICT src, void * GGML_RESTRICT dst, int64_t nrow, int64_t n_per_row, const float * quant_weights);
GGML_API void   ggml_vec_dot_vq3_h_vedic_lut(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);

GGML_API void   quantize_row_vtq1_5_h_ref(const float * GGML_RESTRICT x, block_vtq1_5_h * GGML_RESTRICT y, int64_t k);
GGML_API void   quantize_row_vtq1_5_h    (const float * GGML_RESTRICT x, void           * GGML_RESTRICT y, int64_t k);
GGML_API void   dequantize_row_vtq1_5_h  (const block_vtq1_5_h * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k);
GGML_API size_t quantize_vtq1_5_h        (const float * GGML_RESTRICT src, void * GGML_RESTRICT dst, int64_t nrow, int64_t n_per_row, const float * quant_weights);
GGML_API void   ggml_vec_dot_vtq1_5_h_f32 (int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);
GGML_API void   ggml_vec_dot_vtq1_5_h_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);

// Multi-row simultaneous CPU GEMV (4 rows of W sharing 1 L1 load of Q8_K activations)
GGML_API void   ggml_vedic_gemv_4rows(
        enum ggml_type          type,
        int                     n,
        float                 * GGML_RESTRICT dst4,
        const void            * GGML_RESTRICT vx0,
        size_t                  bx,
        const void            * GGML_RESTRICT vy);

// 4x4 Register-Blocked CPU GEMM Tile (4 rows of W unpacked ONCE across 4 Q8_K activation columns!)
GGML_API void   ggml_vedic_gemm_4x4(
        enum ggml_type          type,
        int                     n,
        float                 * GGML_RESTRICT dst00,
        size_t                  bdst_col,
        const void            * GGML_RESTRICT vx0,
        size_t                  bx,
        const void            * GGML_RESTRICT vy0,
        size_t                  by);

GGML_API void   quantize_row_vq2_s_ref  (const float * GGML_RESTRICT x, block_vq2_s_col * GGML_RESTRICT y, int64_t k);
GGML_API void   quantize_row_vq2_s      (const float * GGML_RESTRICT x, void            * GGML_RESTRICT y, int64_t k);
GGML_API void   dequantize_row_vq2_s    (const block_vq2_s_col * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k);
GGML_API size_t quantize_vq2_s          (const float * GGML_RESTRICT src, void * GGML_RESTRICT dst, int64_t nrow, int64_t n_per_row, const float * quant_weights);
GGML_API void   ggml_vec_dot_vq2_s_vedic_lut(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);

// Stage 2B: Multi-row SIMD LUT-GEMV (vqtbl1q_s8 / _mm256_shuffle_epi8) & Vilokanam Sparse Column AXPY
GGML_API void vedic_gemv_vq2_h_lut(
        int64_t                 ne00,
        int64_t                 ne01,
        const block_vq2_h     * GGML_RESTRICT W,
        const block_vedic_lut * GGML_RESTRICT x_lut,
        float                 * GGML_RESTRICT y);

GGML_API void vedic_gemv_vq3_h_lut(
        int64_t                 ne00,
        int64_t                 ne01,
        const block_vq3_h     * GGML_RESTRICT W,
        const block_vedic_lut * GGML_RESTRICT x_lut,
        float                 * GGML_RESTRICT y);

// Vilokanam Sparse Column-Strip AXPY: y[0..n_out-1] = sum_{|h[j]| >= tau} h[j] * W_col[j]
// Returns number of active columns executed (for telemetry / sparsity verification).
GGML_API int64_t vedic_sparse_axpy_vq2_s(
        int64_t                 n_out,
        int64_t                 n_in,
        const block_vq2_s_col * GGML_RESTRICT W_col,
        const float           * GGML_RESTRICT h,
        float                   tau,
        float                 * GGML_RESTRICT y,
        int64_t                 strip_start,
        int64_t                 strip_end);

// ---------------------------------------------------------------------------
// Stage 3A: Gunitasamuccayah ABFT Checksum & Higham Error-Bound API (vedic-abft.c)
// ---------------------------------------------------------------------------

enum vedic_abft_mode {
    VEDIC_ABFT_OFF     = 0,
    VEDIC_ABFT_DETECT  = 1, // Detect corrupted GEMM column(s) & report anomaly
    VEDIC_ABFT_CORRECT = 2, // Detect, localize (i*, j*) via row checksum, and repair in-flight!
};

typedef struct {
    int32_t n_bad_cols;       // number of columns exceeding Higham bound before repair
    int32_t repaired_row;     // localized row i* (-1 if not single-error repaired)
    int32_t repaired_col;     // localized col j* (-1 if not single-error repaired)
    bool    repaired_ok;      // true iff single-error repair restored residual below bound
    double  max_residual;     // max |c_hat[j] - c[j]| observed
    double  max_bound;        // Higham tolerance bound at worst column
} vedic_abft_result;

// Verify (and optionally repair in-flight) row-major GEMM C[M x N] = A[M x K] * B[K x N].
// dtype_eps: compute epsilon (FP32: 1e-6, FP16/BF16: 5e-3, Q4/VQ2: 2e-2).
GGML_API vedic_abft_result vedic_abft_verify_gemm_f32(
        int64_t              M,
        int64_t              N,
        int64_t              K,
        const float        * A,
        const float        * B,
        float              * C,
        double               dtype_eps,
        enum vedic_abft_mode mode);

// Verify (and optionally repair) GGML mul_mat layout:
//   W_T[N x K] (src0 rows), X[M x K] (src1 rows), C[M x N] (dst rows, C[m, n] = dot(W_T[n], X[m]))
GGML_API vedic_abft_result vedic_abft_verify_ggml_mul_mat_f32(
        int64_t              M,
        int64_t              N,
        int64_t              K,
        const float        * W_T,
        const float        * X,
        float              * C,
        double               dtype_eps,
        enum vedic_abft_mode mode);

// Deterministic single-bit SDC fault injector for testing: flips bit `bit_pos` (e.g. 23..29) at C[row*N + col].
GGML_API void vedic_abft_inject_sdc_f32(float * C, int64_t N, int64_t row, int64_t col, int bit_pos);

// ---------------------------------------------------------------------------
// Stage 3A: Bit-Exact Custom-Silicon Emulators (vedic-sim.c)
// ---------------------------------------------------------------------------

enum vedic_mac_mode {
    VEDIC_MAC_EXACT          = 0,
    VEDIC_MAC_LMUL_BF16      = 1, // Luo & Sun (2024) offset bit-add BF16 baseline
    VEDIC_MAC_LMUL_FP8       = 2, // Luo & Sun (2024) offset bit-add FP8 E4M3 baseline
    VEDIC_MAC_NIKHILAM2_BF16 = 3, // Two-Anchor Binary Nikhilam {1, 2} BF16 (0-mul)
    VEDIC_MAC_NIKHILAM2_FP8  = 4, // Two-Anchor Binary Nikhilam {1, 2} FP8 E4M3 (0-mul)
    VEDIC_MAC_NIKHILAM3_BF16 = 5, // Three-Anchor Binary Nikhilam {1, 1.5, 2} BF16 (0-mul)
    VEDIC_MAC_NIKHILAM3_FP8  = 6, // Three-Anchor Binary Nikhilam {1, 1.5, 2} FP8 E4M3 (0-mul)
};

enum vedic_rope_mode {
    VEDIC_ROPE_EXACT    = 0,
    VEDIC_ROPE_BHASKARA = 1, // 7th-century Bhaskara I rational cosine/sine
    VEDIC_ROPE_TRIPLE   = 2, // 16-anchor Pythagorean-Triple + exact-norm Weierstrass micro-rotation
};

enum vedic_sfu_mode {
    VEDIC_SFU_EXACT = 0,
    VEDIC_SFU_PADE  = 1, // Degree-(3,3) continued-fraction Pade approximant for exp/sigmoid/SiLU
};

// Scalar & vector custom-silicon multiply / dot-product emulators
GGML_API float vedic_sim_mul_f32(float a, float b, enum vedic_mac_mode mode);
GGML_API float vedic_sim_dot_f32(const float * a, const float * b, int64_t n, enum vedic_mac_mode mode);

// Exact-bit BF16 Three-Anchor Nikhilam product (bit-identical to tools/vedic-rtl-gen/vedic_nikhilam3_mac.sv!)
GGML_API float vedic_sim_nikhilam3_bf16_bits(uint16_t a_bf16, uint16_t b_bf16);
GGML_API uint16_t vedic_f32_to_bf16_rne(float x);

// Custom-silicon RoPE (cos, sin) emulators
GGML_API void vedic_sim_rope_sincos(float theta, enum vedic_rope_mode mode, float * cos_out, float * sin_out);

// Custom-silicon SFU emulators (exp, sigmoid, SiLU)
GGML_API float vedic_sim_exp_f32    (float x, enum vedic_sfu_mode mode);
GGML_API float vedic_sim_sigmoid_f32(float x, enum vedic_sfu_mode mode);
GGML_API float vedic_sim_silu_f32   (float x, enum vedic_sfu_mode mode);

// Global zero-overhead runtime config for Milestone 3 flags (--abft, --vedic-mac, --vedic-rope, --vedic-sfu)
typedef struct {
    enum vedic_abft_mode abft_mode;
    float                abft_inject_prob; // 0.0 = off; >0 = fault injection probability per eligible GEMM
    enum vedic_mac_mode  mac_mode;
    enum vedic_rope_mode rope_mode;
    enum vedic_sfu_mode  sfu_mode;
    uint64_t             abft_checks;      // telemetry counters
    uint64_t             abft_detections;
    uint64_t             abft_repairs;
} vedic_runtime_config;

GGML_API vedic_runtime_config * vedic_get_runtime_config(void);
GGML_API void                   vedic_reset_runtime_config(void);

#ifdef __cplusplus
}
#endif
