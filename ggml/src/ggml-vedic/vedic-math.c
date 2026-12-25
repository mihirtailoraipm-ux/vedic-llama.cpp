//
// vedic-math.c — Zero-Dependency Orthogonal Block-FWHT (Sankalana-Vyavakalanabhyam)
//
// Pure C11 implementation with scalar golden reference + ARM64 NEON & x86-64 AVX2 fast paths.
// Zero external dependencies; zero dynamic memory allocations.
//

#include "ggml-vedic.h"

#include <assert.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

#if defined(__ARM_NEON) && defined(__aarch64__)
#include <arm_neon.h>
#endif

#if defined(__AVX2__)
#include <immintrin.h>
#endif

// ---------------------------------------------------------------------------
// Deterministic SplitMix64 PRNG for Cross-Platform Rademacher Signs (+/- 1)
// ---------------------------------------------------------------------------

static inline uint64_t vedic_splitmix64_next(uint64_t * state) {
    uint64_t z = (*state += UINT64_C(0x9E3779B97F4A7C15));
    z = (z ^ (z >> 30)) * UINT64_C(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94D049BB133111EB);
    return z ^ (z >> 31);
}

static inline uint64_t vedic_mix_seed(uint64_t seed, int32_t layer_id, int32_t tag) {
    uint64_t s = seed;
    s ^= ((uint64_t)(uint32_t)layer_id + UINT64_C(0x517CC1B727220A95)) * UINT64_C(0x9E3779B97F4A7C15);
    s ^= ((uint64_t)(uint32_t)tag      + UINT64_C(0x2545F4914F6CDD1D)) * UINT64_C(0xBF58476D1CE4E5B9);
    return vedic_splitmix64_next(&s);
}

bool vedic_is_valid_block_size(int32_t block_size) {
    return block_size >= 2 &&
           block_size <= VEDIC_FWHT_MAX_BLOCK_SIZE &&
           ((block_size & (block_size - 1)) == 0);
}

int32_t vedic_select_block_size(int32_t dim) {
    if (dim <= 0) {
        return 0;
    }
    int32_t b = VEDIC_FWHT_DEFAULT_BLOCK_SIZE;
    while (b >= 2) {
        if ((dim % b) == 0) {
            return b;
        }
        b >>= 1;
    }
    return 1;
}

void vedic_rademacher_signs(
        uint64_t seed,
        int32_t  layer_id,
        int32_t  tag,
        int32_t  n,
        int8_t * signs_out) {
    if (n <= 0 || signs_out == NULL) {
        return;
    }
    uint64_t state = vedic_mix_seed(seed, layer_id, tag);
    int32_t i = 0;
    while (i < n) {
        uint64_t bits = vedic_splitmix64_next(&state);
        int32_t limit = (n - i < 64) ? (n - i) : 64;
        for (int32_t b = 0; b < limit; ++b) {
            signs_out[i + b] = ((bits >> b) & 1u) ? (int8_t)1 : (int8_t)-1;
        }
        i += limit;
    }
}

// ---------------------------------------------------------------------------
// Scalar Golden Reference FWHT (Exact Zero-Multiplier Butterfly + 1/sqrt(B))
// ---------------------------------------------------------------------------

void vedic_fwht_f32_block_scalar(float * x, int32_t block_size) {
    assert(x != NULL);
    assert(vedic_is_valid_block_size(block_size));

    for (int32_t h = 1; h < block_size; h <<= 1) {
        const int32_t step = h << 1;
        for (int32_t i = 0; i < block_size; i += step) {
            for (int32_t j = i; j < i + h; ++j) {
                const float u = x[j];
                const float v = x[j + h];
                x[j]     = u + v;
                x[j + h] = u - v;
            }
        }
    }

    const float inv_sqrt = 1.0f / sqrtf((float)block_size);
    for (int32_t i = 0; i < block_size; ++i) {
        x[i] *= inv_sqrt;
    }
}

// ---------------------------------------------------------------------------
// SIMD Accelerated FWHT Fast Paths (ARM64 NEON & x86-64 AVX2)
// ---------------------------------------------------------------------------

#if defined(__ARM_NEON) && defined(__aarch64__)
static void vedic_fwht_f32_block_neon(float * x, int32_t block_size) {
    assert(block_size >= 4 && vedic_is_valid_block_size(block_size));

    // Stages h = 1 and h = 2 fused inside 128-bit NEON registers
    for (int32_t i = 0; i < block_size; i += 4) {
        float32x4_t v = vld1q_f32(x + i);
        // h = 1: pairs (0,1) and (2,3) -> (v0+v1, v0-v1, v2+v3, v2-v3)
        float32x4_t even = vuzp1q_f32(v, v);       // [v0, v2, v0, v2]
        float32x4_t odd  = vuzp2q_f32(v, v);       // [v1, v3, v1, v3]
        float32x4_t s1   = vaddq_f32(even, odd);   // [v0+v1, v2+v3, ...]
        float32x4_t d1   = vsubq_f32(even, odd);   // [v0-v1, v2-v3, ...]
        // Interleave back to [v0+v1, v0-v1, v2+v3, v2-v3]
        float32x4_t r1   = vzip1q_f32(s1, d1);

        // h = 2: pairs (0,2) and (1,3)
        float32x2_t lo = vget_low_f32(r1);
        float32x2_t hi = vget_high_f32(r1);
        float32x4_t r2 = vcombine_f32(vadd_f32(lo, hi), vsub_f32(lo, hi));
        vst1q_f32(x + i, r2);
    }

    // Stages h >= 4: full 4-wide vector butterflies (zero shuffles!)
    for (int32_t h = 4; h < block_size; h <<= 1) {
        const int32_t step = h << 1;
        for (int32_t i = 0; i < block_size; i += step) {
            for (int32_t j = i; j < i + h; j += 4) {
                float32x4_t u = vld1q_f32(x + j);
                float32x4_t v = vld1q_f32(x + j + h);
                vst1q_f32(x + j,     vaddq_f32(u, v));
                vst1q_f32(x + j + h, vsubq_f32(u, v));
            }
        }
    }

    const float32x4_t vscale = vdupq_n_f32(1.0f / sqrtf((float)block_size));
    for (int32_t i = 0; i < block_size; i += 4) {
        vst1q_f32(x + i, vmulq_f32(vld1q_f32(x + i), vscale));
    }
}
#endif

#if defined(__AVX2__)
static void vedic_fwht_f32_block_avx2(float * x, int32_t block_size) {
    assert(block_size >= 8 && vedic_is_valid_block_size(block_size));

    // Stages h = 1, 2, 4 fused inside 256-bit YMM registers
    for (int32_t i = 0; i < block_size; i += 8) {
        __m256 v = _mm256_loadu_ps(x + i);

        // h = 1: swap adjacent elements within each pair
        __m256 shuf1 = _mm256_permute_ps(v, 0xB1); // [v1, v0, v3, v2, v5, v4, v7, v6]
        __m256 sum1  = _mm256_add_ps(v, shuf1);
        __m256 dif1  = _mm256_sub_ps(shuf1, v);    // for odd lanes: v0-v1, v2-v3, ...
        __m256 r1    = _mm256_blend_ps(sum1, dif1, 0xAA);

        // h = 2: swap 2-element halves inside each 128-bit lane
        __m256 shuf2 = _mm256_permute_ps(r1, 0x4E); // [2,3,0,1 | 6,7,4,5]
        __m256 sum2  = _mm256_add_ps(r1, shuf2);
        __m256 dif2  = _mm256_sub_ps(shuf2, r1);
        __m256 r2    = _mm256_blend_ps(sum2, dif2, 0xCC);

        // h = 4: swap 128-bit lanes
        __m128 lo = _mm256_castps256_ps128(r2);
        __m128 hi = _mm256_extractf128_ps(r2, 1);
        __m256 r4 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_add_ps(lo, hi)),
                                         _mm_sub_ps(lo, hi), 1);
        _mm256_storeu_ps(x + i, r4);
    }

    // Stages h >= 8: full 8-wide vector butterflies
    for (int32_t h = 8; h < block_size; h <<= 1) {
        const int32_t step = h << 1;
        for (int32_t i = 0; i < block_size; i += step) {
            for (int32_t j = i; j < i + h; j += 8) {
                __m256 u = _mm256_loadu_ps(x + j);
                __m256 v = _mm256_loadu_ps(x + j + h);
                _mm256_storeu_ps(x + j,     _mm256_add_ps(u, v));
                _mm256_storeu_ps(x + j + h, _mm256_sub_ps(u, v));
            }
        }
    }

    const __m256 vscale = _mm256_set1_ps(1.0f / sqrtf((float)block_size));
    for (int32_t i = 0; i < block_size; i += 8) {
        _mm256_storeu_ps(x + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), vscale));
    }
}
#endif

void vedic_fwht_f32_block(float * x, int32_t block_size) {
#if defined(__AVX2__)
    if (block_size >= 8) {
        vedic_fwht_f32_block_avx2(x, block_size);
        return;
    }
#elif defined(__ARM_NEON) && defined(__aarch64__)
    if (block_size >= 4) {
        vedic_fwht_f32_block_neon(x, block_size);
        return;
    }
#endif
    vedic_fwht_f32_block_scalar(x, block_size);
}

// ---------------------------------------------------------------------------
// Block-Diagonal Randomized Hadamard Application
// ---------------------------------------------------------------------------

static inline void vedic_apply_signs_f32(float * x, const int8_t * signs, int32_t n) {
    for (int32_t i = 0; i < n; ++i) {
        if (signs[i] < 0) {
            x[i] = -x[i];
        }
    }
}

void vedic_hadamard_apply_f32(
        float        * x,
        int32_t        n,
        int32_t        block_size,
        const int8_t * signs,
        bool           inverse) {
    assert(x != NULL);
    assert(n > 0);
    if (block_size == 1) {
        if (signs != NULL) {
            vedic_apply_signs_f32(x, signs, n);
        }
        return;
    }
    assert(vedic_is_valid_block_size(block_size));
    assert((n % block_size) == 0);

    if (!inverse && signs != NULL) {
        vedic_apply_signs_f32(x, signs, n);
    }

    for (int32_t off = 0; off < n; off += block_size) {
        vedic_fwht_f32_block(x + off, block_size);
    }

    if (inverse && signs != NULL) {
        vedic_apply_signs_f32(x, signs, n);
    }
}

void vedic_hadamard_apply_seeded_f32(
        float  * x,
        int32_t  n,
        int32_t  block_size,
        uint64_t seed,
        int32_t  layer_id,
        int32_t  tag,
        bool     inverse) {
    assert(x != NULL);
    assert(n > 0);
    if (seed == 0) {
        vedic_hadamard_apply_f32(x, n, block_size, NULL, inverse);
        return;
    }

    // Zero heap allocation: stream signs block-by-block on stack
    int8_t block_signs[VEDIC_FWHT_MAX_BLOCK_SIZE];
    assert(block_size <= VEDIC_FWHT_MAX_BLOCK_SIZE);
    assert((n % block_size) == 0);

    uint64_t state = vedic_mix_seed(seed, layer_id, tag);
    for (int32_t off = 0; off < n; off += block_size) {
        int32_t i = 0;
        while (i < block_size) {
            uint64_t bits = vedic_splitmix64_next(&state);
            int32_t limit = (block_size - i < 64) ? (block_size - i) : 64;
            for (int32_t b = 0; b < limit; ++b) {
                block_signs[i + b] = ((bits >> b) & 1u) ? (int8_t)1 : (int8_t)-1;
            }
            i += limit;
        }
        vedic_hadamard_apply_f32(x + off, block_size, block_size, block_signs, inverse);
    }
}
