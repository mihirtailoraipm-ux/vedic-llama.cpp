//
// vedic-kernels-cpu.c — Universal Cross-Architecture CPU SIMD Kernels (Compiled Inside ggml-cpu)
//
// Universal ISA coverage:
//   - ARM64: ARMv8.6 I8MM (SMMLA 2x2 tiles), ARMv8.2 DOTPROD (4-row SDOT), ARMv8.0 pure NEON (vmull_s8 + vqtbl1q_s8 0-mul LUT)
//   - x86-64: AVX-512 VNNI / AVX-VNNI (_mm256_dpbusd_epi32), AVX2 + FMA (256-bit 4-row), SSSE3 (128-bit + _mm_shuffle_epi8 0-mul LUT)
//   - Portable C99: RISC-V, WebAssembly, PowerPC, s390x, LoongArch
//

#include "ggml-vedic.h"
#include "ggml-quants.h"
#include "ggml-impl.h"
#include "simd-mappings.h"

#include <assert.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__ARM_NEON) && defined(__aarch64__)
#include <arm_neon.h>
#endif

#if defined(__AVX2__) || defined(__SSSE3__) || defined(__SSE2__) || (defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86)))
#include <immintrin.h>
#if !defined(__SSSE3__) && defined(_MSC_VER) && (defined(__AVX__) || defined(__AVX2__) || defined(GGML_SSE42))
#define __SSSE3__ 1
#endif
#endif

#if defined(__AVX2__)
#if defined(__FMA__) || (defined(_MSC_VER) && defined(__AVX2__))
#define VEDIC_MM256_FMADD_PS(a, b, c) _mm256_fmadd_ps((a), (b), (c))
#define VEDIC_MM256_FMSUB_PS(a, b, c) _mm256_fmsub_ps((a), (b), (c))
#else
#define VEDIC_MM256_FMADD_PS(a, b, c) _mm256_add_ps(_mm256_mul_ps((a), (b)), (c))
#define VEDIC_MM256_FMSUB_PS(a, b, c) _mm256_sub_ps(_mm256_mul_ps((a), (b)), (c))
#endif

static inline float vedic_hsum_f32x8(__m256 v) {
    __m128 r = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    r = _mm_add_ss(r, _mm_movehdup_ps(r));
    return _mm_cvtss_f32(r);
}

static inline int32_t vedic_hsum_i32x8(__m256i v) {
    __m128i r = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    r = _mm_add_epi32(r, _mm_srli_si128(r, 8));
    r = _mm_add_epi32(r, _mm_srli_si128(r, 4));
    return _mm_cvtsi128_si32(r);
}
#endif

#if defined(__SSSE3__)
static inline int32_t vedic_hsum_i32x4(__m128i r) {
    r = _mm_add_epi32(r, _mm_srli_si128(r, 8));
    r = _mm_add_epi32(r, _mm_srli_si128(r, 4));
    return _mm_cvtsi128_si32(r);
}
#endif

// ---------------------------------------------------------------------------
// Milestone 1: Factored Nikhilam KV Cache Dot Products (KV_NQ4_H & KV_NQ2_H)
// ---------------------------------------------------------------------------

void ggml_vec_dot_kv_nq4_h_f32(
        int           n,
        float       * GGML_RESTRICT s,
        size_t        bs,
        const void  * GGML_RESTRICT vx,
        size_t        bx,
        const void  * GGML_RESTRICT vy,
        size_t        by,
        int           nrc) {
    assert(n % QK_KV_NQ4_H == 0);
    const int nb = n / QK_KV_NQ4_H;

    for (int r = 0; r < nrc; ++r) {
        const block_kv_nq4_h * x = (const block_kv_nq4_h *)((const char *)vx + (size_t)r * bx);
        const float          * y = (const float *)         ((const char *)vy + (size_t)r * by);

#if defined(__ARM_NEON) && defined(__aarch64__)
        float32x4_t acc_total = vdupq_n_f32(0.0f);
        const uint8x16_t m0f = vdupq_n_u8(0x0F);
        const int16x8_t  v8  = vdupq_n_s16(8);

        for (int ib = 0; ib < nb; ++ib) {
            const float d    = GGML_CPU_FP16_TO_FP32(x[ib].d);
            const float base = GGML_CPU_FP16_TO_FP32(x[ib].base);
            const float * yb = y + ib * QK_KV_NQ4_H;
            const uint8_t * qs = x[ib].qs;

            float32x4_t vsum_y  = vdupq_n_f32(0.0f);
            float32x4_t vsum_dy = vdupq_n_f32(0.0f);

            for (int i = 0; i < QK_KV_NQ4_H / 2; i += 16) {
                const uint8x16_t qb = vld1q_u8(qs + i);
                const uint8x16_t lo = vandq_u8(qb, m0f);
                const uint8x16_t hi = vshrq_n_u8(qb, 4);
                // Interleave lo/hi nibbles into sequential order [e0, e1, e2, e3, ...]
                const uint8x16_t p0 = vzip1q_u8(lo, hi); // elements 0..15
                const uint8x16_t p1 = vzip2q_u8(lo, hi); // elements 16..31

                const int16x8_t s0 = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(p0))), v8);
                const int16x8_t s1 = vsubq_s16(vreinterpretq_s16_u16(vmovl_high_u8(p0)),          v8);
                const int16x8_t s2 = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(p1))), v8);
                const int16x8_t s3 = vsubq_s16(vreinterpretq_s16_u16(vmovl_high_u8(p1)),          v8);

                const float * yptr = yb + 2 * i;
                const float32x4_t y0 = vld1q_f32(yptr +  0), y1 = vld1q_f32(yptr +  4);
                const float32x4_t y2 = vld1q_f32(yptr +  8), y3 = vld1q_f32(yptr + 12);
                const float32x4_t y4 = vld1q_f32(yptr + 16), y5 = vld1q_f32(yptr + 20);
                const float32x4_t y6 = vld1q_f32(yptr + 24), y7 = vld1q_f32(yptr + 28);

                vsum_y = vaddq_f32(vsum_y, vaddq_f32(vaddq_f32(y0, y1), vaddq_f32(y2, y3)));
                vsum_y = vaddq_f32(vsum_y, vaddq_f32(vaddq_f32(y4, y5), vaddq_f32(y6, y7)));

                vsum_dy = vfmaq_f32(vsum_dy, vcvtq_f32_s32(vmovl_s16(vget_low_s16(s0))), y0);
                vsum_dy = vfmaq_f32(vsum_dy, vcvtq_f32_s32(vmovl_high_s16(s0)),          y1);
                vsum_dy = vfmaq_f32(vsum_dy, vcvtq_f32_s32(vmovl_s16(vget_low_s16(s1))), y2);
                vsum_dy = vfmaq_f32(vsum_dy, vcvtq_f32_s32(vmovl_high_s16(s1)),          y3);
                vsum_dy = vfmaq_f32(vsum_dy, vcvtq_f32_s32(vmovl_s16(vget_low_s16(s2))), y4);
                vsum_dy = vfmaq_f32(vsum_dy, vcvtq_f32_s32(vmovl_high_s16(s2)),          y5);
                vsum_dy = vfmaq_f32(vsum_dy, vcvtq_f32_s32(vmovl_s16(vget_low_s16(s3))), y6);
                vsum_dy = vfmaq_f32(vsum_dy, vcvtq_f32_s32(vmovl_high_s16(s3)),          y7);
            }
            acc_total = vfmaq_n_f32(acc_total, vsum_y,  base);
            acc_total = vfmaq_n_f32(acc_total, vsum_dy, d);
        }
        *(float *)((char *)s + (size_t)r * bs) = vaddvq_f32(acc_total);
#elif defined(__AVX2__)
        __m256 acc_total = _mm256_setzero_ps();
        const __m128i m0f = _mm_set1_epi8(0x0F);
        const __m256  v8  = _mm256_set1_ps(8.0f);

        for (int ib = 0; ib < nb; ++ib) {
            const float d    = GGML_CPU_FP16_TO_FP32(x[ib].d);
            const float base = GGML_CPU_FP16_TO_FP32(x[ib].base);
            const float * yb = y + ib * QK_KV_NQ4_H;
            const uint8_t * qs = x[ib].qs;

            __m256 vsum_y  = _mm256_setzero_ps();
            __m256 vsum_dy = _mm256_setzero_ps();

            for (int i = 0; i < QK_KV_NQ4_H / 2; i += 16) {
                const __m128i qb = _mm_loadu_si128((const __m128i *)(qs + i));
                const __m128i lo = _mm_and_si128(qb, m0f);
                const __m128i hi = _mm_and_si128(_mm_srli_epi16(qb, 4), m0f);
                const __m128i p0 = _mm_unpacklo_epi8(lo, hi); // 16 bytes -> elements 0..15
                const __m128i p1 = _mm_unpackhi_epi8(lo, hi); // 16 bytes -> elements 16..31

                const __m256 dq0 = _mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(p0)), v8);
                const __m256 dq1 = _mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(p0, 8))), v8);
                const __m256 dq2 = _mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(p1)), v8);
                const __m256 dq3 = _mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(p1, 8))), v8);

                const __m256 y0 = _mm256_loadu_ps(yb + 2 * i +  0);
                const __m256 y1 = _mm256_loadu_ps(yb + 2 * i +  8);
                const __m256 y2 = _mm256_loadu_ps(yb + 2 * i + 16);
                const __m256 y3 = _mm256_loadu_ps(yb + 2 * i + 24);

                vsum_y  = _mm256_add_ps(vsum_y, _mm256_add_ps(_mm256_add_ps(y0, y1), _mm256_add_ps(y2, y3)));
                vsum_dy = VEDIC_MM256_FMADD_PS(dq0, y0, vsum_dy);
                vsum_dy = VEDIC_MM256_FMADD_PS(dq1, y1, vsum_dy);
                vsum_dy = VEDIC_MM256_FMADD_PS(dq2, y2, vsum_dy);
                vsum_dy = VEDIC_MM256_FMADD_PS(dq3, y3, vsum_dy);
            }
            acc_total = VEDIC_MM256_FMADD_PS(_mm256_set1_ps(base), vsum_y,  acc_total);
            acc_total = VEDIC_MM256_FMADD_PS(_mm256_set1_ps(d),    vsum_dy, acc_total);
        }
        *(float *)((char *)s + (size_t)r * bs) = vedic_hsum_f32x8(acc_total);
#else
        float sumf = 0.0f;
        for (int ib = 0; ib < nb; ++ib) {
            const float d    = GGML_CPU_FP16_TO_FP32(x[ib].d);
            const float base = GGML_CPU_FP16_TO_FP32(x[ib].base);
            const float * yb = y + ib * QK_KV_NQ4_H;
            const uint8_t * qs = x[ib].qs;
            float sum_y  = 0.0f;
            float sum_dy = 0.0f;
            for (int i = 0; i < QK_KV_NQ4_H / 2; ++i) {
                const uint8_t byte = qs[i];
                const float d0 = (float)((int)(byte & 0x0F) - 8);
                const float d1 = (float)((int)(byte >> 4)   - 8);
                const float y0 = yb[2 * i + 0];
                const float y1 = yb[2 * i + 1];
                sum_y  += y0 + y1;
                sum_dy += d0 * y0 + d1 * y1;
            }
            sumf += base * sum_y + d * sum_dy;
        }
        *(float *)((char *)s + (size_t)r * bs) = sumf;
#endif
    }
}

void ggml_vec_dot_kv_nq2_h_f32(
        int           n,
        float       * GGML_RESTRICT s,
        size_t        bs,
        const void  * GGML_RESTRICT vx,
        size_t        bx,
        const void  * GGML_RESTRICT vy,
        size_t        by,
        int           nrc) {
    assert(n % QK_KV_NQ2_H == 0);
    const int nb = n / QK_KV_NQ2_H;

    for (int r = 0; r < nrc; ++r) {
        const block_kv_nq2_h * x = (const block_kv_nq2_h *)((const char *)vx + (size_t)r * bx);
        const float          * y = (const float *)         ((const char *)vy + (size_t)r * by);

#if defined(__ARM_NEON) && defined(__aarch64__)
        float32x4_t acc_total = vdupq_n_f32(0.0f);
        const float32x4_t v2 = vdupq_n_f32(2.0f);
        const float32x4_t v3 = vdupq_n_f32(3.0f);

        for (int ib = 0; ib < nb; ++ib) {
            const float d    = GGML_CPU_FP16_TO_FP32(x[ib].d);
            const float base = GGML_CPU_FP16_TO_FP32(x[ib].base);
            const float * yb = y + ib * QK_KV_NQ2_H;
            const uint8_t * qs = x[ib].qs;

            float32x4_t vsum_y  = vdupq_n_f32(0.0f);
            float32x4_t vsum_dy = vdupq_n_f32(0.0f);

            for (int i = 0; i < QK_KV_NQ2_H / 4; ++i) {
                const uint8_t byte = qs[i];
                const int32_t qv[4] = {
                    (int32_t)((byte >> 0) & 0x03),
                    (int32_t)((byte >> 2) & 0x03),
                    (int32_t)((byte >> 4) & 0x03),
                    (int32_t)((byte >> 6) & 0x03)
                };
                const float32x4_t dq = vsubq_f32(vmulq_f32(vcvtq_f32_s32(vld1q_s32(qv)), v2), v3);
                const float32x4_t yv = vld1q_f32(yb + 4 * i);
                vsum_y  = vaddq_f32(vsum_y, yv);
                vsum_dy = vfmaq_f32(vsum_dy, dq, yv);
            }
            acc_total = vfmaq_n_f32(acc_total, vsum_y,  base);
            acc_total = vfmaq_n_f32(acc_total, vsum_dy, d);
        }
        *(float *)((char *)s + (size_t)r * bs) = vaddvq_f32(acc_total);
#elif defined(__AVX2__)
        __m256 acc_total = _mm256_setzero_ps();
        const __m256 v2 = _mm256_set1_ps(2.0f);
        const __m256 v3 = _mm256_set1_ps(3.0f);

        for (int ib = 0; ib < nb; ++ib) {
            const float d    = GGML_CPU_FP16_TO_FP32(x[ib].d);
            const float base = GGML_CPU_FP16_TO_FP32(x[ib].base);
            const float * yb = y + ib * QK_KV_NQ2_H;
            const uint8_t * qs = x[ib].qs;

            __m256 vsum_y  = _mm256_setzero_ps();
            __m256 vsum_dy = _mm256_setzero_ps();

            for (int i = 0; i < QK_KV_NQ2_H / 4; i += 2) {
                const uint8_t b0 = qs[i + 0];
                const uint8_t b1 = qs[i + 1];
                const __m256i qi = _mm256_setr_epi32(
                    (int)((b0 >> 0) & 0x03), (int)((b0 >> 2) & 0x03),
                    (int)((b0 >> 4) & 0x03), (int)((b0 >> 6) & 0x03),
                    (int)((b1 >> 0) & 0x03), (int)((b1 >> 2) & 0x03),
                    (int)((b1 >> 4) & 0x03), (int)((b1 >> 6) & 0x03));
                const __m256 dq = VEDIC_MM256_FMSUB_PS(_mm256_cvtepi32_ps(qi), v2, v3);
                const __m256 yv = _mm256_loadu_ps(yb + 4 * i);
                vsum_y  = _mm256_add_ps(vsum_y, yv);
                vsum_dy = VEDIC_MM256_FMADD_PS(dq, yv, vsum_dy);
            }
            acc_total = VEDIC_MM256_FMADD_PS(_mm256_set1_ps(base), vsum_y,  acc_total);
            acc_total = VEDIC_MM256_FMADD_PS(_mm256_set1_ps(d),    vsum_dy, acc_total);
        }
        *(float *)((char *)s + (size_t)r * bs) = vedic_hsum_f32x8(acc_total);
#else
        float sumf = 0.0f;
        for (int ib = 0; ib < nb; ++ib) {
            const float d    = GGML_CPU_FP16_TO_FP32(x[ib].d);
            const float base = GGML_CPU_FP16_TO_FP32(x[ib].base);
            const float * yb = y + ib * QK_KV_NQ2_H;
            const uint8_t * qs = x[ib].qs;
            float sum_y  = 0.0f;
            float sum_dy = 0.0f;
            for (int i = 0; i < QK_KV_NQ2_H / 4; ++i) {
                const uint8_t byte = qs[i];
                const float d0 = (float)(2 * (int)((byte >> 0) & 0x03) - 3);
                const float d1 = (float)(2 * (int)((byte >> 2) & 0x03) - 3);
                const float d2 = (float)(2 * (int)((byte >> 4) & 0x03) - 3);
                const float d3 = (float)(2 * (int)((byte >> 6) & 0x03) - 3);
                const float y0 = yb[4 * i + 0];
                const float y1 = yb[4 * i + 1];
                const float y2 = yb[4 * i + 2];
                const float y3 = yb[4 * i + 3];
                sum_y  += (y0 + y1) + (y2 + y3);
                sum_dy += (d0 * y0 + d1 * y1) + (d2 * y2 + d3 * y3);
            }
            sumf += base * sum_y + d * sum_dy;
        }
        *(float *)((char *)s + (size_t)r * bs) = sumf;
#endif
    }
}

// ---------------------------------------------------------------------------
// Universal Helpers for VQ2_H, VQ3_H, and VTQ1_5_H
// ---------------------------------------------------------------------------

#if defined(__ARM_NEON) && defined(__aarch64__)
static inline int32x4_t vedic_neon_min_dot16(uint8x16_t mn8, int16x8_t bs_lo, int16x8_t bs_hi) {
    const int16x8_t mn_lo = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(mn8)));
    const int16x8_t mn_hi = vreinterpretq_s16_u16(vmovl_high_u8(mn8));
    int32x4_t min_v = vmlal_s16(vmull_s16(vget_low_s16(mn_lo),  vget_low_s16(bs_lo)),
                                          vget_high_s16(mn_lo), vget_high_s16(bs_lo));
    min_v = vmlal_s16(min_v, vget_low_s16(mn_hi),  vget_low_s16(bs_hi));
    min_v = vmlal_s16(min_v, vget_high_s16(mn_hi), vget_high_s16(bs_hi));
    return min_v;
}

#if !defined(__ARM_FEATURE_DOTPROD)
// ARMv8.0 pure NEON int8 x int8 -> int32x4_t dot helper (Raspberry Pi 4 / budget ARM64)
static inline int32x4_t vedic_neon_sdot_fallback(int8x16_t w, int8x16_t y) {
    int16x8_t p = vmull_s8(vget_low_s8(w), vget_low_s8(y));
    p = vmlal_high_s8(p, w, y);
    return vpaddlq_s16(p);
}
#define VEDIC_NEON_DOT16(w, y) vedic_neon_sdot_fallback((w), (y))
#define VEDIC_NEON_ACC_DOT16(acc, w, y) vaddq_s32((acc), vedic_neon_sdot_fallback((w), (y)))
#else
#define VEDIC_NEON_DOT16(w, y) vdotq_s32(vdupq_n_s32(0), (w), (y))
#define VEDIC_NEON_ACC_DOT16(acc, w, y) vdotq_s32((acc), (w), (y))
#endif

#if defined(__ARM_FEATURE_MATMUL_INT8)
static inline int32x4_t vedic_neon_smmla_16b(int32x4_t acc, int8x16_t x0, int8x16_t x1, int8x16_t y0, int8x16_t y1) {
    const int8x16_t l0 = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(x0), vreinterpretq_s64_s8(x1)));
    const int8x16_t l1 = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(x0), vreinterpretq_s64_s8(x1)));
    const int8x16_t r0 = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(y0), vreinterpretq_s64_s8(y1)));
    const int8x16_t r1 = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(y0), vreinterpretq_s64_s8(y1)));
    return vmmlaq_s32(vmmlaq_s32(acc, l0, r0), l1, r1);
}
#endif
#endif

#if defined(__AVX2__)
// Broadcasts 16-bit sub-block scale sc[sb0] across low 128-bit lane (8 x int16) and sc[sb1] across high 128-bit lane (8 x int16)
static inline __m256i vedic_avx2_pair_scales16(const uint8_t * scales, int sb0, int sb1) {
    const int16_t s0 = (int16_t)(scales[sb0] & 0x0Fu);
    const int16_t s1 = (int16_t)(scales[sb1] & 0x0Fu);
    return _mm256_set_m128i(_mm_set1_epi16(s1), _mm_set1_epi16(s0));
}

static inline int32_t vedic_avx2_dot_u8_s8_scaled(__m256i u_lo_hi, __m256i y_lo_hi, __m256i sc_lo_hi, __m256i * acc32) {
#if defined(__AVXVNNI__) || (defined(__AVX512VNNI__) && defined(__AVX512VL__))
    (void)sc_lo_hi;
    // Scale u in u8 first? On VNNI, _mm256_maddubs_epi16 + _mm256_madd_epi16 fuses scale multiplication AND pairwise reduction in 2 ops!
#endif
    const __m256i p16 = _mm256_maddubs_epi16(u_lo_hi, y_lo_hi);
    *acc32 = _mm256_add_epi32(*acc32, _mm256_madd_epi16(p16, sc_lo_hi));
    return 0;
}
#endif

// ---------------------------------------------------------------------------
// VQ2_H (84B / 256 = 2.625 bpw) — Universal Multi-ISA Dot Product
// ---------------------------------------------------------------------------

void ggml_vec_dot_vq2_h_vedic_lut(
        int          n,
        float      * GGML_RESTRICT s,
        size_t       bs,
        const void * GGML_RESTRICT vx,
        size_t       bx,
        const void * GGML_RESTRICT vy,
        size_t       by,
        int          nrc) {
    assert(n % QK_VEDIC == 0);
    const int nb = n / QK_VEDIC;

#if defined(__ARM_NEON) && defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8)
    if (nrc == 2) {
        const block_vq2_h * GGML_RESTRICT vx0 = (const block_vq2_h *)vx;
        const block_vq2_h * GGML_RESTRICT vx1 = (const block_vq2_h *)((const uint8_t *)vx + bx);
        const block_q8_K  * GGML_RESTRICT vy0 = (const block_q8_K  *)vy;
        const block_q8_K  * GGML_RESTRICT vy1 = (const block_q8_K  *)((const uint8_t *)vy + by);

        const uint8x16_t m3  = vdupq_n_u8(0x03);
        const uint8x16_t m0f = vdupq_n_u8(0x0F);
        float32x4_t sumv0 = vdupq_n_f32(0.0f);

        for (int ib = 0; ib < nb; ++ib) {
            const float dx0  = GGML_CPU_FP16_TO_FP32(vx0[ib].d);
            const float dmx0 = GGML_CPU_FP16_TO_FP32(vx0[ib].dmin);
            const float dx1  = GGML_CPU_FP16_TO_FP32(vx1[ib].d);
            const float dmx1 = GGML_CPU_FP16_TO_FP32(vx1[ib].dmin);
            const float dy0  = vy0[ib].d;
            const float dy1  = vy1[ib].d;

            const uint8x16_t sr0 = vld1q_u8(vx0[ib].scales);
            const uint8x16_t sr1 = vld1q_u8(vx1[ib].scales);
            const uint8x16_t sc0 = vandq_u8(sr0, m0f);
            const uint8x16_t sc1 = vandq_u8(sr1, m0f);
            const uint8x16_t mn0 = vshrq_n_u8(sr0, 4);
            const uint8x16_t mn1 = vshrq_n_u8(sr1, 4);

            const int16x8_t bs0_lo = vld1q_s16(vy0[ib].bsums + 0), bs0_hi = vld1q_s16(vy0[ib].bsums + 8);
            const int16x8_t bs1_lo = vld1q_s16(vy1[ib].bsums + 0), bs1_hi = vld1q_s16(vy1[ib].bsums + 8);
            const int32_t m00 = vaddvq_s32(vedic_neon_min_dot16(mn0, bs0_lo, bs0_hi));
            const int32_t m01 = vaddvq_s32(vedic_neon_min_dot16(mn0, bs1_lo, bs1_hi));
            const int32_t m10 = vaddvq_s32(vedic_neon_min_dot16(mn1, bs0_lo, bs0_hi));
            const int32_t m11 = vaddvq_s32(vedic_neon_min_dot16(mn1, bs1_lo, bs1_hi));
            const int32_t min_arr[4] = { m00, m01, m10, m11 };

            // Pre-scale q * sc in uint8 (max 3 * 15 = 45 <= 127 -> exact signed int8 for SMMLA!)
            int32x4_t acc_i32 = vdupq_n_s32(0);
            for (int c = 0; c < 4; ++c) {
                const uint8x16_t qx0 = vld1q_u8(vx0[ib].qs + c * 16);
                const uint8x16_t qx1 = vld1q_u8(vx1[ib].qs + c * 16);

                const uint8x16_t u0_0 = vandq_u8(qx0, m3);
                const uint8x16_t u0_1 = vandq_u8(vshrq_n_u8(qx0, 2), m3);
                const uint8x16_t u0_2 = vandq_u8(vshrq_n_u8(qx0, 4), m3);
                const uint8x16_t u0_3 = vshrq_n_u8(qx0, 6);

                const uint8x16_t u1_0 = vandq_u8(qx1, m3);
                const uint8x16_t u1_1 = vandq_u8(vshrq_n_u8(qx1, 2), m3);
                const uint8x16_t u1_2 = vandq_u8(vshrq_n_u8(qx1, 4), m3);
                const uint8x16_t u1_3 = vshrq_n_u8(qx1, 6);

                #define VEDIC_SMMLA_VQ2_PAIR(U0, U1, LANE)                                                       \
                    do {                                                                                         \
                        const int8x16_t  w0 = vreinterpretq_s8_u8(vmulq_u8((U0), vdupq_laneq_u8(sc0, (LANE))));  \
                        const int8x16_t  w1 = vreinterpretq_s8_u8(vmulq_u8((U1), vdupq_laneq_u8(sc1, (LANE))));  \
                        const int8x16_t  y0 = vld1q_s8(vy0[ib].qs + (LANE) * 16);                                \
                        const int8x16_t  y1 = vld1q_s8(vy1[ib].qs + (LANE) * 16);                                \
                        acc_i32 = vedic_neon_smmla_16b(acc_i32, w0, w1, y0, y1);                                 \
                    } while (0)

                switch (c) {
                    case 0:
                        VEDIC_SMMLA_VQ2_PAIR(u0_0, u1_0,  0); VEDIC_SMMLA_VQ2_PAIR(u0_1, u1_1,  1);
                        VEDIC_SMMLA_VQ2_PAIR(u0_2, u1_2,  2); VEDIC_SMMLA_VQ2_PAIR(u0_3, u1_3,  3);
                        break;
                    case 1:
                        VEDIC_SMMLA_VQ2_PAIR(u0_0, u1_0,  4); VEDIC_SMMLA_VQ2_PAIR(u0_1, u1_1,  5);
                        VEDIC_SMMLA_VQ2_PAIR(u0_2, u1_2,  6); VEDIC_SMMLA_VQ2_PAIR(u0_3, u1_3,  7);
                        break;
                    case 2:
                        VEDIC_SMMLA_VQ2_PAIR(u0_0, u1_0,  8); VEDIC_SMMLA_VQ2_PAIR(u0_1, u1_1,  9);
                        VEDIC_SMMLA_VQ2_PAIR(u0_2, u1_2, 10); VEDIC_SMMLA_VQ2_PAIR(u0_3, u1_3, 11);
                        break;
                    default:
                        VEDIC_SMMLA_VQ2_PAIR(u0_0, u1_0, 12); VEDIC_SMMLA_VQ2_PAIR(u0_1, u1_1, 13);
                        VEDIC_SMMLA_VQ2_PAIR(u0_2, u1_2, 14); VEDIC_SMMLA_VQ2_PAIR(u0_3, u1_3, 15);
                        break;
                }
                #undef VEDIC_SMMLA_VQ2_PAIR
            }

            const float d_arr[4]  = { dx0  * dy0, dx0  * dy1, dx1  * dy0, dx1  * dy1 };
            const float dm_arr[4] = { dmx0 * dy0, dmx0 * dy1, dmx1 * dy0, dmx1 * dy1 };
            sumv0 = vfmaq_f32(sumv0, vcvtq_f32_s32(acc_i32),            vld1q_f32(d_arr));
            sumv0 = vfmsq_f32(sumv0, vcvtq_f32_s32(vld1q_s32(min_arr)), vld1q_f32(dm_arr));
        }

        const float32x4_t sumv1 = vextq_f32(sumv0, sumv0, 2);
        const float32x4_t sumv2 = vzip1q_f32(sumv0, sumv1);
        vst1_f32(s,      vget_low_f32(sumv2));
        vst1_f32(s + bs, vget_high_f32(sumv2));
        return;
    }
#endif

#if defined(__ARM_NEON) && defined(__aarch64__)
    const uint8x16_t m3  = vdupq_n_u8(0x03);
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
#elif defined(__AVX2__)
    const __m256i m3_256 = _mm256_set1_epi8(0x03);
    const __m128i m0f_128 = _mm_set1_epi8(0x0F);
#elif defined(__SSSE3__)
    const __m128i m3_128  = _mm_set1_epi8(0x03);
    const __m128i m0f_128 = _mm_set1_epi8(0x0F);
    const __m128i ones16  = _mm_set1_epi16(1);
#endif

    for (int r = 0; r < nrc; ++r) {
        const block_vq2_h * x = (const block_vq2_h *)((const char *)vx + (size_t)r * bx);
        const block_q8_K  * y = (const block_q8_K  *)((const char *)vy + (size_t)r * by);

#if defined(__ARM_NEON) && defined(__aarch64__)
        float32x4_t accf = vdupq_n_f32(0.0f);

        for (int ib = 0; ib < nb; ++ib) {
            const float yd   = y[ib].d;
            const float d    = yd * GGML_CPU_FP16_TO_FP32(x[ib].d);
            const float dmin = yd * GGML_CPU_FP16_TO_FP32(x[ib].dmin);

            const uint8x16_t sc_raw = vld1q_u8(x[ib].scales);
            const uint8x16_t sc8    = vandq_u8(sc_raw, m0f);
            const uint8x16_t mn8    = vshrq_n_u8(sc_raw, 4);

            const int32x4_t min_v = vedic_neon_min_dot16(
                mn8, vld1q_s16(y[ib].bsums + 0), vld1q_s16(y[ib].bsums + 8));

            const int8_t * yqs = y[ib].qs;
            int32x4_t sum_sc_v0 = vdupq_n_s32(0);
            int32x4_t sum_sc_v1 = vdupq_n_s32(0);

            #define VEDIC_VQ2_CHUNK_1R(C)                                                                                        \
                do {                                                                                                             \
                    const uint8x16_t qc = vld1q_u8(x[ib].qs + (C) * 16);                                                         \
                    const int8x16_t  w0 = vreinterpretq_s8_u8(vmulq_u8(vandq_u8(qc, m3),               vdupq_laneq_u8(sc8, (C) * 4 + 0))); \
                    const int8x16_t  w1 = vreinterpretq_s8_u8(vmulq_u8(vandq_u8(vshrq_n_u8(qc, 2), m3), vdupq_laneq_u8(sc8, (C) * 4 + 1))); \
                    const int8x16_t  w2 = vreinterpretq_s8_u8(vmulq_u8(vandq_u8(vshrq_n_u8(qc, 4), m3), vdupq_laneq_u8(sc8, (C) * 4 + 2))); \
                    const int8x16_t  w3 = vreinterpretq_s8_u8(vmulq_u8(vshrq_n_u8(qc, 6),               vdupq_laneq_u8(sc8, (C) * 4 + 3))); \
                    sum_sc_v0 = VEDIC_NEON_ACC_DOT16(sum_sc_v0, w0, vld1q_s8(yqs + (C) * 64 +  0));                              \
                    sum_sc_v1 = VEDIC_NEON_ACC_DOT16(sum_sc_v1, w1, vld1q_s8(yqs + (C) * 64 + 16));                              \
                    sum_sc_v0 = VEDIC_NEON_ACC_DOT16(sum_sc_v0, w2, vld1q_s8(yqs + (C) * 64 + 32));                              \
                    sum_sc_v1 = VEDIC_NEON_ACC_DOT16(sum_sc_v1, w3, vld1q_s8(yqs + (C) * 64 + 48));                              \
                } while (0)

            VEDIC_VQ2_CHUNK_1R(0);
            VEDIC_VQ2_CHUNK_1R(1);
            VEDIC_VQ2_CHUNK_1R(2);
            VEDIC_VQ2_CHUNK_1R(3);
            #undef VEDIC_VQ2_CHUNK_1R

            accf = vfmaq_n_f32(accf, vcvtq_f32_s32(vaddq_s32(sum_sc_v0, sum_sc_v1)), d);
            accf = vfmsq_n_f32(accf, vcvtq_f32_s32(min_v),    dmin);
        }
        *(float *)((char *)s + (size_t)r * bs) = vaddvq_f32(accf);
#elif defined(__AVX2__)
        __m256 accf = _mm256_setzero_ps();

        for (int ib = 0; ib < nb; ++ib) {
            const float yd   = y[ib].d;
            const float d    = yd * GGML_CPU_FP16_TO_FP32(x[ib].d);
            const float dmin = yd * GGML_CPU_FP16_TO_FP32(x[ib].dmin);

            const __m128i sc_raw = _mm_loadu_si128((const __m128i *)x[ib].scales);
            const __m128i mn8    = _mm_and_si128(_mm_srli_epi16(sc_raw, 4), m0f_128);
            const __m256i min_p  = _mm256_madd_epi16(_mm256_cvtepu8_epi16(mn8),
                                                     _mm256_loadu_si256((const __m256i *)y[ib].bsums));

            __m256i sumi = _mm256_setzero_si256();
            for (int j = 0; j < 2; ++j) {
                const __m256i q2bits = _mm256_loadu_si256((const __m256i *)(x[ib].qs + j * 32));
                const int8_t * q8 = y[ib].qs + j * 128;

                const __m256i y0 = _mm256_set_m128i(_mm_loadu_si128((const __m128i *)(q8 +  64)), _mm_loadu_si128((const __m128i *)(q8 +  0)));
                const __m256i y1 = _mm256_set_m128i(_mm_loadu_si128((const __m128i *)(q8 +  80)), _mm_loadu_si128((const __m128i *)(q8 + 16)));
                const __m256i y2 = _mm256_set_m128i(_mm_loadu_si128((const __m128i *)(q8 +  96)), _mm_loadu_si128((const __m128i *)(q8 + 32)));
                const __m256i y3 = _mm256_set_m128i(_mm_loadu_si128((const __m128i *)(q8 + 112)), _mm_loadu_si128((const __m128i *)(q8 + 48)));

                const __m256i w0 = _mm256_and_si256(q2bits, m3_256);
                const __m256i w1 = _mm256_and_si256(_mm256_srli_epi16(q2bits, 2), m3_256);
                const __m256i w2 = _mm256_and_si256(_mm256_srli_epi16(q2bits, 4), m3_256);
                const __m256i w3 = _mm256_and_si256(_mm256_srli_epi16(q2bits, 6), m3_256);

                vedic_avx2_dot_u8_s8_scaled(w0, y0, vedic_avx2_pair_scales16(x[ib].scales, 8 * j + 0, 8 * j + 4), &sumi);
                vedic_avx2_dot_u8_s8_scaled(w1, y1, vedic_avx2_pair_scales16(x[ib].scales, 8 * j + 1, 8 * j + 5), &sumi);
                vedic_avx2_dot_u8_s8_scaled(w2, y2, vedic_avx2_pair_scales16(x[ib].scales, 8 * j + 2, 8 * j + 6), &sumi);
                vedic_avx2_dot_u8_s8_scaled(w3, y3, vedic_avx2_pair_scales16(x[ib].scales, 8 * j + 3, 8 * j + 7), &sumi);
            }

            accf = VEDIC_MM256_FMADD_PS(_mm256_set1_ps(d),     _mm256_cvtepi32_ps(sumi),  accf);
            accf = VEDIC_MM256_FMADD_PS(_mm256_set1_ps(-dmin), _mm256_cvtepi32_ps(min_p), accf);
        }
        *(float *)((char *)s + (size_t)r * bs) = vedic_hsum_f32x8(accf);
#elif defined(__SSSE3__)
        float sumf = 0.0f;
        for (int ib = 0; ib < nb; ++ib) {
            const float d    = GGML_CPU_FP16_TO_FP32(x[ib].d);
            const float dmin = GGML_CPU_FP16_TO_FP32(x[ib].dmin);
            const __m128i sc_raw = _mm_loadu_si128((const __m128i *)x[ib].scales);
            const __m128i mn8    = _mm_and_si128(_mm_srli_epi16(sc_raw, 4), m0f_128);
            const __m128i z0     = _mm_setzero_si128();
            const __m128i mn_lo  = _mm_unpacklo_epi8(mn8, z0);
            const __m128i mn_hi  = _mm_unpackhi_epi8(mn8, z0);
            const __m128i min_v  = _mm_add_epi32(
                _mm_madd_epi16(mn_lo, _mm_loadu_si128((const __m128i *)(y[ib].bsums + 0))),
                _mm_madd_epi16(mn_hi, _mm_loadu_si128((const __m128i *)(y[ib].bsums + 8))));

            int32_t sum_sc = 0;
            for (int c = 0; c < 4; ++c) {
                const __m128i q = _mm_loadu_si128((const __m128i *)(x[ib].qs + c * 16));
                const __m128i wv[4] = {
                    _mm_and_si128(q, m3_128),
                    _mm_and_si128(_mm_srli_epi16(q, 2), m3_128),
                    _mm_and_si128(_mm_srli_epi16(q, 4), m3_128),
                    _mm_and_si128(_mm_srli_epi16(q, 6), m3_128),
                };
                for (int k = 0; k < 4; ++k) {
                    const int sb = c * 4 + k;
                    const __m128i yv = _mm_loadu_si128((const __m128i *)(y[ib].qs + sb * 16));
                    const __m128i p  = _mm_madd_epi16(_mm_maddubs_epi16(wv[k], yv), ones16);
                    sum_sc += (int32_t)(x[ib].scales[sb] & 0x0Fu) * vedic_hsum_i32x4(p);
                }
            }
            sumf += y[ib].d * (d * (float)sum_sc - dmin * (float)vedic_hsum_i32x4(min_v));
        }
        *(float *)((char *)s + (size_t)r * bs) = sumf;
#else
        float sumf = 0.0f;
        for (int ib = 0; ib < nb; ++ib) {
            const float d    = GGML_CPU_FP16_TO_FP32(x[ib].d);
            const float dmin = GGML_CPU_FP16_TO_FP32(x[ib].dmin);
            int32_t sum_sc = 0;
            int32_t sum_mn = 0;
            for (int sb = 0; sb < 16; ++sb) {
                const uint8_t * qptr = x[ib].qs + (sb >> 2) * 16;
                const int sh = (sb & 3) * 2;
                int32_t acc = 0;
                for (int lane = 0; lane < 16; ++lane) {
                    acc += (int)((qptr[lane] >> sh) & 3u) * (int32_t)y[ib].qs[sb * 16 + lane];
                }
                const uint8_t sb_byte = x[ib].scales[sb];
                sum_sc += (int32_t)(sb_byte & 0x0Fu) * acc;
                sum_mn += (int32_t)(sb_byte >> 4)    * (int32_t)y[ib].bsums[sb];
            }
            sumf += y[ib].d * (d * (float)sum_sc - dmin * (float)sum_mn);
        }
        *(float *)((char *)s + (size_t)r * bs) = sumf;
#endif
    }
}

// ---------------------------------------------------------------------------
// VQ3_H (116B / 256 = 3.625 bpw) — Universal Multi-ISA Dot Product
// ---------------------------------------------------------------------------

void ggml_vec_dot_vq3_h_vedic_lut(
        int          n,
        float      * GGML_RESTRICT s,
        size_t       bs,
        const void * GGML_RESTRICT vx,
        size_t       bx,
        const void * GGML_RESTRICT vy,
        size_t       by,
        int          nrc) {
    assert(n % QK_VEDIC == 0);
    const int nb = n / QK_VEDIC;

#if defined(__ARM_NEON) && defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8)
    if (nrc == 2) {
        const block_vq3_h * GGML_RESTRICT vx0 = (const block_vq3_h *)vx;
        const block_vq3_h * GGML_RESTRICT vx1 = (const block_vq3_h *)((const uint8_t *)vx + bx);
        const block_q8_K  * GGML_RESTRICT vy0 = (const block_q8_K  *)vy;
        const block_q8_K  * GGML_RESTRICT vy1 = (const block_q8_K  *)((const uint8_t *)vy + by);

        const uint8x16_t m3  = vdupq_n_u8(0x03);
        const uint8x16_t m4  = vdupq_n_u8(0x04);
        const uint8x16_t m0f = vdupq_n_u8(0x0F);
        float32x4_t sumv0 = vdupq_n_f32(0.0f);

        for (int ib = 0; ib < nb; ++ib) {
            const float dx0  = GGML_CPU_FP16_TO_FP32(vx0[ib].d);
            const float dmx0 = GGML_CPU_FP16_TO_FP32(vx0[ib].dmin);
            const float dx1  = GGML_CPU_FP16_TO_FP32(vx1[ib].d);
            const float dmx1 = GGML_CPU_FP16_TO_FP32(vx1[ib].dmin);
            const float dy0  = vy0[ib].d;
            const float dy1  = vy1[ib].d;

            const uint8x16_t sr0 = vld1q_u8(vx0[ib].scales);
            const uint8x16_t sr1 = vld1q_u8(vx1[ib].scales);
            const uint8x16_t sc0 = vandq_u8(sr0, m0f);
            const uint8x16_t sc1 = vandq_u8(sr1, m0f);
            const uint8x16_t mn0 = vshrq_n_u8(sr0, 4);
            const uint8x16_t mn1 = vshrq_n_u8(sr1, 4);

            const int16x8_t bs0_lo = vld1q_s16(vy0[ib].bsums + 0), bs0_hi = vld1q_s16(vy0[ib].bsums + 8);
            const int16x8_t bs1_lo = vld1q_s16(vy1[ib].bsums + 0), bs1_hi = vld1q_s16(vy1[ib].bsums + 8);
            const int32_t min_arr[4] = {
                vaddvq_s32(vedic_neon_min_dot16(mn0, bs0_lo, bs0_hi)),
                vaddvq_s32(vedic_neon_min_dot16(mn0, bs1_lo, bs1_hi)),
                vaddvq_s32(vedic_neon_min_dot16(mn1, bs0_lo, bs0_hi)),
                vaddvq_s32(vedic_neon_min_dot16(mn1, bs1_lo, bs1_hi))
            };

            const uint8x16_t x0_h[4] = {
                vld1q_u8(vx0[ib].qs_hi + 0), vshrq_n_u8(vld1q_u8(vx0[ib].qs_hi + 0), 4),
                vld1q_u8(vx0[ib].qs_hi + 16), vshrq_n_u8(vld1q_u8(vx0[ib].qs_hi + 16), 4)
            };
            const uint8x16_t x1_h[4] = {
                vld1q_u8(vx1[ib].qs_hi + 0), vshrq_n_u8(vld1q_u8(vx1[ib].qs_hi + 0), 4),
                vld1q_u8(vx1[ib].qs_hi + 16), vshrq_n_u8(vld1q_u8(vx1[ib].qs_hi + 16), 4)
            };

            // Pre-scale q * sc in uint8 (max 7 * 15 = 105 <= 127 -> exact signed int8 for SMMLA!)
            int32x4_t acc_i32 = vdupq_n_s32(0);
            for (int c = 0; c < 4; ++c) {
                const uint8x16_t qlo0 = vld1q_u8(vx0[ib].qs_lo + c * 16);
                const uint8x16_t qlo1 = vld1q_u8(vx1[ib].qs_lo + c * 16);
                const uint8x16_t qhi0 = x0_h[c];
                const uint8x16_t qhi1 = x1_h[c];

                const uint8x16_t u0_0 = vorrq_u8(vandq_u8(qlo0, m3),                vandq_u8(vshlq_n_u8(qhi0, 2), m4));
                const uint8x16_t u0_1 = vorrq_u8(vandq_u8(vshrq_n_u8(qlo0, 2), m3), vandq_u8(vshlq_n_u8(qhi0, 1), m4));
                const uint8x16_t u0_2 = vorrq_u8(vandq_u8(vshrq_n_u8(qlo0, 4), m3), vandq_u8(qhi0, m4));
                const uint8x16_t u0_3 = vorrq_u8(vshrq_n_u8(qlo0, 6),               vandq_u8(vshrq_n_u8(qhi0, 1), m4));

                const uint8x16_t u1_0 = vorrq_u8(vandq_u8(qlo1, m3),                vandq_u8(vshlq_n_u8(qhi1, 2), m4));
                const uint8x16_t u1_1 = vorrq_u8(vandq_u8(vshrq_n_u8(qlo1, 2), m3), vandq_u8(vshlq_n_u8(qhi1, 1), m4));
                const uint8x16_t u1_2 = vorrq_u8(vandq_u8(vshrq_n_u8(qlo1, 4), m3), vandq_u8(qhi1, m4));
                const uint8x16_t u1_3 = vorrq_u8(vshrq_n_u8(qlo1, 6),               vandq_u8(vshrq_n_u8(qhi1, 1), m4));

                #define VEDIC_SMMLA_VQ3_PAIR(U0, U1, LANE)                                                       \
                    do {                                                                                         \
                        const int8x16_t w0 = vreinterpretq_s8_u8(vmulq_u8((U0), vdupq_laneq_u8(sc0, (LANE))));   \
                        const int8x16_t w1 = vreinterpretq_s8_u8(vmulq_u8((U1), vdupq_laneq_u8(sc1, (LANE))));   \
                        const int8x16_t y0 = vld1q_s8(vy0[ib].qs + (LANE) * 16);                                 \
                        const int8x16_t y1 = vld1q_s8(vy1[ib].qs + (LANE) * 16);                                 \
                        acc_i32 = vedic_neon_smmla_16b(acc_i32, w0, w1, y0, y1);                                 \
                    } while (0)

                switch (c) {
                    case 0:
                        VEDIC_SMMLA_VQ3_PAIR(u0_0, u1_0,  0); VEDIC_SMMLA_VQ3_PAIR(u0_1, u1_1,  1);
                        VEDIC_SMMLA_VQ3_PAIR(u0_2, u1_2,  2); VEDIC_SMMLA_VQ3_PAIR(u0_3, u1_3,  3);
                        break;
                    case 1:
                        VEDIC_SMMLA_VQ3_PAIR(u0_0, u1_0,  4); VEDIC_SMMLA_VQ3_PAIR(u0_1, u1_1,  5);
                        VEDIC_SMMLA_VQ3_PAIR(u0_2, u1_2,  6); VEDIC_SMMLA_VQ3_PAIR(u0_3, u1_3,  7);
                        break;
                    case 2:
                        VEDIC_SMMLA_VQ3_PAIR(u0_0, u1_0,  8); VEDIC_SMMLA_VQ3_PAIR(u0_1, u1_1,  9);
                        VEDIC_SMMLA_VQ3_PAIR(u0_2, u1_2, 10); VEDIC_SMMLA_VQ3_PAIR(u0_3, u1_3, 11);
                        break;
                    default:
                        VEDIC_SMMLA_VQ3_PAIR(u0_0, u1_0, 12); VEDIC_SMMLA_VQ3_PAIR(u0_1, u1_1, 13);
                        VEDIC_SMMLA_VQ3_PAIR(u0_2, u1_2, 14); VEDIC_SMMLA_VQ3_PAIR(u0_3, u1_3, 15);
                        break;
                }
                #undef VEDIC_SMMLA_VQ3_PAIR
            }

            const float d_arr[4]  = { dx0  * dy0, dx0  * dy1, dx1  * dy0, dx1  * dy1 };
            const float dm_arr[4] = { dmx0 * dy0, dmx0 * dy1, dmx1 * dy0, dmx1 * dy1 };
            sumv0 = vfmaq_f32(sumv0, vcvtq_f32_s32(acc_i32),            vld1q_f32(d_arr));
            sumv0 = vfmsq_f32(sumv0, vcvtq_f32_s32(vld1q_s32(min_arr)), vld1q_f32(dm_arr));
        }

        const float32x4_t sumv1 = vextq_f32(sumv0, sumv0, 2);
        const float32x4_t sumv2 = vzip1q_f32(sumv0, sumv1);
        vst1_f32(s,      vget_low_f32(sumv2));
        vst1_f32(s + bs, vget_high_f32(sumv2));
        return;
    }
#endif

#if defined(__ARM_NEON) && defined(__aarch64__)
    const uint8x16_t m3  = vdupq_n_u8(0x03);
    const uint8x16_t m4  = vdupq_n_u8(0x04);
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
#elif defined(__AVX2__)
    const __m256i m3_256  = _mm256_set1_epi8(0x03);
    const __m256i m4_256  = _mm256_set1_epi8(0x04);
    const __m128i m0f_128 = _mm_set1_epi8(0x0F);
#elif defined(__SSSE3__)
    const __m128i m3_128  = _mm_set1_epi8(0x03);
    const __m128i m4_128  = _mm_set1_epi8(0x04);
    const __m128i m0f_128 = _mm_set1_epi8(0x0F);
    const __m128i ones16  = _mm_set1_epi16(1);
#endif

    for (int r = 0; r < nrc; ++r) {
        const block_vq3_h * x = (const block_vq3_h *)((const char *)vx + (size_t)r * bx);
        const block_q8_K  * y = (const block_q8_K  *)((const char *)vy + (size_t)r * by);

#if defined(__ARM_NEON) && defined(__aarch64__)
        float32x4_t accf = vdupq_n_f32(0.0f);

        for (int ib = 0; ib < nb; ++ib) {
            const float yd   = y[ib].d;
            const float d    = yd * GGML_CPU_FP16_TO_FP32(x[ib].d);
            const float dmin = yd * GGML_CPU_FP16_TO_FP32(x[ib].dmin);

            const uint8x16_t sc_raw = vld1q_u8(x[ib].scales);
            const uint8x16_t sc8    = vandq_u8(sc_raw, m0f);
            const uint8x16_t mn8    = vshrq_n_u8(sc_raw, 4);

            const int32x4_t min_v = vedic_neon_min_dot16(
                mn8, vld1q_s16(y[ib].bsums + 0), vld1q_s16(y[ib].bsums + 8));

            const uint8x16_t qhi0 = vld1q_u8(x[ib].qs_hi +  0);
            const uint8x16_t qhi1 = vshrq_n_u8(qhi0, 4);
            const uint8x16_t qhi2 = vld1q_u8(x[ib].qs_hi + 16);
            const uint8x16_t qhi3 = vshrq_n_u8(qhi2, 4);

            const int8_t * yqs = y[ib].qs;
            int32x4_t sum_sc_v0 = vdupq_n_s32(0);
            int32x4_t sum_sc_v1 = vdupq_n_s32(0);

            #define VEDIC_VQ3_CHUNK_1R(C, QHI)                                                                                  \
                do {                                                                                                            \
                    const uint8x16_t qlo = vld1q_u8(x[ib].qs_lo + (C) * 16);                                                    \
                    const uint8x16_t u0  = vorrq_u8(vandq_u8(qlo, m3),                vandq_u8(vshlq_n_u8((QHI), 2), m4));       \
                    const uint8x16_t u1  = vorrq_u8(vandq_u8(vshrq_n_u8(qlo, 2), m3), vandq_u8(vshlq_n_u8((QHI), 1), m4));       \
                    const uint8x16_t u2  = vorrq_u8(vandq_u8(vshrq_n_u8(qlo, 4), m3), vandq_u8((QHI), m4));                      \
                    const uint8x16_t u3  = vorrq_u8(vshrq_n_u8(qlo, 6),               vandq_u8(vshrq_n_u8((QHI), 1), m4));       \
                    sum_sc_v0 = VEDIC_NEON_ACC_DOT16(sum_sc_v0, vreinterpretq_s8_u8(vmulq_u8(u0, vdupq_laneq_u8(sc8, (C) * 4 + 0))), vld1q_s8(yqs + (C) * 64 +  0)); \
                    sum_sc_v1 = VEDIC_NEON_ACC_DOT16(sum_sc_v1, vreinterpretq_s8_u8(vmulq_u8(u1, vdupq_laneq_u8(sc8, (C) * 4 + 1))), vld1q_s8(yqs + (C) * 64 + 16)); \
                    sum_sc_v0 = VEDIC_NEON_ACC_DOT16(sum_sc_v0, vreinterpretq_s8_u8(vmulq_u8(u2, vdupq_laneq_u8(sc8, (C) * 4 + 2))), vld1q_s8(yqs + (C) * 64 + 32)); \
                    sum_sc_v1 = VEDIC_NEON_ACC_DOT16(sum_sc_v1, vreinterpretq_s8_u8(vmulq_u8(u3, vdupq_laneq_u8(sc8, (C) * 4 + 3))), vld1q_s8(yqs + (C) * 64 + 48)); \
                } while (0)

            VEDIC_VQ3_CHUNK_1R(0, qhi0);
            VEDIC_VQ3_CHUNK_1R(1, qhi1);
            VEDIC_VQ3_CHUNK_1R(2, qhi2);
            VEDIC_VQ3_CHUNK_1R(3, qhi3);
            #undef VEDIC_VQ3_CHUNK_1R

            accf = vfmaq_n_f32(accf, vcvtq_f32_s32(vaddq_s32(sum_sc_v0, sum_sc_v1)), d);
            accf = vfmsq_n_f32(accf, vcvtq_f32_s32(min_v),    dmin);
        }
        *(float *)((char *)s + (size_t)r * bs) = vaddvq_f32(accf);
#elif defined(__AVX2__)
        __m256 accf = _mm256_setzero_ps();

        for (int ib = 0; ib < nb; ++ib) {
            const float yd   = y[ib].d;
            const float d    = yd * GGML_CPU_FP16_TO_FP32(x[ib].d);
            const float dmin = yd * GGML_CPU_FP16_TO_FP32(x[ib].dmin);

            const __m128i sc_raw = _mm_loadu_si128((const __m128i *)x[ib].scales);
            const __m128i mn8    = _mm_and_si128(_mm_srli_epi16(sc_raw, 4), m0f_128);
            const __m256i min_p  = _mm256_madd_epi16(_mm256_cvtepu8_epi16(mn8),
                                                     _mm256_loadu_si256((const __m256i *)y[ib].bsums));

            __m256i sumi = _mm256_setzero_si256();
            for (int j = 0; j < 2; ++j) {
                const __m256i qlo = _mm256_loadu_si256((const __m256i *)(x[ib].qs_lo + j * 32));
                const __m128i qh128 = _mm_loadu_si128((const __m128i *)(x[ib].qs_hi + j * 16));
                // Low 128-bit lane uses bits 0..3 of qh128; high 128-bit lane uses bits 4..7 of qh128
                const __m256i qhi = _mm256_set_m128i(_mm_srli_epi16(qh128, 4), qh128);

                const int8_t * q8 = y[ib].qs + j * 128;
                const __m256i y0 = _mm256_set_m128i(_mm_loadu_si128((const __m128i *)(q8 +  64)), _mm_loadu_si128((const __m128i *)(q8 +  0)));
                const __m256i y1 = _mm256_set_m128i(_mm_loadu_si128((const __m128i *)(q8 +  80)), _mm_loadu_si128((const __m128i *)(q8 + 16)));
                const __m256i y2 = _mm256_set_m128i(_mm_loadu_si128((const __m128i *)(q8 +  96)), _mm_loadu_si128((const __m128i *)(q8 + 32)));
                const __m256i y3 = _mm256_set_m128i(_mm_loadu_si128((const __m128i *)(q8 + 112)), _mm_loadu_si128((const __m128i *)(q8 + 48)));

                const __m256i w0 = _mm256_or_si256(_mm256_and_si256(qlo, m3_256),                        _mm256_and_si256(_mm256_slli_epi16(qhi, 2), m4_256));
                const __m256i w1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(qlo, 2), m3_256),  _mm256_and_si256(_mm256_slli_epi16(qhi, 1), m4_256));
                const __m256i w2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(qlo, 4), m3_256),  _mm256_and_si256(qhi, m4_256));
                const __m256i w3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(qlo, 6), m3_256),  _mm256_and_si256(_mm256_srli_epi16(qhi, 1), m4_256));

                vedic_avx2_dot_u8_s8_scaled(w0, y0, vedic_avx2_pair_scales16(x[ib].scales, 8 * j + 0, 8 * j + 4), &sumi);
                vedic_avx2_dot_u8_s8_scaled(w1, y1, vedic_avx2_pair_scales16(x[ib].scales, 8 * j + 1, 8 * j + 5), &sumi);
                vedic_avx2_dot_u8_s8_scaled(w2, y2, vedic_avx2_pair_scales16(x[ib].scales, 8 * j + 2, 8 * j + 6), &sumi);
                vedic_avx2_dot_u8_s8_scaled(w3, y3, vedic_avx2_pair_scales16(x[ib].scales, 8 * j + 3, 8 * j + 7), &sumi);
            }

            accf = VEDIC_MM256_FMADD_PS(_mm256_set1_ps(d),     _mm256_cvtepi32_ps(sumi),  accf);
            accf = VEDIC_MM256_FMADD_PS(_mm256_set1_ps(-dmin), _mm256_cvtepi32_ps(min_p), accf);
        }
        *(float *)((char *)s + (size_t)r * bs) = vedic_hsum_f32x8(accf);
#elif defined(__SSSE3__)
        float sumf = 0.0f;
        for (int ib = 0; ib < nb; ++ib) {
            const float d    = GGML_CPU_FP16_TO_FP32(x[ib].d);
            const float dmin = GGML_CPU_FP16_TO_FP32(x[ib].dmin);
            const __m128i sc_raw = _mm_loadu_si128((const __m128i *)x[ib].scales);
            const __m128i mn8    = _mm_and_si128(_mm_srli_epi16(sc_raw, 4), m0f_128);
            const __m128i z0     = _mm_setzero_si128();
            const __m128i min_v  = _mm_add_epi32(
                _mm_madd_epi16(_mm_unpacklo_epi8(mn8, z0), _mm_loadu_si128((const __m128i *)(y[ib].bsums + 0))),
                _mm_madd_epi16(_mm_unpackhi_epi8(mn8, z0), _mm_loadu_si128((const __m128i *)(y[ib].bsums + 8))));

            const __m128i qh0 = _mm_loadu_si128((const __m128i *)(x[ib].qs_hi + 0));
            const __m128i qh2 = _mm_loadu_si128((const __m128i *)(x[ib].qs_hi + 16));
            const __m128i qhv[4] = { qh0, _mm_srli_epi16(qh0, 4), qh2, _mm_srli_epi16(qh2, 4) };

            int32_t sum_sc = 0;
            for (int c = 0; c < 4; ++c) {
                const __m128i qlo = _mm_loadu_si128((const __m128i *)(x[ib].qs_lo + c * 16));
                const __m128i qhi = qhv[c];
                const __m128i wv[4] = {
                    _mm_or_si128(_mm_and_si128(qlo, m3_128),                       _mm_and_si128(_mm_slli_epi16(qhi, 2), m4_128)),
                    _mm_or_si128(_mm_and_si128(_mm_srli_epi16(qlo, 2), m3_128),    _mm_and_si128(_mm_slli_epi16(qhi, 1), m4_128)),
                    _mm_or_si128(_mm_and_si128(_mm_srli_epi16(qlo, 4), m3_128),    _mm_and_si128(qhi, m4_128)),
                    _mm_or_si128(_mm_and_si128(_mm_srli_epi16(qlo, 6), m3_128),    _mm_and_si128(_mm_srli_epi16(qhi, 1), m4_128)),
                };
                for (int k = 0; k < 4; ++k) {
                    const int sb = c * 4 + k;
                    const __m128i yv = _mm_loadu_si128((const __m128i *)(y[ib].qs + sb * 16));
                    const __m128i p  = _mm_madd_epi16(_mm_maddubs_epi16(wv[k], yv), ones16);
                    sum_sc += (int32_t)(x[ib].scales[sb] & 0x0Fu) * vedic_hsum_i32x4(p);
                }
            }
            sumf += y[ib].d * (d * (float)sum_sc - dmin * (float)vedic_hsum_i32x4(min_v));
        }
        *(float *)((char *)s + (size_t)r * bs) = sumf;
#else
        float sumf = 0.0f;
        for (int ib = 0; ib < nb; ++ib) {
            const float d    = GGML_CPU_FP16_TO_FP32(x[ib].d);
            const float dmin = GGML_CPU_FP16_TO_FP32(x[ib].dmin);
            int32_t sum_sc = 0;
            int32_t sum_mn = 0;
            for (int sb = 0; sb < 16; ++sb) {
                const uint8_t * qlo = x[ib].qs_lo + (sb >> 2) * 16;
                const int sh  = (sb & 3) * 2;
                const uint8_t * qhi = x[ib].qs_hi + (sb >> 3) * 16;
                const int bit = sb & 7;
                int32_t acc = 0;
                for (int lane = 0; lane < 16; ++lane) {
                    const int q = (int)((qlo[lane] >> sh) & 3u) | ((int)((qhi[lane] >> bit) & 1u) << 2);
                    acc += q * (int32_t)y[ib].qs[sb * 16 + lane];
                }
                const uint8_t sb_byte = x[ib].scales[sb];
                sum_sc += (int32_t)(sb_byte & 0x0Fu) * acc;
                sum_mn += (int32_t)(sb_byte >> 4)    * (int32_t)y[ib].bsums[sb];
            }
            sumf += y[ib].d * (d * (float)sum_sc - dmin * (float)sum_mn);
        }
        *(float *)((char *)s + (size_t)r * bs) = sumf;
#endif
    }
}

// ---------------------------------------------------------------------------
// VTQ1_5_H (56B / 256 = 1.750 bpw) — Thread-Safe Compile-Time LUT + SIMD Q8_K
//   Nikhilam Identity: t_i in {-1, 0, +1} => u_i = t_i + 1 in {0, 1, 2} (unsigned & signed int8!)
//   dot(t, y) = dot(u, y) - sum(y.bsums[0..15])
// ---------------------------------------------------------------------------

// Decode 1 base-3 byte (0..242; >=243 maps to 121 = all zeros => u_i = 1) into 5 bytes in {0,1,2} packed in uint64_t
static inline uint64_t vedic_trit5_u64_entry(uint8_t raw) {
    // Lazy thread-safe read-only LUT built via static const table of 256 uint64_t entries
    #define T5(C) ( \
        (uint64_t)(((C)        ) % 3)        | \
        ((uint64_t)(((C) /   3 ) % 3) <<  8) | \
        ((uint64_t)(((C) /   9 ) % 3) << 16) | \
        ((uint64_t)(((C) /  27 ) % 3) << 24) | \
        ((uint64_t)(((C) /  81 ) % 3) << 32) )
    #define T5_8(B)  T5((B)+0), T5((B)+1), T5((B)+2), T5((B)+3), T5((B)+4), T5((B)+5), T5((B)+6), T5((B)+7)
    #define T5_32(B) T5_8((B)+0), T5_8((B)+8), T5_8((B)+16), T5_8((B)+24)
    static const uint64_t lut[256] = {
        T5_32(  0), T5_32( 32), T5_32( 64), T5_32( 96),
        T5_32(128), T5_32(160), T5_32(192),
        T5_8(224), T5_8(232),
        T5(240), T5(241), T5(242),
        // 243..255 -> 121 (all zero trits -> u = {1,1,1,1,1})
        T5(121), T5(121), T5(121), T5(121), T5(121),
        T5(121), T5(121), T5(121), T5(121), T5(121), T5(121), T5(121), T5(121)
    };
    #undef T5_32
    #undef T5_8
    #undef T5
    return lut[raw];
}

static inline void vedic_unpack_vtq1_5_u8(const uint8_t * GGML_RESTRICT qs, uint8_t * GGML_RESTRICT u256) {
    // Unpack 51 * 5 = 255 bytes using fast overlapping 8-byte stores (buffer has 264 bytes room!)
    for (int b = 0; b < 51; ++b) {
        const uint64_t p = vedic_trit5_u64_entry(qs[b]);
        memcpy(u256 + b * 5, &p, sizeof(uint64_t));
    }
    u256[255] = (uint8_t)(vedic_trit5_u64_entry(qs[51]) & 0xFFu);
}

static inline float vedic_dot_one_row_vtq1_5_q8_K(int nb, const block_vtq1_5_h * GGML_RESTRICT x, const block_q8_K * GGML_RESTRICT y) {
    uint8_t u_buf[264];
#if defined(__ARM_NEON) && defined(__aarch64__)
    float32x4_t accf = vdupq_n_f32(0.0f);
    for (int ib = 0; ib < nb; ++ib) {
        vedic_unpack_vtq1_5_u8(x[ib].qs, u_buf);
        const int32_t bsum_total = (int32_t)vaddlvq_s16(vld1q_s16(y[ib].bsums + 0))
                                 + (int32_t)vaddlvq_s16(vld1q_s16(y[ib].bsums + 8));
        int32x4_t sumi = vdupq_n_s32(0);
        for (int off = 0; off < 256; off += 64) {
#if defined(__ARM_FEATURE_DOTPROD)
            sumi = vdotq_s32(sumi, vreinterpretq_s8_u8(vld1q_u8(u_buf + off +  0)), vld1q_s8(y[ib].qs + off +  0));
            sumi = vdotq_s32(sumi, vreinterpretq_s8_u8(vld1q_u8(u_buf + off + 16)), vld1q_s8(y[ib].qs + off + 16));
            sumi = vdotq_s32(sumi, vreinterpretq_s8_u8(vld1q_u8(u_buf + off + 32)), vld1q_s8(y[ib].qs + off + 32));
            sumi = vdotq_s32(sumi, vreinterpretq_s8_u8(vld1q_u8(u_buf + off + 48)), vld1q_s8(y[ib].qs + off + 48));
#else
            sumi = vaddq_s32(sumi, vedic_neon_sdot_fallback(vreinterpretq_s8_u8(vld1q_u8(u_buf + off +  0)), vld1q_s8(y[ib].qs + off +  0)));
            sumi = vaddq_s32(sumi, vedic_neon_sdot_fallback(vreinterpretq_s8_u8(vld1q_u8(u_buf + off + 16)), vld1q_s8(y[ib].qs + off + 16)));
            sumi = vaddq_s32(sumi, vedic_neon_sdot_fallback(vreinterpretq_s8_u8(vld1q_u8(u_buf + off + 32)), vld1q_s8(y[ib].qs + off + 32)));
            sumi = vaddq_s32(sumi, vedic_neon_sdot_fallback(vreinterpretq_s8_u8(vld1q_u8(u_buf + off + 48)), vld1q_s8(y[ib].qs + off + 48)));
#endif
        }
        sumi = vsetq_lane_s32(vgetq_lane_s32(sumi, 0) - bsum_total, sumi, 0);
        accf = vfmaq_n_f32(accf, vcvtq_f32_s32(sumi), x[ib].d * y[ib].d);
    }
    return vaddvq_f32(accf);
#elif defined(__AVX2__)
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 accf = _mm256_setzero_ps();
    for (int ib = 0; ib < nb; ++ib) {
        vedic_unpack_vtq1_5_u8(x[ib].qs, u_buf);
        const __m256i bsum_v = _mm256_madd_epi16(_mm256_loadu_si256((const __m256i *)y[ib].bsums), ones16);
        __m256i sum16 = _mm256_setzero_si256();
        for (int off = 0; off < 256; off += 64) {
            const __m256i p0 = _mm256_maddubs_epi16(_mm256_loadu_si256((const __m256i *)(u_buf + off +  0)),
                                                    _mm256_loadu_si256((const __m256i *)(y[ib].qs + off +  0)));
            const __m256i p1 = _mm256_maddubs_epi16(_mm256_loadu_si256((const __m256i *)(u_buf + off + 32)),
                                                    _mm256_loadu_si256((const __m256i *)(y[ib].qs + off + 32)));
            sum16 = _mm256_add_epi16(sum16, _mm256_add_epi16(p0, p1));
        }
        const __m256i diff32 = _mm256_sub_epi32(_mm256_madd_epi16(sum16, ones16), bsum_v);
        accf = VEDIC_MM256_FMADD_PS(_mm256_set1_ps(x[ib].d * y[ib].d), _mm256_cvtepi32_ps(diff32), accf);
    }
    return vedic_hsum_f32x8(accf);
#elif defined(__SSSE3__)
    const __m128i ones16 = _mm_set1_epi16(1);
    float sumf = 0.0f;
    for (int ib = 0; ib < nb; ++ib) {
        vedic_unpack_vtq1_5_u8(x[ib].qs, u_buf);
        const __m128i bs_v = _mm_add_epi32(
            _mm_madd_epi16(_mm_loadu_si128((const __m128i *)(y[ib].bsums + 0)), ones16),
            _mm_madd_epi16(_mm_loadu_si128((const __m128i *)(y[ib].bsums + 8)), ones16));
        __m128i sum16 = _mm_setzero_si128();
        for (int off = 0; off < 256; off += 16) {
            sum16 = _mm_add_epi16(sum16, _mm_maddubs_epi16(
                _mm_loadu_si128((const __m128i *)(u_buf + off)),
                _mm_loadu_si128((const __m128i *)(y[ib].qs + off))));
        }
        const int32_t dot = vedic_hsum_i32x4(_mm_sub_epi32(_mm_madd_epi16(sum16, ones16), bs_v));
        sumf += (x[ib].d * y[ib].d) * (float)dot;
    }
    return sumf;
#else
    float sumf = 0.0f;
    for (int ib = 0; ib < nb; ++ib) {
        vedic_unpack_vtq1_5_u8(x[ib].qs, u_buf);
        int32_t bsum_total = 0;
        for (int sb = 0; sb < 16; ++sb) bsum_total += (int32_t)y[ib].bsums[sb];
        int32_t dot_u = 0;
        for (int i = 0; i < 256; ++i) dot_u += (int32_t)u_buf[i] * (int32_t)y[ib].qs[i];
        sumf += (x[ib].d * y[ib].d) * (float)(dot_u - bsum_total);
    }
    return sumf;
#endif
}

void ggml_vec_dot_vtq1_5_h_q8_K(
        int          n,
        float      * GGML_RESTRICT s,
        size_t       bs,
        const void * GGML_RESTRICT vx,
        size_t       bx,
        const void * GGML_RESTRICT vy,
        size_t       by,
        int          nrc) {
    assert(n % QK_VEDIC == 0);
    const int nb = n / QK_VEDIC;
    for (int r = 0; r < nrc; ++r) {
        const block_vtq1_5_h * x = (const block_vtq1_5_h *)((const char *)vx + (size_t)r * bx);
        const block_q8_K     * y = (const block_q8_K     *)((const char *)vy + (size_t)r * by);
        *(float *)((char *)s + (size_t)r * bs) = vedic_dot_one_row_vtq1_5_q8_K(nb, x, y);
    }
}

void ggml_vec_dot_vtq1_5_h_f32(
        int          n,
        float      * GGML_RESTRICT s,
        size_t       bs,
        const void * GGML_RESTRICT vx,
        size_t       bx,
        const void * GGML_RESTRICT vy,
        size_t       by,
        int          nrc) {
    assert(n % QK_VEDIC == 0);
    const int nb = n / QK_VEDIC;
    uint8_t u_buf[264];

    for (int r = 0; r < nrc; ++r) {
        const block_vtq1_5_h * x = (const block_vtq1_5_h *)((const char *)vx + (size_t)r * bx);
        const float          * y = (const float *)         ((const char *)vy + (size_t)r * by);

        float sumf = 0.0f;
        for (int ib = 0; ib < nb; ++ib) {
            vedic_unpack_vtq1_5_u8(x[ib].qs, u_buf);
            const float * yb = y + ib * QK_VEDIC;
            float acc = 0.0f;
            for (int i = 0; i < 256; ++i) {
                acc += (float)((int)u_buf[i] - 1) * yb[i];
            }
            sumf += x[ib].d * acc;
        }
        *(float *)((char *)s + (size_t)r * bs) = sumf;
    }
}

// ---------------------------------------------------------------------------
// 4-Row Simultaneous CPU GEMV (4x Activation Reuse Across ARM64 & x86-64!)
// ---------------------------------------------------------------------------

void ggml_vedic_gemv_4rows(
        enum ggml_type          type,
        int                     n,
        float                 * GGML_RESTRICT dst4,
        const void            * GGML_RESTRICT vx0,
        size_t                  bx,
        const void            * GGML_RESTRICT vy) {
    assert(n % QK_VEDIC == 0);
    const int nb = n / QK_VEDIC;
    const block_q8_K * GGML_RESTRICT y = (const block_q8_K *)vy;

    if (type == GGML_TYPE_VQ2_H) {
        const block_vq2_h * r0 = (const block_vq2_h *)((const char *)vx0 + 0 * bx);
        const block_vq2_h * r1 = (const block_vq2_h *)((const char *)vx0 + 1 * bx);
        const block_vq2_h * r2 = (const block_vq2_h *)((const char *)vx0 + 2 * bx);
        const block_vq2_h * r3 = (const block_vq2_h *)((const char *)vx0 + 3 * bx);

#if defined(__ARM_NEON) && defined(__aarch64__)
        const uint8x16_t m3  = vdupq_n_u8(0x03);
        const uint8x16_t m0f = vdupq_n_u8(0x0F);
        float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
        float32x4_t acc2 = vdupq_n_f32(0.0f), acc3 = vdupq_n_f32(0.0f);

        for (int ib = 0; ib < nb; ++ib) {
            const float yd = y[ib].d;
            const uint8x16_t sr0 = vld1q_u8(r0[ib].scales), sr1 = vld1q_u8(r1[ib].scales);
            const uint8x16_t sr2 = vld1q_u8(r2[ib].scales), sr3 = vld1q_u8(r3[ib].scales);
            {
                const int16x8_t bs_lo = vld1q_s16(y[ib].bsums + 0);
                const int16x8_t bs_hi = vld1q_s16(y[ib].bsums + 8);
                acc0 = vfmsq_n_f32(acc0, vcvtq_f32_s32(vedic_neon_min_dot16(vshrq_n_u8(sr0, 4), bs_lo, bs_hi)), yd * GGML_CPU_FP16_TO_FP32(r0[ib].dmin));
                acc1 = vfmsq_n_f32(acc1, vcvtq_f32_s32(vedic_neon_min_dot16(vshrq_n_u8(sr1, 4), bs_lo, bs_hi)), yd * GGML_CPU_FP16_TO_FP32(r1[ib].dmin));
                acc2 = vfmsq_n_f32(acc2, vcvtq_f32_s32(vedic_neon_min_dot16(vshrq_n_u8(sr2, 4), bs_lo, bs_hi)), yd * GGML_CPU_FP16_TO_FP32(r2[ib].dmin));
                acc3 = vfmsq_n_f32(acc3, vcvtq_f32_s32(vedic_neon_min_dot16(vshrq_n_u8(sr3, 4), bs_lo, bs_hi)), yd * GGML_CPU_FP16_TO_FP32(r3[ib].dmin));
            }
            const uint8x16_t sc8_0 = vandq_u8(sr0, m0f), sc8_1 = vandq_u8(sr1, m0f);
            const uint8x16_t sc8_2 = vandq_u8(sr2, m0f), sc8_3 = vandq_u8(sr3, m0f);
            int32x4_t s0 = vdupq_n_s32(0), s1 = vdupq_n_s32(0), s2 = vdupq_n_s32(0), s3 = vdupq_n_s32(0);
            const int8_t * yqs = y[ib].qs;

            #define VEDIC_4R_VQ2_ROW_CHUNK(C, ROW_PTR, SC8, ACC)                                                        \
                do {                                                                                                    \
                    const uint8x16_t qc = vld1q_u8((ROW_PTR)[ib].qs + (C) * 16);                                        \
                    (ACC) = VEDIC_NEON_ACC_DOT16((ACC), vreinterpretq_s8_u8(vmulq_u8(vandq_u8(qc, m3),               vdupq_laneq_u8((SC8), (C) * 4 + 0))), y0); \
                    (ACC) = VEDIC_NEON_ACC_DOT16((ACC), vreinterpretq_s8_u8(vmulq_u8(vandq_u8(vshrq_n_u8(qc, 2), m3), vdupq_laneq_u8((SC8), (C) * 4 + 1))), y1); \
                    (ACC) = VEDIC_NEON_ACC_DOT16((ACC), vreinterpretq_s8_u8(vmulq_u8(vandq_u8(vshrq_n_u8(qc, 4), m3), vdupq_laneq_u8((SC8), (C) * 4 + 2))), y2); \
                    (ACC) = VEDIC_NEON_ACC_DOT16((ACC), vreinterpretq_s8_u8(vmulq_u8(vshrq_n_u8(qc, 6),               vdupq_laneq_u8((SC8), (C) * 4 + 3))), y3); \
                } while (0)

            #define VEDIC_4R_VQ2_CHUNK(C)                                   \
                do {                                                        \
                    const int8x16_t y0 = vld1q_s8(yqs + (C) * 64 +  0);     \
                    const int8x16_t y1 = vld1q_s8(yqs + (C) * 64 + 16);     \
                    const int8x16_t y2 = vld1q_s8(yqs + (C) * 64 + 32);     \
                    const int8x16_t y3 = vld1q_s8(yqs + (C) * 64 + 48);     \
                    VEDIC_4R_VQ2_ROW_CHUNK(C, r0, sc8_0, s0);               \
                    VEDIC_4R_VQ2_ROW_CHUNK(C, r1, sc8_1, s1);               \
                    VEDIC_4R_VQ2_ROW_CHUNK(C, r2, sc8_2, s2);               \
                    VEDIC_4R_VQ2_ROW_CHUNK(C, r3, sc8_3, s3);               \
                } while (0)

            VEDIC_4R_VQ2_CHUNK(0);
            VEDIC_4R_VQ2_CHUNK(1);
            VEDIC_4R_VQ2_CHUNK(2);
            VEDIC_4R_VQ2_CHUNK(3);
            #undef VEDIC_4R_VQ2_CHUNK
            #undef VEDIC_4R_VQ2_ROW_CHUNK

            acc0 = vfmaq_n_f32(acc0, vcvtq_f32_s32(s0), yd * GGML_CPU_FP16_TO_FP32(r0[ib].d));
            acc1 = vfmaq_n_f32(acc1, vcvtq_f32_s32(s1), yd * GGML_CPU_FP16_TO_FP32(r1[ib].d));
            acc2 = vfmaq_n_f32(acc2, vcvtq_f32_s32(s2), yd * GGML_CPU_FP16_TO_FP32(r2[ib].d));
            acc3 = vfmaq_n_f32(acc3, vcvtq_f32_s32(s3), yd * GGML_CPU_FP16_TO_FP32(r3[ib].d));
        }
        dst4[0] = vaddvq_f32(acc0);
        dst4[1] = vaddvq_f32(acc1);
        dst4[2] = vaddvq_f32(acc2);
        dst4[3] = vaddvq_f32(acc3);
        return;
#elif defined(__AVX2__)
        const __m256i m3_256  = _mm256_set1_epi8(0x03);
        const __m128i m0f_128 = _mm_set1_epi8(0x0F);
        __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
        __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
        const block_vq2_h * rows[4] = { r0, r1, r2, r3 };
        __m256 * accs[4] = { &acc0, &acc1, &acc2, &acc3 };

        for (int ib = 0; ib < nb; ++ib) {
            const float yd = y[ib].d;
            const __m256i bsums = _mm256_loadu_si256((const __m256i *)y[ib].bsums);
            __m256i sumi[4] = { _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256() };

            for (int j = 0; j < 2; ++j) {
                const int8_t * q8 = y[ib].qs + j * 128;
                const __m256i y0 = _mm256_set_m128i(_mm_loadu_si128((const __m128i *)(q8 +  64)), _mm_loadu_si128((const __m128i *)(q8 +  0)));
                const __m256i y1 = _mm256_set_m128i(_mm_loadu_si128((const __m128i *)(q8 +  80)), _mm_loadu_si128((const __m128i *)(q8 + 16)));
                const __m256i y2 = _mm256_set_m128i(_mm_loadu_si128((const __m128i *)(q8 +  96)), _mm_loadu_si128((const __m128i *)(q8 + 32)));
                const __m256i y3 = _mm256_set_m128i(_mm_loadu_si128((const __m128i *)(q8 + 112)), _mm_loadu_si128((const __m128i *)(q8 + 48)));

                for (int rr = 0; rr < 4; ++rr) {
                    const __m256i q2bits = _mm256_loadu_si256((const __m256i *)(rows[rr][ib].qs + j * 32));
                    const uint8_t * sc = rows[rr][ib].scales;
                    vedic_avx2_dot_u8_s8_scaled(_mm256_and_si256(q2bits, m3_256),                       y0, vedic_avx2_pair_scales16(sc, 8 * j + 0, 8 * j + 4), &sumi[rr]);
                    vedic_avx2_dot_u8_s8_scaled(_mm256_and_si256(_mm256_srli_epi16(q2bits, 2), m3_256), y1, vedic_avx2_pair_scales16(sc, 8 * j + 1, 8 * j + 5), &sumi[rr]);
                    vedic_avx2_dot_u8_s8_scaled(_mm256_and_si256(_mm256_srli_epi16(q2bits, 4), m3_256), y2, vedic_avx2_pair_scales16(sc, 8 * j + 2, 8 * j + 6), &sumi[rr]);
                    vedic_avx2_dot_u8_s8_scaled(_mm256_and_si256(_mm256_srli_epi16(q2bits, 6), m3_256), y3, vedic_avx2_pair_scales16(sc, 8 * j + 3, 8 * j + 7), &sumi[rr]);
                }
            }
            for (int rr = 0; rr < 4; ++rr) {
                const float d    = yd * GGML_CPU_FP16_TO_FP32(rows[rr][ib].d);
                const float dmin = yd * GGML_CPU_FP16_TO_FP32(rows[rr][ib].dmin);
                const __m128i sr  = _mm_loadu_si128((const __m128i *)rows[rr][ib].scales);
                const __m128i mn8 = _mm_and_si128(_mm_srli_epi16(sr, 4), m0f_128);
                const __m256i mp  = _mm256_madd_epi16(_mm256_cvtepu8_epi16(mn8), bsums);
                *accs[rr] = VEDIC_MM256_FMADD_PS(_mm256_set1_ps(d),     _mm256_cvtepi32_ps(sumi[rr]), *accs[rr]);
                *accs[rr] = VEDIC_MM256_FMADD_PS(_mm256_set1_ps(-dmin), _mm256_cvtepi32_ps(mp),       *accs[rr]);
            }
        }
        dst4[0] = vedic_hsum_f32x8(acc0);
        dst4[1] = vedic_hsum_f32x8(acc1);
        dst4[2] = vedic_hsum_f32x8(acc2);
        dst4[3] = vedic_hsum_f32x8(acc3);
        return;
#else
        (void)r0; (void)r1; (void)r2; (void)r3;
        for (int rr = 0; rr < 4; ++rr) {
            ggml_vec_dot_vq2_h_vedic_lut(n, &dst4[rr], 0, (const char *)vx0 + (size_t)rr * bx, 0, vy, 0, 1);
        }
        return;
#endif
    }

    if (type == GGML_TYPE_VQ3_H) {
        const block_vq3_h * r0 = (const block_vq3_h *)((const char *)vx0 + 0 * bx);
        const block_vq3_h * r1 = (const block_vq3_h *)((const char *)vx0 + 1 * bx);
        const block_vq3_h * r2 = (const block_vq3_h *)((const char *)vx0 + 2 * bx);
        const block_vq3_h * r3 = (const block_vq3_h *)((const char *)vx0 + 3 * bx);

#if defined(__ARM_NEON) && defined(__aarch64__)
        const uint8x16_t m3  = vdupq_n_u8(0x03);
        const uint8x16_t m4  = vdupq_n_u8(0x04);
        const uint8x16_t m0f = vdupq_n_u8(0x0F);
        float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
        float32x4_t acc2 = vdupq_n_f32(0.0f), acc3 = vdupq_n_f32(0.0f);

        for (int ib = 0; ib < nb; ++ib) {
            const float yd = y[ib].d;
            const uint8x16_t sr0 = vld1q_u8(r0[ib].scales), sr1 = vld1q_u8(r1[ib].scales);
            const uint8x16_t sr2 = vld1q_u8(r2[ib].scales), sr3 = vld1q_u8(r3[ib].scales);
            {
                const int16x8_t bs_lo = vld1q_s16(y[ib].bsums + 0);
                const int16x8_t bs_hi = vld1q_s16(y[ib].bsums + 8);
                acc0 = vfmsq_n_f32(acc0, vcvtq_f32_s32(vedic_neon_min_dot16(vshrq_n_u8(sr0, 4), bs_lo, bs_hi)), yd * GGML_CPU_FP16_TO_FP32(r0[ib].dmin));
                acc1 = vfmsq_n_f32(acc1, vcvtq_f32_s32(vedic_neon_min_dot16(vshrq_n_u8(sr1, 4), bs_lo, bs_hi)), yd * GGML_CPU_FP16_TO_FP32(r1[ib].dmin));
                acc2 = vfmsq_n_f32(acc2, vcvtq_f32_s32(vedic_neon_min_dot16(vshrq_n_u8(sr2, 4), bs_lo, bs_hi)), yd * GGML_CPU_FP16_TO_FP32(r2[ib].dmin));
                acc3 = vfmsq_n_f32(acc3, vcvtq_f32_s32(vedic_neon_min_dot16(vshrq_n_u8(sr3, 4), bs_lo, bs_hi)), yd * GGML_CPU_FP16_TO_FP32(r3[ib].dmin));
            }
            const uint8x16_t sc8_0 = vandq_u8(sr0, m0f), sc8_1 = vandq_u8(sr1, m0f);
            const uint8x16_t sc8_2 = vandq_u8(sr2, m0f), sc8_3 = vandq_u8(sr3, m0f);
            int32x4_t s0 = vdupq_n_s32(0), s1 = vdupq_n_s32(0), s2 = vdupq_n_s32(0), s3 = vdupq_n_s32(0);
            const int8_t * yqs = y[ib].qs;

            #define VEDIC_4R_VQ3_ROW_CHUNK(C, QHI_EXPR, ROW_PTR, SC8, ACC)                                              \
                do {                                                                                                    \
                    const uint8x16_t qlo = vld1q_u8((ROW_PTR)[ib].qs_lo + (C) * 16);                                    \
                    const uint8x16_t qhi = (QHI_EXPR);                                                                  \
                    const uint8x16_t u0  = vorrq_u8(vandq_u8(qlo, m3),                vandq_u8(vshlq_n_u8(qhi, 2), m4));\
                    const uint8x16_t u1  = vorrq_u8(vandq_u8(vshrq_n_u8(qlo, 2), m3), vandq_u8(vshlq_n_u8(qhi, 1), m4));\
                    const uint8x16_t u2  = vorrq_u8(vandq_u8(vshrq_n_u8(qlo, 4), m3), vandq_u8(qhi, m4));               \
                    const uint8x16_t u3  = vorrq_u8(vshrq_n_u8(qlo, 6),               vandq_u8(vshrq_n_u8(qhi, 1), m4));\
                    (ACC) = VEDIC_NEON_ACC_DOT16((ACC), vreinterpretq_s8_u8(vmulq_u8(u0, vdupq_laneq_u8((SC8), (C) * 4 + 0))), y0); \
                    (ACC) = VEDIC_NEON_ACC_DOT16((ACC), vreinterpretq_s8_u8(vmulq_u8(u1, vdupq_laneq_u8((SC8), (C) * 4 + 1))), y1); \
                    (ACC) = VEDIC_NEON_ACC_DOT16((ACC), vreinterpretq_s8_u8(vmulq_u8(u2, vdupq_laneq_u8((SC8), (C) * 4 + 2))), y2); \
                    (ACC) = VEDIC_NEON_ACC_DOT16((ACC), vreinterpretq_s8_u8(vmulq_u8(u3, vdupq_laneq_u8((SC8), (C) * 4 + 3))), y3); \
                } while (0)

            #define VEDIC_4R_VQ3_CHUNK_EVEN(C, HOFF)                                                \
                do {                                                                                \
                    const int8x16_t y0 = vld1q_s8(yqs + (C) * 64 +  0);                             \
                    const int8x16_t y1 = vld1q_s8(yqs + (C) * 64 + 16);                             \
                    const int8x16_t y2 = vld1q_s8(yqs + (C) * 64 + 32);                             \
                    const int8x16_t y3 = vld1q_s8(yqs + (C) * 64 + 48);                             \
                    VEDIC_4R_VQ3_ROW_CHUNK(C, vld1q_u8(r0[ib].qs_hi + (HOFF)), r0, sc8_0, s0);      \
                    VEDIC_4R_VQ3_ROW_CHUNK(C, vld1q_u8(r1[ib].qs_hi + (HOFF)), r1, sc8_1, s1);      \
                    VEDIC_4R_VQ3_ROW_CHUNK(C, vld1q_u8(r2[ib].qs_hi + (HOFF)), r2, sc8_2, s2);      \
                    VEDIC_4R_VQ3_ROW_CHUNK(C, vld1q_u8(r3[ib].qs_hi + (HOFF)), r3, sc8_3, s3);      \
                } while (0)

            #define VEDIC_4R_VQ3_CHUNK_ODD(C, HOFF)                                                             \
                do {                                                                                            \
                    const int8x16_t y0 = vld1q_s8(yqs + (C) * 64 +  0);                                         \
                    const int8x16_t y1 = vld1q_s8(yqs + (C) * 64 + 16);                                         \
                    const int8x16_t y2 = vld1q_s8(yqs + (C) * 64 + 32);                                         \
                    const int8x16_t y3 = vld1q_s8(yqs + (C) * 64 + 48);                                         \
                    VEDIC_4R_VQ3_ROW_CHUNK(C, vshrq_n_u8(vld1q_u8(r0[ib].qs_hi + (HOFF)), 4), r0, sc8_0, s0);   \
                    VEDIC_4R_VQ3_ROW_CHUNK(C, vshrq_n_u8(vld1q_u8(r1[ib].qs_hi + (HOFF)), 4), r1, sc8_1, s1);   \
                    VEDIC_4R_VQ3_ROW_CHUNK(C, vshrq_n_u8(vld1q_u8(r2[ib].qs_hi + (HOFF)), 4), r2, sc8_2, s2);   \
                    VEDIC_4R_VQ3_ROW_CHUNK(C, vshrq_n_u8(vld1q_u8(r3[ib].qs_hi + (HOFF)), 4), r3, sc8_3, s3);   \
                } while (0)

            VEDIC_4R_VQ3_CHUNK_EVEN(0,  0);
            VEDIC_4R_VQ3_CHUNK_ODD (1,  0);
            VEDIC_4R_VQ3_CHUNK_EVEN(2, 16);
            VEDIC_4R_VQ3_CHUNK_ODD (3, 16);
            #undef VEDIC_4R_VQ3_CHUNK_ODD
            #undef VEDIC_4R_VQ3_CHUNK_EVEN
            #undef VEDIC_4R_VQ3_ROW_CHUNK

            acc0 = vfmaq_n_f32(acc0, vcvtq_f32_s32(s0), yd * GGML_CPU_FP16_TO_FP32(r0[ib].d));
            acc1 = vfmaq_n_f32(acc1, vcvtq_f32_s32(s1), yd * GGML_CPU_FP16_TO_FP32(r1[ib].d));
            acc2 = vfmaq_n_f32(acc2, vcvtq_f32_s32(s2), yd * GGML_CPU_FP16_TO_FP32(r2[ib].d));
            acc3 = vfmaq_n_f32(acc3, vcvtq_f32_s32(s3), yd * GGML_CPU_FP16_TO_FP32(r3[ib].d));
        }
        dst4[0] = vaddvq_f32(acc0);
        dst4[1] = vaddvq_f32(acc1);
        dst4[2] = vaddvq_f32(acc2);
        dst4[3] = vaddvq_f32(acc3);
        return;
#elif defined(__AVX2__)
        const __m256i m3_256  = _mm256_set1_epi8(0x03);
        const __m256i m4_256  = _mm256_set1_epi8(0x04);
        const __m128i m0f_128 = _mm_set1_epi8(0x0F);
        __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
        __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
        const block_vq3_h * rows[4] = { r0, r1, r2, r3 };
        __m256 * accs[4] = { &acc0, &acc1, &acc2, &acc3 };

        for (int ib = 0; ib < nb; ++ib) {
            const float yd = y[ib].d;
            const __m256i bsums = _mm256_loadu_si256((const __m256i *)y[ib].bsums);
            __m256i sumi[4] = { _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256() };

            for (int j = 0; j < 2; ++j) {
                const int8_t * q8 = y[ib].qs + j * 128;
                const __m256i y0 = _mm256_set_m128i(_mm_loadu_si128((const __m128i *)(q8 +  64)), _mm_loadu_si128((const __m128i *)(q8 +  0)));
                const __m256i y1 = _mm256_set_m128i(_mm_loadu_si128((const __m128i *)(q8 +  80)), _mm_loadu_si128((const __m128i *)(q8 + 16)));
                const __m256i y2 = _mm256_set_m128i(_mm_loadu_si128((const __m128i *)(q8 +  96)), _mm_loadu_si128((const __m128i *)(q8 + 32)));
                const __m256i y3 = _mm256_set_m128i(_mm_loadu_si128((const __m128i *)(q8 + 112)), _mm_loadu_si128((const __m128i *)(q8 + 48)));

                for (int rr = 0; rr < 4; ++rr) {
                    const __m256i qlo   = _mm256_loadu_si256((const __m256i *)(rows[rr][ib].qs_lo + j * 32));
                    const __m128i qh128 = _mm_loadu_si128((const __m128i *)(rows[rr][ib].qs_hi + j * 16));
                    const __m256i qhi   = _mm256_set_m128i(_mm_srli_epi16(qh128, 4), qh128);
                    const uint8_t * sc  = rows[rr][ib].scales;

                    const __m256i w0 = _mm256_or_si256(_mm256_and_si256(qlo, m3_256),                        _mm256_and_si256(_mm256_slli_epi16(qhi, 2), m4_256));
                    const __m256i w1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(qlo, 2), m3_256),  _mm256_and_si256(_mm256_slli_epi16(qhi, 1), m4_256));
                    const __m256i w2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(qlo, 4), m3_256),  _mm256_and_si256(qhi, m4_256));
                    const __m256i w3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(qlo, 6), m3_256),  _mm256_and_si256(_mm256_srli_epi16(qhi, 1), m4_256));

                    vedic_avx2_dot_u8_s8_scaled(w0, y0, vedic_avx2_pair_scales16(sc, 8 * j + 0, 8 * j + 4), &sumi[rr]);
                    vedic_avx2_dot_u8_s8_scaled(w1, y1, vedic_avx2_pair_scales16(sc, 8 * j + 1, 8 * j + 5), &sumi[rr]);
                    vedic_avx2_dot_u8_s8_scaled(w2, y2, vedic_avx2_pair_scales16(sc, 8 * j + 2, 8 * j + 6), &sumi[rr]);
                    vedic_avx2_dot_u8_s8_scaled(w3, y3, vedic_avx2_pair_scales16(sc, 8 * j + 3, 8 * j + 7), &sumi[rr]);
                }
            }
            for (int rr = 0; rr < 4; ++rr) {
                const float d    = yd * GGML_CPU_FP16_TO_FP32(rows[rr][ib].d);
                const float dmin = yd * GGML_CPU_FP16_TO_FP32(rows[rr][ib].dmin);
                const __m128i sr  = _mm_loadu_si128((const __m128i *)rows[rr][ib].scales);
                const __m128i mn8 = _mm_and_si128(_mm_srli_epi16(sr, 4), m0f_128);
                const __m256i mp  = _mm256_madd_epi16(_mm256_cvtepu8_epi16(mn8), bsums);
                *accs[rr] = VEDIC_MM256_FMADD_PS(_mm256_set1_ps(d),     _mm256_cvtepi32_ps(sumi[rr]), *accs[rr]);
                *accs[rr] = VEDIC_MM256_FMADD_PS(_mm256_set1_ps(-dmin), _mm256_cvtepi32_ps(mp),       *accs[rr]);
            }
        }
        dst4[0] = vedic_hsum_f32x8(acc0);
        dst4[1] = vedic_hsum_f32x8(acc1);
        dst4[2] = vedic_hsum_f32x8(acc2);
        dst4[3] = vedic_hsum_f32x8(acc3);
        return;
#else
        (void)r0; (void)r1; (void)r2; (void)r3;
        for (int rr = 0; rr < 4; ++rr) {
            ggml_vec_dot_vq3_h_vedic_lut(n, &dst4[rr], 0, (const char *)vx0 + (size_t)rr * bx, 0, vy, 0, 1);
        }
        return;
#endif
    }

    // GGML_TYPE_VTQ1_5_H 4-row dispatch
    for (int rr = 0; rr < 4; ++rr) {
        dst4[rr] = vedic_dot_one_row_vtq1_5_q8_K(nb, (const block_vtq1_5_h *)((const char *)vx0 + (size_t)rr * bx), y);
    }
}

void ggml_vedic_gemm_4x4(
        enum ggml_type          type,
        int                     n,
        float                 * GGML_RESTRICT dst00,
        size_t                  bdst_col,
        const void            * GGML_RESTRICT vx0,
        size_t                  bx,
        const void            * GGML_RESTRICT vy0,
        size_t                  by) {
    assert(n % QK_VEDIC == 0);
    const int nb = n / QK_VEDIC;
    const block_q8_K * y0 = (const block_q8_K *)((const char *)vy0 + 0 * by);
    const block_q8_K * y1 = (const block_q8_K *)((const char *)vy0 + 1 * by);
    const block_q8_K * y2 = (const block_q8_K *)((const char *)vy0 + 2 * by);
    const block_q8_K * y3 = (const block_q8_K *)((const char *)vy0 + 3 * by);
    const block_q8_K * ycols[4] = { y0, y1, y2, y3 };

#if defined(__ARM_NEON) && defined(__aarch64__)
    if (type == GGML_TYPE_VQ2_H) {
        const block_vq2_h * rows[4] = {
            (const block_vq2_h *)((const char *)vx0 + 0 * bx),
            (const block_vq2_h *)((const char *)vx0 + 1 * bx),
            (const block_vq2_h *)((const char *)vx0 + 2 * bx),
            (const block_vq2_h *)((const char *)vx0 + 3 * bx),
        };
        const uint8x16_t m3  = vdupq_n_u8(0x03);
        const uint8x16_t m0f = vdupq_n_u8(0x0F);
        float32x4_t acc[4][4];
        for (int r = 0; r < 4; ++r) {
            for (int c = 0; c < 4; ++c) acc[r][c] = vdupq_n_f32(0.0f);
        }

        for (int ib = 0; ib < nb; ++ib) {
            int16x8_t bs_lo[4], bs_hi[4];
            float     yd[4];
            for (int c = 0; c < 4; ++c) {
                yd[c]    = ycols[c][ib].d;
                bs_lo[c] = vld1q_s16(ycols[c][ib].bsums + 0);
                bs_hi[c] = vld1q_s16(ycols[c][ib].bsums + 8);
            }

            for (int r = 0; r < 4; ++r) {
                const uint8x16_t sr   = vld1q_u8(rows[r][ib].scales);
                const uint8x16_t mn8  = vshrq_n_u8(sr, 4);
                const uint8x16_t sc8  = vandq_u8(sr, m0f);
                const float      rd   = GGML_CPU_FP16_TO_FP32(rows[r][ib].d);
                const float      rmin = GGML_CPU_FP16_TO_FP32(rows[r][ib].dmin);

                for (int c = 0; c < 4; ++c) {
                    acc[r][c] = vfmsq_n_f32(acc[r][c], vcvtq_f32_s32(vedic_neon_min_dot16(mn8, bs_lo[c], bs_hi[c])), yd[c] * rmin);
                }

                int32x4_t s0 = vdupq_n_s32(0), s1 = vdupq_n_s32(0), s2 = vdupq_n_s32(0), s3 = vdupq_n_s32(0);

                #define VEDIC_4X4_VQ2_CHUNK(C)                                                                           \
                    do {                                                                                                 \
                        const uint8x16_t qc  = vld1q_u8(rows[r][ib].qs + (C) * 16);                                      \
                        const int8x16_t  ws0 = vreinterpretq_s8_u8(vmulq_u8(vandq_u8(qc, m3),               vdupq_laneq_u8(sc8, (C) * 4 + 0))); \
                        const int8x16_t  ws1 = vreinterpretq_s8_u8(vmulq_u8(vandq_u8(vshrq_n_u8(qc, 2), m3), vdupq_laneq_u8(sc8, (C) * 4 + 1))); \
                        const int8x16_t  ws2 = vreinterpretq_s8_u8(vmulq_u8(vandq_u8(vshrq_n_u8(qc, 4), m3), vdupq_laneq_u8(sc8, (C) * 4 + 2))); \
                        const int8x16_t  ws3 = vreinterpretq_s8_u8(vmulq_u8(vshrq_n_u8(qc, 6),               vdupq_laneq_u8(sc8, (C) * 4 + 3))); \
                        s0 = VEDIC_NEON_ACC_DOT16(s0, ws0, vld1q_s8(y0[ib].qs + (C) * 64 +  0));                         \
                        s0 = VEDIC_NEON_ACC_DOT16(s0, ws1, vld1q_s8(y0[ib].qs + (C) * 64 + 16));                         \
                        s0 = VEDIC_NEON_ACC_DOT16(s0, ws2, vld1q_s8(y0[ib].qs + (C) * 64 + 32));                         \
                        s0 = VEDIC_NEON_ACC_DOT16(s0, ws3, vld1q_s8(y0[ib].qs + (C) * 64 + 48));                         \
                        s1 = VEDIC_NEON_ACC_DOT16(s1, ws0, vld1q_s8(y1[ib].qs + (C) * 64 +  0));                         \
                        s1 = VEDIC_NEON_ACC_DOT16(s1, ws1, vld1q_s8(y1[ib].qs + (C) * 64 + 16));                         \
                        s1 = VEDIC_NEON_ACC_DOT16(s1, ws2, vld1q_s8(y1[ib].qs + (C) * 64 + 32));                         \
                        s1 = VEDIC_NEON_ACC_DOT16(s1, ws3, vld1q_s8(y1[ib].qs + (C) * 64 + 48));                         \
                        s2 = VEDIC_NEON_ACC_DOT16(s2, ws0, vld1q_s8(y2[ib].qs + (C) * 64 +  0));                         \
                        s2 = VEDIC_NEON_ACC_DOT16(s2, ws1, vld1q_s8(y2[ib].qs + (C) * 64 + 16));                         \
                        s2 = VEDIC_NEON_ACC_DOT16(s2, ws2, vld1q_s8(y2[ib].qs + (C) * 64 + 32));                         \
                        s2 = VEDIC_NEON_ACC_DOT16(s2, ws3, vld1q_s8(y2[ib].qs + (C) * 64 + 48));                         \
                        s3 = VEDIC_NEON_ACC_DOT16(s3, ws0, vld1q_s8(y3[ib].qs + (C) * 64 +  0));                         \
                        s3 = VEDIC_NEON_ACC_DOT16(s3, ws1, vld1q_s8(y3[ib].qs + (C) * 64 + 16));                         \
                        s3 = VEDIC_NEON_ACC_DOT16(s3, ws2, vld1q_s8(y3[ib].qs + (C) * 64 + 32));                         \
                        s3 = VEDIC_NEON_ACC_DOT16(s3, ws3, vld1q_s8(y3[ib].qs + (C) * 64 + 48));                         \
                    } while (0)

                VEDIC_4X4_VQ2_CHUNK(0);
                VEDIC_4X4_VQ2_CHUNK(1);
                VEDIC_4X4_VQ2_CHUNK(2);
                VEDIC_4X4_VQ2_CHUNK(3);
                #undef VEDIC_4X4_VQ2_CHUNK

                acc[r][0] = vfmaq_n_f32(acc[r][0], vcvtq_f32_s32(s0), yd[0] * rd);
                acc[r][1] = vfmaq_n_f32(acc[r][1], vcvtq_f32_s32(s1), yd[1] * rd);
                acc[r][2] = vfmaq_n_f32(acc[r][2], vcvtq_f32_s32(s2), yd[2] * rd);
                acc[r][3] = vfmaq_n_f32(acc[r][3], vcvtq_f32_s32(s3), yd[3] * rd);
            }
        }

        for (int c = 0; c < 4; ++c) {
            float * dcol = (float *)((char *)dst00 + (size_t)c * bdst_col);
            for (int r = 0; r < 4; ++r) dcol[r] = vaddvq_f32(acc[r][c]);
        }
        return;
    }

    if (type == GGML_TYPE_VQ3_H) {
        const block_vq3_h * rows[4] = {
            (const block_vq3_h *)((const char *)vx0 + 0 * bx),
            (const block_vq3_h *)((const char *)vx0 + 1 * bx),
            (const block_vq3_h *)((const char *)vx0 + 2 * bx),
            (const block_vq3_h *)((const char *)vx0 + 3 * bx),
        };
        const uint8x16_t m3  = vdupq_n_u8(0x03);
        const uint8x16_t m4  = vdupq_n_u8(0x04);
        const uint8x16_t m0f = vdupq_n_u8(0x0F);
        float32x4_t acc[4][4];
        for (int r = 0; r < 4; ++r) {
            for (int c = 0; c < 4; ++c) acc[r][c] = vdupq_n_f32(0.0f);
        }

        for (int ib = 0; ib < nb; ++ib) {
            int16x8_t bs_lo[4], bs_hi[4];
            float     yd[4];
            for (int c = 0; c < 4; ++c) {
                yd[c]    = ycols[c][ib].d;
                bs_lo[c] = vld1q_s16(ycols[c][ib].bsums + 0);
                bs_hi[c] = vld1q_s16(ycols[c][ib].bsums + 8);
            }

            for (int r = 0; r < 4; ++r) {
                const uint8x16_t sr   = vld1q_u8(rows[r][ib].scales);
                const uint8x16_t mn8  = vshrq_n_u8(sr, 4);
                const uint8x16_t sc8  = vandq_u8(sr, m0f);
                const float      rd   = GGML_CPU_FP16_TO_FP32(rows[r][ib].d);
                const float      rmin = GGML_CPU_FP16_TO_FP32(rows[r][ib].dmin);

                for (int c = 0; c < 4; ++c) {
                    acc[r][c] = vfmsq_n_f32(acc[r][c], vcvtq_f32_s32(vedic_neon_min_dot16(mn8, bs_lo[c], bs_hi[c])), yd[c] * rmin);
                }

                int32x4_t s0 = vdupq_n_s32(0), s1 = vdupq_n_s32(0), s2 = vdupq_n_s32(0), s3 = vdupq_n_s32(0);

                #define VEDIC_4X4_VQ3_CHUNK(C, QHI_VEC)                                                                  \
                    do {                                                                                                 \
                        const uint8x16_t qlo = vld1q_u8(rows[r][ib].qs_lo + (C) * 16);                                   \
                        const uint8x16_t qhi = (QHI_VEC);                                                                \
                        const int8x16_t  ws0 = vreinterpretq_s8_u8(vmulq_u8(vorrq_u8(vandq_u8(qlo, m3),                vandq_u8(vshlq_n_u8(qhi, 2), m4)), vdupq_laneq_u8(sc8, (C) * 4 + 0))); \
                        const int8x16_t  ws1 = vreinterpretq_s8_u8(vmulq_u8(vorrq_u8(vandq_u8(vshrq_n_u8(qlo, 2), m3), vandq_u8(vshlq_n_u8(qhi, 1), m4)), vdupq_laneq_u8(sc8, (C) * 4 + 1))); \
                        const int8x16_t  ws2 = vreinterpretq_s8_u8(vmulq_u8(vorrq_u8(vandq_u8(vshrq_n_u8(qlo, 4), m3), vandq_u8(qhi, m4)),                vdupq_laneq_u8(sc8, (C) * 4 + 2))); \
                        const int8x16_t  ws3 = vreinterpretq_s8_u8(vmulq_u8(vorrq_u8(vshrq_n_u8(qlo, 6),               vandq_u8(vshrq_n_u8(qhi, 1), m4)), vdupq_laneq_u8(sc8, (C) * 4 + 3))); \
                        s0 = VEDIC_NEON_ACC_DOT16(s0, ws0, vld1q_s8(y0[ib].qs + (C) * 64 +  0));                         \
                        s0 = VEDIC_NEON_ACC_DOT16(s0, ws1, vld1q_s8(y0[ib].qs + (C) * 64 + 16));                         \
                        s0 = VEDIC_NEON_ACC_DOT16(s0, ws2, vld1q_s8(y0[ib].qs + (C) * 64 + 32));                         \
                        s0 = VEDIC_NEON_ACC_DOT16(s0, ws3, vld1q_s8(y0[ib].qs + (C) * 64 + 48));                         \
                        s1 = VEDIC_NEON_ACC_DOT16(s1, ws0, vld1q_s8(y1[ib].qs + (C) * 64 +  0));                         \
                        s1 = VEDIC_NEON_ACC_DOT16(s1, ws1, vld1q_s8(y1[ib].qs + (C) * 64 + 16));                         \
                        s1 = VEDIC_NEON_ACC_DOT16(s1, ws2, vld1q_s8(y1[ib].qs + (C) * 64 + 32));                         \
                        s1 = VEDIC_NEON_ACC_DOT16(s1, ws3, vld1q_s8(y1[ib].qs + (C) * 64 + 48));                         \
                        s2 = VEDIC_NEON_ACC_DOT16(s2, ws0, vld1q_s8(y2[ib].qs + (C) * 64 +  0));                         \
                        s2 = VEDIC_NEON_ACC_DOT16(s2, ws1, vld1q_s8(y2[ib].qs + (C) * 64 + 16));                         \
                        s2 = VEDIC_NEON_ACC_DOT16(s2, ws2, vld1q_s8(y2[ib].qs + (C) * 64 + 32));                         \
                        s2 = VEDIC_NEON_ACC_DOT16(s2, ws3, vld1q_s8(y2[ib].qs + (C) * 64 + 48));                         \
                        s3 = VEDIC_NEON_ACC_DOT16(s3, ws0, vld1q_s8(y3[ib].qs + (C) * 64 +  0));                         \
                        s3 = VEDIC_NEON_ACC_DOT16(s3, ws1, vld1q_s8(y3[ib].qs + (C) * 64 + 16));                         \
                        s3 = VEDIC_NEON_ACC_DOT16(s3, ws2, vld1q_s8(y3[ib].qs + (C) * 64 + 32));                         \
                        s3 = VEDIC_NEON_ACC_DOT16(s3, ws3, vld1q_s8(y3[ib].qs + (C) * 64 + 48));                         \
                    } while (0)

                const uint8x16_t h01 = vld1q_u8(rows[r][ib].qs_hi +  0);
                const uint8x16_t h23 = vld1q_u8(rows[r][ib].qs_hi + 16);
                VEDIC_4X4_VQ3_CHUNK(0, h01);
                VEDIC_4X4_VQ3_CHUNK(1, vshrq_n_u8(h01, 4));
                VEDIC_4X4_VQ3_CHUNK(2, h23);
                VEDIC_4X4_VQ3_CHUNK(3, vshrq_n_u8(h23, 4));
                #undef VEDIC_4X4_VQ3_CHUNK

                acc[r][0] = vfmaq_n_f32(acc[r][0], vcvtq_f32_s32(s0), yd[0] * rd);
                acc[r][1] = vfmaq_n_f32(acc[r][1], vcvtq_f32_s32(s1), yd[1] * rd);
                acc[r][2] = vfmaq_n_f32(acc[r][2], vcvtq_f32_s32(s2), yd[2] * rd);
                acc[r][3] = vfmaq_n_f32(acc[r][3], vcvtq_f32_s32(s3), yd[3] * rd);
            }
        }

        for (int c = 0; c < 4; ++c) {
            float * dcol = (float *)((char *)dst00 + (size_t)c * bdst_col);
            for (int r = 0; r < 4; ++r) dcol[r] = vaddvq_f32(acc[r][c]);
        }
        return;
    }
#elif defined(__AVX2__)
    if (type == GGML_TYPE_VQ2_H) {
        const block_vq2_h * rows[4] = {
            (const block_vq2_h *)((const char *)vx0 + 0 * bx),
            (const block_vq2_h *)((const char *)vx0 + 1 * bx),
            (const block_vq2_h *)((const char *)vx0 + 2 * bx),
            (const block_vq2_h *)((const char *)vx0 + 3 * bx),
        };
        const __m256i m3_256  = _mm256_set1_epi8(0x03);
        const __m128i m0f_128 = _mm_set1_epi8(0x0F);
        __m256 acc[4][4];
        for (int r = 0; r < 4; ++r) {
            for (int c = 0; c < 4; ++c) acc[r][c] = _mm256_setzero_ps();
        }

        for (int ib = 0; ib < nb; ++ib) {
            __m256i bsums[4];
            float   yd[4];
            for (int c = 0; c < 4; ++c) {
                yd[c]    = ycols[c][ib].d;
                bsums[c] = _mm256_loadu_si256((const __m256i *)ycols[c][ib].bsums);
            }

            for (int r = 0; r < 4; ++r) {
                __m256i sumi[4] = { _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256() };
                const uint8_t * sc = rows[r][ib].scales;
                for (int j = 0; j < 2; ++j) {
                    const __m256i q2bits = _mm256_loadu_si256((const __m256i *)(rows[r][ib].qs + j * 32));
                    const __m256i u0 = _mm256_and_si256(q2bits, m3_256);
                    const __m256i u1 = _mm256_and_si256(_mm256_srli_epi16(q2bits, 2), m3_256);
                    const __m256i u2 = _mm256_and_si256(_mm256_srli_epi16(q2bits, 4), m3_256);
                    const __m256i u3 = _mm256_and_si256(_mm256_srli_epi16(q2bits, 6), m3_256);
                    const __m256i sp0 = vedic_avx2_pair_scales16(sc, 8 * j + 0, 8 * j + 4);
                    const __m256i sp1 = vedic_avx2_pair_scales16(sc, 8 * j + 1, 8 * j + 5);
                    const __m256i sp2 = vedic_avx2_pair_scales16(sc, 8 * j + 2, 8 * j + 6);
                    const __m256i sp3 = vedic_avx2_pair_scales16(sc, 8 * j + 3, 8 * j + 7);

                    for (int c = 0; c < 4; ++c) {
                        const int8_t * q8 = ycols[c][ib].qs + j * 128;
                        vedic_avx2_dot_u8_s8_scaled(u0, _mm256_set_m128i(_mm_loadu_si128((const __m128i *)(q8 +  64)), _mm_loadu_si128((const __m128i *)(q8 +  0))), sp0, &sumi[c]);
                        vedic_avx2_dot_u8_s8_scaled(u1, _mm256_set_m128i(_mm_loadu_si128((const __m128i *)(q8 +  80)), _mm_loadu_si128((const __m128i *)(q8 + 16))), sp1, &sumi[c]);
                        vedic_avx2_dot_u8_s8_scaled(u2, _mm256_set_m128i(_mm_loadu_si128((const __m128i *)(q8 +  96)), _mm_loadu_si128((const __m128i *)(q8 + 32))), sp2, &sumi[c]);
                        vedic_avx2_dot_u8_s8_scaled(u3, _mm256_set_m128i(_mm_loadu_si128((const __m128i *)(q8 + 112)), _mm_loadu_si128((const __m128i *)(q8 + 48))), sp3, &sumi[c]);
                    }
                }
                const float rd   = GGML_CPU_FP16_TO_FP32(rows[r][ib].d);
                const float rmin = GGML_CPU_FP16_TO_FP32(rows[r][ib].dmin);
                const __m128i sr  = _mm_loadu_si128((const __m128i *)sc);
                const __m256i mn16 = _mm256_cvtepu8_epi16(_mm_and_si128(_mm_srli_epi16(sr, 4), m0f_128));
                for (int c = 0; c < 4; ++c) {
                    const __m256i mp = _mm256_madd_epi16(mn16, bsums[c]);
                    acc[r][c] = VEDIC_MM256_FMADD_PS(_mm256_set1_ps(yd[c] * rd),    _mm256_cvtepi32_ps(sumi[c]), acc[r][c]);
                    acc[r][c] = VEDIC_MM256_FMADD_PS(_mm256_set1_ps(-yd[c] * rmin), _mm256_cvtepi32_ps(mp),      acc[r][c]);
                }
            }
        }

        for (int c = 0; c < 4; ++c) {
            float * dcol = (float *)((char *)dst00 + (size_t)c * bdst_col);
            for (int r = 0; r < 4; ++r) dcol[r] = vedic_hsum_f32x8(acc[r][c]);
        }
        return;
    }
#endif

    (void)ycols;
    for (int c = 0; c < 4; ++c) {
        float * dcol = (float *)((char *)dst00 + (size_t)c * bdst_col);
        ggml_vedic_gemv_4rows(type, n, dcol, vx0, bx, (const char *)vy0 + (size_t)c * by);
    }
}

void ggml_vec_dot_vq2_s_vedic_lut(
        int          n,
        float      * GGML_RESTRICT s,
        size_t       bs,
        const void * GGML_RESTRICT vx,
        size_t       bx,
        const void * GGML_RESTRICT vy,
        size_t       by,
        int          nrc) {
    assert(n % QK_VQ2_S == 0);
    const int nb = n / QK_VQ2_S;

    for (int r = 0; r < nrc; ++r) {
        const block_vq2_s_col * x = (const block_vq2_s_col *)((const char *)vx + (size_t)r * bx);
        const block_vedic_lut * y = (const block_vedic_lut *)((const char *)vy + (size_t)r * by);

        float sumf = 0.0f;
        for (int ib = 0; ib < nb; ++ib) {
            const float d = GGML_CPU_FP16_TO_FP32(x[ib].d);
            const block_vedic_lut * yb = y + ib * 2;
            int32_t acc0 = 0, acc1 = 0;
            for (int lane = 0; lane < 16; ++lane) {
                const uint8_t b = x[ib].qs[lane];
                acc0 += (2 * (int)((b >> 0) & 3u) - 3) * (int32_t)yb[0].a8[lane]
                      + (2 * (int)((b >> 2) & 3u) - 3) * (int32_t)yb[0].a8[16 + lane];
                acc1 += (2 * (int)((b >> 4) & 3u) - 3) * (int32_t)yb[1].a8[lane]
                      + (2 * (int)((b >> 6) & 3u) - 3) * (int32_t)yb[1].a8[16 + lane];
            }
            sumf += d * (yb[0].s_x8 * (float)acc0 + yb[1].s_x8 * (float)acc1);
        }
        *(float *)((char *)s + (size_t)r * bs) = sumf;
    }
}

// ---------------------------------------------------------------------------
// Pure Zero-Multiplier Sign-Plane SIMD LUT-GEMV (vqtbl1q_s8 / _mm_shuffle_epi8)
// Evaluates 8 rows x 2 bit-planes = 16 parallel 4-weight lookups per 1-cycle SIMD table instruction!
// ---------------------------------------------------------------------------

void vedic_gemv_vq2_h_lut(
        int64_t                 ne00,
        int64_t                 ne01,
        const block_vq2_h     * GGML_RESTRICT W,
        const block_vedic_lut * GGML_RESTRICT x_lut,
        float                 * GGML_RESTRICT y) {
    assert(ne00 % QK_VEDIC == 0);
    const int64_t nb = ne00 / QK_VEDIC;

    int64_t row = 0;
#if (defined(__ARM_NEON) && defined(__aarch64__)) || defined(__SSSE3__)
    for (; row + 8 <= ne01; row += 8) {
        float sumf[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
        for (int64_t ib = 0; ib < nb; ++ib) {
            const block_vedic_lut * yb = x_lut + ib * 8;
            float bsum[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
            for (int sb = 0; sb < 16; ++sb) {
                const block_vedic_lut * yl = &yb[sb >> 1];
                const int g_base = (sb & 1) * 4;
                const int sh     = (sb & 3) * 2;
                const int q_off  = (sb >> 2) * 16;

                int acc_hi[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
                int acc_lo[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
                int sum_a = 0;

                for (int g = 0; g < 4; ++g) {
                    const int l = g * 4;
                    sum_a += (int)yl->lut[g_base + g][15];
                    uint8_t idx16[16];
                    for (int rr = 0; rr < 8; ++rr) {
                        const uint8_t * qptr = W[(row + rr) * nb + ib].qs + q_off;
                        const uint32_t c0 = (qptr[l + 0] >> sh) & 3u;
                        const uint32_t c1 = (qptr[l + 1] >> sh) & 3u;
                        const uint32_t c2 = (qptr[l + 2] >> sh) & 3u;
                        const uint32_t c3 = (qptr[l + 3] >> sh) & 3u;
                        idx16[rr + 0] = (uint8_t)(((c0 >> 1) & 1u) | (((c1 >> 1) & 1u) << 1) | (((c2 >> 1) & 1u) << 2) | (((c3 >> 1) & 1u) << 3));
                        idx16[rr + 8] = (uint8_t)(( c0       & 1u) | (( c1       & 1u) << 1) | (( c2       & 1u) << 2) | (( c3       & 1u) << 3));
                    }
                    int8_t out16[16];
#if defined(__ARM_NEON) && defined(__aarch64__)
                    const int8x16_t tbl = vld1q_s8(yl->lut[g_base + g]);
                    vst1q_s8(out16, vqtbl1q_s8(tbl, vld1q_u8(idx16)));
#else
                    const __m128i tbl = _mm_loadu_si128((const __m128i *)yl->lut[g_base + g]);
                    _mm_storeu_si128((__m128i *)out16, _mm_shuffle_epi8(tbl, _mm_loadu_si128((const __m128i *)idx16)));
#endif
                    for (int rr = 0; rr < 8; ++rr) {
                        acc_hi[rr] += (int)out16[rr + 0];
                        acc_lo[rr] += (int)out16[rr + 8];
                    }
                }

                for (int rr = 0; rr < 8; ++rr) {
                    const block_vq2_h * xr = &W[(row + rr) * nb + ib];
                    const float d    = GGML_CPU_FP16_TO_FP32(xr->d);
                    const float dmin = GGML_CPU_FP16_TO_FP32(xr->dmin);
                    const float dot_q = 0.5f * (float)((acc_hi[rr] << 1) + acc_lo[rr] + 3 * sum_a);
                    const uint8_t sb_byte = xr->scales[sb];
                    bsum[rr] += yl->s_x * (d * (float)(sb_byte & 0x0Fu) * dot_q - dmin * (float)(sb_byte >> 4) * (float)sum_a);
                }
            }
            for (int rr = 0; rr < 8; ++rr) sumf[rr] += bsum[rr];
        }
        for (int rr = 0; rr < 8; ++rr) y[row + rr] = sumf[rr];
    }
#endif

    for (; row < ne01; ++row) {
        const block_vq2_h * xr = W + row * nb;
        float sumf = 0.0f;
        for (int64_t ib = 0; ib < nb; ++ib) {
            const float d    = GGML_CPU_FP16_TO_FP32(xr[ib].d);
            const float dmin = GGML_CPU_FP16_TO_FP32(xr[ib].dmin);
            const block_vedic_lut * yb = x_lut + ib * 8;
            float bsum = 0.0f;
            for (int sb = 0; sb < 16; ++sb) {
                const block_vedic_lut * yl = &yb[sb >> 1];
                const int g_base = (sb & 1) * 4;
                const uint8_t * qptr = xr[ib].qs + (sb >> 2) * 16;
                const int sh = (sb & 3) * 2;
                int acc_hi = 0, acc_lo = 0, sum_a = 0;
                for (int g = 0; g < 4; ++g) {
                    const int l = g * 4;
                    const uint32_t c0 = (qptr[l + 0] >> sh) & 3u;
                    const uint32_t c1 = (qptr[l + 1] >> sh) & 3u;
                    const uint32_t c2 = (qptr[l + 2] >> sh) & 3u;
                    const uint32_t c3 = (qptr[l + 3] >> sh) & 3u;
                    const uint32_t nhi = ((c0 >> 1) & 1u) | (((c1 >> 1) & 1u) << 1) | (((c2 >> 1) & 1u) << 2) | (((c3 >> 1) & 1u) << 3);
                    const uint32_t nlo = ( c0       & 1u) | (( c1       & 1u) << 1) | (( c2       & 1u) << 2) | (( c3       & 1u) << 3);
                    acc_hi += (int)yl->lut[g_base + g][nhi];
                    acc_lo += (int)yl->lut[g_base + g][nlo];
                    sum_a  += (int)yl->lut[g_base + g][15];
                }
                const float dot_q = 0.5f * (float)((acc_hi << 1) + acc_lo + 3 * sum_a);
                const uint8_t sb_byte = xr[ib].scales[sb];
                const float dl = d    * (float)(sb_byte & 0x0Fu);
                const float ml = dmin * (float)(sb_byte >> 4);
                bsum += yl->s_x * (dl * dot_q - ml * (float)sum_a);
            }
            sumf += bsum;
        }
        y[row] = sumf;
    }
}

void vedic_gemv_vq3_h_lut(
        int64_t                 ne00,
        int64_t                 ne01,
        const block_vq3_h     * GGML_RESTRICT W,
        const block_vedic_lut * GGML_RESTRICT x_lut,
        float                 * GGML_RESTRICT y) {
    assert(ne00 % QK_VEDIC == 0);
    const int64_t nb = ne00 / QK_VEDIC;

    int64_t row = 0;
#if (defined(__ARM_NEON) && defined(__aarch64__)) || defined(__SSSE3__)
    for (; row + 5 <= ne01; row += 5) {
        float sumf[5] = { 0, 0, 0, 0, 0 };
        for (int64_t ib = 0; ib < nb; ++ib) {
            const block_vedic_lut * yb = x_lut + ib * 8;
            float bsum[5] = { 0, 0, 0, 0, 0 };
            for (int sb = 0; sb < 16; ++sb) {
                const block_vedic_lut * yl = &yb[sb >> 1];
                const int g_base = (sb & 1) * 4;
                const int sh     = (sb & 3) * 2;
                const int qlo_off = (sb >> 2) * 16;
                const int qhi_off = (sb >> 3) * 16;
                const int bit     = sb & 7;

                int ap2[5] = { 0, 0, 0, 0, 0 };
                int ap1[5] = { 0, 0, 0, 0, 0 };
                int ap0[5] = { 0, 0, 0, 0, 0 };
                int sum_a = 0;

                for (int g = 0; g < 4; ++g) {
                    const int l = g * 4;
                    sum_a += (int)yl->lut[g_base + g][15];
                    uint8_t idx16[16];
                    idx16[15] = 0;
                    for (int rr = 0; rr < 5; ++rr) {
                        const uint8_t * qlo = W[(row + rr) * nb + ib].qs_lo + qlo_off;
                        const uint8_t * qhi = W[(row + rr) * nb + ib].qs_hi + qhi_off;
                        uint32_t np2 = 0, np1 = 0, np0 = 0;
                        for (int k = 0; k < 4; ++k) {
                            const uint32_t c0 = ((qlo[l + k] >> sh) & 3u) | (((qhi[l + k] >> bit) & 1u) << 2);
                            np2 |= ((c0 >> 2) & 1u) << k;
                            np1 |= ((c0 >> 1) & 1u) << k;
                            np0 |= ( c0       & 1u) << k;
                        }
                        idx16[rr +  0] = (uint8_t)np2;
                        idx16[rr +  5] = (uint8_t)np1;
                        idx16[rr + 10] = (uint8_t)np0;
                    }
                    int8_t out16[16];
#if defined(__ARM_NEON) && defined(__aarch64__)
                    const int8x16_t tbl = vld1q_s8(yl->lut[g_base + g]);
                    vst1q_s8(out16, vqtbl1q_s8(tbl, vld1q_u8(idx16)));
#else
                    const __m128i tbl = _mm_loadu_si128((const __m128i *)yl->lut[g_base + g]);
                    _mm_storeu_si128((__m128i *)out16, _mm_shuffle_epi8(tbl, _mm_loadu_si128((const __m128i *)idx16)));
#endif
                    for (int rr = 0; rr < 5; ++rr) {
                        ap2[rr] += (int)out16[rr +  0];
                        ap1[rr] += (int)out16[rr +  5];
                        ap0[rr] += (int)out16[rr + 10];
                    }
                }

                for (int rr = 0; rr < 5; ++rr) {
                    const block_vq3_h * xr = &W[(row + rr) * nb + ib];
                    const float d    = GGML_CPU_FP16_TO_FP32(xr->d);
                    const float dmin = GGML_CPU_FP16_TO_FP32(xr->dmin);
                    const float dot_q = 0.5f * (float)((ap2[rr] << 2) + (ap1[rr] << 1) + ap0[rr] + 7 * sum_a);
                    const uint8_t sb_byte = xr->scales[sb];
                    bsum[rr] += yl->s_x * (d * (float)(sb_byte & 0x0Fu) * dot_q - dmin * (float)(sb_byte >> 4) * (float)sum_a);
                }
            }
            for (int rr = 0; rr < 5; ++rr) sumf[rr] += bsum[rr];
        }
        for (int rr = 0; rr < 5; ++rr) y[row + rr] = sumf[rr];
    }
#endif

    for (; row < ne01; ++row) {
        const block_vq3_h * xr = W + row * nb;
        float sumf = 0.0f;
        for (int64_t ib = 0; ib < nb; ++ib) {
            const float d    = GGML_CPU_FP16_TO_FP32(xr[ib].d);
            const float dmin = GGML_CPU_FP16_TO_FP32(xr[ib].dmin);
            const block_vedic_lut * yb = x_lut + ib * 8;
            float bsum = 0.0f;
            for (int sb = 0; sb < 16; ++sb) {
                const block_vedic_lut * yl = &yb[sb >> 1];
                const int g_base = (sb & 1) * 4;
                const uint8_t * qlo = xr[ib].qs_lo + (sb >> 2) * 16;
                const int sh  = (sb & 3) * 2;
                const uint8_t * qhi = xr[ib].qs_hi + (sb >> 3) * 16;
                const int bit = sb & 7;
                int ap2 = 0, ap1 = 0, ap0 = 0, sum_a = 0;
                for (int g = 0; g < 4; ++g) {
                    const int l = g * 4;
                    uint32_t np2 = 0, np1 = 0, np0 = 0;
                    for (int k = 0; k < 4; ++k) {
                        const uint32_t c0 = ((qlo[l + k] >> sh) & 3u) | (((qhi[l + k] >> bit) & 1u) << 2);
                        np2 |= ((c0 >> 2) & 1u) << k;
                        np1 |= ((c0 >> 1) & 1u) << k;
                        np0 |= ( c0       & 1u) << k;
                    }
                    ap2   += (int)yl->lut[g_base + g][np2];
                    ap1   += (int)yl->lut[g_base + g][np1];
                    ap0   += (int)yl->lut[g_base + g][np0];
                    sum_a += (int)yl->lut[g_base + g][15];
                }
                const float dot_q = 0.5f * (float)((ap2 << 2) + (ap1 << 1) + ap0 + 7 * sum_a);
                const uint8_t sb_byte = xr[ib].scales[sb];
                const float dl = d    * (float)(sb_byte & 0x0Fu);
                const float ml = dmin * (float)(sb_byte >> 4);
                bsum += yl->s_x * (dl * dot_q - ml * (float)sum_a);
            }
            sumf += bsum;
        }
        y[row] = sumf;
    }
}

// ---------------------------------------------------------------------------
// Vilokanam Column-Major Sparse FFN AXPY Kernel (VQ2_S: 1x16B load = 64 weights!)
//   Universal ARM64 NEON + x86-64 AVX2 register-pinned strip accumulators
// ---------------------------------------------------------------------------

int64_t vedic_sparse_axpy_vq2_s(
        int64_t                 n_out,
        int64_t                 n_in,
        const block_vq2_s_col * GGML_RESTRICT W_col,
        const float           * GGML_RESTRICT h,
        float                   tau,
        float                 * GGML_RESTRICT y,
        int64_t                 strip_start,
        int64_t                 strip_end) {
    assert(n_out % QK_VQ2_S == 0);
    const int64_t n_strips = n_out / QK_VQ2_S;
    if (strip_start < 0) strip_start = 0;
    if (strip_end > n_strips) strip_end = n_strips;
    if (strip_start >= strip_end) {
        return 0;
    }

    memset(y + strip_start * QK_VQ2_S, 0, (size_t)(strip_end - strip_start) * QK_VQ2_S * sizeof(float));

    int32_t stack_idx[4096];
    float   stack_val[4096];
    int32_t * active_idx = stack_idx;
    float   * active_val = stack_val;
    int heap_alloc = 0;
    if (n_in > 4096) {
        active_idx = (int32_t *)malloc((size_t)n_in * sizeof(int32_t));
        active_val = (float   *)malloc((size_t)n_in * sizeof(float));
        heap_alloc = 1;
    }

    int64_t n_active = 0;
    if (tau > 0.0f) {
        for (int64_t j = 0; j < n_in; ++j) {
            const float hj = h[j];
            if (fabsf(hj) >= tau) {
                active_idx[n_active] = (int32_t)j;
                active_val[n_active] = hj;
                ++n_active;
            }
        }
    } else {
        for (int64_t j = 0; j < n_in; ++j) {
            const float hj = h[j];
            if (hj != 0.0f) {
                active_idx[n_active] = (int32_t)j;
                active_val[n_active] = hj;
                ++n_active;
            }
        }
    }

#if defined(__ARM_NEON) && defined(__aarch64__)
    const uint8x16_t m3 = vdupq_n_u8(0x03);
    const int8x16_t  v3 = vdupq_n_s8(3);

    for (int64_t s = strip_start; s < strip_end; ++s) {
        float32x4_t a0  = vdupq_n_f32(0.0f), a1  = vdupq_n_f32(0.0f), a2  = vdupq_n_f32(0.0f), a3  = vdupq_n_f32(0.0f);
        float32x4_t a4  = vdupq_n_f32(0.0f), a5  = vdupq_n_f32(0.0f), a6  = vdupq_n_f32(0.0f), a7  = vdupq_n_f32(0.0f);
        float32x4_t a8  = vdupq_n_f32(0.0f), a9  = vdupq_n_f32(0.0f), a10 = vdupq_n_f32(0.0f), a11 = vdupq_n_f32(0.0f);
        float32x4_t a12 = vdupq_n_f32(0.0f), a13 = vdupq_n_f32(0.0f), a14 = vdupq_n_f32(0.0f), a15 = vdupq_n_f32(0.0f);

        for (int64_t k = 0; k < n_active; ++k) {
            const block_vq2_s_col * blk = &W_col[(int64_t)active_idx[k] * n_strips + s];
            const float32x4_t vs = vdupq_n_f32(active_val[k] * GGML_CPU_FP16_TO_FP32(blk->d));
            const uint8x16_t  q  = vld1q_u8(blk->qs);

            #define VEDIC_AXPY16_REG(U8_CODE, R0, R1, R2, R3)                                              \
                do {                                                                                       \
                    const int8x16_t _w  = vsubq_s8(vreinterpretq_s8_u8(vshlq_n_u8((U8_CODE), 1)), v3);     \
                    const int16x8_t _lo = vmovl_s8(vget_low_s8(_w));                                       \
                    const int16x8_t _hi = vmovl_high_s8(_w);                                               \
                    (R0) = vfmaq_f32((R0), vs, vcvtq_f32_s32(vmovl_s16(vget_low_s16(_lo))));               \
                    (R1) = vfmaq_f32((R1), vs, vcvtq_f32_s32(vmovl_high_s16(_lo)));                        \
                    (R2) = vfmaq_f32((R2), vs, vcvtq_f32_s32(vmovl_s16(vget_low_s16(_hi))));               \
                    (R3) = vfmaq_f32((R3), vs, vcvtq_f32_s32(vmovl_high_s16(_hi)));                        \
                } while (0)

            VEDIC_AXPY16_REG(vandq_u8(q, m3),                a0,  a1,  a2,  a3);
            VEDIC_AXPY16_REG(vandq_u8(vshrq_n_u8(q, 2), m3), a4,  a5,  a6,  a7);
            VEDIC_AXPY16_REG(vandq_u8(vshrq_n_u8(q, 4), m3), a8,  a9,  a10, a11);
            VEDIC_AXPY16_REG(vshrq_n_u8(q, 6),               a12, a13, a14, a15);
            #undef VEDIC_AXPY16_REG
        }

        float * ys = y + s * QK_VQ2_S;
        vst1q_f32(ys +  0, a0);  vst1q_f32(ys +  4, a1);  vst1q_f32(ys +  8, a2);  vst1q_f32(ys + 12, a3);
        vst1q_f32(ys + 16, a4);  vst1q_f32(ys + 20, a5);  vst1q_f32(ys + 24, a6);  vst1q_f32(ys + 28, a7);
        vst1q_f32(ys + 32, a8);  vst1q_f32(ys + 36, a9);  vst1q_f32(ys + 40, a10); vst1q_f32(ys + 44, a11);
        vst1q_f32(ys + 48, a12); vst1q_f32(ys + 52, a13); vst1q_f32(ys + 56, a14); vst1q_f32(ys + 60, a15);
    }
#elif defined(__AVX2__)
    const __m128i m3_128 = _mm_set1_epi8(0x03);
    const __m256  v2_f   = _mm256_set1_ps(2.0f);
    const __m256  v3_f   = _mm256_set1_ps(3.0f);

    // Pin all 64 strip outputs in 8 x __m256 registers across all active columns!
    for (int64_t s = strip_start; s < strip_end; ++s) {
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        __m256 a4 = _mm256_setzero_ps(), a5 = _mm256_setzero_ps();
        __m256 a6 = _mm256_setzero_ps(), a7 = _mm256_setzero_ps();

        for (int64_t k = 0; k < n_active; ++k) {
            const block_vq2_s_col * blk = &W_col[(int64_t)active_idx[k] * n_strips + s];
            const __m256  vs = _mm256_set1_ps(active_val[k] * GGML_CPU_FP16_TO_FP32(blk->d));
            const __m128i q  = _mm_loadu_si128((const __m128i *)blk->qs);

            #define VEDIC_AXPY16_AVX2(U128, R0, R1)                                                                \
                do {                                                                                               \
                    const __m128i _u = (U128);                                                                     \
                    const __m256 _w0 = VEDIC_MM256_FMSUB_PS(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_u)), v2_f, v3_f); \
                    const __m256 _w1 = VEDIC_MM256_FMSUB_PS(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(_u, 8))), v2_f, v3_f); \
                    (R0) = VEDIC_MM256_FMADD_PS(vs, _w0, (R0));                                                    \
                    (R1) = VEDIC_MM256_FMADD_PS(vs, _w1, (R1));                                                    \
                } while (0)

            VEDIC_AXPY16_AVX2(_mm_and_si128(q, m3_128),                    a0, a1);
            VEDIC_AXPY16_AVX2(_mm_and_si128(_mm_srli_epi16(q, 2), m3_128), a2, a3);
            VEDIC_AXPY16_AVX2(_mm_and_si128(_mm_srli_epi16(q, 4), m3_128), a4, a5);
            VEDIC_AXPY16_AVX2(_mm_and_si128(_mm_srli_epi16(q, 6), m3_128), a6, a7);
            #undef VEDIC_AXPY16_AVX2
        }

        float * ys = y + s * QK_VQ2_S;
        _mm256_storeu_ps(ys +  0, a0); _mm256_storeu_ps(ys +  8, a1);
        _mm256_storeu_ps(ys + 16, a2); _mm256_storeu_ps(ys + 24, a3);
        _mm256_storeu_ps(ys + 32, a4); _mm256_storeu_ps(ys + 40, a5);
        _mm256_storeu_ps(ys + 48, a6); _mm256_storeu_ps(ys + 56, a7);
    }
#else
    for (int64_t k = 0; k < n_active; ++k) {
        const block_vq2_s_col * col = W_col + (int64_t)active_idx[k] * n_strips;
        const float hj = active_val[k];
        for (int64_t s = strip_start; s < strip_end; ++s) {
            const block_vq2_s_col * blk = &col[s];
            const float scale = hj * GGML_CPU_FP16_TO_FP32(blk->d);
            float * ys = y + s * QK_VQ2_S;
            for (int lane = 0; lane < 16; ++lane) {
                const uint8_t b = blk->qs[lane];
                ys[ 0 + lane] += scale * (float)(2 * (int)((b >> 0) & 3u) - 3);
                ys[16 + lane] += scale * (float)(2 * (int)((b >> 2) & 3u) - 3);
                ys[32 + lane] += scale * (float)(2 * (int)((b >> 4) & 3u) - 3);
                ys[48 + lane] += scale * (float)(2 * (int)((b >> 6) & 3u) - 3);
            }
        }
    }
#endif
    if (heap_alloc) {
        free(active_idx);
        free(active_val);
    }
    return n_active;
}
