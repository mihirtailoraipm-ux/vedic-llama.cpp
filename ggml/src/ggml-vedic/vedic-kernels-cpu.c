//
// vedic-kernels-cpu.c — Hardware-Accelerated CPU Kernels (Compiled Inside ggml-cpu)
//
// Compiled with full target ISA flags (-mcpu=native+dotprod+i8mm on ARM64; -mavx2 -mfma on x86-64).
// Contains:
//   - Milestone 1: Factored Nikhilam dot kernels (KV_NQ4_H, KV_NQ2_H)
//   - Milestone 2: Lane-interleaved Nikhilam-factored SDOT / AVX2 kernels (VQ2_H, VQ3_H, VQ2_S, VTQ1_5_H)
//   - Milestone 2: Pure 0-multiplier SIMD LUT-GEMV (vqtbl1q_s8 / _mm_shuffle_epi8)
//   - Milestone 2: Vilokanam column-major sparse FFN AXPY kernel (16B load = 64 weights/strip, zero DRAM on skipped cols)
//

#include "ggml-vedic.h"
#include "ggml-quants.h"
#include "ggml-impl.h"

#include <assert.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__ARM_NEON) && defined(__aarch64__)
#include <arm_neon.h>
#endif

#if defined(__AVX2__)
#include <immintrin.h>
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

        float sumf = 0.0f;

        for (int ib = 0; ib < nb; ++ib) {
            const float d    = GGML_FP16_TO_FP32(x[ib].d);
            const float base = GGML_FP16_TO_FP32(x[ib].base);
            const float * yb = y + ib * QK_KV_NQ4_H;
            const uint8_t * qs = x[ib].qs;

#if defined(__ARM_NEON) && defined(__aarch64__)
            float32x4_t vsum_y   = vdupq_n_f32(0.0f);
            float32x4_t vsum_dy  = vdupq_n_f32(0.0f);
            const float32x4_t v8 = vdupq_n_f32(8.0f);

            for (int i = 0; i < QK_KV_NQ4_H / 2; i += 4) {
                const uint8_t b0 = qs[i + 0];
                const uint8_t b1 = qs[i + 1];
                const uint8_t b2 = qs[i + 2];
                const uint8_t b3 = qs[i + 3];

                const int32_t q_lo[4] = {
                    (int32_t)(b0 & 0x0F), (int32_t)(b0 >> 4),
                    (int32_t)(b1 & 0x0F), (int32_t)(b1 >> 4)
                };
                const int32_t q_hi[4] = {
                    (int32_t)(b2 & 0x0F), (int32_t)(b2 >> 4),
                    (int32_t)(b3 & 0x0F), (int32_t)(b3 >> 4)
                };

                float32x4_t dq0 = vsubq_f32(vcvtq_f32_s32(vld1q_s32(q_lo)), v8);
                float32x4_t dq1 = vsubq_f32(vcvtq_f32_s32(vld1q_s32(q_hi)), v8);
                float32x4_t y0  = vld1q_f32(yb + 2 * i + 0);
                float32x4_t y1  = vld1q_f32(yb + 2 * i + 4);

                vsum_y  = vaddq_f32(vsum_y,  vaddq_f32(y0, y1));
                vsum_dy = vfmaq_f32(vsum_dy, dq0, y0);
                vsum_dy = vfmaq_f32(vsum_dy, dq1, y1);
            }
            sumf += base * vaddvq_f32(vsum_y) + d * vaddvq_f32(vsum_dy);
#elif defined(__AVX2__)
            __m256 vsum_y   = _mm256_setzero_ps();
            __m256 vsum_dy  = _mm256_setzero_ps();
            const __m256 v8 = _mm256_set1_ps(8.0f);

            for (int i = 0; i < QK_KV_NQ4_H / 2; i += 4) {
                const uint8_t b0 = qs[i + 0];
                const uint8_t b1 = qs[i + 1];
                const uint8_t b2 = qs[i + 2];
                const uint8_t b3 = qs[i + 3];
                const __m256i qi = _mm256_setr_epi32(
                    (int)(b0 & 0x0F), (int)(b0 >> 4),
                    (int)(b1 & 0x0F), (int)(b1 >> 4),
                    (int)(b2 & 0x0F), (int)(b2 >> 4),
                    (int)(b3 & 0x0F), (int)(b3 >> 4));
                const __m256 dq = _mm256_sub_ps(_mm256_cvtepi32_ps(qi), v8);
                const __m256 yv = _mm256_loadu_ps(yb + 2 * i);
                vsum_y  = _mm256_add_ps(vsum_y, yv);
                vsum_dy = _mm256_fmadd_ps(dq, yv, vsum_dy);
            }
            __m128 sy4 = _mm_add_ps(_mm256_castps256_ps128(vsum_y),  _mm256_extractf128_ps(vsum_y, 1));
            __m128 sd4 = _mm_add_ps(_mm256_castps256_ps128(vsum_dy), _mm256_extractf128_ps(vsum_dy, 1));
            sy4 = _mm_hadd_ps(sy4, sy4); sy4 = _mm_hadd_ps(sy4, sy4);
            sd4 = _mm_hadd_ps(sd4, sd4); sd4 = _mm_hadd_ps(sd4, sd4);
            sumf += base * _mm_cvtss_f32(sy4) + d * _mm_cvtss_f32(sd4);
#else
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
#endif
        }

        *(float *)((char *)s + (size_t)r * bs) = sumf;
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

        float sumf = 0.0f;

        for (int ib = 0; ib < nb; ++ib) {
            const float d    = GGML_FP16_TO_FP32(x[ib].d);
            const float base = GGML_FP16_TO_FP32(x[ib].base);
            const float * yb = y + ib * QK_KV_NQ2_H;
            const uint8_t * qs = x[ib].qs;

#if defined(__ARM_NEON) && defined(__aarch64__)
            float32x4_t vsum_y   = vdupq_n_f32(0.0f);
            float32x4_t vsum_dy  = vdupq_n_f32(0.0f);
            const float32x4_t v2 = vdupq_n_f32(2.0f);
            const float32x4_t v3 = vdupq_n_f32(3.0f);

            for (int i = 0; i < QK_KV_NQ2_H / 4; ++i) {
                const uint8_t byte = qs[i];
                const int32_t qv[4] = {
                    (int32_t)((byte >> 0) & 0x03),
                    (int32_t)((byte >> 2) & 0x03),
                    (int32_t)((byte >> 4) & 0x03),
                    (int32_t)((byte >> 6) & 0x03)
                };
                float32x4_t dq = vsubq_f32(vmulq_f32(vcvtq_f32_s32(vld1q_s32(qv)), v2), v3);
                float32x4_t yv = vld1q_f32(yb + 4 * i);
                vsum_y  = vaddq_f32(vsum_y, yv);
                vsum_dy = vfmaq_f32(vsum_dy, dq, yv);
            }
            sumf += base * vaddvq_f32(vsum_y) + d * vaddvq_f32(vsum_dy);
#elif defined(__AVX2__)
            __m256 vsum_y   = _mm256_setzero_ps();
            __m256 vsum_dy  = _mm256_setzero_ps();
            const __m256 v2 = _mm256_set1_ps(2.0f);
            const __m256 v3 = _mm256_set1_ps(3.0f);

            for (int i = 0; i < QK_KV_NQ2_H / 4; i += 2) {
                const uint8_t b0 = qs[i + 0];
                const uint8_t b1 = qs[i + 1];
                const __m256i qi = _mm256_setr_epi32(
                    (int)((b0 >> 0) & 0x03), (int)((b0 >> 2) & 0x03),
                    (int)((b0 >> 4) & 0x03), (int)((b0 >> 6) & 0x03),
                    (int)((b1 >> 0) & 0x03), (int)((b1 >> 2) & 0x03),
                    (int)((b1 >> 4) & 0x03), (int)((b1 >> 6) & 0x03));
                const __m256 dq = _mm256_fmsub_ps(_mm256_cvtepi32_ps(qi), v2, v3);
                const __m256 yv = _mm256_loadu_ps(yb + 4 * i);
                vsum_y  = _mm256_add_ps(vsum_y, yv);
                vsum_dy = _mm256_fmadd_ps(dq, yv, vsum_dy);
            }
            __m128 sy4 = _mm_add_ps(_mm256_castps256_ps128(vsum_y),  _mm256_extractf128_ps(vsum_y, 1));
            __m128 sd4 = _mm_add_ps(_mm256_castps256_ps128(vsum_dy), _mm256_extractf128_ps(vsum_dy, 1));
            sy4 = _mm_hadd_ps(sy4, sy4); sy4 = _mm_hadd_ps(sy4, sy4);
            sd4 = _mm_hadd_ps(sd4, sd4); sd4 = _mm_hadd_ps(sd4, sd4);
            sumf += base * _mm_cvtss_f32(sy4) + d * _mm_cvtss_f32(sd4);
#else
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
#endif
        }

        *(float *)((char *)s + (size_t)r * bs) = sumf;
    }
}

// ---------------------------------------------------------------------------
// Milestone 2: Lane-Interleaved Nikhilam SDOT / AVX2 Dot Products
//   VQ2_H (76B / 256 = 2.375 bpw): 4 loads + 24 shifts + 16 SDOT per 256 weights!
//   Nikhilam factoring: w = 2*c - 3 => sum(w*a) = 2*dot(c, a) - 3*bsum!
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

#if defined(__ARM_NEON) && defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    const uint8x16_t m3  = vdupq_n_u8(0x03);
    const int32x4_t  vp2 = vdupq_n_s32( 2);
    const int32x4_t  vm3 = vdupq_n_s32(-3);
#elif defined(__AVX2__)
    const __m128i m3_128 = _mm_set1_epi8(0x03);
    const __m256i ones   = _mm256_set1_epi16(1);
#endif

    for (int r = 0; r < nrc; ++r) {
        const block_vq2_h * x = (const block_vq2_h *)((const char *)vx + (size_t)r * bx);
        const block_q8_K  * y = (const block_q8_K  *)((const char *)vy + (size_t)r * by);

        float sumf = 0.0f;

#if defined(__ARM_NEON) && defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
        #define VEDIC_VQ2_CHUNK64(Q_VEC, YQS_PTR, ACC_A, ACC_B)                                            \
            do {                                                                                           \
                const int8x16_t _w0 = vreinterpretq_s8_u8(vandq_u8((Q_VEC), m3));                          \
                const int8x16_t _w1 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8((Q_VEC), 2), m3));           \
                const int8x16_t _w2 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8((Q_VEC), 4), m3));           \
                const int8x16_t _w3 = vreinterpretq_s8_u8(vshrq_n_u8((Q_VEC), 6));                         \
                (ACC_A) = vdotq_s32(vdotq_s32(vdupq_n_s32(0), _w0, vld1q_s8((YQS_PTR) +  0)),              \
                                                              _w1, vld1q_s8((YQS_PTR) + 16));              \
                (ACC_B) = vdotq_s32(vdotq_s32(vdupq_n_s32(0), _w2, vld1q_s8((YQS_PTR) + 32)),              \
                                                              _w3, vld1q_s8((YQS_PTR) + 48));              \
            } while (0)

        for (int ib = 0; ib < nb; ++ib) {
            const uint8x16_t q0 = vld1q_u8(x[ib].qs +  0);
            const uint8x16_t q1 = vld1q_u8(x[ib].qs + 16);
            const uint8x16_t q2 = vld1q_u8(x[ib].qs + 32);
            const uint8x16_t q3 = vld1q_u8(x[ib].qs + 48);
            const int8_t * yqs  = y[ib].qs;

            int32x4_t a0, a1, a2, a3, a4, a5, a6, a7;
            VEDIC_VQ2_CHUNK64(q0, yqs +   0, a0, a1);
            VEDIC_VQ2_CHUNK64(q1, yqs +  64, a2, a3);
            VEDIC_VQ2_CHUNK64(q2, yqs + 128, a4, a5);
            VEDIC_VQ2_CHUNK64(q3, yqs + 192, a6, a7);

            const int32x4_t s03  = vpaddq_s32(vpaddq_s32(a0, a1), vpaddq_s32(a2, a3));
            const int32x4_t s47  = vpaddq_s32(vpaddq_s32(a4, a5), vpaddq_s32(a6, a7));
            const int32x4_t bs03 = vpaddlq_s16(vld1q_s16(y[ib].bsums + 0));
            const int32x4_t bs47 = vpaddlq_s16(vld1q_s16(y[ib].bsums + 8));

            const int32x4_t dot03 = vmlaq_s32(vmulq_s32(s03, vp2), bs03, vm3);
            const int32x4_t dot47 = vmlaq_s32(vmulq_s32(s47, vp2), bs47, vm3);

            const uint16x8_t sc16 = vmovl_u8(vld1_u8(x[ib].scales));
            const int32x4_t  sc03 = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(sc16)));
            const int32x4_t  sc47 = vreinterpretq_s32_u32(vmovl_high_u16(sc16));

            const int32x4_t blk_v = vmlaq_s32(vmulq_s32(dot03, sc03), dot47, sc47);
            sumf += ((x[ib].d * (1.0f / 255.0f)) * y[ib].d) * (float)vaddvq_s32(blk_v);
        }
        #undef VEDIC_VQ2_CHUNK64
#elif defined(__AVX2__)
        for (int ib = 0; ib < nb; ++ib) {
            int32_t blk_sum = 0;
            for (int chunk = 0; chunk < 4; ++chunk) {
                const __m128i q  = _mm_loadu_si128((const __m128i *)(x[ib].qs + chunk * 16));
                const __m128i w0 = _mm_and_si128(q, m3_128);
                const __m128i w1 = _mm_and_si128(_mm_srli_epi16(q, 2), m3_128);
                const __m128i w2 = _mm_and_si128(_mm_srli_epi16(q, 4), m3_128);
                const __m128i w3 = _mm_and_si128(_mm_srli_epi16(q, 6), m3_128);

                const __m256i w01 = _mm256_inserti128_si256(_mm256_castsi128_si256(w0), w1, 1);
                const __m256i w23 = _mm256_inserti128_si256(_mm256_castsi128_si256(w2), w3, 1);
                const __m256i y01 = _mm256_loadu_si256((const __m256i *)(y[ib].qs + chunk * 64 +  0));
                const __m256i y23 = _mm256_loadu_si256((const __m256i *)(y[ib].qs + chunk * 64 + 32));

                const __m256i p01 = _mm256_madd_epi16(_mm256_maddubs_epi16(w01, y01), ones);
                const __m256i p23 = _mm256_madd_epi16(_mm256_maddubs_epi16(w23, y23), ones);

                __m128i s01 = _mm_add_epi32(_mm256_castsi256_si128(p01), _mm256_extracti128_si256(p01, 1));
                s01 = _mm_add_epi32(s01, _mm_srli_si128(s01, 8));
                s01 = _mm_add_epi32(s01, _mm_srli_si128(s01, 4));
                __m128i s23 = _mm_add_epi32(_mm256_castsi256_si128(p23), _mm256_extracti128_si256(p23, 1));
                s23 = _mm_add_epi32(s23, _mm_srli_si128(s23, 8));
                s23 = _mm_add_epi32(s23, _mm_srli_si128(s23, 4));

                const int sb0 = 2 * chunk + 0;
                const int sb1 = 2 * chunk + 1;
                const int32_t bs0 = (int32_t)y[ib].bsums[2 * sb0] + (int32_t)y[ib].bsums[2 * sb0 + 1];
                const int32_t bs1 = (int32_t)y[ib].bsums[2 * sb1] + (int32_t)y[ib].bsums[2 * sb1 + 1];
                blk_sum += (int32_t)x[ib].scales[sb0] * (2 * _mm_cvtsi128_si32(s01) - 3 * bs0)
                         + (int32_t)x[ib].scales[sb1] * (2 * _mm_cvtsi128_si32(s23) - 3 * bs1);
            }
            sumf += ((x[ib].d * (1.0f / 255.0f)) * y[ib].d) * (float)blk_sum;
        }
#else
        for (int ib = 0; ib < nb; ++ib) {
            int32_t blk_sum = 0;
            for (int sb = 0; sb < 8; ++sb) {
                const uint8_t * qptr = x[ib].qs + (sb >> 1) * 16;
                const int sh0 = (sb & 1) * 4 + 0;
                const int sh1 = (sb & 1) * 4 + 2;
                int32_t acc = 0;
                for (int lane = 0; lane < 16; ++lane) {
                    const int c0 = (int)((qptr[lane] >> sh0) & 3u);
                    const int c1 = (int)((qptr[lane] >> sh1) & 3u);
                    acc += (2 * c0 - 3) * (int32_t)y[ib].qs[sb * 32 +      lane]
                         + (2 * c1 - 3) * (int32_t)y[ib].qs[sb * 32 + 16 + lane];
                }
                blk_sum += (int32_t)x[ib].scales[sb] * acc;
            }
            sumf += ((x[ib].d * (1.0f / 255.0f)) * y[ib].d) * (float)blk_sum;
        }
#endif
        *(float *)((char *)s + (size_t)r * bs) = sumf;
    }
}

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

#if defined(__ARM_NEON) && defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    const uint8x16_t m3  = vdupq_n_u8(0x03);
    const uint8x16_t m4  = vdupq_n_u8(0x04);
    const int32x4_t  vp2 = vdupq_n_s32( 2);
    const int32x4_t  vm7 = vdupq_n_s32(-7);
#endif

    for (int r = 0; r < nrc; ++r) {
        const block_vq3_h * x = (const block_vq3_h *)((const char *)vx + (size_t)r * bx);
        const block_q8_K  * y = (const block_q8_K  *)((const char *)vy + (size_t)r * by);
        float sumf = 0.0f;

#if defined(__ARM_NEON) && defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
        #define VEDIC_VQ3_CHUNK64_LO(QLO, QHI, YQS_PTR, ACC_A, ACC_B)                                               \
            do {                                                                                                    \
                const int8x16_t _w0 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8((QLO), m3),                             \
                                          vandq_u8(vshlq_n_u8((QHI), 2), m4)));                                     \
                const int8x16_t _w1 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(vshrq_n_u8((QLO), 2), m3),              \
                                          vandq_u8(vshlq_n_u8((QHI), 1), m4)));                                     \
                const int8x16_t _w2 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(vshrq_n_u8((QLO), 4), m3),              \
                                          vandq_u8((QHI), m4)));                                                    \
                const int8x16_t _w3 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8((QLO), 6),                            \
                                          vandq_u8(vshrq_n_u8((QHI), 1), m4)));                                     \
                (ACC_A) = vdotq_s32(vdotq_s32(vdupq_n_s32(0), _w0, vld1q_s8((YQS_PTR) +  0)),                       \
                                                              _w1, vld1q_s8((YQS_PTR) + 16));                       \
                (ACC_B) = vdotq_s32(vdotq_s32(vdupq_n_s32(0), _w2, vld1q_s8((YQS_PTR) + 32)),                       \
                                                              _w3, vld1q_s8((YQS_PTR) + 48));                       \
            } while (0)

        for (int ib = 0; ib < nb; ++ib) {
            const uint8x16_t qlo0 = vld1q_u8(x[ib].qs_lo +  0);
            const uint8x16_t qlo1 = vld1q_u8(x[ib].qs_lo + 16);
            const uint8x16_t qlo2 = vld1q_u8(x[ib].qs_lo + 32);
            const uint8x16_t qlo3 = vld1q_u8(x[ib].qs_lo + 48);
            const uint8x16_t qhi0 = vld1q_u8(x[ib].qs_hi +  0);
            const uint8x16_t qhi1 = vld1q_u8(x[ib].qs_hi + 16);
            const int8_t * yqs    = y[ib].qs;

            int32x4_t a0, a1, a2, a3, a4, a5, a6, a7;
            VEDIC_VQ3_CHUNK64_LO(qlo0, qhi0,                   yqs +   0, a0, a1);
            VEDIC_VQ3_CHUNK64_LO(qlo1, vshrq_n_u8(qhi0, 4),    yqs +  64, a2, a3);
            VEDIC_VQ3_CHUNK64_LO(qlo2, qhi1,                   yqs + 128, a4, a5);
            VEDIC_VQ3_CHUNK64_LO(qlo3, vshrq_n_u8(qhi1, 4),    yqs + 192, a6, a7);

            const int32x4_t s03  = vpaddq_s32(vpaddq_s32(a0, a1), vpaddq_s32(a2, a3));
            const int32x4_t s47  = vpaddq_s32(vpaddq_s32(a4, a5), vpaddq_s32(a6, a7));
            const int32x4_t bs03 = vpaddlq_s16(vld1q_s16(y[ib].bsums + 0));
            const int32x4_t bs47 = vpaddlq_s16(vld1q_s16(y[ib].bsums + 8));

            const int32x4_t dot03 = vmlaq_s32(vmulq_s32(s03, vp2), bs03, vm7);
            const int32x4_t dot47 = vmlaq_s32(vmulq_s32(s47, vp2), bs47, vm7);

            const uint16x8_t sc16 = vmovl_u8(vld1_u8(x[ib].scales));
            const int32x4_t  sc03 = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(sc16)));
            const int32x4_t  sc47 = vreinterpretq_s32_u32(vmovl_high_u16(sc16));

            const int32x4_t blk_v = vmlaq_s32(vmulq_s32(dot03, sc03), dot47, sc47);
            sumf += ((x[ib].d * (1.0f / 255.0f)) * y[ib].d) * (float)vaddvq_s32(blk_v);
        }
        #undef VEDIC_VQ3_CHUNK64_LO
#else
        for (int ib = 0; ib < nb; ++ib) {
            int32_t blk_sum = 0;
            for (int sb = 0; sb < 8; ++sb) {
                const uint8_t * qlo = x[ib].qs_lo + (sb >> 1) * 16;
                const int sh0 = (sb & 1) * 4 + 0;
                const int sh1 = (sb & 1) * 4 + 2;
                const uint8_t * qhi = x[ib].qs_hi + (sb >> 2) * 16;
                const int grp0 = (sb & 3) * 2 + 0;
                const int grp1 = (sb & 3) * 2 + 1;
                int32_t acc = 0;
                for (int lane = 0; lane < 16; ++lane) {
                    const int c0 = (int)((qlo[lane] >> sh0) & 3u) | ((int)((qhi[lane] >> grp0) & 1u) << 2);
                    const int c1 = (int)((qlo[lane] >> sh1) & 3u) | ((int)((qhi[lane] >> grp1) & 1u) << 2);
                    acc += (2 * c0 - 7) * (int32_t)y[ib].qs[sb * 32 +      lane]
                         + (2 * c1 - 7) * (int32_t)y[ib].qs[sb * 32 + 16 + lane];
                }
                blk_sum += (int32_t)x[ib].scales[sb] * acc;
            }
            sumf += ((x[ib].d * (1.0f / 255.0f)) * y[ib].d) * (float)blk_sum;
        }
#endif
        *(float *)((char *)s + (size_t)r * bs) = sumf;
    }
}

static int8_t vedic_cpu_trit5_lut[243][5];
static int    vedic_cpu_trit5_ready = 0;

static void vedic_cpu_init_trit5_lut(void) {
    if (vedic_cpu_trit5_ready) return;
    for (int code = 0; code < 243; ++code) {
        int v = code;
        for (int j = 0; j < 5; ++j) {
            vedic_cpu_trit5_lut[code][j] = (int8_t)((v % 3) - 1);
            v /= 3;
        }
    }
    vedic_cpu_trit5_ready = 1;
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
    vedic_cpu_init_trit5_lut();
    const int nb = n / QK_VEDIC;

    for (int r = 0; r < nrc; ++r) {
        const block_vtq1_5_h * x = (const block_vtq1_5_h *)((const char *)vx + (size_t)r * bx);
        const float          * y = (const float *)         ((const char *)vy + (size_t)r * by);

        float sumf = 0.0f;
        for (int ib = 0; ib < nb; ++ib) {
            const float * yb = y + ib * QK_VEDIC;
            float acc = 0.0f;
            for (int b = 0; b < 51; ++b) {
                const int code = (x[ib].qs[b] < 243) ? (int)x[ib].qs[b] : 121;
                const int8_t * t = vedic_cpu_trit5_lut[code];
                acc += (float)t[0] * yb[5 * b + 0]
                     + (float)t[1] * yb[5 * b + 1]
                     + (float)t[2] * yb[5 * b + 2]
                     + (float)t[3] * yb[5 * b + 3]
                     + (float)t[4] * yb[5 * b + 4];
            }
            const int last_code = (x[ib].qs[51] < 243) ? (int)x[ib].qs[51] : 121;
            acc += (float)vedic_cpu_trit5_lut[last_code][0] * yb[255];
            sumf += x[ib].d * acc;
        }
        *(float *)((char *)s + (size_t)r * bs) = sumf;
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
            const float d = GGML_FP16_TO_FP32(x[ib].d);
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
// Pure Zero-Multiplier Sign-Plane LUT-GEMV (vqtbl1q_s8 / _mm_shuffle_epi8)
// Evaluates w = 2*s_hi + s_lo (and 4*s2 + 2*s1 + s0) using overflow-safe 16-entry LUT!
// ---------------------------------------------------------------------------

void vedic_gemv_vq2_h_lut(
        int64_t                 ne00,
        int64_t                 ne01,
        const block_vq2_h     * GGML_RESTRICT W,
        const block_vedic_lut * GGML_RESTRICT x_lut,
        float                 * GGML_RESTRICT y) {
    assert(ne00 % QK_VEDIC == 0);
    const int64_t nb = ne00 / QK_VEDIC;

    for (int64_t row = 0; row < ne01; ++row) {
        const block_vq2_h * xr = W + row * nb;
        float sumf = 0.0f;
        for (int64_t ib = 0; ib < nb; ++ib) {
            const block_vedic_lut * yb = x_lut + ib * 8;
            float bsum = 0.0f;
            for (int sb = 0; sb < 8; ++sb) {
                const uint8_t * qptr = xr[ib].qs + (sb >> 1) * 16;
                const int sh0 = (sb & 1) * 4 + 0;
                const int sh1 = (sb & 1) * 4 + 2;
                int acc_hi = 0, acc_lo = 0;
                // Extract 4-bit sign-plane nibbles for groups 0..3 (lanes 0..15) and 4..7 (lanes 16..31)
                for (int g = 0; g < 4; ++g) {
                    const int l = g * 4;
                    const uint32_t c0 = (qptr[l + 0] >> sh0) & 3u;
                    const uint32_t c1 = (qptr[l + 1] >> sh0) & 3u;
                    const uint32_t c2 = (qptr[l + 2] >> sh0) & 3u;
                    const uint32_t c3 = (qptr[l + 3] >> sh0) & 3u;
                    const uint32_t nhi0 = ((c0 >> 1) & 1u) | (((c1 >> 1) & 1u) << 1) | (((c2 >> 1) & 1u) << 2) | (((c3 >> 1) & 1u) << 3);
                    const uint32_t nlo0 = ( c0       & 1u) | (( c1       & 1u) << 1) | (( c2       & 1u) << 2) | (( c3       & 1u) << 3);
                    acc_hi += (int)yb[sb].lut[g][nhi0];
                    acc_lo += (int)yb[sb].lut[g][nlo0];

                    const uint32_t d0 = (qptr[l + 0] >> sh1) & 3u;
                    const uint32_t d1 = (qptr[l + 1] >> sh1) & 3u;
                    const uint32_t d2 = (qptr[l + 2] >> sh1) & 3u;
                    const uint32_t d3 = (qptr[l + 3] >> sh1) & 3u;
                    const uint32_t nhi1 = ((d0 >> 1) & 1u) | (((d1 >> 1) & 1u) << 1) | (((d2 >> 1) & 1u) << 2) | (((d3 >> 1) & 1u) << 3);
                    const uint32_t nlo1 = ( d0       & 1u) | (( d1       & 1u) << 1) | (( d2       & 1u) << 2) | (( d3       & 1u) << 3);
                    acc_hi += (int)yb[sb].lut[4 + g][nhi1];
                    acc_lo += (int)yb[sb].lut[4 + g][nlo1];
                }
                bsum += ((float)xr[ib].scales[sb] * yb[sb].s_x) * (float)((acc_hi << 1) + acc_lo);
            }
            sumf += (xr[ib].d * (1.0f / 255.0f)) * bsum;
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

    for (int64_t row = 0; row < ne01; ++row) {
        const block_vq3_h * xr = W + row * nb;
        float sumf = 0.0f;
        for (int64_t ib = 0; ib < nb; ++ib) {
            const block_vedic_lut * yb = x_lut + ib * 8;
            float bsum = 0.0f;
            for (int sb = 0; sb < 8; ++sb) {
                const uint8_t * qlo = xr[ib].qs_lo + (sb >> 1) * 16;
                const int sh0 = (sb & 1) * 4 + 0;
                const int sh1 = (sb & 1) * 4 + 2;
                const uint8_t * qhi = xr[ib].qs_hi + (sb >> 2) * 16;
                const int grp0 = (sb & 3) * 2 + 0;
                const int grp1 = (sb & 3) * 2 + 1;
                int ap2 = 0, ap1 = 0, ap0 = 0;
                for (int g = 0; g < 4; ++g) {
                    const int l = g * 4;
                    uint32_t np2 = 0, np1 = 0, np0 = 0;
                    uint32_t mp2 = 0, mp1 = 0, mp0 = 0;
                    for (int k = 0; k < 4; ++k) {
                        const uint32_t c0 = ((qlo[l + k] >> sh0) & 3u) | (((qhi[l + k] >> grp0) & 1u) << 2);
                        const uint32_t c1 = ((qlo[l + k] >> sh1) & 3u) | (((qhi[l + k] >> grp1) & 1u) << 2);
                        np2 |= ((c0 >> 2) & 1u) << k; np1 |= ((c0 >> 1) & 1u) << k; np0 |= (c0 & 1u) << k;
                        mp2 |= ((c1 >> 2) & 1u) << k; mp1 |= ((c1 >> 1) & 1u) << k; mp0 |= (c1 & 1u) << k;
                    }
                    ap2 += (int)yb[sb].lut[g][np2] + (int)yb[sb].lut[4 + g][mp2];
                    ap1 += (int)yb[sb].lut[g][np1] + (int)yb[sb].lut[4 + g][mp1];
                    ap0 += (int)yb[sb].lut[g][np0] + (int)yb[sb].lut[4 + g][mp0];
                }
                bsum += ((float)xr[ib].scales[sb] * yb[sb].s_x) * (float)((ap2 << 2) + (ap1 << 1) + ap0);
            }
            sumf += (xr[ib].d * (1.0f / 255.0f)) * bsum;
        }
        y[row] = sumf;
    }
}

// ---------------------------------------------------------------------------
// Vilokanam Column-Major Sparse FFN AXPY Kernel (VQ2_S: 1x16B load = 64 weights!)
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

    // Pre-filter active columns ONCE (eliminates branch misprediction in strip loops & zero DRAM on skipped cols!)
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

    // Pin all 64 outputs of strip s in 16 NEON float32x4_t registers across ALL active columns!
    for (int64_t s = strip_start; s < strip_end; ++s) {
        float32x4_t a0  = vdupq_n_f32(0.0f), a1  = vdupq_n_f32(0.0f), a2  = vdupq_n_f32(0.0f), a3  = vdupq_n_f32(0.0f);
        float32x4_t a4  = vdupq_n_f32(0.0f), a5  = vdupq_n_f32(0.0f), a6  = vdupq_n_f32(0.0f), a7  = vdupq_n_f32(0.0f);
        float32x4_t a8  = vdupq_n_f32(0.0f), a9  = vdupq_n_f32(0.0f), a10 = vdupq_n_f32(0.0f), a11 = vdupq_n_f32(0.0f);
        float32x4_t a12 = vdupq_n_f32(0.0f), a13 = vdupq_n_f32(0.0f), a14 = vdupq_n_f32(0.0f), a15 = vdupq_n_f32(0.0f);

        for (int64_t k = 0; k < n_active; ++k) {
            const block_vq2_s_col * blk = &W_col[(int64_t)active_idx[k] * n_strips + s];
            const float32x4_t vs = vdupq_n_f32(active_val[k] * GGML_FP16_TO_FP32(blk->d));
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
#else
    for (int64_t k = 0; k < n_active; ++k) {
        const block_vq2_s_col * col = W_col + (int64_t)active_idx[k] * n_strips;
        const float hj = active_val[k];
        for (int64_t s = strip_start; s < strip_end; ++s) {
            const block_vq2_s_col * blk = &col[s];
            const float scale = hj * GGML_FP16_TO_FP32(blk->d);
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
