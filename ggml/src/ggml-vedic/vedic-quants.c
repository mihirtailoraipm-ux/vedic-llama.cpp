//
// vedic-quants.c — Nikhilam Base-Offset Rotated KV Cache Quantization
//
// Implements:
//   - GGML_TYPE_KV_NQ4_H (68 bytes / 128 elems = 4.25 bpw, 3.76x smaller than FP16)
//   - GGML_TYPE_KV_NQ2_H (36 bytes / 128 elems = 2.25 bpw, 7.11x smaller than FP16)
//   - Factored Nikhilam dot product: q . v = base * sum(q_i) + d * sum(q_i * delta_i)
//

#include "ggml-vedic.h"
#include "ggml-impl.h"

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

#if defined(__AVX2__)
#include <immintrin.h>
#endif

// ---------------------------------------------------------------------------
// KV_NQ4_H: 4-bit Signed Vinculum Deltas around Shared Nikhilam Centroid
// ---------------------------------------------------------------------------

void quantize_row_kv_nq4_h_ref(const float * GGML_RESTRICT x, block_kv_nq4_h * GGML_RESTRICT y, int64_t k) {
    assert(k % QK_KV_NQ4_H == 0);
    const int64_t nb = k / QK_KV_NQ4_H;

    for (int64_t ib = 0; ib < nb; ++ib) {
        const float * xb = x + ib * QK_KV_NQ4_H;

        float xmin = xb[0];
        float xmax = xb[0];
        for (int i = 1; i < QK_KV_NQ4_H; ++i) {
            if (xb[i] < xmin) xmin = xb[i];
            if (xb[i] > xmax) xmax = xb[i];
        }

        // Nikhilam centroid B_g chosen so [-8*d, +7*d] covers [xmin, xmax] exactly:
        //   xmax - xmin = 15 * d,  base = xmin + 8 * d
        const float range = xmax - xmin;
        const float d     = range / 15.0f;
        const float id    = (d > 0.0f) ? (1.0f / d) : 0.0f;
        const float base  = xmin + 8.0f * d;

        y[ib].d    = GGML_FP32_TO_FP16(d);
        y[ib].base = GGML_FP32_TO_FP16(base);

        // Use rounded FP16 centroid/scale when encoding to minimize reconstruction drift
        const float base_f = GGML_FP16_TO_FP32(y[ib].base);
        const float d_f    = GGML_FP16_TO_FP32(y[ib].d);
        const float id_f   = (d_f > 0.0f) ? (1.0f / d_f) : id;

        for (int i = 0; i < QK_KV_NQ4_H / 2; ++i) {
            const float v0 = (xb[2 * i + 0] - base_f) * id_f;
            const float v1 = (xb[2 * i + 1] - base_f) * id_f;

            int q0 = (int)lrintf(v0) + 8;
            int q1 = (int)lrintf(v1) + 8;

            if (q0 < 0) q0 = 0; else if (q0 > 15) q0 = 15;
            if (q1 < 0) q1 = 0; else if (q1 > 15) q1 = 15;

            y[ib].qs[i] = (uint8_t)((q0 & 0x0F) | ((q1 & 0x0F) << 4));
        }
    }
}

void quantize_row_kv_nq4_h(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_kv_nq4_h_ref(x, (block_kv_nq4_h *)y, k);
}

void dequantize_row_kv_nq4_h(const block_kv_nq4_h * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k) {
    assert(k % QK_KV_NQ4_H == 0);
    const int64_t nb = k / QK_KV_NQ4_H;

    for (int64_t ib = 0; ib < nb; ++ib) {
        const float d    = GGML_FP16_TO_FP32(x[ib].d);
        const float base = GGML_FP16_TO_FP32(x[ib].base);
        float * yb = y + ib * QK_KV_NQ4_H;

        for (int i = 0; i < QK_KV_NQ4_H / 2; ++i) {
            const uint8_t byte = x[ib].qs[i];
            const int d0 = (int)(byte & 0x0F) - 8;
            const int d1 = (int)(byte >> 4)   - 8;
            yb[2 * i + 0] = base + d * (float)d0;
            yb[2 * i + 1] = base + d * (float)d1;
        }
    }
}

// Factored Nikhilam dot product:
//   sum_i (base + d * delta_i) * y_i = base * sum_i(y_i) + d * sum_i(delta_i * y_i)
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
        const block_kv_nq4_h * x = (const block_kv_nq4_h *)((const char *)vx + r * bx);
        const float          * y = (const float *)((const char *)vy + r * by);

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
                // Unpack 4 bytes -> 8 nibbles -> two float32x4_t delta vectors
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

            const float sum_y  = vaddvq_f32(vsum_y);
            const float sum_dy = vaddvq_f32(vsum_dy);
            sumf += base * sum_y + d * sum_dy;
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

        *(float *)((char *)s + r * bs) = sumf;
    }
}

// ---------------------------------------------------------------------------
// KV_NQ2_H: 2-bit Balanced Vinculum {-3,-1,+1,+3} around Nikhilam Centroid
//           with 3-step Lloyd-Max / Coordinate-Descent Optimal Scale
// ---------------------------------------------------------------------------

void quantize_row_kv_nq2_h_ref(const float * GGML_RESTRICT x, block_kv_nq2_h * GGML_RESTRICT y, int64_t k) {
    assert(k % QK_KV_NQ2_H == 0);
    const int64_t nb = k / QK_KV_NQ2_H;

    for (int64_t ib = 0; ib < nb; ++ib) {
        const float * xb = x + ib * QK_KV_NQ2_H;

        // Compute block mean (Nikhilam centroid) and std
        float mean = 0.0f;
        for (int i = 0; i < QK_KV_NQ2_H; ++i) {
            mean += xb[i];
        }
        mean /= (float)QK_KV_NQ2_H;

        float var = 0.0f;
        for (int i = 0; i < QK_KV_NQ2_H; ++i) {
            const float diff = xb[i] - mean;
            var += diff * diff;
        }
        const float std = sqrtf(var / (float)QK_KV_NQ2_H);

        // Lloyd-Max 2-bit Gaussian optimal levels: {-1.5104, -0.4528, +0.4528, +1.5104} * std
        // With grid {-3, -1, +1, +3} * d, initial optimal d ~= 0.498 * std.
        float d = 0.498f * std;

        // 3 iterations of closed-form coordinate descent for exact L2-optimal scale d
        for (int iter = 0; iter < 3; ++iter) {
            if (d <= 1e-12f) {
                break;
            }
            const float thresh = 2.0f * d; // midpoint between +/-1*d and +/-3*d
            float num = 0.0f;
            float den = 0.0f;
            for (int i = 0; i < QK_KV_NQ2_H; ++i) {
                const float r = xb[i] - mean;
                float q;
                if (r < -thresh) {
                    q = -3.0f;
                } else if (r < 0.0f) {
                    q = -1.0f;
                } else if (r < thresh) {
                    q =  1.0f;
                } else {
                    q =  3.0f;
                }
                num += r * q;
                den += q * q;
            }
            d = (den > 0.0f) ? (num / den) : 0.0f;
            if (d < 0.0f) d = 0.0f;
        }

        y[ib].d    = GGML_FP32_TO_FP16(d);
        y[ib].base = GGML_FP32_TO_FP16(mean);

        // Final projection using exact stored FP16 (d, base)
        const float d_f    = GGML_FP16_TO_FP32(y[ib].d);
        const float base_f = GGML_FP16_TO_FP32(y[ib].base);
        const float thresh = 2.0f * d_f;

        for (int i = 0; i < QK_KV_NQ2_H / 4; ++i) {
            uint8_t packed = 0;
            for (int j = 0; j < 4; ++j) {
                const float r = xb[4 * i + j] - base_f;
                uint8_t c;
                if (r < -thresh)     c = 0;
                else if (r < 0.0f)   c = 1;
                else if (r < thresh) c = 2;
                else                 c = 3;
                packed |= (uint8_t)(c << (2 * j));
            }
            y[ib].qs[i] = packed;
        }
    }
}

void quantize_row_kv_nq2_h(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_kv_nq2_h_ref(x, (block_kv_nq2_h *)y, k);
}

void dequantize_row_kv_nq2_h(const block_kv_nq2_h * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k) {
    assert(k % QK_KV_NQ2_H == 0);
    const int64_t nb = k / QK_KV_NQ2_H;

    for (int64_t ib = 0; ib < nb; ++ib) {
        const float d    = GGML_FP16_TO_FP32(x[ib].d);
        const float base = GGML_FP16_TO_FP32(x[ib].base);
        float * yb = y + ib * QK_KV_NQ2_H;

        for (int i = 0; i < QK_KV_NQ2_H / 4; ++i) {
            const uint8_t byte = x[ib].qs[i];
            for (int j = 0; j < 4; ++j) {
                const int code  = (int)((byte >> (2 * j)) & 0x03);
                const int delta = 2 * code - 3; // {-3, -1, +1, +3}
                yb[4 * i + j]   = base + d * (float)delta;
            }
        }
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
        const block_kv_nq2_h * x = (const block_kv_nq2_h *)((const char *)vx + r * bx);
        const float          * y = (const float *)((const char *)vy + r * by);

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

        *(float *)((char *)s + r * bs) = sumf;
    }
}

size_t quantize_kv_nq4_h(const float * GGML_RESTRICT src, void * GGML_RESTRICT dst, int64_t nrow, int64_t n_per_row, const float * quant_weights) {
    (void)quant_weights;
    assert(n_per_row % QK_KV_NQ4_H == 0);
    const size_t row_size = (size_t)(n_per_row / QK_KV_NQ4_H) * sizeof(block_kv_nq4_h);
    char * qrow = (char *)dst;
    for (int64_t row = 0; row < nrow; ++row) {
        quantize_row_kv_nq4_h_ref(src, (block_kv_nq4_h *)qrow, n_per_row);
        src  += n_per_row;
        qrow += row_size;
    }
    return (size_t)nrow * row_size;
}

size_t quantize_kv_nq2_h(const float * GGML_RESTRICT src, void * GGML_RESTRICT dst, int64_t nrow, int64_t n_per_row, const float * quant_weights) {
    (void)quant_weights;
    assert(n_per_row % QK_KV_NQ2_H == 0);
    const size_t row_size = (size_t)(n_per_row / QK_KV_NQ2_H) * sizeof(block_kv_nq2_h);
    char * qrow = (char *)dst;
    for (int64_t row = 0; row < nrow; ++row) {
        quantize_row_kv_nq2_h_ref(src, (block_kv_nq2_h *)qrow, n_per_row);
        src  += n_per_row;
        qrow += row_size;
    }
    return (size_t)nrow * row_size;
}
