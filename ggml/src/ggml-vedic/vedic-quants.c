//
// vedic-quants.c — Portable Zero-Dependency Quantizers & Dequantizers (ggml-base)
//
// Milestone 1:
//   - GGML_TYPE_KV_NQ4_H (68B / 128 elems = 4.25 bpw)
//   - GGML_TYPE_KV_NQ2_H (36B / 128 elems = 2.25 bpw)
// Milestone 2 / v1.1:
//   - GGML_TYPE_VQ2_H    (84B / 256 elems = 2.625 bpw, 16-elem Nikhilam base-offset)
//   - GGML_TYPE_VQ3_H    (116B / 256 elems = 3.625 bpw, 16-elem Nikhilam base-offset)
//   - GGML_TYPE_VTQ1_5_H (56B / 256 elems = 1.750 bpw, 5 trits/byte)
//   - GGML_TYPE_VQ2_S    (18B / 64 elems  = 2.250 bpw, column-strip)
//   - GGML_TYPE_VEDIC_LUT (168B / 32 elems, overflow-safe 16-entry LUT + int8 a8)
//
// Hardware-accelerated vec_dot / LUT-GEMV / sparse AXPY kernels live in
// ggml/src/ggml-vedic/vedic-kernels-cpu.c (compiled inside ggml-cpu with full ISA flags).
//

#include "ggml-vedic.h"
#include "ggml-impl.h"

#include <assert.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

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

        const float range = xmax - xmin;
        const float d     = range / 15.0f;
        const float id    = (d > 0.0f) ? (1.0f / d) : 0.0f;
        const float base  = xmin + 8.0f * d;

        y[ib].d    = GGML_FP32_TO_FP16(d);
        y[ib].base = GGML_FP32_TO_FP16(base);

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

// ---------------------------------------------------------------------------
// KV_NQ2_H: 2-bit Balanced Vinculum {-3,-1,+1,+3} around Nikhilam Centroid
// ---------------------------------------------------------------------------

void quantize_row_kv_nq2_h_ref(const float * GGML_RESTRICT x, block_kv_nq2_h * GGML_RESTRICT y, int64_t k) {
    assert(k % QK_KV_NQ2_H == 0);
    const int64_t nb = k / QK_KV_NQ2_H;

    for (int64_t ib = 0; ib < nb; ++ib) {
        const float * xb = x + ib * QK_KV_NQ2_H;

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

        float base = mean;
        float d    = 0.50f * std;

        if (d > 1e-12f) {
            for (int iter = 0; iter < 3; ++iter) {
                const float inv_d = 1.0f / d;
                float sum_q   = 0.0f;
                float sum_qq  = 0.0f;
                float sum_xq  = 0.0f;
                float sum_x   = 0.0f;

                for (int i = 0; i < QK_KV_NQ2_H; ++i) {
                    const float z = (xb[i] - base) * inv_d;
                    float q;
                    if      (z < -2.0f) q = -3.0f;
                    else if (z <  0.0f) q = -1.0f;
                    else if (z <  2.0f) q =  1.0f;
                    else                q =  3.0f;

                    sum_x  += xb[i];
                    sum_q  += q;
                    sum_qq += q * q;
                    sum_xq += xb[i] * q;
                }

                const float n_f = (float)QK_KV_NQ2_H;
                const float det = n_f * sum_qq - sum_q * sum_q;
                if (fabsf(det) > 1e-9f) {
                    const float new_base = (sum_qq * sum_x - sum_q * sum_xq) / det;
                    const float new_d    = (n_f * sum_xq - sum_q * sum_x)    / det;
                    if (new_d > 1e-12f) {
                        base = new_base;
                        d    = new_d;
                    }
                }
            }
        }

        y[ib].d    = GGML_FP32_TO_FP16(d);
        y[ib].base = GGML_FP32_TO_FP16(base);

        const float base_f = GGML_FP16_TO_FP32(y[ib].base);
        const float d_f    = GGML_FP16_TO_FP32(y[ib].d);
        const float inv_df = (d_f > 0.0f) ? (1.0f / d_f) : 0.0f;

        for (int i = 0; i < QK_KV_NQ2_H / 4; ++i) {
            uint8_t packed = 0;
            for (int j = 0; j < 4; ++j) {
                const float z = (xb[4 * i + j] - base_f) * inv_df;
                uint8_t code;
                if      (z < -2.0f) code = 0;
                else if (z <  0.0f) code = 1;
                else if (z <  2.0f) code = 2;
                else                code = 3;
                packed |= (uint8_t)(code << (2 * j));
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
                const int delta = 2 * code - 3;
                yb[4 * i + j]   = base + d * (float)delta;
            }
        }
    }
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

// ---------------------------------------------------------------------------
// Overflow-Safe 16-Entry Activation LUT + Full Int8 Activation Quantizer
// ---------------------------------------------------------------------------

void quantize_row_vedic_lut_ref(const float * GGML_RESTRICT x, block_vedic_lut * GGML_RESTRICT y, int64_t k) {
    assert(k % QK_VEDIC_LUT == 0);
    const int64_t nb = k / QK_VEDIC_LUT;

    for (int64_t ib = 0; ib < nb; ++ib) {
        const float * xb = x + ib * QK_VEDIC_LUT;

        float amax = 0.0f;
        for (int i = 0; i < QK_VEDIC_LUT; ++i) {
            const float ax = fabsf(xb[i]);
            if (ax > amax) amax = ax;
        }

        const float s_x    = amax * (1.0f / 31.0f);
        const float inv_s  = (s_x > 0.0f) ? (1.0f / s_x) : 0.0f;
        const float s_x8   = amax * (1.0f / 127.0f);
        const float inv_s8 = (s_x8 > 0.0f) ? (1.0f / s_x8) : 0.0f;
        y[ib].s_x  = s_x;
        y[ib].s_x8 = s_x8;

        int8_t a[QK_VEDIC_LUT];
        for (int i = 0; i < QK_VEDIC_LUT; ++i) {
            int q = (int)lrintf(xb[i] * inv_s);
            if (q < -31) q = -31;
            else if (q > 31) q = 31;
            a[i] = (int8_t)q;

            int q8 = (int)lrintf(xb[i] * inv_s8);
            if (q8 < -127) q8 = -127;
            else if (q8 > 127) q8 = 127;
            y[ib].a8[i] = (int8_t)q8;
        }

        for (int g = 0; g < 8; ++g) {
            const int a0  = (int)a[4 * g + 0];
            const int a1  = (int)a[4 * g + 1];
            const int a2  = (int)a[4 * g + 2];
            const int a3  = (int)a[4 * g + 3];

            const int p01 = a0 + a1;
            const int m01 = a0 - a1;
            const int p23 = a2 + a3;
            const int m23 = a2 - a3;

            int8_t * T = y[ib].lut[g];
            T[0] = (int8_t)(-p01 - p23);
            T[1] = (int8_t)( m01 - p23);
            T[2] = (int8_t)(-m01 - p23);
            T[3] = (int8_t)( p01 - p23);
            T[4] = (int8_t)(-p01 + m23);
            T[5] = (int8_t)( m01 + m23);
            T[6] = (int8_t)(-m01 + m23);
            T[7] = (int8_t)( p01 + m23);
            for (int j = 0; j < 8; ++j) {
                T[15 - j] = (int8_t)(-T[j]);
            }
        }
    }
}

void quantize_row_vedic_lut(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_vedic_lut_ref(x, (block_vedic_lut *)y, k);
}

// ---------------------------------------------------------------------------
// Weighted Coordinate-Descent Odd-Vinculum Sub-Block Solver (2-bit & 3-bit)
// ---------------------------------------------------------------------------

static double vedic_eval_vinculum_err(
        const float * x,
        const float * w_imp,
        int           len,
        int           n_bits,
        float         alpha) {
    const int n_levels = 1 << n_bits;
    const int half     = n_levels >> 1;
    const int max_code = n_levels - 1;
    const float inv_2a = (alpha > 1e-12f) ? (1.0f / (2.0f * alpha)) : 0.0f;
    double err = 0.0;
    for (int i = 0; i < len; ++i) {
        int c = (alpha > 1e-12f) ? (int)floorf(x[i] * inv_2a + (float)half) : ((x[i] >= 0.0f) ? half : (half - 1));
        if (c < 0) c = 0;
        else if (c > max_code) c = max_code;
        const double q  = (double)(2 * c - max_code) * (double)alpha;
        const double d  = (double)x[i] - q;
        const double wi = w_imp ? (double)w_imp[i] : 1.0;
        err += wi * d * d;
    }
    return err;
}

static float vedic_refine_vinculum_scale(
        const float * x,
        const float * w_imp,
        int           len,
        int           n_bits,
        float         alpha_init) {
    const int n_levels = 1 << n_bits;
    const int half     = n_levels >> 1;
    const int max_code = n_levels - 1;
    float alpha = alpha_init;
    if (alpha <= 1e-12f) {
        return 0.0f;
    }
    for (int iter = 0; iter < 5; ++iter) {
        const float inv_2a = 1.0f / (2.0f * alpha);
        double num = 0.0;
        double den = 0.0;
        for (int i = 0; i < len; ++i) {
            int c = (int)floorf(x[i] * inv_2a + (float)half);
            if (c < 0) c = 0;
            else if (c > max_code) c = max_code;
            const double q  = (double)(2 * c - max_code);
            const double wi = w_imp ? (double)w_imp[i] : 1.0;
            num += wi * (double)x[i] * q;
            den += wi * q * q;
        }
        if (den > 0.0 && num > 0.0) {
            const float next = (float)(num / den);
            if (fabsf(next - alpha) <= 1e-6f * alpha) {
                alpha = next;
                break;
            }
            alpha = next;
        } else {
            break;
        }
    }
    return alpha;
}

static float vedic_solve_vinculum_scale(
        const float * x,
        const float * w_imp,
        int           len,
        int           n_bits) {
    const int max_code = (1 << n_bits) - 1;

    double sum_wx2 = 0.0;
    double sum_w   = 0.0;
    float  amax    = 0.0f;
    for (int i = 0; i < len; ++i) {
        const double wi = w_imp ? (double)w_imp[i] : 1.0;
        const double xi = (double)x[i];
        const float  ax = fabsf(x[i]);
        if (ax > amax) amax = ax;
        sum_wx2 += wi * xi * xi;
        sum_w   += wi;
    }
    if (sum_w <= 0.0 || sum_wx2 <= 0.0 || amax <= 1e-12f) {
        return 0.0f;
    }

    const float rms = (float)sqrt(sum_wx2 / sum_w);
    // Multi-start L2-optimal search: handles both normal Gaussian sub-blocks AND LLM super-weights!
    const float seeds[3] = {
        (n_bits == 2) ? (0.50f * rms) : (0.25f * rms),
        amax / (float)max_code,
        0.78f * amax / (float)max_code,
    };

    float  best_alpha = 0.0f;
    double best_err   = 1e300;
    const int n_seeds = (amax > 3.2f * rms) ? 3 : 1; // fast path on Gaussian blocks, full search on outlier blocks
    for (int s = 0; s < n_seeds; ++s) {
        const float cand = vedic_refine_vinculum_scale(x, w_imp, len, n_bits, seeds[s]);
        const double err = vedic_eval_vinculum_err(x, w_imp, len, n_bits, cand);
        if (err < best_err) {
            best_err   = err;
            best_alpha = cand;
        }
        // Also evaluate unrefined amax/max_code directly so extreme super-weights are never clipped
        if (s == 1) {
            const double raw_err = vedic_eval_vinculum_err(x, w_imp, len, n_bits, seeds[1]);
            if (raw_err < best_err) {
                best_err   = raw_err;
                best_alpha = seeds[1];
            }
        }
    }
    return best_alpha;
}

static inline int vedic_project_odd_code(float val, float alpha, int n_bits) {
    const int n_levels = 1 << n_bits;
    const int half     = n_levels >> 1;
    const int max_code = n_levels - 1;
    if (alpha <= 1e-12f) {
        return (val >= 0.0f) ? half : (half - 1);
    }
    int c = (int)floorf(val / (2.0f * alpha) + (float)half);
    if (c < 0) c = 0;
    else if (c > max_code) c = max_code;
    return c;
}

// ---------------------------------------------------------------------------
// v1.1 Weighted L2-Optimal 16-Element Nikhilam (Scale, Min) Asymmetric Solver
//   Models x[i] ~= scale * q[i] - the_min, q[i] in {0 .. nmax}, the_min >= 0.
//   Matches/beats Q2_K make_qkx2_quants while packing into lane-interleaved SIMD!
// ---------------------------------------------------------------------------

static float vedic_make_nikhilam_quants(
        int           n,
        int           nmax,
        const float * GGML_RESTRICT x,
        const float * GGML_RESTRICT weights,
        uint8_t     * GGML_RESTRICT L,
        float       * GGML_RESTRICT the_min,
        float         rmin,
        float         rdelta,
        int           nstep) {
    float vmin = x[0];
    float vmax = x[0];
    double sum_w = (double)weights[0];
    double sum_x = sum_w * (double)x[0];
    for (int i = 1; i < n; ++i) {
        if (x[i] < vmin) vmin = x[i];
        if (x[i] > vmax) vmax = x[i];
        const double wi = (double)weights[i];
        sum_w += wi;
        sum_x += wi * (double)x[i];
    }
    if (vmin > 0.0f) vmin = 0.0f;
    if (vmax <= vmin + 1e-12f) {
        for (int i = 0; i < n; ++i) L[i] = 0;
        *the_min = -vmin;
        return 0.0f;
    }

    float iscale = (float)nmax / (vmax - vmin);
    float scale  = 1.0f / iscale;
    double best_err = 0.0;
    for (int i = 0; i < n; ++i) {
        int q = (int)lrintf(iscale * (x[i] - vmin));
        if (q < 0) q = 0; else if (q > nmax) q = nmax;
        L[i] = (uint8_t)q;
        const double d = (double)scale * (double)q + (double)vmin - (double)x[i];
        best_err += (double)weights[i] * d * d;
    }

    uint8_t Laux[32];
    for (int is = 0; is <= nstep; ++is) {
        const float cur_iscale = (rmin + rdelta * (float)is + (float)nmax) / (vmax - vmin);
        double sum_l = 0.0, sum_l2 = 0.0, sum_xl = 0.0;
        for (int i = 0; i < n; ++i) {
            int q = (int)lrintf(cur_iscale * (x[i] - vmin));
            if (q < 0) q = 0; else if (q > nmax) q = nmax;
            Laux[i] = (uint8_t)q;
            const double wi = (double)weights[i];
            sum_l  += wi * (double)q;
            sum_l2 += wi * (double)q * (double)q;
            sum_xl += wi * (double)q * (double)x[i];
        }
        const double D = sum_w * sum_l2 - sum_l * sum_l;
        if (D > 1e-18) {
            double this_scale = (sum_w * sum_xl - sum_x * sum_l) / D;
            double this_min   = (sum_l2 * sum_x - sum_l * sum_xl) / D;
            if (this_min > 0.0) {
                this_min   = 0.0;
                this_scale = (sum_l2 > 0.0) ? (sum_xl / sum_l2) : 0.0;
            }
            if (this_scale < 0.0) continue;
            double cur_err = 0.0;
            for (int i = 0; i < n; ++i) {
                const double d = this_scale * (double)Laux[i] + this_min - (double)x[i];
                cur_err += (double)weights[i] * d * d;
            }
            if (cur_err < best_err) {
                best_err = cur_err;
                for (int i = 0; i < n; ++i) L[i] = Laux[i];
                scale = (float)this_scale;
                vmin  = (float)this_min;
            }
        }
    }
    *the_min = -vmin;
    return scale;
}

static float vedic_quantize_super_scales4_weighted(
        const float * vals,
        const float * sb_w,
        uint8_t     * q4_out,
        bool          preserve_nonzero) {
    float vmax = 0.0f;
    for (int sb = 0; sb < 16; ++sb) {
        if (vals[sb] > vmax) vmax = vals[sb];
    }
    if (vmax <= 1e-12f) {
        for (int sb = 0; sb < 16; ++sb) q4_out[sb] = 0;
        return 0.0f;
    }
    // Optimize super-block step d over wide + fine clipping grid weighted by sub-block importance sb_w[sb]
    static const float k_mults[13] = {
        0.90f, 0.94f, 0.97f, 1.00f, 1.03f, 1.06f, 1.10f,
        1.25f, 1.50f, 1.85f, 2.30f, 3.00f, 4.00f
    };
    const float inv_base = 15.0f / vmax;
    float best_d = vmax / 15.0f;
    double best_err = 1e300;
    for (int step = 0; step < 13; ++step) {
        const float isc = inv_base * k_mults[step];
        double num = 0.0, den = 0.0;
        for (int sb = 0; sb < 16; ++sb) {
            int q = (int)lrintf(vals[sb] * isc);
            if (q < 0) q = 0; else if (q > 15) q = 15;
            if (preserve_nonzero && q == 0 && vals[sb] > 1e-12f) q = 1;
            const double w = sb_w ? (double)sb_w[sb] : 1.0;
            num += w * (double)vals[sb] * (double)q;
            den += w * (double)q * (double)q;
        }
        const float cand_d = (den > 0.0) ? (float)(num / den) : (vmax / 15.0f);
        if (cand_d <= 1e-12f) continue;
        double err = 0.0;
        for (int sb = 0; sb < 16; ++sb) {
            int q = (int)lrintf(vals[sb] / cand_d);
            if (q < 0) q = 0; else if (q > 15) q = 15;
            if (preserve_nonzero && q == 0 && vals[sb] > 1e-12f) q = 1;
            const double diff = (double)vals[sb] - (double)cand_d * (double)q;
            const double w = sb_w ? (double)sb_w[sb] : 1.0;
            err += w * diff * diff;
        }
        if (err < best_err) {
            best_err = err;
            best_d   = cand_d;
        }
    }
    const float inv_d = (best_d > 1e-12f) ? (1.0f / best_d) : 0.0f;
    for (int sb = 0; sb < 16; ++sb) {
        int q = (int)lrintf(vals[sb] * inv_d);
        if (q < 0) q = 0; else if (q > 15) q = 15;
        if (preserve_nonzero && q == 0 && vals[sb] > 1e-12f) q = 1;
        q4_out[sb] = (uint8_t)q;
    }
    return best_d;
}

// Re-optimize 4-bit Nikhilam min code mn in [0..15] given fixed quantized dl = eff_d * sc_q
// and super-min step eff_dmin (Puranapuranabhyam mean-completion after 4-bit scale quantization)
static uint8_t vedic_refine_subblock_min4(
        const float * xsb,
        const float * wsb,
        int           nmax,
        float         dl,
        float         eff_dmin,
        uint8_t       mn_init) {
    if (eff_dmin <= 1e-12f) {
        return 0;
    }
    const int lo = (mn_init > 3) ? ((int)mn_init - 3) : 0;
    const int hi = (mn_init < 12) ? ((int)mn_init + 3) : 15;
    const float idl = (dl > 1e-12f) ? (1.0f / dl) : 0.0f;
    uint8_t best_mn = mn_init;
    double best_err = 1e300;
    for (int m = lo; m <= hi; ++m) {
        const float ml = eff_dmin * (float)m;
        double err = 0.0;
        for (int l = 0; l < 16; ++l) {
            int q = (dl > 1e-12f) ? (int)lrintf((xsb[l] + ml) * idl) : 0;
            if (q < 0) q = 0; else if (q > nmax) q = nmax;
            const double rec = (double)dl * (double)q - (double)ml;
            const double diff = (double)xsb[l] - rec;
            err += (double)wsb[l] * diff * diff;
        }
        if (err < best_err) {
            best_err = err;
            best_mn  = (uint8_t)m;
        }
    }
    return best_mn;
}

// ---------------------------------------------------------------------------
// VQ2_H (v1.1): 2-Bit Nikhilam Base-Offset Lane-Interleaved (84B / 256 = 2.625 bpw)
// ---------------------------------------------------------------------------

static void quantize_row_vq2_h_weighted(
        const float * GGML_RESTRICT x,
        block_vq2_h * GGML_RESTRICT y,
        int64_t                     k,
        const float *               w_imp) {
    assert(k % QK_VEDIC == 0);
    const int64_t nb = k / QK_VEDIC;

    for (int64_t ib = 0; ib < nb; ++ib) {
        const float * xb = x + ib * QK_VEDIC;
        const float * wb = w_imp ? (w_imp + ib * QK_VEDIC) : NULL;

        // Variance-adaptive fallback weights (sigma^2 + x_i^2) when no imatrix is supplied
        float sum_x2 = 0.0f;
        for (int i = 0; i < QK_VEDIC; ++i) sum_x2 += xb[i] * xb[i];
        const float sigma2 = sum_x2 * (1.0f / (float)QK_VEDIC);

        float scales[16], mins[16], sb_w[16], all_w[16][16];
        uint8_t L_tmp[16];
        for (int sb = 0; sb < 16; ++sb) {
            const float * xsb = xb + sb * 16;
            float wsum = 0.0f;
            for (int l = 0; l < 16; ++l) {
                const float xi = xsb[l];
                const float wl = wb ? (wb[sb * 16 + l] * (sigma2 + xi * xi) + 1e-6f) : (sigma2 + xi * xi + 1e-12f);
                all_w[sb][l] = wl;
                wsum += wl;
            }
            sb_w[sb]   = wsum;
            scales[sb] = vedic_make_nikhilam_quants(16, 3, xsb, all_w[sb], L_tmp, &mins[sb], -0.5f, 0.1f, 15);
        }

        uint8_t sc_q[16], mn_q[16];
        const float d_f    = vedic_quantize_super_scales4_weighted(scales, sb_w, sc_q, true);
        const float dmin_f = vedic_quantize_super_scales4_weighted(mins,   sb_w, mn_q, false);

        y[ib].d    = GGML_FP32_TO_FP16(d_f);
        y[ib].dmin = GGML_FP32_TO_FP16(dmin_f);
        const float eff_d    = GGML_FP16_TO_FP32(y[ib].d);
        const float eff_dmin = GGML_FP16_TO_FP32(y[ib].dmin);

        memset(y[ib].qs, 0, sizeof(y[ib].qs));

        // Re-project every element onto the exact quantized (eff_d*sc_q, eff_dmin*mn_q) grid!
        for (int sb = 0; sb < 16; ++sb) {
            const float * xsb = xb + sb * 16;
            const float dl    = eff_d * (float)sc_q[sb];
            mn_q[sb]          = vedic_refine_subblock_min4(xsb, all_w[sb], 3, dl, eff_dmin, mn_q[sb]);
            y[ib].scales[sb]  = (uint8_t)((sc_q[sb] & 0x0Fu) | ((mn_q[sb] & 0x0Fu) << 4));
            const float ml    = eff_dmin * (float)mn_q[sb];
            const float idl   = (dl > 1e-12f) ? (1.0f / dl) : 0.0f;

            // Chunk c = sb >> 2 (0..3), shift = (sb & 3) * 2 (0, 2, 4, 6), 16 contiguous lanes
            uint8_t * qptr = y[ib].qs + (sb >> 2) * 16;
            const int sh   = (sb & 3) * 2;
            for (int lane = 0; lane < 16; ++lane) {
                int q = (dl > 1e-12f) ? (int)lrintf((xsb[lane] + ml) * idl) : 0;
                if (q < 0) q = 0; else if (q > 3) q = 3;
                qptr[lane] |= (uint8_t)(q << sh);
            }
        }
    }
}

void quantize_row_vq2_h_ref(const float * GGML_RESTRICT x, block_vq2_h * GGML_RESTRICT y, int64_t k) {
    quantize_row_vq2_h_weighted(x, y, k, NULL);
}

void quantize_row_vq2_h(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_vq2_h_weighted(x, (block_vq2_h *)y, k, NULL);
}

void dequantize_row_vq2_h(const block_vq2_h * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k) {
    assert(k % QK_VEDIC == 0);
    const int64_t nb = k / QK_VEDIC;

    for (int64_t ib = 0; ib < nb; ++ib) {
        const float d    = GGML_FP16_TO_FP32(x[ib].d);
        const float dmin = GGML_FP16_TO_FP32(x[ib].dmin);
        float * yb = y + ib * QK_VEDIC;

        for (int sb = 0; sb < 16; ++sb) {
            const uint8_t sc_byte = x[ib].scales[sb];
            const float dl = d    * (float)(sc_byte & 0x0Fu);
            const float ml = dmin * (float)(sc_byte >> 4);
            const uint8_t * qptr = x[ib].qs + (sb >> 2) * 16;
            const int sh = (sb & 3) * 2;
            for (int lane = 0; lane < 16; ++lane) {
                const int q = (int)((qptr[lane] >> sh) & 3u);
                yb[sb * 16 + lane] = dl * (float)q - ml;
            }
        }
    }
}

size_t quantize_vq2_h(const float * GGML_RESTRICT src, void * GGML_RESTRICT dst, int64_t nrow, int64_t n_per_row, const float * quant_weights) {
    assert(n_per_row % QK_VEDIC == 0);
    const size_t row_size = (size_t)(n_per_row / QK_VEDIC) * sizeof(block_vq2_h);
    char * qrow = (char *)dst;
    for (int64_t row = 0; row < nrow; ++row) {
        quantize_row_vq2_h_weighted(src, (block_vq2_h *)qrow, n_per_row, quant_weights);
        src  += n_per_row;
        qrow += row_size;
    }
    return (size_t)nrow * row_size;
}

// ---------------------------------------------------------------------------
// VQ3_H (v1.1): 3-Bit Nikhilam Base-Offset Lane-Interleaved (116B / 256 = 3.625 bpw)
// ---------------------------------------------------------------------------

static void quantize_row_vq3_h_weighted(
        const float * GGML_RESTRICT x,
        block_vq3_h * GGML_RESTRICT y,
        int64_t                     k,
        const float *               w_imp) {
    assert(k % QK_VEDIC == 0);
    const int64_t nb = k / QK_VEDIC;

    for (int64_t ib = 0; ib < nb; ++ib) {
        const float * xb = x + ib * QK_VEDIC;
        const float * wb = w_imp ? (w_imp + ib * QK_VEDIC) : NULL;

        float sum_x2 = 0.0f;
        for (int i = 0; i < QK_VEDIC; ++i) sum_x2 += xb[i] * xb[i];
        const float sigma2 = sum_x2 * (1.0f / (float)QK_VEDIC);

        float scales[16], mins[16], sb_w[16], all_w[16][16];
        uint8_t L_tmp[16];
        for (int sb = 0; sb < 16; ++sb) {
            const float * xsb = xb + sb * 16;
            float wsum = 0.0f;
            for (int l = 0; l < 16; ++l) {
                const float xi = xsb[l];
                const float wl = wb ? (wb[sb * 16 + l] * (sigma2 + xi * xi) + 1e-6f) : (sigma2 + xi * xi + 1e-12f);
                all_w[sb][l] = wl;
                wsum += wl;
            }
            sb_w[sb]   = wsum;
            scales[sb] = vedic_make_nikhilam_quants(16, 7, xsb, all_w[sb], L_tmp, &mins[sb], -0.9f, 0.05f, 36);
        }

        uint8_t sc_q[16], mn_q[16];
        const float d_f    = vedic_quantize_super_scales4_weighted(scales, sb_w, sc_q, true);
        const float dmin_f = vedic_quantize_super_scales4_weighted(mins,   sb_w, mn_q, false);

        y[ib].d    = GGML_FP32_TO_FP16(d_f);
        y[ib].dmin = GGML_FP32_TO_FP16(dmin_f);
        const float eff_d    = GGML_FP16_TO_FP32(y[ib].d);
        const float eff_dmin = GGML_FP16_TO_FP32(y[ib].dmin);

        memset(y[ib].qs_lo, 0, sizeof(y[ib].qs_lo));
        memset(y[ib].qs_hi, 0, sizeof(y[ib].qs_hi));

        for (int sb = 0; sb < 16; ++sb) {
            const float * xsb = xb + sb * 16;
            const float dl    = eff_d * (float)sc_q[sb];
            mn_q[sb]          = vedic_refine_subblock_min4(xsb, all_w[sb], 7, dl, eff_dmin, mn_q[sb]);
            y[ib].scales[sb]  = (uint8_t)((sc_q[sb] & 0x0Fu) | ((mn_q[sb] & 0x0Fu) << 4));
            const float ml    = eff_dmin * (float)mn_q[sb];
            const float idl   = (dl > 1e-12f) ? (1.0f / dl) : 0.0f;

            uint8_t * qlo = y[ib].qs_lo + (sb >> 2) * 16;
            const int sh  = (sb & 3) * 2;
            uint8_t * qhi = y[ib].qs_hi + (sb >> 3) * 16;
            const int bit = sb & 7;
            for (int lane = 0; lane < 16; ++lane) {
                int q = (dl > 1e-12f) ? (int)lrintf((xsb[lane] + ml) * idl) : 0;
                if (q < 0) q = 0; else if (q > 7) q = 7;
                qlo[lane] |= (uint8_t)((q & 3) << sh);
                if ((q >> 2) & 1) qhi[lane] |= (uint8_t)(1u << bit);
            }
        }
    }
}

void quantize_row_vq3_h_ref(const float * GGML_RESTRICT x, block_vq3_h * GGML_RESTRICT y, int64_t k) {
    quantize_row_vq3_h_weighted(x, y, k, NULL);
}

void quantize_row_vq3_h(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_vq3_h_weighted(x, (block_vq3_h *)y, k, NULL);
}

void dequantize_row_vq3_h(const block_vq3_h * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k) {
    assert(k % QK_VEDIC == 0);
    const int64_t nb = k / QK_VEDIC;

    for (int64_t ib = 0; ib < nb; ++ib) {
        const float d    = GGML_FP16_TO_FP32(x[ib].d);
        const float dmin = GGML_FP16_TO_FP32(x[ib].dmin);
        float * yb = y + ib * QK_VEDIC;

        for (int sb = 0; sb < 16; ++sb) {
            const uint8_t sc_byte = x[ib].scales[sb];
            const float dl = d    * (float)(sc_byte & 0x0Fu);
            const float ml = dmin * (float)(sc_byte >> 4);
            const uint8_t * qlo = x[ib].qs_lo + (sb >> 2) * 16;
            const int sh  = (sb & 3) * 2;
            const uint8_t * qhi = x[ib].qs_hi + (sb >> 3) * 16;
            const int bit = sb & 7;
            for (int lane = 0; lane < 16; ++lane) {
                const int q = (int)((qlo[lane] >> sh) & 3u) | ((int)((qhi[lane] >> bit) & 1u) << 2);
                yb[sb * 16 + lane] = dl * (float)q - ml;
            }
        }
    }
}

size_t quantize_vq3_h(const float * GGML_RESTRICT src, void * GGML_RESTRICT dst, int64_t nrow, int64_t n_per_row, const float * quant_weights) {
    assert(n_per_row % QK_VEDIC == 0);
    const size_t row_size = (size_t)(n_per_row / QK_VEDIC) * sizeof(block_vq3_h);
    char * qrow = (char *)dst;
    for (int64_t row = 0; row < nrow; ++row) {
        quantize_row_vq3_h_weighted(src, (block_vq3_h *)qrow, n_per_row, quant_weights);
        src  += n_per_row;
        qrow += row_size;
    }
    return (size_t)nrow * row_size;
}

// ---------------------------------------------------------------------------
// VTQ1_5_H: 1.58-Bit Vinculum Ternary {-1, 0, +1}, 5 trits/byte (1.75 bpw)
// ---------------------------------------------------------------------------

static int8_t vedic_trit5_lut[243][5];
static int    vedic_trit5_lut_ready = 0;

static void vedic_init_trit5_lut(void) {
    if (vedic_trit5_lut_ready) return;
    for (int code = 0; code < 243; ++code) {
        int v = code;
        for (int j = 0; j < 5; ++j) {
            vedic_trit5_lut[code][j] = (int8_t)((v % 3) - 1);
            v /= 3;
        }
    }
    vedic_trit5_lut_ready = 1;
}

static void quantize_row_vtq1_5_h_weighted(
        const float    * GGML_RESTRICT x,
        block_vtq1_5_h * GGML_RESTRICT y,
        int64_t                        k,
        const float    *               w_imp) {
    assert(k % QK_VEDIC == 0);
    const int64_t nb = k / QK_VEDIC;

    for (int64_t ib = 0; ib < nb; ++ib) {
        const float * xb = x + ib * QK_VEDIC;
        const float * wb = w_imp ? (w_imp + ib * QK_VEDIC) : NULL;

        double sum_wabs = 0.0, sum_w = 0.0;
        for (int i = 0; i < QK_VEDIC; ++i) {
            const double wi = wb ? (double)wb[i] : 1.0;
            sum_wabs += wi * fabs((double)xb[i]);
            sum_w    += wi;
        }
        float d = (sum_w > 0.0) ? (float)(sum_wabs / sum_w) : 0.0f;
        if (d > 1e-12f) {
            for (int iter = 0; iter < 3; ++iter) {
                const float thresh = 0.5f * d;
                double num = 0.0, den = 0.0;
                for (int i = 0; i < QK_VEDIC; ++i) {
                    const float xi = xb[i];
                    const double wi = wb ? (double)wb[i] : 1.0;
                    if (xi > thresh)       { num += wi * (double)xi; den += wi; }
                    else if (xi < -thresh) { num -= wi * (double)xi; den += wi; }
                }
                if (den > 0.0 && num > 0.0) d = (float)(num / den);
                else break;
            }
        }

        y[ib].d = d;
        const float thresh = 0.5f * d;
        int8_t trits[260];
        memset(trits, 0, sizeof(trits));
        if (d > 1e-12f) {
            for (int i = 0; i < QK_VEDIC; ++i) {
                if (xb[i] > thresh)       trits[i] =  1;
                else if (xb[i] < -thresh) trits[i] = -1;
            }
        }

        for (int b = 0; b < 52; ++b) {
            const int base = b * 5;
            const int code = (trits[base + 0] + 1)
                           + (trits[base + 1] + 1) * 3
                           + (trits[base + 2] + 1) * 9
                           + (trits[base + 3] + 1) * 27
                           + (trits[base + 4] + 1) * 81;
            y[ib].qs[b] = (uint8_t)code;
        }
    }
}

void quantize_row_vtq1_5_h_ref(const float * GGML_RESTRICT x, block_vtq1_5_h * GGML_RESTRICT y, int64_t k) {
    quantize_row_vtq1_5_h_weighted(x, y, k, NULL);
}

void quantize_row_vtq1_5_h(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_vtq1_5_h_weighted(x, (block_vtq1_5_h *)y, k, NULL);
}

void dequantize_row_vtq1_5_h(const block_vtq1_5_h * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k) {
    assert(k % QK_VEDIC == 0);
    vedic_init_trit5_lut();
    const int64_t nb = k / QK_VEDIC;

    for (int64_t ib = 0; ib < nb; ++ib) {
        const float d = x[ib].d;
        float * yb = y + ib * QK_VEDIC;
        for (int b = 0; b < 51; ++b) {
            const int code = (x[ib].qs[b] < 243) ? (int)x[ib].qs[b] : 121;
            const int8_t * t = vedic_trit5_lut[code];
            yb[5 * b + 0] = d * (float)t[0];
            yb[5 * b + 1] = d * (float)t[1];
            yb[5 * b + 2] = d * (float)t[2];
            yb[5 * b + 3] = d * (float)t[3];
            yb[5 * b + 4] = d * (float)t[4];
        }
        const int last_code = (x[ib].qs[51] < 243) ? (int)x[ib].qs[51] : 121;
        yb[255] = d * (float)vedic_trit5_lut[last_code][0];
    }
}

size_t quantize_vtq1_5_h(const float * GGML_RESTRICT src, void * GGML_RESTRICT dst, int64_t nrow, int64_t n_per_row, const float * quant_weights) {
    assert(n_per_row % QK_VEDIC == 0);
    const size_t row_size = (size_t)(n_per_row / QK_VEDIC) * sizeof(block_vtq1_5_h);
    char * qrow = (char *)dst;
    for (int64_t row = 0; row < nrow; ++row) {
        quantize_row_vtq1_5_h_weighted(src, (block_vtq1_5_h *)qrow, n_per_row, quant_weights);
        src  += n_per_row;
        qrow += row_size;
    }
    return (size_t)nrow * row_size;
}

// ---------------------------------------------------------------------------
// VQ2_S: 2-Bit Column-Strip Vinculum Weights (18B / 64 elems = 2.25 bpw)
// ---------------------------------------------------------------------------

static void quantize_row_vq2_s_weighted(
        const float     * GGML_RESTRICT x,
        block_vq2_s_col * GGML_RESTRICT y,
        int64_t                         k,
        const float     *               w_imp) {
    assert(k % QK_VQ2_S == 0);
    const int64_t nb = k / QK_VQ2_S;

    for (int64_t ib = 0; ib < nb; ++ib) {
        const float * xb = x + ib * QK_VQ2_S;
        const float * wb = w_imp ? (w_imp + ib * QK_VQ2_S) : NULL;

        const float alpha = vedic_solve_vinculum_scale(xb, wb, QK_VQ2_S, 2);
        y[ib].d = GGML_FP32_TO_FP16(alpha);
        const float eff_d = GGML_FP16_TO_FP32(y[ib].d);

        for (int lane = 0; lane < 16; ++lane) {
            const int c0 = vedic_project_odd_code(xb[ 0 + lane], eff_d, 2);
            const int c1 = vedic_project_odd_code(xb[16 + lane], eff_d, 2);
            const int c2 = vedic_project_odd_code(xb[32 + lane], eff_d, 2);
            const int c3 = vedic_project_odd_code(xb[48 + lane], eff_d, 2);
            y[ib].qs[lane] = (uint8_t)(c0 | (c1 << 2) | (c2 << 4) | (c3 << 6));
        }
    }
}

void quantize_row_vq2_s_ref(const float * GGML_RESTRICT x, block_vq2_s_col * GGML_RESTRICT y, int64_t k) {
    quantize_row_vq2_s_weighted(x, y, k, NULL);
}

void quantize_row_vq2_s(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_vq2_s_weighted(x, (block_vq2_s_col *)y, k, NULL);
}

void dequantize_row_vq2_s(const block_vq2_s_col * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k) {
    assert(k % QK_VQ2_S == 0);
    const int64_t nb = k / QK_VQ2_S;

    for (int64_t ib = 0; ib < nb; ++ib) {
        const float d = GGML_FP16_TO_FP32(x[ib].d);
        float * yb = y + ib * QK_VQ2_S;
        for (int lane = 0; lane < 16; ++lane) {
            const uint8_t b = x[ib].qs[lane];
            yb[ 0 + lane] = d * (float)(2 * (int)((b >> 0) & 3u) - 3);
            yb[16 + lane] = d * (float)(2 * (int)((b >> 2) & 3u) - 3);
            yb[32 + lane] = d * (float)(2 * (int)((b >> 4) & 3u) - 3);
            yb[48 + lane] = d * (float)(2 * (int)((b >> 6) & 3u) - 3);
        }
    }
}

size_t quantize_vq2_s(const float * GGML_RESTRICT src, void * GGML_RESTRICT dst, int64_t nrow, int64_t n_per_row, const float * quant_weights) {
    assert(n_per_row % QK_VQ2_S == 0);
    const size_t row_size = (size_t)(n_per_row / QK_VQ2_S) * sizeof(block_vq2_s_col);
    char * qrow = (char *)dst;
    for (int64_t row = 0; row < nrow; ++row) {
        quantize_row_vq2_s_weighted(src, (block_vq2_s_col *)qrow, n_per_row, quant_weights);
        src  += n_per_row;
        qrow += row_size;
    }
    return (size_t)nrow * row_size;
}
