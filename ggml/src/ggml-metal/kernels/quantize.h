#pragma once

#include "common.h"

void quantize_q1_0(device const float * src, device block_q1_0 & dst) {
    float sum_abs = 0.0f;
    for (int j = 0; j < QK1_0; j++) {
        sum_abs += fabs(src[j]);
    }
    dst.d = sum_abs / QK1_0;

    for (int j = 0; j < QK1_0 / 8; j++) {
        dst.qs[j] = 0;
    }
    for (int j = 0; j < QK1_0; j++) {
        if (src[j] >= 0.0f) {
            dst.qs[j / 8] |= (1 << (j % 8));
        }
    }
}

void quantize_q2_0(device const float * src, device block_q2_0 & dst) {
#pragma METAL fp math_mode(safe)
    float amax = 0.0f;
    for (int j = 0; j < QK2_0; j++) {
        float a = fabs(src[j]);
        if (a > amax) amax = a;
    }
    const float d = amax;
    dst.d = d;

    const float id = d > 0.0f ? 1.0f / d : 0.0f;

    for (int j = 0; j < QK2_0 / 4; j++) {
        dst.qs[j] = 0;
    }
    for (int j = 0; j < QK2_0; j++) {
        int q = (int)round(src[j] * id) + 1;
        q = max(0, min(3, q));
        dst.qs[j / 4] |= (q << (2 * (j % 4)));
    }
}

template<typename T>
void quantize_q4_0(device const T * src, device block_q4_0 & dst) {
#pragma METAL fp math_mode(safe)
    float amax = 0.0f; // absolute max
    float max  = 0.0f;

    for (int j = 0; j < QK4_0; j++) {
        const float v = (float) src[j];
        if (amax < fabs(v)) {
            amax = fabs(v);
            max  = v;
        }
    }

    const float d = max / -8;
    const float id = d ? 1.0f/d : 0.0f;

    dst.d = d;

    for (int j = 0; j < QK4_0/2; ++j) {
        const float x0 = (float) src[0       + j]*id;
        const float x1 = (float) src[QK4_0/2 + j]*id;

        const uint8_t xi0 = MIN(15, (int8_t)(x0 + 8.5f));
        const uint8_t xi1 = MIN(15, (int8_t)(x1 + 8.5f));

        dst.qs[j]  = xi0;
        dst.qs[j] |= xi1 << 4;
    }
}

template<typename T>
void quantize_q4_1(device const T * src, device block_q4_1 & dst) {
#pragma METAL fp math_mode(safe)
    float min = FLT_MAX;
    float max = -FLT_MAX;

    for (int j = 0; j < QK4_1; j++) {
        const float v = (float) src[j];
        if (min > v) min = v;
        if (max < v) max = v;
    }

    const float d = (max - min) / ((1 << 4) - 1);
    const float id = d ? 1.0f/d : 0.0f;

    dst.d = d;
    dst.m = min;

    for (int j = 0; j < QK4_1/2; ++j) {
        const float x0 = ((float) src[0       + j] - min)*id;
        const float x1 = ((float) src[QK4_1/2 + j] - min)*id;

        const uint8_t xi0 = MIN(15, (int8_t)(x0 + 0.5f));
        const uint8_t xi1 = MIN(15, (int8_t)(x1 + 0.5f));

        dst.qs[j]  = xi0;
        dst.qs[j] |= xi1 << 4;
    }
}

template<typename T>
void quantize_q5_0(device const T * src, device block_q5_0 & dst) {
#pragma METAL fp math_mode(safe)
    float amax = 0.0f; // absolute max
    float max  = 0.0f;

    for (int j = 0; j < QK5_0; j++) {
        const float v = (float) src[j];
        if (amax < fabs(v)) {
            amax = fabs(v);
            max  = v;
        }
    }

    const float d = max / -16;
    const float id = d ? 1.0f/d : 0.0f;

    dst.d = d;

    uint32_t qh = 0;
    for (int j = 0; j < QK5_0/2; ++j) {
        const float x0 = (float) src[0       + j]*id;
        const float x1 = (float) src[QK5_0/2 + j]*id;

        const uint8_t xi0 = MIN(31, (int8_t)(x0 + 16.5f));
        const uint8_t xi1 = MIN(31, (int8_t)(x1 + 16.5f));

        dst.qs[j] = (xi0 & 0xf) | ((xi1 & 0xf) << 4);
        qh |= ((xi0 & 0x10u) >> 4) << (j + 0);
        qh |= ((xi1 & 0x10u) >> 4) << (j + QK5_0/2);
    }

    thread const uint8_t * qh8 = (thread const uint8_t *)&qh;

    for (int j = 0; j < 4; ++j) {
        dst.qh[j] = qh8[j];
    }
}

template<typename T>
void quantize_q5_1(device const T * src, device block_q5_1 & dst) {
#pragma METAL fp math_mode(safe)
    float max = (float) src[0];
    float min = (float) src[0];

    for (int j = 1; j < QK5_1; j++) {
        const float v = (float) src[j];
        min = v < min ? v : min;
        max = v > max ? v : max;
    }

    const float d = (max - min) / 31;
    const float id = d ? 1.0f/d : 0.0f;

    dst.d = d;
    dst.m = min;

    uint32_t qh = 0;
    for (int j = 0; j < QK5_1/2; ++j) {
        const float x0 = ((float) src[0       + j] - min)*id;
        const float x1 = ((float) src[QK5_1/2 + j] - min)*id;

        const uint8_t xi0 = (uint8_t)(x0 + 0.5f);
        const uint8_t xi1 = (uint8_t)(x1 + 0.5f);

        dst.qs[j] = (xi0 & 0xf) | ((xi1 & 0xf) << 4);
        qh |= ((xi0 & 0x10u) >> 4) << (j + 0);
        qh |= ((xi1 & 0x10u) >> 4) << (j + QK5_1/2);
    }

    thread const uint8_t * qh8 = (thread const uint8_t *)&qh;

    for (int j = 0; j < 4; ++j) {
        dst.qh[j] = qh8[j];
    }
}

template<typename T>
void quantize_q8_0(device const T * src, device block_q8_0 & dst) {
#pragma METAL fp math_mode(safe)
    float amax = 0.0f; // absolute max

    for (int j = 0; j < QK8_0; j++) {
        const float v = (float) src[j];
        amax = MAX(amax, fabs(v));
    }

    const float d = amax / ((1 << 7) - 1);
    const float id = d ? 1.0f/d : 0.0f;

    dst.d = d;

    for (int j = 0; j < QK8_0; ++j) {
        const float x0 = (float) src[j]*id;

        dst.qs[j] = round(x0);
    }
}

template<typename T>
void quantize_iq4_nl(device const T * src, device block_iq4_nl & dst) {
#pragma METAL fp math_mode(safe)
    float amax = 0.0f; // absolute max
    float max  = 0.0f;

    for (int j = 0; j < QK4_NL; j++) {
        const float v = (float) src[j];
        if (amax < fabs(v)) {
            amax = fabs(v);
            max  = v;
        }
    }

    const float d = max / kvalues_iq4nl_f[0];
    const float id = d ? 1.0f/d : 0.0f;

    float sumqx = 0, sumq2 = 0;
    for (int j = 0; j < QK4_NL/2; ++j) {
        const float x0 = (float) src[0        + j]*id;
        const float x1 = (float) src[QK4_NL/2 + j]*id;

        const uint8_t xi0 = best_index_int8(16, kvalues_iq4nl_f, x0);
        const uint8_t xi1 = best_index_int8(16, kvalues_iq4nl_f, x1);

        dst.qs[j] = xi0 | (xi1 << 4);

        const float v0 = kvalues_iq4nl_f[xi0];
        const float v1 = kvalues_iq4nl_f[xi1];
        const float w0 = (float) src[0        + j]*(float) src[0        + j];
        const float w1 = (float) src[QK4_NL/2 + j]*(float) src[QK4_NL/2 + j];
        sumqx += w0*v0*(float) src[j] + w1*v1*(float) src[QK4_NL/2 + j];
        sumq2 += w0*v0*v0 + w1*v1*v1;

    }

    dst.d = sumq2 > 0 ? sumqx/sumq2 : d;
}

void quantize_tq2_0(device const float * src, device block_tq2_0 & dst) {
#pragma METAL fp math_mode(safe)
    float amax = 0.0f; // absolute max

    for (int j = 0; j < QK_K; j++) {
        const float v = src[j];
        amax = MAX(amax, fabs(v));
    }

    const float d = amax;
    const float id = d ? 1.0f/d : 0.0f;

    dst.d = (half) d;

    for (int j = 0; j < QK_K/4; j += 32) {
        for (int m = 0; m < 32; ++m) {
            uint8_t q = 0;
            for (int n = 0; n < 4; ++n) {
                // -1, 0, 1 -> 0, 1, 2
                int xi = (int)round(src[m + n*32] * id) + 1;
                q += (uint8_t)((xi & 3) << (2*n));
            }
            dst.qs[j + m] = q;
        }
        src += 4*32;
    }
}

template<typename T>
void quantize_kv_nq4_h(device const T * src, device block_kv_nq4_h & dst) {
#pragma METAL fp math_mode(safe)
    float xmin = (float) src[0];
    float xmax = xmin;
    for (int i = 1; i < QK_KV_NQ4_H; ++i) {
        const float v = (float) src[i];
        xmin = v < xmin ? v : xmin;
        xmax = v > xmax ? v : xmax;
    }

    const float range = xmax - xmin;
    const float d     = range / 15.0f;
    const float base  = xmin + 8.0f * d;

    dst.d    = (half) d;
    dst.base = (half) base;

    const float base_f = (float) dst.base;
    const float d_f    = (float) dst.d;
    const float id_f   = d_f > 0.0f ? (1.0f / d_f) : (d > 0.0f ? (1.0f / d) : 0.0f);

    for (int i = 0; i < QK_KV_NQ4_H / 2; ++i) {
        const float v0 = ((float) src[2*i + 0] - base_f) * id_f;
        const float v1 = ((float) src[2*i + 1] - base_f) * id_f;

        const int q0 = clamp((int) rint(v0) + 8, 0, 15);
        const int q1 = clamp((int) rint(v1) + 8, 0, 15);

        dst.qs[i] = (uint8_t) ((q0 & 0x0F) | ((q1 & 0x0F) << 4));
    }
}

template<typename T>
void quantize_kv_nq2_h(device const T * src, device block_kv_nq2_h & dst) {
#pragma METAL fp math_mode(safe)
    float mean = 0.0f;
    for (int i = 0; i < QK_KV_NQ2_H; ++i) {
        mean += (float) src[i];
    }
    mean *= (1.0f / (float) QK_KV_NQ2_H);

    float var = 0.0f;
    for (int i = 0; i < QK_KV_NQ2_H; ++i) {
        const float diff = (float) src[i] - mean;
        var += diff * diff;
    }
    const float stdev = sqrt(var * (1.0f / (float) QK_KV_NQ2_H));

    float base = mean;
    float d    = 0.50f * stdev;

    if (d > 1e-12f) {
        for (int iter = 0; iter < 3; ++iter) {
            const float inv_d = 1.0f / d;
            float sum_q  = 0.0f;
            float sum_qq = 0.0f;
            float sum_xq = 0.0f;
            float sum_x  = 0.0f;

            for (int i = 0; i < QK_KV_NQ2_H; ++i) {
                const float xi = (float) src[i];
                const float z  = (xi - base) * inv_d;
                float q;
                if      (z < -2.0f) q = -3.0f;
                else if (z <  0.0f) q = -1.0f;
                else if (z <  2.0f) q =  1.0f;
                else                q =  3.0f;

                sum_x  += xi;
                sum_q  += q;
                sum_qq += q * q;
                sum_xq += xi * q;
            }

            const float n_f = (float) QK_KV_NQ2_H;
            const float det = n_f * sum_qq - sum_q * sum_q;
            if (fabs(det) > 1e-9f) {
                const float new_base = (sum_qq * sum_x - sum_q * sum_xq) / det;
                const float new_d    = (n_f * sum_xq - sum_q * sum_x)    / det;
                if (new_d > 1e-12f) {
                    base = new_base;
                    d    = new_d;
                }
            }
        }
    }

    dst.d    = (half) d;
    dst.base = (half) base;

    const float base_f = (float) dst.base;
    const float d_f    = (float) dst.d;
    const float inv_df = d_f > 0.0f ? (1.0f / d_f) : 0.0f;

    for (int i = 0; i < QK_KV_NQ2_H / 4; ++i) {
        uint8_t packed = 0;
        for (int j = 0; j < 4; ++j) {
            const float z = ((float) src[4*i + j] - base_f) * inv_df;
            uint8_t code;
            if      (z < -2.0f) code = 0;
            else if (z <  0.0f) code = 1;
            else if (z <  2.0f) code = 2;
            else                code = 3;
            packed |= (uint8_t) (code << (2 * j));
        }
        dst.qs[i] = packed;
    }
}
