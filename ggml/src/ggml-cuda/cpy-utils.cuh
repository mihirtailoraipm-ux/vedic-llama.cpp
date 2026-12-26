#pragma once

#include "ggml-common.h"
#include "convert.cuh"

static __device__ __forceinline__ int best_index_int8(int n, const int8_t * val, float x) {
    if (x <= val[0]) return 0;
    if (x >= val[n-1]) return n-1;
    int ml = 0, mu = n-1;
    while (mu-ml > 1) {
        int mav = (ml+mu)/2;
        if (x < val[mav]) mu = mav; else ml = mav;
    }
    return x - val[mu-1] < val[mu] - x ? mu-1 : mu;
}

static __device__ void quantize_f32_q4_0_block(const float * __restrict__ x, block_q4_0 * __restrict__ y) {
    float amax = 0.0f;
    float vmax = 0.0f;

    for (int j = 0; j < QK4_0; ++j) {
        const float v = x[j];
        if (amax < fabsf(v)) {
            amax = fabsf(v);
            vmax = v;
        }
    }

    const float d  = vmax / -8;
    const float id = d ? 1.0f/d : 0.0f;

    y->d = d;

    for (int j = 0; j < QK4_0/2; ++j) {
        const float x0 = x[0       + j]*id;
        const float x1 = x[QK4_0/2 + j]*id;

        const uint8_t xi0 = min(15, (int8_t)(x0 + 8.5f));
        const uint8_t xi1 = min(15, (int8_t)(x1 + 8.5f));

        y->qs[j]  = xi0;
        y->qs[j] |= xi1 << 4;
    }
}

static __device__ void quantize_f32_q4_1_block(const float * __restrict__ x, block_q4_1 * __restrict__ y) {
    float vmin = FLT_MAX;
    float vmax = -FLT_MAX;

    for (int j = 0; j < QK4_1; ++j) {
        const float v = x[j];
        if (v < vmin) vmin = v;
        if (v > vmax) vmax = v;
    }

    const float d  = (vmax - vmin) / ((1 << 4) - 1);
    const float id = d ? 1.0f/d : 0.0f;

    y->dm.x = d;
    y->dm.y = vmin;

    for (int j = 0; j < QK4_1/2; ++j) {
        const float x0 = (x[0       + j] - vmin)*id;
        const float x1 = (x[QK4_1/2 + j] - vmin)*id;

        const uint8_t xi0 = min(15, (int8_t)(x0 + 0.5f));
        const uint8_t xi1 = min(15, (int8_t)(x1 + 0.5f));

        y->qs[j]  = xi0;
        y->qs[j] |= xi1 << 4;
    }
}

static __device__ void quantize_f32_q5_0_block(const float * __restrict__ x, block_q5_0 * __restrict__ y) {
    float amax = 0.0f;
    float vmax = 0.0f;

    for (int j = 0; j < QK5_0; ++j) {
        const float v = x[j];
        if (amax < fabsf(v)) {
            amax = fabsf(v);
            vmax = v;
        }
    }

    const float d  = vmax / -16;
    const float id = d ? 1.0f/d : 0.0f;

    y->d = d;

    uint32_t qh = 0;
    for (int j = 0; j < QK5_0/2; ++j) {
        const float x0 = x[0       + j]*id;
        const float x1 = x[QK5_0/2 + j]*id;

        const uint8_t xi0 = min(31, (int8_t)(x0 + 16.5f));
        const uint8_t xi1 = min(31, (int8_t)(x1 + 16.5f));

        y->qs[j]  = (xi0 & 0xf) | ((xi1 & 0xf) << 4);
        qh |= ((xi0 & 0x10u) >> 4) << (j + 0);
        qh |= ((xi1 & 0x10u) >> 4) << (j + QK5_0/2);
    }
    memcpy(y->qh, &qh, sizeof(qh));
}

static __device__ void quantize_f32_q5_1_block(const float * __restrict__ x, block_q5_1 * __restrict__ y) {
    float min = x[0];
    float max = x[0];

    for (int j = 1; j < QK5_1; ++j) {
        const float v = x[j];
        min = v < min ? v : min;
        max = v > max ? v : max;
    }

    const float d  = (max - min) / 31;
    const float id = d ? 1.0f/d : 0.0f;

    y->dm.x = d;
    y->dm.y = min;

    uint32_t qh = 0;
    for (int j = 0; j < QK5_1/2; ++j) {
        const float x0 = (x[0       + j] - min)*id;
        const float x1 = (x[QK5_1/2 + j] - min)*id;

        const uint8_t xi0 = (uint8_t)(x0 + 0.5f);
        const uint8_t xi1 = (uint8_t)(x1 + 0.5f);

        y->qs[j]  = (xi0 & 0xf) | ((xi1 & 0xf) << 4);
        qh |= ((xi0 & 0x10u) >> 4) << (j + 0);
        qh |= ((xi1 & 0x10u) >> 4) << (j + QK5_1/2);
    }
    memcpy(y->qh, &qh, sizeof(qh));
}

static __device__ void quantize_f32_q8_0_block(const float * __restrict__ x, block_q8_0 * __restrict__ y) {
    float amax = 0.0f; // absolute max

    for (int j = 0; j < QK8_0; j++) {
        const float v = x[j];
        amax = fmaxf(amax, fabsf(v));
    }

    const float d = amax / ((1 << 7) - 1);
    const float id = d ? 1.0f/d : 0.0f;

    y->d = d;

    for (int j = 0; j < QK8_0; ++j) {
        const float x0 = x[j]*id;
        y->qs[j] = roundf(x0);
    }
}

static __device__ void quantize_f32_iq4_nl_block(const float * __restrict__ x, block_iq4_nl * __restrict__ y) {
    float amax = 0.0f;
    float vmax = 0.0f;

    for (int j = 0; j < QK4_NL; ++j) {
        const float v = x[j];
        if (amax < fabsf(v)) {
            amax = fabsf(v);
            vmax = v;
        }
    }

    float d = vmax / kvalues_iq4nl[0];
    const float id = d ? 1.0f/d : 0.0f;

    float sumqx = 0, sumq2 = 0;
    for (int j = 0; j < QK4_NL/2; ++j) {
        const float x0 = x[0        + j]*id;
        const float x1 = x[QK4_NL/2 + j]*id;
        const uint8_t xi0 = best_index_int8(16, kvalues_iq4nl, x0);
        const uint8_t xi1 = best_index_int8(16, kvalues_iq4nl, x1);
        y->qs[j] = xi0 | (xi1 << 4);
        const float v0 = kvalues_iq4nl[xi0];
        const float v1 = kvalues_iq4nl[xi1];
        const float w0 = x[0        + j]*x[0        + j];
        const float w1 = x[QK4_NL/2 + j]*x[QK4_NL/2 + j];
        sumqx += w0*v0*x[j] + w1*v1*x[QK4_NL/2 + j];
        sumq2 += w0*v0*v0 + w1*v1*v1;
    }

    y->d = sumq2 > 0 ? sumqx/sumq2 : d;
}

// Wrapper functions for cpy.cu compatibility
static __device__ void cpy_blck_f32_q4_0(const char * cxi, char * cdsti) {
    quantize_f32_q4_0_block((const float *)cxi, (block_q4_0 *)cdsti);
}

static __device__ void cpy_blck_f32_q4_1(const char * cxi, char * cdsti) {
    quantize_f32_q4_1_block((const float *)cxi, (block_q4_1 *)cdsti);
}

static __device__ void cpy_blck_f32_q5_0(const char * cxi, char * cdsti) {
    quantize_f32_q5_0_block((const float *)cxi, (block_q5_0 *)cdsti);
}

static __device__ void cpy_blck_f32_q5_1(const char * cxi, char * cdsti) {
    quantize_f32_q5_1_block((const float *)cxi, (block_q5_1 *)cdsti);
}

static __device__ void cpy_blck_f32_q8_0(const char * cxi, char * cdsti) {
    quantize_f32_q8_0_block((const float *)cxi, (block_q8_0 *)cdsti);
}

static __device__ void cpy_blck_f32_iq4_nl(const char * cxi, char * cdsti) {
    quantize_f32_iq4_nl_block((const float *)cxi, (block_iq4_nl *)cdsti);
}

static __device__ void quantize_f32_kv_nq4_h_block(const float * __restrict__ x, block_kv_nq4_h * __restrict__ y) {
    float xmin = x[0];
    float xmax = x[0];
    for (int j = 1; j < QK_KV_NQ4_H; ++j) {
        const float v = x[j];
        xmin = fminf(xmin, v);
        xmax = fmaxf(xmax, v);
    }

    const float d    = (xmax - xmin) / 15.0f;
    const float base = xmin + 8.0f * d;
    y->d    = vedic_cuda_fp32_to_fp16(d);
    y->base = vedic_cuda_fp32_to_fp16(base);

    const float d_f    = vedic_cuda_fp16_to_fp32(y->d);
    const float base_f = vedic_cuda_fp16_to_fp32(y->base);
    const float id_f   = (d_f > 0.0f) ? (1.0f / d_f) : ((d > 0.0f) ? (1.0f / d) : 0.0f);

    for (int i = 0; i < QK_KV_NQ4_H / 2; ++i) {
        const float v0 = (x[2 * i + 0] - base_f) * id_f;
        const float v1 = (x[2 * i + 1] - base_f) * id_f;
        int q0 = __float2int_rn(v0) + 8;
        int q1 = __float2int_rn(v1) + 8;
        q0 = q0 < 0 ? 0 : (q0 > 15 ? 15 : q0);
        q1 = q1 < 0 ? 0 : (q1 > 15 ? 15 : q1);
        y->qs[i] = (uint8_t)q0 | ((uint8_t)q1 << 4);
    }
}

static __device__ void quantize_f32_kv_nq2_h_block(const float * __restrict__ x, block_kv_nq2_h * __restrict__ y) {
    float sum_val = 0.0f;
    for (int i = 0; i < QK_KV_NQ2_H; ++i) {
        sum_val += x[i];
    }
    const float mean = sum_val * (1.0f / float(QK_KV_NQ2_H));

    float var = 0.0f;
    for (int i = 0; i < QK_KV_NQ2_H; ++i) {
        const float diff = x[i] - mean;
        var += diff * diff;
    }
    float base = mean;
    float d    = 0.50f * sqrtf(var * (1.0f / float(QK_KV_NQ2_H)));

    if (d > 1e-12f) {
        for (int iter = 0; iter < 3; ++iter) {
            const float inv_d = 1.0f / d;
            float sum_q  = 0.0f;
            float sum_qq = 0.0f;
            float sum_xq = 0.0f;
            for (int i = 0; i < QK_KV_NQ2_H; ++i) {
                const float xi = x[i];
                const float z  = (xi - base) * inv_d;
                const float q  = (z < -2.0f) ? -3.0f : ((z < 0.0f) ? -1.0f : ((z < 2.0f) ? 1.0f : 3.0f));
                sum_q  += q;
                sum_qq += q * q;
                sum_xq += xi * q;
            }
            const float n_f = float(QK_KV_NQ2_H);
            const float det = n_f * sum_qq - sum_q * sum_q;
            if (fabsf(det) > 1e-9f) {
                const float new_base = (sum_qq * sum_val - sum_q * sum_xq) / det;
                const float new_d    = (n_f    * sum_xq  - sum_q * sum_val) / det;
                if (new_d > 1e-12f) {
                    base = new_base;
                    d    = new_d;
                }
            }
        }
    }

    y->d    = vedic_cuda_fp32_to_fp16(d);
    y->base = vedic_cuda_fp32_to_fp16(base);

    const float d_f    = vedic_cuda_fp16_to_fp32(y->d);
    const float base_f = vedic_cuda_fp16_to_fp32(y->base);
    const float inv_df = (d_f > 0.0f) ? (1.0f / d_f) : 0.0f;

    for (int i = 0; i < QK_KV_NQ2_H / 4; ++i) {
        uint8_t packed = 0;
        for (int j = 0; j < 4; ++j) {
            const float   z    = (x[4 * i + j] - base_f) * inv_df;
            const uint8_t code = (z < -2.0f) ? 0u : ((z < 0.0f) ? 1u : ((z < 2.0f) ? 2u : 3u));
            packed |= (uint8_t)(code << (2 * j));
        }
        y->qs[i] = packed;
    }
}

static __device__ void cpy_blck_f32_kv_nq4_h(const char * cxi, char * cdsti) {
    quantize_f32_kv_nq4_h_block((const float *)cxi, (block_kv_nq4_h *)cdsti);
}

static __device__ void cpy_blck_f32_kv_nq2_h(const char * cxi, char * cdsti) {
    quantize_f32_kv_nq2_h_block((const float *)cxi, (block_kv_nq2_h *)cdsti);
}

template<typename src_t, typename dst_t>
static __device__ void cpy_1_scalar(const char * cxi, char * cdsti) {
    *(dst_t *) cdsti = ggml_cuda_cast<dst_t>(*(const src_t *) cxi);
}
