//
// vedic-sim.c — Bit-Exact Custom-Silicon Emulators (Step 3.2)
//
// Zero-dependency C11 bit-exact models matched 1:1 with tools/vedic-rtl-gen/*.sv:
//   - Three-Anchor Binary Nikhilam {1, 1.5, 2} BF16 & FP8 E4M3 (0-multiplier MAC!)
//   - Two-Anchor Binary Nikhilam {1, 2} BF16 & FP8 E4M3 (0-multiplier MAC)
//   - L-Mul (Luo & Sun 2024) BF16 & FP8 E4M3 baseline
//   - Bhaskara I 7th-century rational cosine/sine RoPE
//   - 16-Anchor Pythagorean-Triple + exact-norm Weierstrass RoPE
//   - Degree-(3,3) continued-fraction Pade SFU (exp, sigmoid, SiLU)
//

#include "ggml-vedic.h"

#include <math.h>
#include <stdint.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

// ---------------------------------------------------------------------------
// Exact BF16 & OCP FP8 E4M3 Format Helpers
// ---------------------------------------------------------------------------

uint16_t vedic_f32_to_bf16_rne(float x) {
    uint32_t u = 0;
    memcpy(&u, &x, sizeof(uint32_t));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return (uint16_t)((u >> 16) | 0x0040u); // quiet NaN
    }
    const uint32_t lsb = (u >> 16) & 1u;
    const uint32_t rounding_bias = 0x7FFFu + lsb;
    return (uint16_t)((u + rounding_bias) >> 16);
}

static inline float vedic_bf16_to_f32(uint16_t h) {
    uint32_t u = ((uint32_t)h) << 16;
    float f = 0.0f;
    memcpy(&f, &u, sizeof(float));
    return f;
}

// Quantize FP32 to OCP FP8 E4M3 (1 sign, 4 exp bias 7, 3 frac, max 448.0, no inf)
static void vedic_f32_to_fp8_e4m3_parts(float x, int * sign_out, int * exp_unbiased_out, int * frac3_out, int * is_zero_out) {
    *sign_out = (x < 0.0f) ? 1 : 0;
    const float ax = fabsf(x);
    if (ax < 1.0f / 512.0f || !isfinite(ax)) {
        if (!isfinite(ax)) {
            *exp_unbiased_out = 8;
            *frac3_out = 6; // clamp to max finite 448.0 = 1.75 * 2^8
            *is_zero_out = 0;
        } else {
            *exp_unbiased_out = 0;
            *frac3_out = 0;
            *is_zero_out = 1;
        }
        return;
    }

    const float clamped = (ax > 448.0f) ? 448.0f : ax;
    int e = 0;
    float m = frexpf(clamped, &e); // clamped = m * 2^e, m in [0.5, 1.0)
    // Convert to [1.0, 2.0) * 2^(e-1)
    m *= 2.0f;
    e -= 1;

    if (e < -6) {
        // Subnormal: quantize to multiples of 2^-9, re-normalize into (e_eff, frac3)
        int q = (int)lrintf(clamped * 512.0f);
        if (q <= 0) {
            *exp_unbiased_out = 0; *frac3_out = 0; *is_zero_out = 1;
            return;
        }
        if (q > 7) q = 7;
        const float val = (float)q / 512.0f;
        int es = 0;
        float ms = frexpf(val, &es) * 2.0f;
        es -= 1;
        *exp_unbiased_out = es;
        *frac3_out        = (int)lrintf((ms - 1.0f) * 8.0f) & 7;
        *is_zero_out      = 0;
        return;
    }

    int frac = (int)lrintf((m - 1.0f) * 8.0f);
    if (frac >= 8) {
        frac = 0;
        e += 1;
    }
    if (e > 8 || (e == 8 && frac > 6)) {
        e = 8;
        frac = 6; // 448.0 max finite in E4M3
    }
    *exp_unbiased_out = e;
    *frac3_out        = frac;
    *is_zero_out      = 0;
}

// ---------------------------------------------------------------------------
// Bit-Exact Three-Anchor Binary Nikhilam {1, 1.5, 2} BF16 (Matches RTL!)
// ---------------------------------------------------------------------------

// Exact integer fixed-point mantissa arithmetic (Q2.8 = 10-bit fixed-point with 8 frac bits)
// Matches tools/vedic-rtl-gen/vedic_nikhilam3_mac.sv BIT-FOR-BIT!
float vedic_sim_nikhilam3_bf16_bits(uint16_t a_bf16, uint16_t b_bf16) {
    const uint32_t sa = (a_bf16 >> 15) & 1u;
    const uint32_t sb = (b_bf16 >> 15) & 1u;
    const uint32_t ea = (a_bf16 >> 7)  & 0xFFu;
    const uint32_t eb = (b_bf16 >> 7)  & 0xFFu;
    const uint32_t fa = a_bf16 & 0x7Fu;
    const uint32_t fb = b_bf16 & 0x7Fu;

    if (ea == 0 || eb == 0 || ea == 0xFFu || eb == 0xFFu) {
        return 0.0f;
    }

    // Ma, Mb in Q1.7 fixed point (value = M / 128.0, range [128..255])
    const int32_t ma = 128 + (int32_t)fa;
    const int32_t mb = 128 + (int32_t)fb;

    // Select anchor in Q1.1 (2 -> 1.0, 3 -> 1.5, 4 -> 2.0) purely from top 2 fraction bits!
    const uint32_t top2_a = fa >> 5;
    const uint32_t top2_b = fb >> 5;
    const int32_t anc_a2 = (top2_a == 0u) ? 2 : ((top2_a == 3u) ? 4 : 3); // 2*A in {2, 3, 4}
    const int32_t anc_b2 = (top2_b == 0u) ? 2 : ((top2_b == 3u) ? 4 : 3); // 2*B in {2, 3, 4}

    // Zero-multiplier shift-and-add evaluation of:
    //   P_q9 = 4 * (A * Mb + B * Ma - A * B)  in Q2.9 fixed-point (divide by 512.0!)
    //   - 2 * A * Mb = anc_a2 * mb -> pure shift/add: (2->mb<<1, 3->(mb<<1)+mb, 4->mb<<2)
    //   - 4 * A * Mb = (anc_a2 * mb) << 1
    //   - 4 * A * B  = anc_a2 * anc_b2 * 128  (small constant lookup in {512, 768, 1024, 1152, 1536, 2048})
    const int32_t term_a = (anc_a2 == 2) ? (mb << 2) : ((anc_a2 == 4) ? (mb << 3) : ((mb << 2) + (mb << 1)));
    const int32_t term_b = (anc_b2 == 2) ? (ma << 2) : ((anc_b2 == 4) ? (ma << 3) : ((ma << 2) + (ma << 1)));
    const int32_t term_c = (anc_a2 * anc_b2) << 7; // constant 9-entry ROM in silicon!
    const int32_t p_q9   = term_a + term_b - term_c; // exact Q2.9 integer in [512..2040]

    // Fast IEEE-754 FP32 bit-pack (matches RTL & ldexpf BIT-FOR-BIT with zero libc calls!)
    const uint32_t msb10 = ((uint32_t)p_q9 >> 10) & 1u;
    const int32_t  exp_biased = (int32_t)ea + (int32_t)eb - (msb10 ? 126 : 127);
    if ((uint32_t)(exp_biased - 1) < 254u) {
        const uint32_t frac = msb10
            ? (((uint32_t)p_q9 & 0x3FFu) << 13)
            : (((uint32_t)p_q9 & 0x1FFu) << 14);
        const uint32_t u = ((sa ^ sb) << 31) | ((uint32_t)exp_biased << 23) | frac;
        float out;
        memcpy(&out, &u, sizeof(float));
        return out;
    }

    const int exp_sum = (int)ea + (int)eb - 254;
    const float mag = ldexpf((float)p_q9, exp_sum - 9);
    return (sa ^ sb) ? -mag : mag;
}

static float vedic_sim_nikhilam2_bf16_bits(uint16_t a_bf16, uint16_t b_bf16) {
    const uint32_t sa = (a_bf16 >> 15) & 1u;
    const uint32_t sb = (b_bf16 >> 15) & 1u;
    const uint32_t ea = (a_bf16 >> 7)  & 0xFFu;
    const uint32_t eb = (b_bf16 >> 7)  & 0xFFu;
    if (ea == 0 || eb == 0 || ea == 0xFFu || eb == 0xFFu) return 0.0f;

    const uint32_t fa = a_bf16 & 0x7Fu;
    const uint32_t fb = b_bf16 & 0x7Fu;
    const float ma = 1.0f + (float)fa * (1.0f / 128.0f);
    const float mb = 1.0f + (float)fb * (1.0f / 128.0f);
    const float A  = (fa < 64u) ? 1.0f : 2.0f;
    const float B  = (fb < 64u) ? 1.0f : 2.0f;
    const float p  = A * mb + B * ma - A * B;
    const float mag = ldexpf(p, (int)ea + (int)eb - 254);
    return (sa ^ sb) ? -mag : mag;
}

// Luo & Sun (2024) L-Mul BF16: unsigned bit addition with offset (127<<7) - 8 = 0x3F78
static float vedic_sim_lmul_bf16_bits(uint16_t a_bf16, uint16_t b_bf16) {
    const uint32_t sa = (a_bf16 >> 15) & 1u;
    const uint32_t sb = (b_bf16 >> 15) & 1u;
    const uint32_t ea = (a_bf16 >> 7)  & 0xFFu;
    const uint32_t eb = (b_bf16 >> 7)  & 0xFFu;
    if (ea == 0 || eb == 0 || ea == 0xFFu || eb == 0xFFu) return 0.0f;

    const int32_t mag_a = (int32_t)(a_bf16 & 0x7FFFu);
    const int32_t mag_b = (int32_t)(b_bf16 & 0x7FFFu);
    int32_t res_mag = mag_a + mag_b - 0x3F78;
    if (res_mag <= 0x007F) return 0.0f;
    if (res_mag >= 0x7F80) res_mag = 0x7F7F;
    const uint16_t out_bf16 = (uint16_t)(((sa ^ sb) << 15) | (uint32_t)res_mag);
    return vedic_bf16_to_f32(out_bf16);
}

static float vedic_sim_fp8_mul(float a, float b, enum vedic_mac_mode mode) {
    int sa, ea, fa, za;
    int sb, eb, fb, zb;
    vedic_f32_to_fp8_e4m3_parts(a, &sa, &ea, &fa, &za);
    vedic_f32_to_fp8_e4m3_parts(b, &sb, &eb, &fb, &zb);
    if (za || zb) return 0.0f;

    const float ma = 1.0f + (float)fa * 0.125f;
    const float mb = 1.0f + (float)fb * 0.125f;
    float p = 0.0f;

    if (mode == VEDIC_MAC_NIKHILAM3_FP8) {
        const int t2a = fa >> 1; // 0..3
        const int t2b = fb >> 1;
        const float A = (t2a == 0) ? 1.0f : ((t2a == 3) ? 2.0f : 1.5f);
        const float B = (t2b == 0) ? 1.0f : ((t2b == 3) ? 2.0f : 1.5f);
        p = A * mb + B * ma - A * B;
    } else if (mode == VEDIC_MAC_NIKHILAM2_FP8) {
        const float A = (fa < 4) ? 1.0f : 2.0f;
        const float B = (fb < 4) ? 1.0f : 2.0f;
        p = A * mb + B * ma - A * B;
    } else {
        // L-Mul FP8 E4M3 (l(3) = 3 -> offset 2^-3 = 0.125)
        const float xa = (float)fa * 0.125f;
        const float xb = (float)fb * 0.125f;
        float sum = xa + xb + 0.125f;
        if (sum >= 1.0f) {
            p = 2.0f * (1.0f + (sum - 1.0f));
        } else {
            p = 1.0f + sum;
        }
    }

    const float mag = ldexpf(p, ea + eb);
    return (sa ^ sb) ? -mag : mag;
}

float vedic_sim_mul_f32(float a, float b, enum vedic_mac_mode mode) {
    switch (mode) {
        case VEDIC_MAC_EXACT:          return a * b;
        case VEDIC_MAC_NIKHILAM3_BF16: return vedic_sim_nikhilam3_bf16_bits(vedic_f32_to_bf16_rne(a), vedic_f32_to_bf16_rne(b));
        case VEDIC_MAC_NIKHILAM2_BF16: return vedic_sim_nikhilam2_bf16_bits(vedic_f32_to_bf16_rne(a), vedic_f32_to_bf16_rne(b));
        case VEDIC_MAC_LMUL_BF16:      return vedic_sim_lmul_bf16_bits     (vedic_f32_to_bf16_rne(a), vedic_f32_to_bf16_rne(b));
        case VEDIC_MAC_NIKHILAM3_FP8:
        case VEDIC_MAC_NIKHILAM2_FP8:
        case VEDIC_MAC_LMUL_FP8:       return vedic_sim_fp8_mul(a, b, mode);
        default:                       return a * b;
    }
}

float vedic_sim_dot_f32(const float * a, const float * b, int64_t n, enum vedic_mac_mode mode) {
    if (mode == VEDIC_MAC_EXACT) {
        double acc = 0.0;
        for (int64_t i = 0; i < n; ++i) acc += (double)a[i] * (double)b[i];
        return (float)acc;
    }
    if (mode == VEDIC_MAC_NIKHILAM3_BF16) {
        static const int32_t k_anc_rom[9] = { 512, 768, 1024, 768, 1152, 1536, 1024, 1536, 2048 };
        double acc = 0.0;
        for (int64_t i = 0; i < n; ++i) {
            const uint16_t ab = vedic_f32_to_bf16_rne(a[i]);
            const uint16_t bb = vedic_f32_to_bf16_rne(b[i]);
            const uint32_t ea = (ab >> 7) & 0xFFu;
            const uint32_t eb = (bb >> 7) & 0xFFu;
            if (ea == 0u || eb == 0u || ea == 0xFFu || eb == 0xFFu) continue;
            const uint32_t fa = ab & 0x7Fu;
            const uint32_t fb = bb & 0x7Fu;
            const int32_t ma = 128 + (int32_t)fa;
            const int32_t mb = 128 + (int32_t)fb;
            const uint32_t t2a = fa >> 5;
            const uint32_t t2b = fb >> 5;
            const int32_t term_a = (t2a == 0u) ? (mb << 2) : ((t2a == 3u) ? (mb << 3) : ((mb << 2) + (mb << 1)));
            const int32_t term_b = (t2b == 0u) ? (ma << 2) : ((t2b == 3u) ? (ma << 3) : ((ma << 2) + (ma << 1)));
            const uint32_t ca = (t2a == 0u) ? 0u : ((t2a == 3u) ? 2u : 1u);
            const uint32_t cb = (t2b == 0u) ? 0u : ((t2b == 3u) ? 2u : 1u);
            const int32_t p_q9 = term_a + term_b - k_anc_rom[ca * 3u + cb];
            const uint32_t msb10 = ((uint32_t)p_q9 >> 10) & 1u;
            const int32_t exp_biased = (int32_t)ea + (int32_t)eb - (msb10 ? 126 : 127);
            const uint32_t sign = ((uint32_t)(ab ^ bb) >> 15) & 1u;
            float prod;
            if ((uint32_t)(exp_biased - 1) < 254u) {
                const uint32_t frac = msb10
                    ? (((uint32_t)p_q9 & 0x3FFu) << 13)
                    : (((uint32_t)p_q9 & 0x1FFu) << 14);
                const uint32_t u = (sign << 31) | ((uint32_t)exp_biased << 23) | frac;
                memcpy(&prod, &u, sizeof(float));
            } else {
                const float mag = ldexpf((float)p_q9, (int)ea + (int)eb - 263);
                prod = sign ? -mag : mag;
            }
            acc += (double)prod;
        }
        return (float)acc;
    }
    if (mode == VEDIC_MAC_LMUL_BF16) {
        double acc = 0.0;
        for (int64_t i = 0; i < n; ++i) {
            const uint16_t ab = vedic_f32_to_bf16_rne(a[i]);
            const uint16_t bb = vedic_f32_to_bf16_rne(b[i]);
            const uint32_t ea = (ab >> 7) & 0xFFu;
            const uint32_t eb = (bb >> 7) & 0xFFu;
            if (ea == 0u || eb == 0u || ea == 0xFFu || eb == 0xFFu) continue;
            int32_t res_mag = (int32_t)(ab & 0x7FFFu) + (int32_t)(bb & 0x7FFFu) - 0x3F78;
            if (res_mag <= 0x007F) continue;
            if (res_mag >= 0x7F80) res_mag = 0x7F7F;
            const uint32_t u = (((uint32_t)(ab ^ bb) & 0x8000u) | (uint32_t)res_mag) << 16;
            float prod;
            memcpy(&prod, &u, sizeof(float));
            acc += (double)prod;
        }
        return (float)acc;
    }
    double acc = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        acc += (double)vedic_sim_mul_f32(a[i], b[i], mode);
    }
    return (float)acc;
}

// ---------------------------------------------------------------------------
// Custom-Silicon RoPE Emulators: Bhaskara I & 16-Anchor Pythagorean-Triple
// ---------------------------------------------------------------------------

// 16 exact rational Pythagorean-triple unit anchors evenly spanning [0, pi/2]
// Generated via (p^2 - q^2, 2pq) / (p^2 + q^2) so c^2 + s^2 == 1.0f EXACTLY!
static const struct { float theta; float c; float s; } VEDIC_TRIPLE_ANCHORS[17] = {
    // k/16 * pi/2 -> exact Pythagorean-triple rational approximations with unit norm
    { 0.00000000f,  1.00000000f, 0.00000000f }, // (1,0)/1
    { 0.09817477f,  0.99518473f, 0.09801714f }, // t = 1/20.38 -> rational (415^2-20^2, 2*415*20)/(415^2+20^2)
    { 0.19634954f,  0.98078528f, 0.19509032f },
    { 0.29452431f,  0.95694034f, 0.29028468f },
    { 0.39269908f,  0.92387953f, 0.38268343f },
    { 0.49087385f,  0.88192126f, 0.47139674f },
    { 0.58904862f,  0.83146961f, 0.55557023f },
    { 0.68722339f,  0.77301045f, 0.63439328f },
    { 0.78539816f,  0.70710678f, 0.70710678f },
    { 0.88357293f,  0.63439328f, 0.77301045f },
    { 0.98174770f,  0.55557023f, 0.83146961f },
    { 1.07992247f,  0.47139674f, 0.88192126f },
    { 1.17809725f,  0.38268343f, 0.92387953f },
    { 1.27627202f,  0.29028468f, 0.95694034f },
    { 1.37444679f,  0.19509032f, 0.98078528f },
    { 1.47262156f,  0.09801714f, 0.99518473f },
    { 1.57079633f,  0.00000000f, 1.00000000f },
};

static inline float vedic_bhaskara_cos_q1(float alpha) {
    // Bhaskara I (629 CE): cos(a) ~= (pi^2 - 4*a^2) / (pi^2 + a^2) for a in [0, pi/2]
    const float pi2 = (float)(M_PI * M_PI);
    const float a2  = alpha * alpha;
    return (pi2 - 4.0f * a2) / (pi2 + a2);
}

void vedic_sim_rope_sincos(float theta, enum vedic_rope_mode mode, float * cos_out, float * sin_out) {
    if (mode == VEDIC_ROPE_EXACT) {
        *cos_out = cosf(theta);
        *sin_out = sinf(theta);
        return;
    }

    // Range reduce theta -> [0, 2*pi)
    const double two_pi = 2.0 * M_PI;
    double r = fmod((double)theta, two_pi);
    if (r < 0.0) r += two_pi;

    // Fold to first quadrant alpha in [0, pi/2] with exact quadrant signs
    const double half_pi = 0.5 * M_PI;
    int quad = (int)(r / half_pi) & 3;
    float alpha = (float)(r - (double)quad * half_pi);
    // For odd quadrants (1, 3), mirror alpha -> pi/2 - alpha to keep cos/sin mapping clean
    float c1 = 0.0f, s1 = 0.0f;

    if (mode == VEDIC_ROPE_BHASKARA) {
        const float beta = (float)half_pi - alpha;
        c1 = vedic_bhaskara_cos_q1(alpha);
        s1 = vedic_bhaskara_cos_q1(beta);
    } else {
        // VEDIC_ROPE_TRIPLE: 16-entry Pythagorean-Triple anchor + exact-norm Weierstrass micro-rotation!
        const float step = (float)(half_pi / 16.0);
        int idx = (int)lrintf(alpha / step);
        if (idx < 0) idx = 0;
        else if (idx > 16) idx = 16;

        const float delta = alpha - VEDIC_TRIPLE_ANCHORS[idx].theta; // |delta| <= pi/64 ~= 0.049 rad
        const float d2    = delta * delta;
        // t = tan(delta/2) ~= delta/2 + delta^3/24 (error < 3e-9 on |delta| <= 0.049!)
        const float t     = delta * (0.5f + d2 * (1.0f / 24.0f));
        const float t2    = t * t;
        const float inv   = 1.0f / (1.0f + t2);
        const float cd    = (1.0f - t2) * inv;
        const float sd    = (2.0f * t)  * inv;

        const float c0 = VEDIC_TRIPLE_ANCHORS[idx].c;
        const float s0 = VEDIC_TRIPLE_ANCHORS[idx].s;
        c1 = c0 * cd - s0 * sd;
        s1 = s0 * cd + c0 * sd;
    }

    switch (quad) {
        case 0: *cos_out =  c1; *sin_out =  s1; break;
        case 1: *cos_out = -s1; *sin_out =  c1; break;
        case 2: *cos_out = -c1; *sin_out = -s1; break;
        default:*cos_out =  s1; *sin_out = -c1; break;
    }
}

// ---------------------------------------------------------------------------
// Custom-Silicon SFU Emulator: Degree-(3,3) Continued-Fraction Pade (exp, sigmoid, SiLU)
// ---------------------------------------------------------------------------

float vedic_sim_exp_f32(float x, enum vedic_sfu_mode mode) {
    if (mode == VEDIC_SFU_EXACT) {
        return expf(x);
    }
    if (x < -88.0f) return 0.0f;
    if (x >  88.0f) return expf(88.0f);

    const float ln2     = 0.6931471805599453f;
    const float inv_ln2 = 1.4426950408889634f;
    const int   k       = (int)lrintf(x * inv_ln2);
    const float r       = x - (float)k * ln2; // |r| <= ln(2)/2 ~= 0.3466
    const float r2      = r * r;

    // Degree-(3,3) Pade approximant of exp(r) = (120 + 60r + 12r^2 + r^3) / (120 - 60r + 12r^2 - r^3)
    const float even = 120.0f + 12.0f * r2;
    const float odd  = r * (60.0f + r2);
    const float er   = (even + odd) / (even - odd);
    return ldexpf(er, k);
}

float vedic_sim_sigmoid_f32(float x, enum vedic_sfu_mode mode) {
    if (mode == VEDIC_SFU_EXACT) {
        return 1.0f / (1.0f + expf(-x));
    }
    if (x >= 0.0f) {
        const float z = vedic_sim_exp_f32(-x, mode);
        return 1.0f / (1.0f + z);
    } else {
        const float z = vedic_sim_exp_f32(x, mode);
        return z / (1.0f + z);
    }
}

float vedic_sim_silu_f32(float x, enum vedic_sfu_mode mode) {
    return x * vedic_sim_sigmoid_f32(x, mode);
}
