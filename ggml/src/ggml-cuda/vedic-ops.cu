#include "common-context.cuh"
#include "common-launch.cuh"
#include "convert.cuh"
#include "vedic-ops.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>

static __host__ __device__ __forceinline__ uint64_t vedic_cuda_splitmix64_next(uint64_t * state) {
    uint64_t z = (*state += UINT64_C(0x9E3779B97F4A7C15));
    z = (z ^ (z >> 30)) * UINT64_C(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94D049BB133111EB);
    return z ^ (z >> 31);
}

static __host__ __device__ __forceinline__ uint64_t vedic_cuda_mix_seed(uint64_t seed, int32_t layer_id, int32_t tag) {
    uint64_t s = seed;
    s ^= ((uint64_t)(uint32_t)layer_id + UINT64_C(0x517CC1B727220A95)) * UINT64_C(0x9E3779B97F4A7C15);
    s ^= ((uint64_t)(uint32_t)tag      + UINT64_C(0x2545F4914F6CDD1D)) * UINT64_C(0xBF58476D1CE4E5B9);
    return vedic_cuda_splitmix64_next(&s);
}

static __device__ __forceinline__ uint64_t vedic_cuda_splitmix64_word(uint64_t base_state, uint64_t step) {
    uint64_t z = base_state + step * UINT64_C(0x9E3779B97F4A7C15);
    z = (z ^ (z >> 30)) * UINT64_C(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94D049BB133111EB);
    return z ^ (z >> 31);
}

static __device__ __forceinline__ float vedic_cuda_sign(uint64_t base_state, uint32_t blk_idx, uint32_t words_per_blk, uint32_t elem_in_blk) {
    const uint64_t word_idx = (uint64_t)blk_idx * (uint64_t)words_per_blk + (uint64_t)(elem_in_blk >> 6u) + UINT64_C(1);
    const uint64_t bits     = vedic_cuda_splitmix64_word(base_state, word_idx);
    return (((bits >> (elem_in_blk & 63u)) & UINT64_C(1)) != 0) ? 1.0f : -1.0f;
}

template <typename T>
static __global__ void k_vedic_fwht(
        const char * __restrict__ src_bytes,
        char       * __restrict__ dst_bytes,
        const uint32_t ne01,
        const uint32_t ne02,
        const uint32_t n_rows,
        const size_t   nb01,
        const size_t   nb02,
        const size_t   nb03,
        const size_t   nb1,
        const size_t   nb2,
        const size_t   nb3,
        const uint32_t block_size,
        const uint32_t inverse,
        const uint32_t has_seed,
        const uint64_t base_state,
        const float    scale) {

    __shared__ float shmem[512];

    ggml_cuda_pdl_sync();

    const uint32_t B             = block_size;
    const uint32_t half_B        = B >> 1u;
    const uint32_t tid           = threadIdx.x;
    const uint32_t blk_idx       = blockIdx.x;
    const uint32_t base_off      = blk_idx * B;
    const uint32_t e0            = tid;
    const uint32_t e1            = tid + half_B;
    const uint32_t words_per_blk = (B + 63u) >> 6u;
    const uint32_t ne012         = ne01 * ne02;

    for (uint32_t row = blockIdx.y; row < n_rows; row += gridDim.y) {
        const uint32_t i3  = row / ne012;
        const uint32_t rem = row - i3 * ne012;
        const uint32_t i2  = rem / ne01;
        const uint32_t i1  = rem - i2 * ne01;

        const T * s_row = (const T *)(src_bytes + (size_t)i1 * nb01 + (size_t)i2 * nb02 + (size_t)i3 * nb03);
        T       * d_row = (T *)      (dst_bytes + (size_t)i1 * nb1  + (size_t)i2 * nb2  + (size_t)i3 * nb3);

        if (tid < half_B) {
            float v0 = ggml_cuda_cast<float>(s_row[base_off + e0]);
            float v1 = ggml_cuda_cast<float>(s_row[base_off + e1]);
            if (has_seed != 0u && inverse == 0u) {
                v0 *= vedic_cuda_sign(base_state, blk_idx, words_per_blk, e0);
                v1 *= vedic_cuda_sign(base_state, blk_idx, words_per_blk, e1);
            }
            shmem[e0] = v0;
            shmem[e1] = v1;
        }
        __syncthreads();

        for (uint32_t h = 1u; h < B; h <<= 1u) {
            if (tid < half_B) {
                const uint32_t mask = h - 1u;
                const uint32_t j    = ((tid & ~mask) << 1u) | (tid & mask);
                const float u = shmem[j];
                const float v = shmem[j + h];
                shmem[j]     = u + v;
                shmem[j + h] = u - v;
            }
            __syncthreads();
        }

        if (tid < half_B) {
            float o0 = shmem[e0] * scale;
            float o1 = shmem[e1] * scale;
            if (has_seed != 0u && inverse != 0u) {
                o0 *= vedic_cuda_sign(base_state, blk_idx, words_per_blk, e0);
                o1 *= vedic_cuda_sign(base_state, blk_idx, words_per_blk, e1);
            }
            d_row[base_off + e0] = ggml_cuda_cast<T>(o0);
            d_row[base_off + e1] = ggml_cuda_cast<T>(o1);
        }
        __syncthreads();
    }
}

static __global__ void k_vedic_sparse_axpy_vq2_s_f32(
        const block_vq2_s_col * __restrict__ w_col,
        const char            * __restrict__ h_bytes,
        char                  * __restrict__ dst_bytes,
        const uint32_t n_in,
        const uint32_t n_strips,
        const uint32_t n_tok,
        const uint32_t ne11,
        const uint32_t ne12,
        const size_t   nb11,
        const size_t   nb12,
        const size_t   nb13,
        const size_t   nb1,
        const size_t   nb2,
        const size_t   nb3,
        const float    tau) {

    __shared__ float sh_buf[256];

    ggml_cuda_pdl_sync();

    const uint32_t hs  = blockIdx.x;
    const uint32_t s   = hs >> 1u;
    const uint32_t sub = hs & 1u;
    const uint32_t tid = threadIdx.x;
    if (s >= n_strips) {
        return;
    }

    const uint32_t warp_id = tid >> 5u;
    const uint32_t lane32  = tid & 31u;
    const uint32_t lane16  = lane32 & 15u;
    const uint32_t shift   = (sub * 2u + (lane32 >> 4u)) * 2u;
    const uint32_t ne112   = ne11 * ne12;

    for (uint32_t tok = blockIdx.y; tok < n_tok; tok += gridDim.y) {
        const uint32_t i3  = tok / ne112;
        const uint32_t rem = tok - i3 * ne112;
        const uint32_t i2  = rem / ne11;
        const uint32_t i1  = rem - i2 * ne11;

        const float * h_row = (const float *)(h_bytes   + (size_t)i1 * nb11 + (size_t)i2 * nb12 + (size_t)i3 * nb13);
        float       * d_row = (float *)      (dst_bytes + (size_t)i1 * nb1  + (size_t)i2 * nb2  + (size_t)i3 * nb3);

        float acc = 0.0f;

        for (uint32_t j_base = 0u; j_base < n_in; j_base += 256u) {
            const uint32_t j_load = j_base + tid;
            sh_buf[tid] = (j_load < n_in) ? h_row[j_load] : 0.0f;
            __syncthreads();

            const uint32_t k_lim = (n_in - j_base < 256u) ? (n_in - j_base) : 256u;
            for (uint32_t k = warp_id; k < k_lim; k += 8u) {
                const float hj = sh_buf[k];
                // Uniform across all 32 threads in warp: skips entire W_col HBM load!
                if (tau > 0.0f ? (fabsf(hj) < tau) : (hj == 0.0f)) {
                    continue;
                }
                const block_vq2_s_col & blk = w_col[(size_t)(j_base + k) * (size_t)n_strips + (size_t)s];
                const float    d    = vedic_cuda_fp16_to_fp32(blk.d);
                const uint32_t code = ((uint32_t)blk.qs[lane16] >> shift) & 3u;
                acc = fmaf(hj * d, float(2 * int(code) - 3), acc);
            }
            __syncthreads();
        }

        sh_buf[tid] = acc;
        __syncthreads();

        if (warp_id == 0u) {
            const float sum01 = sh_buf[  0u + lane32] + sh_buf[ 32u + lane32];
            const float sum23 = sh_buf[ 64u + lane32] + sh_buf[ 96u + lane32];
            const float sum45 = sh_buf[128u + lane32] + sh_buf[160u + lane32];
            const float sum67 = sh_buf[192u + lane32] + sh_buf[224u + lane32];
            d_row[s * 64u + sub * 32u + lane32] = (sum01 + sum23) + (sum45 + sum67);
        }
        __syncthreads();
    }
}

void ggml_cuda_op_vedic_fwht(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    GGML_ASSERT(ggml_is_contiguous_rows(src0));
    GGML_ASSERT(ggml_is_contiguous_rows(dst));
    GGML_ASSERT(src0->type == dst->type);
    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16);

    const int32_t  block_size = ggml_get_op_params_i32(dst, 0);
    const uint32_t seed_lo    = (uint32_t)ggml_get_op_params_i32(dst, 1);
    const uint32_t seed_hi    = (uint32_t)ggml_get_op_params_i32(dst, 2);
    const uint64_t seed       = (uint64_t)seed_lo | ((uint64_t)seed_hi << 32);
    const int32_t  layer_id   = ggml_get_op_params_i32(dst, 3);
    const int32_t  tag        = ggml_get_op_params_i32(dst, 4);
    const int32_t  inverse    = ggml_get_op_params_i32(dst, 5);

    GGML_ASSERT(block_size >= 2 && block_size <= 512 && ((block_size & (block_size - 1)) == 0));
    GGML_ASSERT(src0->ne[0] % block_size == 0);

    const int64_t n_rows = ggml_nrows(src0);
    if (n_rows == 0 || src0->ne[0] == 0) {
        return;
    }

    const uint64_t base_state = (seed != 0) ? vedic_cuda_mix_seed(seed, layer_id, tag) : UINT64_C(0);
    const float    scale      = 1.0f / std::sqrt((float)block_size);
    const uint32_t n_blocks   = (uint32_t)(src0->ne[0] / block_size);
    const uint32_t nth        = (uint32_t)std::max(32, block_size / 2);
    const uint32_t grid_y     = (uint32_t)std::min<int64_t>(n_rows, 65535);

    cudaStream_t stream = ctx.stream();
    const dim3 grid_dims(n_blocks, grid_y, 1);
    const dim3 block_dims(nth, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params(grid_dims, block_dims, 0, stream);

    if (src0->type == GGML_TYPE_F32) {
        ggml_cuda_kernel_launch(k_vedic_fwht<float>, launch_params,
            (const char *)src0->data, (char *)dst->data,
            (uint32_t)src0->ne[1], (uint32_t)src0->ne[2], (uint32_t)n_rows,
            src0->nb[1], src0->nb[2], src0->nb[3],
            dst->nb[1],  dst->nb[2],  dst->nb[3],
            (uint32_t)block_size, inverse != 0 ? 1u : 0u, seed != 0 ? 1u : 0u,
            base_state, scale);
    } else {
        ggml_cuda_kernel_launch(k_vedic_fwht<half>, launch_params,
            (const char *)src0->data, (char *)dst->data,
            (uint32_t)src0->ne[1], (uint32_t)src0->ne[2], (uint32_t)n_rows,
            src0->nb[1], src0->nb[2], src0->nb[3],
            dst->nb[1],  dst->nb[2],  dst->nb[3],
            (uint32_t)block_size, inverse != 0 ? 1u : 0u, seed != 0 ? 1u : 0u,
            base_state, scale);
    }
}

void ggml_cuda_op_vedic_sparse_axpy(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * w_col = dst->src[0];
    const ggml_tensor * h     = dst->src[1];

    GGML_ASSERT(w_col->type == GGML_TYPE_VQ2_S);
    GGML_ASSERT(h->type     == GGML_TYPE_F32);
    GGML_ASSERT(dst->type   == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(w_col));
    GGML_ASSERT(ggml_is_contiguous_rows(h));
    GGML_ASSERT(ggml_is_contiguous_rows(dst));
    GGML_ASSERT(w_col->ne[0] % 64 == 0);

    const uint32_t n_strips = (uint32_t)(w_col->ne[0] / 64);
    const int64_t  n_tok    = h->ne[1] * h->ne[2] * h->ne[3];
    if (n_strips == 0 || n_tok == 0) {
        return;
    }

    const float    tau    = ggml_get_op_params_f32(dst, 0);
    const uint32_t grid_y = (uint32_t)std::min<int64_t>(n_tok, 65535);

    cudaStream_t stream = ctx.stream();
    const dim3 grid_dims(n_strips * 2u, grid_y, 1);
    const dim3 block_dims(256, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params(grid_dims, block_dims, 0, stream);

    ggml_cuda_kernel_launch(k_vedic_sparse_axpy_vq2_s_f32, launch_params,
        (const block_vq2_s_col *)w_col->data, (const char *)h->data, (char *)dst->data,
        (uint32_t)w_col->ne[1], n_strips, (uint32_t)n_tok,
        (uint32_t)h->ne[1], (uint32_t)h->ne[2],
        h->nb[1],   h->nb[2],   h->nb[3],
        dst->nb[1], dst->nb[2], dst->nb[3],
        tau);
}
