#pragma once

#include "common-context.cuh"

void ggml_cuda_op_vedic_fwht(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_op_vedic_sparse_axpy(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
