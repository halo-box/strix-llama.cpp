#pragma once

#include "common.cuh"

#if defined(GGML_USE_HIP)
bool ggml_cuda_fattn_gqa16_device_supported(int device);

void ggml_cuda_fattn_gqa16_preflight(
        ggml_backend_cuda_context & ctx,
        const ggml_cgraph * cgraph);

bool ggml_cuda_fattn_gqa16_try(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * dst);

void ggml_cuda_fattn_gqa16_free_scratch(ggml_backend_cuda_context & ctx);
#else
static inline bool ggml_cuda_fattn_gqa16_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_UNUSED_VARS(ctx, dst);
    return false;
}
#endif
