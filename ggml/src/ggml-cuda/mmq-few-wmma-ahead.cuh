#pragma once

// Fork-only private header, included once by mmq-few.cu; mirrors mmq_few_wmma_vec_dot_q45_K (8d19519d4).
// Radeon 8065S (gfx1151), ROCm 10.2.0, 2026-12-27: load-ahead hides global load latency; remeasure if ROCm changes.

#include <cstddef>

static_assert(QK_K == 256 && QK8_1 == 32);
static_assert(MMQ_FEW_WMMA_NCOLS == 16 && MMQ_FEW_WMMA_Q8_1_INT4_D4 == 8*16*2 + 8*2*2 && MMQ_FEW_WMMA_Q8_1_INT4_DS4 == 8*16*2 + 8*2*2*2);
static_assert(sizeof(block_q4_K) == 144 && offsetof(block_q4_K, qs) == 16);
static_assert(mmq_few_unit_size(GGML_TYPE_Q4_K) == sizeof(block_q4_K));
static_assert(mmq_few_ds_layout(GGML_TYPE_Q4_K) == MMQ_Q8_1_DS_LAYOUT_DS4);
static_assert(mmq_few_ds_layout(GGML_TYPE_Q6_K) == MMQ_Q8_1_DS_LAYOUT_D4);
static_assert(mmq_few_ds_layout(GGML_TYPE_IQ4_NL) == MMQ_Q8_1_DS_LAYOUT_D4);

#if defined(AMD_WMMA_256B_AVAILABLE)
// Q4_K on gfx1151: same arithmetic as mmq_few_wmma_vec_dot_q45_K, preloading the next unit's src0 (half per half-warp,
// exchanged via permlanex16) and next 64 src1 values ahead of compute with barriers to keep loads in flight.

struct mmq_few_wmma_x {
    int4 hdr;   // dm and the 12 scale bytes
    int4 qs[4]; // [j] holds the bytes [32*j + 16*(l/16), 32*j + 16*(l/16) + 16) of the block in lane l
};

static __device__ __forceinline__ mmq_few_wmma_x mmq_few_wmma_load_x(const char * x) {
    const int4 * p = (const int4 *) x;
    mmq_few_wmma_x xu;
    xu.hdr = p[0];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        xu.qs[j] = p[1 + 2*j + threadIdx.x/16];
    }
    return xu;
}

// the value of lane l^16
static __device__ __forceinline__ int mmq_few_wmma_other_half(const int v) {
    return __builtin_amdgcn_permlanex16(v, v, 0x76543210, 0xfedcba98, false, false);
}

struct mmq_few_wmma_y_ds {
    mmq_few_wmma_y_qs q;
    float yd[8];
    float ys[8];
};

template <bool half>
static __device__ __forceinline__ mmq_few_wmma_y_ds mmq_few_wmma_load_y_ds(const int4 * y, const int s) {
    mmq_few_wmma_y_ds r;
    r.q = mmq_few_wmma_load_y_qs<half>(y, s);
    mmq_few_wmma_load_ds<half>(y, s, r.yd, r.ys);
    return r;
}

// yn: the src1 fragments of the first 64 values
template <bool half>
static __device__ __forceinline__ void mmq_few_wmma_vec_dot_q4_K_wide(
        const mmq_few_wmma_x & xu, const int4 * y, mmq_few_wmma_y_ds (&yn)[2], float (&sum)[8]) {
    const int    scales[3] = {xu.hdr.y, xu.hdr.z, xu.hdr.w};
    const int    sc[2]     = {unpack_scales_q45_K(scales, 0), unpack_scales_q45_K(scales, 1)};
    const int    mn[2]     = {unpack_scales_q45_K(scales, 2), unpack_scales_q45_K(scales, 3)};
    half2 dm_h;
    ggml_cuda_memcpy_1<sizeof(half2)>(&dm_h, &xu.hdr.x);
    const float2 dm        = __half22float2(dm_h);

    float sum_d[8] = {0.0f};
    float sum_m[8] = {0.0f};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const mmq_few_wmma_y_ds yf[2] = {yn[0], yn[1]};
        if (j < 3) {
            yn[0] = mmq_few_wmma_load_y_ds<half>(y, 2*j + 2);
            yn[1] = mmq_few_wmma_load_y_ds<half>(y, 2*j + 3);
        }
        __builtin_amdgcn_sched_barrier(0);

        const bool upper = threadIdx.x >= 16;
        const int  own[4] = {xu.qs[j].x, xu.qs[j].y, xu.qs[j].z, xu.qs[j].w};
        int qs[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int other = mmq_few_wmma_other_half(own[i]);
            qs[i + 0] = upper ? other : own[i];
            qs[i + 4] = upper ? own[i] : other;
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int s = 2*j + h;
            int b[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                b[i] = (qs[i] >> (4*h)) & 0x0F0F0F0F;
            }
            mmq_few_tile_c C;
            mmq_few_wmma(C, yf[h].q.qs[0], b + 0);
            mmq_few_wmma(C, yf[h].q.qs[1], b + 4);

            const int   ls = (sc[s/4] >> (8*(s % 4))) & 0xFF;
            const float m  = (mn[s/4] >> (8*(s % 4))) & 0xFF;
#pragma unroll
            for (int v = 0; v < mmq_few_wmma_nv<half>(); ++v) {
                // exact: |C| <= 32*15*127, ls <= 63
                sum_d[v] += yf[h].yd[v] * float(__mul24(C.x[v], ls));
                sum_m[v] += m * yf[h].ys[v];
            }
        }
        // Keep each j-step's FP32 accumulations inside the step so LLVM does not sink them across j.
#pragma unroll
        for (int v = 0; v < mmq_few_wmma_nv<half>(); ++v) {
            asm volatile("" : "+v"(sum_d[v]), "+v"(sum_m[v]));
        }
        __builtin_amdgcn_sched_barrier(0);
    }
#pragma unroll
    for (int v = 0; v < 8; ++v) {
        sum[v] += dm.x*sum_d[v] - dm.y*sum_m[v];
    }
}

template <bool half>
static __device__ __forceinline__ void mmq_few_wmma_units_q4_K_wide(
        const char * xr, const int4 * y0, const int nunits, const int nwarps, float (&sum)[8]) {
    constexpr int unit_size = mmq_few_unit_size(GGML_TYPE_Q4_K);
    int iu = threadIdx.y;
    if (iu >= nunits) {
        return;
    }
    const char * x = xr + int64_t(iu)*unit_size;
    const int4 * y = y0 + int64_t(iu)*MMQ_FEW_WMMA_Q8_1_INT4_DS4;

    mmq_few_wmma_x xn = mmq_few_wmma_load_x(x);
    mmq_few_wmma_y_ds yn[2] = {mmq_few_wmma_load_y_ds<half>(y, 0), mmq_few_wmma_load_y_ds<half>(y, 1)};
    for (; iu < nunits; iu += nwarps) {
        const bool has_next = iu + nwarps < nunits;
        const mmq_few_wmma_x xu = xn;
        if (has_next) {
            x += int64_t(nwarps)*unit_size;
            xn = mmq_few_wmma_load_x(x);
        }
        __builtin_amdgcn_sched_barrier(0);
        mmq_few_wmma_vec_dot_q4_K_wide<half>(xu, y, yn, sum);
        if (has_next) {
            y += int64_t(nwarps)*MMQ_FEW_WMMA_Q8_1_INT4_DS4;
            yn[0] = mmq_few_wmma_load_y_ds<half>(y, 0);
            yn[1] = mmq_few_wmma_load_y_ds<half>(y, 1);
        }
    }
}
#endif // defined(AMD_WMMA_256B_AVAILABLE)

// Only for what was tested: gfx1151, up to 16 columns of F32 src1, no batch dimensions, contiguous src0 and dst.
static bool mmq_few_wmma_use_wide(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    return ggml_cuda_info().devices[ggml_cuda_get_device()].cc == GGML_CUDA_CC_OFFSET_AMD + 0x1151 &&
        src1->type == GGML_TYPE_F32 && src1->ne[1] <= MMQ_FEW_WMMA_NCOLS &&
        src1->ne[2] == 1 && src1->ne[3] == 1 && ggml_is_contiguous(src0) && ggml_is_contiguous(dst);
}
