#include "fattn-gqa16.cuh"
#include "graph.cuh"

#if defined(GGML_USE_HIP)

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>

namespace gqa16_fa {

static constexpr int    D      = 128;
static constexpr int    NQ     = 32;
static constexpr int    NKV    = 2;
static constexpr size_t SCRATCH_BYTES = 16ull * 1024 * 1024;
static constexpr size_t KV_MAX_RESERVED_BYTES = 512; // >= 32 * 4 * sizeof(uint32_t)

#if defined(RDNA3_5)
#define FATTN_GQA16_ENABLED 1
#endif

#if defined(FATTN_GQA16_ENABLED)
using v16h = _Float16 __attribute__((ext_vector_type(16)));
using v8f  = float    __attribute__((ext_vector_type(8)));
using u4   = unsigned int __attribute__((ext_vector_type(4)));
using u8v  = unsigned int __attribute__((ext_vector_type(8)));
using h2   = _Float16 __attribute__((ext_vector_type(2)));

static __device__ __forceinline__ unsigned int xor16_u32(unsigned int x) {
    return __builtin_amdgcn_permlanex16(x, x, 0x76543210, 0xfedcba98, false, false);
}

static __device__ __forceinline__ float xor16_f32(float x) {
    return __builtin_bit_cast(float, xor16_u32(__builtin_bit_cast(unsigned int, x)));
}
#endif

// Find the exclusive upper bound in 16-key blocks for each (query_tile, stream).
// Exact bit match: only 0xfc00 (-inf) counts as masked; NaN and +inf stay visible.
__global__ void __launch_bounds__(256)
gqa16_scan_kv_max_kernel(
        const _Float16 * __restrict__ mask_buf,
        uint32_t       * __restrict__ kv_max_blks,
        const uint32_t n_q,
        const uint32_t n_kv,
        const uint32_t n_stream,
        const uint32_t tile_rows,
        const uint64_t m_s1,
        const uint64_t m_s3) {
#if defined(FATTN_GQA16_ENABLED)
    __shared__ uint32_t s_blk[8];

    const uint32_t gx = blockIdx.x;
    const uint32_t stream = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    const uint32_t row_base = gx * tile_rows;
    const uint32_t row_end = min(row_base + tile_rows, n_q);
    const uint32_t n_chunks = n_kv >> 8;

    uint32_t w_max_blk = 0u;
    for (uint32_t r = row_base + wave; r < row_end; r += 8u) {
        const _Float16 * m_row = mask_buf + (uint64_t) r * m_s1 + (uint64_t) stream * m_s3;
        const int stop_chunk = (int) (w_max_blk >> 4);
        for (int chunk = (int) n_chunks - 1; chunk >= stop_chunk; --chunk) {
            const uint32_t kv_off = ((uint32_t) chunk << 8) + (lane << 3);
            const u4 v = *(const u4 *) (m_row + kv_off);
            const uint32_t diff = ((v[0] ^ 0xfc00fc00u) | (v[1] ^ 0xfc00fc00u)) |
                                  ((v[2] ^ 0xfc00fc00u) | (v[3] ^ 0xfc00fc00u));
            const uint32_t vis = __builtin_amdgcn_ballot_w32(diff != 0u);
            if (vis != 0u) {
                const uint32_t hi_lane = 31u - (uint32_t) __clz(vis);
                const uint32_t hi_blk16 = ((uint32_t) chunk << 4) + (hi_lane >> 1) + 1u;
                if (hi_blk16 > w_max_blk) {
                    w_max_blk = hi_blk16;
                }
                break;
            }
        }
    }

    if (lane == 0u) {
        s_blk[wave] = w_max_blk;
    }
    __syncthreads();

    if (tid == 0u) {
        uint32_t mx = s_blk[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            mx = max(mx, s_blk[w]);
        }
        kv_max_blks[gx * n_stream + stream] = mx;
    }
#else
    GGML_UNUSED_VARS(mask_buf, kv_max_blks, n_q, n_kv, n_stream, tile_rows, m_s1, m_s3);
    NO_DEVICE_CODE;
#endif
}

template <int T>
__global__ void __launch_bounds__(32 * T)
gqa16_fa_hip_kernel(
        const float    * __restrict__ q_buf,
        const _Float16 * __restrict__ k_buf,
        const _Float16 * __restrict__ v_buf,
        const _Float16 * __restrict__ mask_buf,
        const uint32_t * __restrict__ kv_max_blks,
        float          * __restrict__ out_buf,
        float2         * __restrict__ ml_buf,
        const uint32_t n_q,
        const uint32_t n_kv,
        const uint32_t n_stream,
        const uint32_t n_split,
        const uint64_t q_s1,
        const uint64_t q_s2,
        const uint64_t q_s3,
        const uint64_t k_s1,
        const uint64_t k_s2,
        const uint64_t k_s3,
        const uint64_t v_s1,
        const uint64_t v_s2,
        const uint64_t v_s3,
        const uint64_t m_s1,
        const uint64_t m_s3,
        const float    sm_scale) {
#if defined(FATTN_GQA16_ENABLED)
    // 10,496 B LDS: K_lds[16, 136] f16 (4352 B) + Vt_lds[128, 24] f16 (6144 B).
    __shared__ __align__(64) _Float16 k_lds[16][136];
    __shared__ __align__(64) _Float16 vt_lds[128][24];

    constexpr float LOG2E = 1.4426950408889634f;

    const uint32_t gx = blockIdx.x;
    const uint32_t gy = blockIdx.y;
    const uint32_t gz = blockIdx.z;
    const uint32_t tid = threadIdx.x;
    const uint32_t sg = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t h_local = lane & 15u;
    const uint32_t hi_half = lane >> 4;

    const uint32_t kv_head = gy & 1u;
    const uint32_t stream = min(gy >> 1, n_stream - 1u);

    const uint32_t q_row_raw = gx * (uint32_t) T + sg;
    const bool q_real = (q_row_raw < n_q);
    const uint32_t q_row = min(q_row_raw, n_q - 1u);
    const uint32_t q_head = kv_head * 16u + h_local;

    // Fixed split-K range clamped to per-(tile, stream) visible upper bound.
    const uint32_t total_blks = n_kv >> 4;
    const uint32_t split_id = min(gz, n_split - 1u);
    const uint32_t blk_start = (split_id * total_blks) / n_split;
    const uint32_t blk_end_raw = ((split_id + 1u) * total_blks) / n_split;
    const uint32_t blk_limit = kv_max_blks[gx * n_stream + stream];
    const uint32_t blk_end = min(blk_end_raw, blk_limit);

    // Workgroup-uniform early exit when this split lies past the visible bound.
    if (blk_start >= blk_end) {
        if (q_real) {
            const uint64_t tok_linear = (uint64_t) stream * n_q + q_row;
            const uint64_t dst_tok = ((uint64_t) split_id * n_stream * n_q) + tok_linear;
            const uint64_t j = dst_tok * 32ull + q_head;
            if (n_split == 1u) {
                float * orow = out_buf + j * 128ull;
#pragma unroll
                for (int db = 0; db < 8; ++db) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        orow[db * 16 + 2 * e + hi_half] = 0.0f;
                    }
                }
            } else if (hi_half == 0u) {
                ml_buf[j] = make_float2(-INFINITY, 0.0f);
            }
        }
        return;
    }

    // Preload Q^T[128, 16] scaled in FP32 before rounding to FP16.
    v16h qf[8];
    {
        const float * qp = q_buf + (uint64_t) q_row * q_s1 + (uint64_t) q_head * q_s2 + (uint64_t) stream * q_s3;
#pragma unroll
        for (int kb = 0; kb < 8; ++kb) {
            v16h h;
#pragma unroll
            for (int e4 = 0; e4 < 4; ++e4) {
                const float4 x = *(const float4 *) (qp + kb * 16 + e4 * 4);
                h[e4 * 4 + 0] = (_Float16) (x.x * sm_scale);
                h[e4 * 4 + 1] = (_Float16) (x.y * sm_scale);
                h[e4 * 4 + 2] = (_Float16) (x.z * sm_scale);
                h[e4 * 4 + 3] = (_Float16) (x.w * sm_scale);
            }
            qf[kb] = h;
            __builtin_amdgcn_sched_barrier(0);
        }
    }

    const _Float16 * k_hs = k_buf + (uint64_t) kv_head * k_s2 + (uint64_t) stream * k_s3;
    const _Float16 * v_hs = v_buf + (uint64_t) kv_head * v_s2 + (uint64_t) stream * v_s3;
    const _Float16 * m_row = mask_buf + (uint64_t) q_row * m_s1 + (uint64_t) stream * m_s3;

    const uint32_t kr = tid >> 4;
    const uint32_t kd = (tid & 15u) << 3;

    v8f o[8];
#pragma unroll
    for (int db = 0; db < 8; ++db) {
        o[db] = v8f{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }
    float m_run = -INFINITY;
    float l_run = 0.0f;

    for (uint32_t blk = blk_start; blk < blk_end; ++blk) {
        const uint32_t kv_base = blk << 4;

        // 1. Cooperative 16B loads of K and V (tid < 256) + vector mask load.
        if (tid < 256u) {
            const uint32_t k_pos = kv_base + kr;
            const u4 kv8 = *(const u4 *) (k_hs + (uint64_t) k_pos * k_s1 + kd);
            const u4 vv8 = *(const u4 *) (v_hs + (uint64_t) k_pos * v_s1 + kd);
            *(u4 *) &k_lds[kr][kd] = kv8;
            const h2 * vh2 = (const h2 *) &vv8;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                vt_lds[kd + 2 * e + 0][kr] = vh2[e][0];
                vt_lds[kd + 2 * e + 1][kr] = vh2[e][1];
            }
        }
        const u4 m0 = *(const u4 *) (m_row + kv_base + 0);
        const u4 m1 = *(const u4 *) (m_row + kv_base + 8);

        __syncthreads();

        // 2. Wave-uniform mask classification.
        const uint32_t or_abs = ((m0[0] & 0x7fff7fffu) | (m0[1] & 0x7fff7fffu)) |
                                ((m0[2] & 0x7fff7fffu) | (m0[3] & 0x7fff7fffu)) |
                                ((m1[0] & 0x7fff7fffu) | (m1[1] & 0x7fff7fffu)) |
                                ((m1[2] & 0x7fff7fffu) | (m1[3] & 0x7fff7fffu));
        const uint32_t or_diff = ((m0[0] ^ 0xfc00fc00u) | (m0[1] ^ 0xfc00fc00u)) |
                                 ((m0[2] ^ 0xfc00fc00u) | (m0[3] ^ 0xfc00fc00u)) |
                                 ((m1[0] ^ 0xfc00fc00u) | (m1[1] ^ 0xfc00fc00u)) |
                                 ((m1[2] ^ 0xfc00fc00u) | (m1[3] ^ 0xfc00fc00u));
        const bool is_plain = (__builtin_amdgcn_readfirstlane(or_abs) == 0u);
        const bool any_vis  = (__builtin_amdgcn_readfirstlane(or_diff) != 0u);

        if (q_real && any_vis) {
            // 3. S^T[16, 16] = K[16, 128] @ (Q * sm_scale)^T[128, 16].
            v8f s_raw = v8f{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int kb = 0; kb < 8; ++kb) {
                const u4 a0 = *(const u4 *) &k_lds[h_local][kb * 16 + 0];
                const u4 a1 = *(const u4 *) &k_lds[h_local][kb * 16 + 8];
                const v16h kf = __builtin_bit_cast(v16h, u8v{a0[0], a0[1], a0[2], a0[3], a1[0], a1[1], a1[2], a1[3]});
                s_raw = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(kf, qf[kb], s_raw);
            }

            // 4. Safe masking BEFORE max (blocks NaN K on masked keys, detects non-finite visible scores).
            float s[8];
            float s_chk = 0.0f;
            uint32_t vis8_bits = 0xffu;
            if (is_plain) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    s[j] = s_raw[j];
                }
                s_chk = ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]));
            } else {
                const u4 ms0 = *(const u4 *) (m_row + kv_base + 0);
                const u4 ms1 = *(const u4 *) (m_row + kv_base + 8);
                const uint32_t mw_s[8] = { ms0[0], ms0[1], ms0[2], ms0[3], ms1[0], ms1[1], ms1[2], ms1[3] };
                vis8_bits = 0u;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint16_t mb = hi_half ? (uint16_t) (mw_s[j] >> 16) : (uint16_t) (mw_s[j] & 0xffffu);
                    const bool vj = (mb != 0xfc00u);
                    vis8_bits |= vj ? (1u << j) : 0u;
                    const _Float16 mh = __builtin_bit_cast(_Float16, mb);
                    const float sv = s_raw[j] + (float) mh;
                    s[j] = vj ? sv : -INFINITY;
                    s_chk += vj ? sv : 0.0f;
                }
            }

            // 5. Balanced 8-way max then XOR16.
            const float m01 = fmaxf(s[0], s[1]);
            const float m23 = fmaxf(s[2], s[3]);
            const float m45 = fmaxf(s[4], s[5]);
            const float m67 = fmaxf(s[6], s[7]);
            const float local_max = fmaxf(fmaxf(m01, m23), fmaxf(m45, m67));
            const float tile_max = fmaxf(local_max, xor16_f32(local_max));
            const float u = fmaxf(m_run, tile_max);

            // 6. Rescale only if l_run != 0 and any head in wave increased its max.
            const bool l_nz = (l_run != 0.0f);
            if (__builtin_amdgcn_ballot_w32(l_nz && (u > m_run)) != 0u) {
                const float f = l_nz ? __builtin_amdgcn_exp2f((m_run - u) * LOG2E) : 0.0f;
                l_run *= f;
#pragma unroll
                for (int db = 0; db < 8; ++db) {
                    o[db] *= f;
                }
            }
            m_run = u;

            // 7. Weights p = select(visible, exp2((s - u) * log2e), +0), FP32 sum before rounding p.
            float p[8];
            if (is_plain) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    p[j] = __builtin_amdgcn_exp2f((s[j] - u) * LOG2E);
                }
            } else {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float p_raw = __builtin_amdgcn_exp2f((s[j] - u) * LOG2E);
                    p[j] = ((vis8_bits >> j) & 1u) ? p_raw : 0.0f;
                }
            }

            const float ps01 = p[0] + p[1];
            const float ps23 = p[2] + p[3];
            const float ps45 = p[4] + p[5];
            const float ps67 = p[6] + p[7];
            // Non-finite visible score (NaN or +/-inf) makes s_chk non-finite -> 0.0f * s_chk = NaN.
            const float local_sum = fmaf(s_chk, 0.0f, (ps01 + ps23) + (ps45 + ps67));
            const float tile_sum = local_sum + xor16_f32(local_sum);
            l_run += tile_sum;

            // 8. Packed weight exchange for RHS P^T and V sanitization via packed integer AND.
            u8v ph_u;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t x = __builtin_bit_cast(uint32_t, h2{(_Float16) p[2 * j], (_Float16) p[2 * j + 1]});
                const uint32_t y = xor16_u32(x);
                const uint32_t ev = hi_half ? y : x;
                const uint32_t od = hi_half ? x : y;
                ph_u[2 * j]     = (ev & 0xffffu) | (od << 16);
                ph_u[2 * j + 1] = (ev >> 16) | (od & 0xffff0000u);
            }
            const v16h pt_frag = __builtin_bit_cast(v16h, ph_u);

            uint32_t vmask[8];
            if (is_plain) {
#pragma unroll
                for (int j = 0; j < 8; ++j) { vmask[j] = 0xffffffffu; }
            } else {
                const u4 mv0 = *(const u4 *) (m_row + kv_base + 0);
                const u4 mv1 = *(const u4 *) (m_row + kv_base + 8);
                const uint32_t mw_v[8] = { mv0[0], mv0[1], mv0[2], mv0[3], mv1[0], mv1[1], mv1[2], mv1[3] };
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint32_t wj = __builtin_amdgcn_readfirstlane(mw_v[j]);
                    const uint32_t lo_ok = ((wj & 0xffffu) != 0xfc00u) ? 0x0000ffffu : 0u;
                    const uint32_t hi_ok = ((wj >> 16)     != 0xfc00u) ? 0xffff0000u : 0u;
                    vmask[j] = lo_ok | hi_ok;
                }
            }

#pragma unroll
            for (int db = 0; db < 8; ++db) {
                const u4 v0 = *(const u4 *) &vt_lds[db * 16 + h_local][0];
                const u4 v1 = *(const u4 *) &vt_lds[db * 16 + h_local][8];
                const u8v vf_u = u8v{
                    v0[0] & vmask[0], v0[1] & vmask[1], v0[2] & vmask[2], v0[3] & vmask[3],
                    v1[0] & vmask[4], v1[1] & vmask[5], v1[2] & vmask[6], v1[3] & vmask[7]
                };
                const v16h vf = __builtin_bit_cast(v16h, vf_u);
                o[db] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(vf, pt_frag, o[db]);
            }
        }

        __syncthreads();
    }

    // Epilogue: only real rows write. Only exact zero sum counts as empty.
    if (q_real) {
        const uint64_t tok_linear = (uint64_t) stream * n_q + q_row;
        const uint64_t dst_tok = ((uint64_t) split_id * n_stream * n_q) + tok_linear;
        const uint64_t j = dst_tok * 32ull + q_head;
        float * orow = out_buf + j * 128ull;

        if (n_split == 1u) {
            if (l_run != 0.0f) {
                const float inv_l = 1.0f / l_run;
#pragma unroll
                for (int db = 0; db < 8; ++db) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const float val = o[db][e] * inv_l;
                        orow[db * 16 + 2 * e + hi_half] = isinf(val) ? NAN : val;
                    }
                }
            } else {
#pragma unroll
                for (int db = 0; db < 8; ++db) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        orow[db * 16 + 2 * e + hi_half] = 0.0f;
                    }
                }
            }
        } else {
#pragma unroll
            for (int db = 0; db < 8; ++db) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    orow[db * 16 + 2 * e + hi_half] = o[db][e];
                }
            }
            if (hi_half == 0u) {
                ml_buf[j] = make_float2(m_run, l_run);
            }
        }
    }
#else
    GGML_UNUSED_VARS(q_buf, k_buf, v_buf, mask_buf, kv_max_blks, out_buf, ml_buf,
                     n_q, n_kv, n_stream, n_split,
                     q_s1, q_s2, q_s3, k_s1, k_s2, k_s3, v_s1, v_s2, v_s3, m_s1, m_s3, sm_scale);
    NO_DEVICE_CODE;
#endif
}

// Merge split-K partials in ascending split order; only exact ml.y == 0.0f counts as empty.
__global__ void __launch_bounds__(128)
gqa16_merge_kernel(
        const float  * __restrict__ Op,
        const float2 * __restrict__ ML,
        float        * __restrict__ dst,
        const int     n_split,
        const int64_t stride_p) {
#if defined(FATTN_GQA16_ENABLED)
    const int64_t r = (int64_t) blockIdx.x;
    const int d = threadIdx.x;

    float M = -INFINITY;
    bool any_valid = false;
    bool any_nan = false;
    for (int p = 0; p < n_split; ++p) {
        const float2 ml = ML[(int64_t) p * stride_p + r];
        if (ml.y != 0.0f) {
            if (isnan(ml.x) || isnan(ml.y) || isinf(ml.x)) {
                any_nan = true;
            }
            M = any_valid ? fmaxf(M, ml.x) : ml.x;
            any_valid = true;
        }
    }
    if (!any_valid) {
        dst[r * 128 + d] = 0.0f;
        return;
    }
    if (any_nan) {
        dst[r * 128 + d] = NAN;
        return;
    }

    constexpr float LOG2E = 1.4426950408889634f;
    float num = 0.0f;
    float den = 0.0f;
    for (int p = 0; p < n_split; ++p) {
        const int64_t idx = (int64_t) p * stride_p + r;
        const float2 ml = ML[idx];
        if (ml.y != 0.0f) {
            const float w = exp2f((ml.x - M) * LOG2E);
            num += w * Op[idx * 128 + d];
            den += w * ml.y;
        }
    }
    const float val = (den != 0.0f) ? (num / den) : 0.0f;
    dst[r * 128 + d] = isinf(val) ? NAN : val;
#else
    GGML_UNUSED_VARS(Op, ML, dst, n_split, stride_p);
    NO_DEVICE_CODE;
#endif
}

struct LaunchConfig {
    int      T = 0;
    int      N = 0;
    int      P = 0;
    uint32_t R = 0;
    uint32_t L = 0;
    uint32_t S = 0;
    uint64_t q_s1 = 0, q_s2 = 0, q_s3 = 0;
    uint64_t k_s1 = 0, k_s2 = 0, k_s3 = 0;
    uint64_t v_s1 = 0, v_s2 = 0, v_s3 = 0;
    uint64_t m_s1 = 0, m_s3 = 0;
    float    sm_scale = 0.0f;
    size_t   op_offset = 0;
    size_t   ml_offset = 0;
    size_t   required_scratch = 0;
};

static inline bool ptr_aligned(const void * p, size_t align) {
    return (reinterpret_cast<uintptr_t>(p) % align) == 0;
}

static inline size_t align_up(size_t v, size_t align) {
    return (v + align - 1) & ~(align - 1);
}

static inline bool checked_span_bytes(
        uint64_t n1, uint64_t nb1,
        uint64_t n2, uint64_t nb2,
        uint64_t n3, uint64_t nb3,
        uint64_t inner_bytes,
        uint64_t & out_bytes) {
    uint64_t p1 = 0, p2 = 0, p3 = 0, sum = inner_bytes;
    if (n1 > 1 && __builtin_mul_overflow(n1 - 1, nb1, &p1)) return false;
    if (n2 > 1 && __builtin_mul_overflow(n2 - 1, nb2, &p2)) return false;
    if (n3 > 1 && __builtin_mul_overflow(n3 - 1, nb3, &p3)) return false;
    if (__builtin_add_overflow(sum, p1, &sum)) return false;
    if (__builtin_add_overflow(sum, p2, &sum)) return false;
    if (__builtin_add_overflow(sum, p3, &sum)) return false;
    out_bytes = sum;
    return true;
}

static inline bool check_buffer_extent(const ggml_tensor * t, uint64_t span_bytes) {
    const ggml_tensor * root = t->view_src ? t->view_src : t;
    if (!root->buffer) {
        return true;
    }
    void * base = ggml_backend_buffer_get_base(root->buffer);
    const size_t size = ggml_backend_buffer_get_size(root->buffer);
    if (!base || size == 0) {
        return true;
    }
    const uintptr_t p = reinterpret_cast<uintptr_t>(t->data);
    const uintptr_t b = reinterpret_cast<uintptr_t>(base);
    if (p < b) {
        return false;
    }
    const uint64_t off = (uint64_t) (p - b);
    uint64_t end = 0;
    if (__builtin_add_overflow(off, span_bytes, &end)) {
        return false;
    }
    return end <= (uint64_t) size;
}

static inline bool ranges_overlap(const void * a, uint64_t a_bytes, const void * b, uint64_t b_bytes) {
    const uintptr_t a0 = reinterpret_cast<uintptr_t>(a);
    const uintptr_t b0 = reinterpret_cast<uintptr_t>(b);
    uint64_t a1 = 0, b1 = 0;
    if (__builtin_add_overflow((uint64_t) a0, a_bytes, &a1)) return true;
    if (__builtin_add_overflow((uint64_t) b0, b_bytes, &b1)) return true;
    return !(a1 <= (uint64_t) b0 || b1 <= (uint64_t) a0);
}

static bool build_launch_config(const ggml_backend_cuda_context & ctx, const ggml_tensor * dst, LaunchConfig & cfg) {
    if (ctx.fattn_gqa16_disabled) {
        return false;
    }
    if (!GGML_CUDA_CC_IS_RDNA3_5(ggml_cuda_info().devices[ctx.device].cc)) {
        return false;
    }
    if (!dst || dst->op != GGML_OP_FLASH_ATTN_EXT) {
        return false;
    }

    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    if (!Q || !K || !V || !mask) {
        return false;
    }
    for (int i = 4; i < GGML_MAX_SRC; ++i) {
        if (dst->src[i] != nullptr) {
            return false;
        }
    }

    if (Q->type != GGML_TYPE_F32 || K->type != GGML_TYPE_F16 || V->type != GGML_TYPE_F16 ||
        mask->type != GGML_TYPE_F16 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (ggml_flash_attn_ext_get_prec(dst) != GGML_PREC_F32) {
        return false;
    }

    float scale = 0.0f, max_bias = 0.0f, softcap = 0.0f;
    memcpy(&scale,    (const float *) dst->op_params + 0, sizeof(float));
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&softcap,  (const float *) dst->op_params + 2, sizeof(float));
    if (!std::isfinite(scale) || scale <= 0.0f || max_bias != 0.0f || softcap != 0.0f) {
        return false;
    }

    if (Q->ne[0] != D || K->ne[0] != D || V->ne[0] != D) {
        return false;
    }
    if (Q->ne[2] != NQ || K->ne[2] != NKV || V->ne[2] != NKV) {
        return false;
    }

    const int64_t R = Q->ne[1];
    const int64_t L = K->ne[1];
    const int64_t S = Q->ne[3];
    if (R < 8 || R > 512) {
        return false;
    }
    if (V->ne[1] != L || L < 8192 || L > 262144 || (L % 256) != 0) {
        return false;
    }
    if (S < 1 || S > 4 || K->ne[3] != S || V->ne[3] != S) {
        return false;
    }
    if (mask->ne[0] < L || mask->ne[1] < R || mask->ne[2] != 1 || (mask->ne[3] != S && mask->ne[3] != 1)) {
        return false;
    }
    if (dst->ne[0] != D || dst->ne[1] != NQ || dst->ne[2] != R || dst->ne[3] != S || !ggml_is_contiguous(dst)) {
        return false;
    }

    if (Q->nb[0] != 4 || K->nb[0] != 2 || V->nb[0] != 2 || mask->nb[0] != 2 || dst->nb[0] != 4) {
        return false;
    }

    if (!Q->data || !K->data || !V->data || !mask->data || !dst->data) {
        return false;
    }
    if (!ptr_aligned(Q->data, 16) || !ptr_aligned(K->data, 16) ||
        !ptr_aligned(V->data, 16) || !ptr_aligned(dst->data, 16) ||
        !ptr_aligned(mask->data, 32)) {
        return false;
    }

    const bool m_broadcast_s = (mask->ne[3] == 1);
    if ((Q->nb[1] % 16) != 0 || (Q->nb[2] % 16) != 0 || (S > 1 && (Q->nb[3] % 16) != 0)) return false;
    if ((K->nb[1] % 16) != 0 || (K->nb[2] % 16) != 0 || (S > 1 && (K->nb[3] % 16) != 0)) return false;
    if ((V->nb[1] % 16) != 0 || (V->nb[2] % 16) != 0 || (S > 1 && (V->nb[3] % 16) != 0)) return false;
    if ((mask->nb[1] % 32) != 0 || (S > 1 && !m_broadcast_s && (mask->nb[3] % 32) != 0)) return false;

    const uint64_t q_s1 = Q->nb[1] / 4;
    const uint64_t q_s2 = Q->nb[2] / 4;
    const uint64_t q_s3 = (S > 1) ? (Q->nb[3] / 4) : 0;

    const uint64_t k_s1 = K->nb[1] / 2;
    const uint64_t k_s2 = K->nb[2] / 2;
    const uint64_t k_s3 = (S > 1) ? (K->nb[3] / 2) : 0;

    const uint64_t v_s1 = V->nb[1] / 2;
    const uint64_t v_s2 = V->nb[2] / 2;
    const uint64_t v_s3 = (S > 1) ? (V->nb[3] / 2) : 0;

    const uint64_t m_s1 = mask->nb[1] / 2;
    const uint64_t m_s3 = (S > 1 && !m_broadcast_s) ? (mask->nb[3] / 2) : 0;

    if (q_s1 < D || q_s2 < D || k_s1 < D || k_s2 < D || v_s1 < D || v_s2 < D || m_s1 < (uint64_t) L) {
        return false;
    }

    uint64_t q_bytes = 0, k_bytes = 0, v_bytes = 0, m_bytes = 0;
    const uint64_t dst_bytes = (uint64_t) S * (uint64_t) R * NQ * D * sizeof(float);
    if (!checked_span_bytes((uint64_t) R, Q->nb[1], NQ, Q->nb[2], (uint64_t) S, S > 1 ? Q->nb[3] : 0, D * 4ull, q_bytes)) return false;
    if (!checked_span_bytes((uint64_t) L, K->nb[1], NKV, K->nb[2], (uint64_t) S, S > 1 ? K->nb[3] : 0, D * 2ull, k_bytes)) return false;
    if (!checked_span_bytes((uint64_t) L, V->nb[1], NKV, V->nb[2], (uint64_t) S, S > 1 ? V->nb[3] : 0, D * 2ull, v_bytes)) return false;
    if (!checked_span_bytes((uint64_t) R, mask->nb[1], 1, 0, (uint64_t) S, (S > 1 && !m_broadcast_s) ? mask->nb[3] : 0, (uint64_t) L * 2ull, m_bytes)) return false;

    if (!check_buffer_extent(Q, q_bytes) || !check_buffer_extent(K, k_bytes) ||
        !check_buffer_extent(V, v_bytes) || !check_buffer_extent(mask, m_bytes) ||
        !check_buffer_extent(dst, dst_bytes)) {
        return false;
    }

    if (ranges_overlap(dst->data, dst_bytes, Q->data, q_bytes) ||
        ranges_overlap(dst->data, dst_bytes, K->data, k_bytes) ||
        ranges_overlap(dst->data, dst_bytes, V->data, v_bytes) ||
        ranges_overlap(dst->data, dst_bytes, mask->data, m_bytes)) {
        return false;
    }

    const int T = (R <= 8) ? 8 : 16;
    const int N = (int) ((R + T - 1) / T);
    const int target = (T == 8) ? 32 : 20;
    const int denom = (int) S * N;
    const int P = std::max(1, (target + denom - 1) / denom);

    const size_t kv_max_bytes = (size_t) N * (size_t) S * sizeof(uint32_t);
    if (kv_max_bytes > KV_MAX_RESERVED_BYTES) {
        return false;
    }

    size_t op_off = KV_MAX_RESERVED_BYTES;
    size_t ml_off = KV_MAX_RESERVED_BYTES;
    size_t req_bytes = KV_MAX_RESERVED_BYTES;
    if (P > 1) {
        const size_t n_rows = (size_t) P * (size_t) S * (size_t) R * NQ;
        const size_t op_bytes = n_rows * D * sizeof(float);
        const size_t ml_bytes = n_rows * sizeof(float2);
        ml_off = op_off + align_up(op_bytes, 256);
        req_bytes = ml_off + ml_bytes;
    }
    if (req_bytes > SCRATCH_BYTES) {
        return false;
    }

    cfg.T = T;
    cfg.N = N;
    cfg.P = P;
    cfg.R = (uint32_t) R;
    cfg.L = (uint32_t) L;
    cfg.S = (uint32_t) S;
    cfg.q_s1 = q_s1; cfg.q_s2 = q_s2; cfg.q_s3 = q_s3;
    cfg.k_s1 = k_s1; cfg.k_s2 = k_s2; cfg.k_s3 = k_s3;
    cfg.v_s1 = v_s1; cfg.v_s2 = v_s2; cfg.v_s3 = v_s3;
    cfg.m_s1 = m_s1; cfg.m_s3 = m_s3;
    cfg.sm_scale = scale;
    cfg.op_offset = op_off;
    cfg.ml_offset = ml_off;
    cfg.required_scratch = req_bytes;
    return true;
}

static bool ensure_scratch(ggml_backend_cuda_context & ctx, int stream_no, size_t min_bytes) {
    if (stream_no < 0 || stream_no >= GGML_CUDA_MAX_STREAMS) {
        return false;
    }
    auto bump_plan_gen_if_captured = [&]() {
#ifdef USE_CUDA_GRAPH
        if (ctx.any_cuda_graph_has_instance()) {
            ctx.fattn_gqa16_plan_gen++;
        }
#endif
    };
    if (ctx.fattn_gqa16_scratch_inject_fail) {
        if (!ctx.fattn_gqa16_scratch_failed[stream_no]) {
            ctx.fattn_gqa16_scratch_failed[stream_no] = true;
            bump_plan_gen_if_captured();
            GGML_LOG_WARN("fattn_gqa16: scratch allocation refused on device %d stream %d; falling back to stock\n",
                          ctx.device, stream_no);
        }
        return false;
    }
    if (ctx.fattn_gqa16_scratch[stream_no] != nullptr) {
        return ctx.fattn_gqa16_scratch_size[stream_no] >= min_bytes;
    }
    if (ctx.fattn_gqa16_scratch_failed[stream_no]) {
        return false;
    }
    void * ptr = nullptr;
    ggml_cuda_set_device(ctx.device);
    const cudaError_t err = cudaMalloc(&ptr, SCRATCH_BYTES);
    if (err != cudaSuccess || ptr == nullptr) {
        (void) cudaGetLastError();
        ctx.fattn_gqa16_scratch_failed[stream_no] = true;
        bump_plan_gen_if_captured();
        GGML_LOG_WARN("fattn_gqa16: failed to allocate %zu B scratch on device %d stream %d (%s); falling back to stock\n",
                      SCRATCH_BYTES, ctx.device, stream_no, cudaGetErrorString(err));
        return false;
    }
    ctx.fattn_gqa16_scratch[stream_no] = ptr;
    ctx.fattn_gqa16_scratch_size[stream_no] = SCRATCH_BYTES;
    bump_plan_gen_if_captured();
    return SCRATCH_BYTES >= min_bytes;
}

} // namespace gqa16_fa

bool ggml_cuda_fattn_gqa16_device_supported(int device) {
    if (device < 0 || device >= ggml_cuda_info().device_count) {
        return false;
    }
    return GGML_CUDA_CC_IS_RDNA3_5(ggml_cuda_info().devices[device].cc);
}

void ggml_cuda_fattn_gqa16_preflight(
        ggml_backend_cuda_context & ctx,
        const ggml_cgraph * cgraph) {
    if (ctx.fattn_gqa16_disabled || !ggml_cuda_fattn_gqa16_device_supported(ctx.device)) {
        return;
    }

    // Walk nodes only when preparing a capture; pre-allocate scratch for stream 0
    // and any side streams active in this graph's overlap or concurrent-event maps.
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        if (node->op != GGML_OP_FLASH_ATTN_EXT || (node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }
        gqa16_fa::LaunchConfig cfg;
        if (!gqa16_fa::build_launch_config(ctx, node, cfg)) {
            continue;
        }

        bool need_stream[GGML_CUDA_MAX_STREAMS] = {};
        need_stream[0] = true;
        if (ctx.curr_stream_no >= 0 && ctx.curr_stream_no < GGML_CUDA_MAX_STREAMS) {
            need_stream[ctx.curr_stream_no] = true;
        }
        for (const auto & kv : ctx.ovl_regions) {
            const int side = (kv.second.kind == 2) ? (GGML_CUDA_SIDE_STREAM + 1) : GGML_CUDA_SIDE_STREAM;
            if (side >= 0 && side < GGML_CUDA_MAX_STREAMS) {
                need_stream[side] = true;
            }
        }
        for (const auto & kv : ctx.stream_context().concurrent_events) {
            if (!kv.second.is_valid()) {
                continue;
            }
            for (const auto & sm : kv.second.stream_mapping) {
                if (sm.second >= 0 && sm.second < GGML_CUDA_MAX_STREAMS) {
                    need_stream[sm.second] = true;
                }
            }
        }
        for (int s = 0; s < GGML_CUDA_MAX_STREAMS; ++s) {
            if (need_stream[s]) {
                (void) gqa16_fa::ensure_scratch(ctx, s, gqa16_fa::SCRATCH_BYTES);
            }
        }
        return;
    }
}

bool ggml_cuda_fattn_gqa16_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    gqa16_fa::LaunchConfig cfg;
    if (!gqa16_fa::build_launch_config(ctx, dst, cfg)) {
        return false;
    }

    const int stream_no = ctx.curr_stream_no;
    if (stream_no < 0 || stream_no >= GGML_CUDA_MAX_STREAMS) {
        return false;
    }

    cudaStream_t stream = ctx.stream();
    if (ctx.fattn_gqa16_scratch[stream_no] == nullptr ||
        ctx.fattn_gqa16_scratch_size[stream_no] < cfg.required_scratch) {
        cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
        const cudaError_t cap_err = cudaStreamIsCapturing(stream, &cap_status);
        if (cap_err != cudaSuccess || cap_status != cudaStreamCaptureStatusNone) {
            if (cap_err != cudaSuccess) {
                (void) cudaGetLastError();
            }
            return false;
        }
        if (!gqa16_fa::ensure_scratch(ctx, stream_no, cfg.required_scratch)) {
            return false;
        }
    }

    char * scratch = (char *) ctx.fattn_gqa16_scratch[stream_no];
    uint32_t * kv_max_blks = (uint32_t *) scratch;
    float    * out_buf     = (cfg.P > 1) ? (float *) (scratch + cfg.op_offset) : (float *) dst->data;
    float2   * ml_buf      = (cfg.P > 1) ? (float2 *) (scratch + cfg.ml_offset) : nullptr;

    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    // 1. Scan mask backward per (query_tile, stream) on device.
    {
        const dim3 scan_grid((unsigned int) cfg.N, (unsigned int) cfg.S, 1u);
        const dim3 scan_block(256u, 1u, 1u);
        gqa16_fa::gqa16_scan_kv_max_kernel<<<scan_grid, scan_block, 0, stream>>>(
            (const _Float16 *) mask->data,
            kv_max_blks,
            cfg.R, cfg.L, cfg.S, (uint32_t) cfg.T,
            cfg.m_s1, cfg.m_s3);
        CUDA_CHECK(cudaGetLastError());
    }

    // 2. Main grouped attention kernel.
    {
        const dim3 grid((unsigned int) cfg.N, (unsigned int) (2u * cfg.S), (unsigned int) cfg.P);
        const dim3 block((unsigned int) (32 * cfg.T), 1u, 1u);
        if (cfg.T == 8) {
            gqa16_fa::gqa16_fa_hip_kernel<8><<<grid, block, 0, stream>>>(
                (const float *) Q->data,
                (const _Float16 *) K->data,
                (const _Float16 *) V->data,
                (const _Float16 *) mask->data,
                kv_max_blks,
                out_buf, ml_buf,
                cfg.R, cfg.L, cfg.S, (uint32_t) cfg.P,
                cfg.q_s1, cfg.q_s2, cfg.q_s3,
                cfg.k_s1, cfg.k_s2, cfg.k_s3,
                cfg.v_s1, cfg.v_s2, cfg.v_s3,
                cfg.m_s1, cfg.m_s3,
                cfg.sm_scale);
        } else {
            gqa16_fa::gqa16_fa_hip_kernel<16><<<grid, block, 0, stream>>>(
                (const float *) Q->data,
                (const _Float16 *) K->data,
                (const _Float16 *) V->data,
                (const _Float16 *) mask->data,
                kv_max_blks,
                out_buf, ml_buf,
                cfg.R, cfg.L, cfg.S, (uint32_t) cfg.P,
                cfg.q_s1, cfg.q_s2, cfg.q_s3,
                cfg.k_s1, cfg.k_s2, cfg.k_s3,
                cfg.v_s1, cfg.v_s2, cfg.v_s3,
                cfg.m_s1, cfg.m_s3,
                cfg.sm_scale);
        }
        CUDA_CHECK(cudaGetLastError());
    }

    // 3. Merge split-K partials in FP32 when P > 1.
    if (cfg.P > 1) {
        const int64_t stride_p = (int64_t) cfg.S * (int64_t) cfg.R * gqa16_fa::NQ;
        const dim3 merge_grid((unsigned int) stride_p, 1u, 1u);
        const dim3 merge_block(128u, 1u, 1u);
        gqa16_fa::gqa16_merge_kernel<<<merge_grid, merge_block, 0, stream>>>(
            out_buf, ml_buf, (float *) dst->data, cfg.P, stride_p);
        CUDA_CHECK(cudaGetLastError());
    }

    ctx.fattn_gqa16_dispatches++;
    return true;
}

void ggml_cuda_fattn_gqa16_free_scratch(ggml_backend_cuda_context & ctx) {
    ggml_cuda_set_device(ctx.device);
    for (int j = 0; j < GGML_CUDA_MAX_STREAMS; ++j) {
        if (ctx.fattn_gqa16_scratch[j] != nullptr) {
            CUDA_CHECK(cudaFree(ctx.fattn_gqa16_scratch[j]));
            ctx.fattn_gqa16_scratch[j] = nullptr;
            ctx.fattn_gqa16_scratch_size[j] = 0;
        }
        ctx.fattn_gqa16_scratch_failed[j] = false;
    }
}

#endif // defined(GGML_USE_HIP)
