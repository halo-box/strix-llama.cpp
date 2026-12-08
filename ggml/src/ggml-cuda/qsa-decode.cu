#include "qsa-decode.cuh"
#if defined(GGML_USE_HIP)
#include "qsa-decode-wmma.cuh"

template<ggml_type type>
static __device__ __forceinline__ float qsa_decode_load(const char * row, const int d, const int lane) {
    if constexpr (type == GGML_TYPE_Q8_0) {
        const block_q8_0 * b = (const block_q8_0 *) row + d;
        return __half2float(b->d) * (float) b->qs[lane];
    } else {
        return __half2float(((const half *) row)[lane + d*32]);
    }
}

template<ggml_type type_k, ggml_type type_v>
static __global__ __launch_bounds__(128) void qsa_decode_partial(
        const char * q, const char * k, const char * v, const char * mask, const char * ids,
        size_t q1, size_t q2, size_t k1, size_t k2, size_t v1, size_t v2, size_t m1, size_t i1,
        int nk, int ns, int nh, int ratio, int splits, int chunk, float scale, float * partial) {
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int head = blockIdx.x, query = blockIdx.y, split = blockIdx.z;
    const int kv_head = head / ratio;
    const float * qr = (const float *) (q + query*q1 + head*q2);
    const int * ir = (const int *) (ids + query*i1);
    const half * mr = mask ? (const half *) (mask + query*m1) : nullptr;
    float qv[8], acc[8] = {};
#pragma unroll
    for (int d = 0; d < 8; ++d) { qv[d] = qr[lane + d*32]; }
    float mx = -INFINITY, sum = 0.0f;
    const int begin = split*chunk, end = min(ns, begin + chunk);
    for (int j = begin + warp; j < end; j += 4) {
        const int key = ir[j];
        if (key < 0 || key >= nk) { continue; }
        const float bias = mr ? __half2float(mr[key]) : 0.0f;
        if (bias == -INFINITY) { continue; }
        const char * kr = k + key*k1 + kv_head*k2;
        const char * vr = v + key*v1 + kv_head*v2;
        float dot = 0.0f;
#pragma unroll
        for (int d = 0; d < 8; ++d) { dot = fmaf(qv[d], qsa_decode_load<type_k>(kr, d, lane), dot); }
#pragma unroll
        for (int delta = 16; delta > 0; delta >>= 1) { dot += ggml_cuda_shfl_xor(dot, delta, 32); }
        const float score = dot*scale + bias;
        const float next = fmaxf(mx, score);
        const float alpha = expf(mx - next), weight = expf(score - next);
#pragma unroll
        for (int d = 0; d < 8; ++d) { acc[d] = acc[d]*alpha + weight*qsa_decode_load<type_v>(vr, d, lane); }
        sum = sum*alpha + weight;
        mx = next;
    }
    __shared__ float values[4][256];
    __shared__ float maxima[4], sums[4];
#pragma unroll
    for (int d = 0; d < 8; ++d) { values[warp][lane + d*32] = acc[d]; }
    if (lane == 0) { maxima[warp] = mx; sums[warp] = sum; }
    __syncthreads();
    float maximum = -INFINITY;
#pragma unroll
    for (int w = 0; w < 4; ++w) { maximum = fmaxf(maximum, maxima[w]); }
    float factors[4], total = 0.0f;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        factors[w] = sums[w] > 0.0f ? expf(maxima[w] - maximum) : 0.0f;
        total += factors[w]*sums[w];
    }
    float * dst = partial + ((size_t(query)*nh + head)*splits + split)*258;
    for (int d = threadIdx.x; d < 256; d += 128) {
        float value = 0.0f;
#pragma unroll
        for (int w = 0; w < 4; ++w) { value += values[w][d]*factors[w]; }
        dst[d] = value;
    }
    if (threadIdx.x == 0) { dst[256] = maximum; dst[257] = total; }
}

static __global__ __launch_bounds__(256) void qsa_decode_merge(
        const float * partial, float * out, int splits) {
    const int row = blockIdx.x, d = threadIdx.x;
    const float * src = partial + size_t(row)*splits*258;
    float maximum = -INFINITY;
    for (int s = 0; s < splits; ++s) { maximum = fmaxf(maximum, src[s*258 + 256]); }
    float sum = 0.0f, value = 0.0f;
    for (int s = 0; s < splits; ++s) {
        const float count = src[s*258 + 257];
        const float factor = count > 0.0f ? expf(src[s*258 + 256] - maximum) : 0.0f;
        value += src[s*258 + d]*factor;
        sum += count*factor;
    }
    out[size_t(row)*256 + d] = sum > 0.0f ? value/sum : 0.0f;
}

bool ggml_cuda_flash_attn_ext_qsa_decode_supported(ggml_backend_cuda_context & ctx, const ggml_tensor * dst) {
    return ggml_cuda_flash_attn_ext_qsa_decode_supported_dev(ctx.device, dst);
}
bool ggml_cuda_flash_attn_ext_qsa_decode_supported_dev(int device, const ggml_tensor * dst) {
    if (!GGML_CUDA_CC_IS_RDNA3_5(ggml_cuda_info().devices[device].cc)) { return false; }
    const auto * q = dst->src[0], * k = dst->src[1], * v = dst->src[2], * m = dst->src[3], * ids = dst->src[6];
    // the mask is optional: the launcher and both kernels take a null mask (visibility from the index rows alone)
    if (!q || !k || !v || !ids || dst->src[4] || dst->src[5] || dst->src[7] || ggml_get_op_params_i32(dst, 4) != 0) { return false; }
    float bias, cap;
    memcpy(&bias, (const char *) dst->op_params + 4, 4);
    memcpy(&cap, (const char *) dst->op_params + 8, 4);
    auto kv_type_ok = [](const ggml_tensor * t) {
        return (t->type == GGML_TYPE_F16 || t->type == GGML_TYPE_Q8_0) && t->nb[0] == ggml_type_size(t->type);
    };
    if (bias != 0.0f || cap != 0.0f || q->type != GGML_TYPE_F32 || !kv_type_ok(k) ||
        !kv_type_ok(v) || dst->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32 ||
        q->ne[0] != 256 || k->ne[0] != 256 || v->ne[0] != 256 || q->ne[1] < 1 || q->ne[1] > QSA_DECODE_MAX_QUERIES ||
        k->ne[1] < 1 || k->ne[1] > GGML_QSA_MAX_KEYS || v->ne[1] != k->ne[1] ||
        k->ne[2] < 1 || q->ne[2] % k->ne[2] || v->ne[2] != k->ne[2] ||
        q->ne[3] != 1 || k->ne[3] != 1 || v->ne[3] != 1 ||
        q->nb[0] != 4 || ids->nb[0] != 4 ||
        ids->ne[0] < 1 || ids->ne[0] > 2560 || ids->ne[1] < q->ne[1] || ids->ne[2] != 1 || ids->ne[3] != 1 ||
        !ggml_is_contiguous(dst)) { return false; }
    return !m || (m->type == GGML_TYPE_F16 && m->nb[0] == 2 && m->ne[0] >= k->ne[1] &&
                  m->ne[1] >= q->ne[1] && m->ne[2] == 1 && m->ne[3] == 1);
}

static __global__ void qsa_decode_unique_ids(const char * input, size_t stride, int * output, int count, int keys) {
    __shared__ int seen[8192];
    const int tid=threadIdx.x, row=blockIdx.x;
    for (int i=tid;i<8192;i+=blockDim.x) seen[i]=-1;
    __syncthreads();
    const auto * src=reinterpret_cast<const int *>(input+size_t(row)*stride);
    int * dst=output+size_t(row)*count;
    for (int j=tid;j<count;j+=blockDim.x) {
        const int key=src[j];
        dst[j]=-1;
        if (key<0 || key>=keys) continue;
        unsigned slot=(unsigned(key)*2654435761u)&8191u;
        while (true) {
            const int old=atomicCAS(seen+slot,-1,key);
            if (old==-1) { dst[j]=key; break; }
            if (old==key) break;
            slot=(slot+1)&8191u;
        }
    }
}

void ggml_cuda_flash_attn_ext_qsa_decode(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const auto * q = dst->src[0], * k = dst->src[1], * v = dst->src[2], * m = dst->src[3], * ids = dst->src[6];
    ggml_cuda_pool_alloc<int> unique_ids(ctx.pool(), size_t(ids->ne[0])*q->ne[1]);
    qsa_decode_unique_ids<<<q->ne[1],256,0,ctx.stream()>>>((const char *)ids->data,ids->nb[1],unique_ids.get(),ids->ne[0],k->ne[1]);
    const bool wmma = k->type == GGML_TYPE_F16 && v->type == GGML_TYPE_F16 && q->ne[2] == 12*k->ne[2] && k->nb[1]%16 == 0 &&
        k->nb[2]%16 == 0 && uintptr_t(k->data)%16 == 0;
    const int ns = ids->ne[0], nq = q->ne[1], nh = q->ne[2], step = wmma ? 64 : 128;
    // up to 8 queries every split covers `step` keys; with more queries the splits get longer so the grid stays
    // near its 8-query size and the partial buffer stays small (33 splits x 512 queries would need ~420 MB)
    int chunk = step;
    if (nq > 8) {
        const int target = std::max(1, (8*((ns + step - 1)/step) + nq - 1)/nq);
        chunk = ((ns + target - 1)/target + 15)/16*16;
    }
    const int splits = (ns + chunk - 1)/chunk;
    float scale;
    memcpy(&scale, dst->op_params, sizeof(scale));
    ggml_cuda_pool_alloc<float> partial(ctx.pool(), size_t(nq)*nh*splits*258);
    if (wmma) {
    qsa_decode_wmma_partial<<<dim3(k->ne[2], nq, splits), 256, 0, ctx.stream()>>>(
        (const char *) q->data, (const char *) k->data, (const char *) v->data,
        m ? (const char *) m->data : nullptr, (const char *) unique_ids.get(),
        q->nb[1], q->nb[2], k->nb[1], k->nb[2], v->nb[1], v->nb[2], m ? m->nb[1] : 0, size_t(ns)*sizeof(int),
        k->ne[1], ns, nh, splits, chunk, scale, partial.get());
    } else {
    auto run = [&](auto kernel) {
        kernel<<<dim3(nh, nq, splits), 128, 0, ctx.stream()>>>(
            (const char *) q->data, (const char *) k->data, (const char *) v->data,
            m ? (const char *) m->data : nullptr, (const char *) unique_ids.get(),
            q->nb[1], q->nb[2], k->nb[1], k->nb[2], v->nb[1], v->nb[2], m ? m->nb[1] : 0, size_t(ns)*sizeof(int),
            k->ne[1], ns, nh, nh/k->ne[2], splits, chunk, scale, partial.get());
    };
    const bool kq = k->type == GGML_TYPE_Q8_0, vq = v->type == GGML_TYPE_Q8_0;
    if (kq && vq)  { run(qsa_decode_partial<GGML_TYPE_Q8_0, GGML_TYPE_Q8_0>); }
    else if (kq)   { run(qsa_decode_partial<GGML_TYPE_Q8_0, GGML_TYPE_F16>); }
    else if (vq)   { run(qsa_decode_partial<GGML_TYPE_F16, GGML_TYPE_Q8_0>); }
    else           { run(qsa_decode_partial<GGML_TYPE_F16, GGML_TYPE_F16>); }
    }
    qsa_decode_merge<<<nq*nh, 256, 0, ctx.stream()>>>(partial.get(), (float *) dst->data, splits);
    CUDA_CHECK(cudaGetLastError());
}

#endif
