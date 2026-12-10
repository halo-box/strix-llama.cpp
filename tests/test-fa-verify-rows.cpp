// Speculative verify rows (issue 354): an n-row FLASH_ATTN_EXT must give every query row the result of the one-row op on the
// same K/V and that row's mask, bit for bit, when the op carries GGML_HINT_EXACT_BATCH. Shapes as Qwen4-35B-A3B's attention
// (hd 256, 16 q heads, 2 kv heads, f16 K/V cache views, f16 causal mask, f32 accumulation). Per case: rows differing with and
// without the hint. Variants: KV length, where the causal boundary sits, and the content of the masked key slots in the
// one-row graphs (same as the batch, or zero: in a real decode those slots hold the batch's later tokens or stale data).
// Exit 1 if a hinted case differs; 0 without Vulkan0.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <algorithm>
#include <vector>

static ggml_backend_t g_be;

// one FA over rows [row0, row0 + n) of the n_all-row problem; K/V are [D*HKV, KV] cache tensors viewed as [D, KV, HKV]
static std::vector<float> run_fa(int64_t D, int64_t H, int64_t HKV, int64_t KV, int64_t n, int64_t row0,
                                 const std::vector<float> & q_all, const std::vector<ggml_fp16_t> & kc, const std::vector<ggml_fp16_t> & vc,
                                 const std::vector<ggml_fp16_t> & mask_all, bool hint) {
    ggml_init_params ip = { 32 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * qs = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, H, n);          // [D, H, n] as after the q projection
    ggml_tensor * kcache = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, D * HKV, KV);
    ggml_tensor * vcache = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, D * HKV, KV);
    ggml_tensor * m = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, KV, n);
    ggml_tensor * q = ggml_permute(ctx, qs, 0, 2, 1, 3);                         // [D, n, H]
    ggml_tensor * k = ggml_view_3d(ctx, kcache, D, KV, HKV, kcache->nb[1], D * sizeof(ggml_fp16_t), 0);
    ggml_tensor * v = ggml_view_3d(ctx, vcache, D, KV, HKV, vcache->nb[1], D * sizeof(ggml_fp16_t), 0);
    ggml_tensor * out = ggml_flash_attn_ext(ctx, q, k, v, m, 1.0f / 16.0f, 0.0f, 0.0f);
    ggml_prec_set_acc(out, GGML_PREC_F32);
    if (hint) {
        ggml_flash_attn_ext_set_hint(out, GGML_HINT_EXACT_BATCH);
    }
    ggml_set_output(out);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, g_be);
    ggml_backend_tensor_set(qs, q_all.data() + row0 * D * H, 0, ggml_nbytes(qs));
    ggml_backend_tensor_set(kcache, kc.data(), 0, ggml_nbytes(kcache));
    ggml_backend_tensor_set(vcache, vc.data(), 0, ggml_nbytes(vcache));
    ggml_backend_tensor_set(m, mask_all.data() + row0 * KV, 0, ggml_nbytes(m));
    ggml_backend_graph_compute(g_be, gf);
    std::vector<float> res(ggml_nelements(out));
    ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return res;
}

static int g_fail = 0;

// n rows; row i sees keys [0, last + i]; masked_zero: the one-row runs see zeros in the key/value slots row i cannot see
// masked: 0 same, 1 zero K and V, 2 zero K only, 3 zero V only, 4 other random K and V
static void run_case(int64_t KV, int64_t n, int64_t last, int masked) {
    static const char * const masked_names[] = { "same", "zero", "zeroK", "zeroV", "rand" };
    const bool masked_zero = masked != 0;
    const int64_t D = 256, H = 16, HKV = 2;
    std::mt19937 rng(1234 + (uint32_t) KV + (uint32_t) last);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    std::vector<float> q((size_t) D * H * n);
    for (auto & x : q) x = u(rng);
    std::vector<ggml_fp16_t> kc((size_t) D * HKV * KV), vc((size_t) D * HKV * KV);
    for (auto & x : kc) x = ggml_fp32_to_fp16(u(rng));
    for (auto & x : vc) x = ggml_fp32_to_fp16(u(rng));
    std::vector<ggml_fp16_t> mask((size_t) KV * n);
    for (int64_t i = 0; i < n; ++i) {
        for (int64_t j = 0; j < KV; ++j) {
            mask[(size_t) i * KV + j] = ggml_fp32_to_fp16(j <= last + i ? 0.0f : -INFINITY);
        }
    }
    for (int hint = 0; hint < 2; ++hint) {
        const std::vector<float> batch = run_fa(D, H, HKV, KV, n, 0, q, kc, vc, mask, hint);
        int nd = 0;
        std::string rows;
        for (int64_t i = 0; i < n; ++i) {
            std::vector<ggml_fp16_t> k1 = kc, v1 = vc;
            if (masked_zero) {
                std::mt19937 rng2(99 + (uint32_t) i);
                for (int64_t j = last + i + 1; j < KV; ++j) {
                    for (int64_t e = j * D * HKV; e < (j + 1) * D * HKV; ++e) {
                        const ggml_fp16_t z = ggml_fp32_to_fp16(masked == 4 ? u(rng2) : 0.0f);
                        if (masked != 3) k1[e] = z;
                        if (masked != 2) v1[e] = (masked == 4) ? ggml_fp32_to_fp16(u(rng2)) : z;
                    }
                }
            }
            const std::vector<float> one = run_fa(D, H, HKV, KV, 1, i, q, k1, v1, mask, hint);
            if (memcmp(batch.data() + i * D * H, one.data(), D * H * sizeof(float)) != 0) {
                nd++;
                rows += " " + std::to_string(i);
            }
        }
        printf("fa-rows KV %5lld n %lld last %5lld masked-slots %-5s hint %d: rows differing %d/%lld%s%s\n", (long long) KV,
               (long long) n, (long long) last, masked_names[masked], hint, nd, (long long) n, nd ? " :" : "", rows.c_str());
        if (hint && nd) g_fail++;
    }
}

int main() {
    ggml_backend_load_all();
    ggml_backend_dev_t dev = ggml_backend_dev_by_name("Vulkan0");
    if (!dev) {
        printf("test-fa-verify-rows: no Vulkan0 device, skipped\n");
        return 0;
    }
    g_be = ggml_backend_dev_init(dev, nullptr);
    const int64_t n = 4;
    for (int64_t KV : { 256, 512, 1024, 4096 }) {
        for (int64_t last : { (int64_t) 90, (int64_t) 95, KV - n - 33, KV - n }) {
            for (int z = 0; z < 5; ++z) {
                run_case(KV, n, last, z);
            }
        }
    }
    ggml_backend_free(g_be);
    printf("test-fa-verify-rows: %s (%d hinted cases with differing rows)\n", g_fail ? "FAIL" : "OK", g_fail);
    return g_fail ? 1 : 0;
}
