#include "ggml-hrx-ops.h"

#include <algorithm>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <string>

// Weight type config value of kernels/matmul/mul_mat_id.loom. The value is -1 if the type is not supported.
static int ggml_hrx_mul_mat_id_weight_type(ggml_type type) {
    switch (type) {
        case GGML_TYPE_F16:   return 1;
        case GGML_TYPE_Q8_0:  return 4;
        case GGML_TYPE_Q4_K:  return 12;
        case GGML_TYPE_Q5_K:  return 13;
        case GGML_TYPE_Q6_K:  return 14;
        case GGML_TYPE_F32:   return 32;
        case GGML_TYPE_NVFP4: return 40;
        default:              return -1;
    }
}

// The kernels load F32, NVFP4, Q4_K and Q5_K weights in 4-byte words, F16, Q8_0 and Q6_K weights in 2-byte halves.
static size_t ggml_hrx_mul_mat_id_weight_align(ggml_type type) {
    return type == GGML_TYPE_F32 || type == GGML_TYPE_NVFP4 || type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K ? 4 : 2;
}

// These take the grouped GEMV and the 128-route kernel (kernels/motifs/q4_k_moe.loom, q6_k_moe.loom), not the 64-route kernel.
static bool ggml_hrx_mul_mat_id_kquant(ggml_type type) {
    return type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q6_K;
}

// Q5_K gate and up projections (K > rows) through the 128-route kernel instead of the exact path, on gfx1151 with GGML_HRX_Q5_WMMA=1.
// The f16 input holds the Q8_K values of the exact path (ggml_mul_mat_id_x16_q8k). Down (K < rows) too with GGML_HRX_Q5_DOWN_WMMA=1:
// Qwen4-35B-A3B UD-Q4_K_XL, gfx1151, 2026-12-11, mean KLD against the exact path (4 corpora, c 8192) of layer 0 alone 0.009, but the
// exact path itself is 0.017 from the llama.cpp CPU backend and early-layer changes of that size add ~0.0001 to it (2026-12-12).
// Not in ggml_hrx_mul_mat_id_kquant: the GEMVs below the 128-route kernel have no Q5_K decode.
static bool ggml_hrx_q5_wmma(const ggml_hrx_device_context * dev, const ggml_tensor * w) {
    static const bool enabled = [] {
        const char * v = std::getenv("GGML_HRX_Q5_WMMA");
        return v != nullptr && std::strcmp(v, "1") == 0;
    }();
    static const bool down = [] {
        const char * v = std::getenv("GGML_HRX_Q5_DOWN_WMMA");
        return v != nullptr && std::strcmp(v, "1") == 0;
    }();
    return enabled && w != nullptr && w->type == GGML_TYPE_Q5_K && (w->ne[0] > w->ne[1] || down) &&
           std::strcmp(dev->arch->name, "gfx1151") == 0;
}

// ggml_mul_mat_id_x16 with the Q8_K values for a Q5_K weight: rows of k f32 values (k % 256 == 0) at x_off, x_s1 and x_s2 (floats,
// row = token * ne11 + slot) to f16 rows of k halves at xh_off.
static bool ggml_hrx_mmid_x16_q8k(ggml_backend_hrx_context * ctx, const ggml_tensor * x, int64_t x_off, int64_t x_s1, int64_t x_s2,
                                  int64_t x_span, int64_t ne11, int64_t rows, int64_t k, const ggml_tensor * xh, int64_t xh_off) {
    if (k % 256 != 0) {
        return false;
    }
    ggml_hrx_kernel_desc desc;
    desc.file   = "matmul/mul_mat_id_wmma.loom";
    desc.symbol = "ggml_mul_mat_id_x16_q8k";
    const int64_t n_blocks = rows * (k / 256);
    return ggml_hrx_dispatch(ctx, ggml_hrx_get_kernel(ctx->device, desc), { n_blocks },
        { n_blocks, k, ne11, x_off, x_s1, x_s2, x_span, xh_off, xh_off + rows * k }, { x, xh });
}

// The 8-bit GEMVs that read an expert once for all the routes of a call that use it (kernels/matmul/mul_mat_id_q8.loom, ggml_mul_mat_id_vq*_b):
// at most 8 tokens, 64 routes, one K per kernel: Q4_K 2048 (also gate and up with the activation) and 512, Q6_K 512. Null if none fits.
static const char * ggml_hrx_mul_mat_id_bucket(const ggml_tensor * w, const ggml_tensor * ids, bool glu) {
    if (ids->ne[1] < 1 || ids->ne[1] > 8 || ids->ne[0] * ids->ne[1] > 64) {
        return nullptr;
    }
    const int64_t k = w->ne[0];
    if (w->type == GGML_TYPE_Q4_K && k == 2048) {
        return glu ? "ggml_mul_mat_id_vq4_glu_b" : "ggml_mul_mat_id_vq4_b";
    }
    if (w->type == GGML_TYPE_Q4_K && k == 512 && !glu) {
        return "ggml_mul_mat_id_vq4_k512_b";
    }
    if (w->type == GGML_TYPE_Q6_K && k == 512 && !glu) {
        return "ggml_mul_mat_id_vq6_b";
    }
    return nullptr;
}

static const char * ggml_hrx_mul_mat_id_bucket_nreg(const ggml_tensor * ids) {
    return ids->ne[1] <= 4 ? "4" : "8";
}

static bool ggml_hrx_mul_mat_id_aligned(const ggml_tensor * t, size_t align) {
    if (t->view_offs % align != 0) {
        return false;
    }
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (t->nb[i] % align != 0) {
            return false;
        }
    }
    return true;
}

static constexpr int64_t GGML_HRX_Q5_DIRECT_ROUTES = 65535;
static constexpr int64_t GGML_HRX_Q5_GROUPED_ROUTES = 524288;
static constexpr int64_t GGML_HRX_Q5_ROUTE_TILE = 16;

static int ggml_hrx_q5_exact_tiled_min() {
    static const int min_routes = [] {
        const char * enabled = std::getenv("GGML_CPU_TILED_MM");
        if (enabled != nullptr && std::atoi(enabled) == 0) {
            return INT_MAX;
        }
        const char * forced = std::getenv("GGML_CPU_TILED_MM_FORCE");
        return forced != nullptr && std::atoi(forced) == 1 ? 1 : 8;
    }();
    return min_routes;
}

static bool ggml_hrx_q5_exact_grouped(int64_t n_routes, int64_t n_as) {
    return n_routes >= 8 * GGML_HRX_Q5_ROUTE_TILE && n_as < 1024 && ggml_hrx_q5_exact_tiled_min() != INT_MAX;
}

static bool ggml_hrx_q6_exact_large(const ggml_tensor * op) {
    const ggml_tensor * w = op->src[0];
    const ggml_tensor * x = op->src[1];
    const ggml_tensor * ids = op->src[2];
    if (w->type != GGML_TYPE_Q6_K || w->ne[0] != 512 || op->ne[0] != 2048 ||
        ids->ne[0] != 8 || ids->ne[1] != 32768 || x->ne[1] != 8 || x->ne[2] != 32768 ||
        w->ne[2] >= 1024 || w->ne[3] != 1 || x->ne[3] != 1 || op->ne[3] != 1 ||
        !ggml_is_contiguous(w) || !ggml_is_contiguous(x) || !ggml_is_contiguous(op) ||
        ggml_hrx_q5_exact_tiled_min() == INT_MAX) {
        return false;
    }
    const ggml_prec prec = ggml_prec_get_src(op, 1);
    const char * mode = std::getenv("GGML_HRX_Q6_LARGE_ROUTES");
    return (prec == GGML_PREC_UNDEFINED || prec >= GGML_PREC_Q8) &&
           mode != nullptr && std::strcmp(mode, "1") == 0;
}

// All kernels sum in F32. This meets each accumulator precision request (ggml_prec_get_acc).
bool ggml_hrx_supports_mul_mat_id(const ggml_hrx_device_context * dev, const ggml_tensor * op) {
    const ggml_tensor * w   = op->src[0];
    const ggml_tensor * x   = op->src[1];
    const ggml_tensor * ids = op->src[2];
    if (ggml_hrx_mul_mat_id_weight_type(w->type) < 0 || x->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32 ||
        op->type != GGML_TYPE_F32) {
        return false;
    }
    // graph_compute skips an empty dst.
    if (ggml_is_empty(op)) {
        return true;
    }
    if (w->type == GGML_TYPE_Q5_K) {
        const ggml_prec prec = ggml_prec_get_src(op, 1);
        if (strcmp(dev->arch->name, "gfx1151") != 0 || w->ne[0] > 8192 || w->ne[0] % 256 != 0 ||
            w->ne[2] > 1024 || w->ne[3] != 1 || x->ne[3] != 1 ||
            (prec != GGML_PREC_UNDEFINED && prec < GGML_PREC_Q8)) {
            return false;
        }
    }
    // The 8-bit GEMVs keep the quantized input row in the LDS.
    if (ggml_hrx_mul_mat_id_kquant(w->type) && (w->ne[0] > 8192 || x->ne[3] != 1)) {
        return false;
    }
    // An empty tensor cannot be a buffer binding.
    if (ggml_is_empty(w) || ggml_is_empty(x)) {
        return false;
    }
    // The kernels read K in units of 16 values with contiguous weight and input rows.
    if (w->ne[0] % 16 != 0 || w->nb[0] != ggml_type_size(w->type) || x->nb[0] != sizeof(float) || op->nb[0] != sizeof(float)) {
        return false;
    }
    if (!ggml_hrx_mul_mat_id_aligned(w, ggml_hrx_mul_mat_id_weight_align(w->type)) || !ggml_hrx_mul_mat_id_aligned(x, 4) ||
        !ggml_hrx_mul_mat_id_aligned(ids, 4) || !ggml_hrx_mul_mat_id_aligned(op, 4)) {
        return false;
    }
    const int64_t n_routes = ids->ne[0] * ids->ne[1];
    if (n_routes > dev->arch->max_workgroups_yz) {
        return false;
    }
    const bool q5_large = w->type == GGML_TYPE_Q5_K && n_routes > GGML_HRX_Q5_DIRECT_ROUTES;
    if (q5_large) {
        const char * large = std::getenv("GGML_HRX_Q5_LARGE_ROUTES");
        if (large == nullptr || std::strcmp(large, "1") != 0 || n_routes > GGML_HRX_Q5_GROUPED_ROUTES ||
            ids->ne[0] > GGML_HRX_Q5_DIRECT_ROUTES || x->ne[1] > GGML_HRX_Q5_DIRECT_ROUTES ||
            w->ne[0] / 256 * x->ne[1] * x->ne[2] > INT_MAX / 292 ||
            !ggml_hrx_q5_exact_grouped(n_routes, w->ne[2])) {
            return false;
        }
    }
    // Indices, strides and spans are 32-bit launch scalars.
    // Grouped exact kernels index F32 elements, including the 2 GiB down result at 32K on gfx1151.
    const bool q6_large = strcmp(dev->arch->name, "gfx1151") == 0 && ggml_hrx_q6_exact_large(op);
    const size_t dst_bytes = q5_large || q6_large ? size_t(INT_MAX) + 1 : size_t(INT_MAX);
    return ggml_nbytes(w) <= INT_MAX && ggml_nbytes(x) <= INT_MAX && ggml_nbytes(ids) <= INT_MAX && ggml_nbytes(op) <= dst_bytes;
}

// Same arch check as the matrix-op kernel of mul_mat.
static bool ggml_hrx_mul_mat_id_wmma_arch(const ggml_hrx_device_context * dev) {
    const ggml_hrx_matrix_op op = dev->arch->matrix_op;
    return (op == GGML_HRX_MATRIX_OP_WMMA_GFX11 || op == GGML_HRX_MATRIX_OP_WMMA_GFX12) && dev->arch->wave32;
}

// Routes for each expert in 1/16.
static int64_t ggml_hrx_mul_mat_id_load(const ggml_tensor * node) {
    const ggml_tensor * ids = node->src[2];
    return 16 * ids->ne[0] * ids->ne[1] / node->src[0]->ne[2];
}

// The load from which the matrix-op kernels run.
static int64_t ggml_hrx_mul_mat_id_wmma_load(const ggml_backend_hrx_context * ctx, const ggml_tensor * node, bool k128) {
    const ggml_hrx_tune * t = ctx->device->tune;
    if (ggml_hrx_mul_mat_id_kquant(node->src[0]->type) || ggml_hrx_q5_wmma(ctx->device, node->src[0])) {
        return t->mul_mat_id_kq_wmma_load;
    }
    return k128 ? t->mul_mat_id_wmma128_load : t->mul_mat_id_wmma_load;
}

// The tiled kernel converts src1 to F16. The src1 precision request must allow this.
static bool ggml_hrx_mul_mat_id_use_wmma(const ggml_backend_hrx_context * ctx, const ggml_tensor * node) {
    const ggml_tensor * w   = node->src[0];
    if (ggml_hrx_q6_exact_large(node)) {
        return false;
    }
    const ggml_prec prec_src1 = ggml_prec_get_src(node, 1);
    if (prec_src1 != GGML_PREC_UNDEFINED && prec_src1 < GGML_PREC_F16) {
        return false;
    }
    const bool kq = ggml_hrx_mul_mat_id_kquant(w->type) || ggml_hrx_q5_wmma(ctx->device, w);
    if (w->type != GGML_TYPE_F16 && w->type != GGML_TYPE_Q8_0 && w->type != GGML_TYPE_NVFP4 && !kq) {
        return false;
    }
    const ggml_tensor * x = node->src[1];
    if (kq &&
        (x->ne[3] != 1 || x->ne[0] * x->ne[1] * x->ne[2] >= INT_MAX / 4 || ggml_hrx_mul_mat_id_load(node) < ggml_hrx_mul_mat_id_wmma_load(ctx, node, true))) {
        return false;
    }
    return ggml_hrx_mul_mat_id_wmma_arch(ctx->device) && w->ne[0] % 32 == 0 &&
           ggml_hrx_mul_mat_id_load(node) >= ggml_hrx_mul_mat_id_wmma_load(ctx, node, false);
}

// Groups the routes by expert into records of tile routes (kernels/matmul/mul_mat_id_routes.loom).
// A bucket of p routes has ceil(p / tile) records, and only buckets with routes have records.
// The table is at the start of the scratch. extra: scratch bytes after the table, from table_bytes on.
static const ggml_tensor * ggml_hrx_mul_mat_id_routes(ggml_backend_hrx_context * ctx, const ggml_tensor * node, int64_t tile, int64_t * records,
                                                      size_t extra = 0, size_t * table_bytes = nullptr) {
    const ggml_tensor * w   = node->src[0];
    const ggml_tensor * ids = node->src[2];
    const int64_t n_routes = ids->ne[0] * ids->ne[1];
    const int64_t n_buckets = w->ne[2] + 1;
    *records = std::min(n_routes, n_routes / tile + std::min(n_buckets, n_routes));
    const int64_t table_words = 4 + *records * (tile + 2);
    const size_t  bytes       = GGML_PAD((size_t) table_words * sizeof(int32_t), 256);
    const ggml_tensor * table = ggml_hrx_scratch(ctx, bytes + extra);
    if (table == nullptr || table_words >= INT_MAX) {
        return nullptr;
    }
    if (table_bytes != nullptr) {
        *table_bytes = bytes;
    }

    ggml_hrx_kernel_desc desc;
    desc.file   = "matmul/mul_mat_id_routes.loom";
    desc.symbol = "ggml_mul_mat_id_routes";
    desc.libs   = { "matmul/lib/mm_id.loom" };
    // Qwen4 on gfx1151, pp4096: one thread per bucket cut route setup from 4.86 to 1.79 ms across 40 layers.
    const bool wide = tile == 128 && n_routes >= 4096 && std::strcmp(ctx->device->arch->name, "gfx1151") == 0;
    desc.config = { { "ggml.mul_mat_id.route_threads", wide ? "1024" : "256" } };
    ggml_hrx_kernel * kernel = ggml_hrx_get_kernel(ctx->device, desc);
    if (!ggml_hrx_dispatch(ctx, kernel, {},
            {
                n_routes, ids->ne[0], w->ne[2], tile, *records,
                (int64_t) (ids->nb[0] / 4), (int64_t) (ids->nb[1] / 4), (int64_t) (ggml_nbytes(ids) / 4),
            },
            { ids, table })) {
        return nullptr;
    }
    return table;
}

// The 128-route kernel reads an f16 copy of src1 and takes NVFP4 and Q8_0 weights with K a multiple of 64.
static bool ggml_hrx_mul_mat_id_use_wmma128(const ggml_backend_hrx_context * ctx, const ggml_tensor * node) {
    const ggml_tensor * w = node->src[0];
    const ggml_tensor * x = node->src[1];
    if (w->type != GGML_TYPE_NVFP4 && w->type != GGML_TYPE_Q8_0 && !ggml_hrx_mul_mat_id_kquant(w->type) &&
        !ggml_hrx_q5_wmma(ctx->device, w)) {
        return false;
    }
    const int64_t xh_halves = x->ne[0] * x->ne[1] * x->ne[2];
    return w->ne[0] % 64 == 0 && x->ne[3] == 1 && xh_halves < INT_MAX / 4 && ggml_hrx_mul_mat_id_use_wmma(ctx, node) &&
           ggml_hrx_mul_mat_id_load(node) >= ggml_hrx_mul_mat_id_wmma_load(ctx, node, true);
}

// Scratch layout of the 128-route kernel: the route table, then f16 rows of K halves (in halves from the scratch start).
struct ggml_hrx_mmid128_scratch {
    const ggml_tensor * scratch = nullptr;
    int64_t             records = 0;
    int64_t             xh_off  = 0;
};

// Groups the routes into records of 128 and copies src1 of node to f16 rows (token * ne11 + slot). extra: scratch halves
// after the f16 rows.
static bool ggml_hrx_mmid128_prepare(ggml_backend_hrx_context * ctx, const ggml_tensor * node, int64_t extra, ggml_hrx_mmid128_scratch & sc) {
    const ggml_tensor * x = node->src[1];
    const int64_t k      = x->ne[0];
    const int64_t x_rows = x->ne[1] * x->ne[2];
    size_t table_bytes = 0;
    sc.scratch = ggml_hrx_mul_mat_id_routes(ctx, node, 128, &sc.records, (size_t) (k * x_rows + extra) * sizeof(ggml_fp16_t), &table_bytes);
    if (sc.scratch == nullptr) {
        return false;
    }
    sc.xh_off = (int64_t) (table_bytes / sizeof(ggml_fp16_t));
    if (sc.xh_off + k * x_rows + extra >= INT_MAX) {
        return false;
    }
    if (node->src[0]->type == GGML_TYPE_Q5_K) {
        return ggml_hrx_mmid_x16_q8k(ctx, x, 0, (int64_t) (x->nb[1] / 4), (int64_t) (x->nb[2] / 4), (int64_t) (ggml_nbytes(x) / 4), x->ne[1],
                                     x_rows, k, sc.scratch, sc.xh_off);
    }
    ggml_hrx_kernel_desc cvt;
    cvt.file   = "matmul/mul_mat_id_wmma.loom";
    cvt.symbol = "ggml_mul_mat_id_x16";
    const int64_t n_items = k / 8 * x_rows;
    return ggml_hrx_dispatch(ctx, ggml_hrx_get_kernel(ctx->device, cvt), { n_items },
        {
            n_items, k / 8, x->ne[1], (int64_t) (x->nb[1] / 4), (int64_t) (x->nb[2] / 4), (int64_t) (ggml_nbytes(x) / 4),
            sc.xh_off, sc.xh_off + k * x_rows,
        },
        { x, sc.scratch });
}

// Activation of the GLU mode of ggml_mul_mat_id_wmma128: the expert scale (nullptr: none) and the SCALE parameters of the nodes.
// With up the gate and up rows are two weight tensors of equal shape (w is the gate tensor) and the activation is SwiGLU.
struct ggml_hrx_mmid128_glu {
    const ggml_tensor * es = nullptr;
    const ggml_tensor * up = nullptr;
    float               p[8] = {};
};

// The 128-route kernel. Its input is the f16 rows at xh_off of sc (ne11 rows for each token). Without glu it writes node, or
// with out_off >= 0 f32 rows (out_f16: f16 rows) of w->ne[1] values at out_off (in floats, or halves) in the scratch (route * w->ne[1]).
// With glu it writes the f16 activations of the n_ff = w->ne[1] / 2 outputs at out_off (in halves) in the scratch (route * n_ff),
// or with act_dst the f32 activations to act_dst.
// To the scratch it can multiply each value by es[expert] (es != nullptr) and then by the weight rw[slot, token] (rw != nullptr).
static bool ggml_hrx_mmid128_run(ggml_backend_hrx_context * ctx, const ggml_tensor * node, const ggml_tensor * w, int64_t ne11,
                                 const ggml_hrx_mmid128_scratch & sc, int64_t xh_off, const ggml_hrx_mmid128_glu * glu, int64_t out_off,
                                 const ggml_tensor * es = nullptr, const ggml_tensor * rw = nullptr, bool out_f16 = false,
                                 const ggml_tensor * act_dst = nullptr) {
    const ggml_tensor * ids = node->src[2];
    const int64_t n_ids  = ids->ne[0];
    const int64_t k      = w->ne[0];
    const int64_t xh_end = xh_off + k * ne11 * ids->ne[1];
    const bool    sep    = glu != nullptr && glu->up != nullptr;
    // Rows of the launch: the gate rows, then the up rows.
    const int64_t n_rows = sep ? 2 * w->ne[1] : w->ne[1];
    const int64_t n_ff   = sep ? w->ne[1] : w->ne[1] / 2;
    ggml_hrx_kernel_desc desc;
    desc.file   = "matmul/mul_mat_id_wmma.loom";
    desc.symbol = "ggml_mul_mat_id_wmma128";
    desc.libs   = { "motifs/common.loom", "motifs/float.loom", "motifs/q4_0.loom", "motifs/q8_0.loom", "motifs/nvfp4.loom",
                    "motifs/q4_k_moe.loom", "motifs/q6_k_moe.loom", "motifs/wmma.loom", "matmul/lib/mm_core.loom", "matmul/lib/mm_wmma.loom",
                    "matmul/lib/mm_id_wmma.loom" };
    // f16 results through LDS with 16-byte stores: whole tiles and dst offsets of 8 halves. gfx1151, Inkling 2 Mini, 4096 tokens
    // (model graph, device timestamps): down 6.95 -> 6.37 ms, gate/up 12.11 -> 11.90 ms per call.
    const bool epi_lds = out_off >= 0 && out_off % 8 == 0 &&
                         (glu != nullptr ? n_ff % 64 == 0 : out_f16 && w->ne[1] % 128 == 0);
    desc.config = { { "ggml.mul_mat_id.weight_type", std::to_string(ggml_hrx_mul_mat_id_weight_type(w->type)) },
                    { "ggml.mul_mat_id.glu", glu == nullptr ? "0" : sep ? "2" : "1" },
                    { "ggml.mul_mat_id.d_f16", out_f16 ? "1" : "0" },
                    { "ggml.mul_mat_id.epi_lds", epi_lds ? "1" : "0" },
                    { "ggml.mul_mat_id.act_f32", act_dst != nullptr && glu != nullptr ? "1" : "0" } };
    std::vector<int64_t> scalars = {
        k, n_rows, w->ne[2], n_ids, ne11, sc.records,
        (int64_t) (w->nb[1] / 2), (int64_t) (w->nb[2] / 2), (int64_t) (ggml_nbytes(w) / 2),
        xh_off, xh_end,
    };
    if (glu != nullptr) {
        if (act_dst != nullptr) {
            scalars.insert(scalars.end(), { 0, (int64_t) (act_dst->nb[1] / 4), (int64_t) (act_dst->nb[2] / 4), (int64_t) (ggml_nbytes(act_dst) / 4) });
        } else {
            scalars.insert(scalars.end(), { out_off, n_ff, n_ids * n_ff, out_off + n_ids * ids->ne[1] * n_ff });
        }
        scalars.insert(scalars.end(), { n_ff, glu->es != nullptr ? 1 : 0, 0, 0, 0, 1 });
        for (float v : glu->p) {
            uint32_t bits;
            std::memcpy(&bits, &v, sizeof(bits));
            scalars.push_back((int64_t) bits);
        }
        return ggml_hrx_dispatch(ctx, ggml_hrx_get_kernel(ctx->device, desc), { n_rows, sc.records }, scalars,
                                 { w, sc.scratch, act_dst != nullptr ? act_dst : sc.scratch, glu->es != nullptr ? glu->es : w, w, sep ? glu->up : w });
    }
    if (out_off >= 0) {
        scalars.insert(scalars.end(), { out_off, w->ne[1], n_ids * w->ne[1], out_off + n_ids * ids->ne[1] * w->ne[1], 1, es != nullptr ? 1 : 0 });
    } else {
        scalars.insert(scalars.end(), { 0, (int64_t) (node->nb[1] / 4), (int64_t) (node->nb[2] / 4), (int64_t) (ggml_nbytes(node) / 4), 1, 0 });
    }
    if (rw != nullptr) {
        scalars.insert(scalars.end(), { 1, (int64_t) (rw->nb[1] / 4), (int64_t) (rw->nb[2] / 4), (int64_t) (ggml_nbytes(rw) / 4) });
    } else {
        scalars.insert(scalars.end(), { 0, 0, 0, 1 });
    }
    scalars.insert(scalars.end(), 8, 0);
    return ggml_hrx_dispatch(ctx, ggml_hrx_get_kernel(ctx->device, desc), { w->ne[1], sc.records }, scalars,
                             { w, sc.scratch, out_off >= 0 ? sc.scratch : node, es != nullptr ? es : w, rw != nullptr ? rw : w, w });
}

static bool ggml_hrx_q5_route_pair_match(ggml_backend_hrx_context * ctx, const ggml_tensor * w, const ggml_tensor * x,
                                        const ggml_tensor * ids, const ggml_tensor * dst) {
    static const char * mode = std::getenv("GGML_HRX_Q5_ROUTE_PAIR");
    const bool two = ids->ne[1] == 2 && mode && (std::strcmp(mode, "1") == 0 || (w->ne[0] == 512 && std::strcmp(mode, "down") == 0));
    const bool four = ids->ne[1] == 4 && mode && (std::strcmp(mode, "4") == 0 || (w->ne[0] == 512 && std::strcmp(mode, "down4") == 0));
    return (two || four) &&
           std::strcmp(ctx->device->arch->name, "gfx1151") == 0 &&
           ids->ne[0] == 8 && ids->ne[2] == 1 && ids->ne[3] == 1 &&
           x->ne[2] == ids->ne[1] && x->ne[3] == 1 && w->ne[2] >= 1 && w->ne[2] <= 1024 &&
           dst->ne[0] == w->ne[1] && dst->ne[1] == 8 && dst->ne[2] == ids->ne[1] && dst->ne[3] == 1 &&
           ggml_is_contiguous(dst) && !ggml_hrx_overlap(dst, w);
}

static bool ggml_hrx_q5_route_pair(ggml_backend_hrx_context * ctx, const ggml_tensor * w, const ggml_tensor * u,
                                  const ggml_tensor * x, const ggml_tensor * ids, const ggml_tensor * dst) {
    constexpr int64_t route_bytes = 512; // 32 records of three i32 values, padded to 256 bytes
    const int64_t n_routes = 8 * ids->ne[1];
    const int64_t n_k = w->ne[0] / 256;
    const int64_t blocks = n_k * x->ne[1] * ids->ne[1];
    const ggml_tensor * scratch = ggml_hrx_scratch(ctx, route_bytes + blocks * 292);
    if (scratch == nullptr) {
        return false;
    }

    ggml_hrx_kernel_desc desc;
    desc.file = "matmul/mul_mat_id_q5_exact.loom";
    desc.libs = { "matmul/lib/mm_id.loom", "motifs/q4_k_moe.loom" };
    desc.config = { { "ggml.mul_mat_id.pair_routes", std::to_string(n_routes) } };
    desc.symbol = "ggml_q5_exact_pair_routes";
    auto * routes = ggml_hrx_get_kernel(ctx->device, desc);
    desc.symbol = "ggml_q5_exact_quantize";
    auto * quant = ggml_hrx_get_kernel(ctx->device, desc);
    desc.symbol = u == nullptr ? "ggml_q5_exact_pair_down" : "ggml_q5_exact_pair_gate_up";
    desc.libs.push_back("matmul/lib/mm_id_q6_exact.loom");
    if (u != nullptr) {
        desc.libs.push_back("elementwise/swiglu_f32.loom");
    }
    auto * consume = ggml_hrx_get_kernel(ctx->device, desc);
    if (routes == nullptr || quant == nullptr || consume == nullptr) {
        return false;
    }

    const auto * prev = ctx->dispatch_writes;
    const std::vector<const ggml_tensor *> writes = { dst };
    const std::vector<const ggml_tensor *> buffers = u == nullptr
        ? std::vector<const ggml_tensor *>{ w, scratch, dst }
        : std::vector<const ggml_tensor *>{ w, u, scratch, dst };
    ctx->dispatch_writes = &writes;
    const bool ok =
        ggml_hrx_dispatch(ctx, routes, {},
            { w->ne[2], (int64_t) (ids->nb[0] / 4), (int64_t) (ids->nb[1] / 4), (int64_t) (ggml_nbytes(ids) / 4) }, { ids, scratch }) &&
        ggml_hrx_dispatch(ctx, quant, { blocks },
            { blocks, n_k, x->ne[1], (int64_t) (x->nb[1] / 4), (int64_t) (x->nb[2] / 4), route_bytes / 4 }, { x, scratch }) &&
        ggml_hrx_dispatch(ctx, consume, { w->ne[1] },
            { (int64_t) (w->nb[1] / 4), (int64_t) (w->nb[2] / 4), ggml_hrx_q5_exact_tiled_min() }, buffers);
    ctx->dispatch_writes = prev;
    return ok;
}

static bool ggml_hrx_mul_mat_id_cpu_exact(ggml_backend_hrx_context * ctx, const ggml_tensor * node) {
    const ggml_tensor * w = node->src[0];
    const ggml_tensor * x = node->src[1];
    const ggml_tensor * ids = node->src[2];
    if (w->type == GGML_TYPE_Q5_K && w->ne[0] == 512 && w->ne[1] == 2048 && x->ne[1] == 8 &&
        ggml_hrx_q5_route_pair_match(ctx, w, x, ids, node)) {
        return ggml_hrx_q5_route_pair(ctx, w, nullptr, x, ids, node);
    }

    const int64_t n_k = w->ne[0] / 256;
    const int64_t n_ids = ids->ne[0];
    const int64_t n_routes = n_ids * ids->ne[1];
    const int64_t n_as = w->ne[2];
    const int64_t q_blocks = n_k * x->ne[1] * x->ne[2];
    const int tiled_min = ggml_hrx_q5_exact_tiled_min();
    const char * mode = std::getenv("GGML_HRX_Q5_ROUTE32");
    const bool wide = w->type == GGML_TYPE_Q5_K && std::strcmp(ctx->device->arch->name, "gfx1151") == 0 &&
                      mode != nullptr && std::strcmp(mode, "1") == 0;
    const int64_t route_tile = wide ? 32 : GGML_HRX_Q5_ROUTE_TILE;
    const bool grouped = ggml_hrx_q5_exact_grouped(n_routes, n_as);
    int64_t records = 0;
    size_t hist_off = 0;
    const size_t hist_bytes = GGML_PAD((size_t) n_as * sizeof(int32_t), 256);
    const size_t payload = hist_bytes + (size_t) q_blocks * 292;
    const ggml_tensor * scratch = grouped ?
        ggml_hrx_mul_mat_id_routes(ctx, node, route_tile, &records, payload, &hist_off) :
        ggml_hrx_scratch(ctx, payload);
    const size_t q_off = hist_off + hist_bytes;
    if (scratch == nullptr) {
        return false;
    }

    ggml_hrx_kernel_desc desc;
    desc.file = "matmul/mul_mat_id_q5_exact.loom";
    desc.libs = { "matmul/lib/mm_id.loom", "motifs/q4_k_moe.loom" };
    const int64_t i_s0 = ids->nb[0] / 4;
    const int64_t i_s1 = ids->nb[1] / 4;
    const int64_t i_span = ggml_nbytes(ids) / 4;
    desc.symbol = "ggml_q5_exact_histogram";
    if (!ggml_hrx_dispatch(ctx, ggml_hrx_get_kernel(ctx->device, desc), {},
            { n_routes, n_ids, n_as, i_s0, i_s1, i_span, (int64_t) (hist_off / 4) }, { ids, scratch })) {
        return false;
    }
    desc.symbol = "ggml_q5_exact_quantize";
    if (!ggml_hrx_dispatch(ctx, ggml_hrx_get_kernel(ctx->device, desc), { q_blocks },
            { q_blocks, n_k, x->ne[1], (int64_t) (x->nb[1] / 4), (int64_t) (x->nb[2] / 4), (int64_t) (q_off / 4) },
            { x, scratch })) {
        return false;
    }
    desc.config = { { "ggml.mul_mat_id.cpu_exact_q6", w->type == GGML_TYPE_Q6_K ? "1" : "0" } };
    desc.libs.push_back("matmul/lib/mm_id_q6_exact.loom");
    if (grouped) {
        const std::vector<int64_t> args = {
            w->ne[1], n_k, n_as, n_ids, x->ne[1], records, n_routes, (int64_t) (w->nb[1] / 4), (int64_t) (w->nb[2] / 4),
            (int64_t) (node->nb[1] / 4), (int64_t) (node->nb[2] / 4), (int64_t) (hist_off / 4), (int64_t) (q_off / 4), tiled_min,
        };
        desc.symbol = "ggml_mmid_cpu_exact_sparse";
        desc.config.push_back({ "ggml.mul_mat_id.q5_route32", wide ? "1" : "0" });
        auto sparse_args = args;
        sparse_args.insert(sparse_args.end(), { i_s0, i_s1, i_span });
        if (!ggml_hrx_dispatch(ctx, ggml_hrx_get_kernel(ctx->device, desc), { w->ne[1], records },
                sparse_args, { w, ids, scratch, node })) {
            return false;
        }
        desc.file = "matmul/mul_mat_id_q5_exact_tiled.loom";
        const char * act_lds = std::getenv("GGML_HRX_Q5_ACT_LDS");
        const bool act_stage = wide && act_lds != nullptr && std::strcmp(act_lds, "1") == 0;
        desc.config.push_back({ "ggml.mul_mat_id.q5_act_lds", act_stage ? "1" : "0" });
        desc.symbol = "ggml_mmid_cpu_exact_tiled";
        return ggml_hrx_dispatch(ctx, ggml_hrx_get_kernel(ctx->device, desc), { w->ne[1], records }, args, { w, scratch, node });
    }
    desc.symbol = "ggml_q5_exact_mmid";
    return ggml_hrx_dispatch(ctx, ggml_hrx_get_kernel(ctx->device, desc), { w->ne[1], n_routes },
        { w->ne[1], n_k, n_as, n_ids, x->ne[1], (int64_t) (w->nb[1] / 4), (int64_t) (w->nb[2] / 4),
            i_s0, i_s1, i_span, (int64_t) (node->nb[1] / 4), (int64_t) (node->nb[2] / 4), (int64_t) (q_off / 4), tiled_min },
        { w, ids, scratch, node });
}

bool ggml_hrx_op_mul_mat_id(ggml_backend_hrx_context * ctx, const ggml_tensor * node) {
    if ((node->src[0]->type == GGML_TYPE_Q5_K && !(node->src[0]->ne[2] < 1024 && ggml_hrx_mul_mat_id_use_wmma128(ctx, node))) ||
        (strcmp(ctx->device->arch->name, "gfx1151") == 0 && ggml_hrx_q6_exact_large(node))) {
        return ggml_hrx_mul_mat_id_cpu_exact(ctx, node);
    }

    const ggml_tensor * w   = node->src[0];
    const ggml_tensor * x   = node->src[1];
    const ggml_tensor * ids = node->src[2];

    const int64_t n_ids    = ids->ne[0];
    const int64_t n_routes = n_ids * ids->ne[1];
    const std::string wtype = std::to_string(ggml_hrx_mul_mat_id_weight_type(w->type));
    // The routes kernel takes at most 1023 experts.
    const bool grouped = w->ne[2] < 1024;

    if (grouped && ggml_hrx_mul_mat_id_use_wmma(ctx, node)) {

        if (ggml_hrx_mul_mat_id_use_wmma128(ctx, node)) {
            ggml_hrx_mmid128_scratch sc;
            return ggml_hrx_mmid128_prepare(ctx, node, 0, sc) && ggml_hrx_mmid128_run(ctx, node, w, x->ne[1], sc, sc.xh_off, nullptr, -1);
        }
        int64_t records = 0;
        const ggml_tensor * table = ggml_hrx_mul_mat_id_routes(ctx, node, 64, &records);
        if (table == nullptr) {
            return false;
        }
        ggml_hrx_kernel_desc desc;
        desc.file   = "matmul/mul_mat_id_wmma.loom";
        desc.symbol = "ggml_mul_mat_id_wmma";
        desc.libs   = { "motifs/common.loom", "motifs/float.loom", "motifs/q4_0.loom", "motifs/q8_0.loom", "motifs/nvfp4.loom",
                        "motifs/wmma.loom", "matmul/lib/mm_core.loom", "matmul/lib/mm_wmma.loom" };
        desc.config = { { "ggml.mul_mat_id.weight_type", wtype } };
        ggml_hrx_kernel * kernel = ggml_hrx_get_kernel(ctx->device, desc);
        return ggml_hrx_dispatch(ctx, kernel, { w->ne[1], records },
            {
                w->ne[0], w->ne[1], w->ne[2], n_ids, x->ne[1], records,
                (int64_t) (w->nb[1] / 2), (int64_t) (w->nb[2] / 2), (int64_t) (ggml_nbytes(w) / 2),
                (int64_t) (x->nb[1] / 4), (int64_t) (x->nb[2] / 4), (int64_t) (ggml_nbytes(x) / 4),
                (int64_t) (node->nb[1] / 4), (int64_t) (node->nb[2] / 4), (int64_t) (ggml_nbytes(node) / 4),
            },
            { w, x, table, node });
    }

    // The K-quants below the 128-route kernel: GEMVs that quantize the input to 8 bits (kernels/matmul/mul_mat_id_q8.loom).
    if (ggml_hrx_mul_mat_id_kquant(w->type)) {
        ggml_hrx_kernel_desc vd;
        vd.file    = "matmul/mul_mat_id_q8.loom";
        const char * bucket = ggml_hrx_mul_mat_id_bucket(w, ids, false);
        vd.symbol  = bucket != nullptr ? bucket : w->type == GGML_TYPE_Q4_K ? "ggml_mul_mat_id_vq4" : "ggml_mul_mat_id_vq6";
        vd.libs    = { "motifs/q4_k_moe.loom", "motifs/q6_k_moe.loom", "matmul/lib/mm_id.loom" };
        vd.config  = { { "ggml.mul_mat_id.weight_type", wtype } };
        std::vector<int64_t> scalars = {
            w->ne[0], w->ne[1], w->ne[2], n_ids, x->ne[1],
            (int64_t) w->nb[1], (int64_t) w->nb[2],
            (int64_t) (x->nb[1] / 4), (int64_t) (x->nb[2] / 4), (int64_t) (ggml_nbytes(x) / 4),
            (int64_t) (ids->nb[0] / 4), (int64_t) (ids->nb[1] / 4), (int64_t) (ggml_nbytes(ids) / 4),
            (int64_t) (node->nb[1] / 4), (int64_t) (node->nb[2] / 4), (int64_t) (ggml_nbytes(node) / 4),
        };
        if (bucket != nullptr) {
            vd.config.push_back({ "ggml.mmid.nreg", ggml_hrx_mul_mat_id_bucket_nreg(ids) });
            scalars.push_back(n_routes);
        }
        return ggml_hrx_dispatch(ctx, ggml_hrx_get_kernel(ctx->device, vd), { w->ne[1], n_routes }, scalars, { w, x, ids, node });
    }
    ggml_hrx_kernel_desc desc;
    desc.file   = "matmul/mul_mat_id.loom";
    desc.libs   = { "motifs/nvfp4.loom", "matmul/lib/mm_id.loom" };
    desc.config = { { "ggml.mul_mat_id.weight_type", wtype } };

    if (grouped && ggml_hrx_mul_mat_id_load(node) >= ctx->device->tune->mul_mat_id_rec_load) {
        int64_t records = 0;
        const ggml_tensor * table = ggml_hrx_mul_mat_id_routes(ctx, node, 8, &records);
        if (table == nullptr) {
            return false;
        }
        desc.symbol = "ggml_mul_mat_id_vec_rec";
        ggml_hrx_kernel * kernel = ggml_hrx_get_kernel(ctx->device, desc);
        return ggml_hrx_dispatch(ctx, kernel, { w->ne[1], records },
            {
                w->ne[0], w->ne[1], w->ne[2], n_ids, x->ne[1], records,
                (int64_t) w->nb[1], (int64_t) w->nb[2],
                (int64_t) (x->nb[1] / 4), (int64_t) (x->nb[2] / 4),
                (int64_t) (node->nb[1] / 4), (int64_t) (node->nb[2] / 4), (int64_t) (ggml_nbytes(node) / 4),
            },
            { w, x, table, node });
    }

    desc.symbol = "ggml_mul_mat_id_vec";
    ggml_hrx_kernel * kernel = ggml_hrx_get_kernel(ctx->device, desc);
    return ggml_hrx_dispatch(ctx, kernel, { w->ne[1], n_routes },
        {
            w->ne[0], w->ne[1], w->ne[2], n_ids, x->ne[1],
            (int64_t) w->nb[1], (int64_t) w->nb[2],
            (int64_t) (x->nb[1] / 4), (int64_t) (x->nb[2] / 4),
            (int64_t) (ids->nb[0] / 4), (int64_t) (ids->nb[1] / 4), (int64_t) (ggml_nbytes(ids) / 4),
            (int64_t) (node->nb[1] / 4), (int64_t) (node->nb[2] / 4), (int64_t) (ggml_nbytes(node) / 4),
        },
        { w, x, ids, node });
}

// Expert FFN with a merged gate/up projection and the SITU activation, as nodes:
//   gu = MUL_MAT_ID(w_gu, x, ids), sg = GET_ROWS(REPEAT(es), ids), gus = MUL(gu, sg), gate and up = views of gus,
//   act = MUL(MUL(SCALE(TANH(SCALE(gate))), SIGMOID(gate)), SCALE(TANH(SCALE(up)))), down = MUL_MAT_ID(w_down, act, ids).
// The expert scale (sg and the MUL) is optional. The routes are grouped once. gu and act are not stored: the gate/up kernel
// writes the f16 activations (the values the down kernel rounds act to) to the scratch. The range ends at down, or with the
// combine after it at the last ADD:
//   sd = GET_ROWS(REPEAT(es_down), ids) (optional), wd = MUL(MUL(down, sd), weights), out = ADD(...ADD(ADD(v0, v1), v2)..., vn)
// with v_k the view of slot k of wd. Then down goes to the scratch too. The REPEAT and GET_ROWS are absorbed when they come
// before gu.
struct ggml_hrx_moe_glu_match {
    const ggml_tensor *  gu      = nullptr; // the gate and up projection, or with up the gate projection
    const ggml_tensor *  up      = nullptr; // the separate up projection of a SwiGLU block
    const ggml_tensor *  act     = nullptr; // the SwiGLU activation
    const ggml_tensor *  down    = nullptr;
    ggml_hrx_mmid128_glu glu;
    const ggml_tensor *  out     = nullptr; // last ADD of the combine, or nullptr
    const ggml_tensor *  weights = nullptr;
    const ggml_tensor *  es_down = nullptr;
    int                  last    = -1;
};

// The absorbed nodes are at most this many nodes before gu.
static constexpr int GGML_HRX_MOE_GLU_MAX_DIST = 64;
// Compute nodes from gu to down (the pattern has 14), and from down to the last ADD of the combine (n_used + 3).
static constexpr int GGML_HRX_MOE_GLU_MAX_NODES = 32;

// sg = GET_ROWS(REPEAT(es), ids) with es [1, n_as] and the repeat [1, n_as, T]. Returns es.
static const ggml_tensor * ggml_hrx_moe_glu_gathered_scale(const ggml_cgraph * g, const ggml_tensor * sg, const ggml_tensor * ids, int64_t n_as) {
    if (sg == nullptr || sg->op != GGML_OP_GET_ROWS || sg->src[1] != ids || sg->type != GGML_TYPE_F32 || sg->ne[0] != 1 ||
        sg->ne[1] != ids->ne[0] || sg->ne[2] != ids->ne[1] || !ggml_hrx_only_used_by(g, sg, 1)) {
        return nullptr;
    }
    const ggml_tensor * rep = sg->src[0];
    const ggml_tensor * es  = rep->src[0];
    if (rep->op != GGML_OP_REPEAT || rep->type != GGML_TYPE_F32 || rep->ne[0] != 1 || rep->ne[1] != n_as || rep->ne[2] != ids->ne[1] ||
        rep->ne[3] != 1 || es == nullptr || es->type != GGML_TYPE_F32 || ggml_nelements(es) != n_as || !ggml_is_contiguous(es) ||
        es->ne[0] != 1 || es->ne[1] != n_as || !ggml_hrx_only_used_by(g, rep, 1)) {
        return nullptr;
    }
    return es;
}

// The combine after down: fills mt.out, mt.weights, mt.es_down and adds its nodes to own. Returns the index of the last ADD.
static int ggml_hrx_moe_glu_combine(const ggml_cgraph * g, int d_idx, ggml_hrx_moe_glu_match & mt, std::vector<const ggml_tensor *> & own) {
    const ggml_tensor * down   = mt.down;
    const ggml_tensor * ids    = down->src[2];
    const int64_t       n_used = ids->ne[0];
    const int64_t       n_as   = down->src[0]->ne[2];
    if (n_used < 2 || n_used > 64 || down->ne[0] % 4 != 0 || down->ne[3] != 1) {
        return -1;
    }
    int k = d_idx;
    auto next = [&]() -> const ggml_tensor * {
        k = ggml_hrx_next_node(g, k);
        return k >= 0 && k - d_idx < 4 * GGML_HRX_MOE_GLU_MAX_NODES ? g->nodes[k] : nullptr;
    };
    std::vector<const ggml_tensor *> nodes;
    const ggml_tensor * x  = down;
    const ggml_tensor * es = nullptr;
    const ggml_tensor * wd = nullptr;
    // MUL(down, sd) and MUL(., weights), with the REPEAT and GET_ROWS of sd in between or before.
    while (wd == nullptr) {
        const ggml_tensor * n = next();
        if (n == nullptr) {
            return -1;
        }
        if (n->op != GGML_OP_MUL || n->src[0] != x || n->type != GGML_TYPE_F32 || !ggml_are_same_shape(n, down)) {
            continue;
        }
        const ggml_tensor * es_n = x == down ? ggml_hrx_moe_glu_gathered_scale(g, n->src[1], ids, n_as) : nullptr;
        if (es_n != nullptr) {
            if (!ggml_hrx_only_used_by(g, down, 1)) {
                return -1;
            }
            es = es_n;
            x  = n;
            nodes.insert(nodes.end(), { n, n->src[1], n->src[1]->src[0] });
            continue;
        }
        const ggml_tensor * w = n->src[1];
        if (w->type != GGML_TYPE_F32 || w->ne[0] != 1 || w->ne[1] != n_used || w->ne[2] != down->ne[2] || w->ne[3] != 1 ||
            !ggml_hrx_only_used_by(g, x, 1) || ggml_nbytes(w) > INT_MAX) {
            return -1;
        }
        mt.weights = w;
        wd         = n;
        nodes.push_back(n);
    }
    if (!ggml_hrx_only_used_by(g, wd, (int) n_used)) {
        return -1;
    }
    // ADD(v0, v1), then ADD(prev, v_k).
    auto slot_view = [&](const ggml_tensor * v, int64_t slot) {
        return v != nullptr && v->op == GGML_OP_VIEW && v->src[0] == wd && v->view_src == wd && v->view_offs == (size_t) slot * wd->nb[1] &&
               v->ne[0] == down->ne[0] && v->ne[1] == down->ne[2] && v->ne[2] == 1 && v->ne[3] == 1 && v->nb[0] == sizeof(float) &&
               v->nb[1] == wd->nb[2] && ggml_hrx_only_used_by(g, v, 1);
    };
    const ggml_tensor * sum = nullptr;
    for (int64_t slot = 1; slot < n_used; ++slot) {
        const ggml_tensor * n = next();
        if (n == nullptr || n->op != GGML_OP_ADD || n->type != GGML_TYPE_F32 || !slot_view(n->src[1], slot) ||
            (slot == 1 ? !slot_view(n->src[0], 0) : n->src[0] != sum) || (sum != nullptr && !ggml_hrx_only_used_by(g, sum, 1))) {
            return -1;
        }
        nodes.push_back(n);
        sum = n;
    }
    if (sum->ne[0] != down->ne[0] || sum->ne[1] != down->ne[2] || sum->ne[2] != 1 || sum->ne[3] != 1 || sum->nb[0] != sizeof(float) ||
        ggml_nbytes(sum) > INT_MAX) {
        return -1;
    }
    own.insert(own.end(), nodes.begin(), nodes.end());
    mt.out     = sum;
    mt.es_down = es;
    return k;
}

static bool ggml_hrx_moe_glu_unary(const ggml_tensor * t, ggml_unary_op op, const ggml_tensor * src) {
    return t != nullptr && t->op == GGML_OP_UNARY && ggml_get_unary_op(t) == op && t->src[0] == src && t->type == GGML_TYPE_F32;
}

static bool ggml_hrx_moe_glu_scale(const ggml_tensor * t, const ggml_tensor * src, float * p) {
    if (t == nullptr || t->op != GGML_OP_SCALE || t->src[0] != src || t->type != GGML_TYPE_F32) {
        return false;
    }
    p[0] = ggml_get_op_params_f32(t, 0);
    p[1] = ggml_get_op_params_f32(t, 1);
    return true;
}

// A view of gus with the shape of the gate or up half.
static bool ggml_hrx_moe_glu_half(const ggml_tensor * v, const ggml_tensor * gus, int64_t n_ff, size_t offs) {
    return v != nullptr && v->op == GGML_OP_VIEW && v->src[0] == gus && v->view_src == gus && v->view_offs == offs &&
           v->ne[0] == n_ff && v->ne[1] == gus->ne[1] && v->ne[2] == gus->ne[2] && v->ne[3] == 1 && v->nb[0] == gus->nb[0] &&
           v->nb[1] == gus->nb[1] && v->nb[2] == gus->nb[2];
}

static bool ggml_hrx_moe_glu_match_at(ggml_backend_hrx_context * ctx, const ggml_cgraph * g, int i, std::vector<int> & absorbed, ggml_hrx_moe_glu_match & mt) {
    const ggml_tensor * gu = g->nodes[i];
    if (gu->op != GGML_OP_MUL_MAT_ID || gu->type != GGML_TYPE_F32 || (gu->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || gu->ne[0] % 128 != 0 ||
        gu->ne[3] != 1 || !ggml_is_contiguous(gu) || ggml_hrx_mul_mat_id_weight_type(gu->src[0]->type) < 0 ||
        !ggml_hrx_supports_mul_mat_id(ctx->device, gu) || !ggml_hrx_mul_mat_id_use_wmma128(ctx, gu)) {
        return false;
    }
    const ggml_tensor * ids  = gu->src[2];
    const int64_t       n_ff = gu->ne[0] / 2;

    // down: the next MUL_MAT_ID with the same ids.
    int last = -1;
    for (int k = i, n = 0; n < GGML_HRX_MOE_GLU_MAX_NODES; ++n) {
        k = ggml_hrx_next_node(g, k);
        if (k < 0) {
            return false;
        }
        if (g->nodes[k]->op == GGML_OP_MUL_MAT_ID) {
            last = g->nodes[k]->src[2] == ids ? k : -1;
            break;
        }
    }
    if (last < 0) {
        return false;
    }
    const ggml_tensor * down = g->nodes[last];
    const ggml_tensor * act  = down->src[1];
    if (down->type != GGML_TYPE_F32 || down->src[0]->ne[0] != n_ff || down->src[0]->ne[2] != gu->src[0]->ne[2] ||
        !ggml_hrx_supports_mul_mat_id(ctx->device, down) || !ggml_hrx_mul_mat_id_use_wmma128(ctx, down)) {
        return false;
    }

    // act = MUL(MUL(g3, SIGMOID(gate)), u3)
    const ggml_tensor * a  = act->src[0];
    const ggml_tensor * u3 = act->src[1];
    if (act->op != GGML_OP_MUL || act->type != GGML_TYPE_F32 || a == nullptr || u3 == nullptr || a->op != GGML_OP_MUL ||
        a->type != GGML_TYPE_F32 || act->ne[0] != n_ff || act->ne[1] != gu->ne[1] || act->ne[2] != gu->ne[2] || act->ne[3] != 1) {
        return false;
    }
    const ggml_tensor * g3  = a->src[0];
    const ggml_tensor * sgm = a->src[1];
    float p[8];
    if (g3 == nullptr || sgm == nullptr || g3->op != GGML_OP_SCALE || u3->op != GGML_OP_SCALE) {
        return false;
    }
    const ggml_tensor * g2 = g3->src[0];
    const ggml_tensor * u2 = u3->src[0];
    if (g2 == nullptr || u2 == nullptr) {
        return false;
    }
    const ggml_tensor * g1 = g2->src[0];
    const ggml_tensor * u1 = u2->src[0];
    if (g1 == nullptr || u1 == nullptr || g1->src[0] == nullptr || u1->src[0] == nullptr) {
        return false;
    }
    const ggml_tensor * gate = g1->src[0];
    const ggml_tensor * up   = u1->src[0];
    const ggml_tensor * gus  = gate->src[0];
    if (gus == nullptr || !ggml_hrx_moe_glu_scale(g1, gate, p + 0) || !ggml_hrx_moe_glu_unary(g2, GGML_UNARY_OP_TANH, g1) ||
        !ggml_hrx_moe_glu_scale(g3, g2, p + 2) || !ggml_hrx_moe_glu_scale(u1, up, p + 4) ||
        !ggml_hrx_moe_glu_unary(u2, GGML_UNARY_OP_TANH, u1) || !ggml_hrx_moe_glu_scale(u3, u2, p + 6) ||
        sgm->op != GGML_OP_UNARY || ggml_get_unary_op(sgm) != GGML_UNARY_OP_SIGMOID || sgm->type != GGML_TYPE_F32 ||
        !ggml_hrx_moe_glu_half(gate, gus, n_ff, 0) || !ggml_hrx_moe_glu_half(sgm->src[0], gus, n_ff, 0) ||
        !ggml_hrx_moe_glu_half(up, gus, n_ff, (size_t) n_ff * sizeof(float))) {
        return false;
    }

    // Without the expert scale the views are of gu. Else gus = MUL(gu, GET_ROWS(REPEAT(es), ids)) with es [1, n_expert] and
    // the repeat [1, n_expert, T].
    const bool          scaled = gus != gu;
    const ggml_tensor * sg  = scaled ? gus->src[1] : nullptr;
    const ggml_tensor * rep = nullptr;
    const ggml_tensor * es  = nullptr;
    if (scaled) {
        if (gus->op != GGML_OP_MUL || gus->type != GGML_TYPE_F32 || gus->src[0] != gu || !ggml_are_same_shape(gus, gu) ||
            !ggml_is_contiguous(gus) || sg == nullptr || sg->op != GGML_OP_GET_ROWS || sg->src[1] != ids || sg->type != GGML_TYPE_F32 ||
            sg->ne[0] != 1 || sg->ne[1] != gu->ne[1] || sg->ne[2] != gu->ne[2]) {
            return false;
        }
        rep = sg->src[0];
        es  = rep->src[0];
        const int64_t n_as = gu->src[0]->ne[2];
        if (rep->op != GGML_OP_REPEAT || rep->type != GGML_TYPE_F32 || rep->ne[0] != 1 || rep->ne[1] != n_as || rep->ne[2] != gu->ne[2] ||
            rep->ne[3] != 1 || es == nullptr || es->type != GGML_TYPE_F32 || ggml_nelements(es) != n_as || !ggml_is_contiguous(es) ||
            es->ne[0] != 1 || es->ne[1] != n_as || !ggml_hrx_only_used_by(g, rep, 1) || !ggml_hrx_only_used_by(g, sg, 1)) {
            return false;
        }
    }

    // Uses: views count as readers. gus has the gate, sigmoid gate and up views.
    const int n_gate_views = sgm->src[0] == gate ? 1 : 2;
    const int gate_uses    = sgm->src[0] == gate ? 2 : 1;
    if ((scaled && !ggml_hrx_only_used_by(g, gu, 1)) || !ggml_hrx_only_used_by(g, gus, n_gate_views + 1) ||
        !ggml_hrx_only_used_by(g, gate, gate_uses) || (n_gate_views == 2 && !ggml_hrx_only_used_by(g, sgm->src[0], 1)) ||
        !ggml_hrx_only_used_by(g, up, 1)) {
        return false;
    }
    const ggml_tensor * chain[] = { g1, g2, g3, sgm, a, u1, u2, u3, act };
    for (const ggml_tensor * t : chain) {
        if (!ggml_hrx_only_used_by(g, t, 1)) {
            return false;
        }
    }

    // Every node that runs in the range is a pattern node. The REPEAT and GET_ROWS can also come before gu.
    // Every node that runs in the range is a pattern node. The nodes of the gathered scales that are not in the range come
    // before gu. Without a match with the combine, the range ends at down.
    std::vector<const ggml_tensor *> own = { gu, rep, sg, gus, g1, g2, g3, sgm, a, u1, u2, u3, act, down };
    mt.down = down;
    std::vector<const ggml_tensor *> own_combine = own;
    const int combine_last = ggml_hrx_moe_glu_combine(g, last, mt, own_combine);
    auto range_ok = [&](const std::vector<const ggml_tensor *> & nodes, int end, std::vector<int> & before) {
        for (int k = i + 1; k < end; ++k) {
            const ggml_tensor * n = g->nodes[k];
            if (ggml_op_is_empty(n->op) || ggml_is_empty(n) || (n->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                continue;
            }
            bool found = false;
            for (const ggml_tensor * t : nodes) {
                found = found || t == n;
            }
            if (!found) {
                return false;
            }
        }
        for (const ggml_tensor * t : nodes) {
            if (t == nullptr || ggml_hrx_node_index(g, t, end, end - i + 1) >= 0) {
                continue;
            }
            const int k = ggml_hrx_node_index(g, t, i - 1, GGML_HRX_MOE_GLU_MAX_DIST);
            if (k < 0 || (t->op != GGML_OP_REPEAT && t->op != GGML_OP_GET_ROWS)) {
                return false;
            }
            before.push_back(k);
        }
        return true;
    };
    std::vector<int> before;
    if (combine_last > last && range_ok(own_combine, combine_last, before)) {
        last = combine_last;
    } else {
        mt.out     = nullptr;
        mt.weights = nullptr;
        mt.es_down = nullptr;
        before.clear();
        if (!range_ok(own, last, before)) {
            return false;
        }
    }
    absorbed.insert(absorbed.end(), before.begin(), before.end());

    mt.gu     = gu;
    mt.glu.es = es;
    std::memcpy(mt.glu.p, p, sizeof(p));
    mt.last   = last;
    return true;
}

// One of the projections of the SwiGLU block: a routed projection with no other reader, for the 128-route kernel (wmma) or for the
// 8-bit GEMV (Q4_K, one input row for each route group).
static bool ggml_hrx_moe_swiglu_projection(ggml_backend_hrx_context * ctx, const ggml_cgraph * g, const ggml_tensor * t, bool wmma) {
    if (t->op != GGML_OP_MUL_MAT_ID || t->type != GGML_TYPE_F32 || t->ne[3] != 1 || !ggml_is_contiguous(t) || !ggml_hrx_only_used_by(g, t, 1) ||
        ggml_hrx_mul_mat_id_weight_type(t->src[0]->type) < 0 || !ggml_hrx_supports_mul_mat_id(ctx->device, t)) {
        return false;
    }
    return wmma ? ggml_hrx_mul_mat_id_use_wmma128(ctx, t) :
                  t->src[0]->type == GGML_TYPE_Q4_K && t->src[1]->ne[3] == 1 && !ggml_hrx_mul_mat_id_use_wmma(ctx, t);
}

// The first three nodes of the SwiGLU block: gate = MUL_MAT_ID(w_gate, x, ids), up = MUL_MAT_ID(w_up, x, ids) (in either order) and
// act = SWIGLU(gate, up). Sets mt.gu (gate), mt.up, mt.act and returns the index of act, or -1.
static int ggml_hrx_moe_swiglu_head(ggml_backend_hrx_context * ctx, const ggml_cgraph * g, int i, bool wmma, ggml_hrx_moe_glu_match & mt) {
    const int j = ggml_hrx_next_node(g, i);
    const int k = j >= 0 ? ggml_hrx_next_node(g, j) : -1;
    if (k < 0) {
        return -1;
    }
    const ggml_tensor * a   = g->nodes[i];
    const ggml_tensor * b   = g->nodes[j];
    const ggml_tensor * act = g->nodes[k];
    if (!ggml_hrx_moe_swiglu_projection(ctx, g, a, wmma) || !ggml_hrx_moe_swiglu_projection(ctx, g, b, wmma) || act->op != GGML_OP_GLU ||
        ggml_get_glu_op(act) != GGML_GLU_OP_SWIGLU || ggml_get_op_params_i32(act, 1) != 0 || act->type != GGML_TYPE_F32 ||
        !ggml_hrx_only_used_by(g, act, 1)) {
        return -1;
    }
    const ggml_tensor * gate = act->src[0];
    const ggml_tensor * up   = act->src[1];
    if (!((gate == a && up == b) || (gate == b && up == a))) {
        return -1;
    }
    const ggml_tensor * wg   = gate->src[0];
    const ggml_tensor * wu   = up->src[0];
    const int64_t       n_ff = wg->ne[1];
    if (up->src[1] != gate->src[1] || up->src[2] != gate->src[2] || wu->type != wg->type || !ggml_are_same_shape(wu, wg) || wu->nb[1] != wg->nb[1] ||
        wu->nb[2] != wg->nb[2] || ggml_nbytes(wu) != ggml_nbytes(wg) || n_ff % 64 != 0 || gate->ne[0] != n_ff || up->ne[0] != n_ff ||
        act->ne[0] != n_ff || !ggml_is_contiguous(act)) {
        return -1;
    }
    mt.gu  = gate;
    mt.up  = up;
    mt.act = act;
    return k;
}

// Expert FFN with separate gate and up projections and SwiGLU, as nodes (build_moe_ffn):
//   gate, up, act as ggml_hrx_moe_swiglu_head, down = MUL_MAT_ID(w_down, act, ids), then the combine of ggml_hrx_moe_glu_combine.
// The range ends at down, or with the combine at the last ADD. The activations are not stored: the gate/up kernel writes the f16
// values that the down kernel rounds act to, as for the merged SITU block.
static bool ggml_hrx_moe_swiglu_match_at(ggml_backend_hrx_context * ctx, const ggml_cgraph * g, int i, ggml_hrx_moe_glu_match & mt) {
    const int k = ggml_hrx_moe_swiglu_head(ctx, g, i, true, mt);
    const int m = k >= 0 ? ggml_hrx_next_node(g, k) : -1;
    if (m < 0) {
        return false;
    }
    const ggml_tensor * a    = g->nodes[i];
    const ggml_tensor * b    = g->nodes[ggml_hrx_next_node(g, i)];
    const ggml_tensor * act  = mt.act;
    const ggml_tensor * down = g->nodes[m];
    const ggml_tensor * ids  = mt.gu->src[2];
    const int64_t       n_ff = mt.gu->ne[0];
    if (down->op != GGML_OP_MUL_MAT_ID || down->src[1] != act || down->src[2] != ids || down->type != GGML_TYPE_F32 ||
        down->src[0]->ne[0] != n_ff || down->src[0]->ne[2] != mt.gu->src[0]->ne[2] || !ggml_hrx_supports_mul_mat_id(ctx->device, down) ||
        !ggml_hrx_mul_mat_id_use_wmma128(ctx, down)) {
        return false;
    }

    mt.down = down;
    std::vector<const ggml_tensor *> nodes = { a, b, act, down };
    int last = m;
    const int combine_last = ggml_hrx_moe_glu_combine(g, m, mt, nodes);
    // Every node that runs in the range is a pattern node.
    auto range_ok = [&](int end) {
        for (int n = i + 1; n < end; ++n) {
            const ggml_tensor * t = g->nodes[n];
            if (ggml_op_is_empty(t->op) || ggml_is_empty(t) || (t->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                continue;
            }
            bool found = false;
            for (const ggml_tensor * p : nodes) {
                found = found || p == t;
            }
            if (!found) {
                return false;
            }
        }
        return true;
    };
    if (combine_last > m && range_ok(combine_last)) {
        last = combine_last;
    } else {
        mt.out     = nullptr;
        mt.weights = nullptr;
        mt.es_down = nullptr;
        if (!range_ok(m)) {
            return false;
        }
    }
    mt.last = last;
    return true;
}

// The first three nodes of the SwiGLU block with the 8-bit GEMV: one kernel for the gate and up projections and the activation.
static bool ggml_hrx_moe_swiglu_pair_match_at(ggml_backend_hrx_context * ctx, const ggml_cgraph * g, int i, ggml_hrx_moe_glu_match & mt) {
    const int k = ggml_hrx_moe_swiglu_head(ctx, g, i, false, mt);
    mt.last = k;
    return k >= 0;
}

static int ggml_hrx_fuse_q5_narrow_glu(ggml_backend_hrx_context * ctx, const ggml_cgraph * g, int i, std::vector<int> * absorbed) {
    static const char * mode = std::getenv("GGML_HRX_Q5_DECODE_GLU");
    if (mode == nullptr || std::strcmp(mode, "1") != 0 || std::strcmp(ctx->device->arch->name, "gfx1151") != 0 ||
        g->nodes[i]->op != GGML_OP_MUL_MAT_ID || g->nodes[i]->src[0]->type != GGML_TYPE_Q5_K) {
        return -1;
    }

    const int j = ggml_hrx_next_node(g, i);
    const int k = j >= 0 ? ggml_hrx_next_node(g, j) : -1;
    if (k < 0) {
        return -1;
    }
    const ggml_tensor * a = g->nodes[i];
    const ggml_tensor * b = g->nodes[j];
    const ggml_tensor * act = g->nodes[k];
    if (act->op != GGML_OP_GLU || ggml_get_glu_op(act) != GGML_GLU_OP_SWIGLU ||
        ggml_get_op_params_i32(act, 1) != 0 || act->type != GGML_TYPE_F32 || !ggml_is_contiguous(act) ||
        b->op != GGML_OP_MUL_MAT_ID || a->src[1] != b->src[1] || a->src[2] != b->src[2] ||
        !ggml_are_same_shape(a, act) || !ggml_are_same_shape(b, act) ||
        (a->flags & GGML_TENSOR_FLAG_OUTPUT) || (b->flags & GGML_TENSOR_FLAG_OUTPUT) ||
        !ggml_hrx_only_used_by(g, a, 1) || !ggml_hrx_only_used_by(g, b, 1)) {
        return -1;
    }
    const ggml_tensor * gate = act->src[0];
    const ggml_tensor * up = act->src[1];
    if (!((gate == a && up == b) || (gate == b && up == a))) {
        return -1;
    }
    const ggml_tensor * w = gate->src[0];
    const ggml_tensor * u = up->src[0];
    const ggml_tensor * x = gate->src[1];
    const ggml_tensor * ids = gate->src[2];
    if (u->type != GGML_TYPE_Q5_K || !ggml_are_same_shape(w, u) || !ggml_is_contiguous(w) || !ggml_is_contiguous(u) ||
        w->ne[0] != 2048 || w->ne[1] != 512 || w->ne[2] < 1 || w->ne[2] > 1024 || w->ne[3] != 1 ||
        ids->ne[0] != 8 || ids->ne[1] < 1 || ids->ne[1] > 4 || ids->ne[2] != 1 || ids->ne[3] != 1 ||
        x->ne[0] != 2048 || x->ne[1] != 1 || x->ne[2] != ids->ne[1] || x->ne[3] != 1 ||
        !ggml_hrx_supports_mul_mat_id(ctx->device, gate) || !ggml_hrx_supports_mul_mat_id(ctx->device, up) ||
        ggml_hrx_overlap(act, ids) || ggml_hrx_overlap(act, w) || ggml_hrx_overlap(act, u)) {
        return -1;
    }
    if (absorbed != nullptr) {
        return k;
    }

    if (ggml_hrx_q5_route_pair_match(ctx, w, x, ids, act)) {
        if (!ggml_hrx_q5_route_pair(ctx, w, u, x, ids, act)) {
            GGML_ABORT("%s: failed to run fused node %d (%s)", __func__, i, act->name);
        }
        return k;
    }

    const int64_t n_k = 8;
    const int64_t routes = ids->ne[0] * ids->ne[1];
    const int64_t blocks = n_k * ids->ne[1];
    const int64_t experts = w->ne[2];
    const int64_t i_s0 = ids->nb[0] / 4;
    const int64_t i_s1 = ids->nb[1] / 4;
    const int64_t i_span = ggml_nbytes(ids) / 4;
    const int64_t q_words = GGML_PAD(experts * sizeof(int32_t), 256) / 4;
    const ggml_tensor * scratch = ggml_hrx_scratch(ctx, q_words * 4 + blocks * 292);
    if (scratch == nullptr) {
        return -1;
    }

    ggml_hrx_kernel_desc desc;
    desc.file = "matmul/mul_mat_id_q5_exact.loom";
    desc.libs = { "matmul/lib/mm_id.loom", "motifs/q4_k_moe.loom" };
    desc.symbol = "ggml_q5_exact_histogram";
    auto * hist = ggml_hrx_get_kernel(ctx->device, desc);
    desc.symbol = "ggml_q5_exact_quantize";
    auto * quant = ggml_hrx_get_kernel(ctx->device, desc);
    desc.symbol = "ggml_q5_exact_gate_up_swiglu";
    desc.libs.push_back("elementwise/swiglu_f32.loom");
    desc.libs.push_back("matmul/lib/mm_id_q6_exact.loom");
    auto * glu = ggml_hrx_get_kernel(ctx->device, desc);
    if (hist == nullptr || quant == nullptr || glu == nullptr) {
        return -1;
    }

    const auto * prev = ctx->dispatch_writes;
    const std::vector<const ggml_tensor *> writes = { act };
    ctx->dispatch_writes = &writes;
    const bool ok =
        ggml_hrx_dispatch(ctx, hist, {}, { routes, ids->ne[0], experts, i_s0, i_s1, i_span, 0 }, { ids, scratch }) &&
        ggml_hrx_dispatch(ctx, quant, { blocks },
            { blocks, n_k, 1, (int64_t) (x->nb[1] / 4), (int64_t) (x->nb[2] / 4), q_words }, { x, scratch }) &&
        ggml_hrx_dispatch(ctx, glu, { w->ne[1], routes },
            { w->ne[1], n_k, experts, ids->ne[0], 1, (int64_t) (w->nb[1] / 4), (int64_t) (w->nb[2] / 4),
                i_s0, i_s1, i_span, (int64_t) (act->nb[1] / 4), (int64_t) (act->nb[2] / 4), q_words, ggml_hrx_q5_exact_tiled_min() },
            { w, u, ids, scratch, act });
    ctx->dispatch_writes = prev;
    if (!ok) {
        GGML_ABORT("%s: failed to run fused node %d (%s)", __func__, i, act->name);
    }
    return k;
}

static int ggml_hrx_fuse_q5_wide_glu(ggml_backend_hrx_context * ctx, const ggml_cgraph * g, int i, std::vector<int> * absorbed) {
    static const char * mode = std::getenv("GGML_HRX_Q5_WIDE_GLU");
    if (mode == nullptr || std::strcmp(mode, "1") != 0 || std::strcmp(ctx->device->arch->name, "gfx1151") != 0 ||
        g->nodes[i]->op != GGML_OP_MUL_MAT_ID || g->nodes[i]->src[0]->type != GGML_TYPE_Q5_K) {
        return -1;
    }

    const int j = ggml_hrx_next_node(g, i);
    const int k = j >= 0 ? ggml_hrx_next_node(g, j) : -1;
    if (k < 0) {
        return -1;
    }
    const ggml_tensor * a = g->nodes[i];
    const ggml_tensor * b = g->nodes[j];
    const ggml_tensor * act = g->nodes[k];
    if (act->op != GGML_OP_GLU || ggml_get_glu_op(act) != GGML_GLU_OP_SWIGLU ||
        ggml_get_op_params_i32(act, 1) != 0 || act->type != GGML_TYPE_F32 || !ggml_is_contiguous(act) ||
        b->op != GGML_OP_MUL_MAT_ID || a->src[1] != b->src[1] || a->src[2] != b->src[2] ||
        !ggml_are_same_shape(a, act) || !ggml_are_same_shape(b, act) ||
        (a->flags & GGML_TENSOR_FLAG_OUTPUT) || (b->flags & GGML_TENSOR_FLAG_OUTPUT) ||
        !ggml_hrx_only_used_by(g, a, 1) || !ggml_hrx_only_used_by(g, b, 1)) {
        return -1;
    }
    const ggml_tensor * gate = act->src[0];
    const ggml_tensor * up = act->src[1];
    if (!((gate == a && up == b) || (gate == b && up == a))) {
        return -1;
    }
    const ggml_tensor * w = gate->src[0];
    const ggml_tensor * u = up->src[0];
    const ggml_tensor * x = gate->src[1];
    const ggml_tensor * ids = gate->src[2];
    if (w->type != GGML_TYPE_Q5_K || u->type != GGML_TYPE_Q5_K || !ggml_are_same_shape(w, u) || !ggml_is_contiguous(w) || !ggml_is_contiguous(u) ||
        w->ne[0] != 2048 || w->ne[1] != 512 || w->ne[2] < 1 || w->ne[2] >= 1024 || w->ne[3] != 1 ||
        ids->ne[0] != 8 || ids->ne[1] < 128 || ids->ne[1] > 32768 || ids->ne[2] != 1 || ids->ne[3] != 1 ||
        x->ne[0] != 2048 || x->ne[1] != 1 || x->ne[2] != ids->ne[1] || x->ne[3] != 1 ||
        !ggml_hrx_supports_mul_mat_id(ctx->device, gate) || !ggml_hrx_supports_mul_mat_id(ctx->device, up) ||
        !ggml_hrx_q5_exact_grouped(ids->ne[0] * ids->ne[1], w->ne[2]) ||
        ggml_hrx_overlap(act, ids) || ggml_hrx_overlap(act, w) || ggml_hrx_overlap(act, u)) {
        return -1;
    }
    if (absorbed != nullptr) {
        return k;
    }

    const int64_t n_k = 8;
    const int64_t routes = ids->ne[0] * ids->ne[1];
    const int64_t blocks = n_k * ids->ne[1];
    const int64_t experts = w->ne[2];
    const int64_t i_s0 = ids->nb[0] / 4;
    const int64_t i_s1 = ids->nb[1] / 4;
    const int64_t i_span = ggml_nbytes(ids) / 4;
    const int tiled_min = ggml_hrx_q5_exact_tiled_min();
    const size_t hist_bytes = GGML_PAD(experts * sizeof(int32_t), 256);
    int64_t records = 0;
    size_t hist_off = 0;
    const ggml_tensor * scratch = ggml_hrx_mul_mat_id_routes(ctx, gate, 32, &records, hist_bytes + blocks * 292, &hist_off);
    if (scratch == nullptr) {
        return -1;
    }
    const int64_t q_words = (hist_off + hist_bytes) / 4;
    const std::vector<int64_t> args = {
        w->ne[1], n_k, experts, ids->ne[0], 1, records, routes,
        (int64_t) (w->nb[1] / 4), (int64_t) (w->nb[2] / 4),
        (int64_t) (act->nb[1] / 4), (int64_t) (act->nb[2] / 4), (int64_t) (hist_off / 4), q_words, tiled_min,
    };
    auto sparse_args = args;
    sparse_args.insert(sparse_args.end(), { i_s0, i_s1, i_span });
    ggml_hrx_kernel_desc desc;
    desc.file = "matmul/mul_mat_id_q5_exact.loom";
    desc.libs = { "matmul/lib/mm_id.loom", "motifs/q4_k_moe.loom" };
    desc.symbol = "ggml_q5_exact_histogram";
    auto * hist = ggml_hrx_get_kernel(ctx->device, desc);
    desc.symbol = "ggml_q5_exact_quantize";
    auto * quant = ggml_hrx_get_kernel(ctx->device, desc);
    desc.libs.push_back("elementwise/swiglu_f32.loom");
    desc.libs.push_back("matmul/lib/mm_id_q6_exact.loom");
    desc.config = { { "ggml.mul_mat_id.cpu_exact_q6", "0" }, { "ggml.mul_mat_id.q5_route32", "1" } };
    desc.symbol = "ggml_mmid_q5_wide_swiglu_sparse";
    auto * sparse = ggml_hrx_get_kernel(ctx->device, desc);
    desc.config.clear();
    desc.file = "matmul/mul_mat_id_q5_exact_wide_glu.loom";
    desc.symbol = "ggml_mmid_q5_wide_swiglu";
    auto * tiled = ggml_hrx_get_kernel(ctx->device, desc);
    if (hist == nullptr || quant == nullptr || sparse == nullptr || tiled == nullptr) {
        GGML_ABORT("%s: failed to compile fused node %d (%s)", __func__, i, act->name);
    }
    const auto * prev = ctx->dispatch_writes;
    const std::vector<const ggml_tensor *> writes = { act };
    ctx->dispatch_writes = &writes;
    const bool ok =
        ggml_hrx_dispatch(ctx, hist, {}, { routes, ids->ne[0], experts, i_s0, i_s1, i_span, (int64_t) (hist_off / 4) }, { ids, scratch }) &&
        ggml_hrx_dispatch(ctx, quant, { blocks },
            { blocks, n_k, 1, (int64_t) (x->nb[1] / 4), (int64_t) (x->nb[2] / 4), q_words }, { x, scratch }) &&
        ggml_hrx_dispatch(ctx, sparse, { w->ne[1], records }, sparse_args, { w, u, ids, scratch, act }) &&
        ggml_hrx_dispatch(ctx, tiled, { w->ne[1], records }, args, { w, u, scratch, act });
    ctx->dispatch_writes = prev;
    if (!ok) {
        GGML_ABORT("%s: failed to run fused node %d (%s)", __func__, i, act->name);
    }
    return k;
}

int ggml_hrx_fuse_moe_glu(ggml_backend_hrx_context * ctx, const ggml_cgraph * cgraph, int i, std::vector<int> * absorbed) {

    // With Q5_K on the 128-route kernel the whole block (gate, up, down, combine) takes the SwiGLU match.
    ggml_hrx_moe_glu_match q5_probe;
    if (!(ggml_hrx_q5_wmma(ctx->device, cgraph->nodes[i]->src[0]) &&
          ggml_hrx_moe_swiglu_match_at(ctx, cgraph, i, q5_probe))) {
        const int q5_wide = ggml_hrx_fuse_q5_wide_glu(ctx, cgraph, i, absorbed);
        if (q5_wide >= 0) {
            return q5_wide;
        }

        const int q5 = ggml_hrx_fuse_q5_narrow_glu(ctx, cgraph, i, absorbed);
        if (q5 >= 0) {
            return q5;
        }
    }

    std::vector<int>       own;
    ggml_hrx_moe_glu_match mt;
    bool                   head = false;
    if (!ggml_hrx_moe_glu_match_at(ctx, cgraph, i, own, mt)) {
        mt = ggml_hrx_moe_glu_match();
        own.clear();
        if (!ggml_hrx_moe_swiglu_match_at(ctx, cgraph, i, mt)) {
            mt = ggml_hrx_moe_glu_match();
            if (!ggml_hrx_moe_swiglu_pair_match_at(ctx, cgraph, i, mt)) {
                // A down that is not for the 128-route kernel (Q5_K): gate, up and SwiGLU in one launch to act, with GGML_HRX_MOE_GLU_HEAD=1.
                // gfx1151, Qwen4-35B-A3B layers 0-15, 4096 tokens (model graph, device timestamps, 2026-12-11): 4.9 ms against 6.5 ms.
                static const bool head_on = [] {
                    const char * v = std::getenv("GGML_HRX_MOE_GLU_HEAD");
                    return v != nullptr && std::strcmp(v, "1") == 0;
                }();
                mt   = ggml_hrx_moe_glu_match();
                head = head_on && (mt.last = ggml_hrx_moe_swiglu_head(ctx, cgraph, i, true, mt)) >= 0;
                if (!head) {
                    return -1;
                }
            }
        }
        mt.glu.up = mt.up->src[0];
    }
    if (absorbed != nullptr) {
        absorbed->insert(absorbed->end(), own.begin(), own.end());
        return mt.last;
    }
    if (head) {
        // The f32 activations: the same values as the unfused gate, up and SWIGLU nodes.
        const std::vector<const ggml_tensor *> head_writes = { mt.act };
        ctx->dispatch_writes = &head_writes;
        ggml_hrx_mmid128_scratch sc;
        const bool ok = ggml_hrx_mmid128_prepare(ctx, mt.gu, 0, sc) &&
                        ggml_hrx_mmid128_run(ctx, mt.gu, mt.gu->src[0], mt.gu->src[1]->ne[1], sc, sc.xh_off, &mt.glu, -1, nullptr, nullptr, false, mt.act);
        ctx->dispatch_writes = nullptr;
        if (!ok) {
            GGML_ABORT("%s: failed to run node %d (%s)", __func__, i, cgraph->nodes[i]->name);
        }
        return mt.last;
    }
    if (mt.down == nullptr) {
        // The pair: the 8-bit GEMV for the gate and up rows with the activation, written to act.
        const ggml_tensor * x   = mt.gu->src[1];
        const ggml_tensor * ids = mt.gu->src[2];
        const ggml_tensor * wg  = mt.gu->src[0];
        const std::vector<const ggml_tensor *> pair_writes = { mt.act };
        ctx->dispatch_writes = &pair_writes;
        ggml_hrx_kernel_desc vd;
        vd.file   = "matmul/mul_mat_id_q8.loom";
        const char * bucket = ggml_hrx_mul_mat_id_bucket(wg, ids, true);
        vd.symbol = bucket != nullptr ? bucket : "ggml_mul_mat_id_vq4_glu";
        vd.libs   = { "motifs/q4_k_moe.loom", "motifs/q6_k_moe.loom", "matmul/lib/mm_id.loom" };
        vd.config = { { "ggml.mul_mat_id.weight_type", "12" } };
        std::vector<int64_t> scalars = {
            wg->ne[0], wg->ne[1], wg->ne[2], ids->ne[0], x->ne[1],
            (int64_t) wg->nb[1], (int64_t) wg->nb[2],
            (int64_t) (x->nb[1] / 4), (int64_t) (x->nb[2] / 4), (int64_t) (ggml_nbytes(x) / 4),
            (int64_t) (ids->nb[0] / 4), (int64_t) (ids->nb[1] / 4), (int64_t) (ggml_nbytes(ids) / 4),
            (int64_t) (mt.act->nb[1] / 4), (int64_t) (mt.act->nb[2] / 4), (int64_t) (ggml_nbytes(mt.act) / 4),
        };
        if (bucket != nullptr) {
            vd.config.push_back({ "ggml.mmid.nreg", ggml_hrx_mul_mat_id_bucket_nreg(ids) });
            scalars.push_back(ids->ne[0] * ids->ne[1]);
        }
        const bool ok = ggml_hrx_dispatch(ctx, ggml_hrx_get_kernel(ctx->device, vd), { wg->ne[1], ids->ne[0] * ids->ne[1] }, scalars,
            { wg, x, ids, mt.act, mt.up->src[0] });
        ctx->dispatch_writes = nullptr;
        if (!ok) {
            GGML_ABORT("%s: failed to run node %d (%s)", __func__, i, cgraph->nodes[i]->name);
        }
        return mt.last;
    }
    const std::vector<const ggml_tensor *> writes = { mt.out != nullptr ? mt.out : mt.down };
    ctx->dispatch_writes = &writes;
    // Scratch after the route table (in halves): x as f16, the f16 activations, with the combine the f32 down rows.
    const ggml_tensor * ids     = mt.gu->src[2];
    const ggml_tensor * x       = mt.gu->src[1];
    const int64_t       n_ff    = mt.up != nullptr ? mt.gu->ne[0] : mt.gu->ne[0] / 2;
    const int64_t       n_ids   = ids->ne[0];
    const int64_t       n_embd  = mt.down->ne[0];
    const int64_t       x_len   = x->ne[0] * x->ne[1] * ids->ne[1];
    const int64_t       act_len = GGML_PAD(n_ff * n_ids * ids->ne[1], 128);
    // With the combine the down rows are f16, as the activations: each weighted route row is rounded to f16 before the sum, and
    // the combine reads half the bytes. gfx1151, Inkling 2 Mini, 4096 tokens (model graph, device timestamps): combine 903 us
    // against 1642 us, down 128-route kernel about -1 %.
    const int64_t       dn_len  = mt.out != nullptr ? n_embd * n_ids * ids->ne[1] : 0;
    ggml_hrx_mmid128_scratch sc;
    bool ok = ggml_hrx_mmid128_prepare(ctx, mt.gu, act_len + dn_len, sc) && sc.xh_off + x_len + act_len + dn_len < INT_MAX;
    const int64_t act_off = sc.xh_off + x_len;
    const int64_t dn_off  = act_off + act_len;
    // With the combine the down kernel applies the down expert scale and the routing weights.
    ok = ok && ggml_hrx_mmid128_run(ctx, mt.gu, mt.gu->src[0], x->ne[1], sc, sc.xh_off, &mt.glu, act_off) &&
         ggml_hrx_mmid128_run(ctx, mt.down, mt.down->src[0], n_ids, sc, act_off, nullptr, mt.out != nullptr ? dn_off : -1, mt.es_down, mt.weights,
                              mt.out != nullptr);
    if (ok && mt.out != nullptr) {
        ggml_hrx_kernel_desc desc;
        desc.file   = "matmul/mul_mat_id_wmma.loom";
        desc.symbol = "ggml_moe_combine";
        desc.config = { { "ggml.mul_mat_id.d_f16", "1" } };
        const int64_t n_items = n_embd / 4 * ids->ne[1];
        ok = ggml_hrx_dispatch(ctx, ggml_hrx_get_kernel(ctx->device, desc), { n_items },
            { n_items, n_embd / 4, n_ids, dn_off, dn_off + n_embd * n_ids * ids->ne[1], (int64_t) (mt.out->nb[1] / 4), (int64_t) (ggml_nbytes(mt.out) / 4) },
            { sc.scratch, mt.out });
    }
    if (!ok) {
        GGML_ABORT("%s: failed to run node %d (%s)", __func__, i, cgraph->nodes[i]->name);
    }
    ctx->dispatch_writes = nullptr;
    return mt.last;
}
