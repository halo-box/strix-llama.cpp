#include "ggml-hrx-ops.h"

#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>

// DSV4_HC_PRE, DSV4_HC_POST and DSV4_HC_COMB with 4 streams. kernels/fused/dsv4_hc.loom has the math.

static constexpr int64_t GGML_HRX_HC = 4;

static bool ggml_hrx_hc_type_ok(const ggml_tensor * t, bool allow_f16) {
    return t->type == GGML_TYPE_F32 || (allow_f16 && t->type == GGML_TYPE_F16);
}

// Element strides in the unit of the tensor type. Offsets and spans are 32-bit launch scalars.
static bool ggml_hrx_hc_strides(const ggml_tensor * t, int64_t s[GGML_MAX_DIMS]) {
    return ggml_hrx_elem_strides(t, s) && (int64_t) (ggml_nbytes(t) / ggml_type_size(t->type)) < INT_MAX - 4096;
}

static int64_t ggml_hrx_hc_span(const ggml_tensor * t) {
    return (int64_t) (ggml_nbytes(t) / ggml_type_size(t->type));
}

static int64_t ggml_hrx_hc_bits(float v) {
    uint32_t bits;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
}

static bool ggml_hrx_supports_hc_pre(const ggml_tensor * op) {
    const ggml_tensor * x = op->src[0];
    const ggml_tensor * w = op->src[1];
    const bool gated      = ggml_get_op_params_i32(op, 1) != 0;
    if (!ggml_hrx_hc_type_ok(x, gated) || !ggml_hrx_hc_type_ok(w, gated) || !ggml_hrx_hc_type_ok(op, gated) || x->ne[1] != GGML_HRX_HC ||
        x->ne[3] != 1 || ggml_nelements(op) == 0) {
        return false;
    }
    int64_t xs[GGML_MAX_DIMS];
    int64_t ws[GGML_MAX_DIMS];
    int64_t ds[GGML_MAX_DIMS];
    if (!ggml_hrx_hc_strides(x, xs) || !ggml_hrx_hc_strides(w, ws) || !ggml_hrx_hc_strides(op, ds) || xs[0] != 1 || ds[0] != 1) {
        return false;
    }
    // The gate has the shape of x and stride 1 in dim 0. The weights have one value for each stream and token.
    return (!gated || ws[0] == 1) && op->ne[0] * op->ne[1] < INT_MAX - 4096;
}

static bool ggml_hrx_supports_hc_post(const ggml_tensor * op) {
    const ggml_tensor * x    = op->src[0];
    const ggml_tensor * res  = op->src[1];
    const ggml_tensor * post = op->src[2];
    const ggml_tensor * comb = op->src[3];
    if (x->type != GGML_TYPE_F32 || res->type != GGML_TYPE_F32 || post->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32 ||
        (comb != nullptr && comb->type != GGML_TYPE_F32) || res->ne[1] != GGML_HRX_HC || ggml_nelements(op) == 0) {
        return false;
    }
    int64_t s[GGML_MAX_DIMS];
    if (!ggml_hrx_hc_strides(x, s) || s[0] != 1 || !ggml_hrx_hc_strides(res, s) || s[0] != 1 || !ggml_hrx_hc_strides(post, s) ||
        !ggml_hrx_hc_strides(op, s) || s[0] != 1 || (comb != nullptr && !ggml_hrx_hc_strides(comb, s))) {
        return false;
    }
    return op->ne[0] * op->ne[2] < INT_MAX - 4096;
}

static bool ggml_hrx_supports_hc_comb(const ggml_tensor * op) {
    const ggml_tensor * mixes = op->src[0];
    const ggml_tensor * scale = op->src[1];
    const ggml_tensor * base  = op->src[2];
    if (mixes->type != GGML_TYPE_F32 || scale->type != GGML_TYPE_F32 || base->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32 ||
        op->ne[0] != GGML_HRX_HC || op->ne[1] != GGML_HRX_HC || ggml_nelements(op) == 0 || !ggml_is_contiguous(op)) {
        return false;
    }
    int64_t s[GGML_MAX_DIMS];
    return ggml_hrx_hc_strides(mixes, s) && ggml_hrx_hc_strides(scale, s) && ggml_hrx_hc_strides(base, s) &&
           ggml_hrx_hc_strides(op, s) && op->ne[2] < INT_MAX / 32 / 4 && ggml_get_op_params_i32(op, 1) <= 1024;
}

bool ggml_hrx_supports_dsv4_hc(const ggml_hrx_device_context * dev, const ggml_tensor * op) {
    GGML_UNUSED(dev);
    switch (op->op) {
        case GGML_OP_DSV4_HC_PRE:  return ggml_hrx_supports_hc_pre(op);
        case GGML_OP_DSV4_HC_POST: return ggml_hrx_supports_hc_post(op);
        case GGML_OP_DSV4_HC_COMB: return ggml_hrx_supports_hc_comb(op);
        default:                   return false;
    }
}

// The vec4 kernels load 4 values of a row at a time: the strides of dims 1..n_strides and the offset must fit.
static bool ggml_hrx_hc_aligned(const ggml_tensor * t, const int64_t s[GGML_MAX_DIMS], int n_strides) {
    if (ggml_hrx_offset(t) % (4 * ggml_type_size(t->type)) != 0) {
        return false;
    }
    for (int i = 1; i <= n_strides; ++i) {
        if (s[i] % 4 != 0) {
            return false;
        }
    }
    return true;
}

static bool ggml_hrx_hc_dispatch(ggml_backend_hrx_context * ctx, const char * symbol, const std::vector<std::pair<std::string, std::string>> & config,
                                 int64_t n, const std::vector<int64_t> & scalars, const std::vector<const ggml_tensor *> & buffers) {
    ggml_hrx_kernel_desc desc;
    desc.file   = "fused/dsv4_hc.loom";
    desc.symbol = symbol;
    desc.config = config;
    desc.config.push_back(ggml_hrx_elementwise_wg_config(ctx->device));
    ggml_hrx_kernel * kernel = ggml_hrx_get_kernel(ctx->device, desc);
    return ggml_hrx_dispatch(ctx, kernel, { n }, scalars, buffers);
}

static std::vector<std::pair<std::string, std::string>> ggml_hrx_hc_flags(int gated, int x_f16, int g_f16, int o_f16, int comb, int post_gated) {
    return {
        { "ggml.dsv4_hc.gated", std::to_string(gated) },
        { "ggml.dsv4_hc.x_f16", std::to_string(x_f16) },
        { "ggml.dsv4_hc.g_f16", std::to_string(g_f16) },
        { "ggml.dsv4_hc.o_f16", std::to_string(o_f16) },
        { "ggml.dsv4_hc.comb", std::to_string(comb) },
        { "ggml.dsv4_hc.post_gated", std::to_string(post_gated) },
    };
}

static bool ggml_hrx_op_hc_pre(ggml_backend_hrx_context * ctx, const ggml_tensor * node) {
    const ggml_tensor * x = node->src[0];
    const ggml_tensor * w = node->src[1];
    const bool gated      = ggml_get_op_params_i32(node, 1) != 0;
    const int64_t n_embd  = x->ne[0];
    const int64_t nt      = x->ne[2];

    int64_t xs[GGML_MAX_DIMS];
    int64_t ws[GGML_MAX_DIMS];
    int64_t ds[GGML_MAX_DIMS];
    ggml_hrx_elem_strides(x, xs);
    ggml_hrx_elem_strides(w, ws);
    ggml_hrx_elem_strides(node, ds);
    // gh: element stride of a stream, gt: of a token.
    const int64_t gh = gated ? ws[1] : ws[0];
    const int64_t gt = gated ? ws[2] : ws[1];

    const auto flags = ggml_hrx_hc_flags(gated, x->type == GGML_TYPE_F16, w->type == GGML_TYPE_F16, node->type == GGML_TYPE_F16, 0, 0);
    const int64_t scale_bits = ggml_hrx_hc_bits(ggml_get_op_params_f32(node, 0));
    const bool vec4 = n_embd % 4 == 0 && ggml_hrx_hc_aligned(x, xs, 2) && ggml_hrx_hc_aligned(node, ds, 1) &&
                      (!gated || ggml_hrx_hc_aligned(w, ws, 2));
    if (vec4) {
        return ggml_hrx_hc_dispatch(ctx, "ggml_dsv4_hc_pre_vec4", flags, nt * n_embd / 4,
            { nt * n_embd / 4, n_embd / 4, xs[1], xs[2], ggml_hrx_hc_span(x), gh, gt, ggml_hrx_hc_span(w), ds[1], ggml_hrx_hc_span(node), scale_bits },
            { x, w, node });
    }
    return ggml_hrx_hc_dispatch(ctx, "ggml_dsv4_hc_pre_elem", flags, nt * n_embd,
        { nt * n_embd, n_embd, xs[1], xs[2], ggml_hrx_hc_span(x), gh, gt, ggml_hrx_hc_span(w), ds[1], ggml_hrx_hc_span(node), scale_bits },
        { x, w, node });
}

// post: the raw post weights. With gated the weights are go * sigmoid(gi * raw).
static bool ggml_hrx_op_hc_post(ggml_backend_hrx_context * ctx, const ggml_tensor * node, const ggml_tensor * post, bool gated, float gi, float go) {
    const ggml_tensor * x    = node->src[0];
    const ggml_tensor * res  = node->src[1];
    const ggml_tensor * comb = node->src[3];
    const int64_t n_embd     = x->ne[0];
    const int64_t nt         = x->ne[1];

    int64_t xs[GGML_MAX_DIMS];
    int64_t rs[GGML_MAX_DIMS];
    int64_t ps[GGML_MAX_DIMS];
    int64_t cs[GGML_MAX_DIMS] = {};
    int64_t ds[GGML_MAX_DIMS];
    ggml_hrx_elem_strides(x, xs);
    ggml_hrx_elem_strides(res, rs);
    ggml_hrx_elem_strides(post, ps);
    ggml_hrx_elem_strides(node, ds);
    if (comb != nullptr) {
        ggml_hrx_elem_strides(comb, cs);
    }
    // Without comb the kernel does not read this binding.
    const ggml_tensor * comb_buf = comb != nullptr ? comb : x;

    const auto flags = ggml_hrx_hc_flags(0, 0, 0, 0, comb != nullptr, gated);
    const bool vec4  = n_embd % 4 == 0 && ggml_hrx_hc_aligned(x, xs, 1) && ggml_hrx_hc_aligned(res, rs, 2) && ggml_hrx_hc_aligned(node, ds, 2);
    const int64_t n  = vec4 ? nt * n_embd / 4 : nt * n_embd;
    const std::vector<int64_t> scalars = {
        n, vec4 ? n_embd / 4 : n_embd, xs[1], ggml_hrx_hc_span(x), rs[1], rs[2], ggml_hrx_hc_span(res),
        ps[0], ps[1], ggml_hrx_hc_span(post), cs[0], cs[1], cs[2], ggml_hrx_hc_span(comb_buf), ds[1], ds[2], ggml_hrx_hc_span(node),
        ggml_hrx_hc_bits(gi), ggml_hrx_hc_bits(go),
    };
    return ggml_hrx_hc_dispatch(ctx, vec4 ? "ggml_dsv4_hc_post_vec4" : "ggml_dsv4_hc_post_elem", flags, n, scalars,
        { x, res, post, comb_buf, node });
}

static bool ggml_hrx_op_hc_comb(ggml_backend_hrx_context * ctx, const ggml_tensor * node) {
    const ggml_tensor * mixes = node->src[0];
    const ggml_tensor * scale = node->src[1];
    const ggml_tensor * base  = node->src[2];
    int64_t ms[GGML_MAX_DIMS];
    int64_t ss[GGML_MAX_DIMS];
    int64_t bs[GGML_MAX_DIMS];
    ggml_hrx_elem_strides(mixes, ms);
    ggml_hrx_elem_strides(scale, ss);
    ggml_hrx_elem_strides(base, bs);
    const int64_t nt = node->ne[2];
    return ggml_hrx_hc_dispatch(ctx, "ggml_dsv4_hc_comb", ggml_hrx_hc_flags(0, 0, 0, 0, 0, 0), nt,
        {
            nt, ggml_hrx_hc_bits(ggml_get_op_params_f32(node, 0)), ggml_get_op_params_i32(node, 1), ms[0], ms[1], ggml_hrx_hc_span(mixes),
            ss[0], ggml_hrx_hc_span(scale), bs[0], ggml_hrx_hc_span(base), ggml_hrx_hc_span(node),
        },
        { mixes, scale, base, node });
}

bool ggml_hrx_op_dsv4_hc(ggml_backend_hrx_context * ctx, const ggml_tensor * node) {
    if (ggml_nelements(node) == 0) {
        return true;
    }
    switch (node->op) {
        case GGML_OP_DSV4_HC_PRE:  return ggml_hrx_op_hc_pre(ctx, node);
        case GGML_OP_DSV4_HC_POST: return ggml_hrx_op_hc_post(ctx, node, node->src[2], false, 1.0f, 1.0f);
        case GGML_OP_DSV4_HC_COMB: return ggml_hrx_op_hc_comb(ctx, node);
        default:                   return false;
    }
}

// The post weights of DSV4_HC_POST as nodes: SCALE -> SIGMOID -> SCALE. The kernel computes go * sigmoid(gi * raw) itself and the
// three nodes are absorbed. They are at most this many nodes before the POST.
static constexpr int GGML_HRX_HC_POST_MAX_DIST = 64;

struct ggml_hrx_hc_gate {
    const ggml_tensor * raw   = nullptr; // post weights before the chain, or the weights of the POST
    bool                gated = false;
    float               gi    = 1.0f;
    float               go    = 1.0f;
};

static bool ggml_hrx_hc_scale_node(const ggml_cgraph * g, const ggml_tensor * t, float * s) {
    if (t->op != GGML_OP_SCALE || t->type != GGML_TYPE_F32 || ggml_get_op_params_f32(t, 1) != 0.0f || !ggml_hrx_only_used_by(g, t, 1)) {
        return false;
    }
    *s = ggml_get_op_params_f32(t, 0);
    return true;
}

// Matches the chain in front of POST node n at index i. Without a chain the weights are n->src[2]. Adds the chain nodes to absorbed.
static void ggml_hrx_hc_match_gate(const ggml_cgraph * g, int i, const ggml_tensor * n, ggml_hrx_hc_gate & gate, std::vector<int> * absorbed) {
    gate.raw = n->src[2];
    const ggml_tensor * s2 = n->src[2];
    const ggml_tensor * sg = s2->op == GGML_OP_SCALE ? s2->src[0] : nullptr;
    const ggml_tensor * s1 = sg != nullptr && sg->op == GGML_OP_UNARY ? sg->src[0] : nullptr;
    float go = 0.0f;
    float gi = 0.0f;
    if (s1 == nullptr || ggml_get_unary_op(sg) != GGML_UNARY_OP_SIGMOID || sg->type != GGML_TYPE_F32 || !ggml_hrx_only_used_by(g, sg, 1) ||
        !ggml_hrx_hc_scale_node(g, s2, &go) || !ggml_hrx_hc_scale_node(g, s1, &gi)) {
        return;
    }
    const ggml_tensor * raw = s1->src[0];
    int64_t s[GGML_MAX_DIMS];
    if (raw->type != GGML_TYPE_F32 || !ggml_hrx_hc_strides(raw, s) || !ggml_hrx_tensor_on_device(raw) || raw->ne[0] != GGML_HRX_HC ||
        raw->ne[1] != n->ne[2] || raw->ne[2] != 1 || raw->ne[3] != 1) {
        return;
    }
    const int k2 = ggml_hrx_node_index(g, s2, i - 1, GGML_HRX_HC_POST_MAX_DIST);
    const int kg = ggml_hrx_node_index(g, sg, i - 1, GGML_HRX_HC_POST_MAX_DIST);
    const int k1 = ggml_hrx_node_index(g, s1, i - 1, GGML_HRX_HC_POST_MAX_DIST);
    if (k1 < 0 || kg < 0 || k2 < 0) {
        return;
    }
    // The raw weights must stay unchanged until the POST runs.
    for (int k = k1 + 1; k < i; ++k) {
        const ggml_tensor * m = g->nodes[k];
        if (k == kg || k == k2 || ggml_op_is_empty(m->op) || ggml_is_empty(m) || (m->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }
        if (ggml_hrx_overlap(m, raw)) {
            return;
        }
    }
    gate.raw   = raw;
    gate.gated = true;
    gate.gi    = gi;
    gate.go    = go;
    if (absorbed != nullptr) {
        absorbed->push_back(k1);
        absorbed->push_back(kg);
        absorbed->push_back(k2);
    }
}

int ggml_hrx_fuse_dsv4_hc_post_gate(ggml_backend_hrx_context * ctx, const ggml_cgraph * cgraph, int i, std::vector<int> * absorbed) {
    const ggml_tensor * n = cgraph->nodes[i];
    if (n->op != GGML_OP_DSV4_HC_POST || !ggml_hrx_supports_dsv4_hc(ctx->device, n)) {
        return -1;
    }
    ggml_hrx_hc_gate gate;
    std::vector<int> chain;
    ggml_hrx_hc_match_gate(cgraph, i, n, gate, &chain);
    if (!gate.gated) {
        return -1;
    }
    if (absorbed != nullptr) {
        absorbed->insert(absorbed->end(), chain.begin(), chain.end());
        return i;
    }
    if (!ggml_hrx_op_hc_post(ctx, n, gate.raw, true, gate.gi, gate.go)) {
        GGML_ABORT("%s: failed to run node %d (%s)", __func__, i, n->name);
    }
    return i;
}

struct ggml_hrx_hc_expert8 {
    const ggml_tensor * routes = nullptr;
    const ggml_tensor * weights = nullptr;
    const ggml_tensor * shared = nullptr;
    const ggml_tensor * gate = nullptr;
    std::vector<int> nodes;
};

static bool ggml_hrx_hc_expert8_shape(const ggml_tensor * t, int64_t n0, int64_t n1, int64_t n2, bool allocated) {
    return t != nullptr && t->type == GGML_TYPE_F32 && t->ne[0] == n0 && t->ne[1] == n1 &&
           t->ne[2] == n2 && t->ne[3] == 1 && ggml_is_contiguous(t) && (!allocated || ggml_hrx_tensor_on_device(t));
}

static bool ggml_hrx_hc_expert8_match(const ggml_cgraph * g, int i, const ggml_tensor * post, const ggml_tensor * out,
                                     const std::vector<int> & gate_nodes, ggml_hrx_hc_expert8 & result, bool allocated = true) {
    const int64_t nt = post->ne[2];
    const ggml_tensor * branch = post->src[0];
    const auto single_node = [&](const ggml_tensor * t, ggml_op op) {
        if (t == nullptr || t->op != op || !ggml_hrx_only_used_by(g, t, 1)) {
            return false;
        }
        const int node = ggml_hrx_node_index(g, t, i - 1, 128);
        if (node < 0 || (t->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            return false;
        }
        result.nodes.push_back(node);
        return true;
    };
    if (nt < 256 || nt > 32768 || !ggml_hrx_hc_expert8_shape(branch, 2048, nt, 1, allocated) || !single_node(branch, GGML_OP_ADD)) {
        return false;
    }
    const ggml_tensor * acc = branch->src[0];
    const ggml_tensor * shared_mul = branch->src[1];
    if (!ggml_hrx_hc_expert8_shape(shared_mul, 2048, nt, 1, allocated) || !single_node(shared_mul, GGML_OP_MUL)) {
        return false;
    }
    result.shared = shared_mul->src[0];
    result.gate = shared_mul->src[1];
    if (!ggml_hrx_hc_expert8_shape(result.shared, 2048, nt, 1, allocated) || !ggml_hrx_hc_expert8_shape(result.gate, 1, nt, 1, allocated)) {
        return false;
    }
    const ggml_tensor * weighted = nullptr;
    for (int e = 7; e >= 0; --e) {
        const ggml_tensor * view = acc;
        if (e > 0) {
            if (!ggml_hrx_hc_expert8_shape(acc, 2048, nt, 1, allocated) || !single_node(acc, GGML_OP_ADD)) {
                return false;
            }
            view = acc->src[1];
            acc = acc->src[0];
        }
        if (view == nullptr || view->op != GGML_OP_VIEW || view->type != GGML_TYPE_F32 ||
            view->ne[0] != 2048 || view->ne[1] != nt || view->ne[2] != 1 || view->ne[3] != 1 ||
            (allocated && !ggml_hrx_tensor_on_device(view)) || !ggml_hrx_only_used_by(g, view, 1)) {
            return false;
        }
        if (e == 7) {
            weighted = view->src[0];
            if (!ggml_hrx_hc_expert8_shape(weighted, 2048, 8, nt, allocated) || weighted->op != GGML_OP_MUL ||
                !ggml_hrx_only_used_by(g, weighted, 8)) {
                return false;
            }
            const int node = ggml_hrx_node_index(g, weighted, i - 1, 128);
            if (node < 0 || (weighted->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                return false;
            }
            result.nodes.push_back(node);
        }
        if (view->src[0] != weighted || view->view_src != weighted || view->view_offs != size_t(e) * weighted->nb[1] ||
            view->nb[0] != weighted->nb[0] || view->nb[1] != weighted->nb[2]) {
            return false;
        }
    }
    result.routes = weighted->src[0];
    result.weights = weighted->src[1];
    if (!ggml_hrx_hc_expert8_shape(result.routes, 2048, 8, nt, allocated) || !ggml_hrx_hc_expert8_shape(result.weights, 1, 8, nt, allocated)) {
        return false;
    }
    if (!allocated) {
        return true;
    }
    const int first = *std::min_element(result.nodes.begin(), result.nodes.end());
    // The allocator planned for the original uses. Do not extend an input over a write to its storage.
    for (const ggml_tensor * input : { result.routes, result.weights, result.shared, result.gate }) {
        if (ggml_hrx_overlap(input, post) || ggml_hrx_overlap(input, out)) {
            return false;
        }
        const int producer = ggml_hrx_node_index(g, input, i - 1, 128);
        for (int j = std::max(first, producer + 1); j < i; ++j) {
            const ggml_tensor * other = g->nodes[j];
            if ((other->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 && !ggml_op_is_empty(other->op) &&
                std::find(result.nodes.begin(), result.nodes.end(), j) == result.nodes.end() &&
                std::find(gate_nodes.begin(), gate_nodes.end(), j) == gate_nodes.end() && ggml_hrx_overlap(input, other)) {
                return false;
            }
        }
    }
    return true;
}

struct ggml_hrx_hc_shared {
    const ggml_tensor * moe = nullptr;
    const ggml_tensor * shared = nullptr;
    const ggml_tensor * gate = nullptr;
    std::vector<int> nodes;
};

// GGML_HRX_HC_DEFERRED_SHARED=1: the deferred POST reads its block output as ADD(moe, MUL(shared, SIGMOID(gate))) (the FFN of a
// layer whose routed sum comes from the MoE combine) and computes those three nodes itself.
static bool ggml_hrx_hc_shared_match(const ggml_cgraph * g, int i, const ggml_tensor * post, const std::vector<int> & gate_nodes,
                                     ggml_hrx_hc_shared & result) {
    static const bool on = [] { const char * e = std::getenv("GGML_HRX_HC_DEFERRED_SHARED"); return e && std::strcmp(e, "1") == 0; }();
    const int64_t nt = post->ne[2];
    const auto single_node = [&](const ggml_tensor * t, ggml_op op) {
        if (t == nullptr || t->op != op || !ggml_hrx_only_used_by(g, t, 1) || (t->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            return false;
        }
        const int node = ggml_hrx_node_index(g, t, i - 1, 32);
        if (node < 0) {
            return false;
        }
        result.nodes.push_back(node);
        return true;
    };
    const ggml_tensor * add = post->src[0];
    if (!on || !ggml_hrx_hc_expert8_shape(add, 2048, nt, 1, true) || !single_node(add, GGML_OP_ADD)) {
        return false;
    }
    const ggml_tensor * mul = add->src[1];
    result.moe = add->src[0];
    if (!ggml_hrx_hc_expert8_shape(result.moe, 2048, nt, 1, true) || !ggml_hrx_hc_expert8_shape(mul, 2048, nt, 1, true) ||
        !single_node(mul, GGML_OP_MUL)) {
        return false;
    }
    const ggml_tensor * sig = mul->src[1];
    result.shared = mul->src[0];
    if (!ggml_hrx_hc_expert8_shape(result.shared, 2048, nt, 1, true) || !ggml_hrx_hc_expert8_shape(sig, 1, nt, 1, true) ||
        sig->op != GGML_OP_UNARY || ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID || !single_node(sig, GGML_OP_UNARY)) {
        return false;
    }
    result.gate = sig->src[0];
    if (!ggml_hrx_hc_expert8_shape(result.gate, 1, nt, 1, true)) {
        return false;
    }
    // The allocator planned for the original uses: no write between the first absorbed node and the POST may reach an input.
    const int first = *std::min_element(result.nodes.begin(), result.nodes.end());
    for (const ggml_tensor * input : { result.moe, result.shared, result.gate }) {
        if (ggml_hrx_overlap(input, post)) {
            return false;
        }
        for (int j = first; j < i; ++j) {
            const ggml_tensor * other = g->nodes[j];
            if ((other->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 && !ggml_op_is_empty(other->op) &&
                std::find(result.nodes.begin(), result.nodes.end(), j) == result.nodes.end() &&
                std::find(gate_nodes.begin(), gate_nodes.end(), j) == gate_nodes.end() && ggml_hrx_overlap(input, other)) {
                return false;
            }
        }
    }
    return true;
}

// POST (identity comb) + RMS_NORM + MUL with the [n_embd, 4] gamma: the next hyper-connection mix reads the norm of the combine.
// The POST output is still stored, the RMS_NORM output is not. The sums run in the order of ops/norm.cpp.
static int ggml_hrx_fuse_dsv4_hc_post_norm_impl(ggml_backend_hrx_context * ctx, const ggml_cgraph * cgraph, int i, std::vector<int> * absorbed, bool experts, bool deferred = false, const ggml_tensor * inverse = nullptr) {
    const ggml_tensor * n = cgraph->nodes[i];
    if (n->op != GGML_OP_DSV4_HC_POST || n->src[3] != nullptr || !ggml_hrx_supports_dsv4_hc(ctx->device, n)) {
        return -1;
    }
    const int64_t ne0 = n->ne[0];
    const ggml_hrx_tune * tune = ctx->device->tune;
    int64_t lanes = 16;
    while (lanes < tune->rms_norm_lanes_max && 4 * lanes < ne0) {
        lanes *= 2;
    }
    const int64_t vecs = (ne0 + 4 * lanes - 1) / (4 * lanes);
    if (ne0 % 4 != 0 || ne0 > tune->rms_norm_rows_max || vecs > 8) {
        return -1;
    }
    const int j = ggml_hrx_next_node(cgraph, i);
    const ggml_tensor * norm = j >= 0 ? cgraph->nodes[j] : nullptr;
    if (norm == nullptr || norm->op != GGML_OP_RMS_NORM || norm->src[0] != n || norm->type != GGML_TYPE_F32 || !ggml_hrx_only_used_by(cgraph, norm, 1) ||
        !(ggml_get_op_params_f32(norm, 0) >= 0.0f)) {
        return -1;
    }
    const int k = ggml_hrx_next_node(cgraph, j);
    const ggml_tensor * mul = k >= 0 ? cgraph->nodes[k] : nullptr;
    if (mul == nullptr || mul->op != GGML_OP_MUL || mul->src[0] != norm || mul->type != GGML_TYPE_F32 || !ggml_are_same_shape(mul, n)) {
        return -1;
    }
    const ggml_tensor * gamma = mul->src[1];
    int64_t gs[GGML_MAX_DIMS];
    int64_t ms[GGML_MAX_DIMS];
    if (gamma->type != GGML_TYPE_F32 || gamma->ne[0] != ne0 || gamma->ne[1] != GGML_HRX_HC || gamma->ne[2] != 1 || gamma->ne[3] != 1 ||
        !ggml_hrx_hc_strides(gamma, gs) || gs[0] != 1 || gs[1] % 4 != 0 || !ggml_hrx_tensor_on_device(gamma) || !ggml_hrx_hc_strides(mul, ms) ||
        ms[0] != 1 || ms[1] % 4 != 0 || ms[2] % 4 != 0) {
        return -1;
    }
    ggml_hrx_hc_gate gate;
    std::vector<int> chain;
    ggml_hrx_hc_match_gate(cgraph, i, n, gate, &chain);
    // The stores of a lane must not change what another lane reads. The POST output may be placed over the residual.
    const ggml_tensor * x   = n->src[0];
    const ggml_tensor * res = n->src[1];
    int64_t rs[GGML_MAX_DIMS];
    int64_t ds[GGML_MAX_DIMS];
    ggml_hrx_elem_strides(res, rs);
    ggml_hrx_elem_strides(n, ds);
    // Both outputs are written by the lane that read the residual values at the same place. Thus the POST output or the MUL output
    // can be placed exactly over the residual (not both: they are different tensors).
    int64_t ms2[GGML_MAX_DIMS];
    ggml_hrx_elem_strides(mul, ms2);
    const bool y_on_res  = n->data == res->data && rs[1] == ds[1] && rs[2] == ds[2];
    const bool xn_on_res = mul->data == res->data && rs[1] == ms2[1] && rs[2] == ms2[2];
    if (ggml_hrx_overlap(n, x) || ggml_hrx_overlap(n, gate.raw) || ggml_hrx_overlap(n, gamma) || (ggml_hrx_overlap(n, res) && !y_on_res) ||
        (!deferred && (ggml_hrx_overlap(mul, n) || ggml_hrx_overlap(mul, x) || (ggml_hrx_overlap(mul, res) && !xn_on_res) ||
                       ggml_hrx_overlap(mul, gate.raw) || ggml_hrx_overlap(mul, gamma))) ||
        ds[1] % 4 != 0 || ds[2] % 4 != 0) {
        return -1;
    }
    int64_t xs[GGML_MAX_DIMS];
    int64_t ps[GGML_MAX_DIMS];
    ggml_hrx_elem_strides(x, xs);
    ggml_hrx_elem_strides(gate.raw, ps);
    const int64_t rows = GGML_HRX_HC * n->ne[2];
    const int64_t rows_per_group = tune->norm_wg_size / lanes;
    ggml_hrx_kernel_desc desc;
    desc.file   = deferred ? "fused/dsv4_hc_deferred.loom" : "fused/dsv4_hc.loom";
    desc.symbol = deferred ? "ggml_dsv4_hc_post_inv_rms" : "ggml_dsv4_hc_post_norm";
    desc.libs   = { "motifs/reduce.loom" };
    desc.config = ggml_hrx_hc_flags(0, 0, 0, 0, 0, gate.gated);
    desc.config.push_back({ "ggml.norm.wg_size", std::to_string(tune->norm_wg_size) });
    desc.config.push_back({ "ggml.rms_norm.lanes", std::to_string(lanes) });
    desc.config.push_back({ "ggml.rms_norm.vecs", std::to_string(vecs) });
    desc.config.push_back(ggml_hrx_elementwise_wg_config(ctx->device));
    ggml_hrx_hc_expert8 expert;
    ggml_hrx_kernel * kernel = nullptr;
    const bool could_fuse_experts = experts && ne0 == 2048 &&
            rows_per_group == 4 && lanes == 64 && vecs == 8 && std::strcmp(ctx->device->arch->name, "gfx1151") == 0 &&
            ggml_hrx_hc_expert8_match(cgraph, i, n, deferred ? n : mul, chain, expert);
    if (could_fuse_experts) {
        ggml_hrx_kernel_desc wide = desc;
        wide.file = deferred ? "fused/dsv4_hc_expert8_deferred.loom" : "fused/dsv4_hc_expert8.loom";
        wide.symbol = deferred ? "ggml_dsv4_hc_post_inv_rms_expert8" : "ggml_dsv4_hc_post_norm_expert8";
        kernel = ggml_hrx_get_kernel(ctx->device, wide);
    }
    ggml_hrx_hc_shared shared;
    const bool could_fuse_shared = deferred && !experts && ne0 == 2048 && ggml_hrx_hc_shared_match(cgraph, i, n, chain, shared);
    if (deferred && !experts) {
        ggml_hrx_kernel_desc sd = desc;
        if (could_fuse_shared) {
            sd.symbol = "ggml_dsv4_hc_post_inv_rms_shared";
        }
        kernel = ggml_hrx_get_kernel(ctx->device, sd);
    }
    if ((experts || deferred) && kernel == nullptr) {
        return -1;
    }
    if (absorbed != nullptr) {
        if (could_fuse_experts && kernel != nullptr) {
            absorbed->insert(absorbed->end(), expert.nodes.begin(), expert.nodes.end());
        }
        if (could_fuse_shared) {
            absorbed->insert(absorbed->end(), shared.nodes.begin(), shared.nodes.end());
        }
        absorbed->insert(absorbed->end(), chain.begin(), chain.end());
        return k;
    }
    if (deferred) {
        if (!inverse) {
            return -1;
        }
        std::vector<int64_t> args = {rows, ne0};
        std::vector<const ggml_tensor *> bindings;
        if (could_fuse_experts) {
            bindings = {expert.routes, expert.weights, expert.shared, expert.gate};
        } else if (could_fuse_shared) {
            int64_t ms[GGML_MAX_DIMS];
            int64_t hs[GGML_MAX_DIMS];
            ggml_hrx_elem_strides(shared.moe, ms);
            ggml_hrx_elem_strides(shared.shared, hs);
            args.insert(args.end(), {ms[1], ggml_hrx_hc_span(shared.moe), hs[1], ggml_hrx_hc_span(shared.shared), ggml_hrx_hc_span(shared.gate)});
            bindings = {shared.moe, shared.shared, shared.gate};
        } else {
            args.insert(args.end(), {xs[1], ggml_hrx_hc_span(x)});
            bindings.push_back(x);
        }
        args.insert(args.end(), {rs[1], rs[2], ggml_hrx_hc_span(res), ps[0], ps[1], ggml_hrx_hc_span(gate.raw),
                    ds[1], ds[2], ggml_hrx_hc_span(n), ggml_hrx_hc_bits(gate.gi), ggml_hrx_hc_bits(gate.go),
                    ggml_hrx_hc_bits(ggml_get_op_params_f32(norm, 0))});
        bindings.insert(bindings.end(), {res, gate.raw, n, inverse});
        const std::vector<const ggml_tensor *> writes = {n, inverse};
        ctx->dispatch_writes = &writes;
        const bool ok = ggml_hrx_dispatch(ctx, kernel, {(rows + rows_per_group - 1) / rows_per_group}, args, bindings);
        ctx->dispatch_writes = nullptr;
        if (!ok) {
            GGML_ABORT("%s: failed to write inverse RMS at node %d", __func__, i);
        }
        return k;
    }
    if (kernel != nullptr) {
        const std::vector<const ggml_tensor *> writes = { n, mul };
        ctx->dispatch_writes = &writes;
        const bool ok = ggml_hrx_dispatch(ctx, kernel, { n->ne[2] },
            {
                rows, ne0, rs[1], rs[2], ggml_hrx_hc_span(res), ps[0], ps[1], ggml_hrx_hc_span(gate.raw),
                ds[1], ds[2], ggml_hrx_hc_span(n), gs[1], ggml_hrx_hc_span(gamma), ms[1], ms[2], ggml_hrx_hc_span(mul),
                ggml_hrx_hc_bits(gate.gi), ggml_hrx_hc_bits(gate.go), ggml_hrx_hc_bits(ggml_get_op_params_f32(norm, 0)),
            },
            { expert.routes, expert.weights, expert.shared, expert.gate, res, gate.raw, gamma, n, mul });
        ctx->dispatch_writes = nullptr;
        if (!ok) {
            GGML_ABORT("%s: failed to run routed HC combine at node %d (%s)", __func__, i, mul->name);
        }
        return k;
    }

    kernel = ggml_hrx_get_kernel(ctx->device, desc);
    const std::vector<const ggml_tensor *> writes = { mul };
    ctx->dispatch_writes = &writes;
    const bool ok = ggml_hrx_dispatch(ctx, kernel, { (rows + rows_per_group - 1) / rows_per_group },
        {
            rows, ne0, xs[1], ggml_hrx_hc_span(x), rs[1], rs[2], ggml_hrx_hc_span(res), ps[0], ps[1], ggml_hrx_hc_span(gate.raw),
            ds[1], ds[2], ggml_hrx_hc_span(n), gs[1], ggml_hrx_hc_span(gamma), ms[1], ms[2], ggml_hrx_hc_span(mul),
            ggml_hrx_hc_bits(gate.gi), ggml_hrx_hc_bits(gate.go), ggml_hrx_hc_bits(ggml_get_op_params_f32(norm, 0)),
        },
        { x, res, gate.raw, gamma, n, mul });
    ctx->dispatch_writes = nullptr;
    if (!ok) {
        GGML_ABORT("%s: failed to run nodes %d..%d (%s)", __func__, i, k, mul->name);
    }
    return k;
}

int ggml_hrx_fuse_dsv4_hc_expert8(ggml_backend_hrx_context * ctx, const ggml_cgraph * g, int i, std::vector<int> * absorbed) {
    static const char * mode = std::getenv("GGML_HRX_HC_EXPERT8");
    return ctx->npu == nullptr && mode && std::strcmp(mode, "1") == 0 ? ggml_hrx_fuse_dsv4_hc_post_norm_impl(ctx, g, i, absorbed, true) : -1;
}

int ggml_hrx_fuse_dsv4_hc_post_norm(ggml_backend_hrx_context * ctx, const ggml_cgraph * g, int i, std::vector<int> * absorbed) {
    return ggml_hrx_fuse_dsv4_hc_post_norm_impl(ctx, g, i, absorbed, false);
}

void ggml_hrx_dsv4_hc_post_norm_alloc_deps(ggml_cgraph * g, ggml_backend_graph_optimize_params * params) {
    static const char * post_mode = std::getenv("GGML_HRX_HC_POST_NORM_DEPS");
    static const char * expert_mode = std::getenv("GGML_HRX_HC_EXPERT8");
    static const char * route_mode = std::getenv("GGML_HRX_HC_EXPERT8_ALLOC_DEPS");
    const bool keep_post = post_mode != nullptr && std::strcmp(post_mode, "1") == 0;
    const bool keep_routes = expert_mode != nullptr && std::strcmp(expert_mode, "1") == 0 &&
                             route_mode != nullptr && std::strcmp(route_mode, "1") == 0;
    if ((!keep_post && !keep_routes) || params == nullptr || params->add_alloc_dep == nullptr) {
        return;
    }
    for (int i = 0; i < g->n_nodes; ++i) {
        const ggml_tensor * post = g->nodes[i];
        if (post->op != GGML_OP_DSV4_HC_POST || post->src[3] != nullptr || post->ne[0] != 2048 || post->ne[2] < 256 ||
            (post->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || !ggml_hrx_supports_hc_post(post)) {
            continue;
        }
        const int j = ggml_hrx_next_node(g, i);
        const ggml_tensor * norm = j >= 0 ? g->nodes[j] : nullptr;
        if (norm == nullptr || norm->op != GGML_OP_RMS_NORM || norm->src[0] != post || norm->type != GGML_TYPE_F32 ||
            !ggml_hrx_only_used_by(g, norm, 1) || !(ggml_get_op_params_f32(norm, 0) >= 0.0f)) {
            continue;
        }
        const int k = ggml_hrx_next_node(g, j);
        ggml_tensor * mul = k >= 0 ? g->nodes[k] : nullptr;
        if (mul == nullptr || mul->op != GGML_OP_MUL || mul->src[0] != norm || mul->type != GGML_TYPE_F32 || !ggml_are_same_shape(mul, post) ||
            mul->src[1]->type != GGML_TYPE_F32 || mul->src[1]->ne[0] != 2048 || mul->src[1]->ne[1] != GGML_HRX_HC ||
            mul->src[1]->ne[2] != 1 || mul->src[1]->ne[3] != 1) {
            continue;
        }
        const auto keep = [&](const ggml_tensor * input) {
            const ggml_tensor * base = input->view_src ? input->view_src : input;
            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(base), mul);
        };
        if (keep_post) {
            keep(post->src[0]);
            keep(post->src[1]);
        }
        ggml_hrx_hc_expert8 expert;
        if (keep_routes && ggml_hrx_hc_expert8_match(g, i, post, mul, {}, expert, false)) {
            // The fused kernel reads the unweighted routes and shared branch after the original last use.
            for (const ggml_tensor * input : { expert.routes, expert.weights, expert.shared, expert.gate }) {
                keep(input);
            }
            keep(post->src[1]);
        }
    }
}

// The decode hc mix as two dispatches: MUL_MAT(inject), MUL_MAT(down), SCALE, SILU, MUL_MAT(up), DSV4_HC_PRE for up to 8 tokens, BF16
// weights. ggml_dsv4_hc_down_inject has the lane work of ggml_mul_mat_vec_f for the down and inject rows (K 8192: 256 lanes for a row) and
// stores silu(scale * down) in scratch; ggml_dsv4_hc_up_mix has the one of the up rows (K 256: 16 lanes) and the gated mix. Both give the same
// bits as the nodes. The down and up outputs and the SCALE and SILU outputs are not written. kernels/fused/dsv4_hc_mv.loom.
static constexpr int64_t GGML_HRX_HC_MIX_MAX_COLS = 8;
static constexpr int64_t GGML_HRX_HC_MIX_LOW_RANK = 256;

static bool ggml_hrx_hc_mix_weight(const ggml_tensor * w, int64_t k, int64_t rows) {
    int64_t s[GGML_MAX_DIMS];
    return w != nullptr && w->type == GGML_TYPE_BF16 && w->ne[0] == k && w->ne[1] == rows && w->ne[2] == 1 && w->ne[3] == 1 &&
           ggml_hrx_tensor_on_device(w) && ggml_hrx_hc_strides(w, s) && s[0] == 1 && w->view_offs % 2 == 0 && ggml_nbytes(w) <= INT_MAX;
}

// The quantized weights of the HC down and up matvecs. Their strides are checked by ggml_hrx_supports_mul_mat.
static bool ggml_hrx_hc_quant_weight(const ggml_tensor * w, int64_t k, int64_t rows) {
    return w != nullptr && ggml_is_quantized(w->type) && w->ne[0] == k && w->ne[1] == rows && w->ne[2] == 1 && w->ne[3] == 1 &&
           ggml_hrx_tensor_on_device(w) && ggml_nbytes(w) <= INT_MAX;
}

static bool ggml_hrx_hc_q8_decode_up_on(const ggml_hrx_device_context * dev) {
    static const char * mode = std::getenv("GGML_HRX_HC_Q8_DECODE_UP");
    return mode && std::strcmp(mode, "1") == 0 && std::strcmp(dev->arch->name, "gfx1151") == 0;
}

static int ggml_hrx_hc_q8_decode_up_match(const ggml_hrx_device_context * dev, const ggml_cgraph * g, int i) {
    const ggml_tensor * up = g->nodes[i];
    if (up->op != GGML_OP_MUL_MAT || (up->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
        return -1;
    }
    const ggml_tensor * w = up->src[0];
    const ggml_tensor * lo = up->src[1];
    const int64_t nt = up->ne[1];
    if (w->type != GGML_TYPE_Q8_0 || w->ne[0] != 256 || w->ne[1] != 8192 || w->ne[2] != 1 || w->ne[3] != 1 ||
        nt < 1 || nt > 4 || nt > dev->tune->mul_mat_vec[GGML_TYPE_Q8_0].max_cols ||
        lo->type != GGML_TYPE_F32 || lo->ne[0] != 256 || lo->ne[1] != nt || lo->ne[2] != 1 || lo->ne[3] != 1 ||
        up->type != GGML_TYPE_F32 || up->ne[0] != 8192 || up->ne[2] != 1 || up->ne[3] != 1 ||
        !ggml_is_contiguous(w) || !ggml_is_contiguous(lo) || !ggml_is_contiguous(up) ||
        !ggml_hrx_only_used_by(g, up, 1)) {
        return -1;
    }
    const int j = ggml_hrx_next_node(g, i);
    const ggml_tensor * pre = j >= 0 ? g->nodes[j] : nullptr;
    if (!pre || pre->op != GGML_OP_DSV4_HC_PRE || ggml_get_op_params_i32(pre, 1) == 0 ||
        pre->type != GGML_TYPE_F32 || !ggml_hrx_supports_dsv4_hc(dev, pre)) {
        return -1;
    }
    const ggml_tensor * gate = pre->src[1];
    const ggml_tensor * xp = pre->src[0];
    if (gate->op != GGML_OP_RESHAPE || gate->src[0] != up || !ggml_hrx_only_used_by(g, gate, 1) ||
        xp->type != GGML_TYPE_F32 || xp->ne[0] != 2048 || xp->ne[1] != 4 || xp->ne[2] != nt || xp->ne[3] != 1 ||
        pre->ne[0] != 2048 || pre->ne[1] != nt || pre->ne[2] != 1 || pre->ne[3] != 1 ||
        !ggml_is_contiguous(xp) || !ggml_is_contiguous(pre)) {
        return -1;
    }
    return j;
}

void ggml_hrx_hc_q8_decode_up_alloc_deps(const ggml_hrx_device_context * dev, ggml_cgraph * g, ggml_backend_graph_optimize_params * params) {
    if (params == nullptr || params->add_alloc_dep == nullptr || !ggml_hrx_hc_q8_decode_up_on(dev)) {
        return;
    }
    for (int i = 0; i < g->n_nodes; ++i) {
        const int j = ggml_hrx_hc_q8_decode_up_match(dev, g, i);
        if (j >= 0) {
            // The fused up projection reads the low-rank tensor while it writes PRE.
            ggml_tensor * lo = g->nodes[i]->src[1];
            params->add_alloc_dep(params->user_data, lo->view_src ? lo->view_src : lo, g->nodes[j]);
        }
    }
}

int ggml_hrx_fuse_dsv4_hc_q8_decode_up(ggml_backend_hrx_context * ctx, const ggml_cgraph * g, int i, std::vector<int> * absorbed) {
    if (ctx->npu != nullptr || !ggml_hrx_hc_q8_decode_up_on(ctx->device)) {
        return -1;
    }
    const int j = ggml_hrx_hc_q8_decode_up_match(ctx->device, g, i);
    if (j < 0) {
        return -1;
    }
    const ggml_tensor * up = g->nodes[i];
    const ggml_tensor * pre = g->nodes[j];
    const ggml_tensor * w = up->src[0];
    const ggml_tensor * lo = up->src[1];
    const ggml_tensor * xp = pre->src[0];
    const int64_t nt = up->ne[1];
    static const char * census = std::getenv("GGML_HRX_HC_Q8_DECODE_CENSUS");
    const bool log = absorbed && census && std::strcmp(census, "1") == 0;
    if (!ggml_hrx_tensor_on_device(w) || !ggml_hrx_tensor_on_device(lo) || !ggml_hrx_tensor_on_device(xp) || !ggml_hrx_tensor_on_device(pre) ||
        ggml_hrx_offset(w) % 16 != 0 || ggml_hrx_offset(lo) % 16 != 0 || ggml_hrx_offset(xp) % 16 != 0 || ggml_hrx_offset(pre) % 16 != 0 ||
        ggml_hrx_overlap(pre, w) || ggml_hrx_overlap(pre, lo) || ggml_hrx_overlap(pre, xp)) {
        if (log) std::fprintf(stderr, "hc-q8-decode\t%s\t%lld\tlayout\tlo_overlap=%d\n", up->name, (long long) nt, ggml_hrx_overlap(pre, lo));
        return -1;
    }
    if (absorbed) {
        if (log) std::fprintf(stderr, "hc-q8-decode\t%s\t%lld\tok\n", up->name, (long long) nt);
        return j;
    }
    ggml_hrx_kernel_desc desc;
    desc.file   = "fused/dsv4_hc_q8_decode_up.loom";
    desc.symbol = "ggml_hc_q8_decode_up_mix";
    desc.libs   = { "motifs/common.loom", "motifs/float.loom", "motifs/q8_0.loom", "matmul/lib/mm_vec.loom" };
    desc.config = { { "ggml.dsv4_hc.q8_decode_cols", std::to_string(nt) } };
    auto * kernel = ggml_hrx_get_kernel(ctx->device, desc);
    if (!kernel) {
        return -1;
    }
    const std::vector<const ggml_tensor *> writes = { pre };
    ctx->dispatch_writes = &writes;
    const bool ok = ggml_hrx_dispatch(ctx, kernel, {128}, {ggml_hrx_hc_bits(ggml_get_op_params_f32(pre, 0))}, {w, lo, xp, pre});
    ctx->dispatch_writes = nullptr;
    if (!ok) {
        GGML_ABORT("%s: failed to run nodes %d..%d (%s)", __func__, i, j, pre->name);
    }
    return j;
}


int ggml_hrx_fuse_dsv4_hc_q8_up(ggml_backend_hrx_context * ctx, const ggml_cgraph * cgraph, int i, std::vector<int> * absorbed) {
    static const char * mode = std::getenv("GGML_HRX_HC_FUSE_Q8_UP");
    if (!mode || std::strcmp(mode, "1") != 0) {
        return -1;
    }
    const ggml_tensor * up = cgraph->nodes[i];
    static const char * census = std::getenv("GGML_HRX_HC_FUSE_Q8_CENSUS");
    const bool log = absorbed && census && std::strcmp(census, "1") == 0 &&
        up->op == GGML_OP_MUL_MAT && up->ne[0] == 8192 && up->ne[1] >= 2048 &&
        up->src[0]->type == GGML_TYPE_Q8_0 && up->src[0]->ne[0] == 256;
    if (!ggml_hrx_hc_q8_up_mat_ok(ctx->device, up) || !ggml_hrx_only_used_by(cgraph, up, 1)) {
        if (log) std::fprintf(stderr, "hc-q8-census,%s,projection\n", up->name);
        return -1;
    }
    const int j = ggml_hrx_next_node(cgraph, i);
    const ggml_tensor * pre = j >= 0 ? cgraph->nodes[j] : nullptr;
    if (!pre || pre->op != GGML_OP_DSV4_HC_PRE || ggml_get_op_params_i32(pre, 1) == 0 || pre->type != GGML_TYPE_F32 ||
        !ggml_hrx_supports_dsv4_hc(ctx->device, pre)) {
        if (log) std::fprintf(stderr, "hc-q8-census,%s,next=%s\n", up->name, pre ? ggml_op_desc(pre) : "end");
        return -1;
    }
    const ggml_tensor * gate = pre->src[1];
    const ggml_tensor * xp = pre->src[0];
    const ggml_tensor * w = up->src[0];
    const ggml_tensor * x = up->src[1];
    const int64_t nt = up->ne[1];
    constexpr int64_t embd = 2048;
    if (!gate || gate->op != GGML_OP_RESHAPE || gate->src[0] != up || !ggml_hrx_only_used_by(cgraph, gate, 1) ||
        xp->type != GGML_TYPE_F32 || xp->ne[0] != embd || xp->ne[1] != 4 || xp->ne[2] != nt || xp->ne[3] != 1 ||
        pre->ne[0] != embd || pre->ne[1] != nt || pre->ne[2] != 1 || pre->ne[3] != 1 ||
        !ggml_is_contiguous(xp) || !ggml_is_contiguous(pre) ||
        !ggml_hrx_tensor_on_device(w) || !ggml_hrx_tensor_on_device(x) || !ggml_hrx_tensor_on_device(xp) ||
        !ggml_hrx_tensor_on_device(pre) ||
        ggml_hrx_overlap(w, x) || ggml_hrx_overlap(w, xp) || ggml_hrx_overlap(x, xp) ||
        ggml_hrx_overlap(pre, w) || ggml_hrx_overlap(pre, xp)) {
        if (log) std::fprintf(stderr, "hc-q8-census,%s,layout,pre_x=%d,pre_xp=%d,pre_w=%d,x_xp=%d\n",
                              up->name, ggml_hrx_overlap(pre, x), ggml_hrx_overlap(pre, xp),
                              ggml_hrx_overlap(pre, w), ggml_hrx_overlap(x, xp));
        return -1;
    }
    const bool staged = ggml_hrx_overlap(pre, x);
    if (absorbed) {
        if (log) std::fprintf(stderr, "hc-q8-census,%s,eligible,staged=%d\n", up->name, staged);
        return j;
    }
    ggml_hrx_kernel_desc desc;
    desc.file   = "fused/dsv4_hc_q8_up.loom";
    desc.symbol = "ggml_dsv4_hc_q8_prefill_up_mix";
    desc.libs   = {"motifs/common.loom", "motifs/float.loom", "motifs/q8_0.loom", "motifs/wmma.loom",
                   "matmul/lib/mm_core.loom", "matmul/lib/mm_wmma.loom", "matmul/mul_mat_wmma_q8_0.loom",
                   "matmul/mul_mat_wmma_bf16.loom", "fused/dsv4_hc.loom"};
    desc.config = {{"ggml.dsv4_hc.q8_input_f16", staged ? "1" : "0"},
                   {"ggml.dsv4_hc.q8_tail", nt % 128 != 0 ? "1" : "0"}};
    auto * kernel = ggml_hrx_get_kernel(ctx->device, desc);
    if (!kernel) {
        return -1;
    }
    const ggml_tensor * gate_input = x;
    if (staged) {
        gate_input = ggml_hrx_scratch(ctx, ggml_nelements(x) * sizeof(ggml_fp16_t));
        if (!gate_input) {
            return -1;
        }
        ggml_hrx_kernel_desc cvt;
        cvt.file = "matmul/mul_mat_q8_staged.loom";
        cvt.symbol = "ggml_q8_stage_f16";
        auto * cvt_kernel = ggml_hrx_get_kernel(ctx->device, cvt);
        if (!cvt_kernel) {
            return -1;
        }
        const int64_t vecs = ggml_nelements(x) / 4;
        if (!ggml_hrx_dispatch(ctx, cvt_kernel, {vecs}, {vecs}, {x, gate_input})) {
            GGML_ABORT("%s: failed to stage node %d (%s)", __func__, i, up->name);
        }
    }
    const std::vector<const ggml_tensor *> writes = {pre};
    ctx->dispatch_writes = &writes;
    const auto ok = ggml_hrx_dispatch(ctx, kernel, {embd, nt},
        {w->ne[0], w->ne[1], nt, (int64_t) (ggml_nbytes(w) / 2), ggml_hrx_hc_span(x),
         (int64_t) (w->nb[1] / 2), (int64_t) (x->nb[1] / 4), ggml_hrx_hc_bits(ggml_get_op_params_f32(pre, 0)),
         (int64_t) (xp->nb[1] / 4), (int64_t) (xp->nb[2] / 4), ggml_hrx_hc_span(xp),
         (int64_t) (pre->nb[1] / 4), ggml_hrx_hc_span(pre)},
        {w, gate_input, xp, pre});
    ctx->dispatch_writes = nullptr;
    if (!ok) {
        GGML_ABORT("%s: failed to run nodes %d..%d (%s)", __func__, i, j, pre->name);
    }
    return j;
}

struct ggml_hrx_hc_deferred_match {
    const ggml_tensor * post;
    const ggml_tensor * norm;
    const ggml_tensor * mul;
    const ggml_tensor * flat;
    const ggml_tensor * inject;
    const ggml_tensor * down;
    const ggml_tensor * scale;
    const ggml_tensor * silu;
    const ggml_tensor * up;
    const ggml_tensor * pre;
    const ggml_tensor * gamma;
    int last;
};

static bool ggml_hrx_hc_deferred_shape(const ggml_tensor * t, ggml_type type, int64_t n0, int64_t n1, int64_t n2 = 1) {
    return t != nullptr && t->type == type && t->ne[0] == n0 && t->ne[1] == n1 &&
           t->ne[2] == n2 && t->ne[3] == 1 && ggml_is_contiguous(t);
}

static const char * ggml_hrx_hc_deferred_find(const ggml_cgraph * g, int i, ggml_hrx_hc_deferred_match & m) {
    m.post = g->nodes[i];
    const int64_t nt = m.post->ne[2];
    const auto next = [&]() -> const ggml_tensor * {
        i = i >= 0 ? ggml_hrx_next_node(g, i) : -1;
        return i >= 0 ? g->nodes[i] : nullptr;
    };
    if (!ggml_hrx_hc_deferred_shape(m.post, GGML_TYPE_F32, 2048, 4, nt) || m.post->src[3] != nullptr) {
        return "post";
    }
    m.norm = next();
    if (!m.norm || m.norm->op != GGML_OP_RMS_NORM || m.norm->src[0] != m.post ||
        !ggml_hrx_only_used_by(g, m.norm, 1)) {
        return "norm";
    }
    m.mul = next();
    if (!ggml_hrx_hc_deferred_shape(m.mul, GGML_TYPE_F32, 2048, 4, nt) || m.mul->op != GGML_OP_MUL || m.mul->src[0] != m.norm) {
        return "gamma-mul";
    }
    m.gamma = m.mul->src[1];
    if (!ggml_hrx_hc_deferred_shape(m.gamma, GGML_TYPE_F32, 2048, 4)) {
        return "gamma";
    }
    m.inject = next();
    if (!ggml_hrx_hc_deferred_shape(m.inject, GGML_TYPE_F32, 4, nt) || m.inject->op != GGML_OP_MUL_MAT ||
        !ggml_hrx_hc_deferred_shape(m.inject->src[0], GGML_TYPE_Q8_0, 8192, 4)) {
        return "inject";
    }
    m.flat = m.inject->src[1];
    if (!ggml_hrx_hc_deferred_shape(m.flat, GGML_TYPE_F32, 8192, nt) || m.flat->op != GGML_OP_RESHAPE ||
        m.flat->src[0] != m.mul || m.flat->view_src != m.mul || m.flat->view_offs != 0) {
        return "flat";
    }
    m.down = next();
    if (!ggml_hrx_hc_deferred_shape(m.down, GGML_TYPE_F32, 256, nt) || m.down->op != GGML_OP_MUL_MAT ||
        m.down->src[1] != m.flat || !ggml_hrx_hc_deferred_shape(m.down->src[0], GGML_TYPE_Q8_0, 8192, 256) ||
        !ggml_hrx_only_used_by(g, m.down, 1)) {
        return "down";
    }
    m.scale = next();
    if (!ggml_hrx_hc_deferred_shape(m.scale, GGML_TYPE_F32, 256, nt) || m.scale->op != GGML_OP_SCALE ||
        m.scale->src[0] != m.down || ggml_get_op_params_f32(m.scale, 1) != 0.0f ||
        !ggml_hrx_only_used_by(g, m.scale, 1)) {
        return "scale";
    }
    m.silu = next();
    if (!ggml_hrx_hc_deferred_shape(m.silu, GGML_TYPE_F32, 256, nt) || m.silu->op != GGML_OP_UNARY ||
        ggml_get_unary_op(m.silu) != GGML_UNARY_OP_SILU || m.silu->src[0] != m.scale ||
        !ggml_hrx_only_used_by(g, m.silu, 1)) {
        return "silu";
    }
    m.up = next();
    if (!ggml_hrx_hc_deferred_shape(m.up, GGML_TYPE_F32, 8192, nt) || m.up->op != GGML_OP_MUL_MAT ||
        m.up->src[1] != m.silu || !ggml_hrx_hc_deferred_shape(m.up->src[0], GGML_TYPE_Q8_0, 256, 8192) ||
        !ggml_hrx_only_used_by(g, m.up, 1)) {
        return "up";
    }
    m.pre = next();
    if (!ggml_hrx_hc_deferred_shape(m.pre, GGML_TYPE_F32, 2048, nt) || m.pre->op != GGML_OP_DSV4_HC_PRE ||
        ggml_get_op_params_i32(m.pre, 1) == 0) {
        return "pre";
    }
    const ggml_tensor * xp = m.pre->src[0];
    const ggml_tensor * gate = m.pre->src[1];
    if (!ggml_hrx_hc_deferred_shape(xp, GGML_TYPE_F32, 2048, 4, nt) || xp->op != GGML_OP_RESHAPE ||
        xp->src[0] != m.flat || xp->view_src != m.mul || xp->view_offs != 0 ||
        gate->op != GGML_OP_RESHAPE || gate->src[0] != m.up ||
        !ggml_hrx_only_used_by(g, m.mul, 1) || !ggml_hrx_only_used_by(g, m.flat, 3) ||
        !ggml_hrx_only_used_by(g, xp, 1) || !ggml_hrx_only_used_by(g, gate, 1)) {
        return "views";
    }
    m.last = i;
    return nullptr;
}

int ggml_hrx_fuse_dsv4_hc_deferred_census(ggml_backend_hrx_context * ctx, const ggml_cgraph * g, int i, std::vector<int> * absorbed) {
    static const char * mode = std::getenv("GGML_HRX_HC_DEFERRED_CENSUS");
    const ggml_tensor * post = g->nodes[i];
    if (!mode || std::strcmp(mode, "1") != 0 || !absorbed || ctx->npu != nullptr ||
        post->op != GGML_OP_DSV4_HC_POST || post->ne[2] < 256 || post->ne[2] > 32768) {
        return -1;
    }
    ggml_hrx_hc_deferred_match m{};
    const char * cause = ggml_hrx_hc_deferred_find(g, i, m);
    if (cause) {
        std::fprintf(stderr, "hc-deferred,%lld,%s,%s,list=%s|%s|%s|%s|%s|%s|%s|%s,uses=%d|%d\n",
                (long long) post->ne[2], post->name, cause, m.norm ? m.norm->name : "", m.mul ? m.mul->name : "",
                m.inject ? m.inject->name : "", m.down ? m.down->name : "", m.scale ? m.scale->name : "",
                m.silu ? m.silu->name : "", m.up ? m.up->name : "", m.pre ? m.pre->name : "",
                m.mul ? ggml_hrx_use_count(g, m.mul) : -1, m.flat ? ggml_hrx_use_count(g, m.flat) : -1);
        return -1;
    }
    const auto post_alias = [&](const ggml_tensor * dst) { return ggml_hrx_overlap(post, dst); };
    const unsigned alias = (unsigned) post_alias(m.inject) | ((unsigned) post_alias(m.down) << 1) |
                          ((unsigned) post_alias(m.scale) << 2) | ((unsigned) post_alias(m.silu) << 3) |
                          ((unsigned) post_alias(m.pre) << 4);
    std::fprintf(stderr, "hc-deferred,%lld,%s,matched,raw_overlap=%u,rank_overlap=%d\n",
            (long long) post->ne[2], post->name, alias, ggml_hrx_overlap(m.silu,m.pre));
    return -1;
}

static bool ggml_hrx_hc_defer_enabled() {
    static const char * mode = std::getenv("GGML_HRX_HC_DEFERRED_NORM");
    return mode && std::strcmp(mode, "1") == 0;
}

int ggml_hrx_fuse_dsv4_hc_deferred(ggml_backend_hrx_context * ctx, const ggml_cgraph * g, int i, std::vector<int> * absorbed) {
    const ggml_tensor * post = g->nodes[i];
    const int64_t nt = post->ne[2];
    if (!ggml_hrx_hc_defer_enabled() || ctx->npu != nullptr || post->op != GGML_OP_DSV4_HC_POST ||
        nt < 256 || nt > 32768 || std::strcmp(ctx->device->arch->name, "gfx1151") != 0) {
        return -1;
    }
    ggml_hrx_hc_deferred_match m{};
    if (ggml_hrx_hc_deferred_find(g, i, m) != nullptr) {
        return -1;
    }
    const auto * wd = m.down->src[0];
    const auto * wi = m.inject->src[0];
    const auto * wu = m.up->src[0];
    const std::vector<const ggml_tensor *> writes = {post, m.inject, m.down, m.scale, m.silu, m.pre};
    for (const ggml_tensor * buf : {m.gamma, wd, wi, wu}) {
        if (!ggml_hrx_tensor_on_device(buf) || ggml_hrx_offset(buf) % 16 != 0) {
            return -1;
        }
        for (const ggml_tensor * out : writes) {
            if (ggml_hrx_overlap(buf, out)) {
                return -1;
            }
        }
    }
    for (const ggml_tensor * out : writes) {
        if (!ggml_hrx_tensor_on_device(out) || ggml_hrx_offset(out) % 16 != 0 ||
            (out != post && (ggml_hrx_overlap(post, out) ||
                             (out != m.inject && ggml_hrx_overlap(m.inject, out))))) {
            return -1;
        }
    }
    for (const auto & edge : {std::pair{m.down, m.scale}, std::pair{m.scale, m.silu}}) {
        if (ggml_hrx_overlap(edge.first, edge.second) && edge.first->data != edge.second->data) {
            return -1;
        }
    }
    std::vector<int> unused;
    const int inj_index = ggml_hrx_node_index(g, m.inject, m.last - 1, 24);
    const int up_index = ggml_hrx_node_index(g, m.up, m.last - 1, 24);
    if (inj_index < 0 || up_index < 0 ||
        ggml_hrx_fuse_mul_mat_hc_q8_pair(ctx, g, inj_index, &unused) < inj_index ||
        ggml_hrx_fuse_dsv4_hc_q8_up(ctx, g, up_index, &unused) != m.last) {
        return -1;
    }
    const int next = ggml_hrx_next_node(g, m.last);
    const ggml_tensor * cast = next >= 0 ? g->nodes[next] : nullptr;
    if (!ggml_hrx_hc_deferred_shape(cast, GGML_TYPE_F16, 2048, nt) || cast->op != GGML_OP_CPY ||
        cast->src[0] != m.pre || cast->src[1] != cast || !ggml_hrx_tensor_on_device(cast) || ggml_hrx_offset(cast) % 16 ||
        ggml_hrx_overlap(cast, m.pre) || ggml_hrx_overlap(cast, post) || ggml_hrx_overlap(cast, m.inject) ||
        ggml_hrx_overlap(cast, wu) || ggml_hrx_overlap(cast, m.gamma)) {
        cast = nullptr;
    }
    const int last = cast ? next : m.last;
    const bool ragged = nt % 128 != 0;
    ggml_hrx_kernel_desc pair;
    pair.file = "matmul/q8_hc_pair_deferred.loom";
    // gfx1151, Qwen4: two LDS tiles cut 78 pairs from 128 to 123 ms at 4096 tokens and from 37 to 28 ms at 932.
    // Keep two groups per tile below 15 tiles. At 305 tokens one group took 21 ms vs 13 ms with two.
    pair.symbol = nt > 14 * 64 ? "ggml_mul_mat_wmma_q8_hc_pair_invrms_wide" : "ggml_mul_mat_wmma_q8_hc_pair_invrms_reg";
    pair.libs = {"motifs/common.loom", "motifs/float.loom", "motifs/q8_0.loom", "motifs/wmma.loom",
                 "matmul/lib/mm_core.loom", "matmul/lib/mm_wmma.loom"};
    ggml_hrx_kernel_desc up;
    up.file = "fused/dsv4_hc_q8_up_deferred.loom";
    up.symbol = "ggml_dsv4_hc_q8_prefill_up_mix_invrms";
    up.libs = {"motifs/common.loom", "motifs/float.loom", "motifs/q8_0.loom", "motifs/wmma.loom",
               "matmul/lib/mm_core.loom", "matmul/lib/mm_wmma.loom", "matmul/mul_mat_wmma_q8_0.loom",
               "matmul/mul_mat_wmma_bf16.loom", "fused/dsv4_hc.loom"};
    up.config = {{"ggml.dsv4_hc.q8_input_f16", "1"},
                 {"ggml.dsv4_hc.stage_mix", cast ? "1" : "0"},
                 {"ggml.dsv4_hc.q8_tail", ragged ? "1" : "0"}};
    auto * kp = ggml_hrx_get_kernel(ctx->device, pair);
    auto * ku = ggml_hrx_get_kernel(ctx->device, up);
    if (!kp || !ku) {
        return -1;
    }
    std::vector<int> back;
    static const char * expert_mode = std::getenv("GGML_HRX_HC_EXPERT8");
    bool expert = expert_mode && std::strcmp(expert_mode, "1") == 0 &&
        ggml_hrx_fuse_dsv4_hc_post_norm_impl(ctx, g, i, &back, true, true) >= i;
    // GGML_HRX_HC_DEFERRED_ROUTED=1: if an earlier fusion (the MoE combine) owns the routed expert nodes, keep the deferred norm
    // without them. The plan sees free nodes, the run sees the nodes this fusion absorbed.
    static const bool routed = [] { const char * e = std::getenv("GGML_HRX_HC_DEFERRED_ROUTED"); return e && std::strcmp(e, "1") == 0; }();
    if (expert && routed) {
        for (int k : back) {
            expert = expert && (ggml_hrx_fuse_node_free(ctx, k) || (absorbed == nullptr && ggml_hrx_fuse_absorbed(ctx, k)));
        }
    }
    if (!expert) {
        back.clear();
        if (ggml_hrx_fuse_dsv4_hc_post_norm_impl(ctx, g, i, &back, false, true) < i) {
            return -1;
        }
    }
    if (absorbed) {
        absorbed->insert(absorbed->end(), back.begin(), back.end());
        return last;
    }
    const size_t inv_bytes = nt * 4 * sizeof(float);
    const size_t stage_offset = (inv_bytes + 63) & ~size_t(63);
    const size_t stage_bytes = ggml_nelements(m.silu) * sizeof(ggml_fp16_t);
    const auto * scratch = ggml_hrx_scratch(ctx, stage_offset + stage_bytes);
    if (!scratch) {
        return -1;
    }
    const auto slice = [&](size_t offset, size_t size) {
        auto t = *scratch;
        t.data = (char *) scratch->data + offset;
        t.ne[0] = size;
        t.nb[1] = t.nb[2] = t.nb[3] = size;
        return t;
    };
    const auto inv = slice(0, inv_bytes);
    const auto stage = slice(stage_offset, stage_bytes);
    if (ggml_hrx_fuse_dsv4_hc_post_norm_impl(ctx, g, i, nullptr, expert, true, &inv) < i) {
        return -1;
    }
    const std::vector<const ggml_tensor *> pair_writes = {&stage, m.inject};
    ctx->cur_node = m.down;
    ctx->dispatch_writes = &pair_writes;
    bool ok = ggml_hrx_dispatch(ctx, kp, {256, nt, 1},
        {nt, ggml_hrx_hc_bits(ggml_get_op_params_f32(m.scale, 0))}, {wd, wi, post, &stage, m.inject, &inv, m.gamma});
    ctx->dispatch_writes = nullptr;
    ctx->cur_node = m.pre;
    const std::vector<const ggml_tensor *> up_writes = {m.pre, cast};
    ctx->dispatch_writes = cast ? &up_writes : nullptr;
    ok = ok && ggml_hrx_dispatch(ctx, ku, {2048, nt},
        {256, 8192, nt, int64_t(ggml_nbytes(wu) / 2), ggml_hrx_hc_span(m.silu), int64_t(wu->nb[1] / 2),
         256, ggml_hrx_hc_bits(ggml_get_op_params_f32(m.pre, 0)), 2048, 8192, ggml_hrx_hc_span(post),
         2048, ggml_hrx_hc_span(m.pre)},
        {wu, &stage, post, m.pre, &inv, m.gamma, cast ? cast : m.pre});
    ctx->dispatch_writes = nullptr;
    ctx->dispatch_writes = nullptr;
    ctx->cur_node = post;
    if (!ok) {
        GGML_ABORT("%s: failed at nodes %d..%d", __func__, i, m.last);
    }
    return last;
}

// Quantized HC down matvec with SCALE and SILU in the split reduce. Up and PRE stay normal nodes.
int ggml_hrx_fuse_dsv4_hc_q4_down_silu(ggml_backend_hrx_context * ctx, const ggml_cgraph * cgraph, int i, std::vector<int> * absorbed) {
    const ggml_tensor * dn = cgraph->nodes[i];
    if (dn->op != GGML_OP_MUL_MAT || dn->type != GGML_TYPE_F32 || dn->src[0] == nullptr || dn->src[1] == nullptr ||
        !ggml_is_quantized(dn->src[0]->type) || dn->src[1]->type != GGML_TYPE_F32 ||
        dn->ne[0] != GGML_HRX_HC_MIX_LOW_RANK || dn->ne[1] != 1 || dn->ne[2] != 1 || dn->ne[3] != 1 ||
        !ggml_hrx_only_used_by(cgraph, dn, 1)) {
        return -1;
    }
    const ggml_tensor * xn = dn->src[1];
    if (xn->ne[1] != 1 || xn->ne[2] != 1 || xn->ne[3] != 1) {
        return -1;
    }
    int64_t chunk = 0;
    int64_t n_split = 0;
    if (!ggml_hrx_mul_mat_vec_split_plan(ctx->device, dn, &chunk, &n_split)) {
        return -1;
    }
    const int j = ggml_hrx_next_node(cgraph, i);
    const ggml_tensor * sc = j >= 0 ? cgraph->nodes[j] : nullptr;
    if (sc == nullptr || sc->op != GGML_OP_SCALE || sc->src[0] != dn || sc->type != GGML_TYPE_F32 ||
        ggml_get_op_params_f32(sc, 1) != 0.0f || !ggml_hrx_only_used_by(cgraph, sc, 1)) {
        return -1;
    }
    const int m = ggml_hrx_next_node(cgraph, j);
    const ggml_tensor * silu = m >= 0 ? cgraph->nodes[m] : nullptr;
    if (silu == nullptr || silu->op != GGML_OP_UNARY || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU ||
        silu->src[0] != sc || silu->type != GGML_TYPE_F32 || !ggml_hrx_only_used_by(cgraph, silu, 1)) {
        return -1;
    }
    const int q = ggml_hrx_next_node(cgraph, m);
    const ggml_tensor * up = q >= 0 ? cgraph->nodes[q] : nullptr;
    if (up == nullptr || up->op != GGML_OP_MUL_MAT || up->src[1] != silu || up->type != GGML_TYPE_F32 ||
        up->ne[1] != 1 || up->ne[0] % (4 * GGML_HRX_HC) != 0 ||
        !ggml_hrx_hc_quant_weight(up->src[0], GGML_HRX_HC_MIX_LOW_RANK, up->ne[0]) ||
        !ggml_hrx_supports_mul_mat(ctx->device, up) || !ggml_hrx_only_used_by(cgraph, up, 1)) {
        return -1;
    }
    const int64_t n_embd = up->ne[0] / GGML_HRX_HC;
    const int r = ggml_hrx_next_node(cgraph, q);
    const ggml_tensor * post = r >= 0 ? cgraph->nodes[r] : nullptr;
    const bool pre_chain = post != nullptr && post->op == GGML_OP_DSV4_HC_PRE && ggml_get_op_params_i32(post, 1) != 0 &&
                           post->type == GGML_TYPE_F32 && ggml_hrx_supports_dsv4_hc(ctx->device, post);
    // The output head has no PRE: its gate is a plain SIGMOID of the up result.
    const bool sigmoid_chain = post != nullptr && post->op == GGML_OP_UNARY &&
                               ggml_get_unary_op(post) == GGML_UNARY_OP_SIGMOID && post->src[0] == up &&
                               post->type == GGML_TYPE_F32 && ggml_hrx_only_used_by(cgraph, post, 1);
    if (!pre_chain && !sigmoid_chain) {
        return -1;
    }
    int64_t xs[GGML_MAX_DIMS] = {};
    int64_t ds[GGML_MAX_DIMS] = {};
    int64_t ss[GGML_MAX_DIMS];
    int64_t xcs[GGML_MAX_DIMS];
    if (pre_chain) {
        const ggml_tensor * gate = post->src[1];
        if (gate != nullptr && gate->op == GGML_OP_RESHAPE && gate->src[0] == up && ggml_hrx_only_used_by(cgraph, gate, 1)) {
            gate = up;
        }
        const ggml_tensor * xp = post->src[0];
        if (gate != up || xp == nullptr || xp->type != GGML_TYPE_F32 || post->ne[0] != n_embd || post->ne[1] != 1 ||
            xp->ne[0] != n_embd || xp->ne[2] != 1 || !ggml_hrx_hc_strides(xp, xs) || !ggml_hrx_hc_strides(post, ds) ||
            !ggml_hrx_tensor_on_device(xp) || ggml_hrx_overlap(silu, xp)) {
            return -1;
        }
    }
    if (!ggml_hrx_hc_strides(silu, ss) || !ggml_hrx_elem_strides(xn, xcs) || xcs[0] != 1 || ss[0] != 1 ||
        !ggml_hrx_tensor_on_device(xn) || ggml_hrx_overlap(silu, xn) || ggml_hrx_overlap(silu, dn->src[0])) {
        return -1;
    }
    if (absorbed != nullptr) {
        return m;
    }
    const std::vector<const ggml_tensor *> writes = { silu };
    ctx->dispatch_writes = &writes;
    const bool ok = ggml_hrx_mul_mat_vec_split_silu(ctx, dn, silu, chunk, n_split, ss,
                                                    ggml_hrx_hc_bits(ggml_get_op_params_f32(sc, 0)));
    ctx->dispatch_writes = nullptr;
    if (!ok) {
        GGML_ABORT("%s: failed to run nodes %d..%d (%s)", __func__, i, m, silu->name);
    }
    return m;
}

int ggml_hrx_fuse_dsv4_hc_mix(ggml_backend_hrx_context * ctx, const ggml_cgraph * cgraph, int i, std::vector<int> * absorbed) {
    GGML_UNUSED(absorbed);
    const ggml_hrx_tune * tune = ctx->device->tune;
    const ggml_tensor * inj    = cgraph->nodes[i];
    if (inj->op != GGML_OP_MUL_MAT || inj->type != GGML_TYPE_F32 || inj->src[0]->type != GGML_TYPE_BF16) {
        return -1;
    }
    const ggml_tensor * xn = inj->src[1];
    const int64_t       k  = xn->ne[0];
    const int64_t       nt = xn->ne[1];
    // The unfused inject rows must run ggml_mul_mat_vec_f: more K than the vec_xs kernel takes.
    if (xn->type != GGML_TYPE_F32 || xn->ne[2] != 1 || xn->ne[3] != 1 || nt > GGML_HRX_HC_MIX_MAX_COLS || nt > tune->mul_mat_vec[GGML_TYPE_BF16].max_cols ||
        k % 8 != 0 || k <= tune->mul_mat_vec[GGML_TYPE_BF16].xs_max_k || inj->ne[0] != GGML_HRX_HC || inj->ne[1] != nt ||
        !ggml_hrx_hc_mix_weight(inj->src[0], k, GGML_HRX_HC)) {
        return -1;
    }
    const int j = ggml_hrx_next_node(cgraph, i);
    const ggml_tensor * dn = j >= 0 ? cgraph->nodes[j] : nullptr;
    if (dn == nullptr || dn->op != GGML_OP_MUL_MAT || dn->src[1] != xn || dn->type != GGML_TYPE_F32 || dn->ne[1] != nt ||
        !ggml_hrx_hc_mix_weight(dn->src[0], k, GGML_HRX_HC_MIX_LOW_RANK) || !ggml_hrx_only_used_by(cgraph, dn, 1)) {
        return -1;
    }
    const int l = ggml_hrx_next_node(cgraph, j);
    const ggml_tensor * sc = l >= 0 ? cgraph->nodes[l] : nullptr;
    if (sc == nullptr || sc->op != GGML_OP_SCALE || sc->src[0] != dn || sc->type != GGML_TYPE_F32 || ggml_get_op_params_f32(sc, 1) != 0.0f ||
        !ggml_hrx_only_used_by(cgraph, sc, 1)) {
        return -1;
    }
    const int m = ggml_hrx_next_node(cgraph, l);
    const ggml_tensor * silu = m >= 0 ? cgraph->nodes[m] : nullptr;
    if (silu == nullptr || silu->op != GGML_OP_UNARY || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU || silu->src[0] != sc ||
        silu->type != GGML_TYPE_F32 || !ggml_hrx_only_used_by(cgraph, silu, 1)) {
        return -1;
    }
    const int q = ggml_hrx_next_node(cgraph, m);
    const ggml_tensor * up = q >= 0 ? cgraph->nodes[q] : nullptr;
    if (up == nullptr || up->op != GGML_OP_MUL_MAT || up->src[1] != silu || up->type != GGML_TYPE_F32 || up->ne[1] != nt ||
        up->ne[0] % (4 * GGML_HRX_HC) != 0 || !ggml_hrx_hc_mix_weight(up->src[0], GGML_HRX_HC_MIX_LOW_RANK, up->ne[0]) ||
        !ggml_hrx_only_used_by(cgraph, up, 1)) {
        return -1;
    }
    const int64_t n_embd = up->ne[0] / GGML_HRX_HC;
    const int r = ggml_hrx_next_node(cgraph, q);
    const ggml_tensor * pre = r >= 0 ? cgraph->nodes[r] : nullptr;
    if (pre == nullptr || pre->op != GGML_OP_DSV4_HC_PRE || ggml_get_op_params_i32(pre, 1) == 0 || pre->type != GGML_TYPE_F32 ||
        !ggml_hrx_supports_dsv4_hc(ctx->device, pre)) {
        return -1;
    }
    const ggml_tensor * gate = pre->src[1];
    if (gate->op == GGML_OP_RESHAPE && gate->src[0] == up && ggml_hrx_only_used_by(cgraph, gate, 1)) {
        gate = up;
    }
    const ggml_tensor * xp = pre->src[0];
    int64_t xs[GGML_MAX_DIMS];
    int64_t ds[GGML_MAX_DIMS];
    int64_t is[GGML_MAX_DIMS];
    if (gate != up || xp->type != GGML_TYPE_F32 || pre->ne[0] != n_embd || pre->ne[1] != nt || xp->ne[0] != n_embd || xp->ne[2] != nt ||
        !ggml_hrx_hc_strides(xp, xs) || !ggml_hrx_hc_strides(pre, ds) || !ggml_hrx_hc_strides(inj, is) || ds[0] != 1 || is[0] != 1 ||
        !ggml_hrx_tensor_on_device(xn) || !ggml_hrx_tensor_on_device(xp) || ggml_hrx_overlap(pre, xp) || ggml_hrx_overlap(pre, xn) ||
        ggml_hrx_overlap(inj, xn) || ggml_hrx_overlap(inj, pre)) {
        return -1;
    }
    const ggml_tensor * w_inj = inj->src[0];
    const ggml_tensor * w_dn  = dn->src[0];
    const ggml_tensor * w_up  = up->src[0];
    int64_t xcs[GGML_MAX_DIMS];
    if (!ggml_hrx_elem_strides(xn, xcs) || xcs[0] != 1) {
        return -1;
    }
    if (ggml_hrx_offset(w_up) % 16 != 0) {
        return -1;
    }
    if (absorbed != nullptr) {
        return r;
    }
    int64_t wis[GGML_MAX_DIMS];
    int64_t wds[GGML_MAX_DIMS];
    int64_t wus[GGML_MAX_DIMS];
    ggml_hrx_elem_strides(w_inj, wis);
    ggml_hrx_elem_strides(w_dn, wds);
    ggml_hrx_elem_strides(w_up, wus);
    const ggml_tensor * act = ggml_hrx_scratch(ctx, (size_t) (GGML_HRX_HC_MIX_LOW_RANK * nt * sizeof(float)));
    if (act == nullptr) {
        return -1;
    }
    const int64_t act_span = GGML_HRX_HC_MIX_LOW_RANK * nt;

    ggml_hrx_kernel_desc a;
    a.file   = "fused/dsv4_hc_mv.loom";
    a.symbol = "ggml_dsv4_hc_down_inject";
    a.libs   = { "motifs/reduce.loom" };
    a.config = {
        { "ggml.mul_mat.vec_cols", std::to_string(nt) },
        { "ggml.mul_mat.vec_f_lanes", std::to_string(ggml_hrx_mul_mat_vec_f_lanes(k)) },
        { "ggml.dsv4_hc.cols", std::to_string(nt) },
    };
    ggml_hrx_kernel_desc b;
    b.file   = "fused/dsv4_hc_mv.loom";
    b.symbol = "ggml_dsv4_hc_up_mix";
    b.libs   = { "motifs/reduce.loom" };
    b.config = a.config;
    ggml_hrx_kernel * ka = ggml_hrx_get_kernel(ctx->device, a);
    ggml_hrx_kernel * kb = ggml_hrx_get_kernel(ctx->device, b);
    if (ka == nullptr || kb == nullptr) {
        return -1;
    }
    const std::vector<const ggml_tensor *> writes = { inj, pre };
    ctx->dispatch_writes = &writes;
    const int64_t n_rows = GGML_HRX_HC_MIX_LOW_RANK + GGML_HRX_HC;
    bool ok = ggml_hrx_dispatch(ctx, ka, { n_rows, nt, 1 },
        {
            k, GGML_HRX_HC_MIX_LOW_RANK, GGML_HRX_HC, nt, xcs[1], ggml_hrx_hc_span(xn), wds[1], ggml_hrx_hc_span(w_dn), wis[1], ggml_hrx_hc_span(w_inj),
            act_span, is[1], ggml_hrx_hc_span(inj), ggml_hrx_hc_bits(ggml_get_op_params_f32(sc, 0)),
        },
        { w_dn, w_inj, xn, act, inj });
    ok = ok && ggml_hrx_dispatch(ctx, kb, { n_embd / 4 },
        {
            n_embd, wus[1], ggml_hrx_hc_span(w_up), act_span, xs[1], xs[2], ggml_hrx_hc_span(xp), ds[1], ggml_hrx_hc_span(pre),
            ggml_hrx_hc_bits(ggml_get_op_params_f32(pre, 0)),
        },
        { act, w_up, xp, pre });
    ctx->dispatch_writes = nullptr;
    if (!ok) {
        GGML_ABORT("%s: failed to run nodes %d..%d (%s)", __func__, i, r, pre->name);
    }
    return r;
}
