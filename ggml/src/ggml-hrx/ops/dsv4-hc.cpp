#include "ggml-hrx-ops.h"

#include <climits>
#include <cstring>
#include <string>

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

// POST (identity comb) + RMS_NORM + MUL with the [n_embd, 4] gamma: the next hyper-connection mix reads the norm of the combine.
// The POST output is still stored, the RMS_NORM output is not. The sums run in the order of ops/norm.cpp.
int ggml_hrx_fuse_dsv4_hc_post_norm(ggml_backend_hrx_context * ctx, const ggml_cgraph * cgraph, int i, std::vector<int> * absorbed) {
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
        ggml_hrx_overlap(mul, n) || ggml_hrx_overlap(mul, x) || (ggml_hrx_overlap(mul, res) && !xn_on_res) || ggml_hrx_overlap(mul, gate.raw) ||
        ggml_hrx_overlap(mul, gamma) || ds[1] % 4 != 0 || ds[2] % 4 != 0) {
        return -1;
    }
    if (absorbed != nullptr) {
        absorbed->insert(absorbed->end(), chain.begin(), chain.end());
        return k;
    }

    int64_t xs[GGML_MAX_DIMS];
    int64_t ps[GGML_MAX_DIMS];
    ggml_hrx_elem_strides(x, xs);
    ggml_hrx_elem_strides(gate.raw, ps);
    const int64_t rows = GGML_HRX_HC * n->ne[2];
    const int64_t rows_per_group = tune->norm_wg_size / lanes;
    ggml_hrx_kernel_desc desc;
    desc.file   = "fused/dsv4_hc.loom";
    desc.symbol = "ggml_dsv4_hc_post_norm";
    desc.libs   = { "motifs/reduce.loom" };
    desc.config = ggml_hrx_hc_flags(0, 0, 0, 0, 0, gate.gated);
    desc.config.push_back({ "ggml.norm.wg_size", std::to_string(tune->norm_wg_size) });
    desc.config.push_back({ "ggml.rms_norm.lanes", std::to_string(lanes) });
    desc.config.push_back({ "ggml.rms_norm.vecs", std::to_string(vecs) });
    desc.config.push_back(ggml_hrx_elementwise_wg_config(ctx->device));
    ggml_hrx_kernel * kernel = ggml_hrx_get_kernel(ctx->device, desc);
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
