#include "ggml-hrx-ops.h"

#include <climits>
#include <cstring>
#include <string>

// SOFT_MAX, ARGSORT (descending) and its top-k view, GET_ROWS of the probabilities, SUM_ROWS, CLAMP and DIV of the MoE router
// (build_moe_ffn with softmax gating and normalized weights), and a SCALE of the weights if there is one, as one dispatch.
// The kernel writes the k indices (into the view of the ARGSORT result) and the weights. The nodes in between do not run.

static constexpr int64_t GGML_HRX_ROUTER_MAX_EXPERTS = 512;
static constexpr int64_t GGML_HRX_ROUTER_MAX_USED    = 16;

struct ggml_hrx_router_match {
    const ggml_tensor * logits  = nullptr;
    const ggml_tensor * soft    = nullptr;
    const ggml_tensor * ids     = nullptr; // the top-k view of the ARGSORT result
    const ggml_tensor * clamp   = nullptr;
    const ggml_tensor * scale   = nullptr; // SCALE of the weights, or nullptr
    const ggml_tensor * weights = nullptr; // the last node
    int64_t             n_used  = 0;
    int                 last    = -1;
};

// The next node from k on that is not a view, or nullptr. k is its index.
static const ggml_tensor * ggml_hrx_router_next(const ggml_cgraph * g, int & k) {
    while (k < g->n_nodes && ggml_op_is_empty(g->nodes[k]->op)) {
        ++k;
    }
    return k < g->n_nodes ? g->nodes[k] : nullptr;
}

static bool ggml_hrx_router_view_of(const ggml_tensor * t, const ggml_tensor * root) {
    return t != nullptr && (t == root || t->view_src == root);
}

static bool ggml_hrx_router_match_at(const ggml_cgraph * g, int i, ggml_hrx_router_match & mt) {
    const ggml_tensor * soft = g->nodes[i];
    if (soft->op != GGML_OP_SOFT_MAX || soft->src[1] != nullptr || soft->src[2] != nullptr || soft->type != GGML_TYPE_F32 ||
        soft->src[0]->type != GGML_TYPE_F32 || soft->ne[2] != 1 || soft->ne[3] != 1 || soft->ne[0] > GGML_HRX_ROUTER_MAX_EXPERTS) {
        return false;
    }
    float max_bias;
    std::memcpy(&max_bias, (const float *) soft->op_params + 1, sizeof(float));
    int64_t ss[GGML_MAX_DIMS];
    if (max_bias != 0.0f || !ggml_hrx_elem_strides(soft->src[0], ss) || ss[0] != 1 || ggml_nbytes(soft->src[0]) / 4 >= INT_MAX ||
        !ggml_hrx_only_used_by(g, soft, 2)) {
        return false;
    }
    const int64_t n_expert = soft->ne[0];
    const int64_t n_tokens = soft->ne[1];

    int k = i + 1;
    const ggml_tensor * sort = ggml_hrx_router_next(g, k);
    if (sort == nullptr || sort->op != GGML_OP_ARGSORT || sort->src[0] != soft || ggml_get_op_params_i32(sort, 0) != GGML_SORT_ORDER_DESC ||
        !ggml_is_contiguous(sort) || !ggml_hrx_only_used_by(g, sort, 1)) {
        return false;
    }
    k = k + 1;
    const ggml_tensor * rows = ggml_hrx_router_next(g, k);
    if (rows == nullptr || rows->op != GGML_OP_GET_ROWS || rows->type != GGML_TYPE_F32 || !ggml_hrx_only_used_by(g, rows, 1)) {
        return false;
    }
    // The ids are the first n_used values of each row of the sort result.
    const ggml_tensor * ids = rows->src[1];
    const int64_t       n_used = ids != nullptr ? ids->ne[0] : 0;
    if (ids == nullptr || ids->op != GGML_OP_VIEW || ids->view_src != sort || ids->view_offs != 0 || ids->type != GGML_TYPE_I32 ||
        n_used < 1 || n_used > GGML_HRX_ROUTER_MAX_USED || n_used > n_expert || ids->ne[1] != n_tokens || ids->ne[2] != 1 || ids->ne[3] != 1 ||
        ids->nb[0] != sizeof(int32_t) || ids->nb[1] != sort->nb[1] || ggml_nbytes(ids) / 4 >= INT_MAX) {
        return false;
    }
    // The probabilities as [1, n_expert, n_tokens].
    const ggml_tensor * probs = rows->src[0];
    if (!ggml_hrx_router_view_of(probs, soft) || !ggml_is_contiguous(probs) || ggml_nelements(probs) != ggml_nelements(soft) ||
        rows->ne[0] != 1 || rows->ne[1] != n_used || rows->ne[2] != n_tokens || rows->ne[3] != 1) {
        return false;
    }
    k = k + 1;
    const ggml_tensor * sum = ggml_hrx_router_next(g, k);
    if (sum == nullptr || sum->op != GGML_OP_SUM_ROWS || !ggml_hrx_router_view_of(sum->src[0], rows) || sum->src[0]->ne[0] != n_used ||
        !ggml_hrx_only_used_by(g, sum, 1)) {
        return false;
    }
    const ggml_tensor * norm_in = sum->src[0]; // the weights as [n_used, n_tokens]
    k = k + 1;
    const ggml_tensor * clamp = ggml_hrx_router_next(g, k);
    if (clamp == nullptr || clamp->op != GGML_OP_CLAMP || clamp->src[0] != sum || !ggml_hrx_only_used_by(g, clamp, 1)) {
        return false;
    }
    k = k + 1;
    const ggml_tensor * div = ggml_hrx_router_next(g, k);
    if (div == nullptr || div->op != GGML_OP_DIV || div->src[0] != norm_in || div->src[1] != clamp || div->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(div) || div->ne[0] != n_used || div->ne[1] != n_tokens) {
        return false;
    }
    const ggml_tensor * weights = div;
    const ggml_tensor * scale   = nullptr;
    int                 last    = k;
    // A SCALE of the weights (expert_weights_scale), as [1, n_used, n_tokens].
    int                 ks   = k + 1;
    const ggml_tensor * next = ggml_hrx_router_next(g, ks);
    if (next != nullptr && next->op == GGML_OP_SCALE && ggml_hrx_router_view_of(next->src[0], div) && ggml_is_contiguous(next) &&
        ggml_nelements(next) == ggml_nelements(div) && ggml_hrx_only_used_by(g, div, 1)) {
        scale   = next;
        weights = next;
        last    = ks;
    }
    // norm_in is read by the SUM_ROWS and the DIV.
    if (!ggml_hrx_only_used_by(g, norm_in, 2)) {
        return false;
    }
    if (ggml_nbytes(weights) / 4 >= INT_MAX) {
        return false;
    }
    mt.logits  = soft->src[0];
    mt.soft    = soft;
    mt.ids     = ids;
    mt.clamp   = clamp;
    mt.scale   = scale;
    mt.weights = weights;
    mt.n_used  = n_used;
    mt.last    = last;
    return true;
}

static int64_t ggml_hrx_router_bits(float v) {
    uint32_t bits;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
}

int ggml_hrx_fuse_moe_router(ggml_backend_hrx_context * ctx, const ggml_cgraph * cgraph, int i, std::vector<int> * absorbed) {
    ggml_hrx_router_match mt;
    if (cgraph->nodes[i]->op != GGML_OP_SOFT_MAX || !ggml_hrx_router_match_at(cgraph, i, mt)) {
        return -1;
    }
    if (absorbed != nullptr) {
        return mt.last;
    }
    int64_t ss[GGML_MAX_DIMS];
    ggml_hrx_elem_strides(mt.logits, ss);
    uint32_t scale_bits;
    std::memcpy(&scale_bits, mt.soft->op_params, sizeof(scale_bits));
    const int64_t n_expert = mt.soft->ne[0];
    const int64_t n_tokens = mt.soft->ne[1];
    const float   cmin     = ggml_get_op_params_f32(mt.clamp, 0);
    const float   cmax     = ggml_get_op_params_f32(mt.clamp, 1);
    const float   ws       = mt.scale != nullptr ? ggml_get_op_params_f32(mt.scale, 0) : 1.0f;
    const float   wb       = mt.scale != nullptr ? ggml_get_op_params_f32(mt.scale, 1) : 0.0f;

    ggml_hrx_kernel_desc desc;
    desc.file   = "sort/moe_router_f32.loom";
    desc.symbol = "ggml_moe_router_f32";
    desc.config = {
        { "ggml.router.per_lane", std::to_string((n_expert + 63) / 64) },
        { "ggml.router.scale", mt.scale != nullptr ? "1" : "0" },
    };
    ggml_hrx_kernel * kernel = ggml_hrx_get_kernel(ctx->device, desc);
    const std::vector<const ggml_tensor *> writes = { mt.ids, mt.weights };
    ctx->dispatch_writes = &writes;
    const bool ok = ggml_hrx_dispatch(ctx, kernel, { n_tokens },
        {
            n_expert, mt.n_used, ss[1], (int64_t) (ggml_nbytes(mt.logits) / 4), (int64_t) scale_bits,
            (int64_t) (mt.ids->nb[1] / 4), (int64_t) (ggml_nbytes(mt.ids) / 4), mt.n_used, (int64_t) (ggml_nbytes(mt.weights) / 4),
            ggml_hrx_router_bits(cmin), ggml_hrx_router_bits(cmax), ggml_hrx_router_bits(ws), ggml_hrx_router_bits(wb),
        },
        { mt.logits, mt.ids, mt.weights });
    ctx->dispatch_writes = nullptr;
    if (!ok) {
        GGML_ABORT("%s: failed to run node %d (%s)", __func__, i, cgraph->nodes[i]->name);
    }
    return mt.last;
}
