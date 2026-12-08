#include "ggml-hrx-ops.h"

#include <cstdlib>
#include <cstring>
#include <climits>

static constexpr int64_t GGML_HRX_GDN_S = 128;

bool ggml_hrx_supports_gated_delta_net(const ggml_hrx_device_context * dev, const ggml_tensor * op) {
    GGML_UNUSED(dev);
    const ggml_tensor * q     = op->src[0];
    const ggml_tensor * k     = op->src[1];
    const ggml_tensor * v     = op->src[2];
    const ggml_tensor * g     = op->src[3];
    const ggml_tensor * beta  = op->src[4];
    const ggml_tensor * state = op->src[5];
    for (const ggml_tensor * t : { q, k, v, g, beta, state, op }) {
        if (t == nullptr || t->type != GGML_TYPE_F32) {
            return false;
        }
    }
    const int64_t n_heads  = v->ne[1];
    const int64_t n_kheads = q->ne[1];
    const int64_t n_tokens = v->ne[2];
    const int64_t n_seqs   = v->ne[3];
    // Scalar gate only (no KDA), 128 x 128 states.
    if (v->ne[0] != GGML_HRX_GDN_S || q->ne[0] != GGML_HRX_GDN_S || k->ne[0] != GGML_HRX_GDN_S || g->ne[0] != 1 || beta->ne[0] != 1 ||
        k->ne[1] != n_kheads || n_kheads < 1 || n_heads % n_kheads != 0 || n_heads > 65535 || n_tokens < 1 || n_seqs < 1 ||
        q->ne[2] != n_tokens || k->ne[2] != n_tokens || q->ne[3] != n_seqs || k->ne[3] != n_seqs ||
        g->ne[1] != n_heads || g->ne[2] != n_tokens || g->ne[3] != n_seqs || beta->ne[1] != n_heads || beta->ne[2] != n_tokens ||
        beta->ne[3] != n_seqs || state->ne[0] != GGML_HRX_GDN_S || state->ne[1] != GGML_HRX_GDN_S || state->ne[2] != n_heads ||
        state->ne[3] != n_seqs || ggml_get_op_params_i32(op, 0) < 1) {
        return false;
    }
    if (!ggml_is_contiguous(g) || !ggml_is_contiguous(beta) || !ggml_is_contiguous(state) || !ggml_is_contiguous(op)) {
        return false;
    }
    // The kernel loads 16 values of q and k, and 4 of v, at once.
    for (const ggml_tensor * t : { q, k, v }) {
        if (t->nb[0] != sizeof(float) || t->nb[1] % 16 != 0 || t->nb[2] % 16 != 0 || t->nb[3] % 16 != 0 || t->view_offs % 16 != 0 ||
            ggml_nbytes(t) >= INT_MAX) {
            return false;
        }
    }
    return ggml_nbytes(g) < INT_MAX && ggml_nbytes(state) < INT_MAX && ggml_nbytes(op) < INT_MAX;
}

static ggml_hrx_kernel * ggml_hrx_gdn_kernel(const ggml_backend_hrx_context * ctx, bool cache, bool gather, bool window) {
    ggml_hrx_kernel_desc desc;
    desc.file   = "ssm/gated_delta_net_f32.loom";
    desc.symbol = "ggml_gated_delta_net_f32";
    desc.config = { { "ggml.gdn.cache", cache ? "1" : "0" }, { "ggml.gdn.gather", gather ? "1" : "0" },
                    { "ggml.gdn.window4", window ? "1" : "0" } };
    return ggml_hrx_get_kernel(ctx->device, desc);
}

// cache == nullptr: the state slots go to the end of the node output. Else they go to cache (see the kernel), n_slots of them.
// gather != nullptr: the input state is read from the row gather->src[1] of gather->src[0], and GET_ROWS gather does not run.
static bool ggml_hrx_gdn_run(ggml_backend_hrx_context * ctx, const ggml_tensor * node, const ggml_tensor * cache, int64_t n_slots,
                             int64_t cache_s1, int64_t cache_s2, const ggml_tensor * gather = nullptr) {
    const ggml_tensor * q     = node->src[0];
    const ggml_tensor * k     = node->src[1];
    const ggml_tensor * v     = node->src[2];
    const ggml_tensor * g     = node->src[3];
    const ggml_tensor * beta  = node->src[4];
    const ggml_tensor * state = node->src[5];

    const int64_t n_heads  = v->ne[1];
    const int64_t n_tokens = v->ne[2];
    const int64_t n_seqs   = v->ne[3];

    int64_t qs[GGML_MAX_DIMS];
    int64_t ks[GGML_MAX_DIMS];
    int64_t vs[GGML_MAX_DIMS];
    ggml_hrx_elem_strides(q, qs);
    ggml_hrx_elem_strides(k, ks);
    ggml_hrx_elem_strides(v, vs);

    const char * mode = std::getenv("GGML_HRX_GDN_WINDOW4");
    const bool window = n_tokens >= 256 && n_seqs == 1 && std::strcmp(ctx->device->arch->name, "gfx1151") == 0 &&
                        mode != nullptr && std::strcmp(mode, "1") == 0;
    ggml_hrx_kernel * kernel = ggml_hrx_gdn_kernel(ctx, cache != nullptr, gather != nullptr, window);
    if (kernel == nullptr && window) {
        kernel = ggml_hrx_gdn_kernel(ctx, cache != nullptr, gather != nullptr, false);
    }

    const ggml_tensor * slots  = cache != nullptr ? cache : node;
    const ggml_tensor * states = gather != nullptr ? gather->src[0] : state;
    const ggml_tensor * rows   = gather != nullptr ? gather->src[1] : state;
    return ggml_hrx_dispatch(ctx, kernel, { n_heads, n_seqs },
        {
            n_tokens, n_heads, q->ne[1], n_slots,
            qs[1], qs[2], qs[3], (int64_t) (ggml_nbytes(q) / 4),
            ks[1], ks[2], ks[3], (int64_t) (ggml_nbytes(k) / 4),
            vs[1], vs[2], vs[3], (int64_t) (ggml_nbytes(v) / 4),
            (int64_t) (ggml_nbytes(g) / 4), (int64_t) (ggml_nbytes(states) / 4),
            GGML_HRX_GDN_S * n_heads * n_tokens * n_seqs, GGML_HRX_GDN_S * GGML_HRX_GDN_S * n_heads * n_seqs,
            (int64_t) (ggml_nbytes(node) / 4),
            cache_s1, cache_s2, (int64_t) (ggml_nbytes(slots) / 4),
            gather != nullptr ? states->ne[1] : 1, gather != nullptr ? ggml_nelements(rows) : 1,
        },
        { q, k, v, g, beta, states, node, slots, rows });
}

bool ggml_hrx_op_gated_delta_net(ggml_backend_hrx_context * ctx, const ggml_tensor * node) {
    return ggml_hrx_gdn_run(ctx, node, nullptr, ggml_get_op_params_i32(node, 0), 0, 0);
}

// GATED_DELTA_NET and the CPY of its state slots into the recurrent cache, as build_recurrent_attn emits them. The kernel then
// writes the slots to the cache itself and the CPY does not run.
static constexpr int GGML_HRX_GDN_CACHE_MAX_DIST  = 8;
static constexpr int GGML_HRX_GDN_GATHER_MAX_DIST = 64;

struct ggml_hrx_gdn_cache_match {
    const ggml_tensor * cpy     = nullptr;
    int64_t             n_slots = 0;
    int64_t             s1      = 0; // cache stride of a sequence, in elements
    int64_t             s2      = 0; // cache stride of a slot
    int                 last    = -1;
    int                 gather  = -1; // the GET_ROWS node that gives the input state and is not run, or -1
};

// True if t is a view of node that stays below the state slots of the node output.
static bool ggml_hrx_gdn_view_of_outputs(const ggml_tensor * t, size_t attn_bytes) {
    return t->view_offs + ggml_nbytes(t) <= attn_bytes;
}

// The input state is GET_ROWS(states, ids) of one sequence that only this node reads: the kernel gathers the row itself. The
// slots are written while the row is read, which is safe for one sequence (a lane reads its part of the row before it writes it).
static bool ggml_hrx_gdn_gather_match(const ggml_cgraph * g, int i, ggml_hrx_gdn_cache_match & mt) {
    const ggml_tensor * node  = g->nodes[i];
    const ggml_tensor * state = node->src[5];
    const ggml_tensor * gr    = state->view_src != nullptr ? state->view_src : state;
    const int64_t       D     = GGML_HRX_GDN_S * GGML_HRX_GDN_S * node->src[2]->ne[1];
    if (gr == state || gr->op != GGML_OP_GET_ROWS || node->src[2]->ne[3] != 1 || state->view_offs != 0 || gr->type != GGML_TYPE_F32 ||
        gr->ne[0] != D || gr->ne[1] != 1 || gr->ne[2] != 1 || gr->ne[3] != 1 || (gr->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
        return false;
    }
    const ggml_tensor * states = gr->src[0];
    const ggml_tensor * ids    = gr->src[1];
    if (states == nullptr || ids == nullptr || states->type != GGML_TYPE_F32 || !ggml_is_contiguous(states) || states->ne[0] != D ||
        states->ne[2] != 1 || states->ne[3] != 1 || ggml_nbytes(states) >= INT_MAX || ids->type != GGML_TYPE_I32 || ggml_nelements(ids) < 1) {
        return false;
    }
    const int j = ggml_hrx_node_index(g, gr, i - 1, GGML_HRX_GDN_GATHER_MAX_DIST);
    if (j < 0) {
        return false;
    }
    // Nothing but this node reads the row, and nothing between the GET_ROWS and this node writes the states or the ids.
    for (int k = j + 1; k < g->n_nodes; ++k) {
        const ggml_tensor * t = g->nodes[k];
        if (k != i && !ggml_op_is_empty(t->op) && !ggml_is_empty(t)) {
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                if (t->src[s] != nullptr && (t->src[s] == gr || t->src[s]->view_src == gr)) {
                    return false;
                }
            }
            if (k < i && (ggml_hrx_overlap(t, states) || ggml_hrx_overlap(t, ids))) {
                return false;
            }
        }
    }
    mt.gather = j;
    return true;
}

static bool ggml_hrx_gdn_cache_match_at(const ggml_backend_hrx_context * ctx, const ggml_cgraph * g, int i, ggml_hrx_gdn_cache_match & mt) {
    const ggml_tensor * node = g->nodes[i];
    if (node->op != GGML_OP_GATED_DELTA_NET || !ggml_hrx_supports_gated_delta_net(ctx->device, node)) {
        return false;
    }
    const int64_t D          = GGML_HRX_GDN_S * GGML_HRX_GDN_S * node->src[2]->ne[1];
    const int64_t n_tokens   = node->src[2]->ne[2];
    const int64_t n_seqs     = node->src[2]->ne[3];
    const int64_t K          = ggml_get_op_params_i32(node, 0);
    const size_t  attn_bytes = (size_t) (GGML_HRX_GDN_S * node->src[2]->ne[1] * n_tokens * n_seqs) * sizeof(float);

    int j = -1;
    for (int k = i + 1; k < g->n_nodes && k <= i + GGML_HRX_GDN_CACHE_MAX_DIST && j < 0; ++k) {
        const ggml_tensor * t = g->nodes[k];
        if (t->op == GGML_OP_CPY && t->src[0] != nullptr && t->src[0]->view_src == node) {
            j = k;
        } else if (!ggml_op_is_empty(t->op)) {
            return false;
        }
    }
    if (j < 0) {
        return false;
    }
    const ggml_tensor * cpy = g->nodes[j];
    const ggml_tensor * src = cpy->src[0];
    if (src->type != GGML_TYPE_F32 || cpy->type != GGML_TYPE_F32 || src->view_offs != attn_bytes || ggml_nelements(src) % (D * n_seqs) != 0) {
        return false;
    }
    const int64_t n_w = ggml_nelements(src) / (D * n_seqs);
    if (n_w < 1 || n_w > K || n_w > n_tokens || ggml_nelements(cpy) != ggml_nelements(src)) {
        return false;
    }
    // Slot w of sequence b starts at (w * n_seqs + b) * D in both views. The cache view has the same logical shape.
    const bool src_ok = n_w == 1 ? ggml_is_contiguous(src) :
        src->ne[0] == D && src->ne[1] == n_seqs && src->ne[2] == n_w && src->ne[3] == 1 && src->nb[0] == sizeof(float) &&
        src->nb[1] == (size_t) D * sizeof(float) && src->nb[2] == (size_t) (D * n_seqs) * sizeof(float);
    const bool dst_ok = cpy->ne[0] == D && cpy->ne[1] == n_seqs && cpy->ne[2] == n_w && cpy->ne[3] == 1 && cpy->nb[0] == sizeof(float) &&
        cpy->nb[1] % 16 == 0 && (n_w == 1 || cpy->nb[2] % 16 == 0) && cpy->view_offs % 16 == 0 && ggml_nbytes(cpy) < INT_MAX;
    if (!src_ok || !dst_ok) {
        return false;
    }
    // Nothing else reads the state slots of the node output: its readers are views, and each view other than src stays below the slots.
    int n_views = 0;
    for (int k = i + 1; k < g->n_nodes; ++k) {
        const ggml_tensor * t = g->nodes[k];
        if (t->view_src == node && ggml_op_is_empty(t->op)) {
            ++n_views;
            if (t != src && !ggml_hrx_gdn_view_of_outputs(t, attn_bytes)) {
                return false;
            }
        }
    }
    if (ggml_hrx_use_count(g, node) != n_views) {
        return false;
    }
    // The kernel writes the slots while other waves still read their input state.
    for (int s = 0; s < 5; ++s) {
        if (ggml_hrx_overlap(node->src[s], cpy)) {
            return false;
        }
    }
    const ggml_tensor * state = node->src[5];
    if (ggml_hrx_overlap(state, cpy) &&
        !(state->data == cpy->data && (n_seqs == 1 || state->nb[3] == cpy->nb[1]) && (n_w == 1 || cpy->nb[2] >= (size_t) (D * n_seqs) * sizeof(float)))) {
        return false;
    }
    // Keep GET_ROWS if the gather kernel is unavailable.
    if (ggml_hrx_gdn_gather_match(g, i, mt) && ggml_hrx_gdn_kernel(ctx, true, true, false) == nullptr) {
        mt.gather = -1;
    }
    mt.cpy     = cpy;
    mt.n_slots = n_w;
    mt.s1      = cpy->nb[1] / sizeof(float);
    mt.s2      = n_w > 1 ? cpy->nb[2] / sizeof(float) : 0;
    mt.last    = j;
    return true;
}

int ggml_hrx_fuse_gated_delta_net_cache(ggml_backend_hrx_context * ctx, const ggml_cgraph * cgraph, int i, std::vector<int> * absorbed) {
    ggml_hrx_gdn_cache_match mt;
    if (cgraph->nodes[i]->op != GGML_OP_GATED_DELTA_NET || !ggml_hrx_gdn_cache_match_at(ctx, cgraph, i, mt)) {
        return -1;
    }
    if (absorbed != nullptr) {
        if (mt.gather >= 0) {
            absorbed->push_back(mt.gather);
        }
        return mt.last;
    }
    const std::vector<const ggml_tensor *> writes = { mt.cpy };
    ctx->dispatch_writes = &writes;
    if (!ggml_hrx_gdn_run(ctx, cgraph->nodes[i], mt.cpy, mt.n_slots, mt.s1, mt.s2, mt.gather >= 0 ? cgraph->nodes[mt.gather] : nullptr)) {
        GGML_ABORT("%s: failed to run node %d (%s)", __func__, i, cgraph->nodes[i]->name);
    }
    ctx->dispatch_writes = nullptr;
    return mt.last;
}
