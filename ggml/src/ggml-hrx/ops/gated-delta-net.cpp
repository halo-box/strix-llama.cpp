#include "ggml-hrx-ops.h"

#include <cmath>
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

static ggml_hrx_kernel * ggml_hrx_gdn_kernel(const ggml_backend_hrx_context * ctx, bool cache, bool gather, bool window, bool verify = false) {
    ggml_hrx_kernel_desc desc;
    desc.file   = "ssm/gated_delta_net_f32.loom";
    desc.symbol = "ggml_gated_delta_net_f32";
    desc.config = { { "ggml.gdn.cache", cache ? "1" : "0" }, { "ggml.gdn.gather", gather ? "1" : "0" },
                    { "ggml.gdn.window4", window ? "1" : "0" }, { "ggml.gdn.verify4", verify ? "1" : "0" } };
    return ggml_hrx_get_kernel(ctx->device, desc);
}

// GGML_HRX_GDN_CHUNK=1: one sequence of at least GGML_HRX_GDN_CHUNK_MIN_TOKENS tokens that keeps only the final state runs the
// chunked kernels (ssm/gated_delta_net_chunk.loom, F16 matrix products): prep writes T, P, gc and beta of each 32-token chunk to
// scratch, then split walks the chunks with one workgroup for each head.
// gfx1151, Qwen4-35B-A3B pp4096 (dispatch profile, per GDN layer): prep 0.60 ms + split 1.71 ms with the L2 and gate fusions, against
// 3.12 ms for the window4 scan plus 0.70 ms (q/k L2 norm) and 0.93 ms (gated norm). The 256-token minimum is not tuned.
static constexpr int64_t GGML_HRX_GDN_CHUNK_MIN_TOKENS = 256;
static constexpr int64_t GGML_HRX_GDN_CHUNK_TP_HALVES  = 2304; // T and P (2 x 32 x 32 F16), gc, beta and the q, k inverse norms (4 x 32 F32)

static bool ggml_hrx_gdn_chunk_ok(const ggml_backend_hrx_context * ctx, const ggml_tensor * node, int64_t n_slots) {
    static const bool on = [] {
        const char * env = std::getenv("GGML_HRX_GDN_CHUNK");
        return env != nullptr && std::strcmp(env, "1") == 0;
    }();
    const ggml_tensor * v = node->src[2];
    return on && std::strcmp(ctx->device->arch->name, "gfx1151") == 0 && n_slots == 1 && v->ne[3] == 1 &&
           v->ne[2] >= GGML_HRX_GDN_CHUNK_MIN_TOKENS && ctx->device->arch->matrix_op == GGML_HRX_MATRIX_OP_WMMA_GFX11;
}

// The gated output norm of qwen4exp: out = F16(RMS_NORM(o, eps) * w * sigmoid(z)), rows of 128 values for each head and token.
struct ggml_hrx_gdn_gate {
    const ggml_tensor * z   = nullptr;
    const ggml_tensor * w   = nullptr;
    const ggml_tensor * out = nullptr;
    float               eps = 0.0f;
};

static int64_t ggml_hrx_f32_bits(float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    return (int64_t) bits;
}

// qk_raw != nullptr: q and k are qk_raw[0] and qk_raw[1] before build_gdn_l2_norm, and the kernels normalize them with eps l2_eps.
// gate != nullptr: split writes the gated norm of the outputs to gate->out, and not the outputs to node.
static bool ggml_hrx_gdn_chunk_run(ggml_backend_hrx_context * ctx, const ggml_tensor * node, const ggml_tensor * cache,
                                   const ggml_tensor * gather, const ggml_tensor * const * qk_raw = nullptr, float l2_eps = 0.0f,
                                   const ggml_hrx_gdn_gate * gate = nullptr) {
    const ggml_tensor * q     = qk_raw != nullptr ? qk_raw[0] : node->src[0];
    const ggml_tensor * k     = qk_raw != nullptr ? qk_raw[1] : node->src[1];
    const ggml_tensor * v     = node->src[2];
    const ggml_tensor * g     = node->src[3];
    const ggml_tensor * beta  = node->src[4];
    const ggml_tensor * state = node->src[5];

    const int64_t n_heads  = v->ne[1];
    const int64_t n_tokens = v->ne[2];
    const int64_t n_chunks = (n_tokens + 31) / 32;
    // Qwen4 on gfx1151, pp4096: sharing normalized Q and K between two value heads cut prep plus scan from 62.0 to 58.9 ms.
    // Keep the direct reads for standalone GDN. Without the L2 and gate fusions the extra stores cost more than they save.
    const bool share_qk = qk_raw && gate && n_tokens >= 512 && n_heads == 2 * q->ne[1];
    const int64_t qk_halves = share_qk ? 2 * 32 * 128 * q->ne[1] : 0;
    const int64_t tp_span = n_chunks * (n_heads * GGML_HRX_GDN_CHUNK_TP_HALVES + qk_halves);
    if (tp_span > INT_MAX / 2) {
        return false;
    }
    const char *  l2norm   = qk_raw != nullptr ? "1" : "0";

    int64_t qs[GGML_MAX_DIMS];
    int64_t ks[GGML_MAX_DIMS];
    int64_t vs[GGML_MAX_DIMS];
    ggml_hrx_elem_strides(q, qs);
    ggml_hrx_elem_strides(k, ks);
    ggml_hrx_elem_strides(v, vs);

    const ggml_tensor * tp = ggml_hrx_scratch(ctx, (size_t) tp_span * sizeof(ggml_fp16_t));
    if (tp == nullptr) {
        return false;
    }
    ggml_hrx_kernel_desc prep;
    prep.file   = "ssm/gated_delta_net_chunk.loom";
    prep.symbol = "ggml_gdn_chunk_prep";
    prep.config = { { "ggml.gdn.gather", "0" }, { "ggml.gdn.l2norm", l2norm }, { "ggml.gdn.share_qk", share_qk ? "1" : "0" } };
    if (!ggml_hrx_dispatch(ctx, ggml_hrx_get_kernel(ctx->device, prep), { n_heads },
            {
                n_tokens, n_heads, q->ne[1], qs[1], qs[2], (int64_t) (ggml_nbytes(q) / 4), ks[1], ks[2], (int64_t) (ggml_nbytes(k) / 4),
                (int64_t) (ggml_nbytes(g) / 4), tp_span, ggml_hrx_f32_bits(l2_eps),
            },
            { q, k, g, beta, tp })) {
        return false;
    }

    const ggml_tensor * slots  = cache != nullptr ? cache : node;
    const ggml_tensor * states = gather != nullptr ? gather->src[0] : state;
    const ggml_tensor * rows   = gather != nullptr ? gather->src[1] : state;
    ggml_hrx_kernel_desc split;
    split.file   = "ssm/gated_delta_net_chunk.loom";
    split.symbol = "ggml_gdn_chunk_split";
    split.config = { { "ggml.gdn.gather", gather != nullptr ? "1" : "0" }, { "ggml.gdn.l2norm", l2norm }, { "ggml.gdn.share_qk", share_qk ? "1" : "0" },
                     { "ggml.gdn.gate", gate != nullptr ? "1" : "0" } };
    // Without the gate, z, w and out are bindings that the kernel does not read.
    const ggml_tensor * z   = gate != nullptr ? gate->z : v;
    const ggml_tensor * w   = gate != nullptr ? gate->w : v;
    const ggml_tensor * out = gate != nullptr ? gate->out : node;
    int64_t zs[GGML_MAX_DIMS];
    ggml_hrx_elem_strides(z, zs);
    const int64_t o_s1 = gate != nullptr ? (int64_t) (out->nb[1] / 2) : 128;
    const int64_t o_s2 = gate != nullptr ? (int64_t) (out->nb[2] / 2) : 128;
    return ggml_hrx_dispatch(ctx, ggml_hrx_get_kernel(ctx->device, split), { n_heads },
        {
            n_tokens, n_heads, q->ne[1], qs[1], qs[2], (int64_t) (ggml_nbytes(q) / 4), ks[1], ks[2], (int64_t) (ggml_nbytes(k) / 4),
            vs[1], vs[2], (int64_t) (ggml_nbytes(v) / 4), tp_span,
            (int64_t) (ggml_nbytes(states) / 4), 0, gather != nullptr ? states->ne[1] : 1, gather != nullptr ? ggml_nelements(rows) : 1,
            (int64_t) (ggml_nbytes(slots) / 4), cache != nullptr ? 0 : GGML_HRX_GDN_S * n_heads * n_tokens,
            (int64_t) (ggml_nbytes(node) / 4),
            zs[1], zs[2], (int64_t) (ggml_nbytes(z) / 4), o_s1, o_s2, (int64_t) (ggml_nbytes(out) / 2),
            ggml_hrx_f32_bits(gate != nullptr ? gate->eps : 0.0f),
        },
        { q, k, v, tp, states, rows, slots, node, z, w, out });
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

    if (ggml_hrx_gdn_chunk_ok(ctx, node, n_slots)) {
        return ggml_hrx_gdn_chunk_run(ctx, node, cache, gather);
    }

    int64_t qs[GGML_MAX_DIMS];
    int64_t ks[GGML_MAX_DIMS];
    int64_t vs[GGML_MAX_DIMS];
    ggml_hrx_elem_strides(q, qs);
    ggml_hrx_elem_strides(k, ks);
    ggml_hrx_elem_strides(v, vs);

    const char * mode = std::getenv("GGML_HRX_GDN_WINDOW4");
    const bool window = n_tokens >= 256 && n_seqs == 1 && std::strcmp(ctx->device->arch->name, "gfx1151") == 0 &&
                        mode != nullptr && std::strcmp(mode, "1") == 0;
    static const char * verify_mode = std::getenv("GGML_HRX_GDN_VERIFY4");
    const bool verify = n_tokens == 4 && n_slots == 4 && n_seqs == 1 && std::strcmp(ctx->device->arch->name, "gfx1151") == 0 &&
                        verify_mode && std::strcmp(verify_mode, "1") == 0;
    ggml_hrx_kernel * kernel = ggml_hrx_gdn_kernel(ctx, cache != nullptr, gather != nullptr, window, verify);
    if (kernel == nullptr && (window || verify)) {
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
    const ggml_tensor * qk_raw[2] = { nullptr, nullptr }; // q and k before their L2 norm, which the chunked kernels then apply
    float               l2_eps  = 0.0f;
    int                 norm_nodes[4] = { -1, -1, -1, -1 }; // the RMS_NORM and SCALE nodes of q and k, not run
    ggml_hrx_gdn_gate   gate;                               // gate.out != nullptr: the gated output norm runs in the kernel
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

// GGML_HRX_GDN_CHUNK_L2=1: with the chunked kernels, q and k come from build_gdn_l2_norm (SCALE(RMS_NORM(x, eps / 128), 1 / sqrt(128)),
// used only here). The kernels normalize x themselves: x / sqrt(sum of squares + eps), and the RMS_NORM and SCALE nodes do not run.
static bool ggml_hrx_gdn_l2_match(const ggml_backend_hrx_context * ctx, const ggml_cgraph * g, int i, ggml_hrx_gdn_cache_match & mt) {
    static const bool on = [] {
        const char * env = std::getenv("GGML_HRX_GDN_CHUNK_L2");
        return env != nullptr && std::strcmp(env, "1") == 0;
    }();
    if (!on) {
        return false;
    }
    const ggml_tensor * node = g->nodes[i];
    float eps[2] = {};
    for (int s = 0; s < 2; ++s) {
        const ggml_tensor * sc = node->src[s];
        const ggml_tensor * rn = sc->src[0];
        if (sc->op != GGML_OP_SCALE || rn == nullptr || rn->op != GGML_OP_RMS_NORM || rn->type != GGML_TYPE_F32 ||
            ggml_get_op_params_f32(sc, 0) != 1.0f / sqrtf((float) GGML_HRX_GDN_S) || ggml_get_op_params_f32(sc, 1) != 0.0f ||
            !ggml_hrx_only_used_by(g, sc, 1) || !ggml_hrx_only_used_by(g, rn, 1)) {
            return false;
        }
        const ggml_tensor * x = rn->src[0];
        if (x->type != GGML_TYPE_F32 || !ggml_are_same_shape(x, sc) || x->nb[0] != sizeof(float) || x->nb[1] % 16 != 0 ||
            x->nb[2] % 16 != 0 || x->nb[3] % 16 != 0 || x->view_offs % 16 != 0 || ggml_nbytes(x) >= INT_MAX) {
            return false;
        }
        const int j_sc = ggml_hrx_node_index(g, sc, i - 1, GGML_HRX_GDN_GATHER_MAX_DIST);
        const int j_rn = ggml_hrx_node_index(g, rn, i - 1, GGML_HRX_GDN_GATHER_MAX_DIST);
        // Another fusion must not take them. At run time they are the ones this fusion absorbed.
        if (j_sc < 0 || j_rn < 0 || !(ggml_hrx_fuse_node_free(ctx, j_sc) || ggml_hrx_fuse_absorbed(ctx, j_sc)) ||
            !(ggml_hrx_fuse_node_free(ctx, j_rn) || ggml_hrx_fuse_absorbed(ctx, j_rn))) {
            return false;
        }
        mt.qk_raw[s]           = x;
        mt.norm_nodes[2 * s]     = j_rn;
        mt.norm_nodes[2 * s + 1] = j_sc;
        eps[s] = ggml_get_op_params_f32(rn, 0) * (float) GGML_HRX_GDN_S;
    }
    if (eps[0] != eps[1]) {
        return false;
    }
    mt.l2_eps = eps[0];
    return true;
}

// GGML_HRX_GDN_CHUNK_GATE=1: with the chunked kernels, the 5 nodes that run next after the state copy are the f16 gated output norm
// of qwen4exp (build_norm_gated): CPY(MUL(MUL(RMS_NORM(o), w), SIGMOID(z))) to F16, and o has no other reader. split computes it
// and writes only the F16 rows, the outputs o are not stored.
static bool ggml_hrx_gdn_gate_match(const ggml_cgraph * g, int i, int j, int n_views, ggml_hrx_gdn_cache_match & mt) {
    static const bool on = [] {
        const char * env = std::getenv("GGML_HRX_GDN_CHUNK_GATE");
        return env != nullptr && std::strcmp(env, "1") == 0;
    }();
    if (!on || n_views != 2) {
        return false;
    }
    const ggml_tensor * node = g->nodes[i];
    const int64_t H = node->src[2]->ne[1];
    const int64_t T = node->src[2]->ne[2];
    int idx[5];
    for (int n = 0, k = j; n < 5; ++n) {
        k = ggml_hrx_next_node(g, k);
        if (k < 0) {
            return false;
        }
        idx[n] = k;
    }
    const ggml_tensor * rn = nullptr;
    const ggml_tensor * sg = nullptr;
    for (int n = 0; n < 4; ++n) {
        const ggml_tensor * t = g->nodes[idx[n]];
        if (t->op == GGML_OP_RMS_NORM) {
            rn = t;
        } else if (t->op == GGML_OP_UNARY && ggml_get_unary_op(t) == GGML_UNARY_OP_SIGMOID) {
            sg = t;
        }
    }
    const ggml_tensor * cp = g->nodes[idx[4]];
    const ggml_tensor * m2 = cp->src[0];
    if (rn == nullptr || sg == nullptr || cp->op != GGML_OP_CPY || m2 == nullptr || m2->op != GGML_OP_MUL || m2->src[1] != sg) {
        return false;
    }
    const ggml_tensor * m1 = m2->src[0];
    if (m1->op != GGML_OP_MUL || m1->src[0] != rn) {
        return false;
    }
    bool listed = false;
    for (int n = 0; n < 4; ++n) {
        listed = listed || g->nodes[idx[n]] == m1;
    }
    bool m2_listed = false;
    for (int n = 0; n < 4; ++n) {
        m2_listed = m2_listed || g->nodes[idx[n]] == m2;
    }
    const ggml_tensor * o = rn->src[0];
    const ggml_tensor * w = m1->src[1];
    const ggml_tensor * z = sg->src[0];
    auto shape_ok = [&](const ggml_tensor * t) {
        return t->ne[0] == GGML_HRX_GDN_S && t->ne[1] == H && t->ne[2] == T && t->ne[3] == 1;
    };
    if (!listed || !m2_listed || o->view_src != node || o->view_offs != 0 || !ggml_is_contiguous(o) || !shape_ok(o) ||
        !ggml_hrx_only_used_by(g, o, 1) || !ggml_hrx_only_used_by(g, rn, 1) || !ggml_hrx_only_used_by(g, m1, 1) ||
        !ggml_hrx_only_used_by(g, sg, 1) || !ggml_hrx_only_used_by(g, m2, 1)) {
        return false;
    }
    if (rn->type != GGML_TYPE_F32 || m1->type != GGML_TYPE_F32 || sg->type != GGML_TYPE_F32 || m2->type != GGML_TYPE_F32 ||
        !shape_ok(rn) || !shape_ok(m1) || !shape_ok(m2) || !shape_ok(sg) || !shape_ok(cp)) {
        return false;
    }
    if (w->type != GGML_TYPE_F32 || ggml_nelements(w) != GGML_HRX_GDN_S || !ggml_is_contiguous(w) || ggml_hrx_offset(w) % 16 != 0) {
        return false;
    }
    if (z->type != GGML_TYPE_F32 || !shape_ok(z) || z->nb[0] != sizeof(float) || z->nb[1] % 16 != 0 || z->nb[2] % 16 != 0 ||
        z->view_offs % 16 != 0 || ggml_nbytes(z) >= INT_MAX) {
        return false;
    }
    if (cp->type != GGML_TYPE_F16 || cp->nb[0] != sizeof(ggml_fp16_t) || cp->nb[1] % 16 != 0 || cp->nb[2] % 16 != 0 ||
        cp->view_offs % 16 != 0 || ggml_nbytes(cp) >= INT_MAX || (cp->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
        return false;
    }
    mt.gate.z   = z;
    mt.gate.w   = w;
    mt.gate.out = cp;
    mt.gate.eps = ggml_get_op_params_f32(rn, 0);
    mt.last     = idx[4];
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
    if (!ggml_hrx_gdn_chunk_ok(ctx, node, n_w) || !ggml_hrx_gdn_l2_match(ctx, g, i, mt)) {
        mt.qk_raw[0] = mt.qk_raw[1] = nullptr;
    }
    mt.cpy     = cpy;
    mt.n_slots = n_w;
    mt.s1      = cpy->nb[1] / sizeof(float);
    mt.s2      = n_w > 1 ? cpy->nb[2] / sizeof(float) : 0;
    mt.last    = j;
    if (!ggml_hrx_gdn_chunk_ok(ctx, node, n_w) || !ggml_hrx_gdn_gate_match(g, i, j, n_views, mt)) {
        mt.gate = {};
        mt.last = j;
    }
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
        if (mt.qk_raw[0] != nullptr) {
            absorbed->insert(absorbed->end(), mt.norm_nodes, mt.norm_nodes + 4);
        }
        return mt.last;
    }
    std::vector<const ggml_tensor *> writes = { mt.cpy };
    if (mt.gate.out != nullptr) {
        writes.push_back(mt.gate.out);
    }
    ctx->dispatch_writes = &writes;
    const ggml_tensor * gather = mt.gather >= 0 ? cgraph->nodes[mt.gather] : nullptr;
    const bool chunk = mt.qk_raw[0] != nullptr || mt.gate.out != nullptr;
    const bool ok = chunk ? ggml_hrx_gdn_chunk_run(ctx, cgraph->nodes[i], mt.cpy, gather, mt.qk_raw[0] != nullptr ? mt.qk_raw : nullptr, mt.l2_eps,
                                                   mt.gate.out != nullptr ? &mt.gate : nullptr) :
                            ggml_hrx_gdn_run(ctx, cgraph->nodes[i], mt.cpy, mt.n_slots, mt.s1, mt.s2, gather);
    if (!ok) {
        GGML_ABORT("%s: failed to run node %d (%s)", __func__, i, cgraph->nodes[i]->name);
    }
    ctx->dispatch_writes = nullptr;
    return mt.last;
}
