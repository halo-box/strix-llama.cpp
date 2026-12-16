#include "ggml-hrx-ops.h"

#include <climits>
#include <cstring>

// The convolution of a gated delta net layer for up to 16 tokens, as qwen4exp builds it: x = CONCAT(past, transposed cur),
// the store of the new conv state (CPY of the last window, or SET_ROWS of the windows into the rollback slots), SSM_CONV and SILU.
// One kernel runs all of it from SSM_CONV on. The nodes before it are absorbed: the CONCAT, the store, the slot order (ARANGE,
// SCALE, CAST) and a GET_ROWS that gathers the past from the rows of the cache.
static constexpr int64_t GGML_HRX_GCONV_MAX_TOKENS = 16;
static constexpr int     GGML_HRX_GCONV_MAX_DIST   = 64;

struct ggml_hrx_gconv_match {
    const ggml_tensor * x       = nullptr; // CONCAT
    const ggml_tensor * conv    = nullptr;
    const ggml_tensor * silu    = nullptr;
    const ggml_tensor * store   = nullptr; // SET_ROWS or CPY
    const ggml_tensor * gather  = nullptr; // GET_ROWS that gives the past, or nullptr
    int64_t             n_win   = 0;       // windows that are stored
    int64_t             st_s1   = 0;       // store strides of a slot and of a sequence, in elements
    int64_t             st_s2   = 0;
    int                 last    = -1;
    std::vector<int>    absorbed;
};

// F32 with strides that are whole elements and the 32-bit spans that the kernel uses.
static bool ggml_hrx_gconv_f32(const ggml_tensor * t) {
    return t != nullptr && t->type == GGML_TYPE_F32 && t->nb[0] % sizeof(float) == 0 && t->nb[1] % sizeof(float) == 0 &&
           t->nb[2] % sizeof(float) == 0 && t->nb[3] % sizeof(float) == 0 && ggml_nbytes(t) < INT_MAX;
}

// Nothing but the nodes a and b (or empty ones) reads t or a view of t, from node k on.
static bool ggml_hrx_gconv_read_by(const ggml_cgraph * g, int k, const ggml_tensor * t, const ggml_tensor * a, const ggml_tensor * b) {
    for (int j = k + 1; j < g->n_nodes; ++j) {
        const ggml_tensor * n = g->nodes[j];
        if (n == a || n == b || ggml_op_is_empty(n->op) || ggml_is_empty(n)) {
            continue;
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (n->src[s] != nullptr && (n->src[s] == t || n->src[s]->view_src == t)) {
                return false;
            }
        }
    }
    return true;
}

// order = VIEW(CAST(SCALE(ARANGE(0, K, 1), -1, K - 1)), from K - Kw): the slots Kw - 1 ... 0. Adds the nodes that make it to absorbed.
static bool ggml_hrx_gconv_slot_order(const ggml_cgraph * g, int i, const ggml_tensor * order, int64_t K, int64_t Kw, std::vector<int> & absorbed) {
    const ggml_tensor * cast  = order->view_src;
    const ggml_tensor * scale = cast != nullptr ? cast->src[0] : nullptr;
    const ggml_tensor * range = scale != nullptr ? scale->src[0] : nullptr;
    if (order->op != GGML_OP_VIEW || order->type != GGML_TYPE_I32 || order->ne[0] != Kw || order->view_offs != (size_t) (K - Kw) * sizeof(int32_t) ||
        cast == nullptr || cast->op != GGML_OP_CPY || cast->type != GGML_TYPE_I32 || cast->ne[0] != K || scale == nullptr ||
        scale->op != GGML_OP_SCALE || range == nullptr || range->op != GGML_OP_ARANGE || range->ne[0] != K) {
        return false;
    }
    float r[3];
    float s[2];
    memcpy(r, range->op_params, sizeof(r));
    memcpy(s, scale->op_params, sizeof(s));
    if (r[0] != 0.0f || r[1] != (float) K || r[2] != 1.0f || s[0] != -1.0f || s[1] != (float) (K - 1)) {
        return false;
    }
    // the CAST is a CPY into itself: its second use
    if (cast->src[1] != cast || !ggml_hrx_only_used_by(g, order, 1) || !ggml_hrx_only_used_by(g, cast, 2) || !ggml_hrx_only_used_by(g, scale, 1) ||
        !ggml_hrx_only_used_by(g, range, 1)) {
        return false;
    }
    for (const ggml_tensor * t : { cast, scale, range }) {
        const int k = ggml_hrx_node_index(g, t, i - 1, GGML_HRX_GCONV_MAX_DIST);
        if (k < 0) {
            return false;
        }
        absorbed.push_back(k);
    }
    return true;
}

static bool ggml_hrx_gconv_match_at(const ggml_cgraph * g, int i, ggml_hrx_gconv_match & m) {
    const ggml_tensor * conv = g->nodes[i];
    const ggml_tensor * x    = conv->src[0];
    const ggml_tensor * w    = conv->src[1];
    if (conv->op != GGML_OP_SSM_CONV || x == nullptr || x->op != GGML_OP_CONCAT || ggml_get_op_params_i32(x, 0) != 0 || !ggml_is_contiguous(x) ||
        (x->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || x->type != GGML_TYPE_F32) {
        return false;
    }
    const ggml_tensor * past = x->src[0];
    const ggml_tensor * cur  = x->src[1];
    const int64_t       n    = cur->ne[0];
    const int64_t       C    = cur->ne[1];
    const int64_t       S    = cur->ne[2];
    if (!ggml_hrx_gconv_f32(past) || !ggml_hrx_gconv_f32(cur) || !ggml_hrx_gconv_f32(w) || past->nb[0] != sizeof(float) || w->nb[0] != sizeof(float) || n < 1 || n > GGML_HRX_GCONV_MAX_TOKENS || C % 4 != 0 ||
        C * S >= INT_MAX || cur->ne[3] != 1 || cur->nb[1] != sizeof(float) || past->ne[0] != 3 || past->ne[1] != C || past->ne[2] != S ||
        past->ne[3] != 1 || past->nb[1] != 3 * sizeof(float) || w->ne[0] != 4 || w->ne[1] != C || w->ne[2] != 1 || w->ne[3] != 1 ||
        x->ne[0] != 3 + n || conv->type != GGML_TYPE_F32 || !ggml_is_contiguous(conv) || conv->ne[0] != C || conv->ne[1] != n || conv->ne[2] != S) {
        return false;
    }
    // SILU of the conv output, the next node that runs
    const int k_silu = ggml_hrx_next_node(g, i);
    const ggml_tensor * silu = k_silu >= 0 ? g->nodes[k_silu] : nullptr;
    if (silu == nullptr || silu->op != GGML_OP_UNARY || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU || silu->src[0] != conv ||
        silu->type != GGML_TYPE_F32 || !ggml_is_contiguous(silu) || !ggml_are_same_shape(silu, conv) || !ggml_hrx_only_used_by(g, conv, 1)) {
        return false;
    }
    if (ggml_hrx_overlap(cur, silu) &&
        !(cur->data == silu->data && (n == 1 || cur->nb[0] == silu->nb[1]) && (S == 1 || cur->nb[2] == silu->nb[2]))) {
        return false;
    }
    const int k_x = ggml_hrx_node_index(g, x, i - 1, GGML_HRX_GCONV_MAX_DIST);
    if (k_x < 0) {
        return false;
    }
    // The store: the one node other than the SSM_CONV that reads x.
    int k_store = -1;
    for (int k = k_x + 1; k < i; ++k) {
        const ggml_tensor * t = g->nodes[k];
        if ((t->op == GGML_OP_SET_ROWS && t->src[0]->view_src == x) || (t->op == GGML_OP_CPY && t->src[0]->view_src == x)) {
            if (k_store >= 0) {
                return false;
            }
            k_store = k;
        }
    }
    if (k_store < 0 || !ggml_hrx_gconv_read_by(g, k_x, x, conv, g->nodes[k_store])) {
        return false;
    }
    // x itself is read by nothing else, so the views of it that the store reads are its only other readers
    const ggml_tensor * store = g->nodes[k_store];
    if (!ggml_hrx_gconv_f32(store) || store->nb[0] != sizeof(float)) {
        return false;
    }
    std::vector<int> absorbed = { k_x, k_store };
    if (store->op == GGML_OP_SET_ROWS) {
        const ggml_tensor * windows = store->src[0];
        const ggml_tensor * order   = store->src[1];
        const int64_t       K       = store->ne[1];
        const int64_t       Kw      = windows->ne[1];
        if (store->ne[0] != 3 || store->ne[2] != C || store->ne[3] != S || store->nb[2] != 3 * sizeof(float) || windows->type != GGML_TYPE_F32 ||
            windows->ne[0] != 3 || windows->ne[2] != C || windows->ne[3] != S || windows->nb[0] != sizeof(float) || windows->nb[1] != sizeof(float) ||
            windows->nb[2] != x->nb[1] || windows->nb[3] != x->nb[2] || Kw < 1 || Kw > n || Kw > K || order == nullptr || order->ne[0] != Kw ||
            windows->view_offs != (size_t) (n - Kw + 1) * sizeof(float) || windows->view_src != x ||
            !ggml_hrx_gconv_slot_order(g, i, order, K, Kw, absorbed)) {
            return false;
        }
        m.n_win = Kw;
        m.st_s1 = (int64_t) (store->nb[1] / sizeof(float));
        m.st_s2 = (int64_t) (store->nb[3] / sizeof(float));
    } else {
        const ggml_tensor * last = store->src[0];
        if (last->type != GGML_TYPE_F32 || last->ne[0] != 3 || last->ne[1] != C || last->ne[2] != S || last->nb[0] != sizeof(float) || last->nb[1] != x->nb[1] ||
            last->nb[2] != x->nb[2] || last->view_offs != (size_t) n * sizeof(float) || store->ne[0] != 3 * C || store->ne[1] != S || store->ne[2] != 1 ||
            store->nb[0] != sizeof(float)) {
            return false;
        }
        m.n_win = 1;
        m.st_s1 = 0;
        m.st_s2 = (int64_t) (store->nb[1] / sizeof(float));
    }
    // The past: a gather of one row (GET_ROWS that nothing else reads), or tensor data. A cache row that the store overwrites is the
    // one that the lane reads first.
    const ggml_tensor * root = past->view_src != nullptr ? past->view_src : past;
    if (root->op == GGML_OP_GET_ROWS && root != past) {
        const ggml_tensor * states = root->src[0];
        const ggml_tensor * ids    = root->src[1];
        const int           k_g    = ggml_hrx_node_index(g, root, k_x - 1, GGML_HRX_GCONV_MAX_DIST);
        if (S != 1 || k_g < 0 || past->view_offs != 0 || root->type != GGML_TYPE_F32 || root->ne[0] != 3 * C || (root->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
            states == nullptr || !ggml_hrx_gconv_f32(states) || !ggml_is_contiguous(states) || states->ne[0] != 3 * C || states->ne[2] != 1 ||
            states->ne[3] != 1 || ids == nullptr || ids->type != GGML_TYPE_I32 || ggml_nelements(ids) < 1 || !ggml_hrx_gconv_read_by(g, k_g, root, x, nullptr)) {
            return false;
        }
        for (int k = k_g + 1; k < i; ++k) {
            const ggml_tensor * t = g->nodes[k];
            if (k != k_store && !ggml_op_is_empty(t->op) && !ggml_is_empty(t) && (ggml_hrx_overlap(t, states) || ggml_hrx_overlap(t, ids))) {
                return false;
            }
        }
        m.gather = root;
        absorbed.push_back(k_g);
    } else if (ggml_hrx_overlap(past, store) &&
               !(past->data == store->data && (S == 1 || past->nb[2] == (size_t) m.st_s2 * sizeof(float)))) {
        return false;
    }
    for (int k : absorbed) {
        if (k >= i) {
            return false;
        }
    }
    m.x        = x;
    m.conv     = conv;
    m.silu     = silu;
    m.store    = store;
    m.last     = k_silu;
    m.absorbed = absorbed;
    return true;
}

static ggml_hrx_kernel * ggml_hrx_gconv_kernel(ggml_backend_hrx_context * ctx, const ggml_hrx_gconv_match & m) {
    ggml_hrx_kernel_desc desc;
    desc.file   = "ssm/gdn_conv_f32.loom";
    desc.symbol = "ggml_gdn_conv_f32";
    desc.config = { { "ggml.elementwise.wg_size", "64" }, { "ggml.gdn_conv.gather", m.gather != nullptr ? "1" : "0" } };
    return ggml_hrx_get_kernel(ctx->device, desc);
}

static bool ggml_hrx_gconv_run(ggml_backend_hrx_context * ctx, const ggml_hrx_gconv_match & m) {
    const ggml_tensor * x     = m.x;
    const ggml_tensor * past  = x->src[0];
    const ggml_tensor * cur   = x->src[1];
    const ggml_tensor * w     = m.conv->src[1];
    const ggml_tensor * pbuf  = m.gather != nullptr ? m.gather->src[0] : past;
    const ggml_tensor * rows  = m.gather != nullptr ? m.gather->src[1] : past;
    const int64_t       C     = cur->ne[1];
    const int64_t       S     = cur->ne[2];
    const int64_t       past_s2 = m.gather != nullptr ? pbuf->ne[0] : (int64_t) (past->nb[2] / sizeof(float));
    return ggml_hrx_dispatch(ctx, ggml_hrx_gconv_kernel(ctx, m), { C * S },
        {
            C * S, C, cur->ne[0], m.n_win,
            past_s2, (int64_t) (ggml_nbytes(pbuf) / 4),
            (int64_t) (cur->nb[0] / 4), (int64_t) (cur->nb[2] / 4), (int64_t) (ggml_nbytes(cur) / 4),
            (int64_t) (w->nb[1] / 4), (int64_t) (ggml_nbytes(w) / 4),
            (int64_t) (ggml_nbytes(m.silu) / 4),
            m.st_s1, m.st_s2, (int64_t) (ggml_nbytes(m.store) / 4),
            m.gather != nullptr ? pbuf->ne[1] : 1, m.gather != nullptr ? ggml_nelements(rows) : 1,
        },
        { pbuf, cur, w, m.silu, m.store, rows });
}

int ggml_hrx_fuse_gdn_conv(ggml_backend_hrx_context * ctx, const ggml_cgraph * cgraph, int i, std::vector<int> * absorbed) {
    ggml_hrx_gconv_match m;
    if (cgraph->nodes[i]->op != GGML_OP_SSM_CONV || !ggml_hrx_gconv_match_at(cgraph, i, m)) {
        return -1;
    }
    if (absorbed != nullptr) {
        if (ggml_hrx_gconv_kernel(ctx, m) == nullptr) {
            return -1;
        }
        absorbed->insert(absorbed->end(), m.absorbed.begin(), m.absorbed.end());
        return m.last;
    }
    const std::vector<const ggml_tensor *> writes = { m.silu, m.store };
    ctx->dispatch_writes = &writes;
    const bool ok = ggml_hrx_gconv_run(ctx, m);
    ctx->dispatch_writes = nullptr;
    if (!ok) {
        GGML_ABORT("%s: failed to run node %d (%s)", __func__, i, cgraph->nodes[i]->name);
    }
    return m.last;
}

struct ggml_hrx_gdn_panel_match {
    ggml_tensor *       past  = nullptr;
    const ggml_tensor * taps  = nullptr;
    const ggml_tensor * state = nullptr;
    const ggml_tensor * silu  = nullptr;
    int                 last  = -1;
};

static bool ggml_hrx_gdn_panel_match_at(const ggml_backend_hrx_context * ctx, const ggml_cgraph * g, int i, ggml_hrx_gdn_panel_match & m) {
    const ggml_tensor * mm = g->nodes[i];
    if ((mm->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || !ggml_hrx_gdn_panel_mul_mat_ok(ctx->device, mm) || !ggml_hrx_only_used_by(g, mm, 1)) {
        return false;
    }
    const int64_t C = mm->ne[0];
    const int64_t n = mm->ne[1];
    const int k_x = ggml_hrx_next_node(g, i);
    const ggml_tensor * x = k_x >= 0 ? g->nodes[k_x] : nullptr;
    if (x == nullptr || x->op != GGML_OP_CONCAT || ggml_get_op_params_i32(x, 0) != 0 ||
        !ggml_hrx_gconv_f32(x) || !ggml_is_contiguous(x) || x->ne[0] != n + 3 || x->ne[1] != C || x->ne[2] != 1 || x->ne[3] != 1) {
        return false;
    }
    const ggml_tensor * cur  = x->src[1];
    ggml_tensor *       past = x->src[0];
    const ggml_tensor * qkv  = cur->src[0];
    if (!ggml_hrx_gconv_f32(past) || !ggml_is_contiguous(past) || past->ne[0] != 3 || past->ne[1] != C ||
        past->ne[2] != 1 || past->ne[3] != 1 || cur->op != GGML_OP_TRANSPOSE || cur->view_src != mm || qkv == nullptr ||
        qkv->op != GGML_OP_RESHAPE || qkv->src[0] != mm || qkv->view_src != mm || cur->view_offs != 0 ||
        cur->ne[0] != n || cur->ne[1] != C || cur->ne[2] != 1 || cur->ne[3] != 1 || cur->nb[0] != mm->nb[1] ||
        cur->nb[1] != sizeof(float) || !ggml_hrx_only_used_by(g, qkv, 1) || !ggml_hrx_only_used_by(g, cur, 1)) {
        return false;
    }
    const int k_store = ggml_hrx_next_node(g, k_x);
    const int k_conv  = k_store >= 0 ? ggml_hrx_next_node(g, k_store) : -1;
    const int k_silu  = k_conv >= 0 ? ggml_hrx_next_node(g, k_conv) : -1;
    if (k_silu < 0) {
        return false;
    }
    const ggml_tensor * store = g->nodes[k_store];
    const ggml_tensor * conv  = g->nodes[k_conv];
    const ggml_tensor * silu  = g->nodes[k_silu];
    const ggml_tensor * last  = store->src[0];
    const ggml_tensor * taps  = conv->src[1];
    if (store->op != GGML_OP_CPY || last == nullptr || last->op != GGML_OP_VIEW || last->src[0] != x ||
        last->view_src != x || last->view_offs != (size_t) n * sizeof(float) || last->type != GGML_TYPE_F32 ||
        last->ne[0] != 3 || last->ne[1] != C || last->ne[2] != 1 || last->ne[3] != 1 ||
        last->nb[0] != sizeof(float) || last->nb[1] != x->nb[1] || !ggml_hrx_only_used_by(g, x, 2) ||
        !ggml_hrx_only_used_by(g, last, 1) || !ggml_hrx_gconv_f32(store) || !ggml_is_contiguous(store) ||
        store->ne[0] != 3 * C || store->ne[1] != 1 || store->ne[2] != 1 || store->ne[3] != 1 ||
        conv->op != GGML_OP_SSM_CONV || conv->src[0] != x || !ggml_hrx_only_used_by(g, conv, 1) ||
        !ggml_hrx_gconv_f32(taps) || !ggml_is_contiguous(taps) || taps->ne[0] != 4 || taps->ne[1] != C ||
        taps->ne[2] != 1 || taps->ne[3] != 1 || silu->op != GGML_OP_UNARY ||
        ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU || silu->src[0] != conv || !ggml_hrx_gconv_f32(silu) ||
        !ggml_is_contiguous(silu) || !ggml_are_same_shape(silu, mm)) {
        return false;
    }
    if (!ggml_hrx_gconv_read_by(g, i, mm, x, nullptr) || !ggml_hrx_gconv_read_by(g, k_x, x, store, conv)) {
        return false;
    }
    // Fold CONT(PERMUTE(RESHAPE(silu))) only for the head-major scan layout.
    int end = k_silu;
    const int next = ggml_hrx_next_node(g, k_silu);
    const auto * dst = next >= 0 ? g->nodes[next] : nullptr;
    if (mm->src[1]->type == GGML_TYPE_F16 && dst && dst->op == GGML_OP_CONT && dst->src[0] &&
        dst->type == GGML_TYPE_F32 && ggml_is_contiguous(dst) &&
        dst->ne[0] == 128 && dst->ne[1] == n && dst->ne[2] == 64 && dst->ne[3] == 1) {
        const auto * perm = dst->src[0];
        const auto * flat = perm->src[0];
        if (perm->op == GGML_OP_PERMUTE && perm->view_src == silu && perm->view_offs == 0 &&
            ggml_are_same_shape(perm, dst) && perm->nb[0] == sizeof(float) && perm->nb[1] == 8192 * sizeof(float) &&
            perm->nb[2] == 128 * sizeof(float) && flat && flat->op == GGML_OP_RESHAPE && flat->src[0] == silu &&
            ggml_hrx_only_used_by(g, silu, 1) && ggml_hrx_only_used_by(g, flat, 1) && ggml_hrx_only_used_by(g, perm, 1)) {
            end = next;
            silu = dst;
        }
    }
    const ggml_tensor * live[] = { mm->src[0], mm->src[1], taps, store };
    for (const ggml_tensor * t : live) {
        if (ggml_hrx_overlap(silu, t)) {
            return false;
        }
    }
    if (ggml_hrx_overlap(silu, past) && (mm->src[0]->type != GGML_TYPE_Q8_0 || past->data != silu->data ||
        ggml_hrx_overlap(store, mm->src[0]) || ggml_hrx_overlap(store, mm->src[1]))) {
        return false;
    }
    if ((ggml_hrx_overlap(past, store) && past->data != store->data) || ggml_hrx_overlap(taps, store) ||
        ggml_hrx_overlap(mm->src[0], mm->src[1]) || ggml_hrx_overlap(mm->src[0], taps) || ggml_hrx_overlap(mm->src[1], taps)) {
        return false;
    }
    m.past  = past;
    m.taps  = taps;
    m.state = store;
    m.silu  = silu;
    m.last  = end;
    return true;
}

int ggml_hrx_fuse_gdn_conv_panel(ggml_backend_hrx_context * ctx, const ggml_cgraph * g, int i, std::vector<int> * absorbed) {
    ggml_hrx_gdn_panel_match match;
    if (!ggml_hrx_gdn_panel_match_at(ctx, g, i, match)) {
        return -1;
    }
    const ggml_tensor * mm = g->nodes[i];
    const int64_t n = mm->ne[1];
    ggml_hrx_kernel_desc desc;
    desc.file   = "ssm/gdn_conv_panel.loom";
    const bool tail = n % 256 != 0;
    desc.symbol = tail ? "ggml_gdn_conv_panel_edges_tail" : "ggml_gdn_conv_panel_edges";
    const bool scan = match.silu->op == GGML_OP_CONT;
    desc.config = { { "ggml.gdn.scan_rows", scan ? "1" : "0" } };
    ggml_hrx_kernel * project = ggml_hrx_gdn_panel_mul_mat_kernel(ctx, mm->src[0]->type, n, mm->src[1]->type == GGML_TYPE_F16, scan);
    ggml_hrx_kernel * repair  = ggml_hrx_get_kernel(ctx->device, desc);
    if (project == nullptr || repair == nullptr) {
        return -1;
    }
    const ggml_tensor * edges = ggml_hrx_scratch(ctx, (size_t) ((n + 63) / 64) * 6 * mm->ne[0] * sizeof(float));
    if (edges == nullptr) {
        return -1;
    }
    if (absorbed != nullptr) {
        return match.last;
    }
    const std::vector<const ggml_tensor *> writes = { match.silu, match.state };
    ctx->dispatch_writes = &writes;
    // The projection can overwrite the history. Panel zero reads each channel before it updates the same state slot.
    const ggml_tensor * history = match.past;
    if (ggml_hrx_overlap(match.silu, history)) {
        ggml_tensor copy = *match.state;
        copy.src[0] = match.past;
        if (!ggml_hrx_op_cpy(ctx, &copy)) {
            GGML_ABORT("%s: failed to save convolution history", __func__);
        }
        history = match.state;
    }
    const bool ok = ggml_hrx_gdn_panel_mul_mat(ctx, project, mm, match.taps, edges, match.silu) &&
                    ggml_hrx_dispatch(ctx, repair, { n }, { n }, { history, match.taps, edges, match.silu, match.state });
    ctx->dispatch_writes = nullptr;
    if (!ok) {
        GGML_ABORT("%s: failed to run node %d (%s)", __func__, i, mm->name);
    }
    return match.last;
}
