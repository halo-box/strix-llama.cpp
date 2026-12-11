#include "ggml-hrx-ops.h"

#include <algorithm>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

constexpr int GGML_HRX_PLE_MAX_DIST = 512;

struct ple_tap {
    const ggml_tensor * view = nullptr;
    const ggml_tensor * tr   = nullptr;
    const ggml_tensor * cont = nullptr;
    const ggml_tensor * mul  = nullptr;
    const ggml_tensor * wres = nullptr;
    size_t              offs = 0;
};

struct ple_match {
    const ggml_tensor * x       = nullptr;
    const ggml_tensor * past    = nullptr;
    const ggml_tensor * cur     = nullptr;
    const ggml_tensor * w       = nullptr;
    const ggml_tensor * store   = nullptr;
    const ggml_tensor * store_v = nullptr;
    const ggml_tensor * gated   = nullptr;
    const ggml_tensor * hidden  = nullptr;
    const ggml_tensor * out     = nullptr;
    std::vector<ple_tap> taps;
    int64_t C    = 0;
    int64_t P    = 0;
    int64_t W    = 0;
    int64_t dil  = 0;
    int     last = -1;
};

bool ple_f32(const ggml_tensor * t) {
    return t != nullptr && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t);
}

int ple_next_compute(const ggml_cgraph * g, int from, int to) {
    for (int k = from + 1; k <= to; ++k) {
        const ggml_tensor * n = g->nodes[k];
        if (!ggml_is_empty(n) && !ggml_op_is_empty(n->op) && (n->flags & GGML_TENSOR_FLAG_COMPUTE) != 0) {
            return k;
        }
    }
    return -1;
}

int ple_user(const ggml_cgraph * g, const ggml_tensor * src, ggml_op op, int from, int to) {
    for (int k = from + 1; k <= to; ++k) {
        const ggml_tensor * n = g->nodes[k];
        if (n->op == op && (n->src[0] == src || n->src[1] == src)) {
            return k;
        }
    }
    return -1;
}

const ggml_tensor * ple_node(const ggml_cgraph * g, int k) {
    return k >= 0 && k < g->n_nodes ? g->nodes[k] : nullptr;
}

// prefill: T >= P tokens of one sequence (ggml_ple_conv_prefill_f32), else decode with T = 1.
bool ple_match_at(const ggml_cgraph * g, int i, ple_match & m, bool prefill) {
    const ggml_tensor * x = g->nodes[i];
    if (x->op != GGML_OP_CONCAT || ggml_get_op_params_i32(x, 0) != 0 || !ple_f32(x) ||
        (x->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || x->ne[3] != 1) {
        return false;
    }
    const ggml_tensor * past = x->src[0];
    const ggml_tensor * cur  = x->src[1];
    // prefill: cur is the transposed view of the [C, T] input, not contiguous; its strides are checked below
    if (!ple_f32(past) || !(prefill ? cur->type == GGML_TYPE_F32 : ple_f32(cur)) || past->ne[3] != 1 || cur->ne[3] != 1) {
        return false;
    }
    const int64_t T = cur->ne[0];
    const int64_t C = cur->ne[1];
    const int64_t S = cur->ne[2];
    if ((prefill ? T < 2 || T < past->ne[0] || T > 65535 : T != 1) || S != 1 || C < 4 || C % 4 != 0 || past->ne[0] < 1 || past->ne[1] != C || past->ne[2] != S ||
        x->ne[0] != past->ne[0] + T || x->ne[1] != C || x->ne[2] != S) {
        return false;
    }
    int64_t ps[GGML_MAX_DIMS];
    int64_t cs[GGML_MAX_DIMS];
    int64_t xs[GGML_MAX_DIMS];
    if (!ggml_hrx_elem_strides(past, ps) || !ggml_hrx_elem_strides(cur, cs) || !ggml_hrx_elem_strides(x, xs) ||
        ps[0] != 1 || cs[1] != 1 || xs[0] != 1 || xs[1] != x->ne[0] ||
        ggml_nelements(x) >= INT_MAX - 4 || ggml_nbytes(past) / 4 >= INT_MAX - 4 ||
        ggml_nbytes(cur) / 4 >= INT_MAX - 4) {
        return false;
    }

    const int k_max = std::min(g->n_nodes - 1, i + GGML_HRX_PLE_MAX_DIST);
    std::vector<const ggml_tensor *> views;
    for (int k = i + 1; k <= k_max; ++k) {
        const ggml_tensor * n = g->nodes[k];
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            if (n->src[j] == x && n->view_src != x) {
                return false;
            }
        }
        if (n->op == GGML_OP_VIEW && n->view_src == x) {
            if (n->type != GGML_TYPE_F32 || n->view_offs % sizeof(float) != 0 || n->ne[2] != S || n->ne[3] != 1 ||
                n->nb[1] != x->nb[1] || n->nb[2] != x->nb[2]) {
                return false;
            }
            views.push_back(n);
        }
    }
    if (views.empty()) {
        return false;
    }

    // The state-store CPY reads a window of x that starts at the current token and covers the past columns.
    for (int k = i + 1; k <= k_max; ++k) {
        const ggml_tensor * n = g->nodes[k];
        if (n->op != GGML_OP_CPY || n->src[0] == nullptr || n->src[0]->view_src != x) {
            continue;
        }
        if (m.store != nullptr) {
            return false;
        }
        const ggml_tensor * v = n->src[0];
        if (v->view_offs != (size_t) T * sizeof(float) || v->ne[0] != past->ne[0] || v->ne[1] != C ||
            v->ne[2] != 1 || v->ne[3] != 1 || v->nb[0] != sizeof(float) ||
            n->ne[0] != past->ne[0] * C || n->ne[1] != 1 || n->ne[2] != 1 || n->ne[3] != 1 ||
            n->nb[0] != sizeof(float) || !ple_f32(n) || !ggml_hrx_only_used_by(g, v, 1)) {
            return false;
        }
        m.store   = n;
        m.store_v = v;
    }
    if (m.store == nullptr || std::find(views.begin(), views.end(), m.store_v) == views.end()) {
        return false;
    }

    for (const ggml_tensor * v : views) {
        if (v == m.store_v) {
            continue;
        }
        if (v->ne[0] != T || v->ne[1] != C) {
            return false;
        }
        const int k_tr = ple_user(g, v, GGML_OP_TRANSPOSE, i, k_max);
        const ggml_tensor * tr = ple_node(g, k_tr);
        if (tr == nullptr || tr->ne[0] != C || tr->ne[1] != T || !ggml_hrx_only_used_by(g, v, 1) ||
            !ggml_hrx_only_used_by(g, tr, 1)) {
            return false;
        }
        const int k_cont = ple_user(g, tr, GGML_OP_CONT, k_tr, k_max);
        const ggml_tensor * cont = ple_node(g, k_cont);
        if (cont == nullptr || cont->ne[0] != C || cont->ne[1] != T || !ple_f32(cont) ||
            !ggml_hrx_only_used_by(g, cont, 1)) {
            return false;
        }
        const int k_mul = ple_user(g, cont, GGML_OP_MUL, k_cont, k_max);
        const ggml_tensor * mul = ple_node(g, k_mul);
        if (mul == nullptr || !ple_f32(mul) || !ggml_hrx_only_used_by(g, mul, 1)) {
            return false;
        }
        const ggml_tensor * wres = mul->src[0] == cont ? mul->src[1] : mul->src[0];
        // The reshape of the weight row is a leaf tensor of C contiguous f32 values, with no compute node.
        if (!ple_f32(wres) || wres->ne[0] != C || wres->ne[1] != 1 || wres->nb[0] != sizeof(float)) {
            return false;
        }
        ple_tap t;
        t.view  = v;
        t.tr    = tr;
        t.cont  = cont;
        t.mul   = mul;
        t.wres  = wres;
        t.offs  = v->view_offs;
        m.taps.push_back(t);
    }
    std::sort(m.taps.begin(), m.taps.end(), [](const ple_tap & a, const ple_tap & b) { return a.offs < b.offs; });
    const int64_t kern = (int64_t) m.taps.size();
    if (kern < 2 || kern > 8 || m.taps[0].offs != 0 || C * kern >= INT_MAX - 4) {
        return false;
    }
    const int64_t dil = (int64_t) (m.taps[1].offs / sizeof(float));
    if (dil < 1 || past->ne[0] != (kern - 1) * dil) {
        return false;
    }
    // The kept f32 twin is [C, kern]: row k of the leaf weight tensor is C floats at w + k * C.
    const ggml_tensor * w = m.taps[0].wres;
    for (int64_t k = 0; k < kern; ++k) {
        const ple_tap & t = m.taps[k];
        if (t.offs != (size_t) (k * dil) * sizeof(float) || t.wres->data != (const char *) w->data + (size_t) (k * C) * sizeof(float) ||
            t.wres->buffer != w->buffer) {
            return false;
        }
    }

    // The ADD chain, SILU, the final CONT/RESHAPE and the two residual ADDs.
    const ggml_tensor * acc = m.taps[0].mul;
    std::vector<const ggml_tensor *> chain;
    for (int64_t k = 1; k < kern; ++k) {
        if (!ggml_hrx_only_used_by(g, acc, 1)) {
            return false;
        }
        const int k_add = ple_user(g, acc, GGML_OP_ADD, i, k_max);
        const ggml_tensor * add = ple_node(g, k_add);
        if (add == nullptr || add->src[0] != acc || add->src[1] != m.taps[k].mul || !ple_f32(add) ||
            !ggml_are_same_shape(add, acc) || !ggml_hrx_only_used_by(g, add, 1)) {
            return false;
        }
        chain.push_back(add);
        acc = add;
    }
    if (!ggml_hrx_only_used_by(g, acc, 1)) {
        return false;
    }
    const ggml_tensor * silu = nullptr;
    for (int k = i + 1; k <= k_max; ++k) {
        const ggml_tensor * n = g->nodes[k];
        if (n->op == GGML_OP_UNARY && n->src[0] == acc && ggml_get_unary_op(n) == GGML_UNARY_OP_SILU) {
            silu = n;
            break;
        }
    }
    if (silu == nullptr || !ple_f32(silu) || !ggml_hrx_only_used_by(g, silu, 1)) {
        return false;
    }
    const int k_sc = ple_user(g, silu, GGML_OP_CONT, i, k_max);
    const ggml_tensor * sc = ple_node(g, k_sc);
    if (sc == nullptr || !ple_f32(sc) || !ggml_hrx_only_used_by(g, sc, 1)) {
        return false;
    }
    const int k_rs = ple_user(g, sc, GGML_OP_RESHAPE, k_sc, k_max);
    const ggml_tensor * rs = ple_node(g, k_rs);
    if (rs == nullptr || rs->ne[0] < 1 || rs->ne[1] < 1 || rs->ne[0] * rs->ne[1] != C || rs->ne[2] != T ||
        rs->ne[3] != 1 || !ple_f32(rs) || !ggml_hrx_only_used_by(g, rs, 1)) {
        return false;
    }
    const int k_a1 = ple_user(g, rs, GGML_OP_ADD, k_rs, k_max);
    const ggml_tensor * a1 = ple_node(g, k_a1);
    if (a1 == nullptr || !ple_f32(a1) || !ggml_are_same_shape(a1, rs) || !ggml_hrx_only_used_by(g, a1, 1)) {
        return false;
    }
    const ggml_tensor * gated = a1->src[0] == rs ? a1->src[1] : a1->src[0];
    const int k_a2 = ple_user(g, a1, GGML_OP_ADD, k_a1, k_max);
    const ggml_tensor * a2 = ple_node(g, k_a2);
    if (a2 == nullptr || !ple_f32(a2) || !ggml_are_same_shape(a2, a1)) {
        return false;
    }
    const ggml_tensor * hidden = a2->src[0] == a1 ? a2->src[1] : a2->src[0];
    if (!ple_f32(gated) || !ple_f32(hidden) || gated->ne[0] < 1 || gated->ne[1] < 1 || gated->ne[2] != T ||
        hidden->ne[0] != gated->ne[0] || hidden->ne[1] != gated->ne[1] || hidden->ne[2] != T ||
        C != gated->ne[0] * gated->ne[1]) {
        return false;
    }

    // No other compute node between the CONCAT and the final ADD: no writer can change an input in between.
    std::vector<const ggml_tensor *> expected = { x, m.store };
    for (size_t k = 0; k < m.taps.size(); ++k) {
        expected.insert(expected.end(), { m.taps[k].cont, m.taps[k].mul });
        if (k > 0) {
            expected.push_back(chain[k - 1]);
        }
    }
    expected.insert(expected.end(), { silu, sc, a1, a2 });
    int prev = i - 1;
    for (const ggml_tensor * t : expected) {
        const int k = ple_next_compute(g, prev, k_max);
        if (k < 0 || g->nodes[k] != t) {
            return false;
        }
        prev = k;
    }

    for (const ggml_tensor * t : { past, cur, w, x, gated, hidden, a2, m.store }) {
        if (!ggml_hrx_tensor_on_device(t)) {
            return false;
        }
    }
    // The final ADD can write in place over hidden: each lane reads and writes the same element.
    const ggml_backend_buffer_t a2b   = a2->view_src != nullptr ? a2->view_src->buffer : a2->buffer;
    const ggml_backend_buffer_t hbuf  = hidden->view_src != nullptr ? hidden->view_src->buffer : hidden->buffer;
    const bool out_is_hidden = a2->data == hidden->data && a2b == hbuf && ggml_are_same_shape(a2, hidden) &&
                               a2->nb[0] == hidden->nb[0] && a2->nb[1] == hidden->nb[1];
    // The fused kernel reads past and cur before it writes store. An in-place store over past is safe only
    // when ps[1] == P: each lane then owns one channel and its rolling read of column col+1 cannot touch
    // another lane's write. A store at any other offset would race with a later lane's tap reads.
    if (!prefill && ggml_hrx_overlap(m.store, past) &&
        (ps[1] != past->ne[0] || m.store->data != past->data)) {
        return false;
    }
    if (ggml_hrx_overlap(x, past) || ggml_hrx_overlap(x, cur) || ggml_hrx_overlap(x, gated) ||
        ggml_hrx_overlap(x, hidden) || ggml_hrx_overlap(x, m.store) || ggml_hrx_overlap(x, a2) ||
        ggml_hrx_overlap(a2, past) || ggml_hrx_overlap(a2, cur) || ggml_hrx_overlap(a2, gated) ||
        (ggml_hrx_overlap(a2, hidden) && !out_is_hidden) || ggml_hrx_overlap(a2, m.store) ||
        ggml_hrx_overlap(m.store, cur) || ggml_hrx_overlap(m.store, w) ||
        ggml_hrx_overlap(m.store, gated) || ggml_hrx_overlap(m.store, hidden)) {
        return false;
    }
    for (const ple_tap & t : m.taps) {
        if (ggml_hrx_overlap(x, t.wres) || ggml_hrx_overlap(a2, t.wres)) {
            return false;
        }
    }

    m.x     = x;
    m.past  = past;
    m.cur   = cur;
    m.w     = w;
    m.gated = gated;
    m.hidden = hidden;
    m.out   = a2;
    m.C     = C;
    m.P     = past->ne[0];
    m.W     = x->ne[0];
    m.dil   = dil;
    m.last  = prev;
    return true;
}

ggml_hrx_kernel * ple_kernel(ggml_backend_hrx_context * ctx, const char * symbol = "ggml_ple_conv_dilated_f32") {
    ggml_hrx_kernel_desc desc;
    desc.file   = std::strcmp(symbol, "ggml_ple_conv_dilated_f32") == 0 ? "fused/ple_conv_dilated_f32.loom" : "fused/ple_conv_prefill_f32.loom";
    desc.symbol = symbol;
    desc.config.push_back(ggml_hrx_elementwise_wg_config(ctx->device));
    return ggml_hrx_get_kernel(ctx->device, desc);
}

bool ple_run(ggml_backend_hrx_context * ctx, const ple_match & m) {
    int64_t ps[GGML_MAX_DIMS];
    int64_t cs[GGML_MAX_DIMS];
    int64_t ws[GGML_MAX_DIMS];
    int64_t gs[GGML_MAX_DIMS];
    int64_t hs[GGML_MAX_DIMS];
    int64_t os[GGML_MAX_DIMS];
    // The MUL weight rows are leaf tensors. Bind their common [C, kern] twin as one contiguous buffer.
    ggml_tensor wfull = *m.w;
    wfull.ne[0]     = m.C * (int64_t) m.taps.size();
    wfull.ne[1]     = 1;
    wfull.nb[0]     = sizeof(float);
    wfull.view_src  = nullptr;
    wfull.data      = m.w->data;
    if (!ggml_hrx_elem_strides(m.past, ps) || !ggml_hrx_elem_strides(m.cur, cs) ||
        !ggml_hrx_elem_strides(&wfull, ws) || !ggml_hrx_elem_strides(m.gated, gs) ||
        !ggml_hrx_elem_strides(m.hidden, hs) || !ggml_hrx_elem_strides(m.out, os)) {
        return false;
    }
    const std::vector<int64_t> scalars = {
        m.C, m.C, m.P, m.dil, (int64_t) m.taps.size(),
        ps[0], ps[1], (int64_t) (ggml_nbytes(m.past) / 4),
        cs[1], (int64_t) (ggml_nbytes(m.cur) / 4),
        ws[0], ws[1], (int64_t) (ggml_nbytes(&wfull) / 4),
        gs[0], (int64_t) (ggml_nbytes(m.gated) / 4),
        hs[0], (int64_t) (ggml_nbytes(m.hidden) / 4),
        os[0], (int64_t) (ggml_nbytes(m.out) / 4),
        (int64_t) (ggml_nbytes(m.store) / 4),
    };
    return ggml_hrx_dispatch(ctx, ple_kernel(ctx), { m.C }, scalars,
        { m.past, m.cur, &wfull, m.store, m.gated, m.hidden, m.out });
}

// The conv for all tokens, then the state store: it can be placed over past, which the first dispatch reads.
bool ple_run_prefill(ggml_backend_hrx_context * ctx, const ple_match & m) {
    int64_t ps[GGML_MAX_DIMS];
    int64_t cs[GGML_MAX_DIMS];
    int64_t ws[GGML_MAX_DIMS];
    ggml_tensor wfull = *m.w;
    wfull.ne[0]     = m.C * (int64_t) m.taps.size();
    wfull.ne[1]     = 1;
    wfull.nb[0]     = sizeof(float);
    wfull.view_src  = nullptr;
    wfull.data      = m.w->data;
    if (!ggml_hrx_elem_strides(m.past, ps) || !ggml_hrx_elem_strides(m.cur, cs) || !ggml_hrx_elem_strides(&wfull, ws)) {
        return false;
    }
    const int64_t T = m.cur->ne[0];
    const std::vector<const ggml_tensor *> out_writes = { m.out };
    ctx->dispatch_writes = &out_writes;
    const bool ok = ggml_hrx_dispatch(ctx, ple_kernel(ctx, "ggml_ple_conv_prefill_f32"), { m.C, T },
        {
            m.C, T, m.P, m.dil, (int64_t) m.taps.size(),
            ps[0], ps[1], (int64_t) (ggml_nbytes(m.past) / 4),
            cs[0], cs[1], (int64_t) (ggml_nbytes(m.cur) / 4),
            ws[0], ws[1], (int64_t) (ggml_nbytes(&wfull) / 4),
            (int64_t) (ggml_nbytes(m.gated) / 4), (int64_t) (ggml_nbytes(m.hidden) / 4), (int64_t) (ggml_nbytes(m.out) / 4),
        },
        { m.past, m.cur, &wfull, m.gated, m.hidden, m.out });
    const std::vector<const ggml_tensor *> store_writes = { m.store };
    ctx->dispatch_writes = &store_writes;
    const int64_t lanes = m.P * m.C;
    return ok && ggml_hrx_dispatch(ctx, ple_kernel(ctx, "ggml_ple_conv_prefill_store"), { lanes },
        { lanes, T, m.P, cs[0], cs[1], (int64_t) (ggml_nbytes(m.cur) / 4), (int64_t) (ggml_nbytes(m.store) / 4) },
        { m.cur, m.store });
}

} // namespace

int ggml_hrx_fuse_ple_conv_dilated(ggml_backend_hrx_context * ctx, const ggml_cgraph * cgraph, int i, std::vector<int> * absorbed) {
    // GGML_HRX_PLE_CONV_PREFILL=1: also the prefill conv (T >= P), which reads the CONCAT sources in place
    static const bool prefill_on = [] { const char * e = std::getenv("GGML_HRX_PLE_CONV_PREFILL"); return e && std::strcmp(e, "1") == 0; }();
    ple_match m;
    bool prefill = false;
    if (!ple_match_at(cgraph, i, m, false)) {
        m = ple_match();
        if (!prefill_on || !ple_match_at(cgraph, i, m, true)) {
            return -1;
        }
        prefill = true;
    }
    if (absorbed != nullptr) {
        return (prefill ? ple_kernel(ctx, "ggml_ple_conv_prefill_f32") != nullptr && ple_kernel(ctx, "ggml_ple_conv_prefill_store") != nullptr
                        : ple_kernel(ctx) != nullptr) ? m.last : -1;
    }
    ctx->cur_node = cgraph->nodes[i];
    const std::vector<const ggml_tensor *> writes = { m.store, m.out };
    ctx->dispatch_writes = &writes;
    const bool ok = prefill ? ple_run_prefill(ctx, m) : ple_run(ctx, m);
    ctx->dispatch_writes = nullptr;
    if (!ok) {
        GGML_ABORT("%s: failed to run nodes %d..%d (%s)", __func__, i, m.last, cgraph->nodes[i]->name);
    }
    return m.last;
}
