#include "ggml-hrx-ops.h"

#include <climits>
#include <vector>

// GATED_DELTA_NET with S_v = 128 (Qwen4, Qwen3-Next): q, k [S, H_k, T, n_seqs], v [S, H, T, n_seqs], g [1 or S, H, T, n_seqs],
// beta [1, H, T, n_seqs], state [S, S, H, n_seqs] (transposed, row j = S[:, j]). dst is [attn S*H*T*n_seqs | K state slots].
static constexpr int64_t GGML_HRX_GDN_S = 128;
// Must match gated_delta_net_chunk_f32.loom: 32-token chunks, a 4352-byte slot (T and P f16 32x32, gc and beta f32 32).
static constexpr int64_t GGML_HRX_GDN_CHUNK            = 32;
static constexpr int64_t GGML_HRX_GDN_SLOT_BYTES       = 4352;
static constexpr int64_t GGML_HRX_GDN_CHUNK_MIN_TOKENS = 64;

static bool ggml_hrx_gdn_rows_ok(const ggml_tensor * t) {
    return t->type == GGML_TYPE_F32 && t->nb[0] == sizeof(float);
}

bool ggml_hrx_supports_gated_delta_net(const ggml_hrx_device_context * dev, const ggml_tensor * op) {
    GGML_UNUSED(dev);
    const ggml_tensor * q = op->src[0];
    const ggml_tensor * k = op->src[1];
    const ggml_tensor * v = op->src[2];
    const ggml_tensor * g = op->src[3];
    const ggml_tensor * b = op->src[4];
    const ggml_tensor * s = op->src[5];
    if (op->type != GGML_TYPE_F32 || !ggml_is_contiguous(op) || v->ne[0] != GGML_HRX_GDN_S || q->ne[0] != GGML_HRX_GDN_S ||
        k->ne[0] != GGML_HRX_GDN_S) {
        return false;
    }
    if (!ggml_hrx_gdn_rows_ok(q) || !ggml_hrx_gdn_rows_ok(k) || !ggml_hrx_gdn_rows_ok(v) || !ggml_hrx_gdn_rows_ok(g) ||
        !ggml_hrx_gdn_rows_ok(b) || s->type != GGML_TYPE_F32 || !ggml_is_contiguous(s)) {
        return false;
    }
    if ((g->ne[0] != 1 && g->ne[0] != GGML_HRX_GDN_S) || b->ne[0] != 1 || v->ne[1] % q->ne[1] != 0 || v->ne[1] % k->ne[1] != 0 ||
        v->ne[3] % q->ne[3] != 0 || v->ne[3] % k->ne[3] != 0) {
        return false;
    }
    if (ggml_get_op_params_i32(op, 0) < 1) {
        return false;
    }
    int64_t st[GGML_MAX_DIMS];
    for (const ggml_tensor * t : { q, k, v, g, b, s }) {
        if (!ggml_hrx_elem_strides(t, st) || ggml_nbytes(t) / 4 >= INT_MAX) {
            return false;
        }
    }
    return ggml_nelements(op) < INT_MAX;
}

bool ggml_hrx_op_gated_delta_net(ggml_backend_hrx_context * ctx, const ggml_tensor * node) {
    const ggml_tensor * q = node->src[0];
    const ggml_tensor * k = node->src[1];
    const ggml_tensor * v = node->src[2];
    const ggml_tensor * g = node->src[3];
    const ggml_tensor * b = node->src[4];
    const ggml_tensor * s = node->src[5];

    const int64_t H  = v->ne[1];
    const int64_t T  = v->ne[2];
    const int64_t NS = v->ne[3];
    if (H * NS == 0) {
        return true;
    }
    int64_t qs[GGML_MAX_DIMS], ks[GGML_MAX_DIMS], vs[GGML_MAX_DIMS], gs[GGML_MAX_DIMS], bs[GGML_MAX_DIMS], ss[GGML_MAX_DIMS];
    ggml_hrx_elem_strides(q, qs);
    ggml_hrx_elem_strides(k, ks);
    ggml_hrx_elem_strides(v, vs);
    ggml_hrx_elem_strides(g, gs);
    ggml_hrx_elem_strides(b, bs);
    ggml_hrx_elem_strides(s, ss);

    const int64_t kda = g->ne[0] == GGML_HRX_GDN_S ? 1 : 0;
    const int64_t K   = ggml_get_op_params_i32(node, 0);

    // Long spans with one state slot run the chunked form: a parallel prep (the 32x32 triangular solve, the masked
    // Q K^T and the gate prefix sums of every chunk) and the serial state recurrence over the chunks.
    if (K == 1 && !kda && T >= GGML_HRX_GDN_CHUNK_MIN_TOKENS) {
        const int64_t nch      = (T + GGML_HRX_GDN_CHUNK - 1) / GGML_HRX_GDN_CHUNK;
        const int64_t slot_h   = GGML_HRX_GDN_SLOT_BYTES / 2;
        const int64_t tp_nh    = NS * nch * H * slot_h;
        const ggml_tensor * tp = ggml_hrx_scratch(ctx, (size_t) tp_nh * 2);
        if (tp == nullptr || tp_nh >= INT_MAX) {
            return false;
        }
        const std::vector<int64_t> cs = {
            H, T, NS, q->ne[1], k->ne[1], NS / q->ne[3], NS / k->ne[3],
            qs[1], qs[2], qs[3], ks[1], ks[2], ks[3], vs[1], vs[2], vs[3],
            gs[1], gs[2], gs[3], bs[1], bs[2], bs[3], ss[3],
            (int64_t) (ggml_nbytes(q) / 4), (int64_t) (ggml_nbytes(k) / 4), (int64_t) (ggml_nbytes(v) / 4),
            (int64_t) (ggml_nbytes(g) / 4), (int64_t) (ggml_nbytes(b) / 4), (int64_t) (ggml_nbytes(s) / 4),
            ggml_nelements(node), nch, tp_nh,
        };
        ggml_hrx_kernel_desc pdesc;
        pdesc.file   = "ssm/gated_delta_net_chunk_f32.loom";
        pdesc.symbol = "ggml_gdn_chunk_prep_f32";
        ggml_hrx_kernel_desc sdesc;
        sdesc.file   = "ssm/gated_delta_net_chunk_f32.loom";
        sdesc.symbol = "ggml_gdn_chunk_split_f32";
        ggml_hrx_kernel * prep  = ggml_hrx_get_kernel(ctx->device, pdesc);
        ggml_hrx_kernel * split = ggml_hrx_get_kernel(ctx->device, sdesc);
        return ggml_hrx_dispatch(ctx, prep, { H, NS }, cs, { q, k, v, g, b, s, tp, node }) &&
               ggml_hrx_dispatch(ctx, split, { H, NS }, cs, { q, k, v, g, b, s, tp, node });
    }

    ggml_hrx_kernel_desc desc;
    desc.file   = "ssm/gated_delta_net_f32.loom";
    desc.symbol = "ggml_gated_delta_net_seq_f32";
    ggml_hrx_kernel * kernel = ggml_hrx_get_kernel(ctx->device, desc);

    return ggml_hrx_dispatch(ctx, kernel, { H * NS },
        {
            H, T, NS, (int64_t) ggml_get_op_params_i32(node, 0), kda, q->ne[1], k->ne[1], NS / q->ne[3], NS / k->ne[3],
            qs[1], qs[2], qs[3], ks[1], ks[2], ks[3], vs[1], vs[2], vs[3],
            gs[0], gs[1], gs[2], gs[3], bs[1], bs[2], bs[3], ss[3],
            (int64_t) (ggml_nbytes(q) / 4), (int64_t) (ggml_nbytes(k) / 4), (int64_t) (ggml_nbytes(v) / 4),
            (int64_t) (ggml_nbytes(g) / 4), (int64_t) (ggml_nbytes(b) / 4), (int64_t) (ggml_nbytes(s) / 4),
            ggml_nelements(node),
        },
        { q, k, v, g, b, s, node });
}
