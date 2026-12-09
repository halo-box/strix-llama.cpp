#include "ggml-hrx-ops.h"

#include <climits>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>

static int64_t ggml_hrx_rope_float_bits(float v) {
    uint32_t bits;
    memcpy(&bits, &v, sizeof(bits));
    return (int64_t) bits;
}

bool ggml_hrx_supports_rope(const ggml_hrx_device_context * dev, const ggml_tensor * op) {
    GGML_UNUSED(dev);
    const ggml_tensor * src = op->src[0];
    const ggml_tensor * pos = op->src[1];
    const ggml_tensor * ff  = op->src[2];
    if (src->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32 || pos->type != GGML_TYPE_I32) {
        return false;
    }
    if (!ggml_is_contiguous(pos)) {
        return false;
    }

    const int32_t * params = (const int32_t *) op->op_params;
    const int n_dims = params[1];
    const int mode   = params[2];
    const int n_offs = params[15];
    if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX && mode != GGML_ROPE_TYPE_MROPE && mode != GGML_ROPE_TYPE_IMROPE) {
        return false;
    }
    if (mode == GGML_ROPE_TYPE_MROPE || mode == GGML_ROPE_TYPE_IMROPE) {
        const int32_t * sec = params + 11;
        const int64_t   sum = (int64_t) sec[0] + sec[1] + sec[2] + sec[3];
        // pos holds 4 position streams per token.
        if (sec[0] < 0 || sec[1] < 0 || sec[2] < 0 || sec[3] < 0 || (sec[0] == 0 && sec[1] == 0 && sec[2] == 0) || sum > src->ne[0] ||
            pos->ne[0] < 4 * src->ne[2]) {
            return false;
        }
    }
    if (src->ne[0] % 2 != 0 || n_dims <= 0 || n_dims % 2 != 0 || n_offs < 0 || n_offs % 2 != 0 ||
        n_offs + n_dims > src->ne[0]) {
        return false;
    }
    if (ff != nullptr && (ff->type != GGML_TYPE_F32 || !ggml_is_contiguous(ff) || ff->ne[0] < n_dims / 2)) {
        return false;
    }

    // The kernel reads and writes each pair as two adjacent elements.
    int64_t ss[GGML_MAX_DIMS];
    int64_t ds[GGML_MAX_DIMS];
    if (!ggml_hrx_elem_strides(src, ss) || !ggml_hrx_elem_strides(op, ds) || ss[0] != 1 || ds[0] != 1) {
        return false;
    }
    // Counts and spans are 32-bit launch scalars.
    return ggml_nelements(op) < INT_MAX && ggml_nbytes(src) / 4 < INT_MAX && ggml_nbytes(op) / 4 < INT_MAX &&
           ggml_nelements(pos) < INT_MAX && (ff == nullptr || ggml_nelements(ff) < INT_MAX);
}

bool ggml_hrx_op_rope(ggml_backend_hrx_context * ctx, const ggml_tensor * node) {
    const ggml_tensor * src = node->src[0];
    const ggml_tensor * pos = node->src[1];
    const ggml_tensor * ff  = node->src[2];

    const int32_t * params = (const int32_t *) node->op_params;
    const int n_dims     = params[1];
    const int n_ctx_orig = params[4];
    const int mode       = params[2];
    const int n_offs     = params[15];

    float freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow;
    memcpy(&freq_base,   params +  5, sizeof(float));
    memcpy(&freq_scale,  params +  6, sizeof(float));
    memcpy(&ext_factor,  params +  7, sizeof(float));
    memcpy(&attn_factor, params +  8, sizeof(float));
    memcpy(&beta_fast,   params +  9, sizeof(float));
    memcpy(&beta_slow,   params + 10, sizeof(float));

    if (ggml_nelements(node) == 0) {
        return true;
    }

    const float log2_theta_scale = (float) (-2.0 / n_dims * log2((double) freq_base));
    float corr_dims[2] = { 0.0f, 0.0f };
    float mscale = attn_factor;
    if (ext_factor != 0.0f) {
        ggml_rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow, ggml_rope_get_truncate(node), corr_dims);
        mscale *= 1.0f + 0.1f * logf(1.0f / freq_scale);
    }

    int64_t ss[GGML_MAX_DIMS];
    int64_t ds[GGML_MAX_DIMS];
    ggml_hrx_elem_strides(src, ss);
    ggml_hrx_elem_strides(node, ds);

    ggml_hrx_kernel_desc desc;
    desc.file   = "rope/rope_f32.loom";
    desc.symbol = "ggml_rope_f32";
    desc.config = {
        { "ggml.rope.freq_factors", ff != nullptr ? "1" : "0" },
        { "ggml.rope.neox", mode != GGML_ROPE_TYPE_NORMAL ? "1" : "0" },
        { "ggml.rope.mrope", mode == GGML_ROPE_TYPE_MROPE ? "1" : mode == GGML_ROPE_TYPE_IMROPE ? "2" : "0" },
    };
    desc.config.push_back(ggml_hrx_elementwise_wg_config(ctx->device));
    ggml_hrx_kernel * kernel = ggml_hrx_get_kernel(ctx->device, desc);

    // Without freq factors, the kernel does not read this binding. Bind pos instead.
    const ggml_tensor * ff_buf = ff != nullptr ? ff : pos;

    const int64_t n = ggml_nelements(node) / 2;
    return ggml_hrx_dispatch(ctx, kernel, { n },
        {
            n, src->ne[0] / 2, src->ne[1], src->ne[2], n_dims, n_offs,
            ss[1], ss[2], ss[3], (int64_t) (ggml_nbytes(src) / 4),
            ds[1], ds[2], ds[3], (int64_t) (ggml_nbytes(node) / 4),
            ggml_nelements(pos), ggml_nelements(ff_buf),
            ggml_hrx_rope_float_bits(log2_theta_scale), ggml_hrx_rope_float_bits(freq_scale),
            ggml_hrx_rope_float_bits(ext_factor), ggml_hrx_rope_float_bits(corr_dims[0]),
            ggml_hrx_rope_float_bits(corr_dims[1]), ggml_hrx_rope_float_bits(mscale),
            params[11], params[12], params[13], params[14],
        },
        { src, pos, ff_buf, node });
}

int ggml_hrx_fuse_qsa_norm_rotate(ggml_backend_hrx_context * ctx, const ggml_cgraph * g, int i, std::vector<int> * absorbed) {
    const ggml_tensor * norm = g->nodes[i];
    if (norm->op != GGML_OP_RMS_NORM || norm->ne[0] != 256 || norm->ne[3] != 1 ||
        (norm->ne[1] != 2 && norm->ne[1] != 16) || norm->ne[2] < 1 || norm->ne[2] > 32768 ||
        std::strcmp(ctx->device->arch->name, "gfx1151") != 0 ||
        ctx->device->tune->rms_norm_rows_max < 256 || ctx->device->tune->rms_norm_lanes_max != 64 ||
        !ggml_hrx_only_used_by(g, norm, 1)) {
        return -1;
    }
    const char * mode = std::getenv("GGML_HRX_QSA_NORM_ROTATE");
    if (!mode || std::strcmp(mode, "1") != 0 || !ggml_hrx_supports_rms_norm(ctx->device, norm)) {
        return -1;
    }
    const int j = ggml_hrx_next_node(g, i);
    if (j < 0 || j-i > 3) {
        return -1;
    }
    const ggml_tensor * mul = g->nodes[j];
    if (mul->op != GGML_OP_MUL || mul->src[0] != norm || !ggml_hrx_only_used_by(g, mul, 1) ||
        mul->type != GGML_TYPE_F32 || !ggml_are_same_shape(mul, norm)) {
        return -1;
    }
    const ggml_tensor * weight = mul->src[1];
    if (weight->type != GGML_TYPE_F32 || ggml_nelements(weight) != 256 || weight->ne[0] != 256 ||
        !ggml_is_contiguous(weight)) {
        return -1;
    }
    const int k = ggml_hrx_next_node(g, j);
    if (k < 0 || k-j > 3) {
        return -1;
    }
    const ggml_tensor * rope = g->nodes[k];
    if (rope->op != GGML_OP_ROPE || rope->src[0] != mul || rope->src[2] != nullptr ||
        !ggml_hrx_supports_rope(ctx->device, rope) || !ggml_are_same_shape(rope, norm) || !ggml_is_contiguous(rope)) {
        return -1;
    }
    const int32_t * p = rope->op_params;
    if (p[1] != 64 || p[2] != GGML_ROPE_TYPE_IMROPE || p[15] != 0) {
        return -1;
    }
    const ggml_tensor * src = norm->src[0];
    const ggml_tensor * pos = rope->src[1];
    const int64_t heads = norm->ne[1];
    const int64_t tokens = norm->ne[2];
    int64_t xs[GGML_MAX_DIMS];
    if (!ggml_hrx_elem_strides(src, xs) || xs[0] != 1 || (xs[1] != 256 && xs[1] != 512) ||
        xs[2] != xs[1] * heads || pos->ne[0] != 4*tokens) {
        return -1;
    }

    const ggml_tensor * dst = rope;
    const ggml_tensor * ids = pos;
    int last = k;
    int cache = 0;
    if (heads == 2) {
        const int n = ggml_hrx_next_node(g, k);
        if (n < 0 || n-k > 3 || !ggml_hrx_only_used_by(g, rope, 1)) {
            return -1;
        }
        dst = g->nodes[n];
        const int marker = ggml_get_op_params_i32(dst, GGML_SET_ROWS_HRX_Q8_CACHE_PARAM);
        // QSA marks its K store 2; the dense full-attention K store is unmarked.
        if (dst->op != GGML_OP_SET_ROWS || (marker != 2 && marker != 0) ||
            dst->type != GGML_TYPE_F16 || dst->ne[0] != 512 || dst->ne[2] != 1 || dst->ne[3] != 1 ||
            !ggml_is_contiguous(dst) || ggml_nbytes(dst) / 2 >= INT_MAX) {
            return -1;
        }
        cache = marker == 2 ? 1 : 2;
        const ggml_tensor * flat = dst->src[0];
        ids = dst->src[1];
        if (flat->view_src != rope || flat->view_offs != 0 || flat->ne[0] != 512 || flat->ne[1] != tokens ||
            !ggml_is_contiguous(flat) || !ggml_hrx_only_used_by(g, flat, 1) ||
            ids->type != GGML_TYPE_I64 || !ggml_is_contiguous(ids) ||
            ids->ne[0] != tokens || ggml_nelements(ids) != tokens) {
            return -1;
        }
        last = n;
    }
    if (absorbed != nullptr) {
        return last;
    }
    if (ggml_hrx_overlap(src, dst) || ggml_hrx_overlap(weight, dst) ||
        ggml_hrx_overlap(pos, dst) || ggml_hrx_overlap(ids, dst)) {
        return -1;
    }

    float eps, freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow;
    std::memcpy(&eps, norm->op_params, sizeof(float));
    std::memcpy(&freq_base, p+5, sizeof(float));
    std::memcpy(&freq_scale, p+6, sizeof(float));
    std::memcpy(&ext_factor, p+7, sizeof(float));
    std::memcpy(&attn_factor, p+8, sizeof(float));
    std::memcpy(&beta_fast, p+9, sizeof(float));
    std::memcpy(&beta_slow, p+10, sizeof(float));
    const float log2_theta_scale = (float) (-2.0 / p[1] * log2((double) freq_base));
    float corr_dims[2] = { 0.0f, 0.0f };
    float mscale = attn_factor;
    if (ext_factor != 0.0f) {
        ggml_rope_yarn_corr_dims(p[1], p[4], freq_base, beta_fast, beta_slow, ggml_rope_get_truncate(rope), corr_dims);
        mscale *= 1.0f + 0.1f * logf(1.0f / freq_scale);
    }

    ggml_hrx_kernel_desc desc;
    desc.file   = "rope/qsa_norm_rotate.loom";
    desc.symbol = "ggml_qsa_norm_rotate";
    desc.libs   = { "motifs/reduce.loom" };
    desc.config = { { "ggml.rope.mrope", "2" }, { "ggml.qsa.norm_rope.cache", std::to_string(cache) } };
    ggml_hrx_kernel * kernel = ggml_hrx_get_kernel(ctx->device, desc);
    if (!kernel) {
        return -1;
    }
    std::vector<const ggml_tensor *> writes = { dst };
    if (cache == 2) {
        writes.insert(writes.begin(), rope);
    }
    const auto * old_writes = ctx->dispatch_writes;
    ctx->dispatch_writes = &writes;
    const int64_t rows = heads * tokens;
    const bool ok = ggml_hrx_dispatch(ctx, kernel, { (rows+3)/4 },
        { rows, heads, tokens, xs[1], xs[2], (int64_t) (ggml_nbytes(src) / sizeof(float)),
          (int64_t) (ggml_nbytes(dst) / (cache ? sizeof(ggml_fp16_t) : sizeof(float))), cache ? dst->ne[1] : 1,
          (int64_t) (ggml_nbytes(rope) / sizeof(float)), ggml_nelements(pos), ggml_hrx_rope_float_bits(eps),
          ggml_hrx_rope_float_bits(log2_theta_scale), ggml_hrx_rope_float_bits(freq_scale),
          ggml_hrx_rope_float_bits(ext_factor), ggml_hrx_rope_float_bits(corr_dims[0]),
          ggml_hrx_rope_float_bits(corr_dims[1]), ggml_hrx_rope_float_bits(mscale), p[11], p[12], p[13], p[14] },
        { src, weight, pos, ids, dst, rope });
    ctx->dispatch_writes = old_writes;
    return ok ? last : -1;
}
