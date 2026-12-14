#include "ggml-hrx-ops.h"

#include <climits>
#include <cstdlib>
#include <cstring>
#include <string>

// Counts and spans are 32-bit launch scalars.
static bool ggml_hrx_rows_fits(const ggml_tensor * t) {
    return ggml_nelements(t) < INT_MAX && ggml_nbytes(t) / ggml_type_size(t->type) < INT_MAX;
}

static int64_t ggml_hrx_rows_span(const ggml_tensor * t) {
    return (int64_t) (ggml_nbytes(t) / ggml_type_size(t->type));
}

static bool ggml_hrx_get_rows_blocks(ggml_type type) {
    return type == GGML_TYPE_Q8_0 || type == GGML_TYPE_Q4_K || type == GGML_TYPE_IQ4_NL;
}

// Strides and spans use elements for plain types and halfwords for quantized blocks.
static bool ggml_hrx_get_rows_src_strides(const ggml_tensor * src, int64_t s[GGML_MAX_DIMS], int64_t * span) {
    if (!ggml_hrx_get_rows_blocks(src->type)) {
        *span = ggml_hrx_rows_span(src);
        return ggml_hrx_elem_strides(src, s);
    }
    if (src->nb[0] != ggml_type_size(src->type)) {
        return false;
    }
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (src->nb[i] % 2 != 0) {
            return false;
        }
        s[i] = (int64_t) (src->nb[i] / 2);
    }
    *span = (int64_t) (ggml_nbytes(src) / 2);
    return true;
}

static bool ggml_hrx_qsa_swap(const ggml_tensor * t) {
    return t && t->op == GGML_OP_PERMUTE && ggml_get_op_params_i32(t, 0) == 1 && ggml_get_op_params_i32(t, 1) == 0 &&
           ggml_get_op_params_i32(t, 2) == 2 && ggml_get_op_params_i32(t, 3) == 3;
}

struct ggml_hrx_qsa_expand_inputs {
    ggml_tensor * score;
    ggml_tensor * map;
    ggml_tensor * mask;
};

static int ggml_hrx_qsa_expand_match(const ggml_hrx_device_context * dev, const ggml_cgraph * g, int i,
                                    ggml_hrx_qsa_expand_inputs & inputs) {
    const ggml_tensor * trans = g->nodes[i];
    if (trans->op != GGML_OP_CONT || !ggml_hrx_qsa_swap(trans->src[0])) {
        return -1;
    }
    static const char * mode = std::getenv("GGML_HRX_QSA_EXPAND_SCORES");
    if (!mode || std::strcmp(mode, "1") != 0 || std::strcmp(dev->arch->name, "gfx1151") != 0) {
        return -1;
    }
    ggml_tensor * score = trans->src[0]->src[0];
    if (score->type != GGML_TYPE_F32 || !ggml_is_matrix(score) || !ggml_is_contiguous(score) ||
        score->ne[0] < 1 || score->ne[0] > 16384 || score->ne[1] < 128 || score->ne[1] > 512 ||
        !ggml_hrx_only_used_by(g, trans->src[0], 1) || !ggml_hrx_only_used_by(g, trans, 1)) {
        return -1;
    }
    const auto next = [&](int k) -> int { return k < 0 ? -1 : ggml_hrx_next_node(g, k); };
    const int row = next(i);
    const int perm = next(row);
    const int cast = next(perm);
    const int last = next(cast);
    if (last < 0) {
        return -1;
    }
    const ggml_tensor * gather = g->nodes[row];
    const ggml_tensor * expand = g->nodes[perm];
    const ggml_tensor * mask32 = g->nodes[cast];
    const ggml_tensor * result = g->nodes[last];
    // The mask cast counts itself as a use through src[1].
    if (gather->op != GGML_OP_GET_ROWS || gather->src[0] != trans ||
        expand->op != GGML_OP_CONT || !ggml_hrx_qsa_swap(expand->src[0]) || expand->src[0]->src[0] != gather ||
        mask32->op != GGML_OP_CPY || mask32->type != GGML_TYPE_F32 || mask32->src[1] != mask32 ||
        result->op != GGML_OP_ADD || result->src[0] != expand ||
        !ggml_hrx_only_used_by(g, gather, 1) || !ggml_hrx_only_used_by(g, expand->src[0], 1) ||
        !ggml_hrx_only_used_by(g, expand, 1) || !ggml_hrx_only_used_by(g, mask32, 2)) {
        return -1;
    }
    ggml_tensor * map = gather->src[1];
    ggml_tensor * mask = mask32->src[0];
    const ggml_tensor * add_mask = result->src[1];
    if (add_mask != mask32 && (!add_mask || add_mask->op != GGML_OP_RESHAPE || add_mask->src[0] != mask32 ||
        !ggml_hrx_only_used_by(g, add_mask, 1))) {
        return -1;
    }
    // gfx1151, Qwen4 at 4352 cells: expansion and masking before top-k took 5 ms vs 43 ms across 80 strips.
    if (map->type != GGML_TYPE_I32 || !ggml_is_vector(map) || !ggml_is_contiguous(map) ||
        mask->type != GGML_TYPE_F16 || !ggml_is_matrix(mask) || !ggml_is_contiguous(mask) ||
        result->type != GGML_TYPE_F32 || !ggml_is_matrix(result) || !ggml_is_contiguous(result) ||
        mask->ne[0] != map->ne[0] || mask->ne[1] != score->ne[1] || !ggml_are_same_shape(mask, result) ||
        map->ne[0] < 4096 || map->ne[0] > 65536 || map->ne[0] % 256 != 0) {
        return -1;
    }
    inputs = { score, map, mask };
    return last;
}

void ggml_hrx_qsa_expand_alloc_deps(const ggml_hrx_device_context * dev, ggml_cgraph * g, ggml_backend_graph_optimize_params * params) {
    static const char * mode = std::getenv("GGML_HRX_QSA_EXPAND_DEPS");
    if (mode == nullptr || std::strcmp(mode, "1") != 0 || params == nullptr || params->add_alloc_dep == nullptr) {
        return;
    }
    for (int i = 0; i < g->n_nodes; ++i) {
        ggml_hrx_qsa_expand_inputs inputs;
        const int last = ggml_hrx_qsa_expand_match(dev, g, i, inputs);
        if (last < 0 || (g->nodes[i]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }
        // The fused gather reads these inputs when the final ADD writes the expanded scores.
        for (ggml_tensor * input : { inputs.score, inputs.map, inputs.mask }) {
            params->add_alloc_dep(params->user_data, input->view_src ? input->view_src : input, g->nodes[last]);
        }
    }
}

int ggml_hrx_fuse_qsa_expand_scores(ggml_backend_hrx_context * ctx, const ggml_cgraph * g, int i, std::vector<int> * absorbed) {
    ggml_hrx_qsa_expand_inputs inputs;
    const int last = ggml_hrx_qsa_expand_match(ctx->device, g, i, inputs);
    if (last < 0) {
        return -1;
    }
    const auto [score, map, mask] = inputs;
    const ggml_tensor * result = g->nodes[last];
    if (!ggml_hrx_tensor_on_device(score) || !ggml_hrx_tensor_on_device(map) ||
        !ggml_hrx_tensor_on_device(mask) || !ggml_hrx_tensor_on_device(result)) {
        return -1;
    }
    if (ggml_hrx_overlap(result, score) || ggml_hrx_overlap(result, map) || ggml_hrx_overlap(result, mask)) {
        return -1;
    }
    if (absorbed) {
        return last;
    }
    ggml_hrx_kernel_desc desc;
    desc.file   = "rows/qsa_expand_scores.loom";
    desc.symbol = "ggml_qsa_expand_scores_f32";
    const std::vector<const ggml_tensor *> writes = { result };
    const auto * saved = ctx->dispatch_writes;
    ctx->dispatch_writes = &writes;
    const auto cells = map->ne[0];
    const auto queries = score->ne[1];
    const bool ok = ggml_hrx_dispatch(ctx, ggml_hrx_get_kernel(ctx->device, desc), { cells, queries },
        { cells, score->ne[0], ggml_nelements(score), ggml_nelements(result) }, { score, map, mask, result });
    ctx->dispatch_writes = saved;
    return ok ? last : -1;
}

bool ggml_hrx_supports_get_rows(const ggml_hrx_device_context * dev, const ggml_tensor * op) {
    const ggml_tensor * src = op->src[0];
    const ggml_tensor * ids = op->src[1];
    if (src->type == GGML_TYPE_IQ4_NL) {
        static const char * embedding = std::getenv("GGML_HRX_IQ4_NL_GET_ROWS");
        static const char * ple = std::getenv("LLAMA_HRX_PLE_PACKED");
        const char * mode = src->ne[0] == 2048 ? (embedding ? embedding : "1") : src->ne[0] == 128 ? ple : nullptr;
        if (!mode || std::strcmp(mode, "1") != 0 || std::strcmp(dev->arch->name, "gfx1151") != 0) {
            return false;
        }
    }
    // i32 rows are copied as f32 bits.
    const bool i32 = src->type == GGML_TYPE_I32 && op->type == GGML_TYPE_I32;
    if ((src->type != GGML_TYPE_F32 && src->type != GGML_TYPE_F16 && src->type != GGML_TYPE_BF16 && src->type != GGML_TYPE_Q8_0 &&
         src->type != GGML_TYPE_Q4_K && src->type != GGML_TYPE_IQ4_NL && !i32) ||
        ids->type != GGML_TYPE_I32 || (op->type != GGML_TYPE_F32 && !i32)) {
        return false;
    }
    if (!ggml_is_contiguous(op)) {
        return false;
    }
    int64_t is[GGML_MAX_DIMS];
    int64_t ss[GGML_MAX_DIMS];
    int64_t span;
    if (!ggml_hrx_elem_strides(ids, is) || !ggml_hrx_rows_fits(ids) || !ggml_hrx_get_rows_src_strides(src, ss, &span)) {
        return false;
    }
    // Quantized rows use the 4-wide kernel and require adjacent blocks.
    const bool blocks = ggml_hrx_get_rows_blocks(src->type);
    if (blocks && (op->ne[0] % 4 != 0 || ss[0] != (int64_t) (ggml_type_size(src->type) / 2))) {
        return false;
    }
    // All indices must be below 2^31 - 8.
    return ggml_nelements(op) <= INT_MAX - 4096 && span <= INT_MAX - 4096;
}

bool ggml_hrx_op_get_rows(ggml_backend_hrx_context * ctx, const ggml_tensor * node) {
    const ggml_tensor * src = node->src[0];
    const ggml_tensor * ids = node->src[1];

    const int64_t n = ggml_nelements(node);
    if (n == 0) {
        return true;
    }

    int64_t ss[GGML_MAX_DIMS];
    int64_t is[GGML_MAX_DIMS];
    int64_t src_span;
    ggml_hrx_get_rows_src_strides(src, ss, &src_span);
    ggml_hrx_elem_strides(ids, is);

    const ggml_type src_type = src->type == GGML_TYPE_I32 ? GGML_TYPE_F32 : src->type;
    const bool      vec4     = node->ne[0] % 4 == 0 && (ggml_hrx_get_rows_blocks(src_type) || ss[0] == 1);
    if (src_type != GGML_TYPE_F32 || !vec4) {
        ggml_hrx_kernel_desc desc;
        desc.file   = "rows/get_rows_cvt.loom";
        desc.config = { { "ggml.get_rows.src_type", std::to_string((int) src_type) } };
        desc.config.push_back(ggml_hrx_elementwise_wg_config(ctx->device));
        if (vec4) {
            desc.symbol = "ggml_get_rows_x4";
            desc.libs   = { "motifs/common.loom", "motifs/float.loom", "motifs/q8_0.loom", "motifs/q4_k.loom" };
            ggml_hrx_kernel * kernel = ggml_hrx_get_kernel(ctx->device, desc);
            return ggml_hrx_dispatch(ctx, kernel, { n },
                {
                    n, node->ne[0], node->ne[1], node->ne[2],
                    src->ne[1], ss[1], ss[2], ss[3], src_span,
                    is[0], is[1], is[2], ggml_hrx_rows_span(ids),
                },
                { src, ids, node });
        }
        desc.symbol = "ggml_get_rows_x1";
        ggml_hrx_kernel * kernel = ggml_hrx_get_kernel(ctx->device, desc);
        return ggml_hrx_dispatch(ctx, kernel, { n },
            {
                n, node->ne[0], node->ne[1], node->ne[2],
                src->ne[1], ss[0], ss[1], ss[2], ss[3], src_span,
                is[0], is[1], is[2], ggml_hrx_rows_span(ids),
            },
            { src, ids, node });
    }

    const int64_t groups = ggml_hrx_stream_groups(ctx->device, n);

    ggml_hrx_kernel_desc desc;
    desc.file = "rows/get_rows_f32.loom";
    desc.config.push_back(ggml_hrx_elementwise_wg_config(ctx->device));
    if (groups > 0) {
        desc.symbol = "ggml_get_rows_f32_stream";
        ggml_hrx_kernel * kernel = ggml_hrx_get_kernel(ctx->device, desc);
        return ggml_hrx_dispatch(ctx, kernel, { groups },
            {
                n, groups, node->ne[0], node->ne[1], node->ne[2],
                src->ne[1], ss[1], ss[2], ss[3], src_span,
                is[0], is[1], is[2], ggml_hrx_rows_span(ids),
            },
            { src, ids, node });
    }
    desc.symbol = "ggml_get_rows_f32_rows";
    ggml_hrx_kernel * kernel = ggml_hrx_get_kernel(ctx->device, desc);

    return ggml_hrx_dispatch(ctx, kernel, { n },
        {
            n, node->ne[0], node->ne[1], node->ne[2],
            src->ne[1], ss[0], ss[1], ss[2], ss[3], src_span,
            is[0], is[1], is[2], ggml_hrx_rows_span(ids),
        },
        { src, ids, node });
}

static bool ggml_hrx_set_rows_packed_v(const ggml_tensor * op) {
    return ggml_get_op_params_i32(op, GGML_SET_ROWS_HRX_Q8_CACHE_PARAM) == GGML_SET_ROWS_HRX_PACKED_V_MARKER;
}

static bool ggml_hrx_set_rows_fused_v(const ggml_tensor * op) {
    return ggml_get_op_params_i32(op, GGML_SET_ROWS_HRX_Q8_CACHE_PARAM) == GGML_SET_ROWS_HRX_FUSED_V_MARKER;
}

bool ggml_hrx_supports_set_rows(const ggml_hrx_device_context * dev, const ggml_tensor * op) {
    const ggml_tensor * src = op->src[0];
    const ggml_tensor * ids = op->src[1];
    const bool fused = ggml_hrx_set_rows_fused_v(op);
    if (ggml_hrx_set_rows_packed_v(op) || fused) {
        const int64_t cap = fused ? std::min<int64_t>(65536, op->ne[1] / 2) : op->ne[1];
        const int64_t canonical = op->ne[1] - (fused ? cap : 0);
        return std::strcmp(dev->arch->name, "gfx1151") == 0 && dev->arch->wave64 &&
               op->type == GGML_TYPE_F16 && src->type == GGML_TYPE_F32 && ids->type == GGML_TYPE_I64 &&
               op->ne[0] == 512 && cap >= 2048 && cap <= 65536 && cap % 256 == 0 && canonical % 256 == 0 && canonical <= 131072 &&
               src->ne[0] == 512 && src->ne[1] >= 1 && src->ne[1] <= (fused ? 131072 : 32768) && src->ne[2] == 1 && src->ne[3] == 1 &&
               ids->ne[0] == src->ne[1] && ggml_is_vector(ids) && op->ne[2] == 1 && op->ne[3] == 1 &&
               ggml_is_contiguous(op) && ggml_is_contiguous(src) && ggml_is_contiguous(ids);
    }
    if (src->type != GGML_TYPE_F32 || (op->type != GGML_TYPE_F32 && op->type != GGML_TYPE_F16) ||
        (ids->type != GGML_TYPE_I64 && ids->type != GGML_TYPE_I32)) {
        return false;
    }
    int64_t s[GGML_MAX_DIMS];
    if (!ggml_hrx_elem_strides(src, s) || !ggml_hrx_elem_strides(ids, s) || !ggml_hrx_elem_strides(op, s)) {
        return false;
    }
    return ggml_hrx_rows_fits(op) && ggml_hrx_rows_fits(src) && ggml_hrx_rows_fits(ids);
}

bool ggml_hrx_op_set_rows(ggml_backend_hrx_context * ctx, const ggml_tensor * node) {
    const ggml_tensor * src = node->src[0];
    const ggml_tensor * ids = node->src[1];
    const bool fused = ggml_hrx_set_rows_fused_v(node);
    if (ggml_hrx_set_rows_packed_v(node) || fused) {
        if (!ggml_hrx_supports_set_rows(ctx->device, node) || ggml_hrx_offset(node) % 16 != 0 || ggml_hrx_offset(src) % 16 != 0) {
            return false;
        }
        const char * tiny_env = std::getenv("GGML_HRX_QSA_PACKED_V_TINY");
        const bool tiny = tiny_env && std::strcmp(tiny_env, "1") == 0 && src->ne[1] <= 8;
        ggml_hrx_kernel_desc packed;
        if (fused) {
            packed.file = tiny ? "rows/qsa_v_append_fused_tiny.loom" : "rows/qsa_v_append_fused.loom";
            packed.symbol = tiny ? "ggml_qsa_v_append_fused_tiny" : "ggml_qsa_v_append_fused";
        } else {
            packed.file = tiny ? "rows/qsa_v_append_packed_tiny.loom" : "rows/qsa_v_append_packed.loom";
            packed.symbol = tiny ? "ggml_qsa_v_append_packed_tiny" : "ggml_qsa_v_append_packed";
        }
        const int64_t cap = fused ? std::min<int64_t>(65536, node->ne[1] / 2) : node->ne[1];
        std::vector<int64_t> args = { src->ne[1], cap };
        if (fused) {
            args.push_back(node->ne[1] - cap);
        }
        return ggml_hrx_dispatch(ctx, ggml_hrx_get_kernel(ctx->device, packed), { tiny ? src->ne[1] : (src->ne[1] + 15) / 16 },
                                 args, { src, ids, node });
    }


    const int64_t n = ggml_nelements(src);
    if (n == 0) {
        return true;
    }

    int64_t ss[GGML_MAX_DIMS];
    int64_t is[GGML_MAX_DIMS];
    int64_t ds[GGML_MAX_DIMS];
    ggml_hrx_elem_strides(src, ss);
    ggml_hrx_elem_strides(ids, is);
    ggml_hrx_elem_strides(node, ds);

    ggml_hrx_kernel_desc desc;
    desc.file   = "rows/set_rows_f32.loom";
    desc.symbol = "ggml_set_rows_f32";
    desc.config = {
        { "ggml.set_rows.dst_type", node->type == GGML_TYPE_F16 ? "1" : "0" },
        { "ggml.set_rows.ids_i32", ids->type == GGML_TYPE_I32 ? "1" : "0" },
    };
    desc.config.push_back(ggml_hrx_elementwise_wg_config(ctx->device));
    ggml_hrx_kernel * kernel = ggml_hrx_get_kernel(ctx->device, desc);

    // node is the dst view. Its binding covers only the rows that the kernel can write.
    return ggml_hrx_dispatch(ctx, kernel, { n },
        {
            n, src->ne[0], src->ne[1], src->ne[2],
            ss[0], ss[1], ss[2], ss[3], ggml_hrx_rows_span(src),
            ids->ne[1], ids->ne[2], is[0], is[1], is[2], ggml_hrx_rows_span(ids),
            node->ne[1], ds[0], ds[1], ds[2], ds[3], ggml_hrx_rows_span(node),
        },
        { src, ids, node });
}
