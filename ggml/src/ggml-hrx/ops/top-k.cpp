#include "ggml-hrx-ops.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>

// Values of a row that the kernel keeps in workgroup memory: 32 KB of keys and indices.
static constexpr int64_t GGML_HRX_TOP_K_CAP = 4096;

bool ggml_hrx_supports_top_k(const ggml_hrx_device_context * dev, const ggml_tensor * op) {
    GGML_UNUSED(dev);
    const ggml_tensor * src = op->src[0];
    if (src->type != GGML_TYPE_F32 || op->type != GGML_TYPE_I32) {
        return false;
    }
    int64_t ss[GGML_MAX_DIMS];
    int64_t ds[GGML_MAX_DIMS];
    if (!ggml_hrx_elem_strides(src, ss) || !ggml_hrx_elem_strides(op, ds) || ss[0] != 1 || ds[0] != 1) {
        return false;
    }
    // The pairs of the two-step path take 8 bytes for each value.
    const int64_t max_elems = INT_MAX / 2 - 1024;
    return ggml_nelements(src) <= max_elems && (int64_t) (ggml_nbytes(src) / 4) <= max_elems && (int64_t) (ggml_nbytes(op) / 4) <= max_elems;
}

static bool ggml_hrx_top_k_dispatch(ggml_backend_hrx_context * ctx, bool in_pairs, bool out_pairs, int64_t wg, int64_t ne0,
                                    int64_t chunk, int64_t chunks, int64_t k, int64_t rows, const int64_t ne[2], const int64_t s[3],
                                    int64_t src_span, const int64_t d[3], int64_t dst_span, const ggml_tensor * src,
                                    const ggml_tensor * dst) {
    const bool lds = chunk <= GGML_HRX_TOP_K_CAP;

    ggml_hrx_kernel_desc desc;
    desc.file   = "sort/top_k_f32.loom";
    desc.symbol = "ggml_top_k_f32";
    static const char * weight4 = std::getenv("GGML_HRX_QSA_TOP_K_WEIGHT4");
    if (weight4 && std::strcmp(weight4, "1") == 0 && std::strcmp(ctx->device->arch->name, "gfx1151") == 0 &&
        !in_pairs && !out_pairs && !lds && wg == 1024 && chunks == 1 && chunk == ne0 && k == 2051 &&
        ne0 >= 8192 && ne0 <= 65536 && ne0 % 256 == 0 && rows >= 128 && rows <= 512 &&
        ggml_is_matrix(src) && ggml_is_matrix(dst) && ggml_is_contiguous(src) && ggml_is_contiguous(dst) &&
        src_span == rows * ne0 && dst_span == rows * k && !ggml_hrx_overlap(src, dst)) {
        desc.file   = "sort/top_k_f32_weight4.loom";
        desc.symbol = "ggml_top_k_f32_weight4";
    }
    desc.config = {
        { "ggml.top_k.in_pairs", in_pairs ? "1" : "0" },
        { "ggml.top_k.out_pairs", out_pairs ? "1" : "0" },
        { "ggml.top_k.lds", lds ? "1" : "0" },
        { "ggml.top_k.cap", lds ? std::to_string(GGML_HRX_TOP_K_CAP) : "64" },
        { "ggml.top_k.wg_size", std::to_string(wg) },
    };
    ggml_hrx_kernel * kernel = ggml_hrx_get_kernel(ctx->device, desc);

    return ggml_hrx_dispatch(ctx, kernel, { rows * chunks },
        { ne0, chunk, chunks, k, ne[0], ne[1], s[0], s[1], s[2], src_span, d[0], d[1], d[2], dst_span }, { src, dst });
}

bool ggml_hrx_op_top_k(ggml_backend_hrx_context * ctx, const ggml_tensor * node) {
    const ggml_tensor * src = node->src[0];
    if (ggml_nelements(node) == 0) {
        return true;
    }

    int64_t ss[GGML_MAX_DIMS];
    int64_t ds[GGML_MAX_DIMS];
    ggml_hrx_elem_strides(src, ss);
    ggml_hrx_elem_strides(node, ds);

    const int64_t n        = src->ne[0];
    const int64_t k        = node->ne[0];
    const int64_t rows     = ggml_nrows(src);
    const int64_t ne[2]    = { src->ne[1], src->ne[2] };
    const int64_t s[3]     = { ss[1], ss[2], ss[3] };
    const int64_t d[3]     = { ds[1], ds[2], ds[3] };
    const int64_t src_span = (int64_t) (ggml_nbytes(src) / 4);
    const int64_t dst_span = (int64_t) (ggml_nbytes(node) / 4);
    const int64_t norm_wg  = std::max<int64_t>(256, ctx->device->tune->norm_wg_size);

    // A long row in few rows goes in two steps: the top k of each chunk of at most CAP values, then the top k of these.
    // Both steps keep their values in workgroup memory, and the first step uses many workgroups (limits not tuned).
    const int64_t chunks = (n + GGML_HRX_TOP_K_CAP - 1) / GGML_HRX_TOP_K_CAP;
    const int64_t chunk  = (n + chunks - 1) / chunks;
    const int64_t pairs  = chunks * k;
    if (chunks > 1 && k <= chunk && 2 * pairs <= n && rows * chunks <= 64 * (int64_t) ctx->device->n_cu) {
        const ggml_tensor * part = ggml_hrx_scratch(ctx, (size_t) (rows * pairs * 2) * sizeof(int32_t));
        if (part == nullptr) {
            return false;
        }
        const int64_t part_span = rows * pairs * 2;
        const int64_t none[3]   = { 0, 0, 0 };
        if (!ggml_hrx_top_k_dispatch(ctx, false, true, norm_wg, n, chunk, chunks, k, rows, ne, s, src_span, none, part_span, src, part)) {
            return false;
        }
        const int64_t ps[3] = { 2 * pairs, 2 * pairs * ne[0], 2 * pairs * ne[0] * ne[1] };
        const int64_t wg    = pairs > GGML_HRX_TOP_K_CAP ? 1024 : norm_wg;
        return ggml_hrx_top_k_dispatch(ctx, true, false, wg, pairs, pairs, 1, k, rows, ne, ps, part_span, d, dst_span, part, node);
    }

    const int64_t wg = n > GGML_HRX_TOP_K_CAP ? 1024 : norm_wg;
    return ggml_hrx_top_k_dispatch(ctx, false, false, wg, n, n, 1, k, rows, ne, s, src_span, d, dst_span, src, node);
}

static constexpr int rank_bitmap_tag = 0x51535242;
static constexpr int rank_bitmap_tag_slot = GGML_MAX_OP_PARAMS/sizeof(int32_t) - 1;
static constexpr int rank_bitmap_visible_slot = rank_bitmap_tag_slot - 1;

static void ggml_hrx_rank_bitmap_cpu(ggml_tensor * dst, int ith, int nth, void *) {
    const auto * score = dst->src[0];
    const auto * map = dst->src[1];
    const auto * mask = dst->src[2];
    const auto * bias = dst->src[3];
    const bool visible = dst->op_params[rank_bitmap_visible_slot] != 0;
    const int64_t cells = map->ne[0];
    const int64_t words = cells/32;
    const auto * ids = static_cast<const int32_t *>(map->data);
    auto * out = static_cast<uint32_t *>(dst->data);
    std::vector<std::pair<uint32_t, uint32_t>> ranks(cells);
    for (int64_t q = ith; q < dst->ne[1]; q += nth) {
        const auto * row = reinterpret_cast<const float *>(static_cast<const char *>(score->data) + q*score->nb[1]);
        const auto * add = bias ? static_cast<const float *>(bias->data) + q*score->ne[0] : nullptr;
        const auto * m = reinterpret_cast<const ggml_fp16_t *>(static_cast<const char *>(mask->data) + q*mask->nb[1]);
        for (int64_t x = 0; x < cells; ++x) {
            const bool valid = ids[x] >= 0 && ids[x] < score->ne[0];
            float s = valid ? row[ids[x]] : 0.0f;
            if (valid && add) {
                s += add[ids[x]];
            }
            const float z = s + ggml_fp16_to_fp32(m[x]);
            uint32_t bits = 0;
            if (z != 0.0f) {
                std::memcpy(&bits, &z, sizeof(bits));
            }
            const uint32_t key = bits & 0x80000000u ? bits : bits ^ 0x7fffffffu;
            ranks[x] = { key, (uint32_t) x };
        }
        std::nth_element(ranks.begin(), ranks.begin() + 2051, ranks.end());
        auto * row_out = out + q*words;
        std::fill_n(row_out, words, 0u);
        for (int i = 0; i < 2051; ++i) {
            const uint32_t x = ranks[i].second;
            if (!visible || (m[x] & 0x7fff) < 0x7c00 || m[x] == 0x7c00) {
                row_out[x/32] |= 1u << (x%32);
            }
        }
    }
}

ggml_tensor * ggml_hrx_qsa_rank_bitmap(ggml_context * ctx, ggml_tensor * score, ggml_tensor * map, ggml_tensor * mask, bool visible) {
    ggml_tensor * bias = nullptr;
    // Keep the block add before the cell mask. Do not remove an in-place write or a requested output.
    if (score->op == GGML_OP_ADD && !score->view_src && !(score->flags & GGML_TENSOR_FLAG_OUTPUT) &&
        score->type == GGML_TYPE_F32 && score->src[0]->type == GGML_TYPE_F32 &&
        score->src[1]->type == GGML_TYPE_F32 && ggml_are_same_shape(score->src[0], score->src[1]) &&
        ggml_is_contiguous(score->src[0]) && ggml_is_contiguous(score->src[1])) {
        bias = score->src[1];
        score = score->src[0];
    }
    ggml_tensor * args[] = { score, map, mask, bias };
    auto * op = ggml_custom_4d(ctx, GGML_TYPE_I32, map->ne[0]/32, score->ne[1], 1, 1, args, bias ? 4 : 3,
            ggml_hrx_rank_bitmap_cpu, GGML_N_TASKS_MAX, nullptr);
    op->op_params[rank_bitmap_tag_slot] = rank_bitmap_tag;
    op->op_params[rank_bitmap_visible_slot] = visible;
    return op;
}

bool ggml_hrx_supports_qsa_rank_bitmap(const ggml_hrx_device_context * dev, const ggml_tensor * op) {
    if (op->op != GGML_OP_CUSTOM || op->op_params[rank_bitmap_tag_slot] != rank_bitmap_tag ||
        std::strcmp(dev->arch->name, "gfx1151") != 0) {
        return false;
    }
    const auto * score = op->src[0];
    const auto * map = op->src[1];
    const auto * mask = op->src[2];
    const auto * bias = op->src[3];
    return score && map && mask && score->type == GGML_TYPE_F32 && map->type == GGML_TYPE_I32 &&
           (!bias || (bias->type == GGML_TYPE_F32 && ggml_is_contiguous(bias) && ggml_are_same_shape(score, bias))) &&
           mask->type == GGML_TYPE_F16 && op->type == GGML_TYPE_I32 && ggml_is_vector(map) &&
           ggml_is_matrix(score) && ggml_is_matrix(mask) && ggml_is_matrix(op) &&
           ggml_is_contiguous(score) && ggml_is_contiguous(map) && ggml_is_contiguous(mask) && ggml_is_contiguous(op) &&
           score->ne[0] >= 1 && score->ne[0] <= 16384 && score->ne[1] >= 128 && score->ne[1] <= 512 &&
           map->ne[0] >= 4096 && map->ne[0] <= 49152 && map->ne[0] % 256 == 0 &&
           mask->ne[0] == map->ne[0] && mask->ne[1] == score->ne[1] &&
           op->ne[0] == map->ne[0]/32 && op->ne[1] == score->ne[1];
}

bool ggml_hrx_op_qsa_rank_bitmap(ggml_backend_hrx_context * ctx, const ggml_tensor * node) {
    if (!ggml_hrx_supports_qsa_rank_bitmap(ctx->device, node)) {
        return false;
    }
    const auto * score = node->src[0];
    const auto * map = node->src[1];
    const auto * mask = node->src[2];
    const auto * bias = node->src[3];
    const int64_t cells = map->ne[0];
    const int64_t cap = cells <= 8192 ? 2048 : cells <= 16384 ? 4096 : cells <= 32768 ? 8192 : 12288;
    ggml_hrx_kernel_desc desc;
    desc.file = "sort/qsa_rank_bitmap.loom";
    desc.symbol = "ggml_qsa_rank_bitmap";
    static const char * sample = std::getenv("GGML_HRX_QSA_RANK_SAMPLE");
    desc.config = {
        { "ggml.qsa_rank.bias", bias ? "1" : "0" },
        { "ggml.qsa_rank.groups", std::to_string(cap) },
        { "ggml.qsa_rank.wg", cells <= 16384 ? "256" : "512" },
        { "ggml.qsa_rank.visible", node->op_params[rank_bitmap_visible_slot] ? "1" : "0" },
        { "ggml.qsa_rank.sample", cells >= 8192 && sample && std::strcmp(sample, "1") == 0 ? "1" : "0" },
    };
    return ggml_hrx_dispatch(ctx, ggml_hrx_get_kernel(ctx->device, desc), { score->ne[1] },
        { cells, score->ne[0], ggml_nelements(score), ggml_nelements(mask), ggml_nelements(node) },
        { score, map, mask, bias ? bias : score, node });
}

static constexpr int visibility_tag = 0x51535649;

static void ggml_hrx_visibility_cpu(ggml_tensor * dst, int ith, int nth, void *) {
    const int64_t begin = dst->op_params[rank_bitmap_visible_slot];
    const int64_t complete = (begin + dst->ne[1])/4;
    for (int64_t q = ith; q < dst->ne[1]; q += nth) {
        const int64_t limit = begin + q + 1;
        if (dst->type == GGML_TYPE_F16) {
            auto * row = static_cast<ggml_fp16_t *>(dst->data) + q*dst->ne[0];
            for (int64_t x = 0; x < dst->ne[0]; ++x) {
                row[x] = ggml_fp32_to_fp16(x < limit ? 0.0f : -INFINITY);
            }
        } else {
            auto * row = static_cast<float *>(dst->data) + q*dst->ne[0];
            for (int64_t b = 0; b < dst->ne[0]; ++b) {
                row[b] = b > complete ? -INFINITY : b < limit/4 ? 0.0f : 1e9f;
            }
        }
    }
}

ggml_tensor * ggml_hrx_qsa_visibility(ggml_context * ctx, int32_t begin, int64_t cells, int64_t queries, bool bias) {
    auto * op = ggml_custom_4d(ctx, bias ? GGML_TYPE_F32 : GGML_TYPE_F16, bias ? cells/4 : cells, queries, 1, 1,
            nullptr, 0, ggml_hrx_visibility_cpu, GGML_N_TASKS_MAX, nullptr);
    op->op_params[rank_bitmap_tag_slot] = visibility_tag;
    op->op_params[rank_bitmap_visible_slot] = begin;
    return op;
}

bool ggml_hrx_supports_qsa_visibility(const ggml_hrx_device_context * dev, const ggml_tensor * op) {
    const int32_t begin = op->op_params[rank_bitmap_visible_slot];
    const bool bias = op->type == GGML_TYPE_F32;
    return op->op == GGML_OP_CUSTOM && op->op_params[rank_bitmap_tag_slot] == visibility_tag &&
           std::strcmp(dev->arch->name, "gfx1151") == 0 && (bias || op->type == GGML_TYPE_F16) &&
           ggml_is_matrix(op) && ggml_is_contiguous(op) && op->ne[0] % 64 == 0 &&
           op->ne[0] >= (bias ? 2048 : 8192) && op->ne[0] <= (bias ? 12288 : 49152) &&
           op->ne[1] >= 128 && op->ne[1] <= 32768 && begin >= 0 && begin + op->ne[1] <= op->ne[0]*(bias ? 4 : 1);
}

bool ggml_hrx_op_qsa_visibility(ggml_backend_hrx_context * ctx, const ggml_tensor * node) {
    ggml_hrx_kernel_desc desc;
    desc.file = "sort/qsa_visibility.loom";
    desc.symbol = "ggml_qsa_visibility";
    return ggml_hrx_dispatch(ctx, ggml_hrx_get_kernel(ctx->device, desc), { node->ne[0]/64, node->ne[1] },
            { node->ne[0], node->ne[1], node->op_params[rank_bitmap_visible_slot], node->type == GGML_TYPE_F32 }, { node });
}
