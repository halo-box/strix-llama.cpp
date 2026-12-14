#include "models.h"
#include "../prefix.h"
#include "llama-impl.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-memory-recurrent.h"
#include "llama-ple-disk.h"
#include "llama-ple-async.h"
#include "llama-sampler.h"

#ifdef LLAMA_USE_EXL3
#include "exl3.h"
#endif

#include <algorithm>
#include <numeric>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <cinttypes>
#include <cstdint>
#include <cstring>
#include <cstdlib>

#if defined(__linux__) || defined(__APPLE__)
#include <sys/mman.h>
#include <unistd.h>
#endif

// defined below, used by the graph constructor
static bool    qwen4exp_last_attn_trim();
static int64_t qwen4exp_query_strip(int64_t n_tokens, int64_t n_stream);
static int64_t qwen4exp_score_strip(int64_t n_tokens, int64_t n_stream, int64_t n_blocks, int64_t n_idx_h);
static constexpr int qsa_graph_bitmap_slot = GGML_MAX_OP_PARAMS/sizeof(int32_t) - 3;

// the PLE row gather of a batch, defined below set_input
static void qwen4exp_ple_gather_sync(const llama_model_qwen4exp & pmodel, const int32_t * idx, size_t n_rows, float * dst);

// a context's prefetch state: its ring of PLE rows gathered ahead
struct qwen4exp_prefetch : public llama_model_prefetch {
    llama_ple_async ring;
    qwen4exp_prefetch(int64_t n_heads, int64_t dim, llama_ple_async::gather_fn fn) : ring(n_heads, dim, std::move(fn)) {}
};

static llama_ple_async * qwen4exp_ring(llama_model_prefetch * state) {
    return state ? &static_cast<qwen4exp_prefetch *>(state)->ring : nullptr;
}

// [TAG_QWEN4_REIMPLEMENT]
// TODO: this graph implementation is pending complete reimplementation - do not use it as a reference

// bad metadata must be catchable: GGML_ASSERT aborts the whole process
static void qwen4exp_require_nonzero(const llama_model_loader & ml, llm_kv kid, uint32_t value) {
    if (value == 0) {
        throw std::runtime_error(format("%s must be greater than zero, got %u", ml.llm_kv(kid).c_str(), value));
    }
}

// get_arr() copies a short array as-is, leaving a zero tail the n-gram hash silently drops
static void qwen4exp_require_arr_len(llama_model_loader & ml, llm_kv kid, uint32_t n_min) {
    uint32_t n_arr = 0;
    ml.get_arr_n(kid, n_arr, true);
    if (n_arr < n_min) {
        throw std::runtime_error(format("%s has %u entries, but at least %u are required",
                                        ml.llm_kv(kid).c_str(), n_arr, n_min));
    }
}

static const llama_model & qwen4exp_shared_model(const llama_cparams & cparams, const llama_model & model, const char * name) {
    if (cparams.ctx_other == nullptr) {
        throw std::runtime_error(format("QWEN4EXP MTP: this draft head has no '%s' of its own; "
                                        "load it as a draft of its target model (-md), not on its own", name));
    }
    const llama_model & other = *llama_get_model(cparams.ctx_other);
    if (other.hparams.n_embd != model.hparams.n_embd || other.vocab.n_tokens() != model.vocab.n_tokens()) {
        throw std::runtime_error(format("QWEN4EXP MTP: draft and target disagree on the shape of '%s'", name));
    }
    return other;
}

void llama_model_qwen4exp::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all, false);
    ml.get_key(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, hparams.n_ff_shexp, false);
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,       hparams.f_norm_rms_eps);

    ml.get_key_or_arr(LLM_KV_ROPE_DIMENSION_SECTIONS,    hparams.rope_sections, 4, true);

    ml.get_key(LLM_KV_SSM_CONV_KERNEL,    hparams.ssm_d_conv);
    ml.get_key(LLM_KV_SSM_INNER_SIZE,     hparams.ssm_d_inner);
    ml.get_key(LLM_KV_SSM_STATE_SIZE,     hparams.ssm_d_state);
    ml.get_key(LLM_KV_SSM_TIME_STEP_RANK, hparams.ssm_dt_rank);
    ml.get_key(LLM_KV_SSM_GROUP_COUNT,    hparams.ssm_n_group);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_CONV_KERNEL,    hparams.ssm_d_conv);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_INNER_SIZE,     hparams.ssm_d_inner);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_STATE_SIZE,     hparams.ssm_d_state);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_TIME_STEP_RANK, hparams.ssm_dt_rank);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_GROUP_COUNT,    hparams.ssm_n_group);

    // HC; low_rank is qwen4exp-specific, DeepSeek-V4 leaves it absent (full rank)
    ml.get_key(LLM_KV_HYPER_CONNECTION_COUNT,    hparams.dsv4_hc_mult);
    ml.get_key(LLM_KV_HYPER_CONNECTION_LOW_RANK, hparams.hc_low_rank);
    // a count of 1 has nothing to mix: transformers configuration_qwen4_exp.py:196, vLLM
    // config.py:49 and SGLang configs/qwen4_exp.py:38 all raise on hc_count <= 1
    if (hparams.dsv4_hc_mult <= 1) {
        throw std::runtime_error(format("%s must be greater than one, got %u",
                                        ml.llm_kv(LLM_KV_HYPER_CONNECTION_COUNT).c_str(), hparams.dsv4_hc_mult));
    }
    qwen4exp_require_nonzero(ml, LLM_KV_HYPER_CONNECTION_LOW_RANK, hparams.hc_low_rank);
    hparams.n_embd_out_impl = hparams.dsv4_hc_mult * hparams.n_embd;


    ml.get_key(LLM_KV_NEXTN_PREDICT_LAYERS, hparams.n_layer_nextn, false);
    {   // The Qwen4 MTP head takes its hidden row normed over the full hc*n_embd width (ggml-org #33778), the
        // Flash-Next preview head takes it normed per hc stream. No GGUF key says which: use the pre-tokenizer.
        std::string tokenizer_pre;
        ml.get_key(LLM_KV_TOKENIZER_PRE, tokenizer_pre, false);
        hparams.nextn_hnorm_full = tokenizer_pre == "qwen4";
    }
    ml.get_key(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);
    qwen4exp_require_nonzero(ml, LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
    qwen4exp_require_nonzero(ml, LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
    qwen4exp_require_nonzero(ml, LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);
    ml.get_key_or_arr(LLM_KV_ATTENTION_COMPRESS_RATIOS, hparams.dsv4_compress_ratios, hparams.n_layer_all, false);

    {   // The converted GGUF leaves the nextn/MTP layer's compress ratio at 0, but the MTP sidecar ships
        // blk.N.indexer.* and the reference runs that layer with the same sparse attention as the trunk, so
        // inherit the trunk's ratio.
        if (hparams.n_layer_nextn > 0 && hparams.indexer_head_size > 0) {
            int32_t trunk_r = 0;
            for (uint32_t j = 0; j < hparams.n_layer(); ++j) {
                if (hparams.dsv4_compress_ratios[j] > 0) { trunk_r = hparams.dsv4_compress_ratios[j]; }
            }
            for (uint32_t j = hparams.n_layer(); j < hparams.n_layer_all && trunk_r > 0; ++j) {
                if (hparams.dsv4_compress_ratios[j] == 0) {
                    hparams.dsv4_compress_ratios[j] = trunk_r;
                    LLAMA_LOG_INFO("%s: nextn layer %u compress ratio 0 -> %d\n", __func__, j, trunk_r);
                }
            }
        }
    }

    // PLE n-gram hash embeddings; if the key group is absent every field stays zero
    hparams.is_ple_impl.reset();
    hparams.ple_n_heads = 0;

    uint32_t n_ple = 0;
    ml.get_arr_n(LLM_KV_PLE_LAYERS, n_ple, false);
    if (n_ple > 0) {
        std::vector<uint32_t> ple_layers;
        ml.get_arr(LLM_KV_PLE_LAYERS, ple_layers);
        if (n_ple != 1) {
            // hparams holds one set of hash constants, so several PLE modules cannot be represented
            throw std::runtime_error(format("%s lists %u layers, but only one PLE layer is supported",
                                            ml.llm_kv(LLM_KV_PLE_LAYERS).c_str(), n_ple));
        }
        for (uint32_t il : ple_layers) {
            if (il >= hparams.n_layer_all) {
                throw std::runtime_error(format("PLE layer %u is out of range", il));
            }
            hparams.is_ple_impl.set(il);
        }

        ml.get_key(LLM_KV_PLE_NGRAM_SIZE,      hparams.ple_ngram_size);
        ml.get_key(LLM_KV_PLE_HEADS_PER_NGRAM, hparams.ple_heads_per_ngram);
        ml.get_key(LLM_KV_PLE_CONV_KERNEL,     hparams.ple_conv_kernel);
        ml.get_key(LLM_KV_PLE_EOS_TOKEN_ID,    hparams.ple_eos_token_id);
        // optional: files written before this key fall back to the EOS token
        ml.get_key(LLM_KV_PLE_IMAGE_TOKEN_ID,  hparams.ple_image_token_id, false);
        ml.get_key(LLM_KV_EMBEDDING_LENGTH_PER_LAYER, hparams.n_embd_per_layer);
        qwen4exp_require_nonzero(ml, LLM_KV_PLE_CONV_KERNEL,             hparams.ple_conv_kernel);
        qwen4exp_require_nonzero(ml, LLM_KV_EMBEDDING_LENGTH_PER_LAYER,  hparams.n_embd_per_layer);

        hparams.ple_n_heads  = (hparams.ple_ngram_size - 1) * hparams.ple_heads_per_ngram;
        hparams.ple_head_dim = hparams.n_embd_per_layer;
        hparams.ple_embd_token = hparams.ple_image_token_id != 0
            ? (llama_token) hparams.ple_image_token_id
            : (llama_token) hparams.ple_eos_token_id;
        if (hparams.ple_ngram_size < 2 || hparams.ple_ngram_size > LLAMA_MAX_PLE_NGRAM) {
            throw std::runtime_error(format("PLE n-gram size %u is out of range", hparams.ple_ngram_size));
        }
        if (hparams.ple_n_heads == 0 || hparams.ple_n_heads > LLAMA_MAX_PLE_HEADS) {
            throw std::runtime_error(format("PLE head count %u is out of range", hparams.ple_n_heads));
        }

        qwen4exp_require_arr_len(ml, LLM_KV_PLE_LAYER_MULTIPLIERS, hparams.ple_ngram_size);
        qwen4exp_require_arr_len(ml, LLM_KV_PLE_HEAD_OFFSETS,      hparams.ple_n_heads);
        qwen4exp_require_arr_len(ml, LLM_KV_PLE_HEAD_VOCAB_SIZES,  hparams.ple_n_heads);

        ml.get_arr(LLM_KV_PLE_LAYER_MULTIPLIERS, hparams.ple_layer_multipliers);

        // the file stores the head ranges as uint64, so read at that width and narrow to the int32 the gather uses
        std::array<uint64_t, LLAMA_MAX_PLE_HEADS> head_offsets     = {};
        std::array<uint64_t, LLAMA_MAX_PLE_HEADS> head_vocab_sizes = {};
        ml.get_arr(LLM_KV_PLE_HEAD_OFFSETS,     head_offsets);
        ml.get_arr(LLM_KV_PLE_HEAD_VOCAB_SIZES, head_vocab_sizes);
        for (uint32_t h = 0; h < hparams.ple_n_heads; ++h) {
            if (head_vocab_sizes[h] == 0 ||
                head_offsets[h]     > INT32_MAX ||
                head_vocab_sizes[h] > INT32_MAX ||
                head_offsets[h] + head_vocab_sizes[h] > INT32_MAX) {
                throw std::runtime_error(format("PLE head %u range does not fit the int32 row index", h));
            }
            hparams.ple_head_offsets[h]     = (uint32_t) head_offsets[h];
            hparams.ple_head_vocab_sizes[h] = (uint32_t) head_vocab_sizes[h];
        }
    }

    // linear attention everywhere except every full_attention_interval-th layer
    if (!ml.get_key_or_arr(LLM_KV_ATTENTION_RECURRENT_LAYERS, hparams.is_recr_impl, hparams.n_layer_all, false)) {
        uint32_t full_attn_interval = 4;
        ml.get_key(LLM_KV_FULL_ATTENTION_INTERVAL, full_attn_interval, false);
        qwen4exp_require_nonzero(ml, LLM_KV_FULL_ATTENTION_INTERVAL, full_attn_interval);
        for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
            hparams.is_recr_impl[i] = (i < hparams.n_layer()) && ((i + 1) % full_attn_interval != 0);
        }
    }

    // the PLE conv history is a row of the recurrent cache, which linear layers alone have
    for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
        if (hparams.is_ple(i) && !hparams.is_recr(i)) {
            throw std::runtime_error(format("PLE layer %u is not a linear attention layer", i));
        }
    }

    switch (hparams.n_layer()) {
        case 40: type = LLM_TYPE_35B_A3B; break;
        case 48: type = LLM_TYPE_A3B; break;
        default: type = LLM_TYPE_UNKNOWN;
    }
}

void llama_model_qwen4exp::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t hc_dim = hc * n_embd;
    const int64_t hc_lr  = hparams.hc_low_rank;

    // An MTP-only file carries just the draft block; a "shared" one also leaves the token embeddings, the
    // final mixer and the LM head to the target model it is loaded against (ctx_other)
    const bool mtp_only    = hparams.n_layer_nextn > 0 && ml.get_weight("blk.0.hc_attn_norm.weight") == nullptr;

    auto split_merged = [&](int il) {
        const int64_t n_v_heads = hparams.ssm_dt_rank;
        const int64_t qkv_dim   = hparams.ssm_d_state * (hparams.ssm_n_group * 2 + n_v_heads);
        ml.split_weight(tn(LLM_TENSOR_HC_ATTN_DOWN_INJECT, "weight", il).str(), tn(LLM_TENSOR_HC_ATTN_DOWN, "weight", il).str(), hc_lr,
                tn(LLM_TENSOR_HC_ATTN_INJECT, "weight", il).str());
        ml.split_weight(tn(LLM_TENSOR_HC_FFN_DOWN_INJECT, "weight", il).str(), tn(LLM_TENSOR_HC_FFN_DOWN, "weight", il).str(), hc_lr,
                tn(LLM_TENSOR_HC_FFN_INJECT, "weight", il).str());
        ml.split_weight(tn(LLM_TENSOR_ATTN_QKV_GATE, "weight", il).str(), tn(LLM_TENSOR_ATTN_QKV, "weight", il).str(), qkv_dim,
                tn(LLM_TENSOR_ATTN_GATE, "weight", il).str());
        ml.split_weight(tn(LLM_TENSOR_SSM_BETA_ALPHA_CAT, "weight", il).str(), tn(LLM_TENSOR_SSM_BETA, "weight", il).str(), n_v_heads,
                tn(LLM_TENSOR_SSM_ALPHA, "weight", il).str());
    };
    for (int il = 0; il < n_layer + (int) hparams.n_layer_nextn; ++il) {
        split_merged(il);
    }
    const int  trunk_flags = mtp_only ? TENSOR_NOT_REQUIRED : 0;

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, trunk_flags);

    // there is no output_norm: the final hyper-connection mixer carries it
    // the gammas load as [n_embd, hc] so the grouped norm multiplies them without a graph reshape
    hc_head_norm = create_tensor(tn(LLM_TENSOR_HC_HEAD_NORM, "weight"), { n_embd, hc }, TENSOR_ALLOW_RESHAPE | trunk_flags);
    hc_head_down = create_tensor(tn(LLM_TENSOR_HC_HEAD_DOWN, "weight"), { hc_dim, hc_lr }, trunk_flags);
    hc_head_up   = create_tensor(tn(LLM_TENSOR_HC_HEAD_UP,   "weight"), { hc_lr, hc_dim }, trunk_flags);

    output = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), { n_embd, n_vocab }, TENSOR_NOT_REQUIRED);
    if (output == NULL && tok_embd != NULL) {
        output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, TENSOR_DUPLICATED);
    }

    // flat [ple_head_dim, n_rows] gather target
    if (hparams.ple_n_heads > 0) {
        // the head ranges are what the gather indexes, so they set the minimum row count
        int64_t ple_rows = 0;
        for (uint32_t h = 0; h < hparams.ple_n_heads; ++h) {
            ple_rows = std::max(ple_rows, (int64_t) hparams.ple_head_offsets[h] + hparams.ple_head_vocab_sizes[h]);
        }

        // the converter pads the table; a model synthesised from metadata has no tensor to ask
        // an EXL3 file holds the rows quantized (exllamav3 ngram_codec.py) as "<name>.exl3r_trellis", one ring of
        // 1 + ple_head_dim*K/16 int16 per row, next to the F16 bias of every hash head
        const std::string ple_name = tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "weight").str();
        const std::string ple_exl3 = tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "exl3r_trellis").str();
        const auto * ple_quant = hparams.exl3_codebook >= 0 ? ml.get_weight(ple_exl3.c_str()) : nullptr;
        const auto * ple_w = ple_quant ? ple_quant : ml.get_weight(ple_name.c_str());
        if (ple_quant) {
#ifdef LLAMA_USE_EXL3
            if (hparams.ple_head_dim != GGML_EXL3_ROW_DIM) {
                throw std::runtime_error(format("EXL3 n-gram table '%s' has width %u, expected %d", ple_exl3.c_str(), hparams.ple_head_dim, GGML_EXL3_ROW_DIM));
            }
#endif
            ple_exl3_bias = create_tensor(tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "exl3r_bias"), { hparams.ple_head_dim, hparams.ple_n_heads }, 0);
        }
        if (ple_w) {
            if (ple_w->tensor->ne[1] < ple_rows) {
                throw std::runtime_error(format("%s has %" PRId64 " rows, too few for the PLE head ranges (%" PRId64 ")",
                                                ple_name.c_str(), ple_w->tensor->ne[1], ple_rows));
            }
            ple_rows = ple_w->tensor->ne[1];
        }

        // --lazy-mode on-direct: the tensor is counted as created but never allocated, mapped or read; each
        // ubatch preads exactly the rows it gathers (llm_graph_input_ple::set_input) through the page cache.
        // A model with no tensor to read from stays on the lazy path.
        const bool ple_on_disk = params.lazy_mode == LLAMA_LAZY_MODE_DIRECT;

        if (ple_on_disk && ple_w) {
            llama_ple_disk::params dp;
            dp.direct_io = false; // page-cached, so qwen4exp_ple_advise's readahead advice can land
            if (ple_exl3_bias) {
                // The row cache keeps the stored rings (62 B a row at K = 3) rather than decoded rows (640 B): on
                // Flash-Next 1.66bpw_h4_ng3 over 45k natural tokens (309k distinct rows) the default 256 MiB holds
                // 2^22 rings and reads 0.15% more rows than the compulsory misses (2^18 decoded rows: 2.1% more).
                // A hit decodes its ring again in 2.3 us, a cold read from a USB SSD takes 0.2-0.5 ms.
                dp.ne_out = hparams.ple_head_dim;
                // O_DIRECT keeps the table out of the page cache: buffered reads leave a 4 KiB page per distinct
                // row (191 MB after one 3600-token prompt) and are no faster (prefill 412 vs 411 tok/s, decode
                // 25.18 vs 25.17). Buffered reads help only batches of >= 4096 tokens (qwen4exp_ple_advise):
                // 460 instead of 409 tok/s on an 8192-token prompt (479 resident), with 427 MB in the page cache.
                dp.direct_io = true;
            }
            if (const char * e = getenv("LLAMA_PLE_DIRECT")) { dp.direct_io = atoi(e) != 0; }
            if (const char * e = getenv("LLAMA_HRX_PLE_FILE_MAP")) {
                auto dev = dev_output();
                dp.buffered_map = atoi(e) != 0 && dev && strncmp(ggml_backend_dev_name(dev), "HRX", 3) == 0 &&
                        ple_w->tensor->type == GGML_TYPE_IQ4_NL;
            }

            ple_disk = std::make_shared<llama_ple_disk>(ml.fnames.at(ple_w->idx), ple_w->offs,
                                                        ple_w->tensor->type, ple_w->tensor->ne[0], ple_rows, dp);
            LLAMA_LOG_INFO("%s: PLE n-gram table stays on disk: %s\n", __func__, ple_disk->describe().c_str());

            per_layer_tok_embd = create_tensor(tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "weight"),
                                               { hparams.ple_head_dim, ple_rows }, TENSOR_SKIP);
        } else {
            per_layer_tok_embd = create_tensor(tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "weight"),
                                               { hparams.ple_head_dim, ple_rows }, TENSOR_READ_LAZY);
        }
        if (ple_quant) {
            ple_exl3_k = (int32_t) ((ple_w->tensor->ne[0] - 1)*16/hparams.ple_head_dim);
        }
        // an FP8 table keeps its checkpoint bytes, so its per-tensor scale is applied after the gather
        per_layer_tok_embd_s = create_tensor(tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "scale"), { 1 }, TENSOR_NOT_REQUIRED);
        if (per_layer_tok_embd_s && per_layer_tok_embd_s->type != GGML_TYPE_F32) {
            throw std::runtime_error(format("%s must be F32", per_layer_tok_embd_s->name));
        }
    }

    // keep walking the trunk of an MTP-only file so the per-layer bookkeeping still runs, with its tensors absent

    for (int il = 0; il < n_layer; ++il) {
        auto & layer = layers[il];

        const int64_t n_ff_exp   = hparams.n_ff_exp() ? hparams.n_ff_exp() : n_ff / std::max<int64_t>(n_expert_used, 1);
        const int64_t n_ff_shexp = hparams.n_ff_shexp ? hparams.n_ff_shexp : n_ff;

        const int64_t head_k_dim = hparams.ssm_d_state;
        const int64_t head_v_dim = hparams.ssm_d_state;
        const int64_t n_k_heads  = hparams.ssm_n_group;
        const int64_t n_v_heads  = hparams.ssm_dt_rank;
        const int64_t key_dim    = head_k_dim * n_k_heads;
        const int64_t value_dim  = head_v_dim * n_v_heads;
        const int64_t conv_dim   = key_dim * 2 + value_dim;

        // two HC modules per layer: before the token mixer, before the MoE
        layer.hc_attn_norm   = create_tensor(tn(LLM_TENSOR_HC_ATTN_NORM,   "weight", il), { n_embd, hc }, TENSOR_ALLOW_RESHAPE | trunk_flags);
        layer.hc_attn_down   = create_tensor(tn(LLM_TENSOR_HC_ATTN_DOWN,   "weight", il), { hc_dim, hc_lr }, trunk_flags);
        layer.hc_attn_up     = create_tensor(tn(LLM_TENSOR_HC_ATTN_UP,     "weight", il), { hc_lr, hc_dim }, trunk_flags);
        layer.hc_attn_inject = create_tensor(tn(LLM_TENSOR_HC_ATTN_INJECT, "weight", il), { hc_dim, hc }, trunk_flags);
        layer.hc_ffn_norm    = create_tensor(tn(LLM_TENSOR_HC_FFN_NORM,    "weight", il), { n_embd, hc }, TENSOR_ALLOW_RESHAPE | trunk_flags);
        layer.hc_ffn_down    = create_tensor(tn(LLM_TENSOR_HC_FFN_DOWN,    "weight", il), { hc_dim, hc_lr }, trunk_flags);
        layer.hc_ffn_up      = create_tensor(tn(LLM_TENSOR_HC_FFN_UP,      "weight", il), { hc_lr, hc_dim }, trunk_flags);
        layer.hc_ffn_inject  = create_tensor(tn(LLM_TENSOR_HC_FFN_INJECT,  "weight", il), { hc_dim, hc }, trunk_flags);

        if (!hparams.is_recr(il)) {
            // full attention: wq holds [q|gate] interleaved per head
            create_tensor_qkv(layer, il, n_embd, n_embd_head_k * n_head * 2, n_embd_k_gqa, n_embd_v_gqa, trunk_flags);
            layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", il), { n_embd_head_k * n_head, n_embd }, trunk_flags);

            layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", il), { n_embd_head_k }, trunk_flags);
            layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", il), { n_embd_head_k }, trunk_flags);

            const int64_t idx_dim = hparams.indexer_head_size;
            layer.index_q_proj = create_tensor(tn(LLM_TENSOR_INDEXER_Q_PROJ, "weight", il), { n_embd, hparams.indexer_n_head * idx_dim }, trunk_flags);
            layer.index_k_proj = create_tensor(tn(LLM_TENSOR_INDEXER_K_PROJ, "weight", il), { n_embd, idx_dim }, trunk_flags);
            layer.index_q_norm = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM, "weight", il), { idx_dim }, trunk_flags);
            layer.index_k_norm = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM, "weight", il), { idx_dim }, trunk_flags);
        } else {
            layer.wqkv       = create_tensor(tn(LLM_TENSOR_ATTN_QKV,   "weight", il), { n_embd, key_dim * 2 + value_dim }, trunk_flags);
            layer.wqkv_gate  = create_tensor(tn(LLM_TENSOR_ATTN_GATE,  "weight", il), { n_embd, value_dim }, trunk_flags);
            layer.ssm_conv1d = create_tensor(tn(LLM_TENSOR_SSM_CONV1D, "weight", il), { hparams.ssm_d_conv, conv_dim }, trunk_flags);
            layer.ssm_dt     = create_tensor(tn(LLM_TENSOR_SSM_DT,     "bias",   il), { hparams.ssm_dt_rank }, trunk_flags);
            layer.ssm_a      = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN,         il), { hparams.ssm_dt_rank }, trunk_flags);
            layer.ssm_beta   = create_tensor(tn(LLM_TENSOR_SSM_BETA,   "weight", il), { n_embd, n_v_heads }, trunk_flags);
            layer.ssm_alpha  = create_tensor(tn(LLM_TENSOR_SSM_ALPHA,  "weight", il), { n_embd, n_v_heads }, trunk_flags);
            layer.ssm_norm   = create_tensor(tn(LLM_TENSOR_SSM_NORM,   "weight", il), { head_v_dim }, trunk_flags);
            layer.ssm_out    = create_tensor(tn(LLM_TENSOR_SSM_OUT,    "weight", il), { value_dim, n_embd }, trunk_flags);
        }

        if (hparams.is_ple(il)) {
            layer.ple_key        = create_tensor(tn(LLM_TENSOR_PLE_KEY,        "weight", il), { n_embd, hc_dim }, trunk_flags);
            layer.ple_value      = create_tensor(tn(LLM_TENSOR_PLE_VALUE,      "weight", il), { n_embd, n_embd }, trunk_flags);
            layer.ple_norm_key   = create_tensor(tn(LLM_TENSOR_PLE_NORM_KEY,   "weight", il), { n_embd, hc }, TENSOR_ALLOW_RESHAPE | trunk_flags);
            layer.ple_norm_query = create_tensor(tn(LLM_TENSOR_PLE_NORM_QUERY, "weight", il), { n_embd, hc }, TENSOR_ALLOW_RESHAPE | trunk_flags);
            layer.ple_norm_conv  = create_tensor(tn(LLM_TENSOR_PLE_NORM_CONV,  "weight", il), { n_embd, hc }, TENSOR_ALLOW_RESHAPE | trunk_flags);
            layer.ple_conv1d     = create_tensor(tn(LLM_TENSOR_PLE_CONV1D,     "weight", il), { hparams.ple_conv_kernel, hc_dim }, trunk_flags);
        }

        if (n_expert == 0) {
            layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", il), { n_embd, hparams.n_ff(il) }, trunk_flags);
            layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", il), { n_embd, hparams.n_ff(il) }, trunk_flags);
            layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", il), { hparams.n_ff(il), n_embd }, trunk_flags);
            continue;
        }

        layer.ffn_gate_inp  = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,  "weight", il), { n_embd, n_expert }, trunk_flags);
        layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", il), { n_ff_exp, n_embd, n_expert }, trunk_flags);
        create_tensor_gate_up_exps(layer, il, n_embd, n_ff_exp, n_expert, trunk_flags);

        layer.ffn_gate_inp_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP_SHEXP, "weight", il), { n_embd }, trunk_flags);
        layer.ffn_gate_shexp     = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP,     "weight", il), { n_embd, n_ff_shexp }, trunk_flags);
        layer.ffn_up_shexp       = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,       "weight", il), { n_embd, n_ff_shexp }, trunk_flags);
        layer.ffn_down_shexp     = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP,     "weight", il), { n_ff_shexp, n_embd }, trunk_flags);
    }
    // The MTP draft block sits one past the trunk. It is a full qwen4exp layer plus the
    // three nextn tensors, and is skipped unless the file is opened as a draft.
    for (int il = n_layer; il < n_layer + (int) hparams.n_layer_nextn; ++il) {
        auto & layer = layers[il];

        const int flags = ml.load_mtp ? 0 : TENSOR_SKIP;

        const int64_t n_ff_exp   = hparams.n_ff_exp() ? hparams.n_ff_exp() : n_ff / n_expert_used;
        const int64_t n_ff_shexp = hparams.n_ff_shexp ? hparams.n_ff_shexp : n_ff;
        const int64_t idx_dim    = hparams.indexer_head_size;

        layer.hc_attn_norm   = create_tensor(tn(LLM_TENSOR_HC_ATTN_NORM,   "weight", il), { n_embd, hc }, TENSOR_ALLOW_RESHAPE | flags);
        layer.hc_attn_down   = create_tensor(tn(LLM_TENSOR_HC_ATTN_DOWN,   "weight", il), { hc_dim, hc_lr }, flags);
        layer.hc_attn_up     = create_tensor(tn(LLM_TENSOR_HC_ATTN_UP,     "weight", il), { hc_lr, hc_dim }, flags);
        layer.hc_attn_inject = create_tensor(tn(LLM_TENSOR_HC_ATTN_INJECT, "weight", il), { hc_dim, hc }, flags);
        layer.hc_ffn_norm    = create_tensor(tn(LLM_TENSOR_HC_FFN_NORM,    "weight", il), { n_embd, hc }, TENSOR_ALLOW_RESHAPE | flags);
        layer.hc_ffn_down    = create_tensor(tn(LLM_TENSOR_HC_FFN_DOWN,    "weight", il), { hc_dim, hc_lr }, flags);
        layer.hc_ffn_up      = create_tensor(tn(LLM_TENSOR_HC_FFN_UP,      "weight", il), { hc_lr, hc_dim }, flags);
        layer.hc_ffn_inject  = create_tensor(tn(LLM_TENSOR_HC_FFN_INJECT,  "weight", il), { hc_dim, hc }, flags);

        create_tensor_qkv(layer, il, n_embd, n_embd_head_k * n_head * 2, n_embd_k_gqa, n_embd_v_gqa, flags);
        layer.wo          = create_tensor(tn(LLM_TENSOR_ATTN_OUT,    "weight", il), { n_embd_head_k * n_head, n_embd }, flags);
        layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", il), { n_embd_head_k }, flags);
        layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", il), { n_embd_head_k }, flags);

        // the draft runs the trunk's sparse attention when its context carries an indexer cache, so load the
        // indexer weights when the sidecar ships them (a sidecar without them attends dense)
        const int idx_flags = flags | TENSOR_NOT_REQUIRED;
        layer.index_q_proj = create_tensor(tn(LLM_TENSOR_INDEXER_Q_PROJ, "weight", il), { n_embd, hparams.indexer_n_head * idx_dim }, idx_flags);
        layer.index_k_proj = create_tensor(tn(LLM_TENSOR_INDEXER_K_PROJ, "weight", il), { n_embd, idx_dim }, idx_flags);
        layer.index_q_norm = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM, "weight", il), { idx_dim }, idx_flags);
        layer.index_k_norm = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM, "weight", il), { idx_dim }, idx_flags);

        layer.ffn_gate_inp  = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,  "weight", il), { n_embd, n_expert }, flags);
        layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", il), { n_ff_exp, n_embd, n_expert }, flags);
        create_tensor_gate_up_exps(layer, il, n_embd, n_ff_exp, n_expert, flags);

        layer.ffn_gate_inp_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP_SHEXP, "weight", il), { n_embd }, flags);
        layer.ffn_gate_shexp     = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP,     "weight", il), { n_embd, n_ff_shexp }, flags);
        layer.ffn_up_shexp       = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,       "weight", il), { n_embd, n_ff_shexp }, flags);
        layer.ffn_down_shexp     = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP,     "weight", il), { n_ff_shexp, n_embd }, flags);

        // hnorm spans the whole hyper-connection row, enorm just one stream
        layer.nextn.enorm   = create_tensor(tn(LLM_TENSOR_NEXTN_ENORM,   "weight", il), { n_embd }, flags);
        layer.nextn.hnorm   = create_tensor(tn(LLM_TENSOR_NEXTN_HNORM,   "weight", il), { hc_dim }, flags);

        // an EXL3 file keeps fc_embedding and fc_hidden as two linears, e_proj and h_proj, because each has its own
        // scales; a dense file holds them merged into eh_proj
        if (ml.get_weight(tn(LLM_TENSOR_NEXTN_E_PROJ, "weight", il).str().c_str()) ||
            ml.get_weight(tn(LLM_TENSOR_NEXTN_E_PROJ, "exl3_trellis", il).str().c_str())) {
            layer.nextn.e_proj = create_tensor(tn(LLM_TENSOR_NEXTN_E_PROJ, "weight", il), { n_embd, n_embd }, flags);
            layer.nextn.h_proj = create_tensor(tn(LLM_TENSOR_NEXTN_H_PROJ, "weight", il), { n_embd, n_embd }, flags);
        } else {
            layer.nextn.eh_proj = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ, "weight", il), { 2 * n_embd, n_embd }, flags);
        }

        // the draft head's own final mixer, and optional private embeddings / LM head; a shared sidecar has neither
        // of the latter and borrows the target's at graph time
        // optional: a draft-only file converted before the nextn.hc_head_* names existed stores the draft's
        // mixer under the trunk's output_hc_* names, and a full file from that converter dropped it
        layer.nextn.hc_head_norm = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_NORM, "weight", il), { n_embd, hc }, TENSOR_ALLOW_RESHAPE | flags | TENSOR_NOT_REQUIRED);
        layer.nextn.hc_head_down = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_DOWN, "weight", il), { hc_dim, hc_lr }, flags | TENSOR_NOT_REQUIRED);
        layer.nextn.hc_head_up   = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_UP,   "weight", il), { hc_lr, hc_dim }, flags | TENSOR_NOT_REQUIRED);
        if ((layer.nextn.hc_head_norm != nullptr) != (layer.nextn.hc_head_down != nullptr) ||
            (layer.nextn.hc_head_norm != nullptr) != (layer.nextn.hc_head_up   != nullptr)) {
            throw std::runtime_error(format("MTP block %d has an incomplete nextn.hc_head_* mixer", il));
        }
        if (layer.nextn.hc_head_norm == nullptr && hc_head_norm == nullptr) {
            throw std::runtime_error(format("MTP block %d has no final mixer (neither nextn.hc_head_* nor output_hc_*)", il));
        }
        if (layer.nextn.hc_head_norm == nullptr && !mtp_only) {
            LLAMA_LOG_WARN("%s: MTP block %d has no nextn.hc_head_* mixer, using the trunk's output_hc_* mixer for the draft (reconvert for the draft's own)\n", __func__, il);
        }

        layer.nextn.embed_tokens     = create_tensor(tn(LLM_TENSOR_NEXTN_EMBED_TOKENS,     "weight", il), { n_embd, n_vocab }, flags | TENSOR_NOT_REQUIRED);
        layer.nextn.shared_head_head = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_HEAD, "weight", il), { n_embd, n_vocab }, flags | TENSOR_NOT_REQUIRED);
        // the shared head's norm is unused by the graph (the hc mixer is the output norm), but some sidecar
        // heads ship it; register it so the file carries no unconsumed tensors. spans the hc layout like hnorm
        layer.nextn.shared_head_norm = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_NORM,   "weight", il), { hc_dim },          flags | TENSOR_NOT_REQUIRED);
    }

}

std::unique_ptr<llm_graph_context> llama_model_qwen4exp::build_arch_graph(const llm_graph_params & params) const {
    if (params.gtype == LLM_GRAPH_TYPE_DECODER_MTP) {
        return std::make_unique<graph_mtp>(params);
    }
    // a draft-only file may still carry a mixer under output_hc_*, so test the trunk itself
    if (hc_head_norm == nullptr || layers.empty() || layers[0].hc_attn_norm == nullptr) {
        throw std::runtime_error("this model is an MTP draft head without a trunk; "
                                 "load it as a draft of its target model (-md), not on its own");
    }
    return std::make_unique<graph>(params);
}

// ref: PR 27739 (JJJYmmm), reconciled against this tree's hyper-connection helpers.
// The draft is one block: embedding and handed-over hidden state are each normed, joined
// and projected, then run through the same attention and FFN the trunk uses.
llama_model_qwen4exp::graph_mtp::graph_mtp(const llm_graph_params & params)
    : graph(params, true) {
    GGML_ASSERT(hparams.n_layer_nextn == 1 && "qwen4exp MTP supports a single block");
    ASSERT_EMBD_OR_TOKEN(ubatch);

    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t n_embd = hparams.n_embd;

    const int    il    = hparams.n_layer();
    const auto & layer = model.layers[il];

    GGML_ASSERT((layer.nextn.eh_proj || (layer.nextn.e_proj && layer.nextn.h_proj)) && "MTP block is missing nextn.eh_proj");
    GGML_ASSERT(layer.nextn.enorm   && "MTP block is missing nextn.enorm");
    GGML_ASSERT(layer.nextn.hnorm   && "MTP block is missing nextn.hnorm");

    int sections[4];
    std::copy(std::begin(hparams.rope_sections), std::begin(hparams.rope_sections) + 4, sections);

    // an image chunk reaches the draft as an embedding-only batch at the trunk's input width
    auto inp = std::make_unique<llm_graph_input_embd_h>(hparams.n_embd_inp(), hparams.n_embd_out());

    inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp->tokens);

    inp->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.n_embd_inp(), n_tokens);
    ggml_set_input(inp->embd);

    // the target h rows: a device buffer of the target (see llama_set_ctx_state_src), else uploaded; the resident
    // hand-over binds the uploaded input leaf to its own buffer instead (the two are not enabled together)
    inp->h = build_inp_embd_state(inp.get(), hparams.n_embd_out());
    GGML_ASSERT(!ubatch.resident || inp->h_rows == nullptr);

    if (ubatch.resident) {
        inp->bind_resident(sched, ubatch);
    }

    // the draft's own embeddings if it ships them, else the target's (a shared sidecar)
    ggml_tensor * tok_embd;
    if (ubatch.token) {
        ggml_tensor * tok_embd_w = layer.nextn.embed_tokens ? layer.nextn.embed_tokens : model.tok_embd;
        if (tok_embd_w == nullptr) {
            tok_embd_w = qwen4exp_shared_model(cparams, model, "token_embd.weight").tok_embd;
        }
        tok_embd = build_get_rows(tok_embd_w, inp->tokens);
    } else {
        tok_embd = inp->embd;
    }
    cb(tok_embd, "mtp_tok_embd", il);

    ggml_tensor * h = inp->h;
    res->add_input(std::move(inp));

    // gfx1151 HIP, 2026-10-22: cache-only matched upstream logits and state at b/ub4096 with one sequence.
    // Metadata growth is covered on CPU and ROCm (test-qwen4exp-mtp-cache-only). Widen the configured batch/sequence limits only after the same 60127-token HIP logits/state comparison passes.
    static const bool wide_cache_opt = [] {
        const char * mode = std::getenv("LLAMA_HRX_MTP_WIDE_CACHE_ONLY");
        return mode != nullptr && std::strcmp(mode, "1") == 0;
    }();
    const auto draft_dev = wide_cache_opt ? model.dev_layer(il) : nullptr;
    const bool wide_cache_only = draft_dev && std::strncmp(ggml_backend_dev_name(draft_dev), "HRX", 3) == 0 &&
            cparams.n_ubatch <= 8192 && cparams.n_batch <= 32768;
    const bool cache_only = cparams.n_seq_max == 1 && cparams.n_ubatch >= 4096 &&
            (cparams.n_ubatch >= cparams.n_batch || wide_cache_only) && n_outputs == 0 && !cparams.embeddings &&
            (!cparams.embeddings_nextn || cparams.embeddings_nextn_masked) &&
            cparams.pooling_type == LLAMA_POOLING_TYPE_NONE && cparams.nextn_layer_offset == 0;

    ggml_tensor * inp_pos     = build_inp_pos();
    // an out_ids input with no consumer would be left unallocated
    ggml_tensor * inp_out_ids = cache_only ? nullptr : build_inp_out_ids();
    // The draft block is the only layer in an MTP context. With an indexer the context holds a hybrid-idx
    // memory (create_memory) and the block runs the trunk's sparse attention; otherwise a plain attention input.
    llm_graph_input_attn_kv * inp_attn = nullptr;
    const llama_memory_hybrid_idx_context * mctx_hyb = nullptr;
    if (hparams.indexer_head_size > 0) {
        auto * inp_hyb = build_inp_mem_hybrid();
        const auto * m = static_cast<const llama_memory_hybrid_idx_context *>(inp_hyb->mctx);
        if (m->get_idx() != nullptr && layer.index_q_proj && layer.index_k_proj && layer.index_q_norm && layer.index_k_norm) {
            mctx_hyb = m;
            inp_attn = inp_hyb->get_attn();
        }
    }
    if (!inp_attn) { inp_attn = build_attn_inp_kv(); }

    // The head must get the norm it was trained on: the wrong one costs draft acceptance in both directions.
    // Gamma is applied across the whole [hc*n_embd] row in both.
    ggml_tensor * h_norm;
    if (hparams.nextn_hnorm_full) {
        // Qwen4: one RMSNorm over the full row (ggml-org #33778)
        h_norm = build_norm(h, layer.nextn.hnorm, nullptr, LLM_NORM_RMS, il);
    } else {
        // Flash-Next: grouped RMSNorm, each hc stream is normed over its own n_embd
        h_norm = ggml_reshape_3d(ctx0, h, n_embd, hc, n_tokens);
        h_norm = ggml_rms_norm(ctx0, h_norm, hparams.f_norm_rms_eps);
        h_norm = ggml_reshape_2d(ctx0, h_norm, hc*n_embd, n_tokens);
        h_norm = ggml_mul(ctx0, h_norm, layer.nextn.hnorm);
    }
    h_norm = ggml_reshape_3d(ctx0, h_norm, n_embd, hc, n_tokens);
    cb(h_norm, "mtp_hnorm", il);

    // every stream sees the same embedding term
    ggml_tensor * e_norm = build_norm(tok_embd, layer.nextn.enorm, nullptr, LLM_NORM_RMS, il);
    ggml_tensor * inpL   = nullptr;
    if (layer.nextn.eh_proj) {
        e_norm = ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, e_norm, n_embd, 1, n_tokens), n_embd, hc, n_tokens, 1);
        cb(e_norm, "mtp_enorm", il);

        // fc_embedding(e) + fc_hidden(h) is one projection of the concatenation; the converter
        // merges the two checkpoint tensors into this single eh_proj. One 2D GEMM over all streams
        // and tokens: a 3D B would run one batched mat-vec per token, each reading the whole weight.
        ggml_tensor * eh_in = ggml_concat(ctx0, e_norm, h_norm, 0);
        eh_in = ggml_reshape_2d(ctx0, eh_in, eh_in->ne[0], hc*n_tokens);
        inpL = build_lora_mm(layer.nextn.eh_proj, eh_in, layer.nextn.eh_proj_s);
        inpL = ggml_reshape_3d(ctx0, inpL, n_embd, hc, n_tokens);
    } else {
        cb(e_norm, "mtp_enorm", il);

        // the same sum from its two parts (EXL3): e_proj once per token, added to h_proj of every stream
        ggml_tensor * e = build_lora_mm(layer.nextn.e_proj, e_norm);
        ggml_tensor * h = build_lora_mm(layer.nextn.h_proj, ggml_reshape_2d(ctx0, h_norm, n_embd, hc*n_tokens));
        inpL = ggml_add(ctx0, ggml_reshape_3d(ctx0, h, n_embd, hc, n_tokens), ggml_reshape_3d(ctx0, e, n_embd, 1, n_tokens));
    }
    cb(inpL, "mtp_eh_proj", il);

    ggml_tensor * inject = nullptr;
    ggml_tensor * cur    = build_hc_mix(inpL,
            layer.hc_attn_norm, layer.hc_attn_down, layer.hc_attn_up, layer.hc_attn_inject, layer.hc_attn_down_inject, &inject, il);
    cb(cur, "mtp_hc_attn_pre", il);

    // sparse attention for the draft when its context carries an indexer cache (the sidecar ships the
    // block's indexer projections and the trunk's compress ratio is inherited at load), else dense
    cur = build_layer_attn(inp_attn, mctx_hyb, cur, inp_pos, sections, il, 0, nullptr, cache_only);
    if (cache_only) {
        return;
    }
    inpL = build_hc_combine(inpL, cur, inject, il);
    cb(inpL, "mtp_hc_attn_post", il);

    cur = build_hc_mix(inpL,
            layer.hc_ffn_norm, layer.hc_ffn_down, layer.hc_ffn_up, layer.hc_ffn_inject, layer.hc_ffn_down_inject, &inject, il);
    cb(cur, "mtp_hc_ffn_pre", il);

    cur = build_layer_ffn(cur, il);
    cb(cur, "mtp_ffn_out", il);

    inpL = build_hc_combine(inpL, cur, inject, il);
    cb(inpL, "mtp_l_out", il);

    ggml_tensor * flat = ggml_reshape_2d(ctx0, inpL, hc*n_embd, n_tokens);

    // a chained head reads the streams back the way the trunk hands them over
    res->t_h_nextn = flat;

    if (inp_out_ids) {
        flat = ggml_get_rows(ctx0, flat, inp_out_ids);
        inpL = ggml_reshape_3d(ctx0, flat, n_embd, hc, n_outputs);
    }

    // the draft head's own final mixer (the trunk's is trained for the trunk's residual, not the draft's)
    // a draft-only file from the older converter holds the draft's mixer under output_hc_* instead
    const bool own_mix = layer.nextn.hc_head_norm != nullptr;
    GGML_ASSERT((own_mix || model.hc_head_norm) && "MTP block has no final mixer");
    cur = build_hc_mix(inpL,
                       own_mix ? layer.nextn.hc_head_norm : model.hc_head_norm,
                       own_mix ? layer.nextn.hc_head_down : model.hc_head_down,
                       own_mix ? layer.nextn.hc_head_up   : model.hc_head_up, nullptr, nullptr, nullptr, -1);
    cb(cur, "mtp_hc_head", -1);

    // no res->t_embd: it is n_embd wide, but the context sizes that buffer by n_embd_out.

    ggml_tensor * head_w = layer.nextn.shared_head_head ? layer.nextn.shared_head_head : model.output;
    ggml_tensor * head_s = layer.nextn.shared_head_head ? layer.nextn.shared_head_head_s : model.output_s;
    if (head_w == nullptr) {
        const llama_model & other = qwen4exp_shared_model(cparams, model, "output.weight");
        head_w = other.output;
        head_s = other.output_s;
        GGML_ASSERT(head_w && "QWEN4EXP MTP: the target model has no LM head to borrow");
    }

    if (mtp_draft != nullptr && layer.nextn.shared_head_head == nullptr && n_outputs == 1 &&
            (!mtp_draft->target_compact || loras->empty())) {
        // Score only the rows selected by llama_model::mtp_draft_vocab_get.
        GGML_ASSERT(mtp_draft->n_keep == cparams.mtp_draft_vocab);
        GGML_ASSERT(mtp_draft->head->type == (mtp_draft->target_compact ? GGML_TYPE_Q4_0 : head_w->type));
        GGML_ASSERT(mtp_draft->head->ne[0] == head_w->ne[0]);
        const int64_t n_sel = mtp_draft->head->ne[1];
        const int64_t n_row = head_w->ne[1];
        ggml_tensor * sub = build_lora_mm(mtp_draft->head, cur, head_s);
        const int32_t k = mtp_draft->ids_i32 != nullptr && samplers.size() == 1 && ubatch.n_seqs_unq == 1 &&
            ubatch.seq_id_unq[0] == samplers.begin()->first ? llama_sampler_backend_only_top_k(samplers.begin()->second) : 0;
        if (k > 0 && k <= mtp_draft->n_keep) {
            cur = sub;
            res->t_logits_candidate_ids = mtp_draft->ids_i32;
        } else {
            cur = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 1, n_row), -INFINITY);
            cur = ggml_set_rows(ctx0, cur, ggml_reshape_2d(ctx0, sub, 1, n_sel), mtp_draft->ids);
            cur = ggml_reshape_2d(ctx0, cur, n_row, 1);
        }
    } else {
        cur = build_lora_mm(head_w, cur, head_s);
    }
    cb(cur, "result_output", -1);
    res->t_logits = cur;

    ggml_build_forward_expand(gf, cur);
}

// one padded f16 destination per graph (see models.h): a new leaf only when none exists yet or the shape differs
ggml_tensor * llama_model_qwen4exp::graph::pad_buf(ggml_tensor ** slot, int64_t ne0, int64_t ne1, const char * name) {
    if (*slot == nullptr || (*slot)->ne[0] != ne0 || (*slot)->ne[1] != ne1) {
        *slot = ggml_new_tensor_2d(ctx0, GGML_TYPE_F16, ne0, ne1);
        ggml_set_name(*slot, name);
    }
    return *slot;
}

// a row pad in f16 elements from the environment: a multiple of 8 in [0, 4096] (a huge value would make a huge leaf)
static int64_t qwen4exp_env_pad(const char * name) {
    const char * e = getenv(name);
    return e ? (int64_t) (std::clamp(atoi(e), 0, 4096) & ~7) : (int64_t) 128;
}

// LLAMA_HC_XN_PAD=N (f16 elements, multiple of 8, default 128, 0 = off): xn token stride hc_dim + N, so packed 80 x 256 B rows
// (Flash-Next) do not all start on one DRAM channel; the norm writes and every reader reads through the stride, no repack
static int64_t qwen4exp_hc_xn_pad() {
    static const int64_t pad = qwen4exp_env_pad("LLAMA_HC_XN_PAD");
    return pad;
}

// the f16 mixed stream needs an f16 B on every reader; Vulkan has no bf16 x f16 matmul, so a bf16 matmul weight keeps it f32
static bool qwen4exp_has_bf16_matmul_weight(const llama_model & model) {
    // the graph's model is the qwen4exp one; the count lives on it, so a freed and reallocated model is counted anew
    const auto & m = static_cast<const llama_model_qwen4exp &>(model);
    std::call_once(m.bf16_mm_once, [&m] {
        int n = 0;
        for (const auto & it : m.tensors_by_name) {
            const ggml_tensor * t = it.second;
            if (t->type == GGML_TYPE_BF16 && ggml_n_dims(t) >= 2 && it.first.find("token_embd") == std::string::npos) {
                ++n;
            }
        }
        m.bf16_mm = n > 0;
        if (m.bf16_mm) {
            LLAMA_LOG_INFO("%s: %d bf16 matmul weights stay bf16: the hc mixed stream stays f32 (no bf16 x f16 matmul)\n", __func__, n);
        }
    });
    return m.bf16_mm;
}

// DFlash drafters read the layer inputs as [n_embd, T] rows, so collapse the streams
static ggml_tensor * hc_stream_mean(ggml_context * ctx, ggml_tensor * x) {
    const int64_t n_embd = x->ne[0];
    const int64_t hc     = x->ne[1];
    const int64_t nt     = x->ne[2];

    ggml_tensor * acc = ggml_view_2d(ctx, x, n_embd, nt, x->nb[2], 0);
    for (int64_t s = 1; s < hc; ++s) {
        acc = ggml_add(ctx, acc, ggml_view_2d(ctx, x, n_embd, nt, x->nb[2], s*x->nb[1]));
    }

    return ggml_scale(ctx, acc, 1.0f / (float) hc);
}

// Hyper-connections keep hc parallel residual streams [n_embd, hc, T] in place of layer norms.
// Returns the mixed [n_embd, T] stream; `inject` gets the [hc, T] scatter weights.

// bf16 twins: decode reads the f32 router / ssm_alpha / ssm_beta / hc inject weights whole once per token as mat-vecs. Where
// every value is bf16-exact (lower 16 bits zero), a bf16 copy on the weight's buffer type halves the bytes with identical values.
bool llama_model_qwen4exp::load_tensors(llama_model_loader & ml) {
    if (!llama_model_base::load_tensors(ml)) {
        return false;
    }
    if (!ml.no_alloc) {
        load_bf16_twins();
        load_ple_conv_f32();
    }
    return true;
}

void llama_model_qwen4exp::load_bf16_twins() {
    const char * e = getenv("LLAMA_BF16_TWINS");
    if (e != nullptr && atoi(e) == 0) {
        return;
    }
    size_t n_exact = 0, n_inexact = 0, bytes = 0;
    std::vector<float> src;
    std::vector<ggml_bf16_t> dst;
    std::map<ggml_backend_buffer_type_t, std::vector<ggml_tensor *>> by_buft;
    for (const auto & layer : layers) {
        for (ggml_tensor * t : { layer.ffn_gate_inp, layer.ssm_alpha, layer.ssm_beta, layer.hc_attn_inject, layer.hc_ffn_inject }) {
            if (t == nullptr || t->type != GGML_TYPE_F32) {
                continue;
            }
            // a weight on a host buffer runs on the CPU, whose bf16 matmul also rounds the activations to bf16
            if (t->buffer == nullptr || t->data == nullptr || ggml_backend_buffer_is_host(t->buffer) || !ggml_is_contiguous(t) ||
                t->ne[2] != 1 || t->ne[3] != 1) {
                continue;
            }
            src.resize(ggml_nelements(t));
            ggml_backend_tensor_get(t, src.data(), 0, src.size() * sizeof(float));
            bool exact = true;
            for (float v : src) {
                uint32_t u; memcpy(&u, &v, 4);
                if ((u & 0xffffu) != 0) { exact = false; break; }
            }
            if (!exact) {
                n_inexact++;
                continue;
            }
            by_buft[ggml_backend_buffer_get_type(t->buffer)].push_back(t);
        }
    }
    for (auto & kv : by_buft) {
        ggml_init_params ip = { ggml_tensor_overhead() * (kv.second.size() + 1), nullptr, true };
        ggml_context_ptr ctx { ggml_init(ip) };
        std::vector<std::pair<ggml_tensor *, ggml_tensor *>> pairs;
        for (ggml_tensor * t : kv.second) {
            ggml_tensor * tw = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_BF16, t->ne[0], t->ne[1]);
            ggml_format_name(tw, "%s.bf16", ggml_get_name(t));
            pairs.emplace_back(t, tw);
        }
        ggml_backend_buffer_ptr buf { ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), kv.first) };
        if (!buf) {
            LLAMA_LOG_WARN("%s: bf16 twins: allocation on %s failed, keeping f32\n", __func__, ggml_backend_buft_name(kv.first));
            continue;
        }
        for (auto & p : pairs) {
            src.resize(ggml_nelements(p.first));
            dst.resize(src.size());
            ggml_backend_tensor_get(p.first, src.data(), 0, src.size() * sizeof(float));
            ggml_fp32_to_bf16_row_ref(src.data(), dst.data(), (int64_t) src.size());
            ggml_backend_tensor_set(p.second, dst.data(), 0, dst.size() * sizeof(ggml_bf16_t));
            bf16_twins[p.first] = p.second;
            n_exact++;
            bytes += ggml_nbytes(p.second);
        }
        bf16_twin_bufs.emplace_back(std::move(ctx), std::move(buf));
    }
    LLAMA_LOG_INFO("%s: bf16 twins: %zu f32 weights are bf16-exact and got twins (%.1f MiB), %zu are not and keep f32\n",
            __func__, n_exact, bytes / (1024.0 * 1024.0), n_inexact);
}

ggml_tensor * llama_model_qwen4exp::bf16_twin(const ggml_tensor * w) const {
    auto it = bf16_twins.find(w);
    return it == bf16_twins.end() ? nullptr : it->second;
}

// Decode reads conv taps one at a time. A transposed f32 twin makes each tap a contiguous row, so the
// strided cont and the f16-to-f32 cast copies can be dropped from the graph.
void llama_model_qwen4exp::load_ple_conv_f32() {
    std::map<ggml_backend_buffer_type_t, std::vector<ggml_tensor *>> by_buft;
    for (const auto & layer : layers) {
        ggml_tensor * t = layer.ple_conv1d;
        if (t == nullptr || t->buffer == nullptr || t->data == nullptr || t->ne[2] != 1 || t->ne[3] != 1 ||
            t->ne[0] <= 0 || t->ne[1] <= 0 || !ggml_is_contiguous(t) ||
            (t->type != GGML_TYPE_F16 && t->type != GGML_TYPE_F32)) {
            continue;
        }
        by_buft[ggml_backend_buffer_get_type(t->buffer)].push_back(t);
    }

    size_t n_twins = 0, bytes = 0;
    std::vector<ggml_fp16_t> src16;
    std::vector<float> src32, dst;
    for (auto & kv : by_buft) {
        ggml_init_params ip = { ggml_tensor_overhead() * (kv.second.size() + 1), nullptr, true };
        ggml_context_ptr ctx { ggml_init(ip) };
        std::vector<std::pair<ggml_tensor *, ggml_tensor *>> pairs;
        for (ggml_tensor * t : kv.second) {
            ggml_tensor * tw = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, t->ne[1], t->ne[0]);
            ggml_format_name(tw, "%s.f32", ggml_get_name(t));
            pairs.emplace_back(t, tw);
        }
        ggml_backend_buffer_ptr buf { ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), kv.first) };
        if (!buf) {
            LLAMA_LOG_WARN("%s: ple conv f32 twins: allocation on %s failed, keeping original weights\n",
                    __func__, ggml_backend_buft_name(kv.first));
            continue;
        }
        for (auto & p : pairs) {
            const int64_t kern = p.first->ne[0];
            const int64_t hc_dim = p.first->ne[1];
            const int64_t n = kern * hc_dim;
            src32.resize(n);
            dst.resize(n);
            if (p.first->type == GGML_TYPE_F16) {
                src16.resize(n);
                ggml_backend_tensor_get(p.first, src16.data(), 0, n * sizeof(ggml_fp16_t));
                ggml_fp16_to_fp32_row(src16.data(), src32.data(), n);
            } else {
                ggml_backend_tensor_get(p.first, src32.data(), 0, n * sizeof(float));
            }
            for (int64_t c = 0; c < hc_dim; ++c) {
                for (int64_t k = 0; k < kern; ++k) {
                    dst[k * hc_dim + c] = src32[c * kern + k];
                }
            }
            ggml_backend_tensor_set(p.second, dst.data(), 0, n * sizeof(float));
            ple_conv_f32_twins[p.first] = p.second;
            n_twins++;
            bytes += ggml_nbytes(p.second);
        }
        ple_conv_f32_bufs.emplace_back(std::move(ctx), std::move(buf));
    }
    LLAMA_LOG_INFO("%s: ple conv f32 twins: %zu weights copied (%.1f MiB)\n",
            __func__, n_twins, bytes / (1024.0 * 1024.0));
}

ggml_tensor * llama_model_qwen4exp::ple_conv_f32(const ggml_tensor * w) const {
    auto it = ple_conv_f32_twins.find(w);
    return it == ple_conv_f32_twins.end() ? nullptr : it->second;
}

// decode-sized batches (<= 8 tokens take the mat-vec path): the bf16 twin of a weight where it exists, else the weight
static ggml_tensor * qwen4exp_dec_weight(const llama_model & model, ggml_tensor * w, int64_t n_tokens, bool no_lora) {
    if (w == nullptr || n_tokens > 8 || !no_lora) {
        return w;
    }
    ggml_tensor * tw = static_cast<const llama_model_qwen4exp &>(model).bf16_twin(w);
    return tw != nullptr ? tw : w;
}

ggml_tensor * llama_model_qwen4exp::graph::build_hc_mix(
        ggml_tensor *  x,
        ggml_tensor *  w_norm,
        ggml_tensor *  w_down,
        ggml_tensor *  w_up,
        ggml_tensor *  w_inject,
        ggml_tensor *  w_down_inject,
        ggml_tensor ** inject,
        int            il) {
    // the loader splits a merged hc down / inject weight into the separate ones (see load_arch_tensors)
    GGML_ASSERT(w_down_inject == nullptr);
    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t hc_dim = hc * n_embd;
    const int64_t nt     = x->ne[2];

    // grouped RMSNorm: reduce over one stream, then scale all streams with the [n_embd, hc] gamma
    // the converter folded each gamma to (1 + w)
    //
    // The gamma is viewed as [n_embd, hc] and applied to the [n_embd, hc, T] norm output so that the
    // RMS_NORM and MUL nodes are adjacent in the graph (backends fuse that pair). The view of the
    // weight is expanded first so it does not land between them.
    ggml_tensor * w_norm_hc = ggml_reshape_2d(ctx0, w_norm, n_embd, hc);
    ggml_build_forward_expand(gf, w_norm_hc);

    ggml_tensor * xn = ggml_rms_norm(ctx0, x, hparams.f_norm_rms_eps);
    xn = ggml_mul(ctx0, xn, w_norm_hc);
    // prefill: xn is written once and read three times (84 MB per Flash-Next ubatch of 2048); stored f16 where the backend
    // takes it, the cast right after the MUL so a fused combine / norm writes f16 only
    const bool norm_f16 = cparams.fused_dsv4_hc_norm_f16 && cparams.fused_dsv4_hc_pre && il >= 0 && nt >= 32 &&
                          loras->empty();
    bool xn_padded = false;
    if (norm_f16 && qwen4exp_hc_xn_pad() > 0) {
        // one buffer per graph: this layer's readers precede the next layer's norm through the residual stream
        ggml_tensor * buf = pad_buf(&hc_xn_pad_buf, hc_dim + qwen4exp_hc_xn_pad(), nt, "hc_xn_pad");
        ggml_tensor * dst = ggml_view_3d(ctx0, buf, n_embd, hc, nt, n_embd * ggml_element_size(buf), buf->nb[1], 0);
        // the VIEW node goes in now: expanded from the CPY it would split the MUL and the CPY and break the norm fusions
        ggml_build_forward_expand(gf, dst);
        xn = ggml_cpy(ctx0, xn, dst);
        xn_padded = true;
    } else if (norm_f16) {
        xn = ggml_cast(ctx0, xn, GGML_TYPE_F16);
    }
    // padded: a view of the copy (not of the buffer), so every consumer depends on the write
    xn = xn_padded ? ggml_view_2d(ctx0, xn, hc_dim, nt, xn->nb[2], 0) : ggml_reshape_2d(ctx0, xn, hc_dim, nt);
    cb(xn, norm_f16 ? "hc_norm_f16" : "hc_norm", il);

    if (inject) {
        *inject = build_lora_mm(qwen4exp_dec_weight(model, w_inject, nt, loras->empty()), xn);
        cb(*inject, "hc_inject", il);
        ggml_build_forward_expand(gf, *inject);
        if (norm_f16) {
            res->add_fused_node({LLM_FUSED_OP_DSV4_HC_NORM_F16, *inject, il});
        }
    }
    ggml_tensor * lo = build_lora_mm(w_down, xn);
    if (norm_f16) {
        res->add_fused_node({LLM_FUSED_OP_DSV4_HC_NORM_F16, lo, il});
    }
    if (inject) {
        ggml_build_forward_expand(gf, lo);
    }
    lo = ggml_silu(ctx0, ggml_scale(ctx0, lo, 1.0f / (float) hc));
    ggml_tensor * gate = build_lora_mm(w_up, lo);
    cb(gate, "hc_gate", il);
    // LLAMA_HC_GATE_F16=1 (default off; the f32 gate fuses as HC_UP_MIX_F32G): the gate cast right after the up GEMM, so
    // MUL_MAT + CPY(f16) stores f16 from the accumulator and the 84 MB f32 gate is never written
    const bool gate_f16 = norm_f16 && cparams.fused_dsv4_hc_gate_f16;
    if (gate_f16) {
        gate = ggml_cast(ctx0, gate, GGML_TYPE_F16);
        cb(gate, "hc_gate_f16", il);
    }

    ggml_tensor * mixed = nullptr;
    if (cparams.fused_dsv4_hc_pre && il >= 0) {
        // sigmoid gate and mean over the streams in one op
        // every reader of the mixed stream is a matmul B, so it is stored f16 with the f16 norm (nt >= 32; LLAMA_HC_MIX_F16=0
        // keeps f32, LLAMA_HC_MIX_F16_MINN raises the floor): no q8_1 quantise or f16 staging pass in the GEMMs.
        // An EXL3 model keeps it f32: its linears take only an f32 B
        static const bool mix_f16_on = [] { const char * e = getenv("LLAMA_HC_MIX_F16"); return e == nullptr || atoi(e) != 0; }();
        static const int64_t mix_f16_minn = [] { const char * e = getenv("LLAMA_HC_MIX_F16_MINN"); return e ? (int64_t) atoi(e) : (int64_t) 0; }();
        const ggml_type mix_type = (mix_f16_on && norm_f16 && nt >= mix_f16_minn && !qwen4exp_has_bf16_matmul_weight(model) && !exl3) ? GGML_TYPE_F16 : GGML_TYPE_F32;
        mixed = ggml_dsv4_hc_pre_gated_ext(ctx0,
                xn_padded ? ggml_view_3d(ctx0, xn, n_embd, hc, nt, n_embd * ggml_element_size(xn), xn->nb[1], 0)
                          : ggml_reshape_3d(ctx0, xn, n_embd, hc, nt),
                ggml_reshape_3d(ctx0, gate, n_embd, hc, nt), 1.0f / (float) hc, mix_type);
        res->add_fused_node({LLM_FUSED_OP_DSV4_HC_PRE, mixed, il});
        if (norm_f16) {
            res->add_fused_node({LLM_FUSED_OP_DSV4_HC_NORM_F16, mixed, il});
        }
        if (gate_f16) {
            res->add_fused_node({LLM_FUSED_OP_DSV4_HC_GATE_F16, mixed, il});
        }
    } else {
        ggml_tensor * gated = ggml_mul(ctx0, xn, ggml_sigmoid(ctx0, gate));
        gated = ggml_reshape_3d(ctx0, gated, n_embd, hc, nt);

        // collapse the streams by their mean
        mixed = ggml_view_2d(ctx0, gated, n_embd, nt,
                ggml_row_size(gated->type, n_embd) * hc, 0);
        mixed = ggml_cont(ctx0, mixed);
        for (int64_t c = 1; c < hc; ++c) {
            ggml_tensor * s = ggml_view_2d(ctx0, gated, n_embd, nt,
                    ggml_row_size(gated->type, n_embd) * hc,
                    ggml_row_size(gated->type, n_embd) * c);
            mixed = ggml_add(ctx0, mixed, s);
        }
        mixed = ggml_scale(ctx0, mixed, 1.0f / (float) hc);
    }
    cb(mixed, "hc_mixed", il);

    return mixed;
}

ggml_tensor * llama_model_qwen4exp::graph::build_hc_combine(
        ggml_tensor * residual,
        ggml_tensor * block_out,
        ggml_tensor * inject,
        int           il) {
    const int64_t hc = hparams.dsv4_hc_mult;
    const int64_t nt = residual->ne[2];

    // 2*sigmoid centres the scatter weights on 1, so a zero injection is a plain residual add
    ggml_tensor * w = ggml_sigmoid(ctx0, ggml_scale(ctx0, inject, 1.0f / (float) hc));
    w = ggml_scale(ctx0, w, 2.0f);

    ggml_tensor * cur = nullptr;
    if (cparams.fused_dsv4_hc_post && il >= 0) {
        // identity comb: every stream adds the same block output, scaled by its own weight
        cur = ggml_dsv4_hc_post(ctx0, block_out, residual, w, nullptr);
        res->add_fused_node({LLM_FUSED_OP_DSV4_HC_POST, cur, il});
    } else {
        w = ggml_reshape_3d(ctx0, w, 1, hc, nt);

        // Emit the block output first and the scatter-weight chain right after it, so that
        // scale -> sigmoid -> scale -> repeat -> mul -> add is one contiguous node run that
        // backends can fuse into a single kernel.
        ggml_build_forward_expand(gf, residual);
        ggml_build_forward_expand(gf, block_out);
        ggml_build_forward_expand(gf, w);

        ggml_tensor * b = ggml_reshape_3d(ctx0, block_out, n_embd, 1, nt);
        b = ggml_repeat_4d(ctx0, b, n_embd, hc, nt, 1);

        cur = ggml_add(ctx0, residual, ggml_mul(ctx0, b, w));
    }
    cb(cur, "hc_combine", il);

    return cur;
}

// members only: graph_mtp builds a single block instead of the trunk
llama_model_qwen4exp::graph::graph(const llm_graph_params & params, bool) :
    llm_build_delta_net_base(params) {}

llama_model_qwen4exp::graph::graph(const llm_graph_params & params) :
    llm_build_delta_net_base(params) {
    const int64_t hc = hparams.dsv4_hc_mult;

    GGML_ASSERT(hparams.n_embd_head_v() == hparams.n_embd_head_k());

    int sections[4];
    std::copy(std::begin(hparams.rope_sections), std::begin(hparams.rope_sections) + 4, sections);

    ggml_tensor * inpL = build_inp_embd(model.tok_embd);
    cb(inpL, "model.input_embed", -1);
    ggml_build_forward_expand(gf, inpL);

    auto * inp = build_inp_mem_hybrid();

    // qwen4exp always builds llama_memory_hybrid_idx, so this downcast is safe
    // the indexer cache inside it is absent when the GGUF has no indexer tensors
    const auto * mctx_hyb = static_cast<const llama_memory_hybrid_idx_context *>(inp->mctx);

    const llama_kv_cache_context * mctx_idx = mctx_hyb->get_idx();
    if (mctx_idx) {
        GGML_ASSERT(mctx_idx->get_n_kv() == inp->mctx->get_attn()->get_n_kv() &&
                "the indexer cache must track the attention cache cell for cell");
    }

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    ggml_tensor * ple_emb = nullptr;
    if (hparams.ple_n_heads > 0) {
        ple_emb = build_inp_ple(mctx_hyb);
        // make sure ple_emb and build_inp_embd are in the same graph split
        ggml_build_forward_expand(gf, ple_emb);
    }

    // the wide residual starts as hc identical copies of the embedding
    ggml_tensor * res_hc = ggml_repeat_4d(ctx0,
            ggml_reshape_3d(ctx0, inpL, n_embd, 1, n_tokens),
            n_embd, hc, n_tokens, 1);
    cb(res_hc, "hc_init", -1);

    for (int il = 0; il < n_layer; ++il) {
        if ((size_t) il < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[il]) {
            res->t_layer_inp[il] = hc_stream_mean(ctx0, res_hc);
            cb(res->t_layer_inp[il], "layer_inp", il);
            ggml_build_forward_expand(gf, res->t_layer_inp[il]);
        }

        if (hparams.is_ple(il)) {
            res_hc = build_ple(inp->get_recr(), ple_emb, res_hc, il);
        }

        ggml_tensor * inject = nullptr;
        ggml_tensor * cur = build_hc_mix(res_hc,
                model.layers[il].hc_attn_norm,
                model.layers[il].hc_attn_down,
                model.layers[il].hc_attn_up,
                model.layers[il].hc_attn_inject,
                model.layers[il].hc_attn_down_inject,
                &inject, il);

        ggml_build_forward_expand(gf, cur);

        // LLAMA_FN_LAST_ATTN_TRIM: the last layer's attention for the last score strip only, when every output row is in
        // it (same guard as the FFN trim below; the strip size is qwen4exp_query_strip's)
        const bool last_trim_ok = il == n_layer - 1 && qwen4exp_last_attn_trim() && inp_out_ids && ubatch.output != nullptr &&
                (!cparams.embeddings_nextn || cparams.embeddings_nextn_masked);
        int64_t q_first = 0;
        if (last_trim_ok) {
            const int64_t strip = qwen4exp_query_strip(n_tokens, 1);
            q_first = ((n_tokens - 1)/strip)*strip;
            for (int64_t i = 0; i < q_first; ++i) {
                if (ubatch.output[i]) {
                    q_first = 0;
                    break;
                }
            }
        }
        ggml_tensor * tile_out_ids = nullptr;

        if (hparams.is_recr(il)) {
            cur = build_layer_attn_linear(inp->get_recr(), cur, il);
        } else {
            cur = build_layer_attn(inp->get_attn(), mctx_hyb, cur, inp_pos, sections, il, q_first, &tile_out_ids);
        }

        if (il == n_layer - 1 && inp_out_ids &&
                (!cparams.embeddings_nextn || cparams.embeddings_nextn_masked)) {
            // everything below is per token, so drop the rows that produce no output (a trimmed attention output holds
            // only its tile's rows: its own output ids)
            cur    = ggml_get_rows(ctx0, cur,    tile_out_ids ? tile_out_ids : inp_out_ids);
            inject = ggml_get_rows(ctx0, inject, inp_out_ids);

            res_hc = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
            res_hc = ggml_get_rows(ctx0, res_hc, inp_out_ids);
            res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, res_hc->ne[1]);
        }

        res_hc = build_hc_combine(res_hc, cur, inject, il);

        cur = build_hc_mix(res_hc,
                model.layers[il].hc_ffn_norm,
                model.layers[il].hc_ffn_down,
                model.layers[il].hc_ffn_up,
                model.layers[il].hc_ffn_inject,
                model.layers[il].hc_ffn_down_inject,
                &inject, il);

        cur = build_layer_ffn(cur, il);
        cb(cur, "ffn_out", il);

        res_hc = build_hc_combine(res_hc, cur, inject, il);

        // "l_last" is the layer output name that build_cvec and imatrix look for
        cb(res_hc, "l_last", il);
    }

    // Hand the wide residual to an MTP head once the last layer has folded its attention and
    // FFN into it: the head was trained on the trunk's final residual, not on the last layer's
    // input. The final mix below is the output norm of the LM head, so capture before it. The
    // draft reads all hc streams, which is what its hnorm is sized for. res_hc is passed as is
    // rather than reshaped: a bare view is not a node the scheduler places, and the extraction
    // is a flat copy, for which [n_embd, hc, T] and [hc*n_embd, T] are identical.
    //
    // An unmasked request wants every position, so the last layer ran uncropped above and the
    // rows for the final mix are gathered only after this hand-over.
    if (cparams.embeddings_nextn) {
        res->t_h_nextn = res_hc;
        cb(res->t_h_nextn, "h_nextn", -1);

        if (!cparams.embeddings_nextn_masked && inp_out_ids) {
            res_hc = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
            res_hc = ggml_get_rows(ctx0, res_hc, inp_out_ids);
            res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, res_hc->ne[1]);
        }
    }

    // the final mixer is the output norm: there is no separate one
    ggml_tensor * cur = build_hc_mix(res_hc,
            model.hc_head_norm, model.hc_head_down, model.hc_head_up,
            nullptr, nullptr, nullptr, -1);

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur, model.output_s);
    cb(cur, "result_output", -1);
    res->t_logits = cur;

    ggml_build_forward_expand(gf, cur);
}

static bool qwen4exp_gdn_panel_q8_tokens(int64_t n) {
    return n >= 256 && n <= 32768;
}

static bool qwen4exp_gdn_panel_q8_enabled(const ggml_tensor * w) {
    static const bool enabled = [] {
        const char * value = getenv("LLAMA_HRX_GDN_PANEL_Q8");
        return value != nullptr && strcmp(value, "1") == 0;
    }();
    const ggml_tensor * base = w->view_src ? w->view_src : w;
    if (!enabled || base->buffer == nullptr) {
        return false;
    }
    const ggml_backend_dev_t dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(base->buffer));
    return dev != nullptr && strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev)), "HRX") == 0 &&
           strstr(ggml_backend_dev_description(dev), "(gfx1151)") != nullptr;
}

std::pair<ggml_tensor *, ggml_tensor *> llama_model_qwen4exp::graph::build_qkvz(
                ggml_tensor * input,
                        int   il) {
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    if (ggml_tensor * w = model.layers[il].wqkv_z) {
        ggml_tensor * qkvz = build_lora_mm(w, input);
        const int64_t n_z   = hparams.ssm_d_state * hparams.ssm_dt_rank;
        const int64_t n_qkv = qkvz->ne[0] - n_z;

        // Separate QKV and Z on a full matrix tile boundary for the HRX convolution panel.
        if (w->type == GGML_TYPE_Q8_0 && w->ne[0] == 2048 && n_qkv == 8192 && n_z == 4096 &&
            n_seqs == 1 && qkvz->ne[1] == n_seq_tokens && qwen4exp_gdn_panel_q8_tokens(n_seq_tokens) && loras->empty() &&
            w->ne[2] == 1 && w->ne[3] == 1 && qkvz->ne[2] == 1 && qkvz->ne[3] == 1 &&
            qkvz->op == GGML_OP_MUL_MAT && qkvz->src[0] == w && ggml_is_contiguous(w) &&
            qkvz->src[1]->type == GGML_TYPE_F32 && ggml_is_contiguous(qkvz->src[1]) &&
            qkvz->op_params[1] != GGML_HINT_EXACT_BATCH &&
            ggml_prec_get_acc(qkvz) != GGML_PREC_F32 &&
            (ggml_prec_get_src(qkvz, 1) == GGML_PREC_UNDEFINED || ggml_prec_get_src(qkvz, 1) >= GGML_PREC_F16) &&
            qwen4exp_gdn_panel_q8_enabled(w)) {
            auto project = [&](int64_t rows, size_t offset) {
                ggml_tensor * view = ggml_view_2d(ctx0, w, w->ne[0], rows, w->nb[1], offset);
                ggml_tensor * mm = ggml_mul_mat(ctx0, view, qkvz->src[1]);
                memcpy(mm->op_params, qkvz->op_params, sizeof(mm->op_params));
                return mm;
            };
            ggml_tensor * qkv_mixed = ggml_reshape_3d(ctx0, project(n_qkv, 0), n_qkv, n_seq_tokens, 1);
            ggml_tensor * z = project(n_z, n_qkv * w->nb[1]);
            cb(qkv_mixed, "linear_attn_qkv_mixed", il);
            cb(z, "z", il);
            return { qkv_mixed, z };
        }

        cb(qkvz, "linear_attn_qkvz", il);

        ggml_tensor * qkv_mixed = ggml_view_3d(ctx0, qkvz, n_qkv, n_seq_tokens, n_seqs, qkvz->nb[1], qkvz->nb[1] * n_seq_tokens, 0);
        cb(qkv_mixed, "linear_attn_qkv_mixed", il);

        ggml_tensor * z = ggml_view_2d(ctx0, qkvz, n_z, n_seq_tokens * n_seqs, qkvz->nb[1], ggml_row_size(qkvz->type, n_qkv));
        cb(z, "z", il);

        return { qkv_mixed, z };
    }

    const auto & layer = model.layers[il];
    ggml_tensor * qkv = build_lora_mm(layer.wqkv, input, layer.wqkv_s);
    ggml_tensor * z = build_lora_mm(layer.wqkv_gate, input, layer.wqkv_gate_s);

    // On gfx1151 the 4096-token GDN panel took 128 ms with shared F16 input vs 162 ms from F32. Only the r256 panel reads F16.
    // Alpha and beta still read the F32 mix.
    auto can_stage = [&](const ggml_tensor * mm, int64_t rows) {
        return mm->op == GGML_OP_MUL_MAT && mm->src[1] == input && mm->ne[0] == rows && mm->ne[1] == n_seq_tokens &&
               mm->src[0]->type == GGML_TYPE_Q8_0 && ggml_is_contiguous(mm->src[0]) && ggml_is_matrix(mm->src[0]) &&
               mm->op_params[1] != GGML_HINT_EXACT_BATCH && ggml_prec_get_acc(mm) != GGML_PREC_F32 &&
               (ggml_prec_get_src(mm, 1) == GGML_PREC_UNDEFINED || ggml_prec_get_src(mm, 1) >= GGML_PREC_F16) &&
               qwen4exp_gdn_panel_q8_enabled(mm->src[0]);
    };
    if (n_seqs == 1 && n_seq_tokens >= 2048 && qwen4exp_gdn_panel_q8_tokens(n_seq_tokens) && loras->empty() &&
        input->ne[0] == 2048 && input->type == GGML_TYPE_F32 && ggml_is_matrix(input) && ggml_is_contiguous(input) &&
        can_stage(qkv, 8192) && can_stage(z, 4096)) {
        ggml_tensor * staged = ggml_cast(ctx0, input, GGML_TYPE_F16);
        qkv->src[1] = staged;
        z->src[1] = staged;
    }
    ggml_tensor * qkv_mixed = ggml_reshape_3d(ctx0, qkv, qkv->ne[0], n_seq_tokens, n_seqs);
    cb(qkv_mixed, "linear_attn_qkv_mixed", il);
    cb(z, "z", il);

    return { qkv_mixed, z };
}

ggml_tensor * llama_model_qwen4exp::graph::build_norm_gated(
        ggml_tensor * input,
        ggml_tensor * weights,
        ggml_tensor * gate,
        int           layer) {
    // the one numerical difference from Qwen3.5's GDN: sigmoid output gate, not silu
    // f16 output norm at prefill (fused_gdn_norm_f16; no LoRA, no bf16 or EXL3 ssm_out): the chain back to back so Vulkan runs it as
    // one RMS_NORM_MUL_SIGMUL_CPY pass writing only ssm_out's f16 B (Flash-Next REAP-320: +2-3% prefill, PPL 3.7972 vs 3.7973)
    const ggml_tensor * w_out = model.layers[layer].ssm_out;
    if (cparams.fused_gdn_norm_f16 && n_tokens >= (int64_t) cparams.gdn_norm_f16_min && loras->empty() && w_out != nullptr && w_out->type != GGML_TYPE_BF16 &&
            !(exl3 && exl3->linears.count(w_out))) {
        ggml_build_forward_expand(gf, gate);   // gate's own view nodes go ahead of the chain
        ggml_tensor * normalized = build_norm(input, weights, nullptr, LLM_NORM_RMS, layer);
        ggml_tensor * out = ggml_mul(ctx0, normalized, ggml_sigmoid(ctx0, gate));
        // LLAMA_GDN_NORM_PAD=N (as LLAMA_HC_XN_PAD): token stride value_dim + N where the packed rows all start on one DRAM
        // channel (256 B multiples sharing a factor of 8+ with the 16 channels, Flash-Next's 48 x 256 B); one buffer per graph
        static const int64_t pad = qwen4exp_env_pad("LLAMA_GDN_NORM_PAD");
        const int64_t row = out->ne[0] * out->ne[1];
        if (pad > 0 && (row * 2) % 256 == 0 && std::gcd<int64_t>(row * 2 / 256, 16) >= 8 && out->ne[3] == 1) {
            ggml_tensor * buf = pad_buf(&gdn_norm_pad_buf, row + pad, out->ne[2], "gdn_norm_pad");
            ggml_tensor * dst = ggml_view_4d(ctx0, buf, out->ne[0], out->ne[1], out->ne[2], 1,
                    out->ne[0] * ggml_element_size(buf), buf->nb[1], buf->nb[1] * out->ne[2], 0);
            // the destination's VIEW node goes into the graph ahead of the chain (see build_hc_mix)
            ggml_build_forward_expand(gf, dst);
            return ggml_cpy(ctx0, out, dst);
        }
        return ggml_cast(ctx0, out, GGML_TYPE_F16);
    }
    ggml_tensor * normalized = build_norm(input, weights, nullptr, LLM_NORM_RMS, layer);
    ggml_tensor * gated = ggml_sigmoid(ctx0, gate);

    return ggml_mul(ctx0, normalized, gated);
}

// Scoring strips: the scorer scratch is [n_blocks, strip] instead of [n_blocks, n_tokens], and each strip is
// trimmed to the blocks it can see. 512 queries keep the scratch in the Infinity Cache on gfx1151.
static int64_t qwen4exp_query_strip(int64_t n_tokens, int64_t n_stream) {
    return n_stream == 1 ? std::min<int64_t>(n_tokens, 512) : n_tokens;
}

// The indexer raw score F32 [n_blocks, n_idx_h, strip, n_stream] and its ReLU grow with the context (2 x 2 GiB at 1M keys, or with four 262144-key streams): halve the strip while the raw score exceeds 2^27 elements, down to 64 queries.
// 2^27 is the raw score at 262144 keys for Qwen3.8 Flash Next (ratio 4, 4 indexer heads, strip 512), so shorter contexts keep 512.
// Halves of 512 divide the q_first of the last-layer trim; a shorter ubatch has q_first = 0.
static int64_t qwen4exp_score_strip(int64_t n_tokens, int64_t n_stream, int64_t n_blocks, int64_t n_idx_h) {
    int64_t strip = qwen4exp_query_strip(n_tokens, n_stream);
    // split KV streams score all streams in one GEMM per strip ([n_blocks, n_idx_h * strip, n_stream]): the bound
    // counts them all. Their selection never trims the first queries (q_first = 0), so any strip divides it.
    while (strip >= 128 && n_stream * n_blocks * n_idx_h * strip > ((int64_t) 1 << 27)) {
        strip = (strip + 1) / 2;
    }
    return strip;
}

// Complete-block selection: pick indexer_top_k/ratio whole blocks that lie before the query's own block and
// append the query's own partial block as the tail (up to ratio-1 cells), -1 where nothing is visible. The
// selected rows then carry the visibility themselves, so attention can run without a mask. Only the selected-key
// attention kernels understand that layout (head 256, single stream; qsa_decode takes 1..512 queries, qsa_prefill
// larger ubatches). The HIP backend (RDNA3.5) and Vulkan (flash_attn_sel) have them, so the selection needs
// selected_key_attn: every QSA layer's device took the probe op with the cache's K/V types (llama_memory_hybrid_idx). Dense kernels do not read the list: ggml-cuda aborts, Vulkan declines.
// The depth bound mirrors GGML_QSA_MAX_KEYS of the HIP kernels for every backend (Vulkan flash_attn_sel goes to ~8M keys but takes the masked route above 1M too).
static constexpr int64_t QSA_MASKLESS_MAX_KV = 1048576;  // == GGML_QSA_MAX_KEYS: llama/ must not depend on ggml-cuda headers
static_assert(QSA_MASKLESS_MAX_KV % 4 == 0, "qsa_prefill requires a multiple-of-4 key count at its depth bound");

// split streams select per stream (one sequence's cells each); depth_warn is null where the decision is only re-checked
static bool qwen4exp_use_block_selection(bool blk_bias, int64_t ratio, int64_t n_kv,
        const llama_ubatch & ubatch, const llama_cparams & cparams, const llama_hparams & hparams,
        bool selected_key_attn, std::once_flag * depth_warn) {
    const bool eligible = selected_key_attn && blk_bias && cparams.causal_attn && ratio>1 && hparams.indexer_top_k%ratio==0 &&
        n_kv>hparams.indexer_top_k+ratio-1 && ubatch.token &&
        cparams.flash_attn && cparams.offload_kqv && hparams.f_max_alibi_bias==0.0f &&
        !hparams.attn_soft_cap && hparams.n_embd_head_k()==256 && hparams.n_embd_head_v()==256;
    if (eligible && n_kv > QSA_MASKLESS_MAX_KV && depth_warn) {
        // the masked route keeps full [n_kv, n_tokens] masks: the reserve can fail with no other hint
        const int64_t n_tokens = ubatch.n_tokens;
        std::call_once(*depth_warn, [n_kv, n_tokens, fn = __func__] {
            LLAMA_LOG_WARN("%s: n_kv = %" PRId64 " > %" PRId64 ": maskless QSA block selection is off, the masked route is used and the compute buffer grows with n_kv x n_ubatch "
                    "(%.1f GiB per F32 [%" PRId64 ", %" PRId64 "] mask; lower -c or -ub)\n",
                    fn, n_kv, QSA_MASKLESS_MAX_KV, (double) n_kv * n_tokens * sizeof(float) / (1024.0*1024.0*1024.0), n_kv, n_tokens);
        });
    }
    return eligible && n_kv <= QSA_MASKLESS_MAX_KV;
}

// Visible-prefix scoring bound. For one sequence with unique non-negative positions the indexer enumerates
// complete groups in increasing logical block order, so a compressed column's ordinal cannot exceed its logical
// block number: every block visible to any query in a strip lies in the first (max_query_position + 1)/ratio
// columns. Holes and physical cell permutations do not invalidate that upper bound. Blocks past it are invisible
// in the metadata anyway, so trimming them must not change the selection.
static std::vector<int64_t> qwen4exp_score_key_limits(const llama_memory_hybrid_idx_context * mctx,
        const llama_ubatch & ubatch, int64_t blocks, int64_t strip, int64_t ratio, int64_t budget, bool compact) {
    // llama_context::graph_reserve builds a worst-case graph from a synthetic ubatch whose positions are all 0.
    // Bounding that graph would reserve compute buffers for a narrow scorer and then execute full-width ones, so a
    // many-token ubatch whose positions are all identical is treated as synthetic and left unbounded.
    bool degenerate_pos = ubatch.pos && ubatch.n_tokens > 1;
    for (uint32_t i = 1; degenerate_pos && i < ubatch.n_tokens; ++i) {
        if (ubatch.pos[i] != ubatch.pos[0]) { degenerate_pos = false; }
    }
    if (!compact || ubatch.n_tokens<128 || degenerate_pos || !mctx->qsa_position_prefix(ubatch, (uint32_t) ratio)) {
        return {};
    }
    return qsa_prefix_limits(ubatch.pos,ubatch.n_tokens,strip,ratio,blocks,budget);
}

// compact visibility: limits = [block start per seq row (n_seq x blocks, INT32_MAX when the block is not a
// complete block of that seq)] ++ [tail start per query] ++ [row index per query]. Each query reads the start
// row of its own sequence, so one graph serves several sequences without a mask. A block is visible to a query
// iff its start < the query's tail start. log(step(.)) is 0 or -inf. With n_seq=1 this is the old single-seq
// layout (row_idx all 0) and produces byte-identical scores.
static ggml_tensor * qwen4exp_apply_compact_visibility(ggml_context *ctx,ggml_tensor *score,
        ggml_tensor *limits,int64_t blocks,int64_t n_seq,int64_t n_tps,int64_t first,int64_t queries) {
    if (score->ne[2] > 1) {
        // split streams hold one sequence each: limits = I32 [blocks + n_tps, n_stream], per stream the start row of
        // its sequence then the tail start per query (the same test as the F32 per-block bias, 1/n_tps of its size)
        const int64_t n_stream = score->ne[2];
        GGML_ASSERT(limits->type==GGML_TYPE_I32 && limits->ne[0]==blocks + n_tps && limits->ne[1]==n_stream &&
                score->ne[0]<=blocks && score->ne[1]==queries && score->ne[3]==1);
        auto *starts=ggml_cast(ctx,ggml_view_2d(ctx,limits,score->ne[0],n_stream,limits->nb[1],0),GGML_TYPE_F32);
        starts=ggml_reshape_3d(ctx,starts,score->ne[0],1,n_stream);
        auto *tails=ggml_cast(ctx,ggml_view_2d(ctx,limits,queries,n_stream,limits->nb[1],(blocks+first)*sizeof(int32_t)),GGML_TYPE_F32);
        tails=ggml_reshape_3d(ctx,tails,1,queries,n_stream);
        auto *visible=ggml_step(ctx,ggml_sub(ctx,ggml_repeat(ctx,tails,score),starts));
        return ggml_add(ctx,score,ggml_log(ctx,visible));
    }
    GGML_ASSERT(limits->type==GGML_TYPE_I32 && score->ne[0]<=blocks && score->ne[1]==queries && score->ne[2]==1);
    // one row is broadcast over the queries; several rows are cast first (n_seq x blocks) and then gathered per
    // query, so no pass over the full [blocks, queries] tensor is added
    ggml_tensor * starts = nullptr;
    if (n_seq == 1) {
        starts=ggml_cast(ctx,ggml_view_1d(ctx,limits,score->ne[0],0),GGML_TYPE_F32);
    } else {
        auto *starts2d=ggml_cast(ctx,ggml_view_2d(ctx,limits,score->ne[0],n_seq,blocks*sizeof(int32_t),0),GGML_TYPE_F32);
        auto *row_idx=ggml_view_1d(ctx,limits,queries,(blocks*n_seq+n_tps+first)*sizeof(int32_t));
        starts=ggml_get_rows(ctx,starts2d,row_idx);
    }
    auto *tails=ggml_cast(ctx,ggml_view_1d(ctx,limits,queries,(blocks*n_seq+first)*sizeof(int32_t)),GGML_TYPE_F32);
    tails=ggml_reshape_2d(ctx,tails,1,queries);
    auto *visible=ggml_step(ctx,ggml_sub(ctx,ggml_repeat(ctx,tails,score),starts));
    return ggml_add(ctx,score,ggml_log(ctx,visible));
}

// top block_budget blocks by score, in ascending block order, expanded to their cells (-1 for an invisible block:
// its score is -inf, so step(score + 1) is 0), followed by the tail cells
static ggml_tensor * qwen4exp_select_complete_blocks(ggml_context *ctx0, ggml_tensor *score,
        ggml_tensor *block_cells, ggml_tensor *tail, int64_t block_budget, int64_t r) {
    const int64_t n_blocks=score->ne[0], n_query=score->ne[1], n_stream=score->ne[2];
    GGML_ASSERT(score->type==GGML_TYPE_F32 && ggml_is_contiguous(score));
    GGML_ASSERT(block_cells->type==GGML_TYPE_I32 && block_cells->ne[0]==r*n_blocks && block_cells->ne[1]==n_stream);
    GGML_ASSERT(tail->type==GGML_TYPE_I32 && tail->ne[0]==r-1 && tail->ne[1]==n_query && tail->ne[3]==n_stream);
    GGML_ASSERT(n_blocks>=block_budget);
    ggml_tensor * blocks=ggml_cont(ctx0,ggml_top_k(ctx0,score,block_budget));
    ggml_tensor * order=ggml_argsort(ctx0,ggml_cast(ctx0,blocks,GGML_TYPE_F32),GGML_SORT_ORDER_ASC);
    ggml_tensor * blocks_view=ggml_view_4d(ctx0,blocks,1,block_budget,n_query,n_stream,
            blocks->nb[0],blocks->nb[1],blocks->nb[2],0);
    blocks=ggml_reshape_3d(ctx0,ggml_get_rows(ctx0,blocks_view,order),block_budget,n_query,n_stream);
    ggml_tensor * score_view=ggml_view_4d(ctx0,score,1,n_blocks,n_query,n_stream,
            score->nb[0],score->nb[1],score->nb[2],0);
    ggml_tensor * picked_score=ggml_get_rows(ctx0,score_view,blocks);
    ggml_tensor * valid=ggml_step(ctx0,ggml_scale_bias(ctx0,picked_score,1.0f,1.0f));
    ggml_tensor * cells_view=ggml_reshape_3d(ctx0,block_cells,r,n_blocks,n_stream);
    ggml_tensor * flat_blocks=ggml_reshape_2d(ctx0,blocks,block_budget*n_query,n_stream);
    ggml_tensor * cells=ggml_get_rows(ctx0,cells_view,flat_blocks);
    cells=ggml_reshape_4d(ctx0,cells,r,block_budget,n_query,n_stream);
    cells=ggml_scale_bias(ctx0,ggml_cast(ctx0,cells,GGML_TYPE_F32),1.0f,1.0f);
    cells=ggml_mul(ctx0,cells,valid);
    cells=ggml_cast(ctx0,ggml_scale_bias(ctx0,cells,1.0f,-1.0f),GGML_TYPE_I32);
    cells=ggml_reshape_4d(ctx0,cells,block_budget*r,n_query,1,n_stream);
    return ggml_concat(ctx0,cells,tail,0);
}

// strips are joined pairwise along ne[1] (balanced concat tree)
static void qwen4exp_append_strip(ggml_context * ctx, ggml_cgraph * graph,
        std::vector<ggml_tensor *> & chunks, ggml_tensor * value) {
    // the joined selection stays lazy: its consumer (the attention mask or the maskless kernel) pulls it in, as the
    // community builder did, so the node order around the attention block is unchanged
    GGML_UNUSED(graph);
    chunks.push_back(value);
    while (chunks.size()>1 && chunks.back()->ne[1]==chunks[chunks.size()-2]->ne[1]) {
        auto * right=chunks.back();chunks.pop_back();
        auto * left=chunks.back();chunks.pop_back();
        chunks.push_back(ggml_concat(ctx,left,right,1));
    }
}

static ggml_tensor * qwen4exp_finish_strips(ggml_context * ctx, ggml_cgraph * graph,
        std::vector<ggml_tensor *> & chunks) {
    GGML_UNUSED(graph);
    while (chunks.size()>1) {
        auto * right=chunks.back();chunks.pop_back();
        auto * left=chunks.back();chunks.pop_back();
        chunks.push_back(ggml_concat(ctx,left,right,1));
    }
    return chunks.front();
}

// QSA attends to a budget of whole blocks of compress_ratio tokens, plus the incomplete tail
// one mean-pooled indexer key scores each block; set_input resolves the cache layout
static std::pair<uint32_t, uint32_t> qwen4exp_qsa_padding_split(const llama_memory_hybrid_idx_context * mctx,
        const llama_ubatch & ubatch, const llama_cparams & cparams) {
    static const char * mode = std::getenv("LLAMA_HRX_QSA_ATTN_KV_STABLE");
    if (!mode || std::strcmp(mode, "1") != 0 || !cparams.causal_attn || !cparams.flash_attn || !cparams.offload_kqv) {
        return {};
    }
    const auto * attn = mctx->get_attn();
    return attn ? attn->get_query_padding_split(ubatch) : std::pair<uint32_t, uint32_t>{};
}

static int32_t qsa_score_clip_begin(const llama_memory_hybrid_idx_context * mctx,
        const llama_ubatch & ubatch, bool masked_causal) {
    static const char * mode = std::getenv("GGML_HRX_QSA_SCORE_CLIP");
    if (!masked_causal || !mode || std::strcmp(mode, "1") != 0 ||
            ubatch.n_tokens < 128 || ubatch.n_tokens > 32768 || mctx->get_n_stream() != 1) {
        return -1;
    }
    const uint32_t n_kv = mctx->get_idx()->get_n_kv();
    return n_kv >= 8192 && n_kv <= 49152 && mctx->qsa_score_clip_prefix(ubatch) ? ubatch.pos[0] : -1;
}

class llama_model_qwen4exp::llm_graph_input_qsa : public llm_graph_input_i {
public:
    llm_graph_input_qsa(const llama_memory_hybrid_idx_context * mctx, uint32_t ratio, bool blk_bias, bool causal_attn) :
        mctx(mctx), ratio(ratio), blk_bias(blk_bias), causal_attn(causal_attn) {}
    virtual ~llm_graph_input_qsa() = default;

    void set_input(const llama_ubatch * ubatch) override {
        mctx->get_idx()->set_input_k_idxs(k_idxs, ubatch);
        if (tail_idxs) {
            mctx->set_input_qsa_blocks(cell_blk, blk_cells, blk_pos, bias, tail_idxs, ubatch, ratio);
        } else {
            mctx->set_input_qsa(cell_blk, blk_cells, blk_pos, bias, ubatch, ratio, blk_bias, causal_attn);
        }
    }

    bool can_reuse(const llm_graph_params & params) override {
        mctx = static_cast<const llama_memory_hybrid_idx_context *>(params.mctx);

        const auto * idx = mctx->get_idx();
        if (idx == nullptr) {
            return false;
        }

        const int64_t n_kv     = idx->get_n_kv();
        const int64_t n_stream = mctx->get_n_stream();
        const int64_t n_blocks = ((int64_t) mctx->qsa_n_kv_window() + ratio - 1)/ratio;

        bool res = true;

        res &= params.ubatch.n_tokens % n_stream == 0;

        res &= k_idxs->ne[0]    == params.ubatch.n_tokens;
        res &= cell_blk->ne[0]  == n_kv;
        res &= cell_blk->ne[1]  == n_stream;
        res &= blk_cells->ne[0] == (int64_t) ratio*n_blocks;
        res &= blk_pos->ne[0]   == 4*n_blocks*n_stream;
        const int64_t n_tps = params.ubatch.n_tokens / n_stream;
        res &= bias->ne[0]      == (compact ? (n_stream == 1 ? n_blocks * params.cparams.n_seq_max + 2*n_tps : n_blocks + n_tps)
                                            : (blk_bias ? n_blocks : n_kv));
        res &= compact ? bias->ne[1] == (n_stream == 1 ? 1 : n_stream) : bias->ne[1] == params.ubatch.n_tokens/n_stream;

        // the selection mode and the strip bounds are baked into the graph, so a reused graph must agree on them
        const auto * attn = mctx->get_attn();
        const bool blocks = attn && qwen4exp_use_block_selection(blk_bias, ratio, n_kv,
                params.ubatch, params.cparams, params.hparams, mctx->qsa_selected_key_attn(), nullptr);
        const bool scalar = blocks && params.hparams.n_swa == 0 && (n_stream == 1 || n_tps >= 128) &&
                mctx->qsa_scalar_visibility(params.ubatch, ratio);
        res &= (tail_idxs != nullptr) == scalar;
        res &= compact == scalar;
        res &= maskless == scalar;
        if (tail_idxs) { res &= tail_idxs->ne[1] == params.ubatch.n_tokens/n_stream; }
        const int64_t next_strip = qwen4exp_score_strip(params.ubatch.n_tokens/n_stream, n_stream, n_blocks,
                params.hparams.indexer_n_head);
        const auto next_limits = qwen4exp_score_key_limits(mctx, params.ubatch, n_blocks, next_strip, ratio,
                params.hparams.indexer_top_k/ratio, compact && n_stream == 1);
        res &= score_strip == next_strip;
        res &= score_key_limits == next_limits;
        res &= clip_begin == qsa_score_clip_begin(mctx, params.ubatch, blk_bias && causal_attn && ratio == 4);
        if (device_mask) {
            res &= mctx->qsa_score_clip_prefix(params.ubatch, true);
        }
        res &= padding_split == qwen4exp_qsa_padding_split(mctx, params.ubatch, params.cparams);

        return res;
    }

    // per stream: a cell index names a different token in each stream
    ggml_tensor * k_idxs    = nullptr;   // I32 [n_tokens]
    ggml_tensor * cell_blk  = nullptr;   // I32 [n_kv, n_stream]
    ggml_tensor * blk_cells = nullptr;   // I32 [ratio*n_blocks, n_stream]
    ggml_tensor * blk_pos   = nullptr;   // I32 [4*n_blocks*n_stream]
    ggml_tensor * bias      = nullptr;   // F32 [n_blocks or n_kv, n_tokens/n_stream, n_stream], or the compact
                                         // I32 [n_seq_max*n_blocks + 2*n_tps] visibility limits

    std::pair<uint32_t, uint32_t> padding_split{};

    // complete-block selection (see qwen4exp_use_block_selection): the query's own partial block, -1 padded
    ggml_tensor * tail_idxs = nullptr;   // I32 [ratio-1, n_tokens/n_stream, n_stream]
    bool compact  = false;               // I32 limits instead of the F32 per-block bias
    bool maskless = false;               // attention drops the mask: the selected rows carry the visibility
    std::vector<ggml_tensor *> bias_strips;
    std::vector<ggml_tensor *> mask_strips;
    int32_t clip_begin = -1;
    ggml_tensor * device_mask = nullptr;
    ggml_tensor * device_bias = nullptr;
    int64_t score_strip = 0;
    std::vector<int64_t> score_key_limits;   // per strip, empty = no bound

    const llama_memory_hybrid_idx_context * mctx;
    const uint32_t ratio;

    // the per-cell half of the bias is the attention mask, so only the per-block half is uploaded
    const bool blk_bias;

    // this is fixed for the graph's lifetime, as causal_attn is part of the reuse key (llm_graph_params::allow_reuse)
    const bool causal_attn;
};

// indexer-key store only: the cache is written every ubatch, the selection is skipped while it fits the budget
class llama_model_qwen4exp::llm_graph_input_qsa_k : public llm_graph_input_i {
public:
    llm_graph_input_qsa_k(const llama_memory_hybrid_idx_context * mctx) : mctx(mctx) {}
    virtual ~llm_graph_input_qsa_k() = default;

    void set_input(const llama_ubatch * ubatch) override {
        mctx->get_idx()->set_input_k_idxs(k_idxs, ubatch);
    }

    bool can_reuse(const llm_graph_params & params) override {
        mctx = static_cast<const llama_memory_hybrid_idx_context *>(params.mctx);

        const auto * idx = mctx->get_idx();
        if (idx == nullptr) {
            return false;
        }

        return k_idxs->ne[0] == params.ubatch.n_tokens;
    }

    ggml_tensor * k_idxs = nullptr;   // I32 [n_tokens]

    const llama_memory_hybrid_idx_context * mctx;
};

class llm_graph_input_qsa_cache : public llm_graph_input_i {
public:
    llm_graph_input_qsa_cache(const llama_memory_hybrid_idx_context * mctx, int il, bool active, bool fast) :
        mctx(mctx), il(il), active(active), fast(fast) {}
    void set_input(const llama_ubatch *) override {
        if (!active) { return; }
        if (fast) { mctx->qsa_fill_updates(members, positions, rows); }
        mctx->qsa_commit(il);
    }
    bool can_reuse(const llm_graph_params & params) override {
        mctx = static_cast<const llama_memory_hybrid_idx_context *>(params.mctx);
        return mctx->qsa_prefix_matches(params.ubatch) == active &&
            (!active || mctx->qsa_fast(il, params.ubatch) == fast) &&
            (!fast || rows->ne[0] == (params.ubatch.n_tokens+3)/4+2);
    }
    const llama_memory_hybrid_idx_context * mctx;
    int il;
    bool active;
    bool fast;
    ggml_tensor * members = nullptr;
    ggml_tensor * positions = nullptr;
    ggml_tensor * rows = nullptr;
};

void llama_model_qwen4exp::graph::build_qsa_store_k(
        const llama_memory_hybrid_idx_context * mctx_hyb,
        ggml_tensor *                           cur,
        int                                     il) {
    const llama_kv_cache_context * mctx_idx = mctx_hyb->get_idx();

    const int64_t idx_dim = hparams.indexer_head_size;

    if (qsa_k_inp == nullptr) {
        auto inp = std::make_unique<llm_graph_input_qsa_k>(mctx_hyb);
        inp->k_idxs = mctx_idx->build_input_k_idxs(ctx0, ubatch);
        qsa_k_inp = inp.get();
        res->add_input(std::move(inp));
    }

    ggml_tensor * k_raw = build_lora_mm(model.layers[il].index_k_proj, cur);
    k_raw = ggml_reshape_3d(ctx0, k_raw, idx_dim, 1, n_tokens);
    cb(k_raw, "indexer_k_raw", il);

    ggml_build_forward_expand(gf, mctx_idx->cpy_k(ctx0, k_raw, qsa_k_inp->k_idxs, il));
}

static bool qwen4exp_hrx_qsa_device_mask(ggml_backend_dev_t dev, int64_t n_kv, int64_t n_q, int64_t streams) {
    static const char * mode = std::getenv("GGML_HRX_QSA_DEVICE_MASK");
    if (!mode || std::strcmp(mode, "1") != 0 || !dev || n_q < 1 || n_q > 4 || streams != 1 || n_kv < 2048 || n_kv > 65536) {
        return false;
    }
    const auto reg = ggml_backend_dev_backend_reg(dev);
    return reg && std::strcmp(ggml_backend_reg_name(reg), "HRX") == 0;
}

ggml_tensor * llama_model_qwen4exp::graph::build_qsa_top_k(
        const llama_memory_hybrid_idx_context * mctx_hyb,
        ggml_tensor *                           cur,
        ggml_tensor *                           inp_pos,
        ggml_tensor *                           kq_mask,
        int *                                   sections,
        int                                     il,
        int64_t                                 q_first,
        ggml_tensor *                           q_pos,
        bool                                    cache_only) {
    const llama_kv_cache_context * mctx_idx = mctx_hyb->get_idx();

    const int64_t idx_dim  = hparams.indexer_head_size;
    const int64_t n_idx_h  = hparams.indexer_n_head;
    const int64_t r        = hparams.dsv4_compress_ratios[il];
    const int64_t n_kv     = mctx_idx->get_n_kv();

    GGML_ASSERT(r > 0);

    // blocks are keyed by position, which can run ahead of the occupied cells (see qsa_n_kv_window)
    const int64_t n_blocks = ((int64_t) mctx_hyb->qsa_n_kv_window() + r - 1)/r;

    // build_attn_qsa and the KQ mask need the tokens to divide evenly across the streams
    const int64_t n_stream = mctx_hyb->get_n_stream();
    GGML_ASSERT(n_tokens % n_stream == 0);
    const int64_t n_tps = n_tokens/n_stream;

    // maskless multi-seq: one block-start row per sequence, row index = seq id, bounded by n_seq_max so every
    // runtime seq id lands in range. n_seq=1 (np1) reduces the compact layout to the original single-seq one.
    const int64_t n_seq = cparams.n_seq_max;

    // only the "which block is visible" half of the bias varies per block
    // the rest is the visible/not test the attention mask already carries, so upload the per-block half only: 1/ratio of the cells
    // alibi writes distances instead of a mask, so it opts out
    // the mask also holds an mrope rule for the query's own position, but only 2d image positions can differ there
    const bool blk_bias = kq_mask != nullptr &&
        kq_mask->ne[0] == n_kv && kq_mask->ne[1] == n_tps && kq_mask->ne[3] == n_stream &&
        !hparams.use_alibi;

    // nothing above depends on the layer, so the layers sharing a ratio share one input set
    llm_graph_input_qsa * inp = nullptr;

    const auto it = qsa_inps.find((uint32_t) r);
    if (it != qsa_inps.end()) {
        inp = it->second;
    } else {
        auto qsa = std::make_unique<llm_graph_input_qsa>(mctx_hyb, (uint32_t) r, blk_bias, cparams.causal_attn);

        qsa->k_idxs    = mctx_idx->build_input_k_idxs(ctx0, ubatch);
        qsa->cell_blk  = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, n_kv, n_stream);
        qsa->blk_cells = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, r*n_blocks, n_stream);
        qsa->blk_pos   = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 4*n_blocks*n_stream);
        const auto * attn_ctx = mctx_hyb->get_attn();
        const bool blocks = attn_ctx && qwen4exp_use_block_selection(blk_bias, r, n_kv, ubatch, cparams, hparams,
                mctx_hyb->qsa_selected_key_attn(),
                &static_cast<const llama_model_qwen4exp &>(model).qsa_depth_warn_once);
        // split streams: only the prefill kernel takes several streams (>= 128 queries each); decode keeps the mask
        const bool scalar = blocks && hparams.n_swa == 0 && (n_stream == 1 || n_tps >= 128) &&
                mctx_hyb->qsa_scalar_visibility(ubatch, (uint32_t) r);
        qsa->compact  = scalar;   // I32 limits: one stream, or split streams of one sequence each
        qsa->maskless = scalar;
        qsa->padding_split = qwen4exp_qsa_padding_split(mctx_hyb, ubatch, cparams);
        qsa->score_strip = qwen4exp_score_strip(n_tps, n_stream, n_blocks, hparams.indexer_n_head);
        qsa->clip_begin = qsa_score_clip_begin(mctx_hyb, ubatch, blk_bias && cparams.causal_attn && r == 4);
        qsa->score_key_limits = qwen4exp_score_key_limits(mctx_hyb, ubatch, n_blocks, qsa->score_strip, r,
                hparams.indexer_top_k/r, qsa->compact && n_stream == 1);
        qsa->bias = !qsa->compact ? ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, blk_bias ? n_blocks : n_kv, n_tps, n_stream) :
            n_stream == 1 ? ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_blocks*n_seq + 2*n_tps) :
                            ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, n_blocks + n_tps, n_stream);

        ggml_set_input(qsa->cell_blk);
        ggml_set_input(qsa->blk_cells);
        ggml_set_input(qsa->blk_pos);
        ggml_set_input(qsa->bias);
        // complete-block selection lists cells with -1 sentinels (invisible blocks, empty tail slots) that only the
        // maskless kernel understands; when the visibility is not scalar (2-D image positions in the cache, a block
        // split over sequence sets) the attention takes the masked path, whose set_rows would write row -1, so the
        // block-expanded top-k with the per-block bias is used there instead
        if (scalar) {
            GGML_ASSERT(hparams.indexer_top_k % r == 0);
            qsa->tail_idxs = ggml_new_tensor_3d(ctx0, GGML_TYPE_I32, r-1, n_tps, n_stream);
            ggml_set_input(qsa->tail_idxs);
        }

        inp = qsa.get();
        res->add_input(std::move(qsa));
        qsa_inps.emplace((uint32_t) r, inp);
    }

    // cached indexer keys are raw: pooling precedes norm and rotation, so apply neither
    ggml_tensor * k_raw = build_lora_mm(model.layers[il].index_k_proj, cur);
    k_raw = ggml_reshape_3d(ctx0, k_raw, idx_dim, 1, n_tokens);
    cb(k_raw, "indexer_k_raw", il);

    ggml_build_forward_expand(gf, mctx_idx->cpy_k(ctx0, k_raw, inp->k_idxs, il));

    // one key head, so rows are contiguous. get_k gives [idx_dim, n_head_kv, n_kv, n_stream].
    ggml_tensor * k_all = mctx_idx->get_k(ctx0, il);
    k_all = ggml_view_3d(ctx0, k_all, idx_dim, n_kv, n_stream, k_all->nb[2], k_all->nb[3], 0);

    ggml_tensor * storage = r == 4 && blk_bias && cparams.causal_attn && n_stream == 1 ? mctx_hyb->qsa_cache(ctx0, il) : nullptr;
    ggml_tensor * cached = storage && mctx_hyb->qsa_prefix_matches(ubatch) ? storage : nullptr;
    const bool fast_cache = cached && mctx_hyb->qsa_fast(il, ubatch);
    const int64_t prep_blocks = fast_cache ? (n_tokens+3)/4+2 : n_blocks;
    ggml_tensor * member_rows = inp->blk_cells;
    ggml_tensor * block_positions = inp->blk_pos;
    ggml_tensor * cache_rows = nullptr;
    if (storage) {
        auto cache_input = std::make_unique<llm_graph_input_qsa_cache>(mctx_hyb, il, cached != nullptr, fast_cache);
        if (fast_cache) {
            member_rows = cache_input->members = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, r*prep_blocks);
            block_positions = cache_input->positions = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 4*prep_blocks);
            cache_rows = cache_input->rows = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, prep_blocks);
            ggml_set_input(member_rows); ggml_set_input(block_positions); ggml_set_input(cache_rows);
        }
        res->add_input(std::move(cache_input));
    }
    const auto prepare_keys = [&](ggml_tensor * member_rows, ggml_tensor * block_positions, int64_t prep_blocks) {
        ggml_tensor * members = ggml_get_rows(ctx0, k_all, member_rows);
        members = ggml_reshape_4d(ctx0, members, idx_dim, r, prep_blocks, n_stream);

        ggml_tensor * pooled = nullptr;
        for (int64_t i = 0; i < r; ++i) {
            ggml_tensor * slice = ggml_cont(ctx0,
                    ggml_view_3d(ctx0, members, idx_dim, prep_blocks, n_stream,
                            members->nb[2], members->nb[3], i*members->nb[1]));
            pooled = pooled ? ggml_add(ctx0, pooled, slice) : slice;
        }
        pooled = ggml_scale(ctx0, pooled, 1.0f/(float) r);
        cb(pooled, "indexer_k_pooled", il);

        pooled = ggml_reshape_3d(ctx0, pooled, idx_dim, prep_blocks*n_stream, 1);
        pooled = build_norm(pooled, model.layers[il].index_k_norm, nullptr, LLM_NORM_RMS, il);

        pooled = ggml_reshape_3d(ctx0, pooled, idx_dim, 1, prep_blocks*n_stream);
        pooled = ggml_rope_multi(ctx0, pooled, block_positions, nullptr,
                n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
                ext_factor, attn_factor, beta_fast, beta_slow);
        pooled = ggml_reshape_3d(ctx0, pooled, idx_dim, prep_blocks, n_stream);
        return pooled;
    };
    ggml_tensor * pooled = prepare_keys(member_rows, block_positions, prep_blocks);
    if (cached) {
        auto * prepared = ggml_reshape_2d(ctx0, pooled, idx_dim, prep_blocks);
        auto * destination = fast_cache ? cached : ggml_view_2d(ctx0, cached, idx_dim, n_blocks, cached->nb[1], 0);
        auto * written = fast_cache ? ggml_set_rows(ctx0, destination, prepared, cache_rows) : ggml_cpy(ctx0, prepared, destination);
        ggml_build_forward_expand(gf, written);
        pooled = ggml_view_3d(ctx0, written, idx_dim, n_blocks, 1, written->nb[1], written->nb[1]*n_blocks, 0);
        cb(pooled, "indexer_k_cached", il);
    }
    cb(pooled, "indexer_k", il);

    if (cache_only) {
        // set_input still fills these tensors. Views make the allocator check their sizes as the cache grows; unused leaves are not checked.
        for (ggml_tensor * t : { inp->cell_blk, inp->blk_cells, inp->blk_pos, inp->bias, inp->tail_idxs }) {
            if (t) {
                ggml_build_forward_expand(gf, ggml_view_1d(ctx0, t, ggml_nelements(t), 0));
            }
        }
        ggml_build_forward_expand(gf, pooled);
        return nullptr;
    }

    // LLAMA_FN_LAST_ATTN_TRIM: queries only for rows [q_first, n_tokens) (one stream, so rows are tokens)
    GGML_ASSERT(q_first == 0 || (n_stream == 1 && q_pos != nullptr));
    const int64_t n_q = n_tokens - q_first;
    ggml_tensor * cur_q = q_first == 0 ? cur : ggml_view_2d(ctx0, cur, cur->ne[0], n_q, cur->nb[1], q_first*cur->nb[1]);
    ggml_tensor * q = build_lora_mm(model.layers[il].index_q_proj, cur_q);
    q = ggml_reshape_3d(ctx0, q, idx_dim, n_idx_h, n_q);
    q = build_norm(q, model.layers[il].index_q_norm, nullptr, LLM_NORM_RMS, il);
    q = ggml_rope_multi(ctx0, q, q_first == 0 ? inp_pos : q_pos, nullptr,
            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow);
    cb(q, "indexer_q", il);

    const int64_t strip = qwen4exp_score_strip(n_tps, n_stream, n_blocks, n_idx_h);
    GGML_ASSERT(q_first % strip == 0);
    GGML_ASSERT(inp->score_strip == strip);

    // the strips slice the block cells and the tails; copy these host inputs to the compute backend once, so no strip
    // needs an input copy and the scheduler cannot cut a split inside a (fused) block selection
    ggml_tensor * blk_cells = inp->blk_cells;
    ggml_tensor * tail_idxs = inp->tail_idxs;
    if (tail_idxs) {
        blk_cells = ggml_cont(ctx0, blk_cells);
        tail_idxs = ggml_cont(ctx0, tail_idxs);
        ggml_build_forward_expand(gf, blk_cells);
        ggml_build_forward_expand(gf, tail_idxs);
    }
    // the per-block bias (or the compact limits) of split streams too: a strip reads strided views of it, and the
    // scheduler would copy each view of the host input with its whole span (all n_stream rows) and keep every copy of
    // the graph alive. The compact limits are read twice per strip (block starts and tails), even with one strip
    ggml_tensor * bias_all = inp->bias;
    if (bias_all && n_stream > 1 && (inp->compact || strip < n_tps)) {
        bias_all = ggml_cont(ctx0, bias_all);
        ggml_build_forward_expand(gf, bias_all);
    }

    static const char * qsa_index_join = std::getenv("GGML_HRX_QSA_INDEX_JOIN");
    const auto dev = model.dev_layer(il);
    const auto reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    const bool keep_index_on_hrx = qsa_index_join && std::strcmp(qsa_index_join, "1") == 0 &&
            n_stream == 1 && n_tps >= 127 && cparams.flash_attn && cparams.offload_kqv &&
            reg && std::strcmp(ggml_backend_reg_name(reg), "HRX") == 0;

    using rank_bitmap_fn = ggml_tensor * (*)(ggml_context *, ggml_tensor *, ggml_tensor *, ggml_tensor *, bool);
    rank_bitmap_fn rank_bitmap = nullptr;
    const char * exact_mode = std::getenv("GGML_HRX_QSA_EXACT_BITMAP");
    const char * selected_mode = std::getenv("GGML_HRX_QSA_SELECTED_SCHEDULE");
    const auto * attn = mctx_hyb->get_attn();
    // Qwen4 on gfx1151, 4352 cells: direct bitmaps took 6 ms vs 33 ms to expand, select, join and pack. Keep the smaller grids on top-k.
    if (exact_mode && std::strcmp(exact_mode, "1") == 0 && selected_mode && std::strcmp(selected_mode, "1") == 0 &&
        !tail_idxs && keep_index_on_hrx && blk_bias && r == 4 && hparams.indexer_top_k == 2048 &&
        n_kv >= 4096 && n_kv <= 49152 && n_kv % 256 == 0 && n_blocks <= 16384 &&
        strip >= 128 && strip <= 512 && (n_tps % strip == 0 || n_tps % strip >= 128) && q_first == 0 &&
        cparams.causal_attn && !hparams.attn_soft_cap && hparams.f_max_alibi_bias == 0.0f &&
        n_tps >= 128 && n_tps <= 32768 && kq_mask->type == GGML_TYPE_F16 && ggml_is_contiguous(kq_mask) &&
        attn && attn->get_n_kv() == n_kv && attn->type_k() == GGML_TYPE_F16 && attn->type_v() == GGML_TYPE_F16 &&
        hparams.n_embd_head_k() == 256 && hparams.n_embd_head_v() == 256 && hparams.n_head(il) == 8*hparams.n_head_kv(il)) {
        rank_bitmap = reinterpret_cast<rank_bitmap_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_hrx_qsa_rank_bitmap"));
        if (rank_bitmap) {
            auto * probe_q = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, 256, n_tps, hparams.n_head(il));
            auto * probe_k = ggml_permute(ctx0, attn->get_k(ctx0, il), 0, 2, 1, 3);
            auto * v_raw = attn->get_v(ctx0, il);
            auto * probe_v = ggml_permute(ctx0, v_raw, 0, 2, 1, 3);
            if (v_raw->nb[1] > v_raw->nb[2]) {
                probe_v = ggml_transpose(ctx0, probe_v);
            }
            auto * probe = ggml_flash_attn_ext(ctx0, probe_q, probe_k, probe_v, kq_mask, 1.0f, 0.0f, 0.0f);
            probe->src[6] = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, n_kv/32, n_tps);
            probe->op_params[GGML_FLASH_ATTN_EXT_HRX_QSA_PARAM] = GGML_FLASH_ATTN_EXT_HRX_QSA_BITMAP_MARKER;
            if (!ggml_backend_dev_supports_op(dev, probe)) {
                rank_bitmap = nullptr;
            }
        }
    }

    // Only a linear text prefix has cell == position and complete blocks [0, end/4).
    if (rank_bitmap && !inp->device_mask && inp->clip_begin >= 0 && hparams.n_swa == 0 &&
            n_blocks*4 == n_kv && cparams.n_seq_max == 1 && mctx_hyb->qsa_score_clip_prefix(ubatch, true)) {
        using visibility_fn = ggml_tensor * (*)(ggml_context *, int32_t, int64_t, int64_t, bool);
        auto make = reinterpret_cast<visibility_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_hrx_qsa_visibility"));
        if (make) {
            for (int i = 0; i < ggml_backend_sched_get_n_backends(sched); ++i) {
                auto backend = ggml_backend_sched_get_backend(sched, i);
                if (ggml_backend_get_device(backend) == dev) {
                    inp->device_mask = make(ctx0, inp->clip_begin, n_kv, n_tps, false);
                    inp->device_bias = make(ctx0, inp->clip_begin, n_kv, n_tps, true);
                    ggml_backend_sched_set_tensor_backend(sched, inp->device_mask, backend);
                    ggml_backend_sched_set_tensor_backend(sched, inp->device_bias, backend);
                    break;
                }
            }
        }
    }
    if (inp->device_mask) {
        kq_mask = inp->device_mask;
        bias_all = inp->device_bias;
    }
    std::vector<ggml_tensor *> selected;
    for (int64_t first = q_first; first < n_tps; first += strip) {
        const int64_t n_query = std::min(strip, n_tps - first);
        // trim the scorer to the blocks this strip can actually see
        const int64_t score_blocks = inp->score_key_limits.empty()
                ? n_blocks : inp->score_key_limits[first/strip];
        ggml_tensor * score_keys = pooled;
        if (score_blocks < n_blocks) {
            score_keys = ggml_view_3d(ctx0, pooled, idx_dim, score_blocks, n_stream, pooled->nb[1], pooled->nb[2], 0);
            cb(score_keys, "indexer_k_bounded", il);
        }
        const bool whole = first == 0 && n_query == n_tps;   // one strip: the original tensors, no views
        // Share host input views across layers so the scheduler uploads each strip once.
        const auto strip_view = [&](ggml_tensor * src, std::vector<ggml_tensor *> & shared, const auto & make) -> ggml_tensor * {
            if (src == nullptr || whole) {
                return src;
            }
            if (!keep_index_on_hrx) {
                return make();
            }
            if (shared.empty()) {
                shared.resize((n_tps + strip - 1)/strip);
            }
            ggml_tensor * & view = shared[first/strip];
            if (view == nullptr || view->src[0] != src) {
                view = make();
            }
            return view;
        };
        ggml_tensor * bias = strip_view(inp->compact ? nullptr : bias_all, inp->bias_strips, [&] {
            return ggml_view_3d(ctx0, bias_all, bias_all->ne[0], n_query, n_stream,
                    bias_all->nb[1], bias_all->nb[2], first*bias_all->nb[1]);
        });
        ggml_tensor * query_mask = strip_view(kq_mask, inp->mask_strips, [&] {
            return ggml_view_4d(ctx0, kq_mask, n_kv, n_query, 1, n_stream,
                    kq_mask->nb[1], kq_mask->nb[2], kq_mask->nb[3], first*kq_mask->nb[1]);
        });

        // rectify each head dot product before the sum, as in the DeepSeek lightning indexer
        // mul_mat matches ne[2], so the queries of stream s only meet the blocks of stream s
        static const char * stable_score = std::getenv("LLAMA_HRX_QSA_SCORE_QUERY_BATCH");
        const bool batch_queries = stable_score && std::strcmp(stable_score, "1") == 0 &&
                whole && n_stream == 1 && n_query >= 1 && n_query <= 4 && idx_dim == 128 && n_idx_h == 4 &&
                q->type == GGML_TYPE_F32 && score_keys->type == GGML_TYPE_F32 && ggml_is_contiguous(q) &&
                q->ne[2] == n_query && q->ne[3] == 1 && score_keys->ne[2] == 1 && score_keys->ne[3] == 1 &&
                reg && std::strcmp(ggml_backend_reg_name(reg), "HRX") == 0;
        ggml_tensor * score = ggml_mul_mat(ctx0, score_keys, batch_queries ? q :
                whole ? ggml_reshape_3d(ctx0, q, idx_dim, n_idx_h*n_tps, n_stream) :
                ggml_view_3d(ctx0, q, idx_dim, n_idx_h*n_query, n_stream, q->nb[1], q->nb[2]*(n_tps - q_first), (first - q_first)*q->nb[2]));
        if (rank_bitmap && inp->clip_begin >= 0 && n_idx_h == 4 && idx_dim == 128 && hparams.n_swa == 0) {
            const int32_t start = inp->clip_begin + first;
            const int32_t spare = std::min<int64_t>((inp->clip_begin + n_tps)/4, n_blocks - 1);
            score->op_params[GGML_MUL_MAT_HRX_QSA_CLIP_BEGIN] = start + 1;
            score->op_params[GGML_MUL_MAT_HRX_QSA_CLIP_SPARE] = spare + 1;
        }
        score = ggml_reshape_4d(ctx0, score, score_blocks, n_idx_h, n_query, n_stream);
        score = ggml_relu(ctx0, score);

        // the heads sit side by side on ne[1] and there are only a few of them
        ggml_tensor * summed = nullptr;
        for (int64_t h = 0; h < n_idx_h; ++h) {
            ggml_tensor * slice = ggml_view_3d(ctx0, score, score_blocks, n_query, n_stream,
                    score->nb[2], score->nb[3], h*score->nb[1]);
            summed = summed ? ggml_add(ctx0, summed, slice) : ggml_cont(ctx0, slice);
        }

        score = summed;
        cb(score, "indexer_score", il);

        // one value per block, so it is cheaper to bias here than after the cells are expanded
        if (inp->compact) {
            score = qwen4exp_apply_compact_visibility(ctx0, score, bias_all, n_blocks, n_seq, n_tps, first, n_query);
        } else if (blk_bias) {
            score = ggml_add(ctx0, score, bias);
        }

        if (tail_idxs) {
            ggml_tensor * tail = whole ? ggml_reshape_4d(ctx0, tail_idxs, r-1, n_tps, 1, n_stream)
                : ggml_view_4d(ctx0, tail_idxs, r-1, n_query, 1, n_stream,
                    tail_idxs->nb[1], tail_idxs->nb[2], tail_idxs->nb[2], first*tail_idxs->nb[1]);
            ggml_tensor * block_cells = score_blocks < n_blocks ?
                ggml_view_2d(ctx0, blk_cells, r*score_blocks, n_stream, blk_cells->nb[1], 0) : blk_cells;
            ggml_tensor * top_k = qwen4exp_select_complete_blocks(ctx0, score, block_cells, tail,
                    hparams.indexer_top_k/r, r);
            cb(top_k, "indexer_top_k", il);
            qwen4exp_append_strip(ctx0, gf, selected, top_k);
            continue;
        }

        if (rank_bitmap) {
            auto * bitmap = rank_bitmap(ctx0, score, inp->cell_blk, query_mask, true);
            GGML_ASSERT(ggml_backend_dev_supports_op(dev, bitmap));
            cb(bitmap, "indexer_bitmap", il);
            qwen4exp_append_strip(ctx0, gf, selected, bitmap);
            continue;
        }

        // Every cell of a block starts with the same score before applying the cell mask.
        ggml_tensor * expanded = ggml_get_rows(ctx0,
                ggml_cont(ctx0, ggml_permute(ctx0, score, 1, 0, 2, 3)), inp->cell_blk);
        expanded = ggml_cont(ctx0, ggml_permute(ctx0, expanded, 1, 0, 2, 3));

        if (blk_bias) {
            // flash attention keeps the mask in f16; the scores are f32
            ggml_tensor * mask = query_mask->type == GGML_TYPE_F32 ? query_mask : ggml_cast(ctx0, query_mask, GGML_TYPE_F32);
            expanded = ggml_add(ctx0, expanded, ggml_reshape_3d(ctx0, mask, n_kv, n_query, n_stream));
        } else {
            expanded = ggml_add(ctx0, expanded, bias);
        }
        cb(expanded, "indexer_score_tokens", il);

        // the reference returns indexer_top_k + compress_ratio - 1: whole blocks plus the tail
        const int64_t width = std::min<int64_t>(n_kv, (int64_t) hparams.indexer_top_k + r - 1);

        ggml_tensor * top_k = ggml_top_k(ctx0, expanded, width);
        // TOP_K already owns contiguous I32 rows. Keep this copy out of the CPU split.
        if (!(keep_index_on_hrx && ggml_is_contiguous(top_k)) &&
            (!cparams.flash_attn || !cparams.offload_kqv || !qwen4exp_hrx_qsa_device_mask(dev, n_kv, n_query, n_stream))) {
            top_k = ggml_cont(ctx0, top_k);
        }

        // build_attn_qsa reads [n_top_k, n_batch, 1, n_stream], matching the KQ mask.
        top_k = ggml_reshape_4d(ctx0, top_k, width, n_query, 1, n_stream);
        cb(top_k, "indexer_top_k", il);
        qwen4exp_append_strip(ctx0, gf, selected, top_k);
    }
    ggml_tensor * top_k = qwen4exp_finish_strips(ctx0, gf, selected);
    // Mark the representation on the graph value, not by guessing from its width.
    if (rank_bitmap) {
        top_k->op_params[qsa_graph_bitmap_slot] = GGML_FLASH_ATTN_EXT_HRX_QSA_BITMAP_MARKER;
    }

    return top_k;
}

// Dense GQA self-attention restricted to the cells that top_k names.
// The mask build below copies the MLA sparse path in llm_graph_context::build_attn.
ggml_tensor * llama_model_qwen4exp::graph::build_attn_qsa(
        llm_graph_input_attn_kv * inp,
        ggml_tensor *             q_cur,
        ggml_tensor *             k_cur,
        ggml_tensor *             v_cur,
        ggml_tensor *             top_k,
        float                     kq_scale,
        int                       il) {
    // rotate q/k/v before they reach a quantized cache, as the dense path does. the indexer
    // has already scored with its own query in build_qsa_top_k, so top_k is unaffected.
    if (inp->self_k_rot[il]) {
        q_cur = llama_mul_mat_hadamard(ctx0, q_cur, inp->self_k_rot[il]);
        k_cur = llama_mul_mat_hadamard(ctx0, k_cur, inp->self_k_rot[il]);
    }

    if (inp->self_v_rot[il]) {
        v_cur = llama_mul_mat_hadamard(ctx0, v_cur, inp->self_v_rot[il]);
    }

    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    // expand k later to enable rope fusion which directly writes into k-v cache
    const auto * mctx_cur = inp->mctx;
    const auto & k_idxs = inp->get_k_idxs();
    const auto & v_idxs = inp->get_v_idxs();

    ggml_build_forward_expand(gf, q_cur);
    ggml_build_forward_expand(gf, v_cur);
    const char * mode = std::getenv("GGML_HRX_QSA_V_APPEND");
    const auto dev = model.dev_layer(il);
    const auto reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    const bool append = mode && std::strcmp(mode, "1") == 0 && reg &&
        std::strcmp(ggml_backend_reg_name(reg), "HRX") == 0 && cparams.flash_attn && cparams.offload_kqv &&
        ubatch.n_seqs == 1 && v_cur->ne[2] >= 128 && !inp->self_v_rot[il];
    ggml_tensor * v_store = mctx_cur->cpy_v(ctx0, v_cur, v_idxs, il);
    if (append && v_store->type == GGML_TYPE_F16) {
        if (v_store->op_params[GGML_SET_ROWS_HRX_Q8_CACHE_PARAM] != GGML_SET_ROWS_HRX_FUSED_V_MARKER) {
            v_store->op_params[GGML_SET_ROWS_HRX_Q8_CACHE_PARAM] = 1;
        }
        ggml_build_forward_expand(gf, v_store);
    }

    ggml_build_forward_expand(gf, k_cur);
    ggml_tensor * k_store = mctx_cur->cpy_k(ctx0, k_cur, k_idxs, il);
    if (reg && std::strcmp(ggml_backend_reg_name(reg), "HRX") == 0 && cparams.flash_attn && cparams.offload_kqv &&
        ubatch.n_seqs == 1 && !inp->self_k_rot[il] && k_store->type == GGML_TYPE_F16) {
        k_store->op_params[GGML_SET_ROWS_HRX_Q8_CACHE_PARAM] = 2;
    }
    ggml_build_forward_expand(gf, k_store);
    ggml_build_forward_expand(gf, v_store);

    ggml_tensor * packed_v = mctx_cur->get_v_packed(ctx0, il, v_store);
    ggml_tensor * packed_decode_v = q_cur->ne[2] == 2 ? packed_v : nullptr;
    ggml_tensor * kq_mask = inp->get_kq_mask();

    // complete-block selection lists only the cells a query may see (-1 elsewhere), so the selected-key kernels
    // need no mask; the dispatcher aborts if such an op ever reaches a dense kernel (ggml-cuda fattn.cu)
    const auto shared_qsa = qsa_inps.find((uint32_t) hparams.dsv4_compress_ratios[il]);
    if (shared_qsa != qsa_inps.end() && shared_qsa->second->device_mask) {
        kq_mask = shared_qsa->second->device_mask;
    }
    const bool maskless = shared_qsa != qsa_inps.end() && shared_qsa->second->maskless;
    if (maskless) {
        ggml_tensor * q = q_cur;
        ggml_tensor * k = mctx_cur->get_k(ctx0, il);
        ggml_tensor * v = mctx_cur->get_v(ctx0, il);
        ggml_tensor * cur = build_attn_mha(q, k, v, nullptr, nullptr, nullptr, nullptr, nullptr, 0, kq_scale, il, top_k, 0);
        cb(cur, "kqv_out", il);
        if (inp->self_v_rot[il]) {
            cur = llama_mul_mat_hadamard(ctx0, cur, inp->self_v_rot[il]);
        }
        return cur;
    }

    const bool bitmap_ids = top_k->op_params[qsa_graph_bitmap_slot] == GGML_FLASH_ATTN_EXT_HRX_QSA_BITMAP_MARKER;
    const char * selected_mode = std::getenv("GGML_HRX_QSA_SELECTED_SCHEDULE");
    if (selected_mode && std::strcmp(selected_mode, "1") == 0 && cparams.flash_attn && cparams.offload_kqv &&
        q_cur->ne[3] == 1 && q_cur->ne[2] >= 127 && q_cur->ne[2] <= 32768 && !hparams.attn_soft_cap &&
        hparams.f_max_alibi_bias == 0.0f && kq_mask->type == GGML_TYPE_F16 && kq_mask->ne[3] == 1 &&
        top_k->ne[3] == 1 && ggml_is_contiguous(kq_mask) && kq_mask->ne[0] % 256 == 0) {
        const auto dev = model.dev_layer(il);
        const auto reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
        using selected_probe = bool (*)(ggml_backend_dev_t, const ggml_tensor *);
        const auto supports = reg ? reinterpret_cast<selected_probe>(
                ggml_backend_reg_get_proc_address(reg, "ggml_backend_hrx_qsa_selected_prefill")) : nullptr;
        if (supports) {
            ggml_tensor * q = ggml_permute(ctx0, q_cur, 0, 2, 1, 3);
            ggml_tensor * k_raw = mctx_cur->get_k(ctx0, il);
            ggml_tensor * v_raw = mctx_cur->get_v(ctx0, il);
            const bool v_trans = v_raw->nb[1] > v_raw->nb[2];
            ggml_tensor * k = ggml_permute(ctx0, k_raw, 0, 2, 1, 3);
            ggml_tensor * v = ggml_permute(ctx0, v_raw, 0, 2, 1, 3);
            if (v_trans) {
                v = ggml_transpose(ctx0, v);
            }
            ggml_tensor * fa = ggml_flash_attn_ext(ctx0, q, k, v, kq_mask, kq_scale, 0.0f, 0.0f);
            if (bitmap_ids) {
                fa->src[6] = top_k;
            } else {
                ggml_flash_attn_ext_add_top_k(fa, top_k, 0);
            }
            ggml_prec_set_acc(fa, GGML_PREC_F32);
            fa->op_params[GGML_FLASH_ATTN_EXT_HRX_QSA_PARAM] =
                bitmap_ids ? GGML_FLASH_ATTN_EXT_HRX_QSA_BITMAP_MARKER : GGML_FLASH_ATTN_EXT_HRX_QSA_MARKER;
            // Layers below this index keep the reference arithmetic of the selected kernel (GGML_HRX_QSA_QUAD).
            static const char * quad_min = std::getenv("LLAMA_HRX_QSA_QUAD_MIN_LAYER");
            if (quad_min && il < std::atoi(quad_min)) {
                fa->op_params[GGML_FLASH_ATTN_EXT_HRX_QSA_EXACT_PARAM] = GGML_FLASH_ATTN_EXT_HRX_QSA_EXACT_MARKER;
            }
            fa->src[7] = packed_v;
            if (supports(dev, fa)) {
                for (int i = 0; i < ggml_backend_sched_get_n_backends(sched); ++i) {
                    auto backend = ggml_backend_sched_get_backend(sched, i);
                    if (ggml_backend_get_device(backend) != dev) {
                        continue;
                    }
                    ggml_backend_sched_set_tensor_backend(sched, fa, backend);
                    res->add_fused_node({LLM_FUSED_OP_FLASH_ATTN, fa, il});
                    ggml_tensor * cur = ggml_reshape_2d(ctx0, fa, fa->ne[0]*fa->ne[1], fa->ne[2]*fa->ne[3]);
                    cb(cur, "kqv_out", il);
                    if (inp->self_v_rot[il]) {
                        cur = llama_mul_mat_hadamard(ctx0, cur, inp->self_v_rot[il]);
                    }
                    return cur;
                }
            }
        }
    }

    GGML_ASSERT(!bitmap_ids);
    const auto mask_device = model.dev_layer(il);
    if (cparams.flash_attn && cparams.offload_kqv && kq_mask->type == GGML_TYPE_F16 &&
        top_k->ne[2] == 1 && kq_mask->ne[2] == 1 && kq_mask->ne[3] == 1 &&
        qwen4exp_hrx_qsa_device_mask(mask_device, kq_mask->ne[0], kq_mask->ne[1], top_k->ne[3])) {
        const int64_t nk = kq_mask->ne[0];
        const int64_t nq = kq_mask->ne[1];
        ggml_tensor * base = ggml_cast(ctx0, kq_mask, GGML_TYPE_F32);
        ggml_tensor * fill = ggml_fill(ctx0, base, -INFINITY);
        ggml_tensor * rows = ggml_reshape_3d(ctx0, fill, 1, nk, nq);
        ggml_tensor * ids = ggml_reshape_2d(ctx0, top_k, top_k->ne[0], nq);
        ggml_tensor * zero_rows = ggml_fill(ctx0, ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, 1, top_k->ne[0], nq), 0.0f);
        ggml_tensor * scatter = ggml_set_rows(ctx0, rows, zero_rows, ids);
        ggml_tensor * sum = ggml_add(ctx0, ggml_reshape_2d(ctx0, scatter, nk, nq), base);
        ggml_tensor * mask = ggml_cast(ctx0, sum, GGML_TYPE_F16);
        ggml_tensor * ops[] = { base, fill, zero_rows, scatter, sum, mask };
        if (std::all_of(std::begin(ops), std::end(ops), [&](ggml_tensor * op) {
                    return ggml_backend_dev_supports_op(mask_device, op);
                })) {
            for (int i = 0; i < ggml_backend_sched_get_n_backends(sched); ++i) {
                auto backend = ggml_backend_sched_get_backend(sched, i);
                if (ggml_backend_get_device(backend) != mask_device) {
                    continue;
                }
                // The old mask bounced through CPU on each sparse decode layer on gfx1151.
                for (auto * op : ops) {
                    ggml_backend_sched_set_tensor_backend(sched, op, backend);
                }
                cb(mask, "qsa_device_mask", il);
                ggml_tensor * k = mctx_cur->get_k(ctx0, il);
                ggml_tensor * v = mctx_cur->get_v(ctx0, il);
                ggml_tensor * cur;
                const auto split = shared_qsa != qsa_inps.end() ? shared_qsa->second->padding_split : std::pair<uint32_t, uint32_t>{};
                if (!packed_decode_v && split.first > 0 && split.first < nq && split.second < nk && k->ne[2] == nk && v->ne[2] == nk &&
                        k->ne[3] == 1 && v->ne[3] == 1 && v->nb[1] <= v->nb[2] && k->type == GGML_TYPE_F16 && v->type == GGML_TYPE_F16) {
                    // Keep the earlier row's gfx1151 reduction order when a later row extends the padded view.
                    const auto attend = [&](int64_t start, int64_t count, int64_t extent) {
                        ggml_tensor * q = ggml_view_3d(ctx0, q_cur, q_cur->ne[0], q_cur->ne[1], count,
                                q_cur->nb[1], q_cur->nb[2], start*q_cur->nb[2]);
                        ggml_tensor * ms = ggml_view_2d(ctx0, mask, extent, count, mask->nb[1], start*mask->nb[1]);
                        if (!ggml_is_contiguous(ms)) {
                            ms = ggml_cont(ctx0, ms);
                        }
                        ggml_tensor * ks = extent == nk ? k : ggml_view_3d(ctx0, k, k->ne[0], k->ne[1], extent, k->nb[1], k->nb[2], 0);
                        ggml_tensor * vs = extent == nk ? v : ggml_view_3d(ctx0, v, v->ne[0], v->ne[1], extent, v->nb[1], v->nb[2], 0);
                        return build_attn_mha(q, ks, vs, nullptr, ms, nullptr, nullptr, nullptr, 0, kq_scale, il);
                    };
                    ggml_tensor * early = attend(0, split.first, split.second);
                    ggml_tensor * late  = attend(split.first, nq - split.first, nk);
                    cur = ggml_concat(ctx0, early, late, 1);
                } else {
                    cur = build_attn_mha(q_cur, k, v, nullptr, mask, nullptr, nullptr, nullptr, 0, kq_scale, il, top_k, 0,
                            false, nullptr, nullptr, packed_decode_v);
                }
                cb(cur, "kqv_out", il);
                if (inp->self_v_rot[il]) {
                    cur = llama_mul_mat_hadamard(ctx0, cur, inp->self_v_rot[il]);
                }
                return cur;
            }
        }
    }

    // prepare new kq mask - starts filled with -INFINITY
    ggml_tensor * kq_mask_all = ggml_fill(ctx0, kq_mask, -INFINITY);

    // reshape KQ mask into tensor with rows of size 1:
    // [n_kv, n_batch, 1, n_stream] -> [1, n_kv, n_batch, n_stream]
    kq_mask_all = ggml_view_4d(ctx0, kq_mask_all, 1, kq_mask_all->ne[0], kq_mask_all->ne[1], kq_mask_all->ne[3], kq_mask_all->nb[0], kq_mask_all->nb[1], kq_mask_all->nb[2], 0);

    // reshape top_k indices: [n_top_k, n_batch, 1, n_stream] -> [n_top_k, n_batch, n_stream, 1]
    ggml_tensor * top_k_3d = ggml_view_4d(ctx0, top_k, top_k->ne[0], top_k->ne[1], top_k->ne[3], 1, top_k->nb[1], top_k->nb[2], top_k->ne[3]*top_k->nb[3], 0);

    // prepare zero-filled tensor with rows of size 1: [1, n_top_k, n_batch, n_stream]
    // this will be our source of zero values for unmasking top k mask elements
    ggml_tensor * zeros = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, 1, top_k_3d->ne[0], top_k_3d->ne[1], top_k_3d->ne[2]);
    zeros = ggml_fill(ctx0, zeros, 0.0f);

    // modify KQ mask by unmasking elements that are in top_k indices
    // ggml_set_rows([1, n_kv, n_batch, n_stream], [1, n_top_k, n_batch, n_stream], [n_top_k, n_batch, n_stream, 1])
    ggml_tensor * kq_mask_top_k = ggml_set_rows(ctx0, kq_mask_all, zeros, top_k_3d);

    // reshape to restore the original shape of KQ mask:
    // [1, n_kv, n_batch, n_stream] -> [n_kv, n_batch, 1, n_stream]
    kq_mask_top_k = ggml_view_4d(ctx0, kq_mask_top_k, kq_mask_top_k->ne[1], kq_mask_top_k->ne[2], 1, kq_mask_top_k->ne[3], kq_mask_top_k->nb[2], kq_mask_top_k->nb[3], kq_mask_top_k->nb[3], 0);

    // combine with the original kq mask
    kq_mask_top_k = ggml_add(ctx0, kq_mask_top_k, kq_mask);

    ggml_tensor * q = q_cur;
    ggml_tensor * k = mctx_cur->get_k(ctx0, il);
    ggml_tensor * v = mctx_cur->get_v(ctx0, il);

    // TODO: enable sparse attention when we are ready
    // ref: https://github.com/ggml-org/llama.cpp/pull/27970
    //ggml_tensor * cur = build_attn_mha(q, k, v, nullptr, kq_mask_top_k, nullptr, nullptr, nullptr, top_k->ne[0], kq_scale, il);
    ggml_tensor * cur = build_attn_mha(q, k, v, nullptr, kq_mask_top_k, nullptr, nullptr, nullptr, 0, kq_scale, il, top_k, 0,
            false, nullptr, nullptr, packed_decode_v);
    cb(cur, "kqv_out", il);

    // the rotation is its own inverse, so undo it on the value side of the output
    if (inp->self_v_rot[il]) {
        cur = llama_mul_mat_hadamard(ctx0, cur, inp->self_v_rot[il]);
    }

    return cur;
}

// LLAMA_FN_LAST_ATTN_TRIM (default on, =0 off): in the last layer, run the queries, the indexer queries, the selection and the
// attention only for the last score strip of the ubatch, [q_first, n_tokens), when every output row lies in it (a prefill
// ubatch whose only output is its last token). K/V and the indexer keys of every row are still stored, so the cache is the
// same; the FFN half of the last layer is already trimmed to the output rows. Port of Gufo's final-layer query-tile pruning
// (EXPERIMENTS.md:20, N2). The tile keeps the prefill shapes (a whole score strip, >= 512 rows at a 2048-token ubatch, so
// the GEMMs and the attention stay on their prefill paths), but a GEMM over fewer columns may take another tile size:
// not bit-identical by construction, KL-gated.
static bool qwen4exp_last_attn_trim() {
    static const bool on = [] { const char * e = getenv("LLAMA_FN_LAST_ATTN_TRIM"); return e == nullptr || atoi(e) != 0; }();
    return on;
}

// the trimmed tile's inputs: its positions (the layout llm_graph_input_pos uploads, rows [t0, n_tokens)) and the output rows
// relative to t0. A graph built for one output pattern is reused only while every output stays inside the tile.
struct llm_graph_input_qwen4exp_tile : public llm_graph_input_i {
    llm_graph_input_qwen4exp_tile(int64_t t0, int64_t n_tokens, int64_t n_outputs, uint32_t n_pos_per_embd)
        : t0(t0), n_tokens(n_tokens), n_outputs(n_outputs), n_pos_per_embd(n_pos_per_embd) {}

    void set_input(const llama_ubatch * ub) override {
        const int64_t nt = n_tokens - t0;
        std::vector<int32_t> pos_data(nt*n_pos_per_embd);
        for (uint32_t k = 0; k < n_pos_per_embd; ++k) {
            for (int64_t i = 0; i < nt; ++i) {
                // text tokens with M-RoPE: the three position dims repeat the 1-D position, the fourth is 0
                pos_data[k*nt + i] = ub->token && n_pos_per_embd == 4 ? (k < 3 ? ub->pos[t0 + i] : 0) : ub->pos[k*n_tokens + t0 + i];
            }
        }
        ggml_backend_tensor_set(pos, pos_data.data(), 0, pos_data.size()*sizeof(int32_t));
        std::vector<int32_t> ids;
        for (int64_t i = 0; i < n_tokens; ++i) {
            if (ub->output[i]) {
                GGML_ASSERT(i >= t0);   // can_reuse admits only output patterns inside the tile
                ids.push_back((int32_t) (i - t0));
            }
        }
        GGML_ASSERT((int64_t) ids.size() == n_outputs);
        ggml_backend_tensor_set(out_ids, ids.data(), 0, ids.size()*sizeof(int32_t));
    }

    bool can_reuse(const llm_graph_params & params) override {
        if ((int64_t) params.ubatch.n_tokens != n_tokens || (int64_t) params.n_outputs != n_outputs || params.ubatch.output == nullptr) {
            return false;
        }
        for (int64_t i = 0; i < t0; ++i) {
            if (params.ubatch.output[i]) {
                return false;
            }
        }
        return true;
    }

    const int64_t  t0, n_tokens, n_outputs;
    const uint32_t n_pos_per_embd;
    ggml_tensor * pos     = nullptr;   // I32 [(n_tokens - t0) * n_pos_per_embd]
    ggml_tensor * out_ids = nullptr;   // I32 [n_outputs]
};

ggml_tensor * llama_model_qwen4exp::graph::build_layer_attn(
        llm_graph_input_attn_kv * inp,
        const llama_memory_hybrid_idx_context * mctx_hyb,
        ggml_tensor *             cur,
        ggml_tensor *             inp_pos,
        int *                     sections,
        int                       il,
        int64_t                   q_first,
        ggml_tensor **            tile_out_ids,
        bool                      cache_only) {
    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    // indexer reads the same block input as q/k/v; no context (the MTP draft attends
    // dense, see build_layer_attn's caller in graph_mtp), no cache, or no ratio means dense
    const bool qsa = mctx_hyb != nullptr && mctx_hyb->get_idx() != nullptr && hparams.dsv4_compress_ratios[il] > 0;

    ggml_tensor * top_k = nullptr;
    bool trim = false;                 // LLAMA_FN_LAST_ATTN_TRIM taken: queries for rows [q_first, n_tokens) only
    ggml_tensor * q_pos = nullptr;
    if (qsa) {
        // The selection keeps min(n_kv, top_k + ratio - 1) cells. While the cache holds no more
        // cells than that, every cell is selected and the top-k mask is a no-op on the causal
        // mask, so attend dense (same result) and only store this ubatch's indexer keys for
        // when the context grows past the budget. Mirrors the reference "seqlen <= topk" path.
        const int64_t r     = hparams.dsv4_compress_ratios[il];
        const int64_t n_kv  = mctx_hyb->get_idx()->get_n_kv();
        const int64_t width = (int64_t) hparams.indexer_top_k + r - 1;
        // LLAMA_QSA_DENSE_SHORTCUT=0 forces the selection path (validation)
        static const bool shortcut = [] {
            const char * env = getenv("LLAMA_QSA_DENSE_SHORTCUT");
            return env == nullptr || atoi(env) != 0;
        }();
        if (shortcut && n_kv <= width) {
            build_qsa_store_k(mctx_hyb, cur, il);
        } else {
            // the trim needs the maskless selection (the masked path reads the full-batch KQ mask) and one stream; the
            // input set of this ratio was made by an earlier layer
            const auto it_inp = qsa_inps.find((uint32_t) r);
            if (q_first > 0 && tile_out_ids && mctx_hyb->get_n_stream() == 1 && it_inp != qsa_inps.end() && it_inp->second->maskless &&
                    q_first % qwen4exp_query_strip(n_tokens, 1) == 0) {
                auto tile = std::make_unique<llm_graph_input_qwen4exp_tile>(q_first, n_tokens, n_outputs, hparams.n_pos_per_embd());
                tile->pos     = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, (n_tokens - q_first) * hparams.n_pos_per_embd());
                tile->out_ids = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_outputs);
                ggml_set_input(tile->pos);
                ggml_set_input(tile->out_ids);
                q_pos   = tile->pos;
                *tile_out_ids = tile->out_ids;
                res->add_input(std::move(tile));
                trim = true;
                static bool logged = false;
                if (!logged) {
                    logged = true;
                    LLAMA_LOG_INFO("%s: LLAMA_FN_LAST_ATTN_TRIM: layer %d attention runs query rows [%" PRId64 ", %" PRId64 ") of %" PRId64 "\n",
                            __func__, il, q_first, (int64_t) n_tokens, (int64_t) n_tokens);
                }
            }
            top_k = build_qsa_top_k(mctx_hyb, cur, inp_pos, inp->get_kq_mask(), sections, il, trim ? q_first : 0, q_pos, cache_only);
        }
    }
    const int64_t n_q   = trim ? n_tokens - q_first : n_tokens;
    ggml_tensor * cur_q = trim ? ggml_view_2d(ctx0, cur, cur->ne[0], n_q, cur->nb[1], q_first*cur->nb[1]) : cur;

    // Qwen3Next uses a single Q projection that outputs query + gate
    ggml_tensor * Qcur_full = build_lora_mm(model.layers[il].wq, cur_q, model.layers[il].wq_s); // [ (n_embd_head * 2) * n_head, n_q ]
    cb(Qcur_full, "Qcur_full", il);

    ggml_tensor * Qcur = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_q,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head, 0);
    cb(Qcur, "Qcur_reshaped", il);

    Qcur = build_norm(Qcur, model.layers[il].attn_q_norm, nullptr, LLM_NORM_RMS, il);
    cb(Qcur, "Qcur_normed", il);

    ggml_tensor * Kcur = build_lora_mm(model.layers[il].wk, cur, model.layers[il].wk_s);
    cb(Kcur, "Kcur", il);

    ggml_tensor * Vcur = build_lora_mm(model.layers[il].wv, cur, model.layers[il].wv_s);
    cb(Vcur, "Vcur", il);

    Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
    Kcur = build_norm(Kcur, model.layers[il].attn_k_norm, nullptr, LLM_NORM_RMS, il);
    cb(Kcur, "Kcur_normed", il);

    ggml_tensor * gate = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_q,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head,
        ggml_element_size(Qcur_full) * n_embd_head);
    gate = ggml_cont_2d(ctx0, gate, n_embd_head * n_head, n_q);
    cb(gate, "gate_reshaped", il);

    Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);

    // Apply IMRoPE
    Qcur = ggml_rope_multi(
            ctx0, Qcur, trim ? q_pos : inp_pos, nullptr,
            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow
            );

    Kcur = ggml_rope_multi(
            ctx0, Kcur, inp_pos, nullptr,
            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow
            );

    cb(Qcur, "Qcur", il);
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

    if (cache_only) {
        // the K/V writes of build_attn, in its order, and nothing after them; the query has no consumer
        if (inp->self_k_rot[il]) {
            Kcur = llama_mul_mat_hadamard(ctx0, Kcur, inp->self_k_rot[il]);
        }
        if (inp->self_v_rot[il]) {
            Vcur = llama_mul_mat_hadamard(ctx0, Vcur, inp->self_v_rot[il]);
        }
        ggml_build_forward_expand(gf, Vcur);
        ggml_build_forward_expand(gf, Kcur);
        ggml_build_forward_expand(gf, inp->mctx->cpy_k(ctx0, Kcur, inp->get_k_idxs(), il));
        ggml_build_forward_expand(gf, inp->mctx->cpy_v(ctx0, Vcur, inp->get_v_idxs(), il));
        return nullptr;
    }

    const float kq_scale = hparams.f_attention_scale == 0.0f ? 1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;

    if (top_k) {
        cur = build_attn_qsa(inp, Qcur, Kcur, Vcur, top_k, kq_scale, il);
    } else {
        cur = build_attn(inp,
                    nullptr, nullptr, nullptr,
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
    }
    cb(cur, "attn_pregate", il);

    ggml_tensor * gate_sigmoid = ggml_sigmoid(ctx0, gate);
    cb(gate_sigmoid, "gate_sigmoid", il);

    cur = ggml_mul(ctx0, cur, gate_sigmoid);
    cb(cur, "attn_gated", il);

    cur = build_lora_mm(model.layers[il].wo, cur, model.layers[il].wo_s);
    cb(cur, "attn_output", il);

    return cur;
}

static bool qwen4exp_gdn_panel_prefill(const ggml_tensor * qkv) {
    const ggml_tensor * mm = qkv->src[0];
    return qkv->op == GGML_OP_RESHAPE && qkv->ne[0] == 8192 &&
           qkv->ne[2] == 1 && mm->op == GGML_OP_MUL_MAT && mm->src[0]->ne[0] == 2048 &&
           ((qkv->ne[1] >= 1024 && qkv->ne[1] <= 8192 && qkv->ne[1] % 256 == 0 && (mm->src[0]->type == GGML_TYPE_Q4_K || mm->src[0]->type == GGML_TYPE_Q6_K)) ||
            (mm->src[0]->type == GGML_TYPE_Q8_0 && qwen4exp_gdn_panel_q8_tokens(qkv->ne[1]) &&
             qwen4exp_gdn_panel_q8_enabled(mm->src[0])));
}

ggml_tensor * llama_model_qwen4exp::graph::build_layer_attn_linear(
        llm_graph_input_rs * inp,
        ggml_tensor *        cur,
        int                  il) {
    const auto * mctx_cur = inp->mctx;

    const int64_t d_inner      = hparams.ssm_d_inner;
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t head_k_dim   = hparams.ssm_d_state;
    const int64_t num_k_heads  = hparams.ssm_n_group;
    const int64_t num_v_heads  = hparams.ssm_dt_rank;
    const int64_t head_v_dim   = hparams.ssm_d_state;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    GGML_ASSERT(n_seqs != 0);
    GGML_ASSERT(ubatch.equal_seqs());
    GGML_ASSERT(ubatch.n_tokens == n_seq_tokens * n_seqs);
    GGML_ASSERT(head_v_dim * num_v_heads == d_inner);

    auto qkvz = build_qkvz(cur, il);
    ggml_tensor * qkv_mixed = qkvz.first;
    ggml_tensor * z         = qkvz.second;
    const bool panel_prefill = qwen4exp_gdn_panel_prefill(qkv_mixed);

    ggml_tensor * beta = build_lora_mm(qwen4exp_dec_weight(model, model.layers[il].ssm_beta, n_tokens, loras->empty()), cur, model.layers[il].ssm_beta_s);
    beta = ggml_reshape_4d(ctx0, beta, 1, num_v_heads, n_seq_tokens, n_seqs);
    cb(beta, "beta", il);

    ggml_tensor * alpha = build_lora_mm(qwen4exp_dec_weight(model, model.layers[il].ssm_alpha, n_tokens, loras->empty()), cur, model.layers[il].ssm_alpha_s);
    alpha = ggml_reshape_3d(ctx0, alpha, num_v_heads, n_seq_tokens, n_seqs);
    cb(alpha, "alpha", il);

    // emit the two small projections ahead of the recurrence so that the elementwise chain
    // conv -> norms -> gate -> beta -> gated_delta_net -> state copy -> norm is contiguous in the
    // graph (the CUDA backend fuses that decode chain into a single kernel)
    if (!panel_prefill) {
        ggml_build_forward_expand(gf, qkv_mixed);
    }
    ggml_build_forward_expand(gf, z);
    ggml_build_forward_expand(gf, beta);
    ggml_build_forward_expand(gf, alpha);

    beta = ggml_sigmoid(ctx0, beta);
    cb(beta, "beta_sigmoid", il);

    ggml_tensor * alpha_biased   = ggml_add(ctx0, alpha, model.layers[il].ssm_dt);
    ggml_tensor * alpha_softplus = ggml_softplus(ctx0, alpha_biased);
    cb(alpha_softplus, "a_softplus", il);

    ggml_tensor * gate = ggml_mul(ctx0, alpha_softplus, model.layers[il].ssm_a);  // -A_log.exp() * softplus
    cb(gate, "gate", il);

    gate = ggml_reshape_4d(ctx0, gate, 1, num_v_heads, n_seq_tokens, n_seqs);

    ggml_tensor * conv_states_all = mctx_cur->get_r_l(il);
    ggml_tensor * ssm_states_all  = mctx_cur->get_s_l(il);

    ggml_tensor * conv_kernel      = model.layers[il].ssm_conv1d;
    const int64_t conv_kernel_size = conv_kernel->ne[0];

    // the channels must match how load_arch_tensors sizes wqkv, not ssm_d_inner
    const int64_t conv_channels    = head_k_dim * num_k_heads * 2 + head_v_dim * num_v_heads;

    auto build_conv_input = [&]() {
        return build_conv_state_at(inp, conv_states_all, qkv_mixed, conv_kernel_size - 1, conv_channels, il);
    };
    ggml_tensor * conv_input = panel_prefill ? nullptr : build_conv_input();

    // with the identity mapping of the sequences the state is read from its cache row, a copy of it is not made
    const bool in_place = inp->s_copy_main_identity;
    ggml_tensor * state = build_rs(inp, ssm_states_all, hparams.n_embd_s(), n_seqs, in_place ? llm_graph_get_rows_fn() : llm_graph_get_rows_fn(ggml_get_rows), in_place);
    state = ggml_reshape_4d(ctx0, state, head_v_dim, head_v_dim, num_v_heads, n_seqs);
    cb(state, "state_predelta", il);

    if (panel_prefill) {
        // Keep the projection, state copy, convolution and SiLU in one range for HRX.
        conv_input = build_conv_input();
    }

    ggml_tensor * conv_output_proper = ggml_ssm_conv(ctx0, conv_input, conv_kernel);
    cb(conv_output_proper, "conv_output_raw", il);

    ggml_tensor * conv_output_silu = ggml_silu(ctx0, conv_output_proper);
    cb(conv_output_silu, "conv_output_silu", il);
    if (panel_prefill) {
        ggml_build_forward_expand(gf, conv_output_silu);
    }

    ggml_tensor * conv_qkv_mix = conv_output_silu;

    const bool scan = panel_prefill && qkv_mixed->src[0]->src[1]->type == GGML_TYPE_F16 && head_k_dim == 128 && head_v_dim == 128;
    if (scan) {
        ggml_tensor * heads = ggml_reshape_3d(ctx0, conv_qkv_mix, 128, conv_channels / 128, n_seq_tokens);
        conv_qkv_mix = ggml_cont(ctx0, ggml_permute(ctx0, heads, 0, 2, 1, 3));
        ggml_build_forward_expand(gf, conv_qkv_mix);
    }

    auto view_heads = [&](int64_t dim, int64_t heads, int64_t offset) {
        const size_t head = ggml_row_size(conv_qkv_mix->type, dim);
        const size_t row = ggml_row_size(conv_qkv_mix->type, conv_channels);
        return ggml_view_4d(ctx0, conv_qkv_mix, dim, heads, n_seq_tokens, n_seqs,
                scan ? head * n_seq_tokens : head, scan ? head : row, row * n_seq_tokens,
                ggml_row_size(conv_qkv_mix->type, offset) * (scan ? n_seq_tokens : 1));
    };
    ggml_tensor * q_conv = view_heads(head_k_dim, num_k_heads, 0);
    ggml_tensor * k_conv = view_heads(head_k_dim, num_k_heads, head_k_dim * num_k_heads);
    ggml_tensor * v_conv = view_heads(head_v_dim, num_v_heads, 2 * head_k_dim * num_k_heads);

    cb(q_conv, "q_conv", il);
    cb(k_conv, "k_conv", il);
    cb(v_conv, "v_conv", il);


    const float eps_norm = hparams.f_norm_rms_eps;

    q_conv = build_gdn_l2_norm(ctx0, q_conv, eps_norm);
    k_conv = build_gdn_l2_norm(ctx0, k_conv, eps_norm);

    cb(q_conv, "q_conv_predelta", il);
    cb(k_conv, "k_conv_predelta", il);
    cb(v_conv, "v_conv_predelta", il);

    ggml_tensor * output = build_recurrent_attn(inp, ssm_states_all, q_conv, k_conv, v_conv, gate, beta, state, il);

    ggml_tensor * z_2d = ggml_reshape_4d(ctx0, z, head_v_dim, num_v_heads, n_seq_tokens, n_seqs);

    // gated normalization, as self.norm(core_attn_out, z) in the reference
    ggml_tensor * attn_out_norm = build_norm_gated(output, model.layers[il].ssm_norm, z_2d, il);

    // a padded f16 norm output (LLAMA_GDN_NORM_PAD) is viewed, not reshaped: ssm_out reads its rows through the stride
    ggml_tensor * final_output = ggml_is_contiguous(attn_out_norm)
            ? ggml_reshape_3d(ctx0, attn_out_norm, head_v_dim * num_v_heads, n_seq_tokens, n_seqs)
            : ggml_view_3d(ctx0, attn_out_norm, head_v_dim * num_v_heads, n_seq_tokens, n_seqs,
                    attn_out_norm->nb[2], attn_out_norm->nb[3], 0);
    cb(final_output, "final_output", il);

    cur = build_lora_mm(model.layers[il].ssm_out, final_output, model.layers[il].ssm_out_s);
    cb(cur, "linear_attn_out", il);
    if (final_output->type == GGML_TYPE_F16) {
        res->add_fused_node({LLM_FUSED_OP_GDN_NORM_F16, cur->op == GGML_OP_MUL ? cur->src[0] : cur, il});
    }

    cur = ggml_reshape_2d(ctx0, cur, n_embd, n_seq_tokens * n_seqs);

    return cur;
}

ggml_tensor * llama_model_qwen4exp::graph::build_layer_ffn(ggml_tensor * cur, const int il) {
    if (model.layers[il].ffn_gate_inp == nullptr) {
        cur = build_ffn(cur,
            model.layers[il].ffn_up,   NULL, model.layers[il].ffn_up_s,
            model.layers[il].ffn_gate, NULL, model.layers[il].ffn_gate_s,
            model.layers[il].ffn_down, NULL, model.layers[il].ffn_down_s,
            NULL,
            LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(cur, "ffn_out", il);
        return cur;
    }

    // Shared-expert gate/up projections first: they read the same `cur` as the router matvec that opens
    // build_moe_ffn, so the backend can launch [up, gate, glu, router] as one grouped kernel. Same math as
    // build_ffn(LLM_FFN_SILU, LLM_FFN_PAR) without a swiglu clamp.
    ggml_tensor * shexp_act = nullptr;
    if (model.layers[il].ffn_up_shexp != nullptr && model.layers[il].ffn_gate_shexp != nullptr &&
            !(il >= 0 && hparams.swiglu_clamp_shexp[il] > 1e-6f)) {
        const auto & layer = model.layers[il];
        static const bool stage_glu = [] {
            const char * glu = getenv("GGML_HRX_SHEXP_GLU");
            const char * mode = getenv("GGML_HRX_Q8_PREFILL_STAGE");
            return glu && strcmp(glu, "1") == 0 && mode && strcmp(mode, "f16") == 0;
        }();
        // gfx1151, Qwen4 at 4096 tokens: the shared GLU and down projection took 51 ms vs 64 ms with separate staging.
        const bool stage = stage_glu && layer.ffn_down_shexp && n_tokens >= 512 && n_tokens <= 32768 && n_tokens % 128 == 0 &&
            cur->type == GGML_TYPE_F32 && ggml_is_matrix(cur) && ggml_is_contiguous(cur) && cur->ne[0] == 2048 && cur->ne[1] == n_tokens &&
            loras->empty() && !layer.ffn_up_shexp_s && !layer.ffn_gate_shexp_s && !layer.ffn_down_shexp_s &&
            ggml_are_same_shape(layer.ffn_up_shexp, layer.ffn_gate_shexp) && layer.ffn_up_shexp->ne[1] == 512 &&
            layer.ffn_down_shexp->ne[0] == 512 && layer.ffn_down_shexp->ne[1] == 2048 && layer.ffn_up_shexp->type == GGML_TYPE_Q8_0 &&
            layer.ffn_gate_shexp->type == GGML_TYPE_Q8_0 && layer.ffn_down_shexp->type == GGML_TYPE_Q8_0 &&
            qwen4exp_gdn_panel_q8_enabled(layer.ffn_up_shexp) && qwen4exp_gdn_panel_q8_enabled(layer.ffn_gate_shexp) &&
            qwen4exp_gdn_panel_q8_enabled(layer.ffn_down_shexp);
        ggml_tensor * input = stage ? ggml_cast(ctx0, cur, GGML_TYPE_F16) : cur;
        ggml_tensor * up = build_lora_mm(layer.ffn_up_shexp, input, layer.ffn_up_shexp_s);
        cb(up, "ffn_up", il);
        ggml_tensor * gate = build_lora_mm(layer.ffn_gate_shexp, input, layer.ffn_gate_shexp_s);
        cb(gate, "ffn_gate", il);
        shexp_act = ggml_swiglu_split(ctx0, gate, up);
        cb(shexp_act, "ffn_swiglu", il);
        if (stage) {
            // Keep the GLU destination separate from the staged input. The down projection reads it before the next layer.
            shexp_act = ggml_cpy(ctx0, shexp_act, pad_buf(&shexp_buf, 512, n_tokens, "ffn_swiglu-stage"));
        }
        ggml_build_forward_expand(gf, shexp_act);
    }

    // From this layer on, a prefill router may take the split-input matrix-op kernel (GGML_HRX_ROUTER_SPLIT).
    static const char * router_split_min = std::getenv("LLAMA_HRX_ROUTER_SPLIT_MIN_LAYER");
    ggml_tensor * router_logits = nullptr;
    if (router_split_min && il >= std::atoi(router_split_min) && n_tokens > 8 && loras->empty()) {
        router_logits = build_lora_mm(model.layers[il].ffn_gate_inp, cur);
        router_logits->op_params[GGML_MUL_MAT_HRX_ROUTER_SPLIT] = 1;
        cb(router_logits, "ffn_moe_logits", il);
    }

    ggml_tensor * moe_out =
        build_moe_ffn(cur,
            qwen4exp_dec_weight(model, model.layers[il].ffn_gate_inp, n_tokens, loras->empty()),
            model.layers[il].ffn_up_exps,
            model.layers[il].ffn_gate_exps,
            model.layers[il].ffn_down_exps,
            nullptr,
            n_expert, n_expert_used,
            LLM_FFN_SILU, true,
            hparams.expert_weights_scale,
            LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX, il,
            router_logits, model.layers[il].ffn_gate_up_exps,
            model.layers[il].ffn_up_exps_s,
            model.layers[il].ffn_gate_exps_s,
            model.layers[il].ffn_down_exps_s);
    cb(moe_out, "ffn_moe_out", il);

    // shared experts, as in the Qwen3Next reference
    if (model.layers[il].ffn_up_shexp != nullptr) {
        ggml_tensor * ffn_shexp = shexp_act ?
            build_lora_mm(model.layers[il].ffn_down_shexp, shexp_act, model.layers[il].ffn_down_shexp_s) :
            build_ffn(cur,
                model.layers[il].ffn_up_shexp, NULL, model.layers[il].ffn_up_shexp_s,
                model.layers[il].ffn_gate_shexp, NULL, model.layers[il].ffn_gate_shexp_s,
                model.layers[il].ffn_down_shexp, NULL, model.layers[il].ffn_down_shexp_s,
                NULL,
                LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(ffn_shexp, "ffn_shexp", il);

        // shared expert has its own sigmoided gate (ffn_gate_inp_shexp, one value per token)
        ggml_tensor * shared_gate = build_lora_mm(model.layers[il].ffn_gate_inp_shexp, cur);
        cb(shared_gate, "shared_expert_gate", il);

        shared_gate = ggml_sigmoid(ctx0, shared_gate);
        cb(shared_gate, "shared_expert_gate_sigmoid", il);

        ffn_shexp = ggml_mul(ctx0, ffn_shexp, shared_gate);
        cb(ffn_shexp, "ffn_shexp_gated", il);

        cur = ggml_add(ctx0, moe_out, ffn_shexp);
        cb(cur, "ffn_out", il);
    } else {
        cur = moe_out;
    }

    return cur;
}

// PLE n-gram hash embedding: each token gathers ple_n_heads rows of a shared table.
//   mixed_n = (t[p]*m[0]) ^ ... ^ (t[p-n+1]*m[n-1]);  row = mixed_n % vocab[h] + offset[h]
// The hash runs host-side because ggml has no int64 and no xor. EOS resets the window.

class llm_graph_input_ple : public llm_graph_input_i {
public:
    llm_graph_input_ple(const llama_model_qwen4exp & pmodel,
                        const llama_kv_cache_context * mctx) : pmodel(pmodel), mctx(mctx) {}
    virtual ~llm_graph_input_ple() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override {
        mctx = static_cast<const llama_memory_hybrid_idx_context *>(params.mctx)->get_attn();
        ring = qwen4exp_ring(params.prefetch);

        const int64_t n_want = (int64_t) pmodel.hparams.ple_n_heads * params.ubatch.n_tokens;

        // exactly one of the two is built: `rows` when the table is a tensor and the
        // graph does the get_rows, `embd` when set_input gathered it on the host.
        // Dereferencing `rows` unconditionally segfaults on every on-disk decode.
        if (rows) {
            return rows->ne[0] == n_want;      // I32 [n_heads*n_tokens]
        }
        if (embd) {
            return embd->ne[1] == n_want;      // F32 [ple_head_dim, n_heads*n_tokens]
        }
        return false;
    }

    ggml_tensor * rows = nullptr;   // I32 [ple_n_heads * n_tokens]
    ggml_tensor * embd = nullptr;   // F32 [ple_head_dim, ple_n_heads * n_tokens]: the gathered rows, when the table is on disk

    std::vector<float>   embd_buf;
    std::vector<int32_t> rows_global;

    const llama_model_qwen4exp & pmodel;

    // the predecessor tokens live in the attention KV cells (ext.tok)
    const llama_kv_cache_context * mctx;

    // the context's ring of rows gathered ahead (prefetch_begin), nullptr = gather here
    llama_ple_async * ring = nullptr;

    // scratch, reused across set_input() calls
    std::vector<llama_token> prev;
};

// Page-cache advice (the LLAMA_PLE_ASYNC=0 path): the same row indices are computed for a contiguous single-sequence
// prefill and posix_fadvise warms the page cache for them while the previous chunk is still on the GPU. Advice only,
// so a wrong prediction (multiple sequences, an image batch) costs readahead and nothing else.
static void qwen4exp_ple_advise(const llama_model_qwen4exp & pmodel, const llama_token * tokens, int32_t n_tokens) {
    if (!tokens || n_tokens < 4096) {
        return;
    }
    if (!pmodel.ple_disk || !pmodel.ple_disk->page_cached()) {
        return;
    }
    const auto & hp = pmodel.hparams;
    const int64_t n_gram = hp.ple_ngram_size, n_heads = hp.ple_n_heads, per_gram = hp.ple_heads_per_ngram;
    const int64_t eos = hp.ple_eos_token_id;
    if (n_heads <= 0 || n_gram < 2) {
        return;
    }
    std::vector<llama_token> toks(tokens, tokens + n_tokens);
    // The prefetch thread may outlive the context and model. Keep the disk table and the
    // immutable hash parameters alive instead of capturing references into the model.
    auto disk = pmodel.ple_disk;
    const auto multipliers = hp.ple_layer_multipliers;
    const auto vocab_sizes = hp.ple_head_vocab_sizes;
    const auto offsets = hp.ple_head_offsets;
    std::thread([disk = std::move(disk), multipliers, vocab_sizes, offsets,
                 toks = std::move(toks), n_gram, n_heads, per_gram, eos]() {
        const int64_t n = (int64_t) toks.size();
        std::vector<int32_t> idx((size_t) n_heads * n);
        std::vector<int64_t> ctx(n_gram);
        for (int64_t i = 0; i < n; ++i) {
            ctx[0] = toks[i];
            bool cut = false;
            for (int64_t s = 1; s < n_gram; ++s) {
                const int64_t j = i - s;                          // contiguous single-sequence prefill
                const llama_token t = (cut || j < 0) ? LLAMA_TOKEN_NULL : toks[j];
                cut = cut || t < 0 || t == eos;
                ctx[s] = cut ? eos : t;
            }
            for (int64_t g = 2; g <= n_gram; ++g) {
                uint64_t mixed = (uint64_t) ctx[0] * multipliers[0];
                for (int64_t j = 1; j < g; ++j) {
                    mixed ^= (uint64_t) ctx[j] * multipliers[j];
                }
                const int64_t base = (g - 2) * per_gram;
                for (int64_t q = 0; q < per_gram; ++q) {
                    const int64_t h_i = base + q;
                    idx[(size_t) i * n_heads + h_i] = (int32_t) (mixed % vocab_sizes[h_i] + offsets[h_i]);
                }
            }
        }
        disk->prefetch(idx.data(), idx.size());
    }).detach();
}

// Called once per llama_decode with the whole batch: the chunk-boundary stall is the PLE row gather
// (hundreds of thousands of scattered ~90-byte reads with the GPU idle, 100-130 ms per 2048-token ubatch warm, 550+
// cold). The row indices are hashed here from the batch's own tokens and a worker thread gathers them in token order,
// one ubatch ahead, into the context's ring (llama-ple-async.h) while the GPU runs the current ubatch. set_input still
// derives every token's indices from the cache and takes a token's rows from the ring only when the two agree, so the
// bytes are those of the synchronous gather; a token whose predecessors are not in the batch (the first n_gram-1 of a
// continued sequence) or that sits in a batch of several sequences falls back to the synchronous gather.
// LLAMA_PLE_ASYNC=0 restores the page-cache advice thread above.
void llama_model_qwen4exp::prefetch_begin(std::unique_ptr<llama_model_prefetch> & state, const llama_batch & batch, uint32_t n_ubatch) const {
    const auto & pmodel = *this;
    static const bool async_on = [] { const char * e = getenv("LLAMA_PLE_ASYNC"); return e == nullptr || atoi(e) != 0; }();
    if (!async_on) {
        qwen4exp_ple_advise(pmodel, batch.token, batch.n_tokens);
        return;
    }
    const auto & hp = pmodel.hparams;
    const int64_t n_gram = hp.ple_ngram_size, n_heads = hp.ple_n_heads, per_gram = hp.ple_heads_per_ngram;
    const int64_t eos    = hp.ple_eos_token_id;
    const int64_t n      = batch.n_tokens;
    if (n_heads <= 0 || n_gram < 2 || !batch.token || !batch.pos || !batch.seq_id || n < 16 || n_ubatch == 0) {
        return;   // an embd (image) batch, or decode-sized: a few rows are cheaper than a thread
    }
    const ggml_tensor * tab = pmodel.per_layer_tok_embd;
    const bool host = pmodel.ple_disk || (tab && tab->data && tab->buffer && ggml_backend_buffer_is_host(tab->buffer));
    if (!host) {
        return;   // the table lives on a device: the graph gathers it
    }

    // predecessor of each batch token at distance 1: the token of the same sequence at pos - 1, when it is in the
    // batch before it (chained for distance 2.. below); -1 = not in the batch
    std::vector<int32_t> prev(n, -1);
    std::unordered_map<llama_seq_id, std::pair<llama_pos, int32_t>> last;
    for (int64_t i = 0; i < n; ++i) {
        if (batch.n_seq_id[i] != 1) {
            continue;   // a shared token has an ambiguous history: set_input asserts on it anyway
        }
        const llama_seq_id seq = batch.seq_id[i][0];
        auto it = last.find(seq);
        if (it != last.end() && it->second.first + 1 == batch.pos[i]) {
            prev[i] = it->second.second;
        }
        last[seq] = { batch.pos[i], (int32_t) i };
    }

    std::vector<int32_t> idx((size_t) n * n_heads, -1);
    std::vector<int64_t> ctx(n_gram);
    int64_t n_unknown = 0;
    for (int64_t i = 0; i < n; ++i) {
        // same rule as set_input: an EOS in the window resets everything at or before it, a position before the
        // sequence start reads as EOS, a predecessor that is only in the cache is unknown here
        ctx[0] = batch.token[i];
        bool cut = false, unknown = batch.n_seq_id[i] != 1;
        int32_t j = i;
        for (int64_t s = 1; s < n_gram && !unknown; ++s) {
            j = j >= 0 ? prev[j] : -1;
            llama_token t;
            if (cut) {
                t = LLAMA_TOKEN_NULL;
            } else if (j >= 0) {
                t = batch.token[j];
            } else if (batch.pos[i] - s < 0) {
                t = LLAMA_TOKEN_NULL;
            } else {
                unknown = true;
                break;
            }
            cut = cut || t < 0 || t == eos;
            ctx[s] = cut ? eos : t;
        }
        if (unknown) {
            n_unknown++;
            continue;
        }
        for (int64_t g = 2; g <= n_gram; ++g) {
            uint64_t mixed = (uint64_t) ctx[0] * hp.ple_layer_multipliers[0];
            for (int64_t q = 1; q < g; ++q) {
                mixed ^= (uint64_t) ctx[q] * hp.ple_layer_multipliers[q];
            }
            const int64_t base = (g - 2) * per_gram;
            for (int64_t q = 0; q < per_gram; ++q) {
                const int64_t h_i = base + q;
                idx[(size_t) i * n_heads + h_i] = (int32_t) (mixed % hp.ple_head_vocab_sizes[h_i] + hp.ple_head_offsets[h_i]);
            }
        }
    }
    if (n_unknown == n) {
        return;
    }

    if (!state) {
        const llama_model_qwen4exp * pm = this;   // the state belongs to a context, which never outlives its model
        state = std::make_unique<qwen4exp_prefetch>(n_heads, hp.ple_head_dim,
                [pm](const int32_t * rows, size_t n_rows, float * dst) { qwen4exp_ple_gather_sync(*pm, rows, n_rows, dst); });
    }
    llama_ple_async * async = qwen4exp_ring(state.get());
    static const bool stats = getenv("LLAMA_PLE_STATS") != nullptr;
    if (stats) {
        LLAMA_LOG_INFO("ple_async: batch of %" PRId64 " tokens, %" PRId64 " unknown here, window %u\n", n, n_unknown, n_ubatch);
    }
    async->start(std::move(idx), n, (int64_t) n_ubatch);
}

// end of the llama_decode that started the ring: nothing of a batch outlives it (a later cache edit, slot switch or
// rollback changes the predecessors, and a ring that never hits is a silent regression, not a wrong answer)
void llama_model_qwen4exp::prefetch_end(llama_model_prefetch * state) const {
    llama_ple_async * async = qwen4exp_ring(state);
    if (async && async->active()) {
        static const bool stats = getenv("LLAMA_PLE_STATS") != nullptr;
        if (stats) {
            LLAMA_LOG_INFO("ple_async: totals %llu ubatches, %llu tokens from the ring, %llu gathered synchronously, %.1f ms waited\n",
                    (unsigned long long) async->st_ubatches, (unsigned long long) async->st_hits,
                    (unsigned long long) async->st_misses, async->st_wait_ms);
        }
        async->stop();
    }
}

// Host-resident table (memory-mapped or loaded into RAM): dequantize rows idx[0..n_rows) into dst, laid out
// [dim, n_rows], exactly as the CPU get_rows would (same to_float). A table whose rows are not a ggml type (EXL3)
// passes its row decoder and the width of a decoded row.
//
// The GPU idles while this runs (65536 rows for a 4096-token ubatch), so it is split over host threads:
// phase 1 queues every page read at once (memory-mapped table, random rows: one madvise per row instead of
// taking the faults one after another, ~0.2 ms each from NVMe), phase 2 dequantizes. Each row goes through
// the same to_float as before, so the result is identical. LLAMA_PLE_HOST_THREADS=1 is the serial loop.
static void qwen4exp_ple_host_gather(const ggml_tensor * tab, const int32_t * idx, size_t n_rows, float * dst_all,
                                     const llama_ple_disk::row_decoder & decode, int64_t ne_out) {
    GGML_ASSERT(tab && tab->data);
    const size_t  row_size = ggml_row_size(tab->type, tab->ne[0]);
    const int64_t dim      = decode ? ne_out : tab->ne[0];

    const auto * traits = ggml_get_type_traits(tab->type);
    GGML_ASSERT(decode || tab->type == GGML_TYPE_F32 || traits->to_float != nullptr);

    static const int n_thr_cfg = [] {
        const char * e = getenv("LLAMA_PLE_HOST_THREADS");
        const int hw = (int) std::max(1u, std::thread::hardware_concurrency());
        return e ? std::max(1, atoi(e)) : std::min(32, hw);
    }();
    const int n_thr = (int) std::max<size_t>(1, std::min<size_t>((size_t) n_thr_cfg, n_rows / 1024));

    // The first ubatch of a batch pays the whole gather (~120 ms for 32768 rows = 3 MB on Flash-Next, a latency
    // cost, not bandwidth). On a warm page cache the per-row madvise(MADV_WILLNEED) pass is pure syscall overhead, so sample the
    // residency of a few rows with mincore() and skip the advice when the table is warm; a cold table keeps it (that is where
    // the parallel readahead pays, 550+ ms otherwise). LLAMA_PLE_ADVISE=1 always advises (the previous behaviour), 0 never, 2 adaptive.
    static const int advise_mode = [] { const char * e = getenv("LLAMA_PLE_ADVISE"); return e ? atoi(e) : 2; }();
    static const bool stats = getenv("LLAMA_PLE_STATS") != nullptr;
    const int64_t t0 = ggml_time_us();
    bool do_advise = advise_mode != 0;
    int resident = -1;
#if defined(__linux__)   // macOS declares mincore with a char vector: there the table is always advised
    if (advise_mode == 2 && n_rows >= 256) {
        const long page = sysconf(_SC_PAGESIZE);
        if (page > 0) {
            const int n_s = 64;
            resident = 0;
            for (int k = 0; k < n_s; ++k) {
                const size_t r = idx[(size_t) k * n_rows / n_s];
                const uintptr_t a0 = ((uintptr_t) tab->data + r * row_size) & ~((uintptr_t) page - 1);
                unsigned char vec = 0;
                if (mincore((void *) a0, (size_t) page, &vec) == 0 && (vec & 1)) {
                    resident++;
                }
            }
            do_advise = resident < n_s - n_s / 16;   // under ~94% resident: treat the table as cold, keep the readahead
        }
    }
#endif
    auto advise = [&](size_t k0, size_t k1) {
#if defined(__linux__) || defined(__APPLE__)
        const long page = sysconf(_SC_PAGESIZE);
        if (page <= 0) {
            return;
        }
        const uintptr_t base = (uintptr_t) tab->data;
        const uintptr_t mask = ~((uintptr_t) page - 1);
        uintptr_t prev_page = 0;
        for (size_t k = k0; k < k1; ++k) {
            const int32_t   r  = idx[k];
            const uintptr_t a0 = (base + (size_t) r * row_size) & mask;
            const uintptr_t a1 = base + (size_t) r * row_size + row_size;
            if (a0 != prev_page) {
                madvise((void *) a0, a1 - a0, MADV_WILLNEED);
                prev_page = a0;
            }
        }
#else
        GGML_UNUSED(k0); GGML_UNUSED(k1);
#endif
    };
    auto dequant = [&](size_t k0, size_t k1) {
        for (size_t k = k0; k < k1; ++k) {
            const char * src = (const char *) tab->data + (size_t) idx[k] * row_size;
            float *      dst = dst_all + k * (size_t) dim;
            if (decode) {
                decode(idx[k], (const uint8_t *) src, dst);
            } else if (tab->type == GGML_TYPE_F32) {
                memcpy(dst, src, dim * sizeof(float));
            } else {
                traits->to_float(src, dst, dim);
            }
        }
    };
    int64_t t_adv = t0;
    if (n_thr <= 1) {
        if (do_advise) {
            advise(0, n_rows);
        }
        t_adv = ggml_time_us();
        dequant(0, n_rows);
    } else {
        const size_t chunk = (n_rows + n_thr - 1) / n_thr;
        for (int phase = do_advise ? 0 : 1; phase < 2; ++phase) {
            std::vector<std::thread> workers;
            workers.reserve(n_thr - 1);
            for (int t = 1; t < n_thr; ++t) {
                const size_t k0 = std::min(n_rows, (size_t) t * chunk), k1 = std::min(n_rows, k0 + chunk);
                workers.emplace_back([&, k0, k1, phase] { if (phase == 0) { advise(k0, k1); } else { dequant(k0, k1); } });
            }
            if (phase == 0) { advise(0, std::min(n_rows, chunk)); } else { dequant(0, std::min(n_rows, chunk)); }
            for (auto & w : workers) {
                w.join();
            }
            if (phase == 0) {
                t_adv = ggml_time_us();
            }
        }
    }
    if (stats) {
        const int64_t t1 = ggml_time_us();
        LLAMA_LOG_INFO("ple_gather(mmap): %zu rows, resident sample %d/64, advise %s %.1f ms, dequant %.1f ms, %d threads\n",
                n_rows, resident, do_advise ? "on" : "off", (t_adv - t0) / 1000.0, (t1 - t_adv) / 1000.0, n_thr);
    }
}

// the synchronous row gather for whichever host path the table uses; safe to call from the prefetch worker thread
static void qwen4exp_ple_gather_sync(const llama_model_qwen4exp & pmodel, const int32_t * idx, size_t n_rows, float * dst) {
    if (n_rows == 0) {
        return;
    }
    const auto &  hp  = pmodel.hparams;
    const int64_t dim = hp.ple_head_dim;

    // EXL3 n-gram table: the head biases and head offsets, copied for the row decoder on every call, since the
    // prefetch worker and set_input can gather at the same time
    std::vector<ggml_fp16_t>    ple_bias;
    std::vector<int64_t>        ple_offsets;
    llama_ple_disk::row_decoder decode;
    if (pmodel.ple_exl3_bias) {
#ifdef LLAMA_USE_EXL3
        ple_bias.resize(ggml_nelements(pmodel.ple_exl3_bias));
        ggml_backend_tensor_get(pmodel.ple_exl3_bias, ple_bias.data(), 0, ggml_nbytes(pmodel.ple_exl3_bias));
        ple_offsets.assign(hp.ple_head_offsets.begin(), hp.ple_head_offsets.begin() + hp.ple_n_heads);
        decode = [&](int32_t row, const uint8_t * src, float * out) {
            const int64_t h = ggml_exl3_ngram_head(ple_offsets.data(), hp.ple_n_heads, row);
            ggml_exl3_decode_ngram_row((const int16_t *) src, pmodel.ple_exl3_k, ple_bias.data() + h*dim, out);
        };
#else
        GGML_ABORT("EXL3 n-gram rows need a build with GGML_EXL3=ON");
#endif
    }
    if (pmodel.ple_disk) {
        pmodel.ple_disk->gather(idx, n_rows, dst, decode);
        return;
    }
    qwen4exp_ple_host_gather(pmodel.per_layer_tok_embd, idx, n_rows, dst, decode, dim);
}

void llm_graph_input_ple::set_input(const llama_ubatch * ubatch) {
    const auto & hp = pmodel.hparams;

    // an image arrives as an embd batch, so ubatch->token is null, but every position still needs a row for ggml_get_rows
    // stand in the image token id that the reference hashes, or EOS if the file has no such key
    // gemma3n and gemma4 do the same with a hardcoded row 0 of per_layer_token_embd.
    const llama_token img_tok = hp.ple_image_token_id != 0
        ? (llama_token) hp.ple_image_token_id
        : (llama_token) hp.ple_eos_token_id;
    auto tok_of = [&](int64_t k) -> llama_token {
        return ubatch->token ? ubatch->token[k] : img_tok;
    };

    const int64_t n_tokens = ubatch->n_tokens;
    const int64_t n_gram   = hp.ple_ngram_size;
    const int64_t n_heads  = hp.ple_n_heads;
    const int64_t per_gram = hp.ple_heads_per_ngram;
    const int64_t eos      = hp.ple_eos_token_id;
    const int64_t n_prev   = n_gram - 1;

    std::vector<int32_t> idx(n_heads * n_tokens);

    GGML_ASSERT(mctx != nullptr);

    for (int64_t i = 0; i < n_tokens; ++i) {
        // the preceding tokens would be ambiguous, see get_prev_tokens()
        GGML_ASSERT(ubatch->n_seq_id[i] == 1 && "PLE n-gram embeddings do not support tokens shared by multiple sequences");
    }

    // predecessors come from the KV cells (ext.tok); apply_ubatch() already stored this ubatch, so its own tokens count too
    mctx->get_prev_tokens(*ubatch, n_prev, prev);

    for (int64_t i = 0; i < n_tokens; ++i) {
        // an EOS in the window resets everything at or before it
        // a missing predecessor (before the sequence start, or no cached cell) reads as EOS
        // the EOS of the token itself does not cut its own context, as in the reference
        std::vector<int64_t> ctx(n_gram);
        ctx[0] = tok_of(i);
        bool cut = false;
        for (int64_t s = 1; s < n_gram; ++s) {
            // predecessor s positions back; prev[] is oldest-first, missing entries are LLAMA_TOKEN_NULL
            const llama_token t = cut ? LLAMA_TOKEN_NULL : prev[i*n_prev + (n_prev - s)];
            cut = cut || t < 0 || t == eos;
            ctx[s] = cut ? eos : t;
        }

        for (int64_t n = 2; n <= n_gram; ++n) {
            uint64_t mixed = (uint64_t) ctx[0] * hp.ple_layer_multipliers[0];
            for (int64_t j = 1; j < n; ++j) {
                mixed ^= (uint64_t) ctx[j] * hp.ple_layer_multipliers[j];
            }
            const int64_t base = (n - 2) * per_gram;
            for (int64_t g = 0; g < per_gram; ++g) {
                const int64_t h_i = base + g;
                idx[i * n_heads + h_i] =
                    (int32_t) (mixed % hp.ple_head_vocab_sizes[h_i] + hp.ple_head_offsets[h_i]);
            }
        }
    }

    if (embd != nullptr) {
        // host-gathered table (memory-mapped / in RAM, or the on-disk reader): the rows arrive as an F32 input.
        // idx is exactly what the gathers want: one global row per (token, head), token-major, with
        // ple_head_offsets folded in by the loop above.
        GGML_ASSERT(rows == nullptr);
        const int64_t dim = hp.ple_head_dim;
        if (!pmodel.ple_disk) {
            const ggml_tensor * tab = pmodel.per_layer_tok_embd;
            GGML_ASSERT(tab && tab->data && (pmodel.ple_exl3_bias ? tab->type == GGML_TYPE_I16 : tab->ne[0] == dim));
        }
        embd_buf.resize(idx.size() * (size_t) dim);

        // the rows of this ubatch were gathered ahead of time on the context's worker thread (prefetch_begin);
        // a token's rows are taken from the ring only when its indices match the ones just computed from the cache,
        // everything else is gathered here as before.
        static const bool stats = getenv("LLAMA_PLE_STATS") != nullptr;
        static const bool check = getenv("LLAMA_PLE_ASYNC_CHECK") != nullptr && atoi(getenv("LLAMA_PLE_ASYNC_CHECK")) != 0;
        llama_ple_async * async = ring;
        if (async && async->active()) {
            const int64_t t0 = ggml_time_us();
            std::vector<uint8_t> miss;
            const int64_t hits = async->consume(idx.data(), n_tokens, embd_buf.data(), miss);
            const int64_t t1 = ggml_time_us();
            if (hits < n_tokens) {
                std::vector<int32_t> idx_m;
                std::vector<int64_t> tok_m;
                idx_m.reserve((size_t) (n_tokens - hits) * n_heads);
                for (int64_t i = 0; i < n_tokens; ++i) {
                    if (miss[(size_t) i]) {
                        tok_m.push_back(i);
                        idx_m.insert(idx_m.end(), idx.begin() + i * n_heads, idx.begin() + (i + 1) * n_heads);
                    }
                }
                std::vector<float> tmp(idx_m.size() * (size_t) dim);
                qwen4exp_ple_gather_sync(pmodel, idx_m.data(), idx_m.size(), tmp.data());
                for (size_t k = 0; k < tok_m.size(); ++k) {
                    memcpy(embd_buf.data() + (size_t) tok_m[k] * n_heads * dim, tmp.data() + k * (size_t) n_heads * dim,
                           (size_t) n_heads * dim * sizeof(float));
                }
            }
            const int64_t t2 = ggml_time_us();
            if (stats) {
                LLAMA_LOG_INFO("ple_async: ubatch %" PRId64 " tokens, %" PRId64 " from the ring, %" PRId64 " gathered now | wait %.1f ms, fallback %.1f ms\n",
                        n_tokens, hits, n_tokens - hits, (t1 - t0) / 1000.0, (t2 - t1) / 1000.0);
            }
            if (check) {
                // LLAMA_PLE_ASYNC_CHECK=1: gather the whole ubatch synchronously as well and compare the bytes
                std::vector<float> ref(embd_buf.size());
                qwen4exp_ple_gather_sync(pmodel, idx.data(), idx.size(), ref.data());
                const bool same = memcmp(ref.data(), embd_buf.data(), ref.size() * sizeof(float)) == 0;
                LLAMA_LOG_INFO("ple_async check: ubatch %" PRId64 " tokens, %" PRId64 " from the ring: bytes %s the synchronous gather\n",
                        n_tokens, hits, same ? "IDENTICAL to" : "DIFFER from");
                GGML_ASSERT(same && "ple_async: ring rows differ from the synchronous gather");
            }
        } else {
            qwen4exp_ple_gather_sync(pmodel, idx.data(), idx.size(), embd_buf.data());
        }
        ggml_backend_tensor_set(embd, embd_buf.data(), 0, embd_buf.size() * sizeof(float));
        return;
    }

#if defined(__linux__) || defined(__APPLE__)
    // The table is memory-mapped and the gathered rows are effectively random, so every row is a
    // page fault the CPU get_rows would otherwise take one after another (~0.2 ms each from NVMe).
    // Ask the kernel to read all of them in parallel now; the gather then finds them (or the I/O in
    // flight) in the page cache.
    if (const ggml_tensor * tab = pmodel.per_layer_tok_embd; tab && tab->data) {
        const long page = sysconf(_SC_PAGESIZE);
        if (page > 0) {
            const uintptr_t base     = (uintptr_t) tab->data;
            const size_t    row_size = ggml_row_size(tab->type, tab->ne[0]);
            const uintptr_t mask     = ~((uintptr_t) page - 1);
            uintptr_t prev_page = 0;
            for (const int32_t r : idx) {
                const uintptr_t a0 = (base + (size_t) r * row_size) & mask;
                const uintptr_t a1 = base + (size_t) r * row_size + row_size;
                if (a0 != prev_page) {
                    madvise((void *) a0, a1 - a0, MADV_WILLNEED);
                    prev_page = a0;
                }
            }
        }
    }
#endif

    ggml_backend_tensor_set(rows, idx.data(), 0, idx.size()*ggml_element_size(rows));
}

// Read a conv history out of its own recurrent row and write the new tail back.
// The shared build_conv_state cannot do this: qwen4exp has two such rows per layer.
ggml_tensor * llama_model_qwen4exp::graph::build_conv_state_at(
        llm_graph_input_rs * inp,
        ggml_tensor *        conv_states_all,
        ggml_tensor *        x,
        int64_t              state_cols,
        int64_t              channels,
        int                  il) {
    const int64_t n_seqs    = ubatch.n_seqs;
    const int64_t row_total = conv_states_all->ne[0];

    // the row is exactly this convolution's state, so the gather is reused as a whole
    GGML_ASSERT(state_cols * channels == row_total);

    auto it = rs_rows.find(conv_states_all);
    if (it == rs_rows.end()) {
        it = rs_rows.emplace(conv_states_all, build_rs(inp, conv_states_all, row_total, n_seqs, nullptr, inp->s_copy_main_identity)).first;
    }
    ggml_tensor * rows = it->second;

    ggml_tensor * state = ggml_reshape_3d(ctx0, rows, state_cols, channels, n_seqs);
    cb(state, "conv_state_at", il);
    if (qwen4exp_gdn_panel_prefill(x)) {
        ggml_build_forward_expand(gf, state);
    }

    ggml_tensor * conv_input = ggml_concat(ctx0, state, ggml_transpose(ctx0, x), 0);

    build_conv_state_store(inp, conv_states_all, conv_input, state_cols, 0);

    return conv_input;
}

ggml_tensor * llama_model_qwen4exp::graph::build_inp_ple(
        const llama_memory_hybrid_idx_context * mctx_hyb) {
    const int64_t n_heads = hparams.ple_n_heads;

    // the attention cells see every ubatch regardless of the layer types
    auto ple_inp = std::make_unique<llm_graph_input_ple>(
            static_cast<const llama_model_qwen4exp &>(model), mctx_hyb->get_attn());
    ple_inp->ring = qwen4exp_ring(prefetch);

    const auto & qmodel = static_cast<const llama_model_qwen4exp &>(model);
    ggml_tensor * rows = nullptr;
    ggml_tensor * emb  = nullptr;

    // A host-resident table (memory-mapped or loaded into RAM) is gathered on the host too: a
    // get_rows node on the CPU backend would cut the graph into three splits (GPU, CPU, GPU) with
    // an extra graph launch and a device sync per ubatch. Only a table that lives on a device is
    // gathered by the graph.
    const bool host_gather = qmodel.ple_disk || qmodel.ple_exl3_bias ||
        (model.per_layer_tok_embd && model.per_layer_tok_embd->buffer && ggml_backend_buffer_is_host(model.per_layer_tok_embd->buffer));

    if (host_gather) {
        // the gather happens in set_input and arrives as an F32 input,
        // token-major, which reshapes to what the per-head gathers + concat produce
        ple_inp->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.ple_head_dim, n_heads * n_tokens);
        ggml_set_input(ple_inp->embd);
        emb = ple_inp->embd;
    } else {
        ple_inp->rows = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_heads * n_tokens);
        ggml_set_input(ple_inp->rows);
        rows = ple_inp->rows;
    }
    res->add_input(std::move(ple_inp));

    if (rows != nullptr) {
        // gather then flatten the heads: get_rows lays the head dimension out slowest, as the reference does
        emb = ggml_get_rows(ctx0, model.per_layer_tok_embd, rows);
    }
    if (model.per_layer_tok_embd_s) {
        emb = ggml_scale(ctx0, emb, model.per_layer_tok_embd_scale);
    }
    emb = ggml_reshape_2d(ctx0, emb, hparams.ple_head_dim * n_heads, n_tokens);
    cb(emb, "ple_embd", -1);

    return emb;
}

ggml_tensor * llama_model_qwen4exp::graph::build_ple(
        llm_graph_input_rs * inp,
        ggml_tensor *        emb,
        ggml_tensor *        hidden,
        int                  il) {
    const int64_t hc      = hparams.dsv4_hc_mult;
    const int64_t hc_dim  = hc * n_embd;

    ggml_tensor * key   = build_lora_mm(model.layers[il].ple_key,   emb);
    ggml_tensor * value = build_lora_mm(model.layers[il].ple_value, emb);

    // both norms group over one hc stream, with a [n_embd, hc] weight
    auto grouped_norm = [&](ggml_tensor * x, ggml_tensor * w) {
        // gamma viewed per stream so that rms_norm and mul are adjacent nodes (fusable)
        ggml_tensor * w_hc = ggml_reshape_2d(ctx0, w, n_embd, hc);
        ggml_build_forward_expand(gf, w_hc);
        ggml_tensor * t = ggml_reshape_3d(ctx0, x, n_embd, hc, n_tokens);
        t = ggml_rms_norm(ctx0, t, hparams.f_norm_rms_eps);
        t = ggml_mul(ctx0, t, w_hc);
        return t;
    };

    key = grouped_norm(key, model.layers[il].ple_norm_key);
    ggml_tensor * query = grouped_norm(hidden, model.layers[il].ple_norm_query);

    // per-stream dot product, then a signed square root before the sigmoid
    ggml_tensor * s = ggml_sum_rows(ctx0, ggml_mul(ctx0, key, query));
    s = ggml_scale(ctx0, s, 1.0f / sqrtf((float) n_embd));

    ggml_tensor * mag  = ggml_sqrt(ctx0, ggml_clamp(ctx0, ggml_abs(ctx0, s), 1e-6f, INFINITY));
    ggml_tensor * gate = ggml_sigmoid(ctx0, ggml_mul(ctx0, ggml_sgn(ctx0, s), mag));
    cb(gate, "ple_gate", il);

    // [n_embd, 1, T] value broadcast across the hc streams, scaled by the gate
    ggml_tensor * v3 = ggml_reshape_3d(ctx0, value, n_embd, 1, n_tokens);
    v3 = ggml_repeat_4d(ctx0, v3, n_embd, hc, n_tokens, 1);

    ggml_tensor * gated = ggml_mul(ctx0, v3, gate);
    cb(gated, "ple_gated_value", il);

    ggml_tensor * normalized = grouped_norm(
            ggml_reshape_2d(ctx0, gated, hc_dim, n_tokens),
            model.layers[il].ple_norm_conv);
    normalized = ggml_reshape_2d(ctx0, normalized, hc_dim, n_tokens);

    // depthwise causal conv, dilated by the n-gram size, as a sum of shifted copies
    // ggml_conv_1d_dw is documented as unreliable:
    //   out[c, t] = sum_k w[k, c] * x[c, t - (K-1-k)*dilation]
    // The history of the earlier ubatches is prepended, so a chunked prefill matches a single-shot one.
    const int64_t kern = hparams.ple_conv_kernel;
    const int64_t dil  = hparams.ple_ngram_size;
    const int64_t hist = (kern - 1) * dil;

    // the conv history is per sequence, so the input carries the sequence axis too
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    // [hist + n_seq_tokens, hc_dim, n_seqs], tokens on ne[0]
    ggml_tensor * padded = build_conv_state_at(inp, inp->mctx->get_p_l(il),
            ggml_reshape_3d(ctx0, normalized, hc_dim, n_seq_tokens, n_seqs),
            hist, hc_dim, il);

    ggml_tensor * conv_out = nullptr;
    ggml_tensor * conv_w32 = static_cast<const llama_model_qwen4exp &>(model).ple_conv_f32(model.layers[il].ple_conv1d);
    for (int64_t k = 0; k < kern; ++k) {
        // tap k reads (kern-1-k)*dilation positions back
        const int64_t start = hist - (kern - 1 - k) * dil;

        ggml_tensor * shifted = ggml_cont(ctx0,
                ggml_transpose(ctx0,
                        ggml_view_3d(ctx0, padded, n_seq_tokens, hc_dim, n_seqs,
                                padded->nb[1], padded->nb[2],
                                ggml_row_size(padded->type, start))));

        ggml_tensor * wk;
        if (conv_w32 != nullptr) {
            // row k of the [hc_dim, kern] twin is column k of the [kern, hc_dim] weight
            wk = ggml_view_2d(ctx0, conv_w32, hc_dim, 1, hc_dim * sizeof(float), k * hc_dim * sizeof(float));
            wk = ggml_reshape_1d(ctx0, wk, hc_dim);
        } else {
            wk = ggml_cont(ctx0,
                    ggml_view_2d(ctx0, model.layers[il].ple_conv1d, 1, hc_dim,
                            model.layers[il].ple_conv1d->nb[1],
                            k * model.layers[il].ple_conv1d->nb[0]));
            wk = ggml_reshape_1d(ctx0, wk, hc_dim);
            if (wk->type != GGML_TYPE_F32) {
                wk = ggml_cast(ctx0, wk, GGML_TYPE_F32);
            }
        }

        ggml_tensor * term = ggml_mul(ctx0, shifted, wk);
        conv_out = conv_out ? ggml_add(ctx0, conv_out, term) : term;
    }

    conv_out = ggml_silu(ctx0, conv_out);
    conv_out = ggml_reshape_3d(ctx0, ggml_cont(ctx0, conv_out), n_embd, hc, n_tokens);
    cb(conv_out, "ple_conv_out", il);

    return ggml_add(ctx0, hidden, ggml_add(ctx0, gated, conv_out));
}
