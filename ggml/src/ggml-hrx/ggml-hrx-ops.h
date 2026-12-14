#pragma once

#include "ggml-hrx-common.h"

// supports_X must return true only for nodes that op_X can run. op_X returns false on failure.
// ops/binary.cpp is the reference for this pattern.

bool ggml_hrx_supports_binary(const ggml_hrx_device_context * dev, const ggml_tensor * op); // ADD SUB MUL DIV
bool ggml_hrx_op_binary(ggml_backend_hrx_context * ctx, const ggml_tensor * node);

bool ggml_hrx_supports_unary(const ggml_hrx_device_context * dev, const ggml_tensor * op); // UNARY SQR SQRT LOG CLAMP FILL REPEAT, strided SCALE
bool ggml_hrx_op_unary(ggml_backend_hrx_context * ctx, const ggml_tensor * node);
bool ggml_hrx_supports_arange(const ggml_hrx_device_context * dev, const ggml_tensor * op);
bool ggml_hrx_op_arange(ggml_backend_hrx_context * ctx, const ggml_tensor * node);

// Drops the size-1 dims of ne and merges each dim pair that is contiguous in all n_t tensors. Tensor t has the shape
// tne[t] (in each dim ne or 1, or a divisor of ne for a repeat) and the element strides ts[t] (0 for a size-1 dim).
// Unused dims get ne 1 and stride 0. Returns the number of dims that are left, at least 1.
int ggml_hrx_collapse_dims(int64_t ne[GGML_MAX_DIMS], int n_t, int64_t (*tne)[GGML_MAX_DIMS], int64_t (*ts)[GGML_MAX_DIMS]);

bool ggml_hrx_supports_scale(const ggml_hrx_device_context * dev, const ggml_tensor * op);
bool ggml_hrx_op_scale(ggml_backend_hrx_context * ctx, const ggml_tensor * node);
bool ggml_hrx_supports_glu(const ggml_hrx_device_context * dev, const ggml_tensor * op);
bool ggml_hrx_op_glu(ggml_backend_hrx_context * ctx, const ggml_tensor * node);
// SIGMOID of the strided QKV gate view and the following MUL with the attention output, as one dispatch.
int  ggml_hrx_fuse_attn_gate_sigmoid_mul(ggml_backend_hrx_context * ctx, const ggml_cgraph * cgraph, int i, std::vector<int> * absorbed);
// The same gate with the preceding FLASH_ATTN_EXT split reduce: the reduce epilogue writes the MUL output.
int  ggml_hrx_fuse_attn_gate_fa_reduce(ggml_backend_hrx_context * ctx, const ggml_cgraph * cgraph, int i, std::vector<int> * absorbed);

bool ggml_hrx_supports_cpy(const ggml_hrx_device_context * dev, const ggml_tensor * op); // CPY DUP CONT
bool ggml_hrx_op_cpy(ggml_backend_hrx_context * ctx, const ggml_tensor * node);
bool ggml_hrx_supports_concat(const ggml_hrx_device_context * dev, const ggml_tensor * op);
bool ggml_hrx_op_concat(ggml_backend_hrx_context * ctx, const ggml_tensor * node);
// A CONCAT that the tiled kernel runs: along dim 0, b is a long transposed matrix. Auto-fusion leaves it alone.
bool ggml_hrx_concat_is_transposed(const ggml_tensor * op);
bool ggml_hrx_supports_pad(const ggml_hrx_device_context * dev, const ggml_tensor * op);
bool ggml_hrx_op_pad(ggml_backend_hrx_context * ctx, const ggml_tensor * node);

bool ggml_hrx_supports_get_rows(const ggml_hrx_device_context * dev, const ggml_tensor * op);
bool ggml_hrx_op_get_rows(ggml_backend_hrx_context * ctx, const ggml_tensor * node);
bool ggml_hrx_supports_set_rows(const ggml_hrx_device_context * dev, const ggml_tensor * op);
bool ggml_hrx_op_set_rows(ggml_backend_hrx_context * ctx, const ggml_tensor * node);

bool ggml_hrx_supports_rms_norm(const ggml_hrx_device_context * dev, const ggml_tensor * op); // RMS_NORM L2_NORM
bool ggml_hrx_op_rms_norm(ggml_backend_hrx_context * ctx, const ggml_tensor * node);
// CONCAT rows + RMS_NORM + SOFT_MAX(MUL_MAT) weights + MUL_MAT: a softmax-weighted mix of RMS-normalized rows
int  ggml_hrx_fuse_rms_norm_mix(ggml_backend_hrx_context * ctx, const ggml_cgraph * cgraph, int i, std::vector<int> * absorbed);

bool ggml_hrx_supports_rope(const ggml_hrx_device_context * dev, const ggml_tensor * op);
bool ggml_hrx_op_rope(ggml_backend_hrx_context * ctx, const ggml_tensor * node);

bool ggml_hrx_supports_soft_max(const ggml_hrx_device_context * dev, const ggml_tensor * op);
bool ggml_hrx_op_soft_max(ggml_backend_hrx_context * ctx, const ggml_tensor * node);

bool ggml_hrx_supports_sum_rows(const ggml_hrx_device_context * dev, const ggml_tensor * op);
bool ggml_hrx_op_sum_rows(ggml_backend_hrx_context * ctx, const ggml_tensor * node);

bool ggml_hrx_supports_argsort(const ggml_hrx_device_context * dev, const ggml_tensor * op);
bool ggml_hrx_op_argsort(ggml_backend_hrx_context * ctx, const ggml_tensor * node);
bool ggml_hrx_supports_qsa_visibility(const ggml_hrx_device_context * dev, const ggml_tensor * op);
bool ggml_hrx_op_qsa_visibility(ggml_backend_hrx_context * ctx, const ggml_tensor * node);
ggml_tensor * ggml_hrx_qsa_visibility(ggml_context * ctx, int32_t begin, int64_t cells, int64_t queries, bool bias);
bool ggml_hrx_supports_qsa_rank_bitmap(const ggml_hrx_device_context * dev, const ggml_tensor * op);
bool ggml_hrx_op_qsa_rank_bitmap(ggml_backend_hrx_context * ctx, const ggml_tensor * node);
ggml_tensor * ggml_hrx_qsa_rank_bitmap(ggml_context * ctx, ggml_tensor * score, ggml_tensor * map, ggml_tensor * mask, bool visible);

bool ggml_hrx_supports_top_k(const ggml_hrx_device_context * dev, const ggml_tensor * op);
bool ggml_hrx_op_top_k(ggml_backend_hrx_context * ctx, const ggml_tensor * node);

bool ggml_hrx_supports_argmax(const ggml_hrx_device_context * dev, const ggml_tensor * op);
bool ggml_hrx_op_argmax(ggml_backend_hrx_context * ctx, const ggml_tensor * node);
bool ggml_hrx_supports_cumsum(const ggml_hrx_device_context * dev, const ggml_tensor * op);
bool ggml_hrx_op_cumsum(ggml_backend_hrx_context * ctx, const ggml_tensor * node);
bool ggml_hrx_supports_sum(const ggml_hrx_device_context * dev, const ggml_tensor * op);
bool ggml_hrx_op_sum(ggml_backend_hrx_context * ctx, const ggml_tensor * node);

// ops/dsv4-hc.cpp: DSV4_HC_PRE, DSV4_HC_POST and DSV4_HC_COMB with 4 streams.
bool ggml_hrx_supports_dsv4_hc(const ggml_hrx_device_context * dev, const ggml_tensor * op);
bool ggml_hrx_op_dsv4_hc(ggml_backend_hrx_context * ctx, const ggml_tensor * node);
void ggml_hrx_dsv4_hc_post_norm_alloc_deps(ggml_cgraph * g, ggml_backend_graph_optimize_params * params);
// SCALE + SIGMOID + SCALE of the post weights, absorbed into DSV4_HC_POST.
int  ggml_hrx_fuse_dsv4_hc_post_gate(ggml_backend_hrx_context * ctx, const ggml_cgraph * cgraph, int i, std::vector<int> * absorbed);
// DSV4_HC_POST + RMS_NORM + MUL with gamma as one dispatch (the weight chain too if there is one).
int  ggml_hrx_fuse_dsv4_hc_expert8(ggml_backend_hrx_context * ctx, const ggml_cgraph * cgraph, int i, std::vector<int> * absorbed);
int  ggml_hrx_fuse_dsv4_hc_deferred(ggml_backend_hrx_context * ctx, const ggml_cgraph * g, int i, std::vector<int> * absorbed);
int  ggml_hrx_fuse_dsv4_hc_deferred_census(ggml_backend_hrx_context * ctx, const ggml_cgraph * g, int i, std::vector<int> * absorbed);
int  ggml_hrx_fuse_dsv4_hc_post_norm(ggml_backend_hrx_context * ctx, const ggml_cgraph * cgraph, int i, std::vector<int> * absorbed);
// Quantized HC down matvec with SCALE and SILU in the split reduce. Up and PRE stay normal nodes.
int  ggml_hrx_fuse_dsv4_hc_q4_down_silu(ggml_backend_hrx_context * ctx, const ggml_cgraph * cgraph, int i, std::vector<int> * absorbed);
// The decode hc mix (at most 8 tokens): MUL_MAT inject + MUL_MAT down + SCALE + SILU + MUL_MAT up + DSV4_HC_PRE as two dispatches.
int  ggml_hrx_fuse_dsv4_hc_mix(ggml_backend_hrx_context * ctx, const ggml_cgraph * cgraph, int i, std::vector<int> * absorbed);
int  ggml_hrx_fuse_dsv4_hc_q8_decode_up(ggml_backend_hrx_context * ctx, const ggml_cgraph * cgraph, int i, std::vector<int> * absorbed);
void ggml_hrx_hc_q8_decode_up_alloc_deps(const ggml_hrx_device_context * dev, ggml_cgraph * g, ggml_backend_graph_optimize_params * params);
int  ggml_hrx_fuse_dsv4_hc_q8_up(ggml_backend_hrx_context * ctx, const ggml_cgraph * cgraph, int i, std::vector<int> * absorbed);
bool ggml_hrx_hc_q8_up_mat_ok(const ggml_hrx_device_context * dev, const ggml_tensor * node);
// Lanes of ggml_mul_mat_vec_f for each row, from K (the sums of a row depend on it).
int64_t ggml_hrx_mul_mat_vec_f_lanes(int64_t k);

bool ggml_hrx_supports_ssm_conv(const ggml_hrx_device_context * dev, const ggml_tensor * op);
bool ggml_hrx_op_ssm_conv(ggml_backend_hrx_context * ctx, const ggml_tensor * node);
bool ggml_hrx_supports_gated_delta_net(const ggml_hrx_device_context * dev, const ggml_tensor * op);
bool ggml_hrx_op_gated_delta_net(ggml_backend_hrx_context * ctx, const ggml_tensor * node);
// GATED_DELTA_NET and the CPY of its state slots into the recurrent cache: the kernel writes the cache.
int  ggml_hrx_fuse_gated_delta_net_cache(ggml_backend_hrx_context * ctx, const ggml_cgraph * cgraph, int i, std::vector<int> * absorbed);
// Qwen4 decode PLE dilated conv: CONCAT, transposed tap copies, F32 twin weights, ADD/SILU and the two residual ADDs.
int  ggml_hrx_fuse_ple_conv_dilated(ggml_backend_hrx_context * ctx, const ggml_cgraph * cgraph, int i, std::vector<int> * absorbed);
// SSM_CONV of CONCAT(past, transposed cur), optionally with SCALE(ADD(cur, .)): the CONCAT writes only the columns of
// x that are read later, the SSM_CONV reads cur instead of x.
int  ggml_hrx_fuse_ssm_conv_tail(ggml_backend_hrx_context * ctx, const ggml_cgraph * cgraph, int i, std::vector<int> * absorbed);
int  ggml_hrx_fuse_ssm_conv_concat(ggml_backend_hrx_context * ctx, const ggml_cgraph * cgraph, int i, std::vector<int> * absorbed);
// SSM_CONV and SILU of a gated delta net layer with up to 16 tokens, with the CONCAT of the past, the store of the conv state and
// the GET_ROWS of the past: one kernel.
int  ggml_hrx_fuse_gdn_conv(ggml_backend_hrx_context * ctx, const ggml_cgraph * cgraph, int i, std::vector<int> * absorbed);
int  ggml_hrx_fuse_gdn_conv_panel(ggml_backend_hrx_context * ctx, const ggml_cgraph * cgraph, int i, std::vector<int> * absorbed);
bool ggml_hrx_gdn_panel_mul_mat_ok(const ggml_hrx_device_context * dev, const ggml_tensor * node);
ggml_hrx_kernel * ggml_hrx_gdn_panel_mul_mat_kernel(ggml_backend_hrx_context * ctx, ggml_type type, int64_t n, bool x16, bool scan);
bool ggml_hrx_gdn_panel_mul_mat(ggml_backend_hrx_context * ctx, ggml_hrx_kernel * kernel, const ggml_tensor * node,
                              const ggml_tensor * taps, const ggml_tensor * edges, const ggml_tensor * dst);

bool ggml_hrx_supports_mul_mat(const ggml_hrx_device_context * dev, const ggml_tensor * op);
bool ggml_hrx_op_mul_mat(ggml_backend_hrx_context * ctx, const ggml_tensor * node);
// K split of a quantized matvec with few columns. False when the node does not take ggml_mul_mat_vec_xs.
bool ggml_hrx_mul_mat_vec_split_plan(const ggml_hrx_device_context * dev, const ggml_tensor * node,
                                     int64_t * chunk, int64_t * n_split);
// Same split dispatches, with F32 scale and SILU in the reduce writing dst.
bool ggml_hrx_mul_mat_vec_split_silu(ggml_backend_hrx_context * ctx, const ggml_tensor * node, const ggml_tensor * dst,
                                     int64_t chunk, int64_t n_split, const int64_t ds[GGML_MAX_DIMS], int64_t scale_bits);
int  ggml_hrx_fuse_mul_mat_hc_q8_pair(ggml_backend_hrx_context * ctx, const ggml_cgraph * cgraph, int i, std::vector<int> * absorbed);
int  ggml_hrx_fuse_qsa_norm_rotate(ggml_backend_hrx_context * ctx, const ggml_cgraph * cgraph, int i, std::vector<int> * absorbed);
int  ggml_hrx_fuse_qsa_v_append(ggml_backend_hrx_context * ctx, const ggml_cgraph * cgraph, int i, std::vector<int> * absorbed);
void ggml_hrx_qsa_expand_alloc_deps(const ggml_hrx_device_context * dev, ggml_cgraph * g, ggml_backend_graph_optimize_params * params);
int  ggml_hrx_fuse_qsa_expand_scores(ggml_backend_hrx_context * ctx, const ggml_cgraph * cgraph, int i, std::vector<int> * absorbed);
int  ggml_hrx_fuse_qsa_index_score(ggml_backend_hrx_context * ctx, const ggml_cgraph * cgraph, int i, std::vector<int> * absorbed);
int  ggml_hrx_fuse_mul_mat_q8_pair32(ggml_backend_hrx_context * ctx, const ggml_cgraph * cgraph, int i, std::vector<int> * absorbed);
int  ggml_hrx_fuse_shexp_glu(ggml_backend_hrx_context * ctx, const ggml_cgraph * cgraph, int i, std::vector<int> * absorbed);
int  ggml_hrx_fuse_mul_mat_vec_group(ggml_backend_hrx_context * ctx, const ggml_cgraph * cgraph, int i, std::vector<int> * absorbed);
// graph_optimize: moves the MUL_MATs that ggml_hrx_fuse_mul_mat_vec_group can run together next to each other.
void ggml_hrx_mul_mat_group_order(const ggml_hrx_device_context * dev, ggml_cgraph * cgraph);
void ggml_hrx_flash_attn_alloc_deps(ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params);
bool ggml_hrx_supports_mul_mat_id(const ggml_hrx_device_context * dev, const ggml_tensor * op);
bool ggml_hrx_op_mul_mat_id(ggml_backend_hrx_context * ctx, const ggml_tensor * node);
// ops/moe-router.cpp: SOFT_MAX, descending ARGSORT with its top-k view, GET_ROWS, SUM_ROWS, CLAMP and DIV of the MoE router as one dispatch.
int  ggml_hrx_fuse_moe_router(ggml_backend_hrx_context * ctx, const ggml_cgraph * cgraph, int i, std::vector<int> * absorbed);
// ops/mul-mat-id.cpp: merged gate/up MUL_MAT_ID, expert scale, SITU activation and down MUL_MAT_ID.
int  ggml_hrx_fuse_moe_glu(ggml_backend_hrx_context * ctx, const ggml_cgraph * cgraph, int i, std::vector<int> * absorbed);

// ops/npu.cpp: a part of large Q8_0 MUL_MATs runs as an int8 GEMM on an XDNA NPU in the same device group.
// The NPU result reaches the node output before the first dispatch that uses it.
struct ggml_hrx_npu * ggml_hrx_npu_create(ggml_hrx_device_context * dev, hrx_device_t npu_device);
void ggml_hrx_npu_free(struct ggml_hrx_npu * npu);
// Drops the NPU weights derived from tensors in this buffer. Call it before the buffer is freed.
void ggml_hrx_npu_forget(struct ggml_hrx_npu * npu, hrx_buffer_t buffer);
// graph_optimize: moves the MUL_MATs that can overlap with later nodes on the NPU next to their inputs.
void ggml_hrx_npu_graph_order(const ggml_hrx_device_context * dev, ggml_cgraph * cgraph);
// Plans the NPU work of cgraph. Returns true if a node uses the NPU.
bool ggml_hrx_npu_plan(ggml_backend_hrx_context * ctx, const ggml_cgraph * cgraph);
// Runs node i if the plan gives it to the NPU. Returns false if the node is not planned for the NPU.
bool ggml_hrx_npu_run(ggml_backend_hrx_context * ctx, int i, bool * ok);
// Before a dispatch with these bindings: completes the NPU results that they overlap.
bool ggml_hrx_npu_gate(ggml_backend_hrx_context * ctx, const ggml_cgraph * graph, int i, bool * ok);
bool ggml_hrx_npu_sync(ggml_backend_hrx_context * ctx, const std::vector<hrx_buffer_ref_t> & refs);
// Completes all NPU results in flight.
bool ggml_hrx_npu_finish(ggml_backend_hrx_context * ctx);
void ggml_hrx_npu_state_free(struct ggml_hrx_npu_state * st);
// While a graph is recorded: the NPU work goes into a list of HRX graphs and NPU actions. Launch it before the last graph.
void                         ggml_hrx_npu_record_begin(ggml_backend_hrx_context * ctx);
struct ggml_hrx_npu_replay * ggml_hrx_npu_record_end(ggml_backend_hrx_context * ctx);
bool                         ggml_hrx_npu_replay_launch(ggml_backend_hrx_context * ctx, struct ggml_hrx_npu_replay * r);
void                         ggml_hrx_npu_replay_free(struct ggml_hrx_npu_replay * r);

bool ggml_hrx_supports_flash_attn_ext(const ggml_hrx_device_context * dev, const ggml_tensor * op);
bool ggml_hrx_op_flash_attn_ext(ggml_backend_hrx_context * ctx, const ggml_tensor * node);
// True when the WMMA split path with more than one split will run for this node.
bool ggml_hrx_flash_attn_ext_gate_ok(const ggml_hrx_device_context * dev, const ggml_tensor * node);
// Runs the node with its reduce epilogue applying the gate and writing out instead of node.
bool ggml_hrx_flash_attn_ext_run_gated(ggml_backend_hrx_context * ctx, const ggml_tensor * node,
                                       const ggml_tensor * gate, const ggml_tensor * out);
int  ggml_hrx_fuse_flash_attn_bias_sub(ggml_backend_hrx_context * ctx, const ggml_cgraph * cgraph, int i, std::vector<int> * absorbed);
int  ggml_hrx_fuse_flash_attn_bias_mm(ggml_backend_hrx_context * ctx, const ggml_cgraph * cgraph, int i, std::vector<int> * absorbed);
// ops/gated-update.cpp: x - tanh(Wf z) * x + tanh(Wg z) * m with z = Wd [rms_norm(x); rms_norm(m)].
int  ggml_hrx_fuse_gated_update(ggml_backend_hrx_context * ctx, const ggml_cgraph * cgraph, int i, std::vector<int> * absorbed);

// Fusions. Each tries the nodes that start at index i. On a match it returns the index of the last node of the range.
// With absorbed != nullptr it only matches and adds the earlier nodes that it computes itself (they have no other
// readers and do not run). Else it runs the range and sets ctx->dispatch_writes to all tensors that it writes.
// A fusion without absorbed nodes can return -1 in the run (its nodes then run one by one). A failed dispatch after a
// match is fatal (GGML_ABORT). ops/fuse.cpp holds the list.
typedef int (*ggml_hrx_fuse_fn)(ggml_backend_hrx_context * ctx, const ggml_cgraph * cgraph, int i, std::vector<int> * absorbed);

// Matches the fusions of cgraph. Call it before ggml_hrx_autofuse_plan.
void ggml_hrx_fuse_plan(ggml_backend_hrx_context * ctx, const ggml_cgraph * cgraph);
// If a fusion starts at node i, runs it and returns its last node. name is the label for the op profiler.
int  ggml_hrx_fuse(ggml_backend_hrx_context * ctx, const ggml_cgraph * cgraph, int i, const char ** name);
// True if a later fusion computes node i. Then node i does not run.
bool ggml_hrx_fuse_absorbed(const ggml_backend_hrx_context * ctx, int i);
// True while the plan is built if no fusion has claimed node i yet.
bool ggml_hrx_fuse_node_free(const ggml_backend_hrx_context * ctx, int i);
// The first node from i on that a fusion runs or absorbs.
int  ggml_hrx_fuse_next(const ggml_backend_hrx_context * ctx, int i);
void ggml_hrx_fuse_free(struct ggml_hrx_fusion_plan * plan);

// Helpers for the fusions. A use count of -1 means unknown.
int32_t ggml_hrx_use_count(const ggml_cgraph * g, const ggml_tensor * t);
bool    ggml_hrx_only_used_by(const ggml_cgraph * g, const ggml_tensor * t, int n_uses); // n_uses reads and no output flag
int     ggml_hrx_next_node(const ggml_cgraph * g, int i);                                // next node that runs, or -1
int     ggml_hrx_node_index(const ggml_cgraph * g, const ggml_tensor * t, int last, int max_dist); // index of t in (last - max_dist, last], or -1
bool    ggml_hrx_overlap(const ggml_tensor * a, const ggml_tensor * b);
