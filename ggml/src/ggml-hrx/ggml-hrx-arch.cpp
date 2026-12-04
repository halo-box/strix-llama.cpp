#include "ggml-hrx-arch.h"

#include <cstring>

// The limits follow from the kernel layouts.
static constexpr bool ggml_hrx_tune_valid(const ggml_hrx_tune & t) {
    for (int i = 0; i < GGML_TYPE_COUNT; ++i) {
        const ggml_hrx_mul_mat_vec_tune & mv = t.mul_mat_vec[i];
        if (mv.max_cols < 1 || mv.max_cols > 8 || mv.xs_max_k < 256 || mv.xs_max_k > 4096 || mv.xs_wg_per_cu < 1 ||
            mv.xs_depth < 1 || mv.xs_depth > 4) {
            return false;
        }
    }
    const bool wg_sizes  = t.elementwise_wg_size >= 64 && t.elementwise_wg_size <= 1024 && t.elementwise_wg_size % 64 == 0 &&
                           t.norm_wg_size >= 64 && t.norm_wg_size <= 1024 && t.norm_wg_size % 64 == 0;
    const bool stream    = t.stream_wg_per_cu >= 0 && t.stream_wg_per_cu <= 16;
    const bool rms_lanes = t.rms_norm_lanes_max == 16 || t.rms_norm_lanes_max == 32 || t.rms_norm_lanes_max == 64;
    // The rows kernel has at most 8 vectors of 4 values for each lane.
    const bool rms_rows  = t.rms_norm_rows_max <= 2048 && t.rms_norm_rows_max <= 32 * t.rms_norm_lanes_max;
    return wg_sizes && stream && rms_rows && rms_lanes;
}

// Tuned on gfx1151.
static constexpr ggml_hrx_tune ggml_hrx_tune_rdna3_5 = [] {
    ggml_hrx_tune t = {};
    t.nodes_per_submit   = 64;
    t.nodes_first_submit = 8;
    t.mapped_readback    = false;
    t.host_copy          = true;
    for (int i = 0; i < GGML_TYPE_COUNT; ++i) {
        t.mul_mat_vec[i] = {
            /* .max_cols     = */ 8,
            /* .xs_max_k     = */ 4096,
            /* .xs_wg_per_cu = */ 4,
            /* .xs_depth     = */ 2,
        };
    }
    t.elementwise_wg_size    = 256;
    t.norm_wg_size           = 256;
    t.stream_wg_per_cu       = 0;
    // gfx1151, 128 experts, 8 used, NVFP4 2304x2304 and 2304x1152 (test-backend-ops perf, uniform routing): the grouped GEMV
    // is faster from 16 tokens (1 route for each expert, 1428 against 1638 us for gate/up), the matrix-op kernel from about
    // 96 tokens (64 tokens: 3300 against 4349 us, 128 tokens: 5610 against 4553 us).
    // With the routing of real text the grouped GEMV is faster from 4 tokens. Inkling 2 Mini speculative verify, device time
    // for each call: 4 tokens 296-300 against 298-321 us, 6 tokens 392-415 against 458-597 us, 8 tokens 490-520 against 568-602 us.
    t.mul_mat_id_rec_load    = 4;
    t.mul_mat_id_wmma_load   = 96;
    // Inkling 2 Mini prefill (NVFP4 / Q8_0, 128 experts, 8 used), device time of all MUL_MAT_ID for one ubatch: 512 tokens
    // 509 -> 269 ms, 2048 tokens 1663 -> 1000 ms, 4096 tokens 1563 -> 835 ms with the 128-route kernel. Not measured near 96.
    t.mul_mat_id_wmma128_load = 96;
    // Qwen4-35B-A3B (Q4_K up/gate 2048 -> 512, Q6_K down 512 -> 2048, 256 experts, 8 used), gfx1151, test-backend-ops perf with 16 calls
    // on different experts, us for the up/gate call: 24 tokens 8-bit GEMV 467, 128-route kernel 558; 32 tokens 615 and 668; 48 tokens 944
    // and 783; 64 tokens 1242 and 940. Down: 32 tokens 1009 and 1123, 48 tokens 1768 and 1381. The crossover is at 36 tokens.
    t.mul_mat_id_kq_wmma_load = 18;
    t.rms_norm_rows_max      = 2048;
    t.rms_norm_lanes_max     = 64;
    t.fa_target_workgroups   = 32;
    t.fa_many_tiles          = 64;
    t.fa_long_kv_subblocks   = 64;
    t.fa_mid_kv_subblocks    = 16;
    t.fa_small_batch         = 8;
    t.fa_split_waves         = 4;
    t.fa_min_split_subblocks = 8;
    t.fa_max_splits          = 32;
    return t;
}();

// Untuned. These families use the RDNA3.5 values, except host_copy: they can be discrete GPUs.
static constexpr ggml_hrx_tune ggml_hrx_tune_rdna3 = [] {
    ggml_hrx_tune t = ggml_hrx_tune_rdna3_5;
    t.host_copy = false;
    return t;
}();
static constexpr ggml_hrx_tune ggml_hrx_tune_rdna4 = ggml_hrx_tune_rdna3;

// Tuned on gfx1201.
static constexpr ggml_hrx_tune ggml_hrx_tune_gfx1201 = [] {
    ggml_hrx_tune t = ggml_hrx_tune_rdna4;
    t.nodes_per_submit = 256;
    // hrx_stream_copy_d2h over the host link is slow. A device copy to mapped host memory is faster.
    t.mapped_readback  = true;
    for (int i = 0; i < GGML_TYPE_COUNT; ++i) {
        t.mul_mat_vec[i].xs_wg_per_cu = 2;
    }
    // A dispatch that fills all wave slots of the device costs approximately 30 us more on gfx1201.
    // 4 workgroups of 256 lanes for each CU use half of the slots.
    t.stream_wg_per_cu = 4;
    return t;
}();

static constexpr uint32_t GGML_HRX_WG_32BIT = UINT32_MAX;
// Architected workgroup ids pack y and z into one 32-bit register.
static constexpr uint32_t GGML_HRX_WG_16BIT = 65536;

static constexpr ggml_hrx_arch ggml_hrx_archs[] = {
    // RDNA3. Untuned.
    { "gfx1100", "gfx1100", true, true, GGML_HRX_MATRIX_OP_WMMA_GFX11, 65536, GGML_HRX_WG_32BIT, &ggml_hrx_tune_rdna3 },
    { "gfx1101", "gfx1101", true, true, GGML_HRX_MATRIX_OP_WMMA_GFX11, 65536, GGML_HRX_WG_32BIT, &ggml_hrx_tune_rdna3 },
    { "gfx1102", "gfx1102", true, true, GGML_HRX_MATRIX_OP_WMMA_GFX11, 65536, GGML_HRX_WG_32BIT, &ggml_hrx_tune_rdna3 },
    { "gfx1103", "gfx1103", true, true, GGML_HRX_MATRIX_OP_WMMA_GFX11, 65536, GGML_HRX_WG_32BIT, &ggml_hrx_tune_rdna3 },
    // RDNA3.5. Only gfx1151 is tuned.
    { "gfx1150", "gfx1150", true, true, GGML_HRX_MATRIX_OP_WMMA_GFX11, 65536, GGML_HRX_WG_32BIT, &ggml_hrx_tune_rdna3_5 },
    { "gfx1151", "gfx1151", true, true, GGML_HRX_MATRIX_OP_WMMA_GFX11, 65536, GGML_HRX_WG_32BIT, &ggml_hrx_tune_rdna3_5 },
    { "gfx1152", "gfx1152", true, true, GGML_HRX_MATRIX_OP_WMMA_GFX11, 65536, GGML_HRX_WG_32BIT, &ggml_hrx_tune_rdna3_5 },
    // RDNA4. Only gfx1201 is tuned.
    { "gfx1200", "gfx1200", true, true, GGML_HRX_MATRIX_OP_WMMA_GFX12, 65536, GGML_HRX_WG_16BIT, &ggml_hrx_tune_rdna4 },
    { "gfx1201", "gfx1201", true, true, GGML_HRX_MATRIX_OP_WMMA_GFX12, 65536, GGML_HRX_WG_16BIT, &ggml_hrx_tune_gfx1201 },
};

static constexpr bool ggml_hrx_archs_valid() {
    for (const ggml_hrx_arch & arch : ggml_hrx_archs) {
        if (!ggml_hrx_tune_valid(*arch.tune)) {
            return false;
        }
    }
    return true;
}
static_assert(ggml_hrx_archs_valid(), "ggml_hrx_tune value out of range");

const ggml_hrx_arch * ggml_hrx_arch_find(const char * name) {
    for (const ggml_hrx_arch & arch : ggml_hrx_archs) {
        if (std::strcmp(arch.name, name) == 0) {
            return &arch;
        }
    }
    return nullptr;
}
