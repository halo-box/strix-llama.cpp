#include "ggml-cuda.h"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"

#include "ggml-cuda/allreduce.cuh"
#include "ggml-cuda/common.cuh"
#include "ggml-cuda/graph.cuh"
#include "ggml-cuda/acc.cuh"
#include "ggml-cuda/add-id.cuh"
#include "ggml-cuda/arange.cuh"
#include "ggml-cuda/argmax.cuh"
#include "ggml-cuda/argsort.cuh"
#include "ggml-cuda/batch-get.cuh"
#include "ggml-cuda/binbcast.cuh"
#include "ggml-cuda/clamp.cuh"
#include "ggml-cuda/col2im-1d.cuh"
#include "ggml-cuda/concat.cuh"
#include "ggml-cuda/conv-transpose-1d.cuh"
#include "ggml-cuda/conv2d.cuh"
#include "ggml-cuda/conv2d-dw.cuh"
#include "ggml-cuda/conv2d-transpose.cuh"
#include "ggml-cuda/conv3d.cuh"
#include "ggml-cuda/convert.cuh"
#include "ggml-cuda/count-equal.cuh"
#include "ggml-cuda/cpy.cuh"
#include "ggml-cuda/cross-entropy-loss.cuh"
#include "ggml-cuda/cumsum.cuh"
#include "ggml-cuda/diag.cuh"
#include "ggml-cuda/fattn.cuh"
#include "ggml-cuda/fattn-gqa16.cuh"
#include "ggml-cuda/fp8.cuh"
#include "ggml-cuda/fwht.cuh"
#include "ggml-cuda/getrows.cuh"
#include "ggml-cuda/im2col.cuh"
#include "ggml-cuda/mmf.cuh"
#include "ggml-cuda/mmq.cuh"
#include "ggml-cuda/mmq-few.cuh"
#include "ggml-cuda/mmvf.cuh"
#include "ggml-cuda/mmvq.cuh"
#include "ggml-cuda/moe-weighted-reduction.cuh"
#include "ggml-cuda/norm.cuh"
#include "ggml-cuda/opt-step-adamw.cuh"
#include "ggml-cuda/opt-step-sgd.cuh"
#include "ggml-cuda/out-prod.cuh"
#include "ggml-cuda/pad.cuh"
#include "ggml-cuda/pool2d.cuh"
#include "ggml-cuda/pool1d.cuh"
#include "ggml-cuda/quantize.cuh"
#include "ggml-cuda/rope.cuh"
#include "ggml-cuda/roll.cuh"
#include "ggml-cuda/scale.cuh"
#include "ggml-cuda/snake.cuh"
#include "ggml-cuda/softcap.cuh"
#include "ggml-cuda/softmax.cuh"
#include "ggml-cuda/ssm-conv.cuh"
#include "ggml-cuda/ssm-scan.cuh"
#include "ggml-cuda/sum.cuh"
#include "ggml-cuda/sumrows.cuh"
#include "ggml-cuda/top-k.cuh"
#include "ggml-cuda/mean.cuh"
#include "ggml-cuda/tsembd.cuh"
#include "ggml-cuda/topk-moe.cuh"
#include "ggml-cuda/unary.cuh"
#include "ggml-cuda/upscale.cuh"
#include "ggml-cuda/wkv.cuh"
#include "ggml-cuda/gla.cuh"
#include "ggml-cuda/gated_delta_net.cuh"
#include <unordered_map>
#include <unordered_set>
#include <functional>
#include "ggml-cuda/hyperconn.cuh"
#include "ggml-cuda/norm-gated.cuh"
#include "ggml-cuda/idx-relu-sum.cuh"
#include "ggml-cuda/ple-conv.cuh"
#include "ggml-cuda/gdn-conv.cuh"
#include "ggml-cuda/mmb.cuh"
#include "ggml-cuda/expand.cuh"
#include "ggml-cuda/dsv4-hc.cuh"
#include "ggml-cuda/set.cuh"
#include "ggml-cuda/set-rows.cuh"
#include "ggml-cuda/pad_reflect_1d.cuh"
#include "ggml-cuda/solve_tri.cuh"
#include "ggml-cuda/tri.cuh"
#include "ggml-cuda/cumsum.cuh"
#include "ggml-cuda/fill.cuh"
#include "ggml-cuda/lightning-indexer.cuh"
#ifdef GGML_USE_EXL3
#include "ggml-cuda/exl3.cuh"
#endif
#include "ggml-cuda/top-k-mask.cuh"
#include "ggml.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <cinttypes>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cfloat>
#include <initializer_list>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

static_assert(sizeof(half) == sizeof(ggml_fp16_t), "wrong fp16 size");

#define GGML_LOG_WARN_ONCE(str) \
    { static std::once_flag warn_flag; std::call_once(warn_flag, []() { GGML_LOG_WARN(str); }); }

[[noreturn]]
void ggml_cuda_error(const char * stmt, const char * func, const char * file, int line, const char * msg) {
    int id = -1; // in case cudaGetDevice fails
    (void)cudaGetDevice(&id);

    GGML_LOG_ERROR(GGML_CUDA_NAME " error: %s\n", msg);
    GGML_LOG_ERROR("  current device: %d, in function %s at %s:%d\n", id, func, file, line);
    GGML_LOG_ERROR("  %s\n", stmt);
    // abort with GGML_ABORT to get a stack trace
    GGML_ABORT(GGML_CUDA_NAME " error");
}

// map a (possibly virtual) device id to the physical CUDA device that backs it
static int ggml_cuda_get_physical_device(int device) {
    const ggml_cuda_device_info & info = ggml_cuda_info();
    GGML_ASSERT(device >= 0 && device < info.device_count);
    return info.devices[device].physical_device;
}

// this is faster on Windows
// probably because the Windows CUDA libraries forget to make this check before invoking the drivers
void ggml_cuda_set_device(int device) {
    // translate the (possibly virtual) device id to the physical CUDA device that backs it
    const int physical_device = ggml_cuda_get_physical_device(device);

    int current_device;
    CUDA_CHECK(cudaGetDevice(&current_device));

    if (physical_device == current_device) {
        return;
    }

    CUDA_CHECK(cudaSetDevice(physical_device));
}

int ggml_cuda_get_device() {
    int id;
    CUDA_CHECK(cudaGetDevice(&id));
    return id;
}

static bool ggml_cuda_env_flag(const char * name) {
    const char * env = getenv(name);
    return env != nullptr && std::atoi(env) != 0;
}

static int ggml_cuda_env_int(const char * name, int default_value) {
    const char * env = getenv(name);
    return env != nullptr ? std::atoi(env) : default_value;
}

static bool ggml_cuda_env_set(const char * name) {
    return getenv(name) != nullptr;
}

static bool ggml_cuda_unified_memory_enabled() {
    static const bool enabled = ggml_cuda_env_flag("GGML_CUDA_ENABLE_UNIFIED_MEMORY");
    return enabled;
}

static bool ggml_cuda_pinned_memory_disabled() {
    static const bool disabled = ggml_cuda_env_flag("GGML_CUDA_NO_PINNED");
    return disabled;
}

static bool ggml_cuda_register_host_enabled() {
    static const bool enabled = ggml_cuda_env_flag("GGML_CUDA_REGISTER_HOST");
    return enabled;
}

static bool ggml_cuda_fusion_disabled() {
    static const bool disabled = ggml_cuda_env_flag("GGML_CUDA_DISABLE_FUSION");
    return disabled;
}

static bool ggml_cuda_p2p_enabled() {
    static const bool enabled = ggml_cuda_env_set("GGML_CUDA_P2P");
    return enabled;
}

bool ggml_cuda_pool_debug_enabled() {
    static const bool enabled = ggml_cuda_env_flag("GGML_CUDA_POOL_DEBUG");
    return enabled;
}

static int ggml_cuda_op_offload_min_batch() {
    static const int min_batch = ggml_cuda_env_int("GGML_OP_OFFLOAD_MIN_BATCH", 32);
    return min_batch;
}

static cudaError_t ggml_cuda_device_malloc(void ** ptr, size_t size, int device) {
    ggml_cuda_set_device(device);
    cudaError_t err;
    if (ggml_cuda_unified_memory_enabled()) {
        err = cudaMallocManaged(ptr, size);
#if defined(GGML_USE_HIP)
        if (err == hipSuccess) {
            // hipMemAdviseSetCoarseGrain is an optional performance hint;
            // ignore errors (e.g. hipErrorInvalidValue on some APU/iGPU configs).
            (void)cudaMemAdvise(*ptr, size, hipMemAdviseSetCoarseGrain, device);
            (void)hipGetLastError(); // clear any error
        }

        // fall back to cudaMalloc if not supported (e.g. on Windows)
        if (err == hipErrorNotSupported) {
            static bool warned_unsupported = false;
            if (!warned_unsupported) {
                GGML_LOG_WARN("hipMallocManaged unsupported, falling back to hipMalloc.\n");
                warned_unsupported = true;
            }

            err = cudaMalloc(ptr, size);
        }
#endif // defined(GGML_USE_HIP)
    } else {
        err = cudaMalloc(ptr, size);
    }
    return err;
}

#if defined(GGML_USE_HIP)
static int ggml_cuda_parse_id(const char * devName) {
    // A list of possible Target IDs can be found under the rocclr/clr repo in device.cpp
    // these values are not stable so this is susceptible to breakage
    // https://github.com/ROCm/clr/blob/amd-staging/rocclr/device/device.cpp
    // Extract the base architecture model ("gfx908:sramecc+:xnack-" -> "908")
    std::string archName = devName;
    archName.erase(0, 3);
    archName = archName.substr(0, archName.find(':'));

    const auto hex = [](const std::string & s) { return (int) strtoul(s.c_str(), nullptr, 16); };

    int cc = 0;

    // tease out the version information
    if (archName.size() > 8) {
        // versions labeled generic use '-' as delimiter
        if (archName.compare(archName.size() - 8, 8, "-generic") == 0) {
            archName.resize(archName.size() - 8);
            const size_t sep = archName.find('-');
            cc = 0x100 * hex(archName.substr(0, sep));
            if (sep != std::string::npos) {
                cc += 0x10 * hex(archName.substr(sep + 1));
            }
        }
    } else if (archName.size() >= 3) {
        // ordinary IDs are the version in hex
        cc = hex(archName);
    }

    return GGML_CUDA_CC_OFFSET_AMD + cc;
}
#endif // defined(GGML_USE_HIP)

static ggml_cuda_device_info ggml_cuda_init() {
    ggml_cuda_device_info info = {};

    cudaError_t err = cudaGetDeviceCount(&info.physical_device_count);
    if (err != cudaSuccess) {
        GGML_LOG_ERROR("%s: failed to initialize " GGML_CUDA_NAME ": %s\n", __func__, cudaGetErrorString(err));
        return info;
    }

    GGML_ASSERT(info.physical_device_count <= GGML_CUDA_MAX_DEVICES);

    // by default expose exactly the physical devices; GGML_CUDA_DEVICES can request a different
    // number of (virtual) devices to emulate multi-GPU systems on a machine with fewer GPUs
    info.device_count = info.physical_device_count;

    const char * devices_env = getenv("GGML_CUDA_DEVICES");
    if (devices_env != nullptr && info.physical_device_count > 0) {
        const int requested = atoi(devices_env);
        if (requested > 0) {
            info.device_count = requested;
        } else {
            GGML_LOG_WARN("%s: ignoring invalid GGML_CUDA_DEVICES=\"%s\"\n", __func__, devices_env);
        }
    }

    if (info.device_count > GGML_CUDA_MAX_DEVICES) {
        GGML_LOG_WARN("%s: requested %d devices, clamping to GGML_CUDA_MAX_DEVICES=%d\n",
                      __func__, info.device_count, GGML_CUDA_MAX_DEVICES);
        info.device_count = GGML_CUDA_MAX_DEVICES;
    }

    // map each (virtual) device to a backing physical device (round-robin), assign each its index
    // among the (virtual) devices sharing that physical GPU, and store the per-physical share count
    int physical_share_count[GGML_CUDA_MAX_DEVICES] = {};
    GGML_ASSERT(info.device_count == 0 || info.physical_device_count > 0);
    for (int id = 0; id < info.device_count; ++id) {
        info.devices[id].physical_device = id % info.physical_device_count;
        info.devices[id].virtual_index  = physical_share_count[info.devices[id].physical_device]++;
    }

    int64_t total_vram = 0;
    for (int id = 0; id < info.physical_device_count; ++id) {
        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, id));
        total_vram += prop.totalGlobalMem;
    }
    GGML_LOG_INFO("%s: found %d " GGML_CUDA_NAME " devices (Total VRAM: %zu MiB):\n",
                  __func__, info.physical_device_count, (size_t)(total_vram / (1024 * 1024)));
    if (info.device_count != info.physical_device_count) {
        GGML_LOG_INFO("%s: emulating %d virtual device(s) on %d physical device(s) (GGML_CUDA_DEVICES)\n",
                      __func__, info.device_count, info.physical_device_count);
    }
    total_vram = 0;

    std::vector<std::pair<int, std::string>> turing_devices_without_mma;
    for (int id = 0; id < info.device_count; ++id) {
        const int physical_id = info.devices[id].physical_device;

        int device_vmm = 0;

#if defined(GGML_USE_VMM)
        CUdevice device;
        CU_CHECK(cuDeviceGet(&device, physical_id));
        CU_CHECK(cuDeviceGetAttribute(&device_vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, device));

        if (device_vmm) {
            CUmemAllocationProp alloc_prop = {};
            alloc_prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            alloc_prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            alloc_prop.location.id = physical_id;
            CU_CHECK(cuMemGetAllocationGranularity(&info.devices[id].vmm_granularity, &alloc_prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED));
        }
#endif // defined(GGML_USE_VMM)
        info.devices[id].vmm = !!device_vmm;

        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, physical_id));

        // a virtual device owns only a share of its physical GPU's memory; report that share so the
        // logged per-device VRAM sums to the physical total above.
        GGML_ASSERT(physical_share_count[physical_id] > 0);
        info.devices[id].physical_share_count = physical_share_count[physical_id];
        const size_t device_vram = prop.totalGlobalMem / info.devices[id].physical_share_count;
        const size_t device_vram_mib = device_vram / (1024 * 1024);

        info.default_tensor_split[id] = total_vram;
        total_vram += device_vram;
        // upstream forces integrated = false (#16308 for Jetson #15034; the HIP restore #24233 was reverted in #28604 until the
        // scheduler ring buffer #27311 lands). This fork carries that ring (n_copies_uma), so HIP can trust the driver: APUs
        // (prop.integrated == 1) compute directly on host buffers, discrete cards report 0 and are unchanged. CUDA keeps the
        // upstream behaviour. GGML_CUDA_INTEGRATED=0|1 overrides the result on either backend (A/B runs, debugging).
        {
#if defined(GGML_USE_HIP)
            bool integrated = prop.integrated != 0;
#else
            bool integrated = false;
#endif // defined(GGML_USE_HIP)
            static const char * env_integrated = getenv("GGML_CUDA_INTEGRATED");
            if (env_integrated != nullptr) {
                integrated = atoi(env_integrated) != 0;
            }
            info.devices[id].integrated = integrated;
            GGML_LOG_INFO("  Device %d: integrated: %s (device property %d)\n", id, integrated ? "yes" : "no", (int) prop.integrated);
        }
        info.devices[id].nsm        = prop.multiProcessorCount;
        info.devices[id].smpb       = prop.sharedMemPerBlock;
        info.devices[id].warp_size  = prop.warpSize;

        int supports_coop_launch = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&supports_coop_launch, cudaDevAttrCooperativeLaunch, physical_id));
        info.devices[id].supports_cooperative_launch = !!supports_coop_launch;

#if defined(GGML_USE_HIP)
        info.devices[id].smpbo = prop.sharedMemPerBlock;

        info.devices[id].cc = ggml_cuda_parse_id(prop.gcnArchName);
        if ((info.devices[id].cc & 0xff00) == 0x0) {
            GGML_LOG_WARN("invalid architecture ID received for device %d %s: %s  cc %d.%d\n",
                            id, prop.name, prop.gcnArchName, prop.major, prop.minor);

            // Fallback to prop.major and prop.minor
            if (prop.major > 0) {
                info.devices[id].cc = GGML_CUDA_CC_OFFSET_AMD + prop.major * 0x100;
                info.devices[id].cc += prop.minor * 0x10;
            }
        }
        GGML_LOG_INFO("  Device %d: %s, %s (0x%x), VMM: %s, Wave Size: %d, VRAM: %zu MiB\n",
                      id, prop.name, prop.gcnArchName, info.devices[id].cc & 0xffff,
                      device_vmm ? "yes" : "no", prop.warpSize,
                      device_vram_mib);
#elif defined(GGML_USE_MUSA)
        info.devices[id].smpbo = prop.sharedMemPerBlockOptin;
        info.devices[id].cc = GGML_CUDA_CC_OFFSET_MTHREADS + prop.major * 0x100;
        info.devices[id].cc += prop.minor * 0x10;
        GGML_LOG_INFO("  Device %d: %s, compute capability %d.%d, VMM: %s, VRAM: %zu MiB\n",
                      id, prop.name, prop.major, prop.minor, device_vmm ? "yes" : "no",
                      device_vram_mib);
#else
        info.devices[id].smpbo = prop.sharedMemPerBlockOptin;
        info.devices[id].cc = 100*prop.major + 10*prop.minor;
        GGML_LOG_INFO("  Device %d: %s, compute capability %d.%d, VMM: %s, VRAM: %zu MiB\n",
                      id, prop.name, prop.major, prop.minor, device_vmm ? "yes" : "no",
                      device_vram_mib);
        std::string device_name(prop.name);
        if (device_name == "NVIDIA GeForce MX450") {
            turing_devices_without_mma.push_back({ id, device_name });
        } else if (device_name == "NVIDIA GeForce MX550") {
            turing_devices_without_mma.push_back({ id, device_name });
        } else if (device_name.substr(0, 21) == "NVIDIA GeForce GTX 16") {
            turing_devices_without_mma.push_back({ id, device_name });
        }

        // Temporary performance fix:
        // Setting device scheduling strategy for iGPUs with cc121 to "spinning" to avoid delays in cuda synchronize calls.
        // TODO: Check for future drivers the default scheduling strategy and
        // remove this call again when cudaDeviceScheduleSpin is default.
        if (prop.major == 12 && prop.minor == 1) {
            CUDA_CHECK(cudaSetDevice(physical_id));
            CUDA_CHECK(cudaSetDeviceFlags(cudaDeviceScheduleSpin));
        }

#endif  // defined(GGML_USE_HIP)
    }

    if (ggml_cuda_highest_compiled_arch(GGML_CUDA_CC_TURING) >= GGML_CUDA_CC_TURING && !turing_devices_without_mma.empty()) {
        GGML_LOG_INFO("The following devices will have suboptimal performance due to a lack of tensor cores:\n");
        for (size_t device_pos = 0; device_pos < turing_devices_without_mma.size(); device_pos++) {
            GGML_LOG_INFO(
                "  Device %d: %s\n", turing_devices_without_mma[device_pos].first, turing_devices_without_mma[device_pos].second.c_str());
        }
        GGML_LOG_INFO(
            "Consider compiling with CMAKE_CUDA_ARCHITECTURES=61-virtual;80-virtual and DGGML_CUDA_FORCE_MMQ to force the use of the Pascal code for Turing.\n");
    }

    for (int id = 0; id < info.device_count; ++id) {
        info.default_tensor_split[id] /= total_vram;
    }

    // configure logging to stdout
    // CUBLAS_CHECK(cublasLoggerConfigure(1, 1, 0, nullptr));

    if (ggml_cuda_p2p_enabled()) {
        for (int id = 0; id < info.physical_device_count; ++id) {
            CUDA_CHECK(cudaSetDevice(id));
            for (int id_other = 0; id_other < info.physical_device_count; ++id_other) {
                if (id == id_other) {
                    continue;
                }
                int can_access_peer;
                CUDA_CHECK(cudaDeviceCanAccessPeer(&can_access_peer, id, id_other));
                if (can_access_peer) {
                    CUDA_CHECK(cudaDeviceEnablePeerAccess(id_other, 0));
                }
            }
        }
    }

    return info;
}

const ggml_cuda_device_info & ggml_cuda_info() {
    static ggml_cuda_device_info info = ggml_cuda_init();
    return info;
}

// #define DEBUG_CUDA_MALLOC

// buffer pool for cuda (legacy)
struct ggml_cuda_pool_leg : public ggml_cuda_pool {
    static const int MAX_BUFFERS = 256;
    // far below any KV-sized scratch, so small buffers are never rounded
    static const size_t POOL_POW2_MIN_SIZE = 4ull*1024*1024;

    ggml_backend_cuda_context & ctx;
    int device;
    struct ggml_cuda_buffer {
        void * ptr = nullptr;
        size_t size = 0;
    };

    ggml_cuda_buffer buffer_pool[MAX_BUFFERS] = {};
    size_t pool_size = 0;

    ggml_cuda_pool_leg(ggml_backend_cuda_context & ctx, int device) :
        ctx(ctx),
        device(device) {
    }

    ~ggml_cuda_pool_leg() {
        clear_pool();
        GGML_ASSERT(pool_size == 0);
    }

    void clear_pool() {
        ggml_cuda_set_device(device);
        for (int i = 0; i < MAX_BUFFERS; ++i) {
            ggml_cuda_buffer & b = buffer_pool[i];
            if (b.ptr != nullptr) {
                CUDA_CHECK(cudaFree(b.ptr));
                pool_size -= b.size;
                b.ptr  = nullptr;
                b.size = 0;
            }
        }
    }

    // captured CUDA graphs can still use freed buffers, so they must be captured again
    void invalidate_cuda_graphs() {
#ifdef USE_CUDA_GRAPH
        int n_captured = 0;
        for (const auto & [key, graph] : ctx.cuda_graphs) {
            n_captured += graph->instances.size();
        }
        if (n_captured > 0) {
            GGML_LOG_DEBUG(GGML_CUDA_NAME " pool[%d]: memory freed, %d captured CUDA graphs must be captured again\n", device, n_captured);
        }
        ctx.cuda_graphs.clear();
#endif // USE_CUDA_GRAPH
    }

    void * alloc(size_t size, size_t * actual_size) override {
#ifdef DEBUG_CUDA_MALLOC
        int nnz = 0;
        size_t max_size = 0;
#endif
        size_t best_diff = 1ull << 36;
        int ibest = -1;
        size_t largest_unusable = 0;
        for (int i = 0; i < MAX_BUFFERS; ++i) {
            ggml_cuda_buffer& b = buffer_pool[i];
            if (b.ptr != nullptr) {
#ifdef DEBUG_CUDA_MALLOC
                ++nnz;
                if (b.size > max_size) max_size = b.size;
#endif
                if (b.size < size) {
                    if (b.size > largest_unusable) largest_unusable = b.size;
                } else {
                    size_t diff = b.size - size;
                    if (diff < best_diff) {
                        best_diff = diff;
                        ibest = i;
                        if (!best_diff) {
                            void * ptr = b.ptr;
                            *actual_size = b.size;
                            b.ptr = nullptr;
                            b.size = 0;
                            return ptr;
                        }
                    }
                }
            }
        }
        if (ibest >= 0) {
            ggml_cuda_buffer& b = buffer_pool[ibest];
            void * ptr = b.ptr;
            *actual_size = b.size;
            b.ptr = nullptr;
            b.size = 0;
            return ptr;
        }
        void * ptr;
        size_t look_ahead_size = (size_t) (1.05 * size);
        look_ahead_size = 256 * ((look_ahead_size + 255)/256);
        const size_t exact_size = look_ahead_size;
        // Nothing cached can serve this request, and a cached block smaller than it
        // never will, so a caller that grows its request step by step strands one block
        // per step. A largest cached block just below the request is that signature:
        // round up to a power of two so the series reuses one block per octave instead.
        if (size > POOL_POW2_MIN_SIZE && largest_unusable >= size - size/4) {
            size_t pow2 = POOL_POW2_MIN_SIZE;
            while (pow2 < size && pow2 <= SIZE_MAX/2) {
                pow2 *= 2;
            }
            if (pow2 >= size) {
                look_ahead_size = pow2;
            }
        }
        ggml_cuda_set_device(device);
        cudaError_t err = ggml_cuda_device_malloc(&ptr, look_ahead_size, device);
        if (err == cudaErrorMemoryAllocation) {
            (void)cudaGetLastError();
            const size_t cached_bytes = pool_size;
            GGML_LOG_DEBUG(GGML_CUDA_NAME " pool[%d]: alloc of %.2f MiB failed, flushing %.2f MiB of cached buffers and retrying\n",
                           device, look_ahead_size/1024.0/1024.0, cached_bytes/1024.0/1024.0);
            CUDA_CHECK(cudaDeviceSynchronize());
            clear_pool();
            look_ahead_size = exact_size;   // retry without the rounding
            invalidate_cuda_graphs();
            err = ggml_cuda_device_malloc(&ptr, look_ahead_size, device);
            if (err == cudaSuccess) {
                GGML_LOG_DEBUG(GGML_CUDA_NAME " pool[%d]: retry succeeded\n", device);
            }
        }
        CUDA_CHECK(err);
        *actual_size = look_ahead_size;
        pool_size += look_ahead_size;
#ifdef DEBUG_CUDA_MALLOC
        GGML_LOG_INFO("%s[%d]: %d buffers, max_size = %u MB, pool_size = %u MB, requested %u MB\n", __func__, device, nnz,
                           (uint32_t)(max_size / 1024 / 1024), (uint32_t)(pool_size / 1024 / 1024), (uint32_t)(size / 1024 / 1024));
#endif
        return ptr;
    }

    void free(void * ptr, size_t size) override {
        for (int i = 0; i < MAX_BUFFERS; ++i) {
            ggml_cuda_buffer& b = buffer_pool[i];
            if (b.ptr == nullptr) {
                b.ptr = ptr;
                b.size = size;
                return;
            }
        }
        GGML_LOG_DEBUG(GGML_CUDA_NAME " buffer pool full, increase MAX_CUDA_BUFFERS\n");
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaFree(ptr));
        pool_size -= size;
        invalidate_cuda_graphs();
    }
};

// pool with virtual memory
#if defined(GGML_USE_VMM)
struct ggml_cuda_pool_vmm : public ggml_cuda_pool {
    static const size_t CUDA_POOL_VMM_MAX_SIZE = 1ull << 35; // 32 GB

    int device;
    int physical_device;
    CUdeviceptr pool_addr = 0;
    size_t pool_used = 0;
    size_t pool_size = 0;
    size_t max_size = CUDA_POOL_VMM_MAX_SIZE;
    size_t granularity;
#if defined(GGML_USE_HIP)
    std::vector<std::pair<CUdeviceptr, size_t>> mappings;
#endif

    explicit ggml_cuda_pool_vmm(int device) :
        device(device),
        physical_device(ggml_cuda_get_physical_device(device)),
        granularity(ggml_cuda_info().devices[device].vmm_granularity) {
    }

    ~ggml_cuda_pool_vmm() {
        if (pool_addr != 0) {
#if defined(GGML_USE_HIP)
            // Workaround for https://github.com/ROCm/ROCR-Runtime/issues/285
            for (std::pair<CUdeviceptr, size_t> & mapping : mappings) {
                CU_CHECK(cuMemUnmap(mapping.first, mapping.second));
            }
#else
            CU_CHECK(cuMemUnmap(pool_addr, pool_size));
#endif
            CU_CHECK(cuMemAddressFree(pool_addr, max_size));
        }
    }

    void * alloc(size_t size, size_t * actual_size) override {
        // round up the allocation size to the alignment to ensure that all allocations are aligned for all data types
        const size_t alignment = 128;
        size = alignment * ((size + alignment - 1) / alignment);

        size_t avail = pool_size - pool_used;

        if (size > avail) {
            // round up to the next multiple of the granularity
            size_t reserve_size = size - avail;
            reserve_size = granularity * ((reserve_size + granularity - 1) / granularity);

            // reserve virtual address space (if not already reserved)
            if (pool_addr == 0) {
                CUresult err = cuMemAddressReserve(&pool_addr, max_size, 0, 0, 0);
                while (err == CUDA_ERROR_OUT_OF_MEMORY && (max_size >> 1) >= reserve_size && (max_size >> 1) >= granularity) {
                    max_size >>= 1;
                    err = cuMemAddressReserve(&pool_addr, max_size, 0, 0, 0);
                }
                CU_CHECK(err);
                if (max_size < CUDA_POOL_VMM_MAX_SIZE) {
                    GGML_LOG_WARN(GGML_CUDA_NAME " pool[%d]: reserved %.2f GiB of virtual memory instead of %.2f GiB\n",
                                  device, max_size / (1024.0 * 1024.0 * 1024.0), CUDA_POOL_VMM_MAX_SIZE / (1024.0 * 1024.0 * 1024.0));
                }
            }

            GGML_ASSERT(pool_size + reserve_size <= max_size);

            // allocate more physical memory
            CUmemAllocationProp prop = {};
            prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            prop.location.id = physical_device;
            CUmemGenericAllocationHandle handle;
            CU_CHECK(cuMemCreate(&handle, reserve_size, &prop, 0));

            // map at the end of the pool
            CUdeviceptr start_ptr = (CUdeviceptr)((char *)(pool_addr) + pool_size);
            CU_CHECK(cuMemMap(start_ptr, reserve_size, 0, handle, 0));
#if defined(GGML_USE_HIP)
            mappings.push_back({start_ptr, reserve_size});
#endif

            // the memory allocation handle is no longer needed after mapping
            CU_CHECK(cuMemRelease(handle));

            // VMM Bug fix for P2P access if GGML_CUDA_P2P is set, or if NCCL build
            bool use_peer_access = ggml_cuda_p2p_enabled();
#if defined(GGML_USE_NCCL)
            use_peer_access = true;
#endif // defined(GGML_USE_NCCL)

            if (use_peer_access) {
                // NCCL implicitly enables peer access (cudaDeviceEnablePeerAccess), and
                // GGML_CUDA_P2P enables it explicitly. Unlike cudaMalloc buffers, VMM
                // allocations do not become peer-accessible from that alone, so access
                // must be granted explicitly here. With virtual devices, grant access
                // on the backing *physical* devices (deduplicated, since several
                // virtual devices can map to the same physical GPU).
                std::vector<CUmemAccessDesc> access_descs;
                bool physical_seen[GGML_CUDA_MAX_DEVICES] = {};
                const int device_count = ggml_cuda_info().device_count;
                for (int id = 0; id < device_count; ++id) {
                    const int id_physical = ggml_cuda_get_physical_device(id);
                    if (id_physical != physical_device) {
                        int can_access_peer = 0;
                        CUDA_CHECK(cudaDeviceCanAccessPeer(&can_access_peer, id_physical, physical_device));
                        if (!can_access_peer) {
                            continue;
                        }
                    }
                    if (physical_seen[id_physical]) {
                        continue;
                    }
                    physical_seen[id_physical] = true;
                    CUmemAccessDesc access = {};
                    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
                    access.location.id = id_physical;
                    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                    access_descs.push_back(access);
                }
                CU_CHECK(cuMemSetAccess(start_ptr, reserve_size, access_descs.data(), access_descs.size()));
            } else {
                // set access for non P2P
                CUmemAccessDesc access = {};
                access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
                access.location.id = physical_device;
                access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                CU_CHECK(cuMemSetAccess(start_ptr, reserve_size, &access, 1));
            }

            // add to the pool
            pool_size += reserve_size;

            //printf("cuda pool[%d]: size increased to %llu MB (reserved %llu MB)\n",
            //       device, (unsigned long long) (pool_size/1024/1024),
            //       (unsigned long long) (reserve_size/1024/1024));
        }

        GGML_ASSERT(pool_addr != 0);

        void * ptr = (void *) ((CUdeviceptr)((char *)(pool_addr) + pool_used));
        *actual_size = size;
        pool_used += size;

#ifdef DEBUG_CUDA_MALLOC
        printf("cuda pool[%d]: allocated %llu bytes at %llx\n", device, (unsigned long long) size, ptr);
#endif

        return ptr;
    }

    void free(void * ptr, size_t size) override {
#ifdef DEBUG_CUDA_MALLOC
        printf("cuda pool[%d]: freed %llu bytes at %llx\n", device, (unsigned long long) size, ptr);
#endif

        pool_used -= size;

        // all deallocations must be in reverse order of the allocations
        GGML_ASSERT(ptr == (void *) ((char *)(pool_addr) + pool_used));
    }
};
#endif // defined(GGML_USE_VMM)

// Debug pool for NVIDIA compute-sanitizer, e.g.
// `GGML_CUDA_POOL_DEBUG=1 compute-sanitizer --tool memcheck ./build/bin/test-backend-ops -b CUDA0`
// Allocations are exact-size and freed on release,
// allowing memcheck to catch out-of-bounds and use-after-free.
struct ggml_cuda_pool_debug : public ggml_cuda_pool {
    int device;
    size_t pool_size = 0;       // leak check (error if not zero at destruction)

    explicit ggml_cuda_pool_debug(int device) :
        device(device) {
    }

    ~ggml_cuda_pool_debug() {
        GGML_ASSERT(pool_size == 0);
    }

    void * alloc(size_t size, size_t * actual_size) override {
        void * ptr;
        CUDA_CHECK(ggml_cuda_device_malloc(&ptr, size, device));
        *actual_size = size;
        pool_size += size;
        return ptr;
    }

    void free(void * ptr, size_t size) override {
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaFree(ptr));
        pool_size -= size;
    }
};

std::unique_ptr<ggml_cuda_pool> ggml_backend_cuda_context::new_pool_for_device(ggml_backend_cuda_context & ctx,
                                                                               int                         device,
                                                                               [[maybe_unused]] int        stream_no) {
    if (ggml_cuda_pool_debug_enabled()) {
        return std::unique_ptr<ggml_cuda_pool>(new ggml_cuda_pool_debug(device));
    }
#if defined(GGML_USE_VMM)
    if (ggml_cuda_info().devices[device].vmm) {
        return std::unique_ptr<ggml_cuda_pool>(new ggml_cuda_pool_vmm(device));
    }
#endif // defined(GGML_USE_VMM)
    return std::unique_ptr<ggml_cuda_pool>(new ggml_cuda_pool_leg(ctx, device));
}

ggml_backend_cuda_context::ggml_backend_cuda_context(int device) :
    device(device),
    name(GGML_CUDA_NAME + std::to_string(device)),
    concurrent_stream_context(std::make_unique<ggml_cuda_stream_context>()) {
#if defined(GGML_USE_HIP)
    const char * env_disable = getenv("GGML_CUDA_DISABLE_FATTN_GQA16");
    fattn_gqa16_disabled = (env_disable != nullptr && std::atoi(env_disable) != 0);
#endif
}

#ifdef USE_CUDA_GRAPH
ggml_cuda_graph * ggml_backend_cuda_context::cuda_graph(const void * first_node_ptr, int64_t time_now) {
    // Give all cached graphs 10s to be reused after an idle period, without updating each graph.
    if (!cuda_graphs.empty() && time_now - last_graph_use_time >= 10'000'000) {
        next_graph_eviction_time = time_now + 10'000'000;
    }
    last_graph_use_time = time_now;

    // Sweep every 5s during active use, evicting graphs unused for at least 10s.
    if (time_now >= next_graph_eviction_time) {
        next_graph_eviction_time = time_now + 5'000'000;
        for (auto it = cuda_graphs.begin(); it != cuda_graphs.end(); ) {
            if (it->first != first_node_ptr && time_now - it->second->last_used_time >= 10'000'000) {
                it = cuda_graphs.erase(it);
            } else {
                ++it;
            }
        }
    }

    auto it = cuda_graphs.find(first_node_ptr);
    if (it == cuda_graphs.end()) {
        it = cuda_graphs.emplace(first_node_ptr, std::make_unique<ggml_cuda_graph>()).first;
    }
    it->second->last_used_time = time_now;
    return it->second.get();
}

bool ggml_backend_cuda_context::any_cuda_graph_enabled() const {
    for (const auto & [key, graph] : cuda_graphs) {
        if (graph && graph->is_enabled()) {
            return true;
        }
    }
    return false;
}

bool ggml_backend_cuda_context::any_cuda_graph_has_instance() const {
    for (const auto & [key, graph] : cuda_graphs) {
        if (graph && !graph->instances.empty()) {
            return true;
        }
    }
    return false;
}
#endif // USE_CUDA_GRAPH

#if defined(GGML_CUDA_USE_PDL)
bool ggml_cuda_kernel_can_use_pdl(const void * kernel) {
    static const bool env_pdl_enabled = []() {
        const char * env = getenv("GGML_CUDA_PDL");
        return env == nullptr || std::atoi(env) != 0;
    }();
    if (!env_pdl_enabled) {
        return false;
    }

    const int device = ggml_cuda_get_device();

    struct cache_key {
        int          device;
        const void * kernel;

        bool operator==(const cache_key & other) const { return device == other.device && kernel == other.kernel; }
    };

    struct cache_key_hash {
        // MurmurHash3 mixing function for better hash distribution (vs. just std::hash which in some implementations simply returns the identity)
        static size_t hash_mix(size_t x) {
            std::uint64_t       y = x;
            const std::uint64_t m = 0xe9846af9b1a615d;

            y ^= y >> 32;
            y *= m;
            y ^= y >> 32;
            y *= m;
            y ^= y >> 28;

            return static_cast<size_t>(y);
        }

        size_t operator()(const cache_key & key) const {
            // Use a nonzero seed to avoid mapping all-zero keys to zero
            size_t h = 42;
            h        = hash_mix(h + key.device);
            h        = hash_mix(h + reinterpret_cast<size_t>(key.kernel));
            return h;
        }
    };

    static std::mutex                                          cache_mutex;
    static std::unordered_map<cache_key, bool, cache_key_hash> cache;

    const cache_key             key = { device, kernel };
    std::lock_guard<std::mutex> lock(cache_mutex);
    const auto                  it = cache.find(key);
    if (it != cache.end()) {
        return it->second;
    }

    cudaFuncAttributes attr = {};
    CUDA_CHECK(cudaFuncGetAttributes(&attr, kernel));

    // PDL device-side primitives are emitted only for PTX versions >= 90.
    // We have to guard on a loaded kernel's PTX version so a kernel forward-JIT'ed
    // from pre-Hopper PTX to a Hopper-or-newer GPU does not opt into PDL.
    const bool can_use_pdl = attr.ptxVersion >= 90;
    cache.emplace(key, can_use_pdl);
    return can_use_pdl;
}
#endif // defined(GGML_CUDA_USE_PDL)

// destroying a cuBLAS handle while a graph is being captured in a different thread can result in a CUDA error
// this lock is used to ensure that no cuBLAS handle is destroyed while a graph is being captured

static std::mutex ggml_cuda_lock;
static std::condition_variable ggml_cuda_lock_cv;
static std::atomic<int> ggml_cuda_lock_counter;

ggml_backend_cuda_context::~ggml_backend_cuda_context() {
    std::unique_lock<std::mutex> lock(ggml_cuda_lock);
    ggml_cuda_lock_cv.wait(lock, []{ return ggml_cuda_lock_counter.load(std::memory_order_relaxed) == 0; });

    for (auto & ev : ovl_ev) {   // intra-graph concurrency events, created on first use
        if (ev != nullptr) {
            ggml_cuda_set_device(device);
            CUDA_CHECK(cudaEventDestroy(ev));
            ev = nullptr;
        }
    }
    for (auto & ev : pf_ev) {
        if (ev != nullptr) {
            ggml_cuda_set_device(device);
            CUDA_CHECK(cudaEventDestroy(ev));
            ev = nullptr;
        }
    }

    if (topk_counter != nullptr) {
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaFree(topk_counter));
        topk_counter = nullptr;
    }

#if defined(GGML_USE_HIP)
    if (fattn_gqa16_dispatches > 0 || fattn_gqa16_replays > 0) {
        GGML_LOG_DEBUG("ggml_cuda_fattn_gqa16: direct=%llu replayed=%llu\n",
                       (unsigned long long) fattn_gqa16_dispatches,
                       (unsigned long long) fattn_gqa16_replays);
    }
    bool has_gqa16_scratch = false;
    for (int j = 0; j < GGML_CUDA_MAX_STREAMS; ++j) {
        if (fattn_gqa16_scratch[j] != nullptr) {
            has_gqa16_scratch = true;
            break;
        }
    }
#else
    bool has_gqa16_scratch = false;
#endif
    if (mmb || has_gqa16_scratch) {
        // Queued work and captured graphs can still reference MMB or GQA16 scratch buffers.
        for (int i = 0; i < GGML_CUDA_MAX_DEVICES; ++i) {
            for (int j = 0; j < GGML_CUDA_MAX_STREAMS; ++j) {
                if (streams[i][j]) {
                    ggml_cuda_set_device(i);
                    CUDA_CHECK(cudaStreamSynchronize(streams[i][j]));
                }
            }
        }
        ggml_cuda_set_device(device);
#ifdef USE_CUDA_GRAPH
        cuda_graphs.clear();
#endif
        if (mmb) {
            ggml_cuda_mmb_release_all(*this);
        }
#if defined(GGML_USE_HIP)
        if (has_gqa16_scratch) {
            ggml_cuda_fattn_gqa16_free_scratch(*this);
        }
#endif
    }

    if (copy_event != nullptr) {
        CUDA_CHECK(cudaEventDestroy(copy_event));
    }
    if (pf_sink != nullptr) {
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaFree(pf_sink));
    }
    for (int i = 0; i < GGML_CUDA_MAX_DEVICES; ++i) {
        for (int j = 0; j < GGML_CUDA_MAX_STREAMS; ++j) {
            if (streams[i][j] != nullptr) {
                CUDA_CHECK(cudaStreamDestroy(streams[i][j]));
            }
            if (cublas_handles[i][j] != nullptr) {
                CUBLAS_CHECK(cublasDestroy(cublas_handles[i][j]));
            }
            if (cublas_workspaces[i][j] != nullptr) {
                CUDA_CHECK(cudaFree(cublas_workspaces[i][j]));
            }
        }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 11080
        if (cublaslt_handles[i] != nullptr) {
            CUBLAS_CHECK(cublasLtDestroy(cublaslt_handles[i]));
        }
#endif
    }
}


// cuda buffer

struct ggml_backend_cuda_buffer_context {
    int device;
    void * dev_ptr = nullptr;
    std::string name;

    ggml_backend_cuda_buffer_context(int device, void * dev_ptr) :
        device(device), dev_ptr(dev_ptr),
        name(GGML_CUDA_NAME + std::to_string(device)) {
    }

    ~ggml_backend_cuda_buffer_context() {
        CUDA_CHECK(cudaFree(dev_ptr));
    }
};

static void ggml_backend_cuda_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;
    ggml_cuda_mmb_r2_forget(ctx->dev_ptr, buffer->size);
    delete ctx;
}

static bool ggml_backend_buffer_is_cuda(ggml_backend_buffer_t buffer) {
    return buffer->iface.free_buffer == ggml_backend_cuda_buffer_free_buffer;
}

static void * ggml_backend_cuda_buffer_get_base(ggml_backend_buffer_t buffer) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;
    return ctx->dev_ptr;
}

static enum ggml_status ggml_backend_cuda_buffer_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    if (tensor->view_src != NULL) {
        assert(tensor->view_src->buffer->buft == buffer->buft);
        return GGML_STATUS_SUCCESS;
    }

    if (ggml_is_quantized(tensor->type) && tensor->view_src == nullptr && ggml_backend_buffer_get_usage(buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        // initialize padding to 0 to avoid possible NaN values
        const size_t original_size = ggml_nbytes(tensor);
        const size_t padded_size = ggml_backend_buft_get_alloc_size(buffer->buft, tensor);

        if (padded_size > original_size) {
            ggml_cuda_set_device(ctx->device);
            CUDA_CHECK(cudaMemsetAsync((char *)tensor->data + original_size, 0, padded_size - original_size, cudaStreamPerThread));
            CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
        }
    }
    return GGML_STATUS_SUCCESS;
}

// A weight repacked in place by the MMB prefill (ggml_cuda_mmb_r2_layout) no longer holds the bytes of its ggml type:
// reading or copying it would hand out the tile layout as if it were the original, so it fails here instead.
static void ggml_cuda_mmb_check_readable(const ggml_tensor * tensor, const void * base, size_t size, const char * func) {
    if (const char * layout = ggml_cuda_mmb_r2_layout(base, size)) {
        GGML_ABORT("%s: %s was repacked in place (%s), its bytes are not in the %s layout: reading or copying it is not supported",
                   func, tensor->name, layout, ggml_type_name(tensor->type));
    }
}

static ggml_backend_buffer_t ggml_cuda_tensor_root_buffer(const ggml_tensor * t) {
    while (t->view_src) {
        t = t->view_src;
    }
    return t->buffer;
}

// Acquire a shared repack lock with [base, base + size) guaranteed unpacked from tile-repacked Q4_K and readable,
// so concurrent graph_optimize packing cannot repack the range before the copy finishes.
static std::shared_lock<std::shared_mutex> ggml_cuda_mmb_lock_readable(
        const ggml_tensor * tensor, const void * base, size_t size, const char * func) {
    for (;;) {
        std::shared_lock<std::shared_mutex> slock(ggml_cuda_mmb_repack_mutex());
        if (!ggml_cuda_mmb_q4k_tile_overlaps_range(base, size)) {
            ggml_cuda_mmb_check_readable(tensor, base, size, func);
            return slock;
        }
        slock.unlock();
        ggml_cuda_mmb_q4k_tile_restore_range(base, size, /*ban=*/false);
    }
}

static void ggml_backend_cuda_buffer_memset_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    char * ptr = (char *) tensor->data + offset;
    {
        std::shared_lock<std::shared_mutex> slock(ggml_cuda_mmb_repack_mutex());
        if (!ggml_cuda_mmb_range_has_record_locked(ptr, size)) {
            CUDA_CHECK(cudaMemsetAsync(ptr, value, size, cudaStreamPerThread));
            slock.unlock();
            CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
            return;
        }
    }
    std::unique_lock<std::shared_mutex> ulock(ggml_cuda_mmb_repack_mutex());
    ggml_cuda_mmb_r2_forget_locked(ptr, size);
    CUDA_CHECK(cudaMemsetAsync(ptr, value, size, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    char * ptr = (char *) tensor->data + offset;
    {
        std::shared_lock<std::shared_mutex> slock(ggml_cuda_mmb_repack_mutex());
        if (!ggml_cuda_mmb_range_has_record_locked(ptr, size)) {
            CUDA_CHECK(cudaMemcpyAsync(ptr, data, size, cudaMemcpyHostToDevice, cudaStreamPerThread));
            slock.unlock();
            CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
            return;
        }
    }
    std::unique_lock<std::shared_mutex> ulock(ggml_cuda_mmb_repack_mutex());
    ggml_cuda_mmb_r2_forget_locked(ptr, size);   // new contents arrive in the original layout
    CUDA_CHECK(cudaMemcpyAsync(ptr, data, size, cudaMemcpyHostToDevice, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    if (ggml_cuda_mmb_g2_read(tensor, data, offset, size)) {
        return;
    }
    auto slock = ggml_cuda_mmb_lock_readable(tensor, (const char *) tensor->data + offset, size, __func__);
    CUDA_CHECK(cudaMemcpyAsync(data, (const char *) tensor->data + offset, size, cudaMemcpyDeviceToHost, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_set_tensor_2d(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, const void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    char * ptr = (char *) tensor->data + offset;
    const size_t span = n_copies ? (n_copies - 1) * stride_tensor + size : 0;
    {
        std::shared_lock<std::shared_mutex> slock(ggml_cuda_mmb_repack_mutex());
        if (!ggml_cuda_mmb_range_has_record_locked(ptr, span)) {
            CUDA_CHECK(cudaMemcpy2DAsync(
                ptr, stride_tensor, data, stride_data, size, n_copies, cudaMemcpyHostToDevice, cudaStreamPerThread));
            slock.unlock();
            CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
            return;
        }
    }
    std::unique_lock<std::shared_mutex> ulock(ggml_cuda_mmb_repack_mutex());
    if (n_copies > 1 && stride_tensor != size && size > 0) {
        ggml_cuda_mmb_q4k_tile_restore_range_locked(ptr, span, /*ban=*/false);
    }
    ggml_cuda_mmb_r2_forget_locked(ptr, span);
    CUDA_CHECK(cudaMemcpy2DAsync(
        ptr, stride_tensor, data, stride_data, size, n_copies, cudaMemcpyHostToDevice, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_get_tensor_2d(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor, void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    ggml_cuda_set_device(ctx->device);
    const size_t span = n_copies ? (n_copies - 1) * stride_tensor + size : 0;
    auto slock = ggml_cuda_mmb_lock_readable(tensor, (const char *) tensor->data + offset, span, __func__);
    CUDA_CHECK(cudaMemcpy2DAsync(
        data, stride_data, (const char *) tensor->data + offset, stride_tensor, size, n_copies, cudaMemcpyDeviceToHost, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_set_tensor_n(ggml_backend_buffer_t buffer, struct ggml_tensor * const * tensors, const void * const * data, const size_t * offsets, const size_t * sizes, size_t n_tensors) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    ggml_cuda_set_device(ctx->device);

    {
        std::shared_lock<std::shared_mutex> slock(ggml_cuda_mmb_repack_mutex());
        bool any_hit = false;
        for (size_t i = 0; i < n_tensors; i++) {
            if (sizes[i] != 0 && ggml_cuda_mmb_range_has_record_locked((char *) tensors[i]->data + offsets[i], sizes[i])) {
                any_hit = true;
                break;
            }
        }
        if (!any_hit) {
            for (size_t i = 0; i < n_tensors; i++) {
                if (sizes[i] == 0) {
                    continue;
                }
                CUDA_CHECK(cudaMemcpyAsync(
                    (char *) tensors[i]->data + offsets[i],
                    data[i],
                    sizes[i],
                    cudaMemcpyHostToDevice,
                    cudaStreamPerThread));
            }
            slock.unlock();
            CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
            return;
        }
    }

    std::unique_lock<std::shared_mutex> ulock(ggml_cuda_mmb_repack_mutex());
    for (size_t i = 0; i < n_tensors; i++) {
        if (sizes[i] == 0) {
            continue;
        }
        ggml_cuda_mmb_r2_forget_locked((char *) tensors[i]->data + offsets[i], sizes[i]);
        CUDA_CHECK(cudaMemcpyAsync(
            (char *) tensors[i]->data + offsets[i],
            data[i],
            sizes[i],
            cudaMemcpyHostToDevice,
            cudaStreamPerThread));
    }

    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_get_tensor_n(ggml_backend_buffer_t buffer, const struct ggml_tensor * const * tensors, void * const * data, const size_t * offsets, const size_t * sizes, size_t n_tensors) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    ggml_cuda_set_device(ctx->device);

    std::vector<uint8_t> read_done;
    size_t n_done = 0;
    size_t n_rem = 0;
    for (size_t i = 0; i < n_tensors; i++) {
        if (sizes[i] == 0) {
            continue;
        }
        if (ggml_cuda_mmb_g2_read(tensors[i], data[i], offsets[i], sizes[i])) {
            if (read_done.empty()) {
                read_done.assign(n_tensors, 0);
            }
            read_done[i] = 1;
            n_done++;
            continue;
        }
        n_rem++;
    }
    if (n_rem == 0) {
        return;
    }

    std::shared_lock<std::shared_mutex> slock(ggml_cuda_mmb_repack_mutex());
    for (;;) {
        bool need_restore = false;
        for (size_t i = 0; i < n_tensors; i++) {
            if (sizes[i] == 0 || (!read_done.empty() && read_done[i])) {
                continue;
            }
            if (ggml_cuda_mmb_q4k_tile_overlaps_range((const char *) tensors[i]->data + offsets[i], sizes[i])) {
                need_restore = true;
                break;
            }
        }
        if (!need_restore) {
            break;
        }
        slock.unlock();
        for (size_t i = 0; i < n_tensors; i++) {
            if (sizes[i] == 0 || (!read_done.empty() && read_done[i])) {
                continue;
            }
            ggml_cuda_mmb_q4k_tile_restore_range((const char *) tensors[i]->data + offsets[i], sizes[i], /*ban=*/false);
        }
        slock.lock();
    }

    for (size_t i = 0; i < n_tensors; i++) {
        if (sizes[i] == 0 || (!read_done.empty() && read_done[i])) {
            continue;
        }
        ggml_cuda_mmb_check_readable(tensors[i], (const char *) tensors[i]->data + offsets[i], sizes[i], __func__);
    }

    if (n_done == 0 && ggml_backend_buffer_get_usage(buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
            !ggml_cuda_pinned_memory_disabled()) {
        slock.unlock();
        if (ggml_cuda_get_tensor_n(ctx->device, tensors, data, offsets, sizes, n_tensors)) {
            return;
        }
        slock.lock();
    }

    bool launched = false;
    for (size_t i = 0; i < n_tensors; i++) {
        if (sizes[i] == 0 || (!read_done.empty() && read_done[i])) {
            continue;
        }
        CUDA_CHECK(cudaMemcpyAsync(
            data[i],
            (const char *) tensors[i]->data + offsets[i],
            sizes[i],
            cudaMemcpyDeviceToHost,
            cudaStreamPerThread));
        launched = true;
    }

    if (launched) {
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
    }
}

static bool ggml_backend_cuda_buffer_cpy_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * src, ggml_tensor * dst) {
    ggml_backend_buffer_t src_buf = ggml_cuda_tensor_root_buffer(src);
    ggml_backend_buffer_t dst_buf = ggml_cuda_tensor_root_buffer(dst);
    if (ggml_backend_buffer_is_cuda(src_buf)) {
        ggml_backend_cuda_buffer_context * src_ctx = (ggml_backend_cuda_buffer_context *) src_buf->context;
        ggml_backend_cuda_buffer_context * dst_ctx = (ggml_backend_cuda_buffer_context *) dst_buf->context;
        // compare the backing physical devices: distinct virtual devices may share one physical GPU,
        // in which case a same-device copy (not a peer copy) is required
        const int src_physical = ggml_cuda_get_physical_device(src_ctx->device);
        const int dst_physical = ggml_cuda_get_physical_device(dst_ctx->device);
#ifdef GGML_CUDA_NO_PEER_COPY
        if (src_physical != dst_physical) {
            return false;
        }
#endif
        auto do_copy = [&]() {
            ggml_cuda_set_device(dst_ctx->device);
            if (src_physical == dst_physical) {
                CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(src), cudaMemcpyDeviceToDevice, cudaStreamPerThread));
            } else {
#ifndef GGML_CUDA_NO_PEER_COPY
                CUDA_CHECK(cudaMemcpyPeerAsync(dst->data, dst_physical, src->data, src_physical, ggml_nbytes(src), cudaStreamPerThread));
#endif
            }
            CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
        };
        auto slock = ggml_cuda_mmb_lock_readable(src, src->data, ggml_nbytes(src), __func__);
        if (ggml_cuda_mmb_range_has_record_locked(dst->data, ggml_nbytes(dst))) {
            slock.unlock();
            std::unique_lock<std::shared_mutex> ulock(ggml_cuda_mmb_repack_mutex());
            ggml_cuda_mmb_q4k_tile_restore_range_locked(src->data, ggml_nbytes(src), /*ban=*/false);
            ggml_cuda_mmb_check_readable(src, src->data, ggml_nbytes(src), __func__);
            ggml_cuda_mmb_r2_forget_locked(dst->data, ggml_nbytes(dst));
            do_copy();
        } else {
            do_copy();
        }
        return true;
    }
    return false;

    GGML_UNUSED(buffer);
}

static bool ggml_backend_cuda_buffer_cpy_tensor_n(ggml_backend_buffer_t buffer, const struct ggml_tensor * const * srcs, struct ggml_tensor * const * dsts, size_t n_tensors) {
    ggml_backend_cuda_buffer_context * dst_ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    for (size_t i = 0; i < n_tensors; i++) {
        ggml_backend_buffer_t src_buf = ggml_cuda_tensor_root_buffer(srcs[i]);
        if (!ggml_backend_buffer_is_cuda(src_buf)) {
            return false;
        }
    }

#ifdef GGML_CUDA_NO_PEER_COPY
    for (size_t i = 0; i < n_tensors; i++) {
        ggml_backend_buffer_t src_buf = ggml_cuda_tensor_root_buffer(srcs[i]);
        ggml_backend_buffer_t dst_buf = ggml_cuda_tensor_root_buffer(dsts[i]);
        ggml_backend_cuda_buffer_context * src_ctx = (ggml_backend_cuda_buffer_context *)src_buf->context;
        ggml_backend_cuda_buffer_context * dst_ctx_i = (ggml_backend_cuda_buffer_context *)dst_buf->context;
        const int src_physical = ggml_cuda_get_physical_device(src_ctx->device);
        const int dst_physical = ggml_cuda_get_physical_device(dst_ctx_i->device);
        if (src_physical != dst_physical) {
            return false;
        }
    }
#endif

    auto do_copies = [&]() {
        ggml_cuda_set_device(dst_ctx->device);
        for (size_t i = 0; i < n_tensors; i++) {
            ggml_backend_buffer_t src_buf = ggml_cuda_tensor_root_buffer(srcs[i]);
            ggml_backend_buffer_t dst_buf = ggml_cuda_tensor_root_buffer(dsts[i]);
            ggml_backend_cuda_buffer_context * src_ctx = (ggml_backend_cuda_buffer_context *)src_buf->context;
            ggml_backend_cuda_buffer_context * dst_ctx_i = (ggml_backend_cuda_buffer_context *)dst_buf->context;
            const int src_physical = ggml_cuda_get_physical_device(src_ctx->device);
            const int dst_physical = ggml_cuda_get_physical_device(dst_ctx_i->device);
            if (src_physical == dst_physical) {
                CUDA_CHECK(cudaMemcpyAsync(dsts[i]->data, srcs[i]->data, ggml_nbytes(srcs[i]), cudaMemcpyDeviceToDevice, cudaStreamPerThread));
            } else {
#ifdef GGML_CUDA_NO_PEER_COPY
                GGML_ABORT("peer copy not supported");
#else
                CUDA_CHECK(cudaMemcpyPeerAsync(dsts[i]->data, dst_physical, srcs[i]->data, src_physical, ggml_nbytes(srcs[i]), cudaStreamPerThread));
#endif
            }
        }
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
    };

    std::shared_lock<std::shared_mutex> slock(ggml_cuda_mmb_repack_mutex());
    for (;;) {
        bool need_restore = false;
        for (size_t i = 0; i < n_tensors; i++) {
            if (ggml_cuda_mmb_q4k_tile_overlaps_range(srcs[i]->data, ggml_nbytes(srcs[i]))) {
                need_restore = true;
                break;
            }
        }
        if (!need_restore) {
            break;
        }
        slock.unlock();
        for (size_t i = 0; i < n_tensors; i++) {
            ggml_cuda_mmb_q4k_tile_restore_range(srcs[i]->data, ggml_nbytes(srcs[i]), /*ban=*/false);
        }
        slock.lock();
    }
    bool any_dst_record = false;
    for (size_t i = 0; i < n_tensors; i++) {
        if (ggml_cuda_mmb_range_has_record_locked(dsts[i]->data, ggml_nbytes(dsts[i]))) {
            any_dst_record = true;
            break;
        }
    }
    if (any_dst_record) {
        slock.unlock();
        std::unique_lock<std::shared_mutex> ulock(ggml_cuda_mmb_repack_mutex());
        for (size_t i = 0; i < n_tensors; i++) {
            ggml_cuda_mmb_q4k_tile_restore_range_locked(srcs[i]->data, ggml_nbytes(srcs[i]), /*ban=*/false);
            ggml_cuda_mmb_check_readable(srcs[i], srcs[i]->data, ggml_nbytes(srcs[i]), __func__);
            ggml_cuda_mmb_r2_forget_locked(dsts[i]->data, ggml_nbytes(dsts[i]));
        }
        do_copies();
    } else {
        for (size_t i = 0; i < n_tensors; i++) {
            ggml_cuda_mmb_check_readable(srcs[i], srcs[i]->data, ggml_nbytes(srcs[i]), __func__);
        }
        do_copies();
    }
    return true;
}

static void ggml_backend_cuda_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    ggml_cuda_set_device(ctx->device);
    {
        std::shared_lock<std::shared_mutex> slock(ggml_cuda_mmb_repack_mutex());
        if (!ggml_cuda_mmb_range_has_record_locked(ctx->dev_ptr, buffer->size)) {
            CUDA_CHECK(cudaMemsetAsync(ctx->dev_ptr, value, buffer->size, cudaStreamPerThread));
            slock.unlock();
            CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
            return;
        }
    }
    std::unique_lock<std::shared_mutex> ulock(ggml_cuda_mmb_repack_mutex());
    ggml_cuda_mmb_r2_forget_locked(ctx->dev_ptr, buffer->size);
    CUDA_CHECK(cudaMemsetAsync(ctx->dev_ptr, value, buffer->size, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static const ggml_backend_buffer_i ggml_backend_cuda_buffer_interface = {
    /* .free_buffer     = */ ggml_backend_cuda_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_cuda_buffer_get_base,
    /* .init_tensor     = */ ggml_backend_cuda_buffer_init_tensor,
    /* .memset_tensor   = */ ggml_backend_cuda_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_cuda_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_cuda_buffer_get_tensor,
    /* .set_tensor_2d   = */ ggml_backend_cuda_buffer_set_tensor_2d,
    /* .get_tensor_2d   = */ ggml_backend_cuda_buffer_get_tensor_2d,
    /* .cpy_tensor      = */ ggml_backend_cuda_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_cuda_buffer_clear,
    /* .reset           = */ NULL,
    /* .set_tensor_n    = */ ggml_backend_cuda_buffer_set_tensor_n,
    /* .get_tensor_n    = */ ggml_backend_cuda_buffer_get_tensor_n,
    /* .cpy_tensor_n    = */ ggml_backend_cuda_buffer_cpy_tensor_n,
};

// cuda buffer type
struct ggml_backend_cuda_buffer_type_context {
    int device;
    std::string name;
};

static const char * ggml_backend_cuda_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    ggml_backend_cuda_buffer_type_context * ctx = (ggml_backend_cuda_buffer_type_context *)buft->context;

    return ctx->name.c_str();
}

static bool ggml_backend_buft_is_cuda(ggml_backend_buffer_type_t buft) {
    return buft->iface.get_name == ggml_backend_cuda_buffer_type_get_name;
}

static ggml_backend_buffer_t ggml_backend_cuda_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *)buft->context;

    ggml_cuda_set_device(buft_ctx->device);

    void * dev_ptr;
    cudaError_t err = ggml_cuda_device_malloc(&dev_ptr, size, buft_ctx->device);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();
        GGML_LOG_ERROR("%s: allocating %.2f MiB on device %d: cudaMalloc failed: %s\n", __func__, size / 1024.0 / 1024.0, buft_ctx->device, cudaGetErrorString(err));
        return nullptr;
    }

    ggml_backend_cuda_buffer_context * ctx = new ggml_backend_cuda_buffer_context(buft_ctx->device, dev_ptr);

    return ggml_backend_buffer_init(buft, ggml_backend_cuda_buffer_interface, ctx, size);
}

static size_t ggml_backend_cuda_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    return 128;

    GGML_UNUSED(buft);
}

static size_t ggml_backend_cuda_buffer_type_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *) buft->context;

    size_t size = tensor->op == GGML_OP_FLASH_ATTN_EXT
        ? ggml_cuda_flash_attn_ext_get_alloc_size(buft_ctx->device, tensor)
        : ggml_nbytes(tensor);
    int64_t ne0 = tensor->ne[0];

    // [TAG_ALLOC_SIZE_EXPAND]
    if (ggml_is_quantized(tensor->type)) {
        if (ne0 % MATRIX_ROW_PADDING != 0) {
            GGML_ASSERT(tensor->nb[0] == ggml_element_size(tensor));
            size += ggml_row_size(tensor->type, MATRIX_ROW_PADDING - ne0 % MATRIX_ROW_PADDING);
        }
    }

    return size;
}

static const ggml_backend_buffer_type_i ggml_backend_cuda_buffer_type_interface = {
    /* .get_name            = */ ggml_backend_cuda_buffer_type_get_name,
    /* .alloc_buffer        = */ ggml_backend_cuda_buffer_type_alloc_buffer,
    /* .alloc_buffer_n      = */ NULL,
    /* .get_alignment       = */ ggml_backend_cuda_buffer_type_get_alignment,
    /* .get_max_size        = */ NULL, // defaults to SIZE_MAX
    /* .get_alloc_size      = */ ggml_backend_cuda_buffer_type_get_alloc_size,
    /* .get_alloc_size_n    = */ NULL,
    /* .is_host             = */ NULL,
};

ggml_backend_buffer_type_t ggml_backend_cuda_buffer_type(int device) {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);

    if (device >= ggml_backend_cuda_get_device_count()) {
        return nullptr;
    }

    static ggml_backend_buffer_type ggml_backend_cuda_buffer_types[GGML_CUDA_MAX_DEVICES];

    static bool ggml_backend_cuda_buffer_type_initialized = false;

    if (!ggml_backend_cuda_buffer_type_initialized) {
        for (int i = 0; i < ggml_backend_cuda_get_device_count(); i++) {
            ggml_backend_cuda_buffer_types[i] = {
                /* .iface    = */ ggml_backend_cuda_buffer_type_interface,
                /* .device   = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), i),
                /* .context  = */ new ggml_backend_cuda_buffer_type_context{i, GGML_CUDA_NAME + std::to_string(i)},
            };
        }
        ggml_backend_cuda_buffer_type_initialized = true;
    }

    return &ggml_backend_cuda_buffer_types[device];
}

// Communication context for multi-GPU AllReduce during tensor parallelism.
//
// Created once per meta backend instance.  Resources for the selected mode
// (NCCL communicators or the internal AllReduce pipeline) are initialised
// eagerly during comm_init so any init failure surfaces at startup rather
// than mid-run.
struct ggml_backend_cuda_comm_context {
    using try_allreduce_fn = bool(*)(ggml_backend_cuda_comm_context *, struct ggml_tensor **);

    std::vector<ggml_backend_t> backends;
    std::vector<int>            dev_ids;

    // Set by the init chain (comm_init_{nccl, internal, none}) to one of
    // try_allreduce_{nccl, internal, butterfly}.  nccl needs `comms`,
    // internal needs `ar_pipeline`, butterfly needs nothing.  Per-call
    // failures return false; the meta backend's generic implementation then
    // handles that call.
    try_allreduce_fn            try_allreduce = nullptr;

    ggml_cuda_ar_pipeline *     ar_pipeline = nullptr;

    // Number of ranks in the communicator when each rank is a separate process. Zero unless
    // comm_init_rank created this context.
    int                         world_size = 0;

    // Number of ranks taking part in the reduction. For a communicator from comm_init_rank this is
    // world_size. Otherwise it is the number of backends this process holds. The NCCL reduction
    // uses it to choose the tensor size below which it reduces in F32 rather than converting to
    // BF16 first.
    size_t n_ranks() const {
        return world_size > 0 ? (size_t) world_size : backends.size();
    }

#ifdef GGML_USE_NCCL
    std::vector<ncclComm_t>     comms;
#endif // GGML_USE_NCCL

    ~ggml_backend_cuda_comm_context() {
#ifdef GGML_USE_NCCL
        for (ncclComm_t comm : comms) {
            NCCL_CHECK(ncclCommDestroy(comm));
        }
#endif // GGML_USE_NCCL
        ggml_cuda_ar_pipeline_free(ar_pipeline);
    }
};

#ifdef GGML_USE_NCCL
// AllReduce via NCCL. Reduces as FP32 for small tensors and BF16 for large
// tensors (bandwidth-bound), then converts back to FP32.
static bool ggml_backend_cuda_comm_allreduce_nccl(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    const int64_t ne = ggml_nelements(tensors[0]);
    // FIXME the input of llm_graph_context::build_in_out_ids can produce a tensor with 0 elements if n_outputs == 0
    // This then causes a crash in this function
    if (ne == 0) {
        return true;
    }

    const size_t n_backends = comm_ctx->backends.size();
    const size_t n_ranks    = comm_ctx->n_ranks();

    for (size_t i = 0; i < n_backends; ++i) {
        GGML_ASSERT(tensors[i] != nullptr);
        GGML_ASSERT(ggml_nelements(tensors[i]) == ne);
        GGML_ASSERT(ggml_is_contiguously_allocated(tensors[i]));
    }

    // For small tensors, simply reduce them as FP32.
    // The following heuristic for how "small" a tensor should be is based on RTX 4090s connected via 16x PCIe 4.0.
    if ((n_ranks <= 2 && ne < 32768) || (n_ranks == 3 && ne < 131072) || (n_ranks >= 4 && ne < 262144)) {
        for (size_t i = 0; i < n_backends; ++i) {
            if ((tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
                ggml_cuda_set_device(cuda_ctx->device);
                CUDA_CHECK(cudaMemsetAsync(tensors[i]->data, 0, ggml_nbytes(tensors[i]), cuda_ctx->stream()));
            }
        }
        NCCL_CHECK(ncclGroupStart());
        for (size_t i = 0; i < n_backends; ++i) {
            ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
            NCCL_CHECK(ncclAllReduce(tensors[i]->data, tensors[i]->data, ne, ncclFloat, ncclSum, comm_ctx->comms[i], cuda_ctx->stream()));
        }
        NCCL_CHECK(ncclGroupEnd());
        return true;
    }

    // For large tensors it's faster to compress them to BF16 for the reduction:
    to_bf16_cuda_t to_bf16 = ggml_get_to_bf16_cuda(GGML_TYPE_F32);
    to_fp32_cuda_t to_fp32 = ggml_get_to_fp32_cuda(GGML_TYPE_BF16);

    ggml_cuda_pool_alloc<nv_bfloat16> tmp[GGML_CUDA_MAX_DEVICES];
    for (size_t i = 0; i < n_backends; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
        tmp[i].pool = &cuda_ctx->pool();
        tmp[i].alloc(ne);

        ggml_cuda_set_device(cuda_ctx->device);
        if (tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) {
            to_bf16(tensors[i]->data, tmp[i].get(), ne, cuda_ctx->stream());
        } else {
            CUDA_CHECK(cudaMemsetAsync(tmp[i].get(), 0, ne * sizeof(nv_bfloat16), cuda_ctx->stream()));
        }
        CUDA_CHECK(cudaGetLastError());
    }

    NCCL_CHECK(ncclGroupStart());
    for (size_t i = 0; i < n_backends; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
        NCCL_CHECK(ncclAllReduce(tmp[i].get(), tmp[i].get(), ne, ncclBfloat16, ncclSum, comm_ctx->comms[i], cuda_ctx->stream()));
    }
    NCCL_CHECK(ncclGroupEnd());

    for (size_t i = 0; i < n_backends; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;

        ggml_cuda_set_device(cuda_ctx->device);
        to_fp32(tmp[i].get(), (float *) tensors[i]->data, ne, cuda_ctx->stream());
        CUDA_CHECK(cudaGetLastError());
    }

    return true;
}
#endif // GGML_USE_NCCL

// Run the internal AR pipeline.  Returns false on unsupported / failed input
// -- the caller decides whether to abort (env-forced) or fall back silently.
static bool ggml_backend_cuda_comm_allreduce_internal(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    GGML_ASSERT(comm_ctx->ar_pipeline != nullptr);

    const size_t n_backends = comm_ctx->backends.size();
    GGML_ASSERT(n_backends == 2);
    GGML_ASSERT(tensors[0] != nullptr);

    const int64_t   ne   = ggml_nelements(tensors[0]);
    const ggml_type type = tensors[0]->type;

    if (type != GGML_TYPE_F32 && type != GGML_TYPE_F16 && type != GGML_TYPE_BF16) {
        GGML_LOG_DEBUG("%s: internal unsupported: type=%d\n", __func__, (int) type);
        return false;
    }

    if (ne == 0) {
        return true;
    }

    for (size_t i = 0; i < n_backends; ++i) {
        if (tensors[i] == nullptr) {
            GGML_LOG_ERROR("%s: internal failed: tensor[%zu] is null\n", __func__, i);
            return false;
        }
        if (ggml_nelements(tensors[i]) != ne || tensors[i]->type != type) {
            GGML_LOG_ERROR("%s: internal failed: tensor[%zu] ne=%" PRId64 " type=%d expected ne=%" PRId64 " type=%d\n",
                           __func__, i, ggml_nelements(tensors[i]), (int) tensors[i]->type, ne, (int) type);
            return false;
        }
        if (!ggml_is_contiguously_allocated(tensors[i])) {
            GGML_LOG_DEBUG("%s: internal unsupported: tensor[%zu] is not contiguously allocated: ne=%" PRId64 " nbytes=%zu packed=%zu type=%d\n",
                           __func__, i, ne, ggml_nbytes(tensors[i]),
                           (size_t) ne * ggml_type_size(type) / ggml_blck_size(type), (int) type);
            return false;
        }
        if (((uintptr_t) tensors[i]->data & 0xF) != 0) {
            GGML_LOG_DEBUG("%s: internal unsupported: tensor[%zu] data pointer is not 16-byte aligned: %p type=%d ne=%" PRId64 "\n",
                           __func__, i, tensors[i]->data, (int) type, ne);
            return false;
        }
        GGML_ASSERT((ggml_nbytes(tensors[i]) & 0xF) == 0);
    }

    return ggml_cuda_ar_allreduce(comm_ctx->ar_pipeline, comm_ctx->backends.data(), tensors);
}

// ---------------------------------------------------------------------------
// Per-call dispatch -- three variants, one per backend.  Each is set as
// comm_ctx->try_allreduce by the matching init step.  Per-call failure
// returns false; the meta backend's generic implementation handles that call.
// ---------------------------------------------------------------------------

#ifdef GGML_USE_NCCL
static bool ggml_backend_cuda_comm_try_allreduce_nccl(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    return ggml_backend_cuda_comm_allreduce_nccl(comm_ctx, tensors);
}
#endif // GGML_USE_NCCL

static bool ggml_backend_cuda_comm_try_allreduce_internal(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    return ggml_backend_cuda_comm_allreduce_internal(comm_ctx, tensors);
}

static bool ggml_backend_cuda_comm_try_allreduce_butterfly(
        ggml_backend_cuda_comm_context *, struct ggml_tensor **) {
    return false;
}

static void ggml_backend_cuda_comm_free(void * comm_ctx_v) {
    if (comm_ctx_v == nullptr) {
        return;
    }
    delete static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
}

// ---------------------------------------------------------------------------
// Init -- chained nccl -> internal -> none.  Each step tries to bring up its
// resource; on failure it warns and recurses into the next step.
// ---------------------------------------------------------------------------
static void ggml_backend_cuda_comm_init_none(ggml_backend_cuda_comm_context * ret) {
    ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_butterfly;
}

static void ggml_backend_cuda_comm_init_internal(ggml_backend_cuda_comm_context * ret) {
    ret->ar_pipeline = ggml_cuda_ar_pipeline_init(ret->dev_ids.data(), ret->dev_ids.size());
    if (ret->ar_pipeline) {
        ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_internal;
        return;
    }

    // Clear sticky CUDA error from the failed init.
    (void) cudaGetLastError();
    GGML_LOG_WARN("internal AllReduce init failed (n_devices != 2?); "
                  "falling back to meta-backend butterfly\n");
    ggml_backend_cuda_comm_init_none(ret);
}

static void ggml_backend_cuda_comm_init_nccl(ggml_backend_cuda_comm_context * ret) {
#ifdef GGML_USE_NCCL
    // Disabling NCCL path when CUDA virtual devices are in use since NCCL requires one distinct physical GPU per rank.
    const ggml_cuda_device_info & info = ggml_cuda_info();
    if (info.device_count > info.physical_device_count) {
        GGML_LOG_WARN("NCCL disabled: virtual devices in use; "
                      "falling back to internal AllReduce\n");
        ggml_backend_cuda_comm_init_internal(ret);
        return;
    }

    const size_t n = ret->dev_ids.size();
    ret->comms.resize(n);
    ncclResult_t rc = ncclCommInitAll(ret->comms.data(), (int) n, ret->dev_ids.data());
    if (rc == ncclSuccess) {
        ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_nccl;
        return;
    }

    ret->comms.clear();
    GGML_LOG_WARN("NCCL init failed (%s); falling back to internal AllReduce\n",
                  ncclGetErrorString(rc));
#else // GGML_USE_NCCL
#ifndef GGML_USE_HIP
    GGML_LOG_WARN("NCCL not compiled in; falling back to internal AllReduce.  "
                  "Recompile with -DGGML_CUDA_NCCL=ON for best multi-GPU performance.\n");
#endif // !GGML_USE_HIP
#endif // GGML_USE_NCCL

    ggml_backend_cuda_comm_init_internal(ret);
}

// Top-level init.  Picks one of the three init paths based on
// GGML_CUDA_ALLREDUCE (or the platform default) and lets the chain handle
// any fallback.  Unrecognised env values warn and fall through to the
// platform default.
static void * ggml_backend_cuda_comm_init(ggml_backend_t * backends, size_t n_backends) {
    for (size_t i = 0; i < n_backends; i++) {
        if (!ggml_backend_is_cuda(backends[i])) {
            return nullptr;
        }
    }

    auto * ret = new ggml_backend_cuda_comm_context;
    ret->backends.assign(backends, backends + n_backends);
    ret->dev_ids.reserve(n_backends);
    for (size_t i = 0; i < n_backends; i++) {
        ret->dev_ids.push_back(static_cast<ggml_backend_cuda_context *>(backends[i]->context)->device);
    }

    const char * env = getenv("GGML_CUDA_ALLREDUCE");
    if (!env) {
        // Platform default: Linux uses NCCL, otherwise (generally Windows) internal
#if defined(__linux__)
        ggml_backend_cuda_comm_init_nccl(ret);
#else
        ggml_backend_cuda_comm_init_internal(ret);
#endif // defined(__linux__)
    } else {
        std::string env_str(env);
        if (env_str == "nccl") {
            ggml_backend_cuda_comm_init_nccl(ret);
        } else if (env_str == "internal") {
            ggml_backend_cuda_comm_init_internal(ret);
        } else if (env_str == "none") {
            ggml_backend_cuda_comm_init_none(ret);
        } else {
            GGML_LOG_WARN("unknown GGML_CUDA_ALLREDUCE value: %s\n", env);
            ggml_backend_cuda_comm_init_none(ret);
        }
    }

    return ret;
}

#ifdef GGML_USE_NCCL
// Builds the communicator with ncclCommInitRank, for the case where each rank is its own
// process. Blocks until all world_size ranks have joined.
static void * ggml_backend_cuda_comm_init_rank(ggml_backend_t backend, int rank, int world_size,
                                               ggml_backend_comm_bootstrap_callback bootstrap_callback, void * bootstrap_callback_data) {
    if (world_size < 1 || rank < 0 || rank >= world_size) {
        GGML_LOG_ERROR("%s: invalid rank %d for world size %d\n", __func__, rank, world_size);
        return nullptr;
    }

    // Every rank sends whether its local checks passed, and rank 0 also sends the NCCL unique id.
    // So all ranks either join together or fail together, and no rank waits in ncclCommInitRank alone.
    struct bootstrap_msg {
        uint8_t      ok;
        ncclUniqueId id;
    };
    bootstrap_msg local;
    memset(&local, 0, sizeof(local));
    local.ok = 1;

    if (!ggml_backend_is_cuda(backend)) {
        GGML_LOG_ERROR("%s: backend is not a CUDA backend\n", __func__);
        local.ok = 0;
    } else {
        // NCCL requires one distinct physical GPU per rank, see ggml_backend_cuda_comm_init_nccl.
        const ggml_cuda_device_info & info = ggml_cuda_info();
        if (info.device_count > info.physical_device_count) {
            GGML_LOG_ERROR("%s: CUDA virtual devices are in use, which NCCL does not support\n", __func__);
            local.ok = 0;
        }
    }
    if (local.ok && rank == 0) {
        const ncclResult_t rc = ncclGetUniqueId(&local.id);
        if (rc != ncclSuccess) {
            GGML_LOG_ERROR("%s: ncclGetUniqueId failed (%s)\n", __func__, ncclGetErrorString(rc));
            local.ok = 0;
        }
    }

    std::vector<bootstrap_msg> all(world_size);
    if (!bootstrap_callback(bootstrap_callback_data, &local, all.data(), sizeof(local))) {
        GGML_LOG_ERROR("%s: bootstrap exchange failed on rank %d\n", __func__, rank);
        return nullptr;
    }
    for (int i = 0; i < world_size; i++) {
        if (!all[i].ok) {
            GGML_LOG_ERROR("%s: rank %d failed its setup checks\n", __func__, i);
            return nullptr;
        }
    }

    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;

    auto * ret = new ggml_backend_cuda_comm_context;
    ret->backends.push_back(backend);
    ret->dev_ids.push_back(cuda_ctx->device);
    ret->world_size = world_size;
    ret->comms.resize(1);
    ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_nccl;

    // On DGX Spark, NCCL picks 64 channels by default, which is slower and uses more memory than 8.
    // NCCL_MAX_CTAS still overrides this.
    ncclConfig_t config = NCCL_CONFIG_INITIALIZER;
    const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_DGX_SPARK) {
        config.maxCTAs = 8;
    }

    ggml_cuda_set_device(cuda_ctx->device);
    const ncclResult_t rc = ncclCommInitRankConfig(&ret->comms[0], world_size, all[0].id, rank, &config);
    if (rc != ncclSuccess) {
        GGML_LOG_ERROR("%s: ncclCommInitRankConfig failed for rank %d/%d (%s)\n",
                       __func__, rank, world_size, ncclGetErrorString(rc));
        ret->comms.clear();
        delete ret;
        return nullptr;
    }

    GGML_LOG_INFO("%s: joined NCCL communicator as rank %d/%d on device %d\n",
                  __func__, rank, world_size, cuda_ctx->device);
    return ret;
}
#endif // GGML_USE_NCCL

// Top-level dispatch -- calls the function pointer chosen by comm_init.
// Returns false to let the meta-backend's butterfly run.
static bool ggml_backend_cuda_comm_allreduce_tensor(void * comm_ctx_v, struct ggml_tensor ** tensors) {
    if (comm_ctx_v == nullptr) {
        return false;
    }
    auto * comm_ctx = static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
    return comm_ctx->try_allreduce(comm_ctx, tensors);
}

// host buffer type

static const char * ggml_backend_cuda_host_buffer_type_name(ggml_backend_buffer_type_t buft) {
    return GGML_CUDA_NAME "_Host";

    GGML_UNUSED(buft);
}

static bool ggml_backend_buft_is_cuda_host(ggml_backend_buffer_type_t buft) {
    return buft->iface.get_name == ggml_backend_cuda_host_buffer_type_name;
}

static void ggml_backend_cuda_host_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    CUDA_CHECK(cudaFreeHost(buffer->context));
}

static void * ggml_cuda_host_malloc(size_t size) {
    if (ggml_cuda_pinned_memory_disabled()) {
        return nullptr;
    }

    void * ptr = nullptr;
    cudaError_t err = cudaMallocHost((void **) &ptr, size);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();
        GGML_LOG_DEBUG("%s: failed to allocate %.2f MiB of pinned memory: %s\n", __func__,
                           size / 1024.0 / 1024.0, cudaGetErrorString(err));
        return nullptr;
    }

    return ptr;
}

static ggml_backend_buffer_t ggml_backend_cuda_host_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    void * ptr = ggml_cuda_host_malloc(size);

    if (ptr == nullptr) {
        // fallback to cpu buffer
        return ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), size);
    }

    ggml_backend_buffer_t buffer = ggml_backend_cpu_buffer_from_ptr(ptr, size);
    buffer->buft = buft;
    buffer->iface.free_buffer = ggml_backend_cuda_host_buffer_free_buffer;

    return buffer;
}

static size_t ggml_backend_cuda_host_buffer_type_get_max_size(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    // very large pinned allocations can fail (e.g. on Windows) and fall back to pageable memory, smaller ones succeed
    return 4ull*1024*1024*1024;
}

ggml_backend_buffer_type_t ggml_backend_cuda_host_buffer_type() {
    static struct ggml_backend_buffer_type ggml_backend_cuda_buffer_type_host = {
        /* .iface    = */ {
            /* .get_name            = */ ggml_backend_cuda_host_buffer_type_name,
            /* .alloc_buffer        = */ ggml_backend_cuda_host_buffer_type_alloc_buffer,
            /* .alloc_buffer_n      = */ NULL,
            /* .get_alignment       = */ ggml_backend_cpu_buffer_type()->iface.get_alignment,
            /* .get_max_size        = */ ggml_backend_cuda_host_buffer_type_get_max_size,
            /* .get_alloc_size      = */ ggml_backend_cpu_buffer_type()->iface.get_alloc_size,
            /* .get_alloc_size_n    = */ NULL,
            /* .is_host             = */ ggml_backend_cpu_buffer_type()->iface.is_host,
        },
        /* .device   = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), 0),
        /* .context  = */ nullptr,
    };

    return &ggml_backend_cuda_buffer_type_host;
}

//static bool ggml_backend_buffer_is_cuda_host(ggml_backend_buffer_t buffer) {
//    return buffer->buft->iface.get_name == ggml_backend_cuda_host_buffer_type_name;
//}

/// kernels

typedef void (*ggml_cuda_op_mul_mat_t)(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream);

static __global__ void k_compute_batched_ptrs(
        const void * src0_as_f16, const void * src1_as_f16, char * dst,
        const void ** ptrs_src, void ** ptrs_dst,
        int64_t ne12, int64_t ne13,
        int64_t ne23,
        size_t  nb02, size_t  nb03,
        size_t  nb12, size_t  nb13,
        size_t  nbd2, size_t  nbd3,
        int64_t r2,   int64_t r3) {
    const int64_t i13 = blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t i12 = blockIdx.y * blockDim.y + threadIdx.y;

    if (i13 >= ne13 || i12 >= ne12) {
        return;
    }

    const int64_t i03 = i13 / r3;
    const int64_t i02 = i12 / r2;

    ptrs_src[0*ne23 + i12 + i13*ne12] = (const char *) src0_as_f16 + i02*nb02 + i03*nb03;
    ptrs_src[1*ne23 + i12 + i13*ne12] = (const char *) src1_as_f16 + i12*nb12 + i13*nb13;
    ptrs_dst[0*ne23 + i12 + i13*ne12] = (      char *)         dst + i12*nbd2 + i13*nbd3;
}

// Type traits for mapping ggml types to CUDA/cuBLAS types
template<ggml_type T>
struct batched_mul_mat_traits;

template<>
struct batched_mul_mat_traits<GGML_TYPE_F32> {
    using cuda_type = float;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_32F;
    static inline const cudaDataType_t data_type = CUDA_R_32F;
    static inline const ggml_type ggml_type_val = GGML_TYPE_F32;
    static inline const float alpha = 1.0f;
    static inline const float beta = 0.0f;
    static inline const void* get_alpha() { static const float val = alpha; return &val; }
    static inline const void* get_beta() { static const float val = beta; return &val; }
    static inline auto convert(ggml_type src_type) { return ggml_get_to_fp32_cuda(src_type); }
    static inline auto convert_nc(ggml_type src_type) { return ggml_get_to_fp32_nc_cuda(src_type); }
};

template<>
struct batched_mul_mat_traits<GGML_TYPE_BF16> {
    using cuda_type = nv_bfloat16;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_32F;
    static inline const cudaDataType_t data_type = CUDA_R_16BF;
    static inline const ggml_type ggml_type_val = GGML_TYPE_BF16;
    static inline const float alpha = 1.0f;
    static inline const float beta = 0.0f;
    static inline const void* get_alpha() { static const float val = alpha; return &val; }
    static inline const void* get_beta() { static const float val = beta; return &val; }
    static inline auto convert(ggml_type src_type) { return ggml_get_to_bf16_cuda(src_type); }
    static inline auto convert_nc(ggml_type src_type) { return ggml_get_to_bf16_nc_cuda(src_type); }
};

template<>
struct batched_mul_mat_traits<GGML_TYPE_F16> {
    using cuda_type = half;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_16F;
    static inline const cudaDataType_t data_type = CUDA_R_16F;
    static inline const ggml_type ggml_type_val = GGML_TYPE_F16;
    static inline const half alpha = 1.0;
    static inline const half beta = 0.0;
    static inline const void* get_alpha() { static const half val = alpha; return &val; }
    static inline const void* get_beta() { static const half val = beta; return &val; }
    static inline auto convert(ggml_type src_type) { return ggml_get_to_fp16_cuda(src_type); }
    static inline auto convert_nc(ggml_type src_type) { return ggml_get_to_fp16_nc_cuda(src_type); }
};

// F16 GEMM output handed to a consumer that reads F16 (the HC stream mix): set around one ggml_cuda_mul_mat call.
// The F16 cuBLAS path of `dst` writes its F16 result to `buf` and skips the F32 conversion (done = true); every other
// path ignores it and writes the F32 dst.
struct ggml_cuda_cublas_f16_out {
    const ggml_tensor * dst  = nullptr;
    half *              buf  = nullptr;
    bool                done = false;
};
static thread_local ggml_cuda_cublas_f16_out g_cublas_f16_out;

template<ggml_type compute_type>
static void ggml_cuda_mul_mat_cublas_impl(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    using traits = batched_mul_mat_traits<compute_type>;
    using cuda_t = typename traits::cuda_type;

    // F32 chunks can have padding between rows to preserve the original destination stride.
    GGML_ASSERT(ggml_is_contiguous(dst) ||
        (compute_type == GGML_TYPE_F32 && ggml_is_contiguous_1(dst)));

    GGML_TENSOR_BINARY_OP_LOCALS

    const int64_t ldc = nb1 / sizeof(float);
    const int64_t ne_dst = ggml_nelements(dst);
    cudaStream_t main_stream = ctx.stream();
    cublasHandle_t cublas_h = ctx.cublas_handle();

    const size_t src0_ts = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == src0_ts);
    int64_t s01 = nb01 / src0_ts;
    int64_t s02 = nb02 / src0_ts;
    int64_t s03 = nb03 / src0_ts;

    const size_t src1_ts = ggml_type_size(src1->type);
    GGML_ASSERT(nb10 == src1_ts);
    int64_t s11 = nb11 / src1_ts;
    int64_t s12 = nb12 / src1_ts;
    int64_t s13 = nb13 / src1_ts;

    float * dst_ddf = (float *) dst->data;

    const cuda_t * src0_ptr = nullptr;
    const cuda_t * src1_ptr = nullptr;

    ggml_cuda_pool_alloc<cuda_t> src0_alloc(ctx.pool());
    ggml_cuda_pool_alloc<cuda_t> src1_alloc(ctx.pool());

    bool is_src0_cont_2 = ggml_is_contiguous_2(src0);
    bool is_src1_cont_2 = ggml_is_contiguous_2(src1);

    if (src0->type == compute_type) {
        src0_ptr = (const cuda_t *) src0->data;
    } else {
        src0_alloc.alloc(ggml_nelements(src0));

        if (ggml_is_contiguously_allocated(src0)) {
            const auto convert_func = traits::convert(src0->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src0->data, src0_alloc.get(), ggml_nelements(src0), main_stream);
            const size_t src0_bs = ggml_blck_size(src0->type);
            s01 *= src0_bs;
            s02 *= src0_bs;
            s03 *= src0_bs;
        } else {
            const auto convert_func = traits::convert_nc(src0->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src0->data, src0_alloc.get(), ne00, ne01, ne02, ne03, s01, s02, s03, main_stream);
            s01 = ne00;
            s02 = ne01*s01;
            s03 = ne02*s02;
            is_src0_cont_2 = true;
        }
        src0_ptr = src0_alloc.get();
    }

    // the BLAS staging copy of src1 that its producer (HC combine + norm) wrote with the RNE cast of the conversion below
    const uint16_t * src1_staged = compute_type == GGML_TYPE_F16 && src1->type == GGML_TYPE_F32 && ggml_is_contiguously_allocated(src1) ?
        ggml_cuda_mmb_blas_f16_lookup(ctx, src1) : nullptr;

    if (src1->type == compute_type) {
        src1_ptr = (const cuda_t *) src1->data;
    } else if (src1_staged) {
        src1_ptr = (const cuda_t *) src1_staged;
    } else {
        src1_alloc.alloc(ggml_nelements(src1));

        if (ggml_is_contiguously_allocated(src1)) {
            const auto convert_func = traits::convert(src1->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src1->data, src1_alloc.get(), ggml_nelements(src1), main_stream);
            const size_t src1_bs = ggml_blck_size(src1->type);
            s11 *= src1_bs;
            s12 *= src1_bs;
            s13 *= src1_bs;
        } else {
            const auto convert_func = traits::convert_nc(src1->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src1->data, src1_alloc.get(), ne10, ne11, ne12, ne13, s11, s12, s13, main_stream);
            s11 = ne10;
            s12 = ne11*s11;
            s13 = ne12*s12;
            is_src1_cont_2 = true;
        }
        src1_ptr = src1_alloc.get();
    }

    ggml_cuda_pool_alloc<cuda_t> dst_temp(ctx.pool());
    char * dst_ptr;
    half * f16_out = nullptr;   // g_cublas_f16_out.buf when this call serves it
    size_t nbd2 = dst->nb[2];
    size_t nbd3 = dst->nb[3];

    cublasComputeType_t cu_compute_type = traits::compute_type;
    cudaDataType_t cu_data_type = traits::data_type;
    cudaDataType_t cu_data_type_a = traits::data_type;
    cudaDataType_t cu_data_type_b = traits::data_type;
    const void * alpha = traits::get_alpha();
    const void * beta = traits::get_beta();

    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    bool prefer_f32_output = false;
    if (compute_type == GGML_TYPE_F16) {
        prefer_f32_output = cc == GGML_CUDA_CC_VOLTA || GGML_CUDA_CC_IS_RDNA4(cc) || GGML_CUDA_CC_IS_CDNA(cc);
    } else if (compute_type == GGML_TYPE_BF16) {
        prefer_f32_output = !GGML_CUDA_CC_IS_RDNA3(cc) && !GGML_CUDA_CC_IS_RDNA4_M(cc) && !GGML_CUDA_CC_IS_CDNA(cc);
    }

    if (prefer_f32_output) {
        dst_ptr = (char *) dst_ddf;
        cu_compute_type = batched_mul_mat_traits<GGML_TYPE_F32>::compute_type;
        cu_data_type = batched_mul_mat_traits<GGML_TYPE_F32>::data_type;
        alpha = batched_mul_mat_traits<GGML_TYPE_F32>::get_alpha();
        beta = batched_mul_mat_traits<GGML_TYPE_F32>::get_beta();
    } else {
        if constexpr (compute_type == GGML_TYPE_F32) {
            dst_ptr = (char *) dst_ddf;  // Direct F32 output
        } else {
            if constexpr (compute_type == GGML_TYPE_F16) {
                if (g_cublas_f16_out.dst == dst && ne12 == 1 && ne13 == 1 && ggml_is_contiguous(dst)) {
                    f16_out = g_cublas_f16_out.buf;
                }
            }
            dst_ptr = f16_out ? (char *) f16_out : (char *) dst_temp.alloc(ne_dst);
            nbd2 /= sizeof(float) / sizeof(cuda_t);
            nbd3 /= sizeof(float) / sizeof(cuda_t);
        }
    }

    GGML_ASSERT(ne12 % ne02 == 0);
    GGML_ASSERT(ne13 % ne03 == 0);

    // broadcast factors
    const int64_t r2 = ne12/ne02;
    const int64_t r3 = ne13/ne03;

    // Theoretically cublasGemmStridedBatchedEx would always work, even for a single matrix.
    // However, for some old NVIDIA and AMD GPUs the strided/Ex GEMM is much slower,
    //     probably because the internal kernel selection logic is suboptimal.
    if (compute_type == GGML_TYPE_F32 && ne12 == 1 && ne13 == 1) {
        CUBLAS_CHECK(
            cublasSgemm(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                    ne01, ne11, ne10,
                    (const float *) alpha, (const float *) src0_ptr, s01,
                                           (const float *) src1_ptr, s11,
                    (const float *) beta,  (float       *)  dst_ptr, ldc));
    } else if (ne12 == 1 && ne13 == 1) {
        CUBLAS_CHECK(
            cublasGemmEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                    ne01, ne11, ne10,
                    alpha, src0_ptr, cu_data_type_a, s01,
                           src1_ptr, cu_data_type_b, s11,
                    beta,   dst_ptr, cu_data_type,   ldc,
                    cu_compute_type,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    } else if (r2 == 1 && r3 == 1 && is_src0_cont_2 && is_src1_cont_2) {
        // with a [0, 2, 1, 3] perm. and ne02==1 the matrix strides need to be determined from dim 3:
        const int64_t sma = ne02 == 1 ? s03 : s02;
        const int64_t smb = ne12 == 1 ? s13 : s12;

        // there is no broadcast and src0, src1 are contiguous across dims 2, 3
        // use cublasGemmStridedBatchedEx
        CUBLAS_CHECK(
        cublasGemmStridedBatchedEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                ne01, ne11, ne10,
                alpha, src0_ptr, cu_data_type_a, s01, sma,     // strideA
                       src1_ptr, cu_data_type_b, s11, smb,     // strideB
                beta,   dst_ptr, cu_data_type,   ldc, ne1*ldc, // strideC
                ne12*ne13,
                cu_compute_type,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    } else {
        // use cublasGemmBatchedEx
        const int64_t ne23 = ne12*ne13;

        ggml_cuda_pool_alloc<const void *> ptrs_src(ctx.pool(), 2*ne23);
        ggml_cuda_pool_alloc<      void *> ptrs_dst(ctx.pool(), 1*ne23);

        const size_t src_type_size = sizeof(cuda_t);

        const int threads_x = 16;
        const int threads_y = 16;
        const dim3 block_dims(threads_x, threads_y);

        const dim3 grid_dims(
            (ne13 + threads_x - 1) / threads_x,
            (ne12 + threads_y - 1) / threads_y
        );
        k_compute_batched_ptrs<<<grid_dims, block_dims, 0, main_stream>>>(
                src0_ptr, src1_ptr, dst_ptr,
                ptrs_src.get(), ptrs_dst.get(),
                ne12, ne13,
                ne23,
                s02*src_type_size, s03*src_type_size,
                s12*src_type_size, s13*src_type_size,
                nbd2, nbd3,
                r2, r3);

        CUDA_CHECK(cudaGetLastError());

        CUBLAS_CHECK(
        cublasGemmBatchedEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                ne01, ne11, ne10,
                alpha, (const void **) (ptrs_src.get() + 0*ne23), cu_data_type_a, s01,
                       (const void **) (ptrs_src.get() + 1*ne23), cu_data_type_b, s11,
                beta,  (      void **) (ptrs_dst.get() + 0*ne23), cu_data_type,   ldc,
                ne23,
                cu_compute_type,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }

    // Convert output back to F32 if needed
    if (f16_out) {
        g_cublas_f16_out.done = true;
    } else if (cu_data_type != CUDA_R_32F) {
        const to_fp32_cuda_t to_fp32_cuda = ggml_get_to_fp32_cuda(traits::ggml_type_val);
        to_fp32_cuda(dst_temp.get(), dst_ddf, ne_dst, main_stream);
    }
}

static void ggml_cuda_mul_mat_cublas(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_ASSERT(!ggml_cuda_mmb_q4k_tile_packed(src0));
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    const ggml_prec prec = ggml_prec_get_acc(dst);
    ggml_type compute_type = src0->type;
    if (ggml_is_quantized(compute_type) || compute_type == GGML_TYPE_F8_E4M3) {
        compute_type = fast_fp16_hardware_available(cc) ? GGML_TYPE_F16 : GGML_TYPE_F32;
    } else if (compute_type == GGML_TYPE_F16 && !fast_fp16_hardware_available(cc)) {
        compute_type = GGML_TYPE_F32;
    } else if (compute_type == GGML_TYPE_BF16 && !fast_bf16_hardware_available(cc)) {
        if (GGML_CUDA_CC_IS_AMD(cc) && src1->ne[1] > 32) {
            compute_type = GGML_TYPE_F32;
        }
        if (GGML_CUDA_CC_IS_NVIDIA(cc) && src1->ne[1] > (cc >= GGML_CUDA_CC_VOLTA ? 8 : 128)) {
            compute_type = GGML_TYPE_F32;
        }
    }
    // F16 is the only compute type that can not satisfy a request for BF16
    if (prec == GGML_PREC_BF16 && compute_type == GGML_TYPE_F16) {
        compute_type = fast_bf16_hardware_available(cc) ? GGML_TYPE_BF16 : GGML_TYPE_F32;
    } else if (prec == GGML_PREC_F32) {
        compute_type = GGML_TYPE_F32;
    }

    const char * env_c = getenv("GGML_CUDA_CUBLAS_COMPUTE_TYPE");
    if (env_c != nullptr) {
        std::string env_cpp = env_c;
        for (char & c : env_cpp) {
            c = std::tolower(c);
        }
        if (env_cpp == "f32" || env_cpp == "fp32") {
            compute_type = GGML_TYPE_F32;
        } else if (env_cpp == "f16" || env_cpp == "fp16") {
            compute_type = GGML_TYPE_F16;
        } else if (env_cpp == "bf16") {
            compute_type = GGML_TYPE_BF16;
        } else if (env_cpp != "auto") {
            GGML_LOG_WARN("%s: unknown value for GGML_CUDA_CUBLAS_COMPUTE_TYPE: %s", __func__, env_cpp.c_str());
        }
    }

    constexpr size_t max_src0_convert_size = 512ull * 1024 * 1024;
    const size_t src0_f32_size = ggml_nelements(src0) * sizeof(float);

    if (compute_type == GGML_TYPE_F32 &&
            (src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16) &&
            src0_f32_size > max_src0_convert_size) {
        const size_t f32_row_size = src0_f32_size / src0->ne[1];
        const int64_t rows_per_chunk = std::max<int64_t>(1, (int64_t) (max_src0_convert_size / f32_row_size));

        if (rows_per_chunk < src0->ne[1]) {
            ggml_tensor src0_chunk = *src0;
            ggml_tensor dst_chunk = *dst;

            for (int64_t i01 = 0; i01 < src0->ne[1]; i01 += rows_per_chunk) {
                src0_chunk.ne[1] = std::min(rows_per_chunk, src0->ne[1] - i01);
                src0_chunk.data = (char *) src0->data + i01*src0->nb[1];

                dst_chunk.ne[0] = src0_chunk.ne[1];
                dst_chunk.data = (char *) dst->data + i01*dst->nb[0];

                ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F32>(ctx, &src0_chunk, src1, &dst_chunk);
            }
            return;
        }
    }

    switch (compute_type) {
        case GGML_TYPE_F32:
            ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F32>(ctx, src0, src1, dst);
            break;
        case GGML_TYPE_BF16:
            ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_BF16>(ctx, src0, src1, dst);
            break;
        case GGML_TYPE_F16:
            ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F16>(ctx, src0, src1, dst);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

static bool ggml_cuda_should_fuse_mul_mat(const ggml_tensor * ffn_up,
                                          const ggml_tensor * ffn_gate,
                                          const ggml_tensor * glu,
                                          const ggml_tensor * ffn_up_bias = nullptr,
                                          const ggml_tensor * ffn_gate_bias = nullptr,
                                          const ggml_tensor * ffn_up_scale = nullptr,
                                          const ggml_tensor * ffn_gate_scale = nullptr) {
    const bool has_bias = ffn_up_bias != nullptr || ffn_gate_bias != nullptr;
    const bool has_scale = ffn_up_scale != nullptr || ffn_gate_scale != nullptr;

    if (has_bias && (!ffn_up_bias || !ffn_gate_bias)) {
        return false;
    }
    if (has_scale && (!ffn_up_scale || !ffn_gate_scale)) {
        return false;
    }

    if (ggml_cuda_mmb_dq_packed(ffn_up->src[0]) || ggml_cuda_mmb_dq_packed(ffn_gate->src[0])) {
        return false;   // in-place packed layout: stock fused gate/up kernels cannot read it
    }
    if (ggml_cuda_mmb_q4k_tile_packed(ffn_up->src[0]) || ggml_cuda_mmb_q4k_tile_packed(ffn_gate->src[0])) {
        const int64_t nrows = ggml_nrows(ffn_up->src[1]);
        if (has_bias || has_scale || (nrows > 2 && nrows <= 32) ||
                !ggml_cuda_mmb_q4k_tile_glu_ok(ffn_gate->src[0], ffn_up->src[0], ffn_up->src[1], glu)) {
            return false;
        }
    }

    const bool is_mul_mat     = ffn_up->op == GGML_OP_MUL_MAT     && ffn_gate->op == GGML_OP_MUL_MAT     && glu->op == GGML_OP_GLU;
    const bool is_mul_mat_id  = ffn_up->op == GGML_OP_MUL_MAT_ID  && ffn_gate->op == GGML_OP_MUL_MAT_ID  && glu->op == GGML_OP_GLU;

    GGML_ASSERT(ffn_up && ffn_gate && glu);

    if (!is_mul_mat && !is_mul_mat_id) {
        return false;
    }

    const ggml_op expected_bias_op = is_mul_mat ? GGML_OP_ADD : GGML_OP_ADD_ID;
    const ggml_tensor * ffn_up_bias_src   = has_scale ? ffn_up_scale   : ffn_up;
    const ggml_tensor * ffn_gate_bias_src = has_scale ? ffn_gate_scale : ffn_gate;
    const ggml_tensor * ffn_up_out        = has_bias ? ffn_up_bias     : ffn_up_bias_src;
    const ggml_tensor * ffn_gate_out      = has_bias ? ffn_gate_bias   : ffn_gate_bias_src;

    if (glu->src[0] != ffn_gate_out || glu->src[1] != ffn_up_out) {
        return false;
    }

    if (has_scale) {
        if (ffn_up_scale->op != GGML_OP_MUL || ffn_gate_scale->op != GGML_OP_MUL) {
            return false;
        }
        const bool up_has_mm   = ffn_up_scale->src[0] == ffn_up || ffn_up_scale->src[1] == ffn_up;
        const bool gate_has_mm = ffn_gate_scale->src[0] == ffn_gate || ffn_gate_scale->src[1] == ffn_gate;
        if (!up_has_mm || !gate_has_mm) {
            return false;
        }
    }

    if (has_bias) {
        if (ffn_up_bias->op != expected_bias_op || ffn_gate_bias->op != expected_bias_op) {
            return false;
        }

        if (expected_bias_op == GGML_OP_ADD) {
            const bool up_has_mul   = ffn_up_bias->src[0] == ffn_up_bias_src || ffn_up_bias->src[1] == ffn_up_bias_src;
            const bool gate_has_mul = ffn_gate_bias->src[0] == ffn_gate_bias_src || ffn_gate_bias->src[1] == ffn_gate_bias_src;
            if (!up_has_mul || !gate_has_mul) {
                return false;
            }
        } else { // GGML_OP_ADD_ID
            if (ffn_up_bias->src[0] != ffn_up_bias_src || ffn_gate_bias->src[0] != ffn_gate_bias_src) {
                return false;
            }
            if (ffn_up_bias->src[2] != ffn_up->src[2] || ffn_gate_bias->src[2] != ffn_gate->src[2]) {
                return false;
            }
        }
    }

    if (ffn_up->src[0]->type != ffn_gate->src[0]->type || !ggml_are_same_shape(ffn_up->src[0], ffn_gate->src[0]) ||
        !ggml_are_same_stride(ffn_up->src[0], ffn_gate->src[0])) {
        return false;
    }

    if (ffn_up->src[1] != ffn_gate->src[1]) {
        return false;
    }

    if (is_mul_mat_id && ffn_up->src[2] != ffn_gate->src[2]) {
        return false;
    }

    static constexpr std::array<ggml_glu_op, 4> valid_glu_ops = { GGML_GLU_OP_SWIGLU, GGML_GLU_OP_GEGLU, GGML_GLU_OP_SWIGLU_OAI, GGML_GLU_OP_SWIGLU_CLAMP };

    if (std::find(valid_glu_ops.begin(), valid_glu_ops.end(), ggml_get_glu_op(glu)) == valid_glu_ops.end()) {
        return false;
    }

    if (const bool swapped = ggml_get_op_params_i32(glu, 1); swapped) {
        return false;
    }

    return true;
}

static bool ggml_cuda_should_fuse_mul_mat_vec_f(const ggml_tensor * tensor, const ggml_tensor * gate = nullptr) {
    ggml_tensor *       src0 = tensor->src[0];
    ggml_tensor *       src1 = tensor->src[1];
    const ggml_tensor * dst  = tensor;

    const bool is_mul_mat_id = tensor->op == GGML_OP_MUL_MAT_ID;

    bool use_mul_mat_vec_f =
        (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16 ||
         src0->type == GGML_TYPE_F8_E4M3) &&
        src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32;

    const int cc        = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    use_mul_mat_vec_f = use_mul_mat_vec_f && ggml_cuda_should_use_mmvf(src0, cc, warp_size, is_mul_mat_id ? src1->ne[2] : src1->ne[1]);

    if (gate && !ggml_cuda_should_use_mmvf(gate->src[0], cc, warp_size, is_mul_mat_id ? src1->ne[2] : src1->ne[1])) {
        return false;
    }

    //we only support fusion for ncols_dst = 1
    if (tensor->op == GGML_OP_MUL_MAT && dst->ne[1] != 1) {
        return false;
    }

    if (tensor->op == GGML_OP_MUL_MAT_ID && dst->ne[2] != 1) {
        return false;
    }


    return use_mul_mat_vec_f;
}

static bool ggml_cuda_should_fuse_mul_mat_vec_q(const ggml_tensor * tensor) {
    ggml_tensor *       src0 = tensor->src[0];
    ggml_tensor *       src1 = tensor->src[1];
    const ggml_tensor * dst  = tensor;

    const bool bad_padding_clear = ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
                                   ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) &&
                                   src0->view_src;

    if (ggml_cuda_mmb_dq_packed(src0) || ggml_cuda_mmb_q4k_tile_packed(src0)) {
        return false;   // in-place packed layout
    }

    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    bool use_mul_mat_vec_q = ggml_cuda_should_use_mmvq(src0->type, cc, src1->ne[1], src0->ne[1], src0->ne[0]) && !bad_padding_clear &&
                             src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32;
    if (ggml_cuda_mmb_r2_packed(src0)) {
        return false;   // repacked in place (MMB_DOWN_R2 / MMB_GLU_R2): MMVQ cannot read it
    }

    // fusion is not universally faster on Pascal
    if (cc < GGML_CUDA_CC_VOLTA) {
        return false;
    }
    //we only support fusion for ncols_dst = 1
    if (tensor->op == GGML_OP_MUL_MAT && dst->ne[1] != 1) {
        return false;
    }

    if (tensor->op == GGML_OP_MUL_MAT_ID && dst->ne[2] > get_mmvq_mmid_max_batch(src0->type, cc)) {
        return false;
    }

    // do not fuse the matmuls that few-row MMQ takes in ggml_cuda_mul_mat_id
    if (tensor->op == GGML_OP_MUL_MAT_ID && ggml_cuda_should_use_mmq_few(src0, src1, tensor->src[2], cc)) {
        return false;
    }

    return use_mul_mat_vec_q;
}

static bool ggml_cuda_match_shared_expert(const ggml_cgraph * graph, int routed_idx, int shared_idx) {
    if (routed_idx + 2 >= graph->n_nodes || shared_idx + 2 >= graph->n_nodes || shared_idx < routed_idx + 3) {
        return false;
    }
    const int nodes[] = { routed_idx, routed_idx + 1, routed_idx + 2, shared_idx, shared_idx + 1, shared_idx + 2 };
    const ggml_op ops[] = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU,
                           GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU };
    const int outputs[] = { routed_idx + 2, shared_idx + 2 };
    if (!ggml_can_fuse_subgraph_ext(graph, nodes, 6, ops, outputs, 2)) {
        return false;
    }

    const ggml_tensor * routed = graph->nodes[routed_idx + 2];
    const ggml_tensor * shared = graph->nodes[shared_idx + 2];
    const ggml_tensor * gate = routed->src[0];
    const ggml_tensor * up = routed->src[1];
    const ggml_tensor * shared_gate = shared->src[0];
    const ggml_tensor * shared_up = shared->src[1];
    const auto is_pair = [&](const ggml_tensor * a, const ggml_tensor * b, int idx) {
        return (a == graph->nodes[idx] && b == graph->nodes[idx + 1]) ||
               (b == graph->nodes[idx] && a == graph->nodes[idx + 1]);
    };
    // only batch-size independent checks here: graph_optimize must produce the same graph topology for every ubatch
    // size, otherwise ggml-alloc has to re-reserve (and the scheduler to synchronize) at runtime.
    // the MMVQ batch size check is done in ggml_cuda_try_fuse
    if (!is_pair(gate, up, routed_idx) || !is_pair(shared_gate, shared_up, shared_idx) ||
            ggml_cuda_mmb_q4k_tile_packed(shared_up->src[0]) || ggml_cuda_mmb_q4k_tile_packed(shared_gate->src[0]) ||
            !ggml_cuda_should_fuse_mul_mat(up, gate, routed) ||
            !ggml_cuda_should_fuse_mul_mat(shared_up, shared_gate, shared) ||
            !up->src[0]->buffer ||
            !ggml_is_quantized(up->src[0]->type)) {
        return false;
    }
    const ggml_tensor * input = up->src[1];
    const ggml_tensor * weight = up->src[0];
    const ggml_tensor * shared_weight = shared_up->src[0];
    if (input->op != GGML_OP_RESHAPE || input->src[0] != shared_up->src[1] ||
            input->ne[1] != 1 || input->ne[3] != 1 || !ggml_is_contiguous(input) ||
            !ggml_is_contiguous(shared_up->src[1]) || !ggml_is_matrix(shared_up->src[1]) ||
            weight->type != shared_weight->type || weight->ne[0] != shared_weight->ne[0] ||
            weight->ne[1] != shared_weight->ne[1] || weight->nb[1] != shared_weight->nb[1] || weight->ne[3] != 1 ||
            !ggml_is_matrix(shared_weight) || !ggml_is_contiguous(shared_weight) ||
            !ggml_is_contiguous(shared_gate->src[0]) || !ggml_is_contiguous(routed) || !ggml_is_contiguous(shared)) {
        return false;
    }
    if (shared_weight->op != GGML_OP_NONE || shared_gate->src[0]->op != GGML_OP_NONE ||
            ggml_get_glu_op(routed) != ggml_get_glu_op(shared) ||
            ggml_get_op_params_f32(routed, 3) != ggml_get_op_params_f32(shared, 3)) {
        return false;
    }
    return true;
}

// The weight scale that scale_node (MUL) applies to the output of mm_node (MUL_MAT), or nullptr.
// Shared by ggml_cuda_try_fuse and graph_optimize so that both accept the same patterns.
static const ggml_tensor * ggml_cuda_get_mul_mat_scale(const ggml_tensor * scale_node, const ggml_tensor * mm_node) {
    const bool scale_lhs_mm = scale_node->src[0] == mm_node;
    const bool scale_rhs_mm = scale_node->src[1] == mm_node;
    if (!scale_lhs_mm && !scale_rhs_mm) {
        return nullptr;
    }

    const ggml_tensor * scale = scale_lhs_mm ? scale_node->src[1] : scale_node->src[0];
    if ((mm_node->src[0]->type != GGML_TYPE_NVFP4 && mm_node->src[0]->type != GGML_TYPE_F8_E4M3) || scale_node->type != GGML_TYPE_F32 ||
            scale->type != GGML_TYPE_F32 || !ggml_is_contiguous(scale) || ggml_nelements(scale) != 1 ||
            !ggml_are_same_shape(scale_node, mm_node)) {
        return nullptr;
    }

    return scale;
}

// The same for MUL_MAT_ID with one scale per expert: RESHAPE, REPEAT and GET_ROWS (by the ids) of the scales, then the MUL.
static const ggml_tensor * ggml_cuda_get_mul_mat_id_scale(const ggml_tensor * reshape, const ggml_tensor * repeat, const ggml_tensor * getrows,
        const ggml_tensor * scale_node, const ggml_tensor * mm_node) {
    if (repeat->src[0] != reshape || getrows->src[0] != repeat || getrows->src[1] != mm_node->src[2]) {
        return nullptr;
    }
    if (!((scale_node->src[0] == mm_node && scale_node->src[1] == getrows) ||
            (scale_node->src[0] == getrows && scale_node->src[1] == mm_node))) {
        return nullptr;
    }

    const ggml_tensor * scale = reshape->src[0];
    if ((mm_node->src[0]->type != GGML_TYPE_NVFP4 && mm_node->src[0]->type != GGML_TYPE_F8_E4M3) || scale_node->type != GGML_TYPE_F32 ||
            scale->type != GGML_TYPE_F32 || !ggml_is_contiguous(scale) || ggml_nelements(scale) != mm_node->src[0]->ne[2] ||
            !ggml_are_same_shape(scale_node, mm_node)) {
        return nullptr;
    }

    return scale;
}

// Buffer- and batch-size independent, so graph_optimize produces the same graph topology for every ubatch size (see #29986).
// up_scale/gate_scale: the MUL nodes that apply the NVFP4 weight scales (per tensor or per expert) between the MUL_MATs and the GLU.
static bool ggml_cuda_mul_mat_q_fusion_matches(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu, const int device,
        const ggml_tensor * up_scale = nullptr, const ggml_tensor * gate_scale = nullptr) {
    const ggml_tensor * x_up = up->src[0];
    const ggml_tensor * y    = up->src[1];

    if ((up->op != GGML_OP_MUL_MAT && up->op != GGML_OP_MUL_MAT_ID) || !ggml_cuda_mmq_fusion_supported(x_up->type) || y->type != GGML_TYPE_F32) {
        return false;
    }

    // The fused kernel is only compiled for weights whose rows fill whole tiles (no fallback).
    if (ggml_cuda_mmq_needs_fallback(x_up->ne[1])) {
        return false;
    }

    if (ggml_cuda_mmb_q4k_tile_packed(up->src[0]) || ggml_cuda_mmb_q4k_tile_packed(gate->src[0])) {
        return false;
    }

    if (!ggml_cuda_should_fuse_mul_mat(up, gate, glu, nullptr, nullptr, up_scale, gate_scale)) {
        return false;
    }

    // The fused kernel runs both MUL_MATs at one src1 precision, see ggml_cuda_mul_mat_q.
    if (ggml_prec_get_src(up, 1) != ggml_prec_get_src(gate, 1)) {
        return false;
    }

    // The fused write-back applies SWIGLU_OAI with the default alpha and limit of ggml_cuda_op_swiglu_oai_single.
    if (ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU_OAI && (ggml_get_op_params_f32(glu, 2) != 1.702f || ggml_get_op_params_f32(glu, 3) != 7.0f)) {
        return false;
    }

    // NVIDIA only: the fused write-back relies on the MMA accumulator layout.
    return turing_mma_available(ggml_cuda_info().devices[device].cc);
}

static bool ggml_cuda_should_fuse_mul_mat_q(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu,
        const ggml_tensor * up_scale = nullptr, const ggml_tensor * gate_scale = nullptr) {
    // A hinted matmul can be fused, but its unfused path may be faster (e.g. FWHT for GGML_HINT_SRC0_IS_HADAMARD).
    if (ggml_get_op_params_i32(up, 1) != GGML_HINT_NONE || ggml_get_op_params_i32(gate, 1) != GGML_HINT_NONE) {
        return false;
    }

    // The padding of a compute-buffer weight that is a view cannot be cleared, see ggml_cuda_mul_mat.
    const auto bad_padding_clear = [](const ggml_tensor * x) {
        return ggml_backend_buffer_get_usage(x->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
            ggml_nbytes(x) != ggml_backend_buffer_get_alloc_size(x->buffer, x) && x->view_src;
    };
    const int device = ggml_cuda_get_device();
    if (!ggml_cuda_mul_mat_q_fusion_matches(up, gate, glu, device, up_scale, gate_scale) || bad_padding_clear(up->src[0]) || bad_padding_clear(gate->src[0])) {
        return false;
    }

    // The batch size checks are done here, not in ggml_cuda_mul_mat_q_fusion_matches.
    const ggml_tensor * x_up = up->src[0];
    const ggml_tensor * y    = up->src[1];
    const int           cc   = ggml_cuda_info().devices[device].cc;

    // For MUL_MAT_ID: the MMVQ/MMQ choice of ggml_cuda_mul_mat_id, with the nominal tiles of all experts (the per-expert token counts are only known on the GPU).
    const bool    is_id     = up->op == GGML_OP_MUL_MAT_ID;
    const int64_t ncols     = is_id ? y->ne[2]    : y->ne[1];
    const int64_t nchannels = is_id ? x_up->ne[2] : y->ne[2]*y->ne[3];
    const bool    use_mmvq  = is_id ? ncols <= get_mmvq_mmid_max_batch(x_up->type, cc) : ggml_cuda_should_use_mmvq(x_up->type, cc, ncols, x_up->ne[1], x_up->ne[0]);
    // do not fuse the matmuls that few-row MMQ takes in ggml_cuda_mul_mat; for MUL_MAT_ID the fused MMQ keeps the expert gate and up
    if (!is_id && ggml_cuda_should_use_mmq_few(x_up, y, nullptr, cc)) {
        return false;
    }
    if (use_mmvq || !ggml_cuda_should_use_mmq(x_up->type, cc, ncols, /*n_experts =*/ is_id ? x_up->ne[2] : 0)) {
        return false;
    }

    // The fused kernel needs one block per tile (no stream-k split), so only fuse if the tiling is efficient.
    return ggml_cuda_mmq_fusion_is_efficient(x_up->type, ggml_prec_get_src(up, 1), x_up->ne[1], ncols, nchannels, device);
}

static void ggml_cuda_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_TENSOR_BINARY_OP_LOCALS

    if (ggml_cuda_op_mul_mat_use_fwht(dst) && ggml_cuda_op_fwht(ctx, src1, dst)) {
        return;
    }

    if (ggml_cuda_mmb_q4k_tile_packed(src0)) {   // tile-repacked Q4_K layout: use only tile-aware kernels
        ggml_cuda_mmb_q4k_tile_mul_mat(ctx, src0, src1, dst);
        return;
    }

    if (ggml_cuda_mmb_dq_packed(src0)) {   // MMB_DENSE_R2: use only packed-aware kernels
        // gfx1151 (2026-10-30): rows 2-4 gained 10-18%; row 8 regressed. Recheck before raising the cutoff.
        static const int dq_mmvq_max = [] {
            const char * env = getenv("GGML_CUDA_DQ_MMVQ_MAX");
            return env ? std::max(0, std::min(atoi(env), MMVQ_MAX_BATCH_SIZE)) : 4;
        }();
        if (ggml_cuda_mmb_supported_mm(ctx, src0, src1, dst)) {
            ggml_cuda_mul_mat_mmb(ctx, src0, src1, dst);
        } else if (dst->op == GGML_OP_MUL_MAT && dst->src[0] == src0 && dst->src[1] == src1 && ggml_nrows(src1) == 1 &&
                ggml_cuda_mul_mat_vec_q_fq_prologue_ok(ctx, dst, src1)) {
            ggml_cuda_mul_mat_vec_q(ctx, src0, src1, nullptr, dst);   // RDNA3.5 fused-quantize matvec, packed-aware (x_pk)
        } else if (ggml_nrows(src1) == 1 && ggml_cuda_mmv_group_seg_ok(src0, src1) && ggml_is_contiguous(dst)) {
            ggml_cuda_mmv_group_seg seg;
            seg.w = src0; seg.dst = dst;
            ggml_cuda_mmv_group(ctx, src1, &seg, 1);
        } else if (ggml_nrows(src1) > 1 && ggml_nrows(src1) <= dq_mmvq_max && src0->type == GGML_TYPE_Q8_0 && src0->ne[1] % 128 == 0 && src0->ne[0] % 64 == 0 &&
                ggml_is_matrix(src0) && ggml_is_matrix(src1) && ggml_is_matrix(dst) &&
                ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(dst) &&
                src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32) {
            ggml_cuda_mul_mat_vec_q(ctx, src0, src1, nullptr, dst);
        } else {
            ggml_cuda_mul_mat_dq(ctx, src0, src1, dst);
        }
        return;
    }

    // If src0 is a temporary compute buffer it may have some padding that needs to be cleared for mul_mat_vec_q or mul_mat_q.
    // But if src0 is also a view of another tensor then this cannot be done safely because it may overwrite valid tensor data.
    // Therefore, in such cases use cuBLAS.
    const bool bad_padding_clear = ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE
        && ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) && src0->view_src;
    if (bad_padding_clear || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        ggml_cuda_mul_mat_cublas(ctx, src0, src1, dst);
        return;
    }

    const int cc        = ggml_cuda_info().devices[ctx.device].cc;
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;

    const int64_t mmvf_ncols = ggml_get_op_params_i32(dst, 1) == GGML_HINT_EXACT_BATCH && src0->type == GGML_TYPE_BF16 ? 1 : ne11;
    if (ggml_get_op_params_i32(dst, 1) == GGML_HINT_EXACT_BATCH && ne11 > MMVQ_MAX_BATCH_SIZE &&
            ggml_cuda_should_use_mmvq(src0->type, cc, 1, src0->ne[1], src0->ne[0])) {
        // Keep the single-column arithmetic when an exact batch exceeds the matvec limit.
        for (int64_t col = 0; col < ne11; ++col) {
            ggml_tensor src1_col = *src1;
            ggml_tensor dst_col = *dst;
            src1_col.ne[1] = 1;
            dst_col.ne[1] = 1;
            src1_col.data = (char *) src1->data + col*nb11;
            dst_col.data = (char *) dst->data + col*nb1;
            dst_col.src[1] = &src1_col;
            ggml_cuda_mul_mat(ctx, src0, &src1_col, &dst_col);
        }
        return;
    }
    if (ggml_cuda_should_use_mmvf(src0, cc, warp_size, mmvf_ncols)) {
        // The custom vector kernel can be used over batched cuBLAS GEMM.
        // But this is only faster for GPUs without tensor cores or with a thin src0 matrix (particularly KQV in attention)
        ggml_cuda_mul_mat_vec_f(ctx, src0, src1, nullptr, dst);
        return;
    }
    // On gfx1151 a small output-row count that is not a multiple of the WMMA rows-per-block cannot use mul_mat_f, and the matvec
    // gate above caps AMD at 3 columns, so a wider batch falls through to rocBLAS, which splits K to fill the grid. Measured with
    // a 4-token MTP verification batch: the qwen4exp [10240, 4] BF16 hyper-connection inject matrices cost 230 us per call through
    // rocBLAS (0.35 GB/s) against ~5 us for the matvec kernel. Drop this once rocBLAS stops losing that much on small-M GEMM.
    if (ne11 > 3 && ne11 <= 8 && GGML_CUDA_CC_IS_AMD(cc) && !ggml_is_quantized(src0->type) &&
            src0->ne[1] <= 64 &&
            src0->ne[1] % (GGML_CUDA_CC_IS_CDNA(cc) ? MMF_ROWS_PER_BLOCK_CDNA : MMF_ROWS_PER_BLOCK) != 0 &&
            ggml_cuda_should_use_mmvf(src0, cc, warp_size, 3)) {
        ggml_cuda_mul_mat_vec_f(ctx, src0, src1, nullptr, dst);
        return;
    }
    // A transposed vector can still use MMVF (i.e. ne01 == 1)
    if (ne01 == 1 && ne11 > MMVF_MAX_BATCH_SIZE && ne2 == 1 && ne3 == 1
            && src0->type == GGML_TYPE_F32
            && ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(dst)
            && ggml_cuda_should_use_mmvf(src1, cc, warp_size, /*ne11 =*/ 1)) {
        ggml_tensor dst_vec = *dst;
        dst_vec.ne[0] = ne11;
        dst_vec.ne[1] = 1;
        dst_vec.nb[1] = dst_vec.nb[0]*ne11;
        dst_vec.nb[2] = dst_vec.nb[1];
        dst_vec.nb[3] = dst_vec.nb[1];
        ggml_cuda_mul_mat_vec_f(ctx, src1, src0, nullptr, &dst_vec);
        return;
    }
    if (ggml_cuda_should_use_mmf(src0->type, cc, warp_size, src0->ne, src0->nb, ne11, /*mul_mat_id =*/ false)) {
        ggml_cuda_mul_mat_f(ctx, src0, src1, nullptr, dst);
        return;
    }
    // an exact batch must give every column the bits of n == 1, which MMVQ does up to its batch limit
    const bool    exact_batch = ggml_get_op_params_i32(dst, 1) == GGML_HINT_EXACT_BATCH && ne11 <= MMVQ_MAX_BATCH_SIZE;
    // Few-row limits are 24 columns for NVIDIA MMA and 16 for RDNA WMMA, or 32 for gfx1151 Q4_K.
    const bool    use_mmq_few = !(exact_batch && (GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4(cc))) &&
        ggml_cuda_should_use_mmq_few(src0, src1, nullptr, cc);
    const int64_t mmvq_ncols  = exact_batch ? 1 : ne11;
    if (!use_mmq_few && ggml_cuda_should_use_mmvq(src0->type, cc, mmvq_ncols, src0->ne[1], src0->ne[0])) {
        ggml_cuda_mul_mat_vec_q(ctx, src0, src1, nullptr, dst);
        return;
    }
    if (ggml_cuda_mmb_supported_mm(ctx, src0, src1, dst)) {
        ggml_cuda_mul_mat_mmb(ctx, src0, src1, dst);
        return;
    }
    if (use_mmq_few) {
        ggml_cuda_mul_mat_q_few(ctx, src0, src1, nullptr, dst);
        return;
    }
    if (ggml_cuda_should_use_mmq(src0->type, cc, ne11, /*n_experts =*/ 0)) {
        ggml_cuda_mul_mat_q(ctx, src0, src1, nullptr, dst);
        return;
    }
    if (src0->type == GGML_TYPE_F8_E4M3 && ggml_cuda_mul_mat_fp8(ctx, src0, src1, dst)) {
        return;
    }
    ggml_cuda_mul_mat_cublas(ctx, src0, src1, dst);
}

// returns true when ggml_cuda_mul_mat_id takes the fallback path that requires stream synchronization
// [TAG_MUL_MAT_ID_CUDA_GRAPHS]
static bool ggml_cuda_mul_mat_id_needs_sync(const ggml_tensor * dst, const int cc) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    if (ggml_cuda_mmb_r2_packed(src0)) {
        return false;   // R2 kernels never synchronize
    }
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;

    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return true;
    }

    if (dst->ne[2] <= MMVQ_MAX_BATCH_SIZE) {
        if (ggml_is_quantized(src0->type)) {
            if (dst->ne[2] <= get_mmvq_mmid_max_batch(src0->type, cc)) {
                return false;
            }
        } else if (src0->type == GGML_TYPE_F8_E4M3 &&
                ggml_cuda_should_use_mmvf(src0, cc, warp_size, dst->ne[2])) {
            return false;
        } else if (src0->type != GGML_TYPE_F8_E4M3 && GGML_CUDA_CC_IS_AMD(cc) && src0->ne[0] % 2 == 0) {
            return false;
        }
    }

    if (ggml_cuda_should_use_mmq_few(src0, src1, dst->src[2], cc)) {
        return false;
    }

    if (ggml_cuda_should_use_mmq(src0->type, cc, src1->ne[2], /*n_experts=*/src0->ne[2])) {
        return false;
    }

    if (ggml_cuda_should_use_mmf(src0->type, cc, warp_size, src0->ne, src0->nb, src1->ne[2], /*mul_mat_id=*/true)) {
        return false;
    }

    return true;
}

static void ggml_cuda_mul_mat_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];

    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);

    GGML_TENSOR_BINARY_OP_LOCALS

    const int cc        = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;

    if (ggml_cuda_mmb_r2_packed(src0)) {   // MMB_DOWN_R2 in-place layout: R2 WMMA (MMB batches) or the R2 GEMV, never MMVQ/MMQ
        if (ggml_cuda_mmb_down_g2_packed(src0) && ggml_cuda_mmb_supported_mmid(ctx, src0, src1, ids, dst)) {   // G2 down: WMMA
            ggml_cuda_mul_mat_id_mmb(ctx, src0, src1, ids, dst);
        } else if (ggml_cuda_mmb_g2_packed(src0)) {   // MMB_GLU_R2 gate/up outside the fused GLU path, G2 down on few rows: G2 GEMV
            ggml_cuda_mul_mat_id_g2_gemv(ctx, src0, src1, ids, dst);
        } else if (ggml_cuda_mmb_supported_mmid(ctx, src0, src1, ids, dst)) {
            ggml_cuda_mul_mat_id_mmb(ctx, src0, src1, ids, dst);
        } else {
            ggml_cuda_mul_mat_id_r2_gemv(ctx, src0, src1, ids, dst);
        }
        return;
    }

    // [TAG_MUL_MAT_ID_CUDA_GRAPHS]
    if (src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32) {
        // up to 24 tokens few-row MMQ is faster than MMQ, on DGX Spark also faster than MMVQ
        const bool use_mmq_few = ggml_cuda_should_use_mmq_few(src0, src1, ids, cc);

        static_assert(MMVQ_MAX_BATCH_SIZE == MMVF_MAX_BATCH_SIZE);
        if (!use_mmq_few && ne2 <= MMVQ_MAX_BATCH_SIZE) {
            if (ggml_is_quantized(src0->type)) {
                const int mmvq_mmid_max = get_mmvq_mmid_max_batch(src0->type, cc);
                if (ne2 <= mmvq_mmid_max) {
                    ggml_cuda_mul_mat_vec_q(ctx, src0, src1, ids, dst);
                    return;
                }
            } else if (src0->type == GGML_TYPE_F8_E4M3 &&
                    ggml_cuda_should_use_mmvf(src0, cc, warp_size, ne2)) {
                ggml_cuda_mul_mat_vec_f(ctx, src0, src1, ids, dst);
                return;
            } else {
                // MMVF reads src0 in pairs of values, so it needs an even number of columns
                if (src0->type != GGML_TYPE_F8_E4M3 && GGML_CUDA_CC_IS_AMD(cc) && ne00 % 2 == 0) {
                    ggml_cuda_mul_mat_vec_f(ctx, src0, src1, ids, dst);
                    return;
                }
            }
        }

        if (ggml_cuda_mmb_supported_mmid(ctx, src0, src1, ids, dst)) {
            ggml_cuda_mul_mat_id_mmb(ctx, src0, src1, ids, dst);
            return;
        }

        if (use_mmq_few) {
            ggml_cuda_mul_mat_q_few(ctx, src0, src1, ids, dst);
            return;
        }

        if (ggml_cuda_should_use_mmq(src0->type, cc, ne12, /*n_experts=*/ne02)) {
            ggml_cuda_mul_mat_q(ctx, src0, src1, ids, dst);
            return;
        }

        if (ggml_cuda_should_use_mmf(src0->type, cc, warp_size, src0->ne, src0->nb, src1->ne[2], /*mul_mat_id=*/true)) {
            ggml_cuda_mul_mat_f(ctx, src0, src1, ids, dst);
            return;
        }
    }

    // note: this path should not be reached when recording CUDA graphs, because it requires stream synchronization
    GGML_ASSERT(ggml_cuda_mul_mat_id_needs_sync(dst, cc));
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(nb12 % nb11 == 0);
    GGML_ASSERT(nb2  % nb1  == 0);

    const ggml_type type_src1_sorted = (src0->type == GGML_TYPE_F16 && !fast_fp16_hardware_available(cc))
        || ggml_is_quantized(src0->type) || src0->type == GGML_TYPE_F8_E4M3 ? GGML_TYPE_F32 : src0->type;
    const ggml_type type_dst_sorted  = GGML_TYPE_F32;
    const size_t ts_src1_sorted = ggml_type_size(type_src1_sorted);
    const size_t ts_dst_sorted  = ggml_type_size(type_dst_sorted);

    const int64_t n_expert_used = ids->ne[0];
    const int64_t ne_get_rows = ne12 * n_expert_used;

    std::vector<int32_t> ids_to_sorted_host;
    ids_to_sorted_host.reserve(2*ne_get_rows);
    std::vector<int32_t> ids_from_sorted_host(ne_get_rows);

    ggml_cuda_pool_alloc<int32_t> ids_buf_dev(ctx.pool(), 2*ne_get_rows);

    std::vector<int32_t> tokens_per_expert(ne02);

    ggml_cuda_pool_alloc<char> src1_sorted(ctx.pool(), ne12*n_expert_used*ne10*ts_src1_sorted);
    ggml_cuda_pool_alloc<char>  dst_sorted(ctx.pool(), ne2 *n_expert_used* ne0*ts_dst_sorted);

    std::vector<char> ids_host(ggml_nbytes(ids));
    CUDA_CHECK(cudaMemcpyAsync(ids_host.data(), ids->data, ggml_nbytes(ids), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    // stable counting sort by expert, O(tokens*n_expert_used) instead of O(experts*tokens*n_expert_used): each expert's
    // rows stay in token order and a token counts only its first slot for an expert, so the arrays are unchanged
    const auto expert_at = [&](int64_t i12, int64_t iex) {
        return *(const int32_t *)(ids_host.data() + i12*ids->nb[1] + iex*ids->nb[0]);
    };
    const auto sorted_slot = [&](int64_t i12, int64_t iex) {
        const int32_t expert_to_use = expert_at(i12, iex);
        assert(expert_to_use >= 0 && expert_to_use < ne02);
        if (expert_to_use < 0 || expert_to_use >= ne02) {
            return -1;
        }
        for (int64_t j = 0; j < iex; ++j) {
            if (expert_at(i12, j) == expert_to_use) {
                return -1;
            }
        }
        return expert_to_use;
    };
    for (int64_t i12 = 0; i12 < ne12; ++i12) { // tokens
        for (int64_t iex = 0; iex < n_expert_used; ++iex) {
            const int32_t expert_to_use = sorted_slot(i12, iex);
            if (expert_to_use >= 0) {
                tokens_per_expert[expert_to_use]++;
            }
        }
    }
    std::vector<int64_t> expert_offset(ne02);
    int64_t n_sorted = 0;
    for (int64_t i02 = 0; i02 < ne02; ++i02) { // expert matrices
        expert_offset[i02] = n_sorted;
        n_sorted += tokens_per_expert[i02];
    }
    ids_to_sorted_host.resize(n_sorted);
    for (int64_t i12 = 0; i12 < ne12; ++i12) {
        for (int64_t iex = 0; iex < n_expert_used; ++iex) {
            const int32_t expert_to_use = sorted_slot(i12, iex);
            if (expert_to_use >= 0) {
                const int64_t pos = expert_offset[expert_to_use]++;
                ids_from_sorted_host[i12*n_expert_used + iex] = pos;
                ids_to_sorted_host[pos] = i12*ne11 + iex % ne11;
            }
        }
    }
    GGML_ASSERT(ids_to_sorted_host.size() == size_t(ne_get_rows));

    ids_to_sorted_host.insert(ids_to_sorted_host.end(), ids_from_sorted_host.begin(), ids_from_sorted_host.end());

    CUDA_CHECK(cudaMemcpyAsync(ids_buf_dev.ptr, ids_to_sorted_host.data(), 2*ne_get_rows*sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    const int32_t * ids_to_sorted   = ids_buf_dev.ptr + 0*ne_get_rows;
    const int32_t * ids_from_sorted = ids_buf_dev.ptr + 1*ne_get_rows;

    get_rows_cuda(src1->data, src1->type, ids_to_sorted, src1_sorted.ptr, type_src1_sorted,
        ne10, nb11, nb12, nb13,
        ne_get_rows, 1, 1, sizeof(int32_t), ne_get_rows*sizeof(int32_t), ne_get_rows*sizeof(int32_t),
        ne10*ts_src1_sorted, ne_get_rows*ne10*ts_src1_sorted, ne_get_rows*ne10*ts_src1_sorted, stream);
    CUDA_CHECK(cudaGetLastError());

    char * src1_data_cur = (char *) src1_sorted.ptr;
    char *  dst_data_cur = (char *)  dst_sorted.ptr;
    for (int64_t i02 = 0; i02 < ne02; ++i02) {
        if (tokens_per_expert[i02] == 0) {
            continue;
        }

        ggml_tensor src0_slice = *src0;
        src0_slice.ne[2]    = 1;
        src0_slice.nb[3]    = src0_slice.nb[2];
        src0_slice.op       = GGML_OP_VIEW;
        src0_slice.view_src = dst->src[0]; // non-const pointer to src0
        src0_slice.data     = (char *) src0->data + i02*nb02;

        ggml_tensor src1_slice;
        memset(&src1_slice, 0, sizeof(src1_slice));
        src1_slice.buffer = src1->buffer;
        src1_slice.type   = type_src1_sorted;
        src1_slice.ne[0]  = ne10;
        src1_slice.ne[1]  = tokens_per_expert[i02];
        src1_slice.ne[2]  = 1;
        src1_slice.ne[3]  = 1;
        src1_slice.nb[0]  = ts_src1_sorted;
        src1_slice.nb[1]  = src1_slice.ne[0] * src1_slice.nb[0];
        src1_slice.nb[2]  = src1_slice.ne[1] * src1_slice.nb[1];
        src1_slice.nb[3]  = src1_slice.ne[2] * src1_slice.nb[2];
        src1_slice.data   = src1_data_cur;

        ggml_tensor dst_slice;
        memset(&dst_slice, 0, sizeof(dst_slice));
        memcpy(dst_slice.op_params, dst->op_params, sizeof(dst_slice.op_params));
        dst_slice.buffer = dst->buffer;
        dst_slice.type   = type_dst_sorted;
        dst_slice.ne[0]  = ne0;
        dst_slice.ne[1]  = tokens_per_expert[i02];
        dst_slice.ne[2]  = 1;
        dst_slice.ne[3]  = 1;
        dst_slice.nb[0]  = ts_dst_sorted;
        dst_slice.nb[1]  = dst_slice.ne[0] * dst_slice.nb[0];
        dst_slice.nb[2]  = dst_slice.ne[1] * dst_slice.nb[1];
        dst_slice.nb[3]  = dst_slice.ne[2] * dst_slice.nb[2];
        dst_slice.data   = dst_data_cur;

        ggml_cuda_mul_mat(ctx, &src0_slice, &src1_slice, &dst_slice);
        CUDA_CHECK(cudaGetLastError());

        src1_data_cur += src1_slice.nb[2];
        dst_data_cur  +=  dst_slice.nb[2];
    }

    get_rows_cuda(dst_sorted.ptr, type_dst_sorted, ids_from_sorted, dst->data, dst->type,
        ne0, ne0*ts_dst_sorted, ne_get_rows*ne0*ts_dst_sorted, ne_get_rows*ne0*ts_dst_sorted,
        ne_get_rows, 1, 1, sizeof(int32_t), ne_get_rows*sizeof(int32_t), ne_get_rows*sizeof(int32_t),
        nb1, nb2, nb3, stream);
}

static bool ggml_cuda_compute_forward(ggml_backend_cuda_context & ctx, struct ggml_tensor * dst) {
    // a tensor marked BF16-only was never written as F32: any reader outside the fused paths is a bug, not a fallback
    if (ggml_cuda_mmb_marks_count(ctx) > 0 && dst->op != GGML_OP_MUL_MAT && dst->op != GGML_OP_MUL_MAT_ID && dst->op != GGML_OP_VIEW &&
            dst->op != GGML_OP_RESHAPE && dst->op != GGML_OP_PERMUTE && dst->op != GGML_OP_TRANSPOSE && dst->op != GGML_OP_NONE) {
        for (int s = 0; s < GGML_MAX_SRC && dst->src[s]; ++s) {
            const ggml_tensor * src = dst->src[s];
            if (ggml_cuda_mmb_is_bf16_only(ctx, src) || (src->view_src && ggml_cuda_mmb_is_bf16_only(ctx, src->view_src))) {
                GGML_ABORT("MMB: %s(%s) reads BF16-only tensor %s through the unfused path", ggml_op_name(dst->op), dst->name, src->name);
            }
        }
    }
    switch (dst->op) {
        case GGML_OP_ARGMAX:
            ggml_cuda_argmax(ctx, dst);
            break;
        case GGML_OP_COUNT_EQUAL:
            ggml_cuda_count_equal(ctx, dst);
            break;
        case GGML_OP_REPEAT:
            ggml_cuda_op_repeat(ctx, dst);
            break;
        case GGML_OP_REPEAT_BACK:
            ggml_cuda_op_repeat_back(ctx, dst);
            break;
        case GGML_OP_GET_ROWS:
            ggml_cuda_op_get_rows(ctx, dst);
            break;
        case GGML_OP_GET_ROWS_BACK:
            ggml_cuda_op_get_rows_back(ctx, dst);
            break;
        case GGML_OP_SET_ROWS:
            ggml_cuda_op_set_rows(ctx, dst);
            break;
        case GGML_OP_SET:
            ggml_cuda_op_set(ctx, dst);
            break;
        case GGML_OP_DUP:
            ggml_cuda_dup(ctx, dst);
            break;
        case GGML_OP_CPY:
            ggml_cuda_cpy(ctx, dst->src[0], dst->src[1]);
            break;
        case GGML_OP_CONT:
            ggml_cuda_dup(ctx, dst);
            break;
        case GGML_OP_ADD:
            ggml_cuda_op_add(ctx, dst);
            break;
        case GGML_OP_ADD_ID:
            ggml_cuda_op_add_id(ctx, dst);
            break;
        case GGML_OP_SUB:
            ggml_cuda_op_sub(ctx, dst);
            break;
        case GGML_OP_ACC:
            ggml_cuda_op_acc(ctx, dst);
            break;
        case GGML_OP_MUL:
            ggml_cuda_op_mul(ctx, dst);
            break;
        case GGML_OP_DIV:
            ggml_cuda_op_div(ctx, dst);
            break;
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(dst)) {
                case GGML_UNARY_OP_ABS:
                    ggml_cuda_op_abs(ctx, dst);
                    break;
                case GGML_UNARY_OP_SGN:
                    ggml_cuda_op_sgn(ctx, dst);
                    break;
                case GGML_UNARY_OP_NEG:
                    ggml_cuda_op_neg(ctx, dst);
                    break;
                case GGML_UNARY_OP_STEP:
                    ggml_cuda_op_step(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU:
                    ggml_cuda_op_gelu(ctx, dst);
                    break;
                case GGML_UNARY_OP_SILU:
                    ggml_cuda_op_silu(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU_ERF:
                    ggml_cuda_op_gelu_erf(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU_QUICK:
                    ggml_cuda_op_gelu_quick(ctx, dst);
                    break;
                case GGML_UNARY_OP_TANH:
                    ggml_cuda_op_tanh(ctx, dst);
                    break;
                case GGML_UNARY_OP_RELU:
                    ggml_cuda_op_relu(ctx, dst);
                    break;
                case GGML_UNARY_OP_SIGMOID:
                    ggml_cuda_op_sigmoid(ctx, dst);
                    break;
                case GGML_UNARY_OP_HARDSIGMOID:
                    ggml_cuda_op_hardsigmoid(ctx, dst);
                    break;
                case GGML_UNARY_OP_HARDSWISH:
                    ggml_cuda_op_hardswish(ctx, dst);
                    break;
                case GGML_UNARY_OP_EXP:
                    ggml_cuda_op_exp(ctx, dst);
                    break;
                case GGML_UNARY_OP_ELU:
                    ggml_cuda_op_elu(ctx, dst);
                    break;
                case GGML_UNARY_OP_XIELU:
                    ggml_cuda_op_xielu(ctx, dst);
                    break;
                case GGML_UNARY_OP_FLOOR:
                    ggml_cuda_op_floor(ctx, dst);
                    break;
                case GGML_UNARY_OP_CEIL:
                    ggml_cuda_op_ceil(ctx, dst);
                    break;
                case GGML_UNARY_OP_ROUND:
                    ggml_cuda_op_round(ctx, dst);
                    break;
                case GGML_UNARY_OP_TRUNC:
                    ggml_cuda_op_trunc(ctx, dst);
                    break;
                case GGML_UNARY_OP_EXPM1:
                    ggml_cuda_op_expm1(ctx, dst);
                    break;
                case GGML_UNARY_OP_SOFTPLUS:
                    ggml_cuda_op_softplus(ctx, dst);
                    break;
                default:
                    return false;
            }
            break;
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(dst)) {
                case GGML_GLU_OP_REGLU:
                    ggml_cuda_op_reglu(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU:
                    ggml_cuda_op_geglu(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU:
                    ggml_cuda_op_swiglu(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU_OAI:
                    ggml_cuda_op_swiglu_oai(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU_ERF:
                    ggml_cuda_op_geglu_erf(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU_QUICK:
                    ggml_cuda_op_geglu_quick(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU_CLAMP:
                    ggml_cuda_op_swiglu_clamp(ctx, dst);
                    break;
                default:
                    return false;
            }
            break;
        case GGML_OP_NORM:
            ggml_cuda_op_norm(ctx, dst);
            break;
        case GGML_OP_GROUP_NORM:
            ggml_cuda_op_group_norm(ctx, dst);
            break;
        case GGML_OP_L2_NORM:
            ggml_cuda_op_l2_norm(ctx, dst);
            break;
        case GGML_OP_CONCAT:
            ggml_cuda_op_concat(ctx, dst);
            break;
        case GGML_OP_UPSCALE:
            ggml_cuda_op_upscale(ctx, dst);
            break;
        case GGML_OP_PAD:
            ggml_cuda_op_pad(ctx, dst);
            break;
        case GGML_OP_PAD_REFLECT_1D:
            ggml_cuda_op_pad_reflect_1d(ctx, dst);
            break;
        case GGML_OP_ARANGE:
            ggml_cuda_op_arange(ctx, dst);
            break;
        case GGML_OP_TIMESTEP_EMBEDDING:
            ggml_cuda_op_timestep_embedding(ctx, dst);
            break;
        case GGML_OP_LEAKY_RELU:
            ggml_cuda_op_leaky_relu(ctx, dst);
            break;
        case GGML_OP_SILU_BACK:
            ggml_cuda_op_silu_back(ctx, dst);
            break;
        case GGML_OP_RMS_NORM:
            ggml_cuda_op_rms_norm(ctx, dst);
            break;
        case GGML_OP_RMS_NORM_BACK:
            ggml_cuda_op_rms_norm_back(ctx, dst);
            break;
        case GGML_OP_MUL_MAT:
            ggml_cuda_mul_mat(ctx, dst->src[0], dst->src[1], dst);
            break;
        case GGML_OP_MUL_MAT_ID:
            ggml_cuda_mul_mat_id(ctx, dst);
            break;
        case GGML_OP_OUT_PROD:
            ggml_cuda_out_prod(ctx, dst);
            break;
        case GGML_OP_SCALE:
            ggml_cuda_op_scale(ctx, dst);
            break;
        case GGML_OP_SQR:
            ggml_cuda_op_sqr(ctx, dst);
            break;
        case GGML_OP_SQRT:
            ggml_cuda_op_sqrt(ctx, dst);
            break;
        case GGML_OP_SIN:
            ggml_cuda_op_sin(ctx, dst);
            break;
        case GGML_OP_COS:
            ggml_cuda_op_cos(ctx, dst);
            break;
        case GGML_OP_CLAMP:
            ggml_cuda_op_clamp(ctx, dst);
            break;
        case GGML_OP_LOG:
            ggml_cuda_op_log(ctx, dst);
            break;
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
                break;
        case GGML_OP_DIAG:
            ggml_cuda_op_diag(ctx, dst);
            break;
        case GGML_OP_SOFT_MAX:
            ggml_cuda_op_soft_max(ctx, dst);
            break;
        case GGML_OP_SOFT_MAX_BACK:
            ggml_cuda_op_soft_max_back(ctx, dst);
            break;
        case GGML_OP_ROPE:
            ggml_cuda_op_rope(ctx, dst);
            break;
        case GGML_OP_ROPE_BACK:
            ggml_cuda_op_rope_back(ctx, dst);
            break;
        case GGML_OP_ROLL:
            ggml_cuda_op_roll(ctx, dst);
            break;
        case GGML_OP_IM2COL:
            ggml_cuda_op_im2col(ctx, dst);
            break;
        case GGML_OP_IM2COL_3D:
            ggml_cuda_op_im2col_3d(ctx, dst);
            break;
        case GGML_OP_CONV_2D:
            ggml_cuda_op_conv2d(ctx, dst);
            break;
        case GGML_OP_CONV_3D:
            ggml_cuda_op_conv3d(ctx, dst);
            break;
        case GGML_OP_CONV_2D_DW:
            ggml_cuda_op_conv2d_dw(ctx, dst);
            break;
        case GGML_OP_CONV_TRANSPOSE_2D:
            ggml_cuda_conv_2d_transpose_p0(ctx, dst);
            break;
        case GGML_OP_CONV_TRANSPOSE_1D:
            ggml_cuda_op_conv_transpose_1d(ctx,dst);
            break;
        case GGML_OP_COL2IM_1D:
            ggml_cuda_op_col2im_1d(ctx, dst);
            break;
        case GGML_OP_POOL_2D:
            ggml_cuda_op_pool2d(ctx, dst);
            break;
        case GGML_OP_POOL_1D:
            ggml_cuda_op_pool1d(ctx, dst);
            break;
        case GGML_OP_SUM:
            ggml_cuda_op_sum(ctx, dst);
            break;
        case GGML_OP_CUMSUM:
            ggml_cuda_op_cumsum(ctx, dst);
            break;
        case GGML_OP_SUM_ROWS:
            ggml_cuda_op_sum_rows(ctx, dst);
            break;
        case GGML_OP_MEAN:
            ggml_cuda_op_mean(ctx, dst);
            break;
        case GGML_OP_SSM_CONV:
            ggml_cuda_op_ssm_conv(ctx, dst);
            break;
        case GGML_OP_SSM_SCAN:
            ggml_cuda_op_ssm_scan(ctx, dst);
            break;
        case GGML_OP_TOP_K:
            ggml_cuda_op_top_k(ctx, dst);
            break;
        case GGML_OP_ARGSORT:
            ggml_cuda_op_argsort(ctx, dst);
            break;
        case GGML_OP_FLASH_ATTN_EXT:
            ggml_cuda_flash_attn_ext(ctx, dst);
            break;
        case GGML_OP_CROSS_ENTROPY_LOSS:
            ggml_cuda_cross_entropy_loss(ctx, dst);
            break;
        case GGML_OP_TRI:
            ggml_cuda_op_tri(ctx, dst);
            break;
        case GGML_OP_RWKV_WKV6:
            ggml_cuda_op_rwkv_wkv6(ctx, dst);
            break;
        case GGML_OP_GATED_LINEAR_ATTN:
            ggml_cuda_op_gated_linear_attn(ctx, dst);
            break;
        case GGML_OP_GATED_DELTA_NET:
            ggml_cuda_op_gated_delta_net(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_COMB:
            ggml_cuda_op_dsv4_hc_comb(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_PRE:
            ggml_cuda_op_dsv4_hc_pre(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_POST:
            ggml_cuda_op_dsv4_hc_post(ctx, dst);
            break;
        case GGML_OP_RWKV_WKV7:
            ggml_cuda_op_rwkv_wkv7(ctx, dst);
            break;
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
            ggml_cuda_cross_entropy_loss_back(ctx, dst);
            break;
        case GGML_OP_OPT_STEP_ADAMW:
            ggml_cuda_opt_step_adamw(ctx, dst);
            break;
        case GGML_OP_OPT_STEP_SGD:
            ggml_cuda_opt_step_sgd(ctx, dst);
            break;
        case GGML_OP_SOLVE_TRI:
            ggml_cuda_op_solve_tri(ctx, dst);
            break;
        case GGML_OP_FILL:
            ggml_cuda_op_fill(ctx, dst);
            break;
        case GGML_OP_LIGHTNING_INDEXER:
            ggml_cuda_lightning_indexer(ctx, dst);
            break;
#ifdef GGML_USE_EXL3
        case GGML_OP_EXL3_MUL_MAT:
            ggml_cuda_op_exl3_mul_mat(ctx, dst);
            break;
        case GGML_OP_EXL3_MUL_MAT_ID:
            ggml_cuda_op_exl3_mul_mat_id(ctx, dst);
            break;
        case GGML_OP_EXL3_GET_ROWS:
            ggml_cuda_op_exl3_get_rows(ctx, dst);
            break;
#endif
        case GGML_OP_TOP_K_MASK:
            ggml_cuda_op_top_k_mask(ctx, dst);
            break;
        default:
            return false;
    }

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        GGML_LOG_ERROR("%s: %s failed\n", __func__, ggml_op_desc(dst));
        CUDA_CHECK(err);
    }

    return true;
}

////////////////////////////////////////////////////////////////////////////////

// backend

static const char * ggml_backend_cuda_get_name(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    return cuda_ctx->name.c_str();
}

static void ggml_backend_cuda_free(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    delete cuda_ctx;
    delete backend;
}

static void ggml_backend_cuda_set_tensor_async(ggml_backend_t backend, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = ggml_cuda_tensor_root_buffer(tensor);

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    if (ggml_backend_buffer_get_usage(buf) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
        char * ptr = (char *) tensor->data + offset;
        {
            std::shared_lock<std::shared_mutex> slock(ggml_cuda_mmb_repack_mutex());
            if (!ggml_cuda_mmb_range_has_record_locked(ptr, size)) {
                // Keep the copy asynchronous: packers synchronize the device under unique_lock before reading.
                CUDA_CHECK(cudaMemcpyAsync(ptr, data, size, cudaMemcpyHostToDevice, cuda_ctx->stream()));
                return;
            }
        }
        std::unique_lock<std::shared_mutex> ulock(ggml_cuda_mmb_repack_mutex());
        ggml_cuda_mmb_r2_forget_locked(ptr, size);
        CUDA_CHECK(cudaMemcpyAsync(ptr, data, size, cudaMemcpyHostToDevice, cuda_ctx->stream()));
        return;
    }
    CUDA_CHECK(cudaMemcpyAsync((char *) tensor->data + offset, data, size, cudaMemcpyHostToDevice, cuda_ctx->stream()));
}

static void ggml_backend_cuda_get_tensor_async(ggml_backend_t backend, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = ggml_cuda_tensor_root_buffer(tensor);

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");
    if (ggml_backend_buffer_get_usage(buf) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
        if (ggml_cuda_mmb_g2_packed(tensor) || ggml_cuda_mmb_q4k_tile_packed(tensor)) {
            CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream()));
            if (ggml_cuda_mmb_g2_read(tensor, data, offset, size)) {
                return;
            }
        }
    }
    auto slock = ggml_cuda_mmb_lock_readable(tensor, (const char *) tensor->data + offset, size, __func__);
    CUDA_CHECK(cudaMemcpyAsync(data, (const char *) tensor->data + offset, size, cudaMemcpyDeviceToHost, cuda_ctx->stream()));
}

static void ggml_backend_cuda_set_tensor_2d_async(ggml_backend_t backend, struct ggml_tensor * tensor, const void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = ggml_cuda_tensor_root_buffer(tensor);

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");
    if (ggml_backend_buffer_get_usage(buf) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
        char * ptr = (char *) tensor->data + offset;
        const size_t span = n_copies ? (n_copies - 1) * stride_tensor + size : 0;
        {
            std::shared_lock<std::shared_mutex> slock(ggml_cuda_mmb_repack_mutex());
            if (!ggml_cuda_mmb_range_has_record_locked(ptr, span)) {
                CUDA_CHECK(cudaMemcpy2DAsync(
                    ptr, stride_tensor, data, stride_data, size, n_copies, cudaMemcpyHostToDevice, cuda_ctx->stream()));
                return;
            }
        }
        std::unique_lock<std::shared_mutex> ulock(ggml_cuda_mmb_repack_mutex());
        if (n_copies > 1 && stride_tensor != size && size > 0) {
            ggml_cuda_mmb_q4k_tile_restore_range_locked(ptr, span, /*ban=*/false);
        }
        ggml_cuda_mmb_r2_forget_locked(ptr, span);
        CUDA_CHECK(cudaMemcpy2DAsync(
            ptr, stride_tensor, data, stride_data, size, n_copies, cudaMemcpyHostToDevice, cuda_ctx->stream()));
        return;
    }

    CUDA_CHECK(cudaMemcpy2DAsync(
        (char *) tensor->data + offset, stride_tensor, data, stride_data, size, n_copies, cudaMemcpyHostToDevice, cuda_ctx->stream()));
}

static void ggml_backend_cuda_get_tensor_2d_async(ggml_backend_t backend, const struct ggml_tensor * tensor, void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = ggml_cuda_tensor_root_buffer(tensor);

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");
    const size_t span = n_copies ? (n_copies - 1) * stride_tensor + size : 0;
    auto slock = ggml_cuda_mmb_lock_readable(tensor, (const char *) tensor->data + offset, span, __func__);

    CUDA_CHECK(cudaMemcpy2DAsync(
        data, stride_data, (const char *) tensor->data + offset, stride_tensor, size, n_copies, cudaMemcpyDeviceToHost, cuda_ctx->stream()));
}

static bool ggml_backend_cuda_cpy_tensor_async(ggml_backend_t backend_src, ggml_backend_t backend_dst, const ggml_tensor * src, ggml_tensor * dst) {
    ggml_backend_buffer_t buf_src = ggml_cuda_tensor_root_buffer(src);
    ggml_backend_buffer_t buf_dst = ggml_cuda_tensor_root_buffer(dst);

    if (!ggml_backend_is_cuda(backend_src) || !ggml_backend_is_cuda(backend_dst)) {
        return false;
    }

    if (!ggml_backend_buffer_is_cuda(buf_src) || !ggml_backend_buffer_is_cuda(buf_dst)) {
        return false;
    }

    // device -> device copy
    ggml_backend_cuda_context * cuda_ctx_src = (ggml_backend_cuda_context *) backend_src->context;
    ggml_backend_cuda_context * cuda_ctx_dst = (ggml_backend_cuda_context *) backend_dst->context;

    ggml_backend_cuda_buffer_context * buf_ctx_src = (ggml_backend_cuda_buffer_context *) buf_src->context;
    ggml_backend_cuda_buffer_context * buf_ctx_dst = (ggml_backend_cuda_buffer_context *) buf_dst->context;

    if (cuda_ctx_src->device != buf_ctx_src->device || cuda_ctx_dst->device != buf_ctx_dst->device) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: backend and buffer devices do not match\n", __func__);
#endif // NDEBUG
        return false;
    }

    const int src_physical = ggml_cuda_get_physical_device(cuda_ctx_src->device);
    const int dst_physical = ggml_cuda_get_physical_device(cuda_ctx_dst->device);
#ifdef GGML_CUDA_NO_PEER_COPY
    if (backend_src != backend_dst && src_physical != dst_physical) {
        return false;
    }
#endif
    const bool peer_sync = src_physical != dst_physical;

    auto do_copy = [&](const bool sync_src) {
        if (backend_src != backend_dst) {
            if (src_physical == dst_physical) {
                CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(dst), cudaMemcpyDeviceToDevice, cuda_ctx_src->stream()));
            } else {
#ifndef GGML_CUDA_NO_PEER_COPY
                CUDA_CHECK(cudaMemcpyPeerAsync(dst->data, dst_physical, src->data, src_physical, ggml_nbytes(dst), cuda_ctx_src->stream()));
#endif
            }
            if (sync_src) {
                CUDA_CHECK(cudaStreamSynchronize(cuda_ctx_src->stream()));
            }
            if (!cuda_ctx_src->copy_event) {
                ggml_cuda_set_device(cuda_ctx_src->device);
                CUDA_CHECK(cudaEventCreateWithFlags(&cuda_ctx_src->copy_event, cudaEventDisableTiming));
            }
            CUDA_CHECK(cudaEventRecord(cuda_ctx_src->copy_event, cuda_ctx_src->stream()));
            CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx_dst->stream(), cuda_ctx_src->copy_event, 0));
        } else {
            CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(dst), cudaMemcpyDeviceToDevice, cuda_ctx_src->stream()));
            if (sync_src) {
                CUDA_CHECK(cudaStreamSynchronize(cuda_ctx_src->stream()));
            }
        }
    };

    auto slock = ggml_cuda_mmb_lock_readable(src, src->data, ggml_nbytes(src), __func__);
    if (ggml_cuda_mmb_range_has_record_locked(dst->data, ggml_nbytes(dst))) {
        slock.unlock();
        std::unique_lock<std::shared_mutex> ulock(ggml_cuda_mmb_repack_mutex());
        ggml_cuda_mmb_q4k_tile_restore_range_locked(src->data, ggml_nbytes(src), /*ban=*/false);
        ggml_cuda_mmb_check_readable(src, src->data, ggml_nbytes(src), __func__);
        ggml_cuda_mmb_r2_forget_locked(dst->data, ggml_nbytes(dst));
        do_copy(/*sync_src=*/peer_sync);
    } else {
        do_copy(/*sync_src=*/peer_sync);
    }
    return true;
}

static void ggml_backend_cuda_synchronize(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream()));

    GGML_UNUSED(backend);
}

static bool ggml_cuda_is_view_or_noop(const ggml_tensor * t) {
    return ggml_is_empty(t) || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_TRANSPOSE ||
           t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_NONE;
}

#ifdef USE_CUDA_GRAPH
static bool ggml_cuda_graph_debug_enabled() {
    static const bool enabled = ggml_cuda_env_flag("GGML_CUDA_GRAPH_DEBUG");
    return enabled;
}

static bool ggml_cuda_graph_check_compability(ggml_cgraph * cgraph) {

    bool use_cuda_graph = true;
    // Loop over nodes in GGML graph to obtain info needed for CUDA graph

    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_tensor * node = cgraph->nodes[i];

        if (ggml_cuda_is_view_or_noop(node)) {
            continue;
        }

        // [TAG_MUL_MAT_ID_CUDA_GRAPHS]
        if (node->op == GGML_OP_MUL_MAT_ID) {
            const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
            if (ggml_cuda_mul_mat_id_needs_sync(node, cc)) {
                // the mul_mat_id fallback path synchronizes the stream, so we cannot use CUDA graphs
                // ref: https://github.com/ggml-org/llama.cpp/pull/18958
                use_cuda_graph = false;
                if (ggml_cuda_graph_debug_enabled()) {
                    GGML_LOG_DEBUG("%s: disabling CUDA graphs due to unsupported node type\n", __func__);
                }
            }
        }

        if (!use_cuda_graph) {
            break;
        }
    }

    return use_cuda_graph;
}

static const void * ggml_cuda_graph_get_key(ggml_cgraph * cgraph) {
    // nodes[0] alone collides for graphs that share one meta arena (different topologies, or one topology at varying batch width).
    // Mix in the node count, the last node and the shapes of three nodes. A hash collision only resets warmup, the node properties are still checked.
    if (cgraph->n_nodes > 0) {
        uintptr_t k = (uintptr_t) cgraph->nodes[0];
        k ^= (uintptr_t) cgraph->nodes[cgraph->n_nodes - 1] * (uintptr_t) 0x9E3779B97F4A7C15ull;
        k ^= (uintptr_t) cgraph->n_nodes << 4;
        const ggml_tensor * probe[3] = {
            cgraph->nodes[0],
            cgraph->nodes[cgraph->n_nodes / 2],
            cgraph->nodes[cgraph->n_nodes - 1],
        };
        for (int i = 0; i < 3; ++i) {
            for (int d = 0; d < GGML_MAX_DIMS; ++d) {
                k = (k ^ (uintptr_t) probe[i]->ne[d]) * (uintptr_t) 0x100000001B3ull;
            }
        }
        return (const void *) k;
    }
    return cgraph->nodes[0];
}

static ggml_cuda_graph::node_properties ggml_cuda_graph_node_props(const ggml_tensor * node) {
    ggml_cuda_graph::node_properties prop = {};
    memcpy(&prop.node, node, sizeof(ggml_tensor));

    for (int j = 0; j < GGML_MAX_SRC; ++j) {
        if (node->src[j]) {
            prop.node_src_data_ptrs[j] = node->src[j]->data;
            memcpy(prop.node_src_ne[j], node->src[j]->ne, sizeof(prop.node_src_ne[j]));
            memcpy(prop.node_src_nb[j], node->src[j]->nb, sizeof(prop.node_src_nb[j]));
            prop.node_src_type[j] = node->src[j]->type;
        }
    }

    return prop;
}

static bool ggml_cuda_graph_verify_uid() {
#ifndef NDEBUG
    return true;
#else
    static const bool verify = getenv("GGML_CUDA_GRAPH_VERIFY_UID") != nullptr;
    return verify;
#endif
}

// see docs/development/backend-scheduler.md
static bool ggml_cuda_graph_update_required(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph) {
    bool res = false;

    const void * graph_key = ggml_cuda_graph_get_key(cgraph);
    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);

    if (cgraph->uid != 0 &&
        cgraph->uid == graph->uid) {
        if (ggml_cuda_graph_debug_enabled()) {
            GGML_LOG_DEBUG("CUDA Graph id %zu reused\n", cgraph->uid);
        }
        GGML_ASSERT((int)graph->node_props.size() == cgraph->n_nodes);
        if (ggml_cuda_graph_verify_uid()) {
            for (int i = 0; i < cgraph->n_nodes; i++) {
                const ggml_cuda_graph::node_properties prop = ggml_cuda_graph_node_props(cgraph->nodes[i]);
                if (memcmp(&graph->node_props[i], &prop, sizeof(prop)) != 0) {
                    GGML_LOG_ERROR("%s: node %d (%s) changed while cgraph->uid stayed %llu\n",
                            __func__, i, cgraph->nodes[i]->name, (unsigned long long) cgraph->uid);
                    GGML_ABORT("CUDA graph uid reused after node properties changed - see [TAG_CUDA_GRAPH_UID]");
                }
            }
        }
        return false;
    }

    graph->uid = cgraph->uid;

    // Check if the graph size has changed
    if ((int)graph->node_props.size() != cgraph->n_nodes) {
        res = true;
        graph->node_props.resize(cgraph->n_nodes);
    }

    for (int i = 0; i < cgraph->n_nodes; i++) {
        const ggml_cuda_graph::node_properties prop = ggml_cuda_graph_node_props(cgraph->nodes[i]);

        if (res || memcmp(&graph->node_props[i], &prop, sizeof(prop)) != 0) {
            graph->node_props[i] = prop;
            res = true;
        }
    }

    return res;
}

#ifdef USE_CUDA_GRAPH_CLUSTER_CHECK
static std::vector<ggml_cuda_graph_cluster> ggml_cuda_graph_get_clusters(cudaGraph_t cuda_graph, int device) {
    std::vector<ggml_cuda_graph_cluster> clusters;
    static const bool runtime_affected = [] {
        int version = 0;
        CUDA_CHECK(cudaRuntimeGetVersion(&version));
        // TODO: upper bound once fixed in the CUDA runtime
        return version >= 11080;
    }();
    if (!runtime_affected || ggml_cuda_info().devices[device].cc < GGML_CUDA_CC_HOPPER) {
        return clusters;
    }
    size_t n_nodes = 0;
    CUDA_CHECK(cudaGraphGetNodes(cuda_graph, nullptr, &n_nodes));
    std::vector<cudaGraphNode_t> nodes(n_nodes);
    CUDA_CHECK(cudaGraphGetNodes(cuda_graph, nodes.data(), &n_nodes));
    for (size_t i = 0; i < n_nodes; ++i) {
        cudaGraphNodeType type;
        CUDA_CHECK(cudaGraphNodeGetType(nodes[i], &type));
        if (type != cudaGraphNodeTypeKernel) {
            continue;
        }
        cudaLaunchAttributeValue val = {};
        CUDA_CHECK(cudaGraphKernelNodeGetAttribute(nodes[i], cudaLaunchAttributeClusterDimension, &val));
        if (val.clusterDim.x * val.clusterDim.y * val.clusterDim.z > 1) {
            clusters.push_back({ i, val.clusterDim.x, val.clusterDim.y, val.clusterDim.z });
        }
    }
    return clusters;
}
#endif // USE_CUDA_GRAPH_CLUSTER_CHECK

static void ggml_cuda_graph_update_executable(ggml_cuda_graph_instance & instance, cudaGraph_t cuda_graph, int device) {
#ifdef USE_CUDA_GRAPH_CLUSTER_CHECK
    std::vector<ggml_cuda_graph_cluster> clusters = ggml_cuda_graph_get_clusters(cuda_graph, device);
    if (instance.clusters != clusters) {
        if (ggml_cuda_graph_debug_enabled()) {
            GGML_LOG_DEBUG("%s: cluster dims changed, re-instantiating CUDA graph\n", __func__);
        }
        CUDA_CHECK(cudaGraphExecDestroy(instance));
        CUDA_CHECK(cudaGraphInstantiate(&instance.handle, cuda_graph, nullptr, nullptr, 0));
        instance.clusters = std::move(clusters);
        return;
    }
#else
    GGML_UNUSED(device);
#endif // USE_CUDA_GRAPH_CLUSTER_CHECK

#if CUDART_VERSION >= 12000
    cudaGraphExecUpdateResultInfo result_info;
    cudaError_t stat = cudaGraphExecUpdate(instance, cuda_graph, &result_info);
#else
    cudaGraphNode_t errorNode;
    cudaGraphExecUpdateResult result_info;
    cudaError_t stat = cudaGraphExecUpdate(instance, cuda_graph, &errorNode, &result_info);
#endif // CUDART_VERSION >= 12000

    if (stat == cudaErrorGraphExecUpdateFailure) {
        if (ggml_cuda_graph_debug_enabled()) {
            GGML_LOG_DEBUG("%s: CUDA graph update failed\n", __func__);
        }

        // The pre-existing graph exec cannot be updated due to violated constraints
        // so instead clear error and re-instantiate
        (void)cudaGetLastError();
        CUDA_CHECK(cudaGraphExecDestroy(instance));
        instance.handle = nullptr;
        CUDA_CHECK(cudaGraphInstantiate(&instance.handle, cuda_graph, nullptr, nullptr, 0));
    } else {
        GGML_ASSERT(stat == cudaSuccess);
    }
}

// number of ggml nodes per CUDA graph chunk, 0 captures the whole ggml graph as one CUDA graph
static int ggml_cuda_graph_chunk_size() {
    static const int chunk_size = [] {
        const char * env = getenv("GGML_CUDA_GRAPH_CHUNK_SIZE");
        return env != nullptr ? atoi(env) : 512;
    }();
    return chunk_size;
}

// end the capture of chunk `idx`, update or create its executable and launch it
static void ggml_cuda_graph_launch_chunk(ggml_backend_cuda_context * cuda_ctx, ggml_cuda_graph * graph, size_t idx) {
    cudaGraph_t cuda_graph = nullptr;
    CUDA_CHECK(cudaStreamEndCapture(cuda_ctx->stream(), &cuda_graph));

    if (idx < graph->instances.size()) {
        ggml_cuda_graph_update_executable(graph->instances[idx], cuda_graph, cuda_ctx->device);
    } else {
        GGML_ASSERT(idx == graph->instances.size());
        graph->instances.emplace_back();
        CUDA_CHECK(cudaGraphInstantiate(&graph->instances[idx].handle, cuda_graph, nullptr, nullptr, 0));
#ifdef USE_CUDA_GRAPH_CLUSTER_CHECK
        graph->instances[idx].clusters = ggml_cuda_graph_get_clusters(cuda_graph, cuda_ctx->device);
#endif // USE_CUDA_GRAPH_CLUSTER_CHECK
    }
    CUDA_CHECK(cudaGraphDestroy(cuda_graph));

    CUDA_CHECK(cudaGraphLaunch(graph->instances[idx], cuda_ctx->stream()));
}
#endif // USE_CUDA_GRAPH

static bool ggml_cuda_should_fuse_rope_set_rows(const ggml_tensor * rope,
                                                const ggml_tensor * view,
                                                const ggml_tensor * set_rows) {

    if (rope->op != GGML_OP_ROPE || view->op != GGML_OP_VIEW || set_rows->op != GGML_OP_SET_ROWS) {
        return false;
    }
    // ne3 not tested
    if (rope->src[0]->ne[3] != 1) {
        return false;
    }

    if (set_rows->type != GGML_TYPE_F32 && set_rows->type != GGML_TYPE_F16) {
        return false;
    }

    if (set_rows->src[1]->type != GGML_TYPE_I64) {
        return false;
    }

    // The view should flatten two dims of rope into one dim
    if (!ggml_is_contiguous(view) || view->ne[0] != rope->ne[0] * rope->ne[1]) {
        return false;
    }

    // Only norm/neox/multi shaders have the fusion code
    const int mode = ((const int32_t *) rope->op_params)[2];
    if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX &&
        mode != GGML_ROPE_TYPE_MROPE && mode != GGML_ROPE_TYPE_IMROPE) {
        return false;
    }

    return true;
}

static bool ggml_cuda_should_fuse_rms_norm_mul_rope(const ggml_tensor * rms_norm,
                                                    const ggml_tensor * mul,
                                                    const ggml_tensor * rope) {
    if (rms_norm->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL || rope->op != GGML_OP_ROPE) {
        return false;
    }

    if (rms_norm->src[0]->type != GGML_TYPE_F32 || rms_norm->type != GGML_TYPE_F32 ||
        mul->src[0]->type != GGML_TYPE_F32 || mul->src[1]->type != GGML_TYPE_F32 ||
        mul->type != GGML_TYPE_F32 || rope->type != GGML_TYPE_F32) {
        return false;
    }

    if (rope->src[0] != mul) {
        return false;
    }

    //if rms norm is the B operand, then we don't handle broadcast
    if (rms_norm == mul->src[1] && !ggml_are_same_shape(mul->src[0], rms_norm)) {
        return false;
    }

    if (!ggml_are_same_shape(rms_norm, mul)) {
        return false;
    }

    //rms_norm kernel assumes contiguous rows
    if (!ggml_is_contiguous_rows(rms_norm->src[0]) ||
        !ggml_is_contiguous_rows(mul->src[0]) || !ggml_is_contiguous_rows(mul->src[1])) {
        return false;
    }

    // the fused kernel handles the norm/neox rope modes only
    const int mode = ((const int32_t *) rope->op_params)[2];
    if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX) {
        return false;
    }

    const int n_dims = ((const int32_t *) rope->op_params)[1];
    if (n_dims % 2 != 0 || rope->src[0]->ne[0] % 2 != 0) {
        return false;
    }

    // ggml_rope_set_offset is not yet supported in the fused kernel
    const int n_offs = ((const int32_t *) rope->op_params)[15];
    if (n_offs != 0) {
        return false;
    }

    return true;
}

// match gated_delta_net + the strided cpy that scatters its state snapshots into the cache
// (slot i -> rollback group i, slot 0 newest), so the kernel can write them and skip the cpy.
static int ggml_cuda_try_gdn_cache_fusion(
        const ggml_cgraph * cgraph, int node_idx, ggml_cuda_gated_delta_net_fused_cache & fused_state_cpy) {
    const ggml_tensor * gdn = cgraph->nodes[node_idx];
    // the kernel skips the snapshot tail, so the gdn output must not be a graph output
    if (gdn->op != GGML_OP_GATED_DELTA_NET || gdn->type != GGML_TYPE_F32 ||
        (gdn->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }

    const ggml_tensor * src_v     = gdn->src[2];
    const int64_t       S_v       = src_v->ne[0];
    const int64_t       H         = src_v->ne[1];
    const int64_t       n_tokens  = src_v->ne[2];
    const int64_t       n_seqs    = src_v->ne[3];
    const int64_t       D         = S_v * S_v * H;
    const int64_t       K         = ggml_get_op_params_i32(gdn, 0); // snapshot slot count
    const int64_t       n_written = std::min<int64_t>(n_tokens, K); // newest n_written slots are written

    // snapshot tail starts right after the attention scores
    const size_t tail_off = ggml_row_size(GGML_TYPE_F32, S_v * H * n_tokens * n_seqs);

    // snapshot cpy is the first real node after the gdn (skip views/no-ops)
    const ggml_tensor * cpy  = nullptr;
    int                 skip = 0;
    for (int j = node_idx + 1; j < cgraph->n_nodes && cpy == nullptr; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return 0;
        }
        cpy  = n;
        skip = j - node_idx;
    }
    if (cpy == nullptr) {
        return 0;
    }

    const ggml_tensor * src = cpy->src[0]; // view of the gdn snapshot tail
    const ggml_tensor * dst = cpy->src[1]; // cache view the kernel writes to

    // src must be this gdn's snapshot tail (contiguous, at the tail offset)
    if (src->op != GGML_OP_VIEW || src->view_src != gdn || src->view_offs != tail_off ||
        !ggml_is_contiguous(src)) {
        return 0;
    }

    // dst is the [D, n_seqs, n_written] cache view; require nb[1] == D (the per-seq stride the kernel
    // assumes). ggml_cpy pins src to the same element count.
    const std::array<int64_t, GGML_MAX_DIMS> expected_ne = { D, n_seqs, n_written, 1 };
    if (dst->op != GGML_OP_VIEW || dst->type != GGML_TYPE_F32 || dst->data == nullptr ||
        !std::equal(expected_ne.begin(), expected_ne.end(), dst->ne) ||
        dst->nb[0] != ggml_type_size(GGML_TYPE_F32) || dst->nb[1] != (size_t) ggml_row_size(GGML_TYPE_F32, D)) {
        return 0;
    }

    fused_state_cpy.data        = (float *) dst->data; // rollback group 0 (newest)
    fused_state_cpy.slot_stride = K > 1 ? (int64_t) (dst->nb[2] / sizeof(float)) : 0;
    return skip;
}

// match ssm_scan + the strided cpy that scatters its state snapshots into the cache, so the kernel writes them and skips the cpy
static int ggml_cuda_try_ssm_scan_cache_fusion(
        const ggml_cgraph * cgraph, int node_idx, ggml_cuda_ssm_scan_fused_cache & fused_state_cpy) {
    const ggml_tensor * ssm = cgraph->nodes[node_idx];
    // the kernel skips the snapshot tail, so the scan output must not be a graph output
    if (ssm->op != GGML_OP_SSM_SCAN || ssm->type != GGML_TYPE_F32 || (ssm->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }

    const int64_t K = ggml_get_op_params_i32(ssm, 0); // snapshot slot count

    const ggml_tensor * s = ssm->src[0];
    const ggml_tensor * x = ssm->src[1];
    const ggml_tensor * A = ssm->src[3];

    const int64_t d_state = s->ne[0];
    const int64_t D       = d_state * s->ne[1] * x->ne[1]; // d_state * head_dim * n_head
    const int64_t n_tok   = x->ne[2];
    const int64_t n_seqs  = x->ne[3];

    // only the mamba-2 kernels (group scan and SSD) write to the cache; mamba-1 still uses the cpy
    if (A->nb[1] != sizeof(float) || (d_state != 96 && d_state != 128 && d_state != 256)) {
        return 0;
    }

    // the scan reads its input rows from the cache (picked by ids), so with more than one seq a seq can read a row that another seq writes in the same launch
    if (n_seqs != 1) {
        return 0;
    }

    const int64_t n_written = std::min<int64_t>(n_tok, K);
    const size_t  tail_off  = ggml_row_size(GGML_TYPE_F32, ggml_nelements(x));

    // snapshot cpy is the first real node after the scan (skip views/no-ops)
    const ggml_tensor * cpy  = nullptr;
    int                 skip = 0;
    for (int j = node_idx + 1; j < cgraph->n_nodes && cpy == nullptr; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return 0;
        }
        cpy  = n;
        skip = j - node_idx;
    }
    if (cpy == nullptr) {
        return 0;
    }

    const ggml_tensor * src = cpy->src[0]; // view of the scan snapshot tail
    const ggml_tensor * dst = cpy->src[1]; // cache view the kernel writes to

    // src must be this scan's snapshot tail (contiguous, at the tail offset)
    if (src->op != GGML_OP_VIEW || src->view_src != ssm || src->view_offs != tail_off ||
        !ggml_is_contiguous(src)) {
        return 0;
    }

    // dst is the [D, n_seqs, n_written] cache view; require nb[1] == D, the per-seq stride the kernel takes from src0->nb[3]
    const std::array<int64_t, GGML_MAX_DIMS> expected_ne = { D, n_seqs, n_written, 1 };
    if (dst->op != GGML_OP_VIEW || dst->type != GGML_TYPE_F32 || dst->data == nullptr ||
        !std::equal(expected_ne.begin(), expected_ne.end(), dst->ne) ||
        dst->nb[0] != ggml_type_size(GGML_TYPE_F32) || dst->nb[1] != (size_t) ggml_row_size(GGML_TYPE_F32, D)) {
        return 0;
    }

    fused_state_cpy.data        = (float *) dst->data; // rollback slot 0 (newest)
    fused_state_cpy.slot_stride = K > 1 ? (int64_t) (dst->nb[2] / sizeof(float)) : 0;
    return skip;
}

// expert group selection from build_moe_ffn (n_expert_groups > 1)
// src0/src1 index into this table, -1 is the (biased) probs, -2 is not checked
static const struct {
    ggml_op op;
    int     src0;
    int     src1;
} topk_moe_group_pattern[] = {
    { GGML_OP_RESHAPE,  -1, -2 }, //  0: [n_exp_per_group, n_expert_groups, n_tokens]
    { GGML_OP_RESHAPE,   0, -2 }, //  1: [1, n_exp_per_group, n_expert_groups, n_tokens]
    { GGML_OP_ARGSORT,   0, -2 }, //  2
    { GGML_OP_VIEW,      2, -2 }, //  3: top-2 per group
    { GGML_OP_GET_ROWS,  1,  3 }, //  4
    { GGML_OP_RESHAPE,   4, -2 }, //  5
    { GGML_OP_SUM_ROWS,  5, -2 }, //  6: group scores
    { GGML_OP_RESHAPE,   6, -2 }, //  7
    { GGML_OP_ARGSORT,   7, -2 }, //  8
    { GGML_OP_VIEW,      8, -2 }, //  9: top n_group_used groups
    { GGML_OP_GET_ROWS,  0,  9 }, // 10
    { GGML_OP_FILL,      0, -2 }, // 11
    { GGML_OP_SET_ROWS, 10,  9 }, // 12: unused groups -> -inf
    { GGML_OP_RESHAPE,  12, -2 }, // 13: [n_expert, n_tokens]
};

static bool ggml_cuda_topk_moe_group_fusion(const struct ggml_cgraph * cgraph, int node_idx, const ggml_tensor * selection, ggml_cuda_topk_moe_args & args) {
    const int n_ops = (int) std::size(topk_moe_group_pattern);
    if (node_idx + n_ops > cgraph->n_nodes) {
        return false;
    }

    ggml_tensor ** nodes = cgraph->nodes + node_idx;
    auto src_ok = [&](const ggml_tensor * src, int idx) {
        return idx == -2 || src == (idx == -1 ? selection : nodes[idx]);
    };

    for (int i = 0; i < n_ops; i++) {
        const auto & p = topk_moe_group_pattern[i];
        if (nodes[i]->op != p.op || !src_ok(nodes[i]->src[0], p.src0) || !src_ok(nodes[i]->src[1], p.src1)) {
            return false;
        }
    }

    const int n_groups     = nodes[0]->ne[1];
    const int n_group_used = nodes[9]->ne[0];

    if (nodes[3]->ne[0] != 2 || nodes[12]->src[2] != nodes[11] || ggml_get_op_params_f32(nodes[11], 0) != -INFINITY ||
            n_groups > WARP_SIZE) {
        return false;
    }

    args.n_groups     = n_groups;
    args.n_group_used = n_group_used;
    return true;
}

static bool ggml_cuda_topk_moe_fusion(const struct ggml_cgraph * cgraph, int node_idx, ggml_cuda_topk_moe_args & args) {
    args.sigmoid         = false;
    args.sqrt_softplus   = false;
    args.softmax         = false;
    args.delayed_softmax = false;
    args.prob_bias       = false;
    args.norm            = false;
    args.n_groups        = 0;
    args.n_group_used    = 0;

    const int      n_nodes = cgraph->n_nodes;
    ggml_tensor ** nodes   = cgraph->nodes;

    if (nodes[node_idx]->op == GGML_OP_SOFT_MAX) {
        args.softmax = true;
    }

    if (nodes[node_idx]->op == GGML_OP_UNARY) {
        const ggml_unary_op unary_op = ggml_get_unary_op(nodes[node_idx]);
        if (unary_op == GGML_UNARY_OP_SIGMOID) {
            args.sigmoid = true;
        } else if (unary_op == GGML_UNARY_OP_SOFTPLUS && node_idx + 1 < n_nodes &&
                   nodes[node_idx + 1]->op == GGML_OP_SQRT && nodes[node_idx + 1]->src[0] == nodes[node_idx]) {
            // sqrt(softplus(x)) scoring (DeepSeek-V4)
            args.sqrt_softplus = true;
            node_idx++;
        } else {
            return false;
        }
    }

    if (nodes[node_idx]->op == GGML_OP_ARGSORT) {
        args.delayed_softmax = true;
    }

    node_idx++;

    if (args.sigmoid || args.sqrt_softplus || args.softmax) {
        // SOFTMAX -> RESHAPE
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_RESHAPE ||
                nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        ggml_tensor * probs_reshaped = nodes[node_idx];
        node_idx++;

        if (node_idx >= n_nodes) {
            return false;
        }

        // src of bias add is the unreshaped probs (-2 instead of -1)
        const ggml_tensor * selection = nodes[node_idx - 2];
        if (nodes[node_idx]->op == GGML_OP_ADD && nodes[node_idx]->src[0] == selection) {
            args.prob_bias = true;
            selection = nodes[node_idx];
            node_idx++;
        }

        if (ggml_cuda_topk_moe_group_fusion(cgraph, node_idx, selection, args)) {
            node_idx += (int) std::size(topk_moe_group_pattern);
            selection = nodes[node_idx - 1];
        }

        // RESHAPE/ADD/group mask -> ARGSORT
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_ARGSORT || nodes[node_idx]->src[0] != selection) {
            return false;
        }

        node_idx++;

        // ARGSORT-> VIEW
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_VIEW ||
                nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }

        // kept groups must hold all used experts
        if (args.n_groups > 0 && nodes[node_idx]->ne[0] > args.n_group_used * (probs_reshaped->ne[1] / args.n_groups)) {
            return false;
        }
        node_idx++;

        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_GET_ROWS) {
            return false;
        }

        // GET_ROWS
        if (nodes[node_idx]->src[0] != probs_reshaped || nodes[node_idx]->src[1] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;
    } else if (args.delayed_softmax) {
        if (node_idx - 2 < 0) {
            return false;
        }
        ggml_tensor * probs_reshaped = nodes[node_idx - 2];

        // VIEW->ARGSORT
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_VIEW ||
            nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;

        // GET_ROWS
        if (node_idx >= n_nodes || nodes[node_idx]->src[1] != nodes[node_idx - 1] ||
                nodes[node_idx]->src[0] != probs_reshaped) {
            return false;
        }
        node_idx++;

        static const std::vector<ggml_op> remaining_ops = { GGML_OP_RESHAPE, GGML_OP_SOFT_MAX, GGML_OP_RESHAPE };

        for (const ggml_op op : remaining_ops) {
            if (node_idx >= n_nodes || nodes[node_idx]->op != op || nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
                return false;
            }
            node_idx++;
        }
    }

    // At this point we can check for norm + scale. Everything is now at least valid till the norm
    if (node_idx >= n_nodes) {
        return true;
    }

    if (nodes[node_idx]->op == GGML_OP_RESHAPE) {
        //check RESHAPE->SUM_ROWS->CLAMP->DIV->RESHAPE
        static const std::vector<ggml_op> norm_ops = { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP };

        args.norm = true;
        for (const ggml_op op : norm_ops) {
            if (nodes[node_idx]->op == op && nodes[node_idx]->src[0] == nodes[node_idx - 1]) {
                node_idx++;
            } else {
                args.norm = false;
                return true;
            }
        }

        // DIV <- CLAMP, RESHAPE
        if (nodes[node_idx]->op != GGML_OP_DIV || nodes[node_idx]->src[1] != nodes[node_idx - 1] ||
            nodes[node_idx]->src[0] != nodes[node_idx - 3]) {
            args.norm = false;
            return true;
        }
        node_idx++;

        if (nodes[node_idx]->op != GGML_OP_RESHAPE || nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            args.norm = false;
            return true;
        }

        node_idx++;
    }

    if (nodes[node_idx]->op == GGML_OP_SCALE && nodes[node_idx]->src[0] == nodes[node_idx - 1]) {
        args.scale = true;
    }

    return true;
}

// returns whether the write (out) nodes overwrite the read nodes in operation
static bool ggml_cuda_check_fusion_memory_ranges(const ggml_cgraph * cgraph,
                                                 const int           node_idx,
                                                 const int           node_count,
                                                 const int *         out_nodes,
                                                 const int           out_count,
                                                 const bool          is_topk_moe = false,
                                                 const bool          topk_moe_logits_copied = false) {
    auto nodes_overlap = [&](const ggml_tensor * a, const ggml_tensor * b) {
        const int64_t a_start = (int64_t) a->data;
        const int64_t a_end   = a_start + ggml_backend_buft_get_alloc_size(a->buffer->buft, a);

        const int64_t b_start = (int64_t) b->data;
        const int64_t b_end   = b_start + ggml_backend_buft_get_alloc_size(b->buffer->buft, b);

        if ((b_start <= a_start && a_start < b_end) || (a_start <= b_start && b_start < a_end)) {
            return true;
        }

        return false;
    };

    bool is_ok = true;
    // one block reads all logits before it writes, so logits may alias the out nodes
    const ggml_tensor * logits_may_alias = nullptr;
    if (is_topk_moe && (topk_moe_logits_copied || ggml_nrows(cgraph->nodes[node_idx]) <= TOPK_MOE_ROWS_PER_BLOCK)) {
        logits_may_alias = cgraph->nodes[node_idx]->src[0];
    }

    for (int i = 0; i < out_count; ++i) {
        const ggml_tensor * dst = cgraph->nodes[out_nodes[i]];

        for (int j = node_idx; j < node_idx + node_count; ++j) {
            // Loop over all srcs of all nodes in the fusion. If the src overlaps
            // the destination and the src is not an intermediate node that's being
            // elided, then disable fusion.

            for (int src_idx = 0; src_idx < GGML_MAX_SRC; ++src_idx) {
                const ggml_tensor * src = cgraph->nodes[j]->src[src_idx];

                if (!src || src->op == GGML_OP_NONE || src == logits_may_alias) {
                    continue;
                }

                if (nodes_overlap(dst, src)) {
                    bool found = false;

                    for (int k = node_idx; k < j; ++k) {
                        if (cgraph->nodes[k] == src) {
                            found = true;
                            break;
                        }
                    }

                    if (!found) {
                        is_ok = false;
                        break;
                    }
                }
            }
        }
    }

    return is_ok;
}

// The long form spans 2*k + 1 nodes. ggml_can_fuse_subgraph() accepts at most
// 31 nodes, so k <= 15; larger values use the per-operation path.
static constexpr int MOE_WEIGHTED_REDUCTION_MAX_EXPERTS = 15;

struct ggml_cuda_moe_weighted_reduction_match {
    const ggml_tensor * experts      = nullptr;
    const ggml_tensor * expert_scale = nullptr;
    const ggml_tensor * weights      = nullptr;
    ggml_tensor *       dst          = nullptr;
    int                 node_count   = 0;
};

static bool ggml_cuda_match_moe_weighted_reduction(
        const ggml_cgraph * cgraph,
        int node_idx,
        ggml_cuda_moe_weighted_reduction_match & match) {
    const ggml_tensor * first = cgraph->nodes[node_idx];
    if (first->op != GGML_OP_MUL || first->type != GGML_TYPE_F32 || !ggml_is_contiguous(first)) {
        return false;
    }

    auto split_mul = [](const ggml_tensor * mul, const ggml_tensor *& full, const ggml_tensor *& broadcast) {
        auto is_weights = [mul](const ggml_tensor * tensor) {
            return tensor && tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor) && tensor->ne[0] == 1 &&
                tensor->ne[1] == mul->ne[1] && tensor->ne[2] == mul->ne[2] && tensor->ne[3] == mul->ne[3];
        };
        auto is_experts = [mul](const ggml_tensor * tensor) {
            return tensor && tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor) &&
                ggml_are_same_shape(tensor, mul);
        };

        if (is_experts(mul->src[0]) && is_weights(mul->src[1])) {
            full      = mul->src[0];
            broadcast = mul->src[1];
            return true;
        }
        if (is_experts(mul->src[1]) && is_weights(mul->src[0])) {
            full      = mul->src[1];
            broadcast = mul->src[0];
            return true;
        }
        return false;
    };

    const ggml_tensor * weighted     = first;
    const ggml_tensor * experts      = nullptr;
    const ggml_tensor * expert_scale = nullptr;
    const ggml_tensor * weights      = nullptr;
    int                 mul_count    = 1;

    // Match both structural forms:
    //   (experts * expert_scale) * router_weight
    //   experts * router_weight
    // The matcher does not depend on the model or quantization type.
    if (node_idx + 1 < cgraph->n_nodes) {
        const ggml_tensor * second = cgraph->nodes[node_idx + 1];
        const ggml_tensor * scaled = nullptr;
        const ggml_tensor * route  = nullptr;
        const ggml_tensor * raw    = nullptr;
        const ggml_tensor * scale  = nullptr;
        if (second->op == GGML_OP_MUL && second->type == GGML_TYPE_F32 && ggml_is_contiguous(second) &&
                split_mul(second, scaled, route) && scaled == first && split_mul(first, raw, scale)) {
            weighted     = second;
            experts      = raw;
            expert_scale = scale;
            weights      = route;
            mul_count    = 2;
        }
    }

    if (experts == nullptr && !split_mul(first, experts, weights)) {
        return false;
    }

    const int     n_expert_used = (int) weighted->ne[1];
    const int64_t n_tokens      = weighted->ne[2] * weighted->ne[3];
    if (n_expert_used < 2 || n_expert_used > MOE_WEIGHTED_REDUCTION_MAX_EXPERTS) {
        return false;
    }

    const int node_count = 2 * n_expert_used + mul_count - 1;
    if (node_idx + node_count > cgraph->n_nodes) {
        return false;
    }

    std::vector<ggml_op> ops(node_count, GGML_OP_VIEW);
    ops[0] = GGML_OP_MUL;
    if (mul_count == 2) {
        ops[1] = GGML_OP_MUL;
    }
    std::vector<const ggml_tensor *> views;
    views.reserve(n_expert_used);
    const ggml_tensor * previous = nullptr;
    int n_adds = 0;
    for (int offset = mul_count; offset < node_count; ++offset) {
        const ggml_tensor * candidate = cgraph->nodes[node_idx + offset];
        ops[offset] = candidate->op;

        if (candidate->op == GGML_OP_VIEW) {
            const int expert = (int) views.size();
            if (expert >= n_expert_used || candidate->src[0] != weighted || candidate->view_src != weighted ||
                    candidate->type != GGML_TYPE_F32 || candidate->ne[0] != weighted->ne[0] ||
                    candidate->ne[1] != n_tokens || candidate->ne[2] != 1 || candidate->ne[3] != 1 ||
                    candidate->nb[0] != weighted->nb[0] || candidate->nb[1] != weighted->nb[2] ||
                    candidate->view_offs != (size_t) expert * weighted->nb[1]) {
                return false;
            }
            views.push_back(candidate);
            continue;
        }

        if (candidate->op != GGML_OP_ADD || views.size() < 2 || n_adds + 1 >= (int) views.size()) {
            return false;
        }
        const ggml_tensor * lhs = n_adds == 0 ? views[0] : previous;
        const ggml_tensor * rhs = views[n_adds + 1];
        if (candidate->src[0] != lhs || candidate->src[1] != rhs || candidate->type != GGML_TYPE_F32) {
            return false;
        }
        previous = candidate;
        ++n_adds;
    }

    if ((int) views.size() != n_expert_used || n_adds != n_expert_used - 1 || previous == nullptr) {
        return false;
    }
    if (!ggml_is_contiguous(previous) || previous->ne[0] != weighted->ne[0] ||
            previous->ne[1] != n_tokens || previous->ne[2] != 1 || previous->ne[3] != 1) {
        return false;
    }

    const int output_idx = node_idx + node_count - 1;
    if (!ggml_can_fuse_subgraph(cgraph, node_idx, node_count, ops.data(), &output_idx, 1)) {
        return false;
    }

    match.experts      = experts;
    match.expert_scale = expert_scale;
    match.weights      = weights;
    match.dst          = cgraph->nodes[output_idx];
    match.node_count   = node_count;
    return true;
}

// Runs the fused topk-moe. When the allocator placed weights/ids over the logits (they are dead after the gating
// activation in the unfused graph), the kernel reads a private copy of the logits instead of declining the fusion.
// Otherwise buffer placement picks between fused and unfused routing, which round differently, so the model output
// would change with allocation.
struct ggml_cuda_topk_moe_match {
    ggml_cuda_topk_moe_args args;
    int                 n_ops        = 0;
    int                 out_nodes[2] = { 0, 0 };
    const ggml_tensor * logits       = nullptr;
    ggml_tensor *       weights      = nullptr;
    ggml_tensor *       ids          = nullptr;
    const ggml_tensor * bias         = nullptr;
    const ggml_tensor * clamp        = nullptr;
    const ggml_tensor * scale        = nullptr;
};

// the fusable softmax/sigmoid -> top-k -> get_rows (-> norm, scale) chain of an MoE router starting at node i
static bool ggml_cuda_match_topk_moe(const ggml_cgraph * cgraph, const int i, ggml_cuda_topk_moe_match & m) {
    const ggml_tensor * node = cgraph->nodes[i];
    if (node->op != GGML_OP_UNARY && node->op != GGML_OP_SOFT_MAX && node->op != GGML_OP_ARGSORT) {
        return false;
    }
    ggml_cuda_topk_moe_args & args = m.args;
    if (!ggml_cuda_topk_moe_fusion(cgraph, i, args)) {
        return false;
    }
    std::vector<ggml_op> ops;
    ops.reserve(13);  // max ops; avoids gcc -Wstringop-overflow false positive

    m.logits = node->src[0];
    if (!args.delayed_softmax) {
        if (args.sigmoid) {
            ops.insert(ops.end(), { GGML_OP_UNARY });
        } else if (args.sqrt_softplus) {
            ops.insert(ops.end(), { GGML_OP_UNARY, GGML_OP_SQRT });
        } else {
            ops.insert(ops.end(), { GGML_OP_SOFT_MAX });
        }
        ops.push_back(GGML_OP_RESHAPE);
        if (args.prob_bias) {
            ops.push_back(GGML_OP_ADD);
            m.bias = cgraph->nodes[i + ops.size() - 1]->src[1];
        }
        if (args.n_groups > 0) {
            for (const auto & p : topk_moe_group_pattern) {
                ops.push_back(p.op);
            }
        }
        ops.insert(ops.end(), { GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS });
        m.out_nodes[0] = i + ops.size() - 2;
        m.ids = cgraph->nodes[m.out_nodes[0]];

        if (args.norm) {
            ops.insert(ops.end(),
                       { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE });
            m.clamp = cgraph->nodes[i + ops.size() - 3];
        }
        if (args.scale) {
            ops.insert(ops.end(), { GGML_OP_SCALE });
            m.scale = cgraph->nodes[i + ops.size() - 1];
        }

        m.weights      = cgraph->nodes[i + ops.size() - 1];
        m.out_nodes[1] = i + ops.size() - 1;
        m.n_ops        = (int) ops.size();
        return ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), m.out_nodes, 2) &&
            ggml_cuda_should_use_topk_moe(node, m.logits, m.weights, m.ids);
    }
    if (!args.norm && !args.prob_bias) {
        //special case gpt-oss, no norm, no bias.
        ops.insert(ops.end(), { GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS, GGML_OP_RESHAPE,
                                GGML_OP_SOFT_MAX, GGML_OP_RESHAPE });
        m.weights = cgraph->nodes[i + 5];
        m.ids     = cgraph->nodes[i + 1];
        const ggml_tensor * softmax = cgraph->nodes[i + 4];

        m.out_nodes[0] = i + 1;
        m.out_nodes[1] = i + 5;
        m.n_ops        = (int) ops.size();
        return ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), m.out_nodes, 2) &&
            ggml_cuda_should_use_topk_moe(softmax, m.logits, m.weights, m.ids);
    }
    return false;
}

static bool ggml_cuda_try_topk_moe(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int node_idx,
                                   int node_count, const int * out_nodes, const ggml_tensor * logits,
                                   ggml_tensor * weights, ggml_tensor * ids, const ggml_tensor * clamp,
                                   const ggml_tensor * scale, const ggml_tensor * bias,
                                   const ggml_cuda_topk_moe_args & args) {
    if (ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, node_count, out_nodes, 2, /*is_topk_moe=*/true)) {
        ggml_cuda_op_topk_moe(ctx, logits, weights, ids, clamp, scale, bias, args);
        return true;
    }
    if (!ggml_is_contiguous(logits) ||
        !ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, node_count, out_nodes, 2, true, true)) {
        return false;
    }
    ggml_cuda_pool_alloc<char> copy(ctx.pool(), ggml_nbytes(logits));
    CUDA_CHECK(cudaMemcpyAsync(copy.get(), logits->data, ggml_nbytes(logits), cudaMemcpyDeviceToDevice, ctx.stream()));
    ggml_tensor tmp = *logits;
    tmp.data = copy.get();
    ggml_cuda_op_topk_moe(ctx, &tmp, weights, ids, clamp, scale, bias, args);
    return true;
}

// match the Qwen3.5 Gated DeltaNet decode chain
//     concat(conv_state, qkv^T) -> cpy(conv state shift -> cache) -> get_rows(state cache) -> ssm_conv -> silu
//     -> l2_norm(q) -> l2_norm(k) -> add(alpha, dt_bias) -> softplus -> mul(A) -> sigmoid(beta)
//     -> gated_delta_net -> cpy(new state -> cache) -> rms_norm -> mul(norm weight)
// for one sequence with S == 128 and at most 8 tokens and rollback slots.
// Returns the number of nodes to skip after the concat (0 when the pattern does not match).
static int ggml_cuda_try_gdn_decode_fusion(const ggml_cgraph * cgraph, int node_idx, ggml_cuda_gdn_decode_args & args) {
    const ggml_tensor * concat = cgraph->nodes[node_idx];
    if (concat->op != GGML_OP_CONCAT || concat->type != GGML_TYPE_F32 || ggml_get_op_params_i32(concat, 0) != 0) {
        return 0;
    }
    const int64_t d_conv = 4;
    const int64_t C      = concat->ne[1];
    const int64_t n_tokens = concat->src[1]->ne[0];
    if (n_tokens < 1 || n_tokens > 8 || concat->ne[0] != d_conv - 1 + n_tokens ||
        concat->ne[2] != 1 || concat->ne[3] != 1 || !ggml_is_contiguous(concat)) {
        return 0;
    }
    const ggml_tensor * conv_state = concat->src[0]; // [d_conv-1, C, 1]
    const ggml_tensor * qkv_t      = concat->src[1]; // [n_tokens, C, 1]
    if (conv_state->type != GGML_TYPE_F32 || qkv_t->type != GGML_TYPE_F32 ||
        conv_state->ne[0] != d_conv - 1 || conv_state->ne[1] != C || conv_state->ne[2] != 1 || !ggml_is_contiguous(conv_state) ||
        qkv_t->ne[0] != n_tokens || qkv_t->ne[1] != C || qkv_t->ne[2] != 1 || qkv_t->ne[3] != 1 ||
        qkv_t->nb[1] % sizeof(float) != 0 || qkv_t->nb[0] % sizeof(float) != 0) {
        return 0;
    }

    // collect the following compute nodes
    constexpr int n_ops = 14;
    const ggml_op expected[n_ops] = {
        GGML_OP_CPY, GGML_OP_GET_ROWS, GGML_OP_SSM_CONV, GGML_OP_UNARY, GGML_OP_L2_NORM, GGML_OP_L2_NORM,
        GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_UNARY, GGML_OP_GATED_DELTA_NET, GGML_OP_CPY,
        GGML_OP_RMS_NORM, GGML_OP_MUL,
    };
    const ggml_tensor * n[n_ops];
    int idx[n_ops];
    int found = 0;
    int last  = node_idx;
    const ggml_tensor * conv_cpy[8];
    int n_conv_cpy = 0;
    // qwen4exp (build_gdn_l2_norm) spells the q/k L2 norm as RMS_NORM(x, eps) -> SCALE(mul, add): accept the
    // pair in place of each single L2_NORM at positions 4/5 without changing the 14-entry op list. The extra
    // SCALE nodes are absorbed into positions 4/5 and only widen the skipped range, so idx[] keeps pointing
    // at the logical ops (in particular idx[10] is still the gated delta net).
    int qk_mode = -1; // -1: undecided, 0: L2_NORM, 1: RMS_NORM + SCALE
    const ggml_tensor * qk_scale[2] = { nullptr, nullptr };
    // build_conv_state_store with rollback slots (n_rs_seq > 0) stores the conv windows as
    //   s_slot_rev = CPY_I32(SCALE(ARANGE(0, K, 1), -1, K - 1)); SET_ROWS(slots, windows(concat), VIEW(s_slot_rev, K - Kw .. K))
    // instead of the per-slot CPYs. The fused kernel writes the same windows into the same slots, so the four nodes
    // take position 0 (the SET_ROWS stands for the conv store) and the slot order is checked below.
    const ggml_tensor * rb_arange = nullptr, * rb_scale = nullptr, * rb_cast = nullptr, * rb_set = nullptr;
    for (int j = node_idx + 1; j < cgraph->n_nodes && found < n_ops; ) {
        const ggml_tensor * t = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(t)) {
            ++j;
            continue;
        }
        if (found == 0 && t->op == GGML_OP_ARANGE) {
            int jj = j;
            auto next_compute = [&]() -> const ggml_tensor * {
                for (++jj; jj < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[jj]); ++jj) {}
                return jj < cgraph->n_nodes ? cgraph->nodes[jj] : nullptr;
            };
            rb_arange = t;
            rb_scale  = next_compute();
            rb_cast   = next_compute();
            rb_set    = next_compute();
            if (!rb_scale || !rb_cast || !rb_set || rb_set->op != GGML_OP_SET_ROWS || rb_set->type != GGML_TYPE_F32) {
                return 0;
            }
            n[0]   = rb_set;
            idx[0] = jj;
            last   = jj;
            found  = 1;
            j      = jj + 1;
            continue;
        }
        if (t->type != GGML_TYPE_F32) {
            return 0;
        }
        if (found == 1 && t->op == GGML_OP_CPY && !rb_set) {
            if (n_conv_cpy == 8) {
                return 0;
            }
            conv_cpy[n_conv_cpy++] = t;
            last = j++;
            continue;
        }
        if (found == 4 || found == 5) {
            const int iqk = found - 4;
            if (t->op == GGML_OP_L2_NORM) {
                if (qk_mode == 1) {
                    return 0;
                }
                qk_mode = 0;
            } else if (t->op == GGML_OP_RMS_NORM && t->src[1] == nullptr) {
                if (qk_mode == 0) {
                    return 0;
                }
                qk_mode = 1;
                int j_scale = j + 1;
                while (j_scale < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j_scale])) {
                    ++j_scale;
                }
                if (j_scale >= cgraph->n_nodes) {
                    return 0;
                }
                const ggml_tensor * s = cgraph->nodes[j_scale];
                if (s->op != GGML_OP_SCALE || s->type != GGML_TYPE_F32 || s->src[0] != t ||
                    s->src[1] != nullptr || !ggml_is_contiguous(s) || !ggml_are_same_shape(s, t)) {
                    return 0;
                }
                qk_scale[iqk] = s;
                n[found]   = t;
                idx[found] = j;
                last       = j_scale;
                ++found;
                j = j_scale + 1;
                continue;
            } else {
                return 0;
            }
        } else if (t->op != expected[found]) {
            return 0;
        }
        if (found == 0) {
            conv_cpy[n_conv_cpy++] = t;
        }
        n[found]   = t;
        idx[found] = j;
        last       = j;
        ++found;
        ++j;
    }
    if (found != n_ops) {
        return 0;
    }
    // intermediates must not be graph outputs
    if (concat->flags & GGML_TENSOR_FLAG_OUTPUT) {
        return 0;
    }
    for (int k = 0; k < n_ops; ++k) {
        if (k != 0 && k != 11 && k != 13 && (n[k]->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return 0;
        }
    }
    for (int k = 0; k < 2; ++k) {
        if (qk_scale[k] && (qk_scale[k]->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return 0;
        }
    }

    const ggml_tensor * get_rows = n[1];
    const ggml_tensor * ssm_conv = n[2];
    const ggml_tensor * silu     = n[3];
    const ggml_tensor * l2_q     = n[4];
    const ggml_tensor * l2_k     = n[5];
    const ggml_tensor * add      = n[6];
    const ggml_tensor * softplus = n[7];
    const ggml_tensor * mul_a    = n[8];
    const ggml_tensor * sigmoid  = n[9];
    const ggml_tensor * gdn      = n[10];
    const ggml_tensor * rms      = n[12];
    const ggml_tensor * mul_w    = n[13];

    auto is_view_of = [](const ggml_tensor * t, const ggml_tensor * src, size_t offs) {
        return t == src ? offs == 0 : (t->view_src == src && t->view_offs == offs);
    };

    const int64_t K = ggml_get_op_params_i32(gdn, 0);
    if (K < n_tokens || K > 8 || (!rb_set && n_conv_cpy != K)) {
        return 0;
    }

    float * conv_out_base = nullptr;
    int64_t conv_slot_stride = 0;
    if (rb_set) {
        // slot order {Kw-1, ..., 0} with Kw = min(n_tokens, K) = n_tokens: window w (columns n - (Kw - 1) + w ...)
        // goes to slot Kw - 1 - w, i.e. slot s holds the window that starts at column n_tokens - s, which is what
        // the fused kernel writes for token n_tokens - 1 - s. Slots n_tokens..K-1 stay unwritten (conv_fill_tail off).
        const int64_t Kw = n_tokens;
        // the one-token rollback form keeps the existing path until the fused one-token store is verified on a model
        if (n_tokens == 1) {
            return 0;
        }
        // ggml_set_rows(a, b, c) keeps src[0] = b (rows), src[1] = c (indices), src[2] = a (destination)
        const ggml_tensor * windows = rb_set->src[0];
        const ggml_tensor * order   = rb_set->src[1];
        const ggml_tensor * slots   = rb_set->src[2];
        float ar[3], sc[2];
        memcpy(ar, rb_arange->op_params, sizeof(ar));
        memcpy(sc, rb_scale->op_params, sizeof(sc));
        const bool ok =
            rb_arange->type == GGML_TYPE_F32 && rb_arange->ne[0] == K && ar[0] == 0.0f && ar[1] == (float) K && ar[2] == 1.0f &&
            rb_scale->op == GGML_OP_SCALE && rb_scale->type == GGML_TYPE_F32 && rb_scale->src[0] == rb_arange &&
            sc[0] == -1.0f && sc[1] == (float) (K - 1) &&
            rb_cast->op == GGML_OP_CPY && rb_cast->type == GGML_TYPE_I32 && rb_cast->src[0] == rb_scale && rb_cast->ne[0] == K &&
            order && order->type == GGML_TYPE_I32 && ggml_nelements(order) == Kw && order->nb[0] == sizeof(int32_t) &&
            is_view_of(order, rb_cast, (K - Kw) * sizeof(int32_t)) &&
            windows && windows->type == GGML_TYPE_F32 && is_view_of(windows, concat, (n_tokens - (Kw - 1)) * sizeof(float)) &&
            windows->ne[0] == d_conv - 1 && windows->ne[1] == Kw && windows->ne[2] == C && windows->ne[3] == 1 &&
            windows->nb[0] == sizeof(float) && windows->nb[1] == sizeof(float) && windows->nb[2] == concat->nb[1] &&
            slots && slots->type == GGML_TYPE_F32 && slots->data != nullptr && slots->view_src != nullptr &&
            ggml_is_contiguous(slots->view_src) &&
            slots->ne[0] == d_conv - 1 && slots->ne[1] == K && slots->ne[2] == C && slots->ne[3] == 1 &&
            slots->nb[0] == sizeof(float) && slots->nb[2] == (d_conv - 1) * sizeof(float) &&
            slots->nb[1] % sizeof(float) == 0 && (int64_t) slots->nb[1] >= (d_conv - 1) * C * (int64_t) sizeof(float) &&
            rb_set->data == slots->data &&
            (rb_arange->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && (rb_scale->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
            (rb_cast->flags & GGML_TENSOR_FLAG_OUTPUT) == 0;
        if (!ok) {
            return 0;
        }
        conv_out_base    = (float *) slots->data;
        conv_slot_stride = slots->nb[1] / sizeof(float);
    } else {
        const ggml_tensor * conv_dst = conv_cpy[0]->src[1];
        for (int k = 1; k < n_conv_cpy; ++k) {
            if (conv_cpy[k]->src[1]->view_offs < conv_dst->view_offs) {
                conv_dst = conv_cpy[k]->src[1];
            }
        }
        if (K > 1) {
            const ggml_tensor * cache = conv_dst->view_src;
            if (!cache || cache->ne[0] != (d_conv - 1) * C || cache->ne[1] < K || cache->ne[1] % K != 0 || !ggml_is_contiguous(cache)) {
                return 0;
            }
            conv_slot_stride = cache->nb[1] / sizeof(float) * (cache->ne[1] / K);
        }
        unsigned int conv_slots = 0;
        for (int k = 0; k < n_conv_cpy; ++k) {
            const ggml_tensor * src = conv_cpy[k]->src[0];
            const ggml_tensor * dst = conv_cpy[k]->src[1];
            const size_t delta = dst->view_offs - conv_dst->view_offs;
            const int64_t slot = K == 1 ? 0 : delta / (conv_slot_stride * sizeof(float));
            if (slot >= K || delta != slot * conv_slot_stride * sizeof(float) || (conv_slots & (1u << slot)) ||
                (K > 1 && dst->view_src != conv_dst->view_src) || (conv_cpy[k]->flags & GGML_TENSOR_FLAG_OUTPUT) ||
                !is_view_of(src, concat, std::max<int64_t>(0, n_tokens - slot) * sizeof(float)) ||
                src->ne[0] != d_conv - 1 || src->ne[1] != C || src->ne[2] != 1 || src->ne[3] != 1 ||
                src->nb[0] != sizeof(float) || src->nb[1] != concat->nb[1] || dst->type != GGML_TYPE_F32 || dst->data == nullptr ||
                ggml_nelements(dst) != (d_conv - 1) * C || !ggml_is_contiguous(dst)) {
                return 0;
            }
            conv_slots |= 1u << slot;
        }
        conv_out_base = (float *) conv_dst->data;
    }

    // ssm_conv(concat, weight [d_conv, C]) without bias, then silu
    if (ssm_conv->src[0] != concat || ssm_conv->src[2] != nullptr || ssm_conv->src[1]->type != GGML_TYPE_F32 ||
        ssm_conv->src[1]->ne[0] != d_conv || ssm_conv->src[1]->ne[1] != C || !ggml_is_contiguous(ssm_conv->src[1]) ||
        ssm_conv->ne[0] != C || ggml_nelements(ssm_conv) != C * n_tokens ||
        ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU || silu->src[0] != ssm_conv || !ggml_is_contiguous(silu)) {
        return 0;
    }

    // recurrence shapes
    const ggml_tensor * v_view = gdn->src[2];
    const int64_t S   = v_view->ne[0];
    const int64_t H_v = v_view->ne[1];
    const int64_t H_k = l2_q->ne[1];
    if (S != 128 || H_k <= 0 || H_v % H_k != 0 || v_view->ne[2] != n_tokens || v_view->ne[3] != 1 ||
        2 * S * H_k + S * H_v != C) {
        return 0;
    }

    // q/k/v are views into the silu output: [S, H, n_tokens, 1] with rows of S floats
    auto qkv_view_ok = [&](const ggml_tensor * t, int64_t H, size_t offs) {
        return t->view_src == silu && t->view_offs == offs && t->ne[0] == S && t->ne[1] == H && t->ne[2] == n_tokens &&
               t->ne[3] == 1 && t->nb[0] == sizeof(float) && t->nb[1] == S * sizeof(float) &&
               (n_tokens == 1 || t->nb[2] == C * sizeof(float));
    };
    if (!qkv_view_ok(l2_q->src[0], H_k, 0) || !qkv_view_ok(l2_k->src[0], H_k, S * H_k * sizeof(float)) ||
        !qkv_view_ok(v_view, H_v, 2 * S * H_k * sizeof(float)) ||
        !ggml_are_same_shape(l2_q, l2_q->src[0]) || !ggml_are_same_shape(l2_k, l2_k->src[0]) ||
        !ggml_is_contiguous(l2_q) || !ggml_is_contiguous(l2_k)) {
        return 0;
    }
    float eps_q, eps_k;
    memcpy(&eps_q, l2_q->op_params, sizeof(float));
    memcpy(&eps_k, l2_k->op_params, sizeof(float));
    if (eps_q != eps_k) {
        return 0;
    }

    // gate = softplus(alpha + dt_bias) * A, beta = sigmoid(beta): H_v scalars
    if (ggml_nelements(add) != H_v * n_tokens || add->src[0]->type != GGML_TYPE_F32 || add->src[1]->type != GGML_TYPE_F32 ||
        ggml_nelements(add->src[0]) != H_v * n_tokens || ggml_nelements(add->src[1]) != H_v ||
        !ggml_is_contiguous(add->src[0]) || !ggml_is_contiguous(add->src[1]) ||
        ggml_get_unary_op(softplus) != GGML_UNARY_OP_SOFTPLUS || softplus->src[0] != add ||
        mul_a->src[0] != softplus || mul_a->src[1]->type != GGML_TYPE_F32 || ggml_nelements(mul_a->src[1]) != H_v ||
        !ggml_is_contiguous(mul_a->src[1]) || ggml_nelements(mul_a) != H_v * n_tokens ||
        ggml_get_unary_op(sigmoid) != GGML_UNARY_OP_SIGMOID || sigmoid->src[0]->type != GGML_TYPE_F32 ||
        ggml_nelements(sigmoid->src[0]) != H_v * n_tokens || !ggml_is_contiguous(sigmoid->src[0]) || ggml_nelements(sigmoid) != H_v * n_tokens) {
        return 0;
    }

    // the gated delta net consumes the L2_NORM outputs, or the SCALE outputs of the RMS_NORM + SCALE pair
    const ggml_tensor * qk_out[2] = { qk_mode == 1 ? qk_scale[0] : l2_q, qk_mode == 1 ? qk_scale[1] : l2_k };

    // gated_delta_net(q, k, v, gate, beta, state) with the state gathered from the cache by get_rows
    if (gdn->src[0] != qk_out[0] || gdn->src[1] != qk_out[1] ||
        !is_view_of(gdn->src[3], mul_a, 0) || !is_view_of(gdn->src[4], sigmoid, 0) ||
        gdn->src[3]->ne[0] != 1 || ggml_nelements(gdn->src[3]) != H_v * n_tokens || ggml_nelements(gdn->src[4]) != H_v * n_tokens ||
        !is_view_of(gdn->src[5], get_rows, 0) || ggml_nelements(get_rows) != S * S * H_v) {
        return 0;
    }
    {
        const ggml_tensor * cache = get_rows->src[0];
        const ggml_tensor * ids   = get_rows->src[1];
        if (cache->type != GGML_TYPE_F32 || cache->ne[0] != S * S * H_v || cache->nb[0] != sizeof(float) ||
            cache->nb[1] % sizeof(float) != 0 || ids->type != GGML_TYPE_I32 || ggml_nelements(ids) != 1) {
            return 0;
        }
    }

    // new state -> cache (same check as the standalone gated_delta_net + cpy fusion)
    ggml_cuda_gated_delta_net_fused_cache state_cpy;
    if (ggml_cuda_try_gdn_cache_fusion(cgraph, idx[10], state_cpy) != idx[11] - idx[10] ||
        (K > 1 && state_cpy.slot_stride < S * S * H_v)) {
        return 0;
    }

    // gated rms norm of the attention output [S, H_v]
    {
        const ggml_tensor * x = rms->src[0];
        if (x->view_src != gdn || x->view_offs != 0 || x->ne[0] != S || x->ne[1] != H_v || x->ne[2] != n_tokens || x->ne[3] != 1 ||
            x->nb[0] != sizeof(float) || x->nb[1] != S * sizeof(float) ||
            (n_tokens > 1 && x->nb[2] != S * H_v * sizeof(float)) || !ggml_are_same_shape(rms, x) ||
            mul_w->src[0] != rms || mul_w->src[1]->type != GGML_TYPE_F32 || ggml_nelements(mul_w->src[1]) != S ||
            !ggml_is_contiguous(mul_w->src[1]) || !ggml_are_same_shape(mul_w, rms) || !ggml_is_contiguous(mul_w)) {
            return 0;
        }
    }

    // The first kernel writes only the two cache rows: the state row may alias the gathered input row (in-place
    // update, every block reads its head before writing it) and the conv row must not alias any external input
    // of the range. The final output is written by a second kernel after all inputs have been consumed.
    const ggml_tensor * conv_outs[8];
    int n_conv_outs = 0;
    if (rb_set) {
        conv_outs[n_conv_outs++] = rb_set->src[2];
    } else {
        for (int k = 0; k < n_conv_cpy; ++k) {
            conv_outs[n_conv_outs++] = conv_cpy[k]->src[1];
        }
    }
    for (int k = 0; k < n_conv_outs; ++k) {
        const ggml_tensor * out = conv_outs[k];
        for (int j = node_idx; j <= last; ++j) {
            const ggml_tensor * t = cgraph->nodes[j];
            for (int si = 0; si < GGML_MAX_SRC; ++si) {
                const ggml_tensor * src = t->src[si];
                if (!src || src->op == GGML_OP_NONE || src == out) {
                    continue;
                }
                const int64_t a0 = (int64_t) out->data;
                const int64_t a1 = a0 + ggml_backend_buft_get_alloc_size(out->buffer->buft, out);
                const int64_t b0 = (int64_t) src->data;
                const int64_t b1 = b0 + ggml_backend_buft_get_alloc_size(src->buffer->buft, src);
                if ((b0 <= a0 && a0 < b1) || (a0 <= b0 && b0 < a1)) {
                    return 0;
                }
            }
        }
    }

    args.conv_state_in  = (const float *) conv_state->data;
    args.qkv            = (const float *) qkv_t->data;
    args.qkv_stride     = qkv_t->nb[1] / sizeof(float);
    args.conv_w         = (const float *) ssm_conv->src[1]->data;
    args.conv_bias      = 0.0f;
    args.conv_state_out = conv_out_base;
    args.conv_fill_tail = rb_set == nullptr;
    args.softplus_log1p = rb_set != nullptr;
    args.alpha          = (const float *) add->src[0]->data;
    args.dt_bias        = (const float *) add->src[1]->data;
    args.ssm_a          = (const float *) mul_a->src[1]->data;
    args.beta           = (const float *) sigmoid->src[0]->data;
    args.eps_l2         = eps_q;
    args.qk_rms_scale   = qk_mode == 1;
    if (qk_mode == 1) {
        args.qk_rms_eps[0]   = ggml_get_op_params_f32(l2_q, 0);
        args.qk_rms_eps[1]   = ggml_get_op_params_f32(l2_k, 0);
        args.qk_scale_mul[0] = ggml_get_op_params_f32(qk_scale[0], 0);
        args.qk_scale_mul[1] = ggml_get_op_params_f32(qk_scale[1], 0);
        args.qk_scale_add[0] = ggml_get_op_params_f32(qk_scale[0], 1);
        args.qk_scale_add[1] = ggml_get_op_params_f32(qk_scale[1], 1);
    }
    args.state_cache    = (const float *) get_rows->src[0]->data;
    args.state_ids      = (const int32_t *) get_rows->src[1]->data;
    args.state_row_stride = get_rows->src[0]->nb[1] / sizeof(float);
    args.state_out      = state_cpy.data;
    args.scale          = 1.0f / sqrtf((float) S);
    args.norm_w         = (const float *) mul_w->src[1]->data;
    args.norm_w_tensor  = mul_w->src[1];
    memcpy(&args.eps_rms, rms->op_params, sizeof(float));
    args.out            = (float *) mul_w->data;
    args.attn_out       = nullptr;
    args.S     = S;
    args.H_k   = H_k;
    args.H_v   = H_v;
    args.d_conv = d_conv;
    args.n_tokens = n_tokens;
    args.K = K;
    args.qkv_token_stride = qkv_t->nb[0] / sizeof(float);
    args.conv_slot_stride = conv_slot_stride;
    args.state_slot_stride = state_cpy.slot_stride;

    // Every skipped node except the three outputs must have all of its consumers inside this range.
    // Include view nodes in the count even though they are not compute nodes.
    for (int j = node_idx; j <= last; ++j) {
        if (std::find(conv_cpy, conv_cpy + n_conv_cpy, cgraph->nodes[j]) != conv_cpy + n_conv_cpy ||
            cgraph->nodes[j] == rb_set || j == idx[11] || j == idx[13]) {
            continue;
        }
        const ggml_tensor * candidate = cgraph->nodes[j];
        if (candidate->flags & GGML_TENSOR_FLAG_OUTPUT) {
            return 0;
        }
        int internal_uses = 0;
        for (int k = node_idx; k <= last; ++k) {
            for (int src = 0; src < GGML_MAX_SRC; ++src) {
                internal_uses += cgraph->nodes[k]->src[src] == candidate;
            }
        }
        if (internal_uses != ggml_node_get_use_count(cgraph, j)) {
            return 0;
        }
    }

    return last - node_idx;
}


static bool ggml_cuda_can_fuse(const struct ggml_cgraph *                cgraph,
                               int                                       node_idx,
                               std::initializer_list<enum ggml_op>       ops,
                               std::initializer_list<enum ggml_unary_op> unary_ops) {
#ifndef NDEBUG
    const size_t num_unary = std::count(ops.begin(), ops.end(), GGML_OP_UNARY);
    GGML_ASSERT(unary_ops.size() == num_unary);
#endif

    const auto is_equal = [](const std::initializer_list<enum ggml_op> & list1,
                             const std::initializer_list<enum ggml_op> & list2) {
        return std::equal(list1.begin(), list1.end(), list2.begin(), list2.end());
    };

    std::initializer_list<enum ggml_op> mul_mat_bias_glu_ops    = { GGML_OP_MUL_MAT,    GGML_OP_ADD,    GGML_OP_MUL_MAT,    GGML_OP_ADD,    GGML_OP_GLU };
    std::initializer_list<enum ggml_op> mul_mat_id_bias_glu_ops = { GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_GLU };

    std::initializer_list<enum ggml_op> mul_mat_id_glu_ops = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU };
    std::initializer_list<enum ggml_op> mul_mat_glu_ops    = { GGML_OP_MUL_MAT,    GGML_OP_MUL_MAT,    GGML_OP_GLU };

    if ((is_equal(mul_mat_bias_glu_ops, ops) || is_equal(mul_mat_id_bias_glu_ops, ops)) &&
        ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 4 })) {
        const ggml_tensor * ffn_gate      = cgraph->nodes[node_idx];
        const ggml_tensor * ffn_gate_bias = cgraph->nodes[node_idx + 1];
        const ggml_tensor * ffn_up        = cgraph->nodes[node_idx + 2];
        const ggml_tensor * ffn_up_bias   = cgraph->nodes[node_idx + 3];
        const ggml_tensor * glu           = cgraph->nodes[node_idx + 4];

        if (ggml_cuda_should_fuse_mul_mat(ffn_up, ffn_gate, glu, ffn_up_bias, ffn_gate_bias)) {
            int out_nodes[] = { node_idx + 4 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    if ((is_equal(mul_mat_id_glu_ops, ops) || is_equal(mul_mat_glu_ops, ops)) &&
        ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * ffn_gate = cgraph->nodes[node_idx];
        const ggml_tensor * ffn_up   = cgraph->nodes[node_idx + 1];
        const ggml_tensor * glu      = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_mul_mat(ffn_up, ffn_gate, glu)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    std::initializer_list<enum ggml_op> rms_norm_mul_rope_ops          = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE };
    std::initializer_list<enum ggml_op> rms_norm_mul_rope_set_rows_ops = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS };

    if (is_equal(rms_norm_mul_rope_set_rows_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 4 })) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * mul      = cgraph->nodes[node_idx + 1];
        const ggml_tensor * rope     = cgraph->nodes[node_idx + 2];
        const ggml_tensor * view     = cgraph->nodes[node_idx + 3];
        const ggml_tensor * set_rows = cgraph->nodes[node_idx + 4];

        if (ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 0, 1}, {3, 0, 2}, {4, 0, 3}}) &&
            ggml_cuda_should_fuse_rms_norm_mul_rope(rms_norm, mul, rope) &&
            ggml_cuda_should_fuse_rope_set_rows(rope, view, set_rows)) {
            int out_nodes[] = { node_idx + 4 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    if (is_equal(rms_norm_mul_rope_ops, ops) && ggml_can_fuse(cgraph, node_idx, ops)) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * mul      = cgraph->nodes[node_idx + 1];
        const ggml_tensor * rope     = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_rms_norm_mul_rope(rms_norm, mul, rope)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
        return false;
    }

    std::initializer_list<enum ggml_op> rope_set_rows_ops = { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS };

    if (is_equal(rope_set_rows_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * rope     = cgraph->nodes[node_idx];
        const ggml_tensor * view     = cgraph->nodes[node_idx + 1];
        const ggml_tensor * set_rows = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_rope_set_rows(rope, view, set_rows)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    // scale_out*sigmoid(scale_in*post) as the hc_post weights (qwen4exp hc_combine)
    std::initializer_list<enum ggml_op> hc_post_gate_ops = { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST };

    if (is_equal(hc_post_gate_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 3 })) {
        const ggml_tensor * scale_in  = cgraph->nodes[node_idx];
        const ggml_tensor * sigmoid   = cgraph->nodes[node_idx + 1];
        const ggml_tensor * scale_out = cgraph->nodes[node_idx + 2];

        // the chain must feed hc_post->src[2]; a bias on either scale is not handled
        if (ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 0, 1}, {3, 2, 2}}) &&
            ggml_get_unary_op(sigmoid) == GGML_UNARY_OP_SIGMOID &&
            ggml_get_op_params_f32(scale_in, 1) == 0.0f && ggml_get_op_params_f32(scale_out, 1) == 0.0f &&
            scale_in->src[0]->type == GGML_TYPE_F32 && scale_out->type == GGML_TYPE_F32 &&
            ggml_are_same_shape(scale_in->src[0], scale_out)) {
            int out_nodes[] = { node_idx + 3 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
        return false;
    }

    if (!ggml_can_fuse(cgraph, node_idx, ops)) {
        return false;
    }

    if ((ops.size() == 2 || ops.size() == 3) && ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_MUL) {
        const ggml_tensor *rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor *mul      = cgraph->nodes[node_idx+1];
        const ggml_tensor *add      = nullptr;

        if (ops.size() == 3 && ops.begin()[2] == GGML_OP_ADD) {
            add = cgraph->nodes[node_idx+2];
        }

        // the mul operand is a norm weight, which model files store as F32;
        // the add operand is an F32 bias or a residual with the type of x
        const ggml_type type = rms_norm->type;
        if ((type != GGML_TYPE_F32 && type != GGML_TYPE_BF16) || rms_norm->src[0]->type != type) {
            return false;
        }

        const ggml_tensor * mul_src = mul->src[0] == rms_norm ? mul->src[1] : mul->src[0];
        if (mul_src->type != GGML_TYPE_F32 || mul->type != type) {
            return false;
        }

        if (add) {
            const ggml_tensor * add_src = add->src[0] == mul ? add->src[1] : add->src[0];
            if ((add_src->type != GGML_TYPE_F32 && add_src->type != type) || add->type != type) {
                return false;
            }
        }

        //if rms norm is the B operand, then we don't handle broadcast
        if (rms_norm == mul->src[1] && !ggml_are_same_shape(mul->src[0], rms_norm)) {
            return false;
        }

        //rms_norm kernel assumes contiguous rows
        if (!ggml_is_contiguous_rows(mul->src[0]) || !ggml_is_contiguous_rows(mul->src[1])) {
            return false;
        }

        if (add && (!ggml_is_contiguous(add->src[0]) || !ggml_is_contiguous_rows(add->src[1]))) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_SCALE) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * scale    = cgraph->nodes[node_idx+1];

        if (rms_norm->src[0]->type != GGML_TYPE_F32 || rms_norm->type != GGML_TYPE_F32) {
            return false;
        }

        float bias;
        memcpy(&bias, (const float *) scale->op_params + 1, sizeof(float));

        return bias == 0.0f && scale->type == GGML_TYPE_F32;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_SSM_CONV && ops.begin()[1] == GGML_OP_UNARY
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_SILU) {
        const ggml_tensor * ssm_conv = cgraph->nodes[node_idx];
        const ggml_tensor * silu     = cgraph->nodes[node_idx+1];
        if (ggml_get_unary_op(silu) != unary_ops.begin()[0]) {
            return false;
        }

        if (ssm_conv->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32) {
            return false;
        }

        return true;
    }

    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_SSM_CONV && ops.begin()[1] == GGML_OP_ADD
     && ops.begin()[2] == GGML_OP_UNARY && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_SILU) {
        const ggml_tensor * ssm_conv = cgraph->nodes[node_idx];
        const ggml_tensor * add      = cgraph->nodes[node_idx+1];
        const ggml_tensor * silu     = cgraph->nodes[node_idx+2];
        if (ggml_get_unary_op(silu) != unary_ops.begin()[0]) {
            return false;
        }

        if (ssm_conv->type != GGML_TYPE_F32 || add->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32) {
            return false;
        }

        // ADD must consume ssm_conv's output and broadcast a 1-D channel-wise bias.
        const ggml_tensor * bias = (add->src[0] == ssm_conv) ? add->src[1] : add->src[0];
        if (bias->type != GGML_TYPE_F32 || !ggml_is_contiguous(bias)) {
            return false;
        }
        if (ggml_nelements(bias) != ssm_conv->ne[0] || bias->ne[0] != ssm_conv->ne[0]) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_UNARY && ops.begin()[1] == GGML_OP_MUL
     && unary_ops.size() == 1 && (unary_ops.begin()[0] == GGML_UNARY_OP_SILU || unary_ops.begin()[0] == GGML_UNARY_OP_SIGMOID || unary_ops.begin()[0] == GGML_UNARY_OP_SOFTPLUS)) {
        const ggml_tensor * unary = cgraph->nodes[node_idx];
        const ggml_tensor * mul   = cgraph->nodes[node_idx+1];

        if (ggml_get_unary_op(unary) != unary_ops.begin()[0]) {
            return false;
        }

        if (unary->type != GGML_TYPE_F32 && unary->type != GGML_TYPE_F16 && unary->type != GGML_TYPE_BF16) {
            return false;
        }

        if (unary->type != mul->type) {
            return false;
        }

        const ggml_tensor * other = (mul->src[0] == unary) ? mul->src[1] : mul->src[0];
        if (other->type != unary->type) {
            return false;
        }
        if (!ggml_is_contiguous_1(other) || !ggml_is_contiguous_1(unary->src[0]) || !ggml_are_same_shape(other, unary)) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_UNARY && ops.begin()[1] == GGML_OP_SQR
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_RELU) {
        const ggml_tensor * unary = cgraph->nodes[node_idx];
        const ggml_tensor * sqr   = cgraph->nodes[node_idx+1];

        if (ggml_get_unary_op(unary) != GGML_UNARY_OP_RELU) {
            return false;
        }

        if (unary->type != GGML_TYPE_F32 && unary->type != GGML_TYPE_F16) {
            return false;
        }

        if (unary->type != sqr->type) {
            return false;
        }

        if (!ggml_is_contiguous(unary->src[0])) {
            return false;
        }

        return true;
    }

    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_SCALE && ops.begin()[1] == GGML_OP_UNARY && ops.begin()[2] == GGML_OP_SCALE
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_TANH) {
        const ggml_tensor *scale  = cgraph->nodes[node_idx];
        const ggml_tensor *tanh   = cgraph->nodes[node_idx+1];
        const ggml_tensor *scale2 = cgraph->nodes[node_idx+2];

        // the fused softcap kernel is F32 only
        if (scale->src[0]->type != GGML_TYPE_F32 || scale->type != GGML_TYPE_F32) {
            return false;
        }

        // TODO: make the fused softcap kernel stride aware, it reads src and writes dst as dense
        if (!ggml_is_contiguous(scale->src[0]) || !ggml_is_contiguous(scale2)) {
            return false;
        }

        if (ggml_get_unary_op(tanh) != GGML_UNARY_OP_TANH) {
            return false;
        }

        // Check for bias
        if (ggml_get_op_params_f32(scale, 1) != 0.0f || ggml_get_op_params_f32(scale2, 1) != 0.0f) {
            return false;
        }

        return true;
    }

    return false;
}

// try and fuse nodes and return the number of nodes to skip
// qwen4exp hyper-connection stream mix chain starting at node i:
//     sigmoid(gate) -> mul(xn, .) -> reshape -> view(stream 0) -> cont -> (view(stream c) -> add) x (hc-1) -> scale
// Fills args and ops (n_ops entries) and returns n_ops, or 0 when the nodes do not form the chain.
static int ggml_cuda_match_hc_mix(const ggml_cgraph * cgraph, const int i, ggml_cuda_hc_mix_args & args, enum ggml_op * ops) {
    const ggml_tensor * node = cgraph->nodes[i];
    if (!(node->op == GGML_OP_UNARY && ggml_get_unary_op(node) == GGML_UNARY_OP_SIGMOID && node->type == GGML_TYPE_F32 &&
        i + 5 < cgraph->n_nodes &&
        cgraph->nodes[i + 1]->op == GGML_OP_MUL && cgraph->nodes[i + 2]->op == GGML_OP_RESHAPE &&
        cgraph->nodes[i + 3]->op == GGML_OP_VIEW && cgraph->nodes[i + 4]->op == GGML_OP_CONT)) {
        return 0;
    }
    const ggml_tensor * gate  = node->src[0];
    const ggml_tensor * mul   = cgraph->nodes[i + 1];
    const ggml_tensor * view0 = cgraph->nodes[i + 3];
    const ggml_tensor * cont  = cgraph->nodes[i + 4];
    const ggml_tensor * xn    = mul->src[0] == node ? mul->src[1] : mul->src[0];

    const int64_t n_embd   = cont->ne[0];
    const int64_t n_tokens = cont->ne[1];
    const int64_t hc_dim   = mul->ne[0];
    const int     hc       = n_embd > 0 ? (int) (hc_dim / n_embd) : 0;
    const size_t  row_size = hc_dim * sizeof(float);

    auto stream_view_ok = [&](const ggml_tensor * v, int c) {
        return v->op == GGML_OP_VIEW && v->view_src == mul && v->type == GGML_TYPE_F32 &&
            v->view_offs == (size_t) c * n_embd * sizeof(float) &&
            v->ne[0] == n_embd && v->ne[1] == n_tokens && v->ne[2] == 1 && v->ne[3] == 1 &&
            v->nb[0] == sizeof(float) && v->nb[1] == row_size;
    };

    bool ok = (mul->src[0] == node || mul->src[1] == node) && xn != node &&
        mul->type == GGML_TYPE_F32 && xn->type == GGML_TYPE_F32 && gate->type == GGML_TYPE_F32 &&
        ggml_is_contiguous(xn) && ggml_is_contiguous(gate) && ggml_are_same_shape(xn, gate) &&
        ggml_are_same_shape(mul, xn) && ggml_are_same_shape(mul, node) &&
        mul->ne[2] == 1 && mul->ne[3] == 1 && ggml_nrows(mul) == n_tokens &&
        hc >= 2 && hc <= 16 && hc_dim == (int64_t) hc * n_embd &&
        cgraph->nodes[i + 2]->view_src == mul && cont->src[0] == view0 && stream_view_ok(view0, 0) &&
        cont->type == GGML_TYPE_F32 && ggml_is_contiguous(cont) && cont->ne[2] == 1 && cont->ne[3] == 1;

    const int n_ops = ok ? 5 + 2 * (hc - 1) + 1 : 0;
    ok = ok && i + n_ops <= cgraph->n_nodes;
    if (!ok) {
        return 0;
    }

    ops[0] = GGML_OP_UNARY; ops[1] = GGML_OP_MUL; ops[2] = GGML_OP_RESHAPE; ops[3] = GGML_OP_VIEW; ops[4] = GGML_OP_CONT;
    const ggml_tensor * prev = cont;
    for (int c = 1; ok && c < hc; ++c) {
        const ggml_tensor * v   = cgraph->nodes[i + 5 + 2 * (c - 1)];
        const ggml_tensor * add = cgraph->nodes[i + 6 + 2 * (c - 1)];
        ok = stream_view_ok(v, c) && add->op == GGML_OP_ADD && add->type == GGML_TYPE_F32 &&
            add->src[0] == prev && add->src[1] == v && ggml_are_same_shape(add, cont);
        ops[5 + 2 * (c - 1)] = GGML_OP_VIEW;
        ops[6 + 2 * (c - 1)] = GGML_OP_ADD;
        prev = add;
    }
    ggml_tensor * scale = cgraph->nodes[i + n_ops - 1];
    ops[n_ops - 1] = GGML_OP_SCALE;
    ok = ok && scale->op == GGML_OP_SCALE && scale->src[0] == prev && scale->type == GGML_TYPE_F32 &&
        ggml_is_contiguous(scale) && ggml_are_same_shape(scale, cont);
    if (!ok) {
        return 0;
    }

    args.xn    = xn;
    args.gate  = gate;
    args.dst   = scale;
    args.hc    = hc;
    args.scale = ggml_get_op_params_f32(scale, 0);
    args.bias  = ggml_get_op_params_f32(scale, 1);
    return n_ops;
}

static int ggml_cuda_match_idx_relu_sum(const ggml_cgraph * g, int i, ggml_cuda_idx_relu_sum_args & a) {
    if (i + 4 >= g->n_nodes) return 0;
    const ggml_tensor * relu = g->nodes[i];
    if (relu->op != GGML_OP_UNARY || ggml_get_unary_op(relu) != GGML_UNARY_OP_RELU) return 0;
    if (relu->type != GGML_TYPE_F32 || !ggml_is_contiguous(relu)) return 0;
    const ggml_tensor * src = relu->src[0];
    if (!src || src->type != GGML_TYPE_F32 || !ggml_is_contiguous(src) || !ggml_are_same_shape(src, relu)) return 0;
    const int64_t nb = relu->ne[0], H = relu->ne[1], nt = relu->ne[2], ns = relu->ne[3];
    if (H < 2 || H > 32 || nb < 64 || nt * ns < 64 || nt * ns > UINT16_MAX) return 0;
    auto is_slice = [&](const ggml_tensor * v, int64_t h) {
        return v->op == GGML_OP_VIEW && v->view_src == relu && v->type == GGML_TYPE_F32 &&
               v->ne[0] == nb && v->ne[1] == nt && v->ne[2] == ns && v->ne[3] == 1 &&
               v->nb[0] == sizeof(float) && v->nb[1] == relu->nb[2] && v->nb[2] == relu->nb[3] &&
               v->view_offs == (size_t) h * relu->nb[1];
    };
    const ggml_tensor * cont = g->nodes[i + 2];
    if (!is_slice(g->nodes[i + 1], 0) || cont->op != GGML_OP_CONT || cont->src[0] != g->nodes[i + 1]) return 0;
    const ggml_tensor * prev = cont;
    int k = i + 3;
    for (int64_t h = 1; h < H; ++h) {
        if (k + 1 >= g->n_nodes) return 0;
        const ggml_tensor * v = g->nodes[k]; const ggml_tensor * add = g->nodes[k + 1];
        if (!is_slice(v, h) || add->op != GGML_OP_ADD || add->type != GGML_TYPE_F32) return 0;
        if (add->src[0] != prev || add->src[1] != v || !ggml_are_same_shape(add, cont) || !ggml_is_contiguous(add)) return 0;
        prev = add; k += 2;
    }
    const int count = k - i;
    if (count > 32) return 0;
    int indices[32]; ggml_op ops[32];
    for (int j = 0; j < count; ++j) { indices[j] = i + j; ops[j] = g->nodes[i + j]->op; }
    const int output = i + count - 1;
    if (!ggml_can_fuse_subgraph_ext(g, indices, count, ops, &output, 1)) return 0;
    if (src->data && prev->data) {
        const uintptr_t av = (uintptr_t) src->data, bv = (uintptr_t) prev->data;
        const bool overlap = av <= bv ? bv - av < ggml_nbytes(src) : av - bv < ggml_nbytes(prev);
        if (overlap) { return 0; }
    }
    a.score = src; a.dst = (ggml_tensor *) prev; a.heads = (int) H;
    a.vis_tails = nullptr; a.vis_starts = nullptr;
    for (auto & l : a.vis_leafs) { l = nullptr; }
    if (ns != 1) return count;

    auto vis_reject = [&]() {
        for (auto & l : a.vis_leafs) { l = nullptr; }
        return count;
    };
    // qwen4exp_apply_compact_visibility with one sequence, emitted right after the head sum:
    //   starts = CPY(VIEW(limits) I32 [nb]) F32; tails = RESHAPE(CPY(VIEW(limits) I32 [nt]) F32, 1, nt)
    //   ADD(sum, LOG(STEP(SUB(REPEAT(tails, sum), starts))))
    // Every node between the head sum and the final ADD must belong to that chain, so skipping them is safe.
    const int last = k - 1;
    int fin = -1;
    for (int j = last + 1; j < g->n_nodes && j <= last + 14; ++j) {
        const ggml_tensor * n = g->nodes[j];
        if (n->op == GGML_OP_ADD && n->src[0] == prev) { fin = j; break; }
    }
    if (fin < 0) return vis_reject();
    const ggml_tensor * add = g->nodes[fin];
    const ggml_tensor * lg  = add->src[1];
    auto is_unary = [](const ggml_tensor * t, ggml_unary_op op) {
        return t && t->op == GGML_OP_UNARY && ggml_get_unary_op(t) == op && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t);
    };
    if (add->type != GGML_TYPE_F32 || !ggml_is_contiguous(add) || !ggml_are_same_shape(add, prev)) return vis_reject();
    if (!lg || lg->op != GGML_OP_LOG || lg->type != GGML_TYPE_F32 || !ggml_is_contiguous(lg) || !ggml_are_same_shape(lg, prev)) return vis_reject();
    const ggml_tensor * st = lg->src[0];
    if (!is_unary(st, GGML_UNARY_OP_STEP) || !ggml_are_same_shape(st, prev)) return vis_reject();
    const ggml_tensor * sb = st->src[0];
    if (!sb || sb->op != GGML_OP_SUB || sb->type != GGML_TYPE_F32 || !ggml_is_contiguous(sb) || !ggml_are_same_shape(sb, prev)) return vis_reject();
    const ggml_tensor * rp = sb->src[0];
    const ggml_tensor * c1 = sb->src[1];
    if (!rp || rp->op != GGML_OP_REPEAT || rp->type != GGML_TYPE_F32 || !ggml_is_contiguous(rp) || !ggml_are_same_shape(rp, prev)) return vis_reject();
    auto is_i32_cast = [](const ggml_tensor * c, int64_t n) {
        return c && c->op == GGML_OP_CPY && c->type == GGML_TYPE_F32 && ggml_is_contiguous(c) && ggml_nelements(c) == n &&
               c->src[0] && c->src[0]->type == GGML_TYPE_I32 && ggml_is_contiguous(c->src[0]) &&
               ggml_nelements(c->src[0]) == n;
    };
    // starts: [nb] broadcast over the queries
    if (!is_i32_cast(c1, nb) || c1->ne[0] != nb) return vis_reject();
    const ggml_tensor * tr = rp->src[0];
    const ggml_tensor * c2 = tr;
    if (tr && tr->op == GGML_OP_RESHAPE) { c2 = tr->src[0]; }
    if (!tr || tr->ne[0] != 1 || tr->ne[1] != nt || ggml_nelements(tr) != nt || !is_i32_cast(c2, nt)) return vis_reject();

    // the chain, and nothing else, sits between the head sum and the final ADD
    const ggml_tensor * chain[10] = { c1->src[0], c1, c2->src[0], c2, tr, rp, sb, st, lg, add };
    // The limits views and their I32->F32 casts read a graph input, which ggml_can_fuse_subgraph_ext rejects as an
    // external view source (and the cast self-reference would skew its use count), so they are checked here: each
    // must be read only by its successor in the chain. The fused kernel reads the limits input directly. The tails
    // RESHAPE is a view of its cast and is checked the same way. When the scheduler copies the limits views to the
    // device as split inputs, the casts read those copies (leafs) and the original VIEW nodes stay in the range
    // unused; a view computes nothing, so skipping one is harmless whoever reads it.
    const ggml_tensor * leafs[5] = { c1->src[0], c1, c2->src[0], c2, tr };
    const ggml_tensor * users[5] = { c1, sb, c2, tr, rp };
    int indices2[32]; ggml_op ops2[32];
    int count2 = 0;
    int n_manual = 0;
    bool seen[5] = {};
    for (int j = i; j <= fin; ++j) {
        const ggml_tensor * n = g->nodes[j];
        if (j > last) {
            int leaf = -1;
            for (int l = 0; l < 5; ++l) { if (leafs[l] == n) leaf = l; }
            bool member = leaf >= 0;
            for (const ggml_tensor * c : chain) { member = member || c == n; }
            if (!member) {
                if (n->op != GGML_OP_VIEW && n->op != GGML_OP_RESHAPE && n->op != GGML_OP_PERMUTE &&
                    n->op != GGML_OP_TRANSPOSE && n->op != GGML_OP_NONE) return vis_reject();
                if (n_manual >= 16) return vis_reject();
                a.vis_leafs[n_manual++] = n;
                continue;
            }
            if (leaf >= 0) {
                if (n->flags & GGML_TENSOR_FLAG_OUTPUT) return vis_reject();
                if (ggml_node_get_use_count(g, j) != 1 + (n->src[1] == n ? 1 : 0)) return vis_reject();
                int refs = 0;
                for (int s2 = 0; s2 < GGML_MAX_SRC; ++s2) { if (users[leaf]->src[s2] == n) ++refs; }
                if (refs != 1) return vis_reject();
                if (n_manual >= 16) return vis_reject();
                a.vis_leafs[n_manual++] = n;
                seen[leaf] = true;
                continue;
            }
        }
        if (count2 >= 32) return vis_reject();
        indices2[count2] = j; ops2[count2] = n->op; ++count2;
    }
    // the casts and the tails RESHAPE must be nodes of the skipped range; the limits views may instead be leafs
    // (device copies of split inputs), which are ready before the range starts
    if (!seen[1] || !seen[3] || !seen[4] || tr == c2) return vis_reject();
    for (int l : { 0, 2 }) {
        if (!seen[l]) {
            for (int j = i; j < g->n_nodes; ++j) { if (g->nodes[j] == leafs[l]) return vis_reject(); }
        }
    }
    if (!ggml_can_fuse_subgraph_ext(g, indices2, count2, ops2, &fin, 1)) {
        for (auto & l : a.vis_leafs) { l = nullptr; }
        return vis_reject();
    }
    count2 = fin - i + 1;   // nodes skipped: every node from the RELU to the final ADD
    // the fused kernel reads the scores and the limits while it writes the result
    for (const ggml_tensor * in : { src, (const ggml_tensor *) c1->src[0], (const ggml_tensor *) c2->src[0] }) {
        if (in->data && add->data) {
            const uintptr_t av = (uintptr_t) in->data, bv = (uintptr_t) add->data;
            const bool overlap = av <= bv ? bv - av < ggml_nbytes(in) : av - bv < ggml_nbytes(add);
            if (overlap) { return vis_reject(); }
        }
    }
    a.dst = (ggml_tensor *) add;
    a.vis_starts = c1->src[0];
    a.vis_tails  = c2->src[0];
    return count2;
}

// MUL_MAT(keys F32, q) -> RESHAPE [M, 4, nq] -> RELU/head sum (+ visibility): the scorer writes the summed scores
static int ggml_cuda_match_idx_gemm(ggml_backend_cuda_context & ctx, const ggml_cgraph * g, int i, ggml_cuda_idx_relu_sum_args & a) {
    if (i + 3 >= g->n_nodes) return 0;
    const ggml_tensor * mm = g->nodes[i];
    if (mm->op != GGML_OP_MUL_MAT || mm->src[2] != nullptr || mm->type != GGML_TYPE_F32 || !ggml_is_contiguous(mm)) return 0;
    const ggml_tensor * rs = g->nodes[i + 1];
    if (rs->op != GGML_OP_RESHAPE || rs->src[0] != mm || rs->ne[0] != mm->ne[0] || rs->ne[1] != 4 || rs->ne[3] != 1 ||
        rs->ne[1] * rs->ne[2] != mm->ne[1] * mm->ne[2] * mm->ne[3]) return 0;
    const ggml_tensor * relu = g->nodes[i + 2];
    if (relu->op != GGML_OP_UNARY || ggml_get_unary_op(relu) != GGML_UNARY_OP_RELU || relu->src[0] != rs) return 0;
    const int c = ggml_cuda_match_idx_relu_sum(g, i + 2, a);
    if (c <= 0 || a.score != rs || a.heads != 4) return 0;
    if (!ggml_cuda_mmb_idx_score_supported(ctx, mm->src[0], mm->src[1], mm, a.heads)) return 0;
    const int count = c + 2;
    const int output = i + count - 1;
    if (g->nodes[output] != a.dst) return 0;
    int indices[32]; ggml_op ops[32];
    int n = 0;
    for (int j = i; j <= output; ++j) {
        const ggml_tensor * node = g->nodes[j];
        bool checked = false;
        for (const ggml_tensor * l : a.vis_leafs) { checked = checked || (l && l == node); }
        if (checked) continue;
        if (n >= 32) return 0;
        indices[n] = j; ops[n] = node->op; ++n;
    }
    if (!ggml_can_fuse_subgraph_ext(g, indices, n, ops, &output, 1)) return 0;
    for (const ggml_tensor * in : { (const ggml_tensor *) mm->src[0], (const ggml_tensor *) mm->src[1], a.vis_tails, a.vis_starts }) {
        if (in && in->data && a.dst->data) {
            const uintptr_t av = (uintptr_t) in->data, bv = (uintptr_t) a.dst->data;
            const bool overlap = av <= bv ? bv - av < ggml_nbytes(in) : av - bv < ggml_nbytes(a.dst);
            if (overlap) { return 0; }
        }
    }
    return count;
}

// hc_mix match plus the fusion-closure check, as one call
static int ggml_cuda_hc_mix_closed(const ggml_cgraph * graph, int index, ggml_cuda_hc_mix_args & args) {
    ggml_op ops[36];
    const int count = ggml_cuda_match_hc_mix(graph, index, args, ops);
    if (count == 0) { return 0; }
    int indices[36];
    for (int j = 0; j < count; ++j) { indices[j] = index + j; }
    const int output = index + count - 1;
    return ggml_can_fuse_subgraph_ext(graph, indices, count, ops, &output, 1) ? count : 0;
}

// node i is an HC gate GEMM that the fused gate mix can take: returns the mix node count after it, else 0
// (callers also check the executor's reader rule, ggml_node_has_n_uses(cgraph, i, 1))
static int ggml_cuda_hc_gate_mix_route(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i, ggml_cuda_hc_mix_args & ma) {
    const ggml_tensor * node = cgraph->nodes[i];
    if (node->op != GGML_OP_MUL_MAT || i + 1 >= cgraph->n_nodes || !ggml_cuda_mmb_gatemix() || !GGML_CUDA_CC_IS_RDNA3_5(ggml_cuda_info().devices[ctx.device].cc) ||
        !ggml_cuda_mmb_supported_mm(ctx, node->src[0], node->src[1], node)) {
        return 0;
    }
    const int count = ggml_cuda_hc_mix_closed(cgraph, i + 1, ma);
    return count > 0 && ma.gate == node && ggml_cuda_hc_gate_mix_supported(ctx, node->src[0], node->src[1], ma.xn, ma.dst, ma.hc) ? count : 0;
}

static int ggml_cuda_match_hc_combine_norm(ggml_cgraph * cgraph, int i,
        ggml_cuda_hc_combine_norm_args & args, int warp_size, bool check_alias) {
    ggml_tensor * node = cgraph->nodes[i];
    args.single_block = false;
    if (node->op == GGML_OP_SCALE && node->type == GGML_TYPE_F32 && i + 8 < cgraph->n_nodes &&
        cgraph->nodes[i + 1]->op == GGML_OP_UNARY && ggml_get_unary_op(cgraph->nodes[i + 1]) == GGML_UNARY_OP_SIGMOID &&
        cgraph->nodes[i + 1]->src[0] == node &&
        cgraph->nodes[i + 2]->op == GGML_OP_SCALE && cgraph->nodes[i + 2]->src[0] == cgraph->nodes[i + 1]) {
        const ggml_tensor * scale1 = node;
        const ggml_tensor * scale2 = cgraph->nodes[i + 2];
        const ggml_tensor * inject = scale1->src[0];

        int j = i + 3;
        while (j < cgraph->n_nodes && j < i + 7 && ggml_cuda_is_view_or_noop(cgraph->nodes[j]) && !ggml_is_empty(cgraph->nodes[j])) {
            j++;
        }

        if (j + 4 < cgraph->n_nodes &&
            cgraph->nodes[j]->op == GGML_OP_REPEAT && cgraph->nodes[j + 1]->op == GGML_OP_MUL && cgraph->nodes[j + 2]->op == GGML_OP_ADD &&
            cgraph->nodes[j + 3]->op == GGML_OP_RMS_NORM && cgraph->nodes[j + 4]->op == GGML_OP_MUL) {
            const ggml_tensor * repeat = cgraph->nodes[j];
            const ggml_tensor * mul    = cgraph->nodes[j + 1];
            ggml_tensor *       add    = cgraph->nodes[j + 2];
            const ggml_tensor * rms    = cgraph->nodes[j + 3];
            ggml_tensor *       mulg   = cgraph->nodes[j + 4];
            const ggml_tensor * b      = repeat->src[0];
            const ggml_tensor * w      = mul->src[0] == repeat ? mul->src[1] : mul->src[0];
            const ggml_tensor * res    = add->src[0] == mul ? add->src[1] : add->src[0];
            const ggml_tensor * gamma  = mulg->src[0] == rms ? mulg->src[1] : mulg->src[0];

            const int64_t n_embd = add->ne[0];
            const int64_t hc     = add->ne[1];
            const int64_t n_tok  = add->ne[2];

            const bool w_ok = (w == scale2 || (ggml_cuda_is_view_or_noop(w) && w->view_src == scale2)) &&
                w->type == GGML_TYPE_F32 && ggml_is_contiguous(w) && ggml_nelements(w) == hc * n_tok && w->ne[0] == 1 && w->ne[1] == hc;
            const bool b_ok = b->type == GGML_TYPE_F32 && ggml_is_contiguous(b) && ggml_nelements(b) == n_embd * n_tok &&
                b->ne[0] == n_embd && b->ne[1] == 1;
            const bool ok = add->ne[3] == 1 && n_tok <= 65535 &&
                inject->type == GGML_TYPE_F32 && ggml_is_contiguous(inject) && ggml_nelements(inject) == hc * n_tok &&
                ggml_nrows(inject) == n_tok &&
                ggml_are_same_shape(scale1, inject) && ggml_are_same_shape(scale2, inject) &&
                (mul->src[0] == repeat || mul->src[1] == repeat) && w != repeat &&
                (add->src[0] == mul || add->src[1] == mul) && res != mul &&
                rms->src[0] == add && (mulg->src[0] == rms || mulg->src[1] == rms) && gamma != rms &&
                scale2->type == GGML_TYPE_F32 && repeat->type == GGML_TYPE_F32 &&
                mul->type == GGML_TYPE_F32 && add->type == GGML_TYPE_F32 && res->type == GGML_TYPE_F32 &&
                rms->type == GGML_TYPE_F32 && mulg->type == GGML_TYPE_F32 && gamma->type == GGML_TYPE_F32 &&
                ggml_are_same_shape(repeat, add) && ggml_are_same_shape(mul, add) && ggml_are_same_shape(res, add) &&
                ggml_are_same_shape(rms, add) && ggml_are_same_shape(mulg, add) &&
                ggml_is_contiguous(res) && ggml_is_contiguous(add) && ggml_is_contiguous(mulg) && ggml_is_contiguous(gamma) &&
                ggml_nelements(gamma) == n_embd * hc && gamma->ne[0] == n_embd && gamma->ne[1] == hc && w_ok && b_ok;

            if (ok) {
                args.inject    = inject;
                args.residual  = res;
                args.block_out = b;
                args.gamma     = gamma;
                args.out_res   = add;
                args.out_xn    = mulg;
                args.s1        = ggml_get_op_params_f32(scale1, 0);
                args.b1        = ggml_get_op_params_f32(scale1, 1);
                args.s2        = ggml_get_op_params_f32(scale2, 0);
                args.b2        = ggml_get_op_params_f32(scale2, 1);
                memcpy(&args.eps, rms->op_params, sizeof(float));

                int k_inj = -1;
                args.w_inject   = nullptr;
                args.out_inject = nullptr;
                if (hc == 4 && n_tok >= 512) {
                    int k = j + 5;
                    while (k < cgraph->n_nodes && k < j + 9 && ggml_cuda_is_view_or_noop(cgraph->nodes[k])) {
                        k++;
                    }
                    ggml_tensor * mm = k < cgraph->n_nodes ? cgraph->nodes[k] : nullptr;
                    const ggml_tensor * wi = mm ? mm->src[0] : nullptr;
                    const ggml_tensor * xi = mm ? mm->src[1] : nullptr;
                    if (mm && mm->op == GGML_OP_MUL_MAT && (mm->flags & GGML_TENSOR_FLAG_COMPUTE) &&
                        (xi == mulg || (xi->view_src == mulg && xi->view_offs == 0)) && ggml_is_contiguous(xi) &&
                        wi->op == GGML_OP_NONE && (wi->type == GGML_TYPE_F32 || wi->type == GGML_TYPE_F16) && ggml_is_contiguous(wi) &&
                        wi->ne[0] == n_embd * hc && wi->ne[1] == hc && wi->ne[2] == 1 && wi->ne[3] == 1 &&
                        mm->type == GGML_TYPE_F32 && ggml_is_contiguous(mm) &&
                        mm->ne[0] == hc && mm->ne[1] == n_tok && mm->ne[2] == 1 && mm->ne[3] == 1) {
                        k_inj = k;
                        args.w_inject   = wi;
                        args.out_inject = mm;
                    }
                }

                bool alias_ok = true;
                if (check_alias) {
                    // every block reads block_out and inject and writes its own stream of both outputs: the outputs
                    // must not overlap those, and the residual may only alias the first output in place
                    auto overlap = [](const ggml_tensor * p, const ggml_tensor * q) {
                        const uintptr_t p0 = (uintptr_t) p->data, p1 = p0 + ggml_backend_buft_get_alloc_size(p->buffer->buft, p);
                        const uintptr_t q0 = (uintptr_t) q->data, q1 = q0 + ggml_backend_buft_get_alloc_size(q->buffer->buft, q);
                        return p0 < q1 && q0 < p1;
                    };
                    if (overlap(add, gamma) || overlap(mulg, gamma)) {
                        return 0;
                    }
                    const bool res_inplace = res->data == add->data && ggml_are_same_layout(res, add);
                    alias_ok = !overlap(add, b) && !overlap(add, inject) && (res_inplace || !overlap(add, res)) &&
                        !overlap(mulg, b) && !overlap(mulg, inject) && !overlap(mulg, res) && !overlap(mulg, add);
                    if (k_inj >= 0) {
                        const ggml_tensor * mm = args.out_inject;
                        if (overlap(mm, add) || overlap(mm, mulg) || overlap(mm, res) || overlap(mm, b) ||
                            overlap(mm, inject) || overlap(mm, gamma) || overlap(mm, args.w_inject)) {
                            k_inj = -1;
                            args.w_inject   = nullptr;
                            args.out_inject = nullptr;
                        }
                    }
                    // The single-block kernel reads aliased inputs before writing either output.
                    if (!alias_ok && n_tok == 1 && hc <= 4) {
                        args.single_block = true;
                        alias_ok = true;
                    }
                }

                int          idxs[16];
                enum ggml_op ops[16];
                int          count = 0;
                const int    last  = k_inj >= 0 ? k_inj : j + 4;
                for (int k = i; k <= last; ++k) {
                    const ggml_tensor * n = cgraph->nodes[k];
                    if (ggml_cuda_is_view_or_noop(n) && n->view_src != scale2) {
                        continue;
                    }
                    idxs[count] = k;
                    ops[count]  = n->op;
                    count++;
                }
                const int out_nodes[] = { j + 2, j + 4, k_inj };
                if (alias_ok && ggml_cuda_hc_combine_norm_supported(args, warp_size) &&
                    ggml_can_fuse_subgraph_ext(cgraph, idxs, count, ops, out_nodes, k_inj >= 0 ? 3 : 2)) {
                    return last - i;
                }
                if (k_inj >= 0) {
                    args.w_inject   = nullptr;
                    args.out_inject = nullptr;
                    const int out_nodes2[] = { j + 2, j + 4 };
                    count = 0;
                    for (int k = i; k <= j + 4; ++k) {
                        const ggml_tensor * n = cgraph->nodes[k];
                        if (ggml_cuda_is_view_or_noop(n) && n->view_src != scale2) {
                            continue;
                        }
                        idxs[count] = k;
                        ops[count]  = n->op;
                        count++;
                    }
                    if (alias_ok && ggml_cuda_hc_combine_norm_supported(args, warp_size) &&
                        ggml_can_fuse_subgraph_ext(cgraph, idxs, count, ops, out_nodes2, 2)) {
                        return j + 4 - i;
                    }
                }
            }
        }
    }

    return 0;
}

// QSA indexer key pooling: get_rows(k, member_rows) -> reshape [128, 4, n_blocks, n_stream] -> four contiguous
// stream slices added in order -> scale 1/4. One kernel reads the four member rows and writes the mean.
struct ggml_cuda_get_rows_mean4_match {
    const ggml_tensor * src = nullptr;
    const ggml_tensor * ids = nullptr;
    ggml_tensor * dst = nullptr;
    int node_count = 14;
};

static bool ggml_cuda_match_get_rows_mean4(
        const ggml_cgraph * graph, int i, ggml_cuda_get_rows_mean4_match & match) {
    if (i < 0 || i + match.node_count > graph->n_nodes || graph->nodes[i]->op != GGML_OP_GET_ROWS) {
        return false;
    }
    if (!ggml_can_fuse_subgraph(graph, i,
            { GGML_OP_GET_ROWS, GGML_OP_RESHAPE,
              GGML_OP_VIEW, GGML_OP_CONT, GGML_OP_VIEW, GGML_OP_CONT, GGML_OP_ADD,
              GGML_OP_VIEW, GGML_OP_CONT, GGML_OP_ADD, GGML_OP_VIEW, GGML_OP_CONT, GGML_OP_ADD,
              GGML_OP_SCALE }, { i + 13 })) {
        return false;
    }
    const ggml_tensor * rows = graph->nodes[i];
    const ggml_tensor * src = rows->src[0];
    const ggml_tensor * ids = rows->src[1];
    const ggml_tensor * members = graph->nodes[i+1];
    ggml_tensor * dst = graph->nodes[i+13];
    if ((src->type != GGML_TYPE_F16 && src->type != GGML_TYPE_F32) || ids->type != GGML_TYPE_I32 ||
            src->ne[0] != 128 || src->ne[1] <= 0 || src->ne[2] <= 0 || src->nb[0] != ggml_type_size(src->type) || src->ne[3] != 1 ||
            ids->nb[0] != sizeof(int32_t) || ids->ne[0] <= 0 || ids->ne[0] % 4 != 0 || ids->ne[2] != 1 || ids->ne[3] != 1 ||
            ids->ne[1] != src->ne[2] || ids->ne[1] > 65535 || ids->ne[0]/4 > INT32_MAX) {
        return false;
    }
    if (members->src[0] != rows || members->ne[0] != 128 || members->ne[1] != 4 ||
            members->ne[2] != ids->ne[0]/4 || members->ne[3] != ids->ne[1] ||
            !ggml_is_contiguous(members)) {
        return false;
    }
    for (int n = 0; n < match.node_count; ++n) {
        if (graph->nodes[i+n]->type != GGML_TYPE_F32) {
            return false;
        }
    }
    const int offsets[4] = { 2, 4, 7, 10 };
    const ggml_tensor * sum = nullptr;
    for (int n = 0; n < 4; ++n) {
        const ggml_tensor * view = graph->nodes[i+offsets[n]];
        const ggml_tensor * copy = graph->nodes[i+offsets[n]+1];
        if (view->src[0] != members || view->ne[0] != 128 || view->ne[1] != members->ne[2] ||
                view->ne[2] != members->ne[3] || view->ne[3] != 1 || view->nb[0] != sizeof(float) ||
                view->nb[1] != members->nb[2] || view->nb[2] != members->nb[3] ||
                view->view_offs != members->view_offs + n*members->nb[1] ||
                copy->src[0] != view || !ggml_are_same_shape(copy, view) || !ggml_is_contiguous(copy)) {
            return false;
        }
        if (n == 0) {
            sum = copy;
        } else {
            const ggml_tensor * add = graph->nodes[i+offsets[n]+2];
            if (add->src[0] != sum || add->src[1] != copy || !ggml_are_same_shape(add, copy)) {
                return false;
            }
            sum = add;
        }
    }
    if (dst->src[0] != sum || !ggml_are_same_shape(dst, sum) || !ggml_is_contiguous(dst) ||
            ggml_get_op_params_f32(dst, 0) != 0.25f || ggml_get_op_params_f32(dst, 1) != 0.0f) {
        return false;
    }
    match.src = src;
    match.ids = ids;
    match.dst = dst;
    return true;
}

static bool ggml_cuda_mean4_ranges_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const uintptr_t av = (uintptr_t) a->data;
    const uintptr_t bv = (uintptr_t) b->data;
    return av <= bv ? bv-av < ggml_nbytes(a) : av-bv < ggml_nbytes(b);
}

// QSA complete-block selection (qwen4exp_select_complete_blocks): top-512 blocks -> ascending order -> cells with
// validity -> concat tail, as one kernel. Matches the 20/21-node subgraph the builder emits for 512 blocks / 2051 cells.
static int ggml_cuda_match_qsa_expand(const ggml_cgraph * graph, int first, ggml_cuda_qsa_expand_args & args) {
    if (first + 19 >= graph->n_nodes) return 0;
    if (graph->nodes[first]->op != GGML_OP_CONT || !graph->nodes[first]->src[0] || graph->nodes[first]->src[0]->op != GGML_OP_TOP_K) return 0;
    static const bool debug = getenv("GGML_QSA_EXPAND_DEBUG") != nullptr;
    static int debug_left = 3;
    auto reject = [&](int line) {
        if (debug && debug_left-- > 0) {
            fprintf(stderr, "qsa_expand: reject at line %d, node %d (%s)\n", line, first, graph->nodes[first]->name);
            for (int j = 0; j < 22 && first + j < graph->n_nodes; ++j) {
                const ggml_tensor * t = graph->nodes[first + j];
                fprintf(stderr, "  [%2d] %-10s %-6s [%lld,%lld,%lld,%lld] %s\n", j, ggml_op_name(t->op), ggml_type_name(t->type),
                        (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], (long long) t->ne[3], t->name);
            }
        }
        return 0;
    };
    const ggml_op expected[] = {GGML_OP_CONT, GGML_OP_VIEW, GGML_OP_CPY, GGML_OP_ARGSORT,
        GGML_OP_GET_ROWS, GGML_OP_RESHAPE, GGML_OP_RESHAPE, GGML_OP_GET_ROWS, GGML_OP_RESHAPE,
        GGML_OP_CPY, GGML_OP_SCALE, GGML_OP_VIEW, GGML_OP_GET_ROWS, GGML_OP_SCALE, GGML_OP_UNARY,
        GGML_OP_MUL, GGML_OP_SCALE, GGML_OP_CPY, GGML_OP_RESHAPE, GGML_OP_VIEW, GGML_OP_CONCAT};
    const ggml_tensor * n[21];
    for (int j = 0; j < 19; ++j) {
        n[j] = graph->nodes[first+j];
        if (n[j]->op != expected[j]) return reject(__LINE__);
    }
    // the tail may arrive through a view (a strip of the tail input) or a reshape of the whole input
    const bool tail_view = graph->nodes[first+19]->op == GGML_OP_VIEW || graph->nodes[first+19]->op == GGML_OP_RESHAPE;
    const int node_count = tail_view ? 21 : 20;
    if (first + node_count > graph->n_nodes) return reject(__LINE__);
    n[20] = graph->nodes[first+node_count-1];
    if (n[20]->op != GGML_OP_CONCAT) return reject(__LINE__);
    // the tail the concat reads: the scheduler may substitute an input copy for the graph's own view node (the tail
    // indices are a host input), so take the concat's actual source rather than nodes[first+19]
    n[19] = n[20]->src[1];
    if (!n[19]) return reject(__LINE__);
    auto source = [&](int node, int src, int producer) { return n[node]->src[src] == n[producer]; };
    for (const auto & edge : {std::array<int,3>{1,0,0}, {2,0,0}, {3,0,2}, {4,0,1}, {4,1,3},
            {5,0,4}, {6,0,5}, {7,1,6}, {8,0,7}, {9,0,8}, {10,0,9}, {12,0,11}, {12,1,5},
            {13,0,12}, {14,0,13}, {15,0,10}, {15,1,14}, {16,0,15}, {17,0,16}, {18,0,17},
            {20,0,18}}) {
        if (!source(edge[0], edge[1], edge[2])) { if (debug) fprintf(stderr, "qsa_expand: edge n[%d]->src[%d] != n[%d] (is %s)\n", edge[0], edge[1], edge[2], n[edge[0]]->src[edge[1]] ? n[edge[0]]->src[edge[1]]->name : "null"); return reject(__LINE__); }
    }
    const auto * blocks = n[0]->src[0];
    const auto * scores = n[11]->src[0];
    const auto * cells = n[7]->src[0];
    const auto * tail = n[19];
    if (!blocks || !scores || !cells || blocks->op != GGML_OP_TOP_K || blocks->src[0] != scores ||
            blocks->type != GGML_TYPE_I32 || scores->type != GGML_TYPE_F32 || cells->type != GGML_TYPE_I32 ||
            tail->type != GGML_TYPE_I32 || n[20]->type != GGML_TYPE_I32 ||
            ggml_get_op_params_i32(n[3],0) != GGML_SORT_ORDER_ASC ||
            ggml_get_unary_op(n[14]) != GGML_UNARY_OP_STEP || ggml_get_op_params_i32(n[20],0) != 0) return reject(__LINE__);
    auto shape = [](const ggml_tensor * t, int64_t a, int64_t b, int64_t c=1, int64_t d=1) {
        return t->ne[0]==a && t->ne[1]==b && t->ne[2]==c && t->ne[3]==d;
    };
    // ns > 1: split KV streams, one selection per stream on the trailing dimension (the kernel runs grid.y = stream)
    const int64_t nq = blocks->ne[1], nb = scores->ne[0], ns = blocks->ne[2];
    if (nq < 1 || nq > INT_MAX || nb < 512 || nb > 16777216 || ns < 1 || ns > 65535 ||
            !shape(blocks,512,nq,ns) || !shape(scores,nb,nq,ns) || !shape(cells,4,nb,ns) || !shape(tail,3,nq,1,ns) ||
            !shape(n[0],512,nq,ns) || !shape(n[1],1,512,nq,ns) || !shape(n[2],512,nq,ns) ||
            !shape(n[3],512,nq,ns) || !shape(n[4],1,512,nq,ns) || !shape(n[5],512,nq,ns) ||
            !shape(n[6],512*nq,ns) || !shape(n[7],4,512*nq,ns) || !shape(n[8],4,512,nq,ns) ||
            !shape(n[9],4,512,nq,ns) || !shape(n[10],4,512,nq,ns) || !shape(n[11],1,nb,nq,ns) ||
            !shape(n[12],1,512,nq,ns) || !shape(n[13],1,512,nq,ns) || !shape(n[14],1,512,nq,ns) ||
            !shape(n[15],4,512,nq,ns) || !shape(n[16],4,512,nq,ns) || !shape(n[17],4,512,nq,ns) ||
            !shape(n[18],2048,nq,1,ns) || !shape(n[20],2051,nq,1,ns)) return reject(__LINE__);
    for (int j : {2,9,10,11,12,13,14,15,16}) if (n[j]->type != GGML_TYPE_F32) return reject(__LINE__);
    for (int j : {0,1,3,4,5,6,7,8,17,18,19,20}) if (n[j]->type != GGML_TYPE_I32) return reject(__LINE__);
    for (int j : {10,13,16}) {
        if (ggml_get_op_params_f32(n[j],0) != 1.0f || ggml_get_op_params_f32(n[j],1) != (j==16 ? -1.0f : 1.0f)) return reject(__LINE__);
    }
    for (const auto * t : {blocks,scores,cells,tail,n[20]}) {
        if (!ggml_is_contiguous(t) || t->nb[0] != 4) return reject(__LINE__);
    }
    if (n[1]->view_offs != 0 || n[11]->view_offs != 0 ||
            n[1]->nb[1] != 4 || n[1]->nb[2] != size_t(512)*4 ||
            n[11]->nb[1] != 4 || n[11]->nb[2] != size_t(nb)*4) return reject(__LINE__);
    int indices[21], count=0; ggml_op ops[21];
    for (int j=0;j<node_count;++j) {
        if (j==11 || (tail_view && j==19)) continue;
        indices[count]=first+j;ops[count++]=graph->nodes[first+j]->op;
    }
    const int outputs[] = {first+2,first+9,first+17,first+18,first+node_count-1};
    if (!ggml_can_fuse_subgraph_ext(graph, indices, count, ops, outputs, 5)) return reject(__LINE__);
    args = {blocks,scores,cells,tail,graph->nodes[first+2],graph->nodes[first+9],graph->nodes[first+17],graph->nodes[first+node_count-1]};
    return node_count-1;
}

static bool ggml_cuda_qsa_expand_alias_ok(const ggml_cuda_qsa_expand_args & args) {
    const ggml_tensor * outputs[] = {args.cast_blocks,args.cast_cells,args.expanded,args.output};
    for (int i=0;i<4;++i) {
        for (const auto * input : {args.blocks,args.scores,args.cells,args.tail}) {
            if (ggml_cuda_mean4_ranges_overlap(input,outputs[i])) return false;
        }
        for (int j=0;j<i;++j) if (ggml_cuda_mean4_ranges_overlap(outputs[i],outputs[j])) return false;
    }
    return true;
}

// true when the BF16 WMMA GEMM would take this MUL_MAT / MUL_MAT_ID, so MMQ-based fusions leave it alone
static bool ggml_cuda_mmb_claims(ggml_backend_cuda_context & ctx, const ggml_tensor * t) {
    if (!t || !t->src[0] || !t->src[1]) {
        return false;
    }
    if (t->op == GGML_OP_MUL_MAT_ID) {
        if (ggml_cuda_mmb_r2_packed(t->src[0])) return true;   // R2 layout: only the R2 kernels can read it
        return t->src[2] && ggml_cuda_mmb_supported_mmid(ctx, t->src[0], t->src[1], t->src[2], t);
    }
    if (t->op == GGML_OP_MUL_MAT && (ggml_cuda_mmb_dq_packed(t->src[0]) || ggml_cuda_mmb_q4k_tile_packed(t->src[0]))) return true;   // in-place packed layout
    return t->op == GGML_OP_MUL_MAT && ggml_cuda_mmb_supported_mm(ctx, t->src[0], t->src[1], t);
}

// ggml_cuda_try_fuse: node i was computed on its own and no later node is skipped
static constexpr int GGML_CUDA_FUSED_SELF = -1;

// Returns a BF16 cache entry for the producer of t to fill when the next node that computes anything is an MMB GEMM reading t, else nullptr.
// f16 (optional): the producer can write an F16 copy instead (dense F16); set when the entry is F16, which happens
// only when every reader of t is a dense-r2 GEMM (MMB_F16_ONLY).
static uint16_t * ggml_cuda_bf16_for_mmb_reader(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i_last,
        const ggml_tensor * t, bool * f16 = nullptr) {
    if (f16) *f16 = false;
    if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) {
        return nullptr;
    }
    for (int k = i_last + 1; k < cgraph->n_nodes && k <= i_last + 4; ++k) {
        ggml_tensor * n = cgraph->nodes[k];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        const ggml_tensor * x = n->src[1];
        if (n->op == GGML_OP_MUL_MAT && x && (x == t || (x->view_src == t && x->view_offs == 0)) && ggml_is_contiguous(x) &&
            ggml_nelements(x) == ggml_nelements(t) && ggml_cuda_mmb_supported_mm(ctx, n->src[0], x, n)) {
            if (f16 && ggml_cuda_mmb_f16_reader(ctx, n) == 1 && (ggml_cuda_mmb_f16_marks(ctx, t) & MMB_F16_ONLY)) {
                uint16_t * p = ggml_cuda_mmb_cache_produce(ctx, x, (size_t) ggml_nelements(x), true);
                *f16 = p != nullptr;
                return p;
            }
            return ggml_cuda_mmb_cache_produce(ctx, x, (size_t) ggml_nelements(x));
        }
        return nullptr;
    }
    return nullptr;
}

// qwen4exp chunked Gated DeltaNet prefill: the q/k L2 norms RMS_NORM(x, eps/n) -> SCALE(s) (x2) at node i whose only
// reader is a chunk-eligible GATED_DELTA_NET. Returns the index of the last matched node (-1: no match) and the GDN index,
// the raw q/k views, eps (n * eps/n) and the factor s*sqrt(n) of x * s*sqrt(n) * rsqrt(sum(x^2) + eps).
static int ggml_cuda_gdn_qk_norm_match(const ggml_cgraph * cgraph, const int i, int & ig, const ggml_tensor *& q_raw,
        const ggml_tensor *& k_raw, float & eps, float & mul) {
    const ggml_tensor * node = cgraph->nodes[i];
    if (node->op != GGML_OP_RMS_NORM) {
        return -1;
    }
    auto next_compute = [&](int k) {
        while (k < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[k])) {
            k++;
        }
        return k;
    };
    const int iq_s = next_compute(i + 1);
    const int ik_n = iq_s < cgraph->n_nodes ? next_compute(iq_s + 1) : cgraph->n_nodes;
    const int ik_s = ik_n < cgraph->n_nodes ? next_compute(ik_n + 1) : cgraph->n_nodes;
    if (ik_s >= cgraph->n_nodes) {
        return -1;
    }
    const ggml_tensor * qs = cgraph->nodes[iq_s];
    const ggml_tensor * kn = cgraph->nodes[ik_n];
    const ggml_tensor * ks = cgraph->nodes[ik_s];
    q_raw = node->src[0];
    k_raw = kn->src[0];
    bool ok = qs->op == GGML_OP_SCALE && qs->src[0] == node && kn->op == GGML_OP_RMS_NORM && ks->op == GGML_OP_SCALE &&
        ks->src[0] == kn && q_raw && k_raw && node->ne[0] == 128 && q_raw->type == GGML_TYPE_F32 &&
        node->type == GGML_TYPE_F32 && qs->type == GGML_TYPE_F32 && ks->type == GGML_TYPE_F32 &&
        ggml_are_same_shape(q_raw, k_raw) &&
        ggml_get_op_params_f32(node, 0) == ggml_get_op_params_f32(kn, 0) &&
        ggml_get_op_params_f32(qs, 0) == ggml_get_op_params_f32(ks, 0) &&
        ggml_get_op_params_f32(qs, 1) == 0.0f && ggml_get_op_params_f32(ks, 1) == 0.0f;
    ig = -1;
    for (int k = ik_s + 1; ok && k < cgraph->n_nodes && k <= ik_s + 24; ++k) {
        const ggml_tensor * g = cgraph->nodes[k];
        if (g->op == GGML_OP_GATED_DELTA_NET && g->src[0] == qs && g->src[1] == ks) {
            ig = k;
            break;
        }
    }
    ok = ok && ig > 0 &&
        ggml_node_get_use_count(cgraph, i) == 1 && ggml_node_get_use_count(cgraph, iq_s) == 1 &&
        ggml_node_get_use_count(cgraph, ik_n) == 1 && ggml_node_get_use_count(cgraph, ik_s) == 1 &&
        ((node->flags | qs->flags | kn->flags | ks->flags) & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
        ggml_cuda_gdn_chunk_eligible(cgraph->nodes[ig], q_raw, k_raw);
    if (!ok) {
        return -1;
    }
    const float n = (float) node->ne[0];
    eps = ggml_get_op_params_f32(node, 0) * n;
    mul = ggml_get_op_params_f32(qs, 0) * sqrtf(n);
    return ik_s;
}

// shared-expert merge after the MoE weighted reduction `red`: SIGMOID(gate [1, T]) -> MUL(shexp, .) -> ADD(red, .).
// One predicate for the fusion in ggml_cuda_try_fuse and the reorder in graph_optimize, so nodes are only moved
// when the fusion can fire (use counts are checked by each caller).
static bool ggml_cuda_moe_sgma_enabled() {
    static const bool on = !(getenv("GGML_CUDA_DISABLE_FUSION") != nullptr && std::atoi(getenv("GGML_CUDA_DISABLE_FUSION")));
    return on;
}

static bool ggml_cuda_moe_sgma_tail(const ggml_cuda_moe_weighted_reduction_match & m, const ggml_tensor * sig,
                                    const ggml_tensor * mul, const ggml_tensor * add) {
    const ggml_tensor * red = m.dst;
    return sig->op == GGML_OP_UNARY && ggml_get_unary_op(sig) == GGML_UNARY_OP_SIGMOID && sig->ne[0] == 1 &&
        mul->op == GGML_OP_MUL && mul->src[1] == sig && add->op == GGML_OP_ADD &&
        ((add->src[0] == mul && add->src[1] == red) || (add->src[1] == mul && add->src[0] == red)) &&
        ggml_are_same_shape(mul->src[0], add) && ggml_are_same_shape(red, add) && ggml_nrows(add) == ggml_nelements(sig) &&
        (sig->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && (mul->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
        (red->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
        ggml_cuda_moe_weighted_reduction_sgma_supported(m.experts, m.expert_scale, m.weights, sig->src[0], mul->src[0], add);
}

// A z GEMM marked BF16-only (ggml_cuda_gdn_z16_ok) wrote BF16 values into the first half of its F32 buffer for the GDN
// scan epilogue. When the fused out-norm is refused at run time (alignment, aliasing), the unfused gated norm reads z as
// F32: widen it in place first. It runs after the GDN op, so after the OVL join that orders the z GEMM, and a captured
// graph replays it with the GEMM that stored BF16 only.
static void ggml_cuda_gdn_widen_z16(ggml_backend_cuda_context & ctx, const ggml_tensor * z) {
    const ggml_tensor * zt = z->view_src ? z->view_src : z;
    const int64_t n = ggml_nelements(zt);
    ggml_cuda_pool_alloc<float> tmp(ctx.pool(), n);
    ggml_get_to_fp32_cuda(GGML_TYPE_BF16)(zt->data, tmp.get(), n, ctx.stream());
    CUDA_CHECK(cudaMemcpyAsync(zt->data, tmp.get(), (size_t) n * sizeof(float), cudaMemcpyDeviceToDevice, ctx.stream()));
}

static int ggml_cuda_try_fuse(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {

    if (ggml_cuda_fusion_disabled()) {
        return 0;
    }

    ggml_tensor * node = cgraph->nodes[i];

    // chains already computed by an earlier fused kernel (the chunked GDN writes its gated output norm itself)
    static thread_local std::unordered_map<const ggml_tensor *, int> s_precomputed;
    if (!s_precomputed.empty()) {
        auto it = s_precomputed.find(node);
        if (it != s_precomputed.end()) {
            const int count = it->second;
            s_precomputed.erase(it);
            return count > 0 ? count : GGML_CUDA_FUSED_SELF;
        }
    }

    if (node->op == GGML_OP_MUL_MAT && GGML_CUDA_CC_IS_RDNA3_5(ggml_cuda_info().devices[cuda_ctx->device].cc)) {
        ggml_cuda_idx_relu_sum_args args;
        const int count = ggml_cuda_match_idx_gemm(*cuda_ctx, cgraph, i, args);
        if (count > 0) {
            ggml_cuda_mmb_idx_score(*cuda_ctx, node->src[0], node->src[1], args.dst,
                args.vis_tails  ? (const int32_t *) args.vis_tails->data  : nullptr,
                args.vis_starts ? (const int32_t *) args.vis_starts->data : nullptr);
            return count - 1;
        }
    }

    // prefill shared-expert merge: SIGMOID(gate [1, T]) -> MUL(shexp [n, T], gate) -> ADD(moe_out, .) in one kernel
    if (node->op == GGML_OP_UNARY && ggml_get_unary_op(node) == GGML_UNARY_OP_SIGMOID && i + 2 < cgraph->n_nodes &&
            node->type == GGML_TYPE_F32 && node->ne[0] == 1 && ggml_nrows(node) >= 2) {
        ggml_tensor * mul = cgraph->nodes[i + 1];
        ggml_tensor * add = cgraph->nodes[i + 2];
        const ggml_tensor * gate = node->src[0];
        if (mul->op == GGML_OP_MUL && add->op == GGML_OP_ADD && mul->src[1] == node && (add->src[0] == mul || add->src[1] == mul)) {
            const ggml_tensor * src   = mul->src[0];
            const ggml_tensor * other = add->src[0] == mul ? add->src[1] : add->src[0];
            auto aliases_ok = [&](const ggml_tensor * t) {   // disjoint from out, or the same elements in place
                const uintptr_t a0 = (uintptr_t) t->data, a1 = a0 + ggml_nbytes(t), b0 = (uintptr_t) add->data, b1 = b0 + ggml_nbytes(add);
                return !(a0 < b1 && b0 < a1) || (t->data == add->data && ggml_are_same_layout(t, add));
            };
            if (gate->type == GGML_TYPE_F32 && ggml_is_contiguous(gate) && src->type == GGML_TYPE_F32 && other->type == GGML_TYPE_F32 &&
                    add->type == GGML_TYPE_F32 && mul->type == GGML_TYPE_F32 && ggml_is_contiguous(src) && ggml_is_contiguous(other) &&
                    ggml_is_contiguous(add) && ggml_are_same_shape(src, add) && ggml_are_same_shape(other, add) &&
                    ggml_are_same_shape(mul, add) && ggml_nrows(add) == ggml_nelements(node) && other != mul &&
                    !ggml_cuda_mmb_is_bf16_only(*cuda_ctx, add) && aliases_ok(src) && aliases_ok(other) && aliases_ok(gate) &&
                    ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD }, { i + 2 })) {
                ggml_cuda_op_sigmoid_gate_mul_add(*cuda_ctx, gate, src, other, add);
                return 2;
            }
        }
    }

    // qwen4exp GDN: ssm_beta / ssm_alpha, two narrow F32-weight GEMMs on the same activations, in one pass over them.
    // The second node's output is written early, so it must not overlap anything the nodes in between touch.
    if (node->op == GGML_OP_MUL_MAT && node->src[0]->type == GGML_TYPE_F32 && node->src[0]->ne[1] <= 64 && node->src[1]->type == GGML_TYPE_F32 &&
            node->src[1]->ne[1] * node->src[1]->ne[2] >= 512 && GGML_CUDA_CC_IS_RDNA3_5(ggml_cuda_info().devices[cuda_ctx->device].cc) &&
            ggml_cuda_mmb_supported_mm(*cuda_ctx, node->src[0], node->src[1], node)) {
        for (int j = i + 1; j < cgraph->n_nodes && j <= i + 8; ++j) {
            ggml_tensor * n2 = cgraph->nodes[j];
            if (!(n2->op == GGML_OP_MUL_MAT && n2->src[1] == node->src[1] && n2->src[0]->type == GGML_TYPE_F32 &&
                    n2->src[0]->ne[0] == node->src[0]->ne[0] && n2->src[0]->ne[1] <= 64 && n2->src[2] == nullptr &&
                    ggml_cuda_mmb_supported_mm(*cuda_ctx, n2->src[0], n2->src[1], n2))) {
                continue;
            }
            auto overlaps = [](const ggml_tensor * a, const ggml_tensor * b) {
                if (!a || !b || !a->data || !b->data) return false;
                const uintptr_t a0 = (uintptr_t) a->data, a1 = a0 + ggml_nbytes(a), b0 = (uintptr_t) b->data, b1 = b0 + ggml_nbytes(b);
                return a0 < b1 && b0 < a1;
            };
            bool ok = !overlaps(n2, node) && !overlaps(n2, node->src[1]);
            for (int k = i + 1; ok && k < j; ++k) {
                const ggml_tensor * t = cgraph->nodes[k];
                ok = !overlaps(n2, t);
                for (int sidx = 0; ok && sidx < GGML_MAX_SRC && t->src[sidx]; ++sidx) ok = !overlaps(n2, t->src[sidx]);
            }
            if (ok && ggml_cuda_mmb_f32_dual(*cuda_ctx, node->src[0], n2->src[0], node->src[1], node, n2)) {
                s_precomputed[n2] = 0;
                return GGML_CUDA_FUSED_SELF;
            }
            break;
        }
    }

    // chunked GDN prefill: RMS_NORM(view of the GDN output) -> MUL(w) -> MUL(sigmoid(z)) is applied by the scan kernel
    // as its epilogue (rms_rows_f32<true> math), so the pre-norm output never round-trips through memory
    if (node->op == GGML_OP_GATED_DELTA_NET && GGML_CUDA_CC_IS_RDNA3_5(ggml_cuda_info().devices[cuda_ctx->device].cc)) {
        const ggml_tensor * v = node->src[2];
        int ix = -1;
        for (int j = i + 1; j < cgraph->n_nodes && j <= i + 16; ++j) {
            ggml_tensor * r = cgraph->nodes[j];
            if (r->op == GGML_OP_VIEW && r->view_src == node && r->view_offs == 0) {
                ix = j;
            }
            if (r->op != GGML_OP_RMS_NORM) {
                continue;
            }
            const ggml_tensor * x = r->src[0];
            if (!(x && x->view_src == node && x->view_offs == 0)) {
                break;
            }
            ggml_cuda_norm_gated_match m;
            const int sk = ggml_cuda_norm_gated_match_at(cgraph, j, m);
            const int64_t S = v->ne[0], H = v->ne[1], T = v->ne[2], NS = v->ne[3];
            const bool ok = sk > 0 && !m.staged && m.pre < 0 && m.x == x && m.z && S == 128 &&
                x->ne[0] == S && x->ne[1] == H && x->ne[2] == T && x->ne[3] == NS && x->nb[0] == 4 && x->nb[1] == (size_t) S * 4 &&
                x->nb[2] == (size_t) S * H * 4 && (NS == 1 || x->nb[3] == (size_t) S * H * T * 4) &&
                ggml_nelements(m.dst) == S * H * T * NS && ggml_is_contiguous(m.dst) &&
                ggml_nelements(m.z) == S * H * T * NS && ggml_is_contiguous(m.z) && ggml_nelements(m.w) == S &&
                (ix < 0 || ggml_node_get_use_count(cgraph, ix) == 1) &&
                (m.dst->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                ggml_cuda_gdn_chunk_eligible_node(node);
            // the norm output is written during the scan, earlier than in the unfused schedule: it must not overlap the GDN
            // tensor (output rows + state tail) and may alias z only element for element
            auto overlap = [](const ggml_tensor * a, const ggml_tensor * b) {
                const uintptr_t a0 = (uintptr_t) a->data, a1 = a0 + ggml_nbytes(a), b0 = (uintptr_t) b->data, b1 = b0 + ggml_nbytes(b);
                return a->data && b->data && a0 < b1 && b0 < a1;
            };
            // a BF16-only z is read in place by the scan while the norm output is written: no overlap with it at all
            const bool z16_mark = ok && ggml_cuda_mmb_is_bf16_only(*cuda_ctx, m.z->view_src ? m.z->view_src : m.z);
            const bool alias_ok = ok && !overlap(m.dst, node) &&
                (!overlap(m.dst, m.z) || (!z16_mark && m.dst->data == m.z->data && ggml_nbytes(m.dst) == ggml_nbytes(m.z)));
            if (ok && alias_ok) {
                bool f16 = false;
                uint16_t * dst16 = ggml_cuda_bf16_for_mmb_reader(*cuda_ctx, cgraph, j + sk, m.dst, &f16);
                // every reader takes the BF16 (dense F16: F16) copy: skip the F32 store
                float * dst32 = (dst16 && ggml_cuda_mmb_is_bf16_only(*cuda_ctx, m.dst)) ? nullptr : (float *) m.dst->data;
                // BF16 z: the z GEMM stored BF16 only (marked in graph_optimize); the scan reads it in place
                const bool z16 = ggml_cuda_mmb_is_bf16_only(*cuda_ctx, m.z->view_src ? m.z->view_src : m.z);
                ggml_cuda_gdn_set_out_norm(node, (const float *) m.w->data, (const float *) m.z->data, dst32, dst16, m.eps, f16, z16);
                s_precomputed[r] = sk;
            }
            // not fused with a BF16-only z: the gated norm widens z when it runs (ggml_cuda_gdn_widen_z16)
            break;
        }
    }

    // routed gate/up + SwiGLU on the BF16 WMMA path from 512 rows (32 with the small-batch opt-in): ahead of the MMQ-based expert fusions below,
    // which yield to MMB whenever it supports the GEMM
    if (node->op == GGML_OP_MUL_MAT_ID && i + 2 < cgraph->n_nodes && cgraph->nodes[i + 1]->op == GGML_OP_MUL_MAT_ID &&
            cgraph->nodes[i + 2]->op == GGML_OP_GLU) {
        ggml_tensor * glu  = cgraph->nodes[i + 2];
        ggml_tensor * gate = glu->src[0];
        ggml_tensor * up   = glu->src[1];
        const bool paired = (gate == node && up == cgraph->nodes[i + 1]) || (gate == cgraph->nodes[i + 1] && up == node);
        if (paired && ggml_cuda_mmb_supported_glu(*cuda_ctx, gate->src[0], up->src[0], up->src[1], up->src[2], glu) &&
                ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU }, { i + 2 })) {
            const int out_nodes[] = { i + 2 };
            if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, 3, out_nodes, 1)) {
                ggml_cuda_mul_mat_id_mmb_glu(*cuda_ctx, gate->src[0], up->src[0], up->src[1], up->src[2], glu);
                return 2;
            }
        }
    }

    // qwen4exp prefill convolutions: the concat writes only the columns its history copies read, and one kernel
    // replaces the tap chain (PLE) or the ssm_conv + SiLU (Gated DeltaNet). Both decisions come from the same matcher.
    if (node->op == GGML_OP_CONCAT || node->op == GGML_OP_CONT) {
        ggml_cuda_ple_conv_match pm;
        if (node->op == GGML_OP_CONCAT && ggml_cuda_ple_conv_match_at_concat(cgraph, i, pm)) {
            ggml_cuda_ple_conv_write_tail(*cuda_ctx, pm);
            return 1; // the concat and the no-op view after it
        }
        if (node->op == GGML_OP_CONT && ggml_cuda_ple_conv_match_at_tap(cgraph, i, pm)) {
            ggml_cuda_ple_conv_direct(*cuda_ctx, pm);
            return pm.silu_idx - i;
        }
    }
    if (node->op == GGML_OP_CONCAT || node->op == GGML_OP_SSM_CONV) {
        ggml_cuda_gdn_conv_match gm;
        if (node->op == GGML_OP_CONCAT && ggml_cuda_gdn_conv_match_at_concat(cgraph, i, gm)) {
            ggml_cuda_gdn_conv_write_tail(*cuda_ctx, gm);
            return 1; // the concat and the no-op view after it
        }
        if (node->op == GGML_OP_SSM_CONV && ggml_cuda_gdn_conv_match_at_conv(cgraph, i, gm)) {
            // chunked GDN prefill: if the SiLU output is read only through the q/k/v views of one chunk-eligible
            // GATED_DELTA_NET (q/k through the fused L2 norms), the chunk kernels compute the conv themselves
            if (GGML_CUDA_CC_IS_RDNA3_5(ggml_cuda_info().devices[cuda_ctx->device].cc) &&
                    i + 1 < cgraph->n_nodes && cgraph->nodes[i + 1] == gm.out) {
                const ggml_tensor * out = gm.out;
                int i_rms = -1;
                for (int k = i + 2; k < cgraph->n_nodes && k <= i + 24; ++k) {
                    const ggml_tensor * t = cgraph->nodes[k];
                    if (t->op == GGML_OP_RMS_NORM && t->src[0] && t->src[0]->view_src == out) { i_rms = k; break; }
                }
                int ig = -1; const ggml_tensor * q_raw = nullptr; const ggml_tensor * k_raw = nullptr; float eps = 0.0f, mul = 1.0f;
                const int last = i_rms > 0 ? ggml_cuda_gdn_qk_norm_match(cgraph, i_rms, ig, q_raw, k_raw, eps, mul) : -1;
                const ggml_tensor * gdn = last > 0 ? cgraph->nodes[ig] : nullptr;
                const ggml_tensor * v_raw = gdn ? gdn->src[2] : nullptr;
                bool ok = gdn && v_raw && q_raw->view_src == out && k_raw->view_src == out && v_raw->view_src == out &&
                    (out->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && ggml_node_get_use_count(cgraph, i + 1) == 3 &&
                    out->ne[0] == gm.C && ggml_is_contiguous(out) && gm.x->ne[0] == gm.C &&
                    q_raw->nb[2] == (size_t) gm.C * 4 && v_raw->nb[2] == (size_t) gm.C * 4 && v_raw->nb[1] == 128 * 4 &&
                    q_raw->ne[3] == gm.S && v_raw->ne[3] == gm.S && q_raw->ne[2] == gm.T &&
                    (gm.S == 1 || (q_raw->nb[3] == (size_t) gm.C * gm.T * 4 && k_raw->nb[3] == q_raw->nb[3] && v_raw->nb[3] == q_raw->nb[3])) &&
                    q_raw->view_offs % 16 == 0 && k_raw->view_offs % 16 == 0 && v_raw->view_offs % 16 == 0 && gm.C % 4 == 0;
                // the three views are the only readers of the SiLU output, and each view has exactly one reader
                for (int k = i + 2; ok && k < cgraph->n_nodes; ++k) {
                    const ggml_tensor * t = cgraph->nodes[k];
                    for (int sidx = 0; ok && sidx < GGML_MAX_SRC && t->src[sidx]; ++sidx) {
                        const ggml_tensor * sv = t->src[sidx];
                        if (sv == out) {
                            ok = t == q_raw || t == k_raw || t == v_raw;
                        } else if (sv->view_src == out) {
                            ok = (sv == q_raw && t == cgraph->nodes[i_rms]) || (sv == k_raw && t->op == GGML_OP_RMS_NORM && t->src[0] == k_raw) ||
                                 (sv == v_raw && t == gdn);
                        }
                    }
                }
                if (ok) {
                    ggml_cuda_gdn_set_qk_norm(gdn, q_raw, k_raw, eps, mul);
                    ggml_cuda_gdn_set_conv(gdn, (const float *) gm.x->data, (const float *) gm.state->data, (const float *) gm.w->data,
                        gm.C, (int64_t) (q_raw->view_offs / 4), (int64_t) (k_raw->view_offs / 4), (int64_t) (v_raw->view_offs / 4));
                    s_precomputed[cgraph->nodes[i_rms]] = last - i_rms;
                    return 1;
                }
            }
            ggml_cuda_gdn_conv_direct(*cuda_ctx, gm);
            return 1;
        }
    }
    if (node->op == GGML_OP_UNARY && GGML_CUDA_CC_IS_RDNA3_5(ggml_cuda_info().devices[cuda_ctx->device].cc)) {
        ggml_cuda_idx_relu_sum_args args;
        const int count = ggml_cuda_match_idx_relu_sum(cgraph, i, args);
        if (count > 0) {
            ggml_cuda_op_idx_relu_sum(*cuda_ctx, args);
            return count - 1;
        }
    }


    if (node->op == GGML_OP_MUL_MAT_ID && cuda_ctx->stream_context().concurrent_events.empty() &&
            ggml_cuda_match_shared_expert(cgraph, i, i + 3) &&
            ggml_cuda_should_fuse_mul_mat_vec_q(cgraph->nodes[i + 2]->src[1])) {
        const int outputs[] = { i + 2, i + 5 };
        if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, 6, outputs, 2)) {
            ggml_tensor * routed = cgraph->nodes[i + 2];
            ggml_tensor * shared = cgraph->nodes[i + 5];
            const ggml_tensor * up = routed->src[1];
            ggml_cuda_mm_fusion_args_host fusion{};
            fusion.gate = routed->src[0]->src[0];
            fusion.glu_op = ggml_get_glu_op(routed);
            fusion.glu_limit = ggml_get_op_params_f32(routed, 3);
            fusion.shared_up = shared->src[1]->src[0];
            fusion.shared_gate = shared->src[0]->src[0];
            fusion.shared_dst = shared;
            ggml_cuda_mul_mat_vec_q(*cuda_ctx, up->src[0], up->src[1], up->src[2], routed, &fusion);
            return 5;
        }
    }

    if (node->op == GGML_OP_MUL) {
        ggml_cuda_moe_weighted_reduction_match match;
        if (ggml_cuda_match_moe_weighted_reduction(cgraph, i, match)) {
            int count = match.node_count;
            const ggml_tensor * merge = nullptr;
            {   // shared-expert merge: ADD(reduction, ffn_shexp_gated) right after, with the reduction used only there
                const int nadd = i + match.node_count;
                if (ggml_cuda_mmb_blk16() && nadd < cgraph->n_nodes && ggml_node_has_n_uses(cgraph, i + match.node_count - 1, 1)) {
                    const ggml_tensor * add = cgraph->nodes[nadd];
                    if (add->op == GGML_OP_ADD && add->type == GGML_TYPE_F32 && ggml_is_contiguous(add) &&
                            ggml_are_same_shape(add, match.dst) && ggml_cuda_mmb_is_bf16_only(*cuda_ctx, add)) {
                        const ggml_tensor * o = add->src[0] == match.dst ? add->src[1] : (add->src[1] == match.dst ? add->src[0] : nullptr);
                        if (o && o->type == GGML_TYPE_F32 && ggml_is_contiguous(o) && ggml_are_same_shape(o, match.dst)) {
                            merge = o; match.dst = const_cast<ggml_tensor *>(add); count = match.node_count + 1;
                        }
                    }
                }
            }
            // prefill shared-expert merge right after: SIGMOID(gate [1, T]) -> MUL(shexp, .) -> ADD(reduction, .), the reduction
            // and the product used only there -> one kernel (bit-identical to reduction + sigmoid_gate_mul_add_f32)
            if (ggml_cuda_moe_sgma_enabled() && !merge && i + count + 2 < cgraph->n_nodes && ggml_node_has_n_uses(cgraph, i + count - 1, 1)) {
                ggml_tensor * sig = cgraph->nodes[i + count], * mul = cgraph->nodes[i + count + 1], * add = cgraph->nodes[i + count + 2];
                if (ggml_cuda_moe_sgma_tail(match, sig, mul, add) &&
                        ggml_node_has_n_uses(cgraph, i + count, 1) && ggml_node_has_n_uses(cgraph, i + count + 1, 1)) {
                    const int out_idx = i + count + 2;
                    if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, count + 3, &out_idx, 1)) {
                        if (ggml_cuda_op_moe_weighted_reduction_sgma(*cuda_ctx, match.experts, match.expert_scale, match.weights,
                                                                     sig->src[0], mul->src[0], add)) {
                            return count + 2;
                        }
                    }
                }
            }
            // residual ADD of the F32 reduction (views in between), the reduction used only there: the ADD reads the
            // residual once per element before writing, so the residual may be the ADD's own (in-place) buffer
            if (!merge && !ggml_cuda_mmb_is_bf16_only(*cuda_ctx, match.dst) && ggml_node_has_n_uses(cgraph, i + match.node_count - 1, 1)) {
                int nadd = i + match.node_count;
                while (nadd < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[nadd])) {
                    nadd++;
                }
                ggml_tensor * add = nadd < cgraph->n_nodes ? cgraph->nodes[nadd] : nullptr;
                if (add && add->op == GGML_OP_ADD && add->type == GGML_TYPE_F32 && ggml_is_contiguous(add) &&
                        ggml_are_same_shape(add, match.dst) && !ggml_cuda_mmb_is_bf16_only(*cuda_ctx, add)) {
                    const ggml_tensor * o = add->src[0] == match.dst ? add->src[1] : (add->src[1] == match.dst ? add->src[0] : nullptr);
                    if (o && o != match.dst && o->type == GGML_TYPE_F32 && ggml_is_contiguous(o) && ggml_are_same_shape(o, match.dst) &&
                            ggml_cuda_check_fusion_memory_ranges(cgraph, i, match.node_count, &nadd, 1)) {
                        const char * a0 = (const char *) add->data, * a1 = a0 + ggml_nbytes(add);
                        const char * o0 = (const char *) o->data,   * o1 = o0 + ggml_nbytes(o);
                        if (o0 == a0 || o1 <= a0 || a1 <= o0) {
                            ggml_cuda_op_moe_weighted_reduction(
                                *cuda_ctx, match.experts, match.expert_scale, match.weights, add, o);
                            return nadd - i;
                        }
                    }
                }
            }
            const int output_idx = i + count - 1;
            if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, count, &output_idx, 1)) {
                ggml_cuda_op_moe_weighted_reduction(
                    *cuda_ctx, match.experts, match.expert_scale, match.weights, match.dst, merge);
                return count - 1;
            }
        }
    }

#if defined(GGML_USE_HIP)
    // RDNA3.5 decode: the router MUL_MAT of one token directly followed by its top-k chain runs as one launch
    if (node->op == GGML_OP_MUL_MAT && i + 1 < cgraph->n_nodes) {
        ggml_cuda_topk_moe_match m;
        if (ggml_cuda_match_topk_moe(cgraph, i + 1, m) && m.logits == node &&
                ggml_cuda_topk_moe_router_ok(node, m.weights, m.ids, m.args) &&
                ggml_cuda_check_fusion_memory_ranges(cgraph, i + 1, m.n_ops, m.out_nodes, 2, /*is_topk_moe=*/true) &&
                ggml_cuda_topk_moe_router_ready(*cuda_ctx)) {
            ggml_cuda_op_topk_moe_router(*cuda_ctx, node, m.weights, m.ids, m.clamp, m.scale, m.bias, m.args);
            return m.n_ops;
        }
    }
    // the FFN norm in front of it (RMS_NORM -> MUL; the MUL also feeds the expert matvecs) is computed by that kernel
    if (node->op == GGML_OP_RMS_NORM && i + 3 < cgraph->n_nodes && ggml_node_has_n_uses(cgraph, i, 1)) {
        ggml_tensor * mul    = cgraph->nodes[i + 1];
        ggml_tensor * router = cgraph->nodes[i + 2];
        ggml_cuda_topk_moe_match m;
        const int out_mul = i + 1;
        if (router->op == GGML_OP_MUL_MAT && ggml_cuda_topk_moe_router_rms_norm_ok(node, mul, router) &&
                ggml_cuda_match_topk_moe(cgraph, i + 3, m) && m.logits == router &&
                ggml_cuda_topk_moe_router_ok(router, m.weights, m.ids, m.args) &&
                ggml_cuda_check_fusion_memory_ranges(cgraph, i + 3, m.n_ops, m.out_nodes, 2, /*is_topk_moe=*/true) &&
                ggml_cuda_check_fusion_memory_ranges(cgraph, i, 3, &out_mul, 1) &&
                ggml_cuda_topk_moe_router_ready(*cuda_ctx)) {
            ggml_cuda_op_topk_moe_router(*cuda_ctx, router, m.weights, m.ids, m.clamp, m.scale, m.bias, m.args, node);
            return m.n_ops + 2;
        }
    }
#endif // defined(GGML_USE_HIP)

    // RDNA3.5 decode: consecutive single-column K-quant MUL_MATs that read the same activation vector (attention
    // Q/K/V) share one quantization and one launch. The group starts at node i0; with rms_norm the activation is the
    // RMS_NORM -> MUL at i_first, i_first + 1, read only by the group, and the kernel computes it. Returns the index of
    // the last fused node minus i_first, or -1.
    auto try_kq_group = [&](const int i0, const int i_first, const ggml_tensor * rms_norm) -> int {
        const int i = i0;
        const ggml_tensor * y = cgraph->nodes[i]->src[1];
        ggml_cuda_mmv_group_seg segs[GGML_CUDA_MMV_GROUP_MAX];
        int out_nodes[GGML_CUDA_MMV_GROUP_MAX];
        int nseg  = 0;
        int j_end = i;
        for (int j = i; j < cgraph->n_nodes && nseg < GGML_CUDA_MMV_GROUP_MAX; ++j) {
            ggml_tensor * n = cgraph->nodes[j];
            if (j > i && ggml_cuda_is_view_or_noop(n)) {
                continue;
            }
            if (n->op != GGML_OP_MUL_MAT || n->src[2] != nullptr || n->src[1] != y || (n->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
                    n->type != GGML_TYPE_F32 || !ggml_is_contiguous(n) || !ggml_cuda_mmvq_kq_group_seg_ok(n->src[0], y)) {
                break;
            }
            segs[nseg].w = n->src[0];
            segs[nseg].dst = n;
            out_nodes[nseg++] = j;
            j_end = j;
        }
        // a direct reader right after the group (bias ADD, GLU of a gate/up pair) has its own fused matvec
        int j_next = j_end + 1;
        while (j_next < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j_next])) {
            j_next++;
        }
        for (int k = 0; j_next < cgraph->n_nodes && k < GGML_MAX_SRC; ++k) {
            for (int m = 0; m < nseg; ++m) {
                if (cgraph->nodes[j_next]->src[k] == segs[m].dst) {
                    nseg = 0;
                }
            }
        }
        if (rms_norm && !ggml_node_has_n_uses(cgraph, i_first + 1, nseg)) {
            nseg = 0;
        }
        if (nseg >= 2 && ggml_cuda_check_fusion_memory_ranges(cgraph, i_first, j_end - i_first + 1, out_nodes, nseg)) {
            // an F16 SET_ROWS of a segment into a cache (V without its own fused store) a few nodes later is written by
            // the group too, when no node in between touches that cache and the row index is a graph input
            auto root = [](const ggml_tensor * t) { return t->view_src ? t->view_src : t; };
            ggml_tensor * stores[GGML_CUDA_MMV_GROUP_MAX] = {};
            for (int k = j_end + 1; k < cgraph->n_nodes && k <= j_end + 32; ++k) {
                ggml_tensor * t = cgraph->nodes[k];
                if (t->op != GGML_OP_SET_ROWS) {
                    continue;
                }
                int m = -1;
                for (int q = 0; q < nseg; ++q) {
                    if (root(t->src[0]) == segs[q].dst && !segs[q].set_rows && !stores[q]) {
                        m = q;
                    }
                }
                if (m < 0 || !ggml_cuda_mmvq_kq_group_set_rows_ok(t, segs[m].dst) || root(t->src[1])->op != GGML_OP_NONE) {
                    continue;
                }
                bool ok = true;
                for (int u = j_end + 1; u < k && ok; ++u) {
                    const ggml_tensor * n = cgraph->nodes[u];
                    ok = root(n) != root(t);
                    for (int q = 0; q < GGML_MAX_SRC && n->src[q] && ok; ++q) {
                        ok = root(n->src[q]) != root(t);
                    }
                }
                if (ok) {
                    stores[m] = t;
                    segs[m].set_rows = t;
                }
            }
            ggml_cuda_mmvq_kq_group(*cuda_ctx, y, segs, nseg, rms_norm);
            for (int q = 0; q < nseg; ++q) {
                if (stores[q]) {
                    s_precomputed[stores[q]] = 0;
                }
            }
            return j_end - i_first;
        }
        return -1;
    };
    if (node->op == GGML_OP_MUL_MAT && node->src[2] == nullptr && ggml_cuda_mmvq_kq_group_seg_ok(node->src[0], node->src[1])) {
        const int r = try_kq_group(i, i, nullptr);
        if (r >= 0) {
            return r;
        }
    }
    // Group 2..4 consecutive tile-repacked Q4_K matmuls sharing the same activation (e.g. attention Q/K/V/gate, or unfused
    // FFN gate/up at 3..32 rows) to run one column-scale conversion (and one grouped GEMV launch at 1..2 rows).
    // Skip GLU pairs at 1..2 rows so fused SwiGLU/GeGLU wins.
    if (node->op == GGML_OP_MUL_MAT && node->src[2] == nullptr && (node->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 &&
            ggml_cuda_mmb_q4k_tile_packed(node->src[0]) &&
            node->src[1]->type == GGML_TYPE_F32 && ggml_is_contiguous(node->src[1]) &&
            ggml_nrows(node->src[1]) >= 1 && ggml_nrows(node->src[1]) <= 32 &&
            node->type == GGML_TYPE_F32 && ggml_is_contiguous(node) &&
            ggml_get_op_params_i32(node, 1) != GGML_HINT_EXACT_BATCH) {
        const ggml_tensor * y = node->src[1];
        const int64_t nrows = ggml_nrows(y);
        const ggml_tensor * src0s[4] = { node->src[0] };
        ggml_tensor * dsts[4] = { node };
        int out_nodes[4] = { i };
        int nseg = 1;
        int j_end = i;
        for (int j = i + 1; j < cgraph->n_nodes && nseg < 4; ++j) {
            ggml_tensor * t = cgraph->nodes[j];
            if (ggml_cuda_is_view_or_noop(t)) {
                continue;
            }
            if (t->op != GGML_OP_MUL_MAT || t->src[2] != nullptr || t->src[1] != y ||
                    (t->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
                    !ggml_cuda_mmb_q4k_tile_packed(t->src[0]) || t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) ||
                    ggml_get_op_params_i32(t, 1) == GGML_HINT_EXACT_BATCH) {
                break;
            }
            src0s[nseg] = t->src[0];
            dsts[nseg]  = t;
            out_nodes[nseg++] = j;
            j_end = j;
        }
        int j_next = j_end + 1;
        while (j_next < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j_next])) {
            j_next++;
        }
        if (nrows <= 2 && j_next < cgraph->n_nodes && cgraph->nodes[j_next]->op == GGML_OP_GLU) {
            for (int m = 0; m < nseg; ++m) {
                if (cgraph->nodes[j_next]->src[0] == dsts[m] || cgraph->nodes[j_next]->src[1] == dsts[m]) {
                    nseg = 0;
                    break;
                }
            }
        }
        if (nseg >= 2 && ggml_cuda_check_fusion_memory_ranges(cgraph, i, j_end - i + 1, out_nodes, nseg)) {
            ggml_cuda_mmb_q4k_tile_mul_mat_group(*cuda_ctx, y, src0s, dsts, nseg);
            return j_end - i;
        }
    }
    if (node->op == GGML_OP_RMS_NORM && i + 2 < cgraph->n_nodes && cgraph->nodes[i + 1]->op == GGML_OP_MUL &&
            ggml_node_has_n_uses(cgraph, i, 1)) {
        const ggml_tensor * mul = cgraph->nodes[i + 1];
        int j = i + 2;
        while (j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
            j++;
        }
        if (j < cgraph->n_nodes && cgraph->nodes[j]->op == GGML_OP_MUL_MAT && cgraph->nodes[j]->src[1] == mul &&
                cgraph->nodes[j]->src[2] == nullptr && ggml_cuda_mmvq_kq_group_seg_ok(cgraph->nodes[j]->src[0], mul) &&
                ggml_cuda_mmvq_kq_group_rms_norm_ok(node, mul, mul)) {
            const int r = try_kq_group(j, i, node);
            if (r >= 0) {
                return r;
            }
        }
    }

    // RDNA3.5 decode: consecutive single-column MUL_MATs that read the same activation vector (plain Q8_0/F32
    // matvecs, or a [mul_mat, mul_mat, glu] gate/up pair) are launched as one grouped kernel. The segments are
    // mutually independent, so the launch position of the first one is valid for all of them.
    if (node->op == GGML_OP_MUL_MAT && node->src[2] == nullptr && ggml_cuda_mmv_group_seg_ok(node->src[0], node->src[1])) {
        const ggml_tensor * y = node->src[1];
        ggml_cuda_mmv_group_seg segs[GGML_CUDA_MMV_GROUP_MAX];
        int out_nodes[GGML_CUDA_MMV_GROUP_MAX];
        int nseg  = 0;
        int j     = i;
        int j_end = i; // index of the last node that belongs to the group
        while (j < cgraph->n_nodes && nseg < GGML_CUDA_MMV_GROUP_MAX) {
            ggml_tensor * n = cgraph->nodes[j];
            if (j > i && ggml_cuda_is_view_or_noop(n)) {
                j++;
                continue;
            }
            const bool is_mmv = n->op == GGML_OP_MUL_MAT && n->src[2] == nullptr && n->src[1] == y &&
                (n->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 && n->type == GGML_TYPE_F32 && ggml_is_contiguous(n) &&
                ggml_cuda_mmv_group_seg_ok(n->src[0], y);
            if (!is_mmv) {
                break;
            }
            // gate/up pair followed by the GLU that combines them
            if (j + 2 < cgraph->n_nodes && cgraph->nodes[j + 1]->op == GGML_OP_MUL_MAT && cgraph->nodes[j + 2]->op == GGML_OP_GLU) {
                ggml_tensor * n2  = cgraph->nodes[j + 1];
                ggml_tensor * glu = cgraph->nodes[j + 2];
                ggml_tensor * gate_n = nullptr;
                ggml_tensor * up_n   = nullptr;
                if (glu->src[0] == n && glu->src[1] == n2) {
                    gate_n = n;
                    up_n   = n2;
                } else if (glu->src[0] == n2 && glu->src[1] == n) {
                    gate_n = n2;
                    up_n   = n;
                }
                if (gate_n && n2->src[2] == nullptr && n2->src[1] == y && (n2->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 &&
                        up_n->src[0]->type == GGML_TYPE_Q8_0 && gate_n->src[0]->type == GGML_TYPE_Q8_0 &&
                        ggml_are_same_shape(up_n->src[0], gate_n->src[0]) && ggml_cuda_mmv_group_seg_ok(n2->src[0], y) &&
                        glu->type == GGML_TYPE_F32 && ggml_is_contiguous(glu) && ggml_nelements(glu) == up_n->src[0]->ne[1] &&
                        ggml_cuda_should_fuse_mul_mat(up_n, gate_n, glu) &&
                        ggml_can_fuse_subgraph(cgraph, j, { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU }, { j + 2 })) {
                    segs[nseg].w         = up_n->src[0];
                    segs[nseg].gate      = gate_n->src[0];
                    segs[nseg].dst       = glu;
                    segs[nseg].glu_op    = ggml_get_glu_op(glu);
                    segs[nseg].glu_limit = ggml_get_op_params_f32(glu, 3);
                    out_nodes[nseg++] = j + 2;
                    j_end = j + 2;
                    j += 3;
                    continue;
                }
            }
            segs[nseg].w   = n->src[0];
            segs[nseg].dst = n;
            out_nodes[nseg++] = j;
            j_end = j;
            j++;
        }
        if (nseg >= 2 && ggml_cuda_check_fusion_memory_ranges(cgraph, i, j_end - i + 1, out_nodes, nseg)) {
            ggml_cuda_mmv_group(*cuda_ctx, y, segs, nseg);
            return j_end - i;
        }
    }

    // qwen4exp chunked Gated DeltaNet prefill: q/k L2 norms folded into the chunk kernels (ggml_cuda_gdn_qk_norm_match)
    if (node->op == GGML_OP_RMS_NORM && GGML_CUDA_CC_IS_RDNA3_5(ggml_cuda_info().devices[cuda_ctx->device].cc)) {
        int ig; const ggml_tensor * q_raw; const ggml_tensor * k_raw; float eps, mul;
        const int last = ggml_cuda_gdn_qk_norm_match(cgraph, i, ig, q_raw, k_raw, eps, mul);
        if (last > 0) {
            ggml_cuda_gdn_set_qk_norm(cgraph->nodes[ig], q_raw, k_raw, eps, mul);
            return last - i;
        }
    }

    if (node->op == GGML_OP_L2_NORM && i + 2 < cgraph->n_nodes &&
        GGML_CUDA_CC_IS_AMD(ggml_cuda_info().devices[cuda_ctx->device].cc)) {
        ggml_tensor * k_view = cgraph->nodes[i + 1];
        ggml_tensor * k_norm = cgraph->nodes[i + 2];
        const ggml_tensor * q_view = node->src[0];
        const int out_nodes[] = { i, i + 2 };
        const bool graph_ok = k_view->op == GGML_OP_VIEW && k_norm->op == GGML_OP_L2_NORM &&
            k_norm->src[0] == k_view && (k_view->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 &&
            (k_norm->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 && ggml_node_get_use_count(cgraph, i + 1) == 1 &&
            (k_view->flags & GGML_TENSOR_FLAG_OUTPUT) == 0;
        const bool shape_ok = q_view && q_view->op == GGML_OP_VIEW && q_view->view_src &&
            q_view->view_src == k_view->view_src && node->ne[0] == 128 && ggml_are_same_shape(node, k_norm) &&
            ggml_are_same_shape(q_view, k_view) && q_view->type == GGML_TYPE_F32 && k_view->type == GGML_TYPE_F32 &&
            node->type == GGML_TYPE_F32 && k_norm->type == GGML_TYPE_F32;
        const bool layout_ok = shape_ok && ggml_is_contiguous_rows(q_view) && ggml_is_contiguous_rows(k_view) &&
            ggml_is_contiguous(node) && ggml_is_contiguous(k_norm) &&
            q_view->nb[1] == k_view->nb[1] && q_view->nb[2] == k_view->nb[2] && q_view->nb[3] == k_view->nb[3] &&
            k_view->view_offs == q_view->view_offs + ggml_row_size(q_view->type, q_view->ne[0])*q_view->ne[1] &&
            q_view->nb[2] > ggml_row_size(q_view->type, q_view->ne[0])*q_view->ne[1] && q_view->ne[2] <= UINT16_MAX/2;

        if (graph_ok && layout_ok && ggml_cuda_check_fusion_memory_ranges(cgraph, i, 3, out_nodes, 2)) {
            ggml_cuda_op_l2_norm_dual_s128(*cuda_ctx, node, k_norm);
            return 2;
        }
    }

    // Qwen3.5 Gated DeltaNet decode step: conv + norms + gate + recurrence + state writes + gated rms norm
    if (node->op == GGML_OP_CONCAT && GGML_CUDA_CC_IS_AMD(ggml_cuda_info().devices[cuda_ctx->device].cc)) {
        ggml_cuda_gdn_decode_args args;
        const int nodes_to_skip = ggml_cuda_try_gdn_decode_fusion(cgraph, i, args);
        if (nodes_to_skip > 0) {
            // qwen4exp: the gated norm output only feeds sigmoid(z) * . -> ssm_out matvec. Apply the norm and the
            // gate in the prologue of the fused-quantize matvec instead of two more kernels.
            {
                const int norm_idx = i + nodes_to_skip; // MUL(rms_norm, w): the last node of the chain
                ggml_tensor * norm_out = cgraph->nodes[norm_idx];
                int j = norm_idx + 1;
                auto next_compute = [&](int & k) -> ggml_tensor * {
                    while (k < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[k])) {
                        k++;
                    }
                    return k < cgraph->n_nodes ? cgraph->nodes[k] : nullptr;
                };
                ggml_tensor * sig = next_compute(j);
                const int sig_idx = j;
                j++;
                ggml_tensor * mul = next_compute(j);
                const int mul_idx = j;
                j++;
                ggml_tensor * mm  = next_compute(j);
                const int mm_idx  = j;
                // The folded gate path (rms_norm<128> + sigmoid + mul in the ssm_out matvec prologue) is only
                // validated for the L2_NORM spelling. For the qwen4exp RMS_NORM+SCALE representation keep the
                // plain fused kernel, which applies the gated norm itself: the chain fusion is the win and this
                // avoids feeding the gate matvec tensors from a chain shape it was not exercised with.
                if (!args.qk_rms_scale && args.n_tokens == 1 &&
                        sig && mul && mm && sig->op == GGML_OP_UNARY && ggml_get_unary_op(sig) == GGML_UNARY_OP_SIGMOID &&
                        mul->op == GGML_OP_MUL && mm->op == GGML_OP_MUL_MAT && mm->src[2] == nullptr &&
                        (mm->src[1] == mul || (ggml_cuda_is_view_or_noop(mm->src[1]) && mm->src[1]->view_src == mul &&
                            ggml_is_contiguous(mm->src[1]) && ggml_nelements(mm->src[1]) == ggml_nelements(mul))) &&
                        ((mul->src[0] == sig && mul->src[1] == norm_out) || (mul->src[0] == norm_out && mul->src[1] == sig)) &&
                        sig->type == GGML_TYPE_F32 && mul->type == GGML_TYPE_F32 && ggml_is_contiguous(mul) &&
                        ggml_are_same_shape(sig, norm_out) && ggml_are_same_shape(mul, norm_out) &&
                        ggml_nelements(norm_out) == args.S * args.H_v && args.S == 128 &&
                        ggml_node_get_use_count(cgraph, norm_idx) == 1 && ggml_node_get_use_count(cgraph, sig_idx) == 1 &&
                        ggml_node_get_use_count(cgraph, mul_idx) == 1 &&
                        (norm_out->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && (sig->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                        (mul->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                        ggml_cuda_mul_mat_vec_q_fq_gdn_gate_ok(*cuda_ctx, mm, sig->src[0])) {
                    ggml_cuda_pool_alloc<float> attn(cuda_ctx->pool(), args.S * args.H_v);
                    ggml_cuda_op_gdn_decode_fused_prenorm(*cuda_ctx, args, attn.get());
                    ggml_cuda_mul_mat_vec_q_fq_gdn_gate(*cuda_ctx, mm, attn.get(), sig->src[0], args.norm_w_tensor, args.eps_rms);
                    return mm_idx - i;
                }
                // otherwise the norm kernel of the fused step also applies the sigmoid(z) gate (one launch less)
                if (sig && mul &&
                        sig->op == GGML_OP_UNARY && ggml_get_unary_op(sig) == GGML_UNARY_OP_SIGMOID && mul->op == GGML_OP_MUL &&
                        ((mul->src[0] == sig && mul->src[1] == norm_out) || (mul->src[1] == sig && mul->src[0] == norm_out)) &&
                        sig->type == GGML_TYPE_F32 && mul->type == GGML_TYPE_F32 && ggml_is_contiguous(mul) &&
                        sig->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous(sig->src[0]) &&
                        ggml_nelements(sig->src[0]) == ggml_nelements(norm_out) &&
                        ggml_are_same_shape(sig, norm_out) && ggml_are_same_shape(mul, norm_out) &&
                        ggml_nelements(norm_out) == args.S * args.H_v * args.n_tokens && args.S == 128 &&
                        ggml_node_get_use_count(cgraph, norm_idx) == 1 && ggml_node_get_use_count(cgraph, sig_idx) == 1 &&
                        (norm_out->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && (sig->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
                    // z and the gated output are read/written element for element by the same thread: in-place is fine
                    ggml_cuda_op_gdn_decode_fused_gated(*cuda_ctx, args, (const float *) sig->src[0]->data, (float *) mul->data);
                    return mul_idx - i;
                }
            }
            ggml_cuda_op_gdn_decode_fused(*cuda_ctx, args);
            return nodes_to_skip;
        }
    }

    // gated_delta_net -> cpy: scatter recurrent-state snapshots into the cache
    if (node->op == GGML_OP_GATED_DELTA_NET) {
        ggml_cuda_gated_delta_net_fused_cache fused_state_cpy;
        const int nodes_to_skip = ggml_cuda_try_gdn_cache_fusion(cgraph, i, fused_state_cpy);
        if (nodes_to_skip > 0) {
            bool uses_ok = true;
            for (int j = i; uses_ok && j <= i + nodes_to_skip; ++j) {
                if (j == i + nodes_to_skip) {
                    continue;
                }
                const ggml_tensor * candidate = cgraph->nodes[j];
                int internal_uses = 0;
                for (int k = i; k <= i + nodes_to_skip; ++k) {
                    for (int src = 0; src < GGML_MAX_SRC; ++src) {
                        internal_uses += cgraph->nodes[k]->src[src] == candidate;
                    }
                }
                // The attention-score view is the one expected consumer after the snapshot copy.
                const int allowed_external = j == i ? 1 : 0;
                uses_ok = internal_uses + allowed_external == ggml_node_get_use_count(cgraph, j);
            }
            if (!uses_ok) {
                return 0;
            }
#ifdef GGML_CUDA_DEBUG
            GGML_LOG_INFO("%s: fused gated_delta_net snapshot copies for %s (skipped %d nodes)\n",
                          __func__, node->name, nodes_to_skip);
#endif
            ggml_cuda_op_gated_delta_net_fused_cache(*cuda_ctx, node, fused_state_cpy);
            return nodes_to_skip;
        }
    }

    // ssm_scan -> cpy: scatter recurrent-state snapshots into the cache
    if (node->op == GGML_OP_SSM_SCAN) {
        ggml_cuda_ssm_scan_fused_cache fused_state_cpy;
        const int nodes_to_skip = ggml_cuda_try_ssm_scan_cache_fusion(cgraph, i, fused_state_cpy);
        if (nodes_to_skip > 0) {
#ifdef GGML_CUDA_DEBUG
            GGML_LOG_INFO("%s: fused ssm_scan snapshot copies for %s (skipped %d nodes)\n",
                          __func__, node->name, nodes_to_skip);
#endif
            ggml_cuda_op_ssm_scan_fused_cache(*cuda_ctx, node, fused_state_cpy);
            return nodes_to_skip;
        }
    }

    if (node->op == GGML_OP_GLU && i + 1 < cgraph->n_nodes && ggml_get_glu_op(node) == GGML_GLU_OP_SWIGLU && node->src[1] &&
            !ggml_cuda_mmb_is_bf16_only(*cuda_ctx, node) && !ggml_cuda_mmb_claims(*cuda_ctx, cgraph->nodes[i + 1])) {
        ggml_tensor * next = cgraph->nodes[i + 1];
        const bool has_ids = next->op == GGML_OP_MUL_MAT_ID;
        if (has_ids || next->op == GGML_OP_MUL_MAT) {
            const ggml_tensor * weights = next->src[0];
            const ggml_tensor * ids = has_ids ? next->src[2] : nullptr;
            const ggml_tensor * gate = node->src[0];
            const ggml_tensor * up = node->src[1];
            const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
            const int64_t mmq_cols = has_ids ? node->ne[2] : node->ne[1];
            const int64_t n_experts = has_ids ? weights->ne[2] : 0;
            const bool bad_padding_clear = ggml_backend_buffer_get_usage(weights->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
                ggml_nbytes(weights) != ggml_backend_buffer_get_alloc_size(weights->buffer, weights) && weights->view_src;

            const bool target_qwen36 = node->ne[0] == 512 && next->ne[0] == 2048 &&
                (!has_ids || (gate->ne[1] == 8 && weights->ne[2] == 256));
            const bool target_qwen4exp = node->ne[0] == 640 && next->ne[0] == 2560 &&
                (!has_ids || (gate->ne[1] == 10 && weights->ne[2] == 512));
            const bool target_shape = target_qwen36 || target_qwen4exp;
            const bool weight_type_ok = weights->type == GGML_TYPE_Q8_0 ||
                (target_qwen4exp && weights->type == GGML_TYPE_IQ4_NL);
            const bool shape_ok = target_shape && next->src[1] == node && gate->type == GGML_TYPE_F32 && up->type == GGML_TYPE_F32 &&
                node->type == GGML_TYPE_F32 && next->type == GGML_TYPE_F32 && weight_type_ok &&
                ggml_are_same_shape(gate, up) && ggml_are_same_shape(gate, node) && gate->nb[0] == sizeof(float) && up->nb[0] == sizeof(float) &&
                gate->ne[3] == 1 && (has_ids ? gate->ne[1] == ids->ne[0] && gate->ne[2] == ids->ne[1] : gate->ne[2] == 1);
            const bool use_mmq = shape_ok && !bad_padding_clear && GGML_CUDA_CC_IS_RDNA3_5(cc) &&
                ggml_cuda_should_use_mmq(weights->type, cc, mmq_cols, n_experts);

            if (use_mmq && ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_GLU, next->op }, { i + 1 })) {
                ggml_cuda_mul_mat_q_swiglu(*cuda_ctx, weights, ids, next, node);
                return 1;
            }
        }
    }

#ifdef GGML_USE_EXL3
    // swiglu -> EXL3_MUL_MAT_ID (MoE down projection): the op's input rotation computes the SwiGLU
    if (node->op == GGML_OP_GLU && i + 1 < cgraph->n_nodes && cgraph->nodes[i + 1]->op == GGML_OP_EXL3_MUL_MAT_ID &&
        ggml_cuda_exl3_mul_mat_id_swiglu_fusable(cuda_ctx->device, node, cgraph->nodes[i + 1]) &&
        ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_GLU, GGML_OP_EXL3_MUL_MAT_ID }, { i + 1 })) {
        ggml_cuda_op_exl3_mul_mat_id_swiglu(*cuda_ctx, cgraph->nodes[i + 1], node);
        return 1;
    }
#endif

    if (node->op == GGML_OP_GLU && ggml_get_glu_op(node) == GGML_GLU_OP_SWIGLU && node->type == GGML_TYPE_F32 &&
        ggml_is_contiguous(node) && !ggml_cuda_mmb_is_bf16_only(*cuda_ctx, node)) {
        uint16_t * dst16 = ggml_cuda_bf16_for_mmb_reader(*cuda_ctx, cgraph, i, node);
        if (dst16) {
            ggml_cuda_op_swiglu(*cuda_ctx, node, dst16);
            return GGML_CUDA_FUSED_SELF;
        }
    }

    //topk-moe
    if (cgraph->nodes[i]->op == GGML_OP_UNARY || cgraph->nodes[i]->op == GGML_OP_SOFT_MAX ||
            cgraph->nodes[i]->op == GGML_OP_ARGSORT) {
        ggml_cuda_topk_moe_match m;
        if (ggml_cuda_match_topk_moe(cgraph, i, m) &&
                ggml_cuda_try_topk_moe(*cuda_ctx, cgraph, i, m.n_ops, m.out_nodes, m.logits, m.weights, m.ids, m.clamp,
                                       m.scale, m.bias, m.args)) {
            return m.n_ops - 1;
        }
    }

    //RoPE + view + set-rows
    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, {})) {
        ggml_tensor * rope     = cgraph->nodes[i];
        ggml_tensor * set_rows = cgraph->nodes[i + 2];

        ggml_cuda_op_rope_fused(*cuda_ctx, rope, set_rows);
        return 2;
    }

    // Snake activation: y = x + sin(a*x)^2 * inv_b
    // Naive 5-op decomposition emitted by frontends: mul -> sin -> sqr -> mul -> add
    if (ggml_can_fuse_subgraph(cgraph, i,
            { GGML_OP_MUL, GGML_OP_SIN, GGML_OP_SQR, GGML_OP_MUL, GGML_OP_ADD },
            { i + 4 })) {
        const ggml_tensor * mul0 = cgraph->nodes[i];
        const ggml_tensor * sqr  = cgraph->nodes[i + 2];
        const ggml_tensor * mul1 = cgraph->nodes[i + 3];
        ggml_tensor *       add  = cgraph->nodes[i + 4];

        // x carries the full activation shape, a is the broadcast operand
        const ggml_tensor * x = ggml_are_same_shape(mul0, mul0->src[0]) ? mul0->src[0] : mul0->src[1];
        const ggml_tensor * a = (x == mul0->src[0]) ? mul0->src[1] : mul0->src[0];

        // mul1 reads sqr and inv_b in either operand order
        const ggml_tensor * inv_b = (mul1->src[0] == sqr) ? mul1->src[1] : mul1->src[0];

        // closure check: the trailing add must read the same x as the leading mul
        const ggml_tensor * x_in_add = (add->src[0] == mul1) ? add->src[1] : add->src[0];

        // Kernel iterates over total = T * C, so x and add must be 2D and
        // a / inv_b must collapse to [1, C, 1, 1]. Higher dims are not handled.
        const bool dim_ok   = (x->ne[2]   == 1 && x->ne[3]   == 1) &&
                              (add->ne[2] == 1 && add->ne[3] == 1) &&
                              (a->ne[2]   == 1 && a->ne[3]   == 1);
        const bool shape_ok = ggml_are_same_shape(a, inv_b) && a->ne[0] == 1 && a->ne[1] == x->ne[1];

        // x is in the supported whitelist and every chain intermediate shares
        // x's type. launch_snake reads a and inv_b as const float *, so they
        // stay F32.
        const ggml_tensor * sin1 = cgraph->nodes[i + 1];
        const bool types_ok = (x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_F16 || x->type == GGML_TYPE_BF16) &&
                              (a->type    == GGML_TYPE_F32) && (inv_b->type == GGML_TYPE_F32) &&
                              (mul0->type == x->type) && (sin1->type  == x->type) &&
                              (sqr->type  == x->type) && (mul1->type  == x->type) &&
                              (add->type  == x->type);

        // kernel reads x[idx] and a[c] / inv_b[c] linearly, so every operand is contiguous
        const bool contig_ok = ggml_is_contiguous(x) && ggml_is_contiguous(add) &&
                               ggml_is_contiguous(a) && ggml_is_contiguous(inv_b);

        if (types_ok && shape_ok && dim_ok && contig_ok && x_in_add == x) {
            ggml_cuda_op_snake_fused(*cuda_ctx, x, a, inv_b, add);
            return 4;
        }
    }

    // Shared expert gate for one token: mul_mat(w [n_embd, 1], y) -> sigmoid -> mul -> add [-> add]
    // (Qwen3.5 adds the residual in a second add, qwen4exp folds the result into the hyper-connection instead)
    if (node->op == GGML_OP_MUL_MAT && i + 3 < cgraph->n_nodes && node->type == GGML_TYPE_F32 &&
        node->src[0]->type == GGML_TYPE_F32 && node->src[1]->type == GGML_TYPE_F32 &&
        node->src[0]->ne[0] % 2 == 0 && ggml_nelements(node->src[0]) == node->src[0]->ne[0] &&
        ggml_nelements(node->src[1]) == node->src[0]->ne[0] &&
        ggml_is_contiguous(node->src[0]) && ggml_is_contiguous(node->src[1]) && ggml_nelements(node) == 1 &&
        cgraph->nodes[i + 1]->op == GGML_OP_UNARY && ggml_get_unary_op(cgraph->nodes[i + 1]) == GGML_UNARY_OP_SIGMOID &&
        cgraph->nodes[i + 1]->src[0] == node && cgraph->nodes[i + 2]->op == GGML_OP_MUL && cgraph->nodes[i + 3]->op == GGML_OP_ADD &&
        GGML_CUDA_CC_IS_AMD(ggml_cuda_info().devices[cuda_ctx->device].cc)) {
        // the fused kernel replays mul_mat_vec_f<float, float, 1, 256>: only valid where mmvf would pick that block size
        const int64_t ncols = node->src[0]->ne[0];
        const int     warp_size = ggml_cuda_info().devices[cuda_ctx->device].warp_size;
        int64_t block_size_best = warp_size;
        int64_t niter_best      = (ncols + 2*warp_size - 1) / (2*warp_size);
        for (int64_t block_size = 2*warp_size; block_size <= 256; block_size += warp_size) {
            const int64_t niter = (ncols + 2*block_size - 1) / (2*block_size);
            if (niter < niter_best) {
                niter_best      = niter;
                block_size_best = block_size;
            }
        }

        const bool two_adds = i + 4 < cgraph->n_nodes && cgraph->nodes[i + 4]->op == GGML_OP_ADD &&
            cgraph->nodes[i + 4]->src[0] == cgraph->nodes[i + 3];
        const bool subgraph_ok = block_size_best == 256 && warp_size == 32 && (two_adds ?
            ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD, GGML_OP_ADD }, { i + 4 }) :
            ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD }, { i + 3 }));

        if (subgraph_ok) {
            const ggml_tensor * sigmoid = cgraph->nodes[i + 1];
            ggml_tensor * mul  = cgraph->nodes[i + 2];
            ggml_tensor * add0 = cgraph->nodes[i + 3];
            ggml_tensor * add1 = two_adds ? cgraph->nodes[i + 4] : nullptr;
            ggml_tensor * out  = two_adds ? add1 : add0;
            const ggml_tensor * gate = mul->src[0] == sigmoid ? mul->src[0] : mul->src[1];
            const ggml_tensor * src  = gate == mul->src[0] ? mul->src[1] : mul->src[0];
            const ggml_tensor * other = add0->src[0] == mul ? add0->src[1] : add0->src[0];
            const ggml_tensor * residual = two_adds ? (add1->src[0] == add0 ? add1->src[1] : add1->src[0]) : nullptr;
            const uintptr_t dst_begin = (uintptr_t) out->data;
            const uintptr_t dst_end = dst_begin + ggml_backend_buft_get_alloc_size(out->buffer->buft, out);
            const auto safe_output_alias = [&](const ggml_tensor * input) {
                const uintptr_t begin = (uintptr_t) input->data;
                const uintptr_t end = begin + ggml_backend_buft_get_alloc_size(input->buffer->buft, input);
                return !(begin < dst_end && dst_begin < end) || (input->data == out->data && ggml_are_same_layout(input, out));
            };
            const bool residual_ok = !two_adds || (residual != mul && residual != add0 && residual->type == GGML_TYPE_F32 &&
                ggml_are_same_shape(mul, residual) && ggml_is_contiguous(residual) && safe_output_alias(residual));
            if (gate == sigmoid && ggml_nelements(sigmoid) == 1 && (add0->src[0] == mul || add0->src[1] == mul) &&
                other != mul && residual_ok &&
                mul->type == GGML_TYPE_F32 && src->type == GGML_TYPE_F32 && other->type == GGML_TYPE_F32 &&
                mul->ne[0] == ncols && ggml_nelements(mul) == ncols && ggml_are_same_shape(mul, src) && ggml_are_same_shape(mul, other) &&
                ggml_are_same_shape(mul, out) &&
                ggml_is_contiguous(src) && ggml_is_contiguous(other) && ggml_is_contiguous(out) &&
                safe_output_alias(src) && safe_output_alias(other) && safe_output_alias(node->src[1])) {
                ggml_cuda_op_shared_gate_mul_add(*cuda_ctx, node, src, other, residual, out);
                return two_adds ? 4 : 3;
            }
        }
    }

    if (node->op == GGML_OP_MUL && node->ne[0] == 2048 && i + 2 < cgraph->n_nodes &&
        ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_MUL, GGML_OP_ADD, GGML_OP_ADD }, { i + 2 })) {
        ggml_tensor * add0 = cgraph->nodes[i + 1];
        ggml_tensor * add1 = cgraph->nodes[i + 2];
        const ggml_tensor * src = ggml_are_same_shape(node, node->src[0]) ? node->src[0] : node->src[1];
        const ggml_tensor * gate = src == node->src[0] ? node->src[1] : node->src[0];
        const ggml_tensor * other = add0->src[0];
        const ggml_tensor * residual = add1->src[1];
        const uintptr_t gate_begin = (uintptr_t) gate->data;
        const uintptr_t gate_end = gate_begin + ggml_backend_buft_get_alloc_size(gate->buffer->buft, gate);
        const uintptr_t dst_begin = (uintptr_t) add1->data;
        const uintptr_t dst_end = dst_begin + ggml_backend_buft_get_alloc_size(add1->buffer->buft, add1);
        const bool gate_overlap = gate_begin < dst_end && dst_begin < gate_end;
        const auto safe_output_alias = [&](const ggml_tensor * input) {
            const uintptr_t begin = (uintptr_t) input->data;
            const uintptr_t end = begin + ggml_backend_buft_get_alloc_size(input->buffer->buft, input);
            return !(begin < dst_end && dst_begin < end) || (input->data == add1->data && ggml_are_same_layout(input, add1));
        };

        if (add0->src[1] == node && add1->src[0] == add0 && other != node && residual != node && residual != add0 &&
            node->type == GGML_TYPE_F32 &&
            src->type == GGML_TYPE_F32 && gate->type == GGML_TYPE_F32 && other->type == GGML_TYPE_F32 && residual->type == GGML_TYPE_F32 &&
            ggml_are_same_shape(node, src) && ggml_are_same_shape(node, other) && ggml_are_same_shape(node, residual) &&
            gate->ne[0] == 1 && gate->ne[1] == node->ne[1] && gate->ne[2] == node->ne[2] && gate->ne[3] == node->ne[3] &&
            ggml_is_contiguous(src) && ggml_is_contiguous(gate) && ggml_is_contiguous(other) &&
            ggml_is_contiguous(residual) && ggml_is_contiguous(add1) && !gate_overlap &&
            safe_output_alias(src) && safe_output_alias(other) && safe_output_alias(residual) &&
            ggml_nelements(add1) <= int64_t(INT_MAX) * 256) {
            ggml_cuda_op_shared_mul_add(*cuda_ctx, node, other, residual, add1);
            return 2;
        }
    }

    // qwen4exp IQ4_NL routed down projection followed by the 10-expert weighted sum. Compute all selected
    // experts for one output row in a wave and apply their routing weights immediately, avoiding the
    // [n_embd, n_used] intermediate and its separate reduction launch.
    if (node->op == GGML_OP_MUL_MAT_ID && i + 20 < cgraph->n_nodes && cgraph->nodes[i + 1]->op == GGML_OP_MUL &&
            !ggml_cuda_mmb_claims(*cuda_ctx, node)) {
        constexpr int n_used = 10;
        constexpr int n_ops  = 2 + n_used + (n_used - 1);
        ggml_tensor * mul = cgraph->nodes[i + 1];
        const ggml_tensor * experts = ggml_are_same_shape(mul, mul->src[0]) ? mul->src[0] : mul->src[1];
        const ggml_tensor * weights = experts == mul->src[0] ? mul->src[1] : mul->src[0];
        const int output_idx = i + n_ops - 1;
        ggml_tensor * output = cgraph->nodes[output_idx];
        bool valid = experts == node && node->ne[1] == n_used &&
            ggml_cuda_mul_mat_id_weighted_rdna3_5_ok(experts, weights, output);

        for (int j = 0; valid && j < n_used; ++j) {
            const ggml_tensor * view = cgraph->nodes[i + 2 + j];
            valid = view->op == GGML_OP_VIEW && view->src[0] == mul &&
                view->ne[0] == mul->ne[0] && view->ne[1] == mul->ne[2] && view->ne[2] == 1 && view->ne[3] == 1 &&
                view->nb[0] == sizeof(float) && view->nb[1] == mul->nb[2] && view->view_offs == size_t(j) * mul->nb[1];
        }
        const int add_start = i + 2 + n_used;
        if (valid) {
            const ggml_tensor * first = cgraph->nodes[add_start];
            valid = first->op == GGML_OP_ADD && first->src[0] == cgraph->nodes[i + 2] && first->src[1] == cgraph->nodes[i + 3];
        }
        for (int j = 2; valid && j < n_used; ++j) {
            const ggml_tensor * add = cgraph->nodes[add_start + j - 1];
            valid = add->op == GGML_OP_ADD && add->src[0] == cgraph->nodes[add_start + j - 2] && add->src[1] == cgraph->nodes[i + 2 + j];
        }
        if (valid) {
            std::vector<ggml_op> ops = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL };
            ops.insert(ops.end(), n_used, GGML_OP_VIEW);
            ops.insert(ops.end(), n_used - 1, GGML_OP_ADD);
            const int out_nodes[] = { output_idx };
            if (ggml_can_fuse_subgraph(cgraph, i, n_ops, ops.data(), out_nodes, 1) &&
                    ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_ops, out_nodes, 1)) {
                ggml_cuda_mul_mat_id_weighted_rdna3_5(*cuda_ctx, experts, weights, output);
                return n_ops - 1;
            }
        }
    }

    if (node->op == GGML_OP_MUL && node->type == GGML_TYPE_F32 && node->ne[0] % 4 == 0 &&
        node->ne[3] == 1 && node->ne[1] >= 2 && node->ne[1] <= 16) {
        const int n_expert_used = node->ne[1];
        const int n_ops = 2 * n_expert_used;
        if (i + n_ops <= cgraph->n_nodes) {
            std::vector<ggml_op> ops = { GGML_OP_MUL };
            ops.insert(ops.end(), n_expert_used, GGML_OP_VIEW);
            ops.insert(ops.end(), n_expert_used - 1, GGML_OP_ADD);
            const int output_idx = i + n_ops - 1;

            if (ggml_can_fuse_subgraph(cgraph, i, n_ops, ops.data(), &output_idx, 1)) {
                const ggml_tensor * experts = ggml_are_same_shape(node, node->src[0]) ? node->src[0] : node->src[1];
                const ggml_tensor * weights = experts == node->src[0] ? node->src[1] : node->src[0];
                ggml_tensor * output = cgraph->nodes[output_idx];
                bool valid = experts->op == GGML_OP_MUL_MAT_ID && experts->type == GGML_TYPE_F32 && weights->type == GGML_TYPE_F32 &&
                    experts->ne[0] == node->ne[0] && experts->ne[1] == n_expert_used && experts->ne[2] == node->ne[2] &&
                    experts->ne[3] == 1 && weights->ne[0] == 1 && weights->ne[1] == n_expert_used &&
                    weights->ne[2] == node->ne[2] && weights->ne[3] == 1 &&
                    ggml_is_contiguous(experts) && ggml_is_contiguous(weights) && ggml_is_contiguous(output) &&
                    output->type == GGML_TYPE_F32 && output->ne[0] == node->ne[0] && output->ne[1] == node->ne[2] &&
                    output->ne[2] == 1 && output->ne[3] == 1 && ggml_nelements(output) <= UINT32_MAX;

                for (int j = 0; valid && j < n_expert_used; ++j) {
                    const ggml_tensor * view = cgraph->nodes[i + 1 + j];
                    valid = view->src[0] == node && view->ne[0] == node->ne[0] && view->ne[1] == node->ne[2] &&
                        view->ne[2] == 1 && view->ne[3] == 1 && view->nb[0] == sizeof(float) &&
                        view->nb[1] == node->nb[2] && view->view_offs == size_t(j) * node->nb[1];
                }

                const int add_start = i + 1 + n_expert_used;
                if (valid) {
                    const ggml_tensor * first = cgraph->nodes[add_start];
                    valid = first->src[0] == cgraph->nodes[i + 1] && first->src[1] == cgraph->nodes[i + 2];
                }
                for (int j = 2; valid && j < n_expert_used; ++j) {
                    const ggml_tensor * add = cgraph->nodes[add_start + j - 1];
                    valid = add->src[0] == cgraph->nodes[add_start + j - 2] && add->src[1] == cgraph->nodes[i + 1 + j];
                }

                if (valid) {
                    ggml_cuda_op_weighted_expert_sum(*cuda_ctx, node, output, n_expert_used);
                    return n_ops - 1;
                }
            }
        }
    }

    // multi-(add or mul)
    if (node->op == GGML_OP_ADD || node->op == GGML_OP_MUL) {
        int     n_fuse = 0;
        ggml_op ops[8];
        std::fill(ops, ops + 8, node->op);

        for (; n_fuse <= 6; ++n_fuse) {
            if (!ggml_can_fuse(cgraph, i + n_fuse, ops + n_fuse, 2)) {
                break;
            }
            if (cgraph->nodes[i + n_fuse] != cgraph->nodes[i + n_fuse + 1]->src[0]) {
                break;
            }
            if (!ggml_are_same_layout(cgraph->nodes[i + n_fuse]->src[1], cgraph->nodes[i + n_fuse + 1]->src[1])) {
                break;
            }
        }

        n_fuse++;

        if (n_fuse > 1) {
            ggml_tensor fused_node;
            memcpy(&fused_node, node, sizeof(ggml_tensor));
            for (int j = 0; j < n_fuse - 1; ++j) {
                fused_node.src[j + 2] = cgraph->nodes[i + j + 1]->src[1];
            }
            fused_node.data = cgraph->nodes[i + n_fuse - 1]->data;
            if (node->op == GGML_OP_ADD) {
                ggml_cuda_op_fused_add(*cuda_ctx, &fused_node, n_fuse);
            } else {
                ggml_cuda_op_fused_mul(*cuda_ctx, &fused_node, n_fuse);
            }
            return n_fuse - 1;
        }
    }

    if ((node->op == GGML_OP_MUL_MAT_ID || node->op == GGML_OP_MUL_MAT) && i + 1 < cgraph->n_nodes) {
        ggml_tensor * next = cgraph->nodes[i + 1];
        const ggml_tensor * src0 = node->src[0];
        const ggml_tensor * src0_next = next->src[0];
        const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;

        const bool has_ids = node->op == GGML_OP_MUL_MAT_ID;
        const bool valid_sources = next->op == node->op && src0 && src0_next && node->src[1] && next->src[1] &&
            (!has_ids || node->src[2] && next->src[2]);
        const bool ordinary_q8 = valid_sources && !has_ids && src0->type == GGML_TYPE_Q8_0 && src0_next->type == GGML_TYPE_Q8_0;
        const bool shared_inputs = valid_sources && (has_ids || ordinary_q8) && node->src[1] == next->src[1] &&
            (!has_ids || node->src[2] == next->src[2]);
        const int64_t mmq_cols = shared_inputs ? (has_ids ? node->src[1]->ne[2] : node->src[1]->ne[1]) : 0;
        const int64_t n_experts = shared_inputs && has_ids ? src0->ne[2] : 0;
        const bool use_mmq = shared_inputs &&
            ggml_cuda_should_use_mmq(src0->type, cc, mmq_cols, n_experts) &&
            ggml_cuda_should_use_mmq(src0_next->type, cc, mmq_cols, n_experts);
        const bool compatible = use_mmq && !ggml_cuda_mmb_claims(*cuda_ctx, node) && !ggml_cuda_mmb_claims(*cuda_ctx, next) && node->src[1]->type == GGML_TYPE_F32 &&
            node->type == GGML_TYPE_F32 && next->type == GGML_TYPE_F32 &&
            ggml_are_same_shape(src0, src0_next) && ggml_are_same_shape(node, next) &&
            mmq_get_q8_1_ds_layout(src0->type) == mmq_get_q8_1_ds_layout(src0_next->type) &&
            !blackwell_mma_available(cc);
        const int64_t ncols_dst = has_ids ? node->ne[2] : node->ne[1];
        const bool use_mmvq = compatible && ncols_dst <= MMVQ_MAX_BATCH_SIZE &&
            (!has_ids || ncols_dst <= get_mmvq_mmid_max_batch(src0->type, cc) ||
             ncols_dst <= get_mmvq_mmid_max_batch(src0_next->type, cc));

        if (compatible && !use_mmvq) {
            ggml_cuda_mul_mat_q_pair(*cuda_ctx, node, next);
            return 1;
        }
    }

    bool fused_mul_mat_vec = false;
    int  fused_node_count  = 0;

    auto get_bias_tensor = [](const ggml_tensor * bias_node, const ggml_tensor * mul_node, ggml_op op_bias) -> const ggml_tensor * {
        if (op_bias == GGML_OP_ADD) {
            if (bias_node->src[0] == mul_node) {
                return bias_node->src[1];
            }
            if (bias_node->src[1] == mul_node) {
                return bias_node->src[0];
            }
            return nullptr;
        }
        GGML_ASSERT(op_bias == GGML_OP_ADD_ID);
        GGML_ASSERT(bias_node->src[0] == mul_node);
        return bias_node->src[1];
    };

    // gate + glu + up, with optional scale/bias on both lanes.
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        if (op == GGML_OP_MUL_MAT) {
            for (const bool with_bias : { false, true }) {
                const int gate_idx       = i;
                const int gate_scale_idx = i + 1;
                const int gate_bias_idx  = with_bias ? i + 2 : -1;
                const int up_idx         = with_bias ? i + 3 : i + 2;
                const int up_scale_idx   = up_idx + 1;
                const int up_bias_idx    = with_bias ? up_idx + 2 : -1;
                const int glu_idx        = with_bias ? up_idx + 3 : up_idx + 2;

                const int out_nodes[] = { glu_idx };
                ggml_op ops[7];
                if (with_bias) {
                    ops[0] = op;
                    ops[1] = GGML_OP_MUL;
                    ops[2] = bias_op;
                    ops[3] = op;
                    ops[4] = GGML_OP_MUL;
                    ops[5] = bias_op;
                    ops[6] = GGML_OP_GLU;
                } else {
                    ops[0] = op;
                    ops[1] = GGML_OP_MUL;
                    ops[2] = op;
                    ops[3] = GGML_OP_MUL;
                    ops[4] = GGML_OP_GLU;
                }
                const int n_ops = with_bias ? 7 : 5;

                if (!ggml_can_fuse_subgraph(cgraph, i, n_ops, ops, out_nodes, 1) ||
                        !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_ops, out_nodes, 1)) {
                    continue;
                }

                ggml_tensor * gate_n       = cgraph->nodes[gate_idx];
                ggml_tensor * gate_scale_n = cgraph->nodes[gate_scale_idx];
                ggml_tensor * gate_out_n   = with_bias ? cgraph->nodes[gate_bias_idx] : gate_scale_n;
                ggml_tensor * up_n         = cgraph->nodes[up_idx];
                ggml_tensor * up_scale_n   = cgraph->nodes[up_scale_idx];
                ggml_tensor * up_out_n     = with_bias ? cgraph->nodes[up_bias_idx] : up_scale_n;
                const ggml_tensor * glu = cgraph->nodes[glu_idx];

                if (!ggml_cuda_should_fuse_mul_mat(up_n, gate_n, glu,
                        with_bias ? up_out_n : nullptr, with_bias ? gate_out_n : nullptr, up_scale_n, gate_scale_n)) {
                    continue;
                }

                const ggml_tensor * gate_scale = ggml_cuda_get_mul_mat_scale(gate_scale_n, gate_n);
                const ggml_tensor * up_scale   = ggml_cuda_get_mul_mat_scale(up_scale_n, up_n);
                if (!gate_scale || !up_scale) {
                    continue;
                }

                const ggml_tensor * up_bias   = with_bias ? get_bias_tensor(up_out_n, up_scale_n, bias_op) : nullptr;
                const ggml_tensor * gate_bias = with_bias ? get_bias_tensor(gate_out_n, gate_scale_n, bias_op) : nullptr;
                if (with_bias && (!ggml_are_same_shape(gate_out_n->src[0], gate_out_n->src[1]) ||
                        !ggml_are_same_shape(up_out_n->src[0], up_out_n->src[1]))) {
                    continue;
                }

                const ggml_tensor * src0 = up_n->src[0];
                const ggml_tensor * src1 = up_n->src[1];
                const ggml_tensor * ids  = up_n->src[2];

                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate_n->src[0];
                fusion_data.x_bias     = up_bias;
                fusion_data.gate_bias  = gate_bias;
                fusion_data.x_scale    = up_scale;
                fusion_data.gate_scale = gate_scale;
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                if (ggml_cuda_should_fuse_mul_mat_vec_f(up_n, gate_n)) {
                    ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, cgraph->nodes[glu_idx], &fusion_data);
                    fused_mul_mat_vec = true;
                    fused_node_count  = n_ops;
                    break;
                }

                if (ggml_cuda_should_fuse_mul_mat_vec_q(up_n)) {
                    ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, cgraph->nodes[glu_idx], &fusion_data);
                    fused_mul_mat_vec = true;
                    fused_node_count  = n_ops;
                    break;
                }

                if (!with_bias && ggml_cuda_should_fuse_mul_mat_q(up_n, gate_n, glu, up_scale_n, gate_scale_n)) {
                    fusion_data.prec_src1 = ggml_prec_get_src(up_n, 1);
                    ggml_cuda_mul_mat_q(*cuda_ctx, src0, src1, ids, cgraph->nodes[glu_idx], &fusion_data);
                    fused_mul_mat_vec = true;
                    fused_node_count  = n_ops;
                    break;
                }
            }

            if (fused_mul_mat_vec) {
                break;
            }
        } else {
            for (const bool with_bias : { false, true }) {
                const int gate_idx       = i;
                const int gate_scale_idx = i + 4;
                const int gate_bias_idx  = with_bias ? i + 5 : -1;
                const int up_idx         = with_bias ? i + 6 : i + 5;
                const int up_scale_idx   = up_idx + 4;
                const int up_bias_idx    = with_bias ? up_idx + 5 : -1;
                const int glu_idx        = with_bias ? up_idx + 6 : up_idx + 5;

                const int out_nodes[] = { glu_idx };
                ggml_op ops[13];
                if (with_bias) {
                    ops[0]  = op;
                    ops[1]  = GGML_OP_RESHAPE;
                    ops[2]  = GGML_OP_REPEAT;
                    ops[3]  = GGML_OP_GET_ROWS;
                    ops[4]  = GGML_OP_MUL;
                    ops[5]  = bias_op;
                    ops[6]  = op;
                    ops[7]  = GGML_OP_RESHAPE;
                    ops[8]  = GGML_OP_REPEAT;
                    ops[9]  = GGML_OP_GET_ROWS;
                    ops[10] = GGML_OP_MUL;
                    ops[11] = bias_op;
                    ops[12] = GGML_OP_GLU;
                } else {
                    ops[0]  = op;
                    ops[1]  = GGML_OP_RESHAPE;
                    ops[2]  = GGML_OP_REPEAT;
                    ops[3]  = GGML_OP_GET_ROWS;
                    ops[4]  = GGML_OP_MUL;
                    ops[5]  = op;
                    ops[6]  = GGML_OP_RESHAPE;
                    ops[7]  = GGML_OP_REPEAT;
                    ops[8]  = GGML_OP_GET_ROWS;
                    ops[9]  = GGML_OP_MUL;
                    ops[10] = GGML_OP_GLU;
                }
                const int n_ops = with_bias ? 13 : 11;

                if (!ggml_can_fuse_subgraph(cgraph, i, n_ops, ops, out_nodes, 1) ||
                        !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_ops, out_nodes, 1)) {
                    continue;
                }

                ggml_tensor * gate_n       = cgraph->nodes[gate_idx];
                ggml_tensor * gate_scale_n = cgraph->nodes[gate_scale_idx];
                ggml_tensor * gate_out_n   = with_bias ? cgraph->nodes[gate_bias_idx] : gate_scale_n;
                ggml_tensor * up_n         = cgraph->nodes[up_idx];
                ggml_tensor * up_scale_n   = cgraph->nodes[up_scale_idx];
                ggml_tensor * up_out_n     = with_bias ? cgraph->nodes[up_bias_idx] : up_scale_n;
                const ggml_tensor * glu = cgraph->nodes[glu_idx];

                if (!ggml_cuda_should_fuse_mul_mat(up_n, gate_n, glu,
                        with_bias ? up_out_n : nullptr, with_bias ? gate_out_n : nullptr, up_scale_n, gate_scale_n)) {
                    continue;
                }

                const ggml_tensor * gate_scale = ggml_cuda_get_mul_mat_id_scale(cgraph->nodes[gate_idx + 1], cgraph->nodes[gate_idx + 2],
                        cgraph->nodes[gate_idx + 3], gate_scale_n, gate_n);
                const ggml_tensor * up_scale = ggml_cuda_get_mul_mat_id_scale(cgraph->nodes[up_idx + 1], cgraph->nodes[up_idx + 2],
                        cgraph->nodes[up_idx + 3], up_scale_n, up_n);
                if (!gate_scale || !up_scale) {
                    continue;
                }

                const ggml_tensor * up_bias   = with_bias ? get_bias_tensor(up_out_n, up_scale_n, bias_op) : nullptr;
                const ggml_tensor * gate_bias = with_bias ? get_bias_tensor(gate_out_n, gate_scale_n, bias_op) : nullptr;

                const ggml_tensor * src0 = up_n->src[0];
                const ggml_tensor * src1 = up_n->src[1];
                const ggml_tensor * ids  = up_n->src[2];

                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate_n->src[0];
                fusion_data.x_bias     = up_bias;
                fusion_data.gate_bias  = gate_bias;
                fusion_data.x_scale    = up_scale;
                fusion_data.gate_scale = gate_scale;
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                if (ggml_cuda_should_fuse_mul_mat_vec_f(up_n, gate_n)) {
                    ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, cgraph->nodes[glu_idx], &fusion_data);
                    fused_mul_mat_vec = true;
                    fused_node_count  = n_ops;
                    break;
                }

                if (ggml_cuda_should_fuse_mul_mat_vec_q(up_n)) {
                    ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, cgraph->nodes[glu_idx], &fusion_data);
                    fused_mul_mat_vec = true;
                    fused_node_count  = n_ops;
                    break;
                }

                if (!with_bias && ggml_cuda_should_fuse_mul_mat_q(up_n, gate_n, glu, up_scale_n, gate_scale_n)) {
                    fusion_data.prec_src1 = ggml_prec_get_src(up_n, 1);
                    ggml_cuda_mul_mat_q(*cuda_ctx, src0, src1, ids, cgraph->nodes[glu_idx], &fusion_data);
                    fused_mul_mat_vec = true;
                    fused_node_count  = n_ops;
                    break;
                }
            }

            if (fused_mul_mat_vec) {
                break;
            }
        }

        if (ggml_cuda_can_fuse(cgraph, i, { op, bias_op, op, bias_op, GGML_OP_GLU }, {})) {
            ggml_tensor * glu         = cgraph->nodes[i + 4];
            ggml_tensor * gate_bias_n = glu->src[0];
            ggml_tensor * up_bias_n   = glu->src[1];

            //we don't assume the order for {gate, up}. Instead infer it from the bias tensor
            ggml_tensor * gate_n = nullptr;
            ggml_tensor * up_n   = nullptr;

            if (gate_bias_n->src[0] == cgraph->nodes[i] || gate_bias_n->src[1] == cgraph->nodes[i]) {
                gate_n = cgraph->nodes[i];
                up_n   = cgraph->nodes[i + 2];
            } else if (gate_bias_n->src[0] == cgraph->nodes[i + 2] || gate_bias_n->src[1] == cgraph->nodes[i + 2]) {
                gate_n = cgraph->nodes[i + 2];
                up_n   = cgraph->nodes[i];
            } else {
                continue;
            }

            const ggml_tensor * up_bias_tensor   = get_bias_tensor(up_bias_n, up_n, bias_op);
            const ggml_tensor * gate_bias_tensor = get_bias_tensor(gate_bias_n, gate_n, bias_op);

            if (!up_bias_tensor || !gate_bias_tensor) {
                continue;
            }

            // we don't support repeating adds
            if (bias_op == GGML_OP_ADD && (!ggml_are_same_shape(gate_bias_n->src[0], gate_bias_n->src[1]) ||
                                           !ggml_are_same_shape(up_bias_n->src[0], up_bias_n->src[1]))) {
                continue;
            }

            const ggml_tensor * src0 = up_n->src[0];
            const ggml_tensor * src1 = up_n->src[1];
            const ggml_tensor * ids  = up_n->src[2];

            if (ggml_cuda_should_fuse_mul_mat_vec_f(up_n, gate_n)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate      = gate_n->src[0];
                fusion_data.x_bias    = up_bias_tensor;
                fusion_data.gate_bias = gate_bias_tensor;
                fusion_data.glu_op    = ggml_get_glu_op(glu);
                fusion_data.glu_limit = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 5;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_q(up_n)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate      = gate_n->src[0];
                fusion_data.x_bias    = up_bias_tensor;
                fusion_data.gate_bias = gate_bias_tensor;
                fusion_data.glu_op    = ggml_get_glu_op(glu);
                fusion_data.glu_limit = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 5;
                break;
            }
        } else if (ggml_cuda_can_fuse(cgraph, i, { op, op, GGML_OP_GLU }, {})) {
            ggml_tensor * glu  = cgraph->nodes[i + 2];
            ggml_tensor * gate = glu->src[0];
            ggml_tensor * up   = glu->src[1];

            bool ok = (gate == cgraph->nodes[i] && up == cgraph->nodes[i + 1]) ||
                      (gate == cgraph->nodes[i + 1] && up == cgraph->nodes[i]);

            if (!ok) {
                continue;
            }

            const ggml_tensor * src0 = up->src[0];
            const ggml_tensor * src1 = up->src[1];
            const ggml_tensor * ids  = up->src[2];

            if (op == GGML_OP_MUL_MAT_ID && ggml_cuda_mmb_supported_glu(*cuda_ctx, gate->src[0], up->src[0], src1, ids, glu)) {
                ggml_cuda_mul_mat_id_mmb_glu(*cuda_ctx, gate->src[0], up->src[0], src1, ids, glu);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }

            if (op == GGML_OP_MUL_MAT && (ggml_cuda_mmb_q4k_tile_packed(gate->src[0]) || ggml_cuda_mmb_q4k_tile_packed(up->src[0]))) {
                const int64_t nrows = ggml_nrows(src1);
                if ((nrows <= 2 || nrows > 32) &&
                        ggml_cuda_mmb_q4k_tile_glu_ok(gate->src[0], up->src[0], src1, glu) &&
                        gate->src[1] == src1 && up->src[1] == src1 &&
                        ggml_get_op_params_i32(gate, 1) != GGML_HINT_EXACT_BATCH &&
                        ggml_get_op_params_i32(up, 1) != GGML_HINT_EXACT_BATCH) {
                    ggml_cuda_mmb_q4k_tile_mul_mat_glu(*cuda_ctx, gate->src[0], up->src[0], src1, glu);
                    fused_mul_mat_vec = true;
                    fused_node_count  = 3;
                    break;
                }
                continue;   // stock fused kernels cannot read a tile-repacked Q4_K weight
            }

            if (ggml_cuda_mmb_r2_packed(gate->src[0]) || ggml_cuda_mmb_r2_packed(up->src[0])) {   // MMB_GLU_R2 G2 layout
                if (op == GGML_OP_MUL_MAT_ID && ggml_cuda_mmb_g2_glu_gemv_ok(gate->src[0], up->src[0], src1, ids, glu)) {
                    ggml_cuda_mul_mat_id_g2_gemv_glu(*cuda_ctx, gate->src[0], up->src[0], src1, ids, glu);
                    fused_mul_mat_vec = true;
                    fused_node_count  = 3;
                    break;
                }
                continue;   // the MMVQ/MMVF fusions below cannot read a repacked tensor
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_f(up, gate)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate      = gate->src[0];
                fusion_data.glu_op    = ggml_get_glu_op(glu);
                fusion_data.glu_limit = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_q(up)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate      = gate->src[0];
                fusion_data.glu_op    = ggml_get_glu_op(glu);
                fusion_data.glu_limit = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_q(up, gate, glu)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate      = gate->src[0];
                fusion_data.glu_op    = ggml_get_glu_op(glu);
                fusion_data.glu_limit = ggml_get_op_params_f32(glu, 3);
                fusion_data.prec_src1 = ggml_prec_get_src(up, 1);

                ggml_cuda_mul_mat_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    fused_mul_mat_vec = false;
    fused_node_count  = 0;

    // mul_mat + scale + optional bias
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        for (const bool with_bias : { false, true }) {
            const int n_ops = op == GGML_OP_MUL_MAT ? (with_bias ? 3 : 2) : (with_bias ? 6 : 5);
            const int out_nodes[] = { i + n_ops - 1 };
            ggml_op ops[6];
            if (op == GGML_OP_MUL_MAT) {
                if (with_bias) {
                    ops[0] = op;
                    ops[1] = GGML_OP_MUL;
                    ops[2] = bias_op;
                } else {
                    ops[0] = op;
                    ops[1] = GGML_OP_MUL;
                }
            } else {
                if (with_bias) {
                    ops[0] = op;
                    ops[1] = GGML_OP_RESHAPE;
                    ops[2] = GGML_OP_REPEAT;
                    ops[3] = GGML_OP_GET_ROWS;
                    ops[4] = GGML_OP_MUL;
                    ops[5] = bias_op;
                } else {
                    ops[0] = op;
                    ops[1] = GGML_OP_RESHAPE;
                    ops[2] = GGML_OP_REPEAT;
                    ops[3] = GGML_OP_GET_ROWS;
                    ops[4] = GGML_OP_MUL;
                }
            }

            if (!ggml_can_fuse_subgraph(cgraph, i, n_ops, ops, out_nodes, 1) ||
                    !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_ops, out_nodes, 1)) {
                continue;
            }

            ggml_tensor * mm_node    = cgraph->nodes[i];
            ggml_tensor * scale_node = op == GGML_OP_MUL_MAT ? cgraph->nodes[i + 1] : cgraph->nodes[i + 4];
            ggml_tensor * out_node   = with_bias ? cgraph->nodes[i + n_ops - 1] : scale_node;

            const ggml_tensor * scale = nullptr;
            if (op == GGML_OP_MUL_MAT) {
                scale = ggml_cuda_get_mul_mat_scale(scale_node, mm_node);
            } else {
                scale = ggml_cuda_get_mul_mat_id_scale(cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[i + 3], scale_node, mm_node);
            }
            if (!scale) {
                continue;
            }

            const ggml_tensor * bias = with_bias ? get_bias_tensor(out_node, scale_node, bias_op) : nullptr;
            if (with_bias && !bias) {
                continue;
            }
            if (with_bias && bias_op == GGML_OP_ADD && !ggml_are_same_shape(out_node->src[0], out_node->src[1])) {
                continue;
            }
            if (with_bias && bias_op == GGML_OP_ADD_ID && out_node->src[2] != mm_node->src[2]) {
                continue;
            }

            const ggml_tensor * src0 = mm_node->src[0];
            const ggml_tensor * src1 = mm_node->src[1];
            const ggml_tensor * ids  = mm_node->src[2];

            ggml_cuda_mm_fusion_args_host fusion_data{};
            fusion_data.x_bias  = bias;
            fusion_data.x_scale = scale;

            if (ggml_cuda_should_fuse_mul_mat_vec_f(mm_node)) {
                ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, out_node, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = n_ops;
                break;
            }

            if (op == GGML_OP_MUL_MAT && !with_bias && src0->type == GGML_TYPE_F8_E4M3 &&
                    ggml_get_op_params_i32(mm_node, 3) != GGML_PREC_F32 &&
                    ggml_cuda_mul_mat_fp8(*cuda_ctx, src0, src1, scale_node, scale)) {
                return 1;
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_q(mm_node)) {
                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, out_node, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = n_ops;
                break;
            }
        }
        if (fused_mul_mat_vec) {
            break;
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    // mul_mat + add
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        if (!ggml_can_fuse(cgraph, i, { op, bias_op })) {
            continue;
        }

        ggml_tensor * mm_node   = cgraph->nodes[i];
        ggml_tensor * bias_node = cgraph->nodes[i + 1];

        ggml_tensor * bias_tensor = nullptr;
        if (bias_op == GGML_OP_ADD) {
            if (bias_node->src[0] == mm_node) {
                bias_tensor = bias_node->src[1];
            } else if (bias_node->src[1] == mm_node) {
                bias_tensor = bias_node->src[0];
            } else {
                continue;
            }
        } else {
            if (bias_node->src[0] != mm_node) {
                continue;
            }
            bias_tensor = bias_node->src[1];
        }

        const ggml_tensor * src0 = mm_node->src[0];
        const ggml_tensor * src1 = mm_node->src[1];
        const ggml_tensor * ids  = mm_node->src[2];

        if (bias_op == GGML_OP_ADD_ID && bias_node->src[2] != ids) {
            continue;
        }

        if (bias_op == GGML_OP_ADD && !ggml_are_same_shape(bias_node->src[0], bias_node->src[1])) {
            continue;
        }

        ggml_cuda_mm_fusion_args_host fusion_data{};
        fusion_data.x_bias = bias_tensor;

        if (ggml_cuda_should_fuse_mul_mat_vec_f(mm_node)) {
            ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, bias_node, &fusion_data);
            fused_mul_mat_vec = true;
            fused_node_count  = 2;
            break;
        }

        if (ggml_cuda_should_fuse_mul_mat_vec_q(mm_node)) {
            ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, bias_node, &fusion_data);
            fused_mul_mat_vec = true;
            fused_node_count  = 2;
            break;
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    if (node->op == GGML_OP_RMS_NORM && i + 2 < cgraph->n_nodes &&
            ggml_cuda_norm_rope_multi_ok(node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]) &&
            ggml_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE })) {
        ggml_cuda_op_norm_rope_multi(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    // attention Q norm + rope directly followed (views aside) by the K norm + rope (+ cache store): one launch
    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE }, {})) {
        int k = i + 3;
        while (k < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[k])) {
            k++;
        }
        int nb = 0;
        if (k < cgraph->n_nodes && ggml_cuda_can_fuse(cgraph, k, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, {})) {
            nb = 5;
        } else if (k < cgraph->n_nodes && ggml_cuda_can_fuse(cgraph, k, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE }, {})) {
            nb = 3;
        }
        if (nb > 0) {
            ggml_tensor * rope_a = cgraph->nodes[i + 2];
            ggml_tensor * rms_b  = cgraph->nodes[k];
            ggml_tensor * rope_b = cgraph->nodes[k + 2];
            ggml_tensor * set_b  = nb == 5 ? cgraph->nodes[k + 4] : nullptr;
            const ggml_tensor * xb = rms_b->src[0];
            const bool b_reads_a = xb == rope_a || xb->view_src == rope_a || xb == cgraph->nodes[i] || xb == cgraph->nodes[i + 1];
            const int outs[] = { i + 2, k + nb - 1 };
            if (!b_reads_a && ggml_cuda_rms_norm_mul_rope_pair_ok(node, rope_a, rms_b, rope_b, set_b) &&
                    ggml_cuda_check_fusion_memory_ranges(cgraph, i, k + nb - i, outs, 2)) {
                ggml_cuda_op_rms_norm_mul_rope_pair(*cuda_ctx, node, cgraph->nodes[i + 1], rope_a,
                    rms_b, cgraph->nodes[k + 1], rope_b, set_b);
                return k + nb - 1 - i;
            }
        }
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, {})) {
        ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[i + 4]);
        return 4;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE }, {})) {
        ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], nullptr);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD }, {})) {
        ggml_cuda_op_rms_norm_fused_add(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (node->op == GGML_OP_RMS_NORM && GGML_CUDA_CC_IS_RDNA3_5(ggml_cuda_info().devices[cuda_ctx->device].cc)) {
        ggml_cuda_norm_gated_match match;
        int skip = ggml_cuda_norm_gated_match_at(cgraph, i, match);
        if (skip == 0) skip = ggml_cuda_norm_rows_match_at(cgraph, i, match);
        if (skip > 0 && match.z && ggml_cuda_mmb_is_bf16_only(*cuda_ctx, match.z->view_src ? match.z->view_src : match.z)) {
            // the GDN scan refused the fused out-norm at run time: this F32 reader needs the BF16-only z widened
            ggml_cuda_gdn_widen_z16(*cuda_ctx, match.z);
        }
        if (skip > 0) {
            if (match.staged) {
                for (int j = i; j <= i + skip; ++j) {
                    if (ggml_cuda_is_view_or_noop(cgraph->nodes[j])) continue;
                    if (!ggml_cuda_compute_forward(*cuda_ctx, cgraph->nodes[j])) {
                        GGML_ABORT("norm-gated: staged dispatch failed");
                    }
                }
            } else {
                if (match.pre >= 0 && !ggml_cuda_compute_forward(*cuda_ctx, cgraph->nodes[match.pre])) {
                    GGML_ABORT("norm-gated: gate MUL_MAT dispatch failed");
                }
                match.dst16 = ggml_cuda_bf16_for_mmb_reader(*cuda_ctx, cgraph, i + skip, match.dst, &match.dst16_f16);
                ggml_cuda_op_norm_gated(*cuda_ctx, match);
            }
            return skip;
        }
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL }, {})) {
        ggml_cuda_op_rms_norm_fused(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_SCALE }, {})) {
        ggml_cuda_op_rms_norm_scale_fused(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_ADD, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
        ggml_cuda_op_ssm_conv(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
        ggml_cuda_op_ssm_conv(*cuda_ctx, node, /*bias_add_node=*/ nullptr, cgraph->nodes[i + 1]);
        return 1;
    }

    // qwen4exp complete-block selection: sort the chosen blocks, gather their cells, validity, tail, in one kernel
    if (node->op == GGML_OP_CONT && GGML_CUDA_CC_IS_RDNA3_5(ggml_cuda_info().devices[cuda_ctx->device].cc)) {
        ggml_cuda_qsa_expand_args args;
        const int skip = ggml_cuda_match_qsa_expand(cgraph, i, args);
        if (skip && ggml_cuda_qsa_expand_alias_ok(args)) {
            ggml_cuda_op_qsa_expand(*cuda_ctx, args);
            return skip;
        }
    }

    // qwen4exp indexer key pooling: get_rows of the four member rows per block, summed and scaled in one kernel
    if (node->op == GGML_OP_GET_ROWS && GGML_CUDA_CC_IS_RDNA3_5(ggml_cuda_info().devices[cuda_ctx->device].cc)) {
        ggml_cuda_get_rows_mean4_match match;
        if (ggml_cuda_match_get_rows_mean4(cgraph, i, match)) {
            const int output_idx = i + match.node_count - 1;
            if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, match.node_count, &output_idx, 1) &&
                    !ggml_cuda_mean4_ranges_overlap(match.src, match.dst) &&
                    !ggml_cuda_mean4_ranges_overlap(match.ids, match.dst)) {
                ggml_cuda_op_get_rows_mean4(*cuda_ctx, match.src, match.ids, match.dst);
                return match.node_count - 1;
            }
        }
    }

    // qwen4exp hyper-connection stream mix:
    // HC gate GEMM [320 -> 10240] whose only consumer is the fused stream mix: GEMM + sigmoid + mix in one kernel
    if (node->op == GGML_OP_MUL_MAT && ggml_node_has_n_uses(cgraph, i, 1)) {
        ggml_cuda_hc_mix_args ma;
        const int count = ggml_cuda_hc_gate_mix_route(*cuda_ctx, cgraph, i, ma);
        if (count > 0 && ggml_cuda_hc_gate_mix(*cuda_ctx, node->src[0], node->src[1], ma.xn, ma.dst, ma.hc, ma.scale, ma.bias)) return count;
    }
    // HC gate GEMM with F16 weights (prefill, 512+ tokens) read only by the stream mix: the GEMM runs as before and the mix
    // reads its F16 output, so the F32 gate and its conversion pass are skipped. Another GEMM path writes the F32 gate.
    if (node->op == GGML_OP_MUL_MAT && node->src[0]->type == GGML_TYPE_F16 && ggml_nrows(node) >= 512 &&
            ggml_is_contiguous(node) && ggml_node_has_n_uses(cgraph, i, 1) &&
            GGML_CUDA_CC_IS_RDNA3_5(ggml_cuda_info().devices[cuda_ctx->device].cc)) {
        ggml_cuda_hc_mix_args ma;
        const int count = ggml_cuda_hc_mix_closed(cgraph, i + 1, ma);
        if (count > 0 && ma.gate == node) {
            ggml_cuda_pool_alloc<half> gate16(cuda_ctx->pool(), ggml_nelements(node));
            g_cublas_f16_out = { node, gate16.get(), false };
            ggml_cuda_mul_mat(*cuda_ctx, node->src[0], node->src[1], node);
            ma.gate_f16 = g_cublas_f16_out.done ? gate16.get() : nullptr;
            g_cublas_f16_out = {};
            ggml_cuda_op_hc_mix_reduce(*cuda_ctx, ma);
            return count;
        }
    }

    //     sigmoid(gate) -> mul(xn, .) -> reshape -> view(stream 0) -> cont -> (view(stream c) -> add) x (hc-1) -> scale
    // one kernel reads xn/gate once and writes the [n_embd, T] mean of the gated streams
    {
        ggml_cuda_hc_mix_args args;
        enum ggml_op ops[5 + 2 * 15 + 1];
        int n_ops = ggml_cuda_match_hc_mix(cgraph, i, args, ops);
        // The fused reduction replays the unfused mul/add roundings exactly (hc_mix_reduce_f32 uses
        // explicitly rounded mul/add in the same stream order), so it is bit-identical at decode too and
        // removes ~6 tiny kernels per mix per layer (sigmoid/mul/3x add/scale).
        if (n_ops > 0) {
            int node_idxs[5 + 2 * 15 + 1];
            for (int j = 0; j < n_ops; ++j) {
                node_idxs[j] = i + j;
            }
            const int out_nodes[] = { i + n_ops - 1 };
            if (ggml_can_fuse_subgraph_ext(cgraph, node_idxs, n_ops, ops, out_nodes, 1)) {
                ggml_cuda_op_hc_mix_reduce(*cuda_ctx, args);
                return n_ops - 1;
            }
        }
    }

    {
        ggml_cuda_hc_combine_norm_args args;
        const int skip = ggml_cuda_match_hc_combine_norm(cgraph, i, args,
                ggml_cuda_info().devices[cuda_ctx->device].warp_size, true);
        if (skip > 0 && !args.single_block) {
            // HC16: a BF16 copy of xn for its consumers, and BF16 residual / block_out streams where every reader agreed.
            // MMB_F16_BLAS: the F16 GEMM readers get the RNE F16 staging copy in place of the unread BF16 and int8 copies.
            const bool blas16 = (!args.out_inject || args.w_inject->type == GGML_TYPE_F16) &&
                                (ggml_cuda_mmb_f16_marks(*cuda_ctx, args.out_xn) & MMB_F16_BLAS) &&
                                !ggml_cuda_mmb_is_bf16_only(*cuda_ctx, args.out_xn);
            args.out_xn_bf16  = blas16 ? ggml_cuda_mmb_blas_f16_reserve(*cuda_ctx, args.out_xn, (size_t) ggml_nelements(args.out_xn))
                                       : ggml_cuda_mmb_cache_reserve(*cuda_ctx, args.out_xn, (size_t) ggml_nelements(args.out_xn));
            args.xn16_f16     = blas16 && args.out_xn_bf16;
            args.xn_q8        = !blas16;
            args.store_xn_f32 = !(args.out_xn_bf16 && ggml_cuda_mmb_is_bf16_only(*cuda_ctx, args.out_xn));
            if (!args.store_xn_f32 && !args.out_inject) {
                ggml_cuda_hc_combine_norm_args sa;
                ggml_cuda_match_hc_combine_norm(cgraph, i, sa, ggml_cuda_info().devices[cuda_ctx->device].warp_size, false);
                if (sa.out_inject) {
                    GGML_ABORT("hc_combine_norm: %s is BF16-only but the fused inject projection was refused (aliasing); "
                               "the graph_optimize allocation dependencies should have prevented it", args.out_xn->name);
                }
            }
            if (ggml_cuda_mmb_res16()) {
                const ggml_tensor * rin  = args.residual->view_src ? args.residual->view_src : args.residual;
                const ggml_tensor * rout = args.out_res->view_src  ? args.out_res->view_src  : args.out_res;
                const bool in16  = ggml_cuda_mmb_is_bf16_only(*cuda_ctx, rin)  && args.residual->view_offs == 0;
                const bool out16 = ggml_cuda_mmb_is_bf16_only(*cuda_ctx, rout) && args.out_res->view_offs == 0;
                if (args.out_res->data == args.residual->data && in16 != out16) {
                    GGML_ABORT("hc_combine_norm: in-place residual with mismatched BF16 marks (%s); the graph_optimize "
                               "allocation dependency should have separated them", args.out_res->name);
                }
                const ggml_tensor * rblk = args.block_out->view_src ? args.block_out->view_src : args.block_out;
                args.blk_in_bf16  = (ggml_cuda_mmb_blk16() && ggml_cuda_mmb_is_bf16_only(*cuda_ctx, rblk) && args.block_out->view_offs == 0)
                                  ? (const uint16_t *) args.block_out->data : nullptr;
                args.res_in_bf16  = in16  ? (const uint16_t *) args.residual->data : nullptr;
                args.res_out_bf16 = out16 ? (uint16_t *) args.out_res->data : nullptr;
            }
        } else {
            // HC16: a combine whose streams were marked BF16-only in graph_optimize has no unfused fallback (the marked
            // tensors were never written as F32), so a refusal here (buffer aliasing, or the single-block kernel) is a bug
            ggml_cuda_hc_combine_norm_args sa;
            const int structural = skip > 0 ? skip : ggml_cuda_match_hc_combine_norm(cgraph, i, sa,
                    ggml_cuda_info().devices[cuda_ctx->device].warp_size, false);
            if (structural > 0) {
                const ggml_cuda_hc_combine_norm_args & a = skip > 0 ? args : sa;
                auto marked = [cuda_ctx](const ggml_tensor * t) { return ggml_cuda_mmb_is_bf16_only(*cuda_ctx, t) || (t->view_src && ggml_cuda_mmb_is_bf16_only(*cuda_ctx, t->view_src)); };
                if (marked(a.out_xn) || marked(a.residual) || marked(a.out_res) || marked(a.block_out)) {
                    GGML_ABORT("hc_combine_norm: %s has BF16-only streams but the fused kernel was refused (%s); the graph_optimize "
                               "allocation dependencies should have prevented the aliasing", a.out_res->name,
                               skip > 0 ? "single-block only" : "buffer aliasing");
                }
            }
        }
        if (skip > 0) {
            ggml_cuda_op_hc_combine_norm(*cuda_ctx, args);
            return skip;
        }
    }

    // qwen4exp hyper-connection combine:
    //     scale(inject) -> sigmoid -> scale -> [reshape] -> repeat(block_out) -> mul -> add(residual, .)
    // one kernel writes residual + block_out (x) (s2*sigmoid(s1*inject))
    if (node->op == GGML_OP_SCALE && node->type == GGML_TYPE_F32 && i + 6 < cgraph->n_nodes &&
        cgraph->nodes[i + 1]->op == GGML_OP_UNARY && ggml_get_unary_op(cgraph->nodes[i + 1]) == GGML_UNARY_OP_SIGMOID &&
        cgraph->nodes[i + 2]->op == GGML_OP_SCALE) {
        const ggml_tensor * scale1  = node;
        const ggml_tensor * sigmoid = cgraph->nodes[i + 1];
        const ggml_tensor * scale2  = cgraph->nodes[i + 2];
        const ggml_tensor * inject  = scale1->src[0];

        // a few view nodes follow: the scatter weights [1, hc, T] and the block output [n_embd, 1, T]
        int j = i + 3;
        while (j < cgraph->n_nodes && j < i + 7 && ggml_cuda_is_view_or_noop(cgraph->nodes[j]) && !ggml_is_empty(cgraph->nodes[j])) {
            j++;
        }

        if (j + 2 < cgraph->n_nodes &&
            cgraph->nodes[j]->op == GGML_OP_REPEAT && cgraph->nodes[j + 1]->op == GGML_OP_MUL && cgraph->nodes[j + 2]->op == GGML_OP_ADD) {
            const ggml_tensor * repeat = cgraph->nodes[j];
            const ggml_tensor * mul    = cgraph->nodes[j + 1];
            ggml_tensor *       add    = cgraph->nodes[j + 2];
            const ggml_tensor * b      = repeat->src[0];
            const ggml_tensor * w      = mul->src[0] == repeat ? mul->src[1] : mul->src[0];
            const ggml_tensor * res    = add->src[0] == mul ? add->src[1] : add->src[0];

            const int64_t n_embd   = add->ne[0];
            const int64_t hc       = add->ne[1];
            const int64_t n_tokens = add->ne[2];

            const bool w_ok = (w == scale2 || (ggml_cuda_is_view_or_noop(w) && w->view_src == scale2)) &&
                w->type == GGML_TYPE_F32 && ggml_is_contiguous(w) &&
                w->ne[0] == 1 && w->ne[1] == hc && w->ne[2] == n_tokens && w->ne[3] == 1;
            const bool b_ok = b->type == GGML_TYPE_F32 && ggml_is_contiguous(b) &&
                b->ne[0] == n_embd && b->ne[1] == 1 && b->ne[2] == n_tokens && b->ne[3] == 1;
            const bool ok = sigmoid->src[0] == scale1 && scale2->src[0] == sigmoid &&
                (mul->src[0] == repeat || mul->src[1] == repeat) && w != repeat &&
                (add->src[0] == mul || add->src[1] == mul) && res != mul &&
                sigmoid->type == GGML_TYPE_F32 && scale2->type == GGML_TYPE_F32 && inject->type == GGML_TYPE_F32 &&
                repeat->type == GGML_TYPE_F32 && mul->type == GGML_TYPE_F32 && add->type == GGML_TYPE_F32 && res->type == GGML_TYPE_F32 &&
                ggml_is_contiguous(inject) && ggml_nelements(inject) == hc * n_tokens && ggml_nrows(inject) == n_tokens &&
                ggml_are_same_shape(scale1, inject) && ggml_are_same_shape(sigmoid, inject) && ggml_are_same_shape(scale2, inject) &&
                ggml_are_same_shape(repeat, add) && ggml_are_same_shape(mul, add) && ggml_are_same_shape(res, add) &&
                add->ne[3] == 1 && ggml_is_contiguous(res) && ggml_is_contiguous(add) && w_ok && b_ok;

            if (ok) {
                // the block-output reshape views an external tensor, so it is left out of the subgraph check
                int          idxs[12];
                enum ggml_op ops[12];
                int          count = 0;
                for (int k = i; k <= j + 2; ++k) {
                    const ggml_tensor * n = cgraph->nodes[k];
                    if (ggml_cuda_is_view_or_noop(n) && n->view_src != scale2) {
                        continue;
                    }
                    idxs[count] = k;
                    ops[count]  = n->op;
                    count++;
                }
                const int out_nodes[] = { j + 2 };
                if (ggml_can_fuse_subgraph_ext(cgraph, idxs, count, ops, out_nodes, 1)) {
                    ggml_cuda_hc_combine_args args;
                    args.residual  = res;
                    args.block_out = b;
                    args.inject    = inject;
                    args.dst       = add;
                    args.s1        = ggml_get_op_params_f32(scale1, 0);
                    args.b1        = ggml_get_op_params_f32(scale1, 1);
                    args.s2        = ggml_get_op_params_f32(scale2, 0);
                    args.b2        = ggml_get_op_params_f32(scale2, 1);
                    ggml_cuda_op_hc_combine(*cuda_ctx, args);
                    return j + 2 - i;
                }
            }
        }
    }

    // FA gate fusion: FLASH_ATTN_EXT (fa7 or qsa prefill) -> [views] -> CONT(gate view) -> SIGMOID -> MUL(attn, .): the
    // gate in the attention epilogue; the FA output itself is never stored
    const bool fa_gate_qsa = node->op == GGML_OP_FLASH_ATTN_EXT && ggml_cuda_qsa_gate_ok(*cuda_ctx, node);
    if (node->op == GGML_OP_FLASH_ATTN_EXT && (fa_gate_qsa || ggml_cuda_fa7_gate_ok(*cuda_ctx, node)) && ggml_is_contiguous(node) &&
            (node->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
        int j = i + 1;
        while (j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) ++j;
        if (j + 2 < cgraph->n_nodes) {
            ggml_tensor * cont = cgraph->nodes[j], * unary = cgraph->nodes[j + 1], * mul = cgraph->nodes[j + 2];
            const ggml_tensor * gate = cont->src[0];
            const ggml_tensor * other = mul->op == GGML_OP_MUL ? (mul->src[0] == unary ? mul->src[1] : mul->src[0]) : nullptr;
            bool ok = cont->op == GGML_OP_CONT && unary->op == GGML_OP_UNARY && ggml_get_unary_op(unary) == GGML_UNARY_OP_SIGMOID &&
                unary->src[0] == cont && mul->op == GGML_OP_MUL && (mul->src[0] == unary || mul->src[1] == unary) && other &&
                (other == node || other->view_src == node) && ggml_is_contiguous(other) && ggml_nelements(other) == ggml_nelements(node) &&
                gate->type == GGML_TYPE_F32 && gate->nb[0] == sizeof(float) && gate->ne[0] == node->ne[0] && gate->ne[1] == node->ne[1] &&
                // the gated epilogues read the gate in float4: 16-byte rows and base, and QSA takes contiguous heads
                ((uintptr_t) gate->data % 16) == 0 && gate->nb[1] % 16 == 0 && gate->nb[2] % 16 == 0 &&
                (!fa_gate_qsa || gate->nb[2] == gate->nb[1] * gate->ne[1]) &&
                gate->ne[2] == node->ne[2] && gate->ne[3] == 1 && ggml_are_same_shape(unary, cont) && ggml_is_contiguous(mul) &&
                mul->type == GGML_TYPE_F32 && ggml_nelements(mul) == ggml_nelements(node) &&
                ggml_can_fuse_subgraph(cgraph, j, { GGML_OP_CONT, GGML_OP_UNARY, GGML_OP_MUL }, { j + 2 });
            for (int k = 0; k < cgraph->n_nodes && ok; ++k) {   // the FA output is read only through views by the MUL
                const ggml_tensor * t = cgraph->nodes[k];
                if (k == i || t == mul || ggml_cuda_is_view_or_noop(t)) continue;
                for (int s = 0; s < GGML_MAX_SRC && t->src[s]; ++s) {
                    if (t->src[s] == node || t->src[s]->view_src == node) ok = false;
                }
            }
            bool f16 = false;
            uint16_t * dst16 = nullptr;
            bool store_f32 = true;
            if (ok) {
                dst16 = ggml_cuda_bf16_for_mmb_reader(*cuda_ctx, cgraph, j + 2, mul, &f16);
                store_f32 = !(dst16 && ggml_cuda_mmb_is_bf16_only(*cuda_ctx, mul));
            }
            if (ok) {   // what the kernel writes must not overlap anything it reads. The allocator may hand the gated output
                        // the memory of Q (dead after the FA): harmless when only the 16-bit copy is written
                auto overlap = [](const void * a, size_t na, const void * b, size_t nb) {
                    const uintptr_t x = (uintptr_t) a, y = (uintptr_t) b; return x < y + nb && y < x + na; };
                const ggml_tensor * gs = gate->view_src ? gate->view_src : gate;
                for (const ggml_tensor * r : std::initializer_list<const ggml_tensor *>{ node->src[0], node->src[1], node->src[2], node->src[3], node->src[5], node->src[6], gs }) {
                    if (!r) continue;
                    const ggml_tensor * rr = r->view_src ? r->view_src : r;
                    if (store_f32 && overlap(mul->data, ggml_nbytes(mul), rr->data, ggml_nbytes(rr))) ok = false;
                    if (dst16 && overlap(dst16, (size_t) ggml_nelements(mul) * sizeof(uint16_t), rr->data, ggml_nbytes(rr))) ok = false;
                }
            }
            if (ok) {
#if defined(GGML_USE_HIP)
                if (fa_gate_qsa) {
                    ggml_cuda_flash_attn_ext_qsa_prefill_gated(*cuda_ctx, node, gate, store_f32 ? (float *) mul->data : nullptr, dst16, f16);
                } else
#endif
                {
                    ggml_cuda_fa7_gated(*cuda_ctx, node, gate, store_f32 ? (float *) mul->data : nullptr, dst16, f16);
                }
                return j + 2 - i;
            }
            ggml_cuda_mmb_cache_unproduce(*cuda_ctx, dst16);   // not fused: the gated output is computed (and copied) later
        }
    }

    if (node->op == GGML_OP_CONT && i + 2 < cgraph->n_nodes) {
        ggml_tensor * unary = cgraph->nodes[i + 1];
        ggml_tensor * mul = cgraph->nodes[i + 2];
        const ggml_tensor * gate = node->src[0];
        const ggml_tensor * other = mul->src[0] == unary ? mul->src[1] : mul->src[0];
        const int out_nodes[] = { i + 2 };
        if (unary->op == GGML_OP_UNARY && ggml_get_unary_op(unary) == GGML_UNARY_OP_SIGMOID && mul->op == GGML_OP_MUL &&
                (mul->src[0] == unary || mul->src[1] == unary) && gate->type == GGML_TYPE_F32 && other->type == GGML_TYPE_F32 &&
                gate->nb[0] == sizeof(float) && gate->nb[1] == 2 * gate->ne[0] * sizeof(float) &&
                gate->nb[2] == gate->nb[1] * gate->ne[1] && gate->nb[3] == gate->nb[2] * gate->ne[2] &&
                ggml_is_contiguous(other) && ggml_are_same_shape(node, other) && ggml_are_same_shape(unary, node) &&
                ggml_are_same_shape(mul, other) &&
                ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_CONT, GGML_OP_UNARY, GGML_OP_MUL }, { i + 2 }) &&
                ggml_cuda_check_fusion_memory_ranges(cgraph, i, 3, out_nodes, 1)) {
            bool f16 = false;
            uint16_t * dst16 = ggml_cuda_bf16_for_mmb_reader(*cuda_ctx, cgraph, i + 2, mul, &f16);
            // the gated attention output read only by MMB GEMMs (marked at graph_optimize) keeps only the 16-bit copy
            const bool store_f32 = !(dst16 && ggml_cuda_mmb_is_bf16_only(*cuda_ctx, mul));
            ggml_cuda_op_cont_sigmoid_mul(*cuda_ctx, node, unary, mul, dst16, f16, store_f32);
            return 2;
        }
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SILU }) ||
        ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SIGMOID }) ||
        ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SOFTPLUS })) {
        ggml_cuda_op_unary_mul(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_SQR }, { GGML_UNARY_OP_RELU })) {
        ggml_cuda_op_relu_sqr(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST }, { GGML_UNARY_OP_SIGMOID })) {
        ggml_cuda_op_dsv4_hc_post(*cuda_ctx, cgraph->nodes[i + 3], node, cgraph->nodes[i + 2]);
        return 3;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE }, { GGML_UNARY_OP_TANH })) {
        ggml_cuda_op_softcap(*cuda_ctx, cgraph->nodes[i + 2], node);
        return 2;
    }

    // scale -> silu/sigmoid -> quantized matvec (decode): apply the activation while the matvec quantizes it
    if (node->op == GGML_OP_SCALE && node->type == GGML_TYPE_F32 && i + 2 < cgraph->n_nodes &&
        cgraph->nodes[i + 1]->op == GGML_OP_UNARY &&
        (ggml_get_unary_op(cgraph->nodes[i + 1]) == GGML_UNARY_OP_SILU || ggml_get_unary_op(cgraph->nodes[i + 1]) == GGML_UNARY_OP_SIGMOID) &&
        cgraph->nodes[i + 2]->op == GGML_OP_MUL_MAT && cgraph->nodes[i + 2]->src[1] == cgraph->nodes[i + 1] &&
        cgraph->nodes[i + 1]->src[0] == node && cgraph->nodes[i + 1]->type == GGML_TYPE_F32 && node->src[0]->type == GGML_TYPE_F32 &&
        ggml_is_contiguous(node->src[0]) && ggml_are_same_shape(node->src[0], cgraph->nodes[i + 1]) &&
        ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_MUL_MAT }, { i + 2 }) &&
        ggml_cuda_mul_mat_vec_q_fq_prologue_ok(*cuda_ctx, cgraph->nodes[i + 2], node->src[0])) {
        const int y_op = ggml_get_unary_op(cgraph->nodes[i + 1]) == GGML_UNARY_OP_SILU ? 1 : 2;
        ggml_tensor * mm = cgraph->nodes[i + 2];

        ggml_cuda_mul_mat_vec_q_fq_prologue(*cuda_ctx, mm, node->src[0],
            ggml_get_op_params_f32(node, 0), ggml_get_op_params_f32(node, 1), y_op);
        return 2;
    }

    // GDN gate: ADD(alpha, dt_bias) -> SOFTPLUS -> MUL(., ssm_a) in one kernel
    if (node->op == GGML_OP_ADD && i + 2 < cgraph->n_nodes &&
        ggml_cuda_gdn_gate_fusable(node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]) &&
        ggml_can_fuse(cgraph, i, { GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL })) {
        ggml_cuda_op_gdn_gate(*cuda_ctx, node, cgraph->nodes[i + 2]);
        return 2;
    }

    // scale -> silu/sigmoid (e.g. the qwen4exp hyper-connection low-rank gate: silu(x / hc))
    if (node->op == GGML_OP_SCALE && node->type == GGML_TYPE_F32 && i + 1 < cgraph->n_nodes &&
        cgraph->nodes[i + 1]->op == GGML_OP_UNARY &&
        (ggml_get_unary_op(cgraph->nodes[i + 1]) == GGML_UNARY_OP_SILU || ggml_get_unary_op(cgraph->nodes[i + 1]) == GGML_UNARY_OP_SIGMOID) &&
        cgraph->nodes[i + 1]->type == GGML_TYPE_F32 && node->src[0]->type == GGML_TYPE_F32 &&
        ggml_is_contiguous(node->src[0]) && ggml_is_contiguous(cgraph->nodes[i + 1]) &&
        ggml_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY })) {
        ggml_cuda_op_scale_unary(*cuda_ctx, node, cgraph->nodes[i + 1],
            ggml_cuda_bf16_for_mmb_reader(*cuda_ctx, cgraph, i + 1, cgraph->nodes[i + 1]));
        return 1;
    }

    return 0;
}

// ---------------------------------------------------------------------------------------------------------------------
// Intra-graph concurrency (RDNA3.5 only): run independent work of one layer on a side stream next to the main chain.
// Bit-identical logits (same kernels, same inputs); prefill-sized graphs only (GEMMs with >= 256 rows). Regions:
//   1: GDN z-projection GEMM || beta/alpha GEMM, conv and chunk prep (joined inside the GDN op, before the scan)
//   2: FFN shared expert (gate/up GEMMs, SwiGLU, down GEMM, shared gate) || router, top-k and routed GLU/down
//   4: attention K/V GEMMs, K norm/RoPE and KV-cache stores || Q norm/RoPE

#define GGML_CUDA_PREFETCH_BIG      ((size_t) 4 << 20)
#define GGML_CUDA_PREFETCH_MAX_SEGS 16
#define GGML_CUDA_PREFETCH_BLOCKS   16

struct ggml_cuda_prefetch_args {
    const float4 * p[GGML_CUDA_PREFETCH_MAX_SEGS];
    uint32_t       n[GGML_CUDA_PREFETCH_MAX_SEGS];
    int            nseg;
};

static __global__ void ggml_cuda_prefetch_kernel(const ggml_cuda_prefetch_args args, float * sink) {
    float acc = 0.0f;
    for (int s = 0; s < args.nseg; ++s) {
        const float4 * p = args.p[s];
        for (uint32_t i = blockIdx.x*blockDim.x + threadIdx.x; i < args.n[s]; i += gridDim.x*blockDim.x) {
            const float4 v = p[i];
            acc += (v.x + v.y) + (v.z + v.w);
        }
    }
    if (acc == 1.2345e30f) {
        *sink = acc;
    }
}

static size_t ggml_cuda_prefetch_weight_bytes(const ggml_tensor * node) {
    if ((node->op != GGML_OP_MUL_MAT && node->op != GGML_OP_MUL_MAT_ID) || node->src[0] == nullptr) {
        return 0;
    }
    const ggml_tensor * w = node->src[0];
    if (w->buffer == nullptr || ggml_backend_buffer_get_usage(w->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
        return 0;
    }
    return ggml_nbytes(w);
}

static bool ggml_cuda_prefetch_readable(const ggml_tensor * w, ggml_backend_buffer_type_t buft) {
    return w->data != nullptr && w->buffer->buft == buft && ggml_is_contiguous(w) && (uintptr_t) w->data % sizeof(float4) == 0;
}

struct ggml_cuda_prefetch_plan {
    std::vector<int> start;
    std::vector<int> end;
    std::vector<ggml_cuda_prefetch_args> args;
};

static ggml_cuda_prefetch_plan ggml_cuda_prefetch_build(const ggml_cgraph * cgraph, const int device) {
    ggml_cuda_prefetch_plan plan;
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * n = cgraph->nodes[i];
        if ((n->op == GGML_OP_MUL_MAT    && ggml_nrows(n->src[1]) > 4) ||
            (n->op == GGML_OP_MUL_MAT_ID && n->src[2]->ne[1] > 4)) {
            return plan;
        }
    }
    ggml_backend_buffer_type_t buft = ggml_backend_cuda_buffer_type(device);
    std::vector<int> big;
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * n = cgraph->nodes[i];
        if (n->op == GGML_OP_MUL_MAT_ID || ggml_cuda_prefetch_weight_bytes(n) >= GGML_CUDA_PREFETCH_BIG) {
            big.push_back(i);
        }
    }
    for (size_t b = 0; b < big.size(); ++b) {
        const int s = big[b] + 1;
        const int e = b + 1 < big.size() ? big[b + 1] : cgraph->n_nodes;
        ggml_cuda_prefetch_args a{};
        std::unordered_set<const void *> seen;
        for (int i = s; i < e && a.nseg < GGML_CUDA_PREFETCH_MAX_SEGS; ++i) {
            const size_t bytes = ggml_cuda_prefetch_weight_bytes(cgraph->nodes[i]);
            const ggml_tensor * w = cgraph->nodes[i]->src[0];
            if (bytes < sizeof(float4) || bytes >= GGML_CUDA_PREFETCH_BIG || !ggml_cuda_prefetch_readable(w, buft) ||
                    !seen.insert(w->data).second) {
                continue;
            }
            a.p[a.nseg] = (const float4 *) w->data;
            a.n[a.nseg] = (uint32_t) (bytes / sizeof(float4));
            a.nseg++;
        }
        if (a.nseg > 0) {
            plan.start.push_back(s);
            plan.end.push_back(e);
            plan.args.push_back(a);
        }
    }
    return plan;
}

static void ggml_cuda_ovl_fork(ggml_backend_cuda_context & ctx, const int side) {
    if (ctx.ovl_ev[0] == nullptr) {
        ggml_cuda_set_device(ctx.device);
        CUDA_CHECK(cudaEventCreateWithFlags(&ctx.ovl_ev[0], cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&ctx.ovl_ev[1], cudaEventDisableTiming));
    }
    CUDA_CHECK(cudaEventRecord(ctx.ovl_ev[0], ctx.stream(ctx.device, 0)));
    CUDA_CHECK(cudaStreamWaitEvent(ctx.stream(ctx.device, side), ctx.ovl_ev[0], 0));
    ctx.ovl_open      = true;
    ctx.ovl_side      = side;
    ctx.ovl_slot_mask = 0;
}

// graph_optimize part: find the regions, reorder each into [S][M], keep everything they touch allocated through `end`
static void ggml_cuda_ovl_plan(ggml_backend_cuda_context * ctx, ggml_cgraph * cg, ggml_backend_graph_optimize_params * params) {
    if (params == nullptr || params->add_alloc_dep == nullptr ||
            !GGML_CUDA_CC_IS_RDNA3_5(ggml_cuda_info().devices[ctx->device].cc)) {   // tuned and verified on gfx1151 only
        return;
    }
    auto root = [](const ggml_tensor * t) { return t->view_src ? t->view_src : t; };
    auto name_is = [](const ggml_tensor * t, const char * prefix, const char * sfx) {
        const size_t lp = strlen(prefix);
        return strncmp(t->name, prefix, lp) == 0 && strcmp(t->name + lp, sfx) == 0;
    };
    auto find = [&](int from, int to, const std::function<bool(const ggml_tensor *)> & pred) {
        for (int j = std::max(from, 0); j < std::min(to, cg->n_nodes); ++j) {
            if (pred(cg->nodes[j])) {
                return j;
            }
        }
        return -1;
    };
    struct cand { int a, b; std::vector<const ggml_tensor *> seeds; int kind; bool deferred; };
    std::vector<cand> cands;
    for (int i = 0; i < cg->n_nodes; ++i) {
        const ggml_tensor * t = cg->nodes[i];
        if (t->op != GGML_OP_MUL_MAT || ggml_nrows(t) < 256) {
            continue;   // prefill-sized GEMMs only (rows = tokens)
        }
        const char * sfx = strrchr(t->name, '-');
        if (sfx == nullptr) {
            continue;
        }
        if (name_is(t, "z", sfx)) {
            const int b = find(i + 1, i + 80, [](const ggml_tensor * u) { return u->op == GGML_OP_GATED_DELTA_NET; });
            if (b > i + 1) {
                cands.push_back({ i, b, { t }, 1, true });
            }
        } else if (name_is(t, "ffn_gate", sfx)) {
            const int iu = find(i - 2, i + 4,   [&](const ggml_tensor * u) { return u->op == GGML_OP_MUL_MAT && name_is(u, "ffn_up", sfx); });
            const int ig = find(i + 1, i + 80,  [&](const ggml_tensor * u) { return u->op == GGML_OP_MUL_MAT && name_is(u, "shared_expert_gate", sfx); });
            const int b  = find(i + 1, i + 120, [&](const ggml_tensor * u) { return u->op == GGML_OP_MUL && name_is(u, "ffn_moe_weighted", sfx); });
            // a MUL feeding the weighted node (per-expert down scale) starts the fused weighted reduction that also covers
            // the end node: the group would cross the join
            auto scaled = [&](const ggml_tensor * u) { return u && u->op == GGML_OP_MUL; };
            if (iu >= 0 && ig >= 0 && b >= 0 && ig < b && iu < b && !scaled(cg->nodes[b]->src[0]) && !scaled(cg->nodes[b]->src[1])) {
                cands.push_back({ std::min(i, iu), b, { t, cg->nodes[iu], cg->nodes[ig] }, 2, false });
            }
        } else if (name_is(t, "Vcur", sfx)) {
            const int iq = find(i - 16, i,     [&](const ggml_tensor * u) { return u->op == GGML_OP_MUL_MAT && name_is(u, "Qcur_full", sfx); });
            const int ik = find(i + 1, i + 8,  [&](const ggml_tensor * u) { return u->op == GGML_OP_MUL_MAT && name_is(u, "Kcur", sfx); });
            const int b  = find(i + 1, i + 48, [](const ggml_tensor * u) { return u->op == GGML_OP_FLASH_ATTN_EXT; });
            if (iq >= 0 && ik >= 0 && b >= 0) {
                cands.push_back({ iq + 1, b, { t, cg->nodes[ik] }, 4, false });
            }
        }
    }
    int prev_b = -1;
    for (const cand & c : cands) {
        if (c.a <= prev_b) { continue; }
        std::unordered_set<const ggml_tensor *> S(c.seeds.begin(), c.seeds.end());
        std::unordered_set<const ggml_tensor *> M;
        // tensors outside the region (KV cache, recurrent state) written in place by a node of each side (SET_ROWS, CPY
        // into a view), and the outside roots each side's real ops read: a later reader of such a root has no src edge
        // to its writer, so it joins the writer's side; a write to a root the other side already read is rejected
        std::unordered_set<const ggml_tensor *> WS, WM, RS, RM;
        bool ok = true;
        for (int j = c.a; j < c.b && ok; ++j) {
            const ggml_tensor * n = cg->nodes[j];
            bool reads_s = S.count(n) > 0 || (n->view_src && S.count(n->view_src));
            bool reads_m = false;
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                const ggml_tensor * x = n->src[s];
                if (!x) continue;
                reads_s |= S.count(x) > 0 || S.count(root(x)) > 0 || WS.count(root(x)) > 0;
                reads_m |= M.count(x) > 0 || M.count(root(x)) > 0 || WM.count(root(x)) > 0;
            }
            if (n->view_src) {
                reads_m |= M.count(n->view_src) > 0 || WM.count(n->view_src) > 0;
                reads_s |= WS.count(n->view_src) > 0;
            }
            if (reads_s && reads_m) { ok = false; break; }
            const bool side_s = reads_s;
            (side_s ? S : M).insert(n);
            auto & W = side_s ? WS : WM;
            auto & R = side_s ? RS : RM;
            const bool outside = n->view_src && S.count(n->view_src) == 0 && M.count(n->view_src) == 0;
            if (outside && !ggml_cuda_is_view_or_noop(n)) {
                if ((side_s ? RM : RS).count(n->view_src) > 0) { ok = false; break; }
                W.insert(n->view_src);
            }
            if (ggml_cuda_is_view_or_noop(n)) continue;   // a view reads nothing: its real reader records the root
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                const ggml_tensor * x = n->src[s];
                if (x && S.count(root(x)) == 0 && M.count(root(x)) == 0) R.insert(root(x));
            }
        }
        // M must hold real work, and the S seeds must all be inside the range
        bool m_work = false;
        for (int j = c.a; j < c.b; ++j) if (M.count(cg->nodes[j]) && !ggml_cuda_is_view_or_noop(cg->nodes[j])) m_work = true;
        for (const ggml_tensor * sd : c.seeds) ok = ok && find(c.a, c.b, [&](const ggml_tensor * u) { return u == sd; }) >= 0;
        if (!ok || !m_work) { continue; }
        std::vector<ggml_tensor *> sv, mv;
        for (int j = c.a; j < c.b; ++j) {
            ggml_tensor * n = cg->nodes[j];
            (S.count(n) ? sv : mv).push_back(n);
        }
        if (mv.empty() || sv.empty()) { continue; }
        int k = c.a;
        for (ggml_tensor * n : sv)  cg->nodes[k++] = n;
        for (ggml_tensor * n : mv)  cg->nodes[k++] = n;
        ggml_tensor * end = cg->nodes[c.b];
        for (int j = c.a; j < c.b; ++j) {
            ggml_tensor * n = cg->nodes[j];
            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(root(n)), end);
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                const ggml_tensor * x = n->src[s];
                if (!x) continue;
                const ggml_tensor * r = root(x);
                if (r->op == GGML_OP_NONE && r->buffer != nullptr) continue;   // weights / caches: never reallocated
                params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(r), end);
            }
        }
        ggml_cuda_ovl_region reg;
        reg.s_first = sv.front(); reg.m_first = mv.front(); reg.end = end; reg.kind = c.kind; reg.deferred = c.deferred;
        ctx->ovl_regions[reg.s_first] = reg;
        prev_b = c.b;
    }
}

// GGML_CUDA_OP_PROF=1 (with GGML_CUDA_DISABLE_GRAPHS=1): GPU time of every op (fused groups as one) by an event pair on the
// stream it ran on; after each graph one OPPROF line per label (op + tensor name without the layer suffix) on stderr.
struct ggml_cuda_op_prof {
    std::vector<cudaEvent_t> ev;
    std::vector<std::string> label;
    int n = 0;
};
static bool ggml_cuda_op_prof_enabled() {
    static const bool v = getenv("GGML_CUDA_OP_PROF") && atoi(getenv("GGML_CUDA_OP_PROF")) != 0;
    return v;
}
static ggml_cuda_op_prof & ggml_cuda_op_prof_get() {
    static ggml_cuda_op_prof p;
    return p;
}
static void ggml_cuda_op_prof_begin(cudaStream_t st) {
    auto & p = ggml_cuda_op_prof_get();
    while ((int) p.ev.size() < 2 * (p.n + 1)) {
        cudaEvent_t e;
        CUDA_CHECK(cudaEventCreate(&e));
        p.ev.push_back(e);
    }
    CUDA_CHECK(cudaEventRecord(p.ev[2 * p.n], st));
}
static void ggml_cuda_op_prof_end(cudaStream_t st, const ggml_tensor * node, const int n_fused) {
    auto & p = ggml_cuda_op_prof_get();
    CUDA_CHECK(cudaEventRecord(p.ev[2 * p.n + 1], st));
    std::string name = node->name;
    if (name.rfind("node_", 0) == 0) {
        // unnamed: the first named source (for a matmul the weight), without its blk.N. prefix
        for (int j = 0; j < GGML_MAX_SRC && node->src[j]; ++j) {
            const char * sn = node->src[j]->name;
            if (strncmp(sn, "node_", 5) == 0 || sn[0] == 0) { continue; }
            name = std::string("<") + sn;
            if (name.rfind("<blk.", 0) == 0) {
                const size_t d = name.find(".", 5);
                if (d != std::string::npos) { name = "<" + name.substr(d + 1); }
            }
            break;
        }
    }
    // GGML_CUDA_OP_PROF=2 keeps the layer suffix (per-layer labels)
    static const bool per_layer = atoi(getenv("GGML_CUDA_OP_PROF")) == 2;
    size_t k = name.size();
    while (!per_layer && k > 0 && isdigit((unsigned char) name[k - 1])) { k--; }
    if (!per_layer && k > 0 && k < name.size() && name[k - 1] == '-') { name.resize(k - 1); }
    std::string l = std::string(ggml_op_desc(node)) + " " + name;
    if (n_fused > 0) { l += " +" + std::to_string(n_fused); }
    if ((int) p.label.size() <= p.n) { p.label.resize(p.n + 1); }
    p.label[p.n] = l;
    p.n++;
}
static void ggml_cuda_op_prof_flush(const ggml_cgraph * cgraph) {
    auto & p = ggml_cuda_op_prof_get();
    if (p.n == 0) { return; }
    CUDA_CHECK(cudaDeviceSynchronize());
    std::map<std::string, std::pair<double, int>> agg;
    double tot = 0.0;
    for (int i = 0; i < p.n; ++i) {
        float ms = 0.f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, p.ev[2 * i], p.ev[2 * i + 1]));
        auto & a = agg[p.label[i]];
        a.first += ms; a.second++; tot += ms;
    }
    float wall = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&wall, p.ev[0], p.ev[2 * p.n - 1]));
    fprintf(stderr, "OPPROF_GRAPH nodes %d ops %d sum_ms %.3f wall_ms %.3f\n", cgraph->n_nodes, p.n, tot, wall);
    for (const auto & [l, a] : agg) { fprintf(stderr, "OPPROF %.4f %d %s\n", a.first, a.second, l.c_str()); }
    p.n = 0;
}

static void ggml_cuda_graph_evaluate_and_capture(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, const bool use_cuda_graph, const bool cuda_graph_update_required, const void * graph_key) {
    bool graph_evaluated_or_captured = false;

    // flag used to determine whether it is an integrated_gpu
    const bool integrated            = ggml_cuda_info().devices[cuda_ctx->device].integrated;

    ggml_cuda_stream_context & stream_ctx = cuda_ctx->stream_context();
    bool                         is_concurrent_event_active = false;
    ggml_cuda_concurrent_event * concurrent_event           = nullptr;
    bool                         should_launch_concurrent_events = false;

#if defined(GGML_USE_HIP)
    const uint64_t gqa16_dispatches_before = cuda_ctx->fattn_gqa16_dispatches;
#endif

#ifdef USE_CUDA_GRAPH
    ggml_cuda_graph * graph      = use_cuda_graph ? cuda_ctx->cuda_graph(graph_key) : nullptr;
    const int         chunk_size = ggml_cuda_graph_chunk_size();
    int               chunk_end  = chunk_size;
    size_t            n_chunks   = 0;
#endif // USE_CUDA_GRAPH

    const auto try_launch_concurrent_event = [&](const ggml_tensor * node) {
        if (stream_ctx.concurrent_events.find(node) != stream_ctx.concurrent_events.end()) {
            concurrent_event = &stream_ctx.concurrent_events[node];

            is_concurrent_event_active = true;

            GGML_LOG_DEBUG("Launching %d streams at %s\n", concurrent_event->n_streams, node->name);

            cudaStream_t main_stream = cuda_ctx->stream();  // this should be stream 0
            GGML_ASSERT(cuda_ctx->curr_stream_no == 0);
            CUDA_CHECK(cudaEventRecord(concurrent_event->fork_event, main_stream));

            for (int i = 1; i <= concurrent_event->n_streams; ++i) {
                cudaStream_t stream = cuda_ctx->stream(cuda_ctx->device, i);
                CUDA_CHECK(cudaStreamWaitEvent(stream, concurrent_event->fork_event));
            }
        }
    };


    while (!graph_evaluated_or_captured) {
        // Only perform the graph execution if CUDA graphs are not enabled, or we are capturing the graph.
        // With the use of CUDA graphs, the execution will be performed by the graph launch.
        if (!use_cuda_graph || cuda_graph_update_required) {
            [[maybe_unused]] int prev_i = 0;

            if (stream_ctx.concurrent_events.size() > 0) {
                should_launch_concurrent_events = true;
                for (const auto & [tensor, event] : stream_ctx.concurrent_events) {
                    should_launch_concurrent_events = should_launch_concurrent_events && event.is_valid();
                }
            }

            if (should_launch_concurrent_events) {
                // Restore original node order within each concurrent region to enable fusion within streams

                std::unordered_map<const ggml_tensor *, int> node_to_idx;
                node_to_idx.reserve(cgraph->n_nodes);
                for (int i = 0; i < cgraph->n_nodes; ++i) {
                    node_to_idx[cgraph->nodes[i]] = i;
                }

                for (auto & [fork_node, event] : stream_ctx.concurrent_events) {
                    // Find positions of all nodes from this event in the current graph
                    std::vector<int> positions;
                    positions.reserve(event.original_order.size());

                    bool all_found = true;
                    for (const ggml_tensor * orig_node : event.original_order) {
                        auto it = node_to_idx.find(orig_node);
                        if (it != node_to_idx.end()) {
                            positions.push_back(it->second);
                        } else {
                            all_found = false;
                            break;
                        }
                    }

                    if (!all_found || positions.size() != event.original_order.size()) {
                        continue;
                    }

                    // Sort positions to get contiguous range
                    std::vector<int> sorted_positions = positions;
                    std::sort(sorted_positions.begin(), sorted_positions.end());

                    bool is_contiguous = true;
                    for (size_t i = 1; i < sorted_positions.size(); ++i) {
                        if (sorted_positions[i] != sorted_positions[i-1] + 1) {
                            is_contiguous = false;
                            break;
                        }
                    }

                    if (!is_contiguous) {
                        continue;
                    }

                    // Restore original order at the sorted positions
                    int start_pos = sorted_positions[0];
                    for (size_t i = 0; i < event.original_order.size(); ++i) {
                        cgraph->nodes[start_pos + i] = const_cast<ggml_tensor *>(event.original_order[i]);
                    }
                }
            } else {
                stream_ctx.concurrent_events.clear();
            }

            // intra-graph concurrency regions of this graph as node indices (graph_optimize recorded them by tensor)
            struct ovl_idx { int s, m, e; bool deferred; int side; };
            std::vector<ovl_idx> ovl;
            if (!cuda_ctx->ovl_regions.empty() && !should_launch_concurrent_events) {
                std::unordered_map<const ggml_tensor *, int> pos;
                pos.reserve(cuda_ctx->ovl_regions.size() * 3);
                for (const auto & [k, r] : cuda_ctx->ovl_regions) { pos[r.s_first] = -1; pos[r.m_first] = -1; pos[r.end] = -1; }
                for (int i = 0; i < cgraph->n_nodes; ++i) {
                    auto it = pos.find(cgraph->nodes[i]);
                    if (it != pos.end()) it->second = i;
                }
                for (const auto & [k, r] : cuda_ctx->ovl_regions) {
                    const int is = pos[r.s_first], im = pos[r.m_first], ie = pos[r.end];
                    if (is >= 0 && is < im && im < ie) ovl.push_back({ is, im, ie, r.deferred, r.kind == 2 ? GGML_CUDA_SIDE_STREAM + 1 : GGML_CUDA_SIDE_STREAM });
                }
                std::sort(ovl.begin(), ovl.end(), [](const ovl_idx & x, const ovl_idx & y) { return x.s < y.s; });
                std::vector<ovl_idx> keep;
                for (const ovl_idx & o : ovl) if (keep.empty() || o.s >= keep.back().e) keep.push_back(o);
                ovl.swap(keep);
            }
            size_t ovl_r = 0;
            int ovl_phase = 0, ovl_last = -1, ovl_def_e = -1;
            // called at the top of every node: the previous launch started at ovl_last and covered the nodes up to i - 1
            const auto ovl_step = [&](const int i) {
                if (cuda_ctx->ovl_open && ovl_def_e >= 0 && i > ovl_def_e) { ggml_cuda_ovl_join(*cuda_ctx); ovl_def_e = -1; }
                while (true) {
                    if (ovl_phase == 0) {
                        if (ovl_r >= ovl.size() || i < ovl[ovl_r].s) break;
                        if (i >= ovl[ovl_r].m) { ovl_r++; continue; }   // the S nodes already ran on the main stream
                        ggml_cuda_ovl_join(*cuda_ctx);                  // a deferred join still pending
                        ovl_def_e = -1;
                        ggml_cuda_ovl_fork(*cuda_ctx, ovl[ovl_r].side);
                        cuda_ctx->curr_stream_no = ovl[ovl_r].side;
                        ovl_phase = 1;
                        break;
                    }
                    if (ovl_phase == 1) {
                        if (i < ovl[ovl_r].m) break;
                        if (ovl_last >= 0 && ovl_last < ovl[ovl_r].m && i - 1 >= ovl[ovl_r].m) {   // a fused S group ran M nodes
                            ggml_cuda_ovl_join(*cuda_ctx);
                        }
                        cuda_ctx->curr_stream_no = 0;
                        ovl_phase = 2;
                        continue;
                    }
                    if (i < ovl[ovl_r].e) break;
                    if (ovl_last >= 0 && ovl_last < ovl[ovl_r].e && i - 1 >= ovl[ovl_r].e) {
                        GGML_ABORT("intra-graph concurrency: a fused group crossed the join node %s", cgraph->nodes[ovl[ovl_r].e]->name);
                    }
                    if (ovl[ovl_r].deferred && cuda_ctx->ovl_open) {
                        ovl_def_e = ovl[ovl_r].e;   // the end op joins before it reads S (ggml_cuda_ovl_join)
                    } else {
                        ggml_cuda_ovl_join(*cuda_ctx);
                    }
                    ovl_phase = 0;
                    ovl_r++;
                }
            };

            const bool pf_on = cuda_ctx->weight_prefetch && ovl.empty() && !should_launch_concurrent_events && !is_concurrent_event_active &&
                GGML_CUDA_CC_IS_RDNA3_5(ggml_cuda_info().devices[cuda_ctx->device].cc);
            const ggml_cuda_prefetch_plan pf = pf_on ? ggml_cuda_prefetch_build(cgraph, cuda_ctx->device) : ggml_cuda_prefetch_plan{};
            size_t pf_r = 0;
            bool pf_open = false;
            const auto pf_join = [&]() {
                if (!pf_open) {
                    return;
                }
                CUDA_CHECK(cudaEventRecord(cuda_ctx->pf_ev[1], cuda_ctx->stream(cuda_ctx->device, GGML_CUDA_PREFETCH_STREAM)));
                CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(cuda_ctx->device, 0), cuda_ctx->pf_ev[1], 0));
                pf_open = false;
            };
            const auto pf_step = [&](const int i) {
                for (; pf_r < pf.start.size() && pf.start[pf_r] <= i; ++pf_r) {
                    if (i >= pf.end[pf_r]) {
                        continue;
                    }
                    cudaStream_t side = cuda_ctx->stream(cuda_ctx->device, GGML_CUDA_PREFETCH_STREAM);
                    CUDA_CHECK(cudaEventRecord(cuda_ctx->pf_ev[0], cuda_ctx->stream(cuda_ctx->device, 0)));
                    CUDA_CHECK(cudaStreamWaitEvent(side, cuda_ctx->pf_ev[0], 0));
                    ggml_cuda_prefetch_kernel<<<GGML_CUDA_PREFETCH_BLOCKS, 256, 0, side>>>(pf.args[pf_r], cuda_ctx->pf_sink);
                    CUDA_CHECK(cudaGetLastError());
                    pf_open = true;
                }
            };

            for (int i = 0; i < cgraph->n_nodes; i++) {
                ggml_tensor * node = cgraph->nodes[i];
#ifdef USE_CUDA_GRAPH
                // fused nodes are skipped together, so a cut never splits a fusion
                // a concurrent region must join before its capture can end, an intra-graph overlap region too
                if (use_cuda_graph && chunk_size > 0 && i >= chunk_end && !is_concurrent_event_active &&
                        ovl_phase == 0 && !cuda_ctx->ovl_open) {
                    pf_join();
                    ggml_cuda_graph_launch_chunk(cuda_ctx, graph, n_chunks++);
                    CUDA_CHECK(cudaStreamBeginCapture(cuda_ctx->stream(), cudaStreamCaptureModeRelaxed));
                    chunk_end = i + chunk_size;
                }
#endif // USE_CUDA_GRAPH
                if (!pf.start.empty()) {
                    pf_step(i);
                }
                if (!ovl.empty()) {
                    ovl_step(i);
                }
                if (is_concurrent_event_active) {
                    GGML_ASSERT(concurrent_event);

                    if (node == concurrent_event->join_node) {
                        cuda_ctx->curr_stream_no = 0;
                        for (int i = 1; i <= concurrent_event->n_streams; ++i) {
                            // Wait on join events of forked streams in the main stream
                            CUDA_CHECK(cudaEventRecord(concurrent_event->join_events[i - 1],
                                                       cuda_ctx->stream(cuda_ctx->device, i)));
                            CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(), concurrent_event->join_events[i - 1]));
                        }

                        is_concurrent_event_active = false;
                        concurrent_event           = nullptr;
                    } else {
                        GGML_ASSERT (concurrent_event->stream_mapping.find(node) != concurrent_event->stream_mapping.end());
                        cuda_ctx->curr_stream_no = concurrent_event->stream_mapping[node];
                        GGML_LOG_DEBUG("Setting stream no to %d for node %s\n", cuda_ctx->curr_stream_no, node->name);
                    }
                } else if (i - prev_i > 1) {
                    //the previous node was fused
                    const ggml_tensor * prev_node = cgraph->nodes[i - 1];
                    try_launch_concurrent_event(prev_node);

                    if (is_concurrent_event_active) {
                        cuda_ctx->curr_stream_no = concurrent_event->stream_mapping[node];
                        GGML_LOG_DEBUG("Setting stream no to %d for node %s\n", cuda_ctx->curr_stream_no, node->name);
                    }
                }

                prev_i = i;

                if (ggml_cuda_is_view_or_noop(node)) {
                    continue;
                }

                if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                    continue;
                }

                ovl_last = i;
                const bool op_prof = ggml_cuda_op_prof_enabled() && !use_cuda_graph;
                if (op_prof) { ggml_cuda_op_prof_begin(cuda_ctx->stream()); }
                int nodes_to_skip = ggml_cuda_try_fuse(cuda_ctx, cgraph, i);
                if (op_prof && nodes_to_skip != 0) {
                    ggml_cuda_op_prof_end(cuda_ctx->stream(), node, nodes_to_skip == GGML_CUDA_FUSED_SELF ? 0 : nodes_to_skip);
                }


                if (nodes_to_skip == GGML_CUDA_FUSED_SELF) {
                    continue;
                }
                if (nodes_to_skip != 0) {
#ifdef GGML_CUDA_DEBUG
                    const int last_fused = i + nodes_to_skip;
                    GGML_LOG_INFO("nodes_fused: %d, first: %s (%s), last: %s (%s)\n",
                            nodes_to_skip + 1, ggml_op_name(node->op), node->name,
                            ggml_op_name(cgraph->nodes[last_fused]->op), cgraph->nodes[last_fused]->name);
#endif
                    i += nodes_to_skip;
                    continue;
                }
#ifndef NDEBUG
                // On integrated GPUs (APUs, e.g. RDNA3.5) the scheduler may place a
                // node's output on the host-visible buffer, which the compute path
                // handles. Allow that here, mirroring the src-tensor check below.
                assert(node->buffer->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) ||
                       (integrated && ggml_backend_buft_is_cuda_host(node->buffer->buft)));
                for (int j = 0; j < GGML_MAX_SRC; j++) {
                    if (node->src[j] != nullptr) {
                        assert(node->src[j]->buffer);
                        assert(node->src[j]->buffer->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) ||
                               (integrated && ggml_backend_buft_is_cuda_host(node->src[j]->buffer->buft)));
                    }
                }
#else
                GGML_UNUSED(integrated);
#endif  // NDEBUG

                bool ok = ggml_cuda_compute_forward(*cuda_ctx, node);
                if (!ok) {
                    GGML_LOG_ERROR("%s: op not supported %s (%s)\n", __func__, node->name, ggml_op_name(node->op));
                }
                GGML_ASSERT(ok);
                if (op_prof) { ggml_cuda_op_prof_end(cuda_ctx->stream(), node, 0); }

                if (!is_concurrent_event_active) {
                    try_launch_concurrent_event(node);
               }
            }
            if (!ovl.empty()) {
                ovl_step(cgraph->n_nodes);
                ggml_cuda_ovl_join(*cuda_ctx);
                cuda_ctx->curr_stream_no = 0;
            }
            pf_join();
            if (ggml_cuda_op_prof_enabled() && !use_cuda_graph) { ggml_cuda_op_prof_flush(cgraph); }
        }

#ifdef USE_CUDA_GRAPH
        if (use_cuda_graph && cuda_graph_update_required) { // End CUDA graph capture
            ggml_cuda_graph_launch_chunk(cuda_ctx, graph, n_chunks++);

            // drop the chunks left over from a longer graph
            for (size_t i = n_chunks; i < graph->instances.size(); ++i) {
                CUDA_CHECK(cudaGraphExecDestroy(graph->instances[i]));
            }
            graph->instances.resize(n_chunks);
#if defined(GGML_USE_HIP)
            graph->fattn_gqa16_nodes = cuda_ctx->fattn_gqa16_dispatches - gqa16_dispatches_before;
#endif
            cuda_ctx->graph_captures++;
            graph_evaluated_or_captured = true; // CUDA graph has been captured

            std::lock_guard<std::mutex> lock(ggml_cuda_lock);
            if (ggml_cuda_lock_counter.fetch_sub(1, std::memory_order_relaxed) == 1) {
                ggml_cuda_lock_cv.notify_all();
            }
        } else {
            graph_evaluated_or_captured = true; // ggml graph has been directly evaluated
        }
    }

    if (use_cuda_graph && !cuda_graph_update_required) {
        // the chunks were launched during capture, otherwise launch them here
        for (cudaGraphExec_t instance : graph->instances) {
            CUDA_CHECK(cudaGraphLaunch(instance, cuda_ctx->stream()));
        }
#if defined(GGML_USE_HIP)
        cuda_ctx->fattn_gqa16_replays += graph->fattn_gqa16_nodes;
#endif
        cuda_ctx->graph_replays++;
#else
        GGML_UNUSED(graph_key);
        graph_evaluated_or_captured = true;
#endif  // USE_CUDA_GRAPH
    }
}

#ifdef USE_CUDA_GRAPH
static bool ggml_cuda_graph_set_enabled(ggml_backend_cuda_context * cuda_ctx, const void * graph_key) {
    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);

    static const bool disable_graphs_env = getenv("GGML_CUDA_DISABLE_GRAPHS") != nullptr && atoi(getenv("GGML_CUDA_DISABLE_GRAPHS")) != 0;
    if (disable_graphs_env) {
        graph->disable_due_to_gpu_arch = true;
    }

    if (graph->instances.empty()) {
        if (ggml_cuda_info().devices[cuda_ctx->device].cc < GGML_CUDA_CC_VOLTA) {
            if (!graph->disable_due_to_gpu_arch && ggml_cuda_graph_debug_enabled()) {
                GGML_LOG_DEBUG("%s: disabling CUDA graphs due to GPU architecture\n", __func__);
            }
            graph->disable_due_to_gpu_arch = true;
        }
    }

    return graph->is_enabled();
}
#endif // USE_CUDA_GRAPH

// the marks are keyed by tensor pointer and belong to the graphs graph_optimize last saw. A graph computed without
// that optimize (test-backend-ops, any direct ggml_backend_graph_compute caller) can recycle those addresses, so a
// producer would store BF16 into a tensor of another graph and a plain reader would abort. Fingerprint each optimized
// split and drop the marks when a graph arrives that none of them match; a reused (identical) graph keeps them.
static uint64_t ggml_cuda_graph_sig(const ggml_cgraph * cgraph) {
    // no data pointers: the scheduler allocates after graph_optimize, so they differ between optimize and compute
    uint64_t h = 1469598103934665603ull ^ (uint64_t) cgraph->n_nodes;
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * t = cgraph->nodes[i];
        h = (h ^ (uint64_t) (uintptr_t) t) * 1099511628211ull;
        h = (h ^ (uint64_t) t->op ^ ((uint64_t) t->ne[0] << 8) ^ ((uint64_t) t->ne[1] << 24)) * 1099511628211ull;
        for (int s = 0; s < GGML_MAX_SRC && t->src[s]; ++s) {
            h = (h ^ (uint64_t) (uintptr_t) t->src[s]) * 1099511628211ull;
        }
    }
    return h;
}

static const ggml_tensor * ggml_cuda_q4k_tile_root(const ggml_tensor * x) {
    const ggml_tensor * root = x;
    while (root->view_src != nullptr) {
        root = root->view_src;
    }
    return root;
}

static bool ggml_cuda_q4k_tile_valid_reader(const bool enabled, const ggml_tensor * t, const int s, const ggml_tensor * x) {
    return enabled && s == 0 && t->op == GGML_OP_MUL_MAT &&
           x->type == GGML_TYPE_Q4_K && x->view_src == nullptr &&
           t->src[1] && t->src[1]->type == GGML_TYPE_F32 && t->type == GGML_TYPE_F32 &&
           ggml_is_contiguous(t->src[1]) && ggml_is_contiguous(t) &&
           ggml_get_op_params_i32(t, 1) != GGML_HINT_EXACT_BATCH &&
           ggml_prec_get_src(t, 1) != GGML_PREC_F32 && ggml_prec_get_src(t, 1) != GGML_PREC_BF16;
}

// Read-only scan called under the shared repack lock in graph_compute: collect packed ranges touched by ineligible readers.
static void ggml_cuda_q4k_tile_scan_compute(const ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph,
        std::vector<std::pair<const void *, size_t>> & bad_ranges) {
    const bool enabled = ggml_cuda_mmb_q4k_tile_enabled(ctx);
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * t = cgraph->nodes[i];
        for (int s = 0; s < GGML_MAX_SRC && t->src[s]; ++s) {
            const ggml_tensor * x = t->src[s];
            const ggml_tensor * root = ggml_cuda_q4k_tile_root(x);
            if (!root->buffer || !ggml_backend_buffer_is_cuda(root->buffer) ||
                    ggml_backend_buffer_get_usage(root->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
                continue;
            }
            if (x->type != GGML_TYPE_Q4_K && root->type != GGML_TYPE_Q4_K) {
                continue;
            }
            if (x == root && !ggml_cuda_mmb_q4k_tile_shape_eligible(root)) {
                continue;
            }
            if (ggml_cuda_q4k_tile_valid_reader(enabled, t, s, x)) {
                continue;
            }
            const void * rptr = x->data ? x->data : root->data;
            const size_t rbytes = x->data ? ggml_nbytes(x) : ggml_nbytes(root);
            if (rptr && rbytes > 0 && ggml_cuda_mmb_q4k_tile_overlaps_range(rptr, rbytes)) {
                bad_ranges.emplace_back(rptr, rbytes);
            }
        }
    }
}

// Scan cgraph during graph_optimize: restore and ban packed weights touched by ineligible readers (non-MUL_MAT,
// view/overlap, exact batch, F32/BF16 src1 prec, or a context with tile-repacked Q4_K off), and pack eligible aligned 2D Q4_K weights.
static void ggml_cuda_q4k_tile_scan_optimize(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph) {
    const bool enabled = ggml_cuda_mmb_q4k_tile_enabled(ctx);
    const bool any_packed = ggml_cuda_mmb_q4k_tile_any_packed();
    if (!enabled && !any_packed) {
        return;
    }

    std::unordered_set<const ggml_tensor *> other_use;
    std::unordered_set<const void *> other_use_data;
    std::vector<std::pair<const char *, const char *>> bad_ranges;
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * t = cgraph->nodes[i];
        for (int s = 0; s < GGML_MAX_SRC && t->src[s]; ++s) {
            const ggml_tensor * x = t->src[s];
            const ggml_tensor * root = ggml_cuda_q4k_tile_root(x);
            if (!root->buffer || !ggml_backend_buffer_is_cuda(root->buffer) ||
                    ggml_backend_buffer_get_usage(root->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
                continue;
            }
            if (x->type != GGML_TYPE_Q4_K && root->type != GGML_TYPE_Q4_K) {
                continue;
            }
            if (x == root && !ggml_cuda_mmb_q4k_tile_shape_eligible(root)) {
                continue;
            }
            if (ggml_cuda_q4k_tile_valid_reader(enabled, t, s, x)) {
                continue;
            }
            other_use.insert(root);
            if (root->data) other_use_data.insert(root->data);
            const void * rptr = x->data ? x->data : root->data;
            const size_t rbytes = x->data ? ggml_nbytes(x) : ggml_nbytes(root);
            if (rptr && rbytes > 0) {
                const char * lo = (const char *) rptr;
                bad_ranges.emplace_back(lo, lo + rbytes);
                if (any_packed) {
                    ggml_cuda_mmb_q4k_tile_restore_range(rptr, rbytes, /*ban=*/true);
                }
            }
        }
    }

    if (!enabled) {
        return;
    }

    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * t = cgraph->nodes[i];
        if (t->op != GGML_OP_MUL_MAT || !t->src[0] || t->src[0]->type != GGML_TYPE_Q4_K || t->src[0]->view_src != nullptr) continue;
        const ggml_tensor * w = t->src[0];
        if (!w->data || !w->buffer || !ggml_backend_buffer_is_cuda(w->buffer)) continue;
        if (other_use.count(w) > 0 || other_use_data.count(w->data) > 0) continue;
        const char * lo = (const char *) w->data;
        const char * hi = lo + ggml_nbytes(w);
        bool overlaps_bad = false;
        for (const auto & r : bad_ranges) {
            if (r.first < hi && r.second > lo) { overlaps_bad = true; break; }
        }
        if (overlaps_bad) continue;
        ggml_cuda_mmb_q4k_tile_prepare(ctx, w);
    }
}

static enum ggml_status ggml_backend_cuda_graph_compute(ggml_backend_t backend, ggml_cgraph * cgraph) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    std::shared_lock<std::shared_mutex> repack_lock(ggml_cuda_mmb_repack_mutex());
    auto sync_repack_epoch = [&]() {
        const uint64_t epoch = ggml_cuda_mmb_repack_epoch();
        if (cuda_ctx->repack_epoch != epoch) {
#ifdef USE_CUDA_GRAPH
            if (!cuda_ctx->cuda_graphs.empty()) {
                ggml_cuda_set_device(cuda_ctx->device);
                CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream()));
                cuda_ctx->cuda_graphs.clear();
            }
#endif
            cuda_ctx->q4k_tile_scanned_uids.clear();
            cuda_ctx->repack_epoch = epoch;
        }
    };
    sync_repack_epoch();
    while (ggml_cuda_mmb_q4k_tile_any_packed()) {
        if (cgraph->uid != 0 &&
                std::find(cuda_ctx->q4k_tile_scanned_uids.begin(), cuda_ctx->q4k_tile_scanned_uids.end(), cgraph->uid) != cuda_ctx->q4k_tile_scanned_uids.end()) {
            break;
        }
        std::vector<std::pair<const void *, size_t>> to_restore;
        ggml_cuda_q4k_tile_scan_compute(*cuda_ctx, cgraph, to_restore);
        if (to_restore.empty()) {
            if (cgraph->uid != 0) {
                if (cuda_ctx->q4k_tile_scanned_uids.size() >= 32) {
                    cuda_ctx->q4k_tile_scanned_uids.clear();
                }
                cuda_ctx->q4k_tile_scanned_uids.push_back(cgraph->uid);
            }
            break;
        }
        repack_lock.unlock();
        for (const auto & r : to_restore) {
            ggml_cuda_mmb_q4k_tile_restore_range(r.first, r.second, /*ban=*/true);
        }
        repack_lock.lock();
        sync_repack_epoch();
    }
    if (ggml_cuda_mmb_marks_count(*cuda_ctx) > 0 || !cuda_ctx->ovl_regions.empty()) {
        const uint64_t sig = ggml_cuda_graph_sig(cgraph);
        if (std::find(cuda_ctx->mmb_graph_sigs.begin(), cuda_ctx->mmb_graph_sigs.end(), sig) == cuda_ctx->mmb_graph_sigs.end()) {
            ggml_cuda_mmb_marks_clear(*cuda_ctx);
            cuda_ctx->mmb_graph_sigs.clear();
            cuda_ctx->mmb_res16_pending.clear();
            cuda_ctx->ovl_regions.clear();   // keyed by tensor pointers too: a graph optimize never saw must not inherit them
            cuda_ctx->mmb_first_split = nullptr;
        }
    }
    ggml_cuda_mmb_begin_graph(*cuda_ctx);

    ggml_cuda_set_device(cuda_ctx->device);

    cuda_ctx->topk_counter_next = 0;
    if (cuda_ctx->topk_counter != nullptr) {
        CUDA_CHECK(cudaMemsetAsync(cuda_ctx->topk_counter, 0, cuda_ctx->topk_counter_n * sizeof(unsigned int), cuda_ctx->stream()));
    }

    bool use_cuda_graph             = false;
    bool cuda_graph_update_required = false;
    const void * graph_key = nullptr;

#ifdef USE_CUDA_GRAPH
    graph_key = ggml_cuda_graph_get_key(cgraph);

    ggml_cuda_graph_set_enabled(cuda_ctx, graph_key);

    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);
    if (graph->is_enabled()) {
#if defined(GGML_USE_HIP)
        const bool gqa16_gen_changed = graph->fattn_gqa16_plan_gen != cuda_ctx->fattn_gqa16_plan_gen;
        if (gqa16_gen_changed) {
            graph->fattn_gqa16_plan_gen = cuda_ctx->fattn_gqa16_plan_gen;
            graph->uid = 0;
        }
#else
        const bool gqa16_gen_changed = false;
#endif
        // graph->uid is set only for a compatible graph (see ggml_cuda_graph_update_required), so a reused graph needs no new check
        const bool graph_reused     = !gqa16_gen_changed && cgraph->uid != 0 && cgraph->uid == graph->uid;
        const bool graph_compatible = graph_reused || ggml_cuda_graph_check_compability(cgraph);
        if (graph_compatible) {
            const bool properties_changed = ggml_cuda_graph_update_required(cuda_ctx, cgraph) || gqa16_gen_changed;

            if (!graph->warmup_complete) {
                // Warmup: need at least 2 calls with no property change on the 2nd call
                if (!properties_changed) {
                    graph->warmup_complete = true;
                    if (ggml_cuda_graph_debug_enabled()) {
                        GGML_LOG_DEBUG("%s: CUDA graph warmup complete\n", __func__);
                    }
                    use_cuda_graph = true;
                    cuda_graph_update_required = true;
                }
                // else: properties changed or first call - execute directly (use_cuda_graph stays false)
            } else {
                // Post-warmup: normal CUDA graph operation
                if (properties_changed) {
                    // Properties changed - reset warmup, execute directly until stable again
                    graph->warmup_complete = false;
                    if (ggml_cuda_graph_debug_enabled()) {
                        GGML_LOG_DEBUG("%s: CUDA graph warmup reset\n", __func__);
                    }
                } else {
                    use_cuda_graph = true;
                    cuda_graph_update_required = graph->instances.empty();
                }
            }
        }
    }
#endif // USE_CUDA_GRAPH

    if (use_cuda_graph && cuda_graph_update_required) {
#if defined(GGML_USE_HIP)
        ggml_cuda_fattn_gqa16_preflight(*cuda_ctx, cgraph);
#ifdef USE_CUDA_GRAPH
        if (graph != nullptr) {
            graph->fattn_gqa16_plan_gen = cuda_ctx->fattn_gqa16_plan_gen;
        }
#endif
#endif
        // Start CUDA graph capture
        {
            std::lock_guard<std::mutex> lock(ggml_cuda_lock);
            ggml_cuda_lock_counter.fetch_add(1, std::memory_order_relaxed);
        }

        CUDA_CHECK(cudaStreamBeginCapture(cuda_ctx->stream(), cudaStreamCaptureModeRelaxed));
    }

    ggml_cuda_graph_evaluate_and_capture(cuda_ctx, cgraph, use_cuda_graph, cuda_graph_update_required, graph_key);

    cuda_ctx->mmb_after_compute = true;
    return GGML_STATUS_SUCCESS;
}

static void ggml_backend_cuda_event_record(ggml_backend_t backend, ggml_backend_event_t event) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    CUDA_CHECK(cudaEventRecord((cudaEvent_t)event->context, cuda_ctx->stream()));
}

static void ggml_backend_cuda_event_wait(ggml_backend_t backend, ggml_backend_event_t event) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    if (ggml_backend_is_cuda(backend)) {
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(), (cudaEvent_t)event->context, 0));
    } else {
#if 0
        // untested
        auto wait_fn = [](void * user_data) {
            ggml_backend_event_t event = (ggml_backend_event_t)user_data;
            ggml_backend_event_synchronize(event);
        };

        CUDA_CHECK(cudaLaunchHostFunc(cuda_ctx->stream(), wait_fn, event));
#endif
        GGML_ABORT("fatal error");
    }
}


// true when every use of x, and of the views of x present in this split, is a node of this split graph. The scheduler
// optimizes each split separately and the split graph view shares the full graph's use counts, so a reader that lives
// in a later split (llama-bench's zero-output prefill ubatches place the final get_rows elsewhere) shows up as a use
// count the local scan cannot account for; such a tensor must keep its F32 store.
static bool ggml_cuda_marks_is_view(const ggml_tensor * t) {
    return t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE;
}

static int ggml_cuda_marks_uses(const ggml_cgraph * g, const ggml_tensor * t) {
    const size_t h = ggml_hash_find(&g->visited_hash_set, t);
    return h == GGML_HASHSET_FULL || !ggml_bitset_get(g->visited_hash_set.used, h) ? -1 : g->use_counts[h];
}

// reference counts of one split for ggml_cuda_marks_readers_left, valid while graph_optimize runs on that split
struct ggml_cuda_marks_index {
    const ggml_cgraph * g = nullptr;
    bool built = false;
    std::unordered_map<const ggml_tensor *, int> found;                                // (node, src) refs to x or a view of x
    std::unordered_map<const ggml_tensor *, std::vector<const ggml_tensor *>> views;   // view nodes of x in the split

    void build() {
        built = true;
        found.reserve((size_t) g->n_nodes * 2);
        for (int i = 0; i < g->n_nodes; ++i) {
            const ggml_tensor * t = g->nodes[i];
            if (ggml_cuda_marks_is_view(t) && t->view_src && t->view_src != t) views[t->view_src].push_back(t);
            for (int s = 0; s < GGML_MAX_SRC && t->src[s]; ++s) {
                const ggml_tensor * src = t->src[s];
                ++found[src];
                if (ggml_cuda_marks_is_view(src) && src->view_src && src->view_src != src) ++found[src->view_src];
            }
        }
    }
};
static thread_local ggml_cuda_marks_index * g_marks_index = nullptr;

struct ggml_cuda_marks_index_scope {
    ggml_cuda_marks_index idx;
    explicit ggml_cuda_marks_index_scope(const ggml_cgraph * g) {
        idx.g = g;
        g_marks_index = &idx;
    }
    ~ggml_cuda_marks_index_scope() { g_marks_index = nullptr; }
};

// uses of x (and of its views present in this split) that no node of this split accounts for; -1 when unknown
static int ggml_cuda_marks_readers_left(const ggml_cgraph * g, const ggml_tensor * x) {
    int expected = ggml_cuda_marks_uses(g, x), found = 0;
    if (expected < 0) return -1;
    if (g_marks_index && g_marks_index->g == g) {
        if (!g_marks_index->built) {
            g_marks_index->build();
        }
        const auto iv = g_marks_index->views.find(x);
        if (iv != g_marks_index->views.end()) {
            for (const ggml_tensor * t : iv->second) {
                const int u = ggml_cuda_marks_uses(g, t);
                if (u < 0) return -1;
                expected += u;
            }
        }
        const auto f = g_marks_index->found.find(x);
        return expected - (f == g_marks_index->found.end() ? 0 : f->second);
    }
    for (int i = 0; i < g->n_nodes; ++i) {
        const ggml_tensor * t = g->nodes[i];
        if (t != x && ggml_cuda_marks_is_view(t) && t->view_src == x) {
            const int u = ggml_cuda_marks_uses(g, t);
            if (u < 0) return -1;
            expected += u;
        }
        for (int s = 0; s < GGML_MAX_SRC && t->src[s]; ++s) {
            const ggml_tensor * src = t->src[s];
            if (src == x || (ggml_cuda_marks_is_view(src) && src->view_src == x)) ++found;
        }
    }
    return expected - found;
}

static bool ggml_cuda_marks_readers_local(const ggml_cgraph * g, const ggml_tensor * x) {
    return ggml_cuda_marks_readers_left(g, x) == 0;
}

static void ggml_backend_cuda_graph_optimize(ggml_backend_t backend, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    const ggml_cuda_marks_index_scope marks_index(cgraph);
    {   // marks live for the whole scheduled graph (all splits): clear at the first optimize after a compute, or when the first split repeats
        const void * key = cgraph->n_nodes ? cgraph->nodes[0] : nullptr;
        if (cuda_ctx->mmb_after_compute || cuda_ctx->mmb_first_split == nullptr || key == cuda_ctx->mmb_first_split) { ggml_cuda_mmb_marks_clear(*cuda_ctx); cuda_ctx->ovl_regions.clear(); cuda_ctx->mmb_graph_sigs.clear(); cuda_ctx->mmb_res16_pending.clear(); cuda_ctx->mmb_first_split = key; cuda_ctx->mmb_after_compute = false; }
    }
    // MoE prefill with a sigmoid-gated shared expert (qwen4exp, and any model with the same pattern): the weighted
    // reduction is followed by the shared-expert GEMMs and only then by SIGMOID(gate) -> MUL(shexp, .) -> ADD(moe_out, .).
    // Move the reduction nodes down to just before the SIGMOID so the fusion computes reduction + merge in one kernel.
    // Only done when that fusion can fire (same predicate) and no node in between reads a reduction node or writes
    // (in place / through a view) memory the reduction reads. Runs before allocation, so buffer lifetimes follow the new
    // order. GGML_CUDA_DISABLE_FUSION=1 keeps the original order.
    if (GGML_CUDA_CC_IS_RDNA3_5(ggml_cuda_info().devices[cuda_ctx->device].cc) && ggml_cuda_moe_sgma_enabled()) {
        auto root = [](const ggml_tensor * t) { return t->view_src ? t->view_src : t; };
        // readers of t in this graph (the use-count table is not guaranteed on a split's graph view)
        auto n_uses = [&](const ggml_tensor * t) {
            int c = 0;
            for (int n = 0; n < cgraph->n_nodes; ++n) {
                for (int s = 0; s < GGML_MAX_SRC && cgraph->nodes[n]->src[s]; ++s) {
                    c += cgraph->nodes[n]->src[s] == t;
                }
            }
            return c;
        };
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            if (cgraph->nodes[i]->op != GGML_OP_MUL) continue;
            ggml_cuda_moe_weighted_reduction_match mm;
            if (!ggml_cuda_match_moe_weighted_reduction(cgraph, i, mm) || ggml_nrows(mm.dst) < 512) continue;
            const int cnt = mm.node_count;
            int k = -1;
            for (int n = i + cnt; n + 2 < cgraph->n_nodes && n <= i + cnt + 24; ++n) {
                const ggml_tensor * sig = cgraph->nodes[n], * mul = cgraph->nodes[n + 1], * add = cgraph->nodes[n + 2];
                if (ggml_cuda_moe_sgma_tail(mm, sig, mul, add)) { k = n; break; }
            }
            if (k <= i + cnt) continue;   // not found, or already adjacent
            if (n_uses(mm.dst) != 1 || n_uses(cgraph->nodes[k]) != 1 || n_uses(cgraph->nodes[k + 1]) != 1) continue;
            bool indep = true;
            for (int n = i + cnt; n < k && indep; ++n) {
                const ggml_tensor * t = cgraph->nodes[n];
                for (int r = i; r < i + cnt && indep; ++r) {
                    const ggml_tensor * red = cgraph->nodes[r];
                    for (int s = 0; s < GGML_MAX_SRC && t->src[s] && indep; ++s) {          // t reads a reduction node
                        indep = t->src[s] != red && root(t->src[s]) != red;
                    }
                    for (int s = 0; s < GGML_MAX_SRC && red->src[s] && indep; ++s) {        // t writes what the reduction reads
                        indep = !(t->view_src && root(red->src[s]) == t->view_src) && red->src[s] != t;
                    }
                }
            }
            if (!indep) continue;
            std::rotate(cgraph->nodes + i, cgraph->nodes + i + cnt, cgraph->nodes + k);   // [between][reduction] SIGMOID MUL ADD
            i = k + 2;
        }
    }
    // K-quant matmuls of the same activation (attention Q/K/V) are moved next to the first one, so decode runs them as one
    // grouped matvec (ggml_cuda_mmvq_kq_group / tile-repacked Q4_K group) and small batches (<= 32 rows) share one tile-repacked Q4_K
    // column-scale conversion. Only matmuls whose next node does not read them directly (no bias ADD, scale or GLU fusion
    // to lose), and only across nodes that do not write the activation; runs before allocation.
    if (GGML_CUDA_CC_IS_RDNA3_5(ggml_cuda_info().devices[cuda_ctx->device].cc) && !ggml_cuda_fusion_disabled()) {
        const bool q4k_tile = ggml_cuda_mmb_q4k_tile_enabled(*cuda_ctx);
        auto root = [](const ggml_tensor * t) {
            while (t->view_src) t = t->view_src;
            return t;
        };
        auto next_reads = [&](const int j) {
            int k = j + 1;
            while (k < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[k])) {
                k++;
            }
            for (int s = 0; k < cgraph->n_nodes && s < GGML_MAX_SRC; ++s) {
                if (cgraph->nodes[k]->src[s] == cgraph->nodes[j]) {
                    return true;
                }
            }
            return false;
        };
        auto movable = [&](const ggml_tensor * t, const ggml_tensor * y, const bool multi_row) {
            if (t->op != GGML_OP_MUL_MAT || t->src[1] != y || t->src[2] != nullptr || t->src[0]->op != GGML_OP_NONE ||
                    t->src[0]->view_src != nullptr || t->type != GGML_TYPE_F32) {
                return false;
            }
            if (multi_row) {
                return q4k_tile && ggml_cuda_mmb_q4k_tile_shape_eligible(t->src[0]);
            }
            return ggml_cuda_mmvq_kq_group_type_ok(t->src[0]->type);
        };
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            ggml_tensor * a = cgraph->nodes[i];
            if (a->op != GGML_OP_MUL_MAT || !a->src[1] || a->src[1]->type != GGML_TYPE_F32) {
                continue;
            }
            const int64_t nrows = ggml_nrows(a->src[1]);
            const bool multi_row = nrows > 1 && nrows <= 32;
            if ((nrows != 1 && !multi_row) || !movable(a, a->src[1], multi_row) || next_reads(i)) {
                continue;
            }
            const ggml_tensor * y = a->src[1];
            int pos = i + 1;
            for (int j = i + 1; j < cgraph->n_nodes && j <= i + 64 && pos - i < GGML_CUDA_MMV_GROUP_MAX; ++j) {
                ggml_tensor * t = cgraph->nodes[j];
                if (!ggml_cuda_is_view_or_noop(t) && root(t) == root(y)) {
                    break;
                }
                if (!movable(t, y, multi_row) || next_reads(j)) {
                    continue;
                }
                std::rotate(cgraph->nodes + pos, cgraph->nodes + j, cgraph->nodes + j + 1);
                pos++;
            }
            i = pos - 1;
        }
    }
    // fused norm + multi RoPE: a ROPE (multi) whose input is RMS_NORM -> MUL further up is moved right after the MUL
    // (qwen4exp Q: the K/V GEMMs sit in between), so the three run as one fused kernel. Moving it earlier is safe when
    // none of its sources is computed in between; it runs before allocation.
    {
        for (int ir = 2; ir < cgraph->n_nodes; ++ir) {
            ggml_tensor * r = cgraph->nodes[ir];
            if (r->op != GGML_OP_ROPE || !r->src[0] || r->src[0]->op != GGML_OP_MUL) continue;
            int im = -1;
            for (int k = ir - 1; k >= 1; --k) if (cgraph->nodes[k] == r->src[0]) { im = k; break; }
            if (im < 1 || im + 1 == ir || cgraph->nodes[im - 1]->op != GGML_OP_RMS_NORM) continue;
            if (!ggml_cuda_norm_rope_multi_ok(cgraph->nodes[im - 1], cgraph->nodes[im], r)) continue;
            bool ok = true;
            for (int k = im + 1; k < ir && ok; ++k) {
                const ggml_tensor * t = cgraph->nodes[k];
                for (int s = 0; s < GGML_MAX_SRC && r->src[s]; ++s) {
                    if (r->src[s] == t || r->src[s]->view_src == t) ok = false;
                }
                for (int s = 0; s < GGML_MAX_SRC && t->src[s]; ++s) {   // the MUL must have no other reader in between
                    if (t->src[s] == r->src[0] || t->src[s]->view_src == r->src[0]) ok = false;
                }
            }
            if (!ok) continue;
            std::rotate(cgraph->nodes + im + 1, cgraph->nodes + ir, cgraph->nodes + ir + 1);
        }
    }
    // intra-graph concurrency: reorder the regions first, so every later pass (marks, fusions) sees the final order
    ggml_cuda_ovl_plan(cuda_ctx, cgraph, params);

    {   // HC16: mark tensors whose readers all take the BF16 copy, so their producers skip the F32 store. Only the fused
        // kernels write those copies, so nothing is marked with GGML_CUDA_DISABLE_FUSION (the unfused readers need F32).
        if (GGML_CUDA_CC_IS_RDNA3_5(ggml_cuda_info().devices[cuda_ctx->device].cc) && !ggml_cuda_fusion_disabled()) {
            const int ws = ggml_cuda_info().devices[cuda_ctx->device].warp_size;
            auto reads = [](const ggml_tensor * t, const ggml_tensor * x) { for (int s = 0; s < GGML_MAX_SRC && t->src[s]; ++s) if (t->src[s] == x || t->src[s]->view_src == x) return true; return false; };
            // normalized stream xn: read only by MMB GEMMs (which take the BF16 copy) and by a stream mix that the fused
            // gate mix takes; any other mix falls back to hc_mix_reduce, which reads the F32 xn
            // readers of each tensor (direct, or through a view of it), ascending node index: the nodes reads() accepts
            std::unordered_map<const ggml_tensor *, std::vector<int>> rd;
            std::unordered_map<const ggml_tensor *, int> pos;   // node -> index (the section does not reorder)
            bool indexed = false;
            auto index_graph = [&]() {
                if (indexed) return;
                indexed = true;
                rd.reserve((size_t) cgraph->n_nodes * 2);
                for (int n = 0; n < cgraph->n_nodes; ++n) {
                    const ggml_tensor * t = cgraph->nodes[n];
                    for (int s = 0; s < GGML_MAX_SRC && t->src[s]; ++s) {
                        for (const ggml_tensor * x : {t->src[s], t->src[s]->view_src}) {
                            if (!x) continue;
                            auto & v = rd[x];
                            if (v.empty() || v.back() != n) v.push_back(n);
                        }
                    }
                }
                pos.reserve((size_t) cgraph->n_nodes);
                for (int n = 0; n < cgraph->n_nodes; ++n) pos.emplace(cgraph->nodes[n], n);
            };
            static const std::vector<int> rd_none;
            auto pos_of = [&](const ggml_tensor * x) { index_graph(); const auto it = pos.find(x); return it == pos.end() ? -1 : it->second; };
            auto readers_after = [&](const ggml_tensor * x, int from) -> std::pair<const int *, const int *> {
                index_graph();
                auto it = rd.find(x);
                const std::vector<int> & v = it == rd.end() ? rd_none : it->second;
                const int * b = std::lower_bound(v.data(), v.data() + v.size(), from);
                return {b, v.data() + v.size()};
            };
            auto n_readers = [&](int from, const ggml_tensor * x) { auto r = readers_after(x, from); return (int) (r.second - r.first); };
            for (int i = 0; i < cgraph->n_nodes; ++i) {
                ggml_cuda_hc_combine_norm_args ca;
                if (ggml_cuda_match_hc_combine_norm(cgraph, i, ca, ws, false) <= 0) continue;   // structure only: no data pointers yet
                const ggml_tensor * xn = ca.out_xn;
                if (ggml_nrows(xn) < 512) continue;
                bool ok = true; int nread = 0;
                for (auto rr = readers_after(xn, i + 1); rr.first != rr.second && ok; ++rr.first) {
                    const int n = *rr.first; (void) n;
                    const ggml_tensor * t = cgraph->nodes[n];
                    ++nread;
                    if (t == ca.out_inject) continue;
                    if (t->op == GGML_OP_MUL_MAT && t->src[0]->type != GGML_TYPE_F32 &&
                        ggml_cuda_mmb_supported_mm(*cuda_ctx, t->src[0], t->src[1], t)) continue;
                    if (t->op == GGML_OP_MUL && n >= 2) {
                        const ggml_tensor * g = cgraph->nodes[n - 2];
                        ggml_cuda_hc_mix_args ma, mg;
                        if (ggml_cuda_hc_mix_closed(cgraph, n - 1, ma) > 0 && (ma.xn == t->src[0] || ma.xn == t->src[1]) && (ma.xn == xn || ma.xn->view_src == xn) &&
                            ma.gate == g && ggml_cuda_hc_gate_mix_route(*cuda_ctx, cgraph, n - 2, mg) > 0 &&
                            // the executor's reader rule: one reader in this split and none in another, not an output
                            n_readers(n - 1, g) == 1 && ggml_cuda_marks_readers_local(cgraph, g) && (g->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) continue;
                    }
                    if (t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE) continue;
                    ok = false;
                }
                if (ok && nread > 0 && ggml_cuda_marks_readers_local(cgraph, xn)) ggml_cuda_mmb_mark_bf16_only(*cuda_ctx, xn);
                // F16 BLAS staging: every GEMM that reads xn has F16 weights (the F16 cuBLAS path converts xn per GEMM) and
                // the stream mix gets its gate from an F16 GEMM too. No MMB GEMM reads xn, so nothing reads its BF16 or
                // int8 copy, and the combine + norm writes the RNE F16 copy that those GEMMs read in place of their conversions.
                // an F16-weight inject is fused into the combine + norm (it reads the F32 xn), so it is no BLAS reader
                bool blas = !ca.out_inject || ca.w_inject->type == GGML_TYPE_F16; int nblas = 0;
                for (auto rr = readers_after(xn, i + 1); rr.first != rr.second && blas; ++rr.first) {
                    const int n = *rr.first;
                    const ggml_tensor * t = cgraph->nodes[n];
                    if (t == ca.out_inject) continue;
                    if (t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE) continue;
                    if (t->op == GGML_OP_MUL_MAT && t->src[0]->type == GGML_TYPE_F16 && t->src[0] != xn && t->src[0]->view_src != xn &&
                        (t->src[1] == xn || t->src[1]->view_src == xn)) { ++nblas; continue; }
                    if (t->op == GGML_OP_MUL && n >= 1) {
                        ggml_cuda_hc_mix_args ma;
                        if (ggml_cuda_hc_mix_closed(cgraph, n - 1, ma) > 0 && (ma.xn == xn || ma.xn->view_src == xn) &&
                            ma.gate->op == GGML_OP_MUL_MAT && ma.gate->src[0]->type == GGML_TYPE_F16) continue;
                    }
                    blas = false;
                }
                if (blas && nblas > 0 && (xn->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && ggml_cuda_marks_readers_local(cgraph, xn)) {
                    ggml_cuda_mmb_mark_f16(*cuda_ctx, xn, MMB_F16_BLAS);
                }
            }
            if (ggml_cuda_mmb_blk16()) {   // block_out (attention out-proj / MoE merge) is read only by the fused combine
                // the combine reads a BF16 block_out only at view offset 0 (graph_compute), and only inside its own nodes
                struct blk_use { const ggml_tensor * b; int i0, n; bool offs0; };
                std::vector<blk_use> uses;
                std::vector<const ggml_tensor *> blks;
                for (int i = 0; i < cgraph->n_nodes; ++i) {
                    ggml_cuda_hc_combine_norm_args ca;
                    const int nc = ggml_cuda_match_hc_combine_norm(cgraph, i, ca, ws, false);
                    if (nc <= 0) continue;
                    const ggml_tensor * b = ca.block_out->view_src ? ca.block_out->view_src : ca.block_out;
                    if (std::none_of(uses.begin(), uses.end(), [b](const blk_use & u) { return u.b == b; })) blks.push_back(b);
                    uses.push_back({ b, i, nc, ca.block_out->view_offs == 0 });
                }
                std::vector<std::pair<int, ggml_cuda_moe_weighted_reduction_match>> reds;   // matched once, ascending
                for (int k = 0; k < cgraph->n_nodes && !blks.empty(); ++k) {
                    ggml_cuda_moe_weighted_reduction_match mm;
                    if (cgraph->nodes[k]->op != GGML_OP_MUL) continue;
                    if (ggml_cuda_match_moe_weighted_reduction(cgraph, k, mm)) reds.emplace_back(k, mm);
                }
                for (const ggml_tensor * b : blks) {
                    if (ggml_nrows(b) < 512 || b->ne[0] % 8 != 0) continue;
                    if (std::any_of(uses.begin(), uses.end(), [b](const blk_use & u) { return u.b == b && !u.offs0; })) continue;
                    auto in_combine = [&uses, b](int n) {
                        return std::any_of(uses.begin(), uses.end(), [b, n](const blk_use & u) { return u.b == b && n >= u.i0 && n < u.i0 + u.n; });
                    };
                    bool producer_ok = false;   // only producers that honour a BF16 mark
                    // the F32-weight (f32split / f16hi) and tall IQ4_NL GEMMs always store F32: they cannot honour the mark
                    if (b->op == GGML_OP_MUL_MAT && b->src[0]->type != GGML_TYPE_F32 &&
                        !(b->src[0]->type == GGML_TYPE_IQ4_NL && b->ne[0] <= 384 && b->src[0]->ne[0] >= 4096) &&
                        ggml_cuda_mmb_supported_mm(*cuda_ctx, b->src[0], b->src[1], b)) producer_ok = true;
                    if (!producer_ok) {
                        for (size_t ir = 0; ir < reds.size() && !producer_ok; ++ir) {
                            const int k = reds[ir].first;
                            const ggml_cuda_moe_weighted_reduction_match & mm = reds[ir].second;
                            if (mm.dst == b) producer_ok = true;
                            else if (k + mm.node_count < cgraph->n_nodes &&
                                     cgraph->nodes[k + mm.node_count] == b && b->op == GGML_OP_ADD &&
                                     ggml_node_has_n_uses(cgraph, k + mm.node_count - 1, 1) &&
                                     (b->src[0] == mm.dst || b->src[1] == mm.dst)) producer_ok = true;
                        }
                    }
                    if (!producer_ok) continue;
                    int bi = -1;
                    bi = pos_of(b);
                    if (bi < 0) continue;
                    // readers: nodes of a combine on b, directly or through views / reshapes of it
                    int nread = 0;
                    std::function<bool(const ggml_tensor *, int)> readers_ok = [&](const ggml_tensor * x, int xi) {
                        for (auto rr = readers_after(x, xi + 1); rr.first != rr.second; ++rr.first) {
                            const int n = *rr.first;
                            const ggml_tensor * t = cgraph->nodes[n];
                            ++nread;
                            if (t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE) {
                                if (!readers_ok(t, n)) return false;
                                continue;
                            }
                            if ((t->op == GGML_OP_REPEAT || t->op == GGML_OP_MUL || t->op == GGML_OP_ADD) && in_combine(n)) continue;
                            return false;
                        }
                        return true;
                    };
                    const bool ok = readers_ok(b, bi);
                    if (ok && nread > 0 && ggml_cuda_marks_readers_local(cgraph, b)) ggml_cuda_mmb_mark_bf16_only(*cuda_ctx, b);
                }
            }
            if (ggml_cuda_mmb_res16()) {   // residual stream: the only readers are the fused norm and the next combine
                // the combine reads a BF16 residual and writes a BF16 out_res only at view offset 0 (graph_compute): a
                // combine on an offset view takes no part, so the residual it touches keeps its F32 store
                struct hc_comb { const ggml_tensor * res, * out; int i0, n; };
                std::vector<hc_comb> comb;
                for (int i = 0; i < cgraph->n_nodes; ++i) {
                    ggml_cuda_hc_combine_norm_args ca;
                    const int nc = ggml_cuda_match_hc_combine_norm(cgraph, i, ca, ws, false);
                    if (nc > 0 && ca.residual->view_offs == 0 && ca.out_res->view_offs == 0) comb.push_back({ ca.residual, ca.out_res, i, nc });
                }
                auto is_next_combine = [&comb](const ggml_tensor * r, const ggml_tensor * t) {
                    for (const auto & d : comb) {
                        const ggml_tensor * dr = d.res->view_src ? d.res->view_src : d.res;
                        if (dr == r && d.out == t) return true;
                    }
                    return false;
                };
                // The scheduler cuts a split wherever the input count runs out (GGML_SCHED_MAX_SPLIT_INPUTS), so a
                // residual's next combine can land in a later split. Every split is optimized before any is computed
                // and the marks live for the whole graph, so finish the reader check here instead of dropping the
                // mark: otherwise precision depends on where the cuts fall (e.g. QSA fast vs full re-pool inputs).
                // Only the next fused combine may read it across a cut; a reader on another backend is never seen,
                // so its residual stays F32.
                auto & pending = cuda_ctx->mmb_res16_pending;
                for (auto it = pending.begin(); it != pending.end(); ) {
                    const ggml_tensor * r = it->first;
                    int left = it->second;
                    bool ok = true;
                    for (int n = 0; n < cgraph->n_nodes && ok; ++n) {
                        const ggml_tensor * t = cgraph->nodes[n];
                        const bool view_of_r = t != r && ggml_cuda_marks_is_view(t) && t->view_src == r;
                        if (view_of_r) {
                            const int u = ggml_cuda_marks_uses(cgraph, t);
                            if (u < 0) { ok = false; break; }
                            left += u;
                        }
                        for (int s = 0; s < GGML_MAX_SRC && t->src[s]; ++s) {
                            const ggml_tensor * src = t->src[s];
                            if (src != r && !(ggml_cuda_marks_is_view(src) && src->view_src == r)) continue;
                            --left;
                            if (view_of_r && (t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE)) continue;
                            if (!is_next_combine(r, t)) ok = false;
                        }
                    }
                    if (!ok || left < 0) { it = pending.erase(it); continue; }
                    if (left == 0) { ggml_cuda_mmb_mark_bf16_only(*cuda_ctx, r); it = pending.erase(it); continue; }
                    it->second = left;
                    ++it;
                }
                for (const auto & c : comb) {
                    const ggml_tensor * r = c.out;
                    if (ggml_nrows(r) < 512) continue;
                    int ri = -1;
                    ri = pos_of(r);
                    if (ri < 0) continue;
                    bool ok = true; int nread = 0;
                    for (auto rr = readers_after(r, ri + 1); rr.first != rr.second && ok; ++rr.first) {
                        const int n = *rr.first; (void) n;
                        const ggml_tensor * t = cgraph->nodes[n];
                        ++nread;
                        if (t->op == GGML_OP_RMS_NORM && n >= c.i0 && n < c.i0 + c.n) continue;   // the combine's own norm
                        if (t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE) continue;
                        if (is_next_combine(r, t)) continue;
                        ok = false;
                    }
                    if (!ok) continue;
                    const int left = ggml_cuda_marks_readers_left(cgraph, r);
                    if (left == 0 && nread > 0) ggml_cuda_mmb_mark_bf16_only(*cuda_ctx, r);
                    else if (left > 0) pending[r] = left;
                }
            }
            for (int i = 0; i < cgraph->n_nodes; ++i) {   // fused stream mix output read only by MMB GEMMs
                ggml_cuda_hc_mix_args ma;
                if (ggml_cuda_hc_mix_closed(cgraph, i, ma) <= 0 || !ma.dst) continue;
                const ggml_tensor * d = ma.dst;
                if (ggml_nrows(d) < 512) continue;
                bool ok = true; int nread = 0;
                for (auto rr = readers_after(d, i + 1); rr.first != rr.second && ok; ++rr.first) {
                    const int n = *rr.first; (void) n;
                    const ggml_tensor * t = cgraph->nodes[n];
                    ++nread;
                    if (t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE) continue;
                    if (t->op == GGML_OP_MUL_MAT && t->src[0]->type != GGML_TYPE_F32 &&
                        ggml_cuda_mmb_supported_mm(*cuda_ctx, t->src[0], t->src[1], t)) continue;
                    ok = false;
                }
                if (ok && nread > 0 && ggml_cuda_marks_readers_local(cgraph, d)) ggml_cuda_mmb_mark_bf16_only(*cuda_ctx, d);
            }
            for (int i = 0; i + 2 < cgraph->n_nodes; ++i) {   // gated attention output CONT -> SIGMOID -> MUL
                const ggml_tensor * c = cgraph->nodes[i], * u = cgraph->nodes[i + 1], * d = cgraph->nodes[i + 2];  // read only by MMB GEMMs (wo)
                if (c->op != GGML_OP_CONT || u->op != GGML_OP_UNARY || ggml_get_unary_op(u) != GGML_UNARY_OP_SIGMOID || u->src[0] != c ||
                    d->op != GGML_OP_MUL || (d->src[0] != u && d->src[1] != u) || d->type != GGML_TYPE_F32 || ggml_nrows(d) < 512 ||
                    (d->flags & GGML_TENSOR_FLAG_OUTPUT)) continue;
                bool ok = true; int nread = 0;
                for (auto rr = readers_after(d, i + 3); rr.first != rr.second && ok; ++rr.first) {
                    const int n = *rr.first; (void) n;
                    const ggml_tensor * t = cgraph->nodes[n];
                    ++nread;
                    if (t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE) continue;
                    if (t->op == GGML_OP_MUL_MAT && t->src[0]->type != GGML_TYPE_F32 &&
                        ggml_cuda_mmb_supported_mm(*cuda_ctx, t->src[0], t->src[1], t)) continue;
                    ok = false;
                }
                if (ok && nread > 0 && ggml_cuda_marks_readers_local(cgraph, d)) ggml_cuda_mmb_mark_bf16_only(*cuda_ctx, d);
            }
            for (int i = 0; i < cgraph->n_nodes; ++i) {   // gated norm of a GDN output read only by MMB GEMMs (ssm_out): the
                ggml_cuda_norm_gated_match m;                 // chunked scan epilogue then stores only the BF16 copy
                if (ggml_cuda_norm_gated_match_at(cgraph, i, m) <= 0 || !m.dst || !m.x) continue;
                const ggml_tensor * xs = m.x->view_src;
                if (!xs || xs->op != GGML_OP_GATED_DELTA_NET) continue;
                const ggml_tensor * d = m.dst;
                if (ggml_nrows(d) < 512) continue;
                bool ok = true; int nread = 0;
                for (auto rr = readers_after(d, i + 1); rr.first != rr.second && ok; ++rr.first) {
                    const int n = *rr.first; (void) n;
                    const ggml_tensor * t = cgraph->nodes[n];
                    ++nread;
                    if (t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE) continue;
                    if (t->op == GGML_OP_MUL_MAT && t->src[0]->type != GGML_TYPE_F32 &&
                        ggml_cuda_mmb_supported_mm(*cuda_ctx, t->src[0], t->src[1], t)) continue;
                    ok = false;
                }
                if (ok && nread > 0 && ggml_cuda_marks_readers_local(cgraph, d)) ggml_cuda_mmb_mark_bf16_only(*cuda_ctx, d);
            }
            for (int i = 0; i < cgraph->n_nodes; ++i) {   // BF16 z: z of a GDN gated norm that the v2 scan epilogue reads:
                ggml_cuda_norm_gated_match m;                 // its MMB GEMM stores BF16 only (half the z write + read)
                const int sk = ggml_cuda_norm_gated_match_at(cgraph, i, m);
                if (sk <= 0 || !m.z || !m.x || m.pre >= 0 || m.staged) continue;
                const ggml_tensor * g = m.x->view_src;
                if (!g || !ggml_cuda_gdn_z16_ok(g)) continue;
                const ggml_tensor * zt = m.z->view_src ? m.z->view_src : m.z;
                // an F32-weight GEMM (f32split / f16hi) always stores F32: it cannot honour the mark
                if (zt->op != GGML_OP_MUL_MAT || zt->type != GGML_TYPE_F32 || zt->src[0]->type == GGML_TYPE_F32 || !ggml_is_contiguous(zt) || zt->ne[0] % 8 != 0 ||
                    ggml_nelements(zt) != ggml_nelements(m.z) || (zt->flags & GGML_TENSOR_FLAG_OUTPUT) ||
                    !ggml_cuda_mmb_supported_mm(*cuda_ctx, zt->src[0], zt->src[1], zt)) continue;
                int zi = -1;
                for (int k = 0; k < i; ++k) if (cgraph->nodes[k] == zt) { zi = k; break; }
                if (zi < 0) continue;
                bool ok = true; int nread = 0;   // readers: views only, and the SIGMOID of this gated norm
                for (auto rr = readers_after(zt, zi + 1); rr.first != rr.second && ok; ++rr.first) {
                    const int n = *rr.first; (void) n;
                    const ggml_tensor * t = cgraph->nodes[n];
                    ++nread;
                    if (t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE) continue;
                    if (n > i && n < i + sk && t->op == GGML_OP_UNARY && ggml_get_unary_op(t) == GGML_UNARY_OP_SIGMOID) continue;
                    ok = false;
                }
                if (ok && nread > 0 && ggml_cuda_marks_readers_local(cgraph, zt)) ggml_cuda_mmb_mark_bf16_only(*cuda_ctx, zt);
            }
            // HC gate GEMM read only by the stream mix right after it. If the fused gate mix refuses, hc_mix_reduce reads the F32
            // gate unless it finds BF16 copies of both inputs. So drop the F32 output only when both copies are expected: this
            // GEMM's gate copy, and the xn copy from the last combine-norm. A layer-0 mix has no combine-norm and keeps the F32 gate.
            const ggml_tensor * cn_xn = nullptr;
            for (int i = 0; i < cgraph->n_nodes; ++i) {
                ggml_cuda_hc_combine_norm_args ca;
                if (ggml_cuda_match_hc_combine_norm(cgraph, i, ca, ws, false) > 0) cn_xn = ca.out_xn;
                const ggml_tensor * t = cgraph->nodes[i];
                if (t->op != GGML_OP_MUL_MAT || t->src[0]->ne[0] != 320 || t->src[0]->ne[1] != 10240 || !ggml_cuda_mmb_supported_mm(*cuda_ctx, t->src[0], t->src[1], t)) continue;
                bool ok = true; int nread = 0;
                for (auto rr = readers_after(t, i + 1); rr.first != rr.second && ok; ++rr.first) {
                    const int n = *rr.first; (void) n;
                    const ggml_tensor * u = cgraph->nodes[n];
                    ++nread;
                    if (n == i + 1 && cn_xn && u->op == GGML_OP_UNARY && ggml_get_unary_op(u) == GGML_UNARY_OP_SIGMOID) {
                        ggml_cuda_hc_mix_args ma;
                        if (ggml_cuda_hc_mix_closed(cgraph, n, ma) > 0 && ma.gate == t && (ma.xn == cn_xn || ma.xn->view_src == cn_xn)) continue;
                    }
                    ok = false;
                }
                if (ok && nread > 0 && ggml_cuda_marks_readers_local(cgraph, t)) ggml_cuda_mmb_mark_bf16_only(*cuda_ctx, t);
            }
            if (ggml_cuda_mmb_down16()) {   // IQ4_NL routed down GEMM read only by the weighted reduction keeps BF16 outputs
                for (int i = 0; i < cgraph->n_nodes; ++i) {
                    ggml_cuda_moe_weighted_reduction_match match;
                    if (!ggml_cuda_match_moe_weighted_reduction(cgraph, i, match)) continue;
                    const ggml_tensor * ex = match.experts;
                    if (ex->op != GGML_OP_MUL_MAT_ID || ex->type != GGML_TYPE_F32 || ex->ne[0] % 8 != 0 || ggml_nrows(ex) < 512) continue;
                    int xi = -1;
                    for (int k = 0; k < i; ++k) { if (cgraph->nodes[k] == ex) { xi = k; break; } }
                    if (xi < 0) continue;
                    if (!ggml_cuda_mmb_supported_mmid(*cuda_ctx, ex->src[0], ex->src[1], ex->src[2], const_cast<ggml_tensor *>(ex))) continue;
                    if (ex->src[0]->type != GGML_TYPE_IQ4_NL) {   // IQ4_NL validated; Q5_1/Q8_0 down experts keep BF16 outputs (f16-precision path, gufo parity)
                        if (ex->src[0]->type != GGML_TYPE_Q5_1 && ex->src[0]->type != GGML_TYPE_Q8_0) continue;
                    }
                    if (!ggml_node_has_n_uses(cgraph, xi, 1)) continue;
                    if (ggml_cuda_marks_readers_local(cgraph, ex)) ggml_cuda_mmb_mark_bf16_only(*cuda_ctx, ex);
                }
            }
            if (ggml_cuda_mmb_res16()) {   // 16-bit residual stream: producer and consumer on different buffers
                for (int i = 0; i < cgraph->n_nodes; ++i) {
                    ggml_cuda_hc_combine_norm_args ca;
                    if (ggml_cuda_match_hc_combine_norm(cgraph, i, ca, ws, false) <= 0) continue;
                    ggml_tensor * rr = const_cast<ggml_tensor *>(ca.residual->view_src ? ca.residual->view_src : ca.residual);
                    params->add_alloc_dep(params->user_data, rr, ca.out_res);
                    params->add_alloc_dep(params->user_data, rr, ca.out_xn);
                }
            }
        }
    }
    {   // BF16 shadow copies of eligible dense weights, and the fused gate/up GEMM: its inputs stay allocated through the
        // GLU output, and a GLU read only by a supported routed GEMM keeps the BF16 epilogue copy instead of the F32 output
        auto reads = [](const ggml_tensor * t, const ggml_tensor * x) { for (int s = 0; s < GGML_MAX_SRC && t->src[s]; ++s) if (t->src[s] == x || t->src[s]->view_src == x) return true; return false; };
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            const ggml_tensor * t = cgraph->nodes[i];
            if (t->op == GGML_OP_MUL_MAT && (t->src[0]->type == GGML_TYPE_IQ4_NL || t->src[0]->type == GGML_TYPE_Q6_K || t->src[0]->type == GGML_TYPE_Q8_0 || t->src[0]->type == GGML_TYPE_F32) && ggml_cuda_mmb_supported_mm(*cuda_ctx, t->src[0], t->src[1], t)) ggml_cuda_mmb_shadow_prepare(*cuda_ctx, t->src[0]);
        }
        {   // MMB_DOWN_R2: repacked shadow of Q5_1 routed-down experts (device memory only); a GLU input is a gate/up,
            // whose fused GLU kernels read the plain Q5_1 layout
            std::unordered_set<const ggml_tensor *> glu_in;
            for (int i = 0; i < cgraph->n_nodes; ++i) {
                const ggml_tensor * t = cgraph->nodes[i];
                if (t->op != GGML_OP_GLU) continue;
                for (int s = 0; s < 2; ++s) {
                    const ggml_tensor * x = t->src[s];
                    if (x && x->op == GGML_OP_ADD_ID) x = x->src[0];   // expert bias between the GEMM and the GLU
                    if (x) glu_in.insert(x);
                }
            }
            for (int i = 0; i < cgraph->n_nodes; ++i) {
                const ggml_tensor * t = cgraph->nodes[i];
                // src1 [K, 1, T] is the broadcast gate/up input (also when a bias ADD_ID sits before the GLU); a down reads n_used rows
                if (t->op == GGML_OP_MUL_MAT_ID && t->src[0]->type == GGML_TYPE_Q5_1 && glu_in.count(t) == 0 && t->src[1]->ne[1] != 1 &&
                        t->src[0]->buffer && ggml_backend_buffer_is_cuda(t->src[0]->buffer)) ggml_cuda_mmb_down_r2_prepare(*cuda_ctx, t->src[0]);
                if (t->op == GGML_OP_MUL_MAT_ID && (t->src[0]->type == GGML_TYPE_Q4_K || t->src[0]->type == GGML_TYPE_Q6_K) && glu_in.count(t) == 0 && t->src[1]->ne[1] != 1 &&
                        t->src[0]->buffer && ggml_backend_buffer_is_cuda(t->src[0]->buffer) && ggml_cuda_mmb_down_g2_wanted(*cuda_ctx, t)) {
                    ggml_cuda_mmb_down_g2_prepare(*cuda_ctx, t->src[0]);
                }
            }
        }
        {   // MMB_DENSE_R2: in-place tile repack of dense Q8_0 weights whose only readers in this graph are MUL_MAT src0
            std::unordered_set<const ggml_tensor *> other_use;
            for (int i = 0; i < cgraph->n_nodes; ++i) {
                const ggml_tensor * t = cgraph->nodes[i];
                for (int s = 0; s < GGML_MAX_SRC && t->src[s]; ++s) {
                    const ggml_tensor * x = t->src[s];
                    if (x->type != GGML_TYPE_Q8_0) continue;
                    // the packed fallback (mul_mat_dq) takes a contiguous F32 src1 only
                    const bool mm_ok = s == 0 && t->op == GGML_OP_MUL_MAT && t->src[1] && t->src[1]->type == GGML_TYPE_F32 &&
                        ggml_is_contiguous(t->src[1]) && ggml_is_contiguous(t);
                    if (!mm_ok) other_use.insert(x->view_src ? x->view_src : x);
                    if (x->view_src) other_use.insert(x->view_src);
                }
            }
            for (int i = 0; i < cgraph->n_nodes; ++i) {
                const ggml_tensor * t = cgraph->nodes[i];
                if (t->op == GGML_OP_MUL_MAT && t->src[0]->type == GGML_TYPE_Q8_0 && t->src[0]->view_src == nullptr &&
                        t->src[0]->buffer && ggml_backend_buffer_is_cuda(t->src[0]->buffer) &&   // device memory only, never a mapped file
                        other_use.count(t->src[0]) == 0) ggml_cuda_mmb_dense_r2_prepare(*cuda_ctx, t->src[0]);
            }
        }
        ggml_cuda_q4k_tile_scan_optimize(*cuda_ctx, cgraph);
        {   // dense F16 (after the repack above): mark the tensors a dense-r2 GEMM reads, so their producers write the F16
            // copy. ONLY: no reader may want the BF16 copy (the readers are dense-r2 GEMMs and F32 readers: F32-weight
            // MUL_MATs, which read the F32 data, and non-GEMM ops), so the producer
            // skips it. The F32 store is governed by the BF16-only marks as before. MUL_MAT(_ID)s and MULs (the HC stream
            // mix finds BF16 copies through ggml_cuda_mmb_cache_lookup) count as BF16 readers.
            std::unordered_map<const ggml_tensor *, int> want;
            std::vector<int> reader_bits(cgraph->n_nodes, 0);
            for (int i = 0; i < cgraph->n_nodes; ++i) {
                const ggml_tensor * t = cgraph->nodes[i];
                if (ggml_cuda_is_view_or_noop(t)) continue;
                const int k = ggml_cuda_mmb_f16_reader(*cuda_ctx, t);
                reader_bits[i] = k;
                if (k && t->src[0] && t->src[1]) {
                    const ggml_tensor * x = t->src[1]->view_src ? t->src[1]->view_src : t->src[1];
                    want[x] |= k;
                }
            }
            std::unordered_set<const ggml_tensor *> bf16_reader;
            for (int i = 0; i < cgraph->n_nodes && !want.empty(); ++i) {
                const ggml_tensor * t = cgraph->nodes[i];
                if (ggml_cuda_is_view_or_noop(t)) continue;
                const bool may_bf16 = t->op == GGML_OP_MUL_MAT_ID || t->op == GGML_OP_MUL ||
                    (t->op == GGML_OP_MUL_MAT && (!t->src[0] || t->src[0]->type != GGML_TYPE_F32));
                for (int s = 0; s < GGML_MAX_SRC && t->src[s] && may_bf16; ++s) {
                    if (s == 1 && reader_bits[i]) continue;
                    bf16_reader.insert(t->src[s]->view_src ? t->src[s]->view_src : t->src[s]);
                }
            }
            for (const auto & w : want) {
                int bits = MMB_F16_WANT;
                if (bf16_reader.count(w.first) == 0 && (w.first->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                    ggml_cuda_marks_readers_local(cgraph, w.first)) bits |= MMB_F16_ONLY;
                ggml_cuda_mmb_mark_f16(*cuda_ctx, w.first, bits);
            }
        }
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            const ggml_tensor * glu = cgraph->nodes[i];
            if (glu->op != GGML_OP_GLU || !glu->src[0] || !glu->src[1] || glu->src[0]->op != GGML_OP_MUL_MAT_ID) continue;
            // MMB_GLU_R2: in-place G2 repack of the Q4_K pair, already in the first graph that has it (the warmup), so the
            // first prefill does not pay for it
            if (glu->src[0]->src[0]->buffer && ggml_backend_buffer_is_cuda(glu->src[0]->src[0]->buffer) &&
                    glu->src[1]->src[0]->buffer && ggml_backend_buffer_is_cuda(glu->src[1]->src[0]->buffer) &&
                    ggml_cuda_mmb_glu_r2_wanted(*cuda_ctx, glu->src[0]->src[0], glu->src[1]->src[0], glu->src[0]->src[1], glu->src[0]->src[2], glu)) {
                ggml_cuda_mmb_glu_r2_prepare(*cuda_ctx, glu->src[0]->src[0], glu->src[1]->src[0]);
            }
            if (!ggml_cuda_mmb_supported_glu(*cuda_ctx, glu->src[0]->src[0], glu->src[1]->src[0], glu->src[0]->src[1], glu->src[0]->src[2], glu)) continue;
            for (const auto * input : {glu->src[0]->src[0], glu->src[1]->src[0], glu->src[0]->src[1], glu->src[0]->src[2], glu->src[0], glu->src[1]}) {
                auto * root = const_cast<ggml_tensor *>(input->view_src ? input->view_src : input);
                params->add_alloc_dep(params->user_data, root, const_cast<ggml_tensor *>(glu));
            }
            bool ok = true; int nread = 0;
            for (int n = i + 1; n < cgraph->n_nodes && ok; ++n) {
                const ggml_tensor * t = cgraph->nodes[n];
                if (!reads(t, glu)) continue;
                ++nread;
                if (t->op == GGML_OP_MUL_MAT_ID && t->src[1] == glu && ggml_cuda_mmb_supported_mmid(*cuda_ctx, t->src[0], t->src[1], t->src[2], t)) continue;
                ok = false;
            }
            if (ok && nread > 0 && ggml_cuda_marks_readers_local(cgraph, glu)) ggml_cuda_mmb_mark_bf16_only(*cuda_ctx, glu);
        }
    }

    const bool disable_fusion = ggml_cuda_fusion_disabled();

    auto add_alloc_deps = [&](size_t start, size_t last_node) {
        // last_node is the inclusive index of the final group node.
        for (size_t i = start; i < last_node; ++i) {
            params->add_alloc_dep(params->user_data, cgraph->nodes[i], cgraph->nodes[last_node]);

            for (int j = 0; j < GGML_MAX_SRC; ++j) {
                if (cgraph->nodes[i]->src[j]) {
                    params->add_alloc_dep(params->user_data, cgraph->nodes[i]->src[j], cgraph->nodes[last_node]);
                }
            }
        }
    };

    if (!disable_fusion) {
        // add alloc deps for performance positive fusions. This may increase the overall compute buffer size.
        // TODO: consolidate fusion paths in graph_optimize and graph_compute
        ggml_cuda_set_device(cuda_ctx->device);
        // nodes inside an intra-graph concurrency region (planned above, with its alloc deps) must not be reordered
        std::vector<char> in_ovl(cgraph->n_nodes, 0);
        for (int k = 0; k < cgraph->n_nodes && !cuda_ctx->ovl_regions.empty(); ++k) {
            auto it = cuda_ctx->ovl_regions.find(cgraph->nodes[k]);
            if (it == cuda_ctx->ovl_regions.end()) continue;
            for (int e = k; e < cgraph->n_nodes; ++e) {
                in_ovl[e] = 1;
                if (cgraph->nodes[e] == it->second.end) break;
            }
        }
        for (int i = 0; i + 5 < cgraph->n_nodes; ++i) {
            if (cgraph->nodes[i]->op != GGML_OP_MUL_MAT_ID) {
                continue;
            }
            for (int j = i + 3; j + 2 < cgraph->n_nodes; ++j) {
                if (cgraph->nodes[j]->op == GGML_OP_MUL_MAT_ID && cgraph->nodes[j + 1]->op == GGML_OP_MUL_MAT_ID) {
                    break;
                }
                if (cgraph->nodes[j]->op != GGML_OP_MUL_MAT || !ggml_cuda_match_shared_expert(cgraph, i, j)) {
                    continue;
                }
                if (std::any_of(in_ovl.begin() + i, in_ovl.begin() + j + 3, [](char c) { return c != 0; })) {
                    break;
                }
                // Group both outputs before allocation so the shared result cannot alias intervening nodes.
                std::rotate(cgraph->nodes + i + 3, cgraph->nodes + j, cgraph->nodes + j + 3);
                ggml_tensor * up = cgraph->nodes[i + 2]->src[1];
                params->add_alloc_dep(params->user_data, up->src[1], cgraph->nodes[i + 5]);
                params->add_alloc_dep(params->user_data, up->src[2], cgraph->nodes[i + 5]);
                i += 5;
                break;
            }
        }

        for (int i = 0; i < cgraph->n_nodes; ++i) {
            ggml_cuda_hc_combine_norm_args args;
            const int skip = ggml_cuda_match_hc_combine_norm(cgraph, i, args,
                    ggml_cuda_info().devices[cuda_ctx->device].warp_size, false);
            if (skip > 0) {
                const ggml_tensor * inputs[] = {args.block_out, args.inject};
                for (const auto * input : inputs) {
                    auto * root = const_cast<ggml_tensor *>(input->view_src ? input->view_src : input);
                    params->add_alloc_dep(params->user_data, root, args.out_xn);
                }
                // the combined stream must not share a buffer with the normalized output either: the alias check refuses
                // that overlap, and a refused combine whose streams are BF16-only has no fallback (last layer: out_res is
                // otherwise dead after its own norm, so the allocator would hand its buffer to out_xn)
                params->add_alloc_dep(params->user_data, args.out_res, args.out_xn);
                if (args.out_inject) {
                    const ggml_tensor * live[] = {args.block_out, args.inject, args.residual, args.out_res, args.out_xn};
                    for (const auto * t : live) {
                        auto * root = const_cast<ggml_tensor *>(t->view_src ? t->view_src : t);
                        params->add_alloc_dep(params->user_data, root, args.out_inject);
                    }
                }
                i += skip;
            }
        }
        // fused block selection: every input and intermediate output stays allocated through the final output
        if (GGML_CUDA_CC_IS_RDNA3_5(ggml_cuda_info().devices[cuda_ctx->device].cc)) {
            for (int i = 0; i < cgraph->n_nodes; ++i) {
                ggml_cuda_qsa_expand_args args;
                const int skip = ggml_cuda_match_qsa_expand(cgraph, i, args);
                if (skip) {
                    for (const auto * input : {args.blocks, args.scores, args.cells, args.tail,
                            (const ggml_tensor *) args.cast_blocks, (const ggml_tensor *) args.cast_cells, (const ggml_tensor *) args.expanded}) {
                        auto * root = const_cast<ggml_tensor *>(input->view_src ? input->view_src : input);
                        params->add_alloc_dep(params->user_data, root, args.output);
                    }
                    i += skip;
                }
            }
        }
        // fused indexer key pooling: the key cache view and the member rows stay allocated through the pooled output
        if (GGML_CUDA_CC_IS_RDNA3_5(ggml_cuda_info().devices[cuda_ctx->device].cc)) {
            for (int i = 0; i < cgraph->n_nodes; ++i) {
                ggml_cuda_get_rows_mean4_match pool;
                if (ggml_cuda_match_get_rows_mean4(cgraph, i, pool)) {
                    params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(pool.src->view_src ? pool.src->view_src : pool.src), pool.dst);
                    params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(pool.ids->view_src ? pool.ids->view_src : pool.ids), pool.dst);
                    i += pool.node_count - 1;
                }
            }
        }

        if (GGML_CUDA_CC_IS_RDNA3_5(ggml_cuda_info().devices[cuda_ctx->device].cc)) {
            for (int i = 0; i < cgraph->n_nodes; ++i) {
                if (cgraph->nodes[i]->op != GGML_OP_MUL_MAT) continue;
                ggml_cuda_idx_relu_sum_args args;
                if (ggml_cuda_match_idx_gemm(*cuda_ctx, cgraph, i, args) > 0) {
                    const ggml_tensor * mm = cgraph->nodes[i];
                    for (const ggml_tensor * in : { (const ggml_tensor *) mm->src[0], (const ggml_tensor *) mm->src[1], args.vis_tails, args.vis_starts }) {
                        if (!in) { continue; }
                        auto * root = const_cast<ggml_tensor *>(in->view_src ? in->view_src : in);
                        params->add_alloc_dep(params->user_data, root, args.dst);
                    }
                }
            }
            for (int i = 0; i < cgraph->n_nodes; ++i) {
                if (cgraph->nodes[i]->op != GGML_OP_UNARY) continue;
                ggml_cuda_idx_relu_sum_args args;
                if (ggml_cuda_match_idx_relu_sum(cgraph, i, args) > 0) {
                    for (const ggml_tensor * in : { args.score, args.vis_tails, args.vis_starts }) {
                        if (!in) { continue; }
                        auto * root = const_cast<ggml_tensor *>(in->view_src ? in->view_src : in);
                        params->add_alloc_dep(params->user_data, root, args.dst);
                    }
                }
            }
        }

        if (GGML_CUDA_CC_IS_RDNA3_5(ggml_cuda_info().devices[cuda_ctx->device].cc)) {
            for (int i = 0; i < cgraph->n_nodes; ++i) {
                if (cgraph->nodes[i]->op != GGML_OP_RMS_NORM) continue;
                ggml_cuda_norm_gated_match match;
                if (ggml_cuda_norm_gated_match_at(cgraph, i, match) > 0 && match.pre >= 0) {
                    for (const auto * input : {match.x, match.w, match.z}) {
                        auto * root = const_cast<ggml_tensor *>(input->view_src ? input->view_src : input);
                        params->add_alloc_dep(params->user_data, root, match.dst);
                    }
                }
            }
        }

        // the direct convolution kernels read the history and x while writing the SiLU output
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            if (cgraph->nodes[i]->op != GGML_OP_CONCAT) {
                continue;
            }
            ggml_cuda_ple_conv_match pm;
            ggml_cuda_gdn_conv_match gm;
            const ggml_tensor * inputs[2] = { nullptr, nullptr };
            ggml_tensor * out = nullptr;
            if (ggml_cuda_ple_conv_match_at_concat(cgraph, i, pm)) {
                inputs[0] = pm.x; inputs[1] = pm.state; out = pm.out;
            } else if (ggml_cuda_gdn_conv_match_at_concat(cgraph, i, gm)) {
                inputs[0] = gm.x; inputs[1] = gm.state; out = gm.out;

                // The chunked GDN can elide the conv/SiLU and read x, history and taps at the GDN node instead.
                // Keeping them only through the SiLU allows the scheduler to reuse x (and corrupt q/k/v) before
                // gdn_chunk_prep_kernel reads it. Restrict the longer lifetime to the fused prefill pattern.
                if (GGML_CUDA_CC_IS_RDNA3_5(ggml_cuda_info().devices[cuda_ctx->device].cc)) {
                    int i_rms = -1;
                    for (int j = gm.conv_idx + 2; j < cgraph->n_nodes && j <= gm.conv_idx + 24; ++j) {
                        const ggml_tensor * t = cgraph->nodes[j];
                        if (t->op == GGML_OP_RMS_NORM && t->src[0] && t->src[0]->view_src == gm.out) {
                            i_rms = j;
                            break;
                        }
                    }
                    int ig = -1;
                    const ggml_tensor * q_raw = nullptr, * k_raw = nullptr;
                    float eps = 0.0f, mul = 1.0f;
                    if (i_rms >= 0 && ggml_cuda_gdn_qk_norm_match(cgraph, i_rms, ig, q_raw, k_raw, eps, mul) > 0 &&
                            ig >= 0 && cgraph->nodes[ig]->src[2] && cgraph->nodes[ig]->src[2]->view_src == gm.out) {
                        for (const ggml_tensor * input : {gm.x, gm.state, gm.w}) {
                            auto * root = const_cast<ggml_tensor *>(input->view_src ? input->view_src : input);
                            params->add_alloc_dep(params->user_data, root, cgraph->nodes[ig]);
                        }
                    }
                }
            }
            for (const ggml_tensor * input : inputs) {
                if (input) {
                    auto * root = const_cast<ggml_tensor *>(input->view_src ? input->view_src : input);
                    params->add_alloc_dep(params->user_data, root, out);
                }
            }
        }

        for (int i = 0; i < cgraph->n_nodes; ++i) {
            // Keep the inputs of the fused gate/up/GLU MMQ kernel alive until the GLU so that they cannot alias its output (under op offload the weights are buffer copies).
            if (i + 2 < cgraph->n_nodes && cgraph->nodes[i + 2]->op == GGML_OP_GLU) {
                ggml_tensor * glu  = cgraph->nodes[i + 2];
                ggml_tensor * gate = glu->src[0];
                ggml_tensor * up   = glu->src[1];
                const bool ok = (gate == cgraph->nodes[i] && up == cgraph->nodes[i + 1]) || (gate == cgraph->nodes[i + 1] && up == cgraph->nodes[i]);
                if (ok && (ggml_cuda_mul_mat_q_fusion_matches(up, gate, glu, cuda_ctx->device) ||
                        ggml_cuda_mmb_q4k_tile_glu_ok(gate->src[0], up->src[0], up->src[1], glu))) {
                    add_alloc_deps(i, i + 2);
                    i += 2;
                    continue;
                }
            }
            // Same with the NVFP4 scales: MUL_MAT(gate), MUL(gate scale), MUL_MAT(up), MUL(up scale), GLU.
            if (i + 4 < cgraph->n_nodes && cgraph->nodes[i + 4]->op == GGML_OP_GLU) {
                ggml_tensor * glu        = cgraph->nodes[i + 4];
                ggml_tensor * gate_scale = cgraph->nodes[i + 1];
                ggml_tensor * up_scale   = cgraph->nodes[i + 3];
                if (glu->src[0] == gate_scale && glu->src[1] == up_scale &&
                        ggml_cuda_mul_mat_q_fusion_matches(cgraph->nodes[i + 2], cgraph->nodes[i], glu, cuda_ctx->device, up_scale, gate_scale) &&
                        ggml_cuda_get_mul_mat_scale(gate_scale, cgraph->nodes[i]) && ggml_cuda_get_mul_mat_scale(up_scale, cgraph->nodes[i + 2])) {
                    add_alloc_deps(i, i + 4);
                    i += 4;
                    continue;
                }
            }
            // Same with per-expert NVFP4 scales: MUL_MAT_ID, RESHAPE, REPEAT, GET_ROWS, MUL for gate and for up, GLU.
            if (i + 10 < cgraph->n_nodes && cgraph->nodes[i + 10]->op == GGML_OP_GLU) {
                ggml_tensor * glu        = cgraph->nodes[i + 10];
                ggml_tensor * gate_scale = cgraph->nodes[i + 4];
                ggml_tensor * up_scale   = cgraph->nodes[i + 9];
                if (glu->src[0] == gate_scale && glu->src[1] == up_scale &&
                        ggml_cuda_mul_mat_q_fusion_matches(cgraph->nodes[i + 5], cgraph->nodes[i], glu, cuda_ctx->device, up_scale, gate_scale) &&
                        ggml_cuda_get_mul_mat_id_scale(cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[i + 3], gate_scale, cgraph->nodes[i]) &&
                        ggml_cuda_get_mul_mat_id_scale(cgraph->nodes[i + 6], cgraph->nodes[i + 7], cgraph->nodes[i + 8], up_scale, cgraph->nodes[i + 5])) {
                    add_alloc_deps(i, i + 10);
                    i += 10;
                    continue;
                }
            }

            ggml_cuda_moe_weighted_reduction_match match;
            if (ggml_cuda_match_moe_weighted_reduction(cgraph, i, match)) {
                params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.experts), match.dst);
                params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.weights), match.dst);
                if (match.expert_scale != nullptr) {
                    params->add_alloc_dep(
                        params->user_data, const_cast<ggml_tensor *>(match.expert_scale), match.dst);
                }
                i += match.node_count - 1;
            }

            if (cgraph->nodes[i]->op == GGML_OP_UNARY || cgraph->nodes[i]->op == GGML_OP_SOFT_MAX ||
                    cgraph->nodes[i]->op == GGML_OP_ARGSORT) {
                ggml_cuda_topk_moe_args args;
                const bool              can_fuse = ggml_cuda_topk_moe_fusion(cgraph, i, args);
                std::vector<ggml_op>    ops;
                ops.reserve(13);  // max ops; avoids gcc -Wstringop-overflow false positive

                const ggml_tensor * node = cgraph->nodes[i];

                if (can_fuse) {
                    const ggml_tensor * logits  = node->src[0];
                    ggml_tensor *       weights = nullptr;
                    ggml_tensor *       ids     = nullptr;

                    if (!args.delayed_softmax) {
                        int out_nodes[2];  // nodes which can't be elided

                        if (args.sigmoid) {
                            ops.insert(ops.end(), { GGML_OP_UNARY });
                        } else if (args.sqrt_softplus) {
                            ops.insert(ops.end(), { GGML_OP_UNARY, GGML_OP_SQRT });
                        } else {
                            ops.insert(ops.end(), { GGML_OP_SOFT_MAX });
                        }
                        const int i_probs = i + (int) ops.size() - 1;  // last node of the gating activation

                        if (args.prob_bias) {
                            ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW,
                                                    GGML_OP_GET_ROWS });
                            out_nodes[0] = i_probs + 4;
                        } else {
                            ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS });
                            out_nodes[0] = i_probs + 3;
                        }
                        ids = cgraph->nodes[out_nodes[0]];

                        if (args.norm) {
                            ops.insert(ops.end(),
                                       { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE });
                        }
                        if (args.scale) {
                            ops.insert(ops.end(), { GGML_OP_SCALE });
                        }

                        weights      = cgraph->nodes[i + ops.size() - 1];
                        out_nodes[1] = i + ops.size() - 1;

                        if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                                ggml_cuda_should_use_topk_moe(node, logits, weights, ids)) {

                            add_alloc_deps(i, i + ops.size() - 1);
                            i += ops.size() - 1;
                        }
                    }
                }
            }
        }
    }

#ifdef USE_CUDA_GRAPH
    const void * graph_key = ggml_cuda_graph_get_key(cgraph);
    const bool use_cuda_graph = ggml_cuda_graph_set_enabled(cuda_ctx, graph_key);
#else
    const bool use_cuda_graph = false;
    GGML_UNUSED(cuda_ctx);
    GGML_UNUSED(cgraph);
#endif

    // the marks for this split are complete here; the fingerprint must be recorded before the early returns below
    cuda_ctx->mmb_graph_sigs.push_back(ggml_cuda_graph_sig(cgraph));

    static bool enable_graph_optimization = [] {
        const char * env     = getenv("GGML_CUDA_GRAPH_OPT");
        return env != nullptr && atoi(env) == 1;
    }();

    if (!enable_graph_optimization) {
        return;
    }

    ggml_cuda_stream_context & stream_context = cuda_ctx->stream_context();
    stream_context.reset();

    if (!use_cuda_graph) {
        return;
    }

    ggml_cuda_set_device(cuda_ctx->device);

    // number of out-degrees for a particular node
    std::unordered_map<const ggml_tensor *, int> fan_out;
    // reverse mapping of node to index in the cgraph
    std::unordered_map<const ggml_tensor *, int> node_indices;

    const auto & is_noop = [](const ggml_tensor * node) -> bool {
        return ggml_is_empty(node) || node->op == GGML_OP_NONE || node->op == GGML_OP_RESHAPE ||
               node->op == GGML_OP_TRANSPOSE || node->op == GGML_OP_VIEW || node->op == GGML_OP_PERMUTE;
    };

    const auto & depends_on = [](const ggml_tensor * dst, const ggml_tensor * src) -> bool {
        for (uint32_t s = 0; s < GGML_MAX_SRC; ++s) {
            if (dst->src[s] == src) {
                return true;
            }
        }
        // implicit dependency if they view the same tensor
        const ggml_tensor * dst2 = dst->view_src ? dst->view_src : dst;
        const ggml_tensor * src2 = src->view_src ? src->view_src : src;
        if (dst2 == src2) {
            return true;
        }
        return false;
    };

    for (int node_idx = 0; node_idx < cgraph->n_nodes; node_idx++) {
        const ggml_tensor * node = cgraph->nodes[node_idx];
        node_indices[node]       = node_idx;

        if (is_noop(node)) {
            continue;
        }
        for (int src_idx = 0; src_idx < GGML_MAX_SRC; ++src_idx) {
            const ggml_tensor * src = cgraph->nodes[node_idx]->src[src_idx];
            //TODO: check why nrows > 1 fails
            if (node && !is_noop(node) && ggml_nrows(node) <= 1) {
                fan_out[src] += 1;
            }
        }
    }

    // Target Q, K, V for concurrency
    // this is a more general way to find nodes which can be candidates for concurrency (although it has not been tested for anything else):
    // 1. find fan-out (fork) nodes where the same input is used at least N times (in QKV, it would be "attn-norm")
    // 2. find the join node, where 2 or more of the outputs are required (in QKV, this would "KQ" or "flash-attn")
    // 3. account for all branches from the fork to the join
    // 4. To extend lifetimes of the tensors, we interleave the branches (see below for more details)
    // 5. save the original cgraph and restore it in graph_compute, to enable fusion within streams
    // See discussion: https://github.com/ggml-org/llama.cpp/pull/16991#issuecomment-3522620030

    const int min_fan_out = 3;
    const int max_fan_out = 3;

    // store {fork_idx, join_idx}
    std::vector<std::pair<int, int>> concurrent_node_ranges;

    for (const auto & [root_node, count] : fan_out) {
        if (count >= min_fan_out && count <= max_fan_out) {
            const int root_node_idx = node_indices[root_node];

            // only optimize for attn_norm
            // TODO: make this more generic
            if (!strstr(root_node->name, "attn_norm")) {
                continue;
            }

            bool is_part_of_event = false;
            for (const auto & [start, end] : concurrent_node_ranges) {
                if (root_node_idx >= start && root_node_idx <= end) {
                    is_part_of_event = true;
                }
            }

            if (is_part_of_event) {
                continue;
            }

            std::vector<std::vector<const ggml_tensor *>> nodes_per_branch;
            for (int i = root_node_idx + 1; i < cgraph->n_nodes; ++i) {
                const ggml_tensor * node = cgraph->nodes[i];
                if (!is_noop(node) && depends_on(node, root_node)) {
                    nodes_per_branch.push_back({ node });
                }
            }

            GGML_ASSERT(nodes_per_branch.size() == (size_t) count);

            //find the join point
            const ggml_tensor * join_node = nullptr;

            const auto & belongs_to_branch = [&](const ggml_tensor *                      node,
                                                 const std::vector<const ggml_tensor *> & branch) -> bool {
                for (const ggml_tensor * n : branch) {
                    if (depends_on(node, n)) {
                        return true;
                    }
                }
                return false;
            };

            for (int i = root_node_idx + 1; i < cgraph->n_nodes; ++i) {
                const ggml_tensor * curr_node = cgraph->nodes[i];

                int num_joins = 0;
                for (size_t branch_idx = 0; branch_idx < nodes_per_branch.size(); branch_idx++) {
                    if (belongs_to_branch(curr_node, nodes_per_branch[branch_idx])) {
                        num_joins++;
                    }
                }

                if (num_joins >= 2) {
                    join_node = curr_node;
                    break;
                }

                bool found_branch = false;
                for (size_t branch_idx = 0; branch_idx < nodes_per_branch.size(); branch_idx++) {
                    std::vector<const ggml_tensor *> & branch_vec = nodes_per_branch[branch_idx];
                    if (belongs_to_branch(curr_node, branch_vec)) {
                        //continue accumulating
                        if (std::find(branch_vec.begin(), branch_vec.end(), curr_node) == branch_vec.end()) {
                            branch_vec.push_back(curr_node);
                        }
                        found_branch = true;
                    }
                }

                if (!found_branch && is_noop(curr_node)) {
                    // we can put it in any branch because it will be ignored
                    nodes_per_branch[0].push_back({ curr_node });
                }
            }

            if (join_node) {
                //Create ggml_cuda_concurrent_event
                ggml_cuda_concurrent_event concurrent_event(nodes_per_branch.size());
                concurrent_event.join_node = join_node;

                for (size_t branch_idx = 0; branch_idx < nodes_per_branch.size(); branch_idx++) {
                    for (const ggml_tensor * n : nodes_per_branch[branch_idx]) {
                        concurrent_event.stream_mapping[n] = branch_idx + 1;
                    }
                }

                int fork_node_idx = node_indices[root_node];
                int join_node_idx = node_indices[join_node];

                int       current_branch_idx = 0;
                int       current_node_idx   = fork_node_idx + 1;
                const int n_branches         = nodes_per_branch.size();

                int total_branch_nodes = 0;
                for (std::vector<const ggml_tensor *> branch_nodes : nodes_per_branch) {
                    total_branch_nodes += branch_nodes.size();
                }

                // there are other nodes in the middle which are unaccounted for
                // usually (cpy) nodes, then ignore this fork
                if (join_node_idx - fork_node_idx - 1 != total_branch_nodes) {
                    GGML_LOG_DEBUG(
                        "Skipping %s because the number of nodes in the middle is not equal to the total number of "
                        "branch nodes %d != %d\n",
                        root_node->name, join_node_idx - fork_node_idx - 1, total_branch_nodes);
                    continue;
                }

                // Save the original order of nodes in this region before interleaving
                // This is used later to restore grouping for fusion within streams
                concurrent_event.original_order.reserve(total_branch_nodes);
                for (int i = fork_node_idx + 1; i < join_node_idx; ++i) {
                    concurrent_event.original_order.push_back(cgraph->nodes[i]);
                }

                std::unordered_map<const ggml_tensor *, ggml_cuda_concurrent_event> & concurrent_events = cuda_ctx->stream_context().concurrent_events;
                GGML_ASSERT(concurrent_events.find(root_node) == concurrent_events.end());
                concurrent_events.emplace(root_node, std::move(concurrent_event));
                GGML_LOG_DEBUG("Adding stream at node %s %p\n", root_node->name, root_node);
                concurrent_node_ranges.emplace_back(fork_node_idx, join_node_idx);

                // interleave tensors to extend lifetimes so that ggml graph doesn't recycle them
                // example transformation:
                // [attn-norm, QMul, QNorm, QRope, KMul, KNorm, KRope, VMul, attn] ->
                // [attn-norm, QMul, KMul, VMul, QNorm, VNorm, QRope, KRope, attn]
                while (current_node_idx < join_node_idx) {
                    std::vector<const ggml_tensor *> & branch_nodes = nodes_per_branch[current_branch_idx];

                    bool has_node = false;
                    for (std::vector<const ggml_tensor *> branch_node : nodes_per_branch) {
                        has_node |= branch_node.size() > 0;
                    }

                    GGML_ASSERT(has_node);

                    if (branch_nodes.empty()) {
                        current_branch_idx = (current_branch_idx + 1) % n_branches;
                        continue;
                    }

                    cgraph->nodes[current_node_idx] = const_cast<ggml_tensor *>(branch_nodes.front());
                    current_node_idx++;
                    branch_nodes.erase(branch_nodes.begin());

                    // append all empty nodes
                    while (!branch_nodes.empty() && is_noop(branch_nodes.front())) {
                        cgraph->nodes[current_node_idx] = const_cast<ggml_tensor *>(branch_nodes.front());
                        current_node_idx++;
                        branch_nodes.erase(branch_nodes.begin());
                    }

                    current_branch_idx = (current_branch_idx + 1) % n_branches;
                }
            }
        }
    }
}

static const ggml_backend_i ggml_backend_cuda_interface = {
    /* .get_name                = */ ggml_backend_cuda_get_name,
    /* .free                    = */ ggml_backend_cuda_free,
    /* .set_tensor_async        = */ ggml_backend_cuda_set_tensor_async,
    /* .get_tensor_async        = */ ggml_backend_cuda_get_tensor_async,
    /* .set_tensor_2d_async     = */ ggml_backend_cuda_set_tensor_2d_async,
    /* .get_tensor_2d_async     = */ ggml_backend_cuda_get_tensor_2d_async,
    /* .cpy_tensor_async        = */ ggml_backend_cuda_cpy_tensor_async,
    /* .synchronize             = */ ggml_backend_cuda_synchronize,
    /* .graph_plan_create       = */ NULL,
    /* .graph_plan_free         = */ NULL,
    /* .graph_plan_update       = */ NULL,
    /* .graph_plan_compute      = */ NULL,
    /* .graph_compute           = */ ggml_backend_cuda_graph_compute,
    /* .event_record            = */ ggml_backend_cuda_event_record,
    /* .event_wait              = */ ggml_backend_cuda_event_wait,
    /* .graph_optimize          = */ ggml_backend_cuda_graph_optimize,
};

static ggml_guid_t ggml_backend_cuda_guid() {
    static ggml_guid guid = { 0x2c, 0xdd, 0xe8, 0x1c, 0x65, 0xb3, 0x65, 0x73, 0x6a, 0x12, 0x88, 0x61, 0x1c, 0xc9, 0xdc, 0x25 };
    return &guid;
}

bool ggml_backend_is_cuda(ggml_backend_t backend) {
    return backend != NULL && ggml_guid_matches(backend->guid, ggml_backend_cuda_guid());
}

int ggml_backend_cuda_get_device_count() {
    return ggml_cuda_info().device_count;
}

static std::string ggml_cuda_device_description(int device) {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, ggml_cuda_get_physical_device(device)));

    const ggml_cuda_device_info & info = ggml_cuda_info();
    std::string description = prop.name;
    if (info.device_count > info.physical_device_count) {
        description += " (dev p" + std::to_string(info.devices[device].physical_device) +
                       "/v" + std::to_string(info.devices[device].virtual_index) + ")";
    }
    return description;
}

void ggml_backend_cuda_get_device_description(int device, char * description, size_t description_size) {
    snprintf(description, description_size, "%s", ggml_cuda_device_description(device).c_str());
}

static int ggml_cuda_physical_device_share_count(int device) {
    const ggml_cuda_device_info & info = ggml_cuda_info();
    GGML_ASSERT(device >= 0 && device < info.device_count);
    return info.devices[device].physical_share_count;
}

void ggml_backend_cuda_get_device_memory(int device, size_t * free, size_t * total) {
    ggml_cuda_set_device(device);

    CUDA_CHECK(cudaMemGetInfo(free, total));

    // virtual devices sharing one physical GPU share its memory pool; split it between them
    const int share_count = ggml_cuda_physical_device_share_count(device);
    *free  /= share_count;
    *total /= share_count;
}

bool ggml_backend_cuda_register_host_buffer(void * buffer, size_t size) {
    if (!ggml_cuda_register_host_enabled()) {
        return false;
    }

#if CUDART_VERSION >= 11010 || defined(GGML_USE_MUSA) || defined(GGML_USE_HIP)
    cudaError_t err = cudaHostRegister(buffer, size, cudaHostRegisterPortable | cudaHostRegisterReadOnly);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();

        GGML_LOG_DEBUG("%s: failed to register %.2f MiB of pinned memory: %s\n", __func__,
                           size / 1024.0 / 1024.0, cudaGetErrorString(err));
        return false;
    }
    return true;
#else
    GGML_UNUSED(buffer);
    GGML_UNUSED(size);
    return false;
#endif // CUDART_VERSION >= 11010 || defined(GGML_USE_MUSA)
}

void ggml_backend_cuda_unregister_host_buffer(void * buffer) {
    if (!ggml_cuda_register_host_enabled()) {
        return;
    }

    cudaError_t err = cudaHostUnregister(buffer);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();
    }
}


// backend device

struct ggml_backend_cuda_device_context {
    int device;
    std::string name;
    std::string description;
    std::string pci_bus_id;
    int op_offload_min_batch_size;
};

static const char * ggml_backend_cuda_device_get_name(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ctx->name.c_str();
}

static const char * ggml_backend_cuda_device_get_description(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ctx->description.c_str();
}

#if defined(__linux__)
// Helper function to get available memory from /proc/meminfo for UMA systems
static bool ggml_backend_cuda_get_available_uma_memory(long * available_memory_kb, long * free_swap_kb) {
    FILE * meminfo_file = nullptr;
    // 2KB buffer for reading /proc/meminfo since it does not report size info, should be enough
    const size_t BUFFER_SIZE = 2048;
    auto file_buffer = std::make_unique<char[]>(BUFFER_SIZE);
    size_t bytes_read = 0;
    long huge_tlb_total_pages = -1;
    long huge_tlb_free_pages = -1;
    long huge_tlb_page_size = -1;

    if (available_memory_kb == nullptr || free_swap_kb == nullptr) {
        return false;
    }

    meminfo_file = fopen("/proc/meminfo", "r");
    if (meminfo_file == nullptr) {
        GGML_LOG_ERROR("%s: failed to open /proc/meminfo\n", __func__);
        return false;
    }

    // Read file into buffer
    bytes_read = fread(file_buffer.get(), 1, BUFFER_SIZE - 1, meminfo_file);
    fclose(meminfo_file);

    if (bytes_read == 0) {
        GGML_LOG_ERROR("%s: failed to read from /proc/meminfo\n", __func__);
        return false;
    }
    file_buffer[bytes_read] = '\0';

    *available_memory_kb = -1;
    *free_swap_kb = -1;

    // Parse the file buffer line by line
    char * line = file_buffer.get();
    char * line_next;
    while (line < file_buffer.get() + bytes_read) {
        // Find the end of the current line
        line_next = strchr(line, '\n');
        if (line_next != nullptr) {
            *line_next = '\0';
            line_next++;
        } else {
            line_next = file_buffer.get() + bytes_read;
        }

        long value;
        if (sscanf(line, "MemAvailable: %ld kB", &value) == 1) {
            *available_memory_kb = value;
        } else if (sscanf(line, "SwapFree: %ld kB", &value) == 1) {
            *free_swap_kb = value;
        } else if (sscanf(line, "HugePages_Total: %ld", &value) == 1) {
            huge_tlb_total_pages = value;
        } else if (sscanf(line, "HugePages_Free: %ld", &value) == 1) {
            huge_tlb_free_pages = value;
        } else if (sscanf(line, "Hugepagesize: %ld kB", &value) == 1) {
            huge_tlb_page_size = value;
        }

        line = line_next;
    }

    if (huge_tlb_total_pages != 0 && huge_tlb_total_pages != -1) {
        *available_memory_kb = huge_tlb_free_pages * huge_tlb_page_size;

        // Hugetlbfs pages are not swappable.
        *free_swap_kb = 0;
    }

    GGML_LOG_DEBUG("%s: final available_memory_kb: %ld\n", __func__, *available_memory_kb);
    return true;
}
#endif // defined(__linux__)

static void ggml_backend_cuda_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    ggml_cuda_set_device(ctx->device);
    cudaError_t err = cudaMemGetInfo(free, total);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        GGML_LOG_WARN("%s: cudaMemGetInfo failed (%s), returning 0/0\n", __func__, cudaGetErrorString(err));
        *free = 0;
        *total = 0;
        return;
    }

// ref: https://github.com/ggml-org/llama.cpp/pull/17368
#if defined(__linux__) && !defined(GGML_USE_HIP)
    // Check if this is a UMA (Unified Memory Architecture) system
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, ggml_cuda_get_physical_device(ctx->device)));

    // Check if UMA is explicitly enabled via environment variable
    bool is_uma = prop.integrated > 0 || ggml_cuda_unified_memory_enabled();

    if (is_uma) {
        // For UMA systems (like DGX Spark), use system memory info
        long available_memory_kb = 0;
        long free_swap_kb = 0;

        if (ggml_backend_cuda_get_available_uma_memory(&available_memory_kb, &free_swap_kb) && available_memory_kb > 0) {
            *free = (size_t)available_memory_kb * 1024;
        } else {
            GGML_LOG_ERROR("%s: /proc/meminfo reading failed, using cudaMemGetInfo\n", __func__);
        }
    }
#endif // defined(__linux__) && !defined(GGML_USE_HIP)

    // virtual devices sharing one physical GPU share its memory pool; split it between them
    const int share_count = ggml_cuda_physical_device_share_count(ctx->device);
    *free  /= share_count;
    *total /= share_count;
}

static enum ggml_backend_dev_type ggml_backend_cuda_device_get_type(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *) dev->context;

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, ggml_cuda_get_physical_device(ctx->device)));

    return prop.integrated
        ? GGML_BACKEND_DEVICE_TYPE_IGPU
        : GGML_BACKEND_DEVICE_TYPE_GPU;
}

static void ggml_backend_cuda_device_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;

    props->name        = ggml_backend_cuda_device_get_name(dev);
    props->description = ggml_backend_cuda_device_get_description(dev);
    props->type        = ggml_backend_cuda_device_get_type(dev);
    props->device_id   = ctx->pci_bus_id.empty() ? nullptr : ctx->pci_bus_id.c_str();
    ggml_backend_cuda_device_get_memory(dev, &props->memory_free, &props->memory_total);

    const bool host_buffer = !ggml_cuda_pinned_memory_disabled();
#ifdef GGML_CUDA_NO_PEER_COPY
    bool events = false;
#else
    bool events = true;
#endif

    props->caps = {
        /* .async                 = */ true,
        /* .host_buffer           = */ host_buffer,
        /* .buffer_from_host_ptr  = */ false,
        /* .events                = */ events,
        /* .mmap_support          = */ props->type != GGML_BACKEND_DEVICE_TYPE_IGPU,
    };
}

static ggml_backend_t ggml_backend_cuda_device_init_backend(ggml_backend_dev_t dev, const char * params) {
    GGML_UNUSED(params);
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ggml_backend_cuda_init(ctx->device);
}

static ggml_backend_buffer_type_t ggml_backend_cuda_device_get_buffer_type(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ggml_backend_cuda_buffer_type(ctx->device);
}

static ggml_backend_buffer_type_t ggml_backend_cuda_device_get_host_buffer_type(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    return ggml_backend_cuda_host_buffer_type();
}

// TODO: move these functions here
static bool ggml_backend_cuda_device_supports_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;

    // check if all the sources are allocated on this device
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (op->src[i] && op->src[i]->buffer && ggml_backend_buft_is_cuda(op->src[i]->buffer->buft)) {
            ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *)op->src[i]->buffer->buft->context;
            if (buft_ctx->device != dev_ctx->device) {
                return false;
            }
        }
    }

    switch (op->op) {
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(op)) {
                case GGML_UNARY_OP_ABS:
                case GGML_UNARY_OP_SGN:
                case GGML_UNARY_OP_NEG:
                case GGML_UNARY_OP_STEP:
                case GGML_UNARY_OP_GELU:
                case GGML_UNARY_OP_SILU:
                case GGML_UNARY_OP_RELU:
                case GGML_UNARY_OP_SIGMOID:
                case GGML_UNARY_OP_HARDSIGMOID:
                case GGML_UNARY_OP_HARDSWISH:
                case GGML_UNARY_OP_GELU_ERF:
                case GGML_UNARY_OP_GELU_QUICK:
                case GGML_UNARY_OP_TANH:
                case GGML_UNARY_OP_EXP:
                case GGML_UNARY_OP_EXPM1:
                case GGML_UNARY_OP_SOFTPLUS:
                case GGML_UNARY_OP_ELU:
                case GGML_UNARY_OP_XIELU:
                case GGML_UNARY_OP_FLOOR:
                case GGML_UNARY_OP_CEIL:
                case GGML_UNARY_OP_ROUND:
                case GGML_UNARY_OP_TRUNC:
                    if (op->src[0]->type == GGML_TYPE_BF16 && ggml_get_unary_op(op) == GGML_UNARY_OP_XIELU) {
                        return false;
                    }
                    return op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_BF16;
                default:
                    return false;
            }
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(op)) {
                case GGML_GLU_OP_REGLU:
                case GGML_GLU_OP_GEGLU:
                case GGML_GLU_OP_SWIGLU:
                case GGML_GLU_OP_SWIGLU_OAI:
                case GGML_GLU_OP_GEGLU_ERF:
                case GGML_GLU_OP_GEGLU_QUICK:
                case GGML_GLU_OP_SWIGLU_CLAMP:
                    if (op->src[0]->type == GGML_TYPE_BF16 &&
                            (ggml_get_glu_op(op) == GGML_GLU_OP_SWIGLU_OAI || ggml_get_glu_op(op) == GGML_GLU_OP_SWIGLU_CLAMP)) {
                        return false;
                    }
                    if (op->src[0]->type == GGML_TYPE_F16 && ggml_get_glu_op(op) == GGML_GLU_OP_SWIGLU_OAI) {
                        return false;
                    }
                    return ggml_is_contiguous_1(op->src[0]);
                default:
                    return false;
            }
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:
            {
                struct ggml_tensor * a = op->src[0];
                struct ggml_tensor * b = op->src[1];
                if (a->nb[0] != ggml_element_size(a) || b->nb[0] != ggml_element_size(b)) {
                    return false; // TODO this could in principle be implemented though currently there is no use case.
                }
                // ggml_cuda_mul_mat_id reads only an f32 B, in every kernel path (MMVQ, MMVF, MMQ, MMB, the sorted cuBLAS fallback); the f16 B is for the dense MUL_MAT GEMMs
                // Qwen4 and Qwen3.5 pass one to the expert down projection (LLAMA_MOE_F16): the llama_context probe reads this return value to keep the f32 graph
                if (b->type == GGML_TYPE_F16 && (op->op == GGML_OP_MUL_MAT_ID || a->type != GGML_TYPE_F16) && !ggml_cuda_op_mul_mat_use_fwht(op)) {
                    return false;
                }
                const int cc_dev = ggml_cuda_info().devices[dev_ctx->device].cc;
                const bool f32_src1_ok = GGML_CUDA_CC_IS_NVIDIA(cc_dev) && cc_dev < GGML_CUDA_CC_AMPERE;
                const enum ggml_prec prec_src1 = ggml_prec_get_src(op, 1);
                const bool fp8_id_mmvf = op->op == GGML_OP_MUL_MAT_ID &&
                    a->type == GGML_TYPE_F8_E4M3 && b->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                    ggml_cuda_should_use_mmvf(a, cc_dev, ggml_cuda_info().devices[dev_ctx->device].warp_size, b->ne[2]);
                if (prec_src1 == GGML_PREC_F32 && !fp8_id_mmvf && (op->op == GGML_OP_MUL_MAT_ID || !f32_src1_ok || a->type != GGML_TYPE_F32)) {
                    return false;
                }
                if (prec_src1 == GGML_PREC_BF16 && (op->op == GGML_OP_MUL_MAT_ID || a->type != GGML_TYPE_F32)) {
                    return false;
                }
#ifdef GGML_USE_MUSA
                const int cc = ggml_cuda_info().devices[dev_ctx->device].cc;
                if (b->ne[2]*b->ne[3] > 1 && !ggml_is_transposed(a) && !ggml_is_transposed(b)) {
                    if (GGML_CUDA_CC_IS_QY1(cc) && op->op == GGML_OP_MUL_MAT &&
                            a->type == GGML_TYPE_F16 && b->type == GGML_TYPE_F16) {
                        return false;
                    }
                    if (GGML_CUDA_CC_IS_QY2(cc) && op->op == GGML_OP_MUL_MAT_ID &&
                            a->type == GGML_TYPE_Q2_K && b->type == GGML_TYPE_F32) {
                        return false;
                    }
                }
#endif // GGML_USE_MUSA
                switch (a->type) {
                    case GGML_TYPE_F32:
                    case GGML_TYPE_F16:
                    case GGML_TYPE_Q1_0:
                    case GGML_TYPE_Q2_0:
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_MXFP4:
                    case GGML_TYPE_NVFP4:
                    case GGML_TYPE_Q4_0_ROCMFP4:
                    case GGML_TYPE_Q4_0_ROCMFP4_FAST:
                    case GGML_TYPE_F8_E4M3:
                    case GGML_TYPE_Q2_K:
                    case GGML_TYPE_Q3_K:
                    case GGML_TYPE_Q4_K:
                    case GGML_TYPE_Q5_K:
                    case GGML_TYPE_Q6_K:
                    case GGML_TYPE_Q8_K:
                    case GGML_TYPE_IQ1_M:
                    case GGML_TYPE_IQ1_S:
                    case GGML_TYPE_IQ2_S:
                    case GGML_TYPE_IQ2_XS:
                    case GGML_TYPE_IQ2_XXS:
                    case GGML_TYPE_IQ3_S:
                    case GGML_TYPE_IQ3_XXS:
                    case GGML_TYPE_IQ4_NL:
                    case GGML_TYPE_IQ4_XS:
                    case GGML_TYPE_BF16:
#ifdef GGML_USE_TRELLIS
                    case GGML_TYPE_TQ2_T:
                    case GGML_TYPE_TQK6:
                    case GGML_TYPE_TQK7:
                    case GGML_TYPE_TQP5:
                    case GGML_TYPE_TQP6:
                    case GGML_TYPE_TQP7:
#endif
                        return true;
                    default:
                        return false;
                }
            }
        case GGML_OP_OUT_PROD:
            return op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32;
        case GGML_OP_GET_ROWS:
            {
                switch (op->src[0]->type) {
                    case GGML_TYPE_F16:
                    case GGML_TYPE_F32:
                    case GGML_TYPE_BF16:
                    case GGML_TYPE_I32:
                    case GGML_TYPE_Q1_0:
                    case GGML_TYPE_Q2_0:
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_F8_E4M3:
                    case GGML_TYPE_Q2_K:
                    case GGML_TYPE_Q3_K:
                    case GGML_TYPE_Q4_K:
                    case GGML_TYPE_Q5_K:
                    case GGML_TYPE_Q6_K:
                    case GGML_TYPE_IQ2_XXS:
                    case GGML_TYPE_IQ2_XS:
                    case GGML_TYPE_IQ2_S:
                    case GGML_TYPE_IQ3_XXS:
                    case GGML_TYPE_IQ3_S:
                    case GGML_TYPE_IQ1_S:
                    case GGML_TYPE_IQ1_M:
                    case GGML_TYPE_IQ4_XS:
                        return true;
                    case GGML_TYPE_IQ4_NL:
                    case GGML_TYPE_MXFP4:
                    case GGML_TYPE_Q4_0_ROCMFP4:
                    case GGML_TYPE_Q4_0_ROCMFP4_FAST:
                        // 32-value sub-blocks, the row size does not guarantee
                        // the QK_K super-blocks the get_rows kernel iterates on
                        return op->src[0]->ne[0] % QK_K == 0;
#ifdef GGML_USE_TRELLIS
                    case GGML_TYPE_TQ2_T:
                    case GGML_TYPE_TQK6:
                    case GGML_TYPE_TQK7:
                    case GGML_TYPE_TQP5:
                    case GGML_TYPE_TQP6:
                    case GGML_TYPE_TQP7:
                        return true;
#endif
                    default:
                        return false;
                }
            }
        case GGML_OP_GET_ROWS_BACK:
            return op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 && op->ne[2] == 1 && op->ne[3] == 1;
        case GGML_OP_SET_ROWS:
            {
                return (
                           (
                               (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_BF16 || op->type == GGML_TYPE_F8_E4M3 ||
                               op->type == GGML_TYPE_Q4_0 || op->type == GGML_TYPE_Q4_1 || op->type == GGML_TYPE_Q5_0 ||
                               op->type == GGML_TYPE_Q5_1 || op->type == GGML_TYPE_Q8_0 || op->type == GGML_TYPE_IQ4_NL) &&
                               op->src[0]->type == GGML_TYPE_F32
                           ) || (
                               op->type == GGML_TYPE_F16 && op->src[0]->type == GGML_TYPE_F16
                           )
                       ) &&
                       (op->src[1]->type == GGML_TYPE_I64 || op->src[1]->type == GGML_TYPE_I32);
            }
        case GGML_OP_SET:
            {
                const ggml_type t = op->type;
                return (t == GGML_TYPE_F32 || t == GGML_TYPE_I32) &&
                    t == op->src[0]->type &&
                    t == op->src[1]->type;
            }
        case GGML_OP_CPY:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                if (src0_type == GGML_TYPE_F8_E4M3 && src1_type == GGML_TYPE_F8_E4M3) {
                    return true;
                }
                if ((src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_F16 || src0_type == GGML_TYPE_BF16) &&
                    src1_type == GGML_TYPE_F8_E4M3) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F8_E4M3 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if ((src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_BF16 || src0_type == GGML_TYPE_F16) &&
                    (src1_type == GGML_TYPE_F32 || src1_type == GGML_TYPE_BF16 || src1_type == GGML_TYPE_F16)
                ) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q8_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q8_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q4_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q4_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q4_1) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q4_1 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q5_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q5_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q5_1) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q5_1 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_IQ4_NL) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_I32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_I32 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_I32 && src1_type == GGML_TYPE_I32) {
                    return true;
                }
                if (src0_type == src1_type && ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1])) {
                    return true;
                }
                return false;
            }
        case GGML_OP_DUP:
                return true;
        case GGML_OP_ARGMAX:
        case GGML_OP_COUNT_EQUAL:
            return true;
        case GGML_OP_REPEAT:
            {
                // the CUDA REPEAT path only implements F32/F16; other types assert at runtime
                ggml_type src0_type = op->src[0]->type;
                return src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_F16;
            }
        case GGML_OP_REPEAT_BACK:
                return op->type == GGML_TYPE_F32 && (op->src[0]->ne[2]*op->src[0]->ne[3]) <= (1 << 15);
        case GGML_OP_CONCAT:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                const int32_t dim = op->op_params[0];
                return src0_type == src1_type &&
                       src0_type == op->type &&
                       (
                           (
                               ggml_is_quantized(src0_type) &&
                               (
                                   (
                                       dim == 3 &&
                                       ggml_is_contiguous(op->src[0]) &&
                                       ggml_is_contiguous(op->src[1])
                                   ) || (
                                       dim != 3 &&
                                       ggml_is_contiguous_to_3(op->src[0]) &&
                                       ggml_is_contiguous_to_3(op->src[1])
                                   )
                               ) &&
                               op->src[0]->ne[0] % ggml_blck_size(src0_type) == 0 &&
                               op->src[1]->ne[0] % ggml_blck_size(src0_type) == 0
                           ) || (
                               !ggml_is_quantized(src0_type) &&
                               ggml_blck_size(src0_type) == 1 &&
                               (
                                   ggml_type_size(src0_type) == 1 ||
                                   ggml_type_size(src0_type) == 2 ||
                                   ggml_type_size(src0_type) == 4 ||
                                   ggml_type_size(src0_type) == 8
                               )
                           )
                       );
            }
        case GGML_OP_CONV_TRANSPOSE_1D:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                return false;
            }
        case GGML_OP_COL2IM_1D:
            {
                ggml_type src0_type = op->src[0]->type;
                return (src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_F16 || src0_type == GGML_TYPE_BF16) &&
                    op->type == src0_type &&
                    ggml_is_contiguous(op->src[0]) &&
                    ggml_is_contiguous(op);
            }
        case GGML_OP_SILU_BACK:
            return ggml_is_contiguous(op->src[0]) && op->src[0]->type == GGML_TYPE_F32;
        case GGML_OP_NORM:
        case GGML_OP_L2_NORM:
            return ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_RMS_NORM:
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_BF16) && op->type == op->src[0]->type &&
                   ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_RMS_NORM_BACK:
            return ggml_is_contiguous(op->src[0]);
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
        case GGML_OP_ADD_ID:
        case GGML_OP_SQR:
        case GGML_OP_SQRT:
        case GGML_OP_SIN:
        case GGML_OP_COS:
        case GGML_OP_LOG:
            return true;
        case GGML_OP_SCALE:
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_BF16) && op->type == op->src[0]->type &&
                   ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_CLAMP:
            return ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
            if (op->src[0]->type == GGML_TYPE_BF16 || op->src[1]->type == GGML_TYPE_BF16 || op->type == GGML_TYPE_BF16) {
                return op->src[0]->type == GGML_TYPE_BF16 && op->type == GGML_TYPE_BF16 &&
                    (op->src[1]->type == GGML_TYPE_BF16 || op->src[1]->type == GGML_TYPE_F32);
            }
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16) &&
                   (op->src[1]->type == GGML_TYPE_F32 || op->src[1]->type == GGML_TYPE_F16) &&
                   (op->type         == GGML_TYPE_F32 || op->type         == GGML_TYPE_F16);
        case GGML_OP_SSM_SCAN: {
            const int32_t K = ggml_get_op_params_i32(op, 0);

            if (op->src[3]->ne[0] == 1) {
                // Mamba2
                // (kernel only supports (d_state == 64 || d_state == 96 || d_state == 128 || d_state == 256) && d_head % 16 == 0)
                const int64_t d_state = op->src[0]->ne[0];
                return (d_state == 64 || d_state == 96 || d_state == 128 || d_state == 256) && op->src[0]->ne[1] % 16 == 0;
            } else {
                if (K > 1) {
                    return false;
                }

                // Mamba
                // (kernel only supports d_state == 16, d_head == 1, n_head % 128 == 0, n_group == 1)
                return op->src[0]->ne[0] == 16 && op->src[0]->ne[1] == 1 && op->src[0]->ne[2] % 128 == 0 && op->src[4]->ne[1] == 1;
            }
        }
        case GGML_OP_SSM_CONV: {
            // assumes d_inner % threads == 0; kernel sizes as instantiated in ssm-conv.cu
            const int64_t nc = op->src[1]->ne[0];
            return op->src[0]->ne[1] % 128 == 0 &&
                   (nc == 3 || nc == 4 || nc == 5 || nc == 7 || nc == 9 || nc == 15);
        }
        case GGML_OP_CONT:
            return true;
        case GGML_OP_SOFT_MAX:
            return true;
        case GGML_OP_SOFT_MAX_BACK: {
            float max_bias = 0.0f;
            memcpy(&max_bias, (const float *) op->op_params + 1, sizeof(float));
            return max_bias == 0.0f;
        }
        case GGML_OP_ROLL:
            if(op->src[0]->type == GGML_TYPE_F32) {
                return true;
            }
            return false;
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK: {
            return op->src[0]->nb[0] == ggml_type_size(op->src[0]->type) && ggml_is_contiguous_2(op->src[0]);
        }
        case GGML_OP_IM2COL:
        case GGML_OP_IM2COL_3D:
        case GGML_OP_CONV_2D:
            return (ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]));
        case GGML_OP_CONV_3D:
            return (op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32) &&
                   op->src[1]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]) && ggml_is_contiguous(op);
        case GGML_OP_CONV_2D_DW:
            return (op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32) &&
                   op->src[1]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32;
        case GGML_OP_CONV_TRANSPOSE_2D:
        case GGML_OP_POOL_1D:
        case GGML_OP_POOL_2D:
            return true;
        case GGML_OP_ACC:
            // TODO: extend support like so:
            //return ggml_is_contiguous_rows(op->src[0]) && ggml_is_contiguous_rows(op->src[1]);
            return ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]);
        case GGML_OP_SUM:
            return ggml_is_contiguously_allocated(op->src[0]);
        case GGML_OP_TOP_K:
            return op->src[0]->ne[0] <= INT_MAX;
        case GGML_OP_ARGSORT:
#ifndef GGML_CUDA_USE_CUB
            {
                // bitonic path: the padded row must fit in shared memory
                int64_t ncols_pad = 1;
                while (ncols_pad < op->src[0]->ne[0]) {
                    ncols_pad *= 2;
                }
                return ncols_pad * sizeof(int) <= ggml_cuda_info().devices[dev_ctx->device].smpb;
            }
#else
            return op->src[0]->ne[0] <= INT_MAX;
#endif
        case GGML_OP_SUM_ROWS:
            return op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 && ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_MEAN:
            return op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 && ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_GROUP_NORM:
            return ggml_is_contiguous(op->src[0]);
        case GGML_OP_PAD:
            return true;
        case GGML_OP_UPSCALE:
        case GGML_OP_PAD_REFLECT_1D:
        case GGML_OP_ARANGE:
        case GGML_OP_TIMESTEP_EMBEDDING:
        case GGML_OP_LEAKY_RELU:
        case GGML_OP_RWKV_WKV6:
        case GGML_OP_GATED_LINEAR_ATTN:
        case GGML_OP_RWKV_WKV7:
            return true;
        case GGML_OP_GATED_DELTA_NET:
            return true;
        case GGML_OP_DSV4_HC_COMB:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                op->src[2]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32;
        case GGML_OP_DSV4_HC_PRE:
            // qwen4exp gated form on RDNA3.5: the unfused graph goes through the hc_mix fusion, which is faster.
            // Qwen3.8-Flash-Next Q2_0, gfx1151, both HC ops unfused vs fused: pp2048 908.7 vs 832.5 t/s, tg128 30.2 vs 30.7.
            // Remove once the fused kernels beat the hc_mix/hc_combine fusions at prefill.
            if (ggml_get_op_params_i32(op, 1) != 0 && GGML_CUDA_CC_IS_RDNA3_5(ggml_cuda_info().devices[dev_ctx->device].cc)) {
                return false;
            }
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                op->type == GGML_TYPE_F32;
        case GGML_OP_DSV4_HC_POST:
            // identity-comb (qwen4exp) form on RDNA3.5: the unfused graph goes through the hc_combine fusion, see DSV4_HC_PRE
            if (op->src[3] == nullptr && GGML_CUDA_CC_IS_RDNA3_5(ggml_cuda_info().devices[dev_ctx->device].cc)) {
                return false;
            }
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                op->src[2]->type == GGML_TYPE_F32 && (op->src[3] == nullptr || op->src[3]->type == GGML_TYPE_F32) &&
                op->type == GGML_TYPE_F32;
        case GGML_OP_FLASH_ATTN_EXT:
            // the indexed bias is not implemented here yet; the graph then builds the dense bias mask
            return !ggml_flash_attn_ext_has_indexed_bias(op) && ggml_cuda_flash_attn_ext_supported(dev_ctx->device, op);
        case GGML_OP_CROSS_ENTROPY_LOSS:
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
        case GGML_OP_OPT_STEP_ADAMW:
        case GGML_OP_OPT_STEP_SGD:
        case GGML_OP_FILL:
        case GGML_OP_CUMSUM:
        case GGML_OP_TRI:
        case GGML_OP_DIAG:
        case GGML_OP_SOLVE_TRI:
            return true;
        case GGML_OP_LIGHTNING_INDEXER:
            return ggml_cuda_lightning_indexer_supported(dev_ctx->device, op);
#ifdef GGML_USE_EXL3
        case GGML_OP_EXL3_MUL_MAT:
            return ggml_cuda_exl3_supports_op(dev_ctx->device, op);
        case GGML_OP_EXL3_MUL_MAT_ID:
            return ggml_cuda_exl3_mul_mat_id_supports_op(dev_ctx->device, op);
        case GGML_OP_EXL3_GET_ROWS:
            return ggml_cuda_exl3_get_rows_supports_op(dev_ctx->device, op);
#endif
        case GGML_OP_TOP_K_MASK:
            return op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_F32;

        default:
            return false;
    }
}

static bool ggml_backend_cuda_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;
    const bool integrated = ggml_cuda_info().devices[dev_ctx->device].integrated;
    return (ggml_backend_buft_is_cuda(buft) && buft->device == dev) || (integrated && ggml_backend_buft_is_cuda_host(buft));
}

static int64_t get_op_batch_size(const ggml_tensor * op) {
    switch (op->op) {
        case GGML_OP_GET_ROWS:
        case GGML_OP_EXL3_GET_ROWS:
            return 0;
        case GGML_OP_MUL_MAT:
            return op->ne[1];
        case GGML_OP_MUL_MAT_ID:
        case GGML_OP_EXL3_MUL_MAT_ID:
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK:
            return op->ne[2];
        default:
            return ggml_nrows(op);
    }
}

static bool ggml_backend_cuda_device_offload_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;

    return get_op_batch_size(op) >= dev_ctx->op_offload_min_batch_size;
}

static ggml_backend_event_t ggml_backend_cuda_device_event_new(ggml_backend_dev_t dev) {
#ifdef GGML_CUDA_NO_PEER_COPY
    GGML_UNUSED(dev);
    return nullptr;
#else
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *)dev->context;

    ggml_cuda_set_device(dev_ctx->device);

    cudaEvent_t event;
    CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));

    return new ggml_backend_event {
        /* .device  = */ dev,
        /* .context = */ event,
    };
#endif
}

static void ggml_backend_cuda_device_event_free(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    GGML_UNUSED(dev);

    CUDA_CHECK(cudaEventDestroy((cudaEvent_t)event->context));
    delete event;
}

static void ggml_backend_cuda_device_event_synchronize(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    GGML_UNUSED(dev);
    CUDA_CHECK(cudaEventSynchronize((cudaEvent_t)event->context));
}

static const ggml_backend_device_i ggml_backend_cuda_device_interface = {
    /* .get_name                = */ ggml_backend_cuda_device_get_name,
    /* .get_description         = */ ggml_backend_cuda_device_get_description,
    /* .get_memory              = */ ggml_backend_cuda_device_get_memory,
    /* .get_type                = */ ggml_backend_cuda_device_get_type,
    /* .get_props               = */ ggml_backend_cuda_device_get_props,
    /* .init_backend            = */ ggml_backend_cuda_device_init_backend,
    /* .get_buffer_type         = */ ggml_backend_cuda_device_get_buffer_type,
    /* .get_host_buffer_type    = */ ggml_backend_cuda_device_get_host_buffer_type,
    /* .buffer_from_host_ptr    = */ NULL,
    /* .supports_op             = */ ggml_backend_cuda_device_supports_op,
    /* .supports_buft           = */ ggml_backend_cuda_device_supports_buft,
    /* .offload_op              = */ ggml_backend_cuda_device_offload_op,
    /* .event_new               = */ ggml_backend_cuda_device_event_new,
    /* .event_free              = */ ggml_backend_cuda_device_event_free,
    /* .event_synchronize       = */ ggml_backend_cuda_device_event_synchronize,
};

// backend reg

struct ggml_backend_cuda_reg_context {
    std::vector<ggml_backend_dev_t> devices;
};

static const char * ggml_backend_cuda_reg_get_name(ggml_backend_reg_t reg) {
    GGML_UNUSED(reg);
    return GGML_CUDA_NAME;
}

static size_t ggml_backend_cuda_reg_get_device_count(ggml_backend_reg_t reg) {
    ggml_backend_cuda_reg_context * ctx = (ggml_backend_cuda_reg_context *)reg->context;
    return ctx->devices.size();
}

static ggml_backend_dev_t ggml_backend_cuda_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    ggml_backend_cuda_reg_context * ctx = (ggml_backend_cuda_reg_context *)reg->context;
    GGML_ASSERT(index < ctx->devices.size());
    return ctx->devices[index];
}

static ggml_backend_feature * ggml_backend_cuda_get_features(ggml_backend_reg_t reg) {
    static std::vector<ggml_backend_feature> features = []() {
        std::vector<ggml_backend_feature> features;
    #define _STRINGIFY(...) #__VA_ARGS__
    #define STRINGIFY(...) _STRINGIFY(__VA_ARGS__)

    #ifdef __CUDA_ARCH_LIST__
        features.push_back({ "ARCHS", STRINGIFY(__CUDA_ARCH_LIST__) });
    #endif

    #ifdef GGML_CUDA_FORCE_MMQ
        features.push_back({ "FORCE_MMQ", "1" });
    #endif

    #ifdef GGML_CUDA_FORCE_CUBLAS
        features.push_back({ "FORCE_CUBLAS", "1" });
    #endif

    #ifndef GGML_USE_VMM
        features.push_back({ "NO_VMM", "1" });
    #endif

    #ifdef GGML_CUDA_NO_PEER_COPY
        features.push_back({ "NO_PEER_COPY", "1" });
    #endif

    #ifdef GGML_CUDA_USE_GRAPHS
        features.push_back({ "USE_GRAPHS", "1" });
    #endif

    #ifdef GGML_CUDA_FA_QUANTS
        features.push_back({ "FA_QUANTS", GGML_CUDA_FA_QUANTS });
    #endif

    {
        const auto & info = ggml_cuda_info();
        bool has_fp8 = false;
        bool has_fp4 = false;
        for (int id = 0; id < info.device_count; ++id) {
            has_fp8 |= fp8_mma_hardware_available(info.devices[id].cc);
            has_fp4 |= blackwell_mma_available(info.devices[id].cc);
            if (has_fp8 && has_fp4) {
                break;
            }
        }
        if (has_fp8) {
            features.push_back({ "NATIVE_FP8", "1"});
        }
        if (has_fp4) {
            features.push_back({ "BLACKWELL_NATIVE_FP4", "1"});
        }
    }

    #undef _STRINGIFY
    #undef STRINGIFY

        features.push_back({ nullptr, nullptr });

        return features;
    }();

    return features.data();

    GGML_UNUSED(reg);
}

// Debug / test-only hooks (unstable ABI).
#if defined(GGML_USE_HIP)
static bool ggml_backend_debug_fattn_gqa16_supported(ggml_backend_t backend) {
    if (!backend || !ggml_backend_is_cuda(backend)) {
        return false;
    }
    const ggml_backend_cuda_context * ctx = (const ggml_backend_cuda_context *) backend->context;
    return ggml_cuda_fattn_gqa16_device_supported(ctx->device);
}

static uint64_t ggml_backend_debug_fattn_gqa16_dispatch_count(ggml_backend_t backend) {
    if (!backend || !ggml_backend_is_cuda(backend)) {
        return 0;
    }
    const ggml_backend_cuda_context * ctx = (const ggml_backend_cuda_context *) backend->context;
    return ctx->fattn_gqa16_dispatches;
}

static void ggml_backend_debug_fattn_gqa16_set_scratch_fail(ggml_backend_t backend, bool fail) {
    if (!backend || !ggml_backend_is_cuda(backend)) {
        return;
    }
    ggml_backend_cuda_context * ctx = (ggml_backend_cuda_context *) backend->context;
    for (int i = 0; i < GGML_CUDA_MAX_DEVICES; ++i) {
        for (int j = 0; j < GGML_CUDA_MAX_STREAMS; ++j) {
            if (ctx->streams[i][j]) {
                ggml_cuda_set_device(i);
                CUDA_CHECK(cudaStreamSynchronize(ctx->streams[i][j]));
            }
        }
    }
    ggml_cuda_set_device(ctx->device);
#ifdef USE_CUDA_GRAPH
    ctx->cuda_graphs.clear();
#endif
    ggml_cuda_fattn_gqa16_free_scratch(*ctx);
    ctx->fattn_gqa16_scratch_inject_fail = fail;
    ctx->fattn_gqa16_plan_gen++;
}
#endif

static void ggml_backend_debug_graph_stats(ggml_backend_t backend, uint64_t * captures, uint64_t * replays) {
    if (!backend || !ggml_backend_is_cuda(backend)) {
        if (captures) *captures = 0;
        if (replays)  *replays  = 0;
        return;
    }
    const ggml_backend_cuda_context * ctx = (const ggml_backend_cuda_context *) backend->context;
    if (captures) *captures = ctx->graph_captures;
    if (replays)  *replays  = ctx->graph_replays;
}

static bool ggml_backend_debug_graphs_enabled(ggml_backend_t backend) {
    if (!backend || !ggml_backend_is_cuda(backend)) {
        return false;
    }
#ifdef USE_CUDA_GRAPH
    const ggml_backend_cuda_context * ctx = (const ggml_backend_cuda_context *) backend->context;
    return ggml_cuda_info().devices[ctx->device].cc >= GGML_CUDA_CC_VOLTA &&
           ggml_cuda_graph{}.is_enabled();
#else
    return false;
#endif
}

// opt this backend context in to the BF16 WMMA matmul path (mmb); call before the first graph
static void ggml_backend_cuda_set_mmb_enabled(ggml_backend_t backend, bool enable) {
    GGML_ASSERT(ggml_backend_is_cuda(backend));
    ((ggml_backend_cuda_context *) backend->context)->mmb_opt_in = enable;
}

// let the mmb path of this backend context take GEMMs from 32 rows instead of 512 (see mmb_min_t); call before the first graph
static void ggml_backend_cuda_set_mmb_small_batch(ggml_backend_t backend, bool enable) {
    GGML_ASSERT(ggml_backend_is_cuda(backend));
    ((ggml_backend_cuda_context *) backend->context)->mmb_small_batch = enable;
}

// opt this backend context in to dense Q4_K in-place tile repacking; call before the first graph
static void ggml_backend_cuda_set_q4k_tile_enabled(ggml_backend_t backend, bool enable) {
    GGML_ASSERT(ggml_backend_is_cuda(backend));
    ggml_backend_cuda_context * ctx = (ggml_backend_cuda_context *) backend->context;
    ctx->q4k_tile_opt_in = enable;
    ctx->q4k_tile_scanned_uids.clear();
}

static bool ggml_backend_debug_q4k_tile_supported(ggml_backend_dev_t dev) {
    const ggml_backend_cuda_device_context * ctx = (const ggml_backend_cuda_device_context *) dev->context;
    return GGML_CUDA_CC_IS_RDNA3_5(ggml_cuda_info().devices[ctx->device].cc);
}

static bool ggml_backend_debug_q4k_tile_is_packed(const ggml_tensor * tensor) {
    return ggml_cuda_mmb_q4k_tile_packed(tensor);
}

static uint64_t ggml_backend_debug_q4k_tile_dispatch_count(int kind) {
    return ggml_cuda_mmb_q4k_tile_dispatch_count(kind);
}

static uint64_t ggml_backend_debug_q4k_tile_verify_stats(int kind) {
    return ggml_cuda_mmb_q4k_tile_verify_stats(kind);
}

#ifdef GGML_CUDA_Q4K_TILE_TEST_HOOKS
static void ggml_backend_debug_q4k_tile_set_fault_inject(int mode, size_t byte_off, size_t nbytes, int count) {
    ggml_cuda_mmb_q4k_tile_set_fault_inject(mode, byte_off, nbytes, count);
}
#endif

static void ggml_backend_cuda_set_weight_prefetch(ggml_backend_t backend, bool enable) {
    GGML_ASSERT(ggml_backend_is_cuda(backend));
    ggml_backend_cuda_context * ctx = (ggml_backend_cuda_context *) backend->context;
    if (enable && ctx->pf_sink == nullptr) {
        ggml_cuda_set_device(ctx->device);
        CUDA_CHECK(cudaEventCreateWithFlags(&ctx->pf_ev[0], cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&ctx->pf_ev[1], cudaEventDisableTiming));
        CUDA_CHECK(cudaMalloc((void **) &ctx->pf_sink, sizeof(float)));
    }
    ctx->weight_prefetch = enable;
}

static int ggml_backend_cuda_device_get_cc(ggml_backend_dev_t dev) {
    const ggml_backend_cuda_device_context * ctx = (const ggml_backend_cuda_device_context *) dev->context;
    return ggml_cuda_info().devices[ctx->device].cc;
}

static void * ggml_backend_cuda_reg_get_proc_address(ggml_backend_reg_t reg, const char * name) {
    GGML_UNUSED(reg);
    if (strcmp(name, "ggml_backend_cuda_device_get_cc") == 0) {
        return (void *)ggml_backend_cuda_device_get_cc;
    }
    if (strcmp(name, "ggml_backend_cuda_set_weight_prefetch") == 0) {
        return (void *)ggml_backend_cuda_set_weight_prefetch;
    }
    if (strcmp(name, "ggml_backend_cuda_set_mmb_enabled") == 0) {
        return (void *)ggml_backend_cuda_set_mmb_enabled;
    }
    if (strcmp(name, "ggml_backend_cuda_set_mmb_small_batch") == 0) {
        return (void *)ggml_backend_cuda_set_mmb_small_batch;
    }
    if (strcmp(name, "ggml_backend_cuda_set_q4k_tile_enabled") == 0) {
        return (void *)ggml_backend_cuda_set_q4k_tile_enabled;
    }
    if (strcmp(name, "ggml_backend_debug_q4k_tile_supported") == 0) {
        return (void *)ggml_backend_debug_q4k_tile_supported;
    }
    if (strcmp(name, "ggml_backend_debug_q4k_tile_is_packed") == 0) {
        return (void *)ggml_backend_debug_q4k_tile_is_packed;
    }
    if (strcmp(name, "ggml_backend_debug_q4k_tile_dispatch_count") == 0) {
        return (void *)ggml_backend_debug_q4k_tile_dispatch_count;
    }
    if (strcmp(name, "ggml_backend_debug_q4k_tile_verify_stats") == 0) {
        return (void *)ggml_backend_debug_q4k_tile_verify_stats;
    }
#ifdef GGML_CUDA_Q4K_TILE_TEST_HOOKS
    if (strcmp(name, "ggml_backend_debug_q4k_tile_set_fault_inject") == 0) {
        return (void *)ggml_backend_debug_q4k_tile_set_fault_inject;
    }
#endif
    if (strcmp(name, "ggml_backend_comm_init") == 0) {
        return (void *)ggml_backend_cuda_comm_init;
    }
    if (strcmp(name, "ggml_backend_comm_free") == 0) {
        return (void *)ggml_backend_cuda_comm_free;
    }
    if (strcmp(name, "ggml_backend_comm_allreduce_tensor") == 0) {
        return (void *)ggml_backend_cuda_comm_allreduce_tensor;
    }
#ifdef GGML_USE_NCCL
    if (strcmp(name, "ggml_backend_comm_init_rank") == 0) {
        return (void *)ggml_backend_cuda_comm_init_rank;
    }
#endif // GGML_USE_NCCL
    if (strcmp(name, "ggml_backend_register_host_buffer") == 0) {
        return (void *)ggml_backend_cuda_register_host_buffer;
    }
    if (strcmp(name, "ggml_backend_unregister_host_buffer") == 0) {
        return (void *)ggml_backend_cuda_unregister_host_buffer;
    }
    if (strcmp(name, "ggml_backend_get_features") == 0) {
        return (void *)ggml_backend_cuda_get_features;
    }
#if defined(GGML_USE_HIP)
    // Debug / test-only hooks (unstable ABI).
    if (strcmp(name, "ggml_backend_debug_fattn_gqa16_supported") == 0) {
        return (void *)ggml_backend_debug_fattn_gqa16_supported;
    }
    if (strcmp(name, "ggml_backend_debug_fattn_gqa16_dispatch_count") == 0) {
        return (void *)ggml_backend_debug_fattn_gqa16_dispatch_count;
    }
    if (strcmp(name, "ggml_backend_debug_fattn_gqa16_set_scratch_fail") == 0) {
        return (void *)ggml_backend_debug_fattn_gqa16_set_scratch_fail;
    }
#endif
    if (strcmp(name, "ggml_backend_debug_graph_stats") == 0) {
        return (void *)ggml_backend_debug_graph_stats;
    }
    if (strcmp(name, "ggml_backend_debug_graphs_enabled") == 0) {
        return (void *)ggml_backend_debug_graphs_enabled;
    }
    return nullptr;
}

static const ggml_backend_reg_i ggml_backend_cuda_reg_interface = {
    /* .get_name          = */ ggml_backend_cuda_reg_get_name,
    /* .get_device_count  = */ ggml_backend_cuda_reg_get_device_count,
    /* .get_device        = */ ggml_backend_cuda_reg_get_device,
    /* .get_proc_address  = */ ggml_backend_cuda_reg_get_proc_address,
};

// backend registry
ggml_backend_reg_t ggml_backend_cuda_reg() {
    static ggml_backend_reg reg;
    static bool initialized = false;

    {
        static std::mutex mutex;
        std::lock_guard<std::mutex> lock(mutex);
        if (!initialized) {
            ggml_backend_cuda_reg_context * ctx = new ggml_backend_cuda_reg_context;
            const int min_batch_size = ggml_cuda_op_offload_min_batch();

            const ggml_cuda_device_info & info = ggml_cuda_info();
            const bool virtual_devices = info.device_count > info.physical_device_count;

            for (int i = 0; i < info.device_count; i++) {
                const int physical_id = info.devices[i].physical_device;

                ggml_backend_cuda_device_context * dev_ctx = new ggml_backend_cuda_device_context;
                dev_ctx->device = i;
                dev_ctx->name = GGML_CUDA_NAME + std::to_string(i);
                dev_ctx->description = ggml_cuda_device_description(i);

                char pci_bus_id[32] = {};
                CUDA_CHECK(cudaDeviceGetPCIBusId(pci_bus_id, sizeof(pci_bus_id), physical_id));
                dev_ctx->pci_bus_id = pci_bus_id;
                if (virtual_devices) {
                    // make the pci bus id unique for virtual devices
                    dev_ctx->pci_bus_id += "-v" + std::to_string(i);
                }
                for (char & c : dev_ctx->pci_bus_id) {
                    c = std::tolower(c);
                }
                dev_ctx->op_offload_min_batch_size = min_batch_size;

                ggml_backend_dev_t dev = new ggml_backend_device {
                    /* .iface   = */ ggml_backend_cuda_device_interface,
                    /* .reg     = */ &reg,
                    /* .context = */ dev_ctx
                };
                ctx->devices.push_back(dev);
            }

            reg = ggml_backend_reg {
                /* .api_version = */ GGML_BACKEND_API_VERSION,
                /* .iface       = */ ggml_backend_cuda_reg_interface,
                /* .context     = */ ctx
            };
        }

        initialized = true;
    }

    return &reg;
}

ggml_backend_t ggml_backend_cuda_init(int device) {
    if (device < 0 || device >= ggml_backend_cuda_get_device_count()) {
        GGML_LOG_ERROR("%s: invalid device %d\n", __func__, device);
        return nullptr;
    }

    ggml_backend_cuda_context * ctx = new ggml_backend_cuda_context(device);
    if (ctx == nullptr) {
        GGML_LOG_ERROR("%s: failed to allocate context\n", __func__);
        return nullptr;
    }

    ggml_backend_t cuda_backend = new ggml_backend {
        /* .guid    = */ ggml_backend_cuda_guid(),
        /* .iface   = */ ggml_backend_cuda_interface,
        /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), device),
        /* .context = */ ctx,
    };

    return cuda_backend;
}

GGML_BACKEND_DL_IMPL(ggml_backend_cuda_reg)
