#include "ggml-backend.h"
#include "../ggml/src/ggml-backend-impl.h"
#include "ggml-cpp.h"
#include "ggml.h"

struct test_backend_context {
    int synchronize_count = 0;
};

static const char * test_backend_name(ggml_backend_t) {
    return "test";
}

static void test_backend_synchronize(ggml_backend_t backend) {
    auto * context = static_cast<test_backend_context *>(backend->context);
    context->synchronize_count++;
}

static ggml_status test_backend_graph_compute(ggml_backend_t, ggml_cgraph *) {
    return GGML_STATUS_SUCCESS;
}

static const char * test_device_name(ggml_backend_dev_t) {
    return "test";
}

static enum ggml_backend_dev_type test_device_type(ggml_backend_dev_t) {
    return GGML_BACKEND_DEVICE_TYPE_CPU;
}

static bool test_device_supports_op(ggml_backend_dev_t, const ggml_tensor *) {
    return true;
}

static bool test_device_supports_buft(ggml_backend_dev_t, ggml_backend_buffer_type_t buft) {
    return buft == ggml_backend_cpu_buffer_type();
}

// a device that computes with the CPU backend: it reads host memory, but the CPU backend cannot read its buffers
static ggml_backend_t cpu_backend;

static ggml_backend_buffer_type uma_buft;

static ggml_status uma_backend_graph_compute(ggml_backend_t, ggml_cgraph * graph) {
    return ggml_backend_graph_compute(cpu_backend, graph);
}

static void uma_device_get_props(ggml_backend_dev_t, ggml_backend_dev_props * props) {
    *props = {};
    props->caps.async = true;
}

static enum ggml_backend_dev_type uma_device_type(ggml_backend_dev_t) {
    return GGML_BACKEND_DEVICE_TYPE_IGPU;
}

static bool uma_device_supports_buft(ggml_backend_dev_t, ggml_backend_buffer_type_t buft) {
    return buft == &uma_buft || buft == ggml_backend_cpu_buffer_type();
}

static const char * uma_buft_name(ggml_backend_buffer_type_t) {
    return "uma";
}

static size_t uma_buft_alignment(ggml_backend_buffer_type_t) {
    return ggml_backend_buft_get_alignment(ggml_backend_cpu_buffer_type());
}

static ggml_backend_buffer_t uma_buft_alloc(ggml_backend_buffer_type_t buft, size_t size) {
    ggml_backend_buffer_t buffer = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), size);
    if (buffer != nullptr) {
        buffer->buft = buft;
    }
    return buffer;
}

// a reused graph must read the split input copies of the current ring slot
static void test_split_input_copies(bool parallel) {
    test_backend_context context;

    ggml_backend_device device = {};
    device.iface.get_name      = test_device_name;
    device.iface.get_type      = uma_device_type;
    device.iface.get_props     = uma_device_get_props;
    device.iface.supports_op   = test_device_supports_op;
    device.iface.supports_buft = uma_device_supports_buft;

    uma_buft = {};
    uma_buft.iface.get_name      = uma_buft_name;
    uma_buft.iface.get_alignment = uma_buft_alignment;
    uma_buft.iface.alloc_buffer  = uma_buft_alloc;
    uma_buft.device              = &device;

    ggml_backend backend        = {};
    backend.iface.get_name      = test_backend_name;
    backend.iface.synchronize   = test_backend_synchronize;
    backend.iface.graph_compute = uma_backend_graph_compute;
    backend.device              = &device;
    backend.context             = &context;

    ggml_backend_t backends[] = { &backend, cpu_backend };
    ggml_backend_buffer_type_t bufts[] = { &uma_buft, ggml_backend_cpu_buffer_type() };
    ggml_backend_sched_ptr sched(ggml_backend_sched_new(backends, bufts, 2, 64, parallel, false));
    GGML_ASSERT(ggml_backend_sched_get_n_copies(sched.get()) > 1);

    ggml_init_params params = {};
    params.mem_size         = 16*ggml_tensor_overhead() + ggml_graph_overhead();
    params.no_alloc         = true;
    ggml_context_ptr ctx(ggml_init(params));

    ggml_tensor * input = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 4);
    ggml_set_input(input);

    ggml_tensor * a = ggml_scale(ctx.get(), input, 2.0f); // device
    ggml_tensor * b = ggml_scale(ctx.get(), a, 3.0f);     // CPU, reads a copy of a
    ggml_tensor * c = ggml_scale(ctx.get(), b, 1.0f);     // device
    ggml_tensor * d = ggml_add(ctx.get(), c, a);          // CPU, reads the same copy of a in a later split
    ggml_set_output(d);

    ggml_cgraph * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, d);

    ggml_backend_sched_set_tensor_backend(sched.get(), a, &backend);
    ggml_backend_sched_set_tensor_backend(sched.get(), b, cpu_backend);
    ggml_backend_sched_set_tensor_backend(sched.get(), c, &backend);
    ggml_backend_sched_set_tensor_backend(sched.get(), d, cpu_backend);
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched.get(), graph));
    GGML_ASSERT(ggml_backend_sched_get_n_splits(sched.get()) == 4);

    // no ggml_backend_sched_synchronize between the computes: it stops the rotation
    for (int i = 1; i <= 2*ggml_backend_sched_get_n_copies(sched.get()) + 1; i++) {
        ggml_backend_sched_prepare_inputs(sched.get());

        const float x[4] = { 1.0f*i, 2.0f*i, 3.0f*i, 4.0f*i };
        ggml_backend_tensor_set(input, x, 0, sizeof(x));
        GGML_ASSERT(ggml_backend_sched_graph_compute_async(sched.get(), graph) == GGML_STATUS_SUCCESS);

        float y[4];
        ggml_backend_tensor_get(d, y, 0, sizeof(y));
        for (int j = 0; j < 4; j++) {
            GGML_ASSERT(y[j] == 8.0f*x[j]);
        }
    }
}

int main() {
    test_backend_context context;

    ggml_backend_device device = {};
    device.iface.get_name      = test_device_name;
    device.iface.get_type      = test_device_type;
    device.iface.supports_op   = test_device_supports_op;
    device.iface.supports_buft = test_device_supports_buft;

    ggml_backend backend        = {};
    backend.iface.get_name      = test_backend_name;
    backend.iface.synchronize   = test_backend_synchronize;
    backend.iface.graph_compute = test_backend_graph_compute;
    backend.device              = &device;
    backend.context             = &context;

    ggml_backend_t backends[] = { &backend };
    ggml_backend_buffer_type_t bufts[] = { ggml_backend_cpu_buffer_type() };
    ggml_backend_sched_ptr sched(ggml_backend_sched_new(backends, bufts, 1, 16, false, false));

    ggml_init_params params = {};
    params.mem_size         = 4*ggml_tensor_overhead() + ggml_graph_overhead();
    params.no_alloc         = true;
    ggml_context_ptr ctx(ggml_init(params));

    ggml_tensor * input = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 4);
    ggml_set_input(input);
    ggml_tensor * output = ggml_scale(ctx.get(), input, 2.0f);
    ggml_set_output(output);

    ggml_cgraph * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, output);

    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched.get(), graph));
    GGML_ASSERT(ggml_backend_sched_graph_compute_async(sched.get(), graph) == GGML_STATUS_SUCCESS);
    GGML_ASSERT(context.synchronize_count == 0);

    ggml_backend_sched_prepare_inputs(sched.get());
    GGML_ASSERT(context.synchronize_count == 0);

    ggml_backend_load_all();
    cpu_backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    GGML_ASSERT(cpu_backend != nullptr);
    test_split_input_copies(false);
    test_split_input_copies(true);
    ggml_backend_free(cpu_backend);

    return 0;
}
