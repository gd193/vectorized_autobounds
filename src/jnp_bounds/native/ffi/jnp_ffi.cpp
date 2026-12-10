#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <dlfcn.h>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include <xla/ffi/api/ffi.h>

#include "jnp/core/launch.hpp"

namespace {

namespace ffi = xla::ffi;
using jnp::i64;
using std::size_t;

using CpuFn = void (*)(jnp::LaunchArgs, i64, i64);
using CUresult = int;
using CUdevice = int;
using CUcontext = void *;
using CUmodule = void *;
using CUfunction = void *;
using CUstream = void *;

struct CpuKernelState {
    static ffi::TypeId id;
    CpuFn fn;
};

struct CudaKernelState {
    static ffi::TypeId id;
    CUfunction fn;
    int32_t device_ordinal;
};

ffi::TypeId CpuKernelState::id{};
ffi::TypeId CudaKernelState::id{};

struct Artifact {
    std::string path;
    std::string entry;
};

struct CpuKernel {
    void *handle;
    CpuFn fn;
};

struct CudaKernel {
    CUmodule module;
    CUfunction fn;
};

struct CudaDevice {
    CUcontext context = nullptr;
    std::unordered_map<std::string, CudaKernel> kernels;
};

struct Registry {
    std::mutex mutex;
    std::string cache_dir;
    std::unordered_map<std::string, Artifact> cpu_artifacts;
    std::unordered_map<std::string, Artifact> cuda_artifacts;
    std::unordered_map<std::string, CpuKernel> cpu_kernels;
    std::unordered_map<int32_t, CudaDevice> cuda_devices;
};

Registry &registry() {
    static Registry instance;
    return instance;
}

// The caller holds the registry lock for lookup and kernel loading.
Artifact resolve_artifact(const Registry &reg, const std::string &key, bool is_cuda) {
    const auto &artifacts = is_cuda ? reg.cuda_artifacts : reg.cpu_artifacts;
    if (const auto it = artifacts.find(key); it != artifacts.end()) {
        return it->second;
    }
    const char *env = std::getenv("JNP_BOUNDS_CACHE_DIR");
    const std::string dir =
        reg.cache_dir.empty() ? (env && *env ? env : "/tmp/jnp_bounds_cache") : reg.cache_dir;
    return {dir + "/" + key + (is_cuda ? ".cubin" : ".so"), "jnp_entry"};
}

struct CudaDriver {
    CUresult (*init)(unsigned int);
    CUresult (*device_get)(CUdevice *, int);
    CUresult (*primary_ctx_retain)(CUcontext *, CUdevice);
    CUresult (*ctx_push)(CUcontext);
    CUresult (*ctx_pop)(CUcontext *);
    CUresult (*module_load)(CUmodule *, const void *);
    CUresult (*module_get_function)(CUfunction *, CUmodule, const char *);
    CUresult (*module_unload)(CUmodule);
    CUresult (*launch)(CUfunction, unsigned int, unsigned int, unsigned int, unsigned int,
                       unsigned int, unsigned int, unsigned int, CUstream, void **, void **);
    CUresult (*error_name)(CUresult, const char **);
    CUresult (*error_string)(CUresult, const char **);

    ffi::Error error(const char *operation, CUresult result) const {
        const char *name = nullptr;
        const char *detail = nullptr;
        error_name(result, &name);
        error_string(result, &detail);
        return ffi::Error::Internal(std::string(operation) + " failed (" +
                                    (name ? name : std::to_string(result)) +
                                    "): " + (detail ? detail : "no CUDA error description"));
    }
};

template <class Fn> bool load_symbol(void *handle, const char *name, Fn &fn) {
    fn = reinterpret_cast<Fn>(dlsym(handle, name));
    return fn != nullptr;
}

std::string loader_error() {
    const char *detail = dlerror();
    return detail ? detail : "no loader diagnostic";
}

// Only CUDA instantiate initializes the driver. Execute reads the resulting function table.
CudaDriver cuda{};
ffi::Error cuda_init_error;
std::once_flag cuda_init_once;

void init_cuda_driver() {
    void *handle = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!handle) {
        cuda_init_error = ffi::Error::Internal("Loading libcuda.so.1: " + loader_error());
        return;
    }
    if (!load_symbol(handle, "cuInit", cuda.init) ||
        !load_symbol(handle, "cuDeviceGet", cuda.device_get) ||
        !load_symbol(handle, "cuDevicePrimaryCtxRetain", cuda.primary_ctx_retain) ||
        !load_symbol(handle, "cuCtxPushCurrent_v2", cuda.ctx_push) ||
        !load_symbol(handle, "cuCtxPopCurrent_v2", cuda.ctx_pop) ||
        !load_symbol(handle, "cuModuleLoadData", cuda.module_load) ||
        !load_symbol(handle, "cuModuleGetFunction", cuda.module_get_function) ||
        !load_symbol(handle, "cuModuleUnload", cuda.module_unload) ||
        !load_symbol(handle, "cuLaunchKernel", cuda.launch) ||
        !load_symbol(handle, "cuGetErrorName", cuda.error_name) ||
        !load_symbol(handle, "cuGetErrorString", cuda.error_string)) {
        cuda_init_error = ffi::Error::Internal("Loading CUDA driver symbols: " + loader_error());
        dlclose(handle);
        return;
    }
    if (const CUresult result = cuda.init(0); result != 0) {
        cuda_init_error = cuda.error("cuInit", result);
        dlclose(handle);
    }
}

ffi::Error validate_schema(int32_t version) {
    if (version != jnp::kLaunchSchemaVersion) {
        return ffi::Error::InvalidArgument("Unsupported jnp launch schema version");
    }
    return ffi::Error::Success();
}

ffi::ErrorOr<std::string> instantiate_key(ffi::Dictionary attrs) {
    auto version = attrs.get<int32_t>("schema_version");
    if (!version) {
        return version.error();
    }
    if (auto error = validate_schema(*version); error.failure()) {
        return error;
    }
    auto key = attrs.get<std::string_view>("artifact_key");
    if (!key) {
        return key.error();
    }
    if (key->empty()) {
        return ffi::Error::InvalidArgument("Empty jnp artifact key");
    }
    return std::string(*key);
}

ffi::ErrorOr<std::unique_ptr<CpuKernelState>> cpu_instantiate(ffi::Dictionary attrs) {
    auto key = instantiate_key(attrs);
    if (!key) {
        return key.error();
    }

    auto &reg = registry();
    const std::lock_guard lock(reg.mutex);
    auto it = reg.cpu_kernels.find(*key);
    if (it == reg.cpu_kernels.end()) {
        const auto artifact = resolve_artifact(reg, *key, false);
        void *handle = dlopen(artifact.path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!handle) {
            return ffi::Error::Internal("Loading " + artifact.path + ": " + loader_error());
        }
        dlerror();
        const auto fn = reinterpret_cast<CpuFn>(dlsym(handle, artifact.entry.c_str()));
        if (!fn) {
            auto error = ffi::Error::Internal("Resolving " + artifact.entry + " in " +
                                              artifact.path + ": " + loader_error());
            dlclose(handle);
            return error;
        }
        it = reg.cpu_kernels.emplace(*key, CpuKernel{handle, fn}).first;
    }
    return std::make_unique<CpuKernelState>(it->second.fn);
}

ffi::ErrorOr<CudaKernel> load_cuda_kernel(CudaDevice &device, int32_t ordinal,
                                          const Artifact &artifact) {
    std::ifstream file(artifact.path, std::ios::binary | std::ios::ate);
    const std::streamsize size = file.tellg();
    if (size <= 0) {
        return ffi::Error::Internal("Opening CUDA artifact " + artifact.path);
    }
    std::vector<char> image(static_cast<size_t>(size));
    if (!file.seekg(0) || !file.read(image.data(), size)) {
        return ffi::Error::Internal("Reading CUDA artifact " + artifact.path);
    }

    if (!device.context) {
        CUdevice dev = 0;
        if (const auto result = cuda.device_get(&dev, ordinal); result != 0) {
            return cuda.error("cuDeviceGet", result);
        }
        CUcontext context = nullptr;
        if (const auto result = cuda.primary_ctx_retain(&context, dev); result != 0) {
            return cuda.error("cuDevicePrimaryCtxRetain", result);
        }
        device.context = context;
    }
    if (const auto result = cuda.ctx_push(device.context); result != 0) {
        return cuda.error("cuCtxPushCurrent_v2", result);
    }

    CudaKernel kernel{};
    const auto load_result = cuda.module_load(&kernel.module, image.data());
    CUresult symbol_result = 0;
    if (load_result == 0) {
        symbol_result = cuda.module_get_function(&kernel.fn, kernel.module, artifact.entry.c_str());
        if (symbol_result != 0) {
            cuda.module_unload(kernel.module);
        }
    }
    CUcontext popped = nullptr;
    const auto pop_result = cuda.ctx_pop(&popped);
    if (pop_result != 0) {
        return cuda.error("cuCtxPopCurrent_v2", pop_result);
    }
    if (load_result != 0) {
        return cuda.error("cuModuleLoadData", load_result);
    }
    if (symbol_result != 0) {
        return cuda.error("cuModuleGetFunction", symbol_result);
    }
    return kernel;
}

ffi::ErrorOr<std::unique_ptr<CudaKernelState>> cuda_initialize(int32_t ordinal,
                                                               ffi::Dictionary attrs) {
    auto key = instantiate_key(attrs);
    if (!key) {
        return key.error();
    }
    std::call_once(cuda_init_once, init_cuda_driver);
    if (cuda_init_error.failure()) {
        return cuda_init_error;
    }

    auto &reg = registry();
    const std::lock_guard lock(reg.mutex);
    auto &device = reg.cuda_devices[ordinal];
    auto it = device.kernels.find(*key);
    if (it == device.kernels.end()) {
        auto kernel = load_cuda_kernel(device, ordinal, resolve_artifact(reg, *key, true));
        if (!kernel) {
            return kernel.error();
        }
        it = device.kernels.emplace(*key, *kernel).first;
    }
    return std::make_unique<CudaKernelState>(it->second.fn, ordinal);
}

using Ranks = ffi::Span<const int32_t>;
using Scalars = ffi::Span<const int64_t>;

constexpr i64 kMaxFastDiv = 0x7fffffff;
constexpr i64 kMaxLanes = std::numeric_limits<i64>::max();

bool product_fits(i64 lhs, i64 rhs) { return rhs == 0 || lhs <= kMaxLanes / rhs; }

ffi::Error buffer_strides(ffi::AnyBuffer::Dimensions dims, int32_t rank,
                          const jnp::VmapLayout &vmap, bool input, i64 *strides) {
    const auto ndim = static_cast<size_t>(vmap.ndim);
    if (rank < 0 || dims.size() != static_cast<size_t>(rank) + ndim) {
        return ffi::Error::InvalidArgument("Buffer rank does not match the jnp launch ranks");
    }

    i64 stride = 1;
    for (size_t d = dims.size(); d > 0;) {
        const i64 extent = dims[--d];
        if (extent < 0 || !product_fits(stride, extent)) {
            return ffi::Error::InvalidArgument("Invalid or overflowing jnp buffer dimensions");
        }
        if (d < ndim) {
            if (extent != vmap.extents[d] && !(input && extent == 1)) {
                return ffi::Error::InvalidArgument("Incompatible jnp vmap buffer dimensions");
            }
            strides[d] = input && extent == 1 && vmap.extents[d] > 1 ? 0 : stride;
        }
        stride *= extent;
    }
    return ffi::Error::Success();
}

ffi::ErrorOr<i64> build_launch_args(ffi::RemainingArgs args, ffi::RemainingRets rets,
                                    int32_t schema_version, Ranks in_ranks, Ranks out_ranks,
                                    i64 batch, Scalars scalars, int32_t block_size,
                                    jnp::LaunchArgs &launch) {
    if (auto error = validate_schema(schema_version); error.failure()) {
        return error;
    }
    if (args.size() != in_ranks.size() || args.size() > jnp::kMaxInputs ||
        rets.size() != out_ranks.size() || rets.size() > jnp::kMaxOutputs || rets.empty() ||
        scalars.size() > jnp::kMaxScalars || batch < 0 || block_size <= 0) {
        return ffi::Error::InvalidArgument("Invalid jnp launch metadata");
    }

    auto first = rets.get<ffi::AnyBuffer>(0);
    if (!first) {
        return first.error();
    }
    const auto first_dims = (*first)->dimensions();
    if (out_ranks[0] < 0 || static_cast<size_t>(out_ranks[0]) > first_dims.size()) {
        return ffi::Error::InvalidArgument("Invalid first jnp output rank");
    }
    const size_t ndim = first_dims.size() - static_cast<size_t>(out_ranks[0]);
    if (ndim > jnp::kMaxVmapDims) {
        return ffi::Error::InvalidArgument("Too many jnp vmap dimensions");
    }

    launch.batch = batch;
    launch.total_vmap = 1;
    if (batch > 0 && batch <= kMaxFastDiv) {
        launch.batch_div = jnp::FastDiv32::make(static_cast<jnp::u32>(batch));
    }
    for (size_t i = 0; i < scalars.size(); ++i) {
        launch.scalars[i] = scalars[i];
    }
    launch.vmap.ndim = static_cast<jnp::i32>(ndim);
    for (size_t d = 0; d < ndim; ++d) {
        const i64 extent = first_dims[d];
        if (extent < 0 || extent > kMaxFastDiv || !product_fits(launch.total_vmap, extent)) {
            return ffi::Error::InvalidArgument("Invalid or overflowing jnp vmap dimensions");
        }
        launch.vmap.extents[d] = static_cast<jnp::i32>(extent);
        launch.vmap.ext_div[d] = jnp::FastDiv32::make(static_cast<jnp::u32>(extent));
        launch.total_vmap *= extent;
    }
    if (!product_fits(launch.total_vmap, batch)) {
        return ffi::Error::InvalidArgument("jnp lane count overflows int64");
    }

    for (size_t i = 0; i < args.size(); ++i) {
        auto buffer = args.get<ffi::AnyBuffer>(i);
        if (!buffer) {
            return buffer.error();
        }
        auto error = buffer_strides(buffer->dimensions(), in_ranks[i], launch.vmap, true,
                                    launch.vmap.in_strides[i]);
        if (error.failure()) {
            return error;
        }
        launch.in[i] = buffer->untyped_data();
    }
    for (size_t o = 0; o < rets.size(); ++o) {
        auto result = o == 0 ? first : rets.get<ffi::AnyBuffer>(o);
        if (!result) {
            return result.error();
        }
        const auto &buffer = **result;
        auto error = buffer_strides(buffer.dimensions(), out_ranks[o], launch.vmap, false,
                                    launch.vmap.out_strides[o]);
        if (error.failure()) {
            return error;
        }
        launch.out[o] = buffer.untyped_data();
    }
    return batch * launch.total_vmap;
}

ffi::Error cpu_execute(CpuKernelState *state, ffi::ThreadPool pool, ffi::RemainingArgs args,
                       ffi::RemainingRets rets, std::string_view, int32_t schema_version,
                       Ranks in_ranks, Ranks out_ranks, int64_t batch, Scalars scalars,
                       int32_t block_size) {
    jnp::LaunchArgs launch{};
    auto lanes = build_launch_args(args, rets, schema_version, in_ranks, out_ranks, batch, scalars,
                                   block_size, launch);
    if (!lanes) {
        return lanes.error();
    }
    const i64 total = *lanes;
    if (total == 0) {
        return ffi::Error::Success();
    }
    const i64 threads = total > 4096 ? pool.num_threads() : 1;
    if (threads <= 1) {
        state->fn(launch, 0, total);
        return ffi::Error::Success();
    }

    const i64 desired = 1 + (total - 1) / 2048;
    const i64 chunks = threads < desired ? threads : desired;
    const i64 chunk_size = total / chunks;
    const i64 extra = total % chunks;
    const auto run = [fn = state->fn, &launch, chunk_size, extra](i64 chunk) {
        const i64 begin = chunk * chunk_size + (chunk < extra ? chunk : extra);
        const i64 end = begin + chunk_size + (chunk < extra ? 1 : 0);
        fn(launch, begin, end);
    };
    // Workers own the counter until their final notify completes.
    auto remaining = std::make_shared<std::atomic<i64>>(chunks - 1);
    for (i64 chunk = 1; chunk < chunks; ++chunk) {
        pool.Schedule([run, remaining, chunk] {
            run(chunk);
            if (remaining->fetch_sub(1) == 1) {
                remaining->notify_one();
            }
        });
    }
    run(0);
    for (i64 count = remaining->load(); count != 0; count = remaining->load()) {
        remaining->wait(count);
    }
    return ffi::Error::Success();
}

ffi::Error cuda_execute(CudaKernelState *state, CUstream stream, ffi::RemainingArgs args,
                        ffi::RemainingRets rets, std::string_view, int32_t schema_version,
                        Ranks in_ranks, Ranks out_ranks, int64_t batch, Scalars scalars,
                        int32_t block_size) {
    jnp::LaunchArgs launch{};
    auto lanes = build_launch_args(args, rets, schema_version, in_ranks, out_ranks, batch, scalars,
                                   block_size, launch);
    if (!lanes) {
        return lanes.error();
    }
    if (*lanes == 0) {
        return ffi::Error::Success();
    }

    const auto block = static_cast<uint32_t>(block_size);
    const i64 blocks = 1 + (*lanes - 1) / block;
    const auto grid_x = static_cast<uint32_t>(blocks > 262140 ? 262140 : blocks);
    void *kernel_params[] = {&launch};
    const auto result =
        cuda.launch(state->fn, grid_x, 1, 1, block, 1, 1, 0, stream, kernel_params, nullptr);
    return result == 0 ? ffi::Error::Success() : cuda.error("cuLaunchKernel", result);
}

template <class State, ffi::ExecutionStage StateStage, class Context> auto bind_execute() {
    return ffi::Ffi::Bind()
        .template Ctx<ffi::State<State, StateStage>>()
        .template Ctx<Context>()
        .RemainingArgs()
        .RemainingRets()
        .template Attr<std::string_view>("artifact_key")
        .template Attr<int32_t>("schema_version")
        .template Attr<Ranks>("in_ranks")
        .template Attr<Ranks>("out_ranks")
        .template Attr<int64_t>("batch")
        .template Attr<Scalars>("scalars")
        .template Attr<int32_t>("block_size");
}

} // namespace

extern "C" int jnp_register_artifact(const char *artifact_key, int is_cuda,
                                     const char *artifact_path, const char *entry_name) {
    if (!artifact_key || !*artifact_key || !artifact_path || !*artifact_path || !entry_name ||
        !*entry_name) {
        return 1;
    }
    try {
        auto &reg = registry();
        const std::lock_guard lock(reg.mutex);
        auto &artifacts = is_cuda ? reg.cuda_artifacts : reg.cpu_artifacts;
        artifacts.insert_or_assign(artifact_key, Artifact{artifact_path, entry_name});
        return 0;
    } catch (...) {
        return 1;
    }
}

extern "C" int jnp_set_cache_dir(const char *cache_dir) {
    try {
        auto &reg = registry();
        const std::lock_guard lock(reg.mutex);
        reg.cache_dir = cache_dir ? cache_dir : "";
        return 0;
    } catch (...) {
        return 1;
    }
}

extern "C" void *jnp_cpu_state_type_id() { return &CpuKernelState::id; }

extern "C" void *jnp_cpu_state_type_info() {
    static auto info = ffi::MakeTypeInfo<CpuKernelState>();
    return &info;
}

extern "C" void *jnp_cuda_state_type_id() { return &CudaKernelState::id; }

extern "C" void *jnp_cuda_state_type_info() {
    static auto info = ffi::MakeTypeInfo<CudaKernelState>();
    return &info;
}

// XLA forwards the full attribute dictionary to instantiate/initialize as well as execute.
// CUDA loads per-device modules in initialize, where DeviceOrdinal is bound and outside
// command-buffer capture.
XLA_FFI_DEFINE_HANDLER_SYMBOL(jnp_cpu_instantiate, cpu_instantiate,
                              ffi::Ffi::Bind<ffi::ExecutionStage::kInstantiate>().Attrs());
XLA_FFI_DEFINE_HANDLER_SYMBOL(
    jnp_cuda_initialize, cuda_initialize,
    ffi::Ffi::Bind<ffi::ExecutionStage::kInitialize>().Ctx<ffi::DeviceOrdinal>().Attrs());
XLA_FFI_DEFINE_HANDLER_SYMBOL(
    jnp_cpu_execute, cpu_execute,
    (bind_execute<CpuKernelState, ffi::ExecutionStage::kInstantiate, ffi::ThreadPool>()));
XLA_FFI_DEFINE_HANDLER_SYMBOL(
    jnp_cuda_execute, cuda_execute,
    (bind_execute<CudaKernelState, ffi::ExecutionStage::kInitialize,
                  ffi::PlatformStream<CUstream>>()),
    {ffi::Traits::kCmdBufferCompatible});
