#pragma once

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <dlfcn.h>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

#define CUDA_CHECK(expr)                                                                 \
    do {                                                                                 \
        cudaError_t _err = (expr);                                                       \
        if (_err != cudaSuccess) {                                                       \
            std::ostringstream _oss;                                                     \
            _oss << "CUDA error at " << __FILE__ << ":" << __LINE__ << " (" << #expr     \
                 << "): " << cudaGetErrorString(_err);                                   \
            throw std::runtime_error(_oss.str());                                        \
        }                                                                                \
    } while (0)

constexpr double kHardVramCeilingGiB = 15.00;

namespace detail {

struct NvmlProcessInfoV2 {
    unsigned int pid;
    unsigned long long usedGpuMemory;
    unsigned int gpuInstanceId;
    unsigned int computeInstanceId;
};

struct NvmlProcessInfoV1 {
    unsigned int pid;
    unsigned long long usedGpuMemory;
};

struct NvmlApi {
    using InitFn = int (*)();
    using GetHandleFn = int (*)(unsigned int, void**);
    using GetProcsV2Fn = int (*)(void*, unsigned int*, NvmlProcessInfoV2*);
    using GetProcsV1Fn = int (*)(void*, unsigned int*, NvmlProcessInfoV1*);

    void* lib = nullptr;
    void* dev = nullptr;
    GetProcsV2Fn get_procs_v3 = nullptr;
    GetProcsV2Fn get_procs_v2 = nullptr;
    GetProcsV1Fn get_procs_v1 = nullptr;
    bool initialized = false;
    bool available = false;

    void init() {
        if (initialized) return;
        initialized = true;
        lib = dlopen("libnvidia-ml.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (!lib) return;
        auto fn_init = reinterpret_cast<InitFn>(dlsym(lib, "nvmlInit_v2"));
        auto fn_handle = reinterpret_cast<GetHandleFn>(dlsym(lib, "nvmlDeviceGetHandleByIndex_v2"));
        if (!fn_init || !fn_handle) return;
        if (fn_init() != 0) return;
        if (fn_handle(0, &dev) != 0) return;
        get_procs_v3 = reinterpret_cast<GetProcsV2Fn>(dlsym(lib, "nvmlDeviceGetComputeRunningProcesses_v3"));
        get_procs_v2 = reinterpret_cast<GetProcsV2Fn>(dlsym(lib, "nvmlDeviceGetComputeRunningProcesses_v2"));
        get_procs_v1 = reinterpret_cast<GetProcsV1Fn>(dlsym(lib, "nvmlDeviceGetComputeRunningProcesses"));
        available = (get_procs_v3 || get_procs_v2 || get_procs_v1);
    }
};

inline NvmlApi& get_nvml_api() {
    static NvmlApi api;
    return api;
}

}

/**
 * @brief Queries NVML for the current process's GPU memory footprint in bytes (0 if unavailable).
 */
inline size_t query_process_vram_bytes() {
    auto& api = detail::get_nvml_api();
    api.init();
    if (!api.available) return 0;

    const unsigned int my_pid = static_cast<unsigned int>(getpid());
    auto query_v2 = [&](detail::NvmlApi::GetProcsV2Fn fn) -> size_t {
        if (!fn) return 0;
        unsigned int count = 64;
        std::vector<detail::NvmlProcessInfoV2> infos(count);
        int rc = fn(api.dev, &count, infos.data());
        if (rc == 7) {
            infos.resize(count + 16);
            count = static_cast<unsigned int>(infos.size());
            rc = fn(api.dev, &count, infos.data());
        }
        if (rc != 0) return 0;
        for (unsigned int i = 0; i < count; ++i) {
            if (infos[i].pid == my_pid) {
                return static_cast<size_t>(infos[i].usedGpuMemory);
            }
        }
        return 0;
    };

    if (size_t b = query_v2(api.get_procs_v3); b > 0) return b;
    if (size_t b = query_v2(api.get_procs_v2); b > 0) return b;
    if (api.get_procs_v1) {
        unsigned int count = 64;
        std::vector<detail::NvmlProcessInfoV1> infos(count);
        if (api.get_procs_v1(api.dev, &count, infos.data()) == 0) {
            for (unsigned int i = 0; i < count; ++i) {
                if (infos[i].pid == my_pid) {
                    return static_cast<size_t>(infos[i].usedGpuMemory);
                }
            }
        }
    }
    return 0;
}

/**
 * @brief Prints arena breakdown, NVML process VRAM, and device free/used telemetry.
 */
inline void print_vram_report(const char* label, size_t weights_bytes, size_t drafter_bytes,
                              size_t kv_bytes, size_t scratch_bytes) {
    size_t free_bytes = 0, total_bytes = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    const double w_mib = static_cast<double>(weights_bytes) / (1024.0 * 1024.0);
    const double dr_mib = static_cast<double>(drafter_bytes) / (1024.0 * 1024.0);
    const double kv_mib = static_cast<double>(kv_bytes) / (1024.0 * 1024.0);
    const double s_mib = static_cast<double>(scratch_bytes) / (1024.0 * 1024.0);
    const size_t arenas_bytes = weights_bytes + drafter_bytes + kv_bytes + scratch_bytes;
    const double arenas_mib = static_cast<double>(arenas_bytes) / (1024.0 * 1024.0);
    const double gpu_used_mib = static_cast<double>(total_bytes - free_bytes) / (1024.0 * 1024.0);
    const double free_mib = static_cast<double>(free_bytes) / (1024.0 * 1024.0);
    const double total_mib = static_cast<double>(total_bytes) / (1024.0 * 1024.0);

    const size_t proc_bytes = query_process_vram_bytes();
    std::printf("[VRAM] %s\n"
                "       arenas:  Weights=%.2f + Drafter=%.2f + KV=%.2f + Scratch=%.2f = %.2f MiB (%.3f GiB)\n",
                label, w_mib, dr_mib, kv_mib, s_mib, arenas_mib, arenas_mib / 1024.0);
    if (proc_bytes > 0) {
        const double proc_mib = static_cast<double>(proc_bytes) / (1024.0 * 1024.0);
        const double proc_gib = proc_mib / 1024.0;
        const double ctx_mib = (proc_bytes >= arenas_bytes)
            ? static_cast<double>(proc_bytes - arenas_bytes) / (1024.0 * 1024.0)
            : 0.0;
        const bool ok = proc_gib <= kHardVramCeilingGiB;
        std::printf("       process: NVML=%.2f MiB (%.3f GiB) [inferred ctx=%.2f MiB] -> %s\n",
                    proc_mib, proc_gib, ctx_mib, ok ? "OK" : "OVER_LIMIT");
    } else {
        std::printf("       process: NVML=unavailable\n");
    }
    std::printf("       global:  used=%.2f MiB (%.3f GiB) | free=%.2f MiB | total=%.2f MiB\n",
                gpu_used_mib, gpu_used_mib / 1024.0, free_mib, total_mib);
}

/**
 * @brief Rounds `n` up to the nearest multiple of power-of-two `alignment`.
 */
inline size_t align_up(size_t n, size_t alignment) {
    return (n + alignment - 1) & ~(alignment - 1);
}
