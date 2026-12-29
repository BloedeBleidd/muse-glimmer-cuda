#pragma once

#include "../common/step_params.hpp"
#include "exl3_common.cuh"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace mge::kv {

constexpr int kSwaRing = kWindow + kWideM;
constexpr int kMaxSeqDefault = 524288;
constexpr int kTcSplits = 32;
constexpr int kSwaTcSplits = 8;
constexpr int kWideSplits = 2;
constexpr int kDevStep = 65536;
constexpr int kDevMin = 8192;
constexpr int kStageBlocks = 16;

static_assert(kSwaRing % 16 == 0 && kSwaRing >= kWindow + kWideM);

inline constexpr bool is_full_layer(int l) { return (l & 3) == 3; }
inline constexpr int swa_layer_idx(int l) { return is_full_layer(l) ? -1 : (l - (l >> 2)); }
inline constexpr int full_layer_idx(int l) { return is_full_layer(l) ? (l >> 2) : -1; }

/**
 * @brief Device pointers for one global NoPE Q4_0 layer across VRAM, staging, and mapped host memory.
 */
struct FullKvLayerView {
    struct Side {
        uint32_t* kq = nullptr;
        uint32_t* vq = nullptr;
        half* ks = nullptr;
        half* vs = nullptr;
    };
    Side vram;
    Side stage;
    Side host;
    int dev = 0;

    __host__ __device__ __forceinline__ const Side& at(int pos) const {
        return pos < dev ? vram : stage;
    }
};

/**
 * @brief Owning hybrid KV cache combining 39 FP16 SWA rings with 13 Q4_0 global NoPE layers.
 */
struct HybridKvCache {
    static constexpr size_t kQWords = kKvHeads * 16;
    static constexpr size_t kScales = kKvHeads * 4;
    static constexpr size_t kFullBytesPerLayerPos = 2 * (kQWords * 4 + kScales * 2);
    static constexpr size_t kFullBytesPerPos = static_cast<size_t>(kFullLayers) * kFullBytesPerLayerPos;

    int max_seq = kMaxSeqDefault;
    int dev_ctx = 0;

    half* d_swa_k = nullptr;
    half* d_swa_v = nullptr;

    void* d_full = nullptr;
    void* h_full = nullptr;
    void* hd_full = nullptr;
    void* d_stage = nullptr;

    size_t vram_bytes = 0;
    size_t host_bytes = 0;

    static size_t swa_half_elems() {
        return static_cast<size_t>(kSwaLayers) * kSwaRing * kKvHeads * kHeadDim;
    }

    static size_t swa_pool_bytes() {
        return 2 * swa_half_elems() * sizeof(half);
    }

    static FullKvLayerView::Side make_side(void* base, int n, int first, int layer, int layers = kFullLayers) {
        FullKvLayerView::Side r{};
        if (!base || n <= 0) return r;
        const size_t q = static_cast<size_t>(layers) * static_cast<size_t>(n) * kQWords;
        const size_t sc = static_cast<size_t>(layers) * static_cast<size_t>(n) * kScales;
        const ptrdiff_t at = static_cast<ptrdiff_t>(layer) * n - first;
        uint32_t* w = static_cast<uint32_t*>(base);
        half* h = reinterpret_cast<half*>(w + 2 * q);
        r.kq = w + at * static_cast<ptrdiff_t>(kQWords);
        r.vq = r.kq + q;
        r.ks = h + at * static_cast<ptrdiff_t>(kScales);
        r.vs = r.ks + sc;
        return r;
    }

    FullKvLayerView full_layer(int layer) const {
        const int n = max_seq - dev_ctx;
        return {
            make_side(d_full, dev_ctx, 0, layer),
            make_side(d_stage, n, dev_ctx, 0, 1),
            make_side(hd_full, n, dev_ctx, layer),
            dev_ctx
        };
    }

    FullKvLayerView::Side host_cpu_side(int layer) const {
        const int n = max_seq - dev_ctx;
        return make_side(h_full, n, dev_ctx, layer);
    }

    /**
     * @brief Allocates SWA rings and auto-sizes global Q4_0 VRAM vs mapped host RAM within `kv_vram_budget`.
     * @param max_ctx Maximum supported sequence length (rounded up to multiple of 16).
     * @param kv_vram_budget Maximum bytes this KV cache is permitted to allocate on GPU VRAM.
     * @param forced_dev_ctx Optional override for VRAM-resident global positions (`<= 0` for auto).
     */
    void init(int max_ctx, size_t kv_vram_budget, int forced_dev_ctx = 0);

    /**
     * @brief Releases all device and pinned-host KV allocations.
     */
    void free_all();

    /**
     * @brief Zeroes SWA ring buffers on `stream`.
     */
    void clear_swa(cudaStream_t stream);
};

/**
 * @brief Compacts accepted speculative tree K/V rows (`p0 + path.node[k] -> p0 + k`) across all 52 layers.
 * @param kv Hybrid KV cache instance.
 * @param path Accepted node indices along the verified tree path.
 * @param p0 Starting logical position of the speculative round.
 * @param stream CUDA stream.
 */
void launch_kv_compact(const HybridKvCache& kv, const SpecPath& path, int p0, cudaStream_t stream);

/**
 * @brief Stages cold mapped-host global Q4_0 positions `[dev_ctx, *d_pos)` for one layer into `d_stage`.
 * @param layer_view Global KV layer view containing `host`, `stage`, and `dev`.
 * @param d_pos Device pointer to current sequence position.
 * @param stream Dedicated copy/staging stream overlapped with SWA compute.
 */
void launch_kv_stage_layer(const FullKvLayerView& layer_view, const int32_t* d_pos, cudaStream_t stream);

}
