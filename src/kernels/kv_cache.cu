#include "kv_cache.cuh"
#include "../common/cuda_utils.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace mge::kv {

namespace {

struct KvCompactArgs {
    half* swa_k = nullptr;
    half* swa_v = nullptr;
    FullKvLayerView full0;
    FullKvLayerView full1;
};

__global__ void kv_compact_kernel(KvCompactArgs a, SpecPath path, int p0) {
    const int l = blockIdx.x;
    const int t = threadIdx.x;
    if ((l & 3) != 3) {
        uint2* c = reinterpret_cast<uint2*>(
            (t & 1 ? a.swa_v : a.swa_k) +
            static_cast<size_t>(l - (l >> 2)) * kSwaRing * kKvHeads * kHeadDim) + (t >> 1);
        constexpr size_t row = kKvHeads * kHeadDim / 4;
        for (int k = 1; k < path.n; ++k) {
            if (path.node[k] != k) {
                c[static_cast<size_t>((p0 + k) % kSwaRing) * row] =
                    c[static_cast<size_t>((p0 + path.node[k]) % kSwaRing) * row];
            }
        }
    } else if (t < 72) {
        auto word = [&](int pos) -> uint32_t* {
            const bool hot = pos < a.full0.dev;
            const FullKvLayerView::Side& s0 = hot ? a.full0.vram : a.full0.host;
            const FullKvLayerView::Side& s1 = hot ? a.full1.vram : a.full1.host;
            const ptrdiff_t fl = l >> 2;
            if (t < 64) {
                uint32_t* b = (t & 1) ? s0.vq : s0.kq;
                return b + fl * (s1.kq - s0.kq) + static_cast<ptrdiff_t>(pos) * 32 + (t >> 1);
            }
            half* b = (t & 1) ? s0.vs : s0.ks;
            return reinterpret_cast<uint32_t*>(
                b + fl * (s1.ks - s0.ks) + static_cast<ptrdiff_t>(pos) * 8) + ((t - 64) >> 1);
        };
        for (int k = 1; k < path.n; ++k) {
            if (path.node[k] != k) {
                *word(p0 + k) = *word(p0 + path.node[k]);
            }
        }
    }
}

__global__ void kv_stage_layer_kernel(FullKvLayerView kv, const int32_t* d_pos) {
    const int n = *d_pos - kv.dev;
    if (n <= 0) return;
    auto chunk = [&](const FullKvLayerView::Side& s, size_t i) -> uint4* {
        const size_t q = static_cast<size_t>(n) * 8;
        const size_t first = static_cast<size_t>(kv.dev);
        if (i < q) return reinterpret_cast<uint4*>(s.kq + first * 32) + i;
        if (i < 2 * q) return reinterpret_cast<uint4*>(s.vq + first * 32) + (i - q);
        if (i < 2 * q + static_cast<size_t>(n)) return reinterpret_cast<uint4*>(s.ks + first * 8) + (i - 2 * q);
        return reinterpret_cast<uint4*>(s.vs + first * 8) + (i - 2 * q - static_cast<size_t>(n));
    };
    constexpr int kAhead = 4;
    constexpr size_t kStride = static_cast<size_t>(kStageBlocks) * 256;
    const size_t end = static_cast<size_t>(n) * 18;
    for (size_t i = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x; i < end; i += kStride * kAhead) {
        uint4 v[kAhead];
        #pragma unroll
        for (int j = 0; j < kAhead; ++j) {
            if (i + static_cast<size_t>(j) * kStride < end) {
                v[j] = *chunk(kv.host, i + static_cast<size_t>(j) * kStride);
            }
        }
        #pragma unroll
        for (int j = 0; j < kAhead; ++j) {
            if (i + static_cast<size_t>(j) * kStride < end) {
                *chunk(kv.stage, i + static_cast<size_t>(j) * kStride) = v[j];
            }
        }
    }
}

}

void HybridKvCache::init(int max_ctx, size_t kv_vram_budget, int forced_dev_ctx) {
    free_all();
    max_seq = (max_ctx + 15) & ~15;
    vram_bytes = 0;
    host_bytes = 0;

    const size_t swa_elems = swa_half_elems();
    const size_t swa_one_bytes = swa_elems * sizeof(half);
    CUDA_CHECK(cudaMalloc(&d_swa_k, swa_one_bytes));
    CUDA_CHECK(cudaMalloc(&d_swa_v, swa_one_bytes));
    CUDA_CHECK(cudaMemset(d_swa_k, 0, swa_one_bytes));
    CUDA_CHECK(cudaMemset(d_swa_v, 0, swa_one_bytes));
    vram_bytes += 2 * swa_one_bytes;

    const size_t global_budget = (kv_vram_budget > vram_bytes) ? (kv_vram_budget - vram_bytes) : 0;
    const size_t full_all_bytes = static_cast<size_t>(max_seq) * kFullBytesPerPos;

    auto align_dev = [&](ptrdiff_t n) -> int {
        const ptrdiff_t clamped = std::min<ptrdiff_t>(max_seq, std::max<ptrdiff_t>(kDevMin, (n / kDevStep) * kDevStep));
        return static_cast<int>(clamped);
    };

    if (forced_dev_ctx > 0) {
        dev_ctx = align_dev(forced_dev_ctx);
    } else if (global_budget >= full_all_bytes) {
        dev_ctx = max_seq;
    } else {
        const ptrdiff_t numer = static_cast<ptrdiff_t>(global_budget) -
                                static_cast<ptrdiff_t>(kFullBytesPerLayerPos) * static_cast<ptrdiff_t>(max_seq);
        const ptrdiff_t denom = static_cast<ptrdiff_t>(kFullBytesPerPos - kFullBytesPerLayerPos);
        dev_ctx = (numer > 0) ? align_dev(numer / denom) : std::min(max_seq, kDevMin);
    }

    const size_t dev_bytes = static_cast<size_t>(dev_ctx) * kFullBytesPerPos;
    host_bytes = static_cast<size_t>(max_seq - dev_ctx) * kFullBytesPerPos;
    const size_t stage_bytes = host_bytes / kFullLayers;

    CUDA_CHECK(cudaMalloc(&d_full, dev_bytes));
    CUDA_CHECK(cudaMemset(d_full, 0, dev_bytes));
    vram_bytes += dev_bytes;

    if (stage_bytes > 0) {
        CUDA_CHECK(cudaMalloc(&d_stage, stage_bytes));
        CUDA_CHECK(cudaMemset(d_stage, 0, stage_bytes));
        vram_bytes += stage_bytes;
    }
    if (host_bytes > 0) {
        CUDA_CHECK(cudaHostAlloc(&h_full, host_bytes, cudaHostAllocMapped | cudaHostAllocPortable));
        CUDA_CHECK(cudaHostGetDevicePointer(&hd_full, h_full, 0));
        std::memset(h_full, 0, host_bytes);
    }
}

void HybridKvCache::free_all() {
    if (d_swa_k) { cudaFree(d_swa_k); d_swa_k = nullptr; }
    if (d_swa_v) { cudaFree(d_swa_v); d_swa_v = nullptr; }
    if (d_full) { cudaFree(d_full); d_full = nullptr; }
    if (d_stage) { cudaFree(d_stage); d_stage = nullptr; }
    if (h_full) { cudaFreeHost(h_full); h_full = nullptr; hd_full = nullptr; }
    vram_bytes = 0;
    host_bytes = 0;
}

void HybridKvCache::clear_swa(cudaStream_t stream) {
    const size_t one_bytes = swa_half_elems() * sizeof(half);
    CUDA_CHECK(cudaMemsetAsync(d_swa_k, 0, one_bytes, stream));
    CUDA_CHECK(cudaMemsetAsync(d_swa_v, 0, one_bytes, stream));
}

void launch_kv_compact(const HybridKvCache& kv, const SpecPath& path, int p0, cudaStream_t stream) {
    KvCompactArgs args{kv.d_swa_k, kv.d_swa_v, kv.full_layer(0), kv.full_layer(1)};
    kv_compact_kernel<<<kLayers, 128, 0, stream>>>(args, path, p0);
}

void launch_kv_stage_layer(const FullKvLayerView& layer_view, const int32_t* d_pos, cudaStream_t stream) {
    kv_stage_layer_kernel<<<kStageBlocks, 256, 0, stream>>>(layer_view, d_pos);
}

}
