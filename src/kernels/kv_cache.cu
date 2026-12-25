#include "kv_cache.cuh"
#include "../common/cuda_utils.hpp"

#include <cmath>
#include <mutex>
#include <stdexcept>

namespace mge::kv {

size_t swa_pool_bytes() {
    return static_cast<size_t>(2) * kNumSwaLayers * kNumKvHeads * kSwaRingCap * kHeadDim * sizeof(half);
}

size_t global_pool_bytes(int max_pages) {
    const size_t codes_each = static_cast<size_t>(kNumGlobalLayers) * max_pages * kNumKvHeads * kPageSize * kWordsPerHead * sizeof(uint32_t);
    const size_t params_each = static_cast<size_t>(kNumGlobalLayers) * max_pages * kNumKvHeads * kPageSize * kGroupsPerHead * sizeof(half2);
    return align_up(codes_each, 256) * 2 + align_up(params_each, 256) * 2;
}

size_t inflight_pool_bytes() {
    const size_t swa_each = static_cast<size_t>(kNumSwaLayers) * kNumKvHeads * kMaxSpecRows * kHeadDim * sizeof(half);
    const size_t g_codes_each = static_cast<size_t>(kNumGlobalLayers) * kNumKvHeads * kMaxSpecRows * kWordsPerHead * sizeof(uint32_t);
    const size_t g_params_each = static_cast<size_t>(kNumGlobalLayers) * kNumKvHeads * kMaxSpecRows * kGroupsPerHead * sizeof(half2);
    return align_up(swa_each, 256) * 2 + align_up(g_codes_each, 256) * 2 + align_up(g_params_each, 256) * 2;
}

size_t page_table_bytes(int max_pages) {
    return align_up(static_cast<size_t>(max_pages) * sizeof(int32_t), 256);
}

namespace {

constexpr double kTwoPi = 6.283185307179586476925286766559;

__device__ __forceinline__ void rope_sincos_f64(int pos, int pair_idx, const double* inv_freq, float& s, float& c) {
    const double angle = fmod(static_cast<double>(pos) * inv_freq[pair_idx], kTwoPi);
    sincosf(static_cast<float>(angle), &s, &c);
}

__global__ void qk_norm_rope_kv_write_hybrid_kernel(
    half* __restrict__ q_f16,
    const half* __restrict__ k_in_f16,
    const half* __restrict__ v_in_f16,
    KvCacheView kv,
    int layer_local_idx,
    bool is_swa,
    const DeviceStepParams* __restrict__ d_params,
    int n_q_heads,
    int n_kv_heads,
    int head_dim,
    float rms_eps,
    bool apply_rope,
    const double* __restrict__ d_rope_inv_freq
) {
    const int row = blockIdx.y;
    if (row >= d_params->m) return;
    const int head_global = blockIdx.x;
    const int tid = threadIdx.x;
    const int pos = d_params->pos[row];
    const int half_d = head_dim >> 1;

    const bool is_q = head_global < n_q_heads;
    const int h = is_q ? head_global : (head_global - n_q_heads);

    const half* in_ptr = is_q
        ? (q_f16 + (static_cast<size_t>(row) * n_q_heads + h) * head_dim)
        : (k_in_f16 + (static_cast<size_t>(row) * n_kv_heads + h) * head_dim);

    __shared__ float vals[128];
    __shared__ float warp_sums[4];

    const float x = __half2float(in_ptr[tid]);
    float sq = x * x;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_xor_sync(0xffffffffu, sq, off);
    }
    const int lane = tid & 31;
    const int wid = tid >> 5;
    if (lane == 0) warp_sums[wid] = sq;
    __syncthreads();
    const float total_sq = warp_sums[0] + warp_sums[1] + warp_sums[2] + warp_sums[3];
    const float inv_rms = rsqrtf(total_sq / static_cast<float>(head_dim) + rms_eps);

    const float normed = x * inv_rms;
    vals[tid] = normed;
    __syncthreads();

    float out_v = normed;
    if (apply_rope) {
        const int pair = (tid < half_d) ? tid : (tid - half_d);
        float s, c;
        rope_sincos_f64(pos, pair, d_rope_inv_freq, s, c);
        if (tid < half_d) {
            out_v = vals[pair] * c - vals[pair + half_d] * s;
        } else {
            out_v = vals[pair + half_d] * c + vals[pair] * s;
        }
    }

    if (is_q) {
        q_f16[(static_cast<size_t>(row) * n_q_heads + h) * head_dim + tid] = __float2half_rn(out_v);
        return;
    }

    const bool use_inf = (d_params->use_in_flight_kv != 0);
    if (!use_inf && (pos < 0 || pos >= kv.max_seq)) return;

    const half* v_src = v_in_f16 + (static_cast<size_t>(row) * n_kv_heads + h) * head_dim;
    if (is_swa) {
        size_t dst_off = use_inf
            ? inf_swa_off(layer_local_idx, h, row)
            : swa_slot_offset(layer_local_idx, h, pos % kSwaRingCap);
        half* k_dst = use_inf ? (kv.inflight_swa_k + dst_off) : (kv.swa_k + dst_off);
        half* v_dst = use_inf ? (kv.inflight_swa_v + dst_off) : (kv.swa_v + dst_off);
        k_dst[tid] = __float2half_rn(out_v);
        v_dst[tid] = v_src[tid];
    } else {
        const float v_val = __half2float(v_src[tid]);
        uint32_t* k_codes_dst = nullptr;
        uint32_t* v_codes_dst = nullptr;
        half2* k_params_dst = nullptr;
        half2* v_params_dst = nullptr;
        if (use_inf) {
            const size_t coff = inf_g_codes_off(layer_local_idx, h, row);
            const size_t poff = inf_g_params_off(layer_local_idx, h, row);
            k_codes_dst = kv.inflight_global_k_codes + coff;
            v_codes_dst = kv.inflight_global_v_codes + coff;
            k_params_dst = kv.inflight_global_k_params + poff;
            v_params_dst = kv.inflight_global_v_params + poff;
        } else {
            const int log_page = pos >> kPageShift;
            const int in_page = pos & kPageMask;
            const int phys_page = kv.page_table[log_page];
            const size_t coff = g_codes_off(layer_local_idx, kv.max_pages, phys_page, h, in_page);
            const size_t poff = g_params_off(layer_local_idx, kv.max_pages, phys_page, h, in_page);
            k_codes_dst = kv.global_k_codes + coff;
            v_codes_dst = kv.global_v_codes + coff;
            k_params_dst = kv.global_k_params + poff;
            v_params_dst = kv.global_v_params + poff;
        }
        asym_int4_quant_group32(out_v, lane, k_codes_dst + wid * 4, k_params_dst + wid);
        asym_int4_quant_group32(v_val, lane, v_codes_dst + wid * 4, v_params_dst + wid);
    }
}

__global__ void commit_kv_kernel(
    KvCacheView kv,
    const int32_t* __restrict__ d_swa_idx,
    const int32_t* __restrict__ d_global_idx,
    const DeviceStepParams* __restrict__ d_params
) {
    const int ci = blockIdx.x;
    if (ci >= d_params->commit_count) return;
    const int li = blockIdx.y;
    const int src_row = d_params->commit_src_row[ci];
    const int dst_pos = d_params->commit_dst_pos[ci];
    if (src_row < 0 || src_row >= kMaxSpecRows || dst_pos < 0 || dst_pos >= kv.max_seq) return;

    const int tid = threadIdx.x;
    const int swa_idx = d_swa_idx[li];
    if (swa_idx >= 0) {
        const int slot = dst_pos % kSwaRingCap;
        #pragma unroll
        for (int h = 0; h < kNumKvHeads; ++h) {
            const size_t s_off = inf_swa_off(swa_idx, h, src_row);
            const size_t d_off = swa_slot_offset(swa_idx, h, slot);
            kv.swa_k[d_off + tid] = kv.inflight_swa_k[s_off + tid];
            kv.swa_v[d_off + tid] = kv.inflight_swa_v[s_off + tid];
        }
    } else {
        const int g_idx = d_global_idx[li];
        const int phys_page = kv.page_table[dst_pos >> kPageShift];
        const int in_page = dst_pos & kPageMask;
        if (tid < kNumKvHeads * kWordsPerHead) {
            const int h = tid / kWordsPerHead;
            const int w = tid % kWordsPerHead;
            const size_t sc = inf_g_codes_off(g_idx, h, src_row) + w;
            const size_t dc = g_codes_off(g_idx, kv.max_pages, phys_page, h, in_page) + w;
            kv.global_k_codes[dc] = kv.inflight_global_k_codes[sc];
            kv.global_v_codes[dc] = kv.inflight_global_v_codes[sc];
        }
        if (tid < kNumKvHeads * kGroupsPerHead) {
            const int h = tid / kGroupsPerHead;
            const int g = tid % kGroupsPerHead;
            const size_t sp = inf_g_params_off(g_idx, h, src_row) + g;
            const size_t dp = g_params_off(g_idx, kv.max_pages, phys_page, h, in_page) + g;
            kv.global_k_params[dp] = kv.inflight_global_k_params[sp];
            kv.global_v_params[dp] = kv.inflight_global_v_params[sp];
        }
    }
}

}

void init_kernel_attrs() {
    static std::once_flag once;
    std::call_once(once, []() {
        CUDA_CHECK(cudaFuncSetAttribute(
            reinterpret_cast<const void*>(qk_norm_rope_kv_write_hybrid_kernel),
            cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
        CUDA_CHECK(cudaFuncSetAttribute(
            reinterpret_cast<const void*>(commit_kv_kernel),
            cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
    });
}

void qk_norm_rope_kv_write_hybrid(
    half* q_f16,
    const half* k_in_f16,
    const half* v_in_f16,
    const KvCacheView& kv,
    int layer_local_idx,
    bool is_swa,
    const DeviceStepParams* d_params,
    int m_launch,
    int n_q_heads,
    int n_kv_heads,
    int head_dim,
    float rms_eps,
    bool apply_rope,
    const double* d_rope_inv_freq,
    cudaStream_t stream
) {
    if (head_dim != kHeadDim) {
        throw std::runtime_error("qk_norm_rope_kv_write_hybrid requires head_dim == 128");
    }
    if (m_launch <= 0) return;
    dim3 grid(n_q_heads + n_kv_heads, m_launch);
    qk_norm_rope_kv_write_hybrid_kernel<<<grid, 128, 0, stream>>>(
        q_f16, k_in_f16, v_in_f16, kv, layer_local_idx, is_swa, d_params,
        n_q_heads, n_kv_heads, head_dim, rms_eps, apply_rope, d_rope_inv_freq);
    CUDA_CHECK(cudaPeekAtLastError());
}

void commit_kv(
    const KvCacheView& kv,
    const int32_t* d_swa_idx,
    const int32_t* d_global_idx,
    const DeviceStepParams* d_params,
    int commit_launch_cap,
    cudaStream_t stream
) {
    if (commit_launch_cap <= 0) return;
    dim3 grid(commit_launch_cap, kNumLayers);
    commit_kv_kernel<<<grid, 128, 0, stream>>>(kv, d_swa_idx, d_global_idx, d_params);
    CUDA_CHECK(cudaPeekAtLastError());
}

}
