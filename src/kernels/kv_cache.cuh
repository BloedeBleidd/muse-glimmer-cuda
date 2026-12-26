#pragma once

#include "../common/step_params.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace mge::kv {

constexpr int kNumLayers = 52;
constexpr int kNumSwaLayers = 39;
constexpr int kNumGlobalLayers = 13;
constexpr int kNumKvHeads = 2;
constexpr int kHeadDim = 128;
constexpr int kGroupsPerHead = kHeadDim / 32;
constexpr int kWordsPerHead = kHeadDim / 8;
constexpr int kPageSize = 32;
constexpr int kPageShift = 5;
constexpr int kPageMask = kPageSize - 1;
constexpr int kSwaRingCap = 2560;
constexpr int kMaxSeqDefault = 393216;
constexpr int kMaxPagesDefault = kMaxSeqDefault / kPageSize;

struct KvCacheView {
    half* swa_k = nullptr;
    half* swa_v = nullptr;

    uint32_t* global_k_codes = nullptr;
    uint32_t* global_v_codes = nullptr;
    half2* global_k_params = nullptr;
    half2* global_v_params = nullptr;

    int32_t* page_table = nullptr;
    int max_pages = kMaxPagesDefault;
    int max_seq = kMaxSeqDefault;

    half* inflight_swa_k = nullptr;
    half* inflight_swa_v = nullptr;
    uint32_t* inflight_global_k_codes = nullptr;
    uint32_t* inflight_global_v_codes = nullptr;
    half2* inflight_global_k_params = nullptr;
    half2* inflight_global_v_params = nullptr;
};

/**
 * @brief Returns total GPU byte size required for the 39-layer SWA FP16 ring K/V pool.
 */
size_t swa_pool_bytes();

/**
 * @brief Returns total GPU byte size required for the 13-layer paged global Asym-Int4Group32 K/V pool.
 * @param max_pages Number of `kPageSize`-token pages to allocate.
 */
size_t global_pool_bytes(int max_pages);

/**
 * @brief Returns total GPU byte size required for the speculative in-flight KV staging buffers.
 */
size_t inflight_pool_bytes();

/**
 * @brief Returns total GPU byte size required for the logical-to-physical page table.
 * @param max_pages Number of page table entries.
 */
size_t page_table_bytes(int max_pages);

__host__ __device__ __forceinline__ size_t swa_slot_offset(int swa_idx, int kvh, int slot) {
    return ((static_cast<size_t>(swa_idx) * kNumKvHeads + kvh) * kSwaRingCap + slot) * kHeadDim;
}

#ifdef __CUDACC__
__device__ __forceinline__ size_t g_codes_off(int g_idx, int max_pages, int phys_page, int kvh, int in_page) {
    return (((static_cast<size_t>(g_idx) * max_pages + phys_page) * kNumKvHeads + kvh) * kPageSize + in_page) * kWordsPerHead;
}

__device__ __forceinline__ size_t g_params_off(int g_idx, int max_pages, int phys_page, int kvh, int in_page) {
    return (((static_cast<size_t>(g_idx) * max_pages + phys_page) * kNumKvHeads + kvh) * kPageSize + in_page) * kGroupsPerHead;
}

__device__ __forceinline__ size_t inf_swa_off(int swa_idx, int kvh, int row) {
    return ((static_cast<size_t>(swa_idx) * kNumKvHeads + kvh) * kMaxSpecRows + row) * kHeadDim;
}

__device__ __forceinline__ size_t inf_g_codes_off(int g_idx, int kvh, int row) {
    return ((static_cast<size_t>(g_idx) * kNumKvHeads + kvh) * kMaxSpecRows + row) * kWordsPerHead;
}

__device__ __forceinline__ size_t inf_g_params_off(int g_idx, int kvh, int row) {
    return ((static_cast<size_t>(g_idx) * kNumKvHeads + kvh) * kMaxSpecRows + row) * kGroupsPerHead;
}

__device__ __forceinline__ void asym_int4_quant_group32(
    float val,
    int lane,
    uint32_t* dst_codes_4,
    half2* dst_param
) {
    float vmin = val;
    float vmax = val;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        vmin = fminf(vmin, __shfl_xor_sync(0xffffffffu, vmin, off));
        vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, off));
    }

    const float range = vmax - vmin;
    float scale_f32 = (range > 0.0f) ? (range / 15.0f) : 0.0f;
    scale_f32 = fminf(fmaxf(scale_f32, 0.0f), 65504.0f);
    const float zp_f32 = fminf(fmaxf(vmin, -65504.0f), 65504.0f);

    const half scale_h = __float2half_rn(scale_f32);
    const half zp_h = __float2half_rn(zp_f32);
    const float s = __half2float(scale_h);
    const float z = __half2float(zp_h);

    uint32_t q = 0u;
    if (s > 0.0f) {
        const float qf = fminf(fmaxf((val - z) / s, 0.0f), 15.0f);
        q = static_cast<uint32_t>(__float2int_rn(qf)) & 0xFu;
    }

    uint32_t p = q;
    p |= (__shfl_down_sync(0xffffffffu, p, 1) & 0xFu) << 4;
    p |= (__shfl_down_sync(0xffffffffu, p, 2) & 0xFFu) << 8;
    p |= (__shfl_down_sync(0xffffffffu, p, 4) & 0xFFFFu) << 16;

    if ((lane & 7) == 0) {
        dst_codes_4[lane >> 3] = p;
    }
    if (lane == 0) {
        *dst_param = __halves2half2(scale_h, zp_h);
    }
}

__device__ __forceinline__ uint4 asym_int4_dequant_u32_to_half8(uint32_t word, half2 scale2, half2 zp2) {
    const uint32_t m_bits = 0x64006400u;
    const half2 m_h2 = *reinterpret_cast<const half2*>(&m_bits);

    uint32_t r0 = ((word & 0x0000000Fu) | ((word & 0x000000F0u) << 12)) | m_bits;
    uint32_t r1 = (((word >> 8) & 0x0000000Fu) | (((word >> 8) & 0x000000F0u) << 12)) | m_bits;
    uint32_t r2 = (((word >> 16) & 0x0000000Fu) | (((word >> 16) & 0x000000F0u) << 12)) | m_bits;
    uint32_t r3 = (((word >> 24) & 0x0000000Fu) | (((word >> 24) & 0x000000F0u) << 12)) | m_bits;

    half2 h0 = __hfma2(__hsub2(*reinterpret_cast<const half2*>(&r0), m_h2), scale2, zp2);
    half2 h1 = __hfma2(__hsub2(*reinterpret_cast<const half2*>(&r1), m_h2), scale2, zp2);
    half2 h2 = __hfma2(__hsub2(*reinterpret_cast<const half2*>(&r2), m_h2), scale2, zp2);
    half2 h3 = __hfma2(__hsub2(*reinterpret_cast<const half2*>(&r3), m_h2), scale2, zp2);

    return make_uint4(
        *reinterpret_cast<const uint32_t*>(&h0),
        *reinterpret_cast<const uint32_t*>(&h1),
        *reinterpret_cast<const uint32_t*>(&h2),
        *reinterpret_cast<const uint32_t*>(&h3));
}
#endif

/**
 * @brief Configures preferred shared-memory attributes on KV cache kernels.
 * Must be called once outside CUDA Graph capture.
 */
void init_kernel_attrs();

/**
 * @brief Precomputes `(sin, cos)` NEOX RoPE pairs once per active row in FP64.
 * @param d_rope_inv_freq Device inverse frequency table `[head_dim / 2]` in FP64.
 * @param d_rope_cos_sin Output device table `[m_launch, head_dim / 2]` storing `(sin, cos)` pairs.
 * @param d_params Device step parameter block providing `m` and `pos[]`.
 * @param m_launch Launch row bound matching the active batch size.
 * @param head_dim Per-head dimension (128).
 * @param stream CUDA stream for launch.
 */
void precompute_rope_cos_sin(
    const double* d_rope_inv_freq,
    float2* d_rope_cos_sin,
    const DeviceStepParams* d_params,
    int m_launch,
    int head_dim,
    cudaStream_t stream
);

/**
 * @brief Applies per-head Q/K RMSNorm, optional NEOX RoPE, and writes K/V into committed or in-flight cache.
 * @param q_f16 Query tensor `[m, n_q_heads * head_dim]` updated in place.
 * @param k_in_f16 Key input tensor `[m, n_kv_heads * head_dim]`.
 * @param v_in_f16 Value input tensor `[m, n_kv_heads * head_dim]`.
 * @param kv Hybrid KV cache device view.
 * @param layer_local_idx Layer index within SWA (`0..38`) or global (`0..12`) pools.
 * @param is_swa True for FP16 SWA ring layers, false for Asym-Int4Group32 global layers.
 * @param d_params Device step parameter block providing `m`, `pos[]`, and `use_in_flight_kv`.
 * @param m_launch Launch row bound matching the active batch size.
 * @param n_q_heads Query head count.
 * @param n_kv_heads Key/value head count.
 * @param head_dim Per-head dimension (128).
 * @param rms_eps Variance epsilon for Q/K RMSNorm.
 * @param apply_rope Enables NEOX split-half RoPE using precomputed `d_rope_cos_sin`.
 * @param d_rope_cos_sin Precomputed device `(sin, cos)` pairs `[m_launch, head_dim / 2]`.
 * @param stream CUDA stream for launch.
 */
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
    const float2* d_rope_cos_sin,
    cudaStream_t stream
);

/**
 * @brief Commits accepted in-flight KV rows across all 52 layers in a single 52-CTA wave.
 * @param kv Hybrid KV cache device view.
 * @param d_swa_idx Device array `[52]` mapping layer index to SWA pool index or -1.
 * @param d_global_idx Device array `[52]` mapping layer index to global pool index or -1.
 * @param d_params Device step parameters supplying `commit_count`, `commit_src_row[]`, and `commit_dst_pos[]`.
 * @param commit_launch_cap Positive launch gate; no-ops on host when `<= 0`.
 * @param stream CUDA stream for launch.
 */
void commit_kv(
    const KvCacheView& kv,
    const int32_t* d_swa_idx,
    const int32_t* d_global_idx,
    const DeviceStepParams* d_params,
    int commit_launch_cap,
    cudaStream_t stream
);

}
