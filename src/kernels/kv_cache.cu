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

__global__ void precompute_rope_cos_sin_kernel(
    const double* __restrict__ d_rope_inv_freq,
    float2* __restrict__ d_rope_cos_sin,
    const DeviceStepParams* __restrict__ d_params,
    int half_d
) {
    const int row = blockIdx.x;
    if (row >= d_params->m) return;
    const int pair = threadIdx.x;
    if (pair >= half_d) return;
    const int pos = d_params->pos[row];
    float s, c;
    rope_sincos_f64(pos, pair, d_rope_inv_freq, s, c);
    d_rope_cos_sin[static_cast<size_t>(row) * half_d + pair] = make_float2(s, c);
}

__global__ __launch_bounds__(256) void qk_norm_rope_kv_write_hybrid_kernel(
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
    const float2* __restrict__ d_rope_cos_sin
) {
    const int n_heads_tot = n_q_heads + n_kv_heads;
    const int m = d_params->m;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int head_flat = blockIdx.x * 8 + wid;
    if (head_flat >= m * n_heads_tot) return;

    const int row = head_flat / n_heads_tot;
    const int head_global = head_flat - row * n_heads_tot;
    const int pos = d_params->pos[row];
    const int half_d = head_dim >> 1;

    const bool is_q = head_global < n_q_heads;
    const int h = is_q ? head_global : (head_global - n_q_heads);

    if (!is_q && !is_swa && !apply_rope) {
        const bool use_inf = (d_params->use_in_flight_kv != 0);
        if (!use_inf && (pos < 0 || pos >= kv.max_seq)) return;

        const half* k_ptr = k_in_f16 + (static_cast<size_t>(row) * n_kv_heads + h) * head_dim;
        const half* v_ptr = v_in_f16 + (static_cast<size_t>(row) * n_kv_heads + h) * head_dim;

        float kx[4];
        float sq = 0.0f;
        #pragma unroll
        for (int grp = 0; grp < 4; ++grp) {
            const float xv = __half2float(k_ptr[grp * 32 + lane]);
            kx[grp] = xv;
            sq = fmaf(xv, xv, sq);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sq += __shfl_xor_sync(0xffffffffu, sq, off);
        }
        const float inv_rms = rsqrtf(sq / static_cast<float>(head_dim) + rms_eps);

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
        #pragma unroll
        for (int grp = 0; grp < 4; ++grp) {
            asym_int4_quant_group32(kx[grp] * inv_rms, lane, k_codes_dst + grp * 4, k_params_dst + grp);
            asym_int4_quant_group32(__half2float(v_ptr[grp * 32 + lane]), lane, v_codes_dst + grp * 4, v_params_dst + grp);
        }
        return;
    }

    const int p0 = lane << 1;
    const half* in_ptr = is_q
        ? (q_f16 + (static_cast<size_t>(row) * n_q_heads + h) * head_dim)
        : (k_in_f16 + (static_cast<size_t>(row) * n_kv_heads + h) * head_dim);

    const float2 lo = __half22float2(*reinterpret_cast<const half2*>(in_ptr + p0));
    const float2 hi = __half22float2(*reinterpret_cast<const half2*>(in_ptr + p0 + half_d));
    float sq = lo.x * lo.x + lo.y * lo.y + hi.x * hi.x + hi.y * hi.y;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_xor_sync(0xffffffffu, sq, off);
    }
    const float inv_rms = rsqrtf(sq / static_cast<float>(head_dim) + rms_eps);

    float oa0 = lo.x * inv_rms;
    float ob0 = lo.y * inv_rms;
    float oa1 = hi.x * inv_rms;
    float ob1 = hi.y * inv_rms;

    if (apply_rope) {
        const float2* cs_row = d_rope_cos_sin + static_cast<size_t>(row) * half_d + p0;
        const float2 sc0 = cs_row[0];
        const float2 sc1 = cs_row[1];
        const float na0 = oa0 * sc0.y - oa1 * sc0.x;
        const float na1 = oa1 * sc0.y + oa0 * sc0.x;
        const float nb0 = ob0 * sc1.y - ob1 * sc1.x;
        const float nb1 = ob1 * sc1.y + ob0 * sc1.x;
        oa0 = na0;
        oa1 = na1;
        ob0 = nb0;
        ob1 = nb1;
    }

    const half2 out_lo = __floats2half2_rn(oa0, ob0);
    const half2 out_hi = __floats2half2_rn(oa1, ob1);

    if (is_q) {
        half* q_dst = q_f16 + (static_cast<size_t>(row) * n_q_heads + h) * head_dim;
        *reinterpret_cast<half2*>(q_dst + p0) = out_lo;
        *reinterpret_cast<half2*>(q_dst + p0 + half_d) = out_hi;
        return;
    }

    const bool use_inf = (d_params->use_in_flight_kv != 0);
    if (!use_inf && (pos < 0 || pos >= kv.max_seq)) return;

    const half* v_src = v_in_f16 + (static_cast<size_t>(row) * n_kv_heads + h) * head_dim;
    size_t dst_off = use_inf
        ? inf_swa_off(layer_local_idx, h, row)
        : swa_slot_offset(layer_local_idx, h, pos % kSwaRingCap);
    half* k_dst = use_inf ? (kv.inflight_swa_k + dst_off) : (kv.swa_k + dst_off);
    half* v_dst = use_inf ? (kv.inflight_swa_v + dst_off) : (kv.swa_v + dst_off);
    *reinterpret_cast<half2*>(k_dst + p0) = out_lo;
    *reinterpret_cast<half2*>(k_dst + p0 + half_d) = out_hi;
    *reinterpret_cast<half2*>(v_dst + p0) = *reinterpret_cast<const half2*>(v_src + p0);
    *reinterpret_cast<half2*>(v_dst + p0 + half_d) = *reinterpret_cast<const half2*>(v_src + p0 + half_d);
}

__global__ __launch_bounds__(256) void commit_kv_kernel(
    KvCacheView kv,
    const int32_t* __restrict__ d_swa_idx,
    const int32_t* __restrict__ d_global_idx,
    const DeviceStepParams* __restrict__ d_params
) {
    const int n_commit = d_params->commit_count;
    if (n_commit <= 0) return;
    const int li = blockIdx.x;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int swa_idx = d_swa_idx[li];

    for (int ci = wid; ci < n_commit; ci += 8) {
        const int src_row = d_params->commit_src_row[ci];
        const int dst_pos = d_params->commit_dst_pos[ci];
        if (src_row < 0 || src_row >= kMaxSpecRows || dst_pos < 0 || dst_pos >= kv.max_seq) continue;

        if (swa_idx >= 0) {
            const int slot = dst_pos % kSwaRingCap;
            const int h = lane >> 4;
            const int u4 = lane & 15;
            const size_t s_off = inf_swa_off(swa_idx, h, src_row);
            const size_t d_off = swa_slot_offset(swa_idx, h, slot);
            reinterpret_cast<uint4*>(kv.swa_k + d_off)[u4] =
                reinterpret_cast<const uint4*>(kv.inflight_swa_k + s_off)[u4];
            reinterpret_cast<uint4*>(kv.swa_v + d_off)[u4] =
                reinterpret_cast<const uint4*>(kv.inflight_swa_v + s_off)[u4];
        } else {
            const int g_idx = d_global_idx[li];
            const int phys_page = kv.page_table[dst_pos >> kPageShift];
            const int in_page = dst_pos & kPageMask;
            const int h = lane >> 4;
            const int w = lane & 15;
            const size_t sc = inf_g_codes_off(g_idx, h, src_row) + w;
            const size_t dc = g_codes_off(g_idx, kv.max_pages, phys_page, h, in_page) + w;
            kv.global_k_codes[dc] = kv.inflight_global_k_codes[sc];
            kv.global_v_codes[dc] = kv.inflight_global_v_codes[sc];
            if (lane < kNumKvHeads * kGroupsPerHead) {
                const int ph = lane >> 2;
                const int pg = lane & 3;
                const size_t sp = inf_g_params_off(g_idx, ph, src_row) + pg;
                const size_t dp = g_params_off(g_idx, kv.max_pages, phys_page, ph, in_page) + pg;
                kv.global_k_params[dp] = kv.inflight_global_k_params[sp];
                kv.global_v_params[dp] = kv.inflight_global_v_params[sp];
            }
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

void precompute_rope_cos_sin(
    const double* d_rope_inv_freq,
    float2* d_rope_cos_sin,
    const DeviceStepParams* d_params,
    int m_launch,
    int head_dim,
    cudaStream_t stream
) {
    if (m_launch <= 0) return;
    const int half_d = head_dim >> 1;
    precompute_rope_cos_sin_kernel<<<m_launch, half_d, 0, stream>>>(
        d_rope_inv_freq, d_rope_cos_sin, d_params, half_d);
    CUDA_CHECK(cudaPeekAtLastError());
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
    const float2* d_rope_cos_sin,
    cudaStream_t stream
) {
    if (head_dim != kHeadDim) {
        throw std::runtime_error("qk_norm_rope_kv_write_hybrid requires head_dim == 128");
    }
    if (m_launch <= 0) return;
    const int n_heads_tot = n_q_heads + n_kv_heads;
    const int grid_x = (m_launch * n_heads_tot + 7) >> 3;
    qk_norm_rope_kv_write_hybrid_kernel<<<grid_x, 256, 0, stream>>>(
        q_f16, k_in_f16, v_in_f16, kv, layer_local_idx, is_swa, d_params,
        n_q_heads, n_kv_heads, head_dim, rms_eps, apply_rope, d_rope_cos_sin);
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
    static_assert(kNumKvHeads == 2 && kHeadDim == 128 && kWordsPerHead == 16 && kGroupsPerHead == 4,
                  "commit_kv_kernel vectorized layout assumptions");
    commit_kv_kernel<<<kNumLayers, 256, 0, stream>>>(kv, d_swa_idx, d_global_idx, d_params);
    CUDA_CHECK(cudaPeekAtLastError());
}

}
