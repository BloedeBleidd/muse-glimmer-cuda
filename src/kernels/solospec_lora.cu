#include "solospec_lora.cuh"
#include "../common/cuda_utils.hpp"

#include <cuda_fp8.h>
#include <cstdint>
#include <mutex>
#include <stdexcept>

namespace mge::ops {

namespace {

constexpr int kH = 6656;
constexpr int kQ = 4096;
constexpr int kKV = 256;
constexpr int kQkvOut = kQ + 2 * kKV;
constexpr int kRank = 64;
constexpr int kQkvRank = 192;

constexpr int kQkvChunks = 13;
constexpr int kQkvChunkStride = 16;
constexpr int kOChunks = 8;

static_assert(kQkvChunkStride * kMaxSpecRows * kQkvRank <= kLoraPartialFloats, "QKV partial overflow");
static_assert(kOChunks * kMaxSpecRows * kRank <= kLoraPartialFloats, "O partial overflow");

__device__ __forceinline__ void mma_m16n8k16_f16(float d[4], const uint32_t a[4], const uint32_t b[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ uint32_t fp8x2_to_h2raw(uint16_t packed) {
    const __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(
        static_cast<__nv_fp8x2_storage_t>(packed), __NV_E4M3);
    return *reinterpret_cast<const uint32_t*>(&hr);
}

template <bool FP16_MODE, int K_DIM, int R_DIM, int WARPS, int N_PER_CTA, int NUM_CHUNKS, int CHUNK_STRIDE>
__global__ __launch_bounds__(WARPS * 32)
void lora_a_tc_f16_kernel(
    const half* __restrict__ x_raw,
    const void* __restrict__ a_weight,
    float* __restrict__ partial_out,
    const DeviceStepParams* __restrict__ d_params,
    int max_d_rows
) {
    const int start = d_params->lora_row_start;
    const int m = d_params->m;
    if (start < 0 || start >= m) return;
    const int d_rows = min(m - start, max_d_rows);

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int chunk = blockIdx.y;

    constexpr int kNTiles = N_PER_CTA / 8;
    constexpr int kKSplit = WARPS / kNTiles;
    static_assert(WARPS == kNTiles * kKSplit, "invalid warp layout");
    static_assert((K_DIM % (NUM_CHUNKS * 16)) == 0, "K_DIM must divide evenly");

    const int n_warp = wid / kKSplit;
    const int k_warp = wid % kKSplit;
    const int n0 = blockIdx.x * N_PER_CTA + n_warp * 8;
    const int n_row = n0 + g;

    constexpr int kTotalU4Fp8 = K_DIM >> 4;
    constexpr int kChunkU4 = kTotalU4Fp8 / NUM_CHUNKS;
    const int base_u4 = chunk * kChunkU4;
    const int end_u4 = base_u4 + kChunkU4;
    const int x_stride_u4 = K_DIM >> 3;

    const int r0 = g;
    const int r1 = g + 8;
    const int c0 = t * 2;
    __shared__ float s_red[kNTiles][kKSplit][16 * 8];

    for (int d0 = 0; d0 < d_rows; d0 += 16) {
        const int cur_d = min(16, d_rows - d0);
        const bool v0 = (g < cur_d);
        const bool v1 = (g + 8 < cur_d);
        const uint4* x0_base = reinterpret_cast<const uint4*>(x_raw) + static_cast<size_t>(start + d0 + g) * x_stride_u4;
        const uint4* x1_base = reinterpret_cast<const uint4*>(x_raw) + static_cast<size_t>(start + d0 + g + 8) * x_stride_u4;

        float tot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int u = base_u4 + k_warp * 4 + t; u < end_u4; u += kKSplit * 4) {
            const int xu = u << 1;
            const uint4 a0l = v0 ? __ldg(x0_base + xu) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 a0h = v0 ? __ldg(x0_base + xu + 1) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 a1l = v1 ? __ldg(x1_base + xu) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 a1h = v1 ? __ldg(x1_base + xu + 1) : make_uint4(0u, 0u, 0u, 0u);

            uint32_t bf0[2], bf1[2], bf2[2], bf3[2];
            if constexpr (FP16_MODE) {
                const uint4* w_base = reinterpret_cast<const uint4*>(a_weight) + static_cast<size_t>(n_row) * x_stride_u4;
                const uint4 bl = __ldcs(w_base + xu);
                const uint4 bh = __ldcs(w_base + xu + 1);
                bf0[0] = bl.x; bf0[1] = bl.y;
                bf1[0] = bl.z; bf1[1] = bl.w;
                bf2[0] = bh.x; bf2[1] = bh.y;
                bf3[0] = bh.z; bf3[1] = bh.w;
            } else {
                const uint4* w_base = reinterpret_cast<const uint4*>(a_weight) + static_cast<size_t>(n_row) * kTotalU4Fp8;
                const uint4 b8 = __ldcs(w_base + u);
                bf0[0] = fp8x2_to_h2raw(static_cast<uint16_t>(b8.x & 0xFFFFu));
                bf0[1] = fp8x2_to_h2raw(static_cast<uint16_t>(b8.x >> 16));
                bf1[0] = fp8x2_to_h2raw(static_cast<uint16_t>(b8.y & 0xFFFFu));
                bf1[1] = fp8x2_to_h2raw(static_cast<uint16_t>(b8.y >> 16));
                bf2[0] = fp8x2_to_h2raw(static_cast<uint16_t>(b8.z & 0xFFFFu));
                bf2[1] = fp8x2_to_h2raw(static_cast<uint16_t>(b8.z >> 16));
                bf3[0] = fp8x2_to_h2raw(static_cast<uint16_t>(b8.w & 0xFFFFu));
                bf3[1] = fp8x2_to_h2raw(static_cast<uint16_t>(b8.w >> 16));
            }

            uint32_t af0[4] = {a0l.x, a1l.x, a0l.y, a1l.y};
            mma_m16n8k16_f16(tot, af0, bf0);
            uint32_t af1[4] = {a0l.z, a1l.z, a0l.w, a1l.w};
            mma_m16n8k16_f16(tot, af1, bf1);
            uint32_t af2[4] = {a0h.x, a1h.x, a0h.y, a1h.y};
            mma_m16n8k16_f16(tot, af2, bf2);
            uint32_t af3[4] = {a0h.z, a1h.z, a0h.w, a1h.w};
            mma_m16n8k16_f16(tot, af3, bf3);
        }

        if constexpr (kKSplit > 1) {
            s_red[n_warp][k_warp][r0 * 8 + c0] = tot[0];
            s_red[n_warp][k_warp][r0 * 8 + c0 + 1] = tot[1];
            s_red[n_warp][k_warp][r1 * 8 + c0] = tot[2];
            s_red[n_warp][k_warp][r1 * 8 + c0 + 1] = tot[3];
            __syncthreads();
            if (k_warp == 0) {
                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                #pragma unroll
                for (int ks = 0; ks < kKSplit; ++ks) {
                    s0 += s_red[n_warp][ks][r0 * 8 + c0];
                    s1 += s_red[n_warp][ks][r0 * 8 + c0 + 1];
                    s2 += s_red[n_warp][ks][r1 * 8 + c0];
                    s3 += s_red[n_warp][ks][r1 * 8 + c0 + 1];
                }
                if (v0) {
                    partial_out[(static_cast<size_t>(d0 + r0) * R_DIM + n0 + c0) * CHUNK_STRIDE + chunk] = s0;
                    partial_out[(static_cast<size_t>(d0 + r0) * R_DIM + n0 + c0 + 1) * CHUNK_STRIDE + chunk] = s1;
                }
                if (v1) {
                    partial_out[(static_cast<size_t>(d0 + r1) * R_DIM + n0 + c0) * CHUNK_STRIDE + chunk] = s2;
                    partial_out[(static_cast<size_t>(d0 + r1) * R_DIM + n0 + c0 + 1) * CHUNK_STRIDE + chunk] = s3;
                }
            }
            if (d0 + 16 < d_rows) __syncthreads();
        } else {
            if (v0) {
                partial_out[(static_cast<size_t>(d0 + r0) * R_DIM + n0 + c0) * CHUNK_STRIDE + chunk] = tot[0];
                partial_out[(static_cast<size_t>(d0 + r0) * R_DIM + n0 + c0 + 1) * CHUNK_STRIDE + chunk] = tot[1];
            }
            if (v1) {
                partial_out[(static_cast<size_t>(d0 + r1) * R_DIM + n0 + c0) * CHUNK_STRIDE + chunk] = tot[2];
                partial_out[(static_cast<size_t>(d0 + r1) * R_DIM + n0 + c0 + 1) * CHUNK_STRIDE + chunk] = tot[3];
            }
        }
    }
}

template <bool FP16_MODE, int NUM_CHUNKS, int CHUNK_STRIDE>
__device__ __forceinline__ float load_reduce_partial(
    const float* __restrict__ partial_in,
    const float* __restrict__ scale_a,
    int d,
    int r_dim,
    int r_idx
) {
    const float* p = partial_in + (static_cast<size_t>(d) * r_dim + r_idx) * CHUNK_STRIDE;
    float sum = 0.0f;
    if constexpr (NUM_CHUNKS == 13 && CHUNK_STRIDE == 16) {
        const float4* p4 = reinterpret_cast<const float4*>(p);
        const float4 a = p4[0];
        const float4 b = p4[1];
        const float4 c = p4[2];
        sum = ((a.x + a.y) + (a.z + a.w)) + ((b.x + b.y) + (b.z + b.w)) + ((c.x + c.y) + (c.z + c.w)) + p[12];
    } else if constexpr (NUM_CHUNKS == 8 && CHUNK_STRIDE == 8) {
        const float4* p4 = reinterpret_cast<const float4*>(p);
        const float4 a = p4[0];
        const float4 b = p4[1];
        sum = ((a.x + a.y) + (a.z + a.w)) + ((b.x + b.y) + (b.z + b.w));
    } else {
        #pragma unroll
        for (int c = 0; c < NUM_CHUNKS; ++c) sum += p[c];
    }
    if constexpr (!FP16_MODE) {
        sum *= scale_a[r_idx];
    }
    return sum;
}

template <bool FP16_MODE>
__global__ __launch_bounds__(512)
void lora_b_qkv_tc_f16_kernel(
    const float* __restrict__ partial_in,
    const float* __restrict__ scale_a,
    const void* __restrict__ b_weight,
    const float* __restrict__ scale_b,
    half* __restrict__ q_f16,
    half* __restrict__ k_f16,
    half* __restrict__ v_f16,
    const DeviceStepParams* __restrict__ d_params,
    int max_d_rows,
    float scale_fp16
) {
    const int start = d_params->lora_row_start;
    const int m = d_params->m;
    if (start < 0 || start >= m) return;
    const int d_rows = min(m - start, max_d_rows);

    const int ch_base = blockIdx.x * 128;
    int seg = 0;
    int local_base = ch_base;
    half* dst_base = q_f16;
    int dst_stride = kQ;
    if (ch_base >= kQ && ch_base < kQ + kKV) {
        seg = 1;
        local_base = ch_base - kQ;
        dst_base = k_f16;
        dst_stride = kKV;
    } else if (ch_base >= kQ + kKV) {
        seg = 2;
        local_base = ch_base - (kQ + kKV);
        dst_base = v_f16;
        dst_stride = kKV;
    }
    const int r_off = seg * kRank;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int n_row = ch_base + wid * 8 + g;

    uint32_t bf0[2], bf1[2], bf2[2], bf3[2];
    if constexpr (FP16_MODE) {
        const uint4* wb = reinterpret_cast<const uint4*>(
            reinterpret_cast<const half*>(b_weight) + static_cast<size_t>(n_row) * kRank) + t * 2;
        const uint4 bl = __ldcs(wb + 0);
        const uint4 bh = __ldcs(wb + 1);
        bf0[0] = bl.x; bf0[1] = bl.y;
        bf1[0] = bl.z; bf1[1] = bl.w;
        bf2[0] = bh.x; bf2[1] = bh.y;
        bf3[0] = bh.z; bf3[1] = bh.w;
    } else {
        const uint4 b8 = __ldcs(
            reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(b_weight) + static_cast<size_t>(n_row) * kRank) + t);
        bf0[0] = fp8x2_to_h2raw(static_cast<uint16_t>(b8.x & 0xFFFFu));
        bf0[1] = fp8x2_to_h2raw(static_cast<uint16_t>(b8.x >> 16));
        bf1[0] = fp8x2_to_h2raw(static_cast<uint16_t>(b8.y & 0xFFFFu));
        bf1[1] = fp8x2_to_h2raw(static_cast<uint16_t>(b8.y >> 16));
        bf2[0] = fp8x2_to_h2raw(static_cast<uint16_t>(b8.z & 0xFFFFu));
        bf2[1] = fp8x2_to_h2raw(static_cast<uint16_t>(b8.z >> 16));
        bf3[0] = fp8x2_to_h2raw(static_cast<uint16_t>(b8.w & 0xFFFFu));
        bf3[1] = fp8x2_to_h2raw(static_cast<uint16_t>(b8.w >> 16));
    }

    const int c0 = ch_base + wid * 8 + t * 2;
    const int lc0 = local_base + wid * 8 + t * 2;
    const float sc0 = FP16_MODE ? scale_fp16 : scale_b[c0];
    const float sc1 = FP16_MODE ? scale_fp16 : scale_b[c0 + 1];

    __shared__ __align__(16) half s_rank[16][kRank];

    for (int d0 = 0; d0 < d_rows; d0 += 16) {
        const int cur_d = min(16, d_rows - d0);
        const int total_r = cur_d * kRank;
        for (int idx = tid; idx < total_r; idx += 512) {
            const int d = idx >> 6;
            const int r = idx & 63;
            const float v = load_reduce_partial<FP16_MODE, kQkvChunks, kQkvChunkStride>(
                partial_in, scale_a, d0 + d, kQkvRank, r_off + r);
            s_rank[d][r] = __float2half_rn(v);
        }
        __syncthreads();

        const bool v0 = (g < cur_d);
        const bool v1 = (g + 8 < cur_d);
        const uint4 a0l = v0 ? *reinterpret_cast<const uint4*>(&s_rank[g][t * 16]) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 a0h = v0 ? *reinterpret_cast<const uint4*>(&s_rank[g][t * 16 + 8]) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 a1l = v1 ? *reinterpret_cast<const uint4*>(&s_rank[g + 8][t * 16]) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 a1h = v1 ? *reinterpret_cast<const uint4*>(&s_rank[g + 8][t * 16 + 8]) : make_uint4(0u, 0u, 0u, 0u);

        float tot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        uint32_t af0[4] = {a0l.x, a1l.x, a0l.y, a1l.y};
        mma_m16n8k16_f16(tot, af0, bf0);
        uint32_t af1[4] = {a0l.z, a1l.z, a0l.w, a1l.w};
        mma_m16n8k16_f16(tot, af1, bf1);
        uint32_t af2[4] = {a0h.x, a1h.x, a0h.y, a1h.y};
        mma_m16n8k16_f16(tot, af2, bf2);
        uint32_t af3[4] = {a0h.z, a1h.z, a0h.w, a1h.w};
        mma_m16n8k16_f16(tot, af3, bf3);

        if (v0) {
            half2* ptr2 = reinterpret_cast<half2*>(dst_base + static_cast<size_t>(start + d0 + g) * dst_stride + lc0);
            const float2 cur = __half22float2(*ptr2);
            *ptr2 = __floats2half2_rn(cur.x + tot[0] * sc0, cur.y + tot[1] * sc1);
        }
        if (v1) {
            half2* ptr2 = reinterpret_cast<half2*>(dst_base + static_cast<size_t>(start + d0 + g + 8) * dst_stride + lc0);
            const float2 cur = __half22float2(*ptr2);
            *ptr2 = __floats2half2_rn(cur.x + tot[2] * sc0, cur.y + tot[3] * sc1);
        }
        if (d0 + 16 < d_rows) __syncthreads();
    }
}

template <bool FP16_MODE>
__global__ __launch_bounds__(512)
void lora_b_o_tc_f16_kernel(
    const float* __restrict__ partial_in,
    const float* __restrict__ scale_a,
    const void* __restrict__ b_weight,
    const float* __restrict__ scale_b,
    float* __restrict__ branch_f32,
    const DeviceStepParams* __restrict__ d_params,
    int max_d_rows,
    float scale_fp16
) {
    const int start = d_params->lora_row_start;
    const int m = d_params->m;
    if (start < 0 || start >= m) return;
    const int d_rows = min(m - start, max_d_rows);

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int ch_base = blockIdx.x * 128;
    const int n_row = ch_base + wid * 8 + g;

    uint32_t bf0[2], bf1[2], bf2[2], bf3[2];
    if constexpr (FP16_MODE) {
        const uint4* wb = reinterpret_cast<const uint4*>(
            reinterpret_cast<const half*>(b_weight) + static_cast<size_t>(n_row) * kRank) + t * 2;
        const uint4 bl = __ldcs(wb + 0);
        const uint4 bh = __ldcs(wb + 1);
        bf0[0] = bl.x; bf0[1] = bl.y;
        bf1[0] = bl.z; bf1[1] = bl.w;
        bf2[0] = bh.x; bf2[1] = bh.y;
        bf3[0] = bh.z; bf3[1] = bh.w;
    } else {
        const uint4 b8 = __ldcs(
            reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(b_weight) + static_cast<size_t>(n_row) * kRank) + t);
        bf0[0] = fp8x2_to_h2raw(static_cast<uint16_t>(b8.x & 0xFFFFu));
        bf0[1] = fp8x2_to_h2raw(static_cast<uint16_t>(b8.x >> 16));
        bf1[0] = fp8x2_to_h2raw(static_cast<uint16_t>(b8.y & 0xFFFFu));
        bf1[1] = fp8x2_to_h2raw(static_cast<uint16_t>(b8.y >> 16));
        bf2[0] = fp8x2_to_h2raw(static_cast<uint16_t>(b8.z & 0xFFFFu));
        bf2[1] = fp8x2_to_h2raw(static_cast<uint16_t>(b8.z >> 16));
        bf3[0] = fp8x2_to_h2raw(static_cast<uint16_t>(b8.w & 0xFFFFu));
        bf3[1] = fp8x2_to_h2raw(static_cast<uint16_t>(b8.w >> 16));
    }

    const int c0 = ch_base + wid * 8 + t * 2;
    const float sc0 = FP16_MODE ? scale_fp16 : scale_b[c0];
    const float sc1 = FP16_MODE ? scale_fp16 : scale_b[c0 + 1];

    __shared__ __align__(16) half s_rank[16][kRank];

    for (int d0 = 0; d0 < d_rows; d0 += 16) {
        const int cur_d = min(16, d_rows - d0);
        const int total_r = cur_d * kRank;
        for (int idx = tid; idx < total_r; idx += 512) {
            const int d = idx >> 6;
            const int r = idx & 63;
            const float v = load_reduce_partial<FP16_MODE, kOChunks, kOChunks>(
                partial_in, scale_a, d0 + d, kRank, r);
            s_rank[d][r] = __float2half_rn(v);
        }
        __syncthreads();

        const bool v0 = (g < cur_d);
        const bool v1 = (g + 8 < cur_d);
        const uint4 a0l = v0 ? *reinterpret_cast<const uint4*>(&s_rank[g][t * 16]) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 a0h = v0 ? *reinterpret_cast<const uint4*>(&s_rank[g][t * 16 + 8]) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 a1l = v1 ? *reinterpret_cast<const uint4*>(&s_rank[g + 8][t * 16]) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 a1h = v1 ? *reinterpret_cast<const uint4*>(&s_rank[g + 8][t * 16 + 8]) : make_uint4(0u, 0u, 0u, 0u);

        float tot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        uint32_t af0[4] = {a0l.x, a1l.x, a0l.y, a1l.y};
        mma_m16n8k16_f16(tot, af0, bf0);
        uint32_t af1[4] = {a0l.z, a1l.z, a0l.w, a1l.w};
        mma_m16n8k16_f16(tot, af1, bf1);
        uint32_t af2[4] = {a0h.x, a1h.x, a0h.y, a1h.y};
        mma_m16n8k16_f16(tot, af2, bf2);
        uint32_t af3[4] = {a0h.z, a1h.z, a0h.w, a1h.w};
        mma_m16n8k16_f16(tot, af3, bf3);

        if (v0) {
            float2* ptr2 = reinterpret_cast<float2*>(branch_f32 + static_cast<size_t>(start + d0 + g) * kH + c0);
            const float2 cur = *ptr2;
            *ptr2 = make_float2(cur.x + tot[0] * sc0, cur.y + tot[1] * sc1);
        }
        if (v1) {
            float2* ptr2 = reinterpret_cast<float2*>(branch_f32 + static_cast<size_t>(start + d0 + g + 8) * kH + c0);
            const float2 cur = *ptr2;
            *ptr2 = make_float2(cur.x + tot[2] * sc0, cur.y + tot[3] * sc1);
        }
        if (d0 + 16 < d_rows) __syncthreads();
    }
}

}

void init_solospec_lora_attrs() {
    static std::once_flag once;
    std::call_once(once, []() {
        auto set_max_sh = [](const void* fn) {
            CUDA_CHECK(cudaFuncSetAttribute(
                fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
        };
        set_max_sh(reinterpret_cast<const void*>(lora_a_tc_f16_kernel<true,  kH, kQkvRank, 8, 16, kQkvChunks, kQkvChunkStride>));
        set_max_sh(reinterpret_cast<const void*>(lora_a_tc_f16_kernel<false, kH, kQkvRank, 8, 16, kQkvChunks, kQkvChunkStride>));
        set_max_sh(reinterpret_cast<const void*>(lora_a_tc_f16_kernel<true,  kQ, kRank,    8, 8,  kOChunks,   kOChunks>));
        set_max_sh(reinterpret_cast<const void*>(lora_a_tc_f16_kernel<false, kQ, kRank,    8, 8,  kOChunks,   kOChunks>));
        set_max_sh(reinterpret_cast<const void*>(lora_b_qkv_tc_f16_kernel<true>));
        set_max_sh(reinterpret_cast<const void*>(lora_b_qkv_tc_f16_kernel<false>));
        set_max_sh(reinterpret_cast<const void*>(lora_b_o_tc_f16_kernel<true>));
        set_max_sh(reinterpret_cast<const void*>(lora_b_o_tc_f16_kernel<false>));
    });
}

void solospec_lora_qkv_add(
    const half* h_raw_f16,
    const SoloSpecLayerWeights& lw,
    half* q_f16,
    half* k_f16,
    half* v_f16,
    float* lora_partial_f32,
    const DeviceStepParams* d_params,
    int max_d_rows,
    float scale_fp16,
    bool fp16_mode,
    cudaStream_t stream
) {
    if (max_d_rows <= 0 || max_d_rows > kMaxSpecRows) {
        throw std::runtime_error("solospec_lora_qkv_add: invalid max_d_rows");
    }
    const dim3 grid_a(kQkvRank / 16, kQkvChunks);
    const int grid_b = kQkvOut / 128;

    if (fp16_mode) {
        lora_a_tc_f16_kernel<true, kH, kQkvRank, 8, 16, kQkvChunks, kQkvChunkStride><<<grid_a, 256, 0, stream>>>(
            h_raw_f16, lw.a_qkv, lora_partial_f32, d_params, max_d_rows);
        lora_b_qkv_tc_f16_kernel<true><<<grid_b, 512, 0, stream>>>(
            lora_partial_f32, nullptr, lw.b_qkv, nullptr, q_f16, k_f16, v_f16, d_params, max_d_rows, scale_fp16);
    } else {
        lora_a_tc_f16_kernel<false, kH, kQkvRank, 8, 16, kQkvChunks, kQkvChunkStride><<<grid_a, 256, 0, stream>>>(
            h_raw_f16, lw.a_qkv, lora_partial_f32, d_params, max_d_rows);
        lora_b_qkv_tc_f16_kernel<false><<<grid_b, 512, 0, stream>>>(
            lora_partial_f32, lw.scale_a_qkv, lw.b_qkv, lw.scale_b_qkv, q_f16, k_f16, v_f16, d_params, max_d_rows, scale_fp16);
    }
    CUDA_CHECK(cudaPeekAtLastError());
}

void solospec_lora_o_add(
    const half* gated_raw_f16,
    const SoloSpecLayerWeights& lw,
    float* branch_f32,
    float* lora_partial_f32,
    const DeviceStepParams* d_params,
    int max_d_rows,
    float scale_fp16,
    bool fp16_mode,
    cudaStream_t stream
) {
    if (max_d_rows <= 0 || max_d_rows > kMaxSpecRows) {
        throw std::runtime_error("solospec_lora_o_add: invalid max_d_rows");
    }
    const dim3 grid_a(kRank / 8, kOChunks);
    const int grid_b = kH / 128;

    if (fp16_mode) {
        lora_a_tc_f16_kernel<true, kQ, kRank, 8, 8, kOChunks, kOChunks><<<grid_a, 256, 0, stream>>>(
            gated_raw_f16, lw.a_o, lora_partial_f32, d_params, max_d_rows);
        lora_b_o_tc_f16_kernel<true><<<grid_b, 512, 0, stream>>>(
            lora_partial_f32, nullptr, lw.b_o, nullptr, branch_f32, d_params, max_d_rows, scale_fp16);
    } else {
        lora_a_tc_f16_kernel<false, kQ, kRank, 8, 8, kOChunks, kOChunks><<<grid_a, 256, 0, stream>>>(
            gated_raw_f16, lw.a_o, lora_partial_f32, d_params, max_d_rows);
        lora_b_o_tc_f16_kernel<false><<<grid_b, 512, 0, stream>>>(
            lora_partial_f32, lw.scale_a_o, lw.b_o, lw.scale_b_o, branch_f32, d_params, max_d_rows, scale_fp16);
    }
    CUDA_CHECK(cudaPeekAtLastError());
}

}
