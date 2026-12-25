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

constexpr int kKSub = 512;
constexpr int kQkvChunks = 5;
constexpr int kOChunks = 4;
constexpr int kStrip = 12;

static_assert(kQkvChunks * kMaxSpecRows * kQkvRank <= kLoraPartialFloats, "QKV partial overflow");
static_assert(kOChunks * kMaxSpecRows * kRank <= kLoraPartialFloats, "O partial overflow");

__device__ __forceinline__ float2 fp8x2_to_float2(uint16_t packed) {
    const __half2_raw hraw = __nv_cvt_fp8x2_to_halfraw2(
        static_cast<__nv_fp8x2_storage_t>(packed), __NV_E4M3);
    const half2 h2 = *reinterpret_cast<const half2*>(&hraw);
    return __half22float2(h2);
}

__device__ __forceinline__ void load_fp8_w16(const uint8_t* ptr, float2 w[8]) {
    const uint4 v = *reinterpret_cast<const uint4*>(ptr);
    w[0] = fp8x2_to_float2(static_cast<uint16_t>(v.x & 0xFFFFu));
    w[1] = fp8x2_to_float2(static_cast<uint16_t>(v.x >> 16));
    w[2] = fp8x2_to_float2(static_cast<uint16_t>(v.y & 0xFFFFu));
    w[3] = fp8x2_to_float2(static_cast<uint16_t>(v.y >> 16));
    w[4] = fp8x2_to_float2(static_cast<uint16_t>(v.z & 0xFFFFu));
    w[5] = fp8x2_to_float2(static_cast<uint16_t>(v.z >> 16));
    w[6] = fp8x2_to_float2(static_cast<uint16_t>(v.w & 0xFFFFu));
    w[7] = fp8x2_to_float2(static_cast<uint16_t>(v.w >> 16));
}

__device__ __forceinline__ void load_fp16_w16(const half* ptr, float2 w[8]) {
    const uint4* u4 = reinterpret_cast<const uint4*>(ptr);
    const uint4 u0 = u4[0];
    const uint4 u1 = u4[1];
    const half2* h0 = reinterpret_cast<const half2*>(&u0);
    const half2* h1 = reinterpret_cast<const half2*>(&u1);
    w[0] = __half22float2(h0[0]);
    w[1] = __half22float2(h0[1]);
    w[2] = __half22float2(h0[2]);
    w[3] = __half22float2(h0[3]);
    w[4] = __half22float2(h1[0]);
    w[5] = __half22float2(h1[1]);
    w[6] = __half22float2(h1[2]);
    w[7] = __half22float2(h1[3]);
}

template <bool FP16_MODE, int K_DIM, int R_DIM, int THREADS, int RANKS_PER_WARP, int NUM_CHUNKS, int MAX_D>
__device__ __forceinline__ void lora_a_accum_strip(
    const half* __restrict__ x_raw,
    const void* __restrict__ a_weight,
    float* __restrict__ partial_out,
    half s_x[kStrip][kKSub],
    int start,
    int d0,
    int strip,
    int t_beg,
    int t_cnt,
    int chunk,
    int r0,
    int tid,
    int lane
) {
    float acc[RANKS_PER_WARP][MAX_D];
    #pragma unroll
    for (int ri = 0; ri < RANKS_PER_WARP; ++ri) {
        #pragma unroll
        for (int d = 0; d < MAX_D; ++d) {
            acc[ri][d] = 0.0f;
        }
    }

    constexpr int kU4PerSub = kKSub >> 3;
    const int total_u4 = strip * kU4PerSub;

    for (int st = 0; st < t_cnt; ++st) {
        const int k0 = (t_beg + st) * kKSub;
        for (int idx = tid; idx < total_u4; idx += THREADS) {
            const int d = idx >> 6;
            const int c = idx & 63;
            reinterpret_cast<uint4*>(s_x[d])[c] =
                reinterpret_cast<const uint4*>(x_raw + static_cast<size_t>(start + d0 + d) * K_DIM + k0)[c];
        }
        __syncthreads();

        #pragma unroll
        for (int ri = 0; ri < RANKS_PER_WARP; ++ri) {
            float2 w[8];
            if constexpr (FP16_MODE) {
                const half* wh = reinterpret_cast<const half*>(a_weight)
                    + static_cast<size_t>(r0 + ri) * K_DIM + k0 + lane * 16;
                load_fp16_w16(wh, w);
            } else {
                const uint8_t* w8 = static_cast<const uint8_t*>(a_weight)
                    + static_cast<size_t>(r0 + ri) * K_DIM + k0 + lane * 16;
                load_fp8_w16(w8, w);
            }

            #pragma unroll
            for (int d = 0; d < MAX_D; ++d) {
                if (d < strip) {
                    const uint4* sx_u4 = reinterpret_cast<const uint4*>(s_x[d]) + lane * 2;
                    const uint4 x_u0 = sx_u4[0];
                    const uint4 x_u1 = sx_u4[1];
                    const half2* h0 = reinterpret_cast<const half2*>(&x_u0);
                    const half2* h1 = reinterpret_cast<const half2*>(&x_u1);
                    const float2 x0 = __half22float2(h0[0]);
                    const float2 x1 = __half22float2(h0[1]);
                    const float2 x2 = __half22float2(h0[2]);
                    const float2 x3 = __half22float2(h0[3]);
                    const float2 x4 = __half22float2(h1[0]);
                    const float2 x5 = __half22float2(h1[1]);
                    const float2 x6 = __half22float2(h1[2]);
                    const float2 x7 = __half22float2(h1[3]);
                    float a = acc[ri][d];
                    a = fmaf(w[0].x, x0.x, a); a = fmaf(w[0].y, x0.y, a);
                    a = fmaf(w[1].x, x1.x, a); a = fmaf(w[1].y, x1.y, a);
                    a = fmaf(w[2].x, x2.x, a); a = fmaf(w[2].y, x2.y, a);
                    a = fmaf(w[3].x, x3.x, a); a = fmaf(w[3].y, x3.y, a);
                    a = fmaf(w[4].x, x4.x, a); a = fmaf(w[4].y, x4.y, a);
                    a = fmaf(w[5].x, x5.x, a); a = fmaf(w[5].y, x5.y, a);
                    a = fmaf(w[6].x, x6.x, a); a = fmaf(w[6].y, x6.y, a);
                    a = fmaf(w[7].x, x7.x, a); a = fmaf(w[7].y, x7.y, a);
                    acc[ri][d] = a;
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int ri = 0; ri < RANKS_PER_WARP; ++ri) {
        #pragma unroll
        for (int d = 0; d < MAX_D; ++d) {
            if (d < strip) {
                float val = acc[ri][d];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    val += __shfl_xor_sync(0xffffffffu, val, off);
                }
                if (lane == 0) {
                    partial_out[(static_cast<size_t>(d0 + d) * R_DIM + r0 + ri) * NUM_CHUNKS + chunk] = val;
                }
            }
        }
    }
}

template <bool FP16_MODE, int K_DIM, int R_DIM, int THREADS, int RANKS_PER_WARP, int NUM_CHUNKS>
__global__ __launch_bounds__(THREADS)
void lora_a_splitk_partial_kernel(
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

    const int chunk = blockIdx.y;
    int t_beg, t_cnt;
    if constexpr (NUM_CHUNKS == 5) {
        if (chunk < 3) {
            t_beg = chunk * 3;
            t_cnt = 3;
        } else {
            t_beg = 9 + (chunk - 3) * 2;
            t_cnt = 2;
        }
    } else {
        t_beg = chunk * 2;
        t_cnt = 2;
    }

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    constexpr int kWarps = THREADS >> 5;
    const int r0 = blockIdx.x * (kWarps * RANKS_PER_WARP) + wid * RANKS_PER_WARP;

    __shared__ __align__(16) half s_x[kStrip][kKSub];

    for (int d0 = 0; d0 < d_rows; d0 += kStrip) {
        const int strip = min(kStrip, d_rows - d0);
        if (strip <= 8) {
            lora_a_accum_strip<FP16_MODE, K_DIM, R_DIM, THREADS, RANKS_PER_WARP, NUM_CHUNKS, 8>(
                x_raw, a_weight, partial_out, s_x, start, d0, strip, t_beg, t_cnt, chunk, r0, tid, lane);
        } else {
            lora_a_accum_strip<FP16_MODE, K_DIM, R_DIM, THREADS, RANKS_PER_WARP, NUM_CHUNKS, 12>(
                x_raw, a_weight, partial_out, s_x, start, d0, strip, t_beg, t_cnt, chunk, r0, tid, lane);
        }
    }
}

template <bool FP16_MODE>
__global__ __launch_bounds__(256)
void lora_b_qkv_add_kernel(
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

    const int ch_base = blockIdx.x * 64;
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
    const int ch_in_warp = lane >> 2;
    const int sub_lane = lane & 3;
    const int ch = ch_base + wid * 8 + ch_in_warp;
    const int local_ch = local_base + wid * 8 + ch_in_warp;

    __shared__ __align__(16) float s_rank[kMaxSpecRows][kRank];
    const int total_r = d_rows * kRank;
    for (int idx = tid; idx < total_r; idx += 256) {
        const int d = idx >> 6;
        const int r = idx & 63;
        const float* p = partial_in + (static_cast<size_t>(d) * kQkvRank + r_off + r) * kQkvChunks;
        float sum = (p[0] + p[1]) + (p[2] + p[3]) + p[4];
        if constexpr (!FP16_MODE) {
            sum *= scale_a[r_off + r];
        }
        s_rank[d][r] = sum;
    }
    __syncthreads();

    const int rk0 = sub_lane * 16;
    float2 w[8];
    if constexpr (FP16_MODE) {
        const half* row = reinterpret_cast<const half*>(b_weight) + static_cast<size_t>(ch) * kRank + rk0;
        load_fp16_w16(row, w);
    } else {
        const uint8_t* row = static_cast<const uint8_t*>(b_weight) + static_cast<size_t>(ch) * kRank + rk0;
        load_fp8_w16(row, w);
    }
    const float mult = FP16_MODE ? scale_fp16 : scale_b[ch];

    for (int d = 0; d < d_rows; ++d) {
        const float4* sr = reinterpret_cast<const float4*>(&s_rank[d][rk0]);
        const float4 r0 = sr[0];
        const float4 r1 = sr[1];
        const float4 r2 = sr[2];
        const float4 r3 = sr[3];
        float acc = w[0].x * r0.x;
        acc = fmaf(w[0].y, r0.y, acc);
        acc = fmaf(w[1].x, r0.z, acc);
        acc = fmaf(w[1].y, r0.w, acc);
        acc = fmaf(w[2].x, r1.x, acc);
        acc = fmaf(w[2].y, r1.y, acc);
        acc = fmaf(w[3].x, r1.z, acc);
        acc = fmaf(w[3].y, r1.w, acc);
        acc = fmaf(w[4].x, r2.x, acc);
        acc = fmaf(w[4].y, r2.y, acc);
        acc = fmaf(w[5].x, r2.z, acc);
        acc = fmaf(w[5].y, r2.w, acc);
        acc = fmaf(w[6].x, r3.x, acc);
        acc = fmaf(w[6].y, r3.y, acc);
        acc = fmaf(w[7].x, r3.z, acc);
        acc = fmaf(w[7].y, r3.w, acc);
        acc += __shfl_xor_sync(0xffffffffu, acc, 2);
        acc += __shfl_xor_sync(0xffffffffu, acc, 1);
        if (sub_lane == 0) {
            half* ptr = dst_base + static_cast<size_t>(start + d) * dst_stride + local_ch;
            *ptr = __float2half_rn(__half2float(*ptr) + acc * mult);
        }
    }
}

template <bool FP16_MODE>
__global__ __launch_bounds__(256)
void lora_b_o_add_kernel(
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
    const int ch_in_warp = lane >> 2;
    const int sub_lane = lane & 3;
    const int rk0 = sub_lane * 16;

    __shared__ __align__(16) float s_rank[kMaxSpecRows][kRank];
    const int total_r = d_rows * kRank;
    for (int idx = tid; idx < total_r; idx += 256) {
        const int d = idx >> 6;
        const int r = idx & 63;
        const float4 p4 = reinterpret_cast<const float4*>(partial_in)[static_cast<size_t>(d) * kRank + r];
        float sum = (p4.x + p4.y) + (p4.z + p4.w);
        if constexpr (!FP16_MODE) {
            sum *= scale_a[r];
        }
        s_rank[d][r] = sum;
    }
    __syncthreads();

    const int ch0 = blockIdx.x * 128 + wid * 8 + ch_in_warp;
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int ch = ch0 + pass * 64;
        float2 w[8];
        if constexpr (FP16_MODE) {
            const half* row = reinterpret_cast<const half*>(b_weight) + static_cast<size_t>(ch) * kRank + rk0;
            load_fp16_w16(row, w);
        } else {
            const uint8_t* row = static_cast<const uint8_t*>(b_weight) + static_cast<size_t>(ch) * kRank + rk0;
            load_fp8_w16(row, w);
        }
        const float mult = FP16_MODE ? scale_fp16 : scale_b[ch];

        for (int d = 0; d < d_rows; ++d) {
            const float4* sr = reinterpret_cast<const float4*>(&s_rank[d][rk0]);
            const float4 r0 = sr[0];
            const float4 r1 = sr[1];
            const float4 r2 = sr[2];
            const float4 r3 = sr[3];
            float acc = w[0].x * r0.x;
            acc = fmaf(w[0].y, r0.y, acc);
            acc = fmaf(w[1].x, r0.z, acc);
            acc = fmaf(w[1].y, r0.w, acc);
            acc = fmaf(w[2].x, r1.x, acc);
            acc = fmaf(w[2].y, r1.y, acc);
            acc = fmaf(w[3].x, r1.z, acc);
            acc = fmaf(w[3].y, r1.w, acc);
            acc = fmaf(w[4].x, r2.x, acc);
            acc = fmaf(w[4].y, r2.y, acc);
            acc = fmaf(w[5].x, r2.z, acc);
            acc = fmaf(w[5].y, r2.w, acc);
            acc = fmaf(w[6].x, r3.x, acc);
            acc = fmaf(w[6].y, r3.y, acc);
            acc = fmaf(w[7].x, r3.z, acc);
            acc = fmaf(w[7].y, r3.w, acc);
            acc += __shfl_xor_sync(0xffffffffu, acc, 2);
            acc += __shfl_xor_sync(0xffffffffu, acc, 1);
            if (sub_lane == 0) {
                branch_f32[static_cast<size_t>(start + d) * kH + ch] += acc * mult;
            }
        }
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
        set_max_sh(reinterpret_cast<const void*>(lora_a_splitk_partial_kernel<true,  kH, kQkvRank, 256, 2, kQkvChunks>));
        set_max_sh(reinterpret_cast<const void*>(lora_a_splitk_partial_kernel<false, kH, kQkvRank, 256, 2, kQkvChunks>));
        set_max_sh(reinterpret_cast<const void*>(lora_a_splitk_partial_kernel<true,  kQ, kRank,    128, 1, kOChunks>));
        set_max_sh(reinterpret_cast<const void*>(lora_a_splitk_partial_kernel<false, kQ, kRank,    128, 1, kOChunks>));
        set_max_sh(reinterpret_cast<const void*>(lora_b_qkv_add_kernel<true>));
        set_max_sh(reinterpret_cast<const void*>(lora_b_qkv_add_kernel<false>));
        set_max_sh(reinterpret_cast<const void*>(lora_b_o_add_kernel<true>));
        set_max_sh(reinterpret_cast<const void*>(lora_b_o_add_kernel<false>));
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
    const dim3 grid_a(12, kQkvChunks);
    const int grid_b = kQkvOut / 64;

    if (fp16_mode) {
        lora_a_splitk_partial_kernel<true, kH, kQkvRank, 256, 2, kQkvChunks><<<grid_a, 256, 0, stream>>>(
            h_raw_f16, lw.a_qkv, lora_partial_f32, d_params, max_d_rows);
        lora_b_qkv_add_kernel<true><<<grid_b, 256, 0, stream>>>(
            lora_partial_f32, nullptr, lw.b_qkv, nullptr, q_f16, k_f16, v_f16, d_params, max_d_rows, scale_fp16);
    } else {
        lora_a_splitk_partial_kernel<false, kH, kQkvRank, 256, 2, kQkvChunks><<<grid_a, 256, 0, stream>>>(
            h_raw_f16, lw.a_qkv, lora_partial_f32, d_params, max_d_rows);
        lora_b_qkv_add_kernel<false><<<grid_b, 256, 0, stream>>>(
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
    const dim3 grid_a(16, kOChunks);
    const int grid_b = kH / 128;

    if (fp16_mode) {
        lora_a_splitk_partial_kernel<true, kQ, kRank, 128, 1, kOChunks><<<grid_a, 128, 0, stream>>>(
            gated_raw_f16, lw.a_o, lora_partial_f32, d_params, max_d_rows);
        lora_b_o_add_kernel<true><<<grid_b, 256, 0, stream>>>(
            lora_partial_f32, nullptr, lw.b_o, nullptr, branch_f32, d_params, max_d_rows, scale_fp16);
    } else {
        lora_a_splitk_partial_kernel<false, kQ, kRank, 128, 1, kOChunks><<<grid_a, 128, 0, stream>>>(
            gated_raw_f16, lw.a_o, lora_partial_f32, d_params, max_d_rows);
        lora_b_o_add_kernel<false><<<grid_b, 256, 0, stream>>>(
            lora_partial_f32, lw.scale_a_o, lw.b_o, lw.scale_b_o, branch_f32, d_params, max_d_rows, scale_fp16);
    }
    CUDA_CHECK(cudaPeekAtLastError());
}

}
