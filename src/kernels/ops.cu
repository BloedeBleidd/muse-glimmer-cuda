#include "ops.cuh"
#include "../common/cuda_utils.hpp"

#include <cmath>
#include <cfloat>
#include <mutex>
#include <stdexcept>

namespace mge::ops {

namespace {

template <int THREADS>
__device__ __forceinline__ float block_reduce_sum(float val) {
    constexpr int WARPS = THREADS / 32;
    __shared__ float shared[WARPS];
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, off);
    }
    if (lane == 0) shared[wid] = val;
    __syncthreads();
    float out = (lane < WARPS) ? shared[lane] : 0.0f;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        out += __shfl_xor_sync(0xffffffffu, out, off);
    }
    return out;
}

template <int THREADS>
__global__ void embed_bf16_to_f32_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ emb,
    float* __restrict__ out,
    int hidden,
    float eps
) {
    const int row = blockIdx.x;
    const __nv_bfloat16* src = emb + static_cast<size_t>(row) * hidden;
    float* dst = out + static_cast<size_t>(row) * hidden;

    float sum_sq = 0.0f;
    if ((hidden & 7) == 0) {
        const int vec_n = hidden >> 3;
        const uint4* src_u4 = reinterpret_cast<const uint4*>(src);
        for (int i = threadIdx.x; i < vec_n; i += THREADS) {
            const uint4 u = src_u4[i];
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 f = __bfloat1622float2(b2[k]);
                sum_sq = fmaf(f.x, f.x, sum_sq);
                sum_sq = fmaf(f.y, f.y, sum_sq);
            }
        }
        const float total = block_reduce_sum<THREADS>(sum_sq);
        const float inv_rms = rsqrtf(total / static_cast<float>(hidden) + eps);
        float4* dst_f4 = reinterpret_cast<float4*>(dst);
        for (int i = threadIdx.x; i < vec_n; i += THREADS) {
            const uint4 u = src_u4[i];
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u);
            const float2 f0 = __bfloat1622float2(b2[0]);
            const float2 f1 = __bfloat1622float2(b2[1]);
            const float2 f2 = __bfloat1622float2(b2[2]);
            const float2 f3 = __bfloat1622float2(b2[3]);
            dst_f4[2 * i + 0] = make_float4(f0.x * inv_rms, f0.y * inv_rms, f1.x * inv_rms, f1.y * inv_rms);
            dst_f4[2 * i + 1] = make_float4(f2.x * inv_rms, f2.y * inv_rms, f3.x * inv_rms, f3.y * inv_rms);
        }
        return;
    }

    for (int i = threadIdx.x; i < hidden; i += THREADS) {
        float v = __bfloat162float(src[i]);
        sum_sq = fmaf(v, v, sum_sq);
    }
    const float total = block_reduce_sum<THREADS>(sum_sq);
    const float inv_rms = rsqrtf(total / static_cast<float>(hidden) + eps);

    for (int i = threadIdx.x; i < hidden; i += THREADS) {
        float v = __bfloat162float(src[i]);
        dst[i] = v * inv_rms;
    }
}

template <int THREADS>
__global__ void rmsnorm_f32_to_f16_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w_eff,
    half* __restrict__ out,
    int hidden,
    float eps
) {
    const int row = blockIdx.x;
    const float* src = x + static_cast<size_t>(row) * hidden;
    half* dst = out + static_cast<size_t>(row) * hidden;

    float sum_sq = 0.0f;
    if ((hidden & 3) == 0) {
        const int vec_n = hidden >> 2;
        const float4* src4 = reinterpret_cast<const float4*>(src);
        const float4* w4 = reinterpret_cast<const float4*>(w_eff);
        half2* dst2 = reinterpret_cast<half2*>(dst);
        if (vec_n <= 4 * THREADS) {
            float4 v_reg[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int i = threadIdx.x + k * THREADS;
                if (i < vec_n) {
                    const float4 v = src4[i];
                    v_reg[k] = v;
                    sum_sq = fmaf(v.x, v.x, sum_sq);
                    sum_sq = fmaf(v.y, v.y, sum_sq);
                    sum_sq = fmaf(v.z, v.z, sum_sq);
                    sum_sq = fmaf(v.w, v.w, sum_sq);
                }
            }
            const float total = block_reduce_sum<THREADS>(sum_sq);
            const float inv_rms = rsqrtf(total / static_cast<float>(hidden) + eps);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int i = threadIdx.x + k * THREADS;
                if (i < vec_n) {
                    const float4 v = v_reg[k];
                    const float4 w = w4[i];
                    dst2[2 * i + 0] = __floats2half2_rn(v.x * inv_rms * w.x, v.y * inv_rms * w.y);
                    dst2[2 * i + 1] = __floats2half2_rn(v.z * inv_rms * w.z, v.w * inv_rms * w.w);
                }
            }
            return;
        }
        for (int i = threadIdx.x; i < vec_n; i += THREADS) {
            const float4 v = src4[i];
            sum_sq = fmaf(v.x, v.x, sum_sq);
            sum_sq = fmaf(v.y, v.y, sum_sq);
            sum_sq = fmaf(v.z, v.z, sum_sq);
            sum_sq = fmaf(v.w, v.w, sum_sq);
        }
        const float total = block_reduce_sum<THREADS>(sum_sq);
        const float inv_rms = rsqrtf(total / static_cast<float>(hidden) + eps);
        for (int i = threadIdx.x; i < vec_n; i += THREADS) {
            const float4 v = src4[i];
            const float4 w = w4[i];
            dst2[2 * i + 0] = __floats2half2_rn(v.x * inv_rms * w.x, v.y * inv_rms * w.y);
            dst2[2 * i + 1] = __floats2half2_rn(v.z * inv_rms * w.z, v.w * inv_rms * w.w);
        }
        return;
    }

    for (int i = threadIdx.x; i < hidden; i += THREADS) {
        float v = src[i];
        sum_sq = fmaf(v, v, sum_sq);
    }
    const float total = block_reduce_sum<THREADS>(sum_sq);
    const float inv_rms = rsqrtf(total / static_cast<float>(hidden) + eps);

    for (int i = threadIdx.x; i < hidden; i += THREADS) {
        float y = src[i] * inv_rms * w_eff[i];
        dst[i] = __float2half_rn(y);
    }
}

template <int THREADS>
__global__ void rmsnorm_f32_resid_add_kernel(
    float* __restrict__ x,
    const float* __restrict__ branch,
    const float* __restrict__ w_eff,
    int hidden,
    float eps
) {
    const int row = blockIdx.x;
    float* dst = x + static_cast<size_t>(row) * hidden;
    const float* src = branch + static_cast<size_t>(row) * hidden;

    float sum_sq = 0.0f;
    if ((hidden & 3) == 0) {
        const int vec_n = hidden >> 2;
        const float4* src4 = reinterpret_cast<const float4*>(src);
        const float4* w4 = reinterpret_cast<const float4*>(w_eff);
        float4* dst4 = reinterpret_cast<float4*>(dst);
        if (vec_n <= 4 * THREADS) {
            float4 v_reg[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int i = threadIdx.x + k * THREADS;
                if (i < vec_n) {
                    const float4 v = src4[i];
                    v_reg[k] = v;
                    sum_sq = fmaf(v.x, v.x, sum_sq);
                    sum_sq = fmaf(v.y, v.y, sum_sq);
                    sum_sq = fmaf(v.z, v.z, sum_sq);
                    sum_sq = fmaf(v.w, v.w, sum_sq);
                }
            }
            const float total = block_reduce_sum<THREADS>(sum_sq);
            const float inv_rms = rsqrtf(total / static_cast<float>(hidden) + eps);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int i = threadIdx.x + k * THREADS;
                if (i < vec_n) {
                    const float4 v = v_reg[k];
                    const float4 w = w4[i];
                    float4 xd = dst4[i];
                    xd.x += v.x * inv_rms * w.x;
                    xd.y += v.y * inv_rms * w.y;
                    xd.z += v.z * inv_rms * w.z;
                    xd.w += v.w * inv_rms * w.w;
                    dst4[i] = xd;
                }
            }
            return;
        }
        for (int i = threadIdx.x; i < vec_n; i += THREADS) {
            const float4 v = src4[i];
            sum_sq = fmaf(v.x, v.x, sum_sq);
            sum_sq = fmaf(v.y, v.y, sum_sq);
            sum_sq = fmaf(v.z, v.z, sum_sq);
            sum_sq = fmaf(v.w, v.w, sum_sq);
        }
        const float total = block_reduce_sum<THREADS>(sum_sq);
        const float inv_rms = rsqrtf(total / static_cast<float>(hidden) + eps);
        for (int i = threadIdx.x; i < vec_n; i += THREADS) {
            const float4 v = src4[i];
            const float4 w = w4[i];
            float4 xd = dst4[i];
            xd.x += v.x * inv_rms * w.x;
            xd.y += v.y * inv_rms * w.y;
            xd.z += v.z * inv_rms * w.z;
            xd.w += v.w * inv_rms * w.w;
            dst4[i] = xd;
        }
        return;
    }

    for (int i = threadIdx.x; i < hidden; i += THREADS) {
        float v = src[i];
        sum_sq = fmaf(v, v, sum_sq);
    }
    const float total = block_reduce_sum<THREADS>(sum_sq);
    const float inv_rms = rsqrtf(total / static_cast<float>(hidden) + eps);

    for (int i = threadIdx.x; i < hidden; i += THREADS) {
        dst[i] += src[i] * inv_rms * w_eff[i];
    }
}

template <int THREADS>
__global__ void rmsnorm_f32_resid_add_and_next_rmsnorm_f16_kernel(
    float* __restrict__ x,
    const float* __restrict__ branch,
    const float* __restrict__ w_post,
    const float* __restrict__ w_next,
    half* __restrict__ out_next,
    int hidden,
    float eps_post,
    float eps_next
) {
    const int row = blockIdx.x;
    const int vec_n = hidden >> 2;
    float4* dst4 = reinterpret_cast<float4*>(x + static_cast<size_t>(row) * hidden);
    const float4* b4 = reinterpret_cast<const float4*>(branch + static_cast<size_t>(row) * hidden);
    const float4* wp4 = reinterpret_cast<const float4*>(w_post);
    const float4* wn4 = reinterpret_cast<const float4*>(w_next);
    half2* out2 = reinterpret_cast<half2*>(out_next + static_cast<size_t>(row) * hidden);

    float4 b_reg[4];
    float sum_sq_post = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int i = threadIdx.x + k * THREADS;
        if (i < vec_n) {
            const float4 v = b4[i];
            b_reg[k] = v;
            sum_sq_post = fmaf(v.x, v.x, sum_sq_post);
            sum_sq_post = fmaf(v.y, v.y, sum_sq_post);
            sum_sq_post = fmaf(v.z, v.z, sum_sq_post);
            sum_sq_post = fmaf(v.w, v.w, sum_sq_post);
        }
    }
    const float total_post = block_reduce_sum<THREADS>(sum_sq_post);
    const float inv_rms_post = rsqrtf(total_post / static_cast<float>(hidden) + eps_post);
    __syncthreads();

    float4 x_reg[4];
    float sum_sq_next = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int i = threadIdx.x + k * THREADS;
        if (i < vec_n) {
            const float4 b = b_reg[k];
            const float4 wp = wp4[i];
            float4 xd = dst4[i];
            xd.x += b.x * inv_rms_post * wp.x;
            xd.y += b.y * inv_rms_post * wp.y;
            xd.z += b.z * inv_rms_post * wp.z;
            xd.w += b.w * inv_rms_post * wp.w;
            dst4[i] = xd;
            x_reg[k] = xd;
            sum_sq_next = fmaf(xd.x, xd.x, sum_sq_next);
            sum_sq_next = fmaf(xd.y, xd.y, sum_sq_next);
            sum_sq_next = fmaf(xd.z, xd.z, sum_sq_next);
            sum_sq_next = fmaf(xd.w, xd.w, sum_sq_next);
        }
    }
    const float total_next = block_reduce_sum<THREADS>(sum_sq_next);
    const float inv_rms_next = rsqrtf(total_next / static_cast<float>(hidden) + eps_next);

    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int i = threadIdx.x + k * THREADS;
        if (i < vec_n) {
            const float4 xv = x_reg[k];
            const float4 wn = wn4[i];
            out2[2 * i + 0] = __floats2half2_rn(xv.x * inv_rms_next * wn.x, xv.y * inv_rms_next * wn.y);
            out2[2 * i + 1] = __floats2half2_rn(xv.z * inv_rms_next * wn.z, xv.w * inv_rms_next * wn.w);
        }
    }
}

__device__ __forceinline__ void had128_warp_suh_store(
    half2 h01,
    half2 h23,
    const half* __restrict__ suh,
    half* __restrict__ out_had,
    int row,
    int s,
    int m,
    int hidden,
    int vec_idx,
    int lane
) {
    constexpr float kInvSqrt128 = 0.088388347648f;
    const uint2 su = reinterpret_cast<const uint2*>(suh)[vec_idx];
    const half2* s2 = reinterpret_cast<const half2*>(&su);
    const half2 a0 = __hmul2(h01, s2[0]);
    const half2 a1 = __hmul2(h23, s2[1]);
    const float v0 = __half2float(__low2half(a0));
    const float v1 = __half2float(__high2half(a0));
    const float v2 = __half2float(__low2half(a1));
    const float v3 = __half2float(__high2half(a1));
    const float x0 = v0 + v1;
    const float d0 = v0 - v1;
    const float x1 = v2 + v3;
    const float d1 = v2 - v3;
    float r0 = x0 + x1;
    float r1 = d0 + d1;
    float r2 = x0 - x1;
    float r3 = d0 - d1;
    #pragma unroll
    for (int sh = 1; sh < 32; sh <<= 1) {
        const float sign = (lane & sh) ? -1.0f : 1.0f;
        r0 = fmaf(r0, sign, __shfl_xor_sync(0xffffffffu, r0, sh));
        r1 = fmaf(r1, sign, __shfl_xor_sync(0xffffffffu, r1, sh));
        r2 = fmaf(r2, sign, __shfl_xor_sync(0xffffffffu, r2, sh));
        r3 = fmaf(r3, sign, __shfl_xor_sync(0xffffffffu, r3, sh));
    }
    const half2 rh0 = __floats2half2_rn(r0 * kInvSqrt128, r1 * kInvSqrt128);
    const half2 rh1 = __floats2half2_rn(r2 * kInvSqrt128, r3 * kInvSqrt128);
    uint2 out_u;
    out_u.x = *reinterpret_cast<const uint32_t*>(&rh0);
    out_u.y = *reinterpret_cast<const uint32_t*>(&rh1);
    reinterpret_cast<uint2*>(out_had + (static_cast<size_t>(s) * m + row) * hidden)[vec_idx] = out_u;
}

template <int THREADS, int NUM_SUH, bool WRITE_RAW>
__global__ void rmsnorm_f32_to_f16_had_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w_eff,
    half* __restrict__ out_raw,
    half* __restrict__ out_had,
    const half* __restrict__ suh0,
    const half* __restrict__ suh1,
    const half* __restrict__ suh2,
    const half* __restrict__ suh3,
    int m,
    int hidden,
    float eps
) {
    const int row = blockIdx.x;
    const int vec_n = hidden >> 2;
    const float4* src4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(row) * hidden);
    const float4* w4 = reinterpret_cast<const float4*>(w_eff);
    half2* out2 = WRITE_RAW ? reinterpret_cast<half2*>(out_raw + static_cast<size_t>(row) * hidden) : nullptr;

    float4 v_reg[4];
    float sum_sq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int i = threadIdx.x + k * THREADS;
        if (i < vec_n) {
            const float4 v = src4[i];
            v_reg[k] = v;
            sum_sq = fmaf(v.x, v.x, sum_sq);
            sum_sq = fmaf(v.y, v.y, sum_sq);
            sum_sq = fmaf(v.z, v.z, sum_sq);
            sum_sq = fmaf(v.w, v.w, sum_sq);
        }
    }
    const float total = block_reduce_sum<THREADS>(sum_sq);
    const float inv_rms = rsqrtf(total / static_cast<float>(hidden) + eps);
    const int lane = threadIdx.x & 31;

    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int i = threadIdx.x + k * THREADS;
        if (i < vec_n) {
            const float4 v = v_reg[k];
            const float4 w = w4[i];
            const half2 h01 = __floats2half2_rn(v.x * inv_rms * w.x, v.y * inv_rms * w.y);
            const half2 h23 = __floats2half2_rn(v.z * inv_rms * w.z, v.w * inv_rms * w.w);
            if constexpr (WRITE_RAW) {
                out2[2 * i + 0] = h01;
                out2[2 * i + 1] = h23;
            }
            had128_warp_suh_store(h01, h23, suh0, out_had, row, 0, m, hidden, i, lane);
            if constexpr (NUM_SUH >= 2) {
                had128_warp_suh_store(h01, h23, suh1, out_had, row, 1, m, hidden, i, lane);
            }
            if constexpr (NUM_SUH >= 4) {
                had128_warp_suh_store(h01, h23, suh2, out_had, row, 2, m, hidden, i, lane);
                had128_warp_suh_store(h01, h23, suh3, out_had, row, 3, m, hidden, i, lane);
            }
        }
    }
}

template <int THREADS, int NUM_SUH, bool WRITE_RAW>
__global__ void rmsnorm_f32_resid_add_and_next_rmsnorm_had_f16_kernel(
    float* __restrict__ x,
    const float* __restrict__ branch,
    const float* __restrict__ w_post,
    const float* __restrict__ w_next,
    half* __restrict__ out_next,
    half* __restrict__ out_had,
    const half* __restrict__ suh0,
    const half* __restrict__ suh1,
    const half* __restrict__ suh2,
    const half* __restrict__ suh3,
    int m,
    int hidden,
    float eps_post,
    float eps_next
) {
    const int row = blockIdx.x;
    const int vec_n = hidden >> 2;
    float4* dst4 = reinterpret_cast<float4*>(x + static_cast<size_t>(row) * hidden);
    const float4* b4 = reinterpret_cast<const float4*>(branch + static_cast<size_t>(row) * hidden);
    const float4* wp4 = reinterpret_cast<const float4*>(w_post);
    const float4* wn4 = reinterpret_cast<const float4*>(w_next);
    half2* out2 = WRITE_RAW ? reinterpret_cast<half2*>(out_next + static_cast<size_t>(row) * hidden) : nullptr;

    float4 b_reg[4];
    float sum_sq_post = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int i = threadIdx.x + k * THREADS;
        if (i < vec_n) {
            const float4 v = b4[i];
            b_reg[k] = v;
            sum_sq_post = fmaf(v.x, v.x, sum_sq_post);
            sum_sq_post = fmaf(v.y, v.y, sum_sq_post);
            sum_sq_post = fmaf(v.z, v.z, sum_sq_post);
            sum_sq_post = fmaf(v.w, v.w, sum_sq_post);
        }
    }
    const float total_post = block_reduce_sum<THREADS>(sum_sq_post);
    const float inv_rms_post = rsqrtf(total_post / static_cast<float>(hidden) + eps_post);
    __syncthreads();

    float4 x_reg[4];
    float sum_sq_next = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int i = threadIdx.x + k * THREADS;
        if (i < vec_n) {
            const float4 b = b_reg[k];
            const float4 wp = wp4[i];
            float4 xd = dst4[i];
            xd.x += b.x * inv_rms_post * wp.x;
            xd.y += b.y * inv_rms_post * wp.y;
            xd.z += b.z * inv_rms_post * wp.z;
            xd.w += b.w * inv_rms_post * wp.w;
            dst4[i] = xd;
            x_reg[k] = xd;
            sum_sq_next = fmaf(xd.x, xd.x, sum_sq_next);
            sum_sq_next = fmaf(xd.y, xd.y, sum_sq_next);
            sum_sq_next = fmaf(xd.z, xd.z, sum_sq_next);
            sum_sq_next = fmaf(xd.w, xd.w, sum_sq_next);
        }
    }
    const float total_next = block_reduce_sum<THREADS>(sum_sq_next);
    const float inv_rms_next = rsqrtf(total_next / static_cast<float>(hidden) + eps_next);
    const int lane = threadIdx.x & 31;

    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int i = threadIdx.x + k * THREADS;
        if (i < vec_n) {
            const float4 xv = x_reg[k];
            const float4 wn = wn4[i];
            const half2 h01 = __floats2half2_rn(xv.x * inv_rms_next * wn.x, xv.y * inv_rms_next * wn.y);
            const half2 h23 = __floats2half2_rn(xv.z * inv_rms_next * wn.z, xv.w * inv_rms_next * wn.w);
            if constexpr (WRITE_RAW) {
                out2[2 * i + 0] = h01;
                out2[2 * i + 1] = h23;
            }
            had128_warp_suh_store(h01, h23, suh0, out_had, row, 0, m, hidden, i, lane);
            if constexpr (NUM_SUH >= 2) {
                had128_warp_suh_store(h01, h23, suh1, out_had, row, 1, m, hidden, i, lane);
            }
            if constexpr (NUM_SUH >= 4) {
                had128_warp_suh_store(h01, h23, suh2, out_had, row, 2, m, hidden, i, lane);
                had128_warp_suh_store(h01, h23, suh3, out_had, row, 3, m, hidden, i, lane);
            }
        }
    }
}

__global__ void mul_sigmoid_f16_kernel(
    const half* __restrict__ attn_out,
    const half* __restrict__ gate,
    half* __restrict__ out,
    int count
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        const float a = __half2float(attn_out[idx]);
        const float g = __half2float(gate[idx]);
        const float s = 1.0f / (1.0f + expf(-g));
        out[idx] = __float2half_rn(a * s);
    }
}

__global__ void mul_sigmoid_f16_vec8_kernel(
    const uint4* __restrict__ attn_out,
    const uint4* __restrict__ gate,
    uint4* __restrict__ out,
    int count_u4
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count_u4) {
        const uint4 au = attn_out[idx];
        const uint4 gu = gate[idx];
        const half2* a2 = reinterpret_cast<const half2*>(&au);
        const half2* g2 = reinterpret_cast<const half2*>(&gu);
        uint4 ou;
        half2* o2 = reinterpret_cast<half2*>(&ou);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 af = __half22float2(a2[k]);
            const float2 gf = __half22float2(g2[k]);
            const float sx = 1.0f / (1.0f + expf(-gf.x));
            const float sy = 1.0f / (1.0f + expf(-gf.y));
            o2[k] = __floats2half2_rn(af.x * sx, af.y * sy);
        }
        out[idx] = ou;
    }
}

__global__ void swiglu_f16_kernel(
    const half* __restrict__ gate,
    const half* __restrict__ up,
    half* __restrict__ out,
    int count
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        const float g = __half2float(gate[idx]);
        const float u = __half2float(up[idx]);
        const float silu = g / (1.0f + expf(-g));
        out[idx] = __float2half_rn(silu * u);
    }
}

__global__ void swiglu_f16_vec8_kernel(
    const uint4* __restrict__ gate,
    const uint4* __restrict__ up,
    uint4* __restrict__ out,
    int count_u4
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count_u4) {
        const uint4 gu = gate[idx];
        const uint4 uu = up[idx];
        const half2* g2 = reinterpret_cast<const half2*>(&gu);
        const half2* u2 = reinterpret_cast<const half2*>(&uu);
        uint4 ou;
        half2* o2 = reinterpret_cast<half2*>(&ou);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 gf = __half22float2(g2[k]);
            const float2 uf = __half22float2(u2[k]);
            const float sx = gf.x / (1.0f + expf(-gf.x));
            const float sy = gf.y / (1.0f + expf(-gf.y));
            o2[k] = __floats2half2_rn(sx * uf.x, sy * uf.y);
        }
        out[idx] = ou;
    }
}

__global__ void swiglu_had_f16_kernel(
    const half2* __restrict__ gate,
    const half2* __restrict__ up,
    const half2* __restrict__ suh,
    half2* __restrict__ out_had,
    int width_h2
) {
    constexpr float kInvSqrt128 = 0.088388347648f;
    const int row = blockIdx.y;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk = blockIdx.x * 4 + wid;
    const int col_h2 = blk * 64 + lane * 2;
    if (col_h2 >= width_h2) return;

    const size_t off = static_cast<size_t>(row) * width_h2 + col_h2;
    const half2 g0 = gate[off + 0];
    const half2 g1 = gate[off + 1];
    const half2 u0 = up[off + 0];
    const half2 u1 = up[off + 1];
    const half2 s0 = suh[col_h2 + 0];
    const half2 s1 = suh[col_h2 + 1];

    const float2 gf0 = __half22float2(g0);
    const float2 gf1 = __half22float2(g1);
    const float2 uf0 = __half22float2(u0);
    const float2 uf1 = __half22float2(u1);
    half2 a0 = __floats2half2_rn(
        (gf0.x / (1.0f + expf(-gf0.x))) * uf0.x,
        (gf0.y / (1.0f + expf(-gf0.y))) * uf0.y);
    half2 a1 = __floats2half2_rn(
        (gf1.x / (1.0f + expf(-gf1.x))) * uf1.x,
        (gf1.y / (1.0f + expf(-gf1.y))) * uf1.y);
    a0 = __hmul2(a0, s0);
    a1 = __hmul2(a1, s1);

    const float v0 = __half2float(__low2half(a0));
    const float v1 = __half2float(__high2half(a0));
    const float v2 = __half2float(__low2half(a1));
    const float v3 = __half2float(__high2half(a1));
    const float x0 = v0 + v1;
    const float d0 = v0 - v1;
    const float x1 = v2 + v3;
    const float d1 = v2 - v3;
    float h0 = x0 + x1;
    float h1 = d0 + d1;
    float h2 = x0 - x1;
    float h3 = d0 - d1;
    #pragma unroll
    for (int i = 1; i < 32; i <<= 1) {
        const float sign = (lane & i) ? -1.0f : 1.0f;
        h0 = fmaf(h0, sign, __shfl_xor_sync(0xffffffffu, h0, i));
        h1 = fmaf(h1, sign, __shfl_xor_sync(0xffffffffu, h1, i));
        h2 = fmaf(h2, sign, __shfl_xor_sync(0xffffffffu, h2, i));
        h3 = fmaf(h3, sign, __shfl_xor_sync(0xffffffffu, h3, i));
    }
    out_had[off + 0] = __floats2half2_rn(h0 * kInvSqrt128, h1 * kInvSqrt128);
    out_had[off + 1] = __floats2half2_rn(h2 * kInvSqrt128, h3 * kInvSqrt128);
}

__device__ __forceinline__ void had128_h2_pair_warp(
    half2& a0,
    half2& a1,
    int lane
) {
    constexpr float kInvSqrt128 = 0.088388347648f;
    const float v0 = __half2float(__low2half(a0));
    const float v1 = __half2float(__high2half(a0));
    const float v2 = __half2float(__low2half(a1));
    const float v3 = __half2float(__high2half(a1));
    const float x0 = v0 + v1;
    const float d0 = v0 - v1;
    const float x1 = v2 + v3;
    const float d1 = v2 - v3;
    float h0 = x0 + x1;
    float h1 = d0 + d1;
    float h2 = x0 - x1;
    float h3 = d0 - d1;
    #pragma unroll
    for (int i = 1; i < 32; i <<= 1) {
        const float sign = (lane & i) ? -1.0f : 1.0f;
        h0 = fmaf(h0, sign, __shfl_xor_sync(0xffffffffu, h0, i));
        h1 = fmaf(h1, sign, __shfl_xor_sync(0xffffffffu, h1, i));
        h2 = fmaf(h2, sign, __shfl_xor_sync(0xffffffffu, h2, i));
        h3 = fmaf(h3, sign, __shfl_xor_sync(0xffffffffu, h3, i));
    }
    a0 = __floats2half2_rn(h0 * kInvSqrt128, h1 * kInvSqrt128);
    a1 = __floats2half2_rn(h2 * kInvSqrt128, h3 * kInvSqrt128);
}

__global__ void swiglu_guad_had_f16_kernel(
    const half2* __restrict__ gate_raw,
    const half2* __restrict__ up_raw,
    const half2* __restrict__ svh_gate,
    const half2* __restrict__ svh_up,
    const half2* __restrict__ suh_down,
    half2* __restrict__ out_had,
    int width_h2
) {
    const int row = blockIdx.y;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk = blockIdx.x * 4 + wid;
    const int col_h2 = blk * 64 + lane * 2;
    if (col_h2 >= width_h2) return;

    const size_t off = static_cast<size_t>(row) * width_h2 + col_h2;
    half2 g0 = gate_raw[off + 0];
    half2 g1 = gate_raw[off + 1];
    half2 u0 = up_raw[off + 0];
    half2 u1 = up_raw[off + 1];
    had128_h2_pair_warp(g0, g1, lane);
    had128_h2_pair_warp(u0, u1, lane);
    g0 = __hmul2(g0, svh_gate[col_h2 + 0]);
    g1 = __hmul2(g1, svh_gate[col_h2 + 1]);
    u0 = __hmul2(u0, svh_up[col_h2 + 0]);
    u1 = __hmul2(u1, svh_up[col_h2 + 1]);

    const float2 gf0 = __half22float2(g0);
    const float2 gf1 = __half22float2(g1);
    const float2 uf0 = __half22float2(u0);
    const float2 uf1 = __half22float2(u1);
    half2 a0 = __floats2half2_rn(
        (gf0.x / (1.0f + expf(-gf0.x))) * uf0.x,
        (gf0.y / (1.0f + expf(-gf0.y))) * uf0.y);
    half2 a1 = __floats2half2_rn(
        (gf1.x / (1.0f + expf(-gf1.x))) * uf1.x,
        (gf1.y / (1.0f + expf(-gf1.y))) * uf1.y);
    a0 = __hmul2(a0, suh_down[col_h2 + 0]);
    a1 = __hmul2(a1, suh_down[col_h2 + 1]);
    had128_h2_pair_warp(a0, a1, lane);
    out_had[off + 0] = a0;
    out_had[off + 1] = a1;
}

template <int THREADS, int K_MAX, bool WRITE_BACK>
__global__ void logits_softcap_topk_small_kernel(
    float* __restrict__ logits,
    int row_stride,
    int vocab_size,
    float output_multiplier,
    float softcap,
    int topk_k,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_vals
) {
    constexpr int WARPS = THREADS / 32;
    __shared__ float s_val[WARPS];
    __shared__ int32_t s_idx[WARPS];
    __shared__ float s_pick_v;
    __shared__ int32_t s_pick_i;

    const int row = blockIdx.x;
    float* row_logits = logits + static_cast<size_t>(row) * row_stride;
    const float pre = output_multiplier / softcap;

    float tv[K_MAX];
    float tr[K_MAX];
    int32_t ti[K_MAX];
    #pragma unroll
    for (int k = 0; k < K_MAX; ++k) {
        tv[k] = -FLT_MAX;
        tr[k] = -FLT_MAX;
        ti[k] = 0x7fffffff;
    }

    auto push_cand = [&](float v, float raw, int32_t i) {
        if (v > tv[K_MAX - 1] || (v == tv[K_MAX - 1] && i < ti[K_MAX - 1])) {
            tv[K_MAX - 1] = v;
            tr[K_MAX - 1] = raw;
            ti[K_MAX - 1] = i;
            #pragma unroll
            for (int p = K_MAX - 1; p > 0; --p) {
                if (tv[p] > tv[p - 1] || (tv[p] == tv[p - 1] && ti[p] < ti[p - 1])) {
                    const float tmp_v = tv[p - 1]; tv[p - 1] = tv[p]; tv[p] = tmp_v;
                    const float tmp_r = tr[p - 1]; tr[p - 1] = tr[p]; tr[p] = tmp_r;
                    const int32_t tmp_i = ti[p - 1]; ti[p - 1] = ti[p]; ti[p] = tmp_i;
                }
            }
        }
    };

    const float sat_raw = (pre > 0.0f) ? (3.5f / pre) : FLT_MAX;
    const float eps_raw = (pre > 0.0f) ? (0.01f / pre) : 0.0f;

    auto push_raw = [&](float raw, int32_t i) {
        if (pre > 0.0f && tr[K_MAX - 1] < sat_raw && raw < tr[K_MAX - 1] - eps_raw) {
            return;
        }
        push_cand(softcap * tanhf(raw * pre), raw, i);
    };

    if constexpr (!WRITE_BACK) {
        if ((vocab_size & 3) == 0 && ((row_stride & 3) == 0)) {
            const int vec_n = vocab_size >> 2;
            const float4* row4 = reinterpret_cast<const float4*>(row_logits);
            for (int i4 = threadIdx.x; i4 < vec_n; i4 += THREADS) {
                const float4 raw = __ldcs(row4 + i4);
                const int base = i4 << 2;
                push_raw(raw.x, base + 0);
                push_raw(raw.y, base + 1);
                push_raw(raw.z, base + 2);
                push_raw(raw.w, base + 3);
            }
        } else {
            for (int i = threadIdx.x; i < vocab_size; i += THREADS) {
                push_raw(row_logits[i], i);
            }
        }
    } else {
        for (int i = threadIdx.x; i < vocab_size; i += THREADS) {
            const float raw = row_logits[i];
            const float v = softcap * tanhf(raw * pre);
            row_logits[i] = v;
            push_cand(v, raw, i);
        }
    }

    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;

    for (int rk = 0; rk < topk_k; ++rk) {
        float bv = tv[0];
        int32_t bi = ti[0];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            s_val[wid] = bv;
            s_idx[wid] = bi;
        }
        __syncthreads();

        if (wid == 0) {
            bv = (lane < WARPS) ? s_val[lane] : -FLT_MAX;
            bi = (lane < WARPS) ? s_idx[lane] : 0x7fffffff;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (lane == 0) {
                s_pick_v = bv;
                s_pick_i = bi;
                out_ids[static_cast<size_t>(row) * topk_k + rk] = bi;
                out_vals[static_cast<size_t>(row) * topk_k + rk] = bv;
            }
        }
        __syncthreads();

        if (ti[0] == s_pick_i && tv[0] == s_pick_v) {
            #pragma unroll
            for (int k = 0; k < K_MAX - 1; ++k) {
                tv[k] = tv[k + 1];
                ti[k] = ti[k + 1];
            }
            tv[K_MAX - 1] = -FLT_MAX;
            ti[K_MAX - 1] = 0x7fffffff;
        }
    }
}

template <int THREADS, int L_LOCAL, bool WRITE_BACK>
__global__ void logits_softcap_topk_large_kernel(
    float* __restrict__ logits,
    int row_stride,
    int vocab_size,
    float output_multiplier,
    float softcap,
    int topk_k,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_vals
) {
    constexpr int WARPS = THREADS / 32;
    constexpr int CAND_CAP = 2048;
    __shared__ float s_val[WARPS];
    __shared__ int32_t s_idx[WARPS];
    __shared__ float s_pick_v;
    __shared__ int32_t s_pick_i;
    __shared__ float s_cand_v[CAND_CAP];
    __shared__ int32_t s_cand_i[CAND_CAP];
    __shared__ int s_cand_cnt;

    const int row = blockIdx.x;
    float* row_logits = logits + static_cast<size_t>(row) * row_stride;
    const float pre = output_multiplier / softcap;
    const float sat_raw = (pre > 0.0f) ? (3.5f / pre) : FLT_MAX;
    const float eps_raw = (pre > 0.0f) ? (0.01f / pre) : 0.0f;

    float tv[L_LOCAL];
    float tr[L_LOCAL];
    int32_t ti[L_LOCAL];
    #pragma unroll
    for (int k = 0; k < L_LOCAL; ++k) {
        tv[k] = -FLT_MAX;
        tr[k] = -FLT_MAX;
        ti[k] = 0x7fffffff;
    }

    auto push_cand = [&](float v, float raw, int32_t i) {
        if (v > tv[L_LOCAL - 1] || (v == tv[L_LOCAL - 1] && i < ti[L_LOCAL - 1])) {
            tv[L_LOCAL - 1] = v;
            tr[L_LOCAL - 1] = raw;
            ti[L_LOCAL - 1] = i;
            #pragma unroll
            for (int p = L_LOCAL - 1; p > 0; --p) {
                if (tv[p] > tv[p - 1] || (tv[p] == tv[p - 1] && ti[p] < ti[p - 1])) {
                    const float tmp_v = tv[p - 1]; tv[p - 1] = tv[p]; tv[p] = tmp_v;
                    const float tmp_r = tr[p - 1]; tr[p - 1] = tr[p]; tr[p] = tmp_r;
                    const int32_t tmp_i = ti[p - 1]; ti[p - 1] = ti[p]; ti[p] = tmp_i;
                }
            }
        }
    };

    auto push_raw = [&](float raw, int32_t i) {
        if (pre > 0.0f && tr[L_LOCAL - 1] < sat_raw && raw < tr[L_LOCAL - 1] - eps_raw) {
            return;
        }
        push_cand(softcap * tanhf(raw * pre), raw, i);
    };

    if constexpr (!WRITE_BACK) {
        if ((vocab_size & 3) == 0 && ((row_stride & 3) == 0)) {
            const int vec_n = vocab_size >> 2;
            const float4* row4 = reinterpret_cast<const float4*>(row_logits);
            for (int i4 = threadIdx.x; i4 < vec_n; i4 += THREADS) {
                const float4 raw = __ldcs(row4 + i4);
                const int base = i4 << 2;
                push_raw(raw.x, base + 0);
                push_raw(raw.y, base + 1);
                push_raw(raw.z, base + 2);
                push_raw(raw.w, base + 3);
            }
        } else {
            for (int i = threadIdx.x; i < vocab_size; i += THREADS) {
                push_raw(row_logits[i], i);
            }
        }
    } else {
        for (int i = threadIdx.x; i < vocab_size; i += THREADS) {
            const float raw = row_logits[i];
            const float v = softcap * tanhf(raw * pre);
            row_logits[i] = v;
            push_cand(v, raw, i);
        }
    }

    const float tail_v = tv[L_LOCAL - 1];
    const int32_t tail_i = ti[L_LOCAL - 1];
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;

    for (int rk = 0; rk < topk_k; ++rk) {
        float bv = tv[0];
        int32_t bi = ti[0];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            s_val[wid] = bv;
            s_idx[wid] = bi;
        }
        __syncthreads();
        if (wid == 0) {
            bv = (lane < WARPS) ? s_val[lane] : -FLT_MAX;
            bi = (lane < WARPS) ? s_idx[lane] : 0x7fffffff;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (lane == 0) {
                s_pick_v = bv;
                s_pick_i = bi;
                out_ids[static_cast<size_t>(row) * topk_k + rk] = bi;
                out_vals[static_cast<size_t>(row) * topk_k + rk] = bv;
            }
        }
        __syncthreads();
        if (ti[0] == s_pick_i && tv[0] == s_pick_v) {
            #pragma unroll
            for (int k = 0; k < L_LOCAL - 1; ++k) {
                tv[k] = tv[k + 1];
                ti[k] = ti[k + 1];
            }
            tv[L_LOCAL - 1] = -FLT_MAX;
            ti[L_LOCAL - 1] = 0x7fffffff;
        }
    }

    const float tau_v = s_pick_v;
    const int32_t tau_i = s_pick_i;
    const int my_ov = (tail_v > tau_v || (tail_v == tau_v && tail_i < tau_i)) ? 1 : 0;
    if (__syncthreads_or(my_ov) == 0) {
        return;
    }

    if (threadIdx.x == 0) s_cand_cnt = 0;
    __syncthreads();

    auto maybe_collect = [&](float v, int32_t id) {
        if (v > tau_v || (v == tau_v && id <= tau_i)) {
            const int pos = atomicAdd(&s_cand_cnt, 1);
            if (pos < CAND_CAP) {
                s_cand_v[pos] = v;
                s_cand_i[pos] = id;
            }
        }
    };

    if constexpr (!WRITE_BACK) {
        const float tau_raw_cut = (pre > 0.0f && fabsf(tau_v) < softcap * 0.999f)
            ? (atanhf(tau_v / softcap) / pre - eps_raw)
            : -FLT_MAX;
        if ((vocab_size & 3) == 0 && ((row_stride & 3) == 0)) {
            const int vec_n = vocab_size >> 2;
            const float4* row4 = reinterpret_cast<const float4*>(row_logits);
            for (int i4 = threadIdx.x; i4 < vec_n; i4 += THREADS) {
                const float4 raw = __ldcs(row4 + i4);
                const int base = i4 << 2;
                if (raw.x >= tau_raw_cut) maybe_collect(softcap * tanhf(raw.x * pre), base + 0);
                if (raw.y >= tau_raw_cut) maybe_collect(softcap * tanhf(raw.y * pre), base + 1);
                if (raw.z >= tau_raw_cut) maybe_collect(softcap * tanhf(raw.z * pre), base + 2);
                if (raw.w >= tau_raw_cut) maybe_collect(softcap * tanhf(raw.w * pre), base + 3);
            }
        } else {
            for (int i = threadIdx.x; i < vocab_size; i += THREADS) {
                const float raw = row_logits[i];
                if (raw >= tau_raw_cut) maybe_collect(softcap * tanhf(raw * pre), i);
            }
        }
    } else {
        for (int i = threadIdx.x; i < vocab_size; i += THREADS) {
            maybe_collect(row_logits[i], i);
        }
    }
    __syncthreads();

    const int cand_n = s_cand_cnt;
    if (cand_n <= CAND_CAP) {
        for (int rk = 0; rk < topk_k; ++rk) {
            float bv = -FLT_MAX;
            int32_t bi = 0x7fffffff;
            for (int p = threadIdx.x; p < cand_n; p += THREADS) {
                const float v = s_cand_v[p];
                const int32_t id = s_cand_i[p];
                if (v > bv || (v == bv && id < bi)) {
                    bv = v;
                    bi = id;
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (lane == 0) {
                s_val[wid] = bv;
                s_idx[wid] = bi;
            }
            __syncthreads();
            if (wid == 0) {
                bv = (lane < WARPS) ? s_val[lane] : -FLT_MAX;
                bi = (lane < WARPS) ? s_idx[lane] : 0x7fffffff;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                    const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
                    if (ov > bv || (ov == bv && oi < bi)) {
                        bv = ov;
                        bi = oi;
                    }
                }
                if (lane == 0) {
                    s_pick_v = bv;
                    s_pick_i = bi;
                    out_ids[static_cast<size_t>(row) * topk_k + rk] = bi;
                    out_vals[static_cast<size_t>(row) * topk_k + rk] = bv;
                }
            }
            __syncthreads();
            for (int p = threadIdx.x; p < cand_n; p += THREADS) {
                if (s_cand_i[p] == s_pick_i && s_cand_v[p] == s_pick_v) {
                    s_cand_v[p] = -FLT_MAX;
                    s_cand_i[p] = 0x7fffffff;
                }
            }
            __syncthreads();
        }
        return;
    }

    float prev_v = FLT_MAX;
    int32_t prev_i = -1;
    for (int rk = 0; rk < topk_k; ++rk) {
        float bv = -FLT_MAX;
        int32_t bi = 0x7fffffff;
        for (int i = threadIdx.x; i < vocab_size; i += THREADS) {
            const float v = WRITE_BACK ? row_logits[i] : (softcap * tanhf(row_logits[i] * pre));
            const bool below_prev = (rk == 0) || (v < prev_v) || (v == prev_v && i > prev_i);
            if (below_prev && (v > bv || (v == bv && i < bi))) {
                bv = v;
                bi = i;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            s_val[wid] = bv;
            s_idx[wid] = bi;
        }
        __syncthreads();
        if (wid == 0) {
            bv = (lane < WARPS) ? s_val[lane] : -FLT_MAX;
            bi = (lane < WARPS) ? s_idx[lane] : 0x7fffffff;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (lane == 0) {
                s_pick_v = bv;
                s_pick_i = bi;
                out_ids[static_cast<size_t>(row) * topk_k + rk] = bi;
                out_vals[static_cast<size_t>(row) * topk_k + rk] = bv;
            }
        }
        __syncthreads();
        prev_v = s_pick_v;
        prev_i = s_pick_i;
    }
}

template <int THREADS, int K_MAX>
__global__ void logits_softcap_topk_small_split_kernel(
    const float* __restrict__ logits,
    int row_stride,
    int vocab_size,
    float output_multiplier,
    float softcap,
    int topk_k,
    int num_splits,
    int32_t* __restrict__ part_ids,
    float* __restrict__ part_vals
) {
    constexpr int WARPS = THREADS / 32;
    __shared__ float s_val[WARPS];
    __shared__ int32_t s_idx[WARPS];
    __shared__ float s_pick_v;
    __shared__ int32_t s_pick_i;

    const int split_id = blockIdx.x;
    const int row = blockIdx.y;
    const float* row_logits = logits + static_cast<size_t>(row) * row_stride;
    const float pre = output_multiplier / softcap;
    const int chunk = (((vocab_size + num_splits - 1) / num_splits) + 3) & ~3;
    const int col0 = split_id * chunk;
    const int col1 = min(vocab_size, col0 + chunk);

    float tv[K_MAX];
    float tr[K_MAX];
    int32_t ti[K_MAX];
    #pragma unroll
    for (int k = 0; k < K_MAX; ++k) {
        tv[k] = -FLT_MAX;
        tr[k] = -FLT_MAX;
        ti[k] = 0x7fffffff;
    }

    auto push_cand = [&](float v, float raw, int32_t i) {
        if (v > tv[K_MAX - 1] || (v == tv[K_MAX - 1] && i < ti[K_MAX - 1])) {
            tv[K_MAX - 1] = v;
            tr[K_MAX - 1] = raw;
            ti[K_MAX - 1] = i;
            #pragma unroll
            for (int p = K_MAX - 1; p > 0; --p) {
                if (tv[p] > tv[p - 1] || (tv[p] == tv[p - 1] && ti[p] < ti[p - 1])) {
                    const float tmp_v = tv[p - 1]; tv[p - 1] = tv[p]; tv[p] = tmp_v;
                    const float tmp_r = tr[p - 1]; tr[p - 1] = tr[p]; tr[p] = tmp_r;
                    const int32_t tmp_i = ti[p - 1]; ti[p - 1] = ti[p]; ti[p] = tmp_i;
                }
            }
        }
    };

    const float sat_raw = (pre > 0.0f) ? (3.5f / pre) : FLT_MAX;
    const float eps_raw = (pre > 0.0f) ? (0.01f / pre) : 0.0f;

    auto push_raw = [&](float raw, int32_t i) {
        if (pre > 0.0f && tr[K_MAX - 1] < sat_raw && raw < tr[K_MAX - 1] - eps_raw) {
            return;
        }
        push_cand(softcap * tanhf(raw * pre), raw, i);
    };

    if (col0 < col1) {
        if (((vocab_size & 3) == 0) && ((row_stride & 3) == 0)) {
            const int v0 = col0 >> 2;
            const int v1 = col1 >> 2;
            const float4* row4 = reinterpret_cast<const float4*>(row_logits);
            for (int i4 = v0 + threadIdx.x; i4 < v1; i4 += THREADS) {
                const float4 raw = __ldcs(row4 + i4);
                const int base = i4 << 2;
                push_raw(raw.x, base + 0);
                push_raw(raw.y, base + 1);
                push_raw(raw.z, base + 2);
                push_raw(raw.w, base + 3);
            }
        } else {
            for (int i = col0 + threadIdx.x; i < col1; i += THREADS) {
                push_raw(row_logits[i], i);
            }
        }
    }

    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const size_t out_base = (static_cast<size_t>(row) * num_splits + split_id) * topk_k;

    for (int rk = 0; rk < topk_k; ++rk) {
        float bv = tv[0];
        int32_t bi = ti[0];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            s_val[wid] = bv;
            s_idx[wid] = bi;
        }
        __syncthreads();

        if (wid == 0) {
            bv = (lane < WARPS) ? s_val[lane] : -FLT_MAX;
            bi = (lane < WARPS) ? s_idx[lane] : 0x7fffffff;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (lane == 0) {
                s_pick_v = bv;
                s_pick_i = bi;
                part_ids[out_base + rk] = bi;
                part_vals[out_base + rk] = bv;
            }
        }
        __syncthreads();

        if (ti[0] == s_pick_i && tv[0] == s_pick_v) {
            #pragma unroll
            for (int k = 0; k < K_MAX - 1; ++k) {
                tv[k] = tv[k + 1];
                ti[k] = ti[k + 1];
            }
            tv[K_MAX - 1] = -FLT_MAX;
            ti[K_MAX - 1] = 0x7fffffff;
        }
    }
}

template <int THREADS, int L_LOCAL>
__global__ void logits_softcap_topk_large_split_kernel(
    const float* __restrict__ logits,
    int row_stride,
    int vocab_size,
    float output_multiplier,
    float softcap,
    int topk_k,
    int num_splits,
    int32_t* __restrict__ part_ids,
    float* __restrict__ part_vals
) {
    constexpr int WARPS = THREADS / 32;
    constexpr int CAND_CAP = 2048;
    __shared__ float s_val[WARPS];
    __shared__ int32_t s_idx[WARPS];
    __shared__ float s_pick_v;
    __shared__ int32_t s_pick_i;
    __shared__ float s_cand_v[CAND_CAP];
    __shared__ int32_t s_cand_i[CAND_CAP];
    __shared__ int s_cand_cnt;

    const int split_id = blockIdx.x;
    const int row = blockIdx.y;
    const float* row_logits = logits + static_cast<size_t>(row) * row_stride;
    const float pre = output_multiplier / softcap;
    const float sat_raw = (pre > 0.0f) ? (3.5f / pre) : FLT_MAX;
    const float eps_raw = (pre > 0.0f) ? (0.01f / pre) : 0.0f;
    const int chunk = (((vocab_size + num_splits - 1) / num_splits) + 3) & ~3;
    const int col0 = split_id * chunk;
    const int col1 = min(vocab_size, col0 + chunk);

    float tv[L_LOCAL];
    float tr[L_LOCAL];
    int32_t ti[L_LOCAL];
    #pragma unroll
    for (int k = 0; k < L_LOCAL; ++k) {
        tv[k] = -FLT_MAX;
        tr[k] = -FLT_MAX;
        ti[k] = 0x7fffffff;
    }

    auto push_cand = [&](float v, float raw, int32_t i) {
        if (v > tv[L_LOCAL - 1] || (v == tv[L_LOCAL - 1] && i < ti[L_LOCAL - 1])) {
            tv[L_LOCAL - 1] = v;
            tr[L_LOCAL - 1] = raw;
            ti[L_LOCAL - 1] = i;
            #pragma unroll
            for (int p = L_LOCAL - 1; p > 0; --p) {
                if (tv[p] > tv[p - 1] || (tv[p] == tv[p - 1] && ti[p] < ti[p - 1])) {
                    const float tmp_v = tv[p - 1]; tv[p - 1] = tv[p]; tv[p] = tmp_v;
                    const float tmp_r = tr[p - 1]; tr[p - 1] = tr[p]; tr[p] = tmp_r;
                    const int32_t tmp_i = ti[p - 1]; ti[p - 1] = ti[p]; ti[p] = tmp_i;
                }
            }
        }
    };

    auto push_raw = [&](float raw, int32_t i) {
        if (pre > 0.0f && tr[L_LOCAL - 1] < sat_raw && raw < tr[L_LOCAL - 1] - eps_raw) {
            return;
        }
        push_cand(softcap * tanhf(raw * pre), raw, i);
    };

    if (col0 < col1) {
        if (((vocab_size & 3) == 0) && ((row_stride & 3) == 0)) {
            const int v0 = col0 >> 2;
            const int v1 = col1 >> 2;
            const float4* row4 = reinterpret_cast<const float4*>(row_logits);
            for (int i4 = v0 + threadIdx.x; i4 < v1; i4 += THREADS) {
                const float4 raw = __ldcs(row4 + i4);
                const int base = i4 << 2;
                push_raw(raw.x, base + 0);
                push_raw(raw.y, base + 1);
                push_raw(raw.z, base + 2);
                push_raw(raw.w, base + 3);
            }
        } else {
            for (int i = col0 + threadIdx.x; i < col1; i += THREADS) {
                push_raw(row_logits[i], i);
            }
        }
    }

    const float tail_v = tv[L_LOCAL - 1];
    const int32_t tail_i = ti[L_LOCAL - 1];
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const size_t out_base = (static_cast<size_t>(row) * num_splits + split_id) * topk_k;

    for (int rk = 0; rk < topk_k; ++rk) {
        float bv = tv[0];
        int32_t bi = ti[0];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            s_val[wid] = bv;
            s_idx[wid] = bi;
        }
        __syncthreads();
        if (wid == 0) {
            bv = (lane < WARPS) ? s_val[lane] : -FLT_MAX;
            bi = (lane < WARPS) ? s_idx[lane] : 0x7fffffff;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (lane == 0) {
                s_pick_v = bv;
                s_pick_i = bi;
                part_ids[out_base + rk] = bi;
                part_vals[out_base + rk] = bv;
            }
        }
        __syncthreads();
        if (ti[0] == s_pick_i && tv[0] == s_pick_v) {
            #pragma unroll
            for (int k = 0; k < L_LOCAL - 1; ++k) {
                tv[k] = tv[k + 1];
                ti[k] = ti[k + 1];
            }
            tv[L_LOCAL - 1] = -FLT_MAX;
            ti[L_LOCAL - 1] = 0x7fffffff;
        }
    }

    const float tau_v = s_pick_v;
    const int32_t tau_i = s_pick_i;
    const int my_ov = (tail_v > tau_v || (tail_v == tau_v && tail_i < tau_i)) ? 1 : 0;
    if (__syncthreads_or(my_ov) == 0) {
        return;
    }

    if (threadIdx.x == 0) s_cand_cnt = 0;
    __syncthreads();

    auto maybe_collect = [&](float v, int32_t id) {
        if (v > tau_v || (v == tau_v && id <= tau_i)) {
            const int pos = atomicAdd(&s_cand_cnt, 1);
            if (pos < CAND_CAP) {
                s_cand_v[pos] = v;
                s_cand_i[pos] = id;
            }
        }
    };

    const float tau_raw_cut = (pre > 0.0f && fabsf(tau_v) < softcap * 0.999f)
        ? (atanhf(tau_v / softcap) / pre - eps_raw)
        : -FLT_MAX;
    if (col0 < col1) {
        if (((vocab_size & 3) == 0) && ((row_stride & 3) == 0)) {
            const int v0 = col0 >> 2;
            const int v1 = col1 >> 2;
            const float4* row4 = reinterpret_cast<const float4*>(row_logits);
            for (int i4 = v0 + threadIdx.x; i4 < v1; i4 += THREADS) {
                const float4 raw = __ldcs(row4 + i4);
                const int base = i4 << 2;
                if (raw.x >= tau_raw_cut) maybe_collect(softcap * tanhf(raw.x * pre), base + 0);
                if (raw.y >= tau_raw_cut) maybe_collect(softcap * tanhf(raw.y * pre), base + 1);
                if (raw.z >= tau_raw_cut) maybe_collect(softcap * tanhf(raw.z * pre), base + 2);
                if (raw.w >= tau_raw_cut) maybe_collect(softcap * tanhf(raw.w * pre), base + 3);
            }
        } else {
            for (int i = col0 + threadIdx.x; i < col1; i += THREADS) {
                const float raw = row_logits[i];
                if (raw >= tau_raw_cut) maybe_collect(softcap * tanhf(raw * pre), i);
            }
        }
    }
    __syncthreads();

    const int cand_n = s_cand_cnt;
    if (cand_n <= CAND_CAP) {
        for (int rk = 0; rk < topk_k; ++rk) {
            float bv = -FLT_MAX;
            int32_t bi = 0x7fffffff;
            for (int p = threadIdx.x; p < cand_n; p += THREADS) {
                const float v = s_cand_v[p];
                const int32_t id = s_cand_i[p];
                if (v > bv || (v == bv && id < bi)) {
                    bv = v;
                    bi = id;
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (lane == 0) {
                s_val[wid] = bv;
                s_idx[wid] = bi;
            }
            __syncthreads();
            if (wid == 0) {
                bv = (lane < WARPS) ? s_val[lane] : -FLT_MAX;
                bi = (lane < WARPS) ? s_idx[lane] : 0x7fffffff;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                    const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
                    if (ov > bv || (ov == bv && oi < bi)) {
                        bv = ov;
                        bi = oi;
                    }
                }
                if (lane == 0) {
                    s_pick_v = bv;
                    s_pick_i = bi;
                    part_ids[out_base + rk] = bi;
                    part_vals[out_base + rk] = bv;
                }
            }
            __syncthreads();
            for (int p = threadIdx.x; p < cand_n; p += THREADS) {
                if (s_cand_i[p] == s_pick_i && s_cand_v[p] == s_pick_v) {
                    s_cand_v[p] = -FLT_MAX;
                    s_cand_i[p] = 0x7fffffff;
                }
            }
            __syncthreads();
        }
        return;
    }

    float prev_v = FLT_MAX;
    int32_t prev_i = -1;
    for (int rk = 0; rk < topk_k; ++rk) {
        float bv = -FLT_MAX;
        int32_t bi = 0x7fffffff;
        for (int i = col0 + threadIdx.x; i < col1; i += THREADS) {
            const float v = softcap * tanhf(row_logits[i] * pre);
            const bool below_prev = (rk == 0) || (v < prev_v) || (v == prev_v && i > prev_i);
            if (below_prev && (v > bv || (v == bv && i < bi))) {
                bv = v;
                bi = i;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            s_val[wid] = bv;
            s_idx[wid] = bi;
        }
        __syncthreads();
        if (wid == 0) {
            bv = (lane < WARPS) ? s_val[lane] : -FLT_MAX;
            bi = (lane < WARPS) ? s_idx[lane] : 0x7fffffff;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (lane == 0) {
                s_pick_v = bv;
                s_pick_i = bi;
                part_ids[out_base + rk] = bi;
                part_vals[out_base + rk] = bv;
            }
        }
        __syncthreads();
        prev_v = s_pick_v;
        prev_i = s_pick_i;
    }
}

template <int SHFL_START>
__global__ void logits_topk_merge_kernel(
    const int32_t* __restrict__ part_ids,
    const float* __restrict__ part_vals,
    int topk_k,
    int num_splits,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_vals
) {
    const int row = blockIdx.x;
    const int lane = threadIdx.x;
    const size_t row_part_base = static_cast<size_t>(row) * num_splits * topk_k;

    int cur = 0;
    float cur_v = -FLT_MAX;
    int32_t cur_i = 0x7fffffff;
    if (lane < num_splits) {
        const size_t idx = row_part_base + static_cast<size_t>(lane) * topk_k;
        cur_v = part_vals[idx];
        cur_i = part_ids[idx];
    }

    for (int rk = 0; rk < topk_k; ++rk) {
        float bv = cur_v;
        int32_t bi = cur_i;
        int bs = lane;
        #pragma unroll
        for (int off = SHFL_START; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            const int os = __shfl_xor_sync(0xffffffffu, bs, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
                bs = os;
            }
        }
        if (lane == 0) {
            out_ids[static_cast<size_t>(row) * topk_k + rk] = bi;
            out_vals[static_cast<size_t>(row) * topk_k + rk] = bv;
        }
        if (lane == bs && lane < num_splits) {
            ++cur;
            if (cur < topk_k) {
                const size_t idx = row_part_base + static_cast<size_t>(lane) * topk_k + cur;
                cur_v = part_vals[idx];
                cur_i = part_ids[idx];
            } else {
                cur_v = -FLT_MAX;
                cur_i = 0x7fffffff;
            }
        }
    }
}

}

void init_kernel_attrs() {
    static std::once_flag once;
    std::call_once(once, []() {
        auto set_max_sh = [](const void* fn) {
            CUDA_CHECK(cudaFuncSetAttribute(
                fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
        };
        set_max_sh(reinterpret_cast<const void*>(embed_bf16_to_f32_rmsnorm_kernel<512>));
        set_max_sh(reinterpret_cast<const void*>(rmsnorm_f32_to_f16_kernel<512>));
        set_max_sh(reinterpret_cast<const void*>(rmsnorm_f32_resid_add_kernel<512>));
        set_max_sh(reinterpret_cast<const void*>(rmsnorm_f32_resid_add_and_next_rmsnorm_f16_kernel<512>));
        set_max_sh(reinterpret_cast<const void*>(rmsnorm_f32_to_f16_had_kernel<512, 1, false>));
        set_max_sh(reinterpret_cast<const void*>(rmsnorm_f32_to_f16_had_kernel<512, 4, true>));
        set_max_sh(reinterpret_cast<const void*>(rmsnorm_f32_resid_add_and_next_rmsnorm_had_f16_kernel<512, 1, false>));
        set_max_sh(reinterpret_cast<const void*>(rmsnorm_f32_resid_add_and_next_rmsnorm_had_f16_kernel<512, 2, false>));
        set_max_sh(reinterpret_cast<const void*>(rmsnorm_f32_resid_add_and_next_rmsnorm_had_f16_kernel<512, 4, true>));
        set_max_sh(reinterpret_cast<const void*>(mul_sigmoid_f16_kernel));
        set_max_sh(reinterpret_cast<const void*>(mul_sigmoid_f16_vec8_kernel));
        set_max_sh(reinterpret_cast<const void*>(swiglu_f16_kernel));
        set_max_sh(reinterpret_cast<const void*>(swiglu_f16_vec8_kernel));
        set_max_sh(reinterpret_cast<const void*>(swiglu_had_f16_kernel));
        set_max_sh(reinterpret_cast<const void*>(swiglu_guad_had_f16_kernel));
        set_max_sh(reinterpret_cast<const void*>(logits_softcap_topk_small_kernel<512, 8, false>));
        set_max_sh(reinterpret_cast<const void*>(logits_softcap_topk_small_kernel<1024, 8, false>));
        set_max_sh(reinterpret_cast<const void*>(logits_softcap_topk_small_kernel<512, 8, true>));
        set_max_sh(reinterpret_cast<const void*>(logits_softcap_topk_large_kernel<1024, 8, false>));
        set_max_sh(reinterpret_cast<const void*>(logits_softcap_topk_large_kernel<512, 8, true>));
        set_max_sh(reinterpret_cast<const void*>(logits_softcap_topk_small_split_kernel<512, 8>));
        set_max_sh(reinterpret_cast<const void*>(logits_softcap_topk_large_split_kernel<512, 8>));
        set_max_sh(reinterpret_cast<const void*>(logits_topk_merge_kernel<4>));
        set_max_sh(reinterpret_cast<const void*>(logits_topk_merge_kernel<8>));
    });
}

void embed_bf16_to_f32_rmsnorm(
    const __nv_bfloat16* emb_bf16,
    float* out_f32,
    int m,
    int hidden,
    float eps,
    cudaStream_t stream
) {
    embed_bf16_to_f32_rmsnorm_kernel<512><<<m, 512, 0, stream>>>(emb_bf16, out_f32, hidden, eps);
    CUDA_CHECK(cudaPeekAtLastError());
}

void rmsnorm_f32_to_f16(
    const float* x_f32,
    const float* w_eff_f32,
    half* out_f16,
    int m,
    int hidden,
    float eps,
    cudaStream_t stream
) {
    rmsnorm_f32_to_f16_kernel<512><<<m, 512, 0, stream>>>(x_f32, w_eff_f32, out_f16, hidden, eps);
    CUDA_CHECK(cudaPeekAtLastError());
}

void rmsnorm_f32_to_f16_had(
    const float* x_f32,
    const float* w_eff_f32,
    half* out_f16,
    half* out_had_f16,
    const half* suh0,
    const half* suh1,
    const half* suh2,
    const half* suh3,
    int num_suh,
    int m,
    int hidden,
    float eps,
    cudaStream_t stream
) {
    if ((hidden & 127) != 0 || (hidden >> 2) > 4 * 512) {
        throw std::runtime_error("rmsnorm_f32_to_f16_had: unsupported hidden size");
    }
    if (num_suh == 1 && !out_f16) {
        rmsnorm_f32_to_f16_had_kernel<512, 1, false><<<m, 512, 0, stream>>>(
            x_f32, w_eff_f32, nullptr, out_had_f16, suh0, nullptr, nullptr, nullptr, m, hidden, eps);
    } else if (num_suh == 4 && out_f16) {
        rmsnorm_f32_to_f16_had_kernel<512, 4, true><<<m, 512, 0, stream>>>(
            x_f32, w_eff_f32, out_f16, out_had_f16, suh0, suh1, suh2, suh3, m, hidden, eps);
    } else {
        throw std::runtime_error("rmsnorm_f32_to_f16_had: unsupported (num_suh, out_f16) combination");
    }
    CUDA_CHECK(cudaPeekAtLastError());
}

void rmsnorm_f32_resid_add(
    float* x_f32,
    const float* branch_f32,
    const float* w_eff_f32,
    int m,
    int hidden,
    float eps,
    cudaStream_t stream
) {
    rmsnorm_f32_resid_add_kernel<512><<<m, 512, 0, stream>>>(x_f32, branch_f32, w_eff_f32, hidden, eps);
    CUDA_CHECK(cudaPeekAtLastError());
}

void rmsnorm_f32_resid_add_and_next_rmsnorm_f16(
    float* x_f32,
    const float* branch_f32,
    const float* w_post_f32,
    const float* w_next_f32,
    half* out_next_f16,
    int m,
    int hidden,
    float eps_post,
    float eps_next,
    cudaStream_t stream
) {
    if ((hidden & 3) == 0 && (hidden >> 2) <= 4 * 512) {
        rmsnorm_f32_resid_add_and_next_rmsnorm_f16_kernel<512><<<m, 512, 0, stream>>>(
            x_f32, branch_f32, w_post_f32, w_next_f32, out_next_f16, hidden, eps_post, eps_next);
        CUDA_CHECK(cudaPeekAtLastError());
        return;
    }
    rmsnorm_f32_resid_add(x_f32, branch_f32, w_post_f32, m, hidden, eps_post, stream);
    rmsnorm_f32_to_f16(x_f32, w_next_f32, out_next_f16, m, hidden, eps_next, stream);
}

void rmsnorm_f32_resid_add_and_next_rmsnorm_had_f16(
    float* x_f32,
    const float* branch_f32,
    const float* w_post_f32,
    const float* w_next_f32,
    half* out_next_f16,
    half* out_had_f16,
    const half* suh0,
    const half* suh1,
    const half* suh2,
    const half* suh3,
    int num_suh,
    int m,
    int hidden,
    float eps_post,
    float eps_next,
    cudaStream_t stream
) {
    if ((hidden & 127) != 0 || (hidden >> 2) > 4 * 512) {
        throw std::runtime_error("rmsnorm_f32_resid_add_and_next_rmsnorm_had_f16: unsupported hidden size");
    }
    if (num_suh == 1 && !out_next_f16) {
        rmsnorm_f32_resid_add_and_next_rmsnorm_had_f16_kernel<512, 1, false><<<m, 512, 0, stream>>>(
            x_f32, branch_f32, w_post_f32, w_next_f32, nullptr, out_had_f16,
            suh0, nullptr, nullptr, nullptr, m, hidden, eps_post, eps_next);
    } else if (num_suh == 2 && !out_next_f16) {
        rmsnorm_f32_resid_add_and_next_rmsnorm_had_f16_kernel<512, 2, false><<<m, 512, 0, stream>>>(
            x_f32, branch_f32, w_post_f32, w_next_f32, nullptr, out_had_f16,
            suh0, suh1, nullptr, nullptr, m, hidden, eps_post, eps_next);
    } else if (num_suh == 4 && out_next_f16) {
        rmsnorm_f32_resid_add_and_next_rmsnorm_had_f16_kernel<512, 4, true><<<m, 512, 0, stream>>>(
            x_f32, branch_f32, w_post_f32, w_next_f32, out_next_f16, out_had_f16,
            suh0, suh1, suh2, suh3, m, hidden, eps_post, eps_next);
    } else {
        throw std::runtime_error("rmsnorm_f32_resid_add_and_next_rmsnorm_had_f16: unsupported (num_suh, out_next_f16)");
    }
    CUDA_CHECK(cudaPeekAtLastError());
}

void mul_sigmoid_f16(
    const half* attn_out_f16,
    const half* gate_f16,
    half* out_f16,
    int count,
    cudaStream_t stream
) {
    if ((count & 7) == 0) {
        const int count_u4 = count >> 3;
        const int threads = 256;
        const int blocks = (count_u4 + threads - 1) / threads;
        mul_sigmoid_f16_vec8_kernel<<<blocks, threads, 0, stream>>>(
            reinterpret_cast<const uint4*>(attn_out_f16),
            reinterpret_cast<const uint4*>(gate_f16),
            reinterpret_cast<uint4*>(out_f16),
            count_u4);
    } else {
        const int threads = 256;
        const int blocks = (count + threads - 1) / threads;
        mul_sigmoid_f16_kernel<<<blocks, threads, 0, stream>>>(attn_out_f16, gate_f16, out_f16, count);
    }
    CUDA_CHECK(cudaPeekAtLastError());
}

void swiglu_f16(
    const half* gate_f16,
    const half* up_f16,
    half* out_f16,
    int count,
    cudaStream_t stream
) {
    if ((count & 7) == 0) {
        const int count_u4 = count >> 3;
        const int threads = 256;
        const int blocks = (count_u4 + threads - 1) / threads;
        swiglu_f16_vec8_kernel<<<blocks, threads, 0, stream>>>(
            reinterpret_cast<const uint4*>(gate_f16),
            reinterpret_cast<const uint4*>(up_f16),
            reinterpret_cast<uint4*>(out_f16),
            count_u4);
    } else {
        const int threads = 256;
        const int blocks = (count + threads - 1) / threads;
        swiglu_f16_kernel<<<blocks, threads, 0, stream>>>(gate_f16, up_f16, out_f16, count);
    }
    CUDA_CHECK(cudaPeekAtLastError());
}

void swiglu_had_f16(
    const half* gate_f16,
    const half* up_f16,
    const half* suh_f16,
    half* out_had_f16,
    int m,
    int width,
    cudaStream_t stream
) {
    if (m <= 0 || width <= 0) return;
    if ((width & 127) != 0) {
        throw std::runtime_error("swiglu_had_f16 requires width multiple of 128");
    }
    const int blocks_n = width >> 7;
    const dim3 grid((blocks_n + 3) / 4, m);
    swiglu_had_f16_kernel<<<grid, 128, 0, stream>>>(
        reinterpret_cast<const half2*>(gate_f16),
        reinterpret_cast<const half2*>(up_f16),
        reinterpret_cast<const half2*>(suh_f16),
        reinterpret_cast<half2*>(out_had_f16),
        width >> 1);
    CUDA_CHECK(cudaPeekAtLastError());
}

void swiglu_guad_had_f16(
    const half* gate_raw_f16,
    const half* up_raw_f16,
    const half* svh_gate_f16,
    const half* svh_up_f16,
    const half* suh_down_f16,
    half* out_had_f16,
    int m,
    int width,
    cudaStream_t stream
) {
    if (m <= 0 || width <= 0) return;
    if ((width & 127) != 0) {
        throw std::runtime_error("swiglu_guad_had_f16 requires width multiple of 128");
    }
    const int blocks_n = width >> 7;
    const dim3 grid((blocks_n + 3) / 4, m);
    swiglu_guad_had_f16_kernel<<<grid, 128, 0, stream>>>(
        reinterpret_cast<const half2*>(gate_raw_f16),
        reinterpret_cast<const half2*>(up_raw_f16),
        reinterpret_cast<const half2*>(svh_gate_f16),
        reinterpret_cast<const half2*>(svh_up_f16),
        reinterpret_cast<const half2*>(suh_down_f16),
        reinterpret_cast<half2*>(out_had_f16),
        width >> 1);
    CUDA_CHECK(cudaPeekAtLastError());
}

void logits_softcap_topk(
    float* logits_f32,
    int m_rows,
    int row_stride,
    int vocab_size,
    float output_multiplier,
    float softcap,
    int topk_k,
    bool write_back_logits,
    int32_t* d_topk_ids,
    float* d_topk_vals,
    cudaStream_t stream,
    void* scratch_buf,
    size_t scratch_bytes
) {
    if (m_rows <= 0) return;
    if (topk_k <= 0 || topk_k > kMaxTopK) {
        throw std::runtime_error("logits_softcap_topk: topk_k must be in 1..64");
    }
    if (!write_back_logits && scratch_buf != nullptr && vocab_size >= 4096) {
        const int num_splits = (m_rows == 1) ? 16 : 8;
        const size_t part_elems = static_cast<size_t>(m_rows) * num_splits * topk_k;
        const size_t ids_bytes = (part_elems * sizeof(int32_t) + 255u) & ~size_t(255);
        const size_t vals_bytes = part_elems * sizeof(float);
        if (ids_bytes + vals_bytes <= scratch_bytes) {
            int32_t* part_ids = static_cast<int32_t*>(scratch_buf);
            float* part_vals = reinterpret_cast<float*>(static_cast<uint8_t*>(scratch_buf) + ids_bytes);
            const dim3 grid(num_splits, m_rows);
            if (topk_k <= 8) {
                logits_softcap_topk_small_split_kernel<512, 8><<<grid, 512, 0, stream>>>(
                    logits_f32, row_stride, vocab_size, output_multiplier, softcap,
                    topk_k, num_splits, part_ids, part_vals);
            } else {
                logits_softcap_topk_large_split_kernel<512, 8><<<grid, 512, 0, stream>>>(
                    logits_f32, row_stride, vocab_size, output_multiplier, softcap,
                    topk_k, num_splits, part_ids, part_vals);
            }
            if (num_splits <= 8) {
                logits_topk_merge_kernel<4><<<m_rows, 32, 0, stream>>>(
                    part_ids, part_vals, topk_k, num_splits, d_topk_ids, d_topk_vals);
            } else {
                logits_topk_merge_kernel<8><<<m_rows, 32, 0, stream>>>(
                    part_ids, part_vals, topk_k, num_splits, d_topk_ids, d_topk_vals);
            }
            CUDA_CHECK(cudaPeekAtLastError());
            return;
        }
    }
    if (topk_k <= 8) {
        if (write_back_logits) {
            logits_softcap_topk_small_kernel<512, 8, true><<<m_rows, 512, 0, stream>>>(
                logits_f32, row_stride, vocab_size, output_multiplier, softcap,
                topk_k, d_topk_ids, d_topk_vals);
        } else {
            logits_softcap_topk_small_kernel<1024, 8, false><<<m_rows, 1024, 0, stream>>>(
                logits_f32, row_stride, vocab_size, output_multiplier, softcap,
                topk_k, d_topk_ids, d_topk_vals);
        }
    } else {
        if (write_back_logits) {
            logits_softcap_topk_large_kernel<512, 8, true><<<m_rows, 512, 0, stream>>>(
                logits_f32, row_stride, vocab_size, output_multiplier, softcap,
                topk_k, d_topk_ids, d_topk_vals);
        } else {
            logits_softcap_topk_large_kernel<1024, 8, false><<<m_rows, 1024, 0, stream>>>(
                logits_f32, row_stride, vocab_size, output_multiplier, softcap,
                topk_k, d_topk_ids, d_topk_vals);
        }
    }
    CUDA_CHECK(cudaPeekAtLastError());
}

}
