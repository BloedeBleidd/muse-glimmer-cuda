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
    int32_t ti[K_MAX];
    #pragma unroll
    for (int k = 0; k < K_MAX; ++k) {
        tv[k] = -FLT_MAX;
        ti[k] = 0x7fffffff;
    }

    for (int i = threadIdx.x; i < vocab_size; i += THREADS) {
        const float v = softcap * tanhf(row_logits[i] * pre);
        if constexpr (WRITE_BACK) {
            row_logits[i] = v;
        }
        if (v > tv[K_MAX - 1] || (v == tv[K_MAX - 1] && i < ti[K_MAX - 1])) {
            int pos = K_MAX - 1;
            while (pos > 0 && (v > tv[pos - 1] || (v == tv[pos - 1] && i < ti[pos - 1]))) {
                tv[pos] = tv[pos - 1];
                ti[pos] = ti[pos - 1];
                --pos;
            }
            tv[pos] = v;
            ti[pos] = i;
        }
    }

    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    int ptr = 0;

    for (int rk = 0; rk < topk_k; ++rk) {
        float bv = (ptr < topk_k) ? tv[ptr] : -FLT_MAX;
        int32_t bi = (ptr < topk_k) ? ti[ptr] : 0x7fffffff;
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

        if (ptr < topk_k && ti[ptr] == s_pick_i && tv[ptr] == s_pick_v) {
            ++ptr;
        }
    }
}

template <int THREADS>
__global__ void logits_softcap_topk_hist_kernel(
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
    constexpr int NBINS = 256;
    constexpr int CUT_CAP = 2048;

    __shared__ uint32_t s_hist[NBINS];
    __shared__ int s_bcut;
    __shared__ int s_overflow;
    __shared__ int s_above_cnt;
    __shared__ int s_cut_cnt;
    __shared__ float s_cand_v[kMaxTopK + CUT_CAP];
    __shared__ int32_t s_cand_i[kMaxTopK + CUT_CAP];
    __shared__ float s_val[WARPS];
    __shared__ int32_t s_idx[WARPS];
    __shared__ float s_pick_v;
    __shared__ int32_t s_pick_i;

    const int row = blockIdx.x;
    float* row_logits = logits + static_cast<size_t>(row) * row_stride;
    const float pre = output_multiplier / softcap;
    const float bin_scale = 255.0f / (2.0f * softcap);

    if (threadIdx.x < NBINS) s_hist[threadIdx.x] = 0u;
    __syncthreads();

    for (int i = threadIdx.x; i < vocab_size; i += THREADS) {
        const float v = softcap * tanhf(row_logits[i] * pre);
        row_logits[i] = v;
        int b = static_cast<int>((v + softcap) * bin_scale);
        b = max(0, min(NBINS - 1, b));
        atomicAdd(&s_hist[b], 1u);
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        uint32_t total = 0;
        int bcut = 0;
        for (int b = NBINS - 1; b >= 0; --b) {
            total += s_hist[b];
            if (static_cast<int>(total) >= topk_k) {
                bcut = b;
                break;
            }
        }
        const uint32_t above = total - s_hist[bcut];
        s_bcut = bcut;
        s_overflow = (static_cast<int>(above) > kMaxTopK || static_cast<int>(s_hist[bcut]) > CUT_CAP) ? 1 : 0;
        s_above_cnt = 0;
        s_cut_cnt = 0;
    }
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;

    if (!s_overflow) {
        const int bcut = s_bcut;
        for (int i = threadIdx.x; i < vocab_size; i += THREADS) {
            const float v = row_logits[i];
            int b = static_cast<int>((v + softcap) * bin_scale);
            b = max(0, min(NBINS - 1, b));
            if (b > bcut) {
                const int pos = atomicAdd(&s_above_cnt, 1);
                if (pos < kMaxTopK) {
                    s_cand_v[pos] = v;
                    s_cand_i[pos] = i;
                }
            } else if (b == bcut) {
                const int pos = atomicAdd(&s_cut_cnt, 1);
                if (pos < CUT_CAP) {
                    s_cand_v[kMaxTopK + pos] = v;
                    s_cand_i[kMaxTopK + pos] = i;
                }
            }
        }
        __syncthreads();

        const int total_cand = kMaxTopK + min(s_cut_cnt, CUT_CAP);
        const int above_n = min(s_above_cnt, kMaxTopK);
        for (int p = above_n + threadIdx.x; p < kMaxTopK; p += THREADS) {
            s_cand_v[p] = -FLT_MAX;
            s_cand_i[p] = 0x7fffffff;
        }
        __syncthreads();

        for (int rk = 0; rk < topk_k; ++rk) {
            float bv = -FLT_MAX;
            int32_t bi = 0x7fffffff;
            for (int p = threadIdx.x; p < total_cand; p += THREADS) {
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
            for (int p = threadIdx.x; p < total_cand; p += THREADS) {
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
            const float v = row_logits[i];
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
        set_max_sh(reinterpret_cast<const void*>(mul_sigmoid_f16_kernel));
        set_max_sh(reinterpret_cast<const void*>(mul_sigmoid_f16_vec8_kernel));
        set_max_sh(reinterpret_cast<const void*>(swiglu_f16_kernel));
        set_max_sh(reinterpret_cast<const void*>(swiglu_f16_vec8_kernel));
        set_max_sh(reinterpret_cast<const void*>(logits_softcap_topk_small_kernel<512, 8, false>));
        set_max_sh(reinterpret_cast<const void*>(logits_softcap_topk_small_kernel<512, 8, true>));
        set_max_sh(reinterpret_cast<const void*>(logits_softcap_topk_hist_kernel<512>));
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
    cudaStream_t stream
) {
    if (m_rows <= 0) return;
    if (topk_k <= 0 || topk_k > kMaxTopK) {
        throw std::runtime_error("logits_softcap_topk: topk_k must be in 1..64");
    }
    if (topk_k <= 8) {
        if (write_back_logits) {
            logits_softcap_topk_small_kernel<512, 8, true><<<m_rows, 512, 0, stream>>>(
                logits_f32, row_stride, vocab_size, output_multiplier, softcap,
                topk_k, d_topk_ids, d_topk_vals);
        } else {
            logits_softcap_topk_small_kernel<512, 8, false><<<m_rows, 512, 0, stream>>>(
                logits_f32, row_stride, vocab_size, output_multiplier, softcap,
                topk_k, d_topk_ids, d_topk_vals);
        }
    } else {
        logits_softcap_topk_hist_kernel<512><<<m_rows, 512, 0, stream>>>(
            logits_f32, row_stride, vocab_size, output_multiplier, softcap,
            topk_k, d_topk_ids, d_topk_vals);
    }
    CUDA_CHECK(cudaPeekAtLastError());
}

}
