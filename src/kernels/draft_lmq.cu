#include "draft_lmq.cuh"
#include <cmath>
#include <cstdio>

namespace mge::kernels {

namespace {

__device__ __forceinline__ void lmq_unpack_f16_pair(
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, float (&out)[8]
) {
    const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&a0));
    const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&a2));
    const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&a1));
    const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&a3));
    out[0] = f0.x; out[1] = f0.y; out[2] = f2.x; out[3] = f2.y;
    out[4] = f1.x; out[5] = f1.y; out[6] = f3.x; out[7] = f3.y;
}

template <int K_BITS, bool HALF>
__global__ __launch_bounds__(32)
void lmq_row_mad_kernel(const uint32_t* __restrict__ trellis, float* __restrict__ row_abs, int K, int N) {
    using Win = TrellisWindow<K_BITS, HALF>;
    constexpr int T = Win::tile_u32;
    constexpr int NW = Win::NW;
    const int tn = blockIdx.x;
    const int tkp = blockIdx.y;
    const int lane = threadIdx.x;
    const int group = lane >> 2;
    const int tiles_n = N >> 4;
    const Win win(lane);
    float s_lo = 0.0f;
    float s_hi = 0.0f;
    #pragma unroll
    for (int t = 0; t < 2; ++t) {
        const uint32_t* g = trellis + (static_cast<size_t>(tkp * 2 + t) * tiles_n + tn) * T;
        uint32_t w[NW];
        #pragma unroll
        for (int i = 0; i < NW; ++i) w[i] = __ldg(g + win.at[i]);
        uint32_t a0, a1, a2, a3;
        win.decode_f16(w, a0, a1, a2, a3);
        float f[8];
        lmq_unpack_f16_pair(a0, a1, a2, a3, f);
        s_lo += fabsf(f[0]) + fabsf(f[1]) + fabsf(f[2]) + fabsf(f[3]);
        s_hi += fabsf(f[4]) + fabsf(f[5]) + fabsf(f[6]) + fabsf(f[7]);
    }
    s_lo += __shfl_xor_sync(0xffffffffu, s_lo, 1);
    s_lo += __shfl_xor_sync(0xffffffffu, s_lo, 2);
    s_hi += __shfl_xor_sync(0xffffffffu, s_hi, 1);
    s_hi += __shfl_xor_sync(0xffffffffu, s_hi, 2);
    if ((lane & 3) == 0) {
        atomicAdd(row_abs + tn * 16 + group, s_lo);
        atomicAdd(row_abs + tn * 16 + group + 8, s_hi);
    }
}

__global__ __launch_bounds__(256)
void lmq_finalize_mad_kernel(const float* __restrict__ row_abs, float* __restrict__ scl, int K, int N, float q_gain) {
    const int n = blockIdx.x * 256 + threadIdx.x;
    if (n >= N) return;
    scl[n] = (row_abs[n] * (1.0f / static_cast<float>(K))) / q_gain;
}

template <int K_BITS, bool HALF>
__global__ __launch_bounds__(32)
void lmq_pack1_kernel(const uint32_t* __restrict__ trellis, uint32_t* __restrict__ out_bits, int K, int N) {
    using Win = TrellisWindow<K_BITS, HALF>;
    constexpr int T = Win::tile_u32;
    constexpr int NW = Win::NW;
    const int tn = blockIdx.x;
    const int tk2 = blockIdx.y;
    const int lane = threadIdx.x;
    const int tiles_n = N >> 4;
    const Win win(lane);
    uint32_t out = 0u;
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        const uint32_t* g = trellis + (static_cast<size_t>(tk2 * 4 + t) * tiles_n + tn) * T;
        uint32_t w[NW];
        #pragma unroll
        for (int i = 0; i < NW; ++i) w[i] = __ldg(g + win.at[i]);
        uint32_t a0, a1, a2, a3;
        win.decode_f16(w, a0, a1, a2, a3);
        float f[8];
        lmq_unpack_f16_pair(a0, a1, a2, a3, f);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (f[j] >= 0.0f) out |= (1u << (t * 8 + j));
        }
    }
    out_bits[(static_cast<size_t>(tk2) * tiles_n + tn) * 32 + lane] = out;
}

__device__ __forceinline__ uint32_t lmq_prmt4_1b(uint32_t b4) {
    const uint32_t sel =
        (b4 & 1u) |
        (((b4 >> 1) & 1u) << 4) |
        (((b4 >> 2) & 1u) << 8) |
        (((b4 >> 3) & 1u) << 12);
    return __byte_perm(0x0000649Cu, 0u, sel);
}

template <int M_ROWS>
__global__ __launch_bounds__(256, 4)
void lmq_screen1b_kernel(
    const int8_t* __restrict__ x_rot,
    const float* __restrict__ xs,
    const uint32_t* __restrict__ w_bits,
    const float* __restrict__ row_scl,
    const half* __restrict__ svh,
    float* __restrict__ blk_max,
    int K_dim,
    int N_dim
) {
    constexpr int PASSES = (M_ROWS + 7) / 8;
    constexpr int C = kMmaCols;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group = lane >> 2;
    const int tid4 = lane & 3;
    const int tn = (blockIdx.x * 8 + warp) * C;
    const int tiles_n = N_dim >> 4;
    int d[C][PASSES][4] = {};

    if (tn * 16 < N_dim) {
        const size_t stride = static_cast<size_t>(tiles_n) * 32;
        const uint32_t* gp = w_bits + static_cast<size_t>(tn) * 32 + lane;
        const uint2* xp = reinterpret_cast<const uint2*>(x_rot + static_cast<size_t>(group) * K_dim) + tid4;
        const uint32_t x_hi = static_cast<uint32_t>(K_dim);
        const int n_kp2 = K_dim >> 6;
        #pragma unroll 1
        for (int kp2 = 0; kp2 < n_kp2; ++kp2) {
            uint2 xv0[PASSES];
            uint2 xv1[PASSES];
            #pragma unroll
            for (int q = 0; q < PASSES; ++q) {
                xv0[q] = make_uint2(0u, 0u);
                xv1[q] = make_uint2(0u, 0u);
                if (q * 8 + group < M_ROWS) {
                    xv0[q] = __ldg(xp + q * x_hi);
                    xv1[q] = __ldg(xp + q * x_hi + 4);
                }
            }
            xp += 8;
            #pragma unroll
            for (int c = 0; c < C; ++c) {
                const uint32_t bits = ldg_ef_u32(gp + c * 32);
                const uint32_t a0 = lmq_prmt4_1b(bits);
                const uint32_t a1 = lmq_prmt4_1b(bits >> 4);
                const uint32_t a2 = lmq_prmt4_1b(bits >> 8);
                const uint32_t a3 = lmq_prmt4_1b(bits >> 12);
                const uint32_t b0 = lmq_prmt4_1b(bits >> 16);
                const uint32_t b1 = lmq_prmt4_1b(bits >> 20);
                const uint32_t b2 = lmq_prmt4_1b(bits >> 24);
                const uint32_t b3 = lmq_prmt4_1b(bits >> 28);
                #pragma unroll
                for (int q = 0; q < PASSES; ++q) {
                    mma_m16n8k32_s8(d[c][q], a0, a1, a2, a3, xv0[q].x, xv0[q].y);
                    mma_m16n8k32_s8(d[c][q], b0, b1, b2, b3, xv1[q].x, xv1[q].y);
                }
            }
            gp += stride;
        }
    }

    __shared__ float s_out[8 * kMmaBlockN];
    const int m0 = tid4 * 2;
    const int col_base = blockIdx.x * kMmaBlockN;
    const int n_blks = N_dim >> 7;
    #pragma unroll
    for (int q = 0; q < PASSES; ++q) {
        #pragma unroll
        for (int c = 0; c < C; ++c) {
            const int cn = (warp * C + c) * 16 + group;
            const float r0 = (col_base + cn < N_dim) ? row_scl[col_base + cn] : 0.0f;
            const float r8 = (col_base + cn + 8 < N_dim) ? row_scl[col_base + cn + 8] : 0.0f;
            float* o = s_out + m0 * kMmaBlockN + cn;
            o[0] = static_cast<float>(d[c][q][0]) * r0;
            o[8] = static_cast<float>(d[c][q][2]) * r8;
            o[kMmaBlockN] = static_cast<float>(d[c][q][1]) * r0;
            o[kMmaBlockN + 8] = static_cast<float>(d[c][q][3]) * r8;
        }
        __syncthreads();
        const int m = q * 8 + warp;
        if (m < M_ROWS) {
            const float unit = xs[m];
            #pragma unroll
            for (int h = 0; h < kMmaBlockN / 128; ++h) {
                const int col = col_base + h * 128 + lane * 4;
                if (col >= N_dim) break;
                const float4 sc = load_h4(svh + col);
                const float* so = s_out + warp * kMmaBlockN + h * 128 + lane * 4;
                float v[4] = {so[0], so[1], so[2], so[3]};
                warp_hadamard_128(v);
                float bm = -1e30f;
                if (col + 0 < kVocab) bm = fmaxf(bm, v[0] * sc.x * unit);
                if (col + 1 < kVocab) bm = fmaxf(bm, v[1] * sc.y * unit);
                if (col + 2 < kVocab) bm = fmaxf(bm, v[2] * sc.z * unit);
                if (col + 3 < kVocab) bm = fmaxf(bm, v[3] * sc.w * unit);
                bm = warp_max(bm);
                if (lane == 0) blk_max[static_cast<size_t>(m) * n_blks + (col >> 7)] = bm;
            }
        }
        if constexpr (PASSES > 1) __syncthreads();
    }
}

__global__ __launch_bounds__(512)
void lmq_pick_blks_kernel(
    const float* __restrict__ blk_max,
    int n_blks,
    int top_b,
    uint16_t* __restrict__ blk_list,
    int* __restrict__ blk_cnt
) {
    __shared__ uint32_t s_flag[64];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (tid < 64) s_flag[tid] = 0u;
    __syncthreads();

    if (warp < kDfSlots) {
        const float* row = blk_max + static_cast<size_t>(warp) * n_blks;
        uint32_t used0 = 0u;
        uint32_t used1 = 0u;
        const int lim = min(top_b, 32);
        for (int k = 0; k < lim; ++k) {
            float bv = -1e30f;
            int bi = -1;
            int bj = -1;
            #pragma unroll 4
            for (int j = 0; j < 50; ++j) {
                const int blk = j * 32 + lane;
                if (blk >= n_blks) break;
                const bool u = (j < 32) ? ((used0 >> j) & 1u) : ((used1 >> (j - 32)) & 1u);
                if (!u) {
                    const float v = __ldg(row + blk);
                    if (v > bv) {
                        bv = v;
                        bi = blk;
                        bj = j;
                    }
                }
            }
            float wv = bv;
            int wi = bi;
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float pv = __shfl_xor_sync(0xffffffffu, wv, o);
                const int pi = __shfl_xor_sync(0xffffffffu, wi, o);
                if (pv > wv || (pv == wv && pi < wi)) {
                    wv = pv;
                    wi = pi;
                }
            }
            if (wi >= 0 && bi == wi) {
                if (bj < 32) used0 |= (1u << bj);
                else used1 |= (1u << (bj - 32));
                atomicOr(&s_flag[wi >> 5], 1u << (wi & 31));
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        int cnt = 0;
        const int nw = (n_blks + 31) >> 5;
        for (int w = 0; w < nw && cnt < kLmqMaxResBlks; ++w) {
            uint32_t m = s_flag[w];
            while (m && cnt < kLmqMaxResBlks) {
                const int b = __ffs(m) - 1;
                blk_list[cnt++] = static_cast<uint16_t>(w * 32 + b);
                m &= (m - 1u);
            }
        }
        *blk_cnt = cnt;
    }
}

template <int K_BITS, bool HALF, int M_ROWS>
__global__ __launch_bounds__(256, 3)
void lmq_rescore_exl3_kernel(
    const int8_t* __restrict__ x_rot,
    const float* __restrict__ xs,
    const uint32_t* __restrict__ trellis,
    const half* __restrict__ svh,
    const uint16_t* __restrict__ blk_list,
    const int* __restrict__ blk_cnt,
    float* __restrict__ res_vals,
    int K_dim,
    int N_dim
) {
    using Win = TrellisWindow<K_BITS, HALF>;
    constexpr int T = Win::tile_u32;
    constexpr int NW = Win::NW;
    constexpr int PASSES = (M_ROWS + 7) / 8;
    __shared__ __align__(8) uint32_t smem[8 * 128];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group = lane >> 2;
    const int tid4 = lane & 3;
    const Win win(lane);
    uint32_t* ws = smem + warp * 128;
    const int cnt = *blk_cnt;
    const int tiles_n = N_dim >> 4;
    const int len = K_dim >> 5;
    const uint32_t stride = static_cast<uint32_t>(tiles_n) * T;
    const uint32_t x_hi = static_cast<uint32_t>(K_dim);
    const int m0 = tid4 * 2;
    const int out_stride = kLmqMaxResBlks * 128;

    for (int idx = blockIdx.x; idx < cnt; idx += gridDim.x) {
        const int blk = static_cast<int>(blk_list[idx]);
        const int tn = blk * 8 + warp;
        int d[PASSES][4] = {};
        const uint32_t* g = trellis + static_cast<size_t>(tn) * T;
        const uint2* xp = reinterpret_cast<const uint2*>(x_rot + static_cast<size_t>(group) * K_dim) + tid4;

        uint2 cw[2];
        uint2 nw[2];
        uint2 cx[PASSES];
        uint2 nx[PASSES];
        auto ld_pair = [&](uint2 (&pw)[2], uint2 (&px)[PASSES]) {
            #pragma unroll
            for (int t = 0; t < 2; ++t) {
                const uint32_t* gt = g + t * stride;
                pw[t] = make_uint2(0u, 0u);
                if constexpr (T <= 32) {
                    if (lane < T) pw[t].x = ldg_ef_u32(gt + lane);
                } else {
                    if (lane < T / 2) pw[t] = ldg_ef_u2(gt + lane * 2);
                }
            }
            g += 2 * stride;
            #pragma unroll
            for (int q = 0; q < PASSES; ++q) {
                px[q] = make_uint2(0u, 0u);
                if (q * 8 + group < M_ROWS) px[q] = __ldg(xp + q * x_hi);
            }
            xp += 4;
        };

        ld_pair(cw, cx);
        #pragma unroll 1
        for (int k = 1; k <= len; ++k) {
            #pragma unroll
            for (int t = 0; t < 2; ++t) {
                if constexpr (T <= 32) {
                    if (lane < T) ws[t * 64 + lane] = cw[t].x;
                } else {
                    if (lane < T / 2) reinterpret_cast<uint2*>(ws + t * 64)[lane] = cw[t];
                }
            }
            if (k < len) ld_pair(nw, nx);
            __syncwarp();
            uint32_t s8[4];
            #pragma unroll
            for (int t = 0; t < 2; ++t) {
                uint32_t w[NW];
                #pragma unroll
                for (int n = 0; n < NW; ++n) w[n] = ws[t * 64 + win.at[n]];
                win.decode_s8(w, s8[2 * t], s8[2 * t + 1]);
            }
            #pragma unroll
            for (int q = 0; q < PASSES; ++q) {
                mma_m16n8k32_s8(d[q], s8[0], s8[1], s8[2], s8[3], cx[q].x, cx[q].y);
            }
            __syncwarp();
            cw[0] = nw[0];
            cw[1] = nw[1];
            #pragma unroll
            for (int q = 0; q < PASSES; ++q) cx[q] = nx[q];
        }

        float* s_out = reinterpret_cast<float*>(smem);
        __syncthreads();
        #pragma unroll
        for (int q = 0; q < PASSES; ++q) {
            float* o = s_out + m0 * 128 + warp * 16 + group;
            o[0] = static_cast<float>(d[q][0]);
            o[8] = static_cast<float>(d[q][2]);
            o[128] = static_cast<float>(d[q][1]);
            o[136] = static_cast<float>(d[q][3]);
            __syncthreads();
            const int m = q * 8 + warp;
            if (m < M_ROWS) {
                const float unit = xs[m] * kCb8Scale;
                const int col = blk * 128 + lane * 4;
                const float4 sc = load_h4(svh + col);
                const float* so = s_out + warp * 128 + lane * 4;
                float v[4] = {so[0], so[1], so[2], so[3]};
                warp_hadamard_128(v);
                *reinterpret_cast<float4*>(res_vals + static_cast<size_t>(m) * out_stride + idx * 128 + lane * 4) =
                    make_float4(v[0] * sc.x * unit, v[1] * sc.y * unit, v[2] * sc.z * unit, v[3] * sc.w * unit);
            }
            if constexpr (PASSES > 1) __syncthreads();
        }
    }
}

__global__ __launch_bounds__(256)
void lmq_exact_topk_kernel(
    float* __restrict__ res_vals,
    const uint16_t* __restrict__ blk_list,
    const int* __restrict__ blk_cnt,
    float* __restrict__ out_v,
    int32_t* __restrict__ out_i
) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int cnt = *blk_cnt;
    const int n_vals = cnt * 128;
    float* row = res_vals + static_cast<size_t>(m) * (kLmqMaxResBlks * 128);
    __shared__ float wv[8];
    __shared__ int wi[8];
    for (int k = 0; k < kDfTop; ++k) {
        float bv = -1e30f;
        int bl = 0;
        for (int i = tid; i < n_vals; i += 256) {
            const int tok = static_cast<int>(blk_list[i >> 7]) * 128 + (i & 127);
            if (tok >= kVocab) continue;
            const float v = row[i];
            if (v > bv) {
                bv = v;
                bl = i;
            }
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float pv = __shfl_xor_sync(0xffffffffu, bv, o);
            const int pl = __shfl_xor_sync(0xffffffffu, bl, o);
            if (pv > bv || (pv == bv && pl < bl)) {
                bv = pv;
                bl = pl;
            }
        }
        if ((tid & 31) == 0) {
            wv[tid >> 5] = bv;
            wi[tid >> 5] = bl;
        }
        __syncthreads();
        if (tid == 0) {
            float mv = wv[0];
            int ml = wi[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w) {
                if (wv[w] > mv || (wv[w] == mv && wi[w] < ml)) {
                    mv = wv[w];
                    ml = wi[w];
                }
            }
            row[ml] = -1e30f;
            out_v[m * kDfTop + k] = mv;
            out_i[m * kDfTop + k] = static_cast<int>(blk_list[ml >> 7]) * 128 + (ml & 127);
        }
        __syncthreads();
    }
}

}

void DraftLmQ::free_all() {
    if (d_bits) { cudaFree(d_bits); d_bits = nullptr; }
    if (d_scl) { cudaFree(d_scl); d_scl = nullptr; }
    vram_bytes = 0;
}

bool build_draft_lmq(
    DraftLmQ& out,
    const Exl3LinearView& lm_head,
    int K,
    int N,
    cudaStream_t stream
) {
    out.free_all();
    out.K = K;
    out.N = N;
    const size_t n_words = static_cast<size_t>(K >> 6) * (N >> 4) * 32;
    float* d_abs = nullptr;
    if (cudaMalloc(&out.d_bits, n_words * 4) != cudaSuccess ||
        cudaMalloc(&out.d_scl, static_cast<size_t>(N) * 4) != cudaSuccess ||
        cudaMalloc(&d_abs, static_cast<size_t>(N) * 4) != cudaSuccess) {
        if (d_abs) cudaFree(d_abs);
        out.free_all();
        return false;
    }
    cudaMemsetAsync(d_abs, 0, static_cast<size_t>(N) * 4, stream);
    const dim3 grid(N >> 4, K >> 5);
    const dim3 grid1(N >> 4, K >> 6);
    bool ok = true;
    #define MGE_LMQ_BUILD_CASE(W16, KB, HLF) \
        case W16: \
            lmq_row_mad_kernel<KB, HLF><<<grid, 32, 0, stream>>>(lm_head.trellis, d_abs, K, N); \
            lmq_finalize_mad_kernel<<<(N + 255) / 256, 256, 0, stream>>>(d_abs, out.d_scl, K, N, 100.0f); \
            lmq_pack1_kernel<KB, HLF><<<grid1, 32, 0, stream>>>(lm_head.trellis, out.d_bits, K, N); \
            break;
    switch (lm_head.w16) {
        MGE_LMQ_BUILD_CASE(64, 4, false)
        MGE_LMQ_BUILD_CASE(72, 4, true)
        MGE_LMQ_BUILD_CASE(80, 5, false)
        MGE_LMQ_BUILD_CASE(96, 6, false)
        MGE_LMQ_BUILD_CASE(112, 7, false)
        MGE_LMQ_BUILD_CASE(128, 8, false)
        default: ok = false; break;
    }
    #undef MGE_LMQ_BUILD_CASE
    cudaStreamSynchronize(stream);
    cudaFree(d_abs);
    if (!ok) {
        out.free_all();
        return false;
    }
    out.vram_bytes = n_words * 4 + static_cast<size_t>(N) * 4;
    return true;
}

void launch_draft_lmq_screen_rescore(
    cudaStream_t stream,
    const DraftLmQ& q,
    const Exl3LinearView& lm_head,
    const int8_t* x_rot,
    const float* xs,
    float* d_logits_m,
    float* tk_v,
    int32_t* tk_i,
    int K,
    int N,
    int top_b
) {
    const int n_blks = N >> 7;
    float* res_vals = d_logits_m;
    float* blk_max = res_vals + static_cast<size_t>(kDfSlots) * kLmqMaxResBlks * 128;
    uint16_t* blk_list = reinterpret_cast<uint16_t*>(blk_max + static_cast<size_t>(kDfSlots) * n_blks);
    int* blk_cnt = reinterpret_cast<int*>(blk_list + kLmqMaxResBlks);
    const int grid = (N + kMmaBlockN - 1) / kMmaBlockN;
    lmq_screen1b_kernel<kDfSlots><<<grid, 256, 0, stream>>>(
        x_rot, xs, q.d_bits, q.d_scl, lm_head.svh, blk_max, K, N);
    lmq_pick_blks_kernel<<<1, 512, 0, stream>>>(blk_max, n_blks, top_b, blk_list, blk_cnt);
    #define MGE_LMQ_RES_CASE(W16, KB, HLF) \
        case W16: \
            lmq_rescore_exl3_kernel<KB, HLF, kDfSlots><<<210, 256, 0, stream>>>( \
                x_rot, xs, lm_head.trellis, lm_head.svh, blk_list, blk_cnt, res_vals, K, N); \
            break;
    switch (lm_head.w16) {
        MGE_LMQ_RES_CASE(64, 4, false)
        MGE_LMQ_RES_CASE(72, 4, true)
        MGE_LMQ_RES_CASE(80, 5, false)
        MGE_LMQ_RES_CASE(96, 6, false)
        MGE_LMQ_RES_CASE(112, 7, false)
        MGE_LMQ_RES_CASE(128, 8, false)
        default: break;
    }
    #undef MGE_LMQ_RES_CASE
    lmq_exact_topk_kernel<<<kDfSlots, 256, 0, stream>>>(res_vals, blk_list, blk_cnt, tk_v, tk_i);
}

}
