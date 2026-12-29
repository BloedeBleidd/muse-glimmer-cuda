#include "exl3_gemm.cuh"
#include <stdexcept>

namespace mge::kernels {

namespace {

template <int K_BITS, bool HALF, int M_ROWS>
__global__ __launch_bounds__(256, kMmaOcc)
void exl3_mma_fused_kernel(
    const void* __restrict__ x_rot,
    const uint32_t* __restrict__ trellis,
    const half* __restrict__ svh,
    float* __restrict__ y_out,
    int K_dim,
    int N_dim
) {
    constexpr int PASSES = (M_ROWS + 7) / 8;
    constexpr int C = kMmaCols;
    __shared__ __align__(8) uint32_t smem[kMmaSmemWords];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group = lane >> 2;
    const int tid4 = lane & 3;
    const int tn = (blockIdx.x * 8 + warp) * C;
    float d[C][PASSES][4] = {};
    if (tn * 16 < N_dim) {
        exl3_tiles_mma<K_BITS, HALF, M_ROWS, PASSES, false>(x_rot, trellis, smem, K_dim, N_dim, tn, 0, K_dim >> 4, d);
    }

    float* s_out = reinterpret_cast<float*>(smem);
    static_assert(8 * kMmaBlockN <= kMmaSmemWords);
    const int m0 = tid4 * 2;
    __syncthreads();
    #pragma unroll
    for (int q = 0; q < PASSES; ++q) {
        #pragma unroll
        for (int c = 0; c < C; ++c) {
            float* o = s_out + m0 * kMmaBlockN + (warp * C + c) * 16 + group;
            o[0] = d[c][q][0];
            o[8] = d[c][q][2];
            o[kMmaBlockN] = d[c][q][1];
            o[kMmaBlockN + 8] = d[c][q][3];
        }
        __syncthreads();
        const int m = q * 8 + warp;
        if (m < M_ROWS) {
            #pragma unroll
            for (int h = 0; h < kMmaBlockN / 128; ++h) {
                const int col = blockIdx.x * kMmaBlockN + h * 128 + lane * 4;
                if (col >= N_dim) break;
                const float4 sc = load_h4(svh + col);
                const float* so = s_out + warp * kMmaBlockN + h * 128 + lane * 4;
                float v[4] = {so[0], so[1], so[2], so[3]};
                warp_hadamard_128(v);
                const float4 y = make_float4(
                    softcap_logit(v[0] * sc.x),
                    softcap_logit(v[1] * sc.y),
                    softcap_logit(v[2] * sc.z),
                    softcap_logit(v[3] * sc.w));
                *reinterpret_cast<float4*>(y_out + static_cast<size_t>(m) * N_dim + col) = y;
            }
        }
        if constexpr (PASSES > 1) __syncthreads();
    }
}

template <int M_ROWS, int NJ, bool Q8>
__global__ __launch_bounds__(kBatchWarps * 32, (M_ROWS > 16 ? 8 : kBatchOcc))
void exl3_batch_kernel(Exl3Batch<NJ> b) {
    constexpr int PASSES = (M_ROWS + 7) / 8;
    constexpr int C = kMmaCols;
    __shared__ __align__(8) uint32_t smem[kBatchSmemWords];
    auto locate = [&](int& split, int& tn) {
        int i = 0;
        int blk = 0;
        asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(blk));
        for (int n; i < b.n - 1 && blk >= (n = (b.job[i].N / kBatchBlockN) * b.job[i].split); ++i) {
            blk -= n;
        }
        const int nblk = b.job[i].N / kBatchBlockN;
        split = blk / nblk;
        tn = ((blk - split * nblk) * kBatchWarps + (threadIdx.x >> 5)) * C;
        return i;
    };

    typename MmaIo<Q8>::D d[C][PASSES][4] = {};
    {
        int split = 0;
        int tn = 0;
        const Exl3BatchJob j = b.job[locate(split, tn)];
        const int per = Q8
            ? q8_chunks_per_split(j.K >> 7, j.split) * 8
            : (((j.K >> 5) + j.split - 1) / j.split) * 2;
        const int end = j.K >> 4;
        const int tk0 = min(split * per, end);
        const int tk1 = min(tk0 + per, end);
        #define MGE_EXL3_CASE(W16, KB, HLF) \
            case W16: exl3_tiles_mma<KB, HLF, M_ROWS, PASSES, Q8>(j.x_rot, j.trellis, smem, j.K, j.N, tn, tk0, tk1, d); break;
        switch (j.w16) {
            MGE_EXL3_CASE(32, 2, false)
            MGE_EXL3_CASE(40, 2, true)
            MGE_EXL3_CASE(48, 3, false)
            MGE_EXL3_CASE(56, 3, true)
            MGE_EXL3_CASE(64, 4, false)
            MGE_EXL3_CASE(72, 4, true)
            MGE_EXL3_CASE(80, 5, false)
            MGE_EXL3_CASE(96, 6, false)
            MGE_EXL3_CASE(112, 7, false)
            MGE_EXL3_CASE(128, 8, false)
            default: break;
        }
        #undef MGE_EXL3_CASE
    }

    int split = 0;
    int tn = 0;
    const Exl3BatchJob j = b.job[locate(split, tn)];
    const int lane = threadIdx.x & 31;
    const int m0 = (lane & 3) * 2;
    float* out = j.part + static_cast<size_t>(split) * M_ROWS * j.N + tn * 16 + (lane >> 2);
    #pragma unroll
    for (int q = 0; q < PASSES; ++q) {
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int m = q * 8 + m0 + r;
            if (m >= M_ROWS) continue;
            const float u = Q8 ? j.xs[split * M_ROWS + m] * kCb8Scale : 1.0f;
            #pragma unroll
            for (int c = 0; c < C; ++c) {
                float* o = out + static_cast<size_t>(m) * j.N + c * 16;
                if constexpr (Q8) {
                    o[0] = static_cast<float>(d[c][q][r]) * u;
                    o[8] = static_cast<float>(d[c][q][r + 2]) * u;
                } else {
                    o[0] = d[c][q][r];
                    o[8] = d[c][q][r + 2];
                }
            }
        }
    }
}

template <int K_BITS, bool HALF>
__device__ __forceinline__ void wide_tiles_s8(
    const WideBatchJob& j,
    int tok0,
    int tn,
    int s0,
    int s1,
    uint4* sx,
    uint32_t* ws,
    int (&c)[kWideNT][4]
) {
    using Win = TrellisWindow<K_BITS, HALF>;
    constexpr int T = Win::tile_u32;
    constexpr int NW = Win::NW;
    constexpr int NTile = 2 * kWidePP;
    constexpr int kStages = 3;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int tid4 = lane & 3;
    const Win win(lane);
    const int tiles_n = j.N >> 4;
    const int steps = (s1 - s0) * (kQSeg / 32 / kWidePP);
    const uint32_t stride = static_cast<uint32_t>(tiles_n) * T;
    const uint32_t* g = j.trellis + (static_cast<size_t>(s0) * (kQSeg / 16) * tiles_n + tn) * T;
    const uint4* x = reinterpret_cast<const uint4*>(
        j.xq + static_cast<size_t>(tok0 + (tid >> 1)) * j.K + s0 * kQSeg) + (tid & 1);
    const float2* ratio_base = reinterpret_cast<const float2*>(
        j.xs + static_cast<size_t>(j.K / kQSeg + s0) * kWideM + tok0) + tid4;
    ws += warp * NTile * 64;

    auto issue = [&](int buf, int st) {
        const bool ok = st < steps;
        uint32_t* wp = ws + buf * (8 * NTile * 64);
        #pragma unroll
        for (int t = 0; t < NTile; ++t) {
            if (lane < T / 4) cpa16(wp + t * 64 + lane * 4, g + lane * 4, ok);
            g += stride;
        }
        #pragma unroll
        for (int i = 0; i < kWidePP; ++i) {
            cpa16(&sx[(buf * kWidePP + i) * (kWideTok * 2) + tid], x + i * 2, ok);
        }
        x += 2 * kWidePP;
        cpa_commit();
    };
    issue(0, 0);
    issue(1, 1);
    #pragma unroll 1
    for (int k = 0; k < steps; ++k) {
        cpa_wait<1>();
        __syncthreads();
        issue((k + 2) % kStages, k + 2);
        if (k > 0 && (k & (kQSeg / 32 / kWidePP - 1)) == 0) {
            const float2* ratio = ratio_base + static_cast<size_t>(k / (kQSeg / 32 / kWidePP)) * (kWideM / 2);
            #pragma unroll
            for (int t = 0; t < kWideNT; ++t) {
                const float2 r = __ldg(ratio + t * 4);
                c[t][0] = __float2int_rn(static_cast<float>(c[t][0]) * r.x);
                c[t][1] = __float2int_rn(static_cast<float>(c[t][1]) * r.y);
                c[t][2] = __float2int_rn(static_cast<float>(c[t][2]) * r.x);
                c[t][3] = __float2int_rn(static_cast<float>(c[t][3]) * r.y);
            }
        }
        const int buf = k % kStages;
        const uint2* sb = reinterpret_cast<const uint2*>(sx + buf * kWidePP * (kWideTok * 2)) + group * 4 + tid4;
        const uint32_t* wb = ws + buf * (8 * NTile * 64);
        #pragma unroll
        for (int i = 0; i < kWidePP; ++i) {
            uint32_t a[4];
            #pragma unroll
            for (int t = 0; t < 2; ++t) {
                uint32_t q[NW];
                #pragma unroll
                for (int n = 0; n < NW; ++n) q[n] = wb[(i * 2 + t) * 64 + win.at[n]];
                win.decode_s8(q, a[2 * t], a[2 * t + 1]);
            }
            #pragma unroll
            for (int t = 0; t < kWideNT; ++t) {
                const uint2 b = sb[i * (kWideTok * 4) + t * 32];
                mma_m16n8k32_s8(c[t], a[0], a[1], a[2], a[3], b.x, b.y);
            }
        }
    }
    cpa_wait<0>();
}

template <int NJ>
__global__ __launch_bounds__(256, kWideOcc)
void exl3_wide_batch_kernel(WideBatch<NJ> b) {
    constexpr int TT = kWideM / kWideTok;
    const int tok0 = (blockIdx.x % TT) * kWideTok;
    const int rows = *b.valid_rows;
    if (tok0 >= rows) return;
    __shared__ __align__(16) uint4 sx[3 * kWidePP * kWideTok * 2];
    __shared__ __align__(16) uint32_t ws[3 * 8 * kWidePP * 2 * 64];
    auto locate = [&](int& split, int& tn) {
        int i = 0;
        int blk = 0;
        asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(blk));
        blk /= TT;
        for (int n; i < b.n - 1 && blk >= (n = (b.job[i].N >> 7) * b.job[i].split); ++i) {
            blk -= n;
        }
        const int nblk = b.job[i].N >> 7;
        split = blk / nblk;
        tn = (blk - split * nblk) * 8 + (threadIdx.x >> 5);
        return i;
    };
    auto seg_range = [](const WideBatchJob& j, int split, int& s0, int& s1) {
        const int segs = j.K / kQSeg;
        const int per = (segs + j.split - 1) / j.split;
        s0 = min(split * per, segs);
        s1 = min(s0 + per, segs);
    };
    int c[kWideNT][4] = {};
    {
        int split = 0;
        int tn = 0;
        int s0 = 0;
        int s1 = 0;
        const WideBatchJob j = b.job[locate(split, tn)];
        seg_range(j, split, s0, s1);
        #define MGE_WIDE_CASE(W16, KB, HLF) case W16: wide_tiles_s8<KB, HLF>(j, tok0, tn, s0, s1, sx, ws, c); break;
        switch (j.w16) {
            MGE_WIDE_CASE(32, 2, false)
            MGE_WIDE_CASE(40, 2, true)
            MGE_WIDE_CASE(48, 3, false)
            MGE_WIDE_CASE(56, 3, true)
            MGE_WIDE_CASE(64, 4, false)
            MGE_WIDE_CASE(72, 4, true)
            MGE_WIDE_CASE(80, 5, false)
            MGE_WIDE_CASE(96, 6, false)
            MGE_WIDE_CASE(112, 7, false)
            MGE_WIDE_CASE(128, 8, false)
            default: break;
        }
        #undef MGE_WIDE_CASE
    }
    int split = 0;
    int tn = 0;
    int s0 = 0;
    int s1 = 0;
    const WideBatchJob j = b.job[locate(split, tn)];
    seg_range(j, split, s0, s1);
    const int lane = threadIdx.x & 31;
    const int col = tn * 16 + (lane >> 2);
    const int segs = j.K / kQSeg;
    #pragma unroll
    for (int t = 0; t < kWideNT; ++t) {
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int m = tok0 + t * 8 + (lane & 3) * 2 + r;
            if (m >= rows) continue;
            const float u = j.xs[static_cast<size_t>(s1 - 1) * kWideM + m] * kCb8Scale;
            const float d0 = static_cast<float>(c[t][r]) * u;
            const float d1 = static_cast<float>(c[t][r + 2]) * u;
            if (j.half_out) {
                const float iu = 1.0f / j.xs[static_cast<size_t>(2 * segs) * kWideM + m];
                half* o = static_cast<half*>(j.part) + static_cast<size_t>(m) * j.N + col;
                o[0] = __float2half_rn(d0 * iu);
                o[8] = __float2half_rn(d1 * iu);
            } else {
                float* o = static_cast<float*>(j.part) + (static_cast<size_t>(split) * kWideM + m) * j.N + col;
                if (j.add) {
                    o[0] += d0;
                    o[8] += d1;
                } else {
                    o[0] = d0;
                    o[8] = d1;
                }
            }
        }
    }
}

template <int M_ROWS>
void dispatch_mma_fused(
    cudaStream_t stream,
    const Exl3LinearView& w,
    const void* x_rot,
    float* y_out,
    int K_dim,
    int N_dim
) {
    const int grid = (N_dim + kMmaBlockN - 1) / kMmaBlockN;
    #define MGE_MMA_CASE(W16, KB, HLF) \
        case W16: exl3_mma_fused_kernel<KB, HLF, M_ROWS><<<grid, 256, 0, stream>>>(x_rot, w.trellis, w.svh, y_out, K_dim, N_dim); break;
    switch (w.w16) {
        MGE_MMA_CASE(32, 2, false)
        MGE_MMA_CASE(40, 2, true)
        MGE_MMA_CASE(48, 3, false)
        MGE_MMA_CASE(56, 3, true)
        MGE_MMA_CASE(64, 4, false)
        MGE_MMA_CASE(72, 4, true)
        MGE_MMA_CASE(80, 5, false)
        MGE_MMA_CASE(96, 6, false)
        MGE_MMA_CASE(112, 7, false)
        MGE_MMA_CASE(128, 8, false)
        default: throw std::runtime_error("Unsupported EXL3 w16 in launch_exl3_mma_fused");
    }
    #undef MGE_MMA_CASE
}

}

void launch_exl3_batch4(cudaStream_t stream, const Exl3Batch<4>& batch, int m_rows, bool q8) {
    const int blks = batch.blocks();
    if (blks <= 0) return;
    constexpr int kThr = kBatchWarps * 32;
    if (q8) {
        if (m_rows == 16) exl3_batch_kernel<16, 4, true><<<blks, kThr, 0, stream>>>(batch);
        else throw std::runtime_error("Unsupported Q8 m_rows in launch_exl3_batch4");
    } else {
        switch (m_rows) {
            case 1: exl3_batch_kernel<1, 4, false><<<blks, kThr, 0, stream>>>(batch); break;
            case 2: exl3_batch_kernel<2, 4, false><<<blks, kThr, 0, stream>>>(batch); break;
            case 4: exl3_batch_kernel<4, 4, false><<<blks, kThr, 0, stream>>>(batch); break;
            case 8: exl3_batch_kernel<8, 4, false><<<blks, kThr, 0, stream>>>(batch); break;
            case 16: exl3_batch_kernel<16, 4, false><<<blks, kThr, 0, stream>>>(batch); break;
            default: throw std::runtime_error("Unsupported FP16 m_rows in launch_exl3_batch4");
        }
    }
}

void launch_exl3_batch10(cudaStream_t stream, const Exl3Batch<10>& batch, int m_rows) {
    const int blks = batch.blocks();
    if (blks <= 0) return;
    constexpr int kThr = kBatchWarps * 32;
    switch (m_rows) {
        case 4: exl3_batch_kernel<4, 10, false><<<blks, kThr, 0, stream>>>(batch); break;
        case 8: exl3_batch_kernel<8, 10, false><<<blks, kThr, 0, stream>>>(batch); break;
        case 16: exl3_batch_kernel<16, 10, false><<<blks, kThr, 0, stream>>>(batch); break;
        default: throw std::runtime_error("Unsupported m_rows in launch_exl3_batch10");
    }
}

void launch_exl3_mma_fused(
    cudaStream_t stream,
    const Exl3LinearView& w,
    const void* x_rot,
    float* y_out,
    int K_dim,
    int N_dim,
    int m_rows
) {
    switch (m_rows) {
        case 1: dispatch_mma_fused<1>(stream, w, x_rot, y_out, K_dim, N_dim); return;
        case 2: dispatch_mma_fused<2>(stream, w, x_rot, y_out, K_dim, N_dim); return;
        case 8: dispatch_mma_fused<8>(stream, w, x_rot, y_out, K_dim, N_dim); return;
        case 16: dispatch_mma_fused<16>(stream, w, x_rot, y_out, K_dim, N_dim); return;
        default: break;
    }
    throw std::runtime_error("Unsupported m_rows in launch_exl3_mma_fused");
}

void launch_exl3_wide_batch4(cudaStream_t stream, const WideBatch<4>& batch) {
    const int blks = batch.blocks();
    if (blks > 0) exl3_wide_batch_kernel<4><<<blks, 256, 0, stream>>>(batch);
}

void launch_exl3_wide_batch1(cudaStream_t stream, const WideBatch<1>& batch) {
    const int blks = batch.blocks();
    if (blks > 0) exl3_wide_batch_kernel<1><<<blks, 256, 0, stream>>>(batch);
}

void launch_exl3_wide_batch5(cudaStream_t stream, const WideBatch<5>& batch) {
    const int blks = batch.blocks();
    if (blks > 0) exl3_wide_batch_kernel<5><<<blks, 256, 0, stream>>>(batch);
}

}
