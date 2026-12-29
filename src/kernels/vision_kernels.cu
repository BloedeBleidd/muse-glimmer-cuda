#include "vision_kernels.cuh"
#include <algorithm>
#include <cmath>

namespace mge::kernels {

namespace {

__global__ void vis_patch_embed_kernel(
    const float* __restrict__ patches,
    const float* __restrict__ wt,
    float* __restrict__ x,
    int N
) {
    __shared__ float sp[588];
    const int n = blockIdx.x;
    if (n >= N) return;
    for (int i = threadIdx.x; i < 588; i += blockDim.x) sp[i] = patches[static_cast<size_t>(n) * 588 + i];
    __syncthreads();
    for (int oc = threadIdx.x; oc < kVisH; oc += blockDim.x) {
        float acc = 0.0f;
        #pragma unroll 4
        for (int k = 0; k < 588; ++k) acc += sp[k] * wt[static_cast<size_t>(k) * kVisH + oc];
        x[static_cast<size_t>(n) * kVisH + oc] += acc;
    }
}

__global__ void vis_layernorm_bf16_kernel(
    const float* __restrict__ x,
    const uint16_t* __restrict__ w,
    const uint16_t* __restrict__ b,
    float* __restrict__ y,
    int N,
    int D,
    float eps
) {
    const int n = blockIdx.x;
    if (n >= N) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* xn = x + static_cast<size_t>(n) * D;
    float* yn = y + static_cast<size_t>(n) * D;

    float sum = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) sum += xn[d];
    sum = warp_sum(sum);
    __shared__ float sw[8];
    if (lane == 0) sw[warp] = sum;
    __syncthreads();
    if (tid == 0) {
        float mean = 0.0f;
        for (int i = 0; i < 8; ++i) mean += sw[i];
        sw[0] = mean / static_cast<float>(D);
    }
    __syncthreads();
    const float mean = sw[0];

    float var = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) {
        const float df = xn[d] - mean;
        var += df * df;
    }
    var = warp_sum(var);
    if (lane == 0) sw[warp] = var;
    __syncthreads();
    if (tid == 0) {
        float t = 0.0f;
        for (int i = 0; i < 8; ++i) t += sw[i];
        sw[0] = rsqrtf(t / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv = sw[0];

    for (int d = tid; d < D; d += blockDim.x) {
        yn[d] = (xn[d] - mean) * inv * bf16_to_f32(w[d]) + bf16_to_f32(b[d]);
    }
}

__global__ void vis_gather_rows_kernel(
    const float* __restrict__ src,
    const int32_t* __restrict__ idx,
    float* __restrict__ dst,
    int N,
    int D
) {
    const int r = blockIdx.x;
    if (r >= N) return;
    const int s = idx[r];
    const float4* sp = reinterpret_cast<const float4*>(src + static_cast<size_t>(s) * D);
    float4* dp = reinterpret_cast<float4*>(dst + static_cast<size_t>(r) * D);
    const int n4 = D >> 2;
    for (int i = threadIdx.x; i < n4; i += blockDim.x) dp[i] = sp[i];
}

__device__ __forceinline__ float exact_gelu(float v) {
    return 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
}

template <int EPILOGUE>
__global__ __launch_bounds__(256, kMmaOcc)
void vis_exl3_m16_batched_kernel(
    const half* __restrict__ x_rot,
    const uint32_t* __restrict__ trellis,
    const half* __restrict__ svh,
    const uint16_t* __restrict__ bias,
    void* __restrict__ y_out,
    int K_dim,
    int N_dim,
    int valid_rows
) {
    constexpr int M_ROWS = 16;
    constexpr int PASSES = 2;
    constexpr int C = kMmaCols;
    __shared__ __align__(8) uint32_t smem[kMmaSmemWords];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group = lane >> 2;
    const int tid4 = lane & 3;
    const int tn = (blockIdx.x * 8 + warp) * C;
    const int row0 = blockIdx.y * M_ROWS;
    if (row0 >= valid_rows) return;

    const half* xr = x_rot + static_cast<size_t>(row0) * K_dim;
    float d[C][PASSES][4] = {};
    if (tn * 16 < N_dim) {
        exl3_tiles_mma<6, false, M_ROWS, PASSES, false, C, true>(xr, trellis, smem, K_dim, N_dim, tn, 0, K_dim >> 4, d);
    }

    float* s_out = reinterpret_cast<float*>(smem);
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
        if (row0 + m < valid_rows) {
            #pragma unroll
            for (int h = 0; h < kMmaBlockN / 128; ++h) {
                const int col = blockIdx.x * kMmaBlockN + h * 128 + lane * 4;
                if (col >= N_dim) break;
                const float4 sc = load_h4(svh + col);
                const float* so = s_out + warp * kMmaBlockN + h * 128 + lane * 4;
                float v[4] = {so[0], so[1], so[2], so[3]};
                warp_hadamard_128(v);
                float4 r = make_float4(v[0] * sc.x, v[1] * sc.y, v[2] * sc.z, v[3] * sc.w);
                if constexpr (EPILOGUE != 0) {
                    if (bias) {
                        const float4 b = load_bf4(bias + col);
                        r.x += b.x;
                        r.y += b.y;
                        r.z += b.z;
                        r.w += b.w;
                    }
                }
                const size_t off = static_cast<size_t>(row0 + m) * N_dim + col;
                if constexpr (EPILOGUE == 0) {
                    *reinterpret_cast<float4*>(static_cast<float*>(y_out) + off) = r;
                } else if constexpr (EPILOGUE == 1) {
                    uint2 packed;
                    packed.x = pack_h2(r.x, r.y);
                    packed.y = pack_h2(r.z, r.w);
                    *reinterpret_cast<uint2*>(static_cast<half*>(y_out) + off) = packed;
                } else if constexpr (EPILOGUE == 2) {
                    float4* dst = reinterpret_cast<float4*>(static_cast<float*>(y_out) + off);
                    const float4 cur = *dst;
                    *dst = make_float4(cur.x + r.x, cur.y + r.y, cur.z + r.z, cur.w + r.w);
                } else {
                    *reinterpret_cast<float4*>(static_cast<float*>(y_out) + off) = make_float4(
                        exact_gelu(r.x), exact_gelu(r.y), exact_gelu(r.z), exact_gelu(r.w));
                }
            }
        }
        if constexpr (PASSES > 1) __syncthreads();
    }
}

__global__ void vis_rot_in_f16_kernel(
    const float* __restrict__ x,
    const half* __restrict__ suh,
    half* __restrict__ x_rot_h,
    int K_dim,
    int valid_rows
) {
    const int m = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const int base = blockIdx.x * 128 + lane * 4;
    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (m < valid_rows) {
        const float4 a = *reinterpret_cast<const float4*>(x + static_cast<size_t>(m) * K_dim + base);
        const float4 s = load_h4(suh + base);
        v[0] = a.x * s.x;
        v[1] = a.y * s.y;
        v[2] = a.z * s.z;
        v[3] = a.w * s.w;
        warp_hadamard_128(v);
    }
    store_xrot(x_rot_h + static_cast<size_t>(m) * K_dim, base, v);
}

__global__ void vis_rope2d_qk_f16_kernel(
    half* __restrict__ q,
    half* __restrict__ k,
    const int32_t* __restrict__ pos_w,
    const int32_t* __restrict__ pos_h,
    int N
) {
    const int n = blockIdx.x;
    const int h = blockIdx.y;
    const int i = threadIdx.x;
    if (n >= N || i >= 24) return;
    const float freq = 1.0f / powf(kVisRopeTheta, (2.0f * static_cast<float>(i)) / 48.0f);
    float sw = 0.0f, cw = 1.0f;
    float sh = 0.0f, ch = 1.0f;
    sincosf(static_cast<float>(pos_w[n]) * freq, &sw, &cw);
    sincosf(static_cast<float>(pos_h[n]) * freq, &sh, &ch);

    const size_t base = (static_cast<size_t>(n) * kVisHeads + h) * kVisHeadDim;
    auto apply = [&](half* p) {
        const float w0 = __half2float(p[i]);
        const float w1 = __half2float(p[i + 48]);
        p[i] = __float2half_rn(w0 * cw - w1 * sw);
        p[i + 48] = __float2half_rn(w1 * cw + w0 * sw);
        const float h0 = __half2float(p[24 + i]);
        const float h1 = __half2float(p[72 + i]);
        p[24 + i] = __float2half_rn(h0 * ch - h1 * sh);
        p[72 + i] = __float2half_rn(h1 * ch + h0 * sh);
    };
    apply(q + base);
    apply(k + base);
}

__global__ __launch_bounds__(128, 2)
void vis_attn_tc_f16_kernel(
    const half* __restrict__ q,
    const half* __restrict__ k,
    const half* __restrict__ v,
    float* __restrict__ out,
    const int32_t* __restrict__ win_start,
    const int32_t* __restrict__ win_end,
    int N
) {
    constexpr int kStr = 104;
    constexpr float kScale = 0.10206207261596575f;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int t4 = lane & 3;
    const int q_base = blockIdx.x * 64;
    const int h = blockIdx.y;
    if (q_base >= N) return;

    const int qi0 = q_base + warp * 16 + grp;
    const int qi1 = qi0 + 8;
    const bool v0 = (qi0 < N);
    const bool v1 = (qi1 < N);

    const int q0_j0 = (win_start && v0) ? win_start[qi0] : 0;
    const int q0_j1 = (win_end && v0) ? win_end[qi0] : N;
    const int q1_j0 = (win_start && v1) ? win_start[qi1] : 0;
    const int q1_j1 = (win_end && v1) ? win_end[qi1] : N;

    const int last_q = min(q_base + 63, N - 1);
    const int j_min = win_start ? win_start[q_base] : 0;
    const int j_max = win_end ? win_end[last_q] : N;

    uint32_t q_frag[6][4];
    #pragma unroll
    for (int kt = 0; kt < 6; ++kt) {
        const int d = kt * 16;
        if (v0) {
            const half* qp0 = q + (static_cast<size_t>(qi0) * kVisHeads + h) * kVisHeadDim + d;
            const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(qp0 + t4 * 2));
            const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(qp0 + t4 * 2 + 8));
            q_frag[kt][0] = pack_h2(f0.x * kScale, f0.y * kScale);
            q_frag[kt][2] = pack_h2(f2.x * kScale, f2.y * kScale);
        } else {
            q_frag[kt][0] = 0u;
            q_frag[kt][2] = 0u;
        }
        if (v1) {
            const half* qp1 = q + (static_cast<size_t>(qi1) * kVisHeads + h) * kVisHeadDim + d;
            const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(qp1 + t4 * 2));
            const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(qp1 + t4 * 2 + 8));
            q_frag[kt][1] = pack_h2(f1.x * kScale, f1.y * kScale);
            q_frag[kt][3] = pack_h2(f3.x * kScale, f3.y * kScale);
        } else {
            q_frag[kt][1] = 0u;
            q_frag[kt][3] = 0u;
        }
    }

    __shared__ __align__(16) half s_k[32][kStr];
    __shared__ __align__(16) half s_v[32][kStr];

    float o[12][4] = {};
    float m0 = -1e30f;
    float m1 = -1e30f;
    float l0 = 0.0f;
    float l1 = 0.0f;

    #pragma unroll 1
    for (int j_tile = j_min; j_tile < j_max; j_tile += 32) {
        #pragma unroll
        for (int idx = tid; idx < 384; idx += 128) {
            const int r = idx / 12;
            const int c8 = (idx - r * 12) * 8;
            const int gj = j_tile + r;
            uint4 kv = make_uint4(0u, 0u, 0u, 0u);
            uint4 vv = make_uint4(0u, 0u, 0u, 0u);
            if (gj < j_max) {
                const size_t off = (static_cast<size_t>(gj) * kVisHeads + h) * kVisHeadDim + c8;
                kv = *reinterpret_cast<const uint4*>(k + off);
                vv = *reinterpret_cast<const uint4*>(v + off);
            }
            *reinterpret_cast<uint4*>(&s_k[r][c8]) = kv;
            *reinterpret_cast<uint4*>(&s_v[r][c8]) = vv;
        }
        __syncthreads();

        float s[4][4] = {};
        #pragma unroll
        for (int kt = 0; kt < 6; ++kt) {
            const int d = kt * 16;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int r = nt * 8 + grp;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_k[r][d + t4 * 2]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_k[r][d + t4 * 2 + 8]);
                mma_m16n8k16_f16(
                    s[nt][0], s[nt][1], s[nt][2], s[nt][3],
                    q_frag[kt][0], q_frag[kt][1], q_frag[kt][2], q_frag[kt][3],
                    b0, b1);
            }
        }

        float rm0 = -1e30f;
        float rm1 = -1e30f;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int j0 = j_tile + nt * 8 + t4 * 2;
            const int j1 = j0 + 1;
            if (!v0 || j0 < q0_j0 || j0 >= q0_j1) s[nt][0] = -1e30f;
            if (!v0 || j1 < q0_j0 || j1 >= q0_j1) s[nt][1] = -1e30f;
            if (!v1 || j0 < q1_j0 || j0 >= q1_j1) s[nt][2] = -1e30f;
            if (!v1 || j1 < q1_j0 || j1 >= q1_j1) s[nt][3] = -1e30f;
            rm0 = fmaxf(rm0, fmaxf(s[nt][0], s[nt][1]));
            rm1 = fmaxf(rm1, fmaxf(s[nt][2], s[nt][3]));
        }
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));

        const bool has0 = (rm0 > -1e29f);
        const bool has1 = (rm1 > -1e29f);
        const float nm0 = has0 ? fmaxf(m0, rm0) : m0;
        const float nm1 = has1 ? fmaxf(m1, rm1) : m1;
        const float eo0 = (has0 && l0 > 0.0f) ? __expf(m0 - nm0) : 1.0f;
        const float eo1 = (has1 && l1 > 0.0f) ? __expf(m1 - nm1) : 1.0f;
        if (has0) { l0 *= eo0; m0 = nm0; }
        if (has1) { l1 *= eo1; m1 = nm1; }
        #pragma unroll
        for (int nv = 0; nv < 12; ++nv) {
            o[nv][0] *= eo0;
            o[nv][1] *= eo0;
            o[nv][2] *= eo1;
            o[nv][3] *= eo1;
        }

        float p[4][4];
        float rl0 = 0.0f;
        float rl1 = 0.0f;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            p[nt][0] = (has0 && s[nt][0] > -1e29f) ? __expf(s[nt][0] - nm0) : 0.0f;
            p[nt][1] = (has0 && s[nt][1] > -1e29f) ? __expf(s[nt][1] - nm0) : 0.0f;
            p[nt][2] = (has1 && s[nt][2] > -1e29f) ? __expf(s[nt][2] - nm1) : 0.0f;
            p[nt][3] = (has1 && s[nt][3] > -1e29f) ? __expf(s[nt][3] - nm1) : 0.0f;
            rl0 += p[nt][0] + p[nt][1];
            rl1 += p[nt][2] + p[nt][3];
        }
        rl0 += __shfl_xor_sync(0xffffffffu, rl0, 1);
        rl0 += __shfl_xor_sync(0xffffffffu, rl0, 2);
        rl1 += __shfl_xor_sync(0xffffffffu, rl1, 1);
        rl1 += __shfl_xor_sync(0xffffffffu, rl1, 2);
        l0 += rl0;
        l1 += rl1;

        const uint32_t pa[2][4] = {
            {
                pack_h2(p[0][0], p[0][1]),
                pack_h2(p[0][2], p[0][3]),
                pack_h2(p[1][0], p[1][1]),
                pack_h2(p[1][2], p[1][3])
            },
            {
                pack_h2(p[2][0], p[2][1]),
                pack_h2(p[2][2], p[2][3]),
                pack_h2(p[3][0], p[3][1]),
                pack_h2(p[3][2], p[3][3])
            }
        };
        #pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
            const int r0 = kt * 16 + t4 * 2;
            const int r1 = r0 + 8;
            #pragma unroll
            for (int nv = 0; nv < 12; ++nv) {
                const int dc = nv * 8 + grp;
                const half2 bh0 = __halves2half2(s_v[r0][dc], s_v[r0 + 1][dc]);
                const half2 bh1 = __halves2half2(s_v[r1][dc], s_v[r1 + 1][dc]);
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&bh0);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&bh1);
                mma_m16n8k16_f16(
                    o[nv][0], o[nv][1], o[nv][2], o[nv][3],
                    pa[kt][0], pa[kt][1], pa[kt][2], pa[kt][3],
                    b0, b1);
            }
        }
        __syncthreads();
    }

    const float inv0 = 1.0f / (l0 + 1e-12f);
    const float inv1 = 1.0f / (l1 + 1e-12f);
    if (v0) {
        float* op0 = out + (static_cast<size_t>(qi0) * kVisHeads + h) * kVisHeadDim;
        #pragma unroll
        for (int nv = 0; nv < 12; ++nv) {
            *reinterpret_cast<float2*>(op0 + nv * 8 + t4 * 2) = make_float2(o[nv][0] * inv0, o[nv][1] * inv0);
        }
    }
    if (v1) {
        float* op1 = out + (static_cast<size_t>(qi1) * kVisHeads + h) * kVisHeadDim;
        #pragma unroll
        for (int nv = 0; nv < 12; ++nv) {
            *reinterpret_cast<float2*>(op1 + nv * 8 + t4 * 2) = make_float2(o[nv][2] * inv1, o[nv][3] * inv1);
        }
    }
}

__global__ void vis_pixel_shuffle_kernel(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int gh,
    int gw
) {
    const int mgw = gw >> 1;
    const int m = blockIdx.x;
    const int by = m / mgw;
    const int bx = m % mgw;
    const float* r00 = src + static_cast<size_t>((by * 2 + 0) * gw + (bx * 2 + 0)) * kVisH;
    const float* r01 = src + static_cast<size_t>((by * 2 + 0) * gw + (bx * 2 + 1)) * kVisH;
    const float* r10 = src + static_cast<size_t>((by * 2 + 1) * gw + (bx * 2 + 0)) * kVisH;
    const float* r11 = src + static_cast<size_t>((by * 2 + 1) * gw + (bx * 2 + 1)) * kVisH;
    float4* out4 = reinterpret_cast<float4*>(dst + static_cast<size_t>(m) * kVisMergedDim);
    for (int c = threadIdx.x; c < kVisH; c += blockDim.x) {
        out4[c] = make_float4(r00[c], r01[c], r10[c], r11[c]);
    }
}

__global__ void vis_rmsnorm_to_bf16_kernel(
    const float* __restrict__ src,
    uint16_t* __restrict__ dst,
    int Nm
) {
    const int m = blockIdx.x;
    if (m >= Nm) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* sr = src + static_cast<size_t>(m) * kH;
    uint16_t* dr = dst + static_cast<size_t>(m) * kH;

    float v[26];
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 26; ++i) {
        const float x = sr[i * 256 + tid];
        v[i] = x;
        sq += x * x;
    }
    sq = warp_sum(sq);
    __shared__ float sw[8];
    if (lane == 0) sw[warp] = sq;
    __syncthreads();
    float tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) tot += sw[w];
    const float inv = rsqrtf(tot * (1.0f / static_cast<float>(kH)) + kRmsEps);
    #pragma unroll
    for (int i = 0; i < 26; ++i) {
        const uint32_t u = __float_as_uint(v[i] * inv);
        dr[i * 256 + tid] = static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
    }
}

}

void launch_vis_patch_embed(const float* patches, const float* wt, float* x, int n_patches, cudaStream_t stream) {
    vis_patch_embed_kernel<<<n_patches, 256, 0, stream>>>(patches, wt, x, n_patches);
}

void launch_vis_layernorm_bf16(
    const float* x,
    const uint16_t* w,
    const uint16_t* b,
    float* y,
    int n_rows,
    int dim,
    float eps,
    cudaStream_t stream
) {
    vis_layernorm_bf16_kernel<<<n_rows, 256, 0, stream>>>(x, w, b, y, n_rows, dim, eps);
}

void launch_vis_gather_rows(
    const float* src,
    const int32_t* idx,
    float* dst,
    int n_rows,
    int dim,
    cudaStream_t stream
) {
    vis_gather_rows_kernel<<<n_rows, 256, 0, stream>>>(src, idx, dst, n_rows, dim);
}

void launch_vis_exl3_batched(
    const VisExl3View& w,
    uint32_t* d_wstage,
    half* d_suh_stage,
    half* d_svh_stage,
    uint16_t* d_bias_stage,
    const float* d_in,
    half* d_xrot,
    size_t max_xrot_elems,
    void* d_out,
    int n_rows,
    int k_dim,
    int n_dim,
    VisEpilogue epilogue,
    cudaStream_t stream,
    bool already_staged
) {
    const uint32_t* tr = w.trellis;
    if (d_wstage) {
        if (!already_staged) {
            cudaMemcpyAsync(d_wstage, w.trellis, w.tr_bytes, cudaMemcpyHostToDevice, stream);
        }
        tr = d_wstage;
    }
    cudaMemcpyAsync(d_suh_stage, w.suh, static_cast<size_t>(k_dim) * sizeof(half), cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(d_svh_stage, w.svh, static_cast<size_t>(n_dim) * sizeof(half), cudaMemcpyHostToDevice, stream);
    const uint16_t* bias_ptr = nullptr;
    if (w.bias && d_bias_stage && epilogue != VisEpilogue::WriteF32) {
        cudaMemcpyAsync(d_bias_stage, w.bias, static_cast<size_t>(n_dim) * sizeof(uint16_t), cudaMemcpyHostToDevice, stream);
        bias_ptr = d_bias_stage;
    }

    const int grid_n = (n_dim + kMmaBlockN - 1) / kMmaBlockN;
    const int max_rows = std::max(16, static_cast<int>((max_xrot_elems / static_cast<size_t>(k_dim)) & ~static_cast<size_t>(15)));
    const size_t elem_b = (epilogue == VisEpilogue::BiasToF16) ? sizeof(half) : sizeof(float);
    for (int off = 0; off < n_rows; off += max_rows) {
        const int cn = std::min(max_rows, n_rows - off);
        const int cnp = (cn + 15) & ~15;
        vis_rot_in_f16_kernel<<<dim3(k_dim / 128, cnp), 32, 0, stream>>>(
            d_in + static_cast<size_t>(off) * k_dim, d_suh_stage, d_xrot, k_dim, cn);
        void* out_off = static_cast<uint8_t*>(d_out) + static_cast<size_t>(off) * n_dim * elem_b;
        const dim3 grid(grid_n, cnp / 16);
        switch (epilogue) {
            case VisEpilogue::WriteF32:
                vis_exl3_m16_batched_kernel<0><<<grid, 256, 0, stream>>>(
                    d_xrot, tr, d_svh_stage, nullptr, out_off, k_dim, n_dim, cn);
                break;
            case VisEpilogue::BiasToF16:
                vis_exl3_m16_batched_kernel<1><<<grid, 256, 0, stream>>>(
                    d_xrot, tr, d_svh_stage, bias_ptr, out_off, k_dim, n_dim, cn);
                break;
            case VisEpilogue::BiasResidualAddF32:
                vis_exl3_m16_batched_kernel<2><<<grid, 256, 0, stream>>>(
                    d_xrot, tr, d_svh_stage, bias_ptr, out_off, k_dim, n_dim, cn);
                break;
            case VisEpilogue::BiasGeluF32:
                vis_exl3_m16_batched_kernel<3><<<grid, 256, 0, stream>>>(
                    d_xrot, tr, d_svh_stage, bias_ptr, out_off, k_dim, n_dim, cn);
                break;
        }
    }
}

void launch_vis_rope2d_qk_f16(
    half* q,
    half* k,
    const int32_t* pos_w,
    const int32_t* pos_h,
    int n_rows,
    cudaStream_t stream
) {
    vis_rope2d_qk_f16_kernel<<<dim3(n_rows, kVisHeads), 32, 0, stream>>>(q, k, pos_w, pos_h, n_rows);
}

void launch_vis_attn_f16(
    const half* q,
    const half* k,
    const half* v,
    float* out,
    const int32_t* win_start,
    const int32_t* win_end,
    int n_rows,
    cudaStream_t stream
) {
    vis_attn_tc_f16_kernel<<<dim3((n_rows + 63) / 64, kVisHeads), 128, 0, stream>>>(
        q, k, v, out, win_start, win_end, n_rows);
}

void launch_vis_pixel_shuffle(const float* src, float* dst, int gh, int gw, cudaStream_t stream) {
    const int nm = (gh / 2) * (gw / 2);
    vis_pixel_shuffle_kernel<<<nm, 256, 0, stream>>>(src, dst, gh, gw);
}

void launch_vis_rmsnorm_to_bf16(const float* src, uint16_t* dst, int n_merged, cudaStream_t stream) {
    vis_rmsnorm_to_bf16_kernel<<<n_merged, 256, 0, stream>>>(src, dst, n_merged);
}

}
