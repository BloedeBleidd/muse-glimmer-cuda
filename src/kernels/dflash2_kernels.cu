#include "dflash2_kernels.cuh"

namespace mge::kernels {

namespace {

constexpr int kDfRotBuf = kDfH / 128;

__device__ __forceinline__ uint32_t df_i8x2_half2(uint32_t v, uint32_t sel) {
    const uint32_t u = __byte_perm(v ^ 0x80808080u, 0x64646464u, sel);
    constexpr uint32_t bias = 0xE480E480u;
    const half2 h = __hadd2(*reinterpret_cast<const half2*>(&u), *reinterpret_cast<const half2*>(&bias));
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ uint32_t df_i4x2_half2(uint32_t v) {
    const uint32_t u = 0x64006400u | (v & 0xFu) | ((v & 0xF0u) << 12);
    constexpr uint32_t bias = 0xE408E408u;
    const half2 h = __hadd2(*reinterpret_cast<const half2*>(&u), *reinterpret_cast<const half2*>(&bias));
    return *reinterpret_cast<const uint32_t*>(&h);
}

template <bool Q4, int WARPS>
__global__ __launch_bounds__(WARPS * 32, Q4 ? (512 / (WARPS * 32) > 3 ? 3 : 512 / (WARPS * 32)) : 1)
void df_q8_mma_kernel(DfQ8 W, const half* __restrict__ xh, float* __restrict__ y) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group = lane >> 2;
    const int tid4 = lane & 3;
    const int pairs = W.K >> 5;
    const int per = (pairs + WARPS - 1) / WARPS;
    const int p0 = warp * per;
    const int p1 = min(p0 + per, pairs);
    constexpr int kStep = Q4 ? 32 : 64;
    const uint2* w = static_cast<const uint2*>(W.w) + (static_cast<size_t>(blockIdx.x) * pairs + p0) * kStep + lane;
    const uint4* x = reinterpret_cast<const uint4*>(xh + static_cast<size_t>(group) * W.K + p0 * 32) + tid4;
    const size_t x_hi = static_cast<size_t>(W.K);
    float d[2][4] = {};
    if (p0 < p1) {
        uint2 wt_cur[2];
        uint2 wt_nxt[2];
        uint4 xt_cur[2];
        uint4 xt_nxt[2];
        wt_cur[0] = ldg_ef_u2(reinterpret_cast<const uint32_t*>(w));
        if constexpr (!Q4) wt_cur[1] = ldg_ef_u2(reinterpret_cast<const uint32_t*>(w + 32));
        xt_cur[0] = __ldg(x);
        xt_cur[1] = __ldg(x + x_hi);
        #pragma unroll 1
        for (int p = p0; p < p1; ++p) {
            if (p + 1 < p1) {
                w += kStep;
                x += 4;
                wt_nxt[0] = ldg_ef_u2(reinterpret_cast<const uint32_t*>(w));
                if constexpr (!Q4) wt_nxt[1] = ldg_ef_u2(reinterpret_cast<const uint32_t*>(w + 32));
                xt_nxt[0] = __ldg(x);
                xt_nxt[1] = __ldg(x + x_hi);
            }
            #pragma unroll
            for (int t = 0; t < 2; ++t) {
                uint32_t a0, a1, a2, a3;
                if constexpr (Q4) {
                    const uint32_t n = t ? wt_cur[0].y : wt_cur[0].x;
                    a0 = df_i4x2_half2(n);
                    a1 = df_i4x2_half2(n >> 8);
                    a2 = df_i4x2_half2(n >> 16);
                    a3 = df_i4x2_half2(n >> 24);
                } else {
                    a0 = df_i8x2_half2(wt_cur[t].x, 0x4140u);
                    a1 = df_i8x2_half2(wt_cur[t].x, 0x4342u);
                    a2 = df_i8x2_half2(wt_cur[t].y, 0x4140u);
                    a3 = df_i8x2_half2(wt_cur[t].y, 0x4342u);
                }
                #pragma unroll
                for (int q = 0; q < 2; ++q) {
                    mma_m16n8k16_f16(
                        d[q][0], d[q][1], d[q][2], d[q][3],
                        a0, a1, a2, a3,
                        t ? xt_cur[q].z : xt_cur[q].x,
                        t ? xt_cur[q].w : xt_cur[q].y);
                }
            }
            wt_cur[0] = wt_nxt[0];
            if constexpr (!Q4) wt_cur[1] = wt_nxt[1];
            xt_cur[0] = xt_nxt[0];
            xt_cur[1] = xt_nxt[1];
        }
    }
    __shared__ float4 part[2][WARPS][32];
    #pragma unroll
    for (int q = 0; q < 2; ++q) {
        part[q][warp][lane] = make_float4(d[q][0], d[q][1], d[q][2], d[q][3]);
    }
    __syncthreads();
    if (warp < 2) {
        float4 a = part[warp][0][lane];
        #pragma unroll
        for (int i = 1; i < WARPS; ++i) {
            const float4 b = part[warp][i][lane];
            a.x += b.x;
            a.y += b.y;
            a.z += b.z;
            a.w += b.w;
        }
        const int r0 = blockIdx.x * 16 + group;
        const int r1 = r0 + 8;
        const int m = warp * 8 + tid4 * 2;
        const float s0 = W.sc[r0];
        const float s1 = W.sc[r1];
        y[static_cast<size_t>(m) * W.N + r0] = a.x * s0;
        y[static_cast<size_t>(m + 1) * W.N + r0] = a.y * s0;
        y[static_cast<size_t>(m) * W.N + r1] = a.z * s1;
        y[static_cast<size_t>(m + 1) * W.N + r1] = a.w * s1;
    }
}

__global__ void df_embed_kernel(
    const uint16_t* __restrict__ embd_mapped,
    const uint16_t* __restrict__ mask_emb,
    const int32_t* __restrict__ anchor,
    float* __restrict__ h
) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    const int r = blockIdx.y;
    h[static_cast<size_t>(r) * kDfH + c] =
        bf16_to_f32(r ? mask_emb[c] : embd_mapped[static_cast<size_t>(*anchor) * kDfH + c]);
}

__device__ __forceinline__ float4 df_conv4(
    const float4& cur, const float4& prev, const float* coef, const float* base, int r, int col, int side
) {
    const float* d = coef + static_cast<size_t>(r) * kDfCoef + side * 2 * kDfGroups + (col >> 4);
    const float4 b0 = *reinterpret_cast<const float4*>(base + static_cast<size_t>(side) * 2 * kDfH + col);
    const float4 b1 = *reinterpret_cast<const float4*>(base + static_cast<size_t>(side * 2 + 1) * kDfH + col);
    const float d0 = d[0];
    const float d1 = d[kDfGroups];
    return make_float4(
        (b0.x + d0) * cur.x + (b1.x + d1) * prev.x,
        (b0.y + d0) * cur.y + (b1.y + d1) * prev.y,
        (b0.z + d0) * cur.z + (b1.z + d1) * prev.z,
        (b0.w + d0) * cur.w + (b1.w + d1) * prev.w);
}

__device__ __forceinline__ float df_inv_rms(float ss) {
    __shared__ float sw[13];
    ss = warp_sum(ss);
    if ((threadIdx.x & 31) == 0) sw[threadIdx.x >> 5] = ss;
    __syncthreads();
    float tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < 13; ++w) tot += sw[w];
    return rsqrtf(tot * (1.0f / static_cast<float>(kDfH)) + kDfEps);
}

template <bool HAS_SUB>
__global__ __launch_bounds__(kResThreads)
void df_step_kernel(DfStepArgs a) {
    const int r = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    auto col = [&](int g) { return (warp * 4 + g) * 128 + lane * 4; };
    float4 h[4];
    float ss = 0.0f;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        float4* hp = reinterpret_cast<float4*>(a.h + static_cast<size_t>(r) * kDfH + col(g));
        h[g] = *hp;
        if constexpr (HAS_SUB) {
            float v[4];
            float u[4] = {};
            reduce_rot_out(a.part, a.svh, a.split, kDfB, kDfH, r, col(g), v);
            if (r > 0) reduce_rot_out(a.part, a.svh, a.split, kDfB, kDfH, r - 1, col(g), u);
            const float4 y = df_conv4(
                make_float4(v[0], v[1], v[2], v[3]),
                make_float4(u[0], u[1], u[2], u[3]),
                a.coef, a.base, r, col(g), 1);
            h[g].x += y.x;
            h[g].y += y.y;
            h[g].z += y.z;
            h[g].w += y.w;
            *hp = h[g];
        }
        ss += h[g].x * h[g].x + h[g].y * h[g].y + h[g].z * h[g].z + h[g].w * h[g].w;
    }
    const float s = df_inv_rms(ss);
    float v[4][4];
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const float4 w = *reinterpret_cast<const float4*>(a.w + col(g));
        v[g][0] = h[g].x * s * w.x;
        v[g][1] = h[g].y * s * w.y;
        v[g][2] = h[g].z * s * w.z;
        v[g][3] = h[g].w * s * w.w;
        *reinterpret_cast<float4*>(a.x + static_cast<size_t>(r) * kDfH + col(g)) =
            make_float4(v[g][0], v[g][1], v[g][2], v[g][3]);
        store_xrot(a.xh + static_cast<size_t>(r) * kDfH, col(g), v[g]);
    }
    if (a.head_xq && r > 0) {
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const float4 su = load_h4(a.head_suh + col(g));
            v[g][0] *= su.x;
            v[g][1] *= su.y;
            v[g][2] *= su.z;
            v[g][3] *= su.w;
            warp_hadamard_128(v[g]);
        }
        __shared__ float cm[kDfH / 128];
        put_row_q8<kDfH / 128, 4>(v, warp * 4, cm, a.head_xq, a.head_xs, r - 1);
    }
}

template <int N_ROT>
__global__ __launch_bounds__(256)
void df_conv_rot_kernel(DfConvRotArgs<N_ROT> a) {
    __shared__ __align__(16) float buf[kDfRotBuf * 128];
    const int r = blockIdx.y;
    const int i = blockIdx.x / a.split;
    const int lane = threadIdx.x & 31;
    const half* suh = a.suh[0];
    int8_t* xq = a.xq[0];
    float* xs = a.xs[0];
    if constexpr (N_ROT > 1) {
        if (i == 1) { suh = a.suh[1]; xq = a.xq[1]; xs = a.xs[1]; }
    }
    if constexpr (N_ROT > 2) {
        if (i == 2) { suh = a.suh[2]; xq = a.xq[2]; xs = a.xs[2]; }
    }
    put_split_q8([&](int c, float (&v)[4]) {
        const int col = c * 128 + lane * 4;
        const float4* xr = reinterpret_cast<const float4*>(a.x + static_cast<size_t>(r) * kDfH + col);
        const float4 cur = *xr;
        const float4 prev = r ? *(xr - kDfH / 4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float4 su = load_h4(suh + col);
        const float4 y = df_conv4(cur, prev, a.coef, a.base, r, col, 0);
        v[0] = y.x * su.x;
        v[1] = y.y * su.y;
        v[2] = y.z * su.z;
        v[3] = y.w * su.w;
        warp_hadamard_128(v);
    }, kDfH / 128, blockIdx.x % a.split, a.split, buf, xq, xs, kDfB, r);
}

__global__ __launch_bounds__(256)
void df_swiglu_rot_kernel(
    const float* __restrict__ gate_part,
    const float* __restrict__ up_part,
    const half* __restrict__ gate_svh,
    const half* __restrict__ up_svh,
    const half* __restrict__ down_suh,
    int8_t* __restrict__ xq,
    float* __restrict__ xs,
    int split_in,
    int split_out
) {
    __shared__ __align__(16) float buf[kDfRotBuf * 128];
    const int r = blockIdx.y;
    const int lane = threadIdx.x & 31;
    put_split_q8([&](int c, float (&v)[4]) {
        const int col = c * 128 + lane * 4;
        float g[4];
        reduce_rot_out(gate_part, gate_svh, split_in, kDfB, kDfI, r, col, g);
        reduce_rot_out(up_part, up_svh, split_in, kDfB, kDfI, r, col, v);
        const float4 su = load_h4(down_suh + col);
        v[0] *= g[0] / (1.0f + expf(-g[0])) * su.x;
        v[1] *= g[1] / (1.0f + expf(-g[1])) * su.y;
        v[2] *= g[2] / (1.0f + expf(-g[2])) * su.z;
        v[3] *= g[3] / (1.0f + expf(-g[3])) * su.w;
        warp_hadamard_128(v);
    }, kDfI / 128, blockIdx.x, split_out, buf, xq, xs, kDfB, r);
}

__device__ __forceinline__ void df_norm_rope(
    float (&v)[4], const float* __restrict__ w, int pos, const double* __restrict__ d_inv_freq
) {
    const int lane = threadIdx.x & 31;
    const float ss = warp_sum(v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3]);
    const float s = rsqrtf(ss * (1.0f / static_cast<float>(kDfD)) + kDfEps);
    #pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= s * w[lane * 4 + j];
    constexpr double kTwoPi = 6.283185307179586476925286766559;
    const int base_pair = (lane & 15) * 4;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float peer = __shfl_xor_sync(0xffffffffu, v[j], 16);
        const double ang = fmod(static_cast<double>(pos) * __ldg(d_inv_freq + base_pair + j), kTwoPi);
        float sn = 0.0f;
        float cs = 1.0f;
        sincosf(static_cast<float>(ang), &sn, &cs);
        v[j] = v[j] * cs + (lane >= 16 ? peer : -peer) * sn;
    }
}

__device__ __forceinline__ void df_store_q8(
    const DfKvRing& ring, int side, int slot, int head, const float (&v)[4]
) {
    const int lane = threadIdx.x & 31;
    float mx = amax4(v);
    #pragma unroll
    for (int o = 4; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    const half hs = __float2half_rn(mx * (1.0f / 127.0f));
    const float sc = __half2float(hs);
    const float inv = sc > 0.0f ? (1.0f / sc) : 0.0f;
    if ((lane & 7) == 0) ring.sc(side, slot, head)[lane >> 3] = hs;
    uint32_t w = 0u;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        w |= static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v[j] * inv))) & 255) << (j * 8);
    }
    reinterpret_cast<uint32_t*>(ring.q(side, slot, head))[lane] = w;
}

__device__ __forceinline__ void df_put_kv(
    const DfKvArgs& a, int split, int rows, int r, int head, int pos, const double* __restrict__ d_inv_freq
) {
    const int col = head * kDfD + (threadIdx.x & 31) * 4;
    const int slot = pos % kDfRing;
    float v[4];
    reduce_rot_out(a.pk, a.svk, split, rows, kDfKvDim, r, col, v);
    df_norm_rope(v, a.kn, pos, d_inv_freq);
    df_store_q8(a.ring, 0, slot, head, v);
    reduce_rot_out(a.pv, a.svv, split, rows, kDfKvDim, r, col, v);
    df_store_q8(a.ring, 1, slot, head, v);
}

__global__ __launch_bounds__(32)
void df_qkv_prep_kernel(
    const float* __restrict__ pq,
    const half* __restrict__ svq,
    const float* __restrict__ qn,
    float* __restrict__ q_out,
    DfKvArgs kv,
    int split,
    const int32_t* __restrict__ d_pos,
    const double* __restrict__ d_inv_freq
) {
    const int r = blockIdx.y;
    const int head = blockIdx.x;
    const int pos = *d_pos + r;
    if (head >= kDfHeads) {
        df_put_kv(kv, split, kDfB, r, head - kDfHeads, pos, d_inv_freq);
        return;
    }
    const int col = head * kDfD + (threadIdx.x & 31) * 4;
    float v[4];
    reduce_rot_out(pq, svq, split, kDfB, kDfQDim, r, col, v);
    df_norm_rope(v, qn, pos, d_inv_freq);
    *reinterpret_cast<float4*>(q_out + static_cast<size_t>(r) * kDfQDim + col) =
        make_float4(v[0], v[1], v[2], v[3]);
}

__global__ __launch_bounds__(kResThreads)
void df_ctx_rot_kernel(DfCtxRotArgs a) {
    const int r = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (r >= *a.valid_rows) return;
    auto col = [&](int g) { return (warp * 4 + g) * 128 + lane * 4; };
    float y[4][4];
    float ss = 0.0f;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        reduce_rot_out(a.part, a.svh, a.split, a.rows, kDfH, r, col(g), y[g]);
        ss += y[g][0] * y[g][0] + y[g][1] * y[g][1] + y[g][2] * y[g][2] + y[g][3] * y[g][3];
    }
    const float s = df_inv_rms(ss);
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const float4 w = *reinterpret_cast<const float4*>(a.w + col(g));
        y[g][0] *= s * w.x;
        y[g][1] *= s * w.y;
        y[g][2] *= s * w.z;
        y[g][3] *= s * w.w;
    }
    #pragma unroll
    for (int i = 0; i < 2 * kDfLayers; ++i) {
        const half* suh_i = a.suh[i];
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const float4 su = load_h4(suh_i + col(g));
            float v[4] = {y[g][0] * su.x, y[g][1] * su.y, y[g][2] * su.z, y[g][3] * su.w};
            warp_hadamard_128(v);
            store_xrot(a.rot + (static_cast<size_t>(i) * a.rows + r) * kDfH, col(g), v);
        }
    }
}

__global__ __launch_bounds__(kResThreads)
void df_ctx_rot_q8_kernel(DfCtxRotQ8Args a) {
    const int r = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (r >= *a.valid_rows) return;
    auto col = [&](int g) { return (warp * 4 + g) * 128 + lane * 4; };
    float y[4][4];
    float ss = 0.0f;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        reduce_rot_out(a.part, a.svh, 1, kWideM, kDfH, r, col(g), y[g]);
        ss += y[g][0] * y[g][0] + y[g][1] * y[g][1] + y[g][2] * y[g][2] + y[g][3] * y[g][3];
    }
    const float s = df_inv_rms(ss);
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const float4 w = *reinterpret_cast<const float4*>(a.w + col(g));
        y[g][0] *= s * w.x;
        y[g][1] *= s * w.y;
        y[g][2] *= s * w.z;
        y[g][3] *= s * w.w;
    }
    __shared__ float sm[kDfLayers][13];
    #pragma unroll 1
    for (int i = 0; i < kDfLayers; ++i) {
        float v[4][4];
        float mx = 0.0f;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const float4 su = load_h4(a.suh[i] + col(g));
            v[g][0] = y[g][0] * su.x;
            v[g][1] = y[g][1] * su.y;
            v[g][2] = y[g][2] * su.z;
            v[g][3] = y[g][3] * su.w;
            warp_hadamard_128(v[g]);
            mx = fmaxf(mx, amax4(v[g]));
        }
        mx = warp_max(mx);
        if (lane == 0) sm[i][warp] = mx;
        __syncthreads();
        float rm = 0.0f;
        #pragma unroll
        for (int k = 0; k < 13; ++k) rm = fmaxf(rm, sm[i][k]);
        const float iq = 1.0f / q8_seg_scale(mx, rm);
        if (lane == 0) put_q8_scales(a.xs[i], 13, r, warp, sm[i], rm);
        #pragma unroll
        for (int g = 0; g < 4; ++g) put_q8(a.xq[i] + static_cast<size_t>(r) * kDfH, col(g), v[g], iq);
    }
}

__global__ __launch_bounds__(32)
void df_ctx_store_kernel(
    DfCtxKvArgs a,
    int split,
    int rows,
    const int32_t* __restrict__ d_pos,
    const int* __restrict__ valid_rows,
    const double* __restrict__ d_inv_freq
) {
    const int r = blockIdx.y;
    if (r < *valid_rows) {
        df_put_kv(a.l[blockIdx.z], split, rows, r, blockIdx.x, *d_pos + r, d_inv_freq);
    }
}

__global__ __launch_bounds__(128, 4)
void df_attn8_kernel(
    const float* __restrict__ q,
    DfKvRing ring,
    float* __restrict__ part_o,
    float* __restrict__ part_ml,
    const int32_t* __restrict__ d_pos,
    const int32_t* __restrict__ d_min_pos
) {
    const int split = blockIdx.x % kDfAttnSplit;
    const int kh = blockIdx.x / kDfAttnSplit;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int grp = lane >> 2;
    const int t4 = lane & 3;

    const int pos = *d_pos;
    const int last = pos + kDfB - 1;
    const int lo = max(max(*d_min_pos, pos - (kDfWindow - 1)), 0);
    constexpr float kScale = 0.08838834764831845f;
    constexpr float kLogP = 6.931471805599453f;

    const int r0 = warp * 4 + (grp >> 2);
    const int r1 = r0 + 2;
    const int h0 = kh * 4 + (grp & 3);
    const int qp0 = pos + r0;
    const int qp1 = pos + r1;

    uint32_t qf[8][2];
    float qs[4][2];
    {
        const float* qa0 = q + static_cast<size_t>(r0) * kDfQDim + h0 * kDfD + t4 * 4;
        const float* qa1 = q + static_cast<size_t>(r1) * kDfQDim + h0 * kDfD + t4 * 4;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            #pragma unroll
            for (int ri = 0; ri < 2; ++ri) {
                const float* qp = ri ? qa1 : qa0;
                const float4 x = *reinterpret_cast<const float4*>(qp + g * 32);
                const float4 y = *reinterpret_cast<const float4*>(qp + g * 32 + 16);
                const float u[4] = {x.x, x.y, x.z, x.w};
                const float w[4] = {y.x, y.y, y.z, y.w};
                float mx = fmaxf(amax4(u), amax4(w));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
                mx = fmaxf(fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2)), 1e-12f);
                qs[g][ri] = mx * (kScale / 127.0f);
                const float iq = 127.0f / mx;
                uint32_t pu = 0u;
                uint32_t pw = 0u;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    pu |= static_cast<uint32_t>(__float2int_rn(u[i] * iq) & 255) << (i * 8);
                    pw |= static_cast<uint32_t>(__float2int_rn(w[i] * iq) & 255) << (i * 8);
                }
                qf[g * 2][ri] = pu;
                qf[g * 2 + 1][ri] = pw;
            }
        }
    }

    __shared__ __align__(8) uint32_t s_k[16][34];
    __shared__ __align__(8) uint32_t s_v[128][9];
    __shared__ __align__(16) float s_ks[16][4];

    float o[16][4] = {};
    float mx0 = -1e30f;
    float mx1 = -1e30f;
    float l0 = 0.0f;
    float l1 = 0.0f;

    const int ki = warp * 4 + (lane >> 3);
    const int wg = lane & 7;
    const int tile_end = last >> 4;
    int t0 = lo >> 4;
    t0 += (split - t0 % kDfAttnSplit + kDfAttnSplit) % kDfAttnSplit;

    for (int tile = t0; tile <= tile_end; tile += kDfAttnSplit) {
        const int p = tile * 16 + ki;
        uint4 rk = make_uint4(0, 0, 0, 0);
        uint4 rv = make_uint4(0, 0, 0, 0);
        float ksc = 0.0f;
        float vsc = 0.0f;
        if (p >= lo && p <= last) {
            const int slot = p % kDfRing;
            rk = __ldg(reinterpret_cast<const uint4*>(ring.q(0, slot, kh) + wg * 16));
            rv = __ldg(reinterpret_cast<const uint4*>(ring.q(1, slot, kh) + wg * 16));
            ksc = __half2float(__ldg(ring.sc(0, slot, kh) + (wg >> 1)));
            vsc = __half2float(__ldg(ring.sc(1, slot, kh) + (wg >> 1)));
        }
        s_k[ki][wg * 4 + 0] = rk.x;
        s_k[ki][wg * 4 + 1] = rk.y;
        s_k[ki][wg * 4 + 2] = rk.z;
        s_k[ki][wg * 4 + 3] = rk.w;
        if ((wg & 1) == 0) s_ks[ki][wg >> 1] = ksc;

        const uint32_t rw[4] = {rv.x, rv.y, rv.z, rv.w};
        const bool odd = (ki & 1) != 0;
        const int pair = ki >> 1;
        #pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            #pragma unroll
            for (int bi = 0; bi < 4; ++bi) {
                const float fv = static_cast<float>(static_cast<int>(static_cast<int8_t>((rw[wi] >> (bi * 8)) & 255u))) * vsc;
                const float peer = __shfl_xor_sync(0xffffffffu, fv, 8);
                if (!odd) {
                    const half2 h = __floats2half2_rn(fv, peer);
                    s_v[wg * 16 + wi * 4 + bi][pair] = *reinterpret_cast<const uint32_t*>(&h);
                }
            }
        }
        __syncthreads();

        float s[2][4] = {};
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            const int k0 = n * 8 + t4 * 2;
            const int k1 = k0 + 1;
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                const uint32_t bx = s_k[n * 8 + grp][g * 8 + t4];
                const uint32_t by = s_k[n * 8 + grp][g * 8 + 4 + t4];
                int d[4] = {};
                mma_m16n8k32_s8(d, qf[g * 2][0], qf[g * 2][1], qf[g * 2 + 1][0], qf[g * 2 + 1][1], bx, by);
                const float ks0 = s_ks[k0][g];
                const float ks1 = s_ks[k1][g];
                s[n][0] += static_cast<float>(d[0]) * qs[g][0] * ks0;
                s[n][1] += static_cast<float>(d[1]) * qs[g][0] * ks1;
                s[n][2] += static_cast<float>(d[2]) * qs[g][1] * ks0;
                s[n][3] += static_cast<float>(d[3]) * qs[g][1] * ks1;
            }
        }
        const int p0 = tile * 16;
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int pk = p0 + n * 8 + t4 * 2 + i;
                if (pk < lo || pk > last || pk <= qp0 - kDfWindow) s[n][i] = -3e30f;
                if (pk < lo || pk > last || pk <= qp1 - kDfWindow) s[n][i + 2] = -3e30f;
            }
        }
        float m0 = fmaxf(fmaxf(s[0][0], s[0][1]), fmaxf(s[1][0], s[1][1]));
        float m1 = fmaxf(fmaxf(s[0][2], s[0][3]), fmaxf(s[1][2], s[1][3]));
        #pragma unroll
        for (int x = 1; x <= 2; x <<= 1) {
            m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, x));
            m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, x));
        }
        if (__any_sync(0xffffffffu, m0 > mx0 || m1 > mx1)) {
            const float f0 = m0 > mx0 ? expf(mx0 - m0) : 1.0f;
            const float f1 = m1 > mx1 ? expf(mx1 - m1) : 1.0f;
            #pragma unroll
            for (int n = 0; n < 16; ++n) {
                o[n][0] *= f0;
                o[n][1] *= f0;
                o[n][2] *= f1;
                o[n][3] *= f1;
            }
            l0 *= f0;
            l1 *= f1;
            mx0 = fmaxf(mx0, m0);
            mx1 = fmaxf(mx1, m1);
        }
        uint32_t pa[4];
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            const float e0 = expf(s[n][0] - mx0 + kLogP);
            const float e1 = expf(s[n][1] - mx0 + kLogP);
            const float e2 = expf(s[n][2] - mx1 + kLogP);
            const float e3 = expf(s[n][3] - mx1 + kLogP);
            l0 += e0 + e1;
            l1 += e2 + e3;
            pa[n * 2] = pack_h2(e0, e1);
            pa[n * 2 + 1] = pack_h2(e2, e3);
        }
        #pragma unroll
        for (int n = 0; n < 16; ++n) {
            const int dcol = n * 8 + grp;
            const uint32_t bx = s_v[dcol][t4];
            const uint32_t by = s_v[dcol][t4 + 4];
            mma_m16n8k16_f16(o[n][0], o[n][1], o[n][2], o[n][3], pa[0], pa[1], pa[2], pa[3], bx, by);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int x = 1; x <= 2; x <<= 1) {
        l0 += __shfl_xor_sync(0xffffffffu, l0, x);
        l1 += __shfl_xor_sync(0xffffffffu, l1, x);
    }
    const size_t at0 = (static_cast<size_t>(r0) * kDfHeads + h0) * kDfAttnSplit + split;
    const size_t at1 = (static_cast<size_t>(r1) * kDfHeads + h0) * kDfAttnSplit + split;
    float2* p0 = reinterpret_cast<float2*>(part_o + at0 * kDfD) + t4;
    float2* p1 = reinterpret_cast<float2*>(part_o + at1 * kDfD) + t4;
    #pragma unroll
    for (int n = 0; n < 16; ++n) {
        p0[n * 4] = make_float2(o[n][0], o[n][1]);
        p1[n * 4] = make_float2(o[n][2], o[n][3]);
    }
    if (t4 == 0) {
        *reinterpret_cast<float2*>(part_ml + at0 * 2) = make_float2(mx0, l0);
        *reinterpret_cast<float2*>(part_ml + at1 * 2) = make_float2(mx1, l1);
    }
}

__global__ __launch_bounds__(256)
void df_attn_merge_rot_kernel(
    const float* __restrict__ part_o,
    const float* __restrict__ part_ml,
    const half* __restrict__ o_suh,
    int8_t* __restrict__ xq,
    float* __restrict__ xs,
    int split
) {
    __shared__ __align__(16) float buf[kDfRotBuf * 128];
    const int r = blockIdx.y;
    const int lane = threadIdx.x & 31;
    put_split_q8([&](int h, float (&v)[4]) {
        const float4 o = merge_attn_splits(
            part_o, part_ml, (static_cast<size_t>(r) * kDfHeads + h) * kDfAttnSplit, kDfAttnSplit);
        const float4 su = load_h4(o_suh + h * kDfD + lane * 4);
        v[0] = o.x * su.x;
        v[1] = o.y * su.y;
        v[2] = o.z * su.z;
        v[3] = o.w * su.w;
        warp_hadamard_128(v);
    }, kDfHeads, blockIdx.x, split, buf, xq, xs, kDfB, r);
}

__global__ void df_gather_kernel(
    const int32_t* __restrict__ cand,
    const uint16_t* __restrict__ pred,
    const uint16_t* __restrict__ succ,
    uint16_t* __restrict__ rows
) {
    const int side = blockIdx.x & 1;
    const int s = blockIdx.x >> 1;
    const int c = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const uint16_t* src = (side ? pred : succ) + static_cast<size_t>(cand[s * kDfTop + c]) * kDfRank;
    reinterpret_cast<uint4*>(rows + static_cast<size_t>((side * kDfSlots + s) * kDfTop + c) * kDfRank)[lane] =
        reinterpret_cast<const uint4*>(src)[lane];
}

__device__ __forceinline__ float df_uniform(uint64_t seed, int i) {
    uint64_t z = seed + static_cast<uint64_t>(i + 1) * 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return static_cast<float>(static_cast<uint32_t>((z ^ (z >> 31)) >> 40)) * (1.0f / 16777216.0f);
}

__global__ __launch_bounds__(512)
void df_tree_kernel(
    const int32_t* __restrict__ cand,
    const float* __restrict__ val,
    const float* __restrict__ hproj,
    const uint16_t* __restrict__ pred,
    const uint16_t* __restrict__ rows,
    const DraftControl* __restrict__ ctl,
    int32_t* __restrict__ toks,
    SpecTree* __restrict__ tree,
    DraftHostOut* __restrict__ out
) {
    constexpr int N = kMaxVer;
    __shared__ float key[kDfRank];
    __shared__ float score[kDfTop];
    __shared__ float front[N * kDfTop];
    __shared__ float bv[N * kDfTop / 32];
    __shared__ float np[N];
    __shared__ int bi[N * kDfTop / 32];
    __shared__ int depth[N];
    __shared__ int row_of[N];
    __shared__ float qw[N][kDfTop];
    __shared__ float opt[N];
    __shared__ uint8_t anc[N][kTreeDepth];
    const int tid = threadIdx.x;
    const int c = tid >> 5;
    const int lane = tid & 31;
    const float beta = ctl->beta;
    const float q_beta = ctl->q_beta;
    const bool sampled = q_beta > 0.0f;
    if (tid == 0) {
        depth[0] = 0;
        row_of[0] = -1;
        np[0] = 1.0f;
        out->toks[0] = toks[0];
        out->prob[0] = 1.0f;
        out->pick[0] = 0;
    }
    if (tid < kDfSlots * kDfTop) {
        out->cand[tid / kDfTop][tid % kDfTop] = cand[tid];
    }
    auto option = [&](int n) {
        float w = 0.0f;
        float e = 0.0f;
        #pragma unroll
        for (int k = 0; k < kDfTop; ++k) {
            w += qw[n][k];
            e += qw[n][k] * front[n * kDfTop + k];
        }
        return w > 0.0f ? (np[n] * e / w) : -1.0f;
    };
    if (tid < kTreeDepth) anc[0][tid] = 0;
    __syncthreads();
    #pragma unroll 1
    for (int n = 0;; ++n) {
        const int d = depth[n];
        if (tid < kTreeDepth) {
            tree->anc[n][tid] = anc[n][tid];
            out->tree.anc[n][tid] = anc[n][tid];
        }
        if (tid == 0) {
            tree->depth[n] = d;
            out->tree.depth[n] = d;
        }
        if (n == N - 1) break;
        if (d < kDfSlots) {
            const uint16_t* pr = row_of[n] < 0
                ? (pred + static_cast<size_t>(toks[0]) * kDfRank)
                : (rows + static_cast<size_t>(kDfSlots * kDfTop + row_of[n]) * kDfRank);
            if (tid < kDfRank) {
                key[tid] = bf16_to_f32(pr[tid]) * hproj[static_cast<size_t>(d + 1) * kDfRank + tid];
            }
            const uint4 w = reinterpret_cast<const uint4*>(
                rows + static_cast<size_t>(d * kDfTop + c) * kDfRank)[lane];
            __syncthreads();
            const uint32_t wp[4] = {w.x, w.y, w.z, w.w};
            float dot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                dot += bf16_to_f32(static_cast<uint16_t>(wp[i] & 0xFFFFu)) * key[lane * 8 + 2 * i] +
                       bf16_to_f32(static_cast<uint16_t>(wp[i] >> 16)) * key[lane * 8 + 2 * i + 1];
            }
            dot = warp_sum(dot);
            if (lane == 0) {
                const float u = val[d * kDfTop + c];
                score[c] = kSoftcap * tanhf((u + dot) * (kOutMult / kSoftcap));
            }
            __syncthreads();
            if (tid < kDfTop) {
                const float bd = fmaxf(0.1f, beta);
                int b = 0;
                #pragma unroll
                for (int i = 1; i < kDfTop; ++i) {
                    if (score[i] > score[b]) b = i;
                }
                float sum = 0.0f;
                #pragma unroll
                for (int i = 0; i < kDfTop; ++i) sum += expf(bd * (score[i] - score[b]));
                const float pc = expf(bd * (score[tid] - score[b])) / sum;
                front[n * kDfTop + tid] = sampled ? pc : (np[n] * pc);
                if (sampled) out->q[n][tid] = qw[n][tid] = expf(q_beta * (score[tid] - score[b]));
            }
        } else if (tid < kDfTop) {
            front[n * kDfTop + tid] = -1.0f;
            qw[n][tid] = 0.0f;
        }
        __syncthreads();
        if (sampled) {
            if (tid == 0) {
                opt[n] = option(n);
                int u = 0;
                for (int i = 1; i <= n; ++i) {
                    if (opt[i] > opt[u]) u = i;
                }
                float w = 0.0f;
                #pragma unroll
                for (int k = 0; k < kDfTop; ++k) w += qw[u][k];
                float r = df_uniform(ctl->seed, n) * w;
                int k = -1;
                for (int i = 0; i < kDfTop; ++i) {
                    if (qw[u][i] <= 0.0f) continue;
                    k = i;
                    if (r < qw[u][i]) break;
                    r -= qw[u][i];
                }
                const int du = depth[u];
                const int tok = cand[du * kDfTop + k];
                out->prob[n + 1] = opt[u];
                out->pick[n + 1] = static_cast<uint8_t>(k);
                out->toks[n + 1] = toks[n + 1] = tok;
                depth[n + 1] = du + 1;
                row_of[n + 1] = du * kDfTop + k;
                np[n + 1] = np[u] * front[u * kDfTop + k];
                for (int j = 0; j < kTreeDepth; ++j) {
                    anc[n + 1][j] = j <= du ? anc[u][j] : static_cast<uint8_t>(n + 1);
                }
                qw[u][k] = 0.0f;
                opt[u] = option(u);
            }
            __syncthreads();
            continue;
        }
        if (tid < N * kDfTop) {
            float v = tid < (n + 1) * kDfTop ? front[tid] : -2.0f;
            int i = tid;
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float pv = __shfl_xor_sync(0xffffffffu, v, o);
                const int pi = __shfl_xor_sync(0xffffffffu, i, o);
                if (pv > v || (pv == v && pi < i)) {
                    v = pv;
                    i = pi;
                }
            }
            if (lane == 0) {
                bv[c] = v;
                bi[c] = i;
            }
        }
        __syncthreads();
        if (tid == 0) {
            int b = 0;
            #pragma unroll
            for (int i = 1; i < N * kDfTop / 32; ++i) {
                if (bv[i] > bv[b]) b = i;
            }
            const int at = bi[b];
            const int u = at / kDfTop;
            const int k = at % kDfTop;
            const int du = depth[u];
            front[at] = -1.0f;
            depth[n + 1] = du + 1;
            row_of[n + 1] = du * kDfTop + k;
            np[n + 1] = bv[b];
            out->prob[n + 1] = bv[b];
            out->toks[n + 1] = toks[n + 1] = cand[du * kDfTop + k];
            for (int j = 0; j < kTreeDepth; ++j) {
                anc[n + 1][j] = j <= du ? anc[u][j] : static_cast<uint8_t>(n + 1);
            }
        }
        __syncthreads();
    }
}

}

void launch_df_q8_mma(const DfQ8& w, const half* xh, float* y, bool q4, cudaStream_t stream) {
    if (q4) {
        df_q8_mma_kernel<true, 8><<<w.N / 16, 256, 0, stream>>>(w, xh, y);
    } else {
        df_q8_mma_kernel<false, 16><<<w.N / 16, 512, 0, stream>>>(w, xh, y);
    }
}

void launch_df_embed(
    const uint16_t* embd_mapped,
    const uint16_t* mask_emb,
    const int32_t* anchor,
    float* h,
    cudaStream_t stream
) {
    df_embed_kernel<<<dim3(kDfH / 256, kDfB), 256, 0, stream>>>(embd_mapped, mask_emb, anchor, h);
}

void launch_df_step(const DfStepArgs& args, bool has_sub, cudaStream_t stream) {
    if (has_sub) df_step_kernel<true><<<kDfB, kResThreads, 0, stream>>>(args);
    else df_step_kernel<false><<<kDfB, kResThreads, 0, stream>>>(args);
}

void launch_df_conv_rot2(const DfConvRotArgs<2>& args, cudaStream_t stream) {
    df_conv_rot_kernel<2><<<dim3(2 * args.split, kDfB), 256, 0, stream>>>(args);
}

void launch_df_conv_rot3(const DfConvRotArgs<3>& args, cudaStream_t stream) {
    df_conv_rot_kernel<3><<<dim3(3 * args.split, kDfB), 256, 0, stream>>>(args);
}

void launch_df_swiglu_rot(
    const float* gate_part,
    const float* up_part,
    const half* gate_svh,
    const half* up_svh,
    const half* down_suh,
    int8_t* xq,
    float* xs,
    int split_in,
    int split_out,
    cudaStream_t stream
) {
    df_swiglu_rot_kernel<<<dim3(split_out, kDfB), 256, 0, stream>>>(
        gate_part, up_part, gate_svh, up_svh, down_suh, xq, xs, split_in, split_out);
}

void launch_df_qkv_prep(
    const float* pq,
    const half* svq,
    const float* qn,
    float* q_out,
    const DfKvArgs& kv,
    int split,
    const int32_t* d_pos,
    const double* d_inv_freq,
    cudaStream_t stream
) {
    df_qkv_prep_kernel<<<dim3(kDfHeads + kDfKv, kDfB), 32, 0, stream>>>(
        pq, svq, qn, q_out, kv, split, d_pos, d_inv_freq);
}

void launch_df_ctx_rot(const DfCtxRotArgs& args, cudaStream_t stream) {
    df_ctx_rot_kernel<<<args.rows, kResThreads, 0, stream>>>(args);
}

void launch_df_ctx_rot_q8(const DfCtxRotQ8Args& args, cudaStream_t stream) {
    df_ctx_rot_q8_kernel<<<kWideM, kResThreads, 0, stream>>>(args);
}

void launch_df_ctx_store(
    const DfCtxKvArgs& args,
    int split,
    int rows,
    const int32_t* d_pos,
    const int* valid_rows,
    const double* d_inv_freq,
    cudaStream_t stream
) {
    df_ctx_store_kernel<<<dim3(kDfKv, rows, kDfLayers), 32, 0, stream>>>(
        args, split, rows, d_pos, valid_rows, d_inv_freq);
}

void launch_df_attn8(
    const float* q,
    DfKvRing ring,
    float* part_o,
    float* part_ml,
    const int32_t* d_pos,
    const int32_t* d_min_pos,
    cudaStream_t stream
) {
    df_attn8_kernel<<<kDfKv * kDfAttnSplit, 128, 0, stream>>>(
        q, ring, part_o, part_ml, d_pos, d_min_pos);
}

void launch_df_attn_merge_rot(
    const float* part_o,
    const float* part_ml,
    const half* o_suh,
    int8_t* xq,
    float* xs,
    int split,
    cudaStream_t stream
) {
    df_attn_merge_rot_kernel<<<dim3(split, kDfB), 256, 0, stream>>>(
        part_o, part_ml, o_suh, xq, xs, split);
}

void launch_df_gather(
    const int32_t* cand,
    const uint16_t* pred,
    const uint16_t* succ,
    uint16_t* rows,
    cudaStream_t stream
) {
    df_gather_kernel<<<2 * kDfSlots, 512, 0, stream>>>(cand, pred, succ, rows);
}

void launch_df_tree(
    const int32_t* cand,
    const float* val,
    const float* hproj,
    const uint16_t* pred,
    const uint16_t* rows,
    const DraftControl* ctl,
    int32_t* toks,
    SpecTree* tree,
    DraftHostOut* out,
    cudaStream_t stream
) {
    df_tree_kernel<<<1, 512, 0, stream>>>(
        cand, val, hproj, pred, rows, ctl, toks, tree, out);
}

}
