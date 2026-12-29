#include "transformer_ops.cuh"
#include <cmath>
#include <stdexcept>

namespace mge::kernels {

namespace {

__device__ __forceinline__ void warp_pack_q4(const float (&v)[4], uint32_t* q_dst, half* s_dst) {
    const int lane = threadIdx.x & 31;
    float amax = amax4(v);
    #pragma unroll
    for (int o = 4; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float sc = (amax > 1e-8f) ? (amax / 7.0f) : 0.0f;
    const float isc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    if ((lane & 7) == 0) s_dst[lane >> 3] = __float2half_rn(sc);
    uint32_t p = 0u;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        p |= static_cast<uint32_t>(max(-7, min(7, __float2int_rn(v[j] * isc))) + 8) << (j * 4);
    }
    const uint32_t hi = __shfl_xor_sync(0xffffffffu, p, 1);
    if ((lane & 1) == 0) q_dst[lane >> 1] = p | (hi << 16);
}

__global__ void embed_norm_kernel(
    const uint16_t* __restrict__ embd_mapped,
    const int32_t* __restrict__ tok_ids,
    float* __restrict__ h_out,
    const int* __restrict__ valid_rows,
    const uint16_t* const* __restrict__ d_img_ptr
) {
    const int m = blockIdx.x;
    if (valid_rows && m >= *valid_rows) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int id = tok_ids[m];
    const uint16_t* row = (id < 0 && d_img_ptr && *d_img_ptr)
        ? ((*d_img_ptr) + static_cast<size_t>(-id - 1) * kH)
        : (embd_mapped + static_cast<size_t>(id) * kH);
    float* out = h_out + static_cast<size_t>(m) * kH;

    float v[26];
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 26; ++i) {
        const int c = i * 256 + tid;
        const float x = bf16_to_f32(row[c]);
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
        out[i * 256 + tid] = v[i] * inv;
    }
}

__global__ void precompute_rope_cs_kernel(
    const double* __restrict__ d_inv_freq,
    float2* __restrict__ d_rope_cs,
    const int32_t* __restrict__ d_pos,
    const SpecTree* __restrict__ tree,
    const int* __restrict__ valid_rows
) {
    const int m = blockIdx.x;
    if (valid_rows && m >= *valid_rows) return;
    const int pair = threadIdx.x;
    const int pos = tree ? (*d_pos + tree->depth[m]) : (*d_pos + m);
    constexpr double kTwoPi = 6.283185307179586476925286766559;
    const double angle = fmod(static_cast<double>(pos) * d_inv_freq[pair], kTwoPi);
    double sn = 0.0;
    double cs = 1.0;
    sincos(angle, &sn, &cs);
    d_rope_cs[static_cast<size_t>(m) * 64 + pair] = make_float2(static_cast<float>(sn), static_cast<float>(cs));
}

template <int N_ROT, bool HAS_SUB, bool Q8>
__global__ __launch_bounds__(kResThreads)
void residual_step_kernel(ResidualStepArgs a) {
    const int m = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (a.valid_rows && m >= *a.valid_rows) return;
    __shared__ float sq[2][13];
    auto inv_rms = [&](float s, int slot, float eps) {
        s = warp_sum(s);
        if (lane == 0) sq[slot][warp] = s;
        __syncthreads();
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 13; ++w) tot += sq[slot][w];
        return rsqrtf(tot * (1.0f / static_cast<float>(kH)) + eps);
    };
    auto col = [&](int g) { return (warp * 4 + g) * 128 + lane * 4; };

    float* hr = a.h + static_cast<size_t>(m) * kH;
    float4 h[4];
    float4 pre[4];
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        h[g] = *reinterpret_cast<const float4*>(hr + col(g));
        pre[g] = __ldg(reinterpret_cast<const float4*>(a.pre_w + col(g)));
    }

    if constexpr (HAS_SUB) {
        float v[4][4];
        float s = 0.0f;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            reduce_rot_out(a.part, a.svh, a.split, a.rows, kH, m, col(g), v[g]);
            s += v[g][0] * v[g][0] + v[g][1] * v[g][1] + v[g][2] * v[g][2] + v[g][3] * v[g][3];
        }
        const float inv = inv_rms(s, 0, kPostNormEps);
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const float4 w = __ldg(reinterpret_cast<const float4*>(a.post_w + col(g)));
            h[g].x += v[g][0] * inv * w.x;
            h[g].y += v[g][1] * inv * w.y;
            h[g].z += v[g][2] * inv * w.z;
            h[g].w += v[g][3] * inv * w.w;
            *reinterpret_cast<float4*>(hr + col(g)) = h[g];
        }
    }
    if (a.taps) {
        float* tr = a.taps + (static_cast<size_t>(m) * 5 + a.tap_slot) * kH;
        #pragma unroll
        for (int g = 0; g < 4; ++g) *reinterpret_cast<float4*>(tr + col(g)) = h[g];
    }

    float s = 0.0f;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        s += h[g].x * h[g].x + h[g].y * h[g].y + h[g].z * h[g].z + h[g].w * h[g].w;
    }
    const float inv = inv_rms(s, 1, kRmsEps);
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        h[g].x *= inv * pre[g].x;
        h[g].y *= inv * pre[g].y;
        h[g].z *= inv * pre[g].z;
        h[g].w *= inv * pre[g].w;
    }
    if constexpr (Q8) {
        __shared__ float sm[N_ROT][13];
        #pragma unroll
        for (int i = 0; i < N_ROT; ++i) {
            float v[4][4];
            float mx = 0.0f;
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                const float4 su = load_h4(a.suh[i] + col(g));
                v[g][0] = h[g].x * su.x;
                v[g][1] = h[g].y * su.y;
                v[g][2] = h[g].z * su.z;
                v[g][3] = h[g].w * su.w;
                warp_hadamard_128(v[g]);
                mx = fmaxf(mx, amax4(v[g]));
            }
            mx = warp_max(mx);
            if (lane == 0) sm[i][warp] = mx;
            __syncthreads();
            float rm = 0.0f;
            #pragma unroll
            for (int w = 0; w < 13; ++w) rm = fmaxf(rm, sm[i][w]);
            const float iq = 1.0f / q8_seg_scale(mx, rm);
            if (lane == 0) put_q8_scales(a.xs[i], 13, m, warp, sm[i], rm);
            #pragma unroll
            for (int g = 0; g < 4; ++g) put_q8(a.xq[i] + static_cast<size_t>(m) * kH, col(g), v[g], iq);
        }
    } else {
        #pragma unroll
        for (int i = 0; i < N_ROT; ++i) {
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                const float4 su = load_h4(a.suh[i] + col(g));
                float v[4] = {h[g].x * su.x, h[g].y * su.y, h[g].z * su.z, h[g].w * su.w};
                warp_hadamard_128(v);
                store_xrot(a.rot[i] + static_cast<size_t>(m) * kH, col(g), v);
            }
        }
    }
}

template <bool FULL>
__global__ __launch_bounds__(32)
void qkv_prep_kernel(QkvPrepArgs a) {
    const int m = blockIdx.y;
    const int blk = blockIdx.x;
    const int lane = threadIdx.x & 31;
    if (a.valid_rows && m >= *a.valid_rows) return;
    const int slot = *a.d_pos + m;
    const bool isq = blk < kHeads;
    const int head = isq ? blk : (blk - kHeads);
    const int col = head * kHeadDim + lane * 4;

    float v[4];
    reduce_rot_out(isq ? a.pq : a.pk, isq ? a.svq : a.svk, a.split, a.rows, isq ? kQDim : kKvDim, m, col, v);
    const float ss = warp_sum(v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3]);
    const float inv = rsqrtf(ss * (1.0f / 128.0f) + kRmsEps) * (isq ? kQkScale : 1.0f);
    #pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= inv;
    if constexpr (!FULL) {
        const bool hi = lane >= 16;
        const float2* cs_row = a.d_rope_cs + static_cast<size_t>(m) * 64 + (lane & 15) * 4;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float peer = __shfl_xor_sync(0xffffffffu, v[j], 16);
            const float2 sc = __ldg(cs_row + j);
            v[j] = v[j] * sc.y + (hi ? peer : -peer) * sc.x;
        }
    }
    if (isq) {
        *reinterpret_cast<float4*>(a.q_out + static_cast<size_t>(m) * kQDim + col) = make_float4(v[0], v[1], v[2], v[3]);
        return;
    }
    float w[4];
    reduce_rot_out(a.pv, a.svv, a.split, a.rows, kKvDim, m, col, w);
    if constexpr (FULL) {
        const size_t at = static_cast<size_t>(slot) * kKvHeads + head;
        auto store = [&](const kv::FullKvLayerView::Side& kv) {
            warp_pack_q4(v, kv.kq + at * 16, kv.ks + at * 4);
            warp_pack_q4(w, kv.vq + at * 16, kv.vs + at * 4);
        };
        store(a.full.at(slot));
        if (slot >= a.full.dev) store(a.full.host);
    } else {
        const size_t at = (static_cast<size_t>(slot % a.ring) * kKvHeads + head) * kHeadDim + lane * 4;
        const half2 k0 = __floats2half2_rn(v[0], v[1]);
        const half2 k1 = __floats2half2_rn(v[2], v[3]);
        const half2 v0 = __floats2half2_rn(w[0], w[1]);
        const half2 v1 = __floats2half2_rn(w[2], w[3]);
        *reinterpret_cast<uint2*>(a.swa_k + at) = make_uint2(*reinterpret_cast<const uint32_t*>(&k0), *reinterpret_cast<const uint32_t*>(&k1));
        *reinterpret_cast<uint2*>(a.swa_v + at) = make_uint2(*reinterpret_cast<const uint32_t*>(&v0), *reinterpret_cast<const uint32_t*>(&v1));
    }
}

__global__ __launch_bounds__(32)
void attn_merge_gate_rot_f16_kernel(
    const float* __restrict__ part_o,
    const float* __restrict__ part_ml,
    const float* __restrict__ gate_part,
    const half* __restrict__ gate_svh,
    const half* __restrict__ o_suh,
    half* __restrict__ x_rot,
    int attn_splits,
    int used_splits,
    int split,
    int rows
) {
    const int m = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const int col = blockIdx.x * kHeadDim + lane * 4;
    const float4 o = merge_attn_splits(part_o, part_ml, (static_cast<size_t>(m) * kHeads + blockIdx.x) * attn_splits, used_splits);
    float g[4];
    reduce_rot_out(gate_part, gate_svh, split, rows, kQDim, m, col, g);
    const float4 su = load_h4(o_suh + col);
    float v[4] = {
        o.x / (1.0f + expf(-g[0])) * su.x,
        o.y / (1.0f + expf(-g[1])) * su.y,
        o.z / (1.0f + expf(-g[2])) * su.z,
        o.w / (1.0f + expf(-g[3])) * su.w,
    };
    warp_hadamard_128(v);
    store_xrot(x_rot + static_cast<size_t>(m) * kQDim, col, v);
}

__global__ __launch_bounds__(256)
void attn_merge_gate_rot_q8_kernel(
    const float* __restrict__ part_o,
    const float* __restrict__ part_ml,
    const float* __restrict__ gate_part,
    const half* __restrict__ gate_svh,
    const half* __restrict__ o_suh,
    int8_t* __restrict__ xq,
    float* __restrict__ xs,
    int attn_splits,
    int split,
    const int* __restrict__ valid_rows
) {
    const int m = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (m >= *valid_rows) return;
    __shared__ float sm[8];
    float v[4][4];
    float mx = 0.0f;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const int h = warp * 4 + g;
        const int col = h * kHeadDim + lane * 4;
        const size_t base = (static_cast<size_t>(m) * kHeads + h) * attn_splits;
        float top = -1e30f;
        float l = 0.0f;
        for (int s = 0; s < attn_splits; ++s) {
            const float2 ml = *reinterpret_cast<const float2*>(part_ml + (base + s) * 2);
            if (ml.y > 0.0f) top = fmaxf(top, ml.x);
        }
        float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int s = 0; s < attn_splits; ++s) {
            const float2 ml = *reinterpret_cast<const float2*>(part_ml + (base + s) * 2);
            if (ml.y > 0.0f) {
                const float4 p = reinterpret_cast<const float4*>(part_o + (base + s) * kHeadDim)[lane];
                const float f = expf(ml.x - top);
                l += f * ml.y;
                o.x += f * p.x;
                o.y += f * p.y;
                o.z += f * p.z;
                o.w += f * p.w;
            }
        }
        const float il = (l > 0.0f) ? (1.0f / l) : 0.0f;
        float gt[4];
        reduce_rot_out(gate_part, gate_svh, split, kWideM, kQDim, m, col, gt);
        const float4 su = load_h4(o_suh + col);
        v[g][0] = o.x * il / (1.0f + expf(-gt[0])) * su.x;
        v[g][1] = o.y * il / (1.0f + expf(-gt[1])) * su.y;
        v[g][2] = o.z * il / (1.0f + expf(-gt[2])) * su.z;
        v[g][3] = o.w * il / (1.0f + expf(-gt[3])) * su.w;
        warp_hadamard_128(v[g]);
        mx = fmaxf(mx, amax4(v[g]));
    }
    mx = warp_max(mx);
    if (lane == 0) sm[warp] = mx;
    __syncthreads();
    float rm = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) rm = fmaxf(rm, sm[w]);
    const float iq = 1.0f / q8_seg_scale(mx, rm);
    if (lane == 0) put_q8_scales(xs, 8, m, warp, sm, rm);
    #pragma unroll
    for (int g = 0; g < 4; ++g) put_q8(xq + static_cast<size_t>(m) * kQDim, (warp * 4 + g) * 128 + lane * 4, v[g], iq);
}

__global__ __launch_bounds__(32)
void swiglu_part_rot_f16_kernel(
    const float* __restrict__ gate_part,
    const float* __restrict__ up_part,
    const half* __restrict__ gate_svh,
    const half* __restrict__ up_svh,
    const half* __restrict__ down_suh,
    half* __restrict__ x_rot,
    int split,
    int rows
) {
    const int m = blockIdx.y;
    const int col = blockIdx.x * 128 + (threadIdx.x & 31) * 4;
    float g[4];
    float v[4];
    reduce_rot_out(gate_part, gate_svh, split, rows, kI, m, col, g);
    reduce_rot_out(up_part, up_svh, split, rows, kI, m, col, v);
    const float4 su = load_h4(down_suh + col);
    v[0] *= g[0] / (1.0f + expf(-g[0])) * su.x;
    v[1] *= g[1] / (1.0f + expf(-g[1])) * su.y;
    v[2] *= g[2] / (1.0f + expf(-g[2])) * su.z;
    v[3] *= g[3] / (1.0f + expf(-g[3])) * su.w;
    warp_hadamard_128(v);
    store_xrot(x_rot + static_cast<size_t>(m) * kI, col, v);
}

__device__ __forceinline__ void rot_out_h(const half* part, const half* svh, float unit, int col, float (&v)[4]) {
    const float4 a = load_h4(part + col);
    v[0] = a.x;
    v[1] = a.y;
    v[2] = a.z;
    v[3] = a.w;
    warp_hadamard_128(v);
    const float4 sc = load_h4(svh + col);
    v[0] *= sc.x * unit;
    v[1] *= sc.y * unit;
    v[2] *= sc.z * unit;
    v[3] *= sc.w * unit;
}

__global__ __launch_bounds__(kResThreads)
void swiglu_rot_q8_kernel(
    const half* __restrict__ gate_part,
    const half* __restrict__ up_part,
    const float* __restrict__ gate_unit,
    const float* __restrict__ up_unit,
    const half* __restrict__ gate_svh,
    const half* __restrict__ up_svh,
    const half* __restrict__ down_suh,
    int8_t* __restrict__ xq,
    float* __restrict__ xs,
    const int* __restrict__ valid_rows
) {
    const int m = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (m >= *valid_rows) return;
    __shared__ float sm[39];
    const float gu = gate_unit[m];
    const float uu = up_unit[m];
    const size_t row = static_cast<size_t>(m) * kI;
    float v[3][4][4];
    float mx[3];
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        mx[i] = 0.0f;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int col = ((warp * 3 + i) * 4 + g) * 128 + lane * 4;
            float gt[4];
            float (&u)[4] = v[i][g];
            rot_out_h(gate_part + row, gate_svh, gu, col, gt);
            rot_out_h(up_part + row, up_svh, uu, col, u);
            const float4 su = load_h4(down_suh + col);
            u[0] *= gt[0] / (1.0f + expf(-gt[0])) * su.x;
            u[1] *= gt[1] / (1.0f + expf(-gt[1])) * su.y;
            u[2] *= gt[2] / (1.0f + expf(-gt[2])) * su.z;
            u[3] *= gt[3] / (1.0f + expf(-gt[3])) * su.w;
            warp_hadamard_128(u);
            mx[i] = fmaxf(mx[i], amax4(u));
        }
        mx[i] = warp_max(mx[i]);
        if (lane == 0) sm[warp * 3 + i] = mx[i];
    }
    __syncthreads();
    float rm = 0.0f;
    #pragma unroll
    for (int w = 0; w < 39; ++w) rm = fmaxf(rm, sm[w]);
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int seg = warp * 3 + i;
        const float iq = 1.0f / q8_seg_scale(mx[i], rm);
        if (lane == 0) put_q8_scales(xs, 39, m, seg, sm, rm);
        #pragma unroll
        for (int g = 0; g < 4; ++g) put_q8(xq + row, (seg * 4 + g) * 128 + lane * 4, v[i][g], iq);
    }
}

__global__ __launch_bounds__(kResThreads)
void tap_rot_q8_kernel(
    const float* __restrict__ h,
    const half* __restrict__ suh,
    int8_t* __restrict__ xq,
    float* __restrict__ xs,
    const int* __restrict__ valid_rows
) {
    const int m = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (m >= *valid_rows) return;
    __shared__ float sm[13];
    float v[4][4];
    float mx = 0.0f;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const int col = (warp * 4 + g) * 128 + lane * 4;
        const float4 x = *reinterpret_cast<const float4*>(h + static_cast<size_t>(m) * kH + col);
        const float4 su = load_h4(suh + col);
        v[g][0] = x.x * su.x;
        v[g][1] = x.y * su.y;
        v[g][2] = x.z * su.z;
        v[g][3] = x.w * su.w;
        warp_hadamard_128(v[g]);
        mx = fmaxf(mx, amax4(v[g]));
    }
    mx = warp_max(mx);
    if (lane == 0) sm[warp] = mx;
    __syncthreads();
    float rm = 0.0f;
    #pragma unroll
    for (int w = 0; w < 13; ++w) rm = fmaxf(rm, sm[w]);
    const float iq = 1.0f / q8_seg_scale(mx, rm);
    if (lane == 0) put_q8_scales(xs, 13, m, warp, sm, rm);
    #pragma unroll
    for (int g = 0; g < 4; ++g) put_q8(xq + static_cast<size_t>(m) * kH, (warp * 4 + g) * 128 + lane * 4, v[g], iq);
}

__global__ void exl3_rot_in_f16_kernel(
    const float* __restrict__ x,
    const half* __restrict__ suh,
    half* __restrict__ x_rot_h,
    int K_dim,
    const int* __restrict__ valid_rows,
    const int* __restrict__ row_map
) {
    const int m = blockIdx.y;
    if (m >= *valid_rows) return;
    const int lane = threadIdx.x & 31;
    const int base = blockIdx.x * 128 + lane * 4;
    const float4 a = *reinterpret_cast<const float4*>(x + static_cast<size_t>(row_map[m]) * K_dim + base);
    const float4 s = load_h4(suh + base);
    float v[4] = {a.x * s.x, a.y * s.y, a.z * s.z, a.w * s.w};
    warp_hadamard_128(v);
    store_xrot(x_rot_h + static_cast<size_t>(m) * K_dim, base, v);
}

__global__ void penalize_kernel(
    float* __restrict__ logits,
    const int* __restrict__ counts,
    const int32_t* __restrict__ toks,
    const SpecTree* __restrict__ tree,
    float rep_pen,
    float pres_pen,
    float freq_pen,
    int stride_n
) {
    const int v = blockIdx.x * 256 + threadIdx.x;
    if (v >= kVocab) return;
    const int row = blockIdx.y;
    int cnt = counts[v];
    const int depth = tree->depth[row];
    for (int d = 0; d < depth; ++d) {
        if (toks[tree->anc[row][d]] == v) ++cnt;
    }
    if (cnt <= 0) return;
    float x = logits[static_cast<size_t>(row) * stride_n + v];
    if (rep_pen != 1.0f) x = (x > 0.0f) ? (x / rep_pen) : (x * rep_pen);
    if (pres_pen != 0.0f) x -= pres_pen;
    if (freq_pen != 0.0f) x -= freq_pen * static_cast<float>(cnt);
    logits[static_cast<size_t>(row) * stride_n + v] = x;
}

__global__ void commit_history_kernel(int* __restrict__ counts, const int32_t* __restrict__ toks, SpecPath path) {
    for (int i = 0; i < path.n; ++i) {
        const int t = toks[path.node[i]];
        if (t >= 0 && t < kVocab) counts[t] += 1;
    }
}

__global__ void argmax_stage1_kernel(
    const float* __restrict__ logits,
    int stride_n,
    float* __restrict__ blk_v,
    int32_t* __restrict__ blk_i
) {
    const int m = blockIdx.y;
    const int tid = threadIdx.x;
    const int base = blockIdx.x * 1024;
    const float* row = logits + static_cast<size_t>(m) * stride_n;
    float bv = -1e30f;
    int32_t bi = 0;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int idx = base + j * 256 + tid;
        if (idx < kVocab) {
            const float v = row[idx];
            if (v > bv) { bv = v; bi = idx; }
        }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float pv = __shfl_xor_sync(0xffffffffu, bv, o);
        const int32_t pi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (pv > bv || (pv == bv && pi < bi)) { bv = pv; bi = pi; }
    }
    __shared__ float sv[8];
    __shared__ int32_t si[8];
    if ((tid & 31) == 0) { sv[tid >> 5] = bv; si[tid >> 5] = bi; }
    __syncthreads();
    if (tid < 8) {
        bv = sv[tid];
        bi = si[tid];
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            const float pv = __shfl_xor_sync(0xffu, bv, o);
            const int32_t pi = __shfl_xor_sync(0xffu, bi, o);
            if (pv > bv || (pv == bv && pi < bi)) { bv = pv; bi = pi; }
        }
        if (tid == 0) {
            blk_v[m * kSampleTiles + blockIdx.x] = bv;
            blk_i[m * kSampleTiles + blockIdx.x] = bi;
        }
    }
}

__global__ void argmax_stage2_kernel(
    const float* __restrict__ blk_v,
    const int32_t* __restrict__ blk_i,
    int32_t* __restrict__ out_id
) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    float bv = (tid < kSampleTiles) ? blk_v[m * kSampleTiles + tid] : -1e30f;
    int32_t bi = (tid < kSampleTiles) ? blk_i[m * kSampleTiles + tid] : 0;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float pv = __shfl_xor_sync(0xffffffffu, bv, o);
        const int32_t pi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (pv > bv || (pv == bv && pi < bi)) { bv = pv; bi = pi; }
    }
    __shared__ float sv[8];
    __shared__ int32_t si[8];
    if ((tid & 31) == 0) { sv[tid >> 5] = bv; si[tid >> 5] = bi; }
    __syncthreads();
    if (tid < 8) {
        bv = sv[tid];
        bi = si[tid];
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            const float pv = __shfl_xor_sync(0xffu, bv, o);
            const int32_t pi = __shfl_xor_sync(0xffu, bi, o);
            if (pv > bv || (pv == bv && pi < bi)) { bv = pv; bi = pi; }
        }
        if (tid == 0) out_id[m] = bi;
    }
}

constexpr float kCandScale = kCandBins / (2.0f * kSoftcap);

__device__ __forceinline__ int cand_bin(float v) {
    return max(0, min(kCandBins - 1, static_cast<int>((kSoftcap - v) * kCandScale)));
}

__global__ void cand_hist_kernel(const float* __restrict__ logits, int stride_n, int* __restrict__ hist) {
    __shared__ int bins[kCandBins];
    const float* row = logits + static_cast<size_t>(blockIdx.y) * stride_n;
    for (int b = threadIdx.x; b < kCandBins; b += 256) bins[b] = 0;
    __syncthreads();
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int c = blockIdx.x * 1024 + j * 256 + threadIdx.x;
        if (c < kVocab) atomicAdd(&bins[cand_bin(row[c])], 1);
    }
    __syncthreads();
    for (int b = threadIdx.x; b < kCandBins; b += 256) {
        if (bins[b]) atomicAdd(&hist[blockIdx.y * kCandBins + b], bins[b]);
    }
}

__global__ void cand_cut_kernel(int* __restrict__ hist, SamplingCand* __restrict__ out) {
    constexpr int kPer = kCandBins / 256;
    __shared__ int bins[kCandBins];
    __shared__ int sum[256];
    int* h = hist + blockIdx.x * kCandBins + threadIdx.x * kPer;
    int s = 0;
    #pragma unroll
    for (int i = 0; i < kPer; ++i) {
        const int c = h[i];
        h[i] = 0;
        bins[threadIdx.x * kPer + i] = c;
        s += c;
    }
    sum[threadIdx.x] = s;
    __syncthreads();
    if (threadIdx.x) return;
    int g = 0;
    int n = 0;
    while (g < 255 && sum[g] == 0) ++g;
    int first = g * kPer;
    while (first < kCandBins - 1 && bins[first] == 0) ++first;
    while (g < 256 && n + sum[g] <= kCandMax) n += sum[g++];
    int b = g * kPer;
    while (b < kCandBins && n + bins[b] <= kCandMax) n += bins[b++];
    SamplingCand& o = out[blockIdx.x];
    o.n = 0;
    o.cut = b;
    o.ref = kSoftcap - static_cast<float>(first) / kCandScale;
}

__global__ void cand_emit_kernel(const float* __restrict__ logits, int stride_n, float inv_temp, SamplingCand* __restrict__ out) {
    const float* row = logits + static_cast<size_t>(blockIdx.y) * stride_n;
    SamplingCand& o = out[blockIdx.y];
    const int cut = o.cut;
    const float ref = o.ref;
    float t = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int c = blockIdx.x * 1024 + j * 256 + threadIdx.x;
        if (c >= kVocab) continue;
        const float v = row[c];
        if (cand_bin(v) < cut) {
            const int at = atomicAdd(&o.n, 1);
            o.id[at] = c;
            o.v[at] = v;
        } else {
            t += expf((v - ref) * inv_temp);
        }
    }
    __shared__ float sw[8];
    t = warp_sum(t);
    if ((threadIdx.x & 31) == 0) sw[threadIdx.x >> 5] = t;
    __syncthreads();
    if (threadIdx.x == 0) {
        #pragma unroll
        for (int w = 1; w < 8; ++w) t += sw[w];
        o.tail[blockIdx.x] = t;
    }
}

__global__ void commit_round_kernel(
    int32_t* d_pos, int pos,
    int32_t* d_df_pos, int df_pos,
    int* d_df_valid, int* d_row_map,
    SpecPath path
) {
    *d_pos = pos;
    *d_df_pos = df_pos;
    *d_df_valid = path.n;
    for (int k = 0; k < kTreeDepth; ++k) d_row_map[k] = path.node[k];
}

__global__ void begin_draft_kernel(
    int32_t* d_df_toks, int32_t tok0,
    int32_t* d_df_pos, int df_pos,
    DraftControl* d_ctl, DraftControl ctl
) {
    d_df_toks[0] = tok0;
    *d_df_pos = df_pos;
    *d_ctl = ctl;
}

__global__ void add_pos_ptr_kernel(int32_t* d_pos, const int* d_delta) {
    *d_pos += *d_delta;
}

__global__ void add_pos_const_kernel(int32_t* d_pos, int delta) {
    *d_pos += delta;
}

}

void launch_embed_norm(
    const uint16_t* embd_mapped,
    const int32_t* tok_ids,
    float* h_out,
    int m_rows,
    const int* valid_rows,
    const uint16_t* const* d_img_ptr,
    cudaStream_t stream
) {
    embed_norm_kernel<<<m_rows, 256, 0, stream>>>(embd_mapped, tok_ids, h_out, valid_rows, d_img_ptr);
}

void launch_precompute_rope_cs(
    const double* d_inv_freq,
    float2* d_rope_cs,
    const int32_t* d_pos,
    const SpecTree* tree,
    const int* valid_rows,
    int m_rows,
    cudaStream_t stream
) {
    precompute_rope_cs_kernel<<<m_rows, 64, 0, stream>>>(d_inv_freq, d_rope_cs, d_pos, tree, valid_rows);
}

void launch_residual_step(
    const ResidualStepArgs& args,
    int n_rot,
    bool has_sub,
    bool q8,
    cudaStream_t stream
) {
    const int grid = args.rows;
    if (q8) {
        if (n_rot == 4 && has_sub) residual_step_kernel<4, true, true><<<grid, kResThreads, 0, stream>>>(args);
        else if (n_rot == 4 && !has_sub) residual_step_kernel<4, false, true><<<grid, kResThreads, 0, stream>>>(args);
        else if (n_rot == 2 && has_sub) residual_step_kernel<2, true, true><<<grid, kResThreads, 0, stream>>>(args);
        else throw std::runtime_error("Unsupported Q8 launch_residual_step config");
    } else {
        if (n_rot == 4 && has_sub) residual_step_kernel<4, true, false><<<grid, kResThreads, 0, stream>>>(args);
        else if (n_rot == 4 && !has_sub) residual_step_kernel<4, false, false><<<grid, kResThreads, 0, stream>>>(args);
        else if (n_rot == 2 && has_sub) residual_step_kernel<2, true, false><<<grid, kResThreads, 0, stream>>>(args);
        else if (n_rot == 1 && has_sub) residual_step_kernel<1, true, false><<<grid, kResThreads, 0, stream>>>(args);
        else throw std::runtime_error("Unsupported FP16 launch_residual_step config");
    }
}

void launch_qkv_prep(const QkvPrepArgs& args, bool is_full, cudaStream_t stream) {
    const dim3 grid(kHeads + kKvHeads, args.rows);
    if (is_full) qkv_prep_kernel<true><<<grid, 32, 0, stream>>>(args);
    else qkv_prep_kernel<false><<<grid, 32, 0, stream>>>(args);
}

void launch_attn_merge_gate_rot_f16(
    const float* part_o,
    const float* part_ml,
    const float* gate_part,
    const half* gate_svh,
    const half* o_suh,
    half* x_rot,
    int attn_splits,
    int used_splits,
    int split,
    int rows,
    cudaStream_t stream
) {
    attn_merge_gate_rot_f16_kernel<<<dim3(kHeads, rows), 32, 0, stream>>>(
        part_o, part_ml, gate_part, gate_svh, o_suh, x_rot, attn_splits, used_splits, split, rows);
}

void launch_attn_merge_gate_rot_q8(
    const float* part_o,
    const float* part_ml,
    const float* gate_part,
    const half* gate_svh,
    const half* o_suh,
    int8_t* xq,
    float* xs,
    int attn_splits,
    int split,
    const int* valid_rows,
    cudaStream_t stream
) {
    attn_merge_gate_rot_q8_kernel<<<kWideM, 256, 0, stream>>>(
        part_o, part_ml, gate_part, gate_svh, o_suh, xq, xs, attn_splits, split, valid_rows);
}

void launch_swiglu_part_rot_f16(
    const float* gate_part,
    const float* up_part,
    const half* gate_svh,
    const half* up_svh,
    const half* down_suh,
    half* x_rot,
    int split,
    int rows,
    cudaStream_t stream
) {
    swiglu_part_rot_f16_kernel<<<dim3(kI / 128, rows), 32, 0, stream>>>(
        gate_part, up_part, gate_svh, up_svh, down_suh, x_rot, split, rows);
}

void launch_swiglu_rot_q8(
    const half* gate_part,
    const half* up_part,
    const float* gate_unit,
    const float* up_unit,
    const half* gate_svh,
    const half* up_svh,
    const half* down_suh,
    int8_t* xq,
    float* xs,
    const int* valid_rows,
    cudaStream_t stream
) {
    swiglu_rot_q8_kernel<<<kWideM, kResThreads, 0, stream>>>(
        gate_part, up_part, gate_unit, up_unit, gate_svh, up_svh, down_suh, xq, xs, valid_rows);
}

void launch_tap_rot_q8(
    const float* h,
    const half* suh,
    int8_t* xq,
    float* xs,
    const int* valid_rows,
    cudaStream_t stream
) {
    tap_rot_q8_kernel<<<kWideM, kResThreads, 0, stream>>>(h, suh, xq, xs, valid_rows);
}

void launch_exl3_rot_in_f16(
    const float* x,
    const half* suh,
    half* x_rot_h,
    int K_dim,
    int m_rows,
    const int* valid_rows,
    const int* row_map,
    cudaStream_t stream
) {
    exl3_rot_in_f16_kernel<<<dim3(K_dim / 128, m_rows), 32, 0, stream>>>(x, suh, x_rot_h, K_dim, valid_rows, row_map);
}

void launch_argmax_rows(
    const float* logits,
    int stride_n,
    int rows,
    float* blk_v,
    int32_t* blk_i,
    int32_t* out_id,
    cudaStream_t stream
) {
    argmax_stage1_kernel<<<dim3(kSampleTiles, rows), 256, 0, stream>>>(logits, stride_n, blk_v, blk_i);
    argmax_stage2_kernel<<<rows, 256, 0, stream>>>(blk_v, blk_i, out_id);
}

void launch_cand_extract(
    const float* logits,
    int stride_n,
    int rows,
    float inv_temp,
    int* hist,
    SamplingCand* out_cand,
    cudaStream_t stream
) {
    cand_hist_kernel<<<dim3(kSampleTiles, rows), 256, 0, stream>>>(logits, stride_n, hist);
    cand_cut_kernel<<<rows, 256, 0, stream>>>(hist, out_cand);
    cand_emit_kernel<<<dim3(kSampleTiles, rows), 256, 0, stream>>>(logits, stride_n, inv_temp, out_cand);
}

void launch_penalize_rows(
    float* logits,
    const int* counts,
    const int32_t* toks,
    const SpecTree* tree,
    float rep_pen,
    float pres_pen,
    float freq_pen,
    int stride_n,
    int rows,
    cudaStream_t stream
) {
    penalize_kernel<<<dim3((kVocab + 255) / 256, rows), 256, 0, stream>>>(
        logits, counts, toks, tree, rep_pen, pres_pen, freq_pen, stride_n);
}

void launch_commit_history(int* counts, const int32_t* toks, const SpecPath& path, cudaStream_t stream) {
    commit_history_kernel<<<1, 1, 0, stream>>>(counts, toks, path);
}

void launch_commit_round(
    int32_t* d_pos, int pos,
    int32_t* d_df_pos, int df_pos,
    int* d_df_valid, int* d_row_map,
    const SpecPath& path,
    cudaStream_t stream
) {
    commit_round_kernel<<<1, 1, 0, stream>>>(d_pos, pos, d_df_pos, df_pos, d_df_valid, d_row_map, path);
}

void launch_begin_draft(
    int32_t* d_df_toks, int32_t tok0,
    int32_t* d_df_pos, int df_pos,
    DraftControl* d_ctl, const DraftControl& ctl,
    cudaStream_t stream
) {
    begin_draft_kernel<<<1, 1, 0, stream>>>(d_df_toks, tok0, d_df_pos, df_pos, d_ctl, ctl);
}

void launch_add_pos(int32_t* d_pos, const int* d_delta, int const_delta, cudaStream_t stream) {
    if (d_delta) add_pos_ptr_kernel<<<1, 1, 0, stream>>>(d_pos, d_delta);
    else add_pos_const_kernel<<<1, 1, 0, stream>>>(d_pos, const_delta);
}

}
