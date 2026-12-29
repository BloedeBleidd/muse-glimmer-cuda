#pragma once

#include "../common/step_params.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>

namespace mge::kernels {

constexpr float kCb8Scale = 4.0f * 0.006767273f;
constexpr int kMmaCols = 2;
constexpr int kMmaBlockN = 8 * kMmaCols * 16;
constexpr int kMmaSmemWords = kMmaCols * 1024;
constexpr int kMmaOcc = 3;
constexpr int kBatchWarps = 4;
constexpr int kBatchBlockN = kBatchWarps * kMmaCols * 16;
constexpr int kBatchSmemWords = kBatchWarps * kMmaCols * 128;
constexpr int kBatchOcc = 6;
constexpr int kSplitOcc = 4;
constexpr int kWideOcc = 2;
constexpr int kWideNT = kWideTok / 8;
constexpr int kWidePP = 2;
constexpr int kResThreads = 416;
constexpr float kQ8Floor = 1.0f / 16.0f;

/**
 * @brief Device view of a single EXL3 linear projection across any supported bitwidth (`2.0..8.0 bpw`).
 */
struct Exl3LinearView {
    const uint32_t* trellis = nullptr;
    const half* suh = nullptr;
    const half* svh = nullptr;
    int w16 = 64;
};

/**
 * @brief Single matrix descriptor inside a batched decode/verify EXL3 launch.
 */
struct Exl3BatchJob {
    const uint32_t* trellis = nullptr;
    const void* x_rot = nullptr;
    float* part = nullptr;
    int K = 0;
    int N = 0;
    int w16 = 64;
    int split = 1;
    const float* xs = nullptr;
};

/**
 * @brief Batched multi-matrix launch descriptor for lock-free split-K EXL3 GEMM.
 */
template <int NJ = 4>
struct Exl3Batch {
    Exl3BatchJob job[NJ] = {};
    int n = 0;

    void add(const Exl3LinearView& w, const void* x_rot, float* part, int K, int N, int split, const float* xs = nullptr) {
        job[n++] = {w.trellis, x_rot, part, K, N, w.w16, split, xs};
    }

    int blocks() const {
        int b = 0;
        for (int i = 0; i < n; ++i) {
            b += (job[i].N / kBatchBlockN) * job[i].split;
        }
        return b;
    }
};

/**
 * @brief Single matrix descriptor inside a 1-pass INT8 wide-prefill EXL3 launch.
 */
struct WideBatchJob {
    const uint32_t* trellis = nullptr;
    const int8_t* xq = nullptr;
    const float* xs = nullptr;
    void* part = nullptr;
    int K = 0;
    int N = 0;
    int w16 = 64;
    int split = 1;
    bool half_out = false;
    bool add = false;
};

/**
 * @brief Batched multi-matrix launch descriptor for 1-pass INT8 Tensor-Core wide prefill.
 */
template <int NJ = 4>
struct WideBatch {
    WideBatchJob job[NJ] = {};
    int n = 0;
    const int* valid_rows = nullptr;

    void add(const Exl3LinearView& w, const int8_t* xq, const float* xs, void* part, int K, int N, int split, bool half_out = false) {
        job[n++] = {w.trellis, xq, xs, part, K, N, w.w16, split, half_out, false};
    }

    int blocks() const {
        int b = 0;
        for (int i = 0; i < n; ++i) {
            b += (job[i].N / 128) * job[i].split;
        }
        return b * (kWideM / kWideTok);
    }
};

inline int pick_exl3_split(int n_cols, int sm_count, int max_split = kMaxSplit) {
    return std::min(max_split, std::max(1, sm_count * kSplitOcc / (n_cols / 128)));
}

__host__ __device__ __forceinline__ int q8_chunks_per_split(int chunks, int split) {
    return (chunks + split - 1) / split;
}

#ifdef __CUDACC__

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, o);
    }
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    }
    return v;
}

__device__ __forceinline__ float amax4(const float (&v)[4]) {
    return fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
}

__device__ __forceinline__ float4 load_h4(const half* p) {
    const int2 w = *reinterpret_cast<const int2*>(p);
    const float2 a = __half22float2(*reinterpret_cast<const half2*>(&w.x));
    const float2 b = __half22float2(*reinterpret_cast<const half2*>(&w.y));
    return make_float4(a.x, a.y, b.x, b.y);
}

__device__ __forceinline__ float4 load_bf4(const uint16_t* p) {
    const uint2 w = __ldg(reinterpret_cast<const uint2*>(p));
    return make_float4(
        __uint_as_float(w.x << 16),
        __uint_as_float(w.x & 0xffff0000u),
        __uint_as_float(w.y << 16),
        __uint_as_float(w.y & 0xffff0000u));
}

__device__ __forceinline__ uint32_t pack_h2(float a, float b) {
    const half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ uint32_t ldg_ef_u32(const uint32_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t v;
    asm volatile("ld.global.nc.L1::evict_first.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
#else
    return __ldg(p);
#endif
}

__device__ __forceinline__ uint2 ldg_ef_u2(const uint32_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint2 v;
    asm volatile("ld.global.nc.L1::evict_first.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
#else
    return __ldg(reinterpret_cast<const uint2*>(p));
#endif
}

__device__ __forceinline__ void cpa16(void* smem_ptr, const void* gmem_ptr, bool pred) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    int src = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(s), "l"(gmem_ptr), "r"(src));
#else
    if (pred) *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
    else *reinterpret_cast<uint4*>(smem_ptr) = make_uint4(0u, 0u, 0u, 0u);
#endif
}

__device__ __forceinline__ void cpa_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

template <int N>
__device__ __forceinline__ void cpa_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
#endif
}

__device__ __forceinline__ void mma_m16n8k16_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_m16n8k16_f16_f16acc(
    uint32_t& c0, uint32_t& c1,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
        : "+r"(c0), "+r"(c1)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_m16n8k32_s8(
    int (&c)[4],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <int POS>
__device__ __forceinline__ uint32_t bfe16_const(uint32_t src) {
    if constexpr (POS == 0) {
        return src & 0xFFFFu;
    } else if constexpr (POS == 16) {
        return src >> 16;
    } else {
        uint32_t dst;
        asm("bfe.u32 %0, %1, %2, 16;" : "=r"(dst) : "r"(src), "n"(POS));
        return dst;
    }
}

__device__ __forceinline__ uint32_t decode_mul1_x2_f16(uint32_t w0, uint32_t w1) {
    uint32_t x0 = w0 * 0x83DCD12Du;
    uint32_t x1 = w1 * 0x83DCD12Du;
    constexpr uint32_t acc = 0x6400u;
    uint32_t sum0 = __dp4a(x0, 0x01010101u, acc);
    uint32_t sum1 = __dp4a(x1, 0x01010101u, acc);
    uint32_t packed = __byte_perm(sum0, sum1, 0x5410u);
    half2 h01 = *reinterpret_cast<const half2*>(&packed);
    constexpr uint32_t k_inv_u = 0x1EEE1EEEu;
    constexpr uint32_t k_bias_u = 0xC931C931u;
    half2 k_inv = *reinterpret_cast<const half2*>(&k_inv_u);
    half2 k_bias = *reinterpret_cast<const half2*>(&k_bias_u);
    half2 res = __hfma2(h01, k_inv, k_bias);
    return *reinterpret_cast<const uint32_t*>(&res);
}

template <int K_BITS, bool HALF>
struct TrellisWindow {
    static constexpr int tile_u32 = K_BITS * 8 + (HALF ? 4 : 0);
    static constexpr int K2 = 2 * K_BITS + (HALF ? 1 : 0);
    static constexpr int span = 16 + (7 * K2 + 1) / 2;
    static constexpr int step = (4 * K2) % 32;
    static constexpr int align = step == 0 ? 32 : (step & -step);
    static constexpr int s_max = 32 - align;
    static constexpr int NW = (span + s_max + 31) / 32;
    int at[NW];
    int s;

    __device__ __forceinline__ explicit TrellisWindow(int lane) {
        const int e = (lane + 1) * 4 * K2;
        const int hi = (e - 1) >> 5;
        s = (-e) & 31;
        #pragma unroll
        for (int i = 0; i < NW; ++i) {
            at[i] = hi - i < 0 ? hi - i + tile_u32 : hi - i;
        }
    }

    template <int J>
    __device__ __forceinline__ static uint32_t state(const uint32_t (&n)[3]) {
        constexpr int p = ((7 - J) * K2 + 1) / 2;
        constexpr int w = p >> 5;
        constexpr int b = p & 31;
        if constexpr (b == 0) return n[w] & 0xffffu;
        else if constexpr (b == 16) return n[w] >> 16;
        else if constexpr (b < 16) return bfe16_const<b>(n[w]);
        else return __funnelshift_r(n[w], n[w + 1], b) & 0xffffu;
    }

    __device__ __forceinline__ void normalize(const uint32_t (&w)[NW], uint32_t (&n)[3]) const {
        #pragma unroll
        for (int i = 0; i < 3; ++i) {
            if constexpr (s_max == 0) {
                n[i] = i < NW ? w[min(i, NW - 1)] : 0u;
            } else {
                n[i] = i < NW
                    ? __funnelshift_r(w[min(i, NW - 1)], i + 1 < NW ? w[min(i + 1, NW - 1)] : 0u, s)
                    : 0u;
            }
        }
    }

    __device__ __forceinline__ void decode_f16(
        const uint32_t (&w)[NW],
        uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3
    ) const {
        uint32_t n[3];
        normalize(w, n);
        a0 = decode_mul1_x2_f16(state<0>(n), state<1>(n));
        a2 = decode_mul1_x2_f16(state<2>(n), state<3>(n));
        a1 = decode_mul1_x2_f16(state<4>(n), state<5>(n));
        a3 = decode_mul1_x2_f16(state<6>(n), state<7>(n));
    }

    __device__ __forceinline__ void decode_s8(const uint32_t (&w)[NW], uint32_t& lo, uint32_t& hi) const {
        uint32_t n[3];
        normalize(w, n);
        auto q = [](uint32_t st) { return __dp4a(st * 0x83DCD12Du, 0x40404040u, 0x8100u); };
        auto pack = [](uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
            return __byte_perm(__byte_perm(a, b, 0x0051), __byte_perm(c, d, 0x0051), 0x5410);
        };
        lo = pack(q(state<0>(n)), q(state<1>(n)), q(state<2>(n)), q(state<3>(n)));
        hi = pack(q(state<4>(n)), q(state<5>(n)), q(state<6>(n)), q(state<7>(n)));
    }
};

__device__ __forceinline__ void warp_hadamard_128(float v[4]) {
    float a0 = v[0] + v[1], a1 = v[0] - v[1];
    float a2 = v[2] + v[3], a3 = v[2] - v[3];
    v[0] = a0 + a2;
    v[1] = a1 + a3;
    v[2] = a0 - a2;
    v[3] = a1 - a3;
    const int lane = threadIdx.x & 31;
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const bool hi = (lane & mask) != 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float peer = __shfl_xor_sync(0xffffffffu, v[i], mask);
            v[i] = hi ? (peer - v[i]) : (v[i] + peer);
        }
    }
    constexpr float inv_sqrt128 = 0.08838834764831845f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] *= inv_sqrt128;
    }
}

__device__ __forceinline__ void store_xrot(half* row, int k, const float (&v)[4]) {
    uint32_t* chunk = reinterpret_cast<uint32_t*>(row + (k & ~31));
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int p = ((k & 31) >> 1) + i;
        const half2 h = __floats2half2_rn(v[2 * i], v[2 * i + 1]);
        chunk[(p & 3) * 4 + (p >> 3) * 2 + ((p >> 2) & 1)] = *reinterpret_cast<const uint32_t*>(&h);
    }
}

__device__ __forceinline__ void put_q8(int8_t* row, int k, const float (&v)[4], float inv) {
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int in = (k & 15) + 2 * i;
        const int tile = (k >> 4) & 1;
        const int at = (k & ~31) + ((((in & 7) >> 1) * 2 + tile) << 2) + ((in >> 3) << 1);
        const int lo = __float2int_rn(v[2 * i] * inv);
        const int hi = __float2int_rn(v[2 * i + 1] * inv);
        *reinterpret_cast<uint16_t*>(row + at) = static_cast<uint16_t>((lo & 255) | ((hi & 255) << 8));
    }
}

__device__ __forceinline__ float q8_seg_scale(float seg_max, float row_max) {
    return row_max > 1e-20f ? fmaxf(seg_max, row_max * kQ8Floor) * (1.0f / 127.0f) : 1.0f;
}

__device__ __forceinline__ void put_q8_scales(float* xs, int segs, int m, int seg, const float* seg_max, float row_max) {
    const float s = q8_seg_scale(seg_max[seg], row_max);
    xs[static_cast<size_t>(seg) * kWideM + m] = s;
    xs[static_cast<size_t>(segs + seg) * kWideM + m] = seg > 0 ? q8_seg_scale(seg_max[seg - 1], row_max) / s : 1.0f;
    if (seg == 0) {
        xs[static_cast<size_t>(2 * segs) * kWideM + m] = row_max > 1e-20f ? row_max * (1.0f / 127.0f) : 1.0f;
    }
}

template <int CHUNKS, int G>
__device__ __forceinline__ void put_row_q8(const float (&v)[G][4], int c0, float* cm, int8_t* xq, float* xs, int m) {
    const int lane = threadIdx.x & 31;
    #pragma unroll
    for (int g = 0; g < G; ++g) {
        const float mx = warp_max(amax4(v[g]));
        if (lane == 0) cm[c0 + g] = mx;
    }
    __syncthreads();
    float mx = 0.0f;
    for (int c = 0; c < CHUNKS; ++c) mx = fmaxf(mx, cm[c]);
    const float s = mx > 1e-20f ? mx * (1.0f / 127.0f) : 1.0f;
    if (threadIdx.x == 0) xs[m] = s;
    #pragma unroll
    for (int g = 0; g < G; ++g) {
        put_q8(xq + static_cast<size_t>(m) * CHUNKS * 128, (c0 + g) * 128 + lane * 4, v[g], 1.0f / s);
    }
}

template <typename Rotate>
__device__ __forceinline__ void put_split_q8(
    Rotate&& rotate, int chunks, int split, int n_splits, float* buf, int8_t* xq, float* xs, int rows, int m
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int per = q8_chunks_per_split(chunks, n_splits);
    const int c0 = split * per;
    const int n = min(per, chunks - c0);
    __shared__ float wm[8];
    float mx = 0.0f;
    for (int c = warp; c < n; c += 8) {
        float v[4];
        rotate(c0 + c, v);
        mx = fmaxf(mx, amax4(v));
        reinterpret_cast<float4*>(buf + c * 128)[lane] = make_float4(v[0], v[1], v[2], v[3]);
    }
    mx = warp_max(mx);
    if (lane == 0) wm[warp] = mx;
    __syncthreads();
    #pragma unroll
    for (int w = 0; w < 8; ++w) mx = fmaxf(mx, wm[w]);
    const float s = mx > 1e-20f ? mx * (1.0f / 127.0f) : 1.0f;
    if (threadIdx.x == 0) xs[split * rows + m] = s;
    for (int c = warp; c < n; c += 8) {
        const float4 b = reinterpret_cast<const float4*>(buf + c * 128)[lane];
        const float v[4] = {b.x, b.y, b.z, b.w};
        put_q8(xq + static_cast<size_t>(m) * chunks * 128, (c0 + c) * 128 + lane * 4, v, 1.0f / s);
    }
    __syncthreads();
}

__device__ __forceinline__ void reduce_rot_out(
    const float* part, const half* svh, int split, int rows, int N, int m, int col, float (&v)[4]
) {
    const float4* p = reinterpret_cast<const float4*>(part + static_cast<size_t>(m) * N + col);
    const size_t step = static_cast<size_t>(rows) * N / 4;
    float4 a[kMaxSplit];
    #pragma unroll
    for (int s = 0; s < kMaxSplit; ++s) {
        if (s < split) a[s] = p[s * step];
    }
    v[0] = v[1] = v[2] = v[3] = 0.0f;
    #pragma unroll
    for (int s = 0; s < kMaxSplit; ++s) {
        if (s < split) {
            v[0] += a[s].x;
            v[1] += a[s].y;
            v[2] += a[s].z;
            v[3] += a[s].w;
        }
    }
    warp_hadamard_128(v);
    const float4 sc = load_h4(svh + col);
    v[0] *= sc.x;
    v[1] *= sc.y;
    v[2] *= sc.z;
    v[3] *= sc.w;
}

__device__ __forceinline__ float softcap_logit(float x) {
    constexpr float kMultOverCap = kOutMult / kSoftcap;
    return kSoftcap * tanhf(x * kMultOverCap);
}

__device__ __forceinline__ float4 merge_attn_splits(const float* part_o, const float* part_ml, size_t base, int splits) {
    const int lane = threadIdx.x & 31;
    const float2 ml = lane < splits
        ? *reinterpret_cast<const float2*>(part_ml + (base + lane) * 2)
        : make_float2(-1e30f, 0.0f);
    float mx = ml.y > 0.0f ? ml.x : -1e30f;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    }
    const float w = ml.y > 0.0f ? expf(ml.x - mx) : 0.0f;
    float l = 0.0f;
    float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    constexpr int kAt = 8;
    for (int s0 = 0; s0 < splits; s0 += kAt) {
        float f[kAt];
        float4 p[kAt];
        #pragma unroll
        for (int i = 0; i < kAt; ++i) {
            f[i] = __shfl_sync(0xffffffffu, w, s0 + i);
            l += f[i] * __shfl_sync(0xffffffffu, ml.y, s0 + i);
            if (f[i] > 0.0f) {
                p[i] = reinterpret_cast<const float4*>(part_o + (base + s0 + i) * kHeadDim)[lane];
            }
        }
        #pragma unroll
        for (int i = 0; i < kAt; ++i) {
            if (f[i] > 0.0f) {
                o.x += f[i] * p[i].x;
                o.y += f[i] * p[i].y;
                o.z += f[i] * p[i].z;
                o.w += f[i] * p[i].w;
            }
        }
    }
    const float il = (l > 0.0f) ? (1.0f / l) : 0.0f;
    return make_float4(o.x * il, o.y * il, o.z * il, o.w * il);
}

template <bool Q8>
struct MmaIo {
    using X = uint4;
    using D = float;
    static constexpr int kBytes = 2;
};

template <>
struct MmaIo<true> {
    using X = uint2;
    using D = int;
    static constexpr int kBytes = 1;
};

template <int K_BITS, bool HALF, int M_ROWS, int PASSES, bool Q8 = false, int C = kMmaCols, bool F16_ACC = false>
__device__ __forceinline__ void exl3_tiles_mma(
    const void* __restrict__ x_rot,
    const uint32_t* __restrict__ trellis,
    uint32_t* __restrict__ smem,
    int K_dim,
    int N_dim,
    int tn,
    int tk0,
    int tk1,
    typename MmaIo<Q8>::D (&d)[C][PASSES][4]
) {
    using Win = TrellisWindow<K_BITS, HALF>;
    using X = typename MmaIo<Q8>::X;
    constexpr int T = Win::tile_u32;
    constexpr int NW = Win::NW;
    const int lane = threadIdx.x & 31;
    const int group = lane >> 2;
    const int tid4 = lane & 3;
    const Win win(lane);
    uint32_t* ws = smem + (threadIdx.x >> 5) * (128 * C);

    const uint32_t stride = static_cast<uint32_t>(N_dim >> 4) * T;
    const uint32_t x_hi = static_cast<uint32_t>(K_dim);
    const uint32_t* g = trellis + (static_cast<size_t>(tk0) * (N_dim >> 4) + tn) * T;
    const X* x = reinterpret_cast<const X*>(
        static_cast<const uint8_t*>(x_rot) +
        (static_cast<size_t>(group) * K_dim + (tk0 << 4)) * MmaIo<Q8>::kBytes) + tid4;

    struct Pair {
        uint2 w[C][2];
        X x[PASSES];
    };
    auto load = [&](Pair& p) {
        #pragma unroll
        for (int c = 0; c < C; ++c) {
            #pragma unroll
            for (int t = 0; t < 2; ++t) {
                const uint32_t* gt = g + t * stride + c * T;
                p.w[c][t] = make_uint2(0u, 0u);
                if constexpr (T <= 32) {
                    if (lane < T) p.w[c][t].x = ldg_ef_u32(gt + lane);
                } else {
                    if (lane < T / 2) p.w[c][t] = ldg_ef_u2(gt + lane * 2);
                }
            }
        }
        g += 2 * stride;
        #pragma unroll
        for (int q = 0; q < PASSES; ++q) {
            p.x[q] = X{};
            if (q * 8 + group < M_ROWS) p.x[q] = __ldg(x + q * x_hi);
        }
        x += 4;
    };

    const int len = (tk1 - tk0 + 1) >> 1;
    if (len <= 0) return;
    Pair cur, nxt;
    load(cur);
    #pragma unroll 1
    for (int k = 1; k <= len; ++k) {
        #pragma unroll
        for (int i = 0; i < 2 * C; ++i) {
            const uint2 w = cur.w[i >> 1][i & 1];
            if constexpr (T <= 32) {
                if (lane < T) ws[i * 64 + lane] = w.x;
            } else {
                if (lane < T / 2) reinterpret_cast<uint2*>(ws + i * 64)[lane] = w;
            }
        }
        if (k < len) load(nxt);
        __syncwarp();
        #pragma unroll
        for (int c = 0; c < C; ++c) {
            uint32_t s8[4];
            uint32_t hc[PASSES][2];
            if constexpr (!Q8 && F16_ACC) {
                #pragma unroll
                for (int q = 0; q < PASSES; ++q) {
                    hc[q][0] = 0u;
                    hc[q][1] = 0u;
                }
            }
            #pragma unroll
            for (int t = 0; t < 2; ++t) {
                uint32_t w[NW];
                #pragma unroll
                for (int n = 0; n < NW; ++n) w[n] = ws[(c * 2 + t) * 64 + win.at[n]];
                if constexpr (Q8) {
                    win.decode_s8(w, s8[2 * t], s8[2 * t + 1]);
                } else {
                    uint32_t a0, a1, a2, a3;
                    win.decode_f16(w, a0, a1, a2, a3);
                    #pragma unroll
                    for (int q = 0; q < PASSES; ++q) {
                        if constexpr (F16_ACC) {
                            mma_m16n8k16_f16_f16acc(
                                hc[q][0], hc[q][1],
                                a0, a1, a2, a3,
                                t ? cur.x[q].z : cur.x[q].x,
                                t ? cur.x[q].w : cur.x[q].y);
                        } else {
                            mma_m16n8k16_f16(
                                d[c][q][0], d[c][q][1], d[c][q][2], d[c][q][3],
                                a0, a1, a2, a3,
                                t ? cur.x[q].z : cur.x[q].x,
                                t ? cur.x[q].w : cur.x[q].y);
                        }
                    }
                }
            }
            if constexpr (Q8) {
                #pragma unroll
                for (int q = 0; q < PASSES; ++q) {
                    mma_m16n8k32_s8(d[c][q], s8[0], s8[1], s8[2], s8[3], cur.x[q].x, cur.x[q].y);
                }
            } else if constexpr (F16_ACC) {
                #pragma unroll
                for (int q = 0; q < PASSES; ++q) {
                    const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&hc[q][0]));
                    const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&hc[q][1]));
                    d[c][q][0] += f0.x;
                    d[c][q][1] += f0.y;
                    d[c][q][2] += f1.x;
                    d[c][q][3] += f1.y;
                }
            }
        }
        __syncwarp();
        cur = nxt;
    }
}

#endif

}
