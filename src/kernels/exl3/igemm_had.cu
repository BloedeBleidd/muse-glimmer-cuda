#include "igemm_had.cuh"
#include "util.h"
#include "util.cuh"
#include "ptx.cuh"
#include "quant/exl3_dq.cuh"
#include "quant/hadamard_inner.cuh"

#include <algorithm>
#include <mutex>
#include <stdexcept>
#include <string>

namespace mge::exl3 {

namespace {

constexpr float kInvSqrt128 = 0.088388347648f;
constexpr float kReconInt8ScaleMul1 = 4.0f * (1774.0f / 262144.0f);

inline size_t align256(size_t n) { return (n + 255u) & ~static_cast<size_t>(255u); }

__device__ __forceinline__ uint4 swiglu_u4(uint4 g_u4, uint4 u_u4) {
    const __half2* g2 = reinterpret_cast<const __half2*>(&g_u4);
    const __half2* u2 = reinterpret_cast<const __half2*>(&u_u4);
    uint4 out;
    __half2* o2 = reinterpret_cast<__half2*>(&out);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float2 gf = __half22float2(g2[k]);
        const float2 uf = __half22float2(u2[k]);
        const float sx = gf.x / (1.0f + expf(-gf.x));
        const float sy = gf.y / (1.0f + expf(-gf.y));
        o2[k] = __floats2half2_rn(sx * uf.x, sy * uf.y);
    }
    return out;
}

template <bool pre_scale, bool fused_swiglu = false>
__global__ __launch_bounds__(256)
void had_r_128_quant_int8_smem_mma_kernel(
    const uint4* __restrict__ input_ptr,
    int8_t* __restrict__ output_ptr,
    float* __restrict__ row_scales,
    const uint4* __restrict__ scale_ptr,
    const int cols,
    const float mma_scale,
    const uint4* __restrict__ up_ptr = nullptr
) {
    extern __shared__ half s_row[];
    __shared__ float s_amax[8];
    __shared__ float s_inv_scale;

    const int row = blockIdx.x;
    const int t = threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const int blocks = cols >> 7;
    const int num_tiles = (blocks + 1) >> 1;

    const uint2 h0_ps = had_sylvester_mma_ps_128<true>(lane);
    const uint2 h1_ps = had_sylvester_mma_ps_128<false>(lane);

    const uint4* x_row = input_ptr + static_cast<size_t>(row) * (cols >> 3);
    const uint4* up_row = fused_swiglu ? (up_ptr + static_cast<size_t>(row) * (cols >> 3)) : nullptr;
    uint4* s_u4 = reinterpret_cast<uint4*>(s_row);
    int8_t* xq_row = output_ptr + static_cast<size_t>(row) * cols;

    float local_amax = 0.0f;
    for (int tile = warp; tile < num_tiles; tile += 8) {
        const int blk = tile * 2 + (lane >> 4);
        const bool valid = blk < blocks;
        const int u4_off = tile * 32 + lane;
        uint4 raw = valid ? x_row[u4_off] : make_uint4(0u, 0u, 0u, 0u);
        if constexpr (fused_swiglu) {
            if (valid) raw = swiglu_u4(raw, up_row[u4_off]);
        }
        if constexpr (pre_scale) {
            if (valid) raw = had_mul_u4_h2(raw, scale_ptr[u4_off]);
        }
        uint4 out = had_mma_128_tile_amax(raw, h0_ps, h1_ps, mma_scale, local_amax, valid);
        if (valid) s_u4[u4_off] = out;
    }

    #pragma unroll
    for (int d = 16; d >= 1; d >>= 1) {
        local_amax = fmaxf(local_amax, __shfl_xor_sync(0xffffffffu, local_amax, d));
    }
    if (lane == 0) s_amax[warp] = local_amax;
    __syncthreads();

    if (t == 0) {
        float am = s_amax[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) am = fmaxf(am, s_amax[w]);
        row_scales[row] = am * (1.0f / 127.0f);
        s_inv_scale = (am > 0.0f) ? (127.0f / am) : 0.0f;
    }
    __syncthreads();

    const float inv_scale = s_inv_scale;
    const int vecs8 = cols >> 3;
    auto pack4 = [&](const __half2 h01, const __half2 h23) -> uint32_t {
        int q0 = __float2int_rn(__half2float(__low2half(h01)) * inv_scale);
        int q1 = __float2int_rn(__half2float(__high2half(h01)) * inv_scale);
        int q2 = __float2int_rn(__half2float(__low2half(h23)) * inv_scale);
        int q3 = __float2int_rn(__half2float(__high2half(h23)) * inv_scale);
        q0 = q0 < -127 ? -127 : (q0 > 127 ? 127 : q0);
        q1 = q1 < -127 ? -127 : (q1 > 127 ? 127 : q1);
        q2 = q2 < -127 ? -127 : (q2 > 127 ? 127 : q2);
        q3 = q3 < -127 ? -127 : (q3 > 127 ? 127 : q3);
        uint32_t p01 = __byte_perm(static_cast<uint32_t>(q0), static_cast<uint32_t>(q1), 0x0040u);
        uint32_t p23 = __byte_perm(static_cast<uint32_t>(q2), static_cast<uint32_t>(q3), 0x0040u);
        return __byte_perm(p01, p23, 0x5410u);
    };
    for (int i = t; i < vecs8; i += 256) {
        uint4 v = s_u4[i];
        uint2 packed;
        packed.x = pack4(*reinterpret_cast<const __half2*>(&v.x), *reinterpret_cast<const __half2*>(&v.y));
        packed.y = pack4(*reinterpret_cast<const __half2*>(&v.z), *reinterpret_cast<const __half2*>(&v.w));
        reinterpret_cast<uint2*>(xq_row)[i] = packed;
    }
}

__device__ __forceinline__ uint32_t mul1_to_i8_byte(uint32_t w) {
    uint32_t prod = w * 0x83DCD12Du;
    int s;
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(s) : "r"(prod), "r"(0x01010101u), "r"(-509));
    return static_cast<uint32_t>(s >> 2);
}

template <int K, bool HALF = false>
__global__ __launch_bounds__(256)
void reconstruct_int8_kernel(
    int8_t* __restrict__ g_unpacked,
    const uint16_t* __restrict__ g_packed,
    int packed_blocks_n,
    int packed_n_offset,
    int size_k
) {
    constexpr int packed_size = 16 * K + (HALF ? 8 : 0);
    constexpr int row_int4 = 2 * (packed_size / 8);

    const int t = threadIdx.x;
    const int lane_id = t & 31;
    const int warp_id = t >> 5;
    const int kb = blockIdx.y;
    const int nb = blockIdx.x;

    __shared__ uint32_t s_packed[8][2][packed_size / 2];
    __shared__ uint32_t s_out[32][36];

    const uint16_t* gp = g_packed +
        (static_cast<size_t>(kb * 8 + warp_id) * packed_blocks_n + packed_n_offset + nb * 2) * packed_size;
    if (lane_id < row_int4) {
        reinterpret_cast<int4*>(s_packed[warp_id])[lane_id] = __ldcs(reinterpret_cast<const int4*>(gp) + lane_id);
    }
    __syncwarp();

    const DqLaneMeta<K, HALF> dq_meta(lane_id);
    const int col0 = lane_id >> 2;
    const int k_u32_0 = warp_id * 4 + ((lane_id & 2) >> 1);
    const int k_u32_1 = k_u32_0 + 2;

    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
        dq_extract_w8_pre<K, HALF>(s_packed[warp_id][ni], dq_meta, w0, w1, w2, w3, w4, w5, w6, w7);
        uint32_t p01 = __byte_perm(mul1_to_i8_byte(w0), mul1_to_i8_byte(w1), 0x0040u);
        uint32_t p23 = __byte_perm(mul1_to_i8_byte(w2), mul1_to_i8_byte(w3), 0x0040u);
        uint32_t p45 = __byte_perm(mul1_to_i8_byte(w4), mul1_to_i8_byte(w5), 0x0040u);
        uint32_t p67 = __byte_perm(mul1_to_i8_byte(w6), mul1_to_i8_byte(w7), 0x0040u);

        uint32_t q01 = __shfl_down_sync(0xffffffffu, p01, 1, 32);
        uint32_t q23 = __shfl_down_sync(0xffffffffu, p23, 1, 32);
        uint32_t q45 = __shfl_down_sync(0xffffffffu, p45, 1, 32);
        uint32_t q67 = __shfl_down_sync(0xffffffffu, p67, 1, 32);

        if (!(lane_id & 1)) {
            int row_n0 = ni * 16 + col0;
            int row_n1 = row_n0 + 8;
            s_out[row_n0][k_u32_0] = __byte_perm(p01, q01, 0x5410u);
            s_out[row_n0][k_u32_1] = __byte_perm(p23, q23, 0x5410u);
            s_out[row_n1][k_u32_0] = __byte_perm(p45, q45, 0x5410u);
            s_out[row_n1][k_u32_1] = __byte_perm(p67, q67, 0x5410u);
        }
    }
    __syncthreads();

    const int row_n = t >> 3;
    const int vec_k = t & 7;
    int4 val = reinterpret_cast<const int4*>(s_out[row_n])[vec_k];
    int4* dst = reinterpret_cast<int4*>(g_unpacked) +
        static_cast<size_t>(nb * 32 + row_n) * (size_k >> 4) + (kb * 8 + vec_k);
    *dst = val;
}

namespace ig {

constexpr int BM = 128, BN = 128, BK = 64;
constexpr int WARPS_M = 2, WARPS_N = 4, THREADS = WARPS_M * WARPS_N * 32;
constexpr int WM = BM / WARPS_M, WN = BN / WARPS_N;
constexpr int MT = WM / 16, NT = WN / 8;
constexpr int STAGES = 3;
constexpr int GROUP_M = 8;
constexpr int A_STAGE = BM * BK;
constexpr int B_STAGE = BN * BK;
constexpr int STAGE_STRIDE = A_STAGE + B_STAGE;
constexpr int SMEM_BYTES = STAGES * STAGE_STRIDE;
constexpr int EP_STRIDE = 132;

static_assert(SMEM_BYTES == 49152, "expected 48 KB shared memory");
static_assert(64 * EP_STRIDE * static_cast<int>(sizeof(int32_t)) <= SMEM_BYTES, "epilogue overflow");

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cp_async16_u32(uint32_t smem_addr, const void* gmem, bool pred) {
    int src_size = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(gmem), "r"(src_size));
}

__device__ __forceinline__ void cp_async16_u32_unpred(uint32_t smem_addr, const void* gmem) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :: "r"(smem_addr), "l"(gmem));
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

__device__ __forceinline__ void ldmatrix_x4_u32(uint32_t* r, uint32_t smem_addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(smem_addr));
}

__device__ __forceinline__ void mma_s8(int32_t* c, const uint32_t* a, const uint32_t* b) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

template <bool OUT_F32, bool HAS_SVH>
__global__ void __launch_bounds__(THREADS, 2)
igemm_had_kernel(
    const int8_t* __restrict__ A,
    const int8_t* __restrict__ B,
    void* __restrict__ Y,
    const float* __restrict__ row_scales,
    const half* __restrict__ svh,
    const float w_scale_r,
    const int M,
    const int N,
    const int K,
    const int64_t ldy
) {
    __shared__ __align__(16) int8_t smem[SMEM_BYTES];
    const uint32_t smem_base = smem_u32(smem);

    const int grid_n = gridDim.x;
    const int grid_m = gridDim.y;
    const int bid = blockIdx.y * grid_n + blockIdx.x;
    const int group_size = GROUP_M * grid_n;
    const int group = bid / group_size;
    const int first_m = group * GROUP_M;
    const int gm_eff = min(GROUP_M, grid_m - first_m);
    const int in_group = bid - group * group_size;
    const int bm = (first_m + in_group % gm_eff) * BM;
    const int bn = (in_group / gm_eff) * BN;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 2;
    const int wn = warp & 3;

    const int r0 = tid >> 2, ch0 = tid & 3;
    const int r1 = r0 + 64;
    const int sw0 = ch0 ^ ((r0 >> 1) & 3);
    const int sw1 = ch0 ^ ((r1 >> 1) & 3);
    const bool pred0 = (bm + r0) < M;
    const bool pred1 = (bm + r1) < M;

    const int8_t* gA0 = A + static_cast<size_t>(pred0 ? (bm + r0) : 0) * K + ch0 * 16;
    const int8_t* gA1 = A + static_cast<size_t>(pred1 ? (bm + r1) : 0) * K + ch0 * 16;
    const int8_t* gB0 = B + static_cast<size_t>(bn + r0) * K + ch0 * 16;
    const int8_t* gB1 = B + static_cast<size_t>(bn + r1) * K + ch0 * 16;

    const uint32_t sA_wr0 = smem_base + r0 * BK + sw0 * 16;
    const uint32_t sA_wr1 = smem_base + r1 * BK + sw1 * 16;
    const uint32_t sB_wr0 = smem_base + A_STAGE + r0 * BK + sw0 * 16;
    const uint32_t sB_wr1 = smem_base + A_STAGE + r1 * BK + sw1 * 16;

    const int lrow = lane & 15;
    const int lchunk = lane >> 4;
    uint32_t sA_rd[MT][2];
    #pragma unroll
    for (int i = 0; i < MT; ++i) {
        int ra = wm * WM + i * 16 + lrow;
        int sw = (ra >> 1) & 3;
        sA_rd[i][0] = smem_base + ra * BK + (lchunk ^ sw) * 16;
        sA_rd[i][1] = smem_base + ra * BK + ((2 + lchunk) ^ sw) * 16;
    }
    uint32_t sB_rd[2][2];
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        int rb = wn * WN + j * 16 + lrow;
        int sw = (rb >> 1) & 3;
        sB_rd[j][0] = smem_base + A_STAGE + rb * BK + (lchunk ^ sw) * 16;
        sB_rd[j][1] = smem_base + A_STAGE + rb * BK + ((2 + lchunk) ^ sw) * 16;
    }

    int32_t acc[MT][NT][4];
    #pragma unroll
    for (int i = 0; i < MT; ++i)
        #pragma unroll
        for (int j = 0; j < NT; ++j)
            acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0;

    const int KT = K / BK;
    auto issue_stage = [&](uint32_t st_off) {
        cp_async16_u32(sA_wr0 + st_off, gA0, pred0);
        cp_async16_u32(sA_wr1 + st_off, gA1, pred1);
        cp_async16_u32_unpred(sB_wr0 + st_off, gB0);
        cp_async16_u32_unpred(sB_wr1 + st_off, gB1);
        gA0 += BK; gA1 += BK; gB0 += BK; gB1 += BK;
    };

    if (0 < KT) issue_stage(0);
    cp_async_commit();
    if (1 < KT) issue_stage(STAGE_STRIDE);
    cp_async_commit();

    uint32_t af[2][4];
    uint32_t bf[2][NT][2];
    auto load_b = [&](int buf, uint32_t st_off, int kk) {
        uint32_t ra[4], rb[4];
        ldmatrix_x4_u32(ra, sB_rd[0][kk] + st_off);
        ldmatrix_x4_u32(rb, sB_rd[1][kk] + st_off);
        bf[buf][0][0] = ra[0]; bf[buf][0][1] = ra[2];
        bf[buf][1][0] = ra[1]; bf[buf][1][1] = ra[3];
        bf[buf][2][0] = rb[0]; bf[buf][2][1] = rb[2];
        bf[buf][3][0] = rb[1]; bf[buf][3][1] = rb[3];
    };

    uint32_t rd_off = 0;
    uint32_t wr_off = 2 * STAGE_STRIDE;

    cp_async_wait<1>();
    __syncthreads();

    for (int kt = 0; kt < KT; ++kt) {
        load_b(0, rd_off, 0);
        ldmatrix_x4_u32(af[0], sA_rd[0][0] + rd_off);
        #pragma unroll
        for (int i = 0; i < MT; ++i) {
            if (i + 1 < MT) ldmatrix_x4_u32(af[(i + 1) & 1], sA_rd[i + 1][0] + rd_off);
            else load_b(1, rd_off, 1);
            const int cur = i & 1;
            #pragma unroll
            for (int j = 0; j < NT; ++j) mma_s8(acc[i][j], af[cur], bf[0][j]);
        }

        if (kt + 2 < KT) issue_stage(wr_off);
        cp_async_commit();

        ldmatrix_x4_u32(af[0], sA_rd[0][1] + rd_off);
        #pragma unroll
        for (int i = 0; i < MT; ++i) {
            if (i + 1 < MT) ldmatrix_x4_u32(af[(i + 1) & 1], sA_rd[i + 1][1] + rd_off);
            const int cur = i & 1;
            #pragma unroll
            for (int j = 0; j < NT; ++j) mma_s8(acc[i][j], af[cur], bf[1][j]);
        }

        rd_off = (rd_off == 2 * STAGE_STRIDE) ? 0 : (rd_off + STAGE_STRIDE);
        wr_off = (wr_off == 2 * STAGE_STRIDE) ? 0 : (wr_off + STAGE_STRIDE);

        if (kt + 1 < KT) {
            cp_async_wait<1>();
            __syncthreads();
        }
    }

    cp_async_wait<0>();
    __syncthreads();

    half4 svh_reg;
    if constexpr (HAS_SVH) {
        svh_reg = reinterpret_cast<const half4*>(svh + bn)[lane];
    }

    int32_t* s_ep = reinterpret_cast<int32_t*>(smem);
    const int g = lane >> 2;
    const int t = lane & 3;

    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        if (p > 0) __syncthreads();
        const int i_base = p * 2;

        #pragma unroll
        for (int ii = 0; ii < 2; ++ii) {
            const int i = i_base + ii;
            #pragma unroll
            for (int j = 0; j < NT; ++j) {
                int col = wn * WN + j * 8 + t * 2;
                int ep_r0 = wm * 32 + ii * 16 + g;
                int ep_r1 = ep_r0 + 8;
                *reinterpret_cast<int2*>(s_ep + ep_r0 * EP_STRIDE + col) = make_int2(acc[i][j][0], acc[i][j][1]);
                *reinterpret_cast<int2*>(s_ep + ep_r1 * EP_STRIDE + col) = make_int2(acc[i][j][2], acc[i][j][3]);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int rr = 0; rr < 8; ++rr) {
            int r = warp + rr * 8;
            int local_m = (r < 32) ? (i_base * 16 + r) : (64 + i_base * 16 + (r - 32));
            int grow = bm + local_m;
            if (grow >= M) continue;

            int4 vi = reinterpret_cast<const int4*>(s_ep + r * EP_STRIDE)[lane];
            float v0 = static_cast<float>(vi.x);
            float v1 = static_cast<float>(vi.y);
            float v2 = static_cast<float>(vi.z);
            float v3 = static_cast<float>(vi.w);
            float s0 = v0 + v1, d0 = v0 - v1;
            float s1 = v2 + v3, d1 = v2 - v3;
            float h0 = s0 + s1, h1 = d0 + d1;
            float h2 = s0 - s1, h3 = d0 - d1;
            shuffle_had_f4x32(h0, h1, h2, h3, lane);

            float sc = row_scales[grow] * w_scale_r;
            h0 *= sc; h1 *= sc; h2 *= sc; h3 *= sc;

            if constexpr (OUT_F32) {
                if constexpr (HAS_SVH) {
                    h0 *= __half2float(__low2half(svh_reg.x));
                    h1 *= __half2float(__high2half(svh_reg.x));
                    h2 *= __half2float(__low2half(svh_reg.y));
                    h3 *= __half2float(__high2half(svh_reg.y));
                }
                float* dst = reinterpret_cast<float*>(Y) + static_cast<size_t>(grow) * ldy + bn;
                reinterpret_cast<float4*>(dst)[lane] = make_float4(h0, h1, h2, h3);
            } else {
                half4 out_h;
                out_h.x = __floats2half2_rn(h0, h1);
                out_h.y = __floats2half2_rn(h2, h3);
                if constexpr (HAS_SVH) {
                    out_h.x = __hmul2(out_h.x, svh_reg.x);
                    out_h.y = __hmul2(out_h.y, svh_reg.y);
                }
                half* dst = reinterpret_cast<half*>(Y) + static_cast<size_t>(grow) * ldy + bn;
                reinterpret_cast<half4*>(dst)[lane] = out_h;
            }
        }
    }
}

}

namespace ig64 {

constexpr int BM = 64, BN = 128, BK = 64;
constexpr int WARPS_M = 1, WARPS_N = 4, THREADS = WARPS_M * WARPS_N * 32;
constexpr int WM = BM / WARPS_M, WN = BN / WARPS_N;
constexpr int MT = WM / 16, NT = WN / 8;
constexpr int STAGES = 3;
constexpr int GROUP_M = 8;
constexpr int A_STAGE = BM * BK;
constexpr int B_STAGE = BN * BK;
constexpr int STAGE_STRIDE = A_STAGE + B_STAGE;
constexpr int SMEM_BYTES = STAGES * STAGE_STRIDE;
constexpr int EP_STRIDE = 132;

static_assert(SMEM_BYTES == 36864, "expected 36 KB shared memory");
static_assert(32 * EP_STRIDE * static_cast<int>(sizeof(int32_t)) <= SMEM_BYTES, "epilogue overflow");

template <bool OUT_F32, bool HAS_SVH>
__global__ void __launch_bounds__(THREADS, 2)
igemm_had_kernel(
    const int8_t* __restrict__ A,
    const int8_t* __restrict__ B,
    void* __restrict__ Y,
    const float* __restrict__ row_scales,
    const half* __restrict__ svh,
    const float w_scale_r,
    const int M,
    const int N,
    const int K,
    const int64_t ldy
) {
    __shared__ __align__(16) int8_t smem[SMEM_BYTES];
    const uint32_t smem_base = ig::smem_u32(smem);

    const int grid_n = gridDim.x;
    const int grid_m = gridDim.y;
    const int bid = blockIdx.y * grid_n + blockIdx.x;
    const int group_size = GROUP_M * grid_n;
    const int group = bid / group_size;
    const int first_m = group * GROUP_M;
    const int gm_eff = min(GROUP_M, grid_m - first_m);
    const int in_group = bid - group * group_size;
    const int bm = (first_m + in_group % gm_eff) * BM;
    const int bn = (in_group / gm_eff) * BN;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wn = warp;

    const int r0 = tid >> 2, ch0 = tid & 3;
    const int sw0 = ch0 ^ ((r0 >> 1) & 3);
    const bool pred0 = (bm + r0) < M;
    const bool pred1 = (bm + r0 + 32) < M;

    const int8_t* gA0 = A + static_cast<size_t>(pred0 ? (bm + r0) : 0) * K + ch0 * 16;
    const int8_t* gA1 = A + static_cast<size_t>(pred1 ? (bm + r0 + 32) : 0) * K + ch0 * 16;
    const int8_t* gB0 = B + static_cast<size_t>(bn + r0) * K + ch0 * 16;
    const int8_t* gB1 = B + static_cast<size_t>(bn + r0 + 32) * K + ch0 * 16;
    const int8_t* gB2 = B + static_cast<size_t>(bn + r0 + 64) * K + ch0 * 16;
    const int8_t* gB3 = B + static_cast<size_t>(bn + r0 + 96) * K + ch0 * 16;

    const uint32_t sA_wr0 = smem_base + r0 * BK + sw0 * 16;
    const uint32_t sA_wr1 = smem_base + (r0 + 32) * BK + sw0 * 16;
    const uint32_t sB_wr0 = smem_base + A_STAGE + r0 * BK + sw0 * 16;
    const uint32_t sB_wr1 = smem_base + A_STAGE + (r0 + 32) * BK + sw0 * 16;
    const uint32_t sB_wr2 = smem_base + A_STAGE + (r0 + 64) * BK + sw0 * 16;
    const uint32_t sB_wr3 = smem_base + A_STAGE + (r0 + 96) * BK + sw0 * 16;

    const int lrow = lane & 15;
    const int lchunk = lane >> 4;
    uint32_t sA_rd[MT][2];
    #pragma unroll
    for (int i = 0; i < MT; ++i) {
        int ra = i * 16 + lrow;
        int sw = (ra >> 1) & 3;
        sA_rd[i][0] = smem_base + ra * BK + (lchunk ^ sw) * 16;
        sA_rd[i][1] = smem_base + ra * BK + ((2 + lchunk) ^ sw) * 16;
    }
    uint32_t sB_rd[2][2];
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        int rb = wn * WN + j * 16 + lrow;
        int sw = (rb >> 1) & 3;
        sB_rd[j][0] = smem_base + A_STAGE + rb * BK + (lchunk ^ sw) * 16;
        sB_rd[j][1] = smem_base + A_STAGE + rb * BK + ((2 + lchunk) ^ sw) * 16;
    }

    int32_t acc[MT][NT][4];
    #pragma unroll
    for (int i = 0; i < MT; ++i)
        #pragma unroll
        for (int j = 0; j < NT; ++j)
            acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0;

    const int KT = K / BK;
    auto issue_stage = [&](uint32_t st_off) {
        ig::cp_async16_u32(sA_wr0 + st_off, gA0, pred0);
        ig::cp_async16_u32(sA_wr1 + st_off, gA1, pred1);
        ig::cp_async16_u32_unpred(sB_wr0 + st_off, gB0);
        ig::cp_async16_u32_unpred(sB_wr1 + st_off, gB1);
        ig::cp_async16_u32_unpred(sB_wr2 + st_off, gB2);
        ig::cp_async16_u32_unpred(sB_wr3 + st_off, gB3);
        gA0 += BK; gA1 += BK; gB0 += BK; gB1 += BK; gB2 += BK; gB3 += BK;
    };

    if (0 < KT) issue_stage(0);
    ig::cp_async_commit();
    if (1 < KT) issue_stage(STAGE_STRIDE);
    ig::cp_async_commit();

    uint32_t af[2][4];
    uint32_t bf[2][NT][2];
    auto load_b = [&](int buf, uint32_t st_off, int kk) {
        uint32_t ra[4], rb[4];
        ig::ldmatrix_x4_u32(ra, sB_rd[0][kk] + st_off);
        ig::ldmatrix_x4_u32(rb, sB_rd[1][kk] + st_off);
        bf[buf][0][0] = ra[0]; bf[buf][0][1] = ra[2];
        bf[buf][1][0] = ra[1]; bf[buf][1][1] = ra[3];
        bf[buf][2][0] = rb[0]; bf[buf][2][1] = rb[2];
        bf[buf][3][0] = rb[1]; bf[buf][3][1] = rb[3];
    };

    uint32_t rd_off = 0;
    uint32_t wr_off = 2 * STAGE_STRIDE;

    ig::cp_async_wait<1>();
    __syncthreads();

    for (int kt = 0; kt < KT; ++kt) {
        load_b(0, rd_off, 0);
        ig::ldmatrix_x4_u32(af[0], sA_rd[0][0] + rd_off);
        #pragma unroll
        for (int i = 0; i < MT; ++i) {
            if (i + 1 < MT) ig::ldmatrix_x4_u32(af[(i + 1) & 1], sA_rd[i + 1][0] + rd_off);
            else load_b(1, rd_off, 1);
            const int cur = i & 1;
            #pragma unroll
            for (int j = 0; j < NT; ++j) ig::mma_s8(acc[i][j], af[cur], bf[0][j]);
        }

        if (kt + 2 < KT) issue_stage(wr_off);
        ig::cp_async_commit();

        ig::ldmatrix_x4_u32(af[0], sA_rd[0][1] + rd_off);
        #pragma unroll
        for (int i = 0; i < MT; ++i) {
            if (i + 1 < MT) ig::ldmatrix_x4_u32(af[(i + 1) & 1], sA_rd[i + 1][1] + rd_off);
            const int cur = i & 1;
            #pragma unroll
            for (int j = 0; j < NT; ++j) ig::mma_s8(acc[i][j], af[cur], bf[1][j]);
        }

        rd_off = (rd_off == 2 * STAGE_STRIDE) ? 0 : (rd_off + STAGE_STRIDE);
        wr_off = (wr_off == 2 * STAGE_STRIDE) ? 0 : (wr_off + STAGE_STRIDE);

        if (kt + 1 < KT) {
            ig::cp_async_wait<1>();
            __syncthreads();
        }
    }

    ig::cp_async_wait<0>();
    __syncthreads();

    half4 svh_reg;
    if constexpr (HAS_SVH) {
        svh_reg = reinterpret_cast<const half4*>(svh + bn)[lane];
    }

    int32_t* s_ep = reinterpret_cast<int32_t*>(smem);
    const int g = lane >> 2;
    const int t = lane & 3;

    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        if (p > 0) __syncthreads();
        const int i_base = p * 2;

        #pragma unroll
        for (int ii = 0; ii < 2; ++ii) {
            const int i = i_base + ii;
            #pragma unroll
            for (int j = 0; j < NT; ++j) {
                int col = wn * WN + j * 8 + t * 2;
                int ep_r0 = ii * 16 + g;
                int ep_r1 = ep_r0 + 8;
                *reinterpret_cast<int2*>(s_ep + ep_r0 * EP_STRIDE + col) = make_int2(acc[i][j][0], acc[i][j][1]);
                *reinterpret_cast<int2*>(s_ep + ep_r1 * EP_STRIDE + col) = make_int2(acc[i][j][2], acc[i][j][3]);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int rr = 0; rr < 8; ++rr) {
            int r = warp + rr * 4;
            int grow = bm + i_base * 16 + r;
            if (grow >= M) continue;

            int4 vi = reinterpret_cast<const int4*>(s_ep + r * EP_STRIDE)[lane];
            float v0 = static_cast<float>(vi.x);
            float v1 = static_cast<float>(vi.y);
            float v2 = static_cast<float>(vi.z);
            float v3 = static_cast<float>(vi.w);
            float s0 = v0 + v1, d0 = v0 - v1;
            float s1 = v2 + v3, d1 = v2 - v3;
            float h0 = s0 + s1, h1 = d0 + d1;
            float h2 = s0 - s1, h3 = d0 - d1;
            shuffle_had_f4x32(h0, h1, h2, h3, lane);

            float sc = row_scales[grow] * w_scale_r;
            h0 *= sc; h1 *= sc; h2 *= sc; h3 *= sc;

            if constexpr (OUT_F32) {
                if constexpr (HAS_SVH) {
                    h0 *= __half2float(__low2half(svh_reg.x));
                    h1 *= __half2float(__high2half(svh_reg.x));
                    h2 *= __half2float(__low2half(svh_reg.y));
                    h3 *= __half2float(__high2half(svh_reg.y));
                }
                float* dst = reinterpret_cast<float*>(Y) + static_cast<size_t>(grow) * ldy + bn;
                reinterpret_cast<float4*>(dst)[lane] = make_float4(h0, h1, h2, h3);
            } else {
                half4 out_h;
                out_h.x = __floats2half2_rn(h0, h1);
                out_h.y = __floats2half2_rn(h2, h3);
                if constexpr (HAS_SVH) {
                    out_h.x = __hmul2(out_h.x, svh_reg.x);
                    out_h.y = __hmul2(out_h.y, svh_reg.y);
                }
                half* dst = reinterpret_cast<half*>(Y) + static_cast<size_t>(grow) * ldy + bn;
                reinterpret_cast<half4*>(dst)[lane] = out_h;
            }
        }
    }
}

}

std::once_flag g_igemm_init_flag;

void igemm_had_quant_int8(
    const half* A,
    int8_t* xq,
    float* row_scales,
    const half* suh,
    int M,
    int K,
    cudaStream_t stream
) {
    if (M <= 0 || K <= 0) return;
    if ((K % 128) != 0 || K > 24576) {
        throw std::runtime_error("igemm_had_quant_int8: K must be multiple of 128 and <= 24576");
    }
    const size_t smem = static_cast<size_t>(K) * sizeof(half);
    const float mma_scale = kInvSqrt128 * 4.0f;
    had_r_128_quant_int8_smem_mma_kernel<true><<<M, 256, smem, stream>>>(
        reinterpret_cast<const uint4*>(A),
        xq,
        row_scales,
        reinterpret_cast<const uint4*>(suh),
        K,
        mma_scale);
    cuda_check(cudaPeekAtLastError());
}

void igemm_reconstruct_int8_slice(
    int8_t* wq,
    const uint16_t* trellis,
    int K,
    int full_n,
    int n_offset,
    int slice_n,
    int bits,
    bool half_k,
    cudaStream_t stream
) {
    if (slice_n <= 0 || K <= 0) return;
    if ((K % 128) != 0 || (slice_n % 32) != 0 || (n_offset % 32) != 0 || n_offset + slice_n > full_n) {
        throw std::runtime_error("igemm_reconstruct_int8_slice: invalid alignment or bounds");
    }
    dim3 grid(slice_n / 32, K / 128);
    const int packed_blocks_n = full_n / 16;
    const int packed_n_offset = n_offset / 16;

    if (half_k && bits == 3) {
        reconstruct_int8_kernel<3, true><<<grid, 256, 0, stream>>>(wq, trellis, packed_blocks_n, packed_n_offset, K);
    } else if (!half_k && bits == 4) {
        reconstruct_int8_kernel<4, false><<<grid, 256, 0, stream>>>(wq, trellis, packed_blocks_n, packed_n_offset, K);
    } else if (!half_k && bits == 5) {
        reconstruct_int8_kernel<5, false><<<grid, 256, 0, stream>>>(wq, trellis, packed_blocks_n, packed_n_offset, K);
    } else if (!half_k && bits == 6) {
        reconstruct_int8_kernel<6, false><<<grid, 256, 0, stream>>>(wq, trellis, packed_blocks_n, packed_n_offset, K);
    } else {
        throw std::runtime_error("igemm_reconstruct_int8_slice: unsupported bitrate");
    }
    cuda_check(cudaPeekAtLastError());
}

void igemm_had_matmul_slice(
    const int8_t* xq,
    const int8_t* wq,
    void* Y_col_ptr,
    const float* row_scales,
    const half* svh_slice,
    int M,
    int N_slice,
    int K,
    int ldy,
    bool out_f32,
    cudaStream_t stream
) {
    if (M <= 0 || N_slice <= 0 || K <= 0) return;
    if ((K % 64) != 0 || (N_slice % 128) != 0) {
        throw std::runtime_error("igemm_had_matmul_slice: requires K % 64 == 0 and N_slice % 128 == 0");
    }
    const float w_scale_r = kReconInt8ScaleMul1 * kInvSqrt128;
    const int ctas_128 = (N_slice / ig::BN) * CEIL_DIVIDE(M, ig::BM);
    if (ctas_128 <= 35) {
        dim3 block(ig64::THREADS);
        dim3 grid(N_slice / ig64::BN, CEIL_DIVIDE(M, ig64::BM));
        if (out_f32) {
            ig64::igemm_had_kernel<true, true><<<grid, block, 0, stream>>>(
                xq, wq, Y_col_ptr, row_scales, svh_slice, w_scale_r, M, N_slice, K, ldy);
        } else {
            ig64::igemm_had_kernel<false, true><<<grid, block, 0, stream>>>(
                xq, wq, Y_col_ptr, row_scales, svh_slice, w_scale_r, M, N_slice, K, ldy);
        }
    } else {
        dim3 block(ig::THREADS);
        dim3 grid(N_slice / ig::BN, CEIL_DIVIDE(M, ig::BM));
        if (out_f32) {
            ig::igemm_had_kernel<true, true><<<grid, block, 0, stream>>>(
                xq, wq, Y_col_ptr, row_scales, svh_slice, w_scale_r, M, N_slice, K, ldy);
        } else {
            ig::igemm_had_kernel<false, true><<<grid, block, 0, stream>>>(
                xq, wq, Y_col_ptr, row_scales, svh_slice, w_scale_r, M, N_slice, K, ldy);
        }
    }
    cuda_check(cudaPeekAtLastError());
}

}

void igemm_had_init(int device) {
    std::call_once(g_igemm_init_flag, [device]() {
        cuda_check(cudaSetDevice(device));
        const void* fns[4] = {
            reinterpret_cast<const void*>(ig::igemm_had_kernel<false, true>),
            reinterpret_cast<const void*>(ig::igemm_had_kernel<true, true>),
            reinterpret_cast<const void*>(ig64::igemm_had_kernel<false, true>),
            reinterpret_cast<const void*>(ig64::igemm_had_kernel<true, true>),
        };
        for (const void* fn : fns) {
            cuda_check(cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
        }
    });
}

void exl3_linear_prefill_int8_launch(
    const half* A,
    const uint16_t* trellis,
    const half* suh,
    const half* svh,
    void* C,
    int M,
    int K,
    int full_n,
    int bits,
    bool half_k,
    bool out_f32,
    void* work_buf,
    size_t work_bytes,
    size_t max_wq_bytes,
    cudaStream_t stream
) {
    if (M <= 0 || full_n <= 0 || K <= 0) return;

    const size_t xq_bytes = align256(static_cast<size_t>(M) * K);
    const size_t rs_bytes = align256(static_cast<size_t>(M) * sizeof(float));
    if (xq_bytes + rs_bytes >= work_bytes) {
        throw std::runtime_error("exl3_linear_prefill_int8_launch: work_buf too small for xq/row_scales");
    }
    const size_t wq_avail = work_bytes - xq_bytes - rs_bytes;
    const size_t wq_cap = std::min(wq_avail, max_wq_bytes);

    const int max_n = static_cast<int>((wq_cap / static_cast<size_t>(K)) & ~static_cast<size_t>(127));
    if (max_n < 128) {
        throw std::runtime_error("exl3_linear_prefill_int8_launch: wq_cap too small for K=" + std::to_string(K));
    }

    int slice_n = full_n;
    if (full_n > max_n) {
        const int n_slices = (full_n + max_n - 1) / max_n;
        const int bal = ((full_n + n_slices - 1) / n_slices + 127) & ~127;
        slice_n = std::min(bal, max_n);
    }

    const size_t wq_bytes = align256(static_cast<size_t>(slice_n) * K);
    uint8_t* p = static_cast<uint8_t*>(work_buf);
    int8_t* wq = reinterpret_cast<int8_t*>(p);
    int8_t* xq = reinterpret_cast<int8_t*>(p + wq_bytes);
    float* row_scales = reinterpret_cast<float*>(p + wq_bytes + xq_bytes);

    igemm_had_quant_int8(A, xq, row_scales, suh, M, K, stream);

    for (int n_offset = 0; n_offset < full_n; n_offset += slice_n) {
        const int cur_n = std::min(slice_n, full_n - n_offset);
        igemm_reconstruct_int8_slice(wq, trellis, K, full_n, n_offset, cur_n, bits, half_k, stream);
        void* y_col = out_f32
            ? static_cast<void*>(static_cast<float*>(C) + n_offset)
            : static_cast<void*>(static_cast<half*>(C) + n_offset);
        igemm_had_matmul_slice(xq, wq, y_col, row_scales, svh + n_offset, M, cur_n, K, full_n, out_f32, stream);
    }
}

void exl3_linear_prefill_swiglu_int8_launch(
    const half* gate_f16,
    const half* up_f16,
    const uint16_t* trellis,
    const half* suh,
    const half* svh,
    void* C,
    int M,
    int K,
    int full_n,
    int bits,
    bool half_k,
    bool out_f32,
    void* work_buf,
    size_t work_bytes,
    size_t max_wq_bytes,
    cudaStream_t stream
) {
    if (M <= 0 || full_n <= 0 || K <= 0) return;

    const size_t xq_bytes = align256(static_cast<size_t>(M) * K);
    const size_t rs_bytes = align256(static_cast<size_t>(M) * sizeof(float));
    if (xq_bytes + rs_bytes >= work_bytes) {
        throw std::runtime_error("exl3_linear_prefill_swiglu_int8_launch: work_buf too small");
    }
    const size_t wq_avail = work_bytes - xq_bytes - rs_bytes;
    const size_t wq_cap = std::min(wq_avail, max_wq_bytes);

    const int max_n = static_cast<int>((wq_cap / static_cast<size_t>(K)) & ~static_cast<size_t>(127));
    if (max_n < 128) {
        throw std::runtime_error("exl3_linear_prefill_swiglu_int8_launch: wq_cap too small");
    }

    int slice_n = full_n;
    if (full_n > max_n) {
        const int n_slices = (full_n + max_n - 1) / max_n;
        const int bal = ((full_n + n_slices - 1) / n_slices + 127) & ~127;
        slice_n = std::min(bal, max_n);
    }

    const size_t wq_bytes = align256(static_cast<size_t>(slice_n) * K);
    uint8_t* p = static_cast<uint8_t*>(work_buf);
    int8_t* wq = reinterpret_cast<int8_t*>(p);
    int8_t* xq = reinterpret_cast<int8_t*>(p + wq_bytes);
    float* row_scales = reinterpret_cast<float*>(p + wq_bytes + xq_bytes);

    if ((K % 128) != 0 || K > 24576) {
        throw std::runtime_error("exl3_linear_prefill_swiglu_int8_launch: invalid K");
    }
    const size_t smem = static_cast<size_t>(K) * sizeof(half);
    const float mma_scale = kInvSqrt128 * 4.0f;
    had_r_128_quant_int8_smem_mma_kernel<true, true><<<M, 256, smem, stream>>>(
        reinterpret_cast<const uint4*>(gate_f16),
        xq,
        row_scales,
        reinterpret_cast<const uint4*>(suh),
        K,
        mma_scale,
        reinterpret_cast<const uint4*>(up_f16));
    cuda_check(cudaPeekAtLastError());

    for (int n_offset = 0; n_offset < full_n; n_offset += slice_n) {
        const int cur_n = std::min(slice_n, full_n - n_offset);
        igemm_reconstruct_int8_slice(wq, trellis, K, full_n, n_offset, cur_n, bits, half_k, stream);
        void* y_col = out_f32
            ? static_cast<void*>(static_cast<float*>(C) + n_offset)
            : static_cast<void*>(static_cast<half*>(C) + n_offset);
        igemm_had_matmul_slice(xq, wq, y_col, row_scales, svh + n_offset, M, cur_n, K, full_n, out_f32, stream);
    }
}

}
