#include "attention_decode.cuh"
#include "../common/cuda_utils.hpp"

#include <cfloat>
#include <cstdint>
#include <mutex>
#include <stdexcept>

namespace mge::ops {

namespace {

constexpr int kHeadDim = 128;
constexpr int kGqa = 16;
constexpr int kU4PerRow = kHeadDim / 8;
constexpr float kLog2E = 1.4426950408889634f;

__device__ __forceinline__ size_t partial_o_idx(int row, int qh, int split, int n_q_heads, int num_splits) {
    return ((static_cast<size_t>(row) * n_q_heads + qh) * num_splits + split) * kHeadDim;
}

__device__ __forceinline__ size_t partial_ml_idx(int row, int qh, int split, int n_q_heads, int num_splits) {
    return (static_cast<size_t>(row) * n_q_heads + qh) * num_splits + split;
}

__device__ __forceinline__ int compute_active_splits(int committed_len, int sw, int num_splits, bool is_swa, int k_bc) {
    const int span = is_swa ? min(committed_len, sw + kMaxSpecRows) : committed_len;
    const int tiles = (span + k_bc - 1) / k_bc;
    return min(num_splits, max(1, tiles));
}

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t* r, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(smem_u32(p)));
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t* r, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(smem_u32(p)));
}

__device__ __forceinline__ void mma_m16n8k16_f16(uint32_t* d, const uint32_t* a, const uint32_t* b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                 "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                 : "+r"(d[0]), "+r"(d[1])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
                   "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void mma_m16n8k16_f32(float* d, const uint32_t* a, const uint32_t* b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
                   "r"(b[0]), "r"(b[1]));
}

#ifndef MGE_GLOBAL_P2_QK_FP32
#define MGE_GLOBAL_P2_QK_FP32 1
#endif

__device__ __forceinline__ float ptx_exp2f(float x) {
    float r;
    asm volatile("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ uint32_t pack_half2(float a, float b) {
    half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ float2 unpack_half2(uint32_t u) {
    return __half22float2(*reinterpret_cast<const half2*>(&u));
}

__device__ __forceinline__ int swz_u4(int row, int u4_col) {
    return row * kU4PerRow + (u4_col ^ (row & 7));
}

__device__ __forceinline__ half2 ldcs_half2(const half2* p) {
    uint32_t u = __ldcs(reinterpret_cast<const uint32_t*>(p));
    return *reinterpret_cast<const half2*>(&u);
}

__device__ __forceinline__ void load_global_compressed_4_bc32(
    const kv::KvCacheView& kv,
    int layer_local_idx,
    int kvh,
    int k0,
    int s_hi,
    int t_row,
    int t_u4,
    int grp,
    uint32_t kc[4],
    uint32_t vc[4],
    half2 kp[4],
    half2 vp[4]
) {
    const int pg = kv.page_table[k0 >> kv::kPageShift];
    const half2 zero_p = __halves2half2(__float2half_rn(0.0f), __float2half_rn(0.0f));
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int r = it * 8 + t_row;
        if ((k0 + r) < s_hi) {
            const size_t coff = kv::g_codes_off(layer_local_idx, kv.max_pages, pg, kvh, r) + t_u4;
            const size_t poff = kv::g_params_off(layer_local_idx, kv.max_pages, pg, kvh, r) + grp;
            kc[it] = __ldcs(kv.global_k_codes + coff);
            vc[it] = __ldcs(kv.global_v_codes + coff);
            kp[it] = ldcs_half2(kv.global_k_params + poff);
            vp[it] = ldcs_half2(kv.global_v_params + poff);
        } else {
            kc[it] = 0u; vc[it] = 0u; kp[it] = zero_p; vp[it] = zero_p;
        }
    }
}

__device__ __forceinline__ void dequant_global_4_to_smem_bc32(
    uint4* s_k,
    uint4* s_v,
    int t_row,
    int t_u4,
    const uint32_t kc[4],
    const uint32_t vc[4],
    const half2 kp[4],
    const half2 vp[4]
) {
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int r = it * 8 + t_row;
        s_k[swz_u4(r, t_u4)] = kv::asym_int4_dequant_u32_to_half8(
            kc[it], __half2half2(kp[it].x), __half2half2(kp[it].y));
        s_v[swz_u4(r, t_u4)] = kv::asym_int4_dequant_u32_to_half8(
            vc[it], __half2half2(vp[it].x), __half2half2(vp[it].y));
    }
}

__device__ __forceinline__ void load_global_compressed_4_bc64(
    const kv::KvCacheView& kv,
    int layer_local_idx,
    int kvh,
    int k0,
    int s_hi,
    int t_row,
    int t_u4,
    int grp,
    uint32_t kc[4],
    uint32_t vc[4],
    half2 kp[4],
    half2 vp[4]
) {
    const int pg0 = kv.page_table[k0 >> kv::kPageShift];
    const bool has_pg1 = (k0 + kv::kPageSize) < s_hi;
    const int pg1 = has_pg1 ? kv.page_table[(k0 >> kv::kPageShift) + 1] : 0;
    const half2 zero_p = __halves2half2(__float2half_rn(0.0f), __float2half_rn(0.0f));

    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int pr = it * 16 + t_row;
        if ((k0 + pr) < s_hi) {
            const size_t coff = kv::g_codes_off(layer_local_idx, kv.max_pages, pg0, kvh, pr) + t_u4;
            const size_t poff = kv::g_params_off(layer_local_idx, kv.max_pages, pg0, kvh, pr) + grp;
            kc[it] = __ldcs(kv.global_k_codes + coff);
            vc[it] = __ldcs(kv.global_v_codes + coff);
            kp[it] = ldcs_half2(kv.global_k_params + poff);
            vp[it] = ldcs_half2(kv.global_v_params + poff);
        } else {
            kc[it] = 0u; vc[it] = 0u; kp[it] = zero_p; vp[it] = zero_p;
        }
    }
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int pr = it * 16 + t_row;
        const int r = 32 + pr;
        if (has_pg1 && (k0 + r) < s_hi) {
            const size_t coff = kv::g_codes_off(layer_local_idx, kv.max_pages, pg1, kvh, pr) + t_u4;
            const size_t poff = kv::g_params_off(layer_local_idx, kv.max_pages, pg1, kvh, pr) + grp;
            kc[2 + it] = __ldcs(kv.global_k_codes + coff);
            vc[2 + it] = __ldcs(kv.global_v_codes + coff);
            kp[2 + it] = ldcs_half2(kv.global_k_params + poff);
            vp[2 + it] = ldcs_half2(kv.global_v_params + poff);
        } else {
            kc[2 + it] = 0u; vc[2 + it] = 0u; kp[2 + it] = zero_p; vp[2 + it] = zero_p;
        }
    }
}

__device__ __forceinline__ void dequant_global_4_to_smem_bc64(
    uint4* s_k,
    uint4* s_v,
    int t_row,
    int t_u4,
    const uint32_t kc[4],
    const uint32_t vc[4],
    const half2 kp[4],
    const half2 vp[4]
) {
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int r = it * 16 + t_row;
        s_k[swz_u4(r, t_u4)] = kv::asym_int4_dequant_u32_to_half8(
            kc[it], __half2half2(kp[it].x), __half2half2(kp[it].y));
        s_v[swz_u4(r, t_u4)] = kv::asym_int4_dequant_u32_to_half8(
            vc[it], __half2half2(vp[it].x), __half2half2(vp[it].y));
    }
}

template <bool IS_SWA>
__device__ __forceinline__ void load_inflight_u4(
    const kv::KvCacheView& kv,
    int layer_local_idx,
    int kvh,
    int row,
    int t_u4,
    uint4& out_k,
    uint4& out_v
) {
    if constexpr (IS_SWA) {
        const size_t off = kv::inf_swa_off(layer_local_idx, kvh, row);
        out_k = reinterpret_cast<const uint4*>(kv.inflight_swa_k + off)[t_u4];
        out_v = reinterpret_cast<const uint4*>(kv.inflight_swa_v + off)[t_u4];
    } else {
        const int grp = t_u4 >> 2;
        const size_t coff = kv::inf_g_codes_off(layer_local_idx, kvh, row) + t_u4;
        const size_t poff = kv::inf_g_params_off(layer_local_idx, kvh, row) + grp;
        const half2 k_par = kv.inflight_global_k_params[poff];
        const half2 v_par = kv.inflight_global_v_params[poff];
        out_k = kv::asym_int4_dequant_u32_to_half8(
            kv.inflight_global_k_codes[coff], __half2half2(k_par.x), __half2half2(k_par.y));
        out_v = kv::asym_int4_dequant_u32_to_half8(
            kv.inflight_global_v_codes[coff], __half2half2(v_par.x), __half2half2(v_par.y));
    }
}

template <bool QK_FP32>
__device__ __forceinline__ void warp_attend_tile16(
    const uint32_t q_frag[8][4],
    const uint4* s_k,
    const uint4* s_v,
    int n16_offset,
    int k_ld_row,
    int k_ld_u4_off,
    int v_ld_row_off,
    int v_ld_u4_off,
    int t,
    float sm_scale_log2,
    uint16_t valid_col_mask,
    float& m0,
    float& m1,
    float& l0,
    float& l1,
    float o_acc[16][4]
) {
    float s_f[2][4];
    float rm0 = -FLT_MAX, rm1 = -FLT_MAX;
    const int k_row_base = n16_offset * 16 + k_ld_row;

    if constexpr (QK_FP32) {
        float s_acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int c_u4 = ks * 2 + k_ld_u4_off;
            uint32_t b[4];
            ldmatrix_x4(b, &s_k[swz_u4(k_row_base, c_u4)]);
            uint32_t b0[2] = {b[0], b[1]};
            uint32_t b1[2] = {b[2], b[3]};
            mma_m16n8k16_f32(s_acc[0], q_frag[ks], b0);
            mma_m16n8k16_f32(s_acc[1], q_frag[ks], b1);
        }
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            const int ca = n * 8 + t * 2;
            const bool va = ((valid_col_mask >> ca) & 1u) != 0u;
            const bool vb = ((valid_col_mask >> (ca + 1)) & 1u) != 0u;
            s_f[n][0] = va ? (s_acc[n][0] * sm_scale_log2) : -FLT_MAX;
            s_f[n][1] = vb ? (s_acc[n][1] * sm_scale_log2) : -FLT_MAX;
            s_f[n][2] = va ? (s_acc[n][2] * sm_scale_log2) : -FLT_MAX;
            s_f[n][3] = vb ? (s_acc[n][3] * sm_scale_log2) : -FLT_MAX;
            rm0 = fmaxf(rm0, fmaxf(s_f[n][0], s_f[n][1]));
            rm1 = fmaxf(rm1, fmaxf(s_f[n][2], s_f[n][3]));
        }
    } else {
        uint32_t s_h[2][2] = {{0u, 0u}, {0u, 0u}};
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int c_u4 = ks * 2 + k_ld_u4_off;
            uint32_t b[4];
            ldmatrix_x4(b, &s_k[swz_u4(k_row_base, c_u4)]);
            uint32_t b0[2] = {b[0], b[1]};
            uint32_t b1[2] = {b[2], b[3]};
            mma_m16n8k16_f16(s_h[0], q_frag[ks], b0);
            mma_m16n8k16_f16(s_h[1], q_frag[ks], b1);
        }
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            const float2 f0 = unpack_half2(s_h[n][0]);
            const float2 f1 = unpack_half2(s_h[n][1]);
            const int ca = n * 8 + t * 2;
            const bool va = ((valid_col_mask >> ca) & 1u) != 0u;
            const bool vb = ((valid_col_mask >> (ca + 1)) & 1u) != 0u;
            s_f[n][0] = va ? (f0.x * sm_scale_log2) : -FLT_MAX;
            s_f[n][1] = vb ? (f0.y * sm_scale_log2) : -FLT_MAX;
            s_f[n][2] = va ? (f1.x * sm_scale_log2) : -FLT_MAX;
            s_f[n][3] = vb ? (f1.y * sm_scale_log2) : -FLT_MAX;
            rm0 = fmaxf(rm0, fmaxf(s_f[n][0], s_f[n][1]));
            rm1 = fmaxf(rm1, fmaxf(s_f[n][2], s_f[n][3]));
        }
    }

    rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
    rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
    rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
    rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));

    const float p00 = (s_f[0][0] == -FLT_MAX) ? 0.0f : ptx_exp2f(s_f[0][0] - rm0);
    const float p01 = (s_f[0][1] == -FLT_MAX) ? 0.0f : ptx_exp2f(s_f[0][1] - rm0);
    const float p02 = (s_f[0][2] == -FLT_MAX) ? 0.0f : ptx_exp2f(s_f[0][2] - rm1);
    const float p03 = (s_f[0][3] == -FLT_MAX) ? 0.0f : ptx_exp2f(s_f[0][3] - rm1);
    const float p10 = (s_f[1][0] == -FLT_MAX) ? 0.0f : ptx_exp2f(s_f[1][0] - rm0);
    const float p11 = (s_f[1][1] == -FLT_MAX) ? 0.0f : ptx_exp2f(s_f[1][1] - rm0);
    const float p12 = (s_f[1][2] == -FLT_MAX) ? 0.0f : ptx_exp2f(s_f[1][2] - rm1);
    const float p13 = (s_f[1][3] == -FLT_MAX) ? 0.0f : ptx_exp2f(s_f[1][3] - rm1);

    float psum0 = p00 + p01 + p10 + p11;
    float psum1 = p02 + p03 + p12 + p13;
    psum0 += __shfl_xor_sync(0xffffffffu, psum0, 1);
    psum0 += __shfl_xor_sync(0xffffffffu, psum0, 2);
    psum1 += __shfl_xor_sync(0xffffffffu, psum1, 1);
    psum1 += __shfl_xor_sync(0xffffffffu, psum1, 2);

    const float m_new0 = fmaxf(m0, rm0);
    const float m_new1 = fmaxf(m1, rm1);
    const float alpha0 = (m0 == -FLT_MAX) ? 0.0f : ptx_exp2f(m0 - m_new0);
    const float alpha1 = (m1 == -FLT_MAX) ? 0.0f : ptx_exp2f(m1 - m_new1);
    const float beta0 = (rm0 == -FLT_MAX) ? 0.0f : (psum0 * ptx_exp2f(rm0 - m_new0));
    const float beta1 = (rm1 == -FLT_MAX) ? 0.0f : (psum1 * ptx_exp2f(rm1 - m_new1));
    l0 = l0 * alpha0 + beta0;
    l1 = l1 * alpha1 + beta1;
    m0 = m_new0;
    m1 = m_new1;

    #pragma unroll
    for (int dn8 = 0; dn8 < 16; ++dn8) {
        o_acc[dn8][0] *= alpha0;
        o_acc[dn8][1] *= alpha0;
        o_acc[dn8][2] *= alpha1;
        o_acc[dn8][3] *= alpha1;
    }

    const float inv_p0 = (psum0 > 0.0f) ? (1.0f / psum0) : 0.0f;
    const float inv_p1 = (psum1 > 0.0f) ? (1.0f / psum1) : 0.0f;
    uint32_t p_frag[4] = {
        pack_half2(p00 * inv_p0, p01 * inv_p0),
        pack_half2(p02 * inv_p1, p03 * inv_p1),
        pack_half2(p10 * inv_p0, p11 * inv_p0),
        pack_half2(p12 * inv_p1, p13 * inv_p1),
    };

    const int v_row = n16_offset * 16 + v_ld_row_off;
    #pragma unroll
    for (int dn16 = 0; dn16 < 8; ++dn16) {
        const int v_u4 = dn16 * 2 + v_ld_u4_off;
        uint32_t vf[4];
        ldmatrix_x4_trans(vf, &s_v[swz_u4(v_row, v_u4)]);
        uint32_t v0[2] = {vf[0], vf[1]};
        uint32_t v1[2] = {vf[2], vf[3]};
        uint32_t to0[2] = {0u, 0u};
        uint32_t to1[2] = {0u, 0u};
        mma_m16n8k16_f16(to0, p_frag, v0);
        mma_m16n8k16_f16(to1, p_frag, v1);
        const float2 f00 = unpack_half2(to0[0]);
        const float2 f01 = unpack_half2(to0[1]);
        const float2 f10 = unpack_half2(to1[0]);
        const float2 f11 = unpack_half2(to1[1]);
        o_acc[dn16 * 2 + 0][0] = fmaf(beta0, f00.x, o_acc[dn16 * 2 + 0][0]);
        o_acc[dn16 * 2 + 0][1] = fmaf(beta0, f00.y, o_acc[dn16 * 2 + 0][1]);
        o_acc[dn16 * 2 + 0][2] = fmaf(beta1, f01.x, o_acc[dn16 * 2 + 0][2]);
        o_acc[dn16 * 2 + 0][3] = fmaf(beta1, f01.y, o_acc[dn16 * 2 + 0][3]);
        o_acc[dn16 * 2 + 1][0] = fmaf(beta0, f10.x, o_acc[dn16 * 2 + 1][0]);
        o_acc[dn16 * 2 + 1][1] = fmaf(beta0, f10.y, o_acc[dn16 * 2 + 1][1]);
        o_acc[dn16 * 2 + 1][2] = fmaf(beta1, f11.x, o_acc[dn16 * 2 + 1][2]);
        o_acc[dn16 * 2 + 1][3] = fmaf(beta1, f11.y, o_acc[dn16 * 2 + 1][3]);
    }
}

template <bool QK_FP32>
__device__ __forceinline__ void warp_attend_tile16_splitq(
    const uint32_t q_lo[4][4],
    const uint32_t* s_q_hi,
    int tid,
    const uint4* s_k,
    const uint4* s_v,
    int n16_offset,
    int k_ld_row,
    int k_ld_u4_off,
    int v_ld_row_off,
    int v_ld_u4_off,
    int t,
    float sm_scale_log2,
    uint16_t valid_col_mask,
    float& m0,
    float& m1,
    float& l0,
    float& l1,
    float o_acc[16][4]
) {
    float s_f[2][4];
    float rm0 = -FLT_MAX, rm1 = -FLT_MAX;
    const int k_row_base = n16_offset * 16 + k_ld_row;

    if constexpr (QK_FP32) {
        s_f[0][0] = s_f[0][1] = s_f[0][2] = s_f[0][3] = 0.0f;
        s_f[1][0] = s_f[1][1] = s_f[1][2] = s_f[1][3] = 0.0f;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int c_u4 = ks * 2 + k_ld_u4_off;
            uint32_t b[4];
            ldmatrix_x4(b, &s_k[swz_u4(k_row_base, c_u4)]);
            uint32_t b0[2] = {b[0], b[1]};
            uint32_t b1[2] = {b[2], b[3]};
            mma_m16n8k16_f32(s_f[0], q_lo[ks], b0);
            mma_m16n8k16_f32(s_f[1], q_lo[ks], b1);
        }
        #pragma unroll
        for (int ks = 4; ks < 8; ++ks) {
            const int bo = (ks - 4) * 4;
            uint32_t qh[4] = {
                s_q_hi[(bo + 0) * 512 + tid],
                s_q_hi[(bo + 1) * 512 + tid],
                s_q_hi[(bo + 2) * 512 + tid],
                s_q_hi[(bo + 3) * 512 + tid],
            };
            const int c_u4 = ks * 2 + k_ld_u4_off;
            uint32_t b[4];
            ldmatrix_x4(b, &s_k[swz_u4(k_row_base, c_u4)]);
            uint32_t b0[2] = {b[0], b[1]};
            uint32_t b1[2] = {b[2], b[3]};
            mma_m16n8k16_f32(s_f[0], qh, b0);
            mma_m16n8k16_f32(s_f[1], qh, b1);
        }
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            const int ca = n * 8 + t * 2;
            const bool va = ((valid_col_mask >> ca) & 1u) != 0u;
            const bool vb = ((valid_col_mask >> (ca + 1)) & 1u) != 0u;
            s_f[n][0] = va ? (s_f[n][0] * sm_scale_log2) : -FLT_MAX;
            s_f[n][1] = vb ? (s_f[n][1] * sm_scale_log2) : -FLT_MAX;
            s_f[n][2] = va ? (s_f[n][2] * sm_scale_log2) : -FLT_MAX;
            s_f[n][3] = vb ? (s_f[n][3] * sm_scale_log2) : -FLT_MAX;
            rm0 = fmaxf(rm0, fmaxf(s_f[n][0], s_f[n][1]));
            rm1 = fmaxf(rm1, fmaxf(s_f[n][2], s_f[n][3]));
        }
    } else {
        uint32_t s_h[2][2] = {{0u, 0u}, {0u, 0u}};
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int c_u4 = ks * 2 + k_ld_u4_off;
            uint32_t b[4];
            ldmatrix_x4(b, &s_k[swz_u4(k_row_base, c_u4)]);
            uint32_t b0[2] = {b[0], b[1]};
            uint32_t b1[2] = {b[2], b[3]};
            mma_m16n8k16_f16(s_h[0], q_lo[ks], b0);
            mma_m16n8k16_f16(s_h[1], q_lo[ks], b1);
        }
        #pragma unroll
        for (int ks = 4; ks < 8; ++ks) {
            const int bo = (ks - 4) * 4;
            uint32_t qh[4] = {
                s_q_hi[(bo + 0) * 512 + tid],
                s_q_hi[(bo + 1) * 512 + tid],
                s_q_hi[(bo + 2) * 512 + tid],
                s_q_hi[(bo + 3) * 512 + tid],
            };
            const int c_u4 = ks * 2 + k_ld_u4_off;
            uint32_t b[4];
            ldmatrix_x4(b, &s_k[swz_u4(k_row_base, c_u4)]);
            uint32_t b0[2] = {b[0], b[1]};
            uint32_t b1[2] = {b[2], b[3]};
            mma_m16n8k16_f16(s_h[0], qh, b0);
            mma_m16n8k16_f16(s_h[1], qh, b1);
        }
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            const float2 f0 = unpack_half2(s_h[n][0]);
            const float2 f1 = unpack_half2(s_h[n][1]);
            const int ca = n * 8 + t * 2;
            const bool va = ((valid_col_mask >> ca) & 1u) != 0u;
            const bool vb = ((valid_col_mask >> (ca + 1)) & 1u) != 0u;
            s_f[n][0] = va ? (f0.x * sm_scale_log2) : -FLT_MAX;
            s_f[n][1] = vb ? (f0.y * sm_scale_log2) : -FLT_MAX;
            s_f[n][2] = va ? (f1.x * sm_scale_log2) : -FLT_MAX;
            s_f[n][3] = vb ? (f1.y * sm_scale_log2) : -FLT_MAX;
            rm0 = fmaxf(rm0, fmaxf(s_f[n][0], s_f[n][1]));
            rm1 = fmaxf(rm1, fmaxf(s_f[n][2], s_f[n][3]));
        }
    }

    rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
    rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
    rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
    rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));

    const float p00 = (s_f[0][0] == -FLT_MAX) ? 0.0f : ptx_exp2f(s_f[0][0] - rm0);
    const float p01 = (s_f[0][1] == -FLT_MAX) ? 0.0f : ptx_exp2f(s_f[0][1] - rm0);
    const float p02 = (s_f[0][2] == -FLT_MAX) ? 0.0f : ptx_exp2f(s_f[0][2] - rm1);
    const float p03 = (s_f[0][3] == -FLT_MAX) ? 0.0f : ptx_exp2f(s_f[0][3] - rm1);
    const float p10 = (s_f[1][0] == -FLT_MAX) ? 0.0f : ptx_exp2f(s_f[1][0] - rm0);
    const float p11 = (s_f[1][1] == -FLT_MAX) ? 0.0f : ptx_exp2f(s_f[1][1] - rm0);
    const float p12 = (s_f[1][2] == -FLT_MAX) ? 0.0f : ptx_exp2f(s_f[1][2] - rm1);
    const float p13 = (s_f[1][3] == -FLT_MAX) ? 0.0f : ptx_exp2f(s_f[1][3] - rm1);

    float psum0 = p00 + p01 + p10 + p11;
    float psum1 = p02 + p03 + p12 + p13;
    psum0 += __shfl_xor_sync(0xffffffffu, psum0, 1);
    psum0 += __shfl_xor_sync(0xffffffffu, psum0, 2);
    psum1 += __shfl_xor_sync(0xffffffffu, psum1, 1);
    psum1 += __shfl_xor_sync(0xffffffffu, psum1, 2);

    const float m_new0 = fmaxf(m0, rm0);
    const float m_new1 = fmaxf(m1, rm1);
    const float alpha0 = (m0 == -FLT_MAX) ? 0.0f : ptx_exp2f(m0 - m_new0);
    const float alpha1 = (m1 == -FLT_MAX) ? 0.0f : ptx_exp2f(m1 - m_new1);
    const float beta0 = (rm0 == -FLT_MAX) ? 0.0f : (psum0 * ptx_exp2f(rm0 - m_new0));
    const float beta1 = (rm1 == -FLT_MAX) ? 0.0f : (psum1 * ptx_exp2f(rm1 - m_new1));
    l0 = l0 * alpha0 + beta0;
    l1 = l1 * alpha1 + beta1;
    m0 = m_new0;
    m1 = m_new1;

    #pragma unroll
    for (int dn8 = 0; dn8 < 16; ++dn8) {
        o_acc[dn8][0] *= alpha0;
        o_acc[dn8][1] *= alpha0;
        o_acc[dn8][2] *= alpha1;
        o_acc[dn8][3] *= alpha1;
    }

    const float inv_p0 = (psum0 > 0.0f) ? (1.0f / psum0) : 0.0f;
    const float inv_p1 = (psum1 > 0.0f) ? (1.0f / psum1) : 0.0f;
    uint32_t p_frag[4] = {
        pack_half2(p00 * inv_p0, p01 * inv_p0),
        pack_half2(p02 * inv_p1, p03 * inv_p1),
        pack_half2(p10 * inv_p0, p11 * inv_p0),
        pack_half2(p12 * inv_p1, p13 * inv_p1),
    };

    const int v_row = n16_offset * 16 + v_ld_row_off;
    #pragma unroll
    for (int dn16 = 0; dn16 < 8; ++dn16) {
        const int v_u4 = dn16 * 2 + v_ld_u4_off;
        uint32_t vf[4];
        ldmatrix_x4_trans(vf, &s_v[swz_u4(v_row, v_u4)]);
        uint32_t v0[2] = {vf[0], vf[1]};
        uint32_t v1[2] = {vf[2], vf[3]};
        uint32_t to0[2] = {0u, 0u};
        uint32_t to1[2] = {0u, 0u};
        mma_m16n8k16_f16(to0, p_frag, v0);
        mma_m16n8k16_f16(to1, p_frag, v1);
        const float2 f00 = unpack_half2(to0[0]);
        const float2 f01 = unpack_half2(to0[1]);
        const float2 f10 = unpack_half2(to1[0]);
        const float2 f11 = unpack_half2(to1[1]);
        o_acc[dn16 * 2 + 0][0] = fmaf(beta0, f00.x, o_acc[dn16 * 2 + 0][0]);
        o_acc[dn16 * 2 + 0][1] = fmaf(beta0, f00.y, o_acc[dn16 * 2 + 0][1]);
        o_acc[dn16 * 2 + 0][2] = fmaf(beta1, f01.x, o_acc[dn16 * 2 + 0][2]);
        o_acc[dn16 * 2 + 0][3] = fmaf(beta1, f01.y, o_acc[dn16 * 2 + 0][3]);
        o_acc[dn16 * 2 + 1][0] = fmaf(beta0, f10.x, o_acc[dn16 * 2 + 1][0]);
        o_acc[dn16 * 2 + 1][1] = fmaf(beta0, f10.y, o_acc[dn16 * 2 + 1][1]);
        o_acc[dn16 * 2 + 1][2] = fmaf(beta1, f11.x, o_acc[dn16 * 2 + 1][2]);
        o_acc[dn16 * 2 + 1][3] = fmaf(beta1, f11.y, o_acc[dn16 * 2 + 1][3]);
    }
}

template <int K_BC, bool QK_FP32>
__device__ __forceinline__ void warp_attend_tile(
    const uint32_t q_frag[8][4],
    const uint4* s_k,
    const uint4* s_v,
    int k0,
    int s_hi,
    int my_pos,
    int sw,
    bool is_swa,
    bool is_interior,
    int k_ld_row,
    int k_ld_u4_off,
    int v_ld_row_off,
    int v_ld_u4_off,
    int t,
    float sm_scale_log2,
    float& m0,
    float& m1,
    float& l0,
    float& l1,
    float o_acc[16][4]
) {
    constexpr int kN16 = K_BC / 16;
    constexpr int kN8  = K_BC / 8;

    float s_f32[QK_FP32 ? kN8 : 1][4];
    uint32_t s_h[QK_FP32 ? 1 : kN8][2];
    if constexpr (QK_FP32) {
        #pragma unroll
        for (int n = 0; n < kN8; ++n) {
            s_f32[n][0] = s_f32[n][1] = s_f32[n][2] = s_f32[n][3] = 0.0f;
        }
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int c_u4 = ks * 2 + k_ld_u4_off;
            #pragma unroll
            for (int n16 = 0; n16 < kN16; ++n16) {
                const int r = n16 * 16 + k_ld_row;
                uint32_t b[4];
                ldmatrix_x4(b, &s_k[swz_u4(r, c_u4)]);
                uint32_t b0[2] = {b[0], b[1]};
                uint32_t b1[2] = {b[2], b[3]};
                mma_m16n8k16_f32(s_f32[n16 * 2 + 0], q_frag[ks], b0);
                mma_m16n8k16_f32(s_f32[n16 * 2 + 1], q_frag[ks], b1);
            }
        }
    } else {
        #pragma unroll
        for (int n = 0; n < kN8; ++n) s_h[n][0] = s_h[n][1] = 0u;
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int c_u4 = ks * 2 + k_ld_u4_off;
            #pragma unroll
            for (int n16 = 0; n16 < kN16; ++n16) {
                const int r = n16 * 16 + k_ld_row;
                uint32_t b[4];
                ldmatrix_x4(b, &s_k[swz_u4(r, c_u4)]);
                uint32_t b0[2] = {b[0], b[1]};
                uint32_t b1[2] = {b[2], b[3]};
                mma_m16n8k16_f16(s_h[n16 * 2 + 0], q_frag[ks], b0);
                mma_m16n8k16_f16(s_h[n16 * 2 + 1], q_frag[ks], b1);
            }
        }
    }

    auto read_scores = [&](int n, float& a0, float& a1, float& a2, float& a3) {
        if constexpr (QK_FP32) {
            a0 = s_f32[n][0];
            a1 = s_f32[n][1];
            a2 = s_f32[n][2];
            a3 = s_f32[n][3];
        } else {
            const float2 f0 = unpack_half2(s_h[n][0]);
            const float2 f1 = unpack_half2(s_h[n][1]);
            a0 = f0.x; a1 = f0.y; a2 = f1.x; a3 = f1.y;
        }
    };

    float rm0 = -FLT_MAX, rm1 = -FLT_MAX;
    if (is_interior) {
        #pragma unroll
        for (int n = 0; n < kN8; ++n) {
            float a0, a1, a2, a3;
            read_scores(n, a0, a1, a2, a3);
            rm0 = fmaxf(rm0, fmaxf(a0 * sm_scale_log2, a1 * sm_scale_log2));
            rm1 = fmaxf(rm1, fmaxf(a2 * sm_scale_log2, a3 * sm_scale_log2));
        }
    } else {
        #pragma unroll
        for (int n = 0; n < kN8; ++n) {
            float a0, a1, a2, a3;
            read_scores(n, a0, a1, a2, a3);
            const int pk_a = k0 + n * 8 + t * 2;
            const int pk_b = pk_a + 1;
            const bool va = (pk_a < s_hi) && (pk_a <= my_pos) && (!is_swa || (my_pos - pk_a) < sw);
            const bool vb = (pk_b < s_hi) && (pk_b <= my_pos) && (!is_swa || (my_pos - pk_b) < sw);
            if (va) {
                rm0 = fmaxf(rm0, a0 * sm_scale_log2);
                rm1 = fmaxf(rm1, a2 * sm_scale_log2);
            }
            if (vb) {
                rm0 = fmaxf(rm0, a1 * sm_scale_log2);
                rm1 = fmaxf(rm1, a3 * sm_scale_log2);
            }
        }
    }

    rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
    rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
    rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
    rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));

    const float m_new0 = fmaxf(m0, rm0);
    const float m_new1 = fmaxf(m1, rm1);
    const bool need_rescale = __any_sync(0xffffffffu, (m_new0 != m0) || (m_new1 != m1));
    if (need_rescale) {
        const float alpha0 = (m0 == -FLT_MAX) ? 0.0f : ptx_exp2f(m0 - m_new0);
        const float alpha1 = (m1 == -FLT_MAX) ? 0.0f : ptx_exp2f(m1 - m_new1);
        l0 *= alpha0;
        l1 *= alpha1;
        #pragma unroll
        for (int dn8 = 0; dn8 < 16; ++dn8) {
            o_acc[dn8][0] *= alpha0;
            o_acc[dn8][1] *= alpha0;
            o_acc[dn8][2] *= alpha1;
            o_acc[dn8][3] *= alpha1;
        }
    }

    const float shift0 = rm0 + 3.0f;
    const float shift1 = rm1 + 3.0f;
    float psum_s0 = 0.0f, psum_s1 = 0.0f;
    uint32_t p_frag[kN16][4];
    if (is_interior) {
        #pragma unroll
        for (int n = 0; n < kN8; ++n) {
            float a0, a1, a2, a3;
            read_scores(n, a0, a1, a2, a3);
            const float p0 = ptx_exp2f(fmaf(a0, sm_scale_log2, -shift0));
            const float p1 = ptx_exp2f(fmaf(a1, sm_scale_log2, -shift0));
            const float p2 = ptx_exp2f(fmaf(a2, sm_scale_log2, -shift1));
            const float p3 = ptx_exp2f(fmaf(a3, sm_scale_log2, -shift1));
            psum_s0 += (p0 + p1);
            psum_s1 += (p2 + p3);
            const int pk = n >> 1;
            const int base = (n & 1) << 1;
            p_frag[pk][base + 0] = pack_half2(p0, p1);
            p_frag[pk][base + 1] = pack_half2(p2, p3);
        }
    } else {
        #pragma unroll
        for (int n = 0; n < kN8; ++n) {
            float a0, a1, a2, a3;
            read_scores(n, a0, a1, a2, a3);
            const int pk_a = k0 + n * 8 + t * 2;
            const int pk_b = pk_a + 1;
            const bool va = (pk_a < s_hi) && (pk_a <= my_pos) && (!is_swa || (my_pos - pk_a) < sw);
            const bool vb = (pk_b < s_hi) && (pk_b <= my_pos) && (!is_swa || (my_pos - pk_b) < sw);
            const float p0 = va ? ptx_exp2f(fmaf(a0, sm_scale_log2, -shift0)) : 0.0f;
            const float p1 = vb ? ptx_exp2f(fmaf(a1, sm_scale_log2, -shift0)) : 0.0f;
            const float p2 = va ? ptx_exp2f(fmaf(a2, sm_scale_log2, -shift1)) : 0.0f;
            const float p3 = vb ? ptx_exp2f(fmaf(a3, sm_scale_log2, -shift1)) : 0.0f;
            psum_s0 += (p0 + p1);
            psum_s1 += (p2 + p3);
            const int pk = n >> 1;
            const int base = (n & 1) << 1;
            p_frag[pk][base + 0] = pack_half2(p0, p1);
            p_frag[pk][base + 1] = pack_half2(p2, p3);
        }
    }

    psum_s0 += __shfl_xor_sync(0xffffffffu, psum_s0, 1);
    psum_s0 += __shfl_xor_sync(0xffffffffu, psum_s0, 2);
    psum_s1 += __shfl_xor_sync(0xffffffffu, psum_s1, 1);
    psum_s1 += __shfl_xor_sync(0xffffffffu, psum_s1, 2);

    const float beta0 = (rm0 == -FLT_MAX) ? 0.0f : (8.0f * ptx_exp2f(rm0 - m_new0));
    const float beta1 = (rm1 == -FLT_MAX) ? 0.0f : (8.0f * ptx_exp2f(rm1 - m_new1));
    l0 = fmaf(psum_s0, beta0, l0);
    l1 = fmaf(psum_s1, beta1, l1);
    m0 = m_new0;
    m1 = m_new1;

    #pragma unroll
    for (int dn16 = 0; dn16 < 8; ++dn16) {
        const int v_u4 = dn16 * 2 + v_ld_u4_off;
        uint32_t to0[2] = {0u, 0u};
        uint32_t to1[2] = {0u, 0u};
        #pragma unroll
        for (int pk = 0; pk < kN16; ++pk) {
            const int v_row = pk * 16 + v_ld_row_off;
            uint32_t vf[4];
            ldmatrix_x4_trans(vf, &s_v[swz_u4(v_row, v_u4)]);
            uint32_t v0[2] = {vf[0], vf[1]};
            uint32_t v1[2] = {vf[2], vf[3]};
            mma_m16n8k16_f16(to0, p_frag[pk], v0);
            mma_m16n8k16_f16(to1, p_frag[pk], v1);
        }
        const float2 f00 = unpack_half2(to0[0]);
        const float2 f01 = unpack_half2(to0[1]);
        const float2 f10 = unpack_half2(to1[0]);
        const float2 f11 = unpack_half2(to1[1]);
        o_acc[dn16 * 2 + 0][0] = fmaf(beta0, f00.x, o_acc[dn16 * 2 + 0][0]);
        o_acc[dn16 * 2 + 0][1] = fmaf(beta0, f00.y, o_acc[dn16 * 2 + 0][1]);
        o_acc[dn16 * 2 + 0][2] = fmaf(beta1, f01.x, o_acc[dn16 * 2 + 0][2]);
        o_acc[dn16 * 2 + 0][3] = fmaf(beta1, f01.y, o_acc[dn16 * 2 + 0][3]);
        o_acc[dn16 * 2 + 1][0] = fmaf(beta0, f10.x, o_acc[dn16 * 2 + 1][0]);
        o_acc[dn16 * 2 + 1][1] = fmaf(beta0, f10.y, o_acc[dn16 * 2 + 1][1]);
        o_acc[dn16 * 2 + 1][2] = fmaf(beta1, f11.x, o_acc[dn16 * 2 + 1][2]);
        o_acc[dn16 * 2 + 1][3] = fmaf(beta1, f11.y, o_acc[dn16 * 2 + 1][3]);
    }
}

template <bool IS_SWA, int K_WARPS, bool P1_QK_FP32, bool P2_QK_FP32>
__global__ __launch_bounds__(K_WARPS * 32, (K_WARPS >= 8) ? 1 : 2)
void splitk_flash_decode_tc_kernel(
    const half* __restrict__ q_f16,
    kv::KvCacheView kv,
    int layer_local_idx,
    float* __restrict__ partial_o,
    float2* __restrict__ partial_ml,
    const DeviceStepParams* __restrict__ d_params,
    int n_q_heads,
    int n_kv_heads,
    float sm_scale_log2,
    int num_splits,
    int q_row_off
) {
    constexpr int K_BC = (K_WARPS >= 8) ? 64 : 32;

    const int m_active = d_params->m;
    const int row_base = blockIdx.x * K_WARPS;
    const int row_base_g = q_row_off + row_base;
    if (row_base_g >= m_active) return;

    const int committed = d_params->committed_len;
    const int sw = d_params->sliding_window;
    const int kvh = blockIdx.y;
    const int split_id = blockIdx.z;
    const int active_splits = compute_active_splits(committed, sw, num_splits, IS_SWA, K_BC);
    if (split_id >= active_splits) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int q_row = row_base + warp;
    const int q_row_g = q_row_off + q_row;
    const bool q_active = (q_row_g < m_active);
    const bool has_inf = (d_params->use_in_flight_kv != 0) && (split_id == 0);

    __shared__ __align__(16) uint4 s_k[K_BC * kU4PerRow];
    __shared__ __align__(16) uint4 s_v[K_BC * kU4PerRow];
    __shared__ int s_pos_q[K_WARPS];
    __shared__ int s_q_bounds[2];

    if (tid < K_WARPS) {
        const int qr_g = row_base_g + tid;
        s_pos_q[tid] = (qr_g < m_active) ? d_params->pos[qr_g] : -1;
    }

    const int t_row = tid >> 4;
    const int t_u4 = tid & 15;
    constexpr int kRowsPerIter = (K_WARPS * 32) / 16;
    const size_t q_row_stride_u4 = static_cast<size_t>(n_q_heads) * kU4PerRow;
    const size_t kvh_u4_off = static_cast<size_t>(kvh * kGqa) * kU4PerRow;
    const int q_lrow = (lane & 7) + (((lane >> 3) & 1) << 3);
    const int q_lcol_u4 = (lane >> 4);
    uint32_t q_frag[8][4];

    constexpr int kQRowsHalf = (K_WARPS / 2) * kGqa;
    constexpr int kQIters = kQRowsHalf / kRowsPerIter;
    #pragma unroll
    for (int it = 0; it < kQIters; ++it) {
        const int r = it * kRowsPerIter + t_row;
        const int qh = r & 15;

        const int qr_a = row_base_g + (r >> 4);
        uint4 qva = make_uint4(0u, 0u, 0u, 0u);
        if (qr_a < m_active) {
            const uint4* qp = reinterpret_cast<const uint4*>(q_f16) +
                static_cast<size_t>(qr_a) * q_row_stride_u4 + kvh_u4_off +
                static_cast<size_t>(qh) * kU4PerRow;
            qva = qp[t_u4];
        }
        s_k[swz_u4(r, t_u4)] = qva;

        const int qr_b = row_base_g + (K_WARPS / 2) + (r >> 4);
        uint4 qvb = make_uint4(0u, 0u, 0u, 0u);
        if (qr_b < m_active) {
            const uint4* qp = reinterpret_cast<const uint4*>(q_f16) +
                static_cast<size_t>(qr_b) * q_row_stride_u4 + kvh_u4_off +
                static_cast<size_t>(qh) * kU4PerRow;
            qvb = qp[t_u4];
        }
        s_v[swz_u4(r, t_u4)] = qvb;
    }
    __syncthreads();

    if (tid == 0) {
        int pmin = 0x7fffffff;
        int pmax = -1;
        for (int i = 0; i < K_WARPS; ++i) {
            const int p = s_pos_q[i];
            if (p >= 0) {
                pmin = min(pmin, p);
                pmax = max(pmax, p);
            }
        }
        s_q_bounds[0] = pmin;
        s_q_bounds[1] = pmax;
    }

    const uint4* q_smem = (warp < (K_WARPS / 2)) ? s_k : s_v;
    const int q_base_row = (warp & ((K_WARPS / 2) - 1)) * 16;
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        ldmatrix_x4(q_frag[ks], &q_smem[swz_u4(q_base_row + q_lrow, ks * 2 + q_lcol_u4)]);
    }
    __syncthreads();

    const int pos_q_min = s_q_bounds[0];
    const int pos_q_max = s_q_bounds[1];
    if (pos_q_max < 0) return;

    const int my_pos = q_active ? s_pos_q[warp] : -1;
    const int k_lo_raw = IS_SWA ? max(0, pos_q_min - (sw - 1)) : 0;
    const int k_lo = IS_SWA ? k_lo_raw : (k_lo_raw & ~(K_BC - 1));
    const int k_hi = min(committed, pos_q_max + 1);

    int s_lo = k_hi;
    int s_hi = k_hi;
    if (k_hi > k_lo) {
        const int total = k_hi - k_lo;
        const int num_tiles = (total + K_BC - 1) / K_BC;
        const int tiles_per_split = (num_tiles + active_splits - 1) / active_splits;
        s_lo = k_lo + split_id * tiles_per_split * K_BC;
        s_hi = min(k_hi, s_lo + tiles_per_split * K_BC);
    }

    if (s_lo >= s_hi && !has_inf) {
        if (q_active && t == 0) {
            const int qh0 = kvh * kGqa + g;
            const int qh1 = qh0 + 8;
            partial_ml[partial_ml_idx(q_row, qh0, split_id, n_q_heads, num_splits)] = make_float2(-FLT_MAX, 0.0f);
            partial_ml[partial_ml_idx(q_row, qh1, split_id, n_q_heads, num_splits)] = make_float2(-FLT_MAX, 0.0f);
        }
        return;
    }

    float m0 = -FLT_MAX, m1 = -FLT_MAX;
    float l0 = 0.0f, l1 = 0.0f;
    float o_acc[16][4];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        o_acc[i][0] = o_acc[i][1] = o_acc[i][2] = o_acc[i][3] = 0.0f;
    }

    const int k_ld_row = (lane & 7) + ((lane >> 4) << 3);
    const int k_ld_u4_off = (lane >> 3) & 1;
    const int v_ld_row_off = (lane & 7) + (((lane >> 3) & 1) << 3);
    const int v_ld_u4_off = lane >> 4;
    const int grp = t_u4 >> 2;

    if constexpr (IS_SWA) {
        if (s_lo < s_hi) {
            uint4 pf_sk[4], pf_sv[4];
            auto load_swa_tile = [&](int tile_k0) {
                int slot = (tile_k0 + t_row) % kv::kSwaRingCap;
                #pragma unroll
                for (int it = 0; it < 4; ++it) {
                    const int r = it * kRowsPerIter + t_row;
                    if ((tile_k0 + r) < s_hi) {
                        const size_t off = kv::swa_slot_offset(layer_local_idx, kvh, slot);
                        pf_sk[it] = reinterpret_cast<const uint4*>(kv.swa_k + off)[t_u4];
                        pf_sv[it] = reinterpret_cast<const uint4*>(kv.swa_v + off)[t_u4];
                    } else {
                        pf_sk[it] = make_uint4(0u, 0u, 0u, 0u);
                        pf_sv[it] = make_uint4(0u, 0u, 0u, 0u);
                    }
                    slot += kRowsPerIter;
                    if (slot >= kv::kSwaRingCap) slot -= kv::kSwaRingCap;
                }
            };
            auto store_swa_tile = [&]() {
                #pragma unroll
                for (int it = 0; it < 4; ++it) {
                    const int r = it * kRowsPerIter + t_row;
                    s_k[swz_u4(r, t_u4)] = pf_sk[it];
                    s_v[swz_u4(r, t_u4)] = pf_sv[it];
                }
            };
            load_swa_tile(s_lo);
            store_swa_tile();
            __syncthreads();

            for (int k0 = s_lo; k0 < s_hi; k0 += K_BC) {
                const int tile_len = min(K_BC, s_hi - k0);
                const bool is_interior = (k0 + K_BC - 1 <= pos_q_min) &&
                                         ((pos_q_max - k0) < sw) &&
                                         (tile_len == K_BC);
                const int next_k0 = k0 + K_BC;
                const bool has_next = (next_k0 < s_hi);
                if (has_next) {
                    load_swa_tile(next_k0);
                }

                if (q_active) {
                    warp_attend_tile<K_BC, P1_QK_FP32>(
                        q_frag, s_k, s_v, k0, s_hi, my_pos, sw, true, is_interior,
                        k_ld_row, k_ld_u4_off, v_ld_row_off, v_ld_u4_off, t,
                        sm_scale_log2, m0, m1, l0, l1, o_acc);
                }
                __syncthreads();

                if (has_next) {
                    store_swa_tile();
                    __syncthreads();
                }
            }
        }
    } else if (s_lo < s_hi) {
        uint32_t pf_kc[4], pf_vc[4];
        half2 pf_kp[4], pf_vp[4];
        if constexpr (K_WARPS == 8) {
            load_global_compressed_4_bc64(kv, layer_local_idx, kvh, s_lo, s_hi, t_row, t_u4, grp, pf_kc, pf_vc, pf_kp, pf_vp);
            dequant_global_4_to_smem_bc64(s_k, s_v, t_row, t_u4, pf_kc, pf_vc, pf_kp, pf_vp);
        } else {
            load_global_compressed_4_bc32(kv, layer_local_idx, kvh, s_lo, s_hi, t_row, t_u4, grp, pf_kc, pf_vc, pf_kp, pf_vp);
            dequant_global_4_to_smem_bc32(s_k, s_v, t_row, t_u4, pf_kc, pf_vc, pf_kp, pf_vp);
        }
        __syncthreads();

        for (int k0 = s_lo; k0 < s_hi; k0 += K_BC) {
            const int tile_len = min(K_BC, s_hi - k0);
            const bool is_interior = (k0 + K_BC - 1 <= pos_q_min) && (tile_len == K_BC);
            const int next_k0 = k0 + K_BC;
            const bool has_next = (next_k0 < s_hi);

            if (has_next) {
                if constexpr (K_WARPS == 8) {
                    load_global_compressed_4_bc64(kv, layer_local_idx, kvh, next_k0, s_hi, t_row, t_u4, grp,
                                                  pf_kc, pf_vc, pf_kp, pf_vp);
                } else {
                    load_global_compressed_4_bc32(kv, layer_local_idx, kvh, next_k0, s_hi, t_row, t_u4, grp,
                                                  pf_kc, pf_vc, pf_kp, pf_vp);
                }
            }

            if (q_active) {
                warp_attend_tile<K_BC, P1_QK_FP32>(
                    q_frag, s_k, s_v, k0, s_hi, my_pos, sw, false, is_interior,
                    k_ld_row, k_ld_u4_off, v_ld_row_off, v_ld_u4_off, t,
                    sm_scale_log2, m0, m1, l0, l1, o_acc);
            }
            __syncthreads();

            if (has_next) {
                if constexpr (K_WARPS == 8) {
                    dequant_global_4_to_smem_bc64(s_k, s_v, t_row, t_u4, pf_kc, pf_vc, pf_kp, pf_vp);
                } else {
                    dequant_global_4_to_smem_bc32(s_k, s_v, t_row, t_u4, pf_kc, pf_vc, pf_kp, pf_vp);
                }
                __syncthreads();
            }
        }
    }

    if (has_inf) {
        const int inf_m = m_active;
        const int lora_start = (d_params->lora_row_start >= 0 && d_params->lora_row_start < inf_m)
            ? d_params->lora_row_start : inf_m;
        const uint32_t mask = (q_active && q_row_g < kMaxSpecRows) ? d_params->batch_mask[q_row_g] : 0u;

        if (lora_start > 0) {
            const int n_a = lora_start;
            const int n_a_tiles = (n_a + 15) >> 4;
            for (int r = t_row; r < n_a_tiles * 16; r += kRowsPerIter) {
                uint4 kv_k = make_uint4(0u, 0u, 0u, 0u);
                uint4 kv_v = make_uint4(0u, 0u, 0u, 0u);
                if (r < n_a) {
                    load_inflight_u4<IS_SWA>(kv, layer_local_idx, kvh, r, t_u4, kv_k, kv_v);
                }
                s_k[swz_u4(r, t_u4)] = kv_k;
                s_v[swz_u4(r, t_u4)] = kv_v;
            }
            __syncthreads();

            if (q_active) {
                for (int nt = 0; nt < n_a_tiles; ++nt) {
                    const int base_kr = nt * 16;
                    uint16_t vmask = 0u;
                    for (int c = 0; c < 16; ++c) {
                        const int kr = base_kr + c;
                        if (kr < n_a && ((mask >> kr) & 1u)) {
                            if (!IS_SWA || (my_pos - d_params->pos[kr] < sw)) {
                                vmask |= static_cast<uint16_t>(1u << c);
                            }
                        }
                    }
                    if (vmask != 0u) {
                        warp_attend_tile16<P2_QK_FP32>(
                            q_frag, s_k, s_v, nt,
                            k_ld_row, k_ld_u4_off, v_ld_row_off, v_ld_u4_off, t,
                            sm_scale_log2, vmask, m0, m1, l0, l1, o_acc);
                    }
                }
            }
            __syncthreads();
        }

        if (lora_start < inf_m) {
            const int n_b = inf_m - lora_start;
            const int n_b_tiles = (n_b + 15) >> 4;
            for (int r = t_row; r < n_b_tiles * 16; r += kRowsPerIter) {
                uint4 kv_k = make_uint4(0u, 0u, 0u, 0u);
                uint4 kv_v = make_uint4(0u, 0u, 0u, 0u);
                if (r < n_b) {
                    load_inflight_u4<IS_SWA>(kv, layer_local_idx, kvh, lora_start + r, t_u4, kv_k, kv_v);
                }
                s_k[swz_u4(r, t_u4)] = kv_k;
                s_v[swz_u4(r, t_u4)] = kv_v;
            }
            __syncthreads();

            if (q_active && ((mask >> lora_start) != 0u)) {
                for (int nt = 0; nt < n_b_tiles; ++nt) {
                    const int base_kb = nt * 16;
                    uint16_t vmask = 0u;
                    for (int c = 0; c < 16; ++c) {
                        const int kb = base_kb + c;
                        const int kr = lora_start + kb;
                        if (kb < n_b && ((mask >> kr) & 1u)) {
                            if (!IS_SWA || (my_pos - d_params->pos[kr] < sw)) {
                                vmask |= static_cast<uint16_t>(1u << c);
                            }
                        }
                    }
                    if (vmask != 0u) {
                        warp_attend_tile16<P2_QK_FP32>(
                            q_frag, s_k, s_v, nt,
                            k_ld_row, k_ld_u4_off, v_ld_row_off, v_ld_u4_off, t,
                            sm_scale_log2, vmask, m0, m1, l0, l1, o_acc);
                    }
                }
            }
            __syncthreads();
        }
    }

    if (q_active) {
        const int qh0 = kvh * kGqa + g;
        const int qh1 = qh0 + 8;
        const size_t o_off0 = partial_o_idx(q_row, qh0, split_id, n_q_heads, num_splits);
        const size_t o_off1 = partial_o_idx(q_row, qh1, split_id, n_q_heads, num_splits);
        #pragma unroll
        for (int dn8 = 0; dn8 < 16; ++dn8) {
            const int col = dn8 * 8 + t * 2;
            *reinterpret_cast<float2*>(partial_o + o_off0 + col) = make_float2(o_acc[dn8][0], o_acc[dn8][1]);
            *reinterpret_cast<float2*>(partial_o + o_off1 + col) = make_float2(o_acc[dn8][2], o_acc[dn8][3]);
        }
        if (t == 0) {
            partial_ml[partial_ml_idx(q_row, qh0, split_id, n_q_heads, num_splits)] = make_float2(m0, l0);
            partial_ml[partial_ml_idx(q_row, qh1, split_id, n_q_heads, num_splits)] = make_float2(m1, l1);
        }
    }
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* glob_ptr) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :: "r"(smem_u32(smem_ptr)), "l"(glob_ptr));
}

__device__ __forceinline__ void cp_async_commit_grp() {
    asm volatile("cp.async.commit_group;\n");
}

template <int N>
__device__ __forceinline__ void cp_async_wait_grp() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

constexpr int kGlobalStageU4 = 640;

__device__ __forceinline__ void cp_async_load_global_bc64(
    uint4* stg,
    const kv::KvCacheView& kv,
    int layer_local_idx,
    int kvh,
    int k0,
    int s_hi,
    int tid
) {
    const int pg0 = kv.page_table[k0 >> kv::kPageShift];
    const bool has_pg1 = (k0 + kv::kPageSize) < s_hi;
    const int pg1 = has_pg1 ? kv.page_table[(k0 >> kv::kPageShift) + 1] : pg0;

    const bool is_v = (tid >= 256);
    const int cidx = tid & 255;
    const int tok = cidx >> 2;
    const int u4 = cidx & 3;
    if ((k0 + tok) < s_hi) {
        const int pg = (tok < kv::kPageSize) ? pg0 : pg1;
        const uint32_t* cb = is_v ? kv.global_v_codes : kv.global_k_codes;
        cp_async_cg_16(stg + (is_v ? 256 : 0) + cidx,
                       reinterpret_cast<const uint4*>(
                           cb + kv::g_codes_off(layer_local_idx, kv.max_pages, pg, kvh, tok & kv::kPageMask)) + u4);
    }
    if (tid < 128) {
        const bool vp = (tid >= 64);
        const int ptok = tid & 63;
        if ((k0 + ptok) < s_hi) {
            const int pg = (ptok < kv::kPageSize) ? pg0 : pg1;
            const half2* pb = vp ? kv.global_v_params : kv.global_k_params;
            cp_async_cg_16(stg + 512 + tid,
                           reinterpret_cast<const uint4*>(
                               pb + kv::g_params_off(layer_local_idx, kv.max_pages, pg, kvh, ptok & kv::kPageMask)));
        }
    }
}

__device__ __forceinline__ void dequant_global_stage_bc64(
    const uint4* stg,
    uint4* s_k,
    uint4* s_v,
    int k0,
    int s_hi,
    int tid
) {
    const int tok0 = tid >> 4;
    const int col = tid & 15;
    const int grp = col >> 2;
    const uint32_t* kc = reinterpret_cast<const uint32_t*>(stg);
    const uint32_t* vc = reinterpret_cast<const uint32_t*>(stg + 256);
    const half2* kp = reinterpret_cast<const half2*>(stg + 512);
    const half2* vp = reinterpret_cast<const half2*>(stg + 576);
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int r = tok0 + it * 32;
        if ((k0 + r) < s_hi) {
            const half2 kpar = kp[r * 4 + grp];
            const half2 vpar = vp[r * 4 + grp];
            s_k[swz_u4(r, col)] = kv::asym_int4_dequant_u32_to_half8(
                kc[r * 16 + col], __half2half2(kpar.x), __half2half2(kpar.y));
            s_v[swz_u4(r, col)] = kv::asym_int4_dequant_u32_to_half8(
                vc[r * 16 + col], __half2half2(vpar.x), __half2half2(vpar.y));
        } else {
            s_k[swz_u4(r, col)] = make_uint4(0u, 0u, 0u, 0u);
            s_v[swz_u4(r, col)] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

template <bool P2_QK_FP32>
__global__ __launch_bounds__(512, 1)
void splitk_flash_decode_global_w16_bc64_cp3_kernel(
    const half* __restrict__ q_f16,
    kv::KvCacheView kv,
    int layer_local_idx,
    float* __restrict__ partial_o,
    float2* __restrict__ partial_ml,
    const DeviceStepParams* __restrict__ d_params,
    int n_q_heads,
    int n_kv_heads,
    float sm_scale_log2,
    int num_splits,
    int q_row_off
) {
    constexpr int K_WARPS = 16;
    constexpr int K_BC = 64;
    constexpr int K_STAGES = 3;
    constexpr int kKVU4 = K_BC * kU4PerRow;
    extern __shared__ uint4 dyn_smem[];
    uint4* s_k = dyn_smem;
    uint4* s_v = dyn_smem + kKVU4;
    uint4* stg_base = dyn_smem + 2 * kKVU4;
    uint32_t* s_q_hi = reinterpret_cast<uint32_t*>(stg_base + K_STAGES * kGlobalStageU4);
    __shared__ int s_pos_q[K_WARPS];
    __shared__ int s_q_bounds[2];

    const int m_active = d_params->m;
    const int row_base = blockIdx.x * K_WARPS;
    const int row_base_g = q_row_off + row_base;
    if (row_base_g >= m_active) return;

    const int committed = d_params->committed_len;
    const int sw = d_params->sliding_window;
    const int kvh = blockIdx.y;
    const int split_id = blockIdx.z;
    const int active_splits = compute_active_splits(committed, sw, num_splits, false, K_BC);
    if (split_id >= active_splits) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int q_row = row_base + warp;
    const int q_row_g = q_row_off + q_row;
    const bool q_active = (q_row_g < m_active);
    const bool has_inf = (d_params->use_in_flight_kv != 0) && (split_id == 0);

    if (tid < K_WARPS) {
        const int qr_g = row_base_g + tid;
        s_pos_q[tid] = (qr_g < m_active) ? d_params->pos[qr_g] : -1;
    }

    const int t_row = tid >> 4;
    const int t_u4 = tid & 15;
    const int q_lrow = (lane & 7) + (((lane >> 3) & 1) << 3);
    const int q_lcol_u4 = lane >> 4;
    const size_t q_row_stride_u4 = static_cast<size_t>(n_q_heads) * kU4PerRow;
    const size_t kvh_u4_off = static_cast<size_t>(kvh * kGqa) * kU4PerRow;

    uint32_t q_lo[4][4];
    #pragma unroll
    for (int half_idx = 0; half_idx < 2; ++half_idx) {
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int r = it * 32 + t_row;
            const int qh = r & 15;
            const int qr_a = row_base_g + half_idx * 8 + (r >> 4);
            const int qr_b = qr_a + 4;
            uint4 qva = make_uint4(0u, 0u, 0u, 0u);
            uint4 qvb = make_uint4(0u, 0u, 0u, 0u);
            if (qr_a < m_active) {
                qva = reinterpret_cast<const uint4*>(q_f16)[
                    static_cast<size_t>(qr_a) * q_row_stride_u4 + kvh_u4_off +
                    static_cast<size_t>(qh) * kU4PerRow + t_u4];
            }
            if (qr_b < m_active) {
                qvb = reinterpret_cast<const uint4*>(q_f16)[
                    static_cast<size_t>(qr_b) * q_row_stride_u4 + kvh_u4_off +
                    static_cast<size_t>(qh) * kU4PerRow + t_u4];
            }
            s_k[swz_u4(r, t_u4)] = qva;
            s_v[swz_u4(r, t_u4)] = qvb;
        }
        __syncthreads();
        if (tid == 0 && half_idx == 0) {
            int pmin = 0x7fffffff;
            int pmax = -1;
            for (int i = 0; i < K_WARPS; ++i) {
                const int p = s_pos_q[i];
                if (p >= 0) {
                    pmin = min(pmin, p);
                    pmax = max(pmax, p);
                }
            }
            s_q_bounds[0] = pmin;
            s_q_bounds[1] = pmax;
        }
        if ((warp >> 3) == half_idx) {
            const int w_sub = warp & 7;
            const uint4* q_smem = (w_sub < 4) ? s_k : s_v;
            const int q_base_row = (w_sub & 3) * 16;
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                ldmatrix_x4(q_lo[ks], &q_smem[swz_u4(q_base_row + q_lrow, ks * 2 + q_lcol_u4)]);
            }
            #pragma unroll
            for (int ks = 4; ks < 8; ++ks) {
                uint32_t qh[4];
                ldmatrix_x4(qh, &q_smem[swz_u4(q_base_row + q_lrow, ks * 2 + q_lcol_u4)]);
                const int b = (ks - 4) * 4;
                s_q_hi[(b + 0) * 512 + tid] = qh[0];
                s_q_hi[(b + 1) * 512 + tid] = qh[1];
                s_q_hi[(b + 2) * 512 + tid] = qh[2];
                s_q_hi[(b + 3) * 512 + tid] = qh[3];
            }
        }
        __syncthreads();
    }

    const int pos_q_min = s_q_bounds[0];
    const int pos_q_max = s_q_bounds[1];
    if (pos_q_max < 0) return;

    const int my_pos = q_active ? s_pos_q[warp] : -1;
    const int k_hi = min(committed, pos_q_max + 1);
    int s_lo = k_hi;
    int s_hi = k_hi;
    if (k_hi > 0) {
        const int num_tiles = (k_hi + K_BC - 1) / K_BC;
        const int tiles_per_split = (num_tiles + active_splits - 1) / active_splits;
        s_lo = split_id * tiles_per_split * K_BC;
        s_hi = min(k_hi, s_lo + tiles_per_split * K_BC);
    }

    if (s_lo >= s_hi && !has_inf) {
        if (q_active && t == 0) {
            const int qh0 = kvh * kGqa + g;
            partial_ml[partial_ml_idx(q_row, qh0, split_id, n_q_heads, num_splits)] = make_float2(-FLT_MAX, 0.0f);
            partial_ml[partial_ml_idx(q_row, qh0 + 8, split_id, n_q_heads, num_splits)] = make_float2(-FLT_MAX, 0.0f);
        }
        return;
    }

    float m0 = -FLT_MAX, m1 = -FLT_MAX;
    float l0 = 0.0f, l1 = 0.0f;
    float o_acc[16][4];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        o_acc[i][0] = o_acc[i][1] = o_acc[i][2] = o_acc[i][3] = 0.0f;
    }

    const int k_ld_row = (lane & 7) + ((lane >> 4) << 3);
    const int k_ld_u4_off = (lane >> 3) & 1;
    const int v_ld_row_off = (lane & 7) + (((lane >> 3) & 1) << 3);
    const int v_ld_u4_off = lane >> 4;

    if (s_lo < s_hi) {
        const int stiles = (s_hi - s_lo + K_BC - 1) / K_BC;
        #pragma unroll
        for (int st = 0; st < K_STAGES; ++st) {
            if (st < stiles) {
                cp_async_load_global_bc64(stg_base + st * kGlobalStageU4, kv, layer_local_idx, kvh, s_lo + st * K_BC, s_hi, tid);
            }
            cp_async_commit_grp();
        }
        cp_async_wait_grp<K_STAGES - 1>();
        __syncthreads();
        dequant_global_stage_bc64(stg_base, s_k, s_v, s_lo, s_hi, tid);
        __syncthreads();
        int ld_idx = K_STAGES;

        for (int ti = 0; ti < stiles; ++ti) {
            const int k0 = s_lo + ti * K_BC;
            const int tile_len = min(K_BC, s_hi - k0);
            const bool is_interior = (k0 + K_BC - 1 <= pos_q_min) && (tile_len == K_BC);
            if (ti + 1 < stiles) {
                if (ld_idx < stiles) {
                    cp_async_load_global_bc64(stg_base + (ti % K_STAGES) * kGlobalStageU4, kv, layer_local_idx, kvh, s_lo + ld_idx * K_BC, s_hi, tid);
                }
                cp_async_commit_grp();
                ++ld_idx;
            }

            if (q_active) {
                uint32_t s_h[8][2] = {{0u, 0u}, {0u, 0u}, {0u, 0u}, {0u, 0u}, {0u, 0u}, {0u, 0u}, {0u, 0u}, {0u, 0u}};
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const int c_u4 = ks * 2 + k_ld_u4_off;
                    #pragma unroll
                    for (int n16 = 0; n16 < 4; ++n16) {
                        uint32_t b[4];
                        ldmatrix_x4(b, &s_k[swz_u4(n16 * 16 + k_ld_row, c_u4)]);
                        uint32_t b0[2] = {b[0], b[1]};
                        uint32_t b1[2] = {b[2], b[3]};
                        mma_m16n8k16_f16(s_h[n16 * 2 + 0], q_lo[ks], b0);
                        mma_m16n8k16_f16(s_h[n16 * 2 + 1], q_lo[ks], b1);
                    }
                }
                #pragma unroll
                for (int ks = 4; ks < 8; ++ks) {
                    const int bo = (ks - 4) * 4;
                    uint32_t qh[4] = {
                        s_q_hi[(bo + 0) * 512 + tid],
                        s_q_hi[(bo + 1) * 512 + tid],
                        s_q_hi[(bo + 2) * 512 + tid],
                        s_q_hi[(bo + 3) * 512 + tid],
                    };
                    const int c_u4 = ks * 2 + k_ld_u4_off;
                    #pragma unroll
                    for (int n16 = 0; n16 < 4; ++n16) {
                        uint32_t b[4];
                        ldmatrix_x4(b, &s_k[swz_u4(n16 * 16 + k_ld_row, c_u4)]);
                        uint32_t b0[2] = {b[0], b[1]};
                        uint32_t b1[2] = {b[2], b[3]};
                        mma_m16n8k16_f16(s_h[n16 * 2 + 0], qh, b0);
                        mma_m16n8k16_f16(s_h[n16 * 2 + 1], qh, b1);
                    }
                }

                float rm0 = -FLT_MAX, rm1 = -FLT_MAX;
                if (is_interior) {
                    #pragma unroll
                    for (int n = 0; n < 8; ++n) {
                        const float2 f0 = unpack_half2(s_h[n][0]);
                        const float2 f1 = unpack_half2(s_h[n][1]);
                        rm0 = fmaxf(rm0, fmaxf(f0.x * sm_scale_log2, f0.y * sm_scale_log2));
                        rm1 = fmaxf(rm1, fmaxf(f1.x * sm_scale_log2, f1.y * sm_scale_log2));
                    }
                } else {
                    #pragma unroll
                    for (int n = 0; n < 8; ++n) {
                        const float2 f0 = unpack_half2(s_h[n][0]);
                        const float2 f1 = unpack_half2(s_h[n][1]);
                        const int pk_a = k0 + n * 8 + t * 2;
                        const int pk_b = pk_a + 1;
                        if (pk_a < s_hi && pk_a <= my_pos) {
                            rm0 = fmaxf(rm0, f0.x * sm_scale_log2);
                            rm1 = fmaxf(rm1, f1.x * sm_scale_log2);
                        }
                        if (pk_b < s_hi && pk_b <= my_pos) {
                            rm0 = fmaxf(rm0, f0.y * sm_scale_log2);
                            rm1 = fmaxf(rm1, f1.y * sm_scale_log2);
                        }
                    }
                }
                rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
                rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
                rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
                rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));

                const float m_new0 = fmaxf(m0, rm0);
                const float m_new1 = fmaxf(m1, rm1);
                const float alpha0 = (m0 == -FLT_MAX) ? 0.0f : ptx_exp2f(m0 - m_new0);
                const float alpha1 = (m1 == -FLT_MAX) ? 0.0f : ptx_exp2f(m1 - m_new1);
                const float shift0 = rm0 + 3.0f;
                const float shift1 = rm1 + 3.0f;
                float psum_s0 = 0.0f, psum_s1 = 0.0f;
                uint32_t p_frag[4][4];
                if (is_interior) {
                    #pragma unroll
                    for (int n = 0; n < 8; ++n) {
                        const float2 f0 = unpack_half2(s_h[n][0]);
                        const float2 f1 = unpack_half2(s_h[n][1]);
                        const float p0 = ptx_exp2f(fmaf(f0.x, sm_scale_log2, -shift0));
                        const float p1 = ptx_exp2f(fmaf(f0.y, sm_scale_log2, -shift0));
                        const float p2 = ptx_exp2f(fmaf(f1.x, sm_scale_log2, -shift1));
                        const float p3 = ptx_exp2f(fmaf(f1.y, sm_scale_log2, -shift1));
                        psum_s0 += (p0 + p1);
                        psum_s1 += (p2 + p3);
                        p_frag[n >> 1][(n & 1) * 2 + 0] = pack_half2(p0, p1);
                        p_frag[n >> 1][(n & 1) * 2 + 1] = pack_half2(p2, p3);
                    }
                } else {
                    #pragma unroll
                    for (int n = 0; n < 8; ++n) {
                        const float2 f0 = unpack_half2(s_h[n][0]);
                        const float2 f1 = unpack_half2(s_h[n][1]);
                        const int pk_a = k0 + n * 8 + t * 2;
                        const int pk_b = pk_a + 1;
                        const bool va = (pk_a < s_hi) && (pk_a <= my_pos);
                        const bool vb = (pk_b < s_hi) && (pk_b <= my_pos);
                        const float p0 = va ? ptx_exp2f(fmaf(f0.x, sm_scale_log2, -shift0)) : 0.0f;
                        const float p1 = vb ? ptx_exp2f(fmaf(f0.y, sm_scale_log2, -shift0)) : 0.0f;
                        const float p2 = va ? ptx_exp2f(fmaf(f1.x, sm_scale_log2, -shift1)) : 0.0f;
                        const float p3 = vb ? ptx_exp2f(fmaf(f1.y, sm_scale_log2, -shift1)) : 0.0f;
                        psum_s0 += (p0 + p1);
                        psum_s1 += (p2 + p3);
                        p_frag[n >> 1][(n & 1) * 2 + 0] = pack_half2(p0, p1);
                        p_frag[n >> 1][(n & 1) * 2 + 1] = pack_half2(p2, p3);
                    }
                }
                psum_s0 += __shfl_xor_sync(0xffffffffu, psum_s0, 1);
                psum_s0 += __shfl_xor_sync(0xffffffffu, psum_s0, 2);
                psum_s1 += __shfl_xor_sync(0xffffffffu, psum_s1, 1);
                psum_s1 += __shfl_xor_sync(0xffffffffu, psum_s1, 2);

                const float beta0 = (rm0 == -FLT_MAX) ? 0.0f : (8.0f * ptx_exp2f(rm0 - m_new0));
                const float beta1 = (rm1 == -FLT_MAX) ? 0.0f : (8.0f * ptx_exp2f(rm1 - m_new1));
                l0 = fmaf(psum_s0, beta0, l0 * alpha0);
                l1 = fmaf(psum_s1, beta1, l1 * alpha1);
                const bool rescale = __any_sync(0xffffffffu, (m_new0 != m0) || (m_new1 != m1));
                m0 = m_new0;
                m1 = m_new1;

                if (rescale) {
                    #pragma unroll
                    for (int dn8 = 0; dn8 < 16; ++dn8) {
                        o_acc[dn8][0] *= alpha0;
                        o_acc[dn8][1] *= alpha0;
                        o_acc[dn8][2] *= alpha1;
                        o_acc[dn8][3] *= alpha1;
                    }
                }

                #pragma unroll
                for (int dn16 = 0; dn16 < 8; ++dn16) {
                    const int v_u4 = dn16 * 2 + v_ld_u4_off;
                    uint32_t to0[2] = {0u, 0u};
                    uint32_t to1[2] = {0u, 0u};
                    #pragma unroll
                    for (int pk = 0; pk < 4; ++pk) {
                        uint32_t vf[4];
                        ldmatrix_x4_trans(vf, &s_v[swz_u4(pk * 16 + v_ld_row_off, v_u4)]);
                        uint32_t v0[2] = {vf[0], vf[1]};
                        uint32_t v1[2] = {vf[2], vf[3]};
                        mma_m16n8k16_f16(to0, p_frag[pk], v0);
                        mma_m16n8k16_f16(to1, p_frag[pk], v1);
                    }
                    const float2 t00 = unpack_half2(to0[0]);
                    const float2 t01 = unpack_half2(to0[1]);
                    const float2 t10 = unpack_half2(to1[0]);
                    const float2 t11 = unpack_half2(to1[1]);
                    o_acc[dn16 * 2 + 0][0] = fmaf(beta0, t00.x, o_acc[dn16 * 2 + 0][0]);
                    o_acc[dn16 * 2 + 0][1] = fmaf(beta0, t00.y, o_acc[dn16 * 2 + 0][1]);
                    o_acc[dn16 * 2 + 0][2] = fmaf(beta1, t01.x, o_acc[dn16 * 2 + 0][2]);
                    o_acc[dn16 * 2 + 0][3] = fmaf(beta1, t01.y, o_acc[dn16 * 2 + 0][3]);
                    o_acc[dn16 * 2 + 1][0] = fmaf(beta0, t10.x, o_acc[dn16 * 2 + 1][0]);
                    o_acc[dn16 * 2 + 1][1] = fmaf(beta0, t10.y, o_acc[dn16 * 2 + 1][1]);
                    o_acc[dn16 * 2 + 1][2] = fmaf(beta1, t11.x, o_acc[dn16 * 2 + 1][2]);
                    o_acc[dn16 * 2 + 1][3] = fmaf(beta1, t11.y, o_acc[dn16 * 2 + 1][3]);
                }
            }

            if (ti + 1 < stiles) {
                cp_async_wait_grp<K_STAGES - 1>();
                __syncthreads();
                dequant_global_stage_bc64(
                    stg_base + ((ti + 1) % K_STAGES) * kGlobalStageU4,
                    s_k, s_v, s_lo + (ti + 1) * K_BC, s_hi, tid);
                __syncthreads();
            }
        }
        cp_async_wait_grp<0>();
        if (has_inf) __syncthreads();
    }

    if (has_inf) {
        const int inf_m = m_active;
        const int lora_start = (d_params->lora_row_start >= 0 && d_params->lora_row_start < inf_m)
            ? d_params->lora_row_start : inf_m;
        const uint32_t mask = (q_active && q_row_g < kMaxSpecRows) ? d_params->batch_mask[q_row_g] : 0u;

        #pragma unroll 1
        for (int phase = 0; phase < 2; ++phase) {
            const int p_off = (phase == 0) ? 0 : lora_start;
            const int p_len = (phase == 0) ? lora_start : (inf_m - lora_start);
            if (p_len <= 0) continue;
            const int n_tiles = (p_len + 15) >> 4;
            for (int r = t_row; r < n_tiles * 16; r += 32) {
                uint4 kv_k = make_uint4(0u, 0u, 0u, 0u);
                uint4 kv_v = make_uint4(0u, 0u, 0u, 0u);
                if (r < p_len) load_inflight_u4<false>(kv, layer_local_idx, kvh, p_off + r, t_u4, kv_k, kv_v);
                s_k[swz_u4(r, t_u4)] = kv_k;
                s_v[swz_u4(r, t_u4)] = kv_v;
            }
            __syncthreads();
            if (q_active && (phase == 0 || ((mask >> lora_start) != 0u))) {
                for (int nt = 0; nt < n_tiles; ++nt) {
                    const int base_k = nt * 16;
                    uint16_t vmask = 0u;
                    for (int c = 0; c < 16; ++c) {
                        const int kb = base_k + c;
                        const int kr = p_off + kb;
                        if (kb < p_len && ((mask >> kr) & 1u)) vmask |= static_cast<uint16_t>(1u << c);
                    }
                    if (vmask != 0u) {
                        warp_attend_tile16_splitq<P2_QK_FP32>(
                            q_lo, s_q_hi, tid, s_k, s_v, nt,
                            k_ld_row, k_ld_u4_off, v_ld_row_off, v_ld_u4_off, t,
                            sm_scale_log2, vmask, m0, m1, l0, l1, o_acc);
                    }
                }
            }
            __syncthreads();
        }
    }

    if (q_active) {
        const int qh0 = kvh * kGqa + g;
        const int qh1 = qh0 + 8;
        const size_t o_off0 = partial_o_idx(q_row, qh0, split_id, n_q_heads, num_splits);
        const size_t o_off1 = partial_o_idx(q_row, qh1, split_id, n_q_heads, num_splits);
        #pragma unroll
        for (int dn8 = 0; dn8 < 16; ++dn8) {
            const int col = dn8 * 8 + t * 2;
            *reinterpret_cast<float2*>(partial_o + o_off0 + col) = make_float2(o_acc[dn8][0], o_acc[dn8][1]);
            *reinterpret_cast<float2*>(partial_o + o_off1 + col) = make_float2(o_acc[dn8][2], o_acc[dn8][3]);
        }
        if (t == 0) {
            partial_ml[partial_ml_idx(q_row, qh0, split_id, n_q_heads, num_splits)] = make_float2(m0, l0);
            partial_ml[partial_ml_idx(q_row, qh1, split_id, n_q_heads, num_splits)] = make_float2(m1, l1);
        }
    }
}

template <bool IS_SWA, int K_BC>
__global__ __launch_bounds__(128)
void splitk_reduce_kernel(
    const float* __restrict__ partial_o,
    const float2* __restrict__ partial_ml,
    const half* __restrict__ gate_f16,
    half* __restrict__ out_f16,
    const half* __restrict__ o_proj_suh,
    half* __restrict__ a_had_f16,
    const DeviceStepParams* __restrict__ d_params,
    int n_q_heads,
    int num_splits,
    int q_row_off
) {
    constexpr float kInvSqrt128 = 0.088388347648f;
    const int q_row = blockIdx.y;
    const int q_row_g = q_row_off + q_row;
    if (q_row_g >= d_params->m) return;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int qh = blockIdx.x * 4 + wid;
    if (qh >= n_q_heads) return;
    const int d4 = lane * 4;

    const int active_splits = compute_active_splits(
        d_params->committed_len, d_params->sliding_window, num_splits, IS_SWA, K_BC);

    const size_t head_col_off = static_cast<size_t>(qh) * kHeadDim + d4;
    const size_t idx = static_cast<size_t>(q_row_g) * n_q_heads * kHeadDim + head_col_off;
    const size_t ml_base = partial_ml_idx(q_row, qh, 0, n_q_heads, num_splits);
    const size_t o_base = partial_o_idx(q_row, qh, 0, n_q_heads, num_splits);

    float4 out_v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (active_splits == 1) {
        const float2 ml = partial_ml[ml_base];
        if (ml.y > 0.0f) {
            const float inv = 1.0f / ml.y;
            const float4 pv = *reinterpret_cast<const float4*>(partial_o + o_base + d4);
            out_v = make_float4(pv.x * inv, pv.y * inv, pv.z * inv, pv.w * inv);
        }
    } else {
        float m_global = -FLT_MAX;
        for (int s = 0; s < active_splits; ++s) {
            const float2 ml = partial_ml[ml_base + s];
            if (ml.y > 0.0f) {
                m_global = fmaxf(m_global, ml.x);
            }
        }
        if (m_global != -FLT_MAX) {
            float l_total = 0.0f;
            float4 o_total = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int s = 0; s < active_splits; ++s) {
                const float2 ml = partial_ml[ml_base + s];
                if (ml.y > 0.0f) {
                    const float scale_s = ptx_exp2f(ml.x - m_global);
                    l_total = fmaf(ml.y, scale_s, l_total);
                    const float4 pv = *reinterpret_cast<const float4*>(
                        partial_o + o_base + static_cast<size_t>(s) * kHeadDim + d4);
                    o_total.x = fmaf(pv.x, scale_s, o_total.x);
                    o_total.y = fmaf(pv.y, scale_s, o_total.y);
                    o_total.z = fmaf(pv.z, scale_s, o_total.z);
                    o_total.w = fmaf(pv.w, scale_s, o_total.w);
                }
            }
            if (l_total > 0.0f) {
                const float inv = 1.0f / l_total;
                out_v = make_float4(o_total.x * inv, o_total.y * inv, o_total.z * inv, o_total.w * inv);
            }
        }
    }

    half2 h01 = __floats2half2_rn(out_v.x, out_v.y);
    half2 h23 = __floats2half2_rn(out_v.z, out_v.w);
    if (gate_f16) {
        const uint2 gu = *reinterpret_cast<const uint2*>(gate_f16 + idx);
        const half2* g2 = reinterpret_cast<const half2*>(&gu);
        const float2 gf0 = __half22float2(g2[0]);
        const float2 gf1 = __half22float2(g2[1]);
        const float2 af0 = __half22float2(h01);
        const float2 af1 = __half22float2(h23);
        h01 = __floats2half2_rn(af0.x / (1.0f + expf(-gf0.x)), af0.y / (1.0f + expf(-gf0.y)));
        h23 = __floats2half2_rn(af1.x / (1.0f + expf(-gf1.x)), af1.y / (1.0f + expf(-gf1.y)));
    }
    uint2 raw_out;
    raw_out.x = *reinterpret_cast<const uint32_t*>(&h01);
    raw_out.y = *reinterpret_cast<const uint32_t*>(&h23);
    *reinterpret_cast<uint2*>(out_f16 + idx) = raw_out;

    if (o_proj_suh && a_had_f16) {
        const uint2 su = *reinterpret_cast<const uint2*>(o_proj_suh + head_col_off);
        const half2* s2 = reinterpret_cast<const half2*>(&su);
        h01 = __hmul2(h01, s2[0]);
        h23 = __hmul2(h23, s2[1]);
        const float v0 = __half2float(__low2half(h01));
        const float v1 = __half2float(__high2half(h01));
        const float v2 = __half2float(__low2half(h23));
        const float v3 = __half2float(__high2half(h23));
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
        const half2 r01 = __floats2half2_rn(h0 * kInvSqrt128, h1 * kInvSqrt128);
        const half2 r23 = __floats2half2_rn(h2 * kInvSqrt128, h3 * kInvSqrt128);
        uint2 had_out;
        had_out.x = *reinterpret_cast<const uint32_t*>(&r01);
        had_out.y = *reinterpret_cast<const uint32_t*>(&r23);
        *reinterpret_cast<uint2*>(a_had_f16 + idx) = had_out;
    }
}

}

void init_attention_decode_attrs() {
    static std::once_flag once;
    std::call_once(once, []() {
        auto set_max_sh = [](const void* fn) {
            CUDA_CHECK(cudaFuncSetAttribute(
                fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
        };
        set_max_sh(reinterpret_cast<const void*>(splitk_flash_decode_tc_kernel<true, 4, true, true>));
        set_max_sh(reinterpret_cast<const void*>(splitk_flash_decode_tc_kernel<true, 8, true, true>));
        set_max_sh(reinterpret_cast<const void*>(splitk_flash_decode_tc_kernel<false, 4, false, MGE_GLOBAL_P2_QK_FP32>));
        set_max_sh(reinterpret_cast<const void*>(splitk_flash_decode_tc_kernel<false, 8, false, MGE_GLOBAL_P2_QK_FP32>));
        CUDA_CHECK(cudaFuncSetAttribute(
            reinterpret_cast<const void*>(splitk_flash_decode_global_w16_bc64_cp3_kernel<MGE_GLOBAL_P2_QK_FP32>),
            cudaFuncAttributeMaxDynamicSharedMemorySize, 96256));
        set_max_sh(reinterpret_cast<const void*>(splitk_flash_decode_global_w16_bc64_cp3_kernel<MGE_GLOBAL_P2_QK_FP32>));
        set_max_sh(reinterpret_cast<const void*>(splitk_reduce_kernel<true, 32>));
        set_max_sh(reinterpret_cast<const void*>(splitk_reduce_kernel<true, 64>));
        set_max_sh(reinterpret_cast<const void*>(splitk_reduce_kernel<false, 32>));
        set_max_sh(reinterpret_cast<const void*>(splitk_reduce_kernel<false, 64>));
    });
}

void attention_decode_splitk(
    const half* q_f16,
    const kv::KvCacheView& kv,
    int layer_local_idx,
    bool is_swa,
    half* out_f16,
    float* partial_o,
    float2* partial_ml,
    const DeviceStepParams* d_params,
    int m_launch,
    int n_q_heads,
    int n_kv_heads,
    int head_dim,
    float sm_scale,
    int num_splits,
    cudaStream_t stream,
    const half* gate_f16,
    const half* o_proj_suh,
    half* a_had_f16,
    int q_row_off
) {
    if (head_dim != kHeadDim || n_q_heads / n_kv_heads != kGqa) {
        throw std::runtime_error("attention_decode_splitk requires head_dim==128 and GQA==16");
    }
    if (m_launch <= 0 || m_launch > kMaxSpecRows) {
        throw std::runtime_error("attention_decode_splitk: m_launch must be in 1..24");
    }
    if (num_splits <= 0 || num_splits > kMaxSplits) {
        throw std::runtime_error("attention_decode_splitk: num_splits must be in 1..128");
    }

    const float sm_scale_log2 = sm_scale * kLog2E;
    const dim3 rgrid((n_q_heads + 3) / 4, m_launch);

    if (is_swa) {
        if (m_launch > 4) {
            const dim3 grid((m_launch + 7) / 8, n_kv_heads, num_splits);
            splitk_flash_decode_tc_kernel<true, 8, true, true><<<grid, 256, 0, stream>>>(
                q_f16, kv, layer_local_idx, partial_o, partial_ml, d_params,
                n_q_heads, n_kv_heads, sm_scale_log2, num_splits, q_row_off);
            CUDA_CHECK(cudaPeekAtLastError());
            splitk_reduce_kernel<true, 64><<<rgrid, 128, 0, stream>>>(
                partial_o, partial_ml, gate_f16, out_f16, o_proj_suh, a_had_f16, d_params, n_q_heads, num_splits, q_row_off);
        } else {
            const int q_groups = (m_launch + 3) / 4;
            const dim3 grid(q_groups, n_kv_heads, num_splits);
            splitk_flash_decode_tc_kernel<true, 4, true, true><<<grid, 128, 0, stream>>>(
                q_f16, kv, layer_local_idx, partial_o, partial_ml, d_params,
                n_q_heads, n_kv_heads, sm_scale_log2, num_splits, q_row_off);
            CUDA_CHECK(cudaPeekAtLastError());
            splitk_reduce_kernel<true, 32><<<rgrid, 128, 0, stream>>>(
                partial_o, partial_ml, gate_f16, out_f16, o_proj_suh, a_had_f16, d_params, n_q_heads, num_splits, q_row_off);
        }
    } else if (m_launch > 8) {
        const dim3 grid((m_launch + 15) / 16, n_kv_heads, num_splits);
        splitk_flash_decode_global_w16_bc64_cp3_kernel<MGE_GLOBAL_P2_QK_FP32><<<grid, 512, 96256, stream>>>(
            q_f16, kv, layer_local_idx, partial_o, partial_ml, d_params,
            n_q_heads, n_kv_heads, sm_scale_log2, num_splits, q_row_off);
        CUDA_CHECK(cudaPeekAtLastError());
        splitk_reduce_kernel<false, 64><<<rgrid, 128, 0, stream>>>(
            partial_o, partial_ml, gate_f16, out_f16, o_proj_suh, a_had_f16, d_params, n_q_heads, num_splits, q_row_off);
    } else if (m_launch > 4) {
        const dim3 grid((m_launch + 7) / 8, n_kv_heads, num_splits);
        splitk_flash_decode_tc_kernel<false, 8, false, MGE_GLOBAL_P2_QK_FP32><<<grid, 256, 0, stream>>>(
            q_f16, kv, layer_local_idx, partial_o, partial_ml, d_params,
            n_q_heads, n_kv_heads, sm_scale_log2, num_splits, q_row_off);
        CUDA_CHECK(cudaPeekAtLastError());
        splitk_reduce_kernel<false, 64><<<rgrid, 128, 0, stream>>>(
            partial_o, partial_ml, gate_f16, out_f16, o_proj_suh, a_had_f16, d_params, n_q_heads, num_splits, q_row_off);
    } else {
        const int q_groups = (m_launch + 3) / 4;
        const dim3 grid(q_groups, n_kv_heads, num_splits);
        splitk_flash_decode_tc_kernel<false, 4, false, MGE_GLOBAL_P2_QK_FP32><<<grid, 128, 0, stream>>>(
            q_f16, kv, layer_local_idx, partial_o, partial_ml, d_params,
            n_q_heads, n_kv_heads, sm_scale_log2, num_splits, q_row_off);
        CUDA_CHECK(cudaPeekAtLastError());
        splitk_reduce_kernel<false, 32><<<rgrid, 128, 0, stream>>>(
            partial_o, partial_ml, gate_f16, out_f16, o_proj_suh, a_had_f16, d_params, n_q_heads, num_splits, q_row_off);
    }
    CUDA_CHECK(cudaPeekAtLastError());
}

}
