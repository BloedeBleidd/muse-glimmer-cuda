#include "attention_prefill.cuh"
#include "../common/cuda_utils.hpp"

#include <cfloat>
#include <cstdint>
#include <mutex>
#include <stdexcept>

namespace mge::ops {

namespace {

constexpr int kBr = 64;
constexpr int kBc = 64;
constexpr int kHeadDim = 128;
constexpr int kThreads = 128;
constexpr int kU4PerRow = kHeadDim / 8;
constexpr int kGqa = 16;
constexpr int kQPosGqa = 16;
constexpr int kThreadsGqa = 512;
constexpr float kLog2E = 1.4426950408889634f;

__device__ __forceinline__ float ptx_exp2f(float x) {
    float r;
    asm volatile("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ half2 ldcs_half2(const half2* p) {
    uint32_t u = __ldcs(reinterpret_cast<const uint32_t*>(p));
    return *reinterpret_cast<const half2*>(&u);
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

__device__ __forceinline__ float2 unpack_half2(uint32_t u) {
    return __half22float2(*reinterpret_cast<const half2*>(&u));
}

__device__ __forceinline__ void mma_m16n8k16_f32(float* c, const uint32_t* a, const uint32_t* b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
                   "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ uint32_t pack_half2(float a, float b) {
    half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ int swz_u4(int row, int u4_col) {
    return row * kU4PerRow + (u4_col ^ (row & 7));
}

template <bool IS_SWA>
__global__ __launch_bounds__(kThreads, 2)
void flash_attn2_prefill_kernel(
    const half* __restrict__ q_f16,
    kv::KvCacheView kv,
    int layer_local_idx,
    half* __restrict__ out_f16,
    const DeviceStepParams* __restrict__ d_params,
    int n_q_heads,
    int n_kv_heads,
    float sm_scale_log2
) {
    const int m = d_params->m;
    const int q_block_start = blockIdx.y * kBr;
    if (q_block_start >= m) return;
    const int q_block_end = min(q_block_start + kBr, m);

    const int qh = blockIdx.x;
    const int gqa_group = n_q_heads / n_kv_heads;
    const int kvh = qh / gqa_group;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int sw = d_params->sliding_window;

    __shared__ __align__(16) uint4 s_k[kBr * kU4PerRow];
    __shared__ __align__(16) uint4 s_v[kBc * kU4PerRow];
    __shared__ int s_pos_q[kBr];
    __shared__ int s_q_bounds[2];

    if (tid < kBr) {
        int qr = q_block_start + tid;
        s_pos_q[tid] = (qr < m) ? d_params->pos[qr] : -1;
    }
    __syncthreads();
    if (tid == 0) {
        int pmin = 0x7fffffff;
        int pmax = -1;
        for (int i = 0; i < (q_block_end - q_block_start); ++i) {
            int p = s_pos_q[i];
            if (p >= 0) {
                pmin = min(pmin, p);
                pmax = max(pmax, p);
            }
        }
        s_q_bounds[0] = pmin;
        s_q_bounds[1] = pmax;
    }

    const size_t q_row_stride_u4 = static_cast<size_t>(n_q_heads) * kU4PerRow;
    const int t_row = tid >> 4;
    const int t_u4 = tid & 15;
    #pragma unroll
    for (int it = 0; it < kBr / 8; ++it) {
        int r = it * 8 + t_row;
        int qr = q_block_start + r;
        uint4 qv = make_uint4(0u, 0u, 0u, 0u);
        if (qr < m) {
            const uint4* q_ptr = reinterpret_cast<const uint4*>(q_f16) +
                static_cast<size_t>(qr) * q_row_stride_u4 + qh * kU4PerRow;
            qv = q_ptr[t_u4];
        }
        s_k[swz_u4(r, t_u4)] = qv;
    }
    __syncthreads();

    uint32_t q_frag[8][4];
    const int q_lrow = (lane & 7) + (((lane >> 3) & 1) << 3);
    const int q_lcol_u4 = (lane >> 4);
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        int r = warp * 16 + q_lrow;
        int c_u4 = ks * 2 + q_lcol_u4;
        ldmatrix_x4(q_frag[ks], &s_k[swz_u4(r, c_u4)]);
    }
    __syncthreads();

    const int pos_q_min = s_q_bounds[0];
    const int pos_q_max = s_q_bounds[1];
    if (pos_q_max < 0) return;

    const int kv_lo_raw = IS_SWA ? max(0, pos_q_min - (sw - 1)) : 0;
    const int kv_start = IS_SWA ? kv_lo_raw : (kv_lo_raw & ~(kBc - 1));
    const int kv_end = min(pos_q_max + 1, kv.max_seq);

    const int my_pos0 = s_pos_q[warp * 16 + g];
    const int my_pos1 = s_pos_q[warp * 16 + g + 8];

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

    for (int k0 = kv_start; k0 < kv_end; k0 += kBc) {
        const int tile_len = min(kBc, kv_end - k0);
        const bool is_interior = (k0 + kBc - 1 <= pos_q_min) &&
                                 (!IS_SWA || (pos_q_max - k0) < sw) &&
                                 (tile_len == kBc);

        if constexpr (IS_SWA) {
            #pragma unroll
            for (int it = 0; it < kBc / 8; ++it) {
                int r = it * 8 + t_row;
                int kp = k0 + r;
                uint4 kv_k = make_uint4(0u, 0u, 0u, 0u);
                uint4 kv_v = make_uint4(0u, 0u, 0u, 0u);
                if (kp < kv_end) {
                    const size_t off = kv::swa_slot_offset(layer_local_idx, kvh, kp % kv::kSwaRingCap);
                    kv_k = reinterpret_cast<const uint4*>(kv.swa_k + off)[t_u4];
                    kv_v = reinterpret_cast<const uint4*>(kv.swa_v + off)[t_u4];
                }
                s_k[swz_u4(r, t_u4)] = kv_k;
                s_v[swz_u4(r, t_u4)] = kv_v;
            }
        } else {
            const int pg0 = kv.page_table[k0 >> kv::kPageShift];
            const int pg1 = ((k0 + 32) < kv_end) ? kv.page_table[(k0 + 32) >> kv::kPageShift] : pg0;
            const int grp = t_u4 >> 2;
            #pragma unroll
            for (int it = 0; it < kBc / 8; ++it) {
                int r = it * 8 + t_row;
                int kp = k0 + r;
                uint4 kv_k = make_uint4(0u, 0u, 0u, 0u);
                uint4 kv_v = make_uint4(0u, 0u, 0u, 0u);
                if (kp < kv_end) {
                    const int phys = (r < 32) ? pg0 : pg1;
                    const int in_p = r & kv::kPageMask;
                    const size_t coff = kv::g_codes_off(layer_local_idx, kv.max_pages, phys, kvh, in_p) + t_u4;
                    const size_t poff = kv::g_params_off(layer_local_idx, kv.max_pages, phys, kvh, in_p) + grp;
                    const half2 k_par = ldcs_half2(kv.global_k_params + poff);
                    const half2 v_par = ldcs_half2(kv.global_v_params + poff);
                    kv_k = kv::asym_int4_dequant_u32_to_half8(__ldcs(kv.global_k_codes + coff), __half2half2(k_par.x), __half2half2(k_par.y));
                    kv_v = kv::asym_int4_dequant_u32_to_half8(__ldcs(kv.global_v_codes + coff), __half2half2(v_par.x), __half2half2(v_par.y));
                }
                s_k[swz_u4(r, t_u4)] = kv_k;
                s_v[swz_u4(r, t_u4)] = kv_v;
            }
        }
        __syncthreads();

        float s_acc[8][4];
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            s_acc[n][0] = s_acc[n][1] = s_acc[n][2] = s_acc[n][3] = 0.0f;
        }
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int c_u4 = ks * 2 + k_ld_u4_off;
            #pragma unroll
            for (int n16 = 0; n16 < 4; ++n16) {
                const int r = n16 * 16 + k_ld_row;
                uint32_t b[4];
                ldmatrix_x4(b, &s_k[swz_u4(r, c_u4)]);
                uint32_t b0[2] = {b[0], b[1]};
                uint32_t b1[2] = {b[2], b[3]};
                mma_m16n8k16_f32(s_acc[n16 * 2 + 0], q_frag[ks], b0);
                mma_m16n8k16_f32(s_acc[n16 * 2 + 1], q_frag[ks], b1);
            }
        }

        float rm0 = -FLT_MAX, rm1 = -FLT_MAX;
        if (is_interior) {
            #pragma unroll
            for (int n = 0; n < 8; ++n) {
                s_acc[n][0] *= sm_scale_log2;
                s_acc[n][1] *= sm_scale_log2;
                s_acc[n][2] *= sm_scale_log2;
                s_acc[n][3] *= sm_scale_log2;
                rm0 = fmaxf(rm0, fmaxf(s_acc[n][0], s_acc[n][1]));
                rm1 = fmaxf(rm1, fmaxf(s_acc[n][2], s_acc[n][3]));
            }
        } else {
            #pragma unroll
            for (int n = 0; n < 8; ++n) {
                const int pk_a = k0 + n * 8 + t * 2;
                const int pk_b = pk_a + 1;
                const bool va0 = (my_pos0 >= 0) && (pk_a < kv_end) && (pk_a <= my_pos0) && (!IS_SWA || (my_pos0 - pk_a) < sw);
                const bool vb0 = (my_pos0 >= 0) && (pk_b < kv_end) && (pk_b <= my_pos0) && (!IS_SWA || (my_pos0 - pk_b) < sw);
                const bool va1 = (my_pos1 >= 0) && (pk_a < kv_end) && (pk_a <= my_pos1) && (!IS_SWA || (my_pos1 - pk_a) < sw);
                const bool vb1 = (my_pos1 >= 0) && (pk_b < kv_end) && (pk_b <= my_pos1) && (!IS_SWA || (my_pos1 - pk_b) < sw);

                s_acc[n][0] = va0 ? (s_acc[n][0] * sm_scale_log2) : -FLT_MAX;
                s_acc[n][1] = vb0 ? (s_acc[n][1] * sm_scale_log2) : -FLT_MAX;
                s_acc[n][2] = va1 ? (s_acc[n][2] * sm_scale_log2) : -FLT_MAX;
                s_acc[n][3] = vb1 ? (s_acc[n][3] * sm_scale_log2) : -FLT_MAX;
                rm0 = fmaxf(rm0, fmaxf(s_acc[n][0], s_acc[n][1]));
                rm1 = fmaxf(rm1, fmaxf(s_acc[n][2], s_acc[n][3]));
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

        l0 *= alpha0;
        l1 *= alpha1;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            o_acc[i][0] *= alpha0;
            o_acc[i][1] *= alpha0;
            o_acc[i][2] *= alpha1;
            o_acc[i][3] *= alpha1;
        }

        float psum0 = 0.0f, psum1 = 0.0f;
        uint32_t p_frag[4][4];
        #pragma unroll
        for (int pk = 0; pk < 4; ++pk) {
            const int n0 = pk * 2;
            const int n1 = pk * 2 + 1;
            const float p00 = (s_acc[n0][0] == -FLT_MAX) ? 0.0f : ptx_exp2f(s_acc[n0][0] - m_new0);
            const float p01 = (s_acc[n0][1] == -FLT_MAX) ? 0.0f : ptx_exp2f(s_acc[n0][1] - m_new0);
            const float p02 = (s_acc[n0][2] == -FLT_MAX) ? 0.0f : ptx_exp2f(s_acc[n0][2] - m_new1);
            const float p03 = (s_acc[n0][3] == -FLT_MAX) ? 0.0f : ptx_exp2f(s_acc[n0][3] - m_new1);
            const float p10 = (s_acc[n1][0] == -FLT_MAX) ? 0.0f : ptx_exp2f(s_acc[n1][0] - m_new0);
            const float p11 = (s_acc[n1][1] == -FLT_MAX) ? 0.0f : ptx_exp2f(s_acc[n1][1] - m_new0);
            const float p12 = (s_acc[n1][2] == -FLT_MAX) ? 0.0f : ptx_exp2f(s_acc[n1][2] - m_new1);
            const float p13 = (s_acc[n1][3] == -FLT_MAX) ? 0.0f : ptx_exp2f(s_acc[n1][3] - m_new1);

            psum0 += (p00 + p01 + p10 + p11);
            psum1 += (p02 + p03 + p12 + p13);
            p_frag[pk][0] = pack_half2(p00, p01);
            p_frag[pk][1] = pack_half2(p02, p03);
            p_frag[pk][2] = pack_half2(p10, p11);
            p_frag[pk][3] = pack_half2(p12, p13);
        }

        psum0 += __shfl_xor_sync(0xffffffffu, psum0, 1);
        psum0 += __shfl_xor_sync(0xffffffffu, psum0, 2);
        psum1 += __shfl_xor_sync(0xffffffffu, psum1, 1);
        psum1 += __shfl_xor_sync(0xffffffffu, psum1, 2);
        l0 += psum0;
        l1 += psum1;
        m0 = m_new0;
        m1 = m_new1;

        #pragma unroll
        for (int pk = 0; pk < 4; ++pk) {
            const int v_row = pk * 16 + v_ld_row_off;
            #pragma unroll
            for (int dn16 = 0; dn16 < 8; ++dn16) {
                const int v_u4 = dn16 * 2 + v_ld_u4_off;
                uint32_t vf[4];
                ldmatrix_x4_trans(vf, &s_v[swz_u4(v_row, v_u4)]);
                uint32_t v0[2] = {vf[0], vf[1]};
                uint32_t v1[2] = {vf[2], vf[3]};
                mma_m16n8k16_f32(o_acc[dn16 * 2 + 0], p_frag[pk], v0);
                mma_m16n8k16_f32(o_acc[dn16 * 2 + 1], p_frag[pk], v1);
            }
        }
        __syncthreads();
    }

    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    const int r0 = q_block_start + warp * 16 + g;
    const int r1 = r0 + 8;
    const size_t out_row_stride = static_cast<size_t>(n_q_heads) * kHeadDim;
    const size_t qh_off = static_cast<size_t>(qh) * kHeadDim;

    #pragma unroll
    for (int dn8 = 0; dn8 < 16; ++dn8) {
        const int col = dn8 * 8 + t * 2;
        if (r0 < m) {
            half2* dst0 = reinterpret_cast<half2*>(out_f16 + static_cast<size_t>(r0) * out_row_stride + qh_off + col);
            *dst0 = __floats2half2_rn(o_acc[dn8][0] * inv_l0, o_acc[dn8][1] * inv_l0);
        }
        if (r1 < m) {
            half2* dst1 = reinterpret_cast<half2*>(out_f16 + static_cast<size_t>(r1) * out_row_stride + qh_off + col);
            *dst1 = __floats2half2_rn(o_acc[dn8][2] * inv_l1, o_acc[dn8][3] * inv_l1);
        }
    }
}

__device__ __forceinline__ void load_global_2_bc64(
    const kv::KvCacheView& kv,
    int layer_local_idx,
    int kvh,
    int k0,
    int kv_end,
    int t_row,
    int t_u4,
    int grp,
    uint32_t kc[2],
    uint32_t vc[2],
    half2 kp[2],
    half2 vp[2]
) {
    const int pg0 = kv.page_table[k0 >> kv::kPageShift];
    const bool has_pg1 = (k0 + kv::kPageSize) < kv_end;
    const int pg1 = has_pg1 ? kv.page_table[(k0 >> kv::kPageShift) + 1] : 0;
    const half2 zero_p = __halves2half2(__float2half_rn(0.0f), __float2half_rn(0.0f));

    if ((k0 + t_row) < kv_end) {
        const size_t coff = kv::g_codes_off(layer_local_idx, kv.max_pages, pg0, kvh, t_row) + t_u4;
        const size_t poff = kv::g_params_off(layer_local_idx, kv.max_pages, pg0, kvh, t_row) + grp;
        kc[0] = __ldcs(kv.global_k_codes + coff);
        vc[0] = __ldcs(kv.global_v_codes + coff);
        kp[0] = ldcs_half2(kv.global_k_params + poff);
        vp[0] = ldcs_half2(kv.global_v_params + poff);
    } else {
        kc[0] = 0u; vc[0] = 0u; kp[0] = zero_p; vp[0] = zero_p;
    }

    if (has_pg1 && (k0 + 32 + t_row) < kv_end) {
        const size_t coff = kv::g_codes_off(layer_local_idx, kv.max_pages, pg1, kvh, t_row) + t_u4;
        const size_t poff = kv::g_params_off(layer_local_idx, kv.max_pages, pg1, kvh, t_row) + grp;
        kc[1] = __ldcs(kv.global_k_codes + coff);
        vc[1] = __ldcs(kv.global_v_codes + coff);
        kp[1] = ldcs_half2(kv.global_k_params + poff);
        vp[1] = ldcs_half2(kv.global_v_params + poff);
    } else {
        kc[1] = 0u; vc[1] = 0u; kp[1] = zero_p; vp[1] = zero_p;
    }
}

__device__ __forceinline__ void dequant_global_2_to_smem_bc64(
    uint4* s_k,
    uint4* s_v,
    int t_row,
    int t_u4,
    const uint32_t kc[2],
    const uint32_t vc[2],
    const half2 kp[2],
    const half2 vp[2]
) {
    s_k[swz_u4(t_row, t_u4)] = kv::asym_int4_dequant_u32_to_half8(
        kc[0], __half2half2(kp[0].x), __half2half2(kp[0].y));
    s_v[swz_u4(t_row, t_u4)] = kv::asym_int4_dequant_u32_to_half8(
        vc[0], __half2half2(vp[0].x), __half2half2(vp[0].y));
    s_k[swz_u4(32 + t_row, t_u4)] = kv::asym_int4_dequant_u32_to_half8(
        kc[1], __half2half2(kp[1].x), __half2half2(kp[1].y));
    s_v[swz_u4(32 + t_row, t_u4)] = kv::asym_int4_dequant_u32_to_half8(
        vc[1], __half2half2(vp[1].x), __half2half2(vp[1].y));
}

template <bool IS_SWA>
__global__ __launch_bounds__(kThreadsGqa, 1)
void flash_attn2_prefill_gqa16_kernel(
    const half* __restrict__ q_f16,
    kv::KvCacheView kv,
    int layer_local_idx,
    half* __restrict__ out_f16,
    const DeviceStepParams* __restrict__ d_params,
    int n_q_heads,
    int n_kv_heads,
    float sm_scale_log2
) {
    const int m = d_params->m;
    const int q_pos_start = blockIdx.y * kQPosGqa;
    if (q_pos_start >= m) return;
    const int q_pos_count = min(kQPosGqa, m - q_pos_start);

    const int kvh = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int sw = d_params->sliding_window;

    __shared__ __align__(16) uint4 s_k[kBc * kU4PerRow];
    __shared__ __align__(16) uint4 s_v[kBc * kU4PerRow];
    __shared__ int s_pos_q[kQPosGqa];
    __shared__ int s_q_bounds[2];

    if (tid < kQPosGqa) {
        const int qr = q_pos_start + tid;
        s_pos_q[tid] = (qr < m) ? d_params->pos[qr] : -1;
    }
    __syncthreads();
    if (tid == 0) {
        int pmin = 0x7fffffff;
        int pmax = -1;
        for (int i = 0; i < q_pos_count; ++i) {
            const int p = s_pos_q[i];
            if (p >= 0) {
                pmin = min(pmin, p);
                pmax = max(pmax, p);
            }
        }
        s_q_bounds[0] = pmin;
        s_q_bounds[1] = pmax;
    }

    const size_t q_row_stride_u4 = static_cast<size_t>(n_q_heads) * kU4PerRow;
    const size_t kvh_u4_off = static_cast<size_t>(kvh * kGqa) * kU4PerRow;
    const int t_row = tid >> 4;
    const int t_u4 = tid & 15;
    const int q_lrow = (lane & 7) + (((lane >> 3) & 1) << 3);
    const int q_lcol_u4 = lane >> 4;

    uint32_t q_frag[8][4];
    #pragma unroll
    for (int half_idx = 0; half_idx < 2; ++half_idx) {
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int r = it * 32 + t_row;
            const int qh_local = r & 15;
            const int pos_a = q_pos_start + half_idx * 8 + (r >> 4);
            const int pos_b = pos_a + 4;
            uint4 qva = make_uint4(0u, 0u, 0u, 0u);
            uint4 qvb = make_uint4(0u, 0u, 0u, 0u);
            if (pos_a < m) {
                qva = reinterpret_cast<const uint4*>(q_f16)[
                    static_cast<size_t>(pos_a) * q_row_stride_u4 + kvh_u4_off +
                    static_cast<size_t>(qh_local) * kU4PerRow + t_u4];
            }
            if (pos_b < m) {
                qvb = reinterpret_cast<const uint4*>(q_f16)[
                    static_cast<size_t>(pos_b) * q_row_stride_u4 + kvh_u4_off +
                    static_cast<size_t>(qh_local) * kU4PerRow + t_u4];
            }
            s_k[swz_u4(r, t_u4)] = qva;
            s_v[swz_u4(r, t_u4)] = qvb;
        }
        __syncthreads();
        if ((warp >> 3) == half_idx) {
            const int w_sub = warp & 7;
            const uint4* q_smem = (w_sub < 4) ? s_k : s_v;
            const int q_base_row = (w_sub & 3) * 16;
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                ldmatrix_x4(q_frag[ks], &q_smem[swz_u4(q_base_row + q_lrow, ks * 2 + q_lcol_u4)]);
            }
        }
        __syncthreads();
    }

    const int pos_q_min = s_q_bounds[0];
    const int pos_q_max = s_q_bounds[1];
    if (pos_q_max < 0) return;

    const int kv_lo_raw = IS_SWA ? max(0, pos_q_min - (sw - 1)) : 0;
    const int kv_start = IS_SWA ? kv_lo_raw : (kv_lo_raw & ~(kBc - 1));
    const int kv_end = min(pos_q_max + 1, kv.max_seq);
    if (kv_start >= kv_end) return;

    const int my_pos = s_pos_q[warp];
    const bool w_active = (my_pos >= 0);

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

    uint32_t pf_kc[2], pf_vc[2];
    half2 pf_kp[2], pf_vp[2];
    uint4 pf_sk[2], pf_sv[2];

    if constexpr (IS_SWA) {
        int slot0 = (kv_start + t_row) % kv::kSwaRingCap;
        int slot1 = slot0 + 32;
        if (slot1 >= kv::kSwaRingCap) slot1 -= kv::kSwaRingCap;
        if ((kv_start + t_row) < kv_end) {
            const size_t off0 = kv::swa_slot_offset(layer_local_idx, kvh, slot0);
            pf_sk[0] = reinterpret_cast<const uint4*>(kv.swa_k + off0)[t_u4];
            pf_sv[0] = reinterpret_cast<const uint4*>(kv.swa_v + off0)[t_u4];
        } else {
            pf_sk[0] = make_uint4(0u, 0u, 0u, 0u);
            pf_sv[0] = make_uint4(0u, 0u, 0u, 0u);
        }
        if ((kv_start + 32 + t_row) < kv_end) {
            const size_t off1 = kv::swa_slot_offset(layer_local_idx, kvh, slot1);
            pf_sk[1] = reinterpret_cast<const uint4*>(kv.swa_k + off1)[t_u4];
            pf_sv[1] = reinterpret_cast<const uint4*>(kv.swa_v + off1)[t_u4];
        } else {
            pf_sk[1] = make_uint4(0u, 0u, 0u, 0u);
            pf_sv[1] = make_uint4(0u, 0u, 0u, 0u);
        }
        s_k[swz_u4(t_row, t_u4)] = pf_sk[0];
        s_v[swz_u4(t_row, t_u4)] = pf_sv[0];
        s_k[swz_u4(32 + t_row, t_u4)] = pf_sk[1];
        s_v[swz_u4(32 + t_row, t_u4)] = pf_sv[1];
        __syncthreads();
    } else {
        load_global_2_bc64(kv, layer_local_idx, kvh, kv_start, kv_end, t_row, t_u4, grp, pf_kc, pf_vc, pf_kp, pf_vp);
        dequant_global_2_to_smem_bc64(s_k, s_v, t_row, t_u4, pf_kc, pf_vc, pf_kp, pf_vp);
        __syncthreads();
    }

    for (int k0 = kv_start; k0 < kv_end; k0 += kBc) {
        const int tile_len = min(kBc, kv_end - k0);
        const bool is_interior = (k0 + kBc - 1 <= pos_q_min) &&
                                 (!IS_SWA || (pos_q_max - k0) < sw) &&
                                 (tile_len == kBc);
        const int next_k0 = k0 + kBc;
        const bool has_next = (next_k0 < kv_end);

        if (has_next) {
            if constexpr (IS_SWA) {
                int slot0 = (next_k0 + t_row) % kv::kSwaRingCap;
                int slot1 = slot0 + 32;
                if (slot1 >= kv::kSwaRingCap) slot1 -= kv::kSwaRingCap;
                if ((next_k0 + t_row) < kv_end) {
                    const size_t off0 = kv::swa_slot_offset(layer_local_idx, kvh, slot0);
                    pf_sk[0] = reinterpret_cast<const uint4*>(kv.swa_k + off0)[t_u4];
                    pf_sv[0] = reinterpret_cast<const uint4*>(kv.swa_v + off0)[t_u4];
                } else {
                    pf_sk[0] = make_uint4(0u, 0u, 0u, 0u);
                    pf_sv[0] = make_uint4(0u, 0u, 0u, 0u);
                }
                if ((next_k0 + 32 + t_row) < kv_end) {
                    const size_t off1 = kv::swa_slot_offset(layer_local_idx, kvh, slot1);
                    pf_sk[1] = reinterpret_cast<const uint4*>(kv.swa_k + off1)[t_u4];
                    pf_sv[1] = reinterpret_cast<const uint4*>(kv.swa_v + off1)[t_u4];
                } else {
                    pf_sk[1] = make_uint4(0u, 0u, 0u, 0u);
                    pf_sv[1] = make_uint4(0u, 0u, 0u, 0u);
                }
            } else {
                load_global_2_bc64(kv, layer_local_idx, kvh, next_k0, kv_end, t_row, t_u4, grp, pf_kc, pf_vc, pf_kp, pf_vp);
            }
        }

        if (w_active) {
            float s_acc[8][4];
            if constexpr (!IS_SWA) {
                uint32_t s_h[8][2];
                #pragma unroll
                for (int n = 0; n < 8; ++n) s_h[n][0] = s_h[n][1] = 0u;
                #pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    const int c_u4 = ks * 2 + k_ld_u4_off;
                    #pragma unroll
                    for (int n16 = 0; n16 < 4; ++n16) {
                        const int r = n16 * 16 + k_ld_row;
                        uint32_t b[4];
                        ldmatrix_x4(b, &s_k[swz_u4(r, c_u4)]);
                        uint32_t b0[2] = {b[0], b[1]};
                        uint32_t b1[2] = {b[2], b[3]};
                        mma_m16n8k16_f16(s_h[n16 * 2 + 0], q_frag[ks], b0);
                        mma_m16n8k16_f16(s_h[n16 * 2 + 1], q_frag[ks], b1);
                    }
                }
                #pragma unroll
                for (int n = 0; n < 8; ++n) {
                    const float2 f0 = unpack_half2(s_h[n][0]);
                    const float2 f1 = unpack_half2(s_h[n][1]);
                    s_acc[n][0] = f0.x; s_acc[n][1] = f0.y;
                    s_acc[n][2] = f1.x; s_acc[n][3] = f1.y;
                }
            } else {
                #pragma unroll
                for (int n = 0; n < 8; ++n) {
                    s_acc[n][0] = s_acc[n][1] = s_acc[n][2] = s_acc[n][3] = 0.0f;
                }
                #pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    const int c_u4 = ks * 2 + k_ld_u4_off;
                    #pragma unroll
                    for (int n16 = 0; n16 < 4; ++n16) {
                        const int r = n16 * 16 + k_ld_row;
                        uint32_t b[4];
                        ldmatrix_x4(b, &s_k[swz_u4(r, c_u4)]);
                        uint32_t b0[2] = {b[0], b[1]};
                        uint32_t b1[2] = {b[2], b[3]};
                        mma_m16n8k16_f32(s_acc[n16 * 2 + 0], q_frag[ks], b0);
                        mma_m16n8k16_f32(s_acc[n16 * 2 + 1], q_frag[ks], b1);
                    }
                }
            }

            float rm0 = -FLT_MAX, rm1 = -FLT_MAX;
            if (is_interior) {
                #pragma unroll
                for (int n = 0; n < 8; ++n) {
                    s_acc[n][0] *= sm_scale_log2;
                    s_acc[n][1] *= sm_scale_log2;
                    s_acc[n][2] *= sm_scale_log2;
                    s_acc[n][3] *= sm_scale_log2;
                    rm0 = fmaxf(rm0, fmaxf(s_acc[n][0], s_acc[n][1]));
                    rm1 = fmaxf(rm1, fmaxf(s_acc[n][2], s_acc[n][3]));
                }
            } else {
                #pragma unroll
                for (int n = 0; n < 8; ++n) {
                    const int pk_a = k0 + n * 8 + t * 2;
                    const int pk_b = pk_a + 1;
                    const bool va = (pk_a < kv_end) && (pk_a <= my_pos) && (!IS_SWA || (my_pos - pk_a) < sw);
                    const bool vb = (pk_b < kv_end) && (pk_b <= my_pos) && (!IS_SWA || (my_pos - pk_b) < sw);
                    s_acc[n][0] = va ? (s_acc[n][0] * sm_scale_log2) : -FLT_MAX;
                    s_acc[n][1] = vb ? (s_acc[n][1] * sm_scale_log2) : -FLT_MAX;
                    s_acc[n][2] = va ? (s_acc[n][2] * sm_scale_log2) : -FLT_MAX;
                    s_acc[n][3] = vb ? (s_acc[n][3] * sm_scale_log2) : -FLT_MAX;
                    rm0 = fmaxf(rm0, fmaxf(s_acc[n][0], s_acc[n][1]));
                    rm1 = fmaxf(rm1, fmaxf(s_acc[n][2], s_acc[n][3]));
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
                for (int i = 0; i < 16; ++i) {
                    o_acc[i][0] *= alpha0;
                    o_acc[i][1] *= alpha0;
                    o_acc[i][2] *= alpha1;
                    o_acc[i][3] *= alpha1;
                }
            }

            const float shift0 = rm0 + 3.0f;
            const float shift1 = rm1 + 3.0f;
            float psum_s0 = 0.0f, psum_s1 = 0.0f;
            uint32_t p_frag[4][4];
            if (is_interior) {
                #pragma unroll
                for (int pk = 0; pk < 4; ++pk) {
                    const int n0 = pk * 2;
                    const int n1 = pk * 2 + 1;
                    const float p00 = ptx_exp2f(s_acc[n0][0] - shift0);
                    const float p01 = ptx_exp2f(s_acc[n0][1] - shift0);
                    const float p02 = ptx_exp2f(s_acc[n0][2] - shift1);
                    const float p03 = ptx_exp2f(s_acc[n0][3] - shift1);
                    const float p10 = ptx_exp2f(s_acc[n1][0] - shift0);
                    const float p11 = ptx_exp2f(s_acc[n1][1] - shift0);
                    const float p12 = ptx_exp2f(s_acc[n1][2] - shift1);
                    const float p13 = ptx_exp2f(s_acc[n1][3] - shift1);
                    psum_s0 += (p00 + p01 + p10 + p11);
                    psum_s1 += (p02 + p03 + p12 + p13);
                    p_frag[pk][0] = pack_half2(p00, p01);
                    p_frag[pk][1] = pack_half2(p02, p03);
                    p_frag[pk][2] = pack_half2(p10, p11);
                    p_frag[pk][3] = pack_half2(p12, p13);
                }
            } else {
                #pragma unroll
                for (int pk = 0; pk < 4; ++pk) {
                    const int n0 = pk * 2;
                    const int n1 = pk * 2 + 1;
                    const float p00 = (s_acc[n0][0] == -FLT_MAX) ? 0.0f : ptx_exp2f(s_acc[n0][0] - shift0);
                    const float p01 = (s_acc[n0][1] == -FLT_MAX) ? 0.0f : ptx_exp2f(s_acc[n0][1] - shift0);
                    const float p02 = (s_acc[n0][2] == -FLT_MAX) ? 0.0f : ptx_exp2f(s_acc[n0][2] - shift1);
                    const float p03 = (s_acc[n0][3] == -FLT_MAX) ? 0.0f : ptx_exp2f(s_acc[n0][3] - shift1);
                    const float p10 = (s_acc[n1][0] == -FLT_MAX) ? 0.0f : ptx_exp2f(s_acc[n1][0] - shift0);
                    const float p11 = (s_acc[n1][1] == -FLT_MAX) ? 0.0f : ptx_exp2f(s_acc[n1][1] - shift0);
                    const float p12 = (s_acc[n1][2] == -FLT_MAX) ? 0.0f : ptx_exp2f(s_acc[n1][2] - shift1);
                    const float p13 = (s_acc[n1][3] == -FLT_MAX) ? 0.0f : ptx_exp2f(s_acc[n1][3] - shift1);
                    psum_s0 += (p00 + p01 + p10 + p11);
                    psum_s1 += (p02 + p03 + p12 + p13);
                    p_frag[pk][0] = pack_half2(p00, p01);
                    p_frag[pk][1] = pack_half2(p02, p03);
                    p_frag[pk][2] = pack_half2(p10, p11);
                    p_frag[pk][3] = pack_half2(p12, p13);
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
                for (int pk = 0; pk < 4; ++pk) {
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
        __syncthreads();

        if (has_next) {
            if constexpr (IS_SWA) {
                s_k[swz_u4(t_row, t_u4)] = pf_sk[0];
                s_v[swz_u4(t_row, t_u4)] = pf_sv[0];
                s_k[swz_u4(32 + t_row, t_u4)] = pf_sk[1];
                s_v[swz_u4(32 + t_row, t_u4)] = pf_sv[1];
            } else {
                dequant_global_2_to_smem_bc64(s_k, s_v, t_row, t_u4, pf_kc, pf_vc, pf_kp, pf_vp);
            }
            __syncthreads();
        }
    }

    const int qr = q_pos_start + warp;
    if (qr < m) {
        const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        const size_t out_row_stride = static_cast<size_t>(n_q_heads) * kHeadDim;
        const size_t qh0_off = static_cast<size_t>(kvh * kGqa + g) * kHeadDim;
        const size_t qh1_off = qh0_off + static_cast<size_t>(8) * kHeadDim;
        const size_t row_base = static_cast<size_t>(qr) * out_row_stride;

        #pragma unroll
        for (int dn8 = 0; dn8 < 16; ++dn8) {
            const int col = dn8 * 8 + t * 2;
            *reinterpret_cast<half2*>(out_f16 + row_base + qh0_off + col) =
                __floats2half2_rn(o_acc[dn8][0] * inv_l0, o_acc[dn8][1] * inv_l0);
            *reinterpret_cast<half2*>(out_f16 + row_base + qh1_off + col) =
                __floats2half2_rn(o_acc[dn8][2] * inv_l1, o_acc[dn8][3] * inv_l1);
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
    int kv_end,
    int tid
) {
    const int pg0 = kv.page_table[k0 >> kv::kPageShift];
    const bool has_pg1 = (k0 + kv::kPageSize) < kv_end;
    const int pg1 = has_pg1 ? kv.page_table[(k0 >> kv::kPageShift) + 1] : pg0;

    const bool is_v = (tid >= 256);
    const int cidx = tid & 255;
    const int tok = cidx >> 2;
    const int u4 = cidx & 3;
    if ((k0 + tok) < kv_end) {
        const int pg = (tok < kv::kPageSize) ? pg0 : pg1;
        const uint32_t* cb = is_v ? kv.global_v_codes : kv.global_k_codes;
        cp_async_cg_16(stg + (is_v ? 256 : 0) + cidx,
                       reinterpret_cast<const uint4*>(
                           cb + kv::g_codes_off(layer_local_idx, kv.max_pages, pg, kvh, tok & kv::kPageMask)) + u4);
    }
    if (tid < 128) {
        const bool vp = (tid >= 64);
        const int ptok = tid & 63;
        if ((k0 + ptok) < kv_end) {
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
    int kv_end,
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
        if ((k0 + r) < kv_end) {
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

__global__ __launch_bounds__(kThreadsGqa, 1)
void flash_attn2_prefill_gqa16_global_cp3_kernel(
    const half* __restrict__ q_f16,
    kv::KvCacheView kv,
    int layer_local_idx,
    half* __restrict__ out_f16,
    const DeviceStepParams* __restrict__ d_params,
    int n_q_heads,
    int n_kv_heads,
    float sm_scale_log2
) {
    (void)n_kv_heads;
    constexpr int K_STAGES = 3;
    constexpr int kKVU4 = kBc * kU4PerRow;
    const int m = d_params->m;
    const int q_pos_start = blockIdx.y * kQPosGqa;
    if (q_pos_start >= m) return;
    const int q_pos_count = min(kQPosGqa, m - q_pos_start);

    const int kvh = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    extern __shared__ uint4 dyn_smem[];
    uint4* s_k = dyn_smem;
    uint4* s_v = dyn_smem + kKVU4;
    uint4* stg_base = dyn_smem + 2 * kKVU4;
    uint32_t* s_q_hi = reinterpret_cast<uint32_t*>(stg_base + K_STAGES * kGlobalStageU4);
    __shared__ int s_pos_q[kQPosGqa];
    __shared__ int s_q_bounds[2];

    if (tid < kQPosGqa) {
        const int qr = q_pos_start + tid;
        s_pos_q[tid] = (qr < m) ? d_params->pos[qr] : -1;
    }
    __syncthreads();
    if (tid == 0) {
        int pmin = 0x7fffffff;
        int pmax = -1;
        for (int i = 0; i < q_pos_count; ++i) {
            const int p = s_pos_q[i];
            if (p >= 0) {
                pmin = min(pmin, p);
                pmax = max(pmax, p);
            }
        }
        s_q_bounds[0] = pmin;
        s_q_bounds[1] = pmax;
    }

    const size_t q_row_stride_u4 = static_cast<size_t>(n_q_heads) * kU4PerRow;
    const size_t kvh_u4_off = static_cast<size_t>(kvh * kGqa) * kU4PerRow;
    const int t_row = tid >> 4;
    const int t_u4 = tid & 15;
    const int q_lrow = (lane & 7) + (((lane >> 3) & 1) << 3);
    const int q_lcol_u4 = lane >> 4;

    uint32_t q_lo[4][4];
    #pragma unroll
    for (int half_idx = 0; half_idx < 2; ++half_idx) {
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int r = it * 32 + t_row;
            const int qh_local = r & 15;
            const int pos_a = q_pos_start + half_idx * 8 + (r >> 4);
            const int pos_b = pos_a + 4;
            uint4 qva = make_uint4(0u, 0u, 0u, 0u);
            uint4 qvb = make_uint4(0u, 0u, 0u, 0u);
            if (pos_a < m) {
                qva = reinterpret_cast<const uint4*>(q_f16)[
                    static_cast<size_t>(pos_a) * q_row_stride_u4 + kvh_u4_off +
                    static_cast<size_t>(qh_local) * kU4PerRow + t_u4];
            }
            if (pos_b < m) {
                qvb = reinterpret_cast<const uint4*>(q_f16)[
                    static_cast<size_t>(pos_b) * q_row_stride_u4 + kvh_u4_off +
                    static_cast<size_t>(qh_local) * kU4PerRow + t_u4];
            }
            s_k[swz_u4(r, t_u4)] = qva;
            s_v[swz_u4(r, t_u4)] = qvb;
        }
        __syncthreads();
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

    const int kv_end = min(pos_q_max + 1, kv.max_seq);
    if (kv_end <= 0) return;

    const int my_pos = s_pos_q[warp];
    const bool w_active = (my_pos >= 0);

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

    const int stiles = (kv_end + kBc - 1) / kBc;
    #pragma unroll
    for (int st = 0; st < K_STAGES; ++st) {
        if (st < stiles) {
            cp_async_load_global_bc64(stg_base + st * kGlobalStageU4, kv, layer_local_idx, kvh, st * kBc, kv_end, tid);
        }
        cp_async_commit_grp();
    }
    cp_async_wait_grp<K_STAGES - 1>();
    __syncthreads();
    dequant_global_stage_bc64(stg_base, s_k, s_v, 0, kv_end, tid);
    __syncthreads();
    int ld_idx = K_STAGES;

    for (int ti = 0; ti < stiles; ++ti) {
        const int k0 = ti * kBc;
        const int tile_len = min(kBc, kv_end - k0);
        const bool is_interior = (k0 + kBc - 1 <= pos_q_min) && (tile_len == kBc);
        if (ti + 1 < stiles) {
            if (ld_idx < stiles) {
                cp_async_load_global_bc64(stg_base + (ti % K_STAGES) * kGlobalStageU4, kv, layer_local_idx, kvh, ld_idx * kBc, kv_end, tid);
            }
            cp_async_commit_grp();
            ++ld_idx;
        }

        if (w_active) {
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
                    if (pk_a < kv_end && pk_a <= my_pos) {
                        rm0 = fmaxf(rm0, f0.x * sm_scale_log2);
                        rm1 = fmaxf(rm1, f1.x * sm_scale_log2);
                    }
                    if (pk_b < kv_end && pk_b <= my_pos) {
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
                    const bool va = (pk_a < kv_end) && (pk_a <= my_pos);
                    const bool vb = (pk_b < kv_end) && (pk_b <= my_pos);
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
                s_k, s_v, (ti + 1) * kBc, kv_end, tid);
            __syncthreads();
        }
    }
    cp_async_wait_grp<0>();

    const int qr = q_pos_start + warp;
    if (qr < m) {
        const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        const size_t out_row_stride = static_cast<size_t>(n_q_heads) * kHeadDim;
        const size_t qh0_off = static_cast<size_t>(kvh * kGqa + g) * kHeadDim;
        const size_t qh1_off = qh0_off + static_cast<size_t>(8) * kHeadDim;
        const size_t row_base = static_cast<size_t>(qr) * out_row_stride;

        #pragma unroll
        for (int dn8 = 0; dn8 < 16; ++dn8) {
            const int col = dn8 * 8 + t * 2;
            *reinterpret_cast<half2*>(out_f16 + row_base + qh0_off + col) =
                __floats2half2_rn(o_acc[dn8][0] * inv_l0, o_acc[dn8][1] * inv_l0);
            *reinterpret_cast<half2*>(out_f16 + row_base + qh1_off + col) =
                __floats2half2_rn(o_acc[dn8][2] * inv_l1, o_acc[dn8][3] * inv_l1);
        }
    }
}

}

void init_attention_prefill_attrs() {
    static std::once_flag once;
    std::call_once(once, []() {
        auto set_max_sh = [](const void* fn) {
            CUDA_CHECK(cudaFuncSetAttribute(
                fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
        };
        set_max_sh(reinterpret_cast<const void*>(flash_attn2_prefill_kernel<true>));
        set_max_sh(reinterpret_cast<const void*>(flash_attn2_prefill_kernel<false>));
        set_max_sh(reinterpret_cast<const void*>(flash_attn2_prefill_gqa16_kernel<true>));
        set_max_sh(reinterpret_cast<const void*>(flash_attn2_prefill_gqa16_kernel<false>));
        CUDA_CHECK(cudaFuncSetAttribute(
            reinterpret_cast<const void*>(flash_attn2_prefill_gqa16_global_cp3_kernel),
            cudaFuncAttributeMaxDynamicSharedMemorySize, 96256));
        set_max_sh(reinterpret_cast<const void*>(flash_attn2_prefill_gqa16_global_cp3_kernel));
    });
}

void flash_attn2_prefill(
    const half* q_f16,
    const kv::KvCacheView& kv,
    int layer_local_idx,
    bool is_swa,
    half* out_f16,
    const DeviceStepParams* d_params,
    int m_launch,
    int n_q_heads,
    int n_kv_heads,
    int head_dim,
    float sm_scale,
    cudaStream_t stream
) {
    if (head_dim != kHeadDim) {
        throw std::runtime_error("flash_attn2_prefill requires head_dim == 128");
    }
    if (m_launch <= 0) return;
    const float sm_scale_log2 = sm_scale * kLog2E;
    if (n_q_heads / n_kv_heads == kGqa && m_launch >= 256) {
        dim3 grid(n_kv_heads, (m_launch + kQPosGqa - 1) / kQPosGqa);
        if (is_swa) {
            flash_attn2_prefill_gqa16_kernel<true><<<grid, kThreadsGqa, 0, stream>>>(
                q_f16, kv, layer_local_idx, out_f16, d_params, n_q_heads, n_kv_heads, sm_scale_log2);
        } else {
            flash_attn2_prefill_gqa16_global_cp3_kernel<<<grid, kThreadsGqa, 96256, stream>>>(
                q_f16, kv, layer_local_idx, out_f16, d_params, n_q_heads, n_kv_heads, sm_scale_log2);
        }
    } else {
        dim3 grid(n_q_heads, (m_launch + kBr - 1) / kBr);
        if (is_swa) {
            flash_attn2_prefill_kernel<true><<<grid, kThreads, 0, stream>>>(
                q_f16, kv, layer_local_idx, out_f16, d_params, n_q_heads, n_kv_heads, sm_scale_log2);
        } else {
            flash_attn2_prefill_kernel<false><<<grid, kThreads, 0, stream>>>(
                q_f16, kv, layer_local_idx, out_f16, d_params, n_q_heads, n_kv_heads, sm_scale_log2);
        }
    }
    CUDA_CHECK(cudaPeekAtLastError());
}

}
