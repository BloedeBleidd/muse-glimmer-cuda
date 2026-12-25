#include "attention_prefill.cuh"
#include "../common/cuda_utils.hpp"

#include <cfloat>
#include <cstdint>
#include <stdexcept>

namespace mge::ops {

namespace {

constexpr int kBr = 64;
constexpr int kBc = 64;
constexpr int kHeadDim = 128;
constexpr int kThreads = 128;
constexpr int kU4PerRow = kHeadDim / 8;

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
    float sm_scale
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
                    const half2 k_par = kv.global_k_params[poff];
                    const half2 v_par = kv.global_v_params[poff];
                    kv_k = kv::asym_int4_dequant_u32_to_half8(kv.global_k_codes[coff], __half2half2(k_par.x), __half2half2(k_par.y));
                    kv_v = kv::asym_int4_dequant_u32_to_half8(kv.global_v_codes[coff], __half2half2(v_par.x), __half2half2(v_par.y));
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
                s_acc[n][0] *= sm_scale;
                s_acc[n][1] *= sm_scale;
                s_acc[n][2] *= sm_scale;
                s_acc[n][3] *= sm_scale;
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

                s_acc[n][0] = va0 ? (s_acc[n][0] * sm_scale) : -FLT_MAX;
                s_acc[n][1] = vb0 ? (s_acc[n][1] * sm_scale) : -FLT_MAX;
                s_acc[n][2] = va1 ? (s_acc[n][2] * sm_scale) : -FLT_MAX;
                s_acc[n][3] = vb1 ? (s_acc[n][3] * sm_scale) : -FLT_MAX;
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
        const float alpha0 = (m0 == -FLT_MAX) ? 0.0f : expf(m0 - m_new0);
        const float alpha1 = (m1 == -FLT_MAX) ? 0.0f : expf(m1 - m_new1);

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
            const float p00 = (s_acc[n0][0] == -FLT_MAX) ? 0.0f : expf(s_acc[n0][0] - m_new0);
            const float p01 = (s_acc[n0][1] == -FLT_MAX) ? 0.0f : expf(s_acc[n0][1] - m_new0);
            const float p02 = (s_acc[n0][2] == -FLT_MAX) ? 0.0f : expf(s_acc[n0][2] - m_new1);
            const float p03 = (s_acc[n0][3] == -FLT_MAX) ? 0.0f : expf(s_acc[n0][3] - m_new1);
            const float p10 = (s_acc[n1][0] == -FLT_MAX) ? 0.0f : expf(s_acc[n1][0] - m_new0);
            const float p11 = (s_acc[n1][1] == -FLT_MAX) ? 0.0f : expf(s_acc[n1][1] - m_new0);
            const float p12 = (s_acc[n1][2] == -FLT_MAX) ? 0.0f : expf(s_acc[n1][2] - m_new1);
            const float p13 = (s_acc[n1][3] == -FLT_MAX) ? 0.0f : expf(s_acc[n1][3] - m_new1);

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
    dim3 grid(n_q_heads, (m_launch + kBr - 1) / kBr);
    if (is_swa) {
        flash_attn2_prefill_kernel<true><<<grid, kThreads, 0, stream>>>(
            q_f16, kv, layer_local_idx, out_f16, d_params, n_q_heads, n_kv_heads, sm_scale);
    } else {
        flash_attn2_prefill_kernel<false><<<grid, kThreads, 0, stream>>>(
            q_f16, kv, layer_local_idx, out_f16, d_params, n_q_heads, n_kv_heads, sm_scale);
    }
    CUDA_CHECK(cudaPeekAtLastError());
}

}
