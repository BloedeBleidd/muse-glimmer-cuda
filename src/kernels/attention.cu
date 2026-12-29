#include "attention.cuh"
#include <type_traits>

namespace mge::kernels {

namespace {

constexpr int kTcPad = 66;

template <bool FULL, bool TREE>
__global__ __launch_bounds__(256, 2)
void attn_tc_kernel(AttnTcArgs a) {
    constexpr bool Q8 = FULL;
    const int kh = blockIdx.x & 1;
    const int row0 = (blockIdx.x >> 1) * 8;
    const int split = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int grp = lane >> 2;
    const int t4 = lane & 3;
    const int rows = a.valid_rows ? min(a.rows, *a.valid_rows) : a.rows;
    const int row = row0 + warp;
    const int base = *a.d_pos;
    if (row0 >= rows) return;

    int qp = -1;
    int last = -1;
    uint32_t leads = 0u;
    int my_lead = -1;
    if constexpr (TREE) {
        const SpecTree& t = *a.tree;
        qp = (row < rows) ? (base + t.depth[row]) : -1;
        #pragma unroll 1
        for (int r = row0; r < min(row0 + 8, rows); ++r) {
            const int d = t.depth[r];
            int lead = r;
            #pragma unroll 1
            for (int o = row0; o < min(row0 + 8, rows); ++o) {
                if (t.depth[o] > t.depth[lead] && t.anc[o][d] == r) lead = o;
            }
            leads |= 1u << (lead - row0);
            if (r == row) my_lead = lead;
            last = max(last, base + d);
        }
    } else {
        qp = base + row;
        last = base + min(row0 + 8, rows) - 1;
    }
    if (last < 0) return;

    const bool active = (row < rows && qp >= 0);
    const int first = FULL ? 0 : max(0, base + (TREE ? 0 : row0) - (kWindow - 1));
    constexpr float kScaleLog2 = 0.08838834764831845f * 1.4426950408889634f;
    constexpr float kLn2 = 0.6931471805599453f;
    constexpr float kExpShift = 10.0f;
    auto fast_exp2 = [](float x) -> float {
        float r;
        asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
        return r;
    };

    __shared__ __align__(8) uint32_t sk[2][16 * kTcPad];
    __shared__ __align__(8) uint32_t sv[2][16 * kTcPad];
    __shared__ __align__(16) float ssc[2][FULL ? 16 : 1][8];
    __shared__ float s_qs[Q8 ? 8 : 1][Q8 ? 8 : 1][4][2];
    __shared__ uint32_t s_leads;
    __shared__ int s_lead[8];
    if constexpr (TREE) {
        if (threadIdx.x == 0) s_leads = leads;
        if (lane == 0 && warp < 8) s_lead[warp] = my_lead;
        __syncthreads();
    }

    uint32_t q[8][Q8 ? 2 : 4];
    if (active) {
        if constexpr (Q8) {
            const float* qb = a.q + static_cast<size_t>(row) * kQDim + (kh * 16 + grp) * kHeadDim + t4 * 4;
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                #pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const float4 x = *reinterpret_cast<const float4*>(qb + g * 32 + r * 8 * kHeadDim);
                    const float4 y = *reinterpret_cast<const float4*>(qb + g * 32 + 16 + r * 8 * kHeadDim);
                    const float u[4] = {x.x, x.y, x.z, x.w};
                    const float w[4] = {y.x, y.y, y.z, y.w};
                    float mx = fmaxf(amax4(u), amax4(w));
                    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
                    mx = fmaxf(fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2)), 1e-12f);
                    if (t4 == 0) s_qs[warp][grp][g][r] = mx * (kScaleLog2 / 127.0f);
                    const float iq = 127.0f / mx;
                    uint32_t pu = 0u;
                    uint32_t pw = 0u;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        pu |= static_cast<uint32_t>(__float2int_rn(u[i] * iq) & 255) << (i * 8);
                        pw |= static_cast<uint32_t>(__float2int_rn(w[i] * iq) & 255) << (i * 8);
                    }
                    q[g * 2][r] = pu;
                    q[g * 2 + 1][r] = pw;
                }
            }
        } else {
            const float* qa = a.q + static_cast<size_t>(row) * kQDim + (kh * 16 + grp) * kHeadDim + t4 * 2;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 v = *reinterpret_cast<const float2*>(
                        qa + k * 16 + (i >> 1) * 8 + (i & 1) * 8 * kHeadDim);
                    q[k][i] = pack_h2(v.x * kScaleLog2, v.y * kScaleLog2);
                }
            }
        }
    }

    float o[16][4] = {};
    float mx0 = -1e30f;
    float mx1 = -1e30f;
    float l0 = 0.0f;
    float l1 = 0.0f;

    const int word = lane & 15;
    const int ki = warp * 2 + (lane >> 4);
    struct Raw { uint4 k, v; };
    struct RawF { uint32_t kx, ky, vx, vy; };
    using RawT = std::conditional_t<FULL, RawF, Raw>;

    auto load = [&](int tile, int lead) -> RawT {
        int p = tile * 16 + ki;
        if constexpr (TREE) {
            if (lead >= 0 && p >= base) {
                p = base + (p - base <= a.tree->depth[lead] ? a.tree->anc[lead][p - base] : 0);
            }
        }
        if constexpr (FULL) {
            RawF r;
            const size_t at = static_cast<size_t>(p) * kKvHeads + kh;
            const kv::FullKvLayerView::Side& kv = a.full.at(p);
            r.kx = ldg_ef_u32(kv.kq + at * 16 + word);
            r.vx = ldg_ef_u32(kv.vq + at * 16 + word);
            r.ky = __ldg(reinterpret_cast<const uint16_t*>(kv.ks) + at * 4 + (word >> 2));
            r.vy = __ldg(reinterpret_cast<const uint16_t*>(kv.vs) + at * 4 + (word >> 2));
            return r;
        } else {
            Raw r;
            const size_t at = (static_cast<size_t>(p % kv::kSwaRing) * kKvHeads + kh) * kHeadDim + word * 8;
            r.k = __ldg(reinterpret_cast<const uint4*>(a.swa_k + at));
            r.v = __ldg(reinterpret_cast<const uint4*>(a.swa_v + at));
            return r;
        }
    };

    auto unpack = [&](uint32_t x, uint32_t y, uint32_t z, uint32_t w, uint32_t (&h)[4]) {
        if constexpr (FULL) {
            const uint16_t sb = static_cast<uint16_t>(y);
            const float sc = __half2float(*reinterpret_cast<const half*>(&sb));
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                h[j] = pack_h2(
                    static_cast<float>(static_cast<int>((x >> (j * 8)) & 15u) - 8) * sc,
                    static_cast<float>(static_cast<int>((x >> (j * 8 + 4)) & 15u) - 8) * sc);
            }
        } else {
            h[0] = x;
            h[1] = y;
            h[2] = z;
            h[3] = w;
        }
    };

    auto park = [&](int buf, const RawT& r) {
        uint32_t h[4];
        if constexpr (FULL) {
            if ((word & 3) == 0) {
                const uint16_t ks = static_cast<uint16_t>(r.ky);
                const uint16_t vs = static_cast<uint16_t>(r.vy);
                ssc[buf][ki][word >> 2] = __half2float(*reinterpret_cast<const half*>(&ks));
                ssc[buf][ki][(word >> 2) + 4] = __half2float(*reinterpret_cast<const half*>(&vs));
            }
        }
        if constexpr (Q8) {
            uint32_t* pk = sk[buf] + ((ki >> 3) * 4 + (word >> 2)) * kTcPad +
                           (ki & 7) * 8 + (word & 1) * 4 + ((word >> 1) & 1);
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const uint32_t n = r.kx >> (j * 16);
                const uint32_t b = (n & 0xfu) | ((n & 0xf0u) << 4) | ((n & 0xf00u) << 8) | ((n & 0xf000u) << 12);
                pk[j * 2] = ((b | 0x80808080u) - 0x08080808u) ^ 0x80808080u;
            }
        } else {
            unpack(r.k.x, r.k.y, r.k.z, r.k.w, h);
            uint32_t* pk = sk[buf] + ((ki >> 3) * 8 + (word >> 1)) * kTcPad + (ki & 7) * 8 + (word & 1);
            #pragma unroll
            for (int j = 0; j < 4; ++j) pk[j * 2] = h[j];
        }
        if constexpr (FULL) unpack(r.vx, r.vy, 0u, 0u, h);
        else unpack(r.v.x, r.v.y, r.v.z, r.v.w, h);
        const bool odd = lane >= 16;
        uint32_t* pv = sv[buf] + word * kTcPad + (odd ? 32 : 0) + (warp & 3) * 2 + (warp >> 2);
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const uint32_t other = __shfl_xor_sync(0xffffffffu, odd ? h[j] : h[j + 2], 16);
            const uint32_t own = odd ? h[j + 2] : h[j];
            const uint32_t e = odd ? other : own;
            const uint32_t d = odd ? own : other;
            pv[j * 16] = __byte_perm(e, d, 0x5410);
            pv[j * 16 + 8] = __byte_perm(e, d, 0x7632);
        }
    };

    auto consume = [&](int buf, int tile, bool check_mask) {
        float s[2][4] = {};
        const uint32_t* pk = sk[buf] + lane * 2;
        if constexpr (Q8) {
            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                const float4 c0 = *reinterpret_cast<const float4*>(ssc[buf][n * 8 + t4 * 2]);
                const float4 c1 = *reinterpret_cast<const float4*>(ssc[buf][n * 8 + t4 * 2 + 1]);
                const float ks0[4] = {c0.x, c0.y, c0.z, c0.w};
                const float ks1[4] = {c1.x, c1.y, c1.z, c1.w};
                #pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const uint2 b = *reinterpret_cast<const uint2*>(pk + (n * 4 + g) * kTcPad);
                    int d[4] = {};
                    mma_m16n8k32_s8(d, q[g * 2][0], q[g * 2][1], q[g * 2 + 1][0], q[g * 2 + 1][1], b.x, b.y);
                    const float qs0 = s_qs[warp][grp][g][0];
                    const float qs1 = s_qs[warp][grp][g][1];
                    s[n][0] += static_cast<float>(d[0]) * qs0 * ks0[g];
                    s[n][1] += static_cast<float>(d[1]) * qs0 * ks1[g];
                    s[n][2] += static_cast<float>(d[2]) * qs1 * ks0[g];
                    s[n][3] += static_cast<float>(d[3]) * qs1 * ks1[g];
                }
            }
        } else {
            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                float d[4] = {};
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const uint2 b = *reinterpret_cast<const uint2*>(pk + (n * 8 + k) * kTcPad);
                    mma_m16n8k16_f16(d[0], d[1], d[2], d[3], q[k][0], q[k][1], q[k][2], q[k][3], b.x, b.y);
                }
                s[n][0] = d[0];
                s[n][1] = d[1];
                s[n][2] = d[2];
                s[n][3] = d[3];
            }
        }
        if (check_mask) {
            const int p0 = tile * 16;
            if (p0 + 15 > qp || (!FULL && p0 <= qp - kWindow)) {
                #pragma unroll
                for (int n = 0; n < 2; ++n) {
                    #pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const int p = p0 + n * 8 + t4 * 2 + i;
                        if (p > qp || (!FULL && p <= qp - kWindow)) {
                            s[n][i] = -3e30f;
                            s[n][i + 2] = -3e30f;
                        }
                    }
                }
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
            const float f0 = m0 > mx0 ? fast_exp2(mx0 - m0) : 1.0f;
            const float f1 = m1 > mx1 ? fast_exp2(mx1 - m1) : 1.0f;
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
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            s[n][0] = fast_exp2(s[n][0] - mx0 + kExpShift);
            s[n][1] = fast_exp2(s[n][1] - mx0 + kExpShift);
            s[n][2] = fast_exp2(s[n][2] - mx1 + kExpShift);
            s[n][3] = fast_exp2(s[n][3] - mx1 + kExpShift);
            l0 += s[n][0] + s[n][1];
            l1 += s[n][2] + s[n][3];
        }
        const uint32_t* pv = sv[buf] + lane * 2;
        uint32_t pa[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int n = i >> 1;
            const int r = (i & 1) * 2;
            pa[i] = pack_h2(s[n][r], s[n][r + 1]);
        }
        #pragma unroll
        for (int n = 0; n < 16; ++n) {
            const uint2 b = *reinterpret_cast<const uint2*>(pv + n * kTcPad);
            mma_m16n8k16_f16(o[n][0], o[n][1], o[n][2], o[n][3], pa[0], pa[1], pa[2], pa[3], b.x, b.y);
        }
    };

    const int tile_end = last >> 4;
    int t0 = first >> 4;
    t0 += (split - t0 % a.splits + a.splits) % a.splits;
    int buf = 0;

    const int full_start = FULL ? 0 : ((max(0, last - (kWindow - 1)) + 15) >> 4);
    const int comm_end = (base >> 4) - 1;
    int tile = t0;
    if constexpr (!FULL) {
        while (tile < full_start && tile <= comm_end) {
            RawT r = load(tile, -1);
            park(buf, r);
            __syncthreads();
            if (active) consume(buf, tile, true);
            buf ^= 1;
            tile += a.splits;
        }
    }
    if (tile <= comm_end) {
        RawT cur = load(tile, -1);
        park(buf, cur);
        for (; tile <= comm_end; tile += a.splits, buf ^= 1) {
            const bool more = (tile + a.splits <= comm_end);
            RawT nxt;
            if (more) nxt = load(tile + a.splits, -1);
            __syncthreads();
            if (active) consume(buf, tile, false);
            if (more) park(buf ^ 1, nxt);
        }
    }
    for (; tile <= tile_end; tile += a.splits) {
        if constexpr (TREE) {
            for (uint32_t rest = s_leads; rest; rest &= (rest - 1u)) {
                const int lead = row0 + __ffs(rest) - 1;
                RawT r = load(tile, lead);
                park(buf, r);
                __syncthreads();
                if (active && lead == s_lead[warp]) consume(buf, tile, true);
                buf ^= 1;
            }
        } else {
            RawT r = load(tile, -1);
            park(buf, r);
            __syncthreads();
            if (active) consume(buf, tile, true);
            buf ^= 1;
        }
    }

    if (!active) return;
    #pragma unroll
    for (int x = 1; x <= 2; x <<= 1) {
        l0 += __shfl_xor_sync(0xffffffffu, l0, x);
        l1 += __shfl_xor_sync(0xffffffffu, l1, x);
    }
    const size_t at0 = (static_cast<size_t>(row) * kHeads + kh * 16 + grp) * a.splits + split;
    const size_t at1 = at0 + static_cast<size_t>(8) * a.splits;
    float2* p0 = reinterpret_cast<float2*>(a.part_o + at0 * kHeadDim) + t4;
    float2* p1 = reinterpret_cast<float2*>(a.part_o + at1 * kHeadDim) + t4;
    #pragma unroll
    for (int n = 0; n < 16; ++n) {
        p0[n * 4] = make_float2(o[n][0], o[n][1]);
        p1[n * 4] = make_float2(o[n][2], o[n][3]);
    }
    if (t4 == 0) {
        *reinterpret_cast<float2*>(a.part_ml + at0 * 2) = make_float2(mx0 * kLn2, l0);
        *reinterpret_cast<float2*>(a.part_ml + at1 * 2) = make_float2(mx1 * kLn2, l1);
    }
}

}

void launch_attn_tc(
    const AttnTcArgs& args,
    bool is_full,
    bool is_wide,
    cudaStream_t stream
) {
    const dim3 grid(((args.rows + 7) / 8) * kKvHeads, args.splits);
    if (!is_full) {
        if (is_wide) attn_tc_kernel<false, false><<<grid, 256, 0, stream>>>(args);
        else attn_tc_kernel<false, true><<<grid, 256, 0, stream>>>(args);
    } else {
        if (is_wide) attn_tc_kernel<true, false><<<grid, 256, 0, stream>>>(args);
        else attn_tc_kernel<true, true><<<grid, 256, 0, stream>>>(args);
    }
}

}
