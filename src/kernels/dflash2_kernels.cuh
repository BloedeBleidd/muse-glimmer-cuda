#pragma once

#include "exl3_common.cuh"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace mge::kernels {

constexpr size_t kDfKvQElems = static_cast<size_t>(kDfRing) * kDfKvDim;
constexpr size_t kDfKvBytes = 2 * kDfKvQElems + 2 * static_cast<size_t>(kDfRing) * kDfKv * 4 * sizeof(half);

/**
 * @brief Tiled per-row quantized matrix used for DFlash-2 dynamic convolution (INT4) and selector projection (INT8).
 */
struct DfQ8 {
    const void* w = nullptr;
    const float* sc = nullptr;
    int N = 0;
    int K = 0;
};

/**
 * @brief Device view of one DFlash-2 layer's Q8_0 sliding-window KV ring buffer.
 */
struct DfKvRing {
    int8_t* b = nullptr;

    __device__ __forceinline__ int8_t* q(int v, int slot, int head) const {
        return b + v * kDfKvQElems + (static_cast<size_t>(slot) * kDfKv + head) * kDfD;
    }

    __device__ __forceinline__ half* sc(int v, int slot, int head) const {
        return reinterpret_cast<half*>(b + 2 * kDfKvQElems) +
               (static_cast<size_t>(v * kDfRing + slot) * kDfKv + head) * 4;
    }
};

/**
 * @brief Per-layer K/V partial reduction and ring store descriptor for DFlash-2.
 */
struct DfKvArgs {
    const float* pk = nullptr;
    const float* pv = nullptr;
    const half* svk = nullptr;
    const half* svv = nullptr;
    const float* kn = nullptr;
    DfKvRing ring;
};

/**
 * @brief Arguments for fused DFlash-2 residual conv update, RMSNorm, and optional final `lm_head` INT8 input prep.
 */
struct DfStepArgs {
    const float* part = nullptr;
    const float* coef = nullptr;
    const float* base = nullptr;
    const half* svh = nullptr;
    int split = 1;
    float* h = nullptr;
    float* x = nullptr;
    const float* w = nullptr;
    half* xh = nullptr;
    const half* head_suh = nullptr;
    int8_t* head_xq = nullptr;
    float* head_xs = nullptr;
};

/**
 * @brief Arguments for DFlash-2 grouped convolution + multi-projection INT8 input rotation.
 */
template <int N_ROT>
struct DfConvRotArgs {
    const float* x = nullptr;
    const float* coef = nullptr;
    const float* base = nullptr;
    const half* suh[N_ROT] = {};
    int8_t* xq[N_ROT] = {};
    float* xs[N_ROT] = {};
    int split = 1;
};

/**
 * @brief Arguments for DFlash-2 context `fc` reduction, RMSNorm, and 5-layer K/V FP16 input rotation.
 */
struct DfCtxRotArgs {
    const float* part = nullptr;
    const half* svh = nullptr;
    int split = 1;
    int rows = 1;
    const float* w = nullptr;
    const half* suh[2 * kDfLayers] = {};
    half* rot = nullptr;
    const int* valid_rows = nullptr;
};

/**
 * @brief Arguments for wide-prefill DFlash-2 context `fc` reduction and 5-layer INT8 K or V input rotation.
 */
struct DfCtxRotQ8Args {
    const float* part = nullptr;
    const half* svh = nullptr;
    const float* w = nullptr;
    const half* suh[kDfLayers] = {};
    int8_t* xq[kDfLayers] = {};
    float* xs[kDfLayers] = {};
    const int* valid_rows = nullptr;
};

/**
 * @brief Five-layer K/V context injection arguments for DFlash-2.
 */
struct DfCtxKvArgs {
    DfKvArgs l[kDfLayers];
};

/**
 * @brief Executes tiled INT4 (`q4=true`, 8 warps) or INT8 (`q4=false`, 16 warps) MMA projection `y[16, N] = W[N, K] @ xh[16, K]`.
 */
void launch_df_q8_mma(const DfQ8& w, const half* xh, float* y, bool q4, cudaStream_t stream);

/**
 * @brief Embeds the raw un-normed anchor token (row 0) and mask token (rows 1..15) into DFlash-2 residual buffer.
 */
void launch_df_embed(
    const uint16_t* embd_mapped,
    const uint16_t* mask_emb,
    const int32_t* anchor,
    float* h,
    cudaStream_t stream
);

/**
 * @brief Executes fused DFlash-2 residual conv update, RMSNorm, and optional `lm_head` INT8 rotation.
 */
void launch_df_step(const DfStepArgs& args, bool has_sub, cudaStream_t stream);

/**
 * @brief Applies side-0 dynamic convolution and INT8 input rotation for 2 or 3 DFlash-2 projections.
 */
void launch_df_conv_rot2(const DfConvRotArgs<2>& args, cudaStream_t stream);
void launch_df_conv_rot3(const DfConvRotArgs<3>& args, cudaStream_t stream);

/**
 * @brief Applies SwiGLU on DFlash-2 gate/up partials and quantizes rotated output for `down_proj`.
 */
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
);

/**
 * @brief Reduces DFlash-2 block Q/K/V partials, applies RMSNorm + FP64-phase RoPE, and writes Q + Q8_0 KV ring.
 */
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
);

/**
 * @brief Reduces context `fc` partials and rotates all 5 layers' K/V inputs into FP16 MMA layout.
 */
void launch_df_ctx_rot(const DfCtxRotArgs& args, cudaStream_t stream);

/**
 * @brief Reduces wide-prefill context `fc` partials and rotates 5 layers' K or V inputs into INT8 layout.
 */
void launch_df_ctx_rot_q8(const DfCtxRotQ8Args& args, cudaStream_t stream);

/**
 * @brief Stores committed context K/V rows for all 5 DFlash-2 layers into their Q8_0 sliding-window rings.
 */
void launch_df_ctx_store(
    const DfCtxKvArgs& args,
    int split,
    int rows,
    const int32_t* d_pos,
    const int* valid_rows,
    const double* d_inv_freq,
    cudaStream_t stream
);

/**
 * @brief Executes Tensor-Core Split-K sliding-window attention on DFlash-2 Q8_0 KV rings.
 */
void launch_df_attn8(
    const float* q,
    DfKvRing ring,
    float* part_o,
    float* part_ml,
    const int32_t* d_pos,
    const int32_t* d_min_pos,
    cudaStream_t stream
);

/**
 * @brief Merges DFlash-2 Split-K attention partials and quantizes rotated output for `o_proj`.
 */
void launch_df_attn_merge_rot(
    const float* part_o,
    const float* part_ml,
    const half* o_suh,
    int8_t* xq,
    float* xs,
    int split,
    cudaStream_t stream
);

/**
 * @brief Gathers predecessor and successor rank-256 codebook rows from mapped host RAM for all `15 x 16` candidates.
 */
void launch_df_gather(
    const int32_t* cand,
    const uint16_t* pred,
    const uint16_t* succ,
    uint16_t* rows,
    cudaStream_t stream
);

/**
 * @brief Builds the 16-node best-first speculative tree (greedy or exact without-replacement sampled) on GPU.
 */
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
);

}
