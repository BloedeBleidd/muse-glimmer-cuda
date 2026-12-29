#pragma once

#include "exl3_common.cuh"
#include "kv_cache.cuh"

namespace mge::kernels {

/**
 * @brief Arguments for fused residual update, optional DFlash-2 tap store, pre-norm, and multi-suh input rotation.
 */
struct ResidualStepArgs {
    const float* part = nullptr;
    const half* svh = nullptr;
    const float* post_w = nullptr;
    int split = 1;
    int rows = 1;
    float* h = nullptr;
    float* taps = nullptr;
    int tap_slot = 0;
    const float* pre_w = nullptr;
    const half* suh[4] = {};
    half* rot[4] = {};
    int8_t* xq[4] = {};
    float* xs[4] = {};
    const int* valid_rows = nullptr;
};

/**
 * @brief Arguments for fused Q/K/V split-K reduction, QK-norm, hoisted RoPE (SWA), and KV cache write.
 */
struct QkvPrepArgs {
    const float* pq = nullptr;
    const float* pk = nullptr;
    const float* pv = nullptr;
    const half* svq = nullptr;
    const half* svk = nullptr;
    const half* svv = nullptr;
    int split = 1;
    int rows = 1;
    float* q_out = nullptr;
    half* swa_k = nullptr;
    half* swa_v = nullptr;
    int ring = kv::kSwaRing;
    kv::FullKvLayerView full;
    const SpecTree* tree = nullptr;
    const int32_t* d_pos = nullptr;
    const int* valid_rows = nullptr;
    const float2* d_rope_cs = nullptr;
};

/**
 * @brief Looks up BF16 text or image embeddings from CUDA-mapped host RAM and applies weightless RMSNorm.
 */
void launch_embed_norm(
    const uint16_t* embd_mapped,
    const int32_t* tok_ids,
    float* h_out,
    int m_rows,
    const int* valid_rows,
    const uint16_t* const* d_img_ptr,
    cudaStream_t stream
);

/**
 * @brief Precomputes exact FP64 NEOX RoPE `(sin, cos)` pairs once per forward batch for all 39 SWA layers.
 */
void launch_precompute_rope_cs(
    const double* d_inv_freq,
    float2* d_rope_cs,
    const int32_t* d_pos,
    const SpecTree* tree,
    const int* valid_rows,
    int m_rows,
    cudaStream_t stream
);

/**
 * @brief Executes fused residual add, optional tap store, pre-norm, and multi-projection input rotation.
 */
void launch_residual_step(
    const ResidualStepArgs& args,
    int n_rot,
    bool has_sub,
    bool q8,
    cudaStream_t stream
);

/**
 * @brief Reduces Q/K/V split-K partials, applies QK-norm and hoisted RoPE/NoPE, and stores K/V into cache.
 */
void launch_qkv_prep(const QkvPrepArgs& args, bool is_full, cudaStream_t stream);

/**
 * @brief Merges Split-K attention partials, applies sigmoid gate, and rotates output for `o_proj` (FP16 decode).
 */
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
);

/**
 * @brief Merges Split-K attention partials, applies sigmoid gate, and quantizes rotated output for `o_proj` (INT8 prefill).
 */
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
);

/**
 * @brief Reduces gate/up split-K partials, applies SwiGLU, and rotates output for `mlp_down` (FP16 decode).
 */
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
);

/**
 * @brief Applies SwiGLU on FP16 gate/up partials and quantizes rotated output for `mlp_down` (INT8 prefill).
 */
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
);

/**
 * @brief Rotates and quantizes raw residual stream rows to INT8 for wide-prefill DFlash-2 tap accumulation.
 */
void launch_tap_rot_q8(
    const float* h,
    const half* suh,
    int8_t* xq,
    float* xs,
    const int* valid_rows,
    cudaStream_t stream
);

/**
 * @brief Rotates `x[row_map[m]]` by `suh` into FP16 MMA layout for DFlash-2 context `fc` projection.
 */
void launch_exl3_rot_in_f16(
    const float* x,
    const half* suh,
    half* x_rot_h,
    int K_dim,
    int m_rows,
    const int* valid_rows,
    const int* row_map,
    cudaStream_t stream
);

/**
 * @brief Computes greedy argmax token IDs per row across `[0, kVocab)`.
 */
void launch_argmax_rows(
    const float* logits,
    int stride_n,
    int rows,
    float* blk_v,
    int32_t* blk_i,
    int32_t* out_id,
    cudaStream_t stream
);

/**
 * @brief Extracts exact top-`kCandMax` logits plus exact tail probability mass per row via GPU histogram.
 */
void launch_cand_extract(
    const float* logits,
    int stride_n,
    int rows,
    float inv_temp,
    int* hist,
    SamplingCand* out_cand,
    cudaStream_t stream
);

/**
 * @brief Applies repetition, presence, and frequency penalties along each node's ancestor path in place.
 */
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
);

/**
 * @brief Increments per-token occurrence counts in device penalty history table for accepted tokens.
 */
void launch_commit_history(int* counts, const int32_t* toks, const SpecPath& path, cudaStream_t stream);

/**
 * @brief Updates device position counters and accepted tap row map without host-to-device memcpy.
 */
void launch_commit_round(
    int32_t* d_pos, int pos,
    int32_t* d_df_pos, int df_pos,
    int* d_df_valid, int* d_row_map,
    const SpecPath& path,
    cudaStream_t stream
);

/**
 * @brief Initializes device anchor token, position, and control parameters for the next DFlash-2 draft.
 */
void launch_begin_draft(
    int32_t* d_df_toks, int32_t tok0,
    int32_t* d_df_pos, int df_pos,
    DraftControl* d_ctl, const DraftControl& ctl,
    cudaStream_t stream
);

/**
 * @brief Advances `*d_pos` by `*d_delta` (or constant `delta`) inside a CUDA Graph.
 */
void launch_add_pos(int32_t* d_pos, const int* d_delta, int const_delta, cudaStream_t stream);

}
