#pragma once

#include "kv_cache.cuh"
#include "../common/step_params.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace mge::ops {

constexpr int kMaxSplits = 128;
constexpr int kDefaultSplitsSwa = 16;
constexpr int kDefaultSplitsGlobal = 35;

/**
 * @brief Configures preferred shared-memory attributes on Split-K decode attention kernels.
 * Must be called once outside CUDA Graph capture.
 */
void init_attention_decode_attrs();

/**
 * @brief Runs GQA 16:1 Split-K FlashDecoding over the hybrid KV cache and optional in-flight speculative rows.
 * @param q_f16 Query tensor `[m_launch, n_q_heads * head_dim]` in FP16.
 * @param kv Hybrid KV cache device view.
 * @param layer_local_idx Layer index within SWA (`0..38`) or global (`0..12`) pools.
 * @param is_swa True for SWA FP16 ring layers, false for global Asym-Int4Group32 layers.
 * @param out_f16 Output tensor `[m_launch, n_q_heads * head_dim]` in FP16.
 * @param partial_o Scratch partial output accumulator `[kMaxSpecRows, n_q_heads, kMaxSplits, 128]` in FP32.
 * @param partial_ml Scratch partial `(max, sum_exp)` buffer `[kMaxSpecRows, n_q_heads, kMaxSplits]` of `float2`.
 * @param d_params Device step parameter block supplying positions, `batch_mask[]`, and `sliding_window`.
 * @param m_launch Number of query rows in the decode or speculative batch.
 * @param n_q_heads Query head count.
 * @param n_kv_heads Key/value head count.
 * @param head_dim Per-head dimension (128).
 * @param sm_scale Attention dot-product scaling factor.
 * @param num_splits Number of Split-K partitions (`<= kMaxSplits`).
 * @param stream CUDA stream for launch.
 * @param gate_f16 Optional attention gate tensor; if non-null, fuses `sigmoid(gate) * attn_out` in reduction.
 * @param o_proj_suh Optional `o_proj` input Hadamard scale vector `[n_q_heads * head_dim]`.
 * @param a_had_f16 Optional rotated output buffer receiving `had128(out_f16 * o_proj_suh)` when both pointers are non-null.
 * @param q_row_off Starting row offset within `q_f16`, `gate_f16`, `out_f16`, and `d_params->pos[]` for sliced calls.
 */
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
    const half* gate_f16 = nullptr,
    const half* o_proj_suh = nullptr,
    half* a_had_f16 = nullptr,
    int q_row_off = 0
);

}
