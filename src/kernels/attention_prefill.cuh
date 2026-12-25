#pragma once

#include "kv_cache.cuh"
#include "../common/step_params.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace mge::ops {

/**
 * @brief Configures preferred shared-memory attributes on FlashAttention-2 prefill kernels.
 * Must be called once outside CUDA Graph capture.
 */
void init_attention_prefill_attrs();

/**
 * @brief Runs tiled Tensor-Core FlashAttention-2 prefill over the hybrid SWA or global paged KV cache.
 * @param q_f16 Query tensor `[m_launch, n_q_heads * head_dim]` in FP16.
 * @param kv Hybrid KV cache device view.
 * @param layer_local_idx Layer index within SWA (`0..38`) or global (`0..12`) pools.
 * @param is_swa True for sliding-window FP16 ring layers, false for global Asym-Int4Group32 layers.
 * @param out_f16 Output attention tensor `[m_launch, n_q_heads * head_dim]` in FP16.
 * @param d_params Device step parameter block providing `m`, `pos[]`, and `sliding_window`.
 * @param m_launch Number of query rows in the prefill chunk.
 * @param n_q_heads Query head count.
 * @param n_kv_heads Key/value head count.
 * @param head_dim Per-head dimension (128).
 * @param sm_scale Attention dot-product scaling factor.
 * @param stream CUDA stream for launch.
 */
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
);

}
