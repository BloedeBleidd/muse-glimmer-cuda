#pragma once

#include "../common/step_params.hpp"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace mge::ops {

/**
 * @brief Configures preferred shared-memory attributes on elementwise/norm kernels.
 * Must be called once outside CUDA Graph capture.
 */
void init_kernel_attrs();

/**
 * @brief Applies unweighted FP32 RMSNorm to BF16 embedding rows and writes FP32 activations.
 * @param emb_bf16 Input embedding rows `[m, hidden]` in BF16.
 * @param out_f32 Output normalized rows `[m, hidden]` in FP32.
 * @param m Number of rows.
 * @param hidden Hidden dimension width.
 * @param eps Variance epsilon.
 * @param stream CUDA stream for launch.
 */
void embed_bf16_to_f32_rmsnorm(
    const __nv_bfloat16* emb_bf16,
    float* out_f32,
    int m,
    int hidden,
    float eps,
    cudaStream_t stream
);

/**
 * @brief Applies weighted FP32 RMSNorm and converts output to FP16.
 * @param x_f32 Input rows `[m, hidden]` in FP32.
 * @param w_eff_f32 Pre-adjusted scale weights (`1 + w` for inner block norms, raw `w` for final norm).
 * @param out_f16 Output normalized rows `[m, hidden]` in FP16.
 * @param m Number of rows.
 * @param hidden Hidden dimension width.
 * @param eps Variance epsilon.
 * @param stream CUDA stream for launch.
 */
void rmsnorm_f32_to_f16(
    const float* x_f32,
    const float* w_eff_f32,
    half* out_f16,
    int m,
    int hidden,
    float eps,
    cudaStream_t stream
);

/**
 * @brief Applies weighted FP32 RMSNorm, optionally writes raw FP16 output, and emits 1, 2, or 4 Hadamard-rotated FP16 inputs.
 * @param x_f32 Input rows `[m, hidden]` in FP32.
 * @param w_eff_f32 Pre-adjusted scale weights `[hidden]`.
 * @param out_f16 Optional raw FP16 output `[m, hidden]` (written if non-null).
 * @param out_had_f16 Output buffer `[num_suh, m, hidden]` receiving `had128(h * suh_i)`.
 * @param suh0 First input Hadamard scale vector `[hidden]`.
 * @param suh1 Optional second input Hadamard scale vector (`num_suh >= 2`).
 * @param suh2 Optional third input Hadamard scale vector (`num_suh == 4`).
 * @param suh3 Optional fourth input Hadamard scale vector (`num_suh == 4`).
 * @param num_suh Number of rotated outputs to emit (`1`, `2`, or `4`).
 * @param m Number of rows.
 * @param hidden Hidden dimension width (multiple of 128).
 * @param eps Variance epsilon.
 * @param stream CUDA stream for launch.
 */
void rmsnorm_f32_to_f16_had(
    const float* x_f32,
    const float* w_eff_f32,
    half* out_f16,
    half* out_had_f16,
    const half* suh0,
    const half* suh1,
    const half* suh2,
    const half* suh3,
    int num_suh,
    int m,
    int hidden,
    float eps,
    cudaStream_t stream
);

/**
 * @brief Normalizes `branch_f32` with weighted RMSNorm and accumulates it into `x_f32` in place.
 * @param x_f32 Residual stream `[m, hidden]` updated in place.
 * @param branch_f32 Branch output `[m, hidden]` in FP32.
 * @param w_eff_f32 Pre-adjusted post-norm weights `[hidden]`.
 * @param m Number of rows.
 * @param hidden Hidden dimension width.
 * @param eps Post-norm variance epsilon.
 * @param stream CUDA stream for launch.
 */
void rmsnorm_f32_resid_add(
    float* x_f32,
    const float* branch_f32,
    const float* w_eff_f32,
    int m,
    int hidden,
    float eps,
    cudaStream_t stream
);

/**
 * @brief Fuses post-norm residual addition with the subsequent pre-norm FP16 conversion.
 * @param x_f32 Residual stream `[m, hidden]` updated in place.
 * @param branch_f32 Branch output `[m, hidden]` in FP32.
 * @param w_post_f32 Pre-adjusted post-norm weights `[hidden]`.
 * @param w_next_f32 Pre-adjusted weights `[hidden]` for the next layer norm.
 * @param out_next_f16 Normalized FP16 output `[m, hidden]` for the next projection.
 * @param m Number of rows.
 * @param hidden Hidden dimension width.
 * @param eps_post Variance epsilon for `branch_f32`.
 * @param eps_next Variance epsilon for the updated `x_f32`.
 * @param stream CUDA stream for launch.
 */
void rmsnorm_f32_resid_add_and_next_rmsnorm_f16(
    float* x_f32,
    const float* branch_f32,
    const float* w_post_f32,
    const float* w_next_f32,
    half* out_next_f16,
    int m,
    int hidden,
    float eps_post,
    float eps_next,
    cudaStream_t stream
);

/**
 * @brief Fuses post-norm residual addition, next RMSNorm, optional raw FP16 write, and 1, 2, or 4 Hadamard-rotated FP16 outputs.
 * @param x_f32 Residual stream `[m, hidden]` updated in place.
 * @param branch_f32 Branch output `[m, hidden]` in FP32.
 * @param w_post_f32 Pre-adjusted post-norm weights `[hidden]`.
 * @param w_next_f32 Pre-adjusted next-norm weights `[hidden]`.
 * @param out_next_f16 Optional raw FP16 output `[m, hidden]` (written if non-null).
 * @param out_had_f16 Output buffer `[num_suh, m, hidden]` receiving `had128(h * suh_i)`.
 * @param suh0 First input Hadamard scale vector `[hidden]`.
 * @param suh1 Optional second input Hadamard scale vector (`num_suh >= 2`).
 * @param suh2 Optional third input Hadamard scale vector (`num_suh == 4`).
 * @param suh3 Optional fourth input Hadamard scale vector (`num_suh == 4`).
 * @param num_suh Number of rotated outputs to emit (`1`, `2`, or `4`).
 * @param m Number of rows.
 * @param hidden Hidden dimension width (multiple of 128).
 * @param eps_post Variance epsilon for `branch_f32`.
 * @param eps_next Variance epsilon for the updated `x_f32`.
 * @param stream CUDA stream for launch.
 */
void rmsnorm_f32_resid_add_and_next_rmsnorm_had_f16(
    float* x_f32,
    const float* branch_f32,
    const float* w_post_f32,
    const float* w_next_f32,
    half* out_next_f16,
    half* out_had_f16,
    const half* suh0,
    const half* suh1,
    const half* suh2,
    const half* suh3,
    int num_suh,
    int m,
    int hidden,
    float eps_post,
    float eps_next,
    cudaStream_t stream
);

/**
 * @brief Computes `out = attn_out * sigmoid(gate)` in FP32 and stores FP16 results.
 * @param attn_out_f16 Attention output tensor.
 * @param gate_f16 Gating tensor matching `attn_out_f16` element count.
 * @param out_f16 Output tensor (`count` elements).
 * @param count Total number of elements.
 * @param stream CUDA stream for launch.
 */
void mul_sigmoid_f16(
    const half* attn_out_f16,
    const half* gate_f16,
    half* out_f16,
    int count,
    cudaStream_t stream
);

/**
 * @brief Computes `out = silu(gate) * up` in FP32 and stores FP16 results.
 * @param gate_f16 MLP gate tensor.
 * @param up_f16 MLP up-projection tensor.
 * @param out_f16 Output tensor (`count` elements; may alias `gate_f16`).
 * @param count Total number of elements.
 * @param stream CUDA stream for launch.
 */
void swiglu_f16(
    const half* gate_f16,
    const half* up_f16,
    half* out_f16,
    int count,
    cudaStream_t stream
);

/**
 * @brief Computes `out_had = had128(silu(gate) * up * suh)` per 128-element block for pre-rotated EXL3 down-proj.
 * @param gate_f16 MLP gate tensor `[m, width]`.
 * @param up_f16 MLP up-projection tensor `[m, width]`.
 * @param suh_f16 Input Hadamard scale vector `[width]`.
 * @param out_had_f16 Output rotated FP16 tensor `[m, width]`.
 * @param m Number of rows.
 * @param width Row width (multiple of 128).
 * @param stream CUDA stream for launch.
 */
void swiglu_had_f16(
    const half* gate_f16,
    const half* up_f16,
    const half* suh_f16,
    half* out_had_f16,
    int m,
    int width,
    cudaStream_t stream
);

/**
 * @brief Fuses output Hadamard+svh for unrotated MLP gate/up, SwiGLU, down suh scaling, and input Hadamard128.
 * @param gate_raw_f16 Unrotated MLP gate tensor `[m, width]`.
 * @param up_raw_f16 Unrotated MLP up tensor `[m, width]`.
 * @param svh_gate_f16 Gate output Hadamard scale vector `[width]`.
 * @param svh_up_f16 Up output Hadamard scale vector `[width]`.
 * @param suh_down_f16 Down-projection input Hadamard scale vector `[width]`.
 * @param out_had_f16 Output rotated FP16 tensor `[m, width]`.
 * @param m Number of rows.
 * @param width Row width (multiple of 128).
 * @param stream CUDA stream for launch.
 */
void swiglu_guad_had_f16(
    const half* gate_raw_f16,
    const half* up_raw_f16,
    const half* svh_gate_f16,
    const half* svh_up_f16,
    const half* suh_down_f16,
    half* out_had_f16,
    int m,
    int width,
    cudaStream_t stream
);

constexpr int kMaxTopK = 64;

/**
 * @brief Applies logit multiplier and tanh softcapping, then selects descending top-K entries per row.
 * @param logits_f32 Device buffer `[m_rows, row_stride]`; modified in place only when `write_back_logits` is true.
 * @param m_rows Number of rows to process.
 * @param row_stride Padded row width in elements.
 * @param vocab_size Active vocabulary length scanned per row (`<= row_stride`).
 * @param output_multiplier Pre-softcap linear scale factor.
 * @param softcap Softcap bound applied via `softcap * tanh(x / softcap)`.
 * @param topk_k Number of top entries to emit per row (`1..kMaxTopK`).
 * @param write_back_logits If true, writes softcapped logits back to `logits_f32`.
 * @param d_topk_ids Device output `[m_rows, topk_k]` receiving token IDs.
 * @param d_topk_vals Device output `[m_rows, topk_k]` receiving softcapped logits.
 * @param stream CUDA stream for launch.
 * @param scratch_buf Optional device workspace enabling split-vocabulary multi-CTA reduction when `!write_back_logits`.
 * @param scratch_bytes Byte size of `scratch_buf`.
 */
void logits_softcap_topk(
    float* logits_f32,
    int m_rows,
    int row_stride,
    int vocab_size,
    float output_multiplier,
    float softcap,
    int topk_k,
    bool write_back_logits,
    int32_t* d_topk_ids,
    float* d_topk_vals,
    cudaStream_t stream,
    void* scratch_buf = nullptr,
    size_t scratch_bytes = 0
);

}
