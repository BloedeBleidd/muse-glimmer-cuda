#pragma once

#include "exl3_common.cuh"

namespace mge::kernels {

/**
 * @brief Launches a batched lock-free split-K EXL3 GEMM for decode/verify (`M in {1, 2, 4, 8, 16}`).
 * @param stream CUDA stream.
 * @param batch Batch descriptor containing up to 4 matrices.
 * @param m_rows Compile-time dispatched row count (`1`, `2`, `4`, `8`, or `16`).
 * @param q8 True for INT8 activation `m16n8k32` path (DFlash-2); false for FP16 target path.
 */
void launch_exl3_batch4(cudaStream_t stream, const Exl3Batch<4>& batch, int m_rows, bool q8 = false);

/**
 * @brief Launches a 10-matrix batched lock-free split-K EXL3 GEMM (DFlash-2 5-layer K/V context injection).
 * @param stream CUDA stream.
 * @param batch Batch descriptor containing up to 10 matrices.
 * @param m_rows Row count (`4`, `8`, or `16`).
 */
void launch_exl3_batch10(cudaStream_t stream, const Exl3Batch<10>& batch, int m_rows);

/**
 * @brief Launches target `lm_head` EXL3 GEMM with fused output Hadamard-128, `svh` scaling, and `tanh` softcap.
 * @param stream CUDA stream.
 * @param w EXL3 linear weight descriptor.
 * @param x_rot Pre-rotated FP16 input activations (`store_xrot` layout).
 * @param y_out Output softcapped FP32 logits `[m_rows, N_dim]`.
 * @param K_dim Input feature dimension.
 * @param N_dim Padded output vocabulary dimension.
 * @param m_rows Row count (`1`, `2`, `8`, or `16`).
 */
void launch_exl3_mma_fused(
    cudaStream_t stream,
    const Exl3LinearView& w,
    const void* x_rot,
    float* y_out,
    int K_dim,
    int N_dim,
    int m_rows
);

/**
 * @brief Launches 1-pass fused direct-to-INT8 Tensor-Core EXL3 wide prefill GEMM (up to 4 matrices).
 * @param stream CUDA stream.
 * @param batch Wide batch descriptor (`kWideM = 256`, `kWideTok = 128`).
 */
void launch_exl3_wide_batch4(cudaStream_t stream, const WideBatch<4>& batch);

/**
 * @brief Launches 1-pass fused direct-to-INT8 Tensor-Core EXL3 wide prefill GEMM for 1 matrix (e.g., DFlash-2 tap).
 * @param stream CUDA stream.
 * @param batch Single-matrix wide batch descriptor.
 */
void launch_exl3_wide_batch1(cudaStream_t stream, const WideBatch<1>& batch);

/**
 * @brief Launches 1-pass fused direct-to-INT8 Tensor-Core EXL3 wide prefill GEMM for 5 matrices (DFlash-2 K or V).
 * @param stream CUDA stream.
 * @param batch Five-matrix wide batch descriptor.
 */
void launch_exl3_wide_batch5(cudaStream_t stream, const WideBatch<5>& batch);

}
