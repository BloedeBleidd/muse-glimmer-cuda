#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace mge::exl3 {

/**
 * @brief Configures preferred shared-memory attributes for INT8 Tensor-Core prefill kernels.
 * @param device CUDA device index.
 */
void igemm_had_init(int device = 0);

/**
 * @brief Runs pure-CUDA INT8 Tensor-Core prefill projection directly from EXL3 trellis weights.
 * @param A Read-only FP16 input matrix `[M, K]`.
 * @param trellis Quantized EXL3 mul1 trellis weight pointer.
 * @param suh Input Hadamard scaling vector `[K]`.
 * @param svh Output Hadamard scaling vector `[full_n]`.
 * @param C Output matrix `[M, full_n]` in FP32 (`out_f32 == true`) or FP16.
 * @param M Number of input rows.
 * @param K Input feature width.
 * @param full_n Output feature width.
 * @param bits Quantization bit width (3 with `half_k`, 4, 5, or 6).
 * @param half_k True for half-step bitrates (e.g., 3.5 bpw).
 * @param out_f32 True to emit FP32 outputs, false for FP16.
 * @param work_buf Scratch workspace partitioned for quantized activations, scales, and weight slices.
 * @param work_bytes Total size of `work_buf` in bytes.
 * @param max_wq_bytes Maximum byte cap for reconstructed L2-resident INT8 weight slices.
 * @param stream CUDA stream for launch.
 */
void exl3_linear_prefill_int8_launch(
    const half* A,
    const uint16_t* trellis,
    const half* suh,
    const half* svh,
    void* C,
    int M,
    int K,
    int full_n,
    int bits,
    bool half_k,
    bool out_f32,
    void* work_buf,
    size_t work_bytes,
    size_t max_wq_bytes,
    cudaStream_t stream
);

/**
 * @brief Executes a prefill INT8 Tensor Core EXL3 linear projection with fused SwiGLU input activation.
 * @param gate_f16 MLP gate input `[M, K]` in FP16.
 * @param up_f16 MLP up input `[M, K]` in FP16.
 * @param trellis Quantized EXL3 trellis weight pointer.
 * @param suh Input Hadamard scaling vector `[K]`.
 * @param svh Output Hadamard scaling vector `[full_n]`.
 * @param C Output matrix `[M, full_n]` in FP32 or FP16.
 * @param M Batch token count.
 * @param K Input feature width (multiple of 128).
 * @param full_n Output feature width (multiple of 128).
 * @param bits Quantization bit width (3 with `half_k`, 4, 5, or 6).
 * @param half_k True for half-step bitrates (e.g., 3.5 bpw).
 * @param out_f32 True for FP32 output, false for FP16.
 * @param work_buf Scratch workspace buffer holding quantized activations and reconstructed weight slice.
 * @param work_bytes Size of `work_buf` in bytes.
 * @param max_wq_bytes Upper bound on the reconstructed INT8 weight slice (e.g., L2 cache cap).
 * @param stream CUDA stream for launch.
 */
void exl3_linear_prefill_swiglu_int8_launch(
    const half* gate_f16,
    const half* up_f16,
    const uint16_t* trellis,
    const half* suh,
    const half* svh,
    void* C,
    int M,
    int K,
    int full_n,
    int bits,
    bool half_k,
    bool out_f32,
    void* work_buf,
    size_t work_bytes,
    size_t max_wq_bytes,
    cudaStream_t stream
);

}
