#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace mge::exl3 {

/**
 * @brief Returns byte size required for the EXL3 cooperative lock and slot buffer.
 */
size_t exl3_locks_bytes();

/**
 * @brief Registers dynamic shared-memory attributes and caches occupancy for EXL3 kernels.
 * @param device CUDA device index.
 */
void exl3_init(int device = 0);

/**
 * @brief Launches an EXL3 mul1 cooperative GEMM with fused input/output Hadamard transforms.
 * @param A Read-only FP16 input matrix `[m, k]`.
 * @param B Quantized EXL3 trellis weight pointer.
 * @param C Output matrix `[m, n]` in FP32 (`c_fp32 == true`) or FP16.
 * @param m Number of input rows.
 * @param k Input feature width.
 * @param n Output feature width.
 * @param bits Quantization bit width (3 with `half_k`, 4, 5, or 6).
 * @param half_k True for half-step bitrates (e.g., 3.5 bpw).
 * @param c_fp32 True if `C` holds FP32 outputs, false for FP16.
 * @param suh Input Hadamard scaling vector `[k]`.
 * @param A_had Scratch buffer receiving rotated inputs.
 * @param svh Output Hadamard scaling vector `[n]`.
 * @param locks Device lock/slot buffer sized by `exl3_locks_bytes()`.
 * @param stream CUDA stream for launch.
 * @param pre_rotated If true and supported (`c_fp32`, `m <= 16`, shapes `1..4`), assumes `A` is already Hadamard-rotated with `suh` and skips the prologue and initial grid sync.
 * @return Selected shape table index (1..4, 5, or 8).
 */
int exl3_gemm_launch(
    const half* A,
    const uint16_t* B,
    void* C,
    int m,
    int k,
    int n,
    int bits,
    bool half_k,
    bool c_fp32,
    const half* suh,
    half* A_had,
    const half* svh,
    int* locks,
    cudaStream_t stream,
    bool pre_rotated = false
);

/**
 * @brief Launches grouped cooperative EXL3 mul1 FP16-output multi-GEMM or sliced multi-GEMM.
 * @param A Read-only FP16 input matrix `[m, k]`.
 * @param B_list Device array of `bszm_out` trellis weight pointers.
 * @param C_dummy Unused placeholder pointer matching kernel signature.
 * @param m Number of input rows.
 * @param k Input feature width.
 * @param size_n Slice or matrix output width.
 * @param bits Quantization bit width.
 * @param half_k True for half-step bitrates.
 * @param suh_list Device array of input scale vectors (`num_had_src` in sliced mode, `bszm_out` otherwise).
 * @param A_had Scratch buffer holding rotated inputs for all sources.
 * @param svh_list Device array of `bszm_out` output scale vectors.
 * @param bszm_out Number of matrices or slices in the grouped launch.
 * @param size_n_list Optional device array of per-slice widths (sliced mode).
 * @param C_list Device array of `bszm_out` FP16 output pointers.
 * @param n_stride_list Optional device array of output row strides (sliced mode).
 * @param had_src_list Optional device array mapping slices to `suh_list` source indices; null enables multi mode.
 * @param num_had_src Number of distinct input Hadamard sources in sliced mode.
 * @param locks Device lock/slot buffer sized by `exl3_locks_bytes()`.
 * @param stream CUDA stream for launch.
 * @param pre_rotated If true and supported (`bszm_out <= grid_z`, `m <= 16`, shapes `1..4`), assumes `A_had` is already Hadamard-rotated and skips input rotation and prologue barriers.
 * @return Selected shape table index (1..4, 5, or 8).
 */
int exl3_mgemm_f16_launch(
    const half* A,
    const uint16_t** B_list,
    half* C_dummy,
    int m,
    int k,
    int size_n,
    int bits,
    bool half_k,
    const half** suh_list,
    half* A_had,
    const half** svh_list,
    int bszm_out,
    const int* size_n_list,
    void** C_list,
    const int* n_stride_list,
    const int* had_src_list,
    int num_had_src,
    int* locks,
    cudaStream_t stream,
    bool pre_rotated = false
);

using Exl3GemmFn = void (*)(
    const half* __restrict__,
    const uint16_t* __restrict__,
    void* __restrict__,
    int, int, int,
    int* __restrict__,
    const half* __restrict__,
    half* __restrict__,
    const half* __restrict__
);

using Exl3MgmFn = void (*)(
    const half* __restrict__,
    const uint16_t** __restrict__,
    void* __restrict__,
    int, int, int,
    int* __restrict__,
    const half** __restrict__,
    half* __restrict__,
    const half** __restrict__,
    int64_t*,
    half*,
    int, int, int, int, int,
    const int* __restrict__,
    void** __restrict__,
    const int* __restrict__,
    const int* __restrict__,
    int
);

extern Exl3GemmFn g_exl3_h3_cb2_f16[9];
extern Exl3GemmFn g_exl3_h3_cb2_f32[9];
extern Exl3GemmFn g_exl3_k4_cb2_f16[9];
extern Exl3GemmFn g_exl3_k4_cb2_f32[9];
extern Exl3GemmFn g_exl3_k5_cb2_f16[9];
extern Exl3GemmFn g_exl3_k5_cb2_f32[9];
extern Exl3GemmFn g_exl3_k6_cb2_f16[9];
extern Exl3GemmFn g_exl3_k6_cb2_f32[9];

extern Exl3GemmFn g_exl3_h3_cb2_f32_prerot[9];
extern Exl3GemmFn g_exl3_k4_cb2_f32_prerot[9];
extern Exl3GemmFn g_exl3_k5_cb2_f32_prerot[9];
extern Exl3GemmFn g_exl3_k6_cb2_f32_prerot[9];

extern Exl3MgmFn g_exl3_mgemm_h3_cb2_f16[9];
extern Exl3MgmFn g_exl3_mgemm_k4_cb2_f16[9];
extern Exl3MgmFn g_exl3_mgemm_k5_cb2_f16[9];

extern Exl3MgmFn g_exl3_mgemm_h3_cb2_f16_prerot[9];
extern Exl3MgmFn g_exl3_mgemm_k4_cb2_f16_prerot[9];
extern Exl3MgmFn g_exl3_mgemm_k5_cb2_f16_prerot[9];

using Exl3H3MlpFn = void (*)(
    const half* __restrict__,
    const uint16_t* __restrict__,
    const uint16_t* __restrict__,
    half* __restrict__,
    half* __restrict__,
    int, int, int,
    int* __restrict__
);

extern Exl3H3MlpFn g_exl3_mgemm_h3_mlp_fn;
extern Exl3GemmFn g_exl3_k4_fast_prerot_fn;
extern Exl3MgmFn g_exl3_mgemm_k4_fast_prerot_fn;
extern Exl3GemmFn g_exl3_k5_fast_prerot_fn;
extern Exl3MgmFn g_exl3_mgemm_k5_fast_prerot_fn;
extern Exl3GemmFn g_exl3_k6_lm_prerot_fn;

/**
 * @brief Launches dual-matrix 3.5 bpw EXL3 MLP gate+up using pre-rotated inputs without output Hadamard (`occ = 2`).
 * @param A_had Concatenated pre-rotated FP16 inputs `[2, m, k]`.
 * @param B0 Gate trellis weights.
 * @param B1 Up trellis weights.
 * @param C0 Unrotated FP16 gate output `[m, n]`.
 * @param C1 Unrotated FP16 up output `[m, n]`.
 * @param m Number of rows (`1..16`).
 * @param k Input width (multiple of 16).
 * @param n Output width (multiple of 512).
 * @param locks Device lock/slot buffer sized by `exl3_locks_bytes()`.
 * @param stream CUDA stream for launch.
 */
void exl3_mgemm_h3_mlp_launch(
    const half* A_had,
    const uint16_t* B0,
    const uint16_t* B1,
    half* C0,
    half* C1,
    int m,
    int k,
    int n,
    int* locks,
    cudaStream_t stream
);

}
