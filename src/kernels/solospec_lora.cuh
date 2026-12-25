#pragma once

#include "../common/step_params.hpp"
#include "../loader/solospec_loader.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace mge::ops {

constexpr int kLoraMaxChunks = 32;
constexpr int kLoraQkvRank = 192;
constexpr int kLoraRank = 64;
constexpr size_t kLoraPartialFloats = static_cast<size_t>(kLoraMaxChunks) * kMaxSpecRows * kLoraQkvRank;

/**
 * @brief Configures preferred shared-memory attributes on SoloSpec LoRA kernels.
 * Must be called once outside CUDA Graph capture.
 */
void init_solospec_lora_attrs();

/**
 * @brief Adds selective SoloSpec LoRA Q/K/V deltas computed on unrotated activations for draft rows only.
 * @param h_raw_f16 Unrotated input activations `[m, 6656]` before Hadamard transform.
 * @param lw Per-layer SoloSpec LoRA weight pointers and optional FP8 row scales.
 * @param q_f16 Query projection buffer `[m, 4096]` updated for rows `>= d_params->lora_row_start`.
 * @param k_f16 Key projection buffer `[m, 256]` updated for rows `>= d_params->lora_row_start`.
 * @param v_f16 Value projection buffer `[m, 256]` updated for rows `>= d_params->lora_row_start`.
 * @param lora_partial_f32 Scratch buffer of at least `kLoraPartialFloats` floats.
 * @param d_params Device step parameters supplying `m` and `lora_row_start` (no-op if disabled).
 * @param max_d_rows Maximum draft row count bound used to size the launch grid.
 * @param scale_fp16 Scaling factor (`alpha / rank`) applied when `fp16_mode` is true.
 * @param fp16_mode True for FP16 adapter weights, false for quantized FP8 E4M3 weights.
 * @param stream CUDA stream for launch.
 */
void solospec_lora_qkv_add(
    const half* h_raw_f16,
    const SoloSpecLayerWeights& lw,
    half* q_f16,
    half* k_f16,
    half* v_f16,
    float* lora_partial_f32,
    const DeviceStepParams* d_params,
    int max_d_rows,
    float scale_fp16,
    bool fp16_mode,
    cudaStream_t stream
);

/**
 * @brief Adds selective SoloSpec LoRA output-projection deltas for draft rows only.
 * @param gated_raw_f16 Unrotated gated attention output `[m, 4096]` before Hadamard transform.
 * @param lw Per-layer SoloSpec LoRA weight pointers and optional FP8 row scales.
 * @param branch_f32 FP32 branch output `[m, 6656]` accumulated for rows `>= d_params->lora_row_start`.
 * @param lora_partial_f32 Scratch buffer of at least `kLoraPartialFloats` floats.
 * @param d_params Device step parameters supplying `m` and `lora_row_start` (no-op if disabled).
 * @param max_d_rows Maximum draft row count bound used to size the launch grid.
 * @param scale_fp16 Scaling factor (`alpha / rank`) applied when `fp16_mode` is true.
 * @param fp16_mode True for FP16 adapter weights, false for quantized FP8 E4M3 weights.
 * @param stream CUDA stream for launch.
 */
void solospec_lora_o_add(
    const half* gated_raw_f16,
    const SoloSpecLayerWeights& lw,
    float* branch_f32,
    float* lora_partial_f32,
    const DeviceStepParams* d_params,
    int max_d_rows,
    float scale_fp16,
    bool fp16_mode,
    cudaStream_t stream
);

}
