#pragma once

#include "../common/config.hpp"
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace mge {

struct SoloSpecLayerWeights {
    const void* a_qkv = nullptr;
    const void* b_qkv = nullptr;
    const void* a_o = nullptr;
    const void* b_o = nullptr;

    const float* scale_a_qkv = nullptr;
    const float* scale_b_qkv = nullptr;
    const float* scale_a_o = nullptr;
    const float* scale_b_o = nullptr;
};

struct SoloSpecAdapter {
    int rank = 64;
    float alpha = 128.0f;
    float scale = 2.0f;
    int32_t mask_token_id = 201818;
    int trained_width = 12;
    bool fp16_mode = false;

    std::vector<SoloSpecLayerWeights> layers;
    void* gpu_pool = nullptr;
    size_t gpu_pool_bytes = 0;

    SoloSpecAdapter() = default;
    ~SoloSpecAdapter();
    SoloSpecAdapter(const SoloSpecAdapter&) = delete;
    SoloSpecAdapter& operator=(const SoloSpecAdapter&) = delete;
    SoloSpecAdapter(SoloSpecAdapter&& other) noexcept;
    SoloSpecAdapter& operator=(SoloSpecAdapter&& other) noexcept;
};

/**
 * @brief Loads a SoloSpec-MLX LoRA adapter onto GPU memory in FP8 E4M3 or FP16 precision.
 * @param adapter_dir Directory containing `adapter_model.safetensors` and adapter metadata.
 * @param cfg Base model configuration used to validate layer counts and projection dimensions.
 * @param fp16_mode If true, keeps weights in FP16; otherwise quantizes per-row to FP8 E4M3 with FP32 scales.
 * @return Owning `SoloSpecAdapter` holding stacked QKV and O LoRA matrices for all layers.
 */
SoloSpecAdapter load_solospec_adapter(
    const std::string& adapter_dir,
    const MuseGlimmerConfig& cfg,
    bool fp16_mode = false
);

}
