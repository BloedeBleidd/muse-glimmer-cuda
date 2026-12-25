#pragma once

#include "../common/config.hpp"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace mge {

struct Exl3Linear {
    const uint16_t* trellis = nullptr;
    const half* suh = nullptr;
    const half* svh = nullptr;
    int in_features = 0;
    int out_features_padded = 0;
    int bits = 0;
    bool half_k = false;
};

struct LayerWeights {
    const float* input_ln = nullptr;
    const float* post_attn_ln = nullptr;
    const float* pre_ffn_ln = nullptr;
    const float* post_ffn_ln = nullptr;

    Exl3Linear q_proj;
    Exl3Linear k_proj;
    Exl3Linear v_proj;
    Exl3Linear attn_gate_proj;
    Exl3Linear o_proj;

    Exl3Linear mlp_gate_proj;
    Exl3Linear mlp_up_proj;
    Exl3Linear mlp_down_proj;
};

struct ModelWeights {
    std::vector<LayerWeights> layers;
    const float* final_norm = nullptr;
    Exl3Linear lm_head;

    void* gpu_pool = nullptr;
    size_t gpu_pool_bytes = 0;

    __nv_bfloat16* embed_tokens_host = nullptr;
    size_t embed_tokens_bytes = 0;

    size_t skipped_vision_tensors = 0;
    size_t loaded_gpu_tensors = 0;

    ~ModelWeights();
    ModelWeights() = default;
    ModelWeights(const ModelWeights&) = delete;
    ModelWeights& operator=(const ModelWeights&) = delete;
    ModelWeights(ModelWeights&& other) noexcept;
    ModelWeights& operator=(ModelWeights&& other) noexcept;
};

/**
 * @brief Loads EXL3 decoder weights to GPU and the BF16 embedding table to pinned host RAM.
 * @param model_dir Directory containing sharded `.safetensors` files and index metadata.
 * @param cfg Parsed model architecture configuration controlling layer count and tensor shapes.
 * @return Owning `ModelWeights` structure; vision tensors are skipped automatically.
 */
ModelWeights load_model_weights(const std::string& model_dir, const MuseGlimmerConfig& cfg);

}
