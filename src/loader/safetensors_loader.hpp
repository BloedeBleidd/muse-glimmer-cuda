#pragma once

#include "../common/config.hpp"
#include "../kernels/exl3_common.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace mge {

/**
 * @brief Device-resident EXL3 linear projection metadata and weight pointers.
 */
struct Exl3Linear {
    const uint32_t* trellis = nullptr;
    const half* suh = nullptr;
    const half* svh = nullptr;
    int in_features = 0;
    int out_features_padded = 0;
    int w16 = 64;

    kernels::Exl3LinearView view() const {
        return {trellis, suh, svh, w16};
    }
};

/**
 * @brief Device pointers for one Muse Glimmer text decoder transformer layer.
 */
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

/**
 * @brief Owning container for GPU EXL3 decoder weights and CUDA-mapped pinned host embeddings.
 */
struct ModelWeights {
    std::vector<LayerWeights> layers;
    const float* final_norm = nullptr;
    Exl3Linear lm_head;

    void* gpu_pool = nullptr;
    size_t gpu_pool_bytes = 0;

    uint16_t* embed_tokens_host = nullptr;
    const uint16_t* embed_tokens_dev = nullptr;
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
 * @brief Loads EXL3 decoder weights into a contiguous GPU arena and BF16 embeddings into mapped pinned host RAM.
 * @param model_dir Directory containing `.safetensors` files (sharded or single-shard).
 * @param cfg Parsed model architecture configuration controlling layer count and tensor shapes.
 * @return Owning `ModelWeights` structure; vision tensors are skipped automatically.
 */
ModelWeights load_model_weights(const std::string& model_dir, const MuseGlimmerConfig& cfg);

}
