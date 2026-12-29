#pragma once

#include "kv_cache.cuh"

namespace mge::kernels {

/**
 * @brief Device arguments for tree-aware Split-K Tensor-Core attention (`SWA FP16` and `Global Q4_0`).
 */
struct AttnTcArgs {
    const float* q = nullptr;
    const half* swa_k = nullptr;
    const half* swa_v = nullptr;
    kv::FullKvLayerView full;
    float* part_o = nullptr;
    float* part_ml = nullptr;
    const int32_t* d_pos = nullptr;
    const int* valid_rows = nullptr;
    const SpecTree* tree = nullptr;
    int rows = 1;
    int splits = 1;
};

/**
 * @brief Launches Split-K Tensor-Core attention for SWA (`FP16`) or Global (`Q4_0` INT8-QK) layers.
 * @param args Attention device arguments.
 * @param is_full True for Global NoPE Q4_0 layer, false for SWA FP16 ring layer.
 * @param is_wide True for linear wide prefill (`valid_rows != nullptr`), false for speculative tree decode.
 * @param stream CUDA stream.
 */
void launch_attn_tc(
    const AttnTcArgs& args,
    bool is_full,
    bool is_wide,
    cudaStream_t stream
);

}
