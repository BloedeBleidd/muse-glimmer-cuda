#pragma once

#include "exl3_common.cuh"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace mge::kernels {

constexpr int kVisLayers = 50;
constexpr int kVisH = 1536;
constexpr int kVisI = 8960;
constexpr int kVisHeads = 16;
constexpr int kVisHeadDim = 96;
constexpr int kVisPatch = 14;
constexpr int kVisMerge = 2;
constexpr int kVisPosSide = 32;
constexpr int kVisWinPatches = 32;
constexpr int kVisMergedDim = kVisH * kVisMerge * kVisMerge;
constexpr int kVisProjDim = 4096;
constexpr float kVisLnEps = 1e-5f;
constexpr float kVisRopeTheta = 10000.0f;

/**
 * @brief Device/mapped-host descriptor for a 6-bpw EXL3 vision linear projection.
 */
struct VisExl3View {
    const uint32_t* trellis = nullptr;
    const half* suh = nullptr;
    const half* svh = nullptr;
    const uint16_t* bias = nullptr;
    size_t tr_bytes = 0;
};

/**
 * @brief Fused output epilogue mode for `launch_vis_exl3_batched`.
 */
enum class VisEpilogue {
    WriteF32 = 0,
    BiasToF16 = 1,
    BiasResidualAddF32 = 2,
    BiasGeluF32 = 3
};

/**
 * @brief Adds projected `[N, 588]` RGB patches through `[588, 1536]` temporal-summed weights onto `x`.
 */
void launch_vis_patch_embed(const float* patches, const float* wt, float* x, int n_patches, cudaStream_t stream);

/**
 * @brief Executes LayerNorm (`eps = 1e-5`) with BF16 weight and bias over `[N, D]` rows.
 */
void launch_vis_layernorm_bf16(
    const float* x,
    const uint16_t* w,
    const uint16_t* b,
    float* y,
    int n_rows,
    int dim,
    float eps,
    cudaStream_t stream
);

/**
 * @brief Reorders rows `dst[i] = src[idx[i]]` for 32x32 window partitioning and inverse permutation.
 */
void launch_vis_gather_rows(
    const float* src,
    const int32_t* idx,
    float* dst,
    int n_rows,
    int dim,
    cudaStream_t stream
);

/**
 * @brief Runs a chunked 6-bpw EXL3 vision GEMM with fused epilogue using staged VRAM trellis weights and `d_xrot`.
 */
void launch_vis_exl3_batched(
    const VisExl3View& w,
    uint32_t* d_wstage,
    half* d_suh_stage,
    half* d_svh_stage,
    uint16_t* d_bias_stage,
    const float* d_in,
    half* d_xrot,
    size_t max_xrot_elems,
    void* d_out,
    int n_rows,
    int k_dim,
    int n_dim,
    VisEpilogue epilogue,
    cudaStream_t stream,
    bool already_staged = false
);

/**
 * @brief Applies 2D axial NEOX RoPE (`theta = 10000`, 1-indexed `(pos_w, pos_h)`) in place to both FP16 Q and K.
 */
void launch_vis_rope2d_qk_f16(
    half* q,
    half* k,
    const int32_t* pos_w,
    const int32_t* pos_h,
    int n_rows,
    cudaStream_t stream
);

/**
 * @brief Executes shared-memory tiled Tensor-Core FlashAttention-2 (`head_dim = 96`) for windowed or full ViT layers.
 */
void launch_vis_attn_f16(
    const half* q,
    const half* k,
    const half* v,
    float* out,
    const int32_t* win_start,
    const int32_t* win_end,
    int n_rows,
    cudaStream_t stream
);

/**
 * @brief Applies channel-major 2x2 pixel shuffle `[gh * gw, 1536] -> [(gh/2)*(gw/2), 6144]`.
 */
void launch_vis_pixel_shuffle(const float* src, float* dst, int gh, int gw, cudaStream_t stream);

/**
 * @brief Applies weightless RMSNorm (`eps = 1e-5`) and round-to-nearest-even BF16 conversion on `[Nm, kH]`.
 */
void launch_vis_rmsnorm_to_bf16(const float* src, uint16_t* dst, int n_merged, cudaStream_t stream);

}
