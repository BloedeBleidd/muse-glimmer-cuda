#pragma once

#include "exl3_common.cuh"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace mge::kernels {

constexpr int kLmqMaxResBlks = 512;

/**
 * @brief Draft-only 1-bit sign copy of `lm_head` used strictly for lossless candidate block screening.
 */
struct DraftLmQ {
    int K = kH;
    int N = 0;
    uint32_t* d_bits = nullptr;
    float* d_scl = nullptr;
    size_t vram_bytes = 0;

    /**
     * @brief Releases GPU buffers owned by this 1-bit draft `lm_head` copy.
     */
    void free_all();
};

/**
 * @brief Quantizes EXL3 `lm_head` directly on GPU into a draft-only 1-bit sign-projection matrix.
 * @param out Output `DraftLmQ` handle populated on success.
 * @param lm_head Target EXL3 `lm_head` descriptor.
 * @param K Input hidden dimension.
 * @param N Padded vocabulary dimension.
 * @param stream CUDA stream.
 * @return True if quantization succeeded, false if trellis format is unsupported or allocation failed.
 */
bool build_draft_lmq(
    DraftLmQ& out,
    const Exl3LinearView& lm_head,
    int K,
    int N,
    cudaStream_t stream = nullptr
);

/**
 * @brief Screens 128-column Hadamard blocks with 1-bit `DraftLmQ`, rescores the union in exact EXL3, and emits top-16 candidates.
 * @param stream CUDA stream.
 * @param q Built 1-bit `DraftLmQ` screening weights.
 * @param lm_head Exact target EXL3 `lm_head` descriptor.
 * @param x_rot INT8 rotated inputs `[kDfSlots, K]`.
 * @param xs Per-row INT8 input scales `[kDfSlots]`.
 * @param d_logits_m Scratch workspace reusing target `d_logits_m` (`>= 16 * N` floats).
 * @param tk_v Output top-16 raw logit values `[kDfSlots, kDfTop]`.
 * @param tk_i Output top-16 token IDs `[kDfSlots, kDfTop]`.
 * @param K Input hidden dimension.
 * @param N Padded vocabulary dimension.
 * @param top_b Number of 128-column blocks selected per drafted slot (`1..32`).
 */
void launch_draft_lmq_screen_rescore(
    cudaStream_t stream,
    const DraftLmQ& q,
    const Exl3LinearView& lm_head,
    const int8_t* x_rot,
    const float* xs,
    float* d_logits_m,
    float* tk_v,
    int32_t* tk_i,
    int K,
    int N,
    int top_b
);

}
