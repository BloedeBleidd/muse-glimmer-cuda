#pragma once

#include "../common/step_params.hpp"
#include "../kernels/dflash2_kernels.cuh"
#include "../kernels/exl3_common.cuh"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace mge {

/**
 * @brief Native EXL3 DFlash-2 block-16 speculative drafter with rank-256 tree selector and Q8_0 KV rings.
 */
class DFlash2Drafter {
public:
    struct Layer {
        kernels::Exl3LinearView q;
        kernels::Exl3LinearView k;
        kernels::Exl3LinearView v;
        kernels::Exl3LinearView o;
        kernels::Exl3LinearView gate;
        kernels::Exl3LinearView up;
        kernels::Exl3LinearView down;
        kernels::DfQ8 acoef;
        kernels::DfQ8 mcoef;
        float* n1 = nullptr;
        float* n2 = nullptr;
        float* qn = nullptr;
        float* kn = nullptr;
        float* abase = nullptr;
        float* mbase = nullptr;
        int8_t* kv = nullptr;
    };

    DFlash2Drafter() = default;
    ~DFlash2Drafter();

    DFlash2Drafter(const DFlash2Drafter&) = delete;
    DFlash2Drafter& operator=(const DFlash2Drafter&) = delete;

    /**
     * @brief Loads an EXL3 DFlash-2 assistant checkpoint onto GPU VRAM plus mapped host codebooks.
     * @param path_or_dir Directory containing `model.safetensors` or direct path to the `.safetensors` file.
     * @return True on success.
     */
    bool load(const std::string& path_or_dir);

    /**
     * @brief Releases all device and mapped-host allocations owned by the drafter.
     */
    void free_all();

    /**
     * @brief Returns the minimum float capacity required in the target overlay arena for drafter scratch.
     */
    static constexpr size_t scratch_floats() {
        constexpr size_t B = kDfB;
        return B * (3 * kDfH + kDfCoef + kDfQDim + kDfHeads * kDfAttnSplit * (kDfD + 2) + kDfRank) +
               kDfLayers * B * kDfH + kDfPart + 3 * kMaxSplit * B +
               2 * kDfSlots * kDfTop * kDfRank / 2 + 12 * 64;
    }

    /**
     * @brief Returns the float capacity required in `d_overlay` during wide-prefill context injection.
     */
    static constexpr size_t wide_ctx_floats() {
        return static_cast<size_t>(kWideM) * (kDfLayers * kDfH / 4 + 2 * kDfLayers * kDfKvDim);
    }

    /**
     * @brief Returns the serialized byte size of all 5 layers' Q8_0 KV rings for prefix caching.
     */
    static constexpr size_t kv_snapshot_bytes() {
        return static_cast<size_t>(kDfLayers) * kernels::kDfKvBytes;
    }

    /**
     * @brief Binds drafter working buffers inside the target engine's idle overlay and uploads the mask embedding.
     * @param base Base pointer to the engine's `d_overlay` arena.
     * @param floats Available capacity in `float` elements.
     * @param embd_host Host pointer to target `embed_tokens` table.
     * @param sm_count GPU multiprocessor count for split-K tuning.
     * @return True if `base` fits all scratch buffers and upload succeeds.
     */
    bool bind_scratch(float* base, size_t floats, const uint16_t* embd_host, int sm_count);

    /**
     * @brief Records context KV injection for up to `m_rows` (`4`, `8`, or `16`) verified target tokens.
     */
    void record_context(
        cudaStream_t stream,
        int m_rows,
        const float* taps,
        const int32_t* d_pos,
        const int* valid_rows,
        const int* row_map,
        const double* d_inv_freq
    );

    /**
     * @brief Records single-tap wide-prefill accumulation into `fc_acc` without storing a 5-tap buffer.
     */
    void record_tap_wide(
        cudaStream_t stream,
        const float* target_h,
        int slot,
        int8_t* xq,
        float* xs,
        float* fc_acc,
        const int* valid_rows
    );

    /**
     * @brief Projects accumulated wide-prefill `fc_acc` into all 5 layers' Q8_0 KV rings.
     */
    void record_context_wide(
        cudaStream_t stream,
        const float* fc_acc,
        float* scratch,
        float* xs,
        const int32_t* d_pos,
        const int* valid_rows,
        const double* d_inv_freq
    );

    /**
     * @brief Records the 5-layer block-16 diffusion forward pass producing `lm_head` INT8 inputs and `hproj`.
     */
    void record_block(
        cudaStream_t stream,
        const uint16_t* embd_mapped,
        const int32_t* toks,
        const int32_t* d_pos,
        const double* d_inv_freq,
        const half* head_suh,
        int8_t* head_xq,
        float* head_xs
    );

    /**
     * @brief Records codebook gather and GPU best-first speculative tree construction.
     */
    void record_tree(
        cudaStream_t stream,
        const int32_t* cand,
        const float* val,
        int32_t* toks,
        SpecTree* tree,
        DraftHostOut* out
    );

    /**
     * @brief Sets the earliest valid logical position present in DFlash-2's sliding-window KV rings.
     */
    void set_min_pos(int p, cudaStream_t stream);

    /**
     * @brief Copies all 5 layers' Q8_0 KV rings from VRAM into host buffer `dst` (`kv_snapshot_bytes()`).
     */
    void export_kv_rings(uint8_t* dst, cudaStream_t stream) const;

    /**
     * @brief Restores all 5 layers' Q8_0 KV rings from host buffer `src` and sets `min_pos`.
     */
    void import_kv_rings(const uint8_t* src, int min_pos, cudaStream_t stream);

    bool is_ready() const { return ready_; }
    size_t vram_bytes() const { return vram_bytes_; }
    int min_pos() const { return min_pos_; }
    DraftControl* d_ctl() const { return d_ctl_; }

private:
    static constexpr size_t kDfPart = static_cast<size_t>(kDfB) * std::max({
        static_cast<size_t>(kMaxSplit) * (kDfQDim + 2 * kDfKvDim),
        static_cast<size_t>(kMaxSplit) * kDfH,
        static_cast<size_t>(4) * 2 * kDfI,
        static_cast<size_t>(kMaxSplit) * 2 * kDfLayers * kDfKvDim
    });

    template <typename T>
    bool dev_alloc(T*& p, size_t n);

    int8_t* xq(int i) const { return reinterpret_cast<int8_t*>(x_rot_) + static_cast<size_t>(i) * kDfB * kDfH; }
    float* xsc(int i) const { return xs_ + static_cast<size_t>(i) * kMaxSplit * kDfB; }

    void sub_mul(cudaStream_t stream, const kernels::Exl3LinearView& w, int K, int split);
    void step_residual(
        cudaStream_t stream,
        const kernels::Exl3LinearView* sub,
        const float* base,
        const float* w,
        const half* head_suh,
        int8_t* head_xq,
        float* head_xs,
        int split
    );

    Layer layers_[kDfLayers];
    kernels::Exl3LinearView fc_{};
    kernels::DfQ8 hp_{};
    float* hidden_norm_ = nullptr;
    float* norm_ = nullptr;

    void* exl3_arena_ = nullptr;
    size_t exl3_arena_bytes_ = 0;
    std::vector<void*> aux_allocs_;

    uint16_t* h_pred_ = nullptr;
    uint16_t* h_succ_ = nullptr;
    const uint16_t* d_pred_ = nullptr;
    const uint16_t* d_succ_ = nullptr;

    float* h_ = nullptr;
    float* x_ = nullptr;
    float* coef_ = nullptr;
    float* q_ = nullptr;
    float* po_ = nullptr;
    float* pml_ = nullptr;
    float* hproj_ = nullptr;
    float* part_ = nullptr;
    half* xh_ = nullptr;
    half* x_rot_ = nullptr;
    float* xs_ = nullptr;
    uint16_t* cand_rows_ = nullptr;

    uint16_t* mask_emb_ = nullptr;
    DraftControl* d_ctl_ = nullptr;
    int32_t* d_min_ = nullptr;

    static constexpr int kDfSplitGu = 4;
    int sm_count_ = 70;
    int min_pos_ = 0;
    bool ready_ = false;
    size_t vram_bytes_ = 0;
};

}
