#pragma once

#include "../common/config.hpp"
#include "../common/step_params.hpp"
#include "../kernels/draft_lmq.cuh"
#include "../kernels/kv_cache.cuh"
#include "../loader/safetensors_loader.hpp"
#include "dflash2.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace mge {

/**
 * @brief Contiguous BF16 vision embedding span aligned to `<|patch|>` token positions in a prompt.
 */
struct ImageSpan {
    int token_offset = 0;
    int n_tokens = 0;
    const uint16_t* embd_bf16 = nullptr;
    uint64_t digest_lo = 0;
    uint64_t digest_hi = 0;
};

/**
 * @brief Non-owning view of already-allocated idle engine VRAM pools reusable by zero-VRAM vision encoding.
 */
struct VisionScratchPools {
    void* overlay_ptr = nullptr;
    size_t overlay_bytes = 0;
    void* stage_ptr = nullptr;
    size_t stage_bytes = 0;
    void* aux0_ptr = nullptr;
    size_t aux0_bytes = 0;
    void* aux1_ptr = nullptr;
    size_t aux1_bytes = 0;
};

/**
 * @brief Startup options configuring weights, DFlash-2 drafter, 1-bit screening, and hybrid KV sizing.
 */
struct EngineOptions {
    std::string model_dir;
    std::string dflash2_dir;
    int max_seq = kv::kMaxSeqDefault;
    int forced_dev_ctx = 0;
    int df_lm_rescore = 24;
    float df_beta = 4.0f;
    float df_q_beta = 9.0f;
    size_t vram_limit_bytes = 15200ull * 1024ull * 1024ull;
};

/**
 * @brief Core CUDA-graphed Muse Glimmer 1.5 30B inference engine with DFlash-2 and hybrid Q4_0 KV cache.
 */
class MuseGlimmerEngine {
public:
    static constexpr int kVerWidths[3] = {2, 8, 16};
    static constexpr int kNumVer = 3;
    static constexpr int kCtxWidths[3] = {4, 8, 16};
    static constexpr int kNumCtx = 3;

    /**
     * @brief Loads EXL3 weights, DFlash-2 drafter, 1-bit screening `lm_head`, hybrid KV cache, and captures graphs.
     * @param opts Engine configuration options.
     */
    explicit MuseGlimmerEngine(const EngineOptions& opts);
    ~MuseGlimmerEngine();

    MuseGlimmerEngine(const MuseGlimmerEngine&) = delete;
    MuseGlimmerEngine& operator=(const MuseGlimmerEngine&) = delete;

    const MuseGlimmerConfig& config() const { return cfg_; }
    const ModelWeights& weights() const { return weights_; }
    const kv::HybridKvCache& kv_cache() const { return kv_; }
    kv::HybridKvCache& kv_cache_mut() { return kv_; }
    int max_seq() const { return max_seq_; }
    int kv_dev_ctx() const { return kv_.dev_ctx; }
    int committed_len() const { return pos_; }
    cudaStream_t stream() const { return stream_; }
    int lm_head_n_pad() const { return lm_head_n_; }
    int df_lm_rescore() const { return df_lm_rescore_; }
    float df_beta() const { return df_beta_; }
    float df_q_beta() const { return df_q_beta_; }
    int df_min_pos() const { return df_.min_pos(); }

    size_t weights_bytes() const { return weights_.gpu_pool_bytes; }
    size_t drafter_bytes() const { return df_.vram_bytes() + df_lmq_.vram_bytes; }
    size_t kv_bytes() const { return kv_.vram_bytes; }
    size_t kv_host_bytes() const { return kv_.host_bytes; }
    size_t scratch_bytes() const { return scratch_bytes_; }

    /**
     * @brief Returns idle pre-allocated GPU scratch regions reusable by zero-VRAM vision encoding between passes.
     */
    size_t idle_overlay_bytes() const { return overlay_floats() * sizeof(float); }
    VisionScratchPools vision_scratch_pools() const;

    /**
     * @brief Sets the committed KV length after external prefix cache restoration and syncs device position counters.
     */
    void set_committed_len(int len);

    /**
     * @brief Resets committed sequence position, SWA KV rings, DFlash-2 min_pos, and cancels any queued round.
     */
    void reset_kv();

    /**
     * @brief Exports all 5 DFlash-2 Q8_0 KV rings to host buffer `dst` (`DFlash2Drafter::kv_snapshot_bytes()`).
     */
    void export_df_kv(uint8_t* dst, cudaStream_t stream) const;

    /**
     * @brief Imports all 5 DFlash-2 Q8_0 KV rings from host buffer `src` and restores `min_pos`.
     */
    void import_df_kv(const uint8_t* src, int min_pos, cudaStream_t stream);

    /**
     * @brief Updates the earliest valid logical position in DFlash-2's sliding-window KV rings.
     */
    void set_df_min_pos(int min_pos);

    /**
     * @brief Prints arena sizes, NVML process VRAM, and device global memory statistics.
     */
    void print_vram_summary(const char* label) const;

    /**
     * @brief Prefills a prompt suffix in 256-row INT8 wide chunks and leaves final-token logits in `d_logits_m[0]`.
     * @param tokens Prompt suffix token IDs appended at `committed_len()`.
     * @param image_spans Optional pre-encoded BF16 vision spans whose offsets are relative to `tokens`.
     * @param should_cancel Optional predicate polled between wide chunks; resets KV and returns `-2` when true.
     * @return Greedy next token ID for the final prompt token, `-1` if `tokens` is empty, or `-2` if cancelled.
     */
    int32_t prefill(
        const std::vector<int32_t>& tokens,
        const std::vector<ImageSpan>& image_spans = {},
        const std::function<bool()>& should_cancel = {}
    );

    /**
     * @brief Resets device repetition/presence/frequency penalty count table to zero.
     */
    void reset_penalty_history();

    /**
     * @brief Queues optional GPU penalties and either exact `SamplingCand` extraction or greedy argmax readback.
     */
    void queue_choice(
        int rows,
        bool stochastic,
        bool use_gpu_penalties,
        float temp,
        float rep_pen,
        float pres_pen,
        float freq_pen = 0.0f
    );

    /**
     * @brief Queues a full DFlash-2 draft + target tree verification + choice readback round asynchronously.
     */
    void queue_dflash_round(
        int32_t tok0,
        int p0,
        const DraftControl& ctl,
        bool stochastic,
        bool use_gpu_penalties,
        float temp,
        float rep_pen,
        float pres_pen,
        float freq_pen = 0.0f
    );

    /**
     * @brief Queues a linear 16-token verbatim verification round bypassing DFlash-2 drafting.
     */
    void queue_verbatim_round(
        const int32_t* toks,
        int p0,
        bool use_gpu_penalties,
        float rep_pen,
        float pres_pen,
        float freq_pen = 0.0f
    );

    /**
     * @brief Compacts accepted speculative KV rows, updates `committed_len()`, injects DFlash-2 taps, and records penalties.
     */
    void commit_spec_round(int p0, const SpecPath& path, bool moved, bool record_penalties);

    /**
     * @brief Copies full softcapped FP32 logits of verification row `row` into pinned host buffer `host_logits_row()`.
     */
    const float* load_logits_row(int row);

    /**
     * @brief Synchronizes the primary compute stream.
     */
    void sync_stream();

    bool round_fits() const { return pos_ < max_seq_ - kMaxVer - 1; }
    bool is_round_queued() const { return round_queued_; }
    int32_t queued_tok() const { return queued_tok_; }
    int queued_pos() const { return queued_pos_; }
    bool queued_is_verbatim() const { return queued_verbatim_; }
    void clear_queued_flag() { round_queued_ = false; }

    const int32_t* host_pred_ids() const { return h_pred_id_; }
    const DraftHostOut& host_draft() const { return *h_draft_; }
    const SamplingCand* host_cands() const { return h_cand_; }

private:
    enum Range { kHot = 0, kCold = 1, kNumRange = 2 };

    struct Pass {
        std::function<void()> record;
        cudaGraphExec_t ex[kNumRange] = {};
    };

    static constexpr int kXs13 = 2 * 13 + 1;
    static constexpr int kXsRows = 5 * kXs13;
    static constexpr int kMaxSplitGu = 4;
    static constexpr size_t kPartFloats = static_cast<size_t>(kMaxVer) * std::max({
        static_cast<size_t>(kMaxSplit) * (2 * kQDim + 2 * kKvDim),
        static_cast<size_t>(kMaxSplit) * kH,
        static_cast<size_t>(kMaxSplitGu) * 2 * kI
    });
    static constexpr size_t kAttnSlots = static_cast<size_t>(kMaxVer) * kHeads * kv::kTcSplits;

    static constexpr size_t kOvGate = 0;
    static constexpr size_t kOvQ = kQDim;
    static constexpr size_t kOvQkv = 2 * kQDim;
    static constexpr size_t kOvX4 = 2 * kH;
    static constexpr int kWideSplitO = 1;
    static constexpr int kWideSplitDown = 2;

    template <typename T>
    void dev_alloc(T*& p, size_t n);

    size_t overlay_front() const;
    size_t overlay_floats() const;
    void bind_overlay();

    int split_attn() const;
    int split_sub() const;
    int split_gu() const;
    int tap_slot_of(int layer) const;

    template <int M>
    half* xrot_slot(int i) const { return d_xrot_h_ + static_cast<size_t>(i) * M * kH; }

    float* ovw(size_t off) const { return d_overlay_ + off * kWideM; }
    int8_t* wide_x4(int i) const { return reinterpret_cast<int8_t*>(ovw(kOvX4)) + static_cast<size_t>(i) * kWideM * kH; }
    float* wide_xs(int i) const { return d_xs_wide_ + static_cast<size_t>(i) * kXs13 * kWideM; }

    template <int M, int N_ROT>
    void step_residual(
        const Exl3Linear* sub,
        const float* post_w,
        int tap_slot,
        const float* pre_w,
        const Exl3Linear* const (&next)[N_ROT]
    );
    template <int M> void step_qkvg(const LayerWeights& ly);
    template <int M> void step_prep(int l, const LayerWeights& ly);
    template <int M> void step_attn(int l);
    template <int M> void step_gate_rot(int l, const LayerWeights& ly);
    template <int M> void step_sub(const Exl3Linear& w, int K);
    template <int M> void step_gate_up(const LayerWeights& ly);
    template <int M> void step_swiglu(const LayerWeights& ly);
    template <int M> void record_forward_m();

    template <int N_ROT>
    void wide_residual(
        const Exl3Linear* sub,
        int split,
        const float* post_w,
        const float* pre_w,
        const Exl3Linear* const (&next)[N_ROT]
    );
    void wide_qkvg(const LayerWeights& ly);
    void wide_prep(int l, const LayerWeights& ly);
    void wide_attn(int l);
    void wide_gate_rot(const LayerWeights& ly);
    void wide_o(const LayerWeights& ly);
    void wide_gate_up(const LayerWeights& ly);
    void wide_swiglu(const LayerWeights& ly);
    void wide_down(const LayerWeights& ly);
    template <bool DO_TAPS> void record_wide_prefill();

    void stage_layer(int full_idx);
    void wait_stage(int layer);
    cudaGraphExec_t capture(const std::function<void()>& fn);
    cudaGraphExec_t get_graph(Pass& p, Range r);
    void launch_pass(Pass& p, int at, int rows);
    void capture_graphs();
    void destroy_graphs();

    void record_df_block();
    void record_df_head();
    void record_df_select();
    void set_linear_tree();
    void launch_df_ctx(int rows);
    void ensure_img_embs_capacity(size_t need_rows);

    MuseGlimmerConfig cfg_;
    ModelWeights weights_;
    DFlash2Drafter df_;
    kernels::DraftLmQ df_lmq_{};
    kv::HybridKvCache kv_{};

    int max_seq_ = kv::kMaxSeqDefault;
    int pos_ = 0;
    int lm_head_n_ = kVocab;
    int sm_count_ = 70;
    int df_lm_rescore_ = 24;
    float df_beta_ = 4.0f;
    float df_q_beta_ = 9.0f;
    int tap_layers_[5] = {2, 14, 26, 38, 50};

    bool round_queued_ = false;
    bool queued_verbatim_ = false;
    int32_t queued_tok_ = 0;
    int queued_pos_ = 0;

    cudaStream_t stream_ = nullptr;
    cudaStream_t cold_stream_ = nullptr;
    cudaEvent_t ev_stage_free_ = nullptr;
    cudaEvent_t ev_stage_full_ = nullptr;
    Range capture_range_ = kHot;

    std::vector<void*> scratch_allocs_;
    size_t scratch_bytes_ = 0;

    double* d_rope_inv_freq_ = nullptr;
    float2* d_rope_cs_ = nullptr;

    float* d_overlay_ = nullptr;
    size_t ov_front_ = 0;
    float* d_h_m_ = nullptr;
    float* d_logits_m_ = nullptr;
    float* d_q_m_ = nullptr;
    float* d_part_ = nullptr;
    float* d_part_o_ = nullptr;
    float* d_part_ml_ = nullptr;
    half* d_xrot_h_ = nullptr;
    int8_t* d_xq_wide_ = nullptr;
    float* d_xs_wide_ = nullptr;
    float* d_taps_m_ = nullptr;

    int32_t* d_toks_ = nullptr;
    int32_t* d_pos_ = nullptr;
    int32_t* d_df_pos_ = nullptr;
    int* d_valid_ = nullptr;
    int* d_df_valid_ = nullptr;
    float* d_am_v_ = nullptr;
    int32_t* d_am_i_ = nullptr;
    int32_t* d_pred_id_ = nullptr;
    float* d_tk_v_ = nullptr;
    int32_t* d_tk_i_ = nullptr;
    int* d_hist_ = nullptr;
    SamplingCand* d_cand_ = nullptr;
    int* d_last_ = nullptr;
    int32_t* d_df_toks_ = nullptr;
    SpecTree* d_tree_ = nullptr;
    int* d_row_map_ = nullptr;
    DraftHostOut* d_draft_ = nullptr;
    const uint16_t** d_img_ptr_ = nullptr;

    uint16_t* h_img_embs_pin_ = nullptr;
    const uint16_t* d_img_embs_mapped_ = nullptr;
    size_t img_embs_cap_rows_ = 0;

    int32_t* h_pred_id_ = nullptr;
    DraftHostOut* h_draft_ = nullptr;
    SpecTree* h_linear_ = nullptr;
    SamplingCand* h_cand_ = nullptr;
    float* h_row_ = nullptr;

    Pass ex_step1_;
    Pass ex_ver_[kNumVer];
    Pass ex_wide_;
    Pass ex_wide_tap_;
    cudaGraphExec_t ex_df_draft_ = nullptr;
    cudaGraphExec_t ex_df_ctx_[kNumCtx] = {};
};

}
