#pragma once

#include "../common/config.hpp"
#include "../common/step_params.hpp"
#include "../kernels/kv_cache.cuh"
#include "../loader/safetensors_loader.hpp"
#include "../loader/solospec_loader.hpp"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace mge {

struct ImageSpan {
    int token_offset = 0;
    int n_tokens = 0;
    const uint16_t* embd_bf16 = nullptr;
    uint64_t digest_lo = 0;
    uint64_t digest_hi = 0;
};

struct LayerMgmTables {
    const uint16_t** qkvg_b = nullptr;
    const half** qkvg_suh = nullptr;
    const half** qkvg_svh = nullptr;
    void** qkvg_c = nullptr;
    const int* qkvg_size_n = nullptr;
    const int* qkvg_n_stride = nullptr;
    const int* qkvg_had_src = nullptr;

    const uint16_t** mlp_b = nullptr;
    const half** mlp_suh = nullptr;
    const half** mlp_svh = nullptr;
    void** mlp_c = nullptr;
};

class MuseGlimmerEngine {
public:
    /**
     * @brief Constructs the inference engine, loads model weights, and allocates GPU/host pools.
     * @param model_dir Directory containing `config.json` and EXL3 `.safetensors` files.
     * @param max_seq Maximum supported sequence length (must be a multiple of `kv::kPageSize`).
     */
    explicit MuseGlimmerEngine(
        const std::string& model_dir,
        int max_seq = kv::kMaxSeqDefault
    );
    ~MuseGlimmerEngine();

    MuseGlimmerEngine(const MuseGlimmerEngine&) = delete;
    MuseGlimmerEngine& operator=(const MuseGlimmerEngine&) = delete;

    const MuseGlimmerConfig& config() const { return cfg_; }
    const ModelWeights& weights() const { return weights_; }
    const kv::KvCacheView& kv_view() const { return kv_; }
    int max_seq() const { return max_seq_; }
    int max_pages() const { return max_pages_; }
    int committed_len() const { return committed_len_; }
    void set_committed_len(int len) { committed_len_ = len; }
    cudaStream_t stream() const { return stream_; }
    void* kv_swa_pool_ptr() const { return kv_swa_pool_; }
    int lm_head_n_pad() const { return weights_.lm_head.out_features_padded; }
    size_t scratch_bytes() const { return scratch_bytes_; }
    size_t kv_bytes() const { return kv_bytes_; }
    size_t weights_bytes() const { return weights_.gpu_pool_bytes; }
    size_t solospec_bytes() const { return solospec_ ? solospec_->gpu_pool_bytes : 0; }
    bool has_solospec() const { return solospec_ != nullptr; }
    const SoloSpecAdapter& solospec() const { return *solospec_; }

    /**
     * @brief Loads the SoloSpec LoRA adapter onto the GPU for speculative decoding.
     * @param adapter_dir Directory containing the SoloSpec-MLX adapter files.
     * @param fp16_mode If true, keeps adapter weights in FP16; otherwise quantizes to FP8 E4M3.
     */
    void load_solospec(const std::string& adapter_dir, bool fp16_mode = false);

    /**
     * @brief Destroys all cached CUDA Graph executables for speculative decode steps.
     */
    void clear_spec_graphs();

    /**
     * @brief Resets committed KV cache state and sequence length to zero.
     */
    void reset_kv();

    /**
     * @brief Prints GPU arena sizes, own-process NVML usage, and global VRAM statistics.
     * @param label Section label included in the printed report.
     */
    void print_vram_summary(const char* label) const;

    /**
     * @brief Ingests a prompt suffix in batched chunks and computes logits for the final token only.
     * @param tokens Prompt token IDs to append at `committed_len()`.
     * @param image_spans Optional pre-encoded BF16 vision embeddings matching `image_token_id` positions in `tokens`.
     * @param topk_k Optional number of top logits to write (1..`ops::kMaxTopK`), or 0 for argmax only.
     * @param out_topk_ids Optional host buffer receiving `topk_k` token IDs if non-null.
     * @param out_topk_vals Optional host buffer receiving `topk_k` softcapped logit values if non-null.
     * @param should_cancel Optional predicate polled between chunks; cancels and resets KV when returning true.
     * @return Argmax next token ID, -1 if `tokens` is empty, or -2 if cancelled.
     */
    int32_t prefill(
        const std::vector<int32_t>& tokens,
        const std::vector<ImageSpan>& image_spans = {},
        int topk_k = 0,
        int32_t* out_topk_ids = nullptr,
        float* out_topk_vals = nullptr,
        const std::function<bool()>& should_cancel = {}
    );

    /**
     * @brief Runs a single-token decode step, commits its KV entry, and returns full softcapped logits.
     * @param token_id Input token ID in `[0, vocab_size)`.
     * @param pos Logical sequence position in `[0, max_seq)`.
     * @param out_logits Output vector resized to `vocab_size` containing softcapped FP32 logits.
     */
    void step_token_logits(int32_t token_id, int32_t pos, std::vector<float>& out_logits);

    /**
     * @brief Executes a fixed-shape speculative batch forward (1..24 rows) with optional CUDA Graph replay.
     * @param token_ids Host array of `step_params.m` input token IDs.
     * @param step_params Per-step positions, masks, and LoRA/in-flight KV controls copied to device.
     * @param topk_k Number of top logits reduced on GPU per row (1..`ops::kMaxTopK`).
     * @param use_graph Enables CUDA Graph capture/replay (graph cache is strictly capped).
     * @param out_topk_ids Host output buffer of size `step_params.m * topk_k` for token IDs.
     * @param out_topk_vals Host output buffer of size `step_params.m * topk_k` for logit values.
     */
    void forward_spec_batch(
        const int32_t* token_ids,
        const DeviceStepParams& step_params,
        int topk_k,
        bool use_graph,
        int32_t* out_topk_ids,
        float* out_topk_vals
    );

    /**
     * @brief Commits accepted in-flight KV rows to logical destination positions and advances `committed_len()`.
     * @param commit_count Number of rows to commit (`0..kMaxSpecRows`).
     * @param src_rows Host array of source indices inside the in-flight KV buffer.
     * @param dst_pos Host array of logical destination positions in the committed KV cache.
     */
    void commit_spec_rows(int commit_count, const int32_t* src_rows, const int32_t* dst_pos);

private:
    void forward_layers(int m, bool is_prefill, bool fuse_final_norm);
    void run_spec_forward_body(int m, int topk_k);
    int32_t compute_last_logits(
        int last_row_idx,
        std::vector<float>* out_logits,
        int topk_k = 0,
        int32_t* out_topk_ids = nullptr,
        float* out_topk_vals = nullptr
    );

    MuseGlimmerConfig cfg_;
    ModelWeights weights_;
    std::unique_ptr<SoloSpecAdapter> solospec_;
    int max_seq_ = kv::kMaxSeqDefault;
    int max_pages_ = kv::kMaxPagesDefault;
    int committed_len_ = 0;
    int splits_swa_ = 16;
    int splits_global_ = 35;
    int prefill_recon_threshold_ = 32;

    cudaStream_t stream_ = nullptr;

    std::vector<int> layer_local_idx_;
    int32_t* d_swa_idx_ = nullptr;
    int32_t* d_global_idx_ = nullptr;
    double* d_rope_inv_freq_ = nullptr;
    float2* d_rope_cos_sin_ = nullptr;

    void* scratch_pool_ = nullptr;
    size_t scratch_bytes_ = 0;

    float* x_f32_ = nullptr;
    half* h_f16_ = nullptr;
    float* branch_f32_ = nullptr;
    half* a_had_f16_ = nullptr;
    int* exl3_locks_ = nullptr;
    DeviceStepParams* d_params_ = nullptr;
    float* lora_partial_f32_ = nullptr;
    int32_t* d_topk_ids_ = nullptr;
    float* d_topk_vals_ = nullptr;

    __nv_bfloat16* embed_stage_bf16_ = nullptr;
    half* q_f16_ = nullptr;
    half* k_f16_ = nullptr;
    half* v_f16_ = nullptr;
    half* gate_f16_ = nullptr;
    half* attn_out_f16_ = nullptr;
    half* gated_out_f16_ = nullptr;
    half* mlp_gate_f16_ = nullptr;
    half* mlp_up_f16_ = nullptr;
    float* logits_f32_ = nullptr;

    void* work_union_ = nullptr;
    size_t work_bytes_ = 0;
    size_t l2_persist_bytes_ = 0;
    float* splitk_partial_o_ = nullptr;
    float2* splitk_partial_ml_ = nullptr;

    std::vector<LayerMgmTables> mgm_tables_;

    void* kv_swa_pool_ = nullptr;
    void* kv_global_pool_ = nullptr;
    void* kv_inflight_pool_ = nullptr;
    int32_t* kv_page_table_ = nullptr;
    size_t kv_bytes_ = 0;
    kv::KvCacheView kv_{};

    DeviceStepParams* h_params_ = nullptr;
    DeviceStepParams* h_commit_params_ = nullptr;
    cudaEvent_t params_copied_ev_ = nullptr;
    cudaEvent_t commit_params_copied_ev_ = nullptr;
    __nv_bfloat16* h_embed_stage_ = nullptr;
    cudaEvent_t embed_copied_ev_ = nullptr;
    int32_t* h_topk_ids_ = nullptr;
    float* h_topk_vals_ = nullptr;

    static constexpr size_t kMaxSpecGraphs = 4;
    std::map<uint64_t, cudaGraphExec_t> spec_graphs_;
    std::map<uint64_t, bool> spec_graph_warmed_;
};

}
