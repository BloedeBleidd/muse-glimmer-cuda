#include "model.hpp"
#include "../common/cuda_utils.hpp"
#include "../kernels/attention.cuh"
#include "../kernels/exl3_gemm.cuh"
#include "../kernels/transformer_ops.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace mge {

namespace {

constexpr size_t kGraphReserveBytes = 36ull * 1024ull * 1024ull;
constexpr size_t kDesktopSafetyBytes = 192ull * 1024ull * 1024ull;

struct StreamCaptureGuard {
    cudaStream_t stream = nullptr;
    bool active = false;

    explicit StreamCaptureGuard(cudaStream_t s) : stream(s) {
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        active = true;
    }

    ~StreamCaptureGuard() {
        if (active) {
            cudaGraph_t abandoned = nullptr;
            cudaStreamEndCapture(stream, &abandoned);
            if (abandoned) cudaGraphDestroy(abandoned);
        }
    }

    cudaGraph_t finish() {
        cudaGraph_t g = nullptr;
        CUDA_CHECK(cudaStreamEndCapture(stream, &g));
        active = false;
        return g;
    }
};

}

template <typename T>
void MuseGlimmerEngine::dev_alloc(T*& p, size_t n) {
    CUDA_CHECK(cudaMalloc(&p, n * sizeof(T)));
    CUDA_CHECK(cudaMemset(p, 0, n * sizeof(T)));
    scratch_allocs_.push_back(p);
    scratch_bytes_ += n * sizeof(T);
}

size_t MuseGlimmerEngine::overlay_front() const {
    const size_t dec = static_cast<size_t>(kMaxVer) * kQDim + kPartFloats + kAttnSlots * (kHeadDim + 2);
    return align_up(std::max(dec, DFlash2Drafter::scratch_floats()), 256);
}

size_t MuseGlimmerEngine::overlay_floats() const {
    const size_t wide = std::max(
        static_cast<size_t>(kWideM) * kI,
        DFlash2Drafter::wide_ctx_floats());
    return std::max(wide, overlay_front() + static_cast<size_t>(kMaxVer) * lm_head_n_);
}

void MuseGlimmerEngine::bind_overlay() {
    ov_front_ = overlay_front();
    d_q_m_ = d_overlay_;
    d_part_ = d_q_m_ + static_cast<size_t>(kMaxVer) * kQDim;
    d_part_o_ = d_part_ + kPartFloats;
    d_part_ml_ = d_part_o_ + kAttnSlots * kHeadDim;
    d_logits_m_ = d_overlay_ + ov_front_;
}

int MuseGlimmerEngine::split_attn() const {
    return kernels::pick_exl3_split(2 * kQDim + 2 * kKvDim, sm_count_);
}

int MuseGlimmerEngine::split_sub() const {
    return kernels::pick_exl3_split(kH, sm_count_);
}

int MuseGlimmerEngine::split_gu() const {
    return kernels::pick_exl3_split(2 * kI, sm_count_, 2);
}

int MuseGlimmerEngine::tap_slot_of(int layer) const {
    for (int s = 0; s < 5; ++s) {
        if (tap_layers_[s] == layer) return s;
    }
    return -1;
}

MuseGlimmerEngine::MuseGlimmerEngine(const EngineOptions& opts)
    : cfg_(MuseGlimmerConfig::load(opts.model_dir + "/config.json")),
      weights_(load_model_weights(opts.model_dir, cfg_)),
      max_seq_((opts.max_seq + 15) & ~15),
      lm_head_n_(weights_.lm_head.out_features_padded),
      df_lm_rescore_(std::max(1, std::min(32, opts.df_lm_rescore))),
      df_beta_(opts.df_beta),
      df_q_beta_(std::max(0.01f, opts.df_q_beta)) {
    if (cfg_.num_hidden_layers != kLayers || cfg_.hidden_size != kH ||
        cfg_.intermediate_size != kI || cfg_.vocab_size != kVocab) {
        throw std::runtime_error("Model config dimensions do not match Muse Glimmer 1.5 30B");
    }

    CUDA_CHECK(cudaStreamCreate(&stream_));
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&sm_count_, cudaDevAttrMultiProcessorCount, dev));

    if (opts.dflash2_dir.empty() || !df_.load(opts.dflash2_dir)) {
        throw std::runtime_error("Failed to load DFlash-2 drafter from: " + opts.dflash2_dir);
    }

    dev_alloc(d_rope_inv_freq_, 64);
    dev_alloc(d_rope_cs_, static_cast<size_t>(kWideM) * 64);
    double h_inv_freq[64];
    for (int i = 0; i < 64; ++i) {
        h_inv_freq[i] = 1.0 / std::pow(static_cast<double>(cfg_.default_rope_theta),
                                       static_cast<double>(2 * i) / 128.0);
    }
    CUDA_CHECK(cudaMemcpy(d_rope_inv_freq_, h_inv_freq, sizeof(h_inv_freq), cudaMemcpyHostToDevice));

    dev_alloc(d_h_m_, static_cast<size_t>(kWideM) * kH);
    dev_alloc(d_overlay_, overlay_floats());
    dev_alloc(d_xrot_h_, static_cast<size_t>(kMaxVer) * 4 * kH);
    dev_alloc(d_xq_wide_, static_cast<size_t>(kWideM) * kI);
    dev_alloc(d_xs_wide_, static_cast<size_t>(kWideM) * kXsRows);
    dev_alloc(d_toks_, kWideM);
    dev_alloc(d_pos_, 1);
    dev_alloc(d_df_pos_, 1);
    dev_alloc(d_valid_, 1);
    dev_alloc(d_df_valid_, 1);
    dev_alloc(d_am_v_, static_cast<size_t>(kMaxVer) * kSampleTiles);
    dev_alloc(d_am_i_, static_cast<size_t>(kMaxVer) * kSampleTiles);
    dev_alloc(d_pred_id_, kMaxVer);
    dev_alloc(d_tk_v_, static_cast<size_t>(kDfSlots) * kDfTop);
    dev_alloc(d_tk_i_, static_cast<size_t>(kDfSlots) * kDfTop);
    dev_alloc(d_hist_, static_cast<size_t>(kMaxVer) * kCandBins);
    dev_alloc(d_cand_, kMaxVer);
    dev_alloc(d_last_, kVocab);
    dev_alloc(d_df_toks_, kMaxVer);
    dev_alloc(d_tree_, 1);
    dev_alloc(d_row_map_, kTreeDepth);
    dev_alloc(d_draft_, 1);
    dev_alloc(d_img_ptr_, 1);
    bind_overlay();

    dev_alloc(d_taps_m_, std::max(static_cast<size_t>(kMaxVer) * kDfTapDim,
                                  static_cast<size_t>(kWideM) * kDfH));
    if (!df_.bind_scratch(d_overlay_, ov_front_, weights_.embed_tokens_host, sm_count_)) {
        throw std::runtime_error("Failed to bind DFlash-2 scratch inside engine overlay");
    }

    CUDA_CHECK(cudaHostAlloc(&h_pred_id_, kMaxVer * sizeof(int32_t), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_draft_, sizeof(DraftHostOut), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_linear_, sizeof(SpecTree), cudaHostAllocDefault));
    h_linear_->set_linear();
    CUDA_CHECK(cudaHostAlloc(&h_cand_, kMaxVer * sizeof(SamplingCand), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_row_, kVocab * sizeof(float), cudaHostAllocDefault));

    auto compute_available_for_kv = [&]() -> size_t {
        size_t free_b = 0;
        size_t total_b = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
        const size_t avail_free = (free_b > kDesktopSafetyBytes + kGraphReserveBytes)
            ? (free_b - kDesktopSafetyBytes - kGraphReserveBytes)
            : 0;
        const size_t proc_b = query_process_vram_bytes();
        if (proc_b > 0 && opts.vram_limit_bytes > 0) {
            const size_t avail_proc = (opts.vram_limit_bytes > proc_b + kGraphReserveBytes)
                ? (opts.vram_limit_bytes - proc_b - kGraphReserveBytes)
                : 0;
            return std::min(avail_free, avail_proc);
        }
        return avail_free;
    };

    if (!kernels::build_draft_lmq(df_lmq_, weights_.lm_head.view(), kH, lm_head_n_, stream_)) {
        throw std::runtime_error("Failed to build 1-bit draft lm_head screening matrix");
    }
    std::printf("[DraftLmQ] Built 1-bit draft lm_head (%.2f MiB VRAM, rescore=%d blocks)\n",
                static_cast<double>(df_lmq_.vram_bytes) / (1024.0 * 1024.0), df_lm_rescore_);

    const size_t kv_budget = compute_available_for_kv();
    kv_.init(max_seq_, kv_budget, opts.forced_dev_ctx);

    set_linear_tree();
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    capture_graphs();

    std::printf("[Engine] Ready: max_seq=%d | kv_dev_ctx=%d (KV VRAM=%.2f MiB, Host=%.2f MiB) | "
                "dflash2=ON (width=%d, df_lm=1b, rescore=%d) | scratch=%.2f MiB (overlay=%.2f MiB)\n",
                max_seq_, kv_.dev_ctx,
                static_cast<double>(kv_.vram_bytes) / (1024.0 * 1024.0),
                static_cast<double>(kv_.host_bytes) / (1024.0 * 1024.0),
                kMaxVer, df_lm_rescore_,
                static_cast<double>(scratch_bytes_) / (1024.0 * 1024.0),
                static_cast<double>(idle_overlay_bytes()) / (1024.0 * 1024.0));
}

MuseGlimmerEngine::~MuseGlimmerEngine() {
    if (stream_) cudaStreamSynchronize(stream_);
    destroy_graphs();
    df_lmq_.free_all();
    kv_.free_all();
    df_.free_all();
    for (void* p : scratch_allocs_) cudaFree(p);
    scratch_allocs_.clear();
    if (h_img_embs_pin_) cudaFreeHost(h_img_embs_pin_);
    if (h_pred_id_) cudaFreeHost(h_pred_id_);
    if (h_draft_) cudaFreeHost(h_draft_);
    if (h_linear_) cudaFreeHost(h_linear_);
    if (h_cand_) cudaFreeHost(h_cand_);
    if (h_row_) cudaFreeHost(h_row_);
    if (ev_stage_free_) cudaEventDestroy(ev_stage_free_);
    if (ev_stage_full_) cudaEventDestroy(ev_stage_full_);
    if (cold_stream_) cudaStreamDestroy(cold_stream_);
    if (stream_) cudaStreamDestroy(stream_);
}

void MuseGlimmerEngine::destroy_graphs() {
    auto kill_pass = [](Pass& p) {
        for (int r = 0; r < kNumRange; ++r) {
            if (p.ex[r]) {
                cudaGraphExecDestroy(p.ex[r]);
                p.ex[r] = nullptr;
            }
        }
    };
    kill_pass(ex_step1_);
    for (int i = 0; i < kNumVer; ++i) kill_pass(ex_ver_[i]);
    kill_pass(ex_wide_);
    kill_pass(ex_wide_tap_);
    if (ex_df_draft_) { cudaGraphExecDestroy(ex_df_draft_); ex_df_draft_ = nullptr; }
    for (int i = 0; i < kNumCtx; ++i) {
        if (ex_df_ctx_[i]) { cudaGraphExecDestroy(ex_df_ctx_[i]); ex_df_ctx_[i] = nullptr; }
    }
}

void MuseGlimmerEngine::print_vram_summary(const char* label) const {
    print_vram_report(label, weights_bytes(), drafter_bytes(), kv_bytes(), scratch_bytes());
}

VisionScratchPools MuseGlimmerEngine::vision_scratch_pools() const {
    VisionScratchPools p;
    p.overlay_ptr = d_overlay_;
    p.overlay_bytes = overlay_floats() * sizeof(float);
    p.stage_ptr = kv_.d_stage;
    p.stage_bytes = kv_.host_bytes / kFullLayers;
    p.aux0_ptr = d_h_m_;
    p.aux0_bytes = static_cast<size_t>(kWideM) * kH * sizeof(float);
    p.aux1_ptr = d_xq_wide_;
    p.aux1_bytes = static_cast<size_t>(kWideM) * kI * sizeof(int8_t);
    return p;
}

void MuseGlimmerEngine::set_committed_len(int len) {
    pos_ = len;
    round_queued_ = false;
    CUDA_CHECK(cudaMemcpyAsync(d_pos_, &pos_, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    set_linear_tree();
}

void MuseGlimmerEngine::reset_kv() {
    pos_ = 0;
    round_queued_ = false;
    CUDA_CHECK(cudaMemcpyAsync(d_pos_, &pos_, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    set_linear_tree();
    kv_.clear_swa(stream_);
    df_.set_min_pos(0, stream_);
    CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void MuseGlimmerEngine::export_df_kv(uint8_t* dst, cudaStream_t stream) const {
    df_.export_kv_rings(dst, stream);
}

void MuseGlimmerEngine::import_df_kv(const uint8_t* src, int min_pos, cudaStream_t stream) {
    df_.import_kv_rings(src, min_pos, stream);
}

void MuseGlimmerEngine::set_df_min_pos(int min_pos) {
    df_.set_min_pos(min_pos, stream_);
}

void MuseGlimmerEngine::set_linear_tree() {
    CUDA_CHECK(cudaMemcpyAsync(d_tree_, h_linear_, sizeof(SpecTree), cudaMemcpyHostToDevice, stream_));
}

void MuseGlimmerEngine::ensure_img_embs_capacity(size_t need_rows) {
    if (need_rows <= img_embs_cap_rows_) return;
    const size_t new_cap = std::max(need_rows, std::max<size_t>(2048, img_embs_cap_rows_ * 2));
    uint16_t* new_h = nullptr;
    CUDA_CHECK(cudaHostAlloc(&new_h, new_cap * kH * sizeof(uint16_t), cudaHostAllocMapped | cudaHostAllocPortable));
    if (h_img_embs_pin_) cudaFreeHost(h_img_embs_pin_);
    h_img_embs_pin_ = new_h;
    void* dp = nullptr;
    CUDA_CHECK(cudaHostGetDevicePointer(&dp, h_img_embs_pin_, 0));
    d_img_embs_mapped_ = static_cast<const uint16_t*>(dp);
    img_embs_cap_rows_ = new_cap;
    CUDA_CHECK(cudaMemcpyAsync(d_img_ptr_, &d_img_embs_mapped_, sizeof(const uint16_t*), cudaMemcpyHostToDevice, stream_));
}

void MuseGlimmerEngine::stage_layer(int full_idx) {
    if (capture_range_ != kCold || full_idx >= kFullLayers) return;
    CUDA_CHECK(cudaEventRecord(ev_stage_free_, stream_));
    CUDA_CHECK(cudaStreamWaitEvent(cold_stream_, ev_stage_free_, 0));
    kv::launch_kv_stage_layer(kv_.full_layer(full_idx), d_pos_, cold_stream_);
    CUDA_CHECK(cudaEventRecord(ev_stage_full_, cold_stream_));
}

void MuseGlimmerEngine::wait_stage(int layer) {
    if (capture_range_ == kCold && kv::is_full_layer(layer)) {
        CUDA_CHECK(cudaStreamWaitEvent(stream_, ev_stage_full_, 0));
    }
}

template <int M, int N_ROT>
void MuseGlimmerEngine::step_residual(
    const Exl3Linear* sub,
    const float* post_w,
    int tap_slot,
    const float* pre_w,
    const Exl3Linear* const (&next)[N_ROT]
) {
    kernels::ResidualStepArgs a{};
    a.h = d_h_m_;
    a.rows = M;
    a.taps = tap_slot >= 0 ? d_taps_m_ : nullptr;
    a.tap_slot = tap_slot;
    a.pre_w = pre_w;
    for (int i = 0; i < N_ROT; ++i) {
        a.suh[i] = next[i]->suh;
        a.rot[i] = xrot_slot<M>(i);
    }
    if (sub) {
        a.part = d_part_;
        a.svh = sub->svh;
        a.post_w = post_w;
        a.split = split_sub();
        kernels::launch_residual_step(a, N_ROT, true, false, stream_);
    } else {
        kernels::launch_residual_step(a, N_ROT, false, false, stream_);
    }
}

template <int M>
void MuseGlimmerEngine::step_qkvg(const LayerWeights& ly) {
    const int sp = split_attn();
    const size_t n = static_cast<size_t>(sp) * M;
    kernels::Exl3Batch<4> b;
    b.add(ly.q_proj.view(), xrot_slot<M>(0), d_part_, kH, kQDim, sp);
    b.add(ly.k_proj.view(), xrot_slot<M>(1), d_part_ + n * kQDim, kH, kKvDim, sp);
    b.add(ly.v_proj.view(), xrot_slot<M>(2), d_part_ + n * (kQDim + kKvDim), kH, kKvDim, sp);
    b.add(ly.attn_gate_proj.view(), xrot_slot<M>(3), d_part_ + n * (kQDim + 2 * kKvDim), kH, kQDim, sp);
    kernels::launch_exl3_batch4(stream_, b, M, false);
}

template <int M>
void MuseGlimmerEngine::step_prep(int l, const LayerWeights& ly) {
    const int sp = split_attn();
    const size_t n = static_cast<size_t>(sp) * M;
    kernels::QkvPrepArgs a{};
    a.pq = d_part_;
    a.pk = d_part_ + n * kQDim;
    a.pv = d_part_ + n * (kQDim + kKvDim);
    a.svq = ly.q_proj.svh;
    a.svk = ly.k_proj.svh;
    a.svv = ly.v_proj.svh;
    a.split = sp;
    a.rows = M;
    a.q_out = d_q_m_;
    a.d_pos = d_pos_;
    a.tree = d_tree_;
    a.d_rope_cs = d_rope_cs_;
    if (kv::is_full_layer(l)) {
        a.full = kv_.full_layer(kv::full_layer_idx(l));
        kernels::launch_qkv_prep(a, true, stream_);
    } else {
        const size_t off = static_cast<size_t>(kv::swa_layer_idx(l)) * kv::kSwaRing * kKvHeads * kHeadDim;
        a.swa_k = kv_.d_swa_k + off;
        a.swa_v = kv_.d_swa_v + off;
        a.ring = kv::kSwaRing;
        kernels::launch_qkv_prep(a, false, stream_);
    }
}

template <int M>
void MuseGlimmerEngine::step_attn(int l) {
    const bool is_full = kv::is_full_layer(l);
    kernels::AttnTcArgs a{};
    a.q = d_q_m_;
    a.part_o = d_part_o_;
    a.part_ml = d_part_ml_;
    a.d_pos = d_pos_;
    a.tree = d_tree_;
    a.rows = M;
    a.splits = is_full ? kv::kTcSplits : kv::kSwaTcSplits;
    if (is_full) {
        a.full = kv_.full_layer(kv::full_layer_idx(l));
    } else {
        const size_t off = static_cast<size_t>(kv::swa_layer_idx(l)) * kv::kSwaRing * kKvHeads * kHeadDim;
        a.swa_k = kv_.d_swa_k + off;
        a.swa_v = kv_.d_swa_v + off;
    }
    kernels::launch_attn_tc(a, is_full, false, stream_);
}

template <int M>
void MuseGlimmerEngine::step_gate_rot(int l, const LayerWeights& ly) {
    const int sp = split_attn();
    const int asp = kv::is_full_layer(l) ? kv::kTcSplits : kv::kSwaTcSplits;
    kernels::launch_attn_merge_gate_rot_f16(
        d_part_o_, d_part_ml_, d_part_ + static_cast<size_t>(sp) * M * (kQDim + 2 * kKvDim),
        ly.attn_gate_proj.svh, ly.o_proj.suh, d_xrot_h_, asp, asp, sp, M, stream_);
}

template <int M>
void MuseGlimmerEngine::step_sub(const Exl3Linear& w, int K) {
    kernels::Exl3Batch<4> b;
    b.add(w.view(), d_xrot_h_, d_part_, K, kH, split_sub());
    kernels::launch_exl3_batch4(stream_, b, M, false);
}

template <int M>
void MuseGlimmerEngine::step_gate_up(const LayerWeights& ly) {
    const int sp = split_gu();
    kernels::Exl3Batch<4> b;
    b.add(ly.mlp_gate_proj.view(), xrot_slot<M>(0), d_part_, kH, kI, sp);
    b.add(ly.mlp_up_proj.view(), xrot_slot<M>(1), d_part_ + static_cast<size_t>(sp) * M * kI, kH, kI, sp);
    kernels::launch_exl3_batch4(stream_, b, M, false);
}

template <int M>
void MuseGlimmerEngine::step_swiglu(const LayerWeights& ly) {
    const int sp = split_gu();
    kernels::launch_swiglu_part_rot_f16(
        d_part_, d_part_ + static_cast<size_t>(sp) * M * kI,
        ly.mlp_gate_proj.svh, ly.mlp_up_proj.svh, ly.mlp_down_proj.suh,
        d_xrot_h_, sp, M, stream_);
}

template <int M>
void MuseGlimmerEngine::record_forward_m() {
    kernels::launch_embed_norm(weights_.embed_tokens_dev, d_toks_, d_h_m_, M, nullptr, d_img_ptr_, stream_);
    kernels::launch_precompute_rope_cs(d_rope_inv_freq_, d_rope_cs_, d_pos_, d_tree_, nullptr, M, stream_);
    stage_layer(0);

    const Exl3Linear* prev = nullptr;
    const float* prev_norm = nullptr;
    for (int l = 0; l < kLayers; ++l) {
        const LayerWeights& ly = weights_.layers[l];
        step_residual<M, 4>(
            prev, prev_norm, tap_slot_of(l), ly.input_ln,
            {&ly.q_proj, &ly.k_proj, &ly.v_proj, &ly.attn_gate_proj});
        step_qkvg<M>(ly);
        wait_stage(l);
        step_prep<M>(l, ly);
        step_attn<M>(l);
        if (kv::is_full_layer(l)) stage_layer(kv::full_layer_idx(l) + 1);
        step_gate_rot<M>(l, ly);
        step_sub<M>(ly.o_proj, kQDim);
        step_residual<M, 2>(&ly.o_proj, ly.post_attn_ln, -1, ly.pre_ffn_ln, {&ly.mlp_gate_proj, &ly.mlp_up_proj});
        step_gate_up<M>(ly);
        step_swiglu<M>(ly);
        step_sub<M>(ly.mlp_down_proj, kI);
        prev = &ly.mlp_down_proj;
        prev_norm = ly.post_ffn_ln;
    }
    step_residual<M, 1>(prev, prev_norm, -1, weights_.final_norm, {&weights_.lm_head});
    kernels::launch_exl3_mma_fused(
        stream_, weights_.lm_head.view(), d_xrot_h_, d_logits_m_, kH, lm_head_n_, M);
    kernels::launch_argmax_rows(d_logits_m_, lm_head_n_, M, d_am_v_, d_am_i_, d_pred_id_, stream_);
    kernels::launch_add_pos(d_pos_, nullptr, M, stream_);
}

template <int N_ROT>
void MuseGlimmerEngine::wide_residual(
    const Exl3Linear* sub,
    int split,
    const float* post_w,
    const float* pre_w,
    const Exl3Linear* const (&next)[N_ROT]
) {
    kernels::ResidualStepArgs a{};
    a.h = d_h_m_;
    a.rows = kWideM;
    a.pre_w = pre_w;
    a.valid_rows = d_valid_;
    for (int i = 0; i < N_ROT; ++i) {
        a.suh[i] = next[i]->suh;
        a.xq[i] = (N_ROT == 4) ? wide_x4(i) : (d_xq_wide_ + static_cast<size_t>(i) * kWideM * kH);
        a.xs[i] = wide_xs(i);
    }
    if (sub) {
        a.part = d_overlay_;
        a.svh = sub->svh;
        a.post_w = post_w;
        a.split = split;
        kernels::launch_residual_step(a, N_ROT, true, true, stream_);
    } else {
        kernels::launch_residual_step(a, N_ROT, false, true, stream_);
    }
}

void MuseGlimmerEngine::wide_qkvg(const LayerWeights& ly) {
    kernels::WideBatch<4> b;
    b.valid_rows = d_valid_;
    b.add(ly.q_proj.view(), wide_x4(0), wide_xs(0), ovw(kOvQkv), kH, kQDim, 1);
    b.add(ly.k_proj.view(), wide_x4(1), wide_xs(1), ovw(kOvQkv + kQDim), kH, kKvDim, 1);
    b.add(ly.v_proj.view(), wide_x4(2), wide_xs(2), ovw(kOvQkv + kQDim + kKvDim), kH, kKvDim, 1);
    b.add(ly.attn_gate_proj.view(), wide_x4(3), wide_xs(3), ovw(kOvGate), kH, kQDim, 1);
    kernels::launch_exl3_wide_batch4(stream_, b);
}

void MuseGlimmerEngine::wide_prep(int l, const LayerWeights& ly) {
    kernels::QkvPrepArgs a{};
    a.pq = ovw(kOvQkv);
    a.pk = ovw(kOvQkv + kQDim);
    a.pv = ovw(kOvQkv + kQDim + kKvDim);
    a.svq = ly.q_proj.svh;
    a.svk = ly.k_proj.svh;
    a.svv = ly.v_proj.svh;
    a.split = 1;
    a.rows = kWideM;
    a.q_out = ovw(kOvQ);
    a.d_pos = d_pos_;
    a.valid_rows = d_valid_;
    a.d_rope_cs = d_rope_cs_;
    if (kv::is_full_layer(l)) {
        a.full = kv_.full_layer(kv::full_layer_idx(l));
        kernels::launch_qkv_prep(a, true, stream_);
    } else {
        const size_t off = static_cast<size_t>(kv::swa_layer_idx(l)) * kv::kSwaRing * kKvHeads * kHeadDim;
        a.swa_k = kv_.d_swa_k + off;
        a.swa_v = kv_.d_swa_v + off;
        a.ring = kv::kSwaRing;
        kernels::launch_qkv_prep(a, false, stream_);
    }
}

void MuseGlimmerEngine::wide_attn(int l) {
    const bool is_full = kv::is_full_layer(l);
    float* po = ovw(kOvQkv);
    kernels::AttnTcArgs a{};
    a.q = ovw(kOvQ);
    a.part_o = po;
    a.part_ml = po + static_cast<size_t>(kWideM) * kHeads * kv::kWideSplits * kHeadDim;
    a.d_pos = d_pos_;
    a.valid_rows = d_valid_;
    a.rows = kWideM;
    a.splits = kv::kWideSplits;
    if (is_full) {
        a.full = kv_.full_layer(kv::full_layer_idx(l));
    } else {
        const size_t off = static_cast<size_t>(kv::swa_layer_idx(l)) * kv::kSwaRing * kKvHeads * kHeadDim;
        a.swa_k = kv_.d_swa_k + off;
        a.swa_v = kv_.d_swa_v + off;
    }
    kernels::launch_attn_tc(a, is_full, true, stream_);
}

void MuseGlimmerEngine::wide_gate_rot(const LayerWeights& ly) {
    const float* po = ovw(kOvQkv);
    kernels::launch_attn_merge_gate_rot_q8(
        po, po + static_cast<size_t>(kWideM) * kHeads * kv::kWideSplits * kHeadDim,
        ovw(kOvGate), ly.attn_gate_proj.svh, ly.o_proj.suh,
        d_xq_wide_, d_xs_wide_, kv::kWideSplits, 1, d_valid_, stream_);
}

void MuseGlimmerEngine::wide_o(const LayerWeights& ly) {
    kernels::WideBatch<4> b;
    b.valid_rows = d_valid_;
    b.add(ly.o_proj.view(), d_xq_wide_, d_xs_wide_, d_overlay_, kQDim, kH, kWideSplitO);
    kernels::launch_exl3_wide_batch4(stream_, b);
}

void MuseGlimmerEngine::wide_gate_up(const LayerWeights& ly) {
    half* part = reinterpret_cast<half*>(d_overlay_);
    kernels::WideBatch<4> b;
    b.valid_rows = d_valid_;
    b.add(ly.mlp_gate_proj.view(), d_xq_wide_, wide_xs(0), part, kH, kI, 1, true);
    b.add(ly.mlp_up_proj.view(), d_xq_wide_ + static_cast<size_t>(kWideM) * kH, wide_xs(1),
          part + static_cast<size_t>(kWideM) * kI, kH, kI, 1, true);
    kernels::launch_exl3_wide_batch4(stream_, b);
}

void MuseGlimmerEngine::wide_swiglu(const LayerWeights& ly) {
    const half* part = reinterpret_cast<const half*>(d_overlay_);
    kernels::launch_swiglu_rot_q8(
        part, part + static_cast<size_t>(kWideM) * kI,
        wide_xs(0) + static_cast<size_t>(26) * kWideM,
        wide_xs(1) + static_cast<size_t>(26) * kWideM,
        ly.mlp_gate_proj.svh, ly.mlp_up_proj.svh, ly.mlp_down_proj.suh,
        d_xq_wide_, wide_xs(2), d_valid_, stream_);
}

void MuseGlimmerEngine::wide_down(const LayerWeights& ly) {
    kernels::WideBatch<4> b;
    b.valid_rows = d_valid_;
    b.add(ly.mlp_down_proj.view(), d_xq_wide_, wide_xs(2), d_overlay_, kI, kH, kWideSplitDown);
    kernels::launch_exl3_wide_batch4(stream_, b);
}

template <bool DO_TAPS>
void MuseGlimmerEngine::record_wide_prefill() {
    kernels::launch_embed_norm(weights_.embed_tokens_dev, d_toks_, d_h_m_, kWideM, d_valid_, d_img_ptr_, stream_);
    kernels::launch_precompute_rope_cs(d_rope_inv_freq_, d_rope_cs_, d_pos_, nullptr, d_valid_, kWideM, stream_);
    stage_layer(0);

    const Exl3Linear* prev = nullptr;
    const float* prev_norm = nullptr;
    for (int l = 0; l < kLayers; ++l) {
        const LayerWeights& ly = weights_.layers[l];
        wide_residual<4>(
            prev, kWideSplitDown, prev_norm, ly.input_ln,
            {&ly.q_proj, &ly.k_proj, &ly.v_proj, &ly.attn_gate_proj});
        if constexpr (DO_TAPS) {
            const int slot = tap_slot_of(l);
            if (slot >= 0) {
                df_.record_tap_wide(stream_, d_h_m_, slot, d_xq_wide_, wide_xs(4), d_taps_m_, d_valid_);
            }
        }
        wide_qkvg(ly);
        wait_stage(l);
        wide_prep(l, ly);
        if (l == kLayers - 1) break;
        wide_attn(l);
        if (kv::is_full_layer(l)) stage_layer(kv::full_layer_idx(l) + 1);
        wide_gate_rot(ly);
        wide_o(ly);
        wide_residual<2>(&ly.o_proj, kWideSplitO, ly.post_attn_ln, ly.pre_ffn_ln, {&ly.mlp_gate_proj, &ly.mlp_up_proj});
        wide_gate_up(ly);
        wide_swiglu(ly);
        wide_down(ly);
        prev = &ly.mlp_down_proj;
        prev_norm = ly.post_ffn_ln;
    }
    if constexpr (DO_TAPS) {
        df_.record_context_wide(stream_, d_taps_m_, d_overlay_, d_xs_wide_, d_pos_, d_valid_, d_rope_inv_freq_);
    }
    kernels::launch_add_pos(d_pos_, d_valid_, 0, stream_);
}

cudaGraphExec_t MuseGlimmerEngine::capture(const std::function<void()>& fn) {
    StreamCaptureGuard guard(stream_);
    fn();
    cudaGraph_t g = guard.finish();
    cudaGraphExec_t ex = nullptr;
    CUDA_CHECK(cudaGraphInstantiate(&ex, g, nullptr, nullptr, 0));
    cudaGraphDestroy(g);
    return ex;
}

cudaGraphExec_t MuseGlimmerEngine::get_graph(Pass& p, Range r) {
    if (p.ex[r]) return p.ex[r];
    if (r == kCold && !cold_stream_) {
        CUDA_CHECK(cudaStreamCreate(&cold_stream_));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_stage_free_, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_stage_full_, cudaEventDisableTiming));
    }
    capture_range_ = r;
    p.ex[r] = capture(p.record);
    capture_range_ = kHot;
    return p.ex[r];
}

void MuseGlimmerEngine::launch_pass(Pass& p, int at, int rows) {
    const Range r = (at + rows > kv_.dev_ctx) ? kCold : kHot;
    CUDA_CHECK(cudaGraphLaunch(get_graph(p, r), stream_));
}

void MuseGlimmerEngine::record_df_block() {
    df_.record_block(
        stream_, weights_.embed_tokens_dev, d_df_toks_, d_df_pos_, d_rope_inv_freq_,
        weights_.lm_head.suh, reinterpret_cast<int8_t*>(d_xrot_h_), d_xs_wide_);
}

void MuseGlimmerEngine::record_df_head() {
    kernels::launch_draft_lmq_screen_rescore(
        stream_, df_lmq_, weights_.lm_head.view(),
        reinterpret_cast<const int8_t*>(d_xrot_h_), d_xs_wide_,
        d_logits_m_, d_tk_v_, d_tk_i_, kH, lm_head_n_, df_lm_rescore_);
}

void MuseGlimmerEngine::record_df_select() {
    df_.record_tree(stream_, d_tk_i_, d_tk_v_, d_df_toks_, d_tree_, d_draft_);
}

void MuseGlimmerEngine::launch_df_ctx(int rows) {
    int ci = 0;
    while (ci < kNumCtx - 1 && kCtxWidths[ci] < rows) ++ci;
    CUDA_CHECK(cudaGraphLaunch(ex_df_ctx_[ci], stream_));
}

void MuseGlimmerEngine::capture_graphs() {
    auto define = [&](Pass& p, std::function<void()> record) {
        p.record = std::move(record);
        get_graph(p, kHot);
    };
    define(ex_step1_, [this]() { record_forward_m<1>(); });
    define(ex_ver_[0], [this]() { record_forward_m<2>(); });
    define(ex_ver_[1], [this]() { record_forward_m<8>(); });
    define(ex_ver_[2], [this]() { record_forward_m<16>(); });
    ex_df_draft_ = capture([this]() {
        record_df_block();
        record_df_head();
        record_df_select();
    });
    ex_df_ctx_[0] = capture([this]() {
        df_.record_context(stream_, 4, d_taps_m_, d_df_pos_, d_df_valid_, d_row_map_, d_rope_inv_freq_);
    });
    ex_df_ctx_[1] = capture([this]() {
        df_.record_context(stream_, 8, d_taps_m_, d_df_pos_, d_df_valid_, d_row_map_, d_rope_inv_freq_);
    });
    ex_df_ctx_[2] = capture([this]() {
        df_.record_context(stream_, 16, d_taps_m_, d_df_pos_, d_df_valid_, d_row_map_, d_rope_inv_freq_);
    });
    define(ex_wide_tap_, [this]() { record_wide_prefill<true>(); });
    define(ex_wide_, [this]() { record_wide_prefill<false>(); });
}

int32_t MuseGlimmerEngine::prefill(
    const std::vector<int32_t>& tokens,
    const std::vector<ImageSpan>& image_spans,
    const std::function<bool()>& should_cancel
) {
    if (tokens.empty()) return -1;
    const int n_suf = static_cast<int>(tokens.size());
    if (pos_ + n_suf > max_seq_) {
        throw std::runtime_error("Prefill exceeds max_seq=" + std::to_string(max_seq_));
    }
    round_queued_ = false;

    std::vector<int32_t> exec_toks = tokens;
    if (!image_spans.empty()) {
        size_t total_img_rows = 0;
        for (const auto& sp : image_spans) total_img_rows += static_cast<size_t>(sp.n_tokens);
        ensure_img_embs_capacity(total_img_rows);
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        size_t cursor = 0;
        for (const auto& sp : image_spans) {
            if (!sp.embd_bf16 || sp.n_tokens <= 0) continue;
            std::memcpy(
                h_img_embs_pin_ + cursor * kH,
                sp.embd_bf16,
                static_cast<size_t>(sp.n_tokens) * kH * sizeof(uint16_t));
            for (int i = 0; i < sp.n_tokens; ++i) {
                const int ti = sp.token_offset + i;
                if (ti >= 0 && ti < n_suf) {
                    exec_toks[ti] = -static_cast<int32_t>(cursor + static_cast<size_t>(i) + 1);
                }
            }
            cursor += static_cast<size_t>(sp.n_tokens);
        }
    }

    const int total_after = pos_ + n_suf;
    const int target_warm = std::max(0, total_after - kDfWindow);
    if (pos_ == 0 || target_warm > pos_) {
        df_.set_min_pos(target_warm, stream_);
    }

    auto count_small_steps = [](int n) -> int {
        int c = 0;
        while (n > 0) {
            if (n >= 16) n -= 16;
            else if (n >= 8) n -= 8;
            else if (n >= 2) n -= 2;
            else n -= 1;
            ++c;
        }
        return c;
    };

    int si = 0;
    while (si < n_suf) {
        const int left = n_suf - si;
        if (count_small_steps(left) <= 2) break;
        if (should_cancel && should_cancel()) {
            reset_kv();
            return -2;
        }
        constexpr int kTailKeep = 2;
        const int n = (left > kWideM) ? kWideM : (left - kTailKeep);
        if (n <= 0) break;
        CUDA_CHECK(cudaMemcpyAsync(d_toks_, &exec_toks[si], static_cast<size_t>(n) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(d_valid_, &n, sizeof(int), cudaMemcpyHostToDevice, stream_));
        const bool need_tap = (pos_ + n > target_warm);
        launch_pass(need_tap ? ex_wide_tap_ : ex_wide_, pos_, n);
        si += n;
        pos_ += n;
    }

    if (should_cancel && should_cancel()) {
        reset_kv();
        return -2;
    }

    int32_t next_tok = 0;
    while (si < n_suf) {
        const int rem = n_suf - si;
        const int p0 = pos_;
        int step_m = 1;
        Pass* pass = &ex_step1_;
        if (rem >= 16) { step_m = 16; pass = &ex_ver_[2]; }
        else if (rem >= 8) { step_m = 8; pass = &ex_ver_[1]; }
        else if (rem >= 2) { step_m = 2; pass = &ex_ver_[0]; }
        CUDA_CHECK(cudaMemcpyAsync(d_toks_, &exec_toks[si], static_cast<size_t>(step_m) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream_));
        set_linear_tree();
        launch_pass(*pass, p0, step_m);
        SpecPath sp;
        sp.n = step_m;
        for (int k = 0; k < step_m; ++k) sp.node[k] = static_cast<uint8_t>(k);
        kernels::launch_commit_round(d_pos_, p0 + step_m, d_df_pos_, p0, d_df_valid_, d_row_map_, sp, stream_);
        launch_df_ctx(step_m);
        const bool is_last = (si + step_m == n_suf);
        if (is_last) {
            CUDA_CHECK(cudaMemcpyAsync(h_pred_id_, d_pred_id_, static_cast<size_t>(step_m) * sizeof(int32_t),
                                       cudaMemcpyDeviceToHost, stream_));
            if (step_m > 1) {
                CUDA_CHECK(cudaMemcpyAsync(
                    d_logits_m_, d_logits_m_ + static_cast<size_t>(step_m - 1) * lm_head_n_,
                    static_cast<size_t>(kVocab) * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
            }
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            next_tok = h_pred_id_[step_m - 1];
        }
        pos_ = p0 + step_m;
        si += step_m;
    }
    return next_tok;
}

void MuseGlimmerEngine::reset_penalty_history() {
    CUDA_CHECK(cudaMemsetAsync(d_last_, 0, static_cast<size_t>(kVocab) * sizeof(int), stream_));
}

void MuseGlimmerEngine::queue_choice(
    int rows,
    bool stochastic,
    bool use_gpu_penalties,
    float temp,
    float rep_pen,
    float pres_pen,
    float freq_pen
) {
    if (use_gpu_penalties) {
        kernels::launch_penalize_rows(
            d_logits_m_, d_last_, d_toks_, d_tree_, rep_pen, pres_pen, freq_pen, lm_head_n_, rows, stream_);
    }
    if (stochastic) {
        kernels::launch_cand_extract(
            d_logits_m_, lm_head_n_, rows, 1.0f / std::max(temp, 1e-6f), d_hist_, d_cand_, stream_);
        CUDA_CHECK(cudaMemcpyAsync(h_cand_, d_cand_, static_cast<size_t>(rows) * sizeof(SamplingCand),
                                   cudaMemcpyDeviceToHost, stream_));
        return;
    }
    if (use_gpu_penalties) {
        kernels::launch_argmax_rows(d_logits_m_, lm_head_n_, rows, d_am_v_, d_am_i_, d_pred_id_, stream_);
    }
    CUDA_CHECK(cudaMemcpyAsync(h_pred_id_, d_pred_id_, static_cast<size_t>(rows) * sizeof(int32_t),
                               cudaMemcpyDeviceToHost, stream_));
}

void MuseGlimmerEngine::queue_dflash_round(
    int32_t tok0,
    int p0,
    const DraftControl& ctl,
    bool stochastic,
    bool use_gpu_penalties,
    float temp,
    float rep_pen,
    float pres_pen,
    float freq_pen
) {
    kernels::launch_begin_draft(d_df_toks_, tok0, d_df_pos_, p0, df_.d_ctl(), ctl, stream_);
    CUDA_CHECK(cudaGraphLaunch(ex_df_draft_, stream_));
    CUDA_CHECK(cudaMemcpyAsync(h_draft_, d_draft_, sizeof(DraftHostOut), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_toks_, d_df_toks_, static_cast<size_t>(kMaxVer) * sizeof(int32_t),
                               cudaMemcpyDeviceToDevice, stream_));
    launch_pass(ex_ver_[2], p0, kMaxVer);
    queue_choice(kMaxVer, stochastic, use_gpu_penalties, temp, rep_pen, pres_pen, freq_pen);
    round_queued_ = true;
    queued_verbatim_ = false;
    queued_tok_ = tok0;
    queued_pos_ = p0;
}

void MuseGlimmerEngine::queue_verbatim_round(
    const int32_t* toks,
    int p0,
    bool use_gpu_penalties,
    float rep_pen,
    float pres_pen,
    float freq_pen
) {
    for (int i = 0; i < kMaxVer; ++i) {
        h_draft_->toks[i] = toks[i];
        h_draft_->prob[i] = 1.0f;
        h_draft_->pick[i] = 0;
    }
    h_draft_->tree = *h_linear_;
    CUDA_CHECK(cudaMemcpyAsync(d_toks_, toks, static_cast<size_t>(kMaxVer) * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream_));
    set_linear_tree();
    launch_pass(ex_ver_[2], p0, kMaxVer);
    queue_choice(kMaxVer, false, use_gpu_penalties, 0.0f, rep_pen, pres_pen, freq_pen);
    round_queued_ = true;
    queued_verbatim_ = true;
    queued_tok_ = toks[0];
    queued_pos_ = p0;
}

void MuseGlimmerEngine::commit_spec_round(int p0, const SpecPath& path, bool moved, bool record_penalties) {
    pos_ = p0 + path.n;
    if (moved) {
        kv::launch_kv_compact(kv_, path, p0, stream_);
    }
    kernels::launch_commit_round(d_pos_, pos_, d_df_pos_, p0, d_df_valid_, d_row_map_, path, stream_);
    launch_df_ctx(path.n);
    if (record_penalties) {
        kernels::launch_commit_history(d_last_, d_toks_, path, stream_);
    }
}

const float* MuseGlimmerEngine::load_logits_row(int row) {
    CUDA_CHECK(cudaMemcpyAsync(
        h_row_, d_logits_m_ + static_cast<size_t>(row) * lm_head_n_,
        static_cast<size_t>(kVocab) * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    return h_row_;
}

void MuseGlimmerEngine::sync_stream() {
    CUDA_CHECK(cudaStreamSynchronize(stream_));
}

}
