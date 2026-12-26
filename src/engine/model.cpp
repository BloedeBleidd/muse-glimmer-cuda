#include "model.hpp"
#include "../common/cuda_utils.hpp"
#include "../kernels/attention_decode.cuh"
#include "../kernels/attention_prefill.cuh"
#include "../kernels/exl3/exl3_gemm_dispatch.cuh"
#include "../kernels/exl3/igemm_had.cuh"
#include "../kernels/ops.cuh"
#include "../kernels/solospec_lora.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace mge {

namespace {

template <typename T>
T* alloc_from(uint8_t* base, size_t& cursor, size_t count) {
    cursor = align_up(cursor, 256);
    T* ptr = reinterpret_cast<T*>(base + cursor);
    cursor += count * sizeof(T);
    return ptr;
}

constexpr int kQkvgSliceW = 256;
constexpr int kQkvgNumSlices = 16 + 1 + 1 + 16;
constexpr size_t kLayerActUnionBytes = static_cast<size_t>(kMaxUbatch) * 19968 * sizeof(half) * 2;
constexpr size_t kSplitkOBytes = static_cast<size_t>(kMaxSpecRows) * 32 * ops::kMaxSplits * 128 * sizeof(float);
constexpr size_t kSplitkMlBytes = static_cast<size_t>(kMaxSpecRows) * 32 * ops::kMaxSplits * sizeof(float2);
constexpr size_t kWorkUnionBytes = kSplitkOBytes + kSplitkMlBytes;
constexpr size_t kAHadElems = static_cast<size_t>(4) * 64 * 6656;

struct StreamCaptureGuard {
    cudaStream_t stream = nullptr;
    bool active = false;

    explicit StreamCaptureGuard(cudaStream_t s) : stream(s) {
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        active = true;
    }

    cudaGraph_t end() {
        cudaGraph_t graph = nullptr;
        if (active) {
            active = false;
            CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
        }
        return graph;
    }

    ~StreamCaptureGuard() {
        if (active) {
            cudaGraph_t graph = nullptr;
            if (cudaStreamEndCapture(stream, &graph) == cudaSuccess && graph) {
                cudaGraphDestroy(graph);
            }
        }
    }

    StreamCaptureGuard(const StreamCaptureGuard&) = delete;
    StreamCaptureGuard& operator=(const StreamCaptureGuard&) = delete;
};

struct CudaGraphGuard {
    cudaGraph_t graph = nullptr;

    explicit CudaGraphGuard(cudaGraph_t g) : graph(g) {}
    ~CudaGraphGuard() {
        if (graph) {
            (void)cudaGraphDestroy(graph);
        }
    }

    CudaGraphGuard(const CudaGraphGuard&) = delete;
    CudaGraphGuard& operator=(const CudaGraphGuard&) = delete;
};

}

MuseGlimmerEngine::MuseGlimmerEngine(
    const std::string& model_dir,
    int max_seq
)
    : max_seq_(static_cast<int>(align_up(static_cast<size_t>(std::max(max_seq, 64)), kv::kPageSize))),
      max_pages_(max_seq_ / kv::kPageSize) {
    CUDA_CHECK(cudaSetDevice(0));
    CUDA_CHECK(cudaStreamCreate(&stream_));

    cfg_ = MuseGlimmerConfig::load(model_dir + "/config.json");
    exl3::exl3_init(0);
    ops::init_kernel_attrs();
    kv::init_kernel_attrs();
    ops::init_attention_decode_attrs();
    ops::init_attention_prefill_attrs();
    ops::init_solospec_lora_attrs();
    weights_ = load_model_weights(model_dir, cfg_);

    const int H = cfg_.hidden_size;
    const int I = cfg_.intermediate_size;
    const int Q = cfg_.q_dim();
    const int KV = cfg_.kv_dim();
    const int Npad = weights_.lm_head.out_features_padded;
    const int M = kMaxUbatch;

    auto mgm_layer_bytes = [&]() -> size_t {
        size_t b = 0;
        b = align_up(b, 256) + kQkvgNumSlices * sizeof(uint16_t*);
        b = align_up(b, 256) + 4 * sizeof(half*);
        b = align_up(b, 256) + kQkvgNumSlices * sizeof(half*);
        b = align_up(b, 256) + kQkvgNumSlices * sizeof(void*);
        b = align_up(b, 256) + kQkvgNumSlices * sizeof(int);
        b = align_up(b, 256) + kQkvgNumSlices * sizeof(int);
        b = align_up(b, 256) + kQkvgNumSlices * sizeof(int);
        b = align_up(b, 256) + 2 * sizeof(uint16_t*);
        b = align_up(b, 256) + 2 * sizeof(half*);
        b = align_up(b, 256) + 2 * sizeof(half*);
        b = align_up(b, 256) + 2 * sizeof(void*);
        return align_up(b, 256);
    };
    const size_t per_layer_tbl_bytes = mgm_layer_bytes();

    auto reserve = [](size_t& cur, size_t bytes) {
        cur = align_up(cur, 256);
        cur += bytes;
    };
    size_t sz = 0;
    reserve(sz, static_cast<size_t>(M) * H * sizeof(float));
    reserve(sz, static_cast<size_t>(M) * H * sizeof(half));
    reserve(sz, static_cast<size_t>(M) * H * sizeof(float));
    reserve(sz, kAHadElems * sizeof(half));
    reserve(sz, exl3::exl3_locks_bytes());
    reserve(sz, sizeof(DeviceStepParams));
    reserve(sz, ops::kLoraPartialFloats * sizeof(float));
    reserve(sz, static_cast<size_t>(kMaxSpecRows) * ops::kMaxTopK * sizeof(int32_t));
    reserve(sz, static_cast<size_t>(kMaxSpecRows) * ops::kMaxTopK * sizeof(float));
    reserve(sz, static_cast<size_t>(cfg_.num_hidden_layers) * sizeof(int32_t));
    reserve(sz, static_cast<size_t>(cfg_.num_hidden_layers) * sizeof(int32_t));
    reserve(sz, static_cast<size_t>(cfg_.head_dim / 2) * sizeof(double));
    reserve(sz, static_cast<size_t>(M) * (cfg_.head_dim / 2) * sizeof(float2));
    reserve(sz, per_layer_tbl_bytes * cfg_.num_hidden_layers);
    reserve(sz, kLayerActUnionBytes);
    reserve(sz, kWorkUnionBytes);
    scratch_bytes_ = align_up(sz, 256);

    CUDA_CHECK(cudaMalloc(&scratch_pool_, scratch_bytes_));
    uint8_t* base = static_cast<uint8_t*>(scratch_pool_);
    size_t cur = 0;

    x_f32_ = alloc_from<float>(base, cur, static_cast<size_t>(M) * H);
    h_f16_ = alloc_from<half>(base, cur, static_cast<size_t>(M) * H);
    branch_f32_ = alloc_from<float>(base, cur, static_cast<size_t>(M) * H);
    a_had_f16_ = alloc_from<half>(base, cur, kAHadElems);
    exl3_locks_ = alloc_from<int>(base, cur, exl3::exl3_locks_bytes() / sizeof(int));
    d_params_ = alloc_from<DeviceStepParams>(base, cur, 1);
    lora_partial_f32_ = alloc_from<float>(base, cur, ops::kLoraPartialFloats);
    d_topk_ids_ = alloc_from<int32_t>(base, cur, static_cast<size_t>(kMaxSpecRows) * ops::kMaxTopK);
    d_topk_vals_ = alloc_from<float>(base, cur, static_cast<size_t>(kMaxSpecRows) * ops::kMaxTopK);
    d_swa_idx_ = alloc_from<int32_t>(base, cur, cfg_.num_hidden_layers);
    d_global_idx_ = alloc_from<int32_t>(base, cur, cfg_.num_hidden_layers);
    d_rope_inv_freq_ = alloc_from<double>(base, cur, cfg_.head_dim / 2);
    d_rope_cos_sin_ = alloc_from<float2>(base, cur, static_cast<size_t>(M) * (cfg_.head_dim / 2));

    cur = align_up(cur, 256);
    uint8_t* tbl_base = base + cur;
    cur += per_layer_tbl_bytes * cfg_.num_hidden_layers;

    cur = align_up(cur, 256);
    uint8_t* act_base = base + cur;
    cur += kLayerActUnionBytes;

    cur = align_up(cur, 256);
    uint8_t* work_base = base + cur;
    cur += kWorkUnionBytes;

    {
        size_t a = 0;
        embed_stage_bf16_ = alloc_from<__nv_bfloat16>(act_base, a, static_cast<size_t>(M) * H);
    }
    {
        size_t a = 0;
        q_f16_ = alloc_from<half>(act_base, a, static_cast<size_t>(M) * Q);
        k_f16_ = alloc_from<half>(act_base, a, static_cast<size_t>(M) * KV);
        v_f16_ = alloc_from<half>(act_base, a, static_cast<size_t>(M) * KV);
        gate_f16_ = alloc_from<half>(act_base, a, static_cast<size_t>(M) * Q);
        attn_out_f16_ = alloc_from<half>(act_base, a, static_cast<size_t>(M) * Q);
        gated_out_f16_ = alloc_from<half>(act_base, a, static_cast<size_t>(M) * Q);
        if (a > kLayerActUnionBytes) throw std::runtime_error("attention union overflow");
    }
    {
        size_t a = 0;
        mlp_gate_f16_ = alloc_from<half>(act_base, a, static_cast<size_t>(M) * I);
        mlp_up_f16_ = alloc_from<half>(act_base, a, static_cast<size_t>(M) * I);
        if (a > kLayerActUnionBytes) throw std::runtime_error("mlp union overflow");
    }
    {
        size_t a = 0;
        logits_f32_ = alloc_from<float>(act_base, a, static_cast<size_t>(kMaxSpecRows) * Npad);
        if (a > kLayerActUnionBytes) throw std::runtime_error("logits union overflow");
    }

    work_union_ = work_base;
    work_bytes_ = kWorkUnionBytes;
    splitk_partial_o_ = reinterpret_cast<float*>(work_base);
    splitk_partial_ml_ = reinterpret_cast<float2*>(work_base + kSplitkOBytes);

    CUDA_CHECK(cudaMemset(exl3_locks_, 0, exl3::exl3_locks_bytes()));

    std::vector<int32_t> h_swa_idx(cfg_.num_hidden_layers, -1);
    std::vector<int32_t> h_global_idx(cfg_.num_hidden_layers, -1);
    layer_local_idx_.resize(cfg_.num_hidden_layers);
    int swa_c = 0, glob_c = 0;
    for (int i = 0; i < cfg_.num_hidden_layers; ++i) {
        if (cfg_.is_swa[i]) {
            h_swa_idx[i] = swa_c;
            layer_local_idx_[i] = swa_c++;
        } else {
            h_global_idx[i] = glob_c;
            layer_local_idx_[i] = glob_c++;
        }
    }
    if (swa_c != kv::kNumSwaLayers || glob_c != kv::kNumGlobalLayers) {
        throw std::runtime_error("Unexpected SWA/Global layer counts");
    }
    CUDA_CHECK(cudaMemcpy(d_swa_idx_, h_swa_idx.data(), cfg_.num_hidden_layers * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_global_idx_, h_global_idx.data(), cfg_.num_hidden_layers * sizeof(int32_t), cudaMemcpyHostToDevice));

    for (int i = 0; i < cfg_.num_hidden_layers; ++i) {
        if (cfg_.is_swa[i] && cfg_.layer_rope_theta[i] > 0.0f &&
            std::fabs(cfg_.layer_rope_theta[i] - cfg_.default_rope_theta) > 1e-3f) {
            throw std::runtime_error(
                "Heterogeneous per-layer rope_theta is not supported (layer " + std::to_string(i) +
                " has " + std::to_string(cfg_.layer_rope_theta[i]) +
                " vs default " + std::to_string(cfg_.default_rope_theta) + ")");
        }
    }
    std::vector<double> h_inv_freq(cfg_.head_dim / 2);
    for (int i = 0; i < cfg_.head_dim / 2; ++i) {
        const double exp = static_cast<double>(2 * i) / static_cast<double>(cfg_.head_dim);
        h_inv_freq[i] = 1.0 / std::pow(static_cast<double>(cfg_.default_rope_theta), exp);
    }
    CUDA_CHECK(cudaMemcpy(d_rope_inv_freq_, h_inv_freq.data(), h_inv_freq.size() * sizeof(double), cudaMemcpyHostToDevice));

    mgm_tables_.resize(cfg_.num_hidden_layers);
    for (int li = 0; li < cfg_.num_hidden_layers; ++li) {
        const LayerWeights& lw = weights_.layers[li];
        uint8_t* lb = tbl_base + static_cast<size_t>(li) * per_layer_tbl_bytes;
        size_t lc = 0;
        LayerMgmTables& dt = mgm_tables_[li];
        dt.qkvg_b = alloc_from<const uint16_t*>(lb, lc, kQkvgNumSlices);
        dt.qkvg_suh = alloc_from<const half*>(lb, lc, 4);
        dt.qkvg_svh = alloc_from<const half*>(lb, lc, kQkvgNumSlices);
        dt.qkvg_c = alloc_from<void*>(lb, lc, kQkvgNumSlices);
        dt.qkvg_size_n = alloc_from<int>(lb, lc, kQkvgNumSlices);
        dt.qkvg_n_stride = alloc_from<int>(lb, lc, kQkvgNumSlices);
        dt.qkvg_had_src = alloc_from<int>(lb, lc, kQkvgNumSlices);
        dt.mlp_b = alloc_from<const uint16_t*>(lb, lc, 2);
        dt.mlp_suh = alloc_from<const half*>(lb, lc, 2);
        dt.mlp_svh = alloc_from<const half*>(lb, lc, 2);
        dt.mlp_c = alloc_from<void*>(lb, lc, 2);

        const Exl3Linear* projs[4] = {&lw.q_proj, &lw.k_proj, &lw.v_proj, &lw.attn_gate_proj};
        half* outs[4] = {q_f16_, k_f16_, v_f16_, gate_f16_};
        int widths[4] = {Q, KV, KV, Q};

        const uint16_t* h_qkvg_b[kQkvgNumSlices];
        const half* h_qkvg_suh[4];
        const half* h_qkvg_svh[kQkvgNumSlices];
        void* h_qkvg_c[kQkvgNumSlices];
        int h_qkvg_sn[kQkvgNumSlices];
        int h_qkvg_ns[kQkvgNumSlices];
        int h_qkvg_src[kQkvgNumSlices];

        int sidx = 0;
        for (int p = 0; p < 4; ++p) {
            h_qkvg_suh[p] = projs[p]->suh;
            const int tile_u16 = 16 * projs[p]->bits + (projs[p]->half_k ? 8 : 0);
            for (int n0 = 0; n0 < widths[p]; n0 += kQkvgSliceW) {
                h_qkvg_b[sidx] = projs[p]->trellis + static_cast<size_t>(n0 / 16) * tile_u16;
                h_qkvg_svh[sidx] = projs[p]->svh + n0;
                h_qkvg_c[sidx] = static_cast<void*>(outs[p] + n0);
                h_qkvg_sn[sidx] = kQkvgSliceW;
                h_qkvg_ns[sidx] = widths[p];
                h_qkvg_src[sidx] = p;
                ++sidx;
            }
        }
        CUDA_CHECK(cudaMemcpy(dt.qkvg_b, h_qkvg_b, sizeof(h_qkvg_b), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dt.qkvg_suh, h_qkvg_suh, sizeof(h_qkvg_suh), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dt.qkvg_svh, h_qkvg_svh, sizeof(h_qkvg_svh), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dt.qkvg_c, h_qkvg_c, sizeof(h_qkvg_c), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(const_cast<int*>(dt.qkvg_size_n), h_qkvg_sn, sizeof(h_qkvg_sn), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(const_cast<int*>(dt.qkvg_n_stride), h_qkvg_ns, sizeof(h_qkvg_ns), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(const_cast<int*>(dt.qkvg_had_src), h_qkvg_src, sizeof(h_qkvg_src), cudaMemcpyHostToDevice));

        const uint16_t* h_mlp_b[2] = {lw.mlp_gate_proj.trellis, lw.mlp_up_proj.trellis};
        const half* h_mlp_suh[2] = {lw.mlp_gate_proj.suh, lw.mlp_up_proj.suh};
        const half* h_mlp_svh[2] = {lw.mlp_gate_proj.svh, lw.mlp_up_proj.svh};
        void* h_mlp_c[2] = {static_cast<void*>(mlp_gate_f16_), static_cast<void*>(mlp_up_f16_)};
        CUDA_CHECK(cudaMemcpy(dt.mlp_b, h_mlp_b, sizeof(h_mlp_b), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dt.mlp_suh, h_mlp_suh, sizeof(h_mlp_suh), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dt.mlp_svh, h_mlp_svh, sizeof(h_mlp_svh), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dt.mlp_c, h_mlp_c, sizeof(h_mlp_c), cudaMemcpyHostToDevice));
    }

    const size_t swa_bytes = kv::swa_pool_bytes();
    const size_t glob_bytes = kv::global_pool_bytes(max_pages_);
    const size_t inf_bytes = kv::inflight_pool_bytes();
    const size_t pt_bytes = kv::page_table_bytes(max_pages_);
    kv_bytes_ = swa_bytes + glob_bytes + inf_bytes + pt_bytes;

    CUDA_CHECK(cudaMalloc(&kv_swa_pool_, swa_bytes));
    CUDA_CHECK(cudaMalloc(&kv_global_pool_, glob_bytes));
    CUDA_CHECK(cudaMalloc(&kv_inflight_pool_, inf_bytes));
    CUDA_CHECK(cudaMalloc(&kv_page_table_, pt_bytes));

    kv_.max_pages = max_pages_;
    kv_.max_seq = max_seq_;
    {
        uint8_t* p = static_cast<uint8_t*>(kv_swa_pool_);
        size_t each = static_cast<size_t>(kv::kNumSwaLayers) * kv::kNumKvHeads * kv::kSwaRingCap * kv::kHeadDim * sizeof(half);
        kv_.swa_k = reinterpret_cast<half*>(p);
        kv_.swa_v = reinterpret_cast<half*>(p + each);
    }
    {
        uint8_t* p = static_cast<uint8_t*>(kv_global_pool_);
        size_t off = 0;
        const size_t codes_each = static_cast<size_t>(kv::kNumGlobalLayers) * max_pages_ * kv::kNumKvHeads * kv::kPageSize * kv::kWordsPerHead * sizeof(uint32_t);
        const size_t params_each = static_cast<size_t>(kv::kNumGlobalLayers) * max_pages_ * kv::kNumKvHeads * kv::kPageSize * kv::kGroupsPerHead * sizeof(half2);
        kv_.global_k_codes = reinterpret_cast<uint32_t*>(p + off); off += align_up(codes_each, 256);
        kv_.global_v_codes = reinterpret_cast<uint32_t*>(p + off); off += align_up(codes_each, 256);
        kv_.global_k_params = reinterpret_cast<half2*>(p + off); off += align_up(params_each, 256);
        kv_.global_v_params = reinterpret_cast<half2*>(p + off);
    }
    {
        uint8_t* p = static_cast<uint8_t*>(kv_inflight_pool_);
        size_t off = 0;
        const size_t swa_each = static_cast<size_t>(kv::kNumSwaLayers) * kv::kNumKvHeads * kMaxSpecRows * kv::kHeadDim * sizeof(half);
        const size_t g_codes_each = static_cast<size_t>(kv::kNumGlobalLayers) * kv::kNumKvHeads * kMaxSpecRows * kv::kWordsPerHead * sizeof(uint32_t);
        const size_t g_params_each = static_cast<size_t>(kv::kNumGlobalLayers) * kv::kNumKvHeads * kMaxSpecRows * kv::kGroupsPerHead * sizeof(half2);
        kv_.inflight_swa_k = reinterpret_cast<half*>(p + off); off += align_up(swa_each, 256);
        kv_.inflight_swa_v = reinterpret_cast<half*>(p + off); off += align_up(swa_each, 256);
        kv_.inflight_global_k_codes = reinterpret_cast<uint32_t*>(p + off); off += align_up(g_codes_each, 256);
        kv_.inflight_global_v_codes = reinterpret_cast<uint32_t*>(p + off); off += align_up(g_codes_each, 256);
        kv_.inflight_global_k_params = reinterpret_cast<half2*>(p + off); off += align_up(g_params_each, 256);
        kv_.inflight_global_v_params = reinterpret_cast<half2*>(p + off);
    }
    kv_.page_table = kv_page_table_;

    std::vector<int32_t> h_pt(max_pages_);
    for (int i = 0; i < max_pages_; ++i) h_pt[i] = i;
    CUDA_CHECK(cudaMemcpy(kv_page_table_, h_pt.data(), static_cast<size_t>(max_pages_) * sizeof(int32_t), cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&h_params_), sizeof(DeviceStepParams), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&h_commit_params_), sizeof(DeviceStepParams), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&h_topk_ids_),
                             static_cast<size_t>(kMaxSpecRows) * ops::kMaxTopK * sizeof(int32_t), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&h_topk_vals_),
                             static_cast<size_t>(kMaxSpecRows) * ops::kMaxTopK * sizeof(float), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&h_embed_stage_), static_cast<size_t>(M) * H * sizeof(__nv_bfloat16), cudaHostAllocDefault));
    CUDA_CHECK(cudaEventCreateWithFlags(&params_copied_ev_, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&commit_params_copied_ev_, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&embed_copied_ev_, cudaEventDisableTiming));
    *h_params_ = DeviceStepParams{};
    *h_commit_params_ = DeviceStepParams{};
    CUDA_CHECK(cudaEventRecord(params_copied_ev_, stream_));
    CUDA_CHECK(cudaEventRecord(commit_params_copied_ev_, stream_));
    CUDA_CHECK(cudaEventRecord(embed_copied_ev_, stream_));

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    l2_persist_bytes_ = std::min(size_t(36) * 1024 * 1024, static_cast<size_t>(prop.persistingL2CacheMaxSize));
    if (prop.accessPolicyMaxWindowSize > 0) {
        l2_persist_bytes_ = std::min(l2_persist_bytes_, static_cast<size_t>(prop.accessPolicyMaxWindowSize));
    }
    if (l2_persist_bytes_ > 0) {
        CUDA_CHECK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, l2_persist_bytes_));
    }

    {
        std::vector<int32_t> w1(1, 0);
        std::vector<int32_t> w21(21, 0);
        std::vector<int32_t> w256(256, 0);
        (void)prefill(w1, {}, 1);
        reset_kv();
        (void)prefill(w21, {}, 1);
        reset_kv();
        (void)prefill(w256, {}, 1);
        reset_kv();
    }

    std::printf("[Engine] Ready: ubatch=%d, SWA_R=%d (%.2f MiB), Global_AsymInt4=%d tok (%.2f MiB), "
                "in_flight=%.2f MiB, ScratchPool=%.2f MiB\n",
                kMaxUbatch, kv::kSwaRingCap, static_cast<double>(swa_bytes) / (1024.0 * 1024.0),
                max_seq_, static_cast<double>(glob_bytes) / (1024.0 * 1024.0),
                static_cast<double>(inf_bytes) / (1024.0 * 1024.0),
                static_cast<double>(scratch_bytes_) / (1024.0 * 1024.0));
    print_vram_summary("after engine init");
}

MuseGlimmerEngine::~MuseGlimmerEngine() {
    if (stream_) cudaStreamSynchronize(stream_);
    clear_spec_graphs();
    if (embed_copied_ev_) cudaEventDestroy(embed_copied_ev_);
    if (commit_params_copied_ev_) cudaEventDestroy(commit_params_copied_ev_);
    if (params_copied_ev_) cudaEventDestroy(params_copied_ev_);
    if (h_embed_stage_) cudaFreeHost(h_embed_stage_);
    if (h_topk_vals_) cudaFreeHost(h_topk_vals_);
    if (h_topk_ids_) cudaFreeHost(h_topk_ids_);
    if (h_commit_params_) cudaFreeHost(h_commit_params_);
    if (h_params_) cudaFreeHost(h_params_);
    if (kv_page_table_) cudaFree(kv_page_table_);
    if (kv_inflight_pool_) cudaFree(kv_inflight_pool_);
    if (kv_global_pool_) cudaFree(kv_global_pool_);
    if (kv_swa_pool_) cudaFree(kv_swa_pool_);
    if (scratch_pool_) cudaFree(scratch_pool_);
    if (stream_) cudaStreamDestroy(stream_);
}

void MuseGlimmerEngine::clear_spec_graphs() {
    if (stream_) cudaStreamSynchronize(stream_);
    for (auto& [k, gexec] : spec_graphs_) {
        if (gexec) cudaGraphExecDestroy(gexec);
    }
    spec_graphs_.clear();
    spec_graph_warmed_.clear();
}

void MuseGlimmerEngine::load_solospec(const std::string& adapter_dir, bool fp16_mode) {
    clear_spec_graphs();
    solospec_ = std::make_unique<SoloSpecAdapter>(load_solospec_adapter(adapter_dir, cfg_, fp16_mode));
    {
        DeviceStepParams sp{};
        sp.m = 16;
        sp.committed_len = 0;
        sp.sliding_window = cfg_.sliding_window;
        sp.lora_row_start = 8;
        sp.use_in_flight_kv = 1;
        sp.commit_count = 0;
        for (int r = 0; r < 16; ++r) {
            sp.pos[r] = r;
            sp.batch_mask[r] = (1u << (r + 1)) - 1u;
        }
        std::vector<int32_t> toks(16, 0);
        std::vector<int32_t> ids(16 * 5);
        std::vector<float> vals(16 * 5);
        forward_spec_batch(toks.data(), sp, 5, false, ids.data(), vals.data());
        reset_kv();
    }
    print_vram_summary(fp16_mode ? "after SoloSpec FP16 load" : "after SoloSpec FP8 load");
}

void MuseGlimmerEngine::reset_kv() {
    committed_len_ = 0;
    CUDA_CHECK(cudaMemsetAsync(kv_swa_pool_, 0, kv::swa_pool_bytes(), stream_));
    CUDA_CHECK(cudaMemsetAsync(kv_inflight_pool_, 0, kv::inflight_pool_bytes(), stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void MuseGlimmerEngine::print_vram_summary(const char* label) const {
    print_vram_report(label, weights_.gpu_pool_bytes, solospec_bytes(), kv_bytes_, scratch_bytes_);
}

void MuseGlimmerEngine::forward_layers(int m, bool is_prefill, bool fuse_final_norm) {
    const int H = cfg_.hidden_size;
    const int I = cfg_.intermediate_size;
    const int Q = cfg_.q_dim();
    const int KV = cfg_.kv_dim();
    const int nq = cfg_.num_attention_heads;
    const int nkv = cfg_.num_key_value_heads;
    const int hd = cfg_.head_dim;
    const float sm_scale = cfg_.qk_scale_factor / std::sqrt(static_cast<float>(hd));
    const bool use_int8_prefill = is_prefill && (m >= prefill_recon_threshold_);
    const bool fuse_had_mgemm = (!use_int8_prefill && m <= 16);

    auto run_linear = [&](const Exl3Linear& w, const half* in, void* out, int k, int n, bool out_f32, bool pre_rotated = false) {
        if (use_int8_prefill) {
            exl3::exl3_linear_prefill_int8_launch(
                in, w.trellis, w.suh, w.svh, out, m, k, n, w.bits, w.half_k, out_f32,
                work_union_, work_bytes_, size_t(26) * 1024 * 1024, stream_);
        } else {
            exl3::exl3_gemm_launch(
                in, w.trellis, out, m, k, n, w.bits, w.half_k, out_f32,
                w.suh, a_had_f16_, w.svh, exl3_locks_, stream_, pre_rotated);
        }
    };

    if (cfg_.default_rope_theta > 0.0f) {
        kv::precompute_rope_cos_sin(d_rope_inv_freq_, d_rope_cos_sin_, d_params_, m, hd, stream_);
    }
    if (fuse_had_mgemm) {
        const LayerWeights& lw0 = weights_.layers[0];
        ops::rmsnorm_f32_to_f16_had(
            x_f32_, lw0.input_ln, h_f16_, a_had_f16_,
            lw0.q_proj.suh, lw0.k_proj.suh, lw0.v_proj.suh, lw0.attn_gate_proj.suh,
            4, m, H, cfg_.rms_norm_eps, stream_);
    } else {
        ops::rmsnorm_f32_to_f16(x_f32_, weights_.layers[0].input_ln, h_f16_, m, H, cfg_.rms_norm_eps, stream_);
    }

    for (int li = 0; li < cfg_.num_hidden_layers; ++li) {
        const LayerWeights& lw = weights_.layers[li];
        const LayerMgmTables& dt = mgm_tables_[li];
        const bool is_swa = cfg_.is_swa[li];
        const int local_idx = layer_local_idx_[li];
        const float theta = cfg_.layer_rope_theta[li];

        if (use_int8_prefill) {
            run_linear(lw.q_proj, h_f16_, q_f16_, H, Q, false);
            run_linear(lw.k_proj, h_f16_, k_f16_, H, KV, false);
            run_linear(lw.v_proj, h_f16_, v_f16_, H, KV, false);
            run_linear(lw.attn_gate_proj, h_f16_, gate_f16_, H, Q, false);
        } else {
            exl3::exl3_mgemm_f16_launch(
                h_f16_, dt.qkvg_b, nullptr, m, H, kQkvgSliceW,
                lw.q_proj.bits, lw.q_proj.half_k, dt.qkvg_suh, a_had_f16_, dt.qkvg_svh,
                kQkvgNumSlices, dt.qkvg_size_n, dt.qkvg_c, dt.qkvg_n_stride, dt.qkvg_had_src, 4,
                exl3_locks_, stream_, fuse_had_mgemm);
        }

        if (!is_prefill && solospec_) {
            ops::solospec_lora_qkv_add(
                h_f16_, solospec_->layers[li], q_f16_, k_f16_, v_f16_,
                lora_partial_f32_, d_params_, kMaxSpecRows,
                solospec_->scale, solospec_->fp16_mode, stream_);
        }

        kv::qk_norm_rope_kv_write_hybrid(
            q_f16_, k_f16_, v_f16_, kv_, local_idx, is_swa,
            d_params_, m, nq, nkv, hd, cfg_.rms_norm_eps,
            is_swa && (theta > 0.0f), d_rope_cos_sin_, stream_);

        const bool use_decode_attn_in_prefill = is_prefill && (m < 256);
        const bool fuse_o_had = (m <= 16);
        if (is_prefill && !use_decode_attn_in_prefill) {
            ops::flash_attn2_prefill(
                q_f16_, kv_, local_idx, is_swa, attn_out_f16_,
                d_params_, m, nq, nkv, hd, sm_scale, stream_);
            ops::mul_sigmoid_f16(attn_out_f16_, gate_f16_, gated_out_f16_, m * Q, stream_);
        } else {
            for (int r0 = 0; r0 < m; r0 += 16) {
                const int sub_m = std::min(16, m - r0);
                ops::attention_decode_splitk(
                    q_f16_, kv_, local_idx, is_swa, gated_out_f16_,
                    splitk_partial_o_, splitk_partial_ml_, d_params_,
                    sub_m, nq, nkv, hd, sm_scale,
                    is_swa ? splits_swa_ : splits_global_, stream_, gate_f16_,
                    fuse_o_had ? lw.o_proj.suh : nullptr,
                    fuse_o_had ? a_had_f16_ : nullptr,
                    r0);
            }
        }

        run_linear(lw.o_proj, fuse_o_had ? a_had_f16_ : gated_out_f16_, branch_f32_, Q, H, true, fuse_o_had);
        if (!is_prefill && solospec_) {
            ops::solospec_lora_o_add(
                gated_out_f16_, solospec_->layers[li], branch_f32_,
                lora_partial_f32_, d_params_, kMaxSpecRows,
                solospec_->scale, solospec_->fp16_mode, stream_);
        }

        if (fuse_had_mgemm) {
            ops::rmsnorm_f32_resid_add_and_next_rmsnorm_had_f16(
                x_f32_, branch_f32_, lw.post_attn_ln, lw.pre_ffn_ln, nullptr, a_had_f16_,
                lw.mlp_gate_proj.suh, lw.mlp_up_proj.suh, nullptr, nullptr, 2,
                m, H, cfg_.post_norm_eps, cfg_.rms_norm_eps, stream_);
        } else {
            ops::rmsnorm_f32_resid_add_and_next_rmsnorm_f16(
                x_f32_, branch_f32_, lw.post_attn_ln, lw.pre_ffn_ln, h_f16_,
                m, H, cfg_.post_norm_eps, cfg_.rms_norm_eps, stream_);
        }

        const bool use_h3_mlp = fuse_had_mgemm && lw.mlp_gate_proj.half_k && lw.mlp_gate_proj.bits == 3 &&
                                lw.mlp_up_proj.half_k && lw.mlp_up_proj.bits == 3;
        if (use_int8_prefill) {
            run_linear(lw.mlp_gate_proj, h_f16_, mlp_gate_f16_, H, I, false);
            run_linear(lw.mlp_up_proj, h_f16_, mlp_up_f16_, H, I, false);
        } else if (use_h3_mlp) {
            exl3::exl3_mgemm_h3_mlp_launch(
                a_had_f16_, lw.mlp_gate_proj.trellis, lw.mlp_up_proj.trellis,
                mlp_gate_f16_, mlp_up_f16_, m, H, I, exl3_locks_, stream_);
        } else {
            exl3::exl3_mgemm_f16_launch(
                h_f16_, dt.mlp_b, nullptr, m, H, I,
                lw.mlp_gate_proj.bits, lw.mlp_gate_proj.half_k, dt.mlp_suh, a_had_f16_, dt.mlp_svh,
                2, nullptr, dt.mlp_c, nullptr, nullptr, 0, exl3_locks_, stream_,
                fuse_had_mgemm);
        }

        const bool fuse_down_had = (!use_int8_prefill && m <= 16);
        if (use_int8_prefill) {
            exl3::exl3_linear_prefill_swiglu_int8_launch(
                mlp_gate_f16_, mlp_up_f16_,
                lw.mlp_down_proj.trellis, lw.mlp_down_proj.suh, lw.mlp_down_proj.svh,
                branch_f32_, m, I, H, lw.mlp_down_proj.bits, lw.mlp_down_proj.half_k, true,
                work_union_, work_bytes_, size_t(34) * 1024 * 1024, stream_);
        } else if (use_h3_mlp) {
            ops::swiglu_guad_had_f16(
                mlp_gate_f16_, mlp_up_f16_,
                lw.mlp_gate_proj.svh, lw.mlp_up_proj.svh, lw.mlp_down_proj.suh,
                a_had_f16_, m, I, stream_);
            run_linear(lw.mlp_down_proj, a_had_f16_, branch_f32_, I, H, true, true);
        } else if (fuse_down_had) {
            ops::swiglu_had_f16(
                mlp_gate_f16_, mlp_up_f16_, lw.mlp_down_proj.suh,
                a_had_f16_, m, I, stream_);
            run_linear(lw.mlp_down_proj, a_had_f16_, branch_f32_, I, H, true, true);
        } else {
            ops::swiglu_f16(mlp_gate_f16_, mlp_up_f16_, mlp_gate_f16_, m * I, stream_);
            run_linear(lw.mlp_down_proj, mlp_gate_f16_, branch_f32_, I, H, true, false);
        }

        if (li + 1 < cfg_.num_hidden_layers) {
            if (fuse_had_mgemm) {
                const LayerWeights& lwn = weights_.layers[li + 1];
                ops::rmsnorm_f32_resid_add_and_next_rmsnorm_had_f16(
                    x_f32_, branch_f32_, lw.post_ffn_ln, lwn.input_ln, h_f16_, a_had_f16_,
                    lwn.q_proj.suh, lwn.k_proj.suh, lwn.v_proj.suh, lwn.attn_gate_proj.suh, 4,
                    m, H, cfg_.post_norm_eps, cfg_.rms_norm_eps, stream_);
            } else {
                ops::rmsnorm_f32_resid_add_and_next_rmsnorm_f16(
                    x_f32_, branch_f32_, lw.post_ffn_ln, weights_.layers[li + 1].input_ln, h_f16_,
                    m, H, cfg_.post_norm_eps, cfg_.rms_norm_eps, stream_);
            }
        } else if (fuse_final_norm) {
            if (fuse_had_mgemm) {
                ops::rmsnorm_f32_resid_add_and_next_rmsnorm_had_f16(
                    x_f32_, branch_f32_, lw.post_ffn_ln, weights_.final_norm, nullptr, a_had_f16_,
                    weights_.lm_head.suh, nullptr, nullptr, nullptr, 1,
                    m, H, cfg_.post_norm_eps, cfg_.rms_norm_eps, stream_);
            } else {
                ops::rmsnorm_f32_resid_add_and_next_rmsnorm_f16(
                    x_f32_, branch_f32_, lw.post_ffn_ln, weights_.final_norm, h_f16_,
                    m, H, cfg_.post_norm_eps, cfg_.rms_norm_eps, stream_);
            }
        } else {
            ops::rmsnorm_f32_resid_add(x_f32_, branch_f32_, lw.post_ffn_ln, m, H, cfg_.post_norm_eps, stream_);
        }
    }
}

int32_t MuseGlimmerEngine::compute_last_logits(
    int last_row_idx,
    std::vector<float>* out_logits,
    int topk_k,
    int32_t* out_topk_ids,
    float* out_topk_vals
) {
    const int H = cfg_.hidden_size;
    const int Npad = weights_.lm_head.out_features_padded;
    const int k = (topk_k > 0) ? topk_k : 1;
    if (k > ops::kMaxTopK) {
        throw std::runtime_error("compute_last_logits: topk_k exceeds kMaxTopK");
    }

    const float* last_x = x_f32_ + static_cast<size_t>(last_row_idx) * H;
    ops::rmsnorm_f32_to_f16_had(
        last_x, weights_.final_norm, nullptr, a_had_f16_,
        weights_.lm_head.suh, nullptr, nullptr, nullptr, 1,
        1, H, cfg_.rms_norm_eps, stream_);

    exl3::exl3_gemm_launch(
        a_had_f16_, weights_.lm_head.trellis, logits_f32_, 1, H, Npad,
        weights_.lm_head.bits, weights_.lm_head.half_k, true,
        weights_.lm_head.suh, a_had_f16_, weights_.lm_head.svh, exl3_locks_, stream_, true);

    ops::logits_softcap_topk(
        logits_f32_, 1, Npad, cfg_.vocab_size, cfg_.output_multiplier,
        cfg_.final_logit_softcapping, k, out_logits != nullptr,
        d_topk_ids_, d_topk_vals_, stream_, work_union_, work_bytes_);
    CUDA_CHECK(cudaMemcpyAsync(
        h_topk_ids_, d_topk_ids_, static_cast<size_t>(k) * sizeof(int32_t),
        cudaMemcpyDeviceToHost, stream_));
    if (out_topk_vals) {
        CUDA_CHECK(cudaMemcpyAsync(
            h_topk_vals_, d_topk_vals_, static_cast<size_t>(k) * sizeof(float),
            cudaMemcpyDeviceToHost, stream_));
    }
    if (out_logits) {
        out_logits->resize(cfg_.vocab_size);
        CUDA_CHECK(cudaMemcpyAsync(
            out_logits->data(), logits_f32_,
            static_cast<size_t>(cfg_.vocab_size) * sizeof(float),
            cudaMemcpyDeviceToHost, stream_));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    if (out_topk_ids) {
        std::memcpy(out_topk_ids, h_topk_ids_, static_cast<size_t>(k) * sizeof(int32_t));
    }
    if (out_topk_vals) {
        std::memcpy(out_topk_vals, h_topk_vals_, static_cast<size_t>(k) * sizeof(float));
    }
    return h_topk_ids_[0];
}

int32_t MuseGlimmerEngine::prefill(
    const std::vector<int32_t>& tokens,
    const std::vector<ImageSpan>& image_spans,
    int topk_k,
    int32_t* out_topk_ids,
    float* out_topk_vals,
    const std::function<bool()>& should_cancel
) {
    if (tokens.empty()) return -1;
    const int H = cfg_.hidden_size;
    const int total = static_cast<int>(tokens.size());
    if (committed_len_ + total > max_seq_) {
        throw std::runtime_error("prefill exceeds max_seq");
    }

    int32_t pred = -1;
    int offset = 0;
    size_t span_idx = 0;

    struct L2WindowGuard {
        cudaStream_t stream;
        bool active;
        L2WindowGuard(cudaStream_t s, void* base_ptr, size_t num_bytes, bool enable)
            : stream(s), active(enable) {
            if (active) {
                cudaStreamAttrValue attr{};
                attr.accessPolicyWindow.base_ptr = base_ptr;
                attr.accessPolicyWindow.num_bytes = num_bytes;
                attr.accessPolicyWindow.hitRatio = 1.0f;
                attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
                attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
                (void)cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);
            }
        }
        ~L2WindowGuard() {
            if (active) {
                cudaStreamAttrValue reset{};
                reset.accessPolicyWindow.num_bytes = 0;
                (void)cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &reset);
            }
        }
    };
    L2WindowGuard l2_guard(stream_, work_union_,
                           std::min(work_bytes_, l2_persist_bytes_),
                           l2_persist_bytes_ > 0 && total >= prefill_recon_threshold_);

    while (offset < total) {
        if (should_cancel && should_cancel()) {
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            reset_kv();
            return -2;
        }
        const int chunk_m = std::min(kMaxUbatch, total - offset);
        const bool is_last_chunk = (offset + chunk_m == total);

        CUDA_CHECK(cudaEventSynchronize(params_copied_ev_));
        h_params_->m = chunk_m;
        h_params_->committed_len = (chunk_m < 256) ? (committed_len_ + chunk_m) : committed_len_;
        h_params_->sliding_window = cfg_.sliding_window;
        h_params_->lora_row_start = -1;
        h_params_->use_in_flight_kv = 0;
        h_params_->commit_count = 0;
        for (int r = 0; r < chunk_m; ++r) {
            h_params_->pos[r] = committed_len_ + r;
        }
        CUDA_CHECK(cudaMemcpyAsync(d_params_, h_params_, sizeof(DeviceStepParams), cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaEventRecord(params_copied_ev_, stream_));

        CUDA_CHECK(cudaEventSynchronize(embed_copied_ev_));
        for (int r = 0; r < chunk_m; ++r) {
            const int tok_idx = offset + r;
            const int32_t tid = tokens[tok_idx];
            while (span_idx < image_spans.size() &&
                   image_spans[span_idx].token_offset + image_spans[span_idx].n_tokens <= tok_idx) {
                ++span_idx;
            }
            if (span_idx < image_spans.size()) {
                const ImageSpan& sp = image_spans[span_idx];
                if (tok_idx >= sp.token_offset && tok_idx < sp.token_offset + sp.n_tokens) {
                    if (tid != cfg_.image_token_id) {
                        throw std::runtime_error("prefill ImageSpan token mismatch at " + std::to_string(tok_idx) +
                                                 ": expected image_token_id=" + std::to_string(cfg_.image_token_id) +
                                                 " got=" + std::to_string(tid));
                    }
                    if (!sp.embd_bf16) {
                        throw std::runtime_error("prefill ImageSpan has null embd_bf16");
                    }
                    const int img_row = tok_idx - sp.token_offset;
                    std::memcpy(
                        static_cast<void*>(h_embed_stage_ + static_cast<size_t>(r) * H),
                        sp.embd_bf16 + static_cast<size_t>(img_row) * H,
                        static_cast<size_t>(H) * sizeof(__nv_bfloat16));
                    continue;
                }
            }
            if (tid < 0 || tid >= cfg_.vocab_size) {
                throw std::runtime_error("prefill token_id out of range");
            }
            std::memcpy(
                h_embed_stage_ + static_cast<size_t>(r) * H,
                weights_.embed_tokens_host + static_cast<size_t>(tid) * H,
                static_cast<size_t>(H) * sizeof(__nv_bfloat16));
        }
        CUDA_CHECK(cudaMemcpyAsync(
            embed_stage_bf16_, h_embed_stage_,
            static_cast<size_t>(chunk_m) * H * sizeof(__nv_bfloat16),
            cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaEventRecord(embed_copied_ev_, stream_));

        ops::embed_bf16_to_f32_rmsnorm(embed_stage_bf16_, x_f32_, chunk_m, H, cfg_.rms_norm_eps, stream_);
        forward_layers(chunk_m, true, false);
        committed_len_ += chunk_m;
        offset += chunk_m;

        if (is_last_chunk) {
            pred = compute_last_logits(chunk_m - 1, nullptr, topk_k, out_topk_ids, out_topk_vals);
        }
    }
    return pred;
}

void MuseGlimmerEngine::step_token_logits(int32_t token_id, int32_t pos, std::vector<float>& out_logits) {
    if (token_id < 0 || token_id >= cfg_.vocab_size) {
        throw std::runtime_error("token_id out of range");
    }
    if (pos < 0 || pos >= max_seq_) {
        throw std::runtime_error("pos exceeds max_seq");
    }

    const int H = cfg_.hidden_size;

    CUDA_CHECK(cudaEventSynchronize(params_copied_ev_));
    h_params_->m = 1;
    h_params_->committed_len = pos;
    h_params_->sliding_window = cfg_.sliding_window;
    h_params_->lora_row_start = -1;
    h_params_->use_in_flight_kv = 1;
    h_params_->commit_count = 1;
    h_params_->pos[0] = pos;
    h_params_->batch_mask[0] = 1u;
    h_params_->commit_src_row[0] = 0;
    h_params_->commit_dst_pos[0] = pos;
    CUDA_CHECK(cudaMemcpyAsync(d_params_, h_params_, sizeof(DeviceStepParams), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaEventRecord(params_copied_ev_, stream_));

    const __nv_bfloat16* row_ptr = weights_.embed_tokens_host + static_cast<size_t>(token_id) * H;
    CUDA_CHECK(cudaMemcpyAsync(
        embed_stage_bf16_, row_ptr, static_cast<size_t>(H) * sizeof(__nv_bfloat16),
        cudaMemcpyHostToDevice, stream_));

    ops::embed_bf16_to_f32_rmsnorm(embed_stage_bf16_, x_f32_, 1, H, cfg_.rms_norm_eps, stream_);
    forward_layers(1, false, false);
    kv::commit_kv(kv_, d_swa_idx_, d_global_idx_, d_params_, 1, stream_);
    committed_len_ = pos + 1;
    (void)compute_last_logits(0, &out_logits, 1, nullptr, nullptr);
}

void MuseGlimmerEngine::run_spec_forward_body(int m, int topk_k) {
    const int H = cfg_.hidden_size;
    const int Npad = weights_.lm_head.out_features_padded;

    kv::commit_kv(kv_, d_swa_idx_, d_global_idx_, d_params_, m, stream_);
    ops::embed_bf16_to_f32_rmsnorm(embed_stage_bf16_, x_f32_, m, H, cfg_.rms_norm_eps, stream_);
    forward_layers(m, false, true);
    const bool lm_prerot = (m <= 16);
    exl3::exl3_gemm_launch(
        lm_prerot ? a_had_f16_ : h_f16_, weights_.lm_head.trellis, logits_f32_, m, H, Npad,
        weights_.lm_head.bits, weights_.lm_head.half_k, true,
        weights_.lm_head.suh, a_had_f16_, weights_.lm_head.svh, exl3_locks_, stream_, lm_prerot);
    ops::logits_softcap_topk(
        logits_f32_, m, Npad, cfg_.vocab_size, cfg_.output_multiplier,
        cfg_.final_logit_softcapping, topk_k, false,
        d_topk_ids_, d_topk_vals_, stream_, work_union_, work_bytes_);
    CUDA_CHECK(cudaMemcpyAsync(
        h_topk_ids_, d_topk_ids_,
        static_cast<size_t>(m) * topk_k * sizeof(int32_t),
        cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaMemcpyAsync(
        h_topk_vals_, d_topk_vals_,
        static_cast<size_t>(m) * topk_k * sizeof(float),
        cudaMemcpyDeviceToHost, stream_));
}

void MuseGlimmerEngine::forward_spec_batch(
    const int32_t* token_ids,
    const DeviceStepParams& step_params,
    int topk_k,
    bool use_graph,
    int32_t* out_topk_ids,
    float* out_topk_vals
) {
    const int m = step_params.m;
    if (m <= 0 || m > kMaxSpecRows) {
        throw std::runtime_error("forward_spec_batch: m must be in 1..24");
    }
    if (topk_k <= 0 || topk_k > ops::kMaxTopK) {
        throw std::runtime_error("forward_spec_batch: topk_k must be in 1..64");
    }
    if (step_params.commit_count < 0 || step_params.commit_count > m) {
        throw std::runtime_error("forward_spec_batch: commit_count out of range");
    }

    const int H = cfg_.hidden_size;
    CUDA_CHECK(cudaEventSynchronize(params_copied_ev_));
    *h_params_ = step_params;
    CUDA_CHECK(cudaMemcpyAsync(d_params_, h_params_, sizeof(DeviceStepParams), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaEventRecord(params_copied_ev_, stream_));

    CUDA_CHECK(cudaEventSynchronize(embed_copied_ev_));
    for (int r = 0; r < m; ++r) {
        const int32_t tid = token_ids[r];
        if (tid < 0 || tid >= cfg_.vocab_size) {
            throw std::runtime_error("forward_spec_batch: token_id out of range: " + std::to_string(tid));
        }
        std::memcpy(
            h_embed_stage_ + static_cast<size_t>(r) * H,
            weights_.embed_tokens_host + static_cast<size_t>(tid) * H,
            static_cast<size_t>(H) * sizeof(__nv_bfloat16));
    }
    CUDA_CHECK(cudaMemcpyAsync(
        embed_stage_bf16_, h_embed_stage_,
        static_cast<size_t>(m) * H * sizeof(__nv_bfloat16),
        cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaEventRecord(embed_copied_ev_, stream_));

    if (!use_graph) {
        run_spec_forward_body(m, topk_k);
    } else {
        uint64_t key = static_cast<uint64_t>(m);
        key = (key << 8) | static_cast<uint64_t>(topk_k);
        key = (key << 1) | (solospec_ ? 1ull : 0ull);
        key = (key << 8) | static_cast<uint64_t>(splits_swa_ & 0xFF);
        key = (key << 8) | static_cast<uint64_t>(splits_global_ & 0xFF);

        auto it = spec_graphs_.find(key);
        if (it == spec_graphs_.end()) {
            if (!spec_graph_warmed_[key]) {
                run_spec_forward_body(m, topk_k);
                spec_graph_warmed_[key] = true;
            } else {
                if (spec_graphs_.size() >= kMaxSpecGraphs) {
                    clear_spec_graphs();
                }
                cudaGraph_t graph = nullptr;
                {
                    StreamCaptureGuard cap(stream_);
                    run_spec_forward_body(m, topk_k);
                    graph = cap.end();
                }
                CudaGraphGuard graph_guard(graph);
                cudaGraphExec_t exec = nullptr;
                CUDA_CHECK(cudaGraphInstantiate(&exec, graph_guard.graph, nullptr, nullptr, 0));
                spec_graphs_[key] = exec;
                CUDA_CHECK(cudaGraphLaunch(exec, stream_));
            }
        } else {
            CUDA_CHECK(cudaGraphLaunch(it->second, stream_));
        }
    }

    CUDA_CHECK(cudaStreamSynchronize(stream_));
    committed_len_ += step_params.commit_count;
    if (out_topk_ids) {
        std::memcpy(out_topk_ids, h_topk_ids_, static_cast<size_t>(m) * topk_k * sizeof(int32_t));
    }
    if (out_topk_vals) {
        std::memcpy(out_topk_vals, h_topk_vals_, static_cast<size_t>(m) * topk_k * sizeof(float));
    }
}

void MuseGlimmerEngine::commit_spec_rows(int commit_count, const int32_t* src_rows, const int32_t* dst_pos) {
    if (commit_count <= 0) return;
    if (commit_count > kMaxSpecRows) {
        throw std::runtime_error("commit_spec_rows: commit_count exceeds kMaxSpecRows");
    }
    CUDA_CHECK(cudaEventSynchronize(commit_params_copied_ev_));
    h_commit_params_->commit_count = commit_count;
    for (int i = 0; i < commit_count; ++i) {
        h_commit_params_->commit_src_row[i] = src_rows[i];
        h_commit_params_->commit_dst_pos[i] = dst_pos[i];
    }
    CUDA_CHECK(cudaMemcpyAsync(
        d_params_, h_commit_params_, sizeof(DeviceStepParams),
        cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaEventRecord(commit_params_copied_ev_, stream_));
    kv::commit_kv(kv_, d_swa_idx_, d_global_idx_, d_params_, commit_count, stream_);
    committed_len_ += commit_count;
}

}
