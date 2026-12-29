#include "dflash2.hpp"
#include "../common/cuda_utils.hpp"
#include "../common/json_min.hpp"
#include "../kernels/exl3_gemm.cuh"
#include "../kernels/transformer_ops.cuh"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace mge {

namespace {

float fp16_bits_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x0400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

float bf16_bits_to_f32(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float out = 0.0f;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}

struct MappedFile {
    int fd = -1;
    void* data = nullptr;
    size_t file_size = 0;
    size_t data_base = 0;

    ~MappedFile() {
        if (data && data != MAP_FAILED) munmap(data, file_size);
        if (fd >= 0) close(fd);
    }
    MappedFile() = default;
    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;
};

struct TensorEntry {
    std::string dtype;
    std::vector<int64_t> shape;
    size_t offset = 0;
    size_t nbytes = 0;
};

}

DFlash2Drafter::~DFlash2Drafter() {
    free_all();
}

template <typename T>
bool DFlash2Drafter::dev_alloc(T*& p, size_t n) {
    if (cudaMalloc(&p, n * sizeof(T)) != cudaSuccess) return false;
    cudaMemset(p, 0, n * sizeof(T));
    aux_allocs_.push_back(p);
    vram_bytes_ += n * sizeof(T);
    return true;
}

void DFlash2Drafter::free_all() {
    if (exl3_arena_) { cudaFree(exl3_arena_); exl3_arena_ = nullptr; }
    for (void* p : aux_allocs_) cudaFree(p);
    aux_allocs_.clear();
    if (h_pred_) { cudaFreeHost(h_pred_); h_pred_ = nullptr; d_pred_ = nullptr; }
    if (h_succ_) { cudaFreeHost(h_succ_); h_succ_ = nullptr; d_succ_ = nullptr; }
    exl3_arena_bytes_ = 0;
    vram_bytes_ = 0;
    ready_ = false;
}

bool DFlash2Drafter::load(const std::string& path_or_dir) {
    free_all();

    std::string sf_path = path_or_dir;
    if (std::filesystem::is_directory(path_or_dir)) {
        if (std::filesystem::exists(path_or_dir + "/model.safetensors")) {
            sf_path = path_or_dir + "/model.safetensors";
        } else {
            for (const auto& de : std::filesystem::directory_iterator(path_or_dir)) {
                const std::string fn = de.path().filename().string();
                if (fn.ends_with(".safetensors")) {
                    sf_path = de.path().string();
                    break;
                }
            }
        }
    }
    if (!std::filesystem::exists(sf_path)) {
        std::fprintf(stderr, "[DFlash2] Checkpoint not found: %s\n", sf_path.c_str());
        return false;
    }

    MappedFile mf;
    mf.fd = open(sf_path.c_str(), O_RDONLY);
    if (mf.fd < 0) return false;
    struct stat st{};
    if (fstat(mf.fd, &st) != 0) return false;
    mf.file_size = static_cast<size_t>(st.st_size);
    if (mf.file_size < 8) return false;
    mf.data = mmap(nullptr, mf.file_size, PROT_READ, MAP_PRIVATE, mf.fd, 0);
    if (mf.data == MAP_FAILED) return false;
    (void)madvise(mf.data, mf.file_size, MADV_SEQUENTIAL | MADV_WILLNEED);

    uint64_t hdr_len = 0;
    std::memcpy(&hdr_len, mf.data, 8);
    if (8 + hdr_len > mf.file_size) return false;
    mf.data_base = 8 + static_cast<size_t>(hdr_len);

    std::string_view hdr_sv(static_cast<const char*>(mf.data) + 8, static_cast<size_t>(hdr_len));
    auto hdr_json = json::parse(hdr_sv);
    std::unordered_map<std::string, TensorEntry> tensors;
    for (const auto& [key, val] : hdr_json.as_object()) {
        if (key == "__metadata__") continue;
        TensorEntry e;
        e.dtype = val.at("dtype").as_string();
        for (const auto& d : val.at("shape").as_array()) e.shape.push_back(d.as_i64());
        const auto& offs = val.at("data_offsets").as_array();
        if (offs.size() != 2) return false;
        const int64_t b0 = offs[0].as_i64();
        const int64_t b1 = offs[1].as_i64();
        if (b0 < 0 || b1 < b0 || static_cast<size_t>(b1) > mf.file_size - mf.data_base) return false;
        e.offset = static_cast<size_t>(b0);
        e.nbytes = static_cast<size_t>(b1 - b0);
        tensors.emplace(key, std::move(e));
    }

    if (tensors.find("fc.trellis") == tensors.end()) {
        std::fprintf(stderr, "[DFlash2] Missing fc.trellis in %s\n", sf_path.c_str());
        return false;
    }

    const uint8_t* file_base = static_cast<const uint8_t*>(mf.data) + mf.data_base;

    struct ExlItem {
        std::string name;
        size_t off = 0;
        size_t bytes = 0;
        size_t dst = 0;
        std::vector<int64_t> shape;
    };
    std::vector<ExlItem> exl_items;
    size_t cursor = 0;
    for (const auto& [k, e] : tensors) {
        if (k.ends_with(".trellis") || k.ends_with(".suh") || k.ends_with(".svh")) {
            exl_items.push_back({k, e.offset, e.nbytes, cursor, e.shape});
            cursor = align_up(cursor + e.nbytes, 256);
        }
    }
    exl3_arena_bytes_ = cursor;
    if (cudaMalloc(&exl3_arena_, exl3_arena_bytes_) != cudaSuccess) {
        free_all();
        return false;
    }
    vram_bytes_ += exl3_arena_bytes_;

    std::sort(exl_items.begin(), exl_items.end(), [](const ExlItem& a, const ExlItem& b) {
        return a.off < b.off;
    });
    std::unordered_map<std::string, std::pair<void*, std::vector<int64_t>>> exl_map;
    for (const auto& it : exl_items) {
        uint8_t* dst = static_cast<uint8_t*>(exl3_arena_) + it.dst;
        if (cudaMemcpy(dst, file_base + it.off, it.bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            free_all();
            return false;
        }
        exl_map[it.name] = {dst, it.shape};
    }

    auto bind_exl3 = [&](kernels::Exl3LinearView& lin, const std::string& pfx) -> bool {
        auto it_t = exl_map.find(pfx + ".trellis");
        auto it_u = exl_map.find(pfx + ".suh");
        auto it_v = exl_map.find(pfx + ".svh");
        if (it_t == exl_map.end() || it_u == exl_map.end() || it_v == exl_map.end()) return false;
        lin.trellis = static_cast<const uint32_t*>(it_t->second.first);
        lin.suh = static_cast<const half*>(it_u->second.first);
        lin.svh = static_cast<const half*>(it_v->second.first);
        lin.w16 = static_cast<int>(it_t->second.second.back());
        return true;
    };

    auto read_f32_vec = [&](const std::string& name, std::vector<float>& out_f) -> bool {
        auto it = tensors.find(name);
        if (it == tensors.end()) return false;
        const auto& e = it->second;
        const size_t n = e.nbytes / 2;
        const uint16_t* raw = reinterpret_cast<const uint16_t*>(file_base + e.offset);
        out_f.resize(n);
        if (e.dtype == "F16") {
            for (size_t i = 0; i < n; ++i) out_f[i] = fp16_bits_to_f32(raw[i]);
        } else {
            for (size_t i = 0; i < n; ++i) out_f[i] = bf16_bits_to_f32(raw[i]);
        }
        return true;
    };

    auto load_vec = [&](float*& p, const std::string& name, size_t elems) -> bool {
        std::vector<float> v;
        if (!read_f32_vec(name, v) || v.size() != elems) return false;
        return dev_alloc(p, elems) &&
               cudaMemcpy(p, v.data(), elems * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess;
    };

    auto load_q8 = [&](kernels::DfQ8& q, const std::string& name, int N, int K, bool q4) -> bool {
        std::vector<float> r;
        if (!read_f32_vec(name, r) || r.size() != static_cast<size_t>(N) * K) return false;
        const int tk = K / 16;
        std::vector<int8_t> w(r.size());
        std::vector<float> sc(N);
        for (int n = 0; n < N; ++n) {
            const float* row = r.data() + static_cast<size_t>(n) * K;
            float mx = 1e-9f;
            for (int k = 0; k < K; ++k) mx = std::max(mx, std::fabs(row[k]));
            auto quant = [&](float v, float s) {
                return q4 ? std::min(7.0f, std::max(-7.0f, std::nearbyint(v / s))) : std::nearbyint(v / s);
            };
            sc[n] = mx / 127.0f;
            if (q4) {
                float best = 1e30f;
                for (int c = 0; c < 12; ++c) {
                    const float s = mx / (7.0f + 0.35f * c);
                    float e2 = 0.0f;
                    for (int k = 0; k < K; ++k) {
                        const float e = quant(row[k], s) * s - row[k];
                        e2 += e * e;
                    }
                    if (e2 < best) {
                        best = e2;
                        sc[n] = s;
                    }
                }
            }
            const int half_row = (n & 15) >> 3;
            const int group = n & 7;
            for (int k = 0; k < K; ++k) {
                const int c = k & 15;
                const int lane = group * 4 + ((c & 7) >> 1);
                const int slot = ((c >> 3) * 2 + half_row) * 2 + (c & 1);
                w[(static_cast<size_t>(n >> 4) * tk + (k >> 4)) * 256 + lane * 8 + slot] =
                    static_cast<int8_t>(quant(row[k], sc[n]));
            }
        }
        if (q4) {
            std::vector<int8_t> p(w.size() / 2, 0);
            for (size_t i = 0; i < w.size(); ++i) {
                const size_t tile = i >> 8;
                const size_t lane = (i >> 3) & 31;
                const size_t slot = i & 7;
                p[(tile >> 1) * 256 + lane * 8 + (tile & 1) * 4 + (slot >> 1)] |=
                    static_cast<int8_t>((w[i] + 8) << ((slot & 1) * 4));
            }
            w.swap(p);
        }
        int8_t* dw = nullptr;
        float* ds = nullptr;
        if (!dev_alloc(dw, w.size()) || !dev_alloc(ds, static_cast<size_t>(N))) return false;
        if (cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(ds, sc.data(), static_cast<size_t>(N) * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
            return false;
        }
        q.w = dw;
        q.sc = ds;
        q.N = N;
        q.K = K;
        return true;
    };

    auto load_host_codebook = [&](uint16_t*& hp_ptr, const uint16_t*& dp_ptr, const std::string& name) -> bool {
        auto it = tensors.find(name);
        if (it == tensors.end()) return false;
        const auto& e = it->second;
        const size_t expected = static_cast<size_t>(kVocab) * kDfRank * sizeof(uint16_t);
        if (e.nbytes != expected) return false;
        if (cudaHostAlloc(reinterpret_cast<void**>(&hp_ptr), expected,
                          cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
            return false;
        }
        std::memcpy(hp_ptr, file_base + e.offset, expected);
        void* devp = nullptr;
        if (cudaHostGetDevicePointer(&devp, hp_ptr, 0) != cudaSuccess) return false;
        dp_ptr = static_cast<const uint16_t*>(devp);
        return true;
    };

    if (!bind_exl3(fc_, "fc") ||
        !load_vec(hidden_norm_, "hidden_norm.weight", kDfH) ||
        !load_vec(norm_, "norm.weight", kDfH) ||
        !load_q8(hp_, "candidate_selector.hidden_projection.weight", kDfRank, kDfH, false) ||
        !load_host_codebook(h_pred_, d_pred_, "candidate_selector.predecessor_codebook") ||
        !load_host_codebook(h_succ_, d_succ_, "candidate_selector.successor_codebook")) {
        free_all();
        return false;
    }

    for (int i = 0; i < kDfLayers; ++i) {
        const std::string p = "layers." + std::to_string(i) + ".";
        const std::string a = p + "self_attn.";
        const std::string m = p + "mlp.";
        Layer& l = layers_[i];
        if (!bind_exl3(l.q, a + "q_proj") ||
            !bind_exl3(l.k, a + "k_proj") ||
            !bind_exl3(l.v, a + "v_proj") ||
            !bind_exl3(l.o, a + "o_proj") ||
            !bind_exl3(l.gate, m + "gate_proj") ||
            !bind_exl3(l.up, m + "up_proj") ||
            !bind_exl3(l.down, m + "down_proj") ||
            !load_q8(l.acoef, p + "attention_conv.kernel_projection.weight", kDfCoef, kDfH, true) ||
            !load_q8(l.mcoef, p + "mlp_conv.kernel_projection.weight", kDfCoef, kDfH, true) ||
            !load_vec(l.abase, p + "attention_conv.base_kernel", 4 * kDfH) ||
            !load_vec(l.mbase, p + "mlp_conv.base_kernel", 4 * kDfH) ||
            !load_vec(l.n1, p + "input_layernorm.weight", kDfH) ||
            !load_vec(l.n2, p + "post_attention_layernorm.weight", kDfH) ||
            !load_vec(l.qn, a + "q_norm.weight", kDfD) ||
            !load_vec(l.kn, a + "k_norm.weight", kDfD) ||
            !dev_alloc(l.kv, kernels::kDfKvBytes)) {
            free_all();
            return false;
        }
    }

    ready_ = dev_alloc(d_ctl_, 1) && dev_alloc(d_min_, 1) && dev_alloc(mask_emb_, kDfH);
    if (!ready_) {
        free_all();
        return false;
    }

    std::printf("[DFlash2] Loaded %s: %.2f MiB VRAM (EXL3=%.2f MiB, conv/KV=%.2f MiB) + 197.3 MiB mapped host codebooks\n",
                sf_path.c_str(),
                static_cast<double>(vram_bytes_) / (1024.0 * 1024.0),
                static_cast<double>(exl3_arena_bytes_) / (1024.0 * 1024.0),
                static_cast<double>(vram_bytes_ - exl3_arena_bytes_) / (1024.0 * 1024.0));
    return true;
}

bool DFlash2Drafter::bind_scratch(float* base, size_t floats, const uint16_t* embd_host, int sm_count) {
    sm_count_ = sm_count;
    constexpr size_t B = kDfB;
    size_t at = 0;
    auto take = [&](auto*& p, size_t elems) {
        p = reinterpret_cast<std::remove_reference_t<decltype(p)>>(base + at);
        at += align_up(elems * sizeof(*p), 256) / sizeof(float);
    };
    take(h_, B * kDfH);
    take(x_, B * kDfH);
    take(xh_, B * kDfH);
    take(coef_, B * kDfCoef);
    take(q_, B * kDfQDim);
    take(po_, B * kDfHeads * kDfAttnSplit * kDfD);
    take(pml_, B * kDfHeads * kDfAttnSplit * 2);
    take(hproj_, B * kDfRank);
    take(x_rot_, 2 * kDfLayers * B * kDfH);
    take(part_, kDfPart);
    take(xs_, 3 * kMaxSplit * B);
    take(cand_rows_, static_cast<size_t>(2) * kDfSlots * kDfTop * kDfRank);
    return at <= floats &&
           cudaMemcpy(mask_emb_, embd_host + static_cast<size_t>(kDfMask) * kDfH,
                      kDfH * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess;
}

void DFlash2Drafter::sub_mul(cudaStream_t stream, const kernels::Exl3LinearView& w, int K, int split) {
    kernels::Exl3Batch<4> b;
    b.add(w, xq(0), part_, K, kDfH, split, xsc(0));
    kernels::launch_exl3_batch4(stream, b, kDfB, true);
}

void DFlash2Drafter::step_residual(
    cudaStream_t stream,
    const kernels::Exl3LinearView* sub,
    const float* base,
    const float* w,
    const half* head_suh,
    int8_t* head_xq,
    float* head_xs,
    int split
) {
    kernels::DfStepArgs a{};
    a.h = h_;
    a.x = x_;
    a.xh = xh_;
    a.w = w;
    a.head_suh = head_suh;
    a.head_xq = head_xq;
    a.head_xs = head_xs;
    if (sub) {
        a.part = part_;
        a.svh = sub->svh;
        a.coef = coef_;
        a.base = base;
        a.split = split;
        kernels::launch_df_step(a, true, stream);
    } else {
        kernels::launch_df_step(a, false, stream);
    }
}

void DFlash2Drafter::record_context(
    cudaStream_t stream,
    int m_rows,
    const float* taps,
    const int32_t* d_pos,
    const int* valid_rows,
    const int* row_map,
    const double* d_inv_freq
) {
    kernels::launch_exl3_rot_in_f16(taps, fc_.suh, x_rot_, kDfTapDim, m_rows, valid_rows, row_map, stream);
    kernels::DfCtxRotArgs c{};
    c.split = kernels::pick_exl3_split(kDfH, sm_count_);
    kernels::Exl3Batch<4> bf;
    bf.add(fc_, x_rot_, part_, kDfTapDim, kDfH, c.split);
    kernels::launch_exl3_batch4(stream, bf, m_rows, false);

    const int sp = kernels::pick_exl3_split(2 * kDfLayers * kDfKvDim, sm_count_);
    const size_t n = static_cast<size_t>(sp) * m_rows * kDfKvDim;
    const size_t xn = static_cast<size_t>(m_rows) * kDfH;
    c.part = part_;
    c.svh = fc_.svh;
    c.rows = m_rows;
    c.w = hidden_norm_;
    c.rot = x_rot_;
    c.valid_rows = valid_rows;

    kernels::Exl3Batch<10> b;
    kernels::DfCtxKvArgs kv{};
    for (int i = 0; i < kDfLayers; ++i) {
        const Layer& l = layers_[i];
        c.suh[2 * i] = l.k.suh;
        c.suh[2 * i + 1] = l.v.suh;
        kernels::DfKvArgs& o = kv.l[i];
        o.pk = part_ + 2 * i * n;
        o.pv = part_ + (2 * i + 1) * n;
        o.svk = l.k.svh;
        o.svv = l.v.svh;
        o.kn = l.kn;
        o.ring = {l.kv};
        b.add(l.k, x_rot_ + 2 * i * xn, part_ + 2 * i * n, kDfH, kDfKvDim, sp);
        b.add(l.v, x_rot_ + (2 * i + 1) * xn, part_ + (2 * i + 1) * n, kDfH, kDfKvDim, sp);
    }
    kernels::launch_df_ctx_rot(c, stream);
    kernels::launch_exl3_batch10(stream, b, m_rows);
    kernels::launch_df_ctx_store(kv, sp, m_rows, d_pos, valid_rows, d_inv_freq, stream);
}

void DFlash2Drafter::record_tap_wide(
    cudaStream_t stream,
    const float* target_h,
    int slot,
    int8_t* xq_buf,
    float* xs_buf,
    float* fc_acc,
    const int* valid_rows
) {
    kernels::launch_tap_rot_q8(target_h, fc_.suh + static_cast<size_t>(slot) * kDfH, xq_buf, xs_buf, valid_rows, stream);
    kernels::Exl3LinearView w = fc_;
    w.trellis += static_cast<size_t>(slot) * (kDfH / 16) * (kDfH / 16) * (fc_.w16 / 2);
    kernels::WideBatch<1> b;
    b.valid_rows = valid_rows;
    b.add(w, xq_buf, xs_buf, fc_acc, kDfH, kDfH, 1);
    b.job[0].add = (slot > 0);
    kernels::launch_exl3_wide_batch1(stream, b);
}

void DFlash2Drafter::record_context_wide(
    cudaStream_t stream,
    const float* fc_acc,
    float* scratch,
    float* xs_buf,
    const int32_t* d_pos,
    const int* valid_rows,
    const double* d_inv_freq
) {
    float* pkv = scratch + static_cast<size_t>(kWideM) * kDfLayers * kDfH / 4;
    constexpr size_t n = static_cast<size_t>(kWideM) * kDfKvDim;
    kernels::DfCtxKvArgs kv{};
    for (int side = 0; side < 2; ++side) {
        kernels::DfCtxRotQ8Args c{};
        c.part = fc_acc;
        c.svh = fc_.svh;
        c.w = hidden_norm_;
        c.valid_rows = valid_rows;
        kernels::WideBatch<5> b;
        b.valid_rows = valid_rows;
        for (int i = 0; i < kDfLayers; ++i) {
            const kernels::Exl3LinearView& w = side ? layers_[i].v : layers_[i].k;
            float* part = pkv + static_cast<size_t>(2 * i + side) * n;
            c.suh[i] = w.suh;
            c.xq[i] = reinterpret_cast<int8_t*>(scratch) + static_cast<size_t>(i) * kWideM * kDfH;
            c.xs[i] = xs_buf + static_cast<size_t>(i) * kWideM * (2 * kDfH / kQSeg + 1);
            b.add(w, c.xq[i], c.xs[i], part, kDfH, kDfKvDim, 1);
            kernels::DfKvArgs& o = kv.l[i];
            if (side) {
                o.pv = part;
                o.svv = w.svh;
            } else {
                o.pk = part;
                o.svk = w.svh;
                o.kn = layers_[i].kn;
                o.ring = {layers_[i].kv};
            }
        }
        kernels::launch_df_ctx_rot_q8(c, stream);
        kernels::launch_exl3_wide_batch5(stream, b);
    }
    kernels::launch_df_ctx_store(kv, 1, kWideM, d_pos, valid_rows, d_inv_freq, stream);
}

void DFlash2Drafter::record_block(
    cudaStream_t stream,
    const uint16_t* embd_mapped,
    const int32_t* toks,
    const int32_t* d_pos,
    const double* d_inv_freq,
    const half* head_suh,
    int8_t* head_xq,
    float* head_xs
) {
    constexpr int B = kDfB;
    const int sq = kernels::pick_exl3_split(kDfQDim + 2 * kDfKvDim, sm_count_);
    const int sg = kDfSplitGu;
    const int sh = kernels::pick_exl3_split(kDfH, sm_count_);
    const int sd = std::max(sh, 3);
    float* pk = part_ + static_cast<size_t>(sq) * B * kDfQDim;
    float* pv = pk + static_cast<size_t>(sq) * B * kDfKvDim;
    float* pu = part_ + static_cast<size_t>(sg) * B * kDfI;

    kernels::launch_df_embed(embd_mapped, mask_emb_, toks, h_, stream);
    const kernels::Exl3LinearView* prev = nullptr;
    const float* prev_base = nullptr;
    for (int i = 0; i < kDfLayers; ++i) {
        const Layer& l = layers_[i];
        step_residual(stream, prev, prev_base, l.n1, nullptr, nullptr, nullptr, sd);
        kernels::launch_df_q8_mma(l.acoef, xh_, coef_, true, stream);
        kernels::launch_df_conv_rot3(
            kernels::DfConvRotArgs<3>{x_, coef_, l.abase, {l.q.suh, l.k.suh, l.v.suh}, {xq(0), xq(1), xq(2)}, {xsc(0), xsc(1), xsc(2)}, sq},
            stream);
        kernels::Exl3Batch<4> bq;
        bq.add(l.q, xq(0), part_, kDfH, kDfQDim, sq, xsc(0));
        bq.add(l.k, xq(1), pk, kDfH, kDfKvDim, sq, xsc(1));
        bq.add(l.v, xq(2), pv, kDfH, kDfKvDim, sq, xsc(2));
        kernels::launch_exl3_batch4(stream, bq, B, true);
        kernels::launch_df_qkv_prep(
            part_, l.q.svh, l.qn, q_,
            kernels::DfKvArgs{pk, pv, l.k.svh, l.v.svh, l.kn, {l.kv}},
            sq, d_pos, d_inv_freq, stream);
        kernels::launch_df_attn8(q_, kernels::DfKvRing{l.kv}, po_, pml_, d_pos, d_min_, stream);
        kernels::launch_df_attn_merge_rot(po_, pml_, l.o.suh, xq(0), xsc(0), sh, stream);
        sub_mul(stream, l.o, kDfQDim, sh);

        step_residual(stream, &l.o, l.abase, l.n2, nullptr, nullptr, nullptr, sh);
        kernels::launch_df_q8_mma(l.mcoef, xh_, coef_, true, stream);
        kernels::launch_df_conv_rot2(
            kernels::DfConvRotArgs<2>{x_, coef_, l.mbase, {l.gate.suh, l.up.suh}, {xq(0), xq(1)}, {xsc(0), xsc(1)}, sg},
            stream);
        kernels::Exl3Batch<4> bm;
        bm.add(l.gate, xq(0), part_, kDfH, kDfI, sg, xsc(0));
        bm.add(l.up, xq(1), pu, kDfH, kDfI, sg, xsc(1));
        kernels::launch_exl3_batch4(stream, bm, B, true);
        kernels::launch_df_swiglu_rot(part_, pu, l.gate.svh, l.up.svh, l.down.suh, xq(0), xsc(0), sg, sd, stream);
        sub_mul(stream, l.down, kDfI, sd);
        prev = &l.down;
        prev_base = l.mbase;
    }
    step_residual(stream, prev, prev_base, norm_, head_suh, head_xq, head_xs, sd);
    kernels::launch_df_q8_mma(hp_, xh_, hproj_, false, stream);
}

void DFlash2Drafter::record_tree(
    cudaStream_t stream,
    const int32_t* cand,
    const float* val,
    int32_t* toks,
    SpecTree* tree,
    DraftHostOut* out
) {
    kernels::launch_df_gather(cand, d_pred_, d_succ_, cand_rows_, stream);
    kernels::launch_df_tree(
        cand, val, hproj_, d_pred_, cand_rows_, d_ctl_, toks, tree, out, stream);
}

void DFlash2Drafter::set_min_pos(int p, cudaStream_t stream) {
    min_pos_ = p;
    CUDA_CHECK(cudaMemcpyAsync(d_min_, &min_pos_, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
}

void DFlash2Drafter::export_kv_rings(uint8_t* dst, cudaStream_t stream) const {
    for (int i = 0; i < kDfLayers; ++i) {
        CUDA_CHECK(cudaMemcpyAsync(
            dst + static_cast<size_t>(i) * kernels::kDfKvBytes,
            layers_[i].kv,
            kernels::kDfKvBytes,
            cudaMemcpyDeviceToHost,
            stream));
    }
}

void DFlash2Drafter::import_kv_rings(const uint8_t* src, int min_pos, cudaStream_t stream) {
    for (int i = 0; i < kDfLayers; ++i) {
        CUDA_CHECK(cudaMemcpyAsync(
            layers_[i].kv,
            src + static_cast<size_t>(i) * kernels::kDfKvBytes,
            kernels::kDfKvBytes,
            cudaMemcpyHostToDevice,
            stream));
    }
    set_min_pos(min_pos, stream);
}

}
