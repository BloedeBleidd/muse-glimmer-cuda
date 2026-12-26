#include "solospec_loader.hpp"
#include "../common/cuda_utils.hpp"
#include "../common/json_min.hpp"

#include <cuda_runtime.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace mge {

namespace {

struct MappedFile {
    int fd = -1;
    void* data = nullptr;
    size_t size = 0;
    size_t data_base = 0;

    ~MappedFile() {
        if (data && data != MAP_FAILED) munmap(data, size);
        if (fd >= 0) close(fd);
    }
    MappedFile() = default;
    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;
    MappedFile(MappedFile&& o) noexcept : fd(o.fd), data(o.data), size(o.size), data_base(o.data_base) {
        o.fd = -1; o.data = nullptr; o.size = 0; o.data_base = 0;
    }
};

struct TensorInfo {
    std::string dtype;
    std::vector<int64_t> shape;
    size_t offset = 0;
    size_t nbytes = 0;
};

MappedFile mmap_ro(const std::string& path) {
    MappedFile mf;
    mf.fd = open(path.c_str(), O_RDONLY);
    if (mf.fd < 0) throw std::runtime_error("Cannot open SoloSpec file: " + path);
    struct stat st{};
    if (fstat(mf.fd, &st) != 0) throw std::runtime_error("fstat failed: " + path);
    mf.size = static_cast<size_t>(st.st_size);
    mf.data = mmap(nullptr, mf.size, PROT_READ, MAP_PRIVATE, mf.fd, 0);
    if (mf.data == MAP_FAILED) throw std::runtime_error("mmap failed: " + path);
    return mf;
}

std::vector<float> extract_2d_f32(
    const MappedFile& mf,
    const std::map<std::string, TensorInfo>& tensors,
    const std::string& key,
    int expected_rows,
    int expected_cols,
    bool& transposed_any
) {
    auto it = tensors.find(key);
    if (it == tensors.end()) {
        throw std::runtime_error("Missing SoloSpec tensor: " + key);
    }
    const TensorInfo& ti = it->second;
    if (ti.dtype != "F32" || ti.shape.size() != 2) {
        throw std::runtime_error("Unexpected dtype/rank for SoloSpec tensor: " + key);
    }
    const size_t n_elems = static_cast<size_t>(expected_rows) * expected_cols;
    if (ti.nbytes != n_elems * sizeof(float)) {
        throw std::runtime_error("Byte size mismatch for SoloSpec tensor: " + key);
    }
    const float* src = reinterpret_cast<const float*>(
        static_cast<const uint8_t*>(mf.data) + mf.data_base + ti.offset);
    std::vector<float> out(n_elems);
    if (ti.shape[0] == expected_rows && ti.shape[1] == expected_cols) {
        std::memcpy(out.data(), src, n_elems * sizeof(float));
    } else if (ti.shape[0] == expected_cols && ti.shape[1] == expected_rows) {
        transposed_any = true;
        for (int c = 0; c < expected_cols; ++c) {
            for (int r = 0; r < expected_rows; ++r) {
                out[static_cast<size_t>(r) * expected_cols + c] = src[static_cast<size_t>(c) * expected_rows + r];
            }
        }
    } else {
        throw std::runtime_error("Unexpected shape for SoloSpec tensor " + key);
    }
    return out;
}

void quantize_rows_fp8(
    const float* src,
    int rows,
    int cols,
    float scale_mult,
    uint8_t* dst_fp8,
    float* dst_scales
) {
    constexpr float kFp8E4M3Max = 448.0f;
    for (int r = 0; r < rows; ++r) {
        const float* row = src + static_cast<size_t>(r) * cols;
        float amax = 0.0f;
        for (int c = 0; c < cols; ++c) {
            amax = std::max(amax, std::fabs(row[c]));
        }
        const float s = (amax > 0.0f) ? (amax / kFp8E4M3Max) : 0.0f;
        const float inv = (amax > 0.0f) ? (kFp8E4M3Max / amax) : 0.0f;
        dst_scales[r] = s * scale_mult;
        uint8_t* out = dst_fp8 + static_cast<size_t>(r) * cols;
        for (int c = 0; c < cols; ++c) {
            out[c] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(row[c] * inv, __NV_SATFINITE, __NV_E4M3));
        }
    }
}

void convert_rows_fp16(const float* src, size_t n, half* dst) {
    for (size_t i = 0; i < n; ++i) {
        dst[i] = __float2half_rn(src[i]);
    }
}

}

SoloSpecAdapter::~SoloSpecAdapter() {
    if (gpu_pool) cudaFree(gpu_pool);
}

SoloSpecAdapter::SoloSpecAdapter(SoloSpecAdapter&& o) noexcept
    : rank(o.rank),
      alpha(o.alpha),
      scale(o.scale),
      mask_token_id(o.mask_token_id),
      trained_width(o.trained_width),
      fp16_mode(o.fp16_mode),
      layers(std::move(o.layers)),
      gpu_pool(o.gpu_pool),
      gpu_pool_bytes(o.gpu_pool_bytes) {
    o.gpu_pool = nullptr;
    o.gpu_pool_bytes = 0;
}

SoloSpecAdapter& SoloSpecAdapter::operator=(SoloSpecAdapter&& o) noexcept {
    if (this != &o) {
        if (gpu_pool) cudaFree(gpu_pool);
        rank = o.rank;
        alpha = o.alpha;
        scale = o.scale;
        mask_token_id = o.mask_token_id;
        trained_width = o.trained_width;
        fp16_mode = o.fp16_mode;
        layers = std::move(o.layers);
        gpu_pool = o.gpu_pool;
        gpu_pool_bytes = o.gpu_pool_bytes;
        o.gpu_pool = nullptr;
        o.gpu_pool_bytes = 0;
    }
    return *this;
}

SoloSpecAdapter load_solospec_adapter(
    const std::string& adapter_dir,
    const MuseGlimmerConfig& cfg,
    bool fp16_mode
) {
    auto acfg = json::parse_file(adapter_dir + "/adapter_config.json");
    auto scfg = json::parse_file(adapter_dir + "/solospec.json");

    SoloSpecAdapter ad;
    ad.rank = static_cast<int>(acfg.at("r").as_i64());
    ad.alpha = static_cast<float>(acfg.at("lora_alpha").as_double());
    ad.scale = ad.alpha / static_cast<float>(ad.rank);
    ad.mask_token_id = static_cast<int32_t>(scfg.at("mask_token_id").as_i64());
    ad.trained_width = static_cast<int>(scfg.at("width").as_i64());
    ad.fp16_mode = fp16_mode;

    if (ad.rank != 64) {
        throw std::runtime_error("SoloSpec loader currently requires rank == 64, got " + std::to_string(ad.rank));
    }

    MappedFile mf = mmap_ro(adapter_dir + "/adapter_model.safetensors");
    if (mf.size < 8) throw std::runtime_error("Corrupt SoloSpec safetensors file");
    uint64_t hdr_len = 0;
    std::memcpy(&hdr_len, mf.data, 8);
    if (8 + hdr_len > mf.size) throw std::runtime_error("SoloSpec safetensors header exceeds file size");
    mf.data_base = 8 + static_cast<size_t>(hdr_len);

    auto hdr = json::parse(std::string_view(static_cast<const char*>(mf.data) + 8, static_cast<size_t>(hdr_len)));
    std::map<std::string, TensorInfo> tensors;
    for (const auto& [k, v] : hdr.as_object()) {
        if (k == "__metadata__") continue;
        TensorInfo ti;
        ti.dtype = v.at("dtype").as_string();
        for (const auto& d : v.at("shape").as_array()) ti.shape.push_back(d.as_i64());
        const auto& offs = v.at("data_offsets").as_array();
        if (offs.size() != 2) {
            throw std::runtime_error("Invalid data_offsets for SoloSpec tensor " + k);
        }
        const int64_t raw_b0 = offs[0].as_i64();
        const int64_t raw_b1 = offs[1].as_i64();
        if (raw_b0 < 0 || raw_b1 < raw_b0) {
            throw std::runtime_error("Invalid data_offsets range for SoloSpec tensor " + k);
        }
        const size_t b0 = static_cast<size_t>(raw_b0);
        const size_t b1 = static_cast<size_t>(raw_b1);
        if (b1 > mf.size - mf.data_base) {
            throw std::runtime_error("SoloSpec tensor data_offsets exceed file size for " + k);
        }
        ti.offset = b0;
        ti.nbytes = b1 - b0;
        tensors.emplace(k, std::move(ti));
    }
    if (tensors.size() != static_cast<size_t>(cfg.num_hidden_layers) * 8) {
        throw std::runtime_error("Unexpected SoloSpec tensor count: " + std::to_string(tensors.size()));
    }

    const int L = cfg.num_hidden_layers;
    const int H = cfg.hidden_size;
    const int Q = cfg.q_dim();
    const int KV = cfg.kv_dim();
    const int R = ad.rank;
    const int qkv_r = 3 * R;
    const int qkv_out = Q + 2 * KV;
    const size_t elem_sz = fp16_mode ? sizeof(half) : sizeof(uint8_t);

    auto per_layer_bytes = [&]() -> size_t {
        size_t b = 0;
        b = align_up(b, 256) + static_cast<size_t>(qkv_r) * H * elem_sz;
        b = align_up(b, 256) + static_cast<size_t>(qkv_out) * R * elem_sz;
        b = align_up(b, 256) + static_cast<size_t>(R) * Q * elem_sz;
        b = align_up(b, 256) + static_cast<size_t>(H) * R * elem_sz;
        if (!fp16_mode) {
            b = align_up(b, 256) + static_cast<size_t>(qkv_r) * sizeof(float);
            b = align_up(b, 256) + static_cast<size_t>(qkv_out) * sizeof(float);
            b = align_up(b, 256) + static_cast<size_t>(R) * sizeof(float);
            b = align_up(b, 256) + static_cast<size_t>(H) * sizeof(float);
        }
        return align_up(b, 256);
    };

    const size_t layer_stride = per_layer_bytes();
    ad.gpu_pool_bytes = layer_stride * L;
    CUDA_CHECK(cudaMalloc(&ad.gpu_pool, ad.gpu_pool_bytes));

    std::vector<uint8_t> h_stage(layer_stride);
    std::vector<float> tmp_a_qkv(static_cast<size_t>(qkv_r) * H);
    std::vector<float> tmp_b_qkv(static_cast<size_t>(qkv_out) * R);
    bool transposed_any = false;

    ad.layers.resize(L);
    for (int li = 0; li < L; ++li) {
        const std::string p = "base_model.model.model.language_model.layers." + std::to_string(li) + ".self_attn.";
        auto aq = extract_2d_f32(mf, tensors, p + "q_proj.lora_A.weight", R, H, transposed_any);
        auto ak = extract_2d_f32(mf, tensors, p + "k_proj.lora_A.weight", R, H, transposed_any);
        auto av = extract_2d_f32(mf, tensors, p + "v_proj.lora_A.weight", R, H, transposed_any);
        auto bq = extract_2d_f32(mf, tensors, p + "q_proj.lora_B.weight", Q, R, transposed_any);
        auto bk = extract_2d_f32(mf, tensors, p + "k_proj.lora_B.weight", KV, R, transposed_any);
        auto bv = extract_2d_f32(mf, tensors, p + "v_proj.lora_B.weight", KV, R, transposed_any);
        auto ao = extract_2d_f32(mf, tensors, p + "o_proj.lora_A.weight", R, Q, transposed_any);
        auto bo = extract_2d_f32(mf, tensors, p + "o_proj.lora_B.weight", H, R, transposed_any);

        std::memcpy(tmp_a_qkv.data(), aq.data(), aq.size() * sizeof(float));
        std::memcpy(tmp_a_qkv.data() + aq.size(), ak.data(), ak.size() * sizeof(float));
        std::memcpy(tmp_a_qkv.data() + aq.size() + ak.size(), av.data(), av.size() * sizeof(float));

        std::memcpy(tmp_b_qkv.data(), bq.data(), bq.size() * sizeof(float));
        std::memcpy(tmp_b_qkv.data() + bq.size(), bk.data(), bk.size() * sizeof(float));
        std::memcpy(tmp_b_qkv.data() + bq.size() + bk.size(), bv.data(), bv.size() * sizeof(float));

        std::memset(h_stage.data(), 0, layer_stride);
        size_t off = 0;
        const size_t off_a_qkv = (off = align_up(off, 256)); off += static_cast<size_t>(qkv_r) * H * elem_sz;
        const size_t off_b_qkv = (off = align_up(off, 256)); off += static_cast<size_t>(qkv_out) * R * elem_sz;
        const size_t off_a_o   = (off = align_up(off, 256)); off += static_cast<size_t>(R) * Q * elem_sz;
        const size_t off_b_o   = (off = align_up(off, 256)); off += static_cast<size_t>(H) * R * elem_sz;

        uint8_t* dev_base = static_cast<uint8_t*>(ad.gpu_pool) + static_cast<size_t>(li) * layer_stride;
        SoloSpecLayerWeights& lw = ad.layers[li];
        lw.a_qkv = dev_base + off_a_qkv;
        lw.b_qkv = dev_base + off_b_qkv;
        lw.a_o = dev_base + off_a_o;
        lw.b_o = dev_base + off_b_o;

        if (fp16_mode) {
            convert_rows_fp16(tmp_a_qkv.data(), tmp_a_qkv.size(), reinterpret_cast<half*>(h_stage.data() + off_a_qkv));
            convert_rows_fp16(tmp_b_qkv.data(), tmp_b_qkv.size(), reinterpret_cast<half*>(h_stage.data() + off_b_qkv));
            convert_rows_fp16(ao.data(), ao.size(), reinterpret_cast<half*>(h_stage.data() + off_a_o));
            convert_rows_fp16(bo.data(), bo.size(), reinterpret_cast<half*>(h_stage.data() + off_b_o));
        } else {
            const size_t off_sa_qkv = (off = align_up(off, 256)); off += static_cast<size_t>(qkv_r) * sizeof(float);
            const size_t off_sb_qkv = (off = align_up(off, 256)); off += static_cast<size_t>(qkv_out) * sizeof(float);
            const size_t off_sa_o   = (off = align_up(off, 256)); off += static_cast<size_t>(R) * sizeof(float);
            const size_t off_sb_o   = (off = align_up(off, 256)); off += static_cast<size_t>(H) * sizeof(float);

            lw.scale_a_qkv = reinterpret_cast<const float*>(dev_base + off_sa_qkv);
            lw.scale_b_qkv = reinterpret_cast<const float*>(dev_base + off_sb_qkv);
            lw.scale_a_o   = reinterpret_cast<const float*>(dev_base + off_sa_o);
            lw.scale_b_o   = reinterpret_cast<const float*>(dev_base + off_sb_o);

            quantize_rows_fp8(tmp_a_qkv.data(), qkv_r, H, 1.0f,
                              h_stage.data() + off_a_qkv,
                              reinterpret_cast<float*>(h_stage.data() + off_sa_qkv));
            quantize_rows_fp8(tmp_b_qkv.data(), qkv_out, R, ad.scale,
                              h_stage.data() + off_b_qkv,
                              reinterpret_cast<float*>(h_stage.data() + off_sb_qkv));
            quantize_rows_fp8(ao.data(), R, Q, 1.0f,
                              h_stage.data() + off_a_o,
                              reinterpret_cast<float*>(h_stage.data() + off_sa_o));
            quantize_rows_fp8(bo.data(), H, R, ad.scale,
                              h_stage.data() + off_b_o,
                              reinterpret_cast<float*>(h_stage.data() + off_sb_o));
        }

        CUDA_CHECK(cudaMemcpy(dev_base, h_stage.data(), layer_stride, cudaMemcpyHostToDevice));
    }

    std::printf("[SoloSpec] Loaded %s adapter (%zu tensors, r=%d, alpha=%.1f, scale=%.2f, mask_id=%d, "
                "width=%d, transposed=%s, SoloSpecPool=%.2f MiB / %.3f GiB)\n",
                fp16_mode ? "FP16" : "FP8-E4M3",
                tensors.size(), ad.rank, ad.alpha, ad.scale, ad.mask_token_id, ad.trained_width,
                transposed_any ? "YES" : "NO",
                static_cast<double>(ad.gpu_pool_bytes) / (1024.0 * 1024.0),
                static_cast<double>(ad.gpu_pool_bytes) / (1024.0 * 1024.0 * 1024.0));
    return ad;
}

}
