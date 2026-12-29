#include "safetensors_loader.hpp"
#include "../common/cuda_utils.hpp"
#include "../common/json_min.hpp"

#include <cuda_runtime.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace mge {

namespace {

constexpr uint32_t kMul1Multiplier = 0x83DCD12Du;

struct MappedShard {
    int fd = -1;
    void* data = nullptr;
    size_t file_size = 0;
    size_t data_base = 0;

    ~MappedShard() {
        if (data && data != MAP_FAILED) munmap(data, file_size);
        if (fd >= 0) close(fd);
    }
    MappedShard() = default;
    MappedShard(const MappedShard&) = delete;
    MappedShard& operator=(const MappedShard&) = delete;
    MappedShard(MappedShard&& o) noexcept
        : fd(o.fd), data(o.data), file_size(o.file_size), data_base(o.data_base) {
        o.fd = -1;
        o.data = nullptr;
        o.file_size = 0;
        o.data_base = 0;
    }
};

struct TensorLoc {
    size_t shard_idx = 0;
    std::string dtype;
    std::vector<int64_t> shape;
    size_t offset = 0;
    size_t nbytes = 0;
};

float bf16_bits_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

bool is_supported_w16(int64_t w16) {
    switch (w16) {
        case 32:
        case 40:
        case 48:
        case 56:
        case 64:
        case 72:
        case 80:
        case 96:
        case 112:
        case 128:
            return true;
        default:
            return false;
    }
}

bool is_vision_key(std::string_view key) {
    return key.starts_with("model.vision_tower.") ||
           key.starts_with("model.vision_adapter.") ||
           key.starts_with("model.vision_projection.") ||
           key.starts_with("model.perception_emb_norm.");
}

bool is_gpu_whitelist_key(std::string_view key) {
    if (key.starts_with("model.language_model.layers.")) return true;
    if (key == "model.language_model.norm.weight") return true;
    if (key.starts_with("lm_head.")) return true;
    return false;
}

bool is_centered_layer_norm_key(std::string_view key) {
    if (!key.starts_with("model.language_model.layers.")) return false;
    return key.ends_with(".input_layernorm.weight") ||
           key.ends_with(".post_attention_layernorm.weight") ||
           key.ends_with(".pre_feedforward_layernorm.weight") ||
           key.ends_with(".post_feedforward_layernorm.weight");
}

MappedShard mmap_file(const std::string& path) {
    MappedShard s;
    s.fd = open(path.c_str(), O_RDONLY);
    if (s.fd < 0) throw std::runtime_error("Failed to open shard: " + path);
    struct stat st{};
    if (fstat(s.fd, &st) != 0) throw std::runtime_error("fstat failed: " + path);
    s.file_size = static_cast<size_t>(st.st_size);
    s.data = mmap(nullptr, s.file_size, PROT_READ, MAP_PRIVATE, s.fd, 0);
    if (s.data == MAP_FAILED) throw std::runtime_error("mmap failed: " + path);
    (void)madvise(s.data, s.file_size, MADV_SEQUENTIAL | MADV_WILLNEED);
    return s;
}

}

ModelWeights::~ModelWeights() {
    if (gpu_pool) cudaFree(gpu_pool);
    if (embed_tokens_host) cudaFreeHost(embed_tokens_host);
}

ModelWeights::ModelWeights(ModelWeights&& o) noexcept
    : layers(std::move(o.layers)),
      final_norm(o.final_norm),
      lm_head(o.lm_head),
      gpu_pool(o.gpu_pool),
      gpu_pool_bytes(o.gpu_pool_bytes),
      embed_tokens_host(o.embed_tokens_host),
      embed_tokens_dev(o.embed_tokens_dev),
      embed_tokens_bytes(o.embed_tokens_bytes),
      skipped_vision_tensors(o.skipped_vision_tensors),
      loaded_gpu_tensors(o.loaded_gpu_tensors) {
    o.gpu_pool = nullptr;
    o.embed_tokens_host = nullptr;
    o.embed_tokens_dev = nullptr;
}

ModelWeights& ModelWeights::operator=(ModelWeights&& o) noexcept {
    if (this != &o) {
        if (gpu_pool) cudaFree(gpu_pool);
        if (embed_tokens_host) cudaFreeHost(embed_tokens_host);
        layers = std::move(o.layers);
        final_norm = o.final_norm;
        lm_head = o.lm_head;
        gpu_pool = o.gpu_pool;
        gpu_pool_bytes = o.gpu_pool_bytes;
        embed_tokens_host = o.embed_tokens_host;
        embed_tokens_dev = o.embed_tokens_dev;
        embed_tokens_bytes = o.embed_tokens_bytes;
        skipped_vision_tensors = o.skipped_vision_tensors;
        loaded_gpu_tensors = o.loaded_gpu_tensors;
        o.gpu_pool = nullptr;
        o.embed_tokens_host = nullptr;
        o.embed_tokens_dev = nullptr;
    }
    return *this;
}

ModelWeights load_model_weights(const std::string& model_dir, const MuseGlimmerConfig& cfg) {
    std::set<std::string> shard_names;
    const std::string index_path = model_dir + "/model.safetensors.index.json";
    if (std::filesystem::exists(index_path)) {
        auto idx_json = json::parse_file(index_path);
        const auto& wm = idx_json.at("weight_map").as_object();
        for (const auto& [k, v] : wm) {
            if (!is_vision_key(k)) shard_names.insert(v.as_string());
        }
    } else if (std::filesystem::exists(model_dir + "/model.safetensors")) {
        shard_names.insert("model.safetensors");
    } else {
        for (const auto& de : std::filesystem::directory_iterator(model_dir)) {
            const std::string fn = de.path().filename().string();
            if (fn.ends_with(".safetensors") && fn.find("vision") == std::string::npos) {
                shard_names.insert(fn);
            }
        }
    }
    if (shard_names.empty()) {
        throw std::runtime_error("No safetensors shards found in: " + model_dir);
    }

    std::vector<MappedShard> shards;
    std::map<std::string, TensorLoc> tensors;
    size_t skipped_vision = 0;

    for (const auto& sname : shard_names) {
        const size_t sidx = shards.size();
        MappedShard ms = mmap_file(model_dir + "/" + sname);
        if (ms.file_size < 8) throw std::runtime_error("Corrupt safetensors shard: " + sname);
        uint64_t hdr_len = 0;
        std::memcpy(&hdr_len, ms.data, 8);
        if (8 + hdr_len > ms.file_size) throw std::runtime_error("Header exceeds shard size: " + sname);
        ms.data_base = 8 + static_cast<size_t>(hdr_len);

        std::string_view hdr_sv(static_cast<const char*>(ms.data) + 8, static_cast<size_t>(hdr_len));
        auto hdr_json = json::parse(hdr_sv);
        for (const auto& [key, val] : hdr_json.as_object()) {
            if (key == "__metadata__") continue;
            if (is_vision_key(key)) {
                ++skipped_vision;
                continue;
            }
            if (!is_gpu_whitelist_key(key) && key != "model.language_model.embed_tokens.weight") {
                continue;
            }
            TensorLoc loc;
            loc.shard_idx = sidx;
            loc.dtype = val.at("dtype").as_string();
            for (const auto& d : val.at("shape").as_array()) loc.shape.push_back(d.as_i64());
            const auto& offs = val.at("data_offsets").as_array();
            if (offs.size() != 2) {
                throw std::runtime_error("Invalid data_offsets for tensor " + key + " in " + sname);
            }
            const int64_t raw_b0 = offs[0].as_i64();
            const int64_t raw_b1 = offs[1].as_i64();
            if (raw_b0 < 0 || raw_b1 < raw_b0) {
                throw std::runtime_error("Invalid data_offsets range for tensor " + key + " in " + sname);
            }
            const size_t b0 = static_cast<size_t>(raw_b0);
            const size_t b1 = static_cast<size_t>(raw_b1);
            if (b1 > ms.file_size - ms.data_base) {
                throw std::runtime_error("Tensor data_offsets exceed shard size for " + key + " in " + sname);
            }
            loc.offset = b0;
            loc.nbytes = b1 - b0;
            tensors.emplace(key, std::move(loc));
        }
        shards.push_back(std::move(ms));
    }

    auto require_tensor = [&](const std::string& key) -> const TensorLoc& {
        auto it = tensors.find(key);
        if (it == tensors.end()) throw std::runtime_error("Missing required tensor: " + key);
        return it->second;
    };

    auto raw_ptr = [&](const TensorLoc& loc) -> const uint8_t* {
        return static_cast<const uint8_t*>(shards[loc.shard_idx].data) +
               shards[loc.shard_idx].data_base + loc.offset;
    };

    size_t pool_cursor = 0;
    std::map<std::string, size_t> gpu_offsets;
    size_t loaded_gpu_tensors = 0;
    size_t raw_gpu_bytes = 0;

    for (const auto& [key, loc] : tensors) {
        if (!is_gpu_whitelist_key(key)) continue;
        if (key.ends_with(".mul1")) {
            if (loc.dtype != "I32" || loc.nbytes != 4) {
                throw std::runtime_error("Unexpected mul1 metadata for " + key);
            }
            uint32_t mul = 0;
            std::memcpy(&mul, raw_ptr(loc), 4);
            if (mul != kMul1Multiplier) {
                throw std::runtime_error("Unsupported mul1 multiplier in " + key);
            }
            continue;
        }
        size_t alloc_bytes = loc.nbytes;
        if (key == "model.language_model.norm.weight" || is_centered_layer_norm_key(key)) {
            if (loc.dtype != "BF16") throw std::runtime_error("Expected BF16 norm tensor: " + key);
            alloc_bytes = (loc.nbytes / 2) * sizeof(float);
        }
        pool_cursor = align_up(pool_cursor, 256);
        gpu_offsets[key] = pool_cursor;
        pool_cursor += alloc_bytes;
        raw_gpu_bytes += loc.nbytes;
        ++loaded_gpu_tensors;
    }

    ModelWeights mw;
    mw.gpu_pool_bytes = align_up(pool_cursor, 256);
    mw.skipped_vision_tensors = skipped_vision;
    mw.loaded_gpu_tensors = loaded_gpu_tensors;
    CUDA_CHECK(cudaMalloc(&mw.gpu_pool, mw.gpu_pool_bytes));

    uint8_t* pool_base = static_cast<uint8_t*>(mw.gpu_pool);
    std::vector<float> norm_tmp;

    for (const auto& [key, off] : gpu_offsets) {
        const TensorLoc& loc = tensors.at(key);
        const uint8_t* src = raw_ptr(loc);
        if (key == "model.language_model.norm.weight" || is_centered_layer_norm_key(key)) {
            const bool add_one = is_centered_layer_norm_key(key);
            const size_t n = loc.nbytes / 2;
            norm_tmp.resize(n);
            const uint16_t* bf = reinterpret_cast<const uint16_t*>(src);
            for (size_t i = 0; i < n; ++i) {
                float v = bf16_bits_to_f32(bf[i]);
                norm_tmp[i] = add_one ? (1.0f + v) : v;
            }
            CUDA_CHECK(cudaMemcpy(pool_base + off, norm_tmp.data(), n * sizeof(float), cudaMemcpyHostToDevice));
        } else {
            CUDA_CHECK(cudaMemcpy(pool_base + off, src, loc.nbytes, cudaMemcpyHostToDevice));
        }
    }

    const TensorLoc& emb_loc = require_tensor("model.language_model.embed_tokens.weight");
    if (emb_loc.dtype != "BF16" || emb_loc.shape.size() != 2 ||
        emb_loc.shape[0] != cfg.vocab_size || emb_loc.shape[1] != cfg.hidden_size) {
        throw std::runtime_error("Unexpected embed_tokens shape/dtype");
    }
    mw.embed_tokens_bytes = emb_loc.nbytes;
    CUDA_CHECK(cudaHostAlloc(
        reinterpret_cast<void**>(&mw.embed_tokens_host),
        mw.embed_tokens_bytes,
        cudaHostAllocMapped | cudaHostAllocPortable));
    void* dev_ptr = nullptr;
    CUDA_CHECK(cudaHostGetDevicePointer(&dev_ptr, mw.embed_tokens_host, 0));
    mw.embed_tokens_dev = static_cast<const uint16_t*>(dev_ptr);
    std::memcpy(mw.embed_tokens_host, raw_ptr(emb_loc), mw.embed_tokens_bytes);

    auto bind_exl3 = [&](const std::string& prefix, int expected_in, int expected_out_min) -> Exl3Linear {
        Exl3Linear w;
        const auto& tl = require_tensor(prefix + ".trellis");
        const auto& sl = require_tensor(prefix + ".suh");
        const auto& vl = require_tensor(prefix + ".svh");
        if (tl.dtype != "I16" || tl.shape.size() != 3 || sl.dtype != "F16" || vl.dtype != "F16") {
            throw std::runtime_error("Unexpected EXL3 dtype/rank for " + prefix);
        }
        const int64_t k = tl.shape[0] * 16;
        const int64_t n_pad = tl.shape[1] * 16;
        const int64_t tile_u16 = tl.shape[2];
        if (k != expected_in || n_pad < expected_out_min || sl.shape[0] != k || vl.shape[0] != n_pad) {
            throw std::runtime_error("Shape mismatch for EXL3 tensor " + prefix);
        }
        if (!is_supported_w16(tile_u16)) {
            throw std::runtime_error("Unsupported trellis tile_u16=" + std::to_string(tile_u16) + " for " + prefix);
        }

        w.in_features = static_cast<int>(k);
        w.out_features_padded = static_cast<int>(n_pad);
        w.w16 = static_cast<int>(tile_u16);
        w.trellis = reinterpret_cast<const uint32_t*>(pool_base + gpu_offsets.at(prefix + ".trellis"));
        w.suh = reinterpret_cast<const half*>(pool_base + gpu_offsets.at(prefix + ".suh"));
        w.svh = reinterpret_cast<const half*>(pool_base + gpu_offsets.at(prefix + ".svh"));
        return w;
    };

    auto bind_norm = [&](const std::string& key) -> const float* {
        const auto& nl = require_tensor(key);
        if (nl.shape.size() != 1 || nl.shape[0] != cfg.hidden_size) {
            throw std::runtime_error("Norm shape mismatch for " + key);
        }
        return reinterpret_cast<const float*>(pool_base + gpu_offsets.at(key));
    };

    mw.layers.resize(cfg.num_hidden_layers);
    for (int i = 0; i < cfg.num_hidden_layers; ++i) {
        const std::string p = "model.language_model.layers." + std::to_string(i);
        LayerWeights& lw = mw.layers[i];
        lw.input_ln = bind_norm(p + ".input_layernorm.weight");
        lw.post_attn_ln = bind_norm(p + ".post_attention_layernorm.weight");
        lw.pre_ffn_ln = bind_norm(p + ".pre_feedforward_layernorm.weight");
        lw.post_ffn_ln = bind_norm(p + ".post_feedforward_layernorm.weight");

        lw.q_proj = bind_exl3(p + ".self_attn.q_proj", cfg.hidden_size, cfg.q_dim());
        lw.k_proj = bind_exl3(p + ".self_attn.k_proj", cfg.hidden_size, cfg.kv_dim());
        lw.v_proj = bind_exl3(p + ".self_attn.v_proj", cfg.hidden_size, cfg.kv_dim());
        lw.attn_gate_proj = bind_exl3(p + ".self_attn.gate_proj", cfg.hidden_size, cfg.q_dim());
        lw.o_proj = bind_exl3(p + ".self_attn.o_proj", cfg.q_dim(), cfg.hidden_size);

        lw.mlp_gate_proj = bind_exl3(p + ".mlp.gate_proj", cfg.hidden_size, cfg.intermediate_size);
        lw.mlp_up_proj = bind_exl3(p + ".mlp.up_proj", cfg.hidden_size, cfg.intermediate_size);
        lw.mlp_down_proj = bind_exl3(p + ".mlp.down_proj", cfg.intermediate_size, cfg.hidden_size);
    }

    mw.final_norm = bind_norm("model.language_model.norm.weight");
    mw.lm_head = bind_exl3("lm_head", cfg.hidden_size, cfg.vocab_size);

    std::printf("[Loader] Loaded %zu GPU tensors (raw=%.2f MiB, WeightsPool=%.2f MiB / %.3f GiB), "
                "skipped %zu vision tensors, mapped pinned embed_tokens=%.2f MiB (%.3f GiB), lm_head.out_pad=%d\n",
                mw.loaded_gpu_tensors,
                static_cast<double>(raw_gpu_bytes) / (1024.0 * 1024.0),
                static_cast<double>(mw.gpu_pool_bytes) / (1024.0 * 1024.0),
                static_cast<double>(mw.gpu_pool_bytes) / (1024.0 * 1024.0 * 1024.0),
                mw.skipped_vision_tensors,
                static_cast<double>(mw.embed_tokens_bytes) / (1024.0 * 1024.0),
                static_cast<double>(mw.embed_tokens_bytes) / (1024.0 * 1024.0 * 1024.0),
                mw.lm_head.out_features_padded);
    return mw;
}

}
