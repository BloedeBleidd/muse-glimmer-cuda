#include "vision_encoder.hpp"
#include "../common/cuda_utils.hpp"
#include "../common/json_min.hpp"
#include "../kernels/vision_kernels.cuh"

#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_STDIO
#include "stb_image.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <list>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace mge {

namespace {

constexpr double kPi = 3.14159265358979323846;

inline float bf16_to_f32(uint16_t u) {
    const uint32_t v = static_cast<uint32_t>(u) << 16;
    float f = 0.0f;
    std::memcpy(&f, &v, sizeof(f));
    return f;
}

inline int b64_val(unsigned char c) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
}

struct Sha256Digest {
    std::string hex;
    uint64_t lo = 0;
    uint64_t hi = 0;
};

Sha256Digest compute_sha256(const uint8_t* data, size_t len, int pw, int ph) {
    static constexpr uint32_t kK[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
    };
    uint32_t h[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    auto rotr = [](uint32_t x, unsigned n) { return (x >> n) | (x << (32 - n)); };
    auto compress = [&](const uint8_t blk[64]) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(blk[i * 4]) << 24) |
                   (static_cast<uint32_t>(blk[i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(blk[i * 4 + 2]) << 8) |
                   static_cast<uint32_t>(blk[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = hh + S1 + ch + kK[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    };

    uint8_t buf[64];
    size_t buf_n = 0;
    uint64_t total_len = 0;
    auto feed = [&](const uint8_t* p, size_t n) {
        total_len += n;
        size_t off = 0;
        if (buf_n > 0) {
            const size_t take = std::min(64 - buf_n, n);
            std::memcpy(buf + buf_n, p, take);
            buf_n += take;
            off += take;
            if (buf_n == 64) {
                compress(buf);
                buf_n = 0;
            }
        }
        while (off + 64 <= n) {
            compress(p + off);
            off += 64;
        }
        if (off < n) {
            buf_n = n - off;
            std::memcpy(buf, p + off, buf_n);
        }
    };

    feed(data, len);
    const std::string tag = "|" + std::to_string(pw) + "x" + std::to_string(ph);
    feed(reinterpret_cast<const uint8_t*>(tag.data()), tag.size());

    const uint64_t total_bits = total_len * 8;
    const uint8_t pad_80 = 0x80u;
    feed(&pad_80, 1);
    uint8_t zeros[64] = {};
    if (buf_n > 56) {
        feed(zeros, 64 - buf_n);
    }
    if (buf_n < 56) {
        feed(zeros, 56 - buf_n);
    }
    uint8_t len_be[8];
    for (int i = 0; i < 8; ++i) len_be[i] = static_cast<uint8_t>((total_bits >> ((7 - i) * 8)) & 0xFFu);
    feed(len_be, 8);

    Sha256Digest out;
    char hex[65];
    static constexpr char kHex[] = "0123456789abcdef";
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) {
            hex[i * 8 + j] = kHex[(h[i] >> ((7 - j) * 4)) & 0xFu];
        }
    }
    hex[64] = '\0';
    out.hex.assign(hex, 64);
    out.hi = (static_cast<uint64_t>(h[0]) << 32) | static_cast<uint64_t>(h[1]);
    out.lo = (static_cast<uint64_t>(h[2]) << 32) | static_cast<uint64_t>(h[3]);
    return out;
}

struct RawImageKey {
    uint64_t h0 = 0;
    uint64_t h1 = 0;
    size_t len = 0;
    bool operator==(const RawImageKey& o) const { return h0 == o.h0 && h1 == o.h1 && len == o.len; }
};

struct RawImageKeyHasher {
    size_t operator()(const RawImageKey& k) const noexcept {
        return static_cast<size_t>(k.h0 ^ (k.h1 * 0x9e3779b97f4a7c15ull) ^ (k.len * 0xbf58476d1ce4e5b9ull));
    }
};

RawImageKey hash_raw_bytes(const uint8_t* data, size_t len) {
    uint64_t h0 = 0xcbf29ce484222325ull ^ static_cast<uint64_t>(len);
    uint64_t h1 = 0x84222325cbf29ce4ull ^ (static_cast<uint64_t>(len) * 0x9e3779b97f4a7c15ull);
    size_t i = 0;
    for (; i + 8 <= len; i += 8) {
        uint64_t w = 0;
        std::memcpy(&w, data + i, 8);
        h0 = (h0 ^ w) * 0x100000001b3ull;
        h1 = (h1 ^ (w + 0x9e3779b97f4a7c15ull)) * 0xbf58476d1ce4e5b9ull;
    }
    for (; i < len; ++i) {
        h0 = (h0 ^ data[i]) * 0x100000001b3ull;
        h1 = (h1 ^ (static_cast<uint64_t>(data[i]) + 0x9e3779b9u)) * 0xbf58476d1ce4e5b9ull;
    }
    h0 ^= h0 >> 33;
    h0 *= 0xff51afd7ed558ccdull;
    h0 ^= h0 >> 33;
    h1 ^= h1 >> 33;
    h1 *= 0xc4ceb9fe1a85ec53ull;
    h1 ^= h1 >> 33;
    return RawImageKey{h0, h1, len};
}

std::pair<int, int> muse_smart_resize(int width, int height, int patch_size, int max_tokens) {
    double ideal_h = static_cast<double>(height) / static_cast<double>(patch_size);
    double ideal_w = static_cast<double>(width) / static_cast<double>(patch_size);
    const double ratio = (ideal_h > 0.0) ? (ideal_w / ideal_h) : 1.0;
    if (ideal_h * ideal_w > static_cast<double>(max_tokens)) {
        ideal_h = std::sqrt(static_cast<double>(max_tokens) / ratio);
        ideal_w = ideal_h * ratio;
    }
    const int hs[2] = {static_cast<int>(std::floor(ideal_h)), static_cast<int>(std::ceil(ideal_h))};
    const int ws[2] = {static_cast<int>(std::floor(ideal_w)), static_cast<int>(std::ceil(ideal_w))};
    const double target_ar = static_cast<double>(height) / static_cast<double>(std::max(1, width));
    int best_ph = 0;
    int best_pw = 0;
    double best_err = 1e30;
    for (int ph : hs) {
        for (int pw : ws) {
            if (ph < 1 || pw < 1 || ph * pw > max_tokens) continue;
            const double err = std::fabs(static_cast<double>(ph) / static_cast<double>(pw) - target_ar);
            if (err < best_err) {
                best_err = err;
                best_ph = ph;
                best_pw = pw;
            }
        }
    }
    if (best_ph == 0) {
        best_ph = std::max(1, static_cast<int>(std::llround(ideal_h)));
        best_pw = std::max(1, static_cast<int>(std::llround(ideal_w)));
    }
    return {best_pw * patch_size, best_ph * patch_size};
}

inline double lanczos3(double x) {
    if (x == 0.0) return 1.0;
    const double ax = std::fabs(x);
    if (ax >= 3.0) return 0.0;
    const double px = kPi * ax;
    return (std::sin(px) / px) * (std::sin(px / 3.0) / (px / 3.0));
}

struct ResampleTap {
    int start = 0;
    int count = 0;
    std::vector<float> weights;
};

std::vector<ResampleTap> build_lanczos3_taps(int src_len, int dst_len) {
    const double scale = static_cast<double>(src_len) / static_cast<double>(dst_len);
    const double filter_scale = std::max(1.0, scale);
    const double support = 3.0 * filter_scale;
    std::vector<ResampleTap> taps(static_cast<size_t>(dst_len));
    for (int dst = 0; dst < dst_len; ++dst) {
        const double center = (static_cast<double>(dst) + 0.5) * scale;
        const int left = std::max(0, static_cast<int>(std::floor(center - support)));
        const int right = std::min(src_len, static_cast<int>(std::ceil(center + support)));
        ResampleTap& t = taps[static_cast<size_t>(dst)];
        t.start = left;
        t.count = std::max(1, right - left);
        t.weights.resize(static_cast<size_t>(t.count));
        double sum = 0.0;
        for (int s = 0; s < t.count; ++s) {
            const double w = lanczos3((static_cast<double>(left + s) + 0.5 - center) / filter_scale);
            t.weights[static_cast<size_t>(s)] = static_cast<float>(w);
            sum += w;
        }
        const float inv = (sum != 0.0) ? static_cast<float>(1.0 / sum) : 1.0f;
        for (float& w : t.weights) w *= inv;
    }
    return taps;
}

std::vector<float> resize_and_normalize_chw(
    const uint8_t* rgb_u8,
    int src_w,
    int src_h,
    int dst_w,
    int dst_h
) {
    std::vector<float> out(static_cast<size_t>(3) * dst_h * dst_w);
    const size_t plane = static_cast<size_t>(dst_h) * dst_w;
    if (src_w == dst_w && src_h == dst_h) {
        for (int y = 0; y < dst_h; ++y) {
            for (int x = 0; x < dst_w; ++x) {
                const size_t si = (static_cast<size_t>(y) * src_w + x) * 3;
                const size_t di = static_cast<size_t>(y) * dst_w + x;
                out[0 * plane + di] = (static_cast<float>(rgb_u8[si + 0]) * (1.0f / 255.0f) - 0.5f) * 2.0f;
                out[1 * plane + di] = (static_cast<float>(rgb_u8[si + 1]) * (1.0f / 255.0f) - 0.5f) * 2.0f;
                out[2 * plane + di] = (static_cast<float>(rgb_u8[si + 2]) * (1.0f / 255.0f) - 0.5f) * 2.0f;
            }
        }
        return out;
    }

    const auto x_taps = build_lanczos3_taps(src_w, dst_w);
    const auto y_taps = build_lanczos3_taps(src_h, dst_h);
    std::vector<float> tmp(static_cast<size_t>(src_h) * dst_w * 3);

    for (int y = 0; y < src_h; ++y) {
        const uint8_t* row = rgb_u8 + static_cast<size_t>(y) * src_w * 3;
        float* dst_row = tmp.data() + static_cast<size_t>(y) * dst_w * 3;
        for (int x = 0; x < dst_w; ++x) {
            const ResampleTap& t = x_taps[static_cast<size_t>(x)];
            float r = 0.0f, g = 0.0f, b = 0.0f;
            for (int k = 0; k < t.count; ++k) {
                const float w = t.weights[static_cast<size_t>(k)];
                const size_t p = static_cast<size_t>(t.start + k) * 3;
                r += w * static_cast<float>(row[p + 0]);
                g += w * static_cast<float>(row[p + 1]);
                b += w * static_cast<float>(row[p + 2]);
            }
            dst_row[static_cast<size_t>(x) * 3 + 0] = r;
            dst_row[static_cast<size_t>(x) * 3 + 1] = g;
            dst_row[static_cast<size_t>(x) * 3 + 2] = b;
        }
    }

    for (int y = 0; y < dst_h; ++y) {
        const ResampleTap& t = y_taps[static_cast<size_t>(y)];
        for (int x = 0; x < dst_w; ++x) {
            float r = 0.0f, g = 0.0f, b = 0.0f;
            for (int k = 0; k < t.count; ++k) {
                const float w = t.weights[static_cast<size_t>(k)];
                const size_t p = (static_cast<size_t>(t.start + k) * dst_w + x) * 3;
                r += w * tmp[p + 0];
                g += w * tmp[p + 1];
                b += w * tmp[p + 2];
            }
            r = std::min(255.0f, std::max(0.0f, r));
            g = std::min(255.0f, std::max(0.0f, g));
            b = std::min(255.0f, std::max(0.0f, b));
            const size_t di = static_cast<size_t>(y) * dst_w + x;
            out[0 * plane + di] = (r * (1.0f / 255.0f) - 0.5f) * 2.0f;
            out[1 * plane + di] = (g * (1.0f / 255.0f) - 0.5f) * 2.0f;
            out[2 * plane + di] = (b * (1.0f / 255.0f) - 0.5f) * 2.0f;
        }
    }
    return out;
}

struct VisLayerPtrs {
    bool is_full = false;
    const uint16_t* n1_w = nullptr;
    const uint16_t* n1_b = nullptr;
    const uint16_t* n2_w = nullptr;
    const uint16_t* n2_b = nullptr;
    kernels::VisExl3View q, k, v, proj, fc1, fc2;
};

struct MappedHostArena {
    uint8_t* h_ptr = nullptr;
    uint8_t* d_ptr = nullptr;
    size_t cap_bytes = 0;

    ~MappedHostArena() {
        if (h_ptr) cudaFreeHost(h_ptr);
    }

    void ensure(size_t need_bytes) {
        if (need_bytes <= cap_bytes) return;
        if (h_ptr) {
            cudaFreeHost(h_ptr);
            h_ptr = nullptr;
            d_ptr = nullptr;
            cap_bytes = 0;
        }
        const size_t alloc_b = align_up(need_bytes, 4096);
        CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&h_ptr), alloc_b,
                                 cudaHostAllocMapped | cudaHostAllocPortable));
        void* dp = nullptr;
        CUDA_CHECK(cudaHostGetDevicePointer(&dp, h_ptr, 0));
        d_ptr = static_cast<uint8_t*>(dp);
        cap_bytes = alloc_b;
    }
};

}

struct VisionEncoder::Impl {
    static constexpr size_t kMaxProbeCache = 512;
    static constexpr size_t kMaxPreprocCache = 8;
    static constexpr size_t kMaxPreprocCacheBytes = size_t(96) * 1024 * 1024;
    static constexpr size_t kMaxEncodedCache = 8;

    struct PreprocEntry {
        ImageProbe probe;
        std::vector<float> rgb_chw;
        size_t bytes = 0;
        std::list<RawImageKey>::iterator lru_it;
    };

    std::string shard_path;
    bool loaded = false;

    void* h_vis_pinned = nullptr;
    void* d_vis_mapped = nullptr;
    size_t vis_bytes = 0;

    float* h_wt_pinned = nullptr;
    const float* d_wt_mapped = nullptr;
    const uint16_t* h_pos_emb = nullptr;
    const uint16_t* ln_pre_w = nullptr;
    const uint16_t* ln_pre_b = nullptr;
    const uint16_t* ln_post_w = nullptr;
    const uint16_t* ln_post_b = nullptr;
    VisLayerPtrs layers[kernels::kVisLayers];
    kernels::VisExl3View ad_fc1{}, ad_fc2{}, proj{};

    MappedHostArena host_work;

    std::mutex probe_mu;
    std::list<RawImageKey> probe_lru;
    std::unordered_map<RawImageKey, std::pair<ImageProbe, std::list<RawImageKey>::iterator>, RawImageKeyHasher> probe_cache;

    std::mutex preproc_mu;
    size_t preproc_bytes = 0;
    std::list<RawImageKey> preproc_lru;
    std::unordered_map<RawImageKey, PreprocEntry, RawImageKeyHasher> preproc_cache;

    std::mutex encoded_mu;
    std::list<RawImageKey> encoded_lru;
    std::unordered_map<RawImageKey, std::pair<std::shared_ptr<const EncodedImage>, std::list<RawImageKey>::iterator>, RawImageKeyHasher> encoded_cache;

    ~Impl() {
        if (h_wt_pinned) cudaFreeHost(h_wt_pinned);
        if (h_vis_pinned) cudaFreeHost(h_vis_pinned);
    }

    void ensure_loaded() {
        if (loaded) return;
        auto t0 = std::chrono::steady_clock::now();

        std::string resolved = shard_path;
        if (std::filesystem::is_directory(resolved)) {
            resolved += "/model-vision-exl3.safetensors";
        }
        int fd = open(resolved.c_str(), O_RDONLY);
        if (fd < 0) {
            throw std::runtime_error("Vision EXL3 shard not found: " + resolved);
        }
        struct stat st{};
        if (fstat(fd, &st) != 0 || st.st_size < 8) {
            close(fd);
            throw std::runtime_error("Invalid vision EXL3 shard: " + resolved);
        }
        const size_t fsize = static_cast<size_t>(st.st_size);
        void* mapped = mmap(nullptr, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
        if (mapped == MAP_FAILED) {
            close(fd);
            throw std::runtime_error("mmap failed on vision shard: " + resolved);
        }
        (void)madvise(mapped, fsize, MADV_SEQUENTIAL | MADV_WILLNEED);

        struct UnmapGuard {
            int fd;
            void* p;
            size_t n;
            ~UnmapGuard() {
                if (p && p != MAP_FAILED) munmap(p, n);
                if (fd >= 0) close(fd);
            }
        } ug{fd, mapped, fsize};

        uint64_t hdr_len = 0;
        std::memcpy(&hdr_len, mapped, 8);
        if (8 + hdr_len > fsize) throw std::runtime_error("Corrupt vision safetensors header");
        const size_t data_base = 8 + static_cast<size_t>(hdr_len);
        std::string_view hdr_sv(static_cast<const char*>(mapped) + 8, static_cast<size_t>(hdr_len));
        auto hdr_json = json::parse(hdr_sv);

        struct Item {
            std::string name;
            size_t off = 0;
            size_t bytes = 0;
            size_t dst = 0;
        };
        std::vector<Item> plan;
        size_t cursor = 0;
        for (const auto& [k, v] : hdr_json.as_object()) {
            if (k == "__metadata__" || !k.starts_with("model.vision_")) continue;
            const auto& offs = v.at("data_offsets").as_array();
            if (offs.size() != 2) continue;
            const int64_t b0 = offs[0].as_i64();
            const int64_t b1 = offs[1].as_i64();
            if (b0 < 0 || b1 < b0 || static_cast<size_t>(b1) > fsize - data_base) {
                throw std::runtime_error("Out-of-range vision tensor offset: " + k);
            }
            const size_t sz = static_cast<size_t>(b1 - b0);
            plan.push_back({k, static_cast<size_t>(b0), sz, cursor});
            cursor = align_up(cursor + sz, 256);
        }
        if (plan.empty()) {
            throw std::runtime_error("No model.vision_* tensors found in " + resolved);
        }

        vis_bytes = cursor;
        CUDA_CHECK(cudaHostAlloc(&h_vis_pinned, vis_bytes, cudaHostAllocMapped | cudaHostAllocPortable));
        CUDA_CHECK(cudaHostGetDevicePointer(&d_vis_mapped, h_vis_pinned, 0));

        std::sort(plan.begin(), plan.end(), [](const Item& a, const Item& b) { return a.off < b.off; });
        std::unordered_map<std::string, void*> h_ptrs;
        std::unordered_map<std::string, void*> d_ptrs;
        std::unordered_map<std::string, size_t> t_bytes;
        const uint8_t* src_base = static_cast<const uint8_t*>(mapped) + data_base;

        for (const auto& it : plan) {
            uint8_t* hd = static_cast<uint8_t*>(h_vis_pinned) + it.dst;
            uint8_t* dd = static_cast<uint8_t*>(d_vis_mapped) + it.dst;
            std::memcpy(hd, src_base + it.off, it.bytes);
            h_ptrs[it.name] = hd;
            d_ptrs[it.name] = dd;
            t_bytes[it.name] = it.bytes;
        }

        auto get_d = [&](const std::string& n) -> void* {
            auto it = d_ptrs.find(n);
            if (it == d_ptrs.end()) throw std::runtime_error("Missing vision tensor: " + n);
            return it->second;
        };
        auto get_exl3 = [&](const std::string& pfx, bool has_bias) -> kernels::VisExl3View {
            kernels::VisExl3View e{};
            e.trellis = static_cast<const uint32_t*>(get_d(pfx + ".trellis"));
            e.suh = static_cast<const half*>(get_d(pfx + ".suh"));
            e.svh = static_cast<const half*>(get_d(pfx + ".svh"));
            e.bias = has_bias ? static_cast<const uint16_t*>(get_d(pfx + ".bias")) : nullptr;
            e.tr_bytes = t_bytes.at(pfx + ".trellis");
            return e;
        };

        const uint16_t* h_patch_w = static_cast<const uint16_t*>(
            h_ptrs.at("model.vision_tower.patch_embedder.patch_embedding.weight"));
        h_pos_emb = static_cast<const uint16_t*>(
            h_ptrs.at("model.vision_tower.patch_embedder.position_embedding_table.weight"));
        ln_pre_w = static_cast<const uint16_t*>(get_d("model.vision_tower.ln_pre.weight"));
        ln_pre_b = static_cast<const uint16_t*>(get_d("model.vision_tower.ln_pre.bias"));
        ln_post_w = static_cast<const uint16_t*>(get_d("model.vision_tower.ln_post.weight"));
        ln_post_b = static_cast<const uint16_t*>(get_d("model.vision_tower.ln_post.bias"));

        const size_t wt_elems = static_cast<size_t>(588) * kernels::kVisH;
        CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&h_wt_pinned), wt_elems * sizeof(float),
                                 cudaHostAllocMapped | cudaHostAllocPortable));
        void* wt_dp = nullptr;
        CUDA_CHECK(cudaHostGetDevicePointer(&wt_dp, h_wt_pinned, 0));
        d_wt_mapped = static_cast<const float*>(wt_dp);
        for (int oc = 0; oc < kernels::kVisH; ++oc) {
            const uint16_t* w0 = h_patch_w + static_cast<size_t>(oc) * 1176;
            const uint16_t* w1 = w0 + 588;
            for (int k = 0; k < 588; ++k) {
                h_wt_pinned[static_cast<size_t>(k) * kernels::kVisH + oc] = bf16_to_f32(w0[k]) + bf16_to_f32(w1[k]);
            }
        }

        for (int l = 0; l < kernels::kVisLayers; ++l) {
            const std::string p = "model.vision_tower.layers." + std::to_string(l);
            layers[l].is_full = (l == kernels::kVisLayers - 1) || ((l + 1) % 4 == 0);
            layers[l].n1_w = static_cast<const uint16_t*>(get_d(p + ".norm1.weight"));
            layers[l].n1_b = static_cast<const uint16_t*>(get_d(p + ".norm1.bias"));
            layers[l].n2_w = static_cast<const uint16_t*>(get_d(p + ".norm2.weight"));
            layers[l].n2_b = static_cast<const uint16_t*>(get_d(p + ".norm2.bias"));
            layers[l].q = get_exl3(p + ".attn.q_proj", true);
            layers[l].k = get_exl3(p + ".attn.k_proj", true);
            layers[l].v = get_exl3(p + ".attn.v_proj", true);
            layers[l].proj = get_exl3(p + ".attn.proj", true);
            layers[l].fc1 = get_exl3(p + ".mlp.fc1", true);
            layers[l].fc2 = get_exl3(p + ".mlp.fc2", true);
        }
        ad_fc1 = get_exl3("model.vision_adapter.fc1", false);
        ad_fc2 = get_exl3("model.vision_adapter.fc2", false);
        proj = get_exl3("model.vision_projection", false);

        loaded = true;
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("[Vision] Lazy-loaded %.3f GiB (6-bpw EXL3) into mapped host RAM (0 B VRAM) in %.2f s\n",
                    static_cast<double>(vis_bytes) / (1024.0 * 1024.0 * 1024.0), sec);
        std::fflush(stdout);
    }

    void decode_and_preprocess(
        const uint8_t* data,
        size_t len,
        int max_tokens,
        ImageProbe& out_probe,
        std::vector<float>& out_rgb_chw
    ) {
        int orig_w = 0, orig_h = 0, comp = 0;
        stbi_uc* pixels = stbi_load_from_memory(data, static_cast<int>(len), &orig_w, &orig_h, &comp, 3);
        if (!pixels || orig_w <= 0 || orig_h <= 0) {
            throw std::runtime_error("Failed to decode image bytes");
        }
        struct StbiGuard {
            stbi_uc* p;
            ~StbiGuard() { if (p) stbi_image_free(p); }
        } guard{pixels};

        const auto [nw, nh] = muse_smart_resize(orig_w, orig_h, 28, max_tokens);
        out_rgb_chw = resize_and_normalize_chw(pixels, orig_w, orig_h, nw, nh);

        const Sha256Digest dig = compute_sha256(data, len, nw, nh);
        out_probe.orig_w = orig_w;
        out_probe.orig_h = orig_h;
        out_probe.preproc_w = nw;
        out_probe.preproc_h = nh;
        out_probe.n_tokens = (nw / 28) * (nh / 28);
        out_probe.sha256_hex = dig.hex;
        out_probe.digest_lo = dig.lo;
        out_probe.digest_hi = dig.hi;
    }
};

VisionEncoder::VisionEncoder(const std::string& vision_shard_path, int image_max_tokens)
    : impl_(std::make_unique<Impl>()),
      image_max_tokens_(std::max(16, std::min(4096, image_max_tokens))) {
    impl_->shard_path = vision_shard_path;
    std::string check = vision_shard_path;
    if (std::filesystem::is_directory(check)) check += "/model-vision-exl3.safetensors";
    if (!std::filesystem::exists(check)) {
        throw std::runtime_error("Vision EXL3 shard does not exist: " + check);
    }
}

VisionEncoder::~VisionEncoder() = default;

ImageProbe VisionEncoder::probe_image_bytes(const uint8_t* data, size_t len) {
    if (!data || len == 0) throw std::runtime_error("Empty image payload");
    const RawImageKey key = hash_raw_bytes(data, len);
    {
        std::lock_guard<std::mutex> lk(impl_->probe_mu);
        auto it = impl_->probe_cache.find(key);
        if (it != impl_->probe_cache.end()) {
            impl_->probe_lru.splice(impl_->probe_lru.begin(), impl_->probe_lru, it->second.second);
            return it->second.first;
        }
    }

    ImageProbe probe;
    std::vector<float> rgb_chw;
    impl_->decode_and_preprocess(data, len, image_max_tokens_, probe, rgb_chw);

    {
        std::lock_guard<std::mutex> lk(impl_->probe_mu);
        if (impl_->probe_cache.find(key) == impl_->probe_cache.end()) {
            if (impl_->probe_cache.size() >= Impl::kMaxProbeCache) {
                impl_->probe_cache.erase(impl_->probe_lru.back());
                impl_->probe_lru.pop_back();
            }
            impl_->probe_lru.push_front(key);
            impl_->probe_cache.emplace(key, std::make_pair(probe, impl_->probe_lru.begin()));
        }
    }

    const size_t rgb_bytes = rgb_chw.size() * sizeof(float);
    if (rgb_bytes <= Impl::kMaxPreprocCacheBytes) {
        std::lock_guard<std::mutex> lk(impl_->preproc_mu);
        if (impl_->preproc_cache.find(key) == impl_->preproc_cache.end()) {
            while (!impl_->preproc_lru.empty() &&
                   (impl_->preproc_cache.size() >= Impl::kMaxPreprocCache ||
                    impl_->preproc_bytes + rgb_bytes > Impl::kMaxPreprocCacheBytes)) {
                auto old_it = impl_->preproc_cache.find(impl_->preproc_lru.back());
                if (old_it != impl_->preproc_cache.end()) {
                    impl_->preproc_bytes -= old_it->second.bytes;
                    impl_->preproc_cache.erase(old_it);
                }
                impl_->preproc_lru.pop_back();
            }
            impl_->preproc_lru.push_front(key);
            Impl::PreprocEntry ent;
            ent.probe = probe;
            ent.rgb_chw = std::move(rgb_chw);
            ent.bytes = rgb_bytes;
            ent.lru_it = impl_->preproc_lru.begin();
            impl_->preproc_bytes += rgb_bytes;
            impl_->preproc_cache.emplace(key, std::move(ent));
        }
    }

    return probe;
}

std::shared_ptr<const EncodedImage> VisionEncoder::lookup_cached(const uint8_t* data, size_t len) {
    if (!data || len == 0) return nullptr;
    const RawImageKey key = hash_raw_bytes(data, len);
    std::lock_guard<std::mutex> lk(impl_->encoded_mu);
    auto it = impl_->encoded_cache.find(key);
    if (it == impl_->encoded_cache.end()) return nullptr;
    impl_->encoded_lru.splice(impl_->encoded_lru.begin(), impl_->encoded_lru, it->second.second);
    return it->second.first;
}

std::shared_ptr<const EncodedImage> VisionEncoder::encode_image_bytes(
    const uint8_t* data,
    size_t len,
    const VisionScratchPools& pools,
    cudaStream_t stream,
    bool* cache_hit
) {
    if (cache_hit) *cache_hit = false;
    if (!data || len == 0) throw std::runtime_error("Empty image payload");
    const RawImageKey key = hash_raw_bytes(data, len);

    if (auto cached = lookup_cached(data, len)) {
        if (cache_hit) *cache_hit = true;
        return cached;
    }

    ImageProbe probe;
    std::vector<float> rgb_chw;
    {
        std::lock_guard<std::mutex> lk(impl_->preproc_mu);
        auto it = impl_->preproc_cache.find(key);
        if (it != impl_->preproc_cache.end()) {
            impl_->preproc_lru.splice(impl_->preproc_lru.begin(), impl_->preproc_lru, it->second.lru_it);
            probe = it->second.probe;
            rgb_chw = it->second.rgb_chw;
        }
    }
    if (rgb_chw.empty()) {
        impl_->decode_and_preprocess(data, len, image_max_tokens_, probe, rgb_chw);
    }

    std::lock_guard<std::mutex> gpu_lk(gpu_encode_mu_);
    if (auto cached = lookup_cached(data, len)) {
        if (cache_hit) *cache_hit = true;
        return cached;
    }

    impl_->ensure_loaded();
    auto t0 = std::chrono::steady_clock::now();

    const int H = probe.preproc_h;
    const int W = probe.preproc_w;
    const int gh = H / kernels::kVisPatch;
    const int gw = W / kernels::kVisPatch;
    const int N = gh * gw;
    const int Np = (N + 15) & ~15;
    const int Nm = (gh / 2) * (gw / 2);
    const int Nmp = (Nm + 15) & ~15;

    constexpr size_t kMinOverlay = 24ull * 1024ull * 1024ull;
    if (!pools.overlay_ptr || pools.overlay_bytes < kMinOverlay) {
        throw std::runtime_error("Insufficient idle engine overlay for zero-VRAM vision encoding");
    }

    struct BumpPool {
        uint8_t* base = nullptr;
        size_t cap = 0;
        size_t cur = 0;

        void* try_alloc(size_t bytes) {
            const size_t aligned = align_up(cur, 256);
            if (!base || aligned + bytes > cap) return nullptr;
            cur = aligned + bytes;
            return base + aligned;
        }
    };

    BumpPool ov_pool{static_cast<uint8_t*>(pools.overlay_ptr), pools.overlay_bytes, 0};
    BumpPool st_pool{static_cast<uint8_t*>(pools.stage_ptr), pools.stage_bytes, 0};
    BumpPool a0_pool{static_cast<uint8_t*>(pools.aux0_ptr), pools.aux0_bytes, 0};
    BumpPool a1_pool{static_cast<uint8_t*>(pools.aux1_ptr), pools.aux1_bytes, 0};

    auto ov_fixed = [&](auto*& p, size_t elems) {
        using T = std::remove_pointer_t<std::remove_reference_t<decltype(p)>>;
        p = static_cast<T*>(ov_pool.try_alloc(elems * sizeof(T)));
        if (!p) throw std::runtime_error("Vision fixed overlay staging overflow");
    };

    half* d_suh_st = nullptr;
    half* d_svh_st = nullptr;
    uint16_t* d_nw_st = nullptr;
    uint16_t* d_nb_st = nullptr;
    uint16_t* d_bias_st = nullptr;
    ov_fixed(d_suh_st, kernels::kVisI);
    ov_fixed(d_svh_st, kernels::kVisI);
    ov_fixed(d_nw_st, kernels::kVisH);
    ov_fixed(d_nb_st, kernels::kVisH);
    ov_fixed(d_bias_st, kernels::kVisI);
    const size_t ov_base_cur = align_up(ov_pool.cur, 256);

    const size_t f32_nh_bytes = static_cast<size_t>(Np) * kernels::kVisH * sizeof(float);
    const size_t f16_nh_bytes = static_cast<size_t>(Np) * kernels::kVisH * sizeof(half);
    const size_t idx_bytes = static_cast<size_t>(N) * sizeof(int32_t);

    const size_t host_need =
        align_up(static_cast<size_t>(N) * 588 * sizeof(float), 256) +
        align_up(f32_nh_bytes, 256) * 4 +
        align_up(f16_nh_bytes, 256) * 3 +
        align_up(idx_bytes, 256) * 6 +
        align_up(static_cast<size_t>(Nmp) * kernels::kVisMergedDim * sizeof(float), 256) +
        align_up(static_cast<size_t>(Nmp) * kernels::kVisProjDim * sizeof(float), 256) * 2 +
        align_up(static_cast<size_t>(Nmp) * kH * sizeof(float), 256) +
        align_up(static_cast<size_t>(Nm) * kH * sizeof(uint16_t), 256) + 8192;
    impl_->host_work.ensure(host_need);

    size_t hw_cur = 0;
    auto hw_take = [&](auto*& hp, auto*& dp, size_t elems) {
        hw_cur = align_up(hw_cur, 256);
        using T = std::remove_pointer_t<std::remove_reference_t<decltype(hp)>>;
        hp = reinterpret_cast<T*>(impl_->host_work.h_ptr + hw_cur);
        dp = reinterpret_cast<T*>(impl_->host_work.d_ptr + hw_cur);
        hw_cur += elems * sizeof(T);
    };
    auto hw_dev_only = [&](size_t bytes) -> void* {
        hw_cur = align_up(hw_cur, 256);
        void* dp = impl_->host_work.d_ptr + hw_cur;
        hw_cur += bytes;
        return dp;
    };

    float *h_pos_init = nullptr, *d_pos_init = nullptr;
    float *h_patches = nullptr, *d_patches = nullptr;
    int32_t *h_win_idx = nullptr, *d_win_idx_h = nullptr;
    int32_t *h_inv_idx = nullptr, *d_inv_idx_h = nullptr;
    int32_t *h_ws = nullptr, *d_ws_h = nullptr;
    int32_t *h_we = nullptr, *d_we_h = nullptr;
    int32_t *h_pw = nullptr, *d_pw_h = nullptr;
    int32_t *h_ph = nullptr, *d_ph_h = nullptr;
    uint16_t *h_out_bf16 = nullptr, *d_out_bf16 = nullptr;

    hw_take(h_pos_init, d_pos_init, static_cast<size_t>(Np) * kernels::kVisH);
    hw_take(h_patches, d_patches, static_cast<size_t>(N) * 588);
    hw_take(h_win_idx, d_win_idx_h, static_cast<size_t>(N));
    hw_take(h_inv_idx, d_inv_idx_h, static_cast<size_t>(N));
    hw_take(h_ws, d_ws_h, static_cast<size_t>(N));
    hw_take(h_we, d_we_h, static_cast<size_t>(N));
    hw_take(h_pw, d_pw_h, static_cast<size_t>(N));
    hw_take(h_ph, d_ph_h, static_cast<size_t>(N));
    hw_take(h_out_bf16, d_out_bf16, static_cast<size_t>(Nm) * kH);

    auto vram_or_host = [&](size_t bytes, BumpPool* p0, BumpPool* p1 = nullptr, BumpPool* p2 = nullptr) -> void* {
        if (p0) {
            if (void* p = p0->try_alloc(bytes)) return p;
        }
        if (p1) {
            if (void* p = p1->try_alloc(bytes)) return p;
        }
        if (p2) {
            if (void* p = p2->try_alloc(bytes)) return p;
        }
        return hw_dev_only(bytes);
    };

    float* d_x = static_cast<float*>(vram_or_host(f32_nh_bytes, &st_pool, &a0_pool));
    const size_t st_after_x = align_up(st_pool.cur, 256);
    const size_t a0_after_x = align_up(a0_pool.cur, 256);

    int32_t* d_win_idx = static_cast<int32_t*>(vram_or_host(idx_bytes, &a1_pool, &a0_pool, &st_pool));
    int32_t* d_inv_idx = static_cast<int32_t*>(vram_or_host(idx_bytes, &a1_pool, &a0_pool, &st_pool));
    int32_t* d_ws = static_cast<int32_t*>(vram_or_host(idx_bytes, &a1_pool, &a0_pool, &st_pool));
    int32_t* d_we = static_cast<int32_t*>(vram_or_host(idx_bytes, &a1_pool, &a0_pool, &st_pool));
    int32_t* d_pw = static_cast<int32_t*>(vram_or_host(idx_bytes, &a1_pool, &a0_pool, &st_pool));
    int32_t* d_ph = static_cast<int32_t*>(vram_or_host(idx_bytes, &a1_pool, &a0_pool, &st_pool));
    const size_t st_after_meta = align_up(st_pool.cur, 256);
    const size_t a0_after_meta = align_up(a0_pool.cur, 256);
    const size_t a1_after_meta = align_up(a1_pool.cur, 256);

    half* d_k = static_cast<half*>(vram_or_host(f16_nh_bytes, &st_pool, &a0_pool, &a1_pool));
    half* d_v = static_cast<half*>(vram_or_host(f16_nh_bytes, &st_pool, &a0_pool, &a1_pool));
    half* d_q = static_cast<half*>(vram_or_host(f16_nh_bytes, &st_pool, &a0_pool, &a1_pool));

    constexpr size_t kAttnWStageBytes = 2ull * 1024ull * 1024ull;
    constexpr size_t kAttnXrotElems = 512ull * kernels::kVisH;
    ov_pool.cur = ov_base_cur;
    uint32_t* d_wstage_attn = static_cast<uint32_t*>(ov_pool.try_alloc(kAttnWStageBytes));
    half* d_xrot_attn = static_cast<half*>(ov_pool.try_alloc(kAttnXrotElems * sizeof(half)));
    float* d_tmp_attn = static_cast<float*>(vram_or_host(f32_nh_bytes, &ov_pool));

    st_pool.cur = st_after_meta;
    a0_pool.cur = a0_after_meta;
    a1_pool.cur = a1_after_meta;
    float* d_tmp_mlp = static_cast<float*>(vram_or_host(f32_nh_bytes, &st_pool, &a0_pool));

    constexpr size_t kMlpWStageBytes = 20ull * 1024ull * 1024ull;
    ov_pool.cur = ov_base_cur;
    uint32_t* d_wstage_mlp = static_cast<uint32_t*>(ov_pool.try_alloc(kMlpWStageBytes));
    const size_t ov_mlp_rem = (ov_pool.cap > align_up(ov_pool.cur, 256)) ? (ov_pool.cap - align_up(ov_pool.cur, 256)) : 0;
    const size_t bytes_per_mlp_row = static_cast<size_t>(kernels::kVisI) * (sizeof(float) + sizeof(half));
    const int kMlpChunk = std::max(16, std::min(Np, static_cast<int>(ov_mlp_rem / bytes_per_mlp_row) & ~15));
    const size_t kMlpXrotElems = static_cast<size_t>(kMlpChunk) * kernels::kVisI;
    float* d_mlp = static_cast<float*>(ov_pool.try_alloc(static_cast<size_t>(kMlpChunk) * kernels::kVisI * sizeof(float)));
    half* d_xrot_mlp = static_cast<half*>(ov_pool.try_alloc(kMlpXrotElems * sizeof(half)));

    std::memset(h_pos_init, 0, static_cast<size_t>(N) * kernels::kVisH * sizeof(float));
    for (int py = 0; py < gh; ++py) {
        const float hy = (static_cast<float>(py) + 0.5f) *
                         (static_cast<float>(kernels::kVisPosSide) / static_cast<float>(gh)) - 0.5f;
        const int y0 = static_cast<int>(std::floor(hy));
        const int y1 = y0 + 1;
        const float fy = hy - static_cast<float>(y0);
        for (int px = 0; px < gw; ++px) {
            const int idx = py * gw + px;
            float* p = h_patches + static_cast<size_t>(idx) * 588;
            for (int c = 0; c < 3; ++c) {
                for (int dy = 0; dy < kernels::kVisPatch; ++dy) {
                    const float* row_rgb = rgb_chw.data() +
                        static_cast<size_t>(c * H + py * kernels::kVisPatch + dy) * W + (px * kernels::kVisPatch);
                    std::memcpy(p + c * 196 + dy * kernels::kVisPatch, row_rgb, kernels::kVisPatch * sizeof(float));
                }
            }
            const float wx = (static_cast<float>(px) + 0.5f) *
                             (static_cast<float>(kernels::kVisPosSide) / static_cast<float>(gw)) - 0.5f;
            const int x0 = static_cast<int>(std::floor(wx));
            const int x1 = x0 + 1;
            const float fx = wx - static_cast<float>(x0);
            const int ys[2] = {y0, y1};
            const int xs[2] = {x0, x1};
            const float wy[2] = {1.0f - fy, fy};
            const float wxf[2] = {1.0f - fx, fx};
            float* dst = h_pos_init + static_cast<size_t>(idx) * kernels::kVisH;
            for (int iy = 0; iy < 2; ++iy) {
                if (ys[iy] < 0 || ys[iy] >= kernels::kVisPosSide) continue;
                for (int ix = 0; ix < 2; ++ix) {
                    if (xs[ix] < 0 || xs[ix] >= kernels::kVisPosSide) continue;
                    const float wt = wy[iy] * wxf[ix];
                    const uint16_t* tbl = impl_->h_pos_emb +
                        static_cast<size_t>(ys[iy] * kernels::kVisPosSide + xs[ix]) * kernels::kVisH;
                    for (int oc = 0; oc < kernels::kVisH; ++oc) dst[oc] += wt * bf16_to_f32(tbl[oc]);
                }
            }
        }
    }

    const int nwh = (gh + kernels::kVisWinPatches - 1) / kernels::kVisWinPatches;
    const int nww = (gw + kernels::kVisWinPatches - 1) / kernels::kVisWinPatches;
    int cur = 0;
    for (int wy = 0; wy < nwh; ++wy) {
        const int y_beg = wy * kernels::kVisWinPatches;
        const int y_end = std::min(gh, y_beg + kernels::kVisWinPatches);
        for (int wx = 0; wx < nww; ++wx) {
            const int x_beg = wx * kernels::kVisWinPatches;
            const int x_end = std::min(gw, x_beg + kernels::kVisWinPatches);
            const int s0 = cur;
            for (int py = y_beg; py < y_end; ++py) {
                for (int px = x_beg; px < x_end; ++px) {
                    const int orig = py * gw + px;
                    h_win_idx[cur] = orig;
                    h_inv_idx[orig] = cur;
                    h_pw[cur] = px + 1;
                    h_ph[cur] = py + 1;
                    ++cur;
                }
            }
            const int s1 = cur;
            for (int q = s0; q < s1; ++q) {
                h_ws[q] = s0;
                h_we[q] = s1;
            }
        }
    }

    auto upload_idx = [&](int32_t* dst, const int32_t* src_h, const int32_t* src_d) {
        if (dst != src_d) {
            CUDA_CHECK(cudaMemcpyAsync(dst, src_h, idx_bytes, cudaMemcpyHostToDevice, stream));
        }
    };
    upload_idx(d_win_idx, h_win_idx, d_win_idx_h);
    upload_idx(d_inv_idx, h_inv_idx, d_inv_idx_h);
    upload_idx(d_ws, h_ws, d_ws_h);
    upload_idx(d_we, h_we, d_we_h);
    upload_idx(d_pw, h_pw, d_pw_h);
    upload_idx(d_ph, h_ph, d_ph_h);

    auto stage_ln = [&](const uint16_t* w, const uint16_t* b) {
        CUDA_CHECK(cudaMemcpyAsync(d_nw_st, w, kernels::kVisH * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_nb_st, b, kernels::kVisH * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
    };

    CUDA_CHECK(cudaMemcpyAsync(d_tmp_attn, h_pos_init, static_cast<size_t>(N) * kernels::kVisH * sizeof(float),
                               cudaMemcpyHostToDevice, stream));
    kernels::launch_vis_patch_embed(d_patches, impl_->d_wt_mapped, d_tmp_attn, N, stream);
    stage_ln(impl_->ln_pre_w, impl_->ln_pre_b);
    kernels::launch_vis_layernorm_bf16(d_tmp_attn, d_nw_st, d_nb_st, d_tmp_mlp, N, kernels::kVisH, kernels::kVisLnEps, stream);
    kernels::launch_vis_gather_rows(d_tmp_mlp, d_win_idx, d_x, N, kernels::kVisH, stream);

    for (int l = 0; l < kernels::kVisLayers; ++l) {
        const VisLayerPtrs& ly = impl_->layers[l];
        stage_ln(ly.n1_w, ly.n1_b);
        kernels::launch_vis_layernorm_bf16(d_x, d_nw_st, d_nb_st, d_tmp_attn, N, kernels::kVisH, kernels::kVisLnEps, stream);

        kernels::launch_vis_exl3_batched(
            ly.q, d_wstage_attn, d_suh_st, d_svh_st, d_bias_st, d_tmp_attn, d_xrot_attn, kAttnXrotElems,
            d_q, N, kernels::kVisH, kernels::kVisH, kernels::VisEpilogue::BiasToF16, stream);
        kernels::launch_vis_exl3_batched(
            ly.k, d_wstage_attn, d_suh_st, d_svh_st, d_bias_st, d_tmp_attn, d_xrot_attn, kAttnXrotElems,
            d_k, N, kernels::kVisH, kernels::kVisH, kernels::VisEpilogue::BiasToF16, stream);
        kernels::launch_vis_exl3_batched(
            ly.v, d_wstage_attn, d_suh_st, d_svh_st, d_bias_st, d_tmp_attn, d_xrot_attn, kAttnXrotElems,
            d_v, N, kernels::kVisH, kernels::kVisH, kernels::VisEpilogue::BiasToF16, stream);

        kernels::launch_vis_rope2d_qk_f16(d_q, d_k, d_pw, d_ph, N, stream);
        kernels::launch_vis_attn_f16(
            d_q, d_k, d_v, d_tmp_attn,
            ly.is_full ? nullptr : d_ws,
            ly.is_full ? nullptr : d_we,
            N, stream);

        kernels::launch_vis_exl3_batched(
            ly.proj, d_wstage_attn, d_suh_st, d_svh_st, d_bias_st, d_tmp_attn, d_xrot_attn, kAttnXrotElems,
            d_x, N, kernels::kVisH, kernels::kVisH, kernels::VisEpilogue::BiasResidualAddF32, stream);

        stage_ln(ly.n2_w, ly.n2_b);
        kernels::launch_vis_layernorm_bf16(d_x, d_nw_st, d_nb_st, d_tmp_mlp, N, kernels::kVisH, kernels::kVisLnEps, stream);
        if (N <= kMlpChunk) {
            kernels::launch_vis_exl3_batched(
                ly.fc1, d_wstage_mlp, d_suh_st, d_svh_st, d_bias_st, d_tmp_mlp, d_xrot_mlp, kMlpXrotElems,
                d_mlp, N, kernels::kVisH, kernels::kVisI, kernels::VisEpilogue::BiasGeluF32, stream);
            kernels::launch_vis_exl3_batched(
                ly.fc2, d_wstage_mlp, d_suh_st, d_svh_st, d_bias_st, d_mlp, d_xrot_mlp, kMlpXrotElems,
                d_x, N, kernels::kVisI, kernels::kVisH, kernels::VisEpilogue::BiasResidualAddF32, stream);
        } else {
            const size_t off2 = align_up(ly.fc1.tr_bytes, 256) / sizeof(uint32_t);
            uint32_t* d_wstage2 = d_wstage_mlp + off2;
            CUDA_CHECK(cudaMemcpyAsync(d_wstage_mlp, ly.fc1.trellis, ly.fc1.tr_bytes, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_wstage2, ly.fc2.trellis, ly.fc2.tr_bytes, cudaMemcpyHostToDevice, stream));
            for (int off = 0; off < N; off += kMlpChunk) {
                const int cn = std::min(kMlpChunk, N - off);
                kernels::launch_vis_exl3_batched(
                    ly.fc1, d_wstage_mlp, d_suh_st, d_svh_st, d_bias_st,
                    d_tmp_mlp + static_cast<size_t>(off) * kernels::kVisH,
                    d_xrot_mlp, kMlpXrotElems, d_mlp, cn, kernels::kVisH, kernels::kVisI,
                    kernels::VisEpilogue::BiasGeluF32, stream, true);
                kernels::launch_vis_exl3_batched(
                    ly.fc2, d_wstage2, d_suh_st, d_svh_st, d_bias_st,
                    d_mlp, d_xrot_mlp, kMlpXrotElems,
                    d_x + static_cast<size_t>(off) * kernels::kVisH, cn, kernels::kVisI, kernels::kVisH,
                    kernels::VisEpilogue::BiasResidualAddF32, stream, true);
            }
        }
    }

    kernels::launch_vis_gather_rows(d_x, d_inv_idx, d_tmp_mlp, N, kernels::kVisH, stream);
    stage_ln(impl_->ln_post_w, impl_->ln_post_b);
    kernels::launch_vis_layernorm_bf16(d_tmp_mlp, d_nw_st, d_nb_st, d_x, N, kernels::kVisH, kernels::kVisLnEps, stream);

    st_pool.cur = st_after_x;
    a0_pool.cur = a0_after_x;
    a1_pool.cur = 0;
    const size_t shuf_bytes = static_cast<size_t>(Nmp) * kernels::kVisMergedDim * sizeof(float);
    const size_t ad_bytes = static_cast<size_t>(Nmp) * kernels::kVisProjDim * sizeof(float);
    const size_t proj_bytes = static_cast<size_t>(Nmp) * kH * sizeof(float);

    float* d_shuf = static_cast<float*>(vram_or_host(shuf_bytes, &st_pool, &a0_pool));
    kernels::launch_vis_pixel_shuffle(d_x, d_shuf, gh, gw, stream);

    const bool shuf_in_stage = (st_pool.base && reinterpret_cast<uint8_t*>(d_shuf) >= st_pool.base &&
                                reinterpret_cast<uint8_t*>(d_shuf) < st_pool.base + st_pool.cap);
    float* d_ad1 = nullptr;
    if (ad_bytes <= f32_nh_bytes) {
        d_ad1 = d_x;
    } else {
        d_ad1 = static_cast<float*>(hw_dev_only(ad_bytes));
    }

    ov_pool.cur = ov_base_cur;
    constexpr size_t kS2WStageBytes = 20ull * 1024ull * 1024ull;
    uint32_t* d_wstage_s2 = static_cast<uint32_t*>(ov_pool.try_alloc(kS2WStageBytes));
    const size_t s2_xrot_bytes = (ov_pool.cap > align_up(ov_pool.cur, 256)) ? (ov_pool.cap - align_up(ov_pool.cur, 256)) : 0;
    half* d_xrot_s2 = static_cast<half*>(ov_pool.try_alloc(s2_xrot_bytes));
    const size_t kS2XrotElems = s2_xrot_bytes / sizeof(half);

    kernels::launch_vis_exl3_batched(
        impl_->ad_fc1, d_wstage_s2, d_suh_st, d_svh_st, nullptr, d_shuf, d_xrot_s2, kS2XrotElems,
        d_ad1, Nm, kernels::kVisMergedDim, kernels::kVisProjDim, kernels::VisEpilogue::BiasGeluF32, stream);

    float* d_ad2 = (ad_bytes <= shuf_bytes) ? d_shuf : static_cast<float*>(hw_dev_only(ad_bytes));
    kernels::launch_vis_exl3_batched(
        impl_->ad_fc2, d_wstage_s2, d_suh_st, d_svh_st, nullptr, d_ad1, d_xrot_s2, kS2XrotElems,
        d_ad2, Nm, kernels::kVisProjDim, kernels::kVisProjDim, kernels::VisEpilogue::BiasGeluF32, stream);

    float* d_proj = nullptr;
    if (proj_bytes <= f32_nh_bytes && (!shuf_in_stage || d_ad2 != d_x)) {
        d_proj = d_x;
    } else if (st_pool.base && !shuf_in_stage && proj_bytes <= st_pool.cap) {
        d_proj = reinterpret_cast<float*>(st_pool.base);
    } else {
        d_proj = static_cast<float*>(hw_dev_only(proj_bytes));
    }
    kernels::launch_vis_exl3_batched(
        impl_->proj, d_wstage_s2, d_suh_st, d_svh_st, nullptr, d_ad2, d_xrot_s2, kS2XrotElems,
        d_proj, Nm, kernels::kVisProjDim, kH, kernels::VisEpilogue::WriteF32, stream);
    kernels::launch_vis_rmsnorm_to_bf16(d_proj, d_out_bf16, Nm, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    auto res = std::make_shared<EncodedImage>();
    res->n_tokens = Nm;
    res->hidden_size = kH;
    res->embd_bf16.assign(h_out_bf16, h_out_bf16 + static_cast<size_t>(Nm) * kH);
    res->sha256_hex = probe.sha256_hex;
    res->digest_lo = probe.digest_lo;
    res->digest_hi = probe.digest_hi;
    res->orig_w = probe.orig_w;
    res->orig_h = probe.orig_h;
    res->preproc_w = probe.preproc_w;
    res->preproc_h = probe.preproc_h;
    res->encode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    {
        std::lock_guard<std::mutex> lk(impl_->encoded_mu);
        if (impl_->encoded_cache.find(key) == impl_->encoded_cache.end()) {
            if (impl_->encoded_cache.size() >= Impl::kMaxEncodedCache) {
                impl_->encoded_cache.erase(impl_->encoded_lru.back());
                impl_->encoded_lru.pop_back();
            }
            impl_->encoded_lru.push_front(key);
            impl_->encoded_cache.emplace(key, std::make_pair(res, impl_->encoded_lru.begin()));
        }
    }

    return res;
}

std::vector<uint8_t> VisionEncoder::decode_base64_image_uri(std::string_view uri) {
    if (uri.starts_with("data:")) {
        const size_t comma = uri.find(',');
        if (comma == std::string_view::npos) {
            throw std::runtime_error("Malformed data URI (missing comma)");
        }
        uri = uri.substr(comma + 1);
    }
    std::vector<uint8_t> out;
    out.reserve((uri.size() * 3) / 4);
    uint32_t acc = 0;
    int bits = 0;
    for (unsigned char ch : uri) {
        if (ch == ' ' || ch == '\n' || ch == '\r' || ch == '\t') continue;
        if (ch == '=') break;
        const int v = b64_val(ch);
        if (v < 0) throw std::runtime_error("Invalid base64 character in image payload");
        acc = (acc << 6) | static_cast<uint32_t>(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<uint8_t>((acc >> bits) & 0xFFu));
        }
    }
    if (out.empty()) throw std::runtime_error("Empty decoded base64 image payload");
    return out;
}

}
