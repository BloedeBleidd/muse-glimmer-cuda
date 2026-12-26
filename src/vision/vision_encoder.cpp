#include "vision_encoder.hpp"

#include "ggml-backend.h"
#include "mtmd-helper.h"
#include "mtmd-image.h"
#include "mtmd-model.h"
#include "mtmd-subcontext.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <list>
#include <set>
#include <stdexcept>
#include <unordered_map>
#if defined(__AVX512BF16__) && defined(__AVX512F__)
#include <immintrin.h>
#endif
#include <sched.h>
#include <unistd.h>

namespace mge {

namespace {

inline uint16_t float_to_bf16_rne(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

inline uint64_t parse_hex64(const std::string& hex, size_t off) {
    uint64_t v = 0;
    for (size_t i = 0; i < 16 && off + i < hex.size(); ++i) {
        char c = hex[off + i];
        v <<= 4;
        if (c >= '0' && c <= '9') v |= static_cast<uint64_t>(c - '0');
        else if (c >= 'a' && c <= 'f') v |= static_cast<uint64_t>(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') v |= static_cast<uint64_t>(c - 'A' + 10);
    }
    return v;
}

inline int b64_val(unsigned char c) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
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

RawImageKey hash_raw_image_bytes(const uint8_t* data, size_t len) {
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

}

struct VisionEncoder::Impl {
    static constexpr size_t kMaxProbeCache = 512;
    static constexpr size_t kMaxPreprocCache = 8;
    static constexpr size_t kMaxPreprocCacheBytes = size_t(64) * 1024 * 1024;
    static constexpr size_t kMaxEncodedCache = 4;

    struct PreprocCacheEntry {
        ImageProbe probe;
        mtmd_image_preproc_out preproc_out;
        size_t bytes = 0;
        std::list<RawImageKey>::iterator lru_it;
    };

    mtmd_models models;
    std::unique_ptr<mtmd_backends> backends;
    std::unique_ptr<mtmd_subcontext> subctx;
    std::unique_ptr<mtmd_image_preprocessor_muse_glimmer> preproc;
    int hidden_size = 6656;
    cpu_set_t phys_mask{};
    bool has_phys_mask = false;
    std::mutex preproc_mu;
    std::mutex probe_mu;
    std::list<RawImageKey> probe_lru;
    std::unordered_map<RawImageKey, std::pair<ImageProbe, std::list<RawImageKey>::iterator>, RawImageKeyHasher> probe_cache;
    std::mutex preproc_cache_mu;
    size_t preproc_cache_bytes = 0;
    std::list<RawImageKey> preproc_lru;
    std::unordered_map<RawImageKey, PreprocCacheEntry, RawImageKeyHasher> preproc_cache;
    std::mutex encoded_mu;
    std::list<RawImageKey> encoded_lru;
    std::unordered_map<
        RawImageKey,
        std::pair<std::shared_ptr<const EncodedImage>, std::list<RawImageKey>::iterator>,
        RawImageKeyHasher> encoded_cache;
};

VisionEncoder::VisionEncoder(
    const std::string& mmproj_path,
    int n_threads,
    int image_max_tokens
)
    : impl_(std::make_unique<Impl>()),
      n_threads_(std::max(1, n_threads)) {
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!cpu_dev) {
        throw std::runtime_error("VisionEncoder: GGML CPU backend device unavailable");
    }
    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(cpu_dev);

    mtmd_model_params mp{};
    mp.image_max_tokens = image_max_tokens;
    impl_->models = mtmd_model_load(mmproj_path.c_str(), mp, buft);
    if (!impl_->models.v) {
        throw std::runtime_error("VisionEncoder: no vision model in " + mmproj_path);
    }
    const auto proj = impl_->models.v->proj_type;
    if (proj != PROJECTOR_TYPE_MUSE_GLIMMER_1_5 && proj != PROJECTOR_TYPE_MUSE_GLIMMER) {
        throw std::runtime_error("VisionEncoder: unexpected projector type " + std::to_string(static_cast<int>(proj)));
    }
    impl_->hidden_size = impl_->models.v->n_mmproj_embd();
    if (impl_->hidden_size != 6656) {
        throw std::runtime_error("VisionEncoder: expected n_mmproj_embd=6656 got " + std::to_string(impl_->hidden_size));
    }

    {
        namespace fs = std::filesystem;
        std::set<std::pair<int, int>> seen_cores;
        cpu_set_t phys_mask{};
        CPU_ZERO(&phys_mask);
        int phys_count = 0;
        std::error_code ec;
        const fs::path cpu_root("/sys/devices/system/cpu");
        if (fs::is_directory(cpu_root, ec)) {
            std::vector<int> cpu_ids;
            for (const auto& ent : fs::directory_iterator(cpu_root, ec)) {
                const std::string name = ent.path().filename().string();
                if (name.size() <= 3 || name.compare(0, 3, "cpu") != 0) continue;
                char* endp = nullptr;
                long id = std::strtol(name.c_str() + 3, &endp, 10);
                if (endp && *endp == '\0' && id >= 0 && id < CPU_SETSIZE) {
                    cpu_ids.push_back(static_cast<int>(id));
                }
            }
            std::sort(cpu_ids.begin(), cpu_ids.end());
            for (int id : cpu_ids) {
                const fs::path base = cpu_root / ("cpu" + std::to_string(id)) / "topology";
                std::ifstream pkg_f(base / "physical_package_id");
                std::ifstream core_f(base / "core_id");
                int pkg_id = 0, core_id = 0;
                if ((pkg_f >> pkg_id) && (core_f >> core_id)) {
                    if (seen_cores.emplace(pkg_id, core_id).second) {
                        CPU_SET(id, &phys_mask);
                        ++phys_count;
                    }
                }
            }
        }
        if (phys_count > 0 && n_threads_ <= phys_count) {
            impl_->phys_mask = phys_mask;
            impl_->has_phys_mask = true;
        }
    }

    impl_->backends = std::make_unique<mtmd_backends>(
        nullptr, n_threads_, impl_->models.v->max_nodes, nullptr, nullptr);
    mtmd_subctx_params sp{};
    sp.flash_attn_type = MTMD_FLASH_ATTN_TYPE_AUTO;
    sp.warmup = false;
    impl_->subctx = std::make_unique<mtmd_subcontext>(*impl_->models.v, *impl_->backends, sp);
    impl_->preproc = std::make_unique<mtmd_image_preprocessor_muse_glimmer>(impl_->models.v.get());

    std::printf("[Vision] Loaded CPU-only mmproj=%s (proj=%d, hidden=%d, max_tokens=%d, threads=%d)\n",
                mmproj_path.c_str(), static_cast<int>(proj), impl_->hidden_size, image_max_tokens, n_threads_);
    std::fflush(stdout);
}

VisionEncoder::~VisionEncoder() = default;

ImageProbe VisionEncoder::probe_image_bytes(const uint8_t* data, size_t len) {
    if (!data || len == 0) {
        throw std::runtime_error("VisionEncoder: empty image buffer");
    }
    const RawImageKey rkey = hash_raw_image_bytes(data, len);
    {
        std::lock_guard<std::mutex> lk(impl_->probe_mu);
        auto it = impl_->probe_cache.find(rkey);
        if (it != impl_->probe_cache.end()) {
            impl_->probe_lru.splice(impl_->probe_lru.begin(), impl_->probe_lru, it->second.second);
            return it->second.first;
        }
    }

    mtmd_helper_init_opt opt = mtmd_helper_init_opt_default();
    mtmd_helper_bitmap_wrapper wrap = mtmd_helper_bitmap_init_from_buf(nullptr, data, len, false, opt);
    if (!wrap.bitmap) {
        throw std::runtime_error("VisionEncoder: failed to decode image buffer (supported: png/jpg/gif/bmp/tga/pnm)");
    }
    std::unique_ptr<mtmd_bitmap, decltype(&mtmd_bitmap_free)> bmp_guard(wrap.bitmap, &mtmd_bitmap_free);

    ImageProbe probe;
    probe.orig_w = static_cast<int>(mtmd_bitmap_get_nx(bmp_guard.get()));
    probe.orig_h = static_cast<int>(mtmd_bitmap_get_ny(bmp_guard.get()));
    if (const char* id = mtmd_bitmap_get_id(bmp_guard.get())) {
        probe.sha256_hex = id;
    }
    if (probe.sha256_hex.size() >= 64) {
        probe.digest_lo = parse_hex64(probe.sha256_hex, 0) ^ parse_hex64(probe.sha256_hex, 32);
        probe.digest_hi = parse_hex64(probe.sha256_hex, 16) ^ parse_hex64(probe.sha256_hex, 48);
    } else {
        probe.digest_lo = rkey.h0;
        probe.digest_hi = rkey.h1;
    }

    mtmd_image_u8 img_u8;
    img_u8.set_size({probe.orig_w, probe.orig_h}, false);
    const unsigned char* bmp_data = mtmd_bitmap_get_data(bmp_guard.get());
    const size_t bmp_bytes = static_cast<size_t>(probe.orig_w) * probe.orig_h * 3;
    std::vector<uint8_t> rgb_vec(bmp_data, bmp_data + bmp_bytes);
    img_u8.cpy_buf(rgb_vec);
    bmp_guard.reset();

    mtmd_image_preproc_out preproc_out;
    {
        std::lock_guard<std::mutex> lk(impl_->preproc_mu);
        preproc_out = impl_->preproc->preprocess(img_u8);
        if (preproc_out.entries.empty()) {
            throw std::runtime_error("VisionEncoder: preprocessor produced 0 entries");
        }
        probe.preproc_w = preproc_out.entries[0].nx();
        probe.preproc_h = preproc_out.entries[0].ny();
        probe.n_tokens = impl_->models.v->n_output_tokens(&preproc_out.entries[0], false);
    }

    size_t preproc_bytes = 0;
    for (const auto& ent : preproc_out.entries) {
        preproc_bytes += static_cast<size_t>(ent.nx()) * static_cast<size_t>(ent.ny()) * 3 * sizeof(float);
    }
    if (preproc_bytes > 0 && preproc_bytes <= Impl::kMaxPreprocCacheBytes) {
        bool already_encoded = false;
        {
            std::lock_guard<std::mutex> lk(impl_->encoded_mu);
            already_encoded = (impl_->encoded_cache.find(rkey) != impl_->encoded_cache.end());
        }
        if (!already_encoded) {
            std::lock_guard<std::mutex> lk(impl_->preproc_cache_mu);
            auto it = impl_->preproc_cache.find(rkey);
            if (it == impl_->preproc_cache.end()) {
                while (!impl_->preproc_lru.empty() &&
                       (impl_->preproc_cache.size() >= Impl::kMaxPreprocCache ||
                        impl_->preproc_cache_bytes + preproc_bytes > Impl::kMaxPreprocCacheBytes)) {
                    auto oldest = impl_->preproc_cache.find(impl_->preproc_lru.back());
                    impl_->preproc_lru.pop_back();
                    if (oldest != impl_->preproc_cache.end()) {
                        impl_->preproc_cache_bytes = (impl_->preproc_cache_bytes >= oldest->second.bytes)
                            ? (impl_->preproc_cache_bytes - oldest->second.bytes) : 0;
                        impl_->preproc_cache.erase(oldest);
                    }
                }
                impl_->preproc_lru.push_front(rkey);
                impl_->preproc_cache_bytes += preproc_bytes;
                impl_->preproc_cache.emplace(
                    rkey,
                    Impl::PreprocCacheEntry{probe, std::move(preproc_out), preproc_bytes, impl_->preproc_lru.begin()});
            } else {
                impl_->preproc_lru.splice(impl_->preproc_lru.begin(), impl_->preproc_lru, it->second.lru_it);
            }
        }
    }

    {
        std::lock_guard<std::mutex> lk(impl_->probe_mu);
        auto it = impl_->probe_cache.find(rkey);
        if (it == impl_->probe_cache.end()) {
            if (impl_->probe_cache.size() >= Impl::kMaxProbeCache && !impl_->probe_lru.empty()) {
                impl_->probe_cache.erase(impl_->probe_lru.back());
                impl_->probe_lru.pop_back();
            }
            impl_->probe_lru.push_front(rkey);
            impl_->probe_cache.emplace(rkey, std::make_pair(probe, impl_->probe_lru.begin()));
        } else {
            impl_->probe_lru.splice(impl_->probe_lru.begin(), impl_->probe_lru, it->second.second);
        }
    }
    return probe;
}

std::shared_ptr<const EncodedImage> VisionEncoder::encode_image_bytes(
    const uint8_t* data,
    size_t len,
    bool* cache_hit
) {
    if (cache_hit) *cache_hit = false;
    if (!data || len == 0) {
        throw std::runtime_error("VisionEncoder: empty image buffer");
    }
    auto t0 = std::chrono::high_resolution_clock::now();
    const RawImageKey rkey = hash_raw_image_bytes(data, len);

    auto lookup_encoded = [&]() -> std::shared_ptr<const EncodedImage> {
        std::lock_guard<std::mutex> lk(impl_->encoded_mu);
        auto it = impl_->encoded_cache.find(rkey);
        if (it != impl_->encoded_cache.end()) {
            impl_->encoded_lru.splice(impl_->encoded_lru.begin(), impl_->encoded_lru, it->second.second);
            return it->second.first;
        }
        return nullptr;
    };

    if (auto hit = lookup_encoded()) {
        if (cache_hit) *cache_hit = true;
        return hit;
    }

    std::lock_guard<std::mutex> encode_lock(mutex_);
    if (auto hit = lookup_encoded()) {
        if (cache_hit) *cache_hit = true;
        return hit;
    }

    auto res_ptr = std::make_shared<EncodedImage>();
    EncodedImage& res = *res_ptr;
    res.hidden_size = impl_->hidden_size;
    mtmd_image_preproc_out preproc_out;
    bool got_preproc = false;
    {
        std::lock_guard<std::mutex> lk(impl_->preproc_cache_mu);
        auto it = impl_->preproc_cache.find(rkey);
        if (it != impl_->preproc_cache.end()) {
            const ImageProbe& pr = it->second.probe;
            res.n_tokens = pr.n_tokens;
            res.sha256_hex = pr.sha256_hex;
            res.digest_lo = pr.digest_lo;
            res.digest_hi = pr.digest_hi;
            res.orig_w = pr.orig_w;
            res.orig_h = pr.orig_h;
            res.preproc_w = pr.preproc_w;
            res.preproc_h = pr.preproc_h;
            preproc_out = std::move(it->second.preproc_out);
            impl_->preproc_cache_bytes = (impl_->preproc_cache_bytes >= it->second.bytes)
                ? (impl_->preproc_cache_bytes - it->second.bytes) : 0;
            impl_->preproc_lru.erase(it->second.lru_it);
            impl_->preproc_cache.erase(it);
            got_preproc = true;
        }
    }

    if (!got_preproc) {
        mtmd_helper_init_opt opt = mtmd_helper_init_opt_default();
        mtmd_helper_bitmap_wrapper wrap = mtmd_helper_bitmap_init_from_buf(nullptr, data, len, false, opt);
        if (!wrap.bitmap) {
            throw std::runtime_error("VisionEncoder: failed to decode image buffer (supported: png/jpg/gif/bmp/tga/pnm)");
        }
        std::unique_ptr<mtmd_bitmap, decltype(&mtmd_bitmap_free)> bmp_guard(wrap.bitmap, &mtmd_bitmap_free);

        res.orig_w = static_cast<int>(mtmd_bitmap_get_nx(bmp_guard.get()));
        res.orig_h = static_cast<int>(mtmd_bitmap_get_ny(bmp_guard.get()));
        if (const char* id = mtmd_bitmap_get_id(bmp_guard.get())) {
            res.sha256_hex = id;
        }
        if (res.sha256_hex.size() >= 64) {
            res.digest_lo = parse_hex64(res.sha256_hex, 0) ^ parse_hex64(res.sha256_hex, 32);
            res.digest_hi = parse_hex64(res.sha256_hex, 16) ^ parse_hex64(res.sha256_hex, 48);
        } else {
            res.digest_lo = rkey.h0;
            res.digest_hi = rkey.h1;
        }

        mtmd_image_u8 img_u8;
        img_u8.set_size({res.orig_w, res.orig_h}, false);
        const unsigned char* bmp_data = mtmd_bitmap_get_data(bmp_guard.get());
        const size_t bmp_bytes = static_cast<size_t>(res.orig_w) * res.orig_h * 3;
        std::vector<uint8_t> rgb_vec(bmp_data, bmp_data + bmp_bytes);
        img_u8.cpy_buf(rgb_vec);
        bmp_guard.reset();

        std::lock_guard<std::mutex> lk(impl_->preproc_mu);
        preproc_out = impl_->preproc->preprocess(img_u8);
        if (preproc_out.entries.empty()) {
            throw std::runtime_error("VisionEncoder: preprocessor produced 0 entries");
        }
        res.preproc_w = preproc_out.entries[0].nx();
        res.preproc_h = preproc_out.entries[0].ny();
        res.n_tokens = impl_->models.v->n_output_tokens(&preproc_out.entries[0], false);
    }

    mtmd_image_f32_batch batch;
    batch.is_audio = false;
    batch.is_video = false;
    batch.entries = std::move(preproc_out.entries);

    {
        ImageProbe probe{
            res.n_tokens, res.sha256_hex, res.digest_lo, res.digest_hi,
            res.orig_w, res.orig_h, res.preproc_w, res.preproc_h
        };
        std::lock_guard<std::mutex> lk(impl_->probe_mu);
        auto it = impl_->probe_cache.find(rkey);
        if (it == impl_->probe_cache.end()) {
            if (impl_->probe_cache.size() >= Impl::kMaxProbeCache && !impl_->probe_lru.empty()) {
                impl_->probe_cache.erase(impl_->probe_lru.back());
                impl_->probe_lru.pop_back();
            }
            impl_->probe_lru.push_front(rkey);
            impl_->probe_cache.emplace(rkey, std::make_pair(std::move(probe), impl_->probe_lru.begin()));
        } else {
            impl_->probe_lru.splice(impl_->probe_lru.begin(), impl_->probe_lru, it->second.second);
        }
    }

    const size_t expected = static_cast<size_t>(res.n_tokens) * res.hidden_size;
    std::vector<float> out_f32(expected);
    {
        cpu_set_t prev_mask{};
        bool restore_affinity = false;
        if (impl_->has_phys_mask && sched_getaffinity(0, sizeof(prev_mask), &prev_mask) == 0) {
            if (sched_setaffinity(0, sizeof(impl_->phys_mask), &impl_->phys_mask) == 0) {
                restore_affinity = true;
            }
        }
        struct AffinityGuard {
            const cpu_set_t* prev;
            bool active;
            ~AffinityGuard() {
                if (active) (void)sched_setaffinity(0, sizeof(cpu_set_t), prev);
            }
        } aff_guard{&prev_mask, restore_affinity};
        if (!impl_->subctx->encode_batch(n_threads_, &batch, out_f32)) {
            throw std::runtime_error("VisionEncoder: mtmd_subcontext::encode_batch failed");
        }
    }

    if (out_f32.size() != expected) {
        throw std::runtime_error("VisionEncoder: output size mismatch expected=" + std::to_string(expected) +
                                 " got=" + std::to_string(out_f32.size()));
    }

    res.embd_bf16.resize(expected);
    double sum_pre_rms = 0.0;
    double sum_post_rms = 0.0;
    constexpr float kEps = 1e-5f;
    for (int t = 0; t < res.n_tokens; ++t) {
        const float* row = out_f32.data() + static_cast<size_t>(t) * res.hidden_size;
        uint16_t* dst = res.embd_bf16.data() + static_cast<size_t>(t) * res.hidden_size;
        double sq = 0.0;
        int c = 0;
#if defined(__AVX512BF16__) && defined(__AVX512F__)
        const __m512 sign_mask = _mm512_set1_ps(-0.0f);
        const __m512 inf_vec = _mm512_set1_ps(INFINITY);
        for (; c + 16 <= res.hidden_size; c += 16) {
            const __m512 v = _mm512_loadu_ps(row + c);
            const __mmask16 ord = _mm512_cmp_ps_mask(v, v, _CMP_ORD_Q);
            const __mmask16 fin = _mm512_cmp_ps_mask(_mm512_andnot_ps(sign_mask, v), inf_vec, _CMP_LT_OQ);
            if ((ord & fin) != 0xFFFFu) {
                throw std::runtime_error("VisionEncoder: non-finite embedding value produced");
            }
            const __m256bh bf = _mm512_cvtneps_pbh(v);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + c), reinterpret_cast<__m256i>(bf));
            const __m512d d0 = _mm512_cvtps_pd(_mm512_castps512_ps256(v));
            const __m512d d1 = _mm512_cvtps_pd(_mm512_extractf32x8_ps(v, 1));
            const __m512d s0 = _mm512_mul_pd(d0, d0);
            const __m512d s1 = _mm512_mul_pd(d1, d1);
            sq += _mm512_reduce_add_pd(_mm512_add_pd(s0, s1));
        }
#endif
        for (; c < res.hidden_size; ++c) {
            float v = row[c];
            if (!std::isfinite(v)) {
                throw std::runtime_error("VisionEncoder: non-finite embedding value produced");
            }
            sq += static_cast<double>(v) * static_cast<double>(v);
            dst[c] = float_to_bf16_rne(v);
        }
        double mean_sq = sq / static_cast<double>(res.hidden_size);
        double inv_rms = 1.0 / std::sqrt(mean_sq + static_cast<double>(kEps));
        sum_pre_rms += std::sqrt(mean_sq);
        sum_post_rms += std::sqrt(mean_sq * inv_rms * inv_rms);
    }
    res.pre_norm_rms = static_cast<float>(sum_pre_rms / std::max(1, res.n_tokens));
    res.post_norm_rms = static_cast<float>(sum_post_rms / std::max(1, res.n_tokens));
    if (std::fabs(res.post_norm_rms - 1.0f) > 1e-2f) {
        throw std::runtime_error("VisionEncoder: post-embed_norm RMS sanity check failed: " +
                                 std::to_string(res.post_norm_rms));
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    res.encode_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::shared_ptr<const EncodedImage> out = std::move(res_ptr);
    {
        std::lock_guard<std::mutex> lk(impl_->encoded_mu);
        auto it = impl_->encoded_cache.find(rkey);
        if (it == impl_->encoded_cache.end()) {
            if (impl_->encoded_cache.size() >= Impl::kMaxEncodedCache && !impl_->encoded_lru.empty()) {
                impl_->encoded_cache.erase(impl_->encoded_lru.back());
                impl_->encoded_lru.pop_back();
            }
            impl_->encoded_lru.push_front(rkey);
            impl_->encoded_cache.emplace(rkey, std::make_pair(out, impl_->encoded_lru.begin()));
        } else {
            impl_->encoded_lru.splice(impl_->encoded_lru.begin(), impl_->encoded_lru, it->second.second);
            out = it->second.first;
        }
    }
    return out;
}

std::vector<uint8_t> VisionEncoder::decode_base64_image_uri(std::string_view uri) {
    std::string_view b64 = uri;
    if (b64.starts_with("data:")) {
        size_t comma = b64.find(',');
        if (comma == std::string_view::npos) {
            throw std::runtime_error("Invalid data URI: missing comma");
        }
        std::string_view meta = b64.substr(0, comma);
        if (meta.find(";base64") == std::string_view::npos) {
            throw std::runtime_error("Invalid data URI: only base64 encoding is supported");
        }
        b64 = b64.substr(comma + 1);
    }

    std::vector<uint8_t> out;
    out.reserve((b64.size() * 3) / 4);
    int val = 0;
    int bits = -8;
    for (unsigned char c : b64) {
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') continue;
        if (c == '=') break;
        int d = b64_val(c);
        if (d < 0) throw std::runtime_error("Invalid base64 character in image URI");
        val = (val << 6) + d;
        bits += 6;
        if (bits >= 0) {
            out.push_back(static_cast<uint8_t>((val >> bits) & 0xFF));
            bits -= 8;
        }
    }
    return out;
}

}
