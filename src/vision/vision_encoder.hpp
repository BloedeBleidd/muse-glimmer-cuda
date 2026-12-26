#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

namespace mge {

struct ImageProbe {
    int n_tokens = 0;
    std::string sha256_hex;
    uint64_t digest_lo = 0;
    uint64_t digest_hi = 0;
    int orig_w = 0;
    int orig_h = 0;
    int preproc_w = 0;
    int preproc_h = 0;
};

struct EncodedImage {
    int n_tokens = 0;
    int hidden_size = 6656;
    std::vector<uint16_t> embd_bf16;
    std::string sha256_hex;
    uint64_t digest_lo = 0;
    uint64_t digest_hi = 0;
    int orig_w = 0;
    int orig_h = 0;
    int preproc_w = 0;
    int preproc_h = 0;
    float pre_norm_rms = 0.0f;
    float post_norm_rms = 0.0f;
    double encode_ms = 0.0;
};

class VisionEncoder {
public:
    /**
     * @brief Initializes the CPU-only `llama.cpp` vision projector (allocates 0 B on GPU VRAM).
     * @param mmproj_path Path to the `mmproj-*.gguf` vision projector file.
     * @param n_threads Number of CPU threads for `ggml-cpu` AVX-512 execution.
     * @param image_max_tokens Maximum patch tokens emitted per encoded image.
     */
    explicit VisionEncoder(
        const std::string& mmproj_path,
        int n_threads = 6,
        int image_max_tokens = 4096
    );
    ~VisionEncoder();

    VisionEncoder(const VisionEncoder&) = delete;
    VisionEncoder& operator=(const VisionEncoder&) = delete;

    /**
     * @brief Probes raw image bytes to obtain its patch token count and content digest without running ViT encoding.
     * @param data Pointer to encoded image bytes (e.g., PNG or JPEG).
     * @param len Byte length of `data`.
     * @return Cached or freshly computed `ImageProbe` metadata.
     */
    ImageProbe probe_image_bytes(const uint8_t* data, size_t len);

    /**
     * @brief Decodes and encodes raw image file bytes into BF16 embeddings and a SHA-256 digest.
     * @param data Pointer to encoded image bytes (e.g., PNG or JPEG).
     * @param len Byte length of `data`.
     * @param cache_hit Optional output flag set to `true` when returned from the encoded LRU cache.
     * @return Shared immutable `[n_tokens, hidden_size]` BF16 embeddings intended for injection before `embed_norm`.
     */
    std::shared_ptr<const EncodedImage> encode_image_bytes(
        const uint8_t* data,
        size_t len,
        bool* cache_hit = nullptr
    );

    /**
     * @brief Decodes a base64 `data:image/...;base64,...` URI or raw base64 string into image bytes.
     * @param uri Image URI or base64 payload.
     * @return Decoded binary image bytes.
     */
    static std::vector<uint8_t> decode_base64_image_uri(std::string_view uri);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    int n_threads_ = 6;
    std::mutex mutex_;
};

}
