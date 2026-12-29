#pragma once

#include "../engine/model.hpp"
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

namespace mge {

/**
 * @brief Lightweight metadata obtained from decoding and smart-resizing image bytes without GPU work.
 */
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

/**
 * @brief Immutable unit-RMS BF16 visual token embeddings plus content digest and timing telemetry.
 */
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
    double encode_ms = 0.0;
};

/**
 * @brief Zero-VRAM 6-bpw EXL3 GPU vision encoder streaming weights from pinned host RAM through the engine overlay.
 */
class VisionEncoder {
public:
    /**
     * @brief Configures the lazy-loaded 6-bpw EXL3 vision encoder (allocates 0 B on GPU at startup and runtime).
     * @param vision_shard_path Path to `model-vision-exl3.safetensors` (or directory containing it).
     * @param image_max_tokens Maximum merged `<|patch|>` tokens emitted per encoded image (16..4096).
     */
    explicit VisionEncoder(const std::string& vision_shard_path, int image_max_tokens = 1024);
    ~VisionEncoder();

    VisionEncoder(const VisionEncoder&) = delete;
    VisionEncoder& operator=(const VisionEncoder&) = delete;

    /**
     * @brief Decodes and smart-resizes image bytes on CPU, caching normalized RGB CHW tensors and SHA-256 metadata.
     * @param data Pointer to encoded image bytes (PNG, JPEG, BMP, GIF, TGA).
     * @param len Byte length of `data`.
     * @return Cached or freshly computed `ImageProbe` metadata.
     */
    ImageProbe probe_image_bytes(const uint8_t* data, size_t len);

    /**
     * @brief Looks up an already-encoded image in the in-memory LRU cache without touching the GPU.
     */
    std::shared_ptr<const EncodedImage> lookup_cached(const uint8_t* data, size_t len);

    /**
     * @brief Encodes image bytes on GPU through the engine's idle pre-allocated VRAM pools with zero `cudaMalloc` growth.
     * @param data Pointer to encoded image bytes.
     * @param len Byte length of `data`.
     * @param pools Non-owning idle engine VRAM pools (`overlay_ptr`, optional `stage_ptr` and auxiliary scratch).
     * @param stream CUDA stream synchronized before return.
     * @param cache_hit Optional output flag set to `true` when satisfied from the encoded LRU cache.
     * @return Shared immutable `[n_tokens, 6656]` BF16 vision embeddings.
     */
    std::shared_ptr<const EncodedImage> encode_image_bytes(
        const uint8_t* data,
        size_t len,
        const VisionScratchPools& pools,
        cudaStream_t stream,
        bool* cache_hit = nullptr
    );

    /**
     * @brief Decodes a base64 `data:image/...;base64,...` URI or raw base64 string into binary image bytes.
     */
    static std::vector<uint8_t> decode_base64_image_uri(std::string_view uri);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    int image_max_tokens_ = 1024;
    std::mutex gpu_encode_mu_;
};

}
