#pragma once

#include "model.hpp"
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <list>
#include <memory>
#include <string>
#include <sys/mman.h>
#include <unordered_map>
#include <vector>

namespace mge {

struct Hash128 {
    uint64_t lo = 0;
    uint64_t hi = 0;
    bool operator==(const Hash128& o) const { return lo == o.lo && hi == o.hi; }
    bool operator!=(const Hash128& o) const { return !(*this == o); }
};

struct Hash128Hasher {
    size_t operator()(const Hash128& h) const noexcept {
        return static_cast<size_t>(h.lo ^ (h.hi * 0x9e3779b97f4a7c15ull + (h.lo << 6) + (h.lo >> 2)));
    }
};

struct PrefixRestoreResult {
    int restored_len = 0;
    int restored_blocks = 0;
    bool used_swa_snapshot = false;
    bool from_disk = false;
    double restore_ms = 0.0;
};

struct PrefixCacheStats {
    size_t used_bytes = 0;
    size_t max_bytes = 0;
    size_t num_blocks = 0;
    size_t num_snapshots = 0;
    size_t disk_used_bytes = 0;
    size_t disk_max_bytes = 0;
    size_t disk_num_blocks = 0;
    size_t disk_num_snapshots = 0;
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t evictions = 0;
    uint64_t disk_hits = 0;
    uint64_t disk_writes = 0;
};

/**
 * @brief Computes chained 128-bit prefix hashes incorporating token IDs and multimodal image digests.
 * @param tokens Full sequence of token IDs.
 * @param image_spans Image spans whose digests are mixed into covered blocks to prevent collisions.
 * @param max_len Optional prefix limit (`< 0` hashes the entire `tokens` vector).
 * @param target_hash Optional output receiving the exact hash at `max_len` (or `tokens.size()`).
 * @return Vector of hashes for each complete 512-token block within the hashed range.
 */
std::vector<Hash128> compute_prefix_hashes(
    const std::vector<int32_t>& tokens,
    const std::vector<ImageSpan>& image_spans,
    int max_len = -1,
    Hash128* target_hash = nullptr
);

/**
 * @brief Computes a deterministic fingerprint of the model metadata and KV cache layout.
 * @param model_dir Directory containing `config.json`, `tokenizer.json`, and safetensors metadata.
 * @param cfg Loaded model architecture configuration.
 * @return 64-bit fingerprint stored in on-disk prefix cache headers to reject incompatible entries.
 */
uint64_t compute_model_fingerprint(const std::string& model_dir, const MuseGlimmerConfig& cfg);

class PrefixCache {
public:
    static constexpr int kBlockTokens = 512;
    static constexpr int kPagesPerBlock = kBlockTokens / kv::kPageSize;
    static constexpr size_t kDmaBufBytes = size_t(32) * 1024 * 1024;

    /**
     * @brief Constructs a pageable DDR5 LRU prefix cache with an optional persistent SSD L3 tier.
     * @param max_bytes Maximum RAM budget in bytes for cached global blocks and SWA snapshots.
     * @param disk_dir Optional directory for persistent on-disk blocks/snapshots (empty disables L3).
     * @param disk_max_bytes Maximum SSD budget in bytes when `disk_dir` is non-empty.
     * @param model_fingerprint Compatibility fingerprint produced by `compute_model_fingerprint`.
     */
    explicit PrefixCache(
        size_t max_bytes = size_t(12) * 1024 * 1024 * 1024,
        const std::string& disk_dir = {},
        size_t disk_max_bytes = 0,
        uint64_t model_fingerprint = 0
    );
    ~PrefixCache();

    PrefixCache(const PrefixCache&) = delete;
    PrefixCache& operator=(const PrefixCache&) = delete;

    /**
     * @brief Restores the longest matching cached prefix from RAM or SSD strictly shorter than `tokens.size()`.
     * @param engine Target engine whose GPU KV pools and `committed_len()` are updated on hit.
     * @param tokens Prompt token sequence; leaves at least one suffix token for logit computation.
     * @param image_spans Image spans aligned with `tokens` for collision-free matching.
     * @return Restored length, block count, tier flags, and transfer latency in milliseconds.
     */
    PrefixRestoreResult restore_best_prefix(
        MuseGlimmerEngine& engine,
        const std::vector<int32_t>& tokens,
        const std::vector<ImageSpan>& image_spans
    );

    /**
     * @brief Saves uncached 512-token global KV blocks and optionally a 1:1 SWA snapshot at `engine.committed_len()`.
     * @param engine Source engine whose committed KV cache is copied via pinned async DMA.
     * @param tokens Token sequence with `tokens.size() >= engine.committed_len()`.
     * @param image_spans Image spans aligned with `tokens`.
     * @param save_swa_snapshot If true, stores the SWA ring and partial global tail in RAM.
     * @param persist_swa_to_disk If true and L3 SSD tier is enabled, writes the SWA snapshot to disk.
     * @return Elapsed save time in milliseconds.
     */
    double save_state(
        MuseGlimmerEngine& engine,
        const std::vector<int32_t>& tokens,
        const std::vector<ImageSpan>& image_spans,
        bool save_swa_snapshot = true,
        bool persist_swa_to_disk = true
    );

    /**
     * @brief Persists any RAM-resident blocks and SWA snapshots not yet present in the L3 SSD tier.
     */
    void flush_to_disk();

    /**
     * @brief Evicts all cached blocks and SWA snapshots from RAM and SSD and resets counters.
     */
    void clear();

    /**
     * @brief Returns a lock-free snapshot of RAM/SSD cache usage and hit/miss/eviction counters.
     * @return Current cache statistics safe to read concurrently with GPU operations.
     */
    PrefixCacheStats stats() const;

    /**
     * @brief Returns the byte size of one cached 512-token global KV block.
     */
    static size_t global_block_bytes();

    /**
     * @brief Returns the byte size of one SWA ring snapshot plus `tail_pages` global tail pages.
     * @param tail_pages Number of partial global KV pages after the last full 512-token block.
     */
    static size_t swa_snapshot_bytes(int tail_pages);

private:
    struct RawBuffer {
        uint8_t* ptr = nullptr;
        size_t sz = 0;

        RawBuffer() = default;
        ~RawBuffer() { reset(); }
        RawBuffer(const RawBuffer&) = delete;
        RawBuffer& operator=(const RawBuffer&) = delete;
        RawBuffer(RawBuffer&& o) noexcept : ptr(o.ptr), sz(o.sz) {
            o.ptr = nullptr;
            o.sz = 0;
        }
        RawBuffer& operator=(RawBuffer&& o) noexcept {
            if (this != &o) {
                reset();
                ptr = o.ptr;
                sz = o.sz;
                o.ptr = nullptr;
                o.sz = 0;
            }
            return *this;
        }
        void reset() {
            if (ptr) {
                std::free(ptr);
                ptr = nullptr;
                sz = 0;
            }
        }
        void allocate(size_t n) {
            if (n == sz && (n == 0 || ptr != nullptr)) return;
            reset();
            if (n == 0) return;
            constexpr size_t kHugePage = size_t(2) * 1024 * 1024;
            const size_t align = (n >= kHugePage) ? kHugePage : 64;
            void* p = nullptr;
            if (posix_memalign(&p, align, n) != 0 || !p) {
                throw std::bad_alloc();
            }
            if (n >= kHugePage) {
                (void)madvise(p, n, MADV_HUGEPAGE);
            }
            ptr = static_cast<uint8_t*>(p);
            sz = n;
        }
        uint8_t* data() noexcept { return ptr; }
        const uint8_t* data() const noexcept { return ptr; }
        size_t size() const noexcept { return sz; }
        bool empty() const noexcept { return sz == 0; }
    };

    struct GlobalBlock {
        Hash128 hash{};
        RawBuffer data;
        size_t bytes = 0;
        std::list<Hash128>::iterator lru_it;
    };

    struct SnapKey {
        int32_t n_snap = 0;
        Hash128 hash{};
        bool operator==(const SnapKey& o) const { return n_snap == o.n_snap && hash == o.hash; }
    };
    struct SnapKeyHasher {
        size_t operator()(const SnapKey& k) const noexcept {
            return Hash128Hasher{}(k.hash) ^ (static_cast<size_t>(k.n_snap) * 0x9e3779b97f4a7c15ull);
        }
    };
    struct SwaSnapshot {
        SnapKey key{};
        int tail_pages = 0;
        RawBuffer swa_ring;
        RawBuffer tail_global;
        size_t bytes = 0;
        std::list<SnapKey>::iterator lru_it;
    };

    struct DiskBlockEntry {
        std::string path;
        size_t bytes = 0;
        std::list<Hash128>::iterator lru_it;
    };
    struct DiskSnapEntry {
        std::string path;
        size_t bytes = 0;
        int tail_pages = 0;
        std::list<SnapKey>::iterator lru_it;
    };

    size_t max_bytes_;
    std::string disk_dir_;
    size_t disk_max_bytes_ = 0;
    uint64_t model_fingerprint_ = 0;
    int disk_lock_fd_ = -1;

    size_t used_bytes_ = 0;
    size_t disk_used_bytes_ = 0;
    uint64_t hits_ = 0;
    uint64_t misses_ = 0;
    uint64_t evictions_ = 0;
    uint64_t disk_hits_ = 0;
    uint64_t disk_writes_ = 0;

    std::atomic<size_t> stat_used_bytes_{0};
    std::atomic<size_t> stat_num_blocks_{0};
    std::atomic<size_t> stat_num_snapshots_{0};
    std::atomic<size_t> stat_disk_used_bytes_{0};
    std::atomic<size_t> stat_disk_num_blocks_{0};
    std::atomic<size_t> stat_disk_num_snapshots_{0};
    std::atomic<uint64_t> stat_hits_{0};
    std::atomic<uint64_t> stat_misses_{0};
    std::atomic<uint64_t> stat_evictions_{0};
    std::atomic<uint64_t> stat_disk_hits_{0};
    std::atomic<uint64_t> stat_disk_writes_{0};

    std::unordered_map<Hash128, GlobalBlock, Hash128Hasher> blocks_;
    std::list<Hash128> block_lru_;

    std::unordered_map<SnapKey, SwaSnapshot, SnapKeyHasher> snapshots_;
    std::list<SnapKey> snap_lru_;

    std::unordered_map<Hash128, DiskBlockEntry, Hash128Hasher> disk_blocks_;
    std::list<Hash128> disk_block_lru_;

    std::unordered_map<SnapKey, DiskSnapEntry, SnapKeyHasher> disk_snapshots_;
    std::list<SnapKey> disk_snap_lru_;

    struct CopyPool;
    std::unique_ptr<CopyPool> copy_pool_;

    uint8_t* dma_buf_[2] = {nullptr, nullptr};
    cudaEvent_t dma_ev_[2] = {nullptr, nullptr};

    bool disk_enabled() const { return !disk_dir_.empty() && disk_max_bytes_ > 0; }
    void ensure_dma_buffers();
    void ensure_copy_pool();
    void init_disk_tier();
    void evict_until_fit(size_t extra_bytes);
    void evict_disk_until_fit(size_t extra_bytes);
    bool persist_block(const GlobalBlock& blk);
    bool persist_snapshot(const SwaSnapshot& sn);
    bool load_block_from_disk(const Hash128& hash, GlobalBlock& out);
    bool load_snapshot_from_disk(const SnapKey& key, SwaSnapshot& out);
    void publish_stats();
};

}
