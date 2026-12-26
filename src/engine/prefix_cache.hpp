#pragma once

#include "model.hpp"
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <list>
#include <memory>
#include <mutex>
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
     * @brief Computes the longest cached prefix length strictly shorter than `tokens.size()` without mutating GPU or cache state.
     * @param tokens Prompt token sequence.
     * @param image_spans Image spans aligned with `tokens` for collision-free matching.
     * @return Matched prefix length in tokens (`0` if no cached snapshot matches).
     */
    int peek_best_prefix_len(
        const std::vector<int32_t>& tokens,
        const std::vector<ImageSpan>& image_spans
    ) const;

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
     * @brief Opaque staged disk persistence batch produced under GPU lock and flushed to SSD lock-free of GPU.
     */
    struct DiskPersistTask {
        struct Impl;
        std::unique_ptr<Impl> impl;
        DiskPersistTask();
        ~DiskPersistTask();
        DiskPersistTask(DiskPersistTask&&) noexcept;
        DiskPersistTask& operator=(DiskPersistTask&&) noexcept;
        DiskPersistTask(const DiskPersistTask&) = delete;
        DiskPersistTask& operator=(const DiskPersistTask&) = delete;
        bool empty() const;
    };

    /**
     * @brief Saves uncached 512-token global KV blocks and optionally a 1:1 SWA snapshot into RAM and stages SSD persistence.
     * @param engine Source engine whose committed KV cache is copied via pinned async DMA.
     * @param tokens Token sequence with `tokens.size() >= engine.committed_len()`.
     * @param image_spans Image spans aligned with `tokens`.
     * @param save_swa_snapshot If true, stores the SWA ring and partial global tail in RAM.
     * @param persist_swa_to_disk If true and L3 SSD tier is enabled, stages the SWA snapshot for disk write.
     * @param persist_blocks_to_disk If true and L3 SSD tier is enabled, stages global blocks for disk write.
     * @param out_task Optional output receiving staged disk writes to be flushed later via `persist_staged()`.
     * @return Elapsed RAM staging time in milliseconds.
     */
    double stage_save_state(
        MuseGlimmerEngine& engine,
        const std::vector<int32_t>& tokens,
        const std::vector<ImageSpan>& image_spans,
        bool save_swa_snapshot,
        bool persist_swa_to_disk,
        bool persist_blocks_to_disk,
        DiskPersistTask* out_task
    );

    /**
     * @brief Flushes a staged disk persistence batch to the L3 SSD tier without blocking GPU inference.
     * @param task Staged persistence batch produced by `stage_save_state()`.
     */
    void persist_staged(DiskPersistTask&& task);

    /**
     * @brief Saves uncached 512-token global KV blocks and optionally a 1:1 SWA snapshot at `engine.committed_len()`.
     * @param engine Source engine whose committed KV cache is copied via pinned async DMA.
     * @param tokens Token sequence with `tokens.size() >= engine.committed_len()`.
     * @param image_spans Image spans aligned with `tokens`.
     * @param save_swa_snapshot If true, stores the SWA ring and partial global tail in RAM.
     * @param persist_swa_to_disk If true and L3 SSD tier is enabled, writes the SWA snapshot to disk.
     * @param persist_blocks_to_disk If true and L3 SSD tier is enabled, writes global blocks to disk.
     * @return Elapsed save time in milliseconds.
     */
    double save_state(
        MuseGlimmerEngine& engine,
        const std::vector<int32_t>& tokens,
        const std::vector<ImageSpan>& image_spans,
        bool save_swa_snapshot = true,
        bool persist_swa_to_disk = true,
        bool persist_blocks_to_disk = true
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
        std::shared_ptr<const RawBuffer> data;
        size_t bytes = 0;
        uint64_t last_used = 0;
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
    struct SwaSnapPayload {
        RawBuffer swa_ring;
        RawBuffer tail_global;
    };
    struct SwaSnapshot {
        SnapKey key{};
        int tail_pages = 0;
        std::shared_ptr<const SwaSnapPayload> payload;
        size_t bytes = 0;
        uint64_t last_used = 0;
        std::list<SnapKey>::iterator lru_it;
    };

    struct DiskBlockEntry {
        std::string path;
        size_t bytes = 0;
        uint64_t last_used = 0;
        std::list<Hash128>::iterator lru_it;
    };
    struct DiskSnapEntry {
        std::string path;
        size_t bytes = 0;
        int tail_pages = 0;
        uint64_t last_used = 0;
        std::list<SnapKey>::iterator lru_it;
    };

    struct PrefixMatch {
        bool found = false;
        bool snap_in_ram = false;
        SnapKey best_key{};
        std::vector<Hash128> bhashes;
    };

    mutable std::mutex mu_;
    std::mutex disk_io_mu_;
    std::atomic<uint64_t> tmp_seq_{0};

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
    uint64_t ram_lru_clock_ = 0;
    uint64_t disk_lru_clock_ = 0;
    bool disk_manifest_dirty_ = false;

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
    PrefixMatch find_best_prefix(
        const std::vector<int32_t>& tokens,
        const std::vector<ImageSpan>& image_spans
    ) const;
    void ensure_dma_buffers();
    void ensure_copy_pool();
    void init_disk_tier();
    std::string make_tmp_path(const std::string& final_path);
    bool write_block_file(const Hash128& hash, const RawBuffer& data, std::string& out_final_path);
    bool write_snapshot_file(const SnapKey& key, int tail_pages, const SwaSnapPayload& payload, std::string& out_final_path);
    void write_manifest_unlocked(const std::vector<uint8_t>& manifest_bytes);
    std::vector<uint8_t> take_dirty_manifest_locked();
    void flush_manifest_locked();
    void flush_manifest_under_disk_lock();
    void evict_until_fit(
        size_t extra_bytes,
        uint64_t protect_after_ts = 0,
        std::vector<GlobalBlock>* evicted_protected = nullptr
    );
    void evict_disk_until_fit(size_t extra_bytes, std::vector<std::string>* paths_to_unlink = nullptr);
    bool load_snapshot_from_disk(const SnapKey& key, SwaSnapshot& out);
    void publish_stats();
};

}
