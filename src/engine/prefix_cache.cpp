#include "prefix_cache.hpp"
#include "../common/cuda_utils.hpp"

#include <dirent.h>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <thread>

namespace mge {

namespace {

inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

inline void mix128(Hash128& h, uint64_t v) {
    h.lo = splitmix64(h.lo ^ v ^ (h.hi * 0x517cc1b727220a95ull));
    h.hi = splitmix64(h.hi + v + (h.lo >> 13) + 0x94d049bb133111ebull);
}

inline void hash_bytes(Hash128& h, const void* data, size_t len) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    size_t i = 0;
    while (i + 8 <= len) {
        uint64_t w = 0;
        std::memcpy(&w, p + i, 8);
        mix128(h, w);
        i += 8;
    }
    if (i < len) {
        uint64_t w = 0;
        std::memcpy(&w, p + i, len - i);
        mix128(h, w ^ (static_cast<uint64_t>(len - i) << 56));
    }
}

inline void hash_file_if_exists(Hash128& h, const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        mix128(h, 0xdeadbeef00000001ull);
        return;
    }
    std::string tag = path.filename().string();
    hash_bytes(h, tag.data(), tag.size());
    char buf[65536];
    while (ifs) {
        ifs.read(buf, sizeof(buf));
        std::streamsize got = ifs.gcount();
        if (got > 0) hash_bytes(h, buf, static_cast<size_t>(got));
    }
}

constexpr uint64_t kDiskMagic = 0x4B56433145474D01ull;
constexpr uint32_t kDiskVersion = 1;
constexpr uint32_t kDiskKindBlock = 1;
constexpr uint32_t kDiskKindSnap = 2;

struct DiskFileHeader {
    uint64_t magic = 0;
    uint32_t version = 0;
    uint32_t kind = 0;
    uint64_t fingerprint = 0;
    uint64_t hash_lo = 0;
    uint64_t hash_hi = 0;
    int32_t n_snap = 0;
    int32_t tail_pages = 0;
    uint64_t payload_bytes = 0;
};
static_assert(sizeof(DiskFileHeader) == 56, "Unexpected DiskFileHeader size");

bool write_all_fd(int fd, const void* data, size_t len) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    size_t done = 0;
    while (done < len) {
        ssize_t n = write(fd, p + done, len - done);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        done += static_cast<size_t>(n);
    }
    return true;
}

bool read_all_fd(int fd, void* data, size_t len) {
    uint8_t* p = static_cast<uint8_t*>(data);
    size_t done = 0;
    while (done < len) {
        ssize_t n = read(fd, p + done, len - done);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        done += static_cast<size_t>(n);
    }
    return true;
}

void ensure_dir_0700(const std::filesystem::path& p) {
    std::error_code ec;
    std::filesystem::create_directories(p, ec);
    if (ec) {
        throw std::runtime_error("Failed to create prefix cache dir " + p.string() + ": " + ec.message());
    }
    chmod(p.c_str(), 0700);
}

std::string format_hash128(const Hash128& h) {
    char buf[33];
    std::snprintf(buf, sizeof(buf), "%016llx%016llx",
                  static_cast<unsigned long long>(h.hi),
                  static_cast<unsigned long long>(h.lo));
    return std::string(buf);
}

std::string block_file_path(const std::string& disk_dir, const Hash128& h) {
    return disk_dir + "/blocks/" + format_hash128(h) + ".blk";
}

std::string snap_file_path(const std::string& disk_dir, int32_t n_snap, const Hash128& h) {
    return disk_dir + "/snaps/" + std::to_string(n_snap) + "_" + format_hash128(h) + ".snp";
}

int64_t mtime_ns(const struct stat& st) {
    return static_cast<int64_t>(st.st_mtim.tv_sec) * 1000000000LL + static_cast<int64_t>(st.st_mtim.tv_nsec);
}

constexpr size_t kCodesPageBytes = static_cast<size_t>(kv::kNumKvHeads) * kv::kPageSize * kv::kWordsPerHead * sizeof(uint32_t);
constexpr size_t kParamsPageBytes = static_cast<size_t>(kv::kNumKvHeads) * kv::kPageSize * kv::kGroupsPerHead * sizeof(half2);

inline size_t arr_page_bytes(int arr) {
    return (arr < 2) ? kCodesPageBytes : kParamsPageBytes;
}

inline size_t arr_block_slice_bytes(int arr) {
    return arr_page_bytes(arr) * PrefixCache::kPagesPerBlock;
}

inline size_t arr_offset_in_block(int arr, int g) {
    const size_t c_all = static_cast<size_t>(kv::kNumGlobalLayers) * arr_block_slice_bytes(0);
    const size_t p_all = static_cast<size_t>(kv::kNumGlobalLayers) * arr_block_slice_bytes(2);
    if (arr == 0) return static_cast<size_t>(g) * arr_block_slice_bytes(0);
    if (arr == 1) return c_all + static_cast<size_t>(g) * arr_block_slice_bytes(1);
    if (arr == 2) return 2 * c_all + static_cast<size_t>(g) * arr_block_slice_bytes(2);
    return 2 * c_all + p_all + static_cast<size_t>(g) * arr_block_slice_bytes(3);
}

inline size_t arr_offset_in_tail(int arr, int g, int tail_pages) {
    const size_t c_all = static_cast<size_t>(kv::kNumGlobalLayers) * tail_pages * kCodesPageBytes;
    const size_t p_all = static_cast<size_t>(kv::kNumGlobalLayers) * tail_pages * kParamsPageBytes;
    const size_t sb = static_cast<size_t>(tail_pages) * arr_page_bytes(arr);
    if (arr == 0) return static_cast<size_t>(g) * sb;
    if (arr == 1) return c_all + static_cast<size_t>(g) * sb;
    if (arr == 2) return 2 * c_all + static_cast<size_t>(g) * sb;
    return 2 * c_all + p_all + static_cast<size_t>(g) * sb;
}

inline uint8_t* global_dev_ptr(const kv::KvCacheView& kv, int arr, int g, int start_page) {
    const size_t page_off = static_cast<size_t>(g) * kv.max_pages + start_page;
    if (arr == 0) return reinterpret_cast<uint8_t*>(kv.global_k_codes) + page_off * kCodesPageBytes;
    if (arr == 1) return reinterpret_cast<uint8_t*>(kv.global_v_codes) + page_off * kCodesPageBytes;
    if (arr == 2) return reinterpret_cast<uint8_t*>(kv.global_k_params) + page_off * kParamsPageBytes;
    return reinterpret_cast<uint8_t*>(kv.global_v_params) + page_off * kParamsPageBytes;
}

}

std::vector<Hash128> compute_prefix_hashes(
    const std::vector<int32_t>& tokens,
    const std::vector<ImageSpan>& image_spans,
    int max_len,
    Hash128* target_hash
) {
    const int L = (max_len >= 0 && max_len <= static_cast<int>(tokens.size()))
        ? max_len
        : static_cast<int>(tokens.size());
    std::vector<Hash128> block_hashes;
    block_hashes.reserve(L / PrefixCache::kBlockTokens);

    Hash128 h{0x243f6a8885a308d3ull, 0x13198a2e03707344ull};
    size_t span_idx = 0;

    for (int i = 0; i < L; ++i) {
        mix128(h, static_cast<uint64_t>(static_cast<uint32_t>(tokens[i])));
        while (span_idx < image_spans.size() &&
               image_spans[span_idx].token_offset + image_spans[span_idx].n_tokens <= i) {
            ++span_idx;
        }
        if (span_idx < image_spans.size()) {
            const ImageSpan& sp = image_spans[span_idx];
            if (i >= sp.token_offset && i < sp.token_offset + sp.n_tokens) {
                mix128(h, sp.digest_lo ^ 0xa5a5a5a5a5a5a5a5ull);
                mix128(h, sp.digest_hi ^ static_cast<uint64_t>(i - sp.token_offset));
            }
        }
        if ((i + 1) % PrefixCache::kBlockTokens == 0) {
            block_hashes.push_back(h);
        }
    }
    if (target_hash) *target_hash = h;
    return block_hashes;
}

uint64_t compute_model_fingerprint(const std::string& model_dir, const MuseGlimmerConfig& cfg) {
    namespace fs = std::filesystem;
    Hash128 h{0x6a09e667f3bcc908ull, 0xbb67ae8584caa73bull};
    mix128(h, kDiskMagic);
    mix128(h, kDiskVersion);
    mix128(h, PrefixCache::kBlockTokens);
    mix128(h, kv::kNumLayers);
    mix128(h, kv::kNumSwaLayers);
    mix128(h, kv::kNumGlobalLayers);
    mix128(h, kv::kSwaRingCap);
    mix128(h, kv::kPageSize);
    mix128(h, kv::kHeadDim);
    mix128(h, kv::kNumKvHeads);

    mix128(h, static_cast<uint64_t>(cfg.hidden_size));
    mix128(h, static_cast<uint64_t>(cfg.intermediate_size));
    mix128(h, static_cast<uint64_t>(cfg.vocab_size));
    mix128(h, static_cast<uint64_t>(cfg.num_attention_heads));
    mix128(h, static_cast<uint64_t>(cfg.num_key_value_heads));
    mix128(h, static_cast<uint64_t>(cfg.sliding_window));
    hash_bytes(h, &cfg.rms_norm_eps, sizeof(cfg.rms_norm_eps));
    hash_bytes(h, &cfg.post_norm_eps, sizeof(cfg.post_norm_eps));
    hash_bytes(h, &cfg.qk_scale_factor, sizeof(cfg.qk_scale_factor));
    hash_bytes(h, &cfg.default_rope_theta, sizeof(cfg.default_rope_theta));

    fs::path dir(model_dir);
    hash_file_if_exists(h, dir / "config.json");
    hash_file_if_exists(h, dir / "tokenizer.json");

    fs::path idx_path = dir / "model.safetensors.index.json";
    if (fs::exists(idx_path)) {
        hash_file_if_exists(h, idx_path);
    }
    std::vector<std::pair<std::string, uint64_t>> shards;
    std::error_code ec;
    if (fs::is_directory(dir, ec)) {
        for (const auto& ent : fs::directory_iterator(dir, ec)) {
            if (!ent.is_regular_file(ec)) continue;
            if (ent.path().extension() == ".safetensors") {
                shards.emplace_back(ent.path().filename().string(), static_cast<uint64_t>(ent.file_size(ec)));
            }
        }
    }
    std::sort(shards.begin(), shards.end());
    for (const auto& [name, sz] : shards) {
        hash_bytes(h, name.data(), name.size());
        mix128(h, sz);
    }
    return h.lo ^ splitmix64(h.hi);
}

size_t PrefixCache::global_block_bytes() {
    return static_cast<size_t>(kv::kNumGlobalLayers) * 2 * (arr_block_slice_bytes(0) + arr_block_slice_bytes(2));
}

size_t PrefixCache::swa_snapshot_bytes(int tail_pages) {
    const size_t tail_b = static_cast<size_t>(kv::kNumGlobalLayers) * tail_pages * 2 * (kCodesPageBytes + kParamsPageBytes);
    return kv::swa_pool_bytes() + tail_b;
}

PrefixCache::PrefixCache(
    size_t max_bytes,
    const std::string& disk_dir,
    size_t disk_max_bytes,
    uint64_t model_fingerprint
) : max_bytes_(max_bytes),
    disk_dir_(disk_dir),
    disk_max_bytes_(disk_max_bytes),
    model_fingerprint_(model_fingerprint) {
    if (disk_enabled()) {
        init_disk_tier();
    }
}

PrefixCache::~PrefixCache() {
    for (int i = 0; i < 2; ++i) {
        if (dma_ev_[i]) cudaEventDestroy(dma_ev_[i]);
        if (dma_buf_[i]) cudaFreeHost(dma_buf_[i]);
    }
    if (disk_lock_fd_ >= 0) {
        flock(disk_lock_fd_, LOCK_UN);
        close(disk_lock_fd_);
        disk_lock_fd_ = -1;
    }
}

struct PrefixCache::CopyPool {
    static constexpr int kWorkers = 3;
    std::mutex mtx;
    std::condition_variable cv;
    std::atomic<bool> stop{false};
    std::atomic<uint64_t> job_gen{0};
    std::atomic<int> done{0};
    std::atomic<bool> busy_hint{false};
    std::function<void(int)> task;
    std::thread threads[kWorkers];

    CopyPool() {
        for (int w = 0; w < kWorkers; ++w) {
            threads[w] = std::thread([this, w]() {
                uint64_t seen = 0;
                while (true) {
                    uint64_t cur = job_gen.load(std::memory_order_acquire);
                    if (cur == seen) {
                        if (busy_hint.load(std::memory_order_relaxed)) {
                            for (int spin = 0; spin < 2000 && cur == seen && !stop.load(std::memory_order_relaxed); ++spin) {
                                #if defined(__x86_64__)
                                __builtin_ia32_pause();
                                #endif
                                cur = job_gen.load(std::memory_order_acquire);
                            }
                        }
                        if (cur == seen) {
                            std::unique_lock<std::mutex> lk(mtx);
                            cv.wait(lk, [&]() {
                                return stop.load(std::memory_order_relaxed) ||
                                       job_gen.load(std::memory_order_acquire) != seen;
                            });
                            cur = job_gen.load(std::memory_order_acquire);
                        }
                    }
                    if (stop.load(std::memory_order_acquire) && cur == seen) break;
                    seen = cur;
                    task(w);
                    done.fetch_add(1, std::memory_order_release);
                }
            });
        }
    }

    ~CopyPool() {
        {
            std::lock_guard<std::mutex> lk(mtx);
            stop.store(true, std::memory_order_release);
            busy_hint.store(false, std::memory_order_relaxed);
        }
        cv.notify_all();
        for (auto& t : threads) {
            if (t.joinable()) t.join();
        }
    }

    void set_busy(bool b) {
        busy_hint.store(b, std::memory_order_relaxed);
    }

    template <typename Fn>
    void run(Fn&& fn) {
        task = [&](int w) { fn(w); };
        done.store(0, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(mtx);
            job_gen.fetch_add(1, std::memory_order_release);
        }
        cv.notify_all();
        fn(kWorkers);
        while (done.load(std::memory_order_acquire) < kWorkers) {
            #if defined(__x86_64__)
            __builtin_ia32_pause();
            #endif
        }
        task = nullptr;
    }
};

void PrefixCache::ensure_copy_pool() {
    if (!copy_pool_) {
        copy_pool_ = std::make_unique<CopyPool>();
    }
}

void PrefixCache::ensure_dma_buffers() {
    if (dma_buf_[0]) return;
    for (int i = 0; i < 2; ++i) {
        CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&dma_buf_[i]), kDmaBufBytes, cudaHostAllocDefault));
        CUDA_CHECK(cudaEventCreateWithFlags(&dma_ev_[i], cudaEventDisableTiming));
    }
}

void PrefixCache::init_disk_tier() {
    namespace fs = std::filesystem;
    fs::path root(disk_dir_);
    fs::path blocks_dir = root / "blocks";
    fs::path snaps_dir = root / "snaps";
    ensure_dir_0700(root);
    ensure_dir_0700(blocks_dir);
    ensure_dir_0700(snaps_dir);

    const std::string lock_path = (root / ".lock").string();
    disk_lock_fd_ = open(lock_path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0600);
    if (disk_lock_fd_ < 0 || flock(disk_lock_fd_, LOCK_EX | LOCK_NB) != 0) {
        if (disk_lock_fd_ >= 0) {
            close(disk_lock_fd_);
            disk_lock_fd_ = -1;
        }
        throw std::runtime_error("Prefix cache directory is already locked by another server instance: " + disk_dir_);
    }

    struct ScannedBlock {
        Hash128 hash{};
        std::string path;
        size_t bytes = 0;
        int64_t mtime = 0;
    };
    struct ScannedSnap {
        SnapKey key{};
        std::string path;
        size_t bytes = 0;
        int tail_pages = 0;
        int64_t mtime = 0;
    };
    std::vector<ScannedBlock> found_blocks;
    std::vector<ScannedSnap> found_snaps;
    const size_t expected_blk_bytes = global_block_bytes();

    auto scan_dir = [&](const fs::path& dir, uint32_t expected_kind, const char* ext) {
        std::error_code ec;
        for (const auto& ent : fs::directory_iterator(dir, ec)) {
            if (!ent.is_regular_file(ec)) continue;
            const std::string fname = ent.path().filename().string();
            if (fname.find(".tmp.") != std::string::npos) {
                unlink(ent.path().c_str());
                continue;
            }
            if (ent.path().extension() != ext) continue;

            const std::string path_str = ent.path().string();
            struct stat st{};
            if (stat(path_str.c_str(), &st) != 0) continue;
            if (static_cast<size_t>(st.st_size) < sizeof(DiskFileHeader)) continue;

            int fd = open(path_str.c_str(), O_RDONLY);
            if (fd < 0) continue;
            DiskFileHeader hdr{};
            const bool hdr_ok = read_all_fd(fd, &hdr, sizeof(hdr));
            close(fd);
            if (!hdr_ok) continue;
            if (hdr.magic != kDiskMagic || hdr.version != kDiskVersion || hdr.kind != expected_kind) continue;
            if (model_fingerprint_ != 0 && hdr.fingerprint != model_fingerprint_) continue;
            if (static_cast<size_t>(st.st_size) != sizeof(DiskFileHeader) + static_cast<size_t>(hdr.payload_bytes)) {
                continue;
            }

            if (expected_kind == kDiskKindBlock) {
                if (hdr.payload_bytes != expected_blk_bytes) continue;
                found_blocks.push_back(ScannedBlock{
                    Hash128{hdr.hash_lo, hdr.hash_hi}, path_str, static_cast<size_t>(hdr.payload_bytes), mtime_ns(st)
                });
            } else {
                if (hdr.n_snap <= 0 || hdr.tail_pages < 0 || hdr.tail_pages > kPagesPerBlock) continue;
                if (hdr.payload_bytes != swa_snapshot_bytes(hdr.tail_pages)) continue;
                found_snaps.push_back(ScannedSnap{
                    SnapKey{hdr.n_snap, Hash128{hdr.hash_lo, hdr.hash_hi}},
                    path_str, static_cast<size_t>(hdr.payload_bytes), hdr.tail_pages, mtime_ns(st)
                });
            }
        }
    };

    scan_dir(blocks_dir, kDiskKindBlock, ".blk");
    scan_dir(snaps_dir, kDiskKindSnap, ".snp");

    std::sort(found_blocks.begin(), found_blocks.end(),
              [](const ScannedBlock& a, const ScannedBlock& b) { return a.mtime > b.mtime; });
    std::sort(found_snaps.begin(), found_snaps.end(),
              [](const ScannedSnap& a, const ScannedSnap& b) { return a.mtime > b.mtime; });

    for (const auto& b : found_blocks) {
        if (disk_blocks_.count(b.hash)) continue;
        disk_block_lru_.push_back(b.hash);
        auto it = std::prev(disk_block_lru_.end());
        disk_blocks_.emplace(b.hash, DiskBlockEntry{b.path, b.bytes, it});
        disk_used_bytes_ += b.bytes;
    }
    for (const auto& s : found_snaps) {
        if (disk_snapshots_.count(s.key)) continue;
        disk_snap_lru_.push_back(s.key);
        auto it = std::prev(disk_snap_lru_.end());
        disk_snapshots_.emplace(s.key, DiskSnapEntry{s.path, s.bytes, s.tail_pages, it});
        disk_used_bytes_ += s.bytes;
    }

    evict_disk_until_fit(0);
    publish_stats();
}

void PrefixCache::publish_stats() {
    stat_used_bytes_.store(used_bytes_, std::memory_order_relaxed);
    stat_num_blocks_.store(blocks_.size(), std::memory_order_relaxed);
    stat_num_snapshots_.store(snapshots_.size(), std::memory_order_relaxed);
    stat_disk_used_bytes_.store(disk_used_bytes_, std::memory_order_relaxed);
    stat_disk_num_blocks_.store(disk_blocks_.size(), std::memory_order_relaxed);
    stat_disk_num_snapshots_.store(disk_snapshots_.size(), std::memory_order_relaxed);
    stat_hits_.store(hits_, std::memory_order_relaxed);
    stat_misses_.store(misses_, std::memory_order_relaxed);
    stat_evictions_.store(evictions_, std::memory_order_relaxed);
    stat_disk_hits_.store(disk_hits_, std::memory_order_relaxed);
    stat_disk_writes_.store(disk_writes_, std::memory_order_relaxed);
}

void PrefixCache::evict_disk_until_fit(size_t extra_bytes) {
    if (!disk_enabled() || extra_bytes > disk_max_bytes_) return;
    while (disk_used_bytes_ + extra_bytes > disk_max_bytes_) {
        if (!disk_snap_lru_.empty() && (disk_snap_lru_.size() > 1 || disk_block_lru_.empty())) {
            SnapKey k = disk_snap_lru_.back();
            disk_snap_lru_.pop_back();
            auto it = disk_snapshots_.find(k);
            if (it != disk_snapshots_.end()) {
                unlink(it->second.path.c_str());
                disk_used_bytes_ = (disk_used_bytes_ >= it->second.bytes) ? (disk_used_bytes_ - it->second.bytes) : 0;
                disk_snapshots_.erase(it);
                ++evictions_;
            }
        } else if (!disk_block_lru_.empty()) {
            Hash128 h = disk_block_lru_.back();
            disk_block_lru_.pop_back();
            auto it = disk_blocks_.find(h);
            if (it != disk_blocks_.end()) {
                unlink(it->second.path.c_str());
                disk_used_bytes_ = (disk_used_bytes_ >= it->second.bytes) ? (disk_used_bytes_ - it->second.bytes) : 0;
                disk_blocks_.erase(it);
                ++evictions_;
            }
        } else {
            break;
        }
    }
}

bool PrefixCache::persist_block(const GlobalBlock& blk) {
    if (!disk_enabled() || blk.bytes == 0 || blk.bytes > disk_max_bytes_) return false;
    auto existing = disk_blocks_.find(blk.hash);
    if (existing != disk_blocks_.end()) {
        disk_block_lru_.splice(disk_block_lru_.begin(), disk_block_lru_, existing->second.lru_it);
        return true;
    }

    evict_disk_until_fit(blk.bytes);
    if (disk_used_bytes_ + blk.bytes > disk_max_bytes_) return false;

    const std::string final_path = block_file_path(disk_dir_, blk.hash);
    const std::string tmp_path = final_path + ".tmp." + std::to_string(getpid());
    int fd = open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) return false;

    DiskFileHeader hdr{};
    hdr.magic = kDiskMagic;
    hdr.version = kDiskVersion;
    hdr.kind = kDiskKindBlock;
    hdr.fingerprint = model_fingerprint_;
    hdr.hash_lo = blk.hash.lo;
    hdr.hash_hi = blk.hash.hi;
    hdr.payload_bytes = static_cast<uint64_t>(blk.data.size());

    const bool ok = write_all_fd(fd, &hdr, sizeof(hdr)) &&
                    write_all_fd(fd, blk.data.data(), blk.data.size());
    const bool closed_ok = (close(fd) == 0);
    if (!ok || !closed_ok) {
        unlink(tmp_path.c_str());
        return false;
    }
    if (rename(tmp_path.c_str(), final_path.c_str()) != 0) {
        unlink(tmp_path.c_str());
        return false;
    }

    disk_block_lru_.push_front(blk.hash);
    disk_blocks_.emplace(blk.hash, DiskBlockEntry{final_path, blk.bytes, disk_block_lru_.begin()});
    disk_used_bytes_ += blk.bytes;
    ++disk_writes_;
    return true;
}

bool PrefixCache::persist_snapshot(const SwaSnapshot& sn) {
    if (!disk_enabled() || sn.bytes == 0 || sn.bytes > disk_max_bytes_) return false;
    auto existing = disk_snapshots_.find(sn.key);
    if (existing != disk_snapshots_.end()) {
        disk_snap_lru_.splice(disk_snap_lru_.begin(), disk_snap_lru_, existing->second.lru_it);
        return true;
    }

    evict_disk_until_fit(sn.bytes);
    if (disk_used_bytes_ + sn.bytes > disk_max_bytes_) return false;

    const std::string final_path = snap_file_path(disk_dir_, sn.key.n_snap, sn.key.hash);
    const std::string tmp_path = final_path + ".tmp." + std::to_string(getpid());
    int fd = open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) return false;

    DiskFileHeader hdr{};
    hdr.magic = kDiskMagic;
    hdr.version = kDiskVersion;
    hdr.kind = kDiskKindSnap;
    hdr.fingerprint = model_fingerprint_;
    hdr.hash_lo = sn.key.hash.lo;
    hdr.hash_hi = sn.key.hash.hi;
    hdr.n_snap = sn.key.n_snap;
    hdr.tail_pages = sn.tail_pages;
    hdr.payload_bytes = static_cast<uint64_t>(sn.swa_ring.size() + sn.tail_global.size());

    bool ok = write_all_fd(fd, &hdr, sizeof(hdr)) &&
              write_all_fd(fd, sn.swa_ring.data(), sn.swa_ring.size());
    if (ok && !sn.tail_global.empty()) {
        ok = write_all_fd(fd, sn.tail_global.data(), sn.tail_global.size());
    }
    const bool closed_ok = (close(fd) == 0);
    if (!ok || !closed_ok) {
        unlink(tmp_path.c_str());
        return false;
    }
    if (rename(tmp_path.c_str(), final_path.c_str()) != 0) {
        unlink(tmp_path.c_str());
        return false;
    }

    disk_snap_lru_.push_front(sn.key);
    disk_snapshots_.emplace(sn.key, DiskSnapEntry{final_path, sn.bytes, sn.tail_pages, disk_snap_lru_.begin()});
    disk_used_bytes_ += sn.bytes;
    ++disk_writes_;
    return true;
}

bool PrefixCache::load_block_from_disk(const Hash128& hash, GlobalBlock& out) {
    auto it = disk_blocks_.find(hash);
    if (it == disk_blocks_.end()) return false;
    const std::string path = it->second.path;
    const size_t expected_bytes = it->second.bytes;

    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        disk_block_lru_.erase(it->second.lru_it);
        disk_used_bytes_ = (disk_used_bytes_ >= expected_bytes) ? (disk_used_bytes_ - expected_bytes) : 0;
        disk_blocks_.erase(it);
        return false;
    }

    DiskFileHeader hdr{};
    out.hash = hash;
    out.bytes = expected_bytes;
    out.data.allocate(expected_bytes);
    const bool ok = read_all_fd(fd, &hdr, sizeof(hdr)) &&
                    hdr.magic == kDiskMagic && hdr.version == kDiskVersion &&
                    hdr.kind == kDiskKindBlock &&
                    (model_fingerprint_ == 0 || hdr.fingerprint == model_fingerprint_) &&
                    hdr.hash_lo == hash.lo && hdr.hash_hi == hash.hi &&
                    hdr.payload_bytes == expected_bytes &&
                    read_all_fd(fd, out.data.data(), expected_bytes);
    close(fd);

    if (!ok) {
        unlink(path.c_str());
        disk_block_lru_.erase(it->second.lru_it);
        disk_used_bytes_ = (disk_used_bytes_ >= expected_bytes) ? (disk_used_bytes_ - expected_bytes) : 0;
        disk_blocks_.erase(it);
        return false;
    }

    utimensat(AT_FDCWD, path.c_str(), nullptr, 0);
    disk_block_lru_.splice(disk_block_lru_.begin(), disk_block_lru_, it->second.lru_it);
    return true;
}

bool PrefixCache::load_snapshot_from_disk(const SnapKey& key, SwaSnapshot& out) {
    auto it = disk_snapshots_.find(key);
    if (it == disk_snapshots_.end()) return false;
    const std::string path = it->second.path;
    const size_t expected_bytes = it->second.bytes;
    const int expected_tail_pages = it->second.tail_pages;
    const size_t swa_total = kv::swa_pool_bytes();
    const size_t tail_bytes = expected_bytes - swa_total;

    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        disk_snap_lru_.erase(it->second.lru_it);
        disk_used_bytes_ = (disk_used_bytes_ >= expected_bytes) ? (disk_used_bytes_ - expected_bytes) : 0;
        disk_snapshots_.erase(it);
        return false;
    }

    DiskFileHeader hdr{};
    out.key = key;
    out.tail_pages = expected_tail_pages;
    out.bytes = expected_bytes;
    out.swa_ring.allocate(swa_total);
    out.tail_global.allocate(tail_bytes);
    bool ok = read_all_fd(fd, &hdr, sizeof(hdr)) &&
              hdr.magic == kDiskMagic && hdr.version == kDiskVersion &&
              hdr.kind == kDiskKindSnap &&
              (model_fingerprint_ == 0 || hdr.fingerprint == model_fingerprint_) &&
              hdr.hash_lo == key.hash.lo && hdr.hash_hi == key.hash.hi &&
              hdr.n_snap == key.n_snap && hdr.tail_pages == expected_tail_pages &&
              hdr.payload_bytes == expected_bytes &&
              read_all_fd(fd, out.swa_ring.data(), swa_total);
    if (ok && tail_bytes > 0) {
        ok = read_all_fd(fd, out.tail_global.data(), tail_bytes);
    }
    close(fd);

    if (!ok) {
        unlink(path.c_str());
        disk_snap_lru_.erase(it->second.lru_it);
        disk_used_bytes_ = (disk_used_bytes_ >= expected_bytes) ? (disk_used_bytes_ - expected_bytes) : 0;
        disk_snapshots_.erase(it);
        return false;
    }

    utimensat(AT_FDCWD, path.c_str(), nullptr, 0);
    disk_snap_lru_.splice(disk_snap_lru_.begin(), disk_snap_lru_, it->second.lru_it);
    return true;
}

void PrefixCache::flush_to_disk() {
    if (!disk_enabled()) return;
    for (auto rit = block_lru_.rbegin(); rit != block_lru_.rend(); ++rit) {
        if (disk_blocks_.count(*rit)) continue;
        auto bit = blocks_.find(*rit);
        if (bit != blocks_.end()) {
            (void)persist_block(bit->second);
        }
    }
    for (auto rit = snap_lru_.rbegin(); rit != snap_lru_.rend(); ++rit) {
        if (disk_snapshots_.count(*rit)) continue;
        auto sit = snapshots_.find(*rit);
        if (sit != snapshots_.end()) {
            (void)persist_snapshot(sit->second);
        }
    }
    publish_stats();
}

void PrefixCache::clear() {
    blocks_.clear();
    block_lru_.clear();
    snapshots_.clear();
    snap_lru_.clear();
    used_bytes_ = 0;

    if (disk_enabled()) {
        for (const auto& [h, ent] : disk_blocks_) {
            (void)h;
            unlink(ent.path.c_str());
        }
        for (const auto& [k, ent] : disk_snapshots_) {
            (void)k;
            unlink(ent.path.c_str());
        }
        disk_blocks_.clear();
        disk_block_lru_.clear();
        disk_snapshots_.clear();
        disk_snap_lru_.clear();
        disk_used_bytes_ = 0;
    }
    publish_stats();
}

PrefixCacheStats PrefixCache::stats() const {
    return PrefixCacheStats{
        stat_used_bytes_.load(std::memory_order_relaxed),
        max_bytes_,
        stat_num_blocks_.load(std::memory_order_relaxed),
        stat_num_snapshots_.load(std::memory_order_relaxed),
        stat_disk_used_bytes_.load(std::memory_order_relaxed),
        disk_max_bytes_,
        stat_disk_num_blocks_.load(std::memory_order_relaxed),
        stat_disk_num_snapshots_.load(std::memory_order_relaxed),
        stat_hits_.load(std::memory_order_relaxed),
        stat_misses_.load(std::memory_order_relaxed),
        stat_evictions_.load(std::memory_order_relaxed),
        stat_disk_hits_.load(std::memory_order_relaxed),
        stat_disk_writes_.load(std::memory_order_relaxed)
    };
}

void PrefixCache::evict_until_fit(size_t extra_bytes) {
    if (extra_bytes > max_bytes_) return;
    while (used_bytes_ + extra_bytes > max_bytes_) {
        if (!snap_lru_.empty() && (snap_lru_.size() > 1 || block_lru_.empty())) {
            SnapKey k = snap_lru_.back();
            snap_lru_.pop_back();
            auto it = snapshots_.find(k);
            if (it != snapshots_.end()) {
                if (disk_enabled() && !disk_snapshots_.count(k)) {
                    (void)persist_snapshot(it->second);
                }
                used_bytes_ -= it->second.bytes;
                snapshots_.erase(it);
                ++evictions_;
            }
        } else if (!block_lru_.empty()) {
            Hash128 h = block_lru_.back();
            block_lru_.pop_back();
            auto it = blocks_.find(h);
            if (it != blocks_.end()) {
                if (disk_enabled() && !disk_blocks_.count(h)) {
                    (void)persist_block(it->second);
                }
                used_bytes_ -= it->second.bytes;
                blocks_.erase(it);
                ++evictions_;
            }
        } else {
            break;
        }
    }
    publish_stats();
}

PrefixRestoreResult PrefixCache::restore_best_prefix(
    MuseGlimmerEngine& engine,
    const std::vector<int32_t>& tokens,
    const std::vector<ImageSpan>& image_spans
) {
    PrefixRestoreResult res;
    if (tokens.size() < 2) {
        ++misses_;
        publish_stats();
        return res;
    }
    const int max_restore = static_cast<int>(tokens.size()) - 1;

    std::vector<int> snap_lens;
    snap_lens.reserve(snapshots_.size() + disk_snapshots_.size());
    for (const auto& [sk, sn] : snapshots_) {
        (void)sn;
        if (sk.n_snap > 0 && sk.n_snap <= max_restore) {
            snap_lens.push_back(sk.n_snap);
        }
    }
    for (const auto& [sk, sn] : disk_snapshots_) {
        (void)sn;
        if (sk.n_snap > 0 && sk.n_snap <= max_restore) {
            snap_lens.push_back(sk.n_snap);
        }
    }
    std::sort(snap_lens.begin(), snap_lens.end());
    snap_lens.erase(std::unique(snap_lens.begin(), snap_lens.end()), snap_lens.end());
    std::vector<Hash128> snap_hashes(snap_lens.size());

    std::vector<Hash128> bhashes;
    bhashes.reserve(max_restore / kBlockTokens);
    {
        Hash128 h{0x243f6a8885a308d3ull, 0x13198a2e03707344ull};
        size_t span_idx = 0;
        size_t next_snap = 0;
        for (int i = 0; i < max_restore; ++i) {
            mix128(h, static_cast<uint64_t>(static_cast<uint32_t>(tokens[i])));
            while (span_idx < image_spans.size() &&
                   image_spans[span_idx].token_offset + image_spans[span_idx].n_tokens <= i) {
                ++span_idx;
            }
            if (span_idx < image_spans.size()) {
                const ImageSpan& sp = image_spans[span_idx];
                if (i >= sp.token_offset && i < sp.token_offset + sp.n_tokens) {
                    mix128(h, sp.digest_lo ^ 0xa5a5a5a5a5a5a5a5ull);
                    mix128(h, sp.digest_hi ^ static_cast<uint64_t>(i - sp.token_offset));
                }
            }
            const int len = i + 1;
            if (len % kBlockTokens == 0) {
                bhashes.push_back(h);
            }
            if (next_snap < snap_lens.size() && len == snap_lens[next_snap]) {
                snap_hashes[next_snap] = h;
                ++next_snap;
            }
        }
    }

    int b_hit = 0;
    while (b_hit < static_cast<int>(bhashes.size()) &&
           (blocks_.count(bhashes[b_hit]) != 0 || disk_blocks_.count(bhashes[b_hit]) != 0)) {
        ++b_hit;
    }

    bool found_snap = false;
    bool snap_in_ram = false;
    SnapKey best_key{};
    auto try_snap_key = [&](const SnapKey& sk, bool in_ram) {
        if (sk.n_snap <= 0 || sk.n_snap > max_restore) return;
        if (sk.n_snap / kBlockTokens > b_hit) return;
        if (found_snap && sk.n_snap < best_key.n_snap) return;
        if (found_snap && sk.n_snap == best_key.n_snap && (snap_in_ram || !in_ram)) return;
        auto lit = std::lower_bound(snap_lens.begin(), snap_lens.end(), sk.n_snap);
        if (lit != snap_lens.end() && *lit == sk.n_snap) {
            const size_t idx = static_cast<size_t>(lit - snap_lens.begin());
            if (snap_hashes[idx] == sk.hash) {
                found_snap = true;
                snap_in_ram = in_ram;
                best_key = sk;
            }
        }
    };

    for (const auto& [sk, sn] : snapshots_) {
        (void)sn;
        try_snap_key(sk, true);
    }
    for (const auto& [sk, sn] : disk_snapshots_) {
        (void)sn;
        try_snap_key(sk, false);
    }

    if (!found_snap) {
        ++misses_;
        publish_stats();
        return res;
    }

    const int restore_blocks = best_key.n_snap / kBlockTokens;
    const int restore_len = best_key.n_snap;
    auto t0 = std::chrono::high_resolution_clock::now();

    ensure_copy_pool();
    struct PoolBusyGuard {
        CopyPool* pool;
        explicit PoolBusyGuard(CopyPool* p) : pool(p) { if (pool) pool->set_busy(true); }
        ~PoolBusyGuard() { if (pool) pool->set_busy(false); }
    } pool_guard(copy_pool_.get());

    std::vector<GlobalBlock> temp_blocks;
    temp_blocks.reserve(restore_blocks);
    std::vector<int> block_temp_idx(restore_blocks, -1);
    bool used_disk = false;

    std::vector<int> missing_disk_b;
    missing_disk_b.reserve(restore_blocks);
    for (int b = restore_blocks - 1; b >= 0; --b) {
        if (blocks_.count(bhashes[b]) == 0) {
            missing_disk_b.push_back(b);
        }
    }
    if (!missing_disk_b.empty()) {
        used_disk = true;
        const size_t n_miss = missing_disk_b.size();
        temp_blocks.resize(n_miss);
        std::vector<uint8_t> ok_flags(n_miss, 0);
        std::vector<std::string> miss_paths(n_miss);
        std::vector<size_t> miss_bytes(n_miss, 0);
        for (size_t i = 0; i < n_miss; ++i) {
            const int b = missing_disk_b[i];
            auto dit = disk_blocks_.find(bhashes[b]);
            if (dit == disk_blocks_.end()) {
                ++misses_;
                publish_stats();
                return res;
            }
            miss_paths[i] = dit->second.path;
            miss_bytes[i] = dit->second.bytes;
        }
        auto read_one = [&](size_t i) {
            try {
                const int b = missing_disk_b[i];
                const Hash128 h = bhashes[b];
                const size_t expected_bytes = miss_bytes[i];
                int fd = open(miss_paths[i].c_str(), O_RDONLY);
                if (fd < 0) return;
                (void)posix_fadvise(fd, 0, 0, POSIX_FADV_WILLNEED | POSIX_FADV_SEQUENTIAL);
                DiskFileHeader hdr{};
                temp_blocks[i].hash = h;
                temp_blocks[i].bytes = expected_bytes;
                temp_blocks[i].data.allocate(expected_bytes);
                const bool ok = read_all_fd(fd, &hdr, sizeof(hdr)) &&
                                hdr.magic == kDiskMagic && hdr.version == kDiskVersion &&
                                hdr.kind == kDiskKindBlock &&
                                (model_fingerprint_ == 0 || hdr.fingerprint == model_fingerprint_) &&
                                hdr.hash_lo == h.lo && hdr.hash_hi == h.hi &&
                                hdr.payload_bytes == expected_bytes &&
                                read_all_fd(fd, temp_blocks[i].data.data(), expected_bytes);
                close(fd);
                if (ok) {
                    utimensat(AT_FDCWD, miss_paths[i].c_str(), nullptr, 0);
                    ok_flags[i] = 1;
                }
            } catch (...) {
                ok_flags[i] = 0;
            }
        };
        if (n_miss < 4) {
            for (size_t i = 0; i < n_miss; ++i) read_one(i);
        } else {
            copy_pool_->run([&](int w) {
                for (size_t i = static_cast<size_t>(w); i < n_miss; i += 4) read_one(i);
            });
        }
        bool all_ok = true;
        for (size_t i = 0; i < n_miss; ++i) {
            const int b = missing_disk_b[i];
            auto dit = disk_blocks_.find(bhashes[b]);
            if (ok_flags[i]) {
                block_temp_idx[b] = static_cast<int>(i);
                if (dit != disk_blocks_.end()) {
                    disk_block_lru_.splice(disk_block_lru_.begin(), disk_block_lru_, dit->second.lru_it);
                }
            } else {
                all_ok = false;
                if (dit != disk_blocks_.end()) {
                    unlink(dit->second.path.c_str());
                    disk_used_bytes_ = (disk_used_bytes_ >= dit->second.bytes) ? (disk_used_bytes_ - dit->second.bytes) : 0;
                    disk_block_lru_.erase(dit->second.lru_it);
                    disk_blocks_.erase(dit);
                }
            }
        }
        if (!all_ok) {
            ++misses_;
            publish_stats();
            return res;
        }
    }

    SwaSnapshot temp_snap;
    const SwaSnapshot* best_snap = nullptr;
    if (snap_in_ram) {
        auto sit = snapshots_.find(best_key);
        best_snap = &sit->second;
    } else {
        if (!load_snapshot_from_disk(best_key, temp_snap)) {
            ++misses_;
            publish_stats();
            return res;
        }
        best_snap = &temp_snap;
        used_disk = true;
    }

    res.used_swa_snapshot = true;
    res.from_disk = used_disk;

    ensure_dma_buffers();
    cudaStream_t stream = engine.stream();
    const kv::KvCacheView& kv = engine.kv_view();

    int slot = 0;
    bool slot_busy[2] = {false, false};
    auto wait_slot = [&](int s) {
        if (slot_busy[s]) {
            CUDA_CHECK(cudaEventSynchronize(dma_ev_[s]));
            slot_busy[s] = false;
        }
    };

    if (restore_blocks > 0) {
        std::vector<const GlobalBlock*> bptrs(restore_blocks);
        for (int b = restore_blocks - 1; b >= 0; --b) {
            if (block_temp_idx[b] >= 0) {
                bptrs[b] = &temp_blocks[block_temp_idx[b]];
            } else {
                auto it = blocks_.find(bhashes[b]);
                bptrs[b] = &it->second;
                block_lru_.splice(block_lru_.begin(), block_lru_, it->second.lru_it);
            }
        }

        for (int arr = 0; arr < 4; ++arr) {
            const size_t sb = arr_block_slice_bytes(arr);
            const int max_b_per_chunk = std::max(1, static_cast<int>(kDmaBufBytes / sb));
            for (int b0 = 0; b0 < restore_blocks; b0 += max_b_per_chunk) {
                const int b_cnt = std::min(max_b_per_chunk, restore_blocks - b0);
                const size_t xfer_b = static_cast<size_t>(b_cnt) * sb;
                for (int g = 0; g < kv::kNumGlobalLayers; ++g) {
                    wait_slot(slot);
                    const size_t src_off = arr_offset_in_block(arr, g);
                    uint8_t* dst_stage = dma_buf_[slot];
                    if (b_cnt >= 8 && sb >= 65536) {
                        copy_pool_->run([&](int w) {
                            const int bi0 = (b_cnt * w) / 4;
                            const int bi1 = (b_cnt * (w + 1)) / 4;
                            for (int bi = bi0; bi < bi1; ++bi) {
                                std::memcpy(dst_stage + static_cast<size_t>(bi) * sb,
                                            bptrs[b0 + bi]->data.data() + src_off, sb);
                            }
                        });
                    } else {
                        for (int bi = 0; bi < b_cnt; ++bi) {
                            std::memcpy(dst_stage + static_cast<size_t>(bi) * sb,
                                        bptrs[b0 + bi]->data.data() + src_off, sb);
                        }
                    }
                    uint8_t* d_dst = global_dev_ptr(kv, arr, g, b0 * kPagesPerBlock);
                    CUDA_CHECK(cudaMemcpyAsync(d_dst, dst_stage, xfer_b, cudaMemcpyHostToDevice, stream));
                    CUDA_CHECK(cudaEventRecord(dma_ev_[slot], stream));
                    slot_busy[slot] = true;
                    slot ^= 1;
                }
            }
        }
    }

    if (snap_in_ram) {
        auto sit = snapshots_.find(best_key);
        snap_lru_.splice(snap_lru_.begin(), snap_lru_, sit->second.lru_it);
    }

    const size_t swa_total = kv::swa_pool_bytes();
    uint8_t* d_swa = static_cast<uint8_t*>(engine.kv_swa_pool_ptr());
    for (size_t off = 0; off < swa_total; off += kDmaBufBytes) {
        const size_t chunk = std::min(kDmaBufBytes, swa_total - off);
        wait_slot(slot);
        std::memcpy(dma_buf_[slot], best_snap->swa_ring.data() + off, chunk);
        CUDA_CHECK(cudaMemcpyAsync(d_swa + off, dma_buf_[slot], chunk, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaEventRecord(dma_ev_[slot], stream));
        slot_busy[slot] = true;
        slot ^= 1;
    }

    if (best_snap->tail_pages > 0) {
        const int tp = best_snap->tail_pages;
        const int start_page = restore_blocks * kPagesPerBlock;
        wait_slot(slot);
        size_t stage_off = 0;
        for (int arr = 0; arr < 4; ++arr) {
            const size_t sb = static_cast<size_t>(tp) * arr_page_bytes(arr);
            for (int g = 0; g < kv::kNumGlobalLayers; ++g) {
                const size_t src_off = arr_offset_in_tail(arr, g, tp);
                std::memcpy(dma_buf_[slot] + stage_off, best_snap->tail_global.data() + src_off, sb);
                uint8_t* d_dst = global_dev_ptr(kv, arr, g, start_page);
                CUDA_CHECK(cudaMemcpyAsync(d_dst, dma_buf_[slot] + stage_off, sb, cudaMemcpyHostToDevice, stream));
                stage_off += sb;
            }
        }
        CUDA_CHECK(cudaEventRecord(dma_ev_[slot], stream));
        slot_busy[slot] = true;
        slot ^= 1;
    }

    CUDA_CHECK(cudaStreamSynchronize(stream));
    engine.set_committed_len(restore_len);

    for (int b = restore_blocks - 1; b >= 0; --b) {
        if (block_temp_idx[b] < 0) continue;
        auto& blk = temp_blocks[block_temp_idx[b]];
        if (blocks_.count(blk.hash) || blk.bytes > max_bytes_) continue;
        evict_until_fit(blk.bytes);
        if (used_bytes_ + blk.bytes <= max_bytes_) {
            block_lru_.push_front(blk.hash);
            blk.lru_it = block_lru_.begin();
            used_bytes_ += blk.bytes;
            blocks_.emplace(blk.hash, std::move(blk));
        }
    }
    if (!snap_in_ram && !snapshots_.count(temp_snap.key) && temp_snap.bytes <= max_bytes_) {
        evict_until_fit(temp_snap.bytes);
        if (used_bytes_ + temp_snap.bytes <= max_bytes_) {
            snap_lru_.push_front(temp_snap.key);
            temp_snap.lru_it = snap_lru_.begin();
            used_bytes_ += temp_snap.bytes;
            snapshots_.emplace(temp_snap.key, std::move(temp_snap));
        }
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    res.restored_len = restore_len;
    res.restored_blocks = restore_blocks;
    res.restore_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    ++hits_;
    if (used_disk) ++disk_hits_;
    publish_stats();
    return res;
}

double PrefixCache::save_state(
    MuseGlimmerEngine& engine,
    const std::vector<int32_t>& tokens,
    const std::vector<ImageSpan>& image_spans,
    bool save_swa_snapshot,
    bool persist_swa_to_disk
) {
    const int n_snap = engine.committed_len();
    if (n_snap <= 0 || n_snap > static_cast<int>(tokens.size())) {
        return 0.0;
    }

    auto t0 = std::chrono::high_resolution_clock::now();
    Hash128 snap_hash{};
    auto bhashes = compute_prefix_hashes(tokens, image_spans, n_snap, &snap_hash);
    const int full_blocks = n_snap / kBlockTokens;

    std::vector<int> missing;
    missing.reserve(full_blocks);
    for (int b = 0; b < full_blocks; ++b) {
        if (blocks_.find(bhashes[b]) == blocks_.end()) {
            missing.push_back(b);
        }
    }
    for (int b = full_blocks - 1; b >= 0; --b) {
        auto it = blocks_.find(bhashes[b]);
        if (it == blocks_.end()) continue;
        block_lru_.splice(block_lru_.begin(), block_lru_, it->second.lru_it);
        if (disk_enabled() && !disk_blocks_.count(bhashes[b])) {
            (void)persist_block(it->second);
        }
    }

    const SnapKey skey{n_snap, snap_hash};
    const bool have_ram_snap = (snapshots_.find(skey) != snapshots_.end());
    const bool need_snap = save_swa_snapshot && !have_ram_snap;
    const bool need_disk_snap = persist_swa_to_disk && disk_enabled() &&
                                (disk_snapshots_.find(skey) == disk_snapshots_.end());

    if (missing.empty() && !need_snap && !(have_ram_snap && need_disk_snap)) {
        publish_stats();
        return 0.0;
    }

    if (missing.empty() && !need_snap && have_ram_snap && need_disk_snap) {
        auto sit = snapshots_.find(skey);
        if (sit != snapshots_.end()) {
            (void)persist_snapshot(sit->second);
        }
        publish_stats();
        auto t1 = std::chrono::high_resolution_clock::now();
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    }

    ensure_dma_buffers();
    cudaStream_t stream = engine.stream();
    const kv::KvCacheView& kv = engine.kv_view();

    struct PendingD2H {
        bool active = false;
        enum class Kind { Blocks, Contig } kind = Kind::Contig;
        std::vector<GlobalBlock>* blks = nullptr;
        int r0 = 0;
        int r_cnt = 0;
        size_t sb = 0;
        size_t dst_off = 0;
        uint8_t* dst_ptr = nullptr;
        size_t nbytes = 0;
    };
    PendingD2H pending[2];
    int slot = 0;

    auto drain_slot = [&](int s) {
        if (!pending[s].active) return;
        CUDA_CHECK(cudaEventSynchronize(dma_ev_[s]));
        const PendingD2H& p = pending[s];
        if (p.kind == PendingD2H::Kind::Blocks) {
            for (int ri = 0; ri < p.r_cnt; ++ri) {
                std::memcpy((*p.blks)[p.r0 + ri].data.data() + p.dst_off,
                            dma_buf_[s] + static_cast<size_t>(ri) * p.sb, p.sb);
            }
        } else {
            std::memcpy(p.dst_ptr, dma_buf_[s], p.nbytes);
        }
        pending[s].active = false;
    };

    if (!missing.empty()) {
        const size_t blk_bytes = global_block_bytes();
        std::vector<std::pair<int, int>> runs;
        size_t mi = 0;
        while (mi < missing.size()) {
            int run_start = missing[mi];
            size_t mi_end = mi + 1;
            while (mi_end < missing.size() && missing[mi_end] == missing[mi_end - 1] + 1) {
                ++mi_end;
            }
            runs.emplace_back(run_start, static_cast<int>(mi_end - mi));
            mi = mi_end;
        }
        for (int ri = static_cast<int>(runs.size()) - 1; ri >= 0; --ri) {
            const int run_start = runs[ri].first;
            const int run_cnt = runs[ri].second;
            std::vector<GlobalBlock> new_blks(run_cnt);
            for (int r = 0; r < run_cnt; ++r) {
                new_blks[r].hash = bhashes[run_start + r];
                new_blks[r].data.allocate(blk_bytes);
                new_blks[r].bytes = blk_bytes;
            }
            for (int arr = 0; arr < 4; ++arr) {
                const size_t sb = arr_block_slice_bytes(arr);
                const int max_b_chunk = std::max(1, static_cast<int>(kDmaBufBytes / sb));
                for (int r0 = 0; r0 < run_cnt; r0 += max_b_chunk) {
                    const int r_cnt = std::min(max_b_chunk, run_cnt - r0);
                    const size_t xfer_b = static_cast<size_t>(r_cnt) * sb;
                    for (int g = 0; g < kv::kNumGlobalLayers; ++g) {
                        drain_slot(slot);
                        const uint8_t* d_src = global_dev_ptr(kv, arr, g, (run_start + r0) * kPagesPerBlock);
                        CUDA_CHECK(cudaMemcpyAsync(dma_buf_[slot], d_src, xfer_b, cudaMemcpyDeviceToHost, stream));
                        CUDA_CHECK(cudaEventRecord(dma_ev_[slot], stream));
                        pending[slot] = PendingD2H{
                            true, PendingD2H::Kind::Blocks,
                            &new_blks, r0, r_cnt, sb, arr_offset_in_block(arr, g), nullptr, 0
                        };
                        slot ^= 1;
                    }
                }
            }
            drain_slot(0);
            drain_slot(1);
            for (int r = run_cnt - 1; r >= 0; --r) {
                if (disk_enabled() && !disk_blocks_.count(new_blks[r].hash)) {
                    (void)persist_block(new_blks[r]);
                }
                if (blocks_.count(new_blks[r].hash)) continue;
                evict_until_fit(new_blks[r].bytes);
                if (used_bytes_ + new_blks[r].bytes <= max_bytes_) {
                    block_lru_.push_front(new_blks[r].hash);
                    new_blks[r].lru_it = block_lru_.begin();
                    used_bytes_ += new_blks[r].bytes;
                    blocks_.emplace(new_blks[r].hash, std::move(new_blks[r]));
                }
            }
        }
        for (int b = full_blocks - 1; b >= 0; --b) {
            auto bit = blocks_.find(bhashes[b]);
            if (bit != blocks_.end()) {
                block_lru_.splice(block_lru_.begin(), block_lru_, bit->second.lru_it);
            }
            if (disk_enabled()) {
                auto dit = disk_blocks_.find(bhashes[b]);
                if (dit != disk_blocks_.end()) {
                    disk_block_lru_.splice(disk_block_lru_.begin(), disk_block_lru_, dit->second.lru_it);
                }
            }
        }
    }

    if (need_snap) {
        const int tail_toks = n_snap % kBlockTokens;
        const int tail_pages = (tail_toks + kv::kPageSize - 1) / kv::kPageSize;
        const size_t snap_bytes = swa_snapshot_bytes(tail_pages);
        const bool fits_ram = (snap_bytes <= max_bytes_);
        if (fits_ram || need_disk_snap) {
            SwaSnapshot sn;
            sn.key = skey;
            sn.tail_pages = tail_pages;
            const size_t swa_total = kv::swa_pool_bytes();
            sn.swa_ring.allocate(swa_total);
            const uint8_t* d_swa = static_cast<const uint8_t*>(engine.kv_swa_pool_ptr());
            for (size_t off = 0; off < swa_total; off += kDmaBufBytes) {
                const size_t chunk = std::min(kDmaBufBytes, swa_total - off);
                drain_slot(slot);
                CUDA_CHECK(cudaMemcpyAsync(dma_buf_[slot], d_swa + off, chunk, cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaEventRecord(dma_ev_[slot], stream));
                pending[slot] = PendingD2H{
                    true, PendingD2H::Kind::Contig,
                    nullptr, 0, 0, 0, 0, sn.swa_ring.data() + off, chunk
                };
                slot ^= 1;
            }

            if (tail_pages > 0) {
                const size_t tail_bytes = snap_bytes - swa_total;
                sn.tail_global.allocate(tail_bytes);
                const int start_page = full_blocks * kPagesPerBlock;
                for (int arr = 0; arr < 4; ++arr) {
                    const size_t sb = static_cast<size_t>(tail_pages) * arr_page_bytes(arr);
                    for (int g = 0; g < kv::kNumGlobalLayers; ++g) {
                        drain_slot(slot);
                        const uint8_t* d_src = global_dev_ptr(kv, arr, g, start_page);
                        const size_t dst_off = arr_offset_in_tail(arr, g, tail_pages);
                        CUDA_CHECK(cudaMemcpyAsync(dma_buf_[slot], d_src, sb, cudaMemcpyDeviceToHost, stream));
                        CUDA_CHECK(cudaEventRecord(dma_ev_[slot], stream));
                        pending[slot] = PendingD2H{
                            true, PendingD2H::Kind::Contig,
                            nullptr, 0, 0, 0, 0, sn.tail_global.data() + dst_off, sb
                        };
                        slot ^= 1;
                    }
                }
            }
            drain_slot(0);
            drain_slot(1);
            sn.bytes = snap_bytes;
            if (need_disk_snap) {
                (void)persist_snapshot(sn);
            }
            if (fits_ram) {
                evict_until_fit(snap_bytes);
                if (used_bytes_ + snap_bytes <= max_bytes_) {
                    snap_lru_.push_front(sn.key);
                    sn.lru_it = snap_lru_.begin();
                    used_bytes_ += snap_bytes;
                    snapshots_.emplace(sn.key, std::move(sn));
                }
            }
        }
    } else if (have_ram_snap && need_disk_snap) {
        auto sit = snapshots_.find(skey);
        if (sit != snapshots_.end()) {
            (void)persist_snapshot(sit->second);
        }
    }

    publish_stats();
    auto t1 = std::chrono::high_resolution_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

}
