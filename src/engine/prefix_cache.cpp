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

constexpr uint64_t kDiskMagic = 0x4B56433245474D02ull;
constexpr uint32_t kDiskVersion = 2;
constexpr uint32_t kDiskKindBlock = 1;
constexpr uint32_t kDiskKindSnap = 2;

constexpr uint64_t kLruManifestMagic = 0x4C52553245474D02ull;
constexpr uint32_t kLruManifestVersion = 2;

struct DiskFileHeader {
    uint64_t magic = 0;
    uint32_t version = 0;
    uint32_t kind = 0;
    uint64_t fingerprint = 0;
    uint64_t hash_lo = 0;
    uint64_t hash_hi = 0;
    int32_t n_snap = 0;
    int32_t tail_toks = 0;
    int32_t df_min_pos = 0;
    uint32_t df_kv_bytes = 0;
    uint64_t payload_bytes = 0;
};
static_assert(sizeof(DiskFileHeader) == 64, "Unexpected DiskFileHeader size");

struct LruManifestHeader {
    uint64_t magic = 0;
    uint32_t version = 0;
    uint32_t count = 0;
    uint64_t fingerprint = 0;
};
static_assert(sizeof(LruManifestHeader) == 24, "Unexpected LruManifestHeader size");

struct LruManifestEntry {
    uint64_t last_used = 0;
    uint64_t hash_lo = 0;
    uint64_t hash_hi = 0;
    int32_t n_snap = 0;
    uint32_t is_snap = 0;
};
static_assert(sizeof(LruManifestEntry) == 32, "Unexpected LruManifestEntry size");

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

std::string manifest_file_path(const std::string& disk_dir) {
    return disk_dir + "/lru.idx";
}

int64_t mtime_ns(const struct stat& st) {
    return static_cast<int64_t>(st.st_mtim.tv_sec) * 1000000000LL + static_cast<int64_t>(st.st_mtim.tv_nsec);
}

constexpr size_t kQPosBytes = kv::HybridKvCache::kQWords * sizeof(uint32_t);
constexpr size_t kSPosBytes = kv::HybridKvCache::kScales * sizeof(half);

inline size_t arr_pos_bytes(int arr) {
    return (arr < 2) ? kQPosBytes : kSPosBytes;
}

inline size_t arr_block_slice_bytes(int arr) {
    return arr_pos_bytes(arr) * PrefixCache::kBlockTokens;
}

inline size_t arr_offset_in_span(int arr, int g, int n_toks) {
    const size_t q_all = static_cast<size_t>(kFullLayers) * static_cast<size_t>(n_toks) * kQPosBytes;
    const size_t s_all = static_cast<size_t>(kFullLayers) * static_cast<size_t>(n_toks) * kSPosBytes;
    const size_t sb = static_cast<size_t>(n_toks) * arr_pos_bytes(arr);
    if (arr == 0) return static_cast<size_t>(g) * sb;
    if (arr == 1) return q_all + static_cast<size_t>(g) * sb;
    if (arr == 2) return 2 * q_all + static_cast<size_t>(g) * sb;
    return 2 * q_all + s_all + static_cast<size_t>(g) * sb;
}

inline uint8_t* global_slice_ptr(
    const kv::HybridKvCache& kv,
    int arr,
    int g,
    int start_pos,
    bool& is_device
) {
    const bool in_vram = (start_pos < kv.dev_ctx);
    is_device = in_vram;
    void* base = in_vram ? kv.d_full : kv.h_full;
    const size_t cap = static_cast<size_t>(in_vram ? kv.dev_ctx : (kv.max_seq - kv.dev_ctx));
    const size_t local_pos = static_cast<size_t>(in_vram ? start_pos : (start_pos - kv.dev_ctx));
    const size_t q_total = static_cast<size_t>(kFullLayers) * cap * kQPosBytes;
    const size_t s_total = static_cast<size_t>(kFullLayers) * cap * kSPosBytes;
    uint8_t* p = static_cast<uint8_t*>(base);
    if (arr == 0) return p + (static_cast<size_t>(g) * cap + local_pos) * kQPosBytes;
    if (arr == 1) return p + q_total + (static_cast<size_t>(g) * cap + local_pos) * kQPosBytes;
    if (arr == 2) return p + 2 * q_total + (static_cast<size_t>(g) * cap + local_pos) * kSPosBytes;
    return p + 2 * q_total + s_total + (static_cast<size_t>(g) * cap + local_pos) * kSPosBytes;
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
    mix128(h, kLayers);
    mix128(h, kSwaLayers);
    mix128(h, kFullLayers);
    mix128(h, kv::kSwaRing);
    mix128(h, kHeadDim);
    mix128(h, kKvHeads);
    mix128(h, kv::HybridKvCache::kFullBytesPerPos);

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
    return static_cast<size_t>(kBlockTokens) * kv::HybridKvCache::kFullBytesPerPos;
}

size_t PrefixCache::swa_snapshot_bytes(int tail_toks, size_t df_kv_bytes) {
    const size_t tail_b = static_cast<size_t>(tail_toks) * kv::HybridKvCache::kFullBytesPerPos;
    return kv::HybridKvCache::swa_pool_bytes() + tail_b + df_kv_bytes;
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
    flush_manifest_under_disk_lock();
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

struct PrefixCache::DiskPersistTask::Impl {
    bool persist_blocks = false;
    bool persist_snap = false;
    bool has_snap = false;
    SnapKey skey{};
    int tail_toks = 0;
    int32_t df_min_pos = 0;
    size_t df_kv_bytes = 0;
    size_t snap_bytes = 0;
    std::shared_ptr<const SwaSnapPayload> snap_payload;
    std::vector<Hash128> bhashes;
    struct PendingBlock {
        Hash128 hash{};
        std::shared_ptr<const RawBuffer> data;
        size_t bytes = 0;
    };
    std::vector<PendingBlock> blocks_to_write;
};

PrefixCache::DiskPersistTask::DiskPersistTask() = default;
PrefixCache::DiskPersistTask::~DiskPersistTask() = default;
PrefixCache::DiskPersistTask::DiskPersistTask(DiskPersistTask&&) noexcept = default;
PrefixCache::DiskPersistTask& PrefixCache::DiskPersistTask::operator=(DiskPersistTask&&) noexcept = default;

bool PrefixCache::DiskPersistTask::empty() const {
    return !impl || (!impl->persist_blocks && !impl->persist_snap);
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
        int tail_toks = 0;
        int32_t df_min_pos = 0;
        size_t df_kv_bytes = 0;
        int64_t mtime = 0;
    };
    std::vector<ScannedBlock> found_blocks;
    std::vector<ScannedSnap> found_snaps;
    const size_t expected_blk_bytes = global_block_bytes();
    const size_t df_snap_sz = DFlash2Drafter::kv_snapshot_bytes();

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
                if (hdr.n_snap <= 0 || hdr.tail_toks < 0 || hdr.tail_toks >= kBlockTokens) continue;
                if (hdr.df_kv_bytes != 0 && hdr.df_kv_bytes != df_snap_sz) continue;
                if (hdr.payload_bytes != swa_snapshot_bytes(hdr.tail_toks, hdr.df_kv_bytes)) continue;
                found_snaps.push_back(ScannedSnap{
                    SnapKey{hdr.n_snap, Hash128{hdr.hash_lo, hdr.hash_hi}},
                    path_str, static_cast<size_t>(hdr.payload_bytes), hdr.tail_toks,
                    hdr.df_min_pos, hdr.df_kv_bytes, mtime_ns(st)
                });
            }
        }
    };

    scan_dir(blocks_dir, kDiskKindBlock, ".blk");
    scan_dir(snaps_dir, kDiskKindSnap, ".snp");
    {
        std::error_code ec;
        for (const auto& ent : fs::directory_iterator(disk_dir_, ec)) {
            if (!ent.is_regular_file(ec)) continue;
            const std::string fname = ent.path().filename().string();
            if (fname.starts_with("lru.idx.tmp.")) {
                unlink(ent.path().c_str());
            }
        }
    }

    std::unordered_map<Hash128, uint64_t, Hash128Hasher> manifest_blk_ts;
    std::unordered_map<SnapKey, uint64_t, SnapKeyHasher> manifest_snap_ts;
    bool loaded_manifest = false;
    {
        const std::string mpath = manifest_file_path(disk_dir_);
        struct stat mst{};
        if (stat(mpath.c_str(), &mst) == 0 && static_cast<size_t>(mst.st_size) >= sizeof(LruManifestHeader)) {
            int fd = open(mpath.c_str(), O_RDONLY);
            if (fd >= 0) {
                LruManifestHeader mhdr{};
                if (read_all_fd(fd, &mhdr, sizeof(mhdr)) &&
                    mhdr.magic == kLruManifestMagic &&
                    mhdr.version == kLruManifestVersion &&
                    (model_fingerprint_ == 0 || mhdr.fingerprint == model_fingerprint_) &&
                    static_cast<size_t>(mst.st_size) ==
                        sizeof(LruManifestHeader) + static_cast<size_t>(mhdr.count) * sizeof(LruManifestEntry)) {
                    std::vector<LruManifestEntry> entries(mhdr.count);
                    const bool ok = (mhdr.count == 0) ||
                        read_all_fd(fd, entries.data(), entries.size() * sizeof(LruManifestEntry));
                    if (ok) {
                        loaded_manifest = true;
                        manifest_blk_ts.reserve(entries.size());
                        manifest_snap_ts.reserve(entries.size());
                        for (const auto& e : entries) {
                            if (e.is_snap) {
                                manifest_snap_ts[SnapKey{e.n_snap, Hash128{e.hash_lo, e.hash_hi}}] = e.last_used;
                            } else {
                                manifest_blk_ts[Hash128{e.hash_lo, e.hash_hi}] = e.last_used;
                            }
                        }
                    }
                }
                close(fd);
            }
        }
    }

    struct CombinedItem {
        bool in_manifest = false;
        uint64_t manifest_ts = 0;
        int64_t mtime = 0;
        bool is_snap = false;
        size_t idx = 0;
    };
    std::vector<CombinedItem> all_items;
    all_items.reserve(found_blocks.size() + found_snaps.size());
    bool any_missing_from_manifest = false;
    for (size_t i = 0; i < found_blocks.size(); ++i) {
        auto mit = manifest_blk_ts.find(found_blocks[i].hash);
        const bool in_m = (mit != manifest_blk_ts.end());
        if (!in_m) any_missing_from_manifest = true;
        all_items.push_back(CombinedItem{in_m, in_m ? mit->second : 0, found_blocks[i].mtime, false, i});
    }
    for (size_t i = 0; i < found_snaps.size(); ++i) {
        auto mit = manifest_snap_ts.find(found_snaps[i].key);
        const bool in_m = (mit != manifest_snap_ts.end());
        if (!in_m) any_missing_from_manifest = true;
        all_items.push_back(CombinedItem{in_m, in_m ? mit->second : 0, found_snaps[i].mtime, true, i});
    }
    std::sort(all_items.begin(), all_items.end(),
              [](const CombinedItem& a, const CombinedItem& b) {
                  if (a.in_manifest != b.in_manifest) return a.in_manifest;
                  if (a.in_manifest) {
                      if (a.manifest_ts != b.manifest_ts) return a.manifest_ts < b.manifest_ts;
                      return a.is_snap && !b.is_snap;
                  }
                  if (a.mtime != b.mtime) return a.mtime < b.mtime;
                  return a.is_snap && !b.is_snap;
              });

    for (const auto& item : all_items) {
        const uint64_t ts = ++disk_lru_clock_;
        if (!item.is_snap) {
            const auto& b = found_blocks[item.idx];
            if (disk_blocks_.count(b.hash)) continue;
            disk_block_lru_.push_front(b.hash);
            disk_blocks_.emplace(b.hash, DiskBlockEntry{b.path, b.bytes, ts, disk_block_lru_.begin()});
            disk_used_bytes_ += b.bytes;
        } else {
            const auto& s = found_snaps[item.idx];
            if (disk_snapshots_.count(s.key)) continue;
            disk_snap_lru_.push_front(s.key);
            disk_snapshots_.emplace(
                s.key,
                DiskSnapEntry{s.path, s.bytes, s.tail_toks, s.df_min_pos, s.df_kv_bytes, ts, disk_snap_lru_.begin()});
            disk_used_bytes_ += s.bytes;
        }
    }

    evict_disk_until_fit(0);
    if (!loaded_manifest || any_missing_from_manifest ||
        manifest_blk_ts.size() != disk_blocks_.size() ||
        manifest_snap_ts.size() != disk_snapshots_.size()) {
        disk_manifest_dirty_ = true;
    }
    publish_stats();
    flush_manifest_under_disk_lock();
}

std::string PrefixCache::make_tmp_path(const std::string& final_path) {
    const uint64_t seq = tmp_seq_.fetch_add(1, std::memory_order_relaxed);
    return final_path + ".tmp." + std::to_string(getpid()) + "." + std::to_string(seq);
}

void PrefixCache::write_manifest_unlocked(const std::vector<uint8_t>& manifest_bytes) {
    if (!disk_enabled() || manifest_bytes.empty()) return;
    const std::string final_path = manifest_file_path(disk_dir_);
    const std::string tmp_path = make_tmp_path(final_path);
    int fd = open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) return;
    const bool ok = write_all_fd(fd, manifest_bytes.data(), manifest_bytes.size());
    const bool closed_ok = (close(fd) == 0);
    if (!ok || !closed_ok) {
        unlink(tmp_path.c_str());
        return;
    }
    if (rename(tmp_path.c_str(), final_path.c_str()) != 0) {
        unlink(tmp_path.c_str());
    }
}

std::vector<uint8_t> PrefixCache::take_dirty_manifest_locked() {
    std::vector<uint8_t> buf;
    if (!disk_manifest_dirty_) return buf;
    std::vector<LruManifestEntry> entries;
    entries.reserve(disk_blocks_.size() + disk_snapshots_.size());
    for (const auto& [h, ent] : disk_blocks_) {
        entries.push_back(LruManifestEntry{ent.last_used, h.lo, h.hi, 0, 0});
    }
    for (const auto& [k, ent] : disk_snapshots_) {
        entries.push_back(LruManifestEntry{ent.last_used, k.hash.lo, k.hash.hi, k.n_snap, 1});
    }
    std::sort(entries.begin(), entries.end(), [](const LruManifestEntry& a, const LruManifestEntry& b) {
        if (a.last_used != b.last_used) return a.last_used < b.last_used;
        return a.is_snap > b.is_snap;
    });
    LruManifestHeader hdr{};
    hdr.magic = kLruManifestMagic;
    hdr.version = kLruManifestVersion;
    hdr.count = static_cast<uint32_t>(entries.size());
    hdr.fingerprint = model_fingerprint_;
    buf.resize(sizeof(hdr) + entries.size() * sizeof(LruManifestEntry));
    std::memcpy(buf.data(), &hdr, sizeof(hdr));
    if (!entries.empty()) {
        std::memcpy(buf.data() + sizeof(hdr), entries.data(), entries.size() * sizeof(LruManifestEntry));
    }
    disk_manifest_dirty_ = false;
    return buf;
}

void PrefixCache::flush_manifest_locked() {
    while (true) {
        std::vector<uint8_t> buf;
        {
            std::lock_guard<std::mutex> lk(mu_);
            buf = take_dirty_manifest_locked();
        }
        if (buf.empty()) break;
        write_manifest_unlocked(buf);
    }
}

void PrefixCache::flush_manifest_under_disk_lock() {
    if (!disk_enabled()) return;
    std::lock_guard<std::mutex> dlk(disk_io_mu_);
    flush_manifest_locked();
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

void PrefixCache::evict_disk_until_fit(size_t extra_bytes, std::vector<std::string>* paths_to_unlink) {
    if (!disk_enabled() || extra_bytes > disk_max_bytes_) return;
    while (disk_used_bytes_ + extra_bytes > disk_max_bytes_) {
        const bool has_snap = !disk_snap_lru_.empty();
        const bool has_blk = !disk_block_lru_.empty();
        if (!has_snap && !has_blk) break;
        bool evict_snap = false;
        if (has_snap && has_blk) {
            const auto sit = disk_snapshots_.find(disk_snap_lru_.back());
            const auto bit = disk_blocks_.find(disk_block_lru_.back());
            const uint64_t s_ts = (sit != disk_snapshots_.end()) ? sit->second.last_used : 0;
            const uint64_t b_ts = (bit != disk_blocks_.end()) ? bit->second.last_used : 0;
            evict_snap = (s_ts <= b_ts);
        } else {
            evict_snap = has_snap;
        }
        if (evict_snap) {
            SnapKey k = disk_snap_lru_.back();
            disk_snap_lru_.pop_back();
            auto it = disk_snapshots_.find(k);
            if (it != disk_snapshots_.end()) {
                if (paths_to_unlink) paths_to_unlink->push_back(it->second.path);
                else unlink(it->second.path.c_str());
                disk_used_bytes_ = (disk_used_bytes_ >= it->second.bytes) ? (disk_used_bytes_ - it->second.bytes) : 0;
                disk_snapshots_.erase(it);
                ++evictions_;
                disk_manifest_dirty_ = true;
            }
        } else {
            Hash128 h = disk_block_lru_.back();
            disk_block_lru_.pop_back();
            auto it = disk_blocks_.find(h);
            if (it != disk_blocks_.end()) {
                if (paths_to_unlink) paths_to_unlink->push_back(it->second.path);
                else unlink(it->second.path.c_str());
                disk_used_bytes_ = (disk_used_bytes_ >= it->second.bytes) ? (disk_used_bytes_ - it->second.bytes) : 0;
                disk_blocks_.erase(it);
                ++evictions_;
                disk_manifest_dirty_ = true;
            }
        }
    }
}

bool PrefixCache::write_block_file(const Hash128& hash, const RawBuffer& data, std::string& out_final_path) {
    out_final_path = block_file_path(disk_dir_, hash);
    const std::string tmp_path = make_tmp_path(out_final_path);
    int fd = open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) return false;

    DiskFileHeader hdr{};
    hdr.magic = kDiskMagic;
    hdr.version = kDiskVersion;
    hdr.kind = kDiskKindBlock;
    hdr.fingerprint = model_fingerprint_;
    hdr.hash_lo = hash.lo;
    hdr.hash_hi = hash.hi;
    hdr.payload_bytes = static_cast<uint64_t>(data.size());

    const bool ok = write_all_fd(fd, &hdr, sizeof(hdr)) &&
                    write_all_fd(fd, data.data(), data.size());
    const bool closed_ok = (close(fd) == 0);
    if (!ok || !closed_ok) {
        unlink(tmp_path.c_str());
        return false;
    }
    if (rename(tmp_path.c_str(), out_final_path.c_str()) != 0) {
        unlink(tmp_path.c_str());
        return false;
    }
    return true;
}

bool PrefixCache::write_snapshot_file(
    const SnapKey& key,
    int tail_toks,
    int32_t df_min_pos,
    const SwaSnapPayload& payload,
    std::string& out_final_path
) {
    out_final_path = snap_file_path(disk_dir_, key.n_snap, key.hash);
    const std::string tmp_path = make_tmp_path(out_final_path);
    int fd = open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) return false;

    DiskFileHeader hdr{};
    hdr.magic = kDiskMagic;
    hdr.version = kDiskVersion;
    hdr.kind = kDiskKindSnap;
    hdr.fingerprint = model_fingerprint_;
    hdr.hash_lo = key.hash.lo;
    hdr.hash_hi = key.hash.hi;
    hdr.n_snap = key.n_snap;
    hdr.tail_toks = tail_toks;
    hdr.df_min_pos = df_min_pos;
    hdr.df_kv_bytes = static_cast<uint32_t>(payload.df_kv.size());
    hdr.payload_bytes = static_cast<uint64_t>(
        payload.swa_ring.size() + payload.tail_global.size() + payload.df_kv.size());

    bool ok = write_all_fd(fd, &hdr, sizeof(hdr)) &&
              write_all_fd(fd, payload.swa_ring.data(), payload.swa_ring.size());
    if (ok && !payload.tail_global.empty()) {
        ok = write_all_fd(fd, payload.tail_global.data(), payload.tail_global.size());
    }
    if (ok && !payload.df_kv.empty()) {
        ok = write_all_fd(fd, payload.df_kv.data(), payload.df_kv.size());
    }
    const bool closed_ok = (close(fd) == 0);
    if (!ok || !closed_ok) {
        unlink(tmp_path.c_str());
        return false;
    }
    if (rename(tmp_path.c_str(), out_final_path.c_str()) != 0) {
        unlink(tmp_path.c_str());
        return false;
    }
    return true;
}

bool PrefixCache::load_snapshot_from_disk(const SnapKey& key, SwaSnapshot& out) {
    auto it = disk_snapshots_.find(key);
    if (it == disk_snapshots_.end()) return false;
    const std::string path = it->second.path;
    const size_t expected_bytes = it->second.bytes;
    const int expected_tail_toks = it->second.tail_toks;
    const int32_t expected_df_min_pos = it->second.df_min_pos;
    const size_t expected_df_bytes = it->second.df_kv_bytes;
    const size_t swa_total = kv::HybridKvCache::swa_pool_bytes();
    const size_t tail_bytes = static_cast<size_t>(expected_tail_toks) * kv::HybridKvCache::kFullBytesPerPos;

    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        disk_snap_lru_.erase(it->second.lru_it);
        disk_used_bytes_ = (disk_used_bytes_ >= expected_bytes) ? (disk_used_bytes_ - expected_bytes) : 0;
        disk_snapshots_.erase(it);
        disk_manifest_dirty_ = true;
        return false;
    }

    auto pay = std::make_shared<SwaSnapPayload>();
    pay->swa_ring.allocate(swa_total);
    pay->tail_global.allocate(tail_bytes);
    pay->df_kv.allocate(expected_df_bytes);
    DiskFileHeader hdr{};
    bool ok = read_all_fd(fd, &hdr, sizeof(hdr)) &&
              hdr.magic == kDiskMagic && hdr.version == kDiskVersion &&
              hdr.kind == kDiskKindSnap &&
              (model_fingerprint_ == 0 || hdr.fingerprint == model_fingerprint_) &&
              hdr.hash_lo == key.hash.lo && hdr.hash_hi == key.hash.hi &&
              hdr.n_snap == key.n_snap && hdr.tail_toks == expected_tail_toks &&
              hdr.df_min_pos == expected_df_min_pos && hdr.df_kv_bytes == expected_df_bytes &&
              hdr.payload_bytes == expected_bytes &&
              read_all_fd(fd, pay->swa_ring.data(), swa_total);
    if (ok && tail_bytes > 0) {
        ok = read_all_fd(fd, pay->tail_global.data(), tail_bytes);
    }
    if (ok && expected_df_bytes > 0) {
        ok = read_all_fd(fd, pay->df_kv.data(), expected_df_bytes);
    }
    close(fd);

    if (!ok) {
        unlink(path.c_str());
        disk_snap_lru_.erase(it->second.lru_it);
        disk_used_bytes_ = (disk_used_bytes_ >= expected_bytes) ? (disk_used_bytes_ - expected_bytes) : 0;
        disk_snapshots_.erase(it);
        disk_manifest_dirty_ = true;
        return false;
    }

    out.key = key;
    out.tail_toks = expected_tail_toks;
    out.df_min_pos = expected_df_min_pos;
    out.df_kv_bytes = expected_df_bytes;
    out.bytes = expected_bytes;
    out.payload = std::move(pay);

    it->second.last_used = ++disk_lru_clock_;
    disk_snap_lru_.splice(disk_snap_lru_.begin(), disk_snap_lru_, it->second.lru_it);
    disk_manifest_dirty_ = true;
    return true;
}

void PrefixCache::flush_to_disk() {
    if (!disk_enabled()) return;
    struct RamItem {
        uint64_t ts = 0;
        bool is_snap = false;
        Hash128 bhash{};
        std::shared_ptr<const RawBuffer> bdata;
        size_t bytes = 0;
        SnapKey skey{};
        int tail_toks = 0;
        int32_t df_min_pos = 0;
        size_t df_kv_bytes = 0;
        std::shared_ptr<const SwaSnapPayload> spay;
    };
    std::lock_guard<std::mutex> dlk(disk_io_mu_);
    std::vector<RamItem> items;
    {
        std::lock_guard<std::mutex> lk(mu_);
        items.reserve(blocks_.size() + snapshots_.size());
        for (const auto& [h, blk] : blocks_) {
            items.push_back(RamItem{blk.last_used, false, h, blk.data, blk.bytes, {}, 0, 0, 0, nullptr});
        }
        for (const auto& [k, sn] : snapshots_) {
            items.push_back(RamItem{sn.last_used, true, {}, nullptr, sn.bytes, k, sn.tail_toks,
                                    sn.df_min_pos, sn.df_kv_bytes, sn.payload});
        }
    }
    std::sort(items.begin(), items.end(), [](const RamItem& a, const RamItem& b) {
        if (a.ts != b.ts) return a.ts < b.ts;
        return a.is_snap && !b.is_snap;
    });

    for (const auto& item : items) {
        if (item.bytes == 0 || item.bytes > disk_max_bytes_) continue;
        if (!item.is_snap) {
            bool already = false;
            {
                std::lock_guard<std::mutex> lk(mu_);
                auto dit = disk_blocks_.find(item.bhash);
                if (dit != disk_blocks_.end()) {
                    dit->second.last_used = ++disk_lru_clock_;
                    disk_block_lru_.splice(disk_block_lru_.begin(), disk_block_lru_, dit->second.lru_it);
                    disk_manifest_dirty_ = true;
                    already = true;
                }
            }
            if (already || !item.bdata) continue;
            std::string final_path;
            if (!write_block_file(item.bhash, *item.bdata, final_path)) continue;
            std::vector<std::string> to_unlink;
            {
                std::lock_guard<std::mutex> lk(mu_);
                auto dit = disk_blocks_.find(item.bhash);
                if (dit != disk_blocks_.end()) {
                    dit->second.last_used = ++disk_lru_clock_;
                    disk_block_lru_.splice(disk_block_lru_.begin(), disk_block_lru_, dit->second.lru_it);
                    disk_manifest_dirty_ = true;
                } else {
                    evict_disk_until_fit(item.bytes, &to_unlink);
                    if (disk_used_bytes_ + item.bytes <= disk_max_bytes_) {
                        const uint64_t ts = ++disk_lru_clock_;
                        disk_block_lru_.push_front(item.bhash);
                        disk_blocks_.emplace(item.bhash, DiskBlockEntry{final_path, item.bytes, ts, disk_block_lru_.begin()});
                        disk_used_bytes_ += item.bytes;
                        ++disk_writes_;
                        disk_manifest_dirty_ = true;
                    } else {
                        to_unlink.push_back(final_path);
                    }
                }
            }
            for (const auto& p : to_unlink) unlink(p.c_str());
        } else {
            bool already = false;
            {
                std::lock_guard<std::mutex> lk(mu_);
                auto dsit = disk_snapshots_.find(item.skey);
                if (dsit != disk_snapshots_.end()) {
                    dsit->second.last_used = ++disk_lru_clock_;
                    disk_snap_lru_.splice(disk_snap_lru_.begin(), disk_snap_lru_, dsit->second.lru_it);
                    disk_manifest_dirty_ = true;
                    already = true;
                }
            }
            if (already || !item.spay) continue;
            std::string final_path;
            if (!write_snapshot_file(item.skey, item.tail_toks, item.df_min_pos, *item.spay, final_path)) continue;
            std::vector<std::string> to_unlink;
            {
                std::lock_guard<std::mutex> lk(mu_);
                auto dsit = disk_snapshots_.find(item.skey);
                if (dsit != disk_snapshots_.end()) {
                    dsit->second.last_used = ++disk_lru_clock_;
                    disk_snap_lru_.splice(disk_snap_lru_.begin(), disk_snap_lru_, dsit->second.lru_it);
                    disk_manifest_dirty_ = true;
                } else {
                    evict_disk_until_fit(item.bytes, &to_unlink);
                    if (disk_used_bytes_ + item.bytes <= disk_max_bytes_) {
                        const uint64_t ts = ++disk_lru_clock_;
                        disk_snap_lru_.push_front(item.skey);
                        disk_snapshots_.emplace(
                            item.skey,
                            DiskSnapEntry{final_path, item.bytes, item.tail_toks, item.df_min_pos,
                                          item.df_kv_bytes, ts, disk_snap_lru_.begin()});
                        disk_used_bytes_ += item.bytes;
                        ++disk_writes_;
                        disk_manifest_dirty_ = true;
                    } else {
                        to_unlink.push_back(final_path);
                    }
                }
            }
            for (const auto& p : to_unlink) unlink(p.c_str());
        }
    }

    {
        std::lock_guard<std::mutex> lk(mu_);
        publish_stats();
    }
    flush_manifest_locked();
}

void PrefixCache::clear() {
    std::lock_guard<std::mutex> dlk(disk_io_mu_);
    std::lock_guard<std::mutex> lk(mu_);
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
        unlink(manifest_file_path(disk_dir_).c_str());
        disk_blocks_.clear();
        disk_block_lru_.clear();
        disk_snapshots_.clear();
        disk_snap_lru_.clear();
        disk_used_bytes_ = 0;
        disk_manifest_dirty_ = false;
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

void PrefixCache::evict_until_fit(
    size_t extra_bytes,
    uint64_t protect_after_ts,
    std::vector<GlobalBlock>* evicted_protected
) {
    if (extra_bytes > max_bytes_) return;
    while (used_bytes_ + extra_bytes > max_bytes_) {
        const bool has_snap = !snap_lru_.empty();
        const bool has_blk = !block_lru_.empty();
        if (!has_snap && !has_blk) break;
        bool evict_snap = false;
        if (has_snap && has_blk) {
            const auto sit = snapshots_.find(snap_lru_.back());
            const auto bit = blocks_.find(block_lru_.back());
            const uint64_t s_ts = (sit != snapshots_.end()) ? sit->second.last_used : 0;
            const uint64_t b_ts = (bit != blocks_.end()) ? bit->second.last_used : 0;
            evict_snap = (s_ts <= b_ts);
        } else {
            evict_snap = has_snap;
        }
        if (evict_snap) {
            SnapKey k = snap_lru_.back();
            snap_lru_.pop_back();
            auto it = snapshots_.find(k);
            if (it != snapshots_.end()) {
                used_bytes_ -= it->second.bytes;
                snapshots_.erase(it);
                ++evictions_;
            }
        } else {
            Hash128 h = block_lru_.back();
            block_lru_.pop_back();
            auto it = blocks_.find(h);
            if (it != blocks_.end()) {
                used_bytes_ -= it->second.bytes;
                if (evicted_protected && protect_after_ts > 0 && it->second.last_used > protect_after_ts) {
                    evicted_protected->push_back(std::move(it->second));
                }
                blocks_.erase(it);
                ++evictions_;
            }
        }
    }
    publish_stats();
}

PrefixCache::PrefixMatch PrefixCache::find_best_prefix(
    const std::vector<int32_t>& tokens,
    const std::vector<ImageSpan>& image_spans
) const {
    PrefixMatch out;
    if (tokens.size() < 2) return out;
    const int max_restore = static_cast<int>(tokens.size()) - 1;

    std::vector<int> snap_lens;
    snap_lens.reserve(snapshots_.size() + disk_snapshots_.size());
    for (const auto& [sk, sn] : snapshots_) {
        (void)sn;
        if (sk.n_snap > 0 && sk.n_snap <= max_restore) snap_lens.push_back(sk.n_snap);
    }
    for (const auto& [sk, sn] : disk_snapshots_) {
        (void)sn;
        if (sk.n_snap > 0 && sk.n_snap <= max_restore) snap_lens.push_back(sk.n_snap);
    }
    if (snap_lens.empty()) return out;

    std::sort(snap_lens.begin(), snap_lens.end());
    snap_lens.erase(std::unique(snap_lens.begin(), snap_lens.end()), snap_lens.end());
    std::vector<Hash128> snap_hashes(snap_lens.size());

    out.bhashes.reserve(max_restore / kBlockTokens);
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
            if (len % kBlockTokens == 0) out.bhashes.push_back(h);
            if (next_snap < snap_lens.size() && len == snap_lens[next_snap]) {
                snap_hashes[next_snap] = h;
                ++next_snap;
            }
        }
    }

    int b_hit = 0;
    while (b_hit < static_cast<int>(out.bhashes.size()) &&
           (blocks_.count(out.bhashes[b_hit]) != 0 || disk_blocks_.count(out.bhashes[b_hit]) != 0)) {
        ++b_hit;
    }

    auto try_snap_key = [&](const SnapKey& sk, bool in_ram) {
        if (sk.n_snap <= 0 || sk.n_snap > max_restore) return;
        if (sk.n_snap / kBlockTokens > b_hit) return;
        if (out.found && sk.n_snap < out.best_key.n_snap) return;
        if (out.found && sk.n_snap == out.best_key.n_snap && (out.snap_in_ram || !in_ram)) return;
        auto lit = std::lower_bound(snap_lens.begin(), snap_lens.end(), sk.n_snap);
        if (lit != snap_lens.end() && *lit == sk.n_snap) {
            const size_t idx = static_cast<size_t>(lit - snap_lens.begin());
            if (snap_hashes[idx] == sk.hash) {
                out.found = true;
                out.snap_in_ram = in_ram;
                out.best_key = sk;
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
    return out;
}

int PrefixCache::peek_best_prefix_len(
    const std::vector<int32_t>& tokens,
    const std::vector<ImageSpan>& image_spans
) const {
    std::lock_guard<std::mutex> lk(mu_);
    PrefixMatch m = find_best_prefix(tokens, image_spans);
    return m.found ? m.best_key.n_snap : 0;
}

PrefixRestoreResult PrefixCache::restore_best_prefix(
    MuseGlimmerEngine& engine,
    const std::vector<int32_t>& tokens,
    const std::vector<ImageSpan>& image_spans
) {
    PrefixRestoreResult res;
    bool flush_manifest_after = false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        PrefixMatch match = find_best_prefix(tokens, image_spans);
        if (!match.found) {
            ++misses_;
            publish_stats();
            return res;
        }

        const bool snap_in_ram = match.snap_in_ram;
        const SnapKey best_key = match.best_key;
        const std::vector<Hash128>& bhashes = match.bhashes;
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
            if (blocks_.count(bhashes[b]) == 0) missing_disk_b.push_back(b);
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
                    auto buf = std::make_shared<RawBuffer>();
                    buf->allocate(expected_bytes);
                    const bool ok = read_all_fd(fd, &hdr, sizeof(hdr)) &&
                                    hdr.magic == kDiskMagic && hdr.version == kDiskVersion &&
                                    hdr.kind == kDiskKindBlock &&
                                    (model_fingerprint_ == 0 || hdr.fingerprint == model_fingerprint_) &&
                                    hdr.hash_lo == h.lo && hdr.hash_hi == h.hi &&
                                    hdr.payload_bytes == expected_bytes &&
                                    read_all_fd(fd, buf->data(), expected_bytes);
                    close(fd);
                    if (ok) {
                        temp_blocks[i].hash = h;
                        temp_blocks[i].bytes = expected_bytes;
                        temp_blocks[i].data = std::move(buf);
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
                } else {
                    all_ok = false;
                    if (dit != disk_blocks_.end()) {
                        unlink(dit->second.path.c_str());
                        disk_used_bytes_ = (disk_used_bytes_ >= dit->second.bytes) ? (disk_used_bytes_ - dit->second.bytes) : 0;
                        disk_block_lru_.erase(dit->second.lru_it);
                        disk_blocks_.erase(dit);
                        disk_manifest_dirty_ = true;
                    }
                }
            }
            if (!all_ok) {
                ++misses_;
                publish_stats();
                flush_manifest_after = true;
                goto restore_done_unlock;
            }
        }

        {
            SwaSnapshot temp_snap;
            const SwaSnapshot* best_snap = nullptr;
            if (snap_in_ram) {
                auto sit = snapshots_.find(best_key);
                best_snap = &sit->second;
            } else {
                if (!load_snapshot_from_disk(best_key, temp_snap)) {
                    ++misses_;
                    publish_stats();
                    flush_manifest_after = disk_manifest_dirty_;
                    goto restore_done_unlock;
                }
                best_snap = &temp_snap;
                used_disk = true;
            }

            res.used_swa_snapshot = true;
            res.from_disk = used_disk;

            ensure_dma_buffers();
            cudaStream_t stream = engine.stream();
            const kv::HybridKvCache& kv = engine.kv_cache();
            const int dev_blocks = kv.dev_ctx / kBlockTokens;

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
                        it->second.last_used = ++ram_lru_clock_;
                        block_lru_.splice(block_lru_.begin(), block_lru_, it->second.lru_it);
                    }
                }

                const int vram_blocks = std::min(restore_blocks, dev_blocks);
                if (vram_blocks > 0) {
                    for (int arr = 0; arr < 4; ++arr) {
                        const size_t sb = arr_block_slice_bytes(arr);
                        const int max_b_per_chunk = std::max(1, static_cast<int>(kDmaBufBytes / sb));
                        for (int b0 = 0; b0 < vram_blocks; b0 += max_b_per_chunk) {
                            const int b_cnt = std::min(max_b_per_chunk, vram_blocks - b0);
                            const size_t xfer_b = static_cast<size_t>(b_cnt) * sb;
                            for (int g = 0; g < kFullLayers; ++g) {
                                wait_slot(slot);
                                const size_t src_off = arr_offset_in_span(arr, g, kBlockTokens);
                                uint8_t* dst_stage = dma_buf_[slot];
                                if (b_cnt >= 8 && sb >= 65536) {
                                    copy_pool_->run([&](int w) {
                                        const int bi0 = (b_cnt * w) / 4;
                                        const int bi1 = (b_cnt * (w + 1)) / 4;
                                        for (int bi = bi0; bi < bi1; ++bi) {
                                            std::memcpy(dst_stage + static_cast<size_t>(bi) * sb,
                                                        bptrs[b0 + bi]->data->data() + src_off, sb);
                                        }
                                    });
                                } else {
                                    for (int bi = 0; bi < b_cnt; ++bi) {
                                        std::memcpy(dst_stage + static_cast<size_t>(bi) * sb,
                                                    bptrs[b0 + bi]->data->data() + src_off, sb);
                                    }
                                }
                                bool is_dev = true;
                                uint8_t* d_dst = global_slice_ptr(kv, arr, g, b0 * kBlockTokens, is_dev);
                                CUDA_CHECK(cudaMemcpyAsync(d_dst, dst_stage, xfer_b, cudaMemcpyHostToDevice, stream));
                                CUDA_CHECK(cudaEventRecord(dma_ev_[slot], stream));
                                slot_busy[slot] = true;
                                slot ^= 1;
                            }
                        }
                    }
                }

                if (restore_blocks > dev_blocks) {
                    const int host_b_cnt = restore_blocks - dev_blocks;
                    copy_pool_->run([&](int w) {
                        for (int bi = w; bi < host_b_cnt; bi += 4) {
                            const int b = dev_blocks + bi;
                            const uint8_t* src = bptrs[b]->data->data();
                            for (int arr = 0; arr < 4; ++arr) {
                                const size_t sb = arr_block_slice_bytes(arr);
                                for (int g = 0; g < kFullLayers; ++g) {
                                    bool is_dev = false;
                                    uint8_t* dst = global_slice_ptr(kv, arr, g, b * kBlockTokens, is_dev);
                                    std::memcpy(dst, src + arr_offset_in_span(arr, g, kBlockTokens), sb);
                                }
                            }
                        }
                    });
                }
            }

            const size_t swa_one = kv::HybridKvCache::swa_half_elems() * sizeof(half);
            const uint8_t* swa_src = best_snap->payload->swa_ring.data();
            for (int side = 0; side < 2; ++side) {
                uint8_t* d_dst = reinterpret_cast<uint8_t*>(side == 0 ? kv.d_swa_k : kv.d_swa_v);
                const uint8_t* src_side = swa_src + static_cast<size_t>(side) * swa_one;
                for (size_t off = 0; off < swa_one; off += kDmaBufBytes) {
                    const size_t chunk = std::min(kDmaBufBytes, swa_one - off);
                    wait_slot(slot);
                    std::memcpy(dma_buf_[slot], src_side + off, chunk);
                    CUDA_CHECK(cudaMemcpyAsync(d_dst + off, dma_buf_[slot], chunk, cudaMemcpyHostToDevice, stream));
                    CUDA_CHECK(cudaEventRecord(dma_ev_[slot], stream));
                    slot_busy[slot] = true;
                    slot ^= 1;
                }
            }

            if (best_snap->tail_toks > 0) {
                const int tt = best_snap->tail_toks;
                const int start_pos = restore_blocks * kBlockTokens;
                bool is_dev = false;
                (void)global_slice_ptr(kv, 0, 0, start_pos, is_dev);
                if (is_dev) {
                    wait_slot(slot);
                    size_t stage_off = 0;
                    for (int arr = 0; arr < 4; ++arr) {
                        const size_t sb = static_cast<size_t>(tt) * arr_pos_bytes(arr);
                        for (int g = 0; g < kFullLayers; ++g) {
                            const size_t src_off = arr_offset_in_span(arr, g, tt);
                            std::memcpy(dma_buf_[slot] + stage_off, best_snap->payload->tail_global.data() + src_off, sb);
                            bool dflag = true;
                            uint8_t* d_dst = global_slice_ptr(kv, arr, g, start_pos, dflag);
                            CUDA_CHECK(cudaMemcpyAsync(d_dst, dma_buf_[slot] + stage_off, sb, cudaMemcpyHostToDevice, stream));
                            stage_off += sb;
                        }
                    }
                    CUDA_CHECK(cudaEventRecord(dma_ev_[slot], stream));
                    slot_busy[slot] = true;
                    slot ^= 1;
                } else {
                    for (int arr = 0; arr < 4; ++arr) {
                        const size_t sb = static_cast<size_t>(tt) * arr_pos_bytes(arr);
                        for (int g = 0; g < kFullLayers; ++g) {
                            bool dflag = false;
                            uint8_t* dst = global_slice_ptr(kv, arr, g, start_pos, dflag);
                            std::memcpy(dst, best_snap->payload->tail_global.data() + arr_offset_in_span(arr, g, tt), sb);
                        }
                    }
                }
            }

            if (!best_snap->payload->df_kv.empty() &&
                best_snap->payload->df_kv.size() == DFlash2Drafter::kv_snapshot_bytes()) {
                wait_slot(slot);
                std::memcpy(dma_buf_[slot], best_snap->payload->df_kv.data(), best_snap->payload->df_kv.size());
                engine.import_df_kv(dma_buf_[slot], best_snap->df_min_pos, stream);
                CUDA_CHECK(cudaEventRecord(dma_ev_[slot], stream));
                slot_busy[slot] = true;
                slot ^= 1;
            } else {
                engine.set_df_min_pos(restore_len);
            }

            engine.set_committed_len(restore_len);
            CUDA_CHECK(cudaStreamSynchronize(stream));

            if (snap_in_ram) {
                auto sit = snapshots_.find(best_key);
                if (sit != snapshots_.end()) {
                    sit->second.last_used = ++ram_lru_clock_;
                    snap_lru_.splice(snap_lru_.begin(), snap_lru_, sit->second.lru_it);
                }
            }
            for (int b = restore_blocks - 1; b >= 0; --b) {
                if (block_temp_idx[b] < 0) continue;
                auto& blk = temp_blocks[block_temp_idx[b]];
                if (blocks_.count(blk.hash) || blk.bytes > max_bytes_) continue;
                evict_until_fit(blk.bytes);
                if (used_bytes_ + blk.bytes <= max_bytes_) {
                    block_lru_.push_front(blk.hash);
                    blk.lru_it = block_lru_.begin();
                    blk.last_used = ++ram_lru_clock_;
                    used_bytes_ += blk.bytes;
                    blocks_.emplace(blk.hash, std::move(blk));
                }
            }
            if (!snap_in_ram && !snapshots_.count(temp_snap.key) && temp_snap.bytes <= max_bytes_) {
                evict_until_fit(temp_snap.bytes);
                if (used_bytes_ + temp_snap.bytes <= max_bytes_) {
                    snap_lru_.push_front(temp_snap.key);
                    temp_snap.lru_it = snap_lru_.begin();
                    temp_snap.last_used = ++ram_lru_clock_;
                    used_bytes_ += temp_snap.bytes;
                    snapshots_.emplace(temp_snap.key, std::move(temp_snap));
                }
            }

            {
                auto sit = snapshots_.find(best_key);
                if (sit != snapshots_.end()) {
                    sit->second.last_used = ++ram_lru_clock_;
                    snap_lru_.splice(snap_lru_.begin(), snap_lru_, sit->second.lru_it);
                }
                for (int b = restore_blocks - 1; b >= 0; --b) {
                    auto bit = blocks_.find(bhashes[b]);
                    if (bit != blocks_.end()) {
                        bit->second.last_used = ++ram_lru_clock_;
                        block_lru_.splice(block_lru_.begin(), block_lru_, bit->second.lru_it);
                    }
                }
            }
            if (disk_enabled()) {
                auto dsit = disk_snapshots_.find(best_key);
                if (dsit != disk_snapshots_.end()) {
                    dsit->second.last_used = ++disk_lru_clock_;
                    disk_snap_lru_.splice(disk_snap_lru_.begin(), disk_snap_lru_, dsit->second.lru_it);
                    disk_manifest_dirty_ = true;
                }
                for (int b = restore_blocks - 1; b >= 0; --b) {
                    auto dit = disk_blocks_.find(bhashes[b]);
                    if (dit != disk_blocks_.end()) {
                        dit->second.last_used = ++disk_lru_clock_;
                        disk_block_lru_.splice(disk_block_lru_.begin(), disk_block_lru_, dit->second.lru_it);
                        disk_manifest_dirty_ = true;
                    }
                }
                if (used_disk) flush_manifest_after = true;
            }

            auto t1 = std::chrono::high_resolution_clock::now();
            res.restored_len = restore_len;
            res.restored_blocks = restore_blocks;
            res.restore_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            ++hits_;
            if (used_disk) ++disk_hits_;
            publish_stats();
        }
    restore_done_unlock:;
    }

    if (flush_manifest_after && disk_enabled()) {
        std::unique_lock<std::mutex> dlk(disk_io_mu_, std::try_to_lock);
        if (dlk.owns_lock()) flush_manifest_locked();
    }
    return res;
}

double PrefixCache::stage_save_state(
    MuseGlimmerEngine& engine,
    const std::vector<int32_t>& tokens,
    const std::vector<ImageSpan>& image_spans,
    bool save_swa_snapshot,
    bool persist_swa_to_disk,
    bool persist_blocks_to_disk,
    DiskPersistTask* out_task
) {
    if (out_task) out_task->impl.reset();
    const int n_snap = engine.committed_len();
    if (n_snap <= 0 || n_snap > static_cast<int>(tokens.size())) return 0.0;

    auto t0 = std::chrono::high_resolution_clock::now();
    std::lock_guard<std::mutex> lk(mu_);
    const uint64_t ram_ts_start = ram_lru_clock_;

    Hash128 snap_hash{};
    auto bhashes = compute_prefix_hashes(tokens, image_spans, n_snap, &snap_hash);
    const int full_blocks = n_snap / kBlockTokens;
    const size_t blk_bytes = global_block_bytes();
    const bool can_ram_blk = (blk_bytes <= max_bytes_);

    std::vector<int> missing;
    missing.reserve(full_blocks);
    for (int b = 0; b < full_blocks; ++b) {
        if (blocks_.find(bhashes[b]) != blocks_.end()) continue;
        if (can_ram_blk) {
            missing.push_back(b);
        } else if (persist_blocks_to_disk && disk_enabled() && !disk_blocks_.count(bhashes[b])) {
            missing.push_back(b);
        }
    }
    for (int b = full_blocks - 1; b >= 0; --b) {
        auto it = blocks_.find(bhashes[b]);
        if (it == blocks_.end()) continue;
        it->second.last_used = ++ram_lru_clock_;
        block_lru_.splice(block_lru_.begin(), block_lru_, it->second.lru_it);
    }

    const SnapKey skey{n_snap, snap_hash};
    const bool have_ram_snap = (snapshots_.find(skey) != snapshots_.end());
    const bool need_snap = save_swa_snapshot && !have_ram_snap;
    const bool need_disk_snap = persist_swa_to_disk && disk_enabled() &&
                                (disk_snapshots_.find(skey) == disk_snapshots_.end());

    std::vector<GlobalBlock> unstored_blks;
    std::unique_ptr<SwaSnapshot> unstored_snap;

    if (!missing.empty() || need_snap) {
        ensure_dma_buffers();
        cudaStream_t stream = engine.stream();
        const kv::HybridKvCache& kv = engine.kv_cache();
        const int dev_blocks = kv.dev_ctx / kBlockTokens;

        struct PendingD2H {
            bool active = false;
            enum class Kind { Blocks, Contig } kind = Kind::Contig;
            std::vector<std::shared_ptr<RawBuffer>>* bufs = nullptr;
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
                    std::memcpy((*p.bufs)[p.r0 + ri]->data() + p.dst_off,
                                dma_buf_[s] + static_cast<size_t>(ri) * p.sb, p.sb);
                }
            } else {
                std::memcpy(p.dst_ptr, dma_buf_[s], p.nbytes);
            }
            pending[s].active = false;
        };

        if (!missing.empty()) {
            std::vector<std::pair<int, int>> runs;
            size_t mi = 0;
            while (mi < missing.size()) {
                int run_start = missing[mi];
                const bool start_vram = (run_start < dev_blocks);
                size_t mi_end = mi + 1;
                while (mi_end < missing.size() &&
                       missing[mi_end] == missing[mi_end - 1] + 1 &&
                       (missing[mi_end] < dev_blocks) == start_vram) {
                    ++mi_end;
                }
                runs.emplace_back(run_start, static_cast<int>(mi_end - mi));
                mi = mi_end;
            }
            bool synced_for_host = false;
            for (int ri = static_cast<int>(runs.size()) - 1; ri >= 0; --ri) {
                const int run_start = runs[ri].first;
                const int run_cnt = runs[ri].second;
                const bool in_vram = (run_start < dev_blocks);
                std::vector<std::shared_ptr<RawBuffer>> new_bufs(run_cnt);
                for (int r = 0; r < run_cnt; ++r) {
                    new_bufs[r] = std::make_shared<RawBuffer>();
                    new_bufs[r]->allocate(blk_bytes);
                }
                if (in_vram) {
                    for (int arr = 0; arr < 4; ++arr) {
                        const size_t sb = arr_block_slice_bytes(arr);
                        const int max_b_chunk = std::max(1, static_cast<int>(kDmaBufBytes / sb));
                        for (int r0 = 0; r0 < run_cnt; r0 += max_b_chunk) {
                            const int r_cnt = std::min(max_b_chunk, run_cnt - r0);
                            const size_t xfer_b = static_cast<size_t>(r_cnt) * sb;
                            for (int g = 0; g < kFullLayers; ++g) {
                                drain_slot(slot);
                                bool is_dev = true;
                                const uint8_t* d_src = global_slice_ptr(kv, arr, g, (run_start + r0) * kBlockTokens, is_dev);
                                CUDA_CHECK(cudaMemcpyAsync(dma_buf_[slot], d_src, xfer_b, cudaMemcpyDeviceToHost, stream));
                                CUDA_CHECK(cudaEventRecord(dma_ev_[slot], stream));
                                pending[slot] = PendingD2H{
                                    true, PendingD2H::Kind::Blocks,
                                    &new_bufs, r0, r_cnt, sb, arr_offset_in_span(arr, g, kBlockTokens), nullptr, 0
                                };
                                slot ^= 1;
                            }
                        }
                    }
                    drain_slot(0);
                    drain_slot(1);
                } else {
                    if (!synced_for_host) {
                        CUDA_CHECK(cudaStreamSynchronize(stream));
                        synced_for_host = true;
                    }
                    for (int r = 0; r < run_cnt; ++r) {
                        const int b = run_start + r;
                        uint8_t* dst = new_bufs[r]->data();
                        for (int arr = 0; arr < 4; ++arr) {
                            const size_t sb = arr_block_slice_bytes(arr);
                            for (int g = 0; g < kFullLayers; ++g) {
                                bool is_dev = false;
                                const uint8_t* src = global_slice_ptr(kv, arr, g, b * kBlockTokens, is_dev);
                                std::memcpy(dst + arr_offset_in_span(arr, g, kBlockTokens), src, sb);
                            }
                        }
                    }
                }
                for (int r = run_cnt - 1; r >= 0; --r) {
                    GlobalBlock gb;
                    gb.hash = bhashes[run_start + r];
                    gb.data = std::move(new_bufs[r]);
                    gb.bytes = blk_bytes;
                    if (blocks_.count(gb.hash)) continue;
                    evict_until_fit(gb.bytes, ram_ts_start, (persist_blocks_to_disk && disk_enabled()) ? &unstored_blks : nullptr);
                    if (used_bytes_ + gb.bytes <= max_bytes_) {
                        block_lru_.push_front(gb.hash);
                        gb.lru_it = block_lru_.begin();
                        gb.last_used = ++ram_lru_clock_;
                        used_bytes_ += gb.bytes;
                        blocks_.emplace(gb.hash, std::move(gb));
                    } else if (persist_blocks_to_disk && disk_enabled()) {
                        unstored_blks.push_back(std::move(gb));
                    }
                }
            }
        }

        if (need_snap) {
            const int tail_toks = n_snap % kBlockTokens;
            const size_t df_kv_b = DFlash2Drafter::kv_snapshot_bytes();
            const size_t snap_bytes = swa_snapshot_bytes(tail_toks, df_kv_b);
            const bool fits_ram = (snap_bytes <= max_bytes_);
            if (fits_ram || need_disk_snap) {
                auto pay = std::make_shared<SwaSnapPayload>();
                const size_t swa_one = kv::HybridKvCache::swa_half_elems() * sizeof(half);
                pay->swa_ring.allocate(2 * swa_one);
                for (int side = 0; side < 2; ++side) {
                    const uint8_t* d_src = reinterpret_cast<const uint8_t*>(side == 0 ? kv.d_swa_k : kv.d_swa_v);
                    uint8_t* dst_side = pay->swa_ring.data() + static_cast<size_t>(side) * swa_one;
                    for (size_t off = 0; off < swa_one; off += kDmaBufBytes) {
                        const size_t chunk = std::min(kDmaBufBytes, swa_one - off);
                        drain_slot(slot);
                        CUDA_CHECK(cudaMemcpyAsync(dma_buf_[slot], d_src + off, chunk, cudaMemcpyDeviceToHost, stream));
                        CUDA_CHECK(cudaEventRecord(dma_ev_[slot], stream));
                        pending[slot] = PendingD2H{
                            true, PendingD2H::Kind::Contig,
                            nullptr, 0, 0, 0, 0, dst_side + off, chunk
                        };
                        slot ^= 1;
                    }
                }

                if (tail_toks > 0) {
                    const size_t tail_bytes = static_cast<size_t>(tail_toks) * kv::HybridKvCache::kFullBytesPerPos;
                    pay->tail_global.allocate(tail_bytes);
                    const int start_pos = full_blocks * kBlockTokens;
                    bool is_dev = false;
                    (void)global_slice_ptr(kv, 0, 0, start_pos, is_dev);
                    if (is_dev) {
                        for (int arr = 0; arr < 4; ++arr) {
                            const size_t sb = static_cast<size_t>(tail_toks) * arr_pos_bytes(arr);
                            for (int g = 0; g < kFullLayers; ++g) {
                                drain_slot(slot);
                                bool dflag = true;
                                const uint8_t* d_src = global_slice_ptr(kv, arr, g, start_pos, dflag);
                                const size_t dst_off = arr_offset_in_span(arr, g, tail_toks);
                                CUDA_CHECK(cudaMemcpyAsync(dma_buf_[slot], d_src, sb, cudaMemcpyDeviceToHost, stream));
                                CUDA_CHECK(cudaEventRecord(dma_ev_[slot], stream));
                                pending[slot] = PendingD2H{
                                    true, PendingD2H::Kind::Contig,
                                    nullptr, 0, 0, 0, 0, pay->tail_global.data() + dst_off, sb
                                };
                                slot ^= 1;
                            }
                        }
                    } else {
                        CUDA_CHECK(cudaStreamSynchronize(stream));
                        for (int arr = 0; arr < 4; ++arr) {
                            const size_t sb = static_cast<size_t>(tail_toks) * arr_pos_bytes(arr);
                            for (int g = 0; g < kFullLayers; ++g) {
                                bool dflag = false;
                                const uint8_t* src = global_slice_ptr(kv, arr, g, start_pos, dflag);
                                std::memcpy(pay->tail_global.data() + arr_offset_in_span(arr, g, tail_toks), src, sb);
                            }
                        }
                    }
                }

                if (df_kv_b > 0) {
                    pay->df_kv.allocate(df_kv_b);
                    drain_slot(slot);
                    engine.export_df_kv(dma_buf_[slot], stream);
                    CUDA_CHECK(cudaEventRecord(dma_ev_[slot], stream));
                    pending[slot] = PendingD2H{
                        true, PendingD2H::Kind::Contig,
                        nullptr, 0, 0, 0, 0, pay->df_kv.data(), df_kv_b
                    };
                    slot ^= 1;
                }
                drain_slot(0);
                drain_slot(1);

                SwaSnapshot sn;
                sn.key = skey;
                sn.tail_toks = tail_toks;
                sn.df_min_pos = engine.df_min_pos();
                sn.df_kv_bytes = df_kv_b;
                sn.payload = std::move(pay);
                sn.bytes = snap_bytes;
                if (fits_ram) {
                    evict_until_fit(snap_bytes, ram_ts_start, (persist_blocks_to_disk && disk_enabled()) ? &unstored_blks : nullptr);
                    if (used_bytes_ + snap_bytes <= max_bytes_) {
                        snap_lru_.push_front(sn.key);
                        sn.lru_it = snap_lru_.begin();
                        sn.last_used = ++ram_lru_clock_;
                        used_bytes_ += snap_bytes;
                        snapshots_.emplace(sn.key, std::move(sn));
                    } else if (need_disk_snap) {
                        unstored_snap = std::make_unique<SwaSnapshot>(std::move(sn));
                    }
                } else if (need_disk_snap) {
                    unstored_snap = std::make_unique<SwaSnapshot>(std::move(sn));
                }
            }
        }
    }

    {
        auto sit = snapshots_.find(skey);
        if (sit != snapshots_.end()) {
            sit->second.last_used = ++ram_lru_clock_;
            snap_lru_.splice(snap_lru_.begin(), snap_lru_, sit->second.lru_it);
        }
        for (int b = full_blocks - 1; b >= 0; --b) {
            auto bit = blocks_.find(bhashes[b]);
            if (bit != blocks_.end()) {
                bit->second.last_used = ++ram_lru_clock_;
                block_lru_.splice(block_lru_.begin(), block_lru_, bit->second.lru_it);
            }
        }
    }

    if (out_task && disk_enabled() && (persist_swa_to_disk || persist_blocks_to_disk)) {
        auto impl = std::make_unique<DiskPersistTask::Impl>();
        impl->persist_blocks = persist_blocks_to_disk;
        impl->persist_snap = persist_swa_to_disk;
        impl->skey = skey;
        impl->bhashes = bhashes;

        if (persist_blocks_to_disk) {
            std::unordered_map<Hash128, const GlobalBlock*, Hash128Hasher> unstored_map;
            unstored_map.reserve(unstored_blks.size());
            for (const auto& ub : unstored_blks) unstored_map[ub.hash] = &ub;
            for (int b = full_blocks - 1; b >= 0; --b) {
                const Hash128& h = bhashes[b];
                if (disk_blocks_.count(h)) continue;
                auto bit = blocks_.find(h);
                if (bit != blocks_.end() && bit->second.data) {
                    impl->blocks_to_write.push_back(DiskPersistTask::Impl::PendingBlock{h, bit->second.data, bit->second.bytes});
                } else {
                    auto uit = unstored_map.find(h);
                    if (uit != unstored_map.end() && uit->second->data) {
                        impl->blocks_to_write.push_back(
                            DiskPersistTask::Impl::PendingBlock{h, uit->second->data, uit->second->bytes});
                    }
                }
            }
        }

        if (persist_swa_to_disk) {
            impl->has_snap = true;
            if (!disk_snapshots_.count(skey)) {
                if (unstored_snap && unstored_snap->payload) {
                    impl->tail_toks = unstored_snap->tail_toks;
                    impl->df_min_pos = unstored_snap->df_min_pos;
                    impl->df_kv_bytes = unstored_snap->df_kv_bytes;
                    impl->snap_bytes = unstored_snap->bytes;
                    impl->snap_payload = unstored_snap->payload;
                } else {
                    auto sit = snapshots_.find(skey);
                    if (sit != snapshots_.end() && sit->second.payload) {
                        impl->tail_toks = sit->second.tail_toks;
                        impl->df_min_pos = sit->second.df_min_pos;
                        impl->df_kv_bytes = sit->second.df_kv_bytes;
                        impl->snap_bytes = sit->second.bytes;
                        impl->snap_payload = sit->second.payload;
                    }
                }
            }
        }
        out_task->impl = std::move(impl);
    }

    publish_stats();
    auto t1 = std::chrono::high_resolution_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

void PrefixCache::persist_staged(DiskPersistTask&& task) {
    if (!disk_enabled() || task.empty()) return;
    auto impl = std::move(task.impl);

    std::lock_guard<std::mutex> dlk(disk_io_mu_);
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (int b = static_cast<int>(impl->bhashes.size()) - 1; b >= 0; --b) {
            auto dit = disk_blocks_.find(impl->bhashes[b]);
            if (dit != disk_blocks_.end()) {
                dit->second.last_used = ++disk_lru_clock_;
                disk_block_lru_.splice(disk_block_lru_.begin(), disk_block_lru_, dit->second.lru_it);
                disk_manifest_dirty_ = true;
            }
        }
    }

    if (impl->persist_snap && impl->has_snap && impl->snap_payload &&
        impl->snap_bytes > 0 && impl->snap_bytes <= disk_max_bytes_) {
        bool already = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            already = (disk_snapshots_.count(impl->skey) != 0);
        }
        if (!already) {
            std::string final_path;
            if (write_snapshot_file(impl->skey, impl->tail_toks, impl->df_min_pos, *impl->snap_payload, final_path)) {
                std::vector<std::string> to_unlink;
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    if (!disk_snapshots_.count(impl->skey)) {
                        evict_disk_until_fit(impl->snap_bytes, &to_unlink);
                        if (disk_used_bytes_ + impl->snap_bytes <= disk_max_bytes_) {
                            const uint64_t ts = ++disk_lru_clock_;
                            disk_snap_lru_.push_front(impl->skey);
                            disk_snapshots_.emplace(
                                impl->skey,
                                DiskSnapEntry{final_path, impl->snap_bytes, impl->tail_toks, impl->df_min_pos,
                                              impl->df_kv_bytes, ts, disk_snap_lru_.begin()});
                            disk_used_bytes_ += impl->snap_bytes;
                            ++disk_writes_;
                            disk_manifest_dirty_ = true;
                        } else {
                            to_unlink.push_back(final_path);
                        }
                    }
                }
                for (const auto& p : to_unlink) unlink(p.c_str());
            }
        }
    }

    if (impl->persist_blocks) {
        for (const auto& pb : impl->blocks_to_write) {
            if (!pb.data || pb.bytes == 0 || pb.bytes > disk_max_bytes_) continue;
            bool already = false;
            {
                std::lock_guard<std::mutex> lk(mu_);
                already = (disk_blocks_.count(pb.hash) != 0);
            }
            if (already) continue;

            std::string final_path;
            if (!write_block_file(pb.hash, *pb.data, final_path)) continue;

            std::vector<std::string> to_unlink;
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (!disk_blocks_.count(pb.hash)) {
                    evict_disk_until_fit(pb.bytes, &to_unlink);
                    if (disk_used_bytes_ + pb.bytes <= disk_max_bytes_) {
                        const uint64_t ts = ++disk_lru_clock_;
                        disk_block_lru_.push_front(pb.hash);
                        disk_blocks_.emplace(pb.hash, DiskBlockEntry{final_path, pb.bytes, ts, disk_block_lru_.begin()});
                        disk_used_bytes_ += pb.bytes;
                        ++disk_writes_;
                        disk_manifest_dirty_ = true;
                    } else {
                        to_unlink.push_back(final_path);
                    }
                }
            }
            for (const auto& p : to_unlink) unlink(p.c_str());
        }
    }

    {
        std::lock_guard<std::mutex> lk(mu_);
        auto dsit = disk_snapshots_.find(impl->skey);
        if (dsit != disk_snapshots_.end()) {
            dsit->second.last_used = ++disk_lru_clock_;
            disk_snap_lru_.splice(disk_snap_lru_.begin(), disk_snap_lru_, dsit->second.lru_it);
            disk_manifest_dirty_ = true;
        }
        for (int b = static_cast<int>(impl->bhashes.size()) - 1; b >= 0; --b) {
            auto dit = disk_blocks_.find(impl->bhashes[b]);
            if (dit != disk_blocks_.end()) {
                dit->second.last_used = ++disk_lru_clock_;
                disk_block_lru_.splice(disk_block_lru_.begin(), disk_block_lru_, dit->second.lru_it);
                disk_manifest_dirty_ = true;
            }
        }
        publish_stats();
    }

    flush_manifest_locked();
}

double PrefixCache::save_state(
    MuseGlimmerEngine& engine,
    const std::vector<int32_t>& tokens,
    const std::vector<ImageSpan>& image_spans,
    bool save_swa_snapshot,
    bool persist_swa_to_disk,
    bool persist_blocks_to_disk
) {
    auto t0 = std::chrono::high_resolution_clock::now();
    DiskPersistTask task;
    (void)stage_save_state(
        engine, tokens, image_spans, save_swa_snapshot,
        persist_swa_to_disk, persist_blocks_to_disk, &task);
    if (!task.empty()) {
        persist_staged(std::move(task));
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

}
