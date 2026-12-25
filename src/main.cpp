#include "common/cuda_utils.hpp"
#include "engine/model.hpp"
#include "engine/prefix_cache.hpp"
#include "engine/solospec.hpp"
#include "server/chat_template.hpp"
#include "server/http_server.hpp"
#include "tokenizer/tokenizer.hpp"
#include "vision/vision_encoder.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <sys/statvfs.h>
#include <sys/sysinfo.h>
#include <thread>
#include <unistd.h>
#include <utility>

using namespace mge;

namespace {
std::atomic<HttpServer*> g_active_server{nullptr};

void handle_shutdown_signal(int ) {
    if (HttpServer* srv = g_active_server.load(std::memory_order_relaxed)) {
        srv->stop();
    }
}

int detect_physical_cores() {
    namespace fs = std::filesystem;
    std::set<std::pair<int, int>> cores;
    std::error_code ec;
    const fs::path cpu_root("/sys/devices/system/cpu");
    if (fs::is_directory(cpu_root, ec)) {
        for (const auto& ent : fs::directory_iterator(cpu_root, ec)) {
            const std::string name = ent.path().filename().string();
            if (name.size() <= 3 || name.compare(0, 3, "cpu") != 0) continue;
            bool all_digits = true;
            for (size_t i = 3; i < name.size(); ++i) {
                if (!std::isdigit(static_cast<unsigned char>(name[i]))) {
                    all_digits = false;
                    break;
                }
            }
            if (!all_digits) continue;
            std::ifstream pkg_f(ent.path() / "topology/physical_package_id");
            std::ifstream core_f(ent.path() / "topology/core_id");
            int pkg_id = 0;
            int core_id = 0;
            if ((pkg_f >> pkg_id) && (core_f >> core_id)) {
                cores.emplace(pkg_id, core_id);
            }
        }
    }
    if (!cores.empty()) {
        return static_cast<int>(cores.size());
    }
    const unsigned hw = std::thread::hardware_concurrency();
    return std::max(1, static_cast<int>(hw > 0 ? hw / 2 : 6));
}

double detect_auto_ram_cache_gb() {
    struct sysinfo si{};
    if (sysinfo(&si) != 0 || si.mem_unit == 0) {
        return 12.0;
    }
    const double total_gib = (static_cast<double>(si.totalram) * static_cast<double>(si.mem_unit)) /
                             (1024.0 * 1024.0 * 1024.0);
    const double raw = (total_gib - 10.0) * 0.6;
    const double rounded = std::floor(raw * 2.0 + 0.5) / 2.0;
    return std::clamp(rounded, 2.0, 64.0);
}

std::string detect_default_prefix_cache_dir(const std::string& model_root) {
    namespace fs = std::filesystem;
    if (const char* env_dir = std::getenv("MGE_PREFIX_CACHE_DIR"); env_dir && env_dir[0]) {
        const std::string val(env_dir);
        return (val == "none") ? std::string() : val;
    }
    if (const char* xdg = std::getenv("XDG_CACHE_HOME"); xdg && xdg[0]) {
        return std::string(xdg) + "/muse-glimmer/prefix-cache";
    }
    std::error_code ec;
    if (!model_root.empty() && fs::is_directory(model_root, ec) &&
        access(model_root.c_str(), W_OK | X_OK) == 0) {
        return model_root + "/prefix-cache";
    }
    if (const char* home = std::getenv("HOME"); home && home[0]) {
        return std::string(home) + "/.cache/muse-glimmer/prefix-cache";
    }
    return std::string();
}

double detect_auto_disk_cache_gb(const std::string& cache_dir) {
    namespace fs = std::filesystem;
    if (cache_dir.empty()) {
        return 0.0;
    }
    uint64_t existing_bytes = 0;
    std::error_code ec;
    const fs::path root(cache_dir);
    for (const char* sub : {"blocks", "snaps"}) {
        const fs::path sd = root / sub;
        if (!fs::is_directory(sd, ec)) continue;
        for (const auto& ent : fs::directory_iterator(sd, ec)) {
            if (!ent.is_regular_file(ec)) continue;
            const auto sz = ent.file_size(ec);
            if (!ec) existing_bytes += static_cast<uint64_t>(sz);
            ec.clear();
        }
        ec.clear();
    }
    fs::path probe = root;
    while (!fs::exists(probe, ec)) {
        ec.clear();
        const fs::path parent = probe.parent_path();
        if (parent.empty() || parent == probe) break;
        probe = parent;
    }
    struct statvfs st{};
    if (statvfs(probe.c_str(), &st) != 0) {
        return 16.0;
    }
    const double eff_gib = (static_cast<double>(st.f_bavail) * static_cast<double>(st.f_frsize) +
                            static_cast<double>(existing_bytes)) /
                           (1024.0 * 1024.0 * 1024.0);
    if (eff_gib < 12.0) {
        return 0.0;
    }
    return std::clamp(std::floor((eff_gib - 10.0) * 0.4), 1.0, 32.0);
}
}

static void print_usage(const char* prog,
                        const std::string& default_root,
                        int default_vision_threads,
                        int default_image_max_tokens,
                        int default_max_seq,
                        double default_prefix_cache_gb,
                        const std::string& default_prefix_cache_dir,
                        double default_prefix_cache_disk_gb,
                        const ServerConfig& scfg) {
    std::printf(
        "Usage: %s [OPTIONS]\n"
        "\n"
        "Options:\n"
        "  --model DIR                     Base EXL3 model directory (default: $MGE_MODEL_ROOT/exl3-hq-4.00bpw,\n"
        "                                  MGE_MODEL_ROOT=%s)\n"
        "  --solospec DIR                  SoloSpec-MLX adapter directory (default: $MGE_MODEL_ROOT/solospec-mlx)\n"
        "  --mmproj FILE                   Vision projector GGUF (default: $MGE_MODEL_ROOT/mmproj/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf)\n"
        "  --no-vision                     Disable CPU-only vision encoder\n"
        "  --solospec-fp16                 Keep SoloSpec LoRA weights in FP16 instead of FP8 E4M3\n"
        "  --host ADDR                     Bind address (default: %s)\n"
        "  --port PORT                     Listen port (default: %d)\n"
        "  --model-id ID                   Model ID reported by /v1/models (default: %s)\n"
        "  --max-seq N                     Max context length in tokens (default: %d, aligned to %d)\n"
        "  --prefix-cache-gb GB            DDR5 pageable LRU prefix cache cap in GiB (auto from RAM: %.1f)\n"
        "  --prefix-cache-dir DIR|none     Persistent L3 SSD prefix cache directory (auto: %s; \"none\" disables)\n"
        "  --prefix-cache-disk-gb GB       L3 SSD prefix cache cap in GiB (auto from free disk: %.1f)\n"
        "  --vision-threads N              CPU threads for vision encoder (auto physical cores: %d)\n"
        "  --image-max-tokens N            Max vision tokens per image (default: %d)\n"
        "  --current-date YYYY-MM-DD|today|none  Override date injected into chat template (default: none)\n"
        "  --profile V,S,D                 SoloSpec One-Pass batch profile (default: %d,%d,%d)\n"
        "  --no-graph                      Disable CUDA Graphs for SoloSpec decode\n"
        "  -h, --help                      Show this help message and exit\n",
        prog,
        default_root.c_str(),
        scfg.host.c_str(),
        scfg.port,
        scfg.model_id.c_str(),
        default_max_seq,
        kv::kPageSize,
        default_prefix_cache_gb,
        default_prefix_cache_dir.empty() ? "disabled" : default_prefix_cache_dir.c_str(),
        default_prefix_cache_disk_gb,
        default_vision_threads,
        default_image_max_tokens,
        scfg.profile.V, scfg.profile.S, scfg.profile.D);
}

int main(int argc, char** argv) {
    try {
        const std::string model_root = default_model_root();
        std::string model_dir = default_model_dir();
        std::string solospec_dir = default_solospec_dir();
        std::string mmproj_path = default_mmproj_path();
        bool no_vision = false;
        bool mmproj_explicit = false;
        bool solospec_fp16 = false;
        double prefix_cache_gb = detect_auto_ram_cache_gb();
        std::string prefix_cache_dir = detect_default_prefix_cache_dir(model_root);
        bool prefix_cache_dir_explicit = false;
        double prefix_cache_disk_gb = detect_auto_disk_cache_gb(prefix_cache_dir);
        bool prefix_cache_disk_gb_explicit = false;
        int vision_threads = detect_physical_cores();
        int image_max_tokens = 2048;
        int max_seq = kv::kMaxSeqDefault;
        ServerConfig scfg;

        for (int i = 1; i < argc; ++i) {
            std::string arg = argv[i];
            if (arg == "-h" || arg == "--help") {
                print_usage(argv[0], model_root, vision_threads, image_max_tokens, max_seq,
                            prefix_cache_gb, prefix_cache_dir, prefix_cache_disk_gb, scfg);
                return 0;
            }
            auto need = [&](const char* name) -> std::string {
                if (i + 1 >= argc) throw std::runtime_error(std::string("Missing value for ") + name);
                return argv[++i];
            };
            if (arg == "--model") model_dir = need("--model");
            else if (arg == "--solospec") solospec_dir = need("--solospec");
            else if (arg == "--mmproj") {
                mmproj_path = need("--mmproj");
                mmproj_explicit = true;
            }
            else if (arg == "--no-vision") no_vision = true;
            else if (arg == "--solospec-fp16") solospec_fp16 = true;
            else if (arg == "--host") scfg.host = need("--host");
            else if (arg == "--port") scfg.port = std::stoi(need("--port"));
            else if (arg == "--model-id") scfg.model_id = need("--model-id");
            else if (arg == "--max-seq") max_seq = std::stoi(need("--max-seq"));
            else if (arg == "--prefix-cache-gb") prefix_cache_gb = std::stod(need("--prefix-cache-gb"));
            else if (arg == "--prefix-cache-dir") {
                std::string d = need("--prefix-cache-dir");
                if (d == "none" || d.empty()) prefix_cache_dir.clear();
                else prefix_cache_dir = d;
                prefix_cache_dir_explicit = true;
            }
            else if (arg == "--prefix-cache-disk-gb") {
                prefix_cache_disk_gb = std::stod(need("--prefix-cache-disk-gb"));
                prefix_cache_disk_gb_explicit = true;
            }
            else if (arg == "--vision-threads") vision_threads = std::stoi(need("--vision-threads"));
            else if (arg == "--image-max-tokens") image_max_tokens = std::stoi(need("--image-max-tokens"));
            else if (arg == "--current-date") {
                std::string d = need("--current-date");
                if (d == "none" || d.empty()) scfg.current_date.clear();
                else if (d == "today") scfg.current_date = today_iso_date();
                else scfg.current_date = d;
            }
            else if (arg == "--no-graph") scfg.use_graph = false;
            else if (arg == "--profile") {
                std::string ps = need("--profile");
                if (std::sscanf(ps.c_str(), "%d,%d,%d", &scfg.profile.V, &scfg.profile.S, &scfg.profile.D) != 3) {
                    throw std::runtime_error("Invalid --profile format, expected V,S,D");
                }
                scfg.profile.validate();
            } else {
                std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
                return 1;
            }
        }

        if (prefix_cache_dir_explicit && !prefix_cache_disk_gb_explicit) {
            prefix_cache_disk_gb = detect_auto_disk_cache_gb(prefix_cache_dir);
        }

        if (scfg.port <= 0 || scfg.port > 65535) {
            throw std::runtime_error("Invalid --port (expected 1..65535)");
        }
        if (!std::isfinite(prefix_cache_gb) || prefix_cache_gb < 0.0) {
            throw std::runtime_error("Invalid --prefix-cache-gb (must be >= 0)");
        }
        if (!std::isfinite(prefix_cache_disk_gb) || prefix_cache_disk_gb < 0.0) {
            throw std::runtime_error("Invalid --prefix-cache-disk-gb (must be >= 0)");
        }
        if (max_seq < 256 || max_seq > 1048576) {
            throw std::runtime_error("Invalid --max-seq (expected 256..1048576)");
        }
        if (vision_threads <= 0) {
            throw std::runtime_error("Invalid --vision-threads (must be >= 1)");
        }
        if (image_max_tokens <= 0) {
            throw std::runtime_error("Invalid --image-max-tokens (must be >= 1)");
        }

        std::printf("[Init] Auto defaults: max_seq=%d, vision_threads=%d, image_max_tokens=%d, current_date=%s\n",
                    max_seq, vision_threads, image_max_tokens,
                    scfg.current_date.empty() ? "none" : scfg.current_date.c_str());

        const size_t cache_bytes = static_cast<size_t>(prefix_cache_gb * 1024.0 * 1024.0 * 1024.0);
        const size_t disk_bytes = static_cast<size_t>(prefix_cache_disk_gb * 1024.0 * 1024.0 * 1024.0);
        const uint64_t model_fp = (!prefix_cache_dir.empty() && disk_bytes > 0)
            ? compute_model_fingerprint(model_dir, MuseGlimmerConfig::load(model_dir + "/config.json"))
            : 0;
        PrefixCache prefix_cache(cache_bytes, prefix_cache_dir, disk_bytes, model_fp);
        std::printf("[Init] DDR5 PrefixCache cap: %.2f GiB (pageable LRU, 64 MiB pinned DMA ring)\n", prefix_cache_gb);
        if (!prefix_cache_dir.empty() && disk_bytes > 0) {
            auto ps = prefix_cache.stats();
            std::printf("[Init] SSD L3 PrefixCache: enabled %s (cap %.2f GiB, loaded %zu blocks + %zu snapshots = %.2f MiB, fp=%016llx)\n",
                        prefix_cache_dir.c_str(), prefix_cache_disk_gb,
                        ps.disk_num_blocks, ps.disk_num_snapshots,
                        static_cast<double>(ps.disk_used_bytes) / (1024.0 * 1024.0),
                        static_cast<unsigned long long>(model_fp));
        } else {
            std::printf("[Init] SSD L3 PrefixCache: disabled\n");
        }

        std::printf("[Init] Loading tokenizer from %s/tokenizer.json ...\n", model_dir.c_str());
        std::fflush(stdout);
        Tokenizer tokenizer(model_dir + "/tokenizer.json");
        std::printf("[Init] Tokenizer loaded (vocab=%d, bos=%d, eos=%d)\n",
                    tokenizer.vocab_size(), tokenizer.bos_id(), tokenizer.eos_id());

        std::unique_ptr<VisionEncoder> vision;
        if (!no_vision) {
            std::error_code ec;
            if (!mmproj_explicit && !std::filesystem::is_regular_file(mmproj_path, ec)) {
                std::printf("[Init] Vision mmproj not found at %s; starting text-only (pass --mmproj FILE to enable)\n",
                            mmproj_path.c_str());
            } else {
                std::printf("[Init] Loading CPU-only VisionEncoder from %s ...\n", mmproj_path.c_str());
                std::fflush(stdout);
                vision = std::make_unique<VisionEncoder>(mmproj_path, vision_threads, image_max_tokens);
            }
        }

        MuseGlimmerEngine engine(model_dir, max_seq);
        engine.load_solospec(solospec_dir, solospec_fp16);
        engine.print_vram_summary("server ready");

        HttpServer server(engine, prefix_cache, tokenizer, vision.get(), scfg);
        g_active_server.store(&server, std::memory_order_relaxed);
        std::signal(SIGINT, handle_shutdown_signal);
        std::signal(SIGTERM, handle_shutdown_signal);
        server.run();
        g_active_server.store(nullptr, std::memory_order_relaxed);
        prefix_cache.flush_to_disk();
        return 0;
    } catch (const std::exception& e) {
        g_active_server.store(nullptr, std::memory_order_relaxed);
        std::fprintf(stderr, "Fatal error: %s\n", e.what());
        return 1;
    }
}
