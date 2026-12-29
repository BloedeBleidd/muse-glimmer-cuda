#include "common/cuda_utils.hpp"
#include "engine/model.hpp"
#include "engine/prefix_cache.hpp"
#include "engine/speculative.hpp"
#include "server/chat_template.hpp"
#include "server/http_server.hpp"
#include "tokenizer/tokenizer.hpp"
#include "vision/vision_encoder.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <sys/statvfs.h>
#include <sys/sysinfo.h>
#include <unistd.h>

using namespace mge;

namespace {

std::atomic<HttpServer*> g_active_server{nullptr};

void handle_shutdown_signal(int) {
    if (HttpServer* srv = g_active_server.load(std::memory_order_relaxed)) {
        srv->stop();
    }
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

void print_usage(
    const char* prog,
    const std::string& default_root,
    int default_image_max_tokens,
    int default_max_seq,
    double default_prefix_cache_gb,
    const std::string& default_prefix_cache_dir,
    double default_prefix_cache_disk_gb,
    const ServerConfig& scfg
) {
    std::printf(
        "Usage: %s [OPTIONS]\n"
        "\n"
        "Options:\n"
        "  --model DIR                     Base EXL3 model directory (default: $MGE_MODEL_ROOT/exl3-hq-4.00bpw,\n"
        "                                  MGE_MODEL_ROOT=%s)\n"
        "  --dflash2 DIR                   DFlash-2 EXL3 drafter directory (default: $MGE_MODEL_ROOT/dflash2-exl3-2.8bpw)\n"
        "  --vision-exl3 FILE              Zero-VRAM 6-bpw EXL3 vision shard (default: $MGE_MODEL_ROOT/vision-exl3/model-vision-exl3.safetensors)\n"
        "  --no-vision                     Disable GPU vision encoder\n"
        "  --df-lm-rescore N               Exact EXL3 128-col blocks rescored per draft slot (default: 24, range: 1..32)\n"
        "  --df-beta F                     Selector score temperature beta (default: 4.0)\n"
        "  --df-q-beta F                   Stochastic tree proposal sharpness (default: 9.0)\n"
        "  --kv-dev-ctx N                  Override VRAM-resident global KV tokens (default: auto)\n"
        "  --host ADDR                     Bind address (default: %s)\n"
        "  --port PORT                     Listen port (default: %d)\n"
        "  --model-id ID                   Model ID reported by /v1/models (default: %s)\n"
        "  --max-seq N                     Max context length in tokens (default: %d, aligned to 16)\n"
        "  --prefix-cache-gb GB            DDR5 pageable LRU prefix cache cap in GiB (auto from RAM: %.1f)\n"
        "  --prefix-cache-dir DIR|none     Persistent L3 SSD prefix cache directory (auto: %s; \"none\" disables)\n"
        "  --prefix-cache-disk-gb GB       L3 SSD prefix cache cap in GiB (auto from free disk: %.1f)\n"
        "  --image-max-tokens N            Max vision tokens per image (default: %d, max: 4096)\n"
        "  --current-date YYYY-MM-DD|today|none  Override date injected into chat template (default: none)\n"
        "  -h, --help                      Show this help message and exit\n",
        prog,
        default_root.c_str(),
        scfg.host.c_str(),
        scfg.port,
        scfg.model_id.c_str(),
        default_max_seq,
        default_prefix_cache_gb,
        default_prefix_cache_dir.empty() ? "disabled" : default_prefix_cache_dir.c_str(),
        default_prefix_cache_disk_gb,
        default_image_max_tokens);
}

}

int main(int argc, char** argv) {
    try {
        const std::string model_root = default_model_root();
        EngineOptions eopts;
        eopts.model_dir = default_model_dir();
        eopts.dflash2_dir = default_dflash2_dir();
        eopts.max_seq = kv::kMaxSeqDefault;

        std::string vision_path = default_vision_exl3_path();
        bool no_vision = false;
        bool vision_explicit = false;

        double prefix_cache_gb = detect_auto_ram_cache_gb();
        std::string prefix_cache_dir = detect_default_prefix_cache_dir(model_root);
        bool prefix_cache_dir_explicit = false;
        double prefix_cache_disk_gb = detect_auto_disk_cache_gb(prefix_cache_dir);
        bool prefix_cache_disk_gb_explicit = false;
        int image_max_tokens = 1024;
        ServerConfig scfg;

        for (int i = 1; i < argc; ++i) {
            std::string arg = argv[i];
            if (arg == "-h" || arg == "--help") {
                print_usage(argv[0], model_root, image_max_tokens, eopts.max_seq,
                            prefix_cache_gb, prefix_cache_dir, prefix_cache_disk_gb, scfg);
                return 0;
            }
            auto need = [&](const char* name) -> std::string {
                if (i + 1 >= argc) throw std::runtime_error(std::string("Missing value for ") + name);
                return argv[++i];
            };
            if (arg == "--model") eopts.model_dir = need("--model");
            else if (arg == "--dflash2") eopts.dflash2_dir = need("--dflash2");
            else if (arg == "--vision-exl3") {
                vision_path = need("--vision-exl3");
                vision_explicit = true;
            } else if (arg == "--no-vision") no_vision = true;
            else if (arg == "--df-lm-rescore") eopts.df_lm_rescore = std::stoi(need("--df-lm-rescore"));
            else if (arg == "--df-beta") eopts.df_beta = std::stof(need("--df-beta"));
            else if (arg == "--df-q-beta") eopts.df_q_beta = std::stof(need("--df-q-beta"));
            else if (arg == "--kv-dev-ctx") eopts.forced_dev_ctx = std::stoi(need("--kv-dev-ctx"));
            else if (arg == "--host") scfg.host = need("--host");
            else if (arg == "--port") scfg.port = std::stoi(need("--port"));
            else if (arg == "--model-id") scfg.model_id = need("--model-id");
            else if (arg == "--max-seq") eopts.max_seq = std::stoi(need("--max-seq"));
            else if (arg == "--prefix-cache-gb") prefix_cache_gb = std::stod(need("--prefix-cache-gb"));
            else if (arg == "--prefix-cache-dir") {
                std::string d = need("--prefix-cache-dir");
                if (d == "none" || d.empty()) prefix_cache_dir.clear();
                else prefix_cache_dir = d;
                prefix_cache_dir_explicit = true;
            } else if (arg == "--prefix-cache-disk-gb") {
                prefix_cache_disk_gb = std::stod(need("--prefix-cache-disk-gb"));
                prefix_cache_disk_gb_explicit = true;
            } else if (arg == "--image-max-tokens") image_max_tokens = std::stoi(need("--image-max-tokens"));
            else if (arg == "--current-date") {
                std::string d = need("--current-date");
                if (d == "none" || d.empty()) scfg.current_date.clear();
                else if (d == "today") scfg.current_date = today_iso_date();
                else scfg.current_date = d;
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
        if (eopts.max_seq < 256 || eopts.max_seq > 1048576) {
            throw std::runtime_error("Invalid --max-seq (expected 256..1048576)");
        }
        if (image_max_tokens < 16 || image_max_tokens > 4096) {
            throw std::runtime_error("Invalid --image-max-tokens (expected 16..4096)");
        }
        if (eopts.df_lm_rescore < 1 || eopts.df_lm_rescore > 32) {
            throw std::runtime_error("Invalid --df-lm-rescore (expected 1..32)");
        }

        std::printf("[Init] Auto defaults: max_seq=%d, image_max_tokens=%d, current_date=%s\n",
                    eopts.max_seq, image_max_tokens,
                    scfg.current_date.empty() ? "none" : scfg.current_date.c_str());

        const size_t cache_bytes = static_cast<size_t>(prefix_cache_gb * 1024.0 * 1024.0 * 1024.0);
        const size_t disk_bytes = static_cast<size_t>(prefix_cache_disk_gb * 1024.0 * 1024.0 * 1024.0);
        const uint64_t model_fp = (!prefix_cache_dir.empty() && disk_bytes > 0)
            ? compute_model_fingerprint(eopts.model_dir, MuseGlimmerConfig::load(eopts.model_dir + "/config.json"))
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

        std::printf("[Init] Loading tokenizer from %s/tokenizer.json ...\n", eopts.model_dir.c_str());
        std::fflush(stdout);
        Tokenizer tokenizer(eopts.model_dir + "/tokenizer.json");
        std::printf("[Init] Tokenizer loaded (vocab=%d, bos=%d, eos=%d)\n",
                    tokenizer.vocab_size(), tokenizer.bos_id(), tokenizer.eos_id());

        std::unique_ptr<VisionEncoder> vision;
        if (!no_vision) {
            std::error_code ec;
            if (!vision_explicit && !std::filesystem::exists(vision_path, ec)) {
                std::printf("[Init] Vision EXL3 shard not found at %s; starting text-only (pass --vision-exl3 FILE to enable)\n",
                            vision_path.c_str());
            } else {
                vision = std::make_unique<VisionEncoder>(vision_path, image_max_tokens);
                std::printf("[Init] VisionEncoder configured (lazy 6-bpw EXL3, 0 B VRAM, max_tokens=%d): %s\n",
                            image_max_tokens, vision_path.c_str());
            }
        }

        MuseGlimmerEngine engine(eopts);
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
