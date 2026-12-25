#pragma once

#include "../engine/model.hpp"
#include "../engine/prefix_cache.hpp"
#include "../engine/solospec.hpp"
#include "../tokenizer/tokenizer.hpp"
#include "../vision/vision_encoder.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace mge {

struct ServerConfig {
    std::string host = "127.0.0.1";
    int port = 8080;
    std::string model_id = "muse-glimmer-1.5-30b";
    std::string current_date;
    SoloSpecProfile profile{6, 2, 8, false};
    bool use_graph = true;
    int default_max_tokens = 4096;
};

class HttpServer {
public:
    /**
     * @brief Constructs the HTTP/1.1 + SSE server exposing `/health`, `/v1/models`, and `/v1/chat/completions`.
     * @param engine Initialized inference engine shared behind an internal GPU mutex.
     * @param prefix_cache Tiered DDR5/SSD LRU prefix cache used across requests.
     * @param tokenizer Loaded tokenizer matching the model.
     * @param vision Optional CPU vision encoder, or nullptr to reject image inputs.
     * @param cfg Server bind address, model ID, SoloSpec profile, and runtime defaults.
     */
    HttpServer(
        MuseGlimmerEngine& engine,
        PrefixCache& prefix_cache,
        const Tokenizer& tokenizer,
        VisionEncoder* vision,
        const ServerConfig& cfg
    );
    ~HttpServer();

    /**
     * @brief Runs the blocking accept/serve loop until `stop()` is called.
     */
    void run();

    /**
     * @brief Signals the serve loop to stop accepting connections (async-signal-safe).
     */
    void stop();

private:
    struct LiveVramState {
        std::vector<int32_t> tokens;
        std::vector<ImageSpan> spans_meta;
        int committed_len = 0;
        Hash128 full_hash{};
        void clear() {
            tokens.clear();
            spans_meta.clear();
            full_hash = Hash128{};
            committed_len = 0;
        }
    };

    MuseGlimmerEngine& engine_;
    PrefixCache& prefix_cache_;
    const Tokenizer& tokenizer_;
    VisionEncoder* vision_;
    ServerConfig cfg_;

    std::mutex gpu_mutex_;
    LiveVramState vram_state_;
    std::mutex worker_mu_;
    std::condition_variable worker_cv_;
    int active_workers_ = 0;
    std::atomic<bool> stop_flag_{false};
    int listen_fd_ = -1;
    std::atomic<uint64_t> req_counter_{0};

    void handle_client(int fd);
    void handle_chat_completions(int fd, const std::string& body);
    void wait_for_workers();

    bool send_all(int fd, const void* data, size_t len) const;
    void send_json_response(int fd, int status_code, const char* status_text, const std::string& json_body) const;
    void send_options_response(int fd) const;
    bool send_sse_event(int fd, const std::string& data) const;
};

}
