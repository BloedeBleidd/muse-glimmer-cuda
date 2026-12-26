#include "http_server.hpp"
#include "atem_parser.hpp"
#include "chat_template.hpp"
#include "json_constraint.hpp"
#include "../common/cuda_utils.hpp"
#include "../common/json_min.hpp"
#include "../kernels/ops.cuh"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <memory>
#include <stdexcept>
#include <thread>

namespace mge {

namespace {

constexpr size_t kMaxHttpBodyBytes = size_t(128) * 1024 * 1024;
constexpr int kMaxConcurrentWorkers = 32;

std::string to_lower_hdr(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

std::string trim_hdr(std::string_view sv) {
    size_t b = 0, e = sv.size();
    while (b < e && (sv[b] == ' ' || sv[b] == '\t' || sv[b] == '\r' || sv[b] == '\n')) ++b;
    while (e > b && (sv[e - 1] == ' ' || sv[e - 1] == '\t' || sv[e - 1] == '\r' || sv[e - 1] == '\n')) --e;
    return std::string(sv.substr(b, e - b));
}

int32_t sample_first_token_from_topk(
    const int32_t* ids,
    const float* vals,
    int k,
    const SamplingParams& samp,
    int32_t exclude_id,
    const std::vector<int32_t>* prompt_tokens
) {
    std::vector<int32_t> f_ids;
    std::vector<float> f_vals;
    f_ids.reserve(k);
    f_vals.reserve(k);
    const bool use_rep = (samp.repetition_penalty != 1.0f);
    std::vector<uint8_t> seen;
    if (use_rep && prompt_tokens) {
        int32_t max_id = 0;
        for (int i = 0; i < k; ++i) {
            if (ids[i] < kTokBos && ids[i] > max_id) max_id = ids[i];
        }
        seen.assign(static_cast<size_t>(max_id) + 1, 0);
        for (int32_t t : *prompt_tokens) {
            if (t >= 0 && t <= max_id) seen[t] = 1;
        }
    }
    for (int i = 0; i < k; ++i) {
        if (ids[i] >= 0 && ids[i] != exclude_id) {
            float v = vals[i];
            if (use_rep && ids[i] < kTokBos && ids[i] < static_cast<int32_t>(seen.size()) && seen[ids[i]]) {
                v = (v > 0.0f) ? (v / samp.repetition_penalty) : (v * samp.repetition_penalty);
            }
            f_ids.push_back(ids[i]);
            f_vals.push_back(v);
        }
    }
    if (f_ids.empty()) return ids[0];
    if (use_rep && f_ids.size() > 1) {
        std::vector<size_t> order(f_ids.size());
        for (size_t i = 0; i < order.size(); ++i) order[i] = i;
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            return f_vals[a] > f_vals[b];
        });
        std::vector<int32_t> s_ids(order.size());
        std::vector<float> s_vals(order.size());
        for (size_t i = 0; i < order.size(); ++i) {
            s_ids[i] = f_ids[order[i]];
            s_vals[i] = f_vals[order[i]];
        }
        f_ids.swap(s_ids);
        f_vals.swap(s_vals);
    }
    if (samp.temperature <= 0.0f || f_ids.size() <= 1) return f_ids[0];
    const int lim = std::min(static_cast<int>(f_ids.size()), std::max(1, samp.top_k));
    float max_l = f_vals[0];
    for (int i = 1; i < lim; ++i) max_l = std::max(max_l, f_vals[i]);
    double sum = 0.0;
    std::vector<double> probs(lim);
    for (int i = 0; i < lim; ++i) {
        probs[i] = std::exp(static_cast<double>(f_vals[i] - max_l) / std::max(static_cast<double>(samp.temperature), 1e-6));
        sum += probs[i];
    }
    if (sum <= 0.0) return f_ids[0];
    double cum = 0.0;
    int keep = 0;
    for (int i = 0; i < lim; ++i) {
        probs[i] /= sum;
        cum += probs[i];
        ++keep;
        if (samp.top_p < 1.0f && cum >= static_cast<double>(samp.top_p)) break;
    }
    double rsum = 0.0;
    for (int i = 0; i < keep; ++i) rsum += probs[i];
    uint64_t z = samp.seed + 0x9e3779b97f4a7c15ull;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    z = z ^ (z >> 31);
    double u = static_cast<double>(z >> 11) * (1.0 / 9007199254740992.0) * rsum;
    double acc = 0.0;
    for (int i = 0; i < keep; ++i) {
        acc += probs[i];
        if (u < acc) return f_ids[i];
    }
    return f_ids[keep - 1];
}

struct ParsedHttpRequest {
    std::string method;
    std::string path;
    std::string body;
};

ssize_t recv_retry_eintr(int fd, void* dst, size_t len) {
    while (true) {
        ssize_t n = recv(fd, dst, len, 0);
        if (n < 0 && errno == EINTR) continue;
        return n;
    }
}

bool read_exact_bytes(int fd, std::string& buf, size_t& consumed, size_t need, std::string& out) {
    out.clear();
    out.reserve(need);
    while (out.size() < need) {
        if (consumed < buf.size()) {
            size_t take = std::min(need - out.size(), buf.size() - consumed);
            out.append(buf.data() + consumed, take);
            consumed += take;
        } else {
            buf.clear();
            consumed = 0;
            char tmp[65536];
            ssize_t n = recv_retry_eintr(fd, tmp, sizeof(tmp));
            if (n <= 0) return false;
            buf.append(tmp, static_cast<size_t>(n));
        }
    }
    return true;
}

bool read_line(int fd, std::string& buf, size_t& consumed, std::string& line) {
    line.clear();
    while (true) {
        size_t nl = buf.find('\n', consumed);
        if (nl != std::string::npos) {
            line = buf.substr(consumed, nl - consumed);
            if (!line.empty() && line.back() == '\r') line.pop_back();
            consumed = nl + 1;
            return true;
        }
        if (consumed > 0) {
            buf.erase(0, consumed);
            consumed = 0;
        }
        char tmp[16384];
        ssize_t n = recv_retry_eintr(fd, tmp, sizeof(tmp));
        if (n <= 0) return false;
        buf.append(tmp, static_cast<size_t>(n));
        if (buf.size() > 65536) return false;
    }
}

bool read_http_request(int fd, ParsedHttpRequest& req) {
    std::string buf;
    buf.reserve(65536);
    size_t hdr_end = std::string::npos;
    while ((hdr_end = buf.find("\r\n\r\n")) == std::string::npos) {
        char tmp[16384];
        ssize_t n = recv_retry_eintr(fd, tmp, sizeof(tmp));
        if (n <= 0) return false;
        buf.append(tmp, static_cast<size_t>(n));
        if (buf.size() > 1024 * 1024) return false;
    }

    std::string hdr_block = buf.substr(0, hdr_end);
    size_t consumed = hdr_end + 4;

    size_t line_end = hdr_block.find("\r\n");
    std::string req_line = (line_end == std::string::npos) ? hdr_block : hdr_block.substr(0, line_end);
    size_t sp1 = req_line.find(' ');
    if (sp1 == std::string::npos) return false;
    size_t sp2 = req_line.find(' ', sp1 + 1);
    if (sp2 == std::string::npos) return false;
    req.method = req_line.substr(0, sp1);
    req.path = req_line.substr(sp1 + 1, sp2 - sp1 - 1);
    size_t qpos = req.path.find('?');
    if (qpos != std::string::npos) req.path.resize(qpos);

    size_t content_length = 0;
    bool chunked = false;
    bool expect_100 = false;

    size_t pos = (line_end == std::string::npos) ? hdr_block.size() : (line_end + 2);
    while (pos < hdr_block.size()) {
        size_t nxt = hdr_block.find("\r\n", pos);
        std::string line = (nxt == std::string::npos) ? hdr_block.substr(pos) : hdr_block.substr(pos, nxt - pos);
        pos = (nxt == std::string::npos) ? hdr_block.size() : (nxt + 2);
        size_t colon = line.find(':');
        if (colon == std::string::npos) continue;
        std::string k = to_lower_hdr(trim_hdr(std::string_view(line).substr(0, colon)));
        std::string v = trim_hdr(std::string_view(line).substr(colon + 1));
        if (k == "content-length") {
            content_length = static_cast<size_t>(std::strtoull(v.c_str(), nullptr, 10));
        } else if (k == "transfer-encoding" && to_lower_hdr(v).find("chunked") != std::string::npos) {
            chunked = true;
        } else if (k == "expect" && to_lower_hdr(v).find("100-continue") != std::string::npos) {
            expect_100 = true;
        }
    }

    if (expect_100) {
        const char cont[] = "HTTP/1.1 100 Continue\r\n\r\n";
        (void)send(fd, cont, sizeof(cont) - 1, MSG_NOSIGNAL);
    }

    if (chunked) {
        req.body.clear();
        std::string line, chunk;
        while (true) {
            if (!read_line(fd, buf, consumed, line)) return false;
            size_t semi = line.find(';');
            if (semi != std::string::npos) line.resize(semi);
            size_t csz = static_cast<size_t>(std::strtoull(trim_hdr(line).c_str(), nullptr, 16));
            if (csz == 0) {
                (void)read_line(fd, buf, consumed, line);
                break;
            }
            if (csz > kMaxHttpBodyBytes || req.body.size() > kMaxHttpBodyBytes - csz) return false;
            if (!read_exact_bytes(fd, buf, consumed, csz, chunk)) return false;
            req.body += chunk;
            if (!read_line(fd, buf, consumed, line)) return false;
        }
    } else if (content_length > 0) {
        if (content_length > kMaxHttpBodyBytes) return false;
        if (!read_exact_bytes(fd, buf, consumed, content_length, req.body)) return false;
    }
    return true;
}

bool client_disconnected(int fd) {
    struct pollfd pfd{};
    pfd.fd = fd;
    pfd.events = POLLERR | POLLHUP | POLLRDHUP | POLLIN;
    int rc = poll(&pfd, 1, 0);
    if (rc <= 0) return false;
    if (pfd.revents & (POLLERR | POLLHUP | POLLRDHUP)) return true;
    if (pfd.revents & POLLIN) {
        char ch = 0;
        ssize_t n = recv(fd, &ch, 1, MSG_PEEK | MSG_DONTWAIT);
        if (n == 0) return true;
    }
    return false;
}

std::string build_sse_chunk(
    const std::string& req_id,
    int64_t created,
    const std::string& model_id,
    const json::Object& delta,
    const json::Value& finish_reason,
    const json::Value* usage = nullptr,
    const json::Value* timings = nullptr
) {
    json::Object choice;
    choice["index"] = int64_t(0);
    choice["delta"] = delta;
    choice["finish_reason"] = finish_reason;

    json::Object root;
    root["id"] = req_id;
    root["object"] = "chat.completion.chunk";
    root["created"] = created;
    root["model"] = model_id;
    root["choices"] = json::Array{json::Value{std::move(choice)}};
    if (usage) root["usage"] = *usage;
    if (timings) root["timings"] = *timings;
    return json::dump(root);
}

json::Array tool_calls_to_json(const std::vector<ParsedToolCall>& tcs, bool streaming, size_t index_offset = 0) {
    json::Array arr;
    for (size_t i = 0; i < tcs.size(); ++i) {
        json::Object fn;
        fn["name"] = tcs[i].name;
        fn["arguments"] = tcs[i].arguments_json;
        json::Object obj;
        if (streaming) obj["index"] = static_cast<int64_t>(index_offset + i);
        obj["id"] = tcs[i].id;
        obj["type"] = "function";
        obj["function"] = std::move(fn);
        arr.push_back(std::move(obj));
    }
    return arr;
}

std::string resolve_schema_param_type(const json::Value& pschema) {
    if (!pschema.is_object()) return {};
    if (pschema.contains("type")) {
        const auto& tv = pschema.at("type");
        if (tv.is_string()) return tv.as_string();
        if (tv.is_array()) {
            std::string found;
            for (const auto& item : tv.as_array()) {
                if (!item.is_string()) continue;
                const std::string& s = item.as_string();
                if (s == "null") continue;
                if (found.empty()) found = s;
                else if (found != s) return {};
            }
            return found;
        }
    }
    for (const char* key : {"anyOf", "oneOf"}) {
        if (!pschema.contains(key) || !pschema.at(key).is_array()) continue;
        std::string found;
        for (const auto& branch : pschema.at(key).as_array()) {
            if (!branch.is_object()) continue;
            std::string bt = resolve_schema_param_type(branch);
            if (bt.empty() || bt == "null") continue;
            if (found.empty()) found = std::move(bt);
            else if (found != bt) return {};
        }
        if (!found.empty()) return found;
    }
    return {};
}

AtemStreamParser::ToolParamTypeMap extract_tool_param_types(const json::Value* tools) {
    AtemStreamParser::ToolParamTypeMap out;
    if (!tools || !tools->is_array()) return out;
    auto record_fn = [&](const std::string& full_name, const json::Value& fn) {
        if (!fn.contains("parameters") || !fn.at("parameters").is_object()) return;
        const auto& params = fn.at("parameters");
        if (!params.contains("properties") || !params.at("properties").is_object()) return;
        auto& pmap = out[full_name];
        for (const auto& [pname, pschema] : params.at("properties").as_object()) {
            std::string resolved = resolve_schema_param_type(pschema);
            if (!resolved.empty()) {
                pmap[pname] = std::move(resolved);
            }
        }
    };
    for (const auto& t : tools->as_array()) {
        if (!t.is_object()) continue;
        const bool is_ns = t.contains("type") && t.at("type").is_string() &&
                           t.at("type").as_string() == "namespace";
        if (is_ns) {
            if (!t.contains("name") || !t.at("name").is_string()) continue;
            if (!t.contains("tools") || !t.at("tools").is_array()) continue;
            const std::string& ns_name = t.at("name").as_string();
            for (const auto& m : t.at("tools").as_array()) {
                if (!m.is_object()) continue;
                const json::Value& mfn = (m.contains("function") && m.at("function").is_object())
                    ? m.at("function")
                    : m;
                if (!mfn.contains("name") || !mfn.at("name").is_string()) continue;
                record_fn(ns_name + "." + mfn.at("name").as_string(), mfn);
            }
        } else {
            const json::Value& fn = (t.contains("function") && t.at("function").is_object())
                ? t.at("function")
                : t;
            if (!fn.contains("name") || !fn.at("name").is_string()) continue;
            record_fn(fn.at("name").as_string(), fn);
        }
    }
    return out;
}

}

HttpServer::HttpServer(
    MuseGlimmerEngine& engine,
    PrefixCache& prefix_cache,
    const Tokenizer& tokenizer,
    VisionEncoder* vision,
    const ServerConfig& cfg
)
    : engine_(engine),
      prefix_cache_(prefix_cache),
      tokenizer_(tokenizer),
      vision_(vision),
      cfg_(cfg) {
    signal(SIGPIPE, SIG_IGN);
}

HttpServer::~HttpServer() {
    stop();
    if (listen_fd_ >= 0) {
        shutdown(listen_fd_, SHUT_RDWR);
        close(listen_fd_);
        listen_fd_ = -1;
    }
    wait_for_workers();
}

void HttpServer::stop() {
    stop_flag_.store(true, std::memory_order_relaxed);
}

void HttpServer::wait_for_workers() {
    std::unique_lock<std::mutex> lk(worker_mu_);
    worker_cv_.wait(lk, [this]() { return active_workers_ == 0; });
}

bool HttpServer::send_all(int fd, const void* data, size_t len) const {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = send(fd, p + sent, len - sent, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

void HttpServer::send_json_response(int fd, int status_code, const char* status_text, const std::string& json_body) const {
    char hdr[768];
    int n = std::snprintf(hdr, sizeof(hdr),
                          "HTTP/1.1 %d %s\r\n"
                          "Content-Type: application/json\r\n"
                          "Access-Control-Allow-Origin: *\r\n"
                          "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                          "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
                          "Content-Length: %zu\r\n"
                          "Connection: close\r\n\r\n",
                          status_code, status_text, json_body.size());
    if (send_all(fd, hdr, static_cast<size_t>(n))) {
        (void)send_all(fd, json_body.data(), json_body.size());
    }
}

void HttpServer::send_options_response(int fd) const {
    const char hdr[] =
        "HTTP/1.1 204 No Content\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
        "Content-Length: 0\r\n"
        "Connection: close\r\n\r\n";
    (void)send_all(fd, hdr, sizeof(hdr) - 1);
}

bool HttpServer::send_sse_event(int fd, const std::string& data) const {
    std::string frame = "data: " + data + "\n\n";
    return send_all(fd, frame.data(), frame.size());
}

void HttpServer::run() {
    stop_flag_.store(false, std::memory_order_relaxed);
    listen_fd_ = socket(AF_INET, SOCK_STREAM, 0);
    if (listen_fd_ < 0) throw std::runtime_error("socket() failed");
    int opt = 1;
    setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(cfg_.port));
    if (inet_pton(AF_INET, cfg_.host.c_str(), &addr.sin_addr) != 1) {
        close(listen_fd_);
        listen_fd_ = -1;
        throw std::runtime_error("Invalid --host IP: " + cfg_.host);
    }
    if (bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        int e = errno;
        close(listen_fd_);
        listen_fd_ = -1;
        throw std::runtime_error(std::string("bind() failed: ") + strerror(e));
    }
    if (listen(listen_fd_, 32) < 0) {
        close(listen_fd_);
        listen_fd_ = -1;
        throw std::runtime_error("listen() failed");
    }

    std::printf("[Server] Listening on http://%s:%d (model=%s, vision=%s, profile=V%d/S%d/D%d)\n",
                cfg_.host.c_str(), cfg_.port, cfg_.model_id.c_str(),
                vision_ ? "CPU-only" : "OFF",
                cfg_.profile.V, cfg_.profile.S, cfg_.profile.D);
    std::fflush(stdout);

    while (!stop_flag_.load(std::memory_order_relaxed)) {
        struct pollfd pfd{};
        pfd.fd = listen_fd_;
        pfd.events = POLLIN;
        int prc = poll(&pfd, 1, 250);
        if (prc < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (prc == 0) continue;
        if (stop_flag_.load(std::memory_order_relaxed)) break;

        sockaddr_in cli{};
        socklen_t clen = sizeof(cli);
        int cfd = accept(listen_fd_, reinterpret_cast<sockaddr*>(&cli), &clen);
        if (cfd < 0) {
            if (stop_flag_.load(std::memory_order_relaxed)) break;
            if (errno == EINTR) continue;
            continue;
        }
        bool accepted_worker = false;
        {
            std::lock_guard<std::mutex> lk(worker_mu_);
            if (active_workers_ < kMaxConcurrentWorkers) {
                ++active_workers_;
                accepted_worker = true;
            }
        }
        if (!accepted_worker) {
            struct timeval short_tv{};
            short_tv.tv_sec = 1;
            short_tv.tv_usec = 0;
            setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &short_tv, sizeof(short_tv));
            send_json_response(cfd, 503, "Service Unavailable",
                               "{\"error\":{\"message\":\"Server busy: too many concurrent connections\"}}");
            close(cfd);
            continue;
        }
        int nd = 1;
        setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &nd, sizeof(nd));
        struct timeval tv{};
        tv.tv_sec = 60;
        tv.tv_usec = 0;
        setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
        std::thread([this, cfd]() {
            struct WorkerGuard {
                HttpServer* self;
                int fd;
                ~WorkerGuard() {
                    close(fd);
                    std::lock_guard<std::mutex> lk(self->worker_mu_);
                    if (--self->active_workers_ == 0) {
                        self->worker_cv_.notify_all();
                    }
                }
            } guard{this, cfd};
            handle_client(cfd);
        }).detach();
    }

    if (listen_fd_ >= 0) {
        shutdown(listen_fd_, SHUT_RDWR);
        close(listen_fd_);
        listen_fd_ = -1;
    }
    wait_for_workers();
    std::printf("[Server] Shutdown complete (all workers drained).\n");
    std::fflush(stdout);
}

void HttpServer::handle_client(int fd) {
    try {
        ParsedHttpRequest req;
        if (!read_http_request(fd, req)) return;

        if (req.method == "OPTIONS") {
            send_options_response(fd);
            return;
        }

        if (req.method == "GET" && req.path == "/health") {
            auto ps = prefix_cache_.stats();
            json::Object obj;
            obj["status"] = "ok";
            obj["vision"] = (vision_ != nullptr);
            obj["prefix_cache_used_bytes"] = static_cast<int64_t>(ps.used_bytes);
            obj["prefix_cache_blocks"] = static_cast<int64_t>(ps.num_blocks);
            obj["prefix_cache_snapshots"] = static_cast<int64_t>(ps.num_snapshots);
            obj["prefix_cache_hits"] = static_cast<int64_t>(ps.hits);
            obj["prefix_cache_misses"] = static_cast<int64_t>(ps.misses);
            obj["prefix_cache_disk_used_bytes"] = static_cast<int64_t>(ps.disk_used_bytes);
            obj["prefix_cache_disk_blocks"] = static_cast<int64_t>(ps.disk_num_blocks);
            obj["prefix_cache_disk_snapshots"] = static_cast<int64_t>(ps.disk_num_snapshots);
            obj["prefix_cache_disk_hits"] = static_cast<int64_t>(ps.disk_hits);
            send_json_response(fd, 200, "OK", json::dump(obj));
            return;
        }

        if (req.method == "GET" && req.path == "/v1/models") {
            json::Object m;
            m["id"] = cfg_.model_id;
            m["object"] = "model";
            m["owned_by"] = "local";
            json::Object resp;
            resp["object"] = "list";
            resp["data"] = json::Array{json::Value{std::move(m)}};
            send_json_response(fd, 200, "OK", json::dump(resp));
            return;
        }

        if (req.method == "POST" && req.path == "/v1/chat/completions") {
            handle_chat_completions(fd, std::move(req.body));
            return;
        }

        json::Object err;
        json::Object inner;
        inner["message"] = "Not found: " + req.path;
        err["error"] = std::move(inner);
        send_json_response(fd, 404, "Not Found", json::dump(err));
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[Server] Unhandled client error: %s\n", e.what());
        std::fflush(stderr);
        json::Object err;
        json::Object inner;
        inner["message"] = std::string("Internal server error: ") + e.what();
        err["error"] = std::move(inner);
        send_json_response(fd, 500, "Internal Server Error", json::dump(err));
    } catch (...) {
        std::fprintf(stderr, "[Server] Unhandled non-standard client error\n");
        std::fflush(stderr);
    }
}

void HttpServer::handle_chat_completions(int fd, std::string body) {
    auto send_err = [&](int code, const char* st, const std::string& msg) {
        json::Object err;
        json::Object inner;
        inner["message"] = msg;
        err["error"] = std::move(inner);
        send_json_response(fd, code, st, json::dump(err));
    };

    bool stream = false;
    int64_t max_tokens_req = cfg_.default_max_tokens;
    SamplingParams samp;
    samp.temperature = 1.0f;
    samp.top_p = 0.95f;
    samp.top_k = 64;
    samp.seed = static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
    std::vector<std::string> stop_seqs;
    size_t max_stop_len = 0;
    bool use_json_constraint = false;
    JsonGrammarState::RootType json_root = JsonGrammarState::RootType::Object;
    std::vector<std::vector<uint8_t>> raw_image_bytes;
    RenderedPrompt rendered;
    std::vector<ImageSpan> full_spans;
    AtemStreamParser::ToolParamTypeMap tool_param_types;

    {
        json::Value req_json;
        try {
            req_json = json::parse(body);
            std::string().swap(body);
            if (!req_json.is_object()) throw std::runtime_error("Request body must be a JSON object");
        } catch (const std::exception& e) {
            send_err(400, "Bad Request", std::string("Invalid JSON: ") + e.what());
            return;
        }

        if (!req_json.contains("messages") || !req_json.at("messages").is_array()) {
            send_err(400, "Bad Request", "Missing messages array");
            return;
        }
        const json::Array& messages = req_json.at("messages").as_array();
        const json::Value* tools = req_json.contains("tools") ? &req_json.at("tools") : nullptr;
        const json::Value* resp_fmt = req_json.contains("response_format") ? &req_json.at("response_format") : nullptr;

        stream = req_json.contains("stream") && req_json.at("stream").is_bool() && req_json.at("stream").as_bool();
        if (req_json.contains("max_tokens") && req_json.at("max_tokens").is_number()) {
            max_tokens_req = std::max<int64_t>(1, req_json.at("max_tokens").as_i64());
        } else if (req_json.contains("max_completion_tokens") && req_json.at("max_completion_tokens").is_number()) {
            max_tokens_req = std::max<int64_t>(1, req_json.at("max_completion_tokens").as_i64());
        }

        if (req_json.contains("temperature") && req_json.at("temperature").is_number()) {
            samp.temperature = static_cast<float>(req_json.at("temperature").as_double());
        }
        if (req_json.contains("top_p") && req_json.at("top_p").is_number()) {
            samp.top_p = static_cast<float>(req_json.at("top_p").as_double());
        }
        if (req_json.contains("top_k") && req_json.at("top_k").is_number()) {
            samp.top_k = static_cast<int>(req_json.at("top_k").as_i64());
        }
        if (samp.top_k <= 0 || samp.top_k > 64) {
            samp.top_k = 64;
        }
        if (req_json.contains("seed") && req_json.at("seed").is_number()) {
            samp.seed = static_cast<uint64_t>(req_json.at("seed").as_i64());
        }
        if (req_json.contains("repetition_penalty") && req_json.at("repetition_penalty").is_number()) {
            samp.repetition_penalty = static_cast<float>(req_json.at("repetition_penalty").as_double());
            if (!std::isfinite(samp.repetition_penalty) || samp.repetition_penalty <= 0.0f) {
                send_err(400, "Bad Request", "Invalid repetition_penalty (expected finite number > 0)");
                return;
            }
        }
        if (req_json.contains("presence_penalty") && req_json.at("presence_penalty").is_number()) {
            samp.presence_penalty = static_cast<float>(req_json.at("presence_penalty").as_double());
            if (!std::isfinite(samp.presence_penalty)) {
                send_err(400, "Bad Request", "Invalid presence_penalty (expected finite number)");
                return;
            }
        }
        if (req_json.contains("frequency_penalty") && req_json.at("frequency_penalty").is_number()) {
            samp.frequency_penalty = static_cast<float>(req_json.at("frequency_penalty").as_double());
            if (!std::isfinite(samp.frequency_penalty)) {
                send_err(400, "Bad Request", "Invalid frequency_penalty (expected finite number)");
                return;
            }
        }

        if (req_json.contains("stop") && !req_json.at("stop").is_null()) {
            const auto& sv = req_json.at("stop");
            auto add_stop = [&](const std::string& s) {
                if (s.empty()) return;
                if (std::find(stop_seqs.begin(), stop_seqs.end(), s) == stop_seqs.end()) {
                    max_stop_len = std::max(max_stop_len, s.size());
                    stop_seqs.push_back(s);
                }
            };
            if (sv.is_string()) {
                add_stop(sv.as_string());
            } else if (sv.is_array()) {
                for (const auto& item : sv.as_array()) {
                    if (!item.is_string()) {
                        send_err(400, "Bad Request", "Invalid stop array element (expected string)");
                        return;
                    }
                    add_stop(item.as_string());
                }
            } else {
                send_err(400, "Bad Request", "Invalid stop field (expected string, array of strings, or null)");
                return;
            }
        }

        ChatRenderOptions render_opts;
        render_opts.current_date = cfg_.current_date;
        render_opts.reasoning_effort = "xhigh";
        if (req_json.contains("reasoning_effort") && req_json.at("reasoning_effort").is_string()) {
            render_opts.reasoning_effort = req_json.at("reasoning_effort").as_string();
        }
        render_opts.add_generation_prompt = true;

        if (resp_fmt && resp_fmt->is_object() && resp_fmt->contains("type") && resp_fmt->at("type").is_string()) {
            const std::string& rft = resp_fmt->at("type").as_string();
            if (rft == "json_object") {
                use_json_constraint = true;
                json_root = JsonGrammarState::RootType::Object;
            } else if (rft == "json_schema") {
                use_json_constraint = true;
                json_root = JsonGrammarState::RootType::Object;
                if (resp_fmt->contains("json_schema") && resp_fmt->at("json_schema").is_object() &&
                    resp_fmt->at("json_schema").contains("schema") &&
                    resp_fmt->at("json_schema").at("schema").is_object()) {
                    const auto& sch = resp_fmt->at("json_schema").at("schema");
                    if (sch.contains("type") && sch.at("type").is_string()) {
                        const std::string& st = sch.at("type").as_string();
                        if (st == "array") json_root = JsonGrammarState::RootType::Array;
                        else if (st != "object") json_root = JsonGrammarState::RootType::Any;
                    }
                }
            }
        }

        std::vector<ImageProbe> img_probes;
        std::vector<int> img_token_counts;
        try {
            std::vector<std::string> uris = extract_image_uris(messages);
            if (!uris.empty()) {
                if (!vision_) throw std::runtime_error("Vision encoder is disabled (--no-vision)");
                raw_image_bytes.reserve(uris.size());
                img_probes.reserve(uris.size());
                img_token_counts.reserve(uris.size());
                for (const auto& uri : uris) {
                    if (client_disconnected(fd)) return;
                    auto bytes = VisionEncoder::decode_base64_image_uri(uri);
                    ImageProbe pr = vision_->probe_image_bytes(bytes.data(), bytes.size());
                    img_token_counts.push_back(pr.n_tokens);
                    img_probes.push_back(std::move(pr));
                    raw_image_bytes.push_back(std::move(bytes));
                }
            }
            rendered = render_and_tokenize_chat(tokenizer_, messages, tools, resp_fmt, render_opts, img_token_counts);
            full_spans.reserve(rendered.image_refs.size());
            for (const auto& ref : rendered.image_refs) {
                const ImageProbe& pr = img_probes[ref.image_index];
                full_spans.push_back(ImageSpan{ref.token_offset, ref.n_tokens, nullptr, pr.digest_lo, pr.digest_hi});
            }
        } catch (const std::exception& e) {
            send_err(400, "Bad Request", e.what());
            return;
        }

        tool_param_types = extract_tool_param_types(tools);
    }

    const int64_t prompt_len64 = static_cast<int64_t>(rendered.tokens.size());
    if (prompt_len64 <= 0 ||
        max_tokens_req > static_cast<int64_t>(engine_.max_seq()) ||
        prompt_len64 + max_tokens_req + static_cast<int64_t>(cfg_.profile.packed_rows()) >
            static_cast<int64_t>(engine_.max_seq())) {
        send_err(400, "Bad Request", "Prompt + max_tokens exceeds max context " + std::to_string(engine_.max_seq()));
        return;
    }
    const int prompt_len = static_cast<int>(prompt_len64);
    const int max_tokens = static_cast<int>(max_tokens_req);

    const uint64_t rid = ++req_counter_;
    const std::string req_id = "chatcmpl-" + std::to_string(rid);
    const int64_t created = static_cast<int64_t>(std::time(nullptr));

    bool sse_started = false;
    bool client_alive = true;
    if (stream) {
        const char sse_hdr[] =
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream\r\n"
            "Cache-Control: no-cache\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
            "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
            "Connection: close\r\n\r\n";
        if (!send_all(fd, sse_hdr, sizeof(sse_hdr) - 1)) return;
        sse_started = true;
        json::Object role_delta;
        role_delta["role"] = "assistant";
        if (!send_sse_event(fd, build_sse_chunk(req_id, created, cfg_.model_id, role_delta, nullptr))) return;
    }

    try {
        auto t_req_start = std::chrono::high_resolution_clock::now();
        auto last_keepalive = std::chrono::steady_clock::now();
        auto maybe_send_keepalive = [&]() -> bool {
            if (!stream || !client_alive) return true;
            auto now = std::chrono::steady_clock::now();
            if (std::chrono::duration<double>(now - last_keepalive).count() >= 10.0) {
                last_keepalive = now;
                if (!send_all(fd, ": keepalive\n\n", 13)) {
                    client_alive = false;
                    return false;
                }
            }
            return true;
        };

        std::vector<std::shared_ptr<const EncodedImage>> enc_images(raw_image_bytes.size());
        std::vector<uint8_t> img_encoded(raw_image_bytes.size(), 0);

        auto encode_missing_images = [&](int hit_len) -> bool {
            for (size_t ri = 0; ri < rendered.image_refs.size(); ++ri) {
                const auto& ref = rendered.image_refs[ri];
                const auto& sp = full_spans[ri];
                if (sp.token_offset + sp.n_tokens <= hit_len) continue;
                const int idx = ref.image_index;
                if (img_encoded[idx]) continue;
                if (client_disconnected(fd) || !maybe_send_keepalive()) return false;
                auto t_enc0 = std::chrono::high_resolution_clock::now();
                bool from_cache = false;
                enc_images[idx] = vision_->encode_image_bytes(
                    raw_image_bytes[idx].data(), raw_image_bytes[idx].size(), &from_cache);
                std::vector<uint8_t>().swap(raw_image_bytes[idx]);
                const double enc_wall_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::high_resolution_clock::now() - t_enc0).count();
                img_encoded[idx] = 1;
                const EncodedImage& ei = *enc_images[idx];
                std::printf("[Vision] Encoded %dx%d -> %dx%d (%d tok, pre_rms=%.3f, post_rms=%.4f, %.1f ms%s)\n",
                            ei.orig_w, ei.orig_h, ei.preproc_w, ei.preproc_h,
                            ei.n_tokens, ei.pre_norm_rms, ei.post_norm_rms, enc_wall_ms,
                            from_cache ? ", cached" : "");
                std::fflush(stdout);
                if (!maybe_send_keepalive()) return false;
            }
            return true;
        };

        auto has_unencoded_images_after = [&](int hit_len) -> bool {
            for (size_t ri = 0; ri < rendered.image_refs.size(); ++ri) {
                const auto& sp = full_spans[ri];
                if (sp.token_offset + sp.n_tokens > hit_len && !img_encoded[rendered.image_refs[ri].image_index]) {
                    return true;
                }
            }
            return false;
        };

        if (!rendered.image_refs.empty()) {
            int vram_est = 0;
            {
                std::lock_guard<std::mutex> peek_lock(gpu_mutex_);
                if (vram_state_.committed_len > 0 && vram_state_.committed_len <= prompt_len - 1 &&
                    engine_.committed_len() == vram_state_.committed_len) {
                    Hash128 req_h{};
                    compute_prefix_hashes(rendered.tokens, full_spans, vram_state_.committed_len, &req_h);
                    if (req_h == vram_state_.full_hash) {
                        vram_est = vram_state_.committed_len;
                    }
                }
            }
            const int cache_est = prefix_cache_.peek_best_prefix_len(rendered.tokens, full_spans);
            const int est_hit = std::max(vram_est, cache_est);
            if (!encode_missing_images(est_hit)) {
                std::printf("[Req %lu] Vision encoding cancelled (client disconnected)\n", static_cast<unsigned long>(rid));
                std::fflush(stdout);
                return;
            }
        }

        std::unique_lock<std::mutex> lock(gpu_mutex_);
        struct VramDirtyGuard {
            LiveVramState& vs;
            bool dirty = false;
            ~VramDirtyGuard() {
                if (dirty) vs.clear();
            }
        } vram_guard{vram_state_, false};

        int cache_hit_tokens = 0;
        double restore_ms = 0.0;
        bool hit_in_vram = false;
        bool hit_from_disk = false;

        while (true) {
            cache_hit_tokens = 0;
            restore_ms = 0.0;
            hit_in_vram = false;
            hit_from_disk = false;

            int vram_hit = 0;
            if (vram_state_.committed_len > 0 && vram_state_.committed_len <= prompt_len - 1 &&
                engine_.committed_len() == vram_state_.committed_len) {
                Hash128 req_h{};
                compute_prefix_hashes(rendered.tokens, full_spans, vram_state_.committed_len, &req_h);
                if (req_h == vram_state_.full_hash) {
                    vram_hit = vram_state_.committed_len;
                }
            }
            const int peek_hit = prefix_cache_.peek_best_prefix_len(rendered.tokens, full_spans);
            const bool use_vram = (vram_hit > 0 && vram_hit >= peek_hit);
            const int target_hit = use_vram ? vram_hit : peek_hit;

            if (!rendered.image_refs.empty() && has_unencoded_images_after(target_hit)) {
                vram_guard.dirty = false;
                lock.unlock();
                if (!encode_missing_images(target_hit)) {
                    std::printf("[Req %lu] Vision encoding cancelled (client disconnected)\n", static_cast<unsigned long>(rid));
                    std::fflush(stdout);
                    return;
                }
                lock.lock();
                continue;
            }

            if (use_vram) {
                cache_hit_tokens = vram_hit;
                hit_in_vram = true;
            } else {
                vram_state_.clear();
                vram_guard.dirty = true;
                PrefixRestoreResult rr = prefix_cache_.restore_best_prefix(engine_, rendered.tokens, full_spans);
                cache_hit_tokens = rr.restored_len;
                restore_ms = rr.restore_ms;
                hit_from_disk = rr.from_disk;
                if (cache_hit_tokens == 0) {
                    engine_.reset_kv();
                }
                if (!rendered.image_refs.empty() && has_unencoded_images_after(cache_hit_tokens)) {
                    vram_guard.dirty = false;
                    lock.unlock();
                    if (!encode_missing_images(cache_hit_tokens)) {
                        std::printf("[Req %lu] Vision encoding cancelled (client disconnected)\n", static_cast<unsigned long>(rid));
                        std::fflush(stdout);
                        return;
                    }
                    lock.lock();
                    continue;
                }
            }
            break;
        }

        for (auto& b : raw_image_bytes) {
            std::vector<uint8_t>().swap(b);
        }
        std::vector<std::vector<uint8_t>>().swap(raw_image_bytes);

        std::vector<int32_t> suffix_tokens(rendered.tokens.begin() + cache_hit_tokens, rendered.tokens.end());
        std::vector<ImageSpan> suffix_spans;
        for (size_t ri = 0; ri < rendered.image_refs.size(); ++ri) {
            const auto& ref = rendered.image_refs[ri];
            const auto& sp = full_spans[ri];
            int s0 = std::max(sp.token_offset, cache_hit_tokens);
            int s1 = sp.token_offset + sp.n_tokens;
            if (s1 > s0) {
                const EncodedImage& ei = *enc_images[ref.image_index];
                ImageSpan ss;
                ss.token_offset = s0 - cache_hit_tokens;
                ss.n_tokens = s1 - s0;
                ss.embd_bf16 = ei.embd_bf16.data() + static_cast<size_t>(s0 - sp.token_offset) * engine_.config().hidden_size;
                ss.digest_lo = sp.digest_lo;
                ss.digest_hi = sp.digest_hi;
                suffix_spans.push_back(ss);
            }
        }

        vram_guard.dirty = true;

        const bool need_topk_first = (samp.temperature > 0.0f) || (samp.repetition_penalty != 1.0f);
        int32_t topk_ids_first[ops::kMaxTopK]{};
        float topk_vals_first[ops::kMaxTopK]{};
        auto cancel_prefill = [fd, &maybe_send_keepalive]() -> bool {
            if (client_disconnected(fd)) return true;
            if (!maybe_send_keepalive()) return true;
            return false;
        };
        int32_t first_tok = engine_.prefill(
            suffix_tokens, suffix_spans, need_topk_first ? ops::kMaxTopK : 0,
            need_topk_first ? topk_ids_first : nullptr,
            need_topk_first ? topk_vals_first : nullptr,
            cancel_prefill);
        std::vector<ImageSpan>().swap(suffix_spans);
        std::vector<std::shared_ptr<const EncodedImage>>().swap(enc_images);
        if (first_tok == -2) {
            std::printf("[Req %lu] Prefill cancelled (client disconnected)\n", static_cast<unsigned long>(rid));
            std::fflush(stdout);
            return;
        }
        if (need_topk_first) {
            const int32_t excl_mask = engine_.has_solospec() ? engine_.solospec().mask_token_id : -1;
            first_tok = sample_first_token_from_topk(
                topk_ids_first, topk_vals_first, ops::kMaxTopK,
                samp, excl_mask, &rendered.tokens);
        }

        PrefixCache::DiskPersistTask prefill_disk_task;
        if (prompt_len >= PrefixCache::kBlockTokens || !full_spans.empty()) {
            (void)prefix_cache_.stage_save_state(
                engine_, rendered.tokens, full_spans, true, true, true, &prefill_disk_task);
        }

        std::string full_reasoning, full_content;
        size_t sent_content_len = 0;
        bool hit_user_stop = false;
        bool emitted_commentary = false;
        bool emitted_user_content = false;
        std::vector<ParsedToolCall> all_tool_calls;
        bool first_tok_timed = false;
        double ttft_ms = 0.0;

        auto token_bytes_fn = [this](int32_t tid) -> std::string_view {
            return tokenizer_.token_bytes(tid);
        };

        AtemStreamParser stream_parser;
        std::unique_ptr<JsonConstraintController> json_ctrl;
        if (use_json_constraint) {
            json_ctrl = std::make_unique<JsonConstraintController>(json_root, token_bytes_fn);
            json_ctrl->atem_mut().set_tool_param_types(std::move(tool_param_types));
        } else {
            stream_parser.set_tool_param_types(std::move(tool_param_types));
        }

        auto emit_delta = [&](const AtemDelta& d, bool is_final = false) -> bool {
            if (hit_user_stop) return false;
            std::string content_chunk;
            if (!use_json_constraint && !d.commentary.empty()) {
                content_chunk += d.commentary;
                emitted_commentary = true;
            }
            if (!d.content.empty()) {
                if (emitted_commentary && !emitted_user_content) {
                    const char prev = !content_chunk.empty()
                        ? content_chunk.back()
                        : (!full_content.empty() ? full_content.back() : '\n');
                    if (prev != '\n') content_chunk.push_back('\n');
                }
                content_chunk += d.content;
                emitted_user_content = true;
            }
            if (!d.reasoning.empty()) full_reasoning += d.reasoning;
            if (!content_chunk.empty()) full_content += content_chunk;

            if (!stop_seqs.empty() && sent_content_len < full_content.size()) {
                size_t earliest = std::string::npos;
                for (const auto& st : stop_seqs) {
                    const size_t pos = full_content.find(st, sent_content_len);
                    if (pos != std::string::npos && pos < earliest) {
                        earliest = pos;
                    }
                }
                if (earliest != std::string::npos) {
                    full_content.resize(earliest);
                    hit_user_stop = true;
                }
            }

            std::string out_content;
            if (sent_content_len < full_content.size()) {
                size_t hold = 0;
                if (!stop_seqs.empty() && !hit_user_stop && !is_final) {
                    const size_t avail = full_content.size() - sent_content_len;
                    const size_t max_check = std::min(max_stop_len - 1, avail);
                    for (size_t len = max_check; len >= 1; --len) {
                        const std::string_view suf(full_content.data() + full_content.size() - len, len);
                        bool is_pref = false;
                        for (const auto& st : stop_seqs) {
                            if (st.size() > len && std::string_view(st).substr(0, len) == suf) {
                                is_pref = true;
                                break;
                            }
                        }
                        if (is_pref) {
                            hold = len;
                            break;
                        }
                    }
                }
                const size_t safe_end = full_content.size() - hold;
                if (safe_end > sent_content_len) {
                    out_content.assign(full_content.data() + sent_content_len, safe_end - sent_content_len);
                    sent_content_len = safe_end;
                }
            }

            const size_t tc_base = all_tool_calls.size();
            std::vector<ParsedToolCall> numbered_tcs;
            if (!d.tool_calls.empty()) {
                numbered_tcs = d.tool_calls;
                for (size_t i = 0; i < numbered_tcs.size(); ++i) {
                    numbered_tcs[i].id = "call_" + std::to_string(rid) + "_" + std::to_string(tc_base + i + 1);
                }
                all_tool_calls.insert(all_tool_calls.end(), numbered_tcs.begin(), numbered_tcs.end());
            }
            if (!first_tok_timed &&
                (!d.reasoning.empty() || !out_content.empty() || !numbered_tcs.empty())) {
                first_tok_timed = true;
                ttft_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::high_resolution_clock::now() - t_req_start).count();
            }
            if (stream) {
                if (!client_alive) return false;
                json::Object delta;
                if (!d.reasoning.empty()) delta["reasoning_content"] = d.reasoning;
                if (!out_content.empty()) delta["content"] = out_content;
                if (!numbered_tcs.empty()) delta["tool_calls"] = tool_calls_to_json(numbered_tcs, true, tc_base);
                if (!delta.empty()) {
                    if (!send_sse_event(fd, build_sse_chunk(req_id, created, cfg_.model_id, delta, nullptr))) {
                        client_alive = false;
                        return false;
                    }
                }
                if (client_disconnected(fd)) {
                    client_alive = false;
                    return false;
                }
            }
            return !hit_user_stop;
        };

        TokenEmitCallback on_token = [&](int32_t tid) -> bool {
            if (json_ctrl) {
                return emit_delta(json_ctrl->last_delta());
            }
            AtemDelta d = stream_parser.feed(tid, tokenizer_.token_bytes(tid));
            return emit_delta(d);
        };

        SoloSpecResult sres = generate_solospec(
            engine_, first_tok, max_tokens, cfg_.profile, samp,
            cfg_.use_graph, on_token, json_ctrl.get(), &rendered.tokens);

        if (client_alive && !hit_user_stop) {
            AtemDelta tail = json_ctrl ? json_ctrl->finish() : stream_parser.finish();
            (void)emit_delta(tail, true);
        }
        if (!first_tok_timed) {
            ttft_ms = std::chrono::duration<double, std::milli>(
                std::chrono::high_resolution_clock::now() - t_req_start).count();
        }

        std::printf("[Req %lu] prompt=%d hit=%d (%s, restore=%.1f ms) suffix=%zu gen=%zu "
                    "TTFT=%.1f ms decode=%.1f tok/s (%.2f tok/step, %.2f ms/step) json=%s\n",
                    static_cast<unsigned long>(rid), prompt_len, cache_hit_tokens,
                    hit_in_vram ? "VRAM" : (cache_hit_tokens > 0 ? (hit_from_disk ? "SSD" : "DDR5") : "MISS"),
                    restore_ms, suffix_tokens.size(), sres.tokens.size(),
                    ttft_ms, sres.tok_per_s, sres.mean_accept, sres.ms_per_step,
                    use_json_constraint ? "ON" : "OFF");
        std::fflush(stdout);

        const bool ended_with_stop = !sres.tokens.empty() &&
            (sres.tokens.back() == kTokEot || sres.tokens.back() == kTokEos);
        const std::string finish_reason = !all_tool_calls.empty()
            ? "tool_calls"
            : ((hit_user_stop || ended_with_stop)
                   ? "stop"
                   : ((static_cast<int>(sres.tokens.size()) >= max_tokens) ? "length" : "stop"));

        json::Object usage;
        usage["prompt_tokens"] = static_cast<int64_t>(prompt_len);
        usage["completion_tokens"] = static_cast<int64_t>(sres.tokens.size());
        usage["total_tokens"] = static_cast<int64_t>(prompt_len + sres.tokens.size());
        json::Object ptd;
        ptd["cached_tokens"] = static_cast<int64_t>(cache_hit_tokens);
        usage["prompt_tokens_details"] = std::move(ptd);

        json::Object timing;
        timing["ttft_ms"] = ttft_ms;
        timing["restore_ms"] = restore_ms;
        timing["cache_source"] = hit_in_vram ? "vram" : (cache_hit_tokens > 0 ? (hit_from_disk ? "ssd" : "ddr5") : "miss");
        timing["decode_tok_per_s"] = sres.tok_per_s;
        timing["mean_accept"] = sres.mean_accept;

        if (stream) {
            if (client_alive) {
                json::Object empty_delta;
                json::Value usage_val{usage};
                json::Value timing_val{timing};
                (void)send_sse_event(fd, build_sse_chunk(req_id, created, cfg_.model_id, empty_delta, finish_reason, &usage_val, &timing_val));
                (void)send_all(fd, "data: [DONE]\n\n", 14);
            }
        } else {
            json::Object msg;
            msg["role"] = "assistant";
            msg["content"] = full_content.empty() ? json::Value{nullptr} : json::Value{full_content};
            if (!full_reasoning.empty()) msg["reasoning_content"] = full_reasoning;
            if (!all_tool_calls.empty()) msg["tool_calls"] = tool_calls_to_json(all_tool_calls, false);

            json::Object choice;
            choice["index"] = int64_t(0);
            choice["message"] = std::move(msg);
            choice["finish_reason"] = finish_reason;

            json::Object resp;
            resp["id"] = req_id;
            resp["object"] = "chat.completion";
            resp["created"] = created;
            resp["model"] = cfg_.model_id;
            resp["choices"] = json::Array{json::Value{std::move(choice)}};
            resp["usage"] = std::move(usage);
            resp["timings"] = std::move(timing);
            send_json_response(fd, 200, "OK", json::dump(resp));
        }

        shutdown(fd, SHUT_WR);

        PrefixCache::DiskPersistTask disk_task;
        const bool persist_prefill = !prefill_disk_task.empty() && (!ended_with_stop || !full_reasoning.empty());
        try {
            const int committed = engine_.committed_len();
            std::vector<int32_t> committed_tokens = rendered.tokens;
            const size_t n_gen_committed = (sres.tokens.size() >= 1) ? (sres.tokens.size() - 1) : 0;
            committed_tokens.insert(committed_tokens.end(), sres.tokens.begin(), sres.tokens.begin() + n_gen_committed);
            if (static_cast<int>(committed_tokens.size()) == committed) {
                if (ended_with_stop && (committed >= PrefixCache::kBlockTokens || !full_spans.empty())) {
                    const bool new_full_blocks = (committed / PrefixCache::kBlockTokens) > (prompt_len / PrefixCache::kBlockTokens);
                    const bool persist_end_blks = !persist_prefill || new_full_blocks;
                    (void)prefix_cache_.stage_save_state(
                        engine_, committed_tokens, full_spans, true, true, persist_end_blks, &disk_task);
                }
                vram_state_.tokens = std::move(committed_tokens);
                vram_state_.spans_meta.clear();
                for (const auto& sp : full_spans) {
                    vram_state_.spans_meta.push_back(ImageSpan{sp.token_offset, sp.n_tokens, nullptr, sp.digest_lo, sp.digest_hi});
                }
                vram_state_.committed_len = committed;
                (void)compute_prefix_hashes(vram_state_.tokens, vram_state_.spans_meta, committed, &vram_state_.full_hash);
            } else {
                vram_state_.clear();
            }
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[Req %lu] Post-response cache save error: %s\n", static_cast<unsigned long>(rid), e.what());
            std::fflush(stderr);
            vram_state_.clear();
        }
        vram_guard.dirty = false;
        lock.unlock();

        if (persist_prefill || (!prefill_disk_task.empty() && disk_task.empty())) {
            try {
                prefix_cache_.persist_staged(std::move(prefill_disk_task));
            } catch (const std::exception& e) {
                std::fprintf(stderr, "[Req %lu] Post-response SSD prefill persist error: %s\n", static_cast<unsigned long>(rid), e.what());
                std::fflush(stderr);
            }
        }
        if (!disk_task.empty()) {
            try {
                prefix_cache_.persist_staged(std::move(disk_task));
            } catch (const std::exception& e) {
                std::fprintf(stderr, "[Req %lu] Post-response SSD persist error: %s\n", static_cast<unsigned long>(rid), e.what());
                std::fflush(stderr);
            }
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[Req %lu] GPU/decode error: %s\n", static_cast<unsigned long>(rid), e.what());
        std::fflush(stderr);
        if (!sse_started) {
            send_err(500, "Internal Server Error", std::string("Inference error: ") + e.what());
        } else if (client_alive) {
            json::Object err;
            json::Object inner;
            inner["message"] = std::string("Inference error: ") + e.what();
            err["error"] = std::move(inner);
            (void)send_sse_event(fd, json::dump(err));
            (void)send_all(fd, "data: [DONE]\n\n", 14);
        }
    }
}

}
