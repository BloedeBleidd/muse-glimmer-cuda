#include "tokenizer.hpp"

#define PCRE2_CODE_UNIT_WIDTH 8
#include <pcre2.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <queue>
#include <sstream>
#include <stdexcept>

namespace mge {

namespace {

void append_utf8_cp(std::string& out, uint32_t cp) {
    if (cp <= 0x7Fu) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
        out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

uint32_t next_utf8_cp(std::string_view s, size_t& pos) {
    unsigned char b0 = static_cast<unsigned char>(s[pos]);
    if (b0 < 0x80u) {
        ++pos;
        return b0;
    }
    if ((b0 & 0xE0u) == 0xC0u && pos + 1 < s.size()) {
        uint32_t cp = ((b0 & 0x1Fu) << 6) | (static_cast<unsigned char>(s[pos + 1]) & 0x3Fu);
        pos += 2;
        return cp;
    }
    if ((b0 & 0xF0u) == 0xE0u && pos + 2 < s.size()) {
        uint32_t cp = ((b0 & 0x0Fu) << 12) |
                      ((static_cast<unsigned char>(s[pos + 1]) & 0x3Fu) << 6) |
                      (static_cast<unsigned char>(s[pos + 2]) & 0x3Fu);
        pos += 3;
        return cp;
    }
    if ((b0 & 0xF8u) == 0xF0u && pos + 3 < s.size()) {
        uint32_t cp = ((b0 & 0x07u) << 18) |
                      ((static_cast<unsigned char>(s[pos + 1]) & 0x3Fu) << 12) |
                      ((static_cast<unsigned char>(s[pos + 2]) & 0x3Fu) << 6) |
                      (static_cast<unsigned char>(s[pos + 3]) & 0x3Fu);
        pos += 4;
        return cp;
    }
    ++pos;
    return b0;
}

class FastJsonReader {
public:
    explicit FastJsonReader(const std::string& data) : s_(data.data()), len_(data.size()) {}

    void skip_ws() {
        while (pos_ < len_) {
            char c = s_[pos_];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') ++pos_;
            else break;
        }
    }
    char peek() {
        skip_ws();
        if (pos_ >= len_) throw std::runtime_error("tokenizer.json: unexpected EOF");
        return s_[pos_];
    }
    char get() {
        char c = peek();
        ++pos_;
        return c;
    }
    void expect(char expected) {
        char c = get();
        if (c != expected) {
            throw std::runtime_error(std::string("tokenizer.json: expected '") + expected + "' got '" + c + "' at " + std::to_string(pos_));
        }
    }
    uint32_t parse_hex4() {
        if (pos_ + 4 > len_) throw std::runtime_error("tokenizer.json: bad \\u escape");
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            char c = s_[pos_++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(c - 'A' + 10);
            else throw std::runtime_error("tokenizer.json: bad hex char");
        }
        return v;
    }
    std::string parse_string() {
        expect('"');
        std::string out;
        while (pos_ < len_) {
            char c = s_[pos_++];
            if (c == '"') return out;
            if (c == '\\') {
                if (pos_ >= len_) throw std::runtime_error("tokenizer.json: truncated escape");
                char e = s_[pos_++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = parse_hex4();
                        if (cp >= 0xD800u && cp <= 0xDBFFu && pos_ + 6 <= len_ && s_[pos_] == '\\' && s_[pos_ + 1] == 'u') {
                            pos_ += 2;
                            uint32_t lo = parse_hex4();
                            cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                        }
                        append_utf8_cp(out, cp);
                        break;
                    }
                    default: throw std::runtime_error("tokenizer.json: unknown escape");
                }
            } else {
                out.push_back(c);
            }
        }
        throw std::runtime_error("tokenizer.json: unterminated string");
    }
    int64_t parse_int() {
        skip_ws();
        bool neg = false;
        if (pos_ < len_ && s_[pos_] == '-') { neg = true; ++pos_; }
        int64_t v = 0;
        while (pos_ < len_ && s_[pos_] >= '0' && s_[pos_] <= '9') {
            v = v * 10 + (s_[pos_++] - '0');
        }
        return neg ? -v : v;
    }
    bool parse_bool() {
        char c = peek();
        if (c == 't' && pos_ + 4 <= len_ && std::memcmp(s_ + pos_, "true", 4) == 0) { pos_ += 4; return true; }
        if (c == 'f' && pos_ + 5 <= len_ && std::memcmp(s_ + pos_, "false", 5) == 0) { pos_ += 5; return false; }
        throw std::runtime_error("tokenizer.json: expected bool");
    }
    void skip_string_fast() {
        expect('"');
        while (pos_ < len_) {
            char c = s_[pos_++];
            if (c == '\\') { ++pos_; continue; }
            if (c == '"') return;
        }
        throw std::runtime_error("tokenizer.json: unterminated string in skip");
    }
    void skip_value() {
        char c = peek();
        if (c == '"') {
            skip_string_fast();
        } else if (c == '{') {
            ++pos_;
            if (peek() == '}') { ++pos_; return; }
            while (true) {
                skip_string_fast();
                expect(':');
                skip_value();
                char d = get();
                if (d == '}') return;
                if (d != ',') throw std::runtime_error("tokenizer.json: expected , or }");
            }
        } else if (c == '[') {
            ++pos_;
            if (peek() == ']') { ++pos_; return; }
            while (true) {
                skip_value();
                char d = get();
                if (d == ']') return;
                if (d != ',') throw std::runtime_error("tokenizer.json: expected , or ]");
            }
        } else {
            while (pos_ < len_) {
                char x = s_[pos_];
                if (x == ',' || x == '}' || x == ']' || x == ' ' || x == '\t' || x == '\r' || x == '\n') break;
                ++pos_;
            }
        }
    }

private:
    const char* s_;
    size_t len_;
    size_t pos_ = 0;
};

inline uint64_t pair_key(int32_t a, int32_t b) {
    return (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) | static_cast<uint32_t>(b);
}

size_t utf8_lead_len(unsigned char b) {
    if ((b & 0x80u) == 0x00u) return 1;
    if ((b & 0xE0u) == 0xC0u) return 2;
    if ((b & 0xF0u) == 0xE0u) return 3;
    if ((b & 0xF8u) == 0xF0u) return 4;
    return 1;
}

size_t valid_utf8_seq_len(const unsigned char* p, size_t rem) {
    if (rem == 0) return 0;
    const unsigned char c = p[0];
    if (c < 0x80u) return 1;
    if ((c & 0xE0u) == 0xC0u) {
        if (rem >= 2 && c >= 0xC2u && (p[1] & 0xC0u) == 0x80u) return 2;
        return 0;
    }
    if ((c & 0xF0u) == 0xE0u) {
        if (rem >= 3 && (p[1] & 0xC0u) == 0x80u && (p[2] & 0xC0u) == 0x80u) {
            if (c == 0xE0u && p[1] < 0xA0u) return 0;
            if (c == 0xEDu && p[1] >= 0xA0u) return 0;
            return 3;
        }
        return 0;
    }
    if ((c & 0xF8u) == 0xF0u) {
        if (rem >= 4 && (p[1] & 0xC0u) == 0x80u && (p[2] & 0xC0u) == 0x80u && (p[3] & 0xC0u) == 0x80u) {
            if (c == 0xF0u && p[1] < 0x90u) return 0;
            if (c > 0xF4u || (c == 0xF4u && p[1] >= 0x90u)) return 0;
            return 4;
        }
        return 0;
    }
    return 0;
}

bool is_valid_utf8(std::string_view s) {
    const unsigned char* p = reinterpret_cast<const unsigned char*>(s.data());
    size_t i = 0, n = s.size();
    while (i < n) {
        const size_t step = valid_utf8_seq_len(p + i, n - i);
        if (step == 0) return false;
        i += step;
    }
    return true;
}

}

void Tokenizer::init_byte_level_tables() {
    bool is_direct[256]{};
    for (int b = '!'; b <= '~'; ++b) is_direct[b] = true;
    for (int b = 0xA1; b <= 0xAC; ++b) is_direct[b] = true;
    for (int b = 0xAE; b <= 0xFF; ++b) is_direct[b] = true;

    uint32_t extra = 0;
    for (int b = 0; b < 256; ++b) {
        uint32_t cp = is_direct[b] ? static_cast<uint32_t>(b) : (256u + extra++);
        byte_to_utf8_[b].clear();
        append_utf8_cp(byte_to_utf8_[b], cp);
        cp_to_byte_[cp] = static_cast<unsigned char>(b);
    }
}

std::string Tokenizer::decode_byte_level_to_raw(std::string_view bl) const {
    std::string raw;
    raw.reserve(bl.size());
    size_t pos = 0;
    while (pos < bl.size()) {
        uint32_t cp = next_utf8_cp(bl, pos);
        auto it = cp_to_byte_.find(cp);
        if (it == cp_to_byte_.end()) {
            throw std::runtime_error("tokenizer.json: unexpected codepoint in ByteLevel vocab: " + std::to_string(cp));
        }
        raw.push_back(static_cast<char>(it->second));
    }
    return raw;
}

void Tokenizer::encode_raw_to_byte_level_into(std::string_view raw, std::string& out) const {
    out.clear();
    if (out.capacity() < raw.size() * 2) out.reserve(raw.size() * 2);
    for (unsigned char b : raw) {
        out += byte_to_utf8_[b];
    }
}

void Tokenizer::insert_special_trie(std::string_view s, int32_t id) {
    if (!s.empty()) {
        special_first_byte_[static_cast<unsigned char>(s[0])] = true;
    }
    int cur = 0;
    for (unsigned char c : s) {
        auto it = special_trie_[cur].next.find(c);
        if (it == special_trie_[cur].next.end()) {
            int nxt = static_cast<int>(special_trie_.size());
            special_trie_[cur].next[c] = nxt;
            special_trie_.emplace_back();
            cur = nxt;
        } else {
            cur = it->second;
        }
    }
    special_trie_[cur].token_id = id;
}

Tokenizer::Tokenizer(const std::string& tokenizer_json_path) {
    init_byte_level_tables();
    special_trie_.emplace_back();

    std::ifstream ifs(tokenizer_json_path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        throw std::runtime_error("Failed to open tokenizer.json: " + tokenizer_json_path);
    }
    std::streamsize sz = ifs.tellg();
    ifs.seekg(0);
    std::string data(static_cast<size_t>(sz), '\0');
    if (!ifs.read(data.data(), sz)) {
        throw std::runtime_error("Failed to read tokenizer.json");
    }

    FastJsonReader r(data);
    std::string regex_pattern;
    std::vector<std::pair<std::string, std::string>> raw_merges;

    r.expect('{');
    if (r.peek() != '}') {
        while (true) {
            std::string key = r.parse_string();
            r.expect(':');
            if (key == "added_tokens") {
                r.expect('[');
                if (r.peek() != ']') {
                    while (true) {
                        int32_t tid = -1;
                        std::string content;
                        r.expect('{');
                        if (r.peek() != '}') {
                            while (true) {
                                std::string ak = r.parse_string();
                                r.expect(':');
                                if (ak == "id") tid = static_cast<int32_t>(r.parse_int());
                                else if (ak == "content") content = r.parse_string();
                                else r.skip_value();
                                char d = r.get();
                                if (d == '}') break;
                                if (d != ',') throw std::runtime_error("tokenizer.json: bad added_token obj");
                            }
                        }
                        if (tid >= 0 && !content.empty()) {
                            special_to_id_[content] = tid;
                            if (tid >= 200000) {
                                size_t idx = static_cast<size_t>(tid - 200000);
                                if (idx >= special_str_.size()) special_str_.resize(idx + 1);
                                special_str_[idx] = content;
                            }
                            insert_special_trie(content, tid);
                        }
                        char d = r.get();
                        if (d == ']') break;
                        if (d != ',') throw std::runtime_error("tokenizer.json: bad added_tokens array");
                    }
                } else {
                    r.get();
                }
            } else if (key == "pre_tokenizer") {
                r.expect('{');
                if (r.peek() != '}') {
                    while (true) {
                        std::string pk = r.parse_string();
                        r.expect(':');
                        if (pk == "pretokenizers") {
                            r.expect('[');
                            if (r.peek() != ']') {
                                while (true) {
                                    r.expect('{');
                                    if (r.peek() != '}') {
                                        while (true) {
                                            std::string spk = r.parse_string();
                                            r.expect(':');
                                            if (spk == "pattern") {
                                                r.expect('{');
                                                if (r.peek() != '}') {
                                                    while (true) {
                                                        std::string patk = r.parse_string();
                                                        r.expect(':');
                                                        if (patk == "Regex") regex_pattern = r.parse_string();
                                                        else r.skip_value();
                                                        char d3 = r.get();
                                                        if (d3 == '}') break;
                                                    }
                                                } else r.get();
                                            } else {
                                                r.skip_value();
                                            }
                                            char d2 = r.get();
                                            if (d2 == '}') break;
                                        }
                                    } else r.get();
                                    char d1 = r.get();
                                    if (d1 == ']') break;
                                }
                            } else r.get();
                        } else {
                            r.skip_value();
                        }
                        char d = r.get();
                        if (d == '}') break;
                    }
                } else r.get();
            } else if (key == "model") {
                r.expect('{');
                if (r.peek() != '}') {
                    while (true) {
                        std::string mk = r.parse_string();
                        r.expect(':');
                        if (mk == "ignore_merges") {
                            ignore_merges_ = r.parse_bool();
                        } else if (mk == "vocab") {
                            vocab_to_id_.reserve(220000);
                            r.expect('{');
                            if (r.peek() != '}') {
                                while (true) {
                                    std::string tok = r.parse_string();
                                    r.expect(':');
                                    int32_t id = static_cast<int32_t>(r.parse_int());
                                    if (static_cast<size_t>(id) >= id_to_bytes_.size()) {
                                        id_to_bytes_.resize(static_cast<size_t>(id) + 1);
                                    }
                                    id_to_bytes_[id] = decode_byte_level_to_raw(tok);
                                    vocab_to_id_.emplace(std::move(tok), id);
                                    char d = r.get();
                                    if (d == '}') break;
                                    if (d != ',') throw std::runtime_error("tokenizer.json: bad vocab");
                                }
                            } else r.get();
                        } else if (mk == "merges") {
                            raw_merges.reserve(450000);
                            r.expect('[');
                            if (r.peek() != ']') {
                                while (true) {
                                    if (r.peek() == '[') {
                                        r.get();
                                        std::string a = r.parse_string();
                                        r.expect(',');
                                        std::string b = r.parse_string();
                                        r.expect(']');
                                        raw_merges.emplace_back(std::move(a), std::move(b));
                                    } else {
                                        std::string ab = r.parse_string();
                                        size_t sp = ab.find(' ');
                                        if (sp == std::string::npos) throw std::runtime_error("tokenizer.json: bad merge string");
                                        raw_merges.emplace_back(ab.substr(0, sp), ab.substr(sp + 1));
                                    }
                                    char d = r.get();
                                    if (d == ']') break;
                                    if (d != ',') throw std::runtime_error("tokenizer.json: bad merges array");
                                }
                            } else r.get();
                        } else {
                            r.skip_value();
                        }
                        char d = r.get();
                        if (d == '}') break;
                        if (d != ',') throw std::runtime_error("tokenizer.json: bad model obj");
                    }
                } else r.get();
            } else {
                r.skip_value();
            }
            char d = r.get();
            if (d == '}') break;
            if (d != ',') throw std::runtime_error("tokenizer.json: bad root obj");
        }
    }

    if (regex_pattern.empty()) {
        throw std::runtime_error("tokenizer.json: pre_tokenizer regex missing");
    }

    for (int b = 0; b < 256; ++b) {
        auto it = vocab_to_id_.find(byte_to_utf8_[b]);
        if (it == vocab_to_id_.end()) {
            throw std::runtime_error("tokenizer.json: missing single-byte token for byte " + std::to_string(b));
        }
        byte_to_id_[b] = it->second;
    }

    merges_.reserve(raw_merges.size() * 2);
    for (uint32_t rank = 0; rank < static_cast<uint32_t>(raw_merges.size()); ++rank) {
        const auto& [sa, sb] = raw_merges[rank];
        auto ita = vocab_to_id_.find(sa);
        auto itb = vocab_to_id_.find(sb);
        if (ita == vocab_to_id_.end() || itb == vocab_to_id_.end()) continue;
        std::string merged = sa;
        merged += sb;
        auto itm = vocab_to_id_.find(merged);
        if (itm == vocab_to_id_.end()) continue;
        merges_.emplace(pair_key(ita->second, itb->second), MergeInfo{rank, itm->second});
    }

    if (auto it = special_to_id_.find("<|begin_of_text|>"); it != special_to_id_.end()) bos_id_ = it->second;
    if (auto it = special_to_id_.find("<|end_of_text|>"); it != special_to_id_.end()) eos_id_ = it->second;

    int errcode = 0;
    PCRE2_SIZE erroffset = 0;
    pcre2_code* re = pcre2_compile(
        reinterpret_cast<PCRE2_SPTR>(regex_pattern.c_str()),
        regex_pattern.size(),
        PCRE2_UTF | PCRE2_UCP,
        &errcode, &erroffset, nullptr);
    if (!re) {
        PCRE2_UCHAR msg[256];
        pcre2_get_error_message(errcode, msg, sizeof(msg));
        throw std::runtime_error(std::string("PCRE2 compile failed: ") + reinterpret_cast<const char*>(msg));
    }
    pcre2_jit_compile(re, PCRE2_JIT_COMPLETE);
    PCRE2_SIZE jit_sz = 0;
    re_jit_ok_ = (pcre2_pattern_info(re, PCRE2_INFO_JITSIZE, &jit_sz) == 0 && jit_sz > 0);
    re_code_ = re;
    build_raw_vocab_map();
}

void Tokenizer::build_raw_vocab_map() {
    size_t cap = 1024;
    const size_t need = id_to_bytes_.size() * 2 + 16;
    while (cap < need) cap <<= 1;
    raw_vocab_slots_.assign(cap, RawVocabSlot{});
    raw_vocab_mask_ = cap - 1;
    auto hash_sv = [](std::string_view sv) noexcept -> size_t {
        uint64_t h = 14695981039346656037ull;
        for (unsigned char c : sv) {
            h ^= c;
            h *= 1099511628211ull;
        }
        h ^= h >> 33;
        h *= 0xff51afd7ed558ccdull;
        h ^= h >> 33;
        return static_cast<size_t>(h);
    };
    for (int32_t id = 0; id < static_cast<int32_t>(id_to_bytes_.size()); ++id) {
        const std::string_view key = id_to_bytes_[id];
        if (key.empty()) continue;
        size_t slot = hash_sv(key) & raw_vocab_mask_;
        while (raw_vocab_slots_[slot].id >= 0) {
            if (raw_vocab_slots_[slot].key == key) break;
            slot = (slot + 1) & raw_vocab_mask_;
        }
        if (raw_vocab_slots_[slot].id < 0) {
            raw_vocab_slots_[slot] = RawVocabSlot{key, id};
        }
    }
}

int32_t Tokenizer::find_raw_vocab(std::string_view raw) const noexcept {
    if (raw_vocab_slots_.empty() || raw.empty()) return -1;
    uint64_t h = 14695981039346656037ull;
    for (unsigned char c : raw) {
        h ^= c;
        h *= 1099511628211ull;
    }
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdull;
    h ^= h >> 33;
    size_t slot = static_cast<size_t>(h) & raw_vocab_mask_;
    while (true) {
        const RawVocabSlot& s = raw_vocab_slots_[slot];
        if (s.id < 0) return -1;
        if (s.key == raw) return s.id;
        slot = (slot + 1) & raw_vocab_mask_;
    }
}

Tokenizer::~Tokenizer() {
    if (re_code_) {
        pcre2_code_free(static_cast<pcre2_code*>(re_code_));
        re_code_ = nullptr;
    }
}

void Tokenizer::bpe_encode_piece(std::string_view byte_level_piece, std::string_view raw_piece, std::vector<int32_t>& out) const {
    if (ignore_merges_) {
        auto it = vocab_to_id_.find(byte_level_piece);
        if (it != vocab_to_id_.end()) {
            out.push_back(it->second);
            return;
        }
    }
    const size_t n = raw_piece.size();
    if (n == 0) return;
    if (n == 1) {
        out.push_back(byte_to_id_[static_cast<unsigned char>(raw_piece[0])]);
        return;
    }

    if (n <= 32) {
        int32_t ids[32];
        for (size_t i = 0; i < n; ++i) ids[i] = byte_to_id_[static_cast<unsigned char>(raw_piece[i])];
        size_t len = n;
        while (len > 1) {
            uint32_t best_rank = std::numeric_limits<uint32_t>::max();
            int32_t best_id = -1;
            size_t best_pos = 0;
            for (size_t i = 0; i + 1 < len; ++i) {
                auto it = merges_.find(pair_key(ids[i], ids[i + 1]));
                if (it != merges_.end() && it->second.rank < best_rank) {
                    best_rank = it->second.rank;
                    best_id = it->second.merged_id;
                    best_pos = i;
                }
            }
            if (best_id < 0) break;
            ids[best_pos] = best_id;
            for (size_t i = best_pos + 1; i + 1 < len; ++i) ids[i] = ids[i + 1];
            --len;
        }
        for (size_t i = 0; i < len; ++i) out.push_back(ids[i]);
        return;
    }

    struct Node {
        int32_t id;
        int prev;
        int next;
        bool alive;
    };
    struct Cand {
        uint32_t rank;
        int left;
        int right;
        int32_t left_id;
        int32_t right_id;
        int32_t merged_id;
        bool operator>(const Cand& o) const {
            if (rank != o.rank) return rank > o.rank;
            return left > o.left;
        }
    };

    std::vector<Node> nodes(n);
    for (size_t i = 0; i < n; ++i) {
        nodes[i] = Node{
            byte_to_id_[static_cast<unsigned char>(raw_piece[i])],
            static_cast<int>(i) - 1,
            (i + 1 < n) ? static_cast<int>(i) + 1 : -1,
            true
        };
    }

    std::priority_queue<Cand, std::vector<Cand>, std::greater<Cand>> pq;
    auto push_pair = [&](int l, int r) {
        if (l < 0 || r < 0 || !nodes[l].alive || !nodes[r].alive) return;
        auto it = merges_.find(pair_key(nodes[l].id, nodes[r].id));
        if (it != merges_.end()) {
            pq.push(Cand{it->second.rank, l, r, nodes[l].id, nodes[r].id, it->second.merged_id});
        }
    };

    for (int i = 0; i + 1 < static_cast<int>(n); ++i) {
        push_pair(i, i + 1);
    }

    while (!pq.empty()) {
        Cand c = pq.top();
        pq.pop();
        if (!nodes[c.left].alive || !nodes[c.right].alive) continue;
        if (nodes[c.left].next != c.right) continue;
        if (nodes[c.left].id != c.left_id || nodes[c.right].id != c.right_id) continue;

        nodes[c.left].id = c.merged_id;
        nodes[c.right].alive = false;
        int nxt = nodes[c.right].next;
        nodes[c.left].next = nxt;
        if (nxt >= 0) nodes[nxt].prev = c.left;

        push_pair(nodes[c.left].prev, c.left);
        push_pair(c.left, nxt);
    }

    for (int cur = 0; cur >= 0; cur = nodes[cur].next) {
        out.push_back(nodes[cur].id);
    }
}

void Tokenizer::encode_plain_span(std::string_view span, std::vector<int32_t>& out) const {
    if (span.empty()) return;
    auto* re = static_cast<pcre2_code*>(re_code_);
    struct MatchDataDeleter {
        void operator()(pcre2_match_data* p) const noexcept {
            if (p) pcre2_match_data_free(p);
        }
    };
    struct MatchCtxDeleter {
        void operator()(pcre2_match_context* p) const noexcept {
            if (p) pcre2_match_context_free(p);
        }
    };
    std::unique_ptr<pcre2_match_data, MatchDataDeleter> md(pcre2_match_data_create_from_pattern(re, nullptr));
    if (!md) {
        throw std::runtime_error("PCRE2 failed to allocate match_data");
    }
    std::unique_ptr<pcre2_match_context, MatchCtxDeleter> mctx;
    if (re_jit_ok_) {
        struct JitStackHolder {
            pcre2_jit_stack* stack = nullptr;
            JitStackHolder() : stack(pcre2_jit_stack_create(32 * 1024, 1024 * 1024, nullptr)) {}
            ~JitStackHolder() {
                if (stack) pcre2_jit_stack_free(stack);
            }
        };
        thread_local JitStackHolder tl_stack;
        mctx.reset(pcre2_match_context_create(nullptr));
        if (mctx && tl_stack.stack) {
            pcre2_jit_stack_assign(mctx.get(), nullptr, tl_stack.stack);
        }
    }
    std::string bl;
    bl.reserve(64);
    auto emit_piece = [&](std::string_view piece) {
        if (ignore_merges_) {
            const int32_t hit = find_raw_vocab(piece);
            if (hit >= 0) {
                out.push_back(hit);
                return;
            }
        }
        encode_raw_to_byte_level_into(piece, bl);
        bpe_encode_piece(bl, piece, out);
    };

    const bool use_jit = (re_jit_ok_ && mctx != nullptr);
    auto run_valid_chunk = [&](std::string_view chunk) {
        if (chunk.empty()) return;
        PCRE2_SIZE start = 0;
        const PCRE2_SIZE total = chunk.size();
        auto subject = reinterpret_cast<PCRE2_SPTR>(chunk.data());
        while (start < total) {
            int rc = use_jit
                ? pcre2_jit_match(re, subject, total, start, PCRE2_NO_UTF_CHECK, md.get(), mctx.get())
                : pcre2_match(re, subject, total, start, PCRE2_NO_UTF_CHECK, md.get(), nullptr);
            if (rc == PCRE2_ERROR_NOMATCH) {
                emit_piece(chunk.substr(start));
                break;
            }
            if (rc < 0) {
                throw std::runtime_error("PCRE2 match error: " + std::to_string(rc));
            }
            PCRE2_SIZE* ovec = pcre2_get_ovector_pointer(md.get());
            PCRE2_SIZE ms = ovec[0];
            PCRE2_SIZE me = ovec[1];
            if (ms > start) {
                emit_piece(chunk.substr(start, ms - start));
            }
            if (me > ms) {
                emit_piece(chunk.substr(ms, me - ms));
            }
            if (me == start) {
                size_t adv = utf8_lead_len(static_cast<unsigned char>(chunk[start]));
                start = std::min(total, start + adv);
            } else {
                start = me;
            }
        }
    };

    if (is_valid_utf8(span)) {
        run_valid_chunk(span);
    } else {
        const unsigned char* p = reinterpret_cast<const unsigned char*>(span.data());
        const size_t n = span.size();
        size_t i = 0;
        size_t valid_start = 0;
        while (i < n) {
            const size_t step = valid_utf8_seq_len(p + i, n - i);
            if (step > 0) {
                i += step;
            } else {
                if (i > valid_start) {
                    run_valid_chunk(span.substr(valid_start, i - valid_start));
                }
                emit_piece(span.substr(i, 1));
                ++i;
                valid_start = i;
            }
        }
        if (n > valid_start) {
            run_valid_chunk(span.substr(valid_start, n - valid_start));
        }
    }
}

std::vector<int32_t> Tokenizer::encode(std::string_view text, bool add_bos, bool parse_special) const {
    std::vector<int32_t> out;
    if (add_bos) out.push_back(bos_id_);
    if (text.empty()) return out;

    if (!parse_special) {
        encode_plain_span(text, out);
        return out;
    }

    size_t pos = 0;
    size_t plain_start = 0;
    while (pos < text.size()) {
        if (special_first_byte_[static_cast<unsigned char>(text[pos])]) {
            int node = 0;
            size_t j = pos;
            int32_t matched_id = -1;
            size_t matched_end = pos;
            while (j < text.size()) {
                auto it = special_trie_[node].next.find(static_cast<unsigned char>(text[j]));
                if (it == special_trie_[node].next.end()) break;
                node = it->second;
                ++j;
                if (special_trie_[node].token_id >= 0) {
                    matched_id = special_trie_[node].token_id;
                    matched_end = j;
                }
            }
            if (matched_id >= 0) {
                if (pos > plain_start) {
                    encode_plain_span(text.substr(plain_start, pos - plain_start), out);
                }
                out.push_back(matched_id);
                pos = matched_end;
                plain_start = pos;
                continue;
            }
        }
        ++pos;
    }
    if (plain_start < text.size()) {
        encode_plain_span(text.substr(plain_start), out);
    }
    return out;
}

std::string_view Tokenizer::token_bytes(int32_t id) const {
    if (id >= 0 && static_cast<size_t>(id) < id_to_bytes_.size()) {
        return id_to_bytes_[id];
    }
    return {};
}

std::string Tokenizer::decode(const std::vector<int32_t>& ids, bool skip_special) const {
    std::string out;
    for (int32_t id : ids) {
        if (id >= 0 && static_cast<size_t>(id) < id_to_bytes_.size()) {
            out += id_to_bytes_[id];
        } else if (!skip_special && id >= 200000) {
            size_t idx = static_cast<size_t>(id - 200000);
            if (idx < special_str_.size()) out += special_str_[idx];
        }
    }
    return out;
}

int32_t Tokenizer::token_to_id(std::string_view tok) const {
    auto sit = special_to_id_.find(tok);
    if (sit != special_to_id_.end()) return sit->second;
    auto vit = vocab_to_id_.find(tok);
    if (vit != vocab_to_id_.end()) return vit->second;
    return -1;
}

}
