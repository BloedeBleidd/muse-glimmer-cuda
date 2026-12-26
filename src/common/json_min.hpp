#pragma once

#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace mge::json {

struct Value;
using Array = std::vector<Value>;
using Object = std::map<std::string, Value>;

struct Value {
    using Storage = std::variant<std::nullptr_t, bool, double, int64_t, std::string, Array, Object>;
    Storage data = nullptr;

    Value() = default;
    Value(std::nullptr_t) : data(nullptr) {}
    Value(bool b) : data(b) {}
    Value(int v) : data(static_cast<int64_t>(v)) {}
    Value(int64_t v) : data(v) {}
    Value(double v) : data(v) {}
    Value(const char* s) : data(std::string(s)) {}
    Value(std::string s) : data(std::move(s)) {}
    Value(Array a) : data(std::move(a)) {}
    Value(Object o) : data(std::move(o)) {}

    bool is_null() const { return std::holds_alternative<std::nullptr_t>(data); }
    bool is_bool() const { return std::holds_alternative<bool>(data); }
    bool is_int() const { return std::holds_alternative<int64_t>(data); }
    bool is_double() const { return std::holds_alternative<double>(data); }
    bool is_number() const { return is_int() || is_double(); }
    bool is_string() const { return std::holds_alternative<std::string>(data); }
    bool is_array() const { return std::holds_alternative<Array>(data); }
    bool is_object() const { return std::holds_alternative<Object>(data); }

    bool as_bool() const {
        if (!is_bool()) throw std::runtime_error("JSON value is not bool");
        return std::get<bool>(data);
    }
    int64_t as_i64() const {
        if (is_int()) return std::get<int64_t>(data);
        if (is_double()) return static_cast<int64_t>(std::get<double>(data));
        throw std::runtime_error("JSON value is not number");
    }
    double as_double() const {
        if (is_double()) return std::get<double>(data);
        if (is_int()) return static_cast<double>(std::get<int64_t>(data));
        throw std::runtime_error("JSON value is not number");
    }
    const std::string& as_string() const {
        if (!is_string()) throw std::runtime_error("JSON value is not string");
        return std::get<std::string>(data);
    }
    const Array& as_array() const {
        if (!is_array()) throw std::runtime_error("JSON value is not array");
        return std::get<Array>(data);
    }
    const Object& as_object() const {
        if (!is_object()) throw std::runtime_error("JSON value is not object");
        return std::get<Object>(data);
    }

    bool contains(const std::string& key) const {
        return is_object() && std::get<Object>(data).count(key) != 0;
    }
    const Value& at(const std::string& key) const {
        const auto& obj = as_object();
        auto it = obj.find(key);
        if (it == obj.end()) throw std::runtime_error("JSON key not found: " + key);
        return it->second;
    }
};

class Parser {
public:
    explicit Parser(std::string_view input) : s_(input) {}

    Value parse() {
        skip_ws();
        Value v = parse_value();
        skip_ws();
        if (pos_ != s_.size()) {
            throw std::runtime_error("Trailing characters in JSON at offset " + std::to_string(pos_));
        }
        return v;
    }

private:
    static constexpr int kMaxDepth = 128;
    std::string_view s_;
    size_t pos_ = 0;
    int depth_ = 0;

    void skip_ws() {
        while (pos_ < s_.size() && (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\r' || s_[pos_] == '\n')) {
            ++pos_;
        }
    }

    char peek() const {
        if (pos_ >= s_.size()) throw std::runtime_error("Unexpected end of JSON");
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
            throw std::runtime_error(std::string("Expected '") + expected + "' got '" + c + "' at " + std::to_string(pos_));
        }
    }

    Value parse_value() {
        skip_ws();
        char c = peek();
        if (c == '{') return parse_object();
        if (c == '[') return parse_array();
        if (c == '"') return Value{parse_string()};
        if (c == 't') { consume("true"); return Value{true}; }
        if (c == 'f') { consume("false"); return Value{false}; }
        if (c == 'n') { consume("null"); return Value{nullptr}; }
        if (c == '-' || (c >= '0' && c <= '9')) return parse_number();
        throw std::runtime_error(std::string("Unexpected JSON char '") + c + "' at " + std::to_string(pos_));
    }

    void consume(std::string_view lit) {
        if (s_.substr(pos_, lit.size()) != lit) {
            throw std::runtime_error("Invalid JSON literal at " + std::to_string(pos_));
        }
        pos_ += lit.size();
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp <= 0x7F) {
            out.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FF) {
            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp <= 0xFFFF) {
            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
            out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
    }

    uint32_t parse_hex4() {
        uint32_t val = 0;
        for (int i = 0; i < 4; ++i) {
            char c = get();
            val <<= 4;
            if (c >= '0' && c <= '9') val |= static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') val |= static_cast<uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') val |= static_cast<uint32_t>(c - 'A' + 10);
            else throw std::runtime_error("Invalid hex escape in JSON string");
        }
        return val;
    }

    std::string parse_string() {
        expect('"');
        std::string out;
        while (true) {
            char c = get();
            if (c == '"') return out;
            if (c == '\\') {
                char e = get();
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
                        if (cp >= 0xD800 && cp <= 0xDBFF) {
                            if (pos_ + 2 > s_.size() || s_[pos_] != '\\' || s_[pos_ + 1] != 'u') {
                                throw std::runtime_error("Unpaired high UTF-16 surrogate in JSON string");
                            }
                            pos_ += 2;
                            uint32_t lo = parse_hex4();
                            if (lo < 0xDC00 || lo > 0xDFFF) {
                                throw std::runtime_error("Invalid low UTF-16 surrogate in JSON string");
                            }
                            cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                        } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
                            throw std::runtime_error("Unpaired low UTF-16 surrogate in JSON string");
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default: throw std::runtime_error("Invalid JSON escape");
                }
            } else {
                out.push_back(c);
            }
        }
    }

    Value parse_number() {
        size_t start = pos_;
        bool is_float = false;
        if (s_[pos_] == '-') ++pos_;
        if (pos_ >= s_.size()) {
            throw std::runtime_error("Invalid JSON number: expected digit");
        }
        if (s_[pos_] == '0') {
            ++pos_;
            if (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') {
                throw std::runtime_error("Invalid JSON number: leading zero");
            }
        } else if (s_[pos_] >= '1' && s_[pos_] <= '9') {
            while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
        } else {
            throw std::runtime_error("Invalid JSON number: expected digit");
        }
        if (pos_ < s_.size() && s_[pos_] == '.') {
            is_float = true;
            ++pos_;
            if (pos_ >= s_.size() || s_[pos_] < '0' || s_[pos_] > '9') {
                throw std::runtime_error("Invalid JSON number: missing fractional digits");
            }
            while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
        }
        if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
            is_float = true;
            ++pos_;
            if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
            if (pos_ >= s_.size() || s_[pos_] < '0' || s_[pos_] > '9') {
                throw std::runtime_error("Invalid JSON number: missing exponent digits");
            }
            while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
        }
        std::string tok(s_.substr(start, pos_ - start));
        if (!is_float) {
            errno = 0;
            char* end = nullptr;
            long long v = std::strtoll(tok.c_str(), &end, 10);
            if (errno != ERANGE && end == tok.c_str() + tok.size()) {
                return Value{static_cast<int64_t>(v)};
            }
        }
        return Value{std::strtod(tok.c_str(), nullptr)};
    }

    Value parse_array() {
        if (++depth_ > kMaxDepth) {
            throw std::runtime_error("JSON nesting depth exceeds maximum");
        }
        struct DepthGuard {
            int& d;
            ~DepthGuard() { --d; }
        } dg{depth_};
        expect('[');
        Array arr;
        skip_ws();
        if (peek() == ']') { ++pos_; return Value{std::move(arr)}; }
        while (true) {
            arr.push_back(parse_value());
            skip_ws();
            char c = get();
            if (c == ']') return Value{std::move(arr)};
            if (c != ',') throw std::runtime_error("Expected ',' or ']' in JSON array");
        }
    }

    Value parse_object() {
        if (++depth_ > kMaxDepth) {
            throw std::runtime_error("JSON nesting depth exceeds maximum");
        }
        struct DepthGuard {
            int& d;
            ~DepthGuard() { --d; }
        } dg{depth_};
        expect('{');
        Object obj;
        skip_ws();
        if (peek() == '}') { ++pos_; return Value{std::move(obj)}; }
        while (true) {
            skip_ws();
            std::string key = parse_string();
            skip_ws();
            expect(':');
            Value val = parse_value();
            obj.emplace(std::move(key), std::move(val));
            skip_ws();
            char c = get();
            if (c == '}') return Value{std::move(obj)};
            if (c != ',') throw std::runtime_error("Expected ',' or '}' in JSON object");
        }
    }
};

inline Value parse(std::string_view input) {
    return Parser(input).parse();
}

inline Value parse_file(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) throw std::runtime_error("Failed to open JSON file: " + path);
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return parse(oss.str());
}

inline std::string escape_string(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 2);
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    out.push_back('"');
    return out;
}

inline void dump_to(std::string& out, const Value& v) {
    if (v.is_null()) {
        out += "null";
    } else if (v.is_bool()) {
        out += v.as_bool() ? "true" : "false";
    } else if (v.is_int()) {
        out += std::to_string(v.as_i64());
    } else if (v.is_double()) {
        double d = v.as_double();
        if (!std::isfinite(d)) {
            out += "null";
        } else {
            char buf[64];
            std::snprintf(buf, sizeof(buf), "%.17g", d);
            out += buf;
        }
    } else if (v.is_string()) {
        out += escape_string(v.as_string());
    } else if (v.is_array()) {
        out.push_back('[');
        const auto& arr = v.as_array();
        for (size_t i = 0; i < arr.size(); ++i) {
            if (i > 0) out.push_back(',');
            dump_to(out, arr[i]);
        }
        out.push_back(']');
    } else if (v.is_object()) {
        out.push_back('{');
        const auto& obj = v.as_object();
        bool first = true;
        for (const auto& [k, val] : obj) {
            if (!first) out.push_back(',');
            first = false;
            out += escape_string(k);
            out.push_back(':');
            dump_to(out, val);
        }
        out.push_back('}');
    }
}

inline std::string dump(const Value& v) {
    std::string out;
    dump_to(out, v);
    return out;
}

}
