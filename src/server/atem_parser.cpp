#include "atem_parser.hpp"
#include "../common/json_min.hpp"

#include <cctype>
#include <cstdio>

namespace mge {

namespace {

std::string trim_ws(std::string_view sv) {
    size_t b = 0, e = sv.size();
    while (b < e && std::isspace(static_cast<unsigned char>(sv[b]))) ++b;
    while (e > b && std::isspace(static_cast<unsigned char>(sv[e - 1]))) --e;
    return std::string(sv.substr(b, e - b));
}

std::string unescape_xml(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    size_t i = 0;
    while (i < sv.size()) {
        if (sv[i] == '&') {
            if (sv.substr(i).starts_with("&amp;")) { out.push_back('&'); i += 5; continue; }
            if (sv.substr(i).starts_with("&quot;")) { out.push_back('"'); i += 6; continue; }
            if (sv.substr(i).starts_with("&#39;")) { out.push_back('\''); i += 5; continue; }
            if (sv.substr(i).starts_with("&apos;")) { out.push_back('\''); i += 6; continue; }
            if (sv.substr(i).starts_with("&lt;")) { out.push_back('<'); i += 4; continue; }
            if (sv.substr(i).starts_with("&gt;")) { out.push_back('>'); i += 4; continue; }
        }
        out.push_back(sv[i++]);
    }
    return out;
}

std::string serialize_json_string(std::string_view s) {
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

bool looks_like_json_value(std::string_view sv) {
    std::string t = trim_ws(sv);
    if (t.empty()) return false;
    if (t == "true" || t == "false" || t == "null") return true;
    char c = t[0];
    if (c != '{' && c != '[' && c != '-' && !(c >= '0' && c <= '9')) return false;
    try {
        (void)json::parse(t);
        return true;
    } catch (...) {
        return false;
    }
}

size_t utf8_char_len(unsigned char lead) {
    if ((lead & 0x80u) == 0x00u) return 1;
    if ((lead & 0xE0u) == 0xC0u) return 2;
    if ((lead & 0xF0u) == 0xE0u) return 3;
    if ((lead & 0xF8u) == 0xF0u) return 4;
    return 1;
}

}

AtemStreamParser::AtemStreamParser() {
    reset();
}

void AtemStreamParser::reset() {
    state_ = AtemState::IN_HEADER;
    header_buf_.clear();
    recipient_.clear();
    tool_buf_.clear();
    utf8_buf_.clear();
    tool_call_counter_ = 0;
}

std::string AtemStreamParser::decode_utf8_incremental(std::string_view bytes) {
    utf8_buf_.append(bytes.data(), bytes.size());
    std::string out;
    size_t i = 0;
    while (i < utf8_buf_.size()) {
        unsigned char b = static_cast<unsigned char>(utf8_buf_[i]);
        size_t need = utf8_char_len(b);
        if (i + need > utf8_buf_.size()) {
            bool ok_prefix = true;
            for (size_t j = i + 1; j < utf8_buf_.size(); ++j) {
                if ((static_cast<unsigned char>(utf8_buf_[j]) & 0xC0u) != 0x80u) {
                    ok_prefix = false;
                    break;
                }
            }
            if (ok_prefix) break;
            out.append("\xEF\xBF\xBD");
            ++i;
            continue;
        }
        bool valid_cont = true;
        for (size_t j = 1; j < need; ++j) {
            if ((static_cast<unsigned char>(utf8_buf_[i + j]) & 0xC0u) != 0x80u) {
                valid_cont = false;
                break;
            }
        }
        if (!valid_cont) {
            out.append("\xEF\xBF\xBD");
            ++i;
            continue;
        }
        out.append(utf8_buf_.data() + i, need);
        i += need;
    }
    if (i > 0) {
        utf8_buf_.erase(0, i);
    }
    return out;
}

std::string AtemStreamParser::flush_utf8() {
    if (utf8_buf_.empty()) return {};
    utf8_buf_.clear();
    return "\xEF\xBF\xBD";
}

void AtemStreamParser::parse_header_recipient() {
    recipient_.clear();
    size_t pos = header_buf_.find("to=");
    if (pos != std::string::npos) {
        std::string r = trim_ws(std::string_view(header_buf_).substr(pos + 3));
        size_t sp = r.find_first_of(" \t\r\n");
        if (sp != std::string::npos) r.resize(sp);
        recipient_ = std::move(r);
    }
    header_buf_.clear();
}

std::vector<ParsedToolCall> AtemStreamParser::parse_atem_tool_calls(std::string_view text) {
    std::vector<ParsedToolCall> calls;
    size_t pos = 0;
    while (true) {
        size_t inv = text.find("<atem:invoke ", pos);
        if (inv == std::string_view::npos) break;
        size_t name_attr = text.find("name=\"", inv);
        if (name_attr == std::string_view::npos) break;
        name_attr += 6;
        size_t name_end = text.find('"', name_attr);
        if (name_end == std::string_view::npos) break;
        std::string fn_name = unescape_xml(text.substr(name_attr, name_end - name_attr));

        size_t gt = text.find('>', name_end);
        if (gt == std::string_view::npos) break;
        size_t inv_end = text.find("</atem:invoke>", gt + 1);
        if (inv_end == std::string_view::npos) inv_end = text.size();
        std::string_view body = text.substr(gt + 1, inv_end - (gt + 1));

        std::string args_json = "{";
        bool first_param = true;
        size_t ppos = 0;
        while (true) {
            size_t ps = body.find("<atem:parameter ", ppos);
            if (ps == std::string_view::npos) break;
            size_t pn = body.find("name=\"", ps);
            if (pn == std::string_view::npos) break;
            pn += 6;
            size_t pn_end = body.find('"', pn);
            if (pn_end == std::string_view::npos) break;
            std::string param_name = unescape_xml(body.substr(pn, pn_end - pn));
            size_t pgt = body.find('>', pn_end);
            if (pgt == std::string_view::npos) break;
            size_t pe = body.find("</atem:parameter>", pgt + 1);
            if (pe == std::string_view::npos) break;
            std::string_view val_raw = body.substr(pgt + 1, pe - (pgt + 1));

            if (!first_param) args_json.push_back(',');
            first_param = false;
            args_json += serialize_json_string(param_name);
            args_json.push_back(':');
            bool force_string = false;
            if (auto fit = tool_param_types_.find(fn_name); fit != tool_param_types_.end()) {
                if (auto pit = fit->second.find(param_name); pit != fit->second.end() && pit->second == "string") {
                    force_string = true;
                }
            }
            if (!force_string && looks_like_json_value(val_raw)) {
                args_json += trim_ws(val_raw);
            } else {
                args_json += serialize_json_string(val_raw);
            }
            ppos = pe + 17;
        }
        args_json.push_back('}');

        ParsedToolCall tc;
        tc.id = "call_" + std::to_string(++tool_call_counter_);
        tc.name = std::move(fn_name);
        tc.arguments_json = std::move(args_json);
        calls.push_back(std::move(tc));

        pos = (inv_end < text.size()) ? (inv_end + 14) : text.size();
    }
    return calls;
}

AtemDelta AtemStreamParser::feed(int32_t token_id, std::string_view token_bytes) {
    AtemDelta delta;
    if (state_ == AtemState::DONE) {
        delta.finished = true;
        return delta;
    }

    if (token_id == kTokEot || token_id == kTokEos) {
        std::string tail = flush_utf8();
        if (!tail.empty()) {
            if (state_ == AtemState::IN_SELF) delta.reasoning = std::move(tail);
            else if (state_ == AtemState::IN_USER) delta.content = std::move(tail);
            else if (state_ == AtemState::IN_COMMENTARY) delta.commentary = std::move(tail);
            else if (state_ == AtemState::IN_TOOL) tool_buf_ += tail;
        }
        if (state_ == AtemState::IN_TOOL && !tool_buf_.empty()) {
            delta.tool_calls = parse_atem_tool_calls(tool_buf_);
            tool_buf_.clear();
        }
        state_ = AtemState::DONE;
        delta.finished = true;
        return delta;
    }

    if (token_id == kTokEom) {
        std::string tail = flush_utf8();
        if (!tail.empty()) {
            if (state_ == AtemState::IN_SELF) delta.reasoning = std::move(tail);
            else if (state_ == AtemState::IN_USER) delta.content = std::move(tail);
            else if (state_ == AtemState::IN_COMMENTARY) delta.commentary = std::move(tail);
            else if (state_ == AtemState::IN_TOOL) tool_buf_ += tail;
        }
        if (state_ == AtemState::IN_TOOL && !tool_buf_.empty()) {
            delta.tool_calls = parse_atem_tool_calls(tool_buf_);
            tool_buf_.clear();
        }
        recipient_.clear();
        header_buf_.clear();
        state_ = AtemState::AFTER_EOM;
        return delta;
    }

    if (token_id == kTokStart) {
        std::string tail = flush_utf8();
        if (!tail.empty()) {
            if (state_ == AtemState::IN_SELF) delta.reasoning = std::move(tail);
            else if (state_ == AtemState::IN_USER) delta.content = std::move(tail);
            else if (state_ == AtemState::IN_COMMENTARY) delta.commentary = std::move(tail);
            else if (state_ == AtemState::IN_TOOL) tool_buf_ += tail;
        }
        if (state_ == AtemState::IN_TOOL && !tool_buf_.empty()) {
            delta.tool_calls = parse_atem_tool_calls(tool_buf_);
            tool_buf_.clear();
        }
        header_buf_.clear();
        recipient_.clear();
        state_ = AtemState::IN_HEADER;
        return delta;
    }

    if (token_id == kTokMessage) {
        if (state_ == AtemState::IN_HEADER || state_ == AtemState::AFTER_EOM) {
            parse_header_recipient();
            utf8_buf_.clear();
            if (recipient_ == "self") {
                state_ = AtemState::IN_SELF;
            } else if (recipient_ == "user" || recipient_.empty()) {
                state_ = AtemState::IN_USER;
                delta.entered_user = true;
            } else if (recipient_ == "commentary") {
                state_ = AtemState::IN_COMMENTARY;
            } else {
                state_ = AtemState::IN_TOOL;
                tool_buf_.clear();
            }
        }
        return delta;
    }

    if (token_id >= kTokBos || token_bytes.empty()) {
        return delta;
    }

    switch (state_) {
        case AtemState::IN_HEADER:
            header_buf_.append(token_bytes.data(), token_bytes.size());
            break;
        case AtemState::IN_SELF:
            delta.reasoning = decode_utf8_incremental(token_bytes);
            break;
        case AtemState::IN_USER:
            delta.content = decode_utf8_incremental(token_bytes);
            break;
        case AtemState::IN_COMMENTARY:
            delta.commentary = decode_utf8_incremental(token_bytes);
            break;
        case AtemState::IN_TOOL:
            tool_buf_.append(decode_utf8_incremental(token_bytes));
            break;
        case AtemState::AFTER_EOM:
            header_buf_.append(token_bytes.data(), token_bytes.size());
            state_ = AtemState::IN_HEADER;
            break;
        case AtemState::DONE:
            break;
    }
    return delta;
}

AtemDelta AtemStreamParser::finish() {
    AtemDelta delta;
    std::string tail = flush_utf8();
    if (!tail.empty()) {
        if (state_ == AtemState::IN_SELF) delta.reasoning = std::move(tail);
        else if (state_ == AtemState::IN_USER) delta.content = std::move(tail);
        else if (state_ == AtemState::IN_COMMENTARY) delta.commentary = std::move(tail);
        else if (state_ == AtemState::IN_TOOL) tool_buf_ += tail;
    }
    if (state_ == AtemState::IN_TOOL && !tool_buf_.empty()) {
        delta.tool_calls = parse_atem_tool_calls(tool_buf_);
        tool_buf_.clear();
    }
    state_ = AtemState::DONE;
    delta.finished = true;
    return delta;
}

}
