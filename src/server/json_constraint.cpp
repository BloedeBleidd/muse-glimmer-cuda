#include "json_constraint.hpp"

#include <cstring>

namespace mge {

JsonGrammarState::JsonGrammarState(RootType root) {
    reset(root);
}

void JsonGrammarState::reset(RootType root) {
    root_ = root;
    phase_ = Phase::ExpectRoot;
    stack_.clear();
    string_is_key_ = false;
    unicode_rem_ = 0;
    lit_ptr_ = nullptr;
    lit_pos_ = 0;
    lit_len_ = 0;
    utf8_rem_ = 0;
    utf8_next_min_ = 0x80u;
    utf8_next_max_ = 0xBFu;
}

bool JsonGrammarState::is_complete() const {
    if (phase_ == Phase::Complete) return true;
    if (stack_.empty() &&
        (phase_ == Phase::InNumZero || phase_ == Phase::InNumInt ||
         phase_ == Phase::InNumFrac || phase_ == Phase::InNumExpDig)) {
        return true;
    }
    return false;
}

void JsonGrammarState::after_value() {
    if (stack_.empty()) {
        phase_ = Phase::Complete;
    } else if (stack_.back() == Container::Object) {
        phase_ = Phase::ObjCommaOrEnd;
    } else {
        phase_ = Phase::ArrCommaOrEnd;
    }
}

void JsonGrammarState::after_string() {
    if (string_is_key_) {
        string_is_key_ = false;
        phase_ = Phase::ObjColon;
    } else {
        after_value();
    }
}

bool JsonGrammarState::step_byte(unsigned char c) {
    if (phase_ == Phase::Invalid) return false;

    if (utf8_rem_ > 0) {
        if (c < utf8_next_min_ || c > utf8_next_max_) {
            phase_ = Phase::Invalid;
            return false;
        }
        utf8_next_min_ = 0x80u;
        utf8_next_max_ = 0xBFu;
        --utf8_rem_;
        return true;
    }

    auto start_value = [&](bool restrict_obj, bool restrict_arr) -> bool {
        if (c == '{') {
            if (restrict_arr) return false;
            stack_.push_back(Container::Object);
            phase_ = Phase::ObjKeyOrEnd;
            return true;
        }
        if (restrict_obj) return false;
        if (c == '[') {
            stack_.push_back(Container::Array);
            phase_ = Phase::ArrValOrEnd;
            return true;
        }
        if (restrict_arr) return false;
        if (c == '"') {
            string_is_key_ = false;
            phase_ = Phase::InString;
            return true;
        }
        if (c == '-') {
            phase_ = Phase::InNumNeg;
            return true;
        }
        if (c == '0') {
            phase_ = Phase::InNumZero;
            return true;
        }
        if (c >= '1' && c <= '9') {
            phase_ = Phase::InNumInt;
            return true;
        }
        if (c == 't') {
            lit_ptr_ = "true"; lit_pos_ = 1; lit_len_ = 4; phase_ = Phase::InLiteral; return true;
        }
        if (c == 'f') {
            lit_ptr_ = "false"; lit_pos_ = 1; lit_len_ = 5; phase_ = Phase::InLiteral; return true;
        }
        if (c == 'n') {
            lit_ptr_ = "null"; lit_pos_ = 1; lit_len_ = 4; phase_ = Phase::InLiteral; return true;
        }
        return false;
    };

    switch (phase_) {
        case Phase::ExpectRoot:
            if (is_ws(c)) return true;
            if (!start_value(root_ == RootType::Object, root_ == RootType::Array)) {
                phase_ = Phase::Invalid;
                return false;
            }
            return true;

        case Phase::ExpectValue:
            if (is_ws(c)) return true;
            if (!start_value(false, false)) {
                phase_ = Phase::Invalid;
                return false;
            }
            return true;

        case Phase::ObjKeyOrEnd:
            if (is_ws(c)) return true;
            if (c == '}') {
                stack_.pop_back();
                after_value();
                return true;
            }
            if (c == '"') {
                string_is_key_ = true;
                phase_ = Phase::InString;
                return true;
            }
            phase_ = Phase::Invalid;
            return false;

        case Phase::ObjExpectKey:
            if (is_ws(c)) return true;
            if (c == '"') {
                string_is_key_ = true;
                phase_ = Phase::InString;
                return true;
            }
            phase_ = Phase::Invalid;
            return false;

        case Phase::ObjColon:
            if (is_ws(c)) return true;
            if (c == ':') {
                phase_ = Phase::ExpectValue;
                return true;
            }
            phase_ = Phase::Invalid;
            return false;

        case Phase::ObjCommaOrEnd:
            if (is_ws(c)) return true;
            if (c == ',') {
                phase_ = Phase::ObjExpectKey;
                return true;
            }
            if (c == '}') {
                stack_.pop_back();
                after_value();
                return true;
            }
            phase_ = Phase::Invalid;
            return false;

        case Phase::ArrValOrEnd:
            if (is_ws(c)) return true;
            if (c == ']') {
                stack_.pop_back();
                after_value();
                return true;
            }
            if (!start_value(false, false)) {
                phase_ = Phase::Invalid;
                return false;
            }
            return true;

        case Phase::ArrCommaOrEnd:
            if (is_ws(c)) return true;
            if (c == ',') {
                phase_ = Phase::ExpectValue;
                return true;
            }
            if (c == ']') {
                stack_.pop_back();
                after_value();
                return true;
            }
            phase_ = Phase::Invalid;
            return false;

        case Phase::InString:
            if (c == '"') {
                after_string();
                return true;
            }
            if (c == '\\') {
                phase_ = Phase::InStringEscape;
                return true;
            }
            if (c < 0x20u) {
                phase_ = Phase::Invalid;
                return false;
            }
            if (c < 0x80u) return true;
            if (c >= 0xC2u && c <= 0xDFu) {
                utf8_rem_ = 1;
                utf8_next_min_ = 0x80u;
                utf8_next_max_ = 0xBFu;
                return true;
            }
            if (c == 0xE0u) {
                utf8_rem_ = 2;
                utf8_next_min_ = 0xA0u;
                utf8_next_max_ = 0xBFu;
                return true;
            }
            if ((c >= 0xE1u && c <= 0xECu) || (c >= 0xEEu && c <= 0xEFu)) {
                utf8_rem_ = 2;
                utf8_next_min_ = 0x80u;
                utf8_next_max_ = 0xBFu;
                return true;
            }
            if (c == 0xEDu) {
                utf8_rem_ = 2;
                utf8_next_min_ = 0x80u;
                utf8_next_max_ = 0x9Fu;
                return true;
            }
            if (c == 0xF0u) {
                utf8_rem_ = 3;
                utf8_next_min_ = 0x90u;
                utf8_next_max_ = 0xBFu;
                return true;
            }
            if (c >= 0xF1u && c <= 0xF3u) {
                utf8_rem_ = 3;
                utf8_next_min_ = 0x80u;
                utf8_next_max_ = 0xBFu;
                return true;
            }
            if (c == 0xF4u) {
                utf8_rem_ = 3;
                utf8_next_min_ = 0x80u;
                utf8_next_max_ = 0x8Fu;
                return true;
            }
            phase_ = Phase::Invalid;
            return false;

        case Phase::InStringEscape:
            if (c == '"' || c == '\\' || c == '/' || c == 'b' || c == 'f' || c == 'n' || c == 'r' || c == 't') {
                phase_ = Phase::InString;
                return true;
            }
            if (c == 'u') {
                unicode_rem_ = 4;
                phase_ = Phase::InStringUnicode;
                return true;
            }
            phase_ = Phase::Invalid;
            return false;

        case Phase::InStringUnicode:
            if ((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F')) {
                if (--unicode_rem_ == 0) phase_ = Phase::InString;
                return true;
            }
            phase_ = Phase::Invalid;
            return false;

        case Phase::InNumNeg:
            if (c == '0') { phase_ = Phase::InNumZero; return true; }
            if (c >= '1' && c <= '9') { phase_ = Phase::InNumInt; return true; }
            phase_ = Phase::Invalid;
            return false;

        case Phase::InNumZero:
            if (c == '.') { phase_ = Phase::InNumDot; return true; }
            if (c == 'e' || c == 'E') { phase_ = Phase::InNumExp; return true; }
            after_value();
            return step_byte(c);

        case Phase::InNumInt:
            if (c >= '0' && c <= '9') return true;
            if (c == '.') { phase_ = Phase::InNumDot; return true; }
            if (c == 'e' || c == 'E') { phase_ = Phase::InNumExp; return true; }
            after_value();
            return step_byte(c);

        case Phase::InNumDot:
            if (c >= '0' && c <= '9') { phase_ = Phase::InNumFrac; return true; }
            phase_ = Phase::Invalid;
            return false;

        case Phase::InNumFrac:
            if (c >= '0' && c <= '9') return true;
            if (c == 'e' || c == 'E') { phase_ = Phase::InNumExp; return true; }
            after_value();
            return step_byte(c);

        case Phase::InNumExp:
            if (c == '+' || c == '-') { phase_ = Phase::InNumExpSign; return true; }
            if (c >= '0' && c <= '9') { phase_ = Phase::InNumExpDig; return true; }
            phase_ = Phase::Invalid;
            return false;

        case Phase::InNumExpSign:
        case Phase::InNumExpDig:
            if (c >= '0' && c <= '9') { phase_ = Phase::InNumExpDig; return true; }
            if (phase_ == Phase::InNumExpDig) {
                after_value();
                return step_byte(c);
            }
            phase_ = Phase::Invalid;
            return false;

        case Phase::InLiteral:
            if (c == static_cast<unsigned char>(lit_ptr_[lit_pos_])) {
                if (++lit_pos_ == lit_len_) {
                    after_value();
                }
                return true;
            }
            phase_ = Phase::Invalid;
            return false;

        case Phase::Complete:
            if (is_ws(c)) return true;
            phase_ = Phase::Invalid;
            return false;

        case Phase::Invalid:
            return false;
    }
    return false;
}

bool JsonGrammarState::can_advance(std::string_view bytes) const {
    JsonGrammarState copy = *this;
    return copy.advance(bytes);
}

bool JsonGrammarState::advance(std::string_view bytes) {
    for (unsigned char c : bytes) {
        if (!step_byte(c)) return false;
    }
    return true;
}

JsonConstraintController::JsonConstraintController(
    JsonGrammarState::RootType root_type,
    std::function<std::string_view(int32_t)> token_bytes_fn
)
    : root_type_(root_type),
      token_bytes_fn_(std::move(token_bytes_fn)),
      json_(root_type) {}

void JsonConstraintController::reset() {
    atem_.reset();
    last_delta_ = AtemDelta{};
    json_.reset(root_type_);
    active_ = false;
}

bool JsonConstraintController::allow_token(int32_t token_id) const {
    if (!active_) return true;
    if (token_id == kTokEot || token_id == kTokEos) {
        return json_.is_complete();
    }
    if (token_id >= kTokBos || token_id < 0) {
        return false;
    }
    std::string_view bytes = token_bytes_fn_(token_id);
    if (bytes.empty()) return false;
    return json_.can_advance(bytes);
}

AtemDelta JsonConstraintController::commit_token(int32_t token_id) {
    std::string_view bytes = (token_id >= 0 && token_id < kTokBos) ? token_bytes_fn_(token_id) : std::string_view{};
    AtemDelta delta = atem_.feed(token_id, bytes);
    if (delta.entered_user) {
        active_ = true;
        json_.reset(root_type_);
    } else if (active_ && token_id >= 0 && token_id < kTokBos && !bytes.empty()) {
        json_.advance(bytes);
    }
    if (token_id == kTokEom || token_id == kTokEot || token_id == kTokEos) {
        active_ = false;
    }
    last_delta_ = delta;
    return delta;
}

AtemDelta JsonConstraintController::finish() {
    active_ = false;
    last_delta_ = atem_.finish();
    return last_delta_;
}

}
