#pragma once

#include "atem_parser.hpp"
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace mge {

class JsonGrammarState {
public:
    enum class RootType { Object, Array, Any };

    /**
     * @brief Constructs an incremental RFC-8259 JSON pushdown automaton constrained to `root`.
     * @param root Allowed top-level JSON value kind (`Object`, `Array`, or `Any`).
     */
    explicit JsonGrammarState(RootType root = RootType::Object);

    /**
     * @brief Resets automaton state and nesting stack for a new JSON document.
     * @param root Allowed top-level JSON value kind.
     */
    void reset(RootType root = RootType::Object);

    /**
     * @brief Checks without mutating state whether appending `bytes` keeps the prefix JSON-valid.
     * @param bytes Candidate UTF-8 byte sequence to validate.
     * @return True if every byte transitions cleanly to a non-invalid state.
     */
    bool can_advance(std::string_view bytes) const;

    /**
     * @brief Advances the automaton by `bytes`.
     * @param bytes UTF-8 byte sequence to consume.
     * @return True if the transition succeeded, false if the state became invalid.
     */
    bool advance(std::string_view bytes);

    /**
     * @brief Returns true when a complete top-level JSON value has been consumed.
     */
    bool is_complete() const;

private:
    enum class Container : uint8_t { Object, Array };
    enum class Phase : uint8_t {
        ExpectRoot,
        ExpectValue,
        ObjKeyOrEnd,
        ObjExpectKey,
        ObjColon,
        ObjCommaOrEnd,
        ArrValOrEnd,
        ArrCommaOrEnd,
        InString,
        InStringEscape,
        InStringUnicode,
        InNumNeg,
        InNumZero,
        InNumInt,
        InNumDot,
        InNumFrac,
        InNumExp,
        InNumExpSign,
        InNumExpDig,
        InLiteral,
        Complete,
        Invalid,
    };

    RootType root_ = RootType::Object;
    Phase phase_ = Phase::ExpectRoot;
    std::vector<Container> stack_;
    bool string_is_key_ = false;
    int unicode_rem_ = 0;
    const char* lit_ptr_ = nullptr;
    int lit_pos_ = 0;
    int lit_len_ = 0;
    int utf8_rem_ = 0;
    unsigned char utf8_next_min_ = 0x80u;
    unsigned char utf8_next_max_ = 0xBFu;

    bool step_byte(unsigned char c);
    void after_value();
    void after_string();
    static bool is_ws(unsigned char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; }
};

class JsonConstraintController {
public:
    /**
     * @brief Creates a deferred JSON constraint controller driven by `AtemStreamParser`.
     * @param root_type Required JSON root kind enforced once generation enters `to=user`.
     * @param token_bytes_fn Callback mapping a token ID to its raw decoded bytes.
     */
    JsonConstraintController(
        JsonGrammarState::RootType root_type,
        std::function<std::string_view(int32_t)> token_bytes_fn
    );

    /**
     * @brief Resets ATEM routing, JSON automaton state, and deactivates enforcement until `to=user`.
     */
    void reset();
    bool is_active() const { return active_; }
    bool is_complete() const { return json_.is_complete(); }

    /**
     * @brief Tests whether `token_id` is permitted under the current JSON constraint state.
     * @param token_id Candidate token ID.
     * @return True when inactive or when `token_id` produces a valid JSON transition (or valid stop).
     */
    bool allow_token(int32_t token_id) const;

    /**
     * @brief Commits a finalized token, updates internal ATEM routing, and advances the JSON automaton.
     * @param token_id Committed token ID.
     * @return Parsed `AtemDelta` cached for retrieval via `last_delta()`.
     */
    AtemDelta commit_token(int32_t token_id);

    /**
     * @brief Flushes the underlying ATEM parser at end of generation.
     * @return Final incremental delta.
     */
    AtemDelta finish();

    const AtemStreamParser& atem() const { return atem_; }
    AtemStreamParser& atem_mut() { return atem_; }
    const AtemDelta& last_delta() const { return last_delta_; }

private:
    JsonGrammarState::RootType root_type_;
    std::function<std::string_view(int32_t)> token_bytes_fn_;
    AtemStreamParser atem_;
    AtemDelta last_delta_;
    JsonGrammarState json_;
    bool active_ = false;
};

}
