#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace mge {

constexpr int32_t kTokBos = 200000;
constexpr int32_t kTokEos = 200001;
constexpr int32_t kTokEom = 200007;
constexpr int32_t kTokEot = 200008;
constexpr int32_t kTokStart = 200022;
constexpr int32_t kTokMessage = 200023;
constexpr int32_t kTokImgStart = 200080;
constexpr int32_t kTokImgEnd = 200081;
constexpr int32_t kTokPatch = 200092;

struct ParsedToolCall {
    std::string id;
    std::string name;
    std::string arguments_json;
};

struct AtemDelta {
    std::string reasoning;
    std::string content;
    std::string commentary;
    std::vector<ParsedToolCall> tool_calls;
    bool entered_user = false;
    bool finished = false;
};

enum class AtemState {
    IN_HEADER,
    IN_SELF,
    IN_USER,
    IN_COMMENTARY,
    IN_TOOL,
    AFTER_EOM,
    DONE,
};

class AtemStreamParser {
public:
    using ToolParamTypeMap = std::unordered_map<std::string, std::unordered_map<std::string, std::string>>;

    AtemStreamParser();

    /**
     * @brief Resets the parser to its initial `IN_HEADER` state and clears internal buffers.
     */
    void reset();

    /**
     * @brief Registers expected JSON schema types per tool parameter for typed tool argument coercion.
     * @param types Map from tool name to parameter-name/type pairs (e.g., `"string"`).
     */
    void set_tool_param_types(ToolParamTypeMap types) { tool_param_types_ = std::move(types); }
    AtemState state() const { return state_; }
    bool in_user_message() const { return state_ == AtemState::IN_USER; }
    bool is_done() const { return state_ == AtemState::DONE; }
    const std::string& current_recipient() const { return recipient_; }

    /**
     * @brief Feeds one generated token and separates protocol headers, reasoning, content, and tool calls.
     * @param token_id Generated token ID (special tokens `>= 200000` never leak to text fields).
     * @param token_bytes Raw decoded bytes for regular vocabulary tokens, or empty for special tokens.
     * @return Incremental delta routed to reasoning, content, commentary, or tool calls.
     */
    AtemDelta feed(int32_t token_id, std::string_view token_bytes);

    /**
     * @brief Flushes any buffered partial UTF-8 bytes or pending tool call payload at end of stream.
     * @return Final incremental delta containing any remaining text or parsed tool calls.
     */
    AtemDelta finish();

private:
    AtemState state_ = AtemState::IN_HEADER;
    std::string header_buf_;
    std::string recipient_;
    std::string tool_buf_;
    std::string utf8_buf_;
    int tool_call_counter_ = 0;
    ToolParamTypeMap tool_param_types_;

    std::string decode_utf8_incremental(std::string_view bytes);
    std::string flush_utf8();
    void parse_header_recipient();
    std::vector<ParsedToolCall> parse_atem_tool_calls(std::string_view text);
};

}
