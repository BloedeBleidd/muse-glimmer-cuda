#pragma once

#include "../common/json_min.hpp"
#include <cstdint>
#include <string>
#include <vector>

namespace mge {

struct RenderedPrompt {
    std::vector<int32_t> tokens;
    std::vector<struct ImageSpanRef> image_refs;
};

struct ImageSpanRef {
    int token_offset = 0;
    int n_tokens = 0;
    int image_index = 0;
};

struct ChatRenderOptions {
    std::string reasoning_effort = "xhigh";
    std::string cutoff_date = "2026-02-28";
    std::string current_date;
    std::string deferred_render_mode = "tool_name_and_description";
    bool add_generation_prompt = true;
};

class Tokenizer;

/**
 * @brief Renders and tokenizes chat messages directly into token IDs and image span offsets.
 * @param tok Loaded tokenizer instance.
 * @param messages JSON array of chat message objects.
 * @param tools Optional JSON value containing tool definitions.
 * @param response_format Optional JSON value specifying `response_format`.
 * @param opts Template rendering options.
 * @param image_token_counts Patch token counts aligned with image parts in traversal order.
 * @return Tokenized prompt and exact `ImageSpanRef` offsets for vision embedding injection.
 */
RenderedPrompt render_and_tokenize_chat(
    const Tokenizer& tok,
    const json::Array& messages,
    const json::Value* tools,
    const json::Value* response_format,
    const ChatRenderOptions& opts,
    const std::vector<int>& image_token_counts
);

/**
 * @brief Extracts all image URIs from chat messages (`image`, `input_image`, `image_url`) in order.
 * @param messages JSON array of chat message objects.
 * @return Ordered list of image URIs matching `image_token_counts` expectations.
 */
std::vector<std::string> extract_image_uris(const json::Array& messages);

/**
 * @brief Returns the current local date formatted as `YYYY-MM-DD`.
 */
std::string today_iso_date();

}
