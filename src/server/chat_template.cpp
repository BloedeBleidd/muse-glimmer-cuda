#include "chat_template.hpp"
#include "atem_parser.hpp"
#include "../tokenizer/tokenizer.hpp"

#include <algorithm>
#include <cctype>
#include <ctime>
#include <set>
#include <stdexcept>

namespace mge {

namespace {

std::string replace_all(std::string s, std::string_view from, std::string_view to) {
    if (from.empty()) return s;
    size_t pos = 0;
    while ((pos = s.find(from, pos)) != std::string::npos) {
        s.replace(pos, from.size(), to);
        pos += to.size();
    }
    return s;
}

std::string to_lower_ascii(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

std::string trim_copy(std::string_view sv) {
    size_t b = 0, e = sv.size();
    while (b < e && std::isspace(static_cast<unsigned char>(sv[b]))) ++b;
    while (e > b && std::isspace(static_cast<unsigned char>(sv[e - 1]))) --e;
    return std::string(sv.substr(b, e - b));
}

std::string esc(std::string_view v) {
    std::string s(v);
    s = replace_all(std::move(s), "<|", "< |");
    s = replace_all(std::move(s), "<image>", "< image>");
    s = replace_all(std::move(s), "<video>", "< video>");
    return s;
}

std::string esc_header(std::string_view v) {
    std::string s = esc(v);
    s = replace_all(std::move(s), "\r", " ");
    s = replace_all(std::move(s), "\n", " ");
    return s;
}

std::string esc_attr(std::string_view v) {
    std::string s = esc_header(v);
    s = replace_all(std::move(s), "&", "&amp;");
    s = replace_all(std::move(s), "\"", "&quot;");
    s = replace_all(std::move(s), "'", "&#39;");
    s = replace_all(std::move(s), "<", "&lt;");
    s = replace_all(std::move(s), ">", "&gt;");
    return s;
}

std::string value_to_plain_string(const json::Value& v) {
    if (v.is_string()) return v.as_string();
    if (v.is_bool()) return v.as_bool() ? "true" : "false";
    if (v.is_null()) return "";
    return json::dump(v);
}

std::string tojson_spaced(const json::Value& v) {
    if (v.is_null()) return "null";
    if (v.is_bool()) return v.as_bool() ? "true" : "false";
    if (v.is_int()) return std::to_string(v.as_i64());
    if (v.is_double()) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%.17g", v.as_double());
        return buf;
    }
    if (v.is_string()) return json::escape_string(v.as_string());
    if (v.is_array()) {
        std::string out = "[";
        const auto& arr = v.as_array();
        for (size_t i = 0; i < arr.size(); ++i) {
            if (i > 0) out += ", ";
            out += tojson_spaced(arr[i]);
        }
        out.push_back(']');
        return out;
    }
    std::string out = "{";
    const auto& obj = v.as_object();
    bool first = true;
    for (const auto& [k, val] : obj) {
        if (!first) out += ", ";
        first = false;
        out += json::escape_string(k);
        out += ": ";
        out += tojson_spaced(val);
    }
    out.push_back('}');
    return out;
}

int reasoning_strength_for(const std::string& effort) {
    if (effort == "low") return 8;
    if (effort == "medium") return 32;
    if (effort == "high") return 256;
    if (effort == "xhigh") return 512;
    throw std::runtime_error("Unsupported reasoning_effort: " + effort + ". Expected one of: low, medium, high, xhigh.");
}

std::string get_image_uri_from_part(const json::Value& part) {
    if (!part.is_object()) return {};
    if (part.contains("image_url")) {
        const auto& iu = part.at("image_url");
        if (iu.is_string()) return iu.as_string();
        if (iu.is_object() && iu.contains("url") && iu.at("url").is_string()) return iu.at("url").as_string();
    }
    if (part.contains("image") && part.at("image").is_string()) return part.at("image").as_string();
    if (part.contains("url") && part.at("url").is_string()) return part.at("url").as_string();
    return {};
}

struct PromptSegment {
    bool is_image = false;
    std::string text;
    int image_index = -1;
};

struct SegmentBuilder {
    std::vector<PromptSegment> segs;

    void append_text(std::string_view s) {
        if (s.empty()) return;
        if (segs.empty() || segs.back().is_image) {
            segs.push_back(PromptSegment{false, std::string(s), -1});
        } else {
            segs.back().text.append(s.data(), s.size());
        }
    }

    void append_image(int idx) {
        segs.push_back(PromptSegment{true, {}, idx});
    }

    void append_segments(const std::vector<PromptSegment>& other) {
        for (const auto& s : other) {
            if (s.is_image) append_image(s.image_index);
            else append_text(s.text);
        }
    }

    bool empty() const {
        for (const auto& s : segs) {
            if (s.is_image || !s.text.empty()) return false;
        }
        return true;
    }
};

void render_content_into(
    const json::Value& content,
    size_t& img_cursor,
    SegmentBuilder& out
) {
    if (content.is_null()) return;
    if (content.is_string()) {
        out.append_text(esc(content.as_string()));
        return;
    }
    if (!content.is_array()) {
        out.append_text(esc(value_to_plain_string(content)));
        return;
    }

    for (const auto& part : content.as_array()) {
        if (!part.is_object()) continue;
        std::string ptype = part.contains("type") && part.at("type").is_string()
            ? part.at("type").as_string()
            : std::string{};
        if (ptype == "image" || ptype == "input_image" || ptype == "image_url") {
            out.append_image(static_cast<int>(img_cursor));
            ++img_cursor;
        } else if (ptype == "video" || ptype == "input_video" || ptype == "video_url") {
            out.append_text("<|video|>");
        } else if (ptype == "text" || ptype == "input_text" || ptype == "output_text") {
            if (part.contains("text") && part.at("text").is_string()) {
                out.append_text(esc(part.at("text").as_string()));
            }
        }
    }
}

std::string render_atem(const json::Value& tc) {
    const auto& fn = tc.at("function");
    std::string name = fn.contains("name") ? fn.at("name").as_string() : "";
    json::Value args_val;
    if (fn.contains("arguments")) {
        const auto& a = fn.at("arguments");
        if (a.is_object()) {
            args_val = a;
        } else if (a.is_string()) {
            std::string trimmed = trim_copy(a.as_string());
            args_val = trimmed.empty() ? json::Value{json::Object{}} : json::parse(trimmed);
            if (!args_val.is_object()) {
                throw std::runtime_error("tool_call.function.arguments JSON string must be an object");
            }
        } else {
            throw std::runtime_error("tool_call.function.arguments must be object or JSON string");
        }
    } else {
        args_val = json::Object{};
    }
    std::string out = "<atem:function_calls>\n<atem:invoke name=\"";
    out += esc_attr(name);
    out += "\">\n";
    for (const auto& [k, v] : args_val.as_object()) {
        out += "<atem:parameter name=\"";
        out += esc_attr(k);
        out += "\">";
        if (v.is_bool()) out += v.as_bool() ? "true" : "false";
        else if (v.is_null()) out += "null";
        else if (v.is_object() || v.is_array()) out += esc(tojson_spaced(v));
        else if (v.is_string()) out += esc(v.as_string());
        else out += esc(tojson_spaced(v));
        out += "</atem:parameter>\n";
    }
    out += "</atem:invoke>\n</atem:function_calls>";
    return out;
}

std::string fn_line(const std::string& name, const json::Value& fn, bool deferred, const std::string& mode) {
    std::string desc = (fn.contains("description") && fn.at("description").is_string())
        ? fn.at("description").as_string()
        : std::string{};
    if (deferred) {
        std::string d = (mode == "tool_name_only" ? "" : (desc + " ")) + "[deferred: use tool_search to load full schema]";
        return "\n{\"name\": " + esc(json::escape_string(name)) +
               ", \"description\": " + esc(json::escape_string(d)) +
               ", \"defer_loading\": true}";
    }
    std::string p_str;
    const json::Value* p = fn.contains("parameters") ? &fn.at("parameters") : nullptr;
    if (!p || p->is_null() || (p->is_object() && p->as_object().empty())) {
        p_str = "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}";
    } else if (p->is_object() && !p->contains("additionalProperties")) {
        std::string s = tojson_spaced(*p);
        s.pop_back();
        p_str = s + ", \"additionalProperties\": false}";
    } else {
        p_str = tojson_spaced(*p);
    }
    return "\n{\"name\": " + esc(json::escape_string(name)) +
           ", \"description\": " + esc(json::escape_string(desc)) +
           ", \"parameters\": " + esc(p_str) + "}";
}

std::string render_tool_defs(const json::Array& tools, const std::string& mode) {
    std::string out;
    out += "In this environment you have access to a set of tools you can use to answer the user's question.\n\n";
    out += "You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n";
    out += "<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n</atem:invoke>\n</atem:function_calls>\n\n";
    out += "String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n";
    out += "Here are the functions available in JSONSchema format:\n";

    std::string meta, fns;
    bool loose = false;
    for (const auto& tool : tools) {
        if (!tool.is_object()) continue;
        bool is_ns = tool.contains("type") && tool.at("type").is_string() && tool.at("type").as_string() == "namespace";
        if (is_ns) {
            bool ns_def = tool.contains("defer_loading") && tool.at("defer_loading").is_bool() && tool.at("defer_loading").as_bool();
            std::string ns_desc = (tool.contains("description") && tool.at("description").is_string()) ? tool.at("description").as_string() : "";
            const json::Array empty_arr;
            const auto& members = (tool.contains("tools") && tool.at("tools").is_array()) ? tool.at("tools").as_array() : empty_arr;
            bool flag_t = false, flag_f = false;
            for (const auto& m : members) {
                const json::Value& mfn = m.contains("function") ? m.at("function") : m;
                bool has_d = mfn.contains("defer_loading") && mfn.at("defer_loading").is_bool();
                bool dv = has_d ? mfn.at("defer_loading").as_bool() : true;
                flag_t = flag_t || (!has_d || dv);
                flag_f = flag_f || (has_d && !dv);
            }
            if (ns_def) {
                if (mode == "tool_name_only") ns_desc = "[deferred: use tool_search to load descriptions and schemas]";
                else ns_desc = (ns_desc.empty() ? "" : (ns_desc + " ")) + "[deferred: use tool_search to discover functions]";
            }
            std::string tname = tool.at("name").as_string();
            meta += "\n{\"name\": " + esc(json::escape_string(tname)) +
                    ", \"description\": " + esc(json::escape_string(ns_desc)) +
                    (ns_def ? ", \"has_deferred_functions\": true}" : "}");
            for (const auto& m : members) {
                const json::Value& mfn = m.contains("function") ? m.at("function") : m;
                bool explicit_false = mfn.contains("defer_loading") && mfn.at("defer_loading").is_bool() && !mfn.at("defer_loading").as_bool();
                bool eager = flag_t && flag_f && explicit_false;
                if (!ns_def || eager || mode == "tool_name_only") {
                    bool def = ns_def ? !eager : (mfn.contains("defer_loading") && mfn.at("defer_loading").is_bool() && mfn.at("defer_loading").as_bool());
                    fns += fn_line(tname + "." + mfn.at("name").as_string(), mfn, def, mode);
                }
            }
        } else {
            const json::Value& fn = tool.contains("function") ? tool.at("function") : tool;
            if (!loose) {
                meta += "\n{\"name\": \"\", \"description\": \"\"}";
                loose = true;
            }
            bool def = fn.contains("defer_loading") && fn.at("defer_loading").is_bool() && fn.at("defer_loading").as_bool();
            fns += fn_line(fn.at("name").as_string(), fn, def, mode);
        }
    }

    out += "// Tool metadata" + meta + "\n// Function schemas" + fns + "\n\n";
    out += "Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n";
    out += "(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n";
    out += "to=example_tool_name_1.example_function_name_1\n\n";
    out += "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n";
    out += "<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n";
    out += "</atem:invoke>\n</atem:function_calls>\n\n";
    out += "to=example_tool_name_2.example_function_name_2\n\n";
    out += "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n";
    out += "<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter>\n";
    out += "<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n";
    out += "</atem:invoke>\n</atem:function_calls>\n\n";
    out += "Tool Use Constraints:\n";
    out += "You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.";
    return trim_copy(out);
}

std::string render_valid_recipients(const json::Array* tools) {
    std::vector<std::string> recips;
    std::string out = "Use the appropriate recipient for each message:\n\n";
    recips.push_back("\"self\"");
    out += "- \"self\": private reasoning and tool planning.\n";
    recips.push_back("\"commentary\"");
    out += "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n";
    if (tools && !tools->empty()) {
        std::set<std::string> names;
        std::string first_fn;
        for (const auto& tool : *tools) {
            if (!tool.is_object()) continue;
            if (tool.contains("type") && tool.at("type").is_string() && tool.at("type").as_string() == "namespace") {
                names.insert(tool.at("name").as_string() + ".*");
            } else if (first_fn.empty()) {
                const json::Value& fn = tool.contains("function") ? tool.at("function") : tool;
                if (fn.contains("name") && fn.at("name").is_string()) {
                    first_fn = fn.at("name").as_string();
                    names.insert("[func_name] (e.g., " + first_fn + ")");
                }
            }
        }
        for (const auto& n : names) {
            recips.push_back("\"" + esc_header(n) + "\"");
        }
        out += "- \"tool\" or \"[tool name]\": the name of the tool to call.\n";
    }
    recips.push_back("\"user\"");
    out += "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n";
    out += "\n# Valid recipients: ";
    for (size_t i = 0; i < recips.size(); ++i) {
        if (i > 0) out += ", ";
        out += recips[i];
    }
    out.push_back('.');
    return trim_copy(out);
}

std::vector<PromptSegment> render_segments(
    const json::Array& messages,
    const json::Value* tools,
    const json::Value* response_format,
    const ChatRenderOptions& opts
) {
    const int strength = reasoning_strength_for(opts.reasoning_effort);
    const json::Array* tool_arr = (tools && tools->is_array() && !tools->as_array().empty()) ? &tools->as_array() : nullptr;

    size_t img_cursor = 0;
    size_t rest_start = 0;
    SegmentBuilder instructions;
    bool has_instructions = false;
    bool has_explicit_strength = false;

    if (!messages.empty() && messages[0].is_object() && messages[0].contains("role")) {
        const std::string& r0 = messages[0].at("role").as_string();
        if (r0 == "system" || r0 == "developer") {
            if (messages[0].contains("content")) {
                render_content_into(messages[0].at("content"), img_cursor, instructions);
            }
            for (auto& seg : instructions.segs) {
                if (seg.is_image) continue;
                seg.text = replace_all(std::move(seg.text), "Reasoning effort", "Reasoning strength");
                seg.text = replace_all(std::move(seg.text), "Reasoning Effort", "Reasoning Strength");
                seg.text = replace_all(std::move(seg.text), "reasoning effort", "reasoning strength");
                seg.text = replace_all(std::move(seg.text), "REASONING EFFORT", "REASONING STRENGTH");
                if (to_lower_ascii(seg.text).find("reasoning strength:") != std::string::npos) {
                    has_explicit_strength = true;
                }
            }
            has_instructions = !instructions.empty();
            rest_start = 1;
        }
    }

    std::vector<SegmentBuilder> sys_parts;
    auto push_sys_text = [&](std::string s) {
        SegmentBuilder sb;
        sb.append_text(s);
        sys_parts.push_back(std::move(sb));
    };
    push_sys_text("You are an open source large language model trained by Meta Superintelligence Labs");
    push_sys_text("Knowledge cutoff: " + opts.cutoff_date + ".");
    if (!opts.current_date.empty()) {
        push_sys_text("Current date: " + opts.current_date + ".");
    }
    if (has_instructions) sys_parts.push_back(std::move(instructions));
    if (tool_arr) push_sys_text(render_tool_defs(*tool_arr, opts.deferred_render_mode));

    if (response_format && response_format->is_object() && response_format->contains("type") &&
        response_format->at("type").is_string()) {
        const std::string& rft = response_format->at("type").as_string();
        if (rft == "json_schema" && response_format->contains("json_schema") &&
            response_format->at("json_schema").is_object() &&
            response_format->at("json_schema").contains("schema") &&
            response_format->at("json_schema").at("schema").is_object()) {
            push_sys_text("In your final response to the user's latest message the output must adhere to the following json schema: " +
                          esc(tojson_spaced(response_format->at("json_schema").at("schema"))));
        } else if (rft == "json_object") {
            push_sys_text("In your final response to the user's latest message the output must be a single valid JSON object (no markdown fences).");
        }
    }

    if (!has_explicit_strength) {
        push_sys_text("Reasoning strength: " + std::to_string(strength) + ".");
    }
    push_sys_text(render_valid_recipients(tool_arr));

    SegmentBuilder out;
    out.append_text("<|begin_of_text|><|start|>system<|message|>");
    for (size_t i = 0; i < sys_parts.size(); ++i) {
        if (i > 0) out.append_text("\n\n");
        out.append_segments(sys_parts[i].segs);
    }
    out.append_text("<|eot|>");

    for (size_t mi = rest_start; mi < messages.size(); ++mi) {
        const auto& msg = messages[mi];
        if (!msg.is_object() || !msg.contains("role")) continue;
        const std::string& role = msg.at("role").as_string();
        bool has_next_same = (mi + 1 < messages.size()) && messages[mi + 1].is_object() &&
                             messages[mi + 1].contains("role") &&
                             messages[mi + 1].at("role").as_string() == role;
        const char* end_token = has_next_same ? "<|eom|>" : "<|eot|>";

        if (role == "system" || role == "developer") {
            out.append_text("<|start|>" + role + "<|message|>");
            if (msg.contains("content")) render_content_into(msg.at("content"), img_cursor, out);
            out.append_text("<|eot|>");
        } else if (role == "user") {
            out.append_text("<|start|>user<|message|>");
            if (msg.contains("render_timestamp") && msg.at("render_timestamp").is_bool() && msg.at("render_timestamp").as_bool() &&
                msg.contains("timestamp") && msg.at("timestamp").is_string()) {
                out.append_text("[" + esc_header(msg.at("timestamp").as_string()) + "] ");
            }
            if (msg.contains("content")) render_content_into(msg.at("content"), img_cursor, out);
            out.append_text("<|eot|>");
        } else if (role == "tool") {
            std::string tname;
            if (msg.contains("name") && msg.at("name").is_string()) {
                tname = msg.at("name").as_string();
            } else if (msg.contains("tool_call_id") && msg.at("tool_call_id").is_string()) {
                const std::string& tcid = msg.at("tool_call_id").as_string();
                tname = tcid;
                for (const auto& m2 : messages) {
                    if (m2.is_object() && m2.contains("tool_calls") && m2.at("tool_calls").is_array()) {
                        for (const auto& tc : m2.at("tool_calls").as_array()) {
                            if (tc.is_object() && tc.contains("id") && tc.at("id").is_string() &&
                                tc.at("id").as_string() == tcid && tc.contains("function")) {
                                tname = tc.at("function").at("name").as_string();
                            }
                        }
                    }
                }
            }
            if (tname.empty()) throw std::runtime_error("tool message has no name and no matching tool_call_id");
            out.append_text("<|start|>tool " + esc_header(tname) + "<|message|><tool_output name=\"" + esc_attr(tname) + "\">\n");
            if (msg.contains("content")) render_content_into(msg.at("content"), img_cursor, out);
            out.append_text("\n</tool_output><|eot|>");
        } else if (role == "assistant") {
            std::string reasoning;
            if (msg.contains("reasoning_content") && msg.at("reasoning_content").is_string()) {
                reasoning = msg.at("reasoning_content").as_string();
            } else if (msg.contains("reasoning") && msg.at("reasoning").is_string()) {
                reasoning = msg.at("reasoning").as_string();
            }
            if (!reasoning.empty()) {
                out.append_text("<|start|>assistant to=self<|message|>" + esc(reasoning) + "<|eom|>");
            }
            SegmentBuilder body;
            if (msg.contains("content")) {
                render_content_into(msg.at("content"), img_cursor, body);
            }
            bool has_tc = msg.contains("tool_calls") && msg.at("tool_calls").is_array() && !msg.at("tool_calls").as_array().empty();
            if (has_tc) {
                if (!body.empty()) {
                    out.append_text("<|start|>assistant to=commentary<|message|>");
                    out.append_segments(body.segs);
                    out.append_text("<|eom|>");
                }
                const auto& tcs = msg.at("tool_calls").as_array();
                for (size_t ti = 0; ti < tcs.size(); ++ti) {
                    const auto& tc = tcs[ti];
                    std::string fn_name = tc.at("function").at("name").as_string();
                    out.append_text("<|start|>assistant to=" + esc_header(fn_name) + "<|message|>" + render_atem(tc));
                    out.append_text((ti + 1 == tcs.size()) ? end_token : "<|eom|>");
                }
            } else if (!body.empty() || reasoning.empty()) {
                std::string recip = (msg.contains("recipient") && msg.at("recipient").is_string() && !msg.at("recipient").as_string().empty())
                    ? msg.at("recipient").as_string()
                    : "user";
                bool end_turn = false;
                if (recip == "user") end_turn = true;
                else if (recip == "self" || recip == "commentary") end_turn = false;
                else if (msg.contains("end_turn") && msg.at("end_turn").is_bool()) end_turn = msg.at("end_turn").as_bool();
                out.append_text("<|start|>assistant to=" + esc_header(recip) + "<|message|>");
                out.append_segments(body.segs);
                out.append_text(end_turn ? "<|eot|>" : "<|eom|>");
            }
        }
    }

    if (opts.add_generation_prompt) {
        out.append_text("<|start|>assistant");
    }
    return out.segs;
}

}

std::vector<std::string> extract_image_uris(const json::Array& messages) {
    std::vector<std::string> uris;
    for (const auto& msg : messages) {
        if (!msg.is_object() || !msg.contains("content")) continue;
        const auto& c = msg.at("content");
        if (!c.is_array()) continue;
        for (const auto& part : c.as_array()) {
            if (!part.is_object() || !part.contains("type") || !part.at("type").is_string()) continue;
            const std::string& ptype = part.at("type").as_string();
            if (ptype == "image" || ptype == "input_image" || ptype == "image_url") {
                std::string uri = get_image_uri_from_part(part);
                if (uri.empty()) throw std::runtime_error("Image content part missing URL/data URI");
                uris.push_back(std::move(uri));
            }
        }
    }
    return uris;
}

RenderedPrompt render_and_tokenize_chat(
    const Tokenizer& tok,
    const json::Array& messages,
    const json::Value* tools,
    const json::Value* response_format,
    const ChatRenderOptions& opts,
    const std::vector<int>& image_token_counts
) {
    std::vector<PromptSegment> segs = render_segments(messages, tools, response_format, opts);
    RenderedPrompt res;

    for (const auto& seg : segs) {
        if (!seg.is_image) {
            if (!seg.text.empty()) {
                auto encoded = tok.encode(seg.text, false, true);
                res.tokens.insert(res.tokens.end(), encoded.begin(), encoded.end());
            }
            continue;
        }
        const int img_idx = seg.image_index;
        if (img_idx < 0 || static_cast<size_t>(img_idx) >= image_token_counts.size()) {
            throw std::runtime_error("image_token_counts mismatch for image index " + std::to_string(img_idx));
        }
        const int n_img = image_token_counts[img_idx];
        res.tokens.push_back(kTokImgStart);
        ImageSpanRef ref;
        ref.token_offset = static_cast<int>(res.tokens.size());
        ref.n_tokens = n_img;
        ref.image_index = img_idx;
        res.image_refs.push_back(ref);
        res.tokens.insert(res.tokens.end(), static_cast<size_t>(n_img), kTokPatch);
        res.tokens.push_back(kTokImgEnd);
    }
    return res;
}

std::string today_iso_date() {
    std::time_t now = std::time(nullptr);
    std::tm tm_buf{};
    localtime_r(&now, &tm_buf);
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%04d-%02d-%02d",
                  tm_buf.tm_year + 1900, tm_buf.tm_mon + 1, tm_buf.tm_mday);
    return std::string(buf);
}

}
