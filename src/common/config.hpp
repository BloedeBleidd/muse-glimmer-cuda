#pragma once

#include "json_min.hpp"
#include <cstdlib>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace mge {

inline std::string default_model_root() {
    const char* env_root = std::getenv("MGE_MODEL_ROOT");
    return (env_root && env_root[0]) ? std::string(env_root) : "./models";
}

inline std::string default_model_dir() {
    const char* env_dir = std::getenv("MGE_MODEL_DIR");
    return (env_dir && env_dir[0]) ? std::string(env_dir) : (default_model_root() + "/exl3-hq-4.00bpw");
}

inline std::string default_dflash2_dir() {
    const char* env_dir = std::getenv("MGE_DFLASH2_DIR");
    return (env_dir && env_dir[0]) ? std::string(env_dir) : (default_model_root() + "/dflash2-exl3-2.8bpw");
}

inline std::string default_vision_exl3_path() {
    const char* env_path = std::getenv("MGE_VISION_EXL3");
    return (env_path && env_path[0]) ? std::string(env_path)
                                     : (default_model_root() + "/vision-exl3/model-vision-exl3.safetensors");
}

struct MuseGlimmerConfig {
    int num_hidden_layers = 52;
    int hidden_size = 6656;
    int intermediate_size = 19968;
    int vocab_size = 202048;
    int num_attention_heads = 32;
    int num_key_value_heads = 2;
    int head_dim = 128;
    int sliding_window = 2048;
    int bos_token_id = 200000;
    int eos_token_id = 200001;
    int pad_token_id = 200018;
    int image_token_id = 200092;
    float rms_norm_eps = 1e-5f;
    float post_norm_eps = 1e-8f;
    float qk_scale_factor = 3.87f;
    float output_multiplier = 0.19611613513818404f;
    float final_logit_softcapping = 20.0f;
    float default_rope_theta = 500000.0f;
    std::vector<bool> is_swa;
    std::vector<float> layer_rope_theta;

    int q_dim() const { return num_attention_heads * head_dim; }
    int kv_dim() const { return num_key_value_heads * head_dim; }
    int gqa_group() const { return num_attention_heads / num_key_value_heads; }

    static MuseGlimmerConfig load(const std::string& path) {
        auto root = json::parse_file(path);
        const auto& tc = root.at("text_config");
        MuseGlimmerConfig cfg;
        cfg.num_hidden_layers = static_cast<int>(tc.at("num_hidden_layers").as_i64());
        cfg.hidden_size = static_cast<int>(tc.at("hidden_size").as_i64());
        cfg.intermediate_size = static_cast<int>(tc.at("intermediate_size").as_i64());
        cfg.vocab_size = static_cast<int>(tc.at("vocab_size").as_i64());
        cfg.num_attention_heads = static_cast<int>(tc.at("num_attention_heads").as_i64());
        cfg.num_key_value_heads = static_cast<int>(tc.at("num_key_value_heads").as_i64());
        cfg.head_dim = static_cast<int>(tc.at("head_dim").as_i64());
        cfg.sliding_window = static_cast<int>(tc.at("sliding_window").as_i64());
        cfg.bos_token_id = static_cast<int>(tc.at("bos_token_id").as_i64());
        cfg.eos_token_id = static_cast<int>(tc.at("eos_token_id").as_i64());
        cfg.pad_token_id = static_cast<int>(tc.at("pad_token_id").as_i64());
        if (root.contains("image_token_id")) {
            cfg.image_token_id = static_cast<int>(root.at("image_token_id").as_i64());
        }
        cfg.rms_norm_eps = static_cast<float>(tc.at("rms_norm_eps").as_double());
        cfg.post_norm_eps = static_cast<float>(tc.at("post_norm_eps").as_double());
        cfg.qk_scale_factor = static_cast<float>(tc.at("qk_scale_factor").as_double());
        cfg.output_multiplier = static_cast<float>(tc.at("output_multiplier").as_double());
        cfg.final_logit_softcapping = static_cast<float>(tc.at("final_logit_softcapping").as_double());
        if (tc.contains("rope_parameters") && tc.at("rope_parameters").contains("rope_theta")) {
            cfg.default_rope_theta = static_cast<float>(tc.at("rope_parameters").at("rope_theta").as_double());
        }

        const auto& ltypes = tc.at("layer_types").as_array();
        const auto& lthetas = tc.at("layer_rope_theta").as_array();
        if (static_cast<int>(ltypes.size()) != cfg.num_hidden_layers ||
            static_cast<int>(lthetas.size()) != cfg.num_hidden_layers) {
            throw std::runtime_error("config.json layer_types/layer_rope_theta length mismatch");
        }
        cfg.is_swa.resize(cfg.num_hidden_layers);
        cfg.layer_rope_theta.resize(cfg.num_hidden_layers);
        for (int i = 0; i < cfg.num_hidden_layers; ++i) {
            const std::string& lt = ltypes[i].as_string();
            if (lt == "sliding_attention") cfg.is_swa[i] = true;
            else if (lt == "full_attention") cfg.is_swa[i] = false;
            else throw std::runtime_error("Unknown layer_type: " + lt);
            cfg.layer_rope_theta[i] = static_cast<float>(lthetas[i].as_double());
        }
        return cfg;
    }
};

}
