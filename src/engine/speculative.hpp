#pragma once

#include "../common/step_params.hpp"
#include "model.hpp"
#include <cstdint>
#include <functional>
#include <vector>

namespace mge {

class JsonConstraintController;

using TokenEmitCallback = std::function<bool(int32_t token_id)>;

constexpr int32_t kStopEos = kEosToken0;
constexpr int32_t kStopEot = kEosToken1;

/**
 * @brief Token sampling and penalty configuration for autoregressive or speculative generation.
 */
struct SamplingParams {
    float temperature = 0.0f;
    int top_k = 0;
    float top_p = 0.95f;
    uint64_t seed = 0;
    float repetition_penalty = 1.0f;
    float presence_penalty = 0.0f;
    float frequency_penalty = 0.0f;

    bool has_gpu_penalties() const {
        return repetition_penalty != 1.0f || presence_penalty != 0.0f || frequency_penalty != 0.0f;
    }

    bool has_penalties() const {
        return has_gpu_penalties();
    }

    bool stochastic() const {
        return temperature > 1e-4f && top_k != 1;
    }
};

/**
 * @brief Telemetry and emitted token sequence produced by `generate_speculative`.
 */
struct SpecDecodeResult {
    std::vector<int32_t> tokens;
    int rounds = 0;
    int emitted_in_rounds = 0;
    int verbatim_rounds = 0;
    int full_rounds = 0;
    double decode_seconds = 0.0;
    double ms_per_step = 0.0;
    double mean_accept = 0.0;
    double tok_per_s = 0.0;
};

/**
 * @brief Generates tokens using DFlash-2 tree speculation (or M=1 fallback) with exact greedy/stochastic verification.
 * @param engine Engine instance with prompt prefilled and final prompt logits residing in `d_logits_m[0]`.
 * @param greedy_first_token Greedy argmax first token returned by `MuseGlimmerEngine::prefill`.
 * @param max_new_tokens Maximum tokens to emit, including the first token.
 * @param samp Sampling and penalty parameters (`temperature <= 1e-4` selects greedy decoding).
 * @param on_token Optional callback invoked per emitted token; returning false cancels generation cleanly.
 * @param constraint Optional deferred JSON constraint controller enforced once entering `to=user`.
 * @param prompt_tokens Optional prefilled prompt token IDs used for zero-VRAM 8-gram verbatim burst lookup.
 * @return Emitted tokens and step/throughput telemetry.
 */
SpecDecodeResult generate_speculative(
    MuseGlimmerEngine& engine,
    int32_t greedy_first_token,
    int max_new_tokens,
    const SamplingParams& samp,
    TokenEmitCallback on_token = nullptr,
    JsonConstraintController* constraint = nullptr,
    const std::vector<int32_t>* prompt_tokens = nullptr
);

}
