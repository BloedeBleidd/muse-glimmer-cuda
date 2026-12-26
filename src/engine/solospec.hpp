#pragma once

#include "../common/step_params.hpp"
#include "model.hpp"
#include <cstdint>
#include <functional>
#include <vector>

namespace mge {

class JsonConstraintController;

using TokenEmitCallback = std::function<bool(int32_t token_id)>;

constexpr int32_t kSoloSpecMaskTokenId = 201818;
constexpr int32_t kStopEos = 200001;
constexpr int32_t kStopEot = 200008;

struct SoloSpecProfile {
    int V = 8;
    int S = 4;
    int D = 12;
    bool r2_gate = false;

    int packed_rows() const { return V + S + D; }
    int lora_row_start() const { return V + S; }

    /**
     * @brief Validates profile dimensions against engine batch limits and SoloSpec topology rules.
     * @throws std::runtime_error If any dimension or combination is unsupported.
     */
    void validate() const;
};

struct SamplingParams {
    float temperature = 0.0f;
    int top_k = 64;
    float top_p = 0.95f;
    uint64_t seed = 42;
    float repetition_penalty = 1.0f;
    float presence_penalty = 0.0f;
    float frequency_penalty = 0.0f;

    bool has_penalties() const {
        return repetition_penalty != 1.0f || presence_penalty != 0.0f || frequency_penalty != 0.0f;
    }
};

struct SoloSpecResult {
    std::vector<int32_t> tokens;
    int rounds = 0;
    int emitted_in_rounds = 0;
    int sibling_hits = 0;
    int sibling_promotions = 0;
    int full_rounds = 0;
    double decode_seconds = 0.0;
    double ms_per_step = 0.0;
    double mean_accept = 0.0;
    double tok_per_s = 0.0;
};

/**
 * @brief Returns the speculative tree depth assigned to sibling slot `a`.
 * @param S Total sibling slot count (0, 1, 2, 3, or 4).
 * @param a Zero-based sibling slot index.
 * @return Depth offset relative to the verifier root.
 */
int sibling_depth(int S, int a);

/**
 * @brief Returns the candidate rank assigned to sibling slot `a`.
 * @param S Total sibling slot count (0, 1, 2, 3, or 4).
 * @param a Zero-based sibling slot index.
 * @return One-based rank among top candidates.
 */
int sibling_rank(int S, int a);

/**
 * @brief Builds `DeviceStepParams` for a One-Pass SoloSpec `[V, S, D]` forward step.
 * @param committed_len Current committed KV cache token count.
 * @param sliding_window Logical sliding-window size for SWA masking.
 * @param prof Validated SoloSpec batch profile.
 * @param enable_lora Enables SoloSpec LoRA injection on draft rows (`>= V + S`).
 * @return Populated parameter block ready for `MuseGlimmerEngine::forward_spec_batch`.
 */
DeviceStepParams build_vsd_step_params(
    int committed_len,
    int sliding_window,
    const SoloSpecProfile& prof,
    bool enable_lora
);

struct StochasticVerifyOut {
    int kept = 1;
    std::vector<int32_t> emitted;
};

/**
 * @brief Verifies draft proposals using lossless Leviathan rejection sampling on sparse top-K distributions.
 * @param proposal Candidate draft token IDs for positions `1..V-1` (padded with `mask_token_id` where invalid).
 * @param target_ids Sparse verifier top-K token IDs per step `0..V-1`.
 * @param target_probs Sparse verifier probabilities aligned with `target_ids`.
 * @param draft_prev_ids Sparse draft proposal token IDs from the previous step.
 * @param draft_prev_probs Sparse draft proposal probabilities aligned with `draft_prev_ids`.
 * @param mask_token_id Token ID denoting an unused or masked proposal slot.
 * @param max_emit Maximum number of tokens allowed to emit in this round.
 * @param rng_state Mutable PRNG state updated in place.
 * @return Accepted count (`1..V`) and emitted token IDs ending with the bonus/corrected token.
 */
StochasticVerifyOut speculative_verify_stochastic(
    const std::vector<int32_t>& proposal,
    const std::vector<std::vector<int32_t>>& target_ids,
    const std::vector<std::vector<float>>& target_probs,
    const std::vector<std::vector<int32_t>>& draft_prev_ids,
    const std::vector<std::vector<float>>& draft_prev_probs,
    int32_t mask_token_id,
    int max_emit,
    uint64_t& rng_state
);

/**
 * @brief Generates tokens using One-Pass SoloSpec speculative decoding starting from `first_token`.
 * @param engine Engine instance with SoloSpec adapter loaded and prompt prefilled.
 * @param first_token First token already produced by `MuseGlimmerEngine::prefill`.
 * @param max_new_tokens Maximum tokens to emit, including `first_token`.
 * @param prof Batch layout profile (`V, S, D`); stochastic mode automatically repacks unused sibling slots.
 * @param samp Sampling configuration (`temperature == 0` selects greedy decoding).
 * @param use_graph Enables CUDA Graph capture/replay for the speculative forward step.
 * @param on_token Optional callback invoked per emitted token; returning false stops generation cleanly.
 * @param constraint Optional deferred JSON constraint controller applied once entering `to=user`.
 * @param prompt_tokens Optional prefilled prompt token IDs used for zero-VRAM suffix lookup on empty verifier slots.
 * @return Emitted tokens and step/throughput telemetry.
 */
SoloSpecResult generate_solospec(
    MuseGlimmerEngine& engine,
    int32_t first_token,
    int max_new_tokens,
    const SoloSpecProfile& prof,
    const SamplingParams& samp,
    bool use_graph = true,
    TokenEmitCallback on_token = nullptr,
    JsonConstraintController* constraint = nullptr,
    const std::vector<int32_t>* prompt_tokens = nullptr
);

}
