#include "solospec.hpp"
#include "../kernels/ops.cuh"
#include "../server/json_constraint.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <unordered_map>

namespace mge {

namespace {

inline bool is_stop_token(int32_t t) {
    return t == kStopEos || t == kStopEot;
}

inline double next_uniform01(uint64_t& state) {
    uint64_t z = (state += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    z = z ^ (z >> 31);
    return static_cast<double>(z >> 11) * (1.0 / 9007199254740992.0);
}

void logits_to_sparse_probs(
    const int32_t* ids,
    const float* vals,
    int n,
    float temperature,
    int top_k,
    float top_p,
    bool exclude_mask,
    int32_t mask_id,
    std::vector<int32_t>& out_ids,
    std::vector<float>& out_probs
) {
    out_ids.clear();
    out_probs.clear();
    const int k_lim = std::min(n, std::max(1, top_k));
    float max_l = -1e30f;
    for (int i = 0; i < n; ++i) {
        if (exclude_mask && ids[i] == mask_id) continue;
        max_l = std::max(max_l, vals[i]);
    }
    const float inv_t = 1.0f / std::max(temperature, 1e-6f);
    double sum = 0.0;
    for (int i = 0; i < n && static_cast<int>(out_ids.size()) < k_lim; ++i) {
        if (exclude_mask && ids[i] == mask_id) continue;
        const float p = std::exp((vals[i] - max_l) * inv_t);
        out_ids.push_back(ids[i]);
        out_probs.push_back(p);
        sum += p;
    }
    if (sum <= 0.0 || out_ids.empty()) return;
    double inv_sum = 1.0 / sum;
    double cum = 0.0;
    size_t keep = 0;
    for (size_t i = 0; i < out_probs.size(); ++i) {
        out_probs[i] = static_cast<float>(out_probs[i] * inv_sum);
        cum += out_probs[i];
        ++keep;
        if (top_p < 1.0f && cum >= static_cast<double>(top_p)) break;
    }
    out_ids.resize(keep);
    out_probs.resize(keep);
    double renorm = 0.0;
    for (float p : out_probs) renorm += p;
    if (renorm > 0.0) {
        for (float& p : out_probs) p = static_cast<float>(p / renorm);
    }
}

int32_t sample_sparse(
    const std::vector<int32_t>& ids,
    const std::vector<float>& probs,
    uint64_t& rng_state
) {
    if (ids.empty()) return 0;
    const double u = next_uniform01(rng_state);
    double c = 0.0;
    for (size_t i = 0; i < ids.size(); ++i) {
        c += probs[i];
        if (u < c) return ids[i];
    }
    return ids.back();
}

float lookup_prob(const std::vector<int32_t>& ids, const std::vector<float>& probs, int32_t tok) {
    for (size_t i = 0; i < ids.size(); ++i) {
        if (ids[i] == tok) return probs[i];
    }
    return 0.0f;
}

int32_t sample_residual(
    const std::vector<int32_t>& p_ids,
    const std::vector<float>& p_probs,
    const std::vector<int32_t>& q_ids,
    const std::vector<float>& q_probs,
    uint64_t& rng_state
) {
    std::vector<float> res(p_ids.size(), 0.0f);
    double sum = 0.0;
    for (size_t i = 0; i < p_ids.size(); ++i) {
        const float q = lookup_prob(q_ids, q_probs, p_ids[i]);
        const float r = std::max(0.0f, p_probs[i] - q);
        res[i] = r;
        sum += r;
    }
    if (sum <= 0.0) {
        return sample_sparse(p_ids, p_probs, rng_state);
    }
    const double u = next_uniform01(rng_state) * sum;
    double c = 0.0;
    for (size_t i = 0; i < p_ids.size(); ++i) {
        c += res[i];
        if (u < c && res[i] > 0.0f) return p_ids[i];
    }
    for (int i = static_cast<int>(p_ids.size()) - 1; i >= 0; --i) {
        if (res[i] > 0.0f) return p_ids[i];
    }
    return p_ids.back();
}

void fill_siblings(
    const std::vector<std::vector<int32_t>>& prev_topr_ids,
    const std::vector<uint8_t>& prev_topr_valid,
    int prev_kept,
    int S,
    int32_t mask_id,
    std::vector<int32_t>& sib_tokens,
    std::vector<uint8_t>& sib_valid
) {
    sib_tokens.assign(S, mask_id);
    sib_valid.assign(S, 0);
    if (S <= 0 || prev_kept < 1) return;

    for (int a = 0; a < S; ++a) {
        const int depth = sibling_depth(S, a);
        const int rank = sibling_rank(S, a);
        const int di = prev_kept + depth - 1;
        if (di < 0 || di >= static_cast<int>(prev_topr_ids.size()) || !prev_topr_valid[di]) continue;
        const int idx = rank - 1;
        if (idx < 0 || idx >= static_cast<int>(prev_topr_ids[di].size())) continue;
        const int32_t tok = prev_topr_ids[di][idx];
        if (tok < 0 || tok == mask_id || tok == prev_topr_ids[di].front()) continue;
        bool dup = false;
        for (int b = 0; b < a; ++b) {
            if (sib_valid[b] && sibling_depth(S, b) == depth && sib_tokens[b] == tok) {
                dup = true;
                break;
            }
        }
        if (dup) continue;
        sib_tokens[a] = tok;
        sib_valid[a] = 1;
    }
}

void extract_draft_topr(
    const int32_t* row_ids,
    int k,
    int32_t mask_id,
    int max_r,
    std::vector<int32_t>& out
) {
    out.clear();
    for (int i = 0; i < k && static_cast<int>(out.size()) < max_r; ++i) {
        if (row_ids[i] >= 0 && row_ids[i] != mask_id) {
            out.push_back(row_ids[i]);
        }
    }
}

constexpr int kMaxV = 12;
constexpr int kMaxD = 12;
constexpr int kMaxS = 4;

DeviceStepParams build_dynamic_vsd_step_params(
    int committed_len,
    int sliding_window,
    int cur_V,
    int cur_S,
    int active_S,
    int cur_D,
    bool enable_lora
) {
    if (cur_V < 1 || cur_V > kMaxV || cur_D < 1 || cur_D > kMaxD ||
        cur_S < 0 || active_S < 0 || active_S > cur_S || active_S > kMaxS) {
        throw std::runtime_error("build_dynamic_vsd_step_params: invalid dynamic V/S/D dimensions");
    }
    if (active_S > 0 && cur_V < 2) {
        throw std::runtime_error("build_dynamic_vsd_step_params: active siblings require cur_V >= 2");
    }
    if (active_S == 4 && cur_V < 3) {
        throw std::runtime_error("build_dynamic_vsd_step_params: active_S=4 requires cur_V >= 3");
    }
    const int M = cur_V + cur_S + cur_D;
    if (M <= 0 || M > kMaxSpecRows) {
        throw std::runtime_error("build_dynamic_vsd_step_params: V+S+D exceeds kMaxSpecRows");
    }

    DeviceStepParams p{};
    p.m = M;
    p.committed_len = committed_len;
    p.sliding_window = sliding_window;
    p.lora_row_start = enable_lora ? (cur_V + cur_S) : -1;
    p.use_in_flight_kv = 1;
    p.commit_count = 0;

    for (int r = 0; r < cur_V; ++r) {
        p.pos[r] = committed_len + r;
        p.batch_mask[r] = (1u << (r + 1)) - 1u;
    }
    for (int a = 0; a < cur_S; ++a) {
        const int row = cur_V + a;
        if (a < active_S) {
            const int depth = sibling_depth(active_S, a);
            p.pos[row] = committed_len + depth;
            p.batch_mask[row] = ((1u << depth) - 1u) | (1u << row);
        } else {
            p.pos[row] = committed_len + 1;
            p.batch_mask[row] = 1u | (1u << row);
        }
    }
    const uint32_t v_bits = (1u << cur_V) - 1u;
    const uint32_t d_bits = ((1u << cur_D) - 1u) << (cur_V + cur_S);
    for (int di = 0; di < cur_D; ++di) {
        const int row = cur_V + cur_S + di;
        p.pos[row] = committed_len + di + 1;
        p.batch_mask[row] = v_bits | d_bits;
    }
    return p;
}

class PromptLookupIndex {
public:
    static constexpr size_t kTableSize = 65536;
    static constexpr size_t kTableMask = kTableSize - 1;
    static constexpr size_t kMaxPromptWindow = 65536;

    PromptLookupIndex(const std::vector<int32_t>* prompt_tokens, int32_t first_token, int max_new_tokens)
        : table_(kTableSize, -1) {
        const size_t p_total = prompt_tokens ? prompt_tokens->size() : 0;
        const size_t p_start = (p_total > kMaxPromptWindow) ? (p_total - kMaxPromptWindow) : 0;
        const size_t p_copy = p_total - p_start;
        hist_.reserve(p_copy + static_cast<size_t>(std::max(1, max_new_tokens)));
        if (prompt_tokens && p_copy > 0) {
            for (size_t i = p_start; i < p_total; ++i) {
                push((*prompt_tokens)[i]);
            }
        }
        push(first_token);
    }

    void push(int32_t tok) {
        const int32_t idx = static_cast<int32_t>(hist_.size());
        hist_.push_back(tok);
        if (idx >= 4) {
            table_[hash4(hist_[idx - 4], hist_[idx - 3], hist_[idx - 2], hist_[idx - 1])] = idx;
        }
    }

    int32_t find_continuation_exact(int n_gram, const std::vector<int32_t>& proposal, int first_empty) const {
        const size_t extra = static_cast<size_t>(first_empty - 1);
        if (hist_.size() + extra < static_cast<size_t>(n_gram)) return -1;
        auto at_end = [&](int back) -> int32_t {
            if (back < static_cast<int>(extra)) {
                return proposal[first_empty - 1 - back];
            }
            const size_t h_back = static_cast<size_t>(back) - extra;
            return hist_[hist_.size() - 1 - h_back];
        };
        const int32_t c0 = at_end(3);
        const int32_t c1 = at_end(2);
        const int32_t c2 = at_end(1);
        const int32_t c3 = at_end(0);
        const int32_t pos = table_[hash4(c0, c1, c2, c3)];
        if (pos < n_gram || static_cast<size_t>(pos) >= hist_.size()) return -1;
        for (int k = 0; k < n_gram; ++k) {
            if (hist_[pos - 1 - k] != at_end(k)) return -1;
        }
        return pos;
    }

    size_t size() const { return hist_.size(); }
    int32_t operator[](size_t i) const { return hist_[i]; }

private:
    static inline size_t hash4(int32_t a, int32_t b, int32_t c, int32_t d) {
        uint64_t h = static_cast<uint64_t>(static_cast<uint32_t>(a));
        h = (h * 0x9e3779b97f4a7c15ull) ^ static_cast<uint64_t>(static_cast<uint32_t>(b));
        h = (h * 0xbf58476d1ce4e5b9ull) ^ static_cast<uint64_t>(static_cast<uint32_t>(c));
        h = (h * 0x94d049bb133111ebull) ^ static_cast<uint64_t>(static_cast<uint32_t>(d));
        h ^= h >> 33;
        return static_cast<size_t>(h) & kTableMask;
    }

    std::vector<int32_t> hist_;
    std::vector<int32_t> table_;
};

struct TokenPenaltyState {
    bool active = false;
    bool use_rep = false;
    bool use_pf = false;
    float rep_penalty = 1.0f;
    float pres_penalty = 0.0f;
    float freq_penalty = 0.0f;
    int vocab_size = 0;
    std::vector<uint8_t> rep_seen;
    std::vector<uint16_t> gen_counts;

    void init(
        const SamplingParams& samp,
        int vocab,
        const std::vector<int32_t>* prompt_tokens,
        int32_t first_token
    ) {
        rep_penalty = samp.repetition_penalty;
        pres_penalty = samp.presence_penalty;
        freq_penalty = samp.frequency_penalty;
        use_rep = (rep_penalty != 1.0f);
        use_pf = (pres_penalty != 0.0f || freq_penalty != 0.0f);
        active = use_rep || use_pf;
        vocab_size = std::max(0, std::min(vocab, 200000));
        if (!active || vocab_size == 0) {
            active = false;
            return;
        }
        if (use_rep) {
            rep_seen.assign(vocab_size, 0);
            if (prompt_tokens) {
                for (int32_t t : *prompt_tokens) {
                    if (t >= 0 && t < vocab_size) rep_seen[t] = 1;
                }
            }
        }
        if (use_pf) {
            gen_counts.assign(vocab_size, 0);
        }
        record(first_token);
    }

    void record(int32_t tok) {
        if (!active || tok < 0 || tok >= vocab_size) return;
        if (use_rep) rep_seen[tok] = 1;
        if (use_pf && gen_counts[tok] < std::numeric_limits<uint16_t>::max()) ++gen_counts[tok];
    }

    float apply(int32_t tok, float logit) const {
        if (!active || tok < 0 || tok >= vocab_size) return logit;
        float v = logit;
        if (use_rep && rep_seen[tok]) {
            v = (v > 0.0f) ? (v / rep_penalty) : (v * rep_penalty);
        }
        if (use_pf) {
            const uint16_t c = gen_counts[tok];
            if (c > 0) {
                v -= (pres_penalty + freq_penalty * static_cast<float>(c));
            }
        }
        return v;
    }
};

void apply_penalties_to_topk(
    const int32_t* ids,
    const float* vals,
    int k,
    const TokenPenaltyState& pen,
    std::vector<int32_t>& out_ids,
    std::vector<float>& out_vals
) {
    out_ids.resize(k);
    out_vals.resize(k);
    std::vector<int> order(k);
    for (int i = 0; i < k; ++i) {
        order[i] = i;
        out_vals[i] = pen.apply(ids[i], vals[i]);
    }
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        return out_vals[a] > out_vals[b];
    });
    std::vector<float> sorted_vals(k);
    for (int i = 0; i < k; ++i) {
        out_ids[i] = ids[order[i]];
        sorted_vals[i] = out_vals[order[i]];
    }
    out_vals.swap(sorted_vals);
}

}

void SoloSpecProfile::validate() const {
    if (V < 2 || V > 12 || D < 2 || D > 12) {
        throw std::runtime_error("SoloSpecProfile requires 2 <= V,D <= 12");
    }
    if (S != 0 && S != 2 && S != 3 && S != 4) {
        throw std::runtime_error("SoloSpecProfile requires S in {0, 2, 3, 4}");
    }
    if (S == 4 && V < 3) {
        throw std::runtime_error("SoloSpecProfile S=4 requires V >= 3");
    }
    if (packed_rows() > kMaxSpecRows) {
        throw std::runtime_error("SoloSpecProfile V+S+D exceeds kMaxSpecRows (24)");
    }
}

int sibling_depth(int S, int a) {
    if (a < 0 || a >= S) return -1;
    if (S == 4) return (a == 3) ? 2 : 1;
    if (S >= 1 && S <= 3) return 1;
    return -1;
}

int sibling_rank(int S, int a) {
    if (a < 0 || a >= S) return -1;
    if (S == 4) return (a == 3) ? 2 : (2 + a);
    if (S >= 1 && S <= 3) return 2 + a;
    return -1;
}

DeviceStepParams build_vsd_step_params(
    int committed_len,
    int sliding_window,
    const SoloSpecProfile& prof,
    bool enable_lora
) {
    prof.validate();
    const int V = prof.V;
    const int S = prof.S;
    const int D = prof.D;
    const int M = prof.packed_rows();

    DeviceStepParams p{};
    p.m = M;
    p.committed_len = committed_len;
    p.sliding_window = sliding_window;
    p.lora_row_start = enable_lora ? (V + S) : -1;
    p.use_in_flight_kv = 1;
    p.commit_count = 0;

    for (int r = 0; r < V; ++r) {
        p.pos[r] = committed_len + r;
        p.batch_mask[r] = (1u << (r + 1)) - 1u;
    }
    for (int a = 0; a < S; ++a) {
        const int depth = sibling_depth(S, a);
        const int row = V + a;
        p.pos[row] = committed_len + depth;
        p.batch_mask[row] = ((1u << depth) - 1u) | (1u << row);
    }
    const uint32_t v_bits = (1u << V) - 1u;
    const uint32_t d_bits = ((1u << D) - 1u) << (V + S);
    for (int di = 0; di < D; ++di) {
        const int row = V + S + di;
        p.pos[row] = committed_len + di + 1;
        p.batch_mask[row] = v_bits | d_bits;
    }
    return p;
}

StochasticVerifyOut speculative_verify_stochastic(
    const std::vector<int32_t>& proposal,
    const std::vector<std::vector<int32_t>>& target_ids,
    const std::vector<std::vector<float>>& target_probs,
    const std::vector<std::vector<int32_t>>& draft_prev_ids,
    const std::vector<std::vector<float>>& draft_prev_probs,
    int32_t mask_token_id,
    int max_emit,
    uint64_t& rng_state
) {
    const int V = static_cast<int>(proposal.size());
    StochasticVerifyOut out;
    out.kept = 0;
    out.emitted.clear();

    for (int r = 0; r < V && static_cast<int>(out.emitted.size()) < max_emit; ++r) {
        if (r == V - 1) {
            const int32_t bonus = sample_sparse(target_ids[r], target_probs[r], rng_state);
            out.emitted.push_back(bonus);
            out.kept = r + 1;
            return out;
        }
        const int32_t x = proposal[r + 1];
        const bool have_draft = (x != mask_token_id) &&
                                (r < static_cast<int>(draft_prev_ids.size())) &&
                                !draft_prev_ids[r].empty();
        if (!have_draft) {
            const int32_t tok = sample_sparse(target_ids[r], target_probs[r], rng_state);
            out.emitted.push_back(tok);
            out.kept = r + 1;
            return out;
        }
        const float px = lookup_prob(target_ids[r], target_probs[r], x);
        const float qx = lookup_prob(draft_prev_ids[r], draft_prev_probs[r], x);
        const double accept_p = (qx > 0.0f) ? std::min(1.0, static_cast<double>(px) / static_cast<double>(qx)) : 0.0;
        const double u = next_uniform01(rng_state);
        if (u < accept_p) {
            out.emitted.push_back(x);
            out.kept = r + 1;
            if (is_stop_token(x)) return out;
        } else {
            const int32_t tok = sample_residual(
                target_ids[r], target_probs[r], draft_prev_ids[r], draft_prev_probs[r], rng_state);
            out.emitted.push_back(tok);
            out.kept = r + 1;
            return out;
        }
    }
    return out;
}

SoloSpecResult generate_solospec(
    MuseGlimmerEngine& engine,
    int32_t first_token,
    int max_new_tokens,
    const SoloSpecProfile& prof,
    const SamplingParams& samp,
    bool use_graph,
    TokenEmitCallback on_token,
    JsonConstraintController* constraint,
    const std::vector<int32_t>* prompt_tokens
) {
    prof.validate();
    if (!engine.has_solospec()) {
        throw std::runtime_error("generate_solospec: SoloSpec adapter is not loaded");
    }
    const int32_t mask_id = engine.solospec().mask_token_id;
    const bool greedy = (samp.temperature <= 0.0f);
    SoloSpecProfile eff_prof = prof;
    if (!greedy && prof.S > 0) {
        int add_v = std::min(prof.S / 2, 12 - prof.V);
        int add_d = std::min(prof.S - add_v, 12 - prof.D);
        int rem = prof.S - add_v - add_d;
        add_v += std::min(rem, 12 - prof.V - add_v);
        eff_prof.V += add_v;
        eff_prof.D += add_d;
        eff_prof.S = prof.S - add_v - add_d;
        eff_prof.validate();
    }
    const int V = eff_prof.V;
    const int S = eff_prof.S;
    const int D = eff_prof.D;
    const int M = eff_prof.packed_rows();
    const int trained_w = std::min(kMaxD, std::max(2, engine.solospec().trained_width));
    const bool has_pen = samp.has_penalties();
    const int topk_k = (greedy && !constraint && !has_pen) ? 5 : ops::kMaxTopK;

    SoloSpecResult res;
    res.tokens.reserve(max_new_tokens);
    res.tokens.push_back(first_token);

    if (constraint) {
        constraint->commit_token(first_token);
    }
    if (on_token && !on_token(first_token)) {
        return res;
    }

    if (max_new_tokens <= 1 || is_stop_token(first_token)) {
        return res;
    }

    const int max_v_cap = std::min(kMaxV, std::max(1, M - 2));
    const int max_burst_v = (greedy && M >= 14) ? std::min(max_v_cap, M - 4) : std::min(max_v_cap, V);

    std::vector<int32_t> proposal(kMaxV, mask_id);
    std::vector<int32_t> ver_proposal;
    ver_proposal.reserve(kMaxV);
    proposal[0] = first_token;
    std::vector<int32_t> sib_tokens(kMaxS, mask_id);
    std::vector<uint8_t> sib_valid(kMaxS, 0);

    std::vector<int32_t> batch_ids(M, mask_id);
    std::vector<int32_t> topk_ids(M * topk_k);
    std::vector<float> topk_vals(M * topk_k);
    std::vector<int32_t> src_rows(kMaxSpecRows), dst_pos(kMaxSpecRows);

    std::vector<std::vector<int32_t>> draft_topr_ids(kMaxD);
    std::vector<uint8_t> draft_topr_valid(kMaxD, 0);
    std::vector<int32_t> draft_next(kMaxD, -1);

    std::vector<std::vector<int32_t>> prev_draft_ids(kMaxV - 1);
    std::vector<std::vector<float>> prev_draft_probs(kMaxV - 1);
    std::vector<std::vector<int32_t>> cur_d_ids(kMaxD);
    std::vector<std::vector<float>> cur_d_probs(kMaxD);
    std::vector<std::vector<int32_t>> ver_ids(kMaxV);
    std::vector<std::vector<float>> ver_probs(kMaxV);
    std::vector<float> full_logits;
    std::vector<int32_t> pen_ids;
    std::vector<float> pen_vals;
    uint64_t rng_state = samp.seed;
    TokenPenaltyState pen;
    pen.init(samp, std::min(engine.config().vocab_size, engine.config().bos_token_id > 0 ? engine.config().bos_token_id : 200000), prompt_tokens, first_token);

    int cur_V = V;
    int cur_S = S;
    int active_S = 0;
    int cur_D = D;
    int prev_cur_D = 0;
    bool used_lookup_override = false;
    PromptLookupIndex lookup(prompt_tokens, first_token, max_new_tokens);

    auto fill_from_lookup = [&](bool record_dirac_q) {
        used_lookup_override = false;
        if (!record_dirac_q) {
            const int32_t m8 = lookup.find_continuation_exact(8, proposal, 1);
            if (m8 >= 0) {
                int filled = 0;
                bool hit_stop = false;
                for (int t = 1; t < max_burst_v; ++t) {
                    const size_t p = static_cast<size_t>(m8) + static_cast<size_t>(t - 1);
                    if (p >= lookup.size()) break;
                    const int32_t cand = lookup[p];
                    if (cand < 0 || cand == mask_id) break;
                    if (is_stop_token(cand)) {
                        hit_stop = true;
                        break;
                    }
                    proposal[t] = cand;
                    ++filled;
                }
                if (filled > 0) {
                    used_lookup_override = true;
                    for (int t = 1 + filled; t < kMaxV; ++t) {
                        proposal[t] = mask_id;
                    }
                    if (hit_stop || 1 + filled >= V) {
                        return;
                    }
                }
            }
            if (!used_lookup_override) {
                const int32_t m6 = lookup.find_continuation_exact(6, proposal, 1);
                if (m6 >= 0) {
                    const int32_t first_cand = lookup[static_cast<size_t>(m6)];
                    if (first_cand >= 0 && first_cand != mask_id && !is_stop_token(first_cand) &&
                        (proposal[1] == mask_id || proposal[1] == first_cand)) {
                        int filled = 0;
                        bool hit_stop = false;
                        for (int t = 1; t < V; ++t) {
                            const size_t p = static_cast<size_t>(m6) + static_cast<size_t>(t - 1);
                            if (p >= lookup.size()) break;
                            const int32_t cand = lookup[p];
                            if (cand < 0 || cand == mask_id) break;
                            if (is_stop_token(cand)) {
                                hit_stop = true;
                                break;
                            }
                            proposal[t] = cand;
                            ++filled;
                        }
                        if (filled > 0) {
                            used_lookup_override = true;
                            for (int t = 1 + filled; t < kMaxV; ++t) {
                                proposal[t] = mask_id;
                            }
                            if (hit_stop || 1 + filled >= V) {
                                return;
                            }
                        }
                    }
                }
            }
        }
        int first_empty = 1;
        while (first_empty < V && proposal[first_empty] != mask_id) {
            ++first_empty;
        }
        if (first_empty >= V) return;
        const int32_t match_pos = lookup.find_continuation_exact(4, proposal, first_empty);
        if (match_pos < 0) return;
        for (int t = first_empty; t < V; ++t) {
            const size_t p = static_cast<size_t>(match_pos) + static_cast<size_t>(t - first_empty);
            if (p >= lookup.size()) break;
            const int32_t cand = lookup[p];
            if (cand < 0 || cand == mask_id || is_stop_token(cand)) break;
            proposal[t] = cand;
            if (record_dirac_q) {
                prev_draft_ids[t - 1].assign(1, cand);
                prev_draft_probs[t - 1].assign(1, 1.0f);
            }
        }
    };

    auto pack_round_layout = [&](bool have_prev_draft, int prev_emitted) {
        int filled_v = 1;
        while (filled_v < max_v_cap && proposal[filled_v] != mask_id) {
            ++filled_v;
        }
        sib_tokens.assign(kMaxS, mask_id);
        sib_valid.assign(kMaxS, 0);

        if (!greedy) {
            cur_V = filled_v;
            const int rem = M - cur_V;
            cur_D = std::min(trained_w, rem);
            cur_S = rem - cur_D;
            active_S = 0;
            return;
        }

        if (filled_v > V) {
            cur_V = filled_v;
            const int rem = M - cur_V;
            cur_D = std::min(trained_w, rem);
            cur_S = rem - cur_D;
            int cand_S = (have_prev_draft && S > 0 && cur_S > 0) ? std::min(S, cur_S) : 0;
            if (cand_S == 4 && cur_V < 3) cand_S = 3;
            if (cand_S > 0) {
                std::vector<int32_t> raw_sib(cand_S, mask_id);
                std::vector<uint8_t> raw_val(cand_S, 0);
                fill_siblings(draft_topr_ids, draft_topr_valid, prev_emitted, cand_S, mask_id, raw_sib, raw_val);
                if (cand_S == 4 && cur_V >= 3 && raw_val[3]) {
                    active_S = 4;
                    for (int a = 0; a < 4; ++a) {
                        sib_tokens[a] = raw_sib[a];
                        sib_valid[a] = raw_val[a];
                    }
                } else {
                    int k = 0;
                    for (int a = 0; a < cand_S; ++a) {
                        if (raw_val[a] && sibling_depth(cand_S, a) == 1) {
                            sib_tokens[k] = raw_sib[a];
                            sib_valid[k] = 1;
                            ++k;
                        }
                    }
                    active_S = k;
                }
            } else {
                active_S = 0;
            }
            return;
        }

        cur_V = V;
        cur_S = S;
        cur_D = D;
        if (have_prev_draft && S > 0) {
            active_S = S;
            fill_siblings(draft_topr_ids, draft_topr_valid, prev_emitted, S, mask_id, sib_tokens, sib_valid);
            if (used_lookup_override && prev_emitted >= 1 && prev_emitted < prev_cur_D &&
                draft_topr_valid[prev_emitted] && draft_next[prev_emitted] != proposal[1] &&
                draft_next[prev_emitted] >= 0 && draft_next[prev_emitted] != mask_id) {
                const int32_t s_top1 = draft_next[prev_emitted];
                bool already = false;
                int empty_d1 = -1;
                int last_d1 = -1;
                for (int a = 0; a < S; ++a) {
                    if (sibling_depth(S, a) != 1) continue;
                    last_d1 = a;
                    if (sib_valid[a] && sib_tokens[a] == s_top1) {
                        already = true;
                        break;
                    }
                    if (!sib_valid[a] && empty_d1 < 0) {
                        empty_d1 = a;
                    }
                }
                if (!already) {
                    const int slot = (empty_d1 >= 0) ? empty_d1 : last_d1;
                    if (slot >= 0) {
                        sib_tokens[slot] = s_top1;
                        sib_valid[slot] = 1;
                    }
                }
            }
        } else {
            active_S = 0;
        }
    };

    fill_from_lookup(!greedy);
    pack_round_layout(false, 0);

    struct PendingCommit {
        MuseGlimmerEngine& eng;
        int count = 0;
        int32_t src[kMaxSpecRows]{};
        int32_t dst[kMaxSpecRows]{};

        int logical_len() const { return eng.committed_len() + count; }

        void stage(int n, const int32_t* s, const int32_t* d) {
            count = n;
            for (int i = 0; i < n; ++i) {
                src[i] = s[i];
                dst[i] = d[i];
            }
        }

        void attach_to(DeviceStepParams& sp) {
            sp.commit_count = count;
            for (int i = 0; i < count; ++i) {
                sp.commit_src_row[i] = src[i];
                sp.commit_dst_pos[i] = dst[i];
            }
            count = 0;
        }

        void flush_now() {
            if (count > 0) {
                const int n = count;
                count = 0;
                eng.commit_spec_rows(n, src, dst);
            }
        }

        ~PendingCommit() {
            try { flush_now(); } catch (...) {}
        }
    } pending_commit{engine};

    auto t_start = std::chrono::high_resolution_clock::now();
    int32_t pending = first_token;
    bool aborted = false;

    auto pick_constrained_full_vocab = [&](int r, int base, bool is_greedy_mode) -> int32_t {
        if (r > 0) {
            for (int i = 0; i < r; ++i) {
                src_rows[i] = i;
                dst_pos[i] = base + i;
            }
            engine.commit_spec_rows(r, src_rows.data(), dst_pos.data());
        }
        engine.step_token_logits(proposal[r], base + r, full_logits);
        const int vocab = engine.config().vocab_size;
        if (is_greedy_mode) {
            int32_t best_id = kStopEot;
            float best_v = -std::numeric_limits<float>::infinity();
            for (int32_t tid = 0; tid < vocab; ++tid) {
                if (tid == mask_id) continue;
                const float lv = has_pen ? pen.apply(tid, full_logits[tid]) : full_logits[tid];
                if (lv > best_v && constraint->allow_token(tid)) {
                    best_v = lv;
                    best_id = tid;
                }
            }
            return best_id;
        }
        std::vector<std::pair<float, int32_t>> valid_cands;
        for (int32_t tid = 0; tid < vocab; ++tid) {
            if (tid == mask_id) continue;
            if (constraint->allow_token(tid)) {
                const float lv = has_pen ? pen.apply(tid, full_logits[tid]) : full_logits[tid];
                valid_cands.emplace_back(lv, tid);
            }
        }
        if (valid_cands.empty()) return kStopEot;
        const size_t keep = std::min<size_t>(valid_cands.size(), std::max(1, std::min(samp.top_k, ops::kMaxTopK)));
        std::partial_sort(valid_cands.begin(), valid_cands.begin() + keep, valid_cands.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        std::vector<int32_t> c_ids(keep);
        std::vector<float> c_vals(keep);
        for (size_t i = 0; i < keep; ++i) {
            c_ids[i] = valid_cands[i].second;
            c_vals[i] = valid_cands[i].first;
        }
        std::vector<int32_t> p_ids;
        std::vector<float> p_probs;
        logits_to_sparse_probs(c_ids.data(), c_vals.data(), static_cast<int>(keep),
                               samp.temperature, samp.top_k, samp.top_p, true, mask_id, p_ids, p_probs);
        return sample_sparse(p_ids, p_probs, rng_state);
    };

    while (static_cast<int>(res.tokens.size()) < max_new_tokens && !is_stop_token(pending) && !aborted) {
        const int base = pending_commit.logical_len();
        if (base + M > engine.max_seq()) break;

        const int round_V = cur_V;
        const int round_S = cur_S;
        const int round_act_S = active_S;
        const int round_D = cur_D;
        for (int r = 0; r < round_V; ++r) batch_ids[r] = proposal[r];
        for (int a = 0; a < round_S; ++a) {
            batch_ids[round_V + a] = (greedy && a < round_act_S && sib_valid[a]) ? sib_tokens[a] : mask_id;
        }
        for (int di = 0; di < round_D; ++di) batch_ids[round_V + round_S + di] = mask_id;

        DeviceStepParams sp = build_dynamic_vsd_step_params(
            base, engine.config().sliding_window, round_V, round_S, round_act_S, round_D, true);
        pending_commit.attach_to(sp);
        engine.forward_spec_batch(
            batch_ids.data(), sp, topk_k, use_graph,
            topk_ids.data(), topk_vals.data());
        ++res.rounds;

        if (greedy) {
            int kept = 0;
            bool used_fallback = false;
            do {
                int32_t t = -1;
                const int32_t* row_ids = topk_ids.data() + kept * topk_k;
                if (has_pen) {
                    apply_penalties_to_topk(row_ids, topk_vals.data() + kept * topk_k, topk_k, pen, pen_ids, pen_vals);
                    row_ids = pen_ids.data();
                }
                if (!constraint || !constraint->is_active()) {
                    for (int k = 0; k < topk_k; ++k) {
                        if (row_ids[k] != mask_id) {
                            t = row_ids[k];
                            break;
                        }
                    }
                    if (t < 0) t = row_ids[0];
                } else {
                    for (int k = 0; k < topk_k; ++k) {
                        int32_t cand = row_ids[k];
                        if (cand != mask_id && constraint->allow_token(cand)) {
                            t = cand;
                            break;
                        }
                    }
                    if (t < 0) {
                        t = pick_constrained_full_vocab(kept, base, true);
                        used_fallback = true;
                    }
                }
                if (t == mask_id) {
                    throw std::runtime_error("SoloSpec verifier emitted MASK token");
                }
                pending = t;
                res.tokens.push_back(pending);
                lookup.push(pending);
                pen.record(pending);
                if (constraint) constraint->commit_token(pending);
                if (on_token && !on_token(pending)) aborted = true;
                ++kept;
                if (used_fallback || aborted) break;
            } while (kept < round_V &&
                     static_cast<int>(res.tokens.size()) < max_new_tokens &&
                     !is_stop_token(pending) &&
                     pending == proposal[kept]);

            if (used_fallback) {
                res.emitted_in_rounds += kept;
                if (aborted || static_cast<int>(res.tokens.size()) >= max_new_tokens || is_stop_token(pending)) {
                    break;
                }
                proposal.assign(kMaxV, mask_id);
                proposal[0] = pending;
                prev_cur_D = 0;
                fill_from_lookup(false);
                pack_round_layout(false, 0);
                continue;
            }

            const int j = kept;
            const bool full = (kept == round_V);
            const bool stopped = aborted || (!full && (static_cast<int>(res.tokens.size()) >= max_new_tokens || is_stop_token(pending)));
            const bool mismatch = !full && !stopped;
            if (full) ++res.full_rounds;

            for (int di = 0; di < kMaxD; ++di) {
                if (di == 0 || di >= round_D) {
                    draft_topr_ids[di].clear();
                    draft_topr_valid[di] = 0;
                    draft_next[di] = -1;
                } else {
                    const int brow = round_V + round_S + di;
                    const int32_t* d_row_ids = topk_ids.data() + brow * topk_k;
                    if (has_pen) {
                        apply_penalties_to_topk(d_row_ids, topk_vals.data() + brow * topk_k, topk_k, pen, pen_ids, pen_vals);
                        d_row_ids = pen_ids.data();
                    }
                    extract_draft_topr(d_row_ids, topk_k, mask_id, 4, draft_topr_ids[di]);
                    draft_topr_valid[di] = draft_topr_ids[di].empty() ? 0 : 1;
                    draft_next[di] = draft_topr_valid[di] ? draft_topr_ids[di][0] : -1;
                }
            }
            prev_cur_D = round_D;

            int hit_a = -1;
            int32_t hit_y = -1;
            bool promoted = false;
            if (mismatch && round_act_S > 0) {
                for (int a = 0; a < round_act_S; ++a) {
                    if (sibling_depth(round_act_S, a) == j && sib_valid[a] && sib_tokens[a] == pending) {
                        const int srow = round_V + a;
                        const int32_t* s_row_ids = topk_ids.data() + srow * topk_k;
                        if (has_pen) {
                            apply_penalties_to_topk(s_row_ids, topk_vals.data() + srow * topk_k, topk_k, pen, pen_ids, pen_vals);
                            s_row_ids = pen_ids.data();
                        }
                        int32_t y = -1;
                        for (int k = 0; k < topk_k; ++k) {
                            if (s_row_ids[k] != mask_id) {
                                y = s_row_ids[k];
                                break;
                            }
                        }
                        if (y >= 0 && y != mask_id && (!constraint || !constraint->is_active() || constraint->allow_token(y))) {
                            hit_a = a;
                            hit_y = y;
                            break;
                        }
                    }
                }
            }
            if (hit_a >= 0) {
                ++res.sibling_hits;
                const bool termcap_y = is_stop_token(hit_y) || (static_cast<int>(res.tokens.size()) + 1 >= max_new_tokens);
                if (!prof.r2_gate || termcap_y || j >= round_D || draft_next[j] != hit_y) {
                    promoted = true;
                }
            }

            int emitted = kept;
            if (promoted) {
                pending = hit_y;
                res.tokens.push_back(pending);
                lookup.push(pending);
                pen.record(pending);
                if (constraint) constraint->commit_token(pending);
                if (on_token && !on_token(pending)) aborted = true;
                ++emitted;
                ++res.sibling_promotions;
                for (int r = 0; r < j; ++r) {
                    src_rows[r] = r;
                    dst_pos[r] = base + r;
                }
                src_rows[j] = round_V + hit_a;
                dst_pos[j] = base + j;
                pending_commit.stage(emitted, src_rows.data(), dst_pos.data());
            } else {
                for (int r = 0; r < kept; ++r) {
                    src_rows[r] = r;
                    dst_pos[r] = base + r;
                }
                pending_commit.stage(kept, src_rows.data(), dst_pos.data());
            }
            res.emitted_in_rounds += emitted;

            if (aborted || static_cast<int>(res.tokens.size()) >= max_new_tokens || is_stop_token(pending)) {
                break;
            }

            proposal.assign(kMaxV, mask_id);
            proposal[0] = pending;
            for (int t = 1; t < V; ++t) {
                const int idx = promoted ? (j + t) : (kept + t - 1);
                if (idx >= 1 && idx < round_D && draft_topr_valid[idx]) {
                    proposal[t] = draft_next[idx];
                } else {
                    break;
                }
            }
            fill_from_lookup(false);
            pack_round_layout(true, emitted);
        } else {
            if (!has_pen && (!constraint || !constraint->is_active())) {
                for (int r = 0; r < round_V; ++r) {
                    logits_to_sparse_probs(
                        topk_ids.data() + r * topk_k, topk_vals.data() + r * topk_k, topk_k,
                        samp.temperature, samp.top_k, samp.top_p, true, mask_id,
                        ver_ids[r], ver_probs[r]);
                }
                for (int di = 1; di < kMaxD; ++di) {
                    if (di >= round_D) {
                        cur_d_ids[di].clear();
                        cur_d_probs[di].clear();
                    } else {
                        const int brow = round_V + round_S + di;
                        logits_to_sparse_probs(
                            topk_ids.data() + brow * topk_k, topk_vals.data() + brow * topk_k, topk_k,
                            samp.temperature, samp.top_k, samp.top_p, true, mask_id,
                            cur_d_ids[di], cur_d_probs[di]);
                    }
                }

                const int rem = max_new_tokens - static_cast<int>(res.tokens.size());
                ver_proposal.assign(proposal.begin(), proposal.begin() + round_V);
                StochasticVerifyOut vo = speculative_verify_stochastic(
                    ver_proposal, ver_ids, ver_probs, prev_draft_ids, prev_draft_probs,
                    mask_id, rem, rng_state);

                int emitted_actual = 0;
                for (int32_t t : vo.emitted) {
                    if (t == mask_id) throw std::runtime_error("SoloSpec stochastic verifier emitted MASK");
                    res.tokens.push_back(t);
                    lookup.push(t);
                    pen.record(t);
                    pending = t;
                    ++emitted_actual;
                    if (constraint) constraint->commit_token(t);
                    if (on_token && !on_token(t)) {
                        aborted = true;
                        break;
                    }
                    if (constraint && constraint->is_active()) {
                        break;
                    }
                }
                const int kept = emitted_actual;
                if (kept == round_V) ++res.full_rounds;
                for (int r = 0; r < kept; ++r) {
                    src_rows[r] = r;
                    dst_pos[r] = base + r;
                }
                pending_commit.stage(kept, src_rows.data(), dst_pos.data());
                res.emitted_in_rounds += kept;

                if (aborted || static_cast<int>(res.tokens.size()) >= max_new_tokens || is_stop_token(pending)) {
                    break;
                }

                proposal.assign(kMaxV, mask_id);
                proposal[0] = pending;
                for (int t = 1; t < kMaxV; ++t) {
                    prev_draft_ids[t - 1].clear();
                    prev_draft_probs[t - 1].clear();
                }
                for (int t = 1; t < V; ++t) {
                    const int idx = kept + t - 1;
                    if (idx >= 1 && idx < round_D && !cur_d_ids[idx].empty()) {
                        prev_draft_ids[t - 1] = cur_d_ids[idx];
                        prev_draft_probs[t - 1] = cur_d_probs[idx];
                        proposal[t] = sample_sparse(cur_d_ids[idx], cur_d_probs[idx], rng_state);
                    } else {
                        break;
                    }
                }
                fill_from_lookup(true);
                pack_round_layout(false, 0);
            } else {
                int kept = 0;
                bool used_fallback = false;
                for (int r = 0; r < round_V && static_cast<int>(res.tokens.size()) < max_new_tokens; ++r) {
                    const int32_t* r_ids = topk_ids.data() + r * topk_k;
                    const float* r_vals = topk_vals.data() + r * topk_k;
                    if (has_pen) {
                        apply_penalties_to_topk(r_ids, r_vals, topk_k, pen, pen_ids, pen_vals);
                        r_ids = pen_ids.data();
                        r_vals = pen_vals.data();
                    }
                    const bool c_active = (constraint && constraint->is_active());
                    std::vector<int32_t> f_ids;
                    std::vector<float> f_vals;
                    for (int k = 0; k < topk_k; ++k) {
                        int32_t cid = r_ids[k];
                        if (cid != mask_id && (!c_active || constraint->allow_token(cid))) {
                            f_ids.push_back(cid);
                            f_vals.push_back(r_vals[k]);
                        }
                    }
                    int32_t chosen = -1;
                    if (f_ids.empty()) {
                        if (c_active) {
                            chosen = pick_constrained_full_vocab(r, base, false);
                            used_fallback = true;
                        } else {
                            chosen = r_ids[0];
                        }
                    } else {
                        logits_to_sparse_probs(f_ids.data(), f_vals.data(), static_cast<int>(f_ids.size()),
                                               samp.temperature, samp.top_k, samp.top_p, false, mask_id,
                                               ver_ids[r], ver_probs[r]);
                        if (r < round_V - 1 && proposal[r + 1] != mask_id &&
                            r < static_cast<int>(prev_draft_ids.size()) && !prev_draft_ids[r].empty()) {
                            float px = lookup_prob(ver_ids[r], ver_probs[r], proposal[r + 1]);
                            float qx = lookup_prob(prev_draft_ids[r], prev_draft_probs[r], proposal[r + 1]);
                            double accept_p = (qx > 0.0f) ? std::min(1.0, static_cast<double>(px) / static_cast<double>(qx)) : 0.0;
                            if (next_uniform01(rng_state) < accept_p) {
                                chosen = proposal[r + 1];
                            } else {
                                chosen = sample_residual(ver_ids[r], ver_probs[r], prev_draft_ids[r], prev_draft_probs[r], rng_state);
                            }
                        } else {
                            chosen = sample_sparse(ver_ids[r], ver_probs[r], rng_state);
                        }
                    }
                    if (chosen == mask_id) throw std::runtime_error("SoloSpec stochastic verifier emitted MASK");
                    res.tokens.push_back(chosen);
                    lookup.push(chosen);
                    pen.record(chosen);
                    pending = chosen;
                    if (constraint) constraint->commit_token(chosen);
                    if (on_token && !on_token(chosen)) aborted = true;
                    ++kept;
                    if (used_fallback || aborted || is_stop_token(chosen) || (r < round_V - 1 && chosen != proposal[r + 1])) {
                        break;
                    }
                }
                if (!used_fallback) {
                    if (kept == round_V) ++res.full_rounds;
                    for (int r = 0; r < kept; ++r) {
                        src_rows[r] = r;
                        dst_pos[r] = base + r;
                    }
                    pending_commit.stage(kept, src_rows.data(), dst_pos.data());
                }
                res.emitted_in_rounds += kept;
                if (aborted || static_cast<int>(res.tokens.size()) >= max_new_tokens || is_stop_token(pending)) {
                    break;
                }
                proposal.assign(kMaxV, mask_id);
                proposal[0] = pending;
                for (int t = 1; t < kMaxV; ++t) {
                    prev_draft_ids[t - 1].clear();
                    prev_draft_probs[t - 1].clear();
                }
                if (!used_fallback) {
                    for (int di = 1; di < kMaxD; ++di) {
                        if (di >= round_D) {
                            cur_d_ids[di].clear();
                            cur_d_probs[di].clear();
                        } else {
                            const int brow = round_V + round_S + di;
                            const int32_t* d_ids = topk_ids.data() + brow * topk_k;
                            const float* d_vals = topk_vals.data() + brow * topk_k;
                            if (has_pen) {
                                apply_penalties_to_topk(d_ids, d_vals, topk_k, pen, pen_ids, pen_vals);
                                d_ids = pen_ids.data();
                                d_vals = pen_vals.data();
                            }
                            logits_to_sparse_probs(
                                d_ids, d_vals, topk_k,
                                samp.temperature, samp.top_k, samp.top_p, true, mask_id,
                                cur_d_ids[di], cur_d_probs[di]);
                        }
                    }
                    for (int t = 1; t < V; ++t) {
                        const int idx = kept + t - 1;
                        if (idx >= 1 && idx < round_D && !cur_d_ids[idx].empty()) {
                            prev_draft_ids[t - 1] = cur_d_ids[idx];
                            prev_draft_probs[t - 1] = cur_d_probs[idx];
                            proposal[t] = sample_sparse(cur_d_ids[idx], cur_d_probs[idx], rng_state);
                        } else {
                            break;
                        }
                    }
                }
                fill_from_lookup(true);
                pack_round_layout(false, 0);
            }
        }
    }

    pending_commit.flush_now();

    auto t_end = std::chrono::high_resolution_clock::now();
    res.decode_seconds = std::chrono::duration<double>(t_end - t_start).count();
    if (res.rounds > 0) {
        res.ms_per_step = (res.decode_seconds * 1000.0) / static_cast<double>(res.rounds);
        res.mean_accept = static_cast<double>(res.emitted_in_rounds) / static_cast<double>(res.rounds);
        res.tok_per_s = static_cast<double>(res.emitted_in_rounds) / std::max(res.decode_seconds, 1e-9);
    }
    return res;
}

}
