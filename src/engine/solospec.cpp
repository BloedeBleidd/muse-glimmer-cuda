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
        if (u <= c) return ids[i];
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
        if (u <= c && res[i] > 0.0f) return p_ids[i];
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
    if (S == 3 || S == 2) return 1;
    return -1;
}

int sibling_rank(int S, int a) {
    if (a < 0 || a >= S) return -1;
    if (S == 4) return (a == 3) ? 2 : (2 + a);
    if (S == 3 || S == 2) return 2 + a;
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
        if (u <= accept_p) {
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
    JsonConstraintController* constraint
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
    const int topk_k = (greedy && !constraint) ? 5 : ops::kMaxTopK;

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

    std::vector<int32_t> proposal(V, mask_id);
    proposal[0] = first_token;
    std::vector<int32_t> sib_tokens(S, mask_id);
    std::vector<uint8_t> sib_valid(S, 0);

    std::vector<int32_t> batch_ids(M, mask_id);
    std::vector<int32_t> topk_ids(M * topk_k);
    std::vector<float> topk_vals(M * topk_k);
    std::vector<int32_t> src_rows(kMaxSpecRows), dst_pos(kMaxSpecRows);

    std::vector<std::vector<int32_t>> draft_topr_ids(D);
    std::vector<uint8_t> draft_topr_valid(D, 0);
    std::vector<int32_t> draft_next(D, -1);

    std::vector<std::vector<int32_t>> prev_draft_ids(V - 1);
    std::vector<std::vector<float>> prev_draft_probs(V - 1);
    std::vector<std::vector<int32_t>> cur_d_ids(D);
    std::vector<std::vector<float>> cur_d_probs(D);
    std::vector<std::vector<int32_t>> ver_ids(V);
    std::vector<std::vector<float>> ver_probs(V);
    std::vector<float> full_logits;
    uint64_t rng_state = samp.seed;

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
                if (full_logits[tid] > best_v && constraint->allow_token(tid)) {
                    best_v = full_logits[tid];
                    best_id = tid;
                }
            }
            return best_id;
        }
        std::vector<std::pair<float, int32_t>> valid_cands;
        for (int32_t tid = 0; tid < vocab; ++tid) {
            if (constraint->allow_token(tid)) {
                valid_cands.emplace_back(full_logits[tid], tid);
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
        const int base = engine.committed_len();
        if (base + M > engine.max_seq()) break;

        for (int r = 0; r < V; ++r) batch_ids[r] = proposal[r];
        for (int a = 0; a < S; ++a) batch_ids[V + a] = (greedy && sib_valid[a]) ? sib_tokens[a] : mask_id;
        for (int di = 0; di < D; ++di) batch_ids[V + S + di] = mask_id;

        DeviceStepParams sp = build_vsd_step_params(base, engine.config().sliding_window, eff_prof, true);
        engine.forward_spec_batch(
            batch_ids.data(), sp, topk_k, use_graph,
            topk_ids.data(), topk_vals.data());
        ++res.rounds;

        if (greedy) {
            int kept = 0;
            bool used_fallback = false;
            do {
                int32_t t = -1;
                if (!constraint || !constraint->is_active()) {
                    t = topk_ids[kept * topk_k];
                } else {
                    for (int k = 0; k < topk_k; ++k) {
                        int32_t cand = topk_ids[kept * topk_k + k];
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
                if (constraint) constraint->commit_token(pending);
                if (on_token && !on_token(pending)) aborted = true;
                ++kept;
                if (used_fallback || aborted) break;
            } while (kept < V &&
                     static_cast<int>(res.tokens.size()) < max_new_tokens &&
                     !is_stop_token(pending) &&
                     pending == proposal[kept]);

            if (used_fallback) {
                res.emitted_in_rounds += kept;
                if (aborted || static_cast<int>(res.tokens.size()) >= max_new_tokens || is_stop_token(pending)) {
                    break;
                }
                proposal.assign(V, mask_id);
                proposal[0] = pending;
                sib_valid.assign(S, 0);
                continue;
            }

            const int j = kept;
            const bool full = (kept == V);
            const bool stopped = aborted || (!full && (static_cast<int>(res.tokens.size()) >= max_new_tokens || is_stop_token(pending)));
            const bool mismatch = !full && !stopped;
            if (full) ++res.full_rounds;

            for (int di = 0; di < D; ++di) {
                if (di == 0) {
                    draft_topr_ids[di].clear();
                    draft_topr_valid[di] = 0;
                    draft_next[di] = -1;
                } else {
                    const int brow = V + S + di;
                    extract_draft_topr(topk_ids.data() + brow * topk_k, topk_k, mask_id, 4, draft_topr_ids[di]);
                    draft_topr_valid[di] = draft_topr_ids[di].empty() ? 0 : 1;
                    draft_next[di] = draft_topr_valid[di] ? draft_topr_ids[di][0] : -1;
                }
            }

            int hit_a = -1;
            int32_t hit_y = -1;
            bool promoted = false;
            if (mismatch && S > 0) {
                for (int a = 0; a < S; ++a) {
                    if (sibling_depth(S, a) == j && sib_valid[a] && sib_tokens[a] == pending) {
                        const int32_t y = topk_ids[(V + a) * topk_k];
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
                if (!prof.r2_gate || termcap_y || j >= D || draft_next[j] != hit_y) {
                    promoted = true;
                }
            }

            int emitted = kept;
            if (promoted) {
                pending = hit_y;
                res.tokens.push_back(pending);
                if (constraint) constraint->commit_token(pending);
                if (on_token && !on_token(pending)) aborted = true;
                ++emitted;
                ++res.sibling_promotions;
                for (int r = 0; r < j; ++r) {
                    src_rows[r] = r;
                    dst_pos[r] = base + r;
                }
                src_rows[j] = V + hit_a;
                dst_pos[j] = base + j;
                engine.commit_spec_rows(emitted, src_rows.data(), dst_pos.data());
            } else {
                for (int r = 0; r < kept; ++r) {
                    src_rows[r] = r;
                    dst_pos[r] = base + r;
                }
                engine.commit_spec_rows(kept, src_rows.data(), dst_pos.data());
            }
            res.emitted_in_rounds += emitted;

            if (aborted || static_cast<int>(res.tokens.size()) >= max_new_tokens || is_stop_token(pending)) {
                break;
            }

            proposal.assign(V, mask_id);
            proposal[0] = pending;
            for (int t = 1; t < V; ++t) {
                const int idx = promoted ? (j + t) : (kept + t - 1);
                if (idx >= 1 && idx < D && draft_topr_valid[idx]) {
                    proposal[t] = draft_next[idx];
                }
            }
            fill_siblings(draft_topr_ids, draft_topr_valid, emitted, S, mask_id, sib_tokens, sib_valid);
        } else {
            if (!constraint || !constraint->is_active()) {
                for (int r = 0; r < V; ++r) {
                    logits_to_sparse_probs(
                        topk_ids.data() + r * topk_k, topk_vals.data() + r * topk_k, topk_k,
                        samp.temperature, samp.top_k, samp.top_p, false, mask_id,
                        ver_ids[r], ver_probs[r]);
                }
                for (int di = 1; di < D; ++di) {
                    const int brow = V + S + di;
                    logits_to_sparse_probs(
                        topk_ids.data() + brow * topk_k, topk_vals.data() + brow * topk_k, topk_k,
                        samp.temperature, samp.top_k, samp.top_p, true, mask_id,
                        cur_d_ids[di], cur_d_probs[di]);
                }

                const int rem = max_new_tokens - static_cast<int>(res.tokens.size());
                StochasticVerifyOut vo = speculative_verify_stochastic(
                    proposal, ver_ids, ver_probs, prev_draft_ids, prev_draft_probs,
                    mask_id, rem, rng_state);

                int emitted_actual = 0;
                for (int32_t t : vo.emitted) {
                    if (t == mask_id) throw std::runtime_error("SoloSpec stochastic verifier emitted MASK");
                    res.tokens.push_back(t);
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
                if (kept == V) ++res.full_rounds;
                for (int r = 0; r < kept; ++r) {
                    src_rows[r] = r;
                    dst_pos[r] = base + r;
                }
                engine.commit_spec_rows(kept, src_rows.data(), dst_pos.data());
                res.emitted_in_rounds += kept;

                if (aborted || static_cast<int>(res.tokens.size()) >= max_new_tokens || is_stop_token(pending)) {
                    break;
                }

                proposal.assign(V, mask_id);
                proposal[0] = pending;
                for (int t = 1; t < V; ++t) {
                    const int idx = kept + t - 1;
                    if (idx >= 1 && idx < D && !cur_d_ids[idx].empty()) {
                        prev_draft_ids[t - 1] = cur_d_ids[idx];
                        prev_draft_probs[t - 1] = cur_d_probs[idx];
                        proposal[t] = sample_sparse(cur_d_ids[idx], cur_d_probs[idx], rng_state);
                    } else {
                        prev_draft_ids[t - 1].clear();
                        prev_draft_probs[t - 1].clear();
                    }
                }
            } else {
                int kept = 0;
                bool used_fallback = false;
                for (int r = 0; r < V && static_cast<int>(res.tokens.size()) < max_new_tokens; ++r) {
                    std::vector<int32_t> f_ids;
                    std::vector<float> f_vals;
                    for (int k = 0; k < topk_k; ++k) {
                        int32_t cid = topk_ids[r * topk_k + k];
                        if (cid != mask_id && constraint->allow_token(cid)) {
                            f_ids.push_back(cid);
                            f_vals.push_back(topk_vals[r * topk_k + k]);
                        }
                    }
                    int32_t chosen = -1;
                    if (f_ids.empty()) {
                        chosen = pick_constrained_full_vocab(r, base, false);
                        used_fallback = true;
                    } else {
                        logits_to_sparse_probs(f_ids.data(), f_vals.data(), static_cast<int>(f_ids.size()),
                                               samp.temperature, samp.top_k, samp.top_p, false, mask_id,
                                               ver_ids[r], ver_probs[r]);
                        if (r < V - 1 && proposal[r + 1] != mask_id &&
                            r < static_cast<int>(prev_draft_ids.size()) && !prev_draft_ids[r].empty()) {
                            float px = lookup_prob(ver_ids[r], ver_probs[r], proposal[r + 1]);
                            float qx = lookup_prob(prev_draft_ids[r], prev_draft_probs[r], proposal[r + 1]);
                            double accept_p = (qx > 0.0f) ? std::min(1.0, static_cast<double>(px) / static_cast<double>(qx)) : 0.0;
                            if (next_uniform01(rng_state) <= accept_p) {
                                chosen = proposal[r + 1];
                            } else {
                                chosen = sample_residual(ver_ids[r], ver_probs[r], prev_draft_ids[r], prev_draft_probs[r], rng_state);
                            }
                        } else {
                            chosen = sample_sparse(ver_ids[r], ver_probs[r], rng_state);
                        }
                    }
                    res.tokens.push_back(chosen);
                    pending = chosen;
                    constraint->commit_token(chosen);
                    if (on_token && !on_token(chosen)) aborted = true;
                    ++kept;
                    if (used_fallback || aborted || is_stop_token(chosen) || (r < V - 1 && chosen != proposal[r + 1])) {
                        break;
                    }
                }
                if (!used_fallback) {
                    if (kept == V) ++res.full_rounds;
                    for (int r = 0; r < kept; ++r) {
                        src_rows[r] = r;
                        dst_pos[r] = base + r;
                    }
                    engine.commit_spec_rows(kept, src_rows.data(), dst_pos.data());
                }
                res.emitted_in_rounds += kept;
                if (aborted || static_cast<int>(res.tokens.size()) >= max_new_tokens || is_stop_token(pending)) {
                    break;
                }
                proposal.assign(V, mask_id);
                proposal[0] = pending;
                for (int t = 1; t < V; ++t) {
                    prev_draft_ids[t - 1].clear();
                    prev_draft_probs[t - 1].clear();
                }
                if (!used_fallback) {
                    for (int di = 1; di < D; ++di) {
                        const int brow = V + S + di;
                        logits_to_sparse_probs(
                            topk_ids.data() + brow * topk_k, topk_vals.data() + brow * topk_k, topk_k,
                            samp.temperature, samp.top_k, samp.top_p, true, mask_id,
                            cur_d_ids[di], cur_d_probs[di]);
                    }
                    for (int t = 1; t < V; ++t) {
                        const int idx = kept + t - 1;
                        if (idx >= 1 && idx < D && !cur_d_ids[idx].empty()) {
                            prev_draft_ids[t - 1] = cur_d_ids[idx];
                            prev_draft_probs[t - 1] = cur_d_probs[idx];
                            proposal[t] = sample_sparse(cur_d_ids[idx], cur_d_probs[idx], rng_state);
                        }
                    }
                }
            }
        }
    }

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
