#include "speculative.hpp"
#include "../server/json_constraint.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <memory>
#include <random>
#include <utility>

namespace mge {

namespace {

inline bool is_stop_token(int32_t t) {
    return t == kStopEos || t == kStopEot;
}

class SplitMix64Rng {
public:
    explicit SplitMix64Rng(uint64_t seed) {
        if (seed != 0) {
            state_ = seed;
        } else {
            std::random_device rd;
            const uint64_t ns = static_cast<uint64_t>(
                std::chrono::high_resolution_clock::now().time_since_epoch().count());
            state_ = (static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd()) ^ ns;
            if (state_ == 0) state_ = 0x9e3779b97f4a7c15ull;
        }
    }

    uint64_t next_u64() {
        uint64_t z = (state_ += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    }

    double uniform01() {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }

private:
    uint64_t state_ = 0;
};

class PromptLookupIndex {
public:
    static constexpr size_t kTableSize = 65536;
    static constexpr size_t kTableMask = kTableSize - 1;
    static constexpr size_t kMaxPromptWindow = 65536;
    static constexpr int kMinVerbatimNgram = 8;
    static constexpr int kMinVerbatimBurst = 10;

    PromptLookupIndex(const std::vector<int32_t>* prompt_tokens, int max_new_tokens)
        : table_(kTableSize, -1) {
        const size_t p_total = prompt_tokens ? prompt_tokens->size() : 0;
        const size_t p_start = (p_total > kMaxPromptWindow) ? (p_total - kMaxPromptWindow) : 0;
        const size_t p_copy = p_total - p_start;
        hist_.reserve(p_copy + static_cast<size_t>(std::max(1, max_new_tokens)));
        if (prompt_tokens && p_copy > 0) {
            for (size_t i = p_start; i < p_total; ++i) push((*prompt_tokens)[i]);
        }
    }

    void push(int32_t tok) {
        const int32_t idx = static_cast<int32_t>(hist_.size());
        hist_.push_back(tok);
        if (idx >= 4) {
            table_[hash4(hist_[idx - 4], hist_[idx - 3], hist_[idx - 2], hist_[idx - 1])] = idx;
        }
    }

    int find_verbatim_burst(int32_t anchor, int min_ngram, int want_len, int32_t* out_toks) const {
        if (static_cast<int>(hist_.size()) < min_ngram - 1) return 0;
        const size_t n = hist_.size();
        const int32_t c0 = hist_[n - 3];
        const int32_t c1 = hist_[n - 2];
        const int32_t c2 = hist_[n - 1];
        const int32_t c3 = anchor;
        const int32_t pos = table_[hash4(c0, c1, c2, c3)];
        if (pos < min_ngram || static_cast<size_t>(pos) >= n) return 0;
        if (hist_[pos - 1] != anchor) return 0;
        for (int k = 1; k < min_ngram; ++k) {
            if (hist_[pos - 1 - k] != hist_[n - k]) return 0;
        }
        const int avail = std::min(want_len - 1, static_cast<int>(n) - pos);
        if (avail < kMinVerbatimBurst) return 0;
        out_toks[0] = anchor;
        for (int k = 0; k < avail; ++k) {
            const int32_t t = hist_[pos + k];
            if (is_stop_token(t)) return k + 1;
            out_toks[k + 1] = t;
        }
        return avail + 1;
    }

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

struct TargetDist {
    std::vector<int32_t> id;
    std::vector<double> p;
    double mass = 0.0;
    double rest = 0.0;
};

struct SamplerHelper {
    MuseGlimmerEngine& engine;
    SplitMix64Rng rng;
    std::vector<std::pair<float, int32_t>> order;
    TargetDist target;
    std::vector<float> work_logits;

    SamplerHelper(MuseGlimmerEngine& e, uint64_t seed) : engine(e), rng(seed) {}

    static bool by_logit(const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
        return a.first > b.first || (a.first == b.first && a.second < b.second);
    }

    static int nucleus(const std::vector<double>& w, int n, double z, float top_p) {
        if (!(top_p > 0.0f && top_p < 1.0f)) return -1;
        const double need = static_cast<double>(top_p) * z;
        double cum = 0.0;
        for (int i = 0; i < n; ++i) {
            if ((cum += w[i]) >= need) return i + 1;
        }
        return -1;
    }

    void weigh(size_t n, float temp, TargetDist& t) const {
        t.p.resize(n);
        for (size_t i = 0; i < n; ++i) {
            t.p[i] = std::exp((static_cast<double>(order[i].first) - order[0].first) / temp);
        }
    }

    void build_target_from_full_row(
        const float* row_logits,
        const SamplingParams& g,
        const JsonConstraintController* constraint,
        TargetDist& t
    ) {
        const float temp = std::max(g.temperature, 1e-6f);
        const float top_p = g.top_p;
        const int top_k = g.top_k;
        const bool all_k = (top_k <= 0 || top_k >= kVocab);
        const bool use_p = (top_p > 0.0f && top_p < 1.0f);

        order.clear();
        order.reserve(kVocab);
        for (int v = 0; v < kVocab; ++v) {
            if (constraint && constraint->is_active() && !constraint->allow_token(v)) continue;
            order.push_back({row_logits[v], v});
        }
        if (order.empty()) {
            t.id.assign(1, kStopEot);
            t.p.assign(1, 1.0);
            t.mass = 1.0;
            t.rest = 0.0;
            return;
        }
        const int limit = all_k ? static_cast<int>(order.size()) : std::min<int>(top_k, static_cast<int>(order.size()));
        if (limit < static_cast<int>(order.size())) {
            std::nth_element(order.begin(), order.begin() + limit, order.end(), by_logit);
            order.resize(limit);
        }
        int keep = limit;
        if (use_p) {
            std::sort(order.begin(), order.end(), by_logit);
            weigh(limit, temp, t);
            double z = 0.0;
            for (double w : t.p) z += w;
            const int k = nucleus(t.p, limit, z, top_p);
            if (k > 0) keep = k;
        } else {
            std::iter_swap(order.begin(), std::min_element(order.begin(), order.end(), by_logit));
            weigh(limit, temp, t);
        }
        t.p.resize(keep);
        t.id.resize(keep);
        t.rest = 0.0;
        t.mass = 0.0;
        for (int i = 0; i < keep; ++i) {
            t.id[i] = order[i].second;
            t.mass += t.p[i];
        }
    }

    void build_target(
        int row,
        const SamplingParams& g,
        bool list_all,
        const JsonConstraintController* constraint,
        TargetDist& t
    ) {
        const bool constrained = (constraint && constraint->is_active());
        const float temp = g.temperature;
        const float top_p = g.top_p;
        const int top_k = g.top_k;
        const SamplingCand& c = engine.host_cands()[row];
        const bool all_k = (top_k <= 0 || top_k >= kVocab);
        const bool use_p = (top_p > 0.0f && top_p < 1.0f);

        order.clear();
        order.reserve(static_cast<size_t>(c.n));
        for (int i = 0; i < c.n; ++i) {
            if (constrained && !constraint->allow_token(c.id[i])) continue;
            order.push_back({c.v[i], c.id[i]});
        }
        std::sort(order.begin(), order.end(), by_logit);
        int keep = -1;
        t.rest = 0.0;
        const int avail = static_cast<int>(order.size());
        if (avail > 0) {
            double listed = 0.0;
            double tail = 0.0;
            weigh(order.size(), temp, t);
            for (double w : t.p) listed += w;
            for (float x : c.tail) tail += x;
            tail *= std::exp((static_cast<double>(c.ref) - order[0].first) / temp);
            if (!all_k && top_k <= avail) {
                double z = 0.0;
                for (int i = 0; i < top_k; ++i) z += t.p[i];
                keep = nucleus(t.p, top_k, z, top_p);
                if (keep < 0) keep = top_k;
            } else if (use_p) {
                const int k_hi = nucleus(t.p, avail, listed + tail, top_p);
                if (k_hi > 0) {
                    if (constrained || !all_k) {
                        const int k_lo = nucleus(t.p, avail, listed, top_p);
                        if (k_hi == k_lo) keep = k_hi;
                    } else {
                        keep = k_hi;
                    }
                }
            } else if (all_k && !list_all && (!constrained || tail <= listed * 1e-7)) {
                keep = avail;
                t.rest = constrained ? 0.0 : tail;
            }
        }
        if (keep < 0) {
            const float* logits = engine.load_logits_row(row);
            build_target_from_full_row(logits, g, constrained ? constraint : nullptr, t);
            return;
        }
        t.p.resize(keep);
        t.id.resize(keep);
        t.mass = t.rest;
        for (int i = 0; i < keep; ++i) {
            t.id[i] = order[i].second;
            t.mass += t.p[i];
        }
    }

    int32_t sample_from_target(int row, float temp, TargetDist& t) {
        double r = rng.uniform01() * t.mass;
        int last = 0;
        for (int i = 0; i < static_cast<int>(t.p.size()); ++i) {
            if (t.p[i] <= 0.0) continue;
            if (r < t.p[i]) return t.id[i];
            r -= t.p[i];
            last = i;
        }
        if (t.rest <= 0.0) return t.id[last];
        const float* raw = engine.load_logits_row(row);
        work_logits.assign(raw, raw + kVocab);
        const double top = engine.host_cands()[row].ref;
        for (int32_t v : t.id) work_logits[v] = -1e30f;
        double z = 0.0;
        for (int v = 0; v < kVocab; ++v) z += std::exp((work_logits[v] - top) / temp);
        r = rng.uniform01() * z;
        int32_t pick = t.id[last];
        for (int v = 0; v < kVocab; ++v) {
            const double w = std::exp((work_logits[v] - top) / temp);
            if (w <= 0.0) continue;
            pick = v;
            if (r < w) break;
            r -= w;
        }
        return pick;
    }

    int32_t greedy_row(int row, const JsonConstraintController* constraint) {
        const bool constrained = (constraint && constraint->is_active());
        const int32_t fast_tok = engine.host_pred_ids()[row];
        if (!constrained || constraint->allow_token(fast_tok)) {
            return fast_tok;
        }
        const float* logits = engine.load_logits_row(row);
        int32_t best_id = kStopEot;
        float best_val = -1e30f;
        for (int v = 0; v < kVocab; ++v) {
            if (!constraint->allow_token(v)) continue;
            if (logits[v] > best_val) {
                best_val = logits[v];
                best_id = v;
            }
        }
        return best_id;
    }

    int sample_tree_child(
        int cur,
        int W,
        const SamplingParams& g,
        const JsonConstraintController* constraint,
        int32_t& out_tok
    ) {
        const DraftHostOut& dr = engine.host_draft();
        const int d = dr.tree.depth[cur];
        auto next_child = [&](int m) {
            for (++m; m < W; ++m) {
                if (dr.tree.depth[m] == d + 1 && dr.tree.anc[m][d] == cur) return m;
            }
            return -1;
        };

        TargetDist& t = target;
        build_target(cur, g, false, constraint, t);
        int m = next_child(cur);
        if (m >= 0) {
            double q[kDfTop];
            int at[kDfTop];
            auto locate = [&]() {
                std::fill(at, at + kDfTop, -1);
                int found = 0;
                for (int i = 0; i < static_cast<int>(t.id.size()) && found < kDfTop; ++i) {
                    for (int k = 0; k < kDfTop; ++k) {
                        if (t.id[i] == dr.cand[d][k]) {
                            at[k] = i;
                            ++found;
                        }
                    }
                }
                return found == kDfTop || t.rest <= 0.0;
            };
            if (!locate()) {
                build_target(cur, g, true, constraint, t);
                locate();
            }
            for (int k = 0; k < kDfTop; ++k) q[k] = dr.q[cur][k];
            for (; m >= 0; m = next_child(m)) {
                double z = 0.0;
                for (double w : q) z += w;
                const int x = dr.pick[m];
                const double px = at[x] >= 0 ? t.p[at[x]] : 0.0;
                if (rng.uniform01() * t.mass * q[x] < px * z) {
                    out_tok = dr.toks[m];
                    return m;
                }
                for (int k = 0; k < kDfTop; ++k) {
                    if (at[k] >= 0) t.p[at[k]] = std::max(0.0, t.p[at[k]] - t.mass * q[k] / z);
                }
                double mass = t.rest;
                for (double w : t.p) mass += w;
                if (mass <= 0.0) {
                    out_tok = dr.toks[m];
                    return m;
                }
                t.mass = mass;
                q[x] = 0.0;
            }
        }
        out_tok = sample_from_target(cur, g.temperature, t);
        return -1;
    }
};

}

SpecDecodeResult generate_speculative(
    MuseGlimmerEngine& engine,
    int32_t greedy_first_token,
    int max_new_tokens,
    const SamplingParams& samp,
    TokenEmitCallback on_token,
    JsonConstraintController* constraint,
    const std::vector<int32_t>* prompt_tokens
) {
    SpecDecodeResult res;
    if (max_new_tokens <= 0) return res;

    if (samp.has_gpu_penalties()) {
        engine.reset_penalty_history();
    }

    SamplerHelper sampler(engine, samp.seed);
    const bool use_stoch = samp.stochastic();
    const bool use_gpu_pen = samp.has_gpu_penalties();

    int32_t next_tok = greedy_first_token;
    if (use_stoch) {
        engine.queue_choice(1, true, false, samp.temperature, 1.0f, 0.0f, 0.0f);
        engine.sync_stream();
        sampler.build_target(0, samp, false, constraint, sampler.target);
        next_tok = sampler.sample_from_target(0, samp.temperature, sampler.target);
    } else if (constraint && constraint->is_active() && !constraint->allow_token(next_tok)) {
        next_tok = sampler.greedy_row(0, constraint);
    }

    res.tokens.reserve(static_cast<size_t>(std::min(max_new_tokens, 8192)));

    auto emit_one = [&](int32_t tok) -> bool {
        res.tokens.push_back(tok);
        if (constraint) constraint->commit_token(tok);
        return on_token ? on_token(tok) : true;
    };

    if (!emit_one(next_tok) || is_stop_token(next_tok) ||
        static_cast<int>(res.tokens.size()) >= max_new_tokens) {
        return res;
    }

    auto t0 = std::chrono::high_resolution_clock::now();
    auto finish_stats = [&]() -> SpecDecodeResult {
        auto t1 = std::chrono::high_resolution_clock::now();
        res.decode_seconds = std::chrono::duration<double>(t1 - t0).count();
        if (res.rounds > 0) {
            res.ms_per_step = (res.decode_seconds * 1000.0) / static_cast<double>(res.rounds);
            res.mean_accept = static_cast<double>(res.emitted_in_rounds) / static_cast<double>(res.rounds);
        }
        if (res.decode_seconds > 0.0) {
            res.tok_per_s = static_cast<double>(res.tokens.size()) / res.decode_seconds;
        }
        return res;
    };

    const bool enable_verbatim = (!use_stoch && !samp.has_penalties() && !constraint);
    std::unique_ptr<PromptLookupIndex> lookup;
    if (enable_verbatim) {
        lookup = std::make_unique<PromptLookupIndex>(prompt_tokens, max_new_tokens);
    }

    auto make_ctl = [&]() -> DraftControl {
        DraftControl ctl;
        ctl.beta = engine.df_beta();
        if (use_stoch) {
            ctl.q_beta = engine.df_q_beta();
            ctl.seed = sampler.rng.next_u64();
        }
        return ctl;
    };

    constexpr int W = kMaxVer;
    auto queue_next_round = [&](int32_t anchor, int pos) {
        int32_t vtoks[kMaxVer];
        int vlen = 0;
        if (lookup) {
            vlen = lookup->find_verbatim_burst(anchor, PromptLookupIndex::kMinVerbatimNgram, W, vtoks);
        }
        if (vlen >= PromptLookupIndex::kMinVerbatimBurst) {
            for (int i = vlen; i < W; ++i) vtoks[i] = vtoks[vlen - 1];
            engine.queue_verbatim_round(vtoks, pos, use_gpu_pen,
                                        samp.repetition_penalty, samp.presence_penalty, samp.frequency_penalty);
        } else {
            engine.queue_dflash_round(anchor, pos, make_ctl(), use_stoch, use_gpu_pen,
                                      samp.temperature, samp.repetition_penalty, samp.presence_penalty,
                                      samp.frequency_penalty);
        }
    };

    while (static_cast<int>(res.tokens.size()) < max_new_tokens && engine.round_fits()) {
        const int rem = max_new_tokens - static_cast<int>(res.tokens.size());
        const int p0 = engine.committed_len();
        const int round_cap = std::min(W, rem);

        if (!engine.is_round_queued() || engine.queued_tok() != next_tok || engine.queued_pos() != p0) {
            queue_next_round(next_tok, p0);
        }
        engine.sync_stream();
        const bool was_verbatim = engine.queued_is_verbatim();
        engine.clear_queued_flag();

        const DraftHostOut& dr = engine.host_draft();
        SpecPath path;
        int32_t acc[kMaxVer];
        int32_t bonus_tok = 0;
        bool moved = false;
        bool cancelled = false;

        for (int cur = 0; cur >= 0 && path.n < round_cap;) {
            const int k = path.n++;
            path.node[k] = static_cast<uint8_t>(cur);
            acc[k] = dr.toks[cur];
            moved |= (cur != k);

            int next = -1;
            if (use_stoch) {
                next = sampler.sample_tree_child(cur, W, samp, constraint, bonus_tok);
            } else {
                bonus_tok = sampler.greedy_row(cur, constraint);
                for (int m = cur + 1; m < W && next < 0; ++m) {
                    if (dr.tree.depth[m] == k + 1 && dr.tree.anc[m][k] == cur && dr.toks[m] == bonus_tok) {
                        next = m;
                    }
                }
            }

            if (is_stop_token(bonus_tok) || path.n >= round_cap) {
                next = -1;
            }

            if (constraint) {
                if (!emit_one(bonus_tok)) {
                    cancelled = true;
                    break;
                }
                if (is_stop_token(bonus_tok)) break;
            }
            cur = next;
        }

        const int n_acc = path.n;
        engine.commit_spec_round(p0, path, moved, use_gpu_pen);
        ++res.rounds;
        res.emitted_in_rounds += n_acc;
        if (was_verbatim) ++res.verbatim_rounds;
        if (n_acc == W) ++res.full_rounds;

        if (lookup) {
            for (int k = 0; k < n_acc; ++k) lookup->push(acc[k]);
        }

        if (constraint) {
            if (cancelled || is_stop_token(bonus_tok)) break;
            next_tok = bonus_tok;
            continue;
        }

        const bool hit_stop = is_stop_token(bonus_tok);
        const bool can_pipeline = (static_cast<int>(res.tokens.size()) + n_acc < max_new_tokens) &&
                                  !hit_stop && engine.round_fits();
        if (can_pipeline) {
            queue_next_round(bonus_tok, engine.committed_len());
        }

        for (int k = 1; k < n_acc; ++k) {
            if (!emit_one(acc[k])) {
                cancelled = true;
                break;
            }
        }
        if (!cancelled) {
            if (!emit_one(bonus_tok)) cancelled = true;
        }

        if (cancelled || hit_stop) {
            engine.clear_queued_flag();
            engine.sync_stream();
            break;
        }

        next_tok = bonus_tok;
    }

    if (engine.is_round_queued()) {
        engine.clear_queued_flag();
        engine.sync_stream();
    }

    return finish_stats();
}

}
