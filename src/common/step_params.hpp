#pragma once

#include <algorithm>
#include <cstdint>

namespace mge {

constexpr int kH = 6656;
constexpr int kI = 19968;
constexpr int kHeads = 32;
constexpr int kKvHeads = 2;
constexpr int kHeadDim = 128;
constexpr int kQDim = kHeads * kHeadDim;
constexpr int kKvDim = kKvHeads * kHeadDim;
constexpr int kLayers = 52;
constexpr int kSwaLayers = 39;
constexpr int kFullLayers = 13;
constexpr int kWindow = 2048;
constexpr int kVocab = 202048;

constexpr int kBosToken = 200000;
constexpr int kEosToken0 = 200001;
constexpr int kEomToken = 200007;
constexpr int kEosToken1 = 200008;
constexpr int kPadToken = 200018;
constexpr int kImageStartTok = 200080;
constexpr int kImageEndTok = 200081;
constexpr int kImagePatchTok = 200092;

constexpr float kRmsEps = 1e-5f;
constexpr float kPostNormEps = 1e-8f;
constexpr float kQkScale = 3.87f;
constexpr float kRopeTheta = 500000.0f;
constexpr float kOutMult = 0.19611613513818404f;
constexpr float kSoftcap = 20.0f;

constexpr int kWideM = 256;
constexpr int kWideTok = 128;
constexpr int kQSeg = 512;
constexpr int kMaxSplit = 8;
constexpr int kSampleTiles = 198;

constexpr int kMaxVer = 16;
constexpr int kTreeDepth = 16;
constexpr int kDfB = 16;
constexpr int kDfSlots = kDfB - 1;
constexpr int kDfTop = 16;
constexpr int kDfLayers = 5;
constexpr int kDfH = 6656;
constexpr int kDfI = 19968;
constexpr int kDfHeads = 32;
constexpr int kDfKv = 8;
constexpr int kDfD = 128;
constexpr int kDfQDim = kDfHeads * kDfD;
constexpr int kDfKvDim = kDfKv * kDfD;
constexpr int kDfTapDim = 5 * kDfH;
constexpr int kDfGroups = kDfH / 16;
constexpr int kDfCoef = 4 * kDfGroups;
constexpr int kDfWindow = 2048;
constexpr int kDfRing = kDfWindow + 2 * kDfB;
constexpr int kDfRank = 256;
constexpr int kDfMask = 201818;
constexpr int kDfAttnSplit = 8;
constexpr float kDfEps = 1e-5f;
constexpr float kDfTheta = 500000.0f;

constexpr int kCandMax = 512;
constexpr int kCandBins = 2048;

/**
 * @brief Speculative verification tree describing relative depths and ancestor paths for up to 16 nodes.
 */
struct SpecTree {
    int32_t depth[kMaxVer];
    uint8_t anc[kMaxVer][kTreeDepth];

    void set_linear() {
        for (int m = 0; m < kMaxVer; ++m) {
            depth[m] = m;
            for (int d = 0; d < kTreeDepth; ++d) {
                anc[m][d] = static_cast<uint8_t>(std::min(d, m));
            }
        }
    }
};

/**
 * @brief Accepted node indices along the verified root-to-leaf path of a speculative round.
 */
struct SpecPath {
    int n = 0;
    uint8_t node[kTreeDepth] = {};
};

/**
 * @brief Per-round control parameters for DFlash-2 speculative tree construction.
 */
struct DraftControl {
    float beta = 4.0f;
    float q_beta = 0.0f;
    uint64_t seed = 0;
};

/**
 * @brief Host-visible output of a DFlash-2 draft pass transferred back in a single async copy.
 */
struct DraftHostOut {
    int32_t toks[kMaxVer];
    float prob[kMaxVer];
    SpecTree tree;
    int32_t cand[kDfSlots][kDfTop];
    float q[kMaxVer][kDfTop];
    uint8_t pick[kMaxVer];
};

/**
 * @brief Exact full-vocabulary sampling candidate list plus residual probability tail mass per row.
 */
struct SamplingCand {
    int32_t n;
    float ref;
    int32_t cut;
    float tail[kSampleTiles];
    int32_t id[kCandMax];
    float v[kCandMax];
};

}
