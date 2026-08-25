#include "setr/core/faithfulness.hpp"

#include <algorithm>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "setr/core/embedding.hpp"

namespace setr::core {

namespace {

void validate_gamma(double gamma) {
    if (!std::isfinite(gamma) || !(gamma > 0.0) || gamma > kFaithfulnessGammaMax) {
        throw std::invalid_argument("compute_faithfulness: gamma must be finite and in (0, " +
                                    std::to_string(kFaithfulnessGammaMax) + "]");
    }
}

}  // namespace

std::optional<int> compute_faithfulness(const Embedding &emb, const std::vector<float> &fidelity,
                                        double gamma) {
    validate_gamma(gamma);

    if (emb.values.empty()) {
        throw std::logic_error("compute_faithfulness: empty own_embedding (use unknown tag)");
    }

    if (fidelity.empty()) {
        return 100;
    }
    if (fidelity.size() != emb.values.size()) {
        throw std::logic_error("compute_faithfulness: fidelity dimension " +
                               std::to_string(fidelity.size()) + " != embedding dimension " +
                               std::to_string(emb.values.size()));
    }

    double fid_norm_sq = 0.0;
    for (const float v : fidelity) {
        fid_norm_sq += static_cast<double>(v) * static_cast<double>(v);
    }
    const double fid_norm = std::sqrt(fid_norm_sq);
    if (fid_norm < kFaithfulnessEpsilon) {
        return 100;
    }

    const double emb_norm = std::sqrt(static_cast<double>(emb.norm_squared()));
    if (emb_norm < kFaithfulnessEpsilon) {
        return 100;
    }

    const std::size_t dim = emb.values.size();
    double r_sq = 0.0;
    double dot = 0.0;
    for (std::size_t i = 0; i < dim; ++i) {
        const double centroid =
            static_cast<double>(emb.values[i]) + static_cast<double>(fidelity[i]);
        r_sq += centroid * centroid;
        dot += static_cast<double>(emb.values[i]) * centroid;
    }
    const double r = std::sqrt(r_sq);
    if (r < kFaithfulnessEpsilon) {
        return std::nullopt;
    }

    double cos_val = dot / (emb_norm * r);
    cos_val = std::clamp(cos_val, -1.0, 1.0);

    const double faithfulness = 100.0 * std::pow((1.0 + cos_val) / 2.0, gamma);
    int rounded = static_cast<int>(std::lround(faithfulness));
    rounded = std::clamp(rounded, 0, 100);
    return rounded;
}

std::optional<int> compute_faithfulness(const Embedding &emb, const Embedding &fidelity,
                                        double gamma) {
    if (emb.values.empty()) {
        throw std::logic_error("compute_faithfulness: empty own_embedding (use unknown tag)");
    }
    if (fidelity.values.empty()) {
        return 100;
    }
    return compute_faithfulness(emb, fidelity.values, gamma);
}

}  // namespace setr::core
