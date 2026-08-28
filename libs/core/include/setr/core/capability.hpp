#pragma once

#include <optional>

#include "setr/core/embedding.hpp"
#include "setr/core/tree_node.hpp"

namespace setr::core {

// Capability(P,C,q) = dot(q_unit, emb(C) + fid(C) - emb(P)) + beta * per_level_loss(P)
// where per_level_loss(P) = loss(P) / (subtree_depth(P) + 1). beta placeholder 1.0
// until retuned for unnormalized scale. loss_baseline retired per ADR-0023 Decision 1.
struct Calibration {
    float beta{1.0f};
    std::optional<float> tau{std::nullopt};

    Calibration() = default;
    Calibration(float beta_, std::optional<float> tau_ = std::nullopt) : beta(beta_), tau(tau_) {}
    [[deprecated("loss_baseline retired, ignored")]] Calibration(float beta_,
                                                                 std::optional<float> tau_,
                                                                 float /*loss_baseline*/)
        : Calibration(beta_, tau_) {}
};

float capability_score(const Node &parent, const Node &child, const Embedding &q_unit,
                       const Calibration &cal);

}  // namespace setr::core
