#pragma once

#include <optional>

#include "setr/core/embedding.hpp"
#include "setr/core/tree_node.hpp"

namespace setr::core {

// v0 calibration pool (ADR-0006 §1). Static placeholders β/τ live in config and are
// loaded at startup; `loss_baseline` and `fidelity_baseline` are the medians over
// internal nodes (ADR-0006 §1, §2a), written by maintain's refresh at the end of
// build_tree and after a component rebuild in run_maintenance_pass, and read here
// at each capability evaluation (`fidelity_baseline` also anchors the offset-aware
// ε floor and the maintenance gate).
struct Calibration {
    float beta{1.0f};  // loss-vs-direction weight (placeholder, unit-free via normalization)
    // Optional per-child capability threshold (ADR-0017 §4, §9). Default nullopt: no
    // quality floor — budget-only stopping. When present, popping stops when the best
    // remaining heap child scores below it.
    std::optional<float> tau{std::nullopt};
    float loss_baseline{1.0f};      // median PER-LEVEL loss over internal nodes (default 1.0)
    float fidelity_baseline{1.0f};  // median ||fidelity|| over internal nodes (default 1.0)
};

// Per-child capability score (ADR-0017 §3, §9):
//   capability(P, C_i, q) = dot(q_unit, emb(C_i) + fid(C_i) − emb(P)) + β · per_level_loss(P) /
//   loss_baseline
// `q_unit` is the L2-normalized prompt embedding. The directional term is per-child —
// the specific child whose direction the prompt cares about — while the loss term is
// per-parent "expand here" pressure (constant across P's children). All quantities are
// stored (ADR-0009): child.own_embedding, child.fidelity, parent.own_embedding,
// parent.loss — the loss term normalizes parent.loss per level (per_level_loss,
// fidelity.hpp) so a deep subtree's accumulated loss does not over-weight the score.
// Empty vectors contribute nothing (no directional signal from that component).
float capability_score(const Node &parent, const Node &child, const Embedding &q_unit,
                       const Calibration &cal);

}  // namespace setr::core
