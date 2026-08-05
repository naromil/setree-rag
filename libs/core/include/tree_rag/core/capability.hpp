#pragma once

#include "tree_rag/core/embedding.hpp"
#include "tree_rag/core/tree_node.hpp"

namespace tree_rag::core {

// v0 calibration pool (ADR-0006 §1). Static placeholders τ/β live in config and are
// loaded at startup; `loss_baseline` and `fidelity_baseline` are the medians over
// internal nodes (ADR-0006 §1, §2a), written by maintain's periodic walk and read
// here at each capability evaluation (`fidelity_baseline` also anchors the
// offset-aware ε floor and the needs_maintenance gate).
struct Calibration {
    float beta{1.0f};                // loss-vs-direction weight (placeholder, unit-free via normalization)
    float tau{0.5f};                 // capability threshold (placeholder)
    float loss_baseline{1.0f};       // median loss over internal nodes (default 1.0)
    float fidelity_baseline{1.0f};   // median ||fidelity|| over internal nodes (default 1.0)
};

// Two-signal additive capability score (ADR-0003 §5, ADR-0006 §1):
//   capability(P, q) = dot(q_unit, fidelity(P)) + β · loss(P) / loss_baseline
// `q_unit` is the L2-normalized prompt embedding.
float capability_score(const Node& node, const Embedding& q_unit, const Calibration& cal);

// Capable iff capability_score < τ.
bool is_capable(const Node& node, const Embedding& q_unit, const Calibration& cal);

}  // namespace tree_rag::core
