#include "setr/core/capability.hpp"

#include <cstddef>
#include <stdexcept>

#include "setr/core/embedding.hpp"
#include "setr/core/fidelity.hpp"
#include "setr/core/tree_node.hpp"

namespace setr::core {

float capability_score(const Node &parent, const Node &child, const Embedding &q_unit,
                       const Calibration &cal) {
    // capability(P, C_i, q) = dot(q_unit, emb(C_i) + fid(C_i) − emb(P)) + β · per_level_loss(P)
    // (ADR-0017 §3, ADR-0023 D1). per_level_loss(P)=loss(P)/(subtree_depth+1), β=1.0
    // placeholder until retuned for unnormalized scale (loss_baseline retired, no guard).
    // The directional term is per-child: the specific child whose direction the prompt
    // cares about. emb(C_i) + fid(C_i) is that child's UNIT consensus m̂(C_i) (magnitude
    // discarded by the spherical recurrence); the old relation "fidelity(P) equals the
    // mean of the per-child directional terms" no longer holds — normalization breaks
    // mean-linearity. All quantities are stored (ADR-0009). An empty component contributes
    // nothing (empty vector = zero contribution).
    const std::size_t d_emb = q_unit.dim();
    // Validate dimensions before indexing: non-empty wrong-dim vectors are OOB (UB).
    if (!child.own_embedding.values.empty() && child.own_embedding.values.size() != d_emb) {
        throw std::logic_error("capability_score: child.own_embedding dimension " +
                               std::to_string(child.own_embedding.values.size()) +
                               " != q_unit.dim()=" + std::to_string(d_emb));
    }
    if (!child.fidelity.empty() && child.fidelity.size() != d_emb) {
        throw std::logic_error("capability_score: child.fidelity dimension " +
                               std::to_string(child.fidelity.size()) +
                               " != q_unit.dim()=" + std::to_string(d_emb));
    }
    if (!parent.own_embedding.values.empty() && parent.own_embedding.values.size() != d_emb) {
        throw std::logic_error("capability_score: parent.own_embedding dimension " +
                               std::to_string(parent.own_embedding.values.size()) +
                               " != q_unit.dim()=" + std::to_string(d_emb));
    }
    // Fuse three dots directly against q_unit without allocating an intermediate vector (PERF 2).
    double directional = 0.0;
    for (std::size_t i = 0; i < d_emb; ++i) {
        double term = 0.0;
        if (!child.own_embedding.values.empty()) {
            term += static_cast<double>(child.own_embedding.values[i]);
        }
        if (!child.fidelity.empty()) {
            term += static_cast<double>(child.fidelity[i]);
        }
        if (!parent.own_embedding.values.empty()) {
            term -= static_cast<double>(parent.own_embedding.values[i]);
        }
        directional += static_cast<double>(q_unit.values[i]) * term;
    }
    const float directional_f = static_cast<float>(directional);

    return directional_f + cal.beta * per_level_loss(parent);
}

}  // namespace setr::core
