#include "setr/core/capability.hpp"

#include <cstddef>
#include <stdexcept>

#include "setr/core/embedding.hpp"
#include "setr/core/fidelity.hpp"
#include "setr/core/tree_node.hpp"

namespace setr::core {

float capability_score(const Node &parent, const Node &child, const Embedding &q_unit,
                       const Calibration &cal) {
    // capability(P, C_i, q) = dot(q_unit, emb(C_i) + fid(C_i) − emb(P)) + β · loss(P) /
    // loss_baseline (ADR-0017 §3). The directional term is per-child: the specific child whose
    // direction the prompt cares about. All quantities are stored (ADR-0009). An empty
    // component contributes nothing (empty vector = zero contribution).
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

    // per_level_loss(P) / loss_baseline is a scale-adaptive safeguard (ADR-0006
    // §1): the ratio keeps β unit-free across embedders. loss_baseline is the
    // median PER-LEVEL loss over internal nodes, auto-computed by the refresh at
    // the end of build_tree and after a component rebuild in run_maintenance_pass.
    // The raw loss(P) is monotone in subtree depth (ADR-0003 §4 sums one
    // term per level), so a deep subtree would over-weight the loss term even
    // when every level is clean; normalizing by (subtree_depth + 1) makes the
    // numerator and the baseline share the same per-level convention. In the
    // capable regime the whole tree is perfectly representative, so
    // loss_baseline is 0 (every internal node's loss is 0) — dividing by it
    // would yield β·inf/β·NaN and corrupt every decision. When it is 0 the
    // normalized ratio contributes nothing, so degrade to a zero loss term and
    // keep the formula exact in the normal (loss_baseline > 0) case.
    float loss_ratio = 0.0F;
    if (cal.loss_baseline > 0.0F) {
        loss_ratio = per_level_loss(parent) / cal.loss_baseline;
    }
    const float loss_term = cal.beta * loss_ratio;
    return directional_f + loss_term;
}

}  // namespace setr::core
