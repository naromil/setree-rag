#include "tree_rag/core/capability.hpp"

#include "tree_rag/core/embedding.hpp"
#include "tree_rag/core/tree_node.hpp"

namespace tree_rag::core {

float capability_score(const Node& node, const Embedding& q_unit, const Calibration& cal) {
    // capability(P, q) = dot(q_unit, fidelity(P)) + β · loss(P) / loss_baseline
    // An empty fidelity vector (DP not yet run) contributes no directional signal.
    float directional = 0.0F;
    if (!node.fidelity.empty()) {
        directional = q_unit.dot(Embedding{node.fidelity});
    }
    // loss(P) / loss_baseline is a scale-adaptive safeguard (ADR-0006 §1): the ratio
    // keeps β unit-free across embedders. loss_baseline is the median loss over
    // internal nodes, auto-computed by the periodic walk. In the capable regime the
    // whole tree is perfectly representative, so loss_baseline is 0 (every internal
    // node's loss is 0) — dividing by it would yield β·inf/β·NaN and corrupt every
    // decision. When it is 0 the normalized ratio contributes nothing, so degrade to
    // a zero loss term and keep the formula exact in the normal (loss_baseline > 0) case.
    float loss_ratio = 0.0F;
    if (cal.loss_baseline > 0.0F) {
        loss_ratio = node.loss / cal.loss_baseline;
    }
    const float loss_term = cal.beta * loss_ratio;
    return directional + loss_term;
}

bool is_capable(const Node& node, const Embedding& q_unit, const Calibration& cal) {
    return capability_score(node, q_unit, cal) < cal.tau;
}

}  // namespace tree_rag::core
