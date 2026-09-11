#include "setr/core/fidelity.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace setr::core {
namespace {

// Below this consensus norm the children's directions cancel to noise: m̂ is the
// zero vector (no direction to be faithful to) instead of an arbitrarily scaled
// unit vector. Mirrors the faithfulness r < 1e-6 "unknown" threshold.
constexpr float kMinConsensusNorm = 1e-6F;

// Post-order (children-before-parent) DP over the arena starting at `id`. Pure
// arithmetic over stored state: every node's embedding comes from its own
// `own_embedding`, read out of the arena (design decision (B)).
//
// For each internal node P with children C_i and consensus m(P) = mean_i
// (emb(C_i) + fidelity(C_i)):
//   m̂(P)       = m/‖m‖ if ‖m‖ >= kMinConsensusNorm, else 0  (unit consensus)
//   fidelity(P) = m̂(P) − emb(P)  (zero iff the summary direction equals the
//                consensus direction)
//   dispersion(P) = max(0, 1 − ‖m(P)‖)  (uncertainty from a shrunk consensus)
//   loss(P)     = ‖fidelity(P)‖ + dispersion(P) + mean_i loss(C_i)
// Leaves keep fidelity = 0-vector and loss = 0 by definition.
void dp_walk(Tree &tree, NodeId id, std::size_t d_emb) {
    Node &node = tree.node(id);

    // Leaves are their own representative: with no children there is no consensus
    // to drift from, so zero fidelity and zero loss by definition.
    // Empty fidelity = zero contribution (PERF 5): avoids 4*d_emb bytes per leaf in
    // memory and persisted blobs. Parent loop skips empty fidelity vectors.
    if (node.is_leaf) {
        node.fidelity.clear();
        node.loss = 0.0F;
        return;
    }

    const std::vector<NodeId> &child_ids = tree.children(id);
    if (child_ids.empty()) {
        throw std::logic_error("compute_fidelity_loss: internal node has no children");
    }

    // Fail fast: an unchecked empty own_embedding would corrupt every descent score,
    // and there is no embed hook left to synthesize one (ADR-0003 §3 design (B)).
    if (node.own_embedding.values.empty()) {
        throw std::logic_error("compute_fidelity_loss: internal node id=" + std::to_string(id) +
                               " has an unset (empty) own_embedding; set it before the DP");
    }
    if (node.own_embedding.values.size() != d_emb) {
        throw std::logic_error("compute_fidelity_loss: internal node id=" + std::to_string(id) +
                               " own_embedding dimension " +
                               std::to_string(node.own_embedding.values.size()) +
                               " != d_emb=" + std::to_string(d_emb));
    }

    // Recurse into children first (post-order).
    for (NodeId child_id : child_ids) {
        dp_walk(tree, child_id, d_emb);
    }

    std::vector<float> centroid(d_emb, 0.0F);
    float child_loss_sum = 0.0F;
    for (NodeId child_id : child_ids) {
        const Node &child = tree.node(child_id);

        // Each child's own embedding emb(C_i) is its stored own_embedding; the DP
        // never consults an embedder, so a dimension mismatch here is a corrupt tree.
        const std::vector<float> &child_emb = child.own_embedding.values;
        if (child_emb.size() != d_emb) {
            throw std::logic_error(
                "compute_fidelity_loss: child id=" + std::to_string(child_id) +
                " own_embedding dimension mismatch (expected d_emb=" + std::to_string(d_emb) +
                ", got " + std::to_string(child_emb.size()) + ")");
        }
        for (std::size_t d = 0; d < d_emb; ++d) {
            centroid[d] += child_emb[d];
        }
        if (!child.fidelity.empty()) {
            for (std::size_t d = 0; d < d_emb; ++d) {
                centroid[d] += child.fidelity[d];
            }
        }
        child_loss_sum += child.loss;
    }

    const float child_count = static_cast<float>(child_ids.size());
    for (std::size_t d = 0; d < d_emb; ++d) {
        centroid[d] /= child_count;
    }

    // m(P) = mean_i (emb(C_i) + fidelity(C_i)) accumulated above — the children's
    // consensus. m̂(P) is the unit consensus: m/‖m‖, or the zero vector when
    // ‖m‖ < kMinConsensusNorm (symmetric cancellation → no direction to be
    // faithful to). Normalize the centroid buffer in place.
    float m_norm_sq = 0.0F;
    for (std::size_t d = 0; d < d_emb; ++d) {
        m_norm_sq += centroid[d] * centroid[d];
    }
    const float m_norm = std::sqrt(m_norm_sq);
    if (m_norm < kMinConsensusNorm) {
        std::fill(centroid.begin(), centroid.end(), 0.0F);
    } else {
        for (std::size_t d = 0; d < d_emb; ++d) {
            centroid[d] /= m_norm;
        }
    }

    // fidelity(P) = m̂(P) − emb(P): zero iff the summary direction equals the
    // consensus direction. Degenerate case: ‖m‖ < 1e-6 (symmetric cancellation)
    // makes m̂ = 0, so fidelity = −emb and loss ≈ ‖emb(P)‖ + 1 + mean child loss —
    // faithful to the old behavior (centroid 0 → faithfulness unknown), finite,
    // no NaN.
    std::vector<float> fidelity(d_emb, 0.0F);
    float fidelity_norm_sq = 0.0F;
    for (std::size_t d = 0; d < d_emb; ++d) {
        fidelity[d] = centroid[d] - node.own_embedding.values[d];
        fidelity_norm_sq += fidelity[d] * fidelity[d];
    }

    // loss(P) = ||fidelity(P)|| + dispersion(P) + mean_i loss(C_i), where
    // dispersion(P) = max(0, 1 − ‖m(P)‖) charges a shrunk consensus (small ‖m‖)
    // even when its direction is still well defined.
    const float fidelity_norm = std::sqrt(fidelity_norm_sq);
    const float dispersion = std::max(0.0F, 1.0F - m_norm);
    node.fidelity = std::move(fidelity);
    node.loss = fidelity_norm + dispersion + child_loss_sum / child_count;
}

// Post-order (children-before-parent) depth pass over the arena starting at `id`.
// Pure arithmetic over stored structure: a leaf has no children and is 0; an
// internal node is 1 + the largest of its children's depths. Mirrors the shape of
// dp_walk so both passes share one structural guard.
void depth_walk(Tree &tree, NodeId id) {
    Node &node = tree.node(id);

    // Leaves hold no subtree: zero depth by definition.
    if (node.is_leaf) {
        node.subtree_depth = 0;
        return;
    }

    const std::vector<NodeId> &child_ids = tree.children(id);
    if (child_ids.empty()) {
        throw std::logic_error("compute_subtree_depths: internal node has no children");
    }

    // Recurse into children first (post-order), then take the max child depth.
    std::uint32_t max_child_depth = 0;
    for (NodeId child_id : child_ids) {
        depth_walk(tree, child_id);
        const std::uint32_t child_depth = tree.node(child_id).subtree_depth;
        if (child_depth > max_child_depth) {
            max_child_depth = child_depth;
        }
    }

    node.subtree_depth = max_child_depth + 1;
}

}  // namespace

void compute_fidelity_loss(Tree &tree, std::size_t d_emb) {
    if (d_emb == 0) {
        throw std::invalid_argument("compute_fidelity_loss: d_emb must be positive");
    }
    // An empty arena has no root to walk — nothing to compute.
    if (tree.empty()) {
        return;
    }
    dp_walk(tree, tree.root(), d_emb);
}

void compute_subtree_fidelity_loss(Tree &tree, NodeId id, std::size_t d_emb) {
    if (d_emb == 0) {
        throw std::invalid_argument("compute_subtree_fidelity_loss: d_emb must be positive");
    }
    // No empty-tree special case: the walk resolves `id` through Tree::node, which
    // throws std::out_of_range for a nonexistent id (propagated as-is, documented
    // in the header). For id == tree.root() this is bit-identical to
    // compute_fidelity_loss — dp_walk runs the same recurrence over the same nodes.
    dp_walk(tree, id, d_emb);
}

void compute_subtree_depths(Tree &tree) {
    // An empty arena has no root to walk — nothing to compute.
    if (tree.empty()) {
        return;
    }
    depth_walk(tree, tree.root());
}

}  // namespace setr::core
