#pragma once

#include <cstddef>
#include <stdexcept>

#include "setr/core/tree.hpp"

namespace setr::core {

// Post-order (children-before-parent) DP from ADR-0003 §2–§4 (the spherical
// amendment of the §3–§4 additive recurrence). For each internal node P with
// children C_i and consensus m(P) = mean_i (emb(C_i) + fidelity(C_i)):
//   m̂(P)       = m/‖m‖ if ‖m‖ >= 1e-6, else 0   (unit consensus)
//   fidelity(P) = m̂(P) − emb(P)  (zero iff the summary direction equals the
//                consensus direction)
//   loss(P)     = ‖fidelity(P)‖ + max(0, 1 − ‖m(P)‖) + mean_i loss(C_i)
// Leaves keep fidelity = 0-vector and loss = 0 by definition. Magnitude is
// discarded at each level: a child's stored emb(C_i) + fidelity(C_i) is its unit
// consensus m̂(C_i), not a leaf centroid.
//
// Every embedding is read from stored state (design decision (B)): a child's
// emb(C_i) is that child's own `own_embedding` in the arena, and the parent's
// emb(P) is its own `own_embedding`. There is no caller-supplied embed hook — the
// DP is pure arithmetic over the tree it is given. The root has no parent, so its
// `own_embedding` must be set like any other internal node's before this runs.
//
// @param tree  the arena to compute in place; fidelity/loss are filled on every node
// @param d_emb the ambient embedder dimension; every own_embedding (and the
//              resulting fidelity) must have exactly this many components
//
// @throws std::logic_error   if an internal node's own_embedding is unset (empty)
//                            or has the wrong dimension, or if a child's
//                            own_embedding dimension disagrees with d_emb
// @throws std::invalid_argument if d_emb == 0 (would silently degenerate every
//                               fidelity to empty and corrupt capability scoring)
void compute_fidelity_loss(Tree &tree, std::size_t d_emb);

// Post-order (children-before-parent) additive DP from ADR-0003 §2–§4 (the
// spherical amendment of the §3–§4 additive recurrence), scoped to the subtree
// rooted at `id`: exactly the recurrence of compute_fidelity_loss, but the walk
// starts at `id` and never leaves its subtree. The subtree root's
// `own_embedding` must be set like any other internal node's before this runs.
// For id == tree.root() this is identical to compute_fidelity_loss — same float
// operation order over the same nodes, bit-identical results.
//
// Every embedding is read from stored state (design decision (B)), exactly as in
// compute_fidelity_loss; nodes outside the subtree are never read or written.
// A subtree call's failures carry the whole-tree name in the message: the shared
// walk prefixes every error with "compute_fidelity_loss:" regardless of which
// entry point invoked it — except the d_emb == 0 guard, which throws
// std::invalid_argument with the "compute_subtree_fidelity_loss:" prefix.
//
// @param tree  the arena to compute in place; fidelity/loss are filled on the
//              subtree's nodes only
// @param id    the subtree root; a nonexistent id throws std::out_of_range — there
//              is NO empty-tree special case, the id lookup propagates as-is
// @param d_emb the ambient embedder dimension; every own_embedding (and the
//              resulting fidelity) must have exactly this many components
//
// @throws std::out_of_range   if `id` does not exist in the arena
// @throws std::logic_error    if an internal node's own_embedding is unset (empty)
//                             or has the wrong dimension, or if a child's
//                             own_embedding dimension disagrees with d_emb — the
//                             same failures compute_fidelity_loss raises, from the
//                             shared post-order walk
// @throws std::invalid_argument if d_emb == 0 (would silently degenerate every
//                               fidelity to empty and corrupt capability scoring)
void compute_subtree_fidelity_loss(Tree &tree, NodeId id, std::size_t d_emb);

// Post-order (children-before-parent) whole-tree pass that fills every node's
// `subtree_depth`: the max root-to-leaf path below the node, counted in edges.
//   leaf     -> 0                          (a leaf has no children)
//   internal -> 1 + max_i subtree_depth(C_i)
//
// Pure arithmetic over the arena — it reads only child_ids and is_leaf, never an
// embedder, and writes only subtree_depth. An empty tree has no root to walk and
// is a no-op.
//
// @param tree  the arena to compute in place; subtree_depth is filled on every node
//
// @throws std::logic_error if a non-leaf node has no children (malformed tree —
//                          the same well-formedness assumption compute_fidelity_loss
//                          relies on, so the two passes can share one guard style)
void compute_subtree_depths(Tree &tree);

// The per-level loss of a node — the depth-normalized form of the stored loss,
// used at USE TIME (capability scoring, maintenance gates, baselines). loss(P)
// sums one term per level (ADR-0003 §4), so it is monotone in subtree depth: a
// deep subtree accumulates loss even when every level is clean. Dividing by
// (subtree_depth + 1) yields the mean per-level deviation, the convention every
// loss comparison shares. A stale/unset subtree_depth (0) degrades to raw loss
// (divide by 1) — the pre-normalization behavior. Leaves yield 0 (their loss is
// 0 by definition).
//
// @param node the node whose stored loss is normalized
// @return node.loss / (node.subtree_depth + 1)
inline float per_level_loss(const Node &node) {
    return node.loss / (static_cast<float>(node.subtree_depth) + 1.0F);
}

// The ADR-0003 §3 centroid of a node: own_embedding + fidelity (leaves have zero
// fidelity, so a leaf's centroid is its own_embedding). The centroid is derived,
// never stored — the same convention as the build recipe. Fail fast on a
// dimension disagreement between own_embedding and fidelity (a corrupt tree).
//
// @param node the node whose centroid is derived
// @return own_embedding + fidelity, component-wise
//
// @throws std::logic_error if fidelity is non-empty and disagrees in dimension
//         with own_embedding
inline Embedding centroid(const Node &node) {
    const std::size_t d = node.own_embedding.dim();
    if (!node.fidelity.empty() && node.fidelity.size() != d) {
        throw std::logic_error("centroid: fidelity dimension disagrees with own_embedding");
    }
    Embedding c{node.own_embedding};
    if (!node.fidelity.empty()) {
        for (std::size_t k = 0; k < d; ++k) {
            c.values[k] += node.fidelity[k];
        }
    }
    return c;
}

}  // namespace setr::core
