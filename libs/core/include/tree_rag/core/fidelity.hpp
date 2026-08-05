#pragma once

#include <cstddef>

#include "tree_rag/core/tree.hpp"

namespace tree_rag::core {

// Post-order (children-before-parent) additive DP from ADR-0003 §3-§4, canonical
// form. For each internal node P with children C_i:
//   fidelity(P) = ( mean_i emb(C_i.own_embedding) − emb(P.own_embedding) )
//               + mean_i fidelity(C_i)
//   loss(P)     = ||fidelity(P)|| + mean_i loss(C_i)
// Leaves keep fidelity = 0-vector and loss = 0 by definition.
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
void compute_fidelity_loss(Tree& tree, std::size_t d_emb);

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
void compute_subtree_depths(Tree& tree);

}  // namespace tree_rag::core
