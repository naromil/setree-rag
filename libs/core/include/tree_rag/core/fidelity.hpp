#pragma once

#include <cstddef>
#include <functional>
#include <vector>

#include "tree_rag/core/tree.hpp"

namespace tree_rag::core {

// Caller-supplied source of a node's own embedding emb(X) in ambient dim d_emb.
// This replaces the absent in-core embedder: the online slice stores no per-node
// embeddings other than `children_embeddings`, so the caller drives the DP with
// synthetic or real embeddings through this hook.
using EmbedNodeFn = std::function<std::vector<float>(const Node&)>;

// Post-order (children-before-parent) additive DP from ADR-0003 §3-§4, canonical
// form. For each internal node P:
//   approx_leaves_centroid(P) = mean_i ( emb(C_i) + fidelity(C_i) )
//   fidelity(P)               = approx_leaves_centroid(P) - emb(P)
//   loss(P)                   = ||fidelity(P)|| + mean_i loss(C_i)
// Each child's embedding emb(C_i) is read from `P.children_embeddings` when that
// vector is fully populated (one entry per child); otherwise it comes from
// `embed_node(child)`. The parent's own embedding emb(P) always comes from
// `embed_node(P)`; because the root has no parent, its embedding is never stored
// anywhere, so `embed_node` must supply one for it. Leaves keep fidelity = 0-vector
// and loss = 0 by definition.
void compute_fidelity_loss(Tree& tree, std::size_t d_emb, const EmbedNodeFn& embed_node);

}  // namespace tree_rag::core
