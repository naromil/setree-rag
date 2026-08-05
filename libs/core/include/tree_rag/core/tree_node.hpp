#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "tree_rag/core/embedding.hpp"

namespace tree_rag::core {

// A node is referred to by its index within the flat arena held by `Tree`
// (ADR-0002 §1, ADR-0004 §1 LG3). An internal node holds a summary and has
// children; a leaf holds a single atomic assertion and has no children.
using NodeId = std::uint64_t;

struct Node {
    NodeId id{0};                              // index into the flat Tree arena
    std::string text;                          // summary (internal) or atomic assertion (leaf)
    bool is_leaf{false};

    // THIS node's own embedding, emb(this) — the embedding of this node's text
    // (a summary for an internal node, an atomic assertion for a leaf), in the
    // ambient dimension d_emb. A parent derives its children's embeddings by
    // reading each child's own_embedding from the arena via child_ids (design
    // decision (B)); the additive fidelity DP (ADR-0003 §3) needs no per-parent
    // copy because every child's embedding is stored with the child itself.
    Embedding own_embedding;
    std::vector<NodeId> child_ids;             // for traversal (index-based children)

    // Baseline default-constructed, filled by the fidelity/loss DP (ADR-0003 §3-§4):
    std::vector<float> fidelity;               // ambient dim d_emb; empty until computed
    float loss{0.0F};                          // additive scalar

    // Baseline default-constructed, filled by the whole-tree depth pass
    // (core::compute_subtree_depths): the max root-to-leaf path below THIS node,
    // counted in edges. A leaf has no children, so its subtree depth is 0; an
    // internal node's is 1 + max over its children.
    std::uint32_t subtree_depth{0};
};

}  // namespace tree_rag::core
