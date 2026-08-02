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

    // Embeddings of the direct children (used by the additive fidelity DP, ADR-0003 §3).
    std::vector<Embedding> children_embeddings;
    std::vector<NodeId> child_ids;             // for traversal (index-based children)

    // Baseline default-constructed, filled by the fidelity/loss DP (ADR-0003 §3-§4):
    std::vector<float> fidelity;               // ambient dim d_emb; empty until computed
    float loss{0.0f};                          // additive scalar
};

}  // namespace tree_rag::core
