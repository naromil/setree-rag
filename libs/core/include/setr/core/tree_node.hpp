#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "setr/core/embedding.hpp"

namespace setr::core {

// A node is referred to by its index within the flat arena held by `Tree`
// (ADR-0002 §1, ADR-0004 §1 LG3). An internal node holds a summary and has
// children; a leaf holds a single atomic assertion and has no children.
using NodeId = std::uint64_t;

struct Node {
    NodeId id{0};      // index into the flat Tree arena
    std::string text;  // summary (internal) or atomic assertion (leaf)
    bool is_leaf{false};

    // THIS node's own embedding, emb(this) — the embedding of this node's text
    // (a summary for an internal node, an atomic assertion for a leaf), in the
    // ambient dimension d_emb. A parent derives its children's embeddings by
    // reading each child's own_embedding from the arena via child_ids (design
    // decision (B)); the additive fidelity DP (ADR-0003 §3) needs no per-parent
    // copy because every child's embedding is stored with the child itself.
    Embedding own_embedding;
    std::vector<NodeId> child_ids;  // for traversal (index-based children)

    // Baseline default-constructed, filled by the fidelity/loss DP (ADR-0003 §3-§4):
    std::vector<float> fidelity;  // ambient dim d_emb; empty until computed
    float loss{0.0F};             // additive scalar

    // The max root-to-leaf path below THIS node, counted in edges. Set AT
    // CREATION everywhere the maintenance path creates nodes: a leaf is 0, the
    // born root of an empty-tree insert and a carried-singleton wrapper are 1,
    // and create_parent is 1 + max child depth (ADR-0023 structural-gap
    // closure). No whole-tree depth pass runs in the maintenance path
    // (insert_leaf, build_tree, maintenance_pass, incremental_rebuild); the
    // legacy whole-tree pass (core::compute_subtree_depths) survives only for
    // apps/playground and the core tests.
    std::uint32_t subtree_depth{0};
};

}  // namespace setr::core
