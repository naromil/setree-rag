#pragma once

#include <vector>

#include "tree_rag/core/tree_node.hpp"

namespace tree_rag::core {

// A flat, index-based arena of nodes referenced by `NodeId` (the index into the
// flat vector). Avoiding a recursive shared_ptr object graph keeps traversal
// cache-friendly and allows the future SQLite store to serialize nodes by id.
class Tree {
   public:
    Node& node(NodeId id);
    const Node& node(NodeId id) const;

    std::vector<NodeId> children(NodeId id) const;
    NodeId root() const { return root_id_; }
    void set_root(NodeId id) { root_id_ = id; }

    // True when the arena holds no nodes — a tree with nothing to cut.
    bool empty() const { return nodes_.empty(); }

    // Appends a node, assigning it the next arena index as its id.
    void add_node(Node&& n);

   private:
    std::vector<Node> nodes_;
    NodeId root_id_{0};
};

}  // namespace tree_rag::core
