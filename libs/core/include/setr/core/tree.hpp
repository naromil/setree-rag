#pragma once

#include <vector>

#include "setr/core/tree_node.hpp"

namespace setr::core {

// A flat, index-based arena of nodes referenced by `NodeId` (the index into the
// flat vector). Avoiding a recursive shared_ptr object graph keeps traversal
// cache-friendly and allows the future SQLite store to serialize nodes by id.
class Tree {
  public:
    Node &node(NodeId id);
    const Node &node(NodeId id) const;

    const std::vector<NodeId> &children(NodeId id) const;
    NodeId root() const { return root_id_; }
    void set_root(NodeId id) { root_id_ = id; }

    // True when the arena holds no nodes — a tree with nothing to cut.
    bool empty() const { return nodes_.empty(); }

    // Number of nodes currently in the arena.
    std::size_t size() const { return nodes_.size(); }

    // The largest id handed out so far (0 when none has been handed out).
    // Monotonic: it does not decrease when nodes are deleted, so it is NOT
    // size()-1 in general.
    NodeId max_id() const { return next_id_ == 0 ? NodeId{0} : static_cast<NodeId>(next_id_ - 1); }

    // Leaf / internal node counts, maintained incrementally by add_node.
    std::size_t leaf_count() const { return leaf_count_; }
    std::size_t internal_count() const { return internal_count_; }

    // Appends a node, handing out the next id from the arena's monotonic
    // counter, and returns that id.
    NodeId add_node(Node &&n);

  private:
    std::vector<Node> nodes_;
    NodeId next_id_{0};  // the id the next add_node will hand out
    std::size_t leaf_count_{0};
    std::size_t internal_count_{0};
    NodeId root_id_{0};
};

}  // namespace setr::core
