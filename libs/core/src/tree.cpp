#include "setr/core/tree.hpp"

#include <stdexcept>

namespace setr::core {

Node &Tree::node(NodeId id) {
    if (id >= nodes_.size()) {
        throw std::out_of_range("Tree::node: invalid NodeId (out of bounds)");
    }
    return nodes_[id];
}

const Node &Tree::node(NodeId id) const {
    if (id >= nodes_.size()) {
        throw std::out_of_range("Tree::node: invalid NodeId (out of bounds)");
    }
    return nodes_[id];
}

const std::vector<NodeId> &Tree::children(NodeId id) const {
    return node(id).child_ids;
}

NodeId Tree::add_node(Node &&n) {
    const NodeId id = next_id_++;
    n.id = id;
    if (n.is_leaf) {
        ++leaf_count_;
    } else {
        ++internal_count_;
    }
    nodes_.push_back(std::move(n));
    return id;
}

}  // namespace setr::core
