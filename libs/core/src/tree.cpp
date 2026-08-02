#include "tree_rag/core/tree.hpp"

#include <stdexcept>

namespace tree_rag::core {

Node& Tree::node(NodeId id) {
    if (id >= nodes_.size()) {
        throw std::out_of_range("Tree::node: invalid NodeId (out of bounds)");
    }
    return nodes_[id];
}

const Node& Tree::node(NodeId id) const {
    if (id >= nodes_.size()) {
        throw std::out_of_range("Tree::node: invalid NodeId (out of bounds)");
    }
    return nodes_[id];
}

std::vector<NodeId> Tree::children(NodeId id) const {
    return node(id).child_ids;
}

void Tree::add_node(Node&& n) {
    n.id = nodes_.size();
    nodes_.push_back(std::move(n));
}

}  // namespace tree_rag::core
