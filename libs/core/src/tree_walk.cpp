#include "setr/core/tree_walk.hpp"

#include <functional>
#include <unordered_set>
#include <vector>

namespace setr::core {

std::vector<NodeId> collect_all_ids(const Tree &tree) {
    if (tree.empty()) {
        return {};
    }
    std::vector<NodeId> ids;
    std::unordered_set<NodeId> visited;
    std::function<void(NodeId)> visit = [&](NodeId id) {
        if (!visited.insert(id).second) {
            return;
        }
        ids.push_back(id);
        for (const NodeId child : tree.children(id)) {
            visit(child);
        }
    };
    visit(tree.root());
    return ids;
}

}  // namespace setr::core
