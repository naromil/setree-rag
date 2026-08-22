#pragma once

#include <vector>

#include "setr/core/tree.hpp"

namespace setr::core {

// DFS-from-root enumeration of every node in the arena, in pre-order (a node
// before its children, children in stored order). Tree exposes no iteration
// API, so a well-formed tree is enumerated by starting at root() and following
// children(); the visited set guards a malformed cyclic arena from infinite
// recursion and guarantees each node appears exactly once. Because the walk
// starts at root(), nodes unreachable from root() (orphans in a corrupt arena)
// are never returned.
//
// @param tree the arena to enumerate
// @return every node reachable from tree.root(), in pre-order DFS order
std::vector<NodeId> collect_all_ids(const Tree &tree);

}  // namespace setr::core
