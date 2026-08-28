#pragma once

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace setr::maintain {

// Per-level HIT oracle state persisted for G1 kNN patching (ADR-0023 Decision 3).
// Each level stores the dense community assignment (Leiden -> natural_subcluster
// renumbered 0..K-1, tie -> lowest member id) and the per-vertex sorted top-k
// adjacency list (exactly what knn_graph returns as Graph). This is the minimal
// state required for O(level_size*d) incremental patching.
struct PerLevelHierarchyState {
    // community_assignment[i] = community id of member i at this level.
    // Length == member count of the level (dense 0..K-1).
    std::vector<std::size_t> community_assignment;

    // knn_adjacency[u] = sorted list of (v, weight) pairs for vertex u.
    // Each inner vector is sorted by ascending v (as returned by knn_graph).
    // Length == member count of the level; may be empty before level is built.
    std::vector<std::vector<std::pair<std::size_t, float>>> knn_adjacency;

    // max member height at this level, for interval carry-forward cap.
    std::uint32_t height{0};
};

struct HierarchyState {
    // levels[0] = leaf level, size == clustering depth (<= max_height+16).
    std::vector<PerLevelHierarchyState> levels;

    bool empty() const noexcept { return levels.empty(); }
};

}  // namespace setr::maintain
