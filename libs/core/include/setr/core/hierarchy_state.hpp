#pragma once

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "setr/core/embedding.hpp"
#include "setr/core/tree_node.hpp"

namespace setr::core {

// Per-level HIT oracle state persisted for G1 kNN patching and per-level
// incremental rebuild (ADR-0023 Decision 3). Each level stores the dense
// community assignment (Leiden -> natural_subcluster renumbered 0..K-1, tie ->
// lowest member id), the per-vertex sorted top-k adjacency list (exactly what
// knn_graph returns as Graph), and — for the per-level incremental rebuild —
// the level's member list, per-member centroids, per-community parent ids, and
// the pre-natural_subcluster Leiden assignment. This is the minimal state
// required for O(level_size*d) incremental patching and affected-community
// recomputation.
struct PerLevelHierarchyState {
    // community_assignment[i] = community id of member i at this level.
    // Length == member count of the level (dense 0..K-1). This is the final
    // partition AFTER natural_subcluster.
    std::vector<std::size_t> community_assignment;

    // knn_adjacency[u] = sorted list of (v, weight) pairs for vertex u.
    // Each inner vector is sorted by ascending v (as returned by knn_graph).
    // Length == member count of the level; may be empty before level is built.
    std::vector<std::vector<std::pair<std::size_t, float>>> knn_adjacency;

    // max member height at this level, for interval carry-forward cap.
    std::uint32_t height{0};

    // member_ids[i] = the arena node id of member i at this level, in vertex
    // order (parents in ascending final-community order, then carried
    // singletons in ascending community order; level 0 = the sorted leaves;
    // the final root level = {root}). The per-level dirty test compares this
    // against the current member list, so a carried singleton appears in the
    // member_ids of every consecutive level it is carried through, and is
    // absent from the member_ids of levels above the one where it joined a
    // plural community.
    std::vector<NodeId> member_ids;

    // member_centroids[i] = the clustering centroid of member i (the exact
    // values the level's kNN graph was computed over — the level's input
    // centroids: leaf own_embeddings for level 0, the materialized parent
    // centroids / carried input centroids for higher levels). Level 0 stays
    // EMPTY: leaf centroids are the leaves' own_embeddings, immutable, and are
    // derived from the tree when needed (avoids duplicating all leaf
    // embeddings). A level's dirty test compares these component-wise (exact
    // !=) against the freshly recomputed centroids.
    std::vector<Embedding> member_centroids;

    // parent_ids[c] = the arena node id that represents final community c
    // (dense 0..K-1 of community_assignment) at the NEXT level: the parent
    // arena node for a plural community (preserved or newly created), or the
    // carried singleton member itself for a singleton community. In other
    // words, parent_ids == the next level's member_ids (ascending community
    // order). The final root level = {root}.
    std::vector<NodeId> parent_ids;

    // leiden_assignment[i] = the Leiden partition of member i BEFORE
    // natural_subcluster (same length as community_assignment, dense 0..K-1).
    // Needed for exact unchanged-community matching: a community is unchanged
    // iff its member set and its pre-natural-subcluster Leiden community are
    // both identical to the old record.
    std::vector<std::size_t> leiden_assignment;
};

struct HierarchyState {
    // levels[0] = leaf level, size == clustering depth (<= max_height+16).
    std::vector<PerLevelHierarchyState> levels;

    bool empty() const noexcept { return levels.empty(); }
};

}  // namespace setr::core
