#pragma once

#include <cstddef>
#include <vector>

#include "setr/core/embedder.hpp"
#include "setr/core/hierarchy_state.hpp"
#include "setr/core/tree.hpp"
#include "setr/maintain/cluster_hierarchy.hpp"
#include "setr/maintain/leiden.hpp"
#include "setr/maintain/maintenance_pass.hpp"

namespace setr::maintain {

struct IncrementalRebuildResult {
    std::size_t levels_rebuilt{0};
    std::size_t parents_created{0};
    std::size_t wrappers_created{0};
    std::size_t empty_nodes{0};
    std::size_t reused_nodes{0};
    std::vector<std::vector<setr::core::NodeId>> dirty_levels;
};

// G1 helper: patch per-level kNN graph O(level_size·d) (ADR-0023 structural-gap
// closure, generalized from the level-0-only add case). `old_pos_of_new[j]` is
// the position of new vertex j in the OLD member list (old_centroids /
// old_graph), or the `npos` sentinel when j is a NEW vertex; old members absent
// from new are REMOVED. dirty = new vertices + vertices whose old centroid
// differs from the new one component-wise (exact !=). For each dirty i,
// recompute its top-k over all n (n·d); for each clean j, recompute only if a
// dirty has positive sim to j or an old neighbor was removed or turned dirty,
// else carry the filtered old adjacency re-scored with the new similarities.
// Complete/k0/many-dirty/size-mismatch fall back to full knn_graph. Bit-identical
// to knn_graph(new_centroids, k_neighbors); the level-0 identity-prefix mapping
// behaves exactly as the original add-only patch.
Graph patch_knn_graph(const Graph &old_graph,
                      const std::vector<setr::core::Embedding> &old_centroids,
                      const std::vector<setr::core::Embedding> &new_centroids,
                      const std::vector<std::size_t> &old_pos_of_new,  // npos sentinel = new vertex
                      std::size_t k_neighbors);
// Candidate set (ADR-0023 Decision 6): the union of the former parents of the
// new parent's ACTUAL children (gated behind kFormerParentReuseEnabled,
// currently false) plus the ALWAYS-active identical-children fast-path
// candidate (the shared NON-empty child text, faithfulness-gated) — restricted,
// replacing the v0 all-old-internals over-approximation. Empty node contract:
// text="" and embedding is mean(child own_embeddings) preserved via
// cluster_hierarchy birth embedding.
IncrementalRebuildResult incremental_rebuild(setr::core::Tree &tree,
                                             setr::core::HierarchyState &hierarchy,
                                             const setr::core::Embedder &embedder,
                                             const MaintainOptions &opts, std::size_t d_emb);

// Helper for build_tree / the full-rebuild delegate path: construct
// HierarchyState from a freshly built ClusterHierarchyResult, consuming the
// clustering-time oracle (ADR-0023 Decision 4 / structural-gap closure):
// per-level member lists (parents + carried singletons — the FULL clustering
// input), per-level kNN graphs, final dense partitions (Leiden ->
// natural_subcluster), pre-natural_subcluster Leiden partitions, per-level
// parent lists, and per-level clustering centroids. community_assignment is the
// recorded partition; knn_adjacency the recorded graph; leiden_assignment the
// recorded pre-subcluster partition; member_ids the recorded member list;
// parent_ids the next level's member list ({root} per community for a
// guard-fired level, {root} for the final root level); member_centroids the
// level's clustering centroids (level 0 stays EMPTY — derived from the tree).
// If a per-level record is missing/misaligned it is recomputed deterministically
// via knn_graph + leiden_communities + natural_subcluster (external callers
// without a full result).
setr::core::HierarchyState build_hierarchy_state(const setr::core::Tree &tree,
                                                 const ClusterHierarchyResult &result,
                                                 std::size_t k_neighbors, float resolution = 1.0F);
}  // namespace setr::maintain
