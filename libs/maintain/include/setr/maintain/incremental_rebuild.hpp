#pragma once

#include <cstddef>
#include <vector>

#include "setr/core/embedder.hpp"
#include "setr/core/hierarchy_state.hpp"
#include "setr/core/tree.hpp"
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

// G1 helper: patch per-level kNN graph O(level_size·d) — landed 2026-08-28. For each dirty i,
// recompute its top-k over all n (n·d); for each clean j, recompute only if dirty positive sim or
// old edge exists, else carry filtered old adjacency. Complete/k0/many-dirty fallback to full
// knn_graph. Bit-identical to knn_graph(new).
Graph patch_knn_graph(const Graph &old_graph,
                      const std::vector<setr::core::Embedding> &old_centroids,
                      const std::vector<setr::core::Embedding> &new_centroids,
                      const std::vector<bool> &is_new_or_changed, std::size_t k_neighbors);
// Candidate set (ADR-0023 Decision 6) = the union of the former parents of the
// new parent's ACTUAL children (plus the identical-children fast-path candidate,
// shared string, still faithfulness-gated) — restricted, replacing the v0
// all-old-internals over-approximation. Empty node contract: text="" and
// embedding is mean(child own_embeddings) preserved via cluster_hierarchy birth
// embedding.
IncrementalRebuildResult incremental_rebuild(setr::core::Tree &tree,
                                             setr::core::HierarchyState &hierarchy,
                                             const setr::core::Embedder &embedder,
                                             const MaintainOptions &opts, std::size_t d_emb);

// Helper for build_tree: construct HierarchyState from freshly built levels
// and per-level graphs. If per_level_graphs empty, they are recomputed via knn_graph.
// community_assignment is the Leiden -> natural_subcluster dense partition (0..K-1)
// recomputed via leiden_communities + natural_subcluster (dense renumber) UNLESS
// `precomputed_partitions` covers every level (one partition per level, each sized
// to its level's node count) — then the deterministic second run is skipped and the
// caller's clustering-time partitions are used verbatim (ADR-0023 Decision 4).
setr::core::HierarchyState build_hierarchy_state(
    const setr::core::Tree &tree, const std::vector<std::vector<setr::core::NodeId>> &levels,
    const std::vector<Graph> &per_level_graphs, std::size_t k_neighbors, float resolution = 1.0F,
    const std::vector<std::vector<std::size_t>> &precomputed_partitions = {});
}  // namespace setr::maintain
