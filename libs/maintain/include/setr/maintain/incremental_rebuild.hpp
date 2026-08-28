#pragma once

#include <cstddef>
#include <vector>

#include "setr/core/embedder.hpp"
#include "setr/core/tree.hpp"
#include "setr/maintain/hierarchy_state.hpp"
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

// G1 helper: patch per-level kNN graph O(level_size·d) interface.
//
// ADR-0023: full recompute for v0 parity, O(n²d); future G1 patch will do
// O(level_size·d) eviction. Currently this stub does a full knn_graph recompute
// which is bit-identical to knn_graph(new_centroids) — correct but O(n²d)
// placeholder. Correctness requires patched == full recompute; G1 parity tests
// enforce bit-identicality. This preserves the interface for the incremental
// G1 patch which will evict only changed rows.
Graph patch_knn_graph(const Graph &old_graph,
                      const std::vector<setr::core::Embedding> &old_centroids,
                      const std::vector<setr::core::Embedding> &new_centroids,
                      const std::vector<bool> &is_new_or_changed, std::size_t k_neighbors);
// Incremental rebuild: cluster_hierarchy + faithfulness-gated reuse.
// Candidate set = all old_internals (over-approximation of former parents of
// actual children, faithfulness gate mitigates) — v0 intentional. Empty node
// contract: text="" and embedding is mean(child own_embeddings) preserved via
// cluster_hierarchy birth embedding.
IncrementalRebuildResult incremental_rebuild(setr::core::Tree &tree, HierarchyState &hierarchy,
                                             const setr::core::Embedder &embedder,
                                             const MaintainOptions &opts, std::size_t d_emb);

// Helper for build_tree: construct HierarchyState from freshly built levels
// and per-level graphs. If per_level_graphs empty, they are recomputed via knn_graph.
// community_assignment is the Leiden -> natural_subcluster dense partition (0..K-1)
// recomputed via leiden_communities + natural_subcluster (dense renumber).
HierarchyState build_hierarchy_state(const setr::core::Tree &tree,
                                     const std::vector<std::vector<setr::core::NodeId>> &levels,
                                     const std::vector<Graph> &per_level_graphs,
                                     std::size_t k_neighbors, float resolution = 1.0F);
}  // namespace setr::maintain
