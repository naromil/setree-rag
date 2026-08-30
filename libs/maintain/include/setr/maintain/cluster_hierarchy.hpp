#pragma once

#include <cstddef>
#include <vector>

#include "setr/core/embedding.hpp"
#include "setr/core/tree.hpp"
#include "setr/core/tree_node.hpp"
#include "setr/maintain/leiden.hpp"

namespace setr::maintain {

// The outcome of the deterministic multi-level clustering loop: the id of the
// single root node plus the per-level node lists (levels[0] = the input
// members) for the caller's deferred summarization pass.
//
// `per_level_graphs` and `per_level_partitions` record, one entry per level in
// `levels`, the exact kNN graph used at that loop level and the final dense
// partition after natural_subcluster (the partition that materialized the
// level's parents). `per_level_leiden` records the pre-natural_subcluster
// Leiden partition (needed for exact unchanged-community matching),
// `per_level_members` the current member list of each loop iteration (the
// parents plus the carried singletons — the full clustering input, aligning
// with per_level_graphs/per_level_partitions), `per_level_parents` the parents
// materialized at the level (new_nodes, ascending community id order), and
// `per_level_centroids` the clustering centroids of the level's members. The
// final root level (a single node) has an empty graph entry, the trivial {0}
// partitions, member list {root}, parents {root}, and the root's centroid.
// These let build_hierarchy_state reuse the clustering-time oracle instead of
// rerunning the deterministic Leiden + natural_subcluster (ADR-0023 Decision 4;
// structural-gap closure extends the oracle with the per-level incremental
// fields).
struct ClusterHierarchyResult {
    setr::core::NodeId root = 0;
    std::vector<std::vector<setr::core::NodeId>> levels;
    std::vector<Graph> per_level_graphs;
    std::vector<std::vector<std::size_t>> per_level_partitions;
    std::vector<std::vector<std::size_t>> per_level_leiden;
    std::vector<std::vector<setr::core::NodeId>> per_level_members;
    std::vector<std::vector<setr::core::NodeId>> per_level_parents;
    std::vector<std::vector<setr::core::Embedding>> per_level_centroids;
};

// The deterministic multi-level clustering loop of the build recipe (ADR-0004
// §2a / TC4, ADR-0006 §7, ADR-0017 §7, ADR-0019, ADR-0020), extracted into a
// shared primitive (ADR-0021 Decision 9) so the initial build and the component
// rebuild cluster the same vertices with the same recipe. Given the leaves of
// one level and their LLM-free centroids, it materializes the hierarchy into
// `tree` and returns the root id plus the per-level node lists.
//
// Clustering is LLM-free: per level, exact-kNN + Leiden + natural
// sub-clustering over the level's centroids; every community of size >= 2
// becomes ONE internal node (ascending community id) whose children are the
// community's member nodes (ascending), whose birth own_embedding is the mean
// of the members' own_embeddings (dimension validated), and whose centroid is
// the mean of the members' centroids. Text is "" — NO summarization happens
// here. Each created node's subtree_depth is set at creation (1 + max child
// depth; wrappers 1 + the leaf's 0), so no whole-tree compute_subtree_depths
// pass is needed after this primitive. Singleton communities create NO parent:
// the member is CARRIED forward to the next level's Leiden. A carried
// singleton LEAF is wrapped (a 1-child internal node carrying the leaf's text
// and embedding, zero fidelity, NO LLM call) only when it becomes a child of a
// branch-parent, so the parent's children stay homogeneous (Layer Invariant,
// ADR-0018 §1). 1 community -> that node is the root. Degenerate guard (no
// progress — the community count did not decrease vs the previous level's node
// count — OR the 16-level cap): a final root over ALL current nodes, wrapping
// leaf children iff the current nodes mix leaves and internals, then stop.
// G1 kNN patching is NOT this primitive's job: the incremental path owns it
// (ADR-0023 structural-gap closure), so this primitive is always unseeded.
//
// The primitive does NOT mutate the arena's root: it builds the hierarchy and
// returns the root id in ClusterHierarchyResult.root; the caller re-roots at
// convergence (tree.set_root(result.root)). The arena needs no root during the
// loop — the loop only reads nodes and appends new ones.
//
// Deterministic: all clustering primitives tie-break toward the lowest id, and
// the arena order is fixed by the input order (members are the arena ids
// 0..L-1; new parents ascend by community id, then carried singletons ascend).
//
// Contracts (fail fast, BEFORE any tree mutation):
//   * resolution > 0 (else std::invalid_argument).
//   * k_neighbors >= 1 (else std::invalid_argument).
//   * members non-empty (else std::logic_error).
//   * every member is a LEAF: an internal input member throws
//     std::invalid_argument.
//   * member_centroids.size() == members.size() (else std::logic_error).
//   * every member centroid non-empty and agreeing in dimension (else
//     std::logic_error).
//   * d_emb > 0 (else std::logic_error).
ClusterHierarchyResult cluster_hierarchy(setr::core::Tree &tree,
                                         std::vector<setr::core::NodeId> members,
                                         std::vector<setr::core::Embedding> member_centroids,
                                         float resolution, std::size_t k_neighbors,
                                         std::size_t d_emb);

}  // namespace setr::maintain
