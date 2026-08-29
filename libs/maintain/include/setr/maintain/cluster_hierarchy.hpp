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
// In the endpoint-aware path (ADR-0022) levels[0] is the DISSOLVED LEAF SET
// (not the input members) and reproduced endpoint-subtree nodes are excluded
// from `levels` (they keep their inherited summaries); `reproduced_count` is
// the number of endpoint-subtree internal nodes the loop REPRODUCED as new
// arena nodes. The all-leaf flat path leaves `reproduced_count` at 0.
//
// `per_level_graphs` and `per_level_partitions` record, one entry per level in
// `levels`, the exact kNN graph used at that loop level (after any level-0
// seed substitution) and the final dense partition after natural_subcluster
// (the partition that materialized the level's parents). The final root level
// (a single node) has an empty graph entry and the trivial {0} partition (or
// {} for an empty final level in the endpoint path). These let
// build_hierarchy_state reuse the clustering-time oracle instead of rerunning
// the deterministic Leiden + natural_subcluster (ADR-0023 Decision 4).
// NOTE: in the endpoint-aware path a levels[i] entry (i >= 1) records only the
// FREE parents while the loop clustered reproduced + free + carried members,
// so the partition entry may be larger than its levels entry — consumers
// size-check and fall back to a recompute.
struct ClusterHierarchyResult {
    setr::core::NodeId root = 0;
    std::vector<std::vector<setr::core::NodeId>> levels;
    std::size_t reproduced_count{0};  // endpoint-subtree internal nodes reproduced
                                      // (endpoint-aware path only; 0 for all-leaf)
    std::vector<Graph> per_level_graphs;
    std::vector<std::vector<std::size_t>> per_level_partitions;
};

// The deterministic multi-level clustering loop of the build recipe (ADR-0004
// §2a / TC4, ADR-0006 §7, ADR-0017 §7, ADR-0019, ADR-0020), extracted into a
// shared primitive (ADR-0021 Decision 9) so the initial build and the component
// rebuild cluster the same vertices with the same recipe. Given the members of
// one level (the leaves of a build, the endpoints of a rebuild) and their
// LLM-free centroids, it materializes the hierarchy into `tree` and returns the
// root id plus the per-level node lists.
//
// Clustering is LLM-free: per level, exact-kNN + Leiden + natural
// sub-clustering over the level's centroids; every community of size >= 2
// becomes ONE internal node (ascending community id) whose children are the
// community's member nodes (ascending), whose birth own_embedding is the mean
// of the members' own_embeddings (dimension validated), and whose centroid is
// the mean of the members' centroids. Text is "" — NO summarization happens
// here. Singleton communities create NO parent: the member is CARRIED forward
// to the next level's Leiden. A carried singleton LEAF is wrapped (a 1-child
// internal node carrying the leaf's text and embedding, zero fidelity, NO LLM
// call) only when it becomes a child of a branch-parent, so the parent's
// children stay homogeneous (Layer Invariant, ADR-0018 §1). 1 community -> that
// node is the root. Degenerate guard (no progress — the community count did not
// decrease vs the previous level's node count — OR the 16-level cap): a final
// root over ALL current nodes, wrapping leaf children iff the current nodes mix
// leaves and internals, then stop.
//
// `seed_graphs` (ADR-0023 Decision 4, G1 patch wiring): on the ALL-LEAF path
// only, an optional single level-0 kNN graph that REPLACES the exact-kNN
// computation at loop level 0 (the caller has already patched the old graph
// incrementally). seed_graphs.size() must be 0 or 1 (else std::invalid_argument)
// and, when present, seed_graphs[0].adj.size() must equal the level-0 member
// count (else std::logic_error, fail fast before any tree mutation). The
// endpoint-aware path rejects a non-empty seed_graphs with
// std::invalid_argument (unsupported — incremental_rebuild only ever passes
// all-leaf members).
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
//   * member_centroids.size() == members.size() (else std::logic_error).
//   * every member centroid non-empty and agreeing in dimension (else
//     std::logic_error).
//   * d_emb > 0 (else std::logic_error).
//   * seed_graphs.size() <= 1 (else std::invalid_argument).
//   * seed_graphs[0].adj.size() == members.size() on the all-leaf path (else
//     std::logic_error).
//   * non-empty seed_graphs on the endpoint-aware path (else
//     std::invalid_argument).
ClusterHierarchyResult cluster_hierarchy(setr::core::Tree &tree,
                                         std::vector<setr::core::NodeId> members,
                                         std::vector<setr::core::Embedding> member_centroids,
                                         float resolution, std::size_t k_neighbors,
                                         std::size_t d_emb,
                                         const std::vector<Graph> &seed_graphs = {});

}  // namespace setr::maintain
