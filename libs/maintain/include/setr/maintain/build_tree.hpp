#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "setr/core/embedder.hpp"
#include "setr/core/tree.hpp"
#include "setr/core/tree_node.hpp"
#include "setr/core/tree_store.hpp"
#include "setr/maintain/summarize_subtree.hpp"
#include "setr/maintain/target_llm.hpp"

namespace setr::maintain {

// One input leaf for a build: a single atomic assertion from the knowledge base
// (LG3, ADR-0004 §1). Blank text is rejected by build_tree.
struct LeafInput {
    std::string text;
};

// Build knobs of the deterministic initial-build pipeline (ADR-0004 §2a-§2b;
// ADR-0006 §4 HC2 + §7 exact-kNN amendment). `resolution` is the Leiden
// modularity gamma; `k_neighbors` the exact-kNN neighborhood size; `summarize`
// the offset-aware summarizer knobs (ADR-0005 §3). The hard arity cap was
// removed (ADR-0017 §7): hierarchy emerges from Leiden community detection, not
// a forced branching-factor bound.
struct BuildOptions {
    float resolution{1.0F};
    std::size_t k_neighbors{32};
    // Maximum number of in-flight LLM summarization calls per level of the
    // deferred pass (ADR-0015 §1). 0 = auto = up to 256 in-flight calls;
    // 1 = serial (the determinism oracle — byte-identical to the
    // pre-concurrency path); >= 2 = an explicit in-flight cap. The parallel
    // batch of the deferred pass runs only when a level has > 1 node AND this
    // is != 1 (so 0/auto batches, matching the documented contract).
    std::size_t max_concurrency{0};
    SummarizeOptions summarize;
};

// The outcome of a full build: the populated arena plus the id of the single
// root node.
struct BuildResult {
    setr::core::Tree tree;
    setr::core::NodeId root = 0;
};

// Full deterministic initial build (ADR-0004 §2a / TC4, ADR-0006 §7): exact-kNN
// + Leiden + natural sub-clustering per level over LLM-free leaf centroids,
// recursive clustering until one root remains, then a single deferred global
// level-by-level summarization pass over the finished hierarchy. The build
// persists INSIDE at the end via `store.save_tree(tree)` (even when empty); the
// caller owns the store.
//
// Clustering is LLM-free: each node's centroid is the (size-unweighted) mean of
// its children's centroids, computed bottom-up (leaves: centroid = own_embedding,
// since fidelity is 0); it equals the mean of the leaf own_embeddings in its
// subtree only when the children have equal sizes (ADR-0003). The centroid is
// derived (emb + fid), never stored on the node, so each level's Leiden no
// longer depends on the previous level's summarization.
//
// Shape of the pipeline (per level, hard-capped at 16 clustering levels):
//   a. g = knn_graph(centroids, k_neighbors); part = leiden_communities(g,
//      resolution); part = natural_subcluster(part, centroids, resolution).
//   b. Every community of size >= 2 (pairs and trios included) becomes ONE
//      internal node (ascending community id) whose children are the
//      community's member nodes (ascending), whose birth own_embedding is the
//      mean of the members' own_embeddings (dimension validated), and whose
//      centroid is the mean of the members' centroids. Text is "" — NO
//      summarization happens here.
//   c. Singleton communities (size 1) create NO parent: the member is CARRIED
//      forward to the next level's Leiden (in practice a carried singleton leaf
//      does not rejoin a community — Leiden merge gains for an isolated vertex
//      tend to be <= 0 — but this is not a proven guarantee). A carried
//      singleton LEAF is wrapped (a 1-child internal node carrying the leaf's
//      text and embedding, zero fidelity, NO LLM call) only when it becomes a
//      child of a branch-parent, so the parent's children stay homogeneous
//      (Layer Invariant, ADR-0018 §1).
//   d. 1 community -> that node is the root. > 1 -> the new parents (ascending
//      community id) followed by the carried singletons (ascending vertex
//      order) become the next level's current set (with their centroids) and
//      the loop continues.
//   e. Degenerate guard: no progress (community count did not decrease vs the
//      previous level's node count) OR the level cap is reached -> a final root
//      over ALL current nodes (no summarize), wrapping leaf children iff the
//      current nodes mix leaves and internals, then stop.
//
// Leaves therefore end up at NATURAL (varying) depths: a leaf that clusters
// early sits deeper than a carried singleton that only joins at the degenerate
// root.
//
// Deferred summarization pass (after the loop, bottom-up depth 1 .. root): each
// level's nodes are summarized via summarize_draft + commit_summarize(...,
// SummarizeDpScope::Subtree). A level's nodes are disjoint subtrees, so when a
// level has > 1 node AND opts.max_concurrency != 1 they run as ONE batch on the
// thread pool (0/auto batches too); otherwise a serial loop. The final root (a
// single-element level) is always serial, and its Subtree-scope commit IS the
// canonical whole-tree fidelity DP — so no separate compute_fidelity_loss is
// needed after the pass. Wrappers are never in `levels`, so no summarization
// ever runs on them.
//
// After the pass: an explicit compute_fidelity_loss keeps the recording
// self-contained (the root's Subtree-scope commit IS the canonical DP; the extra
// pass is idempotent), then HierarchyState persist:
//   * 0 leaves -> empty HierarchyState, no per_level_graphs.
//   * 1 leaf -> one PerLevel with {0}, knn size 1 height 0.
//   * N>1 -> the full clustering-time oracle recorded by cluster_hierarchy
//     (ADR-0023 D4 / structural-gap closure: per-level member lists, kNN graphs,
//     final dense partitions, Leiden partitions, parent lists, clustering
//     centroids — the oracle exactly matches the clustering input, pure
//     centroids) ->
//     build_hierarchy_state(tree, result, k_neighbors, resolution) ->
//     dynamic_cast<SqliteTreeStore*>(&store) ? save_tree_with_hierarchy (single
//     BEGIN IMMEDIATE txn for nodes/edges/root + hierarchy_state) : save_tree
//     (leaves hierarchy stale by design per sqlite_tree_store.hpp) (ADR-0023 D3).
//     subtree_depth is set at parent creation (create_parent/create_wrapper), so
//     no whole-tree depth pass runs after the build.
//
// Deterministic: all clustering primitives tie-break toward the lowest id, the
// summarize step runs at temperature 0.0, and the arena order is fixed by input
// order (leaves are embedded exactly once, in input order, as arena ids 0..L-1).
// Carried singletons are appended after the new parents, both ascending.
//
// Contracts (fail fast, BEFORE any tree mutation or LLM call):
//   * embedder.dim() > 0 (else std::logic_error).
//   * every leaf text must be non-blank (else std::invalid_argument).
//   * opts.resolution > 0, opts.k_neighbors >= 1 (else std::invalid_argument).
//   * embedder.embed(text).size() == embedder.dim() for every embedded text
//     (else std::logic_error).
//   * summarize_draft's own contracts apply to each summarize call (fail-fast
//     before any LLM round-trip; on any throw nothing is persisted).
//
// 0 leaves -> an empty Tree persisted and returned with root 0; 1 leaf -> a
// single leaf root (no LLM call, fidelity/depth computed, persisted).
BuildResult build_tree(const std::vector<LeafInput> &leaves, const setr::core::Embedder &embedder,
                       const TargetLLM &llm, setr::core::TreeStore &store,
                       const BuildOptions &opts);

}  // namespace setr::maintain
