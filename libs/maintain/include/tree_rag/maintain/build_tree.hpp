#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "tree_rag/core/embedder.hpp"
#include "tree_rag/core/tree.hpp"
#include "tree_rag/core/tree_node.hpp"
#include "tree_rag/core/tree_store.hpp"
#include "tree_rag/maintain/arity.hpp"
#include "tree_rag/maintain/summarize_subtree.hpp"
#include "tree_rag/maintain/target_llm.hpp"

namespace tree_rag::maintain {

// One input leaf for a build: a single atomic assertion from the knowledge base
// (LG3, ADR-0004 §1). Blank text is rejected by build_tree.
struct LeafInput {
    std::string text;
};

// Build knobs of the deterministic initial-build pipeline (ADR-0004 §2a-§2b;
// ADR-0006 §4 HC2 + §7 exact-kNN amendment). `resolution` is the Leiden
// modularity gamma; `min_comm_size` the post-Leiden merge floor; `k_neighbors`
// the exact-kNN neighborhood size; `arity_cap` the hard branching-factor cap;
// `summarize` the offset-aware summarizer knobs (ADR-0005 §3).
struct BuildOptions {
    float resolution{1.0F};
    std::size_t min_comm_size{4};
    std::size_t k_neighbors{32};
    std::size_t arity_cap{kDefaultArityCap};
    // Maximum number of in-flight LLM summarization calls per level
    // (ADR-0015 §1). 0 = auto = up to 256 in-flight calls; 1 = serial (the
    // determinism oracle — byte-identical to the pre-concurrency path);
    // >= 2 = an explicit in-flight cap. The parallel batch of step (c) below
    // runs only when a level has > 1 community AND this is > 1.
    std::size_t max_concurrency{0};
    SummarizeOptions summarize;
};

// The outcome of a full build: the populated arena plus the id of the single
// root node.
struct BuildResult {
    tree_rag::core::Tree tree;
    tree_rag::core::NodeId root;
};

// Full deterministic initial build (ADR-0004 §2a / TC4, ADR-0006 §7): exact-kNN
// + Leiden + small-community merge + arity-cap enforcement per level, recursive
// clustering of parent summaries until one root remains, offset-aware
// summarization of every internal node. The build persists INSIDE at the end via
// `store.save_tree(tree)` (even when empty); the caller owns the store.
//
// Shape of the pipeline (per level, hard-capped at 16 clustering levels):
//   a. g = knn_graph(embs, k_neighbors); part = leiden_communities(g, resolution);
//      part = merge_small_communities(part, embs, min_comm_size);
//      part = enforce_arity_cap(part, embs, arity_cap, resolution).
//   b. One internal node per community (ascending community id) whose children
//      are the community's member nodes (ascending) and whose birth
//      own_embedding is the mean of the members' own_embeddings (dimension
//      validated), text "".
//   c. Summarize each new node bottom-up (creation order). When a level has
//      > 1 community AND opts.max_concurrency > 1, ALL parents are first
//      pre-created in community order (placeholder text "", birth mean
//      embedding, arena ids assigned in the same order the serial path would
//      assign them), then ONE job per parent runs summarize_draft +
//      commit_summarize(..., SummarizeDpScope::Subtree) on the thread pool —
//      jobs are independent because communities partition the level, so each
//      parent's subtree is disjoint — and the level root is set to the last
//      parent after the batch joins. Otherwise the serial path is unchanged:
//      each node is summarized via summarize_subtree right after creation;
//      because that routine's whole-tree fidelity DP walks from tree.root(),
//      each new node is made the root of the partial arena just before its
//      own summarize, so the DP reaches it (it has no parent yet); the final
//      set_root happens at convergence.
//   d. 1 community -> that node is the root. <= 7 communities -> a NEW root over
//      all the new nodes (single summarize). > 7 -> the new nodes become the
//      next level's current set (with their POST-SUMMARIZE own_embeddings) and
//      the loop continues.
//   e. Degenerate guard: no progress (community count did not decrease vs the
//      previous level's node count) OR the level cap is reached while the
//      community count is still > 7 -> a final root over ALL current nodes
//      (single summarize; an arity violation is accepted and documented as the
//      last resort), then stop.
//
// After the loop: compute_subtree_depths(tree) (the final summarize already ran
// the canonical fidelity DP from the root), then store.save_tree(tree).
//
// Deterministic: all clustering primitives tie-break toward the lowest id, the
// summarize step runs at temperature 0.0, and the arena order is fixed by input
// order (leaves are embedded exactly once, in input order, as arena ids 0..L-1).
//
// Contracts (fail fast, BEFORE any tree mutation or LLM call):
//   * embedder.dim() > 0 (else std::logic_error).
//   * every leaf text must be non-blank (else std::invalid_argument).
//   * opts.resolution > 0, opts.min_comm_size >= 1, opts.k_neighbors >= 1,
//     opts.arity_cap >= 1 (else std::invalid_argument).
//   * embedder.embed(text).size() == embedder.dim() for every embedded text
//     (else std::logic_error).
//   * summarize_subtree's own contracts apply to each summarize call (fail-fast
//     before any LLM round-trip; on any throw nothing is persisted).
//
// 0 leaves -> an empty Tree persisted and returned with root 0; 1 leaf -> a
// single leaf root (no LLM call, fidelity/depth computed, persisted).
BuildResult build_tree(const std::vector<LeafInput>& leaves,
                       const tree_rag::core::Embedder& embedder, const TargetLLM& llm,
                       tree_rag::core::TreeStore& store, const BuildOptions& opts);

}  // namespace tree_rag::maintain
