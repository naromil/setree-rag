#pragma once

#include <string_view>
#include <vector>

#include "setr/core/embedder.hpp"
#include "setr/core/tree.hpp"
#include "setr/core/tree_node.hpp"
#include "setr/core/tree_store.hpp"

namespace setr::maintain {

// The outcome of a single deterministic leaf insertion (intake-α, ADR-0007 §9;
// ADR-0004 §3a). `affected_path` lists, first-to-last, the ancestors whose
// fidelity/loss were recomputed: [accepting_parent, ..., root].
struct InsertResult {
    setr::core::NodeId new_node = 0;                // id of the newly created leaf
    std::vector<setr::core::NodeId> affected_path;  // [leaf_parent, ..., root]
};

// Insertion knobs of the deterministic leaf-insertion path (intake-α, ADR-0007 §9).
// `descent` (experimental, default false): greedy centroid descent placement for
// the ANN scale-up benchmark — each step follows the child whose centroid
// (own_embedding + fidelity, ADR-0003 §3) is most similar to the new leaf's
// embedding (tie → lowest child id) until the accepting parent is a leaf-parent.
// Default false = the global max-cos leaf scan (ADR-0023 Decision 2). Descent
// placement is NOT yet an ADR-supported combination with the ADR-0023 persisted
// HIT oracle (oracle-driven maintenance assumes the global rule).
struct InsertOptions {
    bool descent{false};
};

// Deterministic leaf insertion — the synchronous, no-LLM part of maintenance. It
// embeds the assertion once, places the leaf globally as a sibling of the most
// similar leaf: scan every leaf for max cosine(new_emb, leaf.own_embedding)
// (tie → lowest leaf NodeId), find P = parent(best_leaf), and attach the new leaf
// under P. This is NOT level-by-level descent — it is a whole-tree leaf scan
// (O(N_leaves·d_emb), negligible offline; ANN is the scale-up contract).
// InsertOptions::descent (experimental, default false) switches placement to
// greedy centroid descent for that scale-up benchmark; it is NOT yet an
// ADR-supported combination with the ADR-0023 persisted HIT oracle
// (oracle-driven maintenance assumes the global rule). The
// operation DP-propagates fidelity/loss to the root (PD1, via the canonical
// Subtree-scope `core::compute_subtree_fidelity_loss` along the affected path
// [accepting_parent..root]), and persists the mutated tree through `store`
// (R2-a). subtree_depth is NOT recomputed: inserts add leaves only (depth 0 by
// default), so existing nodes' depths are unchanged (ADR-0023 structural-gap
// closure — depths are set at creation everywhere). It does NOT restructure or
// re-summarize:
// structure is owned by the maintenance pass, whose incremental rebuild (ADR-0023)
// reclusters dirty Clustering Levels against the persisted HierarchyState oracle —
// this insert dirties the leaf level and, via always-upward propagation, every
// ancestor to the root. Never creates internal nodes; Layer Invariant is trivially
// preserved (leaf attached to a leaf-parent); maintenance remains the sole
// structure authority (Leiden re-clustering). Purely arithmetic + one embedder
// call + one save: NO TargetLLM and NO conflict resolution — refuting-fact
// reconciliation happens at maintenance time in the RC4 state-machine, never here
// (ADR-0004 §1b amendment, ADR-0007 §9). Supersedes ADR-0018 §2 descent.
// See insert_leaf.cpp for the propagation rationale.
//
// Contracts (fail fast, before mutating the tree):
//   * `assertion_text` must be blank-free (else std::invalid_argument).
//   * `embedder.dim() > 0` and `embedder.embed(assertion_text).size() == dim()`
//     (else std::logic_error).
//   * A non-empty tree must be DP/maintenance-consistent: every leaf must have a
//     set, ambient-dimension `own_embedding` and a computed ambient-dimension
//     `fidelity` (else std::logic_error); every internal on the ancestor chain
//     [accepting_parent..root] must have a valid `own_embedding` and `fidelity`
//     dimension; the root must be an internal frame (a leaf root is a malformed
//     maintenance tree); the accepting parent must be a leaf-parent (Layer
//     Invariant — all children leaves); cyclic child pointers and missing parents
//     throw std::logic_error.
//
// For an empty tree (E2/Bbb) this creates the internal root whose birth embedding
// equals the first leaf's embedding (an honest zero fidelity at birth) and whose
// text equals the first assertion's text, then attaches the leaf below it;
// `affected_path` is {root}.
InsertResult insert_leaf(setr::core::Tree &tree, const setr::core::Embedder &embedder,
                         setr::core::TreeStore &store, std::string_view assertion_text,
                         InsertOptions options = InsertOptions{});

}  // namespace setr::maintain
