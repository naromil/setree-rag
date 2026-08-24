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
// Currently empty: the hard arity cap was removed (ADR-0017 §7) and the Descent
// Rule (ADR-0018 §2, amended) needs no threshold — the descent is a pure greedy
// argmax with no stop rule, so there is nothing to tune.
struct InsertOptions {};

// Deterministic leaf insertion — the synchronous, no-LLM part of maintenance. It
// embeds the assertion once, places the leaf by the cosine Descent Rule (ADR-0018
// §2, amended: from the root, at each branch-parent descend into the internal
// child whose leaf-centroid emb(C_i)+fid(C_i) is most cosine-similar to the new
// fact, tie → lowest child_id, repeating until a leaf-parent is reached; insert
// NEVER creates internal nodes — branch creation is maintenance's sole authority,
// Leiden re-clustering), attaches it to the accepting leaf-parent, DP-propagates
// fidelity/loss to the root (PD1, via the canonical Subtree-scope
// `core::compute_subtree_fidelity_loss` along the affected path), and persists the
// mutated tree through `store` (R2-a). The operation does NOT refresh the
// calibration baselines: the baseline stays at the last clean-state reference
// (a build or a component rebuild). Inserting raises the gate numerators
// against that fixed baseline — uniform degradation eventually breaches the
// gate everywhere, and the existing component-rebuild mechanism rebuilds the
// whole tree and re-derives the baseline (ADR-0006 §1/§2a policy).
// Purely arithmetic + one embedder call + one save: NO TargetLLM and NO conflict
// resolution — refuting-fact reconciliation happens at maintenance time in the
// RC4 state-machine, never here (ADR-0004 §1b amendment, ADR-0007 §9). See
// insert_leaf.cpp for the propagation rationale.
//
// Contracts (fail fast, before mutating the tree):
//   * `assertion_text` must be blank-free (else std::invalid_argument).
//   * `embedder.dim() > 0` and `embedder.embed(assertion_text).size() == dim()`
//     (else std::logic_error).
//   * A non-empty tree must be DP/maintenance-consistent: every node the descent
//     touches needs a set, ambient-dimension `own_embedding` and a computed
//     ambient-dimension `fidelity` (else std::logic_error), and the root must be
//     an internal frame (a leaf root is a malformed maintenance tree). Cyclic
//     child pointers that would re-enter the descent path throw std::logic_error.
//
// For an empty tree (E2/Bbb) this creates the internal root whose birth embedding
// equals the first leaf's embedding (an honest zero fidelity at birth) and whose
// text equals the first assertion's text, then attaches the leaf below it;
// `affected_path` is {root}.
InsertResult insert_leaf(setr::core::Tree &tree, const setr::core::Embedder &embedder,
                         setr::core::TreeStore &store, std::string_view assertion_text,
                         InsertOptions options = InsertOptions{});

}  // namespace setr::maintain
