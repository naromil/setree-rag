#pragma once

#include <string_view>
#include <vector>

#include "tree_rag/core/embedder.hpp"
#include "tree_rag/core/tree.hpp"
#include "tree_rag/core/tree_node.hpp"
#include "tree_rag/core/tree_store.hpp"

namespace tree_rag::maintain {

// The outcome of a single deterministic leaf insertion (intake-α, ADR-0007 §9;
// ADR-0004 §3a). `affected_path` lists, first-to-last, the ancestors whose
// fidelity/loss were recomputed: [accepting_parent, ..., root].
struct InsertResult {
    tree_rag::core::NodeId new_node;                   // id of the newly created leaf
    std::vector<tree_rag::core::NodeId> affected_path; // [accepting_parent, ..., root]
};

// Deterministic leaf insertion — the synchronous, no-LLM part of maintenance. It
// embeds the assertion once, places the leaf by a top-down greedy descent (P2/D1/S1:
// descend into the internal child that strictly least increases the attachment
// fidelity), attaches it to the accepting frame, DP-propagates fidelity/loss to the
// root (PD1, via the canonical whole-tree `core::compute_fidelity_loss`), and persists
// the mutated tree through `store` (R2-a). Purely arithmetic + one embedder call + one
// save: NO TargetLLM and NO conflict resolution — refuting-fact reconciliation happens
// at maintenance time in the RC4 state-machine, never here (ADR-0004 §1b amendment,
// ADR-0007 §9). See insert_leaf.cpp for the propagation rationale.
//
// Contracts (fail fast, before mutating the tree):
//   * `assertion_text` must be blank-free (else std::invalid_argument).
//   * `embedder.dim() > 0` and `embedder.embed(assertion_text).size() == dim()`
//     (else std::logic_error).
//   * A non-empty tree must be DP/maintenance-consistent: every node the descent
//     touches needs a set, ambient-dimension `own_embedding` (else std::logic_error),
//     and the root must be an internal frame (a leaf root is a malformed maintenance
//     tree). Cyclic child pointers that would re-enter the descent path throw
//     std::logic_error.
//
// For an empty tree (E2/Bbb) this creates the internal root whose birth embedding
// equals the first leaf's embedding (an honest zero fidelity at birth), then attaches
// the leaf below it; `affected_path` is {root}.
InsertResult insert_leaf(tree_rag::core::Tree& tree,
                         const tree_rag::core::Embedder& embedder,
                         tree_rag::core::TreeStore& store,
                         std::string_view assertion_text);

}  // namespace tree_rag::maintain
