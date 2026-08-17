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
// Currently empty: the hard arity cap was removed (ADR-0017 §7) — insert never
// creates internal nodes, so there is nothing to tune.
struct InsertOptions {};

// Deterministic leaf insertion — the synchronous, no-LLM part of maintenance. It
// embeds the assertion once, places the leaf by a top-down greedy descent (P2/D1/S1:
// descend into the internal child that strictly least increases the attachment
// fidelity; if no internal child exists, attaches to the current frame — insert
// never creates internal nodes, only build does), attaches it to the accepting
// frame, DP-propagates fidelity/loss to the root (PD1, via the canonical whole-tree
// `core::compute_fidelity_loss`), and persists the mutated tree through `store`
// (R2-a). Purely arithmetic + one embedder call + one save: NO TargetLLM and NO
// conflict resolution — refuting-fact reconciliation happens at maintenance time in
// the RC4 state-machine, never here (ADR-0004 §1b amendment, ADR-0007 §9). See
// insert_leaf.cpp for the propagation rationale.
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
InsertResult insert_leaf(setr::core::Tree &tree, const setr::core::Embedder &embedder,
                         setr::core::TreeStore &store, std::string_view assertion_text,
                         InsertOptions options = InsertOptions{});

}  // namespace setr::maintain
