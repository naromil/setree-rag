#pragma once

#include <string_view>
#include <vector>

#include "tree_rag/core/embedder.hpp"
#include "tree_rag/core/tree.hpp"
#include "tree_rag/core/tree_node.hpp"
#include "tree_rag/core/tree_store.hpp"
#include "tree_rag/maintain/arity.hpp"

namespace tree_rag::maintain {

// The outcome of a single deterministic leaf insertion (intake-α, ADR-0007 §9;
// ADR-0004 §3a). `affected_path` lists, first-to-last, the ancestors whose
// fidelity/loss were recomputed: [accepting_parent, ..., root]; when the insertion
// splits a full accepting frame the new internal node N (the leaf's parent) heads
// the path: [N, accepting_parent, ..., root].
struct InsertResult {
    tree_rag::core::NodeId new_node;                   // id of the newly created leaf
    std::vector<tree_rag::core::NodeId> affected_path; // [leaf_parent, ..., root]
};

// Insertion knobs of the deterministic leaf-insertion path (intake-α, ADR-0007 §9).
// `arity_cap` is the hard branching-factor cap (ADR-0004 §2b): the descent never
// attaches a new leaf to a frame that already holds `arity_cap` children — an
// over-full frame is repaired BY the insertion itself (its m = min(2, arity_cap − 1)
// nearest children are folded under a new internal node together with the new
// leaf, so the fold node holds m + 1 ≤ arity_cap children for every legal cap),
// so every tree mutation enforces the cap.
struct InsertOptions {
    std::size_t arity_cap{kDefaultArityCap};
};

// Deterministic leaf insertion — the synchronous, no-LLM part of maintenance. It
// embeds the assertion once, places the leaf by a top-down greedy descent (P2/D1/S1:
// descend into the internal child that strictly least increases the attachment
// fidelity — CAPACITY-AWARE: a frame already holding `options.arity_cap` children
// is FULL and never accepts; the descent is forced into its best internal child,
// and an all-leaf-children full frame is SPLIT), attaches it to the accepting
// frame (or, on a split, folds it with the frame's min(2, arity_cap − 1) nearest
// children under a NEW internal node), DP-propagates fidelity/loss to the root
// (PD1, via the canonical whole-tree `core::compute_fidelity_loss`), and persists
// the mutated tree through `store` (R2-a). Purely arithmetic + one embedder call
// + one save: NO TargetLLM and NO conflict resolution — refuting-fact
// reconciliation happens at maintenance time in the RC4 state-machine, never here
// (ADR-0004 §1b amendment, ADR-0007 §9). See insert_leaf.cpp for the propagation
// rationale.
//
// Contracts (fail fast, before mutating the tree):
//   * `assertion_text` must be blank-free (else std::invalid_argument).
//   * `embedder.dim() > 0` and `embedder.embed(assertion_text).size() == dim()`
//     (else std::logic_error).
//   * `options.arity_cap >= 2` (else std::invalid_argument): a cap of 1 makes
//     the split undefined — a full frame would hold a single child, and the
//     split folds min(2, arity_cap − 1) children under the new internal node.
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
                         std::string_view assertion_text,
                         InsertOptions options = InsertOptions{});

}  // namespace tree_rag::maintain
