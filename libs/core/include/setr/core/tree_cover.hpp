#pragma once

#include <cstddef>
#include <vector>

#include "setr/core/capability.hpp"
#include "setr/core/embedder.hpp"
#include "setr/core/tree.hpp"

namespace setr::core {

// One node in a tree cover: its id, a pointer to its text/fields, and its depth.
// `node` points into the (const) Tree arena, so it stays valid for the cover's lifetime.
struct SelectedNode {
    NodeId id;
    const Node *node;
    std::size_t depth;
};

// The retrieval result — a tree cover (ADR-0017 §1): a set of selected nodes whose
// subtrees cover every leaf at least once. It is NOT an antichain — an ancestor and
// its descendant can coexist (layered detail is the point). Carried nodes (internal
// nodes whose children are all selected) are hidden from output, so `nodes` holds
// ONLY the non-carried selected nodes in tree order (ADR-0017 §5c). `token_count` is
// the approximate assembled token count (sum of text lengths / 4) of the non-carried
// nodes only.
struct TreeCover {
    std::vector<SelectedNode> nodes;
    std::size_t token_count{0};
};

// Greedy best-first retrieval from a single global heap (ADR-0017 §2). The root is
// selected first; each step pops the child with the highest per-child capability
// score, selects it, pushes its children (if internal), and runs carry-compaction.
// The capability decision uses each node's stored fidelity/loss/embedding via
// `capability_score` — the embedder is consulted ONLY once (via its ambient `dim()`)
// to validate fidelity dimensions at the boundary, never per node (honoring ADR-0002
// §6's embedder-only online invariant and ADR-0007's 1000ms budget).
// `max_tokens` (the Context Budget, ADR-0007) bounds the assembled context.
//
// ## Quality floor (optional)
//
// `cal.tau` is an OPTIONAL per-child capability threshold (ADR-0017 §4). When absent
// (the default), popping stops only when the budget is exhausted. When present, the
// heap is sorted descending by score, so if the best remaining child scores below τ
// then all do — popping stops entirely.
//
// ## Carry model
//
// The selected set is always a connected component from root. A node P is carried iff
// P is internal AND all of P's children are selected (ADR-0017 §6a — leaves are never
// carried). Carried nodes stay SELECTED (keeping the connected component) but are
// HIDDEN from output. Selecting a child C_i can newly carry at most ONE node — its
// immediate parent P — because C_i is a child of exactly one node (no cascade). The
// pre-commit budget check uses a carry-aware delta:
//
//     delta = tokens(C_i) − (P newly carried ? tokens(P) : 0)
//
// and commits C_i iff `result_tokens + delta <= max_tokens`; otherwise C_i is
// discarded with no mutation to undo (ADR-0017 §4).
//
// ## Coverage invariant
//
// The deepest selected ancestor of any leaf is either the leaf itself (in result) or
// an internal node with ≥ 1 unselected child (not carried → in result). Every leaf is
// covered at least once.
//
// ## Degenerate last resort
//
// If even the root's own text exceeds `max_tokens` (an extremely small budget, or a
// single-node tree whose root text is too large), the traversal degrades to the root
// as a single representative — the only node guaranteed to cover every leaf. This may
// push `token_count` past `max_tokens` and is the one documented exception to
// `token_count <= max_tokens`.
//
// `max_tokens == 0` returns an empty cover, as does an EMPTY tree (no root to cover) —
// both are clean early returns that yield `nodes` empty and `token_count == 0`.
TreeCover select_tree_cover(const Tree &tree, const Embedder &embedder, const Embedding &q_unit,
                            const Calibration &cal, std::size_t max_tokens);

}  // namespace setr::core
