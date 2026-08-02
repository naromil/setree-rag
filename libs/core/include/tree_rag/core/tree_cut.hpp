#pragma once

#include <cstddef>
#include <vector>

#include "tree_rag/core/capability.hpp"
#include "tree_rag/core/embedder.hpp"
#include "tree_rag/core/tree.hpp"

namespace tree_rag::core {

// One node in a tree cut: its id, a pointer to its text/fields, and its depth.
// `node` points into the (const) Tree arena, so it stays valid for the cut's lifetime.
struct SelectedNode {
    NodeId id;
    const Node* node;
    std::size_t depth;
};

// The retrieval result — an antichain where every root-to-leaf path yields exactly
// one selected node (ADR-0002 §2). Leaves are always selected; a capable internal
// node is selected and halts descent; a non-capable node's children are all visited.
// `token_count` is the approximate assembled token count (sum of text lengths / 4)
// of the selected (cut) nodes only.
struct TreeCut {
    std::vector<SelectedNode> nodes;
    std::size_t token_count{0};
};

// Greedy depth-first traversal from the root. The capability decision uses each node's
// stored fidelity/loss via `is_capable` — the embedder is consulted ONLY once (via its
// ambient `dim()`) to validate fidelity dimensions at the boundary, never per node
// (honoring ADR-0002 §6's embedder-only online invariant and ADR-0007's 1000ms budget).
// `max_tokens` (the Context Budget, ADR-0007) bounds the assembled context.
//
// Leaves always select; a capable internal node selects and halts descent on that
// branch; a not-capable node's children are all visited. `token_count` is the sum of
// the SELECTED nodes only (a not-capable internal node's own text is never charged).
//
// ## Budget collapse — frame-level escalation (go back to the parent)
//
// When the accumulated committed tokens within a not-capable node P's children-
// expansion would push `token_count` past `max_tokens`, the WHOLE P frame collapses:
// every selection committed since P's expansion began is rolled back and P itself is
// selected as that frame's single representative (cost = estimate_tokens(P.text)),
// halting descent below P. The collapse target is the FRAME whose children-recursion is
// active, NOT a per-leaf immediate parent: an overflow surfaces to whichever ancestor
// frame can actually hold within the budget. Explicitly:
//
//   * if P fits with the preserved selections OUTSIDE P's frame, select P and CONTINUE
//     to P's later siblings (outside-P selections are preserved; traversal does not stop);
//   * if P itself does NOT fit alongside those outside selections, ESCALATE to P's parent
//     frame (roll back further and collapse the parent), recursively up toward the root;
//   * at the root, if nothing fits, the documented degenerate fallback (below) is used.
//
// This keeps the result a valid every-leaf-represented antichain (ADR-0002 §2) with
// `token_count ≤ max_tokens` at every level except the single-root degenerate.
//
// ## Size-constraint guarantee (PART 1, enforced at summarization time)
//
// The collapse is always a strict-or-equal saving because of the maintenance-time size
// constraint: a parent summary's token size never exceeds the sum of its children's
// token sizes,
//
//     estimate_tokens(summary(P)) ≤ Σ_i estimate_tokens(child_i.text)
//
// This makes the hierarchy budget-monotone: ascending to an ancestor never increases
// context cost, so collapse is always a saving with a clean floor at the root. The
// summarizer lives in `libs/maintain` (future work); this invariant is recorded here for
// enforcement there and relied upon at query time.
//
// ## Degenerate last resort
//
// If even the root's own text exceeds `max_tokens` (an extremely small budget, or a
// single-node tree whose root text is too large), the traversal degrades to the root as
// a single representative — the only node guaranteed to cover every leaf, keeping the
// antichain invariant sound. This may push `token_count` past `max_tokens` and is the
// one documented exception to `token_count ≤ max_tokens`.
//
// `max_tokens == 0` returns an empty (degenerate, non-antichain) cut, as does an EMPTY
// tree (no root to cut) — both are clean early returns that yield `nodes` empty and
// `token_count == 0`.
TreeCut select_tree_cut(const Tree& tree, const Embedder& embedder, const Embedding& q_unit,
                        const Calibration& cal, std::size_t max_tokens);

}  // namespace tree_rag::core
