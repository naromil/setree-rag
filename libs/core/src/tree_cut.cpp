#include "tree_rag/core/tree_cut.hpp"

#include <algorithm>
#include <functional>
#include <stdexcept>

namespace tree_rag::core {
namespace {

// Rough token estimate: ~4 characters per token, floored at 1 so every node costs at
// least one token of assembled context (a collapsed representative is never "free").
std::size_t estimate_tokens(const std::string& text) {
    return std::max<std::size_t>(1, text.size() / 4);
}

// Restore `cut` to the state captured by `marker_nodes`/`marker_tokens` — the commit
// point just before a not-capable frame began expanding its children. Rolling back to a
// frame's marker removes EVERY selection committed since that frame's expansion started,
// which is exactly the "collapse the entire frame" semantics of the budget fix.
void rollback_cut(TreeCut& cut, std::size_t marker_nodes, std::size_t marker_tokens) {
    cut.nodes.resize(marker_nodes);
    cut.token_count = marker_tokens;
}

// Parse-don't-validate (Law 2): check, ONCE at the boundary, that every internal node's
// stored fidelity shares the embedder's ambient dimension. This replaces the old
// per-internal-node embedding (which existed only to discover the dimension) with a
// single cheap walk — no embedding happens on the query path (ADR-0007's 1000ms budget).
// A non-empty fidelity of the wrong dimension is a geometric corruption that would poison
// every capability dot product, so it fails fast with a descriptive error. Leaves carry
// no fidelity by definition and are skipped.
void validate_fidelity_dimension(const Tree& tree, std::size_t d_emb) {
    std::function<void(NodeId)> visit = [&](NodeId id) {
        const Node& n = tree.node(id);
        if (!n.is_leaf && !n.fidelity.empty() && n.fidelity.size() != d_emb) {
            throw std::logic_error(
                "select_tree_cut: stored fidelity dimension != embedder dimension");
        }
        for (NodeId child : tree.children(id)) {
            visit(child);
        }
    };
    visit(tree.root());
}

}  // namespace

TreeCut select_tree_cut(const Tree& tree, const Embedder& embedder, const Embedding& q_unit,
                        const Calibration& cal, std::size_t max_tokens) {
    // Early exit: an empty budget can never yield a usable cut. An empty result is a
    // degenerate, non-antichain cut by definition (there is simply no context).
    if (max_tokens == 0) {
        return {};
    }

    // Early exit: an empty tree has no nodes to cut. Returning an empty cut here (rather
    // than dereferencing a nonexistent root, which would throw std::out_of_range) keeps
    // the empty-tree path a clean guard consistent with the `max_tokens == 0` case above
    // and the documented degenerate cut semantics (ADR-0002 §2).
    if (tree.empty()) {
        return {};
    }

    // Obtain the ambient dimension once, then validate all stored fidelities against it
    // up front. This is the single boundary check for Major #3: no per-node embedding.
    validate_fidelity_dimension(tree, embedder.dim());

    TreeCut cut;

    // Depth-first traversal from `tree.root()`. Threads `depth` (for SelectedNode.depth)
    // and uses per-frame commit markers so a frame overflow collapses the WHOLE frame,
    // not just one sibling's immediate parent.
    //
    // `walk` returns true only to ESCALATE: this subtree could not be represented within
    // budget even by collapsing itself to a single node, so the CALLER — the enclosing
    // not-capable frame whose children-recursion is active — must roll back to ITS own
    // frame marker and collapse the entire frame instead. Escalation recurses up toward
    // the root until some ancestor's representative fits (or the root itself, the
    // documented last resort).
    std::function<bool(NodeId, std::size_t)> walk = [&](NodeId id, std::size_t depth) {
        const Node& node = tree.node(id);
        const std::size_t tokens = estimate_tokens(node.text);

        // Is this node a candidate for selection? A leaf always selects; a capable
        // internal node selects and halts descent. A not-capable internal node never
        // selects — it only recurses into its children, so its own text is never charged
        // unless a frame collapse later represents its subtree by it.
        const bool would_select = node.is_leaf || is_capable(node, q_unit, cal);
        if (would_select) {
            // A leaf or capable internal node: select it if it still fits (strict `>` —
            // an exact fit is allowed), otherwise signal the enclosing frame to collapse.
            if (cut.token_count + tokens <= max_tokens) {
                cut.nodes.push_back(SelectedNode{id, &node, depth});
                cut.token_count += tokens;
                return false;
            }
            return true;
        }

        // Not capable => recurse into every child. THIS node is the frame whose
        // children-recursion is active; snapshot its marker so an overflow anywhere
        // inside this frame collapses the ENTIRE frame (roll back everything committed
        // since this frame's expansion began) and selects THIS node as the frame's
        // single representative (cost = estimate_tokens(node.text), the whole subtree).
        // Because PART 1's size constraint guarantees a parent's summary is no larger
        // than the sum of its children's text, this is always a strict-or-equal saving.
        const std::size_t marker_nodes = cut.nodes.size();
        const std::size_t marker_tokens = cut.token_count;
        for (NodeId child_id : tree.children(id)) {
            if (walk(child_id, depth + 1)) {
                // A descendant overflowed: collapse the WHOLE current frame back to THIS
                // node, rolling back every sibling/subtree selection made under it.
                rollback_cut(cut, marker_nodes, marker_tokens);
                if (cut.token_count + tokens <= max_tokens) {
                    // THIS node fits with the preserved selections OUTSIDE the frame:
                    // commit it and continue to the frame's own later siblings (the
                    // selections already committed outside this frame are preserved).
                    cut.nodes.push_back(SelectedNode{id, &node, depth});
                    cut.token_count += tokens;
                    return false;
                }
                // Even THIS node's own text does not fit alongside the preserved outside
                // selections -> ESCALATE to the enclosing frame (roll back further and
                // collapse the parent instead), recursively up toward the root.
                return true;
            }
        }
        return false;
    };

    // If the traversal reaches the top level and still overflows (a would-select root, or
    // even the root's own representative not fitting), degrade to the root as sole
    // representative — the only node guaranteed to cover every leaf, so the
    // every-leaf-represented antichain invariant (ADR-0002 §2) always holds. This
    // documented last resort may itself exceed `max_tokens` and is the one exception to
    // `token_count ≤ max_tokens` (minimal overage: a single forced node). Note the walk on
    // a non-empty tree always selects at least the root, so a successful walk never yields
    // an empty cut here — the empty-tree case is handled by the early return above.
    if (walk(tree.root(), 0)) {
        cut.nodes.assign(1, SelectedNode{tree.root(), &tree.node(tree.root()), 0});
        cut.token_count = estimate_tokens(tree.node(tree.root()).text);
    }

    return cut;
}

}  // namespace tree_rag::core
