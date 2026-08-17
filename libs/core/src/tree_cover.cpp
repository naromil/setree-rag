#include "setr/core/tree_cover.hpp"

#include "setr/core/tokens.hpp"

#include <cstddef>
#include <functional>
#include <queue>
#include <stdexcept>
#include <unordered_set>
#include <utility>
#include <vector>

namespace setr::core {
namespace {

// Parse-don't-validate (Law 2): check, ONCE at the boundary, that every internal node's
// stored fidelity shares the embedder's ambient dimension. This replaces the old
// per-internal-node embedding (which existed only to discover the dimension) with a
// single cheap walk — no embedding happens on the query path (ADR-0007's 1000ms budget).
// A non-empty fidelity of the wrong dimension is a geometric corruption that would poison
// every capability dot product, so it fails fast with a descriptive error. Leaves carry
// no fidelity by definition and are skipped.
void validate_fidelity_dimension(const Tree &tree, std::size_t d_emb) {
    std::function<void(NodeId)> visit = [&](NodeId id) {
        const Node &n = tree.node(id);
        if (!n.is_leaf && !n.fidelity.empty() && n.fidelity.size() != d_emb) {
            throw std::logic_error(
                "select_tree_cover: stored fidelity dimension != embedder dimension");
        }
        for (NodeId child : tree.children(id)) {
            visit(child);
        }
    };
    visit(tree.root());
}

}  // namespace

TreeCover select_tree_cover(const Tree &tree, const Embedder &embedder, const Embedding &q_unit,
                            const Calibration &cal, std::size_t max_tokens) {
    // Early exit: an empty budget can never yield a usable cover. An empty result is a
    // degenerate cover by definition (there is simply no context).
    if (max_tokens == 0) {
        return {};
    }

    // Early exit: an empty tree has no nodes to cover. Returning an empty cover here
    // (rather than dereferencing a nonexistent root, which would throw std::out_of_range)
    // keeps the empty-tree path a clean guard consistent with the `max_tokens == 0` case.
    if (tree.empty()) {
        return {};
    }

    // Obtain the ambient dimension once, then validate all stored fidelities against it
    // up front. This is the single boundary check: no per-node embedding.
    validate_fidelity_dimension(tree, embedder.dim());

    const NodeId root_id = tree.root();
    const Node &root_node = tree.node(root_id);
    const std::size_t root_tokens = estimate_tokens(root_node.text);

    // Degenerate last resort: the root alone exceeds the budget. Return the root as the
    // sole representative — the only node guaranteed to cover every leaf. This is the one
    // documented exception to `token_count <= max_tokens` (ADR-0017 §4).
    if (root_tokens > max_tokens) {
        TreeCover cover;
        cover.nodes.push_back(SelectedNode{root_id, &root_node, 0});
        cover.token_count = root_tokens;
        return cover;
    }

    // The selected set is always a connected component from root. `selected` holds every
    // committed node (including carried ones); `carried` holds the internal nodes whose
    // children are all selected — they stay selected (keeping the component) but are
    // hidden from output. `result_tokens` is the running token count of the NON-carried
    // selected set.
    std::unordered_set<NodeId> selected{root_id};
    std::unordered_set<NodeId> carried;
    std::size_t result_tokens = root_tokens;

    // One global best-first heap (ADR-0017 §2). Each entry is a child C_i of parent P.
    // Comparator: score DESCENDING, child_id ASCENDING as tie-break (matches Leiden's
    // "lowest id wins", ADR-0013). Exact float comparison — same inputs always produce
    // the same float, so the ordering is reproducible (ADR-0017 §10).
    struct HeapEntry {
        float score;
        NodeId child_id;
        NodeId parent_id;
        std::size_t depth;
    };
    const auto heap_less = [](const HeapEntry &a, const HeapEntry &b) {
        if (a.score != b.score) {
            return a.score < b.score;  // max-heap by score
        }
        return a.child_id > b.child_id;  // min-heap by child_id (ascending tie-break)
    };
    std::priority_queue<HeapEntry, std::vector<HeapEntry>, decltype(heap_less)> heap(heap_less);

    // Initialization: the root is already selected; push its children (if it is internal).
    if (!root_node.is_leaf) {
        for (NodeId child : tree.children(root_id)) {
            const Node &child_node = tree.node(child);
            const float score = capability_score(root_node, child_node, q_unit, cal);
            heap.push(HeapEntry{score, child, root_id, 1});
        }
    }

    while (!heap.empty()) {
        const HeapEntry top = heap.top();
        heap.pop();
        const NodeId child_id = top.child_id;
        const NodeId parent_id = top.parent_id;
        const std::size_t depth = top.depth;

        // Optional quality floor (ADR-0017 §4): the heap is sorted descending by score,
        // so if the best remaining child scores below τ, all do — stop entirely.
        if (cal.tau.has_value() && top.score < *cal.tau) {
            break;
        }

        const Node &child_node = tree.node(child_id);
        const std::size_t tokens_ci = estimate_tokens(child_node.text);

        // P is newly carried iff P is internal AND all of P's children are now selected
        // (ADR-0017 §6a — leaves are never carried). C_i is being committed, so treat it
        // as selected. Selecting C_i can newly carry at most ONE node — P — because C_i
        // is a child of exactly one node (no cascade).
        const Node &parent_node = tree.node(parent_id);
        bool parent_newly_carried = false;
        if (!parent_node.is_leaf) {
            bool all_children_selected = true;
            for (NodeId sibling : tree.children(parent_id)) {
                if (sibling != child_id && !selected.count(sibling)) {
                    all_children_selected = false;
                    break;
                }
            }
            parent_newly_carried = all_children_selected;
        }

        // Pre-commit carry-aware check (ADR-0017 §4): selecting C_i adds its tokens, but
        // if P is newly carried its tokens are removed from the non-carried total. P's
        // tokens are already in result_tokens (P was selected, not yet carried), so
        // result_tokens >= tokens(P) and the subtraction cannot underflow — a child
        // smaller than its newly-carried parent correctly REDUCES the result.
        const std::size_t new_result =
            parent_newly_carried ? result_tokens - estimate_tokens(parent_node.text) + tokens_ci
                                 : result_tokens + tokens_ci;

        if (new_result <= max_tokens) {
            // Commit C_i.
            selected.insert(child_id);
            result_tokens = new_result;
            if (parent_newly_carried) {
                carried.insert(parent_id);
            }
            // Push C_i's children if C_i is internal.
            if (!child_node.is_leaf) {
                for (NodeId grandchild : tree.children(child_id)) {
                    const Node &gc_node = tree.node(grandchild);
                    const float gscore = capability_score(child_node, gc_node, q_unit, cal);
                    heap.push(HeapEntry{gscore, grandchild, child_id, depth + 1});
                }
            }
        }
        // Else: discard C_i — no mutation, no rollback needed.
    }

    // Build the TreeCover: DFS from root in tree order, skipping carried nodes, collecting
    // the non-carried selected nodes. `token_count` is the sum of the non-carried tokens
    // (ADR-0017 §5c) — carried nodes never appear in the struct.
    TreeCover cover;
    std::function<void(NodeId, std::size_t)> collect = [&](NodeId id, std::size_t depth) {
        const Node &n = tree.node(id);
        if (selected.count(id) && !carried.count(id)) {
            cover.nodes.push_back(SelectedNode{id, &n, depth});
            cover.token_count += estimate_tokens(n.text);
        }
        for (NodeId child : tree.children(id)) {
            collect(child, depth + 1);
        }
    };
    collect(root_id, 0);

    return cover;
}

}  // namespace setr::core
