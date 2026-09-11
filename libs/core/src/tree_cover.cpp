#include "setr/core/tree_cover.hpp"

#include "setr/core/tokens.hpp"

#include <cstddef>
#include <queue>
#include <stdexcept>
#include <unordered_set>
#include <utility>
#include <vector>

namespace setr::core {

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
            heap.push(HeapEntry{score, child, root_id});
        }
    }

    while (!heap.empty()) {
        const HeapEntry top = heap.top();
        heap.pop();
        const NodeId child_id = top.child_id;
        const NodeId parent_id = top.parent_id;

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
                    heap.push(HeapEntry{gscore, grandchild, child_id});
                }
            }
        }
        // Else: discard C_i — no mutation, no rollback needed.
    }

    // Build the TreeCover: explicit-stack DFS from root in tree order, skipping carried
    // nodes, collecting the non-carried selected nodes. This single walk also validates
    // fidelity dimensions (PERF 1: merged into collect, no separate full-tree walk, no
    // std::function recursion, no per-node allocation via children() by value).
    // Only SELECTED children are pushed, so the walk costs O(|cover| +
    // children-of-selected) instead of O(tree.size()): `selected` is a connected
    // component from the root (seeded with the root, extended only at a selected
    // parent), so no selected node hangs below an unselected one and pruning at an
    // unselected node prunes only unselected subtrees. The visit order (pre-order DFS,
    // children in stored order) and each emitted node's depth are therefore exactly
    // those of a full-arena walk.
    // CONSEQUENCE for validation: the dimension check below runs for the nodes this
    // walk visits — the root and every SELECTED node — NOT the whole reachable arena.
    // An unselected subtree's stored fidelity is left unchecked by design: it cannot
    // reach the cover, and every node that is actually scored is validated by
    // capability_score, which enforces this same dimension condition before it reads
    // the vector. The check is a defensive guard on a corrupt contract (a node with a
    // foreign-dim fidelity vector), not a whole-tree audit.
    // `token_count` is the sum of the non-carried tokens (ADR-0017 §5c) — carried nodes
    // never appear in the struct.
    TreeCover cover;
    cover.nodes.reserve(selected.size());
    const std::size_t d_emb = embedder.dim();
    std::vector<std::pair<NodeId, std::size_t>> stack;
    stack.reserve(selected.size());
    stack.emplace_back(root_id, 0);
    while (!stack.empty()) {
        const auto [id, depth] = stack.back();
        stack.pop_back();
        const Node &n = tree.node(id);
        if (!n.is_leaf && !n.fidelity.empty() && n.fidelity.size() != d_emb) {
            throw std::logic_error(
                "select_tree_cover: stored fidelity dimension != embedder dimension");
        }
        if (!carried.count(id)) {
            cover.nodes.push_back(SelectedNode{id, &n, depth});
            cover.token_count += estimate_tokens(n.text);
        }
        const std::vector<NodeId> &children = tree.children(id);
        for (auto it = children.rbegin(); it != children.rend(); ++it) {
            if (selected.count(*it) != 0) {
                stack.emplace_back(*it, depth + 1);
            }
        }
    }

    return cover;
}

}  // namespace setr::core
