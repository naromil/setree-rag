#include "setr/maintain/insert_leaf.hpp"

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "setr/core/embedding.hpp"
#include "setr/core/fidelity.hpp"

#include "detail/text_util.hpp"

#include <unordered_set>
namespace setr::maintain {

using namespace setr::maintain::detail;

namespace {

[[noreturn]] void malformed(const std::string &message) {
    throw std::logic_error(message);
}

void require_own_embedding(const setr::core::Node &node, std::size_t d_emb, const char *role) {
    if (node.own_embedding.values.empty()) {
        malformed(std::string("insert_leaf: ") + role + " id=" + std::to_string(node.id) +
                  " has an unset (empty) own_embedding; cannot place against it");
    }
    if (node.own_embedding.values.size() != d_emb) {
        malformed(std::string("insert_leaf: ") + role + " id=" + std::to_string(node.id) +
                  " own_embedding dimension " + std::to_string(node.own_embedding.values.size()) +
                  " != d_emb=" + std::to_string(d_emb));
    }
}

// Shared per-node validation for every internal node on the placement path
// [accepting_parent..root] — both placement rules check the same contract on
// their ancestor chain: a d_emb-dimension own_embedding and a computed
// d_emb-dimension fidelity (the ADR-0003 DP must have run).
void require_ancestor_ready(const setr::core::Node &node, std::size_t d_emb) {
    require_own_embedding(node, d_emb, "ancestor node");
    if (node.fidelity.size() != d_emb) {
        malformed(std::string("insert_leaf: ancestor node id=") + std::to_string(node.id) +
                  " has no computed fidelity of dimension d_emb=" + std::to_string(d_emb) +
                  " (got " + std::to_string(node.fidelity.size()) + ")");
    }
}

// Layer Invariant (ADR-0004 §1): the accepting parent must be a leaf-parent —
// every child is a leaf. An internal child under an accepting parent is a
// corrupt tree.
void require_leaf_parent_children(const setr::core::Tree &tree, setr::core::NodeId parent_id) {
    for (const setr::core::NodeId cid : tree.node(parent_id).child_ids) {
        if (!tree.node(cid).is_leaf) {
            malformed(std::string("insert_leaf: Layer Invariant violation — accepting parent id=") +
                      std::to_string(parent_id) + " has an internal child id=" +
                      std::to_string(cid) + "; expected a leaf-parent (all children leaves)");
        }
    }
}

}  // namespace

InsertResult insert_leaf(setr::core::Tree &tree, const setr::core::Embedder &embedder,
                         setr::core::TreeStore &store, std::string_view assertion_text,
                         InsertOptions options) {
    if (is_blank(assertion_text)) {
        throw std::invalid_argument("insert_leaf: assertion_text must be non-blank");
    }
    const std::size_t d_emb = embedder.dim();
    if (d_emb == 0) {
        throw std::logic_error("insert_leaf: embedder.dim() must be positive");
    }
    const std::vector<float> emb = embed_or_throw(embedder, assertion_text, "insert_leaf");
    const setr::core::Embedding leaf_embedding{emb};
    const bool was_empty = tree.empty();
    if (was_empty) {
        setr::core::Node root;
        // The born root is the same citizen as a wrapper (one leaf child): it
        // carries the first assertion's text and the leaf's embedding verbatim.
        // The faithfulness pass skips it — fidelity 0 -> faithfulness 100.
        root.text = std::string(assertion_text);
        root.is_leaf = false;
        root.own_embedding = leaf_embedding;
        // The born root is a leaf-parent holding the first leaf: its depth is 1
        // once the leaf attaches below (ADR-0023 structural-gap closure — depths
        // are set at creation, no whole-tree pass runs in insert_leaf).
        root.subtree_depth = 1;
        const setr::core::NodeId root_id = tree.add_node(std::move(root));
        tree.set_root(root_id);
    }
    std::vector<setr::core::NodeId> descent_path;
    setr::core::NodeId accepting_parent = tree.root();
    if (!was_empty) {
        const setr::core::Node &root_node = tree.node(tree.root());
        if (root_node.is_leaf) {
            // Legacy single-leaf-build shape (a leaf root): wrap the leaf in a
            // fresh internal frame instead of refusing. The frame is the same
            // citizen as a wrapper (ADR-0023): it carries the wrapped leaf's
            // text and embedding verbatim and holds the leaf as its single
            // child. The arena is a flat std::vector — copy text and embedding
            // BEFORE add_node invalidates the root_node reference.
            const std::string wrapped_text = root_node.text;
            const setr::core::Embedding wrapped_embedding = root_node.own_embedding;
            const setr::core::NodeId wrapped_leaf = tree.root();
            setr::core::Node frame;
            frame.text = wrapped_text;
            frame.is_leaf = false;
            frame.own_embedding = wrapped_embedding;
            // Depth set at creation (ADR-0023 structural-gap closure): the leaf
            // attaches below, so the frame's subtree depth is 1.
            frame.subtree_depth = 1;
            frame.child_ids.push_back(wrapped_leaf);
            tree.set_root(tree.add_node(std::move(frame)));
            // The placement path's require_ancestor_ready demands a d_emb-sized
            // fidelity on the ancestor chain — the frame must be DP-ready now.
            setr::core::compute_fidelity_loss(tree, d_emb);
        }
        accepting_parent = tree.root();  // the wrap may have replaced the root
        if (options.descent) {
            // Greedy centroid descent (experimental, ANN scale-up benchmark mode):
            // from the root, repeatedly follow the child whose centroid
            // (own_embedding + fidelity, ADR-0003 §3) has max cosine with the new
            // leaf's embedding (tie → lowest child id) until the accepting parent
            // is a leaf-parent. On a star tree (single internal root) the root scan
            // covers every leaf, so the result coincides with the global rule; on a
            // bushy tree it visits ~depth×arity children instead of all leaves.
            // Not yet an ADR-supported combination with the ADR-0023 persisted HIT
            // oracle (oracle-driven maintenance assumes the global rule).
            std::vector<setr::core::NodeId> root_first;
            root_first.reserve(16);
            std::unordered_set<setr::core::NodeId> seen;
            seen.reserve(16);
            setr::core::NodeId cur = tree.root();
            while (true) {
                if (!seen.insert(cur).second) {
                    malformed("insert_leaf: cyclic child pointer — descent re-visited id=" +
                              std::to_string(cur));
                }
                const setr::core::Node &cur_node = tree.node(cur);
                require_ancestor_ready(cur_node, d_emb);
                if (cur_node.child_ids.empty()) {
                    malformed("insert_leaf: internal node id=" + std::to_string(cur) +
                              " has no children (malformed tree)");
                }
                root_first.push_back(cur);
                setr::core::NodeId best_child = std::numeric_limits<setr::core::NodeId>::max();
                float best_similarity = std::numeric_limits<float>::lowest();
                for (const setr::core::NodeId cid : cur_node.child_ids) {
                    const setr::core::Node &child = tree.node(cid);
                    if (child.own_embedding.values.empty()) {
                        // Defensive: a valid tree never has a child without an
                        // own_embedding — skip rather than fail, so a corrupt child
                        // cannot hijack the descent.
                        continue;
                    }
                    require_own_embedding(child, d_emb, "descent child node");
                    const float s =
                        setr::core::cosine_similarity(leaf_embedding, setr::core::centroid(child));
                    if (s > best_similarity || (s == best_similarity && cid < best_child)) {
                        best_similarity = s;
                        best_child = cid;
                    }
                }
                if (best_child == std::numeric_limits<setr::core::NodeId>::max()) {
                    malformed("insert_leaf: no child with an own_embedding under internal "
                              "node id=" +
                              std::to_string(cur) + " (corrupt: all children lack embeddings)");
                }
                if (tree.node(best_child).is_leaf) {
                    accepting_parent = cur;
                    require_leaf_parent_children(tree, accepting_parent);
                    break;
                }
                cur = best_child;
            }
            descent_path = std::move(root_first);
        } else {
            // Global placement rule (ADR-0023 Decision 2): ONE explicit-stack
            // pre-order DFS over the reachable arena, carrying the current
            // root-to-node path, so the winning leaf's accepting parent AND its
            // ancestor chain [accepting_parent..root] fall out of the same walk —
            // no id list, no parent map, no per-node hashing. The visit order
            // (pre-order, children in stored order) and the tie-break (equal
            // cosine -> lowest leaf NodeId) are exactly those of the retired
            // collect_all_ids + parent-map scan, so placement is bit-identical.
            // The visited map keeps a malformed cyclic arena from looping forever
            // (same guard as collect_all_ids).
            std::vector<char> visited(tree.size(), 0);
            std::vector<setr::core::NodeId> path;  // the current root..node chain
            path.reserve(16);
            std::vector<std::pair<setr::core::NodeId, bool>> stack;  // (id, expanded)
            stack.reserve(32);
            stack.emplace_back(tree.root(), false);
            setr::core::NodeId best_leaf = std::numeric_limits<setr::core::NodeId>::max();
            float best_similarity = std::numeric_limits<float>::lowest();
            std::vector<setr::core::NodeId> best_path;  // root..parent(best_leaf)
            while (!stack.empty()) {
                const auto [id, expanded] = stack.back();
                stack.pop_back();
                if (expanded) {
                    path.pop_back();
                    continue;
                }
                const setr::core::Node &node = tree.node(id);  // bounds-checked
                if (visited[id] != 0) {
                    continue;  // malformed arena only: never re-enter a visited node
                }
                visited[id] = 1;
                path.push_back(id);
                stack.emplace_back(id, true);
                if (node.is_leaf) {
                    require_own_embedding(node, d_emb, "leaf candidate");
                    const float s =
                        setr::core::cosine_similarity(leaf_embedding, node.own_embedding);
                    if (s > best_similarity || (s == best_similarity && id < best_leaf)) {
                        best_similarity = s;
                        best_leaf = id;
                        // The path's last entry is the leaf itself; drop it so
                        // back() is the accepting parent.
                        best_path.assign(path.begin(), path.end() - 1);
                    }
                    continue;
                }
                const std::vector<setr::core::NodeId> &children = node.child_ids;
                for (auto it = children.rbegin(); it != children.rend(); ++it) {
                    stack.emplace_back(*it, false);
                }
            }
            if (best_leaf == std::numeric_limits<setr::core::NodeId>::max()) {
                malformed("insert_leaf: no leaf found in non-empty tree (corrupt: internal-only)");
            }
            if (best_path.empty()) {
                malformed("insert_leaf: parent of leaf id=" + std::to_string(best_leaf) +
                          " not found (corrupt tree or leaf is root)");
            }
            accepting_parent = best_path.back();
            const setr::core::Node &parent_node = tree.node(accepting_parent);
            if (parent_node.is_leaf) {
                malformed("insert_leaf: parent of leaf id=" + std::to_string(best_leaf) +
                          " is a leaf (corrupt: leaf child of leaf)");
            }
            require_leaf_parent_children(tree, accepting_parent);
            // Ancestor contract (the ADR-0003 DP must have run): validate
            // [accepting_parent..root], leaf-to-root, exactly as the retired
            // parent-map walk did.
            for (auto it = best_path.rbegin(); it != best_path.rend(); ++it) {
                require_ancestor_ready(tree.node(*it), d_emb);
            }
            // descent_path is root-first ([root, ..., accepting_parent]); the
            // caller reverses it into the reported affected_path.
            descent_path = std::move(best_path);
        }
    }
    if (descent_path.empty()) descent_path.push_back(accepting_parent);
    setr::core::Node leaf;
    leaf.text = std::string(assertion_text);
    leaf.is_leaf = true;
    leaf.own_embedding = leaf_embedding;
    leaf.fidelity.clear();
    leaf.loss = 0.0F;
    const setr::core::NodeId leaf_id = tree.add_node(std::move(leaf));
    tree.node(accepting_parent).child_ids.push_back(leaf_id);
    std::vector<setr::core::NodeId> affected_path(descent_path.rbegin(), descent_path.rend());
    setr::core::compute_fidelity_loss(tree, d_emb);
    // subtree_depth is NOT recomputed here: inserts add leaves only (depth 0 by
    // default), and existing nodes' depths are unchanged — a new leaf child never
    // exceeds the parent's max child depth. The maintenance rebuild sets depths
    // at parent creation (ADR-0023 structural-gap closure).
    store.save_tree(tree);
    return InsertResult{leaf_id, std::move(affected_path)};
}

}  // namespace setr::maintain
