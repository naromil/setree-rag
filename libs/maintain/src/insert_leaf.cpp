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
#include "setr/core/tree_walk.hpp"

#include <unordered_map>
#include <unordered_set>
namespace setr::maintain {

namespace {

bool is_blank(std::string_view text) {
    for (const char c : text) {
        if (!std::isspace(static_cast<unsigned char>(c))) {
            return false;
        }
    }
    return true;
}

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

}  // namespace

InsertResult insert_leaf(setr::core::Tree &tree, const setr::core::Embedder &embedder,
                         setr::core::TreeStore &store, std::string_view assertion_text,
                         InsertOptions /*options*/) {
    if (is_blank(assertion_text)) {
        throw std::invalid_argument("insert_leaf: assertion_text must be non-blank");
    }
    const std::size_t d_emb = embedder.dim();
    if (d_emb == 0) {
        throw std::logic_error("insert_leaf: embedder.dim() must be positive");
    }
    const std::vector<float> emb = embedder.embed(assertion_text);
    if (emb.size() != d_emb) {
        throw std::logic_error("insert_leaf: embedder returned " + std::to_string(emb.size()) +
                               " floats but dim()=" + std::to_string(d_emb));
    }
    const setr::core::Embedding leaf_embedding{emb};
    const bool was_empty = tree.empty();
    if (was_empty) {
        setr::core::Node root;
        root.text = std::string(assertion_text);
        root.is_leaf = false;
        root.own_embedding = leaf_embedding;
        const setr::core::NodeId root_id = tree.add_node(std::move(root));
        tree.set_root(root_id);
    }
    std::vector<setr::core::NodeId> descent_path;
    setr::core::NodeId accepting_parent = tree.root();
    if (!was_empty) {
        const setr::core::Node &root_node = tree.node(tree.root());
        if (root_node.is_leaf) {
            malformed("insert_leaf: non-empty tree root is a leaf; expected an internal "
                      "frame to accept the new leaf");
        }
        const std::vector<setr::core::NodeId> ids = setr::core::collect_all_ids(tree);
        std::unordered_map<setr::core::NodeId, setr::core::NodeId> parent_of;
        parent_of.reserve(ids.size() * 2);
        for (const setr::core::NodeId pid : ids) {
            for (const setr::core::NodeId cid : tree.node(pid).child_ids) {
                parent_of.try_emplace(cid, pid);
            }
        }
        setr::core::NodeId best_leaf = std::numeric_limits<setr::core::NodeId>::max();
        float best_similarity = std::numeric_limits<float>::lowest();
        for (const setr::core::NodeId id : ids) {
            const setr::core::Node &node = tree.node(id);
            if (!node.is_leaf) continue;
            require_own_embedding(node, d_emb, "leaf candidate");
            const float s = setr::core::cosine_similarity(leaf_embedding, node.own_embedding);
            if (s > best_similarity || (s == best_similarity && id < best_leaf)) {
                best_similarity = s;
                best_leaf = id;
            }
        }
        if (best_leaf == std::numeric_limits<setr::core::NodeId>::max()) {
            malformed("insert_leaf: no leaf found in non-empty tree (corrupt: internal-only)");
        }
        const auto pit = parent_of.find(best_leaf);
        if (pit == parent_of.end()) {
            malformed("insert_leaf: parent of leaf id=" + std::to_string(best_leaf) +
                      " not found (corrupt tree or leaf is root)");
        }
        accepting_parent = pit->second;
        const setr::core::Node &parent_node = tree.node(accepting_parent);
        if (parent_node.is_leaf) {
            malformed("insert_leaf: parent of leaf id=" + std::to_string(best_leaf) +
                      " is a leaf (corrupt: leaf child of leaf)");
        }
        for (const setr::core::NodeId cid : parent_node.child_ids) {
            if (!tree.node(cid).is_leaf) {
                malformed("insert_leaf: Layer Invariant violation — accepting parent id=" +
                          std::to_string(accepting_parent) + " has an internal child id=" +
                          std::to_string(cid) + "; expected a leaf-parent (all children leaves)");
            }
        }
        std::vector<setr::core::NodeId> root_first;
        root_first.reserve(16);
        std::unordered_set<setr::core::NodeId> seen;
        seen.reserve(16);
        const setr::core::NodeId root = tree.root();
        setr::core::NodeId cur = accepting_parent;
        root_first.push_back(cur);
        seen.insert(cur);
        {
            const setr::core::Node &anc_node = tree.node(cur);
            require_own_embedding(anc_node, d_emb, "ancestor node");
            if (anc_node.fidelity.size() != d_emb) {
                malformed(std::string("insert_leaf: ancestor node id=") + std::to_string(cur) +
                          " has no computed fidelity of dimension d_emb=" + std::to_string(d_emb) +
                          " (got " + std::to_string(anc_node.fidelity.size()) + ")");
            }
        }
        while (cur != root) {
            const auto it = parent_of.find(cur);
            if (it == parent_of.end()) {
                malformed("insert_leaf: parent of node id=" + std::to_string(cur) +
                          " not found (corrupt tree or node is root)");
            }
            const setr::core::NodeId parent = it->second;
            if (!seen.insert(parent).second) {
                malformed("insert_leaf: cyclic child pointer — ancestor walk re-visited id=" +
                          std::to_string(parent));
            }
            const setr::core::Node &anc_node = tree.node(parent);
            require_own_embedding(anc_node, d_emb, "ancestor node");
            if (anc_node.fidelity.size() != d_emb) {
                malformed(std::string("insert_leaf: ancestor node id=") + std::to_string(parent) +
                          " has no computed fidelity of dimension d_emb=" + std::to_string(d_emb) +
                          " (got " + std::to_string(anc_node.fidelity.size()) + ")");
            }
            root_first.push_back(parent);
            cur = parent;
        }
        std::reverse(root_first.begin(), root_first.end());
        descent_path = std::move(root_first);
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
    setr::core::compute_subtree_depths(tree);
    store.save_tree(tree);
    return InsertResult{leaf_id, std::move(affected_path)};
}

}  // namespace setr::maintain
