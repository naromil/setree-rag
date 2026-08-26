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

// True when `text` is empty or made up solely of whitespace chars.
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

// A node whose own_embedding is missing/wrong-dimension is unrepresentable in the
// fidelity arithmetic (design decision (B): every embedding is read from stored
// state). Reject it the moment it would participate in any computation.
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

// Linear parent lookup: Tree has no parent pointer, so scan child_ids.
// Must scan only reachable nodes (collect_all_ids) — tree.size() is not the
// maximum NodeId when the arena contains dead (unreachable) nodes after a
// component rebuild, and iterating 0..size()-1 would miss high IDs or hit dead
// slots. Throws logic_error when no parent exists (corrupt or leaf==root).
[[maybe_unused]] setr::core::NodeId find_parent_of(const setr::core::Tree &tree,
                                                   setr::core::NodeId child) {
    const std::vector<setr::core::NodeId> ids = setr::core::collect_all_ids(tree);
    for (const setr::core::NodeId cand : ids) {
        if (cand == child) {
            continue;
        }
        const setr::core::Node &node = tree.node(cand);
        for (const setr::core::NodeId cid : node.child_ids) {
            if (cid == child) {
                return cand;
            }
        }
    }
    malformed("insert_leaf: parent of leaf id=" + std::to_string(child) +
              " not found (corrupt tree or leaf is root)");
    return 0;  // unreachable
}

// Ancestor chain from `start` up to `root` inclusive, returned root-first.
// Throws on cycle or when a link is missing.
// Builds a single child→parent map in O(N) from the reachable set, then walks
// O(depth). The previous version called find_parent_of() per level → O(depth·N).
[[maybe_unused]] std::vector<setr::core::NodeId> ancestors_to_root(const setr::core::Tree &tree,
                                                                   setr::core::NodeId start) {
    const std::vector<setr::core::NodeId> ids = setr::core::collect_all_ids(tree);
    std::unordered_map<setr::core::NodeId, setr::core::NodeId> parent_of;
    parent_of.reserve(ids.size() * 2);
    for (const setr::core::NodeId pid : ids) {
        for (const setr::core::NodeId cid : tree.node(pid).child_ids) {
            // First parent wins; duplicate child edges would be a corrupt tree but
            // retaining the first keeps the error deterministic. A real multi-parent
            // check could throw, but insert only needs one valid parent path.
            parent_of.try_emplace(cid, pid);
        }
    }

    std::vector<setr::core::NodeId> chain;
    chain.reserve(16);
    std::unordered_set<setr::core::NodeId> seen;
    seen.reserve(16);
    const setr::core::NodeId root = tree.root();
    setr::core::NodeId cur = start;
    chain.push_back(cur);
    seen.insert(cur);
    const std::size_t limit = ids.size() + 1;
    while (cur != root) {
        if (chain.size() > limit) {
            malformed("insert_leaf: cyclic child pointer — ancestor walk exceeded tree size");
        }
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
        chain.push_back(parent);
        cur = parent;
    }
    // chain is [start, ..., root]; reverse to root-first (descent_path convention).
    std::vector<setr::core::NodeId> root_first(chain.rbegin(), chain.rend());
    return root_first;
}

}  // namespace

InsertResult insert_leaf(setr::core::Tree &tree, const setr::core::Embedder &embedder,
                         setr::core::TreeStore &store, std::string_view assertion_text,
                         InsertOptions /*options*/) {
    // Guard clauses, before any embedding or tree mutation.
    if (is_blank(assertion_text)) {
        throw std::invalid_argument("insert_leaf: assertion_text must be non-blank");
    }
    const std::size_t d_emb = embedder.dim();
    if (d_emb == 0) {
        throw std::logic_error("insert_leaf: embedder.dim() must be positive");
    }

    // Embed the assertion exactly once at the boundary; validate the contract the
    // embedder must satisfy (embed returns exactly dim() floats).
    const std::vector<float> emb = embedder.embed(assertion_text);
    if (emb.size() != d_emb) {
        throw std::logic_error("insert_leaf: embedder returned " + std::to_string(emb.size()) +
                               " floats but dim()=" + std::to_string(d_emb));
    }
    const setr::core::Embedding leaf_embedding{emb};

    // Empty tree (E2/Bbb): create the internal root whose birth embedding equals this
    // first leaf's embedding — the honest zero-fidelity starting point. The root's
    // text is the first assertion's text (NOT empty): an empty text with a non-empty
    // embedding would make retrieval select the root yet render it invisible.
    const bool was_empty = tree.empty();
    if (was_empty) {
        setr::core::Node root;
        root.text = std::string(assertion_text);
        root.is_leaf = false;
        root.own_embedding = leaf_embedding;
        const setr::core::NodeId root_id = tree.add_node(std::move(root));
        tree.set_root(root_id);
    }

    // Choose the accepting frame: the parent of the globally most similar leaf.
    // Scan all reachable leaves for max cosine(new_emb, leaf.own_embedding), tie →
    // lowest NodeId. For leaves fidelity==0, own_embedding is the comparison vector;
    // leaves are validated pre-mutation (own_embedding + fidelity dim) so corrupt
    // leaves fail fast. Must use collect_all_ids, not 0..size()-1, because after a
    // rebuild dead nodes may leave sparse IDs (max_id != size-1).
    // Single O(N) pass: one collect + one parent map for both best-leaf search and
    // ancestor walk (previously O(depth·N) via per-level find_parent_of).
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

        const setr::core::Embedding new_emb_wrapped{emb};
        setr::core::NodeId best_leaf = std::numeric_limits<setr::core::NodeId>::max();
        float best_similarity = std::numeric_limits<float>::lowest();
        for (const setr::core::NodeId id : ids) {
            const setr::core::Node &node = tree.node(id);
            if (!node.is_leaf) {
                continue;
            }
            require_own_embedding(node, d_emb, "leaf candidate");
            const float s = setr::core::cosine_similarity(new_emb_wrapped, node.own_embedding);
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
        // Layer Invariant: accepting_parent must be a leaf-parent (all children leaves).
        for (const setr::core::NodeId cid : parent_node.child_ids) {
            if (!tree.node(cid).is_leaf) {
                malformed("insert_leaf: Layer Invariant violation — accepting parent id=" +
                          std::to_string(accepting_parent) + " has an internal child id=" +
                          std::to_string(cid) + "; expected a leaf-parent (all children leaves)");
            }
        }

        // Build ancestor chain root-first via the same parent map — O(N) total, not
        // O(depth·N). Validates ancestor stored state pre-mutation.
        std::vector<setr::core::NodeId> root_first;
        root_first.reserve(16);
        std::unordered_set<setr::core::NodeId> seen;
        seen.reserve(16);
        const setr::core::NodeId root = tree.root();
        setr::core::NodeId cur = accepting_parent;
        root_first.push_back(cur);
        seen.insert(cur);
        // Pre-validate first ancestor before walk so we fail fast even before parent lookup.
        {
            const setr::core::Node &anc_node = tree.node(cur);
            require_own_embedding(anc_node, d_emb, "ancestor node");
            if (anc_node.fidelity.size() != d_emb) {
                malformed(std::string("insert_leaf: ancestor node id=") + std::to_string(cur) +
                          " has no computed fidelity of dimension d_emb=" + std::to_string(d_emb) +
                          " (got " + std::to_string(anc_node.fidelity.size()) + ")");
            }
        }
        const std::size_t limit = ids.size() + 1;
        while (cur != root) {
            if (root_first.size() > limit) {
                malformed("insert_leaf: cyclic child pointer — ancestor walk exceeded tree size");
            }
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
        // root_first is [accepting_parent, ..., root]; need root-first for descent_path
        std::reverse(root_first.begin(), root_first.end());
        descent_path = std::move(root_first);
    }
    if (descent_path.empty()) {
        descent_path.push_back(accepting_parent);
    }

    // Create the new leaf node (its own_embedding is the boundary-embedded
    // vector; a fresh leaf carries zero fidelity/loss by the DP's definition).
    setr::core::Node leaf;
    leaf.text = std::string(assertion_text);
    leaf.is_leaf = true;
    leaf.own_embedding = leaf_embedding;
    leaf.fidelity = std::vector<float>(d_emb, 0.0F);
    leaf.loss = 0.0F;
    const setr::core::NodeId leaf_id = tree.add_node(std::move(leaf));

    // Attach the new leaf as a sibling of the most similar leaf (same parent).
    tree.node(accepting_parent).child_ids.push_back(leaf_id);

    // Propagate fidelity/loss to the root (PD1) via the canonical Subtree-scope DP
    // (core::compute_subtree_fidelity_loss, ADR-0015) along the affected chain —
    // [accepting_parent, ..., root] in forward order = bottom-up. This is
    // semantically incremental (only the affected chain is guaranteed fresh), NOT
    // a node-count saving: the root call subsumes the whole tree, and intermediate
    // chain subtrees are recomputed inside their ancestor calls. Correctness holds
    // (bit-identical to the whole-tree result for the affected nodes) because the
    // Subtree DP shares the ONE canonical ADR-0003 §3-§4 recurrence — no
    // maintain-side copy of the math (ADR-0018 §7, ADR-0015).
    //
    // NOTE (M16): the path-local recompute no longer validates OFF-PATH nodes — a
    // corrupt off-path node goes undetected at insert time (the whole-tree DP would
    // have thrown). Inherent to ADR-0018 §7. On-path leaf children validation
    // happens via the global leaf scan + ancestor chain checks above.
    std::vector<setr::core::NodeId> affected_path(descent_path.rbegin(), descent_path.rend());
    for (const setr::core::NodeId id : affected_path) {
        setr::core::compute_subtree_fidelity_loss(tree, id, d_emb);
    }

    // The arena shape changed (a new leaf edge), so every node's subtree_depth is
    // stale; recompute it with the same canonical whole-tree pass. Depths are pure
    // structure (no embedder), so this second pass is cheap.
    setr::core::compute_subtree_depths(tree);

    // Persist the mutated tree (R2-a: the save happens inside insert_leaf).
    store.save_tree(tree);

    // No baseline refresh: the calibration baselines are the STABLE reference
    // from the last clean state (build or component rebuild). Inserting does
    // not re-derive them — uniform degradation via inserts raises the gate
    // numerators against the fixed baseline until the whole tree breaches and
    // the component-rebuild mechanism re-derives it (Phase 4).
    return InsertResult{leaf_id, std::move(affected_path)};
}

}  // namespace setr::maintain
