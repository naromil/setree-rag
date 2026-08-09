#include "tree_rag/maintain/insert_leaf.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

#include "tree_rag/core/fidelity.hpp"

namespace tree_rag::maintain {

namespace {

// The Tree arena assigns every node a contiguous index 0..N-1 (add_node assigns the
// next arena index) but exposes no size(), so find the first out-of-range id — the
// id the next appended node will receive. Mirrors the node_count probe used by the
// store tests.
std::size_t next_free_id(const tree_rag::core::Tree& tree) {
    std::size_t id = 0;
    try {
        while (true) {
            (void)tree.node(static_cast<tree_rag::core::NodeId>(id));
            ++id;
        }
    } catch (const std::out_of_range&) {
        return id;
    }
}

// True when `text` is empty or made up solely of whitespace chars.
bool is_blank(std::string_view text) {
    for (const char c : text) {
        if (!std::isspace(static_cast<unsigned char>(c))) {
            return false;
        }
    }
    return true;
}

[[noreturn]] void malformed(const std::string& message) {
    throw std::logic_error(message);
}

// A node whose own_embedding is missing/wrong-dimension is unrepresentable in the
// fidelity arithmetic (design decision (B): every embedding is read from stored
// state). Reject it the moment it would participate in any computation.
void require_own_embedding(const tree_rag::core::Node& node, std::size_t d_emb,
                           const char* role) {
    if (node.own_embedding.values.empty()) {
        malformed(std::string("insert_leaf: ") + role + " id=" + std::to_string(node.id) +
                  " has an unset (empty) own_embedding; cannot place against it");
    }
    if (node.own_embedding.values.size() != d_emb) {
        malformed(std::string("insert_leaf: ") + role + " id=" + std::to_string(node.id) +
                  " own_embedding dimension " +
                  std::to_string(node.own_embedding.values.size()) +
                  " != d_emb=" + std::to_string(d_emb));
    }
}

// The L2 norm of a node's stored fidelity, demanding the ambient dimension so an
// empty/uncomputed fidelity is caught instead of silently treated as zero.
float fidelity_norm(const tree_rag::core::Node& node, std::size_t d_emb) {
    if (node.fidelity.size() != d_emb) {
        malformed(std::string("insert_leaf: node id=") + std::to_string(node.id) +
                  " has no computed fidelity of dimension d_emb=" + std::to_string(d_emb) +
                  " (got " + std::to_string(node.fidelity.size()) + ")");
    }
    float norm_sq = 0.0F;
    for (const float v : node.fidelity) {
        norm_sq += v * v;
    }
    return std::sqrt(norm_sq);
}

// The L2 norm the fidelity of `parent` WOULD carry if `new_emb` were appended as a
// new DIRECT leaf child of it — the marginal-attachment prediction (ADR-0004 §3a):
//   fidelity'(P) = ( mean_i emb(C_i) + new_emb ) / (n+1) − emb(P)
//                + ( mean_i fid(C_i) + 0 ) / (n+1)
// Every child's embedding/fidelity is read from the arena (design decision (B));
// the would-be leaf contributes its own_embedding and a zero fidelity.
float marginal_attach_norm(const tree_rag::core::Tree& tree,
                           tree_rag::core::NodeId parent_id,
                           const std::vector<float>& new_emb, std::size_t d_emb) {
    const tree_rag::core::Node& parent = tree.node(parent_id);
    require_own_embedding(parent, d_emb, "attachment frame");

    std::vector<float> child_emb_sum(d_emb, 0.0F);
    std::vector<float> child_fid_sum(d_emb, 0.0F);
    for (const tree_rag::core::NodeId child_id : parent.child_ids) {
        const tree_rag::core::Node& child = tree.node(child_id);
        require_own_embedding(child, d_emb, "attachment child");
        if (child.fidelity.size() != d_emb) {
            malformed(std::string("insert_leaf: child id=") + std::to_string(child_id) +
                      " has no computed fidelity of dimension d_emb=" +
                      std::to_string(d_emb) + " (got " +
                      std::to_string(child.fidelity.size()) + ")");
        }
        for (std::size_t k = 0; k < d_emb; ++k) {
            child_emb_sum[k] += child.own_embedding.values[k];
            child_fid_sum[k] += child.fidelity[k];
        }
    }

    const float count = static_cast<float>(parent.child_ids.size()) + 1.0F;
    float norm_sq = 0.0F;
    for (std::size_t k = 0; k < d_emb; ++k) {
        const float mean_emb = (child_emb_sum[k] + new_emb[k]) / count;
        const float mean_fid = child_fid_sum[k] / count;
        const float value = mean_emb - parent.own_embedding.values[k] + mean_fid;
        norm_sq += value * value;
    }
    return std::sqrt(norm_sq);
}

// The outcome of one descent: the accepting frame, plus whether that frame is
// FULL (child_ids.size() >= arity_cap) with NO internal child to descend into —
// in which case insert_leaf must SPLIT the frame (fold its min(2, arity_cap − 1)
// nearest children together with the new leaf under a new internal node) instead
// of attaching.
struct DescentResult {
    tree_rag::core::NodeId frame;
    bool split_needed{false};
};

// One candidate child of a split frame ranked by its (squared) distance to the
// incoming leaf's embedding: sorting by (distance, id) ranks all children, and
// the split takes the first m = min(2, arity_cap − 1) — the deterministic split
// basis with ties broken to the lower id (ADR-0004 §2b).
struct SplitCandidate {
    tree_rag::core::NodeId id;
    float distance_sq;
};

// Top-down greedy descent (P2/D1/S1) from the root. At each internal frame P the cost
// of attaching `new_emb` there is compared (strictly) against descending into the
// internal child with the smallest marginal cost:
//   delta_attach(P)      = ||fidelity'(P)|| − ||fidelity(P)||
//   delta_descend(C)     = ||fidelity'(C)|| − ||fidelity(C)||   (C an internal child)
// P accepts the leaf iff it has no internal child C with delta_descend(C) <
// delta_attach(P); an all-leaf-children parent therefore always accepts (leaves have
// no children to descend into) — UNLESS P is FULL (child_ids.size() >= arity_cap):
// a full frame never accepts (the branching-factor cap, ADR-0004 §2b, must hold
// after the insertion too), so the descent is FORCED into the best internal child,
// and a full all-leaf-children frame reports split_needed instead. `descent_path`
// is filled with the visited frames, root first — its reverse is the affected
// ancestor chain [accepting_parent ... root].
DescentResult descend_to_accepting_frame(
    const tree_rag::core::Tree& tree, std::size_t d_emb,
    const std::vector<float>& new_emb, std::size_t arity_cap,
    std::vector<tree_rag::core::NodeId>& descent_path) {
    descent_path.clear();
    tree_rag::core::NodeId frame = tree.root();
    descent_path.push_back(frame);

    while (true) {
        const tree_rag::core::Node& frame_node = tree.node(frame);

        // A leaf never takes children (the every-leaf-represented antichain invariant,
        // ADR-0002 §2) — the root of a maintenance tree must be an internal frame.
        if (frame_node.is_leaf) {
            malformed("insert_leaf: non-empty tree root is a leaf; expected an internal "
                      "frame to accept the new leaf");
        }
        require_own_embedding(frame_node, d_emb, "descent frame");

        const float delta_attach = marginal_attach_norm(tree, frame, new_emb, d_emb) -
                                   fidelity_norm(frame_node, d_emb);

        // Only INTERNAL children are valid descend targets.
        tree_rag::core::NodeId best_child = frame;
        float best_delta = 0.0F;
        bool have_internal_child = false;
        for (const tree_rag::core::NodeId child_id : frame_node.child_ids) {
            if (tree.node(child_id).is_leaf) {
                continue;
            }
            const tree_rag::core::Node& child = tree.node(child_id);
            const float delta_child = marginal_attach_norm(tree, child_id, new_emb, d_emb) -
                                      fidelity_norm(child, d_emb);
            if (!have_internal_child || delta_child < best_delta) {
                best_delta = delta_child;
                best_child = child_id;
                have_internal_child = true;
            }
        }

        // S1 (STRICT): accept here unless some internal child strictly lowers the
        // cost — but a FULL frame never accepts: the cap must hold after the
        // insertion, so an over-full frame is forced to descend into its best
        // internal child, and a full all-leaf-children frame is split by the caller.
        const bool is_full = frame_node.child_ids.size() >= arity_cap;
        if (!is_full && (!have_internal_child || !(best_delta < delta_attach))) {
            return DescentResult{frame, /*split_needed=*/false};
        }
        if (!have_internal_child) {
            return DescentResult{frame, /*split_needed=*/true};
        }

        // Cycle guard: in a malformed cyclic tree a child pointer could point back
        // onto the descent path; never re-visit a frame already being descended.
        for (const tree_rag::core::NodeId on_path : descent_path) {
            if (on_path == best_child) {
                malformed("insert_leaf: cyclic child pointer — descending into id=" +
                          std::to_string(best_child) +
                          " would re-visit a node already on the descent path");
            }
        }
        frame = best_child;
        descent_path.push_back(frame);
    }
}

}  // namespace

InsertResult insert_leaf(tree_rag::core::Tree& tree,
                         const tree_rag::core::Embedder& embedder,
                         tree_rag::core::TreeStore& store,
                         std::string_view assertion_text,
                         InsertOptions options) {
    // Guard clauses, before any embedding or tree mutation.
    if (is_blank(assertion_text)) {
        throw std::invalid_argument("insert_leaf: assertion_text must be non-blank");
    }
    if (options.arity_cap < 2) {
        throw std::invalid_argument("insert_leaf: options.arity_cap must be >= 2 "
                                    "(a cap of 1 makes the split undefined: a full "
                                    "frame would hold a single child)");
    }
    const std::size_t d_emb = embedder.dim();
    if (d_emb == 0) {
        throw std::logic_error("insert_leaf: embedder.dim() must be positive");
    }

    // Embed the assertion exactly once at the boundary; validate the contract the
    // embedder must satisfy (embed returns exactly dim() floats).
    const std::vector<float> emb = embedder.embed(assertion_text);
    if (emb.size() != d_emb) {
        throw std::logic_error("insert_leaf: embedder returned " +
                               std::to_string(emb.size()) + " floats but dim()=" +
                               std::to_string(d_emb));
    }
    const tree_rag::core::Embedding leaf_embedding{emb};

    // Empty tree (E2/Bbb): create the internal root whose birth embedding equals this
    // first leaf's embedding — the honest zero-fidelity starting point.
    const bool was_empty = tree.empty();
    if (was_empty) {
        tree_rag::core::Node root;
        root.text = "";
        root.is_leaf = false;
        root.own_embedding = leaf_embedding;
        const tree_rag::core::NodeId root_id =
            static_cast<tree_rag::core::NodeId>(next_free_id(tree));
        tree.add_node(std::move(root));
        tree.set_root(root_id);
    }

    // Choose the accepting frame (the root itself on a first insert). Record the
    // descent path root-first; its reverse is the affected ancestor chain.
    std::vector<tree_rag::core::NodeId> descent_path;
    tree_rag::core::NodeId accepting_parent = tree.root();
    bool split_needed = false;
    if (!was_empty) {
        const DescentResult descent = descend_to_accepting_frame(
            tree, d_emb, emb, options.arity_cap, descent_path);
        accepting_parent = descent.frame;
        split_needed = descent.split_needed;
    }
    if (descent_path.empty()) {
        descent_path.push_back(accepting_parent);
    }

    // Create the new leaf node (its own_embedding is the boundary-embedded
    // vector; a fresh leaf carries zero fidelity/loss by the DP's definition).
    tree_rag::core::Node leaf;
    leaf.text = std::string(assertion_text);
    leaf.is_leaf = true;
    leaf.own_embedding = leaf_embedding;
    leaf.fidelity = std::vector<float>(d_emb, 0.0F);
    leaf.loss = 0.0F;
    const tree_rag::core::NodeId leaf_id =
        static_cast<tree_rag::core::NodeId>(next_free_id(tree));
    tree.add_node(std::move(leaf));

    if (split_needed) {
        // The accepting frame is FULL (child_ids.size() >= arity_cap) with no
        // internal child to descend into — a direct attach would breach the
        // branching-factor cap (ADR-0004 §2b), so split it deterministically:
        // fold the new leaf together with the frame's m = min(2, arity_cap − 1)
        // NEAREST children (L2 distance on own_embeddings; ties → lower id)
        // under a NEW internal node N, so |N| = m + 1 ≤ arity_cap for EVERY
        // legal cap (m = 2 for cap ≥ 3 — the standard shape; m = 1 for cap = 2 —
        // the minimal split, where folding two would already breach the cap).
        // N.text stays "" — no LLM in insert_leaf (mirrors the birth root and
        // the regroup birth nodes); N's birth own_embedding is the component-wise
        // mean of {the m moved children, new leaf} (the mean_embedding
        // convention).
        const std::vector<tree_rag::core::NodeId> frame_children =
            tree.children(accepting_parent);
        // A full frame holds >= arity_cap >= 2 children (the boundary guard), so
        // at least one nearest child is always well-defined.

        // Rank every child by squared L2 distance to the new leaf's embedding
        // (monotonic with L2 — ranks identically); sorting by (distance, id)
        // makes the m nearest fully deterministic.
        std::vector<SplitCandidate> ranked;
        ranked.reserve(frame_children.size());
        for (const tree_rag::core::NodeId child_id : frame_children) {
            const tree_rag::core::Node& child = tree.node(child_id);
            require_own_embedding(child, d_emb, "split child");
            float distance_sq = 0.0F;
            for (std::size_t k = 0; k < d_emb; ++k) {
                const float diff = child.own_embedding.values[k] - emb[k];
                distance_sq += diff * diff;
            }
            ranked.push_back(SplitCandidate{child_id, distance_sq});
        }
        std::sort(ranked.begin(), ranked.end(),
                  [](const SplitCandidate& a, const SplitCandidate& b) {
                      if (a.distance_sq != b.distance_sq) {
                          return a.distance_sq < b.distance_sq;
                      }
                      return a.id < b.id;
                  });

        // m = min(2, arity_cap − 1): the most children N can absorb without
        // breaching the cap (|N| = m + 1 ≤ arity_cap). For cap ≥ 3, m = 2 — the
        // exact historical shape; cap = 2 → m = 1.
        const std::size_t m =
            std::min(static_cast<std::size_t>(2), options.arity_cap - 1);

        // Birth embedding of N: component-wise mean of {the m nearest, new}.
        std::vector<float> mean(d_emb, 0.0F);
        for (std::size_t i = 0; i < m; ++i) {
            const tree_rag::core::Node& child = tree.node(ranked[i].id);
            for (std::size_t k = 0; k < d_emb; ++k) {
                mean[k] += child.own_embedding.values[k];
            }
        }
        for (std::size_t k = 0; k < d_emb; ++k) {
            mean[k] = (mean[k] + emb[k]) / static_cast<float>(m + 1);
        }

        tree_rag::core::Node group;
        group.text = "";
        group.is_leaf = false;
        group.own_embedding = tree_rag::core::Embedding{std::move(mean)};
        group.child_ids.reserve(m + 1);
        for (std::size_t i = 0; i < m; ++i) {
            group.child_ids.push_back(ranked[i].id);
        }
        group.child_ids.push_back(leaf_id);
        const tree_rag::core::NodeId group_id =
            static_cast<tree_rag::core::NodeId>(next_free_id(tree));
        tree.add_node(std::move(group));

        // P drops the m folded children (the remaining keep their order) and
        // appends N — P's arity k becomes k − m + 1: k = cap → cap − m + 1 ≤ cap
        // (cap ≥ 3 → cap − 1; cap = 2 → 2), so the split never breaches; a
        // prior breach k > cap repairs one step at a time (k = 8, cap = 7,
        // m = 2 → 7).
        std::vector<tree_rag::core::NodeId>& parent_children =
            tree.node(accepting_parent).child_ids;
        for (std::size_t i = 0; i < m; ++i) {
            parent_children.erase(
                std::remove(parent_children.begin(), parent_children.end(), ranked[i].id),
                parent_children.end());
        }
        parent_children.push_back(group_id);

        // The new leaf's parent is now N: the affected chain is [N, P, ...root]
        // — the descent path (root-first) reversed, with N prepended at the head.
        descent_path.push_back(group_id);
    } else {
        // Attach the new leaf as a direct child of the accepting internal frame
        // (which is not full: child_ids.size() < arity_cap by the descent).
        tree.node(accepting_parent).child_ids.push_back(leaf_id);
    }

    // Propagate fidelity/loss to the root (PD1) via the canonical WHOLE-TREE
    // recompute (core::compute_fidelity_loss), not a path-local recompute. The tree
    // is small and this is offline deterministic maintenance (never the 1000ms query
    // path), and reusing the single tested DP keeps exactly ONE copy of the
    // ADR-0003 §3-§4 recurrence — a maintain-side path-local copy would risk
    // diverging from the canonical form. Leaves stay 0/0 by the DP's definition.
    tree_rag::core::compute_fidelity_loss(tree, d_emb);

    // The arena shape changed (a new leaf edge), so every node's subtree_depth is
    // stale; recompute it with the same canonical whole-tree pass. Depths are pure
    // structure (no embedder), so this second pass is cheap.
    tree_rag::core::compute_subtree_depths(tree);

    // Persist the mutated tree (R2-a: the save happens inside insert_leaf).
    store.save_tree(tree);

    std::vector<tree_rag::core::NodeId> affected_path(descent_path.rbegin(),
                                                      descent_path.rend());
    return InsertResult{leaf_id, std::move(affected_path)};
}

}  // namespace tree_rag::maintain
