#include "setr/maintain/insert_leaf.hpp"

#include <cctype>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

#include "setr/core/fidelity.hpp"

namespace setr::maintain {

namespace {

// The Tree arena assigns every node a contiguous index 0..N-1 (add_node assigns the
// next arena index) but exposes no size(), so find the first out-of-range id — the
// id the next appended node will receive. Mirrors the node_count probe used by the
// store tests.
std::size_t next_free_id(const setr::core::Tree &tree) {
    std::size_t id = 0;
    try {
        while (true) {
            (void)tree.node(static_cast<setr::core::NodeId>(id));
            ++id;
        }
    } catch (const std::out_of_range &) {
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

// The L2 norm of a node's stored fidelity, demanding the ambient dimension so an
// empty/uncomputed fidelity is caught instead of silently treated as zero.
float fidelity_norm(const setr::core::Node &node, std::size_t d_emb) {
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
float marginal_attach_norm(const setr::core::Tree &tree, setr::core::NodeId parent_id,
                           const std::vector<float> &new_emb, std::size_t d_emb) {
    const setr::core::Node &parent = tree.node(parent_id);
    require_own_embedding(parent, d_emb, "attachment frame");

    std::vector<float> child_emb_sum(d_emb, 0.0F);
    std::vector<float> child_fid_sum(d_emb, 0.0F);
    for (const setr::core::NodeId child_id : parent.child_ids) {
        const setr::core::Node &child = tree.node(child_id);
        require_own_embedding(child, d_emb, "attachment child");
        if (child.fidelity.size() != d_emb) {
            malformed(std::string("insert_leaf: child id=") + std::to_string(child_id) +
                      " has no computed fidelity of dimension d_emb=" + std::to_string(d_emb) +
                      " (got " + std::to_string(child.fidelity.size()) + ")");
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

// The outcome of one descent: the accepting frame.
struct DescentResult {
    setr::core::NodeId frame = 0;
};

// Top-down greedy descent (P2/D1/S1) from the root. At each internal frame P the cost
// of attaching `new_emb` there is compared (strictly) against descending into the
// internal child with the smallest marginal cost:
//   delta_attach(P)      = ||fidelity'(P)|| − ||fidelity(P)||
//   delta_descend(C)     = ||fidelity'(C)|| − ||fidelity(C)||   (C an internal child)
// P accepts the leaf iff it has no internal child C with delta_descend(C) <
// delta_attach(P); an all-leaf-children parent therefore always accepts (leaves have
// no children to descend into). Insert never creates internal nodes (only build
// does, ADR-0017 §7), so the descent always ends at a frame that accepts the new
// leaf. `descent_path` is filled with the visited frames, root first — its reverse
// is the affected ancestor chain [accepting_parent ... root].
DescentResult descend_to_accepting_frame(const setr::core::Tree &tree, std::size_t d_emb,
                                         const std::vector<float> &new_emb,
                                         std::vector<setr::core::NodeId> &descent_path) {
    descent_path.clear();
    setr::core::NodeId frame = tree.root();
    descent_path.push_back(frame);

    while (true) {
        const setr::core::Node &frame_node = tree.node(frame);

        // A leaf never takes children (the every-leaf-represented antichain invariant,
        // ADR-0002 §2) — the root of a maintenance tree must be an internal frame.
        if (frame_node.is_leaf) {
            malformed("insert_leaf: non-empty tree root is a leaf; expected an internal "
                      "frame to accept the new leaf");
        }
        require_own_embedding(frame_node, d_emb, "descent frame");

        const float delta_attach =
            marginal_attach_norm(tree, frame, new_emb, d_emb) - fidelity_norm(frame_node, d_emb);

        // Only INTERNAL children are valid descend targets.
        setr::core::NodeId best_child = frame;
        float best_delta = 0.0F;
        bool have_internal_child = false;
        for (const setr::core::NodeId child_id : frame_node.child_ids) {
            if (tree.node(child_id).is_leaf) {
                continue;
            }
            const setr::core::Node &child = tree.node(child_id);
            const float delta_child =
                marginal_attach_norm(tree, child_id, new_emb, d_emb) - fidelity_norm(child, d_emb);
            if (!have_internal_child || delta_child < best_delta) {
                best_delta = delta_child;
                best_child = child_id;
                have_internal_child = true;
            }
        }

        // S1 (STRICT): accept here unless some internal child strictly lowers the
        // cost. A frame ALWAYS accepts if no better internal child exists.
        if (!have_internal_child || !(best_delta < delta_attach)) {
            return DescentResult{frame};
        }

        // Cycle guard: in a malformed cyclic tree a child pointer could point back
        // onto the descent path; never re-visit a frame already being descended.
        for (const setr::core::NodeId on_path : descent_path) {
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

InsertResult insert_leaf(setr::core::Tree &tree, const setr::core::Embedder &embedder,
                         setr::core::TreeStore &store, std::string_view assertion_text,
                         InsertOptions options) {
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
    // first leaf's embedding — the honest zero-fidelity starting point.
    const bool was_empty = tree.empty();
    if (was_empty) {
        setr::core::Node root;
        root.text = "";
        root.is_leaf = false;
        root.own_embedding = leaf_embedding;
        const setr::core::NodeId root_id = static_cast<setr::core::NodeId>(next_free_id(tree));
        tree.add_node(std::move(root));
        tree.set_root(root_id);
    }

    // Choose the accepting frame (the root itself on a first insert). Record the
    // descent path root-first; its reverse is the affected ancestor chain.
    std::vector<setr::core::NodeId> descent_path;
    setr::core::NodeId accepting_parent = tree.root();
    if (!was_empty) {
        const DescentResult descent = descend_to_accepting_frame(tree, d_emb, emb, descent_path);
        accepting_parent = descent.frame;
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
    const setr::core::NodeId leaf_id = static_cast<setr::core::NodeId>(next_free_id(tree));
    tree.add_node(std::move(leaf));

    // Attach the new leaf as a direct child of the accepting internal frame.
    // Insert never creates internal nodes (only build does, ADR-0017 §7).
    tree.node(accepting_parent).child_ids.push_back(leaf_id);

    // Propagate fidelity/loss to the root (PD1) via the canonical WHOLE-TREE
    // recompute (core::compute_fidelity_loss), not a path-local recompute. The tree
    // is small and this is offline deterministic maintenance (never the 1000ms query
    // path), and reusing the single tested DP keeps exactly ONE copy of the
    // ADR-0003 §3-§4 recurrence — a maintain-side path-local copy would risk
    // diverging from the canonical form. Leaves stay 0/0 by the DP's definition.
    setr::core::compute_fidelity_loss(tree, d_emb);

    // The arena shape changed (a new leaf edge), so every node's subtree_depth is
    // stale; recompute it with the same canonical whole-tree pass. Depths are pure
    // structure (no embedder), so this second pass is cheap.
    setr::core::compute_subtree_depths(tree);

    // Persist the mutated tree (R2-a: the save happens inside insert_leaf).
    store.save_tree(tree);

    std::vector<setr::core::NodeId> affected_path(descent_path.rbegin(), descent_path.rend());
    return InsertResult{leaf_id, std::move(affected_path)};
}

}  // namespace setr::maintain
