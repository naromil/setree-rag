#include "setr/maintain/insert_leaf.hpp"

#include <cctype>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "setr/core/embedding.hpp"
#include "setr/core/fidelity.hpp"
#include "setr/maintain/maintenance_pass.hpp"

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

// The leaf-centroid of a node's subtree: emb(id) + fid(id) — the same quantity the
// retrieval capability score's directional term uses (ADR-0017 §3) and the Descent
// Rule's comparison point (ADR-0018 §2). Validates the stored state the sum reads
// (own_embedding presence + dim, fidelity dim) — the pre-mutation fail-fast
// surface for every node the descent touches.
core::Embedding leaf_centroid(const core::Tree &tree, core::NodeId id, std::size_t d_emb) {
    const core::Node &node = tree.node(id);
    require_own_embedding(node, d_emb, "leaf-centroid node");
    if (node.fidelity.size() != d_emb) {
        malformed(std::string("insert_leaf: leaf-centroid node id=") + std::to_string(id) +
                  " has no computed fidelity of dimension d_emb=" + std::to_string(d_emb) +
                  " (got " + std::to_string(node.fidelity.size()) + ")");
    }
    std::vector<float> sum(d_emb, 0.0F);
    for (std::size_t k = 0; k < d_emb; ++k) {
        sum[k] = node.own_embedding.values[k] + node.fidelity[k];
    }
    return core::Embedding{std::move(sum)};
}

// One internal child of a descent frame with its leaf-centroid precomputed once —
// the centroid feeds the C_best selection, so it is never computed twice per frame.
struct InternalChild {
    core::NodeId id;
    core::Embedding centroid;
};

// Top-down greedy descent (P2/D1, ADR-0018 §2, amended: no cohesion stop rule)
// from the root. At each internal frame P the new fact descends into the internal
// child whose leaf-centroid is most aligned with it:
//   C_best = argmax_i cos(new_emb, emb(C_i) + fid(C_i))   (C_i internal children,
//                                                           tie → lowest child_id)
// The descent repeats until P is a leaf-parent (or a childless internal), which
// always accepts. Insert NEVER creates internal nodes — branch creation is
// maintenance's sole authority (Leiden re-clustering), so there is no γ-fail and
// no cohesion computation. `descent_path` is filled with the visited frames, root
// first — its reverse is the affected ancestor chain [accepting_parent ... root].
core::NodeId descend_to_leaf_parent(const setr::core::Tree &tree, std::size_t d_emb,
                                    const std::vector<float> &new_emb,
                                    std::vector<setr::core::NodeId> &descent_path) {
    descent_path.clear();
    const core::Embedding new_embedding{new_emb};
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

        // Only INTERNAL children are valid descend targets. Compute each internal
        // child's leaf-centroid ONCE for the C_best selection and validate the
        // stored state it reads (the same checks leaf_centroid performs) so a
        // corrupt internal child is caught pre-mutation.
        std::vector<InternalChild> internal_children;
        internal_children.reserve(frame_node.child_ids.size());
        for (const setr::core::NodeId child_id : frame_node.child_ids) {
            if (tree.node(child_id).is_leaf) {
                continue;
            }
            internal_children.push_back(
                InternalChild{child_id, leaf_centroid(tree, child_id, d_emb)});
        }

        // No internal child (leaf-parent or childless): accept here. Validate the
        // leaf children and the frame's fidelity — the same stored-state checks
        // leaf_centroid performs — so a corrupt leaf child is caught BEFORE any
        // mutation (N1).
        if (internal_children.empty()) {
            for (const setr::core::NodeId child_id : frame_node.child_ids) {
                (void)leaf_centroid(tree, child_id, d_emb);
            }
            (void)leaf_centroid(tree, frame, d_emb);
            return frame;
        }

        // Branch-parent: validate the leaf children too (mirror the accept branch)
        // so a corrupt leaf child of a branch-parent is caught pre-mutation, not
        // during the recompute.
        for (const setr::core::NodeId child_id : frame_node.child_ids) {
            if (tree.node(child_id).is_leaf) {
                (void)leaf_centroid(tree, child_id, d_emb);
            }
        }

        // C_best (ADR-0018 §2, amended): the internal child whose leaf-centroid is
        // most aligned with the new fact (tie → lowest child_id). Seeding the max
        // with `lowest()` makes the first child always win, matching the old
        // first-wins rule now that the empty case returns earlier.
        setr::core::NodeId best_child = frame;
        float best_similarity = std::numeric_limits<float>::lowest();
        for (const InternalChild &child : internal_children) {
            const float s = core::cosine_similarity(new_embedding, child.centroid);
            if (s > best_similarity || (s == best_similarity && child.id < best_child)) {
                best_similarity = s;
                best_child = child.id;
            }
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

    // Choose the accepting frame (the root itself on a first insert). Record the
    // descent path root-first; its reverse is the affected ancestor chain.
    std::vector<setr::core::NodeId> descent_path;
    setr::core::NodeId accepting_parent = tree.root();
    if (!was_empty) {
        accepting_parent = descend_to_leaf_parent(tree, d_emb, emb, descent_path);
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

    // Attach the new leaf as a direct child of the accepting internal frame.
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
    // have thrown). Inherent to ADR-0018 §7. On-path leaf children (children of
    // frames on the affected chain) ARE still validated pre-mutation via the
    // descent — both the accept branch and the branch-parent path.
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

    // Mutation-driven calibration (ADR-0006 §1/§2a): refresh the baselines over
    // the mutated tree and persist them. The return value is discarded — the
    // store write is the point; callers reload from the store.
    (void)refresh_baselines(tree, store, core::Calibration{});

    return InsertResult{leaf_id, std::move(affected_path)};
}

}  // namespace setr::maintain
