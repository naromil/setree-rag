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

// The deterministic lower-middle median — sort ascending, take index (n-1)/2 (the
// LOWER of the two middles for an even count), the same convention as the flatten
// median in the maintainer state machine (maintenance_pass.cpp) and the RC4 gate
// (maintain_subtree.cpp). A branch-parent always has ≥ 1 internal child at this
// point in the descent (the leaf-parent/childless case returns earlier), but fail
// fast if the list is somehow empty.
float median(std::vector<float> values) {
    if (values.empty()) {
        malformed("insert_leaf: cohesion median of an empty child set");
    }
    std::sort(values.begin(), values.end());
    return values[(values.size() - 1) / 2];
}

// The outcome of one descent: the accepting frame.
struct DescentResult {
    core::NodeId frame = 0;
    bool gamma_failed{false};  // true when no existing branch is closer than the
                               // children's cohesion (ADR-0018 §2)
};

// One internal child of a descent frame with its leaf-centroid precomputed once —
// the same centroid feeds both the s_best selection and the cohesion median, so it
// is never computed twice per frame.
struct InternalChild {
    core::NodeId id;
    core::Embedding centroid;
};

// Top-down greedy descent (P2/D1, ADR-0018 §2) from the root. At each internal
// frame P the new fact's alignment with the internal children's leaf-centroids is
// compared against the children's cluster-intrinsic cohesion:
//   s_best    = max_i cos(new_emb, emb(C_i) + fid(C_i))   (C_i internal children)
//   cohesion  = median_i cos(emb(C_i) + fid(C_i), emb(P) + fid(P))
// If s_best < cohesion no existing branch is closer to the new fact than the
// children are to each other (as measured through P's centroid) → γ-fail
// (gamma_failed = true): the caller creates a new internal node under P.
// Otherwise descend into the best child (tie → lowest child_id). A leaf-parent (or
// a childless internal) has no internal child to descend into and always accepts.
// `descent_path` is filled with the visited frames, root first — its reverse is
// the affected ancestor chain [accepting_parent ... root].
DescentResult descend_to_accepting_frame(const setr::core::Tree &tree, std::size_t d_emb,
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
        // child's leaf-centroid ONCE — the same centroid feeds both the s_best
        // selection and the cohesion median below — and validate the stored state
        // it reads (the same checks leaf_centroid performs) so a corrupt internal
        // child is caught pre-mutation.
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
            return DescentResult{frame, false};
        }

        // Branch-parent: validate the leaf children too (mirror the accept branch)
        // so a corrupt leaf child of a branch-parent is caught pre-mutation, not
        // during the recompute — restoring the old marginal_attach_norm surface
        // for every child of every frame.
        for (const setr::core::NodeId child_id : frame_node.child_ids) {
            if (tree.node(child_id).is_leaf) {
                (void)leaf_centroid(tree, child_id, d_emb);
            }
        }

        // s_best (ADR-0018 §2): the internal child whose leaf-centroid is most
        // aligned with the new fact (tie → lowest child_id). Seeding the max with
        // `lowest()` makes the first child always win, matching the old first-wins
        // rule now that the empty case returns earlier.
        setr::core::NodeId best_child = frame;
        float best_similarity = std::numeric_limits<float>::lowest();
        for (const InternalChild &child : internal_children) {
            const float s = core::cosine_similarity(new_embedding, child.centroid);
            if (s > best_similarity || (s == best_similarity && child.id < best_child)) {
                best_similarity = s;
                best_child = child.id;
            }
        }

        // cohesion(P) (ADR-0018 §2): the cluster-intrinsic cohesion statistic — the
        // lower-middle median over the internal children of how aligned each child's
        // leaf-centroid is with the parent's own leaf-centroid. Replaces the old
        // s_parent comparison: γ-fail now fires only when the new fact is less
        // aligned with every child than the children are with each other (through
        // P's centroid). A zero parent centroid yields cohesion 0 automatically
        // (cosine_similarity's zero-denominator guard) — no special-casing.
        const core::Embedding parent_centroid = leaf_centroid(tree, frame, d_emb);
        std::vector<float> child_cohesions;
        child_cohesions.reserve(internal_children.size());
        for (const InternalChild &child : internal_children) {
            child_cohesions.push_back(core::cosine_similarity(child.centroid, parent_centroid));
        }
        const float cohesion = median(std::move(child_cohesions));

        // γ-fail: no existing branch is closer to the new fact than the children are
        // to each other (as measured through P's centroid).
        if (best_similarity < cohesion) {
            return DescentResult{frame, true};
        }

        // Single-child branch-parent (ADR-0018 §2, behavior change): when P has
        // exactly one internal child C₁, the DP identity
        //   emb(P) + fid(P) == emb(C₁) + fid(C₁)
        // (fid(P) = emb(C₁) − emb(P) + fid(C₁) with one child) makes
        // cohesion(P) = cos(C₁, P) = 1.0, so γ-fail fires for any fact with
        // s_best < 1.0 (i.e. almost always) — a single-child branch-parent now
        // creates a new internal sibling instead of always descending.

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
    // first leaf's embedding — the honest zero-fidelity starting point. The root's
    // text is the first assertion's text (NOT empty): an empty text with a non-empty
    // embedding would make retrieval select the root yet render it invisible.
    const bool was_empty = tree.empty();
    if (was_empty) {
        setr::core::Node root;
        root.text = std::string(assertion_text);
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
    bool gamma_failed = false;
    if (!was_empty) {
        const DescentResult descent = descend_to_accepting_frame(tree, d_emb, emb, descent_path);
        accepting_parent = descent.frame;
        gamma_failed = descent.gamma_failed;
    }
    if (descent_path.empty()) {
        descent_path.push_back(accepting_parent);
    }

    // γ-fail (ADR-0018 §3): no existing branch under `accepting_parent` is closer
    // to the new fact than the parent's own leaf-centroid — create a new internal
    // node N (the triggering assertion's text, the assertion's embedding, honest
    // zero fidelity/loss) and make it the accepting parent. N carries the
    // triggering assertion's text (NOT empty: an empty text with a non-empty
    // embedding would make retrieval select N yet render it invisible). N is
    // carried (hidden from retrieval output) only while ALL its children are
    // selected; otherwise it is visible with its real text.
    if (gamma_failed) {
        setr::core::Node internal;
        internal.text = std::string(assertion_text);
        internal.is_leaf = false;
        internal.own_embedding = leaf_embedding;
        internal.fidelity = std::vector<float>(d_emb, 0.0F);
        internal.loss = 0.0F;
        const setr::core::NodeId internal_id = static_cast<setr::core::NodeId>(next_free_id(tree));
        tree.add_node(std::move(internal));
        tree.node(accepting_parent).child_ids.push_back(internal_id);
        accepting_parent = internal_id;
        descent_path.push_back(internal_id);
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

    return InsertResult{leaf_id, std::move(affected_path)};
}

}  // namespace setr::maintain
