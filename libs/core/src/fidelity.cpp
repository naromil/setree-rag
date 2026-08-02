#include "tree_rag/core/fidelity.hpp"

#include <cmath>
#include <functional>
#include <stdexcept>

namespace tree_rag::core {
namespace {

// Post-order (children-before-parent) DP over the arena starting at `id`.
void dp_walk(Tree& tree, NodeId id, std::size_t d_emb, const EmbedNodeFn& embed_node) {
    Node& node = tree.node(id);

    // Leaves are their own representative: zero fidelity and zero loss by definition.
    if (node.is_leaf) {
        node.fidelity = std::vector<float>(d_emb, 0.0F);
        node.loss = 0.0F;
        return;
    }

    const std::vector<NodeId> child_ids = tree.children(id);
    if (child_ids.empty()) {
        throw std::logic_error("compute_fidelity_loss: internal node has no children");
    }

    // Recurse into children first (post-order).
    for (NodeId child_id : child_ids) {
        dp_walk(tree, child_id, d_emb, embed_node);
    }

    const std::vector<Embedding>& stored = node.children_embeddings;
    const bool use_stored = (stored.size() == child_ids.size());

    std::vector<float> centroid(d_emb, 0.0F);
    float child_loss_sum = 0.0F;

    for (std::size_t i = 0; i < child_ids.size(); ++i) {
        const Node& child = tree.node(child_ids[i]);

        // Child's own embedding: prefer stored children_embeddings, else embed_node.
        const std::vector<float> child_emb =
            use_stored ? stored[i].values : embed_node(child);
        if (child_emb.size() != d_emb) {
            throw std::logic_error("compute_fidelity_loss: child embedding dimension mismatch");
        }

        for (std::size_t d = 0; d < d_emb; ++d) {
            centroid[d] += child_emb[d] + child.fidelity[d];
        }
        child_loss_sum += child.loss;
    }

    const float child_count = static_cast<float>(child_ids.size());
    for (std::size_t d = 0; d < d_emb; ++d) {
        centroid[d] /= child_count;
    }

    // Parent's own embedding emb(P) always comes from the caller-supplied hook.
    const std::vector<float> parent_emb = embed_node(node);
    if (parent_emb.size() != d_emb) {
        throw std::logic_error("compute_fidelity_loss: node embedding dimension mismatch");
    }

    // fidelity(P) = approx_leaves_centroid(P) - emb(P)
    std::vector<float> fidelity(d_emb, 0.0F);
    float fidelity_norm_sq = 0.0F;
    for (std::size_t d = 0; d < d_emb; ++d) {
        fidelity[d] = centroid[d] - parent_emb[d];
        fidelity_norm_sq += fidelity[d] * fidelity[d];
    }

    // loss(P) = ||fidelity(P)|| + mean_i loss(C_i)
    const float fidelity_norm = std::sqrt(fidelity_norm_sq);
    node.fidelity = std::move(fidelity);
    node.loss = fidelity_norm + child_loss_sum / child_count;
}

}  // namespace

void compute_fidelity_loss(Tree& tree, std::size_t d_emb, const EmbedNodeFn& embed_node) {
    if (!embed_node) {
        throw std::invalid_argument("compute_fidelity_loss: embed_node is required");
    }
    dp_walk(tree, tree.root(), d_emb, embed_node);
}

}  // namespace tree_rag::core
