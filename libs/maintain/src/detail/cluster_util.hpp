// Internal shared helpers for the clustering/materialization paths. This
// header is src-local (NOT installed): only libs/maintain TUs and the maintain
// tests include it. It exists so the full-build primitive (cluster_hierarchy)
// and the incremental rebuild (incremental_rebuild) materialize parents and
// wrappers with ONE copy of the code — the rebuild must mirror the build's
// materialization exactly (ADR-0023 bit-exact parity), which copy-paste
// between the two TUs used to enforce by convention.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "setr/core/embedding.hpp"
#include "setr/core/faithfulness.hpp"
#include "setr/core/tree.hpp"
#include "setr/core/tree_node.hpp"
#include "setr/maintain/leiden.hpp"

namespace setr::maintain::detail {

// ---------------------------------------------------------------------------
// Parent / wrapper materialization (cluster_hierarchy and incremental_rebuild
// share these — the rebuild mirrors the build exactly).
// ---------------------------------------------------------------------------

// The outcome of creating one internal node: its arena id plus its LLM-free
// centroid (the mean of its children's centroids), which seeds the next level's
// clustering. The centroid is deliberately NOT stored on the node — it is
// derived (emb + fid, ADR-0003) — so it is returned to the caller instead.
struct ParentResult {
    setr::core::NodeId id;
    setr::core::Embedding centroid;
};

// Create one internal node over `child_ids`: birth own_embedding = mean of the
// children's own_embeddings, text "" (NO summarization here), centroid = mean
// of the children's centroids, subtree_depth set at creation (1 + max child
// depth) so no whole-tree compute_subtree_depths pass is needed in the
// maintenance path (ADR-0023 structural-gap closure). The node is NOT made the
// arena's root (the caller re-roots at convergence).
inline ParentResult create_parent(setr::core::Tree &tree, std::vector<setr::core::NodeId> child_ids,
                                  const std::vector<setr::core::Embedding> &child_centroids) {
    std::vector<setr::core::Embedding> child_embs;
    child_embs.reserve(child_ids.size());
    std::uint32_t max_child_depth = 0;
    for (const setr::core::NodeId child_id : child_ids) {
        child_embs.push_back(tree.node(child_id).own_embedding);
        max_child_depth = std::max(max_child_depth, tree.node(child_id).subtree_depth);
    }
    setr::core::Node parent;
    parent.text = "";
    parent.is_leaf = false;
    parent.own_embedding = setr::core::mean_embedding(child_embs);
    parent.child_ids = std::move(child_ids);
    parent.subtree_depth = max_child_depth + 1;
    const setr::core::NodeId parent_id = tree.add_node(std::move(parent));
    return ParentResult{parent_id, setr::core::mean_embedding(child_centroids)};
}

// Create a 1-child internal wrapper over a carried-forward singleton LEAF so a
// branch-parent's children stay homogeneous (Layer Invariant, ADR-0018 §1).
// The wrapper carries the leaf's text and embedding (coverage preserved; the
// duplicate-text window is permanent by design, ADR-0020) and a zero fidelity
// (summarize_draft reads every child's fidelity before the parent's commit
// computes it). NO summarization ever runs on a wrapper — it is never added to
// `levels`. The wrapper's centroid equals the leaf's centroid, so clustering
// is unaffected. Its subtree_depth is set at creation (1 + the leaf's 0).
inline setr::core::NodeId create_wrapper(setr::core::Tree &tree, setr::core::NodeId leaf_id,
                                         std::size_t d_emb) {
    const setr::core::Node &leaf = tree.node(leaf_id);
    setr::core::Node wrapper;
    wrapper.text = leaf.text;
    wrapper.is_leaf = false;
    wrapper.own_embedding = leaf.own_embedding;
    wrapper.fidelity = std::vector<float>(d_emb, 0.0F);
    wrapper.child_ids = {leaf_id};
    wrapper.subtree_depth = leaf.subtree_depth + 1;
    return tree.add_node(std::move(wrapper));
}

// True when `ids` mixes leaf and internal nodes (a branch-parent's children
// must be homogeneous — Layer Invariant, ADR-0018 §1).
inline bool mixes_leaves_and_internals(const setr::core::Tree &tree,
                                       const std::vector<setr::core::NodeId> &ids) {
    bool has_leaf = false;
    bool has_internal = false;
    for (const setr::core::NodeId id : ids) {
        if (tree.node(id).is_leaf) {
            has_leaf = true;
        } else {
            has_internal = true;
        }
    }
    return has_leaf && has_internal;
}

// Wrap every leaf member of `ids` via create_wrapper, then return the members
// in `ids` order with each leaf replaced by its wrapper in place — the child
// list of a parent over a mixed set, homogeneous by construction (all internal;
// leaves never appear — Layer Invariant, ADR-0018 §1). Wrappers are created in
// `ids` order, so their arena ids ascend. `ids` is `current` order (new parents
// ascending, then carried singletons ascending), not globally ascending.
// `caller` prefixes the size-mismatch error so each call site keeps its
// historical message.
inline std::pair<std::vector<setr::core::NodeId>, std::vector<setr::core::Embedding>>
wrap_leaf_members(setr::core::Tree &tree, const std::vector<setr::core::NodeId> &ids,
                  const std::vector<setr::core::Embedding> &member_centroids, std::size_t d_emb,
                  const char *caller) {
    if (ids.size() != member_centroids.size()) {
        throw std::logic_error(std::string(caller) + ": wrap_leaf_members ids/centroids mismatch");
    }
    std::vector<setr::core::NodeId> wrapped;
    std::vector<setr::core::Embedding> wrapped_centroids;
    wrapped.reserve(ids.size());
    wrapped_centroids.reserve(ids.size());
    for (std::size_t i = 0; i < ids.size(); ++i) {
        if (tree.node(ids[i]).is_leaf) {
            wrapped.push_back(create_wrapper(tree, ids[i], d_emb));
        } else {
            wrapped.push_back(ids[i]);
        }
        wrapped_centroids.push_back(member_centroids[i]);
    }
    return {std::move(wrapped), std::move(wrapped_centroids)};
}

// ---------------------------------------------------------------------------
// Faithfulness-gated reuse (ADR-0023 Decision 6). Shared with the
// incremental-rebuild tests so the gate the tests exercise is the gate the
// production path runs.
// ---------------------------------------------------------------------------

// Returns the faith value or nullopt if unknown (empty candidate embedding,
// dimension mismatch, or a degenerate centroid with norm < 1e-6).
inline std::optional<int> faith_of_candidate(const setr::core::Embedding &cand_emb,
                                             const setr::core::Embedding &centroid_new) {
    if (cand_emb.values.empty()) {
        return std::nullopt;
    }
    // Faithfulness is cos(cand_emb, centroid_new); compute_faithfulness expects
    // (emb, fidelity) where centroid = emb + fidelity, so fidelity =
    // centroid_new - cand_emb.
    if (cand_emb.values.size() != centroid_new.values.size()) {
        return std::nullopt;
    }
    std::vector<float> fid(centroid_new.values.size());
    for (std::size_t i = 0; i < fid.size(); ++i) {
        fid[i] = centroid_new.values[i] - cand_emb.values[i];
    }
    // Norm of centroid_new < eps => unknown.
    double norm2 = 0;
    for (float v : centroid_new.values)
        norm2 += static_cast<double>(v) * v;
    if (std::sqrt(norm2) < 1e-6) {
        return std::nullopt;
    }
    return setr::core::compute_faithfulness(cand_emb, fid);
}

// ---------------------------------------------------------------------------
// Exact kNN cosine machinery shared by knn_graph (clustering.cpp) and
// patch_knn_graph (incremental_rebuild.cpp). The float operation ORDER here is
// load-bearing: the G1 patch must be bit-identical to the full recompute
// (ADR-0023, pinned by run_patch_parity) — do not reorder or "simplify".
// ---------------------------------------------------------------------------

// Precomputed L2 norms + no-copy cosine over a fixed embedding set (PERF 7):
// cosine = dot/(norm_i*norm_j) computed in double without materializing unit
// vectors and without an n×n similarity matrix.
class CosineEngine {
  public:
    explicit CosineEngine(const std::vector<setr::core::Embedding> &embeddings)
        : embeddings_(embeddings) {
        norms_.reserve(embeddings.size());
        for (const auto &e : embeddings) {
            norms_.push_back(std::sqrt(static_cast<double>(e.norm_squared())));
        }
    }

    std::size_t size() const { return embeddings_.size(); }

    float cosine(std::size_t a, std::size_t b) const {
        const double denom = norms_[a] * norms_[b];
        if (denom <= std::numeric_limits<float>::epsilon()) {
            return 0.0F;
        }
        double dot = 0.0;
        const auto &av = embeddings_[a].values;
        const auto &bv = embeddings_[b].values;
        for (std::size_t d = 0; d < av.size(); ++d) {
            dot += static_cast<double>(av[d]) * static_cast<double>(bv[d]);
        }
        return static_cast<float>(dot / denom);
    }

  private:
    const std::vector<setr::core::Embedding> &embeddings_;
    std::vector<double> norms_;
};

// Top-k candidate ordering: (similarity desc, ascending id) — identical in
// knn_graph and the patch.
inline bool similarity_pair_cmp(const std::pair<float, std::size_t> &a,
                                const std::pair<float, std::size_t> &b) {
    if (a.first != b.first) {
        return a.first > b.first;
    }
    return a.second < b.second;
}

// Collect the positive-similarity candidates of `i` over all other vertices —
// the exact loop body of knn_graph's non-complete path and the patch's dirty /
// clean-recompute paths. Negative similarities are NOT edges anywhere in the
// pipeline (clamped to 0).
inline void collect_similarity_candidates(std::size_t i, const CosineEngine &engine,
                                          std::vector<std::pair<float, std::size_t>> &candidates) {
    candidates.clear();
    for (std::size_t j = 0; j < engine.size(); ++j) {
        if (j == i) {
            continue;
        }
        const float s = engine.cosine(i, j);
        if (s > 0.0F) {
            candidates.emplace_back(s, j);
        }
    }
}

// Sort candidates (sim desc, id asc) and add the top `k` as undirected
// (min,max) pairs to edge_set. An empty candidate list is a no-op — the same
// guard as the original loops.
inline void emit_top_k(std::vector<std::pair<float, std::size_t>> &candidates, std::size_t k,
                       std::size_t self,
                       std::vector<std::pair<std::size_t, std::size_t>> &edge_set) {
    if (candidates.empty()) {
        return;
    }
    const std::size_t take = std::min(k, candidates.size());
    std::sort(candidates.begin(), candidates.end(), similarity_pair_cmp);
    for (std::size_t t = 0; t < take; ++t) {
        const std::size_t j = candidates[t].second;
        edge_set.emplace_back(std::min(self, j), std::max(self, j));
    }
}

// Sort + dedupe the undirected edge set, then materialize the symmetric
// adjacency with re-computed cosine weights, each list sorted by ascending
// destination — the exact tail of knn_graph and patch_knn_graph.
inline void finalize_edges(setr::maintain::Graph &graph,
                           std::vector<std::pair<std::size_t, std::size_t>> &edge_set,
                           const CosineEngine &engine) {
    std::sort(edge_set.begin(), edge_set.end());
    edge_set.erase(std::unique(edge_set.begin(), edge_set.end()), edge_set.end());
    for (const auto &edge : edge_set) {
        const float w = engine.cosine(edge.first, edge.second);
        graph.adj[edge.first].push_back(setr::maintain::GraphEdge{edge.second, w});
        graph.adj[edge.second].push_back(setr::maintain::GraphEdge{edge.first, w});
    }
    for (std::vector<setr::maintain::GraphEdge> &list : graph.adj) {
        std::sort(list.begin(), list.end(),
                  [](const setr::maintain::GraphEdge &a, const setr::maintain::GraphEdge &b) {
                      return a.to < b.to;
                  });
    }
}

// Fail fast at the boundary: every embedding must be a non-empty vector and all
// must share one dimension, so a cosine comparison is never meaningless.
inline void require_same_dimensions(const std::vector<setr::core::Embedding> &embeddings,
                                    const char *caller) {
    if (embeddings.empty()) {
        return;
    }
    const std::size_t dim = embeddings.front().values.size();
    if (dim == 0) {
        throw std::invalid_argument(std::string(caller) +
                                    ": embeddings must be non-empty vectors (got dimension 0)");
    }
    for (std::size_t i = 1; i < embeddings.size(); ++i) {
        if (embeddings[i].values.size() != dim) {
            throw std::invalid_argument(
                std::string(caller) + ": embedding " + std::to_string(i) + " has dimension " +
                std::to_string(embeddings[i].values.size()) +
                " but the first embedding has dimension " + std::to_string(dim));
        }
    }
}

// ---------------------------------------------------------------------------
// Dense piece renumbering — the shared tail of natural_subcluster (clustering
// .cpp) and natural_subcluster_incremental (incremental_rebuild.cpp). NOT the
// same shape as leiden's renumber (which operates on a partition with gaps).
// ---------------------------------------------------------------------------

// Dense renumbering ordered by each piece's lowest member id. Deterministic:
// piece order is by front().
inline std::vector<std::size_t> renumber_pieces(const std::vector<std::vector<std::size_t>> &pieces,
                                                std::size_t n) {
    std::vector<std::size_t> order(pieces.size());
    for (std::size_t i = 0; i < order.size(); ++i) {
        order[i] = i;
    }
    std::sort(order.begin(), order.end(),
              [&](std::size_t a, std::size_t b) { return pieces[a].front() < pieces[b].front(); });
    std::vector<std::size_t> out(n);
    for (std::size_t i = 0; i < order.size(); ++i) {
        for (const std::size_t v : pieces[order[i]]) {
            out[v] = i;
        }
    }
    return out;
}

}  // namespace setr::maintain::detail
