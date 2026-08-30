#include "setr/maintain/cluster_hierarchy.hpp"

#include "setr/core/embedding.hpp"
#include "setr/core/fidelity.hpp"
#include "setr/maintain/clustering.hpp"
#include "setr/maintain/leiden.hpp"
#include <algorithm>
#include <cassert>
#include <cstddef>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace setr::maintain {

namespace {

using setr::core::Embedding;
using setr::core::Node;
using setr::core::NodeId;
using setr::core::Tree;

// The outcome of creating one internal node: its arena id plus its LLM-free
// centroid (the mean of its children's centroids), which seeds the next level's
// clustering. The centroid is deliberately NOT stored on the node — it is
// derived (emb + fid, ADR-0003) — so it is returned to the caller instead.
struct ParentResult {
    NodeId id;
    Embedding centroid;
};

// single global pass after the hierarchy is built. The node's subtree_depth is
// set at creation (1 + max child depth), so no whole-tree compute_subtree_depths
// pass is needed in the maintenance path (ADR-0023 structural-gap closure). The
// node is NOT made the arena's root: the primitive builds the hierarchy and
// returns the root id in ClusterHierarchyResult.root without mutating the
// arena's root (the arena needs no root during the loop — the loop only reads
// nodes and appends new ones); the caller re-roots at convergence.
ParentResult create_parent(Tree &tree, std::vector<NodeId> child_ids,
                           const std::vector<Embedding> &child_centroids) {
    std::vector<Embedding> child_embs;
    child_embs.reserve(child_ids.size());
    std::uint32_t max_child_depth = 0;
    for (const NodeId child_id : child_ids) {
        child_embs.push_back(tree.node(child_id).own_embedding);
        max_child_depth = std::max(max_child_depth, tree.node(child_id).subtree_depth);
    }
    Node parent;
    parent.text = "";
    parent.is_leaf = false;
    parent.own_embedding = setr::core::mean_embedding(child_embs);
    parent.child_ids = std::move(child_ids);
    parent.subtree_depth = max_child_depth + 1;
    const NodeId parent_id = tree.add_node(std::move(parent));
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
NodeId create_wrapper(Tree &tree, NodeId leaf_id, std::size_t d_emb) {
    const Node &leaf = tree.node(leaf_id);
    Node wrapper;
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
bool mixes_leaves_and_internals(const Tree &tree, const std::vector<NodeId> &ids) {
    bool has_leaf = false;
    bool has_internal = false;
    for (const NodeId id : ids) {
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
std::pair<std::vector<NodeId>, std::vector<Embedding>>
wrap_leaf_members(Tree &tree, const std::vector<NodeId> &ids,
                  const std::vector<Embedding> &member_centroids, std::size_t d_emb) {
    if (ids.size() != member_centroids.size()) {
        throw std::logic_error("cluster_hierarchy: wrap_leaf_members ids/centroids size mismatch");
    }
    std::vector<NodeId> wrapped;
    std::vector<Embedding> wrapped_centroids;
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

}  // namespace

ClusterHierarchyResult cluster_hierarchy(Tree &tree, std::vector<NodeId> members,
                                         std::vector<Embedding> member_centroids, float resolution,
                                         std::size_t k_neighbors, std::size_t d_emb) {
    // Guard clauses, before any tree mutation.
    if (resolution <= 0.0F) {
        throw std::invalid_argument("cluster_hierarchy: resolution must be > 0");
    }
    if (k_neighbors == 0) {
        throw std::invalid_argument("cluster_hierarchy: k_neighbors must be >= 1");
    }
    if (members.empty()) {
        throw std::logic_error("cluster_hierarchy: members must be non-empty");
    }
    if (member_centroids.size() != members.size()) {
        throw std::logic_error(
            "cluster_hierarchy: member_centroids.size() must equal members.size()");
    }
    if (d_emb == 0) {
        throw std::logic_error("cluster_hierarchy: d_emb must be positive");
    }
    const std::size_t dim = member_centroids.front().values.size();
    if (dim == 0) {
        throw std::logic_error("cluster_hierarchy: member centroids must be non-empty");
    }
    for (const Embedding &e : member_centroids) {
        if (e.values.size() != dim) {
            throw std::logic_error(
                "cluster_hierarchy: member centroid dimension " + std::to_string(e.values.size()) +
                " disagrees with the first member's dimension " + std::to_string(dim));
        }
    }

    // Input guard: every member must be a LEAF. The all-leaf flat loop below is
    // the only surviving path; an internal input member is rejected.
    for (const NodeId member : members) {
        if (!tree.node(member).is_leaf) {
            throw std::invalid_argument(
                "cluster_hierarchy: internal input members are not supported "
                "(endpoint path removed)");
        }
    }
    // Unconditional scope: the guard above guarantees an all-leaf member list;
    // this body is the all-leaf flat path, unchanged.
    {
        // The current level's nodes and their centroids; levels[0] = the input
        // members. `levels` records every level of the hierarchy for the caller's
        // deferred summarization pass.
        constexpr std::size_t kMaxLevels = 16;
        std::vector<NodeId> current = std::move(members);
        std::vector<Embedding> centroids = std::move(member_centroids);
        std::vector<std::vector<NodeId>> levels;
        levels.reserve(kMaxLevels + 1);
        levels.push_back(current);
        // Per-level clustering oracle (ADR-0023 Decision 4 / structural-gap
        // closure): the exact kNN graph used at each loop level, the final dense
        // partition after natural_subcluster, the pre-natural_subcluster Leiden
        // partition, the current member list, the parents materialized at the
        // level (new_nodes), and the clustering centroids of the level's members.
        // The i-th record aligns with the level clustered at loop iteration i; the
        // final root level (a single node) gets an empty graph, the trivial {0}
        // partitions, member list {root}, parents {root}, and the root's centroid.
        std::vector<Graph> per_level_graphs;
        std::vector<std::vector<std::size_t>> per_level_partitions;
        std::vector<std::vector<std::size_t>> per_level_leiden;
        std::vector<std::vector<NodeId>> per_level_members;
        std::vector<std::vector<NodeId>> per_level_parents;
        std::vector<std::vector<Embedding>> per_level_centroids;
        per_level_graphs.reserve(kMaxLevels + 1);
        per_level_partitions.reserve(kMaxLevels + 1);
        per_level_leiden.reserve(kMaxLevels + 1);
        per_level_members.reserve(kMaxLevels + 1);
        per_level_parents.reserve(kMaxLevels + 1);
        per_level_centroids.reserve(kMaxLevels + 1);
        per_level_members.push_back(current);
        per_level_centroids.push_back(centroids);

        // Cluster loop, hard-capped at 16 levels. Clustering runs over the LLM-free
        // centroids; NO summarization happens here — every internal node is created
        // with a placeholder text and birth embedding, and all summarization is
        // deferred to a single global pass after the hierarchy is built.
        NodeId root = 0;
        // Written on every break path; read only by the loop-exhaustion assert
        // (compiled out under NDEBUG), hence [[maybe_unused]].
        [[maybe_unused]] bool built = false;
        for (std::size_t level = 0; level < kMaxLevels; ++level) {
            const std::size_t node_count = current.size();

            // a. Exact-kNN + Leiden + natural sub-clustering over the level's
            // centroids. The incremental path owns G1 patching; this primitive is
            // always unseeded (ADR-0023 structural-gap closure).
            const Graph graph = knn_graph(centroids, k_neighbors);
            std::vector<std::size_t> part = leiden_communities(graph, resolution);
            const std::vector<std::size_t> leiden_part = part;
            part = natural_subcluster(part, centroids, resolution);
            const std::size_t community_count =
                part.empty() ? 0 : *std::max_element(part.begin(), part.end()) + 1;
            per_level_graphs.push_back(graph);
            per_level_partitions.push_back(part);
            per_level_leiden.push_back(leiden_part);
            // per_level_members[level] / per_level_centroids[level] were pushed at
            // the end of the previous iteration (or before the loop for level 0).

            // e. Degenerate guard: no progress (the community count did not decrease
            // vs the previous level's node count) OR the level cap is reached — a
            // final root over ALL current nodes (no summarize; the deferred pass
            // handles it), then stop. If the current nodes mix leaves and internals
            // (e.g. two clusters plus one isolated leaf), the leaf members are
            // wrapped first so the root's children stay homogeneous (Layer
            // Invariant, ADR-0018 §1).
            const bool no_progress = community_count >= node_count;
            const bool cap_reached = level + 1 == kMaxLevels;
            if (no_progress || cap_reached) {
                std::vector<NodeId> root_children = current;
                std::vector<Embedding> root_child_centroids = centroids;
                if (mixes_leaves_and_internals(tree, root_children)) {
                    auto [wrapped, wrapped_centroids] =
                        wrap_leaf_members(tree, root_children, root_child_centroids, d_emb);
                    root_children = std::move(wrapped);
                    root_child_centroids = std::move(wrapped_centroids);
                }
                ParentResult parent =
                    create_parent(tree, std::move(root_children), root_child_centroids);
                root = parent.id;
                levels.push_back({parent.id});
                // The final root level is a single node: one community, no
                // kNN graph was computed for it. The guard-created root is the
                // parent of every member of this level, so the level's parent_ids
                // record is {root} per community (derived by the caller from
                // per_level_members[level+1] = {root}).
                per_level_graphs.push_back({});
                per_level_partitions.push_back({0});
                per_level_leiden.push_back({0});
                per_level_members.push_back({parent.id});
                // The guard iteration materialized no new_nodes list: its parent
                // record is empty; the final root-level entry is {root}.
                per_level_parents.push_back({});
                per_level_parents.push_back({parent.id});
                per_level_centroids.push_back({parent.centroid});
                built = true;
                break;
            }

            // b. One internal node per community of size >= 2 (ascending id): the
            // child lists and birth mean embeddings are computed exactly as before,
            // but no summarization runs here — the node's centroid (mean of its
            // children's centroids) is returned to seed the next level's clustering.
            // c. Singleton communities create NO parent: the member is carried
            // forward to the next level's Leiden.
            std::vector<NodeId> new_nodes;
            std::vector<Embedding> new_centroids;
            std::vector<NodeId> carried;
            std::vector<Embedding> carried_centroids;
            new_nodes.reserve(community_count);
            new_centroids.reserve(community_count);
            for (std::size_t c = 0; c < community_count; ++c) {
                std::vector<NodeId> child_ids;
                std::vector<Embedding> child_centroids;
                for (std::size_t i = 0; i < node_count; ++i) {
                    if (part[i] == c) {
                        child_ids.push_back(current[i]);
                        child_centroids.push_back(centroids[i]);
                    }
                }
                if (child_ids.size() == 1) {
                    carried.push_back(child_ids.front());
                    carried_centroids.push_back(child_centroids.front());
                    continue;
                }
                // Defensive-only: a mixed community is not expected in practice (a
                // carried singleton's Leiden merge gains tend to be <= 0) but is
                // not provably impossible — the wrap preserves the Layer Invariant
                // (ADR-0018 §1) if it ever occurs.
                if (mixes_leaves_and_internals(tree, child_ids)) {
                    auto [wrapped, wrapped_centroids] =
                        wrap_leaf_members(tree, child_ids, child_centroids, d_emb);
                    child_ids = std::move(wrapped);
                    child_centroids = std::move(wrapped_centroids);
                }
                ParentResult parent = create_parent(tree, std::move(child_ids), child_centroids);
                new_nodes.push_back(parent.id);
                new_centroids.push_back(std::move(parent.centroid));
            }
            // new_nodes is never empty here: the degenerate guard above fired on
            // community_count >= node_count, so community_count < node_count implies
            // at least one community has >= 2 members (a parent each).
            levels.push_back(new_nodes);
            per_level_parents.push_back(new_nodes);

            // d. 1 community -> that node is the root (community_count counts
            // singletons, so == 1 means no singletons were carried).
            if (community_count == 1) {
                root = new_nodes.front();
                // The final root level (the single root node) is one
                // community; no kNN graph was computed for it.
                per_level_graphs.push_back({});
                per_level_partitions.push_back({0});
                per_level_leiden.push_back({0});
                per_level_members.push_back({root});
                per_level_parents.push_back({root});
                per_level_centroids.push_back({new_centroids.front()});
                built = true;
                break;
            }
            // d. > 1 communities -> descend one level: the new parents (ascending
            // community id) followed by the carried singletons (ascending vertex
            // order), with their centroids.
            current = std::move(new_nodes);
            centroids = std::move(new_centroids);
            current.insert(current.end(), carried.begin(), carried.end());
            centroids.insert(centroids.end(), carried_centroids.begin(), carried_centroids.end());
            per_level_members.push_back(current);
            per_level_centroids.push_back(centroids);
        }
        // The loop always breaks (convergence, the degenerate guard, or the cap
        // guard); failing to do so is unreachable — cap_reached guarantees built.
        assert(built && "cluster_hierarchy: clustering loop exhausted its level cap");
        return ClusterHierarchyResult{root,
                                      std::move(levels),
                                      std::move(per_level_graphs),
                                      std::move(per_level_partitions),
                                      std::move(per_level_leiden),
                                      std::move(per_level_members),
                                      std::move(per_level_parents),
                                      std::move(per_level_centroids)};
    }
}

}  // namespace setr::maintain
