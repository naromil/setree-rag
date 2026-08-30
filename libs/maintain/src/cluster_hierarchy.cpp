#include "setr/maintain/cluster_hierarchy.hpp"

#include "detail/cluster_util.hpp"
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

using namespace setr::maintain::detail;

using setr::core::Embedding;
using setr::core::Node;
using setr::core::NodeId;
using setr::core::Tree;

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
                    auto [wrapped, wrapped_centroids] = wrap_leaf_members(
                        tree, root_children, root_child_centroids, d_emb, "cluster_hierarchy");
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
                    auto [wrapped, wrapped_centroids] = wrap_leaf_members(
                        tree, child_ids, child_centroids, d_emb, "cluster_hierarchy");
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
