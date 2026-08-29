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

// COUPLING NOTE (C1): the two per-level loops below (~200 lines each) share
// the kNN → Leiden → subcluster → materialize → carry recipe but diverge
// only in forced groups / reproduction (endpoint-aware). Kept as two explicit
// loops — a single parameterized per-level step would couple the leaf-only
// path to endpoint reproduction and cohesion bookkeeping, harming readability
// for a marginal DRY win. The divergence caused BUG4; the fix is the
// level >= max_height gate in both loops (see ADR-0022).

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

// Create ONE internal node over `child_ids` (ascending): birth-embed it with the
// mean of the children's own_embeddings and compute its centroid as the mean of
// the children's centroids. NO summarization happens here — it is deferred to a
// single global pass after the hierarchy is built. The node is NOT made the
// arena's root: the primitive builds the hierarchy and returns the root id in
// ClusterHierarchyResult.root without mutating the arena's root (the arena needs
// no root during the loop — the loop only reads nodes and appends new ones); the
// caller re-roots at convergence.
ParentResult create_parent(Tree &tree, std::vector<NodeId> child_ids,
                           const std::vector<Embedding> &child_centroids) {
    std::vector<Embedding> child_embs;
    child_embs.reserve(child_ids.size());
    for (const NodeId child_id : child_ids) {
        child_embs.push_back(tree.node(child_id).own_embedding);
    }
    Node parent;
    parent.text = "";
    parent.is_leaf = false;
    parent.own_embedding = setr::core::mean_embedding(child_embs);
    parent.child_ids = std::move(child_ids);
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
// is unaffected.
NodeId create_wrapper(Tree &tree, NodeId leaf_id, std::size_t d_emb) {
    const Node &leaf = tree.node(leaf_id);
    Node wrapper;
    wrapper.text = leaf.text;
    wrapper.is_leaf = false;
    wrapper.own_embedding = leaf.own_embedding;
    wrapper.fidelity = std::vector<float>(d_emb, 0.0F);
    wrapper.child_ids = {leaf_id};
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

// Sum of the kNN edge weights among the members of `group` (current-level
// vertex indices, ascending) in `graph`. Each undirected edge is counted once
// (pairs a < b); a pair with no kNN edge (similarity <= 0 or not in the top-k)
// contributes 0. Deterministic: ascending pair order. This is the
// intra-community cohesion a reproduced parent adds to its carried self-weight
// (ADR-0022) — the current level's internal edges, which Leiden's aggregation
// would otherwise add at leiden.cpp:458.
float intra_community_edge_sum(const Graph &graph, const std::vector<std::size_t> &group) {
    float sum = 0.0F;
    for (std::size_t a = 0; a < group.size(); ++a) {
        const std::vector<GraphEdge> &adj = graph.adj[group[a]];
        for (std::size_t b = a + 1; b < group.size(); ++b) {
            const std::size_t target = group[b];
            // Adjacency is sorted by ascending destination id -> binary search.
            const auto it =
                std::lower_bound(adj.begin(), adj.end(), target,
                                 [](const GraphEdge &e, std::size_t t) { return e.to < t; });
            if (it != adj.end() && it->to == target) {
                sum += it->weight;
            }
        }
    }
    return sum;
}

// Height of the subtree rooted at `root`: the maximum number of edges from
// `root` down to a leaf. A leaf has height 0. Deterministic. Cycle-guarded.
std::size_t subtree_height(const Tree &tree, NodeId root);

// Every node id in the subtree rooted at `root` (including `root`), in
// ascending id order. Cycle-guarded (visited set).
std::vector<NodeId> collect_subtree_nodes(const Tree &tree, NodeId root);

// Per-endpoint-subtree descriptor (one per internal member).
// `nodes_by_height[h]` = the subtree's node ids whose height is exactly h,
// ascending. `height` = subtree_height(root).
struct EndpointSubtreeInfo {
    NodeId root;
    std::size_t height;
    std::vector<std::vector<NodeId>> nodes_by_height;
};

// Per-node info for every node in every endpoint subtree.
// `grouping_level` = the 1-based build-loop level at which this node groups
// into its parent = height(parent); 0 for the endpoint root (no parent).
struct EndpointNodeInfo {
    std::size_t grouping_level;
};

// The dissolved endpoint structure:
//   subtrees   — one EndpointSubtreeInfo per INTERNAL member, indexed in
//                ASCENDING endpoint-root-id order
//   node_info  — original node id -> EndpointNodeInfo, for EVERY node in every
//                endpoint subtree PLUS every leaf member (grouping_level 0)
//   leaves     — the dissolved leaf set: every leaf of every endpoint subtree
//                PLUS every leaf member, in ASCENDING node id order
//   max_height — max over subtrees of height; 0 when all members are leaves
struct EndpointStructure {
    std::vector<EndpointSubtreeInfo> subtrees;
    std::unordered_map<NodeId, EndpointNodeInfo> node_info;
    std::vector<NodeId> leaves;
    std::size_t max_height;
};

// A Leiden must-link forced group that reproduces one endpoint-subtree node P:
// `members` are the indices (into the current level's `current`) of P's children
// that group together to reproduce P. `parent` is the original P whose summary
// and fidelity the reproduced node inherits.
struct ReproductionGroup {
    NodeId parent;
    std::vector<std::size_t> members;
};

// A stack entry for the iterative post-order traversals below: the node being
// visited, its parent (itself for the subtree root), and whether we are
// re-entering after its children have been processed.
struct TraversalEntry {
    NodeId node;
    NodeId parent;
    bool entered;
};

// Compute, for every node in the subtree rooted at `root`, its height and its
// parent (the root's parent is itself). Cycle-guarded: a node already visited
// is never re-entered, so a cycle cannot loop forever. Deterministic.
std::pair<std::unordered_map<NodeId, std::size_t>, std::unordered_map<NodeId, NodeId>>
subtree_heights_and_parents(const Tree &tree, NodeId root) {
    std::unordered_map<NodeId, std::size_t> height;
    std::unordered_map<NodeId, NodeId> parent;
    std::unordered_set<NodeId> visited;
    std::vector<TraversalEntry> stack;
    stack.push_back({root, root, false});
    while (!stack.empty()) {
        const TraversalEntry entry = stack.back();
        stack.pop_back();
        if (entry.entered) {
            std::size_t h = 0;
            for (const NodeId child : tree.node(entry.node).child_ids) {
                if (child == entry.parent) {
                    continue;
                }
                h = std::max(h, height[child] + 1);
            }
            height[entry.node] = h;
            continue;
        }
        if (!visited.insert(entry.node).second) {
            continue;
        }
        parent[entry.node] = entry.parent;  // the root's parent is itself
        stack.push_back({entry.node, entry.parent, true});
        for (const NodeId child : tree.node(entry.node).child_ids) {
            if (child == entry.parent || visited.count(child)) {
                continue;
            }
            stack.push_back({child, entry.node, false});
        }
    }
    return {std::move(height), std::move(parent)};
}

std::size_t subtree_height(const Tree &tree, NodeId root) {
    const auto [heights, parents] = subtree_heights_and_parents(tree, root);
    (void)parents;
    return heights.at(root);
}

std::vector<NodeId> collect_subtree_nodes(const Tree &tree, NodeId root) {
    std::vector<NodeId> result;
    std::unordered_set<NodeId> visited;
    std::vector<NodeId> stack{root};
    while (!stack.empty()) {
        const NodeId node = stack.back();
        stack.pop_back();
        if (!visited.insert(node).second) {
            continue;
        }
        result.push_back(node);
        for (const NodeId child : tree.node(node).child_ids) {
            if (!visited.count(child)) {
                stack.push_back(child);
            }
        }
    }
    std::sort(result.begin(), result.end());
    return result;
}

// Build the EndpointStructure for the given members (the endpoint roots passed
// to cluster_hierarchy). A member that is a LEAF is a trivial endpoint: added
// to `leaves`, no subtree info. A member that is INTERNAL is an endpoint root:
// its whole subtree is dissolved (all its leaves go into `leaves`) and every
// node in it gets an EndpointNodeInfo. Deterministic: subtrees indexed by
// ascending endpoint-root id; leaves ascending; nodes_by_height ascending.
// Fail fast: a nonexistent member id propagates Tree::node's std::out_of_range;
// a member that is an ancestor/descendant of another member (their subtrees
// overlap) throws std::logic_error — the endpoint members must be pairwise
// non-ancestor (disjoint subtrees).
EndpointStructure extract_endpoint_structure(const Tree &tree, const std::vector<NodeId> &members) {
    std::vector<NodeId> sorted_members = members;
    std::sort(sorted_members.begin(), sorted_members.end());

    EndpointStructure structure;
    structure.subtrees.reserve(sorted_members.size());
    structure.leaves.reserve(sorted_members.size());

    for (const NodeId member : sorted_members) {
        // Fail fast: a member that is a descendant of another member would be
        // double-registered in node_info and reproduced twice via two conflicting
        // reproduction groups. The documented component-rebuild path never
        // produces this (traverse_component stops at the first healthy ≥2-child
        // node, so endpoints are pairwise non-ancestor), but the public primitive
        // must reject it. A member already registered in node_info lies inside a
        // previously extracted internal member's subtree.
        if (structure.node_info.count(member) != 0) {
            throw std::logic_error("cluster_hierarchy: member id=" + std::to_string(member) +
                                   " is a descendant of another member; endpoint members must be "
                                   "pairwise non-ancestor (disjoint subtrees)");
        }
        const Node &member_node = tree.node(member);  // fail fast: out_of_range propagates
        if (member_node.is_leaf) {
            structure.leaves.push_back(member);
            // Register the leaf member in node_info so a later internal member
            // whose subtree contains it is caught by the descendant check below
            // (line 320). A leaf endpoint root has no parent, so grouping_level
            // is 0. This closes the guard gap where a leaf member with a lower
            // arena id than its ancestor internal member was silently absorbed.
            structure.node_info[member] = EndpointNodeInfo{0};
            continue;
        }
        auto [heights, parents] = subtree_heights_and_parents(tree, member);
        std::vector<NodeId> nodes = collect_subtree_nodes(tree, member);

        EndpointSubtreeInfo info;
        info.root = member;
        info.height = heights.at(member);
        info.nodes_by_height.assign(info.height + 1, {});
        for (const NodeId node : nodes) {
            // Fail fast: a node already registered belongs to a previously
            // extracted subtree — this member's subtree overlaps another member's
            // (an ancestor/descendant pair where the ancestor has a higher arena
            // id and was processed after its descendant).
            if (structure.node_info.count(node) != 0) {
                throw std::logic_error(
                    "cluster_hierarchy: member id=" + std::to_string(member) +
                    " is an ancestor of another member; endpoint members must be "
                    "pairwise non-ancestor (disjoint subtrees)");
            }
            const Node &n = tree.node(node);
            if (n.is_leaf) {
                structure.leaves.push_back(node);
            }
            const std::size_t h = heights.at(node);
            info.nodes_by_height[h].push_back(node);
            const std::size_t grouping_level = (node == member) ? 0 : heights.at(parents.at(node));
            structure.node_info[node] = EndpointNodeInfo{grouping_level};
        }
        structure.subtrees.push_back(std::move(info));
    }

    std::sort(structure.leaves.begin(), structure.leaves.end());
    structure.leaves.erase(std::unique(structure.leaves.begin(), structure.leaves.end()),
                           structure.leaves.end());

    structure.max_height = 0;
    for (const EndpointSubtreeInfo &info : structure.subtrees) {
        structure.max_height = std::max(structure.max_height, info.height);
    }
    return structure;
}

}  // namespace

ClusterHierarchyResult cluster_hierarchy(Tree &tree, std::vector<NodeId> members,
                                         std::vector<Embedding> member_centroids, float resolution,
                                         std::size_t k_neighbors, std::size_t d_emb,
                                         const std::vector<Graph> &seed_graphs) {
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
    if (seed_graphs.size() > 1) {
        throw std::invalid_argument(
            "cluster_hierarchy: seed_graphs must be empty or a single level-0 graph");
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

    // Detect whether any member is an internal node (an endpoint root). If none,
    // run the all-leaf flat loop verbatim; if any, run the endpoint-aware loop
    // (ADR-0022) that dissolves internal members to their leaves and reproduces
    // their subtrees through the build loop via Leiden must-link forced groups.
    bool any_internal = false;
    for (const NodeId member : members) {
        if (!tree.node(member).is_leaf) {
            any_internal = true;
            break;
        }
    }

    if (any_internal && !seed_graphs.empty()) {
        // ADR-0023 Decision 4: the G1 seed is only wired on the all-leaf path
        // (incremental_rebuild only ever passes all-leaf members); endpoint
        // reproduction has no incremental patch.
        throw std::invalid_argument(
            "cluster_hierarchy: seed_graphs unsupported on the endpoint-aware path");
    }

    if (!any_internal) {
        // The current level's nodes and their centroids; levels[0] = the input
        // members. `levels` records every level of the hierarchy for the caller's
        // deferred summarization pass.
        constexpr std::size_t kMaxLevels = 16;
        std::vector<NodeId> current = std::move(members);
        std::vector<Embedding> centroids = std::move(member_centroids);
        std::vector<std::vector<NodeId>> levels;
        levels.reserve(kMaxLevels + 1);
        levels.push_back(current);
        // Per-level clustering oracle (ADR-0023 Decision 4): the exact kNN graph
        // used at each loop level (after any level-0 seed substitution) and the
        // final dense partition after natural_subcluster. levels[i] is clustered
        // at loop iteration i, so the i-th record aligns with levels[i]; the final
        // root level (a single node) gets an empty graph and the trivial {0}
        // partition.
        std::vector<Graph> per_level_graphs;
        std::vector<std::vector<std::size_t>> per_level_partitions;
        per_level_graphs.reserve(kMaxLevels + 1);
        per_level_partitions.reserve(kMaxLevels + 1);
        if (!seed_graphs.empty() && seed_graphs[0].adj.size() != current.size()) {
            // Fail fast, before any tree mutation: the seed must cover exactly the
            // level-0 members.
            throw std::logic_error("cluster_hierarchy: seed_graphs[0] adjacency size " +
                                   std::to_string(seed_graphs[0].adj.size()) +
                                   " != level-0 member count " + std::to_string(current.size()));
        }

        // Cluster loop, hard-capped at 16 levels. Clustering runs over the LLM-free
        // centroids; NO summarization happens here — every internal node is created
        // with a placeholder text and birth embedding, and all summarization is
        // deferred to a single global pass after the hierarchy is built.
        NodeId root = 0;
        bool built = false;
        for (std::size_t level = 0; level < kMaxLevels; ++level) {
            const std::size_t node_count = current.size();

            // a. Exact-kNN (+ level-0 G1 seed substitution) + Leiden + natural
            // sub-clustering over the level's centroids.
            const Graph graph = (level == 0 && !seed_graphs.empty())
                                    ? seed_graphs[0]
                                    : knn_graph(centroids, k_neighbors);
            std::vector<std::size_t> part = leiden_communities(graph, resolution);
            part = natural_subcluster(part, centroids, resolution);
            const std::size_t community_count =
                part.empty() ? 0 : *std::max_element(part.begin(), part.end()) + 1;
            per_level_graphs.push_back(graph);
            per_level_partitions.push_back(part);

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
                // kNN graph was computed for it.
                per_level_graphs.push_back({});
                per_level_partitions.push_back({0});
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

            // d. 1 community -> that node is the root (community_count counts
            // singletons, so == 1 means no singletons were carried).
            if (community_count == 1) {
                root = new_nodes.front();
                // The final root level (the single root node) is one
                // community; no kNN graph was computed for it.
                per_level_graphs.push_back({});
                per_level_partitions.push_back({0});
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
        }
        // The loop always breaks (convergence, the degenerate guard, or the cap
        // guard); failing to do so is unreachable — cap_reached guarantees built.
        assert(built && "cluster_hierarchy: clustering loop exhausted its level cap");
        return ClusterHierarchyResult{root, std::move(levels), 0, std::move(per_level_graphs),
                                      std::move(per_level_partitions)};
    }

    // === Endpoint-aware loop (ADR-0022) ===
    // Dissolve every internal member (endpoint root) to its leaves and reproduce
    // its subtree through the build loop via Leiden must-link forced groups.
    // levels[0] = the dissolved leaves, NOT the input members. Reproduced nodes
    // keep their inherited summaries and are excluded from `levels` so the
    // deferred summarization pass skips them; only Leiden-created parents above
    // the roots are recorded in `levels`.
    constexpr std::size_t kMaxLevels = 16;
    const EndpointStructure es = extract_endpoint_structure(tree, members);
    const std::size_t max_height = es.max_height;
    const std::size_t cap = max_height + kMaxLevels;

    std::vector<NodeId> current = es.leaves;  // ascending
    std::vector<Embedding> centroids;
    centroids.reserve(current.size());
    for (const NodeId leaf : current) {
        centroids.push_back(setr::core::centroid(tree.node(leaf)));
    }
    std::vector<std::vector<NodeId>> levels;
    levels.reserve(cap + 1);
    levels.push_back(current);  // levels[0] = dissolved leaves
    // Per-level clustering oracle (ADR-0023 Decision 4), one push per
    // loop iteration aligned by iteration with the members clustered at
    // that level (`current`). NOTE: a levels[i] entry (i >= 1) records
    // only the FREE parents, so these partitions may be larger than their
    // levels entry (reproduced nodes are excluded from `levels`) —
    // consumers size-check and fall back to a recompute.
    std::vector<Graph> per_level_graphs;
    std::vector<std::vector<std::size_t>> per_level_partitions;
    per_level_graphs.reserve(cap + 1);
    per_level_partitions.reserve(cap + 1);

    // Carried internal cohesion per node id (ADR-0022): the self-loop weight a
    // reproduced endpoint-subtree node carries into the next level's Leiden
    // call. Leaves and free Leiden-created parents are absent (lookup returns
    // 0); carried singletons keep their existing value.
    std::unordered_map<NodeId, float> carried_self_w;

    // Original endpoint-subtree node id -> its reproduced arena id (ADR-0022).
    // A reproduced internal node replaces its original in `current`, so a parent
    // P reproduced at a later level must group its children by their reproduced
    // ids, not the (now dead) original ids.
    std::unordered_map<NodeId, NodeId> reproduced_of;

    NodeId root = 0;
    bool built = false;
    std::size_t reproduced_count = 0;
    for (std::size_t level = 0; level < cap; ++level) {
        const std::size_t lvl = level + 1;
        const std::size_t node_count = current.size();

        // Map each current node to its index (for forced-group construction).
        std::unordered_map<NodeId, std::size_t> current_index;
        current_index.reserve(node_count);
        for (std::size_t i = 0; i < node_count; ++i) {
            current_index[current[i]] = i;
        }

        // Build forced_groups (indices into `current`):
        //   (a) reproduction groups — for each endpoint-subtree node P with
        //       height(P) == lvl, the group = P's children present in current;
        //   (b) frozen singletons — endpoint-subtree nodes still frozen
        //       (grouping_level > lvl) and not a child in a reproduction group.
        std::vector<std::vector<std::size_t>> forced_groups;
        std::vector<ReproductionGroup> reproduction_groups;
        std::unordered_set<NodeId> in_reproduction;
        for (const EndpointSubtreeInfo &sub : es.subtrees) {
            if (lvl >= sub.nodes_by_height.size()) {
                continue;
            }
            for (const NodeId p : sub.nodes_by_height[lvl]) {
                std::vector<std::size_t> group;
                for (const NodeId child : tree.node(p).child_ids) {
                    // An internal child was reproduced as a new node at an
                    // earlier level; group by its reproduced id.
                    const auto repro = reproduced_of.find(child);
                    const NodeId child_key = (repro != reproduced_of.end()) ? repro->second : child;
                    const auto it = current_index.find(child_key);
                    if (it != current_index.end()) {
                        group.push_back(it->second);
                        in_reproduction.insert(child_key);
                    }
                }
                std::sort(group.begin(), group.end());
                if (!group.empty()) {
                    reproduction_groups.push_back({p, group});
                    forced_groups.push_back(group);
                }
            }
        }
        for (std::size_t i = 0; i < node_count; ++i) {
            const auto it = es.node_info.find(current[i]);
            if (it == es.node_info.end()) {
                continue;  // Leiden-created parent: always free
            }
            if (in_reproduction.count(current[i])) {
                continue;  // child in a reproduction group this level
            }
            if (it->second.grouping_level > lvl) {
                forced_groups.push_back({i});  // frozen singleton
            }
        }

        // Map a reproduction group's sorted member-index vector to its parent P.
        std::map<std::vector<std::size_t>, NodeId> repro_by_members;
        for (const ReproductionGroup &rg : reproduction_groups) {
            repro_by_members[rg.members] = rg.parent;
        }

        // Clustering with forced must-link groups. forced_self_weights seeds
        // ONLY the carried cohesion from below (leaves and free nodes are 0);
        // the current level's intra-community edges are added by Leiden's
        // aggregation for free parents and by our materialization for
        // reproduced parents, so nothing is double-counted (ADR-0022).
        std::vector<float> fsw(node_count, 0.0F);
        for (std::size_t i = 0; i < node_count; ++i) {
            const auto it = carried_self_w.find(current[i]);
            if (it != carried_self_w.end()) {
                fsw[i] = it->second;
            }
        }
        const Graph graph = knn_graph(centroids, k_neighbors);
        std::vector<std::size_t> part = leiden_communities(graph, resolution, forced_groups, fsw);
        part = natural_subcluster(part, centroids, resolution, forced_groups);
        const std::size_t community_count =
            part.empty() ? 0 : *std::max_element(part.begin(), part.end()) + 1;
        per_level_graphs.push_back(graph);
        per_level_partitions.push_back(part);

        // Degenerate guard: fire the final-root branch only when reproduction is
        // done (level >= max_height) or the cap is reached. The level >= max_height
        // gate prevents premature firing while 1-member frozen forced groups make
        // community_count == node_count during reproduction.
        const bool no_progress = community_count >= node_count;
        const bool cap_reached = level + 1 == cap;
        if ((no_progress && level >= max_height) || cap_reached) {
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
            // kNN graph was computed for it.
            per_level_graphs.push_back({});
            per_level_partitions.push_back({0});
            built = true;
            break;
        }

        // Materialize one node per community.
        std::vector<NodeId> new_nodes;  // reproduced + free parents (community order)
        std::vector<Embedding> new_centroids;
        std::vector<NodeId> level_nodes;  // free parents only (recorded in levels)
        std::vector<NodeId> carried;
        std::vector<Embedding> carried_centroids;
        NodeId single_root = 0;
        new_nodes.reserve(community_count);
        new_centroids.reserve(community_count);
        for (std::size_t c = 0; c < community_count; ++c) {
            std::vector<std::size_t> comm;
            std::vector<NodeId> child_ids;
            std::vector<Embedding> child_centroids;
            for (std::size_t i = 0; i < node_count; ++i) {
                if (part[i] == c) {
                    comm.push_back(i);
                    child_ids.push_back(current[i]);
                    child_centroids.push_back(centroids[i]);
                }
            }
            // (a) Reproduction: the community is exactly one reproduction group.
            // Reproduce P as a new node inheriting P's summary and fidelity; the
            // original P becomes dead (the arena is append-only). The reproduced
            // node is NOT recorded in `levels` (it keeps its inherited summary).
            const auto repro_it = repro_by_members.find(comm);
            if (repro_it != repro_by_members.end()) {
                const NodeId p = repro_it->second;
                std::vector<Embedding> child_embs;
                child_embs.reserve(child_ids.size());
                for (const NodeId child : child_ids) {
                    child_embs.push_back(tree.node(child).own_embedding);
                }
                Node reproduced;
                reproduced.text = tree.node(p).text;
                reproduced.is_leaf = false;
                reproduced.fidelity = tree.node(p).fidelity;
                reproduced.child_ids = child_ids;
                reproduced.own_embedding = setr::core::mean_embedding(child_embs);
                const NodeId new_id = tree.add_node(std::move(reproduced));
                new_nodes.push_back(new_id);
                new_centroids.push_back(setr::core::mean_embedding(child_centroids));
                ++reproduced_count;
                reproduced_of[p] = new_id;
                // Cohesion bookkeeping (ADR-0022): the reproduced parent carries
                // the sum of its children's carried cohesion plus the
                // intra-community kNN edge weight among its children at this
                // level. Reproduction bypasses Leiden's aggregation, so this
                // level's internal edges are added here (not at leiden.cpp:458).
                float child_cohesion = 0.0F;
                for (const std::size_t idx : comm) {
                    const auto it = carried_self_w.find(current[idx]);
                    if (it != carried_self_w.end()) {
                        child_cohesion += it->second;
                    }
                }
                carried_self_w[new_id] = child_cohesion + intra_community_edge_sum(graph, comm);
                if (community_count == 1) {
                    single_root = new_id;
                }
                continue;
            }
            // (b) Singleton: carry forward, no parent.
            if (child_ids.size() == 1) {
                carried.push_back(child_ids.front());
                carried_centroids.push_back(child_centroids.front());
                if (community_count == 1) {
                    single_root = child_ids.front();
                }
                continue;
            }
            // (c) Free community (>= 2 members): a Leiden-created parent above the
            // roots — it WILL be summarized, so it is recorded in `levels`.
            if (mixes_leaves_and_internals(tree, child_ids)) {
                auto [wrapped, wrapped_centroids] =
                    wrap_leaf_members(tree, child_ids, child_centroids, d_emb);
                child_ids = std::move(wrapped);
                child_centroids = std::move(wrapped_centroids);
            }
            ParentResult parent = create_parent(tree, std::move(child_ids), child_centroids);
            new_nodes.push_back(parent.id);
            new_centroids.push_back(std::move(parent.centroid));
            level_nodes.push_back(parent.id);
            if (community_count == 1) {
                single_root = parent.id;
            }
        }
        levels.push_back(level_nodes);

        // 1 community -> that node is the root (free or reproduced) — but only
        // once every endpoint subtree is fully reproduced (lvl >= max_height):
        // a premature break below max_height would leave the subtree roots
        // pending reproduction and silently drop their summaries + fidelity,
        // losing tree levels (ADR-0022). Mirrors the degenerate guard's
        // level >= max_height gate.
        if (community_count == 1 && lvl >= max_height) {
            root = single_root;
            // Final level: {root} when a free parent materialized, {} for
            // a reproduced root (excluded from `levels`); the partition
            // mirrors the level's node count, no kNN graph was computed.
            per_level_graphs.push_back({});
            per_level_partitions.push_back(level_nodes.empty() ? std::vector<std::size_t>{}
                                                               : std::vector<std::size_t>{0});
            built = true;
            break;
        }
        // > 1 communities -> descend one level: the new nodes (reproduced + free
        // parents, ascending community id) followed by the carried singletons
        // (ascending vertex order), with their centroids.
        current = std::move(new_nodes);
        centroids = std::move(new_centroids);
        current.insert(current.end(), carried.begin(), carried.end());
        centroids.insert(centroids.end(), carried_centroids.begin(), carried_centroids.end());
    }
    // The loop always breaks (convergence, the degenerate guard, or the cap
    // guard); failing to do so is unreachable — cap_reached guarantees built.
    assert(built && "cluster_hierarchy: clustering loop exhausted its level cap");
    return ClusterHierarchyResult{root, std::move(levels), reproduced_count,
                                  std::move(per_level_graphs), std::move(per_level_partitions)};
}

}  // namespace setr::maintain
