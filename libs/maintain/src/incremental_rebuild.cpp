#include "setr/maintain/incremental_rebuild.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "setr/core/embedding.hpp"
#include "setr/core/faithfulness.hpp"
#include "setr/core/fidelity.hpp"
#include "setr/core/tree_walk.hpp"
#include "setr/maintain/cluster_hierarchy.hpp"
#include "setr/maintain/clustering.hpp"
#include "setr/maintain/leiden.hpp"

namespace setr::maintain {

namespace {

using setr::core::Embedding;
using setr::core::Node;
using setr::core::NodeId;
using setr::core::Tree;

// Compute centroid = own_embedding + fidelity (if fidelity empty -> own_embedding).
// If own_embedding is empty, fabricate zero vector of d_emb (least surprise, aligned
// with build_hierarchy_state handling of empty embeddings).
Embedding centroid_of(const Node &n, std::size_t d_emb) {
    if (n.own_embedding.values.empty()) {
        // empty own_embedding: fabricate zero vector of d_emb (consistent with
        // build_hierarchy_state; avoids throw on corrupt/partial tree)
        Embedding z;
        z.values.assign(d_emb, 0.0f);
        return z;
    }
    if (n.own_embedding.values.size() != d_emb) {
        throw std::logic_error("incremental_rebuild: own_embedding dim mismatch");
    }
    if (n.fidelity.empty()) {
        return n.own_embedding;
    }
    if (n.fidelity.size() != d_emb) {
        throw std::logic_error("incremental_rebuild: fidelity dim mismatch");
    }
    Embedding c;
    c.values.resize(d_emb);
    for (std::size_t i = 0; i < d_emb; ++i) {
        c.values[i] = n.own_embedding.values[i] + n.fidelity[i];
    }
    return c;
}

Embedding mean_of_centroids(const std::vector<Embedding> &cents) {
    if (cents.empty()) {
        throw std::logic_error("incremental_rebuild: mean of empty centroids");
    }
    return setr::core::mean_embedding(cents);
}

// Faithfulness gated reuse helper: returns faith value or nullopt if unknown
std::optional<int> faith_of_candidate(const Embedding &cand_emb, const Embedding &centroid_new) {
    if (cand_emb.values.empty()) {
        return std::nullopt;
    }
    // Use fidelity = centroid_new - cand_emb? Faithfulness is cos(cand_emb, centroid_new)
    // compute_faithfulness expects (emb, fidelity) where centroid = emb + fidelity
    // So fidelity = centroid_new - cand_emb
    if (cand_emb.values.size() != centroid_new.values.size()) {
        return std::nullopt;
    }
    std::vector<float> fid(centroid_new.values.size());
    for (std::size_t i = 0; i < fid.size(); ++i) {
        fid[i] = centroid_new.values[i] - cand_emb.values[i];
    }
    // Need to check norm of centroid_new < eps => unknown
    double norm2 = 0;
    for (float v : centroid_new.values)
        norm2 += static_cast<double>(v) * v;
    if (std::sqrt(norm2) < 1e-6) {
        return std::nullopt;
    }
    return setr::core::compute_faithfulness(cand_emb, fid);
}

}  // namespace

Graph patch_knn_graph(const Graph &old_graph, const std::vector<Embedding> &old_centroids,
                      const std::vector<Embedding> &new_centroids,
                      const std::vector<bool> &is_new_or_changed, std::size_t k_neighbors) {
    // G1 incremental patch: bit-identical to knn_graph(new_centroids, k_neighbors).
    // Complexity: O((dirty + affected) * n * d) where n = level_size, d = dim.
    // - Expected case dirty << n, affected small (eviction limited to O(k*dirty)),
    //   total is O(level_size·d) per insertion (one dirty: n dot-products).
    // - Worst case many dirties or new node similar to many (positive cos for many j)
    //   affected ~ n, degrades to O(n²·d) (same as full recompute).
    // Uses same norms (double), cosine_no_copy, epsilon, >0 clamp, comparator
    // (sim desc, id asc), dedup via sorted edge_set, symmetric adjacency sorted asc.
    const std::size_t n = new_centroids.size();
    Graph graph;
    graph.adj.assign(n, {});
    if (n == 0 || k_neighbors == 0) {
        return graph;
    }
    // Validate dimensions like knn_graph (fail fast on mismatch).
    if (!new_centroids.empty()) {
        const std::size_t dim = new_centroids.front().values.size();
        if (dim == 0) {
            throw std::invalid_argument("patch_knn_graph: empty embedding");
        }
        for (std::size_t i = 0; i < n; ++i) {
            if (new_centroids[i].values.size() != dim) {
                throw std::invalid_argument("patch_knn_graph: embedding dim mismatch");
            }
            if (new_centroids[i].values.empty()) {
                throw std::invalid_argument("patch_knn_graph: empty embedding");
            }
        }
    }
    if (is_new_or_changed.size() != n) {
        // Contract violation: is_new_or_changed must match new size; fallback to full
        // recompute to preserve bit-identical correctness.
        return knn_graph(new_centroids, k_neighbors);
    }
    // Complete graph path: k >= n-1 is O(n²) anyway, delegate to knn_graph for
    // bit-identical complete handling.
    if (k_neighbors >= n - 1) {
        return knn_graph(new_centroids, k_neighbors);
    }
    // Suppress unused warning when old_centroids not needed in complete/empty paths,
    // but keep param for signature; used below for fast eviction checks via old_graph.
    (void)old_centroids;

    // Precompute L2 norms for new_centroids (double, same as knn_graph).
    std::vector<double> norms(n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        norms[i] = std::sqrt(static_cast<double>(new_centroids[i].norm_squared()));
    }
    auto cosine_no_copy = [&](std::size_t a, std::size_t b) -> float {
        const double denom = norms[a] * norms[b];
        if (denom <= std::numeric_limits<float>::epsilon()) {
            return 0.0F;
        }
        double dot = 0.0;
        const auto &av = new_centroids[a].values;
        const auto &bv = new_centroids[b].values;
        for (std::size_t d = 0; d < av.size(); ++d) {
            dot += static_cast<double>(av[d]) * static_cast<double>(bv[d]);
        }
        return static_cast<float>(dot / denom);
    };

    // Collect dirty indices.
    std::vector<std::size_t> dirty;
    dirty.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        if (is_new_or_changed[i]) dirty.push_back(i);
    }
    // Heuristic fallback: if many dirties, full recompute is cheaper and trivially
    // bit-identical. Threshold > n/2 mimics worst-case O(n²) comment.
    if (dirty.size() > n / 2) {
        return knn_graph(new_centroids, k_neighbors);
    }

    std::vector<std::pair<std::size_t, std::size_t>> edge_set;
    edge_set.reserve(n * std::min(k_neighbors, n - 1));

    auto cmp = [](const std::pair<float, std::size_t> &a, const std::pair<float, std::size_t> &b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    };

    std::vector<std::pair<float, std::size_t>> candidates;
    candidates.reserve(n - 1);

    // (a) For each dirty i, compute its top-k over all j.
    for (std::size_t idx = 0; idx < dirty.size(); ++idx) {
        const std::size_t i = dirty[idx];
        candidates.clear();
        for (std::size_t j = 0; j < n; ++j) {
            if (j == i) continue;
            const float s = cosine_no_copy(i, j);
            if (s > 0.0F) candidates.emplace_back(s, j);
        }
        if (candidates.empty()) continue;
        const std::size_t take = std::min(k_neighbors, candidates.size());
        std::sort(candidates.begin(), candidates.end(), cmp);
        for (std::size_t t = 0; t < take; ++t) {
            const std::size_t j = candidates[t].second;
            edge_set.emplace_back(std::min(i, j), std::max(i, j));
        }
    }

    // Helper to check old edge existence (old_graph adjacency sorted asc by to).
    auto old_has_edge = [&](std::size_t u, std::size_t v) -> bool {
        if (u >= old_graph.adj.size() || v >= old_graph.adj.size()) return false;
        const auto &lst = old_graph.adj[u];
        // binary search by to
        std::size_t lo = 0, hi = lst.size();
        while (lo < hi) {
            std::size_t mid = (lo + hi) / 2;
            if (lst[mid].to < v)
                lo = mid + 1;
            else if (lst[mid].to > v)
                hi = mid;
            else
                return true;
        }
        return false;
    };

    // (b) For each clean j, decide if recompute is needed.
    for (std::size_t j = 0; j < n; ++j) {
        if (is_new_or_changed[j]) continue;  // already handled
        bool needs_recompute = false;
        // Check if any dirty has positive similarity to j (potential eviction)
        // and check if any dirty had old edge to j (potential demotion).
        for (std::size_t di = 0; di < dirty.size(); ++di) {
            const std::size_t d = dirty[di];
            const float s = cosine_no_copy(j, d);
            if (s > 0.0F) {
                needs_recompute = true;
                break;
            }
        }
        if (!needs_recompute) {
            for (std::size_t di = 0; di < dirty.size(); ++di) {
                const std::size_t d = dirty[di];
                if (old_has_edge(j, d)) {
                    needs_recompute = true;
                    break;
                }
            }
        }
        if (needs_recompute) {
            // Full scan for this j (eviction/demotion case)
            candidates.clear();
            for (std::size_t other = 0; other < n; ++other) {
                if (other == j) continue;
                const float s = cosine_no_copy(j, other);
                if (s > 0.0F) candidates.emplace_back(s, other);
            }
            if (candidates.empty()) continue;
            const std::size_t take = std::min(k_neighbors, candidates.size());
            std::sort(candidates.begin(), candidates.end(), cmp);
            for (std::size_t t = 0; t < take; ++t) {
                const std::size_t other = candidates[t].second;
                edge_set.emplace_back(std::min(j, other), std::max(j, other));
            }
        } else {
            // Unaffected: carry old top-k via filtered old adjacency (O(k log k)).
            // Old adjacency contains j's old top-k among clean nodes (since dirty
            // irrelevant). Collect clean neighbors with positive new similarity.
            if (j >= old_graph.adj.size()) continue;
            candidates.clear();
            for (const auto &e : old_graph.adj[j]) {
                const std::size_t nb = e.to;
                if (nb >= n) continue;
                if (is_new_or_changed[nb]) continue;  // skip dirty neighbors (none expected)
                const float s = cosine_no_copy(j, nb);
                if (s > 0.0F) candidates.emplace_back(s, nb);
            }
            if (candidates.empty()) continue;
            // Sort by (sim desc, id asc) using new similarities (equal to old for clean-clean)
            std::sort(candidates.begin(), candidates.end(), cmp);
            const std::size_t take = std::min(k_neighbors, candidates.size());
            for (std::size_t t = 0; t < take; ++t) {
                const std::size_t nb = candidates[t].second;
                edge_set.emplace_back(std::min(j, nb), std::max(j, nb));
            }
        }
    }

    std::sort(edge_set.begin(), edge_set.end());
    edge_set.erase(std::unique(edge_set.begin(), edge_set.end()), edge_set.end());

    for (const auto &edge : edge_set) {
        const float w = cosine_no_copy(edge.first, edge.second);
        graph.adj[edge.first].push_back(GraphEdge{edge.second, w});
        graph.adj[edge.second].push_back(GraphEdge{edge.first, w});
    }
    for (auto &list : graph.adj) {
        std::sort(list.begin(), list.end(),
                  [](const GraphEdge &a, const GraphEdge &b) { return a.to < b.to; });
    }
    return graph;
}

setr::core::HierarchyState
build_hierarchy_state(const Tree &tree, const std::vector<std::vector<NodeId>> &levels,
                      const std::vector<Graph> &per_level_graphs, std::size_t k_neighbors,
                      float resolution,
                      const std::vector<std::vector<std::size_t>> &precomputed_partitions) {
    setr::core::HierarchyState hs;
    // Infer d_emb for empty-embedding handling (aligned with centroid_of):
    // fabricate zero vector of inferred dim, least surprise. If all empty, fallback to 1.
    std::size_t inferred_d_emb = 0;
    for (const auto &lvl_nodes : levels) {
        for (NodeId nid : lvl_nodes) {
            const auto &ev = tree.node(nid).own_embedding.values;
            if (!ev.empty()) {
                inferred_d_emb = ev.size();
                break;
            }
        }
        if (inferred_d_emb != 0) break;
    }
    if (inferred_d_emb == 0) inferred_d_emb = 1;
    // ADR-0023 Decision 4: when the caller supplies a partition for every
    // level (each sized to its level's node count), reuse them verbatim —
    // Leiden + natural_subcluster are deterministic, so rerunning them on
    // the same centroids is redundant. Otherwise recompute exactly as
    // before (external callers without precomputed input).
    bool use_precomputed = precomputed_partitions.size() == levels.size();
    if (use_precomputed) {
        for (std::size_t lvl = 0; lvl < levels.size(); ++lvl) {
            if (precomputed_partitions[lvl].size() != levels[lvl].size()) {
                use_precomputed = false;
                break;
            }
        }
    }
    hs.levels.reserve(levels.size());
    for (std::size_t lvl = 0; lvl < levels.size(); ++lvl) {
        setr::core::PerLevelHierarchyState per;
        const auto &nodes = levels[lvl];
        // Compute centroids for this level (centroid = own_embedding + fidelity)
        std::vector<Embedding> cents;
        cents.reserve(nodes.size());
        for (NodeId nid : nodes) {
            const Node &nd = tree.node(nid);
            if (nd.own_embedding.values.empty()) {
                // empty own_embedding: fabricate zero vector of inferred_d_emb
                // (consistent with centroid_of handling, least surprise)
                Embedding z;
                z.values.assign(inferred_d_emb, 0.0f);
                cents.push_back(std::move(z));
            } else if (nd.fidelity.empty()) {
                cents.push_back(nd.own_embedding);
            } else {
                Embedding c;
                c.values.resize(nd.own_embedding.values.size());
                for (std::size_t i = 0; i < c.values.size(); ++i)
                    c.values[i] = nd.own_embedding.values[i] + nd.fidelity[i];
                cents.push_back(std::move(c));
            }
        }
        Graph g;
        if (lvl < per_level_graphs.size() && per_level_graphs[lvl].adj.size() == nodes.size()) {
            g = per_level_graphs[lvl];
        } else {
            if (!cents.empty() && !cents.front().values.empty()) {
                g = knn_graph(cents, k_neighbors);
            } else {
                g.adj.assign(nodes.size(), {});
            }
        }
        // Real dense partition via Leiden -> natural_subcluster (or the caller's
        // clustering-time partition when it covers this level exactly).
        std::vector<std::size_t> part;
        if (use_precomputed) {
            part = precomputed_partitions[lvl];
        } else if (!cents.empty() && g.vertex_count() == cents.size()) {
            part = leiden_communities(g, resolution);
            part = natural_subcluster(part, cents, resolution);
        } else {
            part.assign(nodes.size(), 0);
        }
        // Ensure dense renumber already done by natural_subcluster; if levels size mismatched,
        // fallback
        if (part.size() != nodes.size()) part.assign(nodes.size(), 0);
        per.community_assignment = std::move(part);
        per.knn_adjacency.reserve(g.adj.size());
        for (auto &lst : g.adj) {
            std::vector<std::pair<std::size_t, float>> v;
            v.reserve(lst.size());
            for (auto &e : lst)
                v.emplace_back(e.to, e.weight);
            per.knn_adjacency.push_back(std::move(v));
        }
        std::uint32_t h = 0;
        for (NodeId nid : nodes) {
            h = std::max(h, static_cast<std::uint32_t>(tree.node(nid).subtree_depth));
        }
        per.height = h;
        hs.levels.push_back(std::move(per));
    }
    return hs;
}

IncrementalRebuildResult incremental_rebuild(Tree &tree, setr::core::HierarchyState &hierarchy,
                                             const setr::core::Embedder &embedder,
                                             const MaintainOptions &opts, std::size_t d_emb) {
    IncrementalRebuildResult result;
    if (tree.empty()) {
        hierarchy.levels.clear();
        return result;
    }
    if (d_emb == 0) {
        throw std::logic_error("incremental_rebuild: d_emb must be positive");
    }
    if (opts.resolution <= 0.0F) {
        throw std::invalid_argument("incremental_rebuild: resolution must be > 0");
    }
    if (opts.k_neighbors == 0) {
        throw std::invalid_argument("incremental_rebuild: k_neighbors must be >= 1");
    }
    (void)embedder;  // embedder dim already via d_emb; HierarchyState dirty does not need embedder

    // Collect leaf members (always the leaf level members) — needed before the
    // level-0 clean-skip check.
    std::vector<NodeId> leaves;
    for (NodeId id : setr::core::collect_all_ids(tree)) {
        if (tree.node(id).is_leaf) leaves.push_back(id);
    }
    std::sort(leaves.begin(), leaves.end());
    if (leaves.empty()) {
        throw std::logic_error("incremental_rebuild: no leaves in non-empty tree");
    }

    // ADR-0023 Decision 2 (implementable part): level-0 clean skip. With no new
    // leaves the level-0 member set and every centroid are unchanged (leaf
    // centroids = own_embeddings, immutable between rebuilds — compute_fidelity_loss
    // clears leaf fidelity), so by always-upward propagation EVERY level is clean:
    // return immediately WITHOUT mutating the tree (levels_rebuilt stays 0,
    // dirty_levels stays empty). Fires when maintenance drains with no inserts in
    // between.
    if (!hierarchy.levels.empty() && hierarchy.levels[0].knn_adjacency.size() == leaves.size()) {
        return result;
    }

    // Snapshot old internal candidates for reuse gate (before structural mutation).
    // Also builds old_parent_of (child id -> parent id, from reachable internals'
    // child_ids) for the ADR-0023 Decision 6 restricted candidate set.
    std::vector<NodeId> old_internals;
    std::unordered_map<NodeId, std::string> old_text;
    std::unordered_map<NodeId, Embedding> old_emb;
    std::unordered_map<NodeId, NodeId> old_parent_of;
    try {
        for (NodeId id : setr::core::collect_all_ids(tree)) {
            const Node &n = tree.node(id);
            if (!n.is_leaf) {
                old_internals.push_back(id);
                old_text[id] = n.text;
                old_emb[id] = n.own_embedding;
                for (const NodeId cid : n.child_ids) {
                    old_parent_of[cid] = id;
                }
            }
        }
    } catch (...) {
        // snapshot failure: treat as no reuse candidates (corrupt tree will be rebuilt)
        // Intentionally swallowed: fidelity pass will still throw on true corruption;
        // incremental path degrades to all-Empty rebuild when snapshot unavailable.
        old_internals.clear();
        old_text.clear();
        old_emb.clear();
        old_parent_of.clear();
    }
    // De-duplicate and sort for deterministic tie break
    std::sort(old_internals.begin(), old_internals.end());
    old_internals.erase(std::unique(old_internals.begin(), old_internals.end()),
                        old_internals.end());

    // Compute leaf centroids
    std::vector<Embedding> leaf_centroids;
    leaf_centroids.reserve(leaves.size());
    for (NodeId id : leaves) {
        leaf_centroids.push_back(centroid_of(tree.node(id), d_emb));
    }

    // Capture pre-rebuild max id to identify new nodes after cluster_hierarchy.
    // Orphan policy: arena ids are append-only and NEVER reused (leaf ids are
    // externally referenced), so a rebuild leaves its superseded internals in the
    // arena as unreachable orphans. collect_all_ids walks reachable-from-root
    // only, every DP walk is reachable-rooted, and save_tree persists
    // reachable-only — orphans are skipped everywhere and dropped on the next
    // save. In-memory arena growth is bounded and acceptable: do NOT implement
    // arena compaction.
    NodeId max_before = 0;
    {
        auto ids = setr::core::collect_all_ids(tree);
        for (NodeId id : ids)
            max_before = std::max(max_before, id);
    }

    // ADR-0023 Decision 4 (G1 patch wiring, level 0): seed the level-0 kNN graph
    // with a G1 patch of the previous hierarchy's level-0 graph when the dirty set
    // is a small suffix of the leaf level. Old leaves are the PREFIX of the sorted
    // leaf list (arena ids monotonic append-only; new leaves are the suffix), and
    // level-0 vertex i of the previous hierarchy == old leaf i (level 0 = input
    // members in order), so alignment is exact. old_count is the previous
    // hierarchy's level-0 member count — the leaf level grows only by appends, so
    // that is exactly the number of old leaves (every leaf with an id the old
    // hierarchy could know).
    std::vector<Graph> seed_graphs;
    const std::size_t old_count =
        hierarchy.levels.empty() ? 0 : hierarchy.levels[0].knn_adjacency.size();
    const std::size_t new_leaves = leaves.size() - std::min(old_count, leaves.size());
    // Patch only pays off when the dirty set is ~<=3% of the level (measured:
    // ~1.37x at 1 dirty, ~1x at 10%; the affected set is ~n/2 because ~50% of
    // normalized 384-d pairs have positive cosine).
    if (!hierarchy.levels.empty() && old_count > 0 && new_leaves > 0 &&
        new_leaves <= std::max<std::size_t>(1, leaves.size() / 32)) {
        // Old leaf centroids = own_embeddings (fidelity cleared), immutable.
        std::vector<Embedding> old_cents(leaf_centroids.begin(),
                                         leaf_centroids.begin() +
                                             static_cast<std::ptrdiff_t>(old_count));
        // Convert the persisted level-0 adjacency (vector<vector<pair<to,weight>>>,
        // already sorted by ascending `to` as knn_graph returns) into the Graph the
        // patch consumes.
        Graph old_graph;
        old_graph.adj.reserve(old_count);
        for (const auto &lst : hierarchy.levels[0].knn_adjacency) {
            std::vector<GraphEdge> adj;
            adj.reserve(lst.size());
            for (const auto &[to, weight] : lst) {
                adj.push_back(GraphEdge{to, weight});
            }
            old_graph.adj.push_back(std::move(adj));
        }
        std::vector<bool> is_new_or_changed(leaves.size(), false);
        for (std::size_t i = old_count; i < leaves.size(); ++i) {
            is_new_or_changed[i] = true;
        }
        Graph seed = patch_knn_graph(old_graph, old_cents, leaf_centroids, is_new_or_changed,
                                     opts.k_neighbors);
        seed_graphs.push_back(std::move(seed));
    }

    // If hierarchy empty -> full build path via cluster_hierarchy; else the same
    // recipe with the (possibly seeded) level-0 graph (always-upward = all levels
    // dirty below the clean level-0 skip above).
    ClusterHierarchyResult ch =
        cluster_hierarchy(tree, std::move(leaves), std::move(leaf_centroids), opts.resolution,
                          opts.k_neighbors, d_emb, seed_graphs);
    tree.set_root(ch.root);

    // Identify new internal nodes created (ids > max_before). Invariant: arena ids are
    // monotonic append-only, never reused, so new nodes are exactly id > max_before.
    std::vector<NodeId> new_internals;
    for (NodeId id : setr::core::collect_all_ids(tree)) {
        if (id > max_before) {
            const Node &n = tree.node(id);
            if (!n.is_leaf) new_internals.push_back(id);
        }
    }
    std::sort(new_internals.begin(), new_internals.end());
    assert(new_internals.empty() || new_internals.front() > max_before);

    // Faithfulness-gated reuse for each new parent
    // Need child centroids for each new parent
    std::size_t empty_cnt = 0;
    std::size_t reused_cnt = 0;
    for (NodeId pid : new_internals) {
        Node &parent = tree.node(pid);
        // Wrapper fusion: single leaf child wrapper reuses leaf text/embedding verbatim
        // cluster_hierarchy already created wrappers via create_wrapper (leaf text copy).
        // Detect wrapper: single child that is leaf -> it already has leaf text, keep it and count
        // as wrapper
        if (parent.child_ids.size() == 1 && tree.node(parent.child_ids[0]).is_leaf) {
            // Already correctly wrapped; not part of reuse gate
            continue;
        }
        // For other parents: attempt reuse
        // Build centroid_new = mean(child centroids)
        std::vector<Embedding> child_cents;
        child_cents.reserve(parent.child_ids.size());
        for (NodeId cid : parent.child_ids) {
            child_cents.push_back(centroid_of(tree.node(cid), d_emb));
        }
        Embedding centroid_new = mean_of_centroids(child_cents);

        // Candidate set (ADR-0023 Decision 6): the union of the former parents of
        // the new parent's ACTUAL children (old_parent_of), sorted + dedup'd —
        // restricted, replacing the v0 all-old-internals over-approximation. The
        // identical-children fast-path candidate is added below (still gated).
        std::vector<NodeId> candidates;
        candidates.reserve(parent.child_ids.size());
        for (const NodeId cid : parent.child_ids) {
            const auto pit = old_parent_of.find(cid);
            if (pit != old_parent_of.end()) {
                candidates.push_back(pit->second);
            }
        }
        std::sort(candidates.begin(), candidates.end());
        candidates.erase(std::unique(candidates.begin(), candidates.end()), candidates.end());
        // Identical children fast-path: if all children have identical text, add shared
        // text node as extra candidate (still faithfulness-gated).
        bool all_same = true;
        if (!parent.child_ids.empty()) {
            const std::string &first = tree.node(parent.child_ids[0]).text;
            for (NodeId cid : parent.child_ids) {
                if (tree.node(cid).text != first) {
                    all_same = false;
                    break;
                }
            }
        }

        // Evaluate candidates
        std::optional<int> best_faith;
        NodeId best_id = std::numeric_limits<NodeId>::max();
        std::string best_text;
        Embedding best_emb;
        for (NodeId cid : candidates) {
            auto it = old_emb.find(cid);
            if (it == old_emb.end()) continue;
            const Embedding &cand_emb = it->second;
            if (cand_emb.values.empty()) continue;
            auto faith = faith_of_candidate(cand_emb, centroid_new);
            if (!faith.has_value()) continue;
            if (*faith < opts.faithfulness_threshold) continue;
            if (!best_faith.has_value() || *faith > *best_faith ||
                (*faith == *best_faith && cid < best_id)) {
                best_faith = faith;
                best_id = cid;
                best_text = old_text[cid];
                best_emb = cand_emb;
            }
        }
        // Identical children extra candidate: evaluate leaf's embedding as candidate
        if (all_same && !parent.child_ids.empty()) {
            const Node &leaf = tree.node(parent.child_ids[0]);
            auto faith = faith_of_candidate(leaf.own_embedding, centroid_new);
            if (faith.has_value() && *faith >= opts.faithfulness_threshold) {
                if (!best_faith.has_value() || *faith > *best_faith ||
                    (*faith == *best_faith && parent.child_ids[0] < best_id)) {
                    best_faith = faith;
                    best_id = parent.child_ids[0];
                    best_text = leaf.text;
                    best_emb = leaf.own_embedding;
                }
            }
        }

        if (best_faith.has_value()) {
            parent.text = best_text;
            parent.own_embedding = best_emb;
            ++reused_cnt;
        } else {
            // Empty node contract: text="" and embedding is mean(child own_embeddings).
            // Mean already preserved via cluster_hierarchy; reuse failure just ensures
            // text is empty (embedding left as mean). If cluster_hierarchy had set
            // non-mean, we reset text only — mean invariant holds via birth embedding.
            if (parent.text.empty()) {
                ++empty_cnt;
            } else {
                // If cluster_hierarchy had set something else, reset to empty
                parent.text = "";
                ++empty_cnt;
            }
        }
    }
    // Update hierarchy from newly built levels. ch.levels contains all levels
    // including leaves (0) and each internal layer + root; the per-level kNN
    // graphs and final dense partitions recorded by cluster_hierarchy ARE the
    // clustering-time oracle (ADR-0023 Decision 4) — rerunning knn_graph and
    // Leiden + natural_subcluster here would be redundant (deterministic
    // primitives).
    setr::core::compute_subtree_depths(tree);
    hierarchy = build_hierarchy_state(tree, ch.levels, ch.per_level_graphs, opts.k_neighbors,
                                      opts.resolution, ch.per_level_partitions);
    // Compute result stats
    result.levels_rebuilt = ch.levels.size() > 0 ? ch.levels.size() - 1 : 0;
    // Parents_created: number of new internal non-wrapper parents
    std::size_t wrappers = 0;
    for (NodeId id : new_internals) {
        const Node &n = tree.node(id);
        if (n.child_ids.size() == 1 && tree.node(n.child_ids[0]).is_leaf) ++wrappers;
    }
    result.wrappers_created = wrappers;
    result.parents_created = new_internals.size() > wrappers ? new_internals.size() - wrappers : 0;
    result.empty_nodes = empty_cnt;
    result.reused_nodes = reused_cnt;
    // dirty_levels: one entry per rebuilt level (always-upward, ADR-0023 Decision
    // 2 — any insert dirties level 0, hence every level up to the root).
    result.dirty_levels = ch.levels;

    return result;
}

}  // namespace setr::maintain
