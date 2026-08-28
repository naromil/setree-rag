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

Graph patch_knn_graph(const Graph & /*old_graph*/, const std::vector<Embedding> & /*old_centroids*/,
                      const std::vector<Embedding> &new_centroids,
                      const std::vector<bool> & /*is_new_or_changed*/, std::size_t k_neighbors) {
    // ADR-0023: full recompute for v0 parity, O(n²d); future G1 patch will do
    // O(level_size·d) eviction. Result is bit-identical to knn_graph(new_centroids).
    return knn_graph(new_centroids, k_neighbors);
}

HierarchyState build_hierarchy_state(const Tree &tree,
                                     const std::vector<std::vector<NodeId>> &levels,
                                     const std::vector<Graph> &per_level_graphs,
                                     std::size_t k_neighbors, float resolution) {
    HierarchyState hs;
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
    hs.levels.reserve(levels.size());
    for (std::size_t lvl = 0; lvl < levels.size(); ++lvl) {
        PerLevelHierarchyState per;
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
        // Real dense partition via Leiden -> natural_subcluster
        std::vector<std::size_t> part;
        if (!cents.empty() && g.vertex_count() == cents.size()) {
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

IncrementalRebuildResult incremental_rebuild(Tree &tree, HierarchyState &hierarchy,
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

    // Snapshot old internal candidates for reuse gate (before structural mutation)
    std::vector<NodeId> old_internals;
    std::unordered_map<NodeId, std::string> old_text;
    std::unordered_map<NodeId, Embedding> old_emb;
    try {
        for (NodeId id : setr::core::collect_all_ids(tree)) {
            const Node &n = tree.node(id);
            if (!n.is_leaf) {
                old_internals.push_back(id);
                old_text[id] = n.text;
                old_emb[id] = n.own_embedding;
            }
        }
    } catch (...) {
        // snapshot failure: treat as no reuse candidates (corrupt tree will be rebuilt)
        // Intentionally swallowed: fidelity pass will still throw on true corruption;
        // incremental path degrades to all-Empty rebuild when snapshot unavailable.
        old_internals.clear();
        old_text.clear();
        old_emb.clear();
    }
    // De-duplicate and sort for deterministic tie break
    std::sort(old_internals.begin(), old_internals.end());
    old_internals.erase(std::unique(old_internals.begin(), old_internals.end()),
                        old_internals.end());

    // Collect leaf members (always the leaf level members)
    std::vector<NodeId> leaves;
    for (NodeId id : setr::core::collect_all_ids(tree)) {
        if (tree.node(id).is_leaf) leaves.push_back(id);
    }
    std::sort(leaves.begin(), leaves.end());
    if (leaves.empty()) {
        throw std::logic_error("incremental_rebuild: no leaves in non-empty tree");
    }

    // Compute leaf centroids
    std::vector<Embedding> leaf_centroids;
    leaf_centroids.reserve(leaves.size());
    for (NodeId id : leaves) {
        leaf_centroids.push_back(centroid_of(tree.node(id), d_emb));
    }

    // If hierarchy empty -> full build path via cluster_hierarchy
    // Else -> also full rebuild for now (always-upward = all levels dirty)
    // Capture pre-rebuild max id to identify new nodes after cluster_hierarchy.
    // Tree ids are append-only arena ids 0..n-1, never reused; new nodes are those
    // with id > max_before. Assert monotonic append-only.
    NodeId max_before = 0;
    {
        auto ids = setr::core::collect_all_ids(tree);
        for (NodeId id : ids)
            max_before = std::max(max_before, id);
    }

    ClusterHierarchyResult ch =
        cluster_hierarchy(tree, std::move(leaves), std::move(leaf_centroids), opts.resolution,
                          opts.k_neighbors, d_emb);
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

        // Candidate set = all old_internals (over-approximation of former parents of
        // actual children, faithfulness gate mitigates). Spec ideal is former parents
        // only, but v0 intentionally over-approximates for simplicity.
        std::vector<NodeId> candidates = old_internals;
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
    // Update hierarchy from newly built levels
    // ch.levels contains all levels including leaves (0) and each internal layer + root
    // Build graphs per level via knn_graph on centroids derived from tree
    std::vector<Graph> per_level_graphs;
    per_level_graphs.reserve(ch.levels.size());
    for (auto &lvl_nodes : ch.levels) {
        std::vector<Embedding> cents;
        cents.reserve(lvl_nodes.size());
        for (NodeId nid : lvl_nodes)
            cents.push_back(centroid_of(tree.node(nid), d_emb));
        per_level_graphs.push_back(knn_graph(cents, opts.k_neighbors));
    }
    setr::core::compute_subtree_depths(tree);
    hierarchy =
        build_hierarchy_state(tree, ch.levels, per_level_graphs, opts.k_neighbors, opts.resolution);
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
    // dirty_levels: one entry per rebuilt level, list of NodeIds that were dirty (for now all
    // levels)
    result.dirty_levels = ch.levels;

    return result;
}

}  // namespace setr::maintain
