#include "setr/maintain/incremental_rebuild.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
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
using setr::core::PerLevelHierarchyState;
using setr::core::Tree;

// The hard level cap of the clustering loop (mirrors cluster_hierarchy).
constexpr std::size_t kMaxLevels = 16;
// Sentinel: "no position in the old record" (a new vertex for the patch, a
// missing member for the materialization/subcluster reuse checks).
constexpr std::size_t kNoPos = std::numeric_limits<std::size_t>::max();

// Compute centroid = own_embedding + fidelity (if fidelity empty -> own_embedding).
// emb+fid is now the UNIT consensus m̂(C_i) of the child's subtree (magnitude discarded
// by the spherical recurrence); cosine-based clustering is unaffected (direction
// unchanged). If own_embedding is empty, fabricate zero vector of d_emb (least surprise,
// aligned with build_hierarchy_state handling of empty embeddings).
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

// The outcome of creating one internal node: its arena id plus its LLM-free
// centroid (the mean of its children's centroids), which seeds the next level's
// clustering. Mirrors cluster_hierarchy's create_parent exactly, INCLUDING the
// subtree_depth set at creation (1 + max child depth) — depths are set at
// creation everywhere in the maintenance path (ADR-0023 structural-gap
// closure), never by a whole-tree pass.
struct ParentResult {
    NodeId id;
    Embedding centroid;
};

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

std::pair<std::vector<NodeId>, std::vector<Embedding>>
wrap_leaf_members(Tree &tree, const std::vector<NodeId> &ids,
                  const std::vector<Embedding> &member_centroids, std::size_t d_emb) {
    if (ids.size() != member_centroids.size()) {
        throw std::logic_error("incremental_rebuild: wrap_leaf_members ids/centroids mismatch");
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

// Persist a Graph as the PerLevelHierarchyState adjacency (sorted by `to`).
std::vector<std::vector<std::pair<std::size_t, float>>> persist_graph(const Graph &g) {
    std::vector<std::vector<std::pair<std::size_t, float>>> adj;
    adj.reserve(g.adj.size());
    for (const auto &lst : g.adj) {
        std::vector<std::pair<std::size_t, float>> v;
        v.reserve(lst.size());
        for (const GraphEdge &e : lst) {
            v.emplace_back(e.to, e.weight);
        }
        adj.push_back(std::move(v));
    }
    return adj;
}

Graph graph_from_adjacency(const std::vector<std::vector<std::pair<std::size_t, float>>> &adj) {
    Graph g;
    g.adj.reserve(adj.size());
    for (const auto &lst : adj) {
        std::vector<GraphEdge> v;
        v.reserve(lst.size());
        for (const auto &[to, weight] : lst) {
            v.push_back(GraphEdge{to, weight});
        }
        g.adj.push_back(std::move(v));
    }
    return g;
}

// A level record is usable as the incremental oracle iff it carries the full
// per-level format: member_ids, aligned community_assignment and
// leiden_assignment, non-empty parent_ids, and (for levels >= 1) aligned
// member_centroids. Level 0's member_centroids are deliberately empty (derived
// from the tree), so the size check is skipped there.
bool valid_record(const PerLevelHierarchyState &per, std::size_t level) {
    if (per.member_ids.empty()) {
        return false;
    }
    if (per.community_assignment.size() != per.member_ids.size()) {
        return false;
    }
    if (per.leiden_assignment.size() != per.member_ids.size()) {
        return false;
    }
    if (per.parent_ids.empty()) {
        return false;
    }
    if (level != 0 && per.member_centroids.size() != per.member_ids.size()) {
        return false;
    }
    return true;
}

// Per-community natural sub-clustering with exact unchanged-community reuse
// (ADR-0023 structural-gap closure): for each new Leiden community C, if every
// member has an old position, all its old leiden_assignment values are the same
// community L, the old count of leiden == L equals C's size, and no member of C
// is affected, C is EXACTLY the old Leiden community L, so its final pieces are
// the old final groups within C (grouped by old community_assignment at the old
// position). Otherwise the community is rerun via natural_subcluster_community
// (the existing internal recursion). Pieces are merged and renumbered dense by
// lowest member — the public natural_subcluster convention. With no old record
// this is bit-identical to natural_subcluster(leiden_part, centroids,
// resolution).
std::vector<std::size_t> natural_subcluster_incremental(
    const std::vector<std::size_t> &leiden_part, const std::vector<Embedding> &centroids,
    float resolution, const std::vector<NodeId> &member_ids, const PerLevelHierarchyState *old,
    const std::vector<std::size_t> &old_pos, const std::vector<bool> &affected) {
    (void)member_ids;
    if (old == nullptr) {
        return natural_subcluster(leiden_part, centroids, resolution);
    }
    const std::size_t n = leiden_part.size();
    std::size_t K = 0;
    for (const std::size_t c : leiden_part) {
        K = std::max(K, c + 1);
    }
    std::vector<std::vector<std::size_t>> communities(K);
    for (std::size_t i = 0; i < n; ++i) {
        communities[leiden_part[i]].push_back(i);
    }
    std::vector<std::vector<std::size_t>> pieces;
    for (std::size_t c = 0; c < K; ++c) {
        const std::vector<std::size_t> &C = communities[c];
        bool unchanged = true;
        std::size_t L = 0;
        for (const std::size_t i : C) {
            if (old_pos[i] == kNoPos) {
                unchanged = false;
                break;
            }
        }
        if (unchanged) {
            L = old->leiden_assignment[old_pos[C.front()]];
            for (const std::size_t i : C) {
                if (old->leiden_assignment[old_pos[i]] != L) {
                    unchanged = false;
                    break;
                }
            }
        }
        if (unchanged) {
            std::size_t count = 0;
            for (const std::size_t l : old->leiden_assignment) {
                if (l == L) {
                    ++count;
                }
            }
            if (count != C.size()) {
                unchanged = false;
            }
        }
        if (unchanged) {
            for (const std::size_t i : C) {
                if (affected[i]) {
                    unchanged = false;
                    break;
                }
            }
        }
        if (unchanged) {
            // C == the old Leiden community L, unchanged: its final pieces are
            // the old final groups within C. C is ascending and natural_subcluster
            // never crosses a Leiden community boundary, so grouping C's members
            // by their old final community id yields exactly the old pieces
            // (each group ascending).
            std::map<std::size_t, std::vector<std::size_t>> groups;
            for (const std::size_t i : C) {
                groups[old->community_assignment[old_pos[i]]].push_back(i);
            }
            for (auto &kv : groups) {
                pieces.push_back(std::move(kv.second));
            }
        } else {
            std::vector<std::vector<std::size_t>> sub =
                natural_subcluster_community(C, centroids, resolution);
            pieces.insert(pieces.end(), sub.begin(), sub.end());
        }
    }
    // Merge, order by each piece's lowest member, renumber dense.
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

// The outcome of materializing one level (ADR-0023 structural-gap closure):
// the parents (ascending final-community order — the parent_ids record), their
// centroids (the next level's clustering centroids), the carried singletons
// (ascending community order) with their input centroids, and the newly created
// internal nodes (parents + wrappers, id > max_before) for the reuse gate.
// `preserved` counts communities whose old parent arena node was reused as-is.
struct MaterializedLevel {
    std::vector<NodeId> parents;
    std::vector<Embedding> parent_centroids;
    std::vector<NodeId> carried;
    std::vector<Embedding> carried_centroids;
    std::vector<NodeId> new_internals;
    std::size_t preserved{0};
};

// Materialize the final partition of one level. For each final community
// (ascending): a singleton is carried; a plural community is either PRESERVED
// (its members are exactly an unchanged old community — same old final id, same
// old community count, no affected member — and old.parent_ids[L] is a valid
// arena node that is not a leaf with child_ids == the piece member ids) or
// recreated by mirroring cluster_hierarchy's materialization exactly (wrapping
// leaf members iff the piece mixes leaves and internals). Preserved-parent
// centroids are the mean of the unchanged children's centroids — the value the
// previous clustering used — so the next level's clustering is bit-identical to
// a full rebuild of the same members.
MaterializedLevel materialize_level(Tree &tree, const std::vector<NodeId> &members,
                                    const std::vector<Embedding> &centroids,
                                    const std::vector<std::size_t> &final_part, std::size_t d_emb,
                                    const PerLevelHierarchyState *old,
                                    const std::vector<std::size_t> &old_pos,
                                    const std::vector<bool> &affected) {
    MaterializedLevel ml;
    const std::size_t n = members.size();
    std::size_t K = 0;
    for (const std::size_t c : final_part) {
        K = std::max(K, c + 1);
    }
    // Old per-community member counts, for the exact-community match (the piece
    // must cover the WHOLE old community L, not a subset).
    std::vector<std::size_t> old_community_count;
    if (old != nullptr) {
        std::size_t max_old = 0;
        for (const std::size_t c : old->community_assignment) {
            max_old = std::max(max_old, c + 1);
        }
        old_community_count.assign(max_old, 0);
        for (const std::size_t c : old->community_assignment) {
            ++old_community_count[c];
        }
    }
    for (std::size_t c = 0; c < K; ++c) {
        std::vector<std::size_t> idx;
        std::vector<NodeId> child_ids;
        std::vector<Embedding> child_centroids;
        idx.reserve(n);
        child_ids.reserve(n);
        child_centroids.reserve(n);
        for (std::size_t i = 0; i < n; ++i) {
            if (final_part[i] == c) {
                idx.push_back(i);
                child_ids.push_back(members[i]);
                child_centroids.push_back(centroids[i]);
            }
        }
        if (child_ids.size() == 1) {
            ml.carried.push_back(child_ids.front());
            ml.carried_centroids.push_back(child_centroids.front());
            continue;
        }
        // Preservation: the piece matches old community L iff every member has an
        // old position, all share the same old final id L, the old count of L
        // equals the piece size, and no member of the piece is affected.
        bool matched = (old != nullptr);
        std::size_t L = 0;
        if (matched) {
            for (const std::size_t i : idx) {
                if (old_pos[i] == kNoPos) {
                    matched = false;
                    break;
                }
            }
        }
        if (matched) {
            L = old->community_assignment[old_pos[idx.front()]];
            for (const std::size_t i : idx) {
                if (old->community_assignment[old_pos[i]] != L) {
                    matched = false;
                    break;
                }
            }
        }
        if (matched && (L >= old_community_count.size() || old_community_count[L] != idx.size())) {
            matched = false;
        }
        if (matched) {
            for (const std::size_t i : idx) {
                if (affected[i]) {
                    matched = false;
                    break;
                }
            }
        }
        if (matched) {
            // Sanity-check the preserved parent: a valid arena id, not a leaf,
            // and its child_ids == the piece member ids (else no match).
            if (L >= old->parent_ids.size()) {
                matched = false;
            } else {
                const NodeId old_parent = old->parent_ids[L];
                if (old_parent >= tree.size()) {
                    matched = false;
                } else {
                    const Node &op = tree.node(old_parent);
                    if (op.is_leaf || op.child_ids != child_ids) {
                        matched = false;
                    }
                }
            }
        }
        if (matched) {
            const NodeId old_parent = old->parent_ids[L];
            ml.parents.push_back(old_parent);
            ml.parent_centroids.push_back(mean_of_centroids(child_centroids));
            ++ml.preserved;
            continue;
        }
        // New parent: mirror cluster_hierarchy's materialization exactly (wrap
        // leaf members iff the piece mixes leaves and internals — wrappers go to
        // new_internals; the parent's depth is set at creation).
        if (mixes_leaves_and_internals(tree, child_ids)) {
            auto [wrapped, wrapped_centroids] =
                wrap_leaf_members(tree, child_ids, child_centroids, d_emb);
            child_ids = std::move(wrapped);
            child_centroids = std::move(wrapped_centroids);
        }
        ParentResult pr = create_parent(tree, std::move(child_ids), child_centroids);
        ml.parents.push_back(pr.id);
        ml.parent_centroids.push_back(pr.centroid);
        ml.new_internals.push_back(pr.id);
    }
    return ml;
}

// Faithfulness-gated reuse for every new internal node (ADR-0023 Decision 6):
// candidate set = the union of the former parents of the new parent's ACTUAL
// children (old_parent_of), plus the identical-children fast-path candidate
// (the shared child, still gated); argmax faithfulness (tie -> lowest NodeId),
// gate faithfulness < threshold or unknown -> Empty (text="", embedding stays
// the birth mean). Wrappers (single leaf child) are excluded.
void run_reuse_gate(Tree &tree, const std::vector<NodeId> &new_internals,
                    const std::unordered_map<NodeId, std::string> &old_text,
                    const std::unordered_map<NodeId, Embedding> &old_emb,
                    const std::unordered_map<NodeId, NodeId> &old_parent_of, std::size_t d_emb,
                    int faithfulness_threshold, std::size_t &empty_cnt, std::size_t &reused_cnt) {
    for (NodeId pid : new_internals) {
        Node &parent = tree.node(pid);
        // Wrapper fusion: single leaf child wrapper reuses leaf text/embedding
        // verbatim (create_wrapper already copied the leaf's text + embedding);
        // not part of the reuse gate.
        if (parent.child_ids.size() == 1 && tree.node(parent.child_ids[0]).is_leaf) {
            continue;
        }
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
            if (*faith < faithfulness_threshold) continue;
            if (!best_faith.has_value() || *faith > *best_faith ||
                (*faith == *best_faith && cid < best_id)) {
                best_faith = faith;
                best_id = cid;
                best_text = old_text.at(cid);
                best_emb = cand_emb;
            }
        }
        // Identical children extra candidate: evaluate leaf's embedding as candidate
        if (all_same && !parent.child_ids.empty()) {
            const Node &leaf = tree.node(parent.child_ids[0]);
            auto faith = faith_of_candidate(leaf.own_embedding, centroid_new);
            if (faith.has_value() && *faith >= faithfulness_threshold) {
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
            // Mean already preserved via create_parent; reuse failure just ensures
            // text is empty (embedding left as mean).
            if (parent.text.empty()) {
                ++empty_cnt;
            } else {
                parent.text = "";
                ++empty_cnt;
            }
        }
    }
}

}  // namespace

Graph patch_knn_graph(const Graph &old_graph, const std::vector<Embedding> &old_centroids,
                      const std::vector<Embedding> &new_centroids,
                      const std::vector<std::size_t> &old_pos_of_new, std::size_t k_neighbors) {
    // G1 incremental patch (generalized, ADR-0023 structural-gap closure):
    // bit-identical to knn_graph(new_centroids, k_neighbors).
    // Complexity: O((dirty + affected) * n * d) where n = level_size, d = dim.
    // - Expected case dirty << n, affected small (eviction limited to O(k*dirty)),
    //   total is O(level_size·d) per insertion (one dirty: n dot-products).
    // - Worst case many dirties or new node similar to many (positive cos for many j)
    //   affected ~ n, degrades to O(n²·d) (same as full recompute).
    // old_pos_of_new[j] = the position of new vertex j in the OLD member list
    // (old_centroids / old_graph), or the npos sentinel when j is a NEW vertex.
    // dirty = {j : old_pos_of_new[j] == npos OR old_centroids[old_pos_of_new[j]] !=
    //          new_centroids[j] component-wise (exact !=)}. Old members absent
    // from new (no new position) are REMOVED vertices: any clean j with an old
    // edge to a removed or dirty vertex is recomputed. Carry path re-scores the
    // old row's clean neighbors with the new similarities.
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
    if (old_pos_of_new.size() != n) {
        // Contract violation: old_pos_of_new must map one entry per new vertex;
        // fallback to a full recompute to preserve bit-identical correctness.
        return knn_graph(new_centroids, k_neighbors);
    }
    // Complete graph path: k >= n-1 is O(n²) anyway, delegate to knn_graph for
    // bit-identical complete handling.
    if (k_neighbors >= n - 1) {
        return knn_graph(new_centroids, k_neighbors);
    }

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

    // Collect dirty indices (new vertices or changed centroids).
    std::vector<std::size_t> dirty;
    dirty.reserve(n);
    for (std::size_t j = 0; j < n; ++j) {
        const std::size_t p = old_pos_of_new[j];
        if (p == kNoPos || p >= old_centroids.size()) {
            dirty.push_back(j);
            continue;
        }
        const std::vector<float> &a = old_centroids[p].values;
        const std::vector<float> &b = new_centroids[j].values;
        if (a.size() != b.size()) {
            dirty.push_back(j);
            continue;
        }
        bool changed = false;
        for (std::size_t d = 0; d < a.size(); ++d) {
            if (a[d] != b[d]) {
                changed = true;
                break;
            }
        }
        if (changed) {
            dirty.push_back(j);
        }
    }
    // Heuristic fallback: if many dirties, full recompute is cheaper and trivially
    // bit-identical. Threshold > n/2 mimics worst-case O(n²) comment.
    if (dirty.size() > n / 2) {
        return knn_graph(new_centroids, k_neighbors);
    }

    // new_pos_of_old: old position -> new position (first occurrence wins; old
    // members absent from new keep the sentinel = removed).
    std::vector<std::size_t> new_pos_of_old(old_centroids.size(), kNoPos);
    for (std::size_t j = 0; j < n; ++j) {
        const std::size_t p = old_pos_of_new[j];
        if (p != kNoPos && p < new_pos_of_old.size() && new_pos_of_old[p] == kNoPos) {
            new_pos_of_old[p] = j;
        }
    }
    std::vector<bool> is_dirty(n, false);
    for (const std::size_t j : dirty) {
        is_dirty[j] = true;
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
    for (const std::size_t i : dirty) {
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

    // (b) For each clean j, decide if recompute is needed.
    for (std::size_t j = 0; j < n; ++j) {
        if (is_dirty[j]) continue;  // already handled
        const std::size_t p = old_pos_of_new[j];
        bool needs_recompute = false;
        // Check if any dirty has positive similarity to j (potential eviction).
        for (const std::size_t d : dirty) {
            const float s = cosine_no_copy(j, d);
            if (s > 0.0F) {
                needs_recompute = true;
                break;
            }
        }
        if (!needs_recompute && p < old_graph.adj.size()) {
            // Check if any old neighbor of j's old row was REMOVED (no new
            // position) or is DIRTY (potential demotion).
            for (const GraphEdge &e : old_graph.adj[p]) {
                const std::size_t q =
                    (e.to < new_pos_of_old.size()) ? new_pos_of_old[e.to] : kNoPos;
                if (q == kNoPos || is_dirty[q]) {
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
            // Take the old row's neighbors that survive as CLEAN new vertices,
            // re-scored with the new similarities (equal to old for clean-clean).
            if (p >= old_graph.adj.size()) continue;
            candidates.clear();
            for (const GraphEdge &e : old_graph.adj[p]) {
                const std::size_t q =
                    (e.to < new_pos_of_old.size()) ? new_pos_of_old[e.to] : kNoPos;
                if (q == kNoPos || is_dirty[q]) continue;  // removed or dirty neighbor
                const float s = cosine_no_copy(j, q);
                if (s > 0.0F) candidates.emplace_back(s, q);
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

// Derive per-member centroids from the tree (centroid_of; empty own_embeddings
// fabricate a zero vector of `inferred_d_emb`). Used only as a defensive
// fallback when a ClusterHierarchyResult lacks recorded centroids.
std::vector<Embedding> derive_centroids(const Tree &tree, const std::vector<NodeId> &nodes,
                                        std::size_t inferred_d_emb) {
    std::vector<Embedding> cents;
    cents.reserve(nodes.size());
    for (const NodeId nid : nodes) {
        cents.push_back(centroid_of(tree.node(nid), inferred_d_emb));
    }
    return cents;
}

setr::core::HierarchyState build_hierarchy_state(const Tree &tree,
                                                 const ClusterHierarchyResult &result,
                                                 std::size_t k_neighbors, float resolution) {
    // Consume the clustering-time oracle recorded by cluster_hierarchy
    // (ADR-0023 Decision 4 / structural-gap closure): per-level member lists
    // (parents + carried singletons — the FULL clustering input), the exact kNN
    // graphs, the final dense partitions, the pre-natural_subcluster Leiden
    // partitions, the per-level parent lists, and the clustering centroids.
    // member_centroids are the level's clustering centroids (level 0 stays
    // empty); parent_ids == the next level's member_ids (or {root} per
    // community for a guard-fired level whose next level is the root).
    setr::core::HierarchyState hs;
    const std::size_t level_count = result.levels.size();
    const bool members_aligned = result.per_level_members.size() == level_count;
    const bool graphs_aligned = result.per_level_graphs.size() == level_count;
    const bool partitions_aligned = result.per_level_partitions.size() == level_count;
    const bool leiden_aligned = result.per_level_leiden.size() == level_count;
    const bool centroids_aligned = result.per_level_centroids.size() == level_count;

    // Infer d_emb for the empty-embedding fallback (aligned with centroid_of):
    // fabricate zero vector of inferred dim, least surprise. If all empty, fallback to 1.
    std::size_t inferred_d_emb = 0;
    for (const auto &lvl_nodes : result.levels) {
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

    hs.levels.reserve(level_count);
    for (std::size_t lvl = 0; lvl < level_count; ++lvl) {
        setr::core::PerLevelHierarchyState per;
        const std::vector<NodeId> &nodes =
            members_aligned ? result.per_level_members[lvl] : result.levels[lvl];
        per.member_ids = nodes;
        const std::size_t node_count = nodes.size();

        // Centroids for this level (clustering centroids; defensive fallback to
        // the tree-derived centroid_of when the result lacks them).
        std::vector<Embedding> cents;
        if (centroids_aligned && result.per_level_centroids[lvl].size() == node_count) {
            cents = result.per_level_centroids[lvl];
        } else {
            cents = derive_centroids(tree, nodes, inferred_d_emb);
        }

        // kNN graph: the recorded clustering-time graph, else recomputed.
        Graph g;
        if (graphs_aligned && result.per_level_graphs[lvl].adj.size() == node_count) {
            g = result.per_level_graphs[lvl];
        } else if (!cents.empty() && !cents.front().values.empty()) {
            g = knn_graph(cents, k_neighbors);
        } else {
            g.adj.assign(node_count, {});
        }
        per.knn_adjacency.reserve(g.adj.size());
        for (auto &lst : g.adj) {
            std::vector<std::pair<std::size_t, float>> v;
            v.reserve(lst.size());
            for (auto &e : lst) {
                v.emplace_back(e.to, e.weight);
            }
            per.knn_adjacency.push_back(std::move(v));
        }

        // Final dense partition (Leiden -> natural_subcluster) / Leiden record.
        if (partitions_aligned && result.per_level_partitions[lvl].size() == node_count) {
            per.community_assignment = result.per_level_partitions[lvl];
        } else if (node_count > 0 && g.vertex_count() == node_count && !cents.empty() &&
                   !cents.front().values.empty()) {
            auto part = leiden_communities(g, resolution);
            part = natural_subcluster(part, cents, resolution);
            per.community_assignment = std::move(part);
        } else {
            per.community_assignment.assign(node_count, 0);
        }
        if (leiden_aligned && result.per_level_leiden[lvl].size() == node_count) {
            per.leiden_assignment = result.per_level_leiden[lvl];
        } else {
            per.leiden_assignment = per.community_assignment;
        }

        // Member centroids: level 0 stays EMPTY (derived from the tree).
        if (lvl > 0) {
            if (centroids_aligned && result.per_level_centroids[lvl].size() == node_count) {
                per.member_centroids = result.per_level_centroids[lvl];
            } else {
                per.member_centroids = std::move(cents);
            }
        }

        // parent_ids: the next level's member list (the node representing each
        // final community at the next level); the final root level = {root}.
        if (members_aligned && lvl + 1 < level_count) {
            const std::vector<NodeId> &next = result.per_level_members[lvl + 1];
            if (next.size() == 1) {
                // Guard-fired level (or a single-community level): the root is
                // the parent of every community.
                std::size_t K = 0;
                for (const std::size_t c : per.community_assignment) {
                    K = std::max(K, c + 1);
                }
                per.parent_ids.assign(K, next.front());
            } else {
                per.parent_ids = next;
            }
        } else if (!per.member_ids.empty()) {
            per.parent_ids = {per.member_ids.front()};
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

// Build the final root-level oracle record: member list {root}, parent_ids
// {root}, trivial {0} partitions, empty graph, the root's clustering centroid
// and subtree_depth.
PerLevelHierarchyState make_root_level(const Tree &tree, NodeId root, const Embedding &centroid) {
    PerLevelHierarchyState per;
    per.member_ids = {root};
    per.parent_ids = {root};
    per.community_assignment = {0};
    per.leiden_assignment = {0};
    // Empty graph: no kNN graph is computed for the root level.
    per.member_centroids = {centroid};
    per.height = tree.node(root).subtree_depth;
    return per;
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

    // ADR-0023 Decision 2 (structural-gap closure): level-0 clean skip by exact
    // member-id comparison. Leaf centroids are immutable (compute_fidelity_loss
    // clears leaf fidelity), so member-id equality at level 0 means level 0 is
    // clean and, by always-upward propagation, EVERY level is clean: return
    // immediately WITHOUT mutating the tree (levels_rebuilt stays 0,
    // dirty_levels stays empty). Fires when maintenance drains with no inserts
    // in between.
    if (!hierarchy.levels.empty() && !hierarchy.levels[0].member_ids.empty() &&
        hierarchy.levels[0].member_ids == leaves) {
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

    // Delegate path: no usable oracle (fresh DB, reset, or migrated legacy
    // table) -> the current FULL rebuild via cluster_hierarchy (unseeded — the
    // incremental path owns G1 patching), then the reuse gate, the fidelity DP,
    // and the oracle recording. This path produces a tree bit-identical to
    // today's full rebuild (subtree_depth is set at creation by
    // create_parent/create_wrapper, so no whole-tree depth pass is needed).
    if (hierarchy.levels.empty() || hierarchy.levels[0].member_ids.empty()) {
        ClusterHierarchyResult ch =
            cluster_hierarchy(tree, std::move(leaves), std::move(leaf_centroids), opts.resolution,
                              opts.k_neighbors, d_emb);
        tree.set_root(ch.root);

        // Identify new internal nodes created (ids > max_before). Invariant: arena
        // ids are monotonic append-only, never reused, so new nodes are exactly
        // id > max_before.
        std::vector<NodeId> new_internals;
        for (NodeId id : setr::core::collect_all_ids(tree)) {
            if (id > max_before) {
                const Node &n = tree.node(id);
                if (!n.is_leaf) new_internals.push_back(id);
            }
        }
        std::sort(new_internals.begin(), new_internals.end());
        assert(new_internals.empty() || new_internals.front() > max_before);

        std::size_t empty_cnt = 0;
        std::size_t reused_cnt = 0;
        run_reuse_gate(tree, new_internals, old_text, old_emb, old_parent_of, d_emb,
                       opts.faithfulness_threshold, empty_cnt, reused_cnt);

        // The fidelity DP runs INSIDE the rebuild now (moved from
        // maintenance_pass): the recorded member_centroids are the clustering
        // centroids (level 0 empty), and the faithfulness pass downstream reads
        // fresh fidelity.
        setr::core::compute_fidelity_loss(tree, d_emb);
        hierarchy = build_hierarchy_state(tree, ch, opts.k_neighbors, opts.resolution);

        result.levels_rebuilt = ch.levels.size() > 0 ? ch.levels.size() - 1 : 0;
        std::size_t wrappers = 0;
        for (NodeId id : new_internals) {
            const Node &n = tree.node(id);
            if (n.child_ids.size() == 1 && tree.node(n.child_ids[0]).is_leaf) ++wrappers;
        }
        result.wrappers_created = wrappers;
        result.parents_created =
            new_internals.size() > wrappers ? new_internals.size() - wrappers : 0;
        result.empty_nodes = empty_cnt;
        result.reused_nodes = reused_cnt;
        result.dirty_levels = ch.levels;
        return result;
    }

    // ---------------------------------------------------------------------
    // Incremental per-level loop (ADR-0023 structural-gap closure): per-level
    // dirty evaluation against the persisted oracle, G1 patch at every dirty
    // level, affected-community recomputation with parent preservation, and
    // early clean stop (a clean level reuses everything at and above it).
    // ---------------------------------------------------------------------
    std::vector<PerLevelHierarchyState> new_levels;
    std::vector<NodeId> members = std::move(leaves);
    std::vector<Embedding> centroids = std::move(leaf_centroids);
    std::vector<NodeId> new_internals;
    std::size_t levels_rebuilt = 0;

    for (std::size_t level = 0;; ++level) {
        // a. Old oracle record for this level (null when invalid or absent).
        const bool has_old =
            level < hierarchy.levels.size() && valid_record(hierarchy.levels[level], level);
        const PerLevelHierarchyState *old = has_old ? &hierarchy.levels[level] : nullptr;

        // b. old_pos (per new member: index in old.member_ids, else npos) and
        // affected (no old position OR the old member centroid differs from the
        // new centroid component-wise by exact !=). Level 0 skips the centroid
        // leg (member-id equality already handled; leaf centroids immutable).
        std::vector<std::size_t> old_pos(members.size(), kNoPos);
        std::vector<bool> affected(members.size(), false);
        if (old != nullptr) {
            std::unordered_map<NodeId, std::size_t> old_index;
            old_index.reserve(old->member_ids.size() * 2);
            for (std::size_t p = 0; p < old->member_ids.size(); ++p) {
                old_index[old->member_ids[p]] = p;
            }
            for (std::size_t j = 0; j < members.size(); ++j) {
                const auto it = old_index.find(members[j]);
                if (it == old_index.end()) {
                    affected[j] = true;
                } else {
                    old_pos[j] = it->second;
                    if (level > 0) {
                        const std::vector<float> &a = old->member_centroids[it->second].values;
                        const std::vector<float> &b = centroids[j].values;
                        if (a.size() != b.size() || !std::equal(a.begin(), a.end(), b.begin())) {
                            affected[j] = true;
                        }
                    }
                }
            }
        } else {
            for (std::size_t j = 0; j < members.size(); ++j) {
                affected[j] = true;
            }
        }

        // c. Early clean stop: level > 0 with no affected member — the member set
        // and every centroid are unchanged, so this level and everything above it
        // are unchanged (deterministic clustering): copy the old records and stop.
        if (level > 0 && old != nullptr &&
            std::none_of(affected.begin(), affected.end(), [](bool b) { return b; })) {
            for (std::size_t i = level; i < hierarchy.levels.size(); ++i) {
                new_levels.push_back(hierarchy.levels[i]);
            }
            break;
        }

        const std::size_t affected_count =
            static_cast<std::size_t>(std::count(affected.begin(), affected.end(), true));

        // d. kNN graph: G1 patch of the old graph when the dirty set is small,
        // else a full recompute. For level 0 the old centroids are the tree's
        // leaf own_embeddings (old member_ids[0] are the old leaves, still in
        // the tree); for higher levels the old record's member_centroids.
        Graph graph;
        if (old != nullptr && affected_count <= std::max<std::size_t>(1, members.size() / 32)) {
            std::vector<Embedding> old_cents;
            if (level == 0) {
                old_cents.reserve(old->member_ids.size());
                for (const NodeId id : old->member_ids) {
                    old_cents.push_back(tree.node(id).own_embedding);
                }
            } else {
                old_cents = old->member_centroids;
            }
            graph = patch_knn_graph(graph_from_adjacency(old->knn_adjacency), old_cents, centroids,
                                    old_pos, opts.k_neighbors);
        } else {
            graph = knn_graph(centroids, opts.k_neighbors);
        }

        // e. Leiden + per-community natural sub-clustering (unchanged communities
        // reuse their old final groups).
        std::vector<std::size_t> leiden_part = leiden_communities(graph, opts.resolution);
        std::vector<std::size_t> final_part = natural_subcluster_incremental(
            leiden_part, centroids, opts.resolution, members, old, old_pos, affected);
        const std::size_t community_count =
            final_part.empty() ? 0 : *std::max_element(final_part.begin(), final_part.end()) + 1;

        // f. Record this level's oracle data. member_centroids (levels >= 1) are
        // the level's clustering centroids; parent_ids is filled by g/h.
        PerLevelHierarchyState per;
        per.member_ids = members;
        per.leiden_assignment = leiden_part;
        per.community_assignment = final_part;
        per.knn_adjacency = persist_graph(graph);
        std::uint32_t max_member_height = 0;
        for (const NodeId id : members) {
            max_member_height = std::max(max_member_height, tree.node(id).subtree_depth);
        }
        per.height = max_member_height;
        if (level > 0) {
            per.member_centroids = centroids;
        }
        ++levels_rebuilt;
        result.dirty_levels.push_back(members);

        // g. Degenerate guards, mirroring cluster_hierarchy's all-leaf loop
        // EXACTLY: no progress (community count did not decrease) OR the level
        // cap. The height+16 belt-and-suspenders cap keeps the recorded height
        // load-bearing (a carried singleton cannot drive the loop beyond the
        // members' max depth by more than kMaxLevels without the no-progress
        // guard firing first). A final root over ALL current members (leaf
        // members wrapped iff the set mixes leaves and internals) is created,
        // made the arena root, and recorded as the final root level.
        const bool no_progress = community_count >= members.size();
        const bool cap_reached = (level + 1 == kMaxLevels) ||
                                 (level > static_cast<std::size_t>(per.height) + kMaxLevels);
        if (no_progress || cap_reached) {
            std::vector<NodeId> root_children = members;
            std::vector<Embedding> root_child_centroids = centroids;
            if (mixes_leaves_and_internals(tree, root_children)) {
                auto [wrapped, wrapped_centroids] =
                    wrap_leaf_members(tree, root_children, root_child_centroids, d_emb);
                root_children = std::move(wrapped);
                root_child_centroids = std::move(wrapped_centroids);
            }
            ParentResult pr = create_parent(tree, std::move(root_children), root_child_centroids);
            new_internals.push_back(pr.id);
            tree.set_root(pr.id);
            // The root is the parent of every community of this level.
            per.parent_ids.assign(community_count, pr.id);
            new_levels.push_back(std::move(per));
            new_levels.push_back(make_root_level(tree, pr.id, pr.centroid));
            break;
        }

        // h. Materialize this level: preserved parents + newly created parents +
        // carried singletons.
        MaterializedLevel ml =
            materialize_level(tree, members, centroids, final_part, d_emb, old, old_pos, affected);
        new_internals.insert(new_internals.end(), ml.new_internals.begin(), ml.new_internals.end());
        // parent_ids == the next level's members (parents ascending community
        // order, then carried ascending community order).
        per.parent_ids = ml.parents;
        per.parent_ids.insert(per.parent_ids.end(), ml.carried.begin(), ml.carried.end());
        new_levels.push_back(std::move(per));

        // i. 1 community -> that node is the root (community_count counts
        // singletons, so == 1 means no singletons were carried).
        if (community_count == 1) {
            const NodeId root = ml.parents.front();
            tree.set_root(root);
            new_levels.push_back(make_root_level(tree, root, ml.parent_centroids.front()));
            break;
        }

        // j. Next level: the new parents (ascending community id) followed by the
        // carried singletons (ascending vertex order), with their centroids.
        members = std::move(ml.parents);
        centroids = std::move(ml.parent_centroids);
        members.insert(members.end(), ml.carried.begin(), ml.carried.end());
        centroids.insert(centroids.end(), ml.carried_centroids.begin(), ml.carried_centroids.end());
    }

    // 4. Faithfulness-gated reuse over the newly created internals (preserved
    // parents are not new and are automatically excluded), THEN the fidelity DP
    // (the recorded member_centroids are the clustering centroids, which do not
    // depend on the reuse gate; the DP order matters for the faithfulness pass
    // downstream).
    std::size_t empty_cnt = 0;
    std::size_t reused_cnt = 0;
    run_reuse_gate(tree, new_internals, old_text, old_emb, old_parent_of, d_emb,
                   opts.faithfulness_threshold, empty_cnt, reused_cnt);
    setr::core::compute_fidelity_loss(tree, d_emb);

    // 5. Assemble the new oracle (rebuilt levels + the copied clean tail) and
    // the result stats.
    hierarchy = HierarchyState{std::move(new_levels)};
    result.levels_rebuilt = levels_rebuilt;
    std::size_t wrappers = 0;
    for (NodeId id : new_internals) {
        const Node &n = tree.node(id);
        if (n.child_ids.size() == 1 && tree.node(n.child_ids[0]).is_leaf) ++wrappers;
    }
    result.wrappers_created = wrappers;
    result.parents_created = new_internals.size() > wrappers ? new_internals.size() - wrappers : 0;
    result.empty_nodes = empty_cnt;
    result.reused_nodes = reused_cnt;
    return result;
}

}  // namespace setr::maintain
