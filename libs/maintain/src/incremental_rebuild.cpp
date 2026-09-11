#include "setr/maintain/incremental_rebuild.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "detail/cluster_util.hpp"
#include "setr/core/embedding.hpp"
#include "setr/core/faithfulness.hpp"
#include "setr/core/fidelity.hpp"
#include "setr/core/tree_walk.hpp"
#include "setr/maintain/cluster_hierarchy.hpp"
#include "setr/maintain/clustering.hpp"
#include "setr/maintain/leiden.hpp"

namespace setr::maintain {

using namespace setr::maintain::detail;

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
// leiden_assignment, non-empty parent_ids, an adjacency with one row per member,
// and (for levels >= 1) aligned member_centroids. Level 0's member_centroids are
// deliberately empty (derived from the tree), so the size check is skipped there.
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
    // A short/absent adjacency would make patch_knn_graph fall back to a full
    // recompute (and the persisted record is unusable as a patch base): treat the
    // whole record as unusable so the level is rebuilt cleanly.
    if (per.knn_adjacency.size() != per.member_ids.size()) {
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
    return renumber_pieces(pieces, n);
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
                wrap_leaf_members(tree, child_ids, child_centroids, d_emb, "incremental_rebuild");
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

// Former-parent reuse candidate set (ADR-0023 Decision 6) — gated behind this
// flag, currently DISABLED: while false, the former-parent candidate set (the
// union of the former parents of the new parent's actual children) is not
// collected or evaluated. The identical-children fast-path is ALWAYS active: a
// parent whose children all carry the same non-empty text is the same citizen
// as the wrapper — the shared text/embedding are copied verbatim, no LLM call.
// Flipping the flag to true restores the full original Decision 6 candidate
// set (former parents + fast-path competing by argmax faithfulness, tie ->
// lowest NodeId). Remove the flag when the full mechanism is re-enabled.
//
// CONSEQUENCE OF LEAVING IT FALSE (deliberate, pending user sign-off): a rebuild-
// created parent whose children are (nearly) the same as a former parent's —
// the common incremental case — always takes the Empty path, so it costs a fresh
// LLM round-trip plus an embedding in the faithfulness pass and is counted in
// `empty_nodes`, even when the former parent's summary would have passed the
// gate. Re-enabling changes real behavior (reuse != fresh summarization), hence
// the flag rather than a silent flip.
constexpr bool kFormerParentReuseEnabled = false;  // TEMPORARY

// Faithfulness-gated reuse for every new internal node (ADR-0023 Decision 6).
// The identical-children fast-path is ALWAYS active: when all children carry
// the same NON-empty text the shared child competes (argmax faithfulness, tie
// -> lowest NodeId) and, when the gate passes (faithfulness >= threshold), its
// text/embedding are copied verbatim — the parent is the same citizen as a
// wrapper, zero LLM work. The former-parent candidate set (old_parent_of) is
// gated behind kFormerParentReuseEnabled (currently false); flipping the flag
// restores the full original candidate set, the two sets competing by argmax.
// Gate failure or unknown faithfulness -> Empty (text="", embedding stays the
// birth mean). Wrappers (single leaf child) are excluded.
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

        // Former-parent candidate set (ADR-0023 Decision 6): the union of the
        // former parents of the new parent's ACTUAL children (old_parent_of),
        // sorted + dedup'd — restricted, replacing the v0 all-old-internals
        // over-approximation. Gated behind kFormerParentReuseEnabled (currently
        // false); with the flag true these compete with the identical-children
        // fast-path below by argmax faithfulness (tie -> lowest NodeId).
        std::vector<NodeId> candidates;
        if (kFormerParentReuseEnabled) {
            candidates.reserve(parent.child_ids.size());
            for (const NodeId cid : parent.child_ids) {
                const auto pit = old_parent_of.find(cid);
                if (pit != old_parent_of.end()) {
                    candidates.push_back(pit->second);
                }
            }
            std::sort(candidates.begin(), candidates.end());
            candidates.erase(std::unique(candidates.begin(), candidates.end()), candidates.end());
        }
        // Identical-children fast-path (ALWAYS active): if all children carry the
        // same text, the shared child is the extra candidate — the parent is the
        // same citizen as the wrapper, so the shared text/embedding are copied
        // verbatim when the faithfulness gate passes. Skipped when the shared
        // text is EMPTY (e.g. a community of all-new Empty parents): nothing to
        // reuse, the Empty contract applies.
        bool all_same = true;
        const std::string *first = nullptr;
        if (!parent.child_ids.empty()) {
            first = &tree.node(parent.child_ids[0]).text;
            for (NodeId cid : parent.child_ids) {
                if (tree.node(cid).text != *first) {
                    all_same = false;
                    break;
                }
            }
        }

        // Evaluate candidates: the former-parent set (when the flag is true) and
        // the identical-children fast-path candidate compete by argmax
        // faithfulness (tie -> lowest NodeId).
        std::optional<int> best_faith;
        NodeId best_id = std::numeric_limits<NodeId>::max();
        std::string best_text;
        Embedding best_emb;
        if (kFormerParentReuseEnabled) {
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
        }
        // Identical-children extra candidate: evaluate the shared child's embedding
        // (always active; skipped when the shared text is empty).
        if (all_same && first != nullptr && !first->empty()) {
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

        // Faithfulness gate decision: copy the best candidate's text/embedding
        // verbatim when the gate passes, else the Empty contract (text="",
        // embedding stays the birth mean from create_parent — the faithfulness
        // pass summarizes the node later).
        if (best_faith.has_value()) {
            parent.text = best_text;
            parent.own_embedding = best_emb;
            ++reused_cnt;
        } else {
            parent.text = "";
            ++empty_cnt;
        }
    }
}
// Faithfulness-gated reuse over the newly created internals (preserved parents
// are not new and are automatically excluded), THEN the fidelity DP (the
// recorded member_centroids are the clustering centroids, which do not depend
// on the reuse gate; the DP order matters for the faithfulness pass
// downstream). Shared by the delegate and incremental paths.
void apply_reuse_gate_and_dp(Tree &tree, const std::vector<NodeId> &new_internals,
                             const std::unordered_map<NodeId, std::string> &old_text,
                             const std::unordered_map<NodeId, Embedding> &old_emb,
                             const std::unordered_map<NodeId, NodeId> &old_parent_of,
                             std::size_t d_emb, int faithfulness_threshold, std::size_t &empty_cnt,
                             std::size_t &reused_cnt) {
    run_reuse_gate(tree, new_internals, old_text, old_emb, old_parent_of, d_emb,
                   faithfulness_threshold, empty_cnt, reused_cnt);
    setr::core::compute_fidelity_loss(tree, d_emb);
}

// Wrapper count (1-child leaf parents created by this rebuild) and the derived
// parents_created stat — the shared tail of both rebuild paths.
void record_rebuild_stats(IncrementalRebuildResult &result, const Tree &tree,
                          const std::vector<NodeId> &new_internals, std::size_t empty_cnt,
                          std::size_t reused_cnt) {
    std::size_t wrappers = 0;
    for (NodeId id : new_internals) {
        const Node &n = tree.node(id);
        if (n.child_ids.size() == 1 && tree.node(n.child_ids[0]).is_leaf) ++wrappers;
    }
    result.wrappers_created = wrappers;
    result.parents_created = new_internals.size() > wrappers ? new_internals.size() - wrappers : 0;
    result.empty_nodes = empty_cnt;
    result.reused_nodes = reused_cnt;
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
    // Uses the shared CosineEngine (same norms (double), epsilon, >0 clamp,
    // comparator (sim desc, id asc), dedup via sorted edge_set, symmetric
    // adjacency sorted asc) — bit-identical by construction.
    const std::size_t n = new_centroids.size();
    Graph graph;
    graph.adj.assign(n, {});
    if (n == 0 || k_neighbors == 0) {
        return graph;
    }
    // Validate dimensions like knn_graph (fail fast on mismatch).
    require_same_dimensions(new_centroids, "patch_knn_graph");
    if (old_pos_of_new.size() != n) {
        // Contract violation: old_pos_of_new must map one entry per new vertex;
        // fallback to a full recompute to preserve bit-identical correctness.
        return knn_graph(new_centroids, k_neighbors);
    }
    if (old_graph.adj.size() != old_centroids.size()) {
        // A short/absent old adjacency (a partial or legacy oracle record) cannot
        // be patched: every clean vertex whose old row is missing would silently
        // contribute NO edges, breaking the bit-identical-to-knn_graph guarantee.
        // Fall back to the full recompute, exactly like the position-map guard.
        return knn_graph(new_centroids, k_neighbors);
    }
    // Complete graph path: k >= n-1 is O(n²) anyway, delegate to knn_graph for
    // bit-identical complete handling.
    if (k_neighbors >= n - 1) {
        return knn_graph(new_centroids, k_neighbors);
    }

    // Shared cosine machinery (same norms (double), epsilon, >0 clamp as
    // knn_graph — bit-identical by construction).
    CosineEngine engine(new_centroids);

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

    std::vector<std::pair<float, std::size_t>> candidates;
    candidates.reserve(n - 1);

    // (a) For each dirty i, compute its top-k over all j.
    for (const std::size_t i : dirty) {
        collect_similarity_candidates(i, engine, candidates);
        emit_top_k(candidates, k_neighbors, i, edge_set);
    }

    // (b) For each clean j, decide if recompute is needed.
    for (std::size_t j = 0; j < n; ++j) {
        if (is_dirty[j]) continue;  // already handled
        const std::size_t p = old_pos_of_new[j];
        bool needs_recompute = false;
        // Check if any dirty has positive similarity to j (potential eviction).
        for (const std::size_t d : dirty) {
            const float s = engine.cosine(j, d);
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
            collect_similarity_candidates(j, engine, candidates);
            emit_top_k(candidates, k_neighbors, j, edge_set);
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
                const float s = engine.cosine(j, q);
                if (s > 0.0F) candidates.emplace_back(s, q);
            }
            emit_top_k(candidates, k_neighbors, j, edge_set);
        }
    }

    finalize_edges(graph, edge_set, engine);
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
        per.knn_adjacency = persist_graph(g);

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

    // Former-parent reuse snapshot (ADR-0023 Decision 6) — consumed ONLY by the
    // flag-gated former-parent candidate set in run_reuse_gate (the identical-
    // children fast-path reads the live tree instead). With
    // kFormerParentReuseEnabled == false (the shipped configuration) the whole
    // snapshot is compiled out: nothing reads these maps, and materializing them
    // would copy every internal node's summary string and d_emb-dim embedding
    // (three hash maps of the whole internal arena) on every dirty pass.
    // Flipping the flag restores it.
    std::unordered_map<NodeId, std::string> old_text;
    std::unordered_map<NodeId, Embedding> old_emb;
    std::unordered_map<NodeId, NodeId> old_parent_of;
    if constexpr (kFormerParentReuseEnabled) {
        try {
            for (NodeId id : setr::core::collect_all_ids(tree)) {
                const Node &n = tree.node(id);
                if (!n.is_leaf) {
                    old_text[id] = n.text;
                    old_emb[id] = n.own_embedding;
                    for (const NodeId cid : n.child_ids) {
                        old_parent_of[cid] = id;
                    }
                }
            }
        } catch (const std::out_of_range &) {
            // Corrupt arena (an out-of-range id reached through child_ids): the
            // snapshot is unavailable, so degrade to no reuse candidates — the
            // structural rebuild repairs the tree. ONLY this documented
            // corruption is swallowed; bad_alloc, logic_error and any future
            // failure propagate.
            std::fprintf(stderr, "incremental_rebuild: former-parent snapshot unavailable "
                                 "(out-of-range arena id); rebuilding with no reuse candidates\n");
            old_text.clear();
            old_emb.clear();
            old_parent_of.clear();
        }
    }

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
        apply_reuse_gate_and_dp(tree, new_internals, old_text, old_emb, old_parent_of, d_emb,
                                opts.faithfulness_threshold, empty_cnt, reused_cnt);

        // The fidelity DP runs INSIDE the rebuild now (moved from
        // maintenance_pass): the recorded member_centroids are the clustering
        // centroids (level 0 empty), and the faithfulness pass downstream reads
        // fresh fidelity.
        hierarchy = build_hierarchy_state(tree, ch, opts.k_neighbors, opts.resolution);

        result.levels_rebuilt = ch.levels.size() > 0 ? ch.levels.size() - 1 : 0;
        record_rebuild_stats(result, tree, new_internals, empty_cnt, reused_cnt);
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
        // NOT REACHABLE for insert-driven passes today: a dirty level 0 always
        // materializes at least one fresh arena id into level 1 (the piece holding
        // the new leaf is re-created, or the leaf is carried as a singleton), and
        // each level above carries that fresh id upward, so `affected` is never
        // empty above level 0. Kept for future mutation kinds (e.g. deletion or
        // persisted-centroid churn) where an upper level can go clean.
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
        // cap. The cap is the single fixed kMaxLevels (16) on the CLUSTERING LEVEL
        // index: it fires at level kMaxLevels - 1 regardless of the members'
        // subtree_depth, so it is the only bound that can ever decide (an
        // additional `level > height + kMaxLevels` arm could never be reached
        // first, and was removed). A final root over ALL current members (leaf
        // members wrapped iff the set mixes leaves and internals) is created,
        // made the arena root, and recorded as the final root level.
        const bool no_progress = community_count >= members.size();
        const bool cap_reached = level + 1 == kMaxLevels;
        if (no_progress || cap_reached) {
            std::vector<NodeId> root_children = members;
            std::vector<Embedding> root_child_centroids = centroids;
            if (mixes_leaves_and_internals(tree, root_children)) {
                auto [wrapped, wrapped_centroids] = wrap_leaf_members(
                    tree, root_children, root_child_centroids, d_emb, "incremental_rebuild");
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
    apply_reuse_gate_and_dp(tree, new_internals, old_text, old_emb, old_parent_of, d_emb,
                            opts.faithfulness_threshold, empty_cnt, reused_cnt);

    // 5. Assemble the new oracle (rebuilt levels + the copied clean tail) and
    // the result stats.
    hierarchy = HierarchyState{std::move(new_levels)};
    result.levels_rebuilt = levels_rebuilt;
    record_rebuild_stats(result, tree, new_internals, empty_cnt, reused_cnt);
    return result;
}

}  // namespace setr::maintain
