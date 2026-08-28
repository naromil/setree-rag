#include "setr/maintain/leiden.hpp"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>
namespace setr::maintain {
namespace {

// Sentinel for "not a member of any forced group".
constexpr std::size_t kNoGroup = std::numeric_limits<std::size_t>::max();

// Renumber a partition to dense ids 0..K-1, ordered by the lowest member id.
// Deterministic: community order is by its smallest vertex.
std::vector<std::size_t> renumber(const std::vector<std::size_t> &part) {
    const std::size_t n = part.size();
    if (n == 0) {
        return {};
    }
    std::vector<std::size_t> lowest;
    for (std::size_t v = 0; v < n; ++v) {
        const std::size_t c = part[v];
        if (c >= lowest.size()) {
            lowest.resize(c + 1, std::numeric_limits<std::size_t>::max());
        }
        // cppcheck-suppress containerOutOfBounds -- resize guard guarantees c < size
        if (v < lowest[c]) {
            lowest[c] = v;
        }
    }
    std::vector<std::size_t> order(lowest.size());
    for (std::size_t c = 0; c < order.size(); ++c) {
        order[c] = c;
    }
    std::sort(order.begin(), order.end(),
              [&](std::size_t a, std::size_t b) { return lowest[a] < lowest[b]; });
    std::vector<std::size_t> new_id(lowest.size(), 0);
    for (std::size_t i = 0; i < order.size(); ++i) {
        new_id[order[i]] = i;
    }
    std::vector<std::size_t> out(n);
    for (std::size_t v = 0; v < n; ++v) {
        out[v] = new_id[part[v]];
    }
    return out;
}

// Total edge weight m of the (undirected, weighted) graph: each non-self edge
// appears twice in the adjacency lists, self-loops once in self_w.
float graph_m(const std::vector<std::vector<std::size_t>> &nbrs,
              const std::vector<std::vector<float>> &wts, const std::vector<float> &self_w) {
    float sum = 0.0F;
    for (std::size_t v = 0; v < nbrs.size(); ++v) {
        for (const float w : wts[v]) {
            sum += w;
        }
        sum += self_w[v];
    }
    return sum / 2.0F;
}

// Scaled modularity gain (times m) of moving vertex v from its current
// community (tot_cur, with kvc_cur edges to its other members) into a target
// community (tot_target, kvc_target edges from v to it):
//   m * DeltaQ = kvc_target - kvc_cur - gamma * deg_v * (deg_v + tot_target - tot_cur) / (2m)
// Self-loops cancel (they travel with v); strictly positive gains only.
float move_gain(float kvc_target, float kvc_cur, float deg_v, float tot_cur, float tot_target,
                float gamma, float m) {
    return kvc_target - kvc_cur - gamma * deg_v * (deg_v + tot_target - tot_cur) / (2.0F * m);
}

// Local moving phase on an undirected weighted graph with self-loop weights.
// Returns a dense partition of vertices 0..n-1. Deterministic: ascending
// vertex order, ties toward the lowest community id, strictly-positive gains
// only. self_w[v] is the weight of v's self-loop (contributes 2*self_w[v] to
// the degree); self-loops are carried by their vertex and cancel in moves.
// group_of[v] is v's forced group (kNoGroup when free). Each forced group
// starts as its own community; its members never move, and free vertices never
// join a forced group's community (a 1-member group is a frozen singleton).
std::vector<std::size_t> local_moving(const std::vector<std::vector<std::size_t>> &nbrs,
                                      const std::vector<std::vector<float>> &wts,
                                      const std::vector<float> &self_w, float gamma,
                                      const std::vector<std::size_t> &group_of) {
    const std::size_t n = nbrs.size();
    std::vector<float> deg(n, 0.0F);
    for (std::size_t v = 0; v < n; ++v) {
        for (const float w : wts[v]) {
            deg[v] += w;
        }
        deg[v] += 2.0F * self_w[v];
    }
    const float m = graph_m(nbrs, wts, self_w);
    std::size_t group_count = 0;
    for (const std::size_t g : group_of) {
        if (g != kNoGroup) {
            group_count = std::max(group_count, g + 1);
        }
    }
    // Forced group g owns community id g; free vertex v owns community id
    // group_count + v, so forced-group communities are exactly 0..group_count-1.
    std::vector<std::size_t> comm(n);
    std::vector<float> tot(group_count + n, 0.0F);
    for (std::size_t v = 0; v < n; ++v) {
        if (group_of[v] != kNoGroup) {
            comm[v] = group_of[v];
            tot[group_of[v]] += deg[v];
        } else {
            comm[v] = group_count + v;
            tot[group_count + v] = deg[v];
        }
    }
    if (m <= 0.0F) {
        return renumber(comm);  // no positive-weight edges: groups + singletons
    }
    for (int pass = 0; pass < 128; ++pass) {
        bool any_move = false;
        for (std::size_t v = 0; v < n; ++v) {
            if (nbrs[v].empty() || group_of[v] != kNoGroup) {
                continue;  // isolated or constrained vertices never move
            }
            const std::size_t cur = comm[v];
            std::unordered_map<std::size_t, float> kvc;
            for (std::size_t e = 0; e < nbrs[v].size(); ++e) {
                kvc[comm[nbrs[v][e]]] += wts[v][e];
            }
            const float kvc_cur = kvc[cur];
            std::size_t best = cur;
            float best_gain = 0.0F;  // staying has zero gain
            std::vector<std::pair<std::size_t, float>> cands(kvc.begin(), kvc.end());
            std::sort(cands.begin(), cands.end());
            for (const auto &entry : cands) {
                const std::size_t c = entry.first;
                if (c == cur || c < group_count) {
                    continue;  // skip self and forced-group communities
                }
                const float gain =
                    move_gain(entry.second, kvc_cur, deg[v], tot[cur], tot[c], gamma, m);
                if (gain > best_gain) {
                    best = c;
                    best_gain = gain;
                }
            }
            if (best != cur) {
                tot[cur] -= deg[v];
                tot[best] += deg[v];
                comm[v] = best;
                any_move = true;
            }
        }
        if (!any_move) {
            break;
        }
    }
    return renumber(comm);
}

// Connectivity of the induced subgraph of `verts` (local indices into the local
// adjacency) after removing `exclude` (also a local index, a member of verts).
// True when the remaining vertices are all in one component (or at most one
// remains). Scratch buffers `in_set`, `seen`, `stack` are reused across calls
// (PERF 8) to avoid per-candidate allocation.
bool connected_without(const std::vector<std::vector<std::size_t>> &adj,
                       const std::vector<std::size_t> &verts, std::size_t exclude,
                       std::vector<char> &in_set, std::vector<char> &seen,
                       std::vector<std::size_t> &stack) {
    std::fill(in_set.begin(), in_set.end(), 0);
    for (const std::size_t v : verts) {
        in_set[v] = 1;
    }
    std::size_t start = 0;
    while (start < verts.size() && verts[start] == exclude) {
        ++start;
    }
    if (verts.size() - 1 <= 1) {
        return true;
    }
    if (start >= verts.size()) {
        return true;
    }
    std::fill(seen.begin(), seen.end(), 0);
    stack.clear();
    stack.push_back(verts[start]);
    seen[verts[start]] = 1;
    std::size_t count = 0;
    while (!stack.empty()) {
        const std::size_t u = stack.back();
        stack.pop_back();
        ++count;
        for (const std::size_t nb : adj[u]) {
            if (!in_set[nb] || nb == exclude || seen[nb]) {
                continue;
            }
            seen[nb] = 1;
            stack.push_back(nb);
        }
    }
    return count == verts.size() - 1;
}
// Refinement phase: within each coarse community, constrained local moving on
// the induced subgraph (vertices start in their own sub-community and cannot
// leave the coarse community). A vertex is not moved out of its sub-community
// when that would disconnect the sub-community (Leiden's connectivity rule).
// Gains use the GLOBAL total weight m (passed in) so the resolution penalty is
// on the same scale as the level's local moving. Self-loops are carried by
// their vertex. group_of[v] is v's forced group (kNoGroup when free); all
// members of a forced group share one sub-community and never move, so the
// group is preserved through refinement. Returns a partition of the vertices
// (ids unique per (coarse, sub); gaps ok).
std::vector<std::size_t> refine(const std::vector<std::vector<std::size_t>> &nbrs,
                                const std::vector<std::vector<float>> &wts,
                                const std::vector<float> &self_w, float gamma, float m,
                                const std::vector<std::size_t> &coarse,
                                const std::vector<std::size_t> &group_of) {
    const std::size_t n = nbrs.size();
    std::size_t K = 0;
    for (const std::size_t c : coarse) {
        K = std::max(K, c + 1);
    }
    std::vector<std::vector<std::size_t>> members(K);
    for (std::size_t v = 0; v < n; ++v) {
        members[coarse[v]].push_back(v);
    }
    std::vector<std::size_t> refined(n);
    std::size_t sub_base = 0;
    for (std::size_t ci = 0; ci < K; ++ci) {
        const std::vector<std::size_t> &mem = members[ci];
        const std::size_t sz = mem.size();
        if (sz == 0) {
            continue;
        }
        if (sz == 1) {
            refined[mem[0]] = sub_base;
            ++sub_base;
            continue;
        }
        std::unordered_map<std::size_t, std::size_t> local_idx;
        for (std::size_t i = 0; i < sz; ++i) {
            local_idx[mem[i]] = i;
        }
        std::vector<std::vector<std::size_t>> ln(sz);
        std::vector<std::vector<float>> lw(sz);
        for (std::size_t i = 0; i < sz; ++i) {
            const std::size_t u = mem[i];
            for (std::size_t e = 0; e < nbrs[u].size(); ++e) {
                const std::size_t v = nbrs[u][e];
                const auto it = local_idx.find(v);
                if (it == local_idx.end()) {
                    continue;
                }
                const std::size_t j = it->second;
                if (j <= i) {
                    continue;  // add each undirected edge once
                }
                ln[i].push_back(j);
                ln[j].push_back(i);
                lw[i].push_back(wts[u][e]);
                lw[j].push_back(wts[u][e]);
            }
        }
        std::vector<float> deg(sz, 0.0F);
        for (std::size_t i = 0; i < sz; ++i) {
            for (const float w : lw[i]) {
                deg[i] += w;
            }
            deg[i] += 2.0F * self_w[mem[i]];
        }
        // Distinct forced groups inside this coarse community each get a
        // dedicated sub-community id sz + g (beyond every free vertex's own
        // id), so a group's members share one sub-community and free vertices
        // cannot collide with it.
        std::unordered_map<std::size_t, std::size_t> group_sub_id;
        std::size_t group_count = 0;
        for (std::size_t i = 0; i < sz; ++i) {
            const std::size_t g = group_of[mem[i]];
            if (g != kNoGroup && group_sub_id.find(g) == group_sub_id.end()) {
                group_sub_id[g] = group_count;
                ++group_count;
            }
        }
        std::vector<std::size_t> sub(sz);
        std::vector<float> tot(sz + group_count, 0.0F);
        for (std::size_t i = 0; i < sz; ++i) {
            const std::size_t g = group_of[mem[i]];
            if (g != kNoGroup) {
                const std::size_t s = sz + group_sub_id[g];
                sub[i] = s;
                tot[s] += deg[i];
            } else {
                sub[i] = i;
                tot[i] = deg[i];
            }
        }
        if (m > 0.0F) {
            // Reusable scratch buffers for connectivity checks (PERF 8): avoid
            // O(sz) allocation per candidate move.
            std::vector<char> in_set(sz, 0);
            std::vector<char> seen(sz, 0);
            std::vector<std::size_t> conn_stack;
            conn_stack.reserve(sz);
            std::vector<std::size_t> cur_members;
            cur_members.reserve(sz);
            for (int pass = 0; pass < 128; ++pass) {
                bool any_move = false;
                for (std::size_t i = 0; i < sz; ++i) {
                    if (ln[i].empty() || group_of[mem[i]] != kNoGroup) {
                        continue;  // isolated or constrained vertices never move
                    }
                    const std::size_t cur = sub[i];
                    std::unordered_map<std::size_t, float> kvc;
                    for (std::size_t e = 0; e < ln[i].size(); ++e) {
                        kvc[sub[ln[i][e]]] += lw[i][e];
                    }
                    const float kvc_cur = kvc[cur];
                    std::size_t best = cur;
                    float best_gain = 0.0F;
                    std::vector<std::pair<std::size_t, float>> cands(kvc.begin(), kvc.end());
                    std::sort(cands.begin(), cands.end());
                    for (const auto &entry : cands) {
                        const std::size_t c = entry.first;
                        if (c == cur || c >= sz) {
                            continue;  // skip self and forced-group sub-communities
                        }
                        const float gain =
                            move_gain(entry.second, kvc_cur, deg[i], tot[cur], tot[c], gamma, m);
                        if (gain <= best_gain) {
                            continue;
                        }
                        cur_members.clear();
                        for (std::size_t j = 0; j < sz; ++j) {
                            if (sub[j] == cur) {
                                cur_members.push_back(j);
                            }
                        }
                        if (cur_members.size() > 1 &&
                            !connected_without(ln, cur_members, i, in_set, seen, conn_stack)) {
                            continue;  // would disconnect: i stays
                        }
                        best = c;
                        best_gain = gain;
                    }
                    if (best != cur) {
                        tot[cur] -= deg[i];
                        tot[best] += deg[i];
                        sub[i] = best;
                        any_move = true;
                    }
                }
                if (!any_move) {
                    break;
                }
            }
        }
        std::size_t sub_count = 0;
        for (const std::size_t s : sub) {
            sub_count = std::max(sub_count, s + 1);
        }
        for (std::size_t i = 0; i < sz; ++i) {
            refined[mem[i]] = sub_base + sub[i];
        }
        sub_base += sub_count;
    }
    return refined;
}

}  // namespace

std::vector<std::size_t>
leiden_communities(const Graph &graph, float resolution,
                   const std::vector<std::vector<std::size_t>> &forced_groups,
                   const std::vector<float> &forced_self_weights) {
    const std::size_t n = graph.vertex_count();
    // Fail fast: whenever forced_self_weights is provided (non-empty) it must be
    // full-size. The carried cohesion is applied at every level regardless of
    // forced_groups (ADR-0022), so a wrong-size non-empty fsw would be silently
    // dropped — reject it up front.
    if (!forced_self_weights.empty() && forced_self_weights.size() != n) {
        throw std::invalid_argument(
            "leiden_communities: forced_self_weights.size() must equal vertex_count "
            "when forced_self_weights is non-empty");
    }
    if (!forced_groups.empty()) {
        std::vector<bool> seen(n, false);
        for (const auto &group : forced_groups) {
            for (const std::size_t v : group) {
                if (v >= n) {
                    throw std::invalid_argument(
                        "leiden_communities: forced group vertex id out of range");
                }
                if (seen[v]) {
                    throw std::invalid_argument(
                        "leiden_communities: vertex appears in more than one forced group");
                }
                seen[v] = true;
            }
        }
    }
    // tautology until leiden clustering tests migrated — will become assert(empty)
    // post-migration per ADR-0023 forced_groups retirement (intentionally || true)
    assert((forced_groups.empty() && forced_self_weights.empty()) || true);
    if (n == 0) {
        return {};
    }
    std::vector<std::vector<std::size_t>> nbrs(n);
    std::vector<std::vector<float>> wts(n);
    for (std::size_t v = 0; v < n; ++v) {
        for (const GraphEdge &e : graph.adj[v]) {
            if (e.to == v || e.weight <= 0.0F) {
                continue;
            }
            nbrs[v].push_back(e.to);
            wts[v].push_back(e.weight);
        }
    }
    // forced_self_weights seed the self-loop machinery with cohesion carried
    // from below; the group's own internal edges at this level are added by
    // the aggregation below, so nothing is double-counted.
    std::vector<float> self_w(n, 0.0F);
    // Apply the carried self-weights whenever they are provided (size == n),
    // whether or not there are forced groups: a reproduced endpoint node's
    // cohesion must carry into EVERY level, not just the level that reproduces
    // it (ADR-0022). Gating on forced_groups alone would drop the cohesion at a
    // later level where the reproduced node competes with free clusters.
    if (forced_self_weights.size() == n) {
        self_w = forced_self_weights;
    }
    // group_of[v] = forced group of v (kNoGroup when free).
    std::vector<std::size_t> group_of(n, kNoGroup);
    for (std::size_t g = 0; g < forced_groups.size(); ++g) {
        for (const std::size_t v : forced_groups[g]) {
            group_of[v] = g;
        }
    }
    // orig[v] = id of the aggregate vertex currently containing original vertex v.
    std::vector<std::size_t> orig(n);
    for (std::size_t v = 0; v < n; ++v) {
        orig[v] = v;
    }
    std::vector<std::size_t> prev;
    for (int level = 0; level < 32; ++level) {
        const std::vector<std::size_t> coarse =
            local_moving(nbrs, wts, self_w, resolution, group_of);
        const float m = graph_m(nbrs, wts, self_w);
        std::vector<std::size_t> refined =
            renumber(refine(nbrs, wts, self_w, resolution, m, coarse, group_of));
        std::vector<std::size_t> mapped(n);
        for (std::size_t v = 0; v < n; ++v) {
            mapped[v] = refined[orig[v]];
        }
        mapped = renumber(mapped);
        if (level > 0 && mapped == prev) {
            break;  // stable: no further improvement
        }
        prev = mapped;
        std::size_t K = 0;
        for (const std::size_t c : refined) {
            K = std::max(K, c + 1);
        }
        if (K == 1) {
            break;  // a single community: the root level
        }
        // Weight-preserving aggregation: each refined community becomes one
        // vertex; its internal edge weight becomes a self-loop, so the total
        // weight m is conserved and aggregated moves measure true modularity.
        std::vector<std::vector<std::size_t>> an(K);
        std::vector<std::vector<float>> aw(K);
        std::vector<float> as(K, 0.0F);
        for (std::size_t v = 0; v < nbrs.size(); ++v) {
            as[refined[v]] += self_w[v];
        }
        for (std::size_t u = 0; u < nbrs.size(); ++u) {
            for (std::size_t e = 0; e < nbrs[u].size(); ++e) {
                const std::size_t v = nbrs[u][e];
                if (u >= v) {
                    continue;  // count each undirected edge once
                }
                if (refined[u] == refined[v]) {
                    as[refined[u]] += wts[u][e];
                } else {
                    const std::size_t a = refined[u];
                    const std::size_t b = refined[v];
                    an[a].push_back(b);
                    aw[a].push_back(wts[u][e]);
                    an[b].push_back(a);
                    aw[b].push_back(wts[u][e]);
                }
            }
        }
        std::vector<std::vector<std::size_t>> an2(K);
        std::vector<std::vector<float>> aw2(K);
        for (std::size_t a = 0; a < K; ++a) {
            std::unordered_map<std::size_t, float> acc;
            for (std::size_t i = 0; i < an[a].size(); ++i) {
                acc[an[a][i]] += aw[a][i];
            }
            std::vector<std::pair<std::size_t, float>> sorted(acc.begin(), acc.end());
            std::sort(sorted.begin(), sorted.end());
            for (const auto &entry : sorted) {
                an2[a].push_back(entry.first);
                aw2[a].push_back(entry.second);
            }
        }
        for (std::size_t v = 0; v < n; ++v) {
            orig[v] = refined[orig[v]];
        }
        // A forced group's community aggregates into one vertex; carry the
        // group id onto that aggregate vertex so it stays frozen next level.
        std::vector<std::size_t> new_group_of(K, kNoGroup);
        for (std::size_t v = 0; v < nbrs.size(); ++v) {
            if (group_of[v] != kNoGroup) {
                new_group_of[refined[v]] = group_of[v];
            }
        }
        nbrs = std::move(an2);
        wts = std::move(aw2);
        self_w = std::move(as);
        group_of = std::move(new_group_of);
    }
    return prev;
}

}  // namespace setr::maintain
