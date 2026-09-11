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
std::vector<std::size_t> local_moving(const std::vector<std::vector<std::size_t>> &nbrs,
                                      const std::vector<std::vector<float>> &wts,
                                      const std::vector<float> &self_w, float gamma) {
    const std::size_t n = nbrs.size();
    std::vector<float> deg(n, 0.0F);
    for (std::size_t v = 0; v < n; ++v) {
        for (const float w : wts[v]) {
            deg[v] += w;
        }
        deg[v] += 2.0F * self_w[v];
    }
    const float m = graph_m(nbrs, wts, self_w);
    // Vertex v owns community id v.
    std::vector<std::size_t> comm(n);
    std::vector<float> tot(n, 0.0F);
    for (std::size_t v = 0; v < n; ++v) {
        comm[v] = v;
        tot[v] = deg[v];
    }
    if (m <= 0.0F) {
        return renumber(comm);  // no positive-weight edges: singletons
    }
    // Reusable per-vertex scratch (PERF 5b): kvc_acc is indexed by community id
    // (comm values stay dense in [0, n)), kvc_touched lists exactly the ids written
    // since the last reset, and cand_ids is the ascending candidate list. Sized
    // ONCE for the whole call, so no hash map or candidate vector is allocated per
    // vertex per pass. The accumulation order (edges ascending, one float add per
    // edge), the candidate order (ascending community id) and the gains are
    // unchanged — bit-identical to the map-based version. A community with no
    // incident edge reads 0, exactly as the map's default-constructed entry did.
    std::vector<float> kvc_acc(n, 0.0F);
    std::vector<char> kvc_touched_flag(n, 0);
    std::vector<std::size_t> kvc_touched;
    std::vector<std::size_t> cand_ids;
    kvc_touched.reserve(n);
    cand_ids.reserve(n);
    for (int pass = 0; pass < 128; ++pass) {
        bool any_move = false;
        for (std::size_t v = 0; v < n; ++v) {
            if (nbrs[v].empty()) {
                continue;  // isolated vertices never move
            }
            const std::size_t cur = comm[v];
            for (std::size_t e = 0; e < nbrs[v].size(); ++e) {
                const std::size_t c = comm[nbrs[v][e]];
                if (kvc_touched_flag[c] == 0) {
                    kvc_touched_flag[c] = 1;
                    kvc_touched.push_back(c);
                }
                kvc_acc[c] += wts[v][e];
            }
            const float kvc_cur = kvc_acc[cur];
            std::size_t best = cur;
            float best_gain = 0.0F;  // staying has zero gain
            cand_ids.assign(kvc_touched.begin(), kvc_touched.end());
            std::sort(cand_ids.begin(), cand_ids.end());
            for (const std::size_t c : cand_ids) {
                if (c == cur) {
                    continue;  // skip self
                }
                const float gain =
                    move_gain(kvc_acc[c], kvc_cur, deg[v], tot[cur], tot[c], gamma, m);
                if (gain > best_gain) {
                    best = c;
                    best_gain = gain;
                }
            }
            for (const std::size_t c : kvc_touched) {
                kvc_acc[c] = 0.0F;
                kvc_touched_flag[c] = 0;
            }
            kvc_touched.clear();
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
// their vertex. Returns a partition of the vertices (ids unique per (coarse,
// sub); gaps ok).
std::vector<std::size_t> refine(const std::vector<std::vector<std::size_t>> &nbrs,
                                const std::vector<std::vector<float>> &wts,
                                const std::vector<float> &self_w, float gamma, float m,
                                const std::vector<std::size_t> &coarse) {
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
        std::vector<std::size_t> sub(sz);
        std::vector<float> tot(sz, 0.0F);
        for (std::size_t i = 0; i < sz; ++i) {
            sub[i] = i;
            tot[i] = deg[i];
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
            // Reusable per-vertex scratch (PERF 5b): kvc_acc is indexed by
            // sub-community id (sub values stay dense in [0, sz)), kvc_touched the
            // ids written since the last reset, cand_ids the ascending candidate
            // list. Sized ONCE per community, so no hash map or candidate vector
            // is allocated per vertex per pass; accumulation and candidate order
            // are unchanged (bit-identical). cur_members is loop-invariant across
            // a vertex's candidates (sub and cur do not change in the loop), so it
            // is built lazily on the first positive gain instead of per candidate.
            std::vector<float> kvc_acc(sz, 0.0F);
            std::vector<char> kvc_touched_flag(sz, 0);
            std::vector<std::size_t> kvc_touched;
            std::vector<std::size_t> cand_ids;
            kvc_touched.reserve(sz);
            cand_ids.reserve(sz);
            for (int pass = 0; pass < 128; ++pass) {
                bool any_move = false;
                for (std::size_t i = 0; i < sz; ++i) {
                    if (ln[i].empty()) {
                        continue;  // isolated vertices never move
                    }
                    const std::size_t cur = sub[i];
                    for (std::size_t e = 0; e < ln[i].size(); ++e) {
                        const std::size_t c = sub[ln[i][e]];
                        if (kvc_touched_flag[c] == 0) {
                            kvc_touched_flag[c] = 1;
                            kvc_touched.push_back(c);
                        }
                        kvc_acc[c] += lw[i][e];
                    }
                    const float kvc_cur = kvc_acc[cur];
                    std::size_t best = cur;
                    float best_gain = 0.0F;
                    cand_ids.assign(kvc_touched.begin(), kvc_touched.end());
                    std::sort(cand_ids.begin(), cand_ids.end());
                    bool cur_members_ready = false;
                    for (const std::size_t c : cand_ids) {
                        if (c == cur) {
                            continue;  // skip self
                        }
                        const float gain =
                            move_gain(kvc_acc[c], kvc_cur, deg[i], tot[cur], tot[c], gamma, m);
                        if (gain <= best_gain) {
                            continue;
                        }
                        if (!cur_members_ready) {
                            cur_members.clear();
                            for (std::size_t j = 0; j < sz; ++j) {
                                if (sub[j] == cur) {
                                    cur_members.push_back(j);
                                }
                            }
                            cur_members_ready = true;
                        }
                        if (cur_members.size() > 1 &&
                            !connected_without(ln, cur_members, i, in_set, seen, conn_stack)) {
                            continue;  // would disconnect: i stays
                        }
                        best = c;
                        best_gain = gain;
                    }
                    for (const std::size_t c : kvc_touched) {
                        kvc_acc[c] = 0.0F;
                        kvc_touched_flag[c] = 0;
                    }
                    kvc_touched.clear();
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

std::vector<std::size_t> leiden_communities(const Graph &graph, float resolution) {
    const std::size_t n = graph.vertex_count();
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
    std::vector<float> self_w(n, 0.0F);
    // orig[v] = id of the aggregate vertex currently containing original vertex v.
    std::vector<std::size_t> orig(n);
    for (std::size_t v = 0; v < n; ++v) {
        orig[v] = v;
    }
    std::vector<std::size_t> prev;
    for (int level = 0; level < 32; ++level) {
        const std::vector<std::size_t> coarse = local_moving(nbrs, wts, self_w, resolution);
        const float m = graph_m(nbrs, wts, self_w);
        std::vector<std::size_t> refined =
            renumber(refine(nbrs, wts, self_w, resolution, m, coarse));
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
        nbrs = std::move(an2);
        wts = std::move(aw2);
        self_w = std::move(as);
    }
    return prev;
}

}  // namespace setr::maintain
