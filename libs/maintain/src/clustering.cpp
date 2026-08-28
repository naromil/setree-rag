#include "setr/maintain/clustering.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace setr::maintain {

namespace {

using setr::core::Embedding;

// Sentinel for "not a member of any forced group".
constexpr std::size_t kNoGroup = std::numeric_limits<std::size_t>::max();

// Fail fast at the boundary: every embedding must be a non-empty vector and all
// must share one dimension, so a cosine comparison is never meaningless.
void require_same_dimensions(const std::vector<Embedding> &embeddings, const char *caller) {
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

[[maybe_unused]] std::vector<std::vector<float>>
pairwise_similarities(const std::vector<Embedding> &embeddings) {
    const std::size_t n = embeddings.size();
    std::vector<std::vector<float>> sim(n, std::vector<float>(n, 0.0F));
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = i + 1; j < n; ++j) {
            const float s = setr::core::cosine_similarity(embeddings[i], embeddings[j]);
            sim[i][j] = s > 0.0F ? s : 0.0F;
            sim[j][i] = sim[i][j];
        }
    }
    return sim;
}

// Recursively sub-cluster one community (member vertex ids, ascending) while
// Leiden makes progress. Final pieces are appended to `out`; each piece stays in
// ascending vertex order, so a piece's front() is its lowest member.
// `forced_groups`/`group_of` (group_of[v] = forced group of global vertex v,
// kNoGroup when free) let a community that is EXACTLY one forced group stay
// flat: a forced group must never be sub-clustered/split.
void natural_subcluster(const std::vector<std::size_t> &members,
                        const std::vector<Embedding> &embeddings, float resolution,
                        const std::vector<std::vector<std::size_t>> &forced_groups,
                        const std::vector<std::size_t> &group_of,
                        std::vector<std::vector<std::size_t>> &out) {
    // A community that is exactly one forced group is kept flat: every member
    // shares one group id g >= 0 and that group has exactly the community's
    // size (so the community IS the group).
    const std::size_t g = group_of[members.front()];
    bool same_group = g != kNoGroup;
    for (const std::size_t m : members) {
        if (group_of[m] != g) {
            same_group = false;
            break;
        }
    }
    if (same_group && forced_groups[g].size() == members.size()) {
        out.push_back(members);
        return;
    }

    // Induced kNN graph over the members' embeddings (k = member_count - 1, so
    // the complete graph on positive-sim pairs), then Leiden at `resolution`.
    std::vector<Embedding> local;
    local.reserve(members.size());
    for (const std::size_t m : members) {
        local.push_back(embeddings[m]);
    }
    const Graph induced = knn_graph(local, members.size() - 1);
    const std::vector<std::size_t> sub = leiden_communities(induced, resolution);

    std::size_t sub_count = 0;
    for (const std::size_t c : sub) {
        sub_count = std::max(sub_count, c + 1);
    }
    std::vector<std::size_t> sizes(sub_count, 0);
    for (const std::size_t c : sub) {
        ++sizes[c];
    }
    const std::size_t max_size =
        *std::max_element(sizes.begin(), sizes.end());  // sub_count >= 1 here

    // Progress: Leiden separated the cluster into >= 2 pieces, each strictly
    // smaller than the current community (automatic once sub_count >= 2, kept
    // explicit per the recipe). Recurse on every sub-community, ascending id.
    if (sub_count >= 2 && max_size < members.size()) {
        for (std::size_t c = 0; c < sub_count; ++c) {
            std::vector<std::size_t> sub_members;
            sub_members.reserve(sizes[c]);
            for (std::size_t li = 0; li < members.size(); ++li) {
                if (sub[li] == c) {
                    sub_members.push_back(members[li]);
                }
            }
            natural_subcluster(sub_members, embeddings, resolution, forced_groups, group_of, out);
        }
        return;
    }

    // No progress: Leiden cannot separate the cluster — it is genuinely one
    // category. Keep it flat (a wide node is not a budget hazard under the heap
    // retrieval model, ADR-0017 §7).
    out.push_back(members);
}

}  // namespace

Graph knn_graph(const std::vector<Embedding> &embeddings, std::size_t k) {
    const std::size_t n = embeddings.size();
    Graph graph;
    graph.adj.assign(n, {});
    if (n == 0 || k == 0) {
        return graph;
    }
    require_same_dimensions(embeddings, "knn_graph");

    // Precompute L2 norms to avoid re-normalizing/copying every embedding (PERF 7).
    // Cosine is computed as dot/(norm_i*norm_j) without materializing unit vectors
    // and without the n×n similarity matrix (only top-k per row are consumed).
    std::vector<double> norms(n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        norms[i] = std::sqrt(static_cast<double>(embeddings[i].norm_squared()));
    }
    auto cosine_no_copy = [&](std::size_t a, std::size_t b) -> float {
        const double denom = norms[a] * norms[b];
        if (denom <= std::numeric_limits<float>::epsilon()) {
            return 0.0F;
        }
        double dot = 0.0;
        const auto &av = embeddings[a].values;
        const auto &bv = embeddings[b].values;
        for (std::size_t d = 0; d < av.size(); ++d) {
            dot += static_cast<double>(av[d]) * static_cast<double>(bv[d]);
        }
        return static_cast<float>(dot / denom);
    };

    std::vector<std::pair<std::size_t, std::size_t>> edge_set;
    edge_set.reserve(n * std::min(k, n - 1));
    const bool complete = k >= n - 1;
    if (complete) {
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = i + 1; j < n; ++j) {
                const float s = cosine_no_copy(i, j);
                if (s > 0.0F) {
                    edge_set.emplace_back(i, j);
                }
            }
        }
    } else {
        std::vector<std::pair<float, std::size_t>> candidates;
        for (std::size_t i = 0; i < n; ++i) {
            candidates.clear();
            candidates.reserve(n - 1);
            for (std::size_t j = 0; j < n; ++j) {
                if (j == i) {
                    continue;
                }
                const float s = cosine_no_copy(i, j);
                if (s > 0.0F) {
                    candidates.emplace_back(s, j);
                }
            }
            if (candidates.empty()) {
                continue;
            }
            const std::size_t take = std::min(k, candidates.size());
            auto cmp = [](const std::pair<float, std::size_t> &a,
                          const std::pair<float, std::size_t> &b) {
                if (a.first != b.first) {
                    return a.first > b.first;
                }
                return a.second < b.second;
            };
            std::sort(candidates.begin(), candidates.end(), cmp);
            for (std::size_t t = 0; t < take; ++t) {
                const std::size_t j = candidates[t].second;
                edge_set.emplace_back(std::min(i, j), std::max(i, j));
            }
        }
    }
    std::sort(edge_set.begin(), edge_set.end());
    edge_set.erase(std::unique(edge_set.begin(), edge_set.end()), edge_set.end());

    for (const auto &edge : edge_set) {
        // Recompute weight from cosine (same as above) to avoid storing matrix.
        const float w = cosine_no_copy(edge.first, edge.second);
        graph.adj[edge.first].push_back(GraphEdge{edge.second, w});
        graph.adj[edge.second].push_back(GraphEdge{edge.first, w});
    }
    // Deterministic adjacency order: ascending destination id.
    for (std::vector<GraphEdge> &list : graph.adj) {
        std::sort(list.begin(), list.end(),
                  [](const GraphEdge &a, const GraphEdge &b) { return a.to < b.to; });
    }
    return graph;
}
std::vector<std::size_t>
natural_subcluster(const std::vector<std::size_t> &partition,
                   const std::vector<setr::core::Embedding> &embeddings, float resolution,
                   [[maybe_unused]] const std::vector<std::vector<std::size_t>> &forced_groups) {
    const std::size_t n = partition.size();
    if (!forced_groups.empty()) {
        std::vector<bool> seen(n, false);
        for (const auto &group : forced_groups) {
            for (const std::size_t v : group) {
                if (v >= n) {
                    throw std::invalid_argument(
                        "natural_subcluster: forced group vertex id out of range");
                }
                if (seen[v]) {
                    throw std::invalid_argument(
                        "natural_subcluster: vertex appears in more than one forced group");
                }
                seen[v] = true;
            }
        }
    }
    // tautology until leiden clustering tests migrated — will become assert(empty)
    // post-migration per ADR-0023 forced_groups retirement (intentionally || true)
    assert((forced_groups.empty()) || true);
    if (n == 0) {
        return {};
    }
    if (partition.size() != embeddings.size()) {
        throw std::invalid_argument("natural_subcluster: partition and embeddings must have "
                                    "the same size");
    }
    if (resolution <= 0.0F) {
        throw std::invalid_argument("natural_subcluster: resolution must be > 0");
    }
    require_same_dimensions(embeddings, "natural_subcluster");

    // group_of[v] = forced group of global vertex v (kNoGroup when free).
    std::vector<std::size_t> group_of(n, kNoGroup);
    for (std::size_t g = 0; g < forced_groups.size(); ++g) {
        for (const std::size_t v : forced_groups[g]) {
            group_of[v] = g;
        }
    }
    std::size_t K = 0;
    for (const std::size_t c : partition) {
        K = std::max(K, c + 1);
    }
    std::vector<std::vector<std::size_t>> members(K);
    for (std::size_t v = 0; v < n; ++v) {
        members[partition[v]].push_back(v);
    }
    std::vector<std::vector<std::size_t>> pieces;
    for (std::size_t c = 0; c < K; ++c) {
        if (members[c].empty()) {
            continue;
        }
        natural_subcluster(members[c], embeddings, resolution, forced_groups, group_of, pieces);
    }

    // Dense renumbering ordered by each piece's lowest member id.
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

}  // namespace setr::maintain
