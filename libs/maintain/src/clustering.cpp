#include "tree_rag/maintain/clustering.hpp"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace tree_rag::maintain {

namespace {

using tree_rag::core::Embedding;

// Fail fast at the boundary: every embedding must be a non-empty vector and all
// must share one dimension, so a cosine comparison is never meaningless.
void require_same_dimensions(const std::vector<Embedding>& embeddings, const char* caller) {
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
            throw std::invalid_argument(std::string(caller) + ": embedding " + std::to_string(i) +
                                        " has dimension " +
                                        std::to_string(embeddings[i].values.size()) +
                                        " but the first embedding has dimension " +
                                        std::to_string(dim));
        }
    }
}

// Full pairwise cosine-similarity matrix, negative similarities clamped to 0
// (negative sims are NOT edges anywhere in the pipeline), diagonal 0 (self-edges
// are never emitted). The matrix is symmetric.
std::vector<std::vector<float>> pairwise_similarities(const std::vector<Embedding>& embeddings) {
    const std::size_t n = embeddings.size();
    std::vector<std::vector<float>> sim(n, std::vector<float>(n, 0.0F));
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = i + 1; j < n; ++j) {
            const float s = tree_rag::core::cosine_similarity(embeddings[i], embeddings[j]);
            sim[i][j] = s > 0.0F ? s : 0.0F;
            sim[j][i] = sim[i][j];
        }
    }
    return sim;
}

// Mean of the member embeddings, UNNORMALIZED (a single member's mean is the
// member's own embedding). Callers have already validated that all embeddings
// share one dimension.
Embedding mean_of_members(const std::vector<Embedding>& embeddings,
                          const std::vector<std::size_t>& members) {
    const std::size_t dim = embeddings.empty() ? 0 : embeddings.front().values.size();
    std::vector<float> acc(dim, 0.0F);
    for (const std::size_t m : members) {
        const std::vector<float>& v = embeddings[m].values;
        for (std::size_t k = 0; k < dim; ++k) {
            acc[k] += v[k];
        }
    }
    const float count = static_cast<float>(members.size());
    for (std::size_t k = 0; k < dim; ++k) {
        acc[k] /= count;
    }
    return Embedding{std::move(acc)};
}

// Mean of EVERY embedding (all indices), unnormalized.
Embedding mean_of_all(const std::vector<Embedding>& embeddings) {
    std::vector<std::size_t> all(embeddings.size());
    std::iota(all.begin(), all.end(), std::size_t{0});
    return mean_of_members(embeddings, all);
}

// Renumber a partition to dense ids 0..K-1, ordered by the lowest member id.
// Deterministic: a community's rank is its smallest vertex. Community ids that no
// vertex references (e.g. communities emptied by a merge) are dropped.
std::vector<std::size_t> renumber_by_lowest_member(const std::vector<std::size_t>& comm) {
    const std::size_t n = comm.size();
    if (n == 0) {
        return {};
    }
    std::size_t K = 0;
    for (const std::size_t c : comm) {
        K = std::max(K, c + 1);
    }
    std::vector<std::size_t> lowest(K, std::numeric_limits<std::size_t>::max());
    for (std::size_t v = 0; v < n; ++v) {
        lowest[comm[v]] = std::min(lowest[comm[v]], v);
    }
    std::vector<std::size_t> order;
    order.reserve(K);
    for (std::size_t c = 0; c < K; ++c) {
        if (lowest[c] != std::numeric_limits<std::size_t>::max()) {
            order.push_back(c);
        }
    }
    std::sort(order.begin(), order.end(),
              [&](std::size_t a, std::size_t b) { return lowest[a] < lowest[b]; });
    std::vector<std::size_t> new_id(K, 0);
    for (std::size_t i = 0; i < order.size(); ++i) {
        new_id[order[i]] = i;
    }
    std::vector<std::size_t> out(n);
    for (std::size_t v = 0; v < n; ++v) {
        out[v] = new_id[comm[v]];
    }
    return out;
}

// Recursively split one community (member vertex ids, ascending) until every
// piece fits under `arity_cap`. Final pieces are appended to `out`; each piece
// stays in ascending vertex order, so a piece's front() is its lowest member.
void split_oversized(const std::vector<std::size_t>& members,
                     const std::vector<Embedding>& embeddings, std::size_t arity_cap,
                     float resolution, std::vector<std::vector<std::size_t>>& out) {
    if (members.size() <= arity_cap) {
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
            split_oversized(sub_members, embeddings, arity_cap, resolution, out);
        }
        return;
    }

    // No progress: similarity-greedy bisection. members.size() > arity_cap >= 1
    // means at least two members, so both seeds always exist, and each half keeps
    // at least its seed — the recursion strictly shrinks and terminates.
    const Embedding centroid = mean_of_all(local);

    // seed1 = the member least similar to the centroid; ties -> lowest vertex id
    // (iteration over ascending members with a strict < keeps the lowest).
    std::size_t seed1 = 0;
    float seed1_cos = std::numeric_limits<float>::infinity();
    for (std::size_t li = 0; li < local.size(); ++li) {
        const float c = tree_rag::core::cosine_similarity(local[li], centroid);
        if (c < seed1_cos) {
            seed1_cos = c;
            seed1 = li;
        }
    }

    // seed2 = the member (other than seed1) least similar to seed1; same ties.
    std::size_t seed2 = 0;
    float seed2_cos = std::numeric_limits<float>::infinity();
    for (std::size_t li = 0; li < local.size(); ++li) {
        if (li == seed1) {
            continue;
        }
        const float c = tree_rag::core::cosine_similarity(local[li], local[seed1]);
        if (c < seed2_cos) {
            seed2_cos = c;
            seed2 = li;
        }
    }

    // Every other member joins the nearer seed; on a cosine tie the seed with the
    // lower vertex id wins.
    const std::size_t seed1_vertex = members[seed1];
    const std::size_t seed2_vertex = members[seed2];
    const bool seed1_is_lower = seed1_vertex < seed2_vertex;
    std::vector<std::size_t> group1;
    std::vector<std::size_t> group2;
    group1.reserve(local.size());
    group2.reserve(local.size());
    group1.push_back(seed1_vertex);
    group2.push_back(seed2_vertex);
    for (std::size_t li = 0; li < local.size(); ++li) {
        if (li == seed1 || li == seed2) {
            continue;
        }
        const float c1 = tree_rag::core::cosine_similarity(local[li], local[seed1]);
        const float c2 = tree_rag::core::cosine_similarity(local[li], local[seed2]);
        if (c1 > c2) {
            group1.push_back(members[li]);
        } else if (c2 > c1) {
            group2.push_back(members[li]);
        } else if (seed1_is_lower) {
            group1.push_back(members[li]);
        } else {
            group2.push_back(members[li]);
        }
    }
    split_oversized(group1, embeddings, arity_cap, resolution, out);
    split_oversized(group2, embeddings, arity_cap, resolution, out);
}

}  // namespace

Graph knn_graph(const std::vector<Embedding>& embeddings, std::size_t k) {
    const std::size_t n = embeddings.size();
    Graph graph;
    graph.adj.assign(n, {});
    if (n == 0 || k == 0) {
        return graph;
    }
    require_same_dimensions(embeddings, "knn_graph");

    // Copy + L2-normalize up front; neighbors are chosen over unit vectors per
    // the ADR-0006 §7 recipe (cosine is scale-invariant, so normalization does
    // not change the result).
    std::vector<Embedding> unit;
    unit.reserve(n);
    for (const Embedding& e : embeddings) {
        Embedding copy = e;
        copy.normalize();
        unit.push_back(std::move(copy));
    }
    const std::vector<std::vector<float>> sim = pairwise_similarities(unit);

    // Collect the undirected edge set {min,max} from the chosen directed pairs.
    std::vector<std::pair<std::size_t, std::size_t>> edge_set;
    const bool complete = k >= n - 1;
    if (complete) {
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = i + 1; j < n; ++j) {
                if (sim[i][j] > 0.0F) {
                    edge_set.push_back({i, j});
                }
            }
        }
    } else {
        for (std::size_t i = 0; i < n; ++i) {
            std::vector<std::size_t> candidates;
            candidates.reserve(n - 1);
            for (std::size_t j = 0; j < n; ++j) {
                if (j != i && sim[i][j] > 0.0F) {
                    candidates.push_back(j);
                }
            }
            std::sort(candidates.begin(), candidates.end(),
                      [&](std::size_t a, std::size_t b) {
                          if (sim[i][a] != sim[i][b]) {
                              return sim[i][a] > sim[i][b];
                          }
                          return a < b;
                      });
            const std::size_t take = std::min(k, candidates.size());
            for (std::size_t t = 0; t < take; ++t) {
                edge_set.push_back({std::min(i, candidates[t]), std::max(i, candidates[t])});
            }
        }
    }
    std::sort(edge_set.begin(), edge_set.end());
    edge_set.erase(std::unique(edge_set.begin(), edge_set.end()), edge_set.end());

    for (const auto& edge : edge_set) {
        const float w = sim[edge.first][edge.second];
        graph.adj[edge.first].push_back(GraphEdge{edge.second, w});
        graph.adj[edge.second].push_back(GraphEdge{edge.first, w});
    }
    // Deterministic adjacency order: ascending destination id.
    for (std::vector<GraphEdge>& list : graph.adj) {
        std::sort(list.begin(), list.end(),
                  [](const GraphEdge& a, const GraphEdge& b) { return a.to < b.to; });
    }
    return graph;
}

std::vector<std::size_t> merge_small_communities(const std::vector<std::size_t>& partition,
                                                 const std::vector<Embedding>& embeddings,
                                                 std::size_t min_comm_size) {
    const std::size_t n = partition.size();
    if (n == 0) {
        return {};
    }
    if (partition.size() != embeddings.size()) {
        throw std::invalid_argument("merge_small_communities: partition and embeddings must "
                                    "have the same size");
    }
    if (min_comm_size == 0) {
        throw std::invalid_argument("merge_small_communities: min_comm_size must be >= 1");
    }
    require_same_dimensions(embeddings, "merge_small_communities");

    // Complete pairwise edge test (positive-sim edges), computed once.
    const std::vector<std::vector<float>> sim = pairwise_similarities(embeddings);

    std::vector<std::size_t> comm = partition;
    for (std::size_t round = 0; round < n; ++round) {
        // Snapshot the current membership, means, and presence for this round.
        std::size_t K = 0;
        for (const std::size_t c : comm) {
            K = std::max(K, c + 1);
        }
        std::vector<std::vector<std::size_t>> members(K);
        for (std::size_t v = 0; v < n; ++v) {
            members[comm[v]].push_back(v);
        }
        std::vector<Embedding> mean(K);
        std::vector<bool> present(K, false);
        for (std::size_t c = 0; c < K; ++c) {
            if (members[c].empty()) {
                continue;
            }
            mean[c] = mean_of_members(embeddings, members[c]);
            present[c] = true;
        }

        bool changed = false;
        for (std::size_t c = 0; c < K; ++c) {
            if (!present[c] || members[c].size() >= min_comm_size) {
                continue;
            }
            // Best neighbor: any other present community sharing a positive-sim
            // edge with c, maximizing the cosine between the community means.
            // Iterating candidates in ascending id order with a strict > keeps
            // ties on the lowest community id.
            std::size_t best = K;
            float best_cos = std::numeric_limits<float>::lowest();
            for (std::size_t c2 = 0; c2 < K; ++c2) {
                if (c2 == c || !present[c2]) {
                    continue;
                }
                bool connected = false;
                for (const std::size_t u : members[c]) {
                    for (const std::size_t v : members[c2]) {
                        if (sim[u][v] > 0.0F) {
                            connected = true;
                            break;
                        }
                    }
                    if (connected) {
                        break;
                    }
                }
                if (!connected) {
                    continue;
                }
                const float cos = tree_rag::core::cosine_similarity(mean[c], mean[c2]);
                if (cos > best_cos) {
                    best_cos = cos;
                    best = c2;
                }
            }
            if (best == K) {
                continue;  // no neighbor: leave the small community as-is
            }
            for (const std::size_t v : members[c]) {
                comm[v] = best;
            }
            present[c] = false;
            changed = true;
        }
        if (!changed) {
            break;
        }
    }
    return renumber_by_lowest_member(comm);
}

std::vector<std::size_t> enforce_arity_cap(const std::vector<std::size_t>& partition,
                                           const std::vector<Embedding>& embeddings,
                                           std::size_t arity_cap, float resolution) {
    const std::size_t n = partition.size();
    if (n == 0) {
        return {};
    }
    if (partition.size() != embeddings.size()) {
        throw std::invalid_argument("enforce_arity_cap: partition and embeddings must have "
                                    "the same size");
    }
    if (arity_cap == 0) {
        throw std::invalid_argument("enforce_arity_cap: arity_cap must be >= 1");
    }
    if (resolution <= 0.0F) {
        throw std::invalid_argument("enforce_arity_cap: resolution must be > 0");
    }
    require_same_dimensions(embeddings, "enforce_arity_cap");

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
        split_oversized(members[c], embeddings, arity_cap, resolution, pieces);
    }

    // Dense renumbering ordered by each piece's lowest member id.
    std::vector<std::size_t> order(pieces.size());
    for (std::size_t i = 0; i < order.size(); ++i) {
        order[i] = i;
    }
    std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
        return pieces[a].front() < pieces[b].front();
    });
    std::vector<std::size_t> out(n);
    for (std::size_t i = 0; i < order.size(); ++i) {
        for (const std::size_t v : pieces[order[i]]) {
            out[v] = i;
        }
    }
    return out;
}

}  // namespace tree_rag::maintain
