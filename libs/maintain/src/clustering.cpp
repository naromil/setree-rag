#include "setr/maintain/clustering.hpp"

#include "detail/cluster_util.hpp"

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

using namespace setr::maintain::detail;

namespace {

using setr::core::Embedding;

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
void natural_subcluster(const std::vector<std::size_t> &members,
                        const std::vector<Embedding> &embeddings, float resolution,
                        std::vector<std::vector<std::size_t>> &out) {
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
            natural_subcluster(sub_members, embeddings, resolution, out);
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

    // Shared cosine machinery (PERF 7): cosine = dot/(norm_i*norm_j) in double,
    // no materialized unit vectors, no n×n similarity matrix (only top-k per row
    // are consumed) — identical arithmetic to the G1 patch (ADR-0023 parity).
    CosineEngine engine(embeddings);

    std::vector<std::pair<std::size_t, std::size_t>> edge_set;
    edge_set.reserve(n * std::min(k, n - 1));
    const bool complete = k >= n - 1;
    if (complete) {
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = i + 1; j < n; ++j) {
                const float s = engine.cosine(i, j);
                if (s > 0.0F) {
                    edge_set.emplace_back(i, j);
                }
            }
        }
    } else {
        std::vector<std::pair<float, std::size_t>> candidates;
        candidates.reserve(n - 1);
        for (std::size_t i = 0; i < n; ++i) {
            collect_similarity_candidates(i, engine, candidates);
            emit_top_k(candidates, k, i, edge_set);
        }
    }
    finalize_edges(graph, edge_set, engine);
    return graph;
}
std::vector<std::size_t> natural_subcluster(const std::vector<std::size_t> &partition,
                                            const std::vector<setr::core::Embedding> &embeddings,
                                            float resolution) {
    const std::size_t n = partition.size();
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
        natural_subcluster(members[c], embeddings, resolution, pieces);
    }

    // Dense renumbering ordered by each piece's lowest member id.
    return renumber_pieces(pieces, n);
}

std::vector<std::vector<std::size_t>>
natural_subcluster_community(const std::vector<std::size_t> &member_indices,
                             const std::vector<setr::core::Embedding> &embeddings,
                             float resolution) {
    if (member_indices.size() > embeddings.size()) {
        throw std::invalid_argument("natural_subcluster_community: member_indices must index "
                                    "into embeddings");
    }
    if (resolution <= 0.0F) {
        throw std::invalid_argument("natural_subcluster_community: resolution must be > 0");
    }
    require_same_dimensions(embeddings, "natural_subcluster_community");
    for (const std::size_t m : member_indices) {
        if (m >= embeddings.size()) {
            throw std::invalid_argument("natural_subcluster_community: member index " +
                                        std::to_string(m) + " out of range");
        }
    }
    std::vector<std::vector<std::size_t>> out;
    if (!member_indices.empty()) {
        // The EXACT internal recursion (k = m-1 induced graph, Leiden while
        // progress); the public natural_subcluster's renumbering is the caller's
        // job (pieces are merged across communities and renumbered dense).
        natural_subcluster(member_indices, embeddings, resolution, out);
    }
    return out;
}

}  // namespace setr::maintain
