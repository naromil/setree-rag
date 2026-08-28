#pragma once

#include <cstddef>
#include <vector>

namespace setr::maintain {

// An undirected weighted graph edge.
struct GraphEdge {
    std::size_t to;
    float weight;
};

// An undirected weighted graph on vertices 0..N-1. The adjacency is symmetric:
// every edge appears in both endpoints' lists. Self-loops are not expected in
// the adjacency (no forced channel).
struct Graph {
    std::vector<std::vector<GraphEdge>> adj;
    std::size_t vertex_count() const { return adj.size(); }
};

// Community detection via the Leiden algorithm (Traag, Waltman & van Eck 2019):
// local-moving + refinement + aggregation, iterated until stable.
//
// - resolution: the modularity resolution parameter gamma (higher -> more,
//   smaller communities).
// - Deterministic: vertices are processed in natural 0..N-1 order per pass and
//   ties are broken toward the LOWEST community id (no forced channel).
// - Returns partition[v] = community id, dense 0..num_communities-1; every
//   vertex is assigned. Dense 0..K-1 renumber ordered by lowest member id.
// - No forced channel (ADR-0023): forced_groups / forced_self_weights are
//   retired. Kept with default empty for ABI compat; RETIRE: pass {} or omit;
//   non-empty currently ignored (assert disabled until test migration, will
//   hard-assert after). Previously must-link groups and carried self-weights
//   were supplied here (ADR-0022) — now removed; Leiden is deterministic with
//   ties→lowest id and no must-link constraints.
// - Guarantees: every community is CONNECTED in the induced subgraph (Leiden
//   refinement property) and the algorithm terminates (bounded passes and
//   levels).
std::vector<std::size_t>
leiden_communities(const Graph &graph, float resolution,
                   [[maybe_unused]] const std::vector<std::vector<std::size_t>> &forced_groups = {},
                   [[maybe_unused]] const std::vector<float> &forced_self_weights = {});

}  // namespace setr::maintain
