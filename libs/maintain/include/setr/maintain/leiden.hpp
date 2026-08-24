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
// the adjacency; carried internal cohesion is supplied through the
// forced_self_weights channel of leiden_communities instead.
struct Graph {
    std::vector<std::vector<GraphEdge>> adj;
    std::size_t vertex_count() const { return adj.size(); }
};

// Community detection via the Leiden algorithm (Traag, Waltman & van Eck 2019):
// local-moving + refinement + aggregation, iterated until stable.
//
// - resolution: the modularity resolution parameter gamma (higher -> more,
//   smaller communities).
// - forced_groups: a partition of a SUBSET of the vertices; each inner vector
//   is one forced group's vertex ids (ascending). Every member of a forced
//   group is pinned to the same community (must-link): the group is preserved
//   as a single community through every level of the algorithm. Vertices not
//   in any group are free and cluster normally, but never join a forced
//   group's community. An empty outer vector means no constraints (default).
// - forced_self_weights: carried internal cohesion per vertex (size must equal
//   vertex_count); seeds the self-loop weights that keep a forced group's
//   aggregate sticky across levels. Applied whenever provided (size ==
//   vertex_count), INDEPENDENT of forced_groups: carried cohesion applies at
//   every level, including levels with no forced groups (e.g. after endpoint
//   reproduction completes, ADR-0022) — any vertex carrying cohesion, not just
//   a forced group's members, gets its self-loop weight.
// - Deterministic: vertices are processed in natural 0..N-1 order per pass and
//   ties are broken toward the LOWEST community id.
// - Returns partition[v] = community id, dense 0..num_communities-1; every
//   vertex is assigned.
// - Guarantees: every community is CONNECTED in the induced subgraph (Leiden
//   refinement property), the algorithm terminates (bounded passes and
//   levels), and every forced group's members share one community id.
std::vector<std::size_t>
leiden_communities(const Graph &graph, float resolution,
                   const std::vector<std::vector<std::size_t>> &forced_groups = {},
                   const std::vector<float> &forced_self_weights = {});

}  // namespace setr::maintain
