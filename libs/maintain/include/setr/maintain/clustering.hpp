#pragma once

#include <cstddef>
#include <vector>

#include "setr/core/embedding.hpp"
#include "setr/maintain/leiden.hpp"

namespace setr::maintain {

// Exact k-nearest-neighbor graph over the ambient embeddings — the first step of
// the deterministic build recipe (ADR-0004 §2a; ADR-0006 §7 amendment: exact
// brute-force kNN for v0, HNSW the documented scale-up path). Zero new
// dependencies: full pairwise cosine over L2-normalized copies, which an offline
// build of v0 corpora (hundreds to low thousands of leaves) absorbs in seconds.
//
// - sim(i,j) = cosine_similarity clamped to 0: a negative similarity is NOT an
//   edge anywhere in the pipeline.
// - For every vertex i, the top-k candidates j != i with positive similarity are
//   chosen, sorted by (similarity desc, ascending j); the undirected edge set is
//   the union over i of the chosen pairs {min,max} (deduped). The returned Graph
//   is symmetric, every adjacency list sorted by ascending destination id.
// - k == 0 returns an empty graph (n isolated vertices); k >= n-1 returns the
//   complete graph on positive-sim pairs; empty input returns an empty graph.
//
// Deterministic: identical inputs produce bit-identical graphs (fixed comparison
// order, ties to the lower vertex id).
//
// @param embeddings the vertex embeddings; all must be non-empty and agree in
//                   dimension (else std::invalid_argument — a cosine comparison
//                   between mismatched vectors would be meaningless)
// @param k          the neighborhood size
Graph knn_graph(const std::vector<setr::core::Embedding> &embeddings, std::size_t k);

// Natural sub-clustering (ADR-0017 §7): recursively Leiden-sub-cluster every
// community while Leiden makes progress, stop when it doesn't (regardless of
// size). A community of 500 that Leiden splits into 3 -> 3 children; a community
// of 500 that Leiden does not split -> 1 node with 500 children (flat, but
// genuinely one category — a wide node is not a budget hazard under the heap
// retrieval model).
//
//   1. Build the induced kNN graph over the community's member embeddings with
//      k = member_count - 1 (the complete graph on positive-sim pairs, same
//      negative-sim clamping as knn_graph) and run Leiden at `resolution`.
//   2. If Leiden found >= 2 sub-communities AND the largest one is strictly
//      smaller than the current community (progress), recurse on each
//      sub-community.
//   3. Otherwise (Leiden cannot separate the cluster) keep it flat — the
//      community is genuinely one category.
//
// The refined partition is RENUMBERED dense (ids 0..K-1) ordered by each
// piece's lowest member id; pieces never cross an input community boundary.
// Deterministic: ties broken toward lowest member id; dense renumber by
// lowest member, iterative while progress (no forced channel).
//
// @throws std::invalid_argument on the size/dimension contract violations above
std::vector<std::size_t> natural_subcluster(const std::vector<std::size_t> &partition,
                                            const std::vector<setr::core::Embedding> &embeddings,
                                            float resolution);
//
// Per-community natural sub-clustering (ADR-0017 §7 / ADR-0023 structural-gap
// closure): runs the EXACT internal recursion of natural_subcluster on one
// community given as an index subset, without a surrounding partition.
//
// @param member_indices the community's members as global indices into
//                       `embeddings` (ascending); the induced kNN graph uses
//                       k = member_count - 1 (complete graph on positive-sim
//                       pairs) and Leiden recurses while it makes progress —
//                       exactly what the internal recursion does
// @param embeddings     the level's embeddings, indexed by `member_indices`
// @param resolution     the Leiden modularity resolution parameter
// @return the final pieces as ascending index groups (each piece's front() is
//         its lowest member); the pieces are NOT renumbered — the caller merges
//         them with the other communities' pieces and renumbers dense
// @throws std::invalid_argument on the size/dimension contract violations above
std::vector<std::vector<std::size_t>>
natural_subcluster_community(const std::vector<std::size_t> &member_indices,
                             const std::vector<setr::core::Embedding> &embeddings,
                             float resolution);

}  // namespace setr::maintain
