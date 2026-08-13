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

// Merge-to-fixpoint floor for community sizes: repeatedly (at most n rounds, one
// per input vertex) absorb every community with fewer than `min_comm_size`
// members into its best connected neighbor, where a NEIGHBOR of community c is
// any other community sharing at least one positive-similarity edge with c, and
// BEST means the neighbor maximizing the cosine between the two communities'
// mean embeddings (ties -> lowest community id). A community with no neighbor is
// left as-is. Merged communities are processed in ascending community-id order
// with per-round snapshot means, so the outcome is deterministic.
//
// The final partition is RENUMBERED dense (ids 0..K-1) ordered by each
// community's lowest member id.
//
// @param partition      partition[v] = community id (need not be dense on input;
//                       every vertex must be assigned)
// @param embeddings     one embedding per vertex (must equal partition.size())
// @param min_comm_size  minimum viable community size (>= 1, else
//                       std::invalid_argument)
//
// @throws std::invalid_argument if partition and embeddings disagree in size,
//                               if min_comm_size == 0, or if any embedding is
//                               empty / embeddings disagree in dimension
std::vector<std::size_t>
merge_small_communities(const std::vector<std::size_t> &partition,
                        const std::vector<setr::core::Embedding> &embeddings,
                        std::size_t min_comm_size);

// Recursive arity-cap enforcement (ADR-0004 §2b: branching factor <= arity_cap).
// Every community larger than `arity_cap` is split until every piece fits:
//
//   1. Build the induced kNN graph over the community's member embeddings with
//      k = member_count - 1 (the complete graph on positive-sim pairs, same
//      negative-sim clamping as knn_graph) and run Leiden at `resolution`.
//   2. If Leiden found >= 2 sub-communities AND the largest one is strictly
//      smaller than the current community (progress), recurse on each
//      sub-community.
//   3. Otherwise (Leiden cannot separate the cluster) fall back to a
//      similarity-greedy bisection that ALWAYS makes progress: seed1 = the
//      member least similar to the community centroid, seed2 = the member least
//      similar to seed1, every other member joins the nearer seed (cosine; ties
//      -> the seed with the lower vertex id), then recurse on both halves. Each
//      half keeps at least its seed, so the recursion terminates.
//
// The refined partition is RENUMBERED dense (ids 0..K-1) ordered by each
// piece's lowest member id; pieces never cross an input community boundary.
//
// @param partition    partition[v] = community id (every vertex assigned)
// @param embeddings   one embedding per vertex (must equal partition.size())
// @param arity_cap    hard branching-factor cap (>= 1, else std::invalid_argument)
// @param resolution   Leiden modularity resolution (must be > 0, else
//                     std::invalid_argument)
//
// @throws std::invalid_argument on the size/dimension contract violations above
std::vector<std::size_t> enforce_arity_cap(const std::vector<std::size_t> &partition,
                                           const std::vector<setr::core::Embedding> &embeddings,
                                           std::size_t arity_cap, float resolution);

}  // namespace setr::maintain
