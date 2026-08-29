// leiden tests (slice 4f) — the deterministic Leiden community detector
// (libs/maintain, ADR-0004 §2a / ADR-0006 §7): the proven 24-check verifier
// ported onto the zero-dependency assert harness (mirrors the other maintain
// tests). Fixtures are hand-built Graph arenas (symmetric weighted adjacency);
// the checks cover the two-clique bridge, disconnected K4s, complete K6, the
// ring, the structural edge cases, the 200-vertex path, and a fixed-seed random
// graph. Determinism (identical repeated runs) and the Leiden guarantees
// (dense ids 0..K-1, connected induced subgraphs) are asserted directly.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <utility>
#include <vector>

#include "setr/core/embedding.hpp"
#include "setr/maintain/clustering.hpp"
#include "setr/maintain/leiden.hpp"

namespace core = setr::core;
namespace maintain = setr::maintain;

namespace {

int g_failures = 0;
#define CHECK(cond, msg, tag)                                                                      \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            ++g_failures;                                                                          \
            std::fprintf(stderr, "  FAIL: %s | %s\n", (msg), (tag));                               \
        }                                                                                          \
    } while (0)

// -----------------------------------------------------------------------------------
// Graph fixtures
// -----------------------------------------------------------------------------------

// An n-vertex empty graph.
maintain::Graph make_graph(std::size_t n) {
    maintain::Graph g;
    g.adj.assign(n, {});
    return g;
}

// Add one undirected edge (weight w) to both adjacency lists.
void add_edge(maintain::Graph &g, std::size_t a, std::size_t b, float w) {
    g.adj[a].push_back(maintain::GraphEdge{b, w});
    g.adj[b].push_back(maintain::GraphEdge{a, w});
}

// Add all-pairs edges over `verts` (an all-pairs clique at weight w).
void add_clique(maintain::Graph &g, const std::vector<std::size_t> &verts, float w) {
    for (std::size_t i = 0; i < verts.size(); ++i) {
        for (std::size_t j = i + 1; j < verts.size(); ++j) {
            add_edge(g, verts[i], verts[j], w);
        }
    }
}

// A cycle over n vertices with unit-weight consecutive edges.
maintain::Graph make_ring(std::size_t n) {
    maintain::Graph g = make_graph(n);
    for (std::size_t i = 0; i < n; ++i) {
        add_edge(g, i, (i + 1) % n, 1.0F);
    }
    return g;
}

// A path over n vertices with unit-weight consecutive edges.
maintain::Graph make_path(std::size_t n) {
    maintain::Graph g = make_graph(n);
    for (std::size_t i = 0; i + 1 < n; ++i) {
        add_edge(g, i, i + 1, 1.0F);
    }
    return g;
}

// A tiny deterministic LCG (no <random> dependency, platform-stable): high-bit
// draws in [0, 1) at 0.001 granularity.
struct Lcg {
    explicit Lcg(std::uint64_t seed) : state(seed) {}
    std::uint64_t next() {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        return state;
    }
    float next01() { return static_cast<float>((next() >> 33) % 1000) / 1000.0F; }
    std::uint64_t state;
};

// A fixed-seed random graph: every pair i<j gets an edge with probability ~5%,
// weight drawn from (0, 1] (a 0 draw maps to 1.0 so no edge weight is 0).
maintain::Graph make_random(std::size_t n, std::uint64_t seed) {
    Lcg rng(seed);
    maintain::Graph g = make_graph(n);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = i + 1; j < n; ++j) {
            const float r = rng.next01();
            if (r < 0.05F) {
                const float w = (r == 0.0F) ? 1.0F : r;
                add_edge(g, i, j, w);
            }
        }
    }
    return g;
}

// -----------------------------------------------------------------------------------
// Partition-property helpers
// -----------------------------------------------------------------------------------

std::size_t community_count(const std::vector<std::size_t> &part) {
    std::size_t k = 0;
    for (const std::size_t c : part) {
        k = std::max(k, c + 1);
    }
    return k;
}

// True when every vertex is assigned exactly one id and the ids are dense
// 0..K-1 with K <= n (none >= n; no gaps).
bool dense_ids(const std::vector<std::size_t> &part) {
    const std::size_t k = community_count(part);
    if (k > part.size()) {
        return false;
    }
    std::vector<bool> present(k, false);
    for (const std::size_t c : part) {
        present[c] = true;
    }
    for (std::size_t c = 0; c < k; ++c) {
        if (!present[c]) {
            return false;
        }
    }
    return true;
}

// True when every community's induced subgraph over the graph's positive-weight
// edges is connected (Leiden's refinement guarantee). Singleton communities are
// trivially connected.
bool all_communities_connected(const maintain::Graph &g, const std::vector<std::size_t> &part) {
    const std::size_t k = community_count(part);
    std::vector<std::vector<std::size_t>> members(k);
    for (std::size_t v = 0; v < part.size(); ++v) {
        members[part[v]].push_back(v);
    }
    for (std::size_t c = 0; c < k; ++c) {
        if (members[c].size() <= 1) {
            continue;
        }
        std::vector<bool> in_set(part.size(), false);
        for (const std::size_t v : members[c]) {
            in_set[v] = true;
        }
        std::vector<bool> seen(part.size(), false);
        std::vector<std::size_t> stack{members[c].front()};
        seen[members[c].front()] = true;
        std::size_t count = 0;
        while (!stack.empty()) {
            const std::size_t u = stack.back();
            stack.pop_back();
            ++count;
            for (const maintain::GraphEdge &e : g.adj[u]) {
                if (e.weight <= 0.0F || !in_set[e.to] || seen[e.to]) {
                    continue;
                }
                seen[e.to] = true;
                stack.push_back(e.to);
            }
        }
        if (count != members[c].size()) {
            return false;
        }
    }
    return true;
}

// True when every community of `fine` is contained in ONE community of `coarse`
// (fine is a refinement of coarse; coarse is NOT coarser than fine).
bool refines(const std::vector<std::size_t> &fine, const std::vector<std::size_t> &coarse) {
    const std::size_t k = community_count(fine);
    std::vector<std::vector<std::size_t>> members(k);
    for (std::size_t v = 0; v < fine.size(); ++v) {
        members[fine[v]].push_back(v);
    }
    for (std::size_t c = 0; c < k; ++c) {
        if (members[c].size() <= 1) {
            continue;
        }
        const std::size_t coarse_id = coarse[members[c].front()];
        for (const std::size_t v : members[c]) {
            if (coarse[v] != coarse_id) {
                return false;
            }
        }
    }
    return true;
}

// -----------------------------------------------------------------------------------
// (1) two_cliques: two unit triangles joined by a weak bridge — the canonical
// modularity separation fixture.
// -----------------------------------------------------------------------------------
void run_two_cliques() {
    maintain::Graph g = make_graph(6);
    add_clique(g, {0, 1, 2}, 1.0F);
    add_clique(g, {3, 4, 5}, 1.0F);
    add_edge(g, 0, 3, 0.1F);

    const std::vector<std::size_t> part = maintain::leiden_communities(g, 1.0F);
    CHECK(community_count(part) == 2, "γ=1.0 must split the two triangles across the weak bridge",
          "cliques");
    CHECK(part[0] == part[1] && part[1] == part[2], "vertices 0,1,2 must share one community",
          "cliques");
    CHECK(part[3] == part[4] && part[4] == part[5], "vertices 3,4,5 must share the other community",
          "cliques");
    CHECK(part[0] != part[3], "the two cliques must be separated", "cliques");

    const std::vector<std::size_t> part2 = maintain::leiden_communities(g, 1.0F);
    const std::vector<std::size_t> part3 = maintain::leiden_communities(g, 1.0F);
    CHECK(part == part2 && part2 == part3,
          "three consecutive runs must be identical (deterministic)", "cliques-det");

    const std::vector<std::size_t> lowres = maintain::leiden_communities(g, 0.5F);
    CHECK(community_count(lowres) == 2, "γ=0.5 (lower resolution) must still separate the cliques",
          "cliques-lowres");

    const std::vector<std::size_t> hires = maintain::leiden_communities(g, 10.0F);
    CHECK(community_count(hires) > 2, "γ=10 (higher resolution) must split the cliques further",
          "cliques-hires");
}

// -----------------------------------------------------------------------------------
// (2) disconnected K4s: two complete 4-cliques with no cross edges.
// -----------------------------------------------------------------------------------
void run_disconnected_k4s() {
    maintain::Graph g = make_graph(8);
    add_clique(g, {0, 1, 2, 3}, 1.0F);
    add_clique(g, {4, 5, 6, 7}, 1.0F);

    const std::vector<std::size_t> part = maintain::leiden_communities(g, 1.0F);
    CHECK(community_count(part) == 2, "two disconnected K4s must stay separate at γ=1.0", "k4s");
    CHECK(part[0] == part[1] && part[1] == part[2] && part[2] == part[3] && part[4] == part[5] &&
              part[5] == part[6] && part[6] == part[7] && part[0] != part[4],
          "each K4 must be one community and the two must be separated", "k4s");
}

// -----------------------------------------------------------------------------------
// (3) complete K6: a single all-pairs clique.
// -----------------------------------------------------------------------------------
void run_complete_k6() {
    maintain::Graph g = make_graph(6);
    add_clique(g, {0, 1, 2, 3, 4, 5}, 1.0F);

    const std::vector<std::size_t> part = maintain::leiden_communities(g, 1.0F);
    CHECK(community_count(part) == 1, "a complete K6 must be a single community at γ=1.0", "k6");
    CHECK(part[0] == part[5], "all six vertices must share the one community", "k6");
}

// -----------------------------------------------------------------------------------
// (4) ring: 10 vertices in a cycle — resolution sweeps the whole range.
// -----------------------------------------------------------------------------------
void run_ring() {
    const maintain::Graph g = make_ring(10);

    const std::vector<std::size_t> coarse = maintain::leiden_communities(g, 0.1F);
    CHECK(community_count(coarse) == 1, "γ=0.1 must collapse the ring into one community", "ring");

    const std::vector<std::size_t> hires = maintain::leiden_communities(g, 100.0F);
    CHECK(community_count(hires) > 1, "γ=100 must split the ring", "ring-hires");

    const std::vector<std::size_t> again = maintain::leiden_communities(g, 0.1F);
    CHECK(coarse == again, "repeated ring runs must be identical", "ring-det");
}

// -----------------------------------------------------------------------------------
// (5) edge cases: lone vertex, zero-weight edge, empty graph, 2-vertex edge.
// -----------------------------------------------------------------------------------
void run_edge_cases() {
    {
        const maintain::Graph g = make_graph(1);
        const std::vector<std::size_t> part = maintain::leiden_communities(g, 1.0F);
        CHECK(part.size() == 1 && community_count(part) == 1, "a lone vertex is its own community",
              "edge");
    }
    {
        maintain::Graph g = make_graph(2);
        add_edge(g, 0, 1, 0.0F);
        const std::vector<std::size_t> part = maintain::leiden_communities(g, 1.0F);
        CHECK(community_count(part) == 2, "a zero-weight edge is not an edge: 2 communities",
              "edge");
    }
    {
        const maintain::Graph g = make_graph(0);
        const std::vector<std::size_t> part = maintain::leiden_communities(g, 1.0F);
        CHECK(part.empty(), "an empty graph yields an empty partition", "edge");
    }
    {
        maintain::Graph g = make_graph(2);
        add_edge(g, 0, 1, 1.0F);
        const std::vector<std::size_t> part = maintain::leiden_communities(g, 1.0F);
        CHECK(community_count(part) == 1, "two vertices joined by weight 1.0 merge at γ=1.0",
              "edge");
        const std::vector<std::size_t> hires = maintain::leiden_communities(g, 10.0F);
        CHECK(community_count(hires) == 2, "the same pair stays split at γ=10", "edge");
    }
}

// -----------------------------------------------------------------------------------
// (6) path-200: structural guarantees over a 200-vertex path.
// -----------------------------------------------------------------------------------
void run_path_200() {
    constexpr std::size_t kVertices = 200;
    const maintain::Graph g = make_path(kVertices);

    const std::vector<std::size_t> part = maintain::leiden_communities(g, 1.0F);
    CHECK(part.size() == kVertices, "path-200 must terminate with one assignment per vertex",
          "path");
    CHECK(dense_ids(part), "path-200 ids must be dense 0..K-1, none >= n", "path");
    CHECK(all_communities_connected(g, part),
          "every path-200 community's induced subgraph must be connected", "path");
}

// -----------------------------------------------------------------------------------
// (7) random-50: fixed-seed random graph — determinism, coverage, connectivity,
// and the resolution-nesting property.
// -----------------------------------------------------------------------------------
void run_random_50() {
    const maintain::Graph g = make_random(50, 42);

    const std::vector<std::size_t> p1 = maintain::leiden_communities(g, 1.0F);
    const std::vector<std::size_t> p2 = maintain::leiden_communities(g, 1.0F);
    const std::vector<std::size_t> p3 = maintain::leiden_communities(g, 1.0F);
    CHECK(p1 == p2 && p2 == p3, "three runs on the fixed seed must be identical", "rand");
    CHECK(p1.size() == 50 && dense_ids(p1), "every vertex covered, ids dense 0..K-1", "rand");
    CHECK(all_communities_connected(g, p1), "every community's induced subgraph must be connected",
          "rand");

    const std::vector<std::size_t> hires = maintain::leiden_communities(g, 10.0F);
    CHECK(refines(hires, p1),
          "the γ=10 partition must refine the γ=1.0 partition (each high-resolution "
          "community inside one low-resolution community)",
          "rand");
}

}  // namespace

int main() {
    run_two_cliques();
    run_disconnected_k4s();
    run_complete_k6();
    run_ring();
    run_edge_cases();
    run_path_200();
    run_random_50();

    if (g_failures == 0) {
        std::printf("setr-maintain-leiden-test: ALL CHECKS PASSED\n");
        return EXIT_SUCCESS;
    }
    std::fprintf(stderr, "setr-maintain-leiden-test: %d CHECK(S) FAILED\n", g_failures);
    return EXIT_FAILURE;
}
