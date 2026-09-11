# ADR-0013: Leiden Community Detection — Hand-Rolled Algorithm Contract

**Status:** Accepted
**Date:** 2026-08-06
**Source:** V0 implementation session (ses_05a7 continuation) — slice-grilling + implementation records
**Resolves:** ADR-0006 §4's open implementation question (which Leiden engine ships in v0).
**Amended by:** ADR-0022 (the contract gains `forced_groups` / `forced_self_weights` for the constrained full-dissolution rebuild) — **retired by ADR-0023**: the shipped signature is `leiden_communities(const Graph&, float resolution)`, no forced channels (`libs/maintain/include/setr/maintain/leiden.hpp:34`).

## Context

ADR-0006 §4 (HC2) locked Leiden as the clustering engine for the initial build and for maintenance re-clustering, with ship default resolution = 1.0 — but the implementation was open. igraph and NetworKit are not installed on the target platform, and the user chose (L1): a hand-rolled Leiden (Traag, Waltman & van Eck 2019) — local moving + refinement + aggregation, deterministic, with connected communities and guaranteed termination. This ADR records the algorithm contract that the implementation must satisfy (and that tests pin down).

## Decisions

### 1. Interface

`leiden_communities(const Graph&, float resolution) → std::vector<std::size_t>` — partition[v] = community id, dense 0..K-1, communities connected, deterministic (same input → same output), guaranteed termination. ADR-0022 extends the contract with two optional channels used by the constrained full-dissolution rebuild: `forced_groups` (must-link — members of a forced group are never split or merged away) and `forced_self_weights` (a per-vertex self-loop weight carrying a reproduced subtree's internal cohesion forward, so a heavy cohesive endpoint resists merging into a light cluster). **Both are retired by ADR-0023** — `leiden_communities` is back to `(graph, resolution)`.

### 2. Modularity-gain math

Per-vertex move gain, scaled by m (the total edge weight): `kvc_target − kvc_cur − γ · deg_v · (deg_v + tot_target − tot_cur) / (2m)`. Staying in the current community has gain 0; a vertex moves only on strictly positive gain. This is the true modularity difference, not an approximation. (Historical note: the first transcription used an incorrect gain formula and merged weakly-connected communities at the aggregated level; a 24-check verifier caught the failure — two unit cliques joined by a 0.1-weight bridge collapsed to one community at γ=1.0 — and the corrected math was re-verified.)

### 3. Weight-preserving aggregation

When a level's refined communities become the next level's vertices, each community's INTERNAL edge weight becomes a self-loop on its supernode; inter-community edges are summed. The total weight m is therefore constant across all levels, and aggregated-level moves measure true modularity. (The initial non-weight-preserving aggregation shrank m at the aggregated level, which made the 0.1-weight bridge merge profitable — the root cause of the bug above.)

### 4. Refinement uses the global m

The refinement phase's constrained local moving (per coarse community, vertices starting in their own sub-community) uses the GLOBAL total weight m — not the induced subgraph's local scale — so the resolution penalty is on the same scale as the level's local moving. The Leiden connectivity rule applies: a vertex never leaves its sub-community if that would disconnect the sub-community.

### 5. Determinism and termination

Ascending vertex order with lowest-community-id tie-breaks; isolated vertices never move; m ≤ 0 → every vertex its own community; local-moving pass cap 128; level cap 32; stability break when a level's partition equals the previous level's; K == 1 break. Self-loops are carried by their vertex and cancel in move gains.

## Consequences

1. Deterministic builds: the same leaf set produces the same tree on any machine/run — required for reproducible retrieval behavior and auditable maintenance.
2. Connected communities preserve internal coherence, which matters for summary quality.
3. Zero external graph dependencies (no igraph/NetworKit); the algorithm is self-contained in libs/maintain.
4. The contract is pinned by tests (leiden_test.cpp: 7 groups, 26 checks — two-clique separation across γ ∈ {0.5, 1, 10}, disconnected K4s, complete K6 no-over-split, ring resolution sweep, edge cases, path-200, random-50 determinism and resolution nesting).
