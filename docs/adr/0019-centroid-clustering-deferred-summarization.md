# ADR-0019: Centroid-Based Clustering and Deferred Global Summarization in build_tree

**Status:** Accepted
**Date:** 2026-08-21
**Source:** `build_tree` refactor — cluster by leaf-centroid, defer all summarization to one global pass
**Amends:** ADR-0014 §2–§5; ADR-0015 Decision 2 / Decision 3
**Supersedes (in part):** ADR-0004 §2 steps 4–5; ADR-0006 slice-4f ("leaf/summary embeddings"); the build-pipeline descriptions in README.md and docs/benchmarks.md
**Amended by:** ADR-0020 (singleton carry-forward — per-level loop recipe); ADR-0021 (the per-level build recipe becomes a shared primitive reused by the rebuild); ADR-0022 (the per-level loop gains an endpoint-aware path)

## Context

ADR-0014 builds the hierarchy level by level: cluster a level's nodes by their own_embeddings, summarize each new parent, then climb to the next level over the post-summarize (re-embedded) summaries. That interleaves clustering with summarization: each level's Leiden graph is built over post-summarize embeddings, the tree shape therefore depends on what the summarizer happened to produce, and every level waits on the previous level's LLM round-trips before it can cluster.

Two facts make a cleaner decomposition possible. First, summarization is not needed to cluster: a higher level only needs a representative position per subtree, and that position is exactly the leaf-centroid — computed LLM-free. Second, fidelity/loss are derived quantities (ADR-0003, ADR-0009) produced at the end by one canonical DP, and the arena root's Subtree-scope commit is precisely that DP. This ADR separates the LLM-free hierarchy assembly from the LLM-bound summarization: build the whole tree by clustering centroids, then summarize every node in one bottom-up pass.

## Enabling identity

From `core::dp_walk` (`libs/core/src/fidelity.cpp`):

```
centroid[d]     = (Σ_i (child_emb[d] + child.fidelity[d])) / child_count
fidelity(P)[d]  = centroid[d] − own_embedding(P)[d]
```

Therefore `emb(P) + fid(P) = mean_i (emb(C_i) + fid(C_i))` **EXACTLY**. Leaves have fidelity = 0, so `centroid(leaf) = emb(leaf)`. Recursively, `centroid(P) = mean_i centroid(C_i)` EXACTLY — the size-unweighted mean of its children's centroids, computed bottom-up. (This equals the mean of all leaf own_embeddings in P's subtree only when P's children have equal sizes.) The centroid is a DERIVED quantity (`emb + fid`) and is NOT stored on the Node (ADR-0003); during the build it is computed on the fly and returned up the level loop, and it is the same `leaf_centroid` (`emb(C_i) + fid(C_i)`) the Descent Rule (ADR-0018) and per-child capability score (ADR-0017 §3) use at query time.

**This identity is what makes the refactor exact, not approximate:** clustering a level by its nodes' centroids is clustering by the exact size-unweighted mean of child centroids — computed LLM-free — independent of any summary text or re-embedding.

## Decisions

### 1. The level loop clusters by leaf-centroid and is fully LLM-free

1. Embed each leaf once; leaves' centroids = their own_embeddings. `levels[0] = leaves`.
2. Per-level loop (LLM-free): `knn_graph` over the level's centroids → `leiden_communities` → `natural_subcluster`; for each community of size ≥ 2 call a no-summarize `create_parent` (birth own_embedding = mean of children's own_embeddings; centroid = mean of children's centroids, returned not stored); singleton communities carry forward to the next level's Leiden, and a carried singleton leaf is wrapped (1-child internal, leaf's text+embedding, zero fidelity, no LLM call) only when it becomes a child of a branch-parent (ADR-0020); descend to the next level rebuilding centroids from the returned centroids. No summarization runs in the loop.
3. Degenerate guard (`no_progress` or the `kMaxLevels` cap): a single root parent appended as a one-element level.

### 2. All summarization is deferred to a single global level-by-level pass

After the hierarchy is built, summarize bottom-up over levels (`depth = 1 .. levels.size()−1`). Each level's nodes are summarized via `summarize_draft` + `commit_summarize(SummarizeDpScope::Subtree)`, batched on the ThreadPool when a level has > 1 node and `max_concurrency > 1`, else serial (ADR-0015 Decision 2). The final root's `commit_summarize(Subtree)` IS the canonical WholeTree DP (fidelity.cpp:137–139), so no separate `compute_fidelity_loss` runs. Depths are set at creation (ADR-0023 D5 — the legacy `compute_subtree_depths` whole-tree pass is not run), and the build persists tree + HIT oracle atomically (`detail::save_tree_and_hierarchy` → `save_tree_with_hierarchy`, ADR-0023 D3).

### 3. Node construction is summarize-free

`create_parent` (`libs/maintain/src/build_tree.cpp`) sets placeholder text and a mean-of-children birth own_embedding and returns the centroid. The birth embedding is no longer overwritten by an immediate summarizer re-embed during the level loop (ADR-0014 §4 superseded) — it stands as the node's own_embedding until the deferred pass replaces it with the draft's re-embed. Because fidelity is zero at birth, the loop's centroids are raw means of members' own_embeddings; after the deferred Subtree-scope commit, `emb+fid` is the unit consensus m̂(P), not the raw mean (ADR-0003 §3). Consequence for the summarizer: level-1 parents summarize clean children-only rewrites (leaf children have zero fidelity); higher levels exercise the anchor walk naturally.

## Behavioral change — stated honestly

The hierarchy now clusters by leaf-centroid (the exact size-unweighted mean of child centroids) instead of post-summarize summary embeddings, so the tree shape may differ in general — specifically which nodes group together at level ≥ 2 — even where LLM call counts coincide. Clustering is independent of the summarizer: the per-level graph is deterministic and LLM-free, and the ONLY LLM calls in `build_tree` are the deferred per-node summarizes (aggregate count unchanged: one per internal node, just no longer interleaved between levels).

## Consequences

1. The level loop is deterministic and dependency-free — no LLM, no summarizer re-embed — so the tree's hierarchy is fixed entirely by the leaf embeddings and Leiden, independent of summary output.
2. Clustering no longer waits on, or interacts with, summarization latency; the ThreadPool batches only the deferred summarization pass (ADR-0015).
3. The tree shape at level ≥ 2 may differ from ADR-0014-built trees, because clustering uses child-centroid means rather than summary re-embeddings.
4. The root's Subtree-scope commit is the WholeTree DP, so the build's fidelity pass is the single canonical recurrence (ADR-0009, ADR-0015) — no duplicate implementation.

## Cross-references (superseded in part)

- **ADR-0004 §2 steps 4–5** ("embed the summary to get `emb(P)`"; "cluster the parent summaries by the same recipe") — superseded: clustering uses leaf-centroids, and parent summaries are not produced during the level loop.
- **ADR-0006 slice-4f** (kNN over "L2-normalized leaf/summary embeddings") — the vector basis is now leaf-centroids, not post-summarize re-embeddings; the exact-kNN/HNSW contract, similarity-clamping, and deterministic tie-breaks are unchanged.
- **ADR-0014 §2–§5** — the level graph is built over centroids; §4's immediate summarize is removed.
- **ADR-0015 Decision 2 / Decision 3** — the parallel batch is now a global post-build pass over pre-created parents; the determinism argument (disjoint subtrees → bit-identical Subtree DP; temperature-0) is unchanged in substance.
- **README.md / docs/benchmarks.md** — build-pipeline descriptions ("summarized bottom-up", clusters over "summary embeddings") are updated to the centroid + deferred-pass pipeline.
