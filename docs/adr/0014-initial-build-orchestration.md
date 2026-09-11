# ADR-0014: Initial Build Orchestration — build_tree (Exact kNN + Leiden + Centroid Clustering)

**Status:** Accepted
**Date:** 2026-08-06
**Source:** V0 implementation session (ses_05a7 continuation) — slice-grilling + implementation records
**Resolves:** ADR-0004 §2's open build-pipeline question (how the deterministic initial build assembles the tree), and ADR-0006's slice-4f amendment (exact kNN for v0; HNSW as the documented scale-up path).
**Amended by:** ADR-0017 (arity cap removed — natural sub-clustering, new convergence rule); ADR-0019 (centroid-based clustering + deferred global summarization); ADR-0020 (singleton carry-forward — merge removed, wrapper introduced); ADR-0023 D3/D5 (tree + HIT oracle persisted atomically via `save_tree_with_hierarchy`; depths set at creation)

## Context

ADR-0004 §2 locked the hybrid build (TC7): a deterministic clusterer at initial build time, with the AI maintainer re-clustering ragged subtrees at maintenance time. ADR-0006's slice-4f amendment locked exact kNN for v0 with HNSW knobs (M=16, ef_construction=200, ef_search=50, k=32) as the documented scale-up contract. This ADR locks the build pipeline implemented in slice 4f: `build_tree`. The original hard branching-factor cap of 7 (ADR-0004 §2b) was removed by ADR-0017, and the pipeline was reworked by ADR-0019 (cluster by leaf-centroid, defer all summarization) and ADR-0020 (carry singleton communities forward). This body states the current pipeline.

## Decisions

### 1. Public API

`build_tree(leaves, embedder, llm, store, opts) → BuildResult{tree, root}` with `LeafInput{text}`, `BuildOptions{resolution=1.0, k_neighbors=32, max_concurrency, summarize}`. All option/input validation happens BEFORE any mutation or LLM call (blank leaf → invalid_argument; resolution ≤ 0, k_neighbors == 0 → invalid_argument; embedder.dim() == 0 → logic_error). The function persists via `detail::save_tree_and_hierarchy` → `SqliteTreeStore::save_tree_with_hierarchy` itself (the atomic tree + HIT-oracle path, ADR-0023 D3; `libs/maintain/src/build_tree.cpp:83,100,163`, `libs/maintain/src/detail/persist.hpp:14-21`) and returns the moved Tree + root so the host can serve queries immediately. The `arity_cap` option and its validation guard were removed by ADR-0017.

### 2. Exact kNN for v0 (HNSW deferred)

The level graph is built by exact brute-force kNN: cosine computed on the fly as `dot/(norm_i·norm_j)` in double (no materialized unit vectors; `libs/maintain/src/clustering.cpp:88-91`), cosine similarities clamped at 0 (negative similarities are never edges), per-vertex top-k by (similarity desc, id asc), undirected symmetric edges with weight = similarity. k = 32 default. HNSW remains the documented scale-up path (ADR-0006 amendment): when corpus size makes brute-force quadratic cost unacceptable, swap the builder behind the same `knn_graph` contract.

### 3. Per-level pipeline — centroid clustering, LLM-free

For each level's vertex set, the level graph clusters over **leaf-centroids** (the exact size-unweighted mean of each node's children's centroids, computed LLM-free and returned up the loop; leaves' centroids = their own_embeddings, since fidelity = 0 — ADR-0019). The recipe is `knn_graph` → `leiden_communities` → `natural_subcluster` (recursive Leiden on each community's induced subgraph while it makes progress — ≥ 2 sub-communities with max sub-size < current size; otherwise the community stays flat). Communities of size ≥ 2 (pairs and trios included) become internal nodes; **singleton communities create no parent and carry forward** to the next level's Leiden (ADR-0020). A carried singleton leaf is wrapped (1-child internal, leaf's text+embedding, zero fidelity, no LLM call) only when it becomes a child of a branch-parent (Layer Invariant, ADR-0018 §1). Leaves end up at natural (varying) depths. No summarization runs in the loop.

### 4. Node construction and deferred summarization

Each community of size ≥ 2 becomes ONE internal node via a no-summarize `create_parent`: child_ids in ascending member order, birth own_embedding = the mean of the members' own_embeddings, text initially empty, centroid = mean of the children's centroids (returned, not stored). **All summarization is deferred to a single global level-by-level pass AFTER the hierarchy is built** (ADR-0019): a bottom-up pass over the recorded levels (depth 1 .. root) summarizes each level's nodes via `summarize_draft` + `commit_summarize(SummarizeDpScope::Subtree)`, batched on the ThreadPool when a level has > 1 node and `max_concurrency > 1`, else serial. The final root's Subtree-scope commit IS the canonical whole-tree fidelity DP, so no separate `compute_fidelity_loss` is needed. Depths are set at creation (ADR-0023 D5 — no `compute_subtree_depths` pass runs), and the build persists tree + hierarchy atomically (`save_tree_with_hierarchy`, ADR-0023 D3). The birth embedding is replaced by the summarizer's re-embed of the draft during the deferred pass. Leaf embeddings are computed exactly once per leaf.

### 5. Convergence and the forest handling

After a level: exactly 1 community → that node IS the root; more than 1 → ascend one level over the next level's centroids. Level cap 16 (`kMaxLevels`), with a degenerate last resort: if the community count stops decreasing or the cap is reached, a final root is created over ALL current nodes (documented). IMPORTANT structural fact: the arena is a FOREST during the build — each new internal node is set_root'd as it is created, and the final root is set at convergence; the whole-tree fidelity DP runs in the deferred summarization pass.

### 6. Small inputs

0 leaves → empty tree persisted (load_tree on it throws, per the store contract) and root 0 returned. 1 leaf → the leaf is the root. 2–7 leaves → Leiden decides: a flat root over all leaves is correct when they are genuinely one category (ADR-0017 — no summarizing root by rule).

## Consequences

1. The build is deterministic and dependency-free (no external graph library, no ANN index in v0).
2. Arity is unbounded by design (ADR-0017): a community Leiden does not split stays one node regardless of size; the heap model's selective per-child popping (ADR-0017 §2) removes the budget hazard that motivated the original cap.
3. Build cost is dominated by the exact kNN (O(n²) per level) and by one LLM summarize per internal node (all in the deferred pass); HNSW is the drop-in scale-up and the maintainer's re-clustering covers build mistakes incrementally (ADR-0005 §4 amendment).
4. The built tree feeds `retrieve` unchanged — same arena, same store contract, same NodeId stability.
5. Reproducibility: identical leaf sets + identical embedder + deterministic LLM drafts (temperature 0) → identical trees.
6. The level loop is deterministic and LLM-free from start to finish; the ONLY LLM calls in `build_tree` happen in the deferred summarization pass (ADR-0019). The tree shape at level ≥ 2 may differ from pre-0019 builds, because clustering uses child-centroid means rather than summary re-embeddings.
