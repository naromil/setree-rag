# ADR-0014: Initial Build Orchestration — build_tree (Exact kNN + Leiden + Arity Cap)

**Status:** Accepted
**Date:** 2026-08-06
**Source:** V0 implementation session (ses_05a7 continuation) — slice-grilling + implementation records
**Resolves:** ADR-0004 §2's open build-pipeline question (how the deterministic initial build assembles the tree), and ADR-0006's slice-4f amendment (exact kNN for v0; HNSW as the documented scale-up path).

## Context

ADR-0004 §2 locked the hybrid build (TC7): a deterministic clusterer at initial build time, with the AI maintainer re-clustering ragged subtrees at maintenance time, and a hard branching-factor cap of 7 (a capability failure multiplies context by arity in the tree cut — ADR-0004 §2b). ADR-0006's slice-4f amendment locked exact kNN for v0 with HNSW knobs (M=16, ef_construction=200, ef_search=50, k=32) as the documented scale-up contract. This ADR locks the build pipeline implemented in slice 4f: `build_tree`.

## Decisions

### 1. Public API

`build_tree(leaves, embedder, llm, store, opts) → BuildResult{tree, root}` with `LeafInput{text}`, `BuildOptions{resolution=1.0, k_neighbors=32, max_concurrency, summarize}`. All option/input validation happens BEFORE any mutation or LLM call (blank leaf → invalid_argument; resolution ≤ 0, k_neighbors == 0 → invalid_argument; embedder.dim() == 0 → logic_error). The function persists via `store.save_tree(tree)` itself and returns the moved Tree + root so the host can serve queries immediately.

### 2. Exact kNN for v0 (HNSW deferred)

The level graph is built by exact brute-force kNN: embeddings L2-normalized once, cosine similarities clamped at 0 (negative similarities are never edges), per-vertex top-k by (similarity desc, id asc), undirected symmetric edges with weight = similarity. k = 32 default. HNSW remains the documented scale-up path (ADR-0006 amendment): when corpus size makes brute-force quadratic cost unacceptable, swap the builder behind the same `knn_graph` contract.

### 3. Per-level pipeline

For each level's vertex set (embeddings in hand): knn_graph → leiden_communities → natural_subcluster (recursive Leiden on each community's induced subgraph while it makes progress — ≥ 2 sub-communities with max sub-size < current size; otherwise the community stays flat; bisection was the old arity-cap fallback and is gone). Result: every community is Leiden's own partition — pairs and trios included.

### 4. Node construction and summarization

Each community becomes ONE internal node: child_ids in ascending member order, birth own_embedding = the mean of the members' own_embeddings, text initially empty. Nodes are then summarized bottom-up (creation order) with the offset-aware summarizer (ADR-0012). Level 1 is a clean children-only rewrite (leaves have zero fidelity → the ε-gate admits all children but leaves have no proper descendants → no anchors); higher levels exercise the (Fb″) anchor walk naturally on real-fidelity children. The mean birth embedding is overwritten by the summarizer's re-embed of the draft. Leaf embeddings are computed exactly once per leaf.

*The final two sentences are superseded by the ADR-0019 amendment below: node construction in the level loop no longer summarizes, and the birth embedding is no longer overwritten during the loop. All summarization is deferred to a single global pass after the hierarchy is built.*

### 5. Convergence and the forest handling

After a level: exactly 1 community → that node IS the root; 2–7 communities → a NEW summarizing root over them (mean birth embedding, summarized once); more than 7 → ascend one level over the post-summarize own_embeddings. Level cap 16, with a degenerate last resort: if the community count stops decreasing or the cap is reached, a final root is created over ALL current nodes (arity violation accepted and documented). IMPORTANT structural fact: the arena is a FOREST during the build — `summarize_subtree`'s whole-tree fidelity DP walks from `tree.root()`, so each new internal node is set_root'd BEFORE its own summarize; the final root is set at convergence.

### 6. Small inputs

0 leaves → empty tree persisted (load_tree on it throws, per the store contract) and root 0 returned. 1 leaf → the leaf is the root. 2–7 leaves → Leiden yields one community → a single internal root over all leaves, summarized once.

## Consequences

1. The build is deterministic and dependency-free (no external graph library, no ANN index in v0).
2. Every internal node has ≤ 7 children (except the documented degenerate root), keeping the tree cut's arity-multiplier bounded (ADR-0004 §2b).
3. Build cost is dominated by the exact kNN (O(n²) per level) and by one LLM summarize per internal node; HNSW is the drop-in scale-up and the maintainer's re-clustering covers build mistakes incrementally (ADR-0005 §4 amendment).
4. The built tree feeds `retrieve` unchanged — same arena, same store contract, same NodeId stability.
5. Reproducibility: identical leaf sets + identical embedder + deterministic LLM drafts (temperature 0) → identical trees.

## Amendment (ADR-0017): arity cap removed — natural sub-clustering, new convergence rule

Date: 2026-08-17

The hard arity cap is removed (ADR-0017 §7). The build pipeline above is amended:

1. **§1 — `BuildOptions.arity_cap` is removed**, along with its `arity_cap == 0` validation guard: `BuildOptions{resolution=1.0, k_neighbors=32, max_concurrency, summarize}`.
2. **§3 — `enforce_arity_cap` becomes natural sub-clustering:** recursively Leiden-sub-cluster each oversized community while Leiden makes progress (≥ 2 sub-communities with max sub-size < current size); the similarity-greedy bisection fallback and the `≤ arity_cap` result contract are gone — a community Leiden does not split stays one node regardless of size.
3. **§5 — convergence:** exactly 1 community → that node IS the root; more than 1 → ascend one level. The 2–7 vs > 7 split is gone; the 16-level cap (`kMaxLevels`) remains the degenerate guard.
4. **§6 — small inputs:** 2–7 leaves no longer imply a summarizing root by rule; Leiden decides — a flat root over all leaves is correct when they are genuinely one category.
5. **Consequence 2** ("every internal node has ≤ 7 children") is superseded: arity is unbounded by design; the heap model's selective per-child popping (ADR-0017 §2) removes the budget hazard that motivated the cap.

## Amendment (ADR-0019): centroid-based clustering + deferred global summarization

Date: 2026-08-21

`build_tree` now (1) clusters by **leaf-centroid** (the exact size-unweighted mean of each node's children's centroids, LLM-free) instead of post-summarize node embeddings, and (2) defers ALL summarization to a single global level-by-level pass AFTER the hierarchy is built, so each level's Leiden no longer depends on the previous level's summarization. The rest of this amendment supersedes the corresponding sections above; see ADR-0019 for the enabling identity and full rationale.

1. **§2/§3 — the level graph clusters over centroids, not post-summarize embeddings.** Each level vertex carries a centroid = the size-unweighted mean of its children's centroids (leaves: centroid = own_embedding, since fidelity = 0); this equals the mean of the subtree's leaf own_embeddings only when the children have equal sizes. `knn_graph` → `leiden_communities` → `natural_subcluster` run over that level's centroids, which are computed LLM-free bottom-up and returned up the loop. No post-summarize re-embedding participates in clustering.
2. **§4 — node construction does NOT summarize.** Each community becomes one parent via a no-summarize `create_parent`: birth own_embedding = mean of the children's own_embeddings, text empty, centroid = mean of the children's centroids (returned, not stored). Summarization is deferred to a single global pass after the hierarchy is built.
3. **§5 — summarization is a single deferred global pass.** After convergence, a bottom-up pass over the recorded levels (depth 1 .. root) summarizes each level's nodes via `summarize_draft` + `commit_summarize(SummarizeDpScope::Subtree)`, batched on the ThreadPool when a level has > 1 node and `max_concurrency > 1`, else serial. The final root's Subtree-scope commit IS the canonical whole-tree fidelity DP, so no separate `compute_fidelity_loss` is needed. `compute_subtree_depths` + `store.save_tree` follow.
4. The level loop is deterministic and dependency-free (LLM-free) from start to finish; the ONLY LLM calls in `build_tree` happen in the deferred summarization pass. Aggregate LLM call count is unchanged (one per internal node), but calls no longer interleave between levels.

**Behavioral change:** the hierarchy now clusters by leaf-centroid instead of post-summarize summary embeddings, so the tree shape may differ in general — which specific nodes group at level ≥ 2 — even where LLM call counts coincide.

## Amendment (ADR-0020): singleton carry-forward — merge removed, wrapper introduced

Date: 2026-08-21

`merge_small_communities` and `BuildOptions.min_comm_size` are removed (ADR-0020). The per-level recipe is now `knn_graph` → `leiden_communities` → `natural_subcluster`; communities of size ≥ 2 (pairs/trios included) become internal nodes; singleton communities create no parent and carry forward to the next level's Leiden; a carried singleton leaf is wrapped (1-child internal, leaf's text+embedding, zero fidelity, no LLM call) only when it becomes a child of a branch-parent (Layer Invariant, ADR-0018 §1). Leaves end up at natural (varying) depths. See ADR-0020 for the full decision and consequences.
