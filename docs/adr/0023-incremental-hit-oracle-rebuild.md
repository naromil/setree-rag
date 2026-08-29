# ADR-0023: Incremental HIT-Oracle Rebuild with Interval Carry-Forward and Faithfulness-Gated Reuse

The component-based loss-gated rebuild (ADR-0021/0022) with `loss_baseline`/`fidelity_baseline` calibration and forced-grouping endpoint reproduction proved too coarse for incremental inserts (the e2e 30-insert case buried a fact under a bloated leaf-parent and `trigger_maintain` left the tree byte-identical). We replace it with an always-upward, per-Clustering-Level incremental rebuild driven by a persisted HIT oracle (`CommunityState` per level), G1 `O(level_size·d)` kNN patching, retained `natural_subcluster` as the final partition step, interval carry-forward on `height = subtree_depth`, and faithfulness-gated summary reuse; the worker remains the sole writer with a two-phase drain (structural → faithfulness resummarization).

## Context

ADR-0021 introduced a loss-leg gate (`per_level_loss > λ_l·loss_baseline`) and a component floor to decide when to rebuild, with endpoints dissolved via must-link forced groups (ADR-0022). The gate depends on stable baselines (`refresh_baselines`) that lag behind inserts, and the component scan is topmost-first over lossy nodes — a single-insert trigger rarely fires, while a burst still needs a staleness recovery path. The paper [Maintaining Leiden Communities in Large Dynamic Graphs](https://arxiv.org/abs/2601.08554v5) by Chunxu Lin et al. and [randomvariable/hit-leiden](https://github.com/randomvariable/hit-leiden) show that incremental Leiden can instead track dirty communities via a hierarchical `CommunityState` (`G^p`, `ΔG^p`, `hierarchy_levels`) with per-level movement/refinement/aggregation, and that the Leiden aggregation hierarchy is not the domain tree — the domain tree is built level-by-level with its own Leiden per level.

## Decisions

### 1. Delete `loss_baseline` (and `fidelity_baseline` already deleted) — no baseline normalization

`per_level_loss(P) = loss(P)/(subtree_depth(P)+1)` stays as the per-node loss signal, but capability becomes `β·per_level_loss(P)` raw (no `/loss_baseline`; `β=1.0` placeholder until re-tuned). The faithfulness gate (`faithfulness < 60 or unknown`) replaces the fidelity-gated resummarization threshold (`ε = α₁·fidelity_baseline` is gone). The maintenance pass no longer calls `refresh_baselines`; `TreeStore::save_calibration_baselines` is retained only for `β/τ` if needed, not for loss.

_Rationale:_ baselines made the gate stable but also insensitive to single-insert drift; always-upward dirty propagation makes a gate unnecessary for structure — structure is driven by centroid/member-set change, not by loss magnitude. Faithfulness remains the only summarization gate.

### 2. Always-upward dirty propagation per Clustering Level

Insertion dirties `Clustering Level 0` (leaf level) via the placement rule (`argmax cos` over leaf `own_embedding`). For `L ≥ 0`, level `L` is **Dirty** iff its input member set changed or any input centroid moved (any floating-point change; `mean` over embeddings). If `L` is dirty, every level `>L` up to the root is dirty. Only dirty levels are reclustered; clean levels are skipped. Level sizes shrink quickly (`level 1+` much smaller than level 0), so rebuilding all ancestors remains fast. The component concept, endpoint, dead-node, and `λ_l`/`min_component_size` floor are retired.

**Implementation scope note:** the implemented dirty predicate is the level-0 member-count check (leaf count vs the stored level-0 kNN adjacency size): an unchanged count clean-skips the pass; a changed count reclusters ALL Clustering Levels (always-upward). The per-level centroid predicate above is not implemented.

### 3. Per-Clustering-Level HIT oracle (`Hierarchy State`) persisted in SQLite

One `CommunityState` (the `hit-leiden` `CommunityState` — `partition_state` + `hierarchy_levels` + per-level kNN adjacency for G1 patching) per Clustering Level is persisted in SQLite atomically with `save_tree` (`nodes/edges/root/hierarchy_state`). It is _oracle only_: it computes which communities are dirty at each level (via `ΔG^p`-style member/centroid deltas), but never defines `Tree` parent `child_ids`. The ephemeral alternative (rebuild `CommunityState` from `Tree` on startup) is rejected — it would lose the delta history needed for the first post-restart insert.

### 4. Per-level kNN graph: G1 incremental patch, `natural_subcluster` fully rerun

_For the kNN graph of a dirty Clustering Level:_ compute cosine between each new/changed centroid and every existing centroid at that level (`O(level_size·d)` per insertion), update the new node's top-k list, and for each existing node check if the new node evicts its current k-th neighbor (G1). `level_size` is the level's member count, not the whole tree.

_For `natural_subcluster`:_ after the first Leiden on the patched kNN graph, `natural_subcluster` is the second step that yields the final partition for that level. Because the subgraph per community is small, it is **fully rerun for each dirty community** (induced complete graph `k=m-1`, no incremental patch). The kNN for this substep is fully rebuilt each time it is used.

**Implementation scope note:** the per-level oracle struct is `setr::core::PerLevelHierarchyState` ("CommunityState" in this ADR is the HIT-paper term). The G1 patch is wired for level 0 only, gated to `new_leaves ≤ max(1, leaves/32)` (~3%); larger batches and all higher levels rebuild kNN fully. `natural_subcluster` reruns on the whole level partition (all communities), not per dirty community.

### 5. Interval carry-forward on `Height`

`Height` = `Node::subtree_depth` (longest leaf distance, updated dynamically at parent creation + whole-tree pass). `Clustering Level` ≠ `Height`. A node with `height(C_i) < height(P)-1` has interval presence on every Clustering Level in `[height(C_i), height(P)-1)` as a **single id, multi-level presence** (one `CommunityState` per Clustering Level, same id appears in multiple levels). If it joins a plural community at `L_mid`, its presence above `L_mid` is deleted (represented by its parent). Wrappers are not distinguished in community detection but are still created normally when a leaf attaches to a branch-parent to preserve the Layer Invariant.

### 6. Two-phase drain on the maintenance worker, faithfulness-gated reuse

The maintenance worker remains the **sole writer**; the server thread only enqueues mutations and the worker's drain loop (`Drain Loop`) coalesces bursts (rejected: synchronous structural phase on the caller thread — it would block `insert` RPCs and amplify bulk inserts). One drain pass is: **Phase 2 structural** (dirty-level rebuild via Decisions 2-5, creating Empty nodes) → `compute_fidelity_loss` → **Phase 3 faithfulness resummarization** (bottom-up, `faithfulness<60 or unknown`). Structurally clean nodes can still be re-summarized.

_Reuse:_ a new internal node tries to reuse a summary from its **candidate list = former parents of its children** (or the shared string when all children have identical summaries). A candidate is reusable iff `faithfulness(candidate_emb, centroid(new)) ≥ faithfulness_threshold` (same 60 as the gate). Among satisfying candidates, pick `argmax faithfulness` (tie → smallest former parent `NodeId`). No satisfying candidate ⇒ **Empty Node** (`text=""`, `own_embedding=mean(child own_embeddings)`, `subtree_depth` set, fidelity pending) which is summarized fresh in Phase 3. The identical-children fast-path is also gated — no bypass.

## Consequences

- **No baselines to tune or refresh.** `refresh_baselines` and the staleness `loss_baseline` path are retired; calibration surface shrinks to `τ/β/α₁` placeholders and `faithfulness_threshold` (60). The `TreeStore` calibration table may be pruned in a follow-up migration.
- **Deterministic, LLM-free structure.** Dirty-level rebuild is LLM-free; only Phase 3 calls the LLM. The whole pass remains deterministic (Leiden tie → smallest id, faithfulness `argmax` tie → smallest id).
- **Store migration.** New SQLite table(s) for `Hierarchy State` per Clustering Level, written atomically with the tree. Load must reconstruct `Tree` + `Hierarchy State`; a fresh DB starts empty at every level.
- **Loss of component isolation.** Every insert now dirties ancestors to root (always-upward) — no floor to skip small components. This fixes the buried-fact case but means the per-insert cost is `Σ_{dirty levels} (kNN patch + Leiden + natural_subcluster)`; `level 1+` is small, so p50 remains low, but a deep tree with many levels pays the full ladder.
- **Capability scale shift.** `β·per_level_loss` is now unnormalized; retrieval ranking will shift until `β` is re-tuned on a real KB (future-work.md A1). Until then `β=1.0` is a documented placeholder.

## Considered Options

- **Keep `loss_baseline` as a gate alongside dirty levels** — rejected: two competing definitions of "relevant" (loss breach vs centroid change) would diverge; the e2e finding shows the gate already missed relevant drift.
- **Synchronous structural phase on the caller thread** — rejected after grilling: it blocks the MCP `insert` ack, amplifies bulk inserts serially, and splits the sole-writer invariant across two threads.
- **Ephemeral `Hierarchy State` (rebuild from `Tree` on startup)** — rejected: first post-restart insert would have no `ΔG^p` history and would pay a full scan; persistence preserves the oracle's delta history.

## References

- ADR-0021/0022 (component rebuild, forced grouping) — superseded by Decisions 2/5.
- ADR-0006 (calibration lockdown) — `loss_baseline`/`fidelity_baseline` retired by Decision 1.
- `hit-leiden` (`2601.08554v5.pdf`, `src/core/algorithm/hit_leiden.rs`, `src/core/community_state.rs`) — HIT's per-level `G^p`/`ΔG^p` and `CommunityState` inform the oracle, but Leiden aggregation ≠ SETree tree structure (project note).
- `libs/maintain/src/cluster_hierarchy.cpp`, `libs/maintain/src/clustering.cpp` — retained `natural_subcluster` contract.
