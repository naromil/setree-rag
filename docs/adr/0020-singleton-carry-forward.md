# ADR-0020: Singleton Carry-Forward and the Carried-Singleton Wrapper in build_tree

**Status:** Accepted
**Date:** 2026-08-21
**Source:** `build_tree` rework — remove the small-community merge; carry singleton communities forward; wrap a carried singleton leaf only when it becomes a child of a branch-parent
**Amends:** ADR-0014 (per-level pipeline, §1 options); ADR-0018 §1 (Layer Invariant — wrapper mechanism); ADR-0019 (per-level loop recipe)

## Context

ADR-0014's pipeline ran `merge_small_communities` after Leiden on every level: any community with fewer than `min_comm_size` (ship default 4) members was absorbed into its most-similar neighboring community, iterated to fixpoint. That forced grouping had two costs:

1. **Rigid uniform-depth levels.** A singleton community (an isolated leaf with no positive-similarity edges — e.g. a genuinely new topic far from everything) was force-merged into the nearest cluster, so every leaf ended up at the same depth. The tree could not express "this fact stands alone" — it was always glued to the nearest category.
2. **A second merge knob.** `min_comm_size` duplicated Leiden's own resolution parameter: Leiden already decides what is a community; the merge floor then overrode that decision for small communities, including pairs and trios that Leiden had deliberately separated.

The merge also interacted badly with the Layer Invariant (ADR-0018 §1): a carried singleton leaf that survives to a higher level would sit among internal nodes, and any parent built over a mixed set would violate homogeneous children.

## Decisions

### 1. Remove `merge_small_communities` and `min_comm_size`

The merge step is deleted from the per-level recipe and from the public surface (`clustering.hpp`/`clustering.cpp`, `BuildOptions.min_comm_size`, its validation guard, and the pipeline docs). The per-level recipe is now exactly: `knn_graph` → `leiden_communities` → `natural_subcluster`. Leiden's partition is final — pairs and trios form internal nodes exactly like bigger communities.

### 2. Singleton communities carry forward

A community of size 1 creates NO parent: the member is carried forward to the next level's Leiden, appended after the new parents (both ascending — determinism preserved). In practice a carried singleton leaf does not rejoin a community — Leiden merge gains for an isolated vertex tend to be ≤ 0 — but this is not a proven guarantee: Leiden's local_moving only moves a vertex when the modularity gain is strictly positive, so a vertex with positive-similarity edges can still remain a singleton. It therefore typically survives level after level until the degenerate guard (no progress or the `kMaxLevels` cap) builds the final root over all current nodes.

### 3. The carried-singleton wrapper (Layer Invariant, ADR-0018 §1)

When a carried singleton LEAF becomes a child of a branch-parent (a parent whose other children are internal nodes), it is wrapped: a 1-child internal node carrying the leaf's text and own_embedding, a zero fidelity vector, and the leaf as its only child. The wrapper's centroid equals the leaf's centroid, so clustering is unaffected. NO summarization ever runs on a wrapper — it is never added to `levels`, so the deferred global pass (ADR-0019 §2) never calls the LLM for it. Its fidelity stays zero by construction: the DP recurrence gives `fidelity(wrapper) = centroid(children) − own_embedding = emb(leaf) − emb(leaf) = 0`.

Wrapping happens in exactly two places, both keeping a parent's children homogeneous:
- the **degenerate guard** (the real path — e.g. two clusters plus one isolated leaf: the final root's children are the internal nodes plus the wrapped leaf), and
- the per-community loop, **defensively only**: in practice a carried singleton does not rejoin a community (Leiden merge gains for an isolated vertex tend to be ≤ 0), so a mixed community is not expected — but this is not a proven guarantee, and the wrap preserves the Layer Invariant (ADR-0018 §1) if one ever occurs.

An all-leaf or all-internal parent is built exactly as before (plain `create_parent` over members ascending) — no wrapper.

### 4. Natural leaf depth

With the merge gone and singletons carried, leaves end up at **natural (varying) depths**: a leaf that clusters early sits deeper; a carried singleton joins only at the degenerate root and sits shallower. The tree now expresses "this fact stands alone" structurally.

## Consequences

1. **Permanent text duplication on wrappers — deliberate.** A wrapper's text is its leaf's text (coverage preserved), so the leaf's assertion appears twice in the arena. This is a PERMANENT window by design, distinct from ADR-0018 §6's transient insert-only duplication: the wrapper is never summarized, so the duplication never closes. It is bounded (one duplicate per carried singleton leaf, only at the degenerate/cap root) and invisible to retrieval (the wrapper is a structural shim; the cover walks through it to the leaf).
2. **Wrapping is expected only at the degenerate/cap root.** In practice a carried singleton does not rejoin a community (Leiden merge gains for an isolated vertex tend to be ≤ 0), so the per-community wrap is not expected to fire; the reachable wrap in practice is the degenerate guard's root over a mixed current set. This is not a proven guarantee — the per-community wrap remains a defensive invariant guard.
3. **Determinism preserved.** All orderings are pinned: parents ascending community id, carried singletons ascending vertex order appended after the parents, wrappers created in ascending leaf order, child lists `[internals ascending] + [wrappers ascending]`.
4. **LLM call count drops for singleton-heavy corpora.** A carried singleton leaf costs zero LLM calls (no parent, no wrapper summarization); the old merge forced it into a parent that then cost a call. Aggregate calls are now exactly one per internal node created by the loop plus the root.
5. **`min_comm_size` is gone from the config surface.** `BuildOptions` shrinks to `{resolution, k_neighbors, max_concurrency, summarize}`; the B5 config-key plan (T_periods/resolution/min_comm_size, ADR-0007 amendment) drops `min_comm_size`.
6. **Leaves at varying depths.** `subtree_depth` is no longer uniform across leaves; the maintainer's balance signal (algorithm.md §2.5) now sees the natural raggedness.

## Cross-references

- **ADR-0014 §1** — `BuildOptions{resolution=1.0, min_comm_size=4, k_neighbors=32, summarize}` → `BuildOptions{resolution=1.0, k_neighbors=32, summarize}`; the `min_comm_size == 0` validation guard is removed.
- **ADR-0014 §3 / ADR-0019 §1** — the per-level recipe drops `merge_small_communities`; singleton communities carry forward.
- **ADR-0018 §1** — the wrapper is the mechanism that keeps the Layer Invariant when a carried singleton leaf meets a branch-parent.
- **ADR-0018 §6** — the wrapper's duplication is permanent, unlike the insert-only transient window.