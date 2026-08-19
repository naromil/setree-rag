# ADR-0018: Layer Invariant and Absolute-Space Descent for Insert

**Status:** Accepted
**Date:** 2026-08-18
**Source:** Grilling session — Insertion Improvement (Q1–Q15)
**Amends:** ADR-0017 §7 (insert may now create internal nodes; descent formula replaced)
**Amends:** ADR-0004 §3a (insert remains LLM-free and deterministic; structural action expanded)
**Amends:** ADR-0009 §2 (whole-tree fidelity/loss recompute → incremental along affected path)

## Context

ADR-0017 §7 established that "insert never creates internal nodes (only build does)" and removed the split mechanism. The descent formula (`delta_attach` / `delta_descend` via `marginal_attach_norm`) compared predicted fidelity norms — a directionless metric that suffered a dilution pathology: `delta_attach(P)` is O(1/n), so a leaf perfectly fitting a small niche cluster under a large root stopped at the root (strict `0 < 0` fails when both deltas ≈ 0). The formula was also inconsistent with the retrieval model, which uses `emb + fid` (directional, centroid-aware).

This ADR introduces a strict tree-model invariant (homogeneous children), replaces the descent formula with an absolute-space cosine rule aligned with the retrieval model's `emb + fid` representation, and allows insert to create internal nodes when no existing branch is suitable.

## Decisions

### 1. Layer Invariant — strict tree model

Every internal node is either a **leaf-parent** (all children are leaves) or a **branch-parent** (all children are internal nodes). Mixed children are forbidden. Build satisfies this naturally (Leiden produces homogeneous levels). Insert and maintenance must preserve it.

New glossary terms: Leaf-Parent, Branch-Parent, Layer Invariant (CONTEXT.md).

### 2. Descent Rule — absolute-space cosine, cohesion-based γ threshold

At a branch-parent P with internal children {C_i}:
- Compute `s_best = max_i cos(new_emb, emb(C_i) + fid(C_i))` — the child whose leaf-centroid is most aligned with the new fact (tie → lowest child_id).
- Compute `cohesion(P) = median_i cos(emb(C_i) + fid(C_i), emb(P) + fid(P))` — the lower-middle median over the internal children of how aligned each child's leaf-centroid is with the parent's own leaf-centroid (the cluster's intrinsic cohesion).
- If `s_best > cohesion(P)`: descend into the best child. If `s_best == cohesion(P)`: descend (tie → descend).
- If `s_best < cohesion(P)`: no existing branch is closer to the new fact than the children are to each other (as measured through P's centroid) → create a new internal node N under P (§3).

At a leaf-parent: always attach the new leaf directly. No threshold, no descent decision.

*Clarification (implementation):* a branch-parent whose leaf-centroid is exactly zero (a balanced parent whose children's centroids cancel) yields `cohesion(P) = 0` automatically — `cosine_similarity`'s zero-denominator guard returns 0.0F for every child, so any directional child wins and the descent always descends; the tie case (`s_best == 0 == cohesion(P)`) also descends into the lowest-id child (tie → descend, never create). No special-casing is needed.

*Degenerate cohesion = 0 (accepted):* when the children's centroids are mutually orthogonal to the parent's centroid, `cohesion(P) = 0` and γ-fail fires only for facts anti-aligned with every child (`s_best < 0`); all other facts are absorbed into the cluster. Wide-top-level absorption (a broad root whose children's centroids cancel) is a known limitation — genuinely new topics are absorbed rather than given a new branch. Multi-level lookahead (comparing against grandchildren) is future work.

*Single-child branch-parent behavior change:* with exactly one internal child C₁, the DP identity `emb(P) + fid(P) == emb(C₁) + fid(C₁)` makes `cohesion(P) = cos(C₁, P) = 1.0`, so γ-fail fires for any fact with `s_best < 1.0` (i.e. almost always) — a single-child branch-parent now creates a new internal sibling instead of always descending (the old `s_parent` rule always descended). Accepted: siblings at single-child branch-parents are now an insert concern, not only a maintenance concern.

The formula uses `emb(C_i) + fid(C_i) ≈ centroid(leaves(C_i))` — the same quantity as the retrieval capability score's directional term, but without the `−emb(P)` framing. This is intentional: descent is a "where does this new point belong" decision (absolute space), retrieval is a "which child is most informative given where I am" decision (relative to parent). The old `delta_norm` metric discarded direction and had the O(1/n) dilution pathology; the new formula is direction-aware and dilution-free.

*Nearest-neighbor hybrid (out of scope / future work):* an alternative cohesion definition `cohesion(P) = median_i max(cos(c_i, centroid(P)), max_{j≠i} cos(c_i, c_j))` — measuring each child against both the parent centroid and its nearest sibling — was considered and explicitly deferred. The current definition (child vs parent centroid only) is the minimal change that fixes the γ-fail blind spot.

Tie-break: lowest `child_id` wins (deterministic, matches ADR-0017 §10 and ADR-0013).

### 3. New internal node birth — triggering assertion's text, assertion embedding

When γ fails at branch-parent P, create internal node N:
- `text = <triggering assertion's text>`, `is_leaf = false`, `own_embedding = new_emb` (the triggering assertion's embedding, NOT a re-embedding of the text).
- `fidelity = zero_vec`, `loss = 0` — honest zero-fidelity birth (single leaf child whose embedding equals N's own_embedding → `fid(N) = mean(emb(leaf)) − emb(N) = 0`).
- Attach the new leaf as N's only child.

This mirrors the empty-root birth behavior (first insert creates root with the first assertion's text, `own_embedding=leaf_embedding`). No LLM call — the real summary is deferred to maintenance. N carries the triggering assertion's text so retrieval renders it visibly when selected; it is carried (hidden) only while ALL its children are selected.

### 4. Three actors create internal nodes

1. **Build** — Leiden clusters → internal nodes (ADR-0014).
2. **Insert** — γ-fail creates a new internal node under a branch-parent (this ADR).
3. **Maintenance** — promotes a leaf-parent to a branch-parent by partitioning its leaves into sub-communities, each under a new internal node (future update; not in this ADR's implementation scope).

ADR-0017 §7's claim "insert never creates internal nodes (only build does)" is reversed. Maintenance's Regroup action already created internal nodes (re-clustering C_k's children into new internal siblings), so the ADR-0017 claim was imprecise about maintenance.

### 5. Maintenance guard — ship together (S1b)

The Layer Invariant constrains maintenance's structural actions:
- **Flatten** (promote grandchild up to P): cannot currently violate the Layer Invariant — a leaf-parent has no grandchildren to promote (leaves have no children), and flatten at a branch-parent only ever promotes internal grandchildren. The guard below is therefore future-proofing, not a current-code fix.
- **Regroup** (new internal siblings under P): currently fails fast at a leaf-parent (a flagged/anomalous child must be internal — maintain_subtree.cpp). The transitional guard changes this from a fail-fast throw to a silent skip at leaf-parents, until the full maintenance update lands.

**Transitional guard:** maintenance skips Flatten and Regroup at leaf-parents until the full maintenance update (leaf-parent → branch-parent promotion) lands. The insert change and this guard ship in the same commit. The full maintenance enhancement is a separate future task.

### 6. Pre-maintenance duplicate-text window — accepted (W3)

A newly created internal node N carries the triggering assertion's text until maintenance summarizes it. If N gains a second leaf child and retrieval partially expands N (not all children selected), N appears in the cover output with its text — which is identical to its first leaf's text, so a partial expansion can emit the same assertion twice (once as N's text, once as the first leaf's text). This is a transient duplication (the leaf children still appear; the parent's text is a copy of the first leaf's), not corruption — the duplication closes when maintenance summarizes N. The same window exists for the root (insert-only root carries the first assertion's text).

### 7. Incremental fidelity/loss recompute

After attach, recompute fidelity and loss incrementally along the affected path (not whole-tree). The affected path is `[accepting_parent, ..., root]` (or `[N, P, ..., root]` for the γ-fail case) — the ancestor chain of the newly attached leaf. This reuses the Subtree-scope DP from ADR-0015 (`compute_subtree_fidelity_loss`), which already shares the canonical ADR-0003 §3–§4 recurrence, so the path-local recompute stays equivalent to the whole-tree result for the affected nodes.

### 8. affected_path semantics

`InsertResult.affected_path` = reversed descent path = `[accepting_parent, ..., root]`. For the γ-fail case, the accepting parent is N (the newly created internal node), so `affected_path = [N, P, ..., root]`. The new leaf is returned as `InsertResult.leaf_id` (first field), NOT included in `affected_path` — consistent with current behavior.

## Considered Options

- **(a) Relative-space descent (with `−emb(P)`)** — rejected: descent is an absolute "where does this belong" decision, not a relative "which child is most informative" decision. The `−emb(P)` framing is correct for retrieval but wrong for placement.
- **(b) Absolute cosine threshold (e.g., 0.5)** — rejected: embedder-specific, scale-dependent. Violates the scale-adaptivity discipline (algorithm.md §8).
- **(c) Relative-to-siblings threshold** — viable but more complex than γ. γ's elegance: no external threshold, just a two-way comparison (best child vs parent). Rejected in favor of γ.
- **(d) Synchronous summary on second-child transition (W2)** — rejected: breaks the "insert is no-LLM" invariant (ADR-0004 §3a).
- **(e) Weaken the invariant (R3)** — rejected: the strict invariant is the central structural claim; weakening it collapses the design.

## Consequences

1. **ADR-0017 §7 reversed.** Insert now creates internal nodes (γ-fail case). `DescentResult.split_needed` and `SplitCandidate` (already dead per ADR-0017) are confirmed removed. The descent function is rewritten: `marginal_attach_norm` and the `delta_attach` / `delta_descend` comparison are replaced by the absolute-space cosine rule.
2. **New whole-tree invariant.** The Layer Invariant must be preserved by all mutating code (insert, build, maintenance). A transitional maintenance guard (S1b) is required until the full maintenance update lands.
3. **Insert-only workflow stays flat until maintenance.** Without build, the root is a leaf-parent and stays one — insert always attaches leaves directly. The descent formula and γ-fail action are dead code for insert-only workflows until maintenance promotes the root to a branch-parent.
4. **Single-child branch-parent behavior change.** When P has exactly one internal child C₁, `emb(P)+fid(P) == emb(C₁)+fid(C₁)` (fid definition), so `cohesion(P) = cos(C₁, P) = 1.0` — γ-fail fires for any fact with `s_best < 1.0` (i.e. almost always). A single-child branch-parent now creates a new internal sibling instead of always descending (the old `s_parent` rule always descended). Accepted: siblings at single-child branch-parents are now an insert concern, not only a maintenance concern.
5. **Transient misplacement.** Insert is conflict-blind (ADR-0004 §3a). A genuinely new topic may be placed under an existing branch with incidental similarity. Maintenance is the safety net. Accepted as the cost of LLM-free deterministic insert.
6. **Incremental recompute.** `compute_fidelity_loss` changes from whole-tree to path-local. Implementation must ensure the path-local recompute is equivalent to the whole-tree result for the affected nodes.

## References

- ADR-0017 §7 — "insert never creates internal nodes" (reversed by this ADR); §10 — tie-break convention (reused).
- ADR-0004 §3a — synchronous insert = embed + place + DP propagate, no LLM, conflict-blind (preserved; structural action expanded).
- ADR-0003 — fidelity definition (`fid(P) ≈ centroid(leaves(P)) − emb(P)`); the identity `emb(P)+fid(P) ≈ centroid(leaves(P))` is the basis for the descent formula.
- ADR-0009 — node data model (own_embedding, fidelity, loss stored per node).
- ADR-0013 — Leiden "lowest id wins" tie convention.
- algorithm.md §8 — scale-adaptivity discipline (no absolute-scale constants; motivates γ over absolute threshold).
