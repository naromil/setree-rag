# ADR-0018: Layer Invariant and Absolute-Space Descent for Insert

**Status:** Accepted
**Date:** 2026-08-18
**Amended:** 2026-08-21 — insert no longer creates internal nodes (γ-fail removed); maintenance is the sole structure authority
**Source:** Grilling session — Insertion Improvement (Q1–Q15)
**Amends:** ADR-0017 §7 (insert may now create internal nodes; descent formula replaced) — **reversed by the 2026-08-21 amendment**
**Amends:** ADR-0004 §3a (insert remains LLM-free and deterministic; structural action expanded) — **structural action reverted by the 2026-08-21 amendment**
**Amends:** ADR-0009 §2 (whole-tree fidelity/loss recompute → incremental along affected path)

## Context

ADR-0017 §7 established that "insert never creates internal nodes (only build does)" and removed the split mechanism. The descent formula (`delta_attach` / `delta_descend` via `marginal_attach_norm`) compared predicted fidelity norms — a directionless metric that suffered a dilution pathology: `delta_attach(P)` is O(1/n), so a leaf perfectly fitting a small niche cluster under a large root stopped at the root (strict `0 < 0` fails when both deltas ≈ 0). The formula was also inconsistent with the retrieval model, which uses `emb + fid` (directional, centroid-aware).

This ADR introduces a strict tree-model invariant (homogeneous children) and replaces the descent formula with an absolute-space cosine rule aligned with the retrieval model's `emb + fid` representation.

**Amendment (2026-08-21):** the cohesion-based γ stop rule shipped with this ADR's original text was removed after real-data verification: it fragmented the tree badly (18–30 singleton branches on a 30-insert replay — every γ-fail created a one-leaf internal node that only maintenance could merge back). Insert is now a pure greedy max-cos descent to a leaf-parent with NO branch creation; maintenance (Leiden re-clustering) is the sole structure authority. The Layer Invariant, the absolute-space `emb + fid` formula, and the path-local DP recompute are unchanged.

## Decisions

### 1. Layer Invariant — strict tree model

Every internal node is either a **leaf-parent** (all children are leaves) or a **branch-parent** (all children are internal nodes). Mixed children are forbidden. Build satisfies this naturally (Leiden produces homogeneous levels). Insert and maintenance must preserve it.

New glossary terms: Leaf-Parent, Branch-Parent, Layer Invariant (CONTEXT.md).

### 2. Descent Rule — absolute-space cosine, pure greedy (amended 2026-08-21)

At each internal frame P, descend into the internal child whose leaf-centroid is most aligned with the new fact:

- `C_best = argmax_i cos(new_emb, emb(C_i) + fid(C_i))` over P's internal children (tie → lowest child_id).

Repeat until P is a leaf-parent (all children are leaves), then attach the new leaf directly under P. No cohesion computation, no threshold, no stop rule, and NO creation of internal nodes at insert time — a genuinely new topic attaches to the nearest leaf-parent and is re-clustered into its own branch by maintenance when the loss/fidelity signals fire.

*Original γ rule (superseded):* the original text compared `s_best` against `cohesion(P) = median_i cos(emb(C_i) + fid(C_i), emb(P) + fid(P))` and created a new internal node N under P when `s_best < cohesion(P)` (γ-fail). Removed 2026-08-21: real-data verification showed γ-fail firing constantly (a single-child branch-parent has cohesion 1.0, so γ-fail fired for almost every fact) and fragmenting the tree into singleton branches. The old marginal-drift rule's dilution pathology is still fixed — the absolute-space cosine formula is retained — but the stop rule is gone.

The formula uses `emb(C_i) + fid(C_i) ≈ centroid(leaves(C_i))` — the same quantity as the retrieval capability score's directional term, but without the `−emb(P)` framing. This is intentional: descent is a "where does this new point belong" decision (absolute space), retrieval is a "which child is most informative given where I am" decision (relative to parent).

Tie-break: lowest `child_id` wins (deterministic, matches ADR-0017 §10 and ADR-0013).

### 3. Insert never creates internal nodes (amended 2026-08-21)

The γ-fail birth (a new internal node N under P carrying the triggering assertion's text and embedding) is REMOVED. Insert adds exactly one node — the new leaf — always under a leaf-parent. The Layer Invariant is trivially preserved: insert only ever attaches leaves to leaf-parents.

*Original text (superseded):* "When γ fails at branch-parent P, create internal node N: text = triggering assertion's text, own_embedding = new_emb, fidelity = zero_vec, loss = 0, and attach the new leaf as N's only child. This mirrors the empty-root birth behavior. No LLM call — the real summary is deferred to maintenance."

### 4. Two actors create internal nodes (amended 2026-08-21)

1. **Build** — Leiden clusters → internal nodes (ADR-0014).
2. **Maintenance** — Regroup re-clusters a child set into new internal nodes (Leiden, or LLM-facilitated below k_min); Flatten promotes grandchildren. Maintenance is the SOLE structure authority after build.

ADR-0017 §7's claim "insert never creates internal nodes (only build does)" is restored, with the correction that maintenance also creates internal nodes (Regroup's new internal siblings).

### 5. Maintenance guard — ship together (S1b)

The Layer Invariant constrains maintenance's structural actions:
- **Flatten** (promote grandchild up to P): cannot currently violate the Layer Invariant — a leaf-parent has no grandchildren to promote (leaves have no children), and flatten at a branch-parent only ever promotes internal grandchildren. The guard below is therefore future-proofing, not a current-code fix.
- **Regroup** (new internal siblings under P): currently fails fast at a leaf-parent (a flagged/anomalous child must be internal — maintain_subtree.cpp). The transitional guard changes this from a fail-fast throw to a silent skip at leaf-parents, until the full maintenance update lands.

**Transitional guard:** maintenance skips Flatten and Regroup at leaf-parents until the full maintenance update (leaf-parent → branch-parent promotion) lands. The full maintenance enhancement is a separate future task.

### 6. Pre-maintenance duplicate-text window — root only (amended 2026-08-21)

The insert-only root carries the first assertion's text until maintenance summarizes it; if retrieval partially expands the root (not all children selected), the root's text can duplicate its first leaf's text in the cover output. This is a transient duplication, not corruption — the window closes when maintenance summarizes the root. The γ-fail node's window (original §6) is gone with the γ-fail node.

### 7. Incremental fidelity/loss recompute

After attach, recompute fidelity and loss incrementally along the affected path (not whole-tree). The affected path is `[accepting_parent, ..., root]` — the ancestor chain of the newly attached leaf. This reuses the Subtree-scope DP from ADR-0015 (`compute_subtree_fidelity_loss`), which already shares the canonical ADR-0003 §3–§4 recurrence, so the path-local recompute stays equivalent to the whole-tree result for the affected nodes.

### 8. affected_path semantics

`InsertResult.affected_path` = reversed descent path = `[accepting_parent, ..., root]`. The accepting parent is always a leaf-parent (insert never creates internal nodes). The new leaf is returned as `InsertResult.leaf_id` (first field), NOT included in `affected_path` — consistent with current behavior.

## Considered Options

- **(a) Relative-space descent (with `−emb(P)`)** — rejected: descent is an absolute "where does this belong" decision, not a relative "which child is most informative" decision. The `−emb(P)` framing is correct for retrieval but wrong for placement.
- **(b) Absolute cosine threshold (e.g., 0.5)** — rejected: embedder-specific, scale-dependent. Violates the scale-adaptivity discipline (algorithm.md §8).
- **(c) Relative-to-siblings threshold** — viable but more complex than γ. Rejected in favor of γ (itself later removed — see (f)).
- **(d) Synchronous summary on second-child transition (W2)** — rejected: breaks the "insert is no-LLM" invariant (ADR-0004 §3a).
- **(e) Weaken the invariant (R3)** — rejected: the strict invariant is the central structural claim; weakening it collapses the design.
- **(f) Cohesion-based γ stop rule (original §2)** — adopted 2026-08-18, removed 2026-08-21: real-data verification showed it fragmenting the tree into singleton branches (18–30 on a 30-insert replay). The γ-fail birth created one-leaf internal nodes that only maintenance could merge back — insert-time branch creation was the wrong authority for structure. Replaced by pure greedy descent; maintenance re-clustering is the safety net for genuinely new topics.

## Consequences

1. **ADR-0017 §7 restored (with the maintenance correction).** Insert never creates internal nodes; maintenance (Regroup) does. `DescentResult.split_needed` and `SplitCandidate` (already dead per ADR-0017) are confirmed removed. The descent function is rewritten: `marginal_attach_norm` and the `delta_attach` / `delta_descend` comparison were replaced by the absolute-space cosine rule (original), and the cohesion/γ machinery (`cohesion` median, γ-fail birth) is now removed (amendment) — the descent is `descend_to_leaf_parent`, a pure greedy argmax.
2. **New whole-tree invariant.** The Layer Invariant must be preserved by all mutating code (insert, build, maintenance). A transitional maintenance guard (S1b) is required until the full maintenance update lands.
3. **Insert-only workflow stays flat until maintenance.** Without build, the root is a leaf-parent and stays one — insert always attaches leaves directly. The descent formula is dead code for insert-only workflows until maintenance promotes the root to a branch-parent.
4. **Single-child branch-parents always descend (amended).** The original γ rule created a new internal sibling at a single-child branch-parent for almost any fact (cohesion = 1.0); the amended rule descends through the single child like any other branch-parent. Siblings at single-child branch-parents are now purely a maintenance concern.
5. **Transient misplacement.** Insert is conflict-blind (ADR-0004 §3a). A genuinely new topic is placed under the nearest existing leaf-parent with incidental similarity; maintenance re-clustering is the safety net. Accepted as the cost of LLM-free deterministic insert — and now the tree never fragments at insert time.
6. **Incremental recompute.** `compute_fidelity_loss` changes from whole-tree to path-local. Implementation must ensure the path-local recompute is equivalent to the whole-tree result for the affected nodes.

## References

- ADR-0017 §7 — "insert never creates internal nodes" (restored by the 2026-08-21 amendment, with the maintenance correction); §10 — tie-break convention (reused).
- ADR-0004 §3a — synchronous insert = embed + place + DP propagate, no LLM, conflict-blind (preserved; structural action reverted to leaf-attach-only).
- ADR-0003 — fidelity definition (`fid(P) ≈ centroid(leaves(P)) − emb(P)`); the identity `emb(P)+fid(P) ≈ centroid(leaves(P))` is the basis for the descent formula.
- ADR-0009 — node data model (own_embedding, fidelity, loss stored per node).
- ADR-0013 — Leiden "lowest id wins" tie convention.
- algorithm.md §8 — scale-adaptivity discipline (no absolute-scale constants; motivates cosine over absolute thresholds).