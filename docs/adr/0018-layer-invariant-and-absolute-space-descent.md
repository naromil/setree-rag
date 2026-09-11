# ADR-0018: Layer Invariant and Absolute-Space Descent for Insert — SUPERSEDED

> **Superseded (2026-08-26): §2 Descent Rule is replaced by global sibling-of-most-similar-leaf** — insertion now scans all leaves for `argmax_L cos(new_emb, emb(L))` (leaf `own_embedding`, tie → lowest leaf id) and attaches as a sibling under `parent(L_best)`. The level-by-level greedy `C_best = argmax_i cos(new_emb, emb(C_i)+fid(C_i))` descent is retired. Layer Invariant (§1), "insert never creates internal nodes" (§3 — with the ADR-0024 §1 born-root/leaf-root-wrap exceptions), two actors (§4), transitional guard (§5), duplicate-text window (§6), whole-tree DP recompute (§7), and affected_path (§8) remain in force. See `insert_leaf.cpp`.

**Status:** Superseded (Layer Invariant and §3/§7 remain; §2 descent retired)
**Date:** 2026-08-18
**Superseded:** 2026-08-26 (global sibling placement; insertion no longer level-by-level)
**Source:** Grilling session — Insertion Improvement (Q1–Q15)
**Amends:** ADR-0017 §7 (descent formula replaced by absolute-space cosine; insert never creates internal nodes); ADR-0004 §3a (insert remains LLM-free and deterministic; structural action reverted to leaf-attach-only); ADR-0009 §2 (the DP recompute stays whole-tree on insert — the path-local form was not shipped)
**Amended by:** ADR-0020 (carried-singleton wrapper — Layer Invariant mechanism); ADR-0021 (1-child internals transparent to the component traversal; endpoint rule); ADR-0024 §1 (leaf-root wrap — insert wraps a legacy leaf root instead of refusing, and the DP is whole-tree)

ADR-0017 §7 established that "insert never creates internal nodes (only build does)" and removed the split mechanism. The descent formula (`delta_attach` / `delta_descend` via `marginal_attach_norm`) compared predicted fidelity norms — a directionless metric that suffered a dilution pathology: `delta_attach(P)` is O(1/n), so a leaf perfectly fitting a small niche cluster under a large root stopped at the root (strict `0 < 0` fails when both deltas ≈ 0). The formula was also inconsistent with the retrieval model, which uses `emb + fid` (directional, centroid-aware).

This ADR introduces a strict tree-model invariant (homogeneous children) and replaces the descent formula with an absolute-space cosine rule aligned with the retrieval model's `emb + fid` representation. The cohesion-based γ stop rule that shipped with this ADR's original text was removed after real-data verification: it fragmented the tree badly (18–30 singleton branches on a 30-insert replay — every γ-fail created a one-leaf internal node that only maintenance could merge back). Insert is now a pure greedy max-cos descent to a leaf-parent with NO branch creation; maintenance (Leiden re-clustering) is the sole structure authority. The Layer Invariant, the absolute-space `emb + fid` formula, and the whole-tree DP recompute (§7) are unchanged.

## Decisions

### 1. Layer Invariant — strict tree model (REMAINS)

Every internal node is either a **leaf-parent** (all children are leaves) or a **branch-parent** (all children are internal nodes). Mixed children are forbidden. Build satisfies this naturally (Leiden produces homogeneous levels). Insert and maintenance must preserve it.

New glossary terms: Leaf-Parent, Branch-Parent, Layer Invariant (CONTEXT.md).

### 2. Placement Rule — global sibling of the most similar leaf (SUPERSEDED §2, 2026-08-26)

> **Retired:** the level-by-level greedy descent `C_best = argmax_i cos(new_emb, emb(C_i)+fid(C_i))` per branch-parent is retired.

Insertion now places **globally, not level-by-level**: scan every leaf `L` for most cosine-similar `own_embedding` to the new fact, attach as a sibling of that leaf:

- `L_best = argmax_L cos(new_emb, emb(L))` over all leaves (tie → lowest `NodeId`, deterministic).
- `P = parent(L_best)`; attach the new leaf under `P`.

`P` is necessarily a leaf-parent (Layer Invariant); the new leaf is a sibling of the best leaf. Edge case: a legacy leaf-root tree is first WRAPPED in a fresh internal frame (ADR-0024 §1 — `insert_leaf` no longer refuses), and `P` is that frame. `O(N_leaves·d_emb)` brute-force scan; `cosine_similarity` zero-vector guard (denominator ≤ ε → 0.0) applies. Cost: e.g. 50k×384 ≈ 19M flops, <1ms Release — negligible offline; HNSW remains the documented scale-up contract (ADR-0006 §4). No cohesion, no threshold, no stop rule, and no internal node creation — same authority model: maintenance (Leiden) is the sole structure authority.

*Historical (retained for the record):* the pre-supersession rule read: at each internal frame P, descend into the internal child whose leaf-centroid `emb(C_i)+fid(C_i)` was most cosine-similar (`C_best = argmax_i cos(new_emb, emb(C_i)+fid(C_i))`, tie → lowest child_id), repeating until a leaf-parent was reached. The same Layer Invariant and no-internal-creation constraints applied; the original γ-fail birth and cohesion median, and the marginal-drift `delta_attach/delta_descend` rule before that, were already retired and remain historical (see below).

The formula uses leaf `own_embedding` directly; for leaves `emb+fid` is identical (`fid==0`). The global scan replaces absolute-space per-level descent while keeping the scale-adaptivity discipline (ADR-0006 §1) — no embedder-specific threshold.

Tie-break: lowest `NodeId` wins (deterministic, matches ADR-0017 §10 and ADR-0013).

### 3. Insert never creates internal nodes (REMAINS)
*Historical (retained for the record):* the original text read "When γ fails at branch-parent P, create internal node N: text = triggering assertion's text, own_embedding = new_emb, fidelity = zero_vec, loss = 0, and attach the new leaf as N's only child. This mirrors the empty-root birth behavior. No LLM call — the real summary is deferred to maintenance." This was removed with the γ-fail rule.

*Two documented exceptions (ADR-0024 §1).* Insert DOES create an internal node in exactly two cases, both reusing the existing wrapper citizen: (a) the born root of an empty-tree insert, and (b) the fresh frame that wraps a legacy leaf root (the old refusal is gone). The placement path itself still only attaches leaves under an existing leaf-parent.

### 4. Two actors create internal nodes

1. **Build** — Leiden clusters → internal nodes (ADR-0014).
2. **Maintenance** — Regroup re-clusters a child set into new internal nodes (Leiden); Flatten promotes grandchildren. Maintenance is the SOLE structure authority after build.

ADR-0017 §7's claim "insert never creates internal nodes (only build does)" is restored, with the correction that maintenance also creates internal nodes (Regroup's new internal siblings) and insert's own two ADR-0024 §1 cases (born root, leaf-root wrap).

### 5. Maintenance guard — ship together (S1b)

The Layer Invariant constrains maintenance's structural actions:
- **Flatten** (promote grandchild up to P): cannot currently violate the Layer Invariant — a leaf-parent has no grandchildren to promote (leaves have no children), and flatten at a branch-parent only ever promotes internal grandchildren. The guard below is therefore future-proofing, not a current-code fix.
- **Regroup** (new internal siblings under P): currently fails fast at a leaf-parent (a flagged/anomalous child must be internal — maintain_subtree.cpp). The transitional guard changes this from a fail-fast throw to a silent skip at leaf-parents, until the full maintenance update lands.

**Transitional guard:** maintenance skips Flatten and Regroup at leaf-parents until the full maintenance update (leaf-parent → branch-parent promotion) lands. The full maintenance enhancement is a separate future task.

### 6. Pre-maintenance duplicate-text window — root only

The insert-only root carries the first assertion's text until maintenance summarizes it (its birth `own_embedding` is the first leaf's embedding — honest zero fidelity at birth); if retrieval partially expands the root (not all children selected), the root's text can duplicate its first leaf's text in the cover output. This is a transient duplication, not corruption — the window closes when maintenance summarizes the root. (The γ-fail node's window is gone with the γ-fail node.)

### 7. Fidelity/loss recompute — whole-tree (corrected)

After attach, `insert_leaf` runs the WHOLE-TREE `setr::core::compute_fidelity_loss(tree, d_emb)` (`libs/maintain/src/insert_leaf.cpp:120,268`), as ADR-0009 §2 mandates — the path-local Subtree-scope DP (`compute_subtree_fidelity_loss`, ADR-0015) is not the shipped insert path. `InsertResult.affected_path` is still reported as `[accepting_parent, ..., root]`, but the recompute is not restricted to it.

### 8. affected_path semantics

`InsertResult.affected_path` = reversed descent path = `[accepting_parent, ..., root]`. The accepting parent is always a leaf-parent (insert never creates internal nodes except the two ADR-0024 §1 cases — the born root of an empty-tree insert and the leaf-root wrap — neither of which is a placement parent). The new leaf is returned as `InsertResult.leaf_id` (first field), NOT included in `affected_path` — consistent with current behavior.

## Considered Options

- **(a) Relative-space descent (with `−emb(P)`)** — rejected: descent is an absolute "where does this belong" decision, not a relative "which child is most informative" decision. The `−emb(P)` framing is correct for retrieval but wrong for placement.
- **(b) Absolute cosine threshold (e.g., 0.5)** — rejected: embedder-specific, scale-dependent. Violates the scale-adaptivity discipline (ADR-0006 §1).
- **(c) Relative-to-siblings threshold** — viable but more complex than γ. Rejected in favor of γ (itself later removed — see (f)).
- **(d) Synchronous summary on second-child transition (W2)** — rejected: breaks the "insert is no-LLM" invariant (ADR-0004 §3a).
- **(e) Weaken the invariant (R3)** — rejected: the strict invariant is the central structural claim; weakening it collapses the design.
- **(f) Cohesion-based γ stop rule (original §2)** — adopted 2026-08-18, removed 2026-08-21: real-data verification showed it fragmenting the tree into singleton branches (18–30 on a 30-insert replay). The γ-fail birth created one-leaf internal nodes that only maintenance could merge back — insert-time branch creation was the wrong authority for structure. Replaced by pure greedy descent; maintenance re-clustering is the safety net for genuinely new topics.

## Consequences

1. **ADR-0017 §7 restored (with the maintenance correction).** Insert never creates internal nodes, except the two ADR-0024 §1 cases (the born root of an empty-tree insert and the leaf-root wrap of a legacy leaf root); maintenance (Regroup) does. `DescentResult.split_needed` and `SplitCandidate` (already dead per ADR-0017) are confirmed removed. The descent function `descend_to_leaf_parent` (level-by-level greedy `C_best = argmax_i cos(new_emb, emb(C_i)+fid(C_i))`) is now retired and replaced by the global leaf scan `L_best = argmax_L cos(new_emb, emb(L))` as sibling placement; the cohesion/γ machinery and `marginal_attach_norm` remain historical.
2. **New whole-tree invariant.** The Layer Invariant must be preserved by all mutating code (insert, build, maintenance). A transitional maintenance guard (S1b) is required until the full maintenance update lands.
3. **Insert-only workflow stays flat until maintenance.** Without build, the root is a leaf-parent and stays one — insert always attaches leaves directly. The per-level descent was dead code for insert-only workflows until maintenance promoted the root; the global scan likewise attaches under the root in the flat case.
4. **Single-child branch-parents are irrelevant to insertion.** The original γ rule created a new internal sibling at a single-child branch-parent for almost any fact (cohesion = 1.0); the greedy descent descended through the single child; the global scan attaches as sibling of the most similar leaf regardless of branch shape. Siblings at single-child branch-parents remain purely a maintenance concern.
5. **Transient misplacement.** Insert is conflict-blind (ADR-0004 §3a). A genuinely new topic is placed under the leaf-parent of the globally closest leaf with incidental similarity; maintenance re-clustering is the safety net. Accepted as the cost of LLM-free deterministic insert — and the tree never fragments at insert time.
6. **Recompute is whole-tree (corrected).** `insert_leaf` calls the whole-tree `compute_fidelity_loss(tree, d_emb)` (ADR-0009 §2; `insert_leaf.cpp:120,268`); the historical path-local recompute along `[accepting_parent..root]` was not the shipped implementation. `affected_path` (`[accepting_parent..root]`, now found via `parent(L_best)` ancestor walk) is still reported for callers.

## References

- ADR-0017 §7 — "insert never creates internal nodes" (restored by the 2026-08-21 amendment, with the maintenance correction); §10 — tie-break convention (reused).
- ADR-0004 §3a — synchronous insert = embed + place + DP propagate, no LLM, conflict-blind (preserved; structural action reverted to leaf-attach-only).
- ADR-0003 — fidelity definition (`fid(P) ≈ centroid(leaves(P)) − emb(P)`); the identity `emb(P)+fid(P) ≈ centroid(leaves(P))` is the basis for the descent formula.
- ADR-0009 — node data model (own_embedding, fidelity, loss stored per node).
- ADR-0013 — Leiden "lowest id wins" tie convention.
- ADR-0006 §1 — scale-adaptivity discipline (no absolute-scale constants; motivates cosine over absolute thresholds).
