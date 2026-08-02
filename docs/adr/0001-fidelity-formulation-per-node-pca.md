# ADR-G: TreeSE RAG Fidelity Formulation — Per-Node PCA with Dynamic Composition

**Status:** Superseded (sections 1, 2, 3) by ADR-0003
**Date:** 2026-07-29
**Source:** Session `ses_05a7` — grilling-with-docs interview

## Context

TreeSE RAG's capability decision requires a **fidelity vector** per node — a compact representation of how much information the node's summary loses relative to its subtree content. The grilling session explored several formulations for building this vector, differing in what they compare against (leaves vs children), how they compress the comparison (per-node PCA vs global PCA), and how fidelity propagates up the tree.

This ADR records the chosen approach: **per-node PCA (G2-per-node) comparing the node summary against its direct children's summaries, with parent fidelity dynamically derived from children's fidelities via feature composition.**

---

## Decisions

### 1. Comparison target: direct children, not leaves

The node summary is compared against **each direct child's summary**, not against every leaf in the subtree. For each child, Δ_i = emb(child_i.summary) - emb(parent.summary). PCA is run over this Δ-set to produce the node's PCA basis and fidelity vector.

*Why not leaves:* Comparing against all leaves is computationally heavy (potentially thousands of Δ-vectors for a deep subtree) and the semantic distance from a high-level summary to a deep leaf is too large — the Δ-vectors become noisy and uninformative. Leaves are still accounted for indirectly through the dynamic composition mechanism (see Decision 3).

*Why not aggregated comparison (concatenate all leaves, compute a single Δ):* Collapsing all leaves into a single embedding and comparing to the summary produces a "headless" Δ — it captures average drift but loses all directional information about *what* was lost. If the summary is a good centroid of two diverging leaf clusters (Python lost one way, Rust lost another), the aggregated Δ is near zero and falsely suggests no information loss.

### 2. PCA basis: per-node (G2-per-node), not global (G2-global)

Each node computes its own PCA basis over its own children's Δ-set. The fidelity vector stored on each node is in that node's private PCA space. A node at depth 2 about "programming skills" has a different PCA basis than a sibling node about "project management."

*Why not global PCA (a single PCA basis shared across all nodes):* The use case includes roleplay, where the database is made up of facts about a character. Different subtrees represent fundamentally different facets of the character — personality, backstory, skills, relationships, appearance. The directions of information loss in one facet are semantically unrelated to the directions of information loss in another. Forcing them into a shared PCA space would:
- Collapse facets into artificial common dimensions that don't correspond to any real loss pattern
- Make a dot-product threshold of 0.7 meaningless for cross-facet comparison (it measures different things in different facets anyway)
- Lose the ability to detect facet-specific loss patterns

*Trade-off accepted:* Per-node PCA means cross-node threshold calibration is required. The scalar capability threshold τ cannot be a single global value — each node may need its own threshold, or the threshold must be expressed in standardized units (e.g., standard deviations within each node's fidelity distribution). This adds calibration overhead but is necessary for the roleplay use case.

### 3. Parent fidelity derivation: dynamic composition (feature composition)

Parent fidelity is not computed by scanning all leaf Δ-vectors. Instead, it is **dynamically derived from children's fidelities** via feature composition, similar to dynamic programming:

1. Each child stores its own fidelity vector (in its own PCA basis) and its PCA basis.
2. When computing parent fidelity, the system computes Δ_parent_child_i = emb(child_i.summary) - emb(parent.summary) — the direct comparison between parent and each child's summary.
3. The parent's fidelity vector is a composition of:
   - The direct parent-vs-child Δ-vectors (capturing loss at the parent's level)
   - The children's stored fidelity vectors (capturing cumulative loss below each child, in each child's own basis)
4. The composition function maps child PCA bases into the parent's PCA space, then aggregates the propagated child fidelities with the parent's direct Δ measurements.

This means **leaves are taken into account but not directly scanned**. Loss at any depth propagates upward through the chain of fidelity compositions.

*Consequence for summary generation:* To support this composition accurately, the parent summary must be written with an **offset** that accounts for each child summary's own biases. When the AI maintainer generates the parent summary from children's summaries, it should also record what each child's summary tends to distort or omit (derived from the child's fidelity vector), and the parent summary should counter those biases where possible. This "offset-aware summarization" is a new requirement for the tree maintenance pipeline.

---

## Rejected Alternatives

| Path | Reason Rejected |
|---|---|
| **Concatenate all leaves and compare aggregated** | Produces a headless Δ — all directional information about what was lost is lost in the averaging. |
| **Global PCA (G2-global)** | Roleplay use case: different facets of a character have fundamentally different semantic geometries. A shared PCA basis would collapse facets into artificial common dimensions. |
| **Node-vs-all-leaves (flat comparison)** | Computationally heavy (thousands of Δ-vectors per deep node). The semantic distance from a high-level summary to a deep leaf is too large, producing noisy Δ-vectors. |
| **Node-vs-all-leaves (recursive, with composition)** | More complex than node-vs-children composition; the per-node PCA basis would have to span all leaf types in the subtree, diluting the facet-specific signal. |
| **Per-child raw Δ storage (no PCA compression)** | Dimensionality varies per node. Query-time cost scales O(|children|). PCA compression to fixed k dimensions keeps query time constant. |

---

## Consequences

1. **Maintenance is efficient.** When leaves in one child's subtree change, only that child's fidelity and its ancestors' fidelities need recomputation (adRAP-style upward propagation). The change does not cascade to siblings or unrelated branches.

2. **Cross-node threshold calibration is required.** Because each node's PCA basis is unique, the capability threshold cannot be a single global τ. Options:
   - Normalize fidelity scores within each node (z-score over a sampling of queries).
   - Let the threshold be a node-specific parameter tuned at maintenance time.
   - Express capability as a percentile within the node's observed distribution rather than an absolute scalar.

3. **The offset-aware summary requirement is a new constraint on the tree maintenance pipeline.** The AI maintainer must not only summarize children's content but also account for each child's known biases/distortions (from its fidelity vector) when writing the parent summary. This is an additional prompt engineering constraint beyond standard RAPTOR summarization.

4. **Capability evaluation is recursive at query time.** For a node at depth d, its capability score depends on children's fidelity scores (computed at maintenance time) combined with the parent-vs-children Δ (also computed at maintenance time). The query-time work is: project prompt into the node's PCA basis, compute the composed fidelity dot product — O(k) per node, independent of tree depth, leaf count, or child count.

5. **The roleplay use case is well-served.** A character's personality facet (with PC dimensions like {honesty_deception, kindness_cruelty, courage_cowardice}) and backstory facet (with PC dimensions like {childhood_events, training_milestones, key_relationships}) remain semantically isolated. The prompt "Is this character trustworthy?" projects differently into each facet's PCA space and correctly triggers expansion only in the personality facet.
