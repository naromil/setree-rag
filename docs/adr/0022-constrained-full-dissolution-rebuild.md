# ADR-0022: Constrained Full-Dissolution Rebuild via Must-Link Constraints

**Status:** Accepted — **Superseded by ADR-0023 for the structural repair path** — the constrained full-dissolution rebuild (endpoint dissolution, forced-grouping reproduction and the `forced_groups`/`forced_self_weights` fields it added to the Leiden contract) is retired; the live mechanism is the per-Clustering-Level incremental HIT-oracle rebuild (ADR-0023). The `loss_baseline`/`fidelity_baseline` calibration and the component machinery it builds on are retired with it (see ADR-0021's status note).
**Date:** 2026-08-24
**Source:** Phase 8 — resolving the ADR-0021 endpoint-atomicity limitation (ADR-0021 Open items; future-work.md C.7)
**Superseded by:** ADR-0023 (Decisions 2/5 — the per-level dirty loop with parent preservation replaces the constrained full-dissolution rebuild; see its References)
**Amends:** ADR-0021 (Decision 9 — endpoints are no longer atomic vertices; the acceptance criterion is removed); ADR-0013 (Leiden contract — `forced_groups` / `forced_self_weights`); ADR-0019 (the build recipe's per-level loop gains an endpoint-aware path)

## Context

ADR-0021 Decision 9 treats each endpoint as an **atomic vertex** of the component rebuild: the endpoints are the vertices of the shared `cluster_hierarchy` loop, so a component whose endpoints are few but large subtrees produces a **shallow** rebuilt hierarchy — balanced by **endpoint count**, not **leaf count** (a full leaf rebuild would be balanced by leaf count). This was accepted as a v0 limitation (ADR-0021 Open items; future-work.md C.7), with two candidate directions recorded for future work: weight each endpoint's centroid by its leaf count, or dissolve endpoints recursively (treat the endpoints' leaf subtrees as the rebuild's vertex set).

The user's requirement sharpens the goal: **endpoints are pre-existing communities whose inner connections must be respected in the quality function but never broken.** The rebuild should mimic a full leaf rebuild of P — balanced by real leaf mass — while guaranteeing that no endpoint's internal structure is ever split or merged away. The two recorded directions are not equivalent: leaf-count weighting changes only the balance signal, while recursive dissolution reproduces the endpoint's internal hierarchy. This ADR chooses **constrained full dissolution**: dissolve endpoints to their leaves, run the normal build loop, and force each endpoint's subtree to reproduce exactly via Leiden must-link constraints.

## Decisions

### 1. Dissolve endpoints to leaves; run the normal build loop

**Chosen:** when a component's members include internal nodes (endpoint roots), `cluster_hierarchy` dissolves them to their leaves and runs the normal multi-level build loop over the dissolved leaf set. `levels[0]` becomes the dissolved leaves (not the input members). The all-leaf path is bit-identical to the old behavior.

**Rationale:** dissolving to leaves is what makes the rebuild balanced by real leaf mass — the level-1 graph runs over the full leaf set, exactly as a full leaf rebuild would. The all-leaf path staying bit-identical preserves the existing build/rebuild agreement for the common case.

### 2. Endpoint subtrees reproduce exactly via Leiden must-link forced groups

**Chosen:** each endpoint subtree is reproduced exactly: a new arena node inherits the original's summary and fidelity, and the original becomes dead (the arena is append-only). Reproduction is forced through Leiden's `forced_groups` (must-link) channel, so neither `leiden_communities` nor `natural_subcluster` can split or merge an endpoint's members. A reproduced node's children group by their reproduced ids (not the dead originals).

**Rationale:** the must-link constraint is what honors "inner connections are respected but never broken" — an endpoint's internal hierarchy is reproduced verbatim, not re-clustered as flat leaves. Forcing it through `forced_groups` guarantees both `leiden_communities` and `natural_subcluster` preserve the group.

### 3. Carried self-weight cohesion (leaf-mass-awareness)

**Chosen:** each reproduced node carries its subtree's internal cohesion forward as a self-loop weight (`carried_self_w`), seeded through Leiden's `forced_self_weights` channel. This makes a heavy, cohesive endpoint resist merging into a light cluster — the leaf-mass-awareness that replaces the old endpoint-count balance. The cohesion is applied at every level (independent of `forced_groups`), so an emerged endpoint root competes with free clusters while still carrying its mass.

**Rationale:** a reproduced endpoint's aggregate must stay sticky across levels, or a large cohesive endpoint could be absorbed into a light free cluster at a higher level. The self-weight is the quality-function signal that encodes leaf mass.

### 4. Reproduced nodes are excluded from `levels`

**Chosen:** reproduced endpoint nodes keep their inherited summaries and are excluded from `levels`, so the deferred summarization pass never re-summarizes them — **no LLM calls for reproduced nodes**. Only Leiden-created parents above the endpoint roots are recorded in `levels` and summarized.

**Rationale:** a reproduced node's summary and fidelity are already correct (inherited from the original); re-summarizing it would be wasted LLM cost with no content change.

### 5. Dynamic cap and the no_progress gate

**Chosen:** the loop runs for at least the maximum endpoint-subtree height: the level cap is `max_height + kMaxLevels` (dynamic). The degenerate `no_progress` guard is gated on `level >= max_height`, so it cannot fire prematurely while 1-member frozen forced groups make the community count equal the node count during reproduction.

**Rationale:** reproduction needs one level per endpoint-subtree height; a static cap could cut reproduction short, and an ungated `no_progress` guard would fire during the reproduction phase when frozen singletons legitimately keep the community count high.

### 6. Emerged endpoint roots participate in Leiden immediately

**Chosen:** once an endpoint's subtree is fully reproduced, its root participates in Leiden immediately, carrying its cohesion — it is not held out of the clustering.

**Rationale:** an emerged root is a real community and should cluster with its peers at the next level, not be artificially deferred.

### 7. Single-endpoint component → endpoint becomes root

**Chosen:** a component with a single internal endpoint is not dissolved: the endpoint becomes the root and replaces P as-is (user-accepted).

**Rationale:** with a single endpoint there is nothing to re-cluster; dissolving it and reproducing it would be a no-op that only churns arena ids.

### 8. Adaptive cut is future work

**Chosen:** recursive endpoint dissolution — dissolving an endpoint's own internal nodes further when they are themselves lossy — is **future work**, not part of this ADR.

**Rationale:** the constrained full-dissolution rebuild reproduces endpoint subtrees exactly; deciding when an endpoint's own internals are lossy enough to re-dissolve is a separate, more aggressive policy deferred to a later phase.

## Consequences

1. **Leaf-mass-aware balance above endpoint roots.** The rebuilt hierarchy deepens in proportion to real leaf mass, not endpoint count — the v0 limitation is resolved.
2. **No LLM calls for reproduced nodes.** Reproduced endpoint nodes keep their inherited summaries; only Leiden-created parents above the roots are summarized.
3. **Computation = kNN over the full leaf set at level 1.** The first level's graph runs over the dissolved leaves — the same cost as a full leaf rebuild.
4. **The ADR-0021 acceptance criterion is removed.** With endpoints frozen, a rebuild cannot equal a full leaf rebuild exactly; the criterion is retired (see the ADR-0021 amendment).
5. **Adaptive cut remains future work.** Recursive endpoint dissolution is not implemented.

## Open items

- **Adaptive cut (recursive endpoint dissolution).** Dissolving an endpoint's own internal nodes when they are themselves lossy is future work.
- **γ recalibration.** The self-weight-shifted resolution scale may need a recalibration round on a real knowledge base.

## Cross-references

- **ADR-0021** — Decision 9 (endpoints as atomic vertices) is amended by this ADR; the acceptance criterion is removed; the endpoint-atomicity open item is resolved.
- **ADR-0013** — the Leiden contract gains `forced_groups` / `forced_self_weights`.
- **ADR-0019** — the build recipe's per-level loop gains the endpoint-aware path.
- **future-work.md C.7** — resolved by this ADR; the future work is now adaptive cut.
