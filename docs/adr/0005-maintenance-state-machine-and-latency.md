# ADR-0005: Maintenance State-Machine, Offset-Aware Summarizer Template, and Query-Time Latency Budget

**Status:** Accepted
**Date:** 2026-07-31
**Source:** Continuation of Session `ses_05a7` — grilling-with-docs interview
**Amends:** ADR-0004 §3c (re-cluster authority tightened to RC4 state-machine)
**Resolves:** ADR-0004 Open Question "Propagation depth cap" (PD1 — propagate to root)

## Context

ADR-0004 captured the maintenance-trigger model (M4) but left three sub-decisions loose: (a) propagation depth on synchronous insertion (its Open Question "Propagation depth cap"); (b) the AI-maintainer's re-cluster authority (ADRs-0004 §3c left the maintainer's "judgement" unconstrained — text that was loose and in need of tightening); and (c) the offset-aware summarization prompt template (referenced throughout ADRs 0001, 0003, 0004 but never specified concretely). This ADR locks those three and the query-time latency budget / embedder topology.

The grilling session's intent was unambiguous: maintenance-time decisions must be metric-gated, not oracle-judgement-based. The maintainer cannot be a "judge raggedness" oracle — every maintainer action must be a response to a concrete metric breach. This formalism aligns the maintainer's role with the demand-driven maintenance philosophy (ADR-0004 §3b) and produces a testable, auditable state-machine.

## Decisions

### 1. Propagation depth — Propagate to root always (PD1)

On synchronous leaf insertion, the partial fidelity/loss update (ADR-0004 §3a) propagates up the affected ancestor chain **to the root unconditionally** in v0. There is no depth cap.

Rationale: the adRAP/EraRAG `≤5 layers` propagation cap from the literature was designed for *re-summarization* (LLM-bound, expensive). Under ADR-0004's separation of cheap arithmetic (§3a, the propagation step) from expensive LLM (§3b, the re-summary step), the cap's justification does not survive the cheap-arithmetic step. At depth 5 with `d_emb=768`, propagation is ~4K float ops per insert — negligible. The root is the most signal-bearing node in the tree cut; making it stale just to save arithmetic is a bad trade.

A future depth-cap ADR could re-emerge only if depth empirically exceeds ~5 AND propagation becomes a measurable hot spot. Neither is expected in v0.

### 2. (Include §1 above as the PD1 lockdown.)

### 3. Offset-aware Summarizer Template — Subtree-Wide Anchor Search with Fidelity-Corrected Scoring (Fb″)

The offset-aware summarization requirement (ADR-0001 §3 consequence; ADR-0003 reference) is made concrete as follows. The summarizer model is invoked to generate a new parent summary `summary(P)` over children `{C_1 ... C_n}`. The prompt receives, for each child `C_k` whose `||fidelity(C_k)|| ≥ ε`:

1. **Anchor search.** Walk `C_k`'s CHILDREN — leaves and internal children alike, no eligibility filter — and rank them by `cos( emb(X), fidelity(C_k) )`: the RAW summary embedding of `X`, the exact artifact whose text is injected as the anchor. Scoring by the injected summary removes the score/inject mismatch of the old corrected-position design (which ranked by `emb(X)+fidelity(X)` but injected `X.text`). Take the top `k_anchor` (=3 placeholder) as anchors for `C_k`.

   **Leaves participate in the same scoring** with no special handling — they compete with internal children alike by their raw summary embedding, so they serve as the guaranteed-honest fallback when no internal node aligns.

2. **No own-fidelity gate (removed).** The α-gate is removed: scoring by the injected summary (item 1) makes it redundant — a lossy node's drift is now ranked directly by the summary that reaches the LLM, so the score/inject mismatch the gate guarded no longer exists.

3. **Soft bias-counter dedupe instruction (T2).** The prompt includes a brief instruction to the summarizer: "Counter the known biases of each child by ensuring the new parent summary re-covers the directions each child's fidelity vector points away from. Where anchors from multiple siblings overlap, prefer deduplication by presenting the overlapping content once at a higher abstraction level rather than re-stating it per sibling." This is a *soft* instruction in v0 (not a strict must-re-cover directive); the (T1) strict variant is deferred to a future round only if (T2) shows underperformance empirically.

4. **Always-run with uniform template regardless of zero fidelities.** The offset-aware template is invoked uniformly — even if every child's `||fidelity(C_k)|| < ε` (every child contributes no anchors), the summarizer still runs the offset-aware pass with an empty anchor set. This keeps maintenance code uniform and avoids a special-case code path.

**New calibration parameters** pooled with `τ`/`β`/`T_period`/`k_min` from prior ADRs:
- `ε` — fidelity-floor below which a child contributes no anchors.
- `k_anchor` — anchor count per child (=3 placeholder).

Anchor search time complexity: `O(|children of C_k| · d_emb)` — a single fanout pass over C_k's children, no subtree walk.

### 4. AI-Maintainer Re-Cluster Authority — Metric-Gated State-Machine (RC4)

Supersedes the loose text in ADR-0004 §3c (which referred to "maintainer's discretion" and "Judges whether the subtree's cluster boundaries have grown ragged"). The maintainer no longer judges raggedness — concrete metric triggers do.

Maintainer actions are responses to **two metric gates**, both evaluated over the re-summarized subtree:

1. **Sibling-anomaly gate (RC3).** At any time during a maintenance pass on a parent `P`'s subtree, if some child `C_k` has `per_level_loss(C_k) > 3 × median({ per_level_loss(C_j) : j ≠ k, C_j sibling of C_k })` — i.e. that child's subtree-deviation is anomalously large relative to its siblings — trigger a re-cluster of `C_k`'s subtree. This gate catches the case where one subtree has accumulated ragged leaves that stretch it semantically beyond what its siblings see.

2. **Post-summary floor gate (RC2).** If, after `N = 2` consecutive re-summarization attempts on the same parent, `||fidelity(P)||` cannot be driven below the **re-summary floor** — locked by ADR-0006 §3c as `re_summary_floor(P) = 1.5 × median({ ||fidelity(C_i)|| : i = children of P })` (local-sibling-median, fixed 1.5× multiplier, computed per parent in the maintenance pass) — trigger a re-cluster of the parent's full child set. Re-summarization alone is expected to drive `||fidelity||` down on the first or second try; persistent elevation above the floor indicates ragged cluster boundaries (a structural problem) rather than a bad summary (a content problem).

**Re-cluster algorithm:** **Leiden always** (consistent with ADR-0004 §2a's deterministic build recipe). LLM-facilitated clustering is permitted only when `|child set| < k_min` (placeholder `k_min = 5`; below this size Leiden's modularity is unstable and the set is small enough for the LLM to enumerate the partition directly).

The maintainer prompt becomes a **tool-call template** with two operations, invoked as metric gates fire:
- `re_summarize_subtree(P)`: invoke the offset-aware summarizer (§3 of this ADR).
- `re_cluster_subtree(child_set)`: re-partition the child set into new communities (Leiden, or LLM-facilitated when `|child set| < k_min`). After re-clustering, the new parent summaries and fidelities propagate up via ADR-0004 §3a's synchronous recurrence.

### 5. Query-Time Latency Budget — (L4) Embedder Topology + Profile

The query-time path is:
1. Embed prompt once: ~5–15ms (sentence embedder, depending on CPU vs GPU).
2. L2-normalize: <1ms.
3. Traverse from root; per-node capability eval `dot(q_unit, fidelity(P)) + β · per_level_loss(P) < τ`. One dot product (at `d_emb = 768`, ~1500 FLOPs) is <0.1ms per node. Recurse all children if not capable.
4. Concatenate tree cut: <1ms.
5. Hand context+prompt to target LLM (out of scope of this ADR — downstream of retrieval).

**Budget math:** ~5–15ms embedder call dominates. The capability evaluation is sub-millisecond per visited node; at ~10K visited nodes (far above realistic) total capability eval is ~1s only in the catastrophic-tail case. At realistic visited counts (single-digit thousands), capability eval is well under 100ms.

**Embedder deployment topology = (L4) configurable; v0 default = (L1) in-process.**
- `(L1)` In-process embedder (default v0). ~3-5ms on GPU; 10-15ms on CPU. No socket overhead.
- `(L2)` Local service over HTTP/gRPC. ~1ms socket RTT.
- `(L3)` Cloud embedding API. 50-100ms RTT; legal under ADR-0002 §6 (only target LLM is forbidden online; embedding APIs are not the target LLM).
- The `Embedder` interface (referenced in CONTEXT.md / ADR-0002 §4) exposes `embed(text) -> Vec<f32>`. A default in-process implementation of (L1) is provided in v0; swap to (L2) or (L3) is via configuration, not code change. Consistent with the established swappable-interface pattern.

**Latency profile:**
- **P50 query latency target: ≤ 100ms** (50× safety margin below the hard cap).
- **P99 query latency target: ≤ 1000ms** (matches the budget; gives headroom for tail RTT if a cloud embedder (L3) is configured).
- **Hard cap: 1000ms** (matches ADR-0002 §6's Query-Time Budget and the user's original first-message specification). The hard cap is the point at which the design breaks — at which point the (Ca) capability predictor would have to be abandoned in favour of RAPTOR-style pure-retrieval fallback.

## What stays locked from earlier ADRs

- **ADR-0001 §3 consequence** — offset-aware summarization. This ADR specifies the concrete template form (§3, (Fb″)).
- **ADR-0003 §3-§4** — additive DP for fidelity/loss. The (Fb″) subtree anchor search relies on `emb(X) + fidelity(X)` being the approximate centroid of `X`'s leaves (by ADR-0003 §3, recursively).
- **ADR-0004 §2a** — HNSW-Leiden build phase. RC4's "Leiden always" for re-cluster is consistent with this.
- **ADR-0004 §3a** — synchronous partial fidelity/loss update. PD1 in this ADR locks its propagation depth as "to the root, always."
- **ADR-0004 §3b** — dual re-summary trigger (periodic OR threshold). RC4's state-machine runs *inside* a re-summary pass; (RC3) sibling anomaly fires during the walk and (RC2) floor fires after `N=2` re-summary attempts.
- **ADR-0002 §6** — online invariant: target LLM never invoked at query time. The latency budget here is for the embedder and capability eval only.

## What is explicitly abandoned

- **(RC5) "trust maintainer intuition":** ADR-0004's original loose text ("Judges whether the subtree's cluster boundaries have grown ragged") is superseded. Maintainer actions are now metric-gated (RC3 anomaly + RC2 floor). The LLM is not an oracle for raggedness; concrete metrics are.
- **(Fa) PCA over per-child fidelities, pass top-k directions:** noisy and abstract to the summarizer LLM — PCA directions are not interpretable semantic content. Rejected in favour of (Fb″)'s anchor-phrase approach.
- **(Fb) anchored-vocab nearest-neighbour phrases:** would require an external vocab anchor set; the (Fb″) subtree-walk approach removes the dependency by using the tree's own descendants.
- **(T1) strict must-re-cover instruction:** rejected for v0 as brittle on sibling overlap (two siblings whose drift is along the same direction cannot both "must-re-cover" the same content without producing contradictory summaries).
- **(T3) (T2)-then-(T1)-fallback:** deferred to a future round only if (T2) underperforms empirically.
- **(PD2/PD3/PD4) propagation depth caps:** the adRAP ≤5-layer cap was for LLM-bound re-summarization, not cheap arithmetic. (PD3) heuristic-based stopping, (PD4) arity-dependent cap — neither has a principled justification under this design's separation of cheap arithmetic from expensive LLM.

## Open Questions (all resolved by ADR-0006)

The following bullets were pooled for calibration in earlier drafts. ADR-0006 resolves all of them. The three empirical placeholders (`α₁`, `β`, `τ`) are deferred to a calibration note (not a future ADR) once the system runs on a real KB.

- **`τ` (capability threshold)** — RESOLVED by ADR-0006 §1 — (G2) global per-deployment scalar; placeholder, defer to empirical tuning.
- **`β` (loss-vs-direction scalar weight)** — RESOLVED by ADR-0006 §1 — (B-β) unit-free β via loss normalisation (`β · per_level_loss(P) / loss_baseline`); placeholder, defer to empirical tuning.
- **`T_period` (maintenance pass cadence)** — RESOLVED by ADR-0006 §5 — (TP4, amended by ADR-0006 slice B7) single host-driven 5min maintenance LLM pass; baselines refresh from the clean state — at the end of full builds and after component rebuilds (ADR-0006 clean-state amendment).
- **`k_min` (small-set LLM-clustering threshold)** — RESOLVED by ADR-0006 §3d — locked at 5.
- **`ε` (offset-aware fidelity floor)** — RESOLVED by ADR-0006 §2a — (Eps2-restated) `ε = α₁ · fidelity_baseline`; α₁ placeholder.
- **`k_anchor` (anchor count per child)** — RESOLVED by ADR-0006 §2c — locked at 3.
- **`α` (own-fidelity gate for internal-node anchors)** — RESOLVED by ADR-0006 §2b — locked at 0.5.
- **Anomaly-threshold multiplier (RC3)** — RESOLVED by ADR-0006 §3a — locked at 3× (local sibling median).
- **Re-summary floor (RC2)** — RESOLVED by ADR-0006 §3c — (R-α) `1.5 × median({ ||fidelity(C_i)|| : children of P })` (fixed multiplier, computed per parent).
- **HNSW/Leiden hyperparameters** — RESOLVED by ADR-0006 §4 — (HC2) library defaults exposed via per-deployment `resolution=1.0`; HNSW knobs lib-internal.

## Consequences

1. **Maintenance is fully metric-gated.** Every maintainer action (re-summarize or re-cluster) is a response to a concrete metric breach. No LLM-judgement in the trigger; the LLM only generates content once a metric has invoked it.

2. **The maintainer prompt is a tool-call template, not an oracle** with `re_summarize_subtree(P)` and `re_cluster_subtree(child_set)` as the two operations. This makes maintenance code uniform, auditable, and testable.

3. **Offset-aware summarization is concretely specified.** ADR-0001 §3 consequence and ADR-0003 reference are now backed by a real prompt template (§3 (Fb″)). The subtree-walk anchor search uses the tree's own structure (descendants + their fidelity-corrected positions), and the α-gate (since removed) limited anchor-induced drift propagation.

4. **Propagation is uncapped, intentionally.** (PD1) propagates to the root on every synchronous insertion. This is the right trade-off under ADR-0004's separation of cheap arithmetic from expensive LLM.

5. **Latency budget is dominated by the embedder call, not capability eval.** The 1000ms budget is structurally safe under (Ca); P50 ≤ 100ms gives a 50× safety margin. (L4) configurable embedder with (L1) in-process default aligns with the swappable-`Embedder`-interface pattern already established in ADR-0002 §4.

6. **The hard cap is the design-break point.** The 1000ms hard cap is not a soft target; it is the point at which the (Ca) capability predictor would have to be abandoned in favour of RAPTOR-style pure-retrieval fallback. The 100ms P50 was chosen to give 10× headroom against this cap under realistic load.

## References

- ADR-0001: offset-aware summarization consequence (§3).
- ADR-0003 §3-§4: additive DP formulas relied on by §2 (propagation) and §3 (fidelity-corrected position).
- ADR-0004 §2a: HNSW-Leiden build recipe — RC4's re-cluster algorithm aligns with it.
- ADR-0004 §3a-§3b: synchronous partial update and dual re-summary trigger — §2 of this ADR locks propagation depth; §4 of this ADR's RC4 state-machine runs inside the §3b pass.
- ADR-0002 §4, §6: embedder interface; online invariant.
- adRAP / EraRAG: literature context for the ≤5-layer propagation cap (rejected here for v0).
- RUMS (Fisher et al., arXiv 2604.14473, 2026): capability-decision prior art; the latency budget set in §5 is what makes the (Ca) geometric predictor viable at query time.

## Amendment (slice 4d): RC4 re-cluster refinement — depth-2 slice, four triggers, flag percolation

**Date:** 2026-08-05

The RC4 state machine was refined during implementation review (slice 4d). Only `re_cluster_subtree()` and `insert_leaf()` change tree shape at incremental time; since `insert_leaf` is a simple greedy placement, re-clustering must (a) cover insert_leaf's placement mistakes, (b) express all tree shapes that insert_leaf combined with re-clustering can produce, (c) keep the tree relatively balanced (similar leaf depths — balance is a TREND, not a hard invariant), and (d) be cheap (never processes all of P's leaves).

1. **Scope is P's local depth-2 slice.** `re_cluster_subtree` operates over P, its children, and its grandchildren (≤ 1 + 7 + 49 nodes), not over P's full leaf set.
2. **New per-node field `subtree_depth`.** `uint32`, the max root-to-leaf path length below the node (leaf = 0; internal = 1 + max over children); maintained by a whole-tree post-order pass after every shape change (`core::compute_subtree_depths`), alongside the fidelity/loss DP. Persisted in the store's `nodes` table.
3. **Four entry triggers** (evaluated in order, one structural action max per call, no recursion):
   - **Depth anomaly:** some child C_k has `subtree_depth(C_k) > median(sibling depths) + Δ` (Δ = 1). Action: **flatten** — promote exactly ONE node (C_k's deepest grandchild) up to P; skipped if C_k has < 2 children (the arena has no node deletion, so flatten would strand C_k).
   - **Arity anomaly (T4):** `|children(P)| > 7`. Action: defer to `re_cluster_subtree` (Leiden, slice 4f) — no incremental change. A capability failure multiplies context by arity (ADR-0004 §2b), so fanout is capped at 7 and the breach is a maintenance trigger.
   - **RC3 sibling anomaly / flag:** a child C_k with `flagged_children.contains(C_k)` or `per_level_loss(C_k) > 3 × median(sibling per-level losses)`. Action: **regroup** C_k's CHILDREN (never nodes inserted between P and C_k — per_level_loss(C_k) measures C_k's whole subtree, depth-normalized, so C_k's own mess is not fixable from above).
   - **RC2 re-summary floor:** only when no structural trigger fired. After N = 2 failed re-summarization attempts (`re_summary_floor(P) = 1.5 × median(‖fidelity(C_i)‖)`), the set of leaves is a bad fit for P; set `restructure_needed` and percolate up the sweep.
4. **Regroup materialization.** The LLM clusters the child set (grammar `Group <n>: <id>; <id>; ...`, exactly-once membership, ≤ 7 per group; |S| ≥ k_min = 5 defers to Leiden). All-singleton or one-group-holds-all outcomes are no-ops. The FIRST non-singleton group re-purposes C_k itself (C_k.child_ids = first group ∪ singletons, singleton relative order preserved); every OTHER non-singleton group becomes a NEW internal sibling under P with mean-of-members birth embedding. Then bottom-up re-summarization (new nodes → C_k → P) and depth refresh.
5. **`restructure_needed` percolation.** A node cannot fix its own leaf-set fit — its parent can. RC2 failure sets `restructure_needed = true`; `maintenance_sweep` (bottom-up, post-order) carries a sweep-local flagged set and processes a node iff `needs_maintenance(node)` (per-level loss > λ_l·loss_baseline OR ‖fidelity‖ > λ_f·fidelity_baseline) OR any of its children was flagged.
6. **Deep persistent mess** is a full-rebuild candidate (slice 4f HNSW-Leiden machinery), out of re_cluster scope.

## Amendment (slice 4f landed): |S| ≥ k_min regroup no longer defers

Date: 2026-08-09

The step-3 regroup's |S| ≥ k_min = 5 branch (item 4 of the slice-4d amendment above) no longer defers to the slice-4f Leiden machinery for a later pass — it is now served directly by the deterministic regroup landed in `maintain_subtree`: the same `cluster_children_into_groups` pipeline as the step-2 arity repair (Leiden over the complete kNN graph at `resolution` → count-capping merge → oversized-group split → terminal sequential repack) re-partitions S, materialized uniformly under C_k — singletons stay direct children, every ≥2-member group becomes a new group node with a mean birth embedding; no re-purpose shape and no P-insertion on this path, so P's capacity is never at risk. The LLM-facilitated clustering path (ADR-0006 §3d) remains for |S| < k_min, unchanged, with its deferral cases (LLM-cluster failure after retry, the LLM-path P-capacity gate, and the infeasible m > arity_cap² packing).

## Amendment (ADR-0017): RC4 arity-anomaly trigger (T4) removed

Date: 2026-08-17

ADR-0017 removes the hard arity cap. In the slice-4d amendment above, the **Arity anomaly (T4)** trigger (`|children(P)| > 7` → defer to `re_cluster_subtree`) is deleted from the trigger list — `maintain_subtree` no longer regroups on arity (ADR-0017 §7). The remaining three triggers (depth anomaly, RC3 sibling anomaly, RC2 re-summary floor) are unchanged. In the slice-4f amendment, the step-2 arity-repair machinery (count-capping merge, `arity_cap²` packing deferral) is superseded: the deterministic Leiden regroup remains for the RC3/RC2 paths without arity capping.

## Amendment (anchor search — children only, no α-gate)

Date: 2026-08-24

The (Fb″) anchor search is narrowed and simplified. §3 item 1 now walks **C_k's children only** (not all proper descendants) and scores them by `cos(emb(X), fidelity(C_k))` — the RAW summary embedding of X, the exact artifact whose text is injected as the anchor. This removes the score/inject mismatch of the old corrected-position design (which ranked by `emb(X)+fidelity(X)` but injected `X.text`). The **α-gate (item 2) is removed** as redundant under score-by-injected-summary, and the `α` calibration parameter is dropped. Cost drops from `O(|proper descendants|·d_emb)` to `O(|children|·d_emb)`. Validation gap (accepted): restricting to children means malformed deep nodes are only caught by `compute_fidelity_loss` at commit (post-mutation) — the current net was already partial (ε-gated children only), so this widens the existing gap rather than creating one.
