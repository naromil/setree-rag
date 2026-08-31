# ADR-0003: SETree Fidelity Restate — Ambient Embedding Vector with Additive DP

**Status:** Accepted — **Note: Superseded by ADR-0023 for baseline calibration** — `loss_baseline`/`fidelity_baseline`/`refresh_baselines` retired; capability `β·per_level_loss` raw (see ADR-0023).
**Amended:** §2–§4 — spherical fidelity recurrence: directional drift m̂−ŝ, explicit angular dispersion in loss (zero fidelity reachable iff summary direction == consensus direction).
**Date:** 2026-07-30
**Source:** Continuation of Session `ses_05a7` — grilling-with-docs interview
**Supersedes:** ADR-0001 (Fidelity Formulation — Per-Node PCA) sections 1, 2, 3; ADR-0002 (Capability Decision — Semantic Embedding) sections 4, 5.

## Context

The grilling session locked in a fidelity formulation that supersedes parts of ADR-0001 and ADR-0002. The earlier formulation used per-node PCA over child-vs-parent Δ-vectors with an undefined "composition function." That definition left the parent-vs-child-PCA mapping unspecified, and the roleplay-facets argument that motivated per-node PCA turned out to be addressable directly in ambient embedding space.

This ADR records the restate. The fidelity representation is simplified from a per-node PCA-reduced vector in a private basis to **a single ambient embedding-space vector per node, with additive dynamic-programming composition**. A companion scalar (loss) is added to address a residual failure mode that the vector alone cannot catch.

The capability predictor (ADR-0002 §4) changes from a dot-product against a PCA-projected prompt to a two-signal additive combination: directional alignment with the fidelity vector, plus a β-weighted loss scalar.

## Decisions

### 1. Fidelity is a single ambient embedding vector (no PCA, no per-dim slicing)

`fidelity(P) ∈ ℝ^{d_emb}` — one vector per node, in the embedder's ambient space (e.g. 768 dims for bge-large-en). The dimensionality `d_emb` is fixed across all nodes. Individual dimensions have no semantic meaning; the whole vector is used at query time via dot product with the prompt embedding.

Supersedes ADR-0001 §2 (per-node PCA basis) and ADR-0002 §5 (PCA over leaf Δ-vectors). There is no PCA in v0. The roleplay-facets concern (ADR-0001 §2) is addressed because each facet's drift naturally points in a different ambient direction; no per-facet basis is needed.

### 2. Fidelity = directional drift from the children's unit consensus (definition)

`fidelity(P) = m̂(P) − emb(P)` — the displacement from the node's summary embedding to the unit consensus `m̂(P)` of its children. Zero fidelity iff the summary direction equals the consensus direction (the summary embedding is unit and collinear with the children's consensus).

Supersedes ADR-0001 §1 (which defined fidelity by comparing against direct children). The leaf-centroid-magnitude identity of the original restate is historical: magnitude is discarded at each level (Decision 3), and dispersion is carried by the loss scalar (Decision 4), not by the fidelity vector. Direct-child comparison is now a *computational mechanism* for the DP (Decision 3), not the definition.

### 3. Parent fidelity is computed via the unit-consensus DP in ambient space

The leaf scan is avoided via dynamic programming. Each child's stored quantity `emb(C_i) + fidelity(C_i)` is that child's **unit consensus** `m̂(C_i)` (leaves: `m̂ = emb`, since fidelity is zero). The parent's consensus direction is the normalized mean of its children's unit consensuses, and the parent's fidelity is its displacement from that direction:

```
m(P)   = mean_i ( emb(C_i) + fidelity(C_i) )          // = mean_i m̂(C_i)
m̂(P)   = 0 vector if ||m(P)|| < 1e-6, else m(P)/||m(P)||
fidelity(P) = m̂(P) − emb(P)
```

`emb + fid` is a **unit consensus vector**, no longer a leaf centroid: magnitude is discarded at each level, so the old leaf-centroid-magnitude identity is historical. Normalization also breaks mean-linearity — the old relation "fidelity(P) equals the mean of the per-child directional terms `dot(q_unit, emb(C_i)+fid(C_i)−emb(P))`" no longer holds (see ADR-0006 §1 note). This supersedes ADR-0001 §3's undefined "composition function that maps child PCA bases into parent's PCA space" — since there are no PCA bases, composition is plain vector arithmetic in ambient space; no basis rotation is required.

### 4. A loss scalar is carried alongside fidelity (Lγ)

`fidelity` alone is a drift vector and can be near-zero in pathological symmetric cases (e.g. leaves like "loves X", "hates X", "loves Y", "hates Y" — their consensuses cancel even though total information loss is large). To address this, every node also stores:

```
loss(P) = ||fidelity(P)|| + max(0, 1 − ||m(P)||) + mean_i loss(C_i)
```

The `1 − ‖m(P)‖` term is the **per-level angular dispersion** of the children's consensuses — the additive per-node form of the Lβ variance that was rejected in its non-additive leaf-set form below. Its coefficient is fixed at 1 (β scales the loss at its single consumer, capability_score; no new config). The scalar is monotone in subtree deviation and additive in the same way fidelity is — it composes cleanly through the DP without any second pass. `loss` is a scalar in ℝ.

**Use-time normalization (ADR-0006 §1, Option B):** the additive sum-over-levels form above stays the stored definition, but because it is a sum over levels it is monotone in subtree depth; consumers therefore normalize at use time — `per_level_loss(P) = loss(P) / (subtree_depth(P) + 1)` — so capability and maintenance comparisons are depth-fair. The stored `loss` is never consumed raw in comparisons.

Alternatives rejected:
- (Lα) Sum of leaf distances: requires leaf-scan at every node; expensive on deep trees and rebuild. Not DP-friendly.
- (Lβ) Variance / spread around centroid: non-additive under DP (Var(X ∪ Y) ≠ Var(X) + Var(Y)); requires tracking pair-counts for exact propagation. *(Realized per-node as `max(0, 1 − ‖m(P)‖)` in the amended §4 — additive because it is a per-node term, not a leaf-set statistic.)*
- (Lδ) Max-leaf-distance: loses midcase signal; only catches the worst leaf.

### 5. Capability score is a two-signal additive combination (Ca)

At query time, for prompt `q` and node `P`:

```
capability(P, q) = dot( q_unit, fidelity(P) ) + β · per_level_loss(P)
capable iff capability(P, q) < τ
```

Where `q_unit` is the L2-normalized prompt embedding, `β` is a tunable scalar weighting the loss safeguard, and `τ` is the capability threshold. Capable ⇒ select this node and halt descent. Not capable ⇒ recurse into all children (tree-cut traversal per ADR-0002 §2).
Fidelity and loss are **prompt-agnostic by decision (Q5)**: computed once at maintenance time and stored per node, they are reused for every query — the prompt enters the score only through the live `q_unit` dot product. No per-prompt recomputation, no prompt-conditioned drift: the only shape that fits the 1000ms budget (ADR-0002 §6 — no target-LLM calls online).

`β` acts as a safety knob: small β trusts directional signal strongly (risk of dilution false-negatives); large β falls back toward "expand whenever there is substantial loss regardless of prompt direction" (risk of over-expansion). Default calibration: TBD (see Open Questions).

Alternatives rejected:
- (Cb) Multiplicative gate `dot · (1 − exp(−loss))`: theoretically cleaner semantics ("direction only matters if there is loss to back it up") but has more silent failure modes.
- (Cc) Saturating min-max combine: overcomplicated for two signals.
- (Cd) Drop the scalar (pure `dot(q, fidelity(P)) < τ`): loses the symmetric-case safety net that motivated (E) in the first place.

## What stays locked from ADR-0001 and ADR-0002

- **ADR-0002 §1** — Node content = RAPTOR hierarchical summaries. Leaves hold atomic facts; internal nodes hold LLM-generated summaries of children.
- **ADR-0002 §2** — Retrieval = tree cut with every-leaf-represented invariant (every root-to-leaf path has exactly one selected node; not capable ⇒ recurse into all children; leaf nodes always selected).
- **ADR-0002 §3** — Capability definition = response-difference, RUMS-style conditional MI I(response; leaves | summary, prompt) below τ. (ADR-0003 specifies the *predictor* that approximates this definition — the definition itself is unchanged.)
- **ADR-0002 §6** — Online invariant: target LLM is never invoked at query time; only embedder calls.
- **ADR-0001 offset-aware summarization consequence (§3 consequence)** — The AI maintainer, when generating a parent summary from children's summaries, should counter each child's known biases (derivable from the child's fidelity vector). Higher-fidelity (smaller-drift) children need less offset; high-drift children need their lost-direction content explicitly re-injected into the parent summary. This remains a maintenance-pipeline requirement; in the ambient-vector formulation it is even more straightforward because the fidelity vector directly indicates which ambient directions the child's summary has walked away from.

## What is explicitly abandoned (carries forward from earlier sessions)

- **Distillation** (RUMS-style offline classifier). Abandoned for v0 and forever-not-the-aim; possible v1 upgrade slot only.
- **Per-node PCA over Δ-vectors** — no longer needed; ambient vectors compose without basis rotation.
- **Per-direction magnitude with per-direction relevance slicing** (D3a, an earlier intermediate choice) — superseded by the single ambient vector with the (Ca) two-signal combine.

## Removed alternatives (now unresolvable in this design)

- **Concatenate-all-leaves Δ (headless centroid)** was originally rejected (ADR-0001 §1) for losing directional information. The restate was a centroid-drift formulation *(framing superseded by the §2–§4 amendment: fidelity is now directional drift from the unit consensus; magnitude is discarded)*; the directional-info loss is mitigated by (a) the drift vector preserving non-anti-parallel leaf structure (real embedding spaces don't fully cancel opposite-facet leaves), and (b) the `loss(P)` scalar catching the fully-symmetric pathological case. The "headless Δ" rejection no longer applies.

## Open Questions (not resolved by this ADR)

- RESOLVED by ADR-0006 §1 — (G2) global τ + (B-β) loss-normalised β; `loss_baseline` refreshed from the clean state — at the end of full builds and after component rebuilds (ADR-0006).
- RESOLVED by ADR-0004 §2 — (TC7) HNSW-Leiden build + AI-maintainer re-cluster.
- RESOLVED by ADR-0004 §1 — (LG3) single-sentence atomic assertions.
- RESOLVED by ADR-0005 §1-§2 — (PD1) propagate to root unconditionally in v0.
- RESOLVED by ADR-0005 §5 — (L4) in-process embedder default, P50 ≤ 100ms / P99 ≤ 1000ms / hard cap 1000ms.
- RESOLVED by ADR-0005 §3 — (Fb″) subtree anchor search with fidelity-corrected scoring; calibrated by ADR-0006 §2.

## Consequences

1. **No training pipeline, no PCA, no classifier.** v0 capability predictor is a deterministic two-signal geometric computation: one cosine dot product + one scalar combination + one threshold comparison per visited node. Sub-millisecond per node.

2. **The DP is closed-form.** Fidelity and loss propagate via simple vector arithmetic — no basis rotation, no learned composition function. Per-node computation is O(d_emb + arities) per parent.

3. **Centroid-drift has a residual dilution risk** for non-pathological but non-orthogonal multisubtree nodes (Python leaf ditesse + JS leaf ditesse mix into one vector pointing somewhere between them). This is the price of the single-vector restate and is bound up in the choice of τ and β.

4. **The roleplay-facets use case** is served because each facet's drift vector naturally points in a different ambient direction; no per-facet PCA basis is needed.

5. **Maintenance is incremental.** On leaf change, recompute the affected node's (fidelity, loss) per equations in Decisions 3 and 4, then propagate upward via the same DP. Bounded depth cap on propagation follows existing literature (adRAP caps at ≤5 levels).

## References

- ADR-0001: original per-node PCA formulation (now superseded).
- ADR-0002: original capability-decision record (sections 1, 2, 3, 6 still accepted).
- RAPTOR: Sarthi et al., ICLR 2024 — hierarchical summary tree.
- RUMS: Fisher et al., arXiv 2604.14473, 2026 — response-aware memory selection; Pearson ceiling warning.
- adRAP / EraRAG — incremental tree maintenance with bounded propagation.
