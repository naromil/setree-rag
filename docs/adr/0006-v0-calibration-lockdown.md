# ADR-0006: v0 Calibration Lockdown — Capability Score, Offset-Aware Floor, Maintenance Gates

**Status:** Accepted *(Amended — see below)*
**Amended by:** ADR-0021 (removes T_period 5 min, k_min 5), **ADR-0023 (retires `loss_baseline`/`refresh_baselines`/`save_calibration_baselines`; capability `β·per_level_loss` raw, `HierarchyState` persisted atomically — superseded for baseline calibration)** — see also commit 9bc6a23 (drops fidelity_baseline/alpha_1/lambda_fid → absolute epsilon + faithfulness_threshold, faithfulness.hpp; single float persistence via `libs/core/include/setr/core/tree_store.hpp:33`, `libs/store/src/sqlite_tree_store.cpp:500-571`, `apps/mcp-server/config.hpp:44`)
**Source:** Continuation of Session `ses_05a7` — grilling-with-docs interview
**Resolves:** ADR-0003 Open Questions "Threshold τ and β calibration" and "1000ms latency budget breakdown under (Ca)"; ADR-0005 Open Questions (all pooled calibration placeholders).

## Context

ADRs 0003 and 0005 left a pool of calibration parameters undefined. The grilling session locked those parameters across four clusters:

- **Cluster 1 (Q19):** τ (capability threshold), β (loss-vs-direction weight).
- **Cluster 2 (Q20):** ε (offset-aware per-child fidelity floor), α (own-fidelity gate), k_anchor (anchor count per child).
- **Cluster 3 (Q21):** anomaly-multiplier (RC3 sibling anomaly), N (RC2 re-summary floor), k_min (Leiden→LLM fallback threshold).
- **Cluster 4 (Q22):** HNSW/Leiden hyperparameters (HC2), T_period (baseline refresh and maintenance cadence — TP4 two-tier).
- **Tail (Q23):** RC2 post-summary floor formula (R-α).

This ADR locks the full v0 calibration pool. The design is fully specced for v0 after this ADR.

Two cross-cutting disciplines govern the calibration:

1. **Scale-adaptivity via two auto-computed baselines, refreshed from clean states.** No absolute-scale constants hard-coded per embedder; calibrations that would otherwise need embedder-specific tuning instead reference one of two medians computed over internal nodes by the refresh. The baselines refresh at the end of full clean-tree builds and after component rebuilds — not after every mutation (see §1 and the clean-state refresh policy below).
2. **Local sibling-median framing for tree-internal gates.** RC3 sibling anomaly, RC2 post-summary floor: both compute medians over the candidate's own siblings at the same parent, not against global baselines. Apples-to-apples (loss-vs-loss, fidelity-vs-fidelity within the same parent context).

## Decisions

### 1. Capability Score — (G2) global τ + (B-β) unit-free β via loss normalisation

The capability score is the **per-child** form (ADR-0017): retrieval is a global best-first heap (ADR-0017 §2) that pops, for each selected parent, the child with the highest per-child score:

```
capability(P, C_i, q) = dot(q_unit, emb(C_i) + fid(C_i) − emb(P)) + β · per_level_loss(P) / loss_baseline
```

*(Superseded by ADR-0023 §1 — `loss_baseline` is retired: the live form is `dot(q_unit, emb(C_i) + fid(C_i) − emb(P)) + β · per_level_loss(P)` with β = 1.0 and `per_level_loss = loss/(subtree_depth+1)`; `libs/core/src/capability.cpp:41-57`, `libs/core/include/setr/core/fidelity.hpp:97`.)*

- Reuses stored quantities only (ADR-0009): `emb(P)` (parent's own embedding), `emb(C_i)` and `fid(C_i)` (child's own embedding and ambient fidelity), `loss(P)` and `subtree_depth(P)` (parent's scalar subtree-deviation and its per-level divisor — the loss term is consumed as `per_level_loss(P) = loss(P) / (subtree_depth(P) + 1)`). No new DP, no new storage.
- Two-role semantics: the loss term is per-parent "expand here" pressure (constant across the children of P); the directional term is the per-child "expand this one first" signal.
- **Key mathematical finding:** `fidelity(P) = mean_i [emb(C_i) + fid(C_i) − emb(P)]` (emb(P) is constant across i and factors out of the mean), so the old per-parent directional signal `dot(q_unit, fidelity(P))` equals the MEAN of the per-child directional terms. The per-child formula picks the specific child whose direction the prompt cares about instead of averaging. **Note (superseded):** this relation no longer holds under the spherical recurrence (ADR-0003 §2–§4 amendment) — normalization breaks mean-linearity: `fidelity(P) = m̂(P) − emb(P)` with `m̂(P)` the normalized mean of the children's unit consensuses, so `emb(C_i) + fid(C_i) − emb(P)` is not a summand of `fidelity(P)`.
- **Calibration changes:** `τ` becomes `std::optional<float>`, default `nullopt` — no quality floor, budget-only stopping; when present it is a per-child capability threshold (popping stops when the best remaining heap child scores below it). `is_capable` is removed — the floor check is a one-liner in the heap loop. `β` will likely need re-tuning: the per-child directional term is on a different scale (a single child vector, not the mean — no cancellation, generally larger magnitude); the default `beta{1.0f}` stays as a placeholder and re-tuning is a separate empirical task (ADR-0017 §9).

*(Historical per-parent formulation, superseded by the per-child form above — retained for the record:)*

At query time, for prompt `q` and node `P`:

```
capability(P, q) = dot(q_unit, fidelity(P)) + β · per_level_loss(P) / loss_baseline
capable iff capability(P, q) < τ
```

*(The `/ loss_baseline` denominator is retired by ADR-0023 §1.)*

Where:
- `q_unit` is the L2-normalised prompt embedding (ADR-0003 §5).
- `fidelity(P)` is the node's ambient embedding-vector-valued drift from its subtree leaves (ADR-0003 §1-§3).
- `per_level_loss(P) = loss(P) / (subtree_depth(P) + 1)` is the use-time form of the node's scalar subtree-deviation metric: the DP loss `loss(P)` (ADR-0003 §4) stays the additive sum over levels and is consumed only per-level (see below).
- `τ` is a **global per-deployment scalar**, tuned empirically. (G2) — not (G1) hard-coded, not (G3) per-node adaptive, not (G4) fully scale-free. (G4) full normalisation is explicitly deferred — optional future calibration ADR, not on the locked v0 roadmap.
- `β` is a **unit-free scalar placeholder** (deferred to empirical tuning), normalised by `loss_baseline` so it does not need re-tuning when the embedder changes.
- `loss_baseline = median({ per_level_loss(N) : N is an internal node visited by the last refresh })`, cached and refreshed from the clean state — at the end of full `build_tree` builds and after a component rebuild (see the clean-state refresh policy below).

**Per-level loss at use time (Option B).** The DP loss stays the additive sum over levels — `loss(P) = ||fidelity(P)|| + mean_i loss(C_i)` (ADR-0003 §4; amended to the spherical form `loss(P) = ||fidelity(P)|| + max(0, 1 − ||m(P)||) + mean_i loss(C_i)` by ADR-0003 §2–§4) — but every consumer normalizes it by the node's number of levels at use time: `per_level_loss(P) = loss(P) / (subtree_depth(P) + 1)`. Raw `loss(P)` is monotone in subtree depth (each level contributes a non-negative term to the sum), so an unnormalized baseline would be biased toward deep subtrees; the per-level form makes the baseline depth-fair — a shallow and a deep subtree with the same per-level deviation compare on equal footing. `subtree_depth` is already a stored field (ADR-0009 §3), so the normalization is pure arithmetic at use time. `fidelity_baseline` needs no such adjustment (‖fidelity‖ is already depth-independent).

**Two corrections to the earlier (B-β) framing** (locked by the user during Q19):
- `loss_baseline` is computed over **internal nodes ONLY** — not all nodes. Leaves have `fidelity(leaf) = 0` by definition (a leaf is its own representative; no children to drift from) and therefore `loss(leaf) = ||0|| + mean_i 0 = 0`. Including leaves in the median would drag the baseline toward 0 and make β trivially large.
- `loss_baseline` is refreshed from the **clean state** — at the end of full clean-tree builds and after a component rebuild — NOT as the automatic next step of every tree-modifying operation. There is no separate rebuild pass; build and the component rebuild in the maintenance pass are the refresh sites, and the maintenance pass refreshes only when it actually rebuilt a component.

Alternatives rejected:
- (G1) Hard-coded global τ: not tunable per deployment.
- (G3) Per-node adaptive τ: requires per-node calibration data; premature for v0.
- (G4) Full normalisation (`cos(q_unit, fidelity_unit)` + β · per_level_loss / loss_baseline, scale-free τ): a clean future option, explicitly deferred. v0 ships (G2).
- (B-α) Dimensional β tuned jointly with τ against raw `loss(P)`: requires re-tuning β whenever the embedder changes; the (B-β) loss-normalised form is embedder-independent at fixed β.

### 2. Offset-Aware Summarizer Parameters — (Eps2-restated) + (α1) + (k1)

The (Fb″) offset-aware template (ADR-0005 §3) takes three calibration parameters:

**2a. ε — per-child fidelity floor (Eps2-restated, AMENDED by 9bc6a23).** ε is now an **absolute per-child fidelity floor** (config `calibration.epsilon`, default 1.0 — see `apps/mcp-server/config.hpp:44`, `libs/maintain/include/setr/maintain/maintenance_pass.hpp:24`). The historical `ε = α₁·fidelity_baseline` formulation is **REMOVED**: `fidelity_baseline` and `alpha_1` are deleted (commit 9bc6a23), the refresh computes only the per-level loss median, single float persistence (`libs/core/include/setr/core/tree_store.hpp:33`, `libs/store/src/sqlite_tree_store.cpp:500-514` deletes legacy `fidelity_baseline` row on save), and the ε gate reads `||fidelity(C_k)|| ≥ epsilon` directly with no baseline scaling. Strict loader rejects `alpha_1` as unknown key. **Note (amended by ADR-0003):** under the spherical recurrence ε is an **angular floor** — `‖fidelity(C_k)‖` is the drift between the child's unit consensus and its summary direction, `‖m̂−ŝ‖ = 2·sin(θ/2)`, so the default 1.0 corresponds to ≈ 60° of consensus-vs-summary drift.

*Historical (retained for the record, superseded by 9bc6a23):* ε = α₁ · `fidelity_baseline`, where `fidelity_baseline = median({ ||fidelity(N)|| : N is internal node visited by last refresh })` and `α₁` was unitless default 1.0 (`calibration.alpha_1`). The gate read `||fidelity(C_k)|| ≥ α₁·fidelity_baseline`. The refresh computed **two side-effect medians** (loss + fidelity); both cached and refreshed in lockstep.

**Correction over the earlier (Eps2) framing** (locked by the user during Q20, now moot — baseline removed): the ε gate tests `||fidelity(C_k)||`, so its historical baseline was the pure drift-magnitude distribution (`fidelity_baseline`), not the subtree-aggregated loss distribution (`loss_baseline`).

**ε wiring (amended).** The MCP `trigger_maintain` handler now computes ε as the absolute `epsilon` from the live config (default 1.0) — no baseline scaling — at handler entry (see `apps/mcp-server/config.hpp:44`). The pass runs against the stored clean-state `loss_baseline`; ε and the pass's own gates no longer share a fidelity baseline. No maintain-library API change: ε stays caller-supplied per `MaintainOptions.epsilon`.
**2b. α — own-fidelity gate threshold (α1).** REMOVED. The α-gate is removed with the anchor search narrowed to C_k's children scored by the raw summary embedding (ADR-0005 §3 amendment), which makes the gate redundant. No calibration value ships; the `α` row is dropped from the pool below. `ε` and `k_anchor` are unchanged; `α₁` (the former ε ratio) is now removed — ε is absolute (see 2a amendment).

Alternatives rejected (for the removed gate, retained for the record):
- α = 0.33 (stricter; more fall-to-leaf, loses internal-node-anchor signal).
- α = 0.7 (looser; keeps more internal anchors but allows more drift propagation).

**2c. k_anchor — anchor count per child (k1).** Locked **k_anchor = 3**. Top-3 anchors per child fed into the summarizer prompt. At 7 children × 3 anchors × ~20 words ≈ 420 words of anchor payload, fitting the summarizer-LLM context alongside children's summaries.

Alternatives rejected:
- k_anchor = 1 (strict top-1; loses redundancy on tie cases).
- k_anchor = 5 (700 words starts crowding children's summaries in the prompt).
- k_anchor = adaptive (would introduce a new calibration parameter; defer).

### 3. Maintenance State-Machine Gates — (anomaly-multiplier=3× local) + (N=2) + (k_min=5)

**3a. anomaly-multiplier (RC3 sibling anomaly).** Locked **3×**, computed locally per re-cluster candidate. The gate reads:

```
per_level_loss(C_k) > 3 × median({ per_level_loss(C_j) : j ≠ k, C_j sibling of C_k at C_k's parent })
```

The median is over **siblings of `C_k` at the candidate's parent**, computed per re-cluster candidate, NOT against a global `loss_baseline`. This is the apples-to-apples framing (loss-vs-loss within the same parent context).

**3b. N — RC2 re-summary floor (retry count).** Locked **N = 2**. After 2 consecutive `re_summarize_subtree(P)` attempts that fail to drive `||fidelity(P)||` below the re-summary floor (see §3c below), escalate to `re_cluster_subtree(P.children)`. Standard retry-then-escalate pattern.

**3c. RC2 post-summary floor formula (R-α).** Locked **local-sibling-median floor**:

```
re_summary_floor(P) = 1.5 × median({ ||fidelity(C_i)|| : i = children of P })
```

Fixed 1.5× multiplier (no new placeholder). Computed locally per parent in the maintenance pass. Auto-tunes to the parent's own children's fidelity scale — the exact quantity the gate is testing `||fidelity(P)||` against.

Alternatives rejected:
- (R-β) Global floor `α_f · fidelity_baseline`: introduces a new `α_f` placeholder; uses a global reference for a local-scale test.
- (R-γ) Hybrid `max(1.5 × local-median, α_f · fidelity_baseline)`: introduces `α_f` for marginal benefit; the local-sibling-median alone auto-tunes to the parent context.

**3d. k_min — Leiden→LLM fallback threshold.** **AMENDED — REMOVED by ADR-0021 Decision 1: LLM-facilitated clustering path removed; k_min dropped; sub-floor components are skipped and retried, never LLM-clustered (see `libs/maintain/include/setr/maintain/maintenance_pass.hpp:35` `min_component_size=5`).** Historical: Locked **k_min = 5**. When `re_cluster_subtree(child_set)` is invoked and `|child set| < 5`, route to LLM-facilitated clustering rather than Leiden. Leiden's modularity is unstable on graphs that small; the LLM can enumerate 3-4 nodes directly.
**HC2 locked.** Ship library defaults; expose `resolution` (Leiden) as per-deployment config; keep HNSW knobs lib-internal because they affect retrieval latency (already bounded by the 1000ms budget per ADR-0002 §6 / ADR-0005 §5) not tree shape.

**Default ship values:**
- `resolution = 1.0` (Leiden default).

**HNSW knobs (lib-internal, not exposed to user config):**
- `M = 16` (graph connectivity).
- `ef_construction = 200` (build-time search depth).
- `ef_search = 50` (query-time search depth).
- `k = 32` (kNN graph degree).

**Exact kNN for v0; HNSW as the documented scale-up path.** The initial-build deterministic phase (ADR-0004 §2 / TC4) uses Leiden community detection over a k-nearest-neighbor graph. HC2's HNSW index is deferred for v0.

1. **Exact kNN for v0.** The kNN graph is built by brute-force cosine similarity over L2-normalized leaf/summary embeddings — `O(n²·d)` with `k = 32` neighbors per node, similarity clamped at 0 (negative similarities are not edges), ties broken by lowest NodeId. Deterministic, zero new dependencies. The build is an offline operation (not the 1000ms query path) and v0 corpora (hundreds to low thousands of leaves) make brute force seconds-fast on the same CPU the embedder uses. *(ADR-0019: the vector basis is now each level's **leaf-centroids** — the size-unweighted mean of child centroids, equal to the mean of descendant leaf own_embeddings only for equal-size children — not post-summarize re-embeddings; the exact-kNN/HNSW contract and all deterministic tie-breaks are unchanged.)*
2. **HNSW remains the documented scale-up path.** When a corpus outgrows brute force, the kNN index is swapped for HNSW with the HC2 knob values (`M=16, ef_construction=200, ef_search=50, k=32`) — `k=32` is unchanged; only the index becomes approximate. The neighborhood-size contract that shapes the tree is preserved exactly.
3. **Leiden is hand-rolled** (Traag, Waltman & van Eck 2019): local-moving + refinement + aggregation, deterministic (ascending vertex order, ties to lowest community id), communities guaranteed connected, bounded passes/levels for guaranteed termination. Consistent with the repo's dependency-free component pattern (hand-rolled WordPiece tokenizer, exact kNN).

**The HNSW trigger is a measured rule.** The E15 benchmark harness (`apps/benchmark`, `setr-benchmark`) measures the conditions under which exact kNN becomes HNSW-mandatory (future-work item 16) on a per-size ladder over a real corpus (default ladder 100 → 50,000 sentences; default corpus Leipzig eng_news_2025_100K).

1. **Three clauses, evaluated per rung.** A rung is flagged when ANY clause holds:
   - `build_s > --build-budget` — exact-kNN build wall-time over budget (600 s default);
   - `t(n) ≥ 3.5 × t(n/2)` — superlinear total-time growth on consecutive doublings, evaluated only when both `n/2` and `n/4` are on the ladder (`t` = `total_s`; on the default ladder this is evaluable at n=2000 and n=50000);
   - `peak_rss_mb > --mem-budget` — peak RSS over budget (12 GiB default; `0` = off).
   The app reports the largest unflagged rung as the **exact-kNN ceiling**; once a rung is flagged, HNSW is mandatory from that size on.
2. **Exact kNN remains the v0 algorithm until a rung is flagged.** No change to the exact-kNN clause above: brute-force cosine similarity over L2-normalized embeddings, `O(n²·d)`, `k = 32`, similarity clamped at 0, ties to lowest NodeId.
3. **The HNSW knob contract is unchanged:** `M = 16`, `ef_construction = 200`, `ef_search = 50`, `k = 32` — only the index becomes approximate; the neighborhood-size contract that shapes the tree is preserved exactly.
4. **The E14 latency budget is measured per rung as well.** The harness reports `query_total` P50/P99 over held-out queries per size (PASS iff P50 ≤ 100 ms and P99 ≤ 1000 ms), turning the ADR-0005 §5 analytic budget into a measurement as corpora scale.

**Arity constraint interaction (superseded by ADR-0017):** the arity ≤ 7 cap is removed, so no post-hoc re-partition exists. A flat community of any size is legal when Leiden does not split it (ADR-0017 §7); singleton communities carry forward to the next level's Leiden instead of being force-merged (ADR-0020).

### 5. T_period — (TP4) Maintenance Cadence — **AMENDED — REMOVED by ADR-0021 Decision 8: routine 5-min maintenance LLM pass removed; replaced by event-driven drain loop + staleness check (specified, wiring deferred; see ADR-0021).**

*Historical (retained for the record, superseded by ADR-0021):* **TP4 locked.** One host-driven cadence: **Maintenance LLM pass every 5 minutes.** Fires between threshold-triggered events (which are the demand-driven front line per ADR-0004 §3b). The maintenance LLM pass is the *scheduler-of-last-resort* — high-churn subtrees will have already been re-summarized by threshold triggers before the 5-minute tick arrives. The maintenance cadence was per-deployment config with 5 min as the v0 ship default.

### 6. Clean-state baseline refresh — stable baselines, uniform-degradation gate

`refresh_baselines` runs at exactly **two** sites: (1) the end of a full clean-tree `build_tree`; and (2) after a component rebuild in `run_maintenance_pass` Phase 4, and ONLY when `components_rebuilt > 0` (a pass that only re-summarized does not refresh). It does NOT run after `insert_leaf`, at `run_maintenance_pass` Phase 1 (pass start), or in the `trigger_maintain` pre-pass. This clean-state policy supersedes the earlier mutation-driven refresh (slice B7 amendment), which refreshed after every tree-modifying operation.

1. **The baselines are a stable reference from the last clean state.** The maintenance gate is now the loss leg `per_level_loss(P) > λ_l · loss_baseline` (λ_l = 2.0, `libs/maintain/include/setr/maintain/maintenance_pass.hpp:27`) OR the faithfulness leg `faithfulness < threshold or unknown` (threshold = 60, `libs/maintain/include/setr/maintain/maintenance_pass.hpp:30` — faithful: `faithfulness.hpp`; fidelity leg `‖fidelity‖ > λ_f·fidelity_baseline` removed by 9bc6a23). The historical fidelity-leg-only formulation is retained below. A stable baseline closes the uniform-degradation hole: as the tree degrades uniformly, `per_level_loss` rises relative to the fixed `loss_baseline` until eventually every node breaches the gate — the whole tree becomes one component — the existing component-rebuild mechanism (ADR-0021) rebuilds…
**Failure window: the baseline refresh is a second store write after `save_tree`.** The refresh runs after `store.save_tree` has already succeeded — at the end of a build, and after the end-of-pass save when a pass rebuilt a component — so its calibration write is a second store write. If `save_calibration_baselines` throws — rare, same SQLite file, so disk-full/I/O only — the tree is persisted with stale baselines and the caller's in-memory tree state diverges from what the store persisted (the exception propagates). This partial-persistence divergence self-heals on the next clean-state refresh (a full build or a component rebuild), which refreshes the baselines again; fail-fast propagation is intentional and unchanged.

**A drift-triggered full-tree rebuild mechanism is explicitly deferred** — it remains future work, not a planned v0 path. The self-correction above runs entirely through the existing component-rebuild machinery; no new trigger is being added.


## v0 Calibration Pool — Final Locked State (Amended by 9bc6a23 + ADR-0021)

*Amendment note: rows struck are historical (retained for the record); live rows follow. `refresh_baselines` now collects only the per-level loss median (single float, single row `loss_baseline` — see `libs/core/include/setr/core/tree_store.hpp:33`, `libs/store/src/sqlite_tree_store.cpp:500-514`).*

| Parameter | v0 value | Role | Refresh / Config |
|---|---|---|---|
| `loss_baseline` | (none — auto-computed) | median per-level loss over internal nodes; denominator in capability score + loss-leg gate | auto-computed; refreshed at the end of full builds and after component rebuilds (clean-state refresh) |
| ~~`fidelity_baseline`~~ | ~~(none — auto-computed)~~ | ~~median `‖fidelity(P)‖`; basis of ε = α₁·fidelity_baseline~~ — **REMOVED by 9bc6a23** | ~~auto-computed~~ — deleted; legacy row deleted on save (`sqlite_tree_store.cpp:513`) |
| `τ` | none (optional) | per-child capability quality floor; default no floor — budget-only stopping (ADR-0017) | global per-deployment config, `std::optional<float>` |
| `β` | placeholder — defer to empirical | loss-vs-direction scalar weight in capability score (per-child form — re-tuning pending, ADR-0017) | global, static (unit-free via loss normalisation) |
| `epsilon` | 1.0 (shipped default) | absolute per-child fidelity floor: `‖fidelity(C_k)‖ ≥ epsilon` ⇒ anchors (see `apps/mcp-server/config.hpp:44`, `libs/maintain/include/setr/maintain/maintenance_pass.hpp:24`) | global, static config `calibration.epsilon`; replaces `α₁`/`fidelity_baseline` |
| ~~`α₁`~~ | ~~1.0~~ | ~~per-child fidelity floor ratio: ε = α₁·fidelity_baseline~~ — **REMOVED by 9bc6a23** | ~~global, static~~ |
| `k_anchor` | 3 | anchor count per child in offset-aware prompt | global, static |
| `anomaly-multiplier` | 3× | RC3 sibling anomaly gate multiplier | global, static (local median per candidate) |
| `N` | 2 | RC2 re-summary floor retry count | global, static |
| `re_summary_floor` | `1.5 × median({‖fidelity(C_i)‖ : children of P})` | RC2 post-summary floor | local per parent, computed in maintenance pass |
| ~~`k_min`~~ | ~~5~~ | ~~Leiden→LLM fallback threshold~~ — **REMOVED by ADR-0021** | ~~global~~ — skipped/retried via `min_component_size=5` (`maintenance_pass.hpp:35`) |
| `min_component_size` | 5 | component-rebuild floor (endpoints) | per-deployment config `SETR_CONFIG` (`maintenance_pass.hpp:35`) |
| `faithfulness_threshold` | 60 | re-summarize iff faithfulness < threshold or unknown (int ∈ [-100,100]) — faithful: `faithfulness.hpp` | global config `calibration.faithfulness_threshold` (`config.hpp:45`, `maintenance_pass.hpp:30`); replaces `λ_f`/`fidelity_baseline` leg |
| ~~`λ_f` / `fidelity leg`~~ | ~~2.0~~ | ~~‖fidelity‖ > λ_f·fidelity_baseline~~ — **REMOVED by 9bc6a23** | ~~global~~ — faithfulness leg now |
| `λ_l` | 2.0 | loss leg: `per_level_loss > λ_l·loss_baseline` (`maintenance_pass.hpp:27`) | global, static |
| `resolution` | 1.0 | Leiden cluster resolution | per-deployment config |
| HNSW knobs | M=16, ef_construction=200, ef_search=50, k=32 | HNSW graph construction / search depth | lib-internal, not exposed |
| ~~`T_period_maintenance`~~ | ~~5 min~~ | ~~maintenance LLM pass cadence~~ — **REMOVED by ADR-0021 Decision 8** | ~~per-deployment~~ |

**Net: only `(epsilon, faithfulness_threshold, β, τ)` need an empirical tuning step once the system runs on a real KB (plus `λ_l`/`faithfulness_threshold` placeholders).** Everything else either ships at a defensible default or auto-adapts via the clean-state refresh. (epsilon ships at 1.0, faithfulness_threshold at 60; β, τ and λ_l remain empirical placeholders — historical α₁ shipped at 1.0.)
- **ADR-0002 §6, ADR-0005 §5** — query-time budget and embedder topology. The only tense calibration interaction (τ/β scale with embedder's vector-magnitude distribution) is defused by the (B-β) loss normalisation.

## What is explicitly abandoned

- **(G1) hard-coded global τ:** not tunable per deployment; (G2) supersedes.
- **(G3) per-node adaptive τ:** requires per-node calibration data; premature for v0. Future option.
- **(G4) full normalisation (cos(q_unit, fidelity_unit) + β · per_level_loss / loss_baseline):** a clean future option. Explicitly deferred — not on the v0 locked roadmap.
- **(B-α) dimensional β tuned against raw `loss(P)`:** requires re-tuning β whenever the embedder changes. (B-β) loss-normalised form is embedder-independent at fixed β.
- **(Eps1) absolute ε (historical framing of `fidelity_baseline` scaling — now epsilon IS absolute by design, 9bc6a23):** earlier required embedder-specific tuning when scaled; now epsilon is absolute by default (config `epsilon` 1.0) and no longer via `fidelity_baseline`.
- **(Eps3) per-node ε = median over C's siblings:** would compute a different baseline per parent; not comparable across the tree. (Eps2-restated) gives one baseline for all nodes.
- **(Eps2-orchestrator's-original) using `loss_baseline` as the ε reference:** apples-to-oranges (loss-vs-loss mixes children's losses). The user-corrected (Eps2-restated) uses `fidelity_baseline` instead.
- **(R-β) global RC2 post-summary floor `α_f · fidelity_baseline`:** introduces a new `α_f` placeholder; uses a global reference for a local-scale test.
- **(R-γ) hybrid floor `max(1.5 × local, α_f · global)`:** introduces `α_f` for marginal benefit; the local-sibling-median alone auto-tunes to the parent context.
- **(HC1) custom HNSW/Leiden tuning:** premature for v0; ship library defaults.
- **Mutation-driven baseline refresh (slice B7 amendment):** superseded by the clean-state baseline refresh (§6) — refreshing after every mutation let the baselines chase uniform degradation and reopen the gate hole.

## Consequences

1. **Only four parameters need empirical tuning (`epsilon, faithfulness_threshold, β, τ`; plus `λ_l` placeholder).** Historical `α₁` is removed; epsilon is absolute and faithfulness_threshold replaces the fidelity leg. Everything else ships at a defensible default or auto-adapts via the clean-state refresh.

2. **Embedder swaps don't trigger recalibration of β.** Historical `α₁`/`fidelity_baseline` normalization is removed (epsilon is absolute; only `loss_baseline` auto-adapts). `loss_baseline = median per-level loss` re-derives on the next clean-state refresh after an embedder change (a full build or a component rebuild). Only `τ` is potentially embedder-sensitive (because the un-normalised fidelity direction can shift scale when the embedder changes); for v0 this is acceptable under (G2)'s per-deployment tuning model.

3. **The refresh computes the loss_baseline median only.** Historical two-median (`loss_baseline` + `fidelity_baseline`) substrate is removed; one refresh walk now produces the single `loss_baseline` — see `libs/core/include/setr/core/tree_store.hpp:33` and `libs/store/src/sqlite_tree_store.cpp:500-514` (deletes legacy row).

4. **Maintenance is fully metric-gated.** Every maintainer action (re-summarize or re-cluster) is a response to a concrete metric breach. No LLM-judgement in any trigger; the LLM only generates content once a metric has invoked it. (This consequence was already stated in ADR-0005 §6 Consequence 1; this ADR fills in the concrete metric formulas that ADR-0005 left as placeholders.)

5. **The calibration surface is structured for empirical tuning.** The remaining placeholders (`epsilon, faithfulness_threshold, β, τ`; plus `λ_l`) are unit-free or normalised where applicable; they can be tuned by a small offline grid-search over a held-out query log without re-deriving any other parameters.

## Open Questions

None at the ADR level. The empirical placeholders (`epsilon, faithfulness_threshold, β, τ`; plus `λ_l`) are deferred to a calibration round that requires real KB data; they are not structural decisions (historical `α₁`/`λ_f`/`fidelity_baseline` superseded by 9bc6a23 — see header). The eventual tuning step should produce a calibration note (not a new ADR) recording the empirical values.

## References

- ADR-0003 §5 — capability score formula (this ADR calibrates its τ and β).
- ADR-0003 Open Questions "Threshold τ and β calibration" — resolved by this ADR §1.
- ADR-0005 §3 — offset-aware summarizer template (this ADR calibrates its ε, α, k_anchor).
- ADR-0005 §4 — RC4 state-machine (this ADR calibrates its anomaly-multiplier, N, k_min, re-summary floor).
- ADR-0005 §5 — query-time latency budget (the clean-state baseline refresh here is the cheaper tier — arithmetic-only, no LLM; the maintenance cadence is the expensive tier; both consistent with L4).
- ADR-0004 §2b — arity ≤ 7 hard cap (removed by ADR-0017; the merge floor it bounded is removed by ADR-0020).
- RUMS (Fisher et al., arXiv 2604.14473, 2026) — Pearson ceiling warning; motivates the conservative threshold-model choice (G2 rather than (G4) scale-free).

## Amendment 2026-09-10 — path map (ADR-0026 merge)

Every `apps/mcp-server/...` citation in the text above is a historical reference to the deleted C++ MCP server. Current locations:

| Cited path | Current path |
| --- | --- |
| `apps/mcp-server/config.{hpp,cpp}` | `apps/server/native/config.{hpp,cpp}` (the engine-side startup config loader, cross-checked against the chat config's `mcp.*` fields) |
| `apps/mcp-server/main.cpp` | `apps/server/native/engine_api.cpp` (engine boot) + `apps/server/src/cli.ts` (CLI grammar and overrides) |

The calibration semantics recorded here (absolute ε, `faithfulness_threshold`, the retired `fidelity_baseline`/`alpha_1` pair) are unchanged by the merge — only the file paths moved. The ε value now lives in `apps/server/native/config.hpp`; ADR-0023 supersedes the `loss_baseline` refresh that §3 and the pool table below still describe.

### Correction 2026-09-10 — the `tree_store.hpp:33` citations above no longer resolve

Every citation of `libs/core/include/setr/core/tree_store.hpp:33` in this ADR (the `Amended by:` line, the §2a ε amendment, the amendment note, and the pool table) points at a **retired** declaration. `TreeStore` (`libs/core/include/setr/core/tree_store.hpp`, now 30 lines) declares exactly `save_tree` and `load_tree` — the calibration accessors (`save_calibration_baselines` / `load_calibration_baselines`) and the single-float `loss_baseline` row they persisted were deleted with the calibration table (ADR-0023; see future-work F3). The file path is still correct; only the line and the API it named are gone. Live calibration state is `ServerConfig` in `apps/server/native/config.hpp` (startup placeholders) plus `PerLevelHierarchyState` for the oracle — there is no calibration API left on `TreeStore` to cite.

### Correction 2026-09-10 — `maintenance_pass.hpp` line map

`MaintainOptions` (`libs/maintain/include/setr/maintain/maintenance_pass.hpp`) moved when λ_l/`min_component_size` were retired by ADR-0023, so the constant citations in the §2a amendment, §3 pool rows and the amendment pool table point at the wrong lines. Current map:

| Cited | Was | Now |
| --- | --- | --- |
| `maintenance_pass.hpp:24` | `epsilon` | `:37` |
| `maintenance_pass.hpp:27` | λ_l = 2.0 (loss-leg gate) | **removed** — no λ field exists in `MaintainOptions` |
| `maintenance_pass.hpp:30` | `faithfulness_threshold` = 60 | `:39` |
| `maintenance_pass.hpp:35` | `min_component_size` = 5 | **removed** — the component machinery is retired (ADR-0023) |

The parameter *semantics* this ADR locked (absolute ε, `faithfulness_threshold` 60, `k_anchor` 3) are unchanged; `k_anchor` is at `:38`. Only the line references and the two retired fields are stale.

### Amendment 2026-09-12 — the faithfulness re-summarization gate is temporarily off by default

§6's faithfulness leg and the `faithfulness_threshold` row in the v0 Calibration Pool describe the gate as active; both are **temporarily amended**. `MaintainOptions::faithfulness_gate_enabled` defaults to `false`, so a node is no longer re-summarized merely because its faithfulness is unknown or below `faithfulness_threshold` (60) — only structurally incomplete nodes (empty summary text or unset `own_embedding`) are re-summarized, and `true` restores the parameter's documented trigger. The parameter's value and range (int ∈ [-100,100], default 60) are unchanged, and the pool row still describes the gate whenever the flag is on. Full note: ADR-0021, Amendment 2026-09-12.
