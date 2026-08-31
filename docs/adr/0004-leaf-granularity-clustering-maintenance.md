# ADR-0004: Leaf Granularity, Tree Construction, and Maintenance Triggers

**Status:** Accepted — **Note: Superseded by ADR-0023 for baseline calibration** — `loss_baseline`/`fidelity_baseline`/`refresh_baselines`/`save_calibration_baselines`/`needs_maintenance`/`due_for_maintenance` retired; `HierarchyState` persisted atomically (see ADR-0023).
**Date:** 2026-07-30
**Source:** Continuation of Session `ses_05a7` — grilling-with-docs interview
**Amended by:** ADR-0007 (§1b conflict-resolution responsibility), ADR-0017 (§2b arity cap removed), ADR-0019 (§2a build pipeline — centroid clustering, deferred summarization), ADR-0020 (singleton carry-forward in the build), ADR-0021 (maintenance trigger model and RC4 re-cluster authority), **ADR-0023 (baseline calibration & HierarchyState)**.

## Context

Sessions to date have locked three build-time and maintenance-time design choices that were left open by ADR-0003: (a) the granularity of a leaf (ADR-0003 §4 Open Questions), (b) the tree construction algorithm (ADR-0002 §1; ADR-0003 Open Questions), and (c) the maintenance trigger model (ADR-0003 Open Questions; rest of maintenance pillar). This ADR consolidates those three decisions.

## Decisions

### 1. Leaf Granularity — Single-Sentence Atomic Assertions (LG3)

A leaf holds exactly one single-sentence atomic assertion from the knowledge base. Default length guide: optimistically ≤30 words, no hard maximum. The assertion is written as a self-contained truth claim about the user that can be re-stated, re-summarised, and embedded without losing semantic anchoring. Single-fact churn also updates cleanly: one fact per leaf means an insert or retract touches exactly one leaf and one affected path.

Rejected alternatives:
- **(LG1) RAPTOR ~100-token chunks**: too coarse; mandatory co-location of unrelated facts in one embedding dilutes directional fidelity signal (ADR-0003 §1); and one leaf being expanded pulls the whole chunk into the tree-cut output even for irrelevant co-located facts.
- **(LG2) SAV triples**: out-of-distribution for sentence embedders (bge/gte/mpnet are trained on natural sentences, not subject-predicate-object tuples); tokens reassembled from triples are unnatural language the LLM struggles to re-summarize faithfully.
- **(LG4) Paragraph→extract**: architecturally redundant under LG3 + offset-aware summarization; the LLM summarizer at build time already plays the role of "extract the essence."
- **(LG5) Unconstrained**: no principled per-leaf semantic anchoring — makes the `emb(leaf)` axis ill-defined and breaks the all-children-descent invariant (a leaf with three mixed claims pulls the whole tree down through false-capable parents).

#### 1a. Two intake modes feeding leaves

Both modes produce the same leaf shape downstream; the leaf shape is shape-stable regardless of provenance.

- **(Intake-α) AI-chat maintenance:** during normal chat turns the target LLM uses tool calls to emit atomic assertions as leaves; each assertion is a single-LLM-pass per-leaf (no separate extraction pipeline; the summarizer authoring maintenance assertions is the same model that will later read them).
- **(Intake-β) Source-material intake:** the summarizer model extensively extracts atomic assertions from longer-form source material (interview transcripts, bulk uploads). Extraction pass over already-existing material, not over live chat.

#### 1b. Refuting facts

When a new fact contradicts an existing leaf (e.g. "loves Python" vs a new "hates Python"), the maintainer must NEVER leave two contradictory leaves standing side-by-side. Two acceptable resolutions:

- (Preferred) Synthesise a single nuanced assertion that captures the temporal/conditional fact: "Used to like Python; switched to disliking it after maintaining a legacy async ORM."
- (Acceptable) If the temporal nuance is non-trivial, keep both assertions as separate leaves with *explicit temporal markers* — but the maintainer must ensure the tree can summarise them together into a non-contradictory parent.

This invariant is required because two contradictory leaves cannot have a meaningful centroid (their embeddings are nearly antiparallel) and would corrupt the parent's fidelity vector.

**Conflict resolution happens at maintenance time, not insertion time (ADR-0007).** The insert path (intake-α, ADR-0007 §9) is deterministic and conflict-blind — it places the leaf and DP-propagates fidelity/loss to root, offering NO conflict resolution. When two bare atomic facts conflict semantically, resolution happens during maintenance via re-clustering/re-summarization in the RC4 state-machine. The two acceptable resolutions above are maintenance-time responsibilities.

### 2. Tree Construction — Hybrid: HNSW-Leiden Build + AI-Maintainer Re-Cluster (TC7 with TC4)

Initial tree build is deterministic: **Leiden community detection over a kNN graph built via HNSW**. Maintenance re-clustering is delegated to the AI maintainer on small ragged subtrees.

#### 2a. Build phase (deterministic)

1. Embed all leaves with the chosen embedder (per ADR-0002 §4).
2. Construct a k-NN graph over leaves using HNSW (hierarchical navigable small world). HNSW gives sub-linear approximate k-NN lookup, which scales past brute-force k-NN once leaf counts exceed ~10⁴–10⁵.
3. Run Leiden community detection on the kNN graph to partition leaves into communities. Leiden guarantees connected communities (no orphaned vertices) and refines partitions greedily by maximising modularity with a resolution parameter.
4. Recurse: each community becomes a parent node; summarizer model produces an offset-aware summary of the community's leaves per the offset-aware summarization requirement (ADR-0001 §3 consequence, clarified by ADR-0003). Embed the summary to get `emb(P)`. Compute `fidelity(P)` and `loss(P)` per ADR-0003 §3-§4.
5. At the next layer, cluster the parent summaries (embeddings) by the same HNSW-Leiden recipe. Continue until one root node remains.

*Note (ADR-0019): steps 4–5 are superseded. The implemented initial build (ADR-0014, as amended) clusters each level over **leaf-centroids** (LLM-free) and defers all summarization to a single global bottom-up pass after the hierarchy is built — `fidelity(P)`/`loss(P)` are then produced by the canonical DP rather than per-community during the loop. See ADR-0019.*

Rejected alternatives:
- **(TC1) RAPTOR GMM-soft clustering** (default RAPTOR mode): soft cluster assignments produce a DAG, not a tree; incompatible with the tree-cut invariant which requires exactly one parent per node.
- **(TC2) RAPTOR hard-assign GMM**: viable but rigid (Gaussian clusters with uniform shape assumption); the Ψ-RAG (ICML 2026) critique of k-means/GMM uniform cluster-shape bias on skewed corpora applies equally to this design's user-KB regime.
- **(TC3) HAC average-linkage strict tree**: viable and produces a strict tree by construction. Rejected in favour of Leiden because Leiden handles large leaf counts more gracefully (HAC is O(n²) for full matrix constructions, O(n log n) for SLINK but with worse cluster quality) and has a robust open-source ecosystem on the de-facto reference implementation.
- **(TC5) Hierarchical k-means**: same uniform-cluster-shape critique as TC2; fails on skewed corpora where a single topic dominates.
- **(TC6) AI-maintainer clusters everything**: viable but expensive at scale (LLM tokens = O(n log n) for full clustering); non-deterministic, harder to audit; leaves initial build un-calibrated. Relegated to maintenance-only.

#### 2b. Branching factor cap — REMOVED by ADR-0017 (was: arity ≤ 7, hard cap, no minimum)

The hard cap is removed. No build-time or maintenance-time re-partition is forced by arity — hierarchy is encouraged only by Leiden resolution and the loss-driven regroup (ADR-0017 §7-§8). The rationale below was tied to all-children-descent retrieval, which the global heap model replaces with selective per-child popping (ADR-0017 §2): a parent whose summary is judged insufficient no longer forces descent into ALL of its children, so wide arity no longer compounds context-budget cost. A community of 500 that Leiden genuinely does not split is one node with 500 children — flat, but genuinely one category. Original text retained as the historical record:

When Leiden produces a community with more than 7 leaves or children, the build phase must re-partition that community (by increasing the Leiden resolution parameter or falling back to HAC average-linkage on that subgraph) until arity ≤ 7. There is no minimum arity (a parent with 1 child is permitted, though it indicates over-decomposition and is a maintenance signal).

**Rationale (historical) — branching factor is load-bearing in this design.** A capability failure multiplies context by arity: when a node's summary is judged not-capable, the tree-cut descent enters ALL of that node's children (every-leaf-represented invariant, ADR-0002 §2). Unlike RAPTOR's beam-k descent into top-k children, the tree cut's completeness invariant forces descent into ALL children — the context-budget impact of a non-capable node is `arity × budget_at_children`. Tight arity (≤7) bounds the depth-vs-budget slope more tightly than RAPTOR's effective arity (~6.7). This design explicitly favours depth over breadth.

Note (historical): this was an *upper bound* on arity, not a target. The target was "as many communities as Leiden finds naturally, capped at 7."

### 3. Maintenance Trigger Model — Hybrid: Synchronous Cheap Insert + Dual-Trigger Async Re-Summarization (M4)

#### 3a. Synchronous insertion: leaf placement + partial fidelity/loss update

On a new leaf insertion (from either intake mode), the system synchronously performs the cheap, no-LLM parts of maintenance:

1. Embed the leaf (call embedder).
2. Place it in the kNN graph (HNSW update; sub-linear) and in the Leiden community structure (incremental Leiden supports single-vertex insertion in O(1) expected time per affected community).
3. Recompute the affected parent's `fidelity(P)` and `loss(P)` via the ADR-0003 §3-§4 formulas. This is pure arithmetic:
   - `fidelity(P) = (mean_i emb(C_i) − emb(P)) + mean_i fidelity(C_i)`
   - `loss(P) = ||fidelity(P)|| + mean_i loss(C_i)`

   **Note (amended):** the fidelity/loss formulas are amended by ADR-0003 §2–§4 — spherical form: `fidelity(P) = m̂(P) − emb(P)` with `m̂(P)` the normalized children's consensus (`m̂(P) = norm(mean_i (emb(C_i) + fidelity(C_i)))`, zero vector when ‖m(P)‖ < 1e-6), and `loss(P) = ||fidelity(P)|| + max(0, 1 − ||m(P)||) + mean_i loss(C_i)`.

4. Propagate the updated `(fidelity, loss)` one recurrence step up to the grandparent, and so on up the affected ancestor chain to the root. Each step is O(d_emb) on a CPU/GPU embedding scale.

What is deferred to the asynchronous pass: **re-summarization** (LLM-bound — generation of a new summary text). Parent summaries can be stale; the tree cut's completeness invariant means stale summaries don't *drop* information, they just waste descent work (false-capable at a stale parent is mitigated by offset-aware summarization at the next maintenance pass — see ADR-0001 §3 consequence).

#### 3b. Re-summarization trigger — dual: periodic OR threshold-triggered

Re-summarization of a subtree is triggered automatically by either of:

1. **Periodic:** the maintenance pass fires every `T_period` seconds. Default: 30-60 seconds (lib config — should be tunable per deployment). On firing, the pass walks the tree, identifies subtrees whose summaries are stale relative to their current `fidelity`/`loss`, and re-summarizes those subtrees' parents.
2. **Threshold-triggered:** when `||fidelity(P)||` or `per_level_loss(P)` at any node grows beyond the configured threshold — which happens automatically as new leaves are inserted into that subtree, because the parent's summary ages out of alignment with its children's actual centroid — trigger re-summarization of that subtree's parent sooner than `T_period`.

The design is demand-driven: the tree's own error metric (`fidelity`, `loss`) tells the maintenance system which subtrees need rewriting. Quiet trees don't trigger maintenance; busy trees do.

**Monotone correctness:** under ADR-0003 §3-§4, `||fidelity(P)||` and `loss(P)` are monotone non-decreasing in the number of inserted leaves (as long as the parent summary is unchanged). **Note (superseded):** under the spherical recurrence (ADR-0003 §2–§4 amendment), ‖fidelity(P)‖ and loss(P) are NOT monotone non-decreasing in inserted leaves — normalization makes m̂ move nonlinearly. Historical: the threshold-trigger machinery this claim supported was retired by ADR-0021/0023. The threshold trigger is monotone-correct. Edge case: if a leaf is *removed* (temporal refutation per §1b), `||fidelity||` may decrease — but the trigger is "≥ threshold triggers," never "< threshold triggers," so a decrease merely delays the next maintenance without producing a false trigger.

**Host-owned scheduling (library surface).** The maintenance cadence of §3b is concretized in the library as pure, deterministic functions; the scheduling loop itself lives in the host (or the MCP server), not inside the library. The library's surface is `refresh_baselines`, `due_for_maintenance`, `run_maintenance_pass`, and the `trigger_maintain` convenience.

1. **Host-owned scheduling.** The library exposes pure functions; the host owns only the maintenance-pass cadence (one-loop glue) — baselines are not timer-driven, they refresh from the clean state, at the end of full builds and after component rebuilds (ADR-0006). This keeps the library free of background threads and keeps query-path concurrency an explicit host concern.
2. **`refresh_baselines` (clean-state, no LLM).** Runs at the end of full clean-tree builds and after a component rebuild in the maintenance pass (ADR-0006): a read-only walk collecting per-level loss and `‖fidelity‖` over internal nodes only (leaves are 0/0 by definition); lower-middle medians (index `(n-1)/2`, the same lower-middle-median convention as the flatten repair) are written to the SQLite calibration table via `TreeStore::save_calibration_baselines`. An empty tree or a tree with no internal nodes skips the write entirely (store defaults stay in effect; quiet trees never touch the calibration table). Store-write failure propagates.
3. **`due_for_maintenance` (threshold-triggered early sweep probe).** A read-only probe returning every internal node passing the `needs_maintenance` gate (per-level loss > λ_l·loss_baseline OR `‖fidelity‖ > λ_f·fidelity_baseline`), in ascending NodeId order. The host polls it after insert bursts and fires an early maintenance pass when it is non-empty — this is the demand-driven front line of §3b.
4. **`run_maintenance_pass` (5min cadence, also fired early).** Runs the RC4 maintenance over the in-memory tree with per-node error isolation: a `std::runtime_error` from one node (e.g. an LLM transport failure after the client's bounded retries) is counted into `errors` and the sweep continues — the failed node is never modified and is retried on the next pass. `std::logic_error` / `std::out_of_range` (corrupted arena) still propagate. The tree is persisted exactly once at the end (`TreeStore::save_tree`), so partial progress survives. Returns a `MaintainPassResult` with aggregate counts (nodes processed, flattened, regrouped, deferred, truncated, errors, restructure pending).
5. **`trigger_maintain` (MCP tool surface).** The convenience entry for the MCP server's `trigger_maintain` tool: runs the maintenance pass against the stored clean-state calibration (no pre-pass refresh — the pass gates on the stable baselines, not on medians recomputed from the tree it is about to judge). The MCP tool surface also includes `insert`, `build`, `stats`, `reset`, and `setr_switch` — see ADR-0007 Decision 11 for the full seven-tool registration order.

#### 3c. AI-maintainer re-cluster authority — metric-gated state-machine (RC4)

Maintainer actions are not oracle-judgement; they are metric-gated triggers with concrete tool-call templates. On re-summarization of a subtree, the AI maintainer follows a state-machine:

1. **Step 1 — Re-summarize the parent** with the offset-aware template (see ADR-0005 §3, the (Fb″) subtree anchor-search template). This is always attempted first.

2. **Step 2 — Check sibling anomaly (RC3):** at any time during the pass, if a child `C_k` of the re-summarized parent has `per_level_loss(C_k) > 3 × median({ per_level_loss(C_j) : j ≠ k, C_j sibling of C_k })` — i.e. its subtree-deviation is anomalously large relative to its siblings — trigger a re-cluster of that child's subtree.

3. **Step 3 — Check post-summary floor (RC2):** if, after `N=2` consecutive re-summarization attempts on the same parent, `||fidelity(P)||` cannot be driven below a re-summary floor (placeholder: the floor is `median({ ||fidelity(C_i)|| })` of the parent's own children, plus 50% headroom), trigger a re-cluster of the parent's full child set. (Two attempts is the heuristic floor — re-summarization alone is expected to drive `||fidelity||` down on the first or second try; persistent elevation indicates ragged cluster boundaries, not a bad summary.)

**Both gates are metric-based**, not AI-judgement-based. The maintainer prompt becomes a tool-call template with two operations:
- `re_summarize_subtree(P)`: invoke the offset-aware summarizer template with proper-descendant anchors (ADR-0005 §3).
- `re_cluster_subtree(child_set)`: re-partition the child set into new communities. Algorithm = **Leiden always**, LLM-facilitated clustering only when `|child set| < k_min` (placeholder `k_min=5`; below this size, Leiden's modularity is unstable and LLM-facilitated clustering is plausible because the set is small enough for the LLM to enumerate the partition directly).

The re-cluster authority is scoped to the re-summarized subtree only; large-scale tree restructuring requires a full periodic rebuild pass (out-of-scope for v0; future ADR).

## What stays locked from earlier ADRs

- **ADR-0002 §1** — node content is hierarchical summaries (RAPTOR-style). This ADR specifies what a *leaf* contains, not the mechanism by which internal node summaries are generated — the latter continues to follow the offset-aware summarization requirement.
- **ADR-0002 §2** — tree cover retrieval with every-leaf-covered-at-least-once invariant (amended by ADR-0017). The branching-factor cap that was §2b is REMOVED by ADR-0017 — it existed because capability failure multiplied context by arity under the old all-children-descent retrieval shape, which the per-child heap model replaces.
- **ADR-0002 §6** — online invariant: target LLM never invoked at query time. Maintenance-time LLM calls are in-bounds and required for re-summarization (§3b).
- **ADR-0003 §3-§4** — additive DP for fidelity and loss. §3a step 3 depends on these formulas; the threshold trigger in §3b depends on their monotonicity.
- **ADR-0001 §3 consequence** — offset-aware summarization. Invoked in §2a step 4 and §3c (re-summary must counter known child biases).

## What is explicitly abandoned

- **Pure periodic maintenance (M3):** rejected because high-churn subtrees get under-maintained and low-churn subtrees waste LLM calls. The dual-trigger design supersedes it.
- **Event-driven synchronous re-summarization (M1):** rejected because re-summarization is LLM-bound and would blow chat-latency on every leaf insertion.
- **(TC1/TC6) entirely AI maintainer-driven or entirely soft-clustered build:** the hybrid model is the agreed v0 path; fully-AI or fully-GMM build patterns are not pursued in parallel.

## Removed alternatives (briefly documented for posterity)

- M2 event-driven batched without threshold trigger: a strict subset of M4; rejected for missing the demand-driven property.
- M5 pure event-on-flush: too coarse-grained, flush boundaries don't correlate with subtree raggedness.

## Open Questions

- **Re-summarization threshold formula:** what specific norm-of-fidelity / loss value triggers a threshold-triggered re-summary? Binds on the embedder chosen (vector magnitudes differ across bge-large, gte, mpnet). Defer to a calibration round alongside `τ` and `β` from ADR-0003.
- **`T_period` default:** 30-60s is a placeholder. Real default depends on whether this is a long-running daemon (favour shorter period) or a chat-bound library (favour longer period to avoid maintenance work during conversations). Defer.
- **Propagation depth cap:** RESOLVED by ADR-0005 §2 — propagate to root always (v0). No depth cap; cheap per-step arithmetic makes this safe.
- **HNSW/Leiden hyperparameters:** `k` for kNN, Leiden resolution parameter, HNSW ef_construction. These are lib-config defaults that should be tuned empirically on representative KBs.
- **Full periodic rebuild policy:** triggering criteria for periodic full-tree rebuild (vs only subtree re-cluster) are out of scope for v0; future ADR.

## Consequences

1. **Leaves and embedder are tightly coupled.** Choosing (LG3) makes the leaf shape exactly what the embedder was trained on, maximising the meaningfulness of both `emb(leaf)` and any cosine/dot product computed against it. This is a quiet structural decision that pays off in every downstream computation.

2. **Tree construction is deterministic and audit-friendly.** HNSW-Leiden build phase produces the same tree from the same leaves regardless of LLM nondeterminism; open-source reference implementations exist (hnswlib, leidenalg). Offset-aware summarization is the only LLM-bound step at build time.

3. **Tight arity was load-bearing for the context budget (superseded by ADR-0017).** The branching-factor cap of ≤7 was a direct quantitative consequence of the old tree-cut invariant — each non-capable node multiplied downstream context cost by its arity. Under the heap model's selective per-child popping the cap is removed; budget handling is now the carry model's pre-commit carry-aware check (ADR-0017 §4).

4. **Maintenance is demand-driven.** The threshold trigger makes the tree self-diagnose: subtrees that need rewriting are rewritten; calm subtrees stay cold. This bounds maintenance cost to the actual churn rate of each subtree rather than to global cadence.

5. **Stale parent summaries are acceptable but bounded.** §3a's deferral of re-summarization means a parent's summary may lag its true children's centroid. This does not break correctness — the tree cover still covers every leaf at least once, never dropping information — but it does mean the capability predictor is evaluating a slightly stale signal. The dual trigger bounds staleness in wall-clock time.

6. **AI maintainer re-cluster is metric-gated, not heuristic.** The RC4 state-machine in §3c triggers re-cluster on concrete metrics (sibling anomaly `per_level_loss(C_k) > 3 × median(sibling per-level loss)`, persistent fidelity elevation after N=2 re-summary attempts). The maintainer prompt is a tool-call template (`re_summarize_subtree(P)`, `re_cluster_subtree(child_set)`), not an oracle. (Tightened by ADR-0005 §4.)

## References

- ADR-0001: original fidelity formulation (superseded sections not depended on here; §3 consequence on offset-aware summarization is still accepted).
- ADR-0002 §1, §2, §6: hierarchical summaries; tree cover invariant (amended by ADR-0017); online invariant.
- ADR-0003 §3-§4: additive DP for fidelity and loss; monotonicity relied on in §3b.
- RAPTOR: Sarthi et al., ICLR 2024 (GMM-soft clustering approach).
- Leiden: Traag, Waltman, van Eck, *Scientific Reports* 2019.
- HNSW: Malkov & Yashunin, *TPAMI* 2020.
- adRAP / EraRAG: incremental tree maintenance with bounded propagation (≤5 levels).
- Ψ-RAG (ICML 2026): uniform-cluster-shape critique of k-means/GMM on skewed corpora.

## Removed sections (superseded, mentioned by name)

- **Note (slice 4d) — arity breach as a maintenance-time trigger:** superseded by ADR-0017, which removed the hard arity cap and with it the maintenance-time arity-anomaly trigger.
- **Note (slice 4f) — initial build pipeline (exact kNN + Leiden, `build_tree`):** superseded by ADR-0019, which clusters each level over leaf-centroids and defers all summarization to a single global bottom-up pass.
- **Amendment (arity-cap enforcement landed):** superseded by ADR-0017, which removed the arity-cap enforcement machinery (build `enforce_arity_cap`, insert split, build convergence cap, maintenance arity leg, and the shared `kDefaultArityCap` constant).
- **Amendment (ADR-0017, arity-cap machinery removed):** folded into §2b — the hard cap is removed and the historical rationale is retained there.
