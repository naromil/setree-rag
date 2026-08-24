# SETree — The Algorithm, Top to Bottom

**Product:** SETree (Selective Expansion Tree). **Code slug:** `setr`.
**Companion docs:** CONTEXT.md (glossary), docs/adr/0001–0019 (decisions), architecture.md (modules).

This document states the SETree algorithm end to end. At every point where the design had genuine room for debate — where a reasonable person could have chosen differently — the alternatives considered are recorded next to the choice that shipped. Decisions that were automatic (forced by a constraint) are marked *automatic*.

---

## 1. The problem and the shape of the answer

SETree is a retrieval algorithm for LLMs that injects context automatically from a knowledge base about the user, based on the prompt's needs. The goal is to provide an **overall view of the user while not disregarding details**: a small prompt about a niche corner of the knowledge base should still resolve to the specific facts it needs, not just a generic portrait.

The knowledge base is organized, at index time, into a **hierarchical summary tree**: lower depth = more generic; parents incorporate everything their children say; children are more detailed and concrete. At query time the system selects a **tree cover** through that tree — a set of selected nodes whose subtrees cover every leaf at least once (intentionally overlapping, not an antichain) — and hands the selected summaries to the target LLM as context, bounded by a **context budget** (max tokens).

**Constraint (automatic):** extraction must be fast — hard cap ≤ 1000ms wall-clock for the query-time decision path, with an online invariant: the target LLM is never invoked at query time (ADR-0002 §6).

**The core bet (debated):** the retrieval result is a **tree cover with the every-leaf-covered-at-least-once invariant** — every leaf is covered at least once; rather than judging a node *capable* for the prompt (a binary call), a single global best-first heap pops the child whose parent is least capable in the prompt's direction, expanding detail where the prompt cares about it. The research brief (RAPTOR, GraphRAG, RUMS and follow-ups, 2024–2026) showed this exact shape is unstudied: RAPTOR-as-published retrieves from all levels in parallel (its authors abandoned greedy top-down descent as consistently worse), and GraphRAG prunes whole subtrees. The every-leaf-covered-at-least-once invariant is the distinctive wager of SETree: wrong expansions cost budget, but nothing is ever silently dropped.

---

## 2. The knowledge base and the tree model

### 2.1 Leaves are atomic assertions (LG3)

Each leaf holds one atomic fact as a single-sentence assertion (optimistically ≤ 30 words). Two intake modes produce the same leaf shape: (a) **AI-chat maintenance** — the target LLM uses tool calls to emit atomic assertions during chat, inserted via the deterministic `insert_leaf` API; (b) **source-material intake** — the summarizer model extracts atomic assertions from transcripts/materials at build time.

**Debated:** leaf granularity — RAPTOR-style 100-token chunks, SAV triples, single-sentence assertions, or unconstrained. Chosen: single-sentence assertions. Reason: sentence embedders are trained on sentences; one assertion per leaf keeps the tree cover surgical; the fidelity math is well-defined when each `emb(leaf)` is one semantic claim; and single-fact churn updates cleanly. *Refuting facts* (e.g. "used to like Python, now hates it") must never appear as two contradictory leaves side by side — they are either synthesized into one nuanced assertion or kept with explicit temporal markers; reconciliation is a maintenance-time responsibility (ADR-0004 §1b amendment).

### 2.2 Internal nodes are representative summaries

An internal node's text is an LLM-generated summary of its children's content — a *representative rewrite*, not a concatenation (RAPTOR-style). The root holds the holistic portrait of the user.

### 2.3 Node data model: each node stores only its own embedding (ADR-0009)

`Node` carries: id (arena index), text, is_leaf, `own_embedding` (one embedding vector), `fidelity` (vector), `loss` (scalar), `subtree_depth` (uint32), child_ids.

**Debated:** whether a parent should store its children's embeddings (`children_embeddings` list) or only its own. Chosen (user, 4b grilling): **own_embedding only** — a parent derives children's embeddings through the arena (`child_ids → node(child).own_embedding`). The fidelity DP becomes pure arithmetic over stored state with zero embedder calls during propagation.

### 2.4 Fidelity and loss (ADR-0003)

- **Fidelity** — a single ambient embedding-vector of dimension `d_emb` (the embedder's ambient dimensionality, fixed across all nodes). It represents the node's drift from its subtree leaves: `fidelity(P) ≈ centroid(leaves(P)) − emb(P)`. Zero fidelity ⇒ the summary perfectly represents its leaves. Fidelity is *always* "drift from leaves"; the parent-vs-children comparison in the DP below is only the computational trick for approximating that without scanning leaves.
- **Additive DP** (computed at maintenance time, propagated to the root):
  `fidelity(P) = (mean_i emb(child_i.own_embedding)) − emb(P.own_embedding) + mean_i fidelity(child_i)`
  `loss(P) = ||fidelity(P)|| + mean_i loss(child_i)`
  Leaves: fidelity = 0 vector, loss = 0 (a leaf is its own representative).
- **Loss** — a non-negative scalar catching what the fidelity vector alone cannot: the pathological symmetric-centroid failure mode, where leaf drifts cancel out (loves-X / hates-X / loves-Y / hates-Y) but total information loss is large. `loss(P) = ||fidelity(P)|| + mean_i loss(child_i)` is monotone in subtree deviation and additive through the DP.

**Debated:** whether fidelity alone suffices. Chosen: fidelity vector + loss scalar (the (E) option) — the scalar is the safety net for cancellation; the vector carries direction.

**Update strategy (ADR-0009, amended by ADR-0018 §7):** after every shape/content change, fidelity/loss are recomputed with the canonical recurrence — build and maintenance recompute the WHOLE tree via `core::compute_fidelity_loss(tree, d_emb)`, while insert recomputes only the affected path via the canonical Subtree-scope DP `core::compute_subtree_fidelity_loss(tree, id, d_emb)` (ADR-0015) — still ONE copy of the recurrence, no maintain-side duplicate. **Debated:** whole-tree vs path-local recompute. Chosen: whole-tree for build/maintain — a path-local recompute would be a second implementation of the same math (divergence risk); O(|tree|·d_emb) is negligible offline (never on the query path). Insert switched to path-local (ADR-0018 §7) because the Subtree-scope DP already shares the canonical recurrence — semantically incremental (only the affected chain is guaranteed fresh), not a node-count saving.

### 2.5 subtree_depth (ADR-0009, 4d)

`subtree_depth` = max root-to-leaf path below the node (leaf 0, internal 1 + max over children), maintained by a post-order whole-tree pass after every shape change. It is the maintainer's balance signal: **balance is a trend, not a hard invariant** (ADR-0005 §4 amendment).

### 2.6 Parent-Summary Size Constraint (CONTEXT.md, ADR-0002 §2 note)

`estimate_tokens(summary(P)) ≤ Σ estimate_tokens(child_i.text)` — enforced at summarization time (initial build AND re-summarization). It makes the hierarchy **budget-monotone**: ascending to an ancestor never increases context cost, which is what makes carrying a node whose children are all selected always a strict-or-equal saving. The shared measure is `estimate_tokens = text.size()/4, min 1` (core `tokens.hpp`), used by both the query-time budget and the summarizer.

---

## 3. Building the tree — `build_tree` (slice 4f, ADR-0014)

Given a set of leaf assertions, the initial build assembles the whole tree deterministically:

1. **Embed every leaf exactly once** (own_embedding = embed(text)).
2. **Level loop** (cap 16):
   a. Build the level's similarity graph: **exact kNN** (brute-force cosine on normalized embeddings, similarities clamped at 0 — negative similarity is never an edge, per-vertex top-k by (sim desc, id asc), undirected symmetric edges weighted by similarity, k = 32).
   b. **Leiden** community detection on that graph (ADR-0013).
   c. **Singleton carry-forward** (ADR-0020): a community of size 1 creates no parent — the member is carried to the next level's Leiden (in practice a carried singleton leaf does not rejoin a community — Leiden merge gains for an isolated vertex tend to be ≤ 0 — but this is not a proven guarantee). A carried singleton leaf is wrapped (1-child internal node carrying the leaf's text and embedding, zero fidelity, no LLM call) only when it becomes a child of a branch-parent, keeping the parent's children homogeneous (Layer Invariant, ADR-0018 §1).
   d. **Natural sub-clustering** (ADR-0017 §7): any community larger than 7 — or any size — is recursively Leiden-sub-clustered while Leiden makes progress; when it stops, the community becomes one internal node. A community of 500 that Leiden splits into 3 → 3 children; a community of 500 that Leiden does not split → 1 node with 500 children (flat, but genuinely one category).
   e. Each community becomes **one internal node** (child_ids ascending; birth own_embedding = mean of members' own_embeddings; text empty) via a no-summarize `create_parent`. **No summarization happens in the loop** — each level's graph clusters over the level's *centroids* (ADR-0019), which the loop builds bottom-up as the mean of its children's centroids (leaves: centroid = own_embedding, since fidelity = 0).
3. **Convergence** (ADR-0017 §7): 1 community → that node is the root. More than 1 → ascend one level over the new parents' centroids. Degenerate last resort (community count stops decreasing or the level cap `kMaxLevels = 16`): a final root over all current nodes, appended as a single-element level — wide (many children) but honest, accepted and documented.
4. **Deferred global summarization pass** (ADR-0019): after the hierarchy is built, summarize bottom-up over the recorded levels (depth 1 .. root) via `summarize_draft` + `commit_summarize(SummarizeDpScope::Subtree)` — batched on a ThreadPool when a level has > 1 node and `max_concurrency > 1`, else serial (ADR-0015). The final root's Subtree-scope commit IS the canonical whole-tree fidelity DP, so no separate `compute_fidelity_loss` runs.
5. **Small inputs**: 0 leaves → empty tree persisted; 1 leaf → the leaf is the root; 2 or more leaves → one internal root over all leaves.
6. `compute_subtree_depths` over the whole tree; `store.save_tree`; return the moved Tree + root.

**Debated decisions:**

- **Exact kNN vs HNSW** (Q4f-1): v0 ships exact brute-force (deterministic, zero deps, correct at v0 scale). HNSW knobs (M=16, ef_construction=200, ef_search=50, k=32) remain the *documented scale-up contract* (ADR-0006 amendment) — swapping the builder is a behind-the-interface change.
- **Hand-rolled Leiden vs an external library** (Q4f-2): igraph/NetworKit are not installed; a self-contained deterministic implementation (ADR-0013) keeps the build reproducible. The first transcription had a subtle modularity-gain bug (weakly-bridged cliques merged at γ=1.0); a 24-check verifier caught it and the corrected math (self-loop-preserving aggregation, global m in refinement) is now pinned by tests.
- **Fanout — not capped** (Q4f-4, superseded by ADR-0017): the original arity cap (recursive Leiden first, similarity-greedy bisection as the guaranteed-progress fallback) was load-bearing only because the old cut descended into ALL of a not-capable node's children, multiplying context by arity (ADR-0004 §2b). Under heap retrieval only the highest-scoring children are popped, so a wide node is not a budget hazard and no bound is needed. Hierarchy is bounded by Leiden resolution and loss-driven regroup; flat is fine when genuinely one category.
- **Mean-of-members birth embeddings**: birth = mean of members' own_embeddings. Summarization is deferred to a single global pass after the hierarchy is built (ADR-0019), so the birth embedding is NOT immediately overwritten by a summarizer re-embed during the level loop — it seeds the centroid-based clustering, then the deferred pass replaces it with the draft's re-embed. Leaves with zero fidelity make level-1 summarizes clean children-only rewrites; higher levels exercise the anchor walk naturally.
- **Forest handling (implementation detail, superseded for the summarize pass):** in the old pipeline each new node was set_root'd *before* its own summarize because `summarize_subtree`'s whole-tree DP walked from `tree.root()`; the final root was set at convergence. Under ADR-0019 the deferred pass uses Subtree-scope commits (each parent is the root of its own disjoint subtree) and the final root is set at convergence before summarization, so the forest/root dance no longer constrains summarization — `create_parent` still calls `set_root` to keep the partial arena rooted during construction.

---

## 4. Adding knowledge — `insert_leaf` (slice 4b, ADR-0004 §3a, ADR-0018)

`insert_leaf(tree, embedder, store, assertion_text, InsertOptions{}) → InsertResult{new_node, affected_path}`:

1. Embed the assertion once.
2. **Empty tree** → auto-create an internal root whose birth embedding is the first leaf's embedding and whose text is the first assertion's text (honest zero fidelity at birth); the leaf attaches to it. Root-internal / leaves-leaf invariant holds from the first insert onward.
3. **Placement — pure greedy cosine Descent Rule (ADR-0018 §2, amended)**: from the root, at each branch-parent P descend into the internal child whose leaf-centroid is most aligned with the new fact:
   - `C_best = argmax_i cos(new_emb, emb(C_i) + fid(C_i))` (tie → lowest child_id);
   - repeat until P is a leaf-parent, then attach the new leaf directly under P. **No cohesion computation, no threshold, no stop rule, and NO creation of internal nodes at insert time** — branch creation is maintenance's sole authority (Leiden re-clustering). The old cohesion-based γ-fail (original ADR-0018 §2–§3) was removed after real-data verification fragmented the tree into singleton branches.
4. Attach the leaf (0/0 fidelity/loss), then recompute fidelity/loss along the affected path `[accepting_parent, ..., root]` bottom-up via the canonical Subtree-scope DP `core::compute_subtree_fidelity_loss` (ADR-0015; shares the ONE ADR-0003 recurrence — semantically incremental, not a node-count saving), then whole-tree `compute_subtree_depths`, then `store.save_tree`.

`insert_leaf` is **deterministic and conflict-blind**: it takes the host-prepared atomic fact and never resolves semantic conflicts. Conflicts are reconciled during maintenance (re-clustering/re-summarization in the RC4 machine) — the ADR-0004 §1b amendment moved that responsibility from insertion time to maintenance time.

**Debated decisions:**

- **Placement strategy** (4b Q1): global best attachment (embedding search over all leaves — expensive), shallow (root-only — poor fidelity), or top-down greedy descent. Chosen: **top-down greedy** (D1) — deterministic, cheap, and its mistakes are exactly what maintenance re-clustering corrects (misfiles are caught by the loss/fidelity signals).
- **Descent formula** (ADR-0018 §2): the old marginal-drift comparison (`delta_attach`/`delta_descend` via `marginal_attach_norm`) was directionless and suffered an O(1/n) dilution pathology — a leaf perfectly fitting a small niche cluster under a large root stopped at the root. Replaced by the absolute-space cosine rule over `emb + fid` (the same quantity the retrieval capability score's directional term uses).
- **Stop rule** (S1 → γ → none, ADR-0018 §2 amended): the cohesion-based γ stop rule (descend only while some child is strictly closer than the children's cohesion; γ-fail created a new internal node) was removed after real-data verification: it fired constantly (a single-child branch-parent has cohesion 1.0) and fragmented the tree into 18–30 singleton branches on a 30-insert replay. Insert is now pure greedy descent to a leaf-parent; maintenance is the sole structure authority.
- **Propagation depth** (Q15): uncapped to the root (PD1). The adRAP-style cap of ~5 levels was for LLM-bound re-summarization; the fidelity arithmetic is ~4K float ops per insert at d_emb=384 — capping it to save arithmetic is a bad trade, and the root is the most signal-bearing node in the cover.
- **Propagation scope** (ADR-0018 §7): whole-tree recompute → path-local recompute along the affected chain, reusing the canonical Subtree-scope DP (ADR-0015) — still ONE copy of the ADR-0003 recurrence, no maintain-side duplicate.
- **Node model** (ADR-0009, above): own_embedding-only makes propagation pure arithmetic.

---

## 5. Maintaining the tree — the RC4 state machine (slice 4d, ADR-0005 §4 amendment)

Maintenance is the AI-maintainer's job: re-summarize and, when summaries cannot fix the tree, re-shape it. The governing insight (from 4d grilling):

> **A node cannot fix its own leaf-set fit — its parent can.** If P cannot be re-summarized to represent its leaves (RC2 fails twice), the leaf set is a bad fit for P; re-shaping *inside* P is futile. If C_k's loss is anomalous (RC3), the mess is C_k's whole subtree; regrouping must target C_k's *children*, not insert nodes between P and C_k.

**Superseded by ADR-0021 (2026-08-23):** the RC4 machinery below — §5.2's three triggers (depth anomaly → flatten, RC3 → regroup, RC2 escalation), §5.3 Flatten, §5.4 Regroup's local depth-2 slice, and §5.5's cadence — is the historical maintenance workflow. Maintenance is now the **event-driven component rebuild** of §5.6: the tree must converge to what `build_tree` (§3) would produce for the same leaf multiset. The historical text is retained; the loss leg of `needs_maintenance` (§5.1) still drives structure (now the component traversal), while the fidelity leg now routes to the whole-tree re-summarization leg (§5.6 phase 3).

### 5.1 Attention gate — `needs_maintenance`

A node P is processed iff `per_level_loss(P) > λ_l·loss_baseline` OR `‖fidelity(P)‖ > λ_f·fidelity_baseline` (λ_l = λ_f = 2.0 unitless placeholders, auto-scaled by the baselines — refreshed from clean states: at the end of full builds and after component rebuilds, ADR-0006). The same predicate drives `due_for_maintenance` and the threshold-triggered early sweep. *(ADR-0021: the gate stays, but the two legs now route to different actions — the loss leg selects rebuild components, the fidelity leg selects re-summarization targets. **2026-08-23 (user decision):** the `needs_maintenance` and `due_for_maintenance` **functions are removed**; the gate's two predicates are now evaluated **inline** by the structural scan (§5.6) and the fidelity re-summarization pass rather than through a shared function — the threshold concept (ADR-0006 §3) is unchanged.)*

### 5.2 Three triggers, one structural action per call, no recursion

1. **Depth anomaly** — a child C_k with `subtree_depth(C_k) > median(sibling depths) + Δ` (Δ = 1; breacher = max depth, tie → lowest id): **flatten** — promote exactly ONE node (C_k's deepest grandchild) up to P. Skipped when C_k has fewer than 2 children (stranding guard — the arena has no node deletion).
2. **RC3 sibling anomaly / flag** — a child C_k with `per_level_loss(C_k) > 3 × median(sibling per-level losses)` (local sibling median, not global baseline) or present in the sweep's flagged set: **regroup** C_k's children.
3. **RC2 re-summary floor** — only when no structural trigger fired: two summarize attempts against `re_summary_floor(P) = 1.5 × median(‖fidelity(C_i)‖ over children)`; a truncated draft counts as a failed attempt; both fail → `restructure_needed = true`, percolating up the sweep.

### 5.3 Flatten

Promote the deepest grandchild of the breaching child to P (removed from its parent, appended to P's children), then re-summarize C_k and P bottom-up, refresh depths. Result flag: `flattened`.

### 5.4 Regroup

Target: C_k's children S (a local depth-2 slice: P + children + grandchildren — never the full leaf set). If |S| ≥ 5 (k_min): the same deterministic Leiden-based helper re-clusters S, materialized uniformly under C_k — no re-purpose shape, no P-insertion — so C_k.child_ids becomes [singleton members + new group node ids] in helper order and P is never touched (its summary stays valid). If |S| < 5: the LLM clusters S with a strict grammar (`Group <n>: <id>; <id>; ...` — exactly-once membership, numbers 1..G, temperature 0, a soft ≤ 512-token ask in the prompt — no wire max_tokens, ADR-0011 amendment — one internal retry then a caught error → deferred, tree untouched). Both paths short-circuit on all-singletons or one-group-holds-all (no change). LLM-path materialization: the FIRST non-singleton group re-purposes C_k itself (C_k = first group ∪ singletons, singleton relative order preserved); every OTHER non-singleton group becomes a NEW internal sibling under P (mean-of-members birth embedding). Then summarize bottom-up (new nodes → C_k → P; the deterministic path skips P) + depth refresh. Result flag: `regrouped`.

**Debated decisions:**

- **Scope** (4d Q4): full-leaf processing vs a local depth-2 slice. Chosen: depth-2 (cheap; combined with insert_leaf it can express every tree shape; balance as trend).
- **Flatten promotes exactly one node** (4d Q5): vs "re-balance the whole subtree" — the arena has no deletion, so the minimal shape-changing move is promoting one grandchild; deeper mess is a full-rebuild candidate (4f machinery), out of re_cluster scope.
- **Flag percolation** (RC2): a node whose own RC2 fails sets `restructure_needed`; the sweep carries a sweep-local flagged set; a parent processes iff it passes the gate OR any child was flagged — because a parent's loss-vs-siblings comparison is not guaranteed to fire when one child is a bad fit.
- **Triggers are metric-based, not judgement-based** (ADR-0005 §4): no "AI maintainer intuition" in the trigger path — every trigger is a formula.

### 5.5 The sweep and the passes (slice 4e, ADR-0004 §4e amendment)

- `maintenance_sweep(tree, embedder, llm, opts, cal)`: post-order walk, pre-recursion children snapshot, process iff gate OR flagged child, leaves skipped, no persistence.
- `refresh_baselines(tree, store, cal)`: internal-nodes-only walk, lower-middle medians of per-level loss and ‖fidelity‖ → `loss_baseline` / `fidelity_baseline`, persisted to the calibration table. Runs at the end of full clean-tree builds and after a component rebuild in `run_maintenance_pass` Phase 4 — only when `components_rebuilt > 0`. It no longer runs after `insert_leaf`, at pass start, or in `trigger_maintain` (the pass gates on the stored clean-state baselines — the gate must not recompute its own reference before measuring). Empty tree or no internal nodes → skip the write and return cal unchanged.
- `due_for_maintenance(tree, cal, opts)`: the gate-passing internal nodes, ascending — the host's probe. *(2026-08-23: removed — see §5.1; the gate predicate is now evaluated inline by the component scan.)*
- `run_maintenance_pass(tree, embedder, llm, store, cal, opts)`: its own post-order pass mirroring the sweep; **per-node error isolation** — only std::runtime_error is caught per node (++errors, continue); logic_error/out_of_range propagate; failed nodes are not flagged (retried next pass); one `save_tree` at the end.
- `trigger_maintain`: run_maintenance_pass against the current stored calibration (no pre-pass refresh — the gates run against the stable clean-state baselines).
- **Host-owned scheduling** (4e Q1): the library exposes pure functions; NO background threads in libs. The host owns the cadence.

**Debated decisions:**

- **Trigger model** (Q14): event-driven synchronous (blows chat latency — rejected), event-driven batched, periodic-only, or hybrid. Chosen: **M4 hybrid** — synchronous cheap insertion (placement + DP propagation, pure arithmetic, no LLM) + periodic/asynchronous expensive maintenance (re-summarization, re-clustering). Re-summarization fires on a dual trigger: periodic (5-min LLM pass) OR threshold (‖fidelity‖/loss breach, detected automatically as leaves insert). *(Superseded by ADR-0021: the periodic 5-min leg is gone — the workflow is event-driven per-mutation with a queue, and the staleness check is the only periodic component. The dual-trigger threshold leg is replaced by the churn counter + divergence probe of ADR-0021 §2.)*
- **Cadence** (Q22, TP4 — superseded by ADR-0021): clean-state baseline refresh (at the end of full builds and after component rebuilds; no LLM — the two medians) + maintenance LLM pass every 5 minutes (host-driven). Latency irrelevant (maintenance is offline). *(ADR-0021: no routine 5-min pass — a pass runs only when the mutation queue needs draining or the staleness check fires: `last_mutation_at > last_maintained_at` → run a pass. The staleness check is specified but not yet wired — see §5.6.)*
- **Error isolation** (4e Q4, F2): one bad node (e.g. transient LLM failure) must not abort the whole pass; a logic_error is corruption and must surface.

### 5.6 Event-driven component-rebuild maintenance (ADR-0021)

The redesigned workflow replaces the RC4 structural machinery (§5.2–§5.5) with a **component rebuild** that converges the tree to the shape `build_tree` (§3) would produce for the same leaf multiset. It is event-driven, strictly per-mutation, and the maintainer runs as a **separate process**.

**The queue/drain protocol.** On mutation arrival the server checks the maintainer: idle → apply (poll the store version, reload tree + baselines, mutate, persist) and signal; busy → queue the mutation (do NOT apply). The maintainer runs a **drain loop** — passes until the queue is empty. The drain loop is the debouncer: bursts of mutations coalesce into one drain cycle, and each mutation is applied exactly once (immediately or via the queue).

**The pass.** Each drain pass:

1. No `refresh_baselines` at pass start — the pass gates on the stored clean-state baselines (the calibration-in).
2. **Structural phase (top-down, LLM-free).** For each lossy node P (topmost-first, not yet claimed by a component), traverse P's subtree: a lossy node (`per_level_loss(P) > λ_l·loss_baseline`) joins the component and the traversal continues; a 1-child internal is transparent (a Layer-Invariant wrapper only — ADR-0020) and passed through; a leaf or a healthy ≥ 2-child internal is an **endpoint**, preserved as-is. A component with ≥ 5 endpoints is rebuilt with the shared **`cluster_hierarchy` primitive** (Decision 9 — the build_tree multi-level loop extracted from `build_tree` into a reusable primitive, so build and rebuild agree by construction): the endpoints are the atomic vertices, their centroids the features — `knn_graph(centroids, k=min(32, n−1))` → `leiden_communities(γ)` → `natural_subcluster` → materialize each community ≥ 2 as an internal node (mean own_embeddings, mean centroids, text "") → carry singletons forward → repeat until one node remains. **P is the root of the rebuilt hierarchy**: P adopts the primitive root's `child_ids` and `own_embedding`, and the primitive root becomes a **dead (unreferenced) node** left in the append-only arena (the splice-P-away rule is retired — P is never spliced away, and the tree root is never rewritten). Leaf endpoints that become children of a branch-parent are wrapped (Layer Invariant, ADR-0018 §1). A component with fewer than 5 endpoints is skipped and retried on the next event.
3. **Summarization phase (bottom-up, LLM-bound).** Summarize the new internal nodes and P (its children changed), then run the **whole-tree fidelity re-summarization**: a whole-tree `core::compute_fidelity_loss(tree, d_emb)` FIRST (so the pass gates on FRESH fidelity — a stale ancestor whose children changed is caught, never skipped because its stored fidelity is stale), then a bottom-up pass that re-summarizes every internal node whose **fidelity leg fires** — `‖fidelity(P)‖ > λ_f · fidelity_baseline` (the fidelity leg of `needs_maintenance`, ADR-0006 §3). This is the fidelity-leg-only trigger: the RC2 floor rule (`1.5 × median(‖fidelity(C_i)‖)`, ADR-0006 §3c) is no longer the driver (ADR-0021 Decision 7 amendment). There is no RC2-style escalation into a structural action — structure is owned by the loss leg — so a node whose fidelity cannot be driven below the threshold is re-summarized every pass (accepted no-escalation thrashing). Only the target node's summary text is rewritten; the whole-tree leg recomputes every ancestor's fidelity (the DP).
4. `refresh_baselines` — only after a component was rebuilt (`components_rebuilt > 0`); a re-summarization-only pass does not refresh.

**Trigger.** The routine 5-minute pass is removed. The workflow is event-driven per-mutation; a **staleness check** is the *specified* recovery guarantee — on startup and periodically (a cheap, LLM-free check), a pass runs whenever `last_mutation_at > last_maintained_at`. *As of the async-worker implementation (2026-08-23), the staleness check is **specified but not yet wired** — the per-mutation trigger is implemented, while the startup/periodic check needs store timestamp tracking and is deferred (ADR-0021 Open items).* The churn counter (inserts since the last rebuild) and the divergence probe (the tree has drifted from a Leiden-buildable shape) drive the automatic triggers in the host cadence; their exact thresholds are open (ADR-0021 Open items). Safety rails: cost caps (max LLM calls per pass; minimum interval between full rebuilds) and build-then-swap atomicity (the rebuild materializes the complete new hierarchy before P adopts it as root).

**Acceptance.** After the workflow converges, the rebuilt region is **leaf-mass-aware and balanced above the endpoint roots**, with endpoint subtrees reproduced exactly (ADR-0022). The original ADR-0021 acceptance claim — that the rebuilt partition equals a fresh `build_tree` over the same leaf multiset — is **retired**: with endpoints frozen, a rebuild cannot equal a full leaf rebuild exactly. The rebuild and build still share the same clustering loop primitive (extracted from `build_tree`; `leiden.hpp` unchanged) and the same endpoint/wrapper/root-adoption rules (the splice-P-away rule is retired).

**Constrained full-dissolution rebuild (ADR-0022, 2026-08-24).** The v0 limitation — endpoints atomic, balanced by endpoint count not leaf count — is resolved. `cluster_hierarchy` is now **endpoint-aware**: when a component's members include internal nodes (endpoint roots), it dissolves them to their leaves and runs the normal build loop over the dissolved leaf set (`levels[0]` = the dissolved leaves). Each endpoint subtree is **reproduced exactly** — a new arena node inherits the original's summary and fidelity, the original becomes dead — forced through Leiden's `forced_groups` (must-link) channel, so neither `leiden_communities` nor `natural_subcluster` can split or merge an endpoint's members. Reproduced nodes carry their subtree's internal cohesion forward as a self-loop weight (`carried_self_w`, via `forced_self_weights`), making a heavy cohesive endpoint resist merging into a light cluster — **leaf-mass-awareness**. Reproduced nodes are excluded from `levels`, so they are never re-summarized (no LLM calls); only Leiden-created parents above the endpoint roots are summarized. The loop runs for at least the maximum endpoint-subtree height (dynamic cap `max_height + kMaxLevels`), and the degenerate `no_progress` guard is gated on `level >= max_height` so it cannot fire during reproduction. Emerged endpoint roots participate in Leiden immediately, carrying their cohesion. The all-leaf path is bit-identical to the old behavior; a single-endpoint component makes the endpoint the root and replaces P as-is (user-accepted). Computation at level 1 is kNN over the full leaf set — the same cost as a full leaf rebuild. **Adaptive cut** (recursive endpoint dissolution) remains future work (ADR-0022 Open items; future-work.md).

**Debated decisions:**

- **The structural phase is LLM-free** (ADR-0021 Decisions 1, 6, 12): every rebuild uses the build recipe; the LLM-facilitated path (`k_min`) is removed — a sub-floor component is skipped and retried, never LLM-clustered.
- **Component membership is the loss leg only** (ADR-0021 Decision 5): fidelity anomalies drive the re-summarization leg, not rebuilds — rebuilds run only on structurally lossy regions.
- **Rebuild is the build loop, not a bare Leiden call** (ADR-0021 Decision 9): the multi-level loop (including singleton carry-forward and wrappers) is what makes the rebuild converge to the build shape.

**Implementation notes (Phases 1–5, landed):** the structural phase is `find_components` + `rebuild_component` (`libs/maintain/include/setr/maintain/component_rebuild.hpp`) — a loss-leg-only scan (topmost-first; a 1-child internal is transparent; a leaf or healthy ≥ 2-child internal is an endpoint preserved as-is; `min_component_size` = 5 floor, ADR-0021 Decisions 5/10/12) feeding one rebuild per component. The shared build loop is `cluster_hierarchy` (extracted from `build_tree`), so build and rebuild agree by construction. The fidelity leg is `re_summarize_fidelity_pass`, gated by a whole-tree `core::compute_fidelity_loss` (fidelity-leg-only trigger; `libs/maintain/include/setr/maintain/maintenance_pass.hpp`). `run_maintenance_pass` is the 4-phase drain pass; `MaintainPassResult` = `{nodes_processed, components_found, components_rebuilt, components_skipped, nodes_re_summarized, errors}`. The RC4 machinery (flatten/regroup/LLM-cluster, the RC2 floor, `restructure_pending`) is deleted. *(2026-08-23 (user decision): the `needs_maintenance` and `due_for_maintenance` functions are removed with the rest of that surface; the gate predicates are now evaluated inline — §5.1 and ADR-0021 Consequence 7.)*

---

## 6. Querying — `retrieve` (slices 1+3; ADR-0005 §5, ADR-0007 Decision 7)

```cpp
retrieve(tree, embedder, cal, prompt, max_tokens, tau) → TreeCover
assemble_context(cover, max_tokens) → std::string
```

1. **Embed the prompt exactly once** (in-process embedder, L1 topology; ~10ms Release). Fail-fast on empty prompt / empty embedding / dimension mismatch.
2. **Capability evaluation per (parent, child)** (ADR-0003 §5, ADR-0006 §1, ADR-0017 §3):
   `capability(P, C_i, q) = dot(q_unit, emb(C_i) + fid(C_i) − emb(P)) + β · per_level_loss(P) / loss_baseline`
   - `q_unit` = L2-normalized prompt embedding; `emb(P)`/`emb(C_i)` = the stored own embeddings; `fid(C_i)` = the child's stored drift; `per_level_loss(P) = loss(P) / (subtree_depth(P) + 1)` = the parent's scalar subtree deviation normalized per level (use-time form of the DP loss, ADR-0006 §1) — the per-parent "expand here" pressure, constant across P's children; `loss_baseline` = median per-level loss over internal nodes from the last clean-state refresh (a full build or a component rebuild).
   - The per-child directional term `emb(C_i) + fid(C_i) − emb(P)` is exactly the i-th summand of `fidelity(P) = mean_i [emb(C_i) + fid(C_i) − emb(P)]` (emb(P) is constant across i and factors out of the mean). So the old per-parent signal `dot(q_unit, fidelity(P))` was the MEAN of the per-child directional terms; the per-child form picks the specific child the prompt's direction cares about. It reuses only stored quantities (emb(P), emb(C_i), fid(C_i), loss(P), subtree_depth(P)) — no new DP, no new storage.
   - The loss term degrades to 0 when `loss_baseline == 0` (zero-baseline guard — no NaN/inf ever).
   - β (unit-free, loss-normalized — needs re-tuning for the per-child scale) and τ (an OPTIONAL per-child quality floor, default off) are the empirical placeholders; α₁ (ε ratio) is the third (ADR-0006, ADR-0017 §9).
3. **Tree-cover traversal — one global best-first heap** (ADR-0017 §2): select the root first and push its children. Each step: pop the child with the highest `capability(P, C_i, q)` — the direction in which its parent is least capable — select it, push its children (if internal), and run carry-compaction. Stop when the budget is exhausted (§4) or the best remaining heap child scores below the optional quality floor τ.
4. **Carry model** (ADR-0017 §4): the selected set is always a connected component from the root. A node is **carried** iff all its children are selected (derived, not a mutation); carried nodes stay SELECTED (keeping the component) but are HIDDEN from output — the final result (Tree Cover) is `selected \ carried`. **Pre-commit budget check with a carry-aware delta**: pop C_i → compute `delta = tokens(C_i) − (P newly carried ? tokens(P) : 0)` → if `result_tokens + delta ≤ max_tokens`, commit (select C_i; carry P if applicable; push C_i's children if internal) → else discard C_i. No mutation to undo — and because C_i is a child of exactly one node, selecting it can newly carry at most ONE node (P), so there is NO cascade. `max_tokens == 0` → empty cover; empty tree → empty cover; root overflow → `{root}`.
5. **assemble_context**: depth-indented lines in tree order (DFS from root), skipping carried nodes, with a fail-fast guard — a multi-node cover whose token_count exceeds the budget is corrupt (only the degenerate single-root case may exceed).

**Debated decisions:**

- **Capability definition** (Q4): chosen (B3) — RUMS-style conditional mutual information framing: a node is capable when using its summary produces responses that do not materially differ from using its full subtree leaves, `I(response; leaves | summary, prompt) < τ`.
- **Capability predictor** (Q3/Q5/Q8): full RUMS-style offline distillation (a learned classifier) vs a deterministic geometric score. **Chosen for v0: the geometric score — no training data, sub-ms, embedder-only.** Distillation is abandoned for v0/v1 (label pipeline cost, retraining churn, and RUMS's own Pearson ~0.39 utility ceiling) and is a future upgrade slot only. The cover-at-least-once invariant and the heap's selective expansion bound the cost of a wrong score: a wrongly high-scoring child wastes budget on a stale summary; a wrongly low-scoring child simply is not popped — nothing is silently dropped.
- **Prompt-conditioned vs prompt-agnostic fidelity** (Q5): chosen prompt-agnostic fidelity (computed at build time) + live prompt-relevance gate at query time — the only shape that fits the 1000ms budget (ADR-0002 §6: no target-LLM calls online).
- **Retrieval shape** (Q2): tree cover vs RAPTOR's collapsed retrieval vs beam-k descent — see section 1.
- **Budget mechanics** (budget-fix iteration, superseded by the carry model — ADR-0017 §4): the first fix (collapse to the shallowest fitting ancestor, wiping earlier sibling selections) orphaned leaves; the reviewer's common-ancestor framing was over-engineered; and rollback itself was eventually replaced by the pre-commit carry-aware check — no mutation to undo, no cascade, correct exactly because the Parent-Summary Size Constraint makes carrying always a strict-or-equal saving. (A partial-coverage carry and a soft target were both considered and rejected — ADR-0017 §6/Considered Options.)
- **Caching** (Q7): none in v0 — the query path is < 100ms; caching is a wrapper-layer concern.
- **Latency profile** (Q17, ADR-0005 §5): P50 ≤ 100ms, P99 ≤ 1000ms, hard cap 1000ms. Budget math: ~10ms embed + < 0.1ms per capability eval + < 1ms assembly — the embedder dominates, the traversal is arithmetic.

---

## 7. Summarization — the offset-aware summarizer (slice 4c; ADR-0005 §3, ADR-0012)

The summarizer produces parent summaries that **counter known drift**: it is told, for each child, which concrete facts the child's summary under-represents.

**Anchor search ((Fb″))**: for each child C with `‖fidelity(C)‖ ≥ ε` (ε = α₁ · fidelity_baseline, α₁ empirical), rank C's CHILDREN X — leaves and internal children alike, no eligibility filter — by `cos(emb(X), fidelity(C))`: the RAW summary embedding of X, the exact artifact whose text is injected as the anchor. Scoring by the injected summary removes the score/inject mismatch of the old corrected-position design (which ranked by `emb(X)+fidelity(X)` but injected `X.text`) and makes the α-gate redundant. Take the top `k_anchor = 3` as anchors.

**Prompt template**: a system message with five rules — (1) cover every child; nothing any child states may be omitted; (2) for any child with anchors, account for the anchored content (the soft bias-counter, T2); (3) representative rewrite, not verbatim restatement; (4) invent no facts; (5) length ≤ B tokens, where B = output_budget = min(M, cap). The user message carries `Child <n>: <text>` lines, `Anchors for child <n>: t1; t2; t3` blocks, and the budget line `children total ≈ M tokens; your summary must be ≤ B tokens` — the context clause describes the SOURCE size (M, the children text actually sent — the truncated total M_sent when the inputs are hard-truncated to fit the LLM context window, ADR-0017 §8; raw otherwise); the requirement clause states the EFFECTIVE budget, the same figure system rule 5 asks for, so the prompt is self-consistent (byte-identical to the pre-cap wording when the cap is off or non-binding: B = M). The (E4) enforcement keys to M (M_sent under truncation), never to B.

**Delivery contract (ADR-0012)**: temperature 0.0; the client NEVER sends `max_tokens` on the wire (ADR-0011 amendment — the body is `{model, messages, temperature}`), so thinking (`reasoning_content`) is unbounded and never counted and the endpoint always returns a complete answer. `content` is the ONLY summary source — `reasoning_content` is captured by the client for wire fidelity and diagnostics (ADR-0011 amendment) but is NEVER used as summary text; blank content triggers ONE retry with a byte-IDENTICAL request (same messages, no bound to raise); E4 size enforcement keys to M (the truncated total M_sent when truncation fired — the children text actually sent): soft ask in the prompt → ONE corrective re-prompt naming the concrete token count (appended as `[assistant(first_draft), user(reminder)]` so the `[system, user]` prefix is byte-identical to call1 — prompt-cache friendly) → hard-truncate floor (character limit 4m+3, cut at the last whitespace/.!? boundary, no ellipsis; an over-M retry text truncates directly). Never over-budget; bounded at ≤ 2 LLM calls; a residual empty draft after both calls commits without throwing (no fail-loud); `SummarizeResult{truncated}` feeds the RC2 diagnostics. Mutation discipline: draft embedded before any mutation; whole-tree DP on success; no partial mutation on throw. An optional soft OUTPUT cap (`SummarizeOptions::summary_token_cap`, ship default 100 via `kDefaultSummaryTokenCap`) is an ASK ONLY — when engaged (cap > 0 and < M) it shapes system rule 5 and the budget line's requirement clause (B = min(M, cap)), but never keys the E4 comparison, the correction line, or the 4·M+3 floor; the budget line's context clause keeps M (ADR-0012 amendments). Children are sent FULL unless their total tokens exceed the target LLM's context window, in which case the inputs are hard-truncated to fit and M becomes the truncated total M_sent at every site that keys to M — the Parent-Summary Size Constraint, the budget line's context clause, and the E4 hard-truncate floor (ADR-0017 §8). The order in which children texts are sent (and thus which get truncated) is child creation order; proportional allocation is future work.

**Debated decisions:**

- **What goes in the prompt** (4c Q1, C1): children summaries + ε-gated anchors ONLY; leaves never dumped wholesale. The anchor walk replaces the earlier idea of PCA directions (abandoned with ADR-0001) and of vocab-anchored phrase matching (external-vocab dependency) — the subtree walk + zero-fidelity-leaf fallback produce concrete content with no external anchor vocabulary (the α-gate was removed with the children-only anchor search).
- **Bias counter** (4c Q2): (T1) strict must-re-cover instruction (brittle on sibling overlap) vs (T2) soft bias-counter dedupe. Chosen: (T2) for v0, with (T1)/(T3) as a future empirical fallback.
- **When it runs**: always, with a uniform template (even zero-fidelity children produce anchor-free prompts) — one code path, no special cases.

---

## 8. The calibration pool (ADR-0006, fully specified)

| Parameter | Role | Status |
| --- | --- | --- |
| `loss_baseline` | median per-level loss over internal nodes | auto-computed, refreshed at the end of full builds and after component rebuilds (clean-state refresh) |
| `fidelity_baseline` | median ‖fidelity‖ over internal nodes | auto-computed, refreshed at the end of full builds and after component rebuilds (clean-state refresh) |
| `τ` | optional per-child quality floor (default off) | empirical placeholder (tuning pass on a real KB) |
| `β` | loss-vs-direction weight (loss-normalized, unit-free) | empirical placeholder — needs re-tuning for the per-child scale |
| `α₁` | ε ratio for the anchor gate | empirical placeholder |
| `λ_l`, `λ_f` | maintenance gate multiples (2.0) | fixed default |
| `ε = α₁·fidelity_baseline` | per-child anchor floor | derived |

| `k_anchor` | anchors per child (3) | locked |
| anomaly-multiplier (3×) | RC3 sibling anomaly | locked (local sibling median) |
| N = 2 | RC2 re-summary attempts | historical — the RC2 escalation is retired (ADR-0021) |
| k_min = 5 | Leiden→LLM clustering threshold | REMOVED by ADR-0021 (the LLM-facilitated path is gone; sub-floor components skip + retry) |
| fidelity-leg-only trigger = ‖fidelity‖ > λ_f·fidelity_baseline | whole-tree re-summarization driver (ADR-0021 Decision 7 amendment) | fixed — the fidelity leg of the maintenance gate |
| re_summary_floor = 1.5×median | RC2 floor — historical: superseded as the fidelity-leg driver by ADR-0021 (2026-08-23); the driver is now the fidelity-leg-only trigger above | historical |
| Δ = 1 | depth-anomaly slack | historical (flatten superseded by ADR-0021) |
| T_period 5min | routine maintenance LLM pass | REMOVED by ADR-0021 — no routine pass; event-driven per-mutation with queue; staleness check (`last_mutation_at > last_maintained_at`) is the recovery trigger (specified, wiring deferred — see §5.6) |
| component floor = 5 endpoints | min endpoints for a component rebuild (ADR-0021) | per-deployment config (SETR_CONFIG) |
| resolution 1.0 | Leiden ship default (per-deployment config) | locked (HC2) |
| k = 32 | kNN neighbors | locked |

Only τ, β, α₁ need empirical tuning once the system runs on a real knowledge base; everything else ships at a defensible default or auto-adapts via the clean-state refresh. **Scale-adaptivity discipline (automatic):** no absolute-scale constants tied to one embedder — gates reference the two auto baselines, and the fixed multipliers are unitless.

---

## 9. Invariants recap

1. **Cover-at-least-once**: every leaf is covered at least once in every non-empty tree cover (valid even under budget exhaustion via the carry model). It is NOT an antichain — an ancestor and its descendant coexist during partial expansion (layered detail is intentional, ADR-0017 §1).
2. **Parent-Summary Size Constraint**: `estimate_tokens(summary(P)) ≤ Σ estimate_tokens(child_i.text)` — mechanically enforced (ADR-0012); the hierarchy is budget-monotone.
3. **Online invariant**: the target LLM is never invoked at query time (ADR-0002 §6) — enforced structurally by the dependency-free core / offline maintain seam (ADR-0007).
4. **No arity cap**: fanout is unbounded but naturally bounded — hierarchy emerges from data similarity (Leiden resolution) and deepens reactively when flatness is proven lossy (loss-driven regroup). Under heap retrieval a wide node is not a budget hazard (only the highest-scoring children are popped), so no hard bound is needed; flat is fine when genuinely one category (ADR-0017 §7).
5. **Determinism**: identical inputs (leaves, embedder, deterministic drafts) → identical trees; identical (tree, prompt) → identical cover — heap ties break `(score desc, child_id asc)` (ADR-0017 §10).
6. **Latency**: query path P50 ≤ 100ms, P99 ≤ 1000ms, hard cap 1000ms.
7. **No partial mutation**: any throwing maintenance operation leaves the tree untouched.

---

## 10. Decision index

| Topic | ADR |
| --- | --- |
| Fidelity formulation (superseded PCA) | 0001 |
| Capability decision — semantic embedding approach | 0002 |
| Fidelity restate — ambient vector, loss scalar, capability score | 0003 |
| Leaf granularity, clustering (TC7), maintenance model (M4) | 0004 |
| Maintenance state machine (RC4), offset-aware template, latency budget | 0005 |
| v0 calibration lockdown | 0006 |
| Module structure and library topology (incl. SETree rename) | 0007 |
| Embedder stack — all-MiniLM-L6-v2, WordPiece, CPU ONNX | 0008 |
| Node model — own-embedding, whole-tree DP | 0009 |
| Persistence format — SQLite replace-all, LE blobs | 0010 |
| TargetLLM client contract | 0011 |
| Summarizer delivery contract (E4) | 0012 |
| Leiden community detection contract | 0013 |
| Initial build orchestration (build_tree) | 0014 |
| Concurrent summarization (per-level LLM batches) | 0015 |
| Hard arity cap removal — tree cover, heap retrieval, carry model | 0017 |
| Layer invariant and absolute-space descent for insert | 0018 |
| Centroid-based clustering + deferred global summarization | 0019 |

Glossary: CONTEXT.md.
