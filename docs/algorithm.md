# SETree — The Algorithm, Top to Bottom

**Product:** SETree (Selective Expansion Tree). **Code slug:** `setr`.
**Companion docs:** CONTEXT.md (glossary), docs/adr/0001–0023 (decisions), architecture.md (modules).

This document states the SETree algorithm end to end. At every point where the design had genuine room for debate — where a reasonable person could have chosen differently — the alternatives considered are recorded next to the choice that shipped. Decisions that were automatic (forced by a constraint) are marked *automatic*. **ADR-0023 retires `loss_baseline`/`refresh_baselines`/`save_calibration_baselines`; capability is `β·per_level_loss` raw and `PerLevelHierarchyState` is the persisted HIT oracle.**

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

- **Fidelity** — a single ambient embedding-vector of dimension `d_emb` (the embedder's ambient dimensionality, fixed across all nodes). It is the node's directional drift from its children's unit consensus: `fidelity(P) = m̂(P) − emb(P)`. Zero fidelity ⇒ the summary direction perfectly represents its leaves (the summary embedding is unit and collinear with the children's consensus). Fidelity is *always* "directional drift from the consensus"; the parent-vs-children comparison in the DP below is only the computational trick for computing that without scanning leaves.
- **Additive DP** (computed at maintenance time, propagated to the root):
  `m(P) = mean_i (emb(child_i.own_embedding) + fidelity(child_i))`  (each child's `emb+fid = m̂` is its unit consensus)
  `m̂(P) = 0 vector if ||m(P)|| < 1e-6, else m(P)/||m(P)||`
  `fidelity(P) = m̂(P) − emb(P.own_embedding)`
  `loss(P) = ||fidelity(P)|| + max(0, 1 − ||m(P)||) + mean_i loss(child_i)`
  Leaves: fidelity = 0 vector, loss = 0 (a leaf is its own representative).
- **Loss** — a non-negative scalar catching what the fidelity vector alone cannot: the pathological symmetric-centroid failure mode, where leaf drifts cancel out (loves-X / hates-X / loves-Y / hates-Y) but total information loss is large. `loss(P) = ||fidelity(P)|| + max(0, 1 − ||m(P)||) + mean_i loss(child_i)` — the `max(0, 1 − ‖m(P)‖)` term is the explicit per-level angular dispersion of the children's consensuses — is monotone in subtree deviation and additive through the DP.

**Debated:** whether fidelity alone suffices. Chosen: fidelity vector + loss scalar (the (E) option) — the scalar is the safety net for cancellation; the vector carries direction.

**Update strategy (ADR-0009, amended by ADR-0018 §7):** after every shape/content change, fidelity/loss are recomputed with the canonical recurrence — build and maintenance recompute the WHOLE tree via `core::compute_fidelity_loss(tree, d_emb)`, while insert recomputes only the affected path via the canonical Subtree-scope DP `core::compute_subtree_fidelity_loss(tree, id, d_emb)` (ADR-0015) — still ONE copy of the recurrence, no maintain-side duplicate. **Debated:** whole-tree vs path-local recompute. Chosen: whole-tree for build/maintain — a path-local recompute would be a second implementation of the same math (divergence risk); O(|tree|·d_emb) is negligible offline (never on the query path). Insert switched to path-local (ADR-0018 §7) because the Subtree-scope DP already shares the canonical recurrence — semantically incremental (only the affected chain is guaranteed fresh), not a node-count saving.

### 2.5 subtree_depth (ADR-0009, 4d)

`subtree_depth` = max root-to-leaf path below the node (leaf 0, internal 1 + max over children), set at node creation (1 + max child depth; wrappers and the born root of an empty-tree insert are 1) — no whole-tree depth pass runs in the maintenance path. It is the maintainer's balance signal: **balance is a trend, not a hard invariant** (ADR-0005 §4 amendment).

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
   e. Each community becomes **one internal node** (child_ids ascending; birth own_embedding = mean of members' own_embeddings; text empty) via a no-summarize `create_parent`. **No summarization happens in the loop** — each level's graph clusters over the level's *centroids* (ADR-0019), which the loop builds bottom-up as the mean of its children's centroids (leaves: centroid = own_embedding, since fidelity = 0); at birth fidelity is still 0, so the loop's centroids are raw means of members' own_embeddings — after the deferred DP, emb+fid is the unit consensus m̂(P), not the raw mean (see §2.4).
3. **Convergence** (ADR-0017 §7): 1 community → that node is the root. More than 1 → ascend one level over the new parents' centroids. Degenerate last resort (community count stops decreasing or the level cap `kMaxLevels = 16`): a final root over all current nodes, appended as a single-element level — wide (many children) but honest, accepted and documented.
4. **Deferred global summarization pass** (ADR-0019): after the hierarchy is built, summarize bottom-up over the recorded levels (depth 1 .. root) via `summarize_draft` + `commit_summarize(SummarizeDpScope::Subtree)` — batched on a ThreadPool when a level has > 1 node and `max_concurrency > 1`, else serial (ADR-0015). The final root's Subtree-scope commit IS the canonical whole-tree fidelity DP, so no separate `compute_fidelity_loss` runs.
5. **Small inputs**: 0 leaves → empty tree persisted; 1 leaf → the leaf is the root; 2 or more leaves → one internal root over all leaves.
6. `store.save_tree`; return the moved Tree + root (`subtree_depth` was set at parent creation — no whole-tree depth pass).

**Debated decisions:**

- **Exact kNN vs HNSW** (Q4f-1): v0 ships exact brute-force (deterministic, zero deps, correct at v0 scale). HNSW knobs (M=16, ef_construction=200, ef_search=50, k=32) remain the *documented scale-up contract* (ADR-0006 amendment) — swapping the builder is a behind-the-interface change.
- **Hand-rolled Leiden vs an external library** (Q4f-2): igraph/NetworKit are not installed; a self-contained deterministic implementation (ADR-0013) keeps the build reproducible. The first transcription had a subtle modularity-gain bug (weakly-bridged cliques merged at γ=1.0); a 24-check verifier caught it and the corrected math (self-loop-preserving aggregation, global m in refinement) is now pinned by tests.
- **Fanout — not capped** (Q4f-4, superseded by ADR-0017): the original arity cap (recursive Leiden first, similarity-greedy bisection as the guaranteed-progress fallback) was load-bearing only because the old cut descended into ALL of a not-capable node's children, multiplying context by arity (ADR-0004 §2b). Under heap retrieval only the highest-scoring children are popped, so a wide node is not a budget hazard and no bound is needed. Hierarchy is bounded by Leiden resolution and loss-driven regroup; flat is fine when genuinely one category.
- **Mean-of-members birth embeddings**: birth = mean of members' own_embeddings. Summarization is deferred to a single global pass after the hierarchy is built (ADR-0019), so the birth embedding is NOT immediately overwritten by a summarizer re-embed during the level loop — it seeds the centroid-based clustering, then the deferred pass replaces it with the draft's re-embed. Leaves with zero fidelity make level-1 summarizes clean children-only rewrites; higher levels exercise the anchor walk naturally.
- **Forest handling (implementation detail, superseded for the summarize pass):** in the old pipeline each new node was set_root'd *before* its own summarize because `summarize_subtree`'s whole-tree DP walked from `tree.root()`; the final root was set at convergence. Under ADR-0019 the deferred pass uses Subtree-scope commits (each parent is the root of its own disjoint subtree) and the final root is set at convergence before summarization, so the forest/root dance no longer constrains summarization — `create_parent` still calls `set_root` to keep the partial arena rooted during construction.

---

## 4. Adding knowledge — `insert_leaf` (slice 4b, ADR-0004 §3a, ADR-0018 superseded)

`insert_leaf(tree, embedder, store, assertion_text, InsertOptions{}) → InsertResult{new_node, affected_path}`:

1. Embed the assertion once.
2. **Empty tree** → auto-create an internal root whose birth embedding is the first leaf's embedding and whose text is the first assertion's text (honest zero fidelity at birth); the leaf attaches to it. Root-internal / leaves-leaf invariant holds from the first insert onward.
3. **Placement — global sibling of the most similar leaf (supersedes ADR-0018 §2 descent)**: scan every leaf `L` for `argmax_L cos(new_emb, emb(L))` over `leaf.own_embedding` (`fidelity==0` for leaves, tie → lowest leaf NodeId), find `P = parent(L_best)`, and attach the new leaf as a sibling under `P`. This is a whole-tree leaf scan, NOT level-by-level descent — `O(N_leaves·d_emb)` cosine ops per insert (e.g. 50k×384 ≈ 19M flops, <1ms Release, negligible offline; HNSW is the scale-up contract). No cohesion computation, no threshold, no stop rule, and NO creation of internal nodes at insert time — branch creation is maintenance's sole authority (Leiden re-clustering). The previous top-down greedy descent (`C_best = argmax_i cos(new_emb, emb(C_i)+fid(C_i))` per level) was replaced because insertion is now specified as globally sibling-placed.
4. Attach the leaf (0/0 fidelity/loss), then recompute fidelity/loss along the affected path `[accepting_parent, ..., root]` bottom-up via the canonical Subtree-scope DP `core::compute_subtree_fidelity_loss` (ADR-0015; shares the ONE ADR-0003 recurrence — semantically incremental, not a node-count saving), then `store.save_tree` (`subtree_depth` is set at node creation — a new leaf is depth 0 and never changes an existing node's depth).

`insert_leaf` is **deterministic and conflict-blind**: it takes the host-prepared atomic fact and never resolves semantic conflicts. Conflicts are reconciled during maintenance (re-clustering/re-summarization in the component rebuild) — the ADR-0004 §1b amendment moved that responsibility from insertion time to maintenance time.

**Debated decisions:**

- **Placement strategy** (4b Q1): global best attachment (embedding search over all leaves), shallow (root-only — poor fidelity), or top-down greedy descent. Chosen: **global sibling of the most similar leaf** — deterministic, not level-by-level; the new leaf is a sibling of the single most cosine-similar leaf (leaf `own_embedding`, tie → lowest id). The former top-down greedy descent (D1) was superseded; its mistakes and the new global rule's mistakes are both corrected by maintenance re-clustering (misfiles are caught by the loss/fidelity signals).
- **Comparison quantity**: leaf `own_embedding` (for leaves `emb+fid` is identical since `fid==0`). Reuse of `emb+fid` per level was the descent quantity; the global rule compares directly against leaves.
- **Stop rule** (S1 → γ → none, ADR-0018 §2 amended): the cohesion-based γ stop rule (descend only while some child is strictly closer than the children's cohesion; γ-fail created a new internal node) was removed after real-data verification: it fired constantly (a single-child branch-parent has cohesion 1.0) and fragmented the tree into 18–30 singleton branches on a 30-insert replay. The global sibling rule likewise creates no internal nodes; maintenance is the sole structure authority.
- **Propagation depth** (Q15): uncapped to the root (PD1). The adRAP-style cap of ~5 levels was for LLM-bound re-summarization; the fidelity arithmetic is ~4K float ops per insert at d_emb=384 — capping it to save arithmetic is a bad trade, and the root is the most signal-bearing node in the cover.
- **Propagation scope** (ADR-0018 §7): whole-tree recompute → path-local recompute along the affected chain, reusing the canonical Subtree-scope DP (ADR-0015) — still ONE copy of the ADR-0003 recurrence, no maintain-side duplicate.
- **Node model** (ADR-0009, above): own_embedding-only makes propagation pure arithmetic.

---

## 5. Maintaining the tree — incremental HIT-oracle rebuild (ADR-0023, supersedes ADR-0021/ADR-0022)

Maintenance is the AI-maintainer's job: re-summarize and, when summaries cannot fix the tree, re-shape it. The current mechanism is the **incremental HIT-oracle rebuild** (§5.1): per-level dirty evaluation against the persisted oracle (a level is dirty iff its member set changed or any member's clustering centroid differs component-wise by exact `!=`; level 0 uses member ids only), then faithfulness re-summarization. The retired mechanisms — the component rebuild (ADR-0021/ADR-0022) with its `loss_baseline`/`refresh_baselines`/`min_component_size` gate, and the RC4 state machine's depth-2 flatten/regroup triggers, maintenance sweep, and routine 5-minute cadence — are superseded (see ADR-0023).

The governing insight (from 4d grilling) still holds:

> **A node cannot fix its own leaf-set fit — its parent can.** If P cannot be re-summarized to represent its leaves, the leaf set is a bad fit for P; re-shaping *inside* P is futile. If C_k's loss is anomalous, the mess is C_k's whole subtree; regrouping must target C_k's *children*, not insert nodes between P and C_k.

**The maintenance gate (ADR-0023).** The `loss_baseline`/`λ_l` loss leg is retired. Structure is driven by the **per-level dirty test against the persisted oracle**: a level is dirty iff its member set changed or any member's clustering centroid differs component-wise (exact `!=`; level 0 compares member ids only — leaf centroids are immutable). A clean level 0 (persisted `member_ids` == sorted leaves) clean-skips the pass; otherwise the per-level loop runs upward, G1-patching the kNN graph at every dirty level (`O(level_size·d)`, dirty top-k + eviction, bit-identical to full knn_graph — generalized add/remove/replace, see future-work F1), and stops at the first clean level (early clean stop: the old oracle records at and above it are copied). The **faithfulness leg** (`faithfulness(P) < threshold` or unknown, threshold int ∈ [-100,100] default 60, unknown when r < 1e-6 or empty embedding per faithfulness.hpp) drives whole-tree re-summarization. Historical `needs_maintenance`/`due_for_maintenance`/`min_component_size` gates are retired.

### 5.1 Incremental HIT-oracle rebuild (ADR-0023, supersedes ADR-0021)

The workflow is event-driven, strictly per-mutation, with the maintainer as an **in-process queue + drain-loop worker thread** — the sole writer to the tree, with the server thread enqueuing mutations (`apps/mcp-server/maintenance_worker.{hpp,cpp}`).

**The queue/drain protocol.** On mutation arrival the server thread enqueues the mutation; the worker thread is the sole writer and applies it (poll the store version, reload `Tree` + `PerLevelHierarchyState`, mutate, persist atomically). The worker runs a **drain loop** — passes until the queue is empty. The drain loop is the debouncer: bursts of mutations coalesce into one drain cycle, and each mutation is applied exactly once (immediately or via the queue). The library exposes pure functions and spawns **no background thread** — the drain-loop worker lives in the app (`apps/mcp-server/maintenance_worker.{hpp,cpp}`), so the **host owns the cadence**; libs/maintain only ever runs work synchronously when called.

**The pass.** Each drain pass:

1. Structural phase (incremental, HIT-oracle, LLM-free): per-level dirty evaluation against the persisted oracle — a clean level 0 (`member_ids` == sorted leaves) skips the pass; otherwise each level is dirty iff its member set changed or any member's clustering centroid differs component-wise (exact `!=`), the level's kNN graph is G1-patched at EVERY dirty level (generalized add/remove/replace; full `knn_graph` fallback when the dirty set is large), Leiden runs over the patched graph, and `natural_subcluster` reruns per affected community — unchanged communities (same member set AND same old Leiden community AND no affected member) reuse their old final groups — with parent preservation (an unchanged final community keeps its old parent arena node: same id, children, text, embedding, zero LLM work); a clean level copies the old oracle records at and above it and stops; an empty/unusable oracle delegates to `cluster_hierarchy` (bit-identical full rebuild); new internal nodes are Empty (`text=""`, `own_embedding = mean(child own_embeddings)`, `subtree_depth` set at creation) with faithfulness-gated reuse (former parents of the actual children + identical-children fast-path, `argmax` tie → smallest `NodeId`, threshold 60); `PerLevelHierarchyState` persisted atomically with the tree via `save_tree_with_hierarchy`.
2. **Summarization phase (bottom-up, LLM-bound).** The fidelity DP already ran inside the structural phase (before oracle recording; `subtree_depth` was set at node creation), so this phase is the whole-tree faithfulness re-summarization (faithfulness < threshold or unknown). Empty nodes from the structural phase are summarized fresh in this phase; structurally clean nodes can still be re-summarized.
3. Single atomic `save_tree_with_hierarchy` (no `refresh_baselines`; `loss_baseline`/`save_calibration_baselines` retired by ADR-0023). An empty tree has no `PerLevelHierarchyState` — the store write is the atomic tree+oracle save.

**Trigger.** The routine 5-minute pass is removed. The workflow is event-driven per-mutation; a **staleness check** is the *specified* recovery guarantee — on startup and periodically (a cheap, LLM-free check), a pass runs whenever `last_mutation_at > last_maintained_at`. As of the async-worker implementation, the staleness check is **specified but not yet wired** — the per-mutation trigger is implemented, while the startup/periodic check needs store timestamp tracking and is deferred (ADR-0021 Open items, unchanged by ADR-0023). The churn counter and divergence probe remain open (ADR-0021). Safety rails: cost caps, atomic build-then-swap.

**Acceptance (ADR-0023).** Incremental rebuild converges via the per-level loop that mirrors `cluster_hierarchy` (the full-rebuild delegate path uses the shared primitive itself when the oracle is empty/unusable); `PerLevelHierarchyState` is the oracle, not the tree structure. The component-rebuild acceptance claims (leaf-mass-aware balanced, forced-groups, P-as-root/dead-node) are historical — ADR-0023's interval carry-forward and faithfulness-gated reuse are the live contract.

**Constrained full-dissolution (ADR-0022, historical).** The v0 limitation — endpoints atomic — was resolved by ADR-0022's forced-groups channel; ADR-0023 replaces forced-groups with interval carry-forward and the HIT oracle, so the endpoint-dissolution language is historical. `cluster_hierarchy` remains the shared build loop; `leiden.hpp` unchanged.
**Debated decisions:**

- **The structural phase is LLM-free** (ADR-0023): the incremental rebuild uses the build recipe with G1 patching; the LLM-facilitated path (`k_min`) remains removed, now with faithfulness-gated reuse.
- **Dirty-level gating replaces the loss leg** (ADR-0023 supersedes ADR-0021 Decision 5): fidelity/ loss anomalies no longer gate rebuilds via `loss_baseline`; the per-level dirty predicate (member set or exact centroid change) drives structure, faithfulness drives content.
- **Rebuild is the build loop with HIT oracle** (ADR-0023 supersedes ADR-0021 Decision 9): the multi-level loop (including singleton carry-forward and wrappers) is the shared primitive (full-rebuild path; the incremental path mirrors it per level) with per-level `PerLevelHierarchyState`; G1 patching at every dirty level is the incremental contract.

**Implementation notes (landed, ADR-0023):** the structural phase is `incremental_rebuild` (`libs/maintain/src/incremental_rebuild.cpp`) — level-0 clean skip by exact member-id comparison (`hierarchy.levels[0].member_ids == sorted leaves`); per-level dirty evaluation (member set changed OR any member's clustering centroid differs component-wise by exact `!=`; level 0 skips the centroid leg); G1 kNN patch at EVERY dirty level (generalized add/remove/replace via the old-position map; full `knn_graph` fallback when affected > max(1, n/32), dirty > n/2, or k ≥ n−1 — see future-work F1); Leiden over the patched graph; `natural_subcluster` rerun per affected community (unchanged = same member set AND same old `leiden_assignment` community AND no affected member → old final groups reused); parent preservation (an unchanged final community keeps its old parent arena node — same id, children, text, embedding); early clean stop (a clean level copies the old records at and above it); empty/unusable oracle → `cluster_hierarchy` + reuse gate + `compute_fidelity_loss` + oracle recording (bit-identical full rebuild); the fidelity DP runs inside the rebuild; `subtree_depth` set at creation (`create_parent`/`create_wrapper`, born root of an empty-tree insert = 1); interval carry-forward via `member_ids` (a carried singleton appears in every consecutive level's `member_ids`); the extended oracle (`member_ids`/`member_centroids`/`parent_ids`/`leiden_assignment`) with an ALTER TABLE migration in `SqliteTreeStore::load_hierarchy_state` (legacy NULL/empty `member_ids` → empty oracle → next pass full-rebuilds). Former `find_components`/`rebuild_component`/`component_rebuild.hpp` and the `min_component_size = 5` floor are retired. The faithfulness leg is `re_summarize_faithfulness_pass` (canonical, faithfulness < threshold or unknown; maintenance_pass.hpp:170)
---

## 6. Querying — `retrieve` (slices 1+3; ADR-0005 §5, ADR-0007 Decision 7)

```cpp
retrieve(tree, embedder, cal, prompt, max_tokens, tau) → TreeCover
assemble_context(cover, max_tokens) → std::string
```

1. **Embed the prompt exactly once** (in-process embedder, L1 topology; ~10ms Release). Fail-fast on empty prompt / empty embedding / dimension mismatch.
2. **Capability evaluation per (parent, child)** (ADR-0003 §5, ADR-0006 §1, ADR-0017 §3, ADR-0023 §1):
   `capability(P, C_i, q) = dot(q_unit, emb(C_i) + fid(C_i) − emb(P)) + β · per_level_loss(P)` — raw `per_level_loss` (no `loss_baseline` normalization — retired by ADR-0023; `β = 1.0` placeholder until re-tuned; `PerLevelHierarchyState` persisted atomically). The directional term uses unit consensuses: `emb(C_i) + fid(C_i) = m̂(C_i)` (ADR-0003 §2–§4 amendment).
   - `q_unit` = L2-normalized prompt embedding; `emb(P)`/`emb(C_i)` = the stored own embeddings; `fid(C_i)` = the child's stored drift; `per_level_loss(P) = loss(P) / (subtree_depth(P) + 1)` = the parent's scalar subtree deviation normalized per level (use-time form of the DP loss, ADR-0006 §1) — the per-parent "expand here" pressure, constant across P's children. Historical `loss_baseline` = median per-level loss over internal nodes from the last clean-state refresh is **retired by ADR-0023** — capability now uses `β·per_level_loss` raw.
   - The per-child directional term is `dot(q_unit, m̂(C_i) − emb(P))`, with `m̂(C_i)` the unit consensus of C_i's subtree (`m̂(C_i) = emb(C_i) + fid(C_i)`); the stored `fidelity(P)` is the normalized consensus `m̂(P)` minus `emb(P)`. The old relation — that `emb(C_i) + fid(C_i) − emb(P)` is exactly the i-th summand of `fidelity(P)`, so `dot(q_unit, fidelity(P))` was the MEAN of the per-child directional terms — is **superseded**: normalization breaks mean-linearity (see ADR-0006 §1 note). The per-child form picks the specific child the prompt's direction cares about. It reuses only stored quantities (emb(P), emb(C_i), fid(C_i), loss(P), subtree_depth(P)) — no new DP, no new storage.
   - No zero-baseline guard — `per_level_loss` is raw (ADR-0023).
   - β (unit-free, raw per_level_loss — needs re-tuning for the per-child scale and for the spherical loss scale, ADR-0023), τ (an OPTIONAL per-child quality floor, default off), epsilon (absolute per-child ANGULAR-fidelity floor, default 1.0 ≈ 60°), and faithfulness_threshold (int [-100,100] default 60) are the empirical placeholders (ADR-0006, ADR-0017 §9, ADR-0023); `α₁`/`fidelity_baseline`/`λ_f`/`loss_baseline` removed.
3. **Tree-cover traversal — one global best-first heap** (ADR-0017 §2): select the root first and push its children. Each step: pop the child with the highest `capability(P, C_i, q)` — the direction in which its parent is least capable — select it, push its children (if internal), and run carry-compaction. Stop when the budget is exhausted (§4) or the best remaining heap child scores below the optional quality floor τ.
4. **Carry model** (ADR-0017 §4): the selected set is always a connected component from the root. A node is **carried** iff all its children are selected (derived, not a mutation); carried nodes stay SELECTED (keeping the component) but are HIDDEN from output — the final result (Tree Cover) is `selected \ carried`. **Pre-commit budget check with a carry-aware delta**: pop C_i → compute `delta = tokens(C_i) − (P newly carried ? tokens(P) : 0)` → if `result_tokens + delta ≤ max_tokens`, commit (select C_i; carry P if applicable; push C_i's children if internal) → else discard C_i. No mutation to undo — and because C_i is a child of exactly one node, selecting it can newly carry at most ONE node (P), so there is NO cascade. `max_tokens == 0` → empty cover; empty tree → empty cover; root overflow → `{root}`.
5. **assemble_context**: depth-indented lines in tree order (DFS from root), skipping carried nodes, each prefixed with a `[setr_id=N, faithfulness=XX%]` tag (faithfulness = round(100·cos(emb,centroid)) ∈ [-100,100], unknown when r<1e-6; leaf 100%, where centroid = emb+fid and cos is the pure cosine between emb and centroid — only direction matters), with a fail-fast guard — a multi-node cover whose token_count exceeds the budget is corrupt (only the degenerate single-root case may exceed).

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

**Anchor search ((Fb″))**: for each child C with `‖fidelity(C)‖ ≥ ε` (ε absolute per-child ANGULAR-fidelity floor — it gates the angular drift between the child's unit consensus m̂ and its summary direction, `‖m̂−ŝ‖ = 2·sin(θ/2)`, default 1.0 ≈ 60°; faithfulness.hpp / config.hpp), rank C's CHILDREN X — leaves and internal children alike, no eligibility filter — by `cos(emb(X), fidelity(C))`: the RAW summary embedding of X, the exact artifact whose text is injected as the anchor. Scoring by the injected summary removes the score/inject mismatch of the old corrected-position design (which ranked by `emb(X)+fidelity(X)` but injected `X.text`) and makes the α-gate redundant. Take the top `k_anchor = 3` as anchors. `ε = α₁·fidelity_baseline` is removed (commit 9bc6a23); epsilon is absolute (no baseline scaling).

**Prompt template**: a system message with five rules — (1) cover every child; nothing any child states may be omitted; (2) for any child with anchors, account for the anchored content (the soft bias-counter, T2); (3) representative rewrite, not verbatim restatement; (4) invent no facts; (5) length ≤ B tokens, where B = output_budget = min(M, cap). The user message carries `Child <n>: <text>` lines, `Anchors for child <n>: t1; t2; t3` blocks, and the budget line `children total ≈ M tokens; your summary must be ≤ B tokens` — the context clause describes the SOURCE size (M, the children text actually sent — the truncated total M_sent when the inputs are hard-truncated to fit the LLM context window, ADR-0017 §8; raw otherwise); the requirement clause states the EFFECTIVE budget, the same figure system rule 5 asks for, so the prompt is self-consistent (byte-identical to the pre-cap wording when the cap is off or non-binding: B = M). The (E4) enforcement keys to M (M_sent under truncation), never to B.

**Delivery contract (ADR-0012)**: temperature 0.0; the client NEVER sends `max_tokens` on the wire (ADR-0011 amendment — the body is `{model, messages, temperature}`), so thinking (`reasoning_content`) is unbounded and never counted and the endpoint always returns a complete answer. `content` is the ONLY summary source — `reasoning_content` is captured by the client for wire fidelity and diagnostics (ADR-0011 amendment) but is NEVER used as summary text; blank content triggers ONE retry with a byte-IDENTICAL request (same messages, no bound to raise); E4 size enforcement keys to M (the truncated total M_sent when truncation fired — the children text actually sent): soft ask in the prompt → ONE corrective re-prompt naming the concrete token count (appended as `[assistant(first_draft), user(reminder)]` so the `[system, user]` prefix is byte-identical to call1 — prompt-cache friendly) → hard-truncate floor (character limit 4m+3, cut at the last whitespace/.!? boundary, no ellipsis; an over-M retry text truncates directly). Never over-budget; bounded at ≤ 2 LLM calls; a residual empty draft after both calls commits without throwing (no fail-loud); `SummarizeResult{truncated}` feeds the RC2 diagnostics. Mutation discipline: draft embedded before any mutation; whole-tree DP on success; no partial mutation on throw. An optional soft OUTPUT cap (`SummarizeOptions::summary_token_cap`, ship default 100 via `kDefaultSummaryTokenCap`) is an ASK ONLY — when engaged (cap > 0 and < M) it shapes system rule 5 and the budget line's requirement clause (B = min(M, cap)), but never keys the E4 comparison, the correction line, or the 4·M+3 floor; the budget line's context clause keeps M (ADR-0012 amendments). Children are sent FULL unless their total tokens exceed the target LLM's context window, in which case the inputs are hard-truncated to fit and M becomes the truncated total M_sent at every site that keys to M — the Parent-Summary Size Constraint, the budget line's context clause, and the E4 hard-truncate floor (ADR-0017 §8). The order in which children texts are sent (and thus which get truncated) is child creation order; proportional allocation is future work.

**Debated decisions:**

- **What goes in the prompt** (4c Q1, C1): children summaries + ε-gated anchors ONLY; leaves never dumped wholesale. The anchor walk replaces the earlier idea of PCA directions (abandoned with ADR-0001) and of vocab-anchored phrase matching (external-vocab dependency) — the subtree walk + zero-fidelity-leaf fallback produce concrete content with no external anchor vocabulary (the α-gate was removed with the children-only anchor search).
- **Bias counter** (4c Q2): (T1) strict must-re-cover instruction (brittle on sibling overlap) vs (T2) soft bias-counter dedupe. Chosen: (T2) for v0, with (T1)/(T3) as a future empirical fallback.
- **When it runs**: always, with a uniform template (even zero-fidelity children produce anchor-free prompts) — one code path, no special cases.

---

## 8. The calibration pool (ADR-0006, fully specified — amended by ADR-0023)

| Parameter | Role | Status |
| --- | --- | --- |
| `loss_baseline` | — | **RETIRED by ADR-0023** (was median per-level loss, `save_calibration_baselines`/`refresh_baselines` clean-state refresh) — capability now `β·per_level_loss` raw |
| `PerLevelHierarchyState` | per-Clustering-Level HIT oracle (`member_ids`, `member_centroids` (≥ 1), `parent_ids`, `leiden_assignment`, final `community_assignment`, kNN adjacency, `height` — drives the per-level dirty test and G1 patching) persisted atomically with `save_tree_with_hierarchy` (`nodes/edges/root/hierarchy_state`) | auto-persisted, ADR-0023 — replaces `loss_baseline` |
| `τ` | optional per-child quality floor (default off) | empirical placeholder (tuning pass on a real KB) |
| `β` | loss-vs-direction weight (raw `per_level_loss`, no normalization) | empirical placeholder — needs re-tuning for the spherical loss scale (ADR-0023) |
| `epsilon` | absolute per-child ANGULAR-fidelity floor (no scaling, default 1.0 ≈ 60°) | empirical placeholder (default 1.0, `epsilon >= 0`, `apps/mcp-server/config.hpp:16`) |
| `faithfulness_threshold` | whole-tree re-summarization gate (faithfulness < threshold or unknown, r<1e-6 or empty embedding; faithfulness.hpp) | empirical placeholder (int [-100,100] default 60, `apps/mcp-server/config.hpp:16`) |
| `λ_l` | — | **RETIRED by ADR-0023** (was maintenance gate `per_level_loss > λ_l·loss_baseline`, 2.0) — per-level dirty predicate now |
| `ε` (epsilon) | per-child anchor floor (absolute ANGULAR-fidelity floor, no scaling, default 1.0 ≈ 60°) | derived from `epsilon` above; `ε = α₁·fidelity_baseline` removed by commit 9bc6a23 |
| `fidelity_baseline` | — | REMOVED by commit 9bc6a23 (was median ‖fidelity‖) |
| `α₁` | — | REMOVED by commit 9bc6a23 (was ε ratio) |
| `λ_f` | — | REMOVED by commit 9bc6a23 (was fidelity-leg multiplier) |

| `k_anchor` | anchors per child (3) | locked |
| anomaly-multiplier (3×) | RC3 sibling anomaly | historical — retired with component rebuild (ADR-0023) |
| N = 2 | RC2 re-summary attempts | historical — the RC2 escalation is retired (ADR-0021/ADR-0023) |
| k_min = 5 | Leiden→LLM clustering threshold | REMOVED by ADR-0021 (the LLM-facilitated path is gone) |
| faithfulness-leg trigger = faithfulness < threshold or unknown (default 60, r<1e-6 or empty embedding) | whole-tree re-summarization driver (maintenance_pass.hpp:30; faithfulness.hpp) | fixed — the faithfulness leg of the maintenance gate |
| re_summary_floor = 1.5×median | RC2 floor — historical: superseded as the faithfulness-leg driver | historical |
| Δ = 1 | depth-anomaly slack | historical (flatten superseded by ADR-0021) |
| T_period 5min | routine maintenance LLM pass | REMOVED by ADR-0021 — no routine pass; event-driven per-mutation with queue; staleness check (`last_mutation_at > last_maintained_at`) is the recovery trigger (specified, wiring deferred — see §5.1) |
| component floor = 5 endpoints | — | **RETIRED by ADR-0023** (was `min_component_size` for `find_components`; now the per-level dirty predicate) |
| HierarchyState dirty test | level-0 clean skip by exact member-id comparison; per-level dirty = member set change or exact clustering-centroid change (component-wise `!=`); G1 `O(level_size·d)` patch at every dirty level; interval carry-forward via `member_ids` | ADR-0023 — the live structural gate |
| resolution 1.0 | Leiden ship default (per-deployment config) | locked (HC2) |
| k = 32 | kNN neighbors | locked |

Only τ, β, epsilon, faithfulness_threshold need empirical tuning once the system runs on a real knowledge base; everything else ships at a defensible default. **ADR-0023 retires the `loss_baseline` clean-state refresh and λ_l gate** — structure is driven by the per-level dirty predicate against `PerLevelHierarchyState` (atomically persisted via `save_tree_with_hierarchy`), not by a loss baseline. **Scale-adaptivity discipline (updated):** no absolute-scale constants tied to one embedder — the faithfulness gate is a pure cosine threshold; the structural gate is the per-level member-set/centroid change against the oracle (ADR-0023), not a baseline multiple. Historical `fidelity_baseline`/`α₁`/`λ_f`/`λ_l`/`loss_baseline`/`refresh_baselines`/`save_calibration_baselines` are superseded by ADR-0023.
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
| Spherical fidelity recurrence (amends 0003 §2–§4) | 0003 |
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
| Web inspect host (loopback HTTP UI for setr-inspect) | 0016 |
| Hard arity cap removal — tree cover, heap retrieval, carry model | 0017 |
| Layer invariant and absolute-space descent for insert | 0018 |
| Centroid-based clustering + deferred global summarization | 0019 |
| Singleton carry-forward and the carried-singleton wrapper | 0020 |
| Event-driven component-rebuild maintenance | 0021 |
| Constrained full-dissolution rebuild via must-link constraints | 0022 |
| 0023 | Incremental HIT-oracle rebuild with interval carry-forward and faithfulness-gated reuse | 0023 |

Glossary: CONTEXT.md.
