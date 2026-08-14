# SETree — The Algorithm, Top to Bottom

**Product:** SETree (Selective Expansion Tree). **Code slug:** `setr`.
**Companion docs:** CONTEXT.md (glossary), docs/adr/0001–0015 (decisions), architecture.md (modules).

This document states the SETree algorithm end to end. At every point where the design had genuine room for debate — where a reasonable person could have chosen differently — the alternatives considered are recorded next to the choice that shipped. Decisions that were automatic (forced by a constraint) are marked *automatic*.

---

## 1. The problem and the shape of the answer

SETree is a retrieval algorithm for LLMs that injects context automatically from a knowledge base about the user, based on the prompt's needs. The goal is to provide an **overall view of the user while not disregarding details**: a small prompt about a niche corner of the knowledge base should still resolve to the specific facts it needs, not just a generic portrait.

The knowledge base is organized, at index time, into a **hierarchical summary tree**: lower depth = more generic; parents incorporate everything their children say; children are more detailed and concrete. At query time the system selects a **cut** through that tree — an antichain where every root-to-leaf path has exactly one selected node — and hands the selected summaries to the target LLM as context, bounded by a **context budget** (max tokens).

**Constraint (automatic):** extraction must be fast — hard cap ≤ 1000ms wall-clock for the query-time decision path, with an online invariant: the target LLM is never invoked at query time (ADR-0002 §6).

**The core bet (debated):** the retrieval result is a **tree cut with the every-leaf-represented invariant** — every leaf is represented by exactly one of its ancestors; a node whose summary is judged *not capable* for the prompt delegates its whole subtree to its children (all of them). The research brief (RAPTOR, GraphRAG, RUMS and follow-ups, 2024–2026) showed this exact shape is unstudied: RAPTOR-as-published retrieves from all levels in parallel (its authors abandoned greedy top-down descent as consistently worse), and GraphRAG prunes whole subtrees. The every-leaf-represented invariant is the distinctive wager of SETree: wrong expansions cost budget, but nothing is ever silently dropped.

---

## 2. The knowledge base and the tree model

### 2.1 Leaves are atomic assertions (LG3)

Each leaf holds one atomic fact as a single-sentence assertion (optimistically ≤ 30 words). Two intake modes produce the same leaf shape: (a) **AI-chat maintenance** — the target LLM uses tool calls to emit atomic assertions during chat, inserted via the deterministic `insert_leaf` API; (b) **source-material intake** — the summarizer model extracts atomic assertions from transcripts/materials at build time.

**Debated:** leaf granularity — RAPTOR-style 100-token chunks, SAV triples, single-sentence assertions, or unconstrained. Chosen: single-sentence assertions. Reason: sentence embedders are trained on sentences; one assertion per leaf keeps the tree cut surgical; the fidelity math is well-defined when each `emb(leaf)` is one semantic claim; and single-fact churn updates cleanly. *Refuting facts* (e.g. "used to like Python, now hates it") must never appear as two contradictory leaves side by side — they are either synthesized into one nuanced assertion or kept with explicit temporal markers; reconciliation is a maintenance-time responsibility (ADR-0004 §1b amendment).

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

**Update strategy (ADR-0009):** after every shape/content change the WHOLE tree is recomputed by `core::compute_fidelity_loss(tree, d_emb)` — one canonical copy of the recurrence. **Debated:** whole-tree vs path-local recompute. Chosen: whole-tree — a path-local recompute would be a second implementation of the same math (divergence risk); O(|tree|·d_emb) is negligible offline (never on the query path).

### 2.5 subtree_depth (ADR-0009, 4d)

`subtree_depth` = max root-to-leaf path below the node (leaf 0, internal 1 + max over children), maintained by a post-order whole-tree pass after every shape change. It is the maintainer's balance signal: **balance is a trend, not a hard invariant** (ADR-0005 §4 amendment).

### 2.6 Parent-Summary Size Constraint (CONTEXT.md, ADR-0002 §2 note)

`estimate_tokens(summary(P)) ≤ Σ estimate_tokens(child_i.text)` — enforced at summarization time (initial build AND re-summarization). It makes the hierarchy **budget-monotone**: ascending to an ancestor never increases context cost, which is what makes a budget collapse to a node's immediate parent always a strict-or-equal saving. The shared measure is `estimate_tokens = text.size()/4, min 1` (core `tokens.hpp`), used by both the query-time budget and the summarizer.

---

## 3. Building the tree — `build_tree` (slice 4f, ADR-0014)

Given a set of leaf assertions, the initial build assembles the whole tree deterministically:

1. **Embed every leaf exactly once** (own_embedding = embed(text)).
2. **Level loop** (cap 16): 
   a. Build the level's similarity graph: **exact kNN** (brute-force cosine on normalized embeddings, similarities clamped at 0 — negative similarity is never an edge, per-vertex top-k by (sim desc, id asc), undirected symmetric edges weighted by similarity, k = 32).
   b. **Leiden** community detection on that graph (ADR-0013).
   c. **min_comm_size merge**: any community with fewer than 4 members merges into its most-similar *neighboring* community (mean-embedding cosine, ties → lowest id); a community with no neighbor stays; iterate to fixpoint.
   d. **Arity cap**: any community larger than 7 is re-partitioned — recursive Leiden on its induced subgraph while that makes progress; otherwise similarity-greedy bisection (seed1 = member farthest from the piece centroid, seed2 = member farthest from seed1, rest assigned to the nearer seed, tie → lower id; bisection halves, so it terminates).
   e. Each community becomes **one internal node** (child_ids ascending; birth own_embedding = mean of members' own_embeddings; text empty), then **summarized bottom-up** with the offset-aware summarizer (section 7).
3. **Convergence**: 1 community → that node is the root. 2–7 communities → a NEW summarizing root over them. More than 7 → ascend one level over the post-summarize own_embeddings. Degenerate last resort (community count stops decreasing or level cap): a final root over all current nodes — arity violation accepted and documented.
4. **Small inputs**: 0 leaves → empty tree persisted; 1 leaf → the leaf is the root; 2–7 leaves → one internal root over all leaves, summarized once.
5. `compute_subtree_depths` over the whole tree; `store.save_tree`; return the moved Tree + root.

**Debated decisions:**
- **Exact kNN vs HNSW** (Q4f-1): v0 ships exact brute-force (deterministic, zero deps, correct at v0 scale). HNSW knobs (M=16, ef_construction=200, ef_search=50, k=32) remain the *documented scale-up contract* (ADR-0006 amendment) — swapping the builder is a behind-the-interface change.
- **Hand-rolled Leiden vs an external library** (Q4f-2): igraph/NetworKit are not installed; a self-contained deterministic implementation (ADR-0013) keeps the build reproducible. The first transcription had a subtle modularity-gain bug (weakly-bridged cliques merged at γ=1.0); a 24-check verifier caught it and the corrected math (self-loop-preserving aggregation, global m in refinement) is now pinned by tests.
- **Arity cap mechanics** (Q4f-4): recursive Leiden first, similarity-greedy bisection as the guaranteed-progress fallback. The cap itself is non-negotiable (automatic): a capability failure multiplies context by arity in the tree cut (ADR-0004 §2b), so fanout must be bounded.
- **Mean-of-members birth embeddings**: birth = mean of members; the summarizer's re-embed of the draft overwrites it. Leaves with zero fidelity make level-1 summarizes clean children-only rewrites; higher levels exercise the anchor walk naturally.
- **Forest handling (implementation discovery):** `summarize_subtree`'s whole-tree DP walks from `tree.root()`, so each new node is set_root'd *before* its own summarize; the final root is set at convergence. This is a structural necessity, not a choice.

---

## 4. Adding knowledge — `insert_leaf` (slice 4b, ADR-0004 §3a)

`insert_leaf(tree, embedder, store, assertion_text, InsertOptions{arity_cap = 7}) → InsertResult{new_node, affected_path}`:

1. Embed the assertion once.
2. **Empty tree** → auto-create an internal root whose birth embedding is the first leaf's embedding (honest zero fidelity at birth); the leaf attaches to it. Root-internal / leaves-leaf invariant holds from the first insert onward.
3. **Placement — least-drift greedy descent, capacity-aware**: from the root, at each frame P compute the marginal predicted drift of attaching at P vs descending into each internal child; if no internal child has strictly smaller marginal drift than P itself, P accepts; otherwise descend into the child with the smallest marginal drift. A frame already holding `arity_cap` children is FULL and never accepts — the descent is forced into its best internal child, and an all-leaf-children full frame is SPLIT: the new leaf is folded with the frame's `min(2, arity_cap − 1)` nearest children under a NEW internal node, so the fold node holds ≤ `arity_cap` children and inserts never breach the cap (ADR-0004 §2b).
4. Attach the leaf (0/0 fidelity/loss), then whole-tree `compute_fidelity_loss` + `compute_subtree_depths`, then `store.save_tree`.

`insert_leaf` is **deterministic and conflict-blind**: it takes the host-prepared atomic fact and never resolves semantic conflicts. Conflicts are reconciled during maintenance (re-clustering/re-summarization in the RC4 machine) — the ADR-0004 §1b amendment moved that responsibility from insertion time to maintenance time.

**Debated decisions:**
- **Placement strategy** (4b Q1): global best attachment (embedding search over all leaves — expensive), shallow (root-only — poor fidelity), or top-down greedy descent. Chosen: **top-down greedy** (D1) — deterministic, cheap, and its mistakes are exactly what maintenance re-clustering corrects (misfiles are caught by the loss/fidelity signals).
- **Stop rule** (S1): descend only while the marginal predicted drift is *strictly* improving; tie/equal → stop. Chosen for determinism and stability.
- **Propagation depth** (Q15): uncapped to the root (PD1). The adRAP-style cap of ~5 levels was for LLM-bound re-summarization; the fidelity arithmetic is ~4K float ops per insert at d_emb=384 — capping it to save arithmetic is a bad trade, and the root is the most signal-bearing node in the cut.
- **Node model** (ADR-0009, above): own_embedding-only makes propagation pure arithmetic.

---

## 5. Maintaining the tree — the RC4 state machine (slice 4d, ADR-0005 §4 amendment)

Maintenance is the AI-maintainer's job: re-summarize and, when summaries cannot fix the tree, re-shape it. The governing insight (from 4d grilling):

> **A node cannot fix its own leaf-set fit — its parent can.** If P cannot be re-summarized to represent its leaves (RC2 fails twice), the leaf set is a bad fit for P; re-shaping *inside* P is futile. If C_k's loss is anomalous (RC3), the mess is C_k's whole subtree; regrouping must target C_k's *children*, not insert nodes between P and C_k.

### 5.1 Attention gate — `needs_maintenance`

A node P is processed iff `loss(P) > λ_l·loss_baseline` OR `‖fidelity(P)‖ > λ_f·fidelity_baseline` OR the structural arity leg `child_ids.size() > arity_cap` (λ_l = λ_f = 2.0 unitless placeholders, auto-scaled by the 30s-refreshed baselines, ADR-0006). The arity leg is structural: an over-arity parent is ALWAYS due, so the sweep visits it and step 2 repairs it; it is inert for leaves (empty `child_ids`). The same predicate drives `due_for_maintenance` and the threshold-triggered early sweep.

### 5.2 Four triggers, one structural action per call, no recursion

1. **Depth anomaly** — a child C_k with `subtree_depth(C_k) > median(sibling depths) + Δ` (Δ = 1; breacher = max depth, tie → lowest id): **flatten** — promote exactly ONE node (C_k's deepest grandchild) up to P. Skipped when C_k has fewer than 2 children (stranding guard — the arena has no node deletion).
2. **Arity anomaly** — `|children(P)| > 7`: **deterministic regroup** (no LLM, no deferral). P's children are re-clustered by the shared Leiden-based helper (`cluster_children_into_groups`: Leiden over the complete kNN graph at `resolution` → count-capping merge — pairs with combined size ≤ 7 only, max mean-cosine, deterministic ties → oversized-group split via `enforce_arity_cap` → terminal sequential repack: ≤ 7 groups of ≤ 7 members whenever m ≤ 49) and materialized uniformly under P: singletons stay direct children, every ≥2-member group becomes a new group node (mean birth embedding, text empty until summarized) — P's arity becomes the group count ≤ 7 by construction. Only an infeasible packing (m > 49 — degenerate-tree territory, cf. ADR-0014) defers; the next pass retries.
3. **RC3 sibling anomaly / flag** — a child C_k with `loss(C_k) > 3 × median(sibling losses)` (local sibling median, not global baseline) or present in the sweep's flagged set: **regroup** C_k's children.
4. **RC2 re-summary floor** — only when no structural trigger fired: two summarize attempts against `re_summary_floor(P) = 1.5 × median(‖fidelity(C_i)‖ over children)`; a truncated draft counts as a failed attempt; both fail → `restructure_needed = true`, percolating up the sweep.

### 5.3 Flatten

Promote the deepest grandchild of the breaching child to P (removed from its parent, appended to P's children), then re-summarize C_k and P bottom-up, refresh depths. Result flag: `flattened`.

### 5.4 Regroup

Target: C_k's children S (a local depth-2 slice: P + children + grandchildren, ≤ 1 + 7 + 49 nodes — never the full leaf set). If |S| ≥ 5 (k_min): the SAME deterministic Leiden-based helper as step 2 re-clusters S, materialized uniformly under C_k — no re-purpose shape, no P-insertion — so C_k.child_ids becomes [singleton members + new group node ids] in helper order and P is never touched (its summary stays valid). If |S| < 5: the LLM clusters S with a strict grammar (`Group <n>: <id>; <id>; ...` — exactly-once membership, ≤ 7 per group, numbers 1..G, temperature 0, a soft ≤ 512-token ask in the prompt — no wire max_tokens, ADR-0011 amendment — one internal retry then a caught error → deferred, tree untouched), and the P-capacity gate defers the materialization when the regroup's new siblings of C_k would push P past the cap (the next pass's step 2 repairs P's arity first). Both paths short-circuit on all-singletons or one-group-holds-all (no change) and defer on an infeasible packing (m > arity_cap², degenerate-tree territory). LLM-path materialization: the FIRST non-singleton group re-purposes C_k itself (C_k = first group ∪ singletons, singleton relative order preserved); every OTHER non-singleton group becomes a NEW internal sibling under P (mean-of-members birth embedding). Then summarize bottom-up (new nodes → C_k → P; the deterministic path skips P) + depth refresh. Result flag: `regrouped`.

**Debated decisions:**
- **Scope** (4d Q4): full-leaf processing vs a local depth-2 slice. Chosen: depth-2 (cheap; combined with insert_leaf it can express every tree shape; balance as trend).
- **Flatten promotes exactly one node** (4d Q5): vs "re-balance the whole subtree" — the arena has no deletion, so the minimal shape-changing move is promoting one grandchild; deeper mess is a full-rebuild candidate (4f machinery), out of re_cluster scope.
- **Flag percolation** (RC2): a node whose own RC2 fails sets `restructure_needed`; the sweep carries a sweep-local flagged set; a parent processes iff it passes the gate OR any child was flagged — because a parent's loss-vs-siblings comparison is not guaranteed to fire when one child is a bad fit.
- **Triggers are metric-based, not judgement-based** (ADR-0005 §4): no "AI maintainer intuition" in the trigger path — every trigger is a formula.

### 5.5 The sweep and the passes (slice 4e, ADR-0004 §4e amendment)

- `maintenance_sweep(tree, embedder, llm, opts, cal)`: post-order walk, pre-recursion children snapshot, process iff gate OR flagged child, leaves skipped, no persistence.
- `refresh_baselines(tree, store, cal)`: internal-nodes-only walk, lower-middle medians of loss and ‖fidelity‖ → `loss_baseline` / `fidelity_baseline`, persisted to the calibration table. Empty tree or no internal nodes → skip the write and return cal unchanged.
- `due_for_maintenance(tree, cal, opts)`: the gate-passing internal nodes, ascending — the host's probe.
- `run_maintenance_pass(tree, embedder, llm, store, cal, opts)`: its own post-order pass mirroring the sweep; **per-node error isolation** — only std::runtime_error is caught per node (++errors, continue); logic_error/out_of_range propagate; failed nodes are not flagged (retried next pass); one `save_tree` at the end.
- `trigger_maintain`: refresh_baselines THEN run_maintenance_pass with the fresh calibration.
- **Host-owned scheduling** (4e Q1): the library exposes pure functions; NO background threads in libs. The host owns the cadence.

**Debated decisions:**
- **Trigger model** (Q14): event-driven synchronous (blows chat latency — rejected), event-driven batched, periodic-only, or hybrid. Chosen: **M4 hybrid** — synchronous cheap insertion (placement + DP propagation, pure arithmetic, no LLM) + periodic/asynchronous expensive maintenance (re-summarization, re-clustering). Re-summarization fires on a dual trigger: periodic (5-min LLM pass) OR threshold (‖fidelity‖/loss breach, detected automatically as leaves insert).
- **Cadence** (Q22, TP4): baseline refresh walk every 30s (no LLM — the two medians) + maintenance LLM pass every 5 minutes. Latency irrelevant (maintenance is offline).
- **Error isolation** (4e Q4, F2): one bad node (e.g. transient LLM failure) must not abort the whole pass; a logic_error is corruption and must surface.

---

## 6. Querying — `retrieve` (slices 1+3; ADR-0005 §5, ADR-0007 Decision 7)

```
retrieve(tree, embedder, cal, prompt, max_tokens) → TreeCut
assemble_context(cut, max_tokens) → std::string
```

1. **Embed the prompt exactly once** (in-process embedder, L1 topology; ~10ms Release). Fail-fast on empty prompt / empty embedding / dimension mismatch.
2. **Capability evaluation per node** (ADR-0003 §5, ADR-0006 §1):
   `capability(P, q) = dot(q_unit, fidelity(P)) + β · loss(P) / loss_baseline` ; capable iff `< τ`.
   - `q_unit` = L2-normalized prompt embedding; `fidelity(P)` = the node's stored drift; `loss(P)` = the node's scalar subtree deviation; `loss_baseline` = median loss over internal nodes from the last 30s walk.
   - The loss term degrades to 0 when `loss_baseline == 0` (zero-baseline guard — no NaN/inf ever).
   - β (unit-free, loss-normalized) and τ (global per-deployment) are the two empirical placeholders; α₁ (ε ratio) is the third (ADR-0006).
3. **Tree-cut traversal**: from the root, if a node is capable, select it (its whole subtree is represented by it); if not capable, recurse into ALL its children. Every leaf ends up represented by exactly one selected ancestor.
4. **Budget collapse** (frame-level escalation, ADR-0002 §2 note): when a would-select node would push `token_count` past `max_tokens` (strict >; exact fit allowed), the enclosing not-capable frame P rolls back everything committed inside its subtree since its marker and selects P as its subtree's representative — preserving already-committed selections outside P (sibling branches are NOT wiped). If P itself doesn't fit beside the preserved selections, escalate to the parent frame; the root-as-sole-representative is the documented last resort (the only case that may exceed budget). `max_tokens == 0` → empty cut; empty tree → empty cut.
5. **assemble_context**: depth-indented lines of the selected nodes' texts, with a fail-fast guard — a multi-node cut whose token_count exceeds the budget is corrupt (only the degenerate single-root case may exceed).

**Debated decisions:**
- **Capability definition** (Q4): chosen (B3) — RUMS-style conditional mutual information framing: a node is capable when using its summary produces responses that do not materially differ from using its full subtree leaves, `I(response; leaves | summary, prompt) < τ`.
- **Capability predictor** (Q3/Q5/Q8): full RUMS-style offline distillation (a learned classifier) vs a deterministic geometric score. **Chosen for v0: the geometric score — no training data, sub-ms, embedder-only.** Distillation is abandoned for v0/v1 (label pipeline cost, retraining churn, and RUMS's own Pearson ~0.39 utility ceiling) and is a future upgrade slot only. The tree-cut invariant mitigates wrong predictions: a wrong *capable* call wastes budget on a stale summary; a wrong *not-capable* call costs descent — nothing is silently dropped.
- **Prompt-conditioned vs prompt-agnostic fidelity** (Q5): chosen prompt-agnostic fidelity (computed at build time) + live prompt-relevance gate at query time — the only shape that fits the 1000ms budget (ADR-0002 §6: no target-LLM calls online).
- **Retrieval shape** (Q2): tree cut vs RAPTOR's collapsed retrieval vs beam-k descent — see section 1.
- **Collapse mechanics** (budget-fix iteration): the first fix (collapse to the shallowest fitting ancestor, wiping earlier sibling selections) orphaned leaves; the reviewer's common-ancestor framing was over-engineered. The user's design — *"when the parent first failed and the selection is recursing to its children, if the limit is exceeded in doing so, just go back to the parent and then return the result"* — collapses only the overflowing subtree's own frame, preserves siblings, and is correct exactly because the Parent-Summary Size Constraint makes the parent cheaper-or-equal than its children.
- **Caching** (Q7): none in v0 — the query path is < 100ms; caching is a wrapper-layer concern.
- **Latency profile** (Q17, ADR-0005 §5): P50 ≤ 100ms, P99 ≤ 1000ms, hard cap 1000ms. Budget math: ~10ms embed + < 0.1ms per capability eval + < 1ms assembly — the embedder dominates, the traversal is arithmetic.

---

## 7. Summarization — the offset-aware summarizer (slice 4c; ADR-0005 §3, ADR-0012)

The summarizer produces parent summaries that **counter known drift**: it is told, for each child, which concrete facts the child's summary under-represents.

**Anchor walk ((Fb″))**: for each child C with `‖fidelity(C)‖ ≥ ε` (ε = α₁ · fidelity_baseline, α₁ empirical), rank C's proper descendants X by `cos(emb(X) + fidelity(X), fidelity(C))` — the *fidelity-corrected position* of X, where its content actually lives, not its possibly-lossy summary embedding. Take the top `k_anchor = 3` as anchors, subject to the own-fidelity gate: an internal node X is eligible only if `‖fidelity(X)‖ < α · ‖fidelity(C)‖` (α = 0.5, strict) — otherwise it would propagate its own drift into the new summary. **Leaves are always eligible** (their fidelity is 0 by definition) and serve as the guaranteed-honest fallback.

**Prompt template**: a system message with five rules — (1) cover every child; nothing any child states may be omitted; (2) for any child with anchors, account for the anchored content (the soft bias-counter, T2); (3) representative rewrite, not verbatim restatement; (4) invent no facts; (5) length ≤ B tokens, where B = output_budget = min(M, cap). The user message carries `Child <n>: <text>` lines, `Anchors for child <n>: t1; t2; t3` blocks, and the budget line `children total ≈ M tokens; your summary must be ≤ B tokens` — the context clause describes the SOURCE size (raw M); the requirement clause states the EFFECTIVE budget, the same figure system rule 5 asks for, so the prompt is self-consistent (byte-identical to the pre-cap wording when the cap is off or non-binding: B = M). The (E4) enforcement keys to the raw M, never to B.

**Delivery contract (ADR-0012)**: temperature 0.0; the client NEVER sends `max_tokens` on the wire (ADR-0011 amendment — the body is `{model, messages, temperature}`), so thinking (`reasoning_content`) is unbounded and never counted and the endpoint always returns a complete answer. `content` is the ONLY summary source — `reasoning_content` is captured by the client for wire fidelity and diagnostics (ADR-0011 amendment) but is NEVER used as summary text; blank content triggers ONE retry with a byte-IDENTICAL request (same messages, no bound to raise); E4 size enforcement keys to the RAW children total M = Σ estimate_tokens(child_i.text) — soft ask in the prompt → ONE corrective re-prompt naming the concrete token count → hard-truncate floor (character limit 4m+3, cut at the last whitespace/.!? boundary, no ellipsis; an over-M retry text truncates directly). Never over-budget; bounded at ≤ 2 LLM calls; a residual empty draft after both calls commits without throwing (no fail-loud); `SummarizeResult{truncated}` feeds the RC2 diagnostics. Mutation discipline: draft embedded before any mutation; whole-tree DP on success; no partial mutation on throw. An optional soft OUTPUT cap (`SummarizeOptions::summary_token_cap`, ship default 100 via `kDefaultSummaryTokenCap`) is an ASK ONLY — when engaged (cap > 0 and < M) it shapes system rule 5 and the budget line's requirement clause (B = min(M, cap)), but never keys the E4 comparison, the correction line, or the 4·M+3 floor; children are always sent full, and the budget line's context clause keeps M (ADR-0012 amendments).

**Debated decisions:**
- **What goes in the prompt** (4c Q1, C1): children summaries + ε-gated anchors ONLY; leaves never dumped wholesale. The anchor walk replaces the earlier idea of PCA directions (abandoned with ADR-0001) and of vocab-anchored phrase matching (external-vocab dependency) — the subtree walk + α-gate + zero-fidelity-leaf fallback produce concrete content with no external anchor vocabulary.
- **Bias counter** (4c Q2): (T1) strict must-re-cover instruction (brittle on sibling overlap) vs (T2) soft bias-counter dedupe. Chosen: (T2) for v0, with (T1)/(T3) as a future empirical fallback.
- **When it runs**: always, with a uniform template (even zero-fidelity children produce anchor-free prompts) — one code path, no special cases.

---

## 8. The calibration pool (ADR-0006, fully specified)

| Parameter | Role | Status |
|---|---|---|
| `loss_baseline` | median loss over internal nodes (30s walk) | auto-computed, refreshed every 30s |
| `fidelity_baseline` | median ‖fidelity‖ over internal nodes (30s walk) | auto-computed, refreshed every 30s |
| `τ` | capability threshold | empirical placeholder (tuning pass on a real KB) |
| `β` | loss-vs-direction weight (loss-normalized, unit-free) | empirical placeholder |
| `α₁` | ε ratio for the anchor gate | empirical placeholder |
| `λ_l`, `λ_f` | maintenance gate multiples (2.0) | fixed default |
| `ε = α₁·fidelity_baseline` | per-child anchor floor | derived |
| `α` | own-fidelity anchor gate (0.5) | locked |
| `k_anchor` | anchors per child (3) | locked |
| anomaly-multiplier (3×) | RC3 sibling anomaly | locked (local sibling median) |
| N = 2 | RC2 re-summary attempts | locked |
| k_min = 5 | Leiden→LLM clustering threshold | locked |
| re_summary_floor = 1.5×median | RC2 floor | locked |
| Δ = 1 | depth-anomaly slack | locked |
| T_period 30s / 5min | baseline refresh / LLM pass | locked (TP4 two-tier) |
| resolution 1.0, min_comm_size 4 | Leiden ship defaults (per-deployment config) | locked (HC2) |
| k = 32, arity_cap = 7 | kNN neighbors, branching cap | locked |

Only τ, β, α₁ need empirical tuning once the system runs on a real knowledge base; everything else ships at a defensible default or auto-adapts via the periodic walk. **Scale-adaptivity discipline (automatic):** no absolute-scale constants tied to one embedder — gates reference the two auto baselines, and the fixed multipliers are unitless.

---

## 9. Invariants recap

1. **Every-leaf-represented antichain**: every root-to-leaf path has exactly one selected node in every non-empty tree cut (valid even under budget exhaustion via frame collapse).
2. **Parent-Summary Size Constraint**: `estimate_tokens(summary(P)) ≤ Σ estimate_tokens(child_i.text)` — mechanically enforced (ADR-0012); the hierarchy is budget-monotone.
3. **Online invariant**: the target LLM is never invoked at query time (ADR-0002 §6) — enforced structurally by the dependency-free core / offline maintain seam (ADR-0007).
4. **Arity ≤ 7** for every internal node (build + maintenance + insert), keeping the cut's arity multiplier bounded. Enforced by `enforce_arity_cap` at build (incl. `merge_small_communities`), by the step-2 arity repair and the step-3 regroup at maintenance, and by capacity-aware descent + split at insert. Documented exceptions: (i) the build's degenerate last-resort root (ADR-0014 §5) — unchanged; (ii) maintenance defers an infeasible packing (m > arity_cap²) and retries the next pass; (iii) a pre-existing breach survives store load verbatim and is repaired by the next maintenance pass.
5. **Determinism**: identical inputs (leaves, embedder, deterministic drafts) → identical trees; identical (tree, prompt) → identical cut.
6. **Latency**: query path P50 ≤ 100ms, P99 ≤ 1000ms, hard cap 1000ms.
7. **No partial mutation**: any throwing maintenance operation leaves the tree untouched.

---

## 10. Decision index

| Topic | ADR |
|---|---|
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

Glossary: CONTEXT.md.
