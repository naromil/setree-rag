# ADR-0017: Hard Arity Cap Removal — Tree Cover, Global Heap Retrieval, Carry Model

**Status:** Accepted — **Note: Superseded by ADR-0023 for baseline calibration** — `loss_baseline` normalization retired; capability `β·per_level_loss` raw (see ADR-0023).
**Date:** 2026-08-17
**Source:** Grilling session — Hard Arity Cap Removal (Q1–Q11)
**Amends:** ADR-0002 §2 (tree cut → tree cover), ADR-0004 §2b (arity cap removed), ADR-0006 §1 (per-child capability formula)
**Supersedes:** ADR-0004 slice-4d arity-anomaly note and arity-cap-enforcement amendment; ADR-0005 §4 amendment's arity-anomaly trigger (T4); ADR-0006 §4 arity constraint interaction

## Context

The hard arity cap — no more than 7 children per node — was introduced in ADR-0004 §2b because a capability failure multiplied context by arity under the original retrieval shape: the tree cut descended into ALL of a not-capable node's children. The cap forced hierarchy where it was not meaningful (a community of hundreds of genuinely similar facts had to be artificially bisected into a fake structure) and required complex tree-morphism machinery at every mutation site (build, insert, maintenance) to enforce it.

The grilling session replaced the per-node binary "capable" decision with a different model: per-child greedy selection from a global best-first heap, budget handling via a carry model, and an output that is intentionally overlapping. Under the heap model a wide node is not a budget hazard — only the highest-scoring children are popped — so the cap's load-bearing rationale disappears. Hundreds of facts in one category should stay flat if they are genuinely one category.

## Decisions

### 1. Output abstraction — Tree Cut → Tree Cover

Overlap is intentional in the final output (layered detail is the point). The retrieval result is renamed **Tree Cut → Tree Cover**: a set of selected nodes whose subtrees cover every leaf at least once. It is NOT an antichain — an ancestor and its descendant coexist during partial expansion. "Tree Cut" becomes the superseded historical term (CONTEXT.md).

### 2. Traversal — single global best-first heap (replaces recursive DFS)

The retrieval is one global best-first heap, not per-branch DFS:

1. Select the root first; push its children.
2. Each step: pop the child with the highest `capability(P, C_i, q)` — the direction in which its parent is *least* capable — select it, push its children (if internal), and run carry-compaction.
3. Stop when the budget is exhausted (§4) or the best remaining heap child scores below the optional quality floor.

This replaces `select_tree_cut`'s recursive DFS entirely. The online invariant is preserved: the formula uses stored emb/fidelity/loss only (ADR-0009); the prompt is embedded once; no LLM calls during traversal.

### 3. Capability formula — per-child

```
capability(P, C_i, q) = dot(emb(C_i) + fid(C_i) − emb(P), q_unit) + β · per_level_loss(P) / loss_baseline
```

*(Superseded by ADR-0023 §1 — `loss_baseline` is retired: the live form is `dot(emb(C_i) + fid(C_i) − emb(P), q_unit) + β · per_level_loss(P)`, β = 1.0, `per_level_loss = loss/(subtree_depth+1)`; `libs/core/src/capability.cpp:41-57`.)*

- Uses `per_level_loss(P)` (NOT `loss(C_i)`): clean two-role semantics — the loss term is per-parent "expand here" pressure (constant across the children of P); the directional term is the per-child "expand this one first" signal.
- `q_unit` = L2-normalized prompt embedding.

**Key mathematical finding:** the per-child directional term `emb(C_i) + fid(C_i) − emb(P)` is exactly the i-th summand of `fidelity(P) = mean_i [emb(C_i) + fid(C_i) − emb(P)]` (emb(P) is constant across i and factors out of the mean). So `dot(q_unit, fidelity(P)) = mean_i dot(q_unit, emb(C_i) + fid(C_i) − emb(P))` — the old per-parent directional signal is the MEAN of the per-child directional terms. The per-child formula picks the specific child whose direction the prompt cares about instead of averaging. It reuses all stored quantities (emb(P), emb(C_i), fid(C_i), loss(P) and subtree_depth(P) per ADR-0009); no new DP, no new storage.

**Calibration consequence:** the per-child directional term is on a different scale (a single child vector, not the mean — no cancellation, generally larger magnitude); β will likely need re-tuning; τ (if kept as an optional quality floor) is on a different quantity (per-child score, not per-parent).

### 4. Budget + carry model

- **Quality threshold is OPTIONAL.** Retrieval takes `max_tokens` (required) and an optional per-child capability threshold. Meeting EITHER stops popping: budget exhausted OR best remaining heap child scores below the threshold (heap sorted descending — if the top is below, all are — stop entirely).
- **Carry model.** The selected set is always a connected component from root. A node is **carried** iff all its children are selected (derived, not a mutation). Carried nodes stay SELECTED (keeping the connected component) but are HIDDEN from output. Final result (Tree Cover) = `selected \ carried` = leaves + internal nodes with ≥ 1 unselected child.
- **Pre-commit budget check with carry-aware delta.** Pop C_i → compute `delta = tokens(C_i) − (P newly carried ? tokens(P) : 0)` → if `result_tokens + delta ≤ max_tokens`, commit (select C_i; carry P if applicable; push C_i's children if internal) → else discard C_i. No mutation to undo. **Key property:** selecting C_i can newly carry at most ONE node — P (C_i's immediate parent) — because C_i is a child of exactly one node (tree structure); ancestors' child-set completeness is unaffected; NO cascade. The token delta is always at most two nodes.
- **Coverage invariant.** The deepest selected ancestor of any leaf is either the leaf itself (in result) or an internal node with ≥ 1 unselected child (not carried → in result). Every leaf is covered at least once.
- **Degenerate case.** The root is always selected first. If `tokens(root) > max_tokens`, return `{root}` (same last resort as before).

### 5. assemble_context — tree order, no dedup

(a) Emit in **tree order** (DFS from root), depth-indented, skipping carried nodes — NOT score order (score order would scatter). Ancestor appears first (shallow indent), descendant below (deeper indent) — reads naturally as layered detail.

(b) **No dedup** — overlap is intentional layered detail. Ancestor summary and descendant summary are DIFFERENT texts (different abstraction levels), not duplicates. Future readers will see ancestor + descendant and wonder if it is a bug — it is the design.

(c) `token_count` = sum of the **non-carried** result nodes' tokens. The `TreeCover` struct stores only non-carried nodes in tree order; carried nodes are internal to the selection algorithm and never appear in the struct.

### 6. Carry rule edge cases

(a) **Leaves are never carried** (no children to take over coverage). The carry rule applies only to internal nodes: P is carried iff `children(P) ⊆ selected`. A naive "all children selected" rule would vacuously carry leaves (∅ ⊆ selected) → no leaves in the result → wrong.

(b) **No partial-coverage carry variant.** The heap's selective popping already produces partial expansion while the unselected parent retains coverage of unexpanded branches. A partial-coverage carry would drop coverage of unselected children's leaves (violating the at-least-once invariant) and reintroduce a threshold.

### 7. Arity cap removal — FOUR code sites

1. **`enforce_arity_cap` (build-time clustering, `libs/maintain/src/clustering.cpp`):** keep Leiden sub-clustering, REMOVE forced similarity-greedy bisection + the cap check. Replace with "naturally sub-cluster": recursively Leiden-sub-cluster while Leiden makes progress, stop when it doesn't (regardless of size). A community of 500 that Leiden splits into 3 → 3 children; a community of 500 that Leiden doesn't split → 1 node with 500 children (flat, but genuinely one category).
2. **`insert_leaf` (`libs/maintain/src/insert_leaf.cpp`):** REMOVE the `is_full` check and the entire split mechanism. A frame always accepts if no better internal child. Insert never creates internal nodes (only build does), apart from the two ADR-0024 §1 cases: the born root of an empty-tree insert and the leaf-root wrap of a legacy leaf root. Remove `arity_cap` from `InsertOptions`. `DescentResult.split_needed` field and `SplitCandidate` struct become dead. (ADR-0018 §7 replaced the descent formula with the absolute-space cosine rule and, via its 2026-08-21 amendment, removed the γ-fail rule — so insert never creates internal nodes, restoring this section's position — with those same two ADR-0024 §1 exceptions.)
3. **`build_tree` convergence (`libs/maintain/src/build_tree.cpp`):** REMOVE the literal `<= 7` early-exit and the literal `7` in the degenerate guard. New rule: `1 community → root; > 1 → recurse`, with the existing 16-level cap (`kMaxLevels = 16`) as the degenerate guard. Also remove `opts.arity_cap` from `BuildOptions` and the `opts.arity_cap == 0` guard.
4. **`maintain_subtree`:** REMOVE the arity leg from the `needs_maintenance` gate. REMOVE step 2 entirely (arity anomaly regroup). REMOVE cap guards from steps 1 and 3. Remove `arity_cap` from `MaintainOptions`.

Shared constant to remove: `kDefaultArityCap = 7` in `libs/maintain/include/setr/maintain/arity.hpp`.

### 8. Meaningful hierarchy — Leiden resolution + loss-driven regroup; summarizer input truncation

- **Leiden resolution + loss-driven regroup are sufficient.** No soft target, no designed cap, no new mechanism. Hierarchy emerges from data similarity (Leiden) and deepens reactively when flatness is proven lossy (regroup). Flat is fine when genuinely one category.
- **Summarizer input truncation (NEW behavior):** when the children's total tokens exceed the LLM context window, **hard-truncate the children texts (the inputs)** to fit. This contradicts the current invariant "children's texts are ALWAYS sent full (never truncated)" (ADR-0012 C1-cap amendment / effective-budget amendment; CONTEXT.md). The Parent-Summary Size Constraint, the budget line's context clause, and the (E4) hard-truncate floor all currently key to the raw M — under truncation, M must become the **truncated total (M_sent)**, not the raw total.
- **Fairness deferred:** the order in which children texts are sent (and thus which get truncated) is a future-work item. For now, deterministic order (child creation order).
- **New config needed:** the LLM context window size must be known to trigger truncation. `TargetLLM` currently carries no context-window size.

### 9. Calibration & API

- `Calibration.tau` → `std::optional<float> tau{std::nullopt}`. Default: no quality floor (budget-only stopping). When present: per-child capability threshold.
- `capability_score` → per-child: `float capability_score(const Node &parent, const Node &child, const Embedding &q_unit, const Calibration &cal)`. Formula: `dot(q_unit, emb(child) + fid(child) − emb(parent)) + β · per_level_loss(parent) / loss_baseline`. The old per-parent `capability_score(node, q_unit, cal)` is removed. *(The `/ loss_baseline` term is superseded by ADR-0023 §1 — β = 1.0, raw `per_level_loss`.)*
- `is_capable` → removed. The quality-floor check is a one-liner in the heap loop.
- `select_tree_cut` → `select_tree_cover`, returns `TreeCover`.
- `retrieve` → returns `TreeCover`.
- `assemble_context` → takes `TreeCover`.
- β re-tuning: the default `beta{1.0f}` stays as a placeholder; re-tuning is a separate empirical task.

### 10. Determinism & tie-break

- Tie-break by `(score desc, child_id asc)`. The heap comparator compares `(capability_score, child_id)` as a pair: descending by score, ascending by child_id as tie-breaker. Matches Leiden's "lowest id wins" convention (ADR-0013). Exact float comparison (no epsilon).
- Degenerate fallback (three cases, unchanged): `max_tokens == 0` → empty; `tree.empty()` → empty; root overflow → `{root}`.

## Considered Options

- **(a) Soft target instead of hard cap** — rejected: a softer version of the same mistake; it still forces hierarchy where it isn't meaningful and adds a tuning knob on top of the cap machinery.
- **(b) Partial-coverage carry** — rejected: it drops coverage of unselected children's leaves (violating the at-least-once invariant) and reintroduces a threshold (§6b).
- **(c) Rollback-based budget fix** — rejected: overcomplicated for the carry model; the pre-commit carry-aware check is simpler and correct (no mutation to undo, no cascade). *History:* the first budget fix collapsed to the shallowest fitting ancestor, wiping earlier sibling selections — that orphaned leaves; a reviewer's common-ancestor framing was over-engineered; rollback itself was then replaced by the pre-commit carry-aware check (§4), correct exactly because the Parent-Summary Size Constraint makes carrying always a strict-or-equal saving.

## Consequences

1. **Summarizer input truncation is NEW behavior.** It contradicts the "children's texts are always sent full" invariant (ADR-0012 C1-cap amendment item 3 / effective-budget amendment item 2; CONTEXT.md). M becomes the truncated total M_sent at every site that currently keys to raw M (Parent-Summary Size Constraint, budget line's context clause, E4 hard-truncate floor). Sending order (and thus truncation fairness) is child creation order until the future-work item lands; `TargetLLM` gains a context-window-size requirement.
2. **β re-tuning needed (empirical follow-up).** The per-child directional term is on a different scale than the per-parent mean; `beta{1.0f}` is a placeholder until the calibration round.
3. **Overlap in output is intentional.** Ancestor and descendant summaries are different texts at different abstraction levels; the result is a cover, not a deduplicated set. Not a bug — note for future readers.
4. **The Parent-Summary Size Constraint's retrieval-time role shifts.** From "budget collapse is always a saving" to "carry is always a saving": carrying a node whose children are all selected never increases context cost (strict-or-equal), because the constraint keeps the hierarchy budget-monotone.
5. **Four code sites affected** (clustering, insert_leaf, build_tree, maintain_subtree) plus core retrieval (tree_cut → tree_cover, capability, context assembly). Shared constant `kDefaultArityCap` removed; `arity_cap` removed from `BuildOptions`, `InsertOptions`, `MaintainOptions`.
6. **Tests referencing `arity_cap` need updating** (build, insert, maintain suites).

## References

- ADR-0002 §2 — tree cut invariant (amended: tree cover, heap retrieval, carry model).
- ADR-0004 §2b — arity ≤ 7 hard cap (amended: removed); slice-4d arity-anomaly note and arity-cap-enforcement amendment (superseded).
- ADR-0005 §4 amendment — RC4 state machine; the arity-anomaly trigger (T4) is removed by §7 of this ADR.
- ADR-0006 §1 — capability score calibration (amended: per-child formula, optional τ).
- ADR-0009 — node data model; stored quantities (own embedding, fidelity, loss) reused by the per-child formula.
- ADR-0012 — summarizer delivery contract; the "children always sent full" invariant contradicted by §8.
- ADR-0013 — Leiden community detection; "lowest id wins" tie convention reused by the heap tie-break.
- ADR-0014 — build_tree orchestration (convergence rule amended by §7).
