# ADR-0021: Event-Driven Component-Rebuild Maintenance

**Status:** Accepted
**Date:** 2026-08-23
**Source:** Design session — maintenance workflow redesign for build-consistency
**Supersedes:** ADR-0004 §3c (RC4 re-cluster authority — the LLM-facilitated clustering path and the local re-cluster of an anomalous child's subtree); ADR-0004 slice 4e items 1 and 4 (host-owned 5-minute timer and the `run_maintenance_pass` cadence); ADR-0004 Open Question "Full periodic rebuild policy"; ADR-0005 §4 (re-cluster algorithm — "Leiden always, LLM-facilitated below k_min"); ADR-0006 §3d (k_min locked at 5); ADR-0006 §5 (TP4 — the routine 5-minute maintenance LLM pass)
**Amends:** ADR-0004 §3b (trigger model — the periodic re-summary trigger is replaced by the event-driven queue + staleness check); ADR-0018 §1 (Layer Invariant — 1-child internals are transparent to the component traversal; endpoint rule); ADR-0019 (the per-level build recipe becomes a shared primitive reused by the rebuild)

## Context

Initial build and maintenance have drifted apart. `build_tree` (`libs/maintain/src/build_tree.cpp`) assembles the hierarchy deterministically and LLM-free: per level, exact `knn_graph` over the level's leaf-centroids, `leiden_communities`, `natural_subcluster`, one internal node per community of size ≥ 2 (birth own_embedding = mean of members' own_embeddings, text ""), singleton communities carried forward, a carried singleton leaf wrapped (1-child internal, ADR-0020) only when it becomes a child of a branch-parent, and all summarization deferred to one global bottom-up pass (ADR-0019). The result is a canonical shape: every internal node is a Leiden community of its children, at natural varying depths, identical for identical leaf multisets.

The RC4 maintenance state machine (ADR-0004 §3c; ADR-0005 §4) patches the tree with local moves that no build could produce: flatten (promote one grandchild up a level), regroup (re-partition an anomalous child's children over a depth-2 slice, with an LLM-facilitated clustering path below k_min = 5), RC2/RC3 metric gates. A regrouped slice is partitioned by a different clustering seed than the build; a flatten introduces depth irregularities the build recipe would never make; the LLM path produces partitions Leiden would never produce. **The tree maintenance converges to is therefore not the tree a build would produce for the same leaf multiset.**

Two findings made the gap concrete:

1. **Maintenance did not restructure in the real case.** The 2026-08-21 real-case test (future-work item E5; 30 assertions inserted into `build_2.db` via greedy-descent insert, archived at `e2e/v0_3/insert_30_after_build_2_greedy_maintained.db`) found that `trigger_maintain` did NOT restructure absorbed facts: `nodes_processed=1, regrouped=0`, tree byte-identical. One leaf-parent had absorbed 12 of the 30 facts (arity 6→20, loss 0.49→0.77) and buried them — the "room" fact was unretrievable even at budget 1000. "Maintenance is the sole structure authority" (ADR-0018 §4) presupposes maintenance actually reshapes when the metrics say so; the metric-gated machine did not reshape a subtree that demonstrably needed it.
2. **The full-rebuild policy was explicitly deferred.** ADR-0004's Open Question "Full periodic rebuild policy" was out of scope for v0 ("future ADR"). ADR-0005 §4 amendment ("deep persistent mess is a full-rebuild candidate") named the machinery but no incremental "rebuild this subtree from scratch" entry point existed (future-work item C4).

The goal of this ADR: **after maintenance converges, the tree looks like it was rebuilt using the build recipe — the same leaf multiset re-clustered by the same deterministic Leiden pipeline.** This ADR redesigns the maintenance workflow to that end.

## Decisions

### The procedure (verbatim)

The redesigned workflow, event-driven, with the maintainer as a separate process:

```
[server]   mutation arrives
           → maintainer idle?  apply (poll store, reload, mutate, persist), signal
           → maintainer busy?  queue the mutation (do NOT apply)

[maintainer] drain loop (runs until the queue is empty):
  pass:
    1. — no refresh at pass start: the pass gates on the stored
       clean-state baselines (the calibration-in; amended below)
    2. structural phase (top-down, LLM-free):
       for each lossy node P, topmost-first, not yet claimed by a component:
         traverse P's subtree:
           lossy node            → joins the component, continue
           1-child internal      → transparent, pass through
           leaf / healthy ≥2     → endpoint, preserved as-is
         if component has ≥ 5 endpoints:
           run the build_tree multi-level loop over the endpoints:
             knn_graph(centroids, k=min(32, n−1))
             → leiden_communities(γ) → natural_subcluster
             → materialize communities ≥2 as internal nodes
               (mean own_embeddings, mean centroids, text "")
             → carry singletons forward → repeat until one node remains
            splice the new hierarchy under P (P is the root of the rebuilt
            hierarchy: P adopts the primitive root's child_ids and own_embedding;
            the primitive root becomes a dead node)
            wrap leaf endpoints under branch nodes (Layer Invariant, ADR-0018 §1)
         else: skip, retry on the next event
    3. summarization phase (bottom-up, LLM-bound):
       summarize the new internal nodes + P (its children changed)
       whole-tree fidelity re-summarization (RC2 floor rule)
    4. refresh_baselines (only when a component was rebuilt —
       components_rebuilt > 0)
```

> **Amended 2026-08-24 (clean-state baselines — ADR-0006):** step 1's pass-start refresh is **removed** — the pass gates on the calibration-in (the stored clean-state baselines), so the gate never recomputes its own reference before measuring. Step 4 refreshes **only when `components_rebuilt > 0`** — a pass that only re-summarized changed content, not structure, and leaves the gate reference untouched. The baselines are a stable reference from the last clean state: under uniform degradation, per_level_loss rises relative to the fixed baseline until every node breaches the gate, the whole tree becomes one component, the rebuild's Phase-4 refresh resets the reference, and the system self-corrects. `insert_leaf` no longer refreshes; the `trigger_maintain` pre-pass refresh is removed.

> **Amended 2026-08-23 (implementation — Phases 1–5):** step 3's driver changed. The whole-tree fidelity leg is now triggered by the **fidelity-leg-only rule** — re-summarize P iff `‖fidelity(P)‖ > λ_f · fidelity_baseline` (the fidelity leg of the `needs_maintenance` gate, ADR-0006 §3), NOT the RC2 floor rule (see the Decision 7 amendment below). A whole-tree `core::compute_fidelity_loss(tree, d_emb)` runs before the fidelity pass so it gates on fresh fidelity. `MaintainPassResult` is now `{nodes_processed, components_found, components_rebuilt, components_skipped, nodes_re_summarized, errors}`; the RC2/`restructure_pending` machinery is retired.

### 1. The LLM-facilitated clustering path is removed

**Chosen:** every regroup/rebuild uses the build recipe — centroids → `knn_graph` (k = min(32, n−1)) → `leiden_communities` → `natural_subcluster` → build-style materialization. The `k_min = 5` threshold loses its purpose and is dropped. **Maintenance's structural phase is fully deterministic.**

**Rationale:** the structural phase must be build-consistent by construction. Any non-build mechanism — the LLM-facilitated cluster, the depth-2 regroup's re-purpose shape — produces a partition the build recipe would never produce, so the converge-to-build property (acceptance test below) is unattainable while they exist. `k_min`'s only remaining job was to route sets below 5 to the LLM ("Leiden's modularity is unstable on graphs that small", ADR-0006 §3d); in the redesigned workflow such a set is *skipped and retried*, never LLM-clustered (Decision 6 + Decision 12) — the small-set case the LLM path served no longer reaches a structural action. Dropping the path also drops its failure modes (cluster grammar retry, the deferral of a failed LLM cluster).

### 2. Full automation, with safety rails

**Chosen:** the workflow is fully automatic within the host cadence, driven by:

- a **churn counter** — inserts since the last rebuild — and
- a **divergence probe** — a structural check that the tree has drifted from a Leiden-buildable shape.

Both feed the host's trigger cadence. Safety rails:

- **cost caps** — max LLM calls per pass; minimum interval between full rebuilds;
- **build-then-swap atomicity** — the rebuild materializes the complete new hierarchy before splicing it into place, so a crash or LLM failure can never leave a partially-spliced tree; the swap is a single wiring step.

**Rationale:** the v0 workflow was a manual `trigger_maintain`. The whole point of this design is that the tree converges to the build shape automatically — the churn counter and divergence probe replace the operator. The safety rails bound the LLM cost of the summarization phase (every internal node the rebuild materializes becomes a summarization target) and make the rebuild safe despite the arena's append-only, no-deletion constraint: the old shape stays fully valid until the swap.

### 3. Event-driven, strictly per-mutation — the drain loop is the debouncer

**Chosen:** if the maintainer is running, additional mutations are queued, NOT applied. The queue must be fully cleared before the maintainer runs a further pass. The drain loop is the debouncer: bursts of mutations coalesce into one drain cycle.

**Rationale:** the queue serializes writes and passes — a mutation is never applied while a pass holds the in-memory tree (the store's single-writer invariant is preserved by queue serialization). A burst arriving mid-pass is fully consumed by the next pass: each drained mutation is applied exactly once, and the pass after the queue runs against the full set of accumulated changes — which is precisely what the structural phase wants (a rebuild over a larger, more informative endpoint multiset, Decision 9).

### 4. Async coordination — separate maintainer process, poll + reload

**Chosen:** the server polls the store version before each mutation and reloads tree + calibration baselines; the maintainer is a **separate process** (crash isolation). The mutation itself stays the existing deterministic path — `insert_leaf` (greedy descent, no LLM, ADR-0018 §2), persisted via `save_tree`.

**Rationale:** the store is the single source of truth (architecture.md §7); the server never applies a mutation onto a stale in-memory snapshot — it polls, reloads, and then mutates. A separate process contains a maintainer crash (the server keeps serving; the store holds the last committed tree) and contains an out-of-control maintainer (cost caps, Decision 2). The queue/busy signaling between the two processes is a mechanism concern; the contract is the drain protocol above.

> **Amended 2026-08-23 (implementation — in-process worker, host wiring):** the separate-process topology above is **superseded by an in-process queue + drain-loop worker thread** (`apps/mcp-server/maintenance_worker.{hpp,cpp}`, namespace `setr::app`). The user chose in-process over the separate-process topology: **crash isolation is traded for simplicity** — a maintainer crash now takes the whole server down (the store still holds the last committed tree), but the wiring collapses to a single process with no IPC. The drain protocol itself is unchanged.
>
> Concretely: **modifications are queued first and executed by a single-writer worker thread** — the server thread only ever enqueues (`enqueue_insert` / `enqueue_build` / `enqueue_reset`) and never mutates the tree directly; the worker is the sole writer. The drain loop **fully clears the queue, then runs one maintenance pass, repeating until empty** (`drain_once`: apply the whole queue, then one pass if an LLM is configured and an insert was applied or a pass was requested; a build alone never triggers a pass — a fresh tree is healthy). Reads are serialized with writes by a shared `tree_mutex_` held for the whole drain; the queue mutex and `tree_mutex_` are distinct and never held in a deadlock-prone order.
>
> **Modifications are async and return no synchronous result** — the MCP tool contract changed: `insert`/`build`/`trigger_maintain` now return **acks** ("insert queued" / "build queued" / "maintenance requested") instead of synchronous results. The library (`run_maintenance_pass` / `insert_leaf` / `build_tree`) is **unchanged**; only the app-level wiring is async.
>
> **The staleness check (Decision 8) is retained as specified; its wiring is deferred** — it requires the store to track timestamps (`last_mutation_at` / `last_maintained_at`), a library change out of scope for the async-worker implementation; the **per-mutation trigger is the implemented recovery mechanism**. See the Decision 8 amendment and Open items.

> **Amended 2026-08-23 (implementation — reset archive placement):** for the app-level `reset(archive_path?)` tool (ADR-0007 Phase 4), the archive-vs-destructive split is: **archiving happens synchronously in the reset handler under `tree_mutex_`** — the client receives the `archived=` result and any refusal/failure as a synchronous `isError` with the pinned error texts — and only the **destructive reset** (close store, delete db, reopen, replace the in-memory tree with an empty arena) is **enqueued to the worker** and runs asynchronously. This is how the code already behaves; recorded here to make the placement explicit.

### 5. Component membership: loss leg only

**Chosen:** a node joins the lossy component iff `per_level_loss(P) > λ_l·loss_baseline` — the loss leg of the `needs_maintenance` gate. Fidelity anomalies are handled by re-summarization, not by rebuild.

**Rationale:** the loss leg is the subtree-deviation signal ("this region is structurally wrong"), monotone under churn (ADR-0003 §3–§4) — the region that genuinely needs re-partitioning. The fidelity leg (`‖fidelity(P)‖ > λ_f·fidelity_baseline`) is a summary-vs-children drift signal — a content problem that re-summarization fixes, and rebuilding on it would re-shape constantly (every insert moves fidelity a little) without fixing the stale summary. Routing the two legs to different actions is what makes the gate honest: the loss leg drives structure, the fidelity leg drives content.

### 6. Below min-size: skip + retry

**Chosen:** a component with fewer than 5 endpoints is skipped this pass and retried on the next event.

**Rationale:** the build recipe clusters groups of at least 5 members by the established Leiden contract; on 1–4 members Leiden's modularity is too unstable to be meaningful (the same fact that justified k_min in ADR-0006 §3d). A skipped component is not lost: its loss leg stays breached, and the next event retries it — at which point it may have grown past the floor. The skip is how the workflow refuses a rebuild that would only produce a degenerate 1-node hierarchy.

### 7. Fidelity re-summarization is whole-tree

**Chosen:** the summarization phase runs a whole-tree bottom-up pass over fidelity-anomalous nodes. RC2 floor rule: a node is re-summarized when `‖fidelity(P)‖ ≥ re_summary_floor(P) = 1.5 × median({ ‖fidelity(C_i)‖ : children of P })` — the RC2 floor formula (ADR-0006 §3c), now applied as the driver of the whole-tree pass rather than a retry escalation.

**Rationale:** the structural phase can stale arbitrary summaries: P's children changed (a rebuilt component is spliced under P), a converged single node spliced into an ancestor (Decision 11). A whole-tree bottom-up pass catches every stale summary in one pass, including ancestors of spliced nodes. The old RC2 escalation — two attempts, then `restructure_needed` percolation — is obsolete: structure is now repaired by the rebuild (phase 2), so re-summarization no longer needs to escalate into a structural action; it only re-summarizes.

**Amended 2026-08-23 (implementation — Phases 1–5):** the driver of the whole-tree fidelity leg changed from the RC2 floor rule to the **fidelity-leg-only trigger**: a node P is re-summarized iff `‖fidelity(P)‖ > λ_f · fidelity_baseline` — the fidelity leg of the `needs_maintenance` gate (ADR-0006 §3) — so re-summarization and the gate agree on the same predicate. The RC2 floor formula (`1.5 × median(‖fidelity(C_i)‖)`, ADR-0006 §3c) is no longer the driver; it is historical. **No-escalation thrashing is now an accepted cost:** a node whose fidelity cannot be driven below the threshold is re-summarized every pass — there is no RC2-style escalation into a structural action. This is acceptable because structure is owned by the loss leg (the component rebuild, phase 2); the fidelity leg only ever re-summarizes.

The recompute scope also changed: a **whole-tree `core::compute_fidelity_loss(tree, d_emb)` now runs BEFORE the fidelity pass**, so the pass gates on FRESH fidelity — a stale ancestor whose children changed (a rebuilt component spliced under it, a converged node spliced into it, Decision 11) is caught, never skipped because its stored fidelity is stale. Each successful re-summarization recomputes the whole-tree DP, so a parent's gate reads fidelity that already reflects its re-summarized children (bottom-up). Distinction: the whole-tree leg recomputes every ancestor's **fidelity** (the DP), while only the target node's **summary text** is rewritten.

> **Amended 2026-08-23 (implementation — P-as-root, Decision 11):** the two splice-P-away references above are superseded. A rebuilt component is not spliced under P as a new sub-root, and no converged node is spliced into an ancestor — **P itself is the root of the rebuilt hierarchy and stays in place** (Decision 11 amendment). What still stales an ancestor: P's `own_embedding` (and children) change when it adopts the primitive root's, so P's ancestors' fidelity recomputes stale and the whole-tree leg catches them — the "P changed" rationale is unchanged, only its mechanism.

### 8. Routine 5-minute pass removed — staleness check instead

**Chosen:** the routine 5-minute maintenance LLM pass (ADR-0006 §5, TP4) is removed. A **staleness check** replaces it: on startup and periodically (a cheap, LLM-free check), if `last_mutation_at > last_maintained_at` → run a pass.

**Rationale:** the periodic pass was a scheduler-of-last-resort that fired regardless of demand — wasted LLM cycles on a quiet tree, and no faster reaction to a burst than the queue already provides. The staleness check is demand-driven and it is the **recovery guarantee**: if the process died and in-memory queue state was lost, the next startup/periodic check sees the store's `last_mutation_at` ahead of `last_maintained_at` and runs a pass anyway. The event-driven path is the front line; the staleness check closes the gap.

> **Amended 2026-08-23 (implementation — async-worker wiring):** the staleness check is **specified but not yet wired**. The **per-mutation trigger IS implemented** (the drain loop runs on queue activity), but the **startup/periodic check** (`last_mutation_at > last_maintained_at`) is **deferred**: it requires the store to track timestamps (`last_mutation_at` / `last_maintained_at`), a library change that collides with the "library unchanged" framing of the async-worker implementation. In-process, a crash loses queued mutations, and any un-passed drift persists until the next mutation — the per-mutation trigger is the recovery mechanism that IS implemented. Decision 8's *specified* guarantee stands; only its wiring is deferred. See Open items.

### 9. Rebuild = the build_tree multi-level loop, not a bare Leiden call

**Chosen:** the rebuild runs the *same* multi-level loop as `build_tree` over the component's endpoints: endpoints are atomic vertices, their centroids are the features, and the recipe is `knn_graph(centroids, k=min(32, n−1))` → `leiden_communities(γ)` → `natural_subcluster` → materialize every community ≥ 2 as an internal node (mean own_embeddings, mean centroids, text "") → carry singletons forward → repeat until one node remains. `leiden.hpp` is unchanged. **The loop is extracted from `build_tree` into a reusable primitive shared by build and rebuild.**

**Rationale:** the only way the acceptance test (below) can hold is to reuse the identical clustering on the same vertices: the same primitives (`knn_graph`, `leiden_communities`, `natural_subcluster`), the same singleton carry-forward, the same wrapper rule, the same materialization order. A "bare Leiden call" on the endpoint set would produce a flat one-level partition, not the build's multi-level hierarchy — it would not converge to a build. Extraction into a shared primitive forces build and rebuild to agree by construction; `leiden.hpp`'s contract (ADR-0013) is untouched.

> **Amended 2026-08-23 (user decision):** because endpoints are atomic vertices, a component with few but large endpoints produces a **shallow** rebuilt hierarchy (balanced by endpoint count, not leaf count) — accepted as a v0 limitation; see Open items.

### 10. One-child internals are transparent

**Chosen:** a 1-child internal node is only a Layer Invariant wrapper (ADR-0020) — the traversal passes through it automatically. **Endpoints are exactly: leaves, and healthy internal nodes with ≥ 2 children.**

**Rationale:** a 1-child internal carries no clustering information — it exists only to keep a branch-parent's children homogeneous (Layer Invariant, ADR-0018 §1). Treating it as a rebuildable region would re-wrap the same leaf and add nothing. The endpoint rule defines where the component traversal stops and what the rebuild's vertices are: leaves and healthy (≥ 2-child) internals are preserved as-is; only the lossy nodes above them are re-partitioned.

### 11. Converged single node + childless P → splice P away

**Chosen:** if the rebuild loop converges to a single node and P has no other children, P is spliced away: P's parent adopts the converged node (`child_ids` rewrite; the arena stays append-only — no deletion). If P is the root, the converged node becomes the new root. P's parent's SUMMARY TEXT goes stale (its child set changed) — the whole-tree fidelity leg (Decision 7) recomputes that ancestor's fidelity (the DP) and, if its fidelity leg fires, rewrites its summary text; it is never skipped.

**Rationale:** a P left with no other children after the splice is a redundant single-child internal that is not a wrapper — a shape the build never produces. Splicing P away makes the rebuilt region look like a build region. The arena's append-only constraint (no deletion) means "splice" is exactly a `child_ids` rewrite in P's parent; the dead node stays in the arena, unreferenced. P's parent's summary is now stale (its child set changed), and the whole-tree fidelity pass re-summarizes it — this is precisely the "P changed" case that pass exists for.

> **Amended 2026-08-23 (implementation — P-as-root):** the splice-P-away rule above is **retired**. In the implemented `rebuild_component` (`libs/maintain/include/setr/maintain/component_rebuild.hpp`), **P is the root of the rebuilt hierarchy**: P adopts the primitive root's `child_ids` and `own_embedding`, and the primitive's root becomes a **dead (unreferenced) node** left in the append-only arena. P is never spliced away, and the tree root is never rewritten — a non-root rebuild preserves the tree root. P's adopted children are homogeneous (all internal after `cluster_hierarchy`'s wrapping, or all leaves in the converged all-leaf case), so P stays a valid leaf-parent (Layer Invariant, ADR-0018 §1). P's summary goes stale (its children and own_embedding changed) — the whole-tree fidelity leg (Decision 7) recomputes it and, if its fidelity leg fires, rewrites its summary text; it is never skipped.

### 12. Min component size = 5 endpoints, configurable

**Chosen:** a component must have ≥ 5 endpoints for the rebuild to run. The floor is configurable via `SETR_CONFIG`.

**Rationale:** the build's clustering contract is meaningful for groups of ≥ 5; below the floor, Leiden's modularity on a handful of endpoints is unstable (the same reasoning that once justified k_min). The floor is also a natural scale threshold for a deployment — a knowledge base with many near-duplicate facts may want a higher floor — so it lives in the static config rather than being pinned in the library.

## Acceptance test

> **Retired 2026-08-24 (ADR-0022):** the acceptance criterion below — "the rebuilt region's partition equals the partition a fresh `build_tree` over the same leaf multiset would produce" — is **removed**. With endpoints frozen (ADR-0022), a rebuild cannot equal a full leaf rebuild exactly: endpoint subtrees are reproduced verbatim via must-link constraints, not re-clustered as flat leaves, so the rebuilt partition differs from a fresh build over the same leaf multiset by construction. The converge-to-build property is replaced by ADR-0022's weaker, achievable claim: the rebuild is **leaf-mass-aware and balanced above the endpoint roots**, with endpoint subtrees reproduced exactly. The historical text is retained below for the record.

After the workflow converges — the queue drained, the last pass finished, the staleness check clean — the rebuilt region's partition equals the partition a fresh `build_tree` over the same leaf multiset would produce. Both are deterministic; the results coincide exactly up to arena ids. This is testable: run the rebuild over a component's endpoints, run `build_tree` over the same endpoints, and compare the child-sets of every internal node (modulo the arena's append-only id allocation). The equality is by construction: the rebuild and the build share the same loop primitive (Decision 9), the same vertex set (Decision 10), the same materialization order, and the same Layer-Invariant wrapper and splice rules (Decisions 10/11).

> **Amended 2026-08-23 (implementation — P-as-root, Decision 11):** the "splice rules" above are now the **P-as-root** rule: P is the root of the rebuilt hierarchy (P adopts the primitive root's `child_ids` and `own_embedding`; the primitive root becomes a dead node); the splice-P-away rule is retired. The child-set equality claim is unaffected — it compares the rebuilt region's internal child-sets against the build's, independent of whether the converged top is P itself or a spliced-away node.

## Consequences

1. **RC4 steps 1–2 are replaced by the component rebuild.** Flatten (depth-anomaly promotion) and Regroup (RC3/flagged-child regroup) — the structural moves of the RC4 machine (ADR-0005 §4, slice 4d) — are removed. The rebuild is the only structural action, and it operates at the component (a full lossy subtree), not the depth-2 slice.

2. **RC4 step 3 becomes the whole-tree fidelity leg.** The old N=2 escalation (`restructure_needed` + flagged percolation) is replaced by the whole-tree fidelity re-summarization — triggered by the **fidelity-leg-only rule** (`‖fidelity(P)‖ > λ_f · fidelity_baseline`), not the RC2 floor rule (Decision 7 amendment, 2026-08-23). The `restructure_pending` channel in `MaintainPassResult` (`libs/maintain/include/setr/maintain/maintenance_pass.hpp`) is retired; the result is now `{nodes_processed, components_found, components_rebuilt, components_skipped, nodes_re_summarized, errors}`.

3. **The routine 5-minute cadence is gone.** No `T_period` timer; the staleness check is the only periodic component. The baseline refresh is no longer mutation-driven (ADR-0006 clean-state amendment): it runs at the end of full clean-tree builds and, in this pass, only after a component rebuild — Phase 4 refreshes only when `components_rebuilt > 0`.

4. **The maintainer is an in-process worker thread.** *(Amended 2026-08-23 — the original "separate process" consequence is superseded by the in-process queue + drain-loop worker thread, Decision 4 amendment.)* The worker thread owns the drain loop and is the sole writer to the tree; the server thread enqueues mutations and never mutates directly. This changes the deployment topology (architecture.md §4) — a single process, no IPC — and trades crash isolation for simplicity.

5. **The store single-writer invariant is preserved by queue serialization.** Mutations and passes are mutually exclusive by the protocol; the server applies only when the maintainer is idle.

6. **`build_tree` is refactored: the clustering loop becomes a shared primitive.** `build_tree` and the rebuild both call it; `leiden.hpp` is unchanged. The rebuild layer owns the root-adoption/wrapper integration (Decisions 10/11 — P is the root of the rebuilt hierarchy; the splice-P-away rule is retired, amended 2026-08-23).

7. **`k_min` is gone from the maintenance surface.** The LLM-facilitated cluster path in `maintain_subtree.cpp` disappears; the `MaintainOptions` knobs it needed (the LLM-cluster path's grammar and retry) leave with it. The `needs_maintenance` gate stays — but the two legs now route to different actions: loss → rebuild, fidelity → re-summarization.

> **Amended 2026-08-23 (user decision):** the `needs_maintenance` and `due_for_maintenance` library functions are **removed** (a separate code change from the P-as-root implementation). The gate's two predicates — the **loss leg** (`per_level_loss(P) > λ_l·loss_baseline`, the component scan's membership test, Decision 5) and the **fidelity leg** (`‖fidelity(P)‖ > λ_f·fidelity_baseline`, the whole-tree re-summarization trigger, Decision 7) — are now evaluated **inline** by the structural and re-summarization passes rather than through a shared `needs_maintenance` function. The threshold concept (ADR-0006 §3) is unchanged; only the function entry point is gone. Where this ADR says "the loss/fidelity leg of the `needs_maintenance` gate", read "the gate predicate, now evaluated inline."

8. **Summary reuse (v1).** v0 re-summarizes everything the pass touches: the new internal nodes, P, and the whole-tree fidelity leg. v1 may reuse a summary whose child id-set is unchanged (the deterministic trigger is the id-set); this is an open item, not a decision.

9. **Determinism and auditability.** The structural phase is fully deterministic (no LLM), and the acceptance test turns "looks like a build" into a checkable equality.

## Open items

- **Churn-counter threshold and divergence-probe values** (Decision 2). The exact trigger thresholds are open; they bind on a real corpus and are deferred to the calibration round.
- **Cost-cap values** (Decision 2): max LLM calls per pass and the minimum interval between full rebuilds are open and per-deployment.
- **Queue mechanics** (Decision 4). The separate-process IPC transport is **moot** — the implementation is an **in-process queue + drain-loop worker thread** (Decision 4 amendment, 2026-08-23), so there is no cross-process busy-idle signal to build. The in-process queue/drain protocol is implemented; what remains open is the **staleness-check wiring** (below), which is the only un-implemented recovery piece.
- **Summary-reuse v1** (Consequence 8). Reusing summaries with an unchanged child id-set is deferred.
- **Staleness-check period** (Decision 8). The periodic interval of the cheap check is per-deployment; the existence of the check is decided.
- **Staleness-check wiring deferred** (Decision 8). The staleness check is **specified but not yet wired** for the async-worker implementation: the **per-mutation trigger is implemented**, but the **startup/periodic check** (`last_mutation_at > last_maintained_at`) requires the store to track timestamps — a library change out of scope for the current async-worker work ("library unchanged"). In-process, a crash loses queued mutations, and any un-passed drift persists until the next mutation (the per-mutation trigger is the implemented recovery mechanism).
- **Endpoints-as-large-subtrees = accepted v0 limitation** (user decision 2026-08-23). The rebuild treats each endpoint as an **atomic vertex** (Decision 9), so a component whose endpoints are few but large subtrees produces a **shallow** rebuilt hierarchy — the hierarchy is balanced by **endpoint count**, not **leaf count** (a full leaf rebuild would be balanced by leaf count). Accepted as a v0 limitation, not implemented now: weighted-by-leaf-count or recursive leaf-dissolving rebuilds are future work (see future-work.md). **Resolved 2026-08-24 (ADR-0022):** the constrained full-dissolution rebuild dissolves endpoints to their leaves and reproduces their subtrees via Leiden must-link constraints, making the hierarchy leaf-mass-aware and balanced above the endpoint roots. The remaining future work is **adaptive cut** (recursive endpoint dissolution) — see ADR-0022 Open items.

## Cross-references

- **ADR-0004 §3b/§3c** — the dual re-summary trigger (periodic leg replaced by the queue/staleness, Decision 8; threshold leg replaced by churn + divergence, Decision 2); the RC4 re-cluster authority (superseded by Decisions 1/5/9).
- **ADR-0004 slice 4e** — host-owned scheduling: the 5-minute timer (item 1) and the `run_maintenance_pass` cadence (item 4) are superseded; `refresh_baselines` (item 2) is amended — no longer mutation-driven, it runs at the end of full clean builds and after a component rebuild (Phase 4, `components_rebuilt > 0`).
- **ADR-0004 Open Question "Full periodic rebuild policy"** — resolved by this ADR: the rebuild entry point is the component rebuild (Decision 9), not a periodic full-tree rebuild.
- **ADR-0005 §4 / slice 4d / slice 4f** — RC4 re-cluster authority and the slice-4d amendment (flatten/regroup) are superseded; slice 4f's "deep persistent mess is a full-rebuild candidate" is realized by the component rebuild.
- **ADR-0006 §3/§5** — k_min (locked at 5) and T_period (the routine 5-minute pass) are superseded; the RC2 floor rule (ADR-0006 §3c) is superseded as the whole-tree fidelity driver by the fidelity-leg-only trigger (Decision 7 amendment, 2026-08-23).
- **ADR-0018 §1/§2/§6** — the Layer Invariant (endpoint/wrapper rules, Decisions 10/11); the Descent Rule and insert's no-structure authority (unchanged); §6's pre-maintenance duplicate window (the insert-only transient duplicate — unchanged; the wrappers' permanent duplication is ADR-0020, also unchanged).
- **ADR-0019** — the build recipe (centroid clustering + deferred summarization) is the recipe the rebuild reuses (Decision 9).
- **ADR-0020** — the carried-singleton wrapper: the 1-child wrapper is transparent to the component traversal (Decision 10).
- **future-work item B2** (reference host wiring) — the "5-minute maintenance pass" scheduler is updated to the event-driven maintainer + staleness check.
- **future-work item C4** (full-rebuild repair path) — now designed and implemented (this ADR + the Phases 1–5 library implementation); the host-side drain-loop maintainer and queue protocol remain (B2).
- **future-work item E5** (real-case insert/maintain behavior) — the non-restructuring observation is addressed by the component rebuild; the absorption-vs-fragmentation tradeoff remains open.