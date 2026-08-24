# SETree — Architecture

**Product:** SETree (Selective Expansion Tree). **Code slug:** `setr`.
**Companion docs:** CONTEXT.md (glossary), docs/algorithm.md (the algorithm top to bottom, with every debated decision), docs/adr/0001–0019 (decision records).

## 1. Overview

SETree is a retrieval algorithm for LLMs that organizes a user knowledge base into a **hierarchical summary tree** and, at query time, produces a coherent context by selecting a **tree cover** through that tree — greedily expanding, from a single global best-first heap, the child whose parent is least capable in the direction the prompt cares about — until the context budget is reached. Extraction is fast (query path P50 ≤ 100ms, hard cap 1000ms) and the target LLM is **never invoked at query time** (online invariant, ADR-0002 §6). Maintenance (summarization, re-clustering, calibration) runs offline, driven by an AI maintainer.

```text
                      ┌─────────────────────────────────────────────┐
   host app / MCP     │  query path (online, ≤1000ms hard cap)      │
   ─────────────────► │  retrieve() → tree cover → assemble_context()  │
                      └─────────────────────────────────────────────┘
                                        │ reads (never writes)
                                        ▼
                      ┌─────────────────────────────────────────────┐
                      │  SQLite TreeStore (single source of truth)  │
                      └─────────────────────────────────────────────┘
                                        ▲ writes (single-writer —
                                        │  the queue serializes them)
                      ┌─────────────────────────────────────────────┐
   server process     │  mutation path: enqueue → worker applies    │
   (single process)  │  (sole writer); reads serialized by mutex    │
   ─────────────────► │                                             │
                      │  worker drain loop: apply queue → one pass  │
                      │  (component rebuild (LLM-free) → whole-tree │
                      │  fidelity re-summarization → refresh_basi-   │
                      │  nes if a component was rebuilt), repeat     │
                      │  until empty; staleness check (specified,   │
                      │  wiring deferred)                           │
                      └─────────────────────────────────────────────┘
```

## 2. Module topology (ADR-0007)

All libraries are static; the namespace convention is `setr::<lib>` (core uses `setr::core`).

| Directory | Target | Responsibility | Depends on |
| --- | --- | --- | --- |
| `libs/core` | `setr_core` | Domain types (Tree/Node/Embedding), abstract `Embedder` + `TreeStore` interfaces, fidelity/loss DP, capability score, tree-cover traversal, context assembly, query surface, token estimator | NOTHING (dependency-free — the online invariant is enforced as a linker error) |
| `libs/embed` | `setr_embed` | Concrete `Embedder`: all-MiniLM-L6-v2 via ONNX Runtime, hand-rolled WordPiece tokenizer | core, onnxruntime |
| `libs/store` | `setr_store` | Concrete `TreeStore`: SQLite persistence (schema, LE blob serialization, calibration table) | core, sqlite3 |
| `libs/maintain` | `setr_maintain` | TargetLLM interface + OpenAI-compatible client, `insert_leaf`, `summarize_subtree`, RC4 state machine (`maintain_subtree`/`maintenance_sweep`), maintenance passes (`refresh_baselines`/`run_maintenance_pass`/`trigger_maintain`), clustering (`knn_graph`/`natural_subcluster`), Leiden, `build_tree` | core, embed, store, libcurl, nlohmann-json |
| `libs/mcp` | `setr_mcp` | Protocol-pure MCP layer (slice B4): JSON-RPC 2.0 over stdio, newline-delimited messages; tools injected as `std::function` handlers; version negotiation (supported set exactly `{"2025-06-18"}`) | nlohmann-json ONLY (NOT core/maintain/store) |
| `apps/mcp-server` | `setr-mcp-server` | The MCP wiring app: binds embedder/store/LLM to the protocol layer via `register_default_tools` (the v0 tool surface: `retrieve`, `trigger_maintain`, `insert`, `build`, `stats`); the two dev-facing tools — `reset(archive_path?)`, an in-session store reset with an optional archive, and `setr_switch(source_path, archive_path?)`, a hot-switch of the tracked database from another setr db file — register together, in that order, via the combined `register_dev_tools` seam right after the five, outside the locked v0 surface. Startup config seam (slice B6): `config.{hpp,cpp}` loads the strict JSON calibration file (`load_config_file` + `apply_cli_overrides`, CLI > file > built-in defaults — ADR-0007 Decision 6) and wires α₁ into the trigger_maintain ε gate (ε = α₁ · fidelity_baseline, ADR-0006 §2a) | all libs |
| `apps/playground` | `setr-playground` | Smoke/demo executable | all libs |
| `apps/benchmark` | `setr-benchmark` | E15 benchmark harness: corpus reader (`corpus.{hpp,cpp}`), per-size scaling ladder over a fetched Leipzig corpus, per-rung latency proof (E14 verdict) and HNSW-mandatory decision; wires embedder + store + Target LLM (deterministic stub by default, `--llm-base-url` for the real one) to `core::retrieve`/`assemble_context` and `maintain::build_tree`; apps-sole wiring (ADR-0007 Consequence 3); exposes no MCP surface | all libs |
| `apps/inspect` | `setr-inspect` | Read-only DB inspector: dumps tree shape, per-node properties, calibration baselines and health diagnostics from an existing SQLite DB (no embedder/LLM); uses the SqliteTreeStore seam + a read-only pre-flight probe; `host` subcommand serves an embedded single-page web UI (web_page.hpp) over loopback HTTP — hand-rolled POSIX sockets, no new dependencies (ADR-0016); never writes | core, store, nlohmann-json, Threads |

**The seam:** `core` depends on nothing; `maintain` depends on `core` (never the reverse). A query-only consumer (a chat host doing only `retrieve`) links just the tiny online lib and physically cannot pull in the LLM/HNSW/Leiden machinery — the online invariant is a link-level guarantee, not a code-review catch.

## 3. Key contracts

### 3.1 Core domain

- `Node{id, text, is_leaf, own_embedding, fidelity, loss, subtree_depth, child_ids}` — each node stores ONLY its own embedding; parents derive children's via the arena (ADR-0009).
- `Tree` — flat index-based arena; `NodeId` is the arena index (stable across load/save cycles, ADR-0010); `add_node` hands out ids from a monotonic counter and returns them, and the tree maintains/exposes `size()`, `max_id()`, `leaf_count()`, `internal_count()`.
- `Embedding` — float vector + normalize/dot/cosine.
- Fidelity DP: `fidelity(P) = mean_i emb(child_i) − emb(P) + mean_i fidelity(child_i)`; `loss(P) = ‖fidelity(P)‖ + mean_i loss(child_i)`; leaves 0/0 (ADR-0003, ADR-0009). Whole-tree recompute `compute_fidelity_loss(tree, d_emb)` + `compute_subtree_depths(tree)` after every change.
- Capability (per child): `capability(P, C_i, q) = dot(q_unit, emb(C_i) + fid(C_i) − emb(P)) + β·per_level_loss(P)/loss_baseline` — the per-child directional term `emb(C_i) + fid(C_i) − emb(P)` is exactly the i-th summand of `fidelity(P)`, so `dot(q_unit, fidelity(P))` is the mean of those terms; the per-child form picks the specific child the prompt's direction cares about. Stopping also honors the optional per-child quality floor τ (default off); zero-baseline guard (loss term → 0, no NaN) (ADR-0003 §5, ADR-0006 §1, ADR-0017 §3).

### 3.2 Query surface (online)

- `retrieve(tree, embedder, cal, prompt, max_tokens, tau) → TreeCover` — embeds the prompt exactly once, walks a single global best-first heap greedily, selects the cover (every leaf covered at least once), carrying nodes whose children are all selected (hidden from output); stops on budget exhaustion or when the best remaining heap child scores below the optional τ; root-as-sole-representative last resort (ADR-0002 §2 note, ADR-0017 §2/§4).
- `assemble_context(cover, max_tokens) → string` — depth-indented tree-order lines, skipping carried nodes; fail-fast guard on corrupt over-budget multi-node covers.
- `estimate_tokens(text) = size()/4 min 1` — the shared token measure for budget and size constraint.

### 3.3 Intake (online-ish, deterministic, no LLM)

- `insert_leaf(tree, embedder, store, assertion_text) → InsertResult` — conflict-blind; greedy max-cos descent to a leaf-parent (no branch creation at insert — maintenance is the sole structure authority); auto-root on empty tree; DP + depths + save (ADR-0004 §3a, ADR-0018 §2 amended).

### 3.4 Maintenance (offline, AI maintainer)

*(ADR-0021: the RC4 local-repair machinery below — `maintain_subtree`, `maintenance_sweep`, the `run_maintenance_pass` cadence — is superseded by the event-driven component rebuild: the drain loop runs the structural phase (component rebuild over lossy regions, build-tree loop) → whole-tree fidelity re-summarization → `refresh_baselines` (after a component rebuild). The functions below remain the historical entry points until the rebuild lands.)* *(Host wiring (ADR-0021 Decision 4 amendment): the drain loop runs **in-process** as a queue + drain-loop worker thread (`apps/mcp-server/maintenance_worker.{hpp,cpp}`) — the worker is the **sole writer** to the tree; the server thread only enqueues mutations, and reads are serialized with writes by a shared `tree_mutex_`. Modifications are async and return acks, not results.)*

- `build_tree(leaves, embedder, llm, store, opts) → BuildResult` — LLM-free cluster loop: per level, exact kNN → Leiden → natural sub-cluster over the level's **leaf-centroids**, creating one parent per community of size ≥ 2 via a no-summarize `create_parent` (birth = mean of children); singleton communities carry forward to the next level's Leiden, and a carried singleton leaf is wrapped (1-child internal, leaf's text+embedding, zero fidelity, no LLM call) only when it becomes a child of a branch-parent (Layer Invariant, ADR-0018 §1); then a single deferred global bottom-up summarization pass; convergence to a root (ADR-0014, ADR-0017 §7, ADR-0019, ADR-0020). *(ADR-0021: the clustering loop is extracted into a shared primitive reused by the component rebuild.)*
- **The component rebuild (ADR-0021, ADR-0022)** — the structural phase of the drain loop: for each lossy node P (topmost-first, not yet claimed), traverse its subtree — lossy nodes join the component, 1-child internals are transparent (wrappers), leaves and healthy ≥ 2-child nodes are endpoints; a component with ≥ 5 endpoints is re-clustered by the `build_tree` multi-level loop, **P is the root of the rebuilt hierarchy** (P adopts the primitive root's children and own_embedding; the primitive root becomes a dead node in the append-only arena — the splice-P-away rule is retired), and leaf endpoints that become children of branch-parents are wrapped (Layer Invariant). *(ADR-0022: the rebuild is endpoint-aware — internal endpoints are dissolved to their leaves and their subtrees reproduced exactly via Leiden must-link constraints, so the hierarchy is leaf-mass-aware and balanced above the endpoint roots; reproduced nodes are never re-summarized.)*
- `summarize_subtree(tree, embedder, llm, opts, P) → SummarizeResult{truncated}` — offset-aware (Fb″) anchor search (children-only, scored by the raw summary embedding `cos(emb(X), fidelity(C))`, no α-gate); E4 bounded size enforcement; ≤ 2 LLM calls; never over-budget (ADR-0012).
- `maintain_subtree(tree, embedder, llm, opts, P, flagged) → MaintainResult` — three triggers (depth→flatten, RC3/flag→regroup, RC2→restructure_needed); one structural action per call. *(Superseded by ADR-0021: structure is now rebuilt at component scope, not depth-2 patched.)*
- `maintenance_sweep(...)` — post-order, flag percolation, gate = `needs_maintenance`. *(Superseded by ADR-0021; the `needs_maintenance` function is removed — the gate's two legs are now evaluated inline: the loss leg selects rebuild components, the fidelity leg selects whole-tree re-summarization targets.)*
- `refresh_baselines(tree, store, cal) → Calibration` — internal-node medians (per-level loss, ‖fidelity‖), refreshed at the end of full clean-tree builds and after a component rebuild (Phase 4, `components_rebuilt > 0`) → loss_baseline/fidelity_baseline persisted. *(ADR-0006: no longer mutation-driven — not after insert, not at pass start, not in trigger_maintain; the baselines are a stable clean-state reference.)*
- `run_maintenance_pass(...) → MaintainPassResult` — per-node error isolation (only std::runtime_error caught), one save per pass. *(ADR-0021: the 5-min cadence is removed; a pass runs when the mutation queue is non-empty (implemented) or the staleness check fires — `last_mutation_at > last_maintained_at` (specified but not yet wired — see §4).)*
- `trigger_maintain(...)` — run the maintenance pass against the stored clean-state calibration (no pre-pass refresh — the gates run against the stable baselines, not against medians recomputed from the tree the pass is about to judge).
- `TargetLLM` abstract interface + `OpenAiCompatibleLlm` — one client covers cloud and local via required `base_url`; bounded transient-only retries (ADR-0011).

## 4. Data flow

**Build path:** leaf assertions → embed once each → level loop (clustering LLM-free over leaf-centroids: kNN → Leiden → parents by mean child centroid, singletons carried forward) → deferred global bottom-up summarization pass → root → whole-tree depths → `save_tree`. Output: a complete tree in the store.

**Query path (per prompt):** embed prompt once (~10ms) → pop children from a global best-first heap by per-child capability (least-capable-parent-first), selecting each and pushing its children → carry-compact → stop on budget or the optional quality floor → TreeCover → `assemble_context` → context string to the host. Total: P50 ≤ 100ms, P99 ≤ 1000ms.

**Maintenance path (single process, in-process worker — ADR-0021):** the server thread **enqueues** each mutation (`enqueue_insert` / `enqueue_build` / `enqueue_reset`) and never mutates the tree directly; the **in-process worker thread is the sole writer**. The worker's drain loop **fully clears the queue, then runs one maintenance pass, repeating until empty** (`drain_once`: apply the whole queue, then one pass if an LLM is configured and an insert was applied or a pass was requested; a build alone never triggers a pass). Each pass: structural component rebuild (top-down, LLM-free: lossy components over their endpoints, re-clustered with the `build_tree` loop) → whole-tree fidelity re-summarization (LLM-bound, fidelity-leg-only trigger) → `refresh_baselines` (only when a component was rebuilt — `components_rebuilt > 0`). Reads are serialized with writes by a shared `tree_mutex_` held for the whole drain; the queue mutex and `tree_mutex_` are distinct and never held in a deadlock-prone order. The staleness check (`last_mutation_at > last_maintained_at`, startup + periodic) is the *specified* recovery guarantee — **its wiring is deferred**: it needs the store to track timestamps, a library change out of scope for the async-worker implementation; the per-mutation trigger is the implemented recovery mechanism, so in-process a crash loses queued mutations and any un-passed drift persists until the next mutation. The routine 5-minute pass is removed. `insert_leaf` remains synchronous on each new atomic fact (pure arithmetic + save).

**App-level reset (`reset(archive_path?)`, async-worker wiring):** archiving happens **synchronously in the reset handler under `tree_mutex_`** — the client receives the `archived=` result and any refusal/failure as a synchronous `isError` with the pinned error texts — and only the **destructive reset** (close store, delete db, reopen, replace the in-memory tree with an empty arena) is **enqueued to the worker** and runs asynchronously (ADR-0021, reset archive placement).

## 5. Calibration

- **Auto (clean-state refresh):** `loss_baseline` (median per-level loss), `fidelity_baseline` (median ‖fidelity‖) — refreshed at the end of full clean-tree builds and after a component rebuild (Phase 4, `components_rebuilt > 0`); medians over internal nodes, persisted to the calibration table.
- **Empirical placeholders (tuning pass on a real KB):** τ (optional quality floor, default off), β (needs re-tuning for the per-child scale), α₁.
- **Fixed defaults:** λ_l = λ_f = 2.0; ε = α₁·fidelity_baseline; k_anchor = 3; anomaly-multiplier 3× (local sibling median); N = 2; k_min = 5; re_summary_floor 1.5×; Δ = 1; resolution 1.0; k = 32; baselines refresh at the end of clean builds and after component rebuilds. *(ADR-0021: k_min is removed (the LLM-facilitated path is gone); Δ and N are historical (the RC4 machinery is superseded); the routine 5-minute maintenance cadence is removed — the component floor (5 endpoints, SETR_CONFIG), the staleness check (specified, wiring deferred — see §4), and the cost caps are the new maintenance parameters.)*

## 6. Latency budget and invariants

| Target | Value |
| --- | --- |
| Query path P50 | ≤ 100ms |
| Query path P99 | ≤ 1000ms |
| Hard cap | 1000ms (the design breaks above it — fall back to RAPTOR-style retrieval) |

Invariants: every-leaf-covered-at-least-once tree cover (not an antichain — layered overlap is intentional); Parent-Summary Size Constraint (budget-monotone hierarchy, mechanically enforced); no target-LLM calls at query time; no arity cap (fanout naturally bounded by Leiden resolution + loss-driven regroup); determinism (identical inputs → identical trees and covers); no partial mutation on throw.

## 7. Persistence (ADR-0010)

SQLite, four tables (`nodes`, `edges`, `root`, `calibration`); little-endian blob serialization for vectors; replace-all transactional saves; arena-index invariant on load. The store is the single source of truth shared between online reads and offline writes; core never writes.

## 8. Testing

21 ctest targets, zero external network (HTTP tests use an in-process TCP mock server; the ONNX smoke and the benchmark smoke tests skip with exit 77 when the model asset is absent):

core, embed_wordpiece, embed_onnx_smoke, store, maintain_llm, maintain_insert_leaf, maintain_summarize_subtree, maintain_leiden, maintain_build_tree, maintain_thread_pool_test, maintain_component_rebuild, maintain_fidelity_pass, maintain_cluster_hierarchy, maintain_maintenance_pass, mcp, mcp_tools, mcp_maintenance_worker, mcp_config, setr_inspect_test, setr_host_test, setr_benchmark_smoke.

## 9. Deployment shapes (ADR-0007)

The library is the unit of truth; two consumers are planned: (1) **host-embedding** — a chat host links the library and calls `retrieve` per prompt; (2) **MCP server** — a thin wrapper exposing `retrieve`, `trigger_maintain`, `insert`, `build`, and `stats` as tools (v0 MCP tool set; `expand_node` deferred). The MCP shape is BUILT (`apps/mcp-server` + `libs/mcp`, slice B4): a protocol-pure JSON-RPC 2.0-over-stdio library with tools injected as handlers, wired by the app to the concrete embedder/store/LLM. The server boots without LLM config — `trigger_maintain` and `build` then answer with an isError tool result — and serves retrieve with an empty tree when the store holds no nodes (documented discriminated catch on the store's pinned "no nodes" message). Startup calibration (slice B6) is app-owned: `apps/mcp-server/config.cpp` parses the strict JSON config (`--config` / `SETR_CONFIG`, CLI > file > built-in defaults) and hands the merged α₁ to `register_default_tools`, whose `trigger_maintain` handler gates the offset-aware anchors at ε = α₁ · fidelity_baseline (ADR-0006 §2a).
