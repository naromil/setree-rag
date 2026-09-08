# SETree — Architecture

**Product:** SETree (Selective Expansion Tree). **Code slug:** `setr`.
**Companion docs:** CONTEXT.md (glossary), docs/adr/0001–0024 (decision records).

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
   server process     │  mutation path: server thread enqueues      │
   (single process)  │  insert/build/reset → worker drain_once      │
   ─────────────────► │  applies mutations (sole writer; readers    │
                      │  serve the published const snapshot,        │
                      │  lock-free) → incremental_rebuild           │
                      │  (level-0 clean skip by exact member-id     │
                      │  comparison; else per-level dirty loop —    │
                      │  G1 kNN patch at every dirty level,         │
                      │  per-community natural_subcluster with      │
                      │  parent preservation, early clean stop;     │
                      │  empty oracle → cluster_hierarchy full      │
                      │  rebuild) — the fidelity DP runs inside     │
                      │  the rebuild, depths set at creation →      │
                      │  re_summarize_faithfulness_pass (faithful-  │
                      │  ness < 60 or unknown, bottom-up) → atomic  │
                      │  save_tree_with_hierarchy; repeat until     │
                      │  queue empty; staleness check (specified,   │
                      │  wiring deferred)                           │
                      └─────────────────────────────────────────────┘
```

## 2. Module topology (ADR-0007)

All libraries are static; the namespace convention is `setr::<lib>` (core uses `setr::core`).

| Directory | Target | Responsibility | Depends on |
| --- | --- | --- | --- |
| `libs/core` | `setr_core` | Domain types (Tree/Node/Embedding), abstract `Embedder` + `TreeStore` interfaces, fidelity/loss DP, capability score, tree-cover traversal, context assembly, query surface, token estimator | NOTHING (dependency-free — the online invariant is enforced as a linker error) |
| `libs/embed` | `setr_embed` | Concrete `Embedder`: all-MiniLM-L6-v2 via ONNX Runtime, hand-rolled WordPiece tokenizer | core, onnxruntime |
| `libs/store` | `setr_store` | Concrete `TreeStore`: SQLite persistence (schema, LE blob serialization, PerLevelHierarchyState per-level persistence — ADR-0023) | core, sqlite3 |
| `libs/maintain` | `setr_maintain` | TargetLLM interface + OpenAI-compatible client, `insert_leaf`, `summarize_subtree`, the incremental rebuild (`incremental_rebuild`/`cluster_hierarchy` with HIT oracle + G1 `O(level_size·d)` patching), maintenance passes (`run_maintenance_pass`/`trigger_maintain`), clustering (`knn_graph`/`natural_subcluster`), Leiden, `build_tree` | core, embed, store, libcurl, nlohmann-json |
| `libs/mcp` | `setr_mcp` | Protocol-pure MCP layer (slice B4): JSON-RPC 2.0 over stdio, newline-delimited messages; tools injected as `std::function` handlers; version negotiation (supported set exactly `{"2025-06-18"}`) | nlohmann-json ONLY (NOT core/maintain/store) |
| `apps/mcp-server` | `setr-mcp-server` | The MCP wiring app: binds embedder/store/LLM to the protocol layer via `register_default_tools` (the v0 tool surface: `retrieve`, `trigger_maintain`, `insert`, `build`, `stats`); the two dev-facing tools — `reset(archive_path?)`, an in-session store reset with an optional archive, and `setr_switch(source_path, archive_path?)`, a hot-switch of the tracked database from another setr db file — register together, in that order, via the combined `register_dev_tools` seam right after the five, outside the locked v0 surface. Startup config seam (slice B6): `config.{hpp,cpp}` loads the strict JSON calibration file (`load_config_file` + `apply_cli_overrides`, CLI > file > built-in defaults — ADR-0007 Decision 6) and wires epsilon (absolute per-child fidelity floor) and faithfulness_threshold (int [-100,100] default 60) — see apps/mcp-server/config.hpp; alpha_1/fidelity_baseline/λ_f are removed (commit 9bc6a23) | all libs |
| `apps/playground` | `setr-playground` | Smoke/demo executable | all libs |
| `apps/benchmark` | `setr-benchmark` | E15 benchmark harness: corpus reader (`corpus.{hpp,cpp}`), per-size scaling ladder over a fetched Leipzig corpus, per-rung latency proof (E14 verdict) and HNSW-mandatory decision; wires embedder + store + Target LLM (deterministic stub by default, `--llm-base-url` for the real one) to `core::retrieve`/`assemble_context` and `maintain::build_tree`; apps-sole wiring (ADR-0007 Consequence 3); exposes no MCP surface | all libs |
| `apps/inspect` | — (Bun app, no CMake target) | Read-only DB inspector (Bun + TypeScript): dumps tree shape, per-node properties, faithfulness, and health diagnostics from an existing SQLite DB (no embedder/LLM); mirrors the SqliteTreeStore load path + a read-only pre-flight probe; `host` subcommand (`bun run src/serve.ts` or the `host` CLI mode) serves the single-page web UI (public/index.html + app.js + styles.css) over loopback HTTP via Bun.serve (ADR-0016, amended 2026-09-06); never writes. Optional AI chat mode (ADR-0025): CLI REPL + web Chat tab driving a spawned setr-mcp-server, with interactive config (apps/inspect/chat.config.json) and LLM guardrails (max_tokens + context_window truncation) — the chat itself is NOT read-only. Byte-identical CLI/JSON output to the original C++ implementation, which was removed in the cutover | Bun builtins only (bun:sqlite, Bun.serve) |

**The seam:** `core` depends on nothing; `maintain` depends on `core` (never the reverse). A query-only consumer (a chat host doing only `retrieve`) links just the tiny online lib and physically cannot pull in the LLM/HNSW/Leiden machinery — the online invariant is a link-level guarantee, not a code-review catch.

## 3. Key contracts

### 3.1 Core domain

- `Node{id, text, is_leaf, own_embedding, fidelity, loss, subtree_depth, child_ids}` — each node stores ONLY its own embedding; parents derive children's via the arena (ADR-0009).
- `Tree` — flat index-based arena; `NodeId` is the arena index (stable across load/save cycles, ADR-0010); `add_node` hands out ids from a monotonic counter and returns them, and the tree maintains/exposes `size()`, `max_id()`, `leaf_count()`, `internal_count()`.
- `Embedding` — float vector + normalize/dot/cosine.
- Fidelity DP: `m(P) = mean_i (emb(child_i) + fidelity(child_i))`; `m̂(P) = 0 vector if ‖m(P)‖ < 1e-6, else m(P)/‖m(P)‖`; `fidelity(P) = m̂(P) − emb(P)`; `loss(P) = ‖fidelity(P)‖ + max(0, 1 − ‖m(P)‖) + mean_i loss(child_i)`; leaves 0/0 (ADR-0003 §2–§4 amendment, ADR-0009). `compute_fidelity_loss(tree, d_emb)` recomputes it — inside `incremental_rebuild` (before oracle recording), at build, and after insert; `subtree_depth` is set at node creation (1 + max child depth), never by a whole-tree pass in the maintenance path.
- Capability (per child): `capability(P, C_i, q) = dot(q_unit, emb(C_i) + fid(C_i) − emb(P)) + β·per_level_loss(P)` — raw `per_level_loss` (no `loss_baseline` normalization — retired by ADR-0023; `PerLevelHierarchyState` persisted atomically via `save_tree_with_hierarchy`). The directional term uses the child's unit consensus — `emb(C_i) + fid(C_i) = m̂(C_i)` — the formula itself is unchanged (ADR-0003 §2–§4 amendment). The old claim that `emb(C_i) + fid(C_i) − emb(P)` is exactly the i-th summand of `fidelity(P)`, so `dot(q_unit, fidelity(P))` was the mean of those terms, is **superseded**: normalization breaks mean-linearity. The per-child form picks the specific child the prompt's direction cares about. Stopping also honors the optional per-child quality floor τ (default off) (ADR-0003 §5, ADR-0006 §1, ADR-0017 §3, ADR-0023 §1).
### 3.2 Query surface (online)

- `retrieve(tree, embedder, cal, prompt, max_tokens, tau) → TreeCover` — embeds the prompt exactly once (fail-fast on empty prompt / empty embedding / dimension mismatch), walks a single global best-first heap greedily, selects the cover (every leaf covered at least once), carrying nodes whose children are all selected (hidden from output); stops on budget exhaustion or when the best remaining heap child scores below the optional τ; root-as-sole-representative last resort (ADR-0002 §2 note, ADR-0017 §2/§4).
- `assemble_context(cover, max_tokens) → string` — depth-indented tree-order lines, skipping carried nodes, each prefixed with a `[setr_id=N, faithfulness=XX%]` tag (faithfulness = round(100·cos(emb, centroid)) ∈ [-100,100] — centroid = emb+fid, the unit consensus (pure cosine: only direction matters) — unknown when r<1e-6; leaf 100%); fail-fast guard on corrupt over-budget multi-node covers.
- `estimate_tokens(text) = size()/4 min 1` — the shared token measure for budget and size constraint.

### 3.3 Intake (online-ish, deterministic, no LLM)

- `insert_leaf(tree, embedder, store, assertion_text) → InsertResult` — conflict-blind; globally attaches as sibling of the most similar leaf (`argmax_L cos(new_emb, emb(L))` over leaf `own_embedding`, tie → lowest leaf id, `P=parent(L_best)`; NOT level-by-level descent — a whole-tree leaf scan, `O(N_leaves·d_emb)` cosine ops per insert (e.g. 50k×384 ≈ 19M flops, <1ms Release, negligible offline; HNSW is the scale-up contract)) — no branch creation at insert (maintenance is the sole structure authority); auto-root on empty tree (born root `subtree_depth` 1); fidelity DP + save — `subtree_depth` is never recomputed on insert (new leaves are depth 0; existing depths unchanged) (ADR-0004 §3a, ADR-0018 §2 superseded).
Maintenance is the **incremental HIT-oracle rebuild** (ADR-0023, supersedes ADR-0021/ADR-0022 component rebuild): the drain loop runs the two-phase incremental rebuild — `incremental_rebuild` clean-skips when the persisted level-0 `member_ids` equal the sorted leaves (exact member-id comparison); otherwise it runs the per-level dirty loop (a level is dirty iff its member set changed or any member's clustering centroid differs component-wise by exact `!=`; level 0 uses member ids only), G1-patching the kNN graph at EVERY dirty level, rerunning `natural_subcluster` per affected community (unchanged communities reuse their old final groups), preserving unchanged final communities' old parent arena nodes (same id, children, text, embedding — zero LLM work), and stopping early at the first clean level (old oracle records at and above it are copied); an empty or unusable oracle delegates to `cluster_hierarchy` + reuse gate + fidelity DP + oracle recording (bit-identical full rebuild); the fidelity DP runs inside the rebuild and `subtree_depth` is set at parent creation — `PerLevelHierarchyState` persisted atomically with `save_tree_with_hierarchy` — then whole-tree faithfulness re-summarization (faithfulness < threshold or unknown, default 60; r<1e-6 or empty embedding → unknown per faithfulness.hpp). The component rebuild (`find_components`/`rebuild_component`/`refresh_baselines`/`loss_baseline`) and the retired RC4 local-repair machinery (`maintain_subtree`, `maintenance_sweep`, the depth-2 flatten/regroup actions) are superseded — structure is now rebuilt at dirty-level scope via the HIT oracle, not component-gated. The drain loop runs **in-process** as a queue + drain-loop worker thread (`apps/mcp-server/maintenance_worker.{hpp,cpp}`) — the worker is the **sole writer** to the tree; the server thread only enqueues mutations.
- `build_tree(leaves, embedder, llm, store, opts) → BuildResult` — LLM-free cluster loop: per level, exact kNN → Leiden → natural sub-cluster over the level's **leaf-centroids**, creating one parent per community of size ≥ 2 via a no-summarize `create_parent` (birth = mean of children); singleton communities carry forward to the next level's Leiden, and a carried singleton leaf is wrapped (1-child internal, leaf's text+embedding, zero fidelity, no LLM call) only when it becomes a child of a branch-parent (Layer Invariant, ADR-0018 §1); then a single deferred global bottom-up summarization pass; convergence to a root (ADR-0014, ADR-0017 §7, ADR-0019, ADR-0020). The clustering loop is extracted into a shared primitive (`cluster_hierarchy`) reused by the incremental rebuild (ADR-0023) and the former component rebuild.
- Incremental rebuild — the structural phase of the drain loop (ADR-0023): a level-0 clean skip by exact member-id comparison (`hierarchy.levels[0].member_ids == sorted leaves`) returns without touching the tree; otherwise a per-level loop runs from level 0 upward — each level is dirty iff its member set changed or any member's clustering centroid differs component-wise (exact `!=`; level 0 skips the centroid leg — leaf centroids are immutable), the old kNN graph is G1-patched at every dirty level (generalized add/remove/replace via the old-position map; full `knn_graph` fallback when the dirty set is large), Leiden runs over the patched graph, `natural_subcluster` reruns per affected community (unchanged communities — same member set AND same old Leiden community AND no affected member — reuse their old final groups), and materialization preserves an unchanged final community's old parent arena node (same id, children, text, embedding — zero LLM work) while mirroring `cluster_hierarchy` for new parents; a clean level (no affected member) copies the old oracle records at and above it and stops; an empty or unusable oracle delegates to `cluster_hierarchy` + the reuse gate + the fidelity DP + oracle recording (bit-identical to the full rebuild). The fidelity DP runs inside `incremental_rebuild`; `subtree_depth` is set at parent/wrapper creation (never a whole-tree pass). Interval carry-forward via `member_ids` (a carried singleton appears in every consecutive level's `member_ids`); `PerLevelHierarchyState` (per-level `member_ids`/`member_centroids`/`parent_ids`/`leiden_assignment` + kNN adjacency) persisted atomically via `save_tree_with_hierarchy`; faithfulness-gated summary reuse (former parents of the actual children + identical-children fast-path, `argmax` tie → lowest `NodeId`, threshold 60). Replaces `find_components`/`rebuild_component` and the `min_component_size = 5` floor.
- `summarize_subtree(tree, embedder, llm, opts, P) → SummarizeResult{truncated}` — offset-aware (Fb″) anchor search (children-only, scored by the raw summary embedding `cos(emb(X), fidelity(C))`, no α-gate); E4 bounded size enforcement; ≤ 2 LLM calls; never over-budget (ADR-0012).
- `run_maintenance_pass(...) → MaintainPassResult` — the two-phase drain pass: structural incremental rebuild (`incremental_rebuild` — per-level dirty loop with the G1 patch at every dirty level, affected-community recomputation with parent preservation, early clean stop; the fidelity DP is computed inside the rebuild and the oracle is recorded before the pass continues) → whole-tree faithfulness re-summarization (`re_summarize_faithfulness_pass`: faithfulness < threshold or unknown, r<1e-6 or empty embedding; faithfulness.hpp); per-node error isolation (only std::runtime_error caught), one atomic `save_tree_with_hierarchy`. Historical `refresh_baselines`/`loss_baseline` pass is retired by ADR-0023; a pass runs when the mutation queue is non-empty (implemented) or the staleness check fires — `last_mutation_at > last_maintained_at` (specified but not yet wired — see §4).
- `trigger_maintain(...)` — run the maintenance pass (no baseline refresh — ADR-0023).
- `TargetLLM` abstract interface + `OpenAiCompatibleLlm` — one client covers cloud and local via required `base_url`; bounded transient-only retries (ADR-0011).

## 4. Data flow

**Build path:** leaf assertions → embed once each → level loop (clustering LLM-free over leaf-centroids: kNN → Leiden → parents by mean child own_embeddings, singletons carried forward) → deferred global bottom-up summarization pass → root → fidelity DP → `save_tree` (subtree_depth is set at parent creation — no whole-tree depth pass). Output: a complete tree in the store.

**Query path (per prompt):** embed prompt once (~10ms) → pop children from a global best-first heap by per-child capability (least-capable-parent-first), selecting each and pushing its children → carry-compact → stop on budget or the optional quality floor → TreeCover → `assemble_context` → context string to the host. Total: P50 ≤ 100ms, P99 ≤ 1000ms.

**Maintenance path (single process, in-process worker — ADR-0023, supersedes ADR-0021):** the server thread **enqueues** each mutation (`enqueue_insert` / `enqueue_build` / `enqueue_reset`) onto a lock-free MPSC queue and never mutates the tree directly; the **in-process worker thread is the sole writer** of the live tree. The worker's drain loop **pops the whole queue (reversed into FIFO), applies the mutations to the in-memory tree, then runs one maintenance pass, repeating until empty** (`drain_once`: apply the whole queue, then one pass if an LLM is configured and an insert or a build was applied, or a pass was requested). Each pass: structural incremental rebuild (`incremental_rebuild` — level-0 clean skip by exact member-id comparison; else the per-level dirty loop with the G1 kNN patch at every dirty level, per-community `natural_subcluster` rerun with parent preservation, and early clean stop; an empty/unusable oracle delegates to the `cluster_hierarchy` full rebuild; the fidelity DP runs inside the rebuild and `subtree_depth` is set at parent creation) → `re_summarize_faithfulness_pass` (LLM-bound, faithfulness < threshold or unknown, default 60) → atomic `save_tree_with_hierarchy` (`PerLevelHierarchyState`). Historical component-rebuild `refresh_baselines`/`loss_baseline` leg is retired (ADR-0023).

## 5. Calibration
- **Auto (PerLevelHierarchyState — ADR-0023, supersedes `loss_baseline`):** `PerLevelHierarchyState` (per-Clustering-Level HIT oracle — per-level `member_ids`, `member_centroids` (≥ 1), `parent_ids`, `leiden_assignment`, final `community_assignment`, kNN adjacency, `height` — driving the per-level dirty test, G1 patching, and affected-community recomputation) persisted atomically with `save_tree_with_hierarchy` in SQLite (`nodes/edges/root/hierarchy_state`); `loss_baseline`/`fidelity_baseline`/`refresh_baselines`/`save_calibration_baselines` retired — capability is `β·per_level_loss` raw. An empty tree has no `PerLevelHierarchyState` — the store write is the atomic tree+oracle save.
- **Empirical placeholders (tuning pass on a real KB):** τ (optional quality floor, default off), β (needs re-tuning for the per-child scale; placeholder 1.0 — raw per_level_loss, ADR-0023), epsilon (absolute per-child fidelity floor), faithfulness_threshold (int [-100,100] default 60).
- **Fixed defaults:** λ_l retired (was 2.0 loss-gate; ADR-0023 removes loss_baseline gate); ε absolute 1.0 (angular, ≈ 60°); k_anchor = 3; faithfulness_threshold = 60; resolution 1.0; k = 32. Historical `refresh_baselines`/`loss_baseline` at clean builds and after component rebuilds, and `λ_f`/`α₁`/`fidelity_baseline` (commit 9bc6a23) are retired. The RC4-era parameters are retired: k_min (the LLM-facilitated clustering threshold) is removed, and Δ (depth-anomaly slack) and N (RC2 re-summary attempts) are historical with the superseded RC4 machinery, as are the RC3 anomaly-multiplier (3×) and the RC2 re_summary_floor (1.5×median) gates (ADR-0021). The incremental parameters are now the HIT oracle (`PerLevelHierarchyState`), interval carry-forward via `member_ids`, G1 patching at every dirty level, faithfulness-gated reuse, and the staleness check (specified, wiring deferred — see §4); the routine 5-minute maintenance cadence is removed.
## 6. Latency budget and invariants

| Target | Value |
| --- | --- |
| Query path P50 | ≤ 100ms |
| Query path P99 | ≤ 1000ms |
| Hard cap | 1000ms (the design breaks above it — fall back to RAPTOR-style retrieval) |

Invariants: every-leaf-covered-at-least-once tree cover (not an antichain — layered overlap is intentional); Parent-Summary Size Constraint (budget-monotone hierarchy, mechanically enforced); no target-LLM calls at query time; no arity cap (fanout naturally bounded by Leiden resolution + loss-driven regroup); determinism (identical inputs → identical trees and covers); no partial mutation on throw.

## 7. Persistence (ADR-0010)

SQLite, four tables (`nodes`, `edges`, `root`, `hierarchy_state`); little-endian blob serialization for vectors; replace-all transactional saves; hierarchy_state table persisted atomically with save_tree_with_hierarchy (ADR-0023) — calibration table retired (historical ADR-0010); nodes are remapped on load through an id→new-id map — stored ids are reachable arena ids at save time, not necessarily dense 0..N-1 (gapped-arena fix e90b932, sqlite_tree_store.cpp:377-490 remap); sidecar suffixes centralized in store_helpers.hpp `kSidecarSuffixes`. The store is the single source of truth shared between online reads and offline writes; core never writes.

## 8. Testing

20 ctest targets, zero external network (HTTP tests use an in-process TCP mock server; the ONNX smoke and the benchmark smoke tests skip with exit 77 when the model asset is absent):

core, embed_wordpiece, embed_onnx_smoke, embed_concurrency, store, maintain_llm, maintain_insert_leaf, maintain_summarize_subtree, maintain_leiden, maintain_build_tree, maintain_thread_pool_test, maintain_incremental_rebuild, maintain_fidelity_pass, maintain_cluster_hierarchy, maintain_maintenance_pass, mcp, mcp_tools, mcp_maintenance_worker, mcp_config, setr_benchmark_smoke.

The library is the unit of truth; two consumers are planned: (1) **host-embedding** — a chat host links the library and calls `retrieve` per prompt; (2) **MCP server** — a thin wrapper exposing `retrieve`, `trigger_maintain`, `insert`, `build`, and `stats` as tools (v0 MCP tool set; `expand_node` deferred). The MCP shape is BUILT (`apps/mcp-server` + `libs/mcp`, slice B4): a protocol-pure JSON-RPC 2.0-over-stdio library with tools injected as handlers, wired by the app to the concrete embedder/store/LLM. The server boots without LLM config — `trigger_maintain` and `build` then answer with an isError tool result — and serves retrieve with an empty tree when the store holds no nodes (documented discriminated catch on the store's pinned "no nodes" message). Startup calibration (slice B6) is app-owned: `apps/mcp-server/config.cpp` parses the strict JSON config (`--config` / `SETR_CONFIG`, CLI > file > built-in defaults); capability is `β·per_level_loss` raw (no `loss_baseline` — ADR-0023), epsilon is absolute, `PerLevelHierarchyState` is persisted atomically.

## 9. Decision index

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
| Incremental HIT-oracle rebuild with interval carry-forward and faithfulness-gated reuse | 0023 |
| Inspect chat mode (AI chat with agentic MCP access in setr-inspect) | 0025 |

