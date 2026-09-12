# ADR-0007: Module Structure and Library Topology

**Status:** Accepted — **Note: Superseded by ADR-0023 for baseline calibration** — `loss_baseline`/`fidelity_baseline`/`refresh_baselines`/`save_calibration_baselines` retired; capability `β·per_level_loss` raw, `HierarchyState` persisted atomically (see ADR-0023).
**Date:** 2026-08-02
**Source:** Continuation of Session `ses_05a7` — grilling-with-docs interview (module-boundary grilling)
**Amends:** ADR-0004 §1b (conflict-resolution responsibility — see Decision 9 and the amendment section)

## Context

The grilling sessions locked the full design across ADR-0001..0006: fidelity as an ambient vector with additive DP, the (Ca) capability score, the metric-gated maintenance state-machine, the (Fb″) offset-aware summarizer template, and the v0 calibration pool. What remained unspecified was the *code shape*: how the design's subsystems become libraries, where executables live, and how the online/offline invariant is enforced structurally rather than by convention. This ADR records the module-boundary grilling outcome: packaging shape, library topology, project layout, storage, calibration placement, the public query API, the target-LLM interface, the intake split, and the rename of the algorithm.

## Decisions

### 1. Name: Selective Expansion Tree (SETree)

The product name is **Selective Expansion Tree (SETree)** — short "SETree" — and the code identifiers are realigned to match: code slug `setr` (CMake targets `setr_core`, namespaces `setr::core`, include tree `libs/*/include/setr/`, binaries `setr-*`, env prefix `SETR_`). The name encodes the core design: expansion from generic context to specific detail decided at query time by need. It literally contains "Expansion", is composed of common words (RAPTOR-style), and is not a rare-word coinage. It applies to human-readable text (README intro, CONTEXT.md heading + intro, ADR titles). No identifier keeps the old slug, with the documented exceptions in CONTEXT.md (Code mapping).

### 2. Packaging shape — library-first, two deployment shapes

The project is **library-first**, not application-first: the library is the unit of truth and is consumed by two deployment shapes:

1. **Host-embedding:** auto-injection of the retrieved context on every user prompt in supported AI chats (a host app links the library and calls the per-prompt retrieval API).
2. **MCP server:** the library is wrapped as an MCP (Model Context Protocol) server exposing the retrieval as a tool.

Both are thin consumers of the same library. The query API must therefore be callable per-prompt by a host AND exposable as an MCP tool — a clean synchronous `retrieve(prompt, budget) -> tree cut` surface, plus a wrapper layer (host-injection adapter + MCP server) outside the algorithmic core. The MCP server's tool surface is the seven-tool set described in Decision 11.

Rejected: application-first (daemon/service over IPC) as the primary shape — the extraction path is a callable request→response and the in-process embedder default points to a library boundary.

### 3. Two libraries with one-way dependency — online/offline seam as a linker error

- **`setr_core`** — the ONLINE surface: embedder interface, tree read path, capability eval `dot(q_unit, emb(C_i)+fid(C_i)−emb(P)) + β·per_level_loss(P)/loss_baseline` (per-child form, ADR-0017) with `τ` optional, tree-cut greedy traversal + context assembly under budget, calibration read side (loss_baseline only — single float, `fidelity_baseline`/`alpha_1` removed by 9bc6a23 — plus τ, β, epsilon, faithfulness_threshold). Depends on **NOTHING**.
- **`setr_maintain`** — the OFFLINE surface: HNSW-Leiden build, `insert_leaf` (now global sibling-of-most-similar-leaf, c5d0c26) + fidelity/loss DP propagation to root (PD1), component-rebuild maintenance (`find_components`/`rebuild_component` + `re_summarize_faithfulness_pass` bottom-up, faithfulness < threshold or unknown) (ADR-0021), the (Fb″) offset-aware summarizer (epsilon absolute), the maintenance drain pass plus clean-state baseline refresh (`refresh_baselines` loss_baseline only), and the TargetLLM client (maintenance only). Depends on **core**, never the reverse.

This enforces ADR-0002 §6's online invariant (target LLM never invoked at query time) as a **linker error**, not a code-review catch. A query-only consumer (a chat host doing only `retrieve()`, with the tree built elsewhere) links just the small online library with no LLM/HNSW/Leiden baggage.

### 4. Library topology (final)

```
libs/
  core/      → setr_core     (domain types: tree/node/leaf/fidelity/loss; Embedder INTERFACE; TreeStore INTERFACE; capability eval; tree-cut traversal; context assembly; calibration read)  — dep-free
  embed/     → setr_embed    (Embedder impls; L1 in-process ONNX Runtime default; L2/L3 behind config)  — links core
  store/     → setr_store    (SQLite TreeStore impl: schema, migrations, prepared statements)  — links core
  maintain/  → setr_maintain (HNSW-Leiden build; insert_leaf; RC4 state-machine; (Fb″) offset-aware summarizer; maintenance pass + baseline refresh; TargetLLM interface + impls)  — links core+embed+store, never reversed
  mcp/       → setr_mcp      (MCP server: the seven-tool surface of Decision 11)
apps/
  playground/                    (the old src/main.cpp demo — moved here)
  mcp-server/                    (future: MCP server app linking libs/mcp)
```

Project layout: **one CMakeLists.txt per library directory** with `add_subdirectory()` from the root. Executables live in `apps/`, libraries in `libs/`; the old `src/` directory is retired. Apps are the only places allowed to wire concrete embedder + store + maintain together, so the online/offline seam is visible at a glance from apps.

### 5. Storage — SQLite embedded DB

Tree persistence is **SQLite** (embedded DB), not snapshot-to-RAM. Chosen for incremental writes, transactional durability, and cross-machine/proc sharing. The `TreeStore` interface lives in core (dep-free); the SQLite implementation lives in `setr_store` (schema, migrations, prepared statements) and links core. Query-only consumers may supply their own store.

### 6. Calibration config placement (Amended by 9bc6a23)

- **Static placeholders** (τ, β, epsilon, faithfulness_threshold) → **config file** (JSON) loaded at startup (see `apps/mcp-server/config.hpp:39-54`). Tunable without recompile. Historical `α₁`/`fidelity_baseline`/`lambda_fid` removed by 9bc6a23 — epsilon is now absolute (default 1.0), faithfulness leg replaces fidelity leg.
- **Dynamic baseline** (loss_baseline only — median per-level loss over internal nodes, single float — legacy `fidelity_baseline` deleted on save) → **SQLite calibration table** (single row `loss_baseline`): written by maintain's clean-state refresh (at the end of full builds and after component rebuilds), read by core at each capability eval (see `libs/core/include/setr/core/tree_store.hpp:33`, `libs/store/src/sqlite_tree_store.cpp:500-514`). Persists and shares correctly across processes.

**Config file loader placement and schema (amended).** The static placeholders are loaded at startup by `apps/mcp-server/config.{hpp,cpp}` — `load_config_file` + `apply_cli_overrides` — along with the retrieve context-budget default and build knobs:

1. **JSON via nlohmann-json** (already a pkg-config dependency of libs/mcp + libs/maintain; core stays dep-free).
2. **App-level placement.** The loader is app source (compiled into the server binary and directly into tests/mcp, the same documented deviation as `mcp_server_tools.cpp`), consistent with Consequence 3 — apps are the only wiring points.
3. **Key set.** `{calibration: {beta, tau?, epsilon, faithfulness_threshold}, default_budget, max_concurrency, context_window}` ONLY — no dead keys. `alpha_1` is rejected as unknown key (`isError` — strict loader); `fidelity_baseline`/`lambda_fid` gone. λ_loss = 2.0 stays locked in MaintainOptions defaults (`libs/maintain/include/setr/maintain/maintenance_pass.hpp:27`); faithfulness_threshold = 60 there as well. The B5 addition is exactly one key — `resolution` — still rejected by the strict schema until slice B5 lands.
4. **Precedence.** CLI > file > built-in defaults. `--config` selects the file; env fallback `SETR_CONFIG`; an empty env value means "not given" (`--config ""` is a usage error, mirroring `--db`).
5. **Strict rejection.** Unknown keys fail the boot at the top level AND inside calibration (the error names the key — `alpha_1` now fails). Counter-precedent acknowledged: MCP dispatch ignores unknown tool properties (per-call advisory) — but the startup file is server-owned; a typo would degrade every request.
6. **Epsilon/faithfulness wiring.** Epsilon is absolute (no baseline scaling) and faithfulness_threshold is the bottom-up re-summarization gate (faithfulness < threshold or unknown, int ∈ [-100,100], default 60 — see `libs/maintain/include/setr/maintain/maintenance_pass.hpp:30`). The trigger_maintain handler reads both from the live config at handler entry; no maintain-library API change (stays caller-supplied via `MaintainOptions`).

### 7. Public query API — (R3) structured cut + assembly helper

- `retrieve(prompt, budget) -> structured tree cut` — returns the structured antichain of selected nodes (summary text + path metadata). The structured form is required because a future MCP tool may expose **manual directional expansion** (human-guided descent).
- `assemble_context(cut, budget) -> string` — a thin helper producing the serialized context string.
- **Context Budget is a per-call parameter** (with a config default); hosts adapt the token window per request.
- **No API-level caching in v0** — the query path is already under budget; caching is premature optimization left to wrapper layers.

### 8. TargetLLM interface — abstract, one generic method, local+cloud impls

The `TargetLLM` interface is **abstract, in maintain** (mirrors the Embedder/TreeStore precedent). It exposes **one generic `complete()`/`chat()` method**; the role (summarize vs cluster) is a property of the prompt **template**, not of the model call (M1).

Impls (behind base-URL / endpoint configuration): **local OpenAI-compatible REST client** (v0, model runs out-of-process — llama-server/Ollama/vLLM on the same GPU-capable host), plus cloud adapters (Anthropic/OpenAI). **Zero in-process inference code lives in this repo** — the GPU hosts a separate model server; maintain talks HTTP chat-completions shape. Latency is a non-issue because maintenance was historically on a ~5min cadence (historical; routine 5-min pass removed by ADR-0021 — now event-driven drain loop + staleness check, specified/wiring deferred).

### 9. Intake split — deterministic insert, conflict resolution at maintenance time

- **intake-β** (source-material extraction from transcripts) lives in maintain.
- **intake-α** (AI-chat): the host prepares the atomic fact and calls a deterministic `insert_leaf(assertion)` API exposed by (maintain or via core interface). The insert path does: place the leaf + DP-propagate fidelity/loss to root — **pure arithmetic, no LLM, no conflict resolution**.

When two bare atomic facts conflict semantically (e.g. "used to hate Python" vs "now loves Python"), resolution happens **during maintenance** via re-clustering/re-summarization in the RC4 state-machine — NOT at insertion time.

### 10. Embedder runtime — ONNX Runtime (R-A)

The L1 in-process embedder uses **ONNX Runtime** (sentence-embedding ONNX exports: bge/gte/e5). GPU-capable host is assumed (most users run local LLMs for the maintenance-path summarization/re-clustering). The ONNX export step itself lives outside the repo; `setr_embed` is a thin wrapper.

### 11. MCP tool surface — seven registered tools

The MCP tool surface registered by `apps/mcp-server` is **seven tools**, in registration order: `retrieve`, `trigger_maintain`, `insert`, `build`, `stats`, `reset`, `setr_switch`. The earlier five-tool framing (B4/B6) and the six-tool framing (Phase 4) are superseded by this seven-tool state.

1. **Apps remain the sole wiring points** (Consequence 3, unchanged). Registration happens ONLY in `apps/mcp-server` (`register_default_tools` for the locked five-tool contract, plus the combined `register_dev_tools` seam for `reset` and `setr_switch`), never in the protocol library. The dev seam is called right after `register_default_tools` in `main.cpp`, registering `reset` first and then `setr_switch`, so the locked five-tool contract and the abstract `register_default_tools` signature are untouched. The seam takes the CONCRETE `store::SqliteTreeStore` (not the `core::TreeStore` interface) because both dev tools drive the store's lifecycle (`close()`, file deletion/replacement, `reopen()`).
2. **`insert(assertion)`** is the deterministic single-assertion intake tool — no Target LLM needed (ADR-0007 §9 intake-α; ADR-0004 §3a).
3. **`build(assertions[])`** requires the Target LLM: the same `--llm-base-url` gate as `trigger_maintain`, applied unconditionally — retrieve/insert/stats stay LLM-free. Independently of the LLM gate, the handler rejects `assertions.size() < 2` at the boundary with a pinned `isError` (`build: assertions must contain at least 2 assertions`); a single-assertion build would create a leaf root that `insert` cannot grow and `trigger_maintain` never visits (its gate is metric-only — such a root has loss 0 and empty fidelity). Build refuses a non-empty tree; a fresh `kb.db` is populated via `build`/`insert`, with no pre-existing tree required. The `build` handler computes the summarizer ε identically to `trigger_maintain` at the MCP-handler level — ε is the absolute `epsilon` (config, default 1.0; historical `ε = α₁·fidelity_baseline` superseded by 9bc6a23).
4. **`stats()`** is read-only: structural tallies plus the stored calibration baselines.
5. **`reset(archive_path?)`** is a dev-facing ADMIN tool: it optionally archives the current db, then clears the store in-session and replaces the in-memory tree with an empty arena (calibration baseline reloads as the `1.0` default — single float `loss_baseline`; historical `(1.0, 1.0)` two-baseline defaults superseded by 9bc6a23). The handler owns every boundary reject as an `isError` result: a read-only store, a blank `archive_path` (usage error, mirroring the `--config ""` strictness), an archive destination that is canonically the db or any of its `-wal`/`-shm`/`-journal` sidecars (no self-clobber), an archive destination that already exists (no clobber), and archiving a WAL-mode db (`reset supports rollback-journal dbs` — archiving is supported for rollback-journal dbs only). Failure atomicity: the archive copy happens BEFORE any destructive step; a copy failure returns an `isError` with nothing destroyed and the store still open. Post-failure recovery is reopen-or-restart: after `close()`, the sidecars are removed FIRST and the db LAST, so a mid-sequence failure leaves the old db intact and reopens it (the tree is NOT cleared); if the reopen itself fails, the store stays closed and the server MUST be restarted. In-session reset removes the restart requirement from the real-case workflow (`e2e`): the db can be cleared mid-session via the tool — with an optional archive snapshot for side-by-side comparison; `reset.sh` was removed — the in-session tool is now the sole clearing mechanism.
6. **`setr_switch(source_path, archive_path?)`** is a dev-facing ADMIN tool: it hot-switches the TRACKED database — it copies another setr db file's state into the file the server currently tracks (existing tracked data is lost; the server keeps tracking the same file path — it does NOT start tracking a different file). The handler owns every boundary reject as an `isError` result: a read-only store (`setr_switch requires a read-write store`), a blank `source_path` (usage error, mirroring the `--config ""` strictness), a source that is not a regular file (`setr_switch: source_path is not a regular file`), a source that is canonically the tracked db or any of its `-wal`/`-shm`/`-journal` sidecars (no self-clobber), an `archive_path` that is canonically the source db (the switch would clobber the very file it copies from), and a WAL-mode SOURCE (`setr_switch supports rollback-journal source dbs` — the source's `-wal` file would carry uncheckpointed pages). A source whose `load_tree` throws anything but the pinned empty-store message is refused (`setr_switch: source is not a valid setr db: <what>`). The optional `archive_path` reuses the shared `archive_current_db` helper extracted from reset — the same pinned texts as reset, prefixed with `setr_switch` (blank, tracked-db self-clobber, exists, WAL-mode store, copy failure). Pre-flight and empty-source handling: the source is opened read-only and its tree loaded BEFORE any destructive step; an empty source is legal — the switch lands on an empty tree (`setr_switch complete: tree is now empty (source=...)`). Failure atomicity: the archive copy and the source→temp copy both happen BEFORE any destructive step; a copy failure returns an `isError` with nothing destroyed and the store still open (a leftover `.switch-tmp` is intentionally tolerated — `overwrite_existing` makes the next attempt succeed). Atomic swap and reopen-or-restart recovery: the source is copied to a `.switch-tmp` sibling of the tracked db, then renamed over it (atomic on POSIX); after `close()`, the sidecars are removed FIRST and the temp is renamed over the db LAST, so a mid-sequence failure leaves the old db intact and reopens it (the tree is NOT replaced); if the reopen itself fails, the store stays closed and the server MUST be restarted. On success the in-memory `tree` is replaced by the pre-flight-loaded source tree and the calibration baselines are reloaded from the switched db (beta/tau untouched). Like `reset`, `setr_switch` is a trusted/admin surface: it copies an arbitrary client-supplied `source_path` into the tracked db (making its contents queryable via `retrieve`) and writes an optional archive — it must never be exposed to untrusted MCP clients.

## What is explicitly abandoned

- **Application-first / daemon-service packaging** — rejected as the primary shape for v0.
- **Snapshot-to-RAM tree persistence** — SQLite chosen instead.
- **In-process model serving** (llama.cpp/GGUF linked directly into maintain) — heavy dep buying nothing since maintenance isn't latency-critical.
- **Per-call API caching** in v0.
- **Earlier product name** — superseded by **SETree** (Decision 1); the code slug is `setr`.

## ADR-0004 §1b amendment — conflict-resolution responsibility

ADR-0004 §1b originally placed "synthesize a nuanced assertion / temporal markers" resolution at *insertion time*. **Amended:** the insert path (intake-α, this ADR §9) is deterministic and conflict-blind. Conflict reconciliation happens during maintenance in the RC4 re-clustering/re-summarization state-machine. Insert offers no conflict resolution.

## Consequences

1. **Online/offline invariant enforced at link time.** `setr_core` has no LLM/HNSW/Leiden/none of the maintenance stack in its dependency graph — linking failure is the enforcement mechanism, not review discipline.

2. **Core is a pure, dependency-free library** — algorithmically testable in isolation; `retrieve`/`assemble_context`/capability math can be tested with a mock embedder + mock store and no third-party deps.

3. **Apps are the only wiring points.** Concrete embedder + store + maintain get stitched together in apps; the seam is visible at a glance (query-any app links core+embed+store, maintenance-capable apps also link maintain).

4. **Storage and embedder are swappable via config/interface**, consistent with the established swappable-interface pattern (ADR-0002 §4).

5. **MCP + host-injection are thin, testable layers** rather than embedded logic — the protocol and the algorithm stay decoupled.

6. **The GPU assumption surfaces the maintenance stack's needs:** local model server (out-of-process) for summarize/cluster, plus cloud fallback, all behind one TargetLLM interface.

## References

- ADR-0001..0006: the design decisions this topology implements (fidelity ambient vector, capability (Ca), LG3 leaves, HNSW-Leiden build, M4 maintenance, RC4 state-machine, (Fb″) summarizer template, calibration pool).
- ADR-0002 §6: online invariant — structurally enforced here.
- ADR-0004 §1b: leaf granularity / refuting facts — amended here (conflict resolution).
- MCP (Model Context Protocol): the wrapper protocol for `setr_mcp`.

## Amendment 2026-09-10 — path map (ADR-0026 merge)

The `apps/mcp-server/...` and `libs/mcp` citations above are historical. Current locations:

| Cited path | Current path |
| --- | --- |
| `apps/mcp-server/config.{hpp,cpp}` (Decision 5 loader) | `apps/server/native/config.{hpp,cpp}` |
| `apps/mcp-server` registration site (Decision 11) | `apps/server/src/mcp/registry.ts` (the static 7-tool registry) + `apps/server/native/engine_ops.{hpp,cpp}` (the handlers) |
| `libs/mcp` (the protocol library) | `apps/server/src/mcp/protocol.ts` (faithful TS port) |
| `mcp-server/` in the Decision 1 layout sketch | `apps/server/` — one Bun app carrying the stdio MCP role, the `inspect` role and the `host` role |

The topology decisions themselves stand: apps are the sole wiring points, `core` still depends on nothing, and the 7-tool surface keeps its locked registration order. The `setr_engine` SHARED lib under `apps/server/native/` is the new wiring point at the C++ boundary.

### Correction 2026-09-10 — the `tree_store.hpp:33` citation above no longer resolves

Decision 6's dynamic-baseline bullet cites `libs/core/include/setr/core/tree_store.hpp:33` for the single-float `loss_baseline` persistence. That API is **deleted**: `TreeStore` (now 30 lines) declares only `save_tree`/`load_tree`, and `save_calibration_baselines`/`load_calibration_baselines`, the SQLite `calibration` table and the `loss_baseline` row are all retired by ADR-0023 (see future-work F3). The path in the citation is still right; the line and the accessors are gone. The topology decisions here are otherwise unaffected — `TreeStore` is still the abstract persistence hook in core.

### Correction 2026-09-10 — `maintenance_pass.hpp` line map (Decision 6)

Decision 6's config-key-set bullet cites `maintenance_pass.hpp:27` for "λ_loss = 2.0 stays locked in MaintainOptions defaults" and `:30` for `faithfulness_threshold = 60`. After ADR-0023, `MaintainOptions` declares only `epsilon` (`:37`), `k_anchor` (`:38`), `faithfulness_threshold` (`:39`), `resolution` (`:41`), `k_neighbors` (`:42`) and `max_concurrency` (`:43-44`) — **λ_loss/λ_l is gone entirely** (the loss-leg gate is retired), so that half of the sentence no longer has a referent. `faithfulness_threshold = 60` is still correct and now lives at `:39`.

### Amendment 2026-09-12 — the re-summarization gate is temporarily off by default

Decision 3's `setr_maintain` surface bullet and Decision 6's epsilon/faithfulness-wiring point describe the gate as active; both are **temporarily amended**. `MaintainOptions::faithfulness_gate_enabled` defaults to `false`, so only structurally incomplete nodes (empty summary text or unset `own_embedding`) are re-summarized and `true` restores the documented threshold/unknown gate. The topology decisions here are otherwise unaffected. Full note: ADR-0021, Amendment 2026-09-12.
