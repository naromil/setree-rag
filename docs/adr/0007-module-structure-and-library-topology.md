# ADR-0007: Module Structure and Library Topology

**Status:** Accepted
**Date:** 2026-08-02
**Source:** Continuation of Session `ses_05a7` — grilling-with-docs interview (module-boundary grilling)
**Amends:** ADR-0004 §1b (conflict-resolution responsibility — see Decision 9 and the amendment section)

## Context

The grilling sessions locked the full design across ADR-0001..0006: fidelity as an ambient vector with additive DP, the (Ca) capability score, the metric-gated maintenance state-machine, the (Fb″) offset-aware summarizer template, and the v0 calibration pool. What remained unspecified was the *code shape*: how the design's subsystems become libraries, where executables live, and how the online/offline invariant is enforced structurally rather than by convention. This ADR records the module-boundary grilling outcome: packaging shape, library topology, project layout, storage, calibration placement, the public query API, the target-LLM interface, the intake split, and the rename of the algorithm.

## Decisions

### 1. Name: Selective Expansion Tree (SETree)

*(History)* This ADR originally recorded the algorithm's rename from its earlier working title. The name encodes the core design: expansion from generic context to specific detail decided at query time by need. It literally contains "Expansion", is composed of common words (RAPTOR-style), and is not a rare-word coinage. It applies to human-readable text (README intro, CONTEXT.md heading + intro, ADR titles).

**Realigned (2026-08-13):** the product name is **Selective Expansion Tree (SETree)** — short "SETree" — and the code identifiers have been realigned to match: code slug `setr` (CMake targets `setr_core`, namespaces `setr::core`, include tree `libs/*/include/setr/`, binaries `setr-*`, env prefix `SETR_`). The earlier note that code identifiers would keep the old slug "for now" is superseded by this realignment; no identifier keeps the old slug, with the documented exceptions in CONTEXT.md (Code mapping).

### 2. Packaging shape — library-first, two deployment shapes

The project is **library-first**, not application-first: the library is the unit of truth and is consumed by two deployment shapes:

1. **Host-embedding:** auto-injection of the retrieved context on every user prompt in supported AI chats (a host app links the library and calls the per-prompt retrieval API).
2. **MCP server:** the library is wrapped as an MCP (Model Context Protocol) server exposing the retrieval as a tool.

Both are thin consumers of the same library. The query API must therefore be callable per-prompt by a host AND exposable as an MCP tool — a clean synchronous `retrieve(prompt, budget) -> tree cut` surface, plus a wrapper layer (host-injection adapter + MCP server) outside the algorithmic core.

Rejected: application-first (daemon/service over IPC) as the primary shape — the extraction path is a callable request→response and the in-process embedder default points to a library boundary.

### 3. Two libraries with one-way dependency — online/offline seam as a linker error

- **`setr_core`** — the ONLINE surface: embedder interface, tree read path, capability eval `dot(q_unit, fidelity(P)) + β·per_level_loss(P)/loss_baseline < τ`, tree-cut greedy traversal + context assembly under budget, calibration read side (loss_baseline, fidelity_baseline, τ, β, α₁). Depends on **NOTHING**.
- **`setr_maintain`** — the OFFLINE surface: HNSW-Leiden build, synchronous insertion + fidelity/loss DP propagation to root (PD1), RC4 maintainer state-machine (`re_summarize_subtree` / `re_cluster_subtree`), the (Fb″) offset-aware summarizer, the maintenance LLM pass plus clean-state baseline refresh, and the TargetLLM client (maintenance only). Depends on **core**, never the reverse.

This enforces ADR-0002 §6's online invariant (target LLM never invoked at query time) as a **linker error**, not a code-review catch. A query-only consumer (a chat host doing only `retrieve()`, with the tree built elsewhere) links just the small online library with no LLM/HNSW/Leiden baggage.

### 4. Library topology (final)

```
libs/
  core/      → setr_core     (domain types: tree/node/leaf/fidelity/loss; Embedder INTERFACE; TreeStore INTERFACE; capability eval; tree-cut traversal; context assembly; calibration read)  — dep-free
  embed/     → setr_embed    (Embedder impls; L1 in-process ONNX Runtime default; L2/L3 behind config)  — links core
  store/     → setr_store    (SQLite TreeStore impl: schema, migrations, prepared statements)  — links core
  maintain/  → setr_maintain (HNSW-Leiden build; insert_leaf; RC4 state-machine; (Fb″) offset-aware summarizer; maintenance pass + baseline refresh; TargetLLM interface + impls)  — links core+embed+store, never reversed
  mcp/       → setr_mcp      (MCP server: retrieve + trigger_maintain tools)
apps/
  playground/                    (the old src/main.cpp demo — moved here)
  mcp-server/                    (future: MCP server app linking libs/mcp)
```

Project layout: **one CMakeLists.txt per library directory** with `add_subdirectory()` from the root. Executables live in `apps/`, libraries in `libs/`; the old `src/` directory is retired. Apps are the only places allowed to wire concrete embedder + store + maintain together, so the online/offline seam is visible at a glance from apps.

### 5. Storage — SQLite embedded DB

Tree persistence is **SQLite** (embedded DB), not snapshot-to-RAM. Chosen for incremental writes, transactional durability, and cross-machine/proc sharing. The `TreeStore` interface lives in core (dep-free); the SQLite implementation lives in `setr_store` (schema, migrations, prepared statements) and links core. Query-only consumers may supply their own store.

### 6. Calibration config placement

- **Static placeholders** (τ, β, α₁) → **config file** (TOML/JSON) loaded at startup. Tunable without recompile.
- **Dynamic baselines** (loss_baseline = median per-level loss over internal nodes, fidelity_baseline = median ‖fidelity‖ over internal nodes) → **SQLite calibration table**: written by maintain's clean-state refresh (at the end of full builds and after component rebuilds), read by core at each capability eval. Persists and shares correctly across processes.

## Amendment (slice B6): config file loader placement and schema

Date: 2026-08-08

Decision 6's static placeholders are loaded at startup by `apps/mcp-server/config.{hpp,cpp}` — `load_config_file` + `apply_cli_overrides` — along with the retrieve context-budget default:

1. **JSON via nlohmann-json** (already a pkg-config dependency of libs/mcp + libs/maintain; core stays dep-free).
2. **App-level placement.** The loader is app source (compiled into the server binary and directly into tests/mcp, the same documented deviation as `mcp_server_tools.cpp`), consistent with Consequence 3 — apps are the only wiring points.
3. **Key set.** `{calibration: {beta, tau, alpha_1}, default_budget}` ONLY — no dead keys. λ_loss/λ_fid stay locked in MaintainOptions defaults; the B5 addition is exactly one key — `resolution` — still rejected by the strict schema until slice B5 lands.
4. **Precedence.** CLI > file > built-in defaults. `--config` selects the file; env fallback `SETR_CONFIG`; an empty env value means "not given" (`--config ""` is a usage error, mirroring `--db`).
5. **Strict rejection.** Unknown keys fail the boot at the top level AND inside calibration (the error names the key). Counter-precedent acknowledged: MCP dispatch ignores unknown tool properties (per-call advisory) — but the startup file is server-owned; a typo would degrade every request.
6. **α₁ wiring.** The trigger_maintain handler computes ε = α₁ · fidelity_baseline (ADR-0006 §2a) from the live in-memory calibration at handler entry; no maintain-library API change (ε stays caller-supplied).

### 7. Public query API — (R3) structured cut + assembly helper

- `retrieve(prompt, budget) -> structured tree cut` — returns the structured antichain of selected nodes (summary text + path metadata). The structured form is required because a future MCP tool may expose **manual directional expansion** (human-guided descent).
- `assemble_context(cut, budget) -> string` — a thin helper producing the serialized context string.
- **Context Budget is a per-call parameter** (with a config default); hosts adapt the token window per request.
- **No API-level caching in v0** — the query path is already under budget; caching is premature optimization left to wrapper layers.

### 8. TargetLLM interface — abstract, one generic method, local+cloud impls

The `TargetLLM` interface is **abstract, in maintain** (mirrors the Embedder/TreeStore precedent). It exposes **one generic `complete()`/`chat()`** method; the role (summarize vs cluster) is a property of the prompt **template**, not of the model call (M1).

Impls (behind base-URL / endpoint configuration): **local OpenAI-compatible REST client** (v0, model runs out-of-process — llama-server/Ollama/vLLM on the same GPU-capable host), plus cloud adapters (Anthropic/OpenAI). **Zero in-process inference code lives in this repo** — the GPU hosts a separate model server; maintain talks HTTP chat-completions shape. Latency is a non-issue because maintenance runs on a ~5min cadence.

### 9. Intake split — deterministic insert, conflict resolution at maintenance time

- **intake-β** (source-material extraction from transcripts) lives in maintain.
- **intake-α** (AI-chat): the host prepares the atomic fact and calls a deterministic `insert_leaf(assertion)` API exposed by (maintain or via core interface). The insert path does: place the leaf + DP-propagate fidelity/loss to root — **pure arithmetic, no LLM, no conflict resolution**.

When two bare atomic facts conflict semantically (e.g. "used to hate Python" vs "now loves Python"), resolution happens **during maintenance** via re-clustering/re-summarization in the RC4 state-machine — NOT at insertion time.

### 10. Embedder runtime — ONNX Runtime (R-A)

The L1 in-process embedder uses **ONNX Runtime** (sentence-embedding ONNX exports: bge/gte/e5). GPU-capable host is assumed (most users run local LLMs for the maintenance-path summarization/re-clustering). The ONNX export step itself lives outside the repo; `setr_embed` is a thin wrapper.

## What is explicitly abandoned

- **Application-first / daemon-service packaging** — rejected as the primary shape for v0.
- **Snapshot-to-RAM tree persistence** — SQLite chosen instead.
- **In-process model serving** (llama.cpp/GGUF linked directly into maintain) — heavy dep buying nothing since maintenance isn't latency-critical.
- **Per-call API caching** in v0.
- **Earlier product name** — *(history)* superseded by **SETree** (Decision 1); the code slug is `setr`.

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

## Amendment (B4/B6): MCP tool surface — five registered tools

Date: 2026-08-08

The MCP tool surface registered by `apps/mcp-server` is extended from two names to five, in registration order: `retrieve`, `trigger_maintain`, `insert`, `build`, `stats`. This supersedes the two-tool framing in Decision 2 ("exposing the retrieval as a tool") and in Decision 4's topology listing (`mcp/ → setr_mcp (MCP server: retrieve + trigger_maintain tools)`); the original decision text is unchanged.

1. **Apps remain the sole wiring points** (Consequence 3, unchanged). Registration happens ONLY in `apps/mcp-server` (`register_default_tools`), never in the protocol library.
2. **`insert(assertion)`** is the deterministic single-assertion intake tool — no Target LLM needed (ADR-0007 §9 intake-α; ADR-0004 §3a).
3. **`build(assertions[])`** requires the Target LLM: the same `--llm-base-url` gate as `trigger_maintain`, applied unconditionally — retrieve/insert/stats stay LLM-free. Independently of the LLM gate, the handler rejects `assertions.size() < 2` at the boundary with a pinned `isError` (`build: assertions must contain at least 2 assertions`); a single-assertion build would create a leaf root that `insert` cannot grow and `trigger_maintain` never visits (its gate is metric-only — such a root has loss 0 and empty fidelity). Build refuses a non-empty tree; a fresh `kb.db` is populated via `build`/`insert`, with no pre-existing tree required.
4. **`stats()`** is read-only: structural tallies plus the stored calibration baselines.
5. **ε wiring parity.** The `build` handler computes the summarizer ε identically to `trigger_maintain` at the MCP-handler level — ε = α₁ · fidelity_baseline from the live in-memory calibration (ADR-0006 §2a; slice B6 amendment, ADR-0006:214).

## Amendment (Phase 4): MCP tool surface — sixth tool `reset`

Date: 2026-08-13

The MCP tool surface registered by `apps/mcp-server` gains a sixth tool, `reset`, in registration order `retrieve`, `trigger_maintain`, `insert`, `build`, `stats`, `reset` (6 tools). It is registered via the combined `register_dev_tools` seam — called right after `register_default_tools` in `main.cpp`, registering `reset` first and then `setr_switch` — so the locked five-tool contract and the abstract `register_default_tools` signature are untouched. The seam takes the CONCRETE `store::SqliteTreeStore` (not the `core::TreeStore` interface) because reset drives the store's lifecycle: `close()`, file deletion, `reopen()`.

1. **`reset(archive_path?)`** is a dev-facing ADMIN tool: it optionally archives the current db, then clears the store in-session and replaces the in-memory tree with an empty arena (calibration baselines reload as the (1.0, 1.0) defaults). The handler owns every boundary reject as an `isError` result: a read-only store, a blank `archive_path` (usage error, mirroring the `--config ""` strictness), an archive destination that is canonically the db or any of its `-wal`/`-shm`/`-journal` sidecars (no self-clobber), an archive destination that already exists (no clobber), and archiving a WAL-mode db (`reset supports rollback-journal dbs` — archiving is supported for rollback-journal dbs only).
2. **Failure atomicity.** The archive copy happens BEFORE any destructive step; a copy failure returns an `isError` with nothing destroyed and the store still open.
3. **Post-failure recovery is reopen-or-restart.** After `close()`, the sidecars are removed FIRST and the db LAST, so a mid-sequence failure leaves the old db intact and reopens it (the tree is NOT cleared); if the reopen itself fails, the store stays closed and the server MUST be restarted.
4. **In-session reset removes the restart requirement** from the real-case workflow (`e2e`): the db can be cleared mid-session via the tool — with an optional archive snapshot for side-by-side comparison; `reset.sh` was removed on 2026-08-15 — the in-session tool is now the sole clearing mechanism.

## Amendment (Phase 5): MCP tool surface — seventh tool `setr_switch`

Date: 2026-08-18

The MCP tool surface registered by `apps/mcp-server` gains a seventh tool, `setr_switch`, in registration order `retrieve`, `trigger_maintain`, `insert`, `build`, `stats`, `reset`, `setr_switch` (7 tools). It is registered via the combined `register_dev_tools` seam — called right after `register_default_tools` in `main.cpp`, registering `reset` first and then `setr_switch` — so the locked five-tool contract and the abstract `register_default_tools` signature are untouched. The seam takes the CONCRETE `store::SqliteTreeStore` (not the `core::TreeStore` interface) because switch drives the store's lifecycle: `close()`, file replacement, `reopen()`.

1. **`setr_switch(source_path, archive_path?)`** is a dev-facing ADMIN tool: it hot-switches the TRACKED database — it copies another setr db file's state into the file the server currently tracks (existing tracked data is lost; the server keeps tracking the same file path — it does NOT start tracking a different file). The handler owns every boundary reject as an `isError` result: a read-only store (`setr_switch requires a read-write store`), a blank `source_path` (usage error, mirroring the `--config ""` strictness), a source that is not a regular file (`setr_switch: source_path is not a regular file`), a source that is canonically the tracked db or any of its `-wal`/`-shm`/`-journal` sidecars (no self-clobber), an `archive_path` that is canonically the source db (the switch would clobber the very file it copies from), and a WAL-mode SOURCE (`setr_switch supports rollback-journal source dbs` — the source's `-wal` file would carry uncheckpointed pages). A source whose `load_tree` throws anything but the pinned empty-store message is refused (`setr_switch: source is not a valid setr db: <what>`).
2. **Archive reuse.** The optional `archive_path` reuses the shared `archive_current_db` helper extracted from reset — the same pinned texts as reset, prefixed with `setr_switch` (blank, tracked-db self-clobber, exists, WAL-mode store, copy failure).
3. **Pre-flight and empty-source handling.** The source is opened read-only and its tree loaded BEFORE any destructive step; an empty source is legal — the switch lands on an empty tree (`setr_switch complete: tree is now empty (source=...)`).
4. **Failure atomicity.** The archive copy and the source→temp copy both happen BEFORE any destructive step; a copy failure returns an `isError` with nothing destroyed and the store still open (a leftover `.switch-tmp` is intentionally tolerated — `overwrite_existing` makes the next attempt succeed).
5. **Atomic swap and reopen-or-restart recovery.** The source is copied to a `.switch-tmp` sibling of the tracked db, then renamed over it (atomic on POSIX). After `close()`, the sidecars are removed FIRST and the temp is renamed over the db LAST, so a mid-sequence failure leaves the old db intact and reopens it (the tree is NOT replaced); if the reopen itself fails, the store stays closed and the server MUST be restarted. On success the in-memory `tree` is replaced by the pre-flight-loaded source tree and the calibration baselines are reloaded from the switched db (beta/tau untouched).
6. **Trusted/admin surface.** Like `reset`, `setr_switch` is a trusted/admin surface: it copies an arbitrary client-supplied `source_path` into the tracked db (making its contents queryable via `retrieve`) and writes an optional archive — it must never be exposed to untrusted MCP clients.
