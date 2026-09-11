# ADR-0010: Persistence Format — SQLite with Replace-All Transactional Save and Little-Endian BLOB Serialization

**Status:** Accepted — **Note: Superseded by ADR-0023 for baseline calibration & HierarchyState** — `loss_baseline`/`save_calibration_baselines`/calibration table retired; `HierarchyState` (per-level `PerLevelHierarchyState` records, now extended with `member_ids`/`member_centroids`/`parent_ids`/`leiden_assignment`) persisted atomically with `save_tree_with_hierarchy` (see ADR-0023).
**Date:** 2026-08-06
**Source:** V0 implementation session (ses_05a7 continuation) — slice-grilling + implementation records
**Resolves:** ADR-0007 Decision 5's open question (what the SQLite storage looks like on disk).

## Context

ADR-0007 Decision 5 chose SQLite as the embedded database for tree storage. The on-disk format is a contract: it is the single source of truth shared between the online read path (query time) and the offline write path (maintenance), and it is hard to change once deployments exist. This ADR locks the schema, the serialization, and the save/load semantics implemented in slice 2 and amended in slices 4b/4d.

## Decisions

### 1. Schema — four tables

- `nodes(id INTEGER PRIMARY KEY, text TEXT NOT NULL, is_leaf INTEGER NOT NULL, fidelity BLOB NOT NULL, loss REAL NOT NULL, subtree_depth INTEGER NOT NULL, own_embedding BLOB NOT NULL)` — one row per node; vectors serialized as blobs (see §2); subtree_depth added in slice 4d (ADR-0009 §3).
- `edges(parent_id INTEGER NOT NULL, child_id INTEGER NOT NULL, child_order INTEGER NOT NULL, PRIMARY KEY(parent_id, child_id))` — sibling order preserved by child_order.
- `root(node_id INTEGER NOT NULL)` — at most one row; empty table when no tree is saved.
- `calibration(key TEXT PRIMARY KEY, value REAL NOT NULL)` — ONE row `loss_baseline` (median per-level loss over internal nodes), written by maintain's clean-state refresh (ADR-0006 — end of full builds and after component rebuilds), read at every capability evaluation (see `libs/core/include/setr/core/tree_store.hpp:33`). Historical second row `fidelity_baseline` removed by commit 9bc6a23 — on save, legacy `fidelity_baseline` row is deleted (`libs/store/src/sqlite_tree_store.cpp:513`); load of an old DB migrates the legacy row if `loss_baseline` is absent (`sqlite_tree_store.cpp:555-569`).

### 2. Serialization — stable little-endian

A `vector<float>` serializes as: u64 LE element count + that many 4-byte LE IEEE-754 floats. own_embedding is one such vector. A bounds-checked BlobReader deserializes with fail-fast descriptive errors on truncated or implausible blobs. Rationale: deterministic bytes, no float-string ambiguity, cheap round-trips; deliberately NOT JSON or text floats.

### 3. Save semantics — replace-all, transactional

`save_tree` wraps everything in BEGIN … COMMIT (ROLLBACK on any exception): DELETE all rows from nodes/edges/root, then reinsert the whole tree (DFS enumeration from root — the arena exposes no size/iteration API, and well-formed trees are fully reachable from the root). Rationale: the whole tree is always in memory during maintenance; incremental delta persistence would add complexity for no v0 benefit. Atomicity means a reader never observes a half-written tree. An empty tree is persisted as empty (a subsequent load_tree throws, per §4 — documented contract).

### 4. Load semantics — gapped-arena remap (amended by e90b932)

`load_tree` reads all node rows `ORDER BY id` into memory, then `add_node`s them in that order — the arena hands out fresh dense ids, so every stored id is remapped through an `id→new-id` map (`libs/store/src/sqlite_tree_store.cpp:377-498`). Edges and root are translated through the same map. Stored ids are reachable arena ids at save time, not necessarily dense: after a component rebuild the arena holds dead (unreferenced) nodes, so reachable ids can have gaps (e.g. `{3,4}` with `0-2` dead — the gapped-arena fix e90b932). The remap preserves correctness; a dense save makes the map an identity. `load_tree` throws `std::runtime_error` (`kEmptyStoreMessage`) when nothing was saved (or after an empty-tree save). Sidecar suffixes are centralized in `libs/store/include/setr/store/store_helpers.hpp:25` (`kSidecarSuffixes = {"-wal","-shm","-journal"}` — single source of truth for `reset`/`setr_switch`/`maintenance_worker`).

### 5. Calibration persistence (amended by 9bc6a23 — single float)

`save_calibration_baselines(float loss_baseline)` UPSERTs the single key `loss_baseline` in one transaction and deletes any legacy `fidelity_baseline` row (`libs/store/src/sqlite_tree_store.cpp:500-514`). `load_calibration_baselines() → float` returns the stored `loss_baseline`, or falls back to migrating a legacy `fidelity_baseline` row if present (old DB), or defaults to `1.0f` when absent (`sqlite_tree_store.cpp:523-571`) — safe because the capability score's loss term degrades to 0 when loss_baseline is 0 (the zero-baseline guard in capability.cpp; ADR-0006 §1). Four tables remain correct; LE blob format unchanged.

### 6. Integration details

SQLite is linked via pkg-config (`PkgConfig::SQLITE3`) because Arch ships no CMake config module. Prepared statements are RAII-guarded; every reused statement is sqlite3_reset after STEP→DONE (avoiding SQLITE_MISUSE); all SQLite failures surface as std::runtime_error with sqlite3_errmsg. Text/blob binds use SQLITE_STATIC, not SQLITE_TRANSIENT — no copy is made at bind time, so every caller must keep the bound buffer alive until the statement is finalized (the node/hierarchy writers declare their scratch buffers BEFORE the Prepared statements, and node text lives in the caller's tree, which outlives the statement; `libs/store/src/sqlite_tree_store.cpp:78-94`). That lifetime obligation is load-bearing: reordering those declarations ahead of the statements would be a use-after-free. The store writes happen inside the maintenance-side functions (insert_leaf, run_maintenance_pass, trigger_maintain, build_tree) — core is store-agnostic; the caller owns the TreeStore instance.

## Consequences

1. The on-disk format is a stability contract; future schema changes require a migration path (v0 ships the single-row `fidelity_baseline`→`loss_baseline` migration via load fallback + save cleanup).
2. Replace-all keeps the store simple and provably consistent; write cost scales with tree size, acceptable offline.
3. The DB is the shared handoff between online (read-only) and offline (write) sides of the module seam (ADR-0007): the online side never writes.
4. The gapped-arena remap (e90b932) is load-bearing: stored ids are reachable arena ids at save time, not dense arena indices — `load_tree` remaps every id through `id→new-id` so `NodeId` stays stable across save/load despite dead nodes in the append-only arena.

## Amendment 2026-09-10 — calibration table retired; schema and citations

- The `calibration(key, value)` table described in Decision 1 no longer exists for new databases (`create_schema` pruned it — ADR-0023, future-work F3); old databases' calibration rows are never read, but **nothing drops them** — no `DROP TABLE calibration` and no `DELETE FROM calibration` exists, so an upgraded DB keeps the table (a 5th table) indefinitely. The save paths delete only `nodes`/`edges`/`root`/`hierarchy_state` (`libs/store/src/sqlite_tree_store.cpp:586-608`, `:1084-1098`). The schema is the three tree tables plus `hierarchy_state`.
- The `tree_store.hpp:33` citations in Decisions 1 and 5 point at the deleted `save_calibration_baselines`/`load_calibration_baselines` accessors: `libs/core/include/setr/core/tree_store.hpp` (now 30 lines) declares only `save_tree`/`load_tree`. The path is correct, the API is not.
- Everything else stands: little-endian blob serialization, replace-all transactional saves, and the gapped-arena remap (now the shared `dense_remap`/`stored_node_ids` helper pair, applied to the `hierarchy_state` oracle ids as well — `sqlite_tree_store.cpp:449-471`).
