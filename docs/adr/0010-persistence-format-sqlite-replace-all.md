# ADR-0010: Persistence Format — SQLite with Replace-All Transactional Save and Little-Endian BLOB Serialization

**Status:** Accepted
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
- `calibration(key TEXT PRIMARY KEY, value REAL NOT NULL)` — rows 'loss_baseline' (median per-level loss over internal nodes) and 'fidelity_baseline' (median ‖fidelity‖ over internal nodes), written by maintain's clean-state refresh (ADR-0006 — end of full builds and after component rebuilds), read at every capability evaluation.

### 2. Serialization — stable little-endian

A `vector<float>` serializes as: u64 LE element count + that many 4-byte LE IEEE-754 floats. own_embedding is one such vector. A bounds-checked BlobReader deserializes with fail-fast descriptive errors on truncated or implausible blobs. Rationale: deterministic bytes, no float-string ambiguity, cheap round-trips; deliberately NOT JSON or text floats.

### 3. Save semantics — replace-all, transactional

`save_tree` wraps everything in BEGIN … COMMIT (ROLLBACK on any exception): DELETE all rows from nodes/edges/root, then reinsert the whole tree (DFS enumeration from root — the arena exposes no size/iteration API, and well-formed trees are fully reachable from the root). Rationale: the whole tree is always in memory during maintenance; incremental delta persistence would add complexity for no v0 benefit. Atomicity means a reader never observes a half-written tree. An empty tree is persisted as empty (a subsequent load_tree throws, per §4 — documented contract).

### 4. Load semantics — arena-index invariant

`load_tree` reads nodes ORDER BY id and add_node's them in that order, so the in-memory arena index equals the stored id; edges are attached in (parent_id, child_order) order so sibling order round-trips exactly; the root row (LIMIT 1) is restored via set_root. `load_tree` throws std::runtime_error when nothing was saved (or after an empty-tree save).

### 5. Calibration persistence

`save_calibration_baselines` UPSERTs both keys in one transaction (INSERT … ON CONFLICT(key) DO UPDATE). `load_calibration_baselines` returns the stored values, or defaults (1.0, 1.0) when absent — safe because the capability score's loss term degrades to 0 when loss_baseline is 0 (the zero-baseline guard in capability.cpp; ADR-0006 §1).

### 6. Integration details

SQLite is linked via pkg-config (`PkgConfig::SQLITE3`) because Arch ships no CMake config module. Prepared statements are RAII-guarded; every reused statement is sqlite3_reset after STEP→DONE (avoiding SQLITE_MISUSE); all SQLite failures surface as std::runtime_error with sqlite3_errmsg. Text/blob binds use SQLITE_TRANSIENT (safe copy). The store writes happen inside the maintenance-side functions (insert_leaf, run_maintenance_pass, trigger_maintain, build_tree) — core is store-agnostic; the caller owns the TreeStore instance.

## Consequences

1. The on-disk format is a stability contract; future schema changes require a migration path (v0 ships none).
2. Replace-all keeps the store simple and provably consistent; write cost scales with tree size, acceptable offline.
3. The DB is the shared handoff between online (read-only) and offline (write) sides of the module seam (ADR-0007): the online side never writes.
4. The arena-index invariant (stored id == arena index) is load-bearing for the whole system — it is what makes NodeId a stable identifier across load/save cycles.
