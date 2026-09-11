#pragma once

#include <filesystem>
#include <string>

#include "setr/core/hierarchy_state.hpp"
#include "setr/core/tree_store.hpp"
#include "sqlite3.h"

namespace setr::store {

// The pinned "no nodes" message SqliteTreeStore::load_tree throws for an empty
// store (sqlite_tree_store.cpp) — the ONE discriminated catch the mcp-server app
// makes (a fresh database is a legal empty start, anything else fails fast).
// Shared so the throw site, the app's boot catch, and the setr_switch pre-flight
// all reference ONE constant (the string is pinned byte-identical).
inline constexpr const char *kEmptyStoreMessage =
    "SqliteTreeStore::load_tree: store holds no nodes (empty or never saved)";

// Where the caller's in-memory arena came from, relative to what this store has
// persisted. `save_tree`/`save_tree_with_hierarchy` write the ARENA ids of the
// root-reachable nodes, so the persisted oracle (`hierarchy_state`) is expressed
// in that arena's id space; `load_tree` rebuilds a DENSE arena instead (the k-th
// stored id becomes arena id k), so an oracle read for a loaded tree lives in a
// different id space. Which one a caller needs depends on the arena it will run
// on, and no property of that arena reveals it — a `load_tree` arena may be
// mutated after the load, after which its shape no longer identifies it. The
// caller therefore STATES the space, and the load checks the claim's ID-SPACE
// SHAPE:
//
//   * `LoadedTree` requires stored_row_count == arena.size() (exactly what
//     `load_tree` on this store produces);
//   * `SavedArena` requires every stored id < arena.size().
//
// WHAT THIS DOES NOT PROVE. The check is a count/range predicate over the NODES
// TABLE; it never compares the arena's nodes to the stored rows, so it cannot
// establish that `arena` IS this store's tree. Any arena of the same node count
// passes `LoadedTree`, and any arena at least as large passes `SavedArena`, even
// when the ids then name different nodes (measured: a same-size different tree is
// accepted by `LoadedTree`, a larger different tree by `SavedArena`). Content
// comparison could not close this either — the arena is legitimately rewritten
// while the store still holds the previous snapshot, so equal ids with unequal
// contents is a NORMAL state (see the append-only note below), and rejecting it
// would break the correct case.
//
// WHY THAT IS STILL SAFE HERE. The predicate catches the realistic mistake — the
// caller picked the wrong enum for an arena of the wrong provenance — and every
// in-repo caller passes an arena whose provenance it knows: `load_tree`'s output
// for `LoadedTree` (where equal counts make the rank translation coincide with
// the arena's own ids, so the reading is correct), and an arena this store wrote
// for `SavedArena`. Choosing the wrong space is otherwise SILENT and severe: each
// member_ids/parent_ids entry then names a different node than the oracle
// recorded, so the incremental rebuild treats an unchanged community as affected
// and can PRESERVE THE WRONG PARENT's summary at a colliding id (see
// `incremental_rebuild`'s `old_pos` / affected computation and
// `materialize_level`'s reuse match) with no error raised.
enum class OracleIdSpace : std::uint8_t {
    // `arena` is the tree the last save wrote: the stored ids ARE its arena ids,
    // so the translation is the identity. This is the space of an engine/worker
    // arena that is itself persisted by the pass it feeds. Appending to such an
    // arena keeps every earlier id valid (ids are monotonic and never reused), so
    // the identity reading survives a mutation the store has not seen yet.
    SavedArena = 0,
    // `arena` came from `load_tree()` on this store: the stored ids must be
    // translated to their ascending rank.
    LoadedTree = 1,
};

// Concrete SQLite-backed TreeStore (the OFFLINE / maintenance persistence side,
// ADR-0007 §4). Owns an open sqlite3 connection and its schema, and implements
// the abstract core::TreeStore interface.
//
// On-disk format:
//   * nodes(id, text, is_leaf, fidelity BLOB, loss, subtree_depth, own_embedding BLOB)
//       `fidelity` and `own_embedding` are the little-endian blobs documented in
//       sqlite_tree_store.cpp's serialization notes.
//   * edges(parent_id, child_id, child_order)   — sibling order preserved.
//   * root(node_id)                             — single row, or empty when no tree.
//   * hierarchy_state(level, community_assignment, knn_adjacency, height,
//       member_ids, member_centroids, parent_ids, leiden_assignment).
//       The per-level incremental rebuild (ADR-0023 structural-gap closure) adds
//       the four nullable oracle columns — member_ids, member_centroids, parent_ids,
//       leiden_assignment — migrated in via ALTER TABLE when missing; any row
//       without member_ids (legacy format) makes load_hierarchy_state report the
//       oracle as ABSENT (an empty state plus a stderr diagnostic; the next
//       pass full-rebuilds and rewrites the new format).
//   * calibration(key, value) — historical only: the table is no longer created
//       (ADR-0023 retired the baselines) and an old DB's rows are never read.
// Stored node ids are the ARENA ids of the reachable nodes at save time, so they
// can have gaps; `load_tree` renumbers them densely. An oracle read therefore
// needs that same remap — or the identity — depending on which arena it will be
// used against, and `load_hierarchy_state` cannot tell: it takes the arena and
// the caller's `OracleIdSpace` claim (see above) and translates accordingly.
class SqliteTreeStore final : public setr::core::TreeStore {
  public:
    // Opens the SQLite database at `db_path`. In read-write mode (the default)
    // the file is created if needed and the schema is created; in read-only mode
    // the file must already exist with its schema in place (SQLITE_OPEN_READONLY)
    // and no DDL or write is ever issued. Throws std::runtime_error if the file
    // cannot be opened.
    explicit SqliteTreeStore(std::filesystem::path db_path, bool read_only = false);
    ~SqliteTreeStore() override;

    SqliteTreeStore(const SqliteTreeStore &) = delete;
    SqliteTreeStore &operator=(const SqliteTreeStore &) = delete;

    // The db file path the store was opened on (retained across close/reopen).
    const std::filesystem::path &db_path() const noexcept { return db_path_; }

    // Whether the store was opened read-only. A read-only store stays read-only
    // across reopen().
    bool read_only() const noexcept { return read_only_; }

    // Closes the connection; idempotent (a second close is a no-op). The store
    // can be reopened afterwards via reopen().
    void close();

    // Re-opens the db file at db_path() in the ctor's mode (read-write creates
    // the file/schema if needed; read-only stays read-only). Self-guarding:
    // closes any existing connection first (close() is idempotent), so no
    // closed-precondition is required. Throws std::runtime_error if the file
    // cannot be opened; on failure the store stays closed.
    void reopen();

    std::string journal_mode() const;

    // save_tree replaces nodes/edges/root atomically (BEGIN IMMEDIATE) but
    // intentionally leaves hierarchy_state untouched — the hierarchy rows
    // become stale after a plain save_tree. For atomic tree+hierarchy
    // persistence use save_tree_with_hierarchy, which replaces
    // nodes/edges/root AND hierarchy_state in one transaction. All DELETEs are
    // unconditional — create_schema ensures tables exist (no sqlite_master
    // probe). In short: save_tree leaves hierarchy_state stale by design.
    void save_tree(const setr::core::Tree &tree) override;
    setr::core::Tree load_tree() const override;

    // HierarchyState persistence (ADR-0023 Decision 3). Concrete on
    // SqliteTreeStore only — core::TreeStore stays dependency-free per
    // ADR-0007, so these are NOT virtual on the abstract store.
    // `save_hierarchy_state` replaces all hierarchy_state rows atomically.
    // `load_hierarchy_state(arena, space)` returns empty HierarchyState when no
    // rows exist (fresh DB or legacy DB with tree but no hierarchy rows). Its
    // ids are those of `arena` — the caller states which id space `arena` is in
    // (see OracleIdSpace) and the call checks that claim's SHAPE (row count for
    // `LoadedTree`, stored-id range for `SavedArena`), throwing
    // std::runtime_error when even that fails. The check is not a proof of
    // identity: an arena of the same node count passes `LoadedTree` whatever its
    // contents, so the caller still owns the provenance question. Callers MUST
    // pass the very tree the returned oracle will be used against: `load_tree`
    // renumbers rows densely, so an oracle read for a saved arena and one read
    // for a loaded tree are different id spaces.
    //
    // Oracle trust policy (two classes, deliberately):
    //   * An oracle that is merely unusable — it predates the per-level format,
    //     or a member_ids/parent_ids entry names a node the store does not hold
    //     — is treated as ABSENT: an empty HierarchyState plus one stderr
    //     diagnostic. Empty means "no oracle", whose only consumer response is a
    //     full `incremental_rebuild`, which rewrites the table in the current
    //     format: stale data self-heals rather than throwing (this is also how a
    //     legacy DB migrates). Such a record is NEVER returned untranslated.
    //     This is a DATA condition the rebuild can repair, so it degrades.
    //   * A CALLER error — a `space` claim whose shape contradicts `arena` — and
    //     damage to the STORE itself (an unreadable blob, or a level column that
    //     is not 0..n-1) throw instead: neither is repairable by rebuilding, and
    //     a wrong claim is a bug the caller must fix rather than a condition to
    //     quietly work around. A caller that must stay alive regardless (the
    //     maintenance worker, whose boot must not fail) is free to catch-and-
    //     degrade; that choice belongs to the caller, not to this function.
    // `save_tree_with_hierarchy` atomically replaces nodes/edges/root AND
    // hierarchy_state in a single BEGIN IMMEDIATE transaction.
    void save_hierarchy_state(const setr::core::HierarchyState &state);
    setr::core::HierarchyState load_hierarchy_state(const setr::core::Tree &arena,
                                                    OracleIdSpace space) const;
    void save_tree_with_hierarchy(const setr::core::Tree &tree,
                                  const setr::core::HierarchyState &state);

  private:
    void create_schema();
    void exec(const char *sql, const char *what) const;
    void open_db();

    // Writes nodes/edges/root for `tree` — the ONE writer of the node/edge/root
    // tables, shared by save_tree and save_tree_with_hierarchy (the caller owns
    // the surrounding transaction). An empty tree writes no rows.
    void write_tree_rows(const setr::core::Tree &tree);

    // Writes the hierarchy_state rows for `state` — the ONE writer of the oracle
    // table, shared by save_hierarchy_state and save_tree_with_hierarchy (the
    // caller owns the surrounding transaction and has already cleared the table).
    // An empty state writes no rows.
    void write_hierarchy_rows(const setr::core::HierarchyState &state);

    std::filesystem::path db_path_;
    bool read_only_{false};
    sqlite3 *db_{nullptr};
};

}  // namespace setr::store
