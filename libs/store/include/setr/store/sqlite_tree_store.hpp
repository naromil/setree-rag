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
//   * calibration(key, value)                   — legacy, ignored (no longer read).
//   * hierarchy_state(level INTEGER PRIMARY KEY, community_assignment BLOB NOT NULL,
//   *                   knn_adjacency BLOB NOT NULL, height INTEGER NOT NULL)
//       — one row per Clustering Level (ADR-0023 Decision 3), persisted alongside
//       nodes/edges/root via save_tree_with_hierarchy / save_hierarchy_state.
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
    // `load_hierarchy_state` returns empty HierarchyState when no rows exist
    // (fresh DB or legacy DB with tree but no hierarchy rows).
    // `save_tree_with_hierarchy` atomically replaces nodes/edges/root AND
    // hierarchy_state in a single BEGIN IMMEDIATE transaction.
    void save_hierarchy_state(const setr::core::HierarchyState &state);
    setr::core::HierarchyState load_hierarchy_state() const;
    void save_tree_with_hierarchy(const setr::core::Tree &tree,
                                  const setr::core::HierarchyState &state);
    // Compat: legacy calibration — persists 1.0 for store_test, not used in capability
    // Deprecated: calibration table no longer created for new DBs; save creates it lazily,
    // load returns 1.0 when missing. Will be pruned once β/τ placement finalized.
    [[deprecated(
        "calibration retired — use core calibration config; persists 1.0 compat only")]] float
    load_calibration_baselines() const;
    [[deprecated("calibration retired — persists 1.0 compat only")]] void
    save_calibration_baselines(float v);

  private:
    void create_schema();
    void exec(const char *sql, const char *what) const;
    void open_db();

    std::filesystem::path db_path_;
    bool read_only_{false};
    sqlite3 *db_{nullptr};
};

}  // namespace setr::store
