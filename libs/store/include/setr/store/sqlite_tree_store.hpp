#pragma once

#include <filesystem>
#include <string>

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
//   * calibration(key, value)                   — 'loss_baseline' / 'fidelity_baseline'.
class SqliteTreeStore final : public setr::core::TreeStore {
  public:
    // Opens the SQLite database at `db_path`. In read-write mode (the default)
    // the file is created if needed and the schema is created; in read-only mode
    // the file must already exist with its schema in place (SQLITE_OPEN_READONLY)
    // and no DDL or write is ever issued. Throws std::runtime_error if the file
    // cannot be opened.
    explicit SqliteTreeStore(const std::filesystem::path &db_path, bool read_only = false);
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

    // The active connection's journal mode as reported by `PRAGMA journal_mode`
    // ("delete", "wal", ...). Requires an open connection.
    std::string journal_mode() const;

    void save_tree(const setr::core::Tree &tree) override;
    setr::core::Tree load_tree() const override;

    void save_calibration_baselines(float loss_baseline, float fidelity_baseline) override;
    std::pair<float, float> load_calibration_baselines() const override;

  private:
    void create_schema();
    void exec(const char *sql, const char *what) const;
    void open_db();

    std::filesystem::path db_path_;
    bool read_only_{false};
    sqlite3 *db_{nullptr};
};

}  // namespace setr::store
