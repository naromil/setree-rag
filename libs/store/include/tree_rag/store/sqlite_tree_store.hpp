#pragma once

#include <filesystem>

#include "sqlite3.h"
#include "tree_rag/core/tree_store.hpp"

namespace tree_rag::store {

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
class SqliteTreeStore final : public tree_rag::core::TreeStore {
   public:
    // Opens the SQLite database at `db_path`. In read-write mode (the default)
    // the file is created if needed and the schema is created; in read-only mode
    // the file must already exist with its schema in place (SQLITE_OPEN_READONLY)
    // and no DDL or write is ever issued. Throws std::runtime_error if the file
    // cannot be opened.
    explicit SqliteTreeStore(std::filesystem::path db_path, bool read_only = false);
    ~SqliteTreeStore() override;

    SqliteTreeStore(const SqliteTreeStore&) = delete;
    SqliteTreeStore& operator=(const SqliteTreeStore&) = delete;

    void save_tree(const tree_rag::core::Tree& tree) override;
    tree_rag::core::Tree load_tree() const override;

    void save_calibration_baselines(float loss_baseline, float fidelity_baseline) override;
    std::pair<float, float> load_calibration_baselines() const override;

   private:
    void create_schema();
    void exec(const char* sql, const char* what) const;

    sqlite3* db_;
};

}  // namespace tree_rag::store
