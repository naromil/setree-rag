// Internal shared persistence glue: save tree + hierarchy atomically when the
// store is the Sqlite store, else the legacy save_tree. Src-local (NOT
// installed): only libs/maintain TUs include it.
#pragma once

#include "setr/core/hierarchy_state.hpp"
#include "setr/core/tree.hpp"
#include "setr/core/tree_store.hpp"
#include "setr/store/sqlite_tree_store.hpp"

namespace setr::maintain::detail {

// Persist tree + hierarchy atomically when `store` is the Sqlite store (single
// BEGIN IMMEDIATE txn for nodes/edges/root + hierarchy_state), else the legacy
// save_tree (hierarchy left stale by design — sqlite_tree_store.hpp). Shared by
// build_tree and the maintenance pass (ADR-0023).
inline void save_tree_and_hierarchy(setr::core::TreeStore &store, const setr::core::Tree &tree,
                                    const setr::core::HierarchyState &hierarchy) {
    if (auto *sqlite = dynamic_cast<setr::store::SqliteTreeStore *>(&store)) {
        sqlite->save_tree_with_hierarchy(tree, hierarchy);
    } else {
        store.save_tree(tree);
    }
}

}  // namespace setr::maintain::detail
