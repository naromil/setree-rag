#pragma once

#include <utility>

#include "setr/core/tree.hpp"

namespace setr::core {

// Abstract persistence interface for the full tree state (ADR-0007 §4) and the
// calibration baselines. The interface lives in core so both the online read path
// and the offline maintenance path depend only on an abstract hook; core ships NO
// implementation. The SQLite-backed implementation lives in `libs/store`.
class TreeStore {
  public:
    virtual ~TreeStore() = default;
    TreeStore() = default;
    TreeStore(const TreeStore &) = delete;
    TreeStore &operator=(const TreeStore &) = delete;

    // Persist the entire tree. The persisted representation on disk must equal the
    // in-memory tree (replace-all semantics). A valid, single root-to-leaf hierarchy
    // is assumed; an empty tree persists an empty set.
    virtual void save_tree(const Tree &tree) = 0;

    // Reconstruct a fresh Tree (nodes + root). Throws std::runtime_error if the
    // store holds no nodes (never saved, or saved empty).
    virtual Tree load_tree() const = 0;

    // Persist the calibration baseline (loss_baseline). Maintain's refresh writes
    // this at the end of build_tree (a full clean build) and after a component
    // rebuild in run_maintenance_pass (components_rebuilt > 0); core reads it
    // per capability call.
    virtual void save_calibration_baselines(float loss_baseline) = 0;

    // Returns the stored loss_baseline. If none is stored, returns the default
    // (1.0f) WITHOUT throwing.
    virtual float load_calibration_baselines() const = 0;
};

}  // namespace setr::core
