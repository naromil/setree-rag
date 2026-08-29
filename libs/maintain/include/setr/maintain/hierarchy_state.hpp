#pragma once

#include "setr/core/hierarchy_state.hpp"

// Shim for backward compat: HierarchyState now lives in setr::core.
// Existing callers using setr::maintain::HierarchyState still compile via alias.
namespace setr::maintain {
using HierarchyState = setr::core::HierarchyState;
using PerLevelHierarchyState = setr::core::PerLevelHierarchyState;
}  // namespace setr::maintain
