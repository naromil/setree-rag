#pragma once

#include <string>

#include "tree_rag/core/tree_cut.hpp"

namespace tree_rag::core {

// Serializes a tree cut into a plain context string (ADR-0007 (R3)): each selected
// node's text on its own line, indented by its depth. Note: this version does not
// re-embed the nodes.
std::string assemble_context(const TreeCut& cut);

}  // namespace tree_rag::core
