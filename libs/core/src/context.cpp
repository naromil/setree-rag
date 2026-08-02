#include "tree_rag/core/context.hpp"

#include <string>

#include "tree_rag/core/tree_cut.hpp"

namespace tree_rag::core {

// Concatenate each selected node's text on its own line, indented by its depth.
// This version does not re-embed the nodes.
std::string assemble_context(const TreeCut& cut) {
    std::string out;
    for (const SelectedNode& selected : cut.nodes) {
        out.append(selected.depth * 2, ' ');
        out += selected.node->text;
        out += '\n';
    }
    return out;
}

}  // namespace tree_rag::core
