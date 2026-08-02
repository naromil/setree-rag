#include "tree_rag/core/context.hpp"

#include <cstddef>
#include <stdexcept>
#include <string>

#include "tree_rag/core/tree_cut.hpp"

namespace tree_rag::core {

// Concatenate each selected node's text on its own line, indented by its depth. The cut
// was budget-bounded at selection time, so this is pure serialization — no re-embedding.
std::string assemble_context(const TreeCut& cut, std::size_t max_tokens) {
    // Fail fast (Law 4): a multi-node cut that would exceed the budget is corrupt. Every
    // non-degenerate cut from select_tree_cut satisfies token_count <= max_tokens; the
    // sole documented exception is the degenerate last resort, which is always exactly ONE
    // forced representative (the root) — hence the one-node carve-out below.
    if (cut.nodes.size() > 1 && cut.token_count > max_tokens) {
        throw std::logic_error(
            "assemble_context: cut token_count exceeds budget but is not the degenerate "
            "single-representative cut");
    }

    std::string out;
    for (const SelectedNode& selected : cut.nodes) {
        out.append(selected.depth * 2, ' ');
        out += selected.node->text;
        out += '\n';
    }
    return out;
}

}  // namespace tree_rag::core
