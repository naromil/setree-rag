#include "setr/core/context.hpp"

#include <cstddef>
#include <optional>
#include <stdexcept>
#include <string>

#include "setr/core/faithfulness.hpp"
#include "setr/core/tree_cover.hpp"

namespace setr::core {

// Concatenate each selected node's text on its own line, indented by its depth, in tree
// order, prefixed with a [setr_id=N, faithfulness=XX%] tag. The cover was budget-bounded at
// selection time, so this is pure serialization — no re-embedding. Faithfulness is the
// forgiving cosine between emb and its leaf centroid (ADR-0003), via compute_faithfulness.
std::string assemble_context(const TreeCover &cover, std::size_t max_tokens,
                             double faithfulness_gamma) {
    // Fail fast (Law 4): a multi-node cover that would exceed the budget is corrupt. Every
    // non-degenerate cover from select_tree_cover satisfies token_count <= max_tokens; the
    // sole documented exception is the degenerate last resort, which is always exactly ONE
    // forced representative (the root) — hence the one-node carve-out below.
    if (cover.nodes.size() > 1 && cover.token_count > max_tokens) {
        throw std::logic_error(
            "assemble_context: cover token_count exceeds budget but is not the degenerate "
            "single-representative cover");
    }

    std::string out;
    for (const SelectedNode &selected : cover.nodes) {
        out.append(selected.depth * 2, ' ');
        out += "[setr_id=" + std::to_string(selected.id);
        if (selected.node->own_embedding.values.empty()) {
            // No own embedding, so the faithfulness direction is undefined: report unknown
            // rather than a misleading percentage.
            out += ", faithfulness: unknown] ";
        } else {
            const std::optional<int> faithfulness = compute_faithfulness(
                selected.node->own_embedding, selected.node->fidelity, faithfulness_gamma);
            if (!faithfulness.has_value()) {
                out += ", faithfulness: unknown] ";
            } else {
                out += ", faithfulness=" + std::to_string(*faithfulness) + "%] ";
            }
        }
        out += selected.node->text;
        out += '\n';
    }
    return out;
}

}  // namespace setr::core
