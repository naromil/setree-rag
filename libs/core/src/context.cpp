#include "setr/core/context.hpp"

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

#include "setr/core/tree_cover.hpp"

namespace setr::core {

namespace {

// The L2 norm of a node's stored fidelity; an empty fidelity (a leaf, or a node whose
// fidelity was never computed) has norm 0.
float fidelity_norm(const std::vector<float> &fidelity) {
    float norm_sq = 0.0F;
    for (const float v : fidelity) {
        norm_sq += v * v;
    }
    return std::sqrt(norm_sq);
}

// Confidence percentage for one node (formula B): the self-normalizing complement ratio
// of the node's own-embedding and fidelity norms.
//   confidence = round(100 · ‖emb‖ / (‖emb‖ + ‖fid‖))
// A leaf (empty fidelity, norm 0) with a unit embedding reports 100%; a node whose drift
// norm equals its embedding norm reports 50%. When both norms are ~0 the ratio is
// undefined, so it reports 100% — a zero-fidelity, zero-embedding node is trivially
// self-representative (and the division is guarded).
int confidence_percent(float emb_norm, float fid_norm) {
    constexpr float kNormEpsilon = 1e-6F;
    const float total = emb_norm + fid_norm;
    if (total <= kNormEpsilon) {
        return 100;
    }
    const float ratio = emb_norm / total;
    return static_cast<int>(std::lround(100.0F * ratio));
}

}  // namespace

// Concatenate each selected node's text on its own line, indented by its depth, in tree
// order, prefixed with a [setr_id=N, confidence=XX%] tag. The cover was budget-bounded at
// selection time, so this is pure serialization — no re-embedding.
std::string assemble_context(const TreeCover &cover, std::size_t max_tokens) {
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
            // No own embedding, so the confidence ratio is undefined: report unknown
            // rather than a misleading percentage.
            out += ", confidence: unknown] ";
        } else {
            const float emb_norm = std::sqrt(selected.node->own_embedding.norm_squared());
            const float fid_norm = fidelity_norm(selected.node->fidelity);
            const int confidence = confidence_percent(emb_norm, fid_norm);
            out += ", confidence=" + std::to_string(confidence) + "%] ";
        }
        out += selected.node->text;
        out += '\n';
    }
    return out;
}

}  // namespace setr::core
