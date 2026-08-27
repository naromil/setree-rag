#include "setr/core/query.hpp"

#include <cstddef>
#include <stdexcept>
#include <string>
#include <string_view>

#include "setr/core/embedding.hpp"
#include "setr/core/tree_cover.hpp"

namespace setr::core {

// The query path's only embedder call: embed `prompt` once and L2-normalize
// (ADR-0005 §5 step 1-2). Boundary validation happens here — the result is a trusted,
// typed `Embedding` before any traversal logic touches it (Parse-Don't-Validate, Law 2).
TreeCover retrieve(const Tree &tree, const Embedder &embedder, const Calibration &cal,
                   std::string_view prompt, std::size_t max_tokens) {
    // Early exit: an empty prompt has nothing to retrieve for (and most embedders treat
    // it as a degenerate input). Fail fast with a descriptive error rather than letting a
    // meaningless embedding flow into the traversal.
    if (prompt.empty()) {
        throw std::invalid_argument("retrieve: prompt must not be empty");
    }
    // Cheap early exits before the ONNX prompt embedding (PERF 3): max_tokens==0 and
    // empty tree never need an embedding and are the common degenerate paths.
    if (max_tokens == 0 || tree.empty()) {
        return {};
    }

    const std::size_t d_emb = embedder.dim();
    Embedding q_unit = embedder.embed_normalized(prompt);

    // Fail fast (Law 4): these are embedder-contract corruptions, not edge cases to paper
    // over. An empty embedding is never a usable prompt; a prompt embedding whose
    // dimension disagrees with `embedder.dim()` would poison every capability dot product
    // in the traversal below.
    if (q_unit.values.empty()) {
        throw std::logic_error("retrieve: embedder returned an empty prompt embedding");
    }
    if (q_unit.values.size() != d_emb) {
        throw std::logic_error("retrieve: prompt embedding dimension " +
                               std::to_string(q_unit.values.size()) + " != embedder dimension " +
                               std::to_string(d_emb));
    }

    // The traversal and capability logic all live in select_tree_cover (tree_cover.cpp);
    // this seam just hands it the trusted normalized prompt embedding and the per-call
    // budget.
    return select_tree_cover(tree, embedder, q_unit, cal, max_tokens);
}

}  // namespace setr::core
