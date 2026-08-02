#pragma once

#include <string_view>
#include <vector>

#include "tree_rag/core/embedding.hpp"

namespace tree_rag::core {

// Abstract sentence-embedding interface (ADR-0007). The interface lives in core so
// the online read path depends only on an abstract hook; core ships NO implementation.
// The ONNX-backed implementation lives in `libs/embed` (future task).
class Embedder {
   public:
    virtual ~Embedder() = default;

    // Returns the ambient embedding vector for a single text. Must be overridden.
    virtual std::vector<float> embed(std::string_view text) const = 0;

    // The ambient embedding dimensionality d_emb, shared by every embedding this
    // embedder produces. Exposed so a consumer can validate stored fidelity against
    // it ONCE at the boundary (see tree_cut.cpp) instead of embedding per node on the
    // query path (ADR-0007's 1000ms budget). Must be overridden.
    virtual std::size_t dim() const = 0;

    // Convenience: embed, then wrap and L2-normalize (used for the prompt path).
    Embedding embed_normalized(std::string_view text) const {
        Embedding emb{embed(text)};
        return emb.normalize();
    }
};

}  // namespace tree_rag::core
