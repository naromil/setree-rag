#pragma once

#include <cstddef>
#include <vector>

namespace tree_rag::core {

// A thin, dependency-free wrapper around an embedding vector in the embedder's
// ambient space (dimension d_emb). The whole vector is meaningful at query time
// via dot products; individual dimensions carry no semantic meaning.
struct Embedding {
    std::vector<float> values;

    std::size_t dim() const { return values.size(); }

    // L2-normalize in place; returns a reference for chaining.
    Embedding& normalize();

    // Dot product with another embedding of the same dimension.
    float dot(const Embedding& rhs) const;

    // Squared L2 norm.
    float norm_squared() const;
};

// Cosine similarity between two same-dimension embeddings.
float cosine_similarity(const Embedding& a, const Embedding& b);

}  // namespace tree_rag::core
