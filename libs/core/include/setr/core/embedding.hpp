#pragma once

#include <cstddef>
#include <vector>

namespace setr::core {

// A thin, dependency-free wrapper around an embedding vector in the embedder's
// ambient space (dimension d_emb). The whole vector is meaningful at query time
// via dot products; individual dimensions carry no semantic meaning.
struct Embedding {
    std::vector<float> values;

    std::size_t dim() const { return values.size(); }

    // L2-normalize in place; returns a reference for chaining.
    Embedding &normalize();

    // Dot product with another embedding of the same dimension.
    float dot(const Embedding &rhs) const;

    // Squared L2 norm.
    float norm_squared() const;
};

// Cosine similarity between two same-dimension embeddings.
float cosine_similarity(const Embedding &a, const Embedding &b);

// The mean of the given embeddings, UNNORMALIZED (the birth embedding of a parent
// is the mean of its children's own_embeddings). Fail fast on inconsistent or
// empty inputs: an empty vector or children that disagree in dimension is a
// corrupt tree, so std::logic_error is thrown. The result is deliberately NOT
// normalized — callers that need a unit vector normalize it themselves.
Embedding mean_embedding(const std::vector<Embedding> &embeddings);

}  // namespace setr::core
