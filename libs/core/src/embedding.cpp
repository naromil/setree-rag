#include "setr/core/embedding.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>

namespace setr::core {

Embedding &Embedding::normalize() {
    const float norm = std::sqrt(norm_squared());
    if (norm <= std::numeric_limits<float>::epsilon()) {
        // A zero vector cannot be normalized; leave it unchanged.
        return *this;
    }
    for (float &value : values) {
        value /= norm;
    }
    return *this;
}

float Embedding::dot(const Embedding &rhs) const {
    if (values.size() != rhs.values.size()) {
        throw std::invalid_argument("Embedding::dot: dimension mismatch");
    }
    float acc = 0.0F;
    for (std::size_t i = 0; i < values.size(); ++i) {
        acc += values[i] * rhs.values[i];
    }
    return acc;
}

float Embedding::norm_squared() const {
    float acc = 0.0F;
    for (float value : values) {
        acc += value * value;
    }
    return acc;
}

float cosine_similarity(const Embedding &a, const Embedding &b) {
    const double denominator = std::sqrt(static_cast<double>(a.norm_squared() * b.norm_squared()));
    if (denominator <= std::numeric_limits<float>::epsilon()) {
        return 0.0F;
    }
    return static_cast<float>(a.dot(b) / denominator);
}

Embedding mean_embedding(const std::vector<Embedding> &embeddings) {
    if (embeddings.empty()) {
        throw std::logic_error("mean_embedding: at least one embedding is required");
    }
    const std::size_t dim = embeddings.front().values.size();
    for (const Embedding &e : embeddings) {
        if (e.values.size() != dim) {
            throw std::logic_error(
                "mean_embedding: embedding dimension " + std::to_string(e.values.size()) +
                " disagrees with the first embedding's dimension " + std::to_string(dim));
        }
    }
    std::vector<float> acc(dim, 0.0F);
    for (const Embedding &e : embeddings) {
        for (std::size_t k = 0; k < dim; ++k) {
            acc[k] += e.values[k];
        }
    }
    const float count = static_cast<float>(embeddings.size());
    for (std::size_t k = 0; k < dim; ++k) {
        acc[k] /= count;
    }
    return Embedding{std::move(acc)};
}

}  // namespace setr::core
