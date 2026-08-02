#include "tree_rag/core/embedding.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>

namespace tree_rag::core {

Embedding& Embedding::normalize() {
    const float norm = std::sqrt(norm_squared());
    if (norm <= std::numeric_limits<float>::epsilon()) {
        // A zero vector cannot be normalized; leave it unchanged.
        return *this;
    }
    for (float& value : values) {
        value /= norm;
    }
    return *this;
}

float Embedding::dot(const Embedding& rhs) const {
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

float cosine_similarity(const Embedding& a, const Embedding& b) {
    const double denominator = std::sqrt(static_cast<double>(a.norm_squared() * b.norm_squared()));
    if (denominator <= std::numeric_limits<float>::epsilon()) {
        return 0.0F;
    }
    return static_cast<float>(a.dot(b) / denominator);
}

}  // namespace tree_rag::core
