// Internal shared text helpers for the maintenance path. Src-local (NOT
// installed): only libs/maintain TUs include it.
#pragma once

#include <cctype>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "setr/core/embedder.hpp"

namespace setr::maintain::detail {

// All-whitespace or empty. Shared by insert_leaf / build_tree / summarize_draft
// (a std::string converts to std::string_view implicitly).
inline bool is_blank(std::string_view text) {
    for (const char c : text) {
        if (!std::isspace(static_cast<unsigned char>(c))) {
            return false;
        }
    }
    return true;
}

// Fail fast when an embedder returns a vector of the wrong dimension — the same
// message shape at every site, caller-prefixed so each call site keeps its
// historical message text.
inline void require_embed_dim(std::size_t returned, std::size_t expected, const char *caller) {
    if (returned != expected) {
        throw std::logic_error(std::string(caller) + ": embedder returned " +
                               std::to_string(returned) +
                               " floats but dim()=" + std::to_string(expected));
    }
}

// Embed `text` and fail fast on the dimension contract. Shared by insert_leaf
// and build_tree.
inline std::vector<float> embed_or_throw(const setr::core::Embedder &embedder,
                                         std::string_view text, const char *caller) {
    const std::vector<float> emb = embedder.embed(text);
    require_embed_dim(emb.size(), embedder.dim(), caller);
    return emb;
}

}  // namespace setr::maintain::detail
