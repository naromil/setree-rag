#include "tree_rag/core/tokens.hpp"

namespace tree_rag::core {

// Rough token estimate: ~4 characters per token, floored at 1 so every node costs at
// least one token of assembled context (a collapsed representative is never "free").
std::size_t estimate_tokens(std::string_view text) {
    const std::size_t rough = text.size() / 4;
    return (rough < 1) ? 1 : rough;
}

}  // namespace tree_rag::core
