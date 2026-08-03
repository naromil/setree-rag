#pragma once

#include <cstddef>
#include <string_view>

namespace tree_rag::core {

// Approximate token count of a text, estimated from its byte size: ~4 characters per
// token, floored at 1 so every node costs at least one token of assembled context (a
// collapsed representative is never "free"; the empty string estimates to 1). This is
// THE shared measure behind the Parent-Summary Size Constraint (PART 1, enforced by the
// offset-aware summarizer in libs/maintain) and the tree-cut budget (tree_cut.cpp): both
// must agree on the same estimate so that ascending to an ancestor is always a
// strict-or-equal context saving.
std::size_t estimate_tokens(std::string_view text);

}  // namespace tree_rag::core
