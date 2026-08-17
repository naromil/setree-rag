#pragma once

#include <cstddef>
#include <string>

#include "setr/core/tree_cover.hpp"

namespace setr::core {

// Serializes a tree cover into a plain context string for the target LLM (ADR-0007 (R3)):
// each selected node's text on its own line, indented by its depth, in tree order (ADR-0017
// §5a — ancestor first, descendant below, skipping carried nodes). Thin, deterministic
// serialization — it does not re-embed or re-tokenize the nodes (core has no tokenizer).
//
// `max_tokens` is the per-call Context Budget this cover was selected under (ADR-0007
// Decision 7); a host passes the same budget it gave `retrieve`. Assembly uses it as a
// fail-fast consistency check: a multi-node cover whose `token_count` exceeds `max_tokens`
// is corrupt (select_tree_cover guarantees `token_count <= max_tokens` for every
// non-degenerate cover), so it is rejected rather than emitted. The single documented
// exception is the degenerate last-resort cover — exactly one forced representative whose
// own text exceeds the budget (see tree_cover.hpp) — so a one-node cover is never excess.
//
// @throws std::logic_error if `cover` holds more than one node yet its `token_count`
//                          exceeds `max_tokens` (an over-budget cover assembled against a
//                          mismatched budget, or a hand-built corrupt cover)
std::string assemble_context(const TreeCover &cover, std::size_t max_tokens);

}  // namespace setr::core
