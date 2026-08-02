#pragma once

#include <cstddef>
#include <string>

#include "tree_rag/core/tree_cut.hpp"

namespace tree_rag::core {

// Serializes a tree cut into a plain context string for the target LLM (ADR-0007 (R3)):
// each selected node's text on its own line, indented by its depth. Thin, deterministic
// serialization — it does not re-embed or re-tokenize the nodes (core has no tokenizer).
//
// `max_tokens` is the per-call Context Budget this cut was selected under (ADR-0007
// Decision 7); a host passes the same budget it gave `retrieve`. Assembly uses it as a
// fail-fast consistency check: a multi-node cut whose `token_count` exceeds `max_tokens`
// is corrupt (select_tree_cut guarantees `token_count <= max_tokens` for every
// non-degenerate cut), so it is rejected rather than emitted. The single documented
// exception is the degenerate last-resort cut — exactly one forced representative whose
// own text exceeds the budget (see tree_cut.hpp) — so a one-node cut is never excess.
//
// @throws std::logic_error if `cut` holds more than one node yet its `token_count`
//                          exceeds `max_tokens` (an over-budget cut assembled against a
//                          mismatched budget, or a hand-built corrupt cut)
std::string assemble_context(const TreeCut& cut, std::size_t max_tokens);

}  // namespace tree_rag::core
