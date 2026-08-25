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
// Each line is prefixed, after the depth indent, with a confidence tag
//   [setr_id=N, confidence=XX%] <text>
// where N is the node's arena id and XX is an integer percentage from the self-normalizing
// complement ratio of the node's stored own-embedding and fidelity norms:
//   confidence = round(100 · ‖emb‖ / (‖emb‖ + ‖fid‖))
// ‖emb‖ is the L2 norm of the node's own_embedding and ‖fid‖ the L2 norm of its stored
// fidelity (empty fidelity — a leaf, or a node whose fidelity was never computed — has
// norm 0). Fidelity is the drift of a node's summary from its children (ADR-0003 §3), so
// high drift lowers confidence: a leaf with zero fidelity reports 100%, and a node whose
// drift norm equals its embedding norm reports 50%. When both norms are ~0 the ratio is
// undefined, so the node reports 100% (a zero-fidelity, zero-embedding node is trivially
// self-representative — and the division is guarded). A node with an EMPTY own_embedding
// has no embedding norm at all, so its confidence cannot be computed and the tag instead
// reads
//   [setr_id=N, confidence: unknown] <text>
// (a colon instead of `=`, and no `%`).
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
