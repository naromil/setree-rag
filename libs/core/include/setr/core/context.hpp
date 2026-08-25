#pragma once

#include <cstddef>
#include <string>

#include "setr/core/faithfulness.hpp"
#include "setr/core/tree_cover.hpp"

namespace setr::core {

// Serializes a tree cover into a plain context string for the target LLM (ADR-0007 (R3)):
// each selected node's text on its own line, indented by its depth, in tree order (ADR-0017
// §5a — ancestor first, descendant below, skipping carried nodes). Thin, deterministic
// serialization — it does not re-embed or re-tokenize the nodes (core has no tokenizer).
//
// Each line is prefixed, after the depth indent, with a faithfulness tag
//   [setr_id=N, faithfulness=XX%] <text>
// where N is the node's arena id and XX is an integer percentage from the forgiving
// cosine between the node's summary embedding and its leaf centroid (ADR-0003):
//   centroid(P) = emb(P) + fid(P)              // derived, not stored
//   r   = ‖centroid‖
//   cos = dot(emb, centroid) / (‖emb‖ · r), clamped to [−1, 1], r<eps → unknown
//   faithfulness = round(100 · pow((1 + cos) / 2, gamma)), gamma = kDefaultFaithfulnessGamma
// fidelity is the drift of a node's summary from its leaves (ADR-0003 §3); leaf
// fidelity is empty/zero → 100%.  r < 1e-6 (diverse root whose children cancel)
// → faithfulness: unknown (faithfulness cannot be defined without direction).
// A node with an EMPTY own_embedding has no embedding direction, so its
// faithfulness cannot be computed and the tag instead reads
//   [setr_id=N, faithfulness: unknown] <text>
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
// Gamma: the exponent shaping forgivingness.  0.10 is the default (93% at cos=0,
// 99.6% at cos=0.95, >80% for normal nodes); larger gamma is harsher.  The caller
// may override it per call (the MCP server threads ServerConfig::faithfulness_gamma).
//
// @throws std::logic_error if `cover` holds more than one node yet its `token_count`
//                          exceeds `max_tokens` (an over-budget cover assembled against a
//                          mismatched budget, or a hand-built corrupt cover)
std::string assemble_context(const TreeCover &cover, std::size_t max_tokens,
                             double faithfulness_gamma = kDefaultFaithfulnessGamma);

}  // namespace setr::core
