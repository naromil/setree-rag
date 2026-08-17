#pragma once

#include <cstddef>
#include <string_view>

#include "setr/core/capability.hpp"
#include "setr/core/embedder.hpp"
#include "setr/core/tree.hpp"
#include "setr/core/tree_cover.hpp"

namespace setr::core {

// Public query-surface entry points (ADR-0007 Decision 7, (R3)). These are the per-prompt
// calls a host (or, later, the MCP wrapper) uses: embed the prompt once, traverse to a
// budget-bounded tree cover, then serialize it. Core ships NO embedder implementation — the
// caller supplies the abstract `Embedder` (see embedder.hpp) and a fully-built `Tree`, so
// a query-only consumer links just this dependency-free library (ADR-0007 §3).
//
// ## retrieve — the one-shot query seam
//
// Embeds `prompt` EXACTLY ONCE, L2-normalizes it, and returns the structured, budget-
// bounded tree cover for that prompt (ADR-0007 (R3); ADR-0005 §5 query path: "embed prompt,
// normalize, traverse, assemble"). This is a thin orchestration seam over
// `select_tree_cover` (tree_cover.hpp) — the traversal and capability logic all live there;
// `retrieve` owns the prompt embedding and the boundary validation that makes the
// downstream traversal safe.
//
// The embedder is consulted on the prompt ONLY during a query: the traversal embeds
// nothing (capability uses each node's stored fidelity/loss, ADR-0002 §6 / ADR-0007's
// 1000ms latency budget — `select_tree_cover` validates stored fidelities against
// `embedder.dim()` once at its own boundary, never per node).
//
//   std::size_t max_tokens = 4096;                  // the per-call Context Budget
//   const core::TreeCover cover = core::retrieve(tree, embedder, calib, prompt, max_tokens);
//   const std::string context = core::assemble_context(cover, max_tokens);
//
// @param tree       the (const) tree being retrieved from; must already have fidelity/loss
//                   populated (build-time DP) so capability can be evaluated without any
//                   online embedding (query path invokes the embedder once, for `prompt`)
// @param embedder   the abstract prompt embedder (ADR-0002 §4); must outlive this call.
//                   `retrieve` embeds `prompt` with it and reads its ambient `dim()` to
//                   validate the prompt embedding at the boundary. It constructs no
//                   concrete embedder — the caller injects one (host/MCP wiring)
// @param cal        the calibration (beta/tau/loss_baseline) driving capability
// @param prompt     the incoming user prompt, embedded once at the start of the query
// @param max_tokens the Context Budget for THIS call (ADR-0007 Decision 7), bounding the
//                   returned cover. Per-call: a host adapts the token window per request.
//
// @return the structured TreeCover (selected nodes with text + depth, plus `token_count`)
//         for this prompt and budget; an empty cover for `max_tokens == 0` or an empty tree
//
// @throws std::invalid_argument if `prompt` is empty (nothing meaningful to embed)
// @throws std::logic_error      if the embedder returns an empty prompt embedding, or if
//                               the prompt embedding's dimension disagrees with
//                               `embedder.dim()` (a corrupted embedder contract that would
//                               poison every capability dot product — fail fast, matching
//                               the boundary-check style in tree_cover.cpp)
TreeCover retrieve(const Tree &tree, const Embedder &embedder, const Calibration &cal,
                   std::string_view prompt, std::size_t max_tokens);

}  // namespace setr::core
