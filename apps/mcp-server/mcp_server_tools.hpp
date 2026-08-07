#pragma once

#include <cstddef>
#include <functional>
#include <optional>

#include "tree_rag/core/capability.hpp"
#include "tree_rag/core/embedder.hpp"
#include "tree_rag/core/tree.hpp"
#include "tree_rag/core/tree_store.hpp"
#include "tree_rag/mcp/mcp_server.hpp"
#include "tree_rag/maintain/maintenance_pass.hpp"
#include "tree_rag/maintain/target_llm.hpp"

namespace tree_rag::app {

// The ONE testable seam for the v0 MCP tool surface (slice B4; ADR-0007: apps are
// the only wiring points). Registers exactly the two locked v0 tools on `server`:
//
//   * retrieve(prompt, budget?) -> context
//     Embeds the prompt once, walks the tree to a budget-bounded cut, and returns
//     the assembled context text. `budget` is optional; an absent budget uses
//     `default_budget` (the server's --default-budget). Dispatch-layer validation
//     (schema type/required checks) is owned by McpServer; this handler performs
//     the semantic checks ONLY: an empty prompt is an isError tool result, and an
//     explicit budget < 1 is rejected at the boundary (converted to std::size_t
//     only after the >= 1 guard — explicit casts satisfy -Wconversion
//     -Wsign-conversion). core::retrieve / core::assemble_context exceptions
//     propagate to the dispatch layer's documented allowlist (invalid_argument,
//     runtime_error, logic_error -> isError; assemble_context's corrupt-cut
//     std::logic_error included).
//
//   * trigger_maintain() -> summary
//     Runs maintain::trigger_maintain (baseline refresh, then one maintenance
//     pass) against `tree`/`embedder`/`store`, then RELOADS the freshly-persisted
//     baselines from the store into `calib` so subsequent retrieves use the
//     refreshed medians. Requires the Target LLM: `llm` is the abstract
//     maintain::TargetLLM (never the concrete OpenAiCompatibleLlm — the seam stays
//     interface-typed); when the optional is disengaged the tool returns an isError
//     result ("TargetLLM not configured — start server with --llm-base-url") so
//     the server still boots and serves retrieve without any LLM config.
//
// The handlers capture `tree`, `embedder`, `store`, `calib`, and `llm` by
// reference — all must outlive `server`.
//
// MaintainOptions{} defaults (ε = 0.0F and the locked v0 knobs) match the v0
// calibration pool, so the pass runs under the same gates as every other v0
// maintenance call.
void register_default_tools(tree_rag::mcp::McpServer& server,
                            tree_rag::core::Tree& tree,
                            const tree_rag::core::Embedder& embedder,
                            tree_rag::core::TreeStore& store,
                            const std::optional<std::reference_wrapper<
                                const tree_rag::maintain::TargetLLM>>& llm,
                            tree_rag::core::Calibration& calib, std::size_t default_budget);

}  // namespace tree_rag::app
