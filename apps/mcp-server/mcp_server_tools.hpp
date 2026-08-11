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
// the only wiring points). Registers exactly the five locked v0 tools on `server`,
// in this order:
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
//   * insert(assertion) -> inserted summary
//     Deterministic, no-LLM leaf insertion (maintain::insert_leaf; persists
//     inside). The handler owns the boundary rejects as isError results: a blank
//     assertion, and a tree whose root is a leaf (the single-leaf build shape —
//     insert_leaf would otherwise throw a raw logic_error at the descent).
//     Reports the new leaf's id and the affected ancestor chain.
//
//   * build(assertions) -> build summary
//     Full deterministic initial build (maintain::build_tree; LLM required for
//     summarization). Guards, IN ORDER, each an isError result: (1) no Target LLM
//     — the pinned kTargetLlmNotConfigured message, uniform for every call (the
//     1-assertion shape build_tree could serve without the LLM is closed by guard
//     (4), not this gate); (2) a non-empty tree — build only replaces an empty
//     store; (3) an empty `assertions` array (the schema's minItems: 1 is
//     advisory; the handler owns the boundary reject); (4) fewer than 2 assertions
//     — the 1-assertion build shape is a dead end: a leaf root that insert cannot
//     grow and trigger_maintain never visits (its gate is metric-only), so it is
//     rejected regardless of the LLM; (5) any non-string element (nlohmann's
//     type_error is not in the dispatch allowlist and would escape as -32603);
//     (6) any blank element. BuildOptions ship defaults with summarize.epsilon =
//     alpha_1 * fidelity_baseline (ADR-0006 §2a) and max_concurrency from the
//     server config (0 = auto = up to 256 in-flight calls per level, 1 = serial,
//     >= 2 = explicit cap; ADR-0015 §1); on success the built arena replaces
//     `tree` via a plain value move (ids stable, so result.root stays valid;
//     build_tree builds a local arena, so on throw neither `tree` nor `store` is
//     touched).
//
//   * stats() -> structural + calibration summary
//     Read-only. Reports the arena's node/leaf/internal counts, root id, root
//     subtree_depth, root text (the birth root from insert_leaf carries an EMPTY
//     text — tolerated), max arity, and the store's calibration baselines
//     (load_calibration_baselines never throws: unsaved baselines read as the
//     (1.0, 1.0) defaults, reported gracefully).
//
// The handlers capture `tree`, `embedder`, `store`, `calib`, and `llm` by
// reference — all must outlive `server`.
//
// The maintenance pass runs under MaintainOptions{.epsilon = alpha_1 ·
// fidelity_baseline} (ADR-0006 §2a) plus the locked v0 knobs (k_anchor=3, α=0.5,
// λ_loss=λ_fid=2.0, delta=1): the pass gates (needs_maintenance) run on the
// baselines trigger_maintain refreshes internally FIRST, while ε carries the
// in-memory calibration at handler entry (≤1 pass lag — see mcp_server_tools.cpp).
// build wires the same ε into SummarizeOptions.epsilon at its handler entry.
void register_default_tools(tree_rag::mcp::McpServer& server,
                            tree_rag::core::Tree& tree,
                            const tree_rag::core::Embedder& embedder,
                            tree_rag::core::TreeStore& store,
                            const std::optional<std::reference_wrapper<
                                const tree_rag::maintain::TargetLLM>>& llm,
                            tree_rag::core::Calibration& calib, std::size_t default_budget,
                            float alpha_1 = 1.0F,
                            std::size_t max_concurrency = 0);

}  // namespace tree_rag::app
