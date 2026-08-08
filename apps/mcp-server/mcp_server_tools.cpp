#include "mcp_server_tools.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>

#include <nlohmann/json.hpp>

#include "tree_rag/core/context.hpp"
#include "tree_rag/core/query.hpp"
#include "tree_rag/mcp/mcp_server.hpp"

namespace core = tree_rag::core;
namespace maintain = tree_rag::maintain;
namespace mcp = tree_rag::mcp;

namespace tree_rag::app {
namespace {

// The retrieve tool's input schema — PINNED for v0 (the tools/list contract).
// `budget` carries `minimum: 1` but the dispatch layer never enforces ranges
// (minimum is advisory): the handler owns the boundary reject.
const nlohmann::json kRetrieveInputSchema = {
    {"type", "object"},
    {"properties",
     {{"prompt",
       {{"type", "string"}, {"description", "The user query to retrieve context for."}}},
      {"budget",
       {{"type", "integer"},
        {"minimum", 1},
        {"description", "Maximum context tokens (default: server default)."}}}}},
    {"required", {"prompt"}},
    {"additionalProperties", false},
};

// The trigger_maintain tool's input schema — no parameters.
const nlohmann::json kTriggerMaintainInputSchema = {
    {"type", "object"},
    {"properties", nlohmann::json::object()},
    {"additionalProperties", false},
};

// The pinned message for a trigger_maintain call with no engaged Target LLM. The
// server deliberately boots without LLM config (retrieve works); this tool is the
// one surface that needs it.
constexpr const char* kTargetLlmNotConfigured =
    "TargetLLM not configured — start server with --llm-base-url";

std::string describe_pass(const maintain::MaintainPassResult& pass) {
    return "maintenance pass complete: nodes_processed=" +
           std::to_string(pass.nodes_processed) + ", flattened=" +
           std::to_string(pass.flattened) + ", regrouped=" +
           std::to_string(pass.regrouped) + ", deferred=" +
           std::to_string(pass.deferred) + ", truncated=" +
           std::to_string(pass.truncated) + ", errors=" +
           std::to_string(pass.errors) + ", restructure_pending=" +
           (pass.restructure_pending ? "true" : "false");
}

}  // namespace

void register_default_tools(mcp::McpServer& server, core::Tree& tree,
                            const core::Embedder& embedder, core::TreeStore& store,
                            const std::optional<std::reference_wrapper<const maintain::TargetLLM>>& llm,
                            core::Calibration& calib, std::size_t default_budget,
                            float alpha_1) {
    server.register_tool(
        "retrieve", "Retrieves context for a prompt from the knowledge tree.",
        kRetrieveInputSchema,
        [&tree, &embedder, &calib, default_budget](
            const nlohmann::json& arguments) -> mcp::McpToolResult {
            // Semantic checks ONLY (the dispatch layer already validated shape,
            // types, and required fields against the schema).
            const std::string prompt = arguments.at("prompt").get<std::string>();
            if (prompt.empty()) {
                return mcp::McpToolResult{"retrieve: prompt must not be empty",
                                     /*is_error=*/true};
            }

            std::size_t budget = default_budget;
            const auto budget_it = arguments.find("budget");
            if (budget_it != arguments.end()) {
                // Dispatch guarantees an integer here, but nlohmann stores values
                // above INT64_MAX as number_unsigned — the signed get() below would
                // throw json::type_error, mapping to -32603 (a server error) for
                // client input. Reject early as a tool-level isError instead.
                if (budget_it->is_number_unsigned() &&
                    budget_it->get<std::uint64_t>() >
                        static_cast<std::uint64_t>(
                            std::numeric_limits<std::int64_t>::max())) {
                    return mcp::McpToolResult{"retrieve: budget too large",
                                         /*is_error=*/true};
                }
                // The explicit int64 -> size_t conversion happens only after the
                // >= 1 boundary reject (satisfies -Wconversion -Wsign-conversion).
                const std::int64_t requested = budget_it->get<std::int64_t>();
                if (requested < 1) {
                    return mcp::McpToolResult{"retrieve: budget must be at least 1",
                                         /*is_error=*/true};
                }
                budget = static_cast<std::size_t>(requested);
            }

            const core::TreeCut cut = core::retrieve(tree, embedder, calib, prompt, budget);
            const std::string context = core::assemble_context(cut, budget);
            return mcp::McpToolResult{context, /*is_error=*/false};
        });

    server.register_tool(
        "trigger_maintain", "Runs one maintenance pass over the knowledge tree.",
        kTriggerMaintainInputSchema,
        [&tree, &embedder, &store, &calib, &llm, alpha_1](
            const nlohmann::json&) -> mcp::McpToolResult {
            if (!llm.has_value()) {
                return mcp::McpToolResult{kTargetLlmNotConfigured, /*is_error=*/true};
            }
            // ε = α₁ · fidelity_baseline (ADR-0006 §2a), computed HERE from the
            // in-memory calib at lambda entry. ≤1 pass lag, KEPT deliberately:
            // trigger_maintain refreshes the baselines internally FIRST — the
            // pass's own gates (needs_maintenance) run on the fresh medians,
            // while ε carries the calibration from the PREVIOUS reload. Pass-1
            // after boot: a fresh-DB boot gates at ε from the store-default
            // baselines, a stale-DB boot at ε from the last walk's medians. The
            // caller supplies the concrete baseline-scaled ε (maintain_subtree
            // contract — maintain_subtree.hpp).
            const maintain::MaintainOptions opts{
                .epsilon = alpha_1 * calib.fidelity_baseline};
            const maintain::MaintainPassResult pass = maintain::trigger_maintain(
                tree, embedder, llm->get(), store, calib, opts);
            // Reload the baselines the pass just persisted so subsequent retrieves
            // run against the refreshed medians.
            const auto [loss_baseline, fidelity_baseline] =
                store.load_calibration_baselines();
            calib.loss_baseline = loss_baseline;
            calib.fidelity_baseline = fidelity_baseline;
            return mcp::McpToolResult{describe_pass(pass), /*is_error=*/false};
        });
}

}  // namespace tree_rag::app
