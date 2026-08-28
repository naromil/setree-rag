#pragma once

#include <cstddef>
#include <vector>

#include "setr/core/capability.hpp"
#include "setr/core/embedder.hpp"
#include "setr/core/tree.hpp"
#include "setr/core/tree_node.hpp"
#include "setr/core/tree_store.hpp"
#include "setr/maintain/hierarchy_state.hpp"
#include "setr/maintain/target_llm.hpp"

namespace setr::store {
class SqliteTreeStore;
}

// Two-phase drain (ADR-0023): incremental_rebuild (dirty always-upward, G1 patch, interval carry
// via subtree_depth) -> compute_fidelity_loss -> compute_subtree_depths ->
// re_summarize_faithfulness_pass (faithfulness = round(100·cos) ∈ [-100,100],
// unknown when empty or r<1e-6, gate faithfulness < threshold (default 60) or unknown,
// argmax tie lowest NodeId, wrapper fusion) -> atomic save_tree_with_hierarchy.
namespace setr::maintain {
struct MaintainOptions {
    float epsilon{0.0F};      // summarizer ε — absolute per-child fidelity floor
    std::size_t k_anchor{3};  // anchor count per qualifying child (ADR-0006 §2c)
    int faithfulness_threshold{
        60};                 // re-summarize iff faithfulness < threshold or unknown ([-100,100])
    float resolution{1.0F};  // Leiden modularity gamma for incremental_rebuild
    std::size_t k_neighbors{32};  // exact-kNN neighborhood size for hierarchy_state
    [[deprecated("retired ADR-0023, ignored")]] float lambda_loss{
        2.0F};  // retired, ignored for compat — will be removed
    [[deprecated("retired ADR-0023, ignored")]] std::size_t min_component_size{
        5};  // retired, ignored for compat — will be removed
};

struct MaintainPassResult {
    std::size_t nodes_processed{0};  // nodes examined in the faithfulness pass
    std::size_t components_found{
        0};  // alias levels_rebuilt for compat; components_found==levels_rebuilt
    std::size_t components_rebuilt{0};
    std::size_t components_skipped{0};
    std::size_t nodes_re_summarized{0};
    std::size_t errors{0};
    std::size_t levels_rebuilt{0};  // canonical: hierarchy levels rebuilt by incremental_rebuild
    std::size_t parents_created{0};
    std::size_t wrappers_created{0};
    std::size_t empty_nodes{0};
    std::size_t reused_nodes{0};
    std::vector<std::vector<setr::core::NodeId>> dirty_levels;
};
// Maintenance pass — three overloads kept (do not refactor to single canonical).
// Two-phase drain: incremental_rebuild -> compute_fidelity_loss -> compute_subtree_depths ->
// re_summarize_faithfulness_pass -> atomic persist.
// Contracts: per-node std::runtime_error isolated (LLM failure: node untouched, counted in
// errors, retried next pass; std::logic_error/out_of_range fail fast); DP precondition:
// compute_fidelity_loss must have run before faithfulness gate so centroid = emb+fid is
// fresh (stale fidelity would miss degraded parent); persistence: SqliteTreeStore overload
// uses save_tree_with_hierarchy (single BEGIN IMMEDIATE txn for nodes/edges/root +
// hierarchy_state) else generic TreeStore uses save_tree which leaves hierarchy stale by
// design per sqlite_tree_store.hpp:69-73; empty tree -> empty HierarchyState (no
// per_level_graphs), 1-leaf -> 1 level {0}. Faithfulness unknown when empty or r<1e-6.
MaintainPassResult run_maintenance_pass(core::Tree &tree, const core::Embedder &embedder,
                                        const TargetLLM &llm, core::TreeStore &store,
                                        const core::Calibration &cal, const MaintainOptions &opts);
MaintainPassResult run_maintenance_pass(core::Tree &tree, const core::Embedder &embedder,
                                        const TargetLLM &llm, core::TreeStore &store,
                                        HierarchyState &hierarchy, const core::Calibration &cal,
                                        const MaintainOptions &opts);
MaintainPassResult run_maintenance_pass(core::Tree &tree, const core::Embedder &embedder,
                                        const TargetLLM &llm, ::setr::store::SqliteTreeStore &store,
                                        HierarchyState &hierarchy, const core::Calibration &cal,
                                        const MaintainOptions &opts);
// trigger_maintain: one-shot MCP entry — same contracts as run_maintenance_pass.
// Persists via same atomic/legacy path; keep overloads for HierarchyState callers.
MaintainPassResult trigger_maintain(core::Tree &tree, const core::Embedder &embedder,
                                    const TargetLLM &llm, core::TreeStore &store,
                                    const core::Calibration &cal, const MaintainOptions &opts);
MaintainPassResult trigger_maintain(core::Tree &tree, const core::Embedder &embedder,
                                    const TargetLLM &llm, core::TreeStore &store,
                                    HierarchyState &hierarchy, const core::Calibration &cal,
                                    const MaintainOptions &opts);

// Faithfulness re-summarization leg: bottom-up, gate faithfulness < threshold or unknown.
// DP precondition: caller must have run compute_fidelity_loss so centroid is fresh; each
// successful summarize_subtree recomputes whole-tree DP for parent gates. Per-node
// std::runtime_error isolated (untouched, counted in errors, retried next pass); no
// persistence; no structural action (structure owned by incremental_rebuild).
// Faithfulness unknown when empty or r<1e-6; argmax tie -> lowest NodeId; wrapper
// fusion for leaf children. Overload with `errors` returns isolated error count.
std::size_t re_summarize_faithfulness_pass(core::Tree &tree, const core::Embedder &embedder,
                                           const TargetLLM &llm, const MaintainOptions &opts,
                                           const core::Calibration &cal);
std::size_t re_summarize_faithfulness_pass(core::Tree &tree, const core::Embedder &embedder,
                                           const TargetLLM &llm, const MaintainOptions &opts,
                                           const core::Calibration &cal, std::size_t &errors);
std::size_t re_summarize_fidelity_pass(core::Tree &tree, const core::Embedder &embedder,
                                       const TargetLLM &llm, const MaintainOptions &opts,
                                       const core::Calibration &cal);

// Compat shims for legacy tests (ADR-0023 retired component rebuild) — move to compat.hpp
struct [[deprecated("use incremental_rebuild")]] Component {
    setr::core::NodeId topmost{0};
    std::vector<setr::core::NodeId> endpoints;
    std::size_t node_count{0};
};
[[deprecated("use incremental_rebuild")]] inline std::vector<Component>
find_components(const setr::core::Tree &, const setr::core::Calibration &,
                const MaintainOptions &) {
    return {};
}
[[deprecated("use incremental_rebuild")]] inline setr::core::Calibration
refresh_baselines(const setr::core::Tree &, const setr::core::TreeStore &,
                  const setr::core::Calibration &c) {
    return c;
}

}  // namespace setr::maintain
