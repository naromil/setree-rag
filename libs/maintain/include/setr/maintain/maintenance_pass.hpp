#pragma once

#include <cstddef>
#include <cstdint>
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
// Declared here (fixed underlying type) so this header stays free of sqlite3.h;
// the definition and its full contract live in sqlite_tree_store.hpp.
enum class OracleIdSpace : std::uint8_t;
}  // namespace setr::store

// Two-phase drain (ADR-0023 structural-gap closure): incremental_rebuild
// (per-level dirty evaluation against the persisted oracle, G1 kNN patch at
// every dirty level, affected-community recomputation with parent preservation,
// interval carry via subtree_depth set at parent creation) recomputes fidelity
// internally before recording the oracle -> re_summarize_faithfulness_pass
// (structural completeness — empty text or unset own_embedding — always
// re-summarizes, so the rebuild's Empty nodes are filled; while
// MaintainOptions::faithfulness_gate_enabled is set it additionally gates
// faithfulness = round(100·cos) ∈ [-100,100], unknown when empty or r<1e-6, and
// faithfulness < threshold (default 60) or unknown, argmax tie lowest NodeId,
// wrapper fusion) -> atomic save_tree_with_hierarchy. The flag is false by
// default (a deliberate TEMPORARY bypass, user-requested). No separate
// compute_fidelity_loss / compute_subtree_depths pass runs in the maintenance
// path.
namespace setr::maintain {
// The auto-concurrency cap for pool-based passes (build_tree's per-community
// summarization and the faithfulness pass's draft phase): a max_concurrency of
// 0 resolves to this cap, 1 means sequential, >1 means parallel. ThreadPool
// lazily spawns min(max_workers, jobs) workers, so the cap costs nothing for a
// small pass.
inline constexpr std::size_t kAutoConcurrencyCap = 256;

struct MaintainOptions {
    float epsilon{0.0F};             // summarizer ε — absolute per-child fidelity floor
    std::size_t k_anchor{3};         // anchor count per qualifying child (ADR-0006 §2c)
    int faithfulness_threshold{60};  // re-summarize iff faithfulness < threshold or unknown
                                     // ([-100,100]); read only when faithfulness_gate_enabled
    // TEMPORARY, user-requested: false — the shipped default — disables the
    // faithfulness gate, so re_summarize_faithfulness_pass drafts only
    // structurally incomplete nodes (empty text or unset own_embedding) and never
    // reads faithfulness_threshold. true restores the threshold- and
    // unknown-driven gate above. Remove the flag when the gate is re-enabled.
    bool faithfulness_gate_enabled{false};
    float resolution{1.0F};       // Leiden modularity gamma for incremental_rebuild
    std::size_t k_neighbors{32};  // exact-kNN neighborhood size for hierarchy_state
    std::size_t max_concurrency{
        0};  // 0 = auto (kAutoConcurrencyCap); 1 = sequential; >1 = parallel
};

struct MaintainPassResult {
    std::size_t nodes_processed{0};  // nodes examined in the faithfulness pass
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
// Two-phase drain: incremental_rebuild (per-level dirty + G1 patch + parent
// preservation, fidelity recomputed internally) -> re_summarize_faithfulness_pass
// -> atomic persist.
// Contracts: per-node std::runtime_error isolated (LLM failure: node untouched, counted in
// errors, retried next pass; std::logic_error/out_of_range fail fast); DP precondition:
// compute_fidelity_loss must have run before faithfulness gate so centroid = emb+fid is
// fresh (stale fidelity would miss degraded parent); persistence: SqliteTreeStore overload
// uses save_tree_with_hierarchy (single BEGIN IMMEDIATE txn for nodes/edges/root +
// hierarchy_state) else generic TreeStore uses save_tree which leaves hierarchy stale by
// design per sqlite_tree_store.hpp:69-73; empty tree -> empty HierarchyState (no
// per_level_graphs), 1-leaf -> 1 level {0}. Faithfulness unknown when empty or r<1e-6.
// Oracle id space for the overloads that LOAD the persisted HierarchyState
// themselves (the ones without a `HierarchyState &hierarchy` out-parameter):
// `oracle_space` must describe the id space of the very `tree` being passed,
// because the rebuilt oracle is compared against that tree's arena ids.
//   * an engine/worker arena that the pass itself persists -> SavedArena;
//   * an arena that came from `SqliteTreeStore::load_tree()` -> LoadedTree.
// Stating the wrong space makes the dirty-level comparison and the
// parent-reuse match address other nodes, silently (see OracleIdSpace). The
// store verifies the claim against `tree` and throws instead of returning
// misaddressed ids.
MaintainPassResult run_maintenance_pass(core::Tree &tree, const setr::core::Embedder &embedder,
                                        const TargetLLM &llm, core::TreeStore &store,
                                        ::setr::store::OracleIdSpace oracle_space,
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
// `oracle_space` follows the run_maintenance_pass rule above.
MaintainPassResult trigger_maintain(core::Tree &tree, const setr::core::Embedder &embedder,
                                    const TargetLLM &llm, core::TreeStore &store,
                                    ::setr::store::OracleIdSpace oracle_space,
                                    const core::Calibration &cal, const MaintainOptions &opts);
MaintainPassResult trigger_maintain(core::Tree &tree, const core::Embedder &embedder,
                                    const TargetLLM &llm, core::TreeStore &store,
                                    HierarchyState &hierarchy, const core::Calibration &cal,
                                    const MaintainOptions &opts);

// Faithfulness re-summarization leg: bottom-up. Structural completeness (empty
// text or unset own_embedding) always re-summarizes — that is how the rebuild's
// Empty nodes get their summary, so the leg never skips them. The faithfulness
// criterion — gate faithfulness < threshold or unknown — applies only while
// MaintainOptions::faithfulness_gate_enabled is set (default false, a deliberate
// TEMPORARY bypass, user-requested).
// DP precondition: caller must have run compute_fidelity_loss so centroid is fresh; the
// commits use SummarizeDpScope::Deferred and ONE whole-tree DP runs after each level's
// commit loop, so the next level's gate/drafts read fresh fidelity at Θ(depth·N·d)
// instead of one whole-tree DP per committed node. Per-node
// std::runtime_error isolated (untouched, counted in errors, retried next pass); no
// persistence; no structural action (structure owned by incremental_rebuild).
// Faithfulness unknown when empty or r<1e-6; argmax tie -> lowest NodeId. Wrappers
// are handled in the rebuild (create_wrapper copies the leaf's text+embedding; the
// reuse loop skips 1-child leaf parents) — this pass has no wrapper branch. Overload
// with `errors` returns isolated error count.
// Concurrency (opts.max_concurrency): 0 = auto (kAutoConcurrencyCap), 1 = sequential,
// >1 = per-level parallel drafts on a ThreadPool; commits stay sequential in DFS order.
// Results are identical for ALL values (drafts only ever read committed children and
// never mutate; only wall-clock changes).
std::size_t re_summarize_faithfulness_pass(core::Tree &tree, const core::Embedder &embedder,
                                           const TargetLLM &llm, const MaintainOptions &opts,
                                           const core::Calibration &cal);
std::size_t re_summarize_faithfulness_pass(core::Tree &tree, const core::Embedder &embedder,
                                           const TargetLLM &llm, const MaintainOptions &opts,
                                           const core::Calibration &cal, std::size_t &errors);

}  // namespace setr::maintain
