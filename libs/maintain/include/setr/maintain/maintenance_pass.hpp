#pragma once

#include <cstddef>
#include <vector>

#include "setr/core/capability.hpp"
#include "setr/core/embedder.hpp"
#include "setr/core/tree.hpp"
#include "setr/core/tree_node.hpp"
#include "setr/core/tree_store.hpp"
#include "setr/maintain/maintain_subtree.hpp"
#include "setr/maintain/target_llm.hpp"

namespace setr::maintain {

// The aggregated outcome of one full maintenance pass (slice 4e; ADR-0004 §3b,
// ADR-0006 §3): the per-node MaintainResult flags summed over the nodes the pass
// processed, plus the pass-level error and escalation counts. `errors` counts the
// runtime failures that were isolated per node (the failed node is untouched and
// retried next pass); `restructure_pending` is set when ANY processed node asked
// its parent to regroup it (MaintainResult::restructure_needed).
struct MaintainPassResult {
    std::size_t nodes_processed{0};   // nodes the gate-or-flag fired on (leaves never counted)
    std::size_t flattened{0};         // depth-anomaly flattens performed (step 1)
    std::size_t regrouped{0};         // clustering regroups materialized (step 2)
    std::size_t deferred{0};          // regroups deferred — the LLM clustering
                                      // failed after its internal retry. The
                                      // deterministic regroup never defers.
    std::size_t truncated{0};         // RC2 attempts that hard-truncated (E4, step 3)
    std::size_t errors{0};            // maintain_subtree calls that threw std::runtime_error
    bool restructure_pending{false};  // any node asked its parent to regroup it
};

// The mutation-driven baseline refresh (ADR-0006 §1, §2a): a pure, read-only walk
// that collects the PER-LEVEL loss (raw loss divided by subtree_depth + 1) and
// ||fidelity|| of every INTERNAL node (leaves are 0/0 by definition and never
// counted), takes the lower-middle median of each (even count → index (n-1)/2 —
// the same convention as the flatten median), persists both via
// store.save_calibration_baselines, and returns a Calibration whose
// loss_baseline/fidelity_baseline are refreshed while beta/tau are preserved.
// The per-level convention keeps the baseline on the same scale as the
// capability score and the maintenance gates, which normalize raw loss the same
// way — raw loss is monotone in subtree depth (ADR-0003 §4), so a raw-loss
// baseline would over-weight deep subtrees.
//
// The refresh runs at the END of every tree-modifying operation — build_tree,
// insert_leaf, and run_maintenance_pass (mutation-driven calibration; the
// periodic 30s walk is gone). trigger_maintain additionally refreshes BEFORE the
// pass so the pass gates run on fresh medians.
//
// Edge cases and failure modes:
//   * An empty tree, or a tree with NO internal nodes, has no median: the store
//     write is SKIPPED entirely and `cal` is returned unchanged.
//   * The store write is NOT caught: a persistence failure propagates (fail
//     fast — a pass must never run against baselines that silently failed to
//     persist).
//   * No embedder is involved: the norm is taken over the stored fidelity vector
//     as-is; an EMPTY fidelity (a node the DP has not touched) contributes 0,
//     mirroring needs_maintenance's empty-fidelity convention.
core::Calibration refresh_baselines(const core::Tree &tree, core::TreeStore &store,
                                    const core::Calibration &cal);

// The read-only host probe for threshold-triggered early maintenance (ADR-0004
// §3b): returns every INTERNAL node whose stored state passes needs_maintenance
// under `cal`/`opts`, in ascending NodeId order (deterministic — the result
// depends only on the arena, never on traversal order). Leaves never pass (their
// loss is 0 and their fidelity is empty). Pure: no LLM calls, no mutation, no
// persistence. An empty tree returns an empty vector.
std::vector<core::NodeId> due_for_maintenance(const core::Tree &tree, const core::Calibration &cal,
                                              const MaintainOptions &opts);

// The 5-minute maintenance cadence (also fired early by the host when
// due_for_maintenance is non-empty): runs the RC4 maintainer state machine over
// the in-memory tree with PER-NODE ERROR ISOLATION, then persists once.
//
// Traversal mirrors maintenance_sweep exactly: post-order (children before
// parent) from the root, a per-call snapshot of children taken BEFORE recursing
// (a child's regroup appends brand-new, already-summarized children that are
// skipped this pass), and ONE sweep-local flagged set — a node whose result
// carries restructure_needed is inserted so its parent regroups it on this same
// pass; the current flagged set is passed to every maintain_subtree call.
// Leaves are skipped entirely; an empty tree returns an empty result.
//
//   * Each maintain_subtree call is wrapped in `try { ... } catch (const
//     std::runtime_error&) { ++result.errors; }` — an LLM failure (e.g. the
//     clustering retry exhausted) is isolated to its node, the sweep continues,
//     and the failed node — untouched — is retried next pass.
//   * std::logic_error / std::out_of_range are NOT caught: a corrupted arena
//     fails loudly (fail fast).
//   * After the walk the tree is persisted ONCE via store.save_tree(tree):
//     partial progress survives; failed nodes were never modified. An empty tree
//     is still persisted (harmlessly — TreeStore's replace-all semantics).
//   * The pass ENDS with a mutation-driven baseline refresh:
//     refresh_baselines(tree, store, cal) recomputes and persists the medians
//     over the post-pass tree (an empty tree skips the refresh's write).
//   * The result accumulates per-node counts: flattened/regrouped/deferred/
//     truncated sum the corresponding MaintainResult flags; nodes_processed
//     counts the nodes the gate-or-flag fired on (including the ones whose
//     maintain_subtree call then threw — those count as errors);
//     restructure_pending is set iff ANY MaintainResult carried
//     restructure_needed.
//
// Contrast with maintenance_sweep: the sweep throws on the first hard failure
// and never persists; this pass isolates runtime errors per node and owns the
// save. Both are kept — the sweep stays the low-level walk (its 4d tests are
// unchanged), this pass is the host-facing cadence.
MaintainPassResult run_maintenance_pass(core::Tree &tree, const core::Embedder &embedder,
                                        const TargetLLM &llm, core::TreeStore &store,
                                        const core::Calibration &cal, const MaintainOptions &opts);

// One-shot convenience for the MCP trigger_maintain tool: refreshes the
// calibration baselines FIRST (fresh baselines drive the pass gates — a pass run
// against stale baselines would gate at yesterday's medians), then runs
// run_maintenance_pass with the refreshed Calibration (beta/tau preserved).
// run_maintenance_pass itself ends with its own post-pass refresh, so the store
// stays calibrated after the pass. Returns the pass result. Empty tree:
// refresh_baselines skips its write, run_maintenance_pass persists the empty
// tree and returns an empty result.
MaintainPassResult trigger_maintain(core::Tree &tree, const core::Embedder &embedder,
                                    const TargetLLM &llm, core::TreeStore &store,
                                    const core::Calibration &cal, const MaintainOptions &opts);

}  // namespace setr::maintain
