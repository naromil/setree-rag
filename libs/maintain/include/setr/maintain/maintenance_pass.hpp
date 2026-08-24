#pragma once

#include <cstddef>
#include <vector>

#include "setr/core/capability.hpp"
#include "setr/core/embedder.hpp"
#include "setr/core/tree.hpp"
#include "setr/core/tree_node.hpp"
#include "setr/core/tree_store.hpp"
#include "setr/maintain/target_llm.hpp"

namespace setr::maintain {

// Options of one maintenance pass (ADR-0021): the metric gates are parameterized
// so the pass can be exercised at any sensitivity; the v0 defaults mirror the
// locked calibration pool. The two legs of the maintenance gate route to
// different actions (ADR-0021 Decision 5): the loss leg drives the component
// rebuild (structural phase), the fidelity leg drives the whole-tree
// re-summarization (summarization phase).
struct MaintainOptions {
    float epsilon{0.0F};      // summarizer ε — the offset-aware per-child fidelity
                              // floor (ADR-0005 §3). The calibrated form is
                              // α₁ · fidelity_baseline; the caller supplies the
                              // concrete baseline-scaled value.
    std::size_t k_anchor{3};  // anchor count per qualifying child (ADR-0006 §2c, locked at 3).
    float lambda_loss{2.0F};  // maintenance gate multiplier on the loss leg:
                              // per_level_loss(node) > lambda_loss · cal.loss_baseline
                              // (placeholder, ADR-0006 §3).
    float lambda_fid{2.0F};   // maintenance gate multiplier on the
                              // fidelity-magnitude leg:
                              // ||node.fidelity|| > lambda_fid · cal.fidelity_baseline
                              // (placeholder, ADR-0006 §3).
    float resolution{1.0F};   // Leiden modularity resolution for the shared build
                              // primitive's clustering (ADR-0021 Decision 9):
                              // higher → more, smaller groups.
    std::size_t min_component_size{5};  // the component-rebuild floor (ADR-0021
                                        // Decision 12): a component must have at
                                        // least this many endpoints for the rebuild
                                        // to run; below it the rebuild is skipped
                                        // and retried on the next event. The build's
                                        // clustering contract is meaningful for
                                        // groups of ≥ 5; the floor is configurable
                                        // via SETR_CONFIG (host-side wiring).
};

// The aggregated outcome of one full maintenance pass (ADR-0021 procedure): the
// 4-phase drain pass's counts — the nodes the pass processed, the components the
// structural phase found/rebuilt/skipped, the nodes the summarization phase
// re-summarized, and the per-node runtime failures that were isolated (the failed
// node is untouched and retried next pass).
struct MaintainPassResult {
    std::size_t nodes_processed{0};      // total nodes the pass processed (component
                                         // nodes + re-summarized nodes)
    std::size_t components_found{0};     // lossy components the structural phase found
    std::size_t components_rebuilt{0};   // components rebuilt (≥ floor)
    std::size_t components_skipped{0};   // components skipped (below the floor)
    std::size_t nodes_re_summarized{0};  // nodes the fidelity leg re-summarized
    std::size_t errors{0};               // per-node runtime failures isolated
};

// The baseline refresh (ADR-0006 §1, §2a): a pure, read-only walk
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
// The refresh runs ONLY at the end of build_tree (a full clean-tree build) and
// after a component rebuild in run_maintenance_pass Phase 4 (components_rebuilt
// > 0). It does NOT run after insert_leaf, at pass start, or in
// trigger_maintain: the baseline is the STABLE reference from the last clean
// state, so uniform degradation (the whole tree rots evenly) raises the gate
// numerators against the fixed baseline until the whole tree breaches and the
// existing component-rebuild mechanism rebuilds it — Phase 4 then re-derives
// the baseline to the new clean state. Self-correcting, no new mechanism.
//
// Edge cases and failure modes:
//   * An empty tree, or a tree with NO internal nodes, has no median: the store
//     write is SKIPPED entirely and `cal` is returned unchanged.
//   * The store write is NOT caught: a persistence failure propagates (fail
//     fast — a pass must never run against baselines that silently failed to
//     persist).
//   * No embedder is involved: the norm is taken over the stored fidelity vector
//     as-is; an EMPTY fidelity (a node the DP has not touched) contributes 0,
//     mirroring the maintenance gate's empty-fidelity convention.
core::Calibration refresh_baselines(const core::Tree &tree, core::TreeStore &store,
                                    const core::Calibration &cal);

// The maintenance pass (ADR-0021 procedure): the 4-phase drain pass over the
// in-memory tree with PER-NODE ERROR ISOLATION, then a single end-of-pass
// save_tree.
//
//   Phase 1 — no refresh: the pass gates on the calibration passed in / loaded
//     from the store (the stable reference from the last clean state).
//   Phase 2 — structural phase (LLM-free up to summarization): find_components
//     over the lossy regions, then rebuild_component for each component at or
//     above the min-component-size floor (ADR-0021 Decisions 5/9/12). The
//     rebuild's only LLM calls are its summarize_subtree calls.
//   Phase 3 — summarization phase (LLM-bound): a whole-tree
//     core::compute_fidelity_loss(tree, d_emb) FIRST (so the fidelity leg gates
//     on fresh fidelity), then re_summarize_fidelity_pass (ADR-0021 Decision 7).
//   Phase 4 — refresh_baselines ONLY after a component rebuild
//     (components_rebuilt > 0): the baseline is re-derived to the new clean
//     state. Re-summarization alone does NOT refresh — the tree's structure is
//     unchanged, so the baseline stays at the last clean-state reference.
//
// The tree is persisted ONCE via store.save_tree(tree) at the end — partial
// progress survives; failed nodes were never modified. An empty tree is still
// persisted (harmlessly — TreeStore's replace-all semantics) and returns an
// empty result.
//
// Per-node error isolation: rebuild_component and re_summarize_fidelity_pass
// each isolate std::runtime_error (an LLM failure) to its node — the failed node
// is untouched and retried next pass — and the pass aggregates those into
// `errors`. std::logic_error / std::out_of_range are NOT caught: a corrupted
// arena fails loudly (fail fast).
MaintainPassResult run_maintenance_pass(core::Tree &tree, const core::Embedder &embedder,
                                        const TargetLLM &llm, core::TreeStore &store,
                                        const core::Calibration &cal, const MaintainOptions &opts);

// One-shot convenience for the MCP trigger_maintain tool: runs
// run_maintenance_pass with the calibration passed in (the passed-in/loaded cal —
// beta/tau preserved). No pre-pass refresh: the baseline is the stable reference
// from the last clean state, and only a component rebuild (Phase 4) re-derives
// it. Returns the pass result. Empty tree: run_maintenance_pass persists the
// empty tree and returns an empty result.
MaintainPassResult trigger_maintain(core::Tree &tree, const core::Embedder &embedder,
                                    const TargetLLM &llm, core::TreeStore &store,
                                    const core::Calibration &cal, const MaintainOptions &opts);

// The whole-tree fidelity re-summarization leg (ADR-0021 Decision 7): a
// bottom-up pass over every INTERNAL node that re-summarizes P iff the fidelity
// leg of the maintenance gate fires on P's STORED fidelity —
//   ||fidelity(P)|| > opts.lambda_fid · cal.fidelity_baseline
// — and returns the count of nodes re-summarized. Leaves are skipped entirely
// (their fidelity is empty -> norm 0, never above a positive threshold); an
// empty tree returns 0.
//
// The pass MUST run AFTER a whole-tree core::compute_fidelity_loss(tree, d_emb)
// (the caller — the summarization phase of the ADR-0021 procedure — does this):
// it gates on FRESH fidelity, so a stale ancestor whose children changed (P
// adopted the rebuilt hierarchy's root children and own_embedding) is
// caught, never skipped because its stored fidelity is stale. Each successful
// summarize_subtree recomputes the whole-tree DP, so a parent's gate reads
// fidelity that already reflects its re-summarized children (bottom-up).
//
// Per-node error isolation, mirroring run_maintenance_pass: each
// summarize_subtree call is wrapped in `try { ... } catch (const
// std::runtime_error&) { }` — an LLM failure is isolated to its node, the pass
// continues, and the failed node — untouched — is retried next pass. The failed
// node is NOT counted in the return. std::logic_error / std::out_of_range are
// NOT caught: a corrupted arena fails loudly (fail fast).
//
// No persistence: the caller (Phase 4) owns saving. No structural action: this
// leg only re-summarizes — structure is owned by the loss leg (the component
// rebuild).
//
// NOTE (no-escalation thrashing): a node whose fidelity cannot be driven below
// the threshold is re-summarized EVERY pass — there is no RC2-style escalation
// into a structural action (ADR-0021 Decision 7 retires it). This is
// acceptable: structure is owned by the loss leg, and the fidelity leg only
// re-summarizes.
//
// Contracts (fail fast, BEFORE any LLM call):
//   * The tree must be DP-consistent: core::compute_fidelity_loss must have run
//     (every internal node carries a set, ambient-dimension fidelity) — the
//     caller's contract, documented above.
//   * summarize_subtree's own contracts (options validation, embedding/fidelity
//     presence, re-embed dimension) apply to every internal call and propagate
//     as-is.
std::size_t re_summarize_fidelity_pass(core::Tree &tree, const core::Embedder &embedder,
                                       const TargetLLM &llm, const MaintainOptions &opts,
                                       const core::Calibration &cal);

}  // namespace setr::maintain
