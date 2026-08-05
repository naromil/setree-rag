#pragma once

#include <cstddef>
#include <unordered_set>

#include "tree_rag/core/capability.hpp"
#include "tree_rag/core/embedder.hpp"
#include "tree_rag/core/tree.hpp"
#include "tree_rag/core/tree_node.hpp"
#include "tree_rag/maintain/target_llm.hpp"

namespace tree_rag::maintain {

// Options of one RC4 maintenance pass (slice 4d; ADR-0005 §4, ADR-0006 §3). The
// metric gates are parameterized so the sweep can be exercised at any sensitivity;
// the v0 defaults mirror the locked calibration pool.
struct MaintainOptions {
    float epsilon{0.0F};        // summarizer ε — the offset-aware per-child fidelity
                                // floor (ADR-0005 §3). The calibrated form is
                                // α₁ · fidelity_baseline; the caller supplies the
                                // concrete baseline-scaled value.
    std::size_t k_anchor{3};    // anchor count per qualifying child (ADR-0006 §2c, locked at 3).
    float alpha{0.5F};          // own-fidelity gate for internal anchor candidates
                                // (ADR-0006 §2b, locked at 0.5): an internal
                                // descendant X is an eligible anchor only while
                                // ||fidelity(X)|| < alpha · ||fidelity(C)|| (strict).
    float lambda_loss{2.0F};    // needs_maintenance gate multiplier on the loss leg:
                                // node.loss > lambda_loss · cal.loss_baseline
                                // (placeholder, ADR-0006 §3).
    float lambda_fid{2.0F};     // needs_maintenance gate multiplier on the
                                // fidelity-magnitude leg:
                                // ||node.fidelity|| > lambda_fid · cal.fidelity_baseline
                                // (placeholder, ADR-0006 §3).
    std::size_t delta{1};       // depth-anomaly offset (step 1): a child C_k of P
                                // breaches iff C_k.subtree_depth >
                                // median(subtree_depth of P's children) + delta.
};

// The outcome of one maintain_subtree call. Exactly one structural action can fire
// per call (first trigger wins); the remaining flags report why nothing else was
// attempted or what the caller must do next.
struct MaintainResult {
    bool flattened{false};           // depth-anomaly promotion performed (step 1): one
                                     // grandchild moved up to P, then re-summarized.
    bool regrouped{false};           // clustering-based regroup performed (step 3): the
                                     // anomalous child's children were re-partitioned.
    bool truncated{false};           // the last summarize call hard-truncated (E4) —
                                     // lossy by construction (step 4 escalation).
    bool deferred{false};            // a regroup was needed but could not run: the child
                                     // set is ≥ k_min (Leiden path, slice 4f) or the LLM
                                     // clustering failed after its internal retry — no
                                     // change was made.
    bool restructure_needed{false};  // RC2 floor failed after N = 2 re-summary attempts
                                     // (step 4) — the parent of P must regroup P's
                                     // children on its next pass (flagged in the sweep).
};

// The RC4 maintenance gate (ADR-0006 §3): a node needs maintenance iff either leg
// breaches its calibrated baseline —
//   node.loss > opts.lambda_loss · cal.loss_baseline
//   || node.fidelity || > opts.lambda_fid · cal.fidelity_baseline
// A total, pure predicate over stored state: it never throws and never mutates.
// `||node.fidelity||` is the L2 norm of the stored vector; an EMPTY fidelity
// contributes norm 0 (leaves, and nodes whose DP has not run, are never gated by
// the fidelity leg — the sweep skips leaves anyway).
bool needs_maintenance(const tree_rag::core::Node& node,
                       const tree_rag::core::Calibration& cal,
                       const MaintainOptions& opts);

// The RC4 maintainer state machine for ONE subtree rooted at P (ADR-0005 §4,
// ADR-0006 §3): the metric-gated walk that decides, in order, whether to flatten a
// depth-anomalous child, defer an arity-breach regroup, regroup an anomalous or
// flagged child's children, or re-summarize P against the RC2 floor.
//
// Exactly ONE step can fire per call — the first trigger that fires executes and
// returns; there is NO recursion inside maintain_subtree (the caller drives the
// walk via maintenance_sweep).
//
//   Step 1 — depth anomaly → flatten. Let children = P's children. If any child C_k
//     has C_k.subtree_depth > median(subtree_depth of children) + opts.delta, pick
//     the breaching child with the MAXIMUM subtree_depth (tie → lowest NodeId). If
//     C_k has fewer than 2 children the flatten is impossible (promoting its only
//     child would strand C_k as a childless internal — the arena has no node
//     deletion) and the machine falls through to step 2. Otherwise G* = C_k's child
//     with the maximum subtree_depth (tie → lowest NodeId) is removed from
//     C_k.child_ids and appended to P.child_ids (remaining children keep their
//     order), then summarize_subtree(C_k) and summarize_subtree(P) run bottom-up,
//     then compute_subtree_depths. Returns {flattened = true}.
//
//   Step 2 — arity anomaly → regroup (deferred in this slice). If P has more than 7
//     children, the regroup requires Leiden (k_min = 5 ≤ |set|) which lands in
//     slice 4f: returns {deferred = true} with NO structural change.
//
//   Step 3 — RC3 loss anomaly / flagged child → regroup that child's children.
//     Find the child C_k of P with the LOWEST NodeId such that
//     flagged_children.contains(C_k) OR loss(C_k) > 3 · median(loss of P's
//     children). If none, fall through to step 4. Otherwise regroup C_k's children
//     S:
//       * S.size() ≥ 5 (k_min) → {deferred = true}, no change (Leiden pending).
//       * Else LLM-cluster S (cluster_children_llm). On clustering failure after
//         its internal retry → {deferred = true}, no change (tree untouched).
//       * If every group is a singleton OR exactly one group holds all of S →
//         no-change short-circuit: {} (regrouped = false), no structural change.
//       * Materialize (no node deletion anywhere): every non-singleton group gets
//         a NEW internal node (text "", child_ids = the group's members,
//         own_embedding = component-wise mean of the members' own_embeddings,
//         fidelity/loss/subtree_depth defaulted); C_k is re-purposed: its child_ids
//         become the FIRST non-singleton group's members followed by the singleton
//         members in their original relative order; every OTHER non-singleton
//         group's new node is appended to P.child_ids (new siblings of C_k). Then
//         summarize_subtree runs bottom-up over each new group node (creation
//         order), then C_k, then P; then compute_subtree_depths. Returns
//         {regrouped = true}.
//
//   Step 4 — RC2 re-summarize attempts (only when no structural trigger fired).
//     floor = 1.5 · median({ ||fidelity(C_i)|| : C_i children of P }). Attempt 1:
//     summarize_subtree(P); if !truncated && ||fidelity(P)|| < floor → {}. Attempt
//     2: same; on success → {} (truncated is false here by the guard). If both
//     attempts fail (truncated OR still above the floor) →
//     {truncated = last attempt's flag, restructure_needed = true} — the parent
//     must act on P. (||fidelity(P)|| is fresh after each attempt because
//     summarize_subtree recomputes the whole-tree DP; a truncated summary counts
//     as a failed attempt — it is lossy by construction.)
//
// Guards (fail fast, BEFORE any LLM call or tree mutation):
//   * P must exist — Tree::node(P) throws std::out_of_range (a std::logic_error
//     subclass), propagated as-is.
//   * P must be internal (else std::logic_error) and have ≥ 1 child (else
//     std::logic_error).
//   * embedder.dim() must be positive (else std::logic_error).
//   * The step-3 regroup target C_k must be internal with ≥ 1 child — a flagged or
//     loss-anomalous LEAF (or childless internal) is a malformed trigger (else
//     std::logic_error). Leaves cannot breach the loss gate (their loss is 0), so
//     this can only be reached by an ill-formed flagged set.
//   * Step 3/4 read stored fidelity with the ambient dimension demanded: a node
//     whose fidelity is missing or wrong-sized throws std::logic_error (the
//     stored-state design decision (B) shared with insert_leaf/summarize_subtree).
//
// summarize_subtree's own contracts (options validation, embedding/fidelity
// presence, re-embed dimension) apply to every internal call and propagate as-is.
// NOTE: a step's structural move happens BEFORE its summarize calls; if a
// summarize throws mid-step the tree is left structurally valid but partially
// re-summarized — the next sweep pass repairs it (maintenance is idempotent in
// that sense). No persistence: the caller (slice 4e) saves.
MaintainResult maintain_subtree(tree_rag::core::Tree& tree,
                                const tree_rag::core::Embedder& embedder,
                                const TargetLLM& llm, const MaintainOptions& opts,
                                tree_rag::core::NodeId P,
                                const std::unordered_set<tree_rag::core::NodeId>&
                                    flagged_children);

// Post-order (children-before-parent) maintenance sweep over the whole tree: for
// every internal node P — the root included — process P iff
// needs_maintenance(P, cal, opts) OR some child of P is flagged (a flagged child's
// fix must not be skipped because the parent fails the gate). Leaves are skipped
// entirely; an empty tree is a no-op.
//
// `flagged` is ONE local set shared across the whole sweep: whenever a node's
// maintain result carries restructure_needed, that node is inserted, so its parent
// is driven to regroup it on this same pass. The current flagged set is passed to
// every maintain_subtree call.
//
// Children are SNAPSHOTTED before recursing: a child's regroup appends freshly
// summarized new children to P which are skipped by the gate this pass — that is
// fine (they are brand-new and already summarized). The sweep does NOT persist
// anything (slice 4e owns saving).
void maintenance_sweep(tree_rag::core::Tree& tree,
                       const tree_rag::core::Embedder& embedder,
                       const TargetLLM& llm, const MaintainOptions& opts,
                       const tree_rag::core::Calibration& cal);

}  // namespace tree_rag::maintain
