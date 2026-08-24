#pragma once

#include <cstddef>
#include <vector>

#include "setr/core/capability.hpp"
#include "setr/core/embedder.hpp"
#include "setr/core/tree.hpp"
#include "setr/core/tree_node.hpp"
#include "setr/maintain/maintenance_pass.hpp"
#include "setr/maintain/target_llm.hpp"

namespace setr::maintain {

// A connected lossy region of the tree (ADR-0021 Decision 5): the topmost lossy
// node P plus the healthy endpoints where the component traversal stopped
// (ADR-0021 Decision 10). Endpoints enter as SUBTREE DESCRIPTORS: a leaf is a
// trivial endpoint, while a healthy ≥2-child internal endpoint is dissolved to
// its leaves and its subtree is REPRODUCED exactly (via must-link constraints,
// ADR-0022), inheriting its summary + fidelity — it is NOT re-clustered as a
// flat leaf. The rebuilt region is NOT guaranteed to equal a fresh build over
// the same leaf multiset (ADR-0021 acceptance criterion removed in a later
// phase): endpoints are frozen, so the result mimics a full leaf rebuild but is
// leaf-mass-aware and balanced above the endpoint roots.
struct Component {
    setr::core::NodeId topmost = 0;             // P — the topmost lossy node of the region
    std::vector<setr::core::NodeId> endpoints;  // leaves + healthy ≥2-child internals
    std::size_t node_count = 0;                 // lossy nodes in the region (P + its claimed
                                                // lossy descendants) — the nodes the
                                                // structural phase processes
};

// The outcome of one component rebuild (ADR-0021 Decisions 9/11/12).
struct ComponentRebuildResult {
    bool rebuilt{false};              // the rebuild ran and P became the rebuilt root
    bool skipped{false};              // below the min-component-size floor: no mutation
    std::size_t new_nodes{0};         // internal nodes the rebuild materialized (the
                                      // levels[1..] of the shared primitive; wrappers
                                      // are never counted)
    std::size_t reproduced_count{0};  // the number of endpoint-subtree internal
                                      // nodes the rebuild REPRODUCED (re-created
                                      // as new arena nodes inheriting their
                                      // summaries + fidelity, excluded from
                                      // `levels` so they are never re-summarized)
    std::size_t errors{0};            // summarize_subtree calls that threw
                                      // std::runtime_error (the failed node is untouched
                                      // and retried next pass)
};

// The structural phase's component scan (ADR-0021 Decision 5/10): top-down,
// topmost-first, over the lossy nodes not yet claimed by a component. A node
// joins a component iff it breaches the loss leg of the maintenance gate —
// per_level_loss(node) > opts.lambda_loss · cal.loss_baseline (the fidelity leg
// drives re-summarization, never a rebuild). For each topmost lossy node P the
// scan traverses P's subtree:
//   lossy node            -> joins the component, continue down
//   1-child internal      -> transparent, pass through (no endpoint)
//   leaf / healthy ≥2     -> endpoint, preserved as-is (traversal stops)
// and returns one Component per topmost lossy region, in topmost-first order.
//
// Pure: read-only over stored state — no LLM calls, no mutation, no persistence.
// An empty tree returns an empty vector. Leaves are never lossy (their loss is
// 0), so they are never component roots; a lossy node inside an already-claimed
// component is not re-claimed (it belongs to the topmost component above it).
std::vector<Component> find_components(const setr::core::Tree &tree,
                                       const setr::core::Calibration &cal,
                                       const MaintainOptions &opts);

// Rebuild ONE component (ADR-0021 Decisions 9/11/12): re-cluster the component's
// endpoints with the shared build primitive (cluster_hierarchy — the same
// multi-level loop as build_tree, k_neighbors pinned to 32, the build default;
// knn_graph clamps k >= n-1 to the complete graph on positive-sim pairs), make P
// the root of the rebuilt hierarchy, then summarize the new internal nodes
// bottom-up (levels[1..size-1]) and P via summarize_subtree.
//
// Endpoints enter as SUBTREE DESCRIPTORS (ADR-0022): a leaf is a trivial
// endpoint, while a healthy ≥2-child internal endpoint is dissolved to its
// leaves and its subtree is REPRODUCED exactly (via Leiden must-link forced
// groups), inheriting its summary + fidelity — it is NOT re-clustered as a flat
// leaf. cluster_hierarchy detects internal members internally, so the
// endpoint-aware path is selected automatically; the caller passes the endpoint
// roots as `members` unchanged. The rebuilt region is NOT guaranteed to equal a
// fresh build over the same leaf multiset (the ADR-0021 acceptance criterion is
// being removed in a later phase): endpoints are frozen, so the result mimics a
// full leaf rebuild but is leaf-mass-aware and balanced above the endpoint
// roots.
//
// Endpoint centroids are derived per ADR-0003: centroid = own_embedding +
// fidelity (leaves have zero fidelity, so a leaf's centroid is its own_embedding).
// The rebuild is deterministic and LLM-free up to the summarization phase; the
// only LLM calls are the summarize_subtree calls.
//
// Below the min-component-size floor (endpoints.size() < opts.min_component_size,
// ADR-0021 Decision 12) the rebuild is SKIPPED: skipped=true, no mutation — the
// component's loss leg stays breached and the next event retries it. The below-
// floor skip runs right after the cheap structural guards (P exists / internal /
// has children / endpoints non-empty) and BEFORE the endpoint dimension and
// descendant validation, so a below-floor component — the common case, a single
// shallow lossy node — skips without paying for the O(subtree) descendant walk
// and the per-endpoint dimension checks. find_components is the only producer of
// components, so a skipped component is never validated (its endpoints are never
// dimension- or descendant-checked).
//
// Root rule (ADR-0021 Decision 11): P itself becomes the root of the rebuilt
// hierarchy — P adopts the primitive root's children and own_embedding. The
// primitive's new_root becomes a dead (unreferenced) node left in the arena; the
// arena stays append-only, so the old lossy region's nodes remain unreferenced
// too. The splice-P-away rule is retired: P is never spliced away, and the tree
// root is never rewritten (a non-root rebuild preserves the tree root). P's
// adopted children are homogeneous (all internal after cluster_hierarchy's
// wrapping, or all leaves in the converged all-leaf case), so P stays a valid
// leaf-parent (Layer Invariant, ADR-0018 §1).
//
// Summarization uses summarize_subtree's WholeTree scope — NOT build_tree's
// Subtree scope — so every ancestor gets FRESH FIDELITY after each commit (the
// DP recompute); only the target node's SUMMARY TEXT is rewritten (ADR-0021
// Decision 7). Per-node std::runtime_error isolation: a failed node is
// untouched and retried next pass; std::logic_error / std::out_of_range
// propagate (a corrupted arena fails loudly). The new internal nodes are
// summarized bottom-up over levels[1..size-1] (the last level is the dead root,
// never summarized), then P (its children changed) is always summarized. In the
// endpoint-aware path levels[0] is the DISSOLVED LEAF SET (not the input
// members) and reproduced endpoint nodes are excluded from `levels`, so they
// are never re-summarized (no LLM calls for them) — they keep their inherited
// summaries + fidelity. `levels` may contain EMPTY vectors (a level that
// produced only reproductions/singletons); iterating them is a no-op.
//
// Contracts (fail fast, BEFORE any mutation or LLM call):
//   * P must exist; Tree::node(P) throws std::out_of_range (a std::logic_error
//     subclass) for a nonexistent id, propagated as-is.
//   * P must be internal (else std::logic_error) and have ≥ 1 child (else
//     std::logic_error).
//   * endpoints must be non-empty (else std::logic_error).
//   * every endpoint must be a descendant of P (else std::logic_error) — the
//     cheap O(subtree) guard. find_components is the only producer and always
//     satisfies this; the guard catches a direct caller passing an endpoint
//     outside P's subtree (a corrupt region).
//   * embedder.dim() must be positive (else std::logic_error).
//   * every endpoint must carry a set own_embedding and a computed fidelity of
//     exactly embedder.dim() components (else std::logic_error) — the
//     stored-state design decision (B) shared with insert_leaf/summarize_subtree.
//   * cluster_hierarchy's own contracts apply (resolution > 0, k_neighbors >= 1,
//     centroid dimension agreement — else std::invalid_argument/std::logic_error).
//   * summarize_subtree's own contracts apply to each summarize call; a
//     std::runtime_error (an LLM failure) is isolated per node, while
//     std::logic_error / std::out_of_range propagate.
ComponentRebuildResult rebuild_component(setr::core::Tree &tree,
                                         const setr::core::Embedder &embedder, const TargetLLM &llm,
                                         const MaintainOptions &opts, setr::core::NodeId P,
                                         const std::vector<setr::core::NodeId> &endpoints);

}  // namespace setr::maintain
