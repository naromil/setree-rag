#include "setr/maintain/maintenance_pass.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <stdexcept>
#include <unordered_set>
#include <utility>
#include <vector>

#include "setr/core/fidelity.hpp"

namespace setr::maintain {

namespace {

using setr::core::Calibration;
using setr::core::Node;
using setr::core::NodeId;
using setr::core::Tree;

// DFS-from-root enumeration of every node in the arena (mirrors the store's
// collect_all_ids): Tree exposes no size()/iteration API, so a well-formed tree
// is enumerated by starting at root() and following children(), visiting each
// node exactly once. The visited set guards a malformed cyclic arena from
// infinite recursion.
std::vector<NodeId> collect_all_ids(const Tree &tree) {
    std::vector<NodeId> ids;
    std::unordered_set<NodeId> visited;
    std::function<void(NodeId)> visit = [&](NodeId id) {
        if (!visited.insert(id).second) {
            return;
        }
        ids.push_back(id);
        for (const NodeId child : tree.children(id)) {
            visit(child);
        }
    };
    visit(tree.root());
    return ids;
}

// The deterministic lower-middle median — sort ascending, take index (n-1)/2
// (the LOWER of the two middles for an even count), the same convention as the
// flatten median in the maintainer state machine. Callers guarantee non-empty.
float median(std::vector<float> values) {
    std::sort(values.begin(), values.end());
    return values[(values.size() - 1) / 2];
}

// The L2 norm of a node's stored fidelity. An EMPTY fidelity contributes 0 — the
// same convention as needs_maintenance (leaves, and nodes whose DP has not run,
// are never gated) — so the baseline walk is a pure read of stored state that
// never throws.
float fidelity_norm(const Node &node) {
    float norm_sq = 0.0F;
    for (const float v : node.fidelity) {
        norm_sq += v * v;
    }
    return std::sqrt(norm_sq);
}

// ---------------------------------------------------------------------------
// run_maintenance_pass recursion — mirrors maintenance_sweep's traversal:
// post-order, children snapshotted BEFORE recursing, one sweep-local flagged set
// shared across the whole walk.
// ---------------------------------------------------------------------------
void pass_from(Tree &tree, const setr::core::Embedder &embedder, const TargetLLM &llm,
               const Calibration &cal, const MaintainOptions &opts, NodeId P,
               std::unordered_set<NodeId> &flagged, MaintainPassResult &result) {
    const Node &p = tree.node(P);
    if (p.is_leaf) {
        return;  // leaves are never maintained
    }

    // Post-order: snapshot children BEFORE recursing — a child's regroup appends
    // new children to P; they are freshly summarized and skipped this pass.
    const std::vector<NodeId> children = tree.children(P);
    for (const NodeId child : children) {
        pass_from(tree, embedder, llm, cal, opts, child, flagged, result);
    }

    // Process P iff the gate fires OR a flagged child must not be skipped because
    // its parent fails the gate.
    const Node &p_now = tree.node(P);
    bool has_flagged_child = false;
    for (const NodeId child : children) {
        if (flagged.contains(child)) {
            has_flagged_child = true;
            break;
        }
    }
    if (!needs_maintenance(p_now, cal, opts) && !has_flagged_child) {
        return;
    }
    ++result.nodes_processed;

    // Per-node error isolation: a std::runtime_error (an LLM failure — e.g. the
    // clustering retry exhausted) is counted and the sweep continues; the failed
    // node was never modified and is retried next pass. std::logic_error /
    // std::out_of_range are NOT caught here — a corrupted arena fails loudly.
    try {
        const MaintainResult r = maintain_subtree(tree, embedder, llm, opts, P, flagged);
        result.flattened += static_cast<std::size_t>(r.flattened);
        result.regrouped += static_cast<std::size_t>(r.regrouped);
        result.deferred += static_cast<std::size_t>(r.deferred);
        result.truncated += static_cast<std::size_t>(r.truncated);
        if (r.restructure_needed) {
            result.restructure_pending = true;
            flagged.insert(P);
        }
    } catch (const std::runtime_error &) {
        ++result.errors;
    }
}

}  // namespace

Calibration refresh_baselines(const Tree &tree, setr::core::TreeStore &store,
                              const Calibration &cal) {
    if (tree.empty()) {
        return cal;  // no root to walk — skip the store write entirely
    }

    // One read-only walk collecting the internal nodes' PER-LEVEL loss (raw loss
    // divided by subtree_depth + 1 — the same convention the capability score
    // and maintenance gates use) and ||fidelity||.
    std::vector<float> losses;
    std::vector<float> norms;
    for (const NodeId id : collect_all_ids(tree)) {
        const Node &node = tree.node(id);
        if (node.is_leaf) {
            continue;  // leaves are 0/0 by definition; only internal nodes count
        }
        losses.push_back(per_level_loss(node));
        norms.push_back(fidelity_norm(node));
    }
    if (losses.empty()) {
        return cal;  // no internal nodes — no median exists: skip the write
    }

    // Lower-middle medians, then persist and return the refreshed calibration
    // with beta/tau preserved (field order mirrors capability.hpp's aggregate).
    const float median_loss = median(std::move(losses));
    const float median_fid = median(std::move(norms));
    store.save_calibration_baselines(median_loss, median_fid);  // failure propagates
    return Calibration{cal.beta, cal.tau, median_loss, median_fid};
}

std::vector<NodeId> due_for_maintenance(const Tree &tree, const Calibration &cal,
                                        const MaintainOptions &opts) {
    if (tree.empty()) {
        return {};  // nothing to probe
    }
    std::vector<NodeId> due;
    for (const NodeId id : collect_all_ids(tree)) {
        const Node &node = tree.node(id);
        if (node.is_leaf) {
            continue;  // leaves never pass the gate (loss 0, empty fidelity)
        }
        if (needs_maintenance(node, cal, opts)) {
            due.push_back(id);
        }
    }
    std::sort(due.begin(), due.end());  // deterministic ascending NodeId order
    return due;
}

MaintainPassResult run_maintenance_pass(Tree &tree, const setr::core::Embedder &embedder,
                                        const TargetLLM &llm, setr::core::TreeStore &store,
                                        const Calibration &cal, const MaintainOptions &opts) {
    MaintainPassResult result;
    if (tree.empty()) {
        store.save_tree(tree);  // an empty tree persists harmlessly (replace-all)
        // Mutation-driven calibration: an empty tree has no median, so the
        // refresh skips its write and returns cal unchanged.
        (void)refresh_baselines(tree, store, cal);
        return result;
    }
    std::unordered_set<NodeId> flagged;
    pass_from(tree, embedder, llm, cal, opts, tree.root(), flagged, result);
    store.save_tree(tree);  // persists ONCE at the end — partial progress survives
    // Mutation-driven calibration (ADR-0006 §1/§2a): refresh the baselines over
    // the post-pass tree and persist them. The return value is discarded — the
    // store write is the point; callers reload from the store.
    (void)refresh_baselines(tree, store, cal);
    return result;
}

MaintainPassResult trigger_maintain(Tree &tree, const setr::core::Embedder &embedder,
                                    const TargetLLM &llm, setr::core::TreeStore &store,
                                    const Calibration &cal, const MaintainOptions &opts) {
    // Fresh baselines first: they drive the pass gates, so the pass must run
    // against the calibration the host just wrote (beta/tau preserved).
    const Calibration fresh = refresh_baselines(tree, store, cal);
    return run_maintenance_pass(tree, embedder, llm, store, fresh, opts);
}

}  // namespace setr::maintain
