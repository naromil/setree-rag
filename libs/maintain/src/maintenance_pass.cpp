#include "setr/maintain/maintenance_pass.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

#include "setr/core/fidelity.hpp"
#include "setr/core/tree_walk.hpp"
#include "setr/maintain/component_rebuild.hpp"
#include "setr/maintain/summarize_subtree.hpp"

namespace setr::maintain {

namespace {

using setr::core::Calibration;
using setr::core::collect_all_ids;
using setr::core::Node;
using setr::core::NodeId;
using setr::core::Tree;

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

// Post-order (children-before-parent) whole-tree fidelity re-summarization
// recursion (ADR-0021 Decision 7): re-summarize P iff the fidelity leg fires on
// P's stored fidelity — ||fidelity(P)|| > opts.lambda_fid · cal.fidelity_baseline.
// Children are processed first so a parent's gate reads fidelity that already
// reflects its re-summarized children (each summarize_subtree recomputes the
// whole-tree DP). Leaves are skipped entirely (empty fidelity -> norm 0).
void fidelity_pass_from(Tree &tree, const setr::core::Embedder &embedder, const TargetLLM &llm,
                        const SummarizeOptions &summarize_opts, float threshold, NodeId P,
                        std::size_t &re_summarized) {
    const Node &p = tree.node(P);
    if (p.is_leaf) {
        return;  // leaves are never re-summarized
    }
    // Post-order: snapshot children BEFORE recursing (summarize_subtree never
    // appends children, but the snapshot keeps the walk stable).
    const std::vector<NodeId> children = tree.children(P);
    for (const NodeId child : children) {
        fidelity_pass_from(tree, embedder, llm, summarize_opts, threshold, child, re_summarized);
    }
    // Re-summarize P iff the fidelity leg fires on its (now fresh) stored fidelity.
    if (fidelity_norm(tree.node(P)) <= threshold) {
        return;
    }
    // Per-node error isolation: a std::runtime_error (an LLM failure) is isolated
    // to its node — untouched, retried next pass, NOT counted. std::logic_error /
    // std::out_of_range are NOT caught here — a corrupted arena fails loudly.
    try {
        (void)summarize_subtree(tree, embedder, llm, summarize_opts, P);
        ++re_summarized;
    } catch (const std::runtime_error &e) {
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

bool needs_maintenance(const Node &node, const Calibration &cal, const MaintainOptions &opts) {
    // The maintenance gate (ADR-0006 §3, kept by ADR-0021 Decision 5): either
    // metric leg breaching its calibrated baseline. The loss leg compares the
    // node's PER-LEVEL loss (raw loss divided by subtree_depth + 1) against the
    // per-level loss_baseline — raw loss is monotone in subtree depth (ADR-0003
    // §4 sums one term per level), so a deep subtree would breach even when every
    // level is clean. A node with an empty fidelity (a leaf, or a node the DP has
    // not touched) contributes norm 0 — never gated by the fidelity leg.
    float fidelity_norm_sq = 0.0F;
    for (const float v : node.fidelity) {
        fidelity_norm_sq += v * v;
    }
    return per_level_loss(node) > opts.lambda_loss * cal.loss_baseline ||
           std::sqrt(fidelity_norm_sq) > opts.lambda_fid * cal.fidelity_baseline;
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

    // Phase 1 — refresh baselines (always): fresh medians drive the pass gates.
    const Calibration fresh = refresh_baselines(tree, store, cal);

    // Phase 2 — structural phase (LLM-free up to summarization): find the lossy
    // components and rebuild each one at or above the min-component-size floor
    // (ADR-0021 Decisions 5/9/12). rebuild_component isolates std::runtime_error
    // per node internally and reports the count; std::logic_error /
    // std::out_of_range propagate (a corrupted arena fails loudly).
    const std::vector<Component> components = find_components(tree, fresh, opts);
    result.components_found = components.size();
    for (const Component &component : components) {
        result.nodes_processed += component.node_count;
        const ComponentRebuildResult rebuild =
            rebuild_component(tree, embedder, llm, opts, component.topmost, component.endpoints);
        if (rebuild.rebuilt) {
            ++result.components_rebuilt;
        } else if (rebuild.skipped) {
            ++result.components_skipped;
        }
        result.errors += rebuild.errors;
    }

    // Phase 3 — summarization phase (LLM-bound): a whole-tree fidelity DP FIRST
    // so the fidelity leg gates on fresh fidelity (a stale ancestor whose
    // children changed is caught), then the whole-tree re-summarization
    // (ADR-0021 Decision 7). re_summarize_fidelity_pass isolates
    // std::runtime_error per node internally and returns the count.
    compute_fidelity_loss(tree, embedder.dim());
    result.nodes_re_summarized = re_summarize_fidelity_pass(tree, embedder, llm, opts, fresh);
    result.nodes_processed += result.nodes_re_summarized;

    // Persist ONCE at the end — partial progress survives; failed nodes were
    // never modified.
    store.save_tree(tree);

    // Phase 4 — refresh baselines ONLY if the pass mutated (a read-only pass
    // leaves the medians untouched). "Mutated" = components_rebuilt > 0 ||
    // nodes_re_summarized > 0.
    const bool mutated = result.components_rebuilt > 0 || result.nodes_re_summarized > 0;
    if (mutated) {
        (void)refresh_baselines(tree, store, fresh);
    }
    return result;
}

MaintainPassResult trigger_maintain(Tree &tree, const setr::core::Embedder &embedder,
                                    const TargetLLM &llm, setr::core::TreeStore &store,
                                    const Calibration &cal, const MaintainOptions &opts) {
    // Fresh baselines first: they drive the pass gates, so the pass must run
    // against the calibration the host just wrote (beta/tau preserved). The
    // pass's own phase-1 refresh is a harmless/idempotent repeat.
    const Calibration fresh = refresh_baselines(tree, store, cal);
    return run_maintenance_pass(tree, embedder, llm, store, fresh, opts);
}

std::size_t re_summarize_fidelity_pass(Tree &tree, const setr::core::Embedder &embedder,
                                       const TargetLLM &llm, const MaintainOptions &opts,
                                       const Calibration &cal) {
    if (tree.empty()) {
        return 0;  // nothing to re-summarize
    }
    const float threshold = opts.lambda_fid * cal.fidelity_baseline;
    const SummarizeOptions summarize_opts{
        .epsilon = opts.epsilon, .k_anchor = opts.k_anchor, .alpha = opts.alpha};
    std::size_t re_summarized = 0;
    fidelity_pass_from(tree, embedder, llm, summarize_opts, threshold, tree.root(), re_summarized);
    return re_summarized;
}

}  // namespace setr::maintain
