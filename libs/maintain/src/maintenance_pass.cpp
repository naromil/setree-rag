#include "setr/maintain/maintenance_pass.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include "setr/core/faithfulness.hpp"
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

// Post-order (children-before-parent) whole-tree faithfulness re-summarization
// recursion: re-summarize P iff faithfulness(P) < threshold or unknown.
// Children are processed first so a parent's gate reads faithfulness that
// already reflects its re-summarized children (each summarize_subtree recomputes
// the whole-tree DP). Leaves are skipped entirely (faithfulness 100).
void faithfulness_pass_from(Tree &tree, const setr::core::Embedder &embedder, const TargetLLM &llm,
                            const SummarizeOptions &summarize_opts, int threshold, NodeId P,
                            std::size_t &re_summarized) {
    const Node &p = tree.node(P);
    if (p.is_leaf) {
        return;  // leaves are never re-summarized
    }
    // Post-order: snapshot children BEFORE recursing (summarize_subtree never
    // appends children, but the snapshot keeps the walk stable).
    const std::vector<NodeId> children = tree.children(P);
    for (const NodeId child : children) {
        faithfulness_pass_from(tree, embedder, llm, summarize_opts, threshold, child,
                               re_summarized);
    }
    // Gate on faithfulness: empty embedding or r<eps → unknown → triggers.
    const Node &cur = tree.node(P);
    bool should_resummarize = false;
    if (cur.own_embedding.values.empty()) {
        should_resummarize = true;  // unknown → below threshold
    } else {
        try {
            const std::optional<int> faith =
                setr::core::compute_faithfulness(cur.own_embedding, cur.fidelity);
            if (!faith.has_value()) {
                should_resummarize = true;  // unknown diverse root
            } else if (*faith < threshold) {
                should_resummarize = true;
            }
        } catch (const std::logic_error &) {
            // Dimension mismatch → treat as unknown → resummarize.
            should_resummarize = true;
        }
    }
    if (!should_resummarize) {
        return;
    }
    // Per-node error isolation: a std::runtime_error (an LLM failure) is isolated
    // to its node — untouched, retried next pass, NOT counted. std::logic_error /
    // std::out_of_range are NOT caught here — a corrupted arena fails loudly.
    try {
        (void)summarize_subtree(tree, embedder, llm, summarize_opts, P);
        ++re_summarized;
    } catch (const std::runtime_error &) {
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
    // and maintenance gates use).
    std::vector<float> losses;
    for (const NodeId id : collect_all_ids(tree)) {
        const Node &node = tree.node(id);
        if (node.is_leaf) {
            continue;  // leaves are 0/0 by definition; only internal nodes count
        }
        losses.push_back(per_level_loss(node));
    }
    if (losses.empty()) {
        return cal;  // no internal nodes — no median exists: skip the write
    }

    // Lower-middle median, then persist and return the refreshed calibration
    // with beta/tau preserved.
    const float median_loss = median(std::move(losses));
    store.save_calibration_baselines(median_loss);  // failure propagates
    return Calibration{cal.beta, cal.tau, median_loss};
}

MaintainPassResult run_maintenance_pass(Tree &tree, const setr::core::Embedder &embedder,
                                        const TargetLLM &llm, setr::core::TreeStore &store,
                                        const Calibration &cal, const MaintainOptions &opts) {
    MaintainPassResult result;
    if (tree.empty()) {
        store.save_tree(tree);  // an empty tree persists harmlessly (replace-all)
        return result;
    }

    // Phase 1 — no refresh: the pass gates on the calibration passed in (the
    // passed-in/loaded cal). The baseline is the STABLE reference from the last
    // clean state; only a component rebuild (Phase 4) re-derives it.

    // Phase 2 — structural phase (LLM-free up to summarization): find the lossy
    // components and rebuild each one at or above the min-component-size floor
    // (ADR-0021 Decisions 5/9/12). rebuild_component isolates std::runtime_error
    // per node internally and reports the count; std::logic_error /
    // std::out_of_range propagate (a corrupted arena fails loudly).
    const std::vector<Component> components = find_components(tree, cal, opts);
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

    // Rebuilt nodes keep stale subtree_depth = 0 (rebuild_component never
    // refreshes it), and per_level_loss divides raw loss by subtree_depth + 1 —
    // so refresh depths ONCE here, after all structural mutation and before the
    // fidelity/loss DP, or per_level_loss degrades to raw loss and the balance
    // signals go wrong. A single O(tree) call, not O(components x tree).
    setr::core::compute_subtree_depths(tree);

    // Phase 3 — summarization phase (LLM-bound): a whole-tree fidelity DP FIRST
    // so the faithfulness gate reads fresh centroid direction (a stale ancestor
    // whose children changed is caught), then the whole-tree re-summarization
    // (faithfulness < threshold or unknown). re_summarize_faithfulness_pass
    // isolates std::runtime_error per node internally and returns the count.
    compute_fidelity_loss(tree, embedder.dim());
    result.nodes_re_summarized = re_summarize_faithfulness_pass(tree, embedder, llm, opts, cal);
    result.nodes_processed += result.nodes_re_summarized;

    // Persist ONCE at the end — partial progress survives; failed nodes were
    // never modified.
    store.save_tree(tree);

    // Phase 4 — refresh baselines ONLY after a component rebuild
    // (components_rebuilt > 0): the baseline is the stable reference from the
    // last clean state, and a rebuild restores a clean state, so the median
    // is re-derived to it. Re-summarization alone does NOT refresh — the
    // tree's structure is unchanged, so the baseline stays put.
    if (result.components_rebuilt > 0) {
        (void)refresh_baselines(tree, store, cal);
    }
    return result;
}

MaintainPassResult trigger_maintain(Tree &tree, const setr::core::Embedder &embedder,
                                    const TargetLLM &llm, setr::core::TreeStore &store,
                                    const Calibration &cal, const MaintainOptions &opts) {
    // No pre-refresh: the pass gates on the calibration passed in (the
    // passed-in/loaded cal — beta/tau preserved). The baseline is the stable
    // reference from the last clean state; only a component rebuild (Phase 4)
    // re-derives it.
    return run_maintenance_pass(tree, embedder, llm, store, cal, opts);
}

std::size_t re_summarize_faithfulness_pass(Tree &tree, const setr::core::Embedder &embedder,
                                           const TargetLLM &llm, const MaintainOptions &opts,
                                           const Calibration &cal) {
    (void)cal;  // faithfulness is baseline-free; cal preserved for API compat
    if (tree.empty()) {
        return 0;  // nothing to re-summarize
    }
    const SummarizeOptions summarize_opts{.epsilon = opts.epsilon, .k_anchor = opts.k_anchor};
    std::size_t re_summarized = 0;
    faithfulness_pass_from(tree, embedder, llm, summarize_opts, opts.faithfulness_threshold,
                           tree.root(), re_summarized);
    return re_summarized;
}

std::size_t re_summarize_fidelity_pass(Tree &tree, const setr::core::Embedder &embedder,
                                       const TargetLLM &llm, const MaintainOptions &opts,
                                       const Calibration &cal) {
    return re_summarize_faithfulness_pass(tree, embedder, llm, opts, cal);
}

}  // namespace setr::maintain
