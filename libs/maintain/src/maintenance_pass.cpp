#include "setr/maintain/maintenance_pass.hpp"

#include <cstddef>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include "setr/core/faithfulness.hpp"
#include "setr/core/fidelity.hpp"
#include "setr/core/tree_walk.hpp"
#include "setr/maintain/incremental_rebuild.hpp"
#include "setr/maintain/summarize_subtree.hpp"
#include "setr/store/sqlite_tree_store.hpp"

namespace setr::maintain {

namespace {

using setr::core::Calibration;
using setr::core::Node;
using setr::core::NodeId;
using setr::core::Tree;

void faithfulness_pass_from(Tree &tree, const setr::core::Embedder &embedder, const TargetLLM &llm,
                            const SummarizeOptions &summarize_opts, int threshold, NodeId P,
                            std::size_t &re_summarized, std::size_t &errors) {
    const Node &p = tree.node(P);
    if (p.is_leaf) {
        return;
    }
    const std::vector<NodeId> children = tree.children(P);
    for (const NodeId child : children) {
        faithfulness_pass_from(tree, embedder, llm, summarize_opts, threshold, child, re_summarized,
                               errors);
    }
    const Node &cur = tree.node(P);
    bool should_resummarize = false;
    if (cur.text.empty()) {
        should_resummarize = true;
    } else if (cur.own_embedding.values.empty()) {
        should_resummarize = true;
    } else {
        const std::optional<int> faith =
            setr::core::compute_faithfulness(cur.own_embedding, cur.fidelity);
        if (!faith.has_value()) {
            should_resummarize = true;
        } else if (*faith < threshold) {
            should_resummarize = true;
        }
    }
    if (!should_resummarize) {
        return;
    }
    try {
        (void)summarize_subtree(tree, embedder, llm, summarize_opts, P);
        ++re_summarized;
    } catch (const std::runtime_error &) {
        ++errors;
    }
}

}  // namespace

// Core two-phase with hierarchy and Sqlite store (atomic save)
MaintainPassResult run_maintenance_pass(Tree &tree, const setr::core::Embedder &embedder,
                                        const TargetLLM &llm, setr::store::SqliteTreeStore &store,
                                        HierarchyState &hierarchy, const Calibration &cal,
                                        const MaintainOptions &opts) {
    MaintainPassResult result;
    if (tree.empty()) {
        store.save_tree_with_hierarchy(tree, hierarchy);
        return result;
    }
    const std::size_t d_emb = embedder.dim();
    auto rebuild = incremental_rebuild(tree, hierarchy, embedder, opts, d_emb);
    result.levels_rebuilt = rebuild.levels_rebuilt;
    result.parents_created = rebuild.parents_created;
    result.wrappers_created = rebuild.wrappers_created;
    result.empty_nodes = rebuild.empty_nodes;
    result.reused_nodes = rebuild.reused_nodes;
    result.dirty_levels = rebuild.dirty_levels;
    result.components_found = rebuild.levels_rebuilt;
    result.components_rebuilt = rebuild.levels_rebuilt > 0 ? 1 : 0;

    setr::core::compute_fidelity_loss(tree, d_emb);
    setr::core::compute_subtree_depths(tree);

    std::size_t faith_errors = 0;
    result.nodes_re_summarized =
        re_summarize_faithfulness_pass(tree, embedder, llm, opts, cal, faith_errors);
    result.errors = faith_errors;
    result.nodes_processed = result.levels_rebuilt + result.nodes_re_summarized;

    store.save_tree_with_hierarchy(tree, hierarchy);
    return result;
}

MaintainPassResult run_maintenance_pass(Tree &tree, const setr::core::Embedder &embedder,
                                        const TargetLLM &llm, setr::core::TreeStore &store,
                                        HierarchyState &hierarchy, const Calibration &cal,
                                        const MaintainOptions &opts) {
    MaintainPassResult result;
    if (tree.empty()) {
        if (auto *sqlite = dynamic_cast<setr::store::SqliteTreeStore *>(&store)) {
            sqlite->save_tree_with_hierarchy(tree, hierarchy);
        } else {
            store.save_tree(tree);
        }
        return result;
    }
    const std::size_t d_emb = embedder.dim();
    auto rebuild = incremental_rebuild(tree, hierarchy, embedder, opts, d_emb);
    result.levels_rebuilt = rebuild.levels_rebuilt;
    result.parents_created = rebuild.parents_created;
    result.wrappers_created = rebuild.wrappers_created;
    result.empty_nodes = rebuild.empty_nodes;
    result.reused_nodes = rebuild.reused_nodes;
    result.dirty_levels = rebuild.dirty_levels;
    result.components_found = rebuild.levels_rebuilt;
    result.components_rebuilt = rebuild.levels_rebuilt > 0 ? 1 : 0;

    setr::core::compute_fidelity_loss(tree, d_emb);
    setr::core::compute_subtree_depths(tree);
    std::size_t faith_errors = 0;
    result.nodes_re_summarized =
        re_summarize_faithfulness_pass(tree, embedder, llm, opts, cal, faith_errors);
    result.errors = faith_errors;
    result.nodes_processed = result.levels_rebuilt + result.nodes_re_summarized;

    // Try atomic hierarchy save if store is SqliteTreeStore
    if (auto *sqlite = dynamic_cast<setr::store::SqliteTreeStore *>(&store)) {
        sqlite->save_tree_with_hierarchy(tree, hierarchy);
    } else {
        store.save_tree(tree);
    }
    return result;
}

MaintainPassResult run_maintenance_pass(Tree &tree, const setr::core::Embedder &embedder,
                                        const TargetLLM &llm, setr::core::TreeStore &store,
                                        const Calibration &cal, const MaintainOptions &opts) {
    HierarchyState hierarchy;
    // Try to load existing hierarchy if store is Sqlite
    if (auto *sqlite = dynamic_cast<setr::store::SqliteTreeStore *>(&store)) {
        hierarchy = sqlite->load_hierarchy_state();
        return run_maintenance_pass(tree, embedder, llm, *sqlite, hierarchy, cal, opts);
    }
    return run_maintenance_pass(tree, embedder, llm, store, hierarchy, cal, opts);
}

MaintainPassResult trigger_maintain(Tree &tree, const setr::core::Embedder &embedder,
                                    const TargetLLM &llm, setr::core::TreeStore &store,
                                    const Calibration &cal, const MaintainOptions &opts) {
    return run_maintenance_pass(tree, embedder, llm, store, cal, opts);
}

MaintainPassResult trigger_maintain(Tree &tree, const setr::core::Embedder &embedder,
                                    const TargetLLM &llm, setr::core::TreeStore &store,
                                    HierarchyState &hierarchy, const Calibration &cal,
                                    const MaintainOptions &opts) {
    return run_maintenance_pass(tree, embedder, llm, store, hierarchy, cal, opts);
}

std::size_t re_summarize_faithfulness_pass(Tree &tree, const setr::core::Embedder &embedder,
                                           const TargetLLM &llm, const MaintainOptions &opts,
                                           const Calibration &cal, std::size_t &errors) {
    (void)cal;
    errors = 0;
    if (tree.empty()) {
        return 0;
    }
    const SummarizeOptions summarize_opts{.epsilon = opts.epsilon, .k_anchor = opts.k_anchor};
    std::size_t re_summarized = 0;
    faithfulness_pass_from(tree, embedder, llm, summarize_opts, opts.faithfulness_threshold,
                           tree.root(), re_summarized, errors);
    return re_summarized;
}

std::size_t re_summarize_faithfulness_pass(Tree &tree, const setr::core::Embedder &embedder,
                                           const TargetLLM &llm, const MaintainOptions &opts,
                                           const Calibration &cal) {
    std::size_t errors = 0;
    return re_summarize_faithfulness_pass(tree, embedder, llm, opts, cal, errors);
}

std::size_t re_summarize_fidelity_pass(Tree &tree, const setr::core::Embedder &embedder,
                                       const TargetLLM &llm, const MaintainOptions &opts,
                                       const Calibration &cal) {
    return re_summarize_faithfulness_pass(tree, embedder, llm, opts, cal);
}
}  // namespace setr::maintain
